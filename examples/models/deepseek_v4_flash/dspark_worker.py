# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""One-request vLLM Ascend prefill followed by rank-local DSpark KERNEL decode."""

import gc
import os
from collections import defaultdict, deque
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from vllm.distributed import get_tp_group, get_world_group
from vllm.forward_context import get_forward_context
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput
from vllm_ascend.worker.worker import NPUWorker

from examples.models.vllm_ascend_utils import validate_sampling

from . import dspark_weights  # noqa: F401 -- register the loader in each spawned worker
from .dspark_cache import native_cache_rows
from .dspark_decode import DSparkDecode
from .dspark_experts import consume_native_expert_weights
from .dspark_inputs import checkpoint_fingerprint
from .dspark_prefill import capture_prompt_tail, validate_request_shape


class DSparkWorker(NPUWorker):
    """Retire the native backbone after one complete 128-token prompt."""

    def compile_or_warm_up_model(self):
        config = self.vllm_config
        scheduler = config.scheduler_config
        if (
            config.parallel_config.tensor_parallel_size != 8
            or config.parallel_config.world_size != 8
            or not config.parallel_config.enable_expert_parallel
            or not config.model_config.enforce_eager
            or config.model_config.max_model_len != 256
            or config.model_config.enable_sleep_mode
            or config.cache_config.enable_prefix_caching
            or scheduler.max_num_seqs != 1
            or scheduler.enable_chunked_prefill
            or scheduler.async_scheduling
            or config.speculative_config is not None
        ):
            raise ValueError("DSpark requires eager TP8/EP8, length 256 and one unsplit request")
        if not self.vllm_config.additional_config.get("dspark_bundle"):
            raise ValueError("Set additional_config['dspark_bundle'] to the CPU-prepared DSpark directory")
        bundle = Path(self.vllm_config.additional_config["dspark_bundle"])
        folder = bundle / "weights"
        if (folder / "checkpoint.sha256").read_text() != checkpoint_fingerprint(
            Path(config.model_config.model)
        ):
            raise ValueError("DSpark weights were prepared for a different native checkpoint")
        for path in folder.glob(f"*-{self.rank}.safetensors"):
            # The source is immutable. Readahead is optional on filesystems without advisory I/O.
            try:
                with path.open("rb") as stream:
                    os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_WILLNEED)
            except OSError:
                continue
        result = super().compile_or_warm_up_model()
        self._group = get_world_group().cpu_group
        if dist.get_backend(self._group) != "gloo" or dist.get_world_size(self._group) != 8:
            raise ValueError("DSpark requires a Gloo group containing all eight ranks")
        self._scratch = TemporaryDirectory(prefix="pypto-dspark-")
        with torch.inference_mode(False):
            self._dspark = DSparkDecode(bundle, Path(self._scratch.name), self._group, self.local_rank)
        self._active_request = None
        self._decoding = False
        self._pending = deque()
        return result

    def _observe_cache(self, layer, args, result):
        # Ascend patches the DeepSeek model at startup. Resolve DSA after native model loading.
        from vllm_ascend.ops.dsa import _build_kv_cache, filter_metadata  # noqa: PLC0415

        ctx = get_forward_context()
        metadata = filter_metadata(ctx.attn_metadata, layer.prefix)
        tables = [item.prefill.block_table[0] for item in metadata]
        for row in native_cache_rows(
            layer.compress_ratio, _build_kv_cache(layer, ctx), tables, prompt_length=128
        ):
            self._rows[row.pool].append(row)

    def _record_first(self, output):
        if self.rank == 0:
            if output.req_ids != [self._active_request] or len(output.sampled_token_ids[0]) != 1:
                raise ValueError("Expected one native sample for the active DSpark request")
            self._first_token = int(output.sampled_token_ids[0][0])

    def sample_tokens(self, grammar_output):
        output = super().sample_tokens(grammar_output)
        self._record_first(output)
        return output

    def execute_model(self, scheduler_output):
        scheduled = scheduler_output.num_scheduled_tokens
        if not scheduled:
            return EMPTY_MODEL_RUNNER_OUTPUT
        if len(scheduled) != 1:
            raise ValueError("DSpark accepts exactly one active request")
        rid, count = next(iter(scheduled.items()))
        if scheduler_output.scheduled_new_reqs:
            if self._active_request is not None:
                raise ValueError(
                    "DSpark released the native backbone; start a new engine for the next prompt"
                )
            (req,) = scheduler_output.scheduled_new_reqs
            validate_sampling(req.sampling_params)
            validate_request_shape(req.prompt_token_ids, count, req.sampling_params.max_tokens)
            self._active_request = rid
            self._rows = defaultdict(list)
            model = self.model_runner.get_model().model
            with ExitStack() as hooks:
                if self.rank < 4:
                    for layer in model.layers:
                        hooks.callback(
                            layer.self_attn.dsa_attn.register_forward_hook(self._observe_cache).remove
                        )
                tail = hooks.enter_context(
                    capture_prompt_tail(
                        model.layers,
                        model.config.dspark_target_layer_ids,
                        prompt_length=count,
                        chunk_length=count,
                        chunk_start=0,
                        tp_rank=get_tp_group().rank_in_group,
                    )
                )
                output = super().execute_model(scheduler_output)
                self._tail = (tail.first_position, tail.hidden().cpu())
            if isinstance(output, ModelRunnerOutput):
                self._record_first(output)
            return output
        if (
            rid != self._active_request
            or count != 1
            or scheduler_output.scheduled_cached_reqs.req_ids != [rid]
        ):
            raise ValueError("DSpark requires a single decode token for the same native request")
        if not self._decoding:
            self._handoff()
            self._decoding = True
        if not self._pending:
            self._pending.extend(self._dspark.step())
        return ModelRunnerOutput(
            req_ids=[rid],
            req_id_to_index={rid: 0},
            sampled_token_ids=[[self._pending.popleft()]],
            pooler_output=[],
        )

    def _consume_experts(self):
        down, gate_up = [], []
        layers = self.model_runner.get_model().model.layers
        for layer in layers:
            experts = layer.mlp.experts
            if experts.expert_placement_strategy != "linear":
                raise ValueError("DSpark requires contiguous expert ownership")
            down.append(experts.w2_weight.detach())
            gate_up.append(experts.w13_weight.detach())
        for layer in layers:
            del layer.mlp.experts.w2_weight, layer.mlp.experts.w13_weight
        del layers, layer, experts
        self.model_runner = None
        compilation = self.vllm_config.compilation_config
        compilation.static_forward_context.clear()
        compilation.static_all_moe_layers.clear()
        gc.collect()
        torch.npu.empty_cache()
        return consume_native_expert_weights(down, gate_up)

    def _handoff(self):
        with torch.inference_mode(False):
            parts = [None] * 8
            dist.all_gather_object(parts, self._tail, group=self._group)
            token = torch.tensor([getattr(self, "_first_token", -1)], dtype=torch.long)
            dist.broadcast(token, src=0, group=self._group)
        if token.item() < 0 or [pos for pos, _ in parts] != list(range(0, 128, 16)):
            raise ValueError("Expected the native sample and eight ordered FlashComm1 prompt shards")
        cache = self._dspark.pack_cache(self._rows)
        self._rows.clear()
        torch.npu.synchronize()
        dist.barrier(group=self._group)
        experts = self._consume_experts()
        torch.npu.empty_cache()
        self._dspark.start(torch.cat([v for _, v in parts]).unsqueeze(0), int(token.item()), cache, experts)

    def shutdown(self):
        if getattr(self, "_dspark", None) is not None:
            torch.npu.synchronize()
            self._dspark.state.close()
            self._dspark = None
            self._scratch.cleanup()
        super().shutdown()


class NativeReferenceWorker(NPUWorker):
    """Use Ascend's native worker with the same registered W8A8 checkpoint loader."""
