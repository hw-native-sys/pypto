# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Fixed-shape DeepSeek-V4-Flash model execution for the vLLM Ascend V1 executor."""

import logging
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from vllm.compilation import monitor
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.distributed.parallel_state import ensure_model_parallel_initialized, init_distributed_environment
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.sampling_params import SamplingParams
from vllm.tasks import SupportedTask
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput
from vllm.v1.worker.worker_base import CompilationTimes
from vllm_ascend.batch_invariant import init_batch_invariance
from vllm_ascend.compilation.acl_graph import ACLGraphWrapper
from vllm_ascend.worker.worker import NPUWorker

from .runner import Runner

logger = logging.getLogger(__name__)


def _validate_sampling(params: SamplingParams | None) -> None:
    if params is None:
        raise ValueError("PyPTO worker requires generation sampling parameters")
    allowed = {
        "temperature": 0.0,
        "n": 1,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "repetition_penalty": 1.0,
        "min_tokens": 0,
        "logprobs": None,
        "prompt_logprobs": None,
        "logprob_token_ids": None,
        "structured_outputs": None,
        "logit_bias": None,
        "allowed_token_ids": None,
        "thinking_token_budget": None,
    }
    unsupported = [name for name, value in allowed.items() if getattr(params, name) != value]
    if params.bad_words:
        unsupported.append("bad_words")
    if unsupported:
        raise ValueError(f"PyPTO worker supports greedy generation with default modifiers: {unsupported}")


class DeepSeekPyPTOAscendWorker(NPUWorker):
    """Run vLLM's scheduled text requests with one private PyPTO KV cache per rank."""

    def _init_worker_distributed_environment(self) -> None:
        # The executor needs vLLM's parallel group coordinators for rank metadata
        # and IPC. The compiled model exchanges device tensors through SHMEM.
        parallel = self.parallel_config
        if dist.is_initialized() and dist.get_backend() != "gloo":
            raise RuntimeError("Start the PyPTO DeepSeek worker with a fresh or Gloo WORLD process group")
        init_batch_invariance()
        init_distributed_environment(
            parallel.world_size, self.rank, self.distributed_init_method, self.local_rank, backend="gloo"
        )
        ensure_model_parallel_initialized(
            parallel.tensor_parallel_size,
            parallel.pipeline_parallel_size,
            parallel.prefill_context_parallel_size,
            parallel.decode_context_parallel_size,
            backend="gloo",
        )

    def init_device(self) -> None:
        config = self.vllm_config
        model = config.model_config
        scheduler = config.scheduler_config
        parallel = config.parallel_config
        if (
            parallel.tensor_parallel_size != 8
            or parallel.world_size != 8
            or parallel.data_parallel_size != 1
            or scheduler.max_num_seqs != 1
            or scheduler.async_scheduling
            or scheduler.enable_chunked_prefill
            or config.cache_config.enable_prefix_caching
            or config.speculative_config is not None
            or config.kv_transfer_config is not None
            or config.lora_config is not None
            or not 1 <= model.max_model_len <= 256
        ):
            raise ValueError(
                "PyPTO worker requires TP8, DP1 and one sequence, no speculative decoding, "
                "prefix caching, chunked prefill, KV transfer, LoRA or async scheduling"
            )
        compilation = config.compilation_config
        self._capture = not model.enforce_eager
        if self._capture and (
            compilation.cudagraph_mode != CUDAGraphMode.FULL or compilation.mode != CompilationMode.NONE
        ):
            raise ValueError("PyPTO ACL Graph requires compilation mode NONE and cudagraph_mode FULL")
        self._acl_graphs: dict[tuple[int, int], ACLGraphWrapper] = {}
        self._graph_replays = 0
        hf = model.hf_config
        if (
            hf.model_type != "deepseek_v4"
            or hf.num_hidden_layers != 43
            or hf.hidden_size != 4096
            or model.dtype != torch.bfloat16
            or model.logits_processors
        ):
            raise ValueError("Expected DeepSeek-V4-Flash BF16 geometry and default logits processing")
        self._runner: Runner | None = None
        self._request_id: str | None = None
        self._previous_token: int | None = None
        # Ascend sets the current NPU and calls our Gloo initialization hook.
        self.device = self._init_device()

    def load_model(self) -> None:
        additional = self.vllm_config.additional_config
        paths = additional.get("pypto_deepseek_v4") if isinstance(additional, dict) else None
        if not isinstance(paths, dict) or not all(
            isinstance(paths.get(name), str) and paths[name]
            for name in ("artifacts", "inputs", "sidecar", "runtime")
        ):
            raise ValueError(
                "Set additional_config.pypto_deepseek_v4 artifacts, inputs, sidecar and runtime paths"
            )
        group = dist.group.WORLD
        if group is None or dist.get_backend(group) != "gloo":
            raise RuntimeError("PyPTO DeepSeek requires an initialized Gloo WORLD")
        runner = Runner(
            Path(paths["artifacts"]),
            Path(paths["inputs"]),
            Path(paths["sidecar"]),
            dist.get_rank(group),
            self.local_rank,
            runtime=paths["runtime"],
            capture=self._capture,
            gloo_group=group,
        )
        try:
            runner.load()
        except BaseException:
            try:
                runner.close()
            except Exception:
                logger.exception("DeepSeek cleanup also failed after model loading failed")
            raise
        self._runner = runner

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        """Keep vLLM's scheduler bookkeeping, with KV storage owned by PyPTO."""
        return {}

    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        if kv_cache_config.kv_cache_groups:
            raise ValueError("PyPTO worker manages its own KV cache")

    def compile_or_warm_up_model(self) -> CompilationTimes:
        return CompilationTimes(0.0, 0.0)

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        return ("generate",)

    def reset_mm_cache(self) -> None:
        """The worker accepts text tokens only."""

    def _forward(self, runner: Runner, tokens: list[int]) -> int:
        if not self._capture:
            return runner.forward(tokens)
        n_tok, prefill = runner.prepare_step(tokens)
        key = (int(prefill), n_tok)
        wrapper = self._acl_graphs.get(key)
        if wrapper is None:
            wrapper = ACLGraphWrapper(
                partial(runner.submit_forward, n_tok, prefill),
                self.vllm_config,
                runtime_mode=CUDAGraphMode.FULL,
            )
        with (
            runner.npu.stream(runner.stream),
            set_forward_context(
                None,
                self.vllm_config,
                num_tokens=n_tok,
                cudagraph_runtime_mode=CUDAGraphMode.FULL,
                batch_descriptor=BatchDescriptor(num_tokens=n_tok, num_reqs=1),
            ),
        ):
            if key not in self._acl_graphs:
                # Capture is explicit and scoped to this synchronous worker.
                enabled = monitor.cudagraph_capturing_enabled
                try:
                    monitor.set_cudagraph_capturing_enabled(True)
                    wrapper()
                except BaseException:
                    self._reset_acl_graph(wrapper)
                    raise
                finally:
                    monitor.set_cudagraph_capturing_enabled(enabled)
                self._acl_graphs[key] = wrapper
                # A peer must finish recording before any rank replays SHMEM.
                dist.barrier(group=runner.gloo_group)
            wrapper()
            self._graph_replays += 1
        return runner.finish_step(n_tok)

    @staticmethod
    def _reset_acl_graph(wrapper: ACLGraphWrapper) -> None:
        for entry in wrapper.concrete_aclgraph_entries.values():
            if entry.aclgraph is not None:
                entry.aclgraph.reset()
        wrapper.concrete_aclgraph_entries.clear()

    @torch.inference_mode()
    def execute_model(self, scheduler_output: SchedulerOutput) -> ModelRunnerOutput:
        runner = self._runner
        if runner is None:
            raise RuntimeError("PyPTO model is not loaded")
        if self._request_id in scheduler_output.finished_req_ids:
            self._request_id = None
            self._previous_token = None

        scheduled = scheduler_output.num_scheduled_tokens
        if not scheduled:
            return EMPTY_MODEL_RUNNER_OUTPUT
        if len(scheduled) != 1 or scheduler_output.scheduled_spec_decode_tokens:
            raise ValueError("Expected one scheduled request without speculative tokens")
        request_id, count = next(iter(scheduled.items()))
        new = scheduler_output.scheduled_new_reqs
        cached = scheduler_output.scheduled_cached_reqs
        if new:
            request = new[0]
            prompt = request.prompt_token_ids
            if (
                len(new) != 1
                or cached.req_ids
                or request.req_id != request_id
                or self._request_id is not None
                or request.num_computed_tokens != 0
                or request.mm_features
                or request.prompt_embeds is not None
                or prompt is None
                or not len(prompt) == count == 128
            ):
                raise ValueError("PyPTO worker requires one complete text prompt of exactly 128 tokens")
            _validate_sampling(request.sampling_params)
            runner.reset()
            self._request_id = request_id
            tokens = prompt
        else:
            if (
                cached.req_ids != [request_id]
                or cached.resumed_req_ids
                or cached.num_computed_tokens != [runner.position]
                or self._request_id != request_id
                or self._previous_token is None
                or count != 1
            ):
                raise ValueError("PyPTO worker requires one-token decode for the active request")
            tokens = [self._previous_token]
        # Runner broadcasts the active owner's greedy token to every rank.
        token = self._forward(runner, tokens)
        self._previous_token = token
        return ModelRunnerOutput(
            req_ids=[request_id], req_id_to_index={request_id: 0}, sampled_token_ids=[[token]]
        )

    def _reset_acl_graphs(self) -> None:
        for wrapper in self._acl_graphs.values():
            self._reset_acl_graph(wrapper)
        self._acl_graphs.clear()

    def shutdown(self) -> None:
        runner = getattr(self, "_runner", None)
        if runner is not None:
            # Stop further forwards and make repeated worker shutdown idempotent.
            self._runner = None
            runner.close(self._reset_acl_graphs)
