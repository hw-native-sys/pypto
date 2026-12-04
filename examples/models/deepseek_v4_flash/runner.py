# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Rank-local DeepSeek model storage and precompiled KERNEL submissions."""

import json
import logging
from collections.abc import Callable
from pathlib import Path

import pypto.torch
import torch
import torch.distributed as dist
from pypto.ir.compiled_artifact import CompiledArtifact
from pypto.ir.param_info import _to_torch_dtype
from pypto.runtime.kernel.context import get_process_kernel_state
from pypto.runtime.shmem_gloo import acquire_gloo_shmem_window
from pypto.torch.launch import _load_native
from safetensors import safe_open

from examples.distributed.gloo_shmem_utils import load_eager_kernel, run_eager_kernel

from .weights import upload_packed_nz

logger = logging.getLogger(__name__)


def communication_templates(artifact: CompiledArtifact) -> dict[str, torch.Tensor]:
    """Validate all communication slot shapes and dtypes without allocating device memory."""
    metadata = artifact.metadata
    if not metadata.comm_context_bindings:
        raise ValueError("Missing explicit communication bindings")
    templates = {}
    for _, index in metadata.comm_context_bindings:
        param = metadata.parameters[index]
        dtype = _to_torch_dtype(param.dtype)
        if dtype is None:
            raise ValueError(f"Unsupported communication slot dtype: {param.name}: {param.dtype}")
        templates[param.name] = torch.empty(tuple(param.shape), dtype=dtype, device="meta")
    return templates


class Runner:
    """Share KV pools across prefill/decode and retain stable graph addresses."""

    def __init__(
        self,
        artifacts: Path,
        inputs: Path,
        sidecar: Path,
        rank: int,
        local_rank: int,
        *,
        runtime: str,
        capture: bool,
        gloo_group: dist.ProcessGroup,
    ) -> None:
        self.artifacts = artifacts
        self.inputs = inputs
        self.sidecar = sidecar
        self.rank = rank
        self.local_rank = local_rank
        runtime_names = {"hbg": "host_build_graph", "tmr": "tensormap_and_ringbuffer"}
        if runtime not in runtime_names:
            raise ValueError(f"Unknown DeepSeek runtime {runtime!r}; expected hbg or tmr")
        self.runtime = runtime
        self.runtime_name = runtime_names[runtime]
        self.capture = capture
        self.gloo_group = gloo_group
        self.position = 0
        self.state = None
        self.windows = []
        self.window_values = []
        self.programs = {
            "prefill": load_eager_kernel(artifacts / f"kernel-{runtime}-prefill-head"),
            "decode": load_eager_kernel(artifacts / f"kernel-{runtime}-decode"),
        }
        for phase, artifact in self.programs.items():
            if artifact.runtime_name != self.runtime_name:
                raise ValueError(
                    f"{phase} artifact uses {artifact.runtime_name!r}, expected {self.runtime_name!r} "
                    f"for requested runtime {runtime!r}"
                )
        self.window_templates = {phase: communication_templates(p) for phase, p in self.programs.items()}
        self.device = torch.device(f"npu:{local_rank}")
        self.npu = torch.npu
        self.stream = self.npu.Stream(device=local_rank)

    def load(self) -> None:
        prepared = {
            phase: torch.load(self.inputs / f"{phase}.pt", weights_only=True, mmap=True)
            for phase in ("prefill", "decode")
        }
        if prepared["prefill"]["caches"] != prepared["decode"]["caches"]:
            raise ValueError("Prefill and decode must share physical cache layer strides")
        global_metadata = json.loads((self.inputs / "global-metadata.json").read_text())
        if (
            global_metadata.get("format") != "pypto-deepseek-global-nz-v1"
            or global_metadata.get("source_fingerprint") != prepared["decode"]["fingerprint"]
        ):
            raise ValueError("Global weights must use the matching checkpoint and packed NZ layout")
        globals_ = torch.load(self.inputs / "global.pt", weights_only=True, mmap=True)
        self.embedding_cpu = globals_["embed_weight"]
        layouts = {}
        for program in self.programs.values():
            for parameter in program.metadata.parameters:
                if parameter.name in layouts and layouts[parameter.name] != parameter.layout:
                    raise ValueError(f"Inconsistent weight layout: {parameter.name}")
                layouts[parameter.name] = parameter.layout
        self.weights = {}
        with safe_open(self.sidecar, framework="pt", device="cpu") as packed:
            if packed.metadata().get("source_fingerprint") != prepared["decode"]["fingerprint"]:
                raise ValueError("Checkpoint sidecar fingerprint differs from prepared inputs")
            if packed.metadata().get("format") != "pypto-deepseek-v4-stacked-v3-nz":
                raise ValueError("Expected the validated NZ sidecar format")
            for name in packed.keys():
                self.weights[name] = self._upload(name, packed.get_tensor(name)[self.rank], layouts)
        for name, value in globals_.items():
            self.weights[name] = self._upload(
                name, value[self.rank] if name == "lm_head_weight" else value, layouts
            )
        zeros = torch.load(self.inputs / "cache-zero.pt", weights_only=True, mmap=True)
        self.caches = {name: value.to(self.device) for name, value in zeros.items()}
        self.buffers = {}
        for phase, data in prepared.items():
            self.buffers[phase] = {
                name: (value if name == "num_tokens_per_owner" else value[self.rank]).to(self.device)
                for name, value in data["host"].items()
            }
        pypto.torch.init(
            device=self.local_rank,
            runtime=self.runtime_name,
            ring_task_window=131072,
            ring_dep_pool=131072,
            # HBG retains the complete forward's intermediates in one heap.
            # TMR fixed 128-token prefill: sampled per-depth live spans were
            # 350/683/1015/738 MiB across eight ranks. Leave headroom while
            # avoiding an 8-GiB arena for every retained graph submission.
            ring_heap=(8 << 30)
            if self.runtime == "hbg"
            else tuple(mib << 20 for mib in (512, 1024, 1536, 1024)),
        )
        self.state = get_process_kernel_state()
        self.args = {}
        for phase, artifact in self.programs.items():
            self.state.ensure_callable(artifact, self.state.require_config())
            metadata = artifact.metadata
            bindings = metadata.comm_context_bindings
            if not bindings:
                raise ValueError(f"Missing explicit communication bindings: {phase}")
            templates = self.window_templates[phase]
            window = acquire_gloo_shmem_window(
                rank=self.rank,
                world_size=8,
                device=str(self.device),
                slot_names=tuple(templates),
                slot_nbytes=tuple(t.nbytes for t in templates.values()),
                gloo_group=self.gloo_group,
            )
            self.windows.append(window)
            window_values = {
                name: window.as_torch_tensor(name, tuple(t.shape), t.dtype) for name, t in templates.items()
            }
            self.window_values.extend(window_values.values())
            buffers = self.buffers[phase]
            values = {
                **self.weights,
                **self.caches,
                **buffers,
                **window_values,
                "my_rank": self.rank,
                "num_tokens": 1,
                # This runner accepts one fresh 128-token request on rank zero.
                "request_length": 128,
                "request_start": 0,
                "active_request_owner": 0,
                "x_out": buffers["hidden_out"],
                "hidden_states": buffers["hidden_out"],
                "group_base": 0,
                "tp_rank": self.rank,
                "done_epoch": 1,
            }
            logical = metadata.parameters[: bindings[0][0]]
            self.args[phase] = tuple(values[p.name] for p in logical)
        self.reset()
        dist.barrier(group=self.gloo_group)

    def _upload(self, name, value, layouts):
        result = upload_packed_nz(value, self.device) if layouts.get(name) == "NZ" else value.to(self.device)
        self.npu.synchronize()
        self.npu.empty_cache()
        logger.debug(f"Rank {self.rank} uploaded {name}")
        return result

    def reset(self) -> None:
        for tensor in (*self.caches.values(), *self.window_values):
            tensor.zero_()
        self.npu.synchronize()
        self.position = 0

    def prepare_step(self, tokens: list[int]) -> tuple[int, bool]:
        prefill = self.position == 0
        if (prefill and len(tokens) != 128) or (not prefill and len(tokens) != 1):
            raise ValueError("DeepSeek validation requires a 128-token prompt and one-token decode")
        if self.position + len(tokens) > 256:
            raise ValueError("DeepSeek validation context exceeds 256 tokens")
        buffers = self.buffers["prefill" if prefill else "decode"]
        if prefill:
            ids = torch.tensor(tokens, dtype=torch.int64)
            buffers["input_ids"].zero_()
            buffers["x_hc"].zero_()
            if self.rank == 0:
                buffers["input_ids"].copy_(ids)
                hidden = self.embedding_cpu[ids].float().unsqueeze(1).expand(-1, 4, -1)
                buffers["x_hc"].copy_(hidden)
        else:
            buffers["input_ids"][0] = tokens[0]
            buffers["position_ids"][0] = self.position
            buffers["kv_seq_lens"][0] = self.position + 1
            buffers["sampling_positions"].fill_(self.position)
        self.npu.synchronize()
        return len(tokens), prefill

    def submit_forward(self, n_tok: int, prefill: bool) -> torch.Tensor:
        phase = "prefill" if prefill else "decode"
        run_eager_kernel(self.programs[phase], *self.args[phase])
        return self.buffers[phase]["logits"]

    def finish_step(self, n_tok: int) -> int:
        self.stream.synchronize()
        phase = "prefill" if self.position == 0 else "decode"
        token = torch.zeros(1, dtype=torch.int64)
        if self.rank == 0:
            logits = self.buffers[phase]["logits"][0].cpu()
            if not torch.isfinite(logits).all():
                raise RuntimeError("DeepSeek produced nonfinite logits")
            token[0] = logits.argmax()
        # Only owner 0 has an active logit row. This is scheduler control data,
        # outside the model graph; all ranks need the same next input token.
        dist.broadcast(token, src=0, group=self.gloo_group)
        self.position += n_tok
        if not self.capture:
            self.state.drain()
        return int(token[0])

    def forward(self, tokens: list[int]) -> int:
        n_tok, prefill = self.prepare_step(tokens)
        with self.npu.stream(self.stream):
            self.submit_forward(n_tok, prefill)
        return self.finish_step(n_tok)

    def close(self, reset_graphs: Callable[[], None] | None = None) -> None:
        sync_error = None
        try:
            try:
                self.npu.synchronize()
            except RuntimeError as exc:
                # A fence can report an earlier asynchronous error. Require a
                # successful device-wide fence before destroying replayable graphs.
                sync_error = exc
                self.npu.synchronize()
            if reset_graphs is not None:
                reset_graphs()
        except BaseException as exc:
            # The worker process is exiting. Pin both the buffers and the graph
            # owner across Python finalization if use or destruction is unresolved.
            _load_native().retain_until_exit((self, reset_graphs))
            if self.state is not None:
                self.state.retain_shutdown_failure(exc)
            raise
        if self.state is not None:
            # close() also retires failed submissions before closing the worker.
            self.state.close()
        if sync_error is not None:
            raise sync_error
