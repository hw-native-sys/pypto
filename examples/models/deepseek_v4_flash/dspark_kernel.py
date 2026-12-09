# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind rank-local DSpark KERNEL arguments to a vLLM worker's SHMEM window."""

from collections.abc import Mapping

import torch
import torch.distributed as dist
from pypto.ir.compiled_artifact import CompiledArtifact
from pypto.runtime.kernel.context import get_process_kernel_state
from pypto.runtime.shmem_gloo import acquire_gloo_shmem_window

from examples.distributed.gloo_shmem_utils import run_eager_kernel

from .runner import communication_templates


class DSparkRankKernel:
    """Keep symmetric buffers alive across decode steps in one initialized KERNEL worker."""

    def __init__(self, artifact: CompiledArtifact, group: dist.ProcessGroup, local_rank: int) -> None:
        self.artifact = artifact
        templates = communication_templates(artifact)
        self.window = acquire_gloo_shmem_window(
            rank=dist.get_rank(group),
            world_size=dist.get_world_size(group),
            device=f"npu:{local_rank}",
            slot_names=tuple(templates),
            slot_nbytes=tuple(t.nbytes for t in templates.values()),
            gloo_group=group,
        )
        self.slots = {
            name: self.window.as_torch_tensor(name, tuple(t.shape), t.dtype) for name, t in templates.items()
        }
        state = get_process_kernel_state()
        state.ensure_callable(artifact, state.require_config())
        for slot in self.slots.values():
            slot.zero_()
        # Remote writes may begin as soon as the first rank submits a step.
        torch.npu.current_stream(local_rank).synchronize()
        dist.barrier(group=group)
        metadata = artifact.metadata
        first_context = metadata.comm_context_bindings[0][0]
        self.info = {p.name: p for p in metadata.parameters[:first_context]}
        self.parameters = tuple(self.info)
        self.inputs = frozenset(self.parameters).difference(self.slots)

    def submit(self, values: Mapping[str, torch.Tensor | int]) -> None:
        """Enqueue one rank's step on the caller's current torch stream."""
        if self.inputs != values.keys():
            raise ValueError(
                f"Invalid DSpark arguments: missing={sorted(self.inputs - values.keys())}, "
                f"unexpected={sorted(values.keys() - self.inputs)}"
            )
        bound = (self.slots[name] if name in self.slots else values[name] for name in self.parameters)
        run_eager_kernel(self.artifact, *bound)
