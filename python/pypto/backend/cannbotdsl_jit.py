# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Content-identified CANNBotDSL bindings for ordinary JIT orchestration."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pypto.jit.external.contracts import TensorSpec
from pypto.jit.external.identity import _hash
from pypto.jit.external.validation import ContractError
from pypto.jit.specializer import SpecializeContext
from pypto.pypto_core import passes

from . import _a5_device_callable
from .cannbotdsl_runtime import lower
from .external_bridge import ExternalTask, RuntimeTarget
from .tmr_bridge import _CAPABILITIES

if TYPE_CHECKING:
    from pypto.jit.external.providers.cannbotdsl import CANNBotDSLProvider


@dataclass(frozen=True)
class CANNBotDSLBinding:
    """Strongly own the kernel until each specialization has exported its bytes.

    Static ND views stay packed. Dynamic views bind extents and outer strides
    at runtime with unit innermost stride. Each invocation checks 64-byte
    cache-line isolation, including graph replay.
    """

    provider: "CANNBotDSLProvider"
    kernel: object

    def prepare(
        self, context: SpecializeContext, platform: str, runtime: passes.RuntimeKind, output_dir: str
    ) -> None:
        self.attach_task(context, self.prepare_task(context, platform, runtime), output_dir)

    # Retain the original entry point so an adapter overriding prepare (even on
    # this class itself) keeps its one-phase semantics.
    _original_prepare = prepare

    def supports_content_cache(self) -> bool:
        return type(self).prepare is CANNBotDSLBinding._original_prepare and "prepare" not in vars(self)

    @staticmethod
    def task_identity(task: ExternalTask) -> tuple[str, ...]:
        return _a5_device_callable.task_identity(task)

    def prepare_task(
        self, context: SpecializeContext, platform: str, runtime: passes.RuntimeKind
    ) -> ExternalTask:
        if platform != "a5" or not (
            runtime == passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER or passes.is_host_build_graph(runtime)
        ):
            raise ContractError("CANNBotDSL JIT requires platform a5 and the TMR or host_build_graph runtime")
        request = _a5_device_callable.dynamic_nd_request(context, "CANNBotDSL")
        prepared = self.provider.prepare(self.kernel, request)
        if _hash(prepared.request) != _hash(request):
            raise ContractError("CANNBotDSL JIT provider returned a different request")
        host_graph = passes.is_host_build_graph(runtime)
        target = RuntimeTarget(
            "host_build_graph" if host_graph else "tmr",
            "1",
            request.target,
            frozenset({("cannbotdsl.device_callable", 1)}),
            _CAPABILITIES,
        )
        return lower(prepared, target)

    def attach_task(self, context: SpecializeContext, task: ExternalTask, output_dir: str) -> None:
        # The prepared digest already identifies these symbols. Static tasks
        # keep their existing preflight and descriptor ABI.
        dynamic = any(
            isinstance(p.type, TensorSpec)
            and any(isinstance(dim, str) for dim in (*p.type.shape, *p.type.strides))
            for p in task.prepared.contract.parameters
        )
        _a5_device_callable.attach_single_block(
            context, task, output_dir, "CANNBotDSL", check_cache_lines=dynamic
        )
