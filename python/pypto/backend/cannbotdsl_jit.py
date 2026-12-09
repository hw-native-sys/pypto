# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Owned, uncached CANNBotDSL bindings for ordinary JIT orchestration."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pypto.jit.external.validation import ContractError
from pypto.jit.specializer import SpecializeContext
from pypto.pypto_core import passes

from ._a5_device_callable import bind_single_block, static_nd_request
from .cannbotdsl_runtime import lower
from .external_bridge import RuntimeTarget
from .tmr_bridge import _CAPABILITIES

if TYPE_CHECKING:
    from pypto.jit.external.providers.cannbotdsl import CANNBotDSLProvider


@dataclass(frozen=True)
class CANNBotDSLBinding:
    """Strongly own the kernel until each specialization has exported its bytes.

    The first JIT subset accepts static, packed ND views occupying whole cache
    lines. These are requirements checked on every invocation, not facts inferred
    about caller storage. Complete input capture and cache reuse are separate work.
    """

    provider: "CANNBotDSLProvider"
    kernel: object

    def prepare(
        self, context: SpecializeContext, platform: str, runtime: passes.RuntimeKind, output_dir: str
    ) -> None:
        if platform != "a5" or not (
            runtime == passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER or passes.is_host_build_graph(runtime)
        ):
            raise ContractError("CANNBotDSL JIT requires platform a5 and the TMR or host_build_graph runtime")
        request = static_nd_request(context, "CANNBotDSL")
        prepared = self.provider.prepare(self.kernel, request)
        if prepared.request != request:
            raise ContractError("CANNBotDSL JIT provider returned a different request")
        host_graph = passes.is_host_build_graph(runtime)
        target = RuntimeTarget(
            "host_build_graph" if host_graph else "tmr",
            "1",
            request.target,
            frozenset({("cannbotdsl.device_callable", 1)}),
            _CAPABILITIES,
        )
        task = lower(prepared, target)
        bind_single_block(context, task, output_dir, "CANNBotDSL")
