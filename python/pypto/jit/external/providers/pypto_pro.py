# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Discover Pro kernels without importing the optional compiler for other programs."""

import importlib
import sys
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING

from pypto.jit.external.validation import ContractError

if TYPE_CHECKING:
    from pypto.jit.specializer import SpecializeContext
    from pypto.pypto_core.passes import RuntimeKind

    from ..discovery import JITDeclaration


class PyPTOProProvider:
    def discover(self, kernel: object) -> "JITDeclaration | None":
        if "pypto_pro" not in sys.modules:
            return None
        try:
            interop = importlib.import_module("pypto_pro.interop")
        except ImportError as error:
            if type(kernel).__module__.startswith("pypto_pro."):
                raise ContractError("PyPTO Pro requires a version with pypto_pro.interop") from error
            return None
        signature = interop.inspect_kernel(kernel)
        if signature is None:
            return None
        from ..discovery import JITDeclaration  # noqa: PLC0415

        return JITDeclaration(signature, _ProBinding(kernel, interop))


@dataclass(frozen=True)
class _ProBinding:
    kernel: object
    interop: ModuleType

    def prepare(
        self, context: "SpecializeContext", platform: str, runtime: "RuntimeKind", output_dir: str
    ) -> None:
        from pypto.backend._a5_device_callable import bind_single_block, static_nd_request  # noqa: PLC0415
        from pypto.backend.pypto_pro_hbg import prepare_task  # noqa: PLC0415
        from pypto.jit.external.contracts import TensorSpec  # noqa: PLC0415
        from pypto.pypto_core import passes  # noqa: PLC0415

        if platform != "a5" or not passes.is_host_build_graph(runtime):
            raise ContractError("PyPTO Pro requires A5 host_build_graph")
        request = static_nd_request(context, "PyPTO Pro")
        shapes = {p.name: p.type.shape for p in request.parameters if isinstance(p.type, TensorSpec)}
        exported = self.interop.export_device(self.kernel, shapes=shapes, arch="3510")
        bind_single_block(context, prepare_task(request, exported), output_dir, "PyPTO Pro")
