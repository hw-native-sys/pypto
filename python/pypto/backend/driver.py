# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Code generation drivers selected by backend architecture family."""

from abc import abstractmethod
from typing import TYPE_CHECKING, Protocol, TypedDict

from pypto.pypto_core import backend as _backend_core
from pypto.pypto_core import ir as _ir_core
from pypto.pypto_core import passes as _passes

if TYPE_CHECKING:
    from typing_extensions import Unpack


class CompileDriverOverrides(TypedDict, total=False):
    kernel_entry_scalar_count: int
    sync_strategy: _passes.AutoSyncStrategy | None
    ccu_mode: str


class PartialCodegenError(RuntimeError):
    """Generation failed after producing files that can still be inspected."""

    def __init__(self, message: str, files: dict[str, str]) -> None:
        super().__init__(message)
        self.report = message
        self.files = files


class BackendCompileDriver(Protocol):
    @abstractmethod
    def generate(
        self,
        transformed_program: _ir_core.Program,
        output_dir: str,
        skip_ptoas: bool = False,
        *,
        memory_planner: _passes.MemoryPlanner | None = None,
        emit_source_loc: bool | None = None,
        dump_ptoas_passes: bool = False,
        runtime: _passes.RuntimeKind | None = None,
        allow_reg_spill: bool = True,
        **overrides: "Unpack[CompileDriverOverrides]",
    ) -> dict[str, str]:
        """Generate backend artifacts and return their contents by relative path."""

    @abstractmethod
    def multi_chip_orch_names(self, program: _ir_core.Program) -> set[str]:
        """Return the names of multi-chip orchestration functions in the program."""


class AscendPtoCompileDriver:
    def generate(
        self,
        transformed_program: _ir_core.Program,
        output_dir: str,
        skip_ptoas: bool = False,
        *,
        memory_planner: _passes.MemoryPlanner | None = None,
        emit_source_loc: bool | None = None,
        dump_ptoas_passes: bool = False,
        runtime: _passes.RuntimeKind | None = None,
        allow_reg_spill: bool = True,
        **overrides: "Unpack[CompileDriverOverrides]",
    ) -> dict[str, str]:
        from . import pto_backend  # noqa: PLC0415

        return pto_backend.generate(
            transformed_program,
            output_dir,
            skip_ptoas=skip_ptoas,
            memory_planner=memory_planner,
            emit_source_loc=emit_source_loc,
            dump_ptoas_passes=dump_ptoas_passes,
            runtime=runtime,
            allow_reg_spill=allow_reg_spill,
            **overrides,
        )

    def multi_chip_orch_names(self, program: _ir_core.Program) -> set[str]:
        from . import pto_backend  # noqa: PLC0415

        return set(pto_backend.multi_chip_orch_names(program))


_drivers: dict[str, BackendCompileDriver] = {}


def register_compile_driver(arch_family: str, driver: BackendCompileDriver) -> None:
    """Install or replace the driver for an architecture family."""
    _drivers[arch_family] = driver


def get_compile_driver(backend: _backend_core.Backend) -> BackendCompileDriver:
    family = backend.get_arch_family()
    if family == "ascend" and family not in _drivers:
        return _drivers.setdefault(family, AscendPtoCompileDriver())
    try:
        return _drivers[family]
    except KeyError:
        raise ValueError(f"No compile driver registered for architecture family {family!r}") from None
