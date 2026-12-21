# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# pylint: disable=unused-argument
"""Code generation module for converting IR to PTO assembly (PTOCodegen)."""

from pypto.pypto_core import DataType
from pypto.pypto_core.ir import CoreType, Expr, Function, Program, Var
from pypto.pypto_core.passes import RuntimeKind

def _shmem_comm_layout() -> tuple[int, int, int, int, int, int, int, int]:
    """Return size, rank capacity, field offsets, and communication buffer alignment."""

def data_type_to_mlir(dtype: DataType) -> str:
    """Return the PTO MLIR spelling of an element data type."""

class VFHelper:
    """VPTO compilation unit for a VF helper, SIMT helper, or scalar GM access helper."""

    @property
    def kind(self) -> str: ...
    @property
    def symbol(self) -> str: ...
    @property
    def adapter_symbol(self) -> str: ...
    @property
    def source(self) -> str: ...
    @property
    def parameter_types(self) -> list[str]: ...
    @property
    def caller_parameter_types(self) -> list[str]: ...
    @property
    def parameter_effects(self) -> list[str]: ...
    @property
    def parameter_indices(self) -> list[int]: ...
    @property
    def capture_base_indices(self) -> list[int]: ...
    @property
    def capture_byte_offsets(self) -> list[int]: ...

class PTOCodegenBundle:
    """Execution artifacts owned by one PTO codegen invocation."""

    @property
    def caller_source(self) -> str: ...
    @property
    def helpers(self) -> list[VFHelper]: ...
    @property
    def entry_helpers(self) -> dict[str, list[str]]:
        """Sorted emitted InCore entries mapped to unique helper symbols in first-use order.

        Entries without helpers have empty lists. Shared VF/SIMT artifacts are
        stored once in ``helpers`` and referenced by symbol from each caller.
        """

class PTOCodegen:
    """Code generator that transforms PyPTO IR to PTO assembly (.pto format).

    Generates PTO ISA instructions from PyPTO IR, supporting:
    - Tile operations (binary, unary, scalar) -> PTO instructions (VADD, VMUL, etc.)
    - Control flow (for loops, if statements) -> FOR/ENDFOR, IF/ENDIF
    - SSA-style variable naming with % prefix
    - Proper type annotations (!pto.tile<...>, !pto.memref<...>)
    """

    def __init__(self) -> None:
        """Create a new PTO code generator."""

    def set_scalar_offset_program(self, program: Program) -> None:
        """Supply caller and launch facts for separately emitted kernel units."""

    def generate_bundle(
        self,
        program: Program,
        emit_tile_addr: bool = True,
        emit_source_loc: bool = True,
        diagnostic_only: bool = False,
        buffer_id_sync: bool = False,
    ) -> PTOCodegenBundle:
        """Generate all PTO modules, keeping VF/SIMT regions together for diagnostic output."""

    def generate(
        self,
        program: Program,
        emit_tile_addr: bool = True,
        emit_source_loc: bool = True,
    ) -> str:
        """Generate PTO assembly from PyPTO IR Program.

        Args:
            program: Input PyPTO IR Program
            emit_tile_addr: When True (default), emit the physical ``addr`` operand
                on ``pto.alloc_tile`` (ptoas ``--pto-level=level3``). When False,
                omit ``addr`` so the ptoas PlanMemory pass allocates instead
                (``--pto-level=level2``).
            emit_source_loc: When True (default), suffix every emitted operation
                with an MLIR ``loc("file":line:col)`` taken from the IR ``Span``,
                so ptoas diagnostics name the user's source instead of a line in
                the generated ``.pto``. When False, emit no locations.

        Returns:
            PTO assembly code string (.pto format) with instructions like tmul, tadd, FOR/ENDFOR, etc.

        Example:
            >>> from pypto import codegen
            >>> cg = codegen.PTOCodegen()
            >>> pto_code = cg.generate(program)
        """

class KernelRegistration:
    """Runtime tensor ABI and ID for a generated code unit."""

    @property
    def func_id(self) -> int: ...
    @property
    def code_name(self) -> str: ...
    @property
    def core_type(self) -> CoreType: ...
    @property
    def signature(self) -> list[str]: ...

class BuiltinSourceSpec:
    """Template artifact selected by codegen, with complete rendering variables."""

    @property
    def template_dir(self) -> str: ...
    @property
    def template_file(self) -> str: ...
    @property
    def output_path(self) -> str: ...
    @property
    def variables(self) -> dict[str, str]: ...

class CcuModule:
    """Native CCU source and ABI descriptor; sizes and alignment are in bytes."""

    @property
    def ccu_id(self) -> int: ...
    @property
    def template_dir(self) -> str: ...
    @property
    def variables(self) -> dict[str, str]: ...
    @property
    def wrappers(self) -> list[str]: ...
    @property
    def source(self) -> str: ...
    @property
    def entry_symbol(self) -> str: ...
    @property
    def parameter_size(self) -> int: ...
    @property
    def parameter_alignment(self) -> int: ...

class OrchestrationResult:
    """Result of orchestration code generation."""

    @property
    def code(self) -> str:
        """Generated C++ orchestration code."""
        ...

    @property
    def kernel_registrations(self) -> list[KernelRegistration]:
        """Distinct runtime registrations, in func_id order; code may be shared."""
        ...

    @property
    def builtin_sources(self) -> list[BuiltinSourceSpec]:
        """Template artifacts used by this callable, including shared headers."""
        ...

    @property
    def ccu_modules(self) -> list[CcuModule]:
        """Native modules in callable-local ID order; also supplies AIV wrapper IDs."""
        ...

    @property
    def orchestration_signature(self) -> list[str]:
        """Orchestration entry per-tensor ArgDirection names (scalars excluded), in orch_args tensor order."""
        ...

class BuiltinNextLevelSpec:
    """Builtin chip-callable variant requested by distributed host codegen."""

    @property
    def op_name(self) -> str:
        """Internal builtin op name, e.g. ``builtin.tensor.allreduce``."""
        ...

    @property
    def variant(self) -> str:
        """Runtime callable key and ``next_levels/<variant>`` directory name."""
        ...

    @property
    def entry_symbol(self) -> str:
        """C ABI-safe entry symbol name."""
        ...

    @property
    def template_dir(self) -> str:
        """Package-resource template directory handle."""
        ...

    @property
    def template_vars(self) -> dict[str, str]:
        """Template variables supplied by the builtin op codegen handler."""
        ...

class DistributedCodegen:
    """Distributed codegen for Linqu hierarchy runtime Python code."""

    def __init__(self) -> None:
        """Create a distributed code generator."""

    def generate(
        self,
        program: Program,
        chip_results: dict[str, OrchestrationResult] = {},
        host_tensor_indices: dict[str, list[int]] = {},
        use_calendar: bool = False,
    ) -> str:
        """Generate distributed Python code from IR Program.

        Args:
            program: The IR Program (after OutlineHierarchyScopes)
            chip_results: Generated CHIP artifacts; required for CCU registrations
            host_tensor_indices: HOST tensor slots for each CHIP callable
            use_calendar: Honor per-CHIP outer_calendar_hash overrides on A5 HBG

        Returns:
            Complete Python source code as a string
        """

    def get_ordering_token_counts(self) -> dict[str, int]:
        """Maximum number of trailing INOUT ordering tensors per CHIP callable."""
        ...

    def get_builtin_next_level_specs(self) -> list[BuiltinNextLevelSpec]:
        """Return builtin ``next_levels`` variants referenced by the generated host orchestration."""
        ...

def generate_orchestration(
    program: Program, func: Function, runtime: RuntimeKind | None = None
) -> OrchestrationResult:
    """Generate C++ orchestration code for a function.

    Uses simpler runtime API. This is backend-agnostic.

    Args:
        program: The IR Program containing all functions
        func: The orchestration function to generate code for
        runtime: Target runtime. Defaults to the active PassContext or the default runtime.

    Returns:
        OrchestrationResult with generated code and function metadata
    """

def infer_function_core_type(func: Function) -> CoreType:
    """Infer the core type (CUBE or VECTOR) of a function from its operations.

    Args:
        func: The function to infer core type for

    Returns:
        CoreType.CUBE or CoreType.VECTOR
    """

def collect_vars_from_shape_expr(expr: Expr) -> list[Var]:
    """Collect Vars from a tensor-shape expression in first-seen DFS order.

    Used by the Python kernel-wrapper codegen to recover dynamic dims from
    ``tensor->shapes[]``. The same walk drives the trailing ``%argN: index``
    params emitted onto the ``func.func`` signature, so the wrapper and the
    compiled function stay in lockstep by construction (single source of
    truth).

    Args:
        expr: Tensor-shape expression (a dim from ``TensorType.shape``).

    Returns:
        Vars in first-seen DFS order, deduped within this single call.
    """

def collect_tensor_shape_dyn_vars(func: Function) -> list[Var]:
    """Return ordered trailing shape arguments, excluding explicit scalar parameters."""

__all__ = [
    "data_type_to_mlir",
    "PTOCodegen",
    "BuiltinNextLevelSpec",
    "DistributedCodegen",
    "OrchestrationResult",
    "KernelRegistration",
    "CcuModule",
    "BuiltinSourceSpec",
    "collect_vars_from_shape_expr",
    "collect_tensor_shape_dyn_vars",
    "generate_orchestration",
    "infer_function_core_type",
]
