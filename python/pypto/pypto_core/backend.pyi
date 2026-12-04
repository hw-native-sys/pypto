# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Type stubs for backend module."""

from typing import ClassVar, overload

from pypto import ir
from pypto.pypto_core.sync import IsaMacroResources, ResourceCatalog

class BackendType:
    """Backend type for passes and codegen."""

    Ascend910: BackendType
    Ascend950: BackendType
    __members__: ClassVar[dict[str, BackendType]]
    """Every member, keyed by name — the canonical way to enumerate the enum."""
    @property
    def name(self) -> str:
        """The member name (e.g. ``"Ascend910"``)."""
        ...
    @property
    def value(self) -> int:
        """The underlying integer value of the enum member."""
        ...

class Mem:
    """Memory component."""

    def __init__(self, mem_type: ir.MemorySpace, mem_size: int, alignment: int) -> None: ...
    @property
    def mem_type(self) -> ir.MemorySpace: ...
    @property
    def mem_size(self) -> int: ...
    @property
    def alignment(self) -> int: ...

class Core:
    """Processing core."""

    def __init__(self, core_type: ir.CoreType, mems: list[Mem]) -> None: ...
    @property
    def core_type(self) -> ir.CoreType: ...
    @property
    def mems(self) -> list[Mem]: ...

class Cluster:
    """Cluster of cores."""

    @overload
    def __init__(self, core_counts: dict[Core, int], /) -> None:
        """Create a cluster from a core-counts map."""

    @overload
    def __init__(self, core: Core, count: int, /) -> None:
        """Create a cluster with a single core type repeated ``count`` times."""

    @property
    def core_counts(self) -> dict[Core, int]: ...
    def total_core_count(self) -> int: ...

class Die:
    """Die containing clusters."""

    @overload
    def __init__(self, cluster_counts: dict[Cluster, int], /) -> None:
        """Create a die from a cluster-counts map."""

    @overload
    def __init__(self, cluster: Cluster, count: int, /) -> None:
        """Create a die with a single cluster type repeated ``count`` times."""

    @property
    def cluster_counts(self) -> dict[Cluster, int]: ...
    def total_cluster_count(self) -> int: ...
    def total_core_count(self) -> int: ...

class SoC:
    """System on Chip."""

    @overload
    def __init__(self, die_counts: dict[Die, int], /) -> None:
        """Create a SoC from a die-counts map."""

    @overload
    def __init__(self, die: Die, count: int, /) -> None:
        """Create a SoC with a single die type repeated ``count`` times."""

    @property
    def die_counts(self) -> dict[Die, int]: ...
    def total_die_count(self) -> int: ...
    def total_cluster_count(self) -> int: ...
    def total_core_count(self) -> int: ...

class BackendHandler:
    """Per-backend behaviour dispatch interface.

    Encapsulates every behavioural difference between backends. Passes,
    codegen, and the Python runtime consume this interface rather than
    branching on :class:`BackendType` directly.
    """

    def support_ccu(self) -> bool:
        """Whether this backend supports compiler-side CCU lowering."""
        ...

    def get_pto_target_arch(self) -> str: ...
    def get_fixpipe_extract_error(self, call: ir.Call) -> str:
        """Return the target-specific FIXPIPE extract diagnostic, or an empty string."""
        ...

    def has_hardware_loop_evidence(self, qualification: ir.HardwareLoopQualification, artifact: str) -> bool:
        """Check final artifact evidence; unsupported targets return false."""
        ...

    def get_hardware_loop_profile(self) -> ir.HardwareLoopProfile:
        """Return target capabilities; eligibility does not imply final evidence."""
        ...

    def supports_reg_type(self, type: ir.RegType) -> bool:
        """Whether the target supports this logical VMI register type."""
        ...
    def get_launch_spec_core_count_method(self) -> str:
        """Return ``set_block_num`` for both supported backends and runtimes."""

    def get_default_sim_platform(self) -> str: ...
    def get_extra_ptoas_flags(self) -> list[str]: ...
    def honors_high_precision_algorithm(self) -> bool: ...
    def requires_gm_pipe_buffer(self) -> bool: ...
    def get_urma_scatter_scratch_bytes(self) -> int:
        """Return the per-dispatch GM scratch size in bytes for URMA Scatter descriptors."""
        ...
    def supports_runtime_bound_local_software_pipeline(self) -> bool:
        """Whether this backend enables local Vec software-pipeline lowering with runtime trip counts."""
        ...
    def supports_c2v_fixpipe_epilogue(self) -> bool:
        """Whether non-split C2V pipes support explicit FP32 output conversion and ReLU."""
        ...

    def supports_local_pipe_depth(self) -> bool: ...
    def get_c2v_consumer_ring_slot_count(self, slot_num: int, local_slot_num: int) -> int: ...
    def requires_split_load_tpop_workaround(self) -> bool: ...
    def requires_level3_tmp_scratch(self) -> bool: ...
    def requires_vto_c_fractal_adapt(self) -> bool: ...
    def requires_runtime_subblock_bridge(self) -> bool: ...
    def requires_no_split_dual_aiv_dispatch(self) -> bool: ...
    def splits_cube_to_vector_transport_in_hardware(self) -> bool: ...
    def get_gm_access_granularity_bytes(self) -> int: ...
    def get_l2_cache_line_bytes(self) -> int: ...
    def get_recommended_innermost_dim_bytes(self) -> int: ...
    def supports_vec_fp8_nz_gm_store(self) -> bool:
        """Whether plain FP8E4M3FN Vec NZ stores to matching NZ GM are supported."""
        ...
    def get_capacity_bytes(self, memory_space: ir.MemorySpace) -> int:
        """Return one SoC memory component's byte capacity, or 0 for an unmodeled space."""
        ...
    def get_sync_resource_catalog(self) -> ResourceCatalog:
        """Borrow this backend's immutable resource catalog without changing the active backend."""
        ...
    def supports_mat_to_bias_move(self, source_dtype: ir.DataType, bias_dtype: ir.DataType) -> bool: ...
    def get_l0_fractal_alignment(self) -> int: ...
    def get_l0c_m_alignment(self, accumulator_dtype: ir.DataType) -> int: ...
    def get_min_l0_tile_dim(self) -> int: ...

def get_buffer_elementwise_recipe_names() -> list[str]:
    """Return sorted logical names from the actual Buffer elementwise recipe table.

    Names identify implemented conversion recipes, not every dtype, layout,
    workspace, or precision form of the corresponding logical operator.
    Mutating this snapshot does not change the recipes.
    """
    ...

class OpSupportStatus:
    Supported: OpSupportStatus
    Unsupported: OpSupportStatus
    Unknown: OpSupportStatus

class OpSupportResult:
    @property
    def status(self) -> OpSupportStatus: ...
    @property
    def reason(self) -> str: ...
    @property
    def supported(self) -> bool: ...

class OpScratchStatus:
    """Outcome of a registered scratch query; Unknown means missing input information."""

    Required: OpScratchStatus
    NotRequired: OpScratchStatus
    Unknown: OpScratchStatus
    Unsupported: OpScratchStatus

class TileScratchSpec:
    """Read-only synthesis geometry for a Vec scratch tile, in elements."""

    @property
    def dtype(self) -> ir.DataType: ...
    @property
    def rows(self) -> int: ...
    @property
    def cols(self) -> int: ...

class OpScratchPlan:
    """Read-only query result; only Required carries a scratch spec."""

    @property
    def status(self) -> OpScratchStatus: ...
    @property
    def spec(self) -> TileScratchSpec | None: ...
    @property
    def reason(self) -> str: ...

class Backend:
    """Abstract backend base class."""

    def get_type_name(self) -> str: ...
    def get_arch_family(self) -> str:
        """Return the architecture family identifier."""
        ...
    def find_isa_macro_resources(self, name: str) -> IsaMacroResources | None:
        """Return symbolic signal claims, or None for an unregistered macro.

        Absence does not certify an unknown external implementation as signal-free.
        """
        ...
    def get_isa_macro_names(self) -> list[str]:
        """Sorted qualified macro names with registered signal occupancy for this target."""
        ...
    @overload
    def check_op_support(self, op_name: str) -> OpSupportResult:
        """Query operator registration on this backend."""
        ...
    @overload
    def check_op_support(self, call: ir.Call) -> OpSupportResult:
        """Check operator support for these operands."""
        ...
    def plan_op_scratch(
        self,
        op_name: str,
        source_dtype: ir.DataType | None = None,
        source_cols: int | None = None,
        *,
        target_dtype: ir.DataType | None = None,
        saturating: bool | None = None,
        source_tile: ir.TileType | None = None,
    ) -> OpScratchPlan | None:
        """Plan compiler-created scratch without consulting the global backend.

        An unregistered operator raises ValueError. None means the registered
        operator has no scratch rule, not that it needs no scratch. Missing
        physical dimensions can return Unknown. Cast uses source_tile for physical
        and valid geometry, target_dtype, and effective saturating (True means ON).
        source_dtype, when supplied, must agree with source_tile. Specs describe synthesis;
        they are not exact-shape requirements for caller-provided scratch.
        """

    def get_registered_op_names(self) -> list[str]:
        """Return registered operator names in sorted order, including target exclusions.

        Registration does not imply support for every operand type or layout.
        Mutating the returned snapshot does not change the backend registry.
        """

    def get_handler(self) -> BackendHandler: ...
    def export_to_file(self, path: str) -> None: ...
    @staticmethod
    def import_from_file(path: str) -> Backend: ...
    def find_mem_path(self, from_mem: ir.MemorySpace, to_mem: ir.MemorySpace) -> list[ir.MemorySpace]: ...
    def get_mem_size(self, mem_type: ir.MemorySpace) -> int: ...
    def get_core_count(self, core_type: ir.CoreType) -> int: ...
    @property
    def soc(self) -> SoC: ...

class Backend910(Backend):
    """910 backend implementation (singleton)."""

    @staticmethod
    def instance() -> Backend910:
        """Get singleton instance of 910 backend."""
        ...

class Backend950(Backend):
    """950 PTO backend implementation (singleton)."""

    @staticmethod
    def instance() -> Backend950:
        """Get singleton instance of 950 backend."""
        ...

class AscendKernelAbi:
    """Hidden parameters and wrapper adjustments for an Ascend kernel."""

    @property
    def uses_sdma_workspace(self) -> bool: ...
    @property
    def uses_deferred_completion(self) -> bool: ...
    @property
    def uses_urma_transfer(self) -> bool: ...
    @property
    def uses_raw_dispatch_args(self) -> bool: ...
    @property
    def uses_spmd_block_ops(self) -> bool: ...
    @property
    def uses_subblock_param(self) -> bool: ...
    @property
    def uses_l2_bypass_load(self) -> bool: ...
    @property
    def uses_l2_cache_offset(self) -> bool: ...
    @property
    def requires_dual_aiv_dispatch(self) -> bool: ...
    @property
    def fixed_subblock_id(self) -> int | None: ...
    @property
    def runtime_split_fifo_push_count(self) -> int: ...
    @property
    def runtime_split_fifo_pop_count(self) -> int: ...
    @property
    def needs_runtime_split_fifo_bridge(self) -> bool: ...
    @property
    def needs_runtime_aiv_lane_prologue_strip(self) -> bool: ...

def analyze_ascend_kernel_abi(func: ir.Function, backend: Backend | None = None) -> AscendKernelAbi:
    """Analyze the kernel ABI using the supplied backend or the current backend."""
    ...

def set_backend_type(backend_type: BackendType) -> None:
    """
    Set the global backend type.

    Must be called before any backend operations. Can be called multiple times
    with the same type (idempotent), but will raise an error if attempting to
    change to a different type.

    Args:
        backend_type: The backend type to use

    Raises:
        ValueError: If attempting to change an already-set backend type
    """
    ...

def get_backend_type() -> BackendType:
    """
    Get the configured backend type.

    Returns:
        The configured backend type

    Raises:
        ValueError: If backend type has not been configured
    """
    ...

def get_backend_instance(backend_type: BackendType) -> Backend:
    """
    Get the singleton :class:`Backend` instance for a specific
    :class:`BackendType` regardless of the global configuration.

    This is useful for callers that already know which backend they want
    (for example, :attr:`CompileOptions.backend_type` may differ from the
    globally-configured type when running multiple backends in sequence).
    """
    ...

def get_handler() -> BackendHandler:
    """
    Get the :class:`BackendHandler` for the currently configured backend.

    Raises:
        ValueError: If backend type has not been configured
    """
    ...

def get_input_tile_layout(op_name: str, input_index: int) -> ir.TileLayout | None:
    """
    Tile layout the configured backend requires for one input of an operator.

    ``ResolveBackendOpLayouts`` repairs an operand whose layout disagrees, so an
    operator whose PTOAS lowering addresses its operands linearly must constrain
    every tile input; one that reads the layout itself must constrain none.

    Args:
        op_name: Operator name, e.g. ``"tile.minimums"``
        input_index: Positional index of the input to query

    Returns:
        The required :class:`ir.TileLayout`, or None when that input is
        unconstrained (including when the operator declares no layout spec)

    Raises:
        ValueError: If backend type has not been configured
    """
    ...

def is_backend_configured() -> bool:
    """
    Check if backend type has been configured.

    Returns:
        True if set_backend_type() has been called, False otherwise
    """
    ...

def reset_for_testing() -> None:
    """
    Reset backend configuration (for testing only).

    WARNING: This function should ONLY be used in tests to reset the
    backend configuration between test cases. Do NOT use in production code.
    """
    ...
