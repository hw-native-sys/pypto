# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Type stubs for PyPTO IR Pass transformations."""

from collections.abc import Callable
from enum import Enum
from types import TracebackType
from typing import Any, overload

from pypto.pypto_core.backend import Backend, BackendType
from pypto.pypto_core.ir import Function, HardwareLoopProfile, HardwareLoopQualification, Program, Span, Stmt

class IRProperty(Enum):
    """Verifiable IR properties."""

    SSAForm = ...
    TypeChecked = ...
    NoNestedCalls = ...
    NormalizedStmtStructure = ...
    NoRedundantBlocks = ...
    SplitIncoreOrch = ...
    HasMemRefs = ...
    IncoreTileOps = ...
    AllocatedMemoryAddr = ...
    MixedKernelExpanded = ...
    ClusterOutlined = ...
    TileOps2D = ...
    TileMemoryInferred = ...
    BreakContinueValid = ...
    UseAfterDef = ...
    HierarchyOutlined = ...
    GraphOutlined = ...
    StructuredCtrlFlow = ...
    VectorKernelSplit = ...
    OutParamNotShadowed = ...
    NoNestedInCore = ...
    InOutUseValid = ...
    PipelineLoopValid = ...
    PipelineResolved = ...
    CallDirectionsResolved = ...
    TileTypeCoherence = ...
    InlineFunctionsEliminated = ...
    OrchestrationReferencesResolved = ...
    TensorViewCanonical = ...
    ArrayNotEscaped = ...
    CommDomainScopesMaterialized = ...
    DistTensorCtxMaterialized = ...
    RuntimeScopesMaterialized = ...
    AssignTypeSymmetry = ...
    ManualDepsOnSubmitOnly = ...
    ReturnParamsExplicit = ...
    UnrollResolved = ...
    AivSplitValid = ...
    HardSyncallOccupancyValid = ...
    IterArgCarryClassified = ...
    AccToGmStoreValid = ...
    FixpipeEpilogueValid = ...
    AtomicAddDtypeValid = ...
    AccCompactValid = ...
    GraphBoundaryLegalized = ...
    AccStorePhaseValid = ...
    NoScalarKernelReturn = ...
    AivSplitLoweredValid = ...
    BufferIR = ...
    TileStorageLegalized = ...
    TileStorageAllocated = ...
    RegScopeValid = ...
    HardwareLoopContractValid = ...
    SimtValid = ...
    SimtOutputsMaterialized = ...
    SimtSpecialized = ...
    AsyncHandleProvenance = ...
    ClosedTypeSymbols = ...
    RuntimeScopeLifetimeValid = ...
    BackendCapabilitiesValid = ...
    SignatureContractValid = ...
    AsyncSessionsMaterialized = ...

class IRPropertySet:
    """A set of IR properties backed by a bitset."""

    def __init__(self) -> None: ...
    def insert(self, prop: IRProperty) -> None: ...
    def remove(self, prop: IRProperty) -> None: ...
    def contains(self, prop: IRProperty) -> bool: ...
    def contains_all(self, other: IRPropertySet) -> bool: ...
    def union_with(self, other: IRPropertySet) -> IRPropertySet: ...
    def intersection(self, other: IRPropertySet) -> IRPropertySet: ...
    def difference(self, other: IRPropertySet) -> IRPropertySet: ...
    def empty(self) -> bool: ...
    def to_list(self) -> list[IRProperty]: ...
    def __str__(self) -> str: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...
    # Unhashable — IRPropertySet is mutable via insert/remove. Setting __hash__
    # to None makes hash() raise TypeError, matching Python's convention for
    # mutable value types (e.g. list, dict).
    __hash__ = None  # type: ignore[assignment]

class VerificationMode(Enum):
    """Controls when property verification runs."""

    NONE = ...
    BEFORE = ...
    AFTER = ...
    BEFORE_AND_AFTER = ...

class VerificationLevel(Enum):
    """Controls automatic pass and pipeline verification."""

    NONE = ...
    BASIC = ...
    ROUNDTRIP = ...

class AutoSyncStrategy(Enum):
    """PTOAS automatic synchronization policy. BUFID requires A5."""

    EVENT = 0
    BUFID = 1

class MemoryPlanner(Enum):
    """Selects who plans on-chip buffer memory."""

    PYPTO = ...
    DSA_RP = ...
    PTOAS = ...

class RuntimeKind(Enum):
    """Which Simpler runtime ABI a compilation targets."""

    TENSORMAP_AND_RINGBUFFER = ...
    """Task graph built on the AICPU, dependencies auto-derived through the TensorMap."""

    HOST_BUILD_GRAPH = ...
    """Host CPU builds the whole task graph up front; required for Graph Execution."""

def is_host_build_graph(kind: RuntimeKind) -> bool: ...
def runtime_kind_to_name(kind: RuntimeKind) -> str:
    """Application-facing runtime selection, e.g. ``"host_build_graph"``."""

def runtime_kind_from_name(name: str) -> RuntimeKind:
    """Parse an application-facing runtime selection into a :class:`RuntimeKind`."""

class DiagnosticPhase(Enum):
    """Controls when DiagnosticInstrument runs registered checks (warnings + perf hints)."""

    NONE = ...
    PRE_PIPELINE = ...
    POST_PASS = ...
    POST_PIPELINE = ...

class DiagnosticCheck(Enum):
    """Identifies a specific diagnostic check."""

    UnusedVariable = ...
    UnusedControlFlowResult = ...
    TileInnermostDimGranularity = ...
    OutParamWriteDropped = ...
    ScalarWriteLineShared = ...
    InParamWritten = ...

class DiagnosticCheckSet:
    """A set of diagnostic checks backed by a bitset."""

    def __init__(self) -> None: ...
    def insert(self, check: DiagnosticCheck) -> None: ...
    def remove(self, check: DiagnosticCheck) -> None: ...
    def contains(self, check: DiagnosticCheck) -> bool: ...
    def empty(self) -> bool: ...
    def difference(self, other: DiagnosticCheckSet) -> DiagnosticCheckSet: ...
    def union_with(self, other: DiagnosticCheckSet) -> DiagnosticCheckSet: ...
    def to_list(self) -> list[DiagnosticCheck]: ...
    def __str__(self) -> str: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...
    # Unhashable for the same reason as IRPropertySet — mutable via insert/remove.
    __hash__ = None  # type: ignore[assignment]

class DiagnosticCheckRegistry:
    """Registry of diagnostic checks (warnings + performance hints)."""

    @staticmethod
    def run_checks(
        checks: DiagnosticCheckSet, phase: DiagnosticPhase, program: Program
    ) -> list[Diagnostic]: ...
    @staticmethod
    def get_all_checks() -> DiagnosticCheckSet: ...
    @staticmethod
    def get_warning_checks() -> DiagnosticCheckSet: ...
    @staticmethod
    def get_perf_hint_checks() -> DiagnosticCheckSet: ...

def get_default_diagnostic_phase() -> DiagnosticPhase:
    """Get the default diagnostic phase (from PYPTO_WARNING_LEVEL env var, default: PrePipeline)."""

def get_verified_properties() -> IRPropertySet:
    """Get the set of properties automatically verified during compilation."""

def get_default_verification_level() -> VerificationLevel:
    """Get the default verification level (from PYPTO_VERIFY_LEVEL env var, default: Basic)."""

def verify_properties(
    properties: IRPropertySet,
    program: Program,
    pass_name: str,
) -> None:
    """Verify properties on a program and throw on errors."""

def get_default_verify_properties() -> IRPropertySet:
    """Get default property set for explicit verification."""

def get_structural_properties() -> IRPropertySet:
    """Get structural invariant properties."""

def verify_tensor_view_canonical(
    program: Program,
    require_materialized: bool = False,
) -> list[Diagnostic]:
    """Run the TensorViewCanonical verifier directly (RFC #1300 P2).

    Args:
        program: Program to verify.
        require_materialized: When False (default — weak mode), accept
            ``stride.empty()`` as implicitly packed canonical. When True
            (strict codegen-entry contract), reject empty stride.

    Returns:
        List of diagnostics; empty if the program is canonical.
    """

class Pass:
    """Opaque pass object. Do not instantiate directly - use factory functions."""

    def __call__(self, program: Program) -> Program:
        """Execute the pass on a program."""

    def get_name(self) -> str:
        """Get the name of the pass."""

    def get_required_properties(self) -> IRPropertySet:
        """Get properties required before this pass can run."""

    def get_produced_properties(self) -> IRPropertySet:
        """Get properties produced after this pass runs."""

    def get_invalidated_properties(self) -> IRPropertySet:
        """Get properties invalidated by this pass."""

class PassInstrument:
    """Abstract base class for pass instrumentation."""

    def get_name(self) -> str:
        """Get the name of this instrument."""
        ...

class VerificationInstrument(PassInstrument):
    """Instrument that verifies IR properties before/after passes."""

    def __init__(self, mode: VerificationMode) -> None:
        """Create a verification instrument with the given mode."""
        ...

class CallbackInstrument(PassInstrument):
    """Instrument that invokes callbacks before/after each pass."""

    def __init__(
        self,
        before_pass: Callable[[Pass, Program], None] | None = None,
        after_pass: Callable[[Pass, Program], None] | None = None,
        name: str = "CallbackInstrument",
    ) -> None:
        """Create a callback instrument with optional before/after callbacks."""
        ...

class DiagnosticInstrument(PassInstrument):
    """Instrument that runs registered diagnostic checks (warnings + perf hints)."""

    def __init__(self, checks: DiagnosticCheckSet = ...) -> None:
        """Create a diagnostic instrument running the given check set."""
        ...

class ReportInstrument(PassInstrument):
    """Instrument that names the directory pipeline artifacts are written to."""

    def __init__(self, output_dir: str) -> None:
        """Create a report instrument with output directory."""
        ...

    def get_output_dir(self) -> str:
        """Path of the directory that holds report files."""
        ...

class PassContext:
    """Context that holds instruments and pass configuration.

    When active, Pass.__call__ will run the context's instruments
    before/after each pass execution. Also controls automatic
    verification and the diagnostic channel (warnings + performance
    hints) for PassPipeline.
    """

    def __init__(
        self,
        instruments: list[PassInstrument],
        verification_level: VerificationLevel = VerificationLevel.BASIC,
        diagnostic_phase: DiagnosticPhase = DiagnosticPhase.PRE_PIPELINE,
        disabled_diagnostics: DiagnosticCheckSet = ...,  # default: {UnusedControlFlowResult}
        memory_planner: MemoryPlanner = MemoryPlanner.PYPTO,
        enable_pypto_l0c_double_buffer: bool = False,
        runtime: RuntimeKind = RuntimeKind.TENSORMAP_AND_RINGBUFFER,
        enable_buffer_ir: bool = True,
        enable_software_pipeline: bool = False,
        report_hardware_loops: bool = False,
        sync_strategy: AutoSyncStrategy = AutoSyncStrategy.EVENT,
    ) -> None:
        """Create a PassContext with instruments and pass configuration (incl. memory planner).

        ``enable_pypto_l0c_double_buffer`` remains a stored compatibility
        flag. Automatic L0C selection is independent of this flag. Explicit
        buffering declarations are preserved.

        ``runtime`` selects the target Simpler runtime ABI; its wire name is
        what lands in ``RUNTIME_CONFIG["runtime"]`` in the generated
        ``kernel_config.py``. Passes that legalize runtime-specific IR read it
        from the context.

        ``sync_strategy`` selects EVENT (default) or BUFID (A5 only).

        ``enable_buffer_ir`` defaults to true and selects supported whole kernels
        for Buffer IR. Unsupported kernels retain Tile; false selects Tile for all.

        ``enable_software_pipeline`` uses explicit prefetch and rotating slots for
        eligible pipeline loops. It requires ``PYPTO`` memory planning and cannot
        be combined with ``enable_buffer_ir``. The default keeps unroll lowering.
        """
        ...

    def __enter__(self) -> PassContext: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None: ...
    def get_verification_level(self) -> VerificationLevel:
        """Get the verification level for this context."""
        ...

    def get_diagnostic_phase(self) -> DiagnosticPhase:
        """Get the diagnostic phase gate for this context."""
        ...

    def get_disabled_diagnostics(self) -> DiagnosticCheckSet:
        """Get the diagnostic checks suppressed by this context."""
        ...

    def get_backend(self) -> Backend:
        """Return the configured backend; raise ValueError when none is configured."""
        ...

    def try_get_backend(self) -> Backend | None:
        """Return the configured backend, or None if no target has been selected."""
        ...

    def get_sync_strategy(self) -> AutoSyncStrategy:
        """Get the PTOAS synchronization policy (EVENT by default)."""
        ...

    def get_memory_planner(self) -> MemoryPlanner:
        """Get the memory planner selection for this context."""
        ...

    def get_runtime(self) -> RuntimeKind:
        """Get the target Simpler runtime ABI for this context."""
        ...

    def get_report_hardware_loops(self) -> bool: ...
    def get_hardware_loop_profile(self) -> HardwareLoopProfile: ...
    def get_hardware_loop_reports(self) -> list[HardwareLoopQualification]: ...
    def get_enable_buffer_ir(self) -> bool:
        """Whether supported whole kernels use Buffer IR."""
        ...

    def get_enable_software_pipeline(self) -> bool:
        """Get whether eligible pipeline loops use explicit software pipelining."""
        ...

    def get_enable_pypto_l0c_double_buffer(self) -> bool:
        """Return the legacy flag; it does not override the planner's dbC policy."""
        ...

    def get_instruments(self) -> list[PassInstrument]:
        """Get the instruments registered on this context."""
        ...

    @staticmethod
    def current_backend() -> Backend:
        """Use the active context or configured backend. Raise ValueError if no backend is configured."""
        ...

    @staticmethod
    def current() -> PassContext | None:
        """Get the currently active context, or None if no context is active."""
        ...

class PassPipeline:
    """A pipeline of passes executed in sequence."""

    def __init__(self) -> None:
        """Create an empty pipeline."""

    def add_pass(self, pass_obj: Pass) -> None:
        """Add a pass to the pipeline."""

    def run(self, program: Program) -> Program:
        """Execute all passes in sequence."""

    def get_pass_names(self) -> list[str]:
        """Get names of all passes."""

    def get_passes(self) -> list[Pass]:
        """Get copies of all passes in execution order."""

# Factory functions

def outline_reg_scopes() -> Pass:
    """Outline register scopes into synchronous device helpers before SSA conversion."""
    ...

def outline_simt_scopes() -> Pass:
    """Outline per-thread regions before SSA conversion."""

def specialize_simt_helpers() -> Pass:
    """Specialize SIMT helpers by dimensions and storage ABI; pass dynamic metadata explicitly."""

def materialize_simt_outputs() -> Pass:
    """Copy writable SIMT Tile inputs into dedicated output storage; preserve GM references."""

def init_mem_ref() -> Pass:
    """Create an init memref pass."""

def materialize_semantic_aliases() -> Pass:
    """Create the semantic must-alias materialization pass (loop-carry / in-place)."""

def verify_tile_storage(allocated: bool = False) -> Pass:
    """Verify canonical storage; allocated=True also checks effective address overlap."""

def memory_reuse() -> Pass:
    """Create a memory reuse pass."""

def allocate_memory_addr() -> Pass:
    """Create an allocate memory address pass."""

def fuse_create_assemble_to_slice() -> Pass:
    """Fuse tensor.create + tensor.assemble into tensor.slice in Orchestration functions."""

def fold_no_op_reshape() -> Pass:
    """Fold no-op tile.reshape assignments into Var-to-Var assignments."""

def normalize_return_order() -> Pass:
    """Create a return order normalization pass."""

class VerificationError:
    """Unified verification error information."""

    error_code: int
    message: str
    span: Span

class SSAErrorType(Enum):
    """SSA verification error types."""

    MULTIPLE_ASSIGNMENT = ...
    NAME_SHADOWING = ...
    ITER_ARGS_RETURN_VARS_MISMATCH = ...
    SCOPE_VIOLATION = ...

class TypeCheckErrorType(Enum):
    """Type checking error types."""

    TYPE_KIND_MISMATCH = ...
    DTYPE_MISMATCH = ...
    SHAPE_DIMENSION_MISMATCH = ...
    SHAPE_VALUE_MISMATCH = ...
    SIZE_MISMATCH = ...
    IF_CONDITION_MUST_BE_SCALAR = ...
    FOR_RANGE_MUST_BE_SCALAR = ...
    CONDITION_MUST_BE_BOOL = ...
    TENSOR_PADDING_MISMATCH = ...
    DISTRIBUTED_WINDOW_IDENTITY_MISMATCH = ...
    TILE_VIEW_MISMATCH = ...
    BUFFER_DESCRIPTOR_MISMATCH = ...
    TENSOR_LAYOUT_MISMATCH = ...
    ASYNC_HANDLE_MISMATCH = ...

def unroll_loops() -> Pass:
    """Create a loop unrolling pass that expands ForKind.Unroll loops at compile time."""

def skew_cross_core_pipeline() -> Pass:
    """Create the cross-core pipeline skew pass; runs immediately before ``lower_pipeline_loops``.

    For a mixed cube/vector ``pl.pipeline`` loop (``F > 1``) whose body has both a
    cross-core ``tile.tpush_*`` and ``tile.tpop_*``: a single-round-trip producer-role
    loop runs the producer one iteration ahead (produce(start) prologue + a
    ``ForKind.Sequential`` steady loop pairing produce(k)/consume(k-step) +
    consume(last) epilogue); a consumer-role or multi-round-trip loop demotes to a
    plain ``ForKind.Sequential`` loop (order-preserving — cross-core overlap comes
    from the peer's producer skew). The output is Sequential with no
    ``pipeline_stages`` marker, so ``lower_pipeline_loops`` and ``canonicalize_io_order``
    leave it untouched. Non-cross-core pipeline loops are left intact for
    ``lower_pipeline_loops``.
    """

def lower_pipeline_to_slots() -> Pass:
    """Create a pass that multi-buffers ``pl.pipeline`` loops via MemRef slots.

    Runs immediately before ``lower_pipeline_loops``. With ``PYPTO`` memory
    planning and ``enable_software_pipeline=True``, emits explicit preload,
    steady-state and drain phases using existing loops, MemRef slots and tile
    ops. The prefetch distance is ``stage - 1``; no new IR nodes are introduced.

    With ``PTOAS`` memory planning, preserves the existing same-iteration slot
    rotation: eligible top-level loads are rebound onto
    ``pl.MemRef(name, slots=F)[iv % F]`` without explicit prefetch. Accepted loops
    become ``ForKind.Sequential`` with ``pipeline_stages`` stripped. Declined
    loops remain intact for ``lower_pipeline_loops`` to replicate. The default
    ``PYPTO`` path remains unchanged when the software pipeline flag is off.

    Returns:
        Function-level pass
    """

def lower_pipeline_loops() -> Pass:
    """Create a tile-level lowering pass for ``pl.pipeline(N, stage=F)`` loops.

    Triggers when ``F > 1``. Replicates each loop body F times per outer
    iteration. Static bounds emit a bare ``SeqStmts`` tail flattened into the
    outer scope; dynamic bounds emit a cascaded ``IfStmt`` dispatch on ``rem``
    whose branch bodies are bare ``SeqStmts``. The produced outer loop keeps
    ``ForKind.Pipeline`` and downgrades ``pipeline_stages`` to ``1`` as the
    post-lowering marker for ``CanonicalizeIOOrder``. Keeping the (kind, attr)
    pair together preserves the bidirectional invariant ``PipelineLoopValid``
    so the IR survives print/parse round-trip. Re-running the pass sees
    ``factor == 1`` and skips (idempotent).
    """

def canonicalize_io_order() -> Pass:
    """Create an IO-order canonicalization pass, scoped to pipeline bodies.

    Performs a priority-aware stable topological sort over every ``SeqStmts``
    **inside a ``ForKind.Pipeline`` body** with four tiers: scalar-producing
    assigns (e.g. address arithmetic) lift first, then ``tile.load``, then
    remaining tile compute, and finally ``tile.store`` — all subject to the SSA
    dependency graph. Within replicated regions from ``lower_pipeline_loops``,
    sibling clones' input and output tiles become co-live, enabling ping-pong
    buffering once ``MemoryReuse`` runs. On exit, demotes the outer pipeline
    loop's kind to ``Sequential`` — ``ForKind.Pipeline`` must not survive past
    this pass.
    """

def ctrl_flow_transform() -> Pass:
    """Create a control flow structuring pass (eliminate break/continue)."""

def convert_to_ssa() -> Pass:
    """Create an SSA conversion pass."""

def outline_incore_scopes() -> Pass:
    """Create a pass that outlines InCore scopes."""

def deduplicate_outlined_kernels() -> Pass:
    """Reuse closed outlined kernels and exclusive Group bundles; preserve every dispatch."""

def outline_cluster_scopes() -> Pass:
    """Create a pass that outlines Cluster scopes to Group and standalone Spmd scopes to Spmd."""

def outline_hierarchy_scopes() -> Pass:
    """Create a pass that outlines Hierarchy scopes into level/role functions."""

def outline_graph_scopes() -> Pass:
    """Create a pass that outlines Graph scopes (``pl.graph``) into Graph functions."""

def convert_tensor_to_tile_ops() -> Pass:
    """Create a pass that converts tensor ops to tile ops in InCore functions."""

def optimize_orch_tensors() -> Pass:
    """Create a pass that optimizes tensor buffer usage in orchestration and InCore functions."""

def block_nz_tensor_views() -> Pass:
    """Create a pass that rewrites logical ``pl.NZ`` tensors into blocked NZ form.

    An NZ ``TensorType`` shape ``[B, R, C]`` becomes ``[B, C/c0, R/16, 16, c0]``
    and ``[R, C]`` becomes ``[1, C/c0, R/16, 16, c0]``, where ``c0`` is the
    number of elements in a 32-byte C0 line (``256 / dtype bits``) — the blocked
    rank-5 form pto-isa's ``Layout::NZ`` GlobalTensor requires. The leading slot
    is always present, so a rank-2 tensor gets a batch extent of 1 rather than a
    shorter shape. Every consuming ``tile.load`` has its offsets / shapes / valid_shape
    rewritten into blocked coordinates while its logical 2-D destination
    ``TileType`` is preserved.

    Must run after ``convert_tensor_to_tile_ops`` and **after**
    ``flatten_tile_nd_to_2d`` — it requires ``TileOps2D``, because blocking a
    load whose tile is still ND-rank yields a call whose type annotation and
    argument ranks cannot both be printed.
    """

def legalize_mx_scale_tensor_views() -> Pass:
    """Validate MX alignment and load windows, preserving logical rank-2 views for PTOAS.

    ZZ/NN retain their aligned complete-box windows. ``MX_A_ND`` keeps compact
    dynamic row bases and valid-row tails, with complete aligned scale pairs.
    """

def block_mx_scale_tensor_views() -> Pass:
    """Create a pass that physicalizes logical MX scale tensor views.

    ``MX_A_ZZ [M, G]`` and ``MX_B_NN [G, N]`` become the packed rank-5
    ``[1, block/16, group/2, 16, 2]`` form required by A5. The pass rewrites
    ``tile.load`` windows and ND/MX backing aliases while preserving logical
    tile result types. Symbolic offsets must be provably aligned and
    non-negative.

    ``MX_A_ND [M, G]`` instead remains row-major rank 2. Compact row bases and
    valid-row tails are preserved; the group axis must contain aligned pairs.

    Must run after ``flatten_tile_nd_to_2d`` and before
    ``materialize_tensor_strides``.
    """

def flatten_tile_nd_to_2d() -> Pass:
    """Create a pass that flattens ND tile ops to 2D in InCore functions."""

def legalize_tile_cast() -> Pass:
    """Create a pass that expands hardware-unsupported ``tile.cast`` pairs.

    ``pto.tcvt`` supports only a profile-dependent subset of (src, dst) dtype
    pairs. Each non-native cast is rewritten into the shortest chain of native
    casts for the active backend's ISA (e.g. on A5 ``INT32 -> FP16`` becomes
    ``INT32 -> FP32 -> FP16``). Already-native casts are left untouched.
    """

def auto_tile_matmul_l0() -> Pass:
    """Create a pass that auto-tiles static 2D ``tile.matmul`` family calls for L0.

    The active backend's roofline chooser selects
    ``(m, n, k, stationarity, dbC)``. K-split reductions use a 2-stage
    pipelined loop and peel a supported non-divisor aligned tail. Plain
    ``tile.matmul`` may also use an M/N grid with direct-GM placement or an
    on-chip Mat scratch for chained matmul consumers; compatible
    f32-to-bf16/f16 ``rint`` casts fold into the FIXPIPE writeback.

    Full-K grids support output-, A-, and B-stationary schedules. Automatic
    dbC is considered for eligible PYPTO BF16 direct stores to FP32.
    DSA_RP uses single C and PTOAS retains its existing selection. Eligible calls
    require static 2D operands with B in Mat and A in Mat or Vec. When the
    chooser returns the full ``(M, N, K)`` shape, no tiling rewrite is needed,
    although a chained result may still be remapped to Mat by the compatible
    cast-fold placement above. Other unsupported regimes are left untouched;
    useful deferred cases emit ``PerfHint`` diagnostics. ``tile.matmul_bias``
    is supported for Mat-resident matrix operands and an accumulator-typed
    bias: the bias is applied once on the first K block and a Mat-resident bias
    is reconstructed from single-use tensor loads separated from the call only
    by sibling loads, then moved to Bias as independent N windows. Candidate N is bounded by
    the backend bias-table capacity and the emitted pipeline replication depth
    for those Mat-backed windows. An already-Bias-resident source remains one
    external full-N slot and is never N-tiled.

    Already-L0 pipelines are not automatically marked for accumulator double
    buffering. Explicit buffering attributes are preserved.
    """

def canonicalize_tile_slice() -> Pass:
    """Create a pass that lowers Mat-resident ``tile.slice`` into ``tile.extract``.

    A ``tile.slice`` whose result tile is ``Mem.Mat`` (e.g. a batch-page slice
    emitted by ``FlattenTileNdTo2D`` when unrolling ``tile.batch_matmul``) has
    no standalone hardware lowering. This pass folds each such slice's offset
    into its consumer:

    * consumed by ``tile.extract`` — the extract reads the slice's source
      directly with the slice offset added into its index;
    * consumed by a ``tile.matmul`` family operand — the operand is replaced
      by a ``tile.extract(target_memory=Left|Right)``.

    The now-dead ``tile.slice`` is dropped, unifying Mat→Left/Right movement
    on ``tile.extract`` / ``pto.textract``.
    """

def infer_tile_memory_space() -> Pass:
    """Infer TileType memory spaces and safe stationary matmul residency.

    Besides assigning ``Vec``/``Mat``/``Left``/``Right``/``Acc`` and inserting
    required moves, the pass runs a focused internal transform for
    compiler-generated invariant GM→Mat matmul operand paths. The candidate
    caller storage must be created by ``tensor.create`` in root orchestration
    IR. K-tiled fanout may retain the whole GM→Mat panel while leaving
    K-dependent Left/Right staging inside its original pipeline. External
    inputs, Submit sites, and direct/external InCore entries decline.
    User-authored tile loads are never moved, and internal bridge provenance is
    consumed before the pass returns.
    """

def insert_mx_scale_addr() -> Pass:
    """Insert ``tile.tget_scale_addr`` before MX matmul consumers.

    Requires ``infer_tile_memory_space`` first so Left/LeftScale and
    Right/RightScale pairs are resolved. Rewrites each ``matmul_mx`` family
    call to consume the bound scale SSA. Bindings are never reused across MX
    consumers because ``tget_scale_addr`` mutates a shared physical scale
    buffer whose aliases are not represented by SSA identity.
    """

def materialize_tensor_strides() -> Pass:
    """Create the MaterializeTensorStrides pass (RFC #1300 §2.4).

    Walks every TensorType reachable from the program and rewrites any
    ``view.has_value() && view.stride.empty()`` slot to its packed canonical
    stride per ``BuildLogicalStridesFromLayout``. Bare TensorTypes are left
    untouched. Idempotent. Produces ``TensorViewCanonical`` so the registry
    auto-verifies after the pass runs.
    """

def resolve_backend_op_layouts() -> Pass:
    """Create a pass that repairs backend-required layouts for constrained tile ops."""

def expand_mixed_kernel() -> Pass:
    """Create a pass that expands mixed InCore functions into AIC + AIV + Group."""

def lower_auto_vector_split() -> Pass:
    """Preserve explicit AIV regions and localize boundary valid extents.

    Mixed function-level AUTO splitting is rejected. User computation shapes
    and addresses remain unchanged. The public name is retained for compatibility.
    """

def inject_gm_pipe_buffer() -> Pass:
    """Create a backend-gated pass that injects ``__gm_pipe_buffer`` for cross-core pipes.

    On backends whose cross-core pipe rides through GM (currently Ascend910), adds a
    ``__gm_pipe_buffer`` Out-tensor parameter to functions that issue ``initialize_pipe``
    ops and propagates it through callers. Orchestration functions materialize the
    buffer locally via ``tensor.create``. Ascend950 uses the same mechanism for its
    per-dispatch URMA Scatter descriptor scratch.
    """

def split_vector_kernel() -> Pass:
    """Create a pass that splits vector kernels based on SplitMode."""

def simplify() -> Pass:
    """Create a pass that simplifies expressions and statements using algebraic rules and bound analysis."""

def lower_composite_ops() -> Pass:
    """Decompose composite tile/distributed ops into primitive ops.

    Lowering rules are registered through the composite-lowering registry.
    Today the pass handles ``tile.sin`` / ``tile.cos``, packed ``tile.tquant_mx``,
    and explicit-signal InCore ``pld.tensor.allreduce``. Host-level allreduce is
    skipped here and lowered later by :func:`lower_host_tensor_collectives`.

    FP32-only for the trig rules. Non-FP32 inputs are rejected at
    op-construction time.

    Idempotent: registered rules emit ops that are not themselves in the
    dispatch table, so running the pass twice yields the same IR after the
    first run.
    """

def derive_call_directions() -> Pass:
    """Create a pass that derives per-argument :class:`ir.ArgDirection`.

    Walks each ``Function``'s body and writes ``Call.attrs['arg_directions']``
    based on callee :class:`ir.ParamDirection` and argument origin (function
    param vs. locally allocated tensor vs. scalar). Establishes the
    :class:`IRProperty.CallDirectionsResolved` post-condition, which is then
    auto-verified by the pipeline.
    """

def auto_derive_task_dependencies(analyze_auto_scopes: bool = False) -> Pass:
    """Create a pass that derives compiler-owned runtime-scope task dependencies.

    Runs after :func:`derive_call_directions` and writes
    ``Call.attrs['compiler_manual_dep_edges']`` for RAW/WAR/WAW hazards inside
    analyzed AUTO runtime scopes. User-written manual runtime scopes are
    skipped: they do not get compiler deps or automatic ``NoDep`` /
    ``OutputExisting`` direction rewrites.
    AUTO scopes are skipped by default; pass ``analyze_auto_scopes=True`` to
    analyze them without changing their runtime scope mode. Unanalyzable hazards
    keep AUTO tracking with partial compiler deps stripped. User-written
    ``deps=[...]`` entries stay in ``Submit::deps_``, preserving the
    ``ManualDepsOnSubmitOnly`` invariant for codegen.
    """

def expand_manual_phase_fence() -> Pass:
    """Create a pass that inserts dummy TaskId barriers for manual phase fences."""

def flatten_call_expr() -> Pass:
    """Create a pass that flattens nested call expressions."""

def lower_graph_for_runtime() -> Pass:
    """Convert Graph functions to Inline and remove Graph scope wrappers for TMR.

    Uses the current PassContext runtime. Leaves HBG Graphs available for recording.
    """

def inline_functions() -> Pass:
    """Create a pass that eliminates ``FunctionType.Inline`` functions.

    Splices the body of every ``Inline``-typed function into each call site,
    alpha-renaming locals and substituting formal params with actual args. The
    inline functions are then removed from the program so subsequent passes
    never observe Inline functions.

    Detects cycles in the Inline → Inline call graph and raises
    :class:`pypto.ValueError`. Multi-return inline functions emit
    ``LHS = MakeTuple([rets...])`` at the call site.
    """

def normalize_stmt_structure() -> Pass:
    """Create a pass that normalizes statement structure."""

def synthesize_allreduce_signals() -> Pass:
    """Synthesize private signal windows for host-level allreduce calls.

    Host orchestration calls written as ``pld.tensor.allreduce(target, op=...)``
    are normalized to the internal explicit-signal form by inserting ordinary
    ``pld.tensor.alloc_window_buffer`` and ``pld.tensor.window`` assignments
    before the call. Existing explicit-signal calls are preserved.
    """

def materialize_comm_domain_scopes() -> Pass:
    """Collect comm domains and materialise them as scope statements.

    For each ``@pl.program`` host_orch function, traces
    ``pld.tensor.alloc_window_buffer → pld.tensor.window → dispatch(device=r)``
    chains, constructs a :class:`WindowBuffer` per alloc, back-fills the
    ``DistributedTensorType.window_buffer_`` field on every ``pld.tensor.window``
    result Var, and wraps the host_orch body in nested
    :class:`CommDomainScopeStmt` nodes (one per inferred comm domain,
    outer = first declared, inner = last).

    Runs late in the default pipeline after
    :func:`synthesize_allreduce_signals` and before
    :func:`lower_host_tensor_collectives`, while the host dispatch chain is
    still intact.
    """

def materialize_async_sessions() -> Pass:
    """Collapse redundant ``pld.system.make_session`` calls onto a shared anchor.

    Keys a session by ``(engine, originating window)`` -- the distributed tensor
    its communication context was queried from, not the context value. Keeps the
    first call per key visible in a region as the anchor and redirects every
    dominated duplicate's result onto it, dropping the duplicate statement where
    its enclosing block allows. Never hoists or moves a call across a loop,
    branch, or ``ScopeStmt`` boundary.

    Also stamps each tile submission's completion mode and gives an event-only
    ``pld.system.wait_event`` the session its transfer was issued on.

    Runs after :func:`materialize_comm_domain_scopes` and before
    :func:`lower_host_tensor_collectives`.
    """

def lower_host_tensor_collectives() -> Pass:
    """Lower HOST collectives to per-rank dispatches with static mesh and ring AllReduce widths."""

def legalize_spmd_launches() -> Pass:
    """Guard potentially empty SPMD launches, requiring preallocated outputs."""
    ...

def lower_l2_tensor_collectives() -> Pass:
    """Lower managed collectives written in a CHIP/L2 orchestration body.

    The CHIP counterpart of :func:`lower_host_tensor_collectives`: instead of
    fanning the collective out into one chip dispatch per device (a nested L2
    orchestration task), the call is rewritten into a call to a synthesized AIV
    kernel backed by the same hand-written builtin template source. The kernel
    joins the caller's own task DAG, so ``compute -> collective -> consume`` is
    ordered by ordinary TensorMap dependencies.

    Mesh and ring ``pld.tensor.allreduce`` require an explicit INT32 signal and
    take a positive constant or runtime ``Scalar[INT16]`` width per rank. The
    kernel checks the signal layout against the bound communication domain.
    Ring supports FP32 Sum with one group of P signal columns per block in
    each of ``2*(P-1)+1`` rows for P ranks.

    Allgather with ``pld.CommEngine.CCU_SCHED`` or ``pld.CommEngine.CCU_MS`` lowers to a BF16 AIV wrapper
    and native CCU module on Ascend950 (2..64 ranks, straight-line CHIP only), with a local
    order token per CCU function. Host signatures stay unchanged.

    Runs before :func:`derive_call_directions` so the emitted call
    gets its argument directions and task edges derived like any kernel call.
    ``pld.tensor.indexed_all_to_all_v`` also lowers on this rail (A5 URMA only),
    with six tensor operands and a positive core_num. All AIVs
    share local copies between remote submission and CQ waits without sharing
    remote queues.
    ``pld.tensor.all_to_all_v`` accepts either a compile-time or a runtime
    ``core_num``. The first signal dimension must equal the destination
    communicator's rank count. Literal limits fold during lowering.
    """

def materialize_dist_tensor_ctx() -> Pass:
    """Materialize CommCtx parameters and arguments for DistributedTensor function parameters."""

def legalize_graph_boundary() -> Pass:
    """Make every ``FunctionType.Graph`` function legal to record and replay.

    Hoists each boundary scalar a Graph body *derives* out to its call sites.
    Under ``host_build_graph`` a boundary scalar carries its parameter origin.
    A value computed inside the region loses that origin and would be frozen at
    its first-call value on every later replay.

    Rejects oversized or empty tensor boundaries, runtime-allocated outputs,
    computed returns, nested graphs, and Graph dispatch predicates or SPMD launch
    specifications. Caller-supplied Out/InOut storage and parameter-alias returns
    are allowed. Explicit predecessors order the outer Graph invocation without
    entering its cached Definition. Its completion TaskId is valid for recording
    and replay and covers the whole invocation; recorded-local TaskIds cannot escape.
    """

def materialize_valid_shape_symbols() -> Pass:
    """Materialize a Scalar[INDEX] parameter per unbindable device-kernel valid_shape symbol.

    A ``pl.dynamic()`` symbol named only in a parameter's
    ``pl.TensorView(valid_shape=...)`` is neither a physical tensor dimension nor a
    scalar parameter, so a precompiled kernel never receives it. Adds the symbol
    as a leading ``Scalar[INDEX]`` parameter and passes the caller's actual extent
    at every call/submit site.
    """

def select_buffer_ir_functions() -> Pass:
    """Select supported whole kernels before Buffer storage legalization."""
    ...

def lower_tile_to_buffer() -> Pass:
    """Replace planned device Tile storage with explicit Buffer IR.

    Runs last, after storage legalization, address placement and signature materialization.
    The initial recipe covers dense static rank-2 Vec FP32 allocations, GM transfers,
    add/mul and copies in straight-line kernels, branches and loops. Unsupported recipes fail explicitly.
    Verifies storage closure even when automatic verification is disabled, and verifies
    BufferIR after conversion.
    """

def stamp_tfree_split() -> Pass:
    """Copy each cross-core tpop's split/pipe-id onto its matching tfree op.

    A ``system.tfree_to_ai{c,v}`` carries no split/id of its own; those live on
    the matching ``tile.tpop_from_ai{c,v}`` call. This pass stamps them onto the
    tfree op so codegen reads them directly. Covers mixed-kernel and explicit
    AIC/AIV tfrees. Runs late, before codegen.
    """

def materialize_runtime_scopes() -> Pass:
    """Materialize implicit orchestration scopes as explicit RuntimeScopeStmt nodes.

    For every ``FunctionType.Orchestration`` function, inserts AUTO
    ``RuntimeScopeStmt`` (``manual=False``) nodes wrapping the function body and
    each ``ForStmt`` / ``IfStmt`` branch body, while skipping insertion inside a
    manual ``RuntimeScopeStmt`` (the runtime forbids AUTO nested in MANUAL).
    Codegen then emits ``SIMPLER_SCOPE`` only from ``RuntimeScopeStmt`` nodes, 1:1
    with the IR.

    Runs last in the pipeline (after the final :func:`simplify`) so no other
    transform has to reason about the inserted scopes. Only Orchestration
    functions are touched.
    """

def classify_iter_arg_carry() -> Pass:
    """Classify ForStmt iter_arg carries and size TaskId array carries.

    For every ``FunctionType.Orchestration`` function, classifies each ``ForStmt``
    iter_arg as a **trivial** alias of its init value or a **rebind** needing a
    materialised mutable carry, and sizes ``Scalar[TASK_ID]`` array carries inside
    a ``pl.manual_scope`` from the constant trip count.

    The plan is stamped onto ``ForStmt.attrs``: ``iter_arg_rebind_<i>`` (bool, one
    per slot) and ``iter_arg_array_size_<i>`` (int, positive extents only).
    Orchestration codegen reads these attrs instead of re-deriving the
    classification from an alias-equivalence fixpoint over the loop body.

    Runs last, after :func:`materialize_runtime_scopes`, so the classified IR is
    exactly the IR codegen lowers.
    """

def insert_comm_fence() -> Pass:
    """Insert the ptoas data-before-signal markers (all via ``system.cacheinvalid``).

    The ``pld.system.notify`` itself needs no marker:

    * After each **local** publishing write — a ``tile.store`` or ``tensor.write``
      into a window-bound ``DistributedTensor`` (a peer can ``remote_load`` it), or
      a ``get`` into a window-bound local destination — a region
      ``system.cacheinvalid`` of the written region immediately followed by a GM
      ``system.fence``.
    * After each **remote** publishing write (``remote_store`` / ``put``) — only a
      GM ``system.fence``. Its peer-offset address is not yet expressible in the IR,
      so the peer-region cacheinvalid is emitted by the op's codegen as a workaround;
      the release fence is always an explicit ``system.fence`` op inserted here.
    * After each **opaque** publishing write — a ``Submit`` or a call to an
      unregistered user function (no single addressable region) — a conservative
      whole-GM ``system.cacheinvalid`` + ``system.fence``.
    * Signal waits acquire local GM. Completed GETs share one whole-GM invalidate
      before the next possibly cached payload access. A5 HOST_BUILD_GRAPH
      also acquires at entry to kernels using the scalar D-cache.

    The pass is idempotent.

    Runs last in the Default pipeline, after all statement-reordering passes, so the
    inserted markers stay adjacent through codegen.
    """

class NestedCallErrorType(Enum):
    """Nested call verification error types."""

    CALL_IN_CALL_ARGS = ...
    CALL_IN_IF_CONDITION = ...
    CALL_IN_FOR_RANGE = ...
    CALL_IN_BINARY_EXPR = ...
    CALL_IN_UNARY_EXPR = ...

class UseAfterDefErrorType(Enum):
    """Use-after-def verification error types."""

    USE_BEFORE_DEF = ...
    """Variable used before any definition in scope."""

def check_backend_support(program: Program, backend: Backend | BackendType | None = None) -> list[Diagnostic]:
    """Return source diagnostics without changing the configured backend."""

def verify_backend_capabilities(backend: Backend | BackendType | None = None) -> Pass:
    """Create a backend-capability verifier pass bound to an explicit backend (or active context if None)."""

class DiagnosticSeverity(Enum):
    """Severity level for diagnostics."""

    Error = ...
    Warning = ...
    PerfHint = ...

class Diagnostic:
    """Single diagnostic message from verification."""

    severity: DiagnosticSeverity
    rule_name: str
    error_code: int
    hint_code: str
    message: str
    span: Span

class PropertyVerifierRegistry:
    """Registry of property verifiers for IR verification."""

    @staticmethod
    def verify(properties: IRPropertySet, program: Program) -> list[Diagnostic]: ...
    @staticmethod
    def verify_or_throw(properties: IRPropertySet, program: Program) -> None: ...
    @staticmethod
    def generate_report(diagnostics: list[Diagnostic]) -> str: ...

def run_verifier(properties: IRPropertySet | None = None) -> Pass:
    """Create a verifier pass. Defaults to get_default_verify_properties() if None."""

class stmt_dependency_analysis:
    """Statement dependency analysis and InOut-use discipline check (RFC #1026 Phase 1)."""

    class StmtDependencyGraph:
        """Dataflow dependency graph over a region's top-level statements."""

        stmts: list[Stmt]
        def get_predecessors(self, stmt: Stmt) -> list[Stmt]:
            """Return the predecessor stmts of the given stmt in region order."""

    @staticmethod
    def build_stmt_dependency_graph(region: Stmt, program: Program | None = None) -> StmtDependencyGraph:
        """Build a dataflow dependency graph over a region's top-level stmts.

        When `program` is provided, the InOut-use discipline is checked first
        and any violation raises `pypto.Error` (VerificationError).
        """

    @staticmethod
    def check_inout_use_discipline(region: Stmt, program: Program) -> None:
        """Enforce the InOut-use discipline.

        Raises `pypto.Error` (VerificationError) on any violation so
        compilation halts rather than proceeding with unsound IR.
        """

class l0_tile_chooser:
    """Chooser for the L0 matmul design point by roofline cost model."""

    class Stationarity(Enum):
        """Which GEMM operand is pinned across the L0 tiling loops."""

        OutputStationary = 0
        AStationary = 1
        BStationary = 2

    class L0TileConfig:
        """Inputs to choose_l0_tile: problem dims + hardware + realizable-mask gates.

        ``max_n`` caps the logical N extent of a chosen tile, not the full
        problem N. ``max_n_pipelined`` may impose a tighter bound when N is
        used under one level of a full-K output-grid pipeline, while
        ``max_n_nested_pipelined`` covers two nested pipeline levels. A value
        of zero leaves the corresponding bound disabled.

        ``reduction_iterations`` counts source K blocks before one drain (zero
        means unknown, costed as a one-block lower bound without dbC).
        ``reduction_pipeline_stages`` describes enclosing operand storage
        replication, independently of that arithmetic count.
        ``independent_output_tiles`` reloads both operands per output reduction
        and excludes held-panel and dbC schedules not implemented by that route.
        ``model_direct_store_buffering`` compares the best single and double
        buffer schedules and keeps one buffer on ties. Nested output pipelines
        must fit the replicated odd inner tail in L0A or L0B. With uniform store
        pricing, compute savings must cover the cost of extra store issues.
        ``price_direct_store_edges`` uses actual boundary costs instead.
        """

        M: int
        N: int
        K: int
        reduction_iterations: int
        reduction_pipeline_stages: int
        independent_output_tiles: bool
        l0a_bytes: int
        l0b_bytes: int
        l0c_bytes: int
        bytes_a: int
        bytes_b: int
        bytes_c: int
        min_m: int
        min_n: int
        min_k: int
        align_m: int
        align_n: int
        align_k: int
        n_origin_alignment: int
        l0c_align_m: int
        box_align_m: int
        box_align_n: int
        max_n: int
        max_n_pipelined: int
        max_n_nested_pipelined: int
        allow_a_stationary: bool
        allow_b_stationary: bool
        allow_double_buffer_c: bool
        c_read: bool
        bw_a: float
        bw_b: float
        price_direct_store_edges: bool
        model_direct_store_buffering: bool
        bw_drain: float
        drain_fixed_cycles: float
        drain_row_cycles: float
        drain_penalty_cycles: float
        drain_c0_bytes: int
        mad_head: int
        mad_k_fractal_bytes: int
        mad_fp32_passes: int
        allow_padding: bool
        allow_k_boundary: bool
        def __init__(self) -> None: ...

    class L0TileResult:
        """Output of choose_l0_tile: the chosen design point plus diagnostics."""

        m: int
        n: int
        k: int
        estimated_traffic_bytes: int
        estimated_cost_cycles: int
        padded_compute_volume: int
        stationarity: l0_tile_chooser.Stationarity
        os_holds_a: bool
        double_buffer_c: bool
        perf_hint: str

    @staticmethod
    def choose_l0_tile(config: L0TileConfig) -> L0TileResult:
        """Pick an L0 GEMM schedule using the roofline model and buffering policy."""

__all__ = [
    "IRProperty",
    "IRPropertySet",
    "VerificationMode",
    "VerificationLevel",
    "AutoSyncStrategy",
    "MemoryPlanner",
    "DiagnosticPhase",
    "DiagnosticCheck",
    "DiagnosticCheckSet",
    "DiagnosticCheckRegistry",
    "DiagnosticInstrument",
    "get_verified_properties",
    "get_default_verification_level",
    "get_default_diagnostic_phase",
    "get_default_verify_properties",
    "get_structural_properties",
    "verify_properties",
    "verify_tensor_view_canonical",
    "Pass",
    "PassInstrument",
    "VerificationInstrument",
    "CallbackInstrument",
    "ReportInstrument",
    "PassContext",
    "PassPipeline",
    "init_mem_ref",
    "materialize_simt_outputs",
    "outline_simt_scopes",
    "outline_reg_scopes",
    "specialize_simt_helpers",
    "memory_reuse",
    "allocate_memory_addr",
    "fuse_create_assemble_to_slice",
    "fold_no_op_reshape",
    "stamp_tfree_split",
    "VerificationError",
    "SSAErrorType",
    "TypeCheckErrorType",
    "unroll_loops",
    "ctrl_flow_transform",
    "convert_to_ssa",
    "outline_incore_scopes",
    "outline_cluster_scopes",
    "deduplicate_outlined_kernels",
    "outline_hierarchy_scopes",
    "outline_graph_scopes",
    "convert_tensor_to_tile_ops",
    "optimize_orch_tensors",
    "block_nz_tensor_views",
    "block_mx_scale_tensor_views",
    "legalize_mx_scale_tensor_views",
    "flatten_tile_nd_to_2d",
    "legalize_tile_cast",
    "legalize_spmd_launches",
    "auto_tile_matmul_l0",
    "canonicalize_tile_slice",
    "infer_tile_memory_space",
    "insert_mx_scale_addr",
    "materialize_tensor_strides",
    "resolve_backend_op_layouts",
    "normalize_return_order",
    "expand_mixed_kernel",
    "lower_auto_vector_split",
    "inject_gm_pipe_buffer",
    "split_vector_kernel",
    "simplify",
    "lower_composite_ops",
    "materialize_dist_tensor_ctx",
    "legalize_graph_boundary",
    "materialize_valid_shape_symbols",
    "lower_tile_to_buffer",
    "select_buffer_ir_functions",
    "flatten_call_expr",
    "lower_graph_for_runtime",
    "inline_functions",
    "normalize_stmt_structure",
    "derive_call_directions",
    "auto_derive_task_dependencies",
    "expand_manual_phase_fence",
    "NestedCallErrorType",
    "UseAfterDefErrorType",
    "DiagnosticSeverity",
    "Diagnostic",
    "PropertyVerifierRegistry",
    "run_verifier",
    "PassProperties",
    "create_function_pass",
    "create_program_pass",
    "stmt_dependency_analysis",
    "l0_tile_chooser",
    "skew_cross_core_pipeline",
    "lower_pipeline_loops",
    "canonicalize_io_order",
]

class PassProperties:
    """Property declarations for a pass."""

    required: IRPropertySet
    produced: IRPropertySet
    invalidated: IRPropertySet

    @overload
    def __init__(self) -> None: ...
    @overload
    def __init__(
        self,
        required: IRPropertySet,
        produced: IRPropertySet,
        invalidated: IRPropertySet,
    ) -> None: ...
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Create pass properties, optionally with required/produced/invalidated sets."""

def create_function_pass(
    transform: Callable[[Function], Function],
    name: str = "",
    properties: PassProperties = ...,
) -> Pass:
    """Create a pass from a Python function-level transform.

    The transform receives a Function and returns a (possibly new) Function.
    The pass applies this transform to each function in the program.
    """

def create_program_pass(
    transform: Callable[[Program], Program],
    name: str = "",
    properties: PassProperties = ...,
) -> Pass:
    """Create a pass from a Python program-level transform.

    The transform receives a Program and returns a (possibly new) Program.
    """
