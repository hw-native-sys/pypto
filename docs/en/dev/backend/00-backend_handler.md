# Backend extensions and lowering

> Tracking issue [#948](https://github.com/hw-native-sys/pypto/issues/948)

## Backend layers

The common `Backend` owns registered operator rules and identifies the
architecture family through `GetArchFamily()`. `Backend910` and `Backend950`
both return `"ascend"` and keep their serialized type names `"910"` and
`"950"`. An architecture can register immutable, typed extensions during
backend construction. Each extension must outlive its backend.
`GetExtension<T>()` returns a pointer or `nullptr`, while
`RequireExtension<T>()` returns a reference or raises `ValueError` naming
the target, family, and missing type.

The Ascend layer defines `AscendTargetSpec` in `backend/ascend/` and shares
one immutable spec per target. The op rules and extensions are available
through `PassContext::GetBackend()`. `PassContext::TryGetBackend()` returns
`nullptr` when no target is configured.

Concrete Ascend backends live in `backend/ascend/910/` and `backend/ascend/950/`.
Each registers its singleton getter, serialized type name, and enum name with
`BackendRegistry`. Enumeration follows enum value order independently of registration order.

## Choosing where a backend contract belongs

1. Put rules for an individual operator in `BackendOpInfo`, alongside its registration.
2. Give an optional feature or a domain subsystem its own read-only extension.
   Register optional features only on the targets that implement them.
3. Gate an entire lowering pass in `PopulateLoweringPasses`.
4. Keep toolchain, kernel ABI, memory geometry and target-wide parameter limits in
   `AscendTargetSpec`. Derive capability descriptors from existing extensions and
   op registrations. Add a target-spec field only when neither represents the fact.

## Ascend extensions

Both targets register the following contracts in `backend/ascend/`.

- `AscendTargetSpec::toolchain` describes PTOAS invocation, the simulator and
  launch API, explicit level-3 temporary scratch, and the precision selector.
  `CheckAscendIncoreDataTypeSupport` uses `supports_packed_fp4_incore` to check
  the packed FP4 carrier ABI. Only 950 supports the two packed FP4 formats.
  `kernel_abi` owns the wrapper and lane-dispatch contract, including the runtime
  subblock bridge and no-split dual-AIV dispatch. `memory` supplies GM access
  granularity, L2 cache line size, and the innermost-dimension hint threshold.
- `AscendCastSpec::edges` lists directed, single-instruction TCVT conversions for cast legalization.
- `AscendL0Spec` supplies cube tiling constraints, accumulator alignment,
  Mat scratch precision, and the calibrated `AscendL0CostModel`. The tile
  chooser and physical allocator use the same L0C alignment rule.
  `SupportsMatToBiasMove` checks source and bias dtypes. The Acc-to-NZ GM
  store limit `acc_to_nz_gm_store_max_cols` is 4095 columns on both 910 and 950.
  `AscendFixpipeSpec` describes the writeback conversion modes, including
  scaled FP32-to-FP32 TSTORE on 950 (not TMOV, TINSERT or TEXTRACT).
- `OpCostModel` exposes the same calibration through `EstimateOpCost(call, backend)`.
  The result carries an optional pipe and an optional cycle count. A view
  can have zero local work. An unpriced instruction can still have a known
  pipe. Preserve its access and ordering constraints. Scheduling and waits
  are outside the estimate.
  `EstimateInPlaceCopySavings` returns the copy component of this estimate.
  For `tile.fillpad` only the valid rectangle is copied. The padding writes
  remain in both forms. Callers decide whether aliasing is legal.
  `EstimateFunctionCallCost` uses distinct UB arguments to approximate traffic
  for an outlined 950 VF. It does not infer the VF instruction count.
- `AscendCrossCoreSpec` describes transport and local rings, transfer layout,
  Fixpipe epilogues, and synchronization workarounds. The pure transfer-view
  and consumer-ring planners take this spec explicitly.
- `sync::ResourceCatalog` supplies event, signal, and buffer-credit pools.
  `sync::FindResourceCatalog(target)` looks up the catalog by its target name
  across `GetBuiltInBackends()`, independently of the configured backend.

For optional features, test `GetExtension<T>()` before reading the contract.
A null result means the target does not support that feature.

- **910** registers `AscendBufferIrSpec` for Buffer IR selection, conversion,
  and indexed operations, and `AscendLocalSoftwarePipelineSpec` for runtime-bound loops.
- **950** registers `AscendSimtSpec` for block dimensions, thread limits, and
  register tiers, `AscendRegSpec` for RegScope, VF, and legal register types,
  `AscendUrmaSpec` for WQE staging in UB, `AscendMxSpec` for scale addressing, and `AscendFlatGatherSpec` for full-tile
  2D flat-index gather. Without the gather extension, lowering processes one row at a time.

The architecture-neutral `HardwareLoopCapability` lives in `backend/common/`.
`PassContext::GetHardwareLoopProfile()` returns its profile when registered.
Both built-in targets use the default unsupported profile for generic loops. Ascend950 also
exposes `ir.hardware_loop` through `AscendRegSpec` because VPTO VF lowering implements
`pl.hardware_loop` inside `pl.reg_scope()`. Ascend910 has neither extension.

## Ascend kernel ABI

`AscendTargetSpec` holds the PTOAS target and flags, simulator platform,
launch API, and target-specific kernel ABI choices.

`AnalyzeAscendKernelAbi(func, backend)` walks the function body once and
reports the hidden parameters and wrapper adjustments. PTO codegen and the
Python wrapper use the same result to agree on which arguments to append
after the user-derived arguments. The order is raw dispatch args, the SDMA
workspace, the L2 alias offset, and SPMD block and subblock identity. On
`Backend910`, bypassing loads use the runtime L2 alias offset, and eligible
split AIV FIFO calls use the runtime lane. On `Backend950`, the wrapper strips
the PTOAS single-lane prologue guard for dual-dispatched AIV kernels that
read the runtime lane.

## Building the lowering pipeline

`PassManager` builds the 17 frontend and tensor passes, then calls
`Backend::PopulateLoweringPasses(pipeline, options)`. Both Ascend backends share a recipe.
With Buffer IR enabled, every planner verifies storage before address allocation.
PTOAS skips allocation and the allocated-storage verifier. DSA_RP and PTOAS both skip
legacy memory reuse. The default backend implementation appends zero passes.

Pass an explicit backend to `PassManager.get_strategy(backend=target)` to select its recipe.
Otherwise the manager uses the active context or configured backend. Inspecting a standalone
pipeline before target selection uses the 910 recipe and leaves global configuration unset.

## Frontend support contract

Each backend publishes open `BackendCapability` descriptors through `GetCapabilities()`. The IR dialect owns `ir.*` IDs. Architecture families own their own namespaces. `HasCapability(id)` returns false for unknown IDs. Python enumerates `get_built_in_backends()` and reads these same descriptors.

Name and call queries resolve codegen registrations first, frontend support rules second, then the family’s `CheckLoweredOpSupport`. Register a rule for a composite operation before it is lowered. A name-only query passes a null call. Use `CheckTypeSupport`, `CheckStmtSupport` and `CheckFunctionSupport` for types, scopes and signatures. `Unsupported` carries a diagnostic reason. Return `Unknown` for evidence that becomes available after lowering.

## Registered operator rules

`Backend::CheckOpSupport(op_name)` checks availability on the selected backend.
`Backend::CheckOpSupport(call)` also evaluates the registered operand rule, when present.
The shared registrations in `src/backend/ascend/pto_ops_*.cpp` bind `AscendPtoTarget`
when each backend registers its operators. For example, both targets register
`tile.cmps`, but only A5 implements INT32 ordering comparisons.

```python
from pypto import backend

target = backend.get_backend_instance(backend.BackendType.Ascend910)
result = target.check_op_support("tile.matmul_mx")
assert result.status == backend.OpSupportStatus.Unsupported
assert not result.supported
# target.check_op_support(call) checks an existing ir.Call and returns the same result type.
```

`OpSupportResult.reason` explains a rejection or missing information (`Unknown`).
A supported query has an empty reason. The C++ allocator queries
`Backend::GetOpAliasRule(call)` for input indices that must stay disjoint from the output.
An absent rule or absent index list uses the IR operator defaults. An explicit empty
list adds no restrictions. A5 PReLU forbids indices 0 and 1. Cast forbids index 0
for widening on both targets and narrowing on A2/A3.

`tile.sel` and `tile.sels` register their scratch planners in
`BackendOpInfo::scratch_plan_func`; TSELS also registers its existing dtype and
MemRef alias checks in `validate_func`. `PTOCodegen` invokes the validator before
Tile PTO emission. Both backends share `pto_ops_select.cpp`, with target-local
rules bound once at registration.

Passes use `PassContext::GetBackend()` to query operator rules. This accessor
retains the existing global target resolution; it does not introduce per-context
target ownership. Standalone select lowering with no configured backend retains
its historical A5 scratch geometry and ungated dtype behavior.

```python
from pypto import DataType, backend

target = backend.get_backend_instance(backend.BackendType.Ascend910)
plan = target.plan_op_scratch("tile.sels", DataType.FP16, source_cols=128)
# Required: FP16 [1, 128], one physical source row.
```

`Required` carries a read-only `TileScratchSpec` in element units; `NotRequired`
explicitly means no scratch. `Unknown` means necessary input information is
missing, and `Unsupported` rejects a candidate. A registered op without a
planner returns `None`; an unregistered op raises an error. No query reads the
global target, creates IR, or allocates memory.

Synthesis and explicit operands remain distinct: caller-owned scratch is passed
through unchanged, including A5 placeholders with other dtypes. This migration
preserves existing compiler checks; it does not add exact scratch-geometry
validation or change PTOAS checks. Memory allocation and the existing IR
workspace/alias metadata remain responsible for lifetime and reuse decisions.

### Cast scratch rules

`tile.cast` registers its scratch planner with `f_plan_scratch` alongside codegen
in `pto_ops_cast.cpp`. The rule captures the target during registration. `InitMemRef` and codegen both call
`Backend::PlanOpScratch("tile.cast", request)`.

Cast queries take `source_tile` (the immutable physical and valid geometry),
`target_dtype`, and the effective `saturating` flag. A separately supplied
`source_dtype` must agree with the tile. Missing inputs or dynamic geometry
needed for sizing return `Unknown`; invalid rank returns `Unsupported`.
Consumers report errors at the call span. A5, native conversion pairs, and
saturating conversions return `NotRequired` without requiring static geometry.

```python
from pypto import ir

source = ir.TileType([4, 128], DataType.FP32, tile_view=ir.TileView(valid_shape=[3, 96]))
plan = target.plan_op_scratch(
    "tile.cast", source_tile=source, target_dtype=DataType.INT16, saturating=False
)
# Required: INT8 [1, 1152], including the physical row pitch for partial validity.
```

PyPTO and DSA-RP materialize the returned spec in `InitMemRef`; PTOAS retains
ownership of implicit scratch. Codegen supplies static-valid views for the
scratch-backed casts. Caller-provided tmp operands are preserved, rather than
checked against the compiler's synthesis recipe.

## Memory capacity

`Backend::GetMemSize(space)` and `backend.get_mem_size(space)` return the byte capacity of the
first matching memory component in the backend’s SoC, or zero for an unmodeled space.
Core and die counts do not multiply this per-component limit.

## Adding a backend

1. Add a concrete backend under its architecture family and register its singleton in its translation unit.
2. Register op rules and immutable extensions. Override the lowering hook to append target passes.
3. Register a Python compile driver using `register_compile_driver(arch_family, driver)` from
   `pypto.backend.driver`. Its `generate` method returns the artifact file map and
   `multi_chip_orch_names` identifies orchestration entries. The Ascend driver is loaded on demand.

## Python access

Pass an explicit backend to analyze an Ascend function independently of the
global configuration. Omitting the backend uses the configured target.
`try_get_backend()` returns `None` before target selection.

```python
from pypto.pypto_core import backend, passes

target = backend.get_backend_instance(backend.BackendType.Ascend950)
target.get_arch_family()  # "ascend"
target.get_type_name()   # "950"
target.get_target_name()  # "a5"
spec = backend.get_ascend_target_spec(target)
assert spec is not None and spec.pto_target_arch == "a5"

ctx = passes.PassContext([])
configured = ctx.try_get_backend()

# func is an ir.Function, for example from a lowered program.
abi = backend.analyze_ascend_kernel_abi(func, backend=target)
abi.uses_subblock_param
abi.needs_runtime_aiv_lane_prologue_strip
```
