# Backend extensions and BackendHandler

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

`BackendHandler` is the legacy dispatch interface. `Backend910` and
`Backend950` expose the `Ascend910Handler` and `Ascend950Handler` singletons
through `GetHandler()`. Existing pass callers use
`PassContext::GetBackendHandler()`. The 40 business virtual methods are frozen.
New backend behavior belongs in an architecture-specific extension or a
registered op rule. The `check-backend-boundaries` hook enforces the freeze,
the common backend include boundary, and the exact per-file count of
remaining direct target checks.

## Choosing where a backend contract belongs

1. Put rules for an individual operator in `BackendOpInfo`, alongside its registration.
2. Give an optional feature or a domain subsystem its own read-only extension.
   Register optional features only on the targets that implement them.
3. Gate an entire lowering pass in `PopulateLoweringPasses`.
4. Reserve `AscendTargetSpec` for core target identity. Its three parts are
   `toolchain`, `kernel_abi`, and `memory`. Keep domain-specific workarounds with
   their subsystem so the target spec never needs a general `quirks` field.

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
  store limit `acc_to_nz_gm_store_max_cols` is 4095 columns on 910 and zero on 950.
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
  `AscendUrmaSpec` for descriptor scratch, `AscendMxSpec` for scale addressing, and `AscendFlatGatherSpec` for full-tile
  2D flat-index gather. Without the gather extension, lowering processes one row at a time.

The architecture-neutral `HardwareLoopCapability` lives in `backend/common/`.
`PassContext::GetHardwareLoopProfile()` returns its profile when registered.
Both built-in targets currently use the default unsupported profile.

## Ascend kernel ABI

`AscendTargetSpec` holds the PTOAS target and flags, simulator platform,
launch API, and target-specific kernel ABI choices. The corresponding handler
getters read the same specs.

`AnalyzeAscendKernelAbi(func, backend)` walks the function body once and
reports the hidden parameters and wrapper adjustments. PTO codegen and the
Python wrapper use the same result to agree on which arguments to append
after the user-derived arguments. The order is raw dispatch args, the SDMA
workspace, the L2 alias offset, and SPMD block and subblock identity. On
`Backend910`, bypassing loads use the runtime L2 alias offset, and eligible
split AIV FIFO calls use the runtime lane. On `Backend950`, the wrapper strips
the PTOAS single-lane prologue guard for dual-dispatched AIV kernels that
read the runtime lane.

## Legacy handler interface

Passes use `PassContext::CurrentBackend()` for typed extensions and
`PassContext::CurrentBackendHandler()` for handler methods. Both use the active
context when present and the configured backend when a pass runs standalone.
A lookup without a configured backend raises `ValueError`.

| Method | Purpose | `Backend910` | `Backend950` |
| ------ | ------- | ------------ | ------------ |
| `SupportCcu()` | Queries the `CcuCollectiveSupport` backend extension | `false` | `true` |
| `GetPtoTargetArch()` | `module attributes {pto.target_arch = "..."}` | `"a2a3"` | `"a5"` |
| `GetSyncResourceCatalog()` | Immutable [synchronization resource facts](01-sync_resources.md) owned by this backend | A2/A3 pools | A5 pools |
| `GetLaunchSpecCoreCountMethod()` | runtime API name for the logical block count on `launch_spec` | `"set_block_num"` | `"set_block_num"` |
| `GetDefaultSimPlatform()` | default simulator platform | `"a2a3sim"` | `"a5sim"` |
| `GetExtraPtoasFlags()` | extra ptoas flags | `["--pto-arch", "a3"]` | `["--pto-arch", "a5"]` |
| `HonorsHighPrecisionAlgorithm()` | PTO-ISA selects a distinct algorithm from the `precisionType` attribute that `high_precision=True` emits; when false, both PTO emitters (Tile op callbacks and Buffer IR) warn that the request is dropped | `false` | `true` |
| `RequiresGMPipeBuffer()` | inject GM-backed pipe slot in `ExpandMixedKernel` | `true` | `false` |
| `GetUrmaScatterScratchBytes()` (`get_urma_scatter_scratch_bytes()`) | per-dispatch GM scratch size in bytes for URMA Scatter descriptors | `0` | `4608` |
| `SupportsRuntimeBoundLocalSoftwarePipeline()` | enable local Vec software-pipeline lowering for runtime trip counts | `true` | `false` |
| `SupportsLocalPipeDepth()` | local consumer depth can differ from the cross-core transport ring depth | `true` | `false` |
| `RequiresSplitLoadTpopWorkaround()` | MemoryReuse load + tpop_from_aic in-place hazard guard | `true` | `false` |
| `RequiresLevel3TmpScratch()` | InitMemRef materialize level-3 explicit tmp; codegen static-view bridges | `true` | `false` |
| `RequiresVtoCFractalAdapt()` | AIV-side V-to-C fractal adapter `tile.move` | `false` | `true` |
| `SupportsVecFp8NzGmStore()` | Plain FP8E4M3FN Vec NZ to NZ GM stores; independent of Acc/FIXPIPE stores | `false` | `true` |
| `RequiresRuntimeSubblockBridge()` | split AIV wrappers source subblock id from runtime | `true` | `false` |
| `RequiresNoSplitDualAivDispatch()` | `no_split` mixed kernels still dispatch on both AIV lanes | `true` | `false` |
| `SplitsCubeToVectorTransportInHardware()` | a split Cube-to-Vector push hands each AIV lane half of the transported extent, so that extent is the lane partition | `false` | `true` |
| `GetL0cMAlignment(dtype)` | physical M-row alignment shared by L0C tiling, dbC capacity, and allocation | 32 for INT32; otherwise 16 | 16 |
| `BuildCrossCoreTransferView(dest, view)` | layout at cross-core transfer boundary | NZ for Mat/Left/Right; preserve for Vec | NZ for Mat/Left/Right; preserve for Vec (a5 hardware also requires fractal at the boundary) |

`tile.rsqrt(high_precision=True)` is excluded from this warning hook: it requires a scratch tile and emits `precisionType` for A5; A2/A3 honour the request through the scratch overload even though they ignore the selector. Precision is selected by the explicit attribute, never by scratch presence alone.

`tile.rem(high_precision=True)` is also excluded: PTO-ISA `83b1b2b52` implements the FP32 high-precision TREM algorithm on A2/A3. Its larger scratch capacity is validated before emission.

`SupportsRuntimeBoundLocalSoftwarePipeline()` defaults to `false`, preserving
the existing loop fallback until a backend enables this lowering. It is
independent of cross-core transport and does not describe hardware event support.

## Registered operator rules

`Backend::CheckOpSupport(op_name)` checks registration on the selected backend.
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
rules bound once at registration. The four select-specific handler virtuals
(`GetTselScratchSpec`, `GetTselsScratchSpec`, `SupportsTselDataType`, and
`SupportsTselsDataType`) have been removed.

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
in `pto_ops_cast.cpp`. The target is captured during registration; no cast-specific
handler virtual is needed. `InitMemRef` and codegen both call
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

## Memory capacity source

`BackendHandler::GetCapacityBytes(memory_space)` reads `Backend::GetMemSize()`
on the handler's owning backend. The SoC is the single source for capacities;
handlers do not repeat numeric limits or multiply them by core/die counts.
The query returns one matching memory component's byte capacity as `uint64_t`,
or `0` when the SoC does not model that space. For a space present on multiple
cores, it returns the first matching component's capacity. An unmodeled space
is not evidence that the hardware lacks that memory.

Pass `MemorySpace::Left`, `Right`, `Acc`, `Bias`, or `Mat` for L0A, L0B, L0C,
Bias, or L1, respectively. The same API also queries `Vec` and the scale memories.
Python exposes `handler.get_capacity_bytes(memory_space)`. This unified query
replaces the five separate L0A/L0B/L0C/Bias/Mat capacity methods in both languages.
Explicit backend queries work even when no global target is configured, or when
a different target is active. Alignment rules, minimum tile dimensions, and
cost-model parameters remain separate from capacity.

## Adding a new backend

1. Create `Backend<Arch>` in `src/backend/<arch>/backend_<arch>.cpp` (subclass
   `Backend`). Add the source to `CMakeLists.txt`. Implement `GetArchFamily()`
   and register the extension instances during construction.
2. Implement `Backend<Arch>Handler` in
   `src/backend/<arch>/backend_<arch>_handler.cpp` (subclass `BackendHandler`).
   Initialize its base with the owning backend reference, which must outlive the
   handler. Built-in handlers use their backend singleton; backend constructors
   must not request the handler while that singleton is being initialized.
3. Override `Backend<Arch>::GetHandler()` to return your handler singleton.
4. Append the new backend to `BackendType` and to the factory switch in
   `src/backend/common/backend.cpp` (`GetBackendInstance` and
   `BackendTypeToString`). Include it in `GetBuiltInBackends()` in the same file and
   register its `sync::ResourceCatalog` to enable target-name lookup.

Validate with
`tests/ut/backend/test_backend_handler.py` plus the regression tests in
`tests/ut/ir/transforms/` and `tests/ut/codegen/`.

## Python access

Pass an explicit backend to analyze an Ascend function independently of the
global configuration. Omitting the backend uses the configured target.
`try_get_backend()` returns `None` before target selection.

```python
from pypto.pypto_core import backend, passes

target = backend.get_backend_instance(backend.BackendType.Ascend950)
target.get_arch_family()  # "ascend"
target.get_type_name()   # "950"
target.get_handler().get_pto_target_arch()  # "a5"

ctx = passes.PassContext([])
configured = ctx.try_get_backend()

# func is an ir.Function, for example from a lowered program.
abi = backend.analyze_ascend_kernel_abi(func, backend=target)
abi.uses_subblock_param
abi.needs_runtime_aiv_lane_prologue_strip
```
