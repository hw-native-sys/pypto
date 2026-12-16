# FoldFixpipeStoreCast Pass

`passes.fold_fixpipe_store_cast()` folds a terminal FP32 → BF16 or FP32 → FP16
`rint` cast into an unscaled Ascend950 Acc → GM store. It is experimental and **off by default**.
Set `enable_fixpipe_store_cast=True` on the enclosing `passes.PassContext` for
the Default pipeline. The JIT cache distinguishes this setting.

The corpus counts and A5 performance results below come from the original
AutoLayout experiment on PyPTO base `69912240a`. This port uses the default
pipeline on `main`. Its reproduction commands use that pipeline, and the
earlier timings apply only to the original builds.

The Ascend program pass runs after slice canonicalization and before memory
inference can introduce a Vec move. It preserves SSAForm, SplitIncoreOrch,
IncoreTileOps, TileOps2D and NormalizedStmtStructure. The [L0 pass](20-auto_tile_matmul_l0.md)
shares the rounding and saturation check for Acc → Mat `tinsert`. GM stores need
their own destination and use checks. The pass does not change tiling.

## Where the paths diverge

PyPTO-Lib revision `77d40edbc69c5d20232ec5f0c590e5fb41a4e16f` specializes
`models/qwen3_8_27b/in_proj_ab.py` with `build_kernel(t=1024).specialize()`.
Each of eight blocks completes a BF16 reduction over K=5120 into a 128×96 FP32 Acc tile.
After [CanonicalizeTileSlice](21-canonicalize_tile_slice.md) the two outputs
have this form, once for each pair `(col, out) = (0, a_proj), (48, b_proj)`.

```text
window = tile.slice(acc, [128, 48], [0, col])
value = tile.cast(window, target_type=BF16, mode="rint")
next_out = tile.store(value, [m0, 0], out)
```

- **A** keeps the cast. [InferTileMemorySpace](22-infer_tile_memory_space.md)
  inserts two FP32 moves. Mixed expansion emits an AIC and an AIV. Each AIV conversion
  uses `pto.tcvt` with `RINT/OFF`. For BF16, omitted saturation has no effective
  IR value and resolves to OFF at emission in `include/pypto/ir/cast_saturation.h`.
- **B** changes only the two assignment right-hand sides in a private copy to
  `acc[:, 0:h]` and `acc[:, h : 2 * h]`. Each `tile.store` reads its Acc window directly.
  Both **destination** column offsets stay zero. This removes 384 KiB of logical FP32
  transfers per invocation. Both versions write 192 KiB to GM.
- **C** compiles the original with the pass enabled. Both sites qualify
  together. Only the store source changes. The slice, output SSA binding, offsets,
  attributes, spans and order survive. Removing the dead cast is idempotent.

## Eligibility

The key question is whether the store can read the **same FP32 Acc value**
and perform the requested conversion while writing exactly the same GM words.
Start at the store in an InCore function. Walk backward through single-use
aliases and an optional valid-shape update to an explicit BF16 or FP16 `rint` cast.
Count uses across the function, including loop initializers, yields, returns
and expression-valued metadata. Scalar index arithmetic can intervene. Stop
at another tile operation, a call, communication or a control-flow boundary.
Skip explicitly placed scopes. Analyze ordinary loop and branch bodies locally.

- Prove a fixed Acc producer using the operator registry. Ordinary and MX
  products share this rule regardless of input dtype. A requested memory
  space on a load or scratch allocation alone cannot establish provenance.
  Follow unchanged bindings and nonempty reduction yields. For dynamic trips
  require an in-place update of the same loop argument with an accumulator
  or scratch seed. Query backend support using the proven Acc type and keep
  the in-scope SSA value in the store.
- Require a dense FP32 tile or a zero-copy Acc slice. Verify the physical
  box boundary, bounds and unchanged column pitch for a slice.
- After tiling, query `AscendFixpipeSpec::SupportsNdStoreShape` for each
  physical tile. A5 PTO-ISA `CheckStaticAcc` permits 1–8192 rows and
  1–4095 columns for ND stores. `TStoreAccND` takes the dense destination
  row stride in elements as a signed 32-bit integer. The pass requires a
  known positive stride. The 32-byte alignment rule in `CheckStaticVec`
  applies only to vector stores.
- Preserve the valid rows and columns. For example, a 32-column Acc tile
  with 24 valid columns writes 24 elements per row. If `set_validshape`
  repeats the producer's validity, remove it. To narrow a full tile, prove
  exclusive use along the storage alias chain before transferring the valid
  shape to Acc. Other readers can share an unchanged descriptor. A compact
  Acc must keep its original valid rows because they determine its pitch.
- Require a plain unscaled store to a dense output parameter matching the cast dtype.
  Preserve offsets, including dynamic origins. The original store's bounds
  apply to the valid region, excluding physical padding.
- Keep default `round`, explicit saturation, phased accumulation,
  explicit cache policies, ReLU, NZ and unsupported views
  on their existing paths. A5 supports local BF16 atomic adds, but the fold
  leaves atomic stores unchanged. The cast fold is disabled on A2/A3.

Different output parameters can share a GM allocation. Keep potentially
overlapping writes in one group and move them to Cube in source order only
if all qualify. A reload of a stored value keeps its group on the original
core. A SIMT tensor access or an unknown write destination blocks the fold
for the function. A pinned `set_validshape` binding stays intact for
`InitMemRef` to validate.

The pass checks every `Call` and `Submit` before rewriting any kernel.
A parameter can form its own group when each caller supplies storage
independent of every other tensor argument. Track unpinned `tensor.create`
allocations and propagate proven independence through wrapper parameters.
Count repeated roots even when they appear through aliases. A slice can
share storage, and later assembly fusion can replace an allocation with
a slice. Neither establishes independence. Missing callers, ambiguous
bindings and cycles leave the affected parameters in the shared group.
Only `Out` stores are candidates. An independent `InOut` workspace can
retain its Vector reads and writes while the output moves to Cube.

Store offsets, valid extents and control conditions must be available on Cube.
A tile read can execute on Vector even when its input starts in Acc. Track
dependencies through arithmetic, casts and loop results. Scalar, array and
tuple carries can depend on a Vector update in a previous iteration.

## PyPTO-Lib opportunities

The original survey collected AutoLayout IR immediately after
`CanonicalizeTileSlice`. Trace each FP32 → BF16 `rint` input through SSA
assignments, loop yields and views. Follow the result through single-use
aliases and optional `set_validshape` to a BF16 GM store. Count distinct
source locations once across wrappers and specializations. A source scan
found 436 explicit BF16 `rint` calls in 332 model files. Most have other
producers or consumers. For example, GLM KDA's `bf16_matmul` finishes with
a Vector add, and several indexer casts feed another conversion.

Replaying the extended pass on the 358 captured programs below found **no
additional FP16 store folds**. Of 70 FP32 → FP16 `rint` occurrences, 41 reached
stores at 11 source locations. None came directly from an accumulator. In
Qwen's `solve_tril.py`, 11 source casts feed later matrix multiplies. The
Default pipeline already folds these into Acc → Mat transfers in
`AutoTileMatmulL0`, and the final FP16 store already reads Acc directly.
The performance results below cover BF16 outputs only.

Across seven model families, 352 of 440 entry points reached the boundary.
The inventory includes 423 top-level JIT and host entries, 16 Qwen factory
builds and the DeepSeek vision factory. Count alternate metadata and constexpr
specializations once per entry for coverage. The 353 successful builds contain
7,439 InCore function instances. Of the remaining 88 entries, two failed to
import, 68 failed specialization and 18 failed earlier lowering. Five isolated
helper or scope replays reached the boundary separately. The seven entry sites
are a lower bound. The six isolated sites have no confirmed full entry here.

| Evidence | Pattern | Source locations | Sites |
| -------- | ------- | ---------------- | ----- |
| Entry | Acc slices | Qwen 3.8 `in_proj_ab.py` 65, 67 | 2 |
| Entry | Whole Acc | GLM `indexer.py` 326 | 1 |
| Entry | Partial validity | GLM `attention.py` 338, 506 and DeepSeek V4.1 `vision.py` 111, 285 | 4 |
| Isolated | Compact Acc with partial validity | DSpark `dspark_drafter.py` 195, 635 and low-latency variant 703 | 3 |
| Isolated | MX with partial validity | DeepSeek V4.1 `gemm.py` 92 | 1 |
| Isolated | MX | DeepSeek V4.1 `decode_indexer.py` 1191, 1200 | 2 |

Replaying the pass on 353 entry builds and five helper builds folded
**7 of 7** entry sites (16 of 16 occurrences) and **6 of 6** isolated sites.
That covers all 13 locations and 22 occurrences in the captured IR.
Each changed program passed structural binding, property and idempotence checks.

At `vision.py:285`, the caller allocates scratch independently of the output.
After lowering the isolated attention stage, the two FP32 scratch stores
remain on Vector and the BF16 output comes directly from Acc. On A5,
both paths produced byte-identical outputs at 20 and 128 rows for seeds
4889 and 12347. The check covers the attention stage only.

PTO and object disassembly of representative builds showed a direct GM
writeback and one fewer Vector conversion and push per fold. The AIV kernel
disappeared for Qwen, the GLM query projection in the indexer, GLM value
expansion, Engram and all three DSpark projections. GLM query absorption, vision and MX scoring retained
other Vector work. The vision linear site applies only without bias. Both
MX score kernels assembled. The surrounding replay failed VPTO lowering
of an unrelated interleave store in both arms.

A broader survey found 69 FP32 product → BF16 `rint` instances. Beyond
the 22 above, GLM `kda.py` line 1217 uses a shape-preserving reshape and a
[1, 16, 128] window in a rank-three destination. An isolated direct-store
experiment assembled on A5 with one fewer conversion and push. Both full
entries failed on a separate cross-core read. Device equivalence remains
unverified. The other 46 instances at seven sites widen immediately to FP32.
They require preserving BF16 rounding and warrant separate Acc → Vec analysis.

A separate Qwen sweep used K=256, K tile 128, four row blocks, row heights
1, 8, 16, 17, 32, 64, 80, 96, 128 and window widths 8, 16, 24, 32, 33, 48,
64, 96. All 30 geometries accepted by the original pipeline through PTOAS
folded both stores. Of the other 42, nine failed shape checks, 28 failed
code generation and five failed PTOAS subview checks in the baseline.
This sweep measures compilation coverage only.

On A5, BF16 and FP16 stores matched the vector baseline and the exact reference
bit for bit, including untouched padding. TaskQueue job `task_20261216_093551_96893816420`
covered 64 columns at strides 65 and 67. Job `task_20261216_094558_99388523500`
covered 17, 24 and 33 valid columns on padded products. Job `task_20261216_094223_9833693682`
limited a full product to 1, 7, 16, 23, 33, 63 and 64 columns at runtime.

## Valid rows on A5

Use the environment described under [numerical validation](#reproduce-the-legality-check).
The fixture writes a 64×128 result at (16, 16) in a 96×160 tensor initialized
to −4096. Inputs are exact multiples of 1/8. The MX scale factors cancel.
Compare every BF16 word with the FP64 product rounded to BF16 or the sentinel.

```bash
mkdir -p "$PWD/build_output" || exit 1
rows_dir="$(mktemp -d "$PWD/build_output/fixpipe-rows.XXXXXXXX")" || exit 1
export rows_dir
python tests/benchmarks/a5_fixpipe_valid_rows.py "$rows_dir" build || exit 1
task-submit --device auto --device-num 1 --max-time 300 --timeout 0 \
    --run 'python tests/benchmarks/a5_fixpipe_valid_rows.py "$rows_dir" dispatch' || exit 1
python tests/benchmarks/a5_fixpipe_valid_rows.py "$rows_dir" check
```

TaskQueue job `task_20261215_195120_49940615697` passed all 80 combinations
of five inputs (BF16, FP16, FP32, scaled FP8 MX and BF16 with a partial
left operand), two store paths and 0, 1, 15, 16, 17, 33, 63 or 64 valid rows.

The current probe runs 78 combinations. Since #3722, MAD requires a positive
input M. The compact case uses the row count as M and starts at one. The
other four cases still cover zero valid output rows after a full product.

### Why the compact example failed

The compact probe narrows the left input before multiplication. The
original packing error affected the matrix product itself. In the original
diagnostic `task_20261215_192303_46182224413`, the two store paths disagreed
at 9 of 15 row counts. Both paths could read padding from gaps in L0A.

For a 64×128 BF16 left operand with 16 valid rows, the ordinary Mat → Left
`TMOV` wrote successive 16-column blocks at a pitch of 64 rows. The matrix
instruction read them at a pitch of 16 rows. Multiplying by the identity
made the offset visible. In `task_20261215_194717_490025224` the first value
of the second block appeared in the fifth block. At 49 valid rows the
rounded pitch reached 64 and the error disappeared.

The shared [operand transfer rule](../ir/05-tensor-tile-ops.md#result-view-of-tilemove)
now gives partial `tile.move` and `tile.extract` results in Left or Right the
same valid-aware packing. This applies with the optimization disabled too.
The rule is shared with A2/A3. The probe compiled through PTOAS for both
architectures and retained Vector conversion. Only A5 ran on hardware.
In PTO-ISA A5 see `TMovToLeft` in `TMov.hpp` and the destination strides of
`TExtractToA` and `TExtractToACompact` in `TExtractCommon.hpp`. The compact
form uses the valid M rounded up to a whole block. Right uses the valid N.
For the original probe, only the Left type gained `compact=1` in each arm.
Both Acc types already had the proper pitch. All 60 identity and random
product checks passed in `task_20261215_194848_49099127277`. A separate
80×96 by 96×64 probe with FP32 output and no cast passed 70 combinations
of row and column extents in `task_20261215_195107_4986687096`.

### DSpark projection on A5

The three isolated DSpark sites already used compact extracts. The former
blanket exclusion for compact Acc prevented folding them. The pass now
keeps the original valid rows and pitch through the direct store. A
different row limit on a compact product still keeps the Vector path.

TaskQueue job `task_20261215_194930_49503426201` replayed the projection
scope at line 635 alone, K=12,288 and N=4,096. For each shape draw the
activation then weight from uniform integers −8 through 8 in BF16 with
seeds 4889 and 12347. Both arms matched the FP64 product rounded to BF16
exactly. The paired protocol below used 3,600 timed samples per shape.
Two kernels became one AIC. Static PTO Vec high-water marks dropped from
160 KiB to zero. Acc stayed at 64 KiB.

| Rows | Metric | Baseline → opt-in (µs) | Reduction, 95% CI | Band (µs) | Per seed (%) | Result |
| ---- | ------ | ---------------------- | ----------------- | --------- | ------------ | ------ |
| 17 | Effective | 118.504 → 116.299 | 1.861% [1.603, 2.118] | ±0.420 | 1.958, 1.764 | Win |
| 17 | Wall | 158.411 → 155.210 | 2.021% [1.787, 2.255] | ±0.385 | 2.148, 1.894 | Win |
| 129 | Effective | 201.290 → 202.674 | −0.688% [−2.358, 0.965] | ±2.590 | 1.089, −2.491 | Unresolved |
| 129 | Wall | 239.375 → 241.073 | −0.709% [−1.850, 0.423] | ±2.892 | 0.543, −1.972 | Unresolved |

### GLM attention on A5

For GLM, use the paired protocol below with seeds 4889 and 12347, 3,600
timed samples per shape and exact output hashes. Job
`task_20261215_192354_46291621624` completed both `mla_absorb_query_test`
sizes using permuted query rows from `build_mla_absorb_tensor_specs` and
`golden_absorb_query` (atol 0.0001, rtol 1/128, zero bad points).
The subsequent 12-row sparse prefill failed on the first baseline dispatch
with AICPU error 507018 before the optimized arm ran.

Job `task_20261215_192910_47426130487` ran the isolated
`prefill_value_expand` body without its upstream task dependency. Use
head-major context, weights in [heads, V, K] order and exact random
multiples of 1/8 from −10/8 to 10/8. Both paths matched the FP64 product
rounded to BF16. These measurements cover individual stages only.

| Stage | Rows | Metric | Baseline → opt-in (µs) | Reduction, 95% CI | Band (µs) | Per seed (%) | Result |
| ----- | ---- | ------ | ---------------------- | ----------------- | --------- | ------------ | ------ |
| Absorb | 20 | Effective | 27.474 → 26.669 | 2.928% [1.967, 3.882] | ±0.385 | 3.541, 2.315 | Win |
| Absorb | 20 | Wall | 67.140 → 66.120 | 1.519% [0.710, 2.323] | ±0.933 | 1.910, 1.128 | Unresolved |
| Absorb | 65 | Effective | 34.060 → 32.818 | 3.646% [-1.664, 8.801] | ±2.183 | 4.539, 2.745 | Unresolved |
| Absorb | 65 | Wall | 73.436 → 71.703 | 2.360% [0.184, 4.500] | ±2.507 | 2.112, 2.608 | Unresolved |
| Expand | 12 | Effective | 28.310 → 23.540 | 16.850% [16.308, 17.387] | ±0.878 | 16.798, 16.903 | Win |
| Expand | 12 | Wall | 66.593 → 60.976 | 8.434% [8.119, 8.748] | ±0.789 | 8.248, 8.619 | Win |
| Expand | 33 | Effective | 29.482 → 24.808 | 15.855% [15.343, 16.365] | ±0.223 | 15.607, 16.102 | Win |
| Expand | 33 | Wall | 67.708 → 62.399 | 7.841% [7.497, 8.184] | ±0.276 | 7.614, 8.068 | Win |

For both query sizes the AIC and AIV remain. Per-core static PTO Vec
high-water marks drop from 192 to 64 KiB with Acc unchanged at 64 KiB.
Value expansion goes from two kernels to one AIC with Acc unchanged at
8 KiB. The baseline Vec high-water mark is 20 KiB. The optimized PTO
still declares an unused 8 KiB Vec scratch tile and emits no AIV kernel.
These are static address ranges. Runtime occupancy was not measured.

## GLM indexer on A5

The original experiment specialized `indexer_proj_test` from
`models/glm5_3_flash/indexer.py` with AutoLayout, toggling only the pass. Each 16×256 accumulator writes a window
of a 4096-column BF16 tensor. The query projection becomes Cube-only. The six
binaries for the other three projections were byte-identical between arms.

Use the first eight inputs from `build_indexer_proj_specs` and the four
ordered outputs of `golden_indexer_proj`. Require finite values, absolute
tolerance 0.001, relative tolerance 1/64 for the first two outputs and 0.001
for the others, a 1% bad-point budget and exact output hashes between arms.
All checks passed at 16, 48, 64 and 128 rows in TaskQueue job
`task_20261215_182638_39645332415`. The earlier experimental rewrite also
passed in `task_20261215_181832_3913377336`.

TaskQueue job `task_20261215_182856_4036624733` timed the **four projections
together**. Apply matching row permutations to both activation tensors with
torch seeds 4889 and 12347. Use the paired protocol below, 3,600 samples per
row count, including a repeat of the baseline handle. Times are in µs.

| Rows | Metric | Original → opt-in | Reduction, 95% CI | Repeat band |
| ---- | ------ | ----------------- | ----------------- | ----------- |
| 16 | Effective | 42.976 → 36.516 | 15.03% [14.64, 15.42] | ±0.183 |
| 16 | Device wall | 82.346 → 74.828 | 9.13% [8.71, 9.55] | ±0.375 |
| 128 | Effective | 202.030 → 114.607 | 43.27% [42.97, 43.58] | ±2.482 |
| 128 | Device wall | 239.977 → 152.567 | 36.42% [36.12, 36.73] | ±2.267 |

These results apply to this projection benchmark on the measured stack.
End-to-end model latency remains unmeasured.

## Instruction contract

`CheckAccWriteback` in `src/backend/ascend/pto_ops_memory.cpp` checks the unscaled pair
with `CubeWritebackSupportsDataType`, the same predicate used by the pass.
A5 selects `F322F16` or `F322BF16` for FP32 narrowing. A store without a
conversion needs no cast fold. INT32 conversions and FP8 or integer outputs
require scale or quantization controls that a plain cast does not supply.

For the BF16 example above, at PTO-ISA revision `01439aa71c1affc1751d60efa55324978bcfc533`, the A5
`TStore.hpp` overload selects `GetCastPreQuantModeGm<float, bfloat16_t>()` and no ReLU.
`TStoreAccND` in `include/pto/common/arch/register/tstore_common.hpp` encodes
`F322BF16` (16 in BiSheng 15.0.5) in Xt bits 29 and 38–34 for `copy_matrix_cc_to_gm`.
There is no independent rounding or saturation argument here. Check the register
and partition dtype as well as the `FIX_L0C_TO_OUT.f32` mnemonic.
PTO-ISA's `docs/isa/state-and-types/type-system.md` permits denormal flushing
and signaling NaN quieting. PyPTO's cast API leaves non-finite details to the target.
Record NaN words and require bit equality between paths even when payloads are unspecified.

## Reproduce the legality check

Use the locally built extension and matching runtime, pinned PTO-ISA, PTOAS and A5 CANN.
From the checkout root with those dependencies configured, prepare four separate builds.
The commands below default to BF16. For FP16 use a fresh directory and append
`--output-dtype fp16` to each invocation of the probe, including `dispatch`
inside TaskQueue. The valid-row probe accepts the same option for each stage.

Build inputs, references and binaries before requesting a device. Submit only
`dispatch` to TaskQueue. It loads validated binaries, runs the kernels and saves
their outputs. Missing binaries fail the run. Run `check` after the queue releases
the device.

```bash
source .claude/skills/testing/load-env.sh
export PYTHONPATH="$PWD/python:$PWD/runtime:$PWD/runtime/python:$PWD:$PYTHONPATH"
mkdir -p "$PWD/build_output" || exit 1
probe_dir="$(mktemp -d "$PWD/build_output/fixpipe.XXXXXXXX")" || exit 1
export probe_dir
export probe=tests/benchmarks/a5_fixpipe_store_cast.py
python "$probe" "$probe_dir" freeze
for arm in vector store fp32 fold; do
    python "$probe" "$probe_dir" "$arm" || exit 1
done
grep -E 'pto\.(tpush_to_aiv|tcvt|tstore)' "$probe_dir"/*/ptoas/windows.pto
```

Check for two FP32 pushes, two RINT/OFF conversions and two Vec stores in
`vector`. Expect two direct FP32 Acc stores and no AIV in each other arm.
The `vector`, `store` and `fold` destinations use the selected output dtype.
The `fp32` destination always uses FP32. After inspecting the generated code,
run only through TaskQueue, leaving device visibility to the queue.

```bash
task-submit --device auto --device-num 1 --max-time 300 --timeout 0 \
    --run 'python "$probe" "$probe_dir" dispatch' || exit 1
python "$probe" "$probe_dir" check
```

For FP16 the probe compares all 8,192 words across Vector, direct store and
compiler fold against the captured FP32 product rounded with NumPy. It checks
NaN words across routes and checks the quiet bit separately. The A5 run with
PTO-ISA `b226bae3` had zero route differences. Both tie parities around 1,
the overflow midpoint 65520, and the boundaries at 2⁻²⁵, 2⁻²⁴ and 2⁻¹⁴
survived the producer. The 896 differences from the ideal FP32 sum were
NaN canonicalization and the sign of a zero sum. All 78 valid-row checks
passed for each output dtype, including guards.

For BF16, the 16×64 product uses K=16. Each 16×32 window has a distinct sign, row markers
and 16 guard rows on both ends. The first six columns straddle 1 + 2⁻⁸ and
1 + 3 × 2⁻⁸ by one FP32 step. The two ties round to BF16 words `3f80` and
`3f82`. The finite overflow boundary `7f7f8000` rounds to infinity.
The independent integer reference increments the high half for a low half
above `8000`, or at equality with odd retained bit. Compare the frozen predictions
with the separate FP32 capture before interpreting either narrow result.
Review `comparison.json` and all four raw arrays. A changed producer lane leaves
the intended case unresolved even when the two stores agree.

On the measured stack all 8,192 BF16 words agreed across Vector, hand edit
and compiler fold. Both tie parities, their one-ULP neighbors and negative
mirrors survived the producer. `7f7f7fff` narrowed to `7f7f`, while `7f7f8000`
and `7f7fffff` narrowed to `7f80`. Infinities retained their sign. The FP32
capture differed from the ideal sum in 2,176 lanes. Tiny products flushed to
signed zero, the negative-zero sum became positive zero and NaNs canonicalized
to `7fffffff` (BF16 `7fff`). The test establishes behavior for these reachable
values under default flushing. It leaves unflushed subnormals and arbitrary
NaN payloads unproved. Both guards survived at all eight offsets. Unit tests
inject a swapped pair of windows, a guard change, a last-row error and a
shared positive-zero corruption across all four outputs.

The Vector binary contains two `FIX_L0C_TO_UB.f32` sites and two
`VCVTFF.f322bf16` sites. For direct stores `llvm-objdump -d` shows two
`FIX_L0C_TO_OUT.f32` sites with Xt high immediate 2112 versus 2048 for FP32
writeback. The difference of 64 shifted by 32 encodes prequant mode 16.

## Qwen reproduction and measurements

In separate processes, import the pinned model as `in_proj_ab` and use the following
settings. Set `arm` to `"baseline"`, `"store"` or `"fold"` and `output` to a fresh
directory per build. For `store`, import the edited copy under the same module alias.

```python
from pypto import backend, ir, passes
from pypto.runtime import ExecutionMode

target = backend.BackendType.Ascend950
backend.set_backend_type(target)
program = in_proj_ab.build_kernel(t=1024).specialize()
with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_fixpipe_store_cast=arm == "fold"):
    compiled = ir.compile(
        program, backend_type=target, execution_mode=ExecutionMode.ONBOARD,
        strategy=ir.OptimizationStrategy.Default, dump_passes=True, output_dir=output,
    )
    compiled.load()
```

For seeds 4889 and 12347 call `torch.manual_seed(seed)`, then generate
`x = torch.randn((1024, 5120), dtype=torch.bfloat16)` followed by
`w_ab = (torch.randn((96, 5120)) * 0.015625).bfloat16()`. Use the model's `golden_fn`
with BF16 outputs of shape [1024, 48]. Verify both in order (`a_proj`, `b_proj`)
against the golden (atol and rtol 0.003, bad-point budget 2%) and require exact
ordered hashes across arms. Both checks passed on both seeds.

Use one TaskQueue allocation per comparison and one `pypto.runtime.bench.ChipWorker`.
Register A and the candidate once. Shuffle all six permutations of A, candidate
and the same A handle again with `random.Random(seed)`. For each arm in each
block run one correctness dispatch, 10 warmups and 100 measured dispatches.
Verify hashes again after timing. Read effective and device wall times from
the runtime trace, including orchestration. Each run has 3,600 timed samples.
Average 12 block medians per arm. Use paired Student 95% intervals (11 df)
on time differences and Fieller intervals on relative reductions. Require
the entire gain interval to exceed the maximum absolute endpoint of that run's
A minus repeat interval. All six comparisons passed. Seed columns follow the
order above. Runs are independent and their baselines vary.

| Comparison | Metric | A → candidate (µs) | Gain (µs), 95% CI | Reduction, 95% CI | Band (µs) | Per seed (%) |
| ---------- | ------ | ------------------ | ----------------- | ----------------- | --------- | ------------ |
| A/B | Effective | 45.928 → 40.393 | 5.535 [4.773, 6.297] | 12.051% [10.572, 13.482] | ±1.674 | 11.483, 12.616 |
| A/B | Wall | 83.940 → 77.561 | 6.379 [5.788, 6.970] | 7.600% [6.946, 8.244] | ±1.038 | 7.265, 7.933 |
| A/C | Effective | 43.444 → 39.782 | 3.661 [3.458, 3.864] | 8.427% [7.981, 8.871] | ±0.285 | 8.458, 8.396 |
| A/C | Wall | 80.752 → 76.856 | 3.896 [3.640, 4.152] | 4.825% [4.516, 5.133] | ±0.293 | 4.901, 4.748 |
| A/C final | Effective | 44.259 → 39.669 | 4.590 [4.093, 5.086] | 10.370% [9.360, 11.356] | ±0.865 | 9.240, 11.472 |
| A/C final | Wall | 82.210 → 76.850 | 5.360 [4.974, 5.745] | 6.520% [6.082, 6.953] | ±1.117 | 6.025, 7.009 |

B and C have identical PTO after removing source locations, and identical AIC binaries
(SHA-256 `7a7a996389c9351a8313191b8e5cee436a8e21a88877947deba0e8164ded3a22`).
A uses two kernels (AIC + AIV), B and C one AIC. Per-core static address high-water
marks from PTO are 48 KiB Acc in all arms and 36 KiB Vec in A (24 KiB receive
buffer plus a reused 12 KiB cast buffer), zero Vec in B and C.

On 2026-12-15 TaskQueue jobs for the initial probe, A/B, A/C and final probe plus A/C
were `task_20261215_134857_30853219117`, `task_20261215_135236_3210105833`,
`task_20261215_135800_33215621943` and `task_20261215_140214_33770829189`.
All exited 0. PyPTO base `69912240a`, runtime `9302b0346dfc7fcbe209c5ec5f00b045b36cfb50`,
PTOAS 0.80 A5 level 3 with sync insertion, CANN 9.3.0-beta.1.
Ascend950PR 957b reported software 25.9.0, firmware 9.2.0.103.201, compatibility
`NOK`. Repeat on a compatible stack before considering default enablement.
These results cover this standalone projection only.

## Independent repeat measurements

Keep the same two input seeds and shuffle blocks using the seed plus 20261215.
TaskQueue jobs `task_20261215_210634_52141630251`, `task_20261215_210630_5210711232`
and `task_20261215_210922_53513430075` provided 32,400 new timed samples.
Check the raw trace timings, ordered output hashes and rebuilt kernel hashes.
The table shows new reductions with 95% intervals. Six cases exceeded the
repeat-control band on both metrics in both runs. The 20-row absorption
effective saving missed the control threshold on repeat. Inconclusive results
establish neither a gain nor a regression.

| Case | Rows | Effective reduction | Wall reduction | Both runs passed |
| ---- | ---- | ------------------- | -------------- | ---------------- |
| Qwen | 1024 | 8.83% [8.12, 9.53] | 5.96% [5.50, 6.42] | Yes |
| GLM indexer | 16 | 13.89% [13.32, 14.46] | 7.83% [7.19, 8.46] | Yes |
| GLM indexer | 128 | 44.79% [44.53, 45.06] | 37.85% [37.62, 38.08] | Yes |
| GLM absorb | 20 | 2.30% [1.31, 3.27] | 0.97% [0.40, 1.53] | Inconclusive |
| GLM absorb | 65 | 5.49% [-3.80, 14.04] | 2.55% [-0.59, 5.62] | Inconclusive |
| GLM expand | 12 | 19.36% [17.44, 21.18] | 10.25% [9.55, 10.94] | Yes |
| GLM expand | 33 | 23.35% [21.33, 25.28] | 11.76% [10.93, 12.57] | Yes |
| DSpark | 17 | 1.88% [1.63, 2.13] | 1.85% [1.62, 2.07] | Yes |
| DSpark | 129 | -0.38% [-1.74, 0.97] | -0.23% [-1.16, 0.70] | Inconclusive |

## Regression checks

Run from the checkout root with the locally built extension and PTOAS. The suite
covers the default pipeline, unchanged rejected IR, the earlier Acc → Mat fold,
idempotence, verifier properties, emitted PTO, and cache separation.

```bash
source .claude/skills/testing/load-env.sh
export PYTHONPATH="$PWD/python:$PWD:$PYTHONPATH"
python -m pytest -n "$PYPTO_TEST_JOBS" -q --require-ptoas \
    tests/ut/ir/transforms/test_{fold_fixpipe_store_cast,auto_tile_matmul_l0,legalize_tile_cast}.py \
    tests/ut/ir/transforms/test_{pass_manager,pass_pipeline,pipeline_flag_placement}.py \
    tests/ut/codegen/test_{direct_fixpipe_writeback,c2v_fixpipe}.py \
    tests/ut/ir/verifier/test_fixpipe_epilogue.py tests/ut/jit/test_cache.py \
    tests/ut/ir/operators/test_tile_ops.py tests/ut/ir/verifier/test_acc_compact.py \
    tests/ut/ir/transforms/test_{infer_tile_memory_space,auto_tile_matmul_acc_mn}.py \
    tests/ut/codegen/test_{tensor_matmul_valid_shape,mx_ops_codegen,matmul_init_cond}.py
```
