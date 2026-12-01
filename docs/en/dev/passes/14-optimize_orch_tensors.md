# OptimizeOrchTensors Pass

Optimizes tensor buffer usage across orchestration and InCore functions by eliminating redundant allocations and improving data flow.

## Overview

After `ConvertTensorToTileOps`, orchestration functions allocate output tensors (`tensor.create`) at every InCore call site, even inside loops where the same buffer could be reused. This pass applies five optimization patterns to reduce allocations, improve buffer layout information, and make statically provable local tensor windows explicit at orchestration call sites.

**Requirements**:

- Input IR must have InCore scopes outlined with tile ops (run `ConvertTensorToTileOps` first)

The default pipeline runs this pass immediately after `ConvertTensorToTileOps` and before `DeduplicateOutlinedKernels`.

## API

| C++ | Python | Level |
| --- | ------ | ----- |
| `pass::OptimizeOrchTensors()` | `passes.optimize_orch_tensors()` | Program-level |

**Python usage**:

```python
from pypto.pypto_core import passes

opt_pass = passes.optimize_orch_tensors()
program_opt = opt_pass(program)
```

## Patterns

The pass applies five patterns in sequence. Each pattern sees the results of the previous one.

### Pattern 1: Iter-Arg Reuse (IterArgReuseOptimizer)

**Problem**: Inside a `for`/`while` loop, each iteration allocates a new output tensor via `tensor.create`, even though the InCore result feeds back as an iter-arg to the next iteration.

**Solution**: Merge the `Out` param into the corresponding `In` param (promoted to `InOut`), remove the `tensor.create`, and redirect `tile.store` to write into the reused buffer.

**Before**:

```python
for i in pl.range(N, init_values=[init_buf]):
    out: pl.Tensor = pl.tensor.create(shape, dtype=pl.FP32)  # redundant alloc
    result: pl.Tensor = self.incore_fn(iter_arg, out)          # In + Out params
    pl.yield_(result)
```

**After**:

```python
for i in pl.range(N, init_values=[init_buf]):
    result: pl.Tensor = self.incore_fn(iter_arg)  # InOut param (reuses iter-arg buffer)
    pl.yield_(result)
```

### Pattern 2: Assemble Parent Strides (AssembleParentStridesOptimizer)

For each returned `Out` of a generated InCore, AIC, or AIV kernel, every Call and Submit
contributes the strides of its destination. An assembled result uses its parent view's strides.
A standalone result uses the physical strides of the supplied or allocated buffer. For example,
a `[4, 32]` output written into a `[4, 64]` buffer has row stride 64. Matching packed destinations keep
the implicit layout. A common static non-packed stride is attached to the `Out` parameter
so `tile.store` addresses the parent correctly. When the wrapper takes a symbolic width from
another argument, the destination's row pitch must also be provable at that call site.
Conflicting destinations for one shared kernel produce a compile-time error.

Refined output view types propagate through store results, local aliases, tuple construction, and projections. Subsequent loads and stores through those values retain the parent-derived strides, and assignments remain type-symmetric even without windowization.

### Pattern 3: Assemble-Loop Rewrite (AssembleLoopRewriter)

**Problem**: An InCore function contains a `for` loop that accumulates results via `tile.assemble` into an iter-arg, then stores the final result. The `tile.assemble` creates intermediate tile copies each iteration.

**Solution**: Rewrite the loop body to use `tile.store` directly (writing into the `Out` param), initializing the iter-arg from the `Out` param instead of a `tile.create`.

**Declined when the pattern carries a FIXPIPE epilogue.** If the in-loop `tile.assemble` or the post-loop `tile.store` carries `pre_quant` / `pre_relu`, the whole pattern is left alone. The rewrite moves the write to a different destination *class* (an on-chip tile becomes a GM tensor, and the legal scale-bearing dtype pairs are keyed on exactly that) and a different destination *dtype* (which is what the packed scale word encodes against), so the kwargs cannot be carried across unchanged — and re-deriving legality would duplicate the backend tables inside an optimization. Declining costs this fusion and nothing else; dropping the kwargs would cost a ReLU or a dequantization scale silently, with `FixpipeEpilogueValid` unable to catch it afterwards because by then there would be no epilogue left to reject. The two copies of the match — the mutator and the dead-set scanner — share one predicate so they cannot decline on different conditions and leave a deleted store behind an unrewritten loop.

### Pattern 4: Slice Input Strides (SliceInputStridesOptimizer)

For generated InCore, AIC, and AIV kernels, every Call and Submit contributes the physical
layout of its `In` and `InOut` arguments and any `Out` written without being returned. Packed inputs keep implicit strides when each call supplies the dimensions used
by the kernel. For example, a packed `[8, W]` argument has row stride `W`. Passing it to a
parameter whose compiled signature is `[8, 256]` causes a compile-time error unless `W` is provably 256. For
an unknown width, declare the parameter as `[8, W]` so the wrapper reads the width from
its descriptor. An explicit packed ND stride `[W, 1]` uses that same width when a Graph
helper forwards the argument.
When a call requires non-packed storage, every caller must agree on the
same static strides and layout. A mismatch with another caller or with an explicit formal
view produces a compile-time error, as does a dynamic non-packed pitch. Use separate
outlined scopes (including `@pl.jit.inline`) or pass the full parent and relative offsets
when the same computation needs different physical strides.

Refined input view types also propagate through local aliases, tuple construction, and tuple projections, so subsequent uses retain the parent strides and assignments remain type-symmetric.

The analysis follows nested
slices, aliases (including host `tensor.write`, `tensor.assemble`, and `tensor.expand_clone` results),
nested tuple projections, returned parameter writebacks, and explicit
dropped axes. Both literal and tuple-valued slice shapes are accepted. Distributed
tensor parameters retain their kind and window-buffer identity. The pass analyzes each
non-kernel helper body once. A forwarded scalar can supply a packed row pitch only when
it matches the tensor width at every invocation. Each call accounts for every returned
tensor leaf with a writer, even when the caller never unpacks the tuple. Later calls can
therefore rule out a stride that was valid for the first call. Parameter
references in function attributes (including external return contracts) are remapped
with the refined parameters. The analysis preserves the
parent's ND/DN layout and strides rather than recomputing them from the window's
logical shape. Removing a trailing layout axis (or reinterpreting rank) resets
the resolved layout to ND, matching slice type deduction; dropping only leading
axes preserves DN. Metadata-only transpose and view operations derive storage from
their source, including non-trailing axis swaps. Shape/dtype reinterprets must
meet the operator's packed-storage contract after slice strides are resolved.
Orchestration checks this reshape constraint when the result reaches an analyzed kernel operand.
Refined types propagate through kernel For/While carries (including nested tuples), loop results, matching branch joins, and SIMT launch arguments and their
SSA results. Metadata views inside kernel bodies and result-alias operations re-deduce their result types from the refined
arguments while preserving call attributes. Loop backedges and branch yields must agree with the refined storage
types before SIMT helper specialization. Join checks compare effective physical
strides, so implicit packed types and equivalent explicit packed views agree.
Tuple carries allocate constraints lazily for projected elements; reusing a wide
tuple across loops does not eagerly copy every tensor leaf.
For example, an `[8, 256]` window of a `[10, 288]` parent retains `[288, 1]`.

External C++ AIC and AIV kernels may use runtime pitch when every reaching operand
has packed ND storage and the formal accepts packed ND. For example, selecting
one rank from a packed `[ranks, batch, width]` table preserves a dense
`[batch, width]` block with row pitch `width`. A cropped or shifted inner axis,
or a derived window whose inherited pitch changes at another caller or loop
backedge, still requires static stride specialization.
A layout-only declaration is still a storage contract: runtime-allocated ND outputs
cannot satisfy a DN formal, even when it declares no stride.
Loop-carried and branch-merged tensors must agree on physical strides at every
yield, including when the kernel call is inside the loop. A returned `Out` or `InOut` retains the actual argument's shape and slice
provenance. Consumers use its original strides unless the generated writer has a concrete
output layout and strides, for example `[64, 1]` for an assembled `[4, 32]` result;
`Submit` retains its allocated-output gap, context suffix, and task ID. Runtime-allocated
outputs contribute packed strides to consensus, retaining known strides even when a
leading extent is dynamic; mixing them with incompatible pitched outputs is rejected. Conditional arms use independent incoming bindings, including
before SSA conversion, and merge updates to incoming bindings for subsequent uses.
Branch-local definitions escape only through explicit yields, keeping nested joins linear.
Pass the full parent and use parent-relative indices when different calls need
different physical layouts; this pass does not add a runtime stride ABI.

An `In` param declared `pl.NZ` is skipped: its bytes are fractal-blocked, so row-major parent strides do not describe them. `BlockNzTensorViews` derives its strides from the blocked shape and rejects an explicit one.

### Pattern 5: Static Window Externalization

Pattern 5 runs **only** on InCore-type functions (`InCore`, `AIC`, or `AIV`) explicitly annotated with `windowize=True`. Unannotated kernels are never windowed regardless of access pattern.

**Problem**: An outlined callee may write only a statically provable local window of a large `Out` tensor, or consume only a statically provable local window of a large `In` tensor, but the call site still passes the whole tensor. Downstream dependence analysis then sees whole-buffer accesses and may add unnecessary serialization.

**Solution**: Clone the callee to a `__windowed` variant with narrowed rewritten tensor parameter types and localized internal offsets. Rewrite the orchestration call site to explicit local slices. Output windows use `slice + __windowed call + assemble`:

```python
out_window = pl.tensor.slice(out, shape, offset)
out_window_next = self.kernel__windowed(..., out_window)
out = pl.tensor.assemble(out, out_window_next, offset)
```

Input windows use the same call-site-local slice materialization, without an assemble:

```python
in_window = pl.tensor.slice(inp, shape, offset)
result = self.consumer__windowed(in_window, ...)
```

When a materialized slice would otherwise use a loop-return alias as its parent,
the pass rewrites that parent to the loop's visible init tensor for both
`ForStmt` and `WhileStmt`. This keeps generated orchestration C++ from
referencing loop-return SSA names outside their scope. Loop-carried iter-args
inside the loop body are not folded this way.

This pass intentionally keeps window eligibility conservative. It does not special-case operator names such as `topk`; a tensor is windowed only when the callee body proves the access pattern below.

Supported rewrite shapes:

- `FinalStore`: the callee returns the result of a final `tile.store(...)` into one local window
- `AggregateWindowLoop`: the callee carries one or more `Out` tensors through a loop and writes a statically provable aggregate window, such as the outlined `kv_proj` group shape
- `PureInputWindowConsumer`: an `In` tensor parameter in a data-returning callee is used only through the same local input window
- `AggregateInputWindowLoop`: together with an `AggregateWindowLoop` output rewrite, an `In` tensor parameter is read only through loop-local `tile.load`/`tensor.slice` windows whose offsets expand across that same internal loop into one statically provable parent-shaped region, such as q/k inputs of qk norm

Output-window eligibility:

- the write must be a statically provable local `tile.store` window or aggregate window loop
- window shape and offset must be statically known enough to materialize a `tensor.slice`
- offsets must be affine in the surrounding loop variables accepted by the pass
- localized tensor or tuple results crossing `IfStmt` joins or `WhileStmt` carries/yields keep the callee on the full-tensor baseline until those constructs support window provenance propagation
- a localized loop carry must preserve the same output window for every yielded tensor or tuple element; changing that provenance (for example, swapping differently offset outputs) keeps the callee on the full-tensor baseline
- multi-`Out` rewrites are per-output: each `Out` param is independently evaluated for window eligibility, and unproven outputs stay as full-tensor baseline arguments
- if multiple externalized `Out` params at the same callsite resolve to the same parent tensor, that callsite stays full-tensor; Pattern 5 does not chain multiple `tensor.assemble` updates into one parent state
- sequential-loop siblings are rewritten only when every rewritten `Out` can be proven disjoint across sibling iterations
- same-scope sibling writers to the same parent or aliased parent tensor may still be externalized when each individual writer satisfies the static output-window eligibility rules; however, if that parent also has a sibling full writer (`Out` or `InOut`) that cannot be externalized as an output window, other writers to the same parent stay full-tensor so the non-window writer does not hide partially initialized regions
- write/write and write/read ordering for the remaining windowed writers is delegated to runtime TensorMap overlap on the actually submitted window descriptors
- sibling-writer alias collection descends into nested `SeqStmts`, `ForStmt`, `WhileStmt`, and `IfStmt` bodies, so tensor aliases such as loop returns and tuple projections are resolved to the visible parent before call-site slicing
- later full-parent reads do not disable output windowing; correctness is delegated to runtime TensorMap overlap dependence once the call site exposes the actual window tensor

Input-window eligibility:

- the parameter must be an `In` tensor
- every reference to that parameter inside the callee must match the same local window
- supported references are `tile.load` and `tensor.slice`
- transpose loads are rejected
- the `tile.load` read shape must equal the candidate window shape
- all matched references must agree on window shape and offset
- if any reference is unsupported, the whole input parameter stays full-tensor
- pure input-window shape and callee-local offset expressions may reference only callee params; after call-site substitution, those params may carry outer loop-affine values, and the windowed callee reads relative to `[0, ...]`
- for `PureInputWindowConsumer`, if the matched window is full shape at zero offset, the pass skips it because slicing would not expose a narrower dependency
- for `PureInputWindowConsumer`, callees with no data return stay full-tensor because such consumers may be side-effect or fence tasks whose full input intentionally carries a wider dependency
- input-only `Submit` callsites stay full-tensor; inside `manual_scope`, a full input may intentionally carry a wider dependency even when the callee body reads a local window
- when a callee also has an eligible output-window rewrite, any already proven pure input windows are preserved and materialized at the same callsite
- for `AggregateInputWindowLoop`, all references must be inside one static `ForStmt`, at least one offset dimension must vary with that loop, and the aggregate window must equal the input parent shape; partial aggregate reads such as weight sub-windows remain full-tensor

Non-goals and dependence model:

- the pass does not add explicit dependency edges
- the pass does not reintroduce a later full-parent-read guard
- the pass does not precompute global window descriptor arrays
- the pass does not split SPMD launches or externalize per-block SPMD windows
- unsupported consumers, including full-tensor readers, remain baseline/full-tensor inputs
- `DeriveCallDirections` keeps its existing sound sequential `Out -> InOut` rule; Pattern 5 only exposes proven local windows before that pass runs

### Windowize Opt-in

Pattern 5 is **disabled by default**. It only runs for InCore-type functions
(`InCore`, `AIC`, or `AIV`) that carry the IR attribute `windowize = true`. The
Python DSL currently exposes this attribute through `pl.at(...)`:

```python
with pl.at(level=pl.Level.CORE_GROUP, windowize=True):
    out = self.my_kernel(...)
```

Tests, tools, or handwritten DSL/IR may also attach the same function attr
directly:

```python
@pl.function(type=pl.FunctionType.InCore, attrs={"windowize": True})
def kernel(...):
    ...
```

Only functions explicitly annotated with `windowize=True` are candidates for
Pattern 5. The opt-in is binary and local to that outlined function; there is no
global switch, policy string, or per-direction override. Other frontends or
hand-written IR may use the same function attribute directly. For example,
parser/printer round-trips preserve the attr once it is present on the function.

Use `windowize=True` only when the kernel has a stable local-window access
pattern and the extra call-site slices are expected to expose narrower runtime
dependencies. The pass keeps unsupported cases on the baseline full-tensor path,
but the annotation is still an expert opt-in because it can increase
orchestration and scheduling overhead.

One practical way to find candidates is to inspect the swimlane timeline. A
kernel may benefit when sibling orchestration tasks serialize even though they
operate on different regions of the same tensor. Typical clues are:

- adjacent tasks that could overlap but instead wait on each other
- task gaps that are large compared with the task duration itself
- TensorMap auto-dependency edges between tasks that should only touch disjoint
  windows of the same parent tensor

Windowization makes those local regions explicit with call-site slices and
`__windowed` callees, so runtime dependency analysis can reason about the
actual window descriptors instead of the full parent tensor. The trade-off is
that finer dependencies can also add orchestration work and fragment scheduler
dispatch/completion. If the new overhead dominates the saved serialization, do
not enable `windowize=True` for that kernel.

After enabling it, inspect the generated orchestration for `__windowed` callees
and local `.view(...)`/slice arguments, then compare runtime behavior with and
without the annotation.

## Example (Pattern 1)

**Before**:

```python
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def compute(self, x: pl.Tensor[[64], pl.FP32],
                out_0: pl.Out[pl.Tensor[[64], pl.FP32]]) -> pl.Tensor[[64], pl.FP32]:
        x_tile = pl.load(x, (0,), (64,))
        y_tile = pl.tile.add(x_tile, x_tile)
        ret = pl.store(y_tile, (0,), out_0)
        return ret

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, buf: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
        for i in pl.range(10, init_values=[buf]):
            out_0 = pl.tensor.create((64,), dtype=pl.FP32)
            result = self.compute(iter_arg, out_0)
            pl.yield_(result)
        return loop_result
```

**After** (Pattern 1 merges Out into In as InOut):

```python
@pl.program
class After:
    @pl.function(type=pl.FunctionType.InCore)
    def compute(self, x: pl.InOut[pl.Tensor[[64], pl.FP32]]) -> pl.Tensor[[64], pl.FP32]:
        x_tile = pl.load(x, (0,), (64,))
        y_tile = pl.tile.add(x_tile, x_tile)
        ret = pl.store(y_tile, (0,), x)
        return ret

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, buf: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
        for i in pl.range(10, init_values=[buf]):
            result = self.compute(iter_arg)
            pl.yield_(result)
        return loop_result
```

The `tensor.create` is eliminated; the iter-arg buffer is reused across iterations.

## Implementation

**Header**: `include/pypto/ir/transforms/passes.h`

**Main pass implementation**: `src/ir/transforms/optimize_orch_tensors_pass.cpp`

**Pattern 5 module**: `include/pypto/ir/transforms/utils/window_externalization.h`
(public entry points) over `src/ir/transforms/window_externalization/`:

| File | Stage |
| ---- | ----- |
| `internal.h` | Shared vocabulary — rewrite-info structs, the window-type and affine helpers |
| `common.cpp` | Implementation of those shared helpers, plus the two public mapping utilities |
| `analysis.cpp` | Decides which callees are windowable, then applies the type/ABI safety policy |
| `callee_rewrite.cpp` | Clones one callee into its windowed form |
| `localizers.cpp` | Rewrites window writes / reads inside a cloned callee body |
| `orch_rewriter.cpp` | Retargets Orchestration call sites to the windowed clones |
| `pass.cpp` | Drives the stages; hosts the public entry points |

**Python binding**: `python/bindings/modules/passes.cpp`

**Tests**: `tests/ut/ir/transforms/test_optimize_orch_tensors.py`

## Pass Properties

| Property | Value |
| -------- | ----- |
| Required | SplitIncoreOrch, IncoreTileOps |
| Produced | SplitIncoreOrch, IncoreTileOps |
| Invalidated | — |

## Key Components

| Component | Role |
| --------- | ---- |
| `IterArgReuseOptimizer` | Pattern 1 — merges Out params into In params for loop-carried buffers |
| `AssembleParentStridesOptimizer` | Pattern 2 — attaches parent strides via TensorView |
| `SliceInputStridesOptimizer` | Pattern 4 — resolves input strides across kernel calls |
| `AssembleLoopRewriter` | Pattern 3 — rewrites tile.assemble loops to tile.store loops |
| `window_externalization::ApplyWindowExternalization` | Pattern 5 module — rewrites eligible local Out writes and eligible In-window consumers to explicit call-site slices |
| `BuildOutParamReturnMappings` | Shared helper — maps Out params to return indices via tile.store |
| `BuildLogicalStridesFromLayout` | Computes packed strides from the shape and ND or DN layout |

## Scope

| Function type | Action |
| ------------- | ------ |
| InCore | Loop rewrites (1, 3), physical strides (2, 4), opt-in windows (5) |
| AIC / AIV | Physical strides (2, 4) and opt-in windows (5). External kernels follow their descriptor contract. |
| Orchestration / Opaque | Call sites rewritten (Patterns 1, 2, 5) |
| Graph / Group / Spmd | Helper signatures stay unchanged; calls and returned tensor leaves participate in stride analysis (Patterns 2, 4). |
