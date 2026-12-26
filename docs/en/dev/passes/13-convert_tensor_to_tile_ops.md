# ConvertTensorToTileOps Pass

Converts tensor operations to tile operations in InCore, AIC, and AIV functions and updates orchestration call sites.

## Overview

After `OutlineIncoreScopes` extracts InCore scopes into separate functions, those functions still operate on `TensorType` variables using `tensor.*` operations. This pass lowers them to `TileType` variables with `tile.*` operations that map directly to PTO-ISA instructions.

Each logical return is recorded before resolving its storage. A computed Tensor
result gets an explicit `Out` parameter and a `tile.store`; a complete return of
a local GM allocation moves that allocation to the caller. Repeated aliases of
the same result share storage. Existing parameter writebacks keep their binding.
The selected InCore/AIC/AIV function type is preserved. Without a return type
annotation, the original returned expression supplies its type. Before adding an
`Out`, the pass rejects types that reference body-local dimensions: pass the
extent as a scalar parameter or supply an explicit `Out` tensor instead.

Allocations that need tensor-level staging keep their local Tile storage and get
an exit store. This preserves Tensor-source assembly and local scalar updates
instead of introducing unsupported GM operations or mixed store channels.
Only complete returned allocations needed by explicit GM memory operations
are lifted before lowering. Functions already at the Buffer IR stage are left
unchanged.

New output parameters propagate through Group/Spmd wrappers to orchestration or
opaque callers, where `tensor.create` allocates their storage. Internal Group
outputs need not be part of the Group's logical return tuple.

For supported physical-shape signatures, each call binds both explicit scalars
and implicit tensor dimensions before allocating outputs or propagating return
types. Substitution is simultaneous: for `[N, M] -> [M, 128]`, the first result
stays `M`. Caller expressions are not recursively substituted as callee symbols.
Binding uses the original signature before adding output parameters. Tensor
parameters also map to their actual arguments, so private wrapper outputs acquired
from richer child signatures can safely use expressions such as `tensor.dim(x, 0)`.
Each materialized output is then bound to its new storage before instantiating later
output and result types. Calls that need no new storage keep their arguments and
caller-coordinate result types. Each Spmd/Group forwarding
layer uses its own caller coordinates. Richer signatures retain their
existing lowering path and dedup identity guards.

**Requirements**:

- Input IR must be in SSA form
- InCore scopes must be outlined (run `OutlineIncoreScopes` first)
- Statement structure must be normalized

**When to use**: Run after `OutlineClusterScopes` and before `OptimizeOrchTensors`.

`tensor.cmp` materializes its numeric 0/1 result with a packed predicate and
`tile.sel`. For 2D comparisons whose lhs already has the result shape, the generated
one/zero tiles use the lhs logical valid shape before selection, preserving partial or dynamic rows and columns without treating the
predicate's packed byte width as an element count.

`tensor.col_sum` uses the single-operand sequential tile form by default.
With `is_binary=True`, the converter creates Vec scratch of shape `[ceil(M/2), N]` for static 2D inputs
(full input shape otherwise), preserving the input dtype and emits `tile.col_sum(input, scratch)`. The Tensor-only
strategy attribute is consumed here; codegen selects `isBinary=true` from
the extra Tile operand.

## API

| C++ | Python | Level |
| --- | ------ | ----- |
| `pass::ConvertTensorToTileOps()` | `passes.convert_tensor_to_tile_ops()` | Program-level |

**Python usage**:

```python
from pypto.pypto_core import passes

convert_pass = passes.convert_tensor_to_tile_ops()
program_tiled = convert_pass(program)
```

## Algorithm

The pass operates in three program-level phases:

### Phase 1: Transform InCore Functions

For each `FunctionType::InCore` function:

1. **Pre-scan consumer memory demand** (`ConsumerSpaceCollector`): Collect, for every variable, the memory space its downstream consumers need, driven by the `input_reqs` declared in `OpConversionRegistry`. A `tensor.slice` feeding `tensor.matmul` is the motivating case — it needs a Mat `tile.load` (natural, plus a zero-copy `tile.transpose_view` when transposed) rather than landing in Vec and being moved out again — but the mechanism is general, not matmul-specific.

2. **Analyze writes and share read-only loads**: Before conversion, trace writes through GM aliases and control flow using operator argument effects. A parameter used by a default tile-input converter may share an entry `tile.load` only when it is not written in the function. Writes to local values derived from a parameter also conservatively disable sharing for that parameter. Calls with opaque effects disable entry-load sharing. The loaded tile lives in a separate operand cache; the GM parameter retains its identity and type. Load space follows consumer demand, or remains unset for `InferTileMemorySpace` to determine.

3. **Convert body via TensorToTileMutator**: Convert each registered call using `OpConversionRegistry`. `BridgeInputSpaces` supplies tile operands at the consuming statement, reusing read-only entry loads for default inputs or loading mutable GM operands at each use. Memory converters retain their GM operands and perform their own loading/storing. Local computed results still map to tiles. A value-flow analysis identifies tile-valued loop/branch results: GM handles carried through writes remain GM, while computed carries receive tile seeds and compatible yields.

4. **Insert tile.store (exit stores)**: For each return value converted from `TensorType` to `TileType`, add an `Out` parameter and insert `tile.store(tile, zeros, out_param)`. If the return value comes from a `tile.assemble` loop, the loop is rewritten to use `tile.store` directly (conversion-time assemble-loop rewrite; distinct from `OptimizeOrchTensors` Pattern 3 which handles cross-function optimization).

5. **Upgrade written param directions**: An alias-origin analysis (`AnalyzeCallAccess`) attributes every read/write back to the parameter it originates from, then upgrades each `In` param that is written to `Out` (write-only) or `InOut` (read and written). Which argument an operator writes is **not** decided here — it is read from that operator's registry declaration (`set_arg_effect`, see [Operators](../ir/05-operators.md#argument-effects)), so `tile.store`, `tile.mscatter`, `tensor.write`, `tensor.assemble`, `tensor.expand_clone`, the `pld.tile.*` / `pld.tensor.*` push and pull family, `pld.system.notify`, `system.syncall` and the composite collectives all reach the same analysis through one table. An argument declared `Write` is not counted as a read: a store landing on a sub-region never reads the untouched remainder. Kwarg-dependent effects resolve per call, so an atomic store or an `AtomicAdd` notify marks its destination read+write while the plain forms do not. Params the user already declared `Out` / `InOut` are left as-is.

   An operator that never declared its effects still counts as reading every argument. That default is now confined to operators the registry has nothing to say about — most of them functional — rather than being the fallback for a hand-maintained list that a new write operator silently escaped.

### GM Identity and Read/Write Ordering

Loading a GM tensor for computation creates a tile value, not an alias that can
replace every use of the tensor. For example, this kernel computes from `x` and
then changes one GM element:

```python
@pl.jit.incore
def kernel(
    x: pl.InOut[pl.Tensor[[16, 32], pl.FP32]],
    out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
):
    r = pl.row_max(x)
    out[0:16, 0:1] = r
    pl.tensor.write(x, [0, 0], pl.const(1.0, pl.FP32))
    return out
```

The reduction receives a `tile.load(x, ...)` result. The final write remains
`tensor.write(x, ...)`, emitted as a GM `pto.store`; it does not become a
`tile.write` into the reduction's input tile. The same rule applies to
`pld.DistributedTensor` parameters, scalar reads, and returned GM aliases.

When a later computation reads `x` after a GM write, it loads the updated value
at that statement. Mutable GM loads are not shared across writes, branches, or
loop iterations. Returning another tensor, or returning nothing, does not
discard the GM write. `InOut` describes argument effects; it does not request an
unconditional whole-tensor store at function exit.

### GM Store Coherence Restriction

An InCore function may not combine a bulk store (`tensor.assemble`, lowered to
`tile.store`) with `tensor.write` on the same underlying GM tensor. The bulk
store uses MTE3 while the scalar store uses the D-cache path; barriers alone do
not guarantee cache-line coherence between those paths on A2/A3. The pass
therefore rejects the combination instead of emitting code that can silently
lose either the scalar overrides or neighbouring bulk-written bytes.

Before applying the restriction, the pass canonicalizes a simple constant
scalar-fill loop into `tensor.full` plus `tensor.assemble`, which then lowers to
`tile.full` plus `tile.store`. The loop must be sequential, zero-based, and
unit-stride; its body may contain one or more `tensor.write` operations and
nothing else. Each write must cover a contiguous region with one loop-invariant
constant value, and the flattened region must satisfy MTE3's 32-byte row
alignment. This keeps full-block fallback fills on the MTE3 path instead of
rejecting them as mixed stores. Dynamic values, non-canonicalizable partial
updates, unaligned regions, and strided scalar loops remain on the D-cache path.
If tentative fill promotion would mix channels on a GM parameter, including
through an alias, the pass retains the function's original scalar-fill loops.
A constant initialization followed by dynamic scalar overrides therefore stays
on the D-cache path. The final coherence check still rejects explicit mixed stores.

The pass also stages a full-tensor `tensor.full` initialization followed only by
scalar updates to that tensor. The scalar updates are redirected to the local
tile, and one `tile.store` writes the completed value to GM at function exit.
This supports dynamic sparse-map construction without mixing MTE3 and D-cache
stores. The rewrite requires a zero-offset, full-shape initialization backed by
a private `tensor.full` result; partial initialization, aliases, additional DMA
stores, or other uses of the GM target remain rejected.

The check follows assignment aliases and loop/branch carries. It is deliberately
conservative: it rejects mixed store paths to one GM tensor even when source
offsets appear disjoint, because the compiler does not yet prove cache-line
separation across symbolic views and control flow. Mixed paths to distinct GM
tensors remain valid.

```python
# Rejected: a partial assignment becomes MTE3 TSTORE, then pl.write uses D-cache.
output[0:1, 0:16] = pl.full([1, 16], dtype=pl.INT32, value=-1)
for i in pl.range(4):
    pl.write(output, [0, i], pl.cast(i, pl.INT32))

# Supported: update the local on-chip value, then issue one GM store.
staged = pl.full([1, 32], dtype=pl.INT32, value=-1)
for i in pl.range(4):
    pl.write(staged, [0, i], pl.cast(i, pl.INT32))
output[0:1, 0:32] = staged
```

Using `tensor.write` for every element is also supported when a single bulk
store is not practical.

### Cache-Policy Declarations for Loads and Gathers

This pass is where a declared GM cache policy stops being metadata and becomes
part of the access. [`OutlineIncoreScopes`](10-outline_incore_scopes.md) left the
declarations on the InCore function as the `cache_policy` attr —
`std::vector<std::pair<int32_t, int>>` (param index, `CachePolicy` as int).
Phase 1 turns those indices back into param `Var` identities once per function,
then adds `{"cache", <policy>}` to every `tile.load` whose source arg is a listed
param: the entry loads it synthesises, the consumer-driven Mat loads, the
input-space bridge loads, and any `tile.load` already in the body (user-written
or produced by an earlier pass). The attr is **erased** when the transformed
function is rebuilt — nothing downstream may see it, because its param indices go
stale the moment a later pass grows the param list.

For `gather_row`, the second operand `src` supplies the GM read policy. The
first operand is the on-chip destination. An explicit `cache` survives conversion
from `tensor.gather_row` to `tile.gather_row`. On loads and gathers an explicit
policy takes precedence over the scope declaration, so
`cache=pl.CachePolicy.DEFAULT` opts one read back into the cache inside a
bypassing scope. The same precedence applies to the new A5 CachePolicy modes.
From here the kwarg simply rides the op through the remaining passes to codegen, the way
`target_memory` does. See
[GM Cache-Access Policy](../language/05-cache-policy.md).

### Phase 2a: Propagate Added Outputs Through Spmd/Group Wrappers

Wrappers are processed in call-graph postorder, so nested Spmd/Group wrappers
see their callees' updated signatures regardless of function name order.
`OutputParameterRewriter` visits each `Call` and `Submit`, adds private `Out`
parameters for the storage needed at that call site, and forwards them to the
callee. Separate calls receive separate storage. No `tensor.create` is inserted
inside a wrapper, and internal outputs do not extend its logical return tuple.

For both `Call` and `Submit`, new outputs precede
trailing communication contexts. Argument-position attributes are adjusted and
the Submit's TaskId result is preserved.

### Phase 2b: Update Orchestration Call Sites

For each orchestration / opaque function that calls a transformed InCore/AIC/AIV
function or a wrapper that absorbed output params in Phase 2a:

1. Insert `tensor.create` for each added output parameter
2. Supply created tensors before any trailing communication contexts

InCore, AIC, AIV, Spmd, and Group functions are skipped from this phase — they were
already rewritten in Phase 1 / 2a.

### Phase 3: Propagate Parameter Directions

The pass resolves callees before callers. A zero-copy tensor reshape shares
the original buffer. When a parameter initially marked as input backs a
reshape and a child writes to that buffer, the pass infers InOut to retain
the incoming data. An explicit Out declaration still describes output-only
storage.

After inference, the pass orders tensor parameters as `In`, `InOut`, then
`Out`. Scalars and communication contexts keep their positions. For a non-void
signature with one result per writable tensor, each newly writable parameter
also gets a result. The pass traces the original results to their storage and
updates `Call` and `Submit` together. For example, promoting `tmp` to `Out`
changes `f(tmp, x, out) -> out` to `f(x, tmp, out) -> (tmp, out)`. A caller that
previously read the only result now reads slot 1. A Submit's task ID moves to
slot 2.

Some kernels and Group/Spmd wrappers acquire their first writable parameters
during conversion. If every logical result can be traced to a complete tensor
parameter, the pass can also repair a missing or partial writeback list. It
returns each writable buffer once in parameter order, including communication
signals and private wrapper storage. For example, a producer returning
`(input, fresh, fresh)` can lower to a kernel returning just the new `Out`.
The caller reuses its read-only argument for the first value and the same
writeback for both aliases. A `Submit` still has one trailing task ID.
Void functions stay void. For incomplete signatures with unknown storage,
the pass preserves the original results.

The host binds an uncalled orchestration entry by position. The pass keeps
its declared directions when a promotion would reorder its arguments or
add public results. Even when a promotion preserves the argument order,
the entry returns its results in the authored order. Internal launches
still use their inferred directions.

## Where a Bridged Load Lands

An operand listed in a conversion's `input_reqs` reaches the converter as a tile:
if it is still a `TensorType`, `BridgeInputSpaces` synthesizes the `tile.load`.
That load has to name a memory space, and the space is **derived from the
consuming operator's own declaration**, never written a second time here.

Each entry names the operand rather than the space:

```cpp
// tensor.matmul: lhs and rhs are bridged as the cube operands of whichever
// matmul the rank dispatch emits.
{{0, {BridgeSpaceOf({"tile.matmul", "tile.batch_matmul"}, 0), "a_trans", /*cube_m_axis=*/true}},
 {1, {BridgeSpaceOf({"tile.matmul", "tile.batch_matmul"}, 1), "b_trans"}}}
```

`BridgeSpaceOf` reads that argument's `set_input_memory` constraint out of
`OpRegistry` and stages it through `StagingSpaceForLoad`. `OpRegistry` is
therefore the single place an operand's memory space is stated, for this pass and
for [`InferTileMemorySpace`](22-infer_tile_memory_space.md) alike.

**A registration cannot write a space of its own.** `InputSpaceReq::demanded_space`
is an `OperandSpace`, a type with no public constructor and no conversion from
`MemorySpace`, so `{MemorySpace::Vec, ...}` does not compile. The only way to
obtain one is `BridgeSpaceOf` / `OperandSpaceOf`, which is what makes "derived,
never authored" an invariant of the type rather than a convention the next
registration can quietly ignore.

**A requirement names every operator that can consume the operand.** The list is
braced even when there is one (`BridgeSpaceOf({"tile.sel"}, 2)`). It matters when
a converter dispatches: `tensor.matmul` emits `tile.matmul` for a 2-D operand and
`tile.batch_matmul` for an ND one, so deriving from the flat op alone would read
an operator an ND call never becomes. All listed operators must declare the same
constraint. That agreement is structural rather than lucky —
[`FlattenTileNdTo2D`](16-flatten_tile_nd_to_2d.md) unrolls the batched op into
the flat one, so the same operand lands in the same buffer either way — and a
divergence throws instead of silently bridging against the wrong name.

**The constraint and the load target are different spaces, and that is the
point.** `tile.matmul` constrains its operands to `Left` / `Right` — L0A and L0B
— but MTE2 fills no L0 buffer, so a load can never satisfy the constraint
directly:

| Operand constraint | Load lands in | Last hop |
| ------------------ | ------------- | -------- |
| `Vec` | `Vec` | none |
| `Mat` | `Mat` | none |
| `Left` / `Right` / `Bias` / `LeftScale` / `RightScale` | `Mat` | `tile.move` added by `InferTileMemorySpace` Phase 2 |
| `Acc` | — | not loadable; an accumulator must be *created* in L0C |

`StagingSpaceForLoad` (`src/ir/memref.cpp`) holds that table, and
`InferTileMemorySpace` applies the same function when it retargets a producer it
placed itself — so a bridged load and an inferred load put the same operand in
the same buffer.

**Failures are loud and early.** Naming an unregistered operator, or one that
declares no `set_input_memory` for that argument, throws while the conversion
registry is being built rather than leaving the bridge with a plausible-looking
default. A new operator cannot silently fall into the gap between the two
registries.

**Not every operand goes through this.** Two other mechanisms place a tile, and
neither is a missing declaration:

- **Self-loading ops** (`tensor.slice`, `tensor.gather`, `tensor.paged_gather`,
  `tensor.gather_row`, `tensor.assemble`, …) synthesize their own loads inside
  the converter, because the load's shape or offset is part of the lowering.
- **Inherit-input ops** (`tile.assemble`, `tile.gather_row`) declare
  `set_output_memory_inherit_input()` or `set_output_reuses_input(idx)`. Their
  space follows the tile they are given — `Mat` for an L1 paged-gather
  accumulator, `Vec` for a UB one — so pinning it with `set_input_memory` would
  force a wrong `tile.move` instead of describing the hardware.

## MatmulSlice Pattern

This is the motivating instance of the general `input_reqs` flow above, not a
mechanism of its own. When `tensor.slice` feeds into `tensor.matmul` or
`tensor.matmul_acc`, the slice must produce a Mat-space tile instead of a
Vec-space tile. `ConsumerSpaceCollector` reads that demand off the matmul's
`input_reqs` like any other consumer's, and the producer answers it with a
natural Mat `tile.load`; a transposed operand (`a_trans` for LHS, `b_trans` for
RHS) gets a zero-copy `tile.transpose_view` at the matmul site. Nothing here
matches on the operator being a matmul — an operand of any op declaring a
non-Vec requirement reaches its producer the same way.

The demand is propagated **through** zero-copy metadata ops that declare `set_output_memory_inherit_input()` — `tensor.slice`, `tensor.view`, `tensor.reshape`, `tensor.reinterpret_view`, `tensor.set_validshape`. So an operand written as `pl.matmul(pl.set_validshape(a[:, :K], rows, K), b)` still loads straight to Mat. An op that aliases its input's storage but omits that declaration breaks the chain: the operand materializes in Vec and needs a `tile.move` to Mat, which is a vector→cube boundary that flips an otherwise pure-CUBE InCore scope to `MIXED` and makes [`ExpandMixedKernel`](26-expand_mixed_kernel.md) split it into an AIC/AIV pair.

### A transposed operand may not be a Mat sub-window

`tile.transpose_view` is a zero-copy *relabel of a whole buffer*: the result's
`pto.alloc_tile` carries the transposed layout at the source's address, and the
two declarations at one address are the entire mechanism.

A `tile.slice` of a Mat-resident parent is not a whole buffer. It reaches
codegen as `pto.subview`, carrying a runtime offset and the **parent's** row
pitch, and neither survives into an `alloc_tile`: a dynamic offset cannot fold
into the constant `addr` (see [`AllocateMemoryAddr`](47-allocate_memory_addr.md))
and the pitch is not in the type. ptoas has no transposing read of such a window
either — it refuses a mat-source `pto.tmov` on a view ("expects mat-source tmov
to use matching src/dst shapes") and refuses `pto.treshape` on one at every
destination size ("expects src and dst to have the same total byte size"). A Mat
window is readable only by `pto.textract`, which has no transposing form.

Codegen therefore **rejects** the combination rather than emitting an alias that
silently reads the parent's first bytes:

```python
parent = pl.slice(query, [512, 128], [0, 0])      # loaded to Mat once
for q in pl.range(8):
    window = pl.slice(parent, [64, 128], [q * 64, 0])
    dot = pl.matmul(key, window, b_trans=True)    # ValueError at codegen
```

Slice the GM tensor and load each window on its own instead — the transpose is
still zero-copy there — or pre-transpose the data in GM and drop the flag.

A window covering its parent's **full extent at a constant `[0, 0]` offset** is
exempt: it names exactly the source's bytes with the source's own pitch, so
codegen folds it back to the parent and proceeds.
[`FlattenTileNdTo2D`](16-flatten_tile_nd_to_2d.md) emits one such slice per page
for a leading-dim-1 batch, so this is ordinary input rather than a degenerate
case.

## Cube Operand M-Axis Boxing

A cube operand has two independent extents, and only one of them is constrained.

- The **logical** extent is essentially free. `pto.tmatmul` derives `M`, `K`, and
  `N` from the operands' *valid* region, bounded at `[1, 4095]` with no
  divisibility rule; `pto.mad` carries a `disable_gemv` clause whose whole
  purpose is selecting the L0A organization at `%m == 1`.
- The **physical** extent must be a whole number of NZ fractal boxes. A box is
  16 rows tall on every generation and dtype; it is
  `32 bytes / sizeof(dtype)` wide (16 for FP16, 32 for INT8). ptoas enforces it
  directly — `'pto.alloc_tile' op expects result boxed tile rows to be a
  multiple of innerRows (16)` — and pto-isa's `TExtract` repeats it as a static
  assertion on the Mat source it reads.

So every cube tile the matmul's M axis runs through is allocated with that extent
rounded up to the box, and the tensor's true extent declared as `valid_shape`:

```python
# Before  (M = 100)
y = tensor.matmul(a, b)          # a: Tensor[[100, 256]]

# After
a_mat = pl.tile.load(a, [0, 0], [112, 256], [100, 256], target_memory=pl.Mem.Mat)
y_tile = pl.tile.matmul(a_mat, b_mat)   # Tile[[112, 512]] valid [100, 512]
```

The padding is free on both axes of the cost model. A `tile.load` moves only the
valid extent, so the DMA is unchanged; and the MAD cost is `ceil(M/16)` passes,
which rounding M up to a multiple of 16 leaves unchanged. The hardware addresses
the narrower valid region inside the full box through compact mode, and
`tile.store` writes only the valid rows, so the observable result is identical.

Making M a multiple of 16 here is also what keeps
[`AutoTileMatmulL0`](20-auto_tile_matmul_l0.md) legal at the boundary: that pass
picks a 16-aligned tile and peels the remainder, and a multiple of 16 can only be
split into 16-aligned pieces, tail included. It therefore needs no boundary
special case.

### Which axis carries M

M does not always land on the row axis. An `a_trans` operand is loaded
*naturally* and reinterpreted by a zero-copy `tile.transpose_view`, so its
loaded tile has `K` on rows and `M` on **columns** — the box rule follows M to
whichever axis holds it (`InputSpaceReq::cube_m_axis` resolves the axis from the
operand's own transpose flag):

```python
# a: Tensor[[128, 100]], a_trans=True — M is the load's column extent
a_mat = pl.tile.load(a, [0, 0], [128, 112], [128, 100], target_memory=pl.Mem.Mat)
a_t   = pl.tile.transpose_view(a_mat)   # Tile[[112, 128]] valid [100, 128]
```

That also means the *granularity* differs per tile even though the padded extent
must not: an Acc box is 16 rows for every dtype, while a transposed operand's
column box is `32 / sizeof(dtype)`. A transposed INT8 operand therefore needs 32,
and the accumulator paired with it has to adopt that same 32 — each taking its
own would give a 128-row product against a 112-row accumulator, which
`tile.matmul_acc` rejects. `InputSpaceReq::m_align_from_arg` names the left
operand as the single decider, and the alignment is the lcm of its box and the
accumulator's 16 rows (every granularity involved is a power of two, so the lcm
is the max).

The rule rides on the *demand*, not on one code path. Four sites can answer a
matmul's operand requirement, and all four box: `BridgeInputSpaces` for an operand
that is still a tensor at the call; `HandleConsumerDrivenLoad` when a
`tensor.slice` (or any `set_output_memory_inherit_input()` chain) answers it at
the producer; the Phase-1 entry loop when the producer is a parameter, which
is what a `pl.matmul(pl.set_validshape(a, ...), b)` reaches; and
`HandleBoxedAccCreate` for an accumulator, which is allocated rather than loaded.
`ConsumerSpaceReq` therefore carries the box flag alongside the memory space. When
several consumers share one producer, the rows are boxed only if every one of them
asks for it, so a consumer that reads the tile at its declared physical shape is
never handed a padded one.

### `tensor.matmul_acc` boxes its accumulator with its operand

`tensor.matmul_acc` takes exactly `tensor.matmul`'s M constraint, because the two
cube tiles the M axis runs through must be boxed *together*: `tile.matmul_acc`
requires the accumulator and the matrix product to agree on physical M, so boxing
the left operand alone would trade a ptoas rejection for an operand-mismatch one.

The accumulator is never loaded — nothing but the matrix unit writes L0C — so its
allocation is the site that answers the demand. `HandleBoxedAccCreate` rewrites
the `tensor.create` that seeds it, and the narrowing rides on a separate
`tile.set_validshape` because `tile.create` takes no valid extent:

```python
# Before  (M = 100)
acc = pl.create_tensor([100, 64], pl.FP32)
c = pl.matmul_acc(acc, a, b)

# After
acc_storage = pl.tile.create([112, 64], dtype=pl.FP32, target_memory=pl.Mem.Acc, compact=True)
acc_tile = pl.tile.set_validshape(acc_storage, 100, 64)   # Tile[[112, 64]] valid [100, 64]
a_mat = pl.tile.load(a, [0, 0], [112, 128], [100, 128], target_memory=pl.Mem.Mat)
c_tile = pl.tile.matmul_acc(acc_tile, a_mat, b_mat)
```

Two details this path settles that the operand path does not:

- **The space is stated, not left to [`InferTileMemorySpace`](22-infer_tile_memory_space.md).**
  The plain `tensor.create` conversion deliberately leaves `target_memory` unset,
  having no consumer context to derive it from; here there is one, and it is the
  same demand that asked for the boxing. Stating it also matters for correctness:
  an Acc tile's implicit view is boxed NZ, so a seed left unresolved would carry
  the raw row-major view and disagree with the `tile.matmul_acc` result it is
  carried against across a split-K loop.
- **The demand crosses the loop carry.** A split-K accumulator is allocated before
  the loop and reaches its `tile.matmul_acc` as an `IterArg`, so
  `ConsumerSpaceCollector` matches operands with `AsVarLike` (an `IterArg` carries
  its own `ObjectKind`) and records a propagation edge from each `IterArg` to the
  value that seeds it.

The boxed accumulator is declared **compact**. `mad` lays the product out at a
pitch of `ceil(validRow/16)*16` — 112 for a 100-row product — while a
non-compact reader derives its stride from the physical row count, which the box
rounded to 112 or, at a 32-row alignment, to 128. Compact makes every reader
recompute the pitch `mad` actually used; without it `AccCompactValid` rejects the
program (issue #2470).

### The `N` granularity

`M`'s alignment reconciles the tiles it runs through — a `Mat` operand and its
accumulator (see `ResolveCubeMAlignment`). `N`'s has to reconcile *memory
spaces* instead, which `M`'s does not:

- the right operand is loaded into `Mat` and then promoted on to `Right` by
  [`InferTileMemorySpace`](22-infer_tile_memory_space.md), and `Right` boxes the
  same 512-byte fractal under the opposite `slayout`, which swaps the row and
  column granularities:

    | Space | `slayout` | fp32 box | fp16 box |
    | ----- | --------- | -------- | -------- |
    | `Mat` | `row_major` | 16 x 8 | 16 x 16 |
    | `Right` | `col_major` | 8 x 16 | 16 x 16 |

- the product lands in an `Acc`, whose `N` box is 16 for every dtype.

Both numbers are real, and ptoas asks for each against the tile that carries it,
so rounding to `Mat`'s 8 alone yields a box that clears the load and is rejected
one op later at `Right`. `ResolveCubeNAlignment` therefore takes the lcm of all
three; every granularity is a power of two, so the lcm is the maximum.

Scope, and what is deliberately left out:

| Case | Boxed? | Why |
| ---- | ------ | --- |
| 2-D `tensor.matmul` left operand | Yes, on rows | Its row axis is M, whose box height is 16 for every dtype |
| 2-D `tensor.matmul_acc` left operand and accumulator | Yes, on rows | Same axis, same rule — and the op requires the two to agree on physical M, so they move together |
| `a_trans` left operand, and the accumulator paired with it | Yes, on columns | The natural load's row axis is K, so M is the column extent; the accumulator adopts that operand's column granularity via `m_align_from_arg` |
| 2-D `tensor.matmul` right operand | Yes, on the axis carrying `N` | Columns normally; rows under `b_trans`, whose natural load puts `K` on the columns. `N`'s padded cells land outside the result's valid region, so nothing reads them |
| `tensor.matmul_acc` right operand | No | Its accumulator has to agree with the product on physical `N` just as it does on `M`, which needs the same cross-tile decider reaching the `tile.create` that allocates it |
| Either operand's `K` axis | No | Padding the reduction axis would feed uninitialised L1 into the sum unless the hardware masks by valid col, which is unverified; [`AutoTileMatmulL0`](20-auto_tile_matmul_l0.md)'s `PH-AT-007` declines it for the same reason |
| Rank >= 3 operand | No | It lowers to `tile.batch_matmul`, whose rows [`FlattenTileNdTo2D`](16-flatten_tile_nd_to_2d.md) row-packs into one `[B*M, N]` tile — the box rule binds that packed extent, not this dimension |
| Dynamic extent | No | No compile-time box to round to |

Every case this pass declines still reaches a PyPTO-level error rather than a
ptoas one: [PTO codegen](../codegen/00-pto_codegen.md#boxed-tile-extents)
validates the box grid of every `pto.alloc_tile` it emits.

## Session-bound async transfers

`pld.tensor.put_async_event` and `pld.tensor.get_async_event` lower to the internal
`pld.tile.put_async` and `pld.tile.get_async` ops. The endpoints stay in GM. The
destination alias, event, session and submission controls are preserved.

For RDMA, the pass inserts a `tile.create` for a `[1, 512]` UINT8 Vec tile at
`make_session` if scratch is omitted. Each submission through that session or an
SSA alias uses the same tile as its fifth operand. Both memory planners see the
workspace lifetime before allocating UB. URMA keeps four operands. The later
`MaterializeAsyncSessions` pass still handles session merging and event completion.

## Logical shapes with aligned DN storage

A DN FP32 tensor of shape `[10, 32]` loads into a Vec tile of shape `[16, 32]` with ten valid rows. Binary operations reconcile the storage shapes of equally sized operands even if the result is discarded. Before reshaping to `[5, 64]`, the compiler converts the data to ND and extracts the ten logical rows. The reshape sees exactly 320 elements.

## Transpose Lowering

`tensor.transpose` lowers to `tile.transpose(input, axis1, axis2)`. [`FlattenTileNdTo2D`](16-flatten_tile_nd_to_2d.md) materializes a flat 2D DN transpose by copying its ND transpose view. For a 2D ND transpose or a page of a higher-rank transpose, it supplies a source-shaped scratch tile for `pto.ttrans` before memory allocation. The example below uses ND input.

```python
# Before
y = tensor.transpose(x, 0, 1)

# After (this pass)
y_tile = pl.tile.transpose(x_tile, 0, 1)   # 3-arg, no scratch

# After FlattenTileNdTo2D (scratch materialized there)
transpose_tmp = pl.tile.create(x.shape, x.dtype, target_memory=x.memory_space)
y_tile = pl.tile.transpose(x_tile, 0, 1, transpose_tmp)
```

## Scatter Update Lowering

Scatter operations use logical row counts. The pass converts DN matrices to ND and removes storage-only rows before constructing masks or flattening indices. For example, a `[2, 8]` INT32 index loaded into an aligned `[8, 8]` tile supplies 16 row numbers in logical row order. For column scatter, only the temporary row offsets need block alignment. Their valid extent remains the source row count.

`tensor.scatter_update` / `tile.scatter_update` (whole-row scatter, `dim=-2` only) lower to a per-element `tile.scatter` (`pto.tscatter`) plus a `tile.sel` preserve-blend. The hardware `pto.tscatter` writes per element using a flattened destination index (`dst.flat[idx[k, c]] = src[k, c]`) and treats its `dst` operand as **write-only** (unwritten slots are not preserved), so the pass reconstructs the "keep `input` on unwritten rows" semantics itself.

The whole-row update `input[index.flat[k], :] = src[k, :]` is expressed as a flat index:

```text
flat_idx[k, c] = index.flat[k] * d + c          # d = feature width (= src cols)
```

The flat-index arithmetic is built **entirely in i32**, and only the finished row-major `[n, d]` index is narrowed to the `pto.tscatter`-required width (i16 for 2-byte data, i32 for 4-byte) via a single trailing `tile.cast`. Computing in i32 keeps every intermediate tile in a canonical, 32-byte-aligned, row-major layout — narrowing earlier would either cast a `col_major [n, 1]` view (which `tile.cast` mis-orders) or produce an unaligned 2-byte `[b, s]` tile (`cols * 2` bytes is not 32-byte aligned).

Generated PTO op sequence (FP32 `[32, 32]` input, `[2, 8]` index, `[16, 32]` src):

| # | PTO op | Produces |
| - | ------ | -------- |
| 1–3 | `pto.tload` ×3 | `input_tile`, `index_tile`, `src_tile` |
| 4 | `pto.tci` | column arange `[1, d]` = `0..d-1` |
| 5 | `pto.texpands` | zero template `[n, d]` |
| 6 | `pto.tcolexpand` | `col_nd[k, c] = c` |
| 7 | `pto.tmuls` | `row_base[k] = index.flat[k] * d` (index reshaped to `[n, 1]`) |
| 8 | `pto.trowexpandadd` | `flat_idx = col_nd + row_base` → `[n, d]` |
| 8a | `pto.tcvt` | narrow `flat_idx` i32→i16 (**2-byte dtypes only**) |
| 9 | `pto.texpands` | zeroed scatter base `[m, d]` |
| 10 | `pto.tscatter` | `scattered` = src into zeroed base (written = src, unwritten = 0) |
| 11–12 | `pto.texpands` ×2 | mask zero base `[m, d]`, ones src `[n, d]` |
| 13 | `pto.tscatter` | `mask` = ones into zeroed base (written = 1, unwritten = 0) |
| 14 | `pto.tcmps` | `pred = (mask != 0)` |
| 15 | `pto.tsel` | `out = sel(pred, scattered, input_tile)` |
| 16 | `pto.tstore` | write `out` to the output tensor |

`tile.sel` (not `input * mask`) reconstructs the preserve blend so the lowering emits no `pto.tmul`, which A2/A3 reject for bf16/i8. The index `reshape [b, s] → [n, 1]` is a buffer-view realias, not a separate PTO op.

## Flat Gather Lowering

`pl.gather(src, index=idx)` and `pl.gather(src, idx)` emit the existing
`tensor.gather` **without a `dim` attribute**. This means flat element indexing,
`out = src.reshape(-1)[idx]`; an explicit `dim` keeps the existing axis semantics.

The converter chooses the operation from the source's type after earlier
producers have been lowered:

| Source at conversion | Lowering |
| -------------------- | -------- |
| GM `TensorType` / local `DistributedTensorType` window | Keep the source in GM; load only the indices if necessary; emit `tile.mgather(..., coalesce="elem")` into Vec |
| On-chip `TileType` | Reuse a proven packed source, otherwise pack it; allocate index-shaped INT32 scratch; emit `tile.gather` |

Flat gather loads its own indices and keeps a GM source in GM. After producer
lowering it checks that tile indices are unboxed and in Vec. Flat DN matrices
can reach `ResolveBackendOpLayouts` directly. A physical transpose to ND also
packs a strided source, so it needs no extra extraction. Normalize earlier
when trimming storage-only rows or computing row offsets for axis gather.
Scratch/result valid shapes are restored
explicitly for `tile.gather`. See the [operator contract](../ir/05-tensor-tile-ops.md)
for dtype, shape, alignment, and bounds requirements.

Other strided sources are packed using `tile.extract` for floating point or exact integer
`tile.adds(..., 0)` for INT16/INT32, which A2/A3 TEXTRACT cannot copy.
The converter receives a read-only `ConversionContext` containing packed-storage
facts collected from earlier lowered producers in one SSA traversal. Registered
functional tile results with fresh storage are proven packed; plain aliases and
`tile.set_validshape` preserve that proof. Other views, parameters, and control-flow
results remain unknown and keep the copy. An empty `TileView.stride` alone is not
proof: `tile.slice` can retain its parent's physical pitch without storing it there.

## Paged Gather Lowering

`tensor.paged_gather(src, indices, block_table, ...)` gathers scattered rows of a paged KV pool directly into an on-chip buffer (L1 / `Mem.Mat` by default, or UB / `Mem.Vec`). The hardware `pto.tgather` instruction can only write UB, so paged-gather-to-L1 is **not** an indexed gather instruction — it is a fully-scalar per-row `GM → on-chip` DMA loop on the **Cube core (AIC)**. `src`, `indices`, and `block_table` are kept as GM tensors (the op is registered self-loading, so the framework does not preload them into Vec tiles).

The pass materializes the loop directly:

```text
rows = tensor.dim(indices, last_axis)                  # runtime gathered-row count
acc  = tile.create([max_indices, size], target_memory=space)   # static on-chip buffer
for i in [0, rows):                                    # ForStmt, iter_arg = acc
    idx   = tensor.read(indices, [i])                  # scalar GM read (pto.load)
    phys  = block_table[idx // block_size] * block_size + idx % block_size   # scalar
    acc   = tile.gather_row(acc, src, [i, 0], [phys, col_off], [1, size])    # GM->on-chip
    yield acc
```

`tile.gather_row` is a DPS op that writes one physical GM row straight into a
sub-region of the accumulator: `pto.subview` of `acc` + `pto.partition_view` of
`src` + `pto.tload` (`GM → on-chip`) — **no `pto.tmov`**. An L1→L1 `tmov` is
unsupported on a2a3 (L1 can only be filled via `GM → L1` `tload`), so the row is
loaded straight into the accumulator's sub-region rather than assembled.

Only the small index / page-table metadata is scalar-read from GM; the bulk KV data goes straight `GM → L1` via `pto.tload` and never touches UB — eliminating the GM round-trip that a `gather_kv → qk_pv` pipeline pays today. `is_trans=True` (Mat only) loads each row transposed into column offset `[0, i]`, giving the matmul B-operand layout. `max_indices` sizes the L1 buffer statically; the runtime `rows` count drives the loop bound, so dynamic gather counts are supported.

**Boxed (NZ) sub-region alignment.** An L1 (`Mem.Mat`) accumulator carries the matmul-operand NZ fractal layout, where `pto.subview` sizes must be whole multiples of the inner box (`M0 = 16` rows; `C0 = fractal_bytes / dtype_bytes / 16` cols). A per-row gather writes a single row, so `tile.gather_row` codegen emits a **box-aligned physical size** (`phys_rows = round_up(1, 16)`, `phys_cols = round_up(size, C0)`) while marking only the real extent valid (`valid = [1, size]`); the `tload` then fills just that row. UB (`Mem.Vec`, `slayout = none_box`) tiles have no inner box and use the exact `[1, size]` size. The gathered L1 tile is consumed by `tensor.matmul` directly (its natural use as a matmul operand).

### Kernel-Driven Gather (`tensor.create_l1` + `tensor.gather_row`)

`tensor.paged_gather` hardcodes its per-row source address (`block_table[idx // bs] * bs + idx % bs`). When the kernel needs arbitrary gather logic — multi-source selection, invalid-row clamping, overlay pools — it builds the same L1 accumulator itself from two tensor-level primitives, the flexible counterpart of `paged_gather`:

| Op | Lowers to | Role |
| -- | --------- | ---- |
| `tensor.create_l1(shape, dtype, transpose=...)` | `tile.create(target_memory=Mat, transpose=...)` | seed the loop-carried L1 accumulator |
| `tensor.gather_row(acc, src, dst_off, src_off, shapes, transpose=..., valid_shape=..., cache=...)` | `tile.gather_row` (DPS) | DMA one **caller-addressed** GM row into `acc` |

Both deduce a `TensorType`, so the gathered result composes with tensor-level `tensor.matmul` / softmax; both are registered self-loading (`src` stays GM). The caller computes `src_off` and the `dst_off` slot, then fills the accumulator row by row in its own loop.

**Dynamic transfer length (`valid_shape`).** `shapes` must stay compile-time constant: it becomes `pto.subview`'s `sizes`, which the PTO dialect types as a static `I64ArrayAttr` (`SubViewOp` in `PTOOps.td`). The optional `valid_shape` carries the *runtime* extent instead — it feeds the subview's `valid_row` / `valid_col`, declared `Optional<Index>` SSA operands, and the GM `pto.partition_view` sizes, which accept a dynamic `?` dim. So a dynamic row count changes neither the allocation nor the box alignment below: the sub-region stays statically `shapes`-sized and only the copy length varies. Omitting `valid_shape` transfers the whole window, which is the pre-existing behaviour.

This turns a run of consecutive rows whose length is only known at runtime into one call instead of a guarded per-row loop:

```python
kv = pl.create_l1([128, HEAD_DIM], pl.BF16)
# r1 is a runtime Scalar[INDEX] — e.g. a page-boundary split point
kv = pl.gather_row(kv, pool, [0, 0],  [b0, 0], [128, HEAD_DIM], valid_shape=[r1, HEAD_DIM])
kv = pl.gather_row(kv, pool, [r1, 0], [b1, 0], [128, HEAD_DIM], valid_shape=[128 - r1, HEAD_DIM])
oi = pl.matmul(q, kv, b_trans=True)
```

**Bounds are on the written region, not the window.** `shapes` sizes the static `pto.subview`, so with a runtime `dst_offset` the declared window may reach past the destination — in the example above run 2 declares rows `[r1, r1 + 128)` on a 128-row tile. That is sound only because the transfer is bounded by `valid_shape`, not by `shapes`: the rows actually written are `[r1, r1 + (128 - r1))`, which stay inside. The caller's obligation is therefore `dst_offset + valid_shape <= dst.shape` per dimension; `dst_offset + shapes` need not fit. The two-run form above is covered on device by `test_gather_row_two_run_split`.

`valid_shape` is keyword-only in the DSL — `transpose` already owned the sixth positional slot, and taking it would silently reinterpret an existing `gather_row(..., shapes, True)` call. At the IR level it is a positional operand rather than an attr precisely because it may be a runtime value: it has to stay in the use-def chain so SSA/liveness keep the scalar alive. It is rejected together with `transpose=True` (see below) — that path would need a runtime *column* extent on a boxed NZ tile, which is unverified on device. The deducer rejects any *provable* violation of `0 <= valid_shape[i] <= shapes[i]`; a symbolic extent it cannot decide is accepted, which is the case the operand exists for.

**Transpose (ZN) for a `b_trans` matmul operand.** `transpose=True` makes the gathered tile a transposed matmul B-operand without a GM round-trip:

- `tensor.create_l1(..., transpose=True)` allocates the **transposed Mat (ZN) fractal** (`blayout = row_major`, `slayout = col_major`) — the layout a `b_trans` operand carries.
- `tensor.gather_row(..., transpose=True)` places the GM row `[r, c]` as the L1 column `[c, r]`. `pto.tload` does not transpose, so codegen presents `src` as a **DN-strided view** (`pto.make_tensor_view ... {layout = #pto.layout<dn>}`, shape/strides swapped, same base ptr) and partitions the row as a column — the `tload` then runs `DN → NZ`, which *is* the transpose. (`paged_gather`'s `is_trans=True` shares this `tile.gather_row` path.) A straight `ND → NZ` `tload` would scramble the fractal layout.

## AIV-Split Boundary Lowering (`tensor.aiv_shard` / `tensor.aic_gather`)

`tensor.aiv_shard` / `tensor.aic_gather` are the **`@pl.jit` / `pl.spmd` author-facing** form of the cube↔vector AIV-split boundary. They are emitted by `pl.aiv_shard(x)` / `pl.aic_gather(x)` when the operand `x` is a high-level **Tensor** (e.g. a `pl.matmul` result), inside a `for aiv_id in pl.split_aiv(...)` region:

```python
raw = pl.matmul(q, k, b_trans=True, out_dtype=pl.FP32)   # Tensor, OUTSIDE the region
for aiv_id in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
    h = pl.aiv_shard(raw)     # C->V: tensor.aiv_shard — full [M, N] -> lane half [M/2, N]
    s = pl.softmax(h)         # AIV vector work on the half
    full = pl.aic_gather(s)   # V->C: tensor.aic_gather — halves -> full [M, N]
oi = pl.matmul(full, v, out_dtype=pl.FP32)               # Tensor, OUTSIDE the region
```

This pass lowers each **1:1** to its tile op (`tensor.aiv_shard` →
`tile.aiv_shard`, `tensor.aic_gather` → `tile.aic_gather`).
[`LowerAutoVectorSplit`](25-lower_auto_vector_split.md) prepares the authored
boundary valid extents without synthesizing boundaries or repartitioning the
body. `ExpandMixedKernel` then lowers the explicit crossings to cross-core
`tpush`/`tpop` operations.

**Constraints** (enforced by the tensor-level deducer and the DSL parser, not this pass):

- **2D-only** — `UP_DOWN` / `LEFT_RIGHT` are only well-defined on the 2D physical tile view; an N-D operand is rejected with a `pl.reshape`-to-2D hint (an N-D tensor would flatten to `[product(leading), last]`, so a pre-flatten row split would not match the contiguous half the lowering physically takes).
- **Region-only** — the `tensor.*` form is reachable solely through the `pl.split_aiv` region (which supplies the split mode). The outlined low-level `pl.tile.aiv_shard(t, split=N)` form stays tile-only; a Tensor operand there is rejected.
- **Distributed rejected** — a `DistributedTensorType` operand is out of scope (AIV/AIC split only) and is rejected upstream.

**Conversion details:**

- **Split-kwarg forwarding.** The `split` int attr (`1` = `UP_DOWN`/axis0, `2` = `LEFT_RIGHT`/axis1, the tpush/tpop encoding) is passed through verbatim to the tile op, which halves (shard) or doubles (gather) the split-axis extent.
- **Boundary memory.** The tile-level split deducer intentionally leaves the boundary memory space null (the deduction fixpoint must not inherit an input-side layout); `OpRegistry::Create` then fills it from the tile op's `set_output_memory` declaration, so this converter needs no re-attachment of its own. That space is the **consuming lane's**: `tile.aiv_shard` → `Vec` (AIV pops the half into UB), `tile.aic_gather` → `Mat` (AIC pops the full tile into L1, the space `ExpandMixedKernel` builds its V→C tpop in). The operand side is the mirror — `Acc` for the shard, `Vec` for the gather — and is enforced by the `AivSplitValid` verifier rather than declared as an input constraint, because a violated input constraint would make `InferTileMemorySpace` *insert a move* to the required space instead of reporting the authoring error.
- **No synthesized load.** The realistic (region-only) operand is already an on-chip tile by the time the converter runs (its producer — a cube matmul for `aiv_shard`, a Vec vector op for `aic_gather` — lowered earlier in this same pass), so no `tile.load` is injected; `aiv_shard` / `aic_gather` **are** the cross-core transfer.

**Recognized before this pass.** Because the `tensor.*` form survives from `OutlineIncoreScopes` until this pass runs, earlier stages already treat it as the AIV-split boundary: `ClassifyCallAffinity` rolls both `tensor.*` and `tile.*` shard/gather up as `MIXED` (so cube/vector outlining splits correctly), and `SplitAivStructuralVerifier` requires both forms to be region-scoped.

## Example

**Before**:

```python
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def main_incore_0(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
        y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
        return y

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
        y: pl.Tensor[[64], pl.FP32] = self.main_incore_0(x)
        return y
```

**After**:

```python
@pl.program
class After:
    @pl.function(type=pl.FunctionType.InCore)
    def main_incore_0(
        self, x: pl.Tensor[[64], pl.FP32],
        ret0_out: pl.Out[pl.Tensor[[64], pl.FP32]]
    ) -> pl.Tensor[[64], pl.FP32]:
        x_tile: pl.Tile[[64], pl.FP32] = pl.load(x, (0,), (64,))
        y_tile: pl.Tile[[64], pl.FP32] = pl.tile.add(x_tile, x_tile)
        ret0_store: pl.Tensor[[64], pl.FP32] = pl.store(y_tile, (0,), ret0_out)
        return ret0_store

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
        ret0_out: pl.Tensor[[64], pl.FP32] = pl.tensor.create((64,), dtype=pl.FP32)
        y: pl.Tensor[[64], pl.FP32] = self.main_incore_0(x, ret0_out)
        return y
```

Key changes:

- `pl.add(x, x)` → `pl.tile.add(x_tile, x_tile)` (op conversion)
- `tile.load` inserted at entry, `tile.store` at exit
- `Out` parameter `ret0_out` added to InCore function
- `tensor.create` inserted at orchestration call site

## Loop-Carry Valid-Shape Repair

For two ordinary 2D tensors, `tensor.matmul` already infers valid M/N from its operands
while retaining physical M/N. For example, `[32,128]` valid `[17,128]` multiplied by
`[128,32]` valid `[128,24]` produces physical `[32,32]`, valid `[17,24]`, without a
user-written `set_validshape`. Transpose flags select the same axes for both shapes.
This pass preserves that distinction in the Acc tile and stores only the valid rectangle.

`ConvertToSSA` reconciles fresh 2D tensor accumulator carries with loop-external valid
extents before verification. It uses explicit metadata narrowing for the seed and the
accumulating branch, without changing `tensor.matmul_acc` inference.

This does not eliminate carry repair: loop carries are still typed from their seeds,
conversion introduces boxed physical shapes and Acc layout/compact metadata, and the
batched and `matmul_acc` tensor inference contracts are unchanged. A peeled first product
can therefore have a narrower valid region than its seed:

```python
acc = pl.create_tensor([M, N], dtype=pl.INT32)          # full box
for k0 in pl.pipeline(0, K, K_TILE, stage=2):
    xk = pl.slice(x, [M, K_TILE], [m0, k0], valid_shape=[v, K_TILE])   # runtime v
    if k0 == 0:
        acc = pl.matmul(xk, wk, b_trans=True, out_dtype=pl.INT32)
    else:
        acc = pl.matmul_acc(acc, xk, wk, b_trans=True)
```

The carry is typed from its **init value alone** — `ConvertToSSA` mints the `IterArg` from
the seed, this pass re-mints it from the converted seed, and both force the loop's
`return_var` back to that type — so the narrowing dies at the loop boundary. `mad` writes
L0C at an N-fractal stride of `ceil(v/16)*16` while a reader that believes the full box
height walks it at the physical row pitch, corrupting every N-fractal above the first
(issue #2470).

Before returning, this pass therefore calls `narrow_loop_carry::NarrowAccCarries` on each
function: an Acc carry seeded by `tile.create` (also through a direct `set_validshape`)
is re-declared at the extent its yields
prove — `tile.create(compact=True)` plus `tile.set_validshape` — and the body's def-use
closure is re-typed through the operators' own deducers. Repairing it in the pass that
creates it keeps the pipeline verifiable; leaving it would publish a carry the `TypeCheck`
diagnostic and the `AccCompactValid` property verifier reject. `FlattenTileNdTo2D` calls
the same helper, for an ND seed whose narrowing only appears when `tile.batch_matmul` is
unrolled into 2D matmuls.

For a loop such as `pl.pipeline(0, 2, stage=2)`, the same repair supports a direct
`pl.matmul_acc(acc, lhs, rhs, init_cond=(kb == 0))` update. It derives the valid M/N
from the operands when the accumulator is a private, unbound allocation, the loop
is statically nonempty, and the update overwrites on the first iteration. The valid
extents must be visible at loop entry. The seed carries both valid extents through the
loop to the store and retains its compact mode when the row pitches coincide. For
example, a single-fractal `[16, N]` allocation can store seven valid rows at the physical
row pitch. See [#3475](https://github.com/hw-native-sys/pypto/issues/3475).

For other carry repairs, a pitch match skips the rewrite unless an already-narrowed seed
needs its compact metadata aligned with the yield. The repair also requires the narrowed
extent at the seed declaration, before the loop body.

## Implementation

**Header**: `include/pypto/ir/transforms/passes.h`

**Pass entry**: `src/ir/transforms/convert_tensor_to_tile_ops_pass.cpp` retains
program-level phase ordering, direction propagation, carry repair, and the
`IncoreTileOps` verifier. Private implementations live in
`src/ir/transforms/tensor_to_tile/`:

| File | Responsibility |
| ---- | -------------- |
| `incore_conversion.cpp` | Consumer/value-flow analysis, operand loads and bridges, op conversion, and return storage materialization |
| `gm_access.cpp` | Scalar-update canonicalization, GM alias/access analysis, mixed-store diagnostics, and parameter direction upgrades |
| `output_propagation.cpp` | Wrapper output propagation and caller storage allocation, including Call/Submit shape substitution |
| `type_propagation.cpp` | Shared SSA type propagation through assignments, loops, and branches |
| `internal.h`, `type_propagation.h` | Private stage contracts and the shared mutator declaration |

Each kernel conversion owns its analyses and mutator state together. The shared
mutator retains mapped-from variables for its lifetime; moving its methods out of
line does not change that ownership. The pass API and conversion registry remain
unchanged.

**Python binding**: `python/bindings/modules/passes.cpp`

**Tests**: `tests/ut/ir/transforms/test_convert_tensor_to_tile_ops.py`, `tests/ut/ir/transforms/test_narrow_loop_carry_valid_shape.py` (the carry repair)

## Pass Properties

| Property | Value |
| -------- | ----- |
| Required | SSAForm, SplitIncoreOrch, NormalizedStmtStructure |
| Produced | SSAForm, IncoreTileOps, NormalizedStmtStructure, AivSplitValid |
| Invalidated | AivSplitValid |

`AivSplitValid` is both invalidated and re-produced, which forces a second verification of the split regions here. `OutlineIncoreScopes` establishes the property while the AIV-split boundary is still `tensor.aiv_shard` / `tensor.aic_gather`; a TensorType carries no memory space, so the verifier's boundary memory-contract check is necessarily skipped there. This pass rewrites those ops to their tile form and attaches the declared boundary memory, which is exactly what that check inspects.

## Key Components

| Component | Role |
| --------- | ---- |
| `TensorArgsInConvertedOpsCollector` | IRVisitor — identifies tensor params needing entry loads |
| `ConsumerSpaceCollector` | IRVisitor — collects each variable's consumer-demanded memory space from `input_reqs` |
| `TypePropagatingMutator` | Base IRMutator — propagates type changes through control flow |
| `TensorToTileMutator` | IRMutator — converts tensor ops to tile ops via OpConversionRegistry |
| `OutputParameterRewriter` | Propagates output parameters through wrappers or allocates them at orchestration call sites (Phase 2) |
| `IncoreTileOpsVerifier` | IRVisitor — checks Functional InCore/AIC/AIV bodies with the same external/runtime-bound exclusions as conversion |

## Scope

| Function type | Action |
| ------------- | ------ |
| Functional InCore / AIC / AIV | Converted (tensor ops → tile ops); Phase 1 may add `Out` params; core type preserved |
| Any Buffer-stage function | Unchanged; its explicit storage and data/metadata effects are already lowered |
| Spmd / Group | Exposes storage required by each inner call as private `Out` params (Phase 2a) |
| Orchestration / Opaque | Call sites updated — `tensor.create` inserted for each new `Out` param (Phase 2b) |
