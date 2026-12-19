# LowerTileToBuffer Pass

Converts planned device Tile SSA into explicit Buffer operations at the final
device representation boundary. PTO codegen receives allocation handles and
destination operands directly.

## Default whole-kernel selection

`enable_buffer_ir` is a bool and defaults to `True`. The normal pipeline runs
`SelectBufferIRFunctions` immediately before `MaterializeSemanticAliases`, after
`InitMemRef`. Selection is recorded in the function's `buffer_ir_selected`
attribute and is never recomputed after storage rewrites. Only selected functions
receive Buffer storage legalization, storage verification and final conversion.
Unselected functions retain the Tile pipeline. Codegen dispatches by final function
stage, so one orchestration can call both representations with unchanged Submit
results and dependencies. Final structural, SSA, type and call checks cover the
whole program. A selected kernel's compilation, verification or execution error
propagates; there is no catch-and-recompile fallback.

The default a2/a3 rollout accepts statically sized rank-2 dense Vec and ordinary cube kernels
with PYPTO, DSA_RP and PTOAS planners. Physical rows must be 32-byte aligned;
valid extents may be static partial rectangles or supported runtime rectangles within the physical shape.
Elementwise Tile operands and their destination must have matching physical shapes
and valid extents; matching valid extents alone do not qualify.

Stores with an explicit `shapes` operand retain Tile IR. The default Buffer
store recipe accepts only the three-operand form; selection rejects the explicit
partition form before storage planning rather than failing during final lowering.

| Operations | Element types |
| ---------- | ------------- |
| Ordinary packed ND GM load/store | FP16, BF16, FP32, INT32 |
| add, mul | FP16, FP32, INT32 |
| sub, div, maximum, minimum, abs, exp, sqrt, neg, relu, log, recip | FP32 |
| adds, subs, muls, divs, maximums, minimums, lrelu, full | FP32 |
| row_max, row_sum, row_min, row_prod | FP32, positive static valid |
| row_expand_add/sub/mul/div/max/min | FP32, positive static valid, contiguous column carrier |
| col_sum/max/min/prod | FP32, positive static valid, sequential reduction |
| col_expand_add/sub/mul/div/max/min | FP32, positive static valid, single-row carrier |
| transpose | FP32, full-valid dense rank-2 matrices |

Scalar parameters use the existing scalar ABI; element operands receive explicit
conversion during lowering. `full` followed by store also qualifies without a
load. BF16 transfer support does not include BF16 arithmetic or fill. `recip`
requires a distinct destination, enforced by storage legalization and verification.
Precision attributes retain their existing native policy. GM return aliases must
resolve to parameters whose types match the declared results, including TensorView
metadata; kernels with mismatched return views retain Tile IR.

Stores with an explicit `shapes=` partition also retain Tile IR. The Buffer
store recipe currently derives its partition from the source valid shape and
does not carry the separate partition operand, even for rank-2 destinations.

The FP32 row recipes accept dense allocation-backed matrices and static positive
valid extents. Reductions write a column-major `[R,1]` destination whose physical
rows are a multiple of eight. Broadcast reads that column vector and preserves
the matrix's physical shape and valid rectangle. Scratch is an explicit,
full-valid FP32 tile covering the source's physical shape. It remains an explicit
operand during planning; Buffer IR declares its write effect. Reduction source, scratch and destination
must be disjoint. Broadcast may reuse its matrix exactly, but never its column
vector. A column vector retains its typed descriptor when storage addresses are
reused; it is not reinterpreted as a row-major window.

Column vectors are on-chip reduction/broadcast operands only. Kernels that load
or store them directly to GM remain on Tile IR until a column transfer recipe is
validated; the ordinary dense transfer recipe does not cover strided columns.

This supports the complete `row_max -> row_expand_sub -> exp -> row_sum ->
row_expand_div` softmax chain. Row recipes in kernels with runtime/empty valid
state, window operands, other dtypes or other reduction operations retain Tile
IR. Empty reduction axes do not inherit the elementwise no-data behavior.
`row_expand_add` uses its two-input contiguous-column form; the optional scratch
and packed row-major carrier forms remain on Tile IR.

Column recipes reduce the first axis into a row-major `[1,C]` destination, then
broadcast that single row over a matrix. For example, `col_sum(source)` followed
by `col_expand_add(source, row)` lowers to `buffer.col_sum(source, row)` and
`buffer.col_expand_add(source, row, destination)`. Physical columns are aligned
to 32 bytes; the carrier preserves the source's physical and valid column counts.
Reduction output is disjoint from its source, while broadcasts may reuse their
matrix exactly but never overwrite the carrier. These forms require dense FP32
allocations and positive static valid extents. The optional-scratch binary-tree
`col_sum`, window operands, dynamic/empty domains, and other dtypes remain Tile.

Dense FP32 `transpose` reuses the scratch created by `FlattenTileNdTo2D`.
Lowering removes the logical axis operands and emits
`buffer.transpose(source, scratch, destination)`. Every descriptor is full-valid
and row-major, with 32-byte-aligned physical rows; destination dimensions swap
the source dimensions, while scratch must match the source shape exactly.
Scratch is write-only, and all three operands must occupy disjoint storage.
Strided windows, partial/dynamic valid extents and other dtypes remain Tile.
Both IR paths use the shared native `pto.ttrans` spelling and operand formatter;
Buffer codegen performs no allocation or scratch sizing.

Cast/compare/select chains also qualify with positive static valid extents and
allocation-backed dense operands. `cast` supports FP16 to FP32 and FP32 to FP16
with `none`/`rint` rounding and saturation off; both directions require disjoint
storage on A2/A3. Other dtype pairs, modes, and explicit cast scratch remain Tile.

`cmp`/`cmps` support FP32 and all six comparison modes. Their UINT8 predicate
has one bit per value, least-significant bit first: physical columns are
`round_up(ceil(C / 8), 32)`, valid columns are `ceil(valid_C / 8)`, and rows
match the values. Mask and value layouts are independently validated.
`sel`/`sels` consume that mask and matching FP32 values. A2/A3 scratch is
full-valid UINT32 `[1,16]` for `sel`, or FP32 `[1,C]` for `sels`. Its write
effect and disjointness constraints are explicit; the destination may exactly
reuse a value input but must be disjoint from mask and scratch. Unsigned
predicate/workspace descriptors do not enable unsigned GM transfers or arithmetic.
Runtime/empty valid state and window operands remain outside this rollout.
Torch replay packs and unpacks the predicate bytes and preserves physical
UINT32 scratch widths when allocations share storage.

Indexed `gather` accepts full-valid dense FP16/FP32/INT32 sources, INT32
indices, and explicit INT32 scratch matching the index shape. The result has
the index shape and source dtype. Indices address flattened physical elements;
nonnegative in-bounds indices are a caller precondition, checked by Torch replay.
Gather scratch is writable and disjoint from the source, indices and result;
its result is also disjoint from every input.

Indexed `scatter` accepts FP32 values and INT32 indices with matching
physical and positive static valid shapes, including partial source rectangles.
Its destination must be full-valid and disjoint from both indexed reads.
Native scatter clears the complete destination before ascending row-major
indexed writes; duplicate indices retain the last value. Default selection
therefore requires a fresh `full(0)` destination consumed only by this scatter
in the same loop region. Nonzero bases, live old aliases and window operands
retain Tile IR. Destination preservation is expressed by the existing
zero-base scatter, written-mask comparison and select chain; it is never
reconstructed by the emitter. Mask/byte-offset gather, mask scatter and
other multi-result operations remain outside this indexed rollout.

Structured If/For/While regions may carry Tiles, scalars and aliases of one GM
parameter. Both branch arms must resolve a GM result to the same parameter;
loop backedges must preserve the initial GM alias. For loops require an INDEX
induction variable and a provably positive constant step. Dynamic/negative steps,
changing GM aliases, region-local returns, unsigned scalar arithmetic and device
helper calls remain outside the default contract. Tile carry copies are planned
before lowering; scalar yields assign simultaneously, including swaps in Torch
numerical debugging. Block and subblock queries use their existing Buffer recipes.

Vec slices with static or runtime offsets, including nested slices, keep their parent's row pitch.
Reshape and reinterpret preserve equal physical bytes and require dense source
row pitch, including single-row sources. Vec assemble requires a non-window target and matching source/target
row pitches. An overlapping source is preserved by an explicit copy of its
full typed parent before planning, followed by reconstruction of the source
window; an exact self-write or provably disjoint static byte spans need no snapshot.
The disjointness proof uses inherited row pitch and includes gaps between rows,
matching the verifier's conservative storage ranges. It compares shared allocation
origins and byte offsets across chained assemble results, without changing the
logical parent used for an overlapping-source snapshot. Arithmetic destinations cannot
reuse the storage family of a window they read. Symbolic cumulative offsets are
bound once at each slice definition and reused when rebuilding a snapshot;
a static child never makes its dynamic parent's storage range precise.
Runtime bounds remain caller preconditions. Vector base addresses must be
32-byte aligned: for FP32, a column offset such as `block * 8` preserves
alignment. Selection proves alignment from scalar SSA arithmetic and inherited
row pitch for every slice and assemble destination, including slices with explicit
valid shapes. Unproven alignment retains Tile IR; earlier slice canonicalization
may materialize ordinary slices before selection.

Static dense Vec reshape supports repeated views of one planned allocation. Static nonnegative MemRef offsets must be
32-byte aligned. Lowering verifies allocation capacity and window bounds; a
selected malformed window fails instead of falling back to Tile IR.

The ordinary cube path uses GM -> Mat -> Left/Right -> Acc -> GM, with
`move`, `extract`, `transpose_view`, `matmul` and `matmul_acc`. FP16/BF16/FP32
operands accumulate in FP32; INT8 operands accumulate in INT32. Literal and
runtime `init_cond` select initializing or accumulating writes. Wider Acc valid
regions use a product-shaped descriptor over the same storage. Matrix region
carries must preserve one storage alias; arbitrary matrix carry copies, MX,
scaled/quantized writeback and other workspace operations remain excluded.

On A2/A3 with PyPTO or DSA_RP placement, a group with one ordinary no-split
cube-to-vector FIFO can select Buffer IR for both device endpoints. The pop borrows
storage from the initialized local reserve. Free returns a FIFO credit to the producer.
The existing GM workspace and pipe initialization supply the transport. The
selector keeps the whole group on Tile for partial payloads (besides the empty
replay lane), split transport, typed epilogues, or PTOAS-managed placement.
Each pop and its release must stay in one straight-line region. A live borrow
across a loop or conditional keeps both endpoints on Tile. This includes guards
that lowering generates for runtime valid extents. Setting the valid shape of a
borrowed view or using a borrowed tile as an assemble destination also keeps the group on Tile.
Torch debugging models fractal layouts and shared addressed matrix storage,
including transpose relabels and product views. Only complete untouched Acc
boxes have defined preservation outside a partially valid product.

A uniform `pl.MemRef(slots=N)` can lower to one `buffer.alloc_multi`. Each use selects
a whole slot with `buffer.slot(group, index)`; an index such as `i % 3` remains inside
its loop. The region retains its placed base under PYPTO and DSA_RP. PTOAS receives
an addressless region. All slots must share their descriptor and static valid extents,
and each physical slot must satisfy the target alignment. The selector keeps kernels
with distinct co-live loop slots, partial slot views or loop-carried handles on Tile.
For addressed rings, allocation sizes in the same memory space must preserve the
native base alignment under any placement order. A dynamically slotted source or
result of `tile.gather_compare` also stays on Tile with addressed planners because
the storage verifier needs concrete bounds for its simultaneous operands.

A5 retains Tile IR until its default rollout has clean runtime acceptance.
Other reductions, runtime-offset relabels, window region carries, strided relabels,
assemble with incompatible pitches or window targets, helper ABIs and
cross-core resources outside the supported cube-to-vector FIFO path (including split transport,
vector-to-cube transfers, and typed epilogues) remain Tile in the normal pipeline. A symbolic allocation
requiring several differently shaped or typed window parents also remains Tile,
as does slicing a relabelled window. Existing production
recipes may support more through explicit low-level pass pipelines; their
availability alone does not widen default acceptance.

```text
Default / True: load -> add -> mul -> store  => Buffer
Default / True: FP32 softmax with explicit scratch => Buffer
Default / True: load -> col_sum -> store     => Tile (whole kernel)
False:          all kernels                 => Tile
```

Use `PassContext([], enable_buffer_ir=False)` for the legacy path. JIT keys
include the bool and a Buffer semantics version; nested dump/profiling contexts,
precompile workers and debug recompilation preserve the effective value.

## Shared native emission

Tile and Buffer resolve operands separately, then share
`pto_ops_detail::FormatInsOutsClause` for explicit SSA/type pairs and ordered
outputs. Conversion/compare attributes go inside `ins`; `FormatPrecisionAttribute`
places precision selectors after `outs`. Neither formatter discovers storage,
constructs views, allocates scratch or changes operand types. Tile callbacks
still resolve those decisions first; Buffer operands arrive already explicit.

`GetPtoNativeOpSpec` supplies common elementwise, axis-compute and transpose
instruction names plus precision attributes to both paths. It is emission metadata, not a support registry:
target, dtype, layout, aliasing and default-selection checks remain separate.
Adding a native spelling does not enable a new Buffer form. Other operator
families retain their specialized emitters.

## Runtime-valid default selection

Runtime valid shapes are enabled for Vec load/store, `set_validshape` with an
assigned result (including windows), and matching-shape elementwise recipes
from the table above. Standalone setters retain Tile IR because conversion needs
an explicit logical result. Valid expressions must match structurally across
arithmetic operands and result; two `-1` descriptor dimensions alone do not prove
matching runtime values.

Each data consumer restores its allocation-backed operands' logical valid
extents. An old SSA value therefore keeps its original valid rectangle after a
setter creates another value over the same bytes. There is no cached metadata
state across branches or loops. A window setter reconstructs an independent
view from the original parent and offsets; it neither mutates the source view
nor adds the offset a second time. Relabelled-window setters retain Tile IR.

Structured If/For/While supports runtime-valid allocation-backed Tile carries
whose valid expressions stay the same at entry, yields and results. Changing
valid extents travel as ordinary scalar SSA: select or carry the extents, then
apply `set_validshape` to canonical storage at the use site. Scalar swaps are
simultaneous, and zero loop iterations preserve the initial scalar state.
The DSL rejects reassignment of a Tile to a different valid-shape type; conversion
does not invent a Buffer-valued phi or export a branch-local view. Window Tile
carries, nested dynamic-valid windows and dynamic-valid relabels/assemble remain
outside default selection.

Native scalar swaps rely on the pinned PTOAS release to preserve parallel-copy
semantics for loop yields ([PTOAS #1622](https://github.com/hw-native-sys/PTOAS/issues/1622)). Acceptance checks execute the generated kernels: correct
Buffer IR and successful native compilation alone do not establish numerical
correctness.

For example, `narrowed = pl.tile.set_validshape(loaded, 16, cols)` can be stored
before reading `loaded` again: the second read restores `loaded`'s original
rectangle. For a window, a later setter may widen valid extents within the same
physical window, provided the newly exposed data was initialized earlier.

Allocations use two dynamic descriptor dimensions when metadata can change;
windows retain their per-axis static/dynamic descriptors. PYPTO only merges a
dynamic allocation with compatible full-capacity typed roots. Independent
allocations may still reuse physical addresses after their lifetimes end.

An extent may be zero: allocation metadata is updated, but load/store/arithmetic
execute only when both valid extents are positive. Dynamic-valid subviews are
materialized at their guarded consumers, so the empty path never constructs an
empty native subview. Constant-empty operations are removed before constructing
Buffer calls. Views never escape the guard, and no Buffer-valued phi is introduced.
This does not initialize data when valid extents grow. Nonzero runtime extents
must still fit the physical window, and reads must refer to initialized data.

`tests/st/runtime/ops/test_buffer_views.py::test_default_dynamic_buffer_windows`
uses the public default JIT path across three planners, changing offsets and
empty/partial/full valid rectangles within one compiled artifact. It checks
untouched sentinels and the Buffer/native artifacts used for execution.
`test_default_dynamic_buffer_state` adds old aliases, window setters, branch
joins, For/While carries and changing scalar valid state, including zero
iterations and simultaneous swaps, across FP16/FP32/INT32 and all three planners.

## Placement and API

Construct and run the default pipeline in the same context:

```python
from pypto import passes
from pypto.ir.pass_manager import OptimizationStrategy, PassManager

with passes.PassContext([], enable_buffer_ir=True):
    manager = PassManager(OptimizationStrategy.Default)
    lowered = manager.run_passes(program)
```

`LowerTileToBuffer` runs after `MaterializeValidShapeSymbols`. Storage repair
and `VerifyTileStorage` precede address placement. PYPTO and DSA_RP provide final
effective byte addresses; PTOAS provides allocation identities without addresses.
The pass rechecks storage closure even when automatic verification is disabled.
Addressed planners additionally check effective-range overlap.

Custom pipelines can call `passes.lower_tile_to_buffer()` once the same storage,
SSA, return normalization, and device/orchestration separation invariants hold.
`NoNestedCalls` is also required: run `FlattenCallExpr` before this boundary.
The pass produces `BufferIR` and invalidates properties describing Tile storage.

On A2/A3, a custom pipeline can lower a straight-line software schedule with
only preload and drain phases. Run the Tile pipeline with
`enable_buffer_ir=False`, `enable_software_pipeline=True` and the PYPTO planner
through memory reuse and address placement. Leave that context and enter a
PYPTO context with `enable_buffer_ir=True` and `enable_software_pipeline=False`.
On the placed program, run
`passes.verify_tile_storage()`, `passes.verify_tile_storage(allocated=True)` and
`passes.lower_tile_to_buffer()` in order. Each software-pipeline allocation must have ordered
`tile.load` and `tile.create` bindings to the same constant slots, with one slot
reserved. Buffer lowering preserves the placed base and emits one
`buffer.alloc_multi` per allocation. Each selected handle is reused by the
preload, its in-place operations and drain.

Explicit lowering rejects marked steady loops and slots that are live together
in a loop. It checks the entire function, including code outside the scheduled
region. Any `if` or `while` prevents lowering, even with a constant condition.
Every `for` must have a constant start, stop and step. The public software-pipeline
option still selects Tile, and `PassContext` still rejects enabling both options together.

## Representation example

The following notation abbreviates descriptors and scalar tuples:

```text
# Planned Tile input: lhs, rhs and total carry MemRef storage windows.
lhs = tile.load(A, (0, 0), (16, 32))
rhs = tile.load(B, (0, 0), (16, 32))
total = tile.add(lhs, rhs)
result = tile.store(total, (0, 0), Out)
return result

# Buffer output: allocs occur at the original allocation definitions.
# Each descriptor is Buffer[[16, 32], FP32, Vec].
a_buf = buffer.alloc((), address_a)
b_buf = buffer.alloc((), address_b)
r_buf = buffer.alloc((), address_r)
buffer.load(A, (0, 0), (16, 32), a_buf)
buffer.load(B, (0, 0), (16, 32), b_buf)
buffer.add(a_buf, b_buf, r_buf)
buffer.store(r_buf, (0, 0), (16, 32), Out)
return Out
```

The planner may already reuse an allocation; the example shows three distinct
windows for clarity. PTOAS omits the second `buffer.alloc` operand. Addressed
planners pass the final effective address exactly once. Buffer operations that
write a destination return `VoidType`; allocation returns the handle.

## Conversion contract

An indexed traversal collects storage from Tile variables, whose MemRefs have
been planned. Producer calls retain logical deduced types and do not establish
additional allocation identities. A second traversal replaces each Tile use
with its Buffer handle and rewrites supported calls. The maps remain private to
the pass; the output IR contains no conversion side table.

Existing storage definitions determine allocation placement. For addressless
PTOAS accumulators referenced entirely within one region, conversion places the
descriptor declarations at the first reference, preserving the producer's local
lifetime instead of extending it across loop backedges. Storage shared across
regions or carried by a loop retains its original dominating declaration.
Conversion adds
no scratch allocation, address assignment, or implicit transfer. An exact
self-copy is removed. Tensor return aliases are normalized to existing GM
parameters while parameter directions and the orchestration ABI are preserved.

Converted `InCore`, `AIC`, and `AIV` functions receive
`FunctionIRStage.Buffer`; orchestration functions remain unchanged. The pass
verifies its output and is idempotent. Failed conversion leaves the input
program unchanged. No functional Tile pass should run after this boundary.

Synthetic allocations inherit the source location of their indexed Tile handle when the original allocation has no location. This keeps native allocation diagnostics tied to the user source.

## Planned storage views

The `tile.alloc` byte capacity remains authoritative. When a root serves
multiple static descriptors or smaller windows, lowering declares one full-valid
`UINT8[capacity / 32, 32]` Buffer and creates explicit `buffer.subview` and
`buffer.reshape` aliases. Equal descriptor/window pairs share one SSA handle,
including separate Tile variables that name the same view. A single descriptor
covering the full allocation keeps the direct typed-allocation form.
Full-capacity members that need a window parent use that parent's typed
allocation; other interpretations reshape it. Static valid rectangles use
independent zero-offset subviews, so addressless PTOAS storage can preserve a
partially valid assemble target without a second allocation.

```text
# Planned allocation: capacity 4096, effective base address 8192.
# A dense FP32[16,32] member starts at effective address 8256.
root = buffer.alloc((), 8192) : Buffer[[128,32], UINT8, Vec]
window = buffer.subview(root, (2,0)) : Buffer[[64,32], UINT8, Vec]
value = buffer.reshape(window) : Buffer[[16,32], FP32, Vec]
```

Each alias definition occurs beside the original allocation. It reads descriptor
metadata without reading or copying data. The emitter serializes those exact
native forms and does not recover allocation sizes, choose view instructions,
or add storage. Logical `tile.reshape` disappears after its type and preserved
storage window have been checked; the indexed typed alias supplies its result.

For addressed planners, a member whose MemRef size equals the allocation capacity
must establish the final base address. Interior members alone are rejected:
their minimum address cannot prove where the allocation begins. A later
allocation-fact representation can remove this restriction. PTOAS uses symbolic
origin zero. Every view must fit within the original capacity, with static
32-byte-aligned byte offsets, byte counts and physical rows. Boxed views and
mutable view metadata remain unsupported at the allocation; strided windows
are defined where they are used (below).

## Windows: slice and assemble

`tile.slice` is a window of its source at possibly runtime offsets, keeping the
source's row pitch. Its offsets exist only where the slice is written, so the
window is defined there, not at the allocation, and a relabel of a window is a
`buffer.reshape` of it at the same place. `tile.assemble` writes in place: the
source is copied into a window of the result's storage, after copying the
target into the result when the planner gave them different storage.
When assemble enlarges the valid region, the preservation copy writes through
a view matching the target's original valid rectangle.

```text
# window = tile.slice(whole, [16, 32], [row, 32]); placed = tile.assemble(canvas, doubled, [16, 0])
window = buffer.subview(whole_buffer, (row, 32), (16, 32)) : Buffer[[16,32], FP32, Vec]
buffer.add(window, window, doubled_buffer)
placed_window = buffer.subview(canvas_buffer, (16, 0), (16, 32)) : Buffer[[16,32], FP32, Vec]
buffer.copy(doubled_buffer, placed_window)
```

Every lowered window carries its valid tuple, so PTOAS types each native
dimension from it. Constant valid extents must be positive and fit the window.
Each literal extent requires the same static result dimension, while a dynamic
result dimension requires a nonconstant extent.
Zero-valid slice and assemble windows are rejected. PTOAS cannot legalize a
subview of a byte-root relabel. Full-capacity window parents therefore retain
typed roots; for other shared addressed storage, a window parent gets an alias
allocation at its planned address. A source that already is the assembled window was
written in place and needs no copy. Assembles across memory spaces (the
fix-pipe Acc to Mat forms) and rank-reducing slices are rejected until their
recipes exist.

`BufferIR` proves each window disjoint from the destinations written while it
is read. A runtime-offset window can only be placed within its whole source
window. When an addressed planner overlaps part of that range with such a
destination, lowering fails closed instead of guessing that the runtime offset
avoids it. The shared allocation constraints prevent this reuse for window
arithmetic in both PYPTO and DSA_RP, including explicit low-level pipelines
with runtime offsets.

## Runtime valid extents

A valid extent that is not a constant (or is the lane-1 `[0, 0]` sentinel)
makes both descriptor dimensions dynamic, because the native metadata update
writes both. The allocation starts with its physical extents, and every
operation that defines such a tile first states the extents it produces with
`buffer.set_validshape`; `tile.set_validshape` updates the shared handle
directly. Tiles that name the same storage window and differ only in valid
extents share one dynamic handle. Windows instead keep per-dimension static or
dynamic valid extents in their subview, because a view never takes a metadata
update. A dynamic tile must own its allocation; it cannot share a byte-view
root.

When arithmetic combines window and allocation handles with different valid
descriptors, zero-offset subviews give the operands and destination matching
per-dimension descriptors. Assemble uses the same bridge for its copy source.
These views preserve storage and use the current explicit valid extents; they
add no data copies or metadata updates to a window.

```text
# loaded = tile.load(x, [0, 0], [16, 64], [16, cols]); doubled = tile.add(loaded, loaded)
buffer.set_validshape(loaded_buffer, (16, cols))
buffer.load(x, (0, 0), (16, cols), loaded_buffer)
buffer.set_validshape(doubled_buffer, (16, cols))
buffer.add(loaded_buffer, loaded_buffer, doubled_buffer)
```

## Matrix storage and cube recipes

Mat, Left, Right and Acc tiles keep their resolved fractal layout in the
`BufferType` (`blayout`, `slayout`, `fractal`, `compact`). Their physical
extents are already whole fractal boxes, and a fractal window has no row-major
byte view, so these spaces never use the `UINT8[N,32]` root. Addressed planners
have already fixed every window, so each distinct window becomes its own
`buffer.alloc` at its final effective address; two descriptors at one address
alias exactly as the planner placed them. PTOAS allocations are addressless and
therefore carry one window each; a same-size relabel of that window becomes a
`buffer.reshape` alias.

```text
# x = a @ b; y = x + a @ b; store y  (FP16 operands, FP32 accumulator)
a_mat = buffer.alloc((), 0)      : Buffer[[64,64], FP16, Mat, NZ]
b_mat = buffer.alloc((), 8192)   : Buffer[[64,64], FP16, Mat, NZ]
a_l0  = buffer.alloc((), 0)      : Buffer[[64,64], FP16, Left]
b_l0  = buffer.alloc((), 0)      : Buffer[[64,64], FP16, Right, ZN]
acc   = buffer.alloc((), 0)      : Buffer[[64,64], FP32, Acc, fractal=1024]
buffer.load(A, (0,0), (64,64), a_mat)
buffer.load(B, (0,0), (64,64), b_mat)
buffer.copy(a_mat, a_l0)
buffer.copy(b_mat, b_l0)
buffer.matmul(a_l0, b_l0, acc)
buffer.matmul_acc(a_l0, b_l0, acc)
buffer.store(acc, (0,0), (64,64), Out)
```

`tile.move` from Mat becomes `buffer.copy`, `tile.extract` becomes
`buffer.extract`, and `tile.matmul` becomes `buffer.matmul`. `tile.matmul_acc`
must already accumulate in place (its accumulator and result share storage) and
becomes `buffer.matmul_acc`. Its optional `init_cond` selects the write form: a
literal chooses one call, and a runtime predicate becomes an explicit `if`
whose arms are `buffer.matmul` and `buffer.matmul_acc`. An accumulator whose
valid rectangle is wider than the product is written through a product-shaped
view of the same storage (another addressed allocation, or a PTOAS
`buffer.reshape`), because PTOAS requires a native matmul destination to match
the product. This is the same native write as the legacy emitter; whole
fractal boxes outside the product keep their data, the rest of a partially
covered box does not. `tile.transpose_view`
needs no call: storage indexing has already declared the relabelled window.
Acc stores drain through the fix-pipe with its unscaled conversions only;
`pre_quant`/`pre_relu`, atomic and phased stores, and cache-policy loads still
fail explicitly until their transfer recipes exist.

Pipeline-stage membership attributes only constrain storage planning, which the
MemRefs already record. The pass drops that attribute (address planning strips
it earlier; PTOAS keeps it until here). Any other call attribute still needs an
explicit conversion contract.

## Branches

Storage legalization has already selected one destination window for each Tile
branch result and placed all required transfers in the arms. Final conversion
removes those Tile results and yield operands. It preserves scalar results in
their original relative order, so native `scf.if` carries only real scalar SSA.

```text
# Input: (chosen_tile, selected_offset) = if flag:
#          then yield (product, 16); else yield (input_tile, 0)
# Storage legalization gives chosen_tile a canonical destination.
selected_offset = if flag:
    buffer.mul(a_buf, b_buf, destination)
    yield 16
else:
    buffer.copy(a_buf, destination)
    yield 0
buffer.store(destination, (selected_offset, 0), (16, 32), Out)
```

A branch result that aliases GM is removed when both arms resolve to the same
existing parameter. The result's later uses then name that parameter directly.
Different GM aliases require a separate dynamic-GM recipe and are diagnosed.
Distributed-tensor branch results are explicitly rejected at this boundary, even
when both arms alias the same parameter; they need a separate conversion recipe.
Nested branches use scoped yield contexts; conversion adds no allocation or
copy to repair a region. Branch and yield source comments are preserved.

## Loops

For and While conversion removes Tile initializers, iter_args, results and
backedge yields after verifying that they name the same legalized storage.
Entry copies already run before the loop, so zero iterations preserve the
initial value. Swap and fanout snapshots are ordinary Buffer writes in the
body; final conversion creates no scratch or copy.

Only scalar iter_args remain in native control flow, in their original relative
order. While conditions use the rewritten scalar bindings. GM carries disappear
when their initial value and backedge resolve to the same parameter; a changing
GM selection requires a separate recipe and is diagnosed. Nested loops and
branches use distinct yield contexts, and each initializer is traversed only
at its binding to avoid repeated walks through enclosing carry chains.
Distributed Tensor loop carries are rejected explicitly at this boundary, as
with branch results, until their region-result and device ABI recipe is supported.
Binary round trips restore While carry definitions before decoding their
condition, preserving shared references from both the condition and body.

```text
# Tile carries (left, row, right, column) become two scalar carries.
(row_result, column_result) = for i in range(count), (row=0, column=0):
    buffer.copy(right_buf, scratch_right)
    buffer.copy(left_buf, scratch_left)
    buffer.copy(scratch_right, left_buf)
    buffer.copy(scratch_left, right_buf)
    yield (row + 1, column + 2)
buffer.store(left_buf, (row_result, column_result), (16, 32), Out)
```

The scalar SPMD queries `tile.get_block_idx`, `tile.get_block_num`, and
`tile.get_subblock_idx` become corresponding internal `buffer.*` queries with
an INDEX value result and no memory effects. Native emission reads the existing
runtime-supplied kernel ABI parameters. These queries remain direct SSA
assignments; `FlattenCallExpr` handles nested source expressions beforehand.

## Initial supported recipes

The current recipes support straight-line kernels, branches and loops with
rank-2 dense Vec FP16/BF16/FP32/INT32 tiles with explicit storage views, use-site windows, static or runtime valid extents, ordinary packed ND GM tensors,
and default load/store policies, plus the cube path above: Mat loads, Mat to
Left/Right copies and extracts, matmul/matmul_acc and Acc stores. It converts allocation, create, load, store,
move, already legalized aliases, and the [typed elementwise recipes](../ir/05-operators.md#typed-buffer-elementwise-recipes).
GM load/store preserve matching element types without casts. `add`/`mul` support
FP16/FP32/INT32; BF16 transfer support does not imply arithmetic support.
Scalar recipe inputs are converted explicitly to the destination dtype before
Buffer calls are constructed; fill shape/dtype select the destination descriptor.

Helper calls, alternate layouts, and
other operation recipes are added in subsequent migration slices. Explicit
low-level conversion diagnoses unsupported forms. The normal pipeline applies the narrower whole-kernel selection described above.

Binary serialization preserves the explicit representation and function stage.
The current Python diagnostic printer is not a Buffer DSL parser round trip.

## Tests

`tests/ut/ir/transforms/test_lower_tile_to_buffer.py` exercises the public
frontend through the full pipeline for all three planners, checks explicit
allocations and destination writes, verifies immutable/idempotent conversion
and binary persistence, and compiles the resulting PTO with native PTOAS.

`tests/ut/ir/transforms/test_lower_buffer_views.py` checks authoritative capacity,
nonzero window offsets, repeated view identity, fail-closed placement diagnostics,
binary persistence and native compilation on both targets with all three planners.
It also lowers static and runtime slices, an assemble, and runtime valid extents
from `tile.load` and `tile.set_validshape`, including the fail-closed partial
overlap of a runtime window under the addressed planners.

`tests/ut/ir/transforms/test_lower_buffer_matrix.py` lowers explicit and
auto-tiled cube kernels for FP16, BF16, FP32 and INT8 operands, the three
`init_cond` forms and a transposed operand for all planners, then compiles the
PTO natively on both targets.

For numerical system tests, declare pure workload cases with
`st.case(kernel, inputs=..., golden=...)` on the public `@pl.jit` entry (using
named `inputs={"a": ...}` dicts of zero-allocation `st.randn` / `st.zeros`
descriptors or `inputs=lambda: {"a": ...}`) and
configure compile options with
`@pytest.mark.compile(enable_buffer_ir=True, memory_planner=...)` on the test
function, class, or `pytest.param(..., marks=...)` entry (`enable_buffer_ir`
defaults to `True`). The harness applies the marker inside both inline and
precompile-worker compilations; an outer test-thread `PassContext` alone does not
configure worker threads. Enabled cases have distinct cache keys. The harness checks
that selected device functions reach Buffer stage and saves the transformed program
as `buffer_ir.msgpack` beside the native artifacts.

`tests/st/runtime/ops/test_buffer_ir.py` provides load/add/mul/store numerical
cases with orchestration for all three planners, and exact cube cases:
matmul followed by matmul_acc for FP16/BF16/INT8, a K loop with a runtime
`init_cond`, an auto-tiled BF16 matmul and a `b_trans` matmul. Window and
valid-extent cases cover a column slice assembled into a new tile, a runtime row
slice, and runtime valid columns from `tile.load` and `tile.set_validshape`,
each over four runtime values per artifact. Run only this targeted file:

```bash
source .claude/skills/testing/load-env.sh
python -m pytest tests/st/runtime/ops/test_buffer_ir.py --platform=a2a3 --device=0 \
    --precompile-workers "$PYPTO_TEST_JOBS" --save-kernels -v
```

The precompile mode also checks the saved Buffer program and PTO source from the
executed artifact. `--codegen-only` is useful for compilation checks but does not
provide numerical evidence. Harness tests cover inline and pool-thread option
propagation without requiring a device.

`tests/st/runtime/control_flow/test_buffer_ir.py` adds branch, For, While,
nested-loop and fanout numerical cases for each planner. Each compiled device
kernel receives counts and flags read from an orchestration config tensor, so
one artifact exercises multiple runtime paths. For and While cover counts
0, 1, 2 and 3, both branch arms, odd/even swaps, interleaved scalar offsets and
same-GM carries. Separate output bands retain unwritten sentinel values and
the original input after the loop. An asymmetric final expression detects
swaps that a commutative sum would hide. Nested cases include zero outer or
inner iterations; fanout checks two destinations reading one source.

On hosts with the task-submit device queue, run this bounded matrix with:

```bash
source .claude/skills/testing/load-env.sh
python -m pytest tests/st/runtime/control_flow/test_buffer_ir.py --platform=a2a3 \
    --precompile-workers "$PYPTO_TEST_JOBS" --execute-via-task-submit \
    --execute-batch-size=4 --task-max-time=120 --save-kernels -v
```

The queue chooses an available device. On other hosts, omit the queue options
and select an available device with `--device`. The saved-artifact checks also
require scalar-only native loop results and the expected explicit operations;
native compilation alone does not establish numerical correctness.

## Compare gather and ordered results

A2/A3 default selection supports `tile.gather_compare` with full-valid dense
FP16/FP32 sources (EQ or GT) or INT32 sources (EQ). Physical rows contain a
whole number of 256-byte comparison repeats. Indices and counts are INT32;
the index destination has room for every source column. Runtime/empty valid
state, window operands, other comparison modes and A5 retain Tile IR.

Each tuple result must have one direct projection in the producer's sequence.
Both output lifetimes begin at the call, including unread results. Lowering
removes the tuple and emits both ordered destination handles explicitly; it
never recovers outputs or allocates scratch in the Buffer emitter.

The A2/A3 native workspace contains a mask, an INT32 index table and converted
thresholds. For source `[R,C]` with element width `E`, mask row width is
`M = ceil(C / 256) * 32` bytes and the required capacity is
`round_up(R * (M + 4*C + E), M)`. Tensor lowering allocates this full capacity
before planning. Explicit Tile scratch must be full-valid dense UINT8
`[1,bytes]` with at least that capacity and a width divisible by `M`.
Undersized scratch is diagnosed instead of letting native code write beyond it.

Buffer IR keeps the entire workspace as a write-effect operand and gives native
TGATHER a `[R,M]` mask view of its byte-zero prefix. The mask and backing must
share their origin. Source, backing and both destinations must be disjoint.
Only the matched index prefix and the logical count entries are defined; the
remaining index entries and count padding are unspecified.

For the PTOAS planner, `InitMemRef` gives aliased or otherwise shared gather
scratch a private allocation before storage planning. Workspace operands carry
no caller-readable result, so no copy is needed. Private `tile.create` scratch
used only by gather calls retains its allocation. This applies to both Tile
fallback and Buffer selection and preserves other native window parents.
