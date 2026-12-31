# Python IR Syntax Specification

## Overview

Python-style syntax for PyPTO IR:

- **Complete**: All information needed to reconstruct IR
- **Parseable**: Can be parsed back into IR (see [IR Parser](../ir/07-parser.md))
- **Pythonic**: Follows Python style, passes most linters
- **SSA-style**: Uses SSA with `pl.yield_()` and `pl.range()`

## Module Structure

```python
# pypto.program: program_name
import pypto.language as pl
```

For unnamed programs: `# pypto.program`

**Note:** Module prefix is configurable (default `pl`, legacy `ir`, custom allowed),
except `pld`, which is reserved for `pypto.language.distributed`.

The specification is split across four pages:

| Page | Covers |
| ---- | ------ |
| This page | Module structure, type system, expressions |
| [Statements and Control Flow](01-statements.md) | Assignment, if/for/while, scopes, yield, directives, SSA phi nodes |
| [Manual Dependency Primitives](02-manual_dependencies.md) | `pl.manual_scope`, `deps=`, dispatch predicates, array-carry fences |
| [Functions and Program Structure](03-functions.md) | Function types, parameter directions, cross-module reuse, printing |

## Type System

### Converting Python Declarations and Values

`pypto.language.typing.type_utils` is the shared conversion interface for
executed DSL consumers. It preserves the existing IR types and facade wrappers:

| Entry point | Contract |
| ----------- | -------- |
| `annotation_to_type(annotation)` | Convert a concrete facade annotation to its IR type, including layout and view metadata. |
| `to_expr(value)` / `from_expr(value)` | Unwrap a facade; preserve an IR expression or a bare Python scalar unchanged. |
| `wrap_expr(expr, type)` | Wrap an expression without evaluating or emitting its producer; registered subclasses precede base types. |
| `from_int(value, dtype)` | Build an explicitly typed constant wrapped in `Scalar`. |
| `to_int(value)` / `as_int(value)` | Read a static integer; reject or return `None` for a dynamic value or Boolean. |

```python
import pypto.language as pl
from pypto.language.typing.type_utils import annotation_to_type, from_int, to_expr

scalar = from_int(3, pl.INT32)
expr = to_expr(scalar + scalar)
tensor_type = annotation_to_type(pl.Tensor[[16, 32], pl.FP32])
```

`annotation_to_return_types` preserves `pl.Tuple[T1, T2]` as one `TupleType`
return, while builtin `tuple[T1, T2]` describes two return slots. Runtime
`pl.Tuple(a, b)` constructs a staged tuple from facade values or IR expressions.
Indexing and unpacking yield typed projections. For a detached producer, the
projections share a bind hook that names the producer once; projections of a
bound IR variable need no new temporary. Structural `wrap_expr` remains inert.
`DynVar` conversion preserves object identity and the parser's program-local cache.
Async handles (`PrefetchAsyncContext`, `AsyncEvent`, and `AsyncSession`) also
round-trip through annotation conversion and expression wrapping without replacing
their producer expressions.

At Python runtime, `Out[T]` and `InOut[T]` retain direction metadata on a copied
annotation instance or a subclass of a bare facade class. `param_directions`
reads that metadata from resolved function annotations without requiring source
text. It evaluates postponed facade annotations on Python 3.10 and later.
`unwrap_direction` recovers the original annotation for the AST JIT's shared
annotation resolver, preserving existing tensor recognition and specialization.
These conversion helpers do not themselves implement a tracing frontend.

The internal `Marker` callable constructs detached callee calls from declared
parameter and return types. It shares `resolve_annotations` with
`param_directions`, including postponed facade annotations and caller namespaces.
Host scalar arguments use the shared literal conversion; multi-result calls
use staged tuple projections that bind their producer once. Constructing a
marker or calling it does not install a tracing frame.

Operation wrappers share facade conversion and build detached IR results for
both frontends. Multi-result operations use the same staged tuple contract;
the AST invoker unwraps their producer before binding result projections.
Call-site `attrs` are retained on the emitted call. While a tracing frame is
active, operation `TypeError` and `ValueError` failures become DSL diagnostics;
internal failures retain their original classification. Frame-dependent
operations, such as split-region transfers, read the enclosing frame's state.

For annotationless callees, the shared return-type helpers recover consistent
return paths and only derive a signature when its types can be expressed using
the parameter symbols. Call typing can recover the first value-bearing return
without changing the callee's declaration. `static_assert` and `static_print`
remain parser diagnostics and are no-ops when called as ordinary Python.

Executed tensor and tile subscripts build scalar reads at full scalar rank,
or slice views otherwise. Tile views intersect valid extents and retain the
two-dimensional minimum. Slice steps and dynamic tile lower bounds are rejected.
Tensor `.shape` folds static extents and constructs `tensor.dim` for dynamic ones;
`bind_dynamic` accepts already-dynamic dimensions and rejects static overrides.
Tensor ordering comparisons use the existing comparison operations.

Tensor and tile slice assignment requires an active tracing frame and rebinds
the target local through that frame. It rejects scalar-index writes and source
shapes that disagree with the window. Array element assignment uses the same
frame contract, while direct host use continues updating the wrapper expression.
These value-side hooks are prerequisites for a later tracing driver; they do
not enable a complete traced frontend. Static `pl.Tuple[T1, T2]` annotations
retain the heterogeneous builtin tuple view used by the AST frontend.

### Scalar Types

```python
x: pl.INT64
y: pl.FP32
z: pl.BOOL
```

Available types:

| Category | Types |
| -------- | ----- |
| **Integers** | `INT4`, `INT8`, `INT16`, `INT32`, `INT64` |
| **Unsigned** | `UINT4`, `UINT8`, `UINT16`, `UINT32`, `UINT64` |
| **Float** | `FP4`, `FP8`, `FP16`, `FP32` |
| **Brain Float** | `BF16` |
| **Hisilicon** | `HF4`, `HF8` |
| **Boolean** | `BOOL` |

### Tensor and Tile Types

```python
# Tensor (subscript notation)
a: pl.Tensor[[4, 8], pl.FP32]      # Fixed shape
b: pl.Tensor[[n, m], pl.INT64]     # Symbolic shape

# Tile (block in unified buffer)
t: pl.Tile[[16, 16], pl.FP16]
```

### Tensor Layout and View

The third subscript element is a layout or a `pl.TensorView`, each written inline or
held in a variable — bind it once to share one view across several parameters. A
layout is shorthand for a stride-less view, so every form yields a `TensorView`.
Same slot and spellings for `pl.DistributedTensor`.

```python
STRIDED = pl.TensorView(stride=[128, 1], layout=pl.TensorLayout.ND)

x: pl.Tensor[[32, 64], pl.FP32, pl.NZ]      # layout, inline
y: pl.Tensor[[32, 64], pl.FP32, STRIDED]    # view, by variable
```

Under `@pl.jit` only the **layout** spelling is supported. Specialization
regenerates each annotation from the shape/dtype/layout it recorded, and a
`pl.TensorView` has no slot in that record — passing one raises a `TypeError`
naming the parameter rather than dropping the stride. Declare such a kernel
with `@pl.function`, which resolves the annotation directly.

### Memory References (MemRef)

```python
# Create MemRef
addr_expr = pl.ConstInt(0x1000, pl.INT64, span)
memref = pl.MemRef(addr_expr, 1024, 0)

# Memory spaces: DDR, Vec, Mat, Left, Right, Acc
# Note: pl.Mem is a short alias for pl.MemorySpace

# Tensor with memref
tensor: pl.Tensor[[64, 128], pl.FP32, pl.MemRef(addr_expr, 8192, 0)]

# Tiles keep memory space on the tile annotation, not inside MemRef
tile: pl.Tile[[16, 16], pl.FP16, pl.MemRef(addr_expr, 512, 0), pl.Mem.Left]
```

### Declared Allocations (one-argument MemRef)

A one-argument `pl.MemRef("name")` declares an allocation of your own, taking it out of
the compiler's opportunistic reuse. Tiles referencing it share it; nothing else is ever
packed in. Use it when the packer coalesces tiles you want to stay independent —
sharing storage adds a WAR dependency that serializes them.

It is the same IR node as the three-argument form; the arity says whether you are
describing an existing allocation or declaring one. Declaring gives only a name: the
size comes from the largest tile bound to it and the address from the allocator.

Declare it once, then reference it by variable. An unnamed declaration takes the name
of the variable it is bound to, so the name is written once:

```python
ping = pl.MemRef()
pong = pl.MemRef()

# Two tiles explicitly share one allocation; a third is kept private.
t0: pl.Tile[[64, 64], pl.FP32, ping, pl.Mem.Vec] = pl.load(a, [0, 0], [64, 64])
t1: pl.Tile[[64, 64], pl.FP32, pong, pl.Mem.Vec] = pl.exp(t0)
t2: pl.Tile[[64, 64], pl.FP32, ping, pl.Mem.Vec] = pl.exp(t1)
```

Prefer that form: a misspelled reference is a Python `NameError`, whereas a misspelled
string in the inline `pl.MemRef("pign")` form silently declares a second allocation. The
inline form stays valid — it is what the IR printer emits, so a dumped program reparses
without a surrounding Python scope, and `pl.MemRef("other")` also names a declaration
explicitly when the variable name is not the one you want in the IR.

Since the variable supplies the name, variable and allocation must correspond one to one.
Reaching one declaration through two names (`alias = ping`) and two declarations claiming
one name are both **rejected** — either would silently merge or split an allocation.

Whether a MemRef is a declaration is recorded explicitly on the IR node
(`MemRef.is_pinned_`), not inferred from its size or from which pass is running.
`InitMemRef` consumes the declaration: from there on the allocation carries
`pinned=True` and the MemRef is an ordinary one, so re-parsing a post-allocation dump
cannot turn compiler allocations into declared ones.

#### Slots

Pass `slots=N` for N equally-sized slots of one allocation, then pick one by subscript.
The slots are contiguous and uniformly sized, so rotating through them is a ping-pong the
packer cannot collapse:

```python
l0c = pl.MemRef(slots=2)

ping: pl.Tile[[M, N], pl.FP32, l0c[0], pl.Mem.Acc] = pl.tile.matmul(q, b0)
pong: pl.Tile[[M, N], pl.FP32, l0c[1], pl.Mem.Acc] = pl.tile.matmul(q, b1)
```

**The index may be a runtime value**, so a rotation needs no unrolling:

```python
for i, (acc,) in pl.range(N, init_values=(out,)):
    a: pl.Tile[[M, N], pl.FP32, l0c[i % 2], pl.Mem.Acc] = pl.tile.matmul(q_l0, b_l0)
```

A declared `pl.MemRef` can also carry an explicit memory space (positionally or via
`memory=`) and a per-slot capacity in bytes before alignment (`slot_bytes=`).

```python
act_l1 = pl.MemRef(pl.Mem.Mat, slots=4)
scratch = pl.MemRef(pl.Mem.Vec)
ring = pl.MemRef("ring", pl.Mem.Vec, slots=2, slot_bytes=4096)
```

When a declaration carries a memory space, `pl.Tile[[shape], dtype, mr[slot]]` may omit
the trailing `pl.Mem.X` (if written, it must match), and `mr[slot].tile(...)` /
`mr.tile(...)` creates a zero-copy `tile.create` descriptor bound to that slot:

```python
# Zero-copy view descriptor (for remote reads, assemble dst, or tpush_to_aiv dst)
view = act_l1[slot].tile([64, 256], pl.FP32, valid_shape=[rows, 256])

# Write-op target binding (memory space inherited from act_l1)
w: pl.Tile[[32, 256], pl.FP32, act_l1[slot]] = pl.load(w_gm, [0, 0], [32, 256])
```

Use either `view=` or `valid_shape=`. A constant `offset=` is measured in bytes from
the start of the selected slot. The complete physical view must fit in the slot.

In an `@pl.program`, a `FunctionType.Group` method can declare a handle and pass it
— or a compile-time constant slot selection such as `ring[0]` — to `AIC`, `AIV`, and
`Inline` methods through parameters annotated with `pl.MemRef`. A declaration in the
Group defaults to `pl.MemRefScope.Group`. The parser resolves handles in the caller's
scope at the call site, then removes them from the device signature and arguments.
A declaration inside a branch or loop stays local to that path. To select a slot
using a runtime index or a `pl.unroll` loop variable, pass the full handle and
index it inside the callee.

Inline helpers can accept the same handle or capture it from the enclosing scope.
An unnamed declaration inside a helper creates a fresh allocation at each call site.
Writing the same local variable name in two methods does not link their allocations.
Explicit names such as `pl.MemRef("mailbox")` identify one allocation within the
same Group and storage space. Separate Groups and private Mat and Vec allocations
can reuse the same spelling. If a declaration omits its storage space, its first
tile use fixes that space for the handle, including uses in inline helpers.

#### Cross-Core Shared Allocations (A5)

On Ascend A5 (`BackendType.Ascend950`) under `MemoryPlanner.PYPTO` or
`MemoryPlanner.DSA_RP`, pass the handle from the Group or use the same declaration
inside a `with pl.at(level=pl.Level.CORE_GROUP):` block.

- **`pl.Mem.Mat` (L1)** is owned by `AIC` and may be accessed remotely by `AIV`.
- **`pl.Mem.Vec` (UB)** is owned by `AIV` and may be accessed remotely by `AIC`.
- The physical owner allocates once and backfills the peer's base address and unified
  `slot_size` without emitting `pto.reserve_buffer` or `pto.import_reserved_buffer`.
- Synchronization remains explicit via `pl.system.set_intra_block` / `wait_intra_block`.
- Cross-core on-chip `pl.MemRef` is rejected on A2/A3 (`BackendType.Ascend910`) and
  under `MemoryPlanner.PTOAS`; Cube-private spaces (`Left`, `Right`, `Acc`, `Bias`,
  `LeftScale`, `RightScale`, `Scaling`) cannot be shared or allocated by `AIV`.

`InitMemRef` computes one aligned stride for the allocation. The required capacity is
the largest `offset + physical_view_bytes` across all uses. The byte offset of a view
is `index * slot_size + offset`. A constant index folds at compile time. A dynamic
index remains an expression evaluated at run time.

Co-liveness is checked **by physical byte range along each control-flow path**, not
just per allocation: two tiles on disjoint slots or disjoint `offset=` / `tile.slice`
byte sub-ranges may be live together, and writes in opposite `if`/`else` arms do not
conflict with each other; only an overlapping write between a tile's production (or
pure-write refresh such as `mark_remote_written`) and a subsequent read is rejected.
When the slot index is a runtime expression there is no static byte window to check, so
the overlap check is skipped — the rotation is yours to get right — while isolation from
every other allocation still holds.

##### Under the ptoas memory planner

`slots=N` is the one declaration form `memory_planner=PTOAS` accepts. ptoas has a matching
concept — a `pto.alloc_multi_tile` region of N slots it must keep in disjoint physical
segments — so codegen hands it the declaration whole: one region, and each use selects its
slot with `pto.multi_tile_get`. The slot **index** is what ptoas receives (not the byte
offset it resolves to), which is what lets it prove which accesses can share a slot and
give the rotation per-slot event ids, overlapping iteration *i*'s load with iteration
*i-1*'s compute.

A single-slot `pl.MemRef()` has no such counterpart and stays rejected under that planner:
ptoas would be free to pack the buffer you separated. So does a multi-slot declaration
whose slots ptoas cannot describe — differently shaped tiles across slots, a space other
than Vec / Mat / Acc, a runtime valid shape, or a slot carried out of an `if` or loop as a
phi. Those are errors naming the shape, not silent fallbacks, because a fallback would
undo the separation you declared.

With the default PyPTO planner, the default codegen still bakes addresses into
`alloc_tile`. Opting into `enable_software_pipeline=True` allows eligible uniform
slot allocations to become `alloc_multi_tile addr = <base>` regions at level3;
PyPTO retains address assignment and reserves all slots. The same option lowers
eligible Vec `pl.pipeline` loops to preload/main/drain with a prefetch distance
of `stage - 1`; see [LowerPipelineToSlots](../passes/32-lower_pipeline_to_slots.md).

A declared name lives in its own namespace — it never resolves to a Python variable that
happens to share it. The memory space **is** required (a `TileType` always pairs a
MemRef with a space), and all tiles bound to one allocation must agree on it. Tiles left
unannotated keep the default automatic reuse.

Declarations do not clone per pipeline stage, so one inside a `pl.pipeline(stage=2)`
body is **rejected** whenever that loop is lowered by replication: the cloned stages would
make the tile co-live with itself on one allocation. Declaring slots and asking the
compiler to multi-buffer are alternatives, not layers. To manage a level yourself, drive it
with `pl.range` and declare one allocation per slot; leave the levels you want the compiler
to manage unannotated.

Under `memory_planner=PTOAS` the compiler reaches for the *same* mechanism rather than a
different one: [`LowerPipelineToSlots`](../passes/32-lower_pipeline_to_slots.md) synthesizes
exactly the declaration above — `slots=F`, indexed `iv % F` — for every eligible top-level
`tile.load` of a `pl.pipeline` body, so one body rotates through the slots instead of being
replicated. A tile you bound yourself is left alone, and any loop that pass declines still
goes down the replication path (where the rejection above applies).

```python
l0b_ping, l0b_pong = pl.MemRef(), pl.MemRef()

# Outer level compiler-managed, inner level author-managed ping-pong.
for stack, (out_outer,) in pl.pipeline(STACKS, stage=2, init_values=(out,)):
    b_l1: pl.Tile[[K, N], pl.BF16, pl.Mem.Mat] = pl.load(b, [stack * K, 0], [K, N])
    for col, (out_inner,) in pl.range(0, N, 2 * STEP, init_values=[out_outer]):
        ping: pl.Tile[[K, STEP], pl.BF16, l0b_ping, pl.Mem.Right] = ...
        pong: pl.Tile[[K, STEP], pl.BF16, l0b_pong, pl.Mem.Right] = ...
```

See [InitMemRef](../passes/44-init_memref.md#declared-allocations) and
[MemoryReuse](../passes/46-memory_reuse.md#declared-allocations).

### Tile Views (TileView)

```python
# Create TileView
valid_shape = [pl.ConstInt(16, pl.INT64, span)] * 2
stride = [pl.ConstInt(1, pl.INT64, span), pl.ConstInt(16, pl.INT64, span)]
start_offset = pl.ConstInt(0, pl.INT64, span)
tile_view = pl.TileView(valid_shape=valid_shape, stride=stride, start_offset=start_offset)

# Tile with memref and tile_view
tile: pl.Tile[
    [16, 16], pl.FP16,
    pl.MemRef(addr_expr, 512, 0), pl.Mem.Left,
    pl.TileView(valid_shape=..., stride=..., start_offset=...)
]
```

**Notes:**

- Omitting `pl.TileView(...)` does **not** mean "no TileView semantics". The DSL infers an implicit
  TileView from the tile shape and, when present, the tile memory space.
- In that implicit form, `valid_shape` defaults to the tile shape. Layout/fractal defaults are also
  inferred from the shape / memory-space combination.
- An explicit `pl.TileView()` (or one that only repeats those implicit defaults) is treated as
  semantically equivalent to the omitted form. Parser / printer roundtrips may canonicalize both
  forms to the same printed syntax.
- Explicit layout/fractal fields remain overrides even when equal to bare constructor defaults.
  For example, `pl.TileView(fractal=512)` in `pl.Mem.Acc` preserves `512`; omitting `fractal`
  selects the accumulator default `1024`. Executed Python annotations follow the same rule as
  parsed annotations.
- `compact=pl.CompactMode.normal` represents PTO's packed transfer format for a partial boxed tile.
  PyPTO infers it for partial `tile.extract` results in L0A/L0B, so kernels normally should not set it
  directly.

## Expressions

### Variables and Constants

```python
x                       # Variable reference
tensor_a                # Tensor variable
42                      # Integer literal — INDEX-typed
3.14                    # Float literal
pl.const(42, pl.INT64)  # Typed integer literal (any non-INDEX dtype)
```

A bare integer literal is always `INDEX`-typed. To carry any other integer
dtype (e.g. `INT64`), use `pl.const(value, dtype)` — this is also how the
printer renders such constants so printed IR round-trips through the parser.
Inside composite shape dimensions and pure-constant arithmetic (e.g.
`pl.const(32, pl.INDEX) + pl.const(32, pl.INDEX)`), the printer emits typed
leaves even for `INDEX` so the parser rebuilds the tree verbatim instead of
constant-folding it; simplification stays the Simplify pass's job.

**Closure variables:** Names not found in the DSL scope are resolved from the enclosing Python scope. Supported types: `int`, `float`, `bool`, `list`, `tuple`, and IR expressions.

```python
OFFSET = [0, 0]
TILE_SHAPE = [64, 64]

@pl.function
def func(t: pl.Tensor[[128, 128], pl.FP32], out: pl.Tensor[[128, 128], pl.FP32]) -> pl.Tensor[[128, 128], pl.FP32]:
    a: pl.Tile[[64, 64], pl.FP32] = pl.tile.load(t, OFFSET, TILE_SHAPE)  # closure vars as positional args
    ...
```

**Enum op arguments:** Op wrappers have parameter slots that take a Python enum
rather than an IR expression — `DataType`, `MemorySpace`, `TensorLayout`,
`TileLayout`, `PadValue`, `ArgDirection`. These resolve identically whether
written positionally or by keyword, both as literal attributes and as closure
names, so the two lines below build the same call:

```python
p = pl.fillpad(t, pl.PadValue.min)              # positional
p = pl.fillpad(t, pad_value=pl.PadValue.min)    # keyword
```

The same holds for the numeric sugars an op accepts in such a slot: `pl.fillpad`
takes `0`, `0.0`, `math.inf`, and `-math.inf` in either position.

### Subscript Indexing

`Tensor` and `Tile` subscripts use numpy/torch-style semantics:

- A **scalar** index removes its dimension; a **slice** keeps it.
- Fewer indices than `rank` implies trailing `:` — `C[i]` on a 4D tensor is `C[i, :, :, :]`.
- Chained indexing composes — `C[i][j]` is two rank-reducing views.
- An **all-scalar, full-rank** index reads a scalar (`A[i, j]` on a 2D tensor → `tensor.read` / `tile.read`).

```python
C[i, j, k, l]   # all scalar, full rank   -> scalar
C[i, j]         # partial, all scalar      -> 64×64 view (dims 0,1 dropped)
C[i]            # partial                  -> 64×64×64 view (dim 0 dropped)
C[i][j]         # chained                  -> works (C[i] is 3D, then [j])
C[i:i+8, j]     # mixed slice + scalar     -> 8×64×64 view (dim 1 dropped)
C[i:i+8, :, :, :]  # all slices            -> 8×64×64×64 view
```

Restrictions (v1): no slice `step`, tile slice lower bounds must be static-foldable, no ellipsis / `None` / negative / advanced indexing. **Tiles are physically 2D**, so a tile result that would naturally be `< 2D` is auto-promoted to 2D (`[N]` → `[1, N]`) with a non-fatal warning — pass an explicit `pl.tile.reshape` if you want a different layout.

Mechanism: a non-trivial subscript lowers to `tensor.slice` / `tile.slice` with full-rank `shape`/`offset` plus a `drop_dims` list of the scalar-indexed axes (see the IR operator docs). The same rules apply on the assignment LHS — `C[i, j] = rhs` reshapes `rhs` back to the full-rank window before `tensor.assemble` (chained writes `C[i][j] = rhs` are not yet supported).

### Binary Operations

| Python Operator | PyPTO IR | Category |
| --------------- | -------- | -------- |
| `+` | Add | Arithmetic |
| `-` | Sub | Arithmetic |
| `*` | Mul | Arithmetic |
| `//` | FloorDiv | Arithmetic |
| `%` | FloorMod | Arithmetic |
| `/` | FloatDiv | Arithmetic |
| `**` | Pow | Arithmetic |
| `==`, `!=`, `<`, `<=`, `>`, `>=` | Eq, Ne, Lt, Le, Gt, Ge | Comparison |
| `and`, `or` | And, Or | Logical |
| `^` | Xor | Logical |
| `&` | BitAnd | Bitwise |
| `\|` | BitOr | Bitwise |
| `<<`, `>>` | BitShiftLeft, BitShiftRight | Bitwise |

**Note:** `and`/`or` are parsed from Python's `ast.BoolOp` syntax. Chained expressions like `a and b and c` are folded left-to-right into `And(And(a, b), c)`. Unlike Python, IR `And`/`Or` nodes evaluate both operands (no short-circuit semantics). The corresponding IR factory functions are `ir.and_(lhs, rhs)` and `ir.or_(lhs, rhs)`.

### Unary Operations and Functions

```python
-x              # Neg
~x              # BitNot
not x           # Not
abs(x)          # Abs
min(a, b)       # Min
max(a, b)       # Max
```

### Function/Op Calls

```python
# Explicit namespace
pl.tensor.add(a, b)                  # Tensor addition
pl.tile.load(t, [0, 0], [64, 64])      # Tile load

# Unified dispatch (auto-selects tensor/tile based on input type)
pl.add(a, b)                          # Tensor or Tile — dispatched automatically
pl.mul(tile, 2.0)                     # Tile + scalar → tile.muls
pl.exp(tile)                          # Tile → tile.exp

# Promoted ops (single-module ops accessible at pl.*)
pl.load(t, [0, 0], [64, 64])            # Promoted from block
pl.create_tensor([64], dtype=pl.FP32)       # Promoted from tensor

# System operations (synchronization primitives)
pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=0)
pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=0)
pl.system.barrier(pipe=pl.PipeType.V)     # Vector pipeline barrier
pl.system.barrier(pipe=pl.PipeType.M)     # Matrix pipeline barrier
pl.system.barrier(pipe=pl.PipeType.S)     # Scalar pipeline barrier
pl.system.barrier(pipe=pl.PipeType.MTE1)  # L1 -> L0A/L0B operand feed
pl.system.barrier(pipe=pl.PipeType.MTE2)  # GM -> UB/L1 load pipeline barrier
pl.system.barrier(pipe=pl.PipeType.MTE3)  # UB -> GM store pipeline barrier
pl.system.barrier(pipe=pl.PipeType.FIX)   # L0C writeback pipeline barrier
pl.system.barrier(pipe=pl.PipeType.ALL)   # All pipelines on the current core
pl.system.barrier(pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)  # cube lane only

# Cross-core operations (TPUSH/TPOP protocol)
pl.tpush_to_aic(tile0, split=0, id=0)        # Vector → Cube push on pipe 0
pl.tpush_to_aic(tile1, split=0, id=1)        # Vector → Cube push on pipe 1
tile0 = pl.tpop_from_aiv(split=0, id=0)      # Cube pops from Vector pipe 0
tile1 = pl.tpop_from_aiv(split=0, id=1)      # Cube pops from Vector pipe 1
pl.tfree_to_aiv(tile0, id=0)                 # Release slot to Vector pipe 0
pl.tfree_to_aiv(tile1, id=1)                 # Release slot to Vector pipe 1

# Cross-core pipe initialization and buffer management
buf = pl.reserve_buffer(name="slot_buf", size=4096, base=pl.AUTO)
peer = pl.import_peer_buffer(name="slot_buf", peer_func="other_func")
pl.aic_initialize_pipe(pl.const(0, pl.INT32), buf, dir_mask=2, slot_size=512, id=0)
pl.aiv_initialize_pipe(pl.const(0, pl.INT32), peer, dir_mask=2, slot_size=512, id=0)
# Optional: pin the GM ring-buffer slot count (default 8 unidirectional / 4
# bidirectional) and, on a2/a3, the local slot count (must be <= slot_num).
# Size the reserved buffer yourself: a3 -> slot_size * local_slot_num,
# a5 -> slot_size * slot_num.
pl.aic_initialize_pipe(pl.const(0, pl.INT32), buf, dir_mask=2, slot_size=512, slot_num=16, local_slot_num=4)
```

For A5 scalar control messages (EmitC), use one unidirectional SSBUF FIFO per channel.
Put the AIC and AIV functions in the same Group. Give each endpoint the other function's name in `peer_func`.
The channel, direction, positive `slot_num` and policy must match. The `id` is
local to the function. Omit buffer handles, `slot_size` and Tile options.
OR and AND treat nonzero `pl.UINT32` words as true and return 0 or 1.
For example, OR of 2 and 4 yields 1. Use a single lane with `NONE` to preserve all 32 bits.
Selecting AIV1 or BOTH dispatches both vector lanes. Guard unrelated lane-specific work explicitly.

```python
# vec (AIV)
pl.aiv_initialize_pipe(
    id=7, dir_mask=2, slot_num=2, channel="req", peer_func="cube",
    ctrl=pl.CtrlPipe(aivs=pl.CtrlAivs.BOTH, merge=pl.CtrlMerge.OR),
)
pl.tpush_ctrl_to_aic(word, id=7)

# cube (AIC)
pl.aic_initialize_pipe(
    id=20, dir_mask=2, slot_num=2, channel="req", peer_func="vec",
    ctrl=pl.CtrlPipe(aivs=pl.CtrlAivs.BOTH, merge=pl.CtrlMerge.OR),
)
msg = pl.tpop_ctrl_from_aiv(id=20)
pl.tfree_ctrl_to_aiv(id=20)
```

- V2C (`dir_mask=2`) accepts `CtrlAivs.AIV0` or `AIV1` for a single producer.
  With `BOTH`, select `CtrlMerge.OR` or `AND`.
- C2V (`dir_mask=1`) broadcasts the original word to the selected lanes with
  `CtrlMerge.NONE` (default). Use `pl.tpush_ctrl_to_aiv`, `pl.tpop_ctrl_from_aic`
  and `pl.tfree_ctrl_to_aic`.
- `enable_forward` and `enable_backward` default to true. Release each pop once
  in FIFO order in the same basic block. With backward synchronization disabled,
  omit free and ensure the producer cannot overwrite unread words. With forward
  synchronization disabled, ensure the word is ready before pop.
- A pop in a `while` condition consumes a fresh word on every test, including the
  final false test. With backward synchronization enabled, the compiler releases
  these words automatically. Do not free them in the loop body.

Set `PTOAS_ROOT` to a build containing [A5 control pipes](https://github.com/hw-native-sys/PTOAS/commit/9c9fc3407d87f4c65b98e198d1843d38f8bf62dc).
The pinned v0.85 and release v0.86 lack this feature.

`pl.system.barrier(*, pipe, core_type=None)` requires a `pl.PipeType` member; every
member is accepted. `core_type` (`pl.KernelType.AIC` / `.AIV`) pins the barrier to one
lane when a mixed InCore function is expanded into an AIC and an AIV kernel — the two
lanes own different pipelines, and an operand-free barrier is otherwise duplicated into
both. Omit it in an already typed AIC/AIV function. A barrier is rejected inside
`pl.pipeline`, as explicit flags are.
It orders preceding and following work on the selected pipeline(s), without
using an event slot. `ALL` covers the current core, not other cores; use
`pl.system.syncall(...)` for a cross-core barrier. The old `bar_v()`,
`bar_m()`, and `bar_all()` APIs have been removed. The Python IR
printer always emits the corresponding `barrier(pipe=...)` spelling. Internal
IR operator names and native barrier lowering remain unchanged. The separate
`set_flag` / `wait_flag` calls retain their directional pipeline-event semantics.

#### Cross-path arguments on unified ops

A unified `pl.<op>` accepts the union of both levels' arguments, so an argument
only the *other* dispatch path can honour is **rejected, never dropped** — a
silently discarded `b_trans` would compile wrong math. The same holds in
reverse: the scratch operand a Tensor input must omit (`pl.row_max(tensor)`) is
the one a Tile input must supply (`pl.row_max(tile, tmp_tile)`), because tile
buffer lifetimes are user-managed.

**Both directions raise `TypeError`** — these are wrong-arguments-for-this-overload
errors that Python itself raises for an unexpected keyword or a missing
required argument. Deeper validation reached through the wrapper (shape, dtype,
bounds — anything a C++ `CHECK` rejects) still raises `ValueError`, so code
guarding a whole call should catch both:

```python
pl.matmul(tile_a, tile_b, b_trans=True)   # TypeError — tile transpose is a view, not a flag
pl.rsqrt(tile, high_precision=True)       # ValueError — high precision requires tmp=workspace
pl.div(tile, 2.0, high_precision=True)    # TypeError — high_precision needs a Tile rhs
pl.row_max(tile)                          # TypeError — Tile inputs require tmp_tile
pl.slice(tile, [64, 64], [64, 0])         # ValueError — window runs off the source tile
```

Inside a `@pl.function` body this distinction is invisible: the parser catches
both and re-raises `InvalidOperationError` with the source span.

## References

- [IR Overview](../ir/00-overview.md) - Core IR structures
- [IR Parser](../ir/07-parser.md) - Parsing Python syntax back to IR
- [Operator Registration](../ir/05-operators.md) - Op system and type inference
