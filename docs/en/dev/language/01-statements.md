# Statements and Control Flow

Statement forms the parser accepts, and the SSA phi-node semantics behind
`pl.yield_`. See [Python IR Syntax Specification](00-python_syntax.md) for the
type system and expression grammar.

## Statements

### Assignment

```python
x: pl.INT64 = expr
y: pl.Tensor[[4], pl.FP32] = tensor_op(a)
```

In `@pl.jit` functions, a tuple or list assignment resolves its entire right-hand
side before rebinding any target, including nested sequence targets. For example,
`x, y = y, x` swaps the current values even after earlier reassignments. Subsequent
reads use the latest binding on the path that reaches them. An arm ending in
`break` or `continue` does not join later statements in that iteration, but its
latest bindings remain available at loop exit or in subsequent iterations.
An arm ending in `return` does not contribute to subsequent bindings.
Writes on a `break` path contribute to loop-exit bindings while facts for
continuing paths remain independent.

Multi-output `pl.submit` and `pl.spmd_submit` assignments keep the
`(first, second), task_id` target structure while rebinding its individual names.

Assignments to outer variables inside loops retain their incoming values when
the loop executes zero times and carry updates between iterations. These
bindings also pass through device scopes such as `pl.at`;
SIMT-private stores and recorded Graph bodies keep their separate ownership.
Locals defined under a conditional are not automatically promoted to enclosing
bindings. Independent sibling-loop locals receive distinct names without reading
the previous region's value, even when their guards have different nesting depths.
Actual branch results, explicit yields, and reads of prior iterations still retain
their merges and carried bindings.
Static shape dimensions remain compile-time constants while their bindings are invariant;
changing another dimension does not by itself invalidate an unroll bound.
Copying the same static dimension through tuple or list targets inside a loop
also preserves that bound.
Tensor alias copies preserve known shape and dtype facts when the source and
destination agree. Static dimensions of renamed aliases use the metadata of
their current binding, including tuple and list shape unpacking.
Deferred branch joins retain metadata shared by all incoming values. A constant dimension shared
by every arm remains available even when other dimensions differ, without
requiring a tensor value to be merged just to read that dimension. This applies
to direct reads, scalar copies, and shape unpacking. Differing unpacked dimensions
use fresh scalar results, and target updates stay at the original assignment so
earlier reads retain their values. Shared dtypes also remain available when shapes
differ. A whole `.shape` read remains constant when every dimension is shared,
even when the incoming tensor dtypes differ. For runtime bindings, comprehension
iteration targets and their reads are local; they neither consume nor invalidate
enclosing values.
Writes that can change those facts invalidate dependent copies
before loop conditions and bodies are specialized,
so later iterations cannot reuse facts that only held on entry.
Reads behind guards that remain false under these invariant facts do not make
an otherwise overwritten conditional binding loop-carried.
Statically empty literal ranges, pipeline and hardware loops, and literal-false
while loops preserve those facts. Their inactive bodies do not publish incoming
deferred joins. Literal loop attributes do not affect emptiness detection; the
parser still validates the original header. A definite loop-body overwrite can
discard an unread incoming join;
a later read still observes the predecessor when the loop executes zero times.
A literal range guaranteed to execute has no zero-trip predecessor; break and
continue paths still contribute their actual bindings.
When the first iteration of a nonempty literal loop overwrites a binding before
every live read, break, or continue, later exits carry the loop's current value
without publishing the unused predecessor. Early exits and dynamic loop bounds
retain their possible incoming values.
Recorded Graph bodies do not establish this first-iteration overwrite proof;
ordinary stores after the Graph can still establish it.
This trip-count proof also applies to ranges with explicit `init_values` carries.
Zero-trip loops retain their explicit output declarations, and generated binding
copies precede explicit `pl.yield_` terminators, including inside transparent
runtime scopes and `split_aiv` regions. Initializer reads and output bindings
remain live even when the loop body never executes; outputs retain initializer
tensor metadata and specialized integer constants.
Hardware loops accept these initializer facts with either positional or keyword
`stop` bounds inside their required register scope.
Folded shape constants keep their enclosing values across explicit-yield branches
and loops unless published by a yield. Local stores in these scopes do not create
outer runtime bindings for those constants. Existing mutable runtime variables
still retain their updates. Loop read analysis excludes comprehension-local names
while retaining reads from their enclosing iterables.
Loop-carried reads require a defined incoming value or an explicit `init_values`
entry; this does not infer an initializer from an `i == 0` branch.
A constant Boolean suffix does not suppress invalid scalar operators, non-Boolean
runtime operands, or errors from prefixes that must be evaluated. A later scalar
rebind does not invalidate type facts for earlier reads of the original parameter.
Numeric constant expressions such as `if 1 + 1` retain the parser's Boolean
condition requirement; they are not converted to Boolean literals by specialization.

Augmented assignments such as `acc += ...` and `acc[...] += ...` are not
supported. The parser reports the source statement and an explicit-assignment
hint. For matrix reductions, use `matmul_acc` with `init_cond`:

```python
acc[t0 : t0 + R, :] = pl.matmul_acc(
    acc[t0 : t0 + R, :], x_k, w_k, b_trans=True, init_cond=(k0 == 0)
)
```

The first K step overwrites only that window; later steps accumulate into it.
Other windows retain their values. The compiler can pack equal-size row windows
of a local accumulator into contiguous L0C windows; see
[accumulator row windows](../passes/16-flatten_tile_nd_to_2d.md#logical-accumulator-row-windows).

### If Statement (SSA-style)

```python
# If with both branches
if condition:
    y1 = pl.yield_(value1)
else:
    y1 = pl.yield_(value2)

# Multiple return values (no inline type annotations)
if condition:
    y1, y2 = pl.yield_(value1, value2)
else:
    y1, y2 = pl.yield_(value3, value4)
```

**Key points:**

- `pl.yield_()` assigns to SSA phi nodes
- Variables defined in yield become accessible after if
- Both branches must yield the same variables
- Type annotations cannot be used inline with tuple unpacking

### For Loop (SSA-style with iter_args)

```python
# Simple loop (1-3 positional args, like Python's range())
for i in pl.range(stop):                    # start=0, step=1
for i in pl.range(start, stop):             # step=1
for i in pl.range(start, stop, step):       # explicit

# Loop with iter_args (loop-carried values)
sum_init: pl.INT64 = 0
for i, (sum,) in pl.range(n, init_values=(sum_init,)):
    sum = pl.yield_(sum + i)
sum_final = sum

# Parallel for loop (same 1-3 arg forms)
for i in pl.parallel(stop):
for i in pl.parallel(start, stop, step):
    body_statements
```

**Key points:** Loop-carried values use `pl.range()` or `pl.parallel()` with `init_values`, tuple unpacking `(sum,)` declares iter_args, `pl.yield_()` updates values for next iteration, after loop iter_args contain final values. `pl.parallel()` produces a `ForKind.Parallel` loop while `pl.range()` produces `ForKind.Sequential` (default).

### Required hardware loops

`pl.range` persists `HardwareLoopPolicy.Auto`.
`pl.hardware_loop(stop, *, init_values=None)` persists `Require` and creates a
Sequential loop over `[0, stop)` with fixed `start=0` and `step=1`. Only `stop`
and optional loop-carried `init_values` are accepted; start, step and attrs
arguments are rejected. The `init_values` overloads retain carried-value types.
`Require` is valid only inside an enclosing `pl.reg_scope()`, including for empty
loops. A scope inside the loop body does not satisfy this requirement. Ordinary
`pl.range` loops remain valid outside register scopes.

```python
@pl.jit.incore
def required_loop(x: pl.Scalar[pl.INDEX]) -> pl.Scalar[pl.INDEX]:
    with pl.reg_scope():
        for i, (acc,) in pl.hardware_loop(8, init_values=(x,)):
            _result = pl.yield_(acc + i)
    return x
```

This expresses intent, not a guarantee that the installed backend implements it.
A5 qualifies canonical loops and preserves them in generated PTO;
see [VF execution](../codegen/03-vpto-vf-integration.md#required-hardware-loops).
Other targets and unsupported loop forms remain rejected.
The profile-driven `ir.analyze_hardware_loop(loop, profile)` API distinguishes
Eligible, Ineligible and Unknown; Eligible describes IR qualification, not machine-code evidence.
Dynamic integer `stop` values are accepted without a static range proof or an
inserted runtime range guard. Their trip count and terminating induction value
remain unknown; body, nesting and backend checks still apply. Floating-point and
other noninteger stops are rejected. Dynamic steps or unknown effects remain
Unknown. Counter narrowing and
`scf.for` syntax are not hardware evidence. Auto retains ordinary loop semantics
regardless of qualification.

Static zero-trip Sequential loops are exempt: Simplify removes them and replaces
results with initial iter_args. A dynamic loop that might be empty is not exempt.
Require retains intent even for a single trip. Builder and manually constructed
IR must also use constant `start=0` and `step=1`, even for zero-trip loops.
For static stops, the counter is unsigned 16-bit: `stop=65535` fits while
`stop=65536` does not. Callers must supply dynamic stops within the target's
supported range; no range proof is required by qualification.
For `stop=65535`, the loop executes 65535 times with induction values 0 through
65534; the terminating induction value is 65535.

Target profiles carry unsigned counter/trip limits, nesting/resource bounds,
and carry types. Unknown operations are conservative unless explicitly
certified by the profile. Reports are recomputed from current IR and are not
persisted in serialization or structural hashes. With
`passes.PassContext([], report_hardware_loops=True)`, codegen records the latest
reports for `context.get_hardware_loop_reports()`; these are not reusable proofs.
This optional profile analysis is separate from A5 codegen admission. The A5
backend currently supplies no certified hardware-loop profile, so nonempty loops
can report `Unknown` / `HWL_UNSUPPORTED_PROFILE` even when codegen accepts them.
Use the codegen diagnostics to determine whether a loop can be emitted.
Nested `for` statements inside a hardware-loop candidate are analyzed with the
same profile. They may remain `Auto` when they qualify; an ineligible or unknown
inner loop prevents the enclosing hardware-loop qualification.

### While Loop (SSA-style with iter_args)

```python
# Natural while: condition is the while-header expression
i: pl.Scalar[pl.INT64] = 0
while i < n:
    i = i + 1

# SSA form with init_values: header tuple = iter_args, first stmt is pl.cond().
# yield-LHS supplies the post-loop binding name (mirrors pl.range).
x_init: pl.Scalar[pl.INT64] = 0
for (x,) in pl.while_(init_values=(x_init,)):
    pl.cond(x < n)
    x_next = pl.yield_(x + 1)
# `x_next` is bound here (from the yield-LHS); `x` is loop-scoped only.

# Pre-SSA: no pl.yield_ at all; ConvertToSSA synthesizes it later.
for (x,) in pl.while_(init_values=(x_init,)):
    pl.cond(x < n)
    x = x + 1

# ❌ Bare pl.yield_(...) with non-empty init_values is rejected at parse time:
#    for (x,) in pl.while_(init_values=(x_init,)):
#        pl.cond(x < n)
#        pl.yield_(x + 1)             # ParserSyntaxError: requires assignment-form pl.yield_
```

**Key points:** `pl.while_(init_values=(...,))` reuses the `for ... in` header for SSA-style loops; the first body statement must be `pl.cond(<bool>)`. The post-loop binding name comes from the **yield-LHS** (`x_next` above), not the header tuple — header-tuple names are scoped to the loop body only. This convention is **uniform with `pl.range`**: assignment-form yield is required whenever `init_values` is non-empty AND the body contains a `pl.yield_(...)` call. Pre-SSA loops with no yield at all are still valid (last form above).

### Scope Context Managers

| Form | Scope Kind | Notes |
| ---- | ---------- | ----- |
| `pl.at(level=pl.Level.CORE_GROUP)` | `InCore` | Fixed-boundary outline at CORE_GROUP |
| `pl.at(level=pl.Level.CORE_GROUP, optimizations=[pl.split(MODE)])` | `InCore` | Legacy split metadata; non-NONE mixed-kernel splits are rejected |
| `pl.at(level=pl.Level.CORE_GROUP, optimizations=[pl.cross_core_slot(slot_num=N)])` | `InCore` | InCore + cross-core pipe slot count |
| `pl.at(level=pl.Level.HOST)` *(or any non-`CORE_GROUP` level)* | `Hierarchy` | Distributed hierarchy scope |
| `pl.cluster()` | `Cluster` | Co-scheduled AIC+AIV group |
| `pl.graph("name", deps=[...], calendar_hash=..., prestage_roots=True) as done` | `Graph` | Orchestration region. On HBG the required name identifies the outlined function, `deps`/capture describe its outer task, and optional integer `calendar_hash` selects an A5 Graph Calendar PGO bucket. On TMR the region is [flattened](../passes/01-lower_graph_for_runtime.md) |
| `with pl.spmd(N)` / `for i in pl.spmd(N)` | `Spmd` (for-form wraps inner `InCore`) | SPMD multi-block dispatch — see [pl.spmd](#plspmd-multi-block-dispatch) |
| `pl.spmd(N, optimizations=[pl.split(MODE)])` | `Spmd(InCore(split=MODE))` | Legacy split metadata on the inner InCore; non-NONE mixed-kernel splits are rejected |
| `pl.spmd(N, optimizations=[pl.cross_core_slot(slot_num=N)])` | `Spmd(InCore(slot_num=N))` | Slot count applies to the inner InCore (both forms); compatible with explicit `pl.split_aiv` regions |
| `pl.scope(mode=pl.ScopeMode.MANUAL)` / `pl.manual_scope()` | `Runtime(manual=true)` | Orchestrator MANUAL scope — user manages task ordering. Allowed in either `auto_scope` mode (it is a dependency-semantics choice). See [Manual dependency primitives](02-manual_dependencies.md#manual-dependency-primitives) |
| `pl.scope()` | `Runtime(manual=false)` | Orchestrator AUTO scope (`SIMPLER_SCOPE()`). Hand-placing one requires `@pl.function(auto_scope=False)` (in the default `auto_scope=True` the compiler owns AUTO placement). See [MaterializeRuntimeScopes](../passes/54-materialize_runtime_scopes.md) |

The optional boolean literal `prestage_roots=True` permits A3 HBG root preparation after full admission and the direct predecessor's complete block placement. Earlier work retains its required core capacity. External dependencies still gate computation; A5 ignores the hint and TMR drops it when inlining.

`pl.scope(..., name_hint="label")` and `pl.manual_scope(name_hint="label")`
accept an optional string literal, defaulting to `""`. The label is preserved
exactly by print/parse, including whitespace and escaped characters. It does
not affect runtime dependency behavior or name an outlined function, but it is
part of the IR structural equality/hash contract inherited from `ScopeStmt`;
it is not normalized away. Unlike an outlined scope name, it need not be a
Python identifier.

See [Scopes and Placement](../../user/language/04-scopes.md) for examples.

#### `pl.spmd` multi-block dispatch

`pl.spmd(N)` dispatches a kernel across `N` blocks. Forms:

- `with pl.spmd(N): ...` — body is **either** a *dispatch* body calling a pre-defined InCore kernel (`SpmdScopeStmt(body=<stmts>)`, no inner InCore wrapper) **or** an *inline* block auto-outlined into a synthetic InCore region (like the for-form, minus the auto-bound index). Decided semantically, not by statement count: a body reading `pl.tile.get_block_idx()` is inline and gets wrapped; otherwise it is a dispatch body and stays unwrapped, however many statements it holds. A body that neither reads the index nor dispatches a `self.<kernel>(...)` call is rejected. Captures no producer TaskId.
  - An explicit `with pl.at(<CORE_GROUP level>, ...):` as the sole body statement *is* the InCore carrier: parsed as an ordinary nested scope, not wrapped a second time (positional or keyword `level`, with or without `as tid` / `name_hint=`). This is the form the printer emits for `Spmd(InCore(...))`, so it is what makes that IR round-trip. It also emits it for an inline body whose carrier holds a kwarg only its own header can spell — most often `dumps=`, which a preceding `pl.dump_tag` merges onto the carrier — because the for-form and the inline `as tid` form print that header away. When the body provides a carrier, `optimizations=` must go on that `pl.at(...)` — putting it on the `pl.spmd(...)` line is rejected, whether or not the carrier also carries one.
  - A dispatch body may launch **one** kernel. It is lowered via `FindFirstInnerCall`, which stops at the first call, so a second dispatch would be silently dropped rather than launched; the parser rejects it instead. Hoisted temporaries and tuple projections are not dispatches and do not count.
- `for i in pl.spmd(N): ...` — loop variable binds the per-block index (`pl.tile.get_block_idx()`); the body is auto-outlined into a synthetic InCore region.
- `with pl.spmd(N, deps=[...]) as tid: ...` — **capture form**: mirrors `with pl.at(...) as tid:`. Same body shapes as the plain form above, and additionally captures the dispatch's grid-wide producer `pl.Scalar[pl.TASK_ID]` in `tid` (usable as a `deps=` edge, stored into a `pl.array.create(N, pl.TASK_ID)`, or crossed into `pl.manual_scope`). TaskId capture is orthogonal to the inline body — it is the only thing this form adds over the plain form. Lowers to an `ir.Submit` whose trailing tuple element is the grid TaskId; `core_num` / `sync_start` ride on that `Submit`'s own fields (the launch spec belongs to the launch site, not the outlined callee). See [Manual dependency primitives](02-manual_dependencies.md#manual-dependency-primitives).
- `out, tid = pl.spmd_submit(kernel, *args, core_num=N)` — **submit form**: dispatches the kernel across `N` blocks *and* captures the dispatch's producer `pl.Scalar[pl.TASK_ID]` (the `pl.submit` sibling for a pre-defined kernel). See [Manual dependency primitives](02-manual_dependencies.md#manual-dependency-primitives).

All three `pl.spmd(...)` scope forms also accept `allow_early_resolve=True` (a boolean literal; same early-dispatch opt-in as `pl.submit` / `pl.at`). It forces the dispatch to lower to an `ir.Submit` even without `as tid` and lowers to `Arg::set_allow_early_resolve(true)`. Rejected on a `pl.cluster()`-nested `pl.spmd` (such a scope is unwrapped into the Group function and never produces a Submit, so the hint would be lost). They also accept `dumps=[t, ...]` — selective tensor dump on the grid dispatch, recorded on the Spmd scope itself rather than on an auto-synthesised carrier. It forces no `ir.Submit`, and it is legal on a cluster-nested `pl.spmd`, whose marks move onto the Group dispatch.

Potentially non-positive dynamic SPMD counts are guarded automatically: a count
`<= 0` skips the compute launch. Every Out/InOut Tensor must be supplied by the
caller unless arithmetic analysis proves the count positive. Missing outputs
are compile-time errors naming the tensor and parameter index. On the empty
path, returned tensors keep their existing contents; no output is initialized.
See [LegalizeSpmdLaunches](../passes/45-legalize_spmd_launches.md).

Optional `optimizations=[...]`. Mixed kernels use `pl.split_aiv` regions with
explicit shard/gather and authored per-lane computation. Set pipe capacity
independently with `optimizations=[pl.cross_core_slot(slot_num=4)]`:

| Entry | Form | Effect |
| ----- | ---- | ------ |
| `pl.split(MODE)` | both | Sets legacy inner InCore split metadata. UP_DOWN/LEFT_RIGHT are rejected for mixed kernels; standalone AIV/AIC splitting remains supported. It cannot coexist with explicit split regions, even with MODE=NONE. |
| `pl.cross_core_slot(slot_num=N)` | both | Sets the inner InCore's `slot_num` attr — the slot count (ring depth) of the automatic cross-core pipe, consumed by `ExpandMixedKernel`. Sizes a data channel only; it does **not** partition work, so it coexists with `pl.split_aiv` regions where `pl.split(...)` does not. Omit to keep the default depth of 2 per active direction. |

`pl.cross_core_slot(slot_num=N, local_slot_num=L)` additionally sets the A2/A3
local consumer depth (`1 <= L <= N`). Omitting `L` preserves the ring-depth-sized
reserve. An explicit local depth is unsupported on A5. See
[ExpandMixedKernel](../passes/26-expand_mixed_kernel.md#overriding-the-slot-count-slot_num).

> `pl.split(MODE, slot_num=N)` is deprecated and does not restore mixed-kernel
> implicit splitting. Use `pl.cross_core_slot(slot_num=N)` — see [ExpandMixedKernel](../passes/26-expand_mixed_kernel.md#overriding-the-slot-count-slot_num).

### Yield Statement

```python
yield            # No values
yield x          # Single value
yield x, y       # Multiple values
```

### Break and Continue

```python
break              # Exit innermost loop
continue           # Skip to next iteration
```

**Restrictions:** Only valid when the **innermost** enclosing loop is sequential (`pl.range`) or `while`. Not supported when the innermost loop is `pl.parallel()` or `pl.unroll()`. A `break` in an inner `pl.range` loop nested inside an outer `pl.parallel` loop is valid. **Note:** Codegen backend support for `break`/`continue` is tracked in [#448](https://github.com/hw-native-sys/pypto/issues/448).

### Compile-Time Debugging

`pl.static_print()` and `pl.static_assert()` are parse-time-only constructs for inspecting IR state and asserting conditions during parsing. They produce **no IR**.

```python
@pl.function
def func(x: pl.Tensor[[128, 64], pl.FP16]) -> pl.Tensor[[128, 64], pl.FP16]:
    pl.static_print("input:", x)          # → static_print [file:line]: input: x: pl.Tensor[[128, 64], pl.FP16]
    pl.static_print(f"input: {x}")        # → static_print [file:line]: input: x: pl.Tensor[[128, 64], pl.FP16]
    pl.static_assert(True)                # passes silently
    pl.static_assert(N > 32, "N too small")  # checks closure variable N at parse time
    return x
```

| Function | Purpose | On failure |
| -------- | ------- | ---------- |
| `pl.static_print(*args)` | Print variable types/values to stdout | Requires ≥1 argument |
| `pl.static_assert(cond, msg="")` | Assert compile-time condition | Raises `ParserError` |
| `pl.dump_tag(tensor)` | Mark a tensor for selective runtime tensor dump — declarative per-tensor marker (valid in Orchestration scope, or in an Inline helper that the orch inlines — see [Runtime DFX](../03-runtime-dfx.md#selective-tensor-dump)) | Raises `ParserSyntaxError` outside an Orchestration or Inline function, or for non-`Name` arguments |

**Key points:**

- All three are statement-only (cannot be used in expressions)
- `static_print` accepts variables, constants, string labels (printed as-is), and f-strings with plain `{expr}` placeholders (formatted as IR). Conversions (`!r`, `!s`, `!a`) and format specs (`:...`) are not supported.
- `static_assert` supports closure variable expressions (e.g. `N > 32`) and IR constants; message must be a string literal
- `dump_tag` takes one bare tensor variable name bound in the enclosing Orchestration (or Inline) scope; it is consumed at parse time and tracked by Var identity (not name) all the way to codegen. At an explicit `self.kernel(...)` site it records the tensor in the consuming Call's `dump_vars` on every subsequent consuming call; in the `@pl.jit` / `with pl.at(level=...)` style (where the dispatch is synthesised by the outline passes) it instead seeds the enclosing scope's `dump_vars` and the outliner maps it onto the synthesised dispatch arg (see [Runtime DFX](../03-runtime-dfx.md#selective-tensor-dump)). To list dump targets explicitly at a single task launch, use the `dumps=[...]` kwarg on `pl.submit(...)` or on a dispatch scope — `pl.at(...)` / `pl.spmd(...)` / `pl.cluster(...)` / `pl.graph(...)` (symmetric with `deps=`)
- Output appears even if parsing fails later — useful for debugging parse errors

`pl.cluster(dumps=[a])` limits the dump marker to that cluster dispatch; it does not mark later scopes. Printed IR uses this explicit form to preserve cluster dump attributes. SPMD bodies with scoped dump attributes retain an explicit inner `pl.at(..., dumps=[a])` so print/reparse preserves the attribute on the correct scope.

### Statement Sequences

```python
stmt1            # Natural Python sequencing
stmt2
stmt3
```

## SSA-Style Control Flow

`pl.yield_()` creates SSA phi nodes for if/for statements:

```python
# If: phi node at merge point
if condition:
    y1 = pl.yield_(x + 1)
else:
    y1 = pl.yield_(x + 2)
# y1 = phi(x + 1, x + 2)

# For: loop-carried values via iter_args
sum_init: pl.INT64 = 0
for i, (sum,) in pl.range(10, init_values=(sum_init,)):
    sum = pl.yield_(sum + i)
sum_final: pl.INT64 = sum  # captures final value
```

## See Also

- [Python IR Syntax Specification](00-python_syntax.md) — types and expressions
- [Manual Dependency Primitives](02-manual_dependencies.md) — opting out of auto-dep tracking
- [Functions and Program Structure](03-functions.md) — function types and parameter directions
