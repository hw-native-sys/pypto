# PyPTO IR Node Hierarchy

This document provides a complete reference of all IR node types, organized by category.

## BNF Grammar

```bnf
<program>    ::= [ identifier ":" ] { <function> }
<function>   ::= "def" identifier "(" [ <param_list> ] ")" [ "->" <type_list> ] ":" <stmt>
<param_list> ::= <param> { "," <param> }
<param>      ::= <var> | "(" <var> "," <param_direction> ")"
<param_direction> ::= "In" | "Out" | "InOut"
<type_list>  ::= <type> { "," <type> }

<stmt>       ::= <assign_stmt> | <if_stmt> | <for_stmt> | <while_stmt> | <return_stmt>
               | <eval_stmt> | <seq_stmts> | <scope_stmt>
               | <break_stmt> | <continue_stmt>

<assign_stmt> ::= <var> "=" <expr>
<if_stmt>    ::= "if" <expr> ":" <control_flow_body> [ "else" ":" <control_flow_body> ] [ "return" <var_list> ]
<for_stmt>   ::= "for" <var> [ "," "(" <iter_arg_list> ")" ] "in"
                 ( "range" | "pl.range" ) "(" <expr> "," <expr> "," <expr>
                 [ "," "init_values" "=" "(" <expr_list> ")" ] ")" ":" <control_flow_body>
<while_stmt> ::= "while" <expr> ":" <control_flow_body>
               | "for" "(" <iter_arg_list> ")" "in" "pl.while_"
                 "(" "init_values" "=" "(" <expr_list> ")" ")" ":"
                 "pl.cond" "(" <expr> ")" <control_flow_body>

<control_flow_body> ::= { <stmt> } [ <var_list> "=" "pl.yield_" "(" <expr_list> ")" ]
<return_stmt> ::= "return" [ <var_list> ]
<eval_stmt>  ::= <expr>
<seq_stmts>  ::= <stmt> { ";" <stmt> }
<scope_stmt> ::= "with" "pl.at" "(" "level" "=" "pl.Level.CORE_GROUP" ")" ":" <stmt_list>
<break_stmt> ::= "break"
<continue_stmt> ::= "continue"

<expr>       ::= <var> | <const_int> | <const_bool> | <const_float> | <call>
               | <binary_op> | <unary_op> | <tuple_get_item>

<call>       ::= <op> "(" [ <expr_list> ] ")"
<op>         ::= identifier | <global_var>

<type>       ::= <scalar_type> | <tensor_type> | <tile_type>
               | <tensor_array_type> | <tuple_type> | <pipe_type> | <unknown_type>

<scalar_type> ::= "ScalarType" "(" <data_type> ")"
<tensor_type> ::= "TensorType" "(" <data_type> "," <shape> [ "," <memref> ] ")"
<tile_type>   ::= "TileType" "(" <data_type> "," <shape>
                 [ "," <tile_type_arg> { "," <tile_type_arg> } ]
                 ")"
<tile_type_arg> ::= <memref> | <tile_view> | <memory_space>
<tensor_array_type> ::= "TensorArrayType" "(" positive_integer "," <tensor_type> ")"
<tuple_type>  ::= "TupleType" "(" "[" <type_list> "]" ")"
<pipe_type>   ::= "PipeType" "(" <pipe_kind> ")"

<shape>       ::= "[" <expr_list> "]"
<data_type>   ::= "INT32" | "INT64" | "FP16" | "FP32" | "FP64" | "BOOL" | ...
<memory_space> ::= "DDR" | "Vec" | "Mat" | "Left" | "Right" | "Acc" | "Bias"
<pipe_kind>   ::= "S" | "V" | "M" | "MTE1" | "MTE2" | "MTE3" | "ALL" | ...
```

For `TileType`, each optional argument may appear at most once. If a `MemRef`
is present, `memory_space` must also be present on the `TileType`.

## Expression Nodes

| Node Type | Fields | Description |
| --------- | ------ | ----------- |
| **Var** | `name_hint_`, `type_` | Variable reference (identity by pointer, not by name) |
| **IterArg** | `name_hint_`, `type_`, `initValue_` | Loop iteration argument (extends Var) |
| **ConstInt** | `value_`, `dtype_` | Integer constant |
| **ConstBool** | `value_` | Boolean constant (always BOOL dtype) |
| **ConstFloat** | `value_`, `dtype_` | Floating-point constant |
| **Call** | `op_`, `args_`, `kwargs_`, `attrs_` | Function/operator call (see [Call attrs vs kwargs](#call-attrs-vs-kwargs)) |
| **Submit** | `op_`, `args_`, `deps_`, `resource_deps_`, `core_num_`, `sync_start_`, `allow_early_resolve_`, `predicate_`, `kwargs_`, `attrs_` | Task-launch (`pl.submit(...)` / `pl.spmd_submit(...)`). `core_num_`/`sync_start_` carry the SPMD launch spec; `allow_early_resolve_` is the speculative early-dispatch opt-in (lowers to `Arg::set_allow_early_resolve(true)`). See [Submit vs Call](#submit-vs-call). |
| **TupleGetItemExpr** | `tuple_`, `index_` | Tuple element access |

### Var Identity

Variable identity is determined by **object pointer** (or equivalently `unique_id_`), **not** by `name_hint_`. Two `Var` objects with the same `name_hint_` are distinct variables if they are different objects. The field is named `name_hint_` (rather than `name_`) to make this explicit.

| Field | Purpose |
| ----- | ------- |
| `name_hint_` | Cosmetic label for printing and debugging. `IgnoreField` — excluded from structural comparison and hashing. |
| `unique_id_` | Monotonically increasing ID assigned at construction. Used for deterministic hashing. |
| object pointer | The canonical identity — two references denote the same variable iff they point to the same `Var` object. |

```cpp
// Same name_hint, different variables
auto x1 = std::make_shared<Var>("x", type, span);
auto x2 = std::make_shared<Var>("x", type, span);
// x1 != x2 — they are distinct variables despite sharing the name "x"

// Same variable referenced twice
auto x_ref = x1;
// x1 == x_ref — same pointer, same variable
```

### Binary Expression Nodes

| Category | Nodes |
| -------- | ----- |
| **Arithmetic** | Add, Sub, Mul, FloorDiv, FloorMod, FloatDiv |
| **Math** | Min, Max, Pow |
| **Comparison** | Eq, Ne, Lt, Le, Gt, Ge |
| **Logical** | And, Or, Xor |
| **Bitwise** | BitAnd, BitOr, BitXor, BitShiftLeft, BitShiftRight |

All binary expressions have: `lhs_`, `rhs_`, `dtype_`

### Unary Expression Nodes

| Node | Operation |
| ---- | --------- |
| **Abs** | Absolute value |
| **Neg** | Negation |
| **Not** | Logical NOT |
| **BitNot** | Bitwise NOT |
| **Cast** | Type casting |

All unary expressions have: `operand_`, `dtype_`

### Op and GlobalVar

| Node Type | Purpose | Usage |
| --------- | ------- | ----- |
| **Op** | Generic operation/function reference | External operators, built-in functions |
| **GlobalVar** | Function reference within a program | Intra-program function calls |

```python
op = ir.Op("my_function"); call = ir.Call(op, [x, y], span)  # External
gvar = ir.GlobalVar("helper"); call = ir.Call(gvar, [x], span)  # Internal
```

### Call attrs vs kwargs

`Call` carries two ordered string-keyed maps with identical C++ types
(`std::vector<std::pair<std::string, std::any>>`) but different ownership and
intent:

| Field | Purpose | Producer | Reserved keys |
| ----- | ------- | -------- | ------------- |
| `kwargs_` | Language-level keyword arguments supplied by the user at the call site (e.g. `kernel(x, y, axis=2)`). Round-tripped through the parser, printer, and bindings as user-facing data. | Frontend / DSL parser | None — keys come from user code. |
| `attrs_` | Compiler-internal node metadata produced and consumed by passes/verifiers. Not visible as DSL keyword arguments. | Compiler passes (and the deserializer for legacy payloads) | `"arg_directions"` — see below. Future internal attributes should use namespaced keys such as `"hint.*"` or `"profile.*"`. |

**`arg_directions` storage.** Resolved per-argument `ArgDirection` values are
stored under the reserved key `attrs_["arg_directions"]` as
`std::vector<ArgDirection>`. The accessors `Call::HasArgDirections()` and
`Call::GetArgDirections()` (and the Python `Call.arg_directions` property) are
thin wrappers over this attr; `WithArgDirectionsAttr(...)` is the canonical way
to construct an `attrs` vector with the entry set. The existence of this attr
is what `IRProperty::CallDirectionsResolved` verifies after the
`DeriveCallDirections` pass.

### Submit vs Call

`Submit` is a first-class IR kind sibling to `Call`, representing a task
launch from `pl.submit(...)` inside a `pl.manual_scope` body. The two are
semantically distinct and pass authors must consider both — see
[`.claude/rules/pass-submit-awareness.md`](../../../../.claude/rules/pass-submit-awareness.md)
for the dispatch rule.

| Aspect | `Call` | `Submit` |
| ------ | ------ | -------- |
| Semantics | Synchronous function call | Asynchronous task launch |
| Where it appears | Anywhere | Inside `manual_scope` bodies (parser-produced) and as the outlined dispatch of a `pl.at(..., deps=[...])` scope (a missing `as tid` binding gets a synthetic unused TaskId Var); preserved through the whole pipeline |
| Return type | Callee's declared return | `Tuple[<callee return>..., Scalar[TASK_ID]]` |
| `args_` vs callee `params_` | Full positional coverage, `args_.size() == params_.size()` | Same as `Call`, including writable tensors and trailing communication contexts |
| Task dependencies | None on a plain `Call` | `deps_` waits for predecessor completion. `resource_deps_` constrains placement without adding a wait. Both hold `Scalar[TASK_ID]` or `Array[N, TASK_ID]` Vars. |
| SPMD launch spec | none | `core_num_` (`optional<ExprPtr>` block count) + `sync_start_` (bool), set only by `pl.spmd_submit`; `sync_start_` is meaningful only when `core_num_` is present (the constructor enforces `sync_start ⇒ core_num`); `nullopt` ⇒ plain single-block submit |
| Use-def chain | `args_` only | `args_`, `deps_`, `resource_deps_`, and any `core_num_` and `predicate_` operands |
| Python syntax | `out = self.foo(...)` | `out, tid = pl.submit(self.foo, ...)` (or `pl.spmd_submit(self.foo, ..., core_num=N)`) |

The parser emits `Submit`; printer / structural-equal / structural-hash /
visitor / mutator (Python hooks `visit_submit`) / DCE / SSA all dispatch on
the `Submit` kind directly, and the `Submit` survives the whole pipeline —
no pass lowers it to a plain `Call`. Call-shaped consumers
(`DeriveCallDirections`, `ExpandManualPhaseFence`, orchestration codegen)
inspect a `Submit` through the transient `SubmitToCallView`. The view maps
nonempty `Submit::deps_` to `attrs["manual_dep_edges"]` and nonempty
`Submit::resource_deps_` to `attrs["resource_deps"]`. For a task launch, these
entries are **view-only**. `ManualDepsOnSubmitOnly` rejects both attributes on
`Submit` and on plain cross-function `Call` nodes.
Passes must visit and rewrite both lists independently, even when a TaskId
appears only in `resource_deps_`.

### IterArg - Loop-Carried Values

`IterArg` extends `Var` with `initValue_` for SSA-style loops. Scoped to loop body, updated via `yield`, final values in `return_vars`.

```python
# for i, (sum,) in pl.range(n, init_values=(0,)): sum = pl.yield_(sum + i)
sum_iter = ir.IterArg("sum", ir.ScalarType(DataType.INT64), init_val, span)
for_stmt = ir.ForStmt(i, start, stop, step, [sum_iter], body, [sum_final], span)
```

## Statement Nodes

All `Stmt` subclasses inherit a `leading_comments_: vector<string>` metadata
field from the `Stmt` base class. See [Leading comments on statements](#leading-comments-on-statements) below.

The C++ base `ControlFlowStmt` owns the result variables for `IfStmt`, `ForStmt`, and
`WhileStmt`. Its body helpers visit the then branch before the else branch and skip an
omitted else. `LoopStmt` adds the loop carries and body shared by `ForStmt` and `WhileStmt`.
The concrete statements define their reflection field order and retain their Python classes.

| Node Type | Fields | Description |
| --------- | ------ | ----------- |
| **AssignStmt** | `var_` (DefField), `value_` (UsualField) | Variable assignment |
| **IfStmt** | `condition_`, `then_body_`, `else_body_`, `return_vars_` | Conditional branching |
| **ForStmt** | `loop_var_` (DefField), `start_`, `stop_`, `step_`, `iter_args_` (DefField), `body_`, `return_vars_` (DefField), `kind_` | For loop with optional iteration args |
| **WhileStmt** | `condition_`, `iter_args_` (DefField), `body_`, `return_vars_` (DefField) | While loop with condition and iteration args |
| **InCoreScopeStmt** | `name_hint_`, `body_`, `split_` (`SplitMode`, `None` = no split) | InCore region; outlined to `Function(InCore)` |
| **ClusterScopeStmt** | `name_hint_`, `body_` | Cluster region; outlined to `Function(Group)` |
| **HierarchyScopeStmt** | `name_hint_`, `body_`, `level_`, `role_` (optional) | Pipeline-stage region for a given Level/Role |
| **SpmdScopeStmt** | `attrs_["workers"]` (HOST only), `name_hint_`, `body_`, `core_num_` (integer-typed `Expr`), `sync_start_` | SPMD launch region; outlined to `Function(Spmd)` |
| **SplitAivScopeStmt** | `name_hint_`, `body_`, `split_` (`SplitMode`, never `None`), `count_` (= 2) | Explicit AIV-split region (`pl.split_aiv`); nestable; lowered by `LowerAutoVectorSplit`, consumed by `ExpandMixedKernel` |
| **GraphScopeStmt** | `name_hint_`, `body_` | Recordable orchestration region (`pl.graph`); `name_hint_` is required — it names the function `OutlineGraphScopes` outlines it into, and hence the runtime's graph key |
| **RuntimeScopeStmt** | `name_hint_`, `body_`, `manual_` | Orchestrator runtime region (`SIMPLER_SCOPE`); `manual_=true` selects manual dependency mode |
| **EvalStmt** | `expr_` | Evaluate expression for side effects |
| **SimtScopeStmt** | `block_dims_`, `body_` | Transient per-thread execution region; outlined before SSA |
| **SimtLaunchStmt** | `callee_`, `block_dims_`, `args_`, `results_` (DefField), `result_param_indices_` | Launch a void SIMT helper and define updated storage versions; see [Scalar SIMT IR](11-simt.md) |
| **SeqStmts** | `stmts_` | General statement sequence |
| **BreakStmt** | *(none)* | Exit loop |
| **ContinueStmt** | *(none)* | Skip to next loop iteration |
| **InlineStmt** | `body_`, `language_` (`InlineLanguage`) | Verbatim source body in a target language (e.g. Python). Treated as a leaf by passes; used for HOST SubWorker bodies |

### Leading comments on statements

Each `Stmt` carries an optional `leading_comments_: vector<string>` field that
preserves source-level `#` comments and bare-string docstrings from the Python
DSL. The printer emits each line as `# <text>` directly above the stmt.

- **Constructor arg (symmetric with `span_`).** Every `Stmt` subclass
  constructor takes `leading_comments` as its last parameter (defaulted to
  `{}`). Deserializers read `"leading_comments"` from the fields map and pass
  it alongside `"span"` — the field is initialized at construction time, not
  attached after the fact.
- **Registered as `IgnoreField`.** Comments survive binary serialization
  (`serialize_to_file`), but do NOT participate in `structural_equal` or
  structural hashing. Two stmts that differ only in `leading_comments_`
  compare and hash equal.
- **Read-only from Python.** `stmt.leading_comments` is exposed read-only. The
  sanctioned mutation channel is the free function `ir.attach_leading_comments(stmt, comments)`,
  used by the parser builder and comment-merging passes for late binding.
- **Parser attachment rules.** For simple stmts, comments on lines up to the
  stmt's `end_lineno` are drained as leading — this means same-line trailing
  comments (`y = 1  # note`) attach to the same stmt, not the next one. For
  compound stmts (`for`/`while`/`if`/`with`), draining caps at the header's
  first line so body-inner comments are left for the body stmts. Bare-string
  expressions (docstrings) anywhere in the body become leading comments on
  the next stmt.
- **Tail-of-block comments.** Comments after the last stmt in a block (at the
  block's indentation) have no natural attachment target and are dropped with a
  `UserWarning`. Move them above a stmt or into the outer scope to retain them.
  Column info is used to distinguish genuine tail-of-block comments from
  outer-scope comments that merely appear on intervening lines (e.g. `# fallback`
  between a then-body and `else:`).
- **SeqStmts invariant.** `SeqStmts` is a transparent container and must not
  carry `leading_comments_`; comments always attach to inner (non-Seq) stmts.
- **Pass propagation.** IR passes that rebuild stmts use `MutableCopy(op)` +
  field assignment — the copy auto-preserves `leading_comments_` together with
  every other unchanged field. When a pass splits one stmt into several (e.g.
  `expand_mixed_kernel` expanding an `InCore` call into AIC + AIV), construct
  the split-first stmt via `std::make_shared<NewT>(..., orig->leading_comments_)`
  so the origin's comments attach there. When a pass erases a compound stmt
  (e.g. `unroll_loops` eliminating a `ForStmt`), its comments are forwarded
  onto the first surviving body stmt via `AttachLeadingComments`.

```python
# DSL
"""cache intermediate"""
# reuse later
y = x + 1  # for performance

# Parsed
# AssignStmt.leading_comments == ["cache intermediate", "reuse later", "for performance"]

# Printed
# cache intermediate
# reuse later
# for performance
y: f32 = x + 1
```

### ForStmt Details

```python
# Without iter_args: for i in pl.range(10): x = x + i
for_stmt = ir.ForStmt(i, start, stop, step, [], body, [], span)

# With iter_args: for i, (sum,) in pl.range(10, init_values=(0,)): sum = pl.yield_(sum + i)
for_stmt = ir.ForStmt(i, start, stop, step, [sum_iter], body, [sum_final], span)
```

> **Note:** The DSL accepts concise forms `pl.range(stop)` / `pl.range(start, stop)` as syntactic sugar (like Python's `range()`). The IR always stores all three fields (`start_`, `stop_`, `step_`); the parser fills in defaults (start=0, step=1) and the printer elides them when they match.

### WhileStmt Details

```python
# Natural: while x < 10: x = x + 1
while_stmt = ir.WhileStmt(condition, [], body, [], span)

# SSA form: for (x,) in pl.while_(init_values=(0,)): pl.cond(x < 10); x = pl.yield_(x + 1)
while_stmt = ir.WhileStmt(condition, [x_iter], body, [x_final], span)
```

**Properties:** `condition_` evaluated each iteration; supports SSA iter_args/return_vars; DSL uses `pl.cond()` as first statement.

- Natural syntax without iter_args is converted to SSA by ConvertToSSA pass

Each branch and loop owns a `ControlFlowBody` IR node. Its `stmts_` field always holds a flat `SeqStmts`, including for zero or one statement. The `yield_values_` expressions are evaluated after the statements and correspond positionally to `return_vars_`. Loop `iter_args_` have the same length. Constructors enforce these counts. An omitted else branch has an empty body.

The parser records the source location of `pl.yield_()` in `yield_span_`. The printer emits the yield at the end of the owning branch or loop, outside any runtime scope or split_aiv block.

### ScopeStmt Details

`ScopeStmt` is an **abstract base class** that marks a region with a specific
execution context. The five concrete subclasses below each carry only the
fields valid for their kind — invalid combinations are unrepresentable at
construction. Use `s.scope_kind` (or `s.GetScopeKind()` in C++) to recover the
kind from a `ScopeStmt`-typed reference, or `isinstance(s, InCoreScopeStmt)`
to dispatch on the concrete type.

All five share the common base fields `name_hint_: str` and `body_: StmtPtr`.
Note that `pl.at(level=Level.CORE_GROUP)` lowers to `InCoreScopeStmt`, not
`HierarchyScopeStmt` — the parser rejects `role=`
at `CORE_GROUP`. `HierarchyScopeStmt` is reserved for non-`CORE_GROUP` levels
(host, cluster, global) and is not a general replacement for in-core scopes.

```python
# with pl.at(level=Level.CORE_GROUP): y = pl.add(x, x)
in_core = ir.InCoreScopeStmt(name_hint="", body=body, span=span)

# with pl.cluster():
cluster = ir.ClusterScopeStmt(name_hint="", body=body, span=span)

# with pl.at(level=Level.HOST, role=Role.SubWorker):
hier = ir.HierarchyScopeStmt(level=ir.Level.HOST, role=ir.Role.SubWorker,
                             name_hint="", body=body, span=span)

# with pl.spmd(8):
spmd = ir.SpmdScopeStmt(core_num=ir.ConstInt(8, DataType.INDEX, span),
                        sync_start=False, name_hint="", body=body, span=span)

# for aiv_id in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):  (explicit AIV-split region)
split_aiv = ir.SplitAivScopeStmt(split=ir.SplitMode.UP_DOWN, count=2,
                                 name_hint="", body=body, span=span)

# with pl.graph("layer"): (recordable orchestration region)
graph = ir.GraphScopeStmt(name_hint="layer", body=body, span=span)

# with pl.manual_scope(): (orchestrator runtime region with manual dep mode)
runtime = ir.RuntimeScopeStmt(manual=True, name_hint="", body=body, span=span)

# for i in pl.spmd(8):                    # loop-style surface syntax
#     offset = i * 64
#     tile = pl.load(a, [offset, 0], [64, 128])
#     ...
# The parser desugars the for-loop to:
#   SpmdScopeStmt(body=InCoreScopeStmt(body=[i = tile.get_block_idx(); ...]))
# so the block index `i` is bound inside the implicit InCore region. The
# OutlineIncoreScopes + OutlineClusterScopes pair then outlines the InCore
# body into a synthetic `Function(InCore)` and the Spmd wrapper into a
# `Function(Spmd)` just like the `with`-form single-kernel case.
```

**Properties:**

- All scope statements are transparent to SSA (no iter_args/return_vars) and
  are not control flow (execute once, linearly).
- Required fields are enforced at construction: `HierarchyScopeStmt.level_`
  is non-optional; `SpmdScopeStmt.core_num_` is a non-null `ExprPtr`. The
  expression can be any integer-typed IR value — `Simplify` folds closure
  arithmetic to `ConstInt`, and codegen resolves `Var` references against
  the enclosing function scope.
- `InCoreScopeStmt` is the lowering target of
  `pl.at(level=Level.CORE_GROUP)`; the parser rejects `role=` at
  `CORE_GROUP`, so `HierarchyScopeStmt` is reserved for the other levels.
- Pass behavior:
  - `OutlineIncoreScopes` extracts `InCoreScopeStmt` into `Function(InCore)`
  - `OutlineClusterScopes` extracts `ClusterScopeStmt` into `Function(Group)`
    and standalone `SpmdScopeStmt` into `Function(Spmd)`
  - `OutlineHierarchyScopes` extracts `HierarchyScopeStmt`
  - `OutlineGraphScopes` extracts `GraphScopeStmt` into `Function(Graph)`, so the
    scope form and `@pl.jit.graph` converge before any later pass sees them
  - `SplitAivScopeStmt` is **non-outlined**: it is transparent to SSA and to the
    outliners (it survives inside an outlined `Function(InCore)` body), then is
    lowered in place by `LowerAutoVectorSplit` (pass 23), which retains the
    wrapper. `ExpandMixedKernel` (pass 24) consumes and **erases** it; subsequent
    passes and codegen see only the per-op
    `aiv_shard` / `aic_gather` / `tpush` / `tpop` markers. A PTO codegen guard
    fails loudly if a `SplitAivScopeStmt` ever survives that far.
  - `SplitAivScopeStmt` is **nestable**: built via the generic
    `BeginScope`/`EndScope`, it emits into any parent context (a `pl.range` /
    `pl.pipeline` loop or an `if`). Sibling regions may carry **different**
    `split_` modes (multi-mode); pass-23 halving is region-scoped, so each region
    halves independently. A function holding at least one region is in **manual
    mode**: the regions are authoritative for vector placement, and the
    `AivSplitValid` verifier rejects vector compute outside every region (write
    a `mode=None` region per full-width phase — see
    [LowerAutoVectorSplit](../passes/25-lower_auto_vector_split.md)). A
    top-level `for aiv_id in pl.split_aiv(...)` is wrapped by the parser in an
    enclosing `InCoreScopeStmt` (so `OutlineIncoreScopes` can outline it), i.e.
    `InCoreScopeStmt{ body: SplitAivScopeStmt{...} }`.
  - Inside `RuntimeScopeStmt(manual=true)` blocks, the parser emits a
    `Submit` node for each `pl.submit(kernel, ..., deps=[tid1, tid2])`
    call and populates its first-class `deps_` field directly from the
    user's `deps=` kwarg (each entry a `Scalar[TASK_ID]` — the producer
    TaskId returned by a prior `pl.submit(...)` or a TaskId loop iter_arg;
    a literal `None` entry is eliminated at parse time and contributes no
    `deps_` element — unlike unset `Array[N, TASK_ID]` slots, which stay
    sentinel TaskIds skipped at runtime via `is_valid()`). The `Submit` persists through
    the pipeline; the orchestration codegen reads it through the transient
    `SubmitToCallView`, which folds `Submit::deps_` into a synthesised
    `attrs["manual_dep_edges"]` entry (view-only — never materialised on an
    IR `Call`, enforced by the ManualDepsOnSubmitOnly verifier), then fills
    a fixed-size stack array and emits one
    `params.set_dependencies(arr, count)` call per task.
- `RuntimeScopeStmt` lowers to `SIMPLER_SCOPE()` for `manual=false` and
  `SIMPLER_SCOPE(ScopeMode::MANUAL)` for `manual=true`. It is created by
  `pl.manual_scope()` (manual mode) and by the orchestration codegen path
  (auto mode); it is **not** outlined into a separate function.

**Transformation:**

```python
# Before: with pl.at(level=Level.CORE_GROUP): y = pl.add(x, x); return y
# After: main_incore_0(x) -> y; main(x): y = main_incore_0(x); return y
```

**Parallel for loop (ForKind):**

```python
# for i in pl.parallel(10): ...
for_stmt = ir.ForStmt(i, start, stop, step, [], body, [], span, ir.ForKind.Parallel)
```

The `kind_` field (`ForKind` enum) distinguishes sequential (`ForKind.Sequential`, default), parallel (`ForKind.Parallel`), unroll (`ForKind.Unroll`), and pipeline (`ForKind.Pipeline`) loops. In the DSL, `pl.range()` produces sequential, `pl.parallel()` produces parallel, `pl.unroll()` produces compile-time unrolled loops, and `pl.pipeline(N, stage=F)` produces software-pipelined loops. The printer emits `pl.parallel(...)`, `pl.unroll(...)`, or `pl.pipeline(..., stage=F)` accordingly. `ForKind.Pipeline` is a transient marker — `LowerPipelineLoops` replicates the body F times and keeps the kind as a scope marker, then `CanonicalizeIOOrder` reorders the body's IO and demotes the kind back to `Sequential`.

**Requirements:**

- Number of yielded values = number of IterArgs
- Number of return_vars = number of IterArgs
- IterArgs accessible only within loop body
- Return vars accessible after loop

## Type Nodes

| Node Type | Fields | Description |
| --------- | ------ | ----------- |
| **ScalarType** | `dtype_` | Scalar type (INT64, FP32, etc.) |
| **TensorType** | `shape_`, `dtype_`, `memref_` (optional) | Multi-dimensional tensor |
| **TileType** | `shape_`, `dtype_`, `memref_` (optional), `tile_view_` (optional), `memory_space_` (optional) | Tile in unified buffer |
| **TensorArrayType** | `extent_`, `element_type_` | Ordered HOST tensor references |
| **TupleType** | `types_` | Tuple of types |
| **PipeType** | `pipe_kind_` | Hardware pipeline/barrier |
| **UnknownType** | - | Unknown or inferred type |

### MemRef - Memory Reference

Describes memory allocation metadata shared by tensors/tiles. The memory space is
stored on `TileType.memory_space_` for tiles; `TensorType` is canonically DDR.

`MemRef` is a `Var` subclass, so it is a first-class expression. A MemRef names
an allocation (`base_`) and a byte range within it (`byte_offset_`, `size_`);
aliasing is answered by `MemRef.same_allocation(a, b)` and `MemRef.may_alias(a, b)`.

| Field | Type | Description |
| ----- | ---- | ----------- |
| `base_` | VarPtr | Allocation identity — the Ptr `Var` from `tile.alloc` / `tensor.alloc`. Two MemRefs alias only if they share it. |
| `byte_offset_` | ExprPtr | Byte offset from `base_` (0 for a full alloc, a view offset otherwise) |
| `size_` | uint64_t | Size in bytes of this region |
| `is_pinned_` | bool | Author-declared allocation (`pl.MemRef("name")`), until `InitMemRef` resolves it |
| `slot_count_` | uint64_t | Equally-sized slots the declaration holds (`pl.MemRef("name", slots=N)`); 1 when `slots` is omitted |
| `slot_index_` | ExprPtr \| None | Which slot this MemRef denotes (`l0c[k]`); None until a slot is selected, and may be a runtime value |

Omitting the Python constructor's `slot` argument or passing `slot=None`
produces the same absent slot index as the C++ constructor's default.

```python
# base allocation name, byte offset within it, size in bytes
memref = ir.MemRef("mem_left_0", 0, 1024)
assert ir.MemRef.same_allocation(memref, memref)
```

> **Note:** `ir.Mem` is a short alias for `ir.MemorySpace`.

### TileView - Tile Layout

Describes tile layout and access pattern:

| Field | Type | Description |
| ----- | ---- | ----------- |
| `valid_shape` | list[ExprPtr] | Valid dimensions (empty ⇒ full shape) |
| `stride` | list[ExprPtr] | Stride per dimension |
| `start_offset` | ExprPtr | Starting offset |
| `blayout` | TileLayout | Block layout (default `row_major`) |
| `slayout` | TileLayout | Scatter layout (default `none_box`) |
| `fractal` | uint64_t | Fractal size in **bytes**, not elements (default 512) |
| `pad` | PadValue | Pad mode for out-of-`valid_shape` access (default `null`) |
| `compact` | CompactMode | Partial-tile compact mode (default `null`) |

```python
# TileView is immutable: pass every field to the constructor.
# valid_shape / stride / start_offset accept int or Expr.
tile_view = ir.TileView(valid_shape=[8, 16], stride=[1, 16], start_offset=0)

# Expr form, for symbolic dimensions
rows = ir.Var("rows", ir.ScalarType(DataType.INT64), span)
symbolic_view = ir.TileView(valid_shape=[rows, ir.ConstInt(16, DataType.INT64, span)])
```

## Function Node

```python
# def add(x, y) -> int: return x + y
params = [
    ir.Var("x", ir.ScalarType(DataType.INT64), span),
    ir.Var("y", ir.ScalarType(DataType.INT64), span)
]
return_types = [ir.ScalarType(DataType.INT64)]
body = ir.AssignStmt(result, ir.Add(params[0], params[1], DataType.INT64, span), span)

func = ir.Function("add", params, return_types, body, span)

# With function type
func_orch = ir.Function("orchestrator", params, return_types, body, span, ir.FunctionType.Orchestration)
```

| Field | Type | Description |
| ----- | ---- | ----------- |
| `name_` | string | Function name |
| `func_type_` | FunctionType | Function type (see the FunctionType table below) |
| `ir_stage_` | FunctionIRStage | Body representation: `Functional` (default) or `Buffer` |
| `params_` | list[VarPtr] | Parameter variables (DefField) |
| `param_directions_` | list[ParamDirection] | Parameter directions, same length as params_ |
| `return_types_` | list[TypePtr] | Return types |
| `body_` | StmtPtr | Function body |
| `level_` | optional[Level] | Hierarchy level (auto-derived from `func_type_` for InCore/AIC/AIV/Group/Orchestration/Graph; see below) |
| `role_` | optional[Role] | Hierarchy role (auto-derived from `func_type_` for InCore/AIC/AIV/Group/Orchestration/Graph; see below) |
| `attrs_` | list[(str, Any)] | Ordered free-form metadata, exposed as `UsualField` (participates in structural traversal) |

### Call result types

`ir.make_call_result_type(return_types, is_submit=False)` (C++:
`MakeCallResultType`) packs declared return positions without inferring types
or flattening tuple-valued results. Parser and lowering passes share it.

| Declared results | Call type | Submit type |
| ---------------- | --------- | ----------- |
| `[]` | `UnknownType` | `Tuple[TaskId]` |
| `[T]` | `T` | `Tuple[T, TaskId]` |
| `[T1, T2]` | `Tuple[T1, T2]` | `Tuple[T1, T2, TaskId]` |
| `[Tuple[T1, T2]]` | `Tuple[T1, T2]` | `Tuple[Tuple[T1, T2], TaskId]` |

TaskId belongs to the launch; packing never modifies the callee signature.
Return-type inference and symbolic shape substitution happen before packing.

### Function body representation

`FunctionIRStage` is a typed, reflected field independent of `FunctionType`,
`level`, and `role`. Python exposes it as `function.ir_stage`; both `ir.Function`
and `IRBuilder.function` accept `ir_stage=ir.FunctionIRStage.Buffer`.

- `Functional` represents Tensor/Tile value semantics and is the default for
  existing constructors and serialized functions without the field.
- `Buffer` marks the final explicit storage representation. It selects Buffer
  validation and emission even for an empty or scalar-only device kernel.
  Logical Tile operations in a marked kernel are rejected.
- The final lowering boundary applies to `InCore`, `AIC`, and `AIV` functions;
  orchestration and `Group`/`Spmd` wrappers retain their functional representation.
  The marker alone does not perform lowering or make a body valid Buffer IR.

The stage participates in structural equality/hash and binary serialization;
a malformed present serialized value is rejected. Generic mutators and
same-function rebuilds preserve it together with the other function metadata.
This preservation does not make functional optimization passes legal after the
Buffer boundary. The marker holds no buffer bindings or storage decisions.

Python printing adds `# ir_stage: Buffer` as a diagnostic comment. This is not a
DSL decorator option or a text roundtrip contract; binary serialization preserves
the stage. Functional output remains unchanged. During the staged migration,
unmarked, manually constructed Buffer kernels still use operand detection for
compatibility. This API does not enable automatic Tile-to-Buffer conversion.

### Reserved `attrs_` keys

A key that one pass writes and another reads is a contract, and spelling it as a
bare string literal at each site leaves that contract with no single point of
rename. Reserved `Function` attr keys are therefore declared once per layer:

| Layer | Declaration site |
| ----- | ---------------- |
| C++ | `include/pypto/ir/function.h` — `inline constexpr const char* kAttr...`, each with a lifecycle comment naming the writer pass, the readers, and whether the key is ever stripped |
| Python | `python/pypto/_function_attrs.py` — `..._ATTR = "..."` for the subset the DSL, backend and JIT layers touch |

`tests/lint/check_function_attr_key_parity.py` (a pre-commit hook) enforces
three things: the two declaration sites agree on every key Python declares, the
identifiers correspond (`kAttrDualAivDispatch` ↔ `DUAL_AIV_DISPATCH_ATTR`), and
no other source spells one of the keys as a bare literal at a site that reads or
writes `attrs`.

Keys on other node kinds have their own owners and are not covered by this
check: `Call` / `Submit` attrs are declared in `include/pypto/ir/expr.h`
(`kAttrCoreNum`, `kAttrDevice`, `kAttrPredicate`, `kAttrManualDepEdges`, …), and
`ForStmt` / pass-internal attrs in
`include/pypto/ir/transforms/utils/attrs.h`.

### Auto-derivation of `level_` / `role_`

For `func_type_` in {`InCore`, `AIC`, `AIV`, `Group`, `Orchestration`, `Graph`}, the
`Function` constructor auto-derives `level_` and `role_` when they are not
explicitly provided:

| `func_type_` | Derived `level_` | Derived `role_` |
| ------------ | ---------------- | --------------- |
| `Orchestration` | `CHIP` | `Orchestrator` |
| `Graph` | `CHIP` | `Orchestrator` |
| `InCore` | `CHIP_DIE` | `Worker` |
| `AIC` | `AIC` | `Worker` |
| `AIV` | `AIV` | `Worker` |
| `Group` | `CORE_GROUP` | `Worker` |

If `level_` / `role_` are explicitly supplied, they must match the derived
values — otherwise construction fails with `pypto.ValueError`. For other
function types (`Opaque`, `Spmd`), no derivation is applied and both fields
remain `nullopt` unless set by the caller. The Python printer emits the
`level=` / `role=` keywords on the `@pl.function(...)` decorator whenever they
are present.

#### Abstract (runtime-bound) SubWorkers

A HOST-level `SubWorker` runs a Python callback in a child process. The parser
captures its body verbatim as an `InlineStmt`. With mailbox, callbacks bound through
`compiled.prepare(callbacks=...)` inherit tensors placed in shared memory before
startup. Direct MPI and direct Simpler registration serialize the callback and
copy captured tensors. Pass results through writable task arguments or reopen
a shared file mapping in the callback.
Declaring the body as `...` marks the SubWorker as an **abstract, runtime-bound
callback point**.

```python
@pl.function(level=pl.Level.HOST, role=pl.Role.SubWorker)
def sample(logits: pl.Tensor[[B, V], pl.FP32]) -> pl.Tensor[[B], pl.INT32]:
    ...   # implementation supplied at runtime, NOT here
```

This sets `Function.requires_runtime_binding_ = true` (a reflected field, so it
round-trips through `.pto` serialization and the Python printer, which re-emits
the `...` body). A bare `pass` body is **not** abstract — it is a concrete
no-op SubWorker.

Consequences:

- **Codegen** emits a guard stub for the SubWorker module that raises if
  dispatched without a binding (instead of silently no-op'ing), plus a
  `sub_workers/__required__.json` manifest listing the abstract names.
- **Runtime** requires the implementation via
  `compiled.prepare(callbacks={"sample": fn})`. A missing binding raises
  `ValueError` at `prepare()` time, not at dispatch. (`sub_worker_overrides=`
  is a deprecated alias for `callbacks=`.)

### ParamDirection Enum

| Value | Description |
| ----- | ----------- |
| `In` | Read-only input parameter (default) |
| `Out` | Write-only output parameter |
| `InOut` | Read-write input/output parameter |

### FunctionType Enum

| Value | Description |
| ----- | ----------- |
| `Opaque` | Unspecified function type (default) |
| `Orchestration` | Runs on host/AICPU for control flow and dependency analysis |
| `InCore` | AICore sub-graph execution (unspecialized) |
| `AIC` | Cube core kernel (specialized InCore) |
| `AIV` | Vector core kernel (specialized InCore) |
| `Group` | Co-scheduled group of AIC + AIV kernels |
| `Spmd` | SPMD data-parallel dispatch wrapper |
| `Inline` | Whole-body substitution at every call site; eliminated by `InlineFunctions` before SSA conversion |
| `Graph` | Callable orchestration fragment, recorded and replayed by `host_build_graph` or inlined for `tensormap_and_ringbuffer` |
| `SIMT` | Void device helper invoked only by `SimtLaunchStmt`; no runtime task metadata |
| `VF` | Synchronous register device helper; Tile/Scalar parameters and Tile alias returns; no runtime task metadata |
| `CCU` | Domain-registered native communication builtin declaration; referenced by AIV requests, not an AIC/AIV task |

`IsInCoreType(type)` / `ir.is_incore_type(type)` returns `True` for `InCore`, `AIC`, and `AIV`.

`IsOrchestrationLike(type)` returns `True` for `Orchestration` and `Graph`. Both
have orchestration bodies, so a pass that processes a function *because it
orchestrates tasks* must use this rather than `== FunctionType::Orchestration`,
which silently skips Graph bodies. The exception is code that means "the single
compilation entry point" — that stays a strict comparison, since a Graph is
called by the entry and is never the entry itself.

A Graph function derives `{Level::CHIP, Role::Orchestrator}` like any other
orchestration body, so level and role alone no longer identify the entry either.

## Program Node

Container for multiple functions with deterministic ordering:

| Field | Type | Description |
| ----- | ---- | ----------- |
| `name_` | string | Program name (IgnoreField) |
| `functions_` | map[GlobalVarPtr, FunctionPtr] | Sorted map of functions |

```python
program = ir.Program([func1, func2], "my_program", span)
add_func = program.get_function("add")  # Access by name
```

Functions stored in sorted map for deterministic ordering. GlobalVar names must match function names.

## Node Summary by Category

| Category | Count | Nodes |
| -------- | ----- | ----- |
| **Base Classes** | 4 | IRNode, Expr, Stmt, Type |
| **Variables** | 2 | Var, IterArg |
| **Constants** | 3 | ConstInt, ConstFloat, ConstBool |
| **Binary Ops** | 23 | Add, Sub, Mul, FloorDiv, FloorMod, FloatDiv, Min, Max, Pow, Eq, Ne, Lt, Le, Gt, Ge, And, Or, Xor, BitAnd, BitOr, BitXor, BitShiftLeft, BitShiftRight |
| **Unary Ops** | 5 | Abs, Neg, Not, BitNot, Cast |
| **Call/Access** | 2 | Call, TupleGetItemExpr |
| **Operations** | 2 | Op, GlobalVar |
| **Statements** | 18 | SimtScopeStmt, SimtLaunchStmt, AssignStmt, IfStmt, ForStmt, WhileStmt, ReturnStmt, InCoreScopeStmt, ClusterScopeStmt, HierarchyScopeStmt, SpmdScopeStmt, SplitAivScopeStmt, GraphScopeStmt, EvalStmt, SeqStmts, BreakStmt, ContinueStmt, InlineStmt |
| **Types** | 7 | ScalarType, TensorType, TensorArrayType, TileType, TupleType, PipeType, UnknownType |
| **Functions** | 2 | Function, Program |

## Related Documentation

- [IR Overview](00-overview.md) - Core concepts and design principles
- [IR Types and Examples](02-types.md) - Type system details and examples
- [Structural Comparison](03-structural_comparison.md) - Equality and hashing
