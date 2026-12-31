# Collector control flow

The internal `pypto.language.tracing.collector` package instruments Python
functions and delivers events to a language-specific `Frame`. Its default
`NullFrame` executes host Python. This contract describes the collector; it does
not establish that a PTO adapter accepts every collector construct.

Preparation accepts indented function excerpts without removing whitespace
inside literals, including multiline strings, bytes, and f-strings. Source
events retain the original excerpt's columns and original file line numbers.

When `instrument` decorates an instance method, instance access binds the receiver
and class access leaves it explicit. Inherited methods use the same binding rule.
Each bound call still acquires its Sema and creates a fresh interpreter; attribute
lookup alone does neither. An outer `staticmethod` retains its normal nonbinding
behavior.

## Preparation caches

Function-body lookup and source compilation each keep at most 1,024 entries in
independent least-recently-used caches. Repeated preparation can reuse compiled
code; an evicted entry is prepared again when needed. Existing instrumented
functions remain usable after eviction. This bounds cache entries, not total
process memory or the size of an individual source body.

The caches retain source/code identity and compiled code, never runtime globals,
default values, closure cells, or Sema instances. Each `instrument()` preparation
binds the current globals and defaults; closure cells remain live, and each call
creates its own interpreter and acquires its Sema.

## Predicate and value contexts

`if`, `while`, comprehension filters, conditional-expression tests, and match
guards use predicate routing. A host short circuit in `and` or `or` preserves
its truth decision, so consuming the predicate does not call the selected
operand's `__bool__` again. Staged operands still dispatch through the Frame's
logical operations.

In the kernel's scope, `a if p else b` requires a host predicate. A staged
predicate is rejected before Python truth-tests it or evaluates either arm;
use an `if` statement for staged control flow. This rejection invalidates the
trace even if a host context manager suppresses the error. Host predicates are
truth-tested once, with lazy arms and ordinary assignment-expression bindings.
Nested helper/class bodies, lambdas, and comprehension bodies retain native
conditional selection; staged ternaries in those scopes are outside this
collector boundary. Native-only helpers and generators that do not access
kernel bindings may still execute their conditional expressions after the
producing invocation closes.

Assignments and returns retain operand-valued `and`/`or` expressions. For example,
`return x and y` returns `x` itself when it is false. Value-producing
`not (x and y)` retains Python's additional truth test of the selected value;
`if not (x and y)` uses predicate routing.

Chains such as `a < b < c` in the kernel's scope use the same predicate/value
routing. They evaluate operands from left to right, reuse each middle operand,
and skip later operands after a host short circuit.

Nested helper bodies, class bodies, lambdas, and comprehension bodies retain
native comparison execution. Their bindings belong to Python; staged comparison
chains in those scopes are outside this collector boundary.

Eager list, set, and dict comprehension filters evaluated by the kernel also
require host predicates, including nested eager comprehensions. Kernel match
guards have the same restriction. Comprehensions inside native helpers,
lambdas, or deferred generator bodies retain native execution; a filtered
comprehension alone does not make those values depend on the closed interpreter.
Their existing lexical binding and generator-lifetime checks still apply.

## Native lexical bindings

Comprehension assignment targets retain native local binders. Reads in attribute
and subscript targets use the current enclosing kernel bindings, including
rebound bases and indices, just like ordinary assignment targets.

Valueless local annotations leave names unbound. Attribute and subscript
annotations still evaluate their target base and indices in Python order,
including side effects and exceptions, without reading or writing the final
target. Function-local annotation expressions remain unevaluated.

Kernel locals live in the interpreter. Direct `locals()`, zero-argument `vars()`,
and zero-argument `dir()` calls in the kernel body are rejected during preparation
because Python's native local namespace does not contain those bindings.
`vars(obj)` and `dir(obj)` remain supported, as does native local reflection in
host-only nested helpers that do not capture kernel locals.

Nested helpers retain Python's lexical binding ownership. A `nonlocal` declaration
may update the nearest enclosing native function cell, including through other
helpers or class bodies. Class namespaces and names declared `global` do not
create function cells. A `nonlocal` targeting a kernel-owned instrumented local
remains unsupported and is rejected during preparation.

On Python 3.12+, generic function and class type parameters shadow kernel names
in their bodies, annotations, bounds, and class bases. Function defaults and
decorators retain their enclosing evaluation scope; future annotations retain
their original strings. Methods close over generic class type parameters while
skipping the class namespace, following native Python lookup.

## Expression-statement effects

The Frame processes an expression-statement value and returns its
`StatementDisposition`. `ANNOTATION_ONLY` leaves the prologue state unchanged;
`STATEMENT` and legacy `None` count an ordinary source event. Host calls count
even when they emit no IR. An annotation-only effect never resets an already
recorded statement.

The interpreter preserves the original value and never inspects its
`annotation_state` attribute. Frames migrating from that convention must
explicitly classify their accepted metadata effects. Marker dispatch,
prologue validation, and pending-result diagnostics remain Frame-owned;
returning `ANNOTATION_ONLY` does not waive those checks. A failed handler
propagates its exception before statement accounting changes.

## Source completion and language events

The collector owns source-suite completion. `Frame.return_` and staged loop
transfer callbacks own language-event emission. Emission remains at the source
transfer, preserving the evaluated value and pinned source location.

A return event must not overwrite a kernel local such as `__return__`: an
alternate staged branch or native cleanup can still read that binding.

After a staged `return`, `break`, or `continue`, generated suite guards skip
remaining source statements, including their argument evaluation and host side
effects. They do not skip construct closing or staged branch switching:

- Each staged `if` collects its alternative with fresh completion state.
- Only reachable branches contribute locals to a join. The joined path is
  complete only when both branches terminate; a missing else remains live.
- A real staged loop consumes completion after its representative iteration.
  Following code remains reachable because the runtime loop may be empty.
- A loop-shaped construct that declares `TransferTargetAction.CROSS` is a scope,
  not a loop target, and does not consume completion.
- Host loops stop fetching values when a staged return completes their source
  path. Ordinary host transfers retain native Python unwind behavior.

A staged conditional `break` or `continue` targeting a host Python loop is
unsupported: a native transfer would skip collection of the unknown alternative,
and the host loop has no staged transfer callback. The collector rejects it;
use a staged target loop or a concrete host predicate.

A real staged loop also joins host bindings against the possible zero-iteration
path. Reading a host value first bound or changed in its representative body
after the loop is rejected, rather than silently using that iteration's literal.
Bindings on staged `break` and `continue` paths participate in this loop join,
even though those paths do not reach the following statements inside the body.
Bindings on `return` paths do not rejoin the loop.
An unchanged host literal, unused body scratch, or an unconditional binding
after the loop remains legal. Nested loops and branches preserve this ownership;
scope-like `CROSS` constructs do not introduce a zero-iteration path. A close
awaiting explicit result bindings discards its body locals. This collector
check concerns post-loop reads; language adapters still own loop-carried value
validation inside the body.

`Interpreter.host_carried(name)` gives a language Frame the host-binding
snapshot from activation of the innermost real staged loop, before its body
runs. A lazily staged while captures this after its host iterations. Body-local
scratch is excluded; host loops and scope-like `CROSS` constructs preserve the
enclosing staged loop's carry boundary. The query reports ownership only;
the Frame decides whether to reject a write or lower it as a staged value.

No internal exception represents a staged transfer. User context managers do
not receive synthetic return/break/continue exceptions.

## Native cleanup boundary

Host `with` uses Python's native context-manager protocol: special methods are
looked up on the type and bound to the instance, and the exit method is captured
before entry. Instance-only methods do not provide this protocol. Entry failure
does not call exit; successful entry receives exactly one exit, with Python's
exception replacement and suppression rules. Frame-created staged constructs
retain their separate entry and closing hooks.

A staged transfer that would cross a host `with` or a pending `try/finally`
is explicitly unsupported and rejected before the language transfer event.
A transfer to a loop *inside* such a scope does not cross that cleanup owner
and remains supported. Staged construct closing is a separate protocol and
is not classified as native cleanup.

Supporting transfers through native cleanup requires a language-owned
capture/emit contract: evaluate and preserve a return value at the source,
execute cleanup, then emit the transfer at its original source location.
Delaying today's `Frame.return_` is insufficient because cleanup can rebind
non-SSA variables or mutate values that the Frame has not yet converted.
The collector does not attempt to freeze arbitrary language values.

If an exception abandons a staged construct or a `Frame.bind` or
`Frame.expression_statement` callback fails,
its Frame cannot roll back. Binding failures invalidate the trace even outside
staged control flow or when a host manager suppresses them inside a staged region.
Required native `finally` bodies still execute: the interpreter restores the
lexical construct boundary and uses its host event policy during cleanup.
Cleanup can replace the original exception according to Python's rules, but
suppression or a return from cleanup cannot successfully finalize the partial
trace. Resumption outside cleanup is rejected. No partial result is published.

A staged loop with an else suite remains unsupported. It is rejected when
staging activates, before a transfer could skip the else and bypass validation.

## Declaration-driven PTO collection

`pypto.language.tracing.entry` combines immutable `Param`/`Decl` descriptions
with a prepared `TracedCallable` body. `entry.annotation.derive` derives the
declaration and a flat invocation recipe from Python annotations. The existing
`pl.function` and `pl.program` decorators continue to use the parser.

`TracedCallable.from_callable` prepares instrumentation once, then `invoke`
creates fresh parameter variables, interpreter, frame, and IR for every call.
Globals, closure cells, and callable defaults remain live. `from_string` requires
an explicit environment and rejects definition-time defaults. Direct `Param`
placeholders in the recipe resolve by declaration-owned identity; containers
are host values and are not traversed. An escaping exception restores the
previous active frame, and no partial function is returned.

Named parameter storage is interned once per function across both declaration
and annotation entry paths. Local `MemRef` declarations register their names
without becoming runtime data values or mutating host objects. A staged integer
slot index remains an IR expression.

This layer collects IR; it does not compile, cache executables, or dispatch
runtime arguments. Explicit return types are attached to the collected function;
full argument and return-contract enforcement belongs to the subsequent binding
layer.
