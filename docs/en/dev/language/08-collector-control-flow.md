# Collector control flow

The internal `pypto.language.tracing.collector` package instruments Python
functions and delivers events to a language-specific `Frame`. Its default
`NullFrame` executes host Python. This contract describes the collector; it does
not establish that a PTO adapter accepts every collector construct.

## Predicate and value contexts

`if`, `while`, comprehension filters, conditional-expression tests, and match
guards use predicate routing. A host short circuit in `and` or `or` preserves
its truth decision, so consuming the predicate does not call the selected
operand's `__bool__` again. Staged operands still dispatch through the Frame's
logical operations.

Assignments and returns retain operand-valued `and`/`or` expressions. For example,
`return x and y` returns `x` itself when it is false. Value-producing
`not (x and y)` retains Python's additional truth test of the selected value;
`if not (x and y)` uses predicate routing.

## Source completion and language events

The collector owns source-suite completion. `Frame.return_` and staged loop
transfer callbacks own language-event emission. Emission remains at the source
transfer, preserving the evaluated value and pinned source location.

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

No internal exception represents a staged transfer. User context managers do
not receive synthetic return/break/continue exceptions.

## Native cleanup boundary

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

If an exception abandons a staged construct, its Frame cannot roll back.
Required native `finally` bodies still execute: the interpreter restores the
lexical construct boundary and uses its host event policy during cleanup.
Cleanup can replace the original exception according to Python's rules, but
suppression or a return from cleanup cannot successfully finalize the partial
trace. Resumption outside cleanup is rejected. No partial result is published.

A staged loop with an else suite remains unsupported. It is rejected when
staging activates, before a transfer could skip the else and bypass validation.
