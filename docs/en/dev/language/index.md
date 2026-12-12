# Language

The Python DSL as the compiler sees it.

| Page | What it covers |
| ---- | -------------- |
| [Python IR Syntax Specification](00-python_syntax.md) | Module structure, type system, expressions — the entry point to the spec |
| [Statements and Control Flow](01-statements.md) | Assignment, if/for/while, scope context managers, yield, compile-time directives, SSA phi nodes |
| [Manual Dependency Primitives](02-manual_dependencies.md) | `pl.manual_scope`, explicit `deps=` edges, dispatch predicates, array-carry fences |
| [Functions and Program Structure](03-functions.md) | Function types, parameter directions, cross-module reuse, printing IR |
| [Integrating Hand-Written C++ Kernels](04-external-kernels.md) | Calling an existing hand-written C++ InCore kernel from a PyPTO program |
| [GM Cache-Access Policy and L2 Hints](05-cache-policy.md) | Scope declarations and per-transfer `cache=` controls: unified `CachePolicy` for A2/A3 runtime aliases and A5 modes |

## See Also

- [IR Parser](../ir/07-parser.md) — how this syntax becomes IR.
- [Language Guide](../../user/language/index.md) — the same language from a user's perspective.

- [Register operations](06-register-operations.md): P0 schemas, implicit captures,
  region ownership and Builder construction (VF backend emission requires PR3).

- [Internal external-kernel contract](07-external-kernel-contract.md): v1 interfaces and IR semantic prototypes.

- [Collector control flow](08-collector-control-flow.md): predicate routing, source completion, and native cleanup boundaries.

## Staged-value contract

`language.facade` defines the closed vocabulary of existing DSL wrappers.
`language.protocol` defines structural trace hooks and an explicit `TraceContext`
that delegates emission to the existing IR builder and frame-owned binding state.
These are internal dependency contracts for the tracing frontend; importing them
does not enable a tracing entry point or change AST parsing.

Value recognition accepts facade instances and objects with `__trace_iter__` or
`__trace_enter__` hooks. Annotation recognition accepts facade instances, the
`ir.RegType` produced by `pl.Reg[...]`, and bare classes for parameterless facade
kinds; objects recognized only through trace hooks are not annotations.
This classification does not infer or convert IR types, and recognizing an
annotation does not make it a runtime operand. The
current `Tuple` facade remains annotation-only until runtime tuple support lands.

The concrete tracing frame and consumers arrive separately. Its static frame type
is temporarily opaque (`Any`); the protocol's runtime delegation contract is
explicit, while conformance checking against a concrete frame remains deferred.
