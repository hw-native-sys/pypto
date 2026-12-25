# IR

In the [addition example](../../user/02-quickstart.md), the `CORE_GROUP` block contains `out[:] = pl.add(a, b)`.
The parser builds an intermediate representation (IR) called `ir.Program` that records the block, the shapes and types of `a` and `b`, and where to write the sum.
Use `print(add.specialize(A, B, out).as_python())` to see the program before the [compiler passes](../passes/index.md) transform it.

| Page | What it covers |
| ---- | -------------- |
| [Overview](00-overview.md) | The compilation pipeline from Python DSL to generated kernels, and where the IR sits in it |
| [Node Hierarchy](01-hierarchy.md) | Complete reference of every IR node type, organized by category |
| [Types and Examples](02-types.md) | The type system with practical usage examples |
| [Structural Comparison](03-structural_comparison.md) | Comparing IR nodes by structure rather than pointer identity |
| [Serialization](04-serialization.md) | MessagePack-based `.pto` serialization |
| [Operator System](05-operators.md) | Type-safe operator definitions with automatic type deduction |
| [Tensor and Tile Operators](05-tensor-tile-ops.md) | Data-operator APIs, gather forms, valid regions, and tile layouts |
| [IR Builder](06-builder.md) | Constructing IR incrementally — context managers in Python, Begin/End in C++ |
| [IR Parser](07-parser.md) | Converting Python DSL to IR via `@pl.function` / `@pl.program`, and the SSA properties it enforces |
| [Parameter Directions](08-param-directions.md) | How `In`/`Out`/`InOut` is inferred — the registry declaration every stage reads, and the four passes that build on it |
| [Multi-Output Operators](09-multi_output_ops.md) | Operators that produce several values: `TupleType` results, why destinations never become arguments, and what the registry enforces |
| [Operator Effects](10-operator-effects.md) | Functional argument access, write channels, and core placement/replication contracts |
| [Scalar SIMT IR](11-simt.md) | Void helpers, explicit launch results, scalar GM/UB access, and derived resources |
| [Intra-Block Synchronization](12-intra-block-sync.md) | AIC/AIV event synchronization within one execution block, ordering, placement, and event resources |

## See Also

- [Passes](../passes/index.md) — the transformations that run over this IR.
- [Python IR Syntax Specification](../language/00-python_syntax.md) — the surface syntax the parser accepts.
- [IR Verifier](../passes/99-verifier.md) — the property verifiers that check IR legality between passes.
