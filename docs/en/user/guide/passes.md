---
hide:
  - footer
---

# Passes

The [first chapter](../entry-points.md) used a single line for addition. Why does it turn into a separate kernel with loads and a store? Between the entry point and code generation, the compiler processes the program in steps called passes. Some split functions, some express work in terms the hardware supports, and others reduce storage needs or waiting time.

## Compare two versions of the same program

In the `@pl.jit` example, prepare `a`, `b` and `out` and temporarily replace compilation and execution with this code.

```python
before = add.specialize(a, b, out)
after = add.lower(a, b, out)
for program in (before, after):
    print([fn.name for fn in program.functions.values()])
    print(program.as_python())
```

Find the addition inside a core group in the first printout. In the second, follow the call from the orchestration entry into a kernel and find the reads, computation and write. This sketch keeps only the data flow.

```text
CORE_GROUP     out[:] = add(a, b)
                       ↓
Orchestration  submit kernel(a, b, out)
InCore         load a ─┐
                       ├─ add ── store out
               load b ─┘
```

The second version spells out how data enters and leaves the kernel. More lines of IR alone tell you little about speed. Use [pass snapshots](pass-common.md) to locate the step that introduced an operation. Look for names because the backend and options affect the sequence.

## Choose a pass to investigate

| Observation | Start here |
| ----------- | ---------- |
| A helper disappeared or a variable gained several versions | [Inlining and SSA](pass-common.md) |
| Addition moved to a new function or a matrix multiplication became several operations | [Outlining, tensor to tile conversion and matmul tiling](pass-lowering.md) |
| A layout conversion appeared or a kernel split into matrix and vector parts | [Layout, mixed kernels and pipelining](pass-layout.md) |
| Two tiles share an address or on-chip capacity runs out | [Memory planning, reuse and allocation](pass-memory.md) |
| A task has to wait or an operation gained a destination buffer argument | [Dependencies, scopes and Buffer IR](pass-deps.md) |

`lower` returns a program that has already passed through the pipeline. Use the original `add.compile(a, b, out)` to generate files. See the [pass reference](../../dev/passes/index.md) for prerequisites and the [pass manager](../../../../python/pypto/ir/pass_manager.py) for the pipeline.

---

[Previous IR comparison](ir-compare.md) · [Architecture](../../index.md) · [Next Pass manager](pass-common.md)
