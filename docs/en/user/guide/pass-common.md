---
hide:
  - footer
---

# Pass manager

The [addition example](../entry-points.md) has just one line inside the core group, `out[:] = pl.add(a, b)`. By the time PyPTO generates code, a separate kernel loads the inputs and stores the result. **Which step put those operations there?**

Each compiler step that rewrites the intermediate representation (IR) is called a pass. The pass manager puts these steps in order. To see where an operation came from, find the first IR snapshot that contains it and compare that snapshot with the preceding one.

In the `@pl.jit` version of the example, replace the compile call after creating `a`, `b` and `out` with the following lines. They save a snapshot after each pass and list three files to look at first.

```python
from pathlib import Path

from pypto.runtime import RunConfig

compiled = add.compile(a, b, out, config=RunConfig(dump_passes=True))
snapshots = Path(compiled.output_dir) / "passes_dump"
for name in ("frontend", "OutlineIncoreScopes", "ConvertTensorToTileOps"):
    print(*sorted(snapshots.glob(f"*_{name}.py")))
```

Start with `00_frontend.py` and find the scope containing the addition. After `OutlineIncoreScopes`, look for the addition in a new function. After `ConvertTensorToTileOps`, look for two loads, one add and a store. To isolate the effect of a single pass, compare its file with **the one numbered immediately before it**.

For just the endpoints, print `add.specialize(a, b, out).as_python()` and `add.lower(a, b, out).as_python()`. The latter stops after the passes, before code generation. Use `compile` as above for intermediate files. The [pass manager](../../dev/passes/00-pass_manager.md) combines [common steps](../../../../python/pypto/ir/pass_manager.py) with [steps supplied by the Ascend backend](../../../../src/backend/ascend/ascend_lowering_passes.cpp). Some steps depend on the configuration, so look up snapshots by name.

## Inlining

The [cross-function example](../../../../examples/basics/07_cross_function_calls.py) splits `(a + 1) * 2` into two helpers marked `@pl.jit.inline`. Use the same compilation settings with `main_kernel(a, c)` and compare the snapshots around `InlineFunctions`. This sketch omits tensor declarations and individual transfers.

```text
Before
    intermediate = add_helper(a, intermediate)
    c = mul_helper(intermediate, c)

After
    CORE_GROUP 1    intermediate ← a + 1
    CORE_GROUP 2    c ← intermediate * 2
```

The compiler copies each helper body into its call site and substitutes the arguments passed there. Later passes can now see the two compute regions directly. **The calls disappear, but the regions remain separate.** To count tasks, look at how many times the orchestration code submits work later on.

To call a reusable kernel from several places, use `@pl.jit.incore`. This pass leaves it in place. The original addition has no inline helpers, so its snapshots may be identical. See [InlineFunctions](../../dev/passes/02-inline_functions.md) and the [inlining tests](../../../../tests/ut/ir/transforms/test_inline_functions.py) for more cases.

## SSA form

When a name refers to two successive values, which one does the next operation read? Here are the computations and expected rewrite from `test_single_reassignment` in the [reassignment tests](../../../../tests/ut/ir/transforms/test_convert_to_ssa_pass.py).

```python
# Before
result = pl.add(x, 1.0)
result = pl.add(result, 2.0)

# After
result_0 = pl.add(x, 1.0)
result_1 = pl.add(result_0, 2.0)
```

If one element of `x` is 2, the second addition reads 3 from the first and produces 5. Giving each result a separate name makes that relationship explicit. Each name has one definition, a property called **static single assignment (SSA)**. Printed suffixes may differ from those in the test.

In the `ConvertToSSA` snapshot, start at the final operation and follow each input back to its definition. For an accumulation loop, also find the initial value and the result passed to the next iteration. Code already in SSA form may look unchanged. The number of names alone tells you little about the number of buffers. See [ConvertToSSA](../../dev/passes/05-convert_to_ssa.md) for loops and branches.

---

[Previous Passes](passes.md) · [Architecture](../../index.md) · [Next Outlining and lowering](pass-lowering.md)
