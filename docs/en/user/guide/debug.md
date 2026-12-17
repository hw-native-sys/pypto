---
hide:
  - footer
---

# Compiler debugging and analysis

[The same addition](../entry-points.md) can raise three different questions. Where should you look when compilation fails? Why does compilation take so long? How did one line of addition turn into several operations?

Use the `@pl.jit` version of `add` below. Keep the lines that create `a`, `b` and `out`. Replace the compilation line separately for timing and for snapshots so the cost of writing dozens of files stays out of the timing report.

## Error diagnosis

If a message mentions `Misplaced tensor op` and `Orchestration`, check the indentation of the addition in `add`. The first function body fragment below deliberately puts the computation in the orchestration entry.

```python
# Wrong placement
out[:] = pl.add(a, b)

# Inside a core group
with pl.at(level=pl.Level.CORE_GROUP):
    out[:] = pl.add(a, b)
```

The orchestration function submits tasks. A kernel performs the element-wise addition. The second fragment marks the compute region so the compiler can [extract it into a kernel](pass-lowering.md).

**Why might `add.lower(a, b, out)` return IR while `add.compile(a, b, out)` fails?** `lower` stops before code generation. This check lives in the [orchestration code generator](../../../../src/codegen/orchestration/orchestration_tensor_codegen.cpp). After the fix, repeat `compile`, call `compiled(a, b, out)` and verify with `torch.testing.assert_close(out, a + b)`. For other errors, start with the function, operation and source line in the exception. See the [debugging guide](../tools/00-debugging.md).

## Compile time

If the wait happens at `add.compile(...)`, time that step separately. The following lines ask PyPTO to report the time spent in each compilation stage.

```python
from pathlib import Path

from pypto.runtime import RunConfig

compiled = add.compile(a, b, out, config=RunConfig(compile_profiling=True))
report = Path(compiled.output_dir) / "report" / "pipeline_profile.txt"
print(report.read_text(encoding="utf-8"))
```

Compare `passes` and `codegen` first. If `passes` dominates, look for its slowest transformation. If `codegen` dominates, check the time spent generating kernels and orchestration code. Each parent already includes its indented children, so avoid adding them twice. For scripted comparisons, use `pipeline_profile.json` in the same directory.

[Compile profiling](../../dev/01-compile-profiling.md) makes the JIT [bypass its cache](../../../../python/pypto/runtime/jit_cache.py) to record an actual compilation. To measure execution of a reused program, look at the [task timeline](../performance/00-swimlane.md) for `compiled(...)`.

## Pass dump

To find out where the loads and stores around `pl.add` came from, save the IR after each pass. JIT compilation leaves snapshots off by default. The `EXPLICIT` setting below also prints tile layouts.

```python
from pypto.ir import PassDumpLevel
from pypto.runtime import RunConfig

compiled = add.compile(a, b, out, config=RunConfig(dump_passes=PassDumpLevel.EXPLICIT))
print(compiled.output_dir)
```

Open `passes_dump/` inside the printed directory. Find the tensor addition in `00_frontend.py`, then locate the snapshot ending in `_after_ConvertTensorToTileOps.py`. Compare it with the preceding numbered file to check both input ranges and the destination of the store.

For operator changes alone, the concise output from `dump_passes=True` is easier to read. Keep any matching `.msgpack` file. A `.py` snapshot containing Buffer IR is for inspection, with the complete program saved in the binary file. See [compilation outputs](../execution/00-compile.md) and the [snapshot writer](../../../../python/pypto/ir/pass_manager.py).

## IR trace

Comparing two files works well when you know which pass to inspect. If you only know that the result changed, compare the entire directory at once. In a terminal, enter the output directory printed above and run the following command.

```bash
python -m pypto.tools.ir_trace passes_dump -o ir_trace.html
```

Open `ir_trace.html` in a browser. Select `OutlineIncoreScopes` to see which function now contains the addition. Next select `ConvertTensorToTileOps` and choose that kernel in the `Function` menu. You can now focus on the few lines where the tensor operation becomes tile loads, arithmetic and a store.

If a pass seems to be missing, turn on the `No-op` filter to check whether it ran without changing the text. If the tool reports a missing index, check for deleted snapshots or an accidental selection of PTOAS's separate `ptoas_passes/` directory. The tool needs consecutive snapshots from one PyPTO compilation. See the [IR trace guide](../tools/03-ir-trace.md) and [snapshot reader](../../../../python/pypto/tools/ir_trace/discovery.py).

---

[Previous Ascend backend](ascend.md) · [Architecture](../../index.md) · [Next Memory layout](check.md)
