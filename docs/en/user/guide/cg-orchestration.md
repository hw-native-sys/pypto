---
hide:
  - footer
---

# Orchestration

Open the generated `orchestration/` directory for an addition. You can find the inputs and output, but where is the instruction that adds 2 and 3? The C++ here answers three other questions. Which kernel should run? Which two buffers should it read? Where should it write the result?

Save this version of the [entry point example](../entry-points.md) in a Python file. Follow the [setup guide](../index.md) for the A2/A3 simulator and PTOAS. Start by compiling the program and printing the artifact directory and the IR after the passes.

<!-- doctest: run -->
```python
import pypto.language as pl
import torch


@pl.jit
def add(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        out[:] = pl.add(a, b)
    return out


a = torch.full((128, 128), 2.0, dtype=torch.float32)
b = torch.full_like(a, 3.0)
out = torch.zeros_like(a)
compiled = add.compile(a, b, out)
print(compiled.output_dir)
print(add.lower(a, b, out).as_python())
```

Find the function extracted from the `CORE_GROUP` region in the printed IR. Then find the call to that function. PyPTO turns the call into [orchestration code](../../dev/codegen/01-orchestration_codegen.md) and sends the function body to the [InCore code generator](cg-incore.md). Here `lower()` lets you inspect the IR. The earlier `compile()` call has already written the files. Both paths meet in `_generate_single_chip` in the [PTO backend](../../../../python/pypto/backend/pto_backend.py).

## Argument mapping

Start with the caller's tensors. The orchestration entry reads slots 0, 1 and 2 for the three tensor arguments in `compiled(a, b, out)`. It takes references to the tensors, leaving the data in the original buffers. `pl.Out` marks the destination. Returning `out` adds no fourth tensor.

To see how an intermediate result travels between calls, look at these two C++ excerpts from `test_basic_structure` in the [orchestration tests](../../../../tests/ut/codegen/test_orchestration_codegen.py). The test uses 16 × 16 tensors and performs two additions, `c = a + b` and `d = c + b`. The caller supplies `a`, `b` and `d`.

```cpp
const Tensor& ext_a = orch_args.tensor(0).ref();
const Tensor& ext_b = orch_args.tensor(1).ref();
const Tensor& ext_d = orch_args.tensor(2).ref();
```

Where is `c`? It holds a temporary result, so the orchestration allocates it with `alloc_tensors`. Distinguishing external tensors from temporary ones tells you whether to trace a buffer back to the Python call or look for its allocation inside the orchestration.

[Parameter direction inference](../../dev/ir/08-param-directions.md) explains read, write and read-write access. The [orchestration entry generator](../../../../src/codegen/orchestration/orchestration_codegen.cpp) maps external arguments to C++ variables.

## Generating submit calls

Here are the two submissions from the same test, with allocations and comments omitted.

```cpp
CoreTaskArgs params_t0;
params_t0.add_input(ext_a);
params_t0.add_input(ext_b);
params_t0.add_output(c);
rt_submit_aiv_task(0, params_t0);

CoreTaskArgs params_t1;
params_t1.add_input(c);
params_t1.add_input(ext_b);
params_t1.add_output(ext_d);
rt_submit_aiv_task(0, params_t1);
```

Both zeroes refer to the same kernel registration. The orchestration calls the vector addition kernel twice, first with `params_t0` and then with `params_t1`. The methods `add_input` and `add_output` mark reads and writes. A task that reads a value before updating it uses `add_inout`.

The first task writes `c` and the second reads it. With inputs filled with 2 and 3, expect 5 throughout `c` and 8 throughout `d`. By default, the Simpler runtime tracks these accesses and waits for the first task to finish writing before the second reads. **PyPTO generates the submit calls. They submit work to Simpler when the orchestration runs.** See [task dependencies](../tasks/00-model.md) and the [code that emits submit calls](../../../../src/codegen/orchestration/orchestration_task_dispatch.cpp).

## Orchestration C++

Return to the single 128 × 128 addition. Append this snippet to the first example to find the entry point, arguments and submit calls.

```python
for path in (compiled.output_dir / "orchestration").glob("*.cpp"):
    print(path.name)
    for line in path.read_text().splitlines():
        if any(key in line for key in ("orchestration_entry", ".tensor(", ".add_", "rt_submit_")):
            print(line.strip())
```

With the default configuration, look for `aicpu_orchestration_entry` and one `rt_submit_aiv_task`. This example writes directly to `out` and needs no temporary `c` for a second addition. Generated variable names can vary. Trace the reference from `.tensor(2)` and check that it reaches `add_output`.

If the task reads or writes the wrong tensors, first check the argument order and the `pl.Out` annotation. Then [look up the registration](cg-artifacts.md#kernel_configpy) by the number in the submit call. For the arithmetic, open `kernels/`. Compare the complete entry with the [orchestration code generation reference](../../dev/codegen/01-orchestration_codegen.md) and [GenerateOrchestration](../../../../src/codegen/orchestration/orchestration_codegen.cpp).

---

[Previous CodeGen · Code generation](codegen.md) · [Architecture](../../index.md) · [Next InCore computation](cg-incore.md)
