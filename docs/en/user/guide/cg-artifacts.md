---
hide:
  - footer
---

# Compilation artifacts

In the [orchestration code](cg-orchestration.md), which file does the `0` in `rt_submit_aiv_task(0, params_t0)` select? Can a new Python process find it again? Look at the kernel registrations to answer the first question and the saved program metadata to answer the second.

Use [`Add128` from the entry point guide](../entry-points.md#plprogram). Run a full build with `compiled = ir.compile(Add128)` and keep the three lines that create `a`, `b` and `out`. The following steps cover a single chip with one orchestration entry. For multiple chips, see [distributed execution](../distributed/03-execution.md).

## kernel_config.py

Read the actual directory from the program. Compiling the same function twice can produce different paths.

```python
root = compiled.output_dir
print(root)
for name in ("orchestration", "kernels", "kernel_config.py", "compiled_meta.json"):
    print(name, (root / name).exists())

config_text = (root / "kernel_config.py").read_text()
for line in config_text.splitlines():
    if any(key in line for key in ("function_name", "signature", "func_id")):
        print(line.strip())
```

All four entries should exist for this build. Check these three fields in `kernel_config.py`.

| Field | How to read it |
| ----- | -------------- |
| `ORCHESTRATION` | `source` points to the orchestration C++. The `function_name` entry symbol is `aicpu_orchestration_entry` here. |
| `KERNELS` | Find the record whose `func_id` matches the submit call. For `core_type` equal to `aiv`, `source` points to the vector kernel source. |
| `RUNTIME_CONFIG` | `runtime` identifies the Simpler runtime interface used by the generated orchestration. |

This addition reads `a` and `b` and writes `out`. Compare those argument positions with `_D.IN` and `_D.OUT` in the `signature`. A kernel's `signature` lists only tensor directions. In the [addition with a scalar](../../../../examples/orchestration/02_vector_dag.py), the scalar travels separately, so the number of Python arguments can exceed the length of the signature.

Several submissions can use the same `func_id`, and several registrations can refer to the same source file. To trace a call, match the ID first, then open that record's `source`. See the [kernel wrapper reference](../../dev/codegen/02-kernel_wrapper.md) and [`_generate_config_file`](../../../../python/pypto/backend/pto_backend.py).

**Found only `kernels/aiv/*.pto` and no `kernel_config.py`?** Skipping PTOAS has this effect for this ordinary tile example. Check the [PTOAS installation](../index.md) and run a full build. Copying a registration table from another build can leave IDs pointing at the wrong files.

## CompiledProgram

PyPTO returns a Python object, `compiled`, that knows the artifact directory, the expected arguments and the output positions. Replace the execution part of the original example, starting with `compiled(a, b, out)`, with this snippet.

```python
from pypto.ir import CompiledProgram

print(compiled.param_names)     # ['a', 'b', 'out']
print(compiled.output_indices)  # [2]

compiled(a, b, out)
torch.testing.assert_close(out, a + b)
print(out[0, 0].item())         # 5.0

restored = CompiledProgram.from_dir(compiled.output_dir)
a.fill_(7.0)
out.zero_()
restored(a, b, out)
torch.testing.assert_close(out, a + b)
print(out[0, 0].item())         # 10.0
```

The zero-based index `[2]` identifies the third argument, `out`. Since you supplied the output tensor, read the result directly from it. Clearing the output before the second run rules out a stale result. `from_dir` reads the information needed to call the program from `compiled_meta.json`. Even in a new process, you can use that directory with fresh inputs without parsing `Add128` again.

**Restoring a program and building binaries are separate steps.** On invocation, PyPTO builds or reuses the kernel and orchestration binaries, assembles a `ChipCallable` and hands it to Simpler for registration and execution. If `compiled_meta.json` is missing, check that the path points to the complete single-entry directory. If restoration succeeds but a C++ file is missing, follow the `source` paths above to check which files traveled with the directory.

See [running a compiled program](../execution/01-run.md), [the implementation of `CompiledProgram.from_dir`](../../../../python/pypto/ir/compiled_program.py), [binary assembly and dispatch](../../../../python/pypto/runtime/device_runner.py) and [directory restoration tests](../../../../tests/ut/ir/test_compiled_program.py).

---

[Previous InCore computation](cg-incore.md) · [Architecture](../../index.md) · [Next Extensions and calling conventions](cg-extensions.md)
