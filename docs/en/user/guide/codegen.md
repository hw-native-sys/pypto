---
hide:
  - footer
---

# CodeGen · Code generation

The passes split addition into two jobs. One submits a task. The other reads two blocks, adds them and writes one block. CodeGen emits code for each. **Read orchestration to see who calls whom. Read the kernel to see how each element is computed.**

Insert this after `compiled = add.compile(a, b, out)` in the [addition example](../entry-points.md#pljit). List the actual files from this single-chip compilation.

```python
from pathlib import Path

root = Path(compiled.output_dir)
print(root)
for path in sorted(root.rglob("*")):
    if path.is_file():
        print(path.relative_to(root))
```

## Trace one call to the addition

1. Find the task submission in the C++ under [`orchestration/`](cg-orchestration.md). Note the kernel ID and check the two input slots and the output slot.
2. Look up that ID in [`kernel_config.py`](cg-artifacts.md#kernel_configpy) to find the function and file name. The ID is local to this program.
3. Find the implementation under [`kernels/`](cg-incore.md). For a regular tile addition, follow `pto.tload`, `pto.tadd` and `pto.tstore`. To see the text before PTOAS runs, [keep the .pto file](cg-incore.md#pto-ir-files-pto).
4. Return to the [`CompiledProgram`](cg-artifacts.md#compiledprogram). After `compiled(a, b, out)`, run `torch.testing.assert_close(out, a + b)` to check the entire output.

**Does the kernel get its arguments in the wrong order?** Compare the arguments passed by orchestration, the unpacking in the wrapper and the kernel declaration. Vector functions, SIMT and external kernels have distinct integration paths. See [extensions and calling conventions](cg-extensions.md).

## Who runs the program?

For an ordinary tile kernel on the PTO path, PyPTO emits PTO IR and the external PTOAS tool translates it to C++. When you call the compiled program, PyPTO builds or reuses binaries, assembles the program and arguments and hands them to **Simpler** for execution. Simpler has its own [repository and runtime documentation](../../dev/00-ecosystem.md). This completes the four compilation stages.

For implementation details, see the [CodeGen reference](../../dev/codegen/index.md). For troubleshooting, start with [repeated compilation](build.md#jit-cache), [chip capacity](ascend.md#memory-capacity), [compiler errors](debug.md#error-diagnosis) or [numerical discrepancies](check.md#tracking-down-numerical-errors).

---

[Previous Task dependencies and scopes](pass-deps.md) · [Architecture](../../index.md) · [Next Orchestration](cg-orchestration.md)
