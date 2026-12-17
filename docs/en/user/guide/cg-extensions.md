---
hide:
  - footer
---

# Extensions and calling conventions

The [128 × 128 addition](../entry-points.md) needs only `pl.add`. When should you write more code? Start with what you need to control.

| Goal | Entry point | What to inspect |
| ---- | ----------- | --------------- |
| Choose the vector width and the elements to write | [Vector functions](#vector-functions-vf) | Register operations and masks in `vpto/` |
| Compute indices and check bounds per thread | [SIMT](#simt-lowering) | The `simt` helper in `manifest.json` |
| Reuse tuned C++ code | [External kernels](#external-kernels) | The source path registered in `kernel_config.py` |

The first two approaches add helpers inside a kernel. Orchestration submits the enclosing kernel. The helpers have no independent tasks. These sections cover native execution on Ascend A5. Neither the A2/A3 simulator nor `a5sim` can execute the device objects discussed here. See [`validate_target`](../../../../python/pypto/runtime/_vpto.py).

## Vector functions (VF)

Change the addition to `(x + y) * y`. The multiplication is the only consumer of the sum, so you can keep it in a vector register. The [register example](../../../../examples/a5/01_register_add_mul.py) reshapes three tiles into one-dimensional views of 1,024 elements before entering this region.

```python
with pl.reg_scope():
    for chunk in pl.hardware_loop(16):
        x = pl.reg.load(a, offset=chunk * 64, lanes=64)
        y = pl.reg.load(b, offset=chunk * 64, lanes=64)
        summed = pl.reg.add(x, y)
        product = pl.reg.mul(summed, y)
        mask = pl.reg.full_mask(lanes=64)
        _stored = pl.reg.store(c, offset=chunk * 64, value=product, mask=mask)
```

Each iteration reads 64 FP32 elements. Iteration 0 covers elements 0–63 and iteration 15 covers 960–1023. The chunks fit exactly, so a full mask writes all 64 results. With `x` equal to 2 and `y` equal to 3, expect 15. If only 65 elements are valid, the second iteration should write one element. The [addition with a valid length](../../../../examples/a5/07_vf_emitc_vpto.py) constructs a mask from `index < n`.

The first script only generates code. With the A5 toolchain installed, run `python examples/a5/01_register_add_mul.py --save-kernels-dir build/reg-add-mul` from the repository root. The compiler extracts a vector function (VF) from `pl.reg_scope()`. In `vpto/<kernel>/manifest.json`, find the record with `kind` equal to `vf`, follow its `source` to the helper and check the enclosing kernel's `vpto_sources` in `kernel_config.py`. The message `codegen only` confirms code generation. Numerical verification is still a separate step.

[Register scopes](../language/07-reg-scope.md) cover the vector operations. The [VF integration guide](../../dev/codegen/03-vpto-vf-integration.md) and [VF generator](../../../../src/codegen/pto/vf_codegen.cpp) show how PyPTO separates the helper and how PTOAS produces a device object.

## SIMT lowering

The [strided copy example](../../../../examples/a5/04_simt_strided_copy.py) copies between two views with different row pitches. Each thread has its own index. This excerpt from `pl.simt_scope` omits the coordinate queries and diagnostic tags.

```python
linear = x + nx * (y + ny * z)
threads = nx * ny * nz
for i in pl.range(linear, valid, threads):
    row = i // 256
    col = i % 256
    value = pl.simt.load(src, (row, col))
    pl.simt.store(dst, (row, col), value)
```

The default block has `8 × 4 × 8` threads, or 256 in total. With `valid = 257`, thread 0 copies positions 0 and 256, the first column of rows 0 and 1. Thread 1 only copies position 1. Use this example to check the loop bounds if the last element goes missing.

The compiler extracts the body into a `FunctionType.SIMT` function and leaves a `SimtLaunchStmt` at the original location. Look for a helper with `kind` equal to `simt`. If only the first row is correct, distinguish the logical width of 256 in the formula from the actual distance between rows. The full example uses a source tensor with 288 columns per row and a destination tensor with 320.

See [SIMT scopes](../language/08-simt-scope.md), [supported lowering patterns](../../dev/codegen/05-simt-lowering.md) and the [SIMT code generator](../../../../src/codegen/pto/simt_codegen.cpp).

## External kernels

Suppose you already have an AIV kernel in `kernels/add.cpp` for the 128 × 128 addition, exporting the `kernel_entry` described below. This example shows only the Python integration and requires the actual C++ file. Relative paths start at the Python file that declares the kernel.

```python
import pypto.language as pl


@pl.jit.extern(core_type="aiv", source="kernels/add.cpp")
def add_cpp(
    a: pl.Tensor[[128, 128], pl.FP32],
    b: pl.Tensor[[128, 128], pl.FP32],
    out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
) -> pl.Tensor[[128, 128], pl.FP32]: ...


@pl.jit
def add(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    out = add_cpp(a, b, out)
    return out
```

The `...` body declares a signature. PyPTO generates the orchestration for `add` and uses the existing file for the kernel. Open `kernel_config.py`, check that the record has `external` set to `True` and follow `source` back to the original file. Referencing it in place preserves relative `#include` paths. If headers disappear after moving to another machine, check the source tree and `include_dirs`.

The [hand-written kernel guide](../../dev/language/04-external-kernels.md) also covers `@pl.program`. See the [JIT decorator](../../../../python/pypto/jit/decorator.py) for path resolution and [external kernel tests](../../../../tests/ut/codegen/test_external_kernel.py) for source references. For other DSLs, see the [external kernel contract](../../dev/language/07-external-kernel-contract.md).

## Kernel ABI

The caller and kernel must agree on an entry symbol, argument order and the meaning of each argument. These rules form the application binary interface (ABI). In the [kernel wrapper](cg-incore.md#kernel-wrapper), `kernel_entry(__gm__ int64_t* args)` unpacks tensors and scalars from an argument array.

Watch the position of the constant in this [scalar addition](../../../../examples/orchestration/02_vector_dag.py). It comes second in Python. The diagram shows the argument slots at the ordinary vector kernel entry and the decoded value of the scalar.

```text
kernel_add_scalar_128(c, 1.0, d)

args[0]    Tensor*    c
args[1]    Tensor*    d
args[2]    FP32       1.0
```

Tensor descriptors come first, followed by scalars. Slot `args[1]` points to the output descriptor for `d`, and `args[2]` carries the bits for `1.0`. Hand-written C++ that reads these slots in Python argument order would swap the two. Keep the declared order when calling from Python.

Sharded kernels can also need a block index and other launch information. Check the [Ascend ABI reference](../../dev/backend/00-backend_handler.md) and [`AnalyzeAscendKernelAbi`](../../../../src/backend/ascend/ascend_kernel_abi.cpp) for extra arguments, then inspect `_generate_arg_unpacking` in the [wrapper generator](../../../../python/pypto/backend/pto_backend.py).

---

[Previous Compilation artifacts](cg-artifacts.md) · [Architecture](../../index.md) · [Next Compilation](build.md)
