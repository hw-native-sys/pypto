---
hide:
  - footer
---

# Outlining and lowering

The [tensor addition](../02-quickstart.md) defines just one function, `add`. Where does the extra function come from after compilation? Open the [IR snapshots](pass-common.md) around `OutlineIncoreScopes` and follow the line inside `with pl.at(level=pl.Level.CORE_GROUP):`.

This sketch uses `add_core` as a short name for the extracted function.

```text
Before
    add(a, b, out)
        CORE_GROUP
            out[:] = pl.add(a, b)

After
    add(a, b, out)
        add_core(a, b, out)

    add_core(a, b, out)
        out[:] = pl.add(a, b)
```

The original `add` dispatches work. The compiler extracts the computation into a kernel and leaves a call in its place. The kernel needs `a`, `b` and `out` because the region uses all three tensors from outside the block. **The computation now lives in a separate function, but it still adds whole tensors.**

If you already defined a kernel with `@pl.jit.incore`, the compiler keeps that boundary. If you expected a new function and cannot find one, check which scope contains the addition. See the [outlining rules](../../dev/passes/10-outline_incore_scopes.md) and the [code that checks function types](../../../../src/ir/transforms/outline_incore_scopes_pass.cpp).

## Tensor to Tile

Both inputs are 128 × 128 FP32 tensors. Which elements should the kernel read? Where should the result go? `ConvertTensorToTileOps` supplies those details. The following equivalent DSL sketches the change in the IR.

```python
# Before
out[:] = pl.add(a, b)

# After
x = pl.load(a, [0, 0], [128, 128])
y = pl.load(b, [0, 0], [128, 128])
z = pl.add(x, y)
pl.store(z, [0, 0], out)
```

`[0, 0]` is the starting position and `[128, 128]` is the extent of each load. Here one tile covers an entire input. The addition now takes two tiles, with loads before it and a store after it. Expanding a high-level operation into more specific operations is called **lowering**.

The [first addition example](../../../../examples/basics/01_hello_world.py) already spells out these steps, so expect no extra pair of input loads. If the orchestration entry only contains a call, open the kernel it calls. The [conversion rules](../../dev/passes/13-convert_tensor_to_tile_ops.md) and [pass entry point](../../../../src/ir/transforms/convert_tensor_to_tile_ops_pass.cpp) show which functions qualify.

## Matmul tiling

What if a tile is too large? Compare `ddr_full_k` and `ddr_split_k` in the [matrix multiplication example](../../../../examples/kernels/08_auto_tile_matmul.py). Both compute `A @ B` and produce a 256 × 256 FP32 matrix. That result alone takes 256 KiB, while the Ascend 910 target in the example has 128 KiB of accumulator space in L0C.

`AutoTileMatmulL0` can divide the output into smaller tiles along rows and columns. Each finished tile goes to its own position in the output. One question remains. Can both input slices for a tile fit in the matrix core's input buffers in one go?

| Function | Input shapes | What to look for in the IR |
| -------- | ------------ | -------------------------- |
| `ddr_full_k` | `[256, 32] @ [32, 256]` | Each output tile covers all 32 terms in one step |
| `ddr_split_k` | `[256, 128] @ [128, 256]` | A loop takes slices along K and accumulates into the same output tile |

Consider the top-left element. Splitting rows or columns changes which elements a tile writes. Splitting K means several steps contribute to the sum for that same element. Compare the snapshots around `AutoTileMatmulL0`, following store offsets first and the accumulation loop second.

This optimization targets supported static 2D matrix multiplications. If both operands and the accumulator fit, a single multiplication can stay intact. The pass also leaves ordinary element-wise additions alone. See the [tiling rules](../../dev/passes/20-auto_tile_matmul_l0.md) and [capacity tests](../../../../tests/ut/ir/transforms/test_auto_tile_matmul_l0.py).

---

[Previous Pass manager](pass-common.md) · [Architecture](../../index.md) · [Next Layout and core mapping](pass-layout.md)
