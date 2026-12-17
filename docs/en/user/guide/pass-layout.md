---
hide:
  - footer
---

# Layout and core mapping

**Why would an addition need several reshapes?** Summing each of 16 rows gives a 16 × 1 column vector. Suppose we add another column vector to it. The inputs have matching shapes, but the target's addition instruction also requires row-major storage.

Look at `test_rewrites_column_vector_add_through_row_major_reshape` in the [layout tests](../../../../tests/ut/ir/transforms/test_resolve_backend_op_layouts_pass.py). This sketch shows just the IR around the addition, omitting types and unrelated operations.

```text
Before
    updated = tile.add(acc, partial)               # [16, 1]

After
    a = tile.reshape(acc, [1, 16])
    b = tile.reshape(partial, [1, 16])
    row = tile.add(a, b)
    updated = tile.reshape(row, [16, 1])
```

These 16 FP32 elements are already contiguous. Viewing one column as one row preserves their order in memory, and the last operation restores the original shape. **Here each `reshape` changes only the view.**

When inspecting [`ResolveBackendOpLayouts`](../../dev/passes/24-resolve_backend_op_layouts.md), look for both `tile.reshape` and `tile.move`. Changing a general matrix to row-major layout can require a `tile.move` that physically rearranges elements. If the inputs and result already meet the requirements, the pass can leave them alone. See the [layout implementation](../../../../src/ir/transforms/resolve_backend_op_layouts_pass.cpp).

## Split kernels

Consider `out = a @ b + bias`. A matrix core (AIC) multiplies the matrices and vector cores (AIVs) add the bias. If both operations share one compute region, how does each vector core get the right bias values?

In the [mixed-kernel example](../../../../examples/kernels/09_mixed_kernel.py), `mixed_matmul_bias` divides the output into top and bottom halves. This excerpt comes from a single `pl.at` region with `M = 128`.

```python
acc = pl.matmul(a, b, out_dtype=pl.FP32)
for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
    half = pl.aiv_shard(acc)
    row = lane * (M // 2)
    out[row : row + M // 2, :] = pl.add(half, bias[row : row + M // 2, :])
```

Compare the IR around `ExpandMixedKernel`. Initially one kernel contains both operations. After the split, a Group function brings together an AIC function for multiplication and an AIV function for addition. Both AIVs run the same code, with `lane` selecting the half to process.

| `lane` | Product rows received | Bias rows read | Output rows written |
| ------ | --------------------- | -------------- | ------------------- |
| 0 | 0–63 | 0–63 | 0–63 |
| 1 | 64–127 | 64–127 | 64–127 |

If only the bottom half is wrong, substitute `lane = 1`. The value of `row` should be 64, and both the bias read and the output write need that offset. Switching to `LEFT_RIGHT` means slicing the bias and writing the result by column instead. Your code specifies the split direction. A vector-only addition becomes an AIV function without an AIC counterpart. See the [mixed-kernel rules](../../dev/passes/26-expand_mixed_kernel.md) and the [implementation](../../../../src/ir/transforms/expand_mixed_kernel_pass.cpp).

## Pipelining

Suppose we add 1 to each of four rows. Can we start loading row 1 while computing row 0? We need a second place to put the incoming row so that it cannot overwrite the one in use.

The [software pipeline tests](../../../../tests/ut/ir/transforms/test_lower_pipeline_to_slots.py) cover this in `test_preload_steady_and_drain`. Take four iterations with `stage=2` and turn on `RunConfig(enable_software_pipeline=True)` with the default `PYPTO` memory planner. This table illustrates the data flow when the input can alternate between two buffers. Actual timing depends on the device.

| Phase | Load | Compute and store |
| ----- | ---- | ----------------- |
| Start | Row 0 → A | Wait for the first row |
| Iteration 1 | Row 1 → B | Row 0 |
| Iteration 2 | Row 2 → A | Row 1 |
| Iteration 3 | Row 3 → B | Row 2 |
| Finish | None | Row 3 |

Compare the original `pl.pipeline` loop with the IR after [`LowerPipelineToSlots`](../../dev/passes/32-lower_pipeline_to_slots.md). Find the first load before the loop, the next row inside it and the last store after it. The main loop now runs three times and all four rows get written.

Explicit prefetch is off by default. With the default planner and this option off, expect copies of the loop body for different stages after [`LowerPipelineLoops`](../../dev/passes/33-lower_pipeline_loops.md). That pass also handles pipeline loops the preceding pass declined. Ordinary `pl.range` loops stay sequential when you enable this option. If only odd row counts fail, check the [handling of leftover iterations](../../../../tests/ut/ir/transforms/test_lower_pipeline_loops.py) and where the final row goes.

---

[Previous Outlining and lowering](pass-lowering.md) · [Architecture](../../index.md) · [Next On-chip memory](pass-memory.md)
