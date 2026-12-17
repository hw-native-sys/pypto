---
hide:
  - footer
---

# On-chip memory

**A 128 × 128 FP32 tile takes 64 KiB. Does adding two inputs and storing a result always require 192 KiB on chip?** If an input is no longer needed and the addition can overwrite it, all three values can fit in two buffers totaling 128 KiB.

Ask three questions. Which memory space does the operation need? Which values can share storage? Where does each buffer start? In the [IR snapshots](pass-common.md), look for `InferTileMemorySpace`, `MemoryReuse` and `AllocateMemoryAddr` respectively. Start with the default `PYPTO` planner.

Compare [tensor addition](../02-quickstart.md) with [matrix multiplication](../tutorials/02-matmul.md). The arrows in this sketch show where the data goes.

```text
Element-wise add
    a → Vec ─┐
             ├─ add → Vec → out
    b → Vec ─┘

Matrix multiply
    a → Mat → Left  ─┐
                     ├─ matmul → Acc → out
    b → Mat → Right ─┘
```

For addition, the vector core reads from `Vec`. For matrix multiplication, both operands pass through `Mat` on their way to `Left` and `Right`, and the matrix core accumulates the product in `Acc`. The compiler infers placement from the instructions that use the data and inserts transfers where needed. If you see an extra `tile.move`, check where the next operation needs its input. See the [memory space rules](../../dev/passes/22-infer_tile_memory_space.md) and [matrix and vector tests](../../../../tests/ut/ir/transforms/test_infer_tile_memory_space.py).

## Buffer reuse

To answer the opening question, shrink each input tile to 64 × 64, or 16 KiB. Add them, square the sum and double the square. Here are the three calculations from `test_simple` in the [reuse tests](../../../../tests/ut/ir/transforms/test_memory_reuse.py).

```python
tile_c = pl.add(tile_a, tile_b)
tile_d = pl.mul(tile_c, tile_c)
tile_e = pl.add(tile_d, tile_d)
```

The table uses A, B and so on for storage references (`MemRef`) to show the change the test expects.

| Tile | With separate storage | After reuse |
| ---- | --------------------- | ----------- |
| `tile_a` | A | A |
| `tile_b` | B | B |
| `tile_c` | C | A |
| `tile_d` | D | A |
| `tile_e` | E | A |

The first addition needs both `tile_a` and `tile_b` at once, so they occupy separate buffers. Once it reads `tile_a`, later operations only need the sum. Here the addition can write that sum into A. The square and the final result take turns using A too. Five values of 16 KiB each now fit into two buffers totaling 32 KiB.

If the last step also needed the original `tile_a`, that value would have to survive until then. Overwriting it early would give the wrong answer even with matching shapes. Tiles in different memory spaces also need separate storage. When inspecting [`MemoryReuse`](../../dev/passes/40-memory_reuse.md), find each value's last read and compare its storage references. The earlier [`MaterializeSemanticAliases`](../../dev/passes/39-materialize_semantic_aliases.md) handles cases that **require** shared storage, such as certain loop accumulators.

## Allocation

How can you tell whether two buffers in `Vec` overlap? Look at `test_allocate_memory_addr_multiple_tiles` in the [allocation tests](../../../../tests/ut/ir/transforms/test_allocate_memory_addr_pass.py). It isolates address assignment by skipping reuse and keeping three separate 64 × 64 FP32 buffers.

| Buffer | Size in bytes | Starting offset in bytes |
| ------ | ------------- | ------------------------ |
| `tile_a` | 16,384 | 0 |
| `tile_b` | 16,384 | 16,384 |
| `tile_c` | 16,384 | 32,768 |

`tile_a` occupies bytes 0 through 16,383, and `tile_b` starts at the next byte. These sizes happen to meet the alignment requirements. Real programs also have to account for alignment, reserved regions and extra pipeline buffers. Each memory space has its own offsets, so buffers in two different spaces can both start at zero.

If a snapshot is missing, check `memory_planner` in `RunConfig`. The default `PYPTO` planner reuses storage before assigning addresses. `DSA_RP` considers reuse during address assignment and skips the separate `MemoryReuse` step. `PTOAS` delegates both decisions to the external tool and skips both passes. See the [backend pipeline](../../../../src/backend/ascend/ascend_lowering_passes.cpp) for these conditions.

If you exceed capacity, use the [memory map](../tools/02-memory-map.md) to locate the memory space and the buffers occupying it at the same time. Try smaller tiles or fewer pipeline stages, then use the [allocation rules](../../dev/passes/41-allocate_memory_addr.md) to check whether the footprint fell.

---

[Previous Layout and core mapping](pass-layout.md) · [Architecture](../../index.md) · [Next Task dependencies and scopes](pass-deps.md)
