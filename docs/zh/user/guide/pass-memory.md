---
hide:
  - footer
---

# 片上内存规划

**一块 128 × 128 的 FP32 数据占 64 KiB。两个输入相加，再存一份结果，片上一定得留 192 KiB 吗？** 不一定。如果加完后不再需要某个输入，且加法允许覆盖那块数据，这三个值就可能只占两块空间，共 128 KiB。

先把三个问题分开。数据放在哪种内存里？哪些值能共用一块空间？把这块空间放在什么地址？看[编译快照](pass-common.md)时，分别找 `InferTileMemorySpace`、`MemoryReuse` 和 `AllocateMemoryAddr`。这里先用默认的 `PYPTO` 规划器。

给[张量加法](../02-quickstart.md)和[矩阵乘](../tutorials/02-matmul.md)各画一条数据路径。下面是简化的例子，箭头表示数据去哪儿。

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

做逐元素加法时，向量核从 `Vec` 读数据。做矩阵乘法时，左右两块数据先经过 `Mat`，再分别送到矩阵核的 `Left` 和 `Right`，乘积累加在 `Acc`。编译器根据使用数据的指令推断位置，必要时插入搬运。看到多出来的 `tile.move`，先看下一个算子要求输入放在哪里。可对照[内存空间推断规则](../../dev/passes/22-infer_tile_memory_space.md)和[矩阵乘、向量加法测试](../../../../tests/ut/ir/transforms/test_infer_tile_memory_space.py)。

## 缓冲区复用

回到开头的问题。把两个输入块各缩小到 64 × 64，每块占 16 KiB。加完后再把和平方，最后将平方值加倍。[复用测试](../../../../tests/ut/ir/transforms/test_memory_reuse.py)里的 `test_simple` 正好做了这件事。下面摘出三行计算。

```python
tile_c = pl.add(tile_a, tile_b)
tile_d = pl.mul(tile_c, tile_c)
tile_e = pl.add(tile_d, tile_d)
```

用 A、B 等字母代替 IR 里指向存储空间的引用（`MemRef`），就能看出测试期望的变化。

| 数据块 | 刚为各块分配独立存储时 | 复用后 |
| ------ | ---------------------- | ------ |
| `tile_a` | A | A |
| `tile_b` | B | B |
| `tile_c` | C | A |
| `tile_d` | D | A |
| `tile_e` | E | A |

第一次加法要同时读到 `tile_a` 和 `tile_b`，所以它们得分开存。加法读完 `tile_a` 以后，后续计算只需要和。这里允许把和写到 A。再往下，平方值和最后的结果也轮流用 A。这五个值原本各占 16 KiB，复用后这组数据只需两块，共 32 KiB。

要是最后还要加一次原始的 `tile_a`，它就得一直保留。即使形状相同，提前覆盖也会算错。不同内存空间的块也无法共用一个位置。检查 [`MemoryReuse`](../../dev/passes/40-memory_reuse.md) 时，沿着每个值找到最后一次读取，再核对引用的存储是否相同。循环累加等**必须**共用存储的情况，由更早的 [`MaterializeSemanticAliases`](../../dev/passes/39-materialize_semantic_aliases.md) 处理。

## 地址分配

两个缓冲区都叫 `Vec`，怎么知道会不会互相覆盖？用[地址分配测试](../../../../tests/ut/ir/transforms/test_allocate_memory_addr_pass.py)里的 `test_allocate_memory_addr_multiple_tiles` 单独看这一步。这个测试刻意跳过复用，保留三个独立的 64 × 64 FP32 缓冲区。

| 缓冲区 | 大小（字节） | 分配后的起始偏移（字节） |
| ------ | ------------ | ------------------------ |
| `tile_a` | 16,384 | 0 |
| `tile_b` | 16,384 | 16,384 |
| `tile_c` | 16,384 | 32,768 |

`tile_a` 占用第 0 到 16,383 字节，`tile_b` 从下一个字节开始。这组尺寸恰好满足对齐要求。实际程序还要考虑对齐、预留区域和多级流水用到的额外空间。不同内存空间各自计算偏移，两个空间里的地址都从 0 开始也不会互相覆盖。

如果找不到对应的快照，先看 `RunConfig` 里的 `memory_planner`。默认 `PYPTO` 先复用再分配地址。`DSA_RP` 在地址分配时一起考虑复用，跳过单独的 `MemoryReuse`。`PTOAS` 把两项工作交给外部工具，跳过这两个 Pass。选择条件见[后端编译流程](../../../../src/backend/ascend/ascend_lowering_passes.cpp)。

如果报片上容量不足，按[内存分布图](../tools/02-memory-map.md)找到超限的内存空间和同时占用它的块，再试着减小块尺寸或减少流水级数。最后对照[地址分配规则](../../dev/passes/41-allocate_memory_addr.md)检查占用是否下降。

---

[上一页 数据布局与核间协作](pass-layout.md) · [架构图](../../index.md) · [下一页 任务依赖与作用域](pass-deps.md)
