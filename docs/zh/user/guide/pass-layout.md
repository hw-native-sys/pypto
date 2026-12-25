---
hide:
  - footer
---

# 数据布局与核间协作

**做一次加法，为什么前后多出了几次 `reshape`？** 比如对 16 行数据分别求和，会得到一个 16 × 1 的列向量。现在要把它和另一个列向量相加。两个输入形状相同，但目标芯片的加法指令还要求按行存放数据。

看[布局测试](../../../../tests/ut/ir/transforms/test_resolve_backend_op_layouts_pass.py)里的 `test_rewrites_column_vector_add_through_row_major_reshape`。下面只画出加法附近的 IR，省略了类型和其他操作。

```text
Before
    updated = tile.add(acc, partial)               # [16, 1]

After
    a = tile.reshape(acc, [1, 16])
    b = tile.reshape(partial, [1, 16])
    row = tile.add(a, b)
    updated = tile.reshape(row, [16, 1])
```

这 16 个 FP32 元素原本就连续存放。把一列看成一行，元素在内存里的顺序不变，加完再恢复原来的形状。**这个例子里的 `reshape` 只改变看待数据的方式。**

看 [`ResolveBackendOpLayouts`](../../dev/passes/24-resolve_backend_op_layouts.md) 的快照时，区分 `tile.reshape` 和 `tile.move`。普通二维矩阵改成行优先布局时，可能需要 `tile.move` 真正搬动元素。若操作数和结果已经符合要求，这一步可以原样保留。具体判断见[布局变换实现](../../../../src/ir/transforms/resolve_backend_op_layouts_pass.cpp)。

## 混合核拆分

再看 `out = a @ b + bias`。矩阵核（AIC）擅长矩阵乘，向量核（AIV）做逐元素加法。把它们写在一个计算区域里，怎么确保每个向量核拿到正确的偏置？

[混合核示例](../../../../examples/kernels/09_mixed_kernel.py)的 `mixed_matmul_bias` 把输出分成上下两半。下面摘出同一个 `pl.at` 区域里的计算，`M = 128`。

```python
acc = pl.matmul(a, b, out_dtype=pl.FP32)
for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
    half = pl.aiv_shard(acc)
    row = lane * (M // 2)
    out[row : row + M // 2, :] = pl.add(half, bias[row : row + M // 2, :])
```

对比 `ExpandMixedKernel` 前后的 IR。原来同一个核函数里既有乘法又有加法。拆开后，组函数（Group）把负责乘法的 AIC 函数和负责加法的 AIV 函数组织在一起。两个 AIV 执行同一段代码，`lane` 决定各自处理哪一半。

| `lane` | 收到的乘积行 | 读取的偏置行 | 写回的输出行 |
| ------ | ------------ | ------------ | ------------ |
| 0 | 0–63 | 0–63 | 0–63 |
| 1 | 64–127 | 64–127 | 64–127 |

如果上半部分结果对、下半部分不对，先把 `lane = 1` 代入。`row` 应该是 64，读偏置和写输出都要加这个偏移。把模式换成 `LEFT_RIGHT` 时，相应地改成按列取偏置和写结果。拆分方向由这段代码指定。只有向量加法的核函数会归到 AIV，无需再生成 AIC 函数。参见[混合核拆分规则](../../dev/passes/26-expand_mixed_kernel.md)和[拆分实现](../../../../src/ir/transforms/expand_mixed_kernel_pass.cpp)。

## 软件流水

如果要给四行数据逐行加 1，能否在计算第 0 行时就开始读第 1 行？关键是为下一行留出另一块空间，避免覆盖正在使用的数据。

[软件流水测试](../../../../tests/ut/ir/transforms/test_lower_pipeline_to_slots.py)的 `test_preload_steady_and_drain` 覆盖了这个例子。取四次迭代、`stage=2`，在默认的 `PYPTO` 内存规划器下打开 `RunConfig(enable_software_pipeline=True)`。下表按数据用途简化了可用两个缓冲区交替读入时的执行过程，实际耗时还取决于芯片。

| 阶段 | 读入 | 计算并写回 |
| ---- | ---- | ---------- |
| 开始 | 第 0 行 → A | 等待首行 |
| 循环 1 | 第 1 行 → B | 第 0 行 |
| 循环 2 | 第 2 行 → A | 第 1 行 |
| 循环 3 | 第 3 行 → B | 第 2 行 |
| 结束 | 无 | 第 3 行 |

对照源程序的 `pl.pipeline` 循环，在 [`LowerPipelineToSlots`](../../dev/passes/32-lower_pipeline_to_slots.md) 之后找循环前的首次读入、循环内的下一行和循环后的最后一次写回。现在主循环只跑三次，四行都有结果。

显式预取默认关闭。用默认规划器且没开这个选项时，通常能在 [`LowerPipelineLoops`](../../dev/passes/33-lower_pipeline_loops.md) 之后看到按阶段复制的循环体。前一步没有处理的流水循环也会交给它。普通的 `pl.range` 循环不会因为打开开关就变成流水循环。如果只在行数为奇数时出错，检查[余下迭代的处理](../../../../tests/ut/ir/transforms/test_lower_pipeline_loops.py)和最后一行的写回位置。

---

[上一页 提取核函数与算子降级](pass-lowering.md) · [架构图](../../index.md) · [下一页 片上内存规划](pass-memory.md)
