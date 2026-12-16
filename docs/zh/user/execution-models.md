# 三个核函数，五个任务

[架构图](architecture.md)里的 **编排（Orchestration）** 负责调用核函数，把张量传给它们。**核内计算（InCore）** 描述核函数拿到数据后怎么做。编排程序每提交一次核函数，就产生一个 **任务（Task）**。

## 跟着一个元素看执行顺序

打开 [`02_vector_dag.py`](../../../examples/orchestration/02_vector_dag.py)，先看用 `@pl.jit` 标记的入口函数 `vector_dag`。两个输入张量都是 128 × 128，一个全是 2，另一个全是 3。入口函数用 `pl.create_tensor` 为中间结果留出空间。任选一个位置，看看五次调用分别算出了什么。

| `vector_dag` 中的调用 | 计算 | 结果 |
| --------------------- | ---- | ---- |
| `c = kernel_add_128(a, b, c)` | `a + b` | 5 |
| `d = kernel_add_scalar_128(c, 1.0, d)` | `c + 1` | 6 |
| `e = kernel_add_scalar_128(c, 2.0, e)` | `c + 2` | 7 |
| `g = kernel_mul_128(d, e, g)` | `d * e` | 42 |
| `f = kernel_add_128(g, c, f)` | `g + c` | 47 |

第一个任务和最后一个任务共用同一个加法核函数，传入的张量不同。给 `c` 加 1 和加 2 也共用一个核函数。这样，三个核函数就能完成五个任务。

**哪些任务可以同时跑？** 算出 `c` 后，加 1 和加 2 都只读 `c`，结果分别写入 `d` 和 `e`，谁也不用等谁。乘法要等 `d` 和 `e` 都算好才能开始。最后一次加法要用到乘积 `g` 和最早算出的 `c`。默认情况下，运行时根据每个任务读写的缓冲区跟踪[这些依赖关系](tasks/00-model.md)。

## 走进一个任务，看核函数做了什么

在同一个文件里找到 `kernel_add_128` 的定义。

```python
@pl.jit.incore
def kernel_add_128(a: pl.Tensor, b: pl.Tensor, output: pl.Out[pl.Tensor]):
    """Adds two tensors element-wise: result = a + b"""
    a_tile = pl.load(a, [0, 0], [128, 128])
    b_tile = pl.load(b, [0, 0], [128, 128])
    result = pl.add(a_tile, b_tile)
    pl.store(result, [0, 0], output)
    return output
```

两次 `pl.load` 把两个输入各读成一个片上数据块（Tile），`pl.add` 把对应位置的元素相加。`pl.Out` 标出输出位置，`pl.store` 把结果写到那里。第一次调用时，`output` 对应 `c`，最后一次对应 `f`。

[第一个加法示例](../../../examples/basics/01_hello_world.py)把同样的步骤写在 `with pl.at(level=pl.Level.CORE_GROUP):` 里，编译器会把这段代码提取成 InCore 函数。要在多处复用这段计算，可以用 `@pl.jit.incore` [单独定义核函数](language/01-functions.md)。

在仓库根目录运行 `python examples/orchestration/02_vector_dag.py`。示例会用 PyTorch 算一遍，和 `f` 对比，结果一致就打印 `OK`。

## 一个任务里还能怎么分工？

### 同一段代码处理不同分片（SPMD）

[SPMD 加法示例](language/04-scopes.md#spmd)用 `for i in pl.spmd(2)` 给每个 block 分配 128 行。起始行是 `i * 128`，两个 block 分别写第 0–127 行和第 128–255 行。如果后续任务要等整次派发完成，可以用 [`with pl.spmd(n) as tid`](tasks/02-submit.md) 取得任务 ID，再给后续任务传 `deps=[tid]`。

### 不同类型的核各做一部分计算（MPMD）

在 [`mixed_matmul_bias`](../../../examples/kernels/09_mixed_kernel.py) 中，矩阵核（AIC）计算 `a @ b`，两个向量核（AIV）各给一半的行加上偏置。先看 `pl.aiv_shard(acc)` 把哪一半交给了当前 AIV，再检查它读取的偏置和写回的结果是否对应同一组行。[混合核教程](tutorials/03-mixed-kernel.md)还演示了如何按列切分。

### 在 Ascend 950（A5）上控制每个元素怎么算

[寄存器示例](../../../examples/a5/01_register_add_mul.py)中的一条向量指令能同时处理 64 个 FP32 元素（SIMD）。在 [`pl.reg_scope()`](language/07-reg-scope.md) 中，每轮循环计算 `(x + y) * y`，用全掩码把 64 个结果全部写回 Tile。循环 16 次，正好覆盖 1,024 个元素。编译器会把这段代码提取成向量函数（VF），供核函数调用。如果每个线程需要自己算下标或选择分支，可以看 [`pl.simt_scope`](language/08-simt-scope.md)。
