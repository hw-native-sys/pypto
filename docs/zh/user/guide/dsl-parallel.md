---
hide:
  - footer
---

# Reg · SIMD 寄存器计算

要算 `(a + b) * b`，加完的结果只用一次。能不能让它留在寄存器里，直接接着乘？在昇腾 950（A5）的向量核（AIV）上，可以用 `pl.reg_scope()` 写清这两条向量指令如何衔接。

这里介绍两种更细的写法，按想控制的事情选择。

| 想控制什么 | 从哪里开始 |
| ---------- | ---------- |
| 一次读写哪一块数据 | [Tile 数据块](dsl-data.md#tile-数据块)，普通逐元素运算先用这种写法 |
| 一条向量指令处理多少个数，哪些位置允许写回 | 寄存器操作（Reg），同一条指令同时处理多个数据（SIMD） |
| 每个线程读哪个下标、走哪个分支 | [SIMT 线程](#simt-线程)，每个线程运行同一段程序，各自计算地址 |

下面两例面向 A5，需准备相应的 [PyPTO 和 PTOAS 工具链](../01-installation.md)。在 A2/A3 模拟器上学习时，可以先读代码，用纸笔核对下标。运行命令都从仓库根目录执行。

## 让 64 个数一起做加法和乘法

[寄存器加乘示例](../../../../examples/a5/01_register_add_mul.py)把三个 1 × 1,024 的 FP32 张量读到片上的 Vec 缓冲区，分别展平成一维 Tile `a`、`b`、`c`。下面摘出 `register_add_mul` 中的寄存器区域。一个向量中的每个位置叫一个通道（lane）。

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

看第 2 轮，即 `chunk = 1`。两次加载都从第 64 个下标开始，读到下标 127。`summed` 和 `product` 是寄存器里的向量。若某个位置的输入是 2 和 3，这个位置先得到 5，再得到 15。第 16 轮从下标 960 开始，最后写到 1,023，刚好覆盖整块。

**`pl.reg.store` 写到哪里？** 它更新片上的 `c`。函数离开寄存器区域后，还要把 `c` 恢复为二维形状，用 `pl.store` 写回全局内存。只想保留部分通道的旧值时，需要准备好原来的 `c`，并用掩码挑出要更新的位置。本例每轮正好有 64 个有效元素，才可以用 `full_mask`。处理尾部时还要检查加载范围，写回掩码无法保护之前的读取。

```bash
python examples/a5/01_register_add_mul.py --save-kernels-dir build/reg-add-mul
```

该脚本只生成代码。即使看到 `OK`，也只代表生成步骤成功。可以在输出目录中对照核函数和它调用的向量函数（VF），找到这段循环。`pl.hardware_loop(16)` 要求后端生成硬件循环，需写在 `pl.reg_scope()` 内。硬件和循环形式有限制，普通循环可先用 `pl.range`。参见[寄存器编程与掩码](../language/07-reg-scope.md)和 [VF 生成条件](../../dev/codegen/03-vpto-vf-integration.md)。

## SIMT 线程

换个问题。在一行 32 个位置中，只复制前 13 个，后 19 个保持原样。现在让每个线程决定“我的位置要不要复制”。这就是单指令多线程（SIMT）的一种用法。

下面是 [SIMT 手册](../language/08-simt-scope.md)中的核函数。它需要显式的 `@pl.jit.aiv`，调用它的 `@pl.jit` 入口和运行代码见手册。调用方把 `valid` 限制在 0 到 32 之间。

```python
import pypto.language as pl


@pl.jit.aiv
def copy_aiv(
    src: pl.Tensor[[1, 32], pl.FP32],
    dst: pl.InOut[pl.Tensor[[1, 32], pl.FP32]],
    valid: pl.Scalar[pl.INT32],
):
    with pl.simt_scope(dims=(32, 1, 1)):
        tid = pl.simt.thread_idx(pl.simt.Axis.X)
        if tid < valid:
            value = pl.simt.load(src, (0, tid))
            pl.simt.store(dst, (0, tid), value)
    return dst
```

`dims=(32, 1, 1)` 在一次 AIV 调用中定义一个有 32 个线程的线程块。线程的 X 坐标从 0 到 31。若 `src` 依次为 0 到 31，`dst` 初始全为 -1，令 `valid=13`，应检查下标 12 的结果是 12、下标 13 仍是 -1。再试 `valid=0` 和 `valid=32`，就能覆盖全不写与全写两种情况。输出保留旧值，所以这里声明为 `pl.InOut`。

**线程数可以少于元素数。** [带行跨度的拷贝示例](../../../../examples/a5/04_simt_strided_copy.py)用 8 × 4 × 8 共 256 个线程处理 257 个有效元素。把三维坐标换成一维编号后，每个线程以 256 为步长向前走。线程 0 负责下标 0 和 256，后一个正好是下一行的第一列。

```bash
python examples/a5/04_simt_strided_copy.py --valid 257
python examples/a5/04_simt_strided_copy.py --valid 257 --device 0
```

第一条命令只编译。第二条需要已经分配给你的 A5 设备 0，它会检查复制结果、线程标记以及不该被修改的区域。设备编号不同时相应改动 `--device`。

若多个线程都要更新同一个计数器，普通的读取、加一、写回会丢失更新。可以看[原子直方图示例](../../../../examples/a5/05_simt_atomic_histogram.py)。若要把整份数据分给多个核，先在外层安排 [SPMD 分片](dsl-tasks.md#spmd-分片)，再决定每个核内的线程分工。`pl.simt_scope` 不能放在 `pl.reg_scope` 里，具体限制见[作用域解析代码](../../../../python/pypto/language/parser/scope_parser.py)。

---

[上一页 数据与计算](dsl-data.md) · [架构图](../../index.md) · [下一页 内存与搬运](dsl-memory.md)
