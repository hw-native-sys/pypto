# SIMT 用户手册

## 1. 背景与使用场景

在 A5 上，`pl.simt_scope` 在 AIV 内核中启动一个线程块，执行标量 DSL 操作。
各线程独立计算索引、选择分支，并逐元素访问 GM 或 Vec。常见场景包括不规则索引、
warp 压缩和多线程更新计数器。批量搬运用 Tile 操作。规则计算也可用 Tile 或 RegScope
实现，可用相同输入比较性能。

外层程序负责跨 AIV 核分工。一次 AIV 调用中，每个 `simt_scope` 执行一个线程块。
`dims=(32, 1, 1)` 定义了包含 32 个 lane 的一个 warp。各线程用自己的 X 坐标选择一列。

```text
外层程序 → AIV 调用 → SIMT 线程块 → warp → lane
```

| 工作模式 | 可用接口 |
| -------- | -------- |
| 批量搬运、规则的分块计算 | Tile 操作 |
| 显式读写寄存器的固定宽度向量计算 | RegScope |
| 逐线程分支、不规则索引或有竞争的标量更新 | SIMT |

[作用域](04-scopes.md) · [RegScope](07-reg-scope.md)

## 2. Quickstart

### 2.1 编写拷贝算子

32 个线程各负责一列，仅在 `tid < valid` 时拷贝。传入已初始化的目标和 `[0, 32]`
范围内的整数 `valid`。例如 `valid=13` 时，拷贝第 0 到 12 列，第 13 到 31 列
保留原值。`InOut` 声明目标的原值会随调用传入。

```python
import argparse

import pypto.language as pl
import torch
from pypto.backend import BackendType
from pypto.runtime import ExecutionMode, RunConfig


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


@pl.jit
def copy(
    src: pl.Tensor[[1, 32], pl.FP32],
    dst: pl.InOut[pl.Tensor[[1, 32], pl.FP32]],
    valid: pl.Scalar[pl.INT32],
):
    return copy_aiv(src, dst, valid)
```

### 2.2 编译与运行

将以下代码追加到同一个文件并保存为 `simt_copy.py`。在已激活的 PyPTO 环境中运行，
并准备 A5 工具链和 PyTorch。 [环境安装](../01-installation.md)

```python
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int)
    args = parser.parse_args()

    config = RunConfig(
        backend_type=BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        device_id=0 if args.device is None else args.device,
        save_kernels_dir="build/simt-copy",
    )
    compiled = copy.compile(config=config)
    if args.device is None:
        print("Generated sources in build/simt-copy")
    else:
        valid = 13
        src = torch.arange(32, dtype=torch.float32).reshape(1, 32)
        dst = torch.full_like(src, -1)
        compiled(src, dst, valid, config=config)
        torch.testing.assert_close(dst[:, :valid], src[:, :valid], rtol=0, atol=0)
        torch.testing.assert_close(dst[:, valid:], torch.full_like(dst[:, valid:], -1), rtol=0, atol=0)
        print("PASS: copied prefix and preserved tail")
```

第一条命令用 `copy.compile()` 生成源文件。队列通过 `--device` 传入分配的卡号，
脚本据此设置 `RunConfig.device_id` 并执行数值检查。

```bash
python simt_copy.py
task-submit --device auto --run 'python simt_copy.py --device "$TASK_DEVICE"'
```

需要处理带步长的视图时，可参考[带步长的 GM 拷贝](../../../../examples/a5/04_simt_strided_copy.py)。

### 2.3 从 Copy 扩展到 Gather

保留每个线程的输出位置，把输入列从 `tid` 换成 `indices[0, tid]`，就能按索引
收集数据。复制一份 `simt_copy.py`，保留导入，用下面两个函数替换原来的两个函数。

```python
@pl.jit.aiv
def gather_aiv(
    src: pl.Tensor[[1, 32], pl.FP32],
    indices: pl.Tensor[[1, 32], pl.INT32],
    dst: pl.InOut[pl.Tensor[[1, 32], pl.FP32]],
    valid: pl.Scalar[pl.INT32],
):
    with pl.simt_scope(dims=(32, 1, 1)):
        tid = pl.simt.thread_idx(pl.simt.Axis.X)
        if tid < valid:
            col = pl.simt.load(indices, (0, tid))
            if col >= 0:
                if col < 32:
                    value = pl.simt.load(src, (0, col))
                    pl.simt.store(dst, (0, tid), value)
    return dst


@pl.jit
def gather(
    src: pl.Tensor[[1, 32], pl.FP32],
    indices: pl.Tensor[[1, 32], pl.INT32],
    dst: pl.InOut[pl.Tensor[[1, 32], pl.FP32]],
    valid: pl.Scalar[pl.INT32],
):
    return gather_aiv(src, indices, dst, valid)
```

保留参数解析和 `RunConfig`。从 `compiled = copy.compile(...)` 开始，将文件
余下部分替换为以下代码，整体缩进一级，放在主程序的 `if` 内。

```python
compiled = gather.compile(config=config)
if args.device is not None:
    src = torch.arange(32, dtype=torch.float32).reshape(1, 32)
    indices = torch.zeros((1, 32), dtype=torch.int32)
    indices[0, :6] = torch.tensor([3, 0, 3, 2, -1, 32], dtype=torch.int32)
    dst = torch.full_like(src, -1)
    compiled(src, indices, dst, 6, config=config)
    expected = torch.full_like(src, -1)
    expected[0, :4] = torch.tensor([3.0, 0.0, 3.0, 2.0])
    torch.testing.assert_close(dst, expected, rtol=0, atol=0)
```

```text
tid                 0   1   2   3   4   5   6..31
indices[0, tid]     3   0   3   2  -1  32       0
dst[0, tid]         3   0   3   2  -1  -1      -1
```

线程 0 和 2 都读第 3 列，写入各自的列，无需原子操作。`tid < valid` 控制
哪些线程读取索引。随后检查索引是否落在源张量范围内。线程 4 和 5 的索引越界，
线程 6 起超出有效前缀，这些位置都保留初值 -1。

## 3. 编程模式

### 3.1 从拷贝一列到更新整块数据

读 Quickstart 时，先站在线程 12 的角度看。它执行 `with` 内的代码，读到自己的
`tid=12`。当 `valid=13` 时，它把第 12 列从源拷贝到目标。线程 13 执行同一段代码，
但条件为假，跳过读写。**你写的是一个线程的程序，块内每个线程都用自己的坐标执行它。**
第 12 列由线程 12 处理，是因为你在访存时写了 `(0, tid)`。

现在把任务扩展到[混合行更新](../../../../examples/a5/03_simt_row_update.py)。
输入有 8 行、每行 64 列。先把每个元素加 1，再用每行的系数缩放前 33 列，剩余列
沿用初始值 `seed`，最后整块加 2。示例提供两种写法。

- SIMD（单指令多数据）用向量掩码选择一行中需要写入的列。
- SIMT（单指令多线程）让每个线程根据自己的列号决定是否写入。下面是示例中
  `USE_SIMT=True` 的分支，作用域外的 Tile 操作已准备好三个 Tile。

```python
with pl.simt_scope(dims=(64, 8, 1)):
    col = pl.simt.thread_idx(pl.simt.Axis.X)
    row = pl.simt.thread_idx(pl.simt.Axis.Y)
    if col < valid:
        value = pl.simt.load(values, (row, col))
        scale = pl.simt.load(scale_row, (0, row))
        pl.simt.store(previous, (row, col), value * scale)
```

### 3.2 外层任务、AIV 与 SIMT 如何协作

沿着行更新的调用关系从上往下读。外层 `@pl.jit` 决定给每次调用传入哪部分数据。
`@pl.jit.aiv` 在向量核内组织搬运和计算。只有进入 `simt_scope` 后，才按线程
执行第 3.1 节的标量程序。图中展开了第 0 行第 32 列的执行路径。

```text
@pl.jit  row_update
└── @pl.jit.aiv  row_update_kernel
    ├── Tile   GM → Vec     values, scale_row, previous
    ├── pl.simt_scope(dims=(64, 8, 1))
    │   └── 1 block · 512 threads
    │       ├── warp 0  → row 0, columns  0..31
    │       ├── warp 1  → row 0, columns 32..63
    │       │   └── lane 0 → thread 32 → previous[0, 32]
    │       └── warps 2..15 → rows 1..7
    └── Tile   Vec → GM     dst = previous + 2, snapshot = saved
```

若外层把第 8 到 15 行切成一个视图传入，线程访问视图的 `(0, 32)` 就会读到
原张量的 `(8, 32)`。切片已经包含行偏移。不要再用 `block_idx` 或物理核编号
`veccore_id()` 推算切片起点。外层任务序号由程序的分块逻辑决定。

[Ascend C 混合编程模型](https://asc.gitcode.com/api/SIMT-API/SIMD_SIMT_hybrid_programming_intro/programming_model.html)用网格（Grid）描述一次启动的线程块集合。
在 PyPTO 中，先由外层程序把数据分给各次 AIV 调用。每次在 AIV 内执行到
`simt_scope`，就用 `dims` 指定当前线程块（Thread Block）的形状。
增加 Y 的大小会增加块内线程数。跨核分工仍由外层安排。
在 Ascend C 混合编程中，网格的 X 轴大小由启动的 AIV 核数决定，最多为 65,535，
Y、Z 均为 1。各块的执行顺序没有保证。

| 层次 | 谁决定 | 在行更新中如何理解 |
| ---- | ------ | ------------------ |
| 网格 | 外层启动配置。用 `grid_dim` 和 `block_idx` 查询大小和块坐标 | 若外层传入的已是本次处理的切片，按切片原点索引，避免重复叠加块偏移 |
| 线程块 | `dims=(64, 8, 1)`，用 `block_dim` 查询各轴长度 | 512 个线程共享当前 AIV 上的本地 Tile |
| 线程束（warp） | 硬件按线性线程编号每 32 个分一组调度 | 共 16 个 warp，每行对应两个 warp |
| 线程（thread）与通道（lane） | `thread_idx` 给出块内坐标，`lane_id()` 给出线程在 warp 内的位置 | 线程有私有标量。每个 warp 都有自己的 lane 0 |

### 3.3 从线程坐标到 Warp

`dims=(X, Y, Z)` 中 X 变化最快。对坐标 `(x, y, z)`，块内线性编号为
`linear = x + X * (y + Y * z)`，warp 编号为 `linear // 32`，lane 编号为
`linear % 32`。这里让 X 对应列、Y 对应行，所以形状为 `[8, 64]` 的 Tile 配了
`(64, 8, 1)` 的线程块。以第 0 行和第 1 行为例，所有编号从 0 开始。

```text
Block (64, 8, 1)
├─ row 0 ─┬─ warp  0   threads   0..31    lanes 0..31   columns  0..31
│         └─ warp  1   threads  32..63    lanes 0..31   columns 32..63
├─ row 1 ─┬─ warp  2   threads  64..95    lanes 0..31   columns  0..31
│         └─ warp  3   threads  96..127   lanes 0..31   columns 32..63
⋮
└─ row 7 ─── warps 14, 15
```

### 3.4 如何把数据分给线程

先确定每个输出由谁写，再确定每个线程需要读哪些输入。以同一个 `[8, 64]` Tile
为例，令 `row=y`，沿 X 分配列。下面三种方案都能覆盖 512 个元素。

| 线程块 | 每个线程负责的列 | 每行的分工 |
| ------ | ---------------- | ---------- |
| `(64, 8, 1)` | `x` | 两个 warp 各负责 32 列 |
| `(32, 8, 1)` | `x` 和 `x + 32` | 一个 warp 分两次处理一行 |
| `(1, 8, 1)` | 依次遍历所有列 | 一个线程处理一行，适合行内有顺序依赖的计算 |

第二种方案中，线程 0 负责第 0 和 32 列。若 `valid=33`，它需要更新两列，
线程 1 只更新第 1 列。用 `pl.range(x, valid, 32)` 遍历有效列，确保每次访问
都满足边界。只改 `dims` 并沿用原来的一次写入，会漏掉第 32 列。

**线程如何分组和元素如何分配是两个独立的选择。** 如果改用 `(16, 3, 1)`，
warp 0 包含前两组各 16 个 X 坐标，warp 1 只有 16 个线程。若要用这 48 个线程
拷贝 80 个元素，可以用 `pl.range(linear, 80, 48)` 遍历元素索引。线程 0 处理
0 和 48，线程 31 处理 31 和 79，线程 32 只处理 32。变化的是元素索引，线程的
坐标和 lane 编号保持不变。

### 3.5 同一个 warp 中的线程如何执行分支

一个 warp 每次让活跃的 lane 执行同一条指令。如果各线程选择不同分支，硬件会
依次执行各条路径，暂时屏蔽不走当前路径的 lane。这称为分支发散（warp divergence）。
回到 `valid=33` 的行更新，跟踪第 0 行的三个相邻元素。

| 列号 | warp / lane | 执行 `if col < valid` 时 | 离开作用域时的 `previous` 元素 |
| ---- | ----------- | ------------------------ | ------------------------------ |
| 31 | 0 / 31 | warp 0 的 32 个 lane 全部写入 | `(src[0, 31] + 1) * scales[0, 0]` |
| 32 | 1 / 0 | warp 1 仅 lane 0 写入 | `(src[0, 32] + 1) * scales[0, 0]` |
| 33 | 1 / 1 | 跳过读写 | `seed[0, 33]` |

这里 warp 1 的 32 个线程都已启动，只有 1 个执行乘法。若 `valid=32`，整个 warp 1
都会跳过分支。将线程总数设为 32 的倍数可填满最后一个 warp，分支内的活跃程度则
取决于数据与条件。安排工作时，尽量让相邻线程选择相同的路径。

### 3.6 从 GM 到线程私有标量，再回到 Tile

| 对象 | 谁能访问 | 值如何传递 |
| ---- | -------- | ---------- |
| GM Tensor | 持有该存储视图的调用和线程 | 外层管理存储，指向同一元素的别名可观察更新 |
| Vec Tile | 当前块内的线程共享捕获的本地存储 | 外层创建 Tile，作用域结束后使用更新后的绑定 |
| 外层标量 `valid` | 每个线程都可读取传入值 | 在线程内重新赋值只改变该线程的局部值 |
| 局部标量 `value` | 定义它的线程 | 通过 warp 集合操作交换，或写到 Tensor 或 Tile 供后续使用 |

例如，32 个线程各自执行一次标量加法会产生 32 个私有结果。要把结果带出作用域，
应为每个结果选择写入位置。若上游使用 RegScope，先把寄存器值写入 Vec Tile，
再在相邻的 SIMT 作用域中读取。SIMT 无法直接捕获 RegScope 寄存器。

Quickstart 中的 `src` 和 `dst` 是全局内存（GM）中的 Tensor，线程直接读写元素。
行更新中，外层 Tile 操作把数据搬到 AIV 的统一缓冲区（UB），PyPTO 用
`pl.Mem.Vec` 表示这块本地存储。块内线程能访问同一份 Tile。进入作用域不会为
每个线程复制一份 Tile。

```text
GM              Vec / UB                  SIMT (col < valid)
src    ──load─→ values = src + 1 ──load─→ value ─┐
scales ──load─→ scale_row        ──load─→ scale ─┴→ value * scale
seed   ──load─→ previous[row, col] ←───────store──────────┘
                    │
dst    ←─store── previous + 2
```

假设 `src[0, 32]=3`、`scales[0, 0]=5`，且 `seed` 全为 -1。线程 32 从两个
Tile 读出私有标量 4 和 5，把 20 写回 `previous[0, 32]`。线程 33 跳过写入。
作用域外对整个 Tile 加 2，因此 `dst[0, 32]=22`，`dst[0, 33]=1`。
示例还在更新前执行了 `saved = previous`，所以 `snapshot` 保留原始 Tile 的值。
Tensor 别名则能看到对同一 GM 存储的更新。

### 3.7 Warp 集合操作与数据交换

设一个 warp 的 32 个 lane 全部活跃，各自持有 INT32 标量 `v = (lane + 1) * 10`。
下图每一行都独立使用原始 `v`，列表示接收结果的 lane。shuffle 使用默认宽度 32。

```text
lane                       0    1    2    3    4    5    6    7   …   31
v                         10   20   30   40   50   60   70   80   …  320
                         ↓    ↓    ↓    ↓    ↓    ↓    ↓    ↓        ↓
shuffle_idx(v, 0)         10   10   10   10   10   10   10   10   …   10
shuffle_up(v, 1)          10   10   20   30   40   50   60   70   …  310
shuffle_down(v, 1)        20   30   40   50   60   70   80   90   …  320
shuffle_bfly(v, 1)        20   10   40   30   60   50   80   70   …  310
redux_add(v)            5280 5280 5280 5280 5280 5280 5280 5280   … 5280
```

- **交换**。看 lane 2。`idx` 读取 lane 0 的 10，`up` 读取 lane 1 的 20，
  `down` 读取 lane 3 的 40，`bfly` 从 `2 ^ 1 = 3` 读取 40。
  lane 0 向上读和 lane 31 向下读都超出窗口，保留自身的值。窗口内的源 lane
  若不活跃，读取结果未定义。
- **投票**。`vote_ballot(v <= 30)` 把 lane 0、1、2 对应的低三位置为 1，
  返回掩码 `0x00000007`。若只有 lane 0 和 2 参与调用，结果为 `0x00000005`。
  两种情况下 lane 2 的 `lanemask_lt()` 都是 `0x00000003`，它只看物理编号。
- **归约**。`redux_add` 把 32 个值加起来，每个参与者都得到 5280。若要把各
  warp 的部分和累加到同一个计数器，每个 warp 只选一个参与者提交。每个 lane 都
  提交会重复计数。第 3.1 节的一行跨两个 warp，整行求和还需要合并两份部分和。

本例中，同一行的线程都读取相同的系数，写入位置各不相同。没有线程读取其他线程
刚写入的元素，因此作用域内无需块屏障。外层 Tile 操作与 SIMT 之间的依赖见第 6 节。

| 数据依赖 | 数据流向 |
| -------- | -------- |
| 单个线程计算自己的结果 | GM 或 Vec → 标量 load → 线程私有标量计算 → 标量 store 到 GM 或 Vec。 |
| 同一个 warp 的活跃 lane 共享标量 | 生产 lane 的标量 → `shuffle_*` → 消费 lane 的标量。也可以用投票或归约合并参与 lane 的输入，并将结果返回给参与者。 |
| 同一个块的两个 warp 交换数据 | 生产线程 store 到共享 Vec Tile → 全体线程到达 `syncthreads()` → 消费线程 load 已写入的元素。 |
| 两次 AIV 调用传递结果 | 生产者写入 GM，外层程序安排消费者在生产者之后执行。 |

例如，若每个线程在分支前用自己的线性编号调用 `pl.simt.shuffle_idx(linear, 0)`，
warp 0 内各线程得到 0，warp 1 内各线程得到 32。两个 warp 分别读取自己的 lane 0。
若把归约放进上面的分支，warp 1 只有列 32 的值参与。shuffle 的源 lane 必须在
同一 warp 的源窗口内且活跃。第 6 节给出了线程 0 与线程 32 经 Vec 交换结果的代码。

### 3.8 多个线程更新同一个计数器时，何时能读到最终值？

给行更新增加一项任务。每行有一个初值为 0 的计数器 `counts[row]`。每更新一列，
对应线程就把该行计数加 1。最后由每行第 0 列的线程读取总数。

以第 0 行、`valid=33` 为例，两个 warp 共同更新一个计数器。

```text
warp 0   列  0～31   32 次原子加 ─┐
                                 ├─ counts[0] ─→ 全块会合 ─→ 线程 0 读到 33
warp 1   列 32        1 次原子加 ─┘
         列 33～63    跳过加法，仍参加全块会合
```

1. **如何保证每次加 1 都生效？** 各列写入的 `previous[row, col]` 互不重叠，
   普通写入即可。所有有效列却共享同一个 `counts[row]`。用 `pl.simt.atomic_add`
   把读取、加 1 和写回合成一次不可分割的更新，避免两个线程读到同一个旧值后相互覆盖。
2. **如何保证读到的是最终值？** 线程 0 完成自己的原子加时，线程 32 可能还没开始。
   把 `pl.simt.syncthreads()` 放在 `if col < valid` 分支结束后、`if col == 0`
   读取计数之前。块内 8 行共 512 个线程都要到达屏障，包括跳过加法的线程。

若计数只交给作用域外的 Tile 操作使用，块内就没有读者，可以省去这里的块屏障。
编译器会根据作用域的读写关系安排后续流水同步。第 6 节进一步说明块屏障、
内存栅栏和原子操作各自提供的保证。

### 3.9 迁移到自己的算子

GM 子视图的索引相对视图原点，地址计算使用视图的物理步长。Tensor 切片跨越 AIV
函数边界时，物理步长须静态确定，且同一参数在各调用点的步长须一致。步长变化时，
传入父 Tensor 并使用相对父 Tensor 的索引。对借用的 Vec slice 或 reshape
视图，在捕获前用 `pl.tile.extract` 物化到独立存储。 [内存与数据搬运](03-memory.md) · [视图约束](../../dev/codegen/05-simt-lowering.md)

| 模式 | 示例 |
| ---- | ---- |
| 线程跨步拷贝 | 三维坐标、GM 行步长及保护区保留。[带步长拷贝](../../../../examples/a5/04_simt_strided_copy.py) |
| Tile 生产 → SIMT 更新 → Tile 消费 | 更新每行的有效前缀，并从先前的别名读取原 Tile。[混合行更新](../../../../examples/a5/03_simt_row_update.py) |
| Warp 压缩 | 用 ballot 或 shuffle 扫描计算保序位置。带条件的 load 结束后汇合，让尾部 lane 以零值参加扫描。[Warp 压缩](../../../../examples/a5/02_simt_compaction.py) |
| 原子直方图 | 多个线程竞争更新同一个桶。原子加返回旧计数，可用作桶内序号。[原子直方图](../../../../examples/a5/05_simt_atomic_histogram.py) |
| 标量转换 | 显式指定舍入方式并重解释位模式。[标量转换](../../../../examples/a5/06_simt_scalar_conversion.py) |

## 4. 主要接口与类型

### A5 线程块规格

- `dims=(X, Y, Z)` 必须包含恰好三个编译期正整数。一维工作用 `(N, 1, 1)`，
  二维工作用 `(X, Y, 1)`。
- X、Y、Z 每一轴的范围都是 1–2,048，三轴乘积也必须不超过 2,048。
  例如 `(8, 4, 8)` 启动 256 个线程，`(1024, 2, 2)` 的 4,096 个线程超出块上限。
  支持非 2 的幂维度及非 32 倍数的线程总数。
- 编译器按线程总数推导寄存器上限。A5 的四档为 1–256 线程对应 128 个寄存器，
  257–512 对应 64 个，513–1,024 对应 32 个，1,025–2,048 对应 16 个。
  [A5 资源约束](../../dev/ir/11-simt.md)

### 作用域与访存接口

- 在显式 `@pl.jit.aiv` 函数内使用 `with pl.simt_scope(dims=(X, Y, Z)):`。
- 坐标查询使用 `pl.simt.Axis.X`、`.Y` 或 `.Z`，坐标和 lane 查询返回 INT32。
- 作用域内的 Scalar 是线程私有的。将结果写入捕获的 Tensor 或 Vec Tile，
  供外层使用。存储分配和 Tile 操作放在作用域外。作用域不能嵌套，线程控制流使用
  结构化分支和循环，避免提前 `return`、`break` 或 `continue`。
- `pl.simt.load` 和 `pl.simt.store` 的每个逻辑维度传入一个整数或 INDEX 坐标。
  调用方保证索引范围及数据初始化。写入值与存储元素 dtype 一致，必要时显式用 `pl.cast` 转换。

标量访存支持 FP16、BF16、FP32，以及 8、16、32、64 位的有符号或无符号整数。
BOOL 和 INDEX 在这里用于计算。各集合操作、原子操作和数学接口的类型约束见第 7 节。

进入作用域前须初始化捕获的存储。只读输入可用于 load。对于已初始化的可写目标，
使用 `InOut`。若外层 AIV 参数声明为 `Out`，先在作用域外初始化，再捕获。
即使作用域内每个线程都会写入，也会检查进入作用域时的初始化状态。

## 5. 编译选项

在 `RunConfig` 中使用 `BackendType.Ascend950` 和 `ExecutionMode.ONBOARD`。
`compile()` 可以在不占卡时生成源文件，设置 `save_kernels_dir` 保留产物。执行时
传入已分配的设备编号。CPU 模拟器不执行 SIMT 内核。 [编译选项](../execution/00-compile.md)

## 6. 同步与原子操作

### 6.1 如何判断需要哪种机制

沿用第 3 节的行更新。先固定一个地址，找出哪些线程读它、哪些线程写它，再判断
读者需要哪个阶段的值。同一段程序可能同时需要原子更新和块屏障。

| 场景 | 需要的保证 | 做法 |
| ---- | ---------- | ---- |
| 一行的线程读取同一个系数，各写一列 | 系数已就绪，写入地址互不重叠 | 普通 load 和 store |
| 线程 0 读取线程 32 刚更新的列 | 写入完成后才能读取 | 在写和读之间放置块屏障 `syncthreads()` |
| 每个有效列给同一个行计数器加 1 | 每次加 1 都要保留 | 用 `atomic_add` 更新已清零的计数器 |
| 线程 0 读取本块的最终计数 | 所有贡献者都已完成更新 | 原子更新后全块会合，再由线程 0 读取 |
| 外层 Tile 操作消费更新后的整块数据 | SIMT 写入先于下游读取 | 编译器根据作用域的读写关系安排流水同步 |

### 6.2 作用域边界的流水同步

编译器根据 SIMT 作用域与外层 Tile 操作对存储的读写安排流水同步。Tile 搬运写入 Vec
后，SIMT 读取前需等搬运完成。SIMT 写入 Vec 后，消费该结果的外层 Tile 写回要等
SIMT 完成。编译器为这些外层依赖安排同步。

### 6.3 块屏障与内存栅栏

如果去掉下例中的屏障，线程 0 可能在另一 warp 的线程 32 写入之前就读到初始值 32。
即使两个线程位于同一个 warp，也不能靠线程编号推断共享内存的读写顺序。

一个线程读取另一个线程写入的数据时，需要保证写入先完成。下面的例子中，线程 0
读取线程 32 写入的 Vec 元素，线程 32 读取线程 0 写入的元素。64 个线程各自写入后，
在块屏障处会合，再读取另一 warp 的结果。若 `src[0, i] = i`，输出第 0 列为 33，
第 32 列为 1。调用时传入已初始化的 `dst`，供作用域捕获并写入。

```python
import pypto.language as pl


@pl.jit.aiv
def exchange_aiv(
    src: pl.Tensor[[1, 64], pl.INT32],
    dst: pl.InOut[pl.Tensor[[1, 64], pl.INT32]],
):
    tile = pl.load(src, (0, 0), (1, 64), target_memory=pl.Mem.Vec)
    with pl.simt_scope(dims=(64, 1, 1)):
        tid = pl.simt.thread_idx(pl.simt.Axis.X)
        value = pl.simt.load(src, (0, tid))
        pl.simt.store(tile, (0, tid), value + pl.const(1, pl.INT32))
        pl.simt.syncthreads()
        peer = (tid + 32) % 64
        result = pl.simt.load(tile, (0, peer))
        pl.simt.store(dst, (0, tid), result)
    return dst


@pl.jit
def exchange(
    src: pl.Tensor[[1, 64], pl.INT32],
    dst: pl.InOut[pl.Tensor[[1, 64], pl.INT32]],
):
    return exchange_aiv(src, dst)
```

`syncthreads()` 放在所有分支和循环之外，即使条件对所有线程一致。条件写入时，将
屏障放在分支后的汇合点，并确保每个读线程访问的元素已经初始化。

**块屏障（barrier）** 将块内执行分为写入和读取两个阶段。所有线程都到达后才
继续执行，屏障前的写入先于屏障后的读取。Warp 投票和 shuffle 只涉及当前活跃的
lane，无法保证其他 warp 已经到达。

**内存栅栏（fence）** 约束调用线程自身的访存顺序。`threadfence_block()` 使用
硬件定义的块级范围，`threadfence()` 使用目标平台的原生语义。两者都不会等待
其他线程。若把上例的屏障换成栅栏，线程 0 仍可能先读到 32。跨 AIV 的先后关系由
外层程序安排。

### 6.4 为什么计数器需要原子更新

设第 3 节每行的 33 个有效线程都要把同一个计数器加 1。若用普通的读、加、写，
线程 0 和线程 32 可能都读到 0，各自算出 1，然后先后写回 1。两次贡献只保留了
一次。即使在写完后加块屏障，丢失的那次更新也无法恢复。

**原子读改写（atomic read-modify-write）** 把对同一元素的读取、运算和写回
作为不可分割的一次更新。竞争同一地址的原子操作按某个顺序依次生效，线程编号
不决定先后。以[原子直方图](../../../../examples/a5/05_simt_atomic_histogram.py)
为例，调用方将 `stats` 清零、将 `tickets` 初始化为 -1，桶编号在 0 到 7 之间。

```python
with pl.simt_scope(dims=(64, 1, 1)):
    tid = pl.simt.thread_idx(pl.simt.Axis.X)
    if tid < valid:
        bucket = pl.simt.load(keys, (tid,))
        ticket = pl.simt.atomic_add(stats, (0, bucket), pl.const(1, pl.INT32))
        bit = pl.cast(1 << (tid % 16), pl.INT32)
        # The atomic remains a side effect even though its old value is unused.
        pl.simt.atomic_or(stats, (1, bucket), bit)
        pl.simt.store(tickets, (tid,), ticket)
```

- `atomic_add` 返回更新前的值。若只有两个线程命中同一个空桶，最终计数为 2，
  它们获得的桶内序号分别为 0 和 1，任一线程都可能得到 0。需要按输入顺序编号时，
  可参考第 3 节的 warp 压缩示例。
- `atomic_or` 把各线程贡献的位合并到掩码，即使忽略返回值，更新仍会执行。
  `tickets[tid]` 由该线程独占，普通 store 即可。
- 计数和掩码位于不同地址，两次原子操作各自生效。看到计数为 2 时，第二个线程
  可能还没写入掩码和序号。若同一块内的线程 0 需要读取全部结果，把
  `syncthreads()` 放在 `if tid < valid` 结束后、`if tid == 0` 之前。
  跳过更新的线程也要参加会合。

同一地址上的竞争越集中，需要串行处理的更新越多。如果只需要总数，可以先在
warp 内归约，再让每个 warp 的一个参与线程执行原子加。若每个线程还需要独立序号，
则还要计算 warp 内的偏移。类型、对齐及存储限制见第 7.2 节。
[同步与原子操作契约](../../dev/ir/11-simt.md)

## 7. API 参考列表

表中接口使用 `pl.simt.` 前缀，作用域入口为 `pl.simt_scope`。

### 7.1 作用域与坐标

| API | 契约 |
| --- | ---- |
| `pl.simt_scope(*, dims)` | 在 AIV 函数内执行一个线程块。维度见第 4 节。 |
| `launch(self.<helper>, *args, block_dims, result_param_indices)` | 规范 helper 调用要求传入两个关键字参数，首个参数写作 `self.<helper>`。无可写结果时显式传入 `()`。结果索引从零起严格递增，对应 helper 的 `InOut` 参数。 [开发者参考](../../dev/ir/11-simt.md) |
| `thread_idx(axis)`, `block_idx(axis)`, `block_dim(axis)`, `grid_dim(axis)` | 沿给定 Axis 返回 INT32 线程索引、块索引、块维度或网格维度。 |
| `lane_id()`, `veccore_id()` | 返回 INT32 物理 lane 编号或向量核编号。 |
| `lanemask_eq()`, `lanemask_le()`, `lanemask_lt()`, `lanemask_ge()`, `lanemask_gt()` | 返回相对调用 lane 比较得到的 INT32 物理 lane 掩码，包含非活跃 lane。第 31 位可使整数为负。 |

### 7.2 访存与原子操作

| API | 契约 |
| --- | ---- |
| `load(storage, indices, *, l1cache=None, l2cache=None)` | 从 GM 或 Vec 读取元素类型的标量。 |
| `store(storage, indices, value, *, l1cache=None, l2cache=None)` | 将同 dtype 元素写入 GM 或 Vec。无返回值。 |
| `atomic_add`, `atomic_sub`, `atomic_min`, `atomic_max`, `atomic_exch` | FP16、BF16、FP32 及 32/64 位有符号或无符号整数。 |
| `atomic_and`, `atomic_or`, `atomic_xor` | 32/64 位有符号或无符号整数。 |
| `atomic_cas` | FP32 及 32/64 位有符号或无符号整数。按位模式比较。 |

缓存选项仅用于 GM，省略时采用目标默认策略。`l1cache` 接受 `"cache"` 或
`"uncache"`。`l2cache` 取值取决于操作。

- load 接受 `nmfv`、`nmlv`、`nmprs`、`nmpref`、`nakeep`、`naclean`、`nadrop`、
  `idsfv`、`idslv`、`idsprs`、`idspref`、`exfv`、`exlv`、`exprs` 和 `expref`。
- store 和原子操作接受 `nmfv`、`nmlv`、`nmprs`、`nmred`、`naci`、`napw`、
  `napi`、`nared`、`wbhfv`、`wbhlv`、`wbhprs`、`wbhred`、`wtsfv`、`wtslv`、
  `wtsprs` 和 `wtsred`。

原子操作的通用签名为 `(storage, indices, value, *, l2cache=None)`。CAS 在 `value`
前增加 `compare`。min 和 max 另接受 `unsigned=False`。目标须已初始化且自然对齐，
操作数须与元素 dtype 一致。所有原子操作都返回更新前的标量。64 位原子操作仅用于
GM，其余类型可用于 GM 或 Vec。UINT 的 min 和 max 按无符号比较，`unsigned=True`
可对有符号整数载体采用无符号比较。

### 7.3 Warp 集合操作

| API | 契约 |
| --- | ---- |
| `vote_all(predicate)`, `vote_any(predicate)`, `vote_uni(predicate)` | 返回 BOOL，分别判断谓词是否全真、任一为真或全相同。 |
| `vote_ballot(predicate)` | 返回谓词为真的活跃 lane 的 INT32 位掩码。 |
| `shuffle_idx(value, index, *, width=32, bound=None)` | 读取子组内索引，索引按 width 取模。 |
| `shuffle_up(value, offset, *, width=32, bound=None)` | 从低 offset 个位置的 lane 读取。 |
| `shuffle_down(value, offset, *, width=32, bound=None)` | 从高 offset 个位置的 lane 读取。 |
| `shuffle_bfly(value, mask, *, width=32, bound=None)` | 从局部 lane 编号与 mask 异或选出的 lane 读取。 |
| `redux_add(value)`, `redux_min(value, *, unsigned=False)`, `redux_max(value, *, unsigned=False)` | 向各活跃 lane 返回归约结果。支持 FP16、FP32、INT32 和 UINT32。整数求和按 32 位回绕。 |

参与者由调用时的活跃 lane 决定。shuffle 保留输入 dtype，支持 FP16、FP32 和
32/64 位有符号或无符号整数。lane 控制量为 INT32，width 为 16 或 32。`bound`
为 `[0, width)` 内的常量。向上读取的源窗口为 `[bound, width)`，其他模式为
`[0, bound]`。省略时使用整个子组。源位置超出窗口时返回调用者自身的值，源 lane
不活跃时结果未定义。min/max 对 UINT32 使用无符号次序，`unsigned=True` 可对
INT32 位模式使用无符号比较。浮点归约遵循目标的归约顺序。

### 7.4 同步与诊断

| API | 契约 |
| --- | ---- |
| `syncthreads()` | 块内会合并建立访存顺序。放在分支和循环外。 |
| `threadfence()`, `threadfence_block()` | 目标线程的访存 fence，后者采用硬件定义的块级作用范围。两者均约束调用线程的访存顺序。 |
| `trap()`, `assert_(cond)` | 无返回值的运行时诊断。cond 必须为 BOOL。使用条件控制流保护非法地址。 |

### 7.5 标量数学与位操作

| API | 契约 |
| --- | ---- |
| `abs(value)`, `min(lhs, rhs)`, `max(lhs, rhs)` | FP32 绝对值、最小值及最大值。min/max 的一方为 NaN 时取另一数值。 |
| `exp(value)`, `log(value)`, `sqrt(value)`, `sin(value)`, `cos(value)` | FP32 自然指数、自然对数、平方根及正弦和余弦。角度以弧度计。 |
| `ceil(value)`, `floor(value)`, `rint(value)`, `round(value)` | 保留 FP32。依次向正无穷大、负无穷大、最近偶数或最近且中点远离零舍入。 |
| `pow(lhs, rhs)`, `fma(lhs, rhs, acc)` | FP32 幂和融合乘加。 |
| `div(lhs, rhs, *, precision="intrinsic")`, `rem(lhs, rhs)` | FP32 除法和截断余数。除法也接受 `"precision_0ulp_ftz_true"`。余数沿用被除数的符号。 |
| `prmt(lhs, rhs, selector)` | INT32 字节排列。selector 的低四个半字节各选择一个字节。编号 0–3 来自 rhs，4–7 来自 lhs。 |
| `mulhi(lhs, rhs, *, unsigned=False)`, `mul_i32toi64(lhs, rhs, *, unsigned=False)` | 输入为 INT32，分别返回乘积的高 32 位 INT32 或完整的 INT64 乘积。 |

### 7.6 类型转换

| API | 契约 |
| --- | ---- |
| `bitcast(value, dtype)` | 保留所有位。支持同位宽的 FP16/BF16/FP32 与 8/16/32/64 位有符号或无符号整数。 |
| `ftoi(value, *, dtype=None, rounding="z", unsigned=False)` | FP16/BF16/FP32 转 32 位整数，或 FP32 转 64 位整数。默认 INT32，始终饱和。 |
| `itof(value, *, dtype=None, rounding="r", unsigned=False)` | 32 位整数转 FP16/BF16/FP32，或 64 位整数转 FP32。默认 FP32。 |
| `ftof(value, dtype, *, rounding="r", saturate=False)` | 在不同的 FP16/BF16/FP32 类型之间转换，可设置有限值溢出时的饱和。 |

舍入选项 `r` 表示最近偶数，`a` 表示最近且中点远离零，`f` 向负无穷大，`c`
向正无穷大，`z` 向零。FP32 转 FP16 的 `ftof` 还接受 `o`，即舍入到奇数。
显式无符号整数类型使用无符号转换。对有符号载体，`unsigned=True` 按无符号解释整数位模式。
