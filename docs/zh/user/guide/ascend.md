---
hide:
  - footer
---

# 昇腾后端

[入门例子](../entry-points.md)用一行 `pl.add(a, b)` 表达加法。到了昇腾芯片上，还要确定谁来算、数据放哪里、什么时候可以开始读。编译器靠后端提供的芯片信息做这些决定。因此在运行 Pass 时就要知道目标芯片。

保留入门例子的 `add` 和三个张量，把编译部分换成下面几行，明确指定 A2/A3 模拟器。

```python
from pypto.backend import BackendType
from pypto.runtime import ExecutionMode, RunConfig

cfg = RunConfig(backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.SIM)
compiled = add.compile(a, b, out, config=cfg)
print(compiled.platform)  # a2a3sim
```

`backend_type` 决定编译时采用哪种芯片的指令和资源限制。`execution_mode` 选择模拟器还是实际设备。`Ascend910` 对应 A2/A3，`Ascend950` 对应 A5。换芯片后要重新选择目标并编译。可对照[编译选项](../execution/00-compile.md)和[昇腾后端添加的 Pass](../../../../src/backend/ascend/ascend_lowering_passes.cpp)。

## AIC 和 AIV

**逐元素加法和矩阵乘法用的计算单元不同。** 向量核（AIV）擅长逐元素加法，矩阵核（AIC）负责矩阵乘法。打开加法的 `compiled.output_dir`，普通向量核的源码在 `kernels/aiv/`。如果换成 `a @ b + bias`，一项计算就可能需要两种核。

看[混合核示例](../../../../examples/kernels/09_mixed_kernel.py)中 `mixed_matmul_bias` 的计算区域。这里 `M = 128`，结果是 128 行、128 列。

```python
acc = pl.matmul(a, b, out_dtype=pl.FP32)
for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
    half = pl.aiv_shard(acc)
    row = lane * (M // 2)
    out[row : row + M // 2, :] = pl.add(half, bias[row : row + M // 2, :])
```

AIC 算出矩阵乘积 `acc`。两个 AIV 按行分工，编号 0 处理第 0–63 行，编号 1 处理第 64–127 行。`pl.aiv_shard(acc)` 取出当前 AIV 的半块结果。偏置和输出切片也要跟着 `row` 移动。若只有下半张矩阵加错了偏置，先检查第二个 AIV 读的是不是后 64 行。

[混合核教程](../tutorials/03-mixed-kernel.md)还演示了按列切分。[核组结构](../../reference/pto-isa/00-cluster_architecture.md)解释了这几种核如何协作。[混合核拆分](../../dev/passes/26-expand_mixed_kernel.md)展示了它们在 IR 中的样子。

## L1、L0 和 UB

逐元素加法把输入从全局内存（GM）搬到向量核的统一缓冲区（UB），在 UB 里读写 Tile，再把结果写回 GM。代码里 UB 叫 `Vec`。矩阵乘法走另一条路，先到 L1，再把左右操作数放到各自的 L0 缓冲区。

| PyPTO 名称 | 芯片上的位置 | 这里放什么 |
| ---------- | ------------ | ---------- |
| `Mat` | L1 | 从全局内存读入的矩阵块 |
| `Left`、`Right` | L0A、L0B | 矩阵乘法的左、右操作数 |
| `Acc` | L0C | 矩阵乘法的累加结果 |
| `Vec` | UB | 向量操作的输入、临时值和结果 |

把表对照到[64 × 64 矩阵乘法](../../../../examples/basics/05_matmul.py)中的这段代码。

```python
tile_a_l1 = pl.load(a, [0, 0], [64, 64], target_memory=pl.MemorySpace.Mat)
tile_b_l1 = pl.load(b, [0, 0], [64, 64], target_memory=pl.MemorySpace.Mat)
tile_a_l0a = pl.move(tile_a_l1, target_memory=pl.MemorySpace.Left)
tile_b_l0b = pl.move(tile_b_l1, target_memory=pl.MemorySpace.Right)
tile_c_l0c = pl.matmul(tile_a_l0a, tile_b_l0b)
pl.store(tile_c_l0c, [0, 0], c)
```

`pl.load` 从全局内存读入矩阵块，`pl.move` 在片上搬运，`pl.matmul` 的结果落到 `Acc`。如果亲手写 Tile 后，矩阵乘法提示操作数空间不对，检查是否把两个 `Mat` 块直接传给了 `pl.matmul`，漏了中间两行 `pl.move`。

参见[内存与数据搬运](../language/03-memory.md)和[片上内存空间推断](../../../../src/ir/transforms/infer_tile_memory_space_pass.cpp)。

## 指令同步

加法只有一个任务，为什么还需要同步？同一个核里，读入、计算和写回由不同的硬件流水线处理。读入尚未完成时，加法就不能使用输入。写回尚未完成时，后面的计算也不能覆盖它正在读取的结果。

在本页开头的加法完整编译后，可以查看 PyPTO 请求 PTOAS 使用的同步策略。以下代码接在 `compiled = add.compile(...)` 后面。

```python
import json

for path in (compiled.output_dir / "ptoas").glob("*.json"):
    info = json.loads(path.read_text())
    print(path.name, info["sync_strategy"], info["ptoas_flags"])
```

默认加法应看到 `event` 和 `--enable-insert-sync`。PyPTO 传递同步策略，PTOAS 在生成核内代码时插入相应同步。这里读到的是编译选项。要看实际生成的代码，打开同名的 `.cpp`。`BUFID` 策略只适用于 A5，切换到它之前先确认编译目标。

如果两个独立任务先后顺序不对，应检查[任务依赖](../tasks/00-model.md)。如果是一个核内的数据搬运和计算互相覆盖，才需要进一步查[同步资源](../../dev/backend/01-sync_resources.md)、[策略检查](../../../../python/pypto/backend/_sync_strategy.py)和[硬件资源定义](../../../../src/backend/ascend/ascend_sync_resources.cpp)。

## 内存容量

一块 128 × 128 的 FP32 数据占 `128 × 128 × 4 = 65,536` 字节，即 64 KiB。两份输入和一份输出如果同时占用三个独立的 UB 缓冲区，就需要 192 KiB。这个数已经超过当前 A2/A3 后端给单个 AIV 的可用预算。

可以直接查询本地安装的 PyPTO，不用连接设备。下面三列依次是后端名称、单个 AIV 的 UB 容量和单个 AIC 的 L0C 容量，后两列单位是 KiB。

<!-- doctest: run -->
```python
from pypto import ir
from pypto.backend import Backend910, Backend950

for target in (Backend910.instance(), Backend950.instance()):
    ub = target.get_mem_size(ir.MemorySpace.Vec)
    acc = target.get_mem_size(ir.MemorySpace.Acc)
    print(target.get_type_name(), ub // 1024, acc // 1024)
```

按当前[芯片资源定义](../../../../src/backend/common/soc.cpp)，预期为 `910 184 128` 和 `950 240 256`。这是编译器可用于规划的容量。UB 已经扣除了顶部保留区，不能再把整张芯片上所有核的容量加起来给单个核用。

**那入门加法怎么放得下？** 三个 Python 张量位于全局内存，片上占用取决于同一时刻还要用的 Tile。一个输入块最后一次被读取后，如果指令允许结果覆盖它，编译器就有机会复用这块空间。要知道具体复用了哪一块，查看[内存图](../tools/02-memory-map.md)中的地址和生命周期。

发生容量溢出时，先找同时存活的大块数据和跨核通信预留区。比如把 128 行分成两次各处理 64 行，单块就从 64 KiB 降到 32 KiB。拆分后记得让第二次读写从第 64 行开始。容量检查见[地址分配实现](../../../../src/ir/transforms/allocate_memory_addr_pass.cpp)和 [910](../../../../tests/ut/backend/test_backend_910.py)、[950](../../../../tests/ut/backend/test_backend_950.py) 的容量测试。

---

[上一页 编译管理](build.md) · [架构图](../../index.md) · [下一页 编译调试与分析](debug.md)
