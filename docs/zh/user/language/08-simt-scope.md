# SIMT 用户手册

## 1. 背景与使用场景

在 A5 上，`pl.simt_scope` 在 AIV 内核中启动一个线程块，执行标量 DSL 操作。
各线程独立计算索引、选择分支，并逐元素访问 GM 或 Vec。常见场景包括不规则索引、
warp 压缩和多线程更新计数器。批量搬运用 Tile 操作。规则计算也可用 Tile 或 RegScope
实现，可用相同输入比较性能。

线程块属于当前 AIV 调用。跨 AIV 核分工由外层程序负责。 [作用域](04-scopes.md) · [RegScope](07-reg-scope.md)

## 2. Quickstart

32 个线程各负责一列，仅在 `tid < valid` 时拷贝。传入已初始化的目标和 `[0, 32]`
范围内的整数 `valid`。例如 `valid=13` 时，拷贝第 0 到 12 列，第 13 到 31 列
保留原值。`InOut` 声明目标的原值会随调用传入。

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


@pl.jit
def copy(
    src: pl.Tensor[[1, 32], pl.FP32],
    dst: pl.InOut[pl.Tensor[[1, 32], pl.FP32]],
    valid: pl.Scalar[pl.INT32],
):
    return copy_aiv(src, dst, valid)
```

将示例保存为 `simt_copy.py`，追加以下代码编译并保留产物。在已分配的 A5 上传入
形状为 `[1, 32]` 的 FP32 张量，调用 `compiled(src, dst, 13, config=config)`，
可分别检查已拷贝的前缀和保留的尾部。

```python
from pypto.backend import BackendType
from pypto.runtime import ExecutionMode, RunConfig

config = RunConfig(
    backend_type=BackendType.Ascend950,
    execution_mode=ExecutionMode.ONBOARD,
    save_kernels_dir="build/simt-copy",
)
compiled = copy.compile(config=config)
```

仓库也提供带步长视图的拷贝示例，默认只编译。传入分配的设备编号即可执行并与
PyTorch 参考结果比较。 [带步长的 GM 拷贝](../../../../examples/a5/04_simt_strided_copy.py)

```bash
python examples/a5/04_simt_strided_copy.py --valid 257
task-submit --device auto --run \
  'python examples/a5/04_simt_strided_copy.py --device "$TASK_DEVICE" --valid 257'
```

## 3. 编程模式

1. 在作用域外准备输入、目标存储和视图。访问 Tensor 会直接读写 GM。使用本地 Tile
   时，先在 Vec 中加载或创建 Tile。
2. 将线程坐标映射为元素索引。对于 `dims=(X, Y, Z)`，线性索引为
   `x + X * (y + Y * z)`。用 `pl.range(linear, valid, X * Y * Z)`
   让每个线程按总线程数跨步处理，访存前检查逻辑边界。
3. 写回标量。离开作用域后，更新后的 Tile 可继续参加 Tile 操作或写回 GM。
   Tensor 别名可观察共享存储上的更新。先前保存的 Tile 别名保留原值，更新后的绑定
   用于后续计算。

不同线程的普通 store 应写入不同的地址。多个线程需要更新同一个元素时，使用原子操作。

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

- 在显式 `@pl.jit.aiv` 函数内使用 `with pl.simt_scope(dims=(x, y, z)):`。
  各维度为编译期正整数，乘积至多 2,048。线程和寄存器资源限制由编译器推导。
- 坐标查询使用 `pl.simt.Axis.X`、`.Y` 或 `.Z`，坐标和 lane 查询返回 INT32。
  每个 warp 有 32 个物理 lane。
- 作用域内的 Scalar 是线程私有的。将结果写入捕获的 Tensor 或 Vec Tile，
  供外层使用。存储分配和 Tile 操作放在作用域外。作用域不能嵌套，线程控制流使用
  结构化分支和循环，避免提前 `return`、`break` 或 `continue`。
- `pl.simt.load` 和 `pl.simt.store` 的每个逻辑维度传入一个整数或 INDEX 坐标。
  调用方保证索引范围及数据初始化。写入值与存储元素 dtype 一致，必要时显式用 `pl.cast` 转换。

标量访存支持 FP16、BF16、FP32，以及 8、16、32、64 位的有符号或无符号整数。
BOOL 和 INDEX 在这里用于计算。各集合操作、原子操作和数学接口的类型约束见第 7 节。

## 5. 编译选项

在 `RunConfig` 中使用 `BackendType.Ascend950` 和 `ExecutionMode.ONBOARD`。
`compile()` 可以在不占卡时生成源文件，设置 `save_kernels_dir` 保留产物。执行时
传入已分配的设备编号。CPU 模拟器不执行 SIMT 内核。 [编译选项](../execution/00-compile.md)

## 6. 同步接口

### 作用域边界

编译器根据 SIMT 作用域与外层 Tile 操作对存储的读写安排流水同步。Tile 搬运写入 Vec
后，SIMT 读取前需等搬运完成。SIMT 写入 Vec 后，消费该结果的外层 Tile 写回要等
SIMT 完成。编译器为这些外层依赖安排同步。

### 同一块内的线程同步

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
`threadfence()` 和 `threadfence_block()` 约束调用线程的访存顺序。读线程需要等
其他线程写完时，使用块内会合。跨 AIV 调用的依赖由外层程序处理。

Warp 集合操作在当前活跃 lane 之间交换寄存器值。块内通过内存交换数据时，用
`syncthreads()` 建立顺序。原子操作对同一地址的竞争更新进行串行化。消费者依赖
其他地址上的写入时，需要相应的同步协议。 [同步契约](../../dev/ir/11-simt.md)

## 7. API 参考列表

表中接口使用 `pl.simt.` 前缀，作用域入口为 `pl.simt_scope`。

### 7.1 作用域与坐标

| API | 契约 |
| --- | ---- |
| `pl.simt_scope(*, dims)` | 在 AIV 函数内执行一个线程块。维度见第 4 节。 |
| `launch(helper, *args, block_dims, result_param_indices=())` | 在可解析的 PyPTO 函数中显式调用 helper。结果索引从零起严格递增，对应 helper 的 InOut 参数。JIT 编写通常用作用域语法。 |
| `thread_idx(axis)`, `block_idx(axis)`, `block_dim(axis)`, `grid_dim(axis)` | 沿给定 Axis 返回 INT32 线程索引、块索引、块维度或网格维度。 |
| `lane_id()`, `veccore_id()` | 返回 INT32 物理 lane 编号或向量核编号。 |
| `lanemask_eq()`, `lanemask_le()`, `lanemask_lt()`, `lanemask_ge()`, `lanemask_gt()` | 返回相对调用 lane 比较得到的 INT32 物理 lane 掩码，包含非活跃 lane。第 31 位可使整数为负。 |

### 7.2 访存与原子操作

| API | 契约 |
| --- | ---- |
| `load(storage`, `indices, *, l1cache=None, l2cache=None)` | 从 GM 或 Vec 读取元素类型的标量。 |
| `store(storage`, `indices`, `value, *, l1cache=None, l2cache=None)` | 将同 dtype 元素写入 GM 或 Vec。无返回值。 |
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
| `shuffle_idx(value`, `index, *, width=32, bound=None)` | 读取子组内索引，索引按 width 取模。 |
| `shuffle_up(value`, `offset, *, width=32, bound=None)` | 从低 offset 个位置的 lane 读取。 |
| `shuffle_down(value`, `offset, *, width=32, bound=None)` | 从高 offset 个位置的 lane 读取。 |
| `shuffle_bfly(value`, `mask, *, width=32, bound=None)` | 从局部 lane 编号与 mask 异或选出的 lane 读取。 |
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
| `pow(lhs, rhs)`, `fma(lhs`, `rhs, acc)` | FP32 幂和融合乘加。 |
| `div(lhs`, `rhs, *, precision="intrinsic")`, `rem(lhs, rhs)` | FP32 除法和截断余数。除法也接受 `"precision_0ulp_ftz_true"`。余数沿用被除数的符号。 |
| `prmt(lhs`, `rhs, selector)` | INT32 字节排列。selector 的低四个半字节各选择一个字节。编号 0–3 来自 rhs，4–7 来自 lhs。 |
| `mulhi(lhs`, `rhs, *, unsigned=False)`, `mul_i32toi64(lhs`, `rhs, *, unsigned=False)` | 输入为 INT32，分别返回乘积的高 32 位 INT32 或完整的 INT64 乘积。 |

### 7.6 类型转换

| API | 契约 |
| --- | ---- |
| `bitcast(value, dtype)` | 保留所有位。支持同位宽的 FP16/BF16/FP32 与 8/16/32/64 位有符号或无符号整数。 |
| `ftoi(value, *, dtype=None, rounding="z", unsigned=False)` | FP16/BF16/FP32 转 32 位整数，或 FP32 转 64 位整数。默认 INT32，始终饱和。 |
| `itof(value, *, dtype=None, rounding="r", unsigned=False)` | 32 位整数转 FP16/BF16/FP32，或 64 位整数转 FP32。默认 FP32。 |
| `ftof(value`, `dtype, *, rounding="r", saturate=False)` | 在不同的 FP16/BF16/FP32 类型之间转换，可设置有限值溢出时的饱和。 |

舍入选项 `r` 表示最近偶数，`a` 表示最近且中点远离零，`f` 向负无穷大，`c`
向正无穷大，`z` 向零。FP32 转 FP16 的 `ftof` 还接受 `o`，即舍入到奇数。
显式无符号整数类型使用无符号转换。对有符号载体，`unsigned=True` 按无符号解释整数位模式。
