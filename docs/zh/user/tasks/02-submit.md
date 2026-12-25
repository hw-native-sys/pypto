# 声明一条边

给一次派发起个名字，好让后面的任务等它。

> **前置**：[依赖模型](00-model.md) 与 [运行时作用域](01-scopes.md)。

## Concept

普通的 kernel 调用也会成为任务，但你拿不到它的句柄。要声明一条推导够不着的边，你需要一个 **TaskId** —— 指代某一次派发的句柄 —— 以及把它作为依赖交给后续任务的办法。

根据任务的声明方式选择写法。

| 写法 | 可用于 | 命名的是 |
| ---- | ------ | -------- |
| `with pl.at(level=..., deps=[...]) as tid:` | `@pl.jit` 与 `@pl.function` | 一个内联区域 |
| `with pl.spmd(n, deps=[...]) as tid:` | `@pl.jit` 与 `@pl.function` | 一个内联的多 block 区域 |
| `result, tid = pl.submit(self.kernel, ...)` | `@pl.program` 类 | 类中声明的方法 |
| `result, tid = pl.submit(stage, ...)` | `@pl.jit` 或 `@pl.jit.host` | 已命名的 JIT 函数 |

两种作用域写法用 `as` 绑定 TaskId，两种 `pl.submit` 写法直接返回 TaskId。四种写法都支持 `deps=`。
在 `@pl.jit` 函数中，可以用 `pl.submit(stage, x, y, deps=[first_done])` 提交 `@pl.jit.graph`
函数。在 `@pl.jit.host` 中，可以用 `pl.submit(publish, data, worker=rank, deps=[read_done])`
提交 CHIP 编排。

**显式边与手动作用域无关。** `deps=` 与自动跟踪是叠加的 —— 最终等待集合是两者的并集 —— 所以显式边待在普通的 auto 作用域里完全正常。在那里把它当作精修工具，补上推导够不着的那一条边；只有当你想要整张图时才动用 [`pl.manual_scope`](01-scopes.md)。

## Quickstart：auto 作用域里的一条显式边

```python
import pypto.language as pl

@pl.jit
def two_stage(
    x: pl.Tensor[[256, 128], pl.FP32],
    scratch: pl.Out[pl.Tensor[[256, 128], pl.FP32]],
    out: pl.Out[pl.Tensor[[256, 128], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP) as first:
        scratch[:] = pl.add(x, x)
    with pl.at(level=pl.Level.CORE_GROUP, deps=[first]) as second:
        out[:] = pl.add(scratch, scratch)
    return scratch, out
```

| 元素 | 含义 |
| ---- | ---- |
| `as first` | 绑定该区域的 TaskId —— 后续任务点名用的句柄 |
| `deps=[first]` | 本区域等待那个生产者，无论 OverlapMap 推没推出这条边 |

注意这里没有 `manual_scope`。`deps=` 是加在正常跟踪之上的，不是取而代之。

## Mechanics

### 把 `pl.at` 当作任务边界

每个 `pl.at` 区域就是一次派发，所以用 `as tid` 绑定它就拿到了它的 TaskId。依赖相关的关键字有：

| 关键字 | 用途 |
| ------ | ---- |
| `deps=[...]` | 本区域必须等待的 TaskId 标量／数组 |
| `no_dep_args=[...]` | 退出跟踪的张量 —— 见 [精修依赖图](03-tuning.md) |
| `dumps=[...]` | 标记为选择性 dump 的张量 |
| `allow_early_resolve=True` | 调度提示 —— 见 [精修依赖图](03-tuning.md) |

`pl.at` 没有 `predicate=`。需要带谓词的区域请用 `pl.spmd` 或某种 submit 写法。

### 把 `pl.spmd` 当作任务边界

`pl.spmd(n)` 作为放置构造在 [作用域与放置](../language/04-scopes.md) 里已有说明；它同样是一次派发，所以也能用同样的方式命名一个任务：

```python
with pl.spmd(4, name_hint="stage1") as first:
    ...
with pl.spmd(4, name_hint="stage2", deps=[first]) as second:
    ...
```

它接受 `deps=`、`predicate=` 与 `allow_early_resolve=`，这使它成为唯一带派发谓词的内联写法。

**三种形式都接受 `deps=` 和 `resource_deps=`。** 用 `as` 绑定拿到的是*本次*派发的 TaskId，只有当后续任务需要引用它时才需要；裸 `with pl.spmd(4, deps=[...]):` 与 `for i in pl.spmd(4, deps=[...]):` 同样可以声明依赖边，只是不给自己命名。

### A5 资源依赖（`resource_deps`）

在 A5 上使用 `runtime="host_build_graph"` 时，如果任务可能占核等待对端，
可以在独立的 `pl.spmd`、`pl.submit` 或 `pl.spmd_submit` 上声明资源依赖。

```python
with pl.spmd(TP_SIZE, name_hint="engram_allgather",
             deps=[published], resource_deps=[comm_ready]):
    ...
```

Gather 通过 `deps=[published]` 等待本卡分片发布完成，可以与 `comm_ready` 指向的上一轮 Mesh 重叠执行。
即使 Gather 占核等待，调度器也会确保 Mesh 及其前驱能够继续执行。
资源边不增加设备等待，不保证数据可见性，也不延长张量生命周期。
谓词数据的生产者仍须放入 `deps=`。

资源边两端必须是同卡、同一 Calendar 调度阶段的普通内核任务，且前驱须先提交。
Graph 调用、录制的 Graph 内部任务、空任务屏障和 L3 HOST 派发不支持资源边。
SPMD 的 block 数为零时，编译器生成的屏障句柄仍保留该任务的完成依赖。
由于空任务不占用计算核，代码生成器会从资源前驱列表中排除该句柄。
空列表、列表中的 `None` 和循环初始的无效句柄都不会产生资源边。没有有效资源前驱时，走普通提交路径。
同一[顶层 Calendar 桶](../execution/01-run.md)下的资源边集合须保持一致。
模型侧须保证跨卡收发匹配，并在复用信号前将其复位。

在 `pl.submit` 和 `pl.spmd_submit` 中，`resource_deps` 是派发关键字。若内核有同名形参，请按位置传入。

### `pl.submit`

用于写成 `@pl.program` 类、kernel 预先声明的程序：

```text
result, tid = pl.submit(self.kernel, *kernel_args, deps=[...], resource_deps=[...], dumps=[...],
                        allow_early_resolve=False, timing_slot=N, predicate=(...))
```

在程序类中，用 `self.<kernel>` 引用方法。方法名后面传 kernel 的实参，派发选项使用关键字参数。

显式传入被调函数的所有参数，包括 `Out` 张量。需要临时输出时用 `pl.create_tensor(...)` 分配。
省略尾部 `Out` 参数会在解析时触发实参数量错误。

可用的解包形状：

```python
a, tid = pl.submit(self.k1, x, out)          # 结果与 TaskId
res    = pl.submit(self.k1, x, out)          # 整个扁平元组绑到一个名字
```

对那个扁平元组做下标取到的 TaskId **不能**喂给 `deps=` 或 `resource_deps=` —— 依赖必须是 TaskId 变量或 TASK_ID 数组元素，所以要按名字绑定。

### `pl.spmd_submit`

SPMD 版本：一个编排任务，由运行时在 `core_num` 个逻辑 block 上展开，每个 kernel 通过 `pl.tile.get_block_idx()` 读自己的下标。它仍然只返回一个生产者 TaskId，因此整个展开可以作为一条依赖被点名。

```python
a, tid = pl.spmd_submit(self.k1, x, out, core_num=8)
```

`pl.spmd_submit` 同样要求显式传入输出，省略时会触发实参数量错误。

`core_num` 是**必需的关键字** —— 位置槽属于 kernel。`sync_start`（默认 `False`）要求所有 block 原子启动。`deps=`、`resource_deps=`、`allow_early_resolve=`、`timing_slot=` 与 `predicate=` 的行为与 `pl.submit` 完全一致。

### Device timing slot

在 worker 启动前设置 `SIMPLER_DEVICE_STRACE_ENABLE=1` 即可采集设备计时。
`benchmark()` 会自动开启采集。

`timing_slot=N`（`N` 必须是 `0` 到 `15` 的整数文本）把一个 task 标记为 device timing 的成员。runtime 对每个 slot 输出一个 span：同 slot 所有 task 的最早 dispatch 到最晚 completion。把两个相关的 task 标到同一个 slot，就可以测量二者合成的 device 区间；warmup 与对齐 barrier 不标记即可排除：

```python
_, barrier_tid = pl.submit(self.warmup_barrier, signal)
mid, _ = pl.spmd_submit(self.stage_a, x, core_num=N, deps=[barrier_tid], timing_slot=0)
out, _ = pl.spmd_submit(self.stage_b, mid, w, core_num=N, deps=[barrier_tid], timing_slot=0)
```

产生的 trace span 名称为 `chip.run.runner_run.device_wall.task_slot_0`。slot 只在单个 device 时钟域内有效；L3 汇总应取各 rank duration 的最大值，不能相减不同 device 的时间戳。

### 分布式 HOST 编排里的 `pl.submit`

在分布式程序的 HOST 级编排函数（`@pl.function(level=pl.Level.HOST,
role=pl.Role.Orchestrator)`）里，`pl.submit` 以同样的方式命名一次 chip 派发 —— 但 TaskId 由
L3 运行时的不透明任务句柄（`TaskHandle`）背书，每个 `deps=[producer]` 条目下译为
`TaskArgs.add_dep_wait(producer)`，只约束执行顺序，不延长 producer 资源的生命周期。
Simpler 根据提交的张量及其读写方式推导依赖。仅共享通信域不会产生依赖。
如果张量实参没有表达通信协议要求的顺序，请用 `deps=` 显式声明。
例如，两个 rank 各自用一个窗口发送，用另一个窗口等待对端通知。
如果发送还要等计算结果，等待任务可能先入队，导致双方都无法发送。
此时应让每个 rank 的等待任务依赖本地发送任务。

```python
_sent, send_task = pl.submit(
    self.send_orch, x, send_dst, send_signal, echo, peer, worker=rank
)
_received, recv_task = pl.submit(
    self.recv_orch, recv_dst, recv_signal, out, worker=rank, deps=[send_task]
)
```

这条边只约束本地两次派发的先后顺序。对端仍须发出通知，等待才能结束。

HOST 向 CHIP 提交任务时必须显式指定逻辑 worker，单卡也要写 `worker=0`。
提交时还要传入全部实参，包括可写张量。

- **`deps=` 可选。** `core_num`、`sync_start`、`allow_early_resolve` 与 `predicate=`
  在 L3 没有对应物，会被拒绝；`pl.spmd_submit` 同样在 HOST 级不可用。

### 用 TaskId 数组做扇入

一个 TaskId 只指代一个任务。要等待**一组**任务 —— 比如一个循环产出的全部生产者 —— 把它们收进一个 `pl.TASK_ID` 的 `pl.array`，再把数组本身作为依赖传入：

```python
tids = pl.array.create(branches, pl.TASK_ID)
for branch in pl.parallel(branches):
    out, tid = pl.submit(self.producer, data, branch, out)
    tids[branch] = tid
out, _ = pl.submit(self.consumer, data, out, deps=[tids])
```

`deps=` 既接受标量也接受数组，所以消费者会等待循环创建的每一个生产者。记住数组更新是重绑定 —— 在循环内数组和其他携带值一样。见 [控制流](../language/02-control-flow.md)。

## 边界情况

> **致命陷阱：** `deps=` 给你的**只有**这条显式边。它不蕴含手动作用域，手动作用域也不蕴含任何边。把这两件事混为一谈 —— 以为 `manual_scope` 会给里面的语句定序 —— 得到的是一个什么顺序都没有的区域。

| 症状 | 可能原因 | 修复 |
| ---- | -------- | ---- |
| **`pl.submit(...) first argument must be a self.<kernel> method reference`** | 程序类中直接使用了方法名 | 在类中传入 `self.kernel` |
| **`pl.submit is a DSL parser construct and cannot be called directly`** | 在被装饰函数体外使用 | 移进被装饰的函数体内 |
| **`unpacks 1 result value(s) but kernel returns 0`** | kernel 写的是 `Out` 参数且没声明返回类型 | 只解包 kernel 真正返回的东西，或给它加上返回类型 |
| **`deps= entries must be a TaskId variable`** | TaskId 是对扁平 submit 结果做下标得到的 | 把 TaskId 绑定到独立的名字再传 |
| **`pl.spmd(..., deps=[...]) cannot be nested inside pl.cluster()`** | 嵌套在 cluster 内的 `pl.spmd` 会被展开进 Group 函数，不会产生可挂依赖边的任务 | 去掉 `pl.cluster()` 包装 —— 独立的 `pl.spmd` 自带隐式 cluster，且接受 `deps=` |
| **`core_num` 缺失** | 它是 `pl.spmd_submit` 的必需关键字 | 传 `core_num=N`；位置槽是 kernel 的实参 |
| **`requires every callee argument, including Out/InOut tensors`** | 分布式 HOST submit 省略了 `Out`/`InOut` 实参 | 传入被调方的每一个实参 —— L3 不分配输出 |
| **消费者只等到了循环的最后一个生产者** | 复用了一个 TaskId 而没有收集 | 收进 `pl.TASK_ID` 的 `pl.array` 并把数组传入 |
| **auto 作用域里显式边似乎被忽略** | 并没有 —— 等待集合是并集 | 去别处找**缺失**的边，而不是被丢弃的边 |

## 配套示例

| 示例 | 展示 |
| ---- | ---- |
| `examples/orchestration/01_task_graph.py` | 一条推断出的边与一条声明的边并排对照 |
| `examples/orchestration/02_vector_dag.py` | 三个 InCore kernel 由一个入口连成 DAG |
| `examples/orchestration/04_phase_fence_dep_compression.py` | 四个扇出阶段，每一级用上一级的整个 TaskId 数组设门 |

## See Also

- [运行时作用域](01-scopes.md) —— 自动跟踪在哪里开、在哪里关。
- [精修依赖图](03-tuning.md) —— `predicate=` 与 `allow_early_resolve=`。
- [控制流](../language/02-control-flow.md) —— 携带值，TaskId 数组正是其中一种。
- [编译期指令](../language/05-directives.md) —— `dumps=` 所喂给的 dump 标记。
