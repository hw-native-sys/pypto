# Worker 的环形缓冲区定容（Worker Ring Sizing）

Worker 在启动时确定环形缓冲区（ring）的容量。PyPTO 将
[`RunConfig`](../../../python/pypto/runtime/runner.py) 的三个 CHIP 容量字段通过
`Worker.init(runtime_env=...)` 传给 Simpler。Simpler 复制 `RuntimeEnv`，
按需分配存储。同一个分布式 Worker 下的所有程序和芯片 Worker 共用这组容量。
L3 Worker 在构造时单独设置 HOST 堆的大小。

## 在哪里设置容量

| 执行路径 | 设置容量的位置 |
| -------- | -------------- |
| 一次性 L2 或 L3 执行 | `compiled(*args, config=cfg)` 使用 `cfg` 创建 Worker |
| 复用 L2 Worker | `ChipWorker(config=cfg)` |
| 复用 L3 Worker | `compiled.prepare(config=cfg)` 或 `DistributedWorker(..., config=cfg)` |
| Torch 即时执行（eager）内核 | 直接向 `pypto.torch.init(...)` 传入容量参数 |

复用 Worker 时，可以省略容量字段或重复传入启动时的值。传入不同容量会触发
`ValueError`。修改容量时需创建新的 Worker，可以继续使用原来的编译产物。
即时执行内核的 Worker 由进程持有，修改容量时需启动新进程。

程序仍可通过 `CallConfig` 在每次派发时设置 [DFX 诊断](03-runtime-dfx.md)
和 Calendar PGO 模式。即时执行内核的每次提交都使用 `pypto.torch.init` 指定的设置。

## CHIP 字段与校验

| `RunConfig` 字段 | 每个环的计量单位 | 有效非零值 |
| ---------------- | ---------------- | ---------- |
| `ring_task_window` | 在途任务槽数 | `[4, INT32_MAX]` 范围内的 2 的幂 |
| `ring_heap` | 输出堆字节数 | `[1024, UINT64_MAX]` 范围内的 1024 倍数 |
| `ring_dep_pool` | 依赖边条目数 | `[4, INT32_MAX]` |

标量应用于全部四个作用域深度。列表或元组必须包含四个整数，依次对应环 0 到 3。
在 `RunConfig` 中，`None` 表示不设置整个字段，列表或元组中的零值表示对应环
使用运行时默认值。标量零和布尔值无效。重复指定某个字段时，将标量展开为四项后，
每一项都必须与启动时一致，包括零值。

`RunConfig` 在构造时检查输入。Simpler 的 `RuntimeEnv.validate()` 还会校验
原生运行时的限制，包括任务窗口的上限。`pypto.torch.init` 接受正整数容量或 `None`，
并在占用进程执行模式前校验原生容量约束。

## 复用 L2 Worker

对于按默认模拟器目标编译的单芯片程序，以下示例在一次性执行和复用 Worker 时使用相同容量。

```python
from pypto.runtime import ChipWorker, RunConfig

cfg = RunConfig(ring_task_window=128, ring_heap=8 * 1024 * 1024, ring_dep_pool=256)
compiled(*args, config=cfg)

with ChipWorker(config=cfg) as worker:
    worker.run(compiled, *args)
    worker.run(compiled, *args, config=RunConfig(enable_scope_stats=True))
```

通过 `CompiledProgram.from_dir(...)` 一次性重放时可以换用另一组容量，无需重新编译。
板端泳道图采集所用的依赖捕获子进程与设备执行使用相同的容量。

## 设置 L3 HOST 堆容量

`RunConfig(l3_heap_ring_size=2 << 30)` 将每个 HOST 堆环的容量设为 2 GiB。
PyPTO 将该值传给 Simpler 根 Worker 的构造参数 `heap_ring_size`。该参数只接受一个
64 位无符号整数，单位为字节。`None` 使用 Simpler 默认值（当前每个环为 1 GiB），
`0` 禁用该堆。CHIP 的 `ring_heap` 设置不影响 HOST 分配。

HOST 的 `pl.create_tensor` 分配共用本次 Run 的隐式作用域。估算堆容量时应计入所有
实际执行的迭代。例如，连续分配五次 256 MiB，所在环至少需要 1.25 GiB。还需为
其他存活的分配和可能重叠的 Run 预留空间。

如果程序将结果写入 `out`，请在启动 Worker 前在 CPU 共享内存中分配
`x`、`y` 和 `out`。两种调用方式都传入这三个张量。

```python
from pypto.runtime import RunConfig

cfg = RunConfig(l3_heap_ring_size=2 << 30)
compiled(x, y, out, config=cfg)

with compiled.prepare(config=cfg) as worker:
    worker.run(compiled, x, y, out)
```

## 共享 L3 Worker

当预填充（prefill）和解码（decode）共享 KV 缓存等常驻数据时，
选择能容纳两个程序的容量，在准备 Worker 时传入一次即可。

```python
from pypto.runtime import RunConfig

cfg = RunConfig(ring_task_window=[256, 128, 64, 0])
with prefill.prepare(config=cfg, extra_compiled=[decode]) as worker:
    worker.run(prefill, *prefill_args)
    worker.run(decode, *decode_args)
```

增加容量前，先用[作用域统计](../user/performance/05-memory.md)检查各层的用量峰值。
