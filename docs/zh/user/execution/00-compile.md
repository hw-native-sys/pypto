# 编译

> **旧 Python 接口示例：** 本页为兼容现有用法保留 `platform=` 调用，
> 这些调用会发出 `DeprecationWarning`；新代码应使用 `backend_type` 和
> `execution_mode`。参见[目标映射](../../dev/08-entry-points.md#迁移旧-platform-示例)。

从[加法示例](../architecture.md)看一次单芯片编译。你可以从 `@pl.jit` 函数调用 `kernel.compile(*args)`，让前端按样例参数的形状和类型生成 IR。已有 `@pl.program` 定义的程序时，直接调用 `ir.compile(program)`。

接下来，编译器改写 IR，分别生成编排代码和核内代码。对普通 Tile 核函数，PTOAS 把 `.pto` 转成 C++。编译返回的 `CompiledProgram` 记录产物目录和执行所需的信息。调用这个对象时，PyPTO 会按需构建或复用二进制文件，再把装配好的程序交给运行时 Simpler 执行。

## 编译并查看产物

<!-- doctest: setup -->
```python
import pypto.language as pl
import torch
from pypto.runtime import RunConfig

CFG = RunConfig(platform="__PLATFORM__")
torch.manual_seed(0)
A = torch.randn(128, 128, dtype=torch.float32)
B = torch.randn(128, 128, dtype=torch.float32)
```

<!-- doctest: run -->
```python
@pl.jit
def add(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        out[:] = pl.add(a, b)
    return out


out = torch.zeros(128, 128, dtype=torch.float32)
compiled = add.compile(A, B, out, config=CFG)

print("artifacts in:", compiled.output_dir)
assert compiled.platform == CFG.platform
assert compiled.param_names == ["a", "b", "out"]
```

`compile()` 的位置参数是 **kernel 自己的参数**，不是编译选项。`add.compile(skip_ptoas=True)` 会按 kernel 签名去绑定并抛出 `TypeError: got an unexpected keyword argument`；编译选项走 `config=RunConfig(...)`。

## 机制

### `ir.compile` 的参数

以下参数中，四个承担了大部分决策，其余的默认值你很少会动。它们全部是关键字参数 ——
只有 `program` 是位置参数。

| 参数 | 默认 | 决定什么 |
| ---- | ---- | -------- |
| `program` | — | 要编译的 `ir.Program` |
| `output_dir` | `None` | 产物落点；`None` 表示每次调用在 `PYPTO_PROG_BUILD_DIR` 或 `build_output` 下新建一个 `<name>_<YYYYmmdd_HHMMSS>_<random>`。时间戳便于阅读，随机尾缀保证并发编译互不覆盖，因此路径不可推导 —— 请读 `compiled.output_dir` |
| `strategy` | `Default` | pass 流水。`Default` 是唯一策略 |
| `dump_passes` | `True` | 每个 pass 之后的 IR 快照 —— 见下 |
| `backend_type` | `Ascend910` | pass 与 codegen 的目标（`Ascend910` / `Ascend950`） |
| `platform` | `None` | 产物面向的执行平台；必须与派发它的 worker 一致 |
| `skip_ptoas` | `False` | 为普通 Tile 核函数保留原始 `.pto`，跳过 PTOAS |
| `allow_reg_spill` | `False` | 设为 `True` 时允许生成的 A5 RegScope VF helper 发生寄存器 spill。其他目标和 SIMT helper 不受影响 |
| `verification_level` | `None` | `NONE` / `BASIC` / `ROUNDTRIP`；`None` 交给 `PYPTO_VERIFY_LEVEL`，否则 `BASIC` |
| `memory_planner` | `None` | `PYPTO` / `DSA_RP` / `PTOAS` —— 谁规划片上缓冲（[内存](../performance/05-memory.md)） |
| `diagnostic_phase` | `None` | 警告与性能提示在哪个阶段设门 |
| `disabled_diagnostics` | `None` | 关掉特定检查，而不是全部 |
| `profiling` | `False` | 逐阶段编译计时写入 `report/pipeline_profile.{txt,json}` |
| `distributed_config` | `None` | 按 rank 编译 HOST 级程序（[分布式](../distributed/index.md)） |
| `analyze_auto_scopes_for_deps` | `False` | 对 AUTO 作用域做编译器推导依赖 |
| `enable_pypto_l0c_double_buffer` | `None` | 旧版开关；PYPTO/DSA_RP 禁用自动 dbC，PTOAS 保留自动 dbC 且不受此开关影响 |
| `emit_source_loc` | `None` | 把 DSL 源位置带进发出的 `.pto` |
| `dump_ptoas_passes` | `False` | 同时 dump ptoas 自己的 pass IR |
| `runtime` | `None` | 面向哪个 Simpler 运行时 ABI —— `TENSORMAP_AND_RINGBUFFER` 或 `HOST_BUILD_GRAPH`。该目标决定 [Graph 片段](../language/01-functions.md)的执行路径。`None` 继承当前 `PassContext`。派发它的 worker 必须与之匹配 |

### Pass dump

`ir.compile` 默认保存快照。JIT 的 `kernel.compile` 默认关闭快照，可以通过 `config=RunConfig(dump_passes=True)` 开启。

| 值 | 效果 |
| -- | ---- |
| `False` / `PassDumpLevel.NONE` | 不出快照 |
| `True` / `PassDumpLevel.CONCISE` | 每个 pass 一份快照 |
| `PassDumpLevel.EXPLICIT` | 同上，并解析出隐式 tile layout 与分布式 window buffer |

它们落在 `<output_dir>/passes_dump/NN_after_<PassName>.py`，按执行顺序编号。[内存图](../tools/02-memory-map.md)读的正是 `EXPLICIT`；当问题是「哪个 pass 改了这个」时，你要的也是它。

### 产物目录里有什么

| 路径 | 内容 |
| ---- | ---- |
| `passes_dump/` | 逐 pass 的 IR 快照（当 `dump_passes` 要求时） |
| `ptoas/` | 每个 InCore 函数的 `.pto`，旁边是 ptoas 产出的 `.cpp` |
| `kernels/` | 核函数的 C++ 源码。跳过 PTOAS 时，普通 Tile 核函数只保留 `.pto` |
| `orchestration/` | 向 Simpler 提交任务的 C++ 代码 |
| `kernel_config.py` | 编排入口和核函数注册信息。普通 Tile 示例跳过 PTOAS 时不生成此文件 |
| `report/perf_hints.log` | 编译期性能提示（[性能](../performance/index.md)） |
| `report/pipeline_profile.*` | 逐阶段编译计时（当 `profiling=True`） |
| `dfx_outputs/` | 由 DFX 开关在**运行**时写出，不是编译产物 |

### `JITFunction.compile`

`kernel.compile(*sample_args, config=cfg)` 按 PROGRAM 契约完成特化与编译，不执行派发。
它返回缓存的 `CompiledProgram`；以相同特化和编译配置重复显式调用 `.compile()`，
会得到同一个对象。通过 `compiled(*args, config=cfg)` 或显式 worker 执行该对象。

直接 `kernel(*args)` 则要求先调用 `pypto.torch.init()` 并传入真实 NPU Tensor，
按 eager KERNEL 契约特化、编译并提交，其缓存项与 PROGRAM 编译分开。
它的可选 `config` 为 `CompileOptions`，不接受 `RunConfig`；主机 Tensor 和模拟器
执行应使用上述显式 program 路径。完整 eager 契约见
[kernel 模式](../../dev/runtime/kernel-mode.md)。

PROGRAM 产物暴露了完整的提取面，这正是直接驱动运行时的 harness 所需要的：`chip_callable`、`runtime_name`、`runtime_config`、`output_dir`、`platform`、`output_indices`、`param_names`、`orchestration_names`、`has_return`。实参编排不属于这个面 —— 交给 [`ChipWorker`](01-run.md#显式派发) 派发，它会替你完成。

`lower(*args)` 比它早停一站：只跑 pass 并返回 `Program`，不写任何产物 —— 也就意味着没有 `passes_dump/`。它适合 [torch codegen](../tools/01-torch-codegen.md)，那里要的就是 IR 本身；而[内存图](../tools/02-memory-map.md)读的是磁盘上的 dump，因此需要 `compile()`。

## 边界情况

| 现象 | 原因 | 修法 |
| ---- | ---- | ---- |
| **`TypeError: got an unexpected keyword argument`** | 编译选项被当位置参数传给了 `compile()` | 放进 `config=RunConfig(...)` |
| **worker 拒绝该产物** | 编译期 `platform` 与 worker 的不一致 | 用你将要派发的平台去编译 |
| **没有 `passes_dump/`** | `lower()` 不写产物；或 `dump_passes=False` | 改用 `compile()`，或传 `dump_passes=PassDumpLevel.EXPLICIT` |
| **内存图没东西可画** | `memory_planner=PTOAS` 跳过 `AllocateMemoryAddr`，dump 里没有偏移 | 改用端到端对比 |

> **`verification_level` 是调试杠杆，不是该常年调高的默认值。** 默认是 `BASIC` —— 除非 `PYPTO_VERIFY_LEVEL` 另有指定，因为该参数留 `None` 时会交给它。`ROUNDTRIP` 会额外重新解析每份 dump，明显更慢。怀疑 IR 畸形时调高，用完调回去。

## 参见

- [运行](01-run.md) —— 派发本页产出的东西。
- [Pass Manager](../../dev/passes/00-pass_manager.md) —— `strategy` 选择的那条流水。
- [调试](../tools/00-debugging.md) —— 读本页 dump 出来的 IR。
- [精度](../precision/index.md) —— 编译成功但数值不对时。
