# 异步传输校验（Async Transfer Validation）

`pld.tensor.put_async` 和 `pld.tensor.get_async` 在 A5 后端下降为按 dtype 后缀命名的
外部 helper 调用（`pypto_urma_{put,get}_async_<dtype>`）。同一模块中每个实际使用的方向和
dtype 组合只生成一个函数。该函数使用 IR `engines` 字段申请的 URMA workspace，通过运行时
提交请求，无需轮询。所属任务负责完成跟踪。提交时会注册该请求的完成条件，因此后续以目标为
输入的任务要等传输完成后才会被释放。
远端端点（`put_async.dst` 或 `get_async.src`）必须是窗口绑定的 `DistributedTensor`。
本地端点（`put_async.src` 或 `get_async.dst`）可以是普通 `Tensor`，也可以是另一通信域的
`DistributedTensor`。两端都必须采用稠密行主序（dense row-major）布局。
调用方需提供 URMA 可访问的内存；该接口不会自动注册 MR 或引入暂存。
结果保留 `dst` 的类型并与其共用存储；算子返回不代表传输完成。

adapter 符号与 C++ 元素类型复用公共 dtype 转换。

- Python builder 要求 `engine=pld.CommEngine.URMA`（也是默认值）。
  整数、浮点数、布尔值、字符串及其他枚举在整数转换前即被拒绝。
  原始 IR 将 engine 存储为整数 `1`。
- `peer` 必须是整数/index 标量。负的常量 rank 会被拒绝；
  该检查不保证通信域内运行时 rank 的边界合法。
- `dst_offsets`、`src_offsets` 和 `shape` 必须一起提供。区域在两端都必须连续：
  跳过传输形状开头已知等于一的维度，再要求第一个非单元素维度之后的各维取满。
  动态长度可能大于一，因此不能跳过。
  所以 `[16, 64]` 中的 `[1, 32]` 和 `[2, 4, 64]` 中的 `[1, 2, 64]` 连续，
  而对应的 `[2, 32]` 和 `[2, 1, 64]` 不连续。

## 张量 PUT 和 GET 的设备端参数校验

PyPTO 编译器的 Debug 构建默认开启校验，Release 和 RelWithDebInfo 构建（定义了
`NDEBUG`）默认关闭。可用 `passes.get_default_urma_debug_checks()` 查询当前安装包的默认值。
使用 Release 安装包排查问题时，可在编译程序时显式打开校验。

```python
from pypto import passes

with passes.PassContext([], urma_debug_checks=True):
    compiled = program.compile(config=cfg)
```

开启校验后，生成的代码会在提交前逐维检查原始偏移和传输长度。例如，每行有 64 个元素时，
从列偏移 50 开始传输 32 个元素会跨行。即使下一行仍在分配范围内，校验也会拒绝该请求。
helper 会检查 peer 是否有效、workspace 是否存在、字节数是否合法、基址加偏移是否溢出，
以及两端视图和远端窗口是否越界。校验失败时通过任务上报 `ASYNC_COMPLETION_INVALID`。
若派发参数指针为空，则在读取上下文前触发 trap。

设置 `urma_debug_checks=False` 后，调用方须提供有效的 workspace，确保 peer 位于通信域内且
不是本卡。两端区域都必须连续且逐维合法，传输字节数须为元素大小的正整数倍。
偏移、长度和地址必须可表示，两端视图与远端窗口的容量必须足够。
违反这些前置条件可能读写错误地址，且无法保证报错。

该选项独立于 IR 验证等级，仅作用于上述两个张量算子。Tile 算子、session 等待、
任务完成登记和运行时提交失败处理均保持不变。JIT 缓存区分两种模式。
重放已保存的二进制会沿用编译时的模式，切换模式需要重新编译。

## A5 URMA 显式会话的连续 GET 与 PUT

使用远端窗口（GET 的源或 PUT 的目标）所在 URMA 域的 session。每次提交返回目标别名和一个事件。
两个端点必须是形状和数据类型相同的连续行优先 ND 视图。降低时直接使用视图偏移。
显式步长在非单例维度上必须是静态的，且与紧密排列一致。对于形状为 `[1, 32]` 的视图，
`[32, 1]` 和 `[64, 1]` 均合法。形状改为 `[2, 32]` 时，后者会产生行间空隙，因此被拒绝。

`pld.tensor.get_async_event(dst, peer, src, session)` 读取对端的 `src`。
`pld.tensor.put_async_event(dst, peer, src, session)` 写入对端的 `dst`。
远端区间须完整落在该 peer 的注册内存区中。本地端点可以是普通 GM 或其他通信域的窗口。

[MaterializeAsyncSessions](passes/43-materialize_async_sessions.md) 为每个实际发起传输的物理 session
分配一个 2 KiB 的 UINT8 Vec tile。ISA 可以在 UB 中暂存 32 个单 SGE 工作队列条目（WQE），
再通过 MTE3 将其搬到发送队列。这个 tile 仅保存队列条目，数据直接在 GM 端点间传输。
两个方向都无需传入 GM 描述符参数。

PTOAS 使用规划好的 tile 构造 session。生成的 C++ 辅助函数沿用当前 session 的策略，
调用 `TPUT_ASYNC` 和 `TGET_ASYNC` 的连续 Tensor 重载。任务接管完成时使用 Simpler 对应的 Tensor 请求。
在 [PTOAS #1893](https://github.com/hw-native-sys/PTOAS/issues/1893) 支持前，这样可以在不同控制流路径上保持策略更新的顺序。

### Session 策略

`s.set_config(...)` 与 `pld.system.set_session_config(s, ...)` 是同一条有序的原地写入。
别名共享更新。每次调用都替换完整策略，省略字段恢复为 `OneCqe`、`Immediate` 和 `UINT32_MAX`。
显式 `batch_size` 范围为 `[0, INT32_MAX]`，延迟提交时必须为正数。
设置策略保留队列游标、累计计数和已暂存的请求。

若同一逻辑句柄的配置在任何 PUT 或 GET 使用前就被覆盖，编译器只保留最后一次写入，位置不变。
通过别名配置或调用 `s.set_config()` 重置时也适用。其他逻辑句柄的提交使用各自的配置。

IR 使用 PTO-ISA 的编号（`NoCqe = 0`、`OneCqe = 1`、`Final = 2`）。省略 `cqe_policy` 时使用 `OneCqe`。

- `cqe_policy` 控制完成事件。`OneCqe` 逐笔等待。`NoCqe` 不产生可等待的事件，
  由同一 session、同一队列上携带数据的 `Final` 覆盖。等待资格由提交时的策略决定。
- `submit_mode` 控制发布时机。`Immediate` 立即发布，`Defer` 在每次提交时按当前阈值检查累计数，
  `DeferAndSubmit` 随本次提交发布整个批次。设置策略和等待都不会发布请求。
- 只有在到达提交点的所有路径上都未配置过 session 时，才能使用 `defer_wait_event`。
  即使显式重置为默认值，可等待事件也须使用 `wait_event`。

分支或循环结束后，各路径的 `batch_size` 和 `submit_mode` 可以不同，也可以分别使用
`OneCqe` 和 `Final`。调用方须确保每条路径都在等待前发布批次。若部分路径使用 `NoCqe`，
其余路径产生可等待事件，则须在下一次传输前重新调用 `set_config`。

配置适配器将 CQE 策略和提交模式直接转换为对应的 PTO-ISA 枚举，并在编译期检查编号是否一致。
这样可以避免依赖 `.rodata` 中的查找表，因为 A5 仅打包 `.text` 段（见 #3808）。
PUT 和 GET 以引用传递 session，不在每次提交时重复写入策略。

### 完成与可见性

对于原生 GET 和 PUT，Simpler 将完成队列设为 `ExternalPoller`。生成的等待适配器从原始调度参数中获取
发起任务的 `AsyncCtx`，并使用提交时的 session 和 event 调用 `simpler::urma::wait_native_event`。
这样，发起操作的 AIV 会先推进队列，再由 ISA 检查已发布的队尾。使用数据前请检查布尔返回值。
提交失败或目标完成位置尚未发布时，等待返回 false。

每个可等待事件选择一种完成方式。调用 `pld.system.wait_event(event)` 或
`pld.system.wait_event(event, session)` 时，发起传输的 AIV 在核内等待原生
传输事件。等待成功后，当前核即可复用 PUT 的源或读取 GET 的本地结果。PUT 接收方在读取数据前仍需跨 rank 同步。
调用 `pld.system.defer_wait_event(event)` 时，Simpler 将完成条件登记到所属任务，
调用方须在该任务退役前保持 `src` 不变。

对于原生 PUT 和 GET，PyPTO 在调用处用 EmitC 局部变量分别保存事件和等待结果，
以规避 0.80 版本的 [PTOAS #1817](https://github.com/hw-native-sys/PTOAS/issues/1817)。
即使核内只在循环中读取成功标志，生成的代码也会保留原有的提交和等待顺序，循环次数为零时也不会漏发。

提交 PUT 前，编译器会对可能与本地源别名的写入进行排序。尚未同步的 MTE3 Tile 写入需要 GM 栅栏。
无法确定写入效果时，编译器保留整缓存维护和 GM 栅栏。

每个显式 session 请求传输 1 字节至 256 MiB。编译器拒绝超出范围的静态大小。
适配器在提交前检查字节数、peer 和远端窗口范围，并向任务报告无效请求。
调用方须确保两端区间位于各自的 Tensor 视图内，且本地区间不超出分配范围。

## 由任务负责完成的 Tensor PUT 和 GET

| 维度 | 当前支持 | 尚未支持 |
| ---- | -------- | -------- |
| 算子 | `pld.tensor.put_async` / `get_async` | PTOAS 原生异步算子 |
| 引擎 | 仅 URMA（`pld.CommEngine.URMA`）；SDMA/RDMA 按名称拒绝 | URMA / SDMA / RDMA 选择 |
| 目标 | A5（Ascend 950）InCore/AIV body | helper ABI 移植后的其他目标 |
| 载荷 | 每次调用一个连续区域；运行时在内部拆分超过 256 MiB 的传输 | 多 SGE / scatter-gather 列表 |
| 完成 | 所属 AIV task（正常完成 + 已注册的异步条件）；producer `InOut` → consumer `In` | 显式 event、`wait`/`test`、按请求释放 |
| 注册 | 远端为窗口绑定的 `DistributedTensor`；本地可为普通 `Tensor` 或属于另一通信域 | 自动 MR 注册 / 隐式暂存 |
| 源生命周期 | 调用方在传输 task 退役前不得覆盖 `src` | 运行时管理生命周期 |
| 远端可见性 | 接收方仍需现有的跨 rank notify/wait 协议 | 完成序的远端消费 |

**使用模式。** 传输必须在拥有目的地的 InCore body 中执行。目的地是 producer 的
`InOut` 输出，后续 task 以 `In` 消费：

```python
data = pl.store(row, [my_rank, 0], data)
for peer in pl.range(nranks):
    if peer != my_rank:
        pld.tensor.put_async(
            data,
            peer=peer,
            src=data,
            dst_offsets=[my_rank, 0],
            src_offsets=[my_rank, 0],
            shape=[1, SIZE],
            engine=pld.CommEngine.URMA,
        )
return data
```

算子返回**不**代表字节已经移动。消费者对 `data` 的 `In` 依赖才是排序点；
在该 task 退役前不得覆盖 `src`。生产者任务可以在提交前后执行其他计算，但在传输未完成前不得覆盖 `src`。远端消费者仍需要现有的跨 rank notify/wait
协议：本地 task 完成只排序发起方，不排序对端的读取。

**ABI 说明。** `CommContext` 为 1104 字节，包含四个工作区引擎（workspace engine）槽位：
SDMA、URMA、RDMA、CCU。CCU 槽位扩展了此前的 1088 字节布局，rank 和 window 的偏移保持不变。
该变化是全局的（包括 A2/A3 构建），codegen 与 runtime 必须一起
升级。异步 helper 通过 `comm_workspace<CommWorkspaceKind::URMA>(*ctx)` 读取
URMA workspace，并要求通信域申请 `workspace_engines=("urma",)`。
`MaterializeCommDomainScopes` 将该需求追踪到远端 buffer，并与 MTE buffer 分到不同域；
同一分配同时被两类原语使用时直接报错。

**失败诊断。** 容量按 `分配 >= 窗口视图 >= 传输区域` 传递地约束。窗口具化时，
其连续布局字节数（`product(shape) * dtype_bytes`）必须不超过分配的逻辑大小；即使程序只访问前缀，
过大的视图也会被拒绝。槽位的物理 cache-line 对齐填充不能通过视图访问。verifier
还拒绝非窗口的远端端点、非连续区域、缺少 offset/shape 参数、负的常量 peer、非法 engine，
以及静态可知的端点视图越界。两种模式都会在编译时拒绝常量字节数或偏移溢出。
符号化的视图或槽位大小在 host 执行 window 声明时检查，早于其消费者。
两种模式均不会回退到 SDMA 或 RDMA。

**兼容性。** 返回类型（`dst`）与完成保证保持稳定。容量校验不改变生成 kernel 的
ABI；符号化的视图/槽位大小在 host orchestration 中检查。静态窗口声明现在会在编译期
校验，因此窗口视图超出其后备分配的现有程序会被拒绝，而不是继续编译。对于 `pld.tensor.put_async`
和 `pld.tensor.get_async`，由任务负责完成传输。使用显式 session 的
`pld.tensor.put_async_event` 和 `pld.tensor.get_async_event` 会返回事件，
发起传输的 AIV 可以等待该事件，也可以将完成责任移交给任务。多 SGE 传输仍属于后续工作。

## URMA session 复用

一次 InCore 调用中，每个 AIV 对同一 URMA 域的所有 peer 和远端窗口共用一个 `pld.system.make_session` 结果。新的原生 session 可能接管同一队列组，使尚未完成的等待返回 false。即使数据正确，也要单独检查每次等待的状态。

在 L3 中，[MaterializeAsyncSessions](passes/43-materialize_async_sessions.md) 先判断两个窗口是否共享工作区。即使已证明共域，也只有在到达第二个构造点的每条路径上都已执行第一次构造，且第一个 session 仍持有当前 AIV 的队列时，才能复用它。跨越作用域边界或其他 session 接管队列后，编译器不再复用原 session。每笔提交保留自己的事件。

已知不同域的窗口共享 session 时编译报错。若两个外部形参是否共域取决于 `worker.submit`，Pass 会给出警告并保留代码中指定的 session 关系。请在每次提交时核对实际绑定。独立 InCore IR 仅允许同一来源窗口复用 session。

配置不阻止复用。合并时只要任一 session 调用过 `set_config`，包括通过别名重置，编译器就对合并后的 session 告警一次。合并后的句柄共享一条物理队列、队列游标和待发布的批次。每个逻辑句柄独立保留 `cqe_policy`、`submit_mode` 和 `batch_size`。别名共享原句柄的配置更新，其他句柄的配置和 `defer_wait_event` 使用资格不受影响。

例如，先在同一队列的两个句柄上分别设置 `Defer` 阈值 8 和 2。第一个句柄提交一笔 PUT，暂存一个请求。第二个句柄再提交一笔 PUT，共享计数达到 2，两笔请求一起发布。若希望所有别名同步切换配置，请显式复用同一个句柄。

## A3 RDMA 显式 Tensor 事件与 defer

本期只开放显式 `make_session`、Tensor PUT/GET 与 `defer_wait_event`。
V1 Tensor RDMA、自动创建/复用 session 和 RDMA 核内 `wait_event` 留待后续。
原有 URMA Tensor API 保留，默认 engine 仍为 URMA。

```python
s = pld.system.make_session(pld.get_comm_ctx(src), engine=pld.CommEngine.RDMA)
pair = pld.tensor.get_async_event(dst, peer, src, s)
pld.system.defer_wait_event(pair[1], s)
```

PUT 使用 `pld.tensor.put_async_event(dst, peer, src, s)`；两方向都返回
`(dst_alias, event)`。支持 tuple 解包、直接取 `pair[1]` 和 defer 时省略 session。
每个 event 必须恰好 defer 一次；显式传入的 session 必须匹配生产者。
提交 helper 复用调用方 session，检查容量并登记一次完成条件；defer 的 codegen
只是已由 verifier 校验的标记，不重复登记。提交或登记失败传给 task，后继不能被放行。

每次显式构造时，AIV 适配代码创建一个不绑定 peer 的原生 `pto::comm::AsyncSession`。
Session 在 QP 0 上绑定 scratch、本地 rank 和同步 ID。每次提交先用
`RdmaPeerTensor` 换算远端视图，再构造 `RdmaTput(dst, src, workspace, peer)`
或 `RdmaTget(dst, src, workspace, peer)`，调用 `send_request_entry(ctx, request, session)`。
同一 Session 可以切换 peer。PTOAS 调用保留 tile 操作数，让内存规划器知道这块 UB
要保留到最后一次提交。只有构造时会绑定 scratch。遇到队列满时，生成的内核没有重试路径，
因此调用 `fail_request`，避免把未提交的请求当成成功。
AICPU 在对应 AIV FIN 后确认完成；FIN 不等于 RDMA 已成功。

构造桥接函数取得任务的 deferred `AsyncCtx`，校验通信域、workspace 和 rank，
适配规划好的 UB tile，再调用 ISA `BuildAsyncSession<RDMA>`。即使没有后续传输，
构造失败也会立即标记任务失败；该函数不提交 WQE、不轮询或回收 CQ。
PTOAS 0.80 的现有原生构造分别降低为 SDMA 和 URMA，URMA 构造尚不提供 RDMA
所需的 rank、scratch 和成功状态合同。原生 lowering 补齐之前，保留小型桥接，
将 SDK 任务状态处理集中在 Simpler，而不复制到业务生成代码中。完成条件仍只在
提交时登记，CQ 的完成推进由 AICPU 负责。

两端必须是同一 RDMA-only DEVICE 域中的注册窗口，dtype 相同且物理连续。
默认 QP 0；请求正长度、64 字节对齐，且不大于 INT32_MAX。
省略 scratch 时，`MaterializeAsyncSessions` 在每个 RDMA 构造点前创建一个
静态形状为 `[1, 512]` 的行主序 UINT8 Vec tile。显式传入的 scratch 必须是
`pl.tile.create` 的直接结果，并满足相同的 dtype、形状、布局和内存空间要求。
`MaterializeAsyncSessions` 在合并前拒绝切片、`tile.extract` 的结果和别名。
Tensor 事件接口不接收 scratch。转换后的 `pld.tile.put_async` 和 `pld.tile.get_async`
都引用构造时绑定的 tile，将其保留到最后一次提交。即使使用相同窗口，RDMA session 也各自独立。
`rdma_config` 仍由 prepare/create_comm_domain 传给 SDK，Host 只准备资源和调度。

传输长度按完整 `shape` 计算。FP32 的 `[1,64]` 视图即使设置
`valid_shape=[1,16]` 也会传输 256 B。支持物理连续的动态 `[1,n]` 单行视图，
拒绝行间有空隙的视图。
V1 Tensor 接口和核内 `wait_event` 仍仅支持 URMA。

二进制缓存和生成源码旁的 `.o`/`.so` 按 SDK 实际编译选项区分。相同 commit、相同
产物目录先开启再关闭 RDMA 时，仍会重新编译并拒绝不支持的内核，旧 `.o` 不能绕过。
Simpler/PTO-ISA revision 的既有失效机制覆盖 helper 更新，不保存单独的 RDMA ABI 字段。
旧产物需重新生成。
A3 SDK 自带 IN_DIE 后端编译选项。`SIMPLER_ENABLE_PTO_RDMA_WORKSPACE=ON` 仅用于
显式启用专项实机测试，不控制 SDK 的编译能力。

专项验收为 Tensor PUT/GET × defer × 256 B、4 KiB、64 KiB 六组，检查同 session
多次提交、GET 后继读取、PUT 远端数据、源不变和两侧 canary；失败不能放行后继。
先在队列外运行 `tests/scripts/prepare_rdma_onboard.py` 构建设备产物，再将每个
`test_registered_rdma_tensor_events` 用例单独提交给 task-submit；专项 JUnit 必须零跳过。
不据此宣称 CQ 绕回、跨 task 共享 CQ 或 A5 已验证。

被拒绝的请求可能使原生 run lane 进入 poisoned 状态，此时域释放和 Worker 关闭可能
报告回收尚未确认。Worker 会保留未释放的原生句柄。失败资源恢复由
[simpler #2823](https://github.com/hw-native-sys/simpler/issues/2823) 跟踪。
隔离运行的负例验证错误传递、后继阻断及所有权保留，不据此宣称失败资源已回收。

从空输出目录在设备队列外准备全部七个用例：

```bash
python tests/scripts/prepare_rdma_onboard.py build/rdma-onboard --operation=get
python tests/scripts/prepare_rdma_onboard.py build/rdma-onboard --operation=put
```

GET 准备命令同时生成 `failure-get-defer-256/{fill_all,transfer_all,readback_all}`，
供 `test_failed_rdma_blocks_successor` 使用，不需要额外的私有准备脚本。
