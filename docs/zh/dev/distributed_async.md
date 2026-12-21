# 异步传输校验（Async Transfer Validation）

`pld.tensor.put_async` 和 `pld.tensor.get_async` 在 A5 后端下降为按 dtype 后缀命名的
外部 helper 调用（`pypto_urma_{put,get}_async_<dtype>`）。helper 会同时校验两端张量的
范围与通信窗口，通过 IR `engines` 字段申请 URMA workspace，并复用现有运行时入口提交；
它从不轮询。完成由所属任务拥有：提交时会注册该请求的完成条件，因此后续以目标为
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

## A5 TMR 上的显式 session Scatter GET 与 Gather PUT

`pld.tensor.get_async_event(dst, peer, src, session=s)` 和
`pld.tensor.put_async_event(dst, peer, src, session=s)` 与对应的 Tile 算子共用 A5 代码生成路径。
使用远端操作数（GET 的源或 PUT 的目标）创建 `s`。两者都返回目标别名和一个事件。
Tensor 接口读取 session 的当前策略，要求两端为形状和数据类型相同的连续 GM 视图。
降低时直接使用视图偏移，每个事件仅由一个完成操作负责。

两端视图都必须采用行优先的 ND 布局。显式步长必须是静态值，且与行优先的紧密排列步长一致，
即使某一维的长度为 1 也不例外。例如，形状为 `[1, 32]` 的视图允许步长 `[32, 1]`，
即使 `[64, 1]` 访问的是相同的字节，也会被拒绝。此检查针对端点视图，与上文的子区域规则相互独立。

`pld.tile.get_async(dst, peer, src, session)` 每次提交 1 字节至 256 MiB 的连续区间。ISA session 属于发起操作的 AIV 和源窗口所在通信域。当前固定版本的 ISA 通过本地和远端地址直接提交连续 GET。对于 `wait_event(event)`，lowering 会补上提交该 event 的 session，使原生 wait 同时接收 event 和 session 两个显式操作数。

### Session policy

`s.set_config(...)` 与 `pld.system.set_session_config(s, ...)` 降级为同一条有序语句。
创建 session 和每次配置时，省略字段分别取默认值 `OneCqe`、`Immediate` 和 `UINT32_MAX`。
显式 `batch_size` 必须是 `[0, INT32_MAX]` 内的整数，两种延迟模式均要求正数。
配置保留队列游标、暂存请求、计数器和未确认前缀，不发起请求。所有别名均可见更新。
若分支或循环迭代间策略不一致，应在下次提交前重新配置。

`Defer` 使用当前阈值检查各受影响队列的累计请求数。`DeferAndSubmit` 发布批次。
等待保留配置，不发布暂存请求。`NoCqe` 事件即使后来改为 `Final` 也不可消费。
调用者必须在同一 session 的同一队列上发布并等待覆盖该前缀、携带数据的 `Final`。
仅隐式默认提交允许 `defer_wait_event`，提交后修改配置不会改变这一规则。
显式 Tile 参数仅为一次提交指定完整策略，之后继续使用持久配置。

A5 两个方向均通过引用传递 session。对于 15 次前缀 PUT 加最后一行，生成代码在循环前后各配置一次。
该路径的提交辅助函数不传入策略参数，也不写入配置。编译器可能展开循环。
`test_l3_urma_async.py` 中的 `tile_put_rows` 和 `session_put_rows` 分别校验等待状态与接收端数据。
`session_get_batch_commit` 先暂存一个低于阈值 8 的 GET，再将阈值改为 2 并提交第二个 GET，发布后检查两次等待。

`src` 的完整字节区间须落在 session 所属通信域为 `peer` 注册的内存区内。
本地 `dst` 可以是普通设备 GM 或其他通信域的窗口。

`pld.tile.put_async(dst, peer, src, session)` 提交一次 Gather PUT，并在原生等待路径上接受与 GET 相同的按次
`cqe_policy`、`submit_mode` 和 `batch_size` 控制参数。A5 仅打包 `.text` 段，因此两个适配器均使用条件表达式
映射这些控制项（见 #3808）。

对于原生 GET 和 PUT，Simpler 将完成队列设为 `ExternalPoller`。生成的等待适配器从原始调度参数中获取
发起任务的 `AsyncCtx`，并使用提交时的 session 和 event 调用 `simpler::urma::wait_native_event`。
这样，发起操作的 AIV 会先推进队列，再由 ISA 检查已发布的队尾。使用数据前请检查布尔返回值。
提交失败或目标完成位置尚未发布时，等待返回 false。

每个可等待事件选择一种完成方式。调用 `pld.system.wait_event(event)` 或
`pld.system.wait_event(event, session)` 时，发起传输的 AIV 在核内等待原生
`TPUT_ASYNC` 事件。等待成功后，当前核即可复用 `src`。接收方在读取数据前仍需跨 rank 同步。
调用 `pld.system.defer_wait_event(event)` 时，Simpler 将完成条件登记到所属任务，
调用方须在该任务退役前保持 `src` 不变。

对于原生 PUT 和 GET，PyPTO 在调用处用 EmitC 局部变量分别保存事件和等待结果，
以规避 0.80 版本的 [PTOAS #1817](https://github.com/hw-native-sys/PTOAS/issues/1817)。
即使核内只在循环中读取成功标志，生成的代码也会保留原有的提交和等待顺序，循环次数为零时也不会漏发。

两种 PUT 路径都根据 PTO-ISA 分配给当前 AIV 的队列组，将源描述符写入 task 的 GM 临时缓冲中对应的缓存行。两个适配器均通过引用使用该 AIV 的原生 session。session 从 `dst` 所属通信域获取 URMA workspace，远端偏移量也取自 `dst`。`dst` 的完整区间须落在该域为 `peer` 注册的 MR 内。`src` 可以是普通本地 GM 或任意通信域中本地可读的窗口。对于这两种源类型，编译器在提交前对可能与源别名的写入进行排序。尚未同步的 MTE3 Tile 写入需要 GM 栅栏。无法确定写入效果时，编译器保留整缓存维护和 GM 栅栏。描述符发布使用独立的同步。

每个 Gather PUT 请求最多传输 256 MiB。超过此上限的固定 extent 会在编译期报错。提交前，适配器检查计算所得的字节数是否在 1 字节至 256 MiB 的范围内，以及整个目标区间是否落在通信窗口内。无效请求会向所属任务报告错误。调用方须确保源区间位于本地分配范围内，目标区间位于该窗口内对应的张量视图范围内。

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
以及不满足其端点视图的传输区域。符号化的视图或槽位大小在 host 执行 window 声明时检查，早于其消费者。
生成的 helper 在运行时拒绝非法 peer（`peer < 0`、`peer >= nranks` 或
`peer == rankId`）、越界的端点或窗口字节范围、为零/未对齐的字节数以及缺失的
workspace。所有失败都是显式的；不存在静默的 SDMA/RDMA 回退。

**兼容性。** 返回类型（`dst`）与完成保证保持稳定。容量校验不改变生成 kernel 的
ABI；符号化的视图/槽位大小在 host orchestration 中检查。静态窗口声明现在会在编译期
校验，因此窗口视图超出其后备分配的现有程序会被拒绝，而不是继续编译。对于 `pld.tensor.put_async`
和 `pld.tensor.get_async`，由任务负责完成传输。使用显式 session 的
`pld.tensor.put_async_event` 和 `pld.tensor.get_async_event` 会返回事件，
发起传输的 AIV 可以等待该事件，也可以将完成责任移交给任务。多 SGE 传输仍属于后续工作。

## URMA session 复用

显式 Tile 控制或任何 session 配置都会禁止自动合并，即使已重置配置。

在同一函数和同一 AIV 内，编译器可为不同 peer、同一窗口的视图以及在每个调用点都[已证明共享工作区](passes/51-materialize_async_sessions.md#urma-工作区标识)的窗口复用默认 URMA 会话。每笔传输使用自己的端点上下文和地址，并保留原有事件和等待。编译器不会合并配置过的会话，不会将构造移出分支或循环，也不会跨可能改变 lane 的作用域复用会话。

同一 AIV 在同一工作区构造另一个 URMA 会话会改变队列的 epoch。Simpler 在等待前检查所有权，即使远端数据已写入，等待也可能失败。[会话 Pass](passes/51-materialize_async_sessions.md) 遇到保留的构造就放弃此前的候选。若代码保留了旧句柄，应在新构造之前完成旧句柄上的工作。

## A3 RDMA 显式 Tile 与 defer

本期只开放显式 `make_session`、Tile PUT/GET 与 `defer_wait_event`。
Tensor RDMA、自动创建/复用 session 和 RDMA 核内 `wait_event` 留待后续。
原有 URMA Tensor API 保留，默认 engine 仍为 URMA。

```python
scratch = pl.tile.create([1, 512], pl.UINT8, target_memory=pl.Mem.Vec)
s = pld.system.make_session(pld.get_comm_ctx(src), scratch, engine=pld.CommEngine.RDMA)
pair = pld.tile.get_async(dst, peer, src, s)
pld.system.defer_wait_event(pair[1], s)
```

PUT 使用 `pld.tile.put_async(dst, peer, src, s)`；两方向都返回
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
适配显式 UB tile，再调用 ISA `BuildAsyncSession<RDMA>`。即使没有后续传输，
构造失败也会立即标记任务失败；该函数不提交 WQE、不轮询或回收 CQ。
PTOAS 0.80 的现有原生构造分别降低为 SDMA 和 URMA，URMA 构造尚不提供 RDMA
所需的 rank、scratch 和成功状态合同。原生 lowering 补齐之前，保留小型桥接，
将 SDK 任务状态处理集中在 Simpler，而不复制到业务生成代码中。完成条件仍只在
提交时登记，CQ 的完成推进由 AICPU 负责。

两端必须是同一 RDMA-only DEVICE 域中的注册窗口，dtype 相同且物理连续。
默认 QP 0；请求正长度、64 字节对齐，且不大于 INT32_MAX。
调用方显式创建静态形状 `[1, 512]`、UINT8、Vec 内存、行主序的 tile，
在 `make_session` 时传入一次。缺少 scratch 或 dtype、形状、布局、内存空间不符，
都在构造 session 处报错。后续 PUT/GET 复用该分配，编译器将其保留到最后一次提交；
不自动创建 tile，也不自动创建/合并 session。
`rdma_config` 仍由 prepare/create_comm_domain 传给 SDK，Host 只准备资源和调度。

传输长度按完整 `shape` 计算。FP32 的 `[1,64]` 视图即使设置
`valid_shape=[1,16]` 也会传输 256 B。支持物理连续的动态 `[1,n]` 单行视图，
拒绝行间有空隙的视图。
既有 URMA `pld.tensor.get_async_event`、`pld.tensor.put_async` 和
`pld.system.wait_event` 的接口合同不在本期扩展。

二进制缓存和生成源码旁的 `.o`/`.so` 按 SDK 实际编译选项区分。相同 commit、相同
产物目录先开启再关闭 RDMA 时，仍会重新编译并拒绝不支持的内核，旧 `.o` 不能绕过。
Simpler/PTO-ISA revision 的既有失效机制覆盖 helper 更新，不保存单独的 RDMA ABI 字段。
旧产物需重新生成。
A3 SDK 自带 IN_DIE 后端编译选项。`SIMPLER_ENABLE_PTO_RDMA_WORKSPACE=ON` 仅用于
显式启用专项实机测试，不控制 SDK 的编译能力。

专项验收为 Tile PUT/GET × defer × 256 B、4 KiB、64 KiB 六组，检查同 session
多次提交、GET 后继读取、PUT 远端数据、源不变和两侧 canary；失败不能放行后继。
先在队列外运行 `tests/scripts/prepare_rdma_onboard.py` 构建设备产物，再将每个
`test_registered_rdma_tile_events` 用例单独提交给 task-submit；专项 JUnit 必须零跳过。
不据此宣称 CQ 绕回、跨 task 共享 CQ 或 A5 已验证。

被拒绝的请求可能使原生 run lane 进入 poisoned 状态，此时域释放和 Worker 关闭可能
报告回收尚未确认，原生句柄及排序令牌继续保留。失败资源恢复由
[simpler #2823](https://github.com/hw-native-sys/simpler/issues/2823) 跟踪。
隔离运行的负例验证错误传递、后继阻断及所有权保留，不据此宣称失败资源已回收。

从空输出目录在设备队列外准备全部七个用例：

```bash
python tests/scripts/prepare_rdma_onboard.py build/rdma-onboard --operation=get
python tests/scripts/prepare_rdma_onboard.py build/rdma-onboard --operation=put
```

GET 准备命令同时生成 `failure-get-defer-256/{fill_all,transfer_all,readback_all}`，
供 `test_failed_rdma_blocks_successor` 使用，不需要额外的私有准备脚本。
