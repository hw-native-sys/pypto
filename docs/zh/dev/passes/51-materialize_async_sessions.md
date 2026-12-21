# MaterializeAsyncSessions Pass

`MaterializeAsyncSessions` 负责异步 session 的生命周期：合并可互换的 session，并把每个提交和完成操作绑定到它所作用的 session。

## 阶段

对于每个 InCore 函数体，Pass 先校验事件归属，并以提交的结果元组为键记录延迟完成的提交。
即使关闭自动属性校验也会执行此检查。替换 session 不会改变这些元组的定义。
随后依次执行两个改写阶段。

| 阶段 | 作用 | 顺序的意义 |
| ---- | ---- | ---------- |
| 1. 去重（Deduplicate） | 合并 key 相同的构造，把后续重复项的使用改为最早且支配它的构造 | — |
| 2. 绑定（Bind） | 为每个提交标记完成模式，并为仅带事件的 `wait_event` 补上提交该传输的 session | 放在最后，绑定才会指向阶段 1 之后存活的 session，而不是刚被删除的那个。 |

合并前，Pass 检查 `pld.system.make_session` 的 scratch 操作数是否由 `tile.create` 直接定义。
切片可能在每个使用点分别转换为 `tile.extract`，导致内存规划器过早复用构造时绑定的 UB。
即使构造结果被丢弃，也会执行该检查。RDMA session 保持独立，仅 URMA session 参与合并。

候选项按 `(engine, 来源 window)` 建立 key——即 session 的 context 是从哪个 distributed tensor 查询而来，而不是 context 值本身。`FlattenCallExpr` 为每个被提取的调用生成新的临时变量且不做 CSE，因此在 `ctx = get_comm_ctx(w)` 的前提下，`make_session(ctx)` 与 `make_session(get_comm_ctx(w))` 会落在两个不同的 context `Var` 上，尽管二者指向同一个通信域；在 Ascend950 上，这就是生成一个还是两个 `pto.comm.build_urma_session` 的区别。session 与 peer 无关，也不携带与单次查询相关的状态，因此同一 window 上的两个 session 在构造上即可互换。

session 背后的 window 由 `SessionOrigins`（`src/ir/transforms/utils/session_origin.h`）解析，并与 [`MaterializeDistTensorCtx`](53-materialize_dist_tensor_ctx.md) 共用——只有身份不同：这里是 window 参数，那里是物化出的 `CommCtx` `Var`。返回空表示*无法确定*（遍历看不到，或不同路径上有两个 window 到达该值），并且总是被解读为"拒绝合并"，而绝不是"匹配"。

本 Pass **不**负责为内联的 `make_session` 参数命名。session 是按引用共享的可变状态，非 `Var` 的参数无法被后续的完成操作引用；但 `FlattenCallExpr` 已经把每个嵌套调用绑定到临时变量，因此本 Pass 将 `NoNestedCalls` 声明为前置条件，而不是重复这项参数提取。参数提取只保留一个归属者，并且由流水线来证明该属性在此处成立，而不是由本 Pass 假定成立。若调用方从嵌套的 DSL 文本独立运行，需要先执行 `flatten_call_expr()`，与流水线完全一致。

阶段 2 的完成模式（`"wait"` 或 `"defer"`）记录传输的 event 是否由 `pld.system.defer_wait_event` 消费，Ascend 后端据此在 PTOAS 原生提交与 Simpler adapter 之间选择。其判定复用 `AsyncHandleProvenance` 的同一次遍历，因此 Pass 与该属性不会对"哪个消费者拥有该 event"产生分歧。

## 契约与边界

- Session 与 peer 无关；peer、方向、端点和传输大小均不属于 key。
- Pass 按函数处理，不会跨函数合并 session。
- 在 `if` 分支或循环体内，可以复用该区域之前构造的 session。仅在某个分支或循环内构造的 session 不会传播到兄弟分支或后续代码。
- 不移动构造位置，尤其不会把循环体内的构造外提。
- 进入 scope 边界时会清除可见 anchor。该规则涵盖 `ScopeStmt` 子类和 SIMT scope，避免跨可能运行在不同 lane 的区域复用。
- 无法确定来源 window 的调用保持不变——遍历看不到，或不同路径上有两个 window 到达该 context；这种保守的少合并避免把两个无关 window 当作同一个。
- 只有作为 `DistributedTensor` 形参传入的 window 才算一个身份。由分配产生的 window，或在函数内没有 `get_comm_ctx`、直接基于 `CommCtx` *形参* 构造的 session，都解析不到来源，因此永不合并。后一种情况是有意的收窄：之前以通信上下文值为 key 时会合并它们，改用来源 window 换来的是识别同一个 window 上的两次独立查询——那才是实际会出现的情况。
- 被携带显式控制项（`cqe_policy`、`submit_mode`、`batch_size`）的提交读取的 session 一律不合并。A5 运行时把提交模式、CQE 策略和延迟批计数保存在 session 对象上，只有三者都为默认值时才允许该 session 走延迟路径；合并受控 session 既会把批累加器并到一起，也可能把运行时将拒绝的 session 交给延迟路径。提交的 session 参数位置与"是否携带控制项"的判定都来自算子注册表，因此后续新增的提交算子无需修改本 Pass 即可覆盖。

Pass 只删除调用，不会复制或新建 session，从而保留 `make_session` 的 `set_no_duplicate()` lane 语义。未绑定结果的 `EvalStmt` 没有可被后续操作引用的结果，不参与复用。

## URMA 工作区诊断

[工作区分析](../../../../src/ir/transforms/utils/urma_workspaces.cpp) 将在所有调用点都共享同一 URMA 工作区的分布式形参划入同一组。
每个已物化且启用 `urma` 引擎的 HOST 作用域各自建立一个初始分组。分析沿 `Call` 和 `Submit` 追踪别名、视图和返回的窗口。
如果一次调用传入的两个窗口都来自域 A，另一次都来自域 B，这对形参仍满足条件。
只要一次调用的两个窗口来自不同域，或任一绑定未知，就无法证明它们共享工作区。

在调试日志级别下，Pass 输出每个形参的工作区组号。组号仅在同一函数内可比。
零表示未知，即使两个组号都是零也无法证明共享。验证器和上下文物化 Pass 在跨窗口诊断中报告分析结果。
每个使用方按需分析当前程序。URMA 跨窗口会话复用仍未启用，每笔传输保留各自的远端上下文、地址和偏移。

## 流水线位置

紧跟 [`MaterializeCommDomainScopes`](50-materialize_comm_domain_scopes.md)，并在 [`LowerHostTensorCollectives`](52-lower_host_tensor_collectives.md) 之前运行。此时通信域和 engine 已确定，而需要保留 session 身份的 host dispatch 结构尚未被降低。

Pass 要求 `NoNestedCalls`、`CommDomainScopesMaterialized` 与 `AsyncHandleProvenance`。第一个由公共 tensor 前缀中的 `FlattenCallExpr` 产生，保证每个 session 参数已经是 `Var`；后两个由 `MaterializeCommDomainScopes` 产生，其中 `AsyncHandleProvenance` 保证每个 event 都有唯一且可静态追溯的消费者，阶段 2 据此标记完成模式。

`AsyncHandleProvenance` 的 event/session 配对检查必须在本 Pass 去重**之前**运行。在 `s1` 上提交的 GET 后跟 `wait_event(e, s2)`，即使 `s1` 与 `s2` 的复用 key 相同也必须被报告；若先合并，`s2` 会被改写为 `s1`，这一不匹配就被抹掉了。流水线通常在 `MaterializeCommDomainScopes` 之后检查这一属性。
单独调用 `MaterializeAsyncSessions` 时也会检查原始定义。
如果等待操作通过别名引用了错误的 session，且源码位置信息可用，诊断会标明等待操作与两个构造点的位置。

在其之后运行的 `MaterializeDistTensorCtx` 仍然负责检查 URMA 提交的 session 与其远端 window 是否来自同一个 `DistributedTensor` 参数。该检查需要那个 Pass 的通信上下文计划，而 session 本身不需要——这正是两者分离的原因。

Pass 产生的 `AsyncSessionsMaterialized` 属性检查四件事：

1. 每个显式 session 参数都在同一函数中引用更早的 `make_session` 结果；
2. 每个事件提交都带有完成模式，且与其 event 的消费者一致；`NoCqe` 提交没有消费者，被归类为 `"wait"`；
3. 事件的 wait 指明了提交该传输的 session；
4. URMA 传输的远端端点——GET 的源、PUT 的目的，包括 view——与其 session 所基于的 window 解析到同一个 distributed tensor。

其中 (2) 与 (3) 只有在本 Pass 运行之后才成立。因此该属性**不**在 `GetDefaultVerifyProperties()` 中：显式的降低前 `run_verifier()` 必须继续接受用户书写的单参数 `pld.system.wait_event(e)`，而补全该形式的正是本 Pass。它仍保留在 `GetVerifiedProperties()` 中，因此流水线只在 Pass 声明产生该属性的位置检查它，而不会更早。

(2) 的判定复用 Pass 标记时的同一次遍历，但走的是不抛异常的入口 `ClassifyEventTransfers` 而非 `CollectDeferredEventTransfers`——这样 `AsyncHandleProvenance` 缺陷会与其他属性一起作为诊断报出，而不会中断校验器；因此 Pass 与校验器不会对"哪个消费者拥有该 event"产生分歧。在 (3) 中，只有"缺少绑定"是新增的：`AsyncHandleProvenance` 已经会拒绝用户书写的、指向其他提交 session 的双参数 wait，并且必须在去重**之前**继续这样做。因此这里重复该比较，防的是 Pass 自身绑定出错，而不是用户书写的 IR。

(4) 是复用 key 的守卫。Pass 仅在两个 session 解析到同一 window 时才合并，因此合并本身不会制造不匹配；万一出现，也会在拥有 session 身份的这个 Pass 的边界上、以 window 的语汇直接报出，而不是在两个 Pass 之后以 `MaterializeDistTensorCtx` 中的 context 身份失败的形式浮现。它有意弱于后面那个检查：无法确定的来源会被跳过而不是被拒绝，遵循 key 本身"拒绝而非断言"的同一规则。

## 源码

- Pass：[src/ir/transforms/materialize_async_sessions_pass.cpp](../../../../src/ir/transforms/materialize_async_sessions_pass.cpp)
- Verifier：[src/ir/verifier/verify_async_sessions.cpp](../../../../src/ir/verifier/verify_async_sessions.cpp)
- 测试：[tests/ut/ir/transforms/test_materialize_async_sessions.py](../../../../tests/ut/ir/transforms/test_materialize_async_sessions.py)
