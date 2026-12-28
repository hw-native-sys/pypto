# MaterializeAsyncSessions Pass

`MaterializeAsyncSessions` 在同一 AIV 上合并共享工作区的 URMA 会话（session），并将每个完成操作绑定到提交该传输的 session。在同一队列组上再次创建原生 session 可能使第一个 session 的等待失败，即使两笔数据都已到达。

## 阶段

Pass 按需根据 URMA 通信域布局特化函数。在每个 InCore 函数体中，Pass 先校验事件归属，以结果元组为键记录延迟完成的提交，再改写句柄。即使关闭自动属性校验也会执行这些检查。

| 阶段 | 作用 | 顺序的意义 |
| ---- | ---- | ---------- |
| 1. 去重（Deduplicate） | 在同一 AIV 作用域中，对已确认共享 URMA 工作区的窗口复用支配后续调用的 session | 保留每笔提交的远端上下文、地址与偏移。 |
| 2. 绑定（Bind） | 绑定 UB scratch，标记完成模式，并为仅带事件的 `wait_event` 补上提交该传输的 session | 放在最后，绑定才会指向阶段 1 之后存活的 session，而不是刚被删除的那个。 |

合并前，Pass 检查 `pld.system.make_session` 的 scratch 操作数是否由 `tile.create` 直接定义。
切片可能在每个使用点分别转换为 `tile.extract`，导致内存规划器过早复用构造时绑定的 UB。
即使构造结果被丢弃，也会执行该检查。RDMA session 保持独立，配置不影响 URMA session 的合并资格。

[SessionOrigins](../../../../src/ir/transforms/utils/session_origin.h) 追溯 session 的来源窗口。Pass 按 URMA 工作区对窗口分组。`FlattenCallExpr` 可能为同一窗口的两次查询生成不同的临时变量，因此仅凭上下文变量不同无法判定工作区不同。

`FlattenCallExpr` 在本 Pass 之前将内联的 session 表达式绑定到变量。若调用方从嵌套 DSL 文本独立运行，需要先调用 `flatten_call_expr()`。

阶段 2 的完成模式（`"wait"` 或 `"defer"`）记录传输的 event 是否由 `pld.system.defer_wait_event` 消费，Ascend 后端据此选择 ISA 提交并在核内等待，或由 Simpler 处理任务完成。其判定复用 `AsyncHandleProvenance` 的同一次遍历，因此 Pass 与该属性不会对"哪个消费者拥有该 event"产生分歧。

合并后，Pass 沿别名和策略视图追溯每个 Tile PUT 或 GET 的物理 session。
第五个操作数引用该 session 的 UINT8 Vec tile，将其保留到最后一次提交。
编译器插入的 `tile.create` 紧邻构造点之前，保留在原分支或循环中。

- **A3 RDMA** 要求在 InCore 函数内构造 session。Pass 检查显式 scratch 的 Vec 放置，
  或为每个省略 scratch 的构造点创建一个 `[1, 512]` tile。即使丢弃结果，原生构造函数也需要这块存储。
- **A5 URMA** 为每个有 Tile 提交的物理队列分配一个 `[1, 2048]` tile。
  队列跨循环和策略切换保留暂存的 WQE。未提交传输的构造点无需分配 tile。
  生命周期重叠的独立队列使用各自的存储空间。

## 契约与边界

- 每次提交可以更换 peer、方向、传输大小和地址。Session 仅在当前函数和发起传输的 AIV 内复用。
- 构造点必须支配复用点，且此前的 session 在所有到达路径（包括循环回边）上都仍持有队列。L3 中来源不明或结果被丢弃的构造可能接管队列，因此会中断复用。
- 在循环或分支内创建的 session 仅在该区域内有效。作用域边界（包括 SIMT 作用域）可能改变执行的 lane，因此会清除可复用的句柄。
- 只要任一 session 或其别名调用过 `set_session_config`（包括显式重置），Pass 就在合并时对保留的 session 告警一次。仅合并未配置的 session 时无需告警。
- Pass 保留一次物理 `make_session` 构造，在原构造点通过内部操作 `pld.system.session_view` 绑定各逻辑句柄的配置。循环内创建的句柄每次迭代都从默认配置开始。别名共享同一份配置。
- 合并队列前，若同一逻辑句柄的配置在提交使用前已被后续配置覆盖，Pass 会删除先前的写入。等待操作只消费已有事件，不读取新策略。条件写入不能删除其他路径仍需使用的配置。保留的写入顺序不变。
- 合并后，A5 在提交前选择发起传输的逻辑句柄所指定的 CQE 策略、提交模式和阈值，保留队列游标和已暂存的请求。等待使用共享队列，校验器仍按原逻辑句柄匹配事件并判断能否移交给任务。
- 不含 HOST 绑定的独立 IR 仅允许同一来源窗口复用 session。无法追溯来源的上下文及丢弃结果的构造都不能提供可复用句柄。

## URMA 工作区诊断

[工作区分析](../../../../src/ir/transforms/utils/urma_workspaces.cpp) 沿 `Call` 和 `Submit` 追踪别名、视图和返回的窗口。分析维护两套分组。每个已物化且启用 `urma` 引擎的 HOST 内部域在两套分组中均独立成组，与所有外部域分开。**精确分组**将每个外部 HOST 形参单独分组。**可能共域分组**将所有外部形参归为一组，因为实际通信域由运行时的 `worker.submit` 指定。同一形参的别名在两套分组中始终同组。

Pass 在每次调用内部比较实参，再分别对两套分组取所有调用方的交集。组号仅在同一函数内可比。零表示来源缺失，不能据此判定共域。

| L3 域关系 | 显式共用一个 session | 同一 AIV 上独立构造的 session |
| --------- | -------------------- | ----------------------------- |
| 精确分组相同 | 允许共享 | 此前的 session 仍持有队列时合并 |
| 任一调用点的可能共域分组不同，包括内部域与外部域的组合 | 编译报错，指出冲突的传输 | 对该布局保留独立构造 |
| 可能共域分组相同，精确分组不同 | 警告，保留共享句柄 | 警告，保留独立句柄 |

外部窗口的域关系无法确定时，物化阶段每组只警告一次。调用方必须保证**每次 InCore 调用中，每个 AIV 对同一实际外部 URMA 域的所有窗口共用一个 `make_session` 结果**。验证器和上下文物化 Pass 接受该绑定，不重复警告。

若 HOST 调用传入 `(e, f, e)`，第一个和第三个实参引用同一个外部参数。在同一 AIV 上，即使中间为 `f` 构造了 session，第三次 PUT 仍复用第一次的 session。三个事件各自保留对应的 wait。若 `worker.submit` 将 `e` 和 `f` 绑定到同一个域，调用方必须显式让三次 PUT 共用一个 session。

例如，一次调用的 `(a, b)` 同属域 A，另一次调用的 `(c, d)` 同属域 B，两次调用各只需一个 session。若再用 `(a, c)` 调用同一个独立构造两个 session 的 kernel，就需要两种布局。[布局特化](../../../../src/ir/transforms/utils/specialize_urma_layouts.cpp) 让前两次调用使用只构造一个 session 的函数体，第三次使用构造两个 session 的函数体，并按需特化中间的分发函数。若显式要求 `(a, c)` 共享 session，编译仍会报错。

## 流水线位置

紧跟 [MaterializeCommDomainScopes](42-materialize_comm_domain_scopes.md)，
在 [InitMemRef](44-init_memref.md) 之前运行。此时流水线循环已完成复制，HOST 分发点仍能
标识内部通信域。内存规划会看到各特化 kernel 保留的构造点及最终的使用关系。
外部通信域在运行时绑定。

Pass 要求 `NoNestedCalls`、`CommDomainScopesMaterialized` 与 `AsyncHandleProvenance`。第一个由公共 tensor 前缀中的 `FlattenCallExpr` 产生，保证每个 session 参数已经是 `Var`；后两个由 `MaterializeCommDomainScopes` 产生，其中 `AsyncHandleProvenance` 保证每个可等待 event 都有唯一且可静态追溯的消费者，阶段 2 据此标记完成模式。

`AsyncHandleProvenance` 的 event/session 配对检查必须在本 Pass 去重**之前**运行。在 `s1` 上提交的 GET 后跟 `wait_event(e, s2)`，即使 `s1` 与 `s2` 的复用 key 相同也必须被报告；若先合并，`s2` 会被改写为 `s1`，这一不匹配就被抹掉了。流水线通常在 `MaterializeCommDomainScopes` 之后检查这一属性。
单独调用 `MaterializeAsyncSessions` 时也会检查原始定义。
如果等待操作通过别名引用了错误的 session，且源码位置信息可用，诊断会标明等待操作与两个构造点的位置。

[`MaterializeDistTensorCtx`](53-materialize_dist_tensor_ctx.md) 对物化后的上下文执行相同的通信域校验。每笔传输保留各自的远端窗口上下文。

Pass 产生的 `AsyncSessionsMaterialized` 属性检查四件事：

1. 每个显式 session 参数都在同一函数中引用更早的 `make_session` 结果；
2. 每个事件提交都带有完成模式，且与其 event 的消费者一致；`NoCqe` 提交没有消费者，被归类为 `"wait"`；
3. 事件的 wait 指明了提交该传输的 session；
4. URMA 传输的远端窗口（GET 的源、PUT 的目标，包括视图）与 session 的通信域兼容。RDMA 在提交时检查已注册窗口是否与 session 所属域一致。

其中 (2) 与 (3) 只有在本 Pass 运行之后才成立。因此该属性**不**在 `GetDefaultVerifyProperties()` 中：显式的降低前 `run_verifier()` 必须继续接受用户书写的单参数 `pld.system.wait_event(e)`，而补全该形式的正是本 Pass。它仍保留在 `GetVerifiedProperties()` 中，因此流水线只在 Pass 声明产生该属性的位置检查它，而不会更早。

(2) 的判定复用 Pass 标记时的同一次遍历，但走的是不抛异常的入口 `ClassifyEventTransfers` 而非 `CollectDeferredEventTransfers`——这样 `AsyncHandleProvenance` 缺陷会与其他属性一起作为诊断报出，而不会中断校验器；因此 Pass 与校验器不会对"哪个消费者拥有该 event"产生分歧。在 (3) 中，只有"缺少绑定"是新增的：`AsyncHandleProvenance` 已经会拒绝用户书写的、指向其他提交 session 的双参数 wait，并且必须在去重**之前**继续这样做。因此这里重复该比较，防的是 Pass 自身绑定出错，而不是用户书写的 IR。

对于 (4)，若局部来源缺失，则由后续的 `MaterializeDistTensorCtx` 检查。独立 InCore IR 中的不同窗口形参仍需单独创建 session。

## 源码

- Pass：[src/ir/transforms/materialize_async_sessions_pass.cpp](../../../../src/ir/transforms/materialize_async_sessions_pass.cpp)
- Verifier：[src/ir/verifier/verify_async_sessions.cpp](../../../../src/ir/verifier/verify_async_sessions.cpp)
- [会话改写测试](../../../../tests/ut/ir/transforms/test_materialize_async_sessions.py)与[域关系测试](../../../../tests/ut/ir/verifier/test_async_sessions.py)
