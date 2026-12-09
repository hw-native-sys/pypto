# 开发者文档

PyPTO 的构成：IR、pass 流水线、代码生成，以及围绕它们的基础设施。

本章面向**开发编译器本身**的人。如果你是在编写 PyPTO 程序，请从[用户手册](../user/index.md)开始。

## 子章节

| 章节 | 内容 |
| ---- | ---- |
| [IR](ir/index.md) | 节点层次、类型系统、算子、builder、parser、序列化、结构化比较 |
| [Passes](passes/index.md) | pass 框架与默认流水线中的每个 pass，按执行顺序编号 |
| [语言](language/index.md) | Python DSL 语法规范与外部 C++ kernel 接入 |
| [代码生成](codegen/index.md) | 把 IR lower 成 PTO-ISA 方言 MLIR 与编排层 C++ |
| [后端](backend/index.md) | 后端扩展、降级流水线与编译驱动 |
| [调试](debug/index.md) | 把 IR lower 成可执行的 PyTorch 脚本用于数值校验 |

## 顶层主题

| 页面 | 内容 |
| ---- | ---- |
| [PTO 项目生态](00-ecosystem.md) | 多仓库工具链 —— PyPTO、PTOAS、pto-isa、simpler、pypto-lib —— 及其组合方式 |
| [编译性能剖析](01-compile-profiling.md) | 内建的编译流水线墙钟计时 |
| [错误处理](02-error-handling.md) | `CHECK` 与 `INTERNAL_CHECK`、PyPTO 异常类型、失败信息中的 IR 源码位置 |
| [日志](03-logging.md) | 两套相互独立的日志子系统，以及如何判断一条消息来自哪一套 |
| [运行时 DFX 开关](03-runtime-dfx.md) | 通过 `RunConfig` 暴露的五个运行时诊断子特性 |
| [重放已有的 `build_output`](03-runtime-replay.md) | 不重新编译，直接重跑、修改并重新测量已编译的构建目录 |
| [模拟器 Trace 清洗](04-simulator-trace-cleaning.md) | 把 MindStudio Insight 二进制 dump 转成可读 trace |
| [逐任务 Ring Sizing](05-runtime-ring-sizing.md) | `RunConfig` 上的三个 ring 尺寸覆盖项及其调优时机 |
| [持久化 L3 执行](06-persistent-l3.md) | 在多个已 prepare 的分布式程序间复用同一个 worker |
| [内存图](07-memory-map.md) | 把 pass dump 渲染成可交互的片上内存 HTML 图 |
| [编译与执行入口](08-entry-points.md) | 全部编译与执行入口、各自所属的层，以及何时该用哪一个 |
| [分布式算子](distributed_ops.md) | N6 分布式算子家族 —— 对集合通信与低层原语的类型化 DSL 访问 |
| [PTOAS 算子状态矩阵](ptoas-op-status.md) | 编译器当前会发射哪些 PTOAS 公开与兼容算子 |
| [FP4](fp4.md) | 打包 E2M1x2/E1M2x2 类型、字节载体 ABI 与现有 E2M1 算子支持 |

## 按需运行 A5 分布式 CI

在以 `main` 为目标的开放 PR 中，等当前提交的自动 lint 通过后，在对话区新发一条 `/ci a5-distributed` 评论，
即可对该 PR 的临时合并版本单独运行 `onboard-tests-a5-distributed`。
若 lint 尚无运行记录、正在运行或已失败，请求会在设备排队前结束。lint 通过后需重新发送命令。
PR 最新提交上的 `ci/a5-distributed` 检查链接到运行记录和测试产物。
对同一 PR 提交重复发送命令会复用运行中或已成功的任务。若任务结束时未成功（包括超时），
可重新发送命令，新请求会关闭该次运行遗留的检查。新检查会记录所属 PR 编号，即使工作流运行已删除，
重新发命令也能关闭该 PR 遗留的检查。整条工作流重跑时，设备任务排队前就会显示本次尝试的检查。
单独重试结果回写时，回写任务会直接完成先前挂起的检查。
此任务仅由该评论命令触发。如果 PR 包含 `tests/st/distributed/test_l3_urma_async.py`，
则使用两张 A5 卡运行测试并跳过四卡用例；否则运行占位测试。占位测试通过不代表已验证硬件行为。

## 评论触发完整 CI

PR 专用 `CI` 工作流（`ci.yml`）在创建或更新时自动运行 `changes`、`toolchain`、`pre-commit` 和
`clang-tidy`，随后运行轻量 `lint-gate`；独立的 `Docs / build` 检查也会运行。纯文档 PR 保留自动跳过
`clang-tidy` 的规则。PR 不再自动启动设备测试或 wheel 构建。

包括 fork 在内的自动 PR 运行始终选择 lint，并从受信任的 PR base SHA 加载控制脚本。
因此，PR 中修改 `ci_control.py` 不会改变档位选择。控制脚本必须已存在于 main。
档位选择不依赖仓库变量，因为 fork PR 运行中这些变量可能为空。

这是现有 `pull_request` 流程的调度约定，不提供完整的防恶意占用 runner 保障。
PR 仍可以修改自己的 workflow、删除任务条件，或新增使用可用 runner 的任务。
`/ci full` 命令会校验 PR 版本，结果发布器也会验证受信任的调度来源，但它们均不限制
任意 PR 自行编写的工作流。强制执行该边界需要独立的 GitHub runner 访问策略
和受信任工作流限制。本次不修改这些管理员配置。

任何能够在 PR 下评论的用户，包括没有仓库写权限的外部贡献者，都可以在 PR 对话中
发布内容恰好为以下命令的评论：

```text
/ci full
```

`CI Command` 工作流要求 PR 处于打开状态且目标为本仓库的 `main` 分支，
从受信任的 `main` 调度 `CI Full`。
它固定 PR head、base 和测试合并提交（test merge）的 SHA，并在测试开始前
验证其 SHA 与 GitHub 当前测试合并提交一致，并验证父节点。支持 fork PR。
Full 测试基线取自实际测试合并提交的第一个父节点，不使用 PR 缓存的 `base.sha`，
也不把旧快照标记成最新 main；第二个父节点必须对应当前 PR head。
当快照 base 是实时 `refs/heads/main` 的祖先，且**落后 0–10 个提交**时，允许直接使用。
落后 11 个及以上、历史被重写或距离无法确定时拒绝请求。调度输入和运行标题记录实际
被测的 base。Lint 选择同一 PR head 且 base 仍属于 main 历史的最新自动运行。
放行 full 前，命令比较固定的 PR head 与实时 main：**落后 0–10 个提交允许继续，
落后 11 个及以上则拒绝**。只统计 main 已有、PR 尚未包含的提交，不统计 PR 自身新增的提交。
评论被拒绝后，会收到包含落后数量的回复，提示先 rebase 到最新 main、等待 lint，
再重新评论 `/ci full`。检查发生在调度和写入 pending 之前，full 准备阶段也会重复检查，
防止手动调度 PR full 绕过限制。自动 lint 和 main push CI 不受影响。
GitHub 尚未完成合并计算，或返回的父节点与当前 PR head 不一致时，命令在
GitHub 托管 runner 上每五秒轮询一次，重试窗口为 60 秒；符合条件的旧 base 快照会立即放行。
等待期间固定最初的 head 和实时 main 引用：版本变化、PR 关闭、目标无效或确认存在冲突
都会停止请求。Full 准备阶段再次验证固定的合并提交与 base、可合并状态，以及 PR head
和快照 base 相对实时 main 的落后数量。有冲突时需更新分支、等待 lint，再评论 `/ci full`。
API 错误、无效版本和不符合要求的快照 base 不会作为合并计算中的状态重试。
校验或调度失败时，独立任务会在 PR 下回复原因和命令运行的日志链接。
仅该任务持有评论写权限，准入任务仍为只读。回复按命令运行及其 attempt 去重。
若脚本尚未输出原因就失败，回复会指向日志；Actions 总结也会记录错误。
超时后需新发一条 `/ci full` 评论，编辑旧评论不会触发。API 错误后重试前，应先
检查调度是否已经创建 full 运行。
相同版本已有排队或运行中的请求时，不会重复调度。命令先直接验证当前状态
链接的运行，再搜索运行历史，因此即使运行列表尚未索引到新运行，也会保留已绑定的
pending 请求。原生 rerun 已开始、状态仍显示上次失败时，也会检查真实运行状态，
即使 main 已前进也不会重复调度。同一 head
已经有经过验证且仍符合落后提交数限制的 full 成功结果时，评论也不会重新调度或重置绿色门禁。评论权限允许用户
请求设备测试，不授予仓库写权限或合入权限；重复检测也不提供通用限流。
通过 PR 和版本校验后，命令会先写入 `ci/full=pending`，再调度运行，避免发布器
排队期间仍沿用之前的成功状态。只读准入任务先验证 PR 并固定 head，再加入
与发布器共享的 PR/head 队列。取得执行权后重新校验 PR 及其版本，写入 pending，
调度运行，并将 pending 状态绑定到返回的运行 ID。head 已改变时拒绝操作，避免在错误的锁下写入。
初始状态写入失败时不会调度。Pending 标记和 full 运行标题同时记录命令的运行 ID
与 attempt，因此调度响应丢失或运行 ID 绑定失败后，已创建的 full 仍能回写自己的结果，
旧运行不能清除新命令的标记。若未创建运行，可重新评论 `/ci full`。不带请求 ID 的
历史标记仍需手动恢复。即使运行历史尚未索引到新运行，发布器也会保留已绑定的新运行状态。

评论会在最新匹配的自动 PR 运行中 `pre-commit`、`clang-tidy` 通过后放行后续测试。
匹配范围包括 PR 编号、head SHA、工作流和 fork 身份；不同事件记录的 base 可以不同，
但仅当 base 是实时 main 的祖先时才可复用，避免 main 历史重写后沿用已脱离主线的 lint。
选取符合条件的最新运行，不能绕过较新的失败或取消记录。纯文档 PR 在验证
变更路径后可以复用已跳过的 `clang-tidy`。Lint 缺失、运行中或失败时拒绝请求，
等待评论期间不占用 runner。PR head 变化后必须有匹配的新 lint 结果。仅主线前进、
head 未变时不会重新运行 lint；full 测试固定的主线合并版本，复用该 head 的 lint 结果。

后续运行跳过两个 lint 任务，轻量门禁确认复用有效后再启动测试；版本校验和工具链
准备仍会执行。`/ci full` 根据测试合并提交相对其第一父提交的差异选择测试。只改 `docs/`、Markdown 或
`mkdocs.yml` 时复用 lint，涉及 `docs/` 时还会由 `docs-examples` 执行手册中的代码块。
独立的 `Docs / build` 在 PR 更新时构建文档站。独立的分布式模拟器示例和
两个 A5 寄存器示例（`01_register_add_mul.py` 和 `10_register_softmax.py`）只运行 `examples-tests`。
`basics`、`kernels` 和 `orchestration` 包会在导入时加载其中的示例，项目测试也会直接加载 A5 SIMT 示例。
修改这些示例还会运行仓库的单元、代码生成和系统测试，包括分布式和 A5 任务。修改 `examples/models/qwen3_tp/weights.py` 会运行对应的 CPU 权重测试。
同时修改文档和已覆盖的示例时，两组适用的检查都会运行。

其他代码变更（含上述检查未覆盖的示例、删除或重命名的示例脚本）会触发全量单测、示例、
代码生成、系统、分布式、pypto-lib、A5 和 wheel 任务。文件列表读取失败、为空或达到截断上限时
也会运行全量测试。缩小示例的测试范围前，CI 会核对被测基线与工作流版本的测试目录是否一致，
包括模拟器和引用示例的测试。
变更 `PTOAS_VERSION` 的 PR 必须同时通过 `serving-guard-a2a3` 和 `serving-guard-a5`。
两个任务调用 `hw-native-sys/pypto-serving@main` 的同一份 CI 工作流，分别选择 `unit-tests` 和
`v41-a5-smoke`，并传入本次测试的 PyPTO 合并提交 SHA。PyPTO 通过 `runner-labels` 为 A2/A3 选择 `npu-xp`，
为 A5 选择 `npu-a5`。Serving 维护模型测试和设备配置。在 PyPTO `main` 上手动启动 full 且不填写
PR 参数时，测试的是触发时的提交，两个选中的 serving 任务都必须返回成功。
Wheel 预热失败不单独
阻止合入，因为测试任务可以自行构建；所有适用测试都必须成功。

重测试仅定义在 `CI Full`（`ci-full.yml`）中，因此自动 PR 运行不会再创建整排重测试的
skipped 检查。公共准备和 lint 任务以 `ci-full.yml` 为源，运行
`python tests/lint/generate_ci_lint.py --write` 生成 PR 工作流；pre-commit 检查生成结果是否同步，
保证 PR 和 main 使用相同的 lint 实现。

发布器同时接受拆分前 `ci.yml` 和拆分后 `ci-full.yml` 创建的 full 运行，并校验各自的
工作流 ID。旧 run ID 仍可补写状态，原生 rerun 继续使用原工作流。跨工作流的新旧请求
按原始创建时间比较，不使用互相独立的运行序号。自动 lint 运行不能发布 full 成功状态。
main push 和不填写 PR 输入的手动运行使用 `CI Full`；Daily CI 和 Gemini Review 的策略不变。
已生成的历史 skipped 检查不会被删除，新运行使用拆分后的清晰列表。`ci.yml` 的身份和 lint
任务名称保持不变，使部署这个拆分的 PR 也能通过旧版 main 控制器复用 lint。

### 结果与重跑

PR 保留原有 lint 检查，并在 PR 检查列表中以独立的 `full / <job name>` 提交状态
（commit status）逐项展示后续任务，包括矩阵分支和直达原任务日志的链接。
这些状态不会向 lint 工作流增加任务。使用提交状态可避开 Actions 的 `GITHUB_TOKEN`
创建检查记录时的分组及 Details 链接覆盖问题。排队和运行均显示 pending，由说明文字区分；
跳过或中立结果显示 success，说明文字保留真实结论。只有 `ci/full` 判定必需测试是否通过。
切换前测过的提交还可能显示历史状态 `full / serving-guard`。
`CI Full Progress` 使用 GitHub 托管 runner，单个 full 运行时约每分钟读取 GitHub
元数据并刷新检查，不执行 PR 代码，也不向测试任务提供写入 token。并发运行增多或
共享 API 配额不足时降低刷新频率，预留 200 次请求给门禁发布器和其他自动化，
临时 API 错误（包括首次解析运行 ID 失败）使用有界退避重试。等待评论时
不会启动监控。实时监控最长运行五小时；汇总任务会显式调度最终结果同步，也能在
监控失败或超时后恢复。逐项检查仅用于展示：合入应要求 `ci/full`，不要逐项要求
`full / ...`，因为部分任务按条件执行或仅提供预热。

原生重跑向相同的 `full / ...` 状态项发布，包括沿用之前轮次的结果。GitHub 每个状态项
仅展示最新值，底层状态历史采用追加方式；未变化的结果不会反复发布。完整执行历史保留在
full 工作流中，每个状态链接到实际采用的任务。可信路由器按 PR 提交串行执行进度发布器，
避免旧运行覆盖较新发布器的结果。旧版发布器的历史检查记录仍保留在原提交上；更新 PR
分支后可得到仅使用新提交状态的干净展示。

`ci/full` 是 PR head 的提交状态（commit status），由 `CI Command` 初始化，
再由 `CI Full Status` 更新。绑定 full 运行 ID 后，`CI Command` 会显式调度
`CI Full Progress`。监控确认源运行属于受信任的 PR full 后，退出时才请求状态发布；
普通的 main 手动 CI 不会请求 PR 状态发布器。确认后的源运行 ID 会保留，因此
后续监控失败仍能请求状态同步。隔离的 `full-result` 任务也会调度
两个发布器，包括测试失败和原生重跑的情况。汇总任务发出的状态请求会先等待源运行
结束，再进入写入队列；五分钟轮询窗口内，状态读取失败会继续重试。
用于展示的逐项检查调度失败不会改变测试结果。因此不依赖 `GITHUB_TOKEN` 调度运行的 `workflow_run`
事件投递；这些事件仍保留为补充入口。无需额外 token 或 App 配置。
Full 运行时状态为 pending；只有 `full-result` 确认所有适用测试通过才会成功。
必要测试被跳过、缺失、失败或取消均不能满足该检查。结果发布器使用全新的
GitHub 托管 runner，只读取 GitHub 元数据，不执行 PR 代码或下载运行附件。
进入状态写入并发组之前，路由任务会校验事件的 main 分支、工作流身份和仓库，
再通过 REST 查询对应的精确运行轮次，读取完整运行标题。任务入口不再使用 webhook
中的显示标题进行过滤。路由器将已验证的身份传给发布器，发布器写入前重新读取实时状态，
防止无关运行挤掉正在排队的发布任务。命令和发布器共享设置了
`queue: max` 的并发组，旧事件不会替换已经排队的完成通知。GitHub 每组允许 100 个
等待任务，超出上限的新任务会被取消；被取消的命令或完成发布任务需要重试。

若测试已通过，但因遗漏回写导致 `ci/full` 仍为 pending，可在
**Actions → CI Full Status → Run workflow** 中选择 `main`，将已有 full 运行的
ID 填入 `run_id`。该操作仅同步元数据，不调度测试或占用设备 runner。
恢复入口使用相同的 PR/head/base 校验和写入队列，保留较新请求，不能将过期或失败的
运行改为成功。更新后的工作流合入 main 后，该入口才可使用。逐项检查缺失时，
同样可在 **Actions → CI Full Progress → Run workflow** 中填写该 `run_id` 进行恢复。

测试任务不持有写入状态或修改 Actions 的 token。`CI` 和 `CI Full` 两个工作流均声明
`cache-mode: read`，由 GitHub 缓存服务阻止写入，包括 PR 代码直接调用缓存 API。
托管 runner 通过同一次运行的附件共享 wheel，每次构建尝试使用独立名称。
附件过期或缺失时回退到本地构建。这也使 CI 的主分支运行只读 GitHub 缓存；
其他工作流和自托管 runner 的磁盘缓存策略保持不变。

在 GitHub Actions 的 full 运行页面选择 **Re-run failed jobs**。原测试版本保持
不变；汇总任务结合之前已成功的依赖和本次重跑结果判断是否通过。如果仅缺少
汇总任务，还需重跑该任务。汇总任务显式请求结果发布，发布器忽略被较新请求替代的运行。
实时监控退出后发起的重跑，会在汇总任务结束时同步逐项结果；需要恢复实时进度时，
使用现有运行 ID 调度 `CI Full Progress`。重跑旧运行仍使用原工作流代码，因此本修复
之前创建的运行仍需要手动恢复入口。若重跑开始事件未投递，之前成功的运行在原生重跑
期间可能保留绿色状态；需要重新执行合入门禁判定时，应提交新的 PR 版本。
若路由器查询运行失败，但事件来源及完整 PR 标题仍可验证，会排队执行仅能标记失败的
更新，避免旧绿色门禁因查询失败而保留。该路径保护经过验证的较新写入者，不能仅凭
事件数据标记成功。无法验证 PR 身份的事件会被拒绝；逐任务进度仍按原有机制重试 API。
发布时若发现 PR 已切换 head、关闭或改变目标，发布器会将原测试 head 标记失败，除非已有
经过验证的较新请求拥有该状态。因此，恢复原 head 或重新打开 PR 不会恢复旧的绿色结果。
只有从 `main` 发起的 dispatch 才参与请求去重或替代旧请求；
其他分支或引用发起的 dispatch 会被忽略。去重扫描从 PR 创建时间开始，同时查询所有状态，
达到 GitHub 搜索上限时拆分创建时间区间，避免状态切换使已有请求漏查。重跑旧请求不会取消新请求。新提交需要重新评论 `/ci full`。
如果 main 在运行期间更新，逐项任务继续同步真实状态，`ci/full` 在运行期间保持 pending。
成功结束后对 PR head 和实际被测 base 都按相同规则检查：落后 main 0–10 个提交可以通过，
任意一项落后 11 个及以上标记失败，
并在状态说明中提醒 rebase；主线历史不再包含测试 base 时也拒绝通过。
重复评论会复用同一 head 的进行中运行，以及仍满足该规则的成功结果。
此校验发生在发布时；成功发布后 main 再更新，不会自动撤销已有成功状态。合入时强制分支跟上最新 main 属于独立的 ruleset 策略，本 PR 不修改。
CI 比较测试合并提交与其第一父提交。如果 `main` 在 PR 分支创建后移动了文件，CI 会按合并后实际修改的路径选择检查。
比较失败或达到 GitHub 的 300 文件上限时，会启用所有条件检查。

如果无法读取实时运行信息，发布器先校验 GitHub 事件中的工作流、仓库、分支和运行身份，
再撤销门禁成功状态。事件数据不能用于判定成功；已验证属于较新请求或同一运行较新
attempt 的状态仍会保留。较新 attempt 必须通过对应轮次的元数据校验，不能仅信任状态 URL。
如果历史检索达到 GitHub 搜索上限，或无法读取工作流/PR/任务元数据，发布器会保留
能够验证属于较新请求或较新 attempt 的已发布状态；否则将 `ci/full` 标记失败，避免无法验证的
重跑继续沿用旧的成功状态。
此时重新评论 `/ci full`，即可创建历史查询窗口较小的新请求。
外部 `pr-rerun` 服务保持不变：仍可重跑符合条件的普通 PR CI，但不能发现和
授权这些手动调度的 full 运行。

`main` push、不含 PR 参数的手动 CI、Daily CI 和 Gemini Review 保留原有策略。
手动 PR 参数主要供评论处理器使用；四个参数均留空时，对 main 执行 CI。

### 管理员启用步骤

旧仓库变量 `CI_COMMENT_TIERS_ENABLED` 不再用作启用开关。PR 始终自动运行 lint；
设置、清除或修改该变量均不会启用自动 full CI。无需 GitHub App 密钥、公网
webhook 地址或服务升级。

1. 确保 main 的 ruleset 已将 `ci/full` 设为必需状态检查，保留 `pre-commit`、
   `clang-tidy` 和原有审批要求；可选来源时选择 GitHub Actions。
   完成后续验证前保留旧的重测试必需检查。评论处理器和控制脚本必须已存在于
   main，使本次升级 PR 能在合入前通过 `ci/full`。
2. 将更新后的工作流和脚本合入 `main`。
   更新测试 PR 分支以包含此版本，等待自动 lint 完成。没有包含 PR/head/base
   的 lint 运行标题的旧运行不能复用。
3. 在测试 PR 评论 `/ci full`，验证 fork 检出、实际测试失败、
   **Re-run failed jobs** 和最终 `ci/full` 状态；确认外部用户评论可以启动 full，
   不符合条件的 PR 无法启动 full，旧版本结果无法放行新提交。
   不要直接要求 dispatch 的 `full-result` job，因为它属于主分支工作流版本，
   并不直接挂在 PR head 上。
4. 确认 `ci/full` 已成为必需检查后，移除旧的逐项重测试要求，包括
   `unit-tests` 的矩阵检查。Lint 运行中这些检查可能被跳过或不出现，
   测试覆盖由 `ci/full` 汇总强制保障。

回滚时需要通过工作流和控制脚本代码恢复自动 full CI；清除旧变量不会生效。
恢复旧的重测试必需检查并在新运行中验证后，才能移除 `ci/full` 要求。
本实现针对当前 PR 合入流程；启用合并队列（merge queue）前
需要额外实现 `merge_group` 支持。

## 自动 PR 审查

`Gemini Review` GitHub Actions 工作流仅审查目标分支为 `main` 的非草稿 PR，在其创建、重新打开、更新或标记为
可审查（ready for review）时进行审查。工作流定义取自主分支的受信任版本，将 PR
head 作为不可信输入检出，并由独立的 GitHub 托管任务（GitHub-hosted job）发布结果。
这些 PR 事件创建三个检查。`prepare` 确认 PR 可审查后，`gemini-review` 将源码、本轮审查的 diff
和 PR 讨论交给 Gemini Neon。`publish` 在被审查的提交上发布一份审查结果。
所有结果均以 **Gemini Review** 发布。Gemini 完成审查且 PR 满足批准条件时，`github-actions[bot]` 可提交批准。

审查发现的问题在位置通过 diff 校验后会发布为行级审查评论，可以独立回复和标记解决。
位于 diff 之外、没有位置或位置无效的问题会保留在审查总结中。diff 之外的
已报告位置会在信息可用时链接到被审查的 head 或 merge-base 提交。可选的位置
元数据请求失败时，问题仍保留在总结中，不附加行级锚点或不可用的链接。同一提交上，本工作流
已经发布的相同行级评论不会重复发布。所有达到报告门槛的问题都会阻止自动批准，包括没有行级位置的问题。

### 讨论上下文与重新审查

每轮审查都会获取当前 PR 描述、普通对话评论、review 正文以及全部行内讨论和回复，
包括已解决（resolved）和过期（outdated）状态。Gemini 首审覆盖整个 PR 的常规入口及受支持的常见边界。
复审在当前 head 核实此前的问题，并检查自上次完整覆盖以来新增提交直接引入的回归。
head 未变时只复核旧问题。未解决的非行内问题引用之前的审查，简要说明现状。这些讨论内容作为证据，不能改变审查
策略。Gemini 必须结合专家解释和当前代码重新评估有争议的问题，并解释仍然存在的
分歧。重复但仍有效的问题可以引用同一模型先前的行级讨论线程，不再创建重复行内评论；
该问题仍会阻止自动批准。模型根据历史讨论判断语义是否相同；发布器只接受当前 PR
中由工作流机器人创建的根评论，并验证文件相同，或 PR 文件元数据明确记录旧评论
所在文件已重命名为当前问题所在文件，不要求行号或 diff 侧相同。
讨论读取失败或超过 8 MiB 快照限制时，工作流失败，
不会静默省略上下文。

P2 要求能指出本 PR 引入的回归、现实可达的触发条件、可观察的后果，以及合入前需要修复的理由。
diff 外问题必须能追溯到本次改动直接导致常规管线崩溃、静默错算或构建失败。
P1 限于主路径上的静默错算、数据竞争、死锁、确定性崩溃或越界、安全注入，以及 main 构建或子模块解析失败。
报错措辞、文档或测试断言同步、xfail 风格和可选 verifier 对齐均按 P3 忽略。

每项发现都须标明触发路径，以及相同输入在 PR 的 merge base 上能否复现。
发布器会从总结、行内评论和批准判断中滤掉存量问题、依赖非规范 Raw IR 或人为构造输入的问题，以及明确标为 P3 的问题。
如果 PR 改动了公开底层 API，其支持的调用约定发生回归，仍可报告。

批准依据本轮开始时采集的讨论快照。之后的讨论变化不会使其他条件仍有效的批准
失效；需要结合新增纠正重新评估时，请再次触发审查。

PR 作者或具有 write、maintain、admin 权限的协作者可以在没有新 push 时请求
重新审查，仅适用于目标分支为 `main` 的 PR。在 PR 的 **Conversation 页新增一条评论**，将以下命令独立放在一行
（前面可以附上解释）：

```text
/ai-review
```

引用或代码块中的命令、编辑已有评论、机器人评论、普通 issue 评论以及其他用户
的命令不会触发审查。引用文本与命令之间需要留一个空行；在该边界之前，
即使后续行省略了 `>` 标记，也不会触发命令。行内回复会作为上下文读取，但不会触发工作流；请在
Conversation 中发送命令。

评论触发的运行会先查找 `Gemini Review` 或 `Gemini Review Retarget` 创建的
`pull_request_target` 运行，并验证它对应当前 PR、head 提交及目标分支。已排队或正在执行的运行会被复用；
配置了重跑凭据的仓库会对已完成的运行重跑**全部任务**。这样会更新
PR 原有的 Actions 检查，并在同一次 attempt 中重新生成上下文和结果产物。
评论本身仍会产生一个独立的短路由运行，其 Actions summary 会链接到选中的
PR 运行。同一个 PR 的准备任务会串行执行，最多保留 100 个等待中的准备任务；
队列已满时，新到达的任务会被取消。

将仓库 secret `AI_REVIEW_RERUN_TOKEN` 设为仅限本仓库、具有 **Actions: write** 权限的细粒度 PAT。
该凭据只用于可信的评论准备步骤，以便更新原有的 PR 检查。缺少凭据时，命令会启动独立的 Gemini 审查，
保留原有检查。GitHub API 请求失败时会明确报错。只读查询使用具有 **Actions: read** 和 **Checks: read** 权限的
`GITHUB_TOKEN`。

路由从 PR 编号出发，完整分页读取当前提交的 GraphQL `statusCheckRollup`，
通过 Actions 检查获取工作流运行的 `resourcePath`，严格核对仓库路径后提取运行 ID，
避免依赖 GraphQL 整数宽度。每一页都必须仍对应请求审查的 PR head。
随后核对工作流、事件、目标仓库，以及产物中的仓库、PR 编号、head SHA 和
目标分支，不依赖工作流运行的源分支元数据。head 发生变化时会停止路由，
也不会回退到独立审查。小型身份产物保留
30 天，完整讨论快照保留一天。未过期的讨论快照也可用于验证运行身份。
若 GitHub 允许重跑的 30 天窗口内没有可验证的运行，则回退为独立审查，
并明确提示它不会替换 PR 原有的 Actions 检查。重跑使用原运行的工作流版本。
命令通过 `gemini-review-target-*` 和 `gemini-review-context-*` 产物识别仅使用 Gemini 的工作流。
如果当前 PR 只有已停用工作流的运行记录，命令会启动一次独立的 Gemini 审查。

Gemini 在专用 runner 上使用两个 Docker 卷，按目标仓库 ID 和 PR 编号保存对话和检查点。
它通过 `agy --conversation` 恢复保存的 `conversation_id`。受信任的宿主机在更新检查点前
校验实际返回的 ID，并一起记录已覆盖的 head 和 PR merge base。只有该 head 仍是当前 head 的祖先、
且 merge base 相同时，驱动才提供增量 diff。历史被改写、检查点缺失或属于旧模型、上一轮审查不完整时，
都会重新审查整个 PR。每轮均可读取完整 Git 历史和当前讨论。

关闭 PR 时，`Gemini Review Cleanup` 删除 `pypto-gemini-sessions-<repository-id>-<pr-number>`
卷及其 `-index` 卷。草稿、已合并的 PR 以及已禁用审查的仓库也会执行清理。
清理任务限时 30 分钟，在同一把锁下先回收 Gemini 容器和私有网络，再清理这个 PR 的会话卷。
即使前一步失败，任务仍会尝试清理卷。任一步失败，任务都会报告失败。
Gemini 审查和清理按仓库 ID 和 PR 编号加独占锁，直到写完检查点或移除会话卷。
不同 PR 可以并行。创建或恢复卷之前，可信宿主机查询会检查当前 PR 状态、
head 和最近一次关闭事件；卷标签记录该关闭事件，使重新打开的 PR 开始新会话，
延迟到达的清理保留新会话并删除旧卷。排队的审查发现 PR 已关闭、变为草稿或
head 已更新时，会跳过审查和产物发布。GitHub 状态仍可能在读取后变化；排队的
审查与清理任务会在锁内再次检查。

宿主启动器为临时 Gemini 容器和私有网络设置仓库、运行及尝试次数标签。
独立的 `always()` 步骤会在执行结束或取消时删除本次尝试的容器和私有网络。会话卷和共享代理继续保留。

开始下一次审查前，可信宿主机代码会在审查锁内检查遗留资源。
它使用 **Actions: read** 权限查询 GitHub，只有资源所属的准确运行尝试为
`completed`，且仓库和工作流身份一致时才删除资源。只通过归属标签发现资源；
缺少完整标签的历史遗留资源需要单独进行一次人工清理。仍在运行的尝试及其他仓库的资源
会保留；API 失败时会在删除任何遗留资源前停止启动。
Runner 故障可能阻止 `always()` 步骤执行，下一次在同一宿主机启动的审查会回收
遗留 Docker 资源，但不会回收宿主机故障遗留的临时凭据文件。

仓库 Actions 变量 `NEON_REVIEW_ENABLED` 设为 `true` 时启用审查，设为 `false` 时禁用审查。
关闭 PR 时均会清理会话。

Gemini Review 沿用 `NEON_REVIEW_ENABLED` 控制审查，沿用 `NEON_REVIEW_AUTO_APPROVE` 控制自动批准。
更名时保留这两个变量的现有配置。如果历史运行仍可手动重跑，只关闭本次更名前已停用工作流的变量。
独立的 GitHub App 处理 Codex 自动审查和 `@codex review`。请在
[Codex 设置](https://chatgpt.com/codex/cloud/settings/code-review)中关闭该仓库的 Code Review。

Gemini 审查继续使用带有 `Linux`、`ARM64` 和 `cpu-codex` 标签的专用自托管运行器。
可信驱动通过 GitHub CLI（`gh`）在宿主机查询状态，并调用已安装的 `~/.local/share/pypto-gemini-review/run`。
GitHub token 只在宿主机上使用。

启用前部署以下两个命令：

```text
run review-session [--session-lock-fd FD] --model MODEL --effort high --session-volume VOLUME [--print-timeout 20m] [--conversation UUID] INPUT_DIR RESULTS_DIR
run auth-maintenance --model MODEL
```

审查工作流使用 `gemini-4-neon-high`，推理强度为 `high`。账号维护使用同一模型 ID。
启动脚本沿用非 root 容器、临时 Google OAuth 副本、代理和固定镜像
`localhost:5000/pypto-gemini-review@sha256:886e02ba2f1612d52f7c4ec76ff8b6d25e1b8c586be90ee3c006fcf52af0b99e`。
将输入目录的 `workspace`、`discussion.json`、`schema.json`、`pr.diff` 分别只读挂载到
`/workspace`、`/review-discussion.json`、`/review-schema.json`、`/pr.diff`。
runner 校验授权提交的完整 Git 对象，检出时禁用钩子，将仓库符号链接还原为记录目标的文本。
指定的会话卷只保存当前 PR 的 Gemini 对话数据。独立检查点卷、持久登录态、其他 PR 的会话和 GitHub 凭据留在模型容器外。
仅为每次运行新建的临时容器和专用网络设置 `org.pypto.gemini-review.` 前缀的
`repository`、`run`、`attempt` 标签，分别取自启动器环境的 `GITHUB_REPOSITORY_ID`、`GITHUB_RUN_ID`、`GITHUB_RUN_ATTEMPT`。

把受信任的 `INPUT_DIR/prompt.txt` 传给 `agy -p`，原样传入模型、推理强度、
`--output-format json` 和 `--json-schema /review-schema.json`。从可信配置启动，禁用 PR 自带的指令、技能和命令。
续聊时传入指定 UUID。原生 stdout 存入 `RESULTS_DIR/result.json`，stderr 单独私有保存，退出码原样返回。
驱动校验 `SUCCESS`、会话 ID 和 `structured_output`，再上传审查结果 `response.txt`。
审查字段校验失败时，Actions 日志会显示该字段在 `structured_output` 中的路径、失败原因、规则要求和实际收到的 JSON 类型。
这条诊断只公开格式信息，模型原文和未知字段名保持私有。
原有的 `run review` 可继续用于独立 diff 审查。原生响应格式见 [Antigravity CLI 无交互模式文档](https://antigravity.google/docs/cli/headless/)。

每次调用时，CI 通过 `--session-lock-fd` 将已持有的 PR 锁传给宿主启动器。启动器核对文件描述符是否对应
该 PR 的锁文件，并将描述符保留在宿主机。驱动还以共享模式持有 `ci.lock`，以兼容使用独占锁的旧版驱动。
启动器只在为审查复制凭据时持有独立的 OAuth 锁。

CI 显式传入 `--print-timeout 20m`，宿主机为这次调用预留 21 分钟。整个任务限时 50 分钟，包含检出和等锁的时间。
调用失败时，驱动从 `~/.local/state/pypto-gemini-review/diagnostics/<repository-id>/<run-id>/<run-attempt>/call-<n>/summary.json`
读取诊断，在任务日志中显示退出状态、是否触发超时，以及能识别的错误码和对应的重试标记。
每次调用前，任务都须剩余至少 31 分钟，其中宿主机最多使用 21 分钟，另留 10 分钟用于结果校验、上传重试和清理。
只有诊断明确标记为可重试，且在等待 10 秒前后核对时间都充足时，才重试一次。`agy` 触发输出超时会结束本次审查。

Actions 日志会记录驱动开始等待和取得 PR 会话锁的时间，以及每次宿主调用的开始时间、退出时间、退出码和耗时。
驱动也标记资源清理、PR 会话准备、检查点读取和写入。即使没有生成调用目录，这些宿主命令失败时也能看到阶段和退出码。
如需记录实际 `agy` 进程的启停，宿主可在本次调用的 `summary.json` 旁原子写入 `timing.json`。
观察到进程启动就写 `agy_started_at`，观察到退出再补上 `agy_finished_at`。
两个字段均为 UTC 时间，例如 `2026-11-30T08:00:00.123456Z`。
驱动在宿主调用期间就会读取记录，每个时间点只显示一次。任务被取消时，日志可能停在最后观察到的阶段。

如需保留私有失败快照，宿主可在审查过程中逐条持久化本次调用的步骤序号、类型、状态和时间戳。
失败或取消后，根据已保存的事件和实际观察到的退出信息，在 `failure.json` 中记录最后完成的步骤、
仍在执行的工具和距最后一个事件的时间。把事件记录放在临时结果目录之外，清理后仍可重建快照。
缺少记录的时段标为未知，快照中省略提示词、工具参数、输出和凭据。

部署验收使用独立测试卷和全新容器。同一 PR 恢复首轮会话并复述上轮随机值，换一个 PR 验证隔离；
另验证模型能结合源文件和讨论给出带行号的问题，以及登录维护在无 PR 数据时可独立执行。
在测试审查运行期间，使用同一组运行标识执行一次 `cleanup_ai_review_resources.py --current-gemini`。
确认本次容器和专用网络已删除、会话卷仍在、共享代理仍然健康。遇到并发删除或网络端点正在脱离时，
清理脚本会按原 Docker ID 重试，重试窗口为 20 秒。
如 Google 要求重新交互授权，在 SSH 终端执行 `~/.local/share/pypto-gemini-review/run login`。

`.github/scripts/` 中的独立 CI 辅助脚本支持 Python 3.8 及更新版本。
脚本延迟求值类型注解，避免导入时依赖 Python 3.9 的内置泛型或 Python 3.10 的联合类型
运算符。该兼容范围仅限这些宿主机脚本；PyPTO 本身仍要求 Python 3.10 及更新版本。
辅助脚本测试随常规 Python 3.10 单元测试任务运行。CI 没有专门的 Python 3.8
辅助脚本测试检查。审查工作流使用宿主机解释器，不安装 Python，也不依赖审查容器内的
Python 版本。

Gemini 结果上传最多尝试三次，每次限时两分钟。失败后分别等待 10 秒和 30 秒，
重试会替换同一次运行和尝试的残留产物。三次均失败时，Gemini 检查失败，发布器会撤销当前版本先前的自动批准。

`Gemini Review Auth Maintenance` 每周运行，也可通过 **Run workflow** 手动触发。
Gemini 的 `auth-maintenance` 在无 PR 挂载的可信环境中执行固定提示词，需要刷新时在 OAuth 锁下
保存 Google 凭据。常规审查容器只接收临时凭据副本。

### 自动批准

在仓库 Actions 变量中设置 `NEON_REVIEW_AUTO_APPROVE=true`，并允许 GitHub Actions 创建和批准 PR。
将该变量设为 `false` 可只发布反馈。仓库的必需 CI 检查仍然生效。
由 `github-actions[bot]` 创建的 PR 只接收评论而不批准，因为 GitHub 不允许作者
批准自己的 PR。

可信 Gemini 驱动审查已授权快照对应的 head，通过 `agy --json-schema` 请求结构化 JSON。
提示词、Schema 和发布脚本取自工作流提交（`github.workflow_sha`）。自动批准要求当前运行的本次尝试中
Gemini 已完成审查、结果符合 Schema、按策略过滤后没有可报告的问题，且 head SHA、base 分支名和审查时的 merge base 均未改变。
即使另一分支指向相同 SHA，修改目标分支也会使审查失效。

无效、空白、超长、相互矛盾或不完整的输出均不会批准。
发布器决定是否批准时，不读取分支保护规则、CI 结果或合并状态。
`APPROVE` 只记录代码审查结果，不会合并 PR。请求合并时，GitHub 会另行检查已配置的
CI 检查和冲突。工作流不要求批准前 head 与 base 保持最新。
审查正文会记录当时检查的 base SHA；base 分支正常前进、merge base 保持不变时，
发布器不会因此撤销审批。如果 base 被改写且 merge base 变化，PR diff 也可能变化，
发布器会将审查结果视为失效。发布后若 merge base 引入新变化，GitHub 配置的
过期审批规则仍可能另行撤销审批。
如果无法核实 merge base，发布器仍会通过 `COMMENT` 总结发布审查发现，不附加未核实的
行级位置，也不会批准。
批准后再次核对提交；若发布期间发生更新或核验失败，则撤销刚提交的审批。
重新审查时，即使模型失败或缺少结果文件，也会撤销本工作流之前的自动批准。
人工批准保留。

`Gemini Review Retarget` 处理 PR 编辑事件。更换目标分支时，其 GitHub 托管任务只运行
受信任工作流版本的代码，即使审查已禁用、PR 为草稿或由机器人修改目标分支，
也会撤销此工作流及其前身发布的有效自动批准。符合条件的新审查只有在撤销成功后才启动。
仅修改标题或正文不会启动审查，也不会取消已有审查。撤销任务使用独立的并发组，
新事件不会取消正在执行的撤销。GitHub 事件投递和任务调度
是异步的，因此撤销审批与修改目标分支并非原子操作。

修改 `.github`、`.claude`、`.codex`、`.agents` 下的文件，或修改 `AGENTS.md`、
`AGENTS.override.md`、`CLAUDE.md`、`.gitmodules` 时，必须人工审查。根目录 `runtime` 子模块的 gitlink 更新、移除、
替换或重命名同样必须人工审查。发布器同时检查重命名前后的路径。
如果无法核实完整的变更文件列表，则不自动批准。

自动批准是 AI 判断，并非正确性证明；结构化输出不能消除提示注入和漏检风险。
允许 Actions 审批的设置对仓库中所有拥有 PR 写权限的工作流生效。隔离审查器内的凭据快照仍可能通过编码后的输出泄露。公共仓库的审查基础设施
应优先采用隔离凭据的 API 代理。模型进程不会获得 GitHub 审批令牌。

工作流必须合入默认分支后才生效，因为 pull-request-target 使用默认分支的工作流。
正式依赖自动批准作为合并条件前，应在受控 PR 上验证首次无问题审查，
核对实际 review 的 commit ID 和 `APPROVED` 状态。

## 另请参阅

- [PTO ISA 参考](../reference/index.md) —— 后端所面向的硬件模型。
- [运行时文档](https://www.pypto.ai/simpler/) —— 执行已编译程序的调度器。
