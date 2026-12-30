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
| [Worker 的环形缓冲区定容](05-runtime-ring-sizing.md) | 如何为一次性执行和复用的 Worker 设置容量 |
| [持久化 L3 执行](06-persistent-l3.md) | 在多个已 prepare 的分布式程序间复用同一个 worker |
| [内存图](07-memory-map.md) | 把 pass dump 渲染成可交互的片上内存 HTML 图 |
| [编译与执行入口](08-entry-points.md) | 全部编译与执行入口、各自所属的层，以及何时该用哪一个 |
| [分布式算子](distributed_ops.md) | N6 分布式算子家族 —— 对集合通信与低层原语的类型化 DSL 访问 |
| [PTOAS 算子状态矩阵](ptoas-op-status.md) | 编译器当前会发射哪些 PTOAS 公开与兼容算子 |
| [FP4](fp4.md) | 打包 E2M1x2/E1M2x2 类型、字节载体 ABI 与现有 E2M1 算子支持 |

## CI 测试任务

下表中的大部分任务沿用首个测试套件在 `tests/ci/suites.py` 中的名称。
`ut` 表示单元测试，`st` 表示系统测试。`shard` 指测试分片，即一组测试用例。
A2/A3 的两个任务分别运行 A 组（`shard-a`）和 B 组（`shard-b`），资源充足时可以并行执行。

| 任务 | 测试范围 |
| ---- | -------- |
| `ut-host` | 主机端单元测试和仓库 lint 测试 |
| `st-codegen` | 无需上板的代码生成测试 |
| `st-a2a3-shard-a` | 示例、测试框架、通用运行时、进程隔离和 Torch-NPU 互操作测试 |
| `st-a2a3-shard-b` | 算子、跨核、分页注意力、Torch-NPU eager、capture 和双进程 SHMEM 测试 |
| `st-a2a3-dist` | A2/A3 分布式和多卡测试 |
| `st-a5-onboard` | CI Full 中的 A5 真机测试 |
| `test-sim` | PTOAS 单元测试，以及 A2/A3 和 A5 模拟器测试 |
| `st-a5-daily` | Daily CI 中的 A5 真机测试 |

分片 A 将 Torch-NPU 互操作测试与其他 `st-a2a3-isolated` 用例一起运行。
该套件和分片 B 的 `st-a2a3-torch-npu` 各使用两个 worker，每个 worker 独占一张卡。
两个套件均需安装 `torch_npu`，每个用例通过 `--forked` 在独立进程中运行。

## 每张卡运行一个系统测试 worker

在已激活环境的工作树中运行 `python -m pytest tests/st/runtime/ops/test_gemv_a5.py --platform=a5 --device-workers=4`，
框架会通过一次 `task-submit` 申请四张卡。每个 xdist worker 可通过 `device_ids`、`test_config.device_id`
或自身的 `TASK_DEVICE` 取得分配给它的物理卡号。卡数可以是任意正整数。在已有分配内运行时，卡数一致就会复用。
`--task-queue-timeout` 和 `--task-max-time` 分别设置排队和执行的秒数。
此模式适用于各自只需一张卡的测试。只收集用例或只生成代码时不申请卡。

## 流水执行已准备好的上板测试

CI Full 的四个套件都使用 16 个准备线程，每批最多包含 64 个不同的编译键。
当最早就绪的键达到等待上限或准备结束时，主机也会发布未满的批次。

| 套件 | 设备 worker 数 | 每个 worker 的卡数 | 未满批次等待上限 |
| ---- | -------------: | -----------------: | ---------------: |
| `st-a2a3-shard-a` | 2 | 1 | 60 秒 |
| `st-a2a3-shard-b` | 1 | 1 | 10 秒 |
| `st-a2a3-dist` | 2 | 2 | 45 秒 |
| `st-a5-onboard` | 4 | 1 | 20 秒 |

例如，在能访问设备队列的已激活工作树中运行分布式套件。

```bash
python -m tests.ci.run_suite --suite st-a2a3-dist --stream-batch-size 64 --stream-max-wait 45
```

省略 `--stream-batch-size` 或设为 0 时，等全部准备完成后再申请设备。
默认等待上限为 10 秒。主机按平台和运行时组批。每次申请最多连续处理 4 个就绪批次
（`--stream-max-batches`，范围 1–4），设为 1 即每批单独申请。没有就绪任务时立即还卡。

普通单卡用例由一个 worker 执行兼容批次的编译产物。主机上的 pytest 校验已保存的输出，
同时由单独的设备进程处理剩余用例。批次上限大于 1 时，最后几个小批次可以与剩余用例共用一次申请。

多 worker、多卡或混合用例使用 pytest 执行。调度器按套件配置申请卡，拿到卡时重新检查就绪批次。
例如，两个双卡 worker 分到两组互不重叠的卡。每个 worker 运行原来的测试函数，分布式测试仍由
原有 fixture 负责 rank 初始化和结果校验。依赖多个程序的测试和隔离测试等到准备完成再执行。
和这些测试共用编译键的用例也留到最后处理。

准备结束后，默认策略在同一次设备申请内执行剩余测试，普通测试和隔离测试使用独立的 pytest 进程。
如果排队期间已准备完毕，整个套件只需申请一次。设备申请失败或结果缺失时直接报错，不重复上板。
合并的 JUnit 报告保留原始 ID。

A2/A3 和 A5 上板套件都显示 pytest 会话信息、分组进度、结果计数和耗时。
在 GitHub Actions 中展开套件末尾的 `Test cases`，可以查看带类名和参数的完整 pytest 用例 ID。
标题列出选中、跳过和缺失结果的数量。缺失结果指 pytest 已选中该用例，但未报告完成。
清单只覆盖本次选中的用例，无法发现收集前就被排除的测试。

流水执行时，进度条始终表示整个套件的进度。带目录名的行显示刚完成的分组及其结果，
`running...` 和 `complete` 显示累计结果。实时行和 `TOTAL` 显示套件运行至今的总耗时。
分组汇总中的 `pytest=` 统计每轮该组从第一条 pytest 报告到最后一次清理结束的时间。
重叠时段只计算一次，排除轮次间隔、设备排队和独立执行编译产物的时间。
`executed` 表示已拿到设备输出、等待校验的用例数。
`pass`、`fail`、`skip` 和 `xfail` 只统计 pytest 报告的结果。主机校验和剩余用例共用一份汇总。

套件产物的 `stream-logs/` 保留完整日志和各轮用例清单。双进程 SHMEM 步骤按运行时分组，
准备日志、上板日志和各 rank 的 JUnit 报告保存在 `st-a2a3-shmem-reports` 中。

对比不同运行时，请核对 `total_sec` 和 JUnit 测试 ID。`timings.json` 的 `streaming` 字段中，
`keys_executed_before_manifest` 统计准备结束前已完成整批执行的编译键数。
`batch_allocations` 统计成功申请次数，包含 xdist 的最后一轮申请。单卡直接执行产物时，
单独处理剩余用例的申请不计入此值。
`batches_in_native_pass` 统计与剩余用例合并执行的批次数。
`batch_submit_sec` 包含排队和启动时间，`batch_execute_sec` 只统计分配到设备后的批次循环时间。
`prepare_execute_overlap_sec` 包含排队时间，这些时间均不能直接表示设备利用率。
编译和 golden 耗时分别按并行线程累加。

## A5 真机 CI

`st-a5-onboard` 用 `--collect-only --precompile-workers=16 --prepared-cases=DIR`
并行准备能由测试框架发现的 mixed-kernel、GEMV 和 MX 用例，将编译产物、输入和 golden 输出写入
当前工作树的新目录。准备期间通过 `--prepared-cases=DIR` 和 `--device-workers=4` 让四个 worker
执行已准备的测试。标记为需要进程隔离的用例由另一次 pytest 调用执行。
HF32 用例在测试体内修改编译器行为并编译。

## 按需运行 A5 分布式 CI

在以 `main` 为目标的开放 PR 中，等当前提交的自动 lint 通过后，在对话区新发一条 `/ci a5-distributed` 评论，
即可对该 PR 的临时合并版本单独运行 `onboard-tests-a5-distributed`。
若 lint 尚无运行记录、正在运行或已失败，需在 lint 通过后重新发送命令。lint 通过后，工作流先在 PR 当前提交上创建
`ci/a5-distributed` 检查，再校验临时合并提交。该合并提交的第二个父提交必须是 PR 当前提交，第一个父提交必须在
`main` 的历史中，且最多落后 10 个提交。若校验失败，检查会显示原因并链接到工作流日志。
设备任务运行后，同一检查会链接到运行记录和测试产物。
对同一 PR 提交重复发送命令会复用运行中或已成功的任务。若任务结束时未成功（包括超时），
可重新发送命令，新请求会关闭该次运行遗留的检查。新检查会记录所属 PR 编号，即使工作流运行已删除，
重新发命令也能关闭该 PR 遗留的检查。整条工作流重跑时，设备任务排队前就会显示本次尝试的检查。
单独重试结果回写时，回写任务会直接完成先前挂起的检查。
此任务仅由该评论命令触发。如果 PR 包含 `tests/st/distributed/test_l3_urma_async.py`，
则使用两张 A5 卡运行测试并跳过四卡用例；否则运行占位测试。占位测试通过不代表已验证硬件行为。

## 评论触发完整 CI

自动 lint 和按需 full CI 都使用 GitHub 为该 PR 生成的测试合并提交，fork PR 也适用。
PR 对工作流 YAML、复合 action 和 `ci_control.py prepare` 的修改会和被测代码一起运行。
自动 `CI` 工作流（`ci.yml`）执行 `changes`、`toolchain`、`pre-commit`、`clang-tidy` 和
`lint-gate`。独立的 `Docs / build` 检查同时运行。纯文档 PR 仍可跳过自动 `clang-tidy`。

公共作业定义位于 `ci-full.yml`。修改其中的准备或 lint 作业后，运行
`python tests/lint/generate_ci_lint.py --write` 重新生成 `ci.yml`。Pre-commit 检查两份文件是否同步。
打开、重新打开或更新 PR 时，独立的 `CI Full PR` 工作流会记录合并提交 SHA。
首次运行只记录版本，设备测试和 wheel 构建等待评论触发。

任何能在该 PR 下评论的用户，都可以为以本仓库 `main` 为目标的开放 PR 请求完整测试。
新发一条仅包含以下内容的评论即可。

```text
/ci full
```

1. `main` 上的 `CI Command` 检查当前 PR 和 GitHub 的测试合并提交。若 GitHub 仍在计算可合并状态
   和父提交，最多等待 60 秒。PR 有冲突或准入过程中 head 发生变化时，需要重新请求。
2. 最近一次符合条件的自动 lint 必须与 PR 编号、head、工作流 ID 和 fork 匹配，其 base 仍须在
   main 历史中。整个工作流须成功，包括 PR 新增的 lint 作业。命令还会逐项检查 `pre-commit` 和
   `clang-tidy`，已验证的纯文档 PR 可跳过 `clang-tidy`。较新的失败、取消或尚未完成的运行会阻止复用旧结果。
3. 命令找到匹配的 `CI Full PR` 运行并核验其固定的合并提交。第二个父提交必须是当前 PR head，
   第一个父提交作为实际测试的 base，用于判断变更路径。PR head 和测试 base 最多可落后实时
   main **10 个提交**，且 main 仍须包含该 base。因此，即使 GitHub 在 lint 后刷新了合并引用，
   符合条件的原始快照仍可测试。
4. 命令在该 PR/head 的共享写入队列中，将 `ci/full=pending` 绑定到已有运行 ID 和下一次 attempt，
   然后请求 GitHub 原生重跑。重跑保留原始 PR 事件、合并 SHA 和 fork 权限，从同一提交调用
   `./.github/workflows/ci-full.yml`。测试开始前会再次检查 head、合并提交、请求绑定和 lint 结果。

同一版本已在运行，或已有满足新鲜度限制的成功结果时，重复评论会保留该结果。新绑定的重跑有一分钟
等待 GitHub 更新状态，之后可再次评论来重试中断的请求。命令失败时会在 PR 下回复原因和日志链接。
编辑已有评论不会触发新请求。

Full CI 复用已验证的 lint 结果。纯文档 PR 也运行核心测试。测试范围包括单元、示例、
代码生成、系统、分布式、pypto-lib、A5 板上测试及模拟器测试；自托管测试作业在初始化阶段直接通过各 runner
宿主机的本地缓存构建或复用 wheel，不再运行独立的 wheel 预热作业。
文档变更会启用 `docs-examples`。变更 `PTOAS_VERSION` 时，`serving-guard-a2a3` 和
`serving-guard-a5` 都须通过。它们向 `hw-native-sys/pypto-serving@main` 传入被测 PyPTO 合并
SHA，分别在 `npu-xp` 上选择 `unit-tests`、在 `npu-a5` 上选择 `v41-a5-smoke`。变更分类比较
固定提交，文件列表不可用或达到上限时会保守地启用条件测试。

### 结果与重跑

GitHub 直接在 PR 下展示 full 工作流的作业检查和日志链接。`ci/full` 是 PR head 上的必需提交状态。
命令处理器和状态发布器在 GitHub 托管 runner 上加载 `main` 中的代码。PR 测试作业使用只读权限和
`cache-mode: read`，并在初始化阶段使用宿主机本地 wheel 缓存，不再跨作业传递 wheel 产物。PR 工作流可选择的自托管 runner 由仓库的
runner 访问策略决定。

`CI Full Status` 核实绑定的运行 ID 和 attempt、PR head 及合并提交的父节点，并检查 GitHub
记录的被调用 `ci-full.yml` 是否来自该 PR 的合并引用和 SHA。当前 attempt 的 `full-result` 须通过
该版本的作业要求，且测试 base 仍须满足新鲜度限制。原生部分重跑会
保留此前 attempt 中成功的依赖作业。未绑定的运行或更早的 attempt 无法为较新的请求写入结果。
命令在请求重跑前先启动受信任的 `CI Full Progress` 监视器，即使重跑请求的响应丢失，完成后也能补写状态。

在同一版本上可选择 **Re-run failed jobs** 重跑失败项，或在失败后再次评论 `/ci full` 重跑全套。
新的 head 需要新的 lint 和评论。若超过 GitHub 的重跑期限，更新或重新打开 PR 即可创建新的运行。
若已有测试结果但门禁仍为 pending，可在 `main` 上选择 **Actions → CI Full Status → Run workflow**
并填写 full 的运行 ID。使用同一 ID 运行 **CI Full Progress** 可恢复监控。
旧版从 `main` 调度的 `ci-full.yml` 或更早的 `ci.yml` 运行仍支持原版本重跑、状态恢复和逐项状态同步。

### 管理员启用步骤

1. 保留 main ruleset 中的 `ci/full`、lint 和审查要求。
2. 将命令处理器、发布器和 PR 工作流合入 `main`。PR 评论使用默认分支上已安装的处理器。
   更新或重新打开已有 PR 以创建 `CI Full PR` 运行。此流程使用仓库内置 token。
3. 在测试 PR 中修改一项 lint 步骤或 full 作业，评论 `/ci full` 后核对日志。验证 fork、作业失败、
   **Re-run failed jobs** 及最终的 `ci/full` 状态。

迁移分支保护时，先保留已有的重测试要求，直至新的 `ci/full` 在测试 PR 上通过。回滚时先恢复并验证
原有要求，再移除 `ci/full`。启用合并队列还需单独支持 `merge_group`。

推送到 `main` 或在 `main` 上手动运行 `CI Full` 时，测试该 main 版本。手动运行也会执行两项
serving 检查。测试 PR 版本使用评论入口。

## 自动 PR 审查

`Neon Review` GitHub Actions 工作流仅审查目标分支为 `main` 的非草稿 PR，在其创建、重新打开、更新或标记为
可审查（ready for review）时进行审查。工作流定义取自主分支的受信任版本，将 PR
head 作为不可信输入检出，并由独立的 GitHub 托管任务（GitHub-hosted job）发布结果。
这些 PR 事件创建三个检查。`prepare` 确认 PR 可审查后，`neon-review` 将源码、本轮审查的 diff
和 PR 讨论交给 Gemini Neon。`publish` 在被审查的提交上发布一份审查结果。
所有结果均以 **Neon Review** 发布。Neon 完成审查且 PR 满足批准条件时，`github-actions[bot]` 可提交批准。

审查发现的问题在位置通过 diff 校验后会发布为行级审查评论，可以独立回复和标记解决。
位于 diff 之外、没有位置或位置无效的问题会保留在审查总结中。diff 之外的
已报告位置会在信息可用时链接到被审查的 head 或 merge-base 提交。可选的位置
元数据请求失败时，问题仍保留在总结中，不附加行级锚点或不可用的链接。同一提交上，本工作流
已经发布的相同行级评论不会重复发布。所有达到报告门槛的问题都会阻止自动批准，包括没有行级位置的问题。

### 讨论上下文与重新审查

每轮审查都会获取当前 PR 描述、普通对话评论、review 正文以及全部行内讨论和回复，
包括已解决（resolved）和过期（outdated）状态。Neon 首审覆盖整个 PR 的常规入口及受支持的常见边界。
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

评论触发的运行会先查找 `Neon Review` 或 `Neon Review Retarget` 创建的
`pull_request_target` 运行，并验证它对应当前 PR、head 提交及目标分支。已排队或正在执行的运行会被复用；
配置了重跑凭据的仓库会对已完成的运行重跑**全部任务**。这样会更新
PR 原有的 Actions 检查，并在同一次 attempt 中重新生成上下文和结果产物。
评论本身仍会产生一个独立的短路由运行，其 Actions summary 会链接到选中的
PR 运行。同一个 PR 的准备任务会串行执行，最多保留 100 个等待中的准备任务；
队列已满时，新到达的任务会被取消。

将仓库 secret `AI_REVIEW_RERUN_TOKEN` 设为仅限本仓库、具有 **Actions: write** 权限的细粒度 PAT。
该凭据只用于可信的评论准备步骤，以便更新原有的 PR 检查。缺少凭据时，命令会启动独立的 Neon 审查，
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
如果当前 PR 只有已停用工作流的运行记录，命令会启动一次独立的 Neon 审查。

Gemini 在专用 runner 上使用两个 Docker 卷，按目标仓库 ID 和 PR 编号保存对话和检查点。
它通过 `agy --conversation` 恢复保存的 `conversation_id`。受信任的宿主机在更新检查点前
校验实际返回的 ID，并一起记录已覆盖的 head 和 PR merge base。只有该 head 仍是当前 head 的祖先、
且 merge base 相同时，驱动才提供增量 diff。历史被改写、检查点缺失或属于旧模型、上一轮审查不完整时，
都会重新审查整个 PR。每轮均可读取完整 Git 历史和当前讨论。

关闭 PR 时，`Neon Review Cleanup` 删除 `pypto-gemini-sessions-<repository-id>-<pr-number>`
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

合并切换前先配置 Neon 审查和自动批准变量。新工作流进入 `main` 后，新的 PR 事件和 `/ai-review`
都由 Neon 处理。如果历史运行仍可手动重跑，切换时应关闭旧工作流的启用和批准变量。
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

`Neon Review Auth Maintenance` 每周运行，也可通过 **Run workflow** 手动触发。
Gemini 的 `auth-maintenance` 在无 PR 挂载的可信环境中执行固定提示词，需要刷新时在 OAuth 锁下
保存 Google 凭据。常规审查容器只接收临时凭据副本。

### 自动批准

在仓库 Actions 变量中设置 `NEON_REVIEW_AUTO_APPROVE=true`，并允许 GitHub Actions 创建和批准 PR。
将该变量设为 `false` 可只发布反馈。仓库的必需 CI 检查仍然生效。
由 `github-actions[bot]` 创建的 PR 只接收评论而不批准，因为 GitHub 不允许作者
批准自己的 PR。

可信 Gemini 驱动审查已授权快照对应的 head，通过 `agy --json-schema` 请求结构化 JSON。
提示词、Schema 和发布脚本取自工作流提交（`github.workflow_sha`）。自动批准要求当前运行的本次尝试中
Neon 已完成审查、结果符合 Schema、按策略过滤后没有可报告的问题，且 head SHA、base 分支名和审查时的 merge base 均未改变。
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

`Neon Review Retarget` 处理 PR 编辑事件。更换目标分支时，其 GitHub 托管任务只运行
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
