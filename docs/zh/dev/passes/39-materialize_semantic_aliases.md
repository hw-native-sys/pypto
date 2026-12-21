# MaterializeSemanticAliases Pass

将**语义要求**必须是同一块分配的 buffer 归一到同一个 MemRef —— 通过把每个循环
carried 的 `iter_arg`/`initValue` MemRef 沿 yield/producer 链向下传播来实现。

## 概述

内存规划区分两种 buffer 共享：

- **强制别名（语义要求）：** 循环累加器、或原地算子的结果**必须**落在同一块
  buffer——写"下一个"值必须更新 carried buffer，否则循环无法累加。这是正确性,
  不是优化。
- **机会别名（可选）：** 生命周期不冲突的两块独立 buffer *可以*共享存储以省内存,
  属于优化。

本 pass 只处理**强制别名**。它从 [`MemoryReuse`](40-memory_reuse.md) 中拆出
（原来是那个 pass 的 "Step 0"），以便机会性的生命周期复用可以被独立跳过：

- `MemoryPlanner.DSA_RP` 保留独立分配身份，交给进程内 DSA-RP 求解器放置。
- `MemoryPlanner.PTOAS` 把生命周期复用和地址分配交给 ptoas。

**使用时机**：在 [`InitMemRef`](38-init_memref.md)（创建 MemRef）之后、所选内存
规划器之前运行。它总是运行。`PYPTO` 随后运行
[`MemoryReuse`](40-memory_reuse.md)；`DSA_RP` 在
[`AllocateMemoryAddr`](41-allocate_memory_addr.md) 中消费这些分配身份。

## 逻辑 Tile 选择

在 Tile 路径中，If 选择的两个兼容、由编译器拥有的值可以使用同一 allocation 的不同 slot。
两支 yield 与返回值都传递标量 slot 索引，再用 `tile.create` 重建描述符，不复制数据；
即使同空间 TMOV 在硬件上合法，也不因选择而插入它。若槽位在运行时确定，If 汇合点的屏障
保证异步生产者完成后再使用所选视图。当前处理 Vec/Mat/Acc 的完整隐式描述符。
显式分配、借用、写回、循环涉及的存储及 Buffer IR 保持原有路径。
所有 planner 均复用既有 multi-buffer 表达。
编译器创建的池保留完整分配容量与各 slot 身份，并以整个 allocation 为单位参与生命周期复用。

### 条件重置存储

当 Vec 选择仅有一个 Tile 结果和两个兼容 producer，较早的 producer 支配 If，
另一个 producer 在其中一个分支内执行时，可以共享单个槽位。必须证明在覆盖 producer
执行时及之后，所有可达路径都不会观察旧数据。例如：

```python
current = pl.tile.load(pool, [0, 0], [64, 256], target_memory=pl.Mem.Vec)
if flag != 0:
    reset = pl.tile.full([64, 256], dtype=pl.FP32, value=0.0)
    selected = reset
else:
    selected = current
saved = pl.tile.store(selected, [0, 0], out)
```

这里 `current`、`reset` 和 `selected` 共享一个 65536 字节窗口。若另有一个独立存活的
65536 字节 Tile，总容量由 196608 降为 131072 字节。两支均 yield 槽位零，重建的描述符
使用常量偏移、`slot_count=1`，且不带 `slot_index`。本 pass 不会在重置前插入屏障。

在 Ascend 950（A5）上使用自动 `EVENT` 同步时，只有能证明 If 返回的所有 Tile
共享同一个静态 UB 窗口，本 pass 才会省略汇合点的 `system.bar_all`。
此时 PTOAS（`--enable-insert-sync`）可确保写回（MTE3）等待实际执行路径上的加载
（MTE2）或重置（V）完成。显式同步（包括手动 Buffer-ID 操作）和 `BUFID` 模式
均保留汇合点屏障。内核退出时的同步保持不变。

普通 SSA 重命名上的读取仍算作对旧值的观察，即使重命名在 If 之后创建。读取选择结果
则观察当前执行路径选中的值。同分支尾部或 If 之后独立读取 `current` 都会阻止合并。
循环涉及的存储、同一分量内多个 Tile 选择结果、视图、固定/借用存储和流水线成员关系
保持现有处理。算子 no-alias、写入工作区（written workspace）和目标 hazard 仍是硬约束。
证明失败时保持原有选择降级。缓存逻辑来源并复用双遍历顺序的读取索引，使新增分析保持
O(N log N)。

## API

| C++ | Python | 级别 |
| --- | ------ | ---- |
| `pass::MaterializeSemanticAliases()` | `passes.materialize_semantic_aliases()` | 函数级 |

```python
from pypto.pypto_core import passes

program = passes.materialize_semantic_aliases()(program)
```

## 算法

`InitMemRef` 已经让循环 carried 的 `iter_arg` 和 `return_var` 与 `initValue`
（累加器 buffer）共享同一 MemRef，但 yield 值的*生产者* —— 例如计算 `acc_next`
的 `tile.add` —— 仍被分配了自己的新 MemRef。本 pass 补上这个缺口：

1. **自顶向下重定向**（`TopDownRetargeter`）：对每个 `ForStmt`，取每个 `iter_arg`
   的规范 MemRef 作为目标，推送到 yield 值及其 producer 链上（跟随原地
   `output-reuses-input` 算子与 view 输入）。`IfStmt` 的返回值被推送到两个分支的
   yield，然后应用收集到的类型改写。遍历会进入 `WhileStmt` 的循环体，因此外层
   标量 while 不会使嵌套 For carry 绕过既有的重定向及活跃性检查。改变 producer 的
   目标之前，还会检查通过外层循环可重复的目标物理窗口独立读取，包括内层 For 的
   词法生命周期之外的读取。若循环体通过原始 initializer 句柄读取旧值，同一个 For
   自身的回边也必须保护该读取；通过随迭代推进的 carry 读取时，则由其 header 定义
   排除自身回边。仅把 initializer 绑定为 carry 不算独立的数据观测。
   对于实际被读取的 For/While carry，在绑定 header 记录 initializer 的数据读取，
   并通过工作队列沿嵌套 carry 绑定传播这些入口观测，保护间隔循环中的中间逻辑版本。
   循环体读取仍保留 carry 当前的定义：自身回边推进该值，并非重读原始 seed。
   header 读取不属于自身循环的重复读取，但外层循环仍会保护重复初始化所需的值。
   这也保证经过元数据 view yield 的 accumulator phi 仍能安全合并。
   消费可能零次迭代的 For/While 结果时，即使循环体不读取 carry，也会在入口观测
   initializer。常量 For 边界若证明至少执行一次，则排除零次迭代观测；未知边界
   保守处理。结果观测沿同一工作队列传播，也覆盖结果用作其他被读取 carry 的
   initializer 的情况。裸 SSA 赋值、零拷贝 view 的源和仅 yield 变量均属于转发绑定，
   不是数据读取。别名和物理窗口的重复读取索引、Buffer IR 循环输入隔离共同使用
   已激活的数据观测，普通访问
   索引仍保留全部转发使用。只有别名、分支/循环结果或后续迭代实际消费该值时，
   工作队列才激活相应源的观测。常量 For 边界若证明零次迭代，则禁用循环体结果边；
   若证明至多一次迭代，则禁用回边。已知零次 For 或条件恒假的 While，其循环体的
   普通数据观测也被排除。至多一次的 For 不建立重复读取区间，但外层可重复循环
   仍会保护其真实读取。注册为仅写的参数不观测旧数据，读取、读写、计算参数及
   引用属性的观测仍保留。未知边界及条件保守处理。因此，非空循环
   转发且被消费的结果仍受保护，而未使用的 Acc carry 不会错误阻止重定向，进而
   要求不受支持的 Acc-to-Acc 复制。对于已知零次循环，或循环体仅将所有 carry
   原样 yield 的循环，或仅 yield initializer 及其不可变完整窗口别名的循环，Buffer IR
   也不创建私有循环输入存储，因为这些绑定不会覆盖输入数据。不可变别名根在已有
   定义遍历中缓存；可变输出和局部窗口不构成数据身份关系。
   零次循环体规范化仅用于 Tile carry 边界；仅包含 Tensor/DistributedTensor 的循环
   保留描述符写回和循环体结构，由 tensor 边界规范化负责处理。
   Legacy Vec carry 也复用隔离分析来保护循环中重复读取的原始 seed：在入口复制到
   私有存储，让 carry 更新时保留原 seed。输入参数、循环后读取和重叠输入的策略
   仍专用于 Buffer IR；不支持复制的存储空间保留重定向保护和已有显式复制报错。
2. **规范化 peeled accumulator phi**：按后序访问嵌套 `IfStmt`，同时识别直接的
   in-place accumulator producer，以及由分支外 accumulator seed 驱动的分支内
   loop。当且仅当一个分支是 accumulator continuation 时，把另一个分支的局部
   seed、phi result、alias 和嵌套 loop carry 重定向到 reused input 的规范 `Acc`
   allocation。accumulator loop 和 sibling seed 都必须位于各自分支内，而且 target
   在 seed 分支剩余部分必须已 dead。无论 continuation 是直接的
   `tile.matmul_acc` 还是分支内 loop，它复用的 input 及所有 bare/metadata alias 在
   `if` 之后都不能存在绕过 phi 的独立读取；否则在 continuation 不执行的 sibling
   路径上，重定向后的 producer 会覆盖仍可观察的值。后序遍历也会进入 `WhileStmt`
   的循环体。For/While 的 carry 参数及结果与 initializer 属于同一别名族，避免通过
   carry 名称漏掉对 initializer 的独立读取。即使读取位于 `if` 之前，只要外层循环
   能在分支之后再次执行该读取，也会阻止合并。重复读取索引只考虑在读取句柄定义之后
   才进入的循环，因此每轮在循环体内重新生成的累加器仍可安全合并。别名和循环区间
   索引均预先建立，分析复杂度保持 O(N log N)。
3. **规范化语义 identity chain**（`NormalizeIdentityCopyBuffersMutator`）：让 bare SSA
   alias 跟随 source，让注册了 `output_reuses_input` 的结果跟随指定的写回输入，
   让注册的首输入 buffer 别名操作跟随当前的第一个输入。目标是在重定向后统一维护
   所有必需的别名关系，而不是孤立修正某个 producer。单次前向遍历会把每个修正后的
   结果替换到下游使用中，因此写回结果后接 `transpose_view`、`reshape` 或 `slice`
   时，整条链始终使用正确的存储，无需不动点迭代。这样可在任何 memory planner
   观察 lifetime 或 PTOAS 发射 tile handle 之前消除 lowering 引入的类型漂移。

这些规则覆盖带 MemRef 的 shaped result，包括 tile 和 tensor 写回。裸 SSA 重命名
直接跟随 source 的完整类型，不复制数据；调用结果重定型保留结果的 shape、dtype、
view/distribution 元数据。显式 `output_reuses_input` 契约优先于首输入继承。
首输入 buffer 别名判定要求同时满足 `OutputMemoryInheritsInput()` 和
`IsInplaceSafe()`；只继承 memory space 并不意味着共享 buffer。
写回结果继承当前写回输入的完整 MemRef
窗口。首输入别名保留结果的窗口大小，使用当前输入的 allocation、字节偏移，加上
由操作计算的 view 相对偏移构造窗口；相对偏移只应用一次，同时继承输入的流水线
slot 身份；tile 结果还会跟随输入的 memory space。从操作重新计算相对偏移，
而不是在陈旧的绝对偏移上累加，使归一化保持幂等，并能处理同一 allocation 内部
的窗口变化与跨 allocation 变化。Buffer 别名是一种存储契约：`tile.assemble`
虽然会写数据，结果也必须跟随第一个输入。真正搬运数据、不能原地执行的
`tile.transpose` 和独立的 `tile.extract` 结果保持自己的存储。

在 legacy Tile 和 Buffer IR 两种模式下，`TensorType`/`DistributedTensorType`
的 For/While 参数和返回值都是当前 initializer 的可变 view。归一化会对齐它们的
存储，同时保留各边界结果的 shape、view 元数据和分布式窗口身份，也涵盖零次
迭代路径。独立产生的 yield tensor 保留自己的存储。Tile carry 仍使用单独的
规范缓冲区及 yield 修复规则；yield tile 需要写入 carry 缓冲区时会插入显式传输。

yield 修复前使用的归一化形式会把未决 `IfStmt` 结果加入初始集合，并沿裸别名、
写回结果和首输入别名传播未决状态，也会经过 tensor 循环参数和返回值继续传播。
所有依赖它的调用都不会被锚定到临时窗口。
控制流边界确定后，后续归一化遍历再修复整条链。Buffer IR 在索引旧值观测之前，
以及隔离循环入口之后，也使用这一延迟形式，因为分支存储尚未确定；边界确定后的
归一化无需延迟处理集合。yield 修复前后的归一化遍历见
[MemoryReuse 算法步骤 6](40-memory_reuse.md#算法)。

本 pass 跳过 orchestration 类函数，包括 graph body。其他函数即使 `Compute`
没有返回重定向改写，仍会执行别名归一化，独立修复已有的类型漂移。

## 与 codegen 的关系

### 分阶段启用的 Buffer IR 流水线

`PassContext(enable_buffer_ir=True)` 启用 Buffer IR 迁移中的存储合法化部分。
该选项默认 true；先由 `SelectBufferIRFunctions` 选择整个 kernel，
仅对选中函数启用 Buffer 特有存储改写。C++ 访问器为 `GetEnableBufferIR()`，Python 访问器为
`get_enable_buffer_ir()`。编译、IR dump 和 profiling 保留当前选项，所有内存
规划器的 JIT 缓存键都会区分该选项的值。

启用后，`MaterializeSemanticAliases` 会在 `PYPTO`、`DSA_RP` 或 `PTOAS`
规划内存之前建立显式分支目标：

1. 如果两个分支已经 yield 同一物理窗口，则保留该窗口。
2. 否则，为结果分配独立的规范目标（canonical destination）。从分支外传入并
   yield 的输入保持原存储，因此 `IfStmt` 之后仍存活的输入不会被分支写回覆盖。
3. 如果分支内的直接 producer 输出存储没有别名、没有固定分配，且注册的算子
   契约允许，则将 producer 重定向到新目标。View 和必须与输入共享存储的算子
   保留原来的存储关系。
4. 在其余分支的 yield 前插入显式 `tile.move`，并移除 producer 重定向后不再
   使用的分配。分支复制和已有的 For carry 修复会在三种规划器之前执行；
   `PYPTO` 在复用后修复新增的不一致，同时保留已声明的 phi 目标。

分支规划会在同一次前向遍历中，在相邻 phi 的存储选择之间传播必需别名，使后续
phi 看到当前窗口，而不是已废弃的窗口。For/While carry 在访问循环体之前跟随
当前 initializer，循环结果在访问之后跟随这些规范 carry，涵盖零次迭代路径。
存储句柄计数随计划中的分配变化及回滚同步更新，使可选的 producer 重定向保持保守。

如果源值定义在末尾的 `SplitAivScopeStmt` 或 `RuntimeScopeStmt` 内，传输就在该作用域结束前执行，
此时源值仍然可用。外层的 `ControlFlowBody::yield_values_` 引用传输后的值。

例如，`if flag: yield a; else: yield b` 的 `a` 和 `b` 在分支后仍然存活时，
会新增一个结果分配，并在两个分支各复制一次。两个独立的分支内逐元素 producer
则可以直接写入同一个结果分配，无需复制。PTOAS 因此收到显式分支传输，不需要
由 codegen 再选择目标或补充复制。

新增的分支分析采用固定次数的 IR 遍历和索引查找，时间复杂度为 O(N log N)，
空间复杂度为 O(N)，不在 IR 上附加持久化别名表。累加器分支仍使用已有的受保护
合并逻辑；剩余分歧 `Acc` 分支会报错，因为不支持 Acc 到 Acc 的复制。
下文介绍循环输入隔离、并行传输、While carry 及复用后的存储验证。这些步骤
建立规范的存储边界；完整的初始化验证和异步生命周期验证仍由独立工作完成。

### 默认流水线

PTO codegen 把解析到*同一*物理 MemRef window（`base` + `byte_offset` + `size` +
pipeline-slot 元数据）的变量渲染成同一个 `tile_buf` handle，因此本 pass 之后,
循环累加器会发出原地的
`pto.tadd ins(%acc, %t) outs(%acc)`，而不是写到独立的 `%acc_next`。
`memory_planner=DSA_RP` 会把每个所得分配身份变成一个 DSA buffer；
`memory_planner=PTOAS` 则让 codegen 不带物理地址发射该身份，交给 ptoas
`PlanMemory`。
参见 [PTO 代码生成 — 由谁规划内存](../codegen/00-pto_codegen.md)。

## 说明

- view / 部分 view 保留各自的 `byte_offset`/`size` 元数据。在 `DSA_RP` 下，共享
  同一 `base` 的所有成员属于同一个物理分配；规划器整体移动该分配，并在回写时保留
  每个成员的相对偏移。仅共享 `base` 不足以建立 must-alias 关系：互不相交的 byte
  window 和不同 pipeline slot 会保持独立，直到 producer 被安全地重定向到精确的
  canonical window。
- 在默认（`PYPTO`）流水线里,本 pass 加上 `MemoryReuse` 组合起来等于原来单个
  `MemoryReuse` pass 的行为。
- `DSA_RP` 与 `PTOAS` 都跳过这里的机会性 MemRef 合并；二者都不能撤销本 pass
  建立的强制别名关系。
- 在 functional `DSA_RP` 路径中，若单结果 else 分支在 yield 前直接执行
  Vec `tile.mgather`，gather 可以直接写入分支结果，从而省去为生成的
  `tile.move` 同时保留第二个完整 tile。gather 的新输出不得有其他使用或别名，
  两个分支和合并结果必须具有相同的完整静态 tile 描述。目标必须与 gather 输入
  不重叠，其他目标句柄须在 then 分支内定义。显式存储绑定和手动流水线同步会保留复制。
- 在 functional Tile 路径中，`PYPTO` 和 `DSA_RP` 最初都让编译器管理的每个 Vec 结果
  继承 then 分支对应位置 yield 的窗口。该 pass 修复内层条件分支后再检查最终窗口。
  如果程序在合并后仍会读取原始 tile，合并结果需使用独立存储。原始 tile 保留其原有绑定，
  包括显式声明的分配。若输入占用显式声明的槽位，pass 会为受保护的结果单独分配
  单槽存储。分支内创建的输入视图仍指向原始 tile。若分支内的生产者绑定到指定槽位，
  则目标位置固定，相互冲突的兄弟切片仍不合法。检查也涵盖通过循环透传的值。
- 同一条件语句的多个结果只有在重叠区间对应相同源字节时才能共享重叠窗口。例如，
  如果两个分支分别 yield `(a, a)` 和 `(a, b)`，则第一个结果保留 `a`，第二个结果使用独立存储。
  即使程序在合并后不再直接读取 `a`，该规则也成立。若多个结果的描述符相同，且它们在
  两个分支中各自选择相同的值，则可以共享一个目标，每个分支只传输一次。该 pass 优先
  保留原位透传的值，再优先保留结果数最多的等价组。仅地址相同不能证明值相同。
- 该 pass 在其他结果的传输可能覆盖源数据之前先复制受保护的结果。每次读取都会延长
  共享目标的生命周期。在循环独立更新窗口重叠的结果之前，该 pass 隔离相关循环变量。
  若空循环的每个位置都返回对应的循环变量、初始值或覆盖初始值完整窗口的不可变别名，
  则可保留共享存储。若循环变量有更新且循环结束后仍需读取其初始值，
  该 pass 会隔离对应的循环变量。在检查后续读取之前，循环内继承了该变量存储的条件分支结果
  也会随之更新。自动同步时，若 gather 拥有兼容的私有分配
  且只被 yield 一次，则可将其用于合并结果，并在 then 分支执行复制。手动同步时，
  两个分支都将值复制到新分配的存储中。
- 在 legacy `PTOAS` 路径中，若两个分支 yield 同一 tile 字节窗口（allocation、
  offset、size、slot 数量及索引相同），且两个 yield 与合并结果具有相同且已确定的
  存储空间（MemorySpace），合并结果保留该窗口，无需复制。语义别名会跟随修正后的
  结果，同时保留各自的类型及视图元数据。已注册的视图把相对字节偏移重新关联到
  修正后的输入，保留自身窗口大小并继承输入的流水线 slot 身份；后续完整窗口写回
  结果继续跟随该视图。复用具有多种类型别名的 codegen 句柄时，还必须满足实际声明的 SSA 类型
  匹配、两个 yield 的窗口及当前绑定一致，以及句柄定义支配（dominance）当前 if。
  若先前的合并选择了新的支配句柄，后续合并使用两个 yield 当前共同绑定的句柄，
  即使身份映射仍指向此前被拒绝的兄弟分支句柄。
  不同分支窗口沿用原有处理。
- accumulator-phi 规范化会在 lifetime planning 之前对所有 memory planner 运行。
  legacy `PYPTO` 路径在机会性 reuse 之后会再运行一次，因为 reuse 可能引入新的
  carry/phi mismatch。
- 新的 matmul accumulator 推荐使用单个
  `tile.matmul_acc(..., init_cond=...)`。为兼容已有手写 kernel，peeled
  `matmul`/`matmul_acc` 分支仍受支持，并由本 pass 规范化。

开发阶段的流水线在共享及复用后存储协调完成后、地址分配之前运行 `VerifyTileStorage`。
符号存储一致性及独立的实际地址重叠检查见[存储属性约束](99-verifier.md#tile-存储属性)。

### 显式循环与分支传输

开启 `enable_buffer_ir=True` 时，共享协调首先隔离仍会被独立观察的循环输入。
入口复制、yield 传输和快照生成前均检查目标是否支持对应的移动；
不支持的 Mat、Left、Right、Acc 同空间传输会给出早期诊断。
通过原始输入或元数据别名进行的数据读取可能需要入口复制；复制在 `ForStmt` 或
`WhileStmt` 之前执行，保留零次迭代的语义。初始 carry 窗口重叠时，会创建独立
存储。只建立元数据视图不算数据读取。只有在读取句柄的逻辑定义之后进入的外层循环，才可能跨迭代重复观察同一值。
通过循环区间索引保护此类读取，包括内层循环之前和兄弟分支中的读取。
每次外层迭代重新生成的 seed 不会仅因本次迭代中较早的读取而触发隔离；
直接别名和元数据视图继承 seed 的定义位置。循环区域之外的读取不会在其内部重复。
前向观察仍使用两种分支顺序排除互斥的兄弟分支。分析不逐层遍历祖先，保持 O(N log N)。

在重定向生产者之前，For 和 While 的初始值、iter_arg、结果及结果视图会对齐。
分支和循环 yield 使用同一个并行传输调度器：先保存所有可能与目标重叠的源，
再写入目标。交换、循环依赖、fanout 和源的部分重叠都通过 O(N log N) 的索引
查询处理；scratch 分配在地址规划前就已显式存在。复用后的协调再次使用相同
调度算法，地址分配阶段不能新增 scratch 或传输。

如果所需的同空间复制无法实现，会提前报错。例如，不能通过 Acc 到 Acc 的复制
保留仍然活跃的 Acc 输入。兼容 carry 仍可使用已有的带条件检查的累加器生产者
合并。无法判定的视图地址和同时重叠的目标窗口必须在最终 Buffer lowering 前
解决。未选中 kernel 和显式 Off 模式保持原有 Tile 行为。

默认 Buffer 路径在存储合法化前选择完整支持的 kernel，详见
[整函数选择](59-lower_tile_to_buffer.md#默认整函数选择)。
