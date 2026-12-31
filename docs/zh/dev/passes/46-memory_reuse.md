# MemoryReuse Pass

利用依赖分析识别内存复用机会，并移除冗余的 alloc 操作。

## 概述

该 Pass 通过分析变量生命周期和依赖关系来实现内存共享。在同一内存空间中，生命周期不重叠的变量可以共享内存引用 (MemRef) 对象，从而减少内存占用。

应用 MemRef 共享后，该 Pass 还会**移除冗余的 `tile.alloc` 语句 (Statement)**——即那些不再被任何 TileType 变量引用的 MemRef 对应的 alloc 语句。

**核心要点**：

- 生命周期不重叠的变量可以复用内存
- 只有在同一内存空间中的变量才能共享 MemRef
- 生命周期通过 def-use 分析确定
- 共享完成后，已无引用的 MemRef 及其 alloc 语句会被清理

**使用时机**：这是 `MemoryPlanner.PYPTO` 的机会性复用阶段，在
[`MaterializeSemanticAliases`](45-materialize_semantic_aliases.md) 之后、
[`AllocateMemoryAddr`](47-allocate_memory_addr.md) 之前运行。
`MemoryPlanner.DSA_RP` 会跳过它，以便 DSA-RP 求解器仍能看到独立 buffer；
`MemoryPlanner.PTOAS` 也会跳过它，因为生命周期复用由 ptoas 负责。三种模式中的
循环 carry 与原地强制别名都已由 `MaterializeSemanticAliases` 建立。

前一个 pass 还会确定编译器创建的选择池容量。证明安全的
[条件重置](45-materialize_semantic_aliases.md#条件重置存储)可以使用单个共享静态槽位进入规划。
否则双槽池保留完整容量；整个 allocation 的复用不会丢弃仍然存活的槽位。

## 规划器边界

`MemoryReuse` 在地址分配前先选择共享的 MemRef 身份。`DSA_RP` 则保留这些独立
身份，并在 `AllocateMemoryAddr` 中结合容量与复用惩罚联合选择地址。二者同时运行
会在 DSA-RP 评估之前删除候选方案。生命周期干涉、语义 no-alias 规则与目标
hazard 等正确性事实，在 DSA-RP 问题中仍然是硬约束。

## API

| C++ | Python | 级别 |
| --- | ------ | ---- |
| `pass::MemoryReuse()` | `passes.memory_reuse()` | 函数级 |

**工厂函数**：

```cpp
Pass MemoryReuse();
```

**Python 用法**：

```python
from pypto.pypto_core import passes

reuse_pass = passes.memory_reuse()
program_optimized = reuse_pass(program)
```

## 算法

1. **生命周期分析**：遍历完整 IR 树（包括嵌套控制流），根据变量的定义和使用计算其生命周期。读取循环携带的 tile 或循环结果时，会延长其初始值所用存储的生命周期，初始值是 `if` 结果或另一个循环的结果时也是如此。若 `if` 的两个分支返回不同的 tile，读取该结果会延长分支内部 producer 的生命周期。若两个分支透传同一个 tile，则延长该 tile 的生命周期，不新增分支间存储共享豁免。在循环外定义、在循环内使用的 tile（包括在 `while` 条件中使用）保持存活直到循环结束。
2. **干涉检查**：识别生命周期重叠的变量
3. **MemRef 共享**（全局「最大优先 + first-fit」装箱，`IdentifyReuseOpportunities`）：在每个内存空间内，按 **大小从大到小** 装箱；后续每个区间加入第一个其全部成员都能与之共享的缓冲区（生命周期不重叠 + hazard / no-alias 安全，见 `can_share`）。缓冲区的分配大小由其首个（最大）成员固定，因此之后纳入更小的成员是「免费」的 —— 且 *后定义的较大区间* 现在可以承载 *先定义的较小区间*。（此前的定义序贪心带有单向的大小门槛 `source.size >= target.size`，因此两个生命周期不相交、但较小者先定义的 tile 永远无法合并。）每个成员被重定位到的「代表」是该缓冲区的最大成员；由于 InitMemRef 会把所有 `tile.alloc` 提升到函数体头部，代表的 alloc 支配整个函数，因此代表即使定义在其部分成员之后也是安全的。由于装箱器不再按程序序处理，每个成对门槛（hazard、no-alias）都会在两个方向上检查。

   **容量溢出时的子区间回退（仅 PYPTO）。** 本 pass 先计算上述旧式整块装箱；只要其精确 allocator footprint 不超过 backend 容量，就逐字节保留原布局。只有确认溢出后，才重试把较小 root 放到现有最大成员 arena 的对齐子区间。例如，一块已经失活的 64 KiB root 预留 `[0, 65536)` 后，两个随后且同时存活的 32 KiB root 可以分别占 `[0, 32768)` 与 `[32768, 65536)`。64 KiB root 的生命周期必须与两个小 root 都不重叠；两个小 root 互相干涉，所以它们的字节区间必须分离。重试为候选选择不被「不能与它共享字节」的成员阻塞的最低对齐空洞。arena 永不扩容，所以两个 32 KiB arena 不会拼成新的 64 KiB arena；64 KiB 代表必须原本就存在。若子区间装箱后仍放不下，原有的流水线深度削减与 legacy 回退照常执行。

   子区间复用移动的是完整 root allocation；它不会利用 alias/view 未访问的内部空洞。候选 root 与 arena root 的 allocation offset 因此仍须是静态非负值。只有直接内部 `tile.slice` 才支持动态 offset，因为 PTO 能使用已经重定位的 source tile 与 slice 操作数重建其运行时地址。如果某个 memory space 中存在其他动态 offset 成员，例如动态 slice 之后的 reshape、reinterpret 或 transpose view，则整个 space 都禁用子区间回退，避免压缩无关 root 后把原本的 legacy overflow 变成错误代码。常量成员 offset 继续检查非负且不越过 root；受支持的动态 slice 原样保留相对表达式 `arena_offset + placement + (member_offset - root_offset)`。动态 root offset 仍不具备资格，声明式/pinned allocation 也保持封闭。生命周期干涉、pipeline 分离、目标 hazard 与算子 no-alias 规则仍由 `can_share` 判断；任何规则只要禁止字节重叠，两个 root 地址区间就必须分离。`AllocateMemoryAddr` 使用 arena root 的完整 allocation capacity 计算物理槽大小；所有常量子区间在 placement 阶段已经验证不会越过该容量。纯动态 `tile.slice` 的 MemRef 随后沿用旧行为记录 bare-base 地址，实际窗口由 PTO 使用 source tile 和 slice 操作数生成 `pto.subview`。后续 reshape fold 比较 base、offset 与 tile signature，PTO DPS alias 还会比较 extent。因此不会只因 base pointer 相同就把同一 arena 的兄弟 root 子区间误认为同一个 tile。
4. **复用后重新对齐控制流的 MemRef。** 步骤 3 更新由 `AssignStmt` 定义的生产者和初始值。在传统 Tile 路径中，`AlignLoopCarriesToInitMutator` 在进入循环体之前，将每个循环的 `iter_arg` 和 `return_var` 对齐到其 `initValue` 的 MemRef。这样内层循环就能使用更新后的外层累加器，避免步骤 7 插入非法的 Acc 到 Acc 的 `tile.move`（[#1352](https://github.com/hw-native-sys/pypto/issues/1352)）。

   传统 Tile 和 Buffer IR 两条路径都会在遍历完 `if` 的两个分支后检查 Acc 结果。若两侧产出的值具有相同的内存分配、字节偏移、大小和流水线槽位，结果就继承该 MemRef。即使循环展开后出现连续的条件语句，后续的 `matmul_acc` 或循环初始值也能使用复用后的缓冲区（[#3877](https://github.com/hw-native-sys/pypto/issues/3877)）。两个分支的存储位置不一致时，仍交由步骤 5 处理。
5. **累加器 if-phi 合并**（`TopDownRetargeter::CoalesceAccumulatorIfPhis`）：`LowerPipelineLoops` 会把 stage-2 的 K 循环剥离成 `if`-phi，其活跃分支是就地累加的 `matmul_acc`（位于累加器缓冲区），而失效的 `if k==0` 分支是位于*不同* Acc 缓冲区上的全新 `matmul` seed。若不处理，步骤 7 会尝试用 `acc→acc tile.move` 协调二者 —— 产生第二个同时存活的 L0C 缓冲区（溢出），且 ptoas 也会拒绝（不存在合法的 Acc→Acc `tmov`）。本步骤通过 `reuses_input` 的 producer 识别就地累加分支，并把*另一*分支的 seed 重定向到累加器缓冲区，使两个分支共享同一缓冲区、不再产生 move（符合 `mad_acc` 共享 `%dst` 的语义）。仅作用于 `Acc`；重定向是**强制的**（被拒绝的重定向会触发 `INTERNAL_CHECK`，绝不退化为 move —— 因为不存在合法的 Acc→Acc move）。它会跳过*全局* dead-at-assign 活跃性检查（否则会因 if 之后合法的 phi 消费者而误判拒绝），但仅在验证分支互斥真正所需的两个前提之后：(a) seed 的 producer 是词法上位于该分支**内部**的 `Call`（经由分支透传的 if 前值会无条件执行，从而破坏 sibling 就地分支所读取的累加器），以及 (b) **限定分支范围** 的 `IsTargetDeadAtAssign`（在所属 `if` 处停止）确认分支内 seed 之后没有对累加器缓冲区的尾部读取。任一前提不满足时，该 phi 保持未合并，步骤 7 会明确失败，而不会生成不受支持的 Acc→Acc IR

   **长期演进方向。** 本步骤修复的是*手写剥离*式 split-K 写法。`tile.matmul_acc(acc, lhs, rhs, init_cond=(k == 0))` 用同一块 buffer 表达同一个归约，无需任何修复；[`AutoTileMatmulL0`](20-auto_tile_matmul_l0.md) 现在直接生成该形式（对没有 `init_cond` 操作数的 bias K-loop 则采用 head-peel），因此已不再有编译器生成的 IR 走到本步骤。保留它是为了作者源码中的剥离写法 —— 仅 pypto-lib 就有 95 处 —— 要移除它必须先完成这些源码的迁移。新代码请优先使用 `init_cond`；但不要期待本步骤会在近期消失
6. **语义别名缓冲区归一化**（`NormalizeIdentityCopyBuffersMutator`，在步骤 7
   **前后各运行一次**）：重定向后，即使操作数引用已经替换，结果声明中的 MemRef
   仍可能陈旧。单次前向遍历统一维护所有必需的别名关系，并把修正后的结果替换到
   下游使用中：

   | 别名类别 | 结果必须使用的存储 |
   | -------- | ------------------ |
   | 裸 SSA 别名 `x = y` | 当前 source 的完整 MemRef 窗口 |
   | 注册了 `output_reuses_input` 的结果 | 注册的写回输入的完整窗口 |
   | 注册的首输入 buffer 别名操作 | 当前第一个输入的 allocation、偏移、slot 身份，加上操作的相对偏移；保留结果窗口大小 |
   | Tensor/DistributedTensor 的 For/While 参数和返回值 | 当前 initializer 的完整窗口，也涵盖零次迭代路径 |

   这些规则适用于带 MemRef 的 shaped result，包括 tile 和 tensor 写回。裸 SSA
   重命名直接跟随 source 的完整类型，不复制数据。调用结果重定型保留结果的
   shape、dtype、view/distribution 元数据；tile 结果的 memory space 跟随当前
   输入。显式写回契约优先于首输入继承。首输入 buffer 别名判定要求同时满足
   `OutputMemoryInheritsInput()` 和 `IsInplaceSafe()`；只继承 memory space
   并不意味着共享 buffer。`ReanchorAliasingOutput` 根据注册契约处理两类调用，
   也包括 `assemble` 这类写数据的操作，不会把所有 buffer 别名都当作纯元数据 view。
   真正搬运数据、不能原地执行的 `tile.transpose` 和独立的 `tile.extract` 结果
   不属于修复对象。

   Tensor 循环边界修复在 legacy Tile 和 Buffer IR 两种模式下都运行，保留边界的
   shape、view 元数据和分布式窗口身份，不重定向独立产生的 yield tensor。
   Tile carry 仍使用单独的规范缓冲区对齐和步骤 7 中的 yield 传输。

   View 相对偏移从操作重新计算，并且只加到当前输入偏移上一次。比较完整物理窗口，
   包括窗口大小和流水线 slot 元数据：base 不变时窗口或 slot 也可能改变。
   `RetypeApplier` 跟随计划中的输入重写时也采用相同的窗口规则。前向替换可以修复
   任意长的别名链，无需不动点迭代，并保持归一化幂等。

   **之前**那次遍历让 `lag2 = lag1` 这类 carry 别名对步骤 7 的并行写回排序可见。
   这一 yield 修复前使用的形式会把未决 `IfStmt` 结果加入初始集合，并沿裸别名及
   两类调用和 tensor 循环边界传播未决状态，即使中间结果的 MemRef
   已经相同也要继续传递。依赖未决 phi 的调用不会被锚定到其临时窗口。否则，后续
   phi 可能把 producer 的临时缓冲区选作规范目标，而修复后 producer 重新锚定会使
   该缓冲区在所选路径上未被写入。**之后**那次遍历在步骤 7 选定 phi 的规范存储后
   修复所有别名。任一次遍历没有发现不一致时都为空操作。
7. **Yield 修复**：修复控制流返回变量的 MemRef 不一致。Acc→Acc 拷贝不合法，因此残留的不匹配 Acc 循环携带值会触发内部错误，而不是生成 `tile.move`：
   - **ForStmt**：确保 4 个循环携带变量（initValue、iter_arg、yield value、return_var）共享同一个 MemRef。若 MemRef 不同则在 yield 前插入 `tile.move`。`pl.yield_` 是**同时**重新绑定所有携带值，但实现它的拷贝是顺序执行的，因此这些拷贝之间要互相排序，而不是按 iter_arg 顺序发射：读取了另一条拷贝所写字节范围的拷贝先执行。缺少这一排序会让移位寄存器塌缩——对 `lag2 = lag1; lag1 = v`，先写 lag1 的缓冲区会让 lag2 读到*新的* lag1，循环携带的变成 `lag2 == lag1`（[#2481](https://github.com/hw-native-sys/pypto/issues/2481)）。交换（`cur, prev = prev, cur`）则不存在任何合法顺序，因此把其中一方先拷进一块新的暂存缓冲区、其回写再从暂存区读取；该分配像其他分配一样被提升到函数体首部。若两个携带值的缓冲区**重叠**——最常见的是两个携带值由同一个 tile 初始化，从而变成同一块缓冲区——任何顺序都无法挽救，在这里用 `CHECK` 直接报错，此时携带值还带着名字
   - **IfStmt**：把 return_vars 修补到规范缓冲区（then 分支），并为 yield 值位于其他缓冲区的分支插入一条写入该缓冲区的 `tile.move`，使经过该 `if` 的每条路径都写入 phi。分支的 yield 值可能是外层循环的 `IterArg`——`if cond: acc = f(acc)` 会让另一分支只剩裸的 `yield acc_iter`——因此分支用 `AsVarLike` 而非 `As<Var>` 匹配：`IterArg` 有自己的 `ObjectKind`，漏掉它会让该路径上的 phi 缓冲区从未被写入，而 return_var 仍被修补到兄弟分支的缓冲区上，于是循环携带值被喂入陈旧数据（[#2481](https://github.com/hw-native-sys/pypto/issues/2481)）
8. **移除冗余 alloc**：收集仍被 TileType 变量引用的所有 MemRef，然后移除不再使用的 `tile.alloc` 语句

**复用条件**：

- 生命周期不重叠（无干涉）。当 `prev.last_use <= curr.def` 时，两个变量不重叠（即源的最后使用可以和目标的定义在同一语句，因为在同一语句内输入先于输出被消费）
- 相同内存空间
- 缓冲区大小取其**最大**成员；由于按最大优先装箱，后纳入的成员都不大于代表，故无需显式字节大小检查（复用方向也不再被限制为「先定义且更大」）
- 子区间放置只在已知容量的精确 footprint 确认溢出后尝试。候选必须按 backend 对齐策略完整落在已有代表的容量内；每个同时存活或因其它原因不可共享的成员都会阻塞其完整字节范围。
- **No-alias 守护**（算子语义）：定义复用变量的算子可以禁止其输出与某些输入操作数共享缓冲区——因为硬件在**写输出的同时读取**这些输入,原地写会中途破坏该算子。三个来源汇入同一个"每个输出禁止 alias 的输入集合"（`ForbidAliasCollector`）：
  - `not_inplace_safe()` —— 该算子无法以 `src == dst` 运行，因此其输出不得 alias **任何**输入操作数。
  - `forbid_output_alias(i)` —— 该算子对其值操作数 in-place-safe，但在写输出时读取**某个特定**操作数，因此输出不得 alias 该操作数的缓冲区。
  - **改变位宽的 `tile.cast`** —— 所有目标上的升精度转换都要求源、目标缓冲区不重叠。A2/A3 降精度转换也要求不重叠。TCVT 先处理所有行的完整 repeat，再处理各行尾部，后续行的输出可能覆盖尚未读取的源尾部（[#2973](https://github.com/hw-native-sys/pypto/issues/2973)）。该规则不依赖 shape 或动态 valid shape。在 A5 上，BF16 转为打包 FP4 时，TCVT 会先清零目标缓冲区再读取源数据，因此两者不得重叠（[#3987](https://github.com/hw-native-sys/pypto/issues/3987)）。A5 上其他降精度转换及同宽转换仍允许复用。同一判定同时用于 PyPTO 与 DSA_RP 内存规划器、控制流目标重定向以及 PTO codegen 对显式物理地址的校验。由 PTOAS 分配内存时尚未确定物理地址，因此跳过该地址校验。TPOP 源及其视图使用不带 MemRef 的预留管道存储。codegen 仅校验显式源地址，转换结果仍分配在通用内存池中。

  MemoryReuse 拒绝将输出放到任一禁止操作数的**物理缓冲区**上,并通过 reuse-map 合并**与** VIEW 继承（`reshape`/`slice` 共享其源的 MemRef base）解析每个操作数——因此间接到达的禁止操作数（其 owner tile 被复用到别的缓冲区,或经 view 占用）也能被捕获。对于返回 tuple 的算子，约束会从 tuple 临时变量传播到每个 tile 类型的 `TupleGetItem` 结果。

  当前声明 no-alias 约束的算子：

  | 算子 | 约束 | 为何输出不能 alias 输入 |
  | ---- | ---- | ----------------------- |
  | `tile.recip`、`tile.rsqrt` | `not_inplace_safe` | 高精度路径在写输出时读取输入**和** tmp scratch |
  | `tile.row_sum` / `row_max` / `row_min` | `not_inplace_safe` | `TROW*` 在写规约输出 `[M, 1]` 时读取整行输入 + tmp scratch |
  | `tile.col_sum`（A5，二叉树规约） | 输出与 `tmp`（操作数 1）的字节范围必须分离 | `TCOLSUM` 分组处理各列，每组复用临时缓冲区中的相同行。如果 `dst` 与 `tmp` 重叠，后续分组会覆盖先前写好的列和。 |
  | `tile.mrgsort_format1` | `not_inplace_safe` | 归并排序 intrinsic 要求 `src != dst` |
  | `tile.move` | `not_inplace_safe` | `TMOV` 要求源和目标地址不同；baked-address PTO codegen 会拒绝残留的同地址 move，而不是静默把它当成 no-op |
  | `tile.rem`、`tile.rems`、`tile.fmod`、`tile.fmods` | `not_inplace_safe` | remainder 内核在仍需读取原始被除数时，会先向 `dst` 写入中间商或余数；若 `dst` 与该输入复用，最终符号修正或减法会读取已被覆盖的数据。此外，A2/A3 的 `tile.rem` / `tile.rems` codegen 会拒绝 scratch `tmp` MemRef 与任一仍存活的 tile source（被除数，以及 `tile.rem` 的除数）重叠，包括重叠 subview；A5 不消费该 scratch 操作数 |
  | `tile.transpose` | `not_inplace_safe` | `pto.ttrans` 非 in-place 安全：a2a3 非对齐标量路径直接从 `src` 写 `dst`（不经 tmp 暂存），`dst == src` 会边写边读损坏数据。输出始终分配新 buffer（InitMemRef 也不会为其继承输入的 buffer）。 |
  | `tile.sel` | `forbid_output_alias(0)`（mask）、`(3)`（tmp） | `TSEL` 在写 `dst` 时读取 mask + tmp scratch |
  | `tile.sels` | 感知 target | `TSELS` 始终要求 `dst` 与 predicate mask 分离，并允许复用 `src` 或 `tmp`；A2/A3 会先将 scalar 写入 `tmp`，再通过 `set_cmpmask` 读取它，之后才写 `dst`，因此 `tmp` 可以 alias `dst`，但不得与 mask/src 重叠；A5 保留但不读取 ABI 中的 `tmp`，允许其 alias 任一操作数 |
  | `tile.prelu` | 感知 target | A2/A3 的 `TPRELU` 在写 `dst` 时读取 `src`、`slope` 与 `tmp`，因此是 `not_inplace_safe`；A5 保留 ABI 要求的 `tmp` 操作数但不读取它，所以 `dst` 可复用 `tmp`，但不可复用仍参与运算的 `src`/`slope` |
  | `tile.{row,col}_expand{,_mul,_add,_sub,_div}` | `forbid_output_alias(1)`（广播向量） | 行/列向量（arg 1）会被**每个**输出行/列重读,输出若 alias 它则在第一行/列后被覆盖 |
  | `tile.cast`（所有目标的升精度、A2/A3 的降精度、A5 的 BF16 转打包 FP4） | 输出和输入字节范围不得重叠 | 写入可能覆盖尚未读取的源元素（见上） |

- **流水线 stage 守卫**（容量门控，仅针对复制路径）：`pl.pipeline(stage=F)` 将循环体复制 `F` 份以实现 ping-pong，`LowerPipelineLoops` 给每个副本产生 tile 的 `Call` 打上 `pipeline_membership` `(group, stage)`（见 [33-lower_pipeline_loops.md](33-lower_pipeline_loops.md)）。本守卫只作用于这条复制路径。在 `memory_planner=PTOAS` 下，合格循环会先被 [`LowerPipelineToSlots`](32-lower_pipeline_to_slots.md) 接手：它给每个 load 一个以 `iv % F` 索引的 `pl.MemRef(..., slots=F)`，循环体只有一份——没有副本，也没有 `pipeline_membership`，而且该流水线本就跳过 MemoryReuse。以下描述仅适用于被那个 pass 拒绝的循环。`F` 份副本在调度器下并发执行，因此它们程序序不相交的生命周期**不是**安全的复用信号——把并发副本合并到同一块缓冲会注入一条虚假的写后读（write-after-read），使各 stage 串行化（即 #1475 的 cube matmul 操作数坍缩）。MemoryReuse 因此在**每个内存空间**（包括 L0 matmul 空间 Left/Right/Acc/Bias，且无论 tile 是 load 还是 `tile.move` 的结果）都把并发副本保持在**不同的缓冲**中，最多到**可负担的双缓冲深度** `F_g = min(depth_g, ⌊C_s / slot_g⌋)`：stage `k` 的副本落在残数 `ordinal(k) mod F_g`（**稠密**的 stage 序号，因此稀疏 stage ID 如 `{0, 2}` 不会因 `2 mod 2 == 0 mod 2` 而错误合并），因此并发副本永不共享（放得下时是完整 ping-pong，空间紧张时尽量分散）。分离是否放得下由**精确的按空间分配器足迹**（`SpaceFootprint`，与 `AllocateMemoryAddr` 共享——按构造保证一致）决定，而非估算。当某空间在所有 group 的可负担深度下仍然溢出时，采用**优雅的跨 group 削减**：将某个 group 的深度降低一个残数并重新打包（按 `MaxRelief` 启发式选择 group——优先释放最多字节，平局取最小 group id）；若削减耗尽，则整体回退到 **legacy 重新打包**（`force_legacy`），从而绝不会在 legacy 打包本可放下的情况下溢出。容量未知的空间（未配置 backend）使用 legacy 判据，因此容量门控路径绝不比 legacy 更差。当门控把某个 group 的深度降到其请求的 `stage=` 之下（或某空间触发 legacy 回退）时，MemoryReuse 通过统一诊断通道发出诊断——一条 `PH-MR-001` **性能提示**（回退情形则为 **warning**），指出请求深度与实际深度以及修复方式（把每 stage 的 tile 缩小到 `≤ C_s / stage`，或把 `stage=` 降到能放下的值）——因此容量导致的串行化绝不会静默发生。若单个物理 buffer 自身已经超过整个内存空间，则不发出该 fallback warning：这不是复用或 stage 深度退化，而是不可能完成的分配，应由面向具体算子的检查或 `AllocateMemoryAddr` 作为硬错误报告。复用决策完成后，MemoryReuse 会剥离已消费的 `pipeline_membership` attr，使其不会带到下游 pass 或 codegen。
- `DSA_RP` 跳过 `MemoryReuse`；它把请求的流水线深度表示为硬分离，并在
  `AllocateMemoryAddr` 中执行仅放宽流水线意图的回退。

**超限诊断。** 当 legacy 回退后仍然超限，且保留了流水线源码来源时，现有 warning 会报告该函数在相应内存空间的完整装箱占用（packing footprint），包括 scratch、其他流水线、预留区和对齐。只有一个原始循环时，诊断附上它请求的 `stage=`，并定位到该循环源码；存在多个来源时，按源码位置和 stage 去重列出，不把整个占用归给某一个循环。回退成功时不声称容量超限；缺少来源时保留通用 warning，不编造 stage。该增强只改变诊断内容，不改变装箱、深度削减、回退决策或 warning 触发条件。例如（源码位置为示意）：

```text
Vec reuse plan exceeds capacity in 'hc_head_rms' (328192 B > 188416 B); check pipeline(stage=4) at rms.py:30:13
```

**不再有 shape / dtype / TileView 兼容性门槛**：共享同一物理 MemRef 的 tile 可以携带**不同**的 shape、dtype 或 `TileView` 属性。PTO codegen 为每个 tile 绑定一条 per-variable 的 `alloc_tile`，因此每个别名都以各自的静态 shape / dtype / layout / `valid_shape` 声明共享基址。这允许例如：

- 跨 dtype 复用 —— BF16 tile 复用已死亡的 FP32 tile 的缓冲区（例如 A5 的降精度 `tile.cast`，或源生命周期结束后的复用）；
- `tile.fillpad` 输出复用其输入，以及两个 `pad` 不同的 fillpad 输出共享一个缓冲区；
- N-D tile 在 `valid_shape` 不同的情况下共享缓冲区（各自在自己的 `alloc_tile` 上保留各自的 `valid_shape`）；
- L0 cube 输入 `Left` / `Right` 中 shape 不同的子 tile 共享同一槽位（例如 fused-attention QK 的 `Right` `[k, SEQ]` 被 PV 的 `Right` `[k', HEAD]` 复用，将 L0B 峰值减半 —— issue #1595）。

  早期版本以 `AreTileTypesCompatible`（shape / dtype / view 匹配，外加一个狭窄的 L0 字节复用例外）作为门槛；该门槛已移除。对读-写同体（read-while-write）算子的正确性现由上面的 no-alias 守护精确处理，而不再依赖粗粒度的整块匹配。

**Alloc 清理**：

MemRef 共享完成后，部分 MemRef 对象变为无引用状态（其变量现在指向不同的共享 MemRef）。该 Pass 遍历周围的 `SeqStmts`，移除所有左值 MemRef 指针不在仍使用集合中的 `tile.alloc` `AssignStmt`。

## 声明式分配

共享片上存储由所有者按全部槽的容量保留，即使本地视图只用了其中一部分。
访问端的 `is_remote=True` 声明保留别名和槽位检查，不参与本地复用或容量计算。
通过 `tile.from_buffer` 借用的 Mat 视图仍归原预留区管理。

复用是机会主义的：任意两个生命周期不重叠的 tile 都是合并到同一块 buffer 的候选。就容量而言
这是正确的默认策略，但它并非没有代价——共用一块 buffer 的两个 tile 之间被强加了一条源码从未
要求的 WAR 依赖，硬件因此必须串行执行本可由调度器重叠的工作。

在 tile 注解中引用一个声明好的 `pl.MemRef("name")`，作者即可把某块分配从 packer 手里收回。
InitMemRef 将其物化为 `tile.alloc(..., pinned=True)`（见
[InitMemRef](44-init_memref.md#声明式分配)），本 pass 随后视其为封闭的：pinned 区间在
first-fit 打包中自开一个槽位，之后每个候选在扫描槽位时都会跳过它。（隔离是打包循环内的
per-slot 标记，而非又一个 `can_share` 门——`can_share` 是 O(M²) 打包的最内层，且每次 shed
都会重跑，所以该判定按区间解析一次，而不是按配对解析。）具体而言：

- 作者绑定到**不同** buffer 的 tile 永远不会被合并，无论其生命周期多么不相交——保持彼此独立
  正是绑定的目的。
- 作者绑定到**同一** buffer 的 tile 在 InitMemRef 阶段已共享同一 base，并保持如此。
- 未绑定的 tile 照旧参与打包，且绝不会被塞进声明式分配。

代价由作者承担：pin 是用容量换并行度，pin 过头的 kernel 会在 `AllocateMemoryAddr` 处硬报错，
而不是被静默合并回去。

**操作数约束。** 两种规划器在对声明式分配分组前，都检查各算子的原始输入和
结果，包括元组投影。物理窗口完全相同时，`tile.exp` 可以在最后一次读取时复用
同一槽位。`tile.recip` 即使在最后一次读取时也要求存储区分离。若算子要求窗口
完全相同或彼此分离，已证实的局部重叠也会报错。槽位可以容纳更大的 tile，
因此比较时采用实际访问范围与切片继承的行距。重复使用同一符号索引表示同一槽位。
合流点或循环携带值原样传递同一物理窗口时，沿用其行距。即使各分支的生产者不同，
只要地址、形状和行距一致即可。搬运到其他缓冲区时，采用目标缓冲区的布局。
若传入的行距不同，或 reshape 隐藏了切片行间的空隙，规划器便无法证明同一地址处的
两个窗口完全相同，因此拒绝原地复用。此规则也适用于通过循环回边进入后续迭代的值。
无法静态判定的轮转仍由作者负责，不能作为 Buffer IR 校验中存储区分离的证据。
仅用于装箱的限制仍只约束放置决策。

**重叠检查。** 静态物理字节区间相交的独立写入不得覆盖同一控制流路径上后续仍需读取的数据。
`AnalyzeAllocationConstraints` 中的 `DeclaredStorageValidator` 按字节区间记录哪些读取能看到
入口值、哪些写入能到达出口，以及是否存在保留入口值的路径。校验器先合并分支的各条路径，再检查
分支之前的写入。对于循环回边，只有对循环前定义的值的读取才可能与上一轮的写入冲突。

设 N 为访问和控制流节点总数。平衡区间树有 O(log N) 层，每次访问在每层最多拆分两个边界区间。
合并时，只要一侧的区间状态一致，就能在常数时间内处理。两侧都已拆分时，每次递归合并都会消去
一个拆分节点，因此全部合并的总耗时为 O(N log N)。

`pl.MemRef(slots=N)` 中位于*不同*槽位的 tile，或互不相交的
`offset=` / `tile.slice` 子字节区间可以同时存活，首尾相接（包括循环携带累加器原地更新）也
合法；纯写操作（仅 `ArgEffect::Write` 而不读，如 `tile.mark_remote_written` 或
`tile.extract_into`）会在执行写入的路径上刷新视图描述符的观测点，跳过写入的路径保留入口值。
到达读取点的每条路径都必须提供有效数据，包括每层循环的回边以及循环执行零次的路径。

读取已刷新的描述符会看到当前内容。读取之前的 `tile.extract_into` 或 `tile.matmul_acc`
结果仍然需要该次更新写入的数据。填充较窄视图的补齐区域也可能覆盖父 tile 的有效元素。

对于静态二维行主序 Vec `tile.assemble`，写入范围仅限于补丁，结果仍可读取整个目标。
若窗口跨越相同的行且行距一致，并且每次连续访问都覆盖这些行或与这些行不相交，
则可按列比较。对于父 tile 和行偏移表达式相同的 L0A、L0B 直接切片和插入，
校验器按逻辑行比较。例如，从 `slot * 128` 开始的 64 行与从 `slot * 128 + 64`
开始的 64 行相邻。不同的行偏移表达式可能重叠。

若一个阶段写入数据而另一分支传递新建的句柄，同一下标的其他阶段可以传递该句柄，
无需读取这次写入的数据。下标、分组大小和阶段数必须全部一致。即使初始值是空句柄，
循环结果或循环携带值仍可能保存先前写入的数据。

`yield` 在同一物理窗口内传递 tile 时无需拷贝。若能证明计数循环不会再进入下一轮，
校验器只对仍可能被读取的传出结果进行检查。可能经过回边或需要跨窗口搬运时仍保留检查。
使用声明式累加器时，外层循环的每一轮都可以为本轮创建的描述符写入新的初值。

分支结果需要拷贝时，目标位置必须保留后续仍要读取的声明区间，即使读取所用的描述符在分支之后
才创建。下标是运行期表达式时
（`l0c[i % 2]`）没有静态字节窗口可比，重叠检查被跳过——轮转正确性由作者负责——而与其他分配
之间的隔离依然成立。`then` 分支中的读写与对应 `else` 分支互不冲突；合流之后，如果传出结果
仍被读取，对其字节区间的重叠写入依然会报错。
Scaling 缓冲区仍按 TPUSH 异步读取所需的生命周期检查。
如果分支传出两个槽位互换的 tile，编译器会使用临时槽位保留两个结果。
如果分支同时传出 tile 及其切片，在传出前给切片换一个变量名仍会保留其偏移和有效形状，
两个结果可以共用一次搬运。嵌套条件中，如果内层两个分支传出各自的 tile 及其相同视图，外层也只需搬运一次。若仅传出起点相同的两个切片，可以搬运较宽且完全有效的切片，再从中重建较窄的切片。如果两个切片仅部分重叠，且重叠的每个目标字节都来自同一源字节，则分别搬运两个切片。偏移不一致时仍会报错。
对于字节偏移已知的分支结果，编译器按起点排序后扫描一次目标区间。即使每个结果都与其余结果重叠，
目标区间的比较次数也只随结果数量线性增长。
安排搬运顺序时，编译器把相互重叠的源和目标字节区间归为一组，每次搬运只产生一条组间依赖。
如果交换槽位会覆盖同一个 tile 的多个切片，且暂存整个 tile 所需的空间不超过分别暂存这些切片，
则这些切片共用一份暂存副本。
通过继承而非绑定落到该 buffer
上的 tile——view、原地结果、裸 SSA 别名——被排除在外：它们与源 tile 是同一份数据，重叠是预期
行为。

由于隔离保证由本 pass 提供，而 ptoas 会整体替换本 pass，因此 `memory_planner=PTOAS` 下的
单参数 `pl.MemRef(...)` 会在 InitMemRef 处**直接报错**，而不是"分配了但不隔离"地静默生效——只分配不
隔离，恰好会把作者写这条绑定所要避免的合并原样还回去。
`memory_planner=DSA_RP` 同样会跳过本 pass，但会在分配问题中保留该契约：
每个声明式分配都会与同一内存空间中的其他所有分配建立硬分离；若同一声明中独立绑定的
成员同时存活，则在求解前直接报错。

## Ascend910 load + tpop_from_aic 危害

在 `SplitMode` 非 `None` 的 Ascend910 AIV 函数中，如果某个 writer **同时**消费 `tile.load` 的结果（或其合法 view 派生）**和** `tile.tpop_from_aic` 的值，则它的输出不能与该 load 结果落在同一块物理 buffer 上。让 writer 的输出原地复用 load buffer 会在该硬件上产生**静默的错误结果**。

MemoryReuse 掌管所有 buffer 合并决策，因此它从源头上阻止这种危害共享的形成，而不依赖后续的拆分。当 guard 生效时，复用决策在以下条件**同时满足**时被阻止：

- writer 的定义 op 消费了 `tile.tpop_from_aic` 的值，**且**
- 它将要原地复用的那个 buffer 成员（其 last use 正是该 writer 的定义语句）是 load 派生的。

两种分类都以 `Var` 标识（identity）为键，而不依赖 MemRef 是否存在。TPOP 结果、其零复制视图和普通 SSA 别名使用预留管道存储，不占用通用分配池，因此 `InitMemRef` 有意不为它们创建 MemRef。收集器仍识别这些 producer，并沿缓冲区别名视图和普通别名传播来源，再对消费它们的 writer 分类。仅仅消费 TPOP 输入并产生独立值，不会让新结果成为 TPOP 别名。

值经由**循环携带（loop carry）**到达 writer 时，还需额外处理：`IterArg` 本身不是 `AssignStmt` 的定义。对于带有 MemRef 的 carry，[`MaterializeSemanticAliases`](45-materialize_semantic_aliases.md) 已将 carry 链（init value、`IterArg`、yield value）融合到同一 base，收集器可进一步检查该 base 的污染（taint）状态。必须用 `AsVarLike` 读取操作数，才能识别这种 carry（`As<Var>` 不匹配 `IterArg` 自己的 `ObjectKind`）。

carry 同时也打破了程序序，因此收集器会对函数体遍历**两次**。污染某条 carry buffer 的 producer 可能位于它所污染的那个 use **之后**——例如 `w = tile.add(l, carry); p = tile.tpop_from_aic(); yield p`，从第 1 次迭代起 `w` 就读到了 tpop 值，但单次前向遍历在见到 `p` 之前就已经对 `w` 完成了分类。第三次遍历不会带来任何新信息：第一次遍历后 base 集合即已完备（`tile.tpop_from_aic` 的定义与顺序无关，而 view 与其 source 共享 base），因此第二次遍历中只有 `Var` 集合会增长，且它们在该次遍历内部按程序序传播。两次遍历均为 O(N)。

共享分配分析以 `AscendCrossCoreSpec::requires_split_load_tpop_workaround`（仅 Ascend910 为 true）以及函数为 split-AIV 这两个条件门控该 guard；其他 backend / 函数类型不启用此危害分类，复用行为不变。没有活动 `PassContext` 时，分析仍解析同一个已配置 backend，而不是关闭 guard。MemoryReuse 拒绝危害性的共享；DSA_RP 将其导出为硬性目标危害分离约束（hard target-hazard separation），而不是可放松的复用惩罚。writer 仍可自由复用任何**非** load buffer —— 只有 load + tpop 的原地组合会被拒绝。（该 guard 此前由独立的 `LegalizePTOBufferReuse` pass 在事后拆分 buffer 来实现，现已并入 MemoryReuse。）

## 被写工作区危害 {#written-workspace-hazard}

`set_workspace_arg(i)` 声明某操作数为*编译器提供的 scratch：硬件会写它，但它不携带调用者读取的结果*；配套的 `set_arg_effect(i, ...)` 说明这个写确实发生。`tile.gather`、`tile.quant_mx` 与 `tile.sels` 都声明了这样的操作数。

这类缓冲区由指令**自身**写入，用的是其实现选择的任意流水。A2/A3 的 TSELS 以 `*scalarPtr = scalar` 开场——向 `tmp` 偏移 0 处写一个元素，发射在**标量**流水上——而其余 tile 操作数都在向量流水上读。pto-isa 只保证本算子内部的 RAW（`set_cmpmask` 之前的 `PtoSetWaitFlag<PIPE_S, PIPE_V>`），没有任何东西先让该缓冲区上尚未退休的*向量*读者退休。这个写也不会以"写"的身份出现在生成的 `.pto` 中——发射器按位置传操作数——因此下游任何同步插入都看不到这个 WAR。

只能由 MemoryReuse 从分配上阻止：

- 传给被写工作区操作数的变量，不得加入某个缓冲区，若该缓冲区另一成员的生命期**结束于工作区定义点之前或同点**。

在直线代码中该守卫是**有方向的**，因而保留了合法的反方向：更晚的值——通常是 TSELS 的 `dst`——仍可加入工作区自己的缓冲区，因为那时它早已退休。`dst` 与 `mask` 之间的约束仍由 `forbid_output_alias(0)` 独立负责。

进入循环后这个方向性就失效了。回边会在第 *i+1* 次迭代用标量流水重写工作区，而第 *i* 次迭代对同缓冲区上任何值的向量读——`dst` 以及消费它的算子——可能仍在飞，单次迭代内的生命期先后证明不了下一次迭代的安全性。因此被 `ForStmt` 或 `WhileStmt` 包裹的工作区取**独占**缓冲区，两个方向都拦。在 MemoryReuse 运行时，只有这两种语句会重复执行 body：`pl.pipeline` 已被 [`LowerPipelineToSlots`](32-lower_pipeline_to_slots.md) / [`LowerPipelineLoops`](33-lower_pipeline_loops.md) 降为循环。

它以 registry 为依据，而非算子名或后端开关，且**不按后端门控**：PyPTO 无从得知某条指令用哪条流水写工作区，因此所有声明过的工作区一律隔离。A5 的 TSELS 恰好不碰 `tmp`（它用 `vdup` 把标量送进向量寄存器），在那里多付一小块缓冲区，是不把逐指令的流水知识编码进 pass 所付的代价。同一事实也被 DSA-RP 作为 `TargetHazard` 分离约束消费，两个规划器结论一致。

通过 `LaneInvariantArg::Scratch` 识别的既有归约临时工作区，仅在软件流水变换
标记为 `software_pipeline_slots` 的循环内受到同样的循环生命周期隔离。
该额外隔离作用于带标记的稳态循环；循环外的预取和尾部计算沿用既有分配约束。
仅开启选项，以及普通或回退循环，均保留既有 scratch 分配策略。

当原分配超过后端容量时，MemoryReuse 会在降低流水线缓冲深度之前尝试回收这类
既有流水线 scratch。正向准入条件同时作用于双方的完整分配族：

- scratch 必须来自本地独立的 `tile.create`，所有数据访问都只能用于 scratch
  参数；一旦将内容作为普通数据保留，整个分配族就不具备资格。扫描覆盖函数中的
  稳态、尾部及其他用途，不要求仅属于一个流水线。
- 另一方必须来自普通本地存储，不能借用函数参数或外部存储；全部成员的定义和用途
  必须明确。双方均不允许循环携带值、分支返回值、异步或跨核逃逸以及未知操作。
- 双方必须使用固定、完整的单槽存储。元数据别名仅接受字节窗口静态明确、不会修改
  状态的形式；可变有效范围更新及无法解析的窗口保持隔离。不同分配族无须具有相同
  形状或数据类型。
- 另一方的定义必须晚于 scratch 的最后一次使用，包括尾部计算。双方最外层循环的
  范围必须明确且互不相交。一个阶段内部可以包含嵌套循环或运行时循环次数；两个阶段
  若在共同外层循环中反复执行，则继续隔离。

装箱时检查 arena 中的每个成员，而非仅检查代表。显式被写工作区契约继续保持严格
隔离。这些条件避免依靠后续控制流别名修复来保证 scratch 重定位的合法性。

该操作只在当前请求深度下重试一次。原本能够放下的布局保持完全不变；仅在新布局
能够满足当前容量时接纳重试，否则恢复原分配和降低缓冲深度的路径。该决策不增加
同步、复制或全局内存（GM）提升。分析负责确保存储所有权和生命周期约束，设备访问的
先后关系继续由后端负责。
收益来自更大的可行 tile 或保留缓冲深度，不保证同尺寸 tile 必然加速。

若无该守卫，由 `pl.tile.select` 构建的 clamp 会恰好损坏比较源的第 0 个元素：复合算子合成的工作区在一条语句内生死，因而是前一条 `tile.cmps` 仍在读的那块缓冲区最优先的复用候选。

## 示例

### MemRef 共享与 Alloc 清理

**之前**（InitMemRef 之后）：

```python
# SeqStmts [
mem_vec_0: MemRefType = tile.alloc(Vec, -1, 16384, 0)
mem_vec_1: MemRefType = tile.alloc(Vec, -1, 16384, 1)
mem_vec_2: MemRefType = tile.alloc(Vec, -1, 16384, 2)
tile_a: Tile[[64, 64], FP32, memref=mem_vec_0] = tile.load(...)
tile_b: Tile[[64, 64], FP32, memref=mem_vec_1] = tile.add(tile_a, ...)
# tile_a last use ↑
tile_c: Tile[[64, 64], FP32, memref=mem_vec_2] = tile.load(...)
# ]
```

**之后**（tile_c 复用了 tile_a 的 mem_vec_0，mem_vec_2 的 alloc 被移除）：

```python
# SeqStmts [
mem_vec_0: MemRefType = tile.alloc(Vec, -1, 16384, 0)
mem_vec_1: MemRefType = tile.alloc(Vec, -1, 16384, 1)
# mem_vec_2 alloc removed — no longer referenced
tile_a: Tile[[64, 64], FP32, memref=mem_vec_0] = tile.load(...)
tile_b: Tile[[64, 64], FP32, memref=mem_vec_1] = tile.add(tile_a, ...)
tile_c: Tile[[64, 64], FP32, memref=mem_vec_0] = tile.load(...)
# tile_c now shares mem_vec_0 with tile_a
# ]
```

### 生产者-消费者复用

当某个变量的最后一次使用恰好发生在定义另一个新变量的同一条语句上（生产者-消费者关系）时，
新变量可以复用旧变量的内存，因为输入在输出写入之前被读取：

```python
# Before:
tile_a: Tile[[64, 64], FP32, memref=mem_vec_0] = tile.create(...)
tile_b: Tile[[64, 64], FP32, memref=mem_vec_1] = tile.muls(tile_a, 0.0)
# tile_a.last_use == tile_b.def → reuse allowed

# After:
tile_a: Tile[[64, 64], FP32, memref=mem_vec_0] = tile.create(...)
tile_b: Tile[[64, 64], FP32, memref=mem_vec_0] = tile.muls(tile_a, 0.0)
# tile_b reuses mem_vec_0
```

### 生命周期重叠（不可复用）

**之前/之后**（无变化——alloc 语句保留）：

```python
# SeqStmts [
mem_vec_0: MemRefType = tile.alloc(Vec, -1, 16384, 0)
mem_vec_1: MemRefType = tile.alloc(Vec, -1, 16384, 1)
tile_a: Tile[[64, 64], FP32, memref=mem_vec_0] = tile.load(...)
tile_b: Tile[[64, 64], FP32, memref=mem_vec_1] = tile.load(...)
tile_c: Tile[[64, 64], FP32, memref=...] = tile.add(tile_a, tile_b)
# tile_a and tile_b are both live here → cannot reuse
# ]
```

## 实现

**头文件**：`include/pypto/ir/transforms/passes.h`

```cpp
Pass MemoryReuse();
```

**实现文件**：`src/ir/transforms/memory_reuse_pass.cpp`

**内部模块**（`src/ir/transforms/memory_reuse/`）：

- `semantic_aliases.cpp` 负责语义必需别名（must-alias）的重定向及各规划器对应的执行流程。
- `lifetime_analysis.cpp` 实现公开的分配生命周期分析重载。
- `allocation_constraints.cpp` 收集硬件与禁止别名约束，为两种规划器验证声明式分配。
- `packing.cpp` 选择放置位置并应用物理 MemRef 共享。
- `yield_fixup.cpp` 修复控制流存储边界、规范化恒等别名并清理失效分配。
- `storage.cpp` / `storage.h` 共享物理窗口判定、存储搬移和小型访问器辅助类。
- `internal.h` 声明内部阶段接口；入口文件保留 pass 注册及 MemoryReuse 阶段顺序。

**关键算法**：

- `LifetimeAnalyzer` 遍历完整 IR 树计算变量生命周期（包括嵌套控制流）
- `AnalyzeAllocationLifetimes` 构建 MemRef 共享组和生命周期区间
- `IdentifyReuseOpportunities` 查找复用候选，在已知容量溢出时重试对齐子区间放置，并记录每个成员的 placement offset
- `ApplyMemRefSharing` 通过 `MemRefSharingMutator` 更新 MemRef 指针
- `TopDownRetargeter::CoalesceAccumulatorIfPhis` 通过把失效分支的 seed 重定向到就地累加器缓冲区，合并被剥离的循环携带累加器 `if`-phi，使 `YieldFixupMutator` 不再产生非法的 `acc→acc tile.move`（见算法步骤 5）
- `YieldFixupMutator` 修复 ForStmt/IfStmt 在复用后的 yield/return_var MemRef 不一致（合法时插入 `tile.move`；拒绝残留的 Acc→Acc 不一致）
- `NormalizeIdentityCopyBuffersMutator` 在重定向后维护裸 SSA 别名、注册的写回结果别名及首输入 buffer 别名；`ReanchorAliasingOutput` 让下游调用链跟随当前输入窗口（见算法步骤 6）
- `UsedMemRefCollector` 收集共享后仍被引用的 MemRef 指针
- `RemoveUnusedAllocStatements` 从 `SeqStmts` 中过滤掉冗余的 `tile.alloc` 语句

**Python 绑定**：`python/bindings/modules/passes.cpp`

```cpp
passes.def("memory_reuse", &pass::MemoryReuse, "Memory reuse optimization");
```

**测试**：`tests/ut/ir/transforms/test_memory_reuse.py`

- 测试非重叠生命周期的 MemRef 共享复用
- 测试重叠生命周期不复用
- 测试内存空间隔离
- 测试字节大小兼容性
- 测试跨 dtype / 跨 `TileView` 复用（现已允许：BF16↔FP32、fillpad 输出↔输入、`valid_shape` 不同）
- 测试 no-alias 守护（`TestForbidOutputAlias` + `TestInplaceOps`），上表每条约束一个用例：
  - `tile.recip` / `tile.rsqrt` / `tile.row_sum` —— 输出不得 alias 输入（`not_inplace_safe`）
  - `tile.sel` —— 输出不得 alias mask / tmp（`forbid_output_alias`）
  - `tile.sels` —— 输出始终不得 alias mask；A2/A3 与 A5 均允许 tmp/输出 alias，但 A2/A3 backend 仍会拒绝 tmp 与 mask/src 重叠
  - `tile.prelu` —— A2/A3 输出不得 alias 任一输入；A5 输出仅可 alias 未使用的 `tmp`
  - `tile.col_expand_mul` —— 输出不得 alias 广播向量
  - `tile.cast` —— 所有目标的升精度、A2/A3 的降精度及 A5 的 BF16 转打包 FP4 均要求源与输出不重叠。测试覆盖视图、动态 valid shape、循环携带变量、两种内存规划器以及显式重叠物理地址
  - 经 VIEW 间接到达的禁止操作数也被遵守（物理缓冲区解析）
- 测试写回重定向后的语义别名链，包括 view 偏移、同一 allocation 内的窗口变化、流水线 slot、未决 if-phi 和归一化幂等
- 测试冗余 alloc 语句移除
- 测试控制流生命周期分析（ForStmt 内嵌套 IfStmt、分支变量共享）
