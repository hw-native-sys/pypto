# AllocateMemoryAddr Pass

为已有分配所支持的 MemRef 分配实际内存地址。

## 概述

该 Pass 为非 DDR 的 MemRef 以及独立的 `tile.alloc` 分配根（例如归一化后的
Tile FIFO 环形缓冲区和预留 Mat 存储）分配具体地址。普通 Tile 的 `tile.alloc`
保持为指针与大小声明，带地址的 MemRef 位于 tile 和 tensor 类型上；被
`initialize_pipe` 或 `tile.bind_reserved_mat` 引用的所有者 `tile.alloc` 会在
PTO codegen 之前回填解析后的 `addr` 属性。地址放置由 `MemoryPlanner` 选择：

- `PYPTO` 在 `MemoryReuse` 之后使用确定性的顺序分配器。
- `DSA_RP` 在进程内构建并求解带复用惩罚、受容量约束的动态存储分配问题。
- `PTOAS` 跳过本 pass，把地址分配交给 ptoas。

**核心职责**：

- 收集存活的 `tile.alloc` 根以及 TileType 变量中的唯一 MemRef 对象
- 将可移动和固定基址（`fixed_base >= 0`）的所有者 `tile.alloc` 根与普通 Tile
  统一放置，并为需要显式地址的所有者根回填 `addr`
- 在每个独立内存空间内分配对齐地址
- `DSA_RP` 在满足容量的放置中保持正确性约束并最小化已识别的高代价复用
- 更新变量类型中的 MemRef，在改写 scratch 操作数时保留 `completion_mode` 等调用属性
- 保留 `tile.alloc` 指针身份，同时更新所有 MemRef 使用点

**使用时机**：代码生成前的最后一个内存管理 pass。`PYPTO` 下它在
`MemoryReuse` 之后运行；`DSA_RP` 下跳过 `MemoryReuse`，本 pass 直接消费
`MaterializeSemanticAliases` 产生的分配身份。

## API

| C++ | Python | 级别 |
| --- | ------ | ---- |
| `pass::AllocateMemoryAddr()` | `passes.allocate_memory_addr()` | 程序级 |

**工厂函数**：

```cpp
Pass AllocateMemoryAddr();
```

**Python 用法**：

```python
from pypto.pypto_core import passes

alloc_pass = passes.allocate_memory_addr()
program_with_addrs = alloc_pass(program)
```

编译时显式选择 DSA-RP：

```python
from pypto.ir import compile
from pypto.pypto_core import passes

compile(program, memory_planner=passes.MemoryPlanner.DSA_RP)
```

## 算法

1. 通过 `CollectLiveAllocRoots` 收集存活的 `tile.alloc` 根，以及唯一的 MemRef
   及其相对于分配基址的偏移量。
2. 在两种规划器中为固定基址所有者根（`fixed_base >= 0`）预留请求区间
   （`PYPTO` 使用 `SpaceFootprint::ReserveFixed`，`DSA_RP` 使用
   `DsaProblem::Reserve`），校验对齐且互不重叠，同时保留 `fixed_base`
   下方的空闲区间供可移动缓冲区使用。
3. 两种规划器都以基址变量 `Var` 的对象身份为键，为每个所有者分配记录一个字节地址，
   并将远端代理（`is_remote=True`）排除在本地放置之外。`PYPTO` 通过
   `SpaceFootprint` 按策略顺序和对齐要求放置可移动根与缓冲区；`DSA_RP`
   将独立的可移动所有者根建模为全函数生命周期的 pinned 缓冲区，验证各内存空间的解，
   并将局部缓冲区 ID 映射回分配基址变量。
4. 所有内存空间均放置成功后，共用的写回逻辑为每个 MemRef 创建新对象，
   地址为 `基址 + 相对偏移量`。视图保留符号偏移量和槽位元数据。
   IR 改写器同步更新类型、操作数和调用属性中的引用，并将解析后的 `addr`
   属性写回需要显式地址的所有者 `tile.alloc` 根。

### 共享片上存储

此 Pass 先在各核分配本地存储，按 `shared_id` 记录所有者的基址。`PYPTO` 和
`DSA_RP` 都会从本地分配中排除远端代理。第二次遍历将所有者基址加上访问端各视图的
相对偏移后回填。双向共享和访问端没有本地分配时也适用。

例如，若 L1 起始处预留了 1,024 字节，则两侧看到的共享 Mat 首槽地址均不小于
1,024 字节。预留区的类型化视图仍指向原基址。验证器核对所有者、容量、槽数以及
可静态确定的地址边界。直接共享要求 A5 和编译器内置分配器。

### DSA-RP 策略

适配器为每个需要分配的片上内存空间构建一个独立的 `DsaProblem`，各自拥有容量、预留范围和局部 buffer ID。
求解器只对该空间中的 buffer 排序和放置。强制别名物化后的每个分配身份成为一个
buffer，带有字节大小、对齐和保守的半开生命周期。问题包含：

- 生命周期干涉、预留范围、语义 no-alias、目标 hazard 和请求的流水线 stage
  分离等**硬约束**；作者声明的 `pl.MemRef`
  分配还会与同一内存空间中的其他所有分配建立硬分离。多 slot 声明会作为覆盖完整
  声明范围的单个 buffer 放置，同时每个成员保留其常量或运行时选择的 slot 偏移；
- 对生命周期兼容的物理复用，如果内置 recognizer 将其识别为跨 pipe WAR 或 WAW
  handoff，则加入**单位权重软边**；
- 硬 arena 容量。容量与正确性绝不会为了降低复用代价而放宽。

如果后端未提供某个内存空间的容量，DSA-RP 从预留前缀的大小开始，使用饱和加法
累加每个缓冲区的大小和最多 `alignment - 1` 字节的填充。这样无论放置顺序如何，
每个缓冲区的基址都有足够的对齐空间。后端提供的容量仍是硬上限。

识别规则是保守的：它要求完整访问信息、覆盖整个分配的 handoff 端点，以及经验证的
首次写入。相同 pipe、部分 view 或不确定情形不加惩罚。当前 backend 根据算子、已解析的
源/目标 memory space 和所选 SoC 的直接 memory graph，将每个受支持的可执行 call
映射到硬件 pipe；不能唯一推导的 route 由算子专属的 backend hook 处理。不受支持或
有歧义的 route 会被跳过。recognizer 只消费这些 backend 元数据，不在 IR
transform 中重复维护架构 route 表，也不调用或模拟 ptoas 的同步 pass。

显式 pair 模型是 output-sensitive 的：对于 `B` 个可复用 buffer，一个 kernel 最坏可包含
`Theta(B^2)` 个生命周期冲突或候选 penalty pair，因此 recognizer 与 solver graph 构造
最坏为二次复杂度。该复杂度例外仅限 opt-in 的 `DSA_RP` planner；默认 planner 不变。

独立求解器还支持当前 IR 适配器尚未生成的两类关系。同基址或不相交约束允许两个
大小不同的 buffer 使用相同的起始地址，禁止基址不同的重叠。其他硬约束仍然有效。
带权惩罚可以指定相对于两个 buffer 基址的成对字节窗口。放置后只要有一对窗口重叠，
该记录就计入一次权重。不同记录的代价相加。窗口列表为空时使用完整 buffer 的重叠范围。

构造过程保证模型不变量。每个空间的容量必须为正，先添加 buffer 再添加关系。
几何信息无效、端点未知、字节窗口无效或总权重溢出时，插入操作失败且问题保持不变。
合法的问题仍可能无可行解。求解器直接使用构造完成的实例。

每次求解在放置前先贪心选取一组两两具有硬冲突的 buffer，优先选择较大的 buffer，
大小相同时优先选择硬冲突较多者，再按 buffer ID 排序。这些 buffer 必须占用互不重叠的字节。
若其总大小超过扣除预留区间并集后的容量，求解器直接返回 `kNoFit` 和冲突缓冲区的 ID，
其中包含使总大小超过容量的缓冲区，跳过搜索。
否则继续正常求解。这个下界可能遗漏其他冲突、对齐开销和碎片。放宽约束后再次求解时，
使用放宽后的硬约束重新计算下界。

在每次求解中，唯一的优化目标是所有已触发的复用惩罚之和。求解器先按大小顺序尝试 first-fit。
随后 canonical greedy 尝试合法基址区间和惩罚窗口的对齐边界。在每种顺序内先最小化增量
惩罚，代价相同时选最低地址。比较完整放置时，只有代价严格更低的方案才会替换当前方案。
峰值用量仅用于诊断。

各内存空间独立处理流水线意图。

1. 存在可放宽的流水线缓冲区对时，`SolveWithPipelineIntent` 调用 `SolveHeuristics`
   求解严格问题。找到可行放置后即结束求解。若容量下界证明不可行（`kNoFit`），
   或所有贪心顺序均未找到放置（`kHeuristicMiss`），则重试一次。
2. 重试时将该空间内**所有**可放宽的缓冲区对转换为整缓冲区惩罚边。每对实际重叠时
   计入一次 `relaxed_pipeline_weight`，与所属组数无关。该 C++ 参数默认为 10。
   已有惩罚及其字节窗口继续生效。生命周期重叠以及语义、声明存储或目标硬件正确性
   要求的分离仍是硬约束。
3. 重试使用 `Solve` 求解放宽后的问题。没有可放宽的对时，适配器直接对严格问题调用
   `Solve`。启发式算法未找到放置且存在软权重时，`Solve` 忽略惩罚引导，重新尝试
   贪心顺序，并按原始目标函数比较所得方案。必要时回溯枚举对齐地址，直至找到放置、
   证明不可行（`kNoFit`）或耗尽默认的 100,000 个候选预算（`kSearchExhausted`）。
4. 分配器根据所选问题验证放置，所有空间均成功后才回写地址。验证失败时立即报告
   内部错误。若已放宽的对实际重叠，`PH-DSA-001` 报告严格求解的容量证明或启发式
   未命中、重叠对数、已放宽对数、可放宽对数、所有所属组 ID，以及有独立复用风险
   证据的重叠对数。

> **工具链要求：** `DSA_RP` 依赖 ptoas InsertSync 识别不同分配根之间的物理范围
> 重叠。应使用包含 tile-native 内存规划器及其跨根本地范围重叠分析的现代 ptoas
>（PTOAS PR #913 及后续修复）。仅比较分配根身份、而不比较规划后物理范围的旧版本
> 与 DSA-RP 放置不兼容。

模型、recognizer、求解、验证和写回全部在进程内完成。`DSA_RP` 不提供问题导出、
放置 replay、参考放置或 profiling 接口。

### 顺序 `PYPTO` 策略

- 每个内存空间有独立的地址空间并从 0 开始。固定基址的 `tile.alloc` 根在
  `SpaceFootprint` 中预留 `[fixed_base, aligned_end)` 区间，可移动缓冲区按
  first-fit 放入首个满足对齐的空闲区间（可利用高 `fixed_base` 下方的空间）。
  不存在固定基址根时，`SpaceFootprint` 只维护单一区间 `[0, ∞)`，与单游标分配逐字节等价。
- 默认策略按名称对 MemRef 排序。每个基址首次出现的位置决定其初始顺序，
  随后 `SpaceFootprint` 满足更严格的对齐要求（如 MX FP8 操作数、跨核 Mat 的 512 B
  以及显式地址 Vec FIFO 根的 256 B）。
- DDR MemRef 被跳过（地址由外部管理）

**视图 MemRef（切片）共享同一个 slot**：

共享同一 `base_` Ptr 的 MemRef（根分配加上其 `tile.slice` 视图）会被放入同一个 slot，slot 大小取最大成员的大小，因为每个视图在物理上都是父分配的别名。每个成员保留其在 slot 内的相对偏移：`new_addr = slot_base + member.byte_offset`（即 InitMemRef 计算出的相对偏移）。根位于 `slot_base`；第 `k` 行的视图位于 `slot_base + k * row_stride`。这对于那些视图偏移不会在 codegen 阶段重新推导的链尤为重要——例如对 `tile.slice` 做 `tile.reshape` 不会发出 `pto.subview`，其 `pto.alloc_tile addr` 直接从该 MemRef 偏移读取。

符号（symbolic）相对偏移绝不会被丢弃。当视图的切片偏移是一个标量 Var 时会出现这种偏移——在 `if`、循环或 `pl.spmd` 体内绑定的常量（Simplify 不会在嵌套作用域中替换它），或真正的运行时行号——声明分配的运行时 slot 索引同样如此。若将其折叠为 `slot_base`，对该切片做 reshape 就会读到父分配的前几行。本 pass 先把所有仅被赋值一次且值为常量的标量 Var 代入偏移，使常量行号得到常量地址；这一步是必需的，因为之后的最终 Simplify 会把该常量代入语句并删除其绑定，却不会重写 MemRef 偏移。仍引用运行时值的偏移则成为表达式 `slot_base + member.byte_offset`，由 codegen 降级为 tile 的运行时地址赋值。两种规划器（`PYPTO` 与 `DSA_RP`）都通过 `MakeAbsoluteMemRefAddress` 构造该地址。

后端可以通过 `Backend::CreateMemoryAllocatorPolicy()` 提供自定义 `MemoryAllocatorPolicy` 来覆盖上述默认行为。详见下方[分配策略](#分配策略)章节。

## 示例

### 之前（所选复用分析之后）

```python
# SeqStmts [
mem_vec_0: Ptr = tile.alloc(Vec, 16384)
mem_vec_1: Ptr = tile.alloc(Vec, 16384)
tile_a: Tile[[64, 64], FP32, MemRef(mem_vec_0, -1, 16384)] = tile.load(...)
tile_b: Tile[[64, 64], FP32, MemRef(mem_vec_1, -1, 16384)] = tile.add(tile_a, ...)
# ]
```

### 之后（地址已分配）

```python
# SeqStmts [
mem_vec_0: Ptr = tile.alloc(Vec, 16384)  # 声明保持不变
mem_vec_1: Ptr = tile.alloc(Vec, 16384)  # 声明保持不变
tile_a: Tile[[64, 64], FP32, MemRef(mem_vec_0, 0, 16384)] = tile.load(...)
tile_b: Tile[[64, 64], FP32, MemRef(mem_vec_1, 16384, 16384)] = tile.add(tile_a, ...)
# ]
```

### 多内存空间

```python
# Before:
mem_vec_0: Ptr = tile.alloc(Vec, 2048)
mem_left_1: Ptr = tile.alloc(Left, 2048)
mem_right_2: Ptr = tile.alloc(Right, 2048)
mem_acc_3: Ptr = tile.alloc(Acc, 2048)

# After (each space starts from addr=0):
tile_vec: Tile[..., MemRef(mem_vec_0, 0, 2048)] = ...
tile_left: Tile[..., MemRef(mem_left_1, 0, 2048)] = ...
tile_right: Tile[..., MemRef(mem_right_2, 0, 2048)] = ...
tile_acc: Tile[..., MemRef(mem_acc_3, 0, 2048)] = ...
```

## 实现

**头文件**：`include/pypto/ir/transforms/passes.h`

```cpp
Pass AllocateMemoryAddr();
```

**实现文件**：`src/ir/transforms/allocate_memory_addr_pass.cpp`

- `memref_collectors::CollectMemRefsWithSpace` 收集用于地址分配的唯一 MemRef 及其内存空间。
  在 PTO 代码生成阶段，`PrepareTileStorage` 将地址分配后的 Tile 存储信息记录到 `TileStoragePlan` 中。
- `PlanWithPyPTO` 使用 `MemoryAllocatorPolicy` 在每个内存空间内分配顺序对齐的地址
- `dsa_adapter::BuildDsaAllocationPlan` 在
  `src/ir/transforms/dsa/allocation_plan.cpp` 中推导保守生命周期和强制 separation
- `dsa_adapter::BuildProblems` 按内存空间划分分配信息和复用惩罚
- `dsa::CanonicalGreedySolver` 搜索满足容量的放置，
  `dsa::ValidateSolution` 独立验证结果
- `MemRefUpdateMutator` 在一次遍历中更新变量与表达式类型中的 MemRef，并为需要显式地址的
  所有者 `tile.alloc` 根写回解析后的 `addr` 属性；普通 Tile 的 `tile.alloc` 声明保持不变

**Python 绑定**：`python/bindings/modules/passes.cpp`

```cpp
passes.def("allocate_memory_addr", &pass::AllocateMemoryAddr,
           "Allocates real memory addresses for existing alloc operations.");
```

**测试**：
`tests/ut/ir/transforms/test_allocate_memory_addr_pass.py`、
`tests/ut/ir/transforms/test_dsa_reuse_penalty_recognizer.py`、
`tests/ut/ir/transforms/test_memory_reuse.py`、
`tests/ut/cpp/dsa_reuse_penalty_solver_test.cpp` 和
`tests/ut/cpp/dsa_pipeline_adapter_test.cpp`

- 测试 32 字节对齐的地址分配
- 测试多 MemRef 分配
- 测试空函数（无 Tile）
- 测试 alloc 语句被前置到函数体顶层 `SeqStmts`
- 测试 MemRef 去重的原始指针唯一性
- 测试无后端配置时的默认策略行为
- 测试容量诊断会归因跨核流水 ring 预留的字节数（见下文）
- 测试 DSA-RP 几何、容量、硬约束、惩罚激活、确定性 canonical-greedy 放置、
  以及独立验证
- 直接测试 solver 之前的精确 recognizer edge 集合，并测试最终放置几何
- 检查各空间的流水线放宽、所属组、重叠对数和强制分离
- 检查成对字节代价、同基址合法性、忽略惩罚的重试，以及容量证明、启发式未命中与预算耗尽的区别

## 分配策略

该 Pass 将放置决策委托给 `MemoryAllocatorPolicy` 接口 (`include/pypto/ir/memory_allocator_policy.h`)，使分配策略可扩展而无需修改 Pass 本身。

### 接口

```cpp
class MemoryAllocatorPolicy {
 public:
  virtual ~MemoryAllocatorPolicy() = default;
  virtual bool ShouldAllocate(MemorySpace space) const = 0;
  virtual uint64_t AlignAddress(uint64_t addr, MemorySpace space) const = 0;
  virtual void OrderMemRefs(std::vector<MemRefPtr>& refs) const = 0;
};
```

| 方法 | 用途 | 默认行为 |
| ---- | ---- | -------- |
| `ShouldAllocate` | 过滤哪些内存空间需要分配地址 | 跳过 DDR；分配所有片上空间 |
| `AlignAddress` | 对给定空间的原始地址进行对齐 | Cube 按各空间的要求对齐，其他空间按 32 字节对齐 |
| `OrderMemRefs` | 在分配前对空间内的 MemRef 排序 | 按 `MemRef::name_hint_` 升序 |

### 默认策略

未配置后端时，由 `DefaultMemoryAllocatorPolicy` 提供上述默认行为。

### 后端覆盖

当后端已配置（`BackendConfig::IsConfigured()`）时，Pass 调用 `Backend::CreateMemoryAllocatorPolicy()` 获取策略。默认的 `Backend` 实现返回 `DefaultMemoryAllocatorPolicy`。自定义后端可以覆盖此虚方法以提供不同的对齐规则、排序策略或空间过滤：

```cpp
class MyBackend : public Backend {
 public:
  MemoryAllocatorPolicyPtr CreateMemoryAllocatorPolicy() const override {
    return std::make_unique<MyCustomPolicy>();
  }
};
```

## 容量校验

即使某个空间没有 Tile，两种规划器也会计入所有存活的所有者 `tile.alloc` 根
（含固定基址与可移动根）。分配末地址恰好等于上限时允许通过。`PlanWithPyPTO`
检查完整占用量，计入私有 Tile、未绑定的槽位和符号偏移量。`AllocateMemoryAddr`
在构建 `DSA_RP` 问题之前拒绝超出容量的固定基址预留区。求解器在各空间中施加容量约束，
分配器验证求解结果。

独立运行的 `AllocatedMemoryAddr` 属性校验器检查所有者 `tile.alloc` 根与静态 Tile
的最大末地址（`addr + size`），校验所有者根的对齐与互不重叠，并核对每个
`is_remote=True` 根匹配唯一的所有者 `shared_id` 且空间与大小一致。每个溢出空间只报告
一次容量诊断；容量上限未知时跳过容量检查。

当溢出空间包含显式地址的 FIFO 或预留 Mat `tile.alloc` 根时，这些字节会计入高水位，
但它们没有静态 `TileType` MemRef，在逐 tile 账目中不可见。因此诊断会显式归因这些预留字节：

```text
Function 'qk_pv_aic': Mat buffer usage (1064960 bytes) exceeds platform limit (524288 bytes).
1048576 bytes of that space are occupied by reserved cross-core tile.alloc buffers —
this is the cross-core pipe ring. Lower its depth with
optimizations=[pl.cross_core_slot(slot_num=N)] on the enclosing pl.at(...), or shrink the
tile that crosses the cube/vector boundary
```

由 `BuildAutomaticPipeSetup` 构建的环形缓冲区（ring）为完整弹出 Tile 预留
`slot_size × local_depth` 字节。本地深度默认取 `slot_num`（默认 2）。显式指定
`local_slot_num` 时，该值覆盖默认本地深度，因此诊断建议保留传输深度并降低
`local_slot_num`。预留区位于消费侧内存中，V2C（`pl.aic_gather`）使用 Mat/L1，
C2V（`pl.aiv_shard`）使用 Vec/UB。只有受影响的空间会收到预留区说明。深度提示
要求名称与该内核的 `BuildPipeBufferName` 结果精确匹配，因此手写的
`scratch_v2c_slot_buffer` 只会得到字节归因。

ring 深度刻意**不**自动收缩以适配容量：深度就是跨核流水的深度，静默调小会把一个显式的编译错误变成一次无声的吞吐回退。
