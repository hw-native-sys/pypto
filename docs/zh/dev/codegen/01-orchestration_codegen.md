# 编排代码生成（Orchestration Codegen）

## 设计原则：严格的 1-to-1 映射

编排代码生成遵循与 [PTO 代码生成](00-pto_codegen.md#设计原则严格的-1-to-1-映射)相同的原则：从 IR 到生成 C++ 代码的**严格 1-to-1 转换**。代码生成不应执行优化、分析或间接转换——此类工作属于前置 Pass。

例如，返回值到参数的追踪（将被调用者返回值映射回 `Out` 参数）是分析工作，应由代码生成之前的 Pass 解决。[`NormalizeReturnOrder`](../passes/30-normalize_return_order.md) pass 现在会在代码生成之前完成此规范化，使编排代码生成可以直接将 `return[i]` 映射到 `out_indices[i]`，无需追踪 `tile.store`/yield 链。

同样，判断一个 `ForStmt` iter_arg 是否需要物化 carry 变量，过去要在循环体上跑别名等价不动点。[`ClassifyIterArgCarry`](../passes/56-classify_iter_arg_carry.md) pass 现在把该判定（以及 TaskId fence 数组的 extent）打在 `ForStmt::attrs_` 上，codegen 直接读 `iter_arg_rebind_<i>` / `iter_arg_array_size_<i>`，不再自行推导。

## 概述

编排代码生成器（Orchestration Codegen）生成 simpler 运行时 C++ 代码，用于管理昇腾硬件上的任务图执行。[PTO 代码生成](00-pto_codegen.md)产生 InCore 核函数代码（Tile 级计算），而编排代码生成器产生主机侧代码，负责：

- 从 `ChipTaskArgs` 借用设备侧描述符作为 `ChipTensor` 引用
- 构建 `CoreTaskArgs` 对象，调用 `add_input`/`add_output`/`add_inout`/`add_scalar` 对参数分类（manual scope 的依赖边通过一个 `set_dependencies` 栈数组单独发出——见 [Manual Scope 与 TaskId 降级](#manual-scope-与-taskid-降级)）
- 通过 `rt_submit_*_task` 向 AIC（CUBE）或 AIV（VECTOR）核心提交任务
- 处理控制流（循环、条件分支），使用 `SIMPLER_SCOPE`

**流水线：** `IR（Orchestration 函数）→ OrchestrationCodegen → C++（simpler 运行时 API）`

**源码位置：** `src/codegen/orchestration/orchestration_codegen.cpp`

## 架构

### 组件结构

| 组件 | 职责 | 位置 |
| ---- | ---- | ---- |
| `OrchestrationInfoCollector` | IR 访问器，收集元数据（元组映射、张量赋值） | orchestration_analysis.h / .cpp |
| `OrchestrationStmtCodegen` | 语句级 C++ 代码生成器（继承 CodegenBase） | orchestration_stmt_codegen.h / .cpp |
| `OrchestrationOpRegistry` | 张量操作代码生成处理器的单例注册表 | orchestration_op_registry.h |
| `GenerateOrchestration()` | 主入口函数，组合所有生成阶段 | orchestration_codegen.cpp |
| `VarLineageCollector` | 通过 VarPtr 身份追踪函数体变量到函数参数的来源 | orchestration_analysis.h / .cpp |
| `GetSSABaseName()` | 剥离 SSA/流水线后缀用于 C++ 名称生成（非身份判定） | orchestration_analysis.h / .cpp |

### OrchestrationInfoCollector

IR 访问器，预扫描函数体以收集：

- **元组元素映射** — 追踪哪些变量来自元组解构
- **调用-元组键** — 唯一键（`_tc_N`）防止跨调用冲突
- **输出张量赋值** — 将变量名映射到其赋值语句

### OrchestrationStmtCodegen

主代码生成器。访问每条 IR 语句并生成对应的 C++：

- **AssignStmt** → 张量操作、函数调用或别名生成
- **ForStmt** → `for` 循环及迭代参数初始化和 yield 更新
- **IfStmt** → 每个分支带 `SIMPLER_SCOPE` 的条件块及返回变量处理
- **ControlFlowBody::yield_values_** → 循环携带值的变量重赋值

私有头文件 `orchestration_stmt_codegen.h` 声明访问器并统一持有共享状态。
方法实现在 `src/codegen/orchestration/` 下按职责组织：

| 文件 | 职责 |
| ---- | ---- |
| `orchestration_codegen.cpp` | 入口/Graph 函数、参数解包及生成文件的样板代码 |
| `orchestration_stmt_codegen.cpp` | 访问器初始化、表达式渲染、赋值/求值及生成名称 |
| `orchestration_control_flow.cpp` | 循环、分支、运行时作用域及 yield/carry 处理 |
| `orchestration_task_deps.cpp` | TaskId 绑定、跨作用域提升、依赖数组及屏障 |
| `orchestration_task_dispatch.cpp` | 任务 ABI 参数、启动提示及直接/Spmd/Group/Graph 调度 |
| `orchestration_tensor_codegen.cpp` | 张量批量分配、存储生命周期检查及返回值别名 |

这些文件共同实现每个生成函数对应的同一个访问器实例。作用域快照、TaskId 绑定、
张量生命周期及名称分配仍由该实例统一管理；拆分实现不会引入独立状态或改变输出顺序。
私有头文件不属于公开 C++ API。

### 操作注册表

张量操作通过 `REGISTER_ORCHESTRATION_OP` 宏注册：

```cpp
REGISTER_ORCHESTRATION_OP("tensor.create", TensorCreateHandler);
REGISTER_ORCHESTRATION_OP("tensor.read", TensorReadHandler);
REGISTER_ORCHESTRATION_OP("tensor.slice", TensorSliceHandler);
```

这允许在不修改核心访问器的情况下扩展操作代码生成。

## 代码生成流程

`GenerateOrchestration()` 分 9 个阶段生成 C++：

### 阶段 1：模板代码

```cpp
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include "orchestration_api.h"
```

运行时 SDK 从 `build_config.py` 提供包含路径和辅助源文件。
在 A2/A3 和 A5 上使用 `RuntimeKind.HOST_BUILD_GRAPH` 编译 Program 时，
PyPTO 均选择 Simpler 的 `host_build_graph` 实现。
每个 chip 子制品（包括内建集合通信）都会把实际实现写入 `kernel_config.py`。
加载以前编好的制品时使用其中记录的实现。

HBG 按架构选择 `src/<arch>/runtime/host_build_graph/common/orchestration_api.h`。
单独生成 A5 编排代码时，须先配置 Ascend950 后端。未配置目标时，独立生成的代码使用 A2/A3 的调用签名。
A5 上每次调用 `rt_submit_graph` 都会传入 `simpler::hbg::GraphSubmitOptions`，
使用指定的 `calendar_hash`，默认使用该 Graph 配置的 0 号桶。
A2/A3 省略该参数。Graph 代码还会包含 `host_build_graph/host/graph_boundary_match.h`。
顶层桶号独立设置。只有显式调用 `pl.system.set_outer_calendar_hash(key)` 时，编译器才会在原位置生成
`rt_set_outer_calendar_hash(static_cast<uint64_t>(key))`。Simpler 在绑定时检查实际执行路径。
PyPTO 自带的集合通信模板自行声明固定桶号或使用实际启动宽度分桶。

内建入口模板通过 `current_orch_context()` 访问 HBG 上下文（Context），
通过 `current_runtime()` 访问 TensorMap/RingBuffer 上下文。

两种运行时在 A2/A3 和 A5 上都使用 `launch_spec.set_block_num()` 设置每个任务的
逻辑 block 数量。该方法不依赖 `PassContext.runtime`。

### 阶段 2–3：入口点

```cpp
// 阶段 2：配置函数 — 返回期望的参数数量
OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs& orch_args) {
    (void)orch_args;
    return OrchestrationConfig{ .expected_arg_count = 3 };
}

// 阶段 3：入口函数签名
void aicpu_orchestration_entry(const ChipTaskArgs& orch_args) {
```

### 阶段 4–5：张量设置

```cpp
// 阶段 4：外部张量 — 借用设备侧描述符
const ChipTensor& ext_a = orch_args.tensor(0).ref();
const ChipTensor& ext_b = orch_args.tensor(1).ref();
const ChipTensor& ext_dn = orch_args.tensor(2).ref();

// 阶段 5：内部张量（来自 pl.create_tensor — 仅中间变量）
// 同一 scope 中的所有 tensor.create 批量合并为一条 alloc_tensors 调用
uint32_t tmp_ci_shapes[2] = {16, 16};
TensorCreateInfo tmp_ci(tmp_ci_shapes, 2, DataType::FLOAT32);
TaskOutputTensors alloc_0 = alloc_tensors(tmp_ci);
const ChipTensor& tmp = alloc_0.get_ref(0);
```

### 阶段 6–8：任务提交与控制流

所有任务提交包裹在顶层 `SIMPLER_SCOPE()` 中。codegen 不再依据 `for` / `if` 结构
决定 scope 位置：[MaterializeRuntimeScopes](../passes/55-materialize_runtime_scopes.md)
pass 会向 IR 中插入显式的 AUTO `RuntimeScopeStmt` 节点（函数体以及每个
`for` / `if` 体），codegen 从这些节点 1:1 地 emit `SIMPLER_SCOPE`（manual scope
降级为 `SIMPLER_SCOPE(ScopeMode::MANUAL)`）：

```cpp
SIMPLER_SCOPE() {
    CoreTaskArgs params_t0;
    params_t0.add_input(ext_a);
    params_t0.add_input(ext_b);
    params_t0.add_output(tmp);               // 预分配张量使用 add_output(const ChipTensor&)
    rt_submit_aiv_task(0, params_t0);

    // ForStmt 示例 — 普通 for 循环，不嵌套独立的 SIMPLER_SCOPE
    for (int64_t i = start; i < stop; i += step) {
        // 任务提交
    }
}
```

## 核心概念

### 外部张量 vs 内部张量

| 类型 | 来源 | C++ 构造方式 | 命名 |
| ---- | ---- | ------------ | ---- |
| 外部（ND/DN） | 函数参数（`In`/`Out`/`InOut`） | `orch_args.tensor(N).ref()` | `ext_<name>` |
| 内部 | 函数体中的 `pl.create_tensor(...)` | `TensorCreateInfo var_ci(...)` + scope 入口处 `alloc_tensors(...)` | `<name>`（无前缀） |

外部张量借用通过 `ChipTaskArgs` 传入的设备侧描述符。内部张量在 scope 入口处通过 `alloc_tensors()` 预分配——同一 scope（函数体、for 循环体、if 分支体）中的所有 `tensor.create` 被批量合并为一条 `alloc_tensors` 调用。预分配的张量随后通过 `add_output(const ChipTensor&)`（OUTPUT_EXISTING 重载）传递给核函数。

只有尺寸在 scope 入口处已经可见（entry-valid）的 create 才会被提升到入口。若尺寸读取了函数体自身定义的值——普通局部变量，或 `if` / `for` / `while` 的 return_var（其 C++ 声明在对应语句处才emit）——该 create 会保留在语句顺序上，从而保证生成的 C++ 不会在声明之前使用某个名字。`__gm_pipe_buffer` 占位符同样适用此规则：它的真实尺寸是 `slot_bytes * core_num`，而非其 IR shape。

GM pipe 的分配容量必须等于实际消费内核的每 block 环形缓冲区容量乘以有效 launch
`core_num`；注入的 `tensor.create([1])` 形状只是占位值。当 `LegalizeGraphBoundary`
将分配移到 Graph 调用方时，容量分析沿该边界张量形参追踪到具体内核的 `Call` 或
`Submit`。与任务提交一致，调用点属性优先于被调函数属性。Graph 容器本身没有 block
数；不同缓冲区分别保留各自的布局和 launch 宽度，即使其内核复用了相同的 pipe ID。
代码生成与分配批处理共用消费者查询。无法确定兼容具体消费者的转发会被拒绝，不能
静默退化成只分配一个 block 的容量。

### 参数方向

每个函数参数的 `ParamDirection` 决定其在任务提交中的表现：

| 方向 | Python 注解 | C++ 任务参数 | 语义 |
| ---- | ----------- | ------------ | ---- |
| `In` | `pl.Tensor[...]`（默认） | `params.add_input(var)` | 只读 |
| `Out`（外部） | `pl.Out[pl.Tensor[...]]`（参数） | `params.add_output(ext_x)` | 只写预分配缓冲区 |
| `Out`（内部） | `pl.Out[pl.Tensor[...]]`（tensor.create） | `params.add_output(x)` | 通过 `alloc_tensors` 预分配，使用 OUTPUT_EXISTING 重载 |
| `InOut` | `pl.InOut[pl.Tensor[...]]` | `params.add_inout(ext_x)` | 读写 |
| Scalar | `pl.Scalar[...]` | `params.add_scalar(value)` | 标量常量（独立 scalar 槽位） |

来自 `tensor.create` 的内部张量在 scope 入口通过 `alloc_tensors()` 预分配。传递给核函数时，使用 `add_output(const ChipTensor&)` 触发 OUTPUT_EXISTING 重载——运行时复用预分配的缓冲区，而非分配新的。

### 标量参数编码

标量参数占用 `ChipTaskArgs` 的 scalar 槽位（从 0 开始独立索引，与张量槽位分离）。
浮点标量使用 `to_u64(f)` 进行位转换，其他整数/bool 标量强制转换为 `(uint64_t)`。
接收端使用联合体（union）进行类型双关，将 `uint64_t` 重新解释为目标 C 类型：

```cpp
union { uint64_t u64; float val; } scale_conv;
scale_conv.u64 = orch_args.scalar(0);
float scale = scale_conv.val;
```

### 输出别名（emit 名重映射）

kernel/submit 的输出就是它原地写入的 `Out`/`InOut` 参数——即*同一物理张量*。因此当
结果 Var 的名字与该参数不同时，代码生成器**不**再生成 `const ChipTensor& result =
ext_output;` 这样的重命名，而是把结果 Var 的 emit 名重映射到源，下游所有引用都直接
解析到源名。（这正是 `tensor.assemble` 采用的策略，现统一应用。）

```python
# Python IR
result = self.kernel_add(a, b, output)  # result ≠ output
consumer = self.kernel_use(result)
```

```cpp
// 生成的 C++ —— result 被重映射到 ext_output，消费者直接读取它
CoreTaskArgs params_t0;
params_t0.add_output(ext_output);
rt_submit_aiv_task(0, params_t0);

CoreTaskArgs params_t1;
params_t1.add_input(ext_output);  // result -> ext_output（无别名声明）
```

结果别名到哪个 `Out`/`InOut` 参数是查表而非启发式——也不是分析。
`ReturnParamsExplicit` 属性
（[`NormalizeReturnOrder`](../passes/30-normalize_return_order.md)）保证：
每个"写回参数"的张量返回值**就是**该参数本身（指针同一性）。因此 codegen 直接
从被调用者的 `ReturnStmt` 上读取"返回位置 → 参数下标"映射
（`ir::return_lineage::ExplicitReturnedParamIndices`）：无需 SSA 遍历、无需递归
进入被调用者、无需 `Program`。跨函数的血缘追踪器（`ReturnedParamIndices`）留在
IR 层，只服务于在该属性建立**之前**运行的那些 pass。

因此该属性是 codegen 的前置条件。当某个返回位置解析不到参数时，仅在被调用者恰好
只有一个 `Out`/`InOut` 时单返回值才回退到该唯一参数——多输出的被调用者若其
`ReturnStmt` 未直接引用参数，则是内部错误，绝不猜测。

不参与重映射的情形：phi/循环 carry 的重赋值（它重新绑定外层 `if`/循环所拥有的左值）
保留 `<name> = <src>;` 形式；源在读取者的 C++ 作用域中无效的张量（manual scope 局部
的源——见下文*跨作用域张量与 `manual_scope`*）保留声明路径。

在嵌套 runtime scope 中复制已提升的 tensor carry 时,副本仍是独立快照。
如果源在该 scope 外仍有效,codegen 复用 `EmitMutableTensorCarryDecl` 提升副本声明,
并把赋值保留在原位置。后续读取既能访问该快照,又不会误读 carry 更新后的值;
此操作只移动声明,不移动 tensor 分配。

### 核心类型推断

代码生成器根据被调用函数的 `MemorySpace` 决定提交到 AIC（CUBE）还是 AIV（VECTOR）：

| MemorySpace | 核心类型 | 提交函数 |
| ----------- | -------- | -------- |
| `Left`、`Right`、`Acc`、`Mat` | CUBE (AIC) | `rt_submit_aic_task` |
| `Vec`（默认） | VECTOR (AIV) | `rt_submit_aiv_task` |

**例外 —— 双 AIV 核函数。** 带 `dual_aiv_dispatch` 标记的 AIV 核函数（即任何 `split_aiv`
核函数，参见 [`SplitVectorKernel`](../passes/28-split_vector_kernel.md)）必须在一个 cluster 的
**两个**向量核上同时运行 —— `pl.split_aiv` 区域通过 `aiv_id` 给每条 lane 分派互不相交的工作。
而 `rt_submit_aiv_task` 只填 AIV0 槽位，运行时会把它调度为 *AIV 形状*的任务 —— 每个 block 一个
AIV 核：第二条 lane 根本不会启动，而唯一启动的那条读到的 `get_sub_block_id()`，运行时明确说明在
单 AIV 任务下**没有意义**。该值由调度器按每个核在其 cluster 中的固定位置写入，因此 `aiv_id` 拿到的
是这个物理位置，而不是逐 block 的 lane 编号。
因此这类核函数一律改用双 lane 的 `MixedKernels` + `rt_submit_task` 提交（参见
[Group 函数（混合核）](#group-函数混合核)），无论走哪条分派路径（直接调用、`Spmd` 包装器，
还是纯 AIV 的 `Group`）。两个激活的 AIV 槽位使其成为 MIX 形状的任务，于是调度器把同一个 cluster
的两条 lane 放在相同的 `block_idx` 下，并分别赋予 `sub_block_id` 0 和 1；该 cluster 的 AIC 核心
闲置不用。普通（不带 `dual_aiv_dispatch`）的向量核函数仍走 `rt_submit_aiv_task`，在相互独立的
AIV 核心上分派。

### 元组处理

元组返回的调用使用唯一键（`_tc_N`）追踪元素：

```python
# Python IR
pij, mij, lij = self.kernel_softmax(sij, scale, pij, mij, lij)
```

```cpp
// 生成的 C++ — 先张量后标量
CoreTaskArgs params_t0;
params_t0.add_input(ext_sij);
params_t0.add_inout(ext_pij);
params_t0.add_inout(ext_mij);
params_t0.add_inout(ext_lij);
params_t0.add_scalar(to_u64(scale));  // 标量在所有张量之后
rt_submit_aiv_task(0, params_t0);
```

### Group 函数（混合核）

当核函数同时使用 AIC 和 AIV 核心（混合核）时，代码生成器生成 `MixedKernels` 提交：

```cpp
// Group: mixed_kernel (AIC + AIV)
CoreTaskArgs params_t0;
// ... add_input / add_inout / add_scalar 调用 ...
MixedKernels mixed_0 = {aic_id, aiv_id, INVALID_KERNEL_ID};
rt_submit_task(mixed_0, params_t0);
```

三个槽位依次是 `{aic_kernel_id, aiv0_kernel_id, aiv1_kernel_id}`，`INVALID_KERNEL_ID` 表示该槽位
未激活。当 AIV 函数带有 `dual_aiv_dispatch` 时，AIV1 槽位重复填入同一个 AIV kernel id —— 于是两条
向量 lane 都会运行：

| 核函数 | `MixedKernels` |
| ------ | -------------- |
| 混合核，单条 AIV lane | `{aic_id, aiv_id, INVALID_KERNEL_ID}` |
| 混合核，`dual_aiv_dispatch` | `{aic_id, aiv_id, aiv_id}` |
| 纯向量核，`dual_aiv_dispatch` | `{INVALID_KERNEL_ID, aiv_id, aiv_id}` |

`pl.spmd` 内的混合核可以接收形状变换后的切片。编译器将调用方可计算的切片移到作用域之前。
若形状变换（reshape）仍在 `Spmd` 包装函数中，编排代码会在任务提交时构建其描述符，
再经由 `Group` 按核函数参数顺序传递。请在进入作用域前创建新张量和基于局部变量的视图。

## 操作映射

| IR 操作 | C++ 代码生成 | 描述 |
| ------- | ------------ | ---- |
| `tensor.create` | `TensorCreateInfo var_ci(...)` + `alloc_tensors(...)` | scope 级批量分配；`const ChipTensor& var = alloc_N.get_ref(i)` |
| `tensor.read` | `*reinterpret_cast<T*>(arg_ptr + offset)` | 从主机张量读取标量 |
| `tensor.slice` | `ChipTensor xs = ext_x.view(shapes, offsets)` | 创建现有张量的元数据视图 |
| `tensor.transpose` | `ChipTensor xt = ext_x.transpose(axis1, axis2)` | 零拷贝交换两个维度的元数据（lower 到运行时 `ChipTensor::transpose`） |
| `tensor.dim`（静态） | `int64_t d0 = 16` | 编译时常量维度值 |
| `tensor.dim`（动态） | `int64_t d0 = (int64_t)orch_args.tensor(N).ref().shapes[axis]` | 从 ChipTaskArgs 获取运行时维度。在编排（Orchestration）函数体内，解析器会将其折叠为已声明的 extent —— 见下文 |

### 动态维度符号（Dynamic-dim symbols）

`pl.dynamic("M")` 符号命名的是「声明它的那个张量实参」的运行时 extent。在 kernel 中它
只是类型层面的占位符；但编排函数体可以把它当作**值**使用 —— 循环上界、`pl.create_tensor`
的 extent，或折叠后的 `pl.tensor.dim`。因此函数体引用到的每个符号都会在入口处定义一次，
从「首个声明该符号的参数」的描述符中读取：

```cpp
    // Dynamic-dim symbols (extent of the declaring argument)
    int64_t M = (int64_t)orch_args.tensor(0).ref().shapes[0];
```

只有生成代码中真正出现的符号才会被定义；仅出现在参数类型中的符号不会产生定义
（外部张量的 shape 从不会被打印）。

由于符号**就是**该 extent，解析器会把编排函数体内的 `pl.tensor.dim(x, i)` 折叠为 `x`
的类型已经命名的那个 extent —— 一个运行时 extent 只对应一个 IR 名字。若重新读取，会为
同一个量再造出一个标量，而分析器无法证明它与该符号相等；由该副本构造出的所有 shape
都会在结构上与由符号构造的 shape 不一致。该折叠**仅**适用于编排函数：Inline/InCore
被调用方可能被传入形状不同的实参，因此在那里 `tensor.dim` 仍是真正的运行时读取。

## 完整示例

### 输入：PyPTO 编排函数

```python
@pl.function(type=pl.FunctionType.Orchestration)
def orch_basic(
    self,
    a: pl.Tensor[[16, 16], pl.FP32],
    b: pl.Tensor[[16, 16], pl.FP32],
    d: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
) -> pl.Tensor[[16, 16], pl.FP32]:
    c: pl.Tensor[[16, 16], pl.FP32] = pl.create_tensor([16, 16], dtype=pl.FP32)
    c = self.kernel_add(a, b, c)       # c 是内部张量（中间变量）
    d = self.kernel_add(c, b, d)       # d 是外部张量（Out 参数）
    return d
```

### 输出：生成的 C++

```cpp
// Orchestration Function: orch_basic
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include "orchestration_api.h"

extern "C" {

OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs& orch_args) {
    (void)orch_args;
    return OrchestrationConfig{ .expected_arg_count = 3 };
}

void aicpu_orchestration_entry(const ChipTaskArgs& orch_args) {
    // 外部张量（来自 ChipTaskArgs）
    const ChipTensor& ext_a = orch_args.tensor(0).ref();
    const ChipTensor& ext_b = orch_args.tensor(1).ref();
    const ChipTensor& ext_d = orch_args.tensor(2).ref();

    SIMPLER_SCOPE() {
        // 内部张量 — 在 scope 入口通过 alloc_tensors 预分配
        uint32_t c_ci_shapes[2] = {16, 16};
        TensorCreateInfo c_ci(c_ci_shapes, 2, DataType::FLOAT32);
        TaskOutputTensors alloc_0 = alloc_tensors(c_ci);
        const ChipTensor& c = alloc_0.get_ref(0);

        // 任务 0: kernel_add (a + b → c)
        CoreTaskArgs params_t0;
        params_t0.add_input(ext_a);
        params_t0.add_input(ext_b);
        params_t0.add_output(c);
        rt_submit_aiv_task(0, params_t0);

        // 任务 1: kernel_add (c + b → d)
        CoreTaskArgs params_t1;
        params_t1.add_input(c);
        params_t1.add_input(ext_b);
        params_t1.add_output(ext_d);
        rt_submit_aiv_task(1, params_t1);
    }
}

}  // extern "C"
```

## 变量命名

### 基于 VarPtr 的变量身份追踪

变量身份判定（该变量是否为参数？两个变量是否为同一张量？）使用基于
`VarPtr` 指针的身份识别，而非字符串匹配。`VarLineageCollector` 在代码生成
前遍历函数体，通过 ForStmt iter_arg/return_var 链和简单的 Var-to-Var 赋值，
将每个函数体 `Var*` 追踪回其源函数参数 `Var*`。这避免了后缀剥离导致的名称
冲突问题（例如 `out_0` → `out` 合并了不同变量）。

`GetSSABaseName()` 仍用于 C++ 代码生成（生成输出中的清晰变量名），
但不再用于身份判定。

### 命名约定

| 实体 | 模式 | 示例 |
| ---- | ---- | ---- |
| 外部张量 | `ext_<name>` | `ext_a` |
| 内部张量 | `<name>`（无前缀） | `c` |
| 内部 TensorCreateInfo | `<name>_ci` | `c_ci` |
| 任务参数 | `params_t<N>` | `params_t0` |
| 分配结果 | `alloc_<N>` | `alloc_0` |
| 张量参数索引 | `orch_args.tensor(N)` | `orch_args.tensor(0)` |
| 标量参数索引 | `orch_args.scalar(N)` | `orch_args.scalar(0)` |

### Graph 函数体

`FunctionType.Graph` 的函数体由第二个 `OrchestrationStmtCodegen` 实例生成，它
的参数是在辅助函数开头绑定的普通 C++ 参数（`const Tensor& c =
args.tensor(1).ref();`），而非入口参数。因此它的 `param_name_set` 为空——
`GetExternalTensorName` 不应把它们改写成 `ext_<name>`——但这些名字仍要通过
`ReserveDeclaredNames` 预留。

两者缺一不可。若不预留，函数体中该参数的第一个 SSA 重命名就会占用参数自身的
名字；当它是在 `pl.manual_scope` 内被预留时，该名字随后会被当作作用域局部名，
之后每一次回写都会在块内生成 `const Tensor& c__ssa_vN = c;` 别名，而不是重映射
到参数上，于是块之后的任务启动引用到的标识符已经脱离了 C++ 作用域。

## 控制流生成

### ForStmt

```python
# Python IR
for i in pl.range(0, 4):
    acc = self.kernel_add(a, acc, acc)
```

```cpp
// 生成的 C++（位于顶层 SIMPLER_SCOPE 内部）
ChipTensor acc = ext_acc;  // 迭代参数初始化
for (int64_t i = 0; i < 4; i += 1) {
    CoreTaskArgs params_t0;
    // ... add_input / add_inout 调用 ...
    rt_submit_aiv_task(0, params_t0);
}
```

迭代参数在循环前初始化。`ControlFlowBody::yield_values_` 更新在每次迭代末尾发出。

`IterArg::initValue_` 通常是一个 SSA `Var`，但任意表达式都是合法的 —— 由常量播种的标量
循环携带值（循环前的 `acc: pl.Scalar[pl.INT64] = 0`，`Simplify` 会将其传播进循环；或者显式
写出的 `pl.range(..., init_values=(0,))`）会以 `ConstInt` 的形式到达。codegen 直接发出该
初始化表达式（`int64_t acc__rv_v1 = 0;`）；对于循环体从不重新绑定的平凡携带值，两个名字都
直接别名到该表达式。唯一仍要求初始值必须*命名*某个对象的路径是 `ArrayType` 携带值的拷入，
它需要逐槽位索引该初始值。

### IfStmt

```python
# Python IR
if condition:
    c = self.kernel_a(a, b, c)
else:
    c = self.kernel_b(a, b, c)
```

```cpp
// 生成的 C++
if (condition) {
    SIMPLER_SCOPE() {
        CoreTaskArgs params_t0;
        // ... add_input / add_inout 调用 ...
        rt_submit_aiv_task(0, params_t0);
    }
} else {
    SIMPLER_SCOPE() {
        CoreTaskArgs params_t1;
        // ... add_input / add_inout 调用 ...
        rt_submit_aiv_task(1, params_t1);
    }
}
```

#### `ArrayType` return_vars（数组 phi）

若 `if` 的条件是运行期值（不会在编译期折叠），在其分支中写入 `pl.array` 的某个
元素会使该数组成为分支结果。`arr[i] = v` 是 SSA 函数式的——它会脱糖为
`arr = pl.array.update_element(arr, i, v)`——因此 `ConvertToSSA` 会发现 `arr`
在两个分支间产生分歧，并为它合成一个 `IfStmt` return_var：

```python
if i < n:                       # n 为运行期值，该判断会保留到 codegen
    tids[i] = tid               # tids 分歧 => ArrayType phi
```

这样的 phi **不会**被声明。`ArrayType` SSA 值是对唯一后端 C 栈数组的*引用*，
而非可拷贝的值：每个 `array.update_element` 都会把结果别名到其输入的 emit 名字
上，因此两个分支修改的是同一块存储，合并本身是空操作。原生 C 数组既不能由类型
声明出来，也不能整体赋值——向 `GetCppType` 索取该类型属于内部错误。

取而代之的是：每个分支的 `ControlFlowBody::yield_values_` 记录它解析到的后端数组，待两个分支都生成
完毕后再把 phi 的 emit 名字绑定到该数组，使 `if` 之后的读取直接落到它：

```cpp
TaskId tids[8];             // 唯一的后端数组
...
if ((i < static_cast<int64_t>(n))) {
    tids[i] = p_tid;            // 原地写入；没有 phi 变量，也没有拷贝
} else {
}
```

这里有两条次序约束：

- **解析发生在每个分支的 yield 处**，而不是预先扫描分支体。被 yield 的值并不总是
  `array.update_element` 的结果——当数组是在*嵌套*控制流中被更新时，分支 yield 的
  是内层 `if` / `for` 自己的 ArrayType return_var。到 yield 时该嵌套语句已经完成
  绑定，因此一次查表即可覆盖任意嵌套深度。这同时把每个 phi 的开销降为 O(1)：不会
  重复遍历任何分支子树。
- **安装发生在两个分支都生成之后**，且在外层进行，因为每个生成的 `SIMPLER_SCOPE` 都会
  在进入时快照、退出时还原 `array_carry_vars_`（参见 [Manual Scope 与 TaskId
  降级](#manual-scope-与-taskid-降级)）——在分支体内部做的注册会在其右花括号处被
  丢弃。PTO 后端捕获并绑定其原地 return_var 的方式与此相同。

两个分支必须指向同一块后端数组。若在每个分支中各自创建*不同*的数组，就没有唯一的
数组可供 phi 绑定，会以面向用户的 `CHECK` 报错——请在 `if` 之前创建数组，并在分支
内写入其元素。

## Python API

```python
from pypto import codegen, backend

backend.set_backend_type(backend.BackendType.Ascend910)
result = codegen.generate_orchestration(MyProgram, orch_func)
code = result.code

# 访问生成的编排代码
orch_code = files["orchestration/orch_func_name.cpp"]
```

可选参数 `runtime` 指定 Simpler 运行时 ABI。省略时使用当前 `PassContext` 的运行时，若无上下文则使用默认的
`tensormap_and_ringbuffer`。在 `host_build_graph` 下，带有 `deferred_completion_waiter` 属性的内核在提交时设置
`may_defer`，Graph 函数体内的提交也遵循此规则。
在 `CCU_SCHED` 和 `CCU_MS` 两种模式下，CCU allgather 降级时都会给 AIV 包装函数加上该属性。
包装函数向运行时注册 CCU 的 DONE 事件，任务可以在包装函数返回后才完成。
A5 URMA 传输内核也会设置 `may_defer`。即使是原生 `pld.system.wait_event`，也需要借助本次
提交的异步组轮询传输完成状态。

对发布或等待对端信号的任务，HBG 还会设置 `launch_spec.set_phase_anchor(true)`。
代码生成器检查各个实际调度的内核是否调用 `pld.system.notify`、`pld.system.wait` 或
`pld.system.defer_wait`，也会检查 SPMD 和混合核组内的内核。托管的 AIV 集合通信内核和
CCU allgather 在原生模板中包含跨卡屏障，因此也会设置此标志。本地 DAG 无法表达这些跨
rank 的依赖。A5 Calendar 调度器会保持任务相对 Graph 边界的提交顺序，并避免在同一阶段的
独立分支之间添加可选等待。录制的 Graph 内部也遵循这一规则。

编排文件在生成的文件映射中命名为 `orchestration/<func_name>.cpp`。

`OrchestrationResult.ccu_modules` 按顺序返回当前 callable 使用的 native CCU
实现描述 `CcuModule`。Codegen 从已生成的 kernel registrations 构造描述，
无关函数不会创建 mission。每项携带 callable 内的 ID、模板变量、AIV wrapper
名称、native 源文件路径及入口符号，以及以字节为单位的参数区大小和对齐。
C++ 根据这些描述构造渲染规格；Python 序列化运行时配置，不再重新收集 entry
或分配 ID。ABI 及运行时接入边界见
[CCU allgather 源码生成](../passes/39-lower_l2_tensor_collectives.md)。

`OrchestrationResult.builtin_sources` 统一描述普通 AIV builtin、CCU 提交 wrapper、
native module 和共享头文件。每个 `BuiltinSourceSpec` 提供 `template_dir`、
`template_file`、`output_path` 和完整的替换变量 `variables`。C++ 仅选择已注册的
kernel，注入 CCU ID，共享头文件只输出一次。Python 直接渲染列表，不再遍历 IR
或硬编码具体算子的路径、文件名和模板判断。

## Manual Scope 与 TaskId 降级

`with pl.manual_scope():` 区域被降级为 `SIMPLER_SCOPE(ScopeMode::MANUAL)`
代码块，区域内 runtime 的 auto OverlapMap 关闭。每个 task 的 params 始终
声明为普通的 `CoreTaskArgs <task_var>;`。orchestration codegen 把所需的依赖边
物化为一个定长栈数组加一次 `set_dependencies` 调用：

```cpp
CoreTaskArgs params_t1;
params_t1.add_input(...);
// ...
TaskId params_t1_deps[K];          // K = 精确的 dep 边数
uint32_t params_t1_deps_count = 0;
params_t1_deps[params_t1_deps_count++] = tid;                          // 新鲜生产者——不加守卫
if (carry.is_valid()) params_t1_deps[params_t1_deps_count++] = carry;  // 循环 carry——可能无效
params_t1.set_dependencies(params_t1_deps, params_t1_deps_count);
```

只有当 TaskId 可能合法地持有 `TaskId::invalid()` 哨兵时，dep 槽位才被
`if (task_id.is_valid())` 包裹，因为 invalid id 绝不能进入
`set_dependencies`；而**新鲜的直接生产者** TaskId 静态上恒为有效，因此其插入
不加守卫（issue #1966）。完整的分类见 [TaskId 的来源](#taskid-的来源)。

不再有 `params.add_dep(...)` 调用，也没有 16 条依赖上限——runtime 的
`CoreTaskArgs::set_dependencies` 原语没有上限，栈数组按精确数量定长。用户依赖来自
parser：parser 把用户的 `pl.submit(..., deps=[tid1, tid2])` kwarg 写入类型化的
`Submit::deps_` 字段；codegen 通过临时的 `SubmitToCallView` 读取它们——该 view
把 `deps_` 合成为 `attrs["manual_dep_edges"]`。普通 `Call` 携带
`manual_dep_edges` 的形态已不存在——ManualDepsOnSubmitOnly 结构性属性会校验
任何跨函数 `Call` 都不携带它；只有 `system.task_dummy` barrier op 作为 fanin
契约保留该 attr。编译器推导的依赖边来自
[`AutoDeriveTaskDependencies`](../passes/50-auto_derive_task_dependencies.md)，
保存在 `Call.attrs["compiler_manual_dep_edges"]`（独立的 key，允许出现在普通
call 上）。该 pass 从不分析用户写的 MANUAL scope——在 `pl.manual_scope()` 内，
显式的 `deps=[...]` 仍是唯一的依赖边来源。它只分析 AUTO 区域，且仅当编译期开关
`analyze_auto_scopes_for_deps` 打开时才生效。默认模式（`auto_scope=True`）区域
在被完整覆盖时会成为*编译器自有*的 MANUAL scope，否则保持 AUTO，其可表示的边
叠加在 runtime 自动追踪之上发出；手工放置的 `pl.scope()` 始终保持
`manual=false`，一旦分析回退则会剥离其部分推导边。Codegen 会按这个顺序合并两组
列表，并按 Var identity 去重后再发出栈数组，同时为每个条目标注其来源
（`DepEdge::user_written`）。

当某条依赖边无法解析到活跃的 TaskId 绑定时，处理方式取决于该来源——参见
[无法解析的依赖边](#无法解析的依赖边)。

### TaskId 的来源

`SubmitToCallView` 合成的 `manual_dep_edges` 或普通 call 上的
`attrs["compiler_manual_dep_edges"]` 中的每个显式依赖条目都是 TaskId
`VarPtr`（`Scalar[TASK_ID]` 或 `Array[N, TASK_ID]`）。每个条目在 codegen 时通过
`manual_task_id_map_` 解析为以下来源之一：

| Producer 种类 | codegen 发出的 C++ |
| ------------- | ------------------ |
| `pl.submit` 的 producer TaskId（增广 Call 的 TaskId tuple 元素） | `TaskId <tid_name> = task_<n>_outs.task_id();`，其中 `task_<n>_outs` 是 submit 捕获的 `TaskOutputTensors` |
| `None` 种子（`deps=[None]` 条目中的字面量，或 TaskId iter_arg init） | `TaskId::invalid()` |
| 循环 carry iter_arg（穿行循环的 TaskId 配套） | for 循环中穿行的命名变量——标量或数组，见下 |
| 数组槽读取（`prev = tids[k]`——对 `Array[TASK_ID]` 的 `array.get_element`） | `TaskId <name> = <arr>[k];`——一个标量快照局部变量；dep 引用该局部变量而非重新读取槽位，因此之后的 `tids[k] = ...` 覆写不会改变它 |

`pl.submit` call 的 kernel-result tuple 元素与普通多输出 kernel call 一样，
直接 alias kernel 的 `Out`/`InOut` 参数。

当 id 可能持有 `TaskId::invalid()` 哨兵时，dep 数组填充条目才会被
`if (<task_id>.is_valid())` 包裹（首轮迭代的 iter_arg carry、未写入的数组槽、
数组槽读取，或 `None` 种子）。而**新鲜的 `pl.submit` producer** TaskId 静态上
恒为有效，因此 `EmitManualDeps` 对其插入不加守卫（issue #1966）；其余所有标量
（string 形式）TaskId 仍保留守卫。array-carry iter_arg 则按元素逐槽生成带守卫的填充。

**词法作用域生命周期。** TaskId 绑定命名的是在其产生所在的 `SIMPLER_SCOPE { ... }`
块内声明的 C++ 局部变量（`TaskId tid = ...`）。每个 `SIMPLER_SCOPE`（AUTO 或
MANUAL）在进入时快照 `manual_task_id_map_`、`manual_task_id_map_by_key_` 与
`array_carry_vars_`、退出时恢复，
因此在某作用域内产生的绑定不会泄漏到外层作用域（否则其标识符会超出 C++ 作用域）。
循环 / 分支的 carry 在其 body 的 `SIMPLER_SCOPE` *之前*声明，因此能正确地在块结束后存活。

**例外：基于外层存储的 array carry。** 作用域内的 `arr[i] = tid` 注册的 carry，其底层
`TaskId[N]` 声明在更外层。槽位写入就地生成，但该 *carry* 是在闭合花括号之后、由外层循环的
yield 读取的。把它恢复掉会让该 yield 把 Array 值误判为标量 TaskId，因此
`PreserveEnclosingArrayCarries` 会保留所有底层数组生命周期长于该块的 carry——两种作用域
形态皆然。两种作用域都直接跟踪局部名字；提升到外层作用域的声明会从当前作用域的局部集合中移除。

### 无法解析的依赖边

上述生命周期规则带来一个结果：若某条依赖边引用的 TaskId 产生于一个**已经关闭**的
作用域，则它无法解析——该绑定在作用域退出时已被恢复掉。Codegen 的处理方式取决于
这条边的来源：

| 边的来源 | 无法解析时的行为 |
| -------- | ---------------- |
| 编译器推导（`compiler_manual_dep_edges`） | 静默跳过。这类边是尽力而为的 hazard 补丁；`PrepareCrossScopeTaskIdHoists` 已对能处理的部分做了 LCA 提升，丢弃其余是安全的，因为该 pass 只会*增加*定序 |
| 用户书写（`deps=[...]`） | **硬报错**——`CHECK_SPAN` 抛出 `pypto::ValueError`，并指出该 TaskId 与对应的 DSL 源码行 |
| 数组发布（`arr[i] = tid`） | **硬报错**——`CheckTaskIdSlotValueInScope` 抛出 `pypto::ValueError`，提示用户把该写入移进产生该 TaskId 的 `pl.scope()` 内。与依赖边不同，槽位写入是无条件生成的，因此若放行，就会生成宿主编译器以 `'<tid>' was not declared in this scope` 拒绝的编排代码——而 `--compile-only` 根本走不到那一步 |
| 循环 / 分支 yield | **硬报错**——`FindClosedScopeTaskId` 在生成 yield 前检查源值。目标携带变量（carry）仍存活，并不意味着已关闭的嵌套作用域中的生产者局部变量可读。应在该作用域关闭前，把 TaskId 写入声明于其外部的数组，再读取数组元素作为 yield 的源值 |

来源由 attr key 判定。注意 `attrs["dummy_task"]` **不是**作者身份标记：parser 会把
它打在用户书写的 `pl.system.task_dummy(deps=[...])` 上，与
[`ExpandManualPhaseFence`](../passes/51-expand_manual_phase_fence.md) 给自己合成的
barrier 打的完全相同，因此所有 `manual_dep_edges` 载体一律强制校验。合成的 barrier
只会引用其所改写的 manual scope 内仍然活跃的 TaskId，故其 fanin 必然可解析。

丢弃用户边会让消费者与其生产者之间失去定序，在运行时表现为静默的陈旧数据读取，
因此 codegen 宁可拒绝生成，也不生成错误的代码。`ResolveDepEdgeBinding` 是唯一的
解析并校验入口，`CountManualDeps`（数组定长）与 `EmitManualDeps`（数组填充）都经由
它，因此两者对"哪些边存活"的判断绝不会不一致。

被关闭的作用域不一定由用户书写。`MaterializeRuntimeScopes` 会在 manual 区域之外，
把 `ForStmt` 和 `IfStmt` 的 body 包进 AUTO 作用域。顺序循环的 TaskId 携带变量（carry）
和分支合流变量（phi）的声明与绑定位于 body 外部，因此在 body 关闭后仍可使用。
函数的 `Scalar[TASK_ID]` 参数在 codegen 构造时即注册为存活绑定，同理——对参数的
yield 或存入数组不得被误判为来自已关闭作用域的生产者。但 yield 的源值在赋值时
必须仍存活：若生产者位于嵌套的 `pl.scope()` 内，且该作用域在 yield 之前已关闭，
就必须先通过外层数组发布该 TaskId。

对 `MANUAL` 作用域的 `array_carry_vars_` 恢复有一个例外：在该作用域 *内部* 注册、
但其底层数组声明于 *外层* 作用域的 array carry 必须在恢复后存活。这就是将
`manual_scope` 产生的 TaskId loop-carry 进 `Array[TASK_ID]` 的场景（issue #1811）——
例如从外层 `pl.range` 循环的底层存储穿入的 `pl.parallel` array carry，每次迭代写入
一个槽位（`carry[n] = prod_tid`）。外层循环的 yield 赋值在末尾的 `SIMPLER_SCOPE(MANUAL)`
块关闭之前发出并引用该 carry；若将其抹除会丢失被 loop-carry 的 TaskId，并触发
*scalar yield to array carry* 的 `INTERNAL_CHECK`。因此退出时 codegen 会保留底层存储
为 enclosing-scope-valid（由不在该作用域 local 集合中的标识符命名）的 array carry，
仅回退作用域内局部的那些。

**跨作用域张量与 `manual_scope`。** `manual_scope` 是一个*调度*区域，而非存储/取值
作用域：它所触及的张量会透明地流向 `SIMPLER_SCOPE(MANUAL) { ... }` 块*之后*的 task。
因此块后读取者所命名的任何标识符都不能是 manual scope 内的局部 C++ 标识符——否则它会
在右花括号处失效，读取者的 `add_input(...)` 将引用一个超出作用域的名字（`.cpp` 随即
无法通过 C++ 编译，issue #1697）。两种机制保证这一点，二者都以名字是否*在外层作用域
有效*（在块之前保留，或为已提升的块内缓冲——即非作用域局部）为判据：

- **输出重映射（remap）。** 一个由调用方分配、且别名为外层作用域源的 kernel/submit
  输出，*不*单独生成 `const ChipTensor&` 声明——其 emit 名被重映射到源，于是所有引用
  （块内与块后）都直接解析到外层名字。这正是 `tensor.assemble` 已采用的策略；由于该
  输出与其源是同一物理张量（原地写），共享名字恰好正确。phi/循环 carry 的重赋值被排除
  ——它重新绑定的是外层 `if`/循环所拥有的左值。

- **分配提升（allocation hoisting）。** 在块*内部*创建的缓冲（`pl.create_tensor`
  → `alloc_tensors`）只是存储预留、没有调度依赖，因此其声明被提升到外层作用域。codegen
  会缓冲每个 `SIMPLER_SCOPE(MANUAL)` 块体，并把提升后的 `alloc_tensors` 声明刷写到块头
  之前。该批次按构造即在外层作用域有效（形状引用了作用域局部值的 create 会被排除并保持
  原位）。

二者结合后，无论张量在块之前还是块内部创建、并在块后被读取，都会解析到外层作用域中唯一的
`const ChipTensor& buf = ...;`——块后 task 只需 `add_input(buf)`，不再产生任何按 SSA 版本
的别名。

**跨 AUTO 作用域的 Tensor carry。** 显式 `pl.scope()` 可能在外层循环的 yield
之前结束。特别是，当动态 block 数可能为零时，`LegalizeSpmdLaunches` 会为 launch
引入 Tensor phi；若这些 phi 声明在 AUTO 块内，后续 yield 就会引用已关闭的 C++
作用域中的名字。codegen 对 AUTO 和 MANUAL 块体都进行缓冲：对于直接声明在块体中、
且初始化值在外层作用域有效的 Tensor carry/phi，将其连同初始化一起提升到外层。
在原块体层级复制这些已提升的句柄时，复用外层名字；嵌套循环中的复制仍保留快照语义。
分支赋值和 task 提交保持原位，AUTO 缓冲区分配也仍留在原调度作用域内。

对于连续嵌套的 AUTO 作用域，若初始化值不可变且在每层作用域外均可见，描述符可跨多层提升。
提升遇到循环或分支边界、MANUAL 作用域或作用域局部初始化值时停止。
SSA 拷贝折叠仍以原始作用域体层级为准，从而保留嵌套快照语义。
两种 scope 中，外层不可变 Tensor 的拷贝均复用已有名字，包括单次循环简化后留下的别名。

**将使用检查与名称查询分离。** `ValidateValueUse(value, use_span)` 是编排代码生成中
Tensor 操作数的统一检查接口，用于表达式读取、task 参数、张量操作、派发谓词、循环初始化
及循环回写。它通过 `emit_name_map_` 解析已有 SSA 别名，拒绝使用已关闭 AUTO 作用域
拥有的名字，并报告使用位置。检查复用作用域已有的局部名字集合；已提升的名字会在作用域
关闭前移出集合，因此仍可使用。若后续 task 需要缓冲区，应在外层作用域分配，或把消费者
留在分配所在的作用域中。

描述符拷贝及分支、循环 yield 还会记录分配来源依赖边。作用域关闭时，代码生成器将其分配
标记为失效，并把该状态传播给依赖的描述符。从 AUTO 作用域提升的描述符及其别名会检查
该状态，防止已提升的描述符隐藏已回收的缓冲区。每种标记的传播只遍历每个值和依赖边一次。
MANUAL 分配批次归属于实际发出分配的外层作用域；现有 MANUAL carry 行为保持不变。

来源边关联具体的值，而不是可变的 C++ 名字。循环 carry 的入口值和出口值分别记录，
因此 yield 新缓冲区不会反过来改变此前的快照。确定只执行一次的循环没有回边；
多次或次数未知的循环将出口连接到下一次入口，并重新检查受回边影响的循环体读取。
零次循环只返回初始化值，次数未知时也保留这条零次执行路径。
分支 yield 仍将各条路径的可能来源合并到分支结果。

Yield 回写只检查目标名字的词法作用域，不读取其旧存储；分配生命周期检查应用于
yield 的源值及后续读取。

`GetVarName()`、`TryGetVarName()` 和名称预留不执行该检查。新 SSA 定义可以复用
已关闭局部变量的源代码名字并获得唯一 C++ 名字，不会被误判为读取旧变量。

### `pl.parallel` TaskId iter_arg 的 array carry

承载 TaskId 配套的 `pl.parallel(N)` ForStmt 被降级为**大小为 N 的数组 carry**，
而不是"last-write wins"的标量。pass 在 IR 中保留 iter_arg 为
`Scalar[TASK_ID]`；codegen 识别这一形态（Parallel + TaskId iter_arg）后：

1. 在 iter_arg 声明处分配定长数组：`TaskId arr[N];`，初始化时
   广播标量 init（init 为标量时）或按槽位拷贝（init 本身是数组时——
   例如 case1 内层 `pl.parallel` 的 init 来自外层 `pl.range` 的数组 carry）。
2. 每个 parallel iter 体内把新产生的 task id 写入一个槽位：
   `arr[(loop_var - start) / step] = <task_id>;`。当 `start == 0 && step == 1`
   （常见形式）时，槽位表达式被 peephole 化简为 `arr[loop_var]`。
3. 对每个 `deps_` 引用该 iter_arg 的下游消费者 `Submit`，把 N 个带守卫
   的槽位填入该 task 的 dep 栈数组，每个槽位一条：

   ```cpp
   for each k in [0..N):
       if (arr[k].is_valid()) { params_deps[params_deps_count++] = arr[k]; }
   ```

`pl.range`（Sequential）循环，若其 yield 是内层 `pl.parallel` array carry
的 rv，会继承同一个 N：它自身的 iter_arg 也成为大小 N 的数组 carry，
外层 yield 时按槽位拷贝。这种结构上的传播就是 case1（外层 SEQ × 内层 PARALLEL）
等拓扑中"多 iter fence 语义"的来源。

### Phase-fence dummy barrier

`DeriveCallDirections` 之后，`ExpandManualPhaseFence` pass 可能压缩有收益且稳定的完整数组
manual dependency：它把选中的 consumer `Submit` 从 `deps_=[tids]` 改写为
`deps_=[barrier_tid]`。该 pass 会插入一个带标记的 `system.task_dummy`
call；这个 dummy call 自己的 `manual_dep_edges` attr 仍然引用原始 TaskId 数组
（这是该 attr 唯一被允许的 op-call 载体——普通跨函数 `Call` 永不携带它）。Orchestration
codegen 会把带标记的 call 降低为 `rt_submit_dummy_task(...)`，随后对被改写的 consumer
继续使用普通标量 dependency lowering。

**空 deps 与带 deps 的 dummy 区别。** 带 deps 的 dummy 会在 `if (deps_count > 0)`
运行时守卫下提交：它的每条 dep 都在 per-edge `is_valid()` 守卫下追加，运行时可能
全部解析为 invalid sentinel（即什么都不 fence）。而静态空 deps 的 dummy——只能来自
用户手写的 `pl.system.task_dummy(deps=[])`，因为 `ExpandManualPhaseFence` 从不插入
空 barrier——则**无条件**提交。没有前驱的 barrier 依然是一个立即就绪的真实 task，
其有效 id 必须加入每个 consumer 的 fanin；没有前驱既不影响它的提交，也不影响它到
后继的边，因此若用 `deps_count > 0` 守卫它就会被静态消除，从而悄悄丢掉这些边。

这会保留 phase boundary，同时避免重复 all-to-all fanout：

```text
tids[N] -> dummy barrier -> consumers[M]
```

如果形状、安全性或收益不够明确，则继续走原有直接 `Submit::deps_` lowering 路径。
尤其在 `manual_scope` 中，用户显式写出的 deps 是权威约束：如果 `pl.parallel`
body 读取 `deps=[tids]`，随后又更新 `tids[branch]`，这表示 same-carrier
dependency chain，而不是可在 loop 前压缩的 snapshot source。若用户需要
layer-parallel snapshot 语义，应写入单独的 `tids_next` carrier，并通过
loop-carried `init_values` / `pl.yield_` 在 parallel body 之后传回。这里不写成
普通的 `tids = tids_next`，因为当前 codegen 路径暂不支持 `ArrayType` 的普通
`AssignStmt`。

**codegen 入口检查的约束（带用户友好 CHECK 消息）：**

- `pl.parallel` 的 trip count 必须是 Python 字面量（编译期常量）。
  动态 trip count 在 codegen 时被拒绝，提示 "statically-known trip count"。

dep 栈数组按精确依赖数定长（对数组 carry 为 `N` 个槽），不再对 trip count
超过 16 设上限——runtime 原语 `CoreTaskArgs::set_dependencies(ptr, count)` 同样
没有上限。

### 示例

源 DSL（case1 形态）：

```python
with pl.manual_scope():
    prev_tid = None
    for phase in pl.range(N_PHASES):
        for branch in pl.parallel(N_BRANCHES):
            row = (phase * N_BRANCHES + branch) * TILE_M
            out, prev_tid = pl.submit(self.kernel_stripe, data, row, 1.0, out, deps=[prev_tid])
```

生成 C++（骨架）：

```cpp
SIMPLER_SCOPE(ScopeMode::MANUAL) {
    TaskId out__rv_v2__tid[N_BRANCHES];                    // 外层 rv = 数组
    for (int64_t i = 0; i < N_BRANCHES; ++i)
        out__rv_v2__tid[i] = TaskId::invalid();            // 广播 None 种子
    for (int64_t phase = 0; phase < N_PHASES; phase += 1) {
        TaskId out__rv_v4__tid[N_BRANCHES];                // 内层 rv = 数组
        for (int64_t i = 0; i < N_BRANCHES; ++i)
            out__rv_v4__tid[i] = out__rv_v2__tid[i];           // 按槽位拷贝
        for (int64_t branch = 0; branch < N_BRANCHES; branch += 1) {
            int64_t row = ...;
            CoreTaskArgs params_t0; /* ... */
            TaskId params_t0_deps[N_BRANCHES];             // 按数组 carry N 定长
            uint32_t params_t0_deps_count = 0;
            for (int64_t k = 0; k < N_BRANCHES; ++k) {         // 多依赖 fanout
                if (out__rv_v2__tid[k].is_valid())
                    params_t0_deps[params_t0_deps_count++] = out__rv_v2__tid[k];
            }
            params_t0.set_dependencies(params_t0_deps, params_t0_deps_count);
            TaskOutputTensors task_0_outs = rt_submit_aiv_task(0, params_t0);
            TaskId out__ssa_v5__tid = task_0_outs.task_id();
            out__rv_v4__tid[branch] = out__ssa_v5__tid;        // 槽位 yield
        }
        for (int64_t i = 0; i < N_BRANCHES; ++i)
            out__rv_v2__tid[i] = out__rv_v4__tid[i];           // 外层 yield (拷贝)
    }
}
```

phase `N+1` 中的每个 task 都会等待 phase `N` 的**全部** `N_BRANCHES` 个 task。

## 参见

- [PTO 代码生成](00-pto_codegen.md) — PTO 后端的 MLIR 生成
- [Pass 管理器](../passes/00-pass_manager.md) — 代码生成前应用的 IR 优化 Pass
- [Python syntax: 手工依赖原语](../language/02-manual_dependencies.md#手工依赖原语) — 表层语法及语义

## Kernel 注册

代码身份与运行时 tensor signature 分离，参见 [DeduplicateOutlinedKernels](../passes/12-deduplicate_outlined_kernels.md#代码与注册身份).
