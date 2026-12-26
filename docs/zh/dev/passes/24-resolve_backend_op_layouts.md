# ResolveBackendOpLayouts Pass

本 Pass 修复逐元素运算的操作数、显式 Vec 布局转换和非分形 Vec 写回。它在 `InferTileMemorySpace` 之后、`ExpandMixedKernel` 之前运行，结束时恢复 `NormalizedStmtStructure`。

## 概述

当前后端通过 `Backend::GetLayoutContract(call, assigned_result)` 声明输入和结果的布局。`tile.store` 根据目标张量确定所需的布局。连续 ND 矩阵要求 Vec tile 按行存放，DN 矩阵要求按列存放，两者均使用 `slayout=none_box`。

`tile.transpose_view` 交换轴和布局，保留原始字节顺序。以按序填入连续整数的 `[16, 32]` ND 输入为例，转置后的 `[32, 16]` DN 视图首行为 `[0, 32, 64, ...]`。用 `TMOV` 将相同字节复制到行优先缓冲区会得到 `[0, 1, 2, ...]`。

**前置要求**：

- 在 `FlattenTileNdTo2D` 之后运行（假定 tile op 已为 2-D）。
- 函数必须是 `InCore`；Orchestration / Group 函数被跳过。
- Pass 通过 `PassContext::TryGetBackend()` 获取后端。没有 Pass 上下文时，改为查询 `BackendConfig`。若没有可用的后端，函数保持不变。

**何时使用**：作为 `Default` tile-PTO pipeline 的一部分，在改变 layout 的若干 Pass（`FlattenTileNdTo2D`、`InferTileMemorySpace`）之后、`ExpandMixedKernel` 之前运行。Pass manager 已经把它放在了正确的位置。

## API

| C++ | Python | 层级 |
| --- | ------ | ---- |
| `pass::ResolveBackendOpLayouts()` | `passes.resolve_backend_op_layouts()` | Function 级 |

**Python 用法**：

```python
from pypto.pypto_core import passes

repair = passes.resolve_backend_op_layouts()
program = repair(program)
```

## 算法

本 Pass 先统计每个 SSA 结果的使用情况，再改写赋值语句和求值语句中的调用。对于非分形 Vec 矩阵，组合一次零拷贝视图和一次物理转置即可在保持逻辑形状的同时转换布局。`tile.transpose` 的源必须按行存放。

| 所需转换 | 操作顺序 |
| -------- | -------- |
| DN → ND | 先用 `tile.transpose_view` 得到同一缓冲区的行优先视图，再执行 `tile.transpose` |
| ND → DN | 先执行 `tile.transpose`，再用 `tile.transpose_view` 恢复逻辑轴顺序 |
| 线性运算的列向量 `[N, 1]` | 先 reshape 成 `[1, N]`，若运算保持形状再将结果 reshape 回去 |
| 其他布局约束，包括分形 tile | 沿用已有的 `tile.move` 路径 |

由于 `FlattenTileNdTo2D` 已执行，本 Pass 为每次物理转置创建与输入形状一致的临时缓冲区。视图同时交换有效范围和物理形状。显式调用 `tile.move` 在 Vec 内转换 ND/DN 布局时也采用同一转换方式。结果变量及其使用处采用新 tile 的描述信息，包括物理转置后的填充模式。

当输出声明了 `pl.MemRef` 时，物理转置直接写入指定的槽位，后续转置视图和类型重解释视图共享该存储。普通 `[N, 1]` 目标张量隐式使用 DN 描述符，因此已经按 DN 存放的 INT64 或 UINT64 列向量可以直接写回。

同一次调用中的重复操作数共享一次转换。若修复后的结果没有显式分配存储，且只用于写回，则 ND 写回直接读取行优先的结果，DN 写回仍使用原布局。

在同一基本块中，若 `tile.exp`、`tile.sqrt` 或 `tile.abs` 的结果未显式绑定存储且只被一个要求 ND 的只读操作数使用，就可以复用 ND 中间结果。复用时必须保持数据类型、物理形状和有效范围不变。中间允许有独立的加载、创建 tile 或设置有效形状的操作。额外的使用、显式分配、写入、工作区操作数或控制流边界都会阻止复用。未绑定存储且形状匹配的 ND 搬移也可以复用该结果。对 ND 矩阵执行 `transpose_view → exp → sqrt → abs` 时，只需在 `exp` 前物理转置一次，写回 DN 时才需要第二次转置。

对于 FIFO 消费者，视图在物理转置读取前始终引用弹出的槽位。`SplitVectorKernel` 在空回放分支中保留握手并跳过物理转置。

在 A5 上，`FP8E4M3FN` 和 `FP8E5M2` 通过 `INT8` 视图和 `INT8` 临时 tile 执行转置，再将结果视为原始 FP8 类型。
前后两个视图都复用底层存储，只需一次 `TTRANS` 即可保留所有原始比特，无需数值转换。

元素位宽小于 64 位，且物理形状只有一行或一列时，可直接写回任一非分形布局。矩阵布局转换支持未打包的 8、16 和 32 位元素。后端在前端验证阶段推迟判断可修复的布局冲突，在发射 `pto.tstore` 前拒绝仍有冲突的写回。

## 示例

（改编自 `tests/ut/ir/transforms/test_resolve_backend_op_layouts_pass.py::test_rewrites_column_vector_add_through_row_major_reshape`，启用 Ascend910 后端）

**Before**：

```python
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def repro(
        self,
        data: pl.Tensor[[16, 256], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
    ) -> pl.Tensor[[16, 1], pl.FP32]:
        acc_0: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
            [16, 1], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
        )
        acc_1: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.muls(acc_0, 0.0)
        chunk: pl.Tile[[16, 256], pl.FP32, pl.MemorySpace.Vec] = pl.load(data, [0, 0], [16, 256])
        tmp: pl.Tile[[16, 256], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
            [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
        )
        partial: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.row_sum(chunk, tmp)
        updated: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.add(acc_1, partial)
        stored: pl.Tensor[[16, 1], pl.FP32] = pl.store(updated, [0, 0], out)
        return stored
```

**After**：

```python
@pl.program
class After:
    @pl.function(type=pl.FunctionType.InCore)
    def repro(
        self,
        data: pl.Tensor[[16, 256], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 1], pl.FP32]],
    ) -> pl.Tensor[[16, 1], pl.FP32]:
        acc_0: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
            [16, 1], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
        )
        acc_0_rm: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(acc_0, [1, 16])
        acc_1_rm: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.muls(acc_0_rm, 0.0)
        acc_1: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(acc_1_rm, [16, 1])
        chunk: pl.Tile[[16, 256], pl.FP32, pl.MemorySpace.Vec] = pl.load(data, [0, 0], [16, 256])
        tmp: pl.Tile[[16, 256], pl.FP32, pl.MemorySpace.Vec] = pl.tile.create(
            [16, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec
        )
        partial: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.row_sum(chunk, tmp)
        acc_1_rm2: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(acc_1, [1, 16])
        partial_rm: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(partial, [1, 16])
        updated_rm: pl.Tile[[1, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.add(acc_1_rm2, partial_rm)
        updated: pl.Tile[[16, 1], pl.FP32, pl.MemorySpace.Vec] = pl.tile.reshape(updated_rm, [16, 1])
        stored: pl.Tensor[[16, 1], pl.FP32] = pl.store(updated, [0, 0], out)
        return stored
```

`tile.muls`、`tile.add` 等 elementwise PTO op 要求输入和输出均为 `row_major`。每一个被约束的 call 都会被包裹：`[16, 1]` 操作数在 call 之前 reshape 为 `[1, 16]`，call 在 row-major 形式下执行，结果再 reshape 回 `[16, 1]`，使下游代码（`tile.store`、返回类型）继续看到用户可见的形状。`tile.row_sum` 的 ND 输入已满足矩阵约束，列向量结果可以保留 DN。

## 实现

| 文件 | 角色 |
| ---- | ---- |
| `include/pypto/ir/transforms/passes.h`（`ResolveBackendOpLayouts`） | 公共 C++ 工厂 |
| `src/ir/transforms/resolve_backend_op_layouts_pass.cpp` | Mutator 与 Pass 主体 |
| `include/pypto/ir/transforms/pass_properties.h`（`kResolveBackendOpLayoutsProperties`） | Pass 属性 |
| `python/bindings/modules/passes.cpp`（`resolve_backend_op_layouts`） | Python 绑定 |
| `python/pypto/pypto_core/passes.pyi`（`resolve_backend_op_layouts`） | 类型存根 |
| `tests/ut/ir/transforms/test_resolve_backend_op_layouts_pass.py` | 向量和矩阵布局修复测试 |

### 算子布局契约

`BackendOpRegistryEntry::set_layout_contract` 接受固定契约或根据 `LayoutContext` 生成契约的函数。两种方式都提供一组候选签名。满足其中一个完整签名即可，同一签名内的约束必须全部成立。槽位用位置参数或元组结果的序号及内存空间标识。标量和未传入的可选操作数无需转换。

| 算子 | Vec 输入 | Vec 结果 |
| ---- | -------- | -------- |
| `tile.exp` | ND | ND |
| `tile.addsc` | 位置 0 的源和位置 2 的进位输入要求 ND，位置 1 是标量 | ND |
| `tile.prelu` | 两种后端均要求源、斜率和工作区为 ND | ND |
| `tile.sels` | ND 掩码和源。A2/A3 要求 ND 工作区，A5 不使用工作区 | ND |
| `tile.gather` | ND 矩阵、ND 索引。A2/A3 要求 ND 工作区，A5 不使用工作区 | ND |
| `tile.dequant` | ND 源，ND 或 DN 的缩放系数，偏移量与缩放系数布局相同 | ND |
| `tile.transpose_view` | 视图支持的任意布局 | 输入布局的转置 |
| `tile.store` | 非分形矩阵的布局由 GM 目标确定 | 无 Vec 结果 |

`ND()` 和 `DN()` 分别要求一种非分形布局。若同一槽位允许这两种布局，可写成 `OneOf{ND(), DN()}`，例如 `tile.dequant` 的缩放系数。精确匹配还检查分形大小，例如 `tile.tmov_x2zz` 要求结果使用 32 字节分形的 ZZ 布局。`SameAs` 和 `TransposeOf` 只描述槽位之间的布局关系，存储是否共享由 IR 决定。`Any` 必须给出原因。注册表在注册时校验固定签名，在查询时校验动态生成的签名。Ascend 的注册检查同时覆盖表驱动算子与自定义算子。

解析函数依据物理形状判断。物理形状为 `[16, 32]` 的矩阵即使只有一行有效，仍保留矩阵跨度。物理形状为 `[1, 32]` 的向量可在指令允许时使用任一非分形布局。

`tile.quant` 和 `tile.dequant` 要求源矩阵为 ND，缩放和偏移系数列保留原布局。`tile.gather` 独立检查索引的 ND 布局，新分配的结果采用索引的形状。掩码 gather 压缩列时保留源矩阵的有效行数。比较形式将索引和计数分别写入两个行优先的 tile。

沿最后一维执行二维 `tensor.gather` 时，编译器在展开逐行切片或计算扁平索引前处理 DN 矩阵。加载时对齐物理存储，每个 DN 操作数只转换一次，输出形状按索引的逻辑形状确定。

两种 scatter 都会原地更新 ND 目标。如果其他使用处或显式分配的存储能观察到原 DN 目标，Pass 会将结果转回 DN 并写入原目标。仅使用一次且未绑定存储的加载结果可以省去这次写回。

即使硬件不使用工作区，汇编器也可能要求特定的布局。对 A5 而言，PTOAS 0.85 要求 `tile.prelu`、`tile.rem`、`tile.rems` 和 `tile.sel` 的工作区为 ND，允许 `tile.gather`、`tile.xor`、`tile.xors` 和 `tile.sels` 使用 DN 工作区。

仅当所有签名都要求同一种非分形布局（ND 或 DN），且该要求与调用参数无关时，固定输入查询 `get_input_tile_layout(name, index)` 才返回布局顺序。对于标量、分形布局及依赖具体调用的布局，该查询返回 `None`。例如，gather 源布局取决于物理形状，索引则始终要求 ND。可在后端实例上调用 `backend.get_layout_contract(call)` 查看包含结果槽位的所有候选签名。

DN 切片以父矩阵的物理行数作为列跨度。处理 `transpose_view` 时，Pass 同时交换父矩阵的轴、切片偏移和有效范围，然后对仍在使用的窗口执行 [Vec 切片对齐检查](21-canonicalize_tile_slice.md)。以形状为 `[32, 64]` 的 FP32 父矩阵为例，偏移 `[8, 1]` 对应 160 字节，可以零拷贝。偏移 `[1, 8]` 对应 1028 字节，向量读取时需要一次 `TEXTRACT`。标量读写直接使用父矩阵坐标，后续读取可以看到中间写入的值。

单行或单列切片的跨度仍由父矩阵决定。DN 矩阵的一列在内存中连续，地址对齐时可以保留视图。即使偏移为 `[0, 0]`，一行中相邻的两个元素也相隔一个完整的列跨度。向量算子读取这一行时，编译器通过标量读写将元素收集到连续的缓冲区。父矩阵转置视图中的单列也遵循这一规则。

显式转置 DN 矩阵窗口时，使用一次 `TEXTRACT` 生成独立结果。需要保持逻辑轴顺序的布局转换则先提取窗口，再执行 `TTRANS`。向量写入要求窗口可直接寻址且地址对齐，因为写入临时副本无法更新父矩阵。

E5M2 量化按连续 32 列分组，要求在 reshape 之前把输入排成 ND。若输入已经是 ND，无需复制。

布局修复由以下函数实现。

- `PlanRepairs` 找出所有候选签名都要求 ND 的 Vec 输入和结果。
- `ConvertFlatVec` —— 组合一次视图变换和一次物理转置。
- `RepairStore` —— 使用已有的 ND 结果，或将源 tile 转换为目标布局。
- `RewriteFunction` —— 跳过非 `InCore` 函数和未配置后端的情况，再调用 mutator。

### 迁移后端扩展

使用旧布局 API 的 C++ 扩展需要修改注册代码并重新编译。将一系列 `set_input_layout` 和 `set_output_layout` 调用合并为一次 `set_layout_contract` 调用。例如，输入和输出均为 ND 的一元算子可在已有的注册条目上声明以下契约。

```cpp
using namespace pypto::backend;
const LayoutSlot input{LayoutSlot::Kind::Input, 0, pypto::ir::MemorySpace::Vec};
const LayoutSlot output{LayoutSlot::Kind::Output, 0, pypto::ir::MemorySpace::Vec};
entry.set_layout_contract(LayoutContract{{{input, ND()}, {output, ND()}}});
```

将 `GetTileLayoutSpec(name)` 替换为 `GetLayoutContract(call, assigned_result)`，查询本次调用可用的签名。只有查询固定输入顺序时才使用 `GetInputTileLayout(name, index)`。Python 的 `get_input_tile_layout` 返回 `None` 并不表示任意布局都合法。例如，A5 的 `tile.cast` 只在特定的紧凑 FP4 转换中接受 DN。请用实际操作数构造的调用查询 `get_layout_contract(call)`。

## Pass 属性

| 属性 | 取值 |
| ---- | ---- |
| Required | SSAForm、IncoreTileOps、SplitIncoreOrch、TileOps2D |
| Produced | SSAForm、IncoreTileOps、SplitIncoreOrch、TileOps2D、NormalizedStmtStructure |
| Invalidated | — |

每次修复都会把原本一条语句的 op 包裹成多条 `tile.reshape` 赋值，临时破坏了规范化的语句结构。为了让 `NormalizedStmtStructure` 在本 pass 前后均保持成立，`ResolveBackendOpLayouts` 在返回前会对自己的输出再调用一次 `NormalizeStmtStructure`，因此该属性被作为 **Produced** 而不是 **Invalidated**。

## 设计取舍

| 决策 | 理由 |
| ---- | ---- |
| 通过 `GetLayoutContract` 查询后端 | 简单算子和自定义算子都在注册时声明约束，Pass 使用同一个接口查询两种后端。 |
| 对 `[N, 1]` 向量优先使用 `tile.reshape` | `[N, 1]` col-major 与 `[1, N]` row-major 的扁平内存布局相同；reshape 成本更低，也保留了既有的向量修复行为。 |
| 在拆分向量分支前转换非分形 Vec 矩阵 | 内存规划器能为转置分配临时缓冲区，空回放分支可以跳过物理转置。 |
| 未配置后端时直接 bypass | 大量测试在未选择后端的情况下构造 IR；no-op fast path 让这些测试仍然通过，避免无意义的改写。 |
| 跳过非 `InCore` 函数 | Layout 约束作用于每个核内的 elementwise 执行；Orchestration、Group 函数仅承载对低层 kernel 的调用，没有需要修复的内容。 |
