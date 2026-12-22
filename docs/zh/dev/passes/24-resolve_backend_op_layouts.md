# ResolveBackendOpLayouts Pass

本 Pass 修复逐元素运算的操作数、显式 Vec 布局转换和非分形 Vec 写回。它在 `InferTileMemorySpace` 之后、`ExpandMixedKernel` 之前运行，结束时恢复 `NormalizedStmtStructure`。

## 概述

逐元素运算通过 `Backend::GetTileLayoutSpec` 声明输入和输出布局。`tile.store` 根据目标张量确定所需的布局。连续 ND 矩阵要求 Vec tile 按行存放，DN 矩阵要求按列存放，两者均使用 `slayout=none_box`。

`tile.transpose_view` 交换轴和布局，保留原始字节顺序。以按序填入连续整数的 `[16, 32]` ND 输入为例，转置后的 `[32, 16]` DN 视图首行为 `[0, 32, 64, ...]`。用 `TMOV` 将相同字节复制到行优先缓冲区会得到 `[0, 1, 2, ...]`。

**前置要求**：

- 在 `FlattenTileNdTo2D` 之后运行（假定 tile op 已为 2-D）。
- 函数必须是 `InCore`；Orchestration / Group 函数被跳过。
- 必须通过 `BackendConfig::Set(...)` 配置后端，否则本 Pass 为 no-op。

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

同一基本块内相邻的 `tile.exp`、`tile.sqrt` 和 `tile.abs` 赋值语句也可以复用 ND 结果。前后两个算子的输入和输出都必须要求行优先。中间结果必须是仅使用一次且未显式分配存储的非分形 Vec 矩阵。复用的 ND 结果必须保持相同的数据类型、形状和有效范围。例如，对 ND 矩阵执行 `transpose_view → exp → sqrt → abs` 时，只需在 `exp` 前物理转置一次，写回 DN 时才需要第二次转置。若相邻的 `tile.move` 请求形状和有效范围相同且未绑定存储的 ND 矩阵，也可以直接复用这一结果。这样 `gather(abs(x), dim=-1, index=idx)` 就可以省去转回 DN 再转为 ND 的两次转换。中间结果有其他用途、两条赋值之间有其他语句或跨越控制流边界时，保留该处的布局转换。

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

`tile.muls`、`tile.add` 等 elementwise PTO op 要求输入和输出均为 `row_major`。每一个被约束的 call 都会被包裹：`[16, 1]` 操作数在 call 之前 reshape 为 `[1, 16]`，call 在 row-major 形式下执行，结果再 reshape 回 `[16, 1]`，使下游代码（`tile.store`、返回类型）继续看到用户可见的形状。`tile.row_sum` 不带约束，其输入和输出保持原样。

## 实现

| 文件 | 角色 |
| ---- | ---- |
| `include/pypto/ir/transforms/passes.h`（`ResolveBackendOpLayouts`） | 公共 C++ 工厂 |
| `src/ir/transforms/resolve_backend_op_layouts_pass.cpp` | Mutator 与 Pass 主体 |
| `include/pypto/ir/transforms/pass_properties.h`（`kResolveBackendOpLayoutsProperties`） | Pass 属性 |
| `python/bindings/modules/passes.cpp`（`resolve_backend_op_layouts`） | Python 绑定 |
| `python/pypto/pypto_core/passes.pyi`（`resolve_backend_op_layouts`） | 类型存根 |
| `tests/ut/ir/transforms/test_resolve_backend_op_layouts_pass.py` | 向量和矩阵布局修复测试 |

Layout 约束通过 `BackendOpRegistryEntry::set_input_layout` / `set_output_layout` 在 `src/backend/ascend/pto_ops_elementwise.cpp` 中按 op 注册（如 `RowMajorOps()` 列表中的 row-major elementwise op、`tile.cast`、`tile.rsqrt`、`tile.cmps`、`tile.sort32`、`tile.mscatter` 等）。

`CheckSimpleOpLayoutClassified` 要求 `kSimpleOps` 中的每个条目恰好对应一种布局规则。`set_row_major_matrix()` 只约束非分形 Vec 矩阵，保留广播系数和归约结果的轴方向。

`tile.quant` 和 `tile.dequant` 要求源矩阵为 ND，缩放和偏移系数列保留原布局。`tile.gather` 独立检查索引的 ND 布局，新分配的结果采用索引的形状。掩码 gather 压缩列时保留源矩阵的有效行数。比较形式将索引和计数分别写入两个行优先的 tile。

沿最后一维执行二维 `tensor.gather` 时，编译器在展开逐行切片或计算扁平索引前处理 DN 矩阵。加载时对齐物理存储，每个 DN 操作数只转换一次，输出形状按索引的逻辑形状确定。

两种 scatter 都会原地更新 ND 目标。如果其他使用处或显式分配的存储能观察到原 DN 目标，Pass 会将结果转回 DN 并写入原目标。仅使用一次且未绑定存储的加载结果可以省去这次写回。

简单算子表使用以下分类。

| 集合 | 含义 | 示例 |
| ---- | ---- | ---- |
| `RowMajorOps()` | PTOAS 下降时把所有操作数与结果当作一段连续元素线性遍历，因此 `col_major` 操作数必须先被修复 | `tile.add`、`tile.minimums`、`tile.neg`、`tile.xors` |
| `RowMajorMatrixOps()` | 当第一个操作数或结果是非分形 Vec 矩阵时，要求该矩阵按行存放 | `tile.row_expand_sub`、`tile.row_sum`、`tile.gather` |
| `LayoutAwareOps()` | 下降过程自身读取操作数布局 | `tile.matmul`、`tile.fillpad` |

归类以算子**族**为单位：一个算子与它的标量 / 进位变体寻址方式相同，所以 `tile.maximum`、`tile.maximums`、`tile.minimum`、`tile.minimums` 同属一个集合。正是因为把一个族拆开，`col_major` 载体才会未经修复直达 `pto.tmins`，并在除首行外的每一行静默算出错误结果。

Pass 源文件中的关键 helper：

- `NeedsInputRepair` / `NeedsOutputRepair` —— 检测受约束的 `row_major` 槽位中当前 tile layout 不是 row-major 的情况。
- `ConvertFlatVec` —— 组合一次视图变换和一次物理转置。
- `RepairStore` —— 使用已有的 ND 结果，或将源 tile 转换为目标布局。
- `RewriteFunction` —— 跳过非 `InCore` 函数和未配置后端的情况，再调用 mutator。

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
| 通过 `Backend::GetTileLayoutSpec` 获取 layout 要求，而不是在 Pass 中硬编码 op 列表 | 各后端在自己的 codegen 注册旁边声明约束。Pass 保持后端无关（参见 `pass-context-config.md`）；新增被约束的 op 只需要一次 `set_input_layout` 调用，不必改 Pass。 |
| 对 `[N, 1]` 向量优先使用 `tile.reshape` | `[N, 1]` col-major 与 `[1, N]` row-major 的扁平内存布局相同；reshape 成本更低，也保留了既有的向量修复行为。 |
| 在拆分向量分支前转换非分形 Vec 矩阵 | 内存规划器能为转置分配临时缓冲区，空回放分支可以跳过物理转置。 |
| 未配置后端时直接 bypass | 大量测试在未选择后端的情况下构造 IR；no-op fast path 让这些测试仍然通过，避免无意义的改写。 |
| 跳过非 `InCore` 函数 | Layout 约束作用于每个核内的 elementwise 执行；Orchestration、Group 函数仅承载对低层 kernel 的调用，没有需要修复的内容。 |
