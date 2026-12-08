# 算子系统

> **旧 Python 接口示例：** 本页为兼容现有用法保留 `platform=` 调用，
> 这些调用会发出 `DeprecationWarning`；新代码应使用 `backend_type` 和
> `execution_mode`。参见[目标映射](../08-entry-points.md#迁移旧-platform-示例)。

类型 (Type) 安全的算子定义，支持自动类型推导，按模块化分类组织（TensorOp、TileOp、SyncOp、CrossCoreOp）。

## 算子分类

| 分类 | 类型 | 用途 | 文件位置 |
| ---- | ---- | ---- | -------- |
| **TensorOp** | TensorType | 支持广播的 N 维张量 (Tensor) 操作 | `src/ir/op/tensor_ops/` |
| **TileOp** | TileType | 硬件优化的 Tile 操作 | `src/ir/op/tile_ops/` |
| **BufferOp** | BufferType, VoidType | 内部显式存储与目标写入 | `src/ir/op/buffer_ops/` |
| **SyncOp** | UnknownType（屏障）；ScalarType（task / 启动形状查询） | 流水线屏障、同步、TaskId 与 SPMD 启动形状查询 | `src/ir/op/sync_ops/` |
| **CrossCoreOp** | UnknownType/TileType | AIC↔AIV 跨核通信 | `src/ir/op/sync_ops/cross_core.cpp` |
| **PrefetchOp** | 不透明句柄 (opaque handle) | GM→L2 异步预取 | `src/ir/op/prefetch/prefetch_async.cpp` |
| **DistributedOp** | GM 张量和不透明句柄 | [PUT 和 GET 的显式完成](../distributed_ops.md) | `src/ir/op/distributed/` |

**主要特性**：流式 API、自动类型推导、kwargs 元数据、NumPy 风格广播、类型提升、动态维度（`kDynamicDim`）

内部 Buffer 阶段的 GM 与加法算子不提供公开 DSL 包装：

| 算子 | 位置操作数 | 结果 |
| ---- | ---------- | ---- |
| `buffer.load` | GM tensor、offsets tuple、valid extents tuple、目标 buffer | Void |
| `buffer.store` | 源 buffer、offsets tuple、valid extents tuple、GM tensor | Void |
| `buffer.add` | lhs buffer、rhs buffer、目标 buffer | Void |
| `buffer.copy` | 源 buffer、目标 buffer（Vec 到 Vec，或 Mat 到 Left/Right） | Void |
| `buffer.extract` | 源 buffer、行偏移、列偏移、目标 buffer | Void |
| `buffer.matmul` | Left buffer、Right buffer、Acc 目标 | Void |
| `buffer.matmul_acc` | Left buffer、Right buffer、被读写的 Acc buffer | Void |
| `buffer.cast` | FP16/FP32 源、目的地；显式舍入/饱和属性 | Void |
| `buffer.cmp`、`buffer.cmps` | FP32 源、Tile/标量比较操作数、打包 UINT8 目的地 | Void |
| `buffer.sel`、`buffer.sels` | 打包谓词、值操作数、显式 scratch、目的地 | Void |
| `buffer.gather` | 源、INT32 索引、显式 INT32 工作空间、目的地 | Void |
| `buffer.scatter` | 源、INT32 索引、完整有效的目的地（索引写入前清零） | Void |
| `buffer.row_max`、`buffer.row_sum` | FP32 矩阵、显式 scratch、列向量目的地 | Void |
| `buffer.row_expand_sub`、`buffer.row_expand_div` | FP32 矩阵、列向量、矩阵目的地 | Void |
| `buffer.col_sum/max/min/prod` | FP32 矩阵、单行目的地 | Void |
| `buffer.col_expand_add/sub/mul/div/max/min` | FP32 矩阵、单行载体、矩阵目的地 | Void |

这些算子分别声明数据/元数据效应。形状、dtype、valid 状态和别名要求见
[Buffer 契约](02-types.md#buffer-算子契约)。

内部 `buffer.get_block_idx`、`buffer.get_block_num` 和 `buffer.get_subblock_idx`
是无参数的 Buffer 阶段查询，返回 INDEX 标量（`BufferResultBehavior.Value`），没有执行期内存访问。
它们读取既有运行时传入的 SPMD kernel 参数，由对应 Tile 查询转换产生，不提供公开 DSL 接口。

### 类型化 Buffer 逐元素配方

有关支持的算子、数据类型约束和原生指令，请参阅[类型化 Buffer 逐元素配方](05-tensor-tile-ops.md#typed-buffer-elementwise-recipes)。

## 类型系统

```cpp
// Dynamic dimensions (pypto/core/common.h)
constexpr int64_t kDynamicDim = -1;
auto dynamic_dim = make_int(kDynamicDim);
```

| 类型 | 维度 | 用途 | 内存 |
| ---- | ---- | ---- | ---- |
| **TensorType** | N 维 | 通用张量、函数参数/返回值 | DDR（可选 MemRef） |
| **TileType** | N 维 | 统一缓冲区中的硬件优化 Tile | 统一缓冲区（可选 MemRef） |
| **ScalarType** | 0 维 | 标量值 | 寄存器 |
| **UnknownType** | 无 | 无返回值（同步操作） | 无 |

## REGISTER_OP 流式 API

| 方法 | 用途 | 示例 |
| ---- | ---- | ---- |
| `set_op_category(str)` | 算子分类 | `.set_op_category("TensorOp")` |
| `set_description(str)` | 人类可读描述 | `.set_description("Element-wise add")` |
| `add_argument(name, desc)` | 位置 Expr 参数 | `.add_argument("lhs", "Left tensor")` |
| `no_argument()` | 无参数（同步操作） | `.no_argument()` |
| `set_attr<T>(name)` | Kwarg 模式（T: bool, int, DataType 等） | `.set_attr<bool>("a_trans")` |
| `f_deduce_type(fn)` | 类型推导函数 | `.f_deduce_type(DeduceAddType)` |
| `set_core_affinity(a)` | 算子在哪个核上执行（**放置**） | `.set_core_affinity(core_affinity::CoreAffinity::VECTOR)` |
| `set_no_duplicate()` | 算子不得在第二个核上运行（**复制**） | `.set_no_duplicate()` |
| `set_arg_effect(i, e)` | 算子对第 `i` 个参数缓冲区做了什么 | `.set_arg_effect(2, ArgEffect::Write)` |
| `set_arg_effect(i, fn)` | 同上，但由 kwarg 决定 | `.set_arg_effect(2, [](const auto& kw) { ... })` |
| `no_arg_writes()` | 已分类：不通过任何参数写入 | `.no_arg_writes()` |
| `set_write_channel(c)` | 算子写入所走的硬件通路 | `.set_write_channel(WriteChannel::Dma)` |
| `set_output_arity(N)` | 产生的值的个数；`N > 1` 表示结果是 `TupleType`——参见[多输出算子](09-multi_output_ops.md) | `.set_output_arity(2)` |
| `set_tuple_result_alias(result, arg)` | 指定返回已有目标张量的元组元素 | `.set_tuple_result_alias(0, 0)` |
| `set_workspace_arg(i)` | 第 `i` 个参数是编译器提供的暂存空间，而非结果 | `.set_workspace_arg(2)` |

### 参数效应（Argument effects）

参数访问声明、写通道及核放置/复制契约见[算子效应](10-operator-effects.md)。
Buffer 阶段效应见 [Buffer 契约](02-types.md#buffer-算子契约)。

**类型推导签名：**

```cpp
std::function<TypePtr(const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs)>
```

## C++ 注册示例

### 简单逐元素算子

```cpp
// src/ir/op/tensor_ops/elementwise.cpp
REGISTER_OP("tensor.add")
    .set_op_category("TensorOp")
    .add_argument("lhs", "Left tensor")
    .add_argument("rhs", "Right tensor")
    .f_deduce_type([](const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
      CHECK(args.size() == 2);
      auto t1 = std::dynamic_pointer_cast<const TensorType>(args[0]->GetType());
      auto t2 = std::dynamic_pointer_cast<const TensorType>(args[1]->GetType());
      auto dtype = PromoteDataTypes(t1->dtype_, t2->dtype_);
      auto shape = BroadcastShapes(t1->shape_, t2->shape_);
      return std::make_shared<TensorType>(shape.shape, *dtype);
    });
```

### 带 Kwargs 的算子

```cpp
// src/ir/op/tensor_ops/matmul.cpp
TypePtr DeduceMatMul(const std::vector<ExprPtr>& args,
                     const std::vector<std::pair<std::string, std::any>>& kwargs) {
  auto lhs = std::dynamic_pointer_cast<const TensorType>(args[0]->GetType());
  auto rhs = std::dynamic_pointer_cast<const TensorType>(args[1]->GetType());

  auto get = [&](const std::string& k, bool d) {
    for (const auto& [name, val] : kwargs)
      if (name == k) return std::any_cast<bool>(val);
    return d;
  };

  DataType dtype = [&]() {
    for (const auto& [k, v] : kwargs)
      if (k == "out_dtype") return static_cast<DataType>(std::any_cast<int>(v));
    return *PromoteDataTypes(lhs->dtype_, rhs->dtype_);
  }();

  bool a_t = get("a_trans", false), b_t = get("b_trans", false);
  ExprPtr m = a_t ? lhs->shape_[1] : lhs->shape_[0];
  ExprPtr n = b_t ? rhs->shape_[0] : rhs->shape_[1];
  return std::make_shared<TensorType>(std::vector<ExprPtr>{m, n}, dtype);
}

REGISTER_OP("tensor.matmul")
    .set_op_category("TensorOp")
    .add_argument("lhs", "Left matrix")
    .add_argument("rhs", "Right matrix")
    .set_attr<DataType>("out_dtype")
    .set_attr<bool>("a_trans")
    .set_attr<bool>("b_trans")
    .f_deduce_type(DeduceMatMul);
```

对于两个普通二维 tensor，`tensor.matmul` 保留物理输出 shape `[lhs M, rhs N]`，并推导
`valid_shape=[lhs valid M, rhs valid N]`。两者采用 `a_trans`/`b_trans` 指定的相同轴映射。
输入省略有效形状时使用完整 shape；全有效结果仍规范化为无 view 的类型。有效 M/N 可以是
符号表达式，推导会保留表达式。输出拥有新存储，不继承输入的 stride、布局或 padding 元数据。

例如物理 `[32,128]`、有效 `[17,128]` 与物理 `[128,32]`、有效 `[128,24]` 相乘，得到
物理 `[32,32]`、有效 `[17,24]`，可以直接 assemble 到 `[17,24]` 目标，无需
`pl.set_validshape`。这只是元数据推导，不新增 padding、清零或 K padding 硬件支持。
一维、batched、distributed-window 和 `tensor.matmul_acc` 的类型推导保持不变。

对于上述二维 tensor 形式以及 `tile.matmul`，物理装箱后的 K 维必须一致。PTO 从 lhs 的有效 K 推导收缩范围，
因此该范围可以小于 rhs 的有效 K，但必须被后者包含。`tile.matmul_acc` 同样要求物理
M/N/K 装箱严格兼容，同时允许累加器的有效 M/N 矩形以及 rhs 的有效 K 包含 PTO 根据
lhs M/K 与 rhs N 实际计算的较小矩形。

#### Cube 操作数类型配对（operand dtype pairs）

Cube 能相乘的元素类型是一张硬件表，而不是“两边必须相同”的对称规则：
`backend::kCubeOperandPairs`（`include/pypto/backend/common/cube_operand_types.h`）
即 PyPTO 对 PTOAS `verifyMatmulTypeTriple` 与 pto-isa `npu/a5/TMatmul.hpp` 的复刻。

| lhs x rhs | 累加器 | A2/A3 | A5 | 算子族 |
| --------- | ------ | ----- | -- | ------ |
| INT8 x INT8 | INT32 | 支持 | 支持 | matmul、gemv |
| FP16 x FP16 | FP32 | 支持 | 支持 | matmul、gemv |
| BF16 x BF16 | FP32 | 支持 | 支持 | matmul、gemv |
| FP32 x FP32 | FP32 | 支持 | 支持 | matmul、gemv |
| FP8E4M3FN x FP8E4M3FN | FP32 | 不支持 | 支持 | matmul、gemv、mx |
| FP8E4M3FN x FP8E5M2 | FP32 | 不支持 | 支持 | matmul、gemv、mx |
| FP8E5M2 x FP8E4M3FN | FP32 | 不支持 | 支持 | matmul、gemv、mx |
| FP8E5M2 x FP8E5M2 | FP32 | 不支持 | 支持 | matmul、gemv、mx |
| HF8 x HF8 | FP32 | 不支持 | 支持 | matmul、gemv |

因此在 Ascend950 上，`tile.matmul`、`tile.matmul_acc`、`tile.matmul_bias`、
`tile.batch_matmul*`、`tensor.matmul` 与 `tensor.matmul_acc` 接受**两种顺序的
FP8 混合操作数**；累加器、`matmul_acc` 的输入以及 `matmul_bias` 的 bias 仍为 FP32。
`tf32_mode` 仍只支持 FP32，因此 FP8 操作数对会拒绝该参数。

普通 GEMV 族——`tile.gemv`、`tile.gemv_acc`、`tile.gemv_bias`——是该矩阵乘的
`M == 1` 特化，并共用同一张表：`pto.tgemv`、`pto.tgemv.acc` 与 `pto.tgemv.bias`
的元素类型都经由同一个 `verifyMatmulTypeTriple` 校验，其 a5 TileLib 模板也使用
矩阵乘的 `MATMUL_*_DTYPES` 签名列表。因此 FP8 与 HF8 配对在这里同样可用，结果仍为
FP32，`gemv_acc` 的累加器与 `gemv_bias` 的 bias 也仍为 FP32。**MX** GEMV 算子是另一条
指令、另一张表，不在这些行的覆盖范围内。

与矩阵乘不同，GEMV 的 dtype 校验（`ValidateGemvInputDtypes`，
`src/ir/op/tile_ops/matmul.cpp`）是**封闭**白名单：GEMV 从未有过
“两边 dtype 相同”这一历史兜底分支，因此表外配对在类型推导阶段就被拒绝，不会下达到 PTOAS。
该校验把配对**逐条手写**，而不是去查 `FindCubeOperandPair`；同一文件中的
`static_assert`（`HandWrittenGemvListMatchesCubeTable`）会在编译期双向校验手写列表与
`kGemv` 行一致，并一并比对累加器 dtype。

这条断言并非锦上添花。五行 FP8 / HF8 上的 `gemv` 族位还剩一个读者——codegen 的
`CheckMatmulOperandArch`：它在 `kGemv` 行里查找操作数配对，**查不到就直接返回、不做校验**。
于是“手写列表接受、但表里没有”的配对会悄悄失去“FP8 需要 a5 后端”这一拒绝，
被下发到无法完成该乘法的硬件上。因此这个漂移方向在编译期就被钉死，而不是依赖评审发现。

##### A5 GEMV：静态 valid 累加器桥接

Ascend950 上的普通 GEMV 还需要在指令处**重新标注累加器类型**，这与操作数 dtype 无关。
PTOAS v0.72 的 `verifyGemvTileOperandsA5` 会转调*矩阵乘*的操作数校验以复用 A5 布局规则，
从而继承了它的形状规则——“static matmul tile shapes lhs[M,K], rhs[K,N], and dst[M,N]”。
该规则比较 `getMatmulLogicalShapeVec`，而后者在类型的 valid 为动态时回退到*物理*尺寸。
PyPTO 通用的 `pto.alloc_tile` 发出的是 `v_row=?, v_col=?`，真实尺寸由单独的
`valid_row` / `valid_col` 操作数承载；而 GEMV 的结果必然是只有一个逻辑行的 16 行 FP32
Acc 箱——于是该规则用 lhs 的 1 行去比 dst 的 16 行，在任何 dtype 下都拒绝 a5 的
`pto.tgemv*`。A2/A3 不会走到这条规则：`verifyGemvTileOperandsA2A3` 使用
`verifyGemvValidShapes`，只比较 *valid* 行。

因此 `EmitStaticValidGemvAccView`（`src/backend/ascend/pto_ops_elementwise.cpp`）
仅在 a5 上发出一个零拷贝的 `pto.treshape`，其*结果类型*携带累加器的静态 valid 尺寸——
与 `pto.tquant.mx` 所用的桥接相同——并让 GEMV 的 `outs()`（以及 `.acc` 的 `ins()`
累加器）指向该视图。累加器自身的分配与下游的 `pto.tstore` 保持不变，A2/A3 发出的指令
逐字节不变。

有两种情况刻意不做桥接：

| 情况 | 原因 |
| ---- | ---- |
| 累加器的 valid 尺寸不是编译期常量 | 没有可用的静态类型；该由 PTOAS 报告，而不是由代码生成臆造常量 |
| 累加器的 valid N 小于其物理 N | 静态的 dst N 会触发该规则的 `rhs logical N == dst logical N` 子句，而 rhs 类型的 valid 仍是动态的，该子句会读取 rhs 的*物理* N，从而引入新的不匹配。部分有效的 N 需要重新标注 GEMV 的每个操作数，而不只是累加器 |

GEMV lhs 的物理 K 取决于操作数 dtype：Mat 到 Left 的提取（`TExtractToAVector`，
pto-isa `npu/a5/TExtractCommon.hpp`）要求 `Cols % (512 / sizeof(dtype)) == 0`，
即一个完整的 512 字节 K 块——1 字节操作数为 K = 512，2 字节为 256，4 字节为 128。

该契约分两层实现，因为合法集合取决于编译目标，而类型推导看不到目标：类型推导
（`ValidateMatmulOperandDataTypes`，`src/ir/op/type_inference.cpp`）接受表中的配对
**或**两边 dtype 相同的配对——后者保留历史上“lhs 与 rhs 相同”的契约，使那些
PTOAS 本来就会拒绝的类型仍像以前一样下达到后端；随后矩阵乘代码生成
（`CheckMatmulOperandArch`，`src/backend/ascend/pto_ops_elementwise.cpp`）在 PTOAS
之前拒绝当前目标不具备的表内配对（`a2a3` 上的 FP8 或 HF8 操作数），表外配对保持原样
交给 PTOAS。

省略 `out_dtype` 时，`tensor.matmul` 对 INT8 输入返回 INT32，对 FP8 或 HF8 输入返回
FP32。这些累加器类型支持 FIXPIPE 无缩放写回。FP16、BF16 和 FP32 输入默认保留输入类型。

1 字节操作数的物理 K 必须是 32 的倍数（Left/Right fractal 沿 K 打包 32 字节）；
有效 K 没有该限制。

对于 Ascend950 上的二维 FP32 操作数，`matmul`、`matmul_acc` 和
`tile.matmul_bias` 支持仅限关键字参数 `tf32_mode="round_even"` 或
`tf32_mode="round_away"`。两者将输入舍入为 HF32（e8m10），仍使用 FP32 累加；
中间值分别采用向偶数舍入或远离零舍入。省略该参数时保持普通 FP32 矩阵乘法。
该设置贯穿 tensor 到 tile 的降级和自动 L0 分块，仅作用于指定操作。
需要 PTOAS v0.77 或更新版本的 PTO/EmitC 路径，不支持 VPTO 降级。
其他输入类型、非二维操作数和 Ascend910 会被拒绝。
Torch 参考代码生成器会在 Tensor、Tile 和 Buffer IR 中按指定模式舍入两个乘法操作数；
偏置与累加器的值保持 FP32。

#### 条件式累加器初始化（`init_cond`）

`tile.matmul_acc`、`tile.batch_matmul_acc`、`tensor.matmul_acc` 与 `tile.gemv_acc`
接受一个可选的第四操作数 `init_cond`：一个 BOOL 标量，用于逐次执行地选择累加器是被
`lhs @ rhs` **覆写**还是被累加。这就是 split-K 的 `k == 0` 惯用法，它同时省去了清零
累加器与剥离首个 K 步的需要：

```python
acc = pl.tile.create([16, N], pl.INT32, target_memory=pl.Mem.Acc)
for k0 in pl.pipeline(0, K, K_TILE, stage=2):
    ...
    acc = pl.tile.matmul_acc(acc, a_left, b_right, init_cond=(k0 == 0))
```

该谓词的适用范围与 `matmul_acc` 本身完全一致：凡是不带谓词能够累加的操作数形状，
带谓词同样能够累加。操作数 rank > 2 的 `tensor.matmul_acc` 会转换为
`tile.batch_matmul_acc`，后者将 `init_cond` 原样转发给 `FlattenTileNdTo2D` 展开出的
每一个 2D `tile.matmul_acc` —— 其中每一个都是自己那条累加器行带的唯一写者，因此谓词
按行带逐一生效。（目前只有 `batch_count == 1` 能走到 codegen；更大的 batch 会在
`FlattenTileNdTo2D` 中被拒绝，原因与谓词无关 —— 逐 batch 的累加器会是一个跨步的 L0C
行窗口，而 MAD 无法寻址它。）

该谓词是位置操作数而非 registry kwarg，因为它可能依赖循环变量，而 kwarg 只承载
编译期常量。作为操作数注册也意味着它像其他 SSA 值一样参与 use-def 链。

既然是操作数，它在 tile 层按位置打印 ——
`pl.tile.matmul_acc(acc, lhs, rhs, k0 == 0)`。有两个签名的第 4 个位置槽已被占用
（tensor 层是 `a_trans`，GEMV 是 `acc_phase`），因此 printer 对它们改用关键字形式打印，
`init_cond` 在这两个 DSL 签名中也相应地是 keyword-only。各形式重新解析后仍是同一份 IR：

`pl.tensor.matmul_acc(acc, lhs, rhs, init_cond=k0 == 0, a_trans=False, b_trans=False)`
`pl.tile.gemv_acc(acc, lhs, rhs, init_cond=k0 == 0, acc_phase=pl.AccPhase.Unspecified)`

降级方式取决于谓词是否在编译期已知：

| `init_cond` | 生成代码 |
| ----------- | -------- |
| 缺省，或字面量 `False` | `pto.tmatmul.acc ins(dst, lhs, rhs) outs(dst)` |
| 字面量 `True` | `pto.tmatmul ins(lhs, rhs) outs(dst)` |
| 运行期谓词 | `scf.if cond { pto.tmatmul } else { pto.tmatmul.acc }` |

`tile.gemv_acc` 走同一个 emitter，只是把指令换成 `pto.tgemv.acc` / `pto.tgemv` ——
GEMV 就是 M 为 1 的 matmul，跑在同一个 cube MAD 上，因此携带同一个 `cmatrixInit`
位。其 `acc_phase` 属性会附着在实际生成的那一条指令上。

ISA 将该语义承载为 MAD 指令 Xt 寄存器的第 63 位（`cmatrixInit`），因此硬件本身
无需分支；分支的来源是 `pto.tmatmul` 与 `pto.tmatmul.acc` 是两个独立算子、且不带
init 操作数。由于 `matmul_acc` 是原地操作（`set_output_reuses_input(0)`），两个分
支写入同一缓冲区，`scf.if` 不产生返回值 —— Acc tile 上不会生成 phi。

字面量谓词一律是 `ConstBool`，无论是用户写的 `init_cond=True`/`False`，还是由 pass
判定得到的 —— 例如 [`LowerPipelineLoops`](../passes/33-lower_pipeline_loops.md)
复制 K-loop 后生成的 `ko == 0`。emitter 同样接受 BOOL 类型的 `ConstInt`，即直接通过
绑定构建 IR 时的写法。两者都会直接选定一个分支；若 emitter 两者都不折叠，每个 K
block 都会发出双倍 MAD。

因此该折叠取决于 trip count，并非普遍成立：在 `16x512x64` 下流水循环被完全消除，
最终 PTO 中没有 `scf.if`；而在 `16x2048x64` 下主循环保留，副本索引为 `ko` 与
`ko + 256`。[`Simplify`](../passes/06-simplify.md#操作数中的可证明比较) 依据循环的静态
范围判定副本 1 的谓词（`ko == -256`）恒为假，并将其折叠为 `ConstBool`；副本 0 的
`ko == 0` 是真正的运行期测试（它负责初始化累加器），因此恰好保留一个 `scf.if`。

编译器自己也使用它所推荐的写法：`AutoTileMatmulL0` 对普通 `tile.matmul` 的 K-loop
直接*生成*带谓词的形式，因此 `tile.create` 种子、循环携带值与循环的 `return_var`
在构造上共用同一块 L0C buffer。`tile.matmul_bias` 没有 `init_cond` 操作数，无法使用
带谓词的循环体；因此改为把它的第一个 K block *提到循环之外*（head-peel）：该 block
恰好只加一次 bias 并铸造出累加器，其余 block 统一累加进去。这样无需谓词也能得到同样
的单 buffer 链，因此该 pass 不再生成任何累加器 phi。

一项限制，以显式诊断而非静默丢弃的方式处理：

- **拒绝 `batch_count > 1`**。这与谓词无关 —— 该形状在不带谓词时同样失败。
  `FlattenTileNdTo2D` 会为每个 batch 取一份累加器的 `tile.slice`，而多 block
  列 L0C tile 的行窗口是跨步的，MAD 无法寻址（pto-isa#253）。只要 batch 维之积
  为 1，rank > 2 就是允许的 —— 这正是 grouped GEMM 的情形（`[1, N, K]` 权重）。
  若确实需要多个 batch，请改为在 batch 维上循环。

超尺寸的*带谓词* `tile.matmul_acc` 与无谓词形式一样会被做 K 切分：调用方的谓词与
所生成循环自身的 `ko == 0` 做与运算，而剥离出的尾块保持无谓词的 3 操作数形式
（它永远不是第一个 K block）。

累加形式的 M/N 切分只在*循环*层可用，且两种写法一视同仁：由
`tile.create([M, N])`、split-K `pl.pipeline` 与单个 2D store 组成的三元组会在其
K-loop 之外被切分，无论其中的归约是 peel 写法
（`if ko == 0: matmul else: matmul_acc`）还是谓词写法
（`matmul_acc(acc, lhs, rhs, ko == 0)`）。不属于该形态时 —— 独立的超尺寸
`tile.matmul_acc`（累加器由调用方持有），或 `init_cond` 不是对循环归纳变量首块判定的
带谓词调用 —— 切分累加器不受支持，该 pass 会以 `PH-AT-006` 性能提示明确说明。

在 tile 层，`tile.batch_matmul` 为 `TileType` 操作数提供批量语义。它接受 rank >= 2 的
tile，广播前导批量维度，并保持与 `tile.matmul` 相同的纯操作数接口风格。如果批量操作数
需要转置语义，可以通过两种等价方式表达：在输入上显式使用 `tile.transpose(...)`，或在
自然 `tile.load` 上叠加零拷贝 `tile.transpose_view(...)`。在后续降级到 2D `tile.matmul`
时，这两种写法都会被统一识别为操作数转置语义。

`tile.batch_matmul_acc(acc, lhs, rhs)` 是批量路径上的累加版本：`acc = acc + lhs @ rhs`，
遵循与 `tile.batch_matmul` 一致的 rank>=2 + batch 广播规则。acc 的 batch 形状必须与
lhs/rhs 广播后的 batch 形状完全一致；matmul 的 (M, N) 必须与 acc 的末两维一致；K 维必须
与 lhs/rhs 内层匹配。累加器的内部 dtype 默认为浮点 → FP32、整型 → INT32（与
`tile.matmul_acc` 对齐）。在 conversion 阶段，`ConvertTensorToTileOps` 会把
`tensor.matmul` / `tensor.matmul_acc` 在任一操作数 rank > 2 时分派到该批量路径；后续由
`FlattenTileNdTo2D` 将其展开为逐 batch 的 2D 操作。

### 逐行整数量化

`pl.quant(src, scale, offset=None)` 和 `pl.dequant(src, scale, offset)` 均接受 Tensor 或 Tile，Tensor 系数为形状 `[rows, 1]` 的 FP32 列。Tile 反量化还支持更宽的无分形系数 tile，并读取第 0 列。Tensor 系数的物理行数须为编译时已知的正整数，有效行数可以动态指定。在 Ascend950 上，量化将 `src * scale` 舍入并饱和至 INT8；提供偏移时将 `src * scale + offset` 舍入并饱和至 UINT8，中点舍入到偶数。在 Ascend910 和 Ascend950 上，反量化接受有符号 INT8 或 INT16，计算 `(float(src) - offset) * scale`。Tensor 形式降为现有 Tile 算子并保留源有效区域。Ascend950 上的物理 Tile 宽度须覆盖按 64 列发起的整向量读取。

### MX block-scale matmul（Ascend950）

MX 使用独立的 `LeftScale` / `RightScale` 内存空间与 `FP8E8M0` scale
dtype。PyPTO 在 Ascend950 上通过 `matmul_mx` 算子族支持 host-prequant MXFP8 和原生打包 MXFP4。
`InsertMxScaleAddr`（在 `InferTileMemorySpace` 之后）在操作数内存空间解析完成后插入内部 `tile.tget_scale_addr` 绑定。

| IR / DSL | 说明 |
| -------- | ---- |
| `tile.load` 读取 `pl.Tensor[..., pl.MX_A_ZZ \| pl.MX_B_NN]` | 源 TensorLayout 携带 MX scale GM layout。dtype 为 FP8E8M0，且不支持 strided source。公开 `pl.load` 在省略 target 时默认为 `Mat`；原始 IR 必须携带 `target_memory=Mat`。 |
| `tile.move(..., target_memory=LeftScale/RightScale)` | Mat→Scale move；硬件 layout 固定为左侧 row/row/32、右侧 col/col/32，源 Mat tile 与 layout override 必须完全匹配。 |
| `tile.create(..., target_memory=LeftScale/RightScale)` | 不支持；应先把 MX scale 数据加载到 Mat，再 move 到 scale 内存。 |
| `tile.matmul_mx` / `pl.tile.matmul_mx` | `Left, LeftScale, Right, RightScale → Acc`；两侧 FP8 操作数各自支持 FP8E4M3FN 或 FP8E5M2。打包 FP4 的两侧可分别选用任一格式，FP4/FP8 混合需显式 cast。FP4 shape 使用载体单位，推导沿连续轴展开为逻辑 M/K/N。FP8E8M0 scale 为 `[M, K/32]` / `[K/32, N]`，FP32 Acc 为 `[M, N]`；两侧 scale 必须为不同 tile。物理逻辑维度按 16/64/16 对齐（当前 FP4 实现要求 N 按 64 对齐），并满足分块 tile 对齐。valid K 必须是 64 的倍数，且在当前 scale 绑定契约下等于物理 K。有效 M/N 无须对齐。常量维执行数值检查。原生 FP4 依赖 PTOAS #1700，见 [FP4](../fp4.md)。 |
| `tensor.matmul_mx` | 静态二维 FP8 数据（两侧可独立选择 E4M3FN 或 E5M2）或打包 FP4 数据，支持两种 FP4 格式混合。ND FP4 形状 `[M,K/2]` / `[K,N/2]`，DN 为 `[M/2,K]` / `[K/2,N]`；缩放和 FP32 `[M,N]` 输出按逻辑维度计。物理逻辑 M/K/N 对齐为 16/64/16（FP4 搬运路径为 32/64/64）；FP8 右侧数据和 scale 按需将物理 N 补齐到 32。先直接加载到 Mat，再搬运至 Left/Right。 |
| `tile.matmul_mx_acc` / `pl.matmul_mx_acc` | `Acc, Left, LeftScale, Right, RightScale → Acc`；通过 `set_output_reuses_input(0)` 原地执行；accumulator 的 physical/valid M、N 必须与 matmul 输出一致。 |
| `tile.matmul_mx_bias` / `pl.matmul_mx_bias` | `Left, LeftScale, Right, RightScale, Bias → Acc`；bias 为 `[1, N]` FP32。 |
| `tile.gemv_mx`、`tile.gemv_mx_acc`、`tile.gemv_mx_bias` | A5 MX GEMV。左侧物理行数和有效行数均为 1。支持 FP8E4M3FN / FP8E5M2 配对以及打包 FP4 配对。Mat 到 Left 的行向量以 512 字节为单位搬运。FP4 沿 K 打包，K/N 必须全有效。两侧使用不同的 FP8E8M0 scale tile，形状为 `[1, valid_K/32]` 和 `[valid_K/32, physical_N]`。从 GM 载入行主序左侧 scale 时使用 `MX_A_ND`。FP32 Acc 有 16 个物理行和 1 个有效行。累加复用输入 Acc，bias 为 FP32 `[1,N]`。 |
| `tile.tget_scale_addr` | 编译器生成的 A5 绑定，接受 `LeftScale↔Left` 或 `RightScale↔Right`；对 `dst_scale` 原地 DPS。用户只编写 `matmul_mx` 算子族。 |
| `tile.bind_scale_addr` | 从已解析的 MX payload 派生地址，创建空的 scale 句柄。 |
| `tile.extract_into` | 将 Mat 窗口写入已绑定的 MX scale 或连续、全有效的 L0 数据目标，返回该目标的 SSA 别名。 |

规范样例：`M=128,K=64,N=64`，进入算子的 A/B 均为 `FP8E4M3FN`，scale=`FP8E8M0`（`[128,2]` / `[2,64]`），
GM scale layout `mx_a_zz` / `mx_b_nn`（host ZZ/NN pack）。FP8 对齐要求为 M↑16、K↑64、N↑16。

相同逻辑 M/K/N 下，原生 FP4 的 ND Tensor 数据形状为 `[128,32]` / `[64,32]`；
scale 和 FP32 `[128,64]` 输出保留逻辑维度。两侧数据可分别选择 E2M1x2 或 E1M2x2，
无需转换为 FP8。Tensor 路径要求 M↑32、K↑64、N↑64。若组合 FP4 与 FP8 操作数，
则需先将 FP4 操作数显式转换为 FP8。

MX tensor subview 是当前遗留限制。由于硬件路径无法表达 subview base
offset，`tensor.slice`、`tensor.reshape`、`tensor.transpose`、
`tensor.reinterpret_view` 以及普通的 MX `tensor.view` 均拒绝 MX-layout source。
唯一例外是 packed ND backing 与 `MX_A_ZZ` / `MX_B_NN` 之间、元素总数不变的
FP8E8M0 shaped alias（用于 GM 分核暂存）。在完整的 scale layout contract 实现前，
`pld.tile.remote_load` 也拒绝 MX layout。`tensor.gather_row` / `tile.gather_row`
同样拒绝 MX source。

打包 FP4 Tensor/Tile 的 shape、`valid_shape`、步长和偏移均按字节载体计数。
Torch E2M1 x2 张量与显式标注的 UINT8 载体在 JIT 和编译后调用中保留这些维度，
不进行单位换算。

A5 对满足描述符条件的 E2M1→E4M3 使用直接转换；其他打包 FP4→FP8 转换经
BF16/FP32 桥接。它仅对数据操作数进行数值转换，因此缩放因子不变。
原生 FP4 Tensor 和 Tile 矩阵乘保持两侧打包格式。
`pl.quant_mx` 可将 FP16/BF16/FP32 源量化为 MXFP8，将 FP16/BF16 源量化为 E2M1 MXFP4。
在 A5 上，`dtype=pl.FP8E5M2` 对 A/B 两种输入方向均使用 OCP 缩放。
tensor `pl.quant_mx` 的完整有效 scale 返回值保留 GM 中的 `MX_A_ZZ` 或 `MX_B_NN` 布局。
完整 buffer 的 packed scale store 会自动合法化为不改变字节的单行 ND backing view。
暂不支持部分 packed scale store，也可显式将完整 scale tile reshape 为单行 backing view 后写回。
FP4 结果需通过受支持的 Mat 和 Left/Right 放置路径供 tile 矩阵乘使用。量化对齐与内存规划器要求见 [FP4](../fp4.md)。

`pl.tile.quant_mx_raw(..., group_axis=1, canonical_axis1=True)` 支持物理列数大于有效列数的
FP32 源 tile。有效行数至少为 2，有效列数须为 32 的倍数。UINT8 指数 tile 的有效形状为
`[valid_rows, valid_cols/32]`，行步长按 32 字节对齐。两个 FP32 工作区均需连续存储有效元素，
可使用无列填充的对齐多行，或对齐的单行。省略该参数时，指数仍采用 `[1, valid_rows*valid_cols/32]` 扁平形状。

#### MX / Ascend950：Ascend C 规格要求

依据 [asc_mmad_mx 规格](https://asc.gitcode.com/api/SIMD-API/c_api/cube_compute/mmad_compute/asc_mmad_mx.html)，硬件维度按逻辑元素数计算，而不是 FP4 打包后的载体字节数。

- 指令 M/N 使用有效维度，仅存储空间的 M/N 向上补齐至 16 的倍数。指令 K 须按 64 对齐。K 存在尾块时，A/B 补齐区域置零，以补齐后的 K 作为有效 K，scale 覆盖全部 K/32 个分组。
- 指令字段范围为 0 至 4095，零值对应硬件空操作。PyPTO 要求非空有效区域（1–4095，K 为 64 的倍数）；符号有效维度也须满足该契约。
- FP8 的 L0A/L0B 数据分形分别为 16×32 / 32×16，FP4 为 16×64 / 64×16；FP32 Acc 为 16×16，E8M0 scale 为 16×2 / 2×16。当前 PyPTO FP4 更严格的搬运约束并非硬件的 M/N 对齐要求。
- FP8 A/B 地址按 1024 字节对齐，FP4 按 512 字节对齐；Acc 按 1024、Bias 按 64 字节对齐。scale 地址为对应数据字节地址除以 16。L0A/L0B 各 64 KiB、各自 scale buffer 各 4 KiB、L0C 256 KiB、Bias 4 KiB。这些是内存分配和放置要求，而非 shape 推导检查。

FP8 B 侧转置搬运的粒度受 [asc_copy_l12l0b](https://asc.gitcode.com/api/SIMD-API/c_api/cube_datamove/cube_compute_load/asc_copy_l12l0b_2d_arch_3510.html) 约束，比 MX 指令本身更严格。Tensor 路径保留所需的 32 列物理 padding；Tile 路径在兼容搬运布局下可使用 16 列存储。

Tensor 降级依据生产和消费指令的布局确定 FP8 RHS 的存储形状。平坦 FP8 Vec tile
的物理行跨度必须是 32 字节的倍数，因此 cast 和 transpose 在 MX 桥接前会为输入和
输出使用合法的分配形状。连续 GM 数据的 reshape 直接按新视图加载；片上 row-major
且具有完整字节对的 reshape 重新排列原始字节到补齐后的行跨度。同逻辑形状的 reshape
保留底层存储。GM 句柄保持原始描述符，共享值的向量与矩阵消费者采用独立的加载或合法
视图，互不继承存储行跨度。Transpose 同时交换有效范围，逐元素操作统一输入的补齐
形状而不扩大逻辑结果。B 与 scale 共享物理 N，有效 N 保持原逻辑范围。

#### MX / Ascend950：pto-isa 约束

| 约束 | 要点 |
| ---- | ---- |
| 独立 scale buffer | Cube **不**把 scale 折进 Left/Right data；`TileType::ScaleLeft` / `ScaleRight`（L0A/L0B sidecar）↔ PyPTO `LeftScale` / `RightScale` |
| payload | scale 为 FP8E8M0；两侧操作数可各选 FP8E4M3FN 或 FP8E5M2，也可各选一种打包 FP4 格式（E2M1/E1M2）。FP4/FP8 混合需先显式转换。K 和 scale 组数使用逻辑数值维度，scale fractal 为 32。 |
| layout | `mx_a_zz` → row-major ZZ；`mx_b_nn` → col-major NN；`TLoadMxCube*`（AZZ2ZZ 等） |
| `TMov` `CommonCheckMX` | 允许 `uint8_t` Mat → `float8_e8m0` ScaleLeft/Right；canonical：ui8 Mat reshape 再 ui8→f8 Scale |
| bind-then-fill | **先**绑定对应 Left/Right 地址再填 sidecar；level3 的 scale 分配地址为同侧 payload 字节地址右移 4 位 |
| 对齐 | 逻辑物理维度 `M%16==0`、`K%64==0`、`N%16==0`（当前 FP4 实现要求 `N%64==0`），另须满足分块载体 tile 对齐；数值检查仅作用于常量维。 |

#### MX / Ascend950：PTOAS 约束

| 约束 | 要点 |
| ---- | ---- |
| 单一 `loc=scaling` | 尚无独立 left/right_scale loc；PyPTO 两侧都降到 `loc=scaling`，EmitC 再选 ScaleLeft/Right |
| dtype 必须 `!pto.f8E8M0` | `ui8`+`scaling` 会错成 Fixpipe `TileType::Scaling`；进 Scale 前需提升为 FP8E8M0 |
| 禁止 Mat↔Scaling `treshape` | 不同 loc；reshape 留在 Mat（ui8），再 `tmov` 进 scaling |
| shape-matched Mat→Scale `tmov` | flat `[1,G]` 须先 `treshape` 到 `[M,K/32]`（或 B 侧 shape） |
| 顺序 | 含 MX Cube 的程序需要使用 PYPTO 或 DSA_RP 内存规划器。Mat→scale 的 `tmov` 和直接 `textract` 均写入已配对的 scale 地址 |
| `#pto.layout` / mx load | `mx_a_zz` / `mx_b_nn` / …；codegen 发射逻辑 rank-2 `make_tensor_view`（PTOAS v0.60 InferPTOLayout / EmitC 映射物理 pack） |
| 本阶段覆盖 | `pto.tmatmul.mx` / `.acc` / `.bias`；`pto.tquant.mx` 见 [LowerCompositeOps](../passes/15-lower_composite_ops.md) |

### 仅 Tile 的 GEMV 家族（A2/A3）

仅 tile 的 GEMV 家族逻辑形状为 `[1, N]`，但物理形状遵循 Cube 指令的对齐契约：
Acc 结果使用 16 个物理行，物理列数沿用 RHS tile（并须满足目标平台通常的
C0 对齐要求），bias 使用相同的物理列数；
各自的 `valid_shape` 仍保留逻辑 `[K, N]`、`[1, N]` 和 `[1, N]` 区域。
lhs 的物理行数和逻辑行数都必须恰好为 1。
单行 Mat load 使用 `blayout=row_major` 和 `slayout=none_box`，从而选择
PTO-ISA 的行向量提取路径。

rhs 的逻辑 K 必须覆盖 lhs 的逻辑 K。支持的 dtype 三元组为
`INT8 x INT8 -> INT32`，以及同类型 `FP16`、`BF16` 或 `FP32` 输入到
`FP32`；`gemv_acc` 的 `acc` 使用对应输出 dtype，`gemv_bias` 的 `bias`
也必须使用相同的输出 dtype，且 bias 的 valid shape 必须覆盖逻辑输出
`[1, N]`；物理 N 一致时，bias 的 valid N 可以更宽。

`tile.gemv_acc` 还接受可选的 `init_cond` 谓词 ——
见[条件式累加器初始化](#条件式累加器初始化init_cond)。`tile.gemv_bias` 没有该操作数，
与 `tile.matmul_bias` 一致：带 bias 的 GEMV 本身就铸造累加器，没有可被谓词化的初值。

Acc 的补齐契约决定了带谓词的 split-K GEMV 如何铸造该累加器。由于 `[1, N]` 结果占用
16 个物理行，`pl.tile.create([1, N], ...)` 会因物理 shape 被拒，`[16, N]` 则因 valid
shape 被拒；应按物理 shape 创建再收窄 valid 矩形：

```python
acc_raw = pl.tile.create([16, N], pl.FP32, target_memory=pl.Mem.Acc)
acc = pl.tile.set_validshape(acc_raw, 1, N)  # 随后 gemv_acc(..., init_cond=(k0 == 0))
```

在 `init_cond` 之前，这一步是由剥离的首个 K 步隐式完成的 —— 一条直线展开的
`pl.tile.gemv` 会铸造出类型正确的累加器，代价是两个分支之间的一个 phi。

### 累加器阶段（Accumulator phases，A2/A3 和 A5）

`tile.matmul`、`tile.matmul_acc`、`tile.matmul_bias`、GEMV 以及 MX GEMM/GEMV tile 算子的
`acc_phase` 可设为 `pl.AccPhase.Unspecified`（默认值）、
`pl.AccPhase.Partial` 或 `pl.AccPhase.Final`。`Unspecified` 保持现有行为；
后续仍有 K 分块时使用 `Partial`，最后一个分块使用 `Final`。Matmul DSL
入口的 `acc_phase` 仅接受关键字传参，因此
`pl.tile.matmul_acc(acc, lhs, rhs, init_cond, acc_phase=...)` 保留现有第 4 个
位置参数 `init_cond`；IR wrapper 同样保留位置参数 `span`。初始化与累加
两条代码生成分支都会携带所选择的阶段。

使用 `AccPhase.Final` 时，`matmul_acc` 和 `matmul_mx_acc` 要求能够证明乘积的有效 M/N 矩形与
累加器的有效矩形相等。对较宽累加器只更新较小区域会被拒绝：它的 Final
store 会检查未更新分块，而 MAD 并未设置这些分块的 unit flag。应使用有效
区域相匹配的累加器窗口，或保持部分更新，直到整个有效区域完成最终累加。

在使用 unit flag 的路径上，最后一个累加生产者必须与
带 `st_phase=pl.STPhase.Final` 的 GM store 或整块 Acc 到 Mat 的 move（A5 还支持 `pl.tpush_to_aiv(..., split=1, dst=..., st_phase=pl.STPhase.Final)`）配对。final 生产者负责置位，final
store 负责检查并清位；普通 store 则有意保留默认的
`pl.STPhase.Unspecified` 行为。可在最终写回之前用对端 TMOV 只检查 flag。
编译时验证生产与消费两端的配对：绑定 final 生产者的结果，并在同一个直线控制流区域内存储这个
精确值。缺失或错配的配对会在代码生成前被拒绝，因为它原本会导致设备静默挂死。
在配对 store 清除 flag 之前，final 结果可经普通 SSA 别名转发，也可被带 `st_phase=pl.STPhase.Partial` 的 GM、Mat 或受支持的对端写回读取。每次 Partial 写回可写入其他输出区域并保持 flag 置位。这也避免 view 或 copy 隐藏不安全的累加器复用。同一个分支或循环体内
完整配对是受支持的；尚未排空的 final 结果跨分支、循环或 scope 边界则会被拒绝。
[`AutoTileMatmulL0`](../passes/20-auto_tile_matmul_l0.md) 保留该契约：中间 K 分块
使用 `Partial`，只有最后一个分块使用 `Final`。显式阶段不会删除其他自动插入的同步。

A5 的 `pl.tpush_to_aiv(acc, split=..., dst=mailbox)` 直写对端 Vec UB。收发两端声明相同的物理布局、类型、地址和尺寸。整块 TMOV 支持 ND、DN、NZ；用 `offset` 写目标子窗的 TINSERT 支持 ND、NZ；用 `src_offset` 读取源子窗的 TEXTRACT 写入 ND 信箱。split=0 指定单个 AIV，无缩放时 FP32 可写 FP32、FP16、BF16；TMOV 和 TINSERT 也可将 INT32 原样写回，其 NZ 信箱要求 1024 字节分块。标量或逐列控制字选择受支持的 FIXPIPE 转换。split=1 或 2 将原类型源沿行或列平分给两个 ND 或 1024 字节分块的 NZ 信箱，须关闭 ReLU。双 lane 的 TEXTRACT 传输整个源有效区，源起点必须为零。

零目标偏移的整块传输可用 `st_phase=pl.STPhase.Partial` 检查 Final 生产者并保留 unit flag。随后对同一 SSA 值执行 `st_phase=pl.STPhase.Final`，检查并清除 flag。
AIV 等待对端后，在寄存器作用域读取连续接收视图之前调用 `pl.tile.mark_remote_written(view)`；仅将该视图的有效区间标记为已初始化，不标记整个底层分配，也不生成指令。由作者负责地址一致性与事件握手。

存储检查遵循注册的原地操作与视图关系，包括 Final 更新之前创建的别名，以及
直线代码中的 tuple 转发和嵌套 tuple 投影。分支选择保留可能来源，同时保留
各个源累加器的独立身份。如果 tuple 在分支汇合、循环携带或不透明返回值处
无法确定来源，且可能包含 Acc 存储（包括尚未确定的内存空间），使用 Final
协议的函数会被拒绝。应将其中的 tile 拆成独立别名或 tile 循环参数。已知为
非 Acc 的 tile tuple、纯标量 tuple 和不使用该协议的函数不受影响。存储分析
仅在遇到 Final 生产者时建立；没有匹配生产者的 Final store 始终会被检查。

## Python 用法

```python
from pypto.pypto_core import DataType, ir
from pypto.ir import op

span = ir.Span.unknown()
dim4, dim8 = ir.ConstInt(4, DataType.INT32, span), ir.ConstInt(8, DataType.INT32, span)

# Create tensors
tensor_a = ir.Var("a", ir.TensorType([dim4, dim8], DataType.FP32), span)
tensor_b = ir.Var("b", ir.TensorType([dim8], DataType.FP32), span)

# Simple operators
result = op.tensor.add(tensor_a, tensor_b)  # Broadcasting: [4,8] + [8] → [4,8]

# Operators with kwargs
dim64, dim128 = ir.ConstInt(64, DataType.INT32, span), ir.ConstInt(128, DataType.INT32, span)
a = ir.Var("a", ir.TensorType([dim64, dim128], DataType.FP16), span)
b = ir.Var("b", ir.TensorType([dim128, dim64], DataType.FP16), span)
matmul = op.tensor.matmul(a, b, out_dtype=DataType.FP32, a_trans=True)

# Query registry
assert ir.is_op_registered("tensor.add")
op_instance = ir.get_op("tensor.add")
```

## Kwargs（关键字参数）

Call 表达式 (Expression) 将 Expr 参数与元数据参数通过 kwargs 分离。

### Kwargs vs Args vs 属性 (Property)

| - | **Args** | **Kwargs** | **Op 属性** |
| - | -------- | ---------- | ----------- |
| **类型** | `ExprPtr` | `std::any` | 类型擦除 |
| **作用域** | 每次调用 | 每次调用 | 全局 |
| **用途** | 张量、维度、偏移 | `out_dtype`、标志、模式 | 设备、分类 |
| **访问方式** | `call.args_` | `call.kwargs_` | `op.get_attr()` |

### C++ - 读取 Kwargs

```cpp
TypePtr DeduceCastType(const std::vector<ExprPtr>& args,
                       const std::vector<std::pair<std::string, std::any>>& kwargs) {
  auto input = std::dynamic_pointer_cast<const TensorType>(args[0]->GetType());

  // `kwargs` is a vector of pairs, not a map — scan it to look a key up.
  auto find_kwarg = [&kwargs](const std::string& key) {
    return std::find_if(kwargs.begin(), kwargs.end(),
                        [&key](const auto& kv) { return kv.first == key; });
  };

  // Required kwargs — `cast` declares both `target_type` and `mode`, and codegen
  // reads `mode` unconditionally, so a missing one must fail here rather than
  // silently default to round_mode NONE.
  auto it = find_kwarg("target_type");
  CHECK(it != kwargs.end()) << "tensor.cast requires 'target_type'";
  DataType target = static_cast<DataType>(std::any_cast<int>(it->second));

  CHECK(find_kwarg("mode") != kwargs.end()) << "tensor.cast requires 'mode'";

  return std::make_shared<TensorType>(input->shape_, target);
}
```

真正可选的 kwarg（codegen 读取时带回退值，例如 `tile.log` 的 `high_precision`）应使用
`Call::GetKwarg<T>(key, default_value)` 读取，而不是 `CHECK`——参见 `include/pypto/ir/expr.h`。

### Python - 使用 Kwargs

```python
result = op.tensor.matmul(a, b, out_dtype=DataType.FP32, a_trans=True)
print(result.kwargs)  # {'out_dtype': 51, 'a_trans': True}
```

## 广播与类型提升

### NumPy 风格广播

维度从右向左对齐：

```text
[4, 8] + [4, 8] → [4, 8]  # Exact match
[4, 8] + [8]    → [4, 8]  # Missing left dimension = 1
[4, 1] + [8]    → [4, 8]  # Size 1 broadcasts
[1, 8] + [4, 8] → [4, 8]  # Size 1 broadcasts
[4, 8] + [5]    → Error   # 8 ≠ 5
```

### 类型提升

标准数值规则：浮点 > 整数，大尺寸 > 小尺寸，有符号 > 无符号（相同大小时）。

```text
INT32 + INT32 → INT32
INT32 + FP32  → FP32   (float precedence)
INT32 + INT64 → INT64  (larger size)
UINT32 + INT32 → INT32 (signed precedence)
```

## Tensor 与 Tile 算子

[按列 FIXPIPE 写回](05-tensor-tile-ops.md#per-column-fixpipe-writeback)、数据算子 API、扁平 gather、有效区域语义、Tile 布局与掩码模式，参见
[Tensor 与 Tile 算子](05-tensor-tile-ops.md)。

## SyncOp：同步操作

**用途**：硬件同步与屏障，以及共用 `system.` 命名空间的 TaskId 与 SPMD 启动形状查询
**类型**：屏障类为 `UnknownType`（无返回值，在 `EvalStmt` 中使用）；查询类为 `ScalarType`，会绑定一个值（`task_invalid`、`task_is_valid`、`available_cluster_count`、`available_aiv_count`）
**位置**：`src/ir/op/sync_ops/` —— `sync.cpp`（屏障）、`task.cpp`（TaskId）、`launch.cpp`（启动形状查询）
**Python API**：`from pypto.ir.op import system`

公开 Python 屏障接口为 `pl.system.barrier(*, pipe, core_type=None)`，接受
`pl.PipeType` 的全部成员。它构造下表中的无操作数 IR
算子，不新增 `system.barrier` IR 算子或 `pipe` IR 属性。每个 `system.bar_*`
算子注册一个可选字符串 kwarg `core_type`（`"aic"` / `"aiv"`），用于在
ExpandMixedKernel 拆分混合 InCore 函数时把屏障钉到单个 lane；省略则保持
SHARED，两个 kernel 中都会出现。屏障在 **`pl.pipeline` 内被拒绝** —— 它没有
操作数，流水线调度缺少 def-use 边把它固定住，可能将其排到它本该跟随的那次
搬运之前；`set_flag` / `wait_flag` 早已受同样的限制。Python IR printer 根据对应枚举成员，统一打印为
`pl.system.barrier(pipe=...)` 的写法。原有 `bar_v()`、`bar_m()`、
`bar_all()` Python 接口已移除。屏障不占用事件槽；`ALL` 为当前核
所有流水线建立顺序，不等待其他核到达。

| 操作 | 描述 | Kwargs |
| ---- | ---- | ------ |
| `system.bar_*` | 排空一条硬件流水（`pto.barrier <PIPE_*>`）。每个 `PipeType` 一个算子：`bar_mte1` MTE1（L1 → L0A/L0B）、`bar_mte2` MTE2（GM → UB 搬入）、`bar_mte3` MTE3（UB → GM 搬出）、`bar_m` 矩阵、`bar_v` 向量、`bar_s` 标量、`bar_fix` Fix（L0C 写回）、`bar_all` 当前核全部流水 | `core_type`（`"aic"` \| `"aiv"`，可选）—— 把屏障钉到混合核的单个 lane；省略则保持 SHARED，两边都有 |
| `system.fence` | 全局内存屏障（下降为 `pto.fence.barrier_all #pto.fence_scope<gm>`） | 无 |
| `system.cacheinvalid` | 使 tensor 子区域基地址所在的那一条 cache line 失效。参数：`tensor`、`shapes`（N 维）、`offsets`（N 维）。任意区域大小（包括单个元素）都下降为 `pto.partition_view` + `pto.cmo.cacheinvalid %payload_view single_cache_line : !pto.partition_tensor_view<...>`；`shapes` 不会让它遍历区域内的所有 cache line。无参数形式使全部 GM cache 失效。 | 无 |
| `system.syncall` | 跨核全员屏障（`pto::SYNCALL`）。属性 `mode` 取 `"hard"`（FFTS，无 operand）或 `"soft"`（GM 轮询，带 operand） | `core_type`（`"aiv_only"` \| `"aic_only"` \| `"mix"`）、`mode`（`"hard"` \| `"soft"`） |
| `system.sync_src` | 设置同步标志 | `set_pipe`, `wait_pipe`, `event_id` |
| `system.sync_dst` | 等待同步标志 | `set_pipe`, `wait_pipe`, `event_id` |
| `system.set_flag` / `system.wait_flag` | 显式核内流水线事件 | `src_pipe`、`dst_pipe`、静态 `event_id` 或一个动态 INDEX 操作数；可选 `core_type` |
| `system.get_buf` / `system.rls_buf` | A5 核内硬件缓冲区令牌（mode 0） | 一个值在 [0, 31] 内的静态或动态 INDEX 操作数。AIC 支持 M、FIX、MTE1、MTE2，AIV 支持 V、MTE2、MTE3。 |
| `system.task_invalid` | `TaskId::invalid()` 哨兵——TaskId carry 的 "暂无 producer" 种子 | 无 |
| `system.task_is_valid` | 测试某个 `TASK_ID` 值是否为有效（非哨兵）handle | 无；唯一位置参数是 TaskId Var |
| `system.available_cluster_count` | 本次运行的 MIX cluster（= AIC）数，由设备读回。结果为 `Scalar[INT32]` | 无 |
| `system.available_aiv_count` | 本次运行的独立 AIV 核数，由设备读回。结果为 `Scalar[INT32]` | 无 |

显式 flag 调用的结果为 `UnknownType`，并作为 `EvalStmt(Call)` 保留。
`src_pipe` 与 `dst_pipe` 必须是不同的具体 `PipeType` 值（不能是 `ALL`）。
事件形式必须恰好选择一种：`[0, 7]` 内的常量 `event_id`，或一个运行时值也须在
该范围内的 `ScalarType(INDEX)` 操作数。可选 `core_type` 是混合核放置所需的
`"aic"` / `"aiv"` IR 元数据。代码生成对应 `pto.set_flag` / `pto.wait_flag`，
动态 INDEX 操作数则生成 `_dyn` 形式。动态操作数即使被折叠为常量，仍作为操作数
生成 `_dyn` 形式；IR 打印通过 `pl._dump.call` 保留这一表示。这些调用不表示跨核同步。
`PipelineLoopValid` 验证器会在流水线调度前拒绝 `ForKind::Pipeline` 循环中的
任一操作。即使关闭可选 IR 验证，调度 pass 也会拒绝这种放置方式；普通循环可以使用显式 flag。

A5 缓冲区令牌操作返回 `UnknownType`。代码生成根据流水选择 PTOAS 端点。M、FIX、MTE1、MTE2、V、MTE3 依次对应 `TMATMUL`、`TSTORE_ACC`、`TMOV_M2L`、`TLOAD`、`TVEC`、`TSTORE_VEC`。常量生成 `pto.get_buf` / `pto.rls_buf`，其余 INDEX 操作数生成 `_dyn` 形式。[手动缓冲区令牌](../../api/system.md#a5-manual-buffer-tokens)

`system.syncall` 有两种 mode，由其 `mode` **IR 属性**选择；Python 接口则用 `pl.SyncAllMode` 成员表达（见下文）。**hard** 形态（属性 `"hard"`，默认）下沉为 FFTS 屏障，等待所选 `core_type` 的**全部**物理核到达；kernel 必须以满占用方式启动（每个物理核一个 block）**且带 `sync_start=True`**（使所有 block 同时驻留——非 sync_start 启动可能分波次派发 block 而使屏障死锁），否则屏障死锁（AICore 错误 507018）。**soft** 形态（属性 `"soft"`）轮询一段共享 GM workspace，因此可在**部分**占用下工作。`gm_workspace` 是共享、清零的 GM `INT32` tensor，至少包含 16 个元素（64 字节）。请将它作为 kernel 参数传入，使所有 block 共享同一缓冲；该缓冲必须独占一条 cache line，并在首次使用前清零。

当前 PTO-ISA 对所有 `core_type` 使用相同的 soft operand ABI：`[gm_workspace]` 从设备启动配置推导参与核数，`[gm_workspace, used_cores]` 则以 INT32 范围内的 Python 整数或 `INT32` 标量显式指定。高层 DSL 要求必须传入 `used_cores` 以明确选择：正数生成双 operand 形式，显式传入 `0` 才生成单 operand 形式。对 `mix` 而言，显式计数是 AIC 与 AIV 参与者的总数。当 runtime 的逻辑 grid 与设备启动寄存器不一致时必须传入正数；当前 PyPTO 固定的 Simpler runtime 就属于这种情况。不再需要 UB/L1 scratch tile。

两种 mode 都只保证 barrier 到达：不会等待 `TSTORE` 等前序数据指令，也不会发布或使业务数据的 cache line 失效。跨核通过 GM 交接可能跨多条 cache line 的数据时，应保守地在 barrier 前用全 GM `system.cacheinvalid()` 和 `system.fence` 显式发布 producer 的写，然后在 consumer 读之前用全 GM `system.cacheinvalid()` 使其 cache 失效。tensor-region 形式只使 view 基地址所在的那一条 cache line 失效。

`core_type` 与 `mode` 属性**在 IR 中**仍是字符串，但 Python 接口是枚举：`pl.KernelType`（`AIC` / `AIV` / `MIX`，表示算子属于展开后的哪个 kernel）与 `pl.SyncAllMode`（`HARD` / `SOFT`）。只接受枚举成员：下沉后的属性拼写是 API 的产物而非输入，传字符串抛 `TypeError`；传了不属于该算子取值域的成员抛 `ValueError`。统一的 `mode=` 关键字 API 是 **DSL** 层接口（`pl.system.syncall`）。`pypto.ir.op.system` 下的 Python IR 辅助函数则是拆开的：`syncall(core_type=...)` 构造 hard 形态，`syncall_soft(core_type, gm_workspace, used_cores=None)` 构造 soft 形态。

`system.available_cluster_count` / `system.available_aiv_count` 是 SPMD **启动形状查询**：把它作为 `pl.spmd(...)` 的 `core_num` 传入，启动宽度即按本次运行落到的设备自适应。Orchestration codegen 分别下沉为 `rt_available_cluster_count()` / `rt_available_aiv_count()`。混合（AIC+AIV）或纯 cube kernel 用 cluster 数（每个 core-group 一个 block），纯 vector kernel 用 AIV 数。这是唯一能跨设备保持满占用的启动宽度，而 hard `system.syncall` 正需要满占用；`HardSyncallOccupancy` verifier 对这类宽度不再做数量比较，并会拒绝用错核类型的查询。请把调用内联传入（`pl.spmd(pl.system.available_cluster_count())`），不要先绑定到变量名——变量名会以「定义在调用方的变量」形式落到外提出的 `Spmd` 包装函数上，IR printer 无法重新解析。源码：`src/ir/op/sync_ops/launch.cpp`。

`system.task_invalid` 返回类型为 [`ScalarType(DataType::TASK_ID)`](02-types.md#scalartype)。当 Python 字面量 `None` 出现在 TaskId 位置（`deps=[None]` 条目或 TaskId 循环 iter_arg 种子）时，它就是 `None` 在 `with pl.manual_scope():` 区域内的下沉目标。不存在 `system.task_id_of` op —— producer task id 由 `pl.submit(...)` parser construct 返回的二元组第二个元素获得，而非来自 builtin。源码：`src/ir/op/sync_ops/task.cpp`。

## CrossCoreOp：AIC↔AIV 跨核通信

**用途**：AIC (Cube) 和 AIV (Vector) 内核之间的跨核同步、数据传输和管道管理
**类型**：`UnknownType`（sync/push/init/buffer/free 操作）或 `TileType` 透传（pop 操作）
**位置**：`src/ir/op/tile_ops/cross_core.cpp`（tpush/tpop）和 `src/ir/op/sync_ops/cross_core.cpp`（sync/tfree/管道初始化/缓冲区）
**Python API**：`import pypto.language as pl`（提升的操作）或 `from pypto.ir.op import tile, system`

### 显式事件同步

| 操作 | 参数 | 描述 | Kwargs |
| ---- | ---- | ---- | ------ |
| `system.sync_set` | 0 或 1（`event_id_dyn`） | 从一种核类型发出 `pto.sync.set` | `pipe`、静态 `event_id`、可选 `ffts_mode`、可选 `core_type` |
| `system.sync_wait` | 0 或 1（`event_id_dyn`） | 在对端核类型发出 `pto.sync.wait` | `pipe`、静态 `event_id`、可选 `core_type` |
| `system.set_ffts` | 1（`workspace`） | 声明 A3 显式跨核事件所需的 FFTS 设置 | — |

在显式指定类型的 AIC/AIV kernel 中使用 `pl.system.sync_set(event_id, pipe=..., ffts_mode=...)` 和 `pl.system.sync_wait(event_id, pipe=...)`。在混合 InCore kernel 中，传入 `core_type=pl.KernelType.AIV` 或 `core_type=pl.KernelType.AIC`，以便 kernel 展开时将各事件操作保留在目标核通道上（IR 属性仍保存下沉后的 `"aiv"` / `"aic"` 拼写，那是 API 的产物，不是可接受的输入）。这里不接受 `pl.KernelType.MIX`——事件只钉一条 lane，两条都跑是通过省略 `core_type` 表达的。`system.syncall` 与事件算子最终都归入 `ClassifyCallAffinity` 的同一套 `KernelType` 分类，区别只在 IR 属性的拼写（`"aic_only"` 与 `"aic"`）。在 A3 上，每个参与同步的 AIC/AIV 函数都必须在首次显式事件操作前调用 `pl.system.set_ffts(workspace)`；`workspace` 必须是至少包含 256 个元素的一维 `INT64` 张量，并作为 PTOAS 的设置操作数。PyPTO 的常驻运行时会持续安装硬件 FFTS 控制地址，因此生成的运行时封装不会用该操作数覆盖此地址。A5 不需要该设置。`event_id` 可以是用户可用范围 0–13 内的整数，也可以是动态 `pl.Scalar[pl.INDEX]`；ID 14 和 15 为保留值。`sync_set` 的可选 `ffts_mode` 必须为 0、1 或 2。手写跨核协议的作者负责正确配对事件 ID 和 pipe。PyPTO 的常规核内自动依赖插入仍保持启用，并使用独立的 `set_flag`/`wait_flag` 机制，因此不会占用这些显式跨核事件 ID。

### 数据传输操作

| 操作 | 参数 | 描述 | Kwargs |
| ---- | ---- | ---- | ------ |
| `tile.tpush_to_aiv` | 1 (tile) | 从 Cube 推送 tile 到 Vector | `split`，可选 `id` |
| `tile.tpush_to_aiv_direct`（内部） | 3–5（Acc、dst、offset，可选 src_offset / scale） | 直接写入对端 UB。Split 1 向两个 AIV 各发送一半 FP32 行，支持分片偏移。Split 0 见[显式 AIV lane](../../api/system.md#显式-aiv-lane)。 | `split`，`st_phase`，可选 `aiv_subblockid`，FIXPIPE `pre_quant`、`pre_relu` |
| `tile.tpush_to_aic` | 1 (tile) | 从 Vector 推送 tile 到 Cube | `split`，可选 `id` |
| `tile.tpop_from_aic` | 0 | 从 Cube 管道弹出 tile（→ TileType） | `split`，可选 `id` |
| `tile.tpop_from_aiv` | 0 | 从 Vector 管道弹出 tile（→ TileType） | `split`，可选 `id` |
| `system.tfree_to_aic` | 1 (tile) | 向 Cube 生产者释放槽位 | 可选 `id` |
| `system.tfree_to_aiv` | 1 (tile) | 向 Vector 生产者释放槽位 | 可选 `id` |

### 管道初始化操作

| 操作 | 参数 | 描述 | Kwargs |
| ---- | ---- | ---- | ------ |
| `system.aic_initialize_pipe` | 2 | 在 Cube 侧初始化跨核管道（位置参数：`c2v_consumer_buf`、`v2c_consumer_buf`，i32 SSA） | `dir_mask`, `slot_size`，可选 `slot_num`，可选 `local_slot_num`，可选 `id`，可选 `c2v_dtype`，可选 `pre_relu`, `nosplit`, `acc_push_epilogue` |
| `system.aiv_initialize_pipe` | 2 | 在 Vector 侧初始化跨核管道（位置参数：`c2v_consumer_buf`、`v2c_consumer_buf`，i32 SSA） | `dir_mask`, `slot_size`，可选 `slot_num`，可选 `local_slot_num`，可选 `id`，可选 `c2v_dtype`，可选 `pre_relu`, `nosplit`, `acc_push_epilogue` |
| `system.set_quant_scalar` | 1 (FP32 标量) | Fixpipe 标量量化状态 | 可选 `id`，匹配 [Fixpipe epilogue](../passes/26-expand_mixed_kernel.md#c2v-fixpipe-契约) |
| `system.set_quant_vector` | 1 (Scaling INT64/UINT64 tile) | Fixpipe packed 向量控制字 | 可选 `id`，匹配 [Fixpipe epilogue](../passes/26-expand_mixed_kernel.md#c2v-fixpipe-契约) |

- `slot_num`（设置时必须 > 0）显式指定 GM 环形缓冲区的槽数量；省略时由 PTOAS 取默认值（单向 8，双向每方向 4）。
- `local_slot_num`（仅 a2/a3，必须 > 0 且 `<= slot_num`）显式指定本地槽数量。
- **预留/导入缓冲区大小需由用户自行设置，且与架构相关**：**a3** 为 `slot_size * local_slot_num`；**a5** 为 `slot_size * slot_num`。

对于显式 **A5 C2V 单向、不切分**管道（`dir_mask=1`、`split=0`），在**两端**初始化函数上设置
`c2v_dtype=pl.FP32`、`pl.FP16` 或 `pl.BF16`。生产者必须推送 FP32 Acc tile，消费者必须弹出
声明的载荷类型。`pre_relu=True` 在每次推送时先执行 ReLU 再转换，要求显式提供 `c2v_dtype`，
且两端配置一致。FP16/BF16 窄化采用无缩放的最近偶数舍入（RNE），不应用 `pre_quant` scale。
`slot_size` 按载荷字节数计算：`64 x 128` BF16 tile 占 16384 字节；`slot_num=2` 时预留缓冲区
为 32768 字节。最后一个消费者使用完数据后才能释放 FIFO 槽位。省略新参数时保持原有管道行为。
每个 AIC/AIV 函数内，同一个管道 `id` 只初始化一次；PTOAS 不支持在该函数中重复初始化该 `id`。
Torch 参考实现也按 `id` 隔离各管道的队列。
生产者实际执行的初始化配置会作用于后续推送，包括委托给 inline 辅助函数的推送。
当后续另一个 Group 以默认配置初始化同一个 C2V 管道 `id` 时，参考实现会恢复默认传输，
不再沿用先前的类型转换和 ReLU 配置。

### 缓冲区管理操作

| 操作 | 参数 | 描述 | Kwargs |
| ---- | ---- | ---- | ------ |
| `system.reserve_buffer` | 0 | 预留跨核通信命名缓冲区（消费者侧） | `name`, `size`, `base`* |
| `system.import_peer_buffer` | 0 | 从同组对等函数导入缓冲区（生产者侧） | `name`, `peer_func` |

\* `base` 默认为 `AUTO (-1)`，由编译器自动分配地址。

在显式 JIT Group 中，符号 `peer_func` 名称可穿过包裹 Group 成员调用的内联辅助函数解析，
也支持嵌套的内联初始化辅助函数（inline initializer）。
导入 peer 的辅助函数的每个特化（specialization）必须归属于唯一的生成后 AIC/AIV peer 对；
跨不同 peer 对共享同一个特化时会报错。不导入 peer 的辅助函数可以共享。
若符号名称或调用别名同时指向两个 peer 成员，则会报告歧义。

### DSL 示例（跨核 V2C 单向）

`dir_mask=2` 仅启用 V2C，因此 C2V 侧缓冲区实参需为未使用方向的占位（`0`、`pl.const(0, pl.INT32)`）；启用侧将 `reserve_buffer` / `import_peer_buffer` 的句柄作为第一个位置实参传入。

```python
import pypto.language as pl

@pl.program
class CrossCoreExample:
    @pl.function(type=pl.FunctionType.InCore)
    def vector_producer(self, a: pl.Tensor[[16, 16], pl.FP16]):
        peer = pl.import_peer_buffer(name="v2c_buf", peer_func="cube_consumer")
        pl.aiv_initialize_pipe(pl.const(0, pl.INT32), peer, dir_mask=2, slot_size=512)

        tile_a: pl.Tile[[16, 16], pl.FP16] = pl.load(a, [0, 0], [16, 16])
        pl.tpush_to_aic(tile_a, split=0)

    @pl.function(type=pl.FunctionType.InCore)
    def cube_consumer(self, out: pl.Tensor[[16, 16], pl.FP32]) -> pl.Tensor[[16, 16], pl.FP32]:
        buf = pl.reserve_buffer(name="v2c_buf", size=4096, base=0x1000)
        pl.aic_initialize_pipe(pl.const(0, pl.INT32), buf, dir_mask=2, slot_size=512)

        received: pl.Tile[[16, 16], pl.FP16] = pl.tpop_from_aiv(split=0)
        pl.tfree_to_aiv(received)
        result: pl.Tensor[[16, 16], pl.FP32] = pl.store(received, [0, 0], out)
        return result
```

参阅 [TPUSH/TPOP ISA 参考](../../reference/pto-isa/01-tpush_tpop.md) 和[缓冲区管理](../../reference/pto-isa/02-buffer_management.md)了解硬件细节。

## 分布式 PUT 和 GET 的完成操作

| 算子 | 返回值 |
| ---- | ------ |
| `pld.system.make_session(comm_ctx, *, engine=pld.CommEngine.URMA)` | 当前 AIV 的 session，可跨 peer 和传输方向复用 |
| `pld.tensor.get_async_event(dst, peer, src, *, engine=pld.CommEngine.URMA)` | 本地目标张量的别名与完成事件组成的二元组 |
| `pld.tile.get_async(dst, peer, src, session)` | `(dst_after, event)`，其中 `dst_after` 与本地目标张量共享存储。`dst` 可以是普通 GM 或任意通信域的窗口。使用源窗口的通信上下文创建 session。 |
| `pld.tile.put_async(dst, peer, src, session)` | `(dst_after, event)`，其中 `dst_after` 与远端目标窗口共享存储。`src` 可以是普通本地 GM 或任意通信域中本地可读的窗口。目标窗口提供 session 的通信上下文。 |
| `pld.system.wait_event(event[, session])` | 发起传输的核等待完成后获得的 BOOL 成功标志 |
| `pld.system.defer_wait_event(event[, session])` | 将事件登记到发起传输的 task，由该 task 负责完成的语句 |

## PrefetchOp：GM→L2 异步预取

一种隐藏访存延迟 (latency hiding) 的缓存提示。`async_prefetch` 通过 SDMA 异步地把一段
全局内存 (GM) 拉入 L2 缓存，期间可以并行执行不相关的计算；`wait` 阻塞直到预取完成。
预取不改变任何张量的值——同一个 kernel 加不加预取在数值上完全一致，只影响性能。

与大多数 PTO intrinsic 不同，`TPREFETCH_ASYNC` 不携带隐式的 wait-event 同步，
因此必须通过 event/session 这对句柄显式等待完成。

### 操作

| DSL | 操作数 | 结果 | PTOAS op |
| --- | ------ | ---- | -------- |
| `pl.prefetch.make_context()` | 无 | `PrefetchAsyncContextType` | `pto.make_prefetch_async_context` |
| `pl.prefetch.async_prefetch(src, ctx)` | GM Tensor、context | `AsyncEventType` | `pto.tprefetch_async` |
| `pl.prefetch.session(ctx)` | context | `AsyncSessionType` | `pto.get_prefetch_async_session` |
| `pl.prefetch.wait(evt, session)` | event、session | `BOOL` 标量 | `pto.comm.wait_async_event` |

这三个结果类型都是不透明的单例标记类型 (opaque singleton marker，无 shape、无 buffer)，
与 `CommCtxType` 属于同一族。SDMA workspace 不是程序操作数：runtime 持有它，
codegen 会向 prefetch kernel 注入隐藏指针。

### 约束

- `src` 必须是**扁平连续的逻辑一维 GM** 区域：shape 必须完全静态，且除最后一维外
  所有维度都为 `1`（`[N]`、`[1, N]`、`[1, 1, N]`）。该检查与 PTOAS 的
  `TPrefetchAsyncOp::verify()` 保持一致，因此 shape 写错会在 PyPTO IR 构造阶段就报错，
  而不是拖到 PTOAS 校验阶段。

### 使用示例

```python
@pl.program
class PrefetchExample:
    @pl.function(type=pl.FunctionType.InCore)
    def main(
        self, x: pl.Tensor[[1, 4096], pl.FP32],
        out: pl.Tensor[[1, 128], pl.FP32],
    ) -> pl.Tensor[[1, 128], pl.FP32]:
        ctx = pl.prefetch.make_context()
        evt = pl.prefetch.async_prefetch(x, ctx)     # 预热 L2，不阻塞
        session = pl.prefetch.session(ctx)
        # ... 此处的无关计算与预取重叠执行 ...
        pl.prefetch.wait(evt, session)               # 此时 x 已驻留在 L2
        tile = pl.load(x, [0, 0], [1, 128])
        return pl.store(tile, [0, 0], out)
```

**执行核**：这一族是 **AIV-only**。`TPREFETCH_ASYNC` 的 SDMA `tmpBuf` 来自
`PrefetchAsyncContext` 内部的 Vec(UB) scratch tile（pto-isa 有
`static_assert(ScratchTile::Loc == TileType::Vec)`），而 UB 位于向量核。这些算子
声明了 `CoreAffinity::VECTOR`，因此在混合 kernel 中 `ExpandMixedKernel` 会把它们留在
向量侧——既不会放到 cube 侧，也不会被复制到 cube 侧。

**Runtime 所有权与支持范围**：普通的单次执行 (one-shot execution) 会读取
生成 artifact 中的 SDMA 需求，并自动创建已启用 SDMA 的 worker。user、
orchestration 和 runtime tensor signature 中都不会出现 workspace。显式复用
L2 worker 时，需在构造时启用该能力：

```python
with ChipWorker(
    config=RunConfig(platform="a2a3", device_id=0), enable_sdma=True
):
    compiled(a, out, config=cfg)
```

当前由 runtime 提供 workspace 的执行路径仅在 onboard a2a3 上覆盖。在模拟器、
a5 或不提供 SDMA provider 的 runtime 上，启用该能力的 worker 会在 runtime
初始化时失败。PyPTO 不会分配后备 workspace，也不会把请求的 prefetch
静默降级为 no-op。onboard a2a3 ST 参见 `tests/st/runtime/ops/test_prefetch_async.py`。

## 文件组织

| 目录/文件 | 内容 |
| --------- | ---- |
| `src/ir/op/type_inference.cpp` | 共享的类型推断工具 |
| `tensor_ops/elementwise.cpp` | TensorOp: add, sub, mul, div |
| `tile_ops/matmul.cpp` | TileOp：matmul、gemv |
| `tile_ops/matmul_mx.cpp` | TileOp：matmul_mx、matmul_mx_acc、matmul_mx_bias、内部 tget_scale_addr 绑定 |
| `tile_ops/memory.cpp` | TileOp: load, store, read, get_block_idx |
| `tile_ops/elementwise.cpp` | TileOp: add, mul, div, adds, muls 等 |
| `tile_ops/reduction.cpp` | TileOp: sum（含 axis, keepdim） |
| `tile_ops/unary.cpp` | TileOp: sqrt |
| `sync_ops/sync.cpp` | SyncOp: sync_src, sync_dst, barriers |
| `sync_ops/task.cpp` | SyncOp：TaskId 哨兵与判定 |
| `sync_ops/launch.cpp` | SyncOp：SPMD 启动形状查询 |
| `sync_ops/cross_core.cpp` | CrossCoreOp: tpush, tpop, pipe init, buffers |
| `prefetch/prefetch_async.cpp` | PrefetchOp: make_context, async_prefetch, session, wait |

**优势**：

- **模块化**：自包含的算子分类
- **构建性能**：修改一个分类不会重新构建其他分类
- **可维护性**：易于定位和修改算子
- **可扩展性**：直接添加新算子

## 添加新操作

1. **选择分类文件**：`src/ir/op/tensor_ops/elementwise.cpp`、`matmul.cpp`、`reduction.cpp`，或 `src/ir/op/tile_ops/memory.cpp`、`unary.cpp`

2. **实现类型推导**：

   ```cpp
   TypePtr DeduceType(const std::vector<ExprPtr>& args,
                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
     CHECK(args.size() == 2) << "op requires 2 arguments";
     // Validate types, read kwargs, compute output type
     return result_type;
   }
   ```

3. **注册**：

   ```cpp
   REGISTER_OP("tensor.matmul")
       .set_op_category("TensorOp")
       .add_argument("lhs", "Left tensor")
       .add_argument("rhs", "Right tensor")
       .set_attr<DataType>("out_dtype")
       .f_deduce_type(DeduceType);
   ```

4. **Python 封装** (`python/pypto/ir/op/tensor_ops.py`)：

   ```python
   def matmul(lhs: Expr, rhs: Expr, out_dtype=None, a_trans=False) -> Call:
       kwargs = {}
       if out_dtype: kwargs["out_dtype"] = out_dtype.code() if isinstance(out_dtype, DataType) else out_dtype
       if a_trans: kwargs["a_trans"] = a_trans
       return _ir_core.create_op_call("tensor.matmul", [lhs, rhs], kwargs, Span.unknown())
   ```

5. **添加测试**，位于 `tests/ut/ir/`，如需要则更新 `CMakeLists.txt`

**要产生多个值？** 先读[多输出算子](09-multi_output_ops.md)——结果属于 `TupleType`，绝不放进参数列表；凡是这类算子会写、却没有声明为 workspace 的参数，注册表都会在 import 期拒绝。

## 参考

核心定义位于 `include/pypto/core/common.h` 和 `include/pypto/ir/`；注册表与类型推断实现在 `src/ir/`，算子实现按类别位于 `src/ir/op/{tensor_ops,tile_ops,sync_ops}/`。

## 寄存器操作

`reg.*` schema 使用 `RegOp` 类别、显式参数效应及寄存器区域要求。
dtype、内存、转换和归属契约见[寄存器操作](../language/06-register-operations.md)。

普通 RegOp 扩展包含 unary、整数 bitwise/shifts、vector-scalar、scalar compare、
动态 lane 选择和单 lane 归约；具体 dtype 与 mask 约束参见上述寄存器操作文档。

融合算术（`expdif`、`axpy`、`mula`、`lrelu`、`prelu`）、双结果操作
（`mull`、`addc`、`subc`、`addcs`、`subcs`、`intlv`、`dintlv`）和索引 UB
访存（`gather`、`scatter`）扩展了初始寄存器集合。双结果操作声明输出数量为二，
返回 `TupleType`；scatter 返回目标 Tile 的别名，并将参数 0 标记为写入。

`interpret_cast`、`chist`、`dhist` 和 `create_group_mask` 是单结果的纯寄存器算子。
位重解释保持总位数；直方图结果与 UINT16 累加器一致，而不是与 UINT8 源一致；
分组掩码的 lane 数由静态组几何参数确定。

## 标量 SIMT 操作

`pypto.ir.op.simt` 提供 typed 坐标查询、`lane_id`，以及对 UB Tile 或 GM Tensor
的标量 `load`/`store`。`store` 返回 `VoidType`，应放入 `EvalStmt`。
操作、launch、cache 策略及验证契约见[标量 SIMT IR](11-simt.md)。

Warp 内协作操作包括 `vote_all/any/uni`、`vote_ballot`、
`shuffle_idx/up/down/bfly` 和 `redux_add/min/max`。参见
[协作操作契约](11-simt.md#warp-内协作操作)，了解活跃 lane、支持类型和 shuffle 宽度。

原子操作 `atomic_add/sub/and/or/xor/min/max/exch/cas` 返回已初始化 GM/UB 存储的旧 INT32/FP32 值。
`syncthreads`、`threadfence` 和 `threadfence_block` 返回 void。参见
[原子与同步契约](11-simt.md#原子操作与同步)。

标量数学、字节置换、高位乘法与显式饱和/舍入转换详见
[SIMT 数学契约](11-simt.md#数学位操作与显式转换)。

接口类型限制、`lanemask_*`、`bitcast`、shuffle 窗口与无符号比较见[覆盖矩阵](../codegen/06-simt-interface-coverage.md)。

### 内部 CCU 注册

`pld.system.register_ccu(allocation, callee="symbol", chip_callee="chip") -> CcuRegistrationType`
仅供编译器使用。Ptr 必须可追溯到存活 `CommDomainScopeStmt` 中的
`alloc_window_buffer`，`callee` 必须解析为 `FunctionType.CCU` 声明，`chip_callee` 指定消费它的 CHIP callable。
注册具有可观察的资源/失败效果，DCE 保留该操作。必填 `worker` Expr attr 选定域内的
一个设备；返回该设备的本地注册，不启动 mission，消费者必须在同一 device 提交。参见 [CCU lowering](../passes/44-lower_l2_tensor_collectives.md#ccu-allgather)。
