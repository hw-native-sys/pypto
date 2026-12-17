# Passes

[加法示例](../../user/02-quickstart.md)只写了 `out[:] = pl.add(a, b)`，两个输入是怎么搬到片上的？
编译器先用一个 Pass 把 [`CORE_GROUP` 区域提取成核函数](10-outline_incore_scopes.md)，在原处留下对它的调用。
另一个 Pass [改写核内的张量加法](13-convert_tensor_to_tile_ops.md)，让核函数从 `a` 和 `b` 各读入一块数据，逐元素相加，再把结果写回 `out`。
可以[逐步对比 IR](../../user/tools/03-ir-trace.md)，看看[生成代码](../codegen/index.md)前程序还发生了哪些变化。

## 文档编号

下表是当前的 pass 文档索引。请通过 pass manager 实现
（`python/pypto/ir/pass_manager.py`）核对执行顺序，以及可选或依赖后端的 pass 的运行条件。

- `00` 用于 pass manager 概述。
- `01`–`89` 预留给流水线 pass 页面，按默认流水线的顺序排列。
  可选 pass 在对应表项和独立页面中说明。初始降级阶段的 pass 共用编号 `01`。
- `90` 及以上预留给工具 pass（utility passes）和基础设施。在多个位置运行的工具 pass
  集中记录，不为每次调用分配独立的页面编号。
- 文档编号表示阅读顺序，不是绝对执行位置；重复调用的工具 pass 和条件执行的 pass
  可能使两者不同。
- 如果某个流水线 pass 尚无独立页面，请预留其编号并在索引中注明缺口，保持后续页面编号对齐。

新增、删除或调整 pass 顺序时，请更新受影响的页面编号、本索引、pass manager 概述、
站点导航和交叉引用，并保持中英文文档同步。

## 框架

| 页面 | 内容 |
| ---- | ---- |
| [Pass、PassContext、PassPipeline 和 PassManager](00-pass_manager.md) | 带属性跟踪、插桩与策略化流水线的 pass 组织与执行框架 |

## 默认流水线

| 序号 | Pass | 作用 |
| ---- | ---- | ---- |
| 01 | [LowerGraphForRuntime](01-lower_graph_for_runtime.md) | 在内联前为 `tensormap_and_ringbuffer` 降级 Graph 函数和作用域 |
| 01 | [OutlineSimtScopes / OutlineRegScopes](01-outline_simt_scopes.md) | 在调用方 SSA 转换前将 SIMT 和寄存器作用域提取为设备 helper |
| 02 | [InlineFunctions](02-inline_functions.md) | 把 `FunctionType.Inline` 函数体展开到每个调用点 |
| 03 | [UnrollLoops](03-unroll_loops.md) | 在编译期展开 `ForKind::Unroll` 循环 |
| 04 | [CtrlFlowTransform](04-ctrl_flow_transform.md) | 把 `break` / `continue` 改写为结构化控制流 |
| 05 | [ConvertToSSA](05-convert_to_ssa.md) | 转换为 SSA 形式，含变量重命名、phi 节点与 iter_args |
| 06 | [Simplify](06-simplify.md) | 折叠算术表达式、shape 表达式与标量常量绑定 |
| 07 | [FlattenCallExpr](07-flatten_call_expr.md) | 把嵌套调用表达式拍平为三地址形式 |
| 08 | [OutlineHierarchyScopes](08-outline_hierarchy_scopes.md) | 把 Hierarchy 作用域外提为带 `level` / `role` 元数据的函数 |
| 09 | [OutlineGraphScopes](09-outline_graph_scopes.md) | 把 `pl.graph` 区域外提为 `FunctionType.Graph` 函数，使作用域形式与 `@pl.jit.graph` 汇聚 |
| 10 | [OutlineIncoreScopes](10-outline_incore_scopes.md) | 把 InCore 作用域外提为独立函数 |
| 11 | [OutlineClusterScopes](11-outline_cluster_scopes.md) | 把 Cluster 作用域外提为 Group 函数，独立 Spmd 作用域外提为 Spmd 函数 |
| 12 | [DeduplicateOutlinedKernels](12-deduplicate_outlined_kernels.md) | 合并闭合的 outlined kernel 与独占 Group 单元，保留每次调用 |
| 13 | [ConvertTensorToTileOps](13-convert_tensor_to_tile_ops.md) | 在 InCore 函数中把 tensor 算子转为 tile 算子，并更新编排层调用点 |
| 14 | [OptimizeOrchTensors](14-optimize_orch_tensors.md) | 消除编排层冗余分配并改善数据流 |
| 15 | [LowerCompositeOps](15-lower_composite_ops.md) | 把复合 tile / 分布式算子分解为基础原语 |
| 16 | [FlattenTileNdTo2D](16-flatten_tile_nd_to_2d.md) | 合并除最后一维外的所有维度，把 3D+ tile 操作拍平为 2D |
| 17 | [BlockNzTensorViews](17-block_nz_tensor_views.md) | 把逻辑 `pl.NZ` 张量改写为 pto-isa 的分块 rank-5 形式，并同步改写其 `tile.load` 坐标 |
| 18 | [LegalizeMxScaleTensorViews](18-block_mx_scale_tensor_views.md) | 验证 MX scale 对齐约束并保留逻辑 rank-2 视图 |
| 19 | [LegalizeTileCast](19-legalize_tile_cast.md) | 把 ISA 无法单条指令完成的 `tile.cast` 展开为最短的原生 cast 链 |
| 20 | [AutoTileMatmulL0](20-auto_tile_matmul_l0.md) | 依据后端 L0 容量选择 L0 tile 形状 `(m, n, k)` 并据此分块 matmul |
| 21 | [CanonicalizeTileSlice](21-canonicalize_tile_slice.md) | 把 `tile.slice` 下降为规范的 `tile.extract` 形式 |
| 22 | [InferTileMemorySpace](22-infer_tile_memory_space.md) | 推断每个 tile 的片上 `MemorySpace`，并插入 `tile.move` 消解残留不匹配 |
| 23 | [InsertMxScaleAddr](23-insert_mx_scale_addr.md) | 在 memory space 解析完成后，于 MX matmul 消费者前插入 `tile.tget_scale_addr` |
| 24 | [ResolveBackendOpLayouts](24-resolve_backend_op_layouts.md) | 修正逐元素算子所需的后端 tile layout |
| 25 | [LowerAutoVectorSplit](25-lower_auto_vector_split.md) | 准备用户编写的 `split_aiv` 区域，并拒绝混合 kernel 的隐式拆半 |
| 26 | [ExpandMixedKernel](26-expand_mixed_kernel.md) | 把混合 InCore 函数拆分为独立的 AIC（Cube）与 AIV（Vector）kernel |
| 27 | [InjectGMPipeBuffer](27-inject_gm_pipe_buffer.md) | 为经 GM 路由的跨核 pipe 注入 `__gm_pipe_buffer` workspace（Ascend910） |
| 28 | [SplitVectorKernel](28-split_vector_kernel.md) | 标记 split 属性并处理不拆分的双 AIV 路径 |
| 29 | [StampTfreeSplit](29-stamp_tfree_split.md) | 把每个跨核 tpop 的 split 与 pipe id 复制到与之配对的 tfree 上 |
| 30 | [NormalizeReturnOrder](30-normalize_return_order.md) | 把每个 InCore 函数的返回元组重排为规范顺序 |
| 31 | [SkewCrossCorePipeline](31-skew_cross_core_pipeline.md) | 对混合 cube/vector 循环做软流水，使两个核重叠执行 |
| 32 | [LowerPipelineToSlots](32-lower_pipeline_to_slots.md) | PyPTO 下 opt-in 单层 Vec 预取和槽位轮转，或 PTOAS 下同轮槽位轮转；不支持的循环保留 unroll |
| 33 | [LowerPipelineLoops](33-lower_pipeline_loops.md) | 把 `pl.pipeline(N, stage=F)` 的循环体复制 `F` 份以启用乒乓缓冲 |
| 34 | [CanonicalizeIOOrder](34-canonicalize_io_order.md) | 按 scalar → load → compute → store 阶梯重排流水循环体内的语句 |
| 35 | [MaterializeTensorStrides](35-materialize_tensor_strides.md) | 为每个尚无 stride 的 tensor view 填入紧致规范 stride |
| 36 | [MaterializeSimtOutputs](36-materialize_simt_outputs.md) | 为可写 Tile 复制独立的已初始化存储，保留 GM 引用语义 |
| 37 | [SpecializeSimtHelpers](37-specialize_simt_helpers.md) | 根据块维度、存储元数据和目标特化辅助函数，推导资源限制 |
| 38 | [InitMemRef](38-init_memref.md) | 初始化 MemRef 并创建地址未分配的 alloc 操作 |
| 39 | [SelectBufferIRFunctions / MaterializeSemanticAliases](39-materialize_semantic_aliases.md) | 强制语义要求同一分配的缓冲区真正共用一块（循环携带、原地更新） |
| 40 | [MemoryReuse](40-memory_reuse.md) | 基于生命周期分析复用缓冲区并删除冗余 alloc；`memory_planner=DSA_RP` 或 `PTOAS` 时跳过 |
| 41 | [AllocateMemoryAddr](41-allocate_memory_addr.md) | 为已有 alloc 操作分配真实地址；`memory_planner=PTOAS` 时跳过 |
| 42 | [FoldNoOpReshape](42-fold_no_op_reshape.md) | 折叠既不改变物理形状也不改变分配的 `tile.reshape` |
| 43 | [FuseCreateAssembleToSlice](43-fuse_create_assemble_to_slice.md) | 把 `tensor.create` + `tensor.assemble` 融合为单个 `tensor.slice` 视图 |
| 44 | [LowerL2TensorCollectives](44-lower_l2_tensor_collectives.md) | 把写在 CHIP orchestration 函数体里的托管集合通信改写成一个本地 builtin AIV task，不按设备扇出，也不产生嵌套 L2 dispatch |
| 45 | [LegalizeSpmdLaunches](45-legalize_spmd_launches.md) | 为可能为空的 SPMD launch 添加保护 |
| 46 | [DeriveCallDirections](46-derive_call_directions.md) | 先物化包装函数的 `ParamDirection`，再为每个调用逐实参推导 `ArgDirection` |
| 47 | [AutoDeriveTaskDependencies](47-auto_derive_task_dependencies.md) | 推导保守的任务间依赖边 |
| 48 | [ExpandManualPhaseFence](48-expand_manual_phase_fence.md) | 压缩 manual scope 中收益明确的全数组 `TaskId` 依赖 |
| 49 | [SynthesizeAllReduceSignals](49-synthesize_allreduce_signals.md) | 把 host allreduce 的可选 signal 转为显式的内部 signal IR |
| 50 | [MaterializeCommDomainScopes](50-materialize_comm_domain_scopes.md) | 在每个 host 编排函数体内装配 `WindowBuffer` 与 `CommDomainScopeStmt` 包装 |
| 51 | [MaterializeAsyncSessions](51-materialize_async_sessions.md) | 复用支配区域中 engine 与来源 window 相同的 `make_session` 结果，包括复用到 `if` 分支和循环体内 |
| 52 | [LowerHostTensorCollectives](52-lower_host_tensor_collectives.md) | 把 host 级 tensor 集合通信改写为内部 builtin chip 派发 |
| 53 | [MaterializeDistTensorCtx](53-materialize_dist_tensor_ctx.md) | 为每个 `DistributedTensor` 物化显式的 `CommCtx` 参数与实参 |
| 54 | [LegalizeGraphBoundary](54-legalize_graph_boundary.md) | 把 `Graph` 函数体内派生的边界标量外提到调用点，并拒绝 `host_build_graph` runtime 无法录制的边界 |
| 55 | [MaterializeRuntimeScopes](55-materialize_runtime_scopes.md) | 插入 AUTO `RuntimeScopeStmt` 使编排 codegen 能 1:1 发射 `SIMPLER_SCOPE` |
| 56 | [ClassifyIterArgCarry](56-classify_iter_arg_carry.md) | 把编排层 `ForStmt` 的每个 iter_arg 分类为平凡别名或需物化的重绑定携带 |
| 57 | [InsertCommFence](57-insert_comm_fence.md) | 为每个发布性写入打标记（本地：region `system.cacheinvalid` + `system.fence`；远端写：仅 fence；opaque 写：whole-GM），并为每个 wait 插入 whole-GM `system.cacheinvalid`；notify 本身不加任何标记 |
| 58 | [MaterializeValidShapeSymbols](58-materialize_valid_shape_symbols.md) | 将设备 kernel 中无法绑定的 `valid_shape` 符号转换为前置的 `Scalar[INDEX]` 参数，并传入调用方的实际有效范围 |
| 59 | [LowerTileToBuffer](59-lower_tile_to_buffer.md) | 默认将选中 kernel 的已规划 Tile 存储转换为显式 Buffer 操作，其余 kernel 保留 Tile |

## 默认流水线之外

| 页面 | 内容 |
| ---- | ---- |
| [工具 Pass](91-utility_passes.md) | 在流水线多个位置运行的归一化与清理 pass |
| [诊断系统](92-diagnostics.md) | 编译期警告与性能提示的统一咨询通道 |
| [IR 验证器](99-verifier.md) | 在 pass 之间校验 IR 正确性的可插拔属性验证器 |

## 共享材料

| 页面 | 内容 |
| ---- | ---- |
| [共享 Pass 工具函数](utils.md) | `include/pypto/ir/transforms/utils/` 中的可复用工具 |
| [Loop-Carried Compiler Dependency 压缩](loop-carried-dep-compression.md) | 循环携带依赖边的压缩方式 |

## 另请参阅

- [IR](../ir/index.md) —— 这些 pass 所变换的表示。
- [后端](../backend/index.md) —— pass 如何在不对后端分支的前提下获得逐架构答案。
- [代码生成](../codegen/index.md) —— 流水线跑完之后运行的部分。
