---
hide:
  - navigation
  - toc
  - edit
---

<!-- markdownlint-disable MD033 MD041 -->

<div class="pt-map" markdown="1">

<div class="pt-intro" markdown="1">

# PyPTO 架构图

[环境准备](user/index.md) · [运行第一个算子](user/first-test.md) · [跟着加法读源码](user/architecture.md) · [API 参考](api/index.md)

</div>

<div class="pt-flow" markdown="1">

<div class="pt-stage pt-dsl" markdown="1">

[**Python DSL** <small>用 Python 写计算和任务</small>](user/03-programming-model.md)

<div class="pt-group" markdown="1">

[程序入口与语法](api/syntax.md)

[@pl.jit](user/language/01-functions.md)
[@pl.program](user/language/01-functions.md#plfunction-与-plprogram)
[类型与形状](user/language/00-types.md)
[循环与分支](user/language/02-control-flow.md)

</div>

<div class="pt-group" markdown="1">

[数据与计算](user/ops/00-dispatch.md)

[Tensor 张量](user/02-quickstart.md)
[Tile 数据块](user/tutorials/00-elementwise.md)
[Reg · SIMD](user/language/07-reg-scope.md)
[SIMT 线程](user/language/08-simt-scope.md)
[内存与搬运](user/language/03-memory.md)
[算子目录](user/ops/01-catalog.md)

</div>

<div class="pt-group" markdown="1">

[任务编排与并行](user/execution-models.md)

[pl.at 作用域](user/language/04-scopes.md)
[任务依赖](user/tasks/00-model.md)
[SPMD 分片](user/language/04-scopes.md#spmd)
[AIC / AIV 混合](user/tutorials/03-mixed-kernel.md)
[多卡编排](user/distributed/07-programming_model.md)
[集合通信](user/distributed/01-collectives.md)

</div>

</div>

<div class="pt-stage pt-ir" markdown="1">

[**IR** <small>用中间表示记录程序</small>](dev/ir/index.md)

<div class="pt-group" markdown="1">

[JIT 特化与解析](dev/08-entry-points.md)

[AST 解析](dev/ir/07-parser.md)
[IR Builder](dev/ir/06-builder.md)

</div>

<div class="pt-group pt-tree" markdown="1">

[程序结构](dev/ir/01-hierarchy.md)

[Program · 程序](dev/ir/01-hierarchy.md#program-节点)
[Function · 函数](dev/ir/01-hierarchy.md#function-节点)
[Stmt 语句](dev/ir/01-hierarchy.md#语句节点)
[Expr 表达式](dev/ir/01-hierarchy.md#表达式节点)

</div>

<div class="pt-group" markdown="1">

[类型与算子语义](dev/ir/00-overview.md)

[类型系统](dev/ir/02-types.md)
[算子注册](dev/ir/05-operators.md)
[读写方向](dev/ir/08-param-directions.md)
[算子效应](dev/ir/10-operator-effects.md)
[结构比较](dev/ir/03-structural_comparison.md)
[序列化](dev/ir/04-serialization.md)

</div>

</div>

<div class="pt-stage pt-passes" markdown="1">

[**Pass 优化** <small>逐步改写 IR，适配硬件</small>](dev/passes/index.md)

<div class="pt-pipeline" markdown="1">

<div class="pt-group" markdown="1">

[通用变换 · Pass Manager](dev/passes/00-pass_manager.md)

[函数内联](dev/passes/02-inline_functions.md)
[SSA 转换](dev/passes/05-convert_to_ssa.md)

</div>

<div class="pt-group" markdown="1">

[提取核函数与算子降级](dev/passes/10-outline_incore_scopes.md)

[Tensor → Tile](dev/passes/13-convert_tensor_to_tile_ops.md)
[矩阵分块](dev/passes/20-auto_tile_matmul_l0.md)

</div>

<div class="pt-group" markdown="1">

[数据布局与核间协作](dev/passes/24-resolve_backend_op_layouts.md)

[混合核拆分](dev/passes/26-expand_mixed_kernel.md)
[软件流水](dev/passes/33-lower_pipeline_loops.md)

</div>

<div class="pt-group" markdown="1">

[片上内存规划](dev/passes/22-infer_tile_memory_space.md)

[缓冲区复用](dev/passes/40-memory_reuse.md)
[地址分配](dev/passes/41-allocate_memory_addr.md)

</div>

<div class="pt-group" markdown="1">

[依赖与运行时适配](dev/passes/55-materialize_runtime_scopes.md)

[依赖推导](dev/passes/47-auto_derive_task_dependencies.md)
[Buffer IR](dev/passes/59-lower_tile_to_buffer.md)

</div>

</div>

</div>

<div class="pt-stage pt-cg" markdown="1">

[**CodeGen** <small>生成编排代码和核函数</small>](dev/codegen/index.md)

<div class="pt-branch" markdown="1">

<div class="pt-lane" markdown="1">

[编排 <small>Orchestration</small>](dev/codegen/01-orchestration_codegen.md)

[参数映射](dev/codegen/01-orchestration_codegen.md#参数方向)
[任务提交](dev/codegen/01-orchestration_codegen.md#阶段-68任务提交与控制流)
[编排 C++](dev/codegen/01-orchestration_codegen.md#输出生成的-c)

</div>

<div class="pt-lane" markdown="1">

[核内 <small>InCore</small>](dev/codegen/00-pto_codegen.md)

[PTO IR · .pto](dev/codegen/00-pto_codegen.md#完整示例)
[PTOAS](dev/00-ecosystem.md#ptoas-pto-汇编器与优化器)
[核函数 C++](dev/codegen/02-kernel_wrapper.md)

</div>

</div>

<div class="pt-artifact" markdown="1">

[kernel_config.py](dev/codegen/02-kernel_wrapper.md#运行时配置-kernel_configpy)
[CompiledProgram](user/execution/00-compile.md)

</div>

<div class="pt-group" markdown="1">

[扩展与调用约定](dev/language/04-external-kernels.md)

[向量函数 VF](dev/codegen/03-vpto-vf-integration.md)
[SIMT 降级](dev/codegen/05-simt-lowering.md)
[外部核函数](dev/language/07-external-kernel-contract.md)
[核函数 ABI](dev/backend/00-backend_handler.md#ascend-内核-abi)

</div>

</div>

</div>

<div class="pt-support" markdown="1">

<div class="pt-strip pt-compile" markdown="1">

[编译管理](user/execution/index.md)
[JIT 缓存](dev/10-jit-cache.md)
[产物存储](dev/09-artifact-store.md)
[IR 校验](dev/passes/99-verifier.md)

</div>

<div class="pt-strip pt-backend" markdown="1">

[昇腾后端](dev/backend/00-backend_handler.md)
[指令同步](dev/backend/01-sync_resources.md)
[内存容量](dev/backend/00-backend_handler.md#内存容量)
[PTO ISA](reference/pto-isa/index.md)

</div>

</div>

<div class="pt-run" markdown="1">

<div class="pt-strip pt-runtime" markdown="1">

[运行时 · Simpler](user/execution/01-run.md)
[任务派发](user/tasks/02-submit.md)
[ChipWorker](user/execution/01-run.md#显式派发)
[多卡执行](user/distributed/03-execution.md)
[PyTorch 直调](dev/runtime/kernel-mode.md)

</div>

<div class="pt-strip pt-target" markdown="1">

[执行目标](user/appendix/00-feature-matrix.md)
[AIC / AIV](reference/pto-isa/00-cluster_architecture.md)
[L1 / L0 / UB](user/language/03-memory.md#各个空间)
[模拟器](user/first-test.md)

</div>

</div>

<div class="pt-strip pt-tools" markdown="1">

[调试与分析](user/tools/index.md)
[编译耗时](dev/01-compile-profiling.md)
[IR 追踪](user/tools/03-ir-trace.md)
[内存分布](user/tools/02-memory-map.md)
[精度排查](user/precision/00-workflow.md)
[任务时间线](user/performance/00-swimlane.md)
[核内追踪](user/tools/06-incore-trace.md)
[运行回放](user/tools/05-replay.md)

</div>

</div>

<!-- markdownlint-enable MD033 MD041 -->
