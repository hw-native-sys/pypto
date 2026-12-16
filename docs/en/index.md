---
hide:
  - navigation
  - toc
  - edit
---

<!-- markdownlint-disable MD033 MD041 -->

<div class="pt-map" markdown="1">

<div class="pt-intro" markdown="1">

# PyPTO architecture

[Setup](user/index.md) · [First test](user/first-test.md) · [Trace an addition](user/architecture.md) · [API reference](api/index.md)

</div>

<div class="pt-flow" markdown="1">

<div class="pt-stage pt-dsl" markdown="1">

[**Python DSL** <small>Describe work in Python</small>](user/03-programming-model.md)

<div class="pt-group" markdown="1">

[Entry points and syntax](api/syntax.md)

[@pl.jit](user/language/01-functions.md)
[@pl.program](user/language/01-functions.md#plfunction-and-plprogram)
[Types & shapes](user/language/00-types.md)
[Control flow](user/language/02-control-flow.md)

</div>

<div class="pt-group" markdown="1">

[Data and operations](user/ops/00-dispatch.md)

[Tensor](user/02-quickstart.md)
[Tile](user/tutorials/00-elementwise.md)
[Reg · SIMD](user/language/07-reg-scope.md)
[SIMT threads](user/language/08-simt-scope.md)
[Data movement](user/language/03-memory.md)
[Operator list](user/ops/01-catalog.md)

</div>

<div class="pt-group" markdown="1">

[Tasks and parallelism](user/execution-models.md)

[Scopes](user/language/04-scopes.md)
[Dependencies](user/tasks/00-model.md)
[SPMD](user/language/04-scopes.md#spmd)
[Mixed kernels](user/tutorials/03-mixed-kernel.md)
[Multi-chip](user/distributed/07-programming_model.md)
[Collectives](user/distributed/01-collectives.md)

</div>

</div>

<div class="pt-stage pt-ir" markdown="1">

[**IR** <small>Represent the program</small>](dev/ir/index.md)

<div class="pt-group" markdown="1">

[JIT specialization and parsing](dev/08-entry-points.md)

[AST parser](dev/ir/07-parser.md)
[IR Builder](dev/ir/06-builder.md)

</div>

<div class="pt-group pt-tree" markdown="1">

[Program structure](dev/ir/01-hierarchy.md)

[Program](dev/ir/01-hierarchy.md#program-node)
[Function](dev/ir/01-hierarchy.md#function-node)
[Statement](dev/ir/01-hierarchy.md#statement-nodes)
[Expression](dev/ir/01-hierarchy.md#expression-nodes)

</div>

<div class="pt-group" markdown="1">

[Types and semantics](dev/ir/00-overview.md)

[Type system](dev/ir/02-types.md)
[Operators](dev/ir/05-operators.md)
[Input / output](dev/ir/08-param-directions.md)
[Op effects](dev/ir/10-operator-effects.md)
[IR comparison](dev/ir/03-structural_comparison.md)
[Serialization](dev/ir/04-serialization.md)

</div>

</div>

<div class="pt-stage pt-passes" markdown="1">

[**Passes** <small>Transform and optimize IR</small>](dev/passes/index.md)

<div class="pt-pipeline" markdown="1">

<div class="pt-group" markdown="1">

[Pass manager](dev/passes/00-pass_manager.md)

[Inlining](dev/passes/02-inline_functions.md)
[SSA form](dev/passes/05-convert_to_ssa.md)

</div>

<div class="pt-group" markdown="1">

[Outlining and lowering](dev/passes/10-outline_incore_scopes.md)

[Tensor → Tile](dev/passes/13-convert_tensor_to_tile_ops.md)
[Matmul tiling](dev/passes/20-auto_tile_matmul_l0.md)

</div>

<div class="pt-group" markdown="1">

[Layout and core mapping](dev/passes/24-resolve_backend_op_layouts.md)

[Split kernels](dev/passes/26-expand_mixed_kernel.md)
[Pipelining](dev/passes/33-lower_pipeline_loops.md)

</div>

<div class="pt-group" markdown="1">

[On-chip memory](dev/passes/22-infer_tile_memory_space.md)

[Buffer reuse](dev/passes/40-memory_reuse.md)
[Allocation](dev/passes/41-allocate_memory_addr.md)

</div>

<div class="pt-group" markdown="1">

[Runtime lowering](dev/passes/55-materialize_runtime_scopes.md)

[Dependencies](dev/passes/47-auto_derive_task_dependencies.md)
[Buffer IR](dev/passes/59-lower_tile_to_buffer.md)

</div>

</div>

</div>

<div class="pt-stage pt-cg" markdown="1">

[**CodeGen** <small>Emit two kinds of code</small>](dev/codegen/index.md)

<div class="pt-branch" markdown="1">

<div class="pt-lane" markdown="1">

[Orchestration](dev/codegen/01-orchestration_codegen.md)

[Arguments](dev/codegen/01-orchestration_codegen.md#parameter-direction)
[Task submission](dev/codegen/01-orchestration_codegen.md#phase-68-task-submission-and-control-flow)
[Orchestration C++](dev/codegen/01-orchestration_codegen.md#output-generated-c)

</div>

<div class="pt-lane" markdown="1">

[InCore](dev/codegen/00-pto_codegen.md)

[PTO IR · .pto](dev/codegen/00-pto_codegen.md#complete-example)
[PTOAS](dev/00-ecosystem.md#ptoas-pto-assembler-optimizer)
[Kernel C++](dev/codegen/02-kernel_wrapper.md)

</div>

</div>

<div class="pt-artifact" markdown="1">

[kernel_config.py](dev/codegen/02-kernel_wrapper.md#runtime-configuration-kernel_configpy)
[CompiledProgram](user/execution/00-compile.md)

</div>

<div class="pt-group" markdown="1">

[Extensions and ABI](dev/language/04-external-kernels.md)

[A5 vectors](dev/codegen/03-vpto-vf-integration.md)
[SIMT lowering](dev/codegen/05-simt-lowering.md)
[External C++](dev/language/07-external-kernel-contract.md)
[Kernel ABI](dev/backend/00-backend_handler.md#ascend-kernel-abi)

</div>

</div>

</div>

<div class="pt-support" markdown="1">

<div class="pt-strip pt-compile" markdown="1">

[Compilation](user/execution/index.md)
[JIT cache](dev/10-jit-cache.md)
[Artifacts](dev/09-artifact-store.md)
[IR verifier](dev/passes/99-verifier.md)

</div>

<div class="pt-strip pt-backend" markdown="1">

[Ascend backend](dev/backend/00-backend_handler.md)
[Synchronization](dev/backend/01-sync_resources.md)
[Capacity](dev/backend/00-backend_handler.md#memory-capacity)
[PTO ISA](reference/pto-isa/index.md)

</div>

</div>

<div class="pt-run" markdown="1">

<div class="pt-strip pt-runtime" markdown="1">

[Runtime · Simpler](user/execution/01-run.md)
[Submission](user/tasks/02-submit.md)
[ChipWorker](user/execution/01-run.md#explicit-dispatch)
[Distributed](user/distributed/03-execution.md)
[Torch eager](dev/runtime/kernel-mode.md)

</div>

<div class="pt-strip pt-target" markdown="1">

[Targets](user/appendix/00-feature-matrix.md)
[AIC / AIV](reference/pto-isa/00-cluster_architecture.md)
[L1 / L0 / UB](user/language/03-memory.md#the-spaces)
[Simulator](user/first-test.md)

</div>

</div>

<div class="pt-strip pt-tools" markdown="1">

[Diagnostics](user/tools/index.md)
[Compile time](dev/01-compile-profiling.md)
[IR trace](user/tools/03-ir-trace.md)
[Memory map](user/tools/02-memory-map.md)
[Precision](user/precision/00-workflow.md)
[Timeline](user/performance/00-swimlane.md)
[Kernel trace](user/tools/06-incore-trace.md)
[Replay](user/tools/05-replay.md)

</div>

</div>

<!-- markdownlint-enable MD033 MD041 -->
