---
hide:
  - navigation
  - toc
  - edit
---

<!-- markdownlint-disable MD033 MD041 -->

<div class="pt-map" markdown="1">

<div class="pt-intro" markdown="1">

# PyPTO compiler architecture

[Setup](user/index.md) · [First test](user/first-test.md) · [Trace an addition](user/architecture.md) · [API reference](api/index.md) · [Repositories](dev/00-ecosystem.md)

</div>

<div class="pt-flow" markdown="1">

<div class="pt-stage pt-dsl" markdown="1">

[**Python DSL** <small>Describe the work</small>](user/guide/dsl.md)

<div class="pt-modules" markdown="1">

<div class="pt-group" markdown="1">

[Entry points and syntax](user/entry-points.md)

[@pl.jit](user/entry-points.md#pljit)
[@pl.program](user/entry-points.md#plprogram)
[Types & shapes](user/guide/dsl-basics.md)
[Control flow](user/guide/dsl-basics.md#loops-and-branches)

</div>

<div class="pt-group" markdown="1">

[Data and operations](user/guide/dsl-data.md)

[Tensor](user/guide/dsl-data.md#tensors)
[Tile](user/guide/dsl-data.md#tiles)
[Reg · SIMD](user/guide/dsl-parallel.md)
[Data movement](user/guide/dsl-memory.md)
[Operator list](user/guide/dsl-memory.md#operator-catalog)

</div>

<div class="pt-group" markdown="1">

[SIMT threads](user/guide/dsl-simt.md)

[Thread indexing](user/guide/dsl-simt.md#thread-indexing)
[Conditional copy](user/guide/dsl-parallel.md#simt-threads)
[Strides and bounds](user/guide/dsl-simt.md#strides-and-bounds)
[Compile and verify](user/guide/dsl-simt.md#compile-and-verify)

</div>

<div class="pt-group" markdown="1">

[Tasks and parallelism](user/guide/dsl-tasks.md)

[Scopes](user/guide/dsl-tasks.md#the-plat-scope)
[Dependencies](user/guide/dsl-tasks.md#task-dependencies)
[SPMD sharding](user/guide/dsl-tasks.md#spmd-sharding)

</div>

<div class="pt-group" markdown="1">

[MPMD kernels](user/guide/dsl-mpmd.md)

[SPMD and MPMD](user/guide/dsl-mpmd.md#spmd-and-mpmd)
[Core roles](user/guide/dsl-mpmd.md#core-roles)
[Data handoff](user/guide/dsl-mpmd.md#data-handoff)
[Mixed AIC / AIV](user/guide/dsl-tasks.md#mixed-aic-and-aiv-kernels)

</div>

<div class="pt-group" markdown="1">

[Multi-chip](user/guide/dsl-distributed.md)

[Assign work](user/guide/dsl-distributed.md#assign-work-to-two-devices)
[Collectives](user/guide/dsl-distributed.md#collective-communication)
[AllReduce I/O](user/guide/dsl-distributed.md#what-does-an-allreduce-read-and-write)

</div>

</div>

</div>

<div class="pt-stage pt-ir" markdown="1">

[**IR** <small>Model the program</small>](user/guide/ir.md)

<div class="pt-modules" markdown="1">

<div class="pt-group" markdown="1">

[JIT specialization and parsing](user/guide/ir-frontend.md)

[AST parser](user/guide/ir-frontend.md#ast-parser)
[IR Builder](user/guide/ir-frontend.md#ir-builder)

</div>

<div class="pt-group pt-tree" markdown="1">

[Program structure](user/guide/ir-structure.md)

[Program](user/guide/ir-structure.md#program)
[Function](user/guide/ir-structure.md#function)
[Statement](user/guide/ir-structure.md#statement)
[Expression](user/guide/ir-structure.md#expression)

</div>

<div class="pt-group" markdown="1">

[Types and semantics](user/guide/ir-semantics.md)

[Type system](user/guide/ir-semantics.md#type-system)
[Operators](user/guide/ir-semantics.md#operators)
[Input / output](user/guide/ir-semantics.md#input-and-output)
[Op effects](user/guide/ir-semantics.md#op-effects)
[IR comparison](user/guide/ir-compare.md)
[Serialization](user/guide/ir-compare.md#serialization)

</div>

</div>

</div>

<div class="pt-stage pt-passes" markdown="1">

[**Passes** <small>Optimize the IR</small>](user/guide/passes.md)

<div class="pt-modules" markdown="1">

<div class="pt-pipeline" markdown="1">

<div class="pt-group" markdown="1">

[Pass manager](user/guide/pass-common.md)

[Inlining](user/guide/pass-common.md#inlining)
[SSA form](user/guide/pass-common.md#ssa-form)

</div>

<div class="pt-group" markdown="1">

[Outlining and lowering](user/guide/pass-lowering.md)

[Tensor → Tile](user/guide/pass-lowering.md#tensor-to-tile)
[Matmul tiling](user/guide/pass-lowering.md#matmul-tiling)

</div>

<div class="pt-group" markdown="1">

[Layout and core mapping](user/guide/pass-layout.md)

[Split kernels](user/guide/pass-layout.md#split-kernels)
[Pipelining](user/guide/pass-layout.md#pipelining)

</div>

<div class="pt-group" markdown="1">

[On-chip memory](user/guide/pass-memory.md)

[Buffer reuse](user/guide/pass-memory.md#buffer-reuse)
[Allocation](user/guide/pass-memory.md#allocation)

</div>

<div class="pt-group" markdown="1">

[Task dependencies and scopes](user/guide/pass-deps.md)

[Dependencies](user/guide/pass-deps.md#dependencies)
[Buffer IR](user/guide/pass-deps.md#buffer-ir)

</div>

</div>

</div>

</div>

<div class="pt-stage pt-cg" markdown="1">

[**CodeGen** <small>Emit target code</small>](user/guide/codegen.md)

<div class="pt-modules" markdown="1">

<div class="pt-branch" markdown="1">

<div class="pt-lane" markdown="1">

[Orchestration](user/guide/cg-orchestration.md)

[Arguments](user/guide/cg-orchestration.md#argument-mapping)
[Emit submit calls](user/guide/cg-orchestration.md#generating-submit-calls)
[Orchestration C++](user/guide/cg-orchestration.md#orchestration-c)

</div>

<div class="pt-lane" markdown="1">

[InCore](user/guide/cg-incore.md)

[Op mapping](user/guide/cg-incore.md#operation-mapping)
[PTO IR · .pto](user/guide/cg-incore.md#pto-ir-files-pto)
[Kernel wrapper](user/guide/cg-incore.md#kernel-wrapper)

</div>

</div>

<div class="pt-group pt-artifact" markdown="1">

[Artifacts](user/guide/cg-artifacts.md)

[kernel_config.py](user/guide/cg-artifacts.md#kernel_configpy)
[CompiledProgram](user/guide/cg-artifacts.md#compiledprogram)

</div>

<div class="pt-group" markdown="1">

[Extensions and ABI](user/guide/cg-extensions.md)

[A5 vectors](user/guide/cg-extensions.md#vector-functions-vf)
[SIMT lowering](user/guide/cg-extensions.md#simt-lowering)
[External C++](user/guide/cg-extensions.md#external-kernels)
[Kernel ABI](user/guide/cg-extensions.md#kernel-abi)

</div>

</div>

</div>

</div>

<div class="pt-support" markdown="1">

<div class="pt-strip pt-compile" markdown="1">

[Compilation](user/guide/build.md)
[Entry points](user/guide/build.md#entry-points)
[JIT cache](user/guide/build.md#jit-cache)
[Artifacts](user/guide/build.md#artifacts)
[IR verifier](user/guide/build.md#ir-verifier)

</div>

<div class="pt-strip pt-backend" markdown="1">

[Ascend backend](user/guide/ascend.md)
[AIC / AIV](user/guide/ascend.md#aic-and-aiv)
[L1 / L0 / UB](user/guide/ascend.md#l1-l0-and-ub)
[Synchronization](user/guide/ascend.md#instruction-synchronization)
[Capacity](user/guide/ascend.md#memory-capacity)

</div>

</div>

<div class="pt-strip pt-tools" markdown="1">

[Compiler diagnostics](user/guide/debug.md)
[Errors](user/guide/debug.md#error-diagnosis)
[Compile time](user/guide/debug.md#compile-time)
[Pass dumps](user/guide/debug.md#pass-dump)
[IR trace](user/guide/debug.md#ir-trace)
[Memory map](user/guide/check.md)
[Torch codegen](user/guide/check.md#torch-code-generation)
[Precision](user/guide/check.md#tracking-down-numerical-errors)

</div>

</div>

<!-- markdownlint-enable MD033 MD041 -->
