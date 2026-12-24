---
hide:
  - navigation
  - toc
  - edit
---

<!-- markdownlint-disable MD033 MD041 -->

<div class="pt-map" markdown="1">

<div class="pt-intro" markdown="1">

# PyPTO 编译器架构

[环境准备](user/index.md) · [运行第一个算子](user/first-test.md) · [跟着加法读源码](user/architecture.md) · [API 参考](api/index.md) · [仓库分工](dev/00-ecosystem.md)

</div>

<div class="pt-flow" markdown="1">

<div class="pt-stage pt-dsl" markdown="1">

[**Python DSL** <small>定义计算和任务</small>](user/guide/dsl.md)

<div class="pt-modules" markdown="1">

<div class="pt-group" markdown="1">

[程序入口与语法](user/entry-points.md)

[@pl.jit](user/entry-points.md#pljit)
[@pl.program](user/entry-points.md#plprogram)
[类型与形状](user/guide/dsl-basics.md)
[循环与分支](user/guide/dsl-basics.md#循环与分支)

</div>

<div class="pt-group" markdown="1">

[数据与计算](user/guide/dsl-data.md)

[Tensor 张量](user/guide/dsl-data.md#tensor-张量)
[Tile 数据块](user/guide/dsl-data.md#tile-数据块)
[Reg · SIMD](user/guide/dsl-parallel.md)
[内存与搬运](user/guide/dsl-memory.md)
[算子目录](user/guide/dsl-memory.md#算子目录)

</div>

<div class="pt-group" markdown="1">

[SIMT 线程并行](user/guide/dsl-simt.md)

[线程索引](user/guide/dsl-simt.md#线程索引)
[条件拷贝](user/guide/dsl-parallel.md#simt-线程)
[步长与边界](user/guide/dsl-simt.md#步长与边界)
[编译与验证](user/guide/dsl-simt.md#编译与验证)

</div>

<div class="pt-group" markdown="1">

[任务编排与并行](user/guide/dsl-tasks.md)

[pl.at 作用域](user/guide/dsl-tasks.md#plat-作用域)
[任务依赖](user/guide/dsl-tasks.md#任务依赖)
[SPMD 分片](user/guide/dsl-tasks.md#spmd-分片)

</div>

<div class="pt-group" markdown="1">

[MPMD 异构分工](user/guide/dsl-mpmd.md)

[SPMD 与 MPMD](user/guide/dsl-mpmd.md#spmd-与-mpmd)
[核间分工](user/guide/dsl-mpmd.md#核间分工)
[数据交接](user/guide/dsl-mpmd.md#数据交接)
[AIC / AIV 混合](user/guide/dsl-tasks.md#aic-和-aiv-混合)

</div>

<div class="pt-group" markdown="1">

[多卡编排](user/guide/dsl-distributed.md)

[多卡分工](user/guide/dsl-distributed.md#给两张卡分配工作)
[集合通信](user/guide/dsl-distributed.md#集合通信)
[AllReduce 读写](user/guide/dsl-distributed.md#一次-allreduce-怎么读写)

</div>

</div>

</div>

<div class="pt-stage pt-ir" markdown="1">

[**IR** <small>表示程序结构与语义</small>](user/guide/ir.md)

<div class="pt-modules" markdown="1">

<div class="pt-group" markdown="1">

[JIT 特化与解析](user/guide/ir-frontend.md)

[AST 解析](user/guide/ir-frontend.md#ast-解析)
[IR Builder](user/guide/ir-frontend.md#ir-builder)

</div>

<div class="pt-group pt-tree" markdown="1">

[程序结构](user/guide/ir-structure.md)

[Program · 程序](user/guide/ir-structure.md#program-程序)
[Function · 函数](user/guide/ir-structure.md#function-函数)
[Stmt 语句](user/guide/ir-structure.md#stmt-语句)
[Expr 表达式](user/guide/ir-structure.md#expr-表达式)

</div>

<div class="pt-group" markdown="1">

[类型与算子语义](user/guide/ir-semantics.md)

[类型系统](user/guide/ir-semantics.md#类型系统)
[算子注册](user/guide/ir-semantics.md#算子注册)
[读写方向](user/guide/ir-semantics.md#读写方向)
[算子效应](user/guide/ir-semantics.md#算子效应)
[结构比较](user/guide/ir-compare.md)
[序列化](user/guide/ir-compare.md#序列化)

</div>

</div>

</div>

<div class="pt-stage pt-passes" markdown="1">

[**Pass 优化** <small>改写 IR 并适配硬件</small>](user/guide/passes.md)

<div class="pt-modules" markdown="1">

<div class="pt-pipeline" markdown="1">

<div class="pt-group" markdown="1">

[通用变换 · Pass Manager](user/guide/pass-common.md)

[函数内联](user/guide/pass-common.md#函数内联)
[SSA 转换](user/guide/pass-common.md#ssa-转换)

</div>

<div class="pt-group" markdown="1">

[提取核函数与算子降级](user/guide/pass-lowering.md)

[Tensor → Tile](user/guide/pass-lowering.md#tensor-转-tile)
[矩阵分块](user/guide/pass-lowering.md#矩阵分块)

</div>

<div class="pt-group" markdown="1">

[数据布局与核间协作](user/guide/pass-layout.md)

[混合核拆分](user/guide/pass-layout.md#混合核拆分)
[软件流水](user/guide/pass-layout.md#软件流水)

</div>

<div class="pt-group" markdown="1">

[片上内存规划](user/guide/pass-memory.md)

[缓冲区复用](user/guide/pass-memory.md#缓冲区复用)
[地址分配](user/guide/pass-memory.md#地址分配)

</div>

<div class="pt-group" markdown="1">

[任务依赖与作用域](user/guide/pass-deps.md)

[依赖推导](user/guide/pass-deps.md#依赖推导)
[Buffer IR](user/guide/pass-deps.md#buffer-ir)

</div>

</div>

</div>

</div>

<div class="pt-stage pt-cg" markdown="1">

[**CodeGen** <small>生成编排与核函数</small>](user/guide/codegen.md)

<div class="pt-modules" markdown="1">

<div class="pt-branch" markdown="1">

<div class="pt-lane" markdown="1">

[编排 <small>Orchestration</small>](user/guide/cg-orchestration.md)

[参数映射](user/guide/cg-orchestration.md#参数映射)
[生成提交代码](user/guide/cg-orchestration.md#生成提交代码)
[编排 C++](user/guide/cg-orchestration.md#编排-c)

</div>

<div class="pt-lane" markdown="1">

[核内 <small>InCore</small>](user/guide/cg-incore.md)

[指令映射](user/guide/cg-incore.md#指令映射)
[PTO IR · .pto](user/guide/cg-incore.md#pto-ir-文件pto)
[核函数封装](user/guide/cg-incore.md#核函数封装)

</div>

</div>

<div class="pt-group pt-artifact" markdown="1">

[编译产物](user/guide/cg-artifacts.md)

[kernel_config.py](user/guide/cg-artifacts.md#kernel_configpy)
[CompiledProgram](user/guide/cg-artifacts.md#compiledprogram)

</div>

<div class="pt-group" markdown="1">

[扩展与调用约定](user/guide/cg-extensions.md)

[向量函数 VF](user/guide/cg-extensions.md#向量函数-vf)
[SIMT 降级](user/guide/cg-extensions.md#simt-降级)
[外部核函数](user/guide/cg-extensions.md#外部核函数)
[核函数 ABI](user/guide/cg-extensions.md#核函数-abi)

</div>

</div>

</div>

</div>

<div class="pt-support" markdown="1">

<div class="pt-strip pt-compile" markdown="1">

[编译管理](user/guide/build.md)
[编译入口](user/guide/build.md#编译入口)
[JIT 缓存](user/guide/build.md#jit-缓存)
[产物存储](user/guide/build.md#产物存储)
[IR 校验](user/guide/build.md#ir-校验)

</div>

<div class="pt-strip pt-backend" markdown="1">

[昇腾后端](user/guide/ascend.md)
[AIC / AIV](user/guide/ascend.md#aic-和-aiv)
[L1 / L0 / UB](user/guide/ascend.md#l1l0-和-ub)
[指令同步](user/guide/ascend.md#指令同步)
[内存容量](user/guide/ascend.md#内存容量)

</div>

</div>

<div class="pt-strip pt-tools" markdown="1">

[编译调试与分析](user/guide/debug.md)
[错误诊断](user/guide/debug.md#错误诊断)
[编译耗时](user/guide/debug.md#编译耗时)
[Pass dump](user/guide/debug.md#pass-dump)
[IR 追踪](user/guide/debug.md#ir-追踪)
[内存分布](user/guide/check.md)
[Torch 代码生成](user/guide/check.md#torch-代码生成)
[精度排查](user/guide/check.md#精度排查)

</div>

</div>

<!-- markdownlint-enable MD033 MD041 -->
