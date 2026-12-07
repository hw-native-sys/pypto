---
template: pypto-home.html
hide:
  - navigation
  - toc
  - edit
---

<!-- markdownlint-disable MD033 MD041 -->

<div class="pypto-home" markdown="1">

<div class="home-hero" markdown="1">
<div class="home-intro" markdown="1">

# PyPTO

**用 Python 开发高性能 NPU 程序。**

从张量、Tile 到寄存器，编写核内计算与核间任务编排，由编译器和运行时完成设备执行。

<div class="home-actions" markdown="1">

[开始学习](user/index.md){ .md-button .md-button--primary }
[查阅 API](api/index.md){ .md-button }

</div>
</div>
<div class="home-example" markdown="1">

<p class="home-example-label">vector_add.py</p>

```python
@pl.jit
def add(a: pl.Tensor,
        b: pl.Tensor,
        out: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        out[:] = pl.add(a, b)
    return out
```

[运行第一个 kernel →](user/02-quickstart.md)

</div>
</div>

## 用户文档

<div class="home-doc-grid" markdown="1">

<div class="home-doc-card" markdown="1">
<span class="home-icon home-icon-start" aria-hidden="true">▷</span>

### 入门教程

从环境搭建到第一个 kernel，完成算子编写、编译运行与结果验证。

[开始学习 →](user/index.md)

</div>

<div class="home-doc-card" markdown="1">
<span class="home-icon home-icon-guide" aria-hidden="true">≡</span>

### 编程指南

理解 Orchestrator 与 InCore、VF 与 SIMD，以及核间 SPMD 与 MPMD 编程。

[了解编程模型 →](user/execution-models.md)

</div>

<div class="home-doc-card" markdown="1">
<span class="home-icon home-icon-api" aria-hidden="true">{}</span>

### PyPTO 语言 API

按类别查阅 DSL 语法、数据类型、控制流、执行作用域及各类算子接口。

[查阅 API →](api/index.md)

</div>
</div>

## 选择编程接口

<div class="home-interface-grid" markdown="1">

<div class="home-interface-card" markdown="1">
<span class="home-interface-tag">pl.tensor</span>

### Tensor API

面向整张量表达计算，由编译器管理 Tile 划分、放置和数据搬运。

[算子参考 →](api/tensor.md)

</div>

<div class="home-interface-card" markdown="1">
<span class="home-interface-tag">pl.tile</span>

### Tile API

显式控制 Tile 数据读写、片上存储空间、矩阵计算及向量计算。

[算子参考 →](api/tile.md)

</div>

<div class="home-interface-card" markdown="1">
<span class="home-interface-tag">pl.reg · SIMD</span>

### Register API

面向 Ascend 950 的向量寄存器编程，支持通道掩码及逐通道算术。

[寄存器算子参考 →](dev/language/06-register-operations.md)

</div>

<div class="home-interface-card" markdown="1">
<span class="home-interface-tag">pl.simt · SIMT</span>

### SIMT API

在 AIV kernel 内表达线程级计算，处理不规则的数据访问和控制流。

[SIMT 编程 →](user/language/04-scopes.md)

</div>
</div>

<div class="home-quicklinks" markdown="1">

[DSL 语法速查](api/syntax.md) · [按功能查算子](user/ops/01-catalog.md) · [编译与运行](user/execution/index.md) · [调试与性能分析](user/tools/index.md)

</div>

<div class="home-doc-card home-runtime-card" markdown="1">

### Simpler 运行时

负责 PyPTO 编译产物的任务调度、依赖管理和设备执行。

[进入 Simpler 文档 →](https://www.pypto.ai/simpler/)

</div>

<div class="home-more" markdown="1">

[开发者文档](dev/index.md) · [PTO ISA 参考](reference/index.md) · [GitHub](https://github.com/hw-native-sys/pypto)

</div>
</div>

<!-- markdownlint-enable MD033 MD041 -->
