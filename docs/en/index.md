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

**Write high-performance NPU programs in Python.**

Build tensor and tile kernels, compose tasks across cores, and let the compiler and runtime turn your program into device execution.

<div class="home-actions" markdown="1">

[Get started](user/index.md){ .md-button .md-button--primary }
[Browse the API](api/index.md){ .md-button }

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

[Run your first kernel →](user/02-quickstart.md)

</div>
</div>

## Documentation

<div class="home-doc-grid" markdown="1">

<div class="home-doc-card" markdown="1">
<span class="home-icon home-icon-start" aria-hidden="true">▷</span>

### Getting started

Set up the environment, write your first kernel, compile and verify its result.

[Start learning →](user/index.md)

</div>

<div class="home-doc-card" markdown="1">
<span class="home-icon home-icon-guide" aria-hidden="true">≡</span>

### Programming guide

Orchestrator and InCore, VF and SIMD, and SPMD and MPMD across cores.

[Explore programming models →](user/execution-models.md)

</div>

<div class="home-doc-card" markdown="1">
<span class="home-icon home-icon-api" aria-hidden="true">{}</span>

### Language API

Look up DSL syntax, types, control flow, execution scopes and operators.

[Find an API →](api/index.md)

</div>
</div>

## Choose a programming interface

<div class="home-interface-grid" markdown="1">

<div class="home-interface-card" markdown="1">
<span class="home-interface-tag">pl.tensor</span>

### Tensor API

Whole-tensor computation with compiler-managed tile placement and data movement.

[Operator reference →](api/tensor.md)

</div>

<div class="home-interface-card" markdown="1">
<span class="home-interface-tag">pl.tile</span>

### Tile API

Explicit tile loads, stores, matrix and vector computation, and memory placement.

[Operator reference →](api/tile.md)

</div>

<div class="home-interface-card" markdown="1">
<span class="home-interface-tag">pl.reg · SIMD</span>

### Register API

Express Ascend 950 vector operations on registers, including masks and lane-wise arithmetic.

[Register reference →](dev/language/06-register-operations.md)

</div>

<div class="home-interface-card" markdown="1">
<span class="home-interface-tag">pl.simt · SIMT</span>

### SIMT API

Write thread-level computation inside an AIV kernel for irregular access and control flow.

[SIMT programming →](user/language/04-scopes.md)

</div>
</div>

<div class="home-quicklinks" markdown="1">

[DSL syntax](api/syntax.md) · [Operators by function](user/ops/01-catalog.md) · [Compile and run](user/execution/index.md) · [Debug and profile](user/tools/index.md)

</div>

<div class="home-doc-card home-runtime-card" markdown="1">

### Simpler runtime

Schedules tasks, manages dependencies and executes compiled PyPTO programs on the device.

[Explore Simpler documentation →](https://www.pypto.ai/simpler/)

</div>

<div class="home-more" markdown="1">

[Developer documentation](dev/index.md) · [PTO ISA reference](reference/index.md) · [GitHub](https://github.com/hw-native-sys/pypto)

</div>
</div>

<!-- markdownlint-enable MD033 MD041 -->
