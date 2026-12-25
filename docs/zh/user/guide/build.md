---
hide:
  - footer
---

# 编译管理

第一次运行加法用了好几秒，第二次很快。是计算变快了，还是省掉了编译？先把生成程序和运行程序两件事分开。再看这次请求有没有复用之前的结果。

## 编译入口

下面四种操作都可以从[入口示例](../entry-points.md)开始。按你想拿到的东西选一行就可以。

| 目的 | 调用 | 得到什么 |
| ---- | ---- | -------- |
| 确认输入形状和作用域 | `add.specialize(a, b, out)` | 优化前的 IR |
| 看编译器怎么改写加法 | `add.lower(a, b, out)` | Pass 之后的 IR |
| 生成可供后续调用的程序 | `compiled = add.compile(a, b, out)` | `CompiledProgram` |
| 已经手写了 `@pl.program` | `compiled = ir.compile(Add128)` | 同样得到 `CompiledProgram` |

前两行都不需要生成核函数文件。后两行之后调用 `compiled(a, b, out)` 才会把结果写回。若只想提前构建所需二进制，JIT 入口可以用 `add.warmup(a, b, out)`。预热需要目标工具链，不执行加法。参见[编译选项](../execution/00-compile.md)和[入口实现](../../../../python/pypto/jit/decorator.py)。

## JIT 缓存

同一进程里，JIT 函数能复用已经编译好的对象。要让另一个进程也能复用文件，需要显式开启持久缓存。在示例目录里试下面的代码，替换原来的编译和运行部分。缓存里会存放可执行代码，选择你信任的目录。

```python
from pathlib import Path

import pypto

pypto.configure_cache(pypto.CacheConfig(enabled=True, root=Path("kernel-cache")))
for value in (2.0, 7.0):
    a.fill_(value)
    compiled = add.compile(a, b, out)
    compiled(a, b, out)
    torch.testing.assert_close(out, a + b)
    print(pypto.cache_stats())
```

先比较两次统计。第一次在空目录里编译，第二次只改了 `a` 里的数值。如果命中当前进程中的对象，`object_hits` 会增加。退出进程后重新运行同一个文件，再看 `generated_hits` 或 `ready_hits`。这些数字在当前进程内累计，换进程会从头计数。

形状、数据类型、源代码、编译选项和工具链等都可能影响复用。若一直没有命中，再看 `last_bypass_reason`。例如开启 Pass dump、编译计时或显式指定输出目录时，为了生成你要求的文件，编译器会重新编译。参见[缓存规则](../../dev/10-jit-cache.md)和[绕过缓存的条件](../../../../python/pypto/runtime/jit_cache.py)。

## 产物存储

编译后找到文件，第一次执行怎么还要等？看一眼 `print(compiled.output_dir)`，再区分缓存的两个阶段。

- `GENERATED` 保存已生成的代码和配置。能复用这些文件，第一次运行时仍可能需要构建二进制。
- `BINARY_READY` 表示这一份规格要求的二进制和加载信息已经准备好。执行或预热可以完成这一步。

缓存会核对清单和文件。单独复制一个核函数文件，缺少配套的编排代码和元数据，无法恢复整个程序。要从已有产物目录重新调用，跟着 [`CompiledProgram.from_dir`](cg-artifacts.md#compiledprogram)做。内部存储流程见[产物存储](../../dev/09-artifact-store.md)。

## IR 校验

改了一个 Pass，想知道返回的程序还有没有满足这一阶段的要求。下面用默认规则检查[手写加法程序](../entry-points.md#plprogram)，不需要执行核函数。

```python
from pypto.pypto_core import passes

props = passes.get_default_verify_properties()
diagnostics = passes.PropertyVerifierRegistry.verify(props, Add128)
if diagnostics:
    print(passes.PropertyVerifierRegistry.generate_report(diagnostics))
else:
    print("OK")
```

如果返回的诊断列表为空，说明本次选中的检查没有报告问题。例如变量要先定义后使用，而“所有变量都已经转为 SSA”要到相应 Pass 做完后才有意义。遇到错误时，保留出错前后两份 [IR 快照](debug.md#pass-dump)，查第一处违反规则的变换。合法的 `a + a` 仍然可能是写错了的 `a + b`，计算是否正确另做[精度检查](check.md#精度排查)。参见[校验规则](../../dev/passes/99-verifier.md)。

---

[上一页 扩展与调用约定](cg-extensions.md) · [架构图](../../index.md) · [下一页 昇腾后端](ascend.md)
