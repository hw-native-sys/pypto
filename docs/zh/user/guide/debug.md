---
hide:
  - footer
---

# 编译调试与分析

[同一段加法](../entry-points.md)可能遇到三个不同的问题。编译报错了，先读哪一行？编译通过了，为什么等了这么久？只写了一行加法，编译器到底改了什么？

下面都用 `@pl.jit` 版本的 `add`。保留示例里创建 `a`、`b` 和 `out` 的代码。检查耗时和保存快照时分别替换编译语句，这样就不会把写几十个快照文件的时间算进平时的编译耗时。

## 错误诊断

如果报错里有 `Misplaced tensor op` 和 `Orchestration`，回到 `add` 里看看加法那行的缩进。下面是两种函数体片段，第一种故意把计算放在了编排入口。

```python
# Wrong placement
out[:] = pl.add(a, b)

# Inside a core group
with pl.at(level=pl.Level.CORE_GROUP):
    out[:] = pl.add(a, b)
```

编排函数可以提交任务，逐元素加法要交给核函数。第二种写法划出了计算区域，编译器就能[把它提取成核函数](pass-lowering.md)。

**为什么 `add.lower(a, b, out)` 能返回 IR，`add.compile(a, b, out)` 却可能报错？** `lower` 在生成代码之前就停了。这条检查在[编排代码生成器](../../../../src/codegen/orchestration/orchestration_tensor_codegen.cpp)里。修好后重新执行 `compile`，再调用 `compiled(a, b, out)` 并用 `torch.testing.assert_close(out, a + b)` 验证。遇到其他错误时，先核对异常指向的函数、操作和源码行，参见[调试指南](../tools/00-debugging.md)。

## 编译耗时

如果等待发生在 `add.compile(...)` 这一行，先单独给这一步计时。下面让 PyPTO 列出各编译阶段花了多长时间。

```python
from pathlib import Path

from pypto.runtime import RunConfig

compiled = add.compile(a, b, out, config=RunConfig(compile_profiling=True))
report = Path(compiled.output_dir) / "report" / "pipeline_profile.txt"
print(report.read_text(encoding="utf-8"))
```

先比较 `passes` 和 `codegen`。如果大部分时间花在 `passes`，看它下面哪个变换最慢。如果是 `codegen`，接着查核函数和编排代码的生成时间。缩进去的子项已经计入上一层，不能再加一遍。需要用脚本比较两次结果时，同一目录还有 `pipeline_profile.json`。

[编译计时](../../dev/01-compile-profiling.md)会让 JIT [绕过缓存](../../../../python/pypto/runtime/jit_cache.py)以记录实际编译过程。它不能告诉你复用已有程序后一次加法要跑多久。若等待发生在执行 `compiled(...)` 时，改看[任务时间线](../performance/00-swimlane.md)。

## Pass dump

如果想查 `pl.add` 周围多出的读写从哪来，让编译器每完成一个 Pass 就保存一份 IR。JIT 默认不写这些文件。下面用 `EXPLICIT`，这样连数据块的布局也会打印出来。

```python
from pypto.ir import PassDumpLevel
from pypto.runtime import RunConfig

compiled = add.compile(a, b, out, config=RunConfig(dump_passes=PassDumpLevel.EXPLICIT))
print(compiled.output_dir)
```

打开打印出的目录，进入 `passes_dump/`。先看 `00_frontend.py` 里的张量加法，再找文件名以 `_after_ConvertTensorToTileOps.py` 结尾的快照。和编号紧挨着的上一份对比，检查两个输入的读取范围和结果的写回位置。

如果只想比较算子变化，`dump_passes=True` 给出的简版更容易读。看到同名的 `.msgpack` 文件时请保留它。包含 Buffer IR 的 `.py` 快照用于阅读，完整的程序保存在二进制文件里。细节见[编译输出](../execution/00-compile.md)和[快照写入逻辑](../../../../python/pypto/ir/pass_manager.py)。

## IR 追踪

手工对比两份文件，适合已经知道要查哪个 Pass 的情况。如果只知道最后的结果变了，可以一次对比整个目录。在终端进入上面打印出的输出目录，执行下面的命令。

```bash
python -m pypto.tools.ir_trace passes_dump -o ir_trace.html
```

用浏览器打开 `ir_trace.html`，选中 `OutlineIncoreScopes`，看看加法移到了哪个函数。再选 `ConvertTensorToTileOps`，在 `Function` 下拉框里选刚找到的核函数。这样可以只看那一小段代码如何从张量运算变成数据块的读、算、写。

找不到某一步时，打开 `No-op` 筛选项，看看它是否运行过但没有改动文本。如果工具报告缺少编号，检查有没有删掉中间文件，或误选了 PTOAS 自己的 `ptoas_passes/` 目录。它需要同一次 PyPTO 编译生成的连续快照。参见 [IR 追踪用法](../tools/03-ir-trace.md)和[快照读取规则](../../../../python/pypto/tools/ir_trace/discovery.py)。

---

[上一页 昇腾后端](ascend.md) · [架构图](../../index.md) · [下一页 内存分布](check.md)
