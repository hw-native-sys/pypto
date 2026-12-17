---
hide:
  - footer
---

# CodeGen · 代码生成

前面已经把加法拆成了“派发一次任务”和“读两块、做加法、写一块”。到了 CodeGen，这两部分各自生成代码。**查谁调用谁，看编排。查每个元素怎么算，看核函数。**

把下面的代码接在[加法示例](../entry-points.md#pljit)的 `compiled = add.compile(a, b, out)` 后面。先列出这次单芯片编译实际生成的文件。

```python
from pathlib import Path

root = Path(compiled.output_dir)
print(root)
for path in sorted(root.rglob("*")):
    if path.is_file():
        print(path.relative_to(root))
```

## 顺着一次调用找加法

1. 在 [`orchestration/`](cg-orchestration.md) 的 C++ 里找提交任务的语句。记下核函数编号，再检查传进去的两个输入和输出的位置。
2. 到 [`kernel_config.py`](cg-artifacts.md#kernel_configpy) 用这个编号查核函数和文件名。同一个编号只在对应的程序中才有意义。
3. 在 [`kernels/`](cg-incore.md) 找到实现。普通 Tile 加法沿着 `pto.tload`、`pto.tadd`、`pto.tstore` 读。要看 PTOAS 转换前的文本，按 [保留 .pto 文件](cg-incore.md#pto-ir-文件pto)的例子操作。
4. 回到 [`CompiledProgram`](cg-artifacts.md#compiledprogram)。调用 `compiled(a, b, out)` 后，用 `torch.testing.assert_close(out, a + b)` 检查整张输出。

**找到了核函数，但是参数顺序对不上？** 比较编排端的实参、封装函数解包的顺序和核函数声明。向量函数、SIMT 和自带的外部核函数各有接入方式，见[扩展与调用约定](cg-extensions.md)。

## 编译结束后谁负责执行？

普通 Tile 核函数走 PTO 路径时，PyPTO 生成 PTO IR，外部工具 PTOAS 把它转换成 C++。调用编译后的程序时，PyPTO 按需构建或复用二进制文件，准备好程序和参数，再交给 **Simpler** 运行。Simpler 有自己的[仓库和运行时文档](../../dev/00-ecosystem.md)。到这里，PyPTO 的四个编译阶段就读完了。

想接着查实现可以看 [CodeGen 参考](../../dev/codegen/index.md)。遇到问题可以按现象选入口，例如[反复编译](build.md#jit-缓存)、[芯片容量](ascend.md#内存容量)、[编译报错](debug.md#错误诊断)或[数值偏差](check.md#精度排查)。

---

[上一页 任务依赖与作用域](pass-deps.md) · [架构图](../../index.md) · [下一页 编排（Orchestration）](cg-orchestration.md)
