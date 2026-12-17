---
hide:
  - footer
---

# 内存分布

两块 128 × 128 的 FP32 输入相加，结果也是同样大小。一块占 64 KiB，核内一定要给这三块留出 192 KiB 吗？

先看它们**什么时候还会被读到**。如果某个输入最后一次被读取后就没用了，满足指令和布局要求时，它占的空间可能交给别的块使用。想知道这个加法实际分配了多少空间，可以把编译器的分配结果画出来。

## 画出一次加法的片上内存

下面的代码从仓库导入[第一个加法示例](../../../../examples/basics/01_hello_world.py)。在仓库根目录、能导入 PyPTO 和 CPU 版 PyTorch 的环境运行。后面两节会接着用 `program`、`compiled` 和这些张量。

```python
import subprocess
import sys

import torch
from examples.basics.hello_world import tile_add
from pypto import ir

a = torch.full((128, 128), 2.0, dtype=torch.float32)
b = torch.full_like(a, 3.0)
c = torch.zeros_like(a)
program = tile_add.specialize(a, b, c)
compiled = ir.compile(program, dump_passes=ir.PassDumpLevel.EXPLICIT, skip_ptoas=True)
print(compiled.output_dir)
subprocess.run(
    [sys.executable, "-m", "pypto.tools.memory_map", str(compiled.output_dir), "-o", "map.html"],
    check=True,
)
```

`tile_add.specialize` 生成优化前的程序。`ir.compile` 记录各步变换后的中间表示（IR），`PassDumpLevel.EXPLICIT` 让记录包含详细的布局信息。这里用 `skip_ptoas=True` 跳过外部转换，只检查编译器的决定。这份产物用来分析，实际跑加法时按[第一个测试](../first-test.md)重新编译执行。

在浏览器中打开 `map.html`，选中包含加法的核函数，找到向量缓冲区 `Vec`。下面三件事值得分别检查。

1. **看横轴。** 一个矩形横向覆盖的区间表示分配的字节地址。把起点和终点的差与 64 KiB 对照，检查是否有额外的对齐或布局开销。
2. **看纵轴。** 从上到下是语句顺序。矩形覆盖的这段范围表示数据何时需要占用空间。矩形的高度不能用来推算指令耗时。
3. **看重叠。** 如果两个块用到了相同地址，但一个已经结束另一个才开始，就看到了空间复用。如果它们的生存期也重叠，先检查它们是否是同一份数据的两个视图。比较同一内存空间里的地址才有意义。

传入整个编译目录时，[绘图工具](../../../../python/pypto/tools/memory_map.py)默认找 `passes_dump/` 里以 `_after_AllocateMemoryAddr.py` 结尾的文件。若报找不到文件，先检查有没有开启 `dump_passes`。若把内存规划交给了 PTOAS，PyPTO 会跳过这一步。若分配已经失败，先把[每块的行数](dsl-data.md#tile-数据块)减小，拿到能分配成功的版本，再对照[内存图读法](../tools/02-memory-map.md)和[地址分配规则](../../dev/passes/41-allocate_memory_addr.md)查原因。

## Torch 代码生成

现在换个问题。编译器理解的加法，和你想算的加法一样吗？可以让 `torch_codegen` 把同一份 IR 写成一段可在 CPU 上执行的 PyTorch 代码，先检查读写的位置和计算公式。

把这段接在上面的 Python 代码后面。`exec` 会执行生成的 Python 源码，这里只使用自己刚才从仓库示例生成的代码。

```python
from pypto.debug import torch_codegen

source = torch_codegen(program, check_shapes=True)
namespace = {}
exec(source, namespace)
namespace[tile_add.__name__](a, b, c)
torch.testing.assert_close(c, a + b, rtol=0, atol=0)
```

`torch_codegen` 返回的是源码字符串。`exec` 在 `namespace` 中定义函数，下一行用原来的入口名 `tile_add` 找到它并调用。`check_shapes=True` 会在生成的代码里加入形状和类型检查。最后一个断言再核对数值，预期输出全部为 5。

这一步检查的是优化前那份程序。要定位哪次变换后结果开始偏离，可以用刚才保留的各步记录。字典键要与示例中实际的参数名 `a`、`b`、`c` 一致，给输出重新准备一块全零的缓冲区。

```python
compiled.validate_ir(
    {"a": a, "b": b, "c": torch.zeros_like(c)},
    {"c": a + b},
    rtol=0,
    atol=0,
)
```

[逐步校验](../../../../python/pypto/ir/compiled_program.py)会针对每份记录复制一组输入，执行生成的代码并比较输出。遇到数值不一致，先对比出错的那一步与前一步的 [IR 变化](../tools/03-ir-trace.md)。如果生成器报告某个操作暂不支持，这一步还没有得到可比较的数值，需单独检查该操作。即使所有可检查的步骤都通过，仍要在模拟器或设备上验证实际执行。更多用法见 [Torch 代码生成指南](../tools/01-torch-codegen.md)和[跨核校验示例](../../../../tests/st/codegen/torch/test_torch_codegen_cross_core.py)。

## 精度排查

一次 `assert_close` 失败后，先问**哪些位置错了，偏差有多大**。一整块没有写回和一批浮点数末位不同，排查方向差别很大。

下面用刚才的正确结果造一个容易识别的错误。排查真实程序时，把 `actual` 换成程序写回的结果，去掉人为清零的那行。

```python
expected = a + b
actual = expected.clone()
actual[64:] = 0
bad = ~torch.isclose(actual, expected, rtol=0, atol=0)
if bad.any():
    print(bad.nonzero()[0].tolist())
    print(bad.sum().item())
    print((actual - expected).abs().max().item())
```

这里第一个错误位置应为 `[64, 0]`，总共 8,192 个位置不匹配，最大绝对误差是 5。恰好从一整行开始、后半块全部为零，优先查循环次数、输出偏移和有效范围。

| 看到了什么 | 先做哪项检查 |
| ---------- | ------------ |
| 输出总是初值或有整块缺失 | 给每行填不同的数，核对 `pl.load` 和 `pl.store` 的起点，检查是否实际写回 `out[:]` |
| 只有最后几列或按行求最大值时出错 | 核对 `valid_shape` 和填充值。全负数参与求最大值时，补零可能让结果变成 0 |
| 混合精度计算只有小偏差 | 从同一份输入计算参考结果，核对输入转换、累加类型和规约顺序，再选容差 |
| 相同输入反复运行，结果大幅变化 | 检查是否多个任务写了同一块区域，或消费者在结果就绪前就开始读。参见[任务依赖](dsl-tasks.md#任务依赖) |

这次输入是能精确表示的 2 和 3，适合用零容差核对。一般浮点运算会有舍入误差。比较有限数时，`torch.isclose` 允许的绝对差值为 `atol + rtol * abs(expected)`，参考值接近零时主要看 `atol`。先保留失败的输入和参考输出，再逐步缩小范围。可对照[精度排查流程](../precision/00-workflow.md)、[实际案例](../precision/01-cases.md)和[运行期数据采集](../tools/04-runtime-dfx.md)。

---

[上一页 编译调试与分析](debug.md) · [架构图](../../index.md)
