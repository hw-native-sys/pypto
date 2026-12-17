---
hide:
  - footer
---

# 编译产物

[编排代码](cg-orchestration.md)里有一句 `rt_submit_aiv_task(0, params_t0)`。这里的 `0` 到底指向哪个文件？换一个 Python 进程，还能找到这个核函数吗？第一个问题看注册表，第二个问题看保存的程序信息。

沿用[程序入口里的 `Add128`](../entry-points.md#plprogram)。用 `compiled = ir.compile(Add128)` 做完整编译，保留例子中创建 `a`、`b` 和 `out` 的三行。以下操作针对只有一个编排入口的单芯片程序。多卡程序另见[分布式执行](../distributed/03-execution.md)。

## kernel_config.py

先找实际目录。不要根据函数名猜路径，多次编译可能生成不同的目录。

```python
root = compiled.output_dir
print(root)
for name in ("orchestration", "kernels", "kernel_config.py", "compiled_meta.json"):
    print(name, (root / name).exists())

config_text = (root / "kernel_config.py").read_text()
for line in config_text.splitlines():
    if any(key in line for key in ("function_name", "signature", "func_id")):
        print(line.strip())
```

按上述方式编译后，四项都应存在。`kernel_config.py` 中最值得对照的是这三项。

| 字段 | 怎么读 |
| ---- | ------ |
| `ORCHESTRATION` | `source` 指向编排 C++，`function_name` 是进入程序的符号，这里是 `aicpu_orchestration_entry`。 |
| `KERNELS` | 在列表里找 `func_id` 与提交编号相同的记录。`core_type` 为 `aiv` 时，`source` 指向这个向量核的源码。 |
| `RUNTIME_CONFIG` | `runtime` 标明生成的编排代码使用哪种 Simpler 运行时接口。 |

以这次加法为例，`a` 和 `b` 读入，`out` 写出。读 `signature` 时，可以把 `_D.IN` 和 `_D.OUT` 对照到这三个位置。核函数的 `signature` 只列张量方向。换成[带标量的加法](../../../../examples/orchestration/02_vector_dag.py)后，标量单独传递，别用 Python 参数总数判断这张表是否完整。

同一个 `func_id` 可以提交多次，同一个源码文件也可以对应不同的注册记录。要定位某次调用，先按编号匹配，再打开该记录的 `source`。文件格式见[核函数封装](../../dev/codegen/02-kernel_wrapper.md)，生成逻辑见 [`_generate_config_file`](../../../../python/pypto/backend/pto_backend.py)。

**目录里只有 `kernels/aiv/*.pto`，找不到 `kernel_config.py`？** 对这个普通 Tile 示例，跳过 PTOAS 就会得到这样的结果。确认 [PTOAS 可用](../index.md)，重新完整编译。不要从另一次构建复制注册表，里面的编号和文件可能对不上。

## CompiledProgram

`compiled` 是 PyPTO 返回的 Python 对象。它知道产物在哪里、调用者要传哪些参数、哪些位置是输出。用下面这段替换原例里从 `compiled(a, b, out)` 开始的执行部分。

```python
from pypto.ir import CompiledProgram

print(compiled.param_names)     # ['a', 'b', 'out']
print(compiled.output_indices)  # [2]

compiled(a, b, out)
torch.testing.assert_close(out, a + b)
print(out[0, 0].item())         # 5.0

restored = CompiledProgram.from_dir(compiled.output_dir)
a.fill_(7.0)
out.zero_()
restored(a, b, out)
torch.testing.assert_close(out, a + b)
print(out[0, 0].item())         # 10.0
```

`[2]` 按从零开始的顺序指向第三个参数 `out`。这里已经传入输出张量，直接读它就能看到结果。第二次先把输出清零，排除上一次结果的干扰。`from_dir` 从 `compiled_meta.json` 恢复调用所需的信息，所以即使换个进程，也可以用原目录和新的输入执行，无需重新解析 `Add128`。

**恢复程序和构建二进制是两件事。** 调用程序时，PyPTO 按需构建或复用核函数和编排代码的二进制文件，把它们装配成 `ChipCallable`，再交给 Simpler 注册、运行。缺少 `compiled_meta.json` 时，先确认指向的是完整的单入口产物目录。如果程序能恢复却找不到 C++ 文件，就沿上面的 `source` 路径检查文件是否随目录一起保留。

参见[运行已编译的程序](../execution/01-run.md)、[`CompiledProgram.from_dir` 实现](../../../../python/pypto/ir/compiled_program.py)、[二进制装配和派发](../../../../python/pypto/runtime/device_runner.py)及[目录恢复测试](../../../../tests/ut/ir/test_compiled_program.py)。

---

[上一页 核内计算（InCore）](cg-incore.md) · [架构图](../../index.md) · [下一页 扩展与调用约定](cg-extensions.md)
