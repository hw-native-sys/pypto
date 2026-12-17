---
hide:
  - footer
---

# 编排（Orchestration）

打开加法程序生成的 `orchestration/`，你能找到输入和输出，却找不到把 2 和 3 加起来的那条指令。这里的 C++ 只需要回答三个问题。要调用哪个核函数？它读哪两块数据？结果写到哪里？

把[程序入口](../entry-points.md)里的加法保存为 Python 文件，按[环境准备](../index.md)配置好 A2/A3 模拟器和 PTOAS。先只编译，打印产物目录和经过 Pass 变换的程序。

<!-- doctest: run -->
```python
import pypto.language as pl
import torch


@pl.jit
def add(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        out[:] = pl.add(a, b)
    return out


a = torch.full((128, 128), 2.0, dtype=torch.float32)
b = torch.full_like(a, 3.0)
out = torch.zeros_like(a)
compiled = add.compile(a, b, out)
print(compiled.output_dir)
print(add.lower(a, b, out).as_python())
```

对照打印出的 IR，找到从 `CORE_GROUP` 区域提取出的函数，再找到调用它的位置。PyPTO 把调用写成[编排代码](../../dev/codegen/01-orchestration_codegen.md)，把函数体交给[核内代码生成器](cg-incore.md)。`lower()` 只用来查看 IR，前面的 `compile()` 已经生成了文件。两条路径在 [PTO 后端](../../../../python/pypto/backend/pto_backend.py)的 `_generate_single_chip` 中汇合。

## 参数映射

先从调用者手里的张量读起。`compiled(a, b, out)` 有三个张量参数，编排入口从参数表取第 0、1、2 项。这里取到的是张量的引用，数据仍在原来的缓冲区里。`pl.Out` 标出结果位置，`return out` 不会增加第四个张量。

为了看清中间结果怎么传递，下面两段 C++ 摘自[编排测试](../../../../tests/ut/codegen/test_orchestration_codegen.py)的 `test_basic_structure`。这个测试把尺寸缩到 16 × 16，做了两次加法，`c = a + b`，`d = c + b`。调用者提供 `a`、`b`、`d`。

```cpp
const Tensor& ext_a = orch_args.tensor(0).ref();
const Tensor& ext_b = orch_args.tensor(1).ref();
const Tensor& ext_d = orch_args.tensor(2).ref();
```

少了 `c` 吗？它是两次调用之间的临时结果，编排代码用 `alloc_tensors` 为它分配空间。读生成文件时，先把外部传入的张量与内部创建的张量分开。这样就知道该从 Python 调用还是从编排函数内部查找一块数据。

[参数方向推导](../../dev/ir/08-param-directions.md)解释了读、写和读写三种标记。[编排入口生成器](../../../../src/codegen/orchestration/orchestration_codegen.cpp)负责把外部参数映射到 C++ 变量。

## 生成提交代码

接着看同一测试里的两次提交。下面省略了分配语句和注释。

```cpp
CoreTaskArgs params_t0;
params_t0.add_input(ext_a);
params_t0.add_input(ext_b);
params_t0.add_output(c);
rt_submit_aiv_task(0, params_t0);

CoreTaskArgs params_t1;
params_t1.add_input(c);
params_t1.add_input(ext_b);
params_t1.add_output(ext_d);
rt_submit_aiv_task(0, params_t1);
```

两个 `0` 都是核函数的注册编号。编排两次调用同一个向量加法核，分别传入 `params_t0` 和 `params_t1`。`add_input` 表示读，`add_output` 表示写，读旧值再更新则用 `add_inout`。

第一项任务写 `c`，第二项任务读 `c`。输入全是 2 和 3 时，`c` 应该全是 5，`d` 应该全是 8。默认情况下，运行时 Simpler 会跟踪这些读写关系，等第一项任务写完再让第二项读取。**PyPTO 生成提交语句，执行编排时才会向 Simpler 提交任务。** 更多例子见[任务依赖](../tasks/00-model.md)和[提交语句生成器](../../../../src/codegen/orchestration/orchestration_task_dispatch.cpp)。

## 编排 C++

回到 128 × 128 的单次加法。把下面几行接在本页第一段代码后，筛出编排入口、参数和提交语句。

```python
for path in (compiled.output_dir / "orchestration").glob("*.cpp"):
    print(path.name)
    for line in path.read_text().splitlines():
        if any(key in line for key in ("orchestration_entry", ".tensor(", ".add_", "rt_submit_")):
            print(line.strip())
```

在默认配置下，应能找到 `aicpu_orchestration_entry` 和一次 `rt_submit_aiv_task`。这里直接把结果写入 `out`，无需为第二次加法准备 `c`。生成的变量名可以不同，沿着 `.tensor(2)` 取出的引用追踪，确认它传给了 `add_output`。

如果提交读写的张量不对，先看调用顺序和 `pl.Out` 标注。若它们正确，再拿提交编号去[核对注册表](cg-artifacts.md#kernel_configpy)。检查计算公式时，转到 `kernels/`。编排入口的完整结构可对照[编排代码生成参考](../../dev/codegen/01-orchestration_codegen.md)和 [GenerateOrchestration](../../../../src/codegen/orchestration/orchestration_codegen.cpp)。

---

[上一页 CodeGen · 代码生成](codegen.md) · [架构图](../../index.md) · [下一页 核内计算（InCore）](cg-incore.md)
