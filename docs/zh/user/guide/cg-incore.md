---
hide:
  - footer
---

# 核内计算（InCore）

[编排](cg-orchestration.md)决定调用哪个核函数。要查一个位置为什么算成 5，得进到核函数里看。沿用[程序入口](../entry-points.md)的 128 × 128 FP32 加法。`out[:] = pl.add(a, b)` 只写了一行，但在芯片上，加法前要读入数据，加法后还要把结果写回去。

[仓库里的加法示例](../../../../examples/basics/01_hello_world.py)把这几步写了出来。下面截取函数体中的计算区域，输出参数名是 `c`。

```python
with pl.at(level=pl.Level.CORE_GROUP):
    tile_a = pl.load(a, [0, 0], [128, 128])
    tile_b = pl.load(b, [0, 0], [128, 128])
    tile_c = pl.add(tile_a, tile_b)
    pl.store(tile_c, [0, 0], c)
```

这个例子里，两次读取都从左上角开始，一个 Tile 正好覆盖一张输入。使用张量写法时，编译器会在[张量转 Tile](../../dev/passes/13-convert_tensor_to_tile_ops.md)这一步补上相应操作。等到 [PTO 代码生成器](../../../../src/codegen/pto/pto_codegen.cpp)接手，它处理的是变换后的程序。

## 指令映射

读生成代码时，先找搬入、计算、写回这三类操作。把它们按数据流连起来，比从第一行开始读类型声明更容易。

| 要找的动作 | 核内 IR | PTO 文件中的操作 |
| ---------- | ------- | ---------------- |
| 从输入张量读取一块 | `tile.load` | `pto.tload` |
| 两个块逐元素相加 | `tile.add` | `pto.tadd` |
| 把结果写入输出张量 | `tile.store` | `pto.tstore` |

试着把第二个操作数换成常数，比如 `pl.add(tile_a, 3.0)`。这时只需要一个输入块，另一个加数是标量。可以在[标量加法测试](../../../../tests/ut/codegen/test_pto_codegen.py)的 `test_pto_codegen_tile_adds` 里看到 `pto.tadds`，末尾多了一个 `s`。

[算子映射表](../../../../src/backend/ascend/pto_ops_shared.cpp)区分两种加法。[内存操作生成器](../../../../src/backend/ascend/pto_ops_memory.cpp)还会为读写准备张量视图，所以文件里通常能看到更多操作。完整规则见 [PTO 代码生成参考](../../dev/codegen/00-pto_codegen.md)。

## PTO IR 文件（.pto）

`.pto` 是用 MLIR 的 PTO 方言写成的中间文件，可以直接当文本读。只想看 PyPTO 生成了什么，可以先跳过外部工具 PTOAS。沿用[编排示例](cg-orchestration.md)中 `add`、`a`、`b` 和 `out` 的定义，用以下代码替换编译和打印部分。

```python
from pypto import ir

program = add.specialize(a, b, out)
review = ir.compile(program, skip_ptoas=True)
for path in (review.output_dir / "kernels").rglob("*.pto"):
    print(path.relative_to(review.output_dir))
    for line in path.read_text().splitlines():
        if any(op in line for op in ("pto.tload ", "pto.tadd ", "pto.tstore ")):
            print(line.strip())
```

这里先用 `specialize` 取得运行 Pass 前的程序，再由 `ir.compile` 做一次变换和代码生成。`skip_ptoas` 是 `ir.compile` 的选项。对于这个例子，去 `kernels/aiv/` 找 `.pto`。筛选后应能看到读入两个输入块、相加、写回的操作。可以顺着 `ins` 里的输入和 `outs` 里的目的地，把结果从 `pto.tadd` 追到 `pto.tstore`。

这次编译留给你的是检查用的文件。要运行这次加法，需准备好 PTOAS，再用 `compiled = ir.compile(program)` 完整编译。参见[编译选项](../execution/00-compile.md)和[后端的 `_emit_single_function_output`](../../../../python/pypto/backend/pto_backend.py)。

## 核函数封装

完整编译后，为什么同一个加法有两份 C++？在 `compiled.output_dir` 下，普通向量核的文件关系如下。`<name>` 代表编译器生成的名字。

```text
ptoas/<name>.pto       →   ptoas/<name>.cpp   →   kernels/aiv/<name>.cpp
```

外部工具 PTOAS 把左边的 `.pto` 转成中间的 C++。PyPTO 再加上运行时调用的入口 `kernel_entry`，写入右边的文件。入口拿到的是统一的参数表，计算函数需要的却是能读写 FP32 元素的指针。

下面按[封装代码生成器](../../../../python/pypto/backend/pto_backend.py)中 `_generate_arg_unpacking` 的模板，展开首个张量名为 `a`、类型为 FP32 时的两行。

```cpp
__gm__ Tensor* a_tensor = reinterpret_cast<__gm__ Tensor*>(args[0]);
__gm__ float* a = reinterpret_cast<__gm__ float*>(a_tensor->buffer.addr) + a_tensor->start_offset;
```

第一行取张量描述信息，第二行从缓冲区起点加上当前视图的偏移。整张输入正确、换成切片就读错位置时，先查这里的 `start_offset`，再查核函数内部的读取坐标。两处都加上同一段偏移会把起点移两次。

[核函数封装参考](../../dev/codegen/02-kernel_wrapper.md)解释其余参数。此时目录里仍有源码，[构建二进制并交给 Simpler 执行](cg-artifacts.md#compiledprogram)是后面的步骤。

---

[上一页 编排（Orchestration）](cg-orchestration.md) · [架构图](../../index.md) · [下一页 编译产物](cg-artifacts.md)
