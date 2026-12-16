# 一次加法怎样从 Python 跑到昇腾芯片

[第一个测试](first-test.md)里有两个 128 × 128 的张量，`a` 全是 2，`b` 全是 3。输出 `c` 一开始全是 0。**哪一行让它变成了 5？**

```python
compiled = tile_add.compile(a, b, c, config=RunConfig())
compiled(a, b, c, config=RunConfig())
```

是第二行。第一行准备程序，第二行才用这批数据执行它。跟着[示例源码](../../../examples/basics/01_hello_world.py)，看这个单芯片程序怎样完成编译和执行。

回到[整体架构图](../index.md)，可以分别查看 Python DSL、IR、Pass 优化和 CodeGen。

## 01　Python 接口，指定读哪里、写哪里

```python
@pl.jit
def tile_add(a: pl.Tensor, b: pl.Tensor, c: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        tile_a = pl.load(a, [0, 0], [128, 128])
        tile_b = pl.load(b, [0, 0], [128, 128])
        tile_c = pl.add(tile_a, tile_b)
        pl.store(tile_c, [0, 0], c)
    return c
```

`a`、`b` 和 `c` 是整张数组（Tensor）。`pl.Out` 标明调用者留给结果的地方。两次 `pl.load` 都从左上角 `[0, 0]` 开始，各读一块 128 × 128 的数据到片上。这样的数据块叫 Tile。这个例子里，一块刚好覆盖整个输入。

`pl.add` 把两个块中位置相同的数相加，`pl.store` 再把结果写进 `c`。如果只想写出计算公式，同一个计算区域也可以写成 [`c[:] = pl.add(a, b)`](02-quickstart.md)，让编译器补上读写操作。

## 02　前端，读懂这次调用

函数签名里只写了 `pl.Tensor`。前端从实参读出形状和数据类型，得到适用于这组 128 × 128、FP32 张量的程序。这个过程叫特化。解析器把函数、作用域和操作记在中间表示（IR）里，整份程序在代码里叫 `ir.Program`。

因此，把 `a` 里的 2 全换成 7，形状和类型仍然相同。可以用同一个 `compiled` 再执行一次，结果就应当全是 10。

## 03　编译变换，把计算区域提取成核函数

编译器分多步改写 IR，每一步叫一个 Pass。先看 `with pl.at(...)` 这条边界。编译器把里面的读、加、写提取成独立的核函数，在原来的位置留下调用。针对昇腾芯片的后续步骤会确定数据布局、哪些块放在哪种片上内存里，以及哪些空间可以复用。

想看这个变化，在示例创建好 `a`、`b`、`c` 后分别打印两份 IR。先在第一份里找计算区域，再在第二份里找新函数和调用它的位置。

```python
print(tile_add.specialize(a, b, c).as_python())
print(tile_add.lower(a, b, c).as_python())
```

这两行只用来观察程序，平时直接调用 `compile()` 即可。想定位是哪一步改了程序，参见 [IR 变换记录](tools/03-ir-trace.md)。

## 04　代码生成，为什么有两份代码

打开 `compiled.output_dir`，可以沿着两条线读生成的代码。

| 想知道什么 | 先看哪里 | 在加法里做了什么 |
| ---------- | -------- | ---------------- |
| 谁提交任务？ | `orchestration/` 下的编排代码（Orchestration） | 提交一次加法任务，把 `a`、`b`、`c` 传给它 |
| 任务怎么算？ | `kernels/` 下的核内代码（InCore） | 读入两个块，逐元素相加，写回输出 |

编排代码直接生成为 C++。核内代码先写成 `.pto`，再由外部工具 PTOAS 转成 C++，PyPTO 为它补上调用入口。`kernel_config.py` 记录编排入口和要注册的核函数。编译结束后，Python 拿到的 `CompiledProgram` 把这些产物关联起来。

如果这个例子的 `kernels/` 下只有原始 `.pto`，而且缺少 `kernel_config.py`，先检查 `ptoas --version`。JIT 找不到 PTOAS 时会跳过这一步，仍能查看代码。要执行加法，需[准备好工具链](index.md)后重新编译。

## 05　编译完成后，谁来调度任务？

到 `compile()` 返回 `CompiledProgram` 时，[架构图](../index.md)里的四个编译阶段就走完了。此时 `c` 里的数还是 0。

调用 `compiled(a, b, c, ...)` 后，PyPTO 按需构建或复用二进制文件，通过[执行接口](execution/01-run.md)把程序交给独立的 [Simpler 运行时](../dev/00-ecosystem.md#simpler-任务运行时)。Simpler 根据依赖关系调度任务。这个程序只有一个加法任务，默认的 `RunConfig()` 让它在 A2/A3 模拟器上运行。

如果下一项任务要读 `c`，就得等加法写完。若有两项任务都只读 `c`、各自写不同的输出，它们就可以同时开始。下一节用[三个核函数、五个任务](execution-models.md)拆开看这个过程。

## 06　检查结果，从哪里开始排查

示例用 `torch.allclose(c, a + b, rtol=1e-5, atol=1e-5)` 核对整个输出。只看左上角的 5 会漏掉其他位置没写回的问题。

- **有一部分还是 0？** 对照 `pl.load` 的起点和大小，检查 `pl.store` 是否覆盖了目标区域。参见[精度排查](precision/index.md)。
- **结果对了，但耗时比预想长？** 先看[任务时间线](performance/00-swimlane.md)，分清时间花在等待还是计算上。

## 对照源码

| 示例步骤 | 从这里读起 |
| -------- | ---------- |
| 01–02 接口与解析 | [JIT 特化](../../../python/pypto/jit/decorator.py) · [解析器](../../../python/pypto/language/parser/) |
| 03 编译变换 | [通用 Pass](../../../python/pypto/ir/pass_manager.py) · [昇腾后端](../../../src/backend/ascend/ascend_lowering_passes.cpp) |
| 04 代码生成 | [编译入口](../../../python/pypto/ir/compile.py) · [编排代码](../../../src/codegen/orchestration/orchestration_codegen.cpp) · [核内代码](../../../src/codegen/pto/pto_codegen.cpp) · [调用 PTOAS](../../../python/pypto/backend/pto_backend.py) |
| 05–06 执行与验证 | [装配和派发](../../../python/pypto/runtime/device_runner.py) · [加法测试](../../../tests/st/examples/00_hello_world/test_hello_world.py) |

这个例子使用显式编译。已有 `@pl.program` 时可以把程序直接交给 `ir.compile`。如果要在 PyTorch 的 NPU 流上直接调用核函数，或让多块芯片协作，先看[编译与执行入口](../dev/08-entry-points.md)。
