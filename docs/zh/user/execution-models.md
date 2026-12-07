# 编程指南

## Orchestrator 与 InCore：谁派发，谁计算

从调用端读[向量加法示例](../../../examples/beginner/01_hello_world.py)。Python 调用端分配三个张量，编译入口函数并派发执行。在 DSL 内部，芯片级编排器（Orchestrator）描述哪些任务读取输入、写入输出，运行时按依赖关系调度任务。每个任务具体执行的搬运和计算写在 InCore 中。

在入口中用 `with pl.at(level=pl.Level.CORE_GROUP):` 划出计算区域。多个调用点需要复用同一段计算时，用 `@pl.jit.incore` 定义独立函数。用 `pl.Out` 标记输出缓冲区，并在计算体中将结果写回。参见[函数边界](language/01-functions.md)和[任务依赖](tasks/00-model.md)。

## VF 与 SIMD：一次指令处理哪些元素

在 Ascend 950 上，向量函数（VF）可以用 SIMD 指令对多个寄存器通道执行同一种运算。[寄存器示例](../../../examples/advanced/05_register_add_mul.py)先在 InCore 中把 tile 读入向量内存，再进入 `pl.reg_scope()`。每轮读入 64 个 FP32 元素，用两条寄存器算子计算 `(x + y) * y`，再按掩码写回。循环 16 次正好覆盖 1024 个元素。编译器将这个区域提取为 VF；寄存器值只在区域内使用，外层通过写回的 tile 取得结果。参见[寄存器算子与掩码规则](../dev/language/06-register-operations.md)。

## SPMD 与 MPMD：各执行单元运行哪段程序

多个 block 在不同数据分片上运行同一段程序时，使用 SPMD。在 `for i in pl.spmd(n)` 中用 block 编号计算输入和输出偏移，为每个 block 分配独立的输出区域。[作用域指南](language/04-scopes.md)给出了完整的派发示例和任务 ID 的获取方式。

多个执行单元承担不同计算时，可以按 MPMD 的思路组织程序。先划分各自的计算，再确定交换哪些数据。例如在[混合矩阵乘示例](../../../examples/advanced/03_mixed_kernel.py)中，AIC 计算矩阵乘积，AIV 各自为自己的分片加偏置。分片方向决定每个 AIV 读取哪些行或列，以及结果写到哪里。可跟随[混合 kernel 教程](tutorials/03-mixed-kernel.md)比较分阶段执行与混合实现。
