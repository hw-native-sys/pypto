# PyPTO 语言 API

## DSL 语法

按功能查阅[语法速查](syntax.md)。下标、切片、赋值、运算符和外部名称解析见 [Python 表达式语法](../user/language/06-syntax.md)。

## 按命名空间查算子

要按算术、归约、数据搬运或矩阵运算查找，请从[算子功能目录](../user/ops/01-catalog.md)进入。

| 页面 | 覆盖 |
| ---- | ---- |
| [`pl`](language.md) | 装饰器、类型、控制流，以及按类型分派的算子包装 |
| [`pl.tile`](tile.md) | Tile 级算子 —— InCore 函数内部 |
| [`pl.tensor`](tensor.md) | 整张量算子，包括算术、切片与拼接 |
| [`pl.system`](system.md) | 同步、cache 与跨核原语 |
| [`pl.array`](array.md) | 定长数组，主要用于 `pl.TASK_ID` 扇入 |
| [`pl.prefetch`](prefetch.md) | GM 到 L2 的异步预取 |
| [`pl.optimizations`](optimizations.md) | `pl.at(..., optimizations=[...])` 接受的条目 |
| [`pld`](distributed.md) | 跨 rank 命名空间 —— 集合通信、窗口缓冲区、点对点传输 |
| [`pl.reg`](../dev/language/06-register-operations.md) | Ascend 950 SIMD 寄存器读写、掩码与算术 |
