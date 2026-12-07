# PyPTO

面向 tile 中心计算的高性能编程框架。

PyPTO 让你用 Python 编写 NPU kernel 及其编排逻辑，经过多层 IR 编译后，把生成的任务图
交给运行时在设备上执行。

## 用户文档

- [入门教程](user/index.md)：安装环境，运行向量加法并验证结果。
- [编程指南](user/execution-models.md)：选择执行作用域，划分核内与核间工作。
- [PyPTO 语言 API](api/index.md)：按名称或功能查找 DSL 语法与算子。

## PyPTO 与运行时的分工

PyPTO 是**编译器与编程语言**。调度并执行其产物的**运行时**是另一个项目
[`hw-native-sys/simpler`](https://github.com/hw-native-sys/simpler)，在本仓库中作为
`runtime/` 子模块引入。

这条边界决定了各类内容的归属：

| 关注点 | 归属 | 文档位置 |
| ------ | ---- | -------- |
| `pl.*` 语言、`ir.compile()`、IR 与 passes | PyPTO | 本站 |
| `pypto.runtime` —— `ChipWorker`、`DeviceTensor`、`RunConfig`、`benchmark` | PyPTO（其自有 Python 层） | 本站 |
| 调度器实现、graph building、message queue、tensormap 与 ring buffer | simpler | <https://www.pypto.ai/simpler/> |

`pypto.runtime` 是 PyPTO 自己的 Python 封装层，不是 simpler 的 API —— 它写在本站；
外链出去的是 simpler 的**内部机制**。

## 关于本文档

- **英文为准。** `docs/zh/` 与英文逐页镜像；用页头的语言选择器切换。
- `docs/` 下的 markdown 是唯一真源，在 GitHub 上可直接阅读。本站是构建产物，不入库。
