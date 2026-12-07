# 入门教程

## 准备环境

按[安装指南](01-installation.md)安装 PyPTO 和 PyTorch，然后在仓库根目录执行下面的命令，在 CPU 上验证 DSL 解析和编译器降级流程。

```bash
python examples/intermediate/05_assemble.py
```

最后一行应为 `OK`。需要配套运行时与工具链的 A2/A3 环境时，参见[开发容器](04-dev-container.md)。

## 运行向量加法

安装模拟器运行时和 ptoas 后，运行仓库自带的加法示例。

```bash
python examples/beginner/01_hello_world.py
```

示例将两个形状为 128 × 128、元素分别为 2 和 3 的 FP32 张量相加。输出与 PyTorch 结果一致时会打印 `OK`。打开[示例源码](../../../examples/beginner/01_hello_world.py)，沿着 `pl.load`、`pl.add` 和 `pl.store` 看一个 tile 如何读入、计算和写回。

## 写自己的 kernel

跟随[快速上手](02-quickstart.md)，用整张量表达同一个加法。要决定计算在哪一层执行，继续读[编程指南](execution-models.md)。要查一条指令的参数或用法，打开[语言 API](../api/index.md)。
