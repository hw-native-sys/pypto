# 入门教程

## 环境准备

按[安装指南](01-installation.md)配置 PyPTO 和 PyTorch。从源码安装时，在仓库根目录执行 `python -m pip install -e ".[dev]"`，安装 pytest 和 pytest-forked。运行下一节的模拟器测试还需要与当前源码匹配的 ptoas 和 Simpler 运行时，并确保在终端可以执行 `g++-15 --version`。模拟器使用这个编译器生成计算内核。具体要求见[系统测试说明](../../../tests/st/README.md)。使用预配置镜像时，参见[开发容器](04-dev-container.md)。

## 快速上手

环境就绪后，跟随[运行第一个测试用例](first-test.md)，在 A2/A3 模拟器上编译并运行向量加法，用 PyTorch 核对结果。
