# 快速上手

完成[环境准备](index.md)后，在 PyPTO 仓库根目录运行一个系统测试。`--platform=a2a3sim` 选择 A2/A3 模拟器，`--forked` 让 pytest 在独立进程中执行用例。

```bash
python -m pytest -v --forked --platform=a2a3sim \
  tests/st/examples/00_hello_world/test_hello_world.py::test_hello_world_add
```

[测试用例](../../../tests/st/examples/00_hello_world/test_hello_world.py)创建两个 128 × 128 的 FP32 输入张量，分别填入 2 和 3，并将输出张量初始化为零。[加法 kernel](../../../examples/basics/01_hello_world.py) 用 `pl.load` 读入两个 tile，经 `pl.add` 相加，再用 `pl.store` 写回输出。

测试框架编译并执行 kernel，再将输出与 PyTorch 的 `a + b` 比较。预期每个元素都是 5，pytest 摘要显示 `1 passed`。

下一步，看[整体架构图](architecture.md)，跟着这次加法了解编译器和运行时分别做了什么。
