# Quickstart

After [setting up the environment](index.md), run one system test from the PyPTO repository root. The `--platform=a2a3sim` option selects the A2/A3 simulator and `--forked` runs the case in a separate process.

```bash
python -m pytest -v --forked --platform=a2a3sim \
  tests/st/examples/00_hello_world/test_hello_world.py::test_hello_world_add
```

[The test](../../../tests/st/examples/00_hello_world/test_hello_world.py) creates two 128 × 128 FP32 input tensors filled with 2 and 3 and a zero-filled output tensor. The [addition kernel](../../../examples/basics/01_hello_world.py) loads both tiles with `pl.load`, adds them with `pl.add`, and writes the result with `pl.store`.

The test harness compiles and executes the kernel, then compares its output against the PyTorch expression `a + b`. Each element should equal 5 and the pytest summary should report `1 passed`.

Next, follow this addition through the compiler and runtime in the [architecture diagram](architecture.md).
