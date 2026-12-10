# Getting started

## Environment setup

Follow [Installation](01-installation.md) to set up PyPTO and PyTorch. From the repository root, run `python -m pip install -e ".[dev]"` to install pytest and pytest-forked. The simulator test also needs ptoas and the Simpler runtime matching your checkout. Check that `g++-15 --version` works in your shell. The simulator uses this compiler to build the kernel. See the [system test guide](../../../tests/st/README.md) for prerequisites or [Development container](04-dev-container.md) for preconfigured images.

## Quickstart

With the environment ready, [run your first test](first-test.md) to compile and execute vector addition on the A2/A3 simulator and check the result against PyTorch.
