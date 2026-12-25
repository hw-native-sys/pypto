# Environment setup

This tutorial runs the repository's vector addition test on an A2/A3 CPU simulator. On an ARM64 Linux host, install Git, Docker and Buildx. The container supplies Python, the compiler and the runtime. The simulator runs without an Ascend card.

## Get the source and build the image on the host

Clone PyPTO with its submodules. The `runtime/` submodule contains Simpler, which executes the compiled kernel. The checkout pins its revision.

```bash
git clone --recurse-submodules https://github.com/hw-native-sys/pypto.git
cd pypto
docker buildx build --load --target sim -f docker/pypto_dev.Dockerfile -t pypto-dev:a3-sim .
```

Use the `sim` target in the repository's [Dockerfile](../../../docker/pypto_dev.Dockerfile). It provides CPython 3.10, CPU PyTorch, pytest, the PTOAS version pinned by the checkout, and G++ 15 for compiling simulator kernels.

## Build PyPTO and Simpler inside the container

From the repository root, mount the checkout where the image expects it and start an interactive shell.

```bash
docker run --rm -it --shm-size=16g \
  -v "$PWD:/workspace/pypto" -w /workspace/pypto pypto-dev:a3-sim
```

Run the following command **inside the container**. `pypto-build` compiles the mounted PyPTO source, then builds and installs Simpler from its `runtime/` directory. Select the runtime target for the A2/A3 simulator.

```bash
PYPTO_RUNTIME_BUILD_TARGETS=build_package_a2a3sim pypto-build
```

## Check the environment

In the same shell, verify that the assembler runs and that Python can load the PyPTO and Simpler native bindings.

```bash
ptoas --version
python -c 'import pypto.language, simpler.task_interface; print("OK")'
```

After the commands print the PTOAS version and `OK`, keep the shell open and follow the [quickstart](first-test.md) to run the first test.

For other setups, see [Installation from source](01-installation.md) and [Development container for Ascend hardware](04-dev-container.md).
