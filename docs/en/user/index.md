# Getting started

## Prepare the environment

Follow [Installation](01-installation.md) to install PyPTO and PyTorch. Run the following command from the repository root to verify the parser and lowering pipeline on a CPU.

```bash
python examples/intermediate/05_assemble.py
```

The last line should be `OK`. For an A2/A3 environment with a matched runtime and toolchain, see [Development container](04-dev-container.md).

## Run vector addition

With the simulator runtime and ptoas installed, run the checked-in example.

```bash
python examples/beginner/01_hello_world.py
```

The example adds two 128 × 128 FP32 tensors filled with 2 and 3. It prints `OK` after comparing the output with PyTorch. Open [the example](../../../examples/beginner/01_hello_world.py) and trace one tile from `pl.load` through `pl.add` to `pl.store`.

## Write your own kernel

Follow the [tensor-level quickstart](02-quickstart.md) to write the same addition with whole tensors. Continue to the [programming guide](execution-models.md) to choose where work executes, or open the [Language API](../api/index.md) to look up an instruction.
