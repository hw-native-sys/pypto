---
hide:
  - footer
---

# Multi-device orchestration

Two devices each hold a slice of data. Adding the device's logical index to its own slice takes two local computations. Giving both devices the sum of both slices requires communication. **Decide what each device should produce before choosing a communication operation.**

## Assign work to two devices

Each participant gets a zero-based index called a **rank**. With `DistributedConfig(device_ids=[4, 5])`, rank 0 runs on physical device 4 and rank 1 on device 5. Pass the logical rank in `device=r`. The configuration maps it to the physical device.

The [first two-device program](../../../../examples/distributed/01_hello_rank.py) stacks two 8 × 8 inputs into a tensor of shape `[2, 8, 8]`. The first dimension selects a rank. Here is the host entry from the example, where `per_rank` and the kernel `add_rank` are already defined.

```python
import pypto.language as pl
import pypto.language.distributed as pld

N_RANKS = 2
ROWS = 8
COLS = 8


@pl.jit.host
def hello_rank(
    x: pl.Tensor[[N_RANKS, ROWS, COLS], pl.FP32],
    y: pl.Out[pl.Tensor[[N_RANKS, ROWS, COLS], pl.FP32]],
):
    for r in pl.range(pld.world_size()):
        per_rank(x[r], y[r], r, device=r)
```

The loop body uses `r` four times. `x[r]` selects an input, `y[r]` selects an output, the third argument passes the index as a value for the computation, and `device=r` selects where the call runs.

| Code to read | Responsibility | What it passes on |
| ------------ | -------------- | ----------------- |
| Host entry `@pl.jit.host` | Iterate over `pld.world_size()` ranks | Each rank's input and output slices and its index |
| Per-device `@pl.jit` | Schedule the work on one device | Two 8 × 8 tensors and an integer for `add_rank` |
| InCore function `@pl.jit.incore` | Cast the index to FP32 and add it to each element | The result written to this rank's output slice |

In an A2/A3 simulator environment with distributed execution enabled, run these commands from the repository root. The first stops after compilation. The second executes and checks the result.

```bash
python examples/distributed/01_hello_rank.py -p a2a3sim -d 0,1 --compile-only
python examples/distributed/01_hello_rank.py -p a2a3sim -d 0,1
```

The script generates random inputs. It checks `y[0] = x[0]` and `y[1] = x[1] + 1`. For example, if the top-left values are 2 and 3, the corresponding outputs should be 2 and 4. The script compares every element before printing `OK`.

**Changing the device list alone is a common mistake.** This example fixes the rank count at two. The first tensor dimension and the length of the device list must agree. For a variable number of devices, see [dynamic rank counts](../distributed/12-dynamic_rank_count.md). To trace the three functions in a call, see the [three-level programming model](../distributed/07-programming_model.md) and [distributed execution](../distributed/03-execution.md).

## Collective communication

Now both devices need a global result. If rank 0 has 2 at a given position and rank 1 has 3, both should end up with 5 at that position. This operation is an **AllReduce**. Choose a collective based on where the data should end up.

| Desired result | Collective | Two-rank example |
| -------------- | ---------- | ---------------- |
| The same source data on each device | [Broadcast](../distributed/17-broadcast.md) | Broadcasting 2 from rank 0 gives both ranks 2 |
| Every slice on each device | [AllGather](../distributed/18-allgather.md) | Both receive `[2, 3]` in rank order |
| The complete reduced result on each device | [AllReduce](../distributed/16-allreduce_reveal.md) | Both receive `2 + 3 = 5` |
| Each device keeps its part of a reduced result | [ReduceScatter](../distributed/19-reduce_scatter.md) | Summing `[2, 4]` and `[3, 6]` gives rank 0 the value 5 and rank 1 the value 10 |
| Each destination receives a different slice from each sender | [AllToAll](../distributed/20-all_to_all.md) | With the same two input rows, the results are `[2, 3]` and `[4, 6]` |

### What does an AllReduce read and write?

The [built-in AllReduce example](../../../../examples/distributed/11_allreduce_reveal.py) processes one row of 64 FP32 values per device. The host allocates two communication windows. The ranks exchange values through `data` and coordinate progress through `signal`. This excerpt from `reduce_step` fixes the mode to `mesh` and shows the InCore transfers.

```python
local = pl.load(x, [0, 0], [1, SIZE])
data = pl.store(local, [0, 0], data)
data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, mode="mesh")
recv = pl.load(data, [0, 0], [1, SIZE])
pl.store(recv, [0, 0], y)
```

1. Stage the local input `x` into the data window. Other ranks cannot see a value that only lives in a local tile.
2. All ranks request the same sum. After the call, `data` holds the reduced result.
3. Load the result from the window and write it to `y`. Storing `local` from step 1 here would copy the original local input instead.

This two-rank InCore example uses an INT32 signal window of shape `[2, 1]`. When you select `ring`, the example's factory also changes the signal layout. Host orchestration, per-device orchestration and InCore calls each have their own signal requirements. Check the [collective constraints](../distributed/01-collectives.md) and [window guide](../distributed/08-window_buffer.md) before switching modes.

```bash
python examples/distributed/11_allreduce_reveal.py -p a2a3sim -d 0,1 --mode mesh
python examples/distributed/11_allreduce_reveal.py -p a2a3sim -d 0,1 --mode ring
```

In each run, compare every rank with `x.sum(dim=0)` for that run's inputs, allowing for small differences in floating-point summation order. If a run stalls, check that every rank enters the same collectives in the same order, then check the signal shape and initialization. See [distributed debugging](../distributed/04-debugging.md) and the [`allreduce` argument checks](../../../../python/pypto/language/distributed/op/tensor_ops.py).

---

[Previous Task orchestration and parallelism](dsl-tasks.md) · [Architecture](../../index.md) · [Next IR · Intermediate representation](ir.md)
