---
hide:
  - footer
---

# Ascend backend

The [introductory example](../entry-points.md) expresses addition as `pl.add(a, b)`. On Ascend, the compiler also needs to know which core will do the work, where to put the data and when a read can start. The backend supplies those chip details, so the compiler needs a target while running the passes.

Keep `add` and the three tensors from the example. Replace the compile step with these lines to select the A2/A3 simulator explicitly.

```python
from pypto.backend import BackendType
from pypto.runtime import ExecutionMode, RunConfig

cfg = RunConfig(backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.SIM)
compiled = add.compile(a, b, out, config=cfg)
print(compiled.platform)  # a2a3sim
```

`backend_type` selects the chip's instructions and resource limits. `execution_mode` selects simulation or a physical device. Use `Ascend910` for A2/A3 and `Ascend950` for A5. When changing chip families, select the new target and compile again. See [compilation options](../execution/00-compile.md) and the [passes added by the Ascend backend](../../../../src/backend/ascend/ascend_lowering_passes.cpp).

## AIC and AIV

**Elementwise addition and matrix multiplication use different compute units.** The vector core (AIV) handles elementwise addition. The matrix core (AIC) handles matrix multiplication. Open `compiled.output_dir` for the addition and look under `kernels/aiv/` for the ordinary vector kernel. A calculation like `a @ b + bias` can use both kinds of core.

Here is the compute region from `mixed_matmul_bias` in the [mixed kernel example](../../../../examples/kernels/09_mixed_kernel.py). It has `M = 128` and produces 128 rows and 128 columns.

```python
acc = pl.matmul(a, b, out_dtype=pl.FP32)
for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
    half = pl.aiv_shard(acc)
    row = lane * (M // 2)
    out[row : row + M // 2, :] = pl.add(half, bias[row : row + M // 2, :])
```

The AIC computes the matrix product `acc`. Two AIVs split the rows. Lane 0 handles rows 0–63 and lane 1 handles rows 64–127. `pl.aiv_shard(acc)` selects the current AIV's half. The bias and output slices must move with `row` as well. If only the bottom half has the wrong bias, check that the second AIV reads the last 64 rows.

The [mixed kernel tutorial](../tutorials/03-mixed-kernel.md) also splits work by columns. [Cluster architecture](../../reference/pto-isa/00-cluster_architecture.md) explains how the cores cooperate. [Mixed kernel expansion](../../dev/passes/26-expand_mixed_kernel.md) shows the resulting IR.

## L1, L0 and UB

Elementwise addition loads data from global memory (GM) into the vector core's unified buffer (UB), operates on tiles there and stores the result back to GM. PyPTO calls this space `Vec`. Matrix multiplication stages the inputs through L1, then places the left and right operands in separate L0 buffers.

| PyPTO name | Location | Contents in these examples |
| ---------- | -------- | -------------------------- |
| `Mat` | L1 | Matrix tiles loaded from global memory |
| `Left`, `Right` | L0A, L0B | Left and right matrix operands |
| `Acc` | L0C | Accumulated matrix product |
| `Vec` | UB | Vector inputs, temporary values and results |

Match the table to this excerpt from [64 × 64 matrix multiplication](../../../../examples/basics/05_matmul.py).

```python
tile_a_l1 = pl.load(a, [0, 0], [64, 64], target_memory=pl.MemorySpace.Mat)
tile_b_l1 = pl.load(b, [0, 0], [64, 64], target_memory=pl.MemorySpace.Mat)
tile_a_l0a = pl.move(tile_a_l1, target_memory=pl.MemorySpace.Left)
tile_b_l0b = pl.move(tile_b_l1, target_memory=pl.MemorySpace.Right)
tile_c_l0c = pl.matmul(tile_a_l0a, tile_b_l0b)
pl.store(tile_c_l0c, [0, 0], c)
```

`pl.load` reads matrix tiles from global memory. `pl.move` transfers them on chip. The result of `pl.matmul` lands in `Acc`. If a hand-written tile program reports the wrong operand spaces for matrix multiplication, check whether you passed both `Mat` tiles directly to `pl.matmul` and skipped the two `pl.move` calls.

See [memory and data movement](../language/03-memory.md) and [tile memory space inference](../../../../src/ir/transforms/infer_tile_memory_space_pass.cpp).

## Instruction synchronization

Why does a single addition task need synchronization? Different pipelines on the same core handle loads, computation and stores. The addition must wait until its inputs arrive. Later operations must also avoid overwriting a result while a store is still reading it.

After a full build of the addition at the top of this page, inspect the synchronization strategy PyPTO requested from PTOAS. Append these lines after `compiled = add.compile(...)`.

```python
import json

for path in (compiled.output_dir / "ptoas").glob("*.json"):
    info = json.loads(path.read_text())
    print(path.name, info["sync_strategy"], info["ptoas_flags"])
```

For the default addition, expect `event` and `--enable-insert-sync`. PyPTO passes the policy to PTOAS, which inserts synchronization during kernel code generation. These fields record compile options. To inspect the emitted code, open the matching `.cpp` file. The `BUFID` strategy requires A5, so check the target before switching.

For ordering between distinct tasks, inspect [task dependencies](../tasks/00-model.md). If data movement and computation within one kernel interfere, check [synchronization resources](../../dev/backend/01-sync_resources.md), [strategy validation](../../../../python/pypto/backend/_sync_strategy.py) and the [hardware resource definitions](../../../../src/backend/ascend/ascend_sync_resources.cpp).

## Memory capacity

A 128 × 128 FP32 tile takes `128 × 128 × 4 = 65,536` bytes, or 64 KiB. If two inputs and one output occupy independent UB buffers at the same time, they need 192 KiB. That exceeds the current A2/A3 backend's budget for one AIV.

Query your installed PyPTO without connecting a device. The three columns show the backend name, UB capacity per AIV and L0C capacity per AIC. Both capacities are in KiB.

<!-- doctest: run -->
```python
from pypto import ir
from pypto.backend import Backend910, Backend950

for target in (Backend910.instance(), Backend950.instance()):
    ub = target.get_mem_size(ir.MemorySpace.Vec)
    acc = target.get_mem_size(ir.MemorySpace.Acc)
    print(target.get_type_name(), ub // 1024, acc // 1024)
```

The current [chip resource definitions](../../../../src/backend/common/soc.cpp) give `910 184 128` and `950 240 256`. These are compiler budgets. The UB figures already exclude the reserved region at the top. A single core cannot pool its capacity with other cores on the chip.

**How does the introductory addition fit?** The three Python tensors live in global memory. On-chip usage depends on the tiles that need storage at the same time. After the last read of an input tile, the compiler may reuse its space if the instruction allows the result to overwrite that input. Inspect addresses and lifetimes in the [memory map](../tools/02-memory-map.md) to check the actual reuse.

For an overflow, look for large tiles with overlapping lifetimes and space reserved for cross-core communication. Processing 128 rows in two chunks of 64 reduces one tile from 64 KiB to 32 KiB. Remember to start the second load and store at row 64. See the [address allocator](../../../../src/ir/transforms/allocate_memory_addr_pass.cpp) and the capacity tests for [910](../../../../tests/ut/backend/test_backend_910.py) and [950](../../../../tests/ut/backend/test_backend_950.py).

---

[Previous Compilation](build.md) · [Architecture](../../index.md) · [Next Compiler debugging and analysis](debug.md)
