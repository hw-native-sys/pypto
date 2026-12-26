# Collectives

This page covers the six built-in collectives and when to use each algorithm.
All collectives are **synchronous** across ranks — every rank must call the same
collective with identically shaped signal tensors, or the program hangs or
silently corrupts data.

In a HOST orchestrator, each blocking `pld.tensor.*` collective is submitted
as one Group across the participating workers. All ranks see the same dispatch
order even when one rank's input is late. Independent collectives may run in
either order. Sharing a communication domain alone creates no dependency.
See [asynchronous dispatch](03-execution.md) for ordering across runs.

> **Note:** the code blocks below are illustrative sketches — each shows
> only the primitive calls relevant to that collective and omits setup
> (`my_rank`/`nranks` derivation, buffer allocation, input staging). They
> are not meant to run as-is. For runnable versions, see [Runnable
> Examples](#runnable-examples) below.

## AllReduce

Every rank contributes its local data; every rank receives the reduced
result (`op=` selects `Sum`, `Max`, `Min`, or `Prod`).

```python
# Host orchestrator — simplest form (compiler synthesizes signal).
data = pld.tensor.allreduce(data, op=pld.ReduceOp.Sum)  # mesh mode, in-place

# InCore kernel — explicit signal.
data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, mode="mesh")
data = pld.tensor.allreduce(data, ring_signal, op=pld.ReduceOp.Sum, mode="ring")

# Host orchestrator — spread one call across 4 AIV cores per rank.
data = pld.tensor.allreduce(data, op=pld.ReduceOp.Sum, core_num=4)
```

### Mesh Mode

- O(N) remote traffic per step — every rank reads every peer
- A ready barrier and one read-complete barrier per chunk, with a separate signal lane per block
- Works with `pl.dynamic("NR")`
- Best for small messages and low latency

### Ring Mode

- 2(P-1) steps: reduce-scatter + allgather
- O(N/P) remote traffic per step. The HOST and CHIP kernels push to the right neighbour.
- InCore signal `[2 × (NR − 1), NR]`, HOST signal `[2 × (NR − 1) + 1, NR*S]`
- For a static InCore rank count, use a factory function. An outer
  Python function takes `nr`/`size`, derives `total_rounds = 2 * (nr - 1)`,
  and defines the program inside its own body, so `[total_rounds, nr]`
  becomes a compile-time constant.
- Both decorator families support this. `@pl.program` / `@pl.function`
  snapshot the defining frame's locals at decoration time. The `@pl.jit`
  family folds closure constants into the source it regenerates, so a factory
  constant referenced in a HOST orchestrator body resolves the same way. See
  `collectives/test_l3_tensor_allreduce_ring_intrinsic.py` in [Runnable
  Examples](#runnable-examples) for the class form.
- Best for large messages (>16 KiB) and high bandwidth

| Aspect | Mesh | Ring |
| ------ | ---- | ---- |
| Remote traffic per step | O(N) — every rank reads every peer | O(N/P) — each rank exchanges one chunk per step |
| Barrier rounds | Ready, then read-complete per chunk | 2(P-1) — reduce-scatter + allgather phases |
| Best for | Small messages, low latency | Large messages, high bandwidth |

Try `mode="ring"` when the payload exceeds ~16 KiB and mesh bandwidth plateaus.

### Multi-core (`core_num`)

`core_num` sets the number of AIV blocks **per rank** for both mesh and ring
in HOST or CHIP orchestration (up to 16 ranks). Blocks start together and
receive consecutive tiles in round-robin order. The default tile holds 256 elements.
On Ascend 910 (A2/A3), HOST mesh FP32 `Sum` uses 4,096 elements per tile
when the logical tensor size is known at compile time, is at least 64 KiB
and provides at least 16 KiB per block. Ring and CHIP keep 256-element tiles.

In CHIP orchestration (`@pl.jit`), the collective runs as one task between
the producer and consumer. Both windows must be contiguous and fully valid.

```python
# HOST or CHIP orchestration with separate data and INT32 signal windows.
# With NR ranks, allocate signal as [NR, 4] or wider.
data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, core_num=4)

# Alternatively, FP32 ring with 4 ranks and a [7, 16] INT32 ring_signal.
data = pld.tensor.allreduce(data, ring_signal, mode="ring", core_num=4)
```

- Use a Python `int` (default `1`). Both CHIP modes also accept a runtime
  width, e.g. `core_num=width` for a `width: pl.Scalar[pl.INT16]` parameter.
  Ensure any cast to INT16 fits and use the same width on every rank.
  The compiler rejects nonpositive constants, including folded expressions.
  A nonpositive value known only at runtime leaves each input unchanged.
  Keep positive widths within the target's AIV capacity and reserve enough
  signal lanes for the largest planned width.
- For mesh, pass a zero-initialized INT32 signal of shape `[NR, S]` with constant
  `S >= core_num`. A single block can also use `[NR]`. Ordered calls may
  reuse the signal. Only HOST mesh can omit it, including in loops.
- For HOST and CHIP ring, use a zero-initialized INT32 signal with shape
  `[2*(NR-1)+1, NR*S]`, where `2 <= NR <= 16` and `S >= core_num`. Each
  block uses its own `NR` columns in each row.
  CHIP requires a static ring signal shape. A signal with too few rows causes
  the dispatch to fail. HOST requires a compile-time width in both modes.
- InCore requires `core_num=1`. Calling an
  InCore collective in a multi-block `pl.spmd` launch would repeat the entire
  collective in each block, so the compiler rejects it.

See `tests/st/distributed/collectives/test_l2_tensor_allreduce.py` for a
complete CHIP example.

### Mutation

`target: InOut` — data is both read (as the reduction input) and written (as
the reduced result). All ranks must pass identically shaped `target` tensors.

### Supported ReduceOp

Mesh on all three paths and InCore ring support `Sum`, `Max`, `Min` and
`Prod` on FP16 or FP32. HOST and CHIP ring support only FP32 `Sum`. Every rank
must agree on the reduction and mode.

## Barrier

Cross-rank barrier — blocks until all ranks arrive.

```python
# signal: pld.DistributedTensor[[NR, 1], pl.INT32], freshly allocated.
signal = pld.tensor.barrier(signal)
```

Uses a self-clearing credit barrier (`AtomicAdd(+1)` / `Ge(1)` with a reset
epilogue), so one signal buffer is reusable across back-to-back calls.

## Broadcast

Broadcast root rank's data to all ranks.

```python
# Root stages data before the call.
if my_rank == ROOT_RANK:
    data = pl.store(local, [0, 0], data)
data = pld.tensor.broadcast(data, signal, root=ROOT_RANK)
# Every rank now holds root's data in data[0, 0:SIZE].
```

Root must stage data before the call; non-root slots are ignored on input.
After the call, every rank holds root's data.
HOST FP32 Broadcast follows the same tile selection rule as HOST mesh FP32
`Sum`, using the entire logical tensor on one rank.

## AllGather

Push-based all-gather — every rank pushes its local chunk, every rank receives
the full gathered matrix.

```python
# Stage buffer: this rank's [1, SIZE] chunk (push source).
stage_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
stage = pld.window(stage_buf, [1, SIZE], dtype=pl.FP32)
stage = pl.store(local_input, [0, 0], stage)

# Result buffer: gathered [NR, SIZE] (push target).
data_buf = pld.alloc_window_buffer(NR * SIZE * pl.FP32.get_byte())
data = pld.window(data_buf, [NR, SIZE], dtype=pl.FP32)
sig_buf = pld.alloc_window_buffer(NR * pl.INT32.get_byte())
sig = pld.window(sig_buf, [NR], dtype=pl.INT32)

data = pld.tensor.allgather(stage, data, sig)
# data[src, :] now holds rank src's chunk for every src.
```

`local_data` and `target` **must be different** window buffers. The stage buffer
is the per-rank push source; the target buffer receives the gathered `[NR, SIZE]`
result.

## ReduceScatter

Reduce-scatter: every rank stages all NR chunks, receives its own reduced chunk.

```python
# One HOST block can use [NR]. For multiple blocks use [NR, core_num] or wider.
sig_buf = pld.alloc_window_buffer(NR * pl.INT32.get_byte())
sig = pld.window(sig_buf, [NR], dtype=pl.INT32)

# Stage all NR chunks into data[NR, SIZE].
for j in pl.range(nranks):
    data = pl.store(chunk_j, [j, 0], data)
data = pld.tensor.reduce_scatter(data, sig, op=pld.ReduceOp.Sum)
# data[my_rank, 0:SIZE] holds this rank's reduced chunk.
```

HOST FP32 ReduceScatter `Sum` applies the same threshold to **one output row**.
For example, with four blocks on Ascend 910, a `[2, 8192]` FP32 view has
64 KiB in total but only 32 KiB per row. Broadcast uses 4,096-element tiles
for this view and ReduceScatter uses 256-element tiles.

## AllToAll

Personalized all-to-all exchange — every rank sends a distinct chunk to every
peer and receives a distinct chunk from every peer.

```python
# Stage buffer: push source, [NR, SIZE] with per-destination chunks.
stage_buf = pld.alloc_window_buffer(NR * SIZE * pl.FP32.get_byte())
stage = pld.window(stage_buf, [NR, SIZE], dtype=pl.FP32)
for dest in pl.range(nranks):
    stage = pl.store(chunk_for_dest, [dest, 0], stage)

# Result buffer: push target, [NR, SIZE].
data_buf = pld.alloc_window_buffer(NR * SIZE * pl.FP32.get_byte())
data = pld.window(data_buf, [NR, SIZE], dtype=pl.FP32)
sig_buf = pld.alloc_window_buffer(NR * pl.INT32.get_byte())
sig = pld.window(sig_buf, [NR], dtype=pl.INT32)

data = pld.tensor.all_to_all(stage, data, sig)
# data[src, :] holds the chunk received from rank src.
```

### Calling from a CHIP pipeline

Call `pld.tensor.all_to_all` directly in `@pl.jit` to keep compute, exchange and
consumption in one CHIP dispatch per rank. The exchange runs as one AIV task.
The stage and consume steps below are `@pl.jit.incore` functions.

```python
@pl.jit
def chip_pipeline(
    inp: pl.Tensor[[NR, SIZE], pl.FP32],
    stage: pl.InOut[pld.DistributedTensor[[NR, SIZE], pl.FP32]],
    target: pl.InOut[pld.DistributedTensor[[NR, SIZE], pl.FP32]],
    signal: pl.InOut[pld.DistributedTensor[[NR, 1], pl.INT32]],
    out: pl.Out[pl.Tensor[[NR, SIZE], pl.FP32]],
) -> None:
    stage = stage_step(inp, stage)
    target = pld.tensor.all_to_all(stage, target, signal)
    consume_step(target, out)
```

Use distinct input, target and signal buffers. CHIP accepts a local tensor or
a window as input. HOST requires an input window. Both paths use packed FP32
rows of shape `[NR, SIZE]`, a target window of the same shape and an INT32
signal window of shape `[NR]` or `[NR, 1]`. The communication domain must have
`NR` participants (1–16) with the same rank order for target and signal.
See `tests/st/distributed/collectives/test_l2_tensor_all_to_all.py` for the
complete pipeline.

## Choosing where to call AllReduce

| Where | Lowering | Mesh signal | Ring signal | When to use |
| ----- | -------- | ----------- | ----------- | ----------- |
| InCore (`@pl.jit.incore`) | `LowerCompositeOps` | `[NR, 1]` | `[2*(NR-1), NR]` | Fuse communication with computation inside one block |
| CHIP (`@pl.jit`) | `LowerL2TensorCollectives` | Explicit, one lane per block | `[2*(NR-1)+1, NR*S]` | Schedule a multi-core task inside a device pipeline |
| HOST (`@pl.jit.host`) | `LowerHostTensorCollectives` | Explicit or synthesized | `[2*(NR-1)+1, NR*S]` | Dispatch the collective across devices from the host |

For a custom protocol, write InCore loops using `notify`, `wait` and
`remote_load`. The tutorials below compare these loops with the builtins.

## Runnable Examples

Every collective above has a runnable counterpart under
`tests/st/distributed/` (paths below are relative to that directory). The
[tutorials](05-tutorials.md) are the user-facing counterparts that
build each collective by hand before the builtin is revealed:

| Collective | Tutorial step | Hand-rolled first? |
| ---------- | ------------- | ------------------ |
| barrier | [09-barrier](09-barrier.md) | yes (step 04, then reveal) |
| allreduce | [13-allreduce_mesh](13-allreduce_mesh.md) · [14-allreduce_two_phase](14-allreduce_two_phase.md) · [15-allreduce_ring](15-allreduce_ring.md) · [16-allreduce_reveal](16-allreduce_reveal.md) | yes (steps 08–11) |
| broadcast | [17-broadcast](17-broadcast.md) | yes (step 12, then reveal) |
| allgather | [18-allgather](18-allgather.md) | yes (step 13, then reveal) |
| reduce_scatter | [19-reduce_scatter](19-reduce_scatter.md) | yes (step 14, then reveal) |
| all_to_all | [20-all_to_all](20-all_to_all.md) | yes (step 15, then reveal) |

| Collective | InCore hand-rolled | InCore composite | HOST builtin |
| ---------- | ------------------ | ---------------- | ------------ |
| allreduce | `collectives/test_l3_allreduce.py` | `collectives/test_l3_tensor_allreduce_intrinsic.py` | `test_l3_host_tensor_allreduce.py` |
| allreduce (ring) | `collectives/test_l3_allreduce_ring.py` | `collectives/test_l3_tensor_allreduce_ring_intrinsic.py` | `test_l3_host_tensor_allreduce_ring.py` |
| barrier | — | `collectives/test_l3_tensor_barrier_intrinsic.py` | `test_l3_host_tensor_barrier.py` |
| broadcast | `collectives/test_l3_broadcast.py` | `collectives/test_l3_tensor_broadcast_intrinsic.py` | `test_l3_host_tensor_broadcast.py` |
| allgather | `collectives/test_l3_allgather.py` | `collectives/test_l3_tensor_allgather_intrinsic.py` | `test_l3_host_tensor_allgather.py` |
| reduce_scatter | `collectives/test_l3_reduce_scatter.py` | `collectives/test_l3_tensor_reduce_scatter_intrinsic.py`, `collectives/test_l3_tensor_reduce_scatter_chunked.py`, `collectives/test_l3_tensor_reduce_scatter_runtime_size.py` | `test_l3_host_tensor_reduce_scatter.py` |
| all_to_all | `collectives/test_l3_all_to_all.py` | `collectives/test_l3_tensor_all_to_all_intrinsic.py` | `test_l3_host_tensor_all_to_all.py` |

## See Also

- [00-model](00-model.md) — Quickstart and model vocabulary
- [02-primitives](02-primitives.md) — The substrate beneath the collectives
- [04-debugging](04-debugging.md) — Common failure patterns
