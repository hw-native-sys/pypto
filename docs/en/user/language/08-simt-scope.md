# SIMT User Manual

## 1. Background and use cases

On A5, `pl.simt_scope` runs scalar Python DSL operations across a thread block
within an AIV kernel. Each thread can compute its own indices, take its own
branch, and access individual elements in GM or Vec. Typical uses include
irregular indexing, warp compaction, and counters updated by multiple threads.
Use Tile operations for bulk data movement and compare with RegScope or Tile
operations when both models can express a regular computation.

The outer program assigns work across AIV cores. Within one AIV invocation,
each `simt_scope` runs one thread block. For `dims=(32, 1, 1)`, the block has
one warp of 32 lanes. Each thread uses its X coordinate to choose a column.

```text
Outer program → AIV invocation → SIMT block → warp → lane
```

| Work pattern | Starting point |
| ------------ | -------------- |
| Bulk data movement and regular operations on blocks of elements | Tile operations |
| Fixed-width vector computations with explicit register operations | RegScope |
| Per-thread branches, irregular indices or contended scalar updates | SIMT |

[Scopes](04-scopes.md) · [RegScope](07-reg-scope.md)

## 2. Quickstart

### 2.1 Write a copy operator

Each of the 32 threads owns one column. It copies that column only when
`tid < valid`. Pass an initialized destination and an integer `valid` in
`[0, 32]`. For `valid=13`, columns 0 through 12 are copied and columns 13
through 31 retain their input values. `InOut` declares that the destination
carries these existing values into the call.

```python
import argparse

import pypto.language as pl
import torch
from pypto.backend import BackendType
from pypto.runtime import ExecutionMode, RunConfig


@pl.jit.aiv
def copy_aiv(
    src: pl.Tensor[[1, 32], pl.FP32],
    dst: pl.InOut[pl.Tensor[[1, 32], pl.FP32]],
    valid: pl.Scalar[pl.INT32],
):
    with pl.simt_scope(dims=(32, 1, 1)):
        tid = pl.simt.thread_idx(pl.simt.Axis.X)
        if tid < valid:
            value = pl.simt.load(src, (0, tid))
            pl.simt.store(dst, (0, tid), value)
    return dst


@pl.jit
def copy(
    src: pl.Tensor[[1, 32], pl.FP32],
    dst: pl.InOut[pl.Tensor[[1, 32], pl.FP32]],
    valid: pl.Scalar[pl.INT32],
):
    return copy_aiv(src, dst, valid)
```

### 2.2 Compile and run

Append the following code to the same file and save it as `simt_copy.py`.
Use an activated PyPTO environment with the A5 toolchain and PyTorch.
[Installation](../01-installation.md)

```python
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int)
    args = parser.parse_args()

    config = RunConfig(
        backend_type=BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        device_id=0 if args.device is None else args.device,
        save_kernels_dir="build/simt-copy",
    )
    compiled = copy.compile(config=config)
    if args.device is None:
        print("Generated sources in build/simt-copy")
    else:
        valid = 13
        src = torch.arange(32, dtype=torch.float32).reshape(1, 32)
        dst = torch.full_like(src, -1)
        compiled(src, dst, valid, config=config)
        torch.testing.assert_close(dst[:, :valid], src[:, :valid], rtol=0, atol=0)
        torch.testing.assert_close(dst[:, valid:], torch.full_like(dst[:, valid:], -1), rtol=0, atol=0)
        print("PASS: copied prefix and preserved tail")
```

The first command generates sources with `copy.compile()`. The queue passes
its allocated card through `--device`, and the script sets `RunConfig.device_id`
before executing the numerical checks.

```bash
python simt_copy.py
task-submit --device auto --run 'python simt_copy.py --device "$TASK_DEVICE"'
```

For a larger copy using pitched views, see the [strided GM copy example](../../../../examples/a5/04_simt_strided_copy.py).

### 2.3 From copy to gather

Keep each thread's destination and change its source column from `tid` to
`indices[0, tid]`. Make a copy of `simt_copy.py`, keep the imports and
replace both functions with the following definitions.

```python
@pl.jit.aiv
def gather_aiv(
    src: pl.Tensor[[1, 32], pl.FP32],
    indices: pl.Tensor[[1, 32], pl.INT32],
    dst: pl.InOut[pl.Tensor[[1, 32], pl.FP32]],
    valid: pl.Scalar[pl.INT32],
):
    with pl.simt_scope(dims=(32, 1, 1)):
        tid = pl.simt.thread_idx(pl.simt.Axis.X)
        if tid < valid:
            col = pl.simt.load(indices, (0, tid))
            if col >= 0:
                if col < 32:
                    value = pl.simt.load(src, (0, col))
                    pl.simt.store(dst, (0, tid), value)
    return dst


@pl.jit
def gather(
    src: pl.Tensor[[1, 32], pl.FP32],
    indices: pl.Tensor[[1, 32], pl.INT32],
    dst: pl.InOut[pl.Tensor[[1, 32], pl.FP32]],
    valid: pl.Scalar[pl.INT32],
):
    return gather_aiv(src, indices, dst, valid)
```

Keep the argument parser and `RunConfig`. Replace everything from
`compiled = copy.compile(...)` onward with this code, indented one level
inside the main guard.

```python
compiled = gather.compile(config=config)
if args.device is not None:
    src = torch.arange(32, dtype=torch.float32).reshape(1, 32)
    indices = torch.zeros((1, 32), dtype=torch.int32)
    indices[0, :6] = torch.tensor([3, 0, 3, 2, -1, 32], dtype=torch.int32)
    dst = torch.full_like(src, -1)
    compiled(src, indices, dst, 6, config=config)
    expected = torch.full_like(src, -1)
    expected[0, :4] = torch.tensor([3.0, 0.0, 3.0, 2.0])
    torch.testing.assert_close(dst, expected, rtol=0, atol=0)
```

```text
tid                 0   1   2   3   4   5   6..31
indices[0, tid]     3   0   3   2  -1  32       0
dst[0, tid]         3   0   3   2  -1  -1      -1
```

Threads 0 and 2 both read column 3 and write separate columns, so they need
no atomics. The `tid < valid` guard controls who reads an index. The next
checks protect the source access. Threads 4 and 5 have invalid indices and
threads 6 onward fall outside the prefix. These destinations retain -1.

## 3. Programming model

### 3.1 From copying a column to updating a Tile

Read the Quickstart from the perspective of thread 12. It enters the
`with` body with `tid=12`. When `valid=13`, it copies column 12. Thread 13
runs the same code, finds the condition false and skips both memory accesses.
**You write the program for one thread. Every thread in the block runs it
with its own coordinates.** Thread 12 owns column 12 because you wrote
`(0, tid)` in the load and store.

Now consider the [mixed row update](../../../../examples/a5/03_simt_row_update.py).
The input has 8 rows of 64 columns. Add 1 to each input, scale the first 33
columns by a per-row factor, keep the initial `seed` in the remaining
columns, then add 2 to the entire Tile. The example implements this in two ways.

- SIMD (single instruction, multiple data) uses a vector mask to select
  which columns to write in each row.
- SIMT (single instruction, multiple threads) lets each thread test its own
  column. Here is the `USE_SIMT=True` branch after the outer Tile operations
  have prepared the three inputs.

```python
with pl.simt_scope(dims=(64, 8, 1)):
    col = pl.simt.thread_idx(pl.simt.Axis.X)
    row = pl.simt.thread_idx(pl.simt.Axis.Y)
    if col < valid:
        value = pl.simt.load(values, (row, col))
        scale = pl.simt.load(scale_row, (0, row))
        pl.simt.store(previous, (row, col), value * scale)
```

### 3.2 How the outer program, AIV and SIMT work together

Read the row update from the top down. The outer `@pl.jit` selects the data
for each call. The `@pl.jit.aiv` function organizes transfers and computation
on a vector core. Inside `simt_scope`, each thread runs the scalar program
in Section 3.1. Follow column 32 of row 0 through the call.

```text
@pl.jit  row_update
└── @pl.jit.aiv  row_update_kernel
    ├── Tile   GM → Vec     values, scale_row, previous
    ├── pl.simt_scope(dims=(64, 8, 1))
    │   └── 1 block · 512 threads
    │       ├── warp 0  → row 0, columns  0..31
    │       ├── warp 1  → row 0, columns 32..63
    │       │   └── lane 0 → thread 32 → previous[0, 32]
    │       └── warps 2..15 → rows 1..7
    └── Tile   Vec → GM     dst = previous + 2, snapshot = saved
```

If the caller passes a view of rows 8 through 15, a load at `(0, 32)`
already selects `(8, 32)` in the parent. The slice carries that offset.
Do not add another offset derived from `block_idx` or the physical core ID
`veccore_id()`. The outer program's partitioning determines task indices.

The [Ascend C hybrid programming model](https://asc.gitcode.com/api/SIMT-API/SIMD_SIMT_hybrid_programming_intro/programming_model.html)
calls the set of thread blocks in a launch a grid. In PyPTO the outer
program divides the data among AIV invocations. Each time an AIV reaches
`simt_scope`, `dims` specifies the shape of the current thread block.
Increasing Y adds threads to that block. The outer program still controls
the division of work across cores. In Ascend C hybrid programming, the number
of AIV cores launched determines the grid X extent (up to 65,535). Y and Z
are both 1. Blocks can execute in any order.

| Level | What determines it | How it applies to the row update |
| ----- | ------------------ | -------------------------------- |
| Grid | The outer launch configuration. Query its size and the block coordinates with `grid_dim` and `block_idx`. | If the caller already passed a slice, index from its origin to avoid applying a block offset twice. |
| Thread block | `dims=(64, 8, 1)`. Query each extent with `block_dim`. | 512 threads share local Tiles on this AIV. |
| Warp | Hardware schedules groups of 32 consecutive linear thread IDs. | 16 warps cover the block, two per row. |
| Thread and lane | `thread_idx` gives coordinates in the block. `lane_id()` gives the position in the warp. | Each thread has private scalars. Every warp has its own lane 0. |

### 3.3 From thread coordinates to warps

X varies fastest in `dims=(X, Y, Z)`. For coordinates `(x, y, z)`, the
linear thread ID in the block is `linear = x + X * (y + Y * z)`. The warp
index is `linear // 32` and the lane ID is `linear % 32`. Mapping X to
columns and Y to rows gives a block of `(64, 8, 1)` for a Tile of shape
`[8, 64]`. All indices start at zero.

```text
Block (64, 8, 1)
├─ row 0 ─┬─ warp  0   threads   0..31    lanes 0..31   columns  0..31
│         └─ warp  1   threads  32..63    lanes 0..31   columns 32..63
├─ row 1 ─┬─ warp  2   threads  64..95    lanes 0..31   columns  0..31
│         └─ warp  3   threads  96..127   lanes 0..31   columns 32..63
⋮
└─ row 7 ─── warps 14, 15
```

### 3.4 Assigning elements to threads

Choose a writer for each output, then identify the inputs that writer needs.
For the same `[8, 64]` Tile, set `row=y` and distribute columns along X.
All three mappings cover 512 elements.

| Block | Columns per thread | Work per row |
| ----- | ------------------ | ------------ |
| `(64, 8, 1)` | `x` | Two warps handle 32 columns each |
| `(32, 8, 1)` | `x` and `x + 32` | One warp covers a row in two iterations |
| `(1, 8, 1)` | All columns in sequence | One thread per row for sequential dependencies |

In the second mapping, thread 0 owns columns 0 and 32. With `valid=33` it
updates both, while thread 1 updates only column 1. Iterate over valid
columns with `pl.range(x, valid, 32)` to guard each access. Changing only
`dims` and keeping the original single store would miss column 32.

**Grouping threads and assigning elements are independent choices.**
With `(16, 3, 1)`, warp 0 covers two rows of 16 threads each and warp 1
has just 16 threads. To copy 80 elements with these 48 threads, iterate
over element indices with `pl.range(linear, 80, 48)`. Thread 0 handles 0
and 48, thread 31 handles 31 and 79, and thread 32 only handles 32. Each
thread keeps its coordinates and lane ID as the element index changes.

### 3.5 How a warp executes a branch

The active lanes in a warp execute the same instruction together. When
threads take different paths, hardware executes the paths in turn, masking
lanes that do not take the current path. This is called warp divergence.
Trace three adjacent elements of row 0 with `valid=33`.

| Column | Warp / lane | At `if col < valid` | Element of `previous` at scope exit |
| ------ | ----------- | ------------------- | ----------------------------------- |
| 31 | 0 / 31 | All 32 lanes in warp 0 write | `(src[0, 31] + 1) * scales[0, 0]` |
| 32 | 1 / 0 | Only lane 0 in warp 1 writes | `(src[0, 32] + 1) * scales[0, 0]` |
| 33 | 1 / 1 | Skips the load and store | `seed[0, 33]` |

All 32 threads in warp 1 launched, yet only one multiplies. With `valid=32`,
the entire warp skips the branch. A multiple of 32 threads fills the final
warp. The data and condition determine how many lanes remain active inside
a branch. When possible, map neighboring threads to the same path.

### 3.6 From GM to private scalars and back to a Tile

| Object | Who can access it | How the value travels |
| ------ | ----------------- | --------------------- |
| GM Tensor | Calls and threads holding views of that storage | The caller manages storage. Aliases of the same element observe updates. |
| Vec Tile | Threads in the block share the captured local storage | The outer code creates the Tile and uses its updated binding after the scope. |
| Outer scalar `valid` | Each thread reads the input value | Reassignment inside the scope changes only that thread's local value. |
| Local scalar `value` | The thread that defines it | Use warp collectives for exchange or store to a Tensor or Tile for later use. |

When 32 threads each add two scalars, they produce 32 private results.
Choose a destination for each result that must survive the scope. For input
from RegScope, store the register values to a Vec Tile first and read it
in a subsequent SIMT scope. SIMT cannot capture RegScope registers directly.

In the Quickstart, threads access elements of the `src` and `dst` Tensors
directly in global memory (GM). In the row update, outer Tile operations
stage data in the AIV's unified buffer (UB), exposed as `pl.Mem.Vec`.
Threads in the block access the same local Tiles. Entering the scope
does not copy a Tile for each thread.

```text
GM              Vec / UB                  SIMT (col < valid)
src    ──load─→ values = src + 1 ──load─→ value ─┐
scales ──load─→ scale_row        ──load─→ scale ─┴→ value * scale
seed   ──load─→ previous[row, col] ←───────store──────────┘
                    │
dst    ←─store── previous + 2
```

Suppose `src[0, 32]=3`, `scales[0, 0]=5` and every element of `seed` is -1.
Thread 32 loads private scalars 4 and 5 from two Tiles and writes 20 to
`previous[0, 32]`. Thread 33 skips the write. Adding 2 to the entire Tile
outside the scope gives `dst[0, 32]=22` and `dst[0, 33]=1`. The example
also assigns `saved = previous` before the update, so `snapshot` retains
the original Tile values. Tensor aliases observe updates to shared GM storage.

### 3.7 Warp collectives and data exchange

All 32 lanes of one warp are active. Each holds an INT32 scalar
`v = (lane + 1) * 10`. Each row independently uses the original `v`.
Columns show the receiving lanes. Shuffles use the default width of 32.

```text
lane                       0    1    2    3    4    5    6    7   …   31
v                         10   20   30   40   50   60   70   80   …  320
                         ↓    ↓    ↓    ↓    ↓    ↓    ↓    ↓        ↓
shuffle_idx(v, 0)         10   10   10   10   10   10   10   10   …   10
shuffle_up(v, 1)          10   10   20   30   40   50   60   70   …  310
shuffle_down(v, 1)        20   30   40   50   60   70   80   90   …  320
shuffle_bfly(v, 1)        20   10   40   30   60   50   80   70   …  310
redux_add(v)            5280 5280 5280 5280 5280 5280 5280 5280   … 5280
```

- **Exchange.** Follow lane 2. `idx` reads 10 from lane 0, `up` reads 20
  from lane 1, `down` reads 40 from lane 3 and `bfly` reads 40 from lane
  `2 ^ 1 = 3`. Lane 0 reading up and lane 31 reading down keep their own
  values because the source falls outside the window. An inactive source
  inside the window gives an undefined result.
- **Vote.** `vote_ballot(v <= 30)` sets bits 0, 1 and 2, returning
  `0x00000007`. If only lanes 0 and 2 participate, it returns `0x00000005`.
  Lane 2 sees `0x00000003` from `lanemask_lt()` in both cases because that
  mask depends only on physical lane IDs.
- **Reduce.** `redux_add` sums the 32 values and returns 5280 to each
  participant. To add warp totals to a shared counter, choose one
  participating lane per warp to contribute. Having every lane contribute
  counts the same sum repeatedly. In Section 3.1 each row spans two warps,
  so a row sum requires combining two partial sums.

Threads in a row read the same scale and write distinct elements. No thread
reads another thread's update, so this scope needs no block barrier.
Section 6 covers dependencies between outer Tile operations and SIMT.

| Data dependency | Data flow |
| --------------- | --------- |
| One thread computes its own result | GM or Vec → scalar load → thread-private scalar computation → scalar store to GM or Vec. |
| Active lanes in one warp share scalar values | Producer lane's scalar → `shuffle_*` → consumer lane's scalar. A vote or reduction instead combines participating lanes and returns the result to those lanes. |
| Two warps in the same block exchange data | Producer thread stores to a shared Vec Tile → all threads reach `syncthreads()` → consumer thread loads the written element. |
| Two AIV invocations pass results | The producer writes to GM and the outer program orders the consumer after the producer. |

For example, if every thread calls `pl.simt.shuffle_idx(linear, 0)` with
its linear ID before the branch, threads in warp 0 get 0 and threads in
warp 1 get 32. Each warp reads its own lane 0. A reduction inside the
branch in warp 1 would include only column 32. A shuffle source must
be active and within the source window of the same warp. Section 6 shows
threads 0 and 32 exchanging results through Vec.

### 3.8 When can a thread read the final count?

Extend the row update with one counter per row, `counts[row]`, initialized
to zero. Each thread that updates a column increments its row's counter.
The thread handling column 0 of each row then reads the total.

For row 0 with `valid=33`, two warps contribute to one counter.

```text
warp 0   columns  0–31   32 atomic adds ─┐
                                         ├─ counts[0] → block barrier → thread 0 reads 33
warp 1   column  32       1 atomic add  ─┘
         columns 33–63    skip the add and still reach the barrier
```

1. **How does every increment count?** Ordinary stores suffice for distinct
   `previous[row, col]` elements. All valid columns in a row share one
   `counts[row]`. Use `pl.simt.atomic_add` to read, increment and write back
   in one indivisible update. This prevents two threads from reading the same
   old value and overwriting each other's contribution.
2. **How does the reader get the final count?** Thread 0 may finish its
   atomic add before thread 32 starts. Place `pl.simt.syncthreads()` after
   the `if col < valid` branch and before the `if col == 0` read. All 512
   threads across the eight rows must reach the barrier, including those
   that skipped the add.

If only an outer Tile operation consumes the count, there is no reader
inside the block and you can omit this barrier. The compiler schedules
pipeline synchronization from the scope's memory accesses. Section 6
explains the guarantees of block barriers, memory fences and atomics.

### 3.9 Applying the model to your operator

For noncontiguous GM subviews, indices are relative to the view. The view
supplies the physical strides and origin. When a sliced Tensor crosses an AIV
function boundary, the physical strides must be static and consistent for
that parameter at every call site. For variable row pitches, pass the parent
and index relative to it. Materialize borrowed Vec slice or reshape views with
`pl.tile.extract` into independently allocated storage before capture. The resulting
Tile has its own physical layout. [Memory and data movement](03-memory.md) · [View constraints](../../dev/codegen/05-simt-lowering.md)

| Pattern | Example |
| ------- | ------- |
| Thread-strided copy | Three-dimensional coordinates, GM row pitches, and preserved guard regions. [Strided copy](../../../../examples/a5/04_simt_strided_copy.py) |
| Tile producer → SIMT update → Tile consumer | Update the valid prefix of each row and read the original Tile through its earlier alias. [Mixed row update](../../../../examples/a5/03_simt_row_update.py) |
| Warp compaction | Compute stable output positions with ballot or a shuffle-based scan. Reconverge after guarded loads and feed zero for tail lanes before the scan. [Warp compaction](../../../../examples/a5/02_simt_compaction.py) |
| Atomic histogram | Threads contend for bins. Atomic add returns the previous count, which gives each contributing thread its position within the bin. [Atomic histogram](../../../../examples/a5/05_simt_atomic_histogram.py) |
| Scalar conversion | Round values explicitly and reinterpret bit patterns. [Scalar conversion](../../../../examples/a5/06_simt_scalar_conversion.py) |

## 4. Main interfaces and types

### A5 thread-block limits

- Pass exactly three compile-time positive integers in `dims=(X, Y, Z)`.
  Use `(N, 1, 1)` for one-dimensional work and `(X, Y, 1)` for two dimensions.
- Each of X, Y, and Z can be 1–2,048. Their product must also be at most 2,048.
  For example, `(8, 4, 8)` launches 256 threads, while `(1024, 2, 2)`
  exceeds the block limit with 4,096. Powers of two and multiples of 32 are optional.
- The compiler derives the register limit from the total thread count.
  The A5 tiers are 128 registers for 1–256 threads, 64 for 257–512,
  32 for 513–1,024, and 16 for 1,025–2,048. [A5 resource constraints](../../dev/ir/11-simt.md#derived-resources-and-implementation-boundary)

### Scope and memory interfaces

- Write `with pl.simt_scope(dims=(X, Y, Z)):` in an explicit `@pl.jit.aiv`
  function.
- Query coordinates with `pl.simt.Axis.X`, `.Y` or `.Z`. Coordinate and
  lane queries return INT32 scalars.
- Scalars defined inside the scope are thread-private. Write results into a
  captured Tensor or Vec Tile to use them after the scope. Keep storage
  allocations and Tile operations outside the scope. Use flat scopes and
  structured control flow without early `return`, `break` or `continue`.
- `pl.simt.load` and `pl.simt.store` take one integer or INDEX coordinate per
  logical dimension. The caller guarantees bounds and initialization.
  Match the stored value's dtype to the storage element dtype. Use `pl.cast`
  explicitly when the value has a different supported dtype.

Scalar memory operations support FP16, BF16, FP32 and signed or unsigned
8-, 16-, 32- and 64-bit integers. BOOL and INDEX are computation types here.
Each collective, atomic and math API has its own operand constraints in section 7.

Before entering the scope, ensure captured storage is initialized. A read-only
input is suitable for loads. Pass an initialized writable destination as
`InOut`. If the enclosing AIV parameter is `Out`, initialize it before the
scope captures it. Even an unconditional store by every thread inside the
scope is checked against the storage state at entry.

## 5. Compilation options

Use `BackendType.Ascend950` and `ExecutionMode.ONBOARD` in `RunConfig`.
`compile()` can generate sources without reserving a device. Use
`save_kernels_dir` to retain the sources. Supply an allocated device ID for
execution. The CPU simulator does not execute SIMT kernels.
[Compilation options](../execution/00-compile.md)

## 6. Synchronization and atomic operations

### 6.1 Choosing a mechanism

Return to the row update in Section 3. Pick one address, identify the
threads that read and write it, then decide which version each reader needs.
One algorithm can require both atomic updates and a block barrier.

| Situation | Required guarantee | Mechanism |
| --------- | ------------------ | --------- |
| Threads read one row scale and each writes its own column | The scale is ready and writes are disjoint | Ordinary loads and stores |
| Thread 0 reads the column just updated by thread 32 | The write completes before the read | Place a block barrier, `syncthreads()`, between the write and read |
| Each valid column increments a shared row count | Every increment contributes | Use `atomic_add` on a zero-initialized counter |
| Thread 0 needs the final count for this block | All contributors have finished | After atomic updates, rendezvous across the block before thread 0 reads |
| An outer Tile operation consumes the updated Tile | SIMT writes precede downstream reads | The compiler schedules pipeline synchronization from the scope's memory accesses |

### 6.2 Pipeline synchronization at the scope boundary

The compiler uses the scope's storage reads and writes to schedule
dependencies with surrounding Tile operations. If a Tile load fills Vec and
SIMT reads that Tile, the SIMT reader waits for the transfer. If SIMT writes
Vec and a later Tile store consumes it, that transfer waits for the SIMT
write. These dependencies cover the outer pipeline.

### 6.3 Block barriers and memory fences

Without the barrier below, thread 0 could read the initial value 32 before
thread 32 in the other warp updates it. Even within a warp, thread IDs
give no ordering guarantee for accesses to shared memory.

A thread that consumes another thread's write needs an ordering guarantee.
In this example, thread 0 reads the Vec slot written by thread 32 and thread 32
reads the slot written by thread 0. All 64 threads write their own slots,
rendezvous, then read the other warp's results. For input `src[0, i] = i`,
the first output is 33 and output 32 is 1. Pass initialized `dst` storage
for the writable capture.

```python
import pypto.language as pl


@pl.jit.aiv
def exchange_aiv(
    src: pl.Tensor[[1, 64], pl.INT32],
    dst: pl.InOut[pl.Tensor[[1, 64], pl.INT32]],
):
    tile = pl.load(src, (0, 0), (1, 64), target_memory=pl.Mem.Vec)
    with pl.simt_scope(dims=(64, 1, 1)):
        tid = pl.simt.thread_idx(pl.simt.Axis.X)
        value = pl.simt.load(src, (0, tid))
        pl.simt.store(tile, (0, tid), value + pl.const(1, pl.INT32))
        pl.simt.syncthreads()
        peer = (tid + 32) % 64
        result = pl.simt.load(tile, (0, peer))
        pl.simt.store(dst, (0, tid), result)
    return dst


@pl.jit
def exchange(
    src: pl.Tensor[[1, 64], pl.INT32],
    dst: pl.InOut[pl.Tensor[[1, 64], pl.INT32]],
):
    return exchange_aiv(src, dst)
```

Place `syncthreads()` outside all branches and loops, including loops or
branches with uniform conditions. After a guarded write, place the barrier
at the point where all threads reconverge. Each reader still needs a valid,
initialized slot.

A **block barrier** separates the write and read phases. All threads must
arrive before any proceed. Writes before the barrier precede reads after
it. Warp votes and shuffles involve only the currently active lanes and
cannot establish that other warps have arrived.

A **memory fence** orders the calling thread's own accesses.
`threadfence_block()` uses the hardware's block scope and `threadfence()`
uses native target semantics. Neither waits for peers. With a fence in
place of the barrier above, thread 0 could still read 32. The enclosing
program orders dependencies across AIV invocations.

### 6.4 Why a shared counter needs atomic updates

Suppose each of the 33 valid threads per row in Section 3 increments the
same counter. With separate loads, additions and stores, threads 0 and 32
can both read 0, compute 1 and write back 1. Only one increment survives.
A barrier after the stores cannot recover the lost update.

An **atomic read-modify-write** reads, modifies and writes one element as
one indivisible update. Atomic operations on the same location take effect
in a serialized order independent of thread IDs. In the
[atomic histogram](../../../../examples/a5/05_simt_atomic_histogram.py),
the caller initializes `stats` to zero and `tickets` to -1. Bucket indices
range from 0 through 7.

```python
with pl.simt_scope(dims=(64, 1, 1)):
    tid = pl.simt.thread_idx(pl.simt.Axis.X)
    if tid < valid:
        bucket = pl.simt.load(keys, (tid,))
        ticket = pl.simt.atomic_add(stats, (0, bucket), pl.const(1, pl.INT32))
        bit = pl.cast(1 << (tid % 16), pl.INT32)
        # The atomic remains a side effect even though its old value is unused.
        pl.simt.atomic_or(stats, (1, bucket), bit)
        pl.simt.store(tickets, (tid,), ticket)
```

- `atomic_add` returns the old value. If exactly two threads hit an empty
  bucket, the final count is 2 and their tickets are 0 and 1. Either thread
  can get 0. For positions in input order within a warp, see the warp
  compaction example in Section 3.
- `atomic_or` combines the contributed bits in a mask. The update takes
  effect even when its return value is unused. Each thread owns its
  `tickets[tid]` slot, so an ordinary store suffices.
- The count and mask have different addresses. The two atomic operations
  take effect separately. When the count reaches 2, the second thread may
  still have to write its mask and ticket. If thread 0 in the same block
  needs all results, place `syncthreads()` after the `if tid < valid` branch
  and before `if tid == 0`. Threads that skipped the update must also arrive.

As contention concentrates on one address, more updates serialize. If only
the total matters, consider reducing within each warp and having one
participating thread per warp issue an atomic add. Assigning individual
tickets also requires computing positions within each warp. Section 7.2
covers types, alignment and storage restrictions.
[Synchronization and atomic contracts](../../dev/ir/11-simt.md)

## 7. API reference

API names use the `pl.simt.` prefix. The scope entry is `pl.simt_scope`.

### 7.1 Scope and coordinates

| API | Contract |
| --- | -------- |
| `pl.simt_scope(*, dims)` | Run one thread block in an AIV function. See section 4 for dimensions. |
| `launch(self.<helper>, *args, block_dims, result_param_indices)` | Canonical helper launch requires both keywords and `self.<helper>`. Pass `()` when there are no writable results. The zero-based indices refer to `InOut` helper parameters in increasing order. [Developer reference](../../dev/ir/11-simt.md#function-and-launch) |
| `thread_idx(axis)`, `block_idx(axis)`, `block_dim(axis)`, `grid_dim(axis)` | INT32 thread index, block index, block dimension or grid dimension on the given Axis. |
| `lane_id()`, `veccore_id()` | INT32 physical lane or vector core ID. |
| `lanemask_eq()`, `lanemask_le()`, `lanemask_lt()`, `lanemask_ge()`, `lanemask_gt()` | INT32 bit mask for physical lanes relative to the caller, including inactive lanes. Bit 31 may make the integer negative. |

### 7.2 Memory access and atomics

| API | Contract |
| --- | -------- |
| `load(storage, indices, *, l1cache=None, l2cache=None)` | Read a scalar in the element dtype from GM or Vec. |
| `store(storage, indices, value, *, l1cache=None, l2cache=None)` | Write an element of matching dtype to GM or Vec. Returns no value. |
| `atomic_add`, `atomic_sub`, `atomic_min`, `atomic_max`, `atomic_exch` | FP16, BF16, FP32 and signed or unsigned 32/64-bit integers. |
| `atomic_and`, `atomic_or`, `atomic_xor` | Signed or unsigned 32/64-bit integers. |
| `atomic_cas` | FP32 and signed or unsigned 32/64-bit integers. Compare bit patterns. |

Cache options apply to GM and default to the target policy when omitted.
`l1cache` accepts `"cache"` or `"uncache"`. The `l2cache` values depend on the
operation.

- Load accepts `nmfv`, `nmlv`, `nmprs`, `nmpref`, `nakeep`, `naclean`, `nadrop`,
  `idsfv`, `idslv`, `idsprs`, `idspref`, `exfv`, `exlv`, `exprs` and `expref`.
- Store and atomics accept `nmfv`, `nmlv`, `nmprs`, `nmred`, `naci`, `napw`,
  `napi`, `nared`, `wbhfv`, `wbhlv`, `wbhprs`, `wbhred`, `wtsfv`, `wtslv`,
  `wtsprs` and `wtsred`.

Atomics take `(storage, indices, value, *, l2cache=None)`. CAS adds `compare`
before `value`. Min and max additionally take `unsigned=False`. Use initialized,
naturally aligned targets and matching dtype operands. Every atomic returns the
old scalar. All 64-bit forms require GM. Other forms allow GM and Vec. UINT
min and max use unsigned comparison, and `unsigned=True` selects unsigned
comparison for signed integer carriers.

### 7.3 Warp collectives

| API | Contract |
| --- | -------- |
| `vote_all(predicate)`, `vote_any(predicate)`, `vote_uni(predicate)` | Return BOOL. Test whether all predicates are true, any is true, or all are equal. |
| `vote_ballot(predicate)` | Return an INT32 bit mask of active lanes with a true predicate. |
| `shuffle_idx(value, index, *, width=32, bound=None)` | Read the subgroup-relative index, reduced modulo width. |
| `shuffle_up(value, offset, *, width=32, bound=None)` | Read the lane lower by offset. |
| `shuffle_down(value, offset, *, width=32, bound=None)` | Read the lane higher by offset. |
| `shuffle_bfly(value, mask, *, width=32, bound=None)` | Read the lane selected by local lane XOR mask. |
| `redux_add(value)`, `redux_min(value, *, unsigned=False)`, `redux_max(value, *, unsigned=False)` | Return the reduction to each active lane. Supported dtypes are FP16, FP32, INT32 and UINT32. Integer sum wraps at 32 bits. |

Participation is determined by the active lanes at each call. Shuffle retains
the input dtype and supports FP16, FP32 and signed or unsigned 32/64-bit
integers. Use INT32 lane controls and width 16 or 32. `bound` is a constant in
`[0, width)`. The source window is `[bound, width)` for up and `[0, bound]`
for other modes. Omitting it uses the entire subgroup. A source outside the
window yields the caller's value. An inactive source gives an undefined value.
For min/max, UINT32 uses unsigned order and `unsigned=True` uses unsigned
comparison for INT32 bit patterns. Floating reductions follow the target
reduction order.

### 7.4 Synchronization and diagnostics

| API | Contract |
| --- | -------- |
| `syncthreads()` | Block rendezvous with memory ordering. Place outside branches and loops. |
| `threadfence()`, `threadfence_block()` | Target workitem memory fence, with native block scope for the latter. These order the calling thread's accesses. |
| `trap()`, `assert_(cond)` | Runtime diagnostics with no return value. The condition must be BOOL. Guard invalid addresses with conditional control flow. |

### 7.5 Scalar math and bit operations

| API | Contract |
| --- | -------- |
| `abs(value)`, `min(lhs, rhs)`, `max(lhs, rhs)` | FP32 absolute value, minimum and maximum. For min/max with one NaN, return the numeric operand. |
| `exp(value)`, `log(value)`, `sqrt(value)`, `sin(value)`, `cos(value)` | FP32 natural exponential/logarithm, square root, sine and cosine. Angles are in radians. |
| `ceil(value)`, `floor(value)`, `rint(value)`, `round(value)` | Retain FP32. Round toward +∞, toward −∞, nearest-even or nearest-away respectively. |
| `pow(lhs, rhs)`, `fma(lhs, rhs, acc)` | FP32 power and fused multiply-add. |
| `div(lhs, rhs, *, precision="intrinsic")`, `rem(lhs, rhs)` | FP32 division and truncation remainder. Division also accepts `"precision_0ulp_ftz_true"`. The remainder takes the sign of the dividend. |
| `prmt(lhs, rhs, selector)` | INT32 byte permutation. Each of the low four selector nibbles selects one byte. Sources 0–3 are rhs bytes and 4–7 are lhs bytes. |
| `mulhi(lhs, rhs, *, unsigned=False)`, `mul_i32toi64(lhs, rhs, *, unsigned=False)` | Use INT32 inputs. Return the high 32 bits as INT32 or the full product as INT64 respectively. |

### 7.6 Type conversion

| API | Contract |
| --- | -------- |
| `bitcast(value, dtype)` | Preserve all bits. Equal-width FP16/BF16/FP32 and signed or unsigned 8/16/32/64-bit integer types are allowed. |
| `ftoi(value, *, dtype=None, rounding="z", unsigned=False)` | FP16/BF16/FP32 to 32-bit integer, or FP32 to 64-bit integer. Default INT32. Saturation is mandatory. |
| `itof(value, *, dtype=None, rounding="r", unsigned=False)` | 32-bit integer to FP16/BF16/FP32, or 64-bit integer to FP32. Default FP32. |
| `ftof(value, dtype, *, rounding="r", saturate=False)` | Convert between distinct FP16/BF16/FP32 types. Optional finite-overflow saturation. |

Rounding uses `r` for nearest-even, `a` for nearest-away, `f` toward negative
infinity, `c` toward positive infinity and `z` toward zero. FP32-to-FP16
`ftof` also accepts `o` for round-to-odd. Explicit unsigned integer types use
unsigned conversion. For signed carriers, `unsigned=True` interprets the
integer bits as unsigned.
