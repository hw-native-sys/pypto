# SIMT User Manual

## 1. Background and use cases

On A5, `pl.simt_scope` runs scalar Python DSL operations across a thread block
within an AIV kernel. Each thread can compute its own indices, take its own
branch, and access individual elements in GM or Vec. Typical uses include
irregular indexing, warp compaction, and counters updated by multiple threads.
Use Tile operations for bulk data movement and compare with RegScope or Tile
operations when both models can express a regular computation.

The thread block belongs to the current AIV invocation. Distribute work across
AIV cores in the surrounding program. [Scopes](04-scopes.md) · [RegScope](07-reg-scope.md)

## 2. Quickstart

Each of the 32 threads owns one column. It copies that column only when
`tid < valid`. Pass an initialized destination and an integer `valid` in
`[0, 32]`. For `valid=13`, columns 0 through 12 are copied and columns 13
through 31 retain their input values. `InOut` declares that the destination
carries these existing values into the call.

```python
import pypto.language as pl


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

Save the example as `simt_copy.py`. Add the following to compile it and retain
the generated sources. For numerical validation, call `compiled(src, dst,
13, config=config)` on an allocated A5 with FP32 tensors of shape `[1, 32]`
and compare the copied prefix and preserved tail separately.

```python
from pypto.backend import BackendType
from pypto.runtime import ExecutionMode, RunConfig

config = RunConfig(
    backend_type=BackendType.Ascend950,
    execution_mode=ExecutionMode.ONBOARD,
    save_kernels_dir="build/simt-copy",
)
compiled = copy.compile(config=config)
```

The repository also provides a runnable copy example with pitched views and a
built-in PyTorch check. Its default invocation compiles. Pass the allocated
device to execute the check. [Strided GM copy](../../../../examples/a5/04_simt_strided_copy.py)

```bash
python examples/a5/04_simt_strided_copy.py --valid 257
task-submit --device auto --run \
  'python examples/a5/04_simt_strided_copy.py --device "$TASK_DEVICE" --valid 257'
```

## 3. Programming model

1. Prepare inputs, output storage and views outside the SIMT scope. GM Tensor
   accesses address GM directly. To compute on a local Tile, load or create it
   in Vec first.
2. Map threads to elements. For `dims=(X, Y, Z)`, flatten coordinates as
   `x + X * (y + Y * z)`. With `pl.range(linear, valid, X * Y * Z)`, each
   thread processes its own strided sequence. Guard the logical boundaries
   before loading or storing.
3. Write scalars into existing storage. After the scope, use the updated Tile
   in a Tile operation or store it to GM. A Tensor alias observes updates to
   its shared storage. An earlier Tile alias preserves the original Tile
   value, and the updated binding carries the written value forward.

Assign distinct destinations to ordinary stores issued by different threads.
Use an atomic update when several threads must update the same element.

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

- Write `with pl.simt_scope(dims=(x, y, z)):` in an explicit `@pl.jit.aiv`
  function. Each dimension is a positive compile-time integer and the product
  is at most 2,048. The compiler derives thread and register resource limits.
- Query coordinates with `pl.simt.Axis.X`, `.Y` or `.Z`. Coordinate and
  lane queries return INT32 scalars. A warp has 32 physical lanes.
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

## 5. Compilation options

Use `BackendType.Ascend950` and `ExecutionMode.ONBOARD` in `RunConfig`.
`compile()` can generate sources without reserving a device. Use
`save_kernels_dir` to retain the sources. Supply an allocated device ID for
execution. The CPU simulator does not execute SIMT kernels.
[Compilation options](../execution/00-compile.md)

## 6. Synchronization

### Across the scope boundary

The compiler uses the scope's storage reads and writes to schedule
dependencies with surrounding Tile operations. If a Tile load fills Vec and
SIMT reads that Tile, the SIMT reader waits for the transfer. If SIMT writes
Vec and a later Tile store consumes it, that transfer waits for the SIMT
write. These dependencies cover the outer pipeline.

### Between threads in one block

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
initialized slot. `threadfence()` and `threadfence_block()` order memory
effects of the calling thread. Use a block rendezvous when readers must wait
for peer writers. Keep dependencies across AIV invocations in the enclosing
program.

Warp collectives exchange register values among currently active lanes. Use
`syncthreads()` for block-wide memory handoffs. Atomics serialize competing
updates to one address. Use an explicit synchronization protocol when a
consumer depends on writes to other addresses. [Synchronization contracts](../../dev/ir/11-simt.md)

## 7. API reference

API names use the `pl.simt.` prefix. The scope entry is `pl.simt_scope`.

### 7.1 Scope and coordinates

| API | Contract |
| --- | -------- |
| `pl.simt_scope(*, dims)` | Run one thread block in an AIV function. See section 4 for dimensions. |
| `launch(helper, *args, block_dims, result_param_indices=())` | Advanced explicit launch in a parsed PyPTO function. Zero-based result indices are strictly increasing and refer to InOut helper parameters. Prefer the scope syntax for JIT authoring. |
| `thread_idx(axis)`, `block_idx(axis)`, `block_dim(axis)`, `grid_dim(axis)` | INT32 thread index, block index, block dimension or grid dimension on the given Axis. |
| `lane_id()`, `veccore_id()` | INT32 physical lane or vector core ID. |
| `lanemask_eq()`, `lanemask_le()`, `lanemask_lt()`, `lanemask_ge()`, `lanemask_gt()` | INT32 bit mask for physical lanes relative to the caller, including inactive lanes. Bit 31 may make the integer negative. |

### 7.2 Memory access and atomics

| API | Contract |
| --- | -------- |
| `load(storage`, `indices, *, l1cache=None, l2cache=None)` | Read a scalar in the element dtype from GM or Vec. |
| `store(storage`, `indices`, `value, *, l1cache=None, l2cache=None)` | Write an element of matching dtype to GM or Vec. Returns no value. |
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
| `shuffle_idx(value`, `index, *, width=32, bound=None)` | Read the subgroup-relative index, reduced modulo width. |
| `shuffle_up(value`, `offset, *, width=32, bound=None)` | Read the lane lower by offset. |
| `shuffle_down(value`, `offset, *, width=32, bound=None)` | Read the lane higher by offset. |
| `shuffle_bfly(value`, `mask, *, width=32, bound=None)` | Read the lane selected by local lane XOR mask. |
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
| `pow(lhs, rhs)`, `fma(lhs`, `rhs, acc)` | FP32 power and fused multiply-add. |
| `div(lhs`, `rhs, *, precision="intrinsic")`, `rem(lhs, rhs)` | FP32 division and truncation remainder. Division also accepts `"precision_0ulp_ftz_true"`. The remainder takes the sign of the dividend. |
| `prmt(lhs`, `rhs, selector)` | INT32 byte permutation. Each of the low four selector nibbles selects one byte. Sources 0–3 are rhs bytes and 4–7 are lhs bytes. |
| `mulhi(lhs`, `rhs, *, unsigned=False)`, `mul_i32toi64(lhs`, `rhs, *, unsigned=False)` | Use INT32 inputs. Return the high 32 bits as INT32 or the full product as INT64 respectively. |

### 7.6 Type conversion

| API | Contract |
| --- | -------- |
| `bitcast(value, dtype)` | Preserve all bits. Equal-width FP16/BF16/FP32 and signed or unsigned 8/16/32/64-bit integer types are allowed. |
| `ftoi(value, *, dtype=None, rounding="z", unsigned=False)` | FP16/BF16/FP32 to 32-bit integer, or FP32 to 64-bit integer. Default INT32. Saturation is mandatory. |
| `itof(value, *, dtype=None, rounding="r", unsigned=False)` | 32-bit integer to FP16/BF16/FP32, or 64-bit integer to FP32. Default FP32. |
| `ftof(value`, `dtype, *, rounding="r", saturate=False)` | Convert between distinct FP16/BF16/FP32 types. Optional finite-overflow saturation. |

Rounding uses `r` for nearest-even, `a` for nearest-away, `f` toward negative
infinity, `c` toward positive infinity and `z` toward zero. FP32-to-FP16
`ftof` also accepts `o` for round-to-odd. Explicit unsigned integer types use
unsigned conversion. For signed carriers, `unsigned=True` interprets the
integer bits as unsigned.
