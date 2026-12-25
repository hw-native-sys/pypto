# Integrating Hand-Written C++ Kernels

PyPTO can call an **existing hand-written C++ InCore kernel** from a
PyPTO-authored orchestration, without going through PyPTO's tile codegen. You
declare a *signature-only function header* in the DSL; the orchestration calls
it like any InCore kernel, but the compiler skips codegen for its body and
compiles the referenced `.cpp` as the kernel instead.

Use this when you already have a tuned AICore kernel (e.g. a bespoke attention
kernel) and want to drive it from a PyPTO orchestration, reusing PyPTO's
task scheduling, dependency analysis, and runtime dispatch.

## Contract

An external kernel is a normal InCore kernel from the runtime's point of view,
so the hand-written source must meet the same ABI PyPTO-generated kernels do:

- Export a single `extern "C" void kernel_entry(__gm__ int64_t* args)` entry
  (one entry `.cpp` per kernel; the runtime dispatches by `func_id`, the symbol
  is fixed). This is the same entry PyPTO's own generated kernels export.
- The declared **parameter order and directions** (`pl.Out` / `pl.InOut`) must
  match how the kernel reads its arguments — the orchestration builds the task
  payload (`add_input` / `add_inout` / `add_output`) from the declaration.

The declaration carries only the signature; its body is a bare `...`.

### Multi-file kernels

`external_source` names the single entry `.cpp` (the one exporting
`kernel_entry`). That file may `#include` any number of sibling files —
PyPTO **references it at its original path** (it does not copy it), so
relative includes resolve against the original tree. A kernel laid out as

```text
my_kernel/
  aic/entry.cpp          # external_source; #include "../kernel/impl.cce"
  kernel/impl.cce        #                  #include "../tiling/params.h"
  tiling/params.h
```

works unchanged — point `external_source` at `aic/entry.cpp` and the whole
`../kernel/` / `../tiling/` include chain is picked up at compile time.
Headers on the runtime include path (e.g. `tensor.h`, `intrinsic.h`,
`pto/pto-inst.hpp`) resolve as usual.

## `@pl.program` route

Declare the kernel with `@pl.function(type=AIC/AIV, external_source=...)` and an
empty body. A mixed **AIC + AIV** kernel (one `MixedKernels` submit) is a
`pl.FunctionType.Group` of one AIC member and one AIV member:

```python
from pathlib import Path
import pypto.language as pl

KDIR = Path(__file__).parent / "kernels"

@pl.program
class PagedAttention:
    @pl.function(type=pl.FunctionType.AIC, external_source=KDIR / "aic/pa.cpp")
    def PA_AIC(self, query: pl.Tensor[[B, H, D], pl.FP16], ...,
               out: pl.Out[pl.Tensor[[B, H, D], pl.FP16]], ...
               ) -> pl.Tensor[[B, H, D], pl.FP16]:
        ...                                   # body lives in aic/pa.cpp

    @pl.function(type=pl.FunctionType.AIV, external_source=KDIR / "aic/pa.cpp")
    def PA_AIV(self, ...same signature...) -> ...:
        ...

    @pl.function(type=pl.FunctionType.Group)
    def PA(self, ...same signature...) -> ...:
        r = self.PA_AIC(...)                  # defines the group members
        self.PA_AIV(...)
        return r

    @pl.function(type=pl.FunctionType.Orchestration)
    def entry(self, query, ..., out):
        # build tiling / workspace tensors here (host-side), then dispatch:
        out = self.PA(query, ..., out)        # -> MixedKernels submit
        return out
```

`external_source` accepts an absolute path or one relative to the file that
defines the program. The AIC and AIV members may point at the **same** source
(compiled once per core) or different files.

For a single-core kernel, declare just one `AIC` or `AIV` function and call it
directly from the orchestration (no group).

## `@pl.jit.extern` route

Under `@pl.jit`, declare the kernel with `@pl.jit.extern`. A `core_type="mixed"`
kernel auto-expands to the AIC + AIV + Group form above:

```python
@pl.jit.extern(core_type="mixed",
               aic_source="kernels/aic/pa.cpp",
               aiv_source="kernels/aiv/pa.cpp",
               include_dirs=["kernels/include", "third_party/attention/include"],
               dual_aiv_dispatch=True)
def pa(query: pl.Tensor[[B, H, D], pl.FP16], ...,
       out: pl.Out[pl.Tensor[[B, H, D], pl.FP16]], ...
       ) -> pl.Tensor[[B, H, D], pl.FP16]: ...

@pl.jit
def decode(query: pl.Tensor, ..., out: pl.Out[pl.Tensor]):
    out = pa(query, ..., out)                 # dep discovered automatically
    return out
```

Single-core form: `@pl.jit.extern(core_type="aic"|"aiv", source="k.cpp")`.

For multiple outputs, declare a tuple with the complete shape and dtype of each
result. The JIT preserves this return annotation for AIC, AIV, and mixed
externs, resolving tensor aliases and folding module, closure, or call-bound
`pl.constexpr` values. Evaluated annotations also retain factory locals that
appear only in the signature; their values participate in the memory and disk
cache keys. Keep the stub body as `...`; no Python `return` statement is needed:

```python
@pl.jit.extern(core_type="aiv", source="kernels/pair.cpp")
def pair(a: pl.Tensor, y: pl.Out[pl.Tensor], z: pl.Out[pl.Tensor]) -> tuple[
    pl.Tensor[[16, 16], pl.INT8], pl.Tensor[[16, 1], pl.FP32]
]:
    ...

@pl.jit
def entry(a: pl.Tensor, y: pl.Out[pl.Tensor], z: pl.Out[pl.Tensor]):
    y, z = pair(a, y, z)
    return y, z
```

Each returned tensor acquires its descriptor from the corresponding writable
argument. Complete annotations must match that argument's shape and dtype.
A bare `pl.Tensor` declares one result. A bare element in a Python tuple
obtains its type from its corresponding argument. An explicit `-> None`
declares zero public results while the compiler tracks writes internally.
Use Python `tuple[...]` (or `typing.Tuple[...]`) for multiple results.
A singleton declaration such as `tuple[pl.Tensor[[16, 32], pl.FP32]]` returns
one flat Tensor value, which can be passed directly to another kernel.
`pl.Tuple[...]` denotes a single tuple-valued result and is rejected for externs,
because it cannot alias the individual tensor output buffers.
An explicit `tuple[()]` (or `typing.Tuple[()]`) declares zero results and is
valid in a signature-only stub only without `pl.Out`/`pl.InOut` parameters.
An explicit `return ()` can declare zero aliases even with output parameters.
`pl.Tuple[()]` and legacy
`pl.Tuple([...])` still denote a single tuple-valued result and are rejected.
Kernels that write several buffers and are called only for their
side effects can continue to omit the return annotation.

Use `include_dirs=[...]` for headers that are not reachable through quoted
includes relative to the entry source. Like `source`, each directory may be
absolute or relative to the Python file defining the `@pl.jit.extern` stub.
The resolved directories are passed to CCEC in order. Included header contents
and the resolved include-path metadata participate in the JIT cache key.

By default, a mixed external kernel dispatches one AIC lane and one AIV lane.
Set `dual_aiv_dispatch=True` when the hand-written kernel requires the AIC lane
and **both** AIV sub-lanes. The AIV entry is then launched twice for every
logical block and must use its sub-block id to partition work; an entry that
does not distinguish the lanes can race or duplicate writes. This option is
valid only with `core_type="mixed"`. On A2/A3 external wrappers, read the
runtime-provided lane id with `get_sub_block_id(args)` from `intrinsic.h`;
the standalone CCE lane accessor is not wired to PyPTO's logical task payload
and may report lane 0 for both dispatches.

For a direct `@pl.program` declaration, put the same launch contract on the
AIV member:

```python
@pl.function(type=pl.FunctionType.AIV, external_source="kernels/aiv/pa.cpp",
             attrs={"dual_aiv_dispatch": True})
def pa_aiv(self, query: pl.Tensor, out: pl.Out[pl.Tensor]): ...
```

Paths resolve relative to the file defining the kernel. Editing the referenced
`.cpp` changes the JIT cache key, so a kernel change triggers recompilation even
though the Python stub is unchanged.

## Returned tensor identities

A non-void extern returns all writable tensor parameters. List the InOut tensors
first, then the Out tensors, preserving declaration order within each group.
Each result must match its parameter's dtype and logical shape.

```python
@pl.jit.extern(core_type="aiv", source="kernels/producer.cpp")
def producer(state: pl.InOut[pl.Tensor], out: pl.Out[pl.Tensor]) -> tuple[pl.Tensor, pl.Tensor]:
    return state, out
```

The return statement names the buffers updated by the native kernel. In raw
`@pl.function` IR, the parameter directions and return types encode the same
aliases in a declaration with an empty body.

## What the compiler does

- **Passes**: the declaration has no executable tile body. `ReturnParamsExplicit`
  validates its returned-parameter contract, and `NormalizeReturnOrder` uses it
  to make Group/SPMD wrapper returns explicit parameter references.
- **Orchestration codegen**: assigns the kernel a `func_id` and emits the submit
  exactly as for a DSL kernel — a single AIC/AIV `rt_submit_*_task`, or a
  `MixedKernels{aic_id, aiv_id, ...}` + `rt_submit_task` for a group.
- **Backend**: skips ptoas for the external kernel and lists it in the
  generated `kernel_config.py` manifest like a generated kernel (`func_id`,
  `core_type`, `signature`), but with `source` pointing at the original
  hand-written `.cpp` (referenced in place, so its sibling files stay
  reachable) rather than a copy under the artifact dir.

## Restrictions

- `external_source` is only valid on `FunctionType.AIC` / `FunctionType.AIV`.
- A raw `@pl.function` body must be `...` (signature only), optionally preceded
  by `pl.func_attr`. A `@pl.jit.extern` may additionally declare the single
  parameter-return statement described above.
- A `Group` must be all-external or all-DSL — mixing external and DSL members in
  one group is rejected.

## External DSL Kernels (Automatic `@pl.jit` Discovery)

On A5, call an unconfigured CANNBotDSL kernel by name inside `@pl.jit`.
PyPTO discovers the kernel and tracks writes to `out` even though the native
call returns no Python value. The C++ stub and source path are unnecessary.

```python
import cannbotdsl as cb
import pypto.language as pl

@cb.kernel
def increment(x, out):
    for i in cb.range(x.shape[0]):
        out[i] = x[i] + 1.0

@pl.jit
def pipeline(x: pl.Tensor[[64], pl.FP32], out: pl.InOut[pl.Tensor[[64], pl.FP32]]):
    increment(x, out)
    return out
```

Compile for `BackendType.Ascend950` with `ExecutionMode.ONBOARD` and TMR or
`host_build_graph` (HBG). Launch one block without synchronized start.
Static ND views must be packed and occupy whole 64-byte cache lines. Dynamic
views such as `output[0:valid, :]` can have runtime outer strides and must have
innermost stride 1.

Before each submission, including HBG Graph replay, PyPTO checks that the first
element is 64-byte aligned. For nonempty views, the contiguous inner block size
and each outer stride on a non-singleton axis must be multiples of 64 bytes.
For example, `output[0:valid, 0:16]` on a packed FP32 tensor with 32 columns
has 64-byte rows spaced 128 bytes apart. A runtime extent of zero is allowed.
For complete examples, see
[QK scores](../../../../examples/a5/cannbotdsl/qk_scores.py) and
[PV context](../../../../examples/a5/cannbotdsl/pv_context.py).

### Calling PyPTO Pro from PyPTO

Use a CANN wheel with `pypto_pro.interop` v1. Both compilers must be importable
in one process. Put this project's `python/` directory ahead of CANN's
`site-packages` on `PYTHONPATH` so `pypto` resolves to PyPTO and `pypto_pro` to
the CANN wheel. Keep the wheel's dependencies on the path. A CANNBotDSL kernel
can join the same pipeline when its package provides `export_device`.

Call an unconfigured Pro kernel as a statement. Pass the destination explicitly
and use it after the call. PyPTO tracks the write even though Pro returns void.

With automatic synchronization disabled, the two `pro.system.bar_all()` calls
ensure the load finishes before the add and the add finishes before the store.

```python
import pypto.language as pl
import pypto_pro.language as pro
from pypto import passes
from pypto.backend import BackendType
from pypto.runtime import ExecutionMode, RunConfig

@pro.jit(auto_mutex=False)
def increment(x: pro.Tensor[[1, 64], pro.DT_FP32], out: pro.Tensor[[1, 64], pro.DT_FP32]):
    tt = pro.TileType(shape=[1, 64], dtype=pro.DT_FP32, target_memory=pro.MemorySpace.Vec)
    src = pro.make_tile(tt, addr=0)
    dst = pro.make_tile(tt, addr=256)
    with pro.section_vector():
        pro.load(src, x, [0, 0])
        pro.system.bar_all()
        pro.add(dst, src, 2.0)
        pro.system.bar_all()
        pro.store(out, dst, [0, 0])

@pl.jit
def pipeline(x: pl.Tensor[[1, 64], pl.FP32], out: pl.InOut[pl.Tensor[[1, 64], pl.FP32]]):
    increment(x, out)
    return out

config = RunConfig(backend_type=BackendType.Ascend950, execution_mode=ExecutionMode.ONBOARD)
with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
    compiled = pipeline.compile(config=config)
```

For TMR, select `passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER`. Both A5 runtimes
support a single block on AIC, AIV or MIX. Use positive static, packed ND
tensors with a 64-byte-aligned first element and a byte size divisible by 64.
Runtime scalars are passed by value. For a Pro `int64_t` argument, you can pass
a `pl.Scalar[pl.INDEX]`, an integer literal, a `pl.range` index or `x.shape[d]`.

PyPTO exports each specialization before cache lookup. Matching source, headers,
contract and runtime allow content-identified JIT reuse. Actual tensor views
are checked on every submission. See the [A5 integration tests](../../../../tests/st/runtime/external_kernel/test_pypto_pro.py)
for producer and consumer dependencies.

See the [external kernel contract](07-external-kernel-contract.md) for the
support matrix, caching behavior and provider interface.
