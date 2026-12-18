# Functions and Programs

How a Python function becomes an IR function, which decorator to reach for, and how
functions call each other.

> **Prerequisites:** [Types](00-types.md).

## Concept

A decorator does not wrap your function — it **parses its source**. The body never
executes as Python. That single fact explains most of what follows: why closure variables
behave the way they do, why `pl.yield_` is meaningful only inside one, and why an error in a kernel body is reported at parse time with a line number
rather than at call time with a traceback.

**`@pl.jit` is how you write PyPTO kernels.** Types come from the arguments at the first
call, the function specializes, and sub-functions are discovered automatically — you call
them by name and the decorator finds them. It is what `examples/` uses and what the rest
of this manual uses.

You will also meet `@pl.function` inside `@pl.program`: a class where each method is one
IR function and calls between them are written `self.other(...)`. That form is a
one-to-one transcription of the IR, and it exists mainly for writing compiler test cases,
where a test needs to state a program's exact shape without ever running it. As a user you
do not need it — [the section below](#plfunction-and-plprogram) is there for when you
read a compiler test or a piece of printed IR.

## Quickstart: an entry point and a device kernel

```python
import pypto.language as pl

@pl.jit.incore
def add_kernel(
    a: pl.Tensor[[128, 128], pl.FP32],
    b: pl.Tensor[[128, 128], pl.FP32],
    out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
):
    out[:] = pl.add(a, b)
    return out

@pl.jit
def entry(
    a: pl.Tensor[[128, 128], pl.FP32],
    b: pl.Tensor[[128, 128], pl.FP32],
    out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
):
    out = add_kernel(a, b, out)      # sub-function discovered automatically
    return out
```

| Line | What it does |
| ---- | ------------ |
| `@pl.jit.incore` | Marks a device kernel — the execution plane, where operators live |
| `@pl.jit.aiv` | Explicit AIV device kernel; required for `pl.simt_scope` |
| `@pl.jit` | Marks the chip-level entry point — the control plane, which dispatches |
| `add_kernel(a, b, out)` | A plain call; the decorator discovers the callee and wires it in |
| `out: pl.Out[...]` | Declares the direction, which is how the compiler orders this task |

To read the IR this becomes, call `entry.lower(*args)` for the post-pass `ir.Program`, or
`entry.compile(*args)` and print `compiled.program.as_python()`.

## Mechanics

### The `@pl.jit` family

Five variants, one per IR function kind, so a single program can span host, chip, and
core levels:

| Decorator | IR target | Use for |
| --------- | --------- | ------- |
| `@pl.jit` | `Orchestration` | Chip-level entry point that dispatches InCore work |
| `@pl.jit.host` | `level=HOST, role=Orchestrator` | HOST entry — allocates window buffers, dispatches chip orchestrators per rank |
| `@pl.jit.incore` | `InCore`, `AIC`, `AIV`, or `Group` | A device kernel; explicit `level=AIC` / `AIV` selects that core kind, and `level=CORE_GROUP` co-schedules explicit peers |
| `@pl.jit.inline` | `Inline` | Helper spliced into every call site by `InlineFunctions` |
| `@pl.jit.opaque` | `Opaque` | A separate IR function that may hold orchestration loops and `pl.at` scopes |
| `@pl.jit.graph` | `Graph` | A recordable orchestration fragment. `host_build_graph` records and replays its task topology. `tensormap_and_ringbuffer` inlines the fragment and submits its tasks each time |

`@pl.jit.incore` without a level (or with `level=pl.Level.CHIP_DIE`) keeps the
ordinary `InCore` kind. For a manual cross-core protocol, use
`@pl.jit.incore(level=pl.Level.AIC)` and `level=pl.Level.AIV` helpers, called by
an `@pl.jit.incore(level=pl.Level.CORE_GROUP)` helper. Dispatch that group once
from the `@pl.jit` entry, for example inside `pl.spmd(...)`; the two peers then
run as one co-scheduled task. This exposes explicit pipe initialization through
the normal JIT specialization and compilation path.
When factories produce same-named peers, JIT resolves `peer_func` within each
Group and rewrites it to that peer's generated name, including aliased calls.

Use `@pl.jit.graph` for an orchestration helper or `with pl.graph("name"):` to
mark a region inside a larger orchestration body. Both forms select their
execution path from the [compile target](../execution/00-compile.md).
`host_build_graph` outlines the scope into a Graph function and records each
fragment's task topology for replay. `tensormap_and_ringbuffer` expands Graph
calls and scope bodies into the surrounding orchestration, which submits the
original tasks on each execution. Loops and branches inside the fragment remain
part of that orchestration.

```python
@pl.jit
def decode(w: pl.Tensor, hidden: pl.InOut[pl.Tensor]):
    for layer in pl.range(40):
        with pl.graph("decoder_layer"):
            ...
    return hidden
```

The name is required and identifies the function outlined for HBG. A Graph
region cannot nest inside another Graph region, nor inside `pl.at` / `pl.cluster` /
`pl.spmd` — those become a single device task, whereas a Graph region records a topology of
them. All three are compile errors.

Orchestration codegen currently supports bounded `for ... in pl.range(...)`
loops, but rejects `while` loops, including Graph dispatches inside them.
Dynamic loops can be placed inside an InCore kernel.

For `host_build_graph`, inside an `@pl.program` class, launch a Graph method with
`pl.submit(self.layer, ..., deps=[producer])` under a manual scope. This Submit
form requires a `self.<kernel>` method reference. A JIT entry may submit a
`@pl.jit.graph` dependency by name. JIT specializes it and supplies the method
reference. For an inline region, use
`with pl.graph("layer", deps=[producer]) as done:` to express its dependencies
and capture completion.
The trailing `TASK_ID` result of `pl.submit`, or the scope's `done` binding,
names the outer Graph task and becomes ready when
the entire invocation completes, including on the first recording. Explicit
predecessors order that outer task; they are not stored as internal edges of the
recorded Definition. Graph functions still write into caller-supplied tensors;
computed values and recorded-internal TaskIds cannot be returned to the caller.
The runtime reuses the Definition within an orchestration run.

`with pl.graph("layer", prestage_roots=True):` permits A3 HBG to prepare
eligible roots before its unique predecessor Graph completes. After full body
admission, the successor's S checks that every kernel in the direct predecessor
has placed all blocks or completed. Earlier unfinished Graphs must also be fully
admitted; other earlier work retains priority on the root's required core types.
Other outer predecessors must complete. Actual computation still waits for all
external dependencies. The hint defaults to `False` and requires
a boolean literal; unsupported topologies retain ordinary scheduling. A5 ignores
the hint, and TMR drops it when expanding the region. Native kernels that require
completion suppress speculative preparation.

To share an A5 Graph Calendar online PGO plan across runs with different scalar
arguments but similar execution cost, pass an integer scalar expression as
`calendar_hash=` on `pl.graph("layer", calendar_hash=bucket)`,
`pl.submit(layer, ..., calendar_hash=bucket)`, or a direct Graph call
`layer(..., calendar_hash=bucket)` (including `0` as an explicit bucket ID).
Runtimes without A5 Calendar PGO ignore `calendar_hash` (TMR drops it when
inlining the Graph).

For `tensormap_and_ringbuffer`, call the Graph as an ordinary function or use a
Graph scope without an outer dependency or completion capture. The compiler
rejects `pl.submit` targeting a Graph and a Graph scope with `deps=` or `as done`
that would require a separate outer task. Dependencies and synchronization
written on tasks inside the fragment retain their ordinary semantics. With
`dumps=`, the dump marks follow the consuming dispatches inside the fragment.

On TMR, a Graph call or `with pl.graph(...)` region inside `pl.manual_scope()`
raises a compile error, including when reached through an Inline helper. Graph
bodies can still contain their own manual scopes under the ordinary runtime
scope rules.

Sub-function dependencies (`.incore` / `.inline` / `.opaque` / `.graph`) are auto-discovered from
the entry's body — call them by name. Functions passed to `pl.submit` or
`pl.spmd_submit` are discovered too; callee constexpr arguments specialize the
function, while `deps` and other dispatch metadata remain on the submission.

Pass every argument to `pl.submit` and `pl.spmd_submit`, including trailing `Out` tensors.
For a temporary output, allocate it with `pl.create_tensor(...)` and pass it explicitly.
Omitting an output raises a parser arity error.

JIT uses the specialized result metadata and fills unavailable slots from complete annotations.
A genuinely void callee contributes no tensor result. Submit appends one TaskId after the callee values. Tensor metadata follows single-variable tuple bindings
and constant projections, including projections used directly as call arguments;
the TaskId slot is never treated as a tensor.
The name you call is resolved in the entry's own
namespace, so an aliased import (`from kernels import matmul as mm`, or a plain
`mm = matmul` rebinding) is discovered like any other binding; the generated program still
names the function after its `def`. When two distinct sub-functions share that name — two
modules each defining `helper`, or two kernels from one factory — the second one generated
is suffixed (`helper`, `helper__2`), so both specializations survive; the entry keeps its
own name. A `@pl.jit.host` entry additionally discovers
`@pl.jit` chip-orchestration dependencies, so a full distributed program needs no
`@pl.program` class.

The fragment below shows only the discovery structure — the kernel bodies are elided, and
the distributed types it names are covered in the distributed chapter, which is not
written yet:

```python
import pypto.language.distributed as pld

@pl.jit.inline
def reduce_step(local, peer, out): ...

@pl.jit
def chip_orch(
    inp: pl.Tensor,
    data: pl.InOut[pld.DistributedTensor],
    out: pl.Out[pl.Tensor],
    peer: pl.Scalar[pl.INT32],
):
    reduce_step(inp, peer, out)      # auto-discovered sub-function

@pl.jit.host
def host_orch(
    inputs: pl.Tensor[[2, 1, 256], pl.FP32],
    outputs: pl.Out[pl.Tensor[[2, 1, 256], pl.FP32]],
):
    data_buf = pld.alloc_window_buffer(256 * pl.FP32.get_byte())
    for r in pl.range(pld.world_size()):
        data = pld.window(data_buf, [1, 256], dtype=pl.FP32)
        chip_orch(inputs[r], data, outputs[r], (r + 1) % pld.world_size(), device=r)
    return outputs
```

Plain `@pl.jit` entries do **not** discover other `@pl.jit` entries — only `.host`
reaches across the chip boundary. That keeps two unrelated top-level kernels from
silently folding into one program.

`@pl.jit.host` rejects `level=` (HOST is implicit).

### Explicit dependencies on a Graph scope

On HBG, use `with pl.graph("layer", deps=[ready]) as done:` to wait for preceding tasks
and capture completion of the whole Graph. The scope uses the same existing
Submit metadata as `pl.at`/`pl.spmd`; the completion is valid for the first
recording as well as cached invocations in that orchestration run.

Keep TaskId arrays used by the recorded body local to the region. Pass incoming
readiness with `deps`, then update the caller's readiness state from `done`.
Recorded-internal TaskIds and computed returns still cannot escape the Graph.
A compiled program can be called again with fresh arguments, but the runtime
Definition cache belongs to each orchestration run, not to the Python callable.

### What a sub-function hands back keeps its shape and dtype

Specialization stamps every generated parameter with a concrete shape and dtype, so a
tensor a sub-function returns must be traceable to one. Both conventions work, and you can
mix them in the same entry:

```python
@pl.jit.inline
def make_pair(x: pl.Tensor[[1, 8], pl.FP32]):
    a = pl.create_tensor([1, 8], dtype=pl.FP32)   # helper allocates its own results
    b = pl.create_tensor([1, 8], dtype=pl.FP32)
    with pl.at(level=pl.Level.CORE_GROUP):
        a[:, :] = x[:, :]
        b[:, :] = pl.mul(x[:, :], 2.0)
    return a, b

@pl.jit.incore
def relu_kernel(x: pl.Tensor, out: pl.Out[pl.Tensor]):   # caller allocates, kernel fills
    ...
    return out

@pl.jit
def entry(x: pl.Tensor[[1, 8], pl.FP32], out: pl.Out[pl.Tensor[[1, 8], pl.FP32]]):
    a, b = make_pair(x)          # metas read out of make_pair's own body
    buf = pl.create_tensor([1, 8], dtype=pl.FP32)
    mid = relu_kernel(a, buf)    # mid aliases buf, so it inherits buf's meta
    ...
```

A device kernel (`@pl.jit.incore`) cannot allocate, so it always takes the second form —
`pl.create_tensor` belongs on the control plane. An `@pl.jit.inline` helper is spliced into
the caller, so either form is available to it.

A CHIP entry (`@pl.jit`) with an omitted return annotation and no `return`
statement implicitly returns its `pl.Out` parameter when it has exactly one `pl.Out`
and no `pl.InOut` parameters. CHIP entries with multiple writable parameters return
zero values when they fall through, as do host, in-core, graph, opaque, and inline
functions. To make a single-`Out` CHIP entry void, write `-> None`, a bare
`return`, or `return None`.

A complete one-dimensional view of an NZ tensor also keeps inferable metadata. For
`w: pl.Tensor[[256, 512], pl.INT8, pl.NZ]`, `w_flat = pl.reshape(w, [131072])`
can be passed to a helper declared with `src: pl.Tensor`; specialization supplies
`src: pl.Tensor[[131072], pl.INT8]` (ND). The reshape creates a view of the existing physical
bytes without layout conversion or copying. Every source dimension and the target length must be
static, and the target length must equal the source element count. Other NZ reshape
targets and symbolic NZ flattening remain unsupported.

An extent the specializer cannot compute statically is *not* by itself a problem. A
`pl.create_tensor` sized from a value only the device knows — `pl.tensor.read(cfg, [0])`,
`pld.world_size()` — becomes a dynamic dimension and keeps flowing, and the shared pass
pipeline judges whatever the program then does with it (loading the whole tensor as a tile,
say, gets you `InitMemRef requires static shape` — the same error the equivalent
`@pl.program` earns).

`pl.reshape` also preserves metadata when its target dimensions use known tensor
dimensions and integer arithmetic (`+`, `-`, `*`, `//`, and unary `-`). For example,
`pl.reshape(src, [src.shape[0] * src.shape[1]])` keeps a dynamic extent when either
source dimension is dynamic. The consuming JIT function reads the actual extent from
the reshaped tensor's descriptor. The original reshape expression remains in IR,
and existing reshape validation is unchanged.
Calls to `pl.tensor.dim` support positional or keyword `tensor`/`axis` arguments
and static constant or negative axes. Unknown runtime axes remain unresolved.
Shape subscripts use nonnegative integer literal indices; use `pl.tensor.dim(src, -1)` for
a negative axis. Dynamic unary `+` remains unsupported.

Intermediate scalar aliases work as well: `total = src.shape[0] * src.shape[1]`
followed by `flat = pl.reshape(src, [total])` preserves the dynamic extent.
Scalar calculations stay scalar: inference records immutable expression snapshots
and creates dynamic-axis symbols when recording a tensor shape. Rebinding a source
name does not change an already computed alias. Chains of simple names such as
`total = half = total // 2` evaluate the right-hand side once and are lowered
to individual assignments before parsing. Static integer aliases fold normally;
unknown runtime values and invalid arithmetic remain unresolved. Aliases rebound
under conditionals or loops are handled conservatively across control-flow
boundaries, rather than assuming the value from one syntactic execution.
After a tensor variable is rebound, shape reads use its current value, including
whole-shape unpacking and results of tensor operations. Shape and dtype arguments
such as `shape=src.shape` and `dtype=src.dtype` also use the current tensor type.
Unrelated branches and loops keep existing aliases; a loop-carried alias becomes
unknown until a definite assignment establishes its value in the current iteration.
Mutually exclusive `if`/`elif`/`else` arms start from the same incoming scalar
bindings and tensor metadata. Conditional scalar writes remain unknown after
the branches join. Tensor metadata established identically in both arms remains
usable; conflicting or missing tensor metadata remains unknown.
Metadata keeps independent derived dimensions separate when a Python variable
is reused or a helper is called repeatedly. Use explicit assignments such as
`n = n + step`; augmented assignment (`n += step`) remains unsupported.

What does not resolve is a returned tensor whose shape the specializer cannot *reach* at
all: a `pl.reshape` sized from an unknown runtime scalar, such as `pl.tensor.read(cfg, [0])`,
or a result rebound through an operation the specializer does not model. That surfaces as
`missing inferred tensor metadata for parameter '<name>'` at the *next* call that consumes
it — the error names the consumer, but the fix belongs at the producer: give the producing
statement a statically inferable shape, or pass the buffer in as a `pl.Out[...]` parameter.

### Three constraints that decide whether a jit kernel compiles

These are the failures new `@pl.jit` code hits, in the order it hits them.

**1. A `@pl.jit` entry body cannot hold operators.** It is an Orchestration function —
the control plane. Put the operators inside `with pl.at(level=pl.Level.CORE_GROUP):`, or
move them into a `@pl.jit.incore` sub-function.

```python
@pl.jit
def bad(x: pl.Tensor[[64, 64], pl.FP32], out: pl.Out[pl.Tensor[[64, 64], pl.FP32]]):
    out[:] = pl.add(x, x)        # ✗ Misplaced tensor op ... should be inside InCore block
    return out

@pl.jit
def good(x: pl.Tensor[[64, 64], pl.FP32], out: pl.Out[pl.Tensor[[64, 64], pl.FP32]]):
    with pl.at(level=pl.Level.CORE_GROUP):
        out[:] = pl.add(x, x)    # ✓
    return out
```

**2. `JITFunction` has no `as_python()`.** The IR does not exist until a specialization
does. Call `lower(*args)` for the post-pass `ir.Program`, or `compile(*args)` and read
`compiled.program.as_python()` for the specialized, pre-pass IR.

**3. `compile()` takes the kernel's own arguments, not compile options.** Compile-time
knobs go through `config=RunConfig(...)`. A stray `compile(skip_ptoas=True)` is bound
against the kernel's signature and raises `TypeError: got an unexpected keyword argument`.
`@pl.jit` detects whether `ptoas` is available on its own, so `skip_ptoas` is not something
you need to pass.

**A device kernel cannot return a scalar.** The runtime's two task-argument channels are
disjoint: scalars go *in* by value, and only tensors come back. So a value computed on
device and needed by the caller — the orchestration function that launched the kernel, and
the host beyond it — has to travel in a tensor. That covers a scalar tucked inside a
`pl.Tuple[...]` return, too.

```python
@pl.jit.incore
def bad(x: pl.Tensor[[64], pl.FP32]) -> pl.Scalar[pl.INDEX]:   # ✗ no carrier for the return
    ...

@pl.jit.incore                                                  # ✓ hand it back in a [1] tensor
def good(x: pl.Tensor[[64], pl.FP32], n_out: pl.Out[pl.Tensor[[1], pl.INT32]]):
    ...
# then, in the entry body, after the launch:
n = pl.tensor.read(n_out, [0])
```

The same rule applies to a scalar you assign *inside* `with pl.at(...)` and read after it —
that is a kernel return in disguise. When the value only depends on things the entry body
already has (a loop variable, a scalar parameter), the compiler moves the computation out
of the scope for you; when it depends on device data, it asks you to route it through a
tensor as above.

A helper that computes a scalar *for* the kernel is fine — write it `@pl.jit.inline`
(`FunctionType.Inline`). It is spliced at the call site, so it is not a task and the rule
does not apply to it.

### `@pl.function` and `@pl.program`

You reach for this form when writing a compiler test case, not when writing a kernel. It
describes the IR one-to-one: the class is the program, each method is a function, and the
call graph is written out rather than discovered. `@pl.jit` specializes into exactly this
shape — printing a compiled program shows you `@pl.program` source.

```python
@pl.program
class Adder:
    @pl.function(type=pl.FunctionType.InCore)
    def add_kernel(self, a, b, out): ...

    @pl.function(type=pl.FunctionType.Orchestration)
    def entry(self, a, b, out):
        out = self.add_kernel(a, b, out)     # explicit cross-function call
        return out
```

Every method takes `self` (it is stripped from the IR), and `Adder` becomes an
`ir.Program` — not a Python class you can instantiate. `Adder.as_python()` prints it.

`type=` names the plane each function belongs to:

| Function type | Plane | Typical use |
| ------------- | ----- | ----------- |
| `Opaque` (default) | none yet | Standalone building block; takes its plane from where it is used |
| `InCore` | Execution | Load / compute / store kernel |
| `Orchestration` | Control | Creates tensors, dispatches InCore tasks |
| `Inline` | none | Spliced at every call site; leaves no function behind |

A standalone `@pl.function` called from inside a `@pl.program` is added to the program as
a separate function. `@pl.inline` (and `@pl.jit.inline`) instead expand at the call site
and leave no function behind.

```python
@pl.inline
def normalize(x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
    return pl.mul(x, 2.0)
```

The decorated object is a `pl.InlineFunction` — a template the parser splices, not a
function you can call from Python.

### Tensor parameters and return values

List tensor parameters (including distributed tensors) in `In -> InOut -> Out` order. Plain tensors
default to `In`. Scalar parameters can appear anywhere. A function may return `None`, even when it
writes outputs. If it returns values, provide one slot for every writable tensor, first the `InOut`
parameters and then the `Out` parameters, in declaration order within each group. Match each slot's
tensor kind, dtype, rank, and dimension sizes. Except for `Inline`, `SIMT`, and `VF` signatures, the compiler
rejects a parameter out of order (`ParamDirectionOrder`, 1005) or a mismatched return signature
(`ReturnWritableContract`, 1006) before lowering.

```python
@pl.jit.incore
def accumulate(
    x: pl.Tensor[[64], pl.FP32],
    scale: pl.Scalar[pl.FP32],
    state: pl.InOut[pl.Tensor[[64], pl.FP32]],
    out: pl.Out[pl.Tensor[[64], pl.FP32]],
) -> tuple[pl.Tensor[[64], pl.FP32], pl.Tensor[[64], pl.FP32]]:
    state[:] = pl.add(state, x)
    out[:] = pl.mul(state, scale)
    return state, out
```

### Function attributes: `pl.func_attr`

Metadata about the function as a whole is declared with `pl.func_attr({...})` as the
**first statement** of the body:

```python
@pl.program
class Kernels:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[64, 64], pl.FP32], w: pl.Tensor[[64, 64], pl.FP32],
               out: pl.Out[pl.Tensor[[64, 64], pl.FP32]]):
        pl.func_attr({"stationary": w, "split": pl.SplitMode.UP_DOWN})
        ...
```

It reads oddly for a *function*-level declaration to sit inside the body, so it is worth
saying why. A decorator is evaluated before the signature binds any name, so
`@pl.function(attrs={"stationary": w})` cannot be written at all — `w` does not exist
yet. Body position places the declaration after the parameters are bound, which is what
makes an attribute that *references a parameter* expressible. The alternatives are a
positional index (`{"stationary_param": 1}`, which breaks the moment a pass reorders
parameters) or a naming convention nothing enforces.

Rules worth knowing:

| Rule | Why |
| ---- | --- |
| Must precede every other statement | An attribute describes the whole function; it must not appear to start applying partway down a body. This also bounds what it can reference to the parameters. |
| A bare name is always a parameter | `pl.func_attr({"n": k})` records the parameter `k`, never a same-named Python variable from the enclosing scope. Write Python constants as literals. |
| Multiple calls merge | A key declared twice is an error naming the key, so which value wins is never a matter of parse order. |
| `auto_scope=` and `external_source=` stay on the decorator | The parser reads them *before* it walks the body, so a body-position declaration would arrive too late to take effect. |

`@pl.function(attrs={...})` is **deprecated** and emits a `DeprecationWarning`. It still
parses and behaves identically, but it can only ever carry values that reference nothing.
Printed IR always uses a non-deprecated spelling — the `pl.func_attr` prologue, or the
dedicated `auto_scope=` / `external_source=` keywords — so reparsing compiler output never
warns.

#### Delaying GM address resolution on Ascend 950

Put `pl.func_attr({"defer_gm_addresses": True})` first in an AIV or mixed InCore
function to request this optimization. In the AIV part of an EmitC kernel, a
tensor used only in a conditional stage can then skip the descriptor read when
the stage is skipped. The compiler chooses eligible parameters independently.
It keeps dynamic shapes, explicit views and shared pipe workspaces on the usual
entry path. The option defaults to off and leaves the launch arguments unchanged.

### Splitting compile from dispatch

`JITFunction.compile(*sample_args)` specializes and compiles for the PROGRAM contract,
then returns a `CompiledProgram` without dispatching. Use it for host-tensor or simulator
execution, driving `ChipWorker` yourself, inspecting `compiled.output_dir`, or validating
codegen ahead of time. Dispatch the returned object with `compiled(*args)`.

Direct `kernel(*args)` calls require `pypto.torch.init()` and real NPU tensors. They
specialize, compile and submit on the current Torch stream under the eager KERNEL
contract. This path uses a separate cache entry and accepts `CompileOptions` rather than
`RunConfig`. See [kernel mode](../../dev/runtime/kernel-mode.md) for its prerequisites.

```python
compiled = my_kernel.compile(sample_x, sample_w, sample_out)
print("artifacts in:", compiled.output_dir)
```

The returned object is held in the PROGRAM cache, so repeating `.compile()` with the
same specialization and compile configuration returns the identical instance. It does
not warm the separate KERNEL cache used by direct eager calls.

`lower(*sample_args)` stops one stage earlier: it runs the passes and returns the
post-pass `ir.Program`, with no code generation, no `ptoas`, no artifacts, and no cache
write. Use it to read lowered IR; use `compile()` when codegen itself is what you want to
check. Both accept `config=RunConfig(...)`, but `lower()` ignores the runtime and artifact
fields. Compile options are in [Compiling](../execution/00-compile.md) and the runtime surface in
[Running](../execution/01-run.md).

`specialize(*sample_args)` stops one stage earlier still: entry and deps are specialized
into `@pl.program` source and parsed, and the **pre-pass** `ir.Program` comes back
untransformed. Reach for it only when something downstream runs the pass pipeline itself
— most of all `ir.compile(program, output_dir=...)`, which runs passes *and* code
generation, so handing it `lower()`'s output would run the pipeline twice.

```python
program = my_kernel.specialize(sample_x, sample_w, sample_out)
ir.compile(program, output_dir="build/out", backend_type=BackendType.Ascend910)
```

It takes no `config=`: no pass runs here, so a `RunConfig` would have nothing to
configure. Sample arguments may be omitted only when every tensor parameter is annotated
with full shapes — a bare `pl.Tensor` has none to read.

> Two kernels that specialize to the same program compare equal **after** passes, not
> before: the specializer renames SSA-rebound locals (`out` becomes `out_v1`), and
> canonicalization removes the difference. Compare `lower()` output when asserting
> equivalence against a hand-written `@pl.program`.

Three accessors describe the signature without specializing anything: `param_names` (in
declaration order), `output_param_names` (the `pl.Out[...]` and `pl.InOut[...]` params,
also in declaration order), and `__name__`.

### External C++ kernels

A hand-written C++ kernel can be called like any other function. See
[Integrating Hand-Written C++ Kernels](../../dev/language/04-external-kernels.md).

## Edge Cases

> **Fatal pitfall:** verify a new `@pl.jit` example with a full `compile()`, never with
> `lower()` alone. `lower()` stops after the passes, so the "operators in an Orchestration
> body" error above never fires — the kernel appears to pass and fails only when someone
> runs it for real.

| Symptom | Likely cause | Fix |
| ------- | ------------ | --- |
| **`Misplaced tensor op ... should be inside InCore block`** | Operators directly in a `@pl.jit` body | Wrap in `with pl.at(level=pl.Level.CORE_GROUP):` or move to `@pl.jit.incore` |
| **`AttributeError: 'JITFunction' object has no attribute 'as_python'`** | Printing IR that does not exist yet | `f.lower(*args)`, or `f.compile(*args)` then `compiled.program.as_python()` |
| **`lower()` passes but `compile()` fails** | `lower()` runs no code generation | Expected — use `compile()` to check codegen |
| **`TypeError: got an unexpected keyword argument`** | A compile option was passed to `compile()`, which binds against the kernel's signature | Pass `config=RunConfig(...)` |
| **A second top-level kernel is missing from the program** | Plain `@pl.jit` does not discover other `@pl.jit` entries | Use `@pl.jit.host`, or make the callee `.incore` / `.opaque` |
| **`auto_scope=False` rejected** | Used on `.incore` / `.opaque` | Put it on the entry or on an `.inline` helper |
| **`self` missing from a `@pl.program` method** | Every method needs it | Add `self`; it is stripped from the IR |
| **`A task cannot return a scalar`** | A device kernel declares a `pl.Scalar` return | Write it into a `[1]` tensor output and `pl.tensor.read(t, [0])` after the launch |
| **`cannot return a scalar` naming a variable in a scope** | A scalar assigned inside `pl.at(...)` is read after it, and depends on device data | Route it through a `[1]` tensor, or move the computation out of the scope |

## Worked example

`examples/basics/07_cross_function_calls.py` — `@pl.jit.inline` helpers auto-discovered as
deps of a `@pl.jit` entry and spliced at the call site.

## See Also

- [Control Flow](02-control-flow.md) — loops and conditionals inside these bodies.
- [Scopes and Placement](04-scopes.md) — `pl.at` and the other placement scopes.
- [Quickstart](../02-quickstart.md) — the same decorators in a worked example.
- [InlineFunctions](../../dev/passes/02-inline_functions.md) — how `Inline` bodies are spliced.
- [Integrating Hand-Written C++ Kernels](../../dev/language/04-external-kernels.md) — calling external kernels.
