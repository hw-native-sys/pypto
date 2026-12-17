# Python DSL programming model

In the [tensor addition example](02-quickstart.md), `out[:] = pl.add(a, b)` expresses the computation. PyPTO adds matching elements and writes the results into the caller's output buffer.

If this is your first operator, start with [entry points and syntax](entry-points.md) to see the same addition written with `@pl.jit` and `@pl.program`.

## Where does the addition run?

`@pl.jit` marks the entry point. The scope `with pl.at(level=pl.Level.CORE_GROUP):` places the addition on a core group. To call the same computation from several places, define it separately with `@pl.jit.incore`. The orchestration code submits tasks to the Simpler runtime, which uses data dependencies to decide when each task can start.

Use tensors to write formulas over entire arrays. Use tiles to control how much data to load at a time and where to start reading. The square example below compares the two approaches.

To follow the [architecture map](../index.md) through compilation, see how the parser records Python code in the [intermediate representation (IR)](../dev/ir/index.md).

## Quickstart: the three levels in one program

Below, the same computation — `x * x` — is written twice: once at tensor level, once at
tile level. Both are `@pl.jit.incore` device kernels, and one orchestration entry
dispatches both.

```python
import pypto.language as pl

@pl.jit.incore
def square_tensor(
    x: pl.Tensor[[128, 128], pl.FP32],
    out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
):
    # Tensor level: name the whole array. Placement and movement are the compiler's.
    out[:] = pl.mul(x, x)
    return out

@pl.jit.incore
def square_tile(
    x: pl.Tensor[[128, 128], pl.FP32],
    out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
):
    # Tile level: name the on-chip buffer, and move the data yourself.
    t = pl.load(x, [0, 0], [128, 128])
    y = pl.mul(t, t)
    pl.store(y, [0, 0], out)
    return out

@pl.jit
def levels(
    x: pl.Tensor[[128, 128], pl.FP32],
    out_t: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
    out_k: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
):
    # Control plane: no computation, just dispatch.
    out_t = square_tensor(x, out_t)
    out_k = square_tile(x, out_k)
    return out_t, out_k
```

The two kernels are interchangeable to the caller and produce the same numbers. They
differ only in how much you said out loud:

| What differs | `square_tensor` | `square_tile` |
| ------------ | --------------- | ------------- |
| What you name | The whole array `x` | The on-chip buffer `t` |
| Data movement | Compiler inserts it | You write `pl.load` / `pl.store` |
| Region | Implicit — the whole tensor | Explicit — offsets `[0, 0]`, shape `[128, 128]` |
| Memory space | Compiler chooses | You may pass `target_memory=` |
| Lines of code | 1 | 3 |

`ConvertTensorToTileOps` turns the first into something very close to the second — compare
the pass dumps to see it happen. So tile level is not a different language; it is the same
program with the choices spelled out. You descend when a choice matters: which region, when
it lands on chip, which buffer it lands in, how it is reused.

Compiling `levels` produces **two** device kernels, one per `.incore` function:

```text
kernels/aiv/square_tensor.cpp
kernels/aiv/square_tile.cpp
```

The three levels, and where each appears above:

| Level | What you name | In this example | Who decides placement |
| ----- | ------------- | --------------- | --------------------- |
| **Tensor** | Whole arrays in DDR | `square_tensor`; also `levels`, which only passes arrays around | The compiler |
| **Tile** | On-chip buffers | `square_tile` — `pl.load`, `pl.mul`, `pl.store` | You |
| **Block** | Cores and their coordination | Not used here. `pl.at(level=...)` names one core group; `pl.spmd` and `pl.cluster` go further | You, explicitly |

`pl.at` is the Block-level knob you meet first, and `@pl.jit.incore` is why this example
does not need it: an `.incore` function is already placed on a core. A single-function
kernel has no sub-function to carry that placement, so it opens the scope inline with
`with pl.at(level=pl.Level.CORE_GROUP):` — see [Writing tensor-level kernels](02-quickstart.md).

Like `out[:] = pl.add(a, b)` in the [tensor example](02-quickstart.md), `square_tensor` gives the formula. The `square_tile` version also spells out the loads and store. Use block-level constructs to divide work across cores.

## Mechanics

### Control plane and execution plane

Execution is split across two planes. `Orchestration` sits on the control plane, and the
InCore family (`InCore`, and the `AIC` / `AIV` / `Group` / `Spmd` forms the compiler
derives from it) sits on the execution plane:

```text
Orchestration                 control plane
  │  creates tensors, dispatches tasks, carries loop state
  │  never touches tile memory
  ▼
InCore (AIC / AIV)            execution plane
     loads, computes, stores
     never allocates tensors or dispatches work
```

`Opaque` and `Inline` are the two values that carry **no** plane, and for opposite
reasons: `Opaque` has not committed to one yet, and `Inline` never reaches code
generation as a function at all.

| Value | Plane | Meaning |
| ----- | ----- | ------- |
| `Orchestration` | Control | Allocates tensors and submits tasks |
| `InCore` | Execution | Compute kernel on an AICore |
| `AIC` / `AIV` / `Group` / `Spmd` | Execution | Produced by the compiler when it splits and outlines your code — you rarely write these by hand |
| `Opaque` | none (yet) | Default. No specific execution context; a building block that takes its plane from where it is used |
| `Inline` | none | Spliced into every call site by the first pass; leaves no function behind, so it never has a plane of its own |

A function's `level` and `role` refine this further — `pl.Level.HOST` with
`pl.Role.Orchestrator` marks the host orchestrator of a distributed program. (There is
no `FunctionType.Host`; the level/role pair is how host-ness is expressed.)

### The compilation pipeline

```text
Python DSL          @pl.jit / @pl.program parse source into IR
     │
     ▼
IR                  immutable tree, shared across the whole compilation
     │
     ▼
Pass pipeline       the default strategy, in order: inline, SSA, outline scopes, tensor->tile,
     │              layout, memory planning, task dependencies, ...
     ▼
CodeGen             device kernels (.pto -> C++) + orchestration C++
```

Each stage is observable. `lower()` specializes the JIT function, runs the configured
pass pipeline, and returns the post-pass `ir.Program`; call `program.as_python()` on that
result to inspect the final lowered IR. By contrast, `CompiledProgram.program` retains
the specialized pre-pass program, not the pass pipeline's output. When `compile()` is
called with `dump_passes=`, it writes a snapshot after every pass; `lower()` never writes
pass snapshots. The passes themselves are documented individually in
[Passes](../dev/passes/index.md), numbered in execution order.

`lower()` performs no code generation and does not populate the compiled-program cache.
Use `compile()` to verify code generation. (`@pl.jit` functions have no `as_python()` of
their own; inspect the `lower()` result for post-pass IR, or
`compiled.program.as_python()` for the specialized pre-pass IR retained after
`compile()`.)

Two properties of the IR matter to you as a user:

- **It is SSA.** Every binding is written once. Rebinding a name in Python source is
  fine — the parser renames, and threads a value rebound inside a loop through that loop
  as a carried value. That is why `acc = pl.add(acc, ...)` inside `pl.range` works despite
  the IR having no mutation.
- **It is immutable.** Passes build new IR rather than mutating it, which is what makes
  per-pass snapshots meaningful for debugging.

### Hardware loops

For a loop that must use a hardware loop when the target supports it, use
`pl.hardware_loop(stop, *, init_values=None)` inside `pl.reg_scope()`. It fixes
start to zero and step to one, and supports loop-carried values through
`init_values`. Target qualification and final artifact evidence are checked
during code generation.

See [Control Flow](../dev/language/01-statements.md) for the full contract.

### Memory hierarchy

Tile-level code is explicit about memory because the hardware is. `pl.load` and
`pl.move` take a `target_memory=` argument naming where the data should land:

The on-chip spaces are **six distinct buffers, not a nesting**. `Left` is not a region
inside `Mat`, and `Acc` is not inside `Right` — they are separate hardware buffers that
data moves *between*.

| Space | Enum | Hardware | Reachable directly from DDR? |
| ----- | ---- | -------- | ---------------------------- |
| DDR | `pl.Mem.DDR` | Off-chip global memory | — this *is* DDR; `pl.Tensor` parameters live here |
| Vec | `pl.Mem.Vec` | Unified buffer | **Yes** — the default `pl.load` target |
| Mat | `pl.Mem.Mat` | L1 | **Yes** — `pl.load(..., target_memory=pl.Mem.Mat)` |
| Left | `pl.Mem.Left` | L0A, matmul left operand | No — only via `pl.move` from `Mat` / `Vec` |
| Right | `pl.Mem.Right` | L0B, matmul right operand | No — only via `pl.move` |
| Acc | `pl.Mem.Acc` | L0C, matmul accumulator | No — `pl.matmul` writes it |
| Bias | `pl.Mem.Bias` | Bias buffer on the AIC core | No — only via `pl.move` |

`pl.MemorySpace` and `pl.Mem` are the same enum under two names.

That last column is the load-bearing constraint: **a DDR-facing load can only land in `Vec`
or `Mat`.** When a consumer needs `Left` / `Right` / `Acc` / `Bias`, the producer stops at
`Mat` (or `Vec`) and `InferTileMemorySpace` inserts a `tile.move` to reach the specialized
space — which is why the matmul path below has an explicit `pl.move` step.

Dataflow, as opposed to containment. The two matmul operands **converge** on `Acc`, so this
is a graph, not a tree:

```text
       pl.load(target_memory=Mat)      pl.move(Left)
  DDR ────────────────────────► Mat ─────────────────► Left ┐
                                                            │  pl.matmul
                                                            ├──────────► Acc ──────► DDR
  DDR ────────────────────────► Mat ─────────────────► Right┘                pl.store
       pl.load(target_memory=Mat)      pl.move(Right)

       pl.load()                  elementwise ops              pl.store()
  DDR ───────────► Vec ─────────────────────────────► Vec ───────────────► DDR
       (default)
```

The matmul path is the reason these spaces are exposed rather than hidden: operands have to
reach L0A/L0B through L1, and the result accumulates in L0C.

```python
@pl.jit.incore
def mm(
    a: pl.Tensor[[32, 32], pl.FP16],
    b: pl.Tensor[[32, 32], pl.FP16],
    out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
):
    a_l1 = pl.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
    b_l1 = pl.load(b, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
    a_l0a = pl.move(a_l1, target_memory=pl.Mem.Left)
    b_l0b = pl.move(b_l1, target_memory=pl.Mem.Right)
    c_acc = pl.matmul(a_l0a, b_l0b)      # lands in Acc
    pl.store(c_acc, [0, 0], out)         # Acc -> DDR
    return out
```

You do not always have to write this out — a tensor-level `pl.matmul` is lowered into
this chain for you. Writing it by hand is what buys control over tiling and residency.

### The execution model

PyPTO generates both the device kernels and the C++ orchestration code.
When the program runs, the orchestration code **submits tasks** to Simpler.
Simpler schedules the tasks according to their dependencies.

```text
compiled program
 ├── orchestration/   C++ that submits tasks and carries loop state
 └── kernels/         device kernels, one per InCore function
                          │
                    Simpler scheduler
                          │  derives / consumes the task dependency graph
                          ▼
                    AICore execution
```

**Submitting two tasks in sequence does not guarantee that they run in sequence.**
By default, Simpler tracks which buffers each task reads and writes. If one task
writes a buffer and the next reads it, the reader waits for the writer. You can
also [declare a dependency explicitly](tasks/02-submit.md).

The hardware those tasks land on is organized in clusters: **1 Cube core and 2 buddy
Vector cores** sharing a flag-based synchronization mechanism. That shape is why mixed
kernels and cross-core pipelines exist as concepts; see
[Cluster Architecture](../reference/pto-isa/00-cluster_architecture.md).

## Edge Cases

> **Fatal pitfall:** statement order in an Orchestration function does not constrain
> execution order. If two dispatches must run in sequence, that sequence has to be
> expressed through an explicit dependency or a buffer dependency that Simpler can
> track. Relying on source order alone leaves the runtime free to overlap them, and the
> result is a race that reproduces intermittently and disappears under a debugger.

| Symptom | Likely cause | Fix |
| ------- | ------------ | --- |
| **Results change between runs** | Two tasks that must be ordered have nothing expressing that order | State the dependency explicitly; source order alone does not order them |
| **`pl.load` directly in a `@pl.jit` body fails** | Tile operations used on the control plane | Wrap them in `with pl.at(level=...)`, or move them into a `@pl.jit.incore` sub-function |
| **`pl.create_tensor` inside a `@pl.jit.incore` function fails** | Tensor allocation used on the execution plane | Allocate on the control plane, or take the buffer as a `pl.Out[...]` parameter |
| **A value written in a loop is empty afterwards** | The carried value never leaves the loop | Rebind it each iteration (`acc = pl.add(acc, ...)`) and read it after the loop |
| **`pl.matmul` rejects its operands** | Operands not in `Left` / `Right` | `pl.load` to `Mat`, then `pl.move` to `Left` / `Right` |

## See Also

- [Control Flow](../dev/language/01-statements.md) — loop forms and hardware-loop requirements.
- [Writing tensor-level kernels](02-quickstart.md) — the examples this page explains.
- [Language Guide](language/index.md) — the full surface: types, functions, control flow, memory, scopes and tasks, directives.
- [Passes](../dev/passes/index.md) — every pass in the pipeline, in execution order.
- [IR Overview](../dev/ir/00-overview.md) — the IR's structure and design principles.
- [Cluster Architecture](../reference/pto-isa/00-cluster_architecture.md) — the Cube + Vector cluster the execution model targets.
