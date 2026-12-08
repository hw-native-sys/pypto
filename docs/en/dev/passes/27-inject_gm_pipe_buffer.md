# InjectGMPipeBuffer Pass

Injects the `__gm_pipe_buffer` workspace parameter for cross-core pipes on backends that route slot data through GM (currently Ascend910). Runs immediately after `ExpandMixedKernel`.

## Overview

On Ascend910, cross-core `tpush`/`tpop` rides through a shared GM buffer instead of a direct inter-core fabric. After `ExpandMixedKernel` has split mixed InCore functions into AIC/AIV pairs and prepended `aic_initialize_pipe` / `aiv_initialize_pipe`, this pass:

1. Finds every function whose body issues `aic_initialize_pipe` or `aiv_initialize_pipe`.
2. Adds a fresh `__gm_pipe_buffer` Out-tensor parameter to each such function.
3. Propagates the parameter upward through the call graph: any caller of a function that took the new parameter also gets it added (so the workspace flows from Orchestration down to AIC/AIV).
4. Stops at Orchestration functions — they do **not** receive the parameter. Instead, the pass injects a per-call-site placeholder `tensor.create` that codegen later sizes and materializes on the host side.

For cross-core pipes the pass wires the `__gm_pipe_buffer` argument through IR. GM buffer footprint and slot allocation
are codegen responsibilities: codegen sizes bidirectional `dir_mask=3` pipes as one shared bidirectional
workspace, and otherwise allocates disjoint GM regions per `(pipe id, direction)` so PTO codegen can map
each explicit frontend pipe independently.

On Ascend950, `pld.tile.get_async` and `pld.tile.put_async` use the same parameter and call-site allocation mechanism for `__urma_scatter_scratch`. Each task receives one cache line per physical AIV, shared by both directions: a Scatter descriptor pair and a Gather descriptor pair are both 64 bytes, so a kernel using both still takes one `Out` parameter. Simpler consumes the descriptors during submission.

**Requirements**:

- Input IR must have AIC/AIV split with cross-core pipe setup already in place (run `ExpandMixedKernel` first).
- The backend requests GM pipe storage or a positive URMA Scatter scratch size.

**When to use**: Run after `ExpandMixedKernel` when targeting a backend that requests either workspace. The default tile pipeline already places it in the correct slot.

> **Note**: This pass was extracted from `ExpandMixedKernel` to keep that pass focused on the AIC/AIV split logic and to scope the GM-workspace concern to a single, backend-gated transform.

## API

| C++ | Python | Level |
| --- | ------ | ----- |
| `pass::InjectGMPipeBuffer()` | `passes.inject_gm_pipe_buffer()` | Program-level |

**Python usage**:

```python
from pypto.pypto_core import passes

inject_pass = passes.inject_gm_pipe_buffer()
program = inject_pass(program)
```

## Algorithm

```text
Phase 1 — Discover seed functions:
  Walk every function. A function is a "seed" if its (recursively flattened)
  body contains an aic_initialize_pipe or aiv_initialize_pipe op.

Phase 2 — Append the parameter to each seed (and propagate upward):
  Use a worklist seeded with seed functions. For each function F popped:
    - Append __gm_pipe_buffer (Out-tensor) to F's parameter list.
    - For every caller C of F that also lives in the program:
        - If C is Orchestration: record C in orch_needs_tensor_create.
        - Otherwise: rewrite C's call site to forward C's own __gm_pipe_buffer
          argument, and enqueue C onto the worklist if it has not been
          rewritten yet.

Phase 3 — Inject tensor.create at Orchestration call sites:
  For each Orchestration function recorded in orch_needs_tensor_create,
  prepend a placeholder tensor.create and rewrite each affected call to pass it.
  Codegen computes the final allocation shape from initialize_pipe metadata.
```

## Example

**Before** (after `ExpandMixedKernel`, Ascend910):

```python
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIC)
    def compute_aic(self, x, y, out_0):
        # ... aic_initialize_pipe(...) and Cube ops ...

    @pl.function(type=pl.FunctionType.AIV)
    def compute_aiv(self, x, y, out_0):
        # ... aiv_initialize_pipe(...) and Vector ops ...

    @pl.function(type=pl.FunctionType.Group)
    def compute(self, x, y, out_0):
        self.compute_aic(x, y, out_0)
        return self.compute_aiv(x, y, out_0)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x, y):
        out_0 = pl.create_tensor([16, 128], dtype=pl.FP32)
        return self.compute(x, y, out_0)
```

**After**:

```python
@pl.program
class After:
    @pl.function(type=pl.FunctionType.AIC)
    def compute_aic(self, x, y, out_0, __gm_pipe_buffer):
        # ... aic_initialize_pipe(...) referencing __gm_pipe_buffer ...

    @pl.function(type=pl.FunctionType.AIV)
    def compute_aiv(self, x, y, out_0, __gm_pipe_buffer):
        # ... aiv_initialize_pipe(...) referencing __gm_pipe_buffer ...

    @pl.function(type=pl.FunctionType.Group)
    def compute(self, x, y, out_0, __gm_pipe_buffer):
        self.compute_aic(x, y, out_0, __gm_pipe_buffer)
        return self.compute_aiv(x, y, out_0, __gm_pipe_buffer)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x, y):
        out_0 = pl.create_tensor([16, 128], dtype=pl.FP32)
        # Injected placeholder; codegen emits the final allocation shape.
        __gm_pipe_buffer = pl.create_tensor([1], dtype=pl.FP32)
        return self.compute(x, y, out_0, __gm_pipe_buffer)
```

## Implementation

**Header**: `include/pypto/ir/transforms/passes.h`

```cpp
Pass InjectGMPipeBuffer();
```

**Implementation**: `src/ir/transforms/inject_gm_pipe_buffer_pass.cpp`

- `ScratchUseFinder` — recursive scan for `aic_initialize_pipe` / `aiv_initialize_pipe` (uses `op_predicates::IsInitializePipe`)
- `AddScratchParam` — append the Out-tensor parameter
- `RewriteCallsForGMBuffer` — rewrite a caller's call sites
- `CreateScratchTensor` — synthesize the Orchestration-side placeholder `tensor.create`
- `RewriteCallsWithPerCallGMBuffer` — drive the Orchestration-side rewrite, hoisting the placeholder and forwarding the workspace per call site

**Python binding**: `python/bindings/modules/passes.cpp`

```cpp
passes.def("inject_gm_pipe_buffer", &pass::InjectGMPipeBuffer,
           "Inject __gm_pipe_buffer workspace parameter for GM-routed cross-core pipes");
```

**Tests**: covered transitively via `tests/ut/ir/transforms/test_expand_mixed_kernel_a2a3.py` (Ascend910 pipelines).

## Pass Properties

| Property | Value |
| -------- | ----- |
| Required | SSAForm, MixedKernelExpanded, NormalizedStmtStructure |
| Produced | SSAForm, MixedKernelExpanded, NormalizedStmtStructure |
| Invalidated | — |

The pass preserves all properties it requires.

## Design Decisions

| Decision | Rationale |
| -------- | --------- |
| Separate from `ExpandMixedKernel` | Keeps the kernel split focused on AIC/AIV body construction and confines the GM-workspace concern to a single, easily disabled pass |
| Backend-gated via `AscendCrossCoreSpec::requires_gm_pipe_buffer` | Lets each backend opt in without scattering `if (backend == "910")` checks in pass code (see `pass-context-config.md`) |
| Detect via `initialize_pipe` ops, not function-name patterns | Robust to renaming and to functions that legitimately do not need cross-core setup |
| Stop propagation at Orchestration | Orchestration is the host-side scheduler; it is the right layer to materialize the workspace and hand it to device-side callees |
| Keep IR allocation as a placeholder | Keeps the IR pass focused on argument wiring while codegen handles backend footprint and per-pipe GM offsets |
