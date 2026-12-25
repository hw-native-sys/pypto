# InjectGMPipeBuffer Pass

Injects the `__gm_pipe_buffer` workspace parameter for cross-core pipes on backends that route slot data through GM (currently Ascend910). Runs immediately after `ExpandMixedKernel`.

## Overview

On Ascend910, cross-core `tpush`/`tpop` rides through a shared GM buffer instead of a direct inter-core fabric. After `ExpandMixedKernel` has split mixed InCore functions into AIC/AIV pairs and prepended `aic_initialize_pipe` / `aiv_initialize_pipe`, this pass:

1. Finds every function whose body issues `aic_initialize_pipe` or `aiv_initialize_pipe`.
2. Adds a fresh `__gm_pipe_buffer` Out-tensor parameter to each such function.
3. Propagates the parameter upward through the call graph: any caller of a function that took the new parameter also gets it added (so the workspace flows from Orchestration down to AIC/AIV).
4. Stop at Orchestration or Graph boundaries. Each launch gets a private placeholder `tensor.create` that codegen sizes for the target.

For cross-core pipes the pass wires the `__gm_pipe_buffer` argument through IR. GM buffer footprint and slot allocation
are codegen responsibilities: codegen sizes bidirectional `dir_mask=3` pipes as one shared bidirectional
workspace, and otherwise allocates disjoint GM regions per `(pipe id, direction)` so PTO codegen can map
each explicit frontend pipe independently.

On Ascend950, `pld.tile.get_async` and `pld.tile.put_async` share one `__urma_scatter_scratch` parameter.
Each task reserves 64 bytes per physical AIV. Gather PUT writes its source descriptor there.
Contiguous GET uses the same calling convention.

Both workspaces become the last `Out` parameter, before trailing communication contexts.
Non-void functions append the workspace parameter itself to their returns. Callers project
only the results they used before. For example, a `Submit` returning `(out, tid)` now returns
`(out, scratch, tid)`, and the caller reads slots 0 and 2. Void functions stay void.

For A3 RDMA, the pass checks that the session runs in an InCore function and that
its UB tile resolves to Vec. `ConvertTensorToTileOps` already bound that tile.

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
1. Find functions initializing a pipe or submitting a URMA transfer.
2. Propagate the requirement to callers and all members of a shared Group.
   Stop at Orchestration or Graph and record those callers for allocation.
3. Plan argument positions and return slots before rewriting bodies. Update
   Call and Submit operands, result types and projections. Forward the same
   workspace within a task and allocate one per launch at the boundary.
```

## Example

**Before** (after `ExpandMixedKernel`, Ascend910):

```python
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIC)
    def compute_aic(
        self, x: pl.Tensor[[16, 128], pl.FP32], y: pl.Tensor[[16, 128], pl.FP32],
        out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
    ):
        peer = pl.import_peer_buffer(name="c2v", peer_func="compute_aiv")
        pl.aic_initialize_pipe(peer, pl.const(0, pl.INT32), dir_mask=1, slot_size=512)

    @pl.function(type=pl.FunctionType.AIV)
    def compute_aiv(
        self, x: pl.Tensor[[16, 128], pl.FP32], y: pl.Tensor[[16, 128], pl.FP32],
        out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
    ) -> pl.Tensor[[16, 128], pl.FP32]:
        buf = pl.reserve_buffer(name="c2v", size=4096, base=0x1000)
        pl.aiv_initialize_pipe(buf, pl.const(0, pl.INT32), dir_mask=1, slot_size=512)
        return out_0

    @pl.function(type=pl.FunctionType.Group)
    def compute(
        self, x: pl.Tensor[[16, 128], pl.FP32], y: pl.Tensor[[16, 128], pl.FP32],
        out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
    ) -> pl.Tensor[[16, 128], pl.FP32]:
        self.compute_aic(x, y, out_0)
        updated = self.compute_aiv(x, y, out_0)
        return updated

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, x: pl.Tensor[[16, 128], pl.FP32], y: pl.Tensor[[16, 128], pl.FP32],
        out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
    ) -> pl.Tensor[[16, 128], pl.FP32]:
        updated = self.compute(x, y, out_0)
        return updated
```

**After**:

The example uses `scratch` for the compiler-generated `__gm_pipe_buffer` and omits the compute operations.

```python
@pl.program
class After:
    @pl.function(type=pl.FunctionType.AIC)
    def compute_aic(
        self, x: pl.Tensor[[16, 128], pl.FP32], y: pl.Tensor[[16, 128], pl.FP32],
        out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
        scratch: pl.Out[pl.Tensor[[1], pl.FP32]],
    ):
        peer = pl.import_peer_buffer(name="c2v", peer_func="compute_aiv")
        pl.aic_initialize_pipe(peer, pl.const(0, pl.INT32), dir_mask=1, slot_size=512)

    @pl.function(type=pl.FunctionType.AIV)
    def compute_aiv(
        self, x: pl.Tensor[[16, 128], pl.FP32], y: pl.Tensor[[16, 128], pl.FP32],
        out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
        scratch: pl.Out[pl.Tensor[[1], pl.FP32]],
    ) -> tuple[pl.Tensor[[16, 128], pl.FP32], pl.Tensor[[1], pl.FP32]]:
        buf = pl.reserve_buffer(name="c2v", size=4096, base=0x1000)
        pl.aiv_initialize_pipe(buf, pl.const(0, pl.INT32), dir_mask=1, slot_size=512)
        return out_0, scratch

    @pl.function(type=pl.FunctionType.Group)
    def compute(
        self, x: pl.Tensor[[16, 128], pl.FP32], y: pl.Tensor[[16, 128], pl.FP32],
        out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
        scratch: pl.Out[pl.Tensor[[1], pl.FP32]],
    ) -> tuple[pl.Tensor[[16, 128], pl.FP32], pl.Tensor[[1], pl.FP32]]:
        self.compute_aic(x, y, out_0, scratch)
        results = self.compute_aiv(x, y, out_0, scratch)
        updated = results[0]
        return updated, scratch

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, x: pl.Tensor[[16, 128], pl.FP32], y: pl.Tensor[[16, 128], pl.FP32],
        out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
    ) -> pl.Tensor[[16, 128], pl.FP32]:
        scratch = pl.tensor.create([1], dtype=pl.FP32, layout=pl.TensorLayout.ND, manual_dep=True)
        results = self.compute(x, y, out_0, scratch)
        updated = results[0]
        return updated
```

## Implementation

**Header**: `include/pypto/ir/transforms/passes.h`

```cpp
Pass InjectGMPipeBuffer();
```

**Implementation**: `src/ir/transforms/inject_gm_pipe_buffer_pass.cpp`

- `ScratchUseFinder` finds operations requiring workspace.
- `AddScratchParam` inserts the parameter and extends non-void result types.
- `ScratchRewriter` updates returns, launches and projections, using `CreateScratchTensor` for allocation.

**Python binding**: `python/bindings/modules/passes.cpp`

```cpp
passes.def("inject_gm_pipe_buffer", &pass::InjectGMPipeBuffer,
           "Inject __gm_pipe_buffer workspace parameter for GM-routed cross-core pipes");
```

**Tests**: `tests/ut/ir/transforms/test_inject_gm_pipe_buffer.py` and `tests/ut/codegen/distributed/test_distributed_pto_codegen.py`.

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
| Stop at Orchestration and Graph | Each launch gets its own workspace |
| Keep IR allocation as a placeholder | Keeps the IR pass focused on argument wiring while codegen handles backend footprint and per-pipe GM offsets |
