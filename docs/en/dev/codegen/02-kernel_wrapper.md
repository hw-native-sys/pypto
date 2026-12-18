# PTO Kernel Wrapper Generation

When compiling with the PTO backend via `ir.compile()`, a kernel wrapper is automatically generated for each InCore function to bridge the ptoas output to the orchestration calling convention.

## Pipeline

```text
InCore Function → PTOCodegen → .pto → ptoas → .cpp → kernel_wrapper → kernels/aiv/<name>.cpp
```

Each InCore function is compiled independently through ptoas. The final wrapper file combines:

1. **Preprocessed ptoas code** (with `__global__ AICORE` → `static`)
2. **`kernel_entry(__gm__ int64_t* args)`** wrapper that unpacks the args array and forwards to the ptoas function

## Output Structure

When the program contains an Orchestration function, the PTO backend generates the following output structure:

```text
output_dir/
├── passes_dump/                     # IR after each pass
├── ptoas_passes/                    # Optional ptoas IR after each pass
│   └── <kernel-or-group>/            # ptoas/MLIR-managed dump tree
├── ptoas/                           # Intermediates
│   ├── <func_name>.pto              # MLIR from PTOCodegen
│   └── <func_name>.cpp              # C++ from ptoas
├── kernels/aiv/
│   └── <func_name>.cpp              # Final wrapper
├── orchestration/
│   └── <orch_func_name>.cpp         # simpler runtime orchestration code
└── kernel_config.py                 # Runtime/orchestration/kernel config
```

`ptoas_passes/` is emitted only when `ir.compile(...,
dump_ptoas_passes=True)` or `RunConfig(dump_ptoas_passes=True)` is used.

The orchestration codegen generates identical orchestration C++ code using the simpler runtime API (`rt_submit_task`, `make_tensor_external`, etc.).

## Runtime configuration (`kernel_config.py`)

The generated `kernel_config.py` records the Simpler implementation for the
target platform in `RUNTIME_CONFIG["runtime"]`. The platform selects the AICPU
thread count automatically, so the generator omits `aicpu_thread_num`.

Select a `RuntimeKind` through `ir.compile(runtime=...)` or
`PassContext([], runtime=...)`. Runtime-specific IR passes read that selection
through `PassContext::GetRuntime()`. Code generation resolves it for the target
platform before writing `RUNTIME_CONFIG["runtime"]`.

| Compile-time selection | Target | Name in the artifact |
| ---------------------- | ------ | -------------------- |
| `TENSORMAP_AND_RINGBUFFER` | Supported platforms | `tensormap_and_ringbuffer` |
| `HOST_BUILD_GRAPH` | A2/A3, A5, and their simulators | `host_build_graph` |

`passes.runtime_kind_to_name` and `passes.runtime_kind_from_name` convert
compile-time selections. When loading an artifact, the runner reads its
resolved implementation name directly and uses it to select the matching
Simpler runtime. The resolved implementation also participates in the
`@pl.jit` cache key.

Before Simpler `#3262`, `HOST_BUILD_GRAPH_EXPERIMENTAL` selected the original
A5 host graph scheduler, named `host_build_graph`, while `HOST_BUILD_GRAPH`
selected `percounter` on A5. Simpler `#3262` retired the original scheduler and
renamed `percounter` to `host_build_graph`. PyPTO then removed the experimental
runtime option.

For pre-#3262 A5 `GENERATED` artifacts, a recorded `percounter` name points to
an include path that no longer resolves. Delete and recompile those artifacts.
A recorded `host_build_graph` name still resolves, so the loader rebuilds from
source against the current implementation. `_BINARY_SCHEMA = 3` rejects all
schema-2 `BINARY_READY` manifests before constructing any callable. This includes
artifacts recorded under either A5 HBG name, since `host_build_graph` alone
cannot distinguish the original scheduler's binaries from the current ones.

## Argument Unpacking

The wrapper unpacks `int64_t* args` following the standard convention:

| Parameter Type | Unpacking Pattern |
| -------------- | ----------------- |
| `TensorType` | Cast `Tensor::buffer.addr` to the element pointer type, then add `start_offset` in elements |
| `ScalarType` | `uint64_t` → union decode → typed value |

### Deferred GM addresses

`pl.func_attr({"defer_gm_addresses": True})` enables first-use resolution on Ascend 950
AIV EmitC kernels, including the vector member of a mixed group. The default is off.
`AnalyzeAscendKernelAbi` selects slots in the lowered tensors-first order. The Python
binding exposes their element types in `deferred_gm_slots`. Only the private call omits
those pointers. The wrapper passes the original `args` once, sharing the hidden
argument used for asynchronous completion and URMA. Scalars still start after **all**
tensor slots. Each translation unit defines one resolver per deferred element type.

PTOCodegen emits the resolver call and `pto.make_tensor_view` together before the
first direct `tile.load` or `tile.store`. A branch-local view stays in that branch.
For an unconditional transfer in a provably nonempty loop, the pair goes before the
loop. For example, in `if n > 0` followed by `pl.range(n)`, zero iterations skip the
descriptor read and all other iterations share one view.

Dynamic shape sources, explicit views, distributed tensors and `__gm_pipe_buffer`
keep entry unpacking. The same fallback applies to unrecognized consumers, ambiguous
aliases, uses in sibling branches, and loops whose first iteration cannot be proved.

## SPMD Identity Parameters

`tile.get_block_idx()`, `tile.get_block_num()`, and `tile.get_subblock_idx()`
lower to synthetic `i32` parameters that PTOCodegen appends at the **end** of
the `func.func` signature using named SSAs (`%__pypto_spmd_block_idx`,
`%__pypto_spmd_block_num`, `%__pypto_spmd_subblock_idx`). The IR contract for
these ops is unchanged — the synthetic params live only in the generated
MLIR / C++ and never appear in `Function.params`. They are appended in the
canonical order `block_idx, block_num, subblock_idx`, each gated
independently on the ops the function actually uses.

```mlir
func.func @spmd_kernel(%arg0: !pto.ptr<f32>, %arg1: !pto.ptr<f32>,
                       %__pypto_spmd_block_idx: i32,
                       %__pypto_spmd_block_num: i32)
                       attributes { ... } {
  %0 = arith.index_cast %__pypto_spmd_block_idx : i32 to index
  // ... use %0 as the block index ...
}
```

The kernel wrapper resolves the runtime values once from
`intrinsic.h::get_block_idx(args)` / `get_block_num(args)` and forwards them
as the trailing two call args:

```cpp
extern "C" __aicore__ __attribute__((always_inline))
void kernel_entry(__gm__ int64_t* args) {
    // Read logical SPMD block identity from runtime dispatch payload
    int32_t __pypto_spmd_block_idx = get_block_idx(args);
    int32_t __pypto_spmd_block_num = get_block_num(args);

    // ... tensor / scalar / dyn-dim unpacking ...

    // Forward to ptoas-generated function (block args at the end)
    spmd_kernel(a, out, __pypto_spmd_block_idx, __pypto_spmd_block_num);
}
```

**subblock_idx (AIV lane).** `tile.get_subblock_idx()` uses the same
synthetic-param channel: the wrapper resolves it from
`intrinsic.h::get_sub_block_id(args)` (the runtime per-core lane id the
scheduler stores in `GlobalContext.sub_block_id`) and appends
`__pypto_spmd_subblock_idx` after any block-identity args. It deliberately
reads the runtime lane id rather than the ccec `get_subblockid()` register,
which returns a stale value under the `tensormap_and_ringbuffer` dispatch.

Split AIV FIFO endpoints use that runtime value even when the tensor program
does not call `tile.get_subblock_idx()`: after PTOAS lowers a split endpoint,
the wrapper backend forwards the lane as the third argument of PTO-ISA's
explicit `TPUSH(pipe, tile, subblock_id)` / `TPOP(...)` overload. If the
function has no synthetic subblock parameter already, the backend adds a
private trailing parameter to the generated function. The explicit overload
derives the byte offset from each call's actual tile type, so one automatic
pipe can safely carry differently sized sequential transfers. Like block
identity, the wrapper resolves the runtime lane unconditionally because
`GlobalContext.sub_block_id` is populated by the scheduler on every platform.
The endpoint argument is build-guarded: device builds pass the lane to the
explicit overload, while CPU simulation and in-core cost-model builds retain
PTO-ISA's normal two-argument endpoint because those implementations already
model their lane context and do not expose the device-only explicit-lane
overload.

**Detection scope.** Both layers detect SPMD usage on a per-function basis:

- `MemRefCollectorVisitor::UsesSpmdBlockOps` / `UsesSubblockOp` (C++,
  `src/codegen/pto/pto_codegen.cpp`) drive whether PTOCodegen appends the
  block / subblock params to a given function's signature.
- `_uses_spmd_block_ops` / `_uses_dynamic_subblock_id` (Python,
  `python/pypto/backend/pto_backend.py`) drive whether the wrapper appends the
  matching locals to the inner call site. Split `TPUSH` / `TPOP` endpoints are
  additionally detected by `_runtime_split_fifo_endpoint_counts`; they reuse
  that subblock argument or request the private one described above.

For non-SPMD sibling functions in an SPMD group (`group_uses_spmd=True` but
the function itself does not call `tile.get_block_*`), the wrapper still
declares the two block locals because the `__gm_pipe_buffer` sharding logic in
`_generate_arg_unpacking` consumes them — but it does **not** append them to
the inner call, matching the function's MLIR signature.

This replaces the earlier macro-shadow + `[[block_local]] static` /
`static thread_local` bridge plus `#pragma push_macro` / `#undef` /
`pop_macro` dance. Block and lane identity now flow through the call graph like
every other per-launch value (tensor pointers, scalar args, dynamic dims).

## Implementation

**Module**: `python/pypto/backend/pto_backend.py`

Key functions:

- `generate()` — entry point: produces all PTO backend files (kernels + orchestration + config)
- `_preprocess_ptoas_output()` — strips duplicate includes, makes functions static
- `_generate_arg_unpacking()` — generates C++ unpacking code from IR parameter types
- `_generate_kernel_wrapper()` — assembles the complete wrapper file

## See Also

- [PTO Codegen](00-pto_codegen.md): Generating the device-kernel MLIR
- [Orchestration Code Generation](01-orchestration_codegen.md): Generating the host-side launch code
