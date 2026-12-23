# MaterializeCommDomainScopes Pass

## Overview

`MaterializeCommDomainScopes` walks each host-orchestration function and assembles the
host-side metadata that the distributed runtime needs in order to size and
populate per-rank communication windows. It is the structural analogue of
[`InitMemRef`](38-init_memref.md): it traces an allocation through to its
consumption points, constructs a back-reference object, and threads it onto
the IR types so downstream codegen has O(1) access.

| Aspect | `MemRef` side | `WindowBuffer` side |
| ------ | ------------- | ------------------- |
| Allocation op | `tile.alloc(memory_space, size_in_bytes)` | `pld.tensor.alloc_window_buffer(size_in_bytes)` |
| Assignment LHS at parse time | `Var(PtrType)` | `Var(PtrType)` (same singleton) |
| Wrapper Var subclass | `MemRef` | `WindowBuffer` |
| Wrapper's SSA-edge type | `MemRefType` (singleton) | `WindowBufferType` (singleton) |
| Built by | `InitMemRef` | **`MaterializeCommDomainScopes`** (this pass) |
| Threaded back onto | `TensorType.memref_` | `DistributedTensorType.window_buffer_` |
| IR-level registry | `Program.functions_` (alloc stmts) | `CommDomainScopeStmt` wrapping each host_orch body (one per inferred comm domain) |

External HOST parameters receive their buffer slot and domain from the entry ABI. Only local allocations create an owning scope.

For HOST SPMD the outer launch supplies the worker set. The launch retains
its original order, so a group on `[2, 0]` can use a domain with members `[0, 2]`.
Lookup uses the worker ID. Codegen emits one ordering token slot per domain
and one context slot per distributed CHIP formal, including repeated contexts.
CCU registrations refer to the underlying CHIP callable and are indexed by worker.
All participants in a CCU collective must be present.

## Async workspace engines

`CommDomainScopeStmt.engines` records the async workspace engines required by a
communication domain. Before grouping allocations, this pass traces engine uses
through `Call`/`Submit` arguments, returned aliases, views and loop carries to
each underlying window-buffer allocation. Uncalled functions do not configure
unrelated buffers. Creating a URMA session requires URMA on the window that supplies
its context, even when the session issues no transfers. For external HOST windows,
codegen traces the materialized context parameter back to its paired window. An
external window that also needs MTE is rejected even if HOST allocates other windows.

A3 RDMA event transfers require both endpoint windows in the same RDMA domain.
On A5, Tensor `put_async`/`get_async` and Scatter `pld.tensor.get_async_event` require URMA on
the remote operand. A5 Gather `pld.tensor.put_async_event` requires URMA on the destination window. A local source window can belong to any domain. Its other uses determine its engine requirements. The Gather session is tied to the destination window. `remote_load`/
`remote_store` and `put`/`get` require MTE on their remote operand, including
lowered tile forms. An allocation requiring both is rejected, regardless of
peer rank; two views of one allocation cannot be separated into different domains.
MTE is an internal classification, not a runtime workspace-engine name.

Domains are grouped by **device coverage, memory source and engine**. MTE, URMA,
CCU_SCHED and CCU_MS each use a separate domain. MTE uses an empty workspace
list except for [A2/A3 Host peer mappings](#host-ddr-windows). URMA requests
`urma`, and each CCU mode requests `ccu` with its own mode.
If one allocation requires two engines, compilation rejects it. A local-only slot
joins the sole engine used by its coverage and memory source. With multiple engines
or no engine, it joins the default domain.
Allocation order determines domain and slot order.

Collectives contribute requirements per operand: ordinary collective remote
payloads, signals and remotely read send counts require MTE; indexed all-to-all-v
requires URMA only for its target, and MTE for signal and send counts. Local
input, receive counts and index operands impose no remote-engine requirement.
The same rules cover public ops, HOST builtins and synthesized CHIP kernels;
lowered `notify` operations retain the signal's MTE requirement. Each remote
operand receives its own context. Operands need not share a domain; callers
ensure compatible participants, rank ordering and collective semantics.

Re-running the pass refreshes requirements and splits existing scopes when
needed, preserving the `WindowBuffer` objects referenced by tensor views.
Distributed codegen only renders `workspace_engines` from the resulting IR;
it does not infer requirements. Structural comparison, serialization and text
round trips preserve the field.

## Position in the pipeline

```text
... -> ExpandManualPhaseFence -> SynthesizeAllReduceSignals -> MaterializeCommDomainScopes -> MaterializeAsyncSessions -> LowerHostTensorCollectives -> MaterializeDistTensorCtx -> Simplify (final)
```

The pass runs near the end of the default pipeline, before
[`MaterializeAsyncSessions`](51-materialize_async_sessions.md),
[`LowerHostTensorCollectives`](52-lower_host_tensor_collectives.md) and the final
`Simplify`. `MaterializeAsyncSessions` follows immediately because it needs the
comm domains this pass materializes to be in place; it keys on the engine and the
originating window — the distributed tensor the session's context was queried
from, not the context value itself — so two distinct context `Var`s denoting one
domain are merged.
None of the intervening passes between `InlineFunctions` and here
touches the host_orch alloc/window/dispatch chain: host_orch is never
tile-lowered, and L2 (chip-level) orchestrations are never inlined into L3, so
the alloc / view / dispatch sites this pass needs are still discoverable. Running
late keeps the producing IR fully canonicalised before the descriptor analysis
kicks in, and any constant folding that the trailing `Simplify` does on the
collected sizes is applied uniformly.

## Algorithm

For every host-orchestration function (`Function::level_ == Level::HOST` and
`Function::role_ == Role::Orchestrator`, regardless of `func_type_`):

1. **Collect allocations.** Find every `AssignStmt` whose RHS is a
   `pld.tensor.alloc_window_buffer(size, *, name)` Call. Record `(ptr_var, size_expr,
   name, span, call)`.

2. **Collect views.** For every `AssignStmt` whose RHS is a
   `pld.tensor.window(ptr_var, [shape], *, dtype)` Call referencing a recorded
   `ptr_var`, record the binding `view_var → alloc`.

3. **Scan dispatches.** Walk the body with a stack of enclosing `ForStmt`s.
   For every Call whose `op_` is a `GlobalVar` resolving to a chip-level
   orchestration, read `attrs["device"]` and infer a **device descriptor**
   from the device expression in the current loop context:

   | `device=` shape | Descriptor |
   | --------------- | ---------- |
   | `ConstInt(N)` | `subset = {N}` |
   | `IterArg of for r in pl.range(pld.system.world_size())` | `kAll` |
   | `IterArg of for r in pl.range(ConstInt(N))` | `subset = {0, …, N − 1}` |
   | other | `pypto::ValueError` |

   Every positional dispatch arg that is a recorded view Var contributes that
   descriptor to its underlying allocation.

4. **Merge descriptors.** Per allocation, fold every recorded descriptor:
   any `kAll` ⇒ `kAll`; otherwise union the subsets. A host-level collective's
   signal (and, for `pld.tensor.all_to_all_v`, its `recv_counts`) carries no
   `device=` of its own, so it inherits device coverage from the collective's
   paired data/target allocation instead — a call may register more than one
   such pairing sharing the same data allocation (`all_to_all_v` registers two:
   one for `signal`, one for `recv_counts`).

5. **Materialise `WindowBuffer`s.** For each allocation construct
   `WindowBuffer(base = ptr_var, size = size_expr, load_from_host = false,
   store_to_host = false)`. The `Var::name_hint_` is inherited from
   `ptr_var->name_hint_`. (Host-staging flags are placeholders for N4+.)

6. **Rewrite view types** *(host_orch only)*. For every view binding, mint a
   fresh `Var` of the same `name_hint_` whose type is
   `DistributedTensorType(shape, dtype, memref, tensor_view, wb)` and run
   `Substitute` to swap every reference to the old view Var with the fresh
   one. `Substitute` rewrites *references* only, so the Call that defines each
   re-typed Var is then re-minted with the same `window_buffer_`-bearing type —
   otherwise the assignment ends the pass with the back-reference on its LHS
   and not on its RHS, violating
   [`AssignTypeSymmetry`](99-verifier.md#built-in-rules). The re-mint only ever
   *adds* the back-reference: it keeps the rebuilt type only when that type is
   structurally equal to the Var's, so a genuine shape / dtype / view
   disagreement is left for the verifier to report. Two `pld.tensor.window`
   views over the same allocation share the same
   `shared_ptr<const WindowBuffer>`. Chip-orch / InCore parameter types are
   not touched.

7. **Cluster into comm domains.** Reject incompatible engine uses of one
   allocation, then walk allocations in source order. Append a slot to the
   matching device-coverage, memory-source and engine-category group, or open
   a new one. Engine requirements are collected before this grouping.

8. **Wrap the body in scope statements.** Build a chain of nested
   `CommDomainScopeStmt`s — one per comm domain, outer = first declared,
   inner = last — and substitute it for the host_orch function body. Each
   scope carries its `devices` list and its slot vector; `name_hint_` is
   set to `"comm_d<n>"` so codegen emits the matching `__comm_d<n>` handle
   variable verbatim.

## Sanity checks

The pass raises `pypto::ValueError` (carrying the alloc's span) if:

- An allocation is used by both URMA and MTE communication primitives.
- An allocation has no `pld.tensor.window` materialisation (dead alloc).
- An allocation has at least one view but no chip-orch dispatch consumes it.
- A `pld.tensor.window` view's dense byte size (`product(shape) * dtype_bytes`)
  exceeds its allocation's logical size. The physical cache-line alignment
  padding is not addressable through a view.
- The `device=` expression on a dispatch is something other than `ConstInt`
  or a recognised `pl.range` induction var.
- Two allocations within the same comm domain share a `name_hint_` (the
  parser already enforces global uniqueness; the pass re-asserts).
- A `pld.tensor.all_to_all_v` call sits inside a `for`/`while` loop in a HOST
  orchestrator — dynamic re-invocation needs loop-carried window lifetime
  management this compiler does not model yet (the credit-based signal itself
  is reusable across sequential calls); same restriction `LowerCompositeOps`
  enforces on the InCore path.

## Output invariants

After the pass:

- Every host_orch function whose body contains at least one alloc has its
  body wrapped in a chain of nested `CommDomainScopeStmt`s (one per
  inferred comm domain, outer = first declared, inner = last).
  Allocation-free host_orchs are left unchanged.
- Every `pld.tensor.window` result Var's type is a `DistributedTensorType` whose
  `window_buffer_` field points to the corresponding `WindowBuffer`, and the
  defining Call carries that same type — both sides of the assignment agree.
- Each `pld.tensor.window` declaration is checked against its allocation's
  logical byte size during materialization when both sizes are statically known.
  Dynamic capacity is checked by host codegen at the window declaration,
  independently of dispatch sites. Host operation support is checked in codegen:
  slice/assemble accept only plain Tensor operands; view/reshape have no
  registered host lowering.
- Every host-level `pld.tensor.allreduce` call has two positional arguments
  after [`SynthesizeAllReduceSignals`](49-synthesize_allreduce_signals.md) runs.
  For an omitted user signal, the second argument is a synthesized Var produced
  by a preceding `pld.tensor.window` assignment.
- `pld.tensor.window` views over the same allocation share the same
  `shared_ptr<const WindowBuffer>` — pointer-equality is a load-bearing
  invariant for downstream codegen.
- Chip-orchestration and InCore parameter types remain `nullopt` on
  `window_buffer_`. N7 codegen reads the back-reference at the *host_orch*
  dispatch site and threads the matching `CommContext` pointer explicitly.

This pass validates capacity at window declarations rather than scanning
expression or function return types across the Program. The property verifier checks
comm-domain structure: nonempty slot lists, non-null slots, and unique slot
ownership across scopes.

## Text round-trip

The ordinary authoring DSL continues to infer communication domains. Printed IR
records the materialized state using private `pl._dump` spellings:

- `comm_domain(name=..., devices=..., slots=[...], attrs={...})` preserves the
  scope boundary, device list, ordered slots, and attributes.
- `window_buffer("buf_window", base="buf", size=16, load_from_host=..., store_to_host=...)`
  defines a slot; `window_ref("buf_window")` refers to that same object from tensor types.
  The label is a text-format reference, not a device ID, slot index, or IR field.
  Labels derive from the printed base variable; suffixes distinguish different
  windows sharing that base. Earlier numeric IDs remain readable.
- `alloc_window_buffer(size, name=...)` preserves the allocation's logical name
  independently of an SSA-renamed result variable.
- `call(op, args, result_type, kwargs=..., attrs=...)` restores a Call directly,
  accepting any result type supported by the type parser. The printer uses it
  for distributed calls whose recorded type must be preserved, including an
  absent back-reference; inference can differ after a pass rewrites the operands.

The parser records window descriptors before parsing the body and resolves them
when their allocation and size expressions are available. Scope slots and tensor
back-references share one reconstructed `WindowBuffer`. These spellings are IR
text syntax, not operations that execute in a kernel.
The descriptor's `base` names the allocation variable defined in the body;
`window_buffer(...)` adds no allocation statement. Its `size` and the allocation
Call's size argument are separate recorded IR fields and are both retained.
Empty scopes print `pass`. Scalar attribute literals such as `-1` remain scalars;
`pl.const(-1, pl.INDEX)` records an IR expression instead.

For a self-contained program, `parse(python_print(program))` must be structurally
equal to `program`, with equal structural hashes. No lowering pass is rerun by
the parser or required from the caller. Statement fragments with references to
absent definitions are outside this contract. Legacy informational
`"window_buffer=<name>"` markers remain readable but do not encode a reference.

## Pass properties

| Field | Value |
| ----- | ----- |
| `required` | `{}` |
| `produced` | `{IRProperty::CommDomainScopesMaterialized, IRProperty::AsyncHandleProvenance}` |
| `invalidated` | `{}` |

The async handle verifier now sees the lowered loop bodies. For example, a GET issued before a single-trip pipeline loop can defer its event inside that loop: after expansion the verifier sees one submission followed by one completion.

## Reference

- Source: [src/ir/transforms/materialize_comm_domain_scopes_pass.cpp](../../../../src/ir/transforms/materialize_comm_domain_scopes_pass.cpp)
- Header: [include/pypto/ir/transforms/passes.h](../../../../include/pypto/ir/transforms/passes.h)
- Schema: [include/pypto/ir/program.h](../../../../include/pypto/ir/program.h)
  defines `WindowBuffer`;
  [include/pypto/ir/stmt.h](../../../../include/pypto/ir/stmt.h) defines
  `CommDomainScopeStmt`.
- DSL: [`pld.tensor.alloc_window_buffer`](../../../../python/pypto/language/distributed/op/tensor_ops.py),
  [`pld.tensor.window`](../../../../python/pypto/language/distributed/op/tensor_ops.py),
  [`pld.system.world_size`](../../../../python/pypto/language/distributed/op/system_ops.py).

## Host DDR windows

`pld.alloc_window_buffer(size, memory_source="host")` selects Host DDR backing;
`"device"` remains the default. The shape/dtype overload accepts the same keyword.
`WindowBuffer.memory_source` preserves this property through cloning, serialization,
and the private `window_buffer` text descriptor. Slots are grouped by both device
coverage and memory source: Host and Device allocations never share a physical domain.

Host codegen requests `AddressSpace.HOST` from Simpler. Host and Device buffers
use the same per-allocation engine analysis and grouping rules described above.
Host backing alone does not request URMA. The per-rank `device_context(rank)` accessor
uses the engines already provisioned on the domain and tracks context lifetime.

On A2/A3, when an operation such as `pld.tile.remote_load` reads a peer's
compiler-owned Host window, the pass requests `workspace_engines=("sdma",)`
for that domain to map peer windows. The access still uses MTE.
Local reads with `pl.load` and peer reads from Device
windows do not request SDMA. When a Host domain requests SDMA, codegen marks
the entry in `host_orch.py` with `_requires_sdma = True`. Both one-shot and
prepared L3 workers combine this flag with L2 prefetch requirements before
selecting the transport and starting Simpler.
[Externally created domains](../../user/distributed/03-execution.md#sharing-an-external-table-between-programs)
bind their memory source after startup and still use explicit settings.

Runtime API capabilities are checked once when loading the generated entry during
worker setup, including `initializer` support when needed; dispatch does not repeat
signature inspection. Simpler validates the platform and runtime combination. The
current runtime submodule includes Simpler #3146: with no workspace engines,
A5 Host domains map local and peer windows for synchronous MTE reads on
`tensormap_and_ringbuffer` and `host_build_graph`. It also includes
Simpler #3174, which preserves the local window base for Host URMA domains.

Engine conflicts are rejected by this pass before domains are created. Separate
buffers using MTE and URMA are separated even when their device coverage and
memory source match. The check classifies the explicit primitives without
inspecting peer values: local rank and single-rank peer `0` are not exemptions
for conflicting uses of one buffer. Ordinary local loads/stores are outside
these primitive families. Notify/wait, builtin internals and external kernels
are outside this conflict check; their own domain and hardware contracts still
apply. `MaterializeDistTensorCtx` only materializes contexts for the resulting
domains.

### Runtime source initialization

Declare a runtime source key with `pld.alloc_window_buffer(size, memory_source="host",
init="engram_l1")`. Compilation records the key and logical byte count; it never opens
or reads files. After compilation, bind one open binary file per domain rank:

```python
from contextlib import ExitStack
from pypto.runtime import DistributedWorker

compiled = program.compile(...)  # no shard files needed here
with ExitStack() as stack:
    shard_files = [stack.enter_context(open(path, "rb")) for path in shard_paths]
    with DistributedWorker(compiled, persistent=True,
                           window_sources={"engram_l1": shard_files}) as worker:
        worker(...)  # creates the domain and loads the files before submitting chip tasks
        worker(...)  # reuses the loaded Host domain
```

`init` must be a non-empty string and is supported only for Host windows. The
`window_sources` mapping belongs to the worker (also accepted by `compiled.prepare`).
The source sequence follows **domain rank order**, including domains covering a subset
of workers. Missing/unused source keys and a wrong rank count raise errors.

The same mapping accepts contiguous CPU `torch.Tensor` sources, or a mixture of
files and tensors: `window_sources={"engram_l1": [rank0_tensor, rank1_tensor]}`.
Tensor data is copied as raw bytes, starting at its view's storage offset, without
dtype conversion or a staging clone. BF16 and FP8 are supported. Non-CPU,
noncontiguous, sparse, quantized, conjugate and negative views are rejected.
The source must contain at least the logical window byte count; trailing bytes are
ignored. Binding retains the tensor object, not a snapshot of its contents: data is
read at domain creation, so keep sources stable until that dispatch completes.

Codegen emits `(buffer_name, init_key, logical_nbytes)` bindings and calls the fixed
`make_window_initializer` helper with the worker's source map. The helper creates an
internal callback; Simpler invokes it after all rank mappings exist. For each binding,
it copies `window_sources[init_key][domain_rank]` into the corresponding named
buffer, using `domain.buffer_range(buffer_name)` for its byte offset. No Python
function is generated from file handles or tensor contents.

Simpler #2939 supplies the creation-time initializer. PyPTO reads each source from
file offset zero directly into the named buffer's Host mapping, in bounded chunks,
and restores the original file position. It copies exactly the logical byte count;
alignment padding is untouched and trailing file bytes are ignored. A short file
fails domain creation; all CPU memoryview exports are released so Simpler can roll
back. No complete table-sized staging allocation is made. Files must be readable,
seekable binary streams; the caller owns them and must keep them open until the
first dispatch completes. Do not mutate or concurrently access these streams while
initialization runs.

Persistent reuse does not invoke the initializer, so files can be closed after the
first successful dispatch. A newly created domain reads its files again. Without
`persistent=True`, each dispatch creates and initializes a new domain, so keep the
files open. Source bindings are snapshotted at worker creation; changing the original
mapping/list does not reload a retained table. Create a new worker to load new data.

Simpler checks the memory source and workspace engines on reuse. With
`persistent=True`, the Host table and Device scratch and signal buffers all
retain their contents. The initializer runs only on allocation. The program
manages signal reuse and data validity. Simpler owns domain release.

### CCU engine requirements

The pass propagates the CCU mode to each allgather's input, target and signal
windows. It puts independent windows that use different modes in separate domains,
including on the same workers. All requests in a domain must agree on the mode.
Binding materialization adds the `ccu` workspace and its mode to each used domain.
See [CCU lowering](44-lower_l2_tensor_collectives.md#ccu-allgather).

### Explicit CCU bindings

After domain construction, CCU uses are resolved against the existing allocation
slots. Calls on the same worker reuse a registration for the same domain, CHIP callable and native CCU module.
The pass inserts `pld.system.register_ccu(allocation, callee=..., chip_callee=...)` and
HOST dispatch references to registration handles. A fixed worker uses `ccu_bindings`.
A rank loop uses `ccu_bindings_by_worker` for a dispatch with multiple reachable workers. Each registration carries the
dispatch device and returns a local handle. All registrations precede the first
task submission; rank loops retain their bodies and select handles at dispatch.
Bindings must match the consumer device. It does not merge overlapping member sets. See [CCU lowering](44-lower_l2_tensor_collectives.md#ccu-allgather) for
provenance, caller responsibilities and runtime registration and submission.
