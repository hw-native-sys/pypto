# Torch eager kernel execution

Direct `@pl.jit` calls execute eager kernels on the current Torch NPU stream after
`pypto.torch.init()`. Explicit `op.compile()` retains program semantics. Both
paths share specialization, compilation, artifact storage and the parameter
contract described below.

## Shared signature and L2 ABI

`ParamInfo` is the immutable parameter snapshot shared by program execution,
Torch call validation, registration metadata and assembly. Shape lists become
tuples; JSON retains arrays. Shared helpers validate unique names and external
return aliases. Aliases index the complete signature (including scalar slots)
and may repeat. L2 pool capacities are checked separately at the single-chip
boundary, so distributed metadata is not restricted by those limits.

There is no separate kernel ABI descriptor or SDK field. Compilation identity
uses the existing `ArtifactKey` and `ToolchainIdentity`, including the requested
PROGRAM or KERNEL contract. Parameter dtype/layout serialization remains shared.
IR construction and passes own parameter legality; call adapters validate scalar
ranges and borrowed storage at their boundaries.

## Shared compilation product

The internal `CompiledArtifact` owns one single-chip directory, platform,
`ArtifactMetadata` and lazy callable loading. `CompiledProgram` composes it and
retains live IR, path compatibility, program return-style allocation and the
program runner. Parameter names, output allocation slots and return count are
computed from shared metadata, not stored again in the wrapper. Target accessors
use the artifact's effective platform, including explicit reload overrides.
Multi-orchestration children use the same product; the parent retains entry
selection. Distributed execution retains its existing wrapper. The shared
compiler writes each sidecar once; wrapping its result does not rewrite it.
Legacy direct construction from live IR still creates a sidecar for compatibility.

Public `ir.compile()` and internal `_compile_artifact(contract=KERNEL)` run the
same passes and codegen through `_compile_to_files()`, which returns lowered IR
and build metadata without an execution wrapper. `_compile_artifact()` accepts
one single-chip entry and always returns `CompiledArtifact`. Public `compile()`
owns single-program, multi-entry and distributed wrapping, including the legacy
fallback for programs without a canonical lowered signature.
Public `compile()` explicitly requests PROGRAM; direct JIT calls request KERNEL.
The common cache key, manifest capabilities and restore consumer carry that
contract, so neither execution path can reuse an incompatible artifact.
There is no public `compile_kernel()`.
The `contract` selects PROGRAM/KERNEL calling rules; `execution_mode` independently
selects SIM/ONBOARD for the target platform. Kernel validation requires one chip
and entry, caller-supplied Out/InOut buffers, and tensor returns
that alias external parameters. The existing C++ return-lineage analysis derives
the ordered aliases from the original IR, including duplicates. This contract
checks the external entry signature, without a separate internal write/alias scan.
Internal submits also require explicit Out buffers. Post-lowering
checks validate the external parameter ABI: count, order, names, directions,
dtype and storage. SSA version suffixes are removed from external parameter names.
HBG host tensor data reads/writes are rejected; device submit
predicates retain their existing semantics. Program compilation keeps its
allocation and host-control behavior.

Metadata distinguishes `params` (logical caller signature) from `lowered_params`
(assembly signature); both use `ParamInfo`. PROGRAM argument binding and output
allocation use the original, pre-lowering `params`, including after reloading
an artifact and when selecting a multi-orchestration child. `lowered_params`
provides the expected NZ shape for resident-tensor and packed-FP4 argument
validation: block the caller's logical shape and compare it with the compiler's
rank-five shape. Runtime NZ blocking derives C0 from the IR dtype's bit width,
including when that dtype has no mapping in the installed Torch version.
For unmapped NZ dtypes, resident carriers must match the IR storage width.
Ordinary and already-lowered compilation inputs use the same
comparison; no shape-stage flag or sidecar format change is needed. Static NZ
shapes that block identically are storage-compatible, even if their logical ranks
or leading-axis decompositions differ. Dynamic NZ still requires logical rank
three because entry code reads the batch from the first axis.
Legacy direct wrappers and schema-1/2 sidecars without a separate lowered
signature normalize non-five-dimensional NZ shapes at the metadata boundary.
Schema-3 PROGRAM-only direct-wrapper sidecars with no return-alias analysis and
identical `params`/`lowered_params` use the same normalization.
They retain the old blocked convention for five-dimensional shapes; recompile
ambiguous legacy logical rank-five artifacts. Torch interop validates logical shapes.
NZ lowering is checked against the unpadded blocked representation in element
units with unchanged dtype, preserving byte size. Dynamic NZ supports the logical
`[B, R, C]` batch dimension. A blocked shape is never treated as a Torch shape.

`compiled_meta.json` schema 3 persists both signatures, return count, aliases,
platform/backend and verified execution capabilities. Producers declare only the
requested capability, never implicit dual-mode support. Schema 1/2 program
metadata can reload as PROGRAM only; it does not establish a kernel contract.
Missing kernel fields, invalid indices or mismatched capabilities require
recompilation. `from_dir()` reads metadata without loading native code.

`ArtifactRuntime` remains the sole cache promotion/loading engine. Single-chip
cache restoration first creates a `CompiledArtifact`, then wraps it for a PROGRAM
consumer. The internal KERNEL consumer receives the artifact directly. Manifest,
build locks, prebuilt validation and stage promotion are shared. Loading is
serialized, publishes success only after assembly, and does not initialize,
register with or execute a Worker. Cache promotion preserves source-path identity;
run output remains outside the immutable cache. Handles, streams, input tensors
and per-run resources never enter the common product.

Program submission builds address-free `TaskArgs`; Simpler materializes those
into `ChipStorageTaskArgs`. The Torch adapter submits `TaskArgs`
through the public Worker interface, using source buffers and Simpler Tensor views
for borrowed device storage. Scalar values and types use the public
`TaskArgs` typed scalar interface, leaving ABI encoding to Simpler.
`ScalarArgument` retains the validated value and dtype without encoding it.
KERNEL orchestration callable signatures append SCALAR slots after tensor
directions so Simpler can validate both argument-pool counts. PROGRAM and
per-core dependency signatures retain their tensor-only convention.

Runtime capability checks run at explicit Torch kernel initialization. The lifecycle
layer supports Worker initialization, callable registration and eager submission.
Public operator registration is a separate migration step.

## Process initialization and lifecycle

The internal `runtime/kernel` package groups code by ownership:

- `session.py`: configuration, runtime capability checks and `_BorrowedWorkerSession`,
  which binds lifecycle operations on a public `simpler.Worker` to the Torch context.
- `context.py`: process state, concurrent registration reuse and pending-ticket cleanup.
- `owner.py`: the lifecycle owner thread.
- `callable.py`: shared artifact identity and context-bound registration records.
- `pending.py`: prepared native submission and per-call resource retention.
- `arguments.py`: session-owned storage registrations and per-call TaskArgs leases.

The session is a lifecycle adapter, not a separate execution engine. Simpler owns
callable registration and execution; the process manager owns admission and caches.

`pypto.torch.init()` borrows the current torch_npu device context. Onboard
`a2a3` supports `tensormap_and_ringbuffer` (default) and `host_build_graph`.
On A5 use `pypto.torch.init(platform="a5", runtime="host_build_graph")`.
The default runtime and simulator targets are rejected for A5 kernel execution.
An explicit `device` must equal the framework's current device. Initialization
never selects a device. Calling `init()` during graph capture raises
`NotImplementedError` before a process mode is claimed.
During preflight, `RuntimeEnv.validate()` checks the ring capacities fixed at
startup, and `CallConfig.validate()` checks per-submission diagnostics and Calendar
settings. Invalid configuration, missing capabilities and stale
runtime identity also fail during preflight. Internal/runtime exceptions retain
their original types.

The platform selects the AICPU thread count automatically. You can configure the
ring task window, heap, dependency pool and optional `workspace_budget_bytes`.
Scalar ring settings apply to all four scope depths. The workspace budget follows
the public Worker's minimum of 1024 bytes and excludes borrowed tensor storage.

`pypto.torch.init()` supports five diagnostic families for eager Kernel execution.
`enable_chip_swimlane` selects a timing level, `enable_dump_args` selects an argument dump mode
(0/off, 1/partial, 2/hybrid, 3/full), and `enable_pmu` selects a PMU event type
(0 disables it). `enable_dep_gen` collects task dependencies and
`enable_scope_stats` collects per-scope ring statistics. Enabling any family
requires `output_dir`. Each eager invocation with diagnostics uses a separate
`run_XXXXXX` subdirectory under `output_dir`, starting at `run_000001`.
Retained collectors write their artifacts when the Worker closes at process shutdown.

Framework graph capture requires diagnostics disabled at `pypto.torch.init()`
because Simpler's `register_model_destroy_notice` does not prepare diagnostic
resources during recording.

The `runtime/` submodule records the Simpler revision for this checkout. The `check_runtime_pin`
policy remains authoritative for the installed native binding, including its
missing-identity and explicit-skip rules. A separate availability check requires
public borrowed init, caller-stream preparation, Buffer/TaskArgs, PreparedSubmission and
`flush_diagnostics` interfaces. It never consults the obsolete kernel supported
bit or private Worker slots. Interface checks and UT do not establish device
execution correctness.

One manager owns a Worker and a nonzero context-generation token per process.
Its states are UNINITIALIZED, INITIALIZING, READY, FAILED, CLOSING and CLOSED.
Identical configuration is idempotent; conflicts and recursive initialization
fail. Concurrent initialization shares one result. Native initialization failure
retains the Worker and the process mode for cleanup. Closing is terminal: it does
not permit switching to program execution. Program mode is claimed before
runner execution (including DFX dependency-capture subprocesses), and at direct
Worker initialization, not at import, compilation or metadata loading.
One-shot distributed execution claims program mode before changing host tensor
storage to shared memory or clearing prior dispatch diagnostics. A child
forked after kernel initialization must use a fresh spawned process; an untouched
manager is replaced once in the single-threaded at-fork child callback, including
its inherited locks, before concurrent first use.
The mode gate is also reset in an at-fork child callback when the parent was
unclaimed or in PROGRAM mode. Competing PROGRAM/KERNEL claims in that child
share one lock: one mode wins and the other raises before native Worker
initialization. An inherited KERNEL claim is never reset.

The lifecycle owner thread binds the borrowed RTS context before calling
`Worker.init(runtime_env=..., borrowed_context_generation=...)` on the L2 Worker,
`Worker.register(callable)` and `Worker.close()`. Simpler owns runtime binaries,
slots and native cleanup. Registration loads `CompiledArtifact` through its
existing shared loader, requires KERNEL capability and matching platform/runtime,
and retains its opaque `CallableHandle`. The existing `ArtifactKey` keys cached registrations; private products use object
identity because their directories can be overwritten. No new digest is defined.
Concurrent preparations share success or failure. Busy
registry and capacity errors propagate without drains, waits or eviction.

Pending tickets retain registration and per-call owners before preparation and
enqueue. `Worker.prepare_submission` snapshots arguments and returns a
`PreparedSubmission`; queue execution uses its native reference. Ordinary
admission polls `done` and uses `wait(timeout=0)` for bounded retirement.
`safe_to_release` is the cleanup proof, including after errors. Unknown completion,
observation timeouts and failed source release retain owners for retry. Explicit
drain/shutdown may synchronize the retained framework stream and wait for retirement.
Safely retired failures release resources while preserving the original error.

With diagnostics disabled, A2/A3 can transfer completed eager calls to Torch
for asynchronous error observation. PyPTO claims the prepared ticket before
exporting its queue capsule. Simpler checks the caller stream for
`ACL_STOP_ON_FAILURE`. If the policy prevents transfer, the unclaimed ticket
uses the ordinary checked wait without changing the stream policy. Drain and
shutdown synchronize each original stream with transferred work, even after
the last ticket retires. Failed observations retain the stream for retry and
preserve the first error. Graph capture keeps its separate model lifetime.

The optional `_torch_npu` extension supplies lifecycle/context and NZ storage
queries, allocator protection and the Torch queue bridge. Build it with
`-DPYPTO_BUILD_TORCH_NPU=ON` using matching Torch, torch_npu and CANN
headers/libraries. The configure-time C++11 ABI check also runs when
`PYTHONOPTIMIZE` is enabled. It links no Simpler C++
implementation or separate kernel ABI. The default core build does not require
these optional dependencies. Shutdown wraps the verified framework teardown
hooks (torch_npu `2.6.0.post2`, `2.10.0.post2`, `2.10.0.post7`, and `2.10.0.post8`, allowing
build suffixes), closing PyPTO before framework teardown. Unsafe cleanup retains a native lifetime anchor
through process exit rather than running destructors after context destruction.
In a forked child, shutdown anchors the inherited state before framework teardown
without acquiring inherited locks or closing the parent's Worker.

## Direct JIT calls

```python
import pypto.torch

pypto.torch.init()  # On A5, use the HBG initialization shown above.
# x and out are real NPU tensors; every Out/InOut buffer is supplied.
result = op(x, out)
```

Initialization must succeed before argument binding or compilation. Omitting
`config` or using the default platform in `CompileOptions` selects the initialized
target. To target A5 explicitly in `CompileOptions`, pair `BackendType.Ascend950`
with `ExecutionMode.ONBOARD`. Setting only the execution mode selects the default
A2/A3 backend and conflicts with an A5 worker. A non-default different platform
is rejected, as are `RunConfig` and distributed configurations.
Without an active `PassContext`, compilation uses
the runtime bound by `init`, including HBG. An active context must select the
same runtime. The resolved platform and runtime also identify cached artifacts.
`op.compile(..., config=run_config)` and `op.warmup(...)` keep program semantics
and require no kernel initialization. Program and kernel execution remain
mutually exclusive within one process.

On A5 HBG, call `pl.system.set_outer_calendar_hash(key)` in the CHIP
orchestration. Reuse ordinary scalar inputs to select a compatible schedule
on each bind. The eager adapter passes only the Calendar training mode in
`CallConfig`. See [outer Calendar buckets](../../user/execution/01-run.md).

The first eager call specializes, validates the logical signature, runs shared
passes/codegen, loads/assembles the artifact and registers its callable. Repeated
calls reuse compatible artifacts and handles; runtime scalar changes do not
recompile. Returns are aliases of caller tensors, including repeated aliases.
No business output is allocated. Graph capture requires prior eager execution
of every specialization and completed registration; cold cache misses are refused.

Kernel calls use `runtime.kernel.arguments.BorrowedArguments` to build TaskArgs
from validated NPU call frames and own the per-call storage leases. They do not
enter the program `runtime.tensor_arg.make_tensor_arg` helper. The pending ticket
retains BorrowedArguments until retirement, then calls its `release()` method.
On A2/A3, `Worker.register_device_storage` takes the storage base, full capacity
and a native owner tied to the borrowed context generation. The Worker retains
its own storage reference. Registration errors propagate without falling back
to an address. A5 uses `Buffer.wrap` at the worker device location. Tensor views preserve byte
offsets and strides; native NZ uses validated physical blocked dimensions.
Same-storage views and overlapping pending calls share a session source. A source
keeps a native `c10::Storage` reference, not just an address. Distinct owners of
the same range cannot share a source. Before enqueue, the adapter checks the
storage identity, base, capacity and view pointer against the call frame. Callers
must not resize or rebind live arguments. The lease stays off the queue callback. Each
call holds a lease until retirement; the final lease calls `Worker.release_buffer()`
to close the source and evict its cached imports. Failed release retains the lease for retry. Tensor
arguments use INPUT/OUTPUT_EXISTING/INOUT and explicit NONE transfers. Typed
ctypes scalars use public `TaskArgs.add_scalar`; no implicit H2D occurs.

Internal Torch adapters with a fixed A5 `host_build_graph` call can opt into
`pypto.torch.launch.bind_eager(artifact, frame, config)`. The binding retains the
validated frame, input leases, typed scalars and TaskArgs. At bind time,
each generated communication scalar must point to the reserved context slot of
the SHMEM window named by the artifact's `comm_context_bindings`. Update only
tensor contents between calls. Each `submit()` checks the original device, stream,
views, exact Torch dtype (including the FP4 carrier) and SHMEM owners, obtains a
new native submission and returns the original output aliases. A second submission
is rejected while the previous ticket remains live. Capture and diagnostic runs
use the regular launch path.

Call `close()` before discarding the binding. It stops admission and drains pending
worker work if its submission is outstanding. If recording would conflict with
registration or draining, retry the bind or close after recording ends. A failed
close keeps the binding closed to new calls. Retry close before reusing storage.
After ticket retirement and successful lease release, both close and Worker
shutdown drop tensor and window references even if the adapter keeps the handle.
The adapter does not coordinate ranks. Distributed callers must agree on valid
inputs across ranks before entering a collective kernel.

A Python pending ticket owns BorrowedArguments, the Torch stream, configuration,
Worker and callable before preparation or `RunOpApiV2` enqueue. The caller obtains
the raw stream through `stream(false)` without draining the host queue, then calls
`Worker.prepare_submission(..., caller_stream=..., keepalive=...)`. Preparation
snapshots arguments/configuration and reserves owners without launching or waiting
for lane capacity.

The native adapter reads `PreparedSubmission.native_handle` with the GIL and
retains a `NativeSubmissionRef`. Queue callbacks call its C++ `submit()` directly;
submission, error recording and native reference destruction do not enter Python.
The adapter releases the caller GIL during queue admission and does not use
`g_used_aclop`. Native failures return nonzero to Torch, which discards later queued consumers and
reports failure at synchronization. Explicit drain/close cancels those discarded
submissions; the prepared ticket retains the original execution error.
Build the adapter and Simpler together: the header comes from the installed
`simpler_setup.environment.PROJECT_ROOT / "src/common/worker"`, including wheel
assets. The capsule is a same-build interface, not a separately versioned ABI.

Outer JIT return, native submission and device completion remain distinct.
Ordinary eager-ticket observation uses bounded `wait` and requires a true
`safe_to_release` before owners are released. Outside capture, admission can
synchronize prior work to reclaim a destroyed graph; the new submission still
returns without waiting for its own callback.
If enqueue raises, attempt cancellation; cancellation alone is not cleanup proof.
Already-consumed or unsafe tickets remain tracked. Explicit shutdown waits for
remaining work. With diagnostics off and only DEVICE/NONE tensors, Simpler
can poll for capacity and refuse an eager submission if it cannot enqueue
in order. The adapter reports the failure to Torch. The callback cannot retry
a consumed token. Retain owners until the ticket is safe to release.

Unit tests use real initialization state transitions, JIT passes/codegen, shared
artifact publication/restoration and binary validation, with external compiler
output and native/framework boundaries mocked. They do not validate optional
adapter compilation, real taskQueue/GIL/lock behavior, allocator safety or NPU
numerical execution. The device-gated STs below cover numerical execution and
queue-drain regressions; skipped cases do not establish device correctness.

## Native Torch graph capture

Initialize with diagnostics disabled. Call each specialization eagerly and
synchronize before capture. `compile()` and `warmup()` request the PROGRAM contract
and do not prepare a Kernel registration.
Capture uses the existing KERNEL specialization and callable; it never compiles,
loads a new binary or initializes a Worker.
If earlier eager work is still queued or running, the Worker refuses the captured
call before enqueue. End capture, synchronize the NPU, and retry recording.

If a configured `CacheConfig.extra_source_paths` entry is missing, eager warmup
can succeed with a private build whose fingerprint capture cannot look up.
Restore the missing input or call `pypto.configure_cache(pypto.CacheConfig(enabled=False))`
when using process defaults, then repeat eager warmup and synchronization.

```python
import torch
import torch_npu
import pypto.torch

pypto.torch.init()
op(x, out)  # Existing @pl.jit kernel, with caller-owned NPU input/output tensors.
torch_npu.npu.synchronize()
# Restore any InOut state changed by eager warmup before recording.
graph = torch_npu.npu.NPUGraph()
with torch_npu.npu.graph(graph):
    op(x, out)
graph.replay()
torch_npu.npu.synchronize()
graph.reset()
op(x, out)  # Automatically reclaim the destroyed graph before enqueueing this call.
torch_npu.npu.synchronize()
```

PyPTO queries the active ACL model using a non-draining stream lookup at each
call. The session groups submissions by model and uses Simpler's same-build
`_register_model_destroy_notice(anchor)` interface to share one model destroy notice.
Each invocation still owns its own preparation, argument snapshot and retained
resources. Model addresses can be reused only after the previous destroy notice.
No Python graph object is retained and no `NPUGraph` method is patched or wrapped.
Record all PyPTO nodes of a graph on one stream. An attempted PyPTO call on a
second stream joined to the same graph is refused before submission and leaves
the Worker available. The graph can subsequently replay on a different stream.
The original torch_npu graph context owns capture begin/end, replay and reset.

Capture admission enqueues the same GIL-free native submit callback as eager
execution and returns output aliases without waiting for that callback. The
original framework capture-end boundary drains the host queue before ending
RTS recording. Replay does not reenter Python JIT. Addresses, scalar values and
Host-derived structure remain fixed; ordered changes to device data at those
addresses are visible to later replay. Concurrent replay is not qualified.

Ending capture or synchronizing a replay does not end future graph uses.
Captured tickets retain tensor/storage, stream and callable owners until the
native model destroy notice and checked cleanup. Each subsequent ordinary
`op()` automatically reclaims destroyed graphs before enqueueing its own callback.
This cleanup may synchronize all device streams because replay can use a stream
different from recording. Live graphs remain retained and replayable.

Reclamation is deferred when the calling stream is recording, including when
a new model reuses a destroyed model's address. Eager admission also checks
streams retained from PyPTO recordings, so a queued stream join cannot trigger
eager cleanup. A recording on an unrelated stream with no PyPTO owner can
still coincide with device synchronization and leave the Worker failed.
Schedule ordinary calls that reclaim graphs after such recordings end.
Completed eager warmup may still be polled out of the native
execution lane during capture, while its finalization is deferred until outside
recording. Simpler's `safe_to_release` remains the final owner-release condition. Failed cleanup retains owners and refuses the new submission.
If there are no subsequent calls, shutdown attempts reclamation. There is no
public `drain()` API, no background reclaimer and no need for an extra user call.

The existing shutdown hook never resets or disables user graphs. A graph still
alive at Worker close retains its resources. Close reports an error after
processing other pending tickets, which can include waiting for eager work. Reset
or destroy graphs before process teardown. Failed destruction, partial recording,
failed synchronization and failed native release retain owners for cleanup retry.

`tests/st/runtime/kernel/test_torch_capture.py` exercises HBG on A2/A3 and A5
and TMR on A2/A3 with task queue modes 0 and 1. The cases cover cold-call
refusal, three live graphs with multiple interleaved Torch/PyPTO nodes,
changed-input replay on another stream, fixed scalar snapshots, independent model
release, survivor replay and subsequent eager reuse. Unit tests additionally
cover queued callbacks, model-address reuse, failed retention, cleanup retry and
unchanged graph methods. CPU tests do not establish hardware qualification.

## Call metadata and ownership

[`CallSignature`](../../../../python/pypto/torch/interop.py) retains the shared immutable
`ir.param_info.ParamInfo` signature. `describe_call(args)` uses
`bind_complete_args`, so every Out/InOut parameter must be supplied before any
framework-context query. Return aliases are tensor indices in the complete
parameter list; an alias cannot refer to a scalar or an absent argument.

Each call produces a new immutable `CallFrame`:

| Field | Meaning |
| ----- | ------- |
| `tensors` | Tensor arguments in signature order, with original `param_index`, direction, dtype, shape, strides, format, logical pointer and storage bounds. |
| `scalars` | Current typed primitive values in signature order, with original `param_index`; mutable ctypes inputs are copied. |
| `device_index` | The current NPU device, checked against every tensor. |
| `stream` | This call's current torch_npu stream object, retained by the frame. |
| `return_tensors` | The exact caller objects selected by validated return aliases. |

Tensor and scalar ordering does not define a native ABI layout. Native argument
encoding consumes these values together with validated artifact metadata.
Addresses, scalar values and streams are per-call state, not compilation keys or
persistent metadata.

The frame retains each tensor and its storage object. `alias_result()` returns
`None`, one existing tensor, or a tuple of existing tensors. It never allocates
business outputs. Python ownership alone does not protect asynchronous device
use after the frame is released; native queue ownership and allocator stream
recording are separate launch-layer work. Callers must not resize or invalidate
borrowed storage while a frame is in use.

## Validation

- Accept real NPU torch tensors on one device. CPU, Meta/Fake tensors and
  Worker-owned objects are rejected; the adapter never selects program mode.
- Reject BOOL tensors before compilation or source registration: the pinned runtime
  has no borrowed BOOL tensor mapping. BOOL scalar arguments remain supported.
- Check dtype and rank against `ParamInfo`. Static carrier dimensions must
  match; `-1` dimensions use the current extent. Packed FP4 uses the carrier
  shape already provided by `ParamInfo`, without expanding it again.
- Require a contiguous strided view in base NCHW (0), ND (2), or NCDHW (30) format. Preserve
  nonzero storage offsets and logical data pointers. Other formats, transposed
  views, unresolved conjugate/negative views and invalid storage bounds fail
  explicitly, without copying or format conversion.
- For `layout="NZ"`, the adapter borrows native format 29 for read-only inputs.
  A2/A3 accepts FP16, BF16 and INT8. A5 accepts BF16 only.
  Physical dimensions must match the complete,
  unpadded NZ matrix, with zero storage offset. A declared NZ parameter rejects
  base-format storage; the adapter never converts its layout. The physical descriptor query is
  lazy and requires the optional native adapter; tests replace only that query.
  Signature validation compares the logical Torch shape directly with logical
  `ParamInfo`; the physical query separately checks blocking and byte capacity.
- `CallSignature` accepts empty views: they access no elements, so their
  nonnegative storage offsets may exceed storage capacity. The accessed-range
  upper bound applies only to nonempty views. Eager launch has a narrower
  runtime descriptor contract: rank 1..5 and positive u32 extents/strides.
  It rejects zero-sized tensors before compilation or registration, even when
  frame validation succeeds; empty-view interop tests cover frame validation only.
- Accept exact byte-span aliases, including different dtype/shape views, and
  disjoint views of shared storage.
  Overlapping read-only views are allowed. Partially overlapping views involving
  Out/InOut require a richer alias contract and are rejected.
- Copy Python or correctly typed ctypes scalars using the program scalar type
  map. Integer values must fit their declared type; floats are not silently
  truncated into integers; finite floating-point overflow is rejected. This does not change JIT runtime-scalar or constant
  classification.
- Reject gradient-bearing tensors when autograd is enabled. `torch.no_grad()`
  inference may borrow model parameters; no backward implementation is supplied.

After argument validation, the adapter obtains the current device and stream on
**every call**. It requires the current device to match the tensor device and
checks the stream device. It does not switch devices, cache the first stream,
read `npu_stream`, synchronize, or enqueue commands. These context queries can
initialize torch_npu's own framework context; they do not create or initialize a
Simpler/PyPTO Worker.

## Internal schema and Fake/Meta helpers

`pypto.torch.registration.RegistrationSignature` retains the same immutable `ParamInfo` carrier
shapes and return-slot indices. Its `schema(name)` method marks Out/InOut tensor
arguments writable and connects each tensor return to the corresponding input
alias set. All arguments remain required; no output allocation is inferred.
Scalar inputs map to dispatcher `SymInt`, `float` or `bool`. `SymInt` accepts
ordinary integers and preserves symbolic integers through dispatch, including
symbols without concrete hints. Scalar validation retains dtype range checks
without converting symbols to Python integers. Read-only input
identity returns, scalar outputs, scalar-only operators, invalid names and
aliases, and UINT64 scalars are rejected:
the dispatcher's signed integer type cannot represent the full UINT64 range.
Return aliases must name Out/InOut tensors: the dispatcher schema checker
rejects returning a read-only input object directly.

`fake(*args)` accepts FakeTensor or Meta tensors, validates dtype, rank, static
shape, contiguity, device consistency and inference-only use, then returns the
exact declared input objects. Dynamic dimensions and symbolic integer scalars
remain symbolic. Returning an input preserves its strides, storage offset and
alias identity, including empty slices. This helper never reads storage or data
pointers, queries NPU formats/device/stream, allocates business outputs or invokes
a Worker. Physical NPU format and overlapping-storage checks stay in the real
call adapter because abstract tensors do not establish those facts.

`define(library, name)` installs only the schema and fake kernel into a
caller-owned `torch.library.Library`. The caller must keep that library alive
and owns its registration lifetime. Repeated definitions, including a different
signature with the same name, raise PyTorch's duplicate-definition error;
existing definitions are not replaced. Importing or reloading this module does
not register an operator. `pypto.torch` exports no new public registration API,
and PyPTO installs no real device kernel in this foundation. If the installed
PyTorch lacks `torch.library.register_fake`, the helper falls back to
`torch.library.impl_abstract` (available in PyTorch 2.2–2.3), preserving the
caller-owned library lifetime. If neither API is available, definition fails
before installing a schema. This optional helper requires one of these APIs;
the fallback does not add support for PyTorch 2.0–2.1 or change the package-wide
minimum dependency version.

The tests use temporary namespaces and CPU fixture implementations. On PyTorch
2.6, mutation-only schemas with no dispatcher return pass all
[`torch.library.opcheck`](https://docs.pytorch.org/docs/2.6/library.html#torch.library.opcheck)
checks and `torch.compile(backend="aot_eager", fullgraph=True, dynamic=True)`;
the test wrapper returns the caller's output tensor after the operator call.
Registered `torch.ops` tests verify that backed and unbacked integer symbols
reach the fake kernel unchanged without equality guards. A shape-derived scalar
test also verifies that different input sizes reuse one compiled graph.
API-selection tests emulate the older registration entry point on PyTorch 2.6
and verify Fake/Meta dispatch, duplicate rejection and library cleanup; they
do not establish end-to-end compiler compatibility on older PyTorch releases.
Schemas with aliased returns are checked for schema correctness and Fake/Meta
behavior separately. These checks do not establish functionalization or compiled
execution of aliased-return operators. Actual kernel registration, device
execution, autograd and the final compiler integration remain later work.

## Optional dependencies and scope

`import pypto.torch` exports `init`; initialized direct JIT calls submit eager kernels. Importing it or its `interop`
or `registration` module does not request torch_npu, Simpler or a native launch
extension.
`torch` remains a normal PyPTO dependency. A real call description loads
`torch_npu` on demand and reports a targeted error if it is unavailable.

Shared compilation, metadata/cache loading, call-frame ownership, process
initialization and eager submission are implemented. Direct JIT calls use the
Torch queue bridge; explicit `compile()` retains program execution. Unit tests
cover queue ordering and resource lifetime with mocked execution boundaries.
Native adapter builds, real-device numerical correctness and allocator safety
require device validation, including capture/replay on the target framework version.

## Verification

The shared `run_without_optional_runtime` unit-test fixture runs a fresh Python
process with `torch_npu`, `simpler`, `simpler_setup`, `_task_interface` and
`pypto._torch_npu` blocked by an import finder. It detects both import statements and dynamic
`importlib.import_module()` calls, including attempts whose `ImportError` is
caught by the caller. Explicit enforcement checks remain active under
`PYTHONOPTIMIZE=1` and `2`; negative controls cover both settings and normal
execution. PyTorch backend autoload is disabled in that subprocess
to isolate PyPTO's behavior from installed framework plugins. The guard's own
negative tests ensure an attempted import cannot silently pass on a CPU runner
where the dependency is already absent.

These checks cover package import/reload, program configuration and registered
Fake/Meta dispatch. They run in the existing full unit-test CI job without
optional runtime dependencies or a new device job. They do not validate native
adapter builds or device execution; those require the integration branch.

`tests/ut/torch/test_interop.py` uses real CPU storage with an emulated NPU device
label and stubs only framework format/context queries. It tests view offsets,
aliases, independent scalar/stream snapshots, ownership, invalid inputs and
imports with optional runtime dependencies forbidden.

`tests/st/runtime/kernel/test_torch_interop.py` checks actual NPU tensors,
non-default streams, offset views and noncontiguous-input rejection. It skips
when a real NPU is unavailable or the selected platform is a simulator. It also
checks GIL-held queue drains (`stream.query()` and `empty_cache()`) in fresh
subprocesses with the native adapter. A test-only native capsule gates the callback until a native thread releases it;
a separate bounded wait holds the GIL throughout. These isolate queue/GIL behavior
without launching a PyPTO device kernel.

`tests/ut/torch/test_registration.py` covers schema mutation/alias contracts,
Fake/Meta and symbolic inputs, isolated imports, duplicate definitions, and
test-only dispatcher/compiler integration without a real kernel executor.

`tests/st/runtime/kernel/test_torch_eager.py` adds numerical eager execution STs
for a single call, eight dependent calls, and alternating Torch NPU/PyPTO calls.
Each scenario runs on default and non-default streams with HBG on A2/A3 and
A5 and with TMR on A2/A3. Task queue modes 0 and 1 run in fresh interpreters
to isolate process execution modes. CI uses a
separate pytest invocation so the parent has not initialized the device. Outputs are
checked against CPU references after one final stream synchronization; no
synchronization separates the dependent or interleaved calls. NaN-initialized
output buffers and changing runtime scalars detect missing or stale writes.

```bash
python -m pytest tests/st/runtime/kernel/test_torch_eager.py --platform=a2a3 --device=0 -v
python -m pytest tests/st/runtime/kernel/test_torch_eager.py --platform=a5 --device=0 -v
```

The 24 A2/A3 or 12 A5 execution cases require a real NPU, `torch_npu`, and the optional
`pypto._torch_npu` adapter. They skip when these prerequisites are absent or
`--codegen-only` is selected. Two separate codegen smoke cases compile the test
kernel for both runtimes without claiming to validate device execution. A green
job with skipped execution cases is not evidence of numerical eager correctness.

## SHMEM graphs and the Qwen3 TP workload

In-process SHMEM kernels use the ordinary `@pl.jit` call interface after
`pypto.torch.init()`. Pass a contiguous view returned by
`ShmemWindow.as_torch_tensor()` for each `pld.DistributedTensor` parameter. For
example, `tput_chip(x, src, dst)` passes only the declared arguments. The
compiler records which tensor supplies each generated `CommContext`; the
runtime checks the backing window, fills the context slots and retains its
owner until asynchronous work or graph replay retires. Use Gloo WORLD directly
when available. For a vLLM Ascend worker with HCCL WORLD, supply its TP CPU
group as `gloo_group=get_tp_group().cpu_group` to `acquire_gloo_shmem_window`.
It must use Gloo and match WORLD membership and rank order. This gives
NPUSHMEM the Gloo Store for its process-wide heap and preserves vLLM's HCCL
WORLD. All members must create windows in the same order. The worker owns
the window and launches PyPTO kernels against its views in the same process.

Use `examples/distributed/gloo_shmem_collectives.py --prepare-only` to warm
the JIT artifact cache on the CPU. Use the same PTOAS, CANN and SHMEM
environment and artifact directory for the two-rank device run. The graph and model benchmarks also support prebuilt
artifact bundles with the same tensor arguments. Regenerate bundles that
predate communication-context binding metadata.

Synchronization and retirement govern ownership. Synchronize device work, reset
the graphs that refer to the window, and drain their tickets before dropping
the window and its views. Torch symmetric memory manages the backing allocation.

`tests/st/runtime/kernel/test_gloo_shmem_capture.py` records real Torch graphs
containing local kernels and SHMEM communication. It covers TSTORE, TPUT,
allreduce, changing replay inputs, device barriers, and graph resource retirement
on 2/4/8 ranks. Prepare with
`tests/st/runtime/kernel/capture_kernels.py --artifacts <directory>` outside the
allocation; select `--runtime host_build_graph` for HBG and use a separate directory.
Run under allocated torchrun with `PYPTO_SHMEM_EAGER_ARTIFACTS=<directory>`,
separately for `TASK_QUEUE_ENABLE=0` and `1`.

`examples/models/qwen3_tp` implements fixed-shape Qwen3-14B prefill and decode
using the existing KERNEL worker. It has no PROGRAM worker or borrowed PROGRAM
context. Gloo bootstraps the SHMEM window; each reduction publishes data, executes
a reusable device barrier, sums peer data, and executes a second barrier before
reuse. Both eager and capture use this same sequence. Weights use BF16 storage,
with FP32 intermediate arithmetic and explicit rounding boundaries; this is not
bitwise equivalence to Hugging Face eager BF16.

Prepare artifacts and rank-local weights before requesting devices:

```bash
WORLD_SIZE=2 TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m examples.models.qwen3_tp.prepare   --artifacts build/qwen-kernel/artifacts --weights build/qwen-kernel/weights   --model /path/to/Qwen3-14B
```

On allocated devices, launch the benchmark as a module from the repository root:

```bash
torchrun --standalone --nproc-per-node=2 --module tests.benchmarks.qwen3_kernel \
  --mode eager --artifacts build/qwen-kernel/artifacts --weights build/qwen-kernel/weights \
  --prompt-ids prompt.json --output result.json
```

Use `--mode capture` to measure graph replay. The default workload has
five measured requests after one warm-up, each producing eight greedy tokens.
The prompt file is a nonempty JSON array of token IDs, at most 32 tokens;
batch size is one and total cached length is at most 128.

The runner groups attention preparation, scores, softmax, context and cast into
one submission per layer, preserving the five device tasks and their external
intermediate buffers. This reduces per-rank calls per forward from 763 to 603.
Use `--unfused-attention` for the separate-call control, or `--paired-attention`
with eager mode to alternate both configurations in one process. Paired runs
warm each configuration and check all logits for bitwise equality outside the
timer.

TP2 HBG eager also groups attention with its reduction and FFN with its
reduction. Decode submits the KV write separately before attention reads a
read-only cache slice. Use `--paired-layer-grouping --warmups 3` to compare
this path with the attention-only grouping in one process. `--profile-host`
records one measured request per configuration with cProfile. Its timings
include profiler overhead.

Capture caches one graph per `(position, token_count)`, keeping tensor addresses
and scalar bindings fixed; subsequent requests update input contents and replay
those graphs. This bounded demonstration is not a general dynamic-position
serving implementation. All graphs are reset before closing the worker.

The runner sets `ring_task_window=16`, `ring_heap=1048576` bytes and
`ring_dep_pool=64` for both modes. Entries submitted during capture use at
most five tasks. The model uses caller-owned tensors for intermediates.
Preparation defaults to HBG, which shares heap scratch between ordered
invocations. TMR can be selected with `--runtime tensormap_and_ringbuffer` for
eager execution, but its retained per-invocation runtime pools can exhaust device
memory when caching all model graphs, even after reducing ring sizes.
After recording a new graph, ranks rendezvous through Gloo before its first
replay; otherwise an early rank could time out in a device barrier while its
peer is still recording. Cached replays have no such Host rendezvous. They synchronize device completion
without draining live graph tickets; those tickets are reclaimed after graph
reset during final cleanup.

Compare with `tests/benchmarks/qwen3_native_vllm.py` using the same model, TP size,
prompt and output length. It uses the installed vLLM default graph configuration;
`--enforce-eager` selects its eager baseline. The output also records
`VLLM_BATCH_INVARIANT` when that native setting is used. Record the selected configuration
and dependency versions with the results. Compare warm request wall time
including generation and sampling; phase timings have different engine boundaries
and must be labelled separately. Initialization and graph recording are excluded
from warm measurements. Any vLLM internal compilation during initialization still
runs inside its allocated device job; PyPTO artifacts are prepared beforehand.
The standalone runner copies logits to CPU before greedy sampling; vLLM has its
own scheduling, sampling and KV-cache implementation. Save raw samples and tokens,
and validate saved logits with `tests/st/distributed/test_qwen3_tp_reference.py`
on CPU before treating a timing as a successful model result.

### Generate with vLLM Ascend

The Qwen3 example provides `examples.models.qwen3_tp.vllm_ascend_worker.Qwen3PyPTOAscendWorker`
for vLLM Ascend V1. vLLM schedules and returns requests through `LLM.generate()`.
Each worker loads its BF16 shard, owns a PyPTO KV cache, and invokes PyPTO for the
model forward and TP collectives. The worker retires device work before releasing
its SHMEM mapping. This example supports greedy text generation with one active
sequence, prompts of at most 32 tokens, and a 128-token context.

Use vLLM 0.20.2 and vLLM Ascend 0.20.2rc1 with two Ascend devices. Prepare the
Qwen3 HBG artifacts and TP2 weight shards on the CPU as described above. Give the
two prepared directories to the worker under `additional_config["pypto_qwen3_tp"]`.

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model=checkpoint_dir,
    worker_cls="examples.models.qwen3_tp.vllm_ascend_worker.Qwen3PyPTOAscendWorker",
    additional_config={"pypto_qwen3_tp": {"artifacts": artifacts_dir, "weights": weights_dir}},
    distributed_executor_backend="mp",
    dtype="bfloat16",
    tensor_parallel_size=2,
    max_model_len=128,
    max_num_seqs=1,
    enforce_eager=False,
    compilation_config={"mode": 0, "cudagraph_mode": "FULL"},
    enable_prefix_caching=False,
    enable_chunked_prefill=False,
    async_scheduling=False,
    block_size=128,
)
output = llm.generate(prompt, SamplingParams(temperature=0, max_tokens=8))
```

With `--reference`, `tests/st/runtime/kernel/vllm_ascend_shmem_probe.py` checks
two requests scheduled on the same worker pair, comparing every prefill and
decode result against a saved standalone PyPTO reference on both ranks.

Set `enforce_eager=True` for eager execution. With the configuration above,
vLLM Ascend's `ACLGraphWrapper` captures the PyPTO device forward, including
TP communication. Input updates and CPU sampling remain outside the graph.
Weights, KV, inputs and SHMEM windows retain their addresses across requests.
The worker caches a graph per `(position, token_count)` because these kernel
scalars are fixed during capture; it reuses graphs for different input contents
at the same position and length. Graphs and retained runtime submissions are
released on worker shutdown. Only compilation mode `NONE` (0) with graph mode
`FULL` is supported for capture; PyPTO artifacts are already compiled.

For an end-to-end comparison, prepare a JSON list of prompt token-ID lists on
CPU and run `vllm_ascend_shmem_probe.py` twice with the same model, artifacts,
weights and `--prompts` file: once with `--mode eager --output eager.json`, then
with `--mode capture --output capture.json`. Keep `--max-tokens` identical and
compare the complete `requests` token-ID lists in the two JSON files. Include
different prompts of the same length and repeated requests to exercise graph
reuse. The probe checks each rank's graph count and replay count; `--reference`
remains available for optional per-step logits diagnostics.

Process exit must also allow framework finalization after the worker's model
cleanup returns. Stock vLLM 0.20.2 waits only 5 seconds for EngineCore while its
executor allows 4+4 seconds for workers; this can interrupt cleanup and leave
Host RPC shared memory for Python's resource tracker. The local vLLM
process-management fix (not included in stock 0.20.2) uses a 30-second worker
grace period, a 5-second SIGTERM grace period, and a
60-second default outer timeout. These are bounded deadlines, not mandatory
delays: already-exited workers return immediately. Explicit outer timeouts retain
their existing semantics and must cover the intended teardown budget. This fix
belongs in vLLM; the PyPTO worker does not patch global process management.

Fatal-error cleanup also needs explicit IPC ownership and signal handling. The
creator unlinks its host RPC shared-memory name when its queue shuts down;
existing reader mappings remain valid while they unwind. Worker cleanup always
destroys distributed groups even if model teardown reports a retired submission
error. EngineCore ignores repeated SIGTERM/SIGINT during its final cleanup so a
client reacting to `ENGINE_CORE_DEAD` cannot interrupt worker joins. The parent
retains its timeout and SIGKILL escalation. These changes are local vLLM fixes,
not part of upstream vLLM 0.20.2.

### DeepSeek full-network validation

`examples/models/deepseek_v4_flash/vllm_ascend_worker.py` provides an experimental
eight-rank worker for the 43-layer DeepSeek-V4-Flash W8A8 model. It owns compressed
KV buffers and accepts one greedy sequence with exactly 128 prompt tokens and
one token per decode step. Prepare weights, inputs, and prefill-with-LM-head and
decode artifacts on CPU before running `tests/st/runtime/kernel/vllm_native_deepseek_probe.py`
with `--backend pypto`. The worker uses the standard vLLM Ascend 0.20.2rc1 group
coordinator to initialize WORLD and model-parallel groups with Gloo. It uses Gloo
WORLD directly to bootstrap SHMEM, synchronize workers and
broadcast the sampled token. Device kernels move model tensors through SHMEM.
The validation worker rejects HCCL process group creation and device-time compilation.
Both artifact metadata records must match the requested runtime before device setup in
the runner. On shutdown, the worker fences the NPU before resetting graphs and closing
the runtime. If the fence reports an error, it retries once and reports the error
after successful cleanup. If the retry or graph reset fails, admission stops and the
worker retains the graph and buffer owners until process exit. The probe's
`--inject-shutdown-sync-error` flag exercises recovery on each rank after generation.

The launcher disables `VLLM_ASCEND_APPLY_DSV4_PATCH` before importing vLLM for
this backend: Ascend's native DeepSeek hybrid cache coordinator requires multiple
vLLM cache groups, whereas this worker owns its cache and advertises no groups.
It also disables native FlashComm1, whose sequence-parallel graph-size constraints
do not describe the PyPTO model's parallel layout. Native baseline runs retain
their native configuration. The experimental HBG prefill path uses explicit
request geometry and device-side predicates for expert counts, avoiding Host
reads of device-generated control data. Its CPU preparation specializes CP
storage to the fixed 128-token request and bounds compact expert storage by the
request's total routes. HBG retains the whole forward's intermediates, so its
heap budget must not be inferred from TMR's live-buffer peak. CPU compilation
and ABI checks alone do not establish HBG full-network correctness. The fixed
128-input/16-output workload has passed eight-rank device validation for PROGRAM,
KERNEL eager, and KERNEL ACL Graph with both HBG and TMR. Complete greedy token
sequences match the native vLLM Ascend baseline. Eager and Capture also match on
different-input and repeated-input requests; Capture reuses two graphs per rank
(prefill and decode). These results cover the fixed single-sequence workload,
not arbitrary prompt lengths or concurrent requests.

For A/B/A request reuse, first run the native probe with `--backend native
--reuse-prompts --output native.json`. Run the PyPTO probe with the same prompt
and step count and add `--reuse-prompts --reference native.json`. All three
requests must match their native token sequences. Use `--inject-peer-errors`
in a separate PyPTO graph run to check that nonfinite logits on rank zero and
a first-capture error on rank one reach every worker before replay. The HBG
`--expect-prepare-failure` check requires a worker's native heap-capacity
diagnostic as well as engine termination.

The prefill compilation uses `deepseek_fullnet_compile_probe.py --phase prefill
--execution kernel --fuse-head` and produces `kernel-<runtime>-prefill-head`.
Combining the two stages in one entry avoids retaining a separate full-size
runtime arena for LM head during ACL graph capture.

The PROGRAM entries take the serving caller's tensor arguments. Keep request
counts and positions in CPU tensors so the HOST orchestrator can read them
before dispatch. Compile each runtime in its own preparation process under its
pass context. KERNEL prefill takes the same fixed request geometry on every
rank. KERNEL decode takes the live token count as a scalar.

For standalone persistent PROGRAM validation, `deepseek_fullnet_probe.py run`
uses an 8-GiB HBG heap or TMR per-depth heaps of 2/2/4/2 GiB for this fixed
workload. Override them with `--ring-heap-gib`; the result records the budget.
These are workload-specific validation settings, not general runtime defaults.

#### CPU preparation prerequisites and commands

Use the PyPTO/PyPTO-Lib integration revisions together. The preparation helper
also requires [pypto-serving](https://github.com/hw-native-sys/pypto-serving) at
`9e16e45098cc324e9aa48f904906ca5fcc58b810`, which supplies the weight loader,
W8A8 converter and `pypto-deepseek-v4-stacked-v3-nz` sidecar writer. This is an
optional preparation dependency, not a PyPTO runtime dependency. The following
uses its source checkout through `PYTHONPATH`; alternatively install that
checkout with `python -m pip install -e ../pypto-serving --no-deps`. Use the same
Python environment as PyPTO, with CPU-capable Torch and `safetensors` installed.

Set the checkpoint paths and model source below to your local inputs. `PROMPT`
is a JSON array of exactly 128 token IDs from the checkpoint's tokenizer.
Conversion and packing run on CPU and require space for both the converted
checkpoint and the stacked sidecar. Prepack refuses to overwrite an existing
sidecar without `--force`. Rebuild it when the checkpoint or packing version
changes; `prepare` checks both its format and source fingerprint.

```bash
# Run from the PyPTO checkout in its configured Python/compiler environment.
git clone https://github.com/hw-native-sys/pypto-serving.git ../pypto-serving
git -C ../pypto-serving checkout 9e16e45098cc324e9aa48f904906ca5fcc58b810
export SERVING_SOURCE="$(realpath ../pypto-serving)"
export PYTHONPATH="$SERVING_SOURCE:$PWD:$PWD/python:$PWD/runtime/python:$PWD/runtime:${PYTHONPATH:-}"
python -c 'from pypto_serving.model.deepseek.weight_loader import DeepSeekV4WeightStore'

export MODEL_SOURCE="$(realpath ../pypto-lib/models/deepseek_v4_flash_mtp)"
export ORIGINAL_MODEL=/path/to/DeepSeek-V4-Flash
export W8A8_MODEL=/path/to/DeepSeek-V4-Flash-W8A8
export PROMPT=/path/to/prompt-128.json
export PREPARED="$PWD/build/deepseek-prepared"
export ARTIFACTS="$PWD/build/deepseek-artifacts"
export SIDECAR="$PREPARED/stacked-v3-nz.safetensors"

# Skip conversion only if W8A8_MODEL is already converted by this tool.
python "$SERVING_SOURCE/scripts/convert_deepseek_v4_to_w8a8.py" \
  --input-dir "$ORIGINAL_MODEL" --output-dir "$W8A8_MODEL"
python -m pypto_serving.tools.prepack_deepseek_v4 "$W8A8_MODEL" \
  --ranks 8 --output "$SIDECAR"
for phase in prefill decode; do
  python tests/st/runtime/kernel/deepseek_fullnet_probe.py prepare \
    --phase "$phase" --model-source "$MODEL_SOURCE" --model "$W8A8_MODEL" \
    --sidecar "$SIDECAR" --prompt "$PROMPT" --output "$PREPARED" || break
done
```

Run prefill preparation successfully before decode: it writes `global.pt`,
`global-metadata.json`, `prefill.pt`, `cache-zero.pt` and the deterministic
`nz-upload-check.pt` fixture for the optional `check-nz-upload` device probe. Decode reuses the prepared inputs and
writes `decode.pt` into the same directory. Do not proceed after a failed step.
Compile the KERNEL pair and check its ABI entirely on CPU before allocating
any devices:

```bash
source .claude/skills/testing/load-env.sh
export DEEPSEEK_RUNTIME=hbg  # Or tmr; prepare a separate artifact pair for each.
python tests/st/runtime/kernel/deepseek_fullnet_compile_probe.py \
  --model-source "$MODEL_SOURCE" --output "$ARTIFACTS/kernel-$DEEPSEEK_RUNTIME-prefill-head" \
  --phase prefill --runtime "$DEEPSEEK_RUNTIME" --execution kernel --fuse-head --jobs "$PYPTO_BUILD_JOBS"
python tests/st/runtime/kernel/deepseek_fullnet_compile_probe.py \
  --model-source "$MODEL_SOURCE" --output "$ARTIFACTS/kernel-$DEEPSEEK_RUNTIME-decode" \
  --phase decode --runtime "$DEEPSEEK_RUNTIME" --execution kernel --jobs "$PYPTO_BUILD_JOBS"
python tests/st/runtime/kernel/deepseek_fullnet_probe.py check-abi \
  --sidecar "$SIDECAR" --output "$PREPARED" --artifacts "$ARTIFACTS" \
  --runtime "$DEEPSEEK_RUNTIME" --abi-execution kernel
```

The ABI check establishes shape/binding compatibility only. Device numerical
validation still uses the prepared inputs, matching artifact pair and native
baseline described above.
