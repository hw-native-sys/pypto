# External Kernel Contract (Internal v1)

This internal contract implements the provider and runtime boundaries described
in [RFC #3293](https://github.com/hw-native-sys/pypto/issues/3293). Applications
call supported DSL kernels by name. Provider registration is internal.

## Support Matrix

TMR means `tensormap_and_ringbuffer`. HBG means `host_build_graph`. Only HBG
records `@pl.jit.graph` calls. [TMR inlines Graph bodies](../passes/01-lower_graph_for_runtime.md)
and submits the individual tasks.

| Integration | Platform and runtime | Cores | Recorded Graph | Dynamic shapes and views | Cache reuse |
| ----------- | -------------------- | ----- | -------------- | ------------------------ | ----------- |
| [Hand-written C++](04-external-kernels.md) via `external_source` or `@pl.jit.extern` | A2/A3 or A5 with a compatible kernel and runtime | AIC, AIV, MIX | Ordinary HBG rules | Kernel must handle declared shapes and view descriptors | JIT keys include source and headers. Persistent reuse requires packageable dependencies |
| PyPTO Pro automatic `@pl.jit` discovery | A5/CCEC, HBG or TMR | AIC, AIV, MIX | Ordinary HBG external-call restrictions, inlined on TMR | Static packed ND, 64-byte alignment and whole lines | Content-identified JIT, GENERATED and BINARY_READY per runtime |
| CANNBotDSL automatic `@pl.jit` discovery | A5/CCEC, TMR | AIC, AIV, MIX | Inlined | Packed static ND or dynamic extents and outer strides with unit inner stride. Whole 64-byte lines checked per submit | In-process export, JIT object, persistent GENERATED and BINARY_READY |
| CANNBotDSL automatic `@pl.jit` discovery | A5/CCEC, HBG | AIC, AIV, MIX | Unconditional, single block, operands available at the legalized boundary | Same static and dynamic views as TMR. Checks run on every replay | Same artifact stages, separate runtime key |
| Direct CANNBotDSL bridge | A5/CCEC, TMR batch submission | AIC, AIV, MIX | No | Dynamic extents and positive strides with unit inner stride, checked offsets and conflicts | Exporter may reuse work. `compile_task` compiles each time |
| `ProviderRegistry` + `TMRBridge` (`c_pointer` v1) | A5/CCEC, TMR | AIC, AIV, MIX | No | ND rank 1–5, dynamic extents, positive strides and offsets with ABI metadata | PREPARED for complete captures. JIT reuse requires a separate content binding |

CANNBotDSL launches one block without synchronized start. MIX pairs one AIC
with both AIV lanes. The direct lowering API also accepts an HBG target, while
`build_submitter` implements the TMR batch protocol.

## Responsibilities

| Component | Owns | Must not own |
| --------- | ---- | ------------ |
| Provider | DSL recognition, compilation, metadata conversion | JIT AST state or runtime wrapper generation |
| Contract | Logical signature, effects, public returns, storage relationships | Live tensor addresses or mutable request state |
| JIT | Binding, specialization and effect/result normalization | Provider-specific branches in generic semantics |
| Runtime bridge | Native ABI conversion, target checks, task completion | Reinterpreting public returns as all written arguments |

See `python/pypto/jit/external/` and `python/pypto/backend/external_bridge.py`.
Importing these modules leaves optional DSLs unloaded.

## Migration & Extending with a New DSL Provider

Keep `external_source` and `@pl.jit.extern` for hand-written C++. Both remain
supported alongside discovered kernels in one orchestration. To migrate a DSL
wrapper, drop its signature stub and any use of the retired `binding=` API. Bind
the unconfigured native kernel to a name, pass the writable buffers explicitly
and call it as a statement. Return the updated buffers from the orchestration.

1. Implement `JITProvider.discover` in an internal adapter and include it in
   `discovery._providers`. Recognize already-loaded objects without tracing.
   Return `None` or a `JITDeclaration` with a signature, binding and constexpr
   names. For immutable input capture, implement `CapturingKernelProvider` and
   register it with a scoped `ProviderRegistry`. These entry points are independent.
2. Normalize call-site metadata with `request_from_context`. Produce a
   `PreparedKernel` for that exact `KernelRequest` and run `validate_prepared`.
   Include effects, public returns, hidden writebacks, owned files, ABI,
   execution requirements and a truthful dependency identity.
3. Implement `ContentIdentifiedJITBinding`. Lower each variant in `prepare_task`,
   key `task_identity` on `prepared_digest`, bridge version, runtime and binary
   policy, and publish the same task in `attach_task`. Keep `prepare` for
   uncached builds. Never retain live addresses in cached data.
4. Validate the target, ABI and capabilities with `validate_target`. Lower to
   an `ExternalTask` with a device entry and a host checker. Attach the checker
   to orchestration and validate actual bindings before every submission,
   including replay. Enforce resource, binary and completion requirements.
5. Add a fixture case for the new provider to `discovered_kernel` in
   `test_provider_jit_binding.py` and run the shared tests for writeback,
   specialization, C++ coexistence and invalidation. Add bridge and device
   tests for new guarantees. Keep core JIT semantics independent of provider names.

## Provider discovery and capture

`ProviderRegistry` is explicitly scoped. Registration separates a cheap
`matches(object) -> bool` predicate from a `load() -> CapturingKernelProvider`
factory. Neither registration nor discovery loads a compiler, captures inputs,
or compiles kernels. Matchers must only recognize objects without importing an
optional DSL. No implicit plugin scanning or global kernel cache is installed.

```python
from pypto.jit.external.registry import ProviderRegistry

# ExampleKernel and ExampleProvider are supplied by the integration.
registry = ProviderRegistry()
registry.register("example", matches=lambda obj: isinstance(obj, ExampleKernel),
                  load=ExampleProvider)
ref = registry.discover(kernel)  # None when no provider recognizes the object.
# Explicit selection is available when multiple providers recognize an object.
ref = registry.bind(kernel, provider="example")
captured = ref.capture(request)  # Validated signature and target are now known.
prepared = captured.prepare()
```

Multiple matches are errors; registration order never chooses a winner. Duplicate
names and non-boolean matcher results also fail. Explicit binding selects a named
provider without running matchers. A `KernelRef` strongly owns its kernel and
registration; the registry retains neither discovered kernels nor captures.
Removing a registration affects future discovery, while existing refs remain usable.
Provider factories load once per registration, including concurrent captures.
Providers must support independent concurrent requests or serialize their own compiler.

A capturing provider implements `capture(kernel, request) -> CapturedInputs` and
`prepare(captured, request) -> PreparedKernel`. `CapturedInputs` owns immutable
provider-encoded bytes and a `PreparationIdentity`. Its digest must match those
bytes. Providers encode all relevant source, referenced constants and dependencies
into the snapshot, and decode that snapshot during preparation. The `complete`
flag is still a provider promise of completeness; digest verification cannot prove
that an undeclared dependency was included. `False` yields no reusable preparation
key. `CapturedKernel.prepare()` delegates to `prepare_cached` under the effective
`CacheConfig`. Supply a usable toolchain or both `platform` and `runtime_name`.
The `ArtifactState.PREPARED` key covers the normalized request, complete provider
identity, extra sources and fingerprint, bridge identity, toolchain and semantic
environment. A hit validates the schema-1 data in `prepared_kernel.json` against
the captured request and identity, then returns the contract, ABI, execution
requirements and owned source bytes. Payloads in `files/` must be regular files
with matching SHA-256 digests. The bundle survives removal of the cache or
private build directory.

Concurrent writers share a build and recheck under the per-key lock. Read-only
misses and corrupt entries build privately. The store ignores interrupted staging
directories. Provider failures and cancellation propagate. Incomplete identity,
unavailable fingerprints and forced rebuilds bypass publication, as do extra
sources that change during preparation. Disabled caching performs no storage lookup.
`CacheStats.preparation_requests` counts calls, `preparation_hits` counts reuse,
and `preparation_builds` counts provider invocations. Enabled-cache bypasses
increment `preparation_bypasses`. Disabled calls count a request and build.
Waiters that share a private result add requests, with a single provider build
across the group.

The earlier prepare-only `ExternalKernelProvider` protocol remains available for
direct callers; registration uses the capture-aware protocol.

`make_request` copies parameter/constant/option containers and validates their
immutable contents. `request_from_context` is the compatibility boundary: it copies
only signature metadata and literal constants from `SpecializeContext`, canonicalizes
shared dynamic dimension names, and keeps inexact extents dynamic. Declared dimensions
share by their DSL symbol literal, even through different Python aliases;
synthesized dimensions share only when they are the same instance,
so reusing a local name does not impose equality on independent extents. A slice whose
length is unproven receives an independent symbol even if metadata retains its parent's
dynamic dimension as a fallback; full slices preserve proven equality. Repeated aliases
of the same inexact tensor metadata share their axis symbols; independent views do not.
Shortened views retain separate runtime extent identities alongside their fallback
bounds. Whole-shape reads and descriptor-based reshapes keep those axes dynamic,
including across ordinary JIT dependencies. A descriptor read of a local view may
receive an independent symbol: the parser cannot always prove it equal to the
scalar that originally sized the view. Full subscript slices preserve proven equality.
Omitted layouts normalize to ND, while unsupported constants fail explicitly.
Strides remain unconstrained and offsets
runtime-bound because the legacy context cannot prove those values.

The `__pypto_jit__()` hook can return a stable `JITFunction` for ordinary
compilation. `legacy_builder(ref, target, lower)` adapts a context callback to
capture and preparation, then calls the supplied `lower(PreparedKernel)`.
The provider receives no live context, AST, globals or tensor addresses.
Registry membership alone does not enable JIT discovery.

## PyPTO Pro preparation and bridge

[Call a Pro kernel](04-external-kernels.md#calling-pypto-pro-from-pypto) by name
after importing `pypto_pro`. Discovery leaves an unloaded package alone.
`PyPTOProProvider` uses `pypto_pro.interop.inspect_kernel` for the positional
signature. A Pro object from an older package requires an upgrade. Errors from
missing dependencies inside the compiler propagate to the caller.

For A5/CCEC, `prepare` calls `export_device(kernel, shapes=shapes, arch="3510")`
with tensor shapes only. Version 1 accepts no constexpr arguments or compiler
options. Parameter names, order, C++ dtype spellings and exact tensor shapes
must agree. Each `write` or `read_write` creates a hidden writeback with
`Coverage.UNKNOWN`. Access alone cannot prove full coverage, so the JIT keeps
the incoming dependency and preserves untouched bytes. There are no public results.

The `pypto_pro.device_callable` v1 ABI passes an 8-byte `VIEW_POINTER` per tensor
and a naturally aligned value per scalar in logical order. The bridge supports
up to 32 packed ND tensors of rank 1–5 and 16 scalars. Shapes must be static and
positive. The first element must be aligned to 64 bytes and each view must span
whole cache lines. The runtime checks actual strides, offsets, bounds, alignment
and write overlap before each submission. `INDEX` retains its logical identity
and uses `int64_t` storage. Boolean values use the low byte normalized to true or
false. Numeric scalar bits are preserved. FP16 and BF16 scalars are unsupported.

`pypto_pro_runtime.lower` generates `pro_call.hpp` for HBG or TMR v1. It checks
the function signature at compile time and calls the exported symbol in
`pro.hpp` from a digest-scoped adapter. The shared A5 callback drains pipelines,
flushes writes and restores state before completion. One block runs on one AIC,
one AIV or a paired AIC and two AIV lanes. Synchronized start, full residency and
logical launch context are unsupported. Device images must pass `a5-text-only`
admission. Publication revalidates the task with the selected bridge.

`PyPTOProBinding` snapshots the source and all exported headers on each
preparation. The output digest cannot prove complete input capture, so
`complete=False` disables PREPARED reuse. The content binding keys downstream
reuse on the validated prepared digest, bridge version, runtime name and
version, and binary policy. Generation publishes the exact bytes used for lookup.

## CANNBotDSL preparation

`pypto.jit.external.providers.cannbotdsl.CANNBotDSLProvider` implements direct
`prepare(kernel, request)` using the optional package's public `inspect_kernel`,
`export_device` and `get_include` APIs. Importing the adapter does not import the
compiler. The adapter supports A5/CCEC, explicit positional parameters, tensor and
runtime scalar descriptors, and named constexpr values. Tensor requests must use
ND layout with explicit positive strides and innermost stride 1; unconstrained
strides are rejected rather than assumed contiguous. Shared dimension symbols
remain shared. Extent-only symbols admit zero; symbols used in any stride have
minimum 1, including when also used as an extent. Compiler options are unsupported.

For example, a `(rows, 32)` tensor whose row stride is dynamic is described as
`TensorSpec(("rows", 32), DataType.FP32, strides=("pitch", 1))`. A runtime-bound
view offset remains in the request; the call adapter below applies it exactly
once when constructing the provider's first-valid-element pointer. Runtime
binding validation must prove that the resulting address is in bounds.

The result is a `PreparedKernel` with the named `cannbotdsl.device_callable` v1
descriptor ABI, preserving the export's physical argument order. Public returns
are empty. Every tensor write creates an internal writeback with unknown coverage,
so an access mask cannot discard dependencies on untouched data. AIC/AIV/MIX
participants come from the export, including two AIV lanes for MIX.
Scalar element tags in the logical runtime contract must match the request;
equal byte widths alone are insufficient. Malformed exports, including missing
`manifest` or `source` attributes, raise `ContractError` before handoff.

Preparation also validates the v1 descriptor layout: an 8-byte pointer at byte
offset 0, followed by packed int64 dynamic shape fields and then dynamic stride
fields, with 8-byte alignment. Static dimensions occupy no descriptor slots.
Field offsets, per-array slots, axes, total size and scalar kind/bit width must
agree with the request. Numeric metadata is type-sensitive; boolean and floating
point substitutes for integer offsets or sizes are rejected.

Logical contract schema 6 is checked separately because physical `-1` markers
cannot express dimension equality. Tensor element types, GM address space,
shape/stride expressions and dimension bounds must match the request exactly;
extra or stronger constraints are rejected. The supported view convention is
first-valid-element pointers with consumer-applied offsets and non-overlapping
positive strides. Cross-parameter write overlap is not supported. These checks
validate declarations; the binding checker below validates actual addresses,
bounds and overlaps. A runtime bridge must invoke it before every submission.

The owned artifact contains `device_callable.hpp`, the complete
`device_manifest.json`, and digest-checked copies of DSL extension headers. The
manifest retains descriptor layout, view constraints, state clobbers, exclusive
resources, cache-line write isolation, completion and binary-loading requirements.
CANN SDK headers remain a consumer toolchain dependency. Each request calls the
exporter with the live Python kernel. The exporter can reuse verified compiler
input in process. The capture-aware registry requires a separate immutable input snapshot.

### Ordinary JIT discovery

Call an unconfigured `@cb.kernel` directly inside ordinary `@pl.jit` as in the
[external DSL example](04-external-kernels.md#external-dsl-kernels-automatic-pljit-discovery).

No registration or `pl.jit.extern` declaration is required for AIC, AIV, or MIX.
Discovery resolves bare names from globals and closures, including imported aliases.
For a module attribute or bound method, bind it to a name before defining the JIT
function (`native_kernel = module.kernel` or `native_kernel = instance.kernel`).
The public `inspect_kernel()` API supplies parameter names; call-site metadata
supplies tensor/scalar types. A native parameter annotated with `cb.Constexpr[int]`
receives the Python constant from the call site, including when the annotation is postponed.
Use the `Constexpr` name for postponed annotations because the public inspection API
does not expose the namespace for resolving string aliases. Parameters must be explicit and positional, without
defaults; configured host launch objects are rejected. The native body is never
traversed by the PyPTO specializer. Importing PyPTO does not import CANNBotDSL.

Adapters are deduplicated by object identity within each compilation request,
including unhashable objects, and hold the kernel and internal signature declaration
until preparation finishes. Rebinding a kernel between requests is rediscovered.
With `cannbot-dsl>=0.8.5`, `export_device()` caches verified post-trace MLIR
bytecode in process. PyPTO reports export hits, misses and bypasses through the
preparation counters. Older APIs without export statistics count a bypass and build.
The direct provider retains `complete=False` because closures are live at trace time.

Read/write directions and hidden SSA writebacks
come from the validated native export. AIC/AIV/MIX topology is also inferred
from that export; MIX produces one Group containing an AIC and a dual-lane AIV
member. Ordinary PyPTO producers and consumers can surround the call.

Use `compile(..., config=RunConfig(backend_type=BackendType.Ascend950, execution_mode=ExecutionMode.ONBOARD))` or ordinary JIT execution
with that configuration and either TMR or A5 default HBG (`host_build_graph`). `specialize()` and `lower()`
are unsupported for these bindings. Inspect the program from a fresh compile.
Launch one block without synchronized start.

Static ND views retain positive extents, packed strides and a size divisible by
64 bytes. With any dynamic extent, including a slice such as `output[0:valid, :]`,
the descriptor binds each outer stride independently at runtime. The innermost
stride stays 1. PyPTO Pro continues to require static packed ND views.

Before every submission, including loaded-program reuse and HBG Graph replay,
the JIT checks shapes, positive strides, bounds and 64-byte alignment of the
first-element pointer. Empty views are allowed. For nonempty views, the checker
visits axes in increasing stride order, ignoring singleton axes. It combines
adjacent elements into the largest contiguous inner block. The block size and
every remaining stride must be multiples of 64 bytes. A packed FP32 `(4, 4)`
view occupies one line. With strides `(8, 1)`, its rows would share lines
with the gaps, so the check fails.

For HBG, compile inside `with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):`.
An unconditional native call inside a recorded Graph must take its tensor operands from the
legalized Graph boundary and launch a single static block. Scalars must be Graph arguments
or literals. Pass the final view as a Graph argument if its descriptor
would otherwise exist only in the recorder. PyPTO projects the
device argument order onto the boundary and checks the actual views before every Graph
submission, including cache hits. For conditional or repeated native calls, put the condition
or loop around the Graph invocation. The ordered direct batch submitter uses TMR.

Before either JIT cache lookup, `prepare_task` exports and lowers each call-site
variant. The prepared content digest, bridge version, runtime name/version and
binary policy identify the compiled object and persistent artifact. A changed
export from a closure, helper or constexpr selects a new specialization.
On generation, `attach_task` publishes those same bytes. Diagnostic builds
and one-phase adapters use their ordinary preparation entry point.

The generated artifact packages local headers. The identified SDK and runtime
supply their declared system headers. Promotion records `a5-text-only` after
zero-stack and text-only ELF admission. The READY reader checks that policy
against the packaged kernel configuration. The legacy raw binary cache is bypassed.
Generated orchestration checks live bindings on every submission after reuse.

All tasks in such an orchestration disable early dispatch, including ordinary
PyPTO consumers, so dependencies wait for producer completion and all MIX FINs.
Explicit `allow_early_resolve=True` hints cannot override this requirement.
Whole-cache-line native views ensure logical non-overlap also excludes cache-line
false sharing. Per-core serialization and the bridge's entry/exit drain and
state restoration retain callback-local resource exclusivity.

### A5 AIC/AIV/MIX runtime path

`pypto.backend.cannbotdsl_runtime.lower(prepared, target)` accepts
`cannbotdsl.device_callable` v1 for TMR or `host_build_graph` v1 on `a5/ccec`
(`TMRBridge.lower` delegates the TMR target and rejects `host_build_graph`). It
supports one AIC, one AIV, or one hardware-paired
AIC + two AIV group (MIX). It requires no implicit workspace and the exporter's exact resource, state,
loading and completion declarations. Static, disjoint allocations in AIV UB and
AIC L1/L0A/L0B/L0C are supported. The bridge validates integer sizes and offsets,
space/core ownership, alignment (32 bytes for UB, 512 for Cube spaces), capacity,
and exact per-space high-water marks. Limits are 248 KiB UB, 512 KiB L1,
64 KiB each L0A/L0B, and 256 KiB L0C. Dynamic allocations, overlapping allocation
records, shared SSBUF and other memory spaces remain unsupported. Unknown or stronger
requirements fail before compilation. Each submission must contain exactly one
logical block without synchronized start.

TMR's persistent executor calls kernels synchronously and serially on each
physical core, including queued tasks. During the callback it does not use the
kernel's local memory or synchronization events. That execution interval gives
the kernel exclusive ownership; no global lock serializes independent cores.
The wrapper drains inherited pipelines and scalar GM writes before entry and
forces atomic-none. After the exported call it drains again, flushes scalar GM,
executes a DDR barrier, restores ASC/DMA/padding/quantization/mask defaults and
the saved CTRL, and returns with atomic-none. Only then may the executor publish
a participant FIN or execute the next callback. AIC entry also clears inherited
HF32 mode; both compiled variants restore the saved CTRL. TMR places a MIX task
on one physical cluster and completes the task only after all three participant
FINs. Its existing completion counter supplies the group join; a local pipe
barrier is not treated as a cross-core barrier. The kernel author must still
ensure intra-group synchronization and disjoint cache-line ownership for writes.

Use `pypto.backend.cannbotdsl_runtime.compile_task(task, compiler,
pto_isa_root=...)` to produce a tuple of text images in `task.prepared.execution.cores`
order: one image for AIC/AIV, or `(aic_image, aiv_image)` for MIX. Each image is
registered as a `CoreCallable`; both AIV lanes reuse the MIX AIV image. Every image
must pass admission before the tuple is returned. It takes C API
headers from the compiler's selected CANN SDK, retains owned source through
compilation, and requires text-only ELF admission and static zero-stack reports.
Text-only compilation omits optional frame-pointer bookkeeping so spill-free
SIMD VF calls can satisfy the same zero-stack check; actual stack use remains rejected.
The `configure_context` helper rejects this binary policy. Use the
JIT integration above to carry admission requirements through ordinary compilation.

The direct compute tests use FP16 Cube matmul with FP32 accumulation and SIMD
FP32 `(x + y) * x`. A MIX task runs both pipelines. Each AIV lane writes a
128-element tile using two 64-element register operations. The dependent AIV
consumes both MIX outputs after whole-group completion.

`build_submitter(tasks, function_ids)` returns an owned orchestration header.
Pass one function-ID tuple per task, in the same order as its compiled images;
for example `((10,), (20, 21), (30,))` registers an AIC → MIX → AIV batch.
IDs must be nonnegative and unique across distinct task/core images. Repeated
occurrences of an equal `ExternalTask` may reuse the same ID for the same core;
one ID mapped to different tasks or cores is rejected within the batch. Register
each compiled kernel at its corresponding ID. The generated function takes `std::array<CoreTaskArgs*, N>` and returns the
submitted task IDs. Before any submission it checks all launches and bindings;
it then uses the ordered batch helper to disable early dispatch and add
completion-based `DEP_WAIT` edges for every conflicting 64-byte cache line.
Actual submission uses `rt_submit_task(MixedKernels, args)`. Unused slots are -1;
MIX fills AIC with the first ID and both AIV slots with the second ID, yielding
one task ID whose completion covers the whole group.
Materialize all header files for the orchestration build and retain callables,
argument descriptors and tensor storage until execution completes. Calls outside
this batch need their own dependencies or GM isolation, including PyPTO producers
and consumers.
Include the returned `SourceArtifact.entry` rather than a fixed filename. Runtime
entry filenames include a digest of the batch and registration IDs, so multiple
submitters can share one materialization directory and translation unit.

### Text-only binary admission

`KernelCompiler.compile_incore(..., text_only=True)` provides an opt-in A5
compilation path for device-callable sources with a `kernel_entry` wrapper.
It emits separate function/data sections and a compiler stack-usage report,
then links with entry ordering and garbage collection. This removes unreferenced
SDK data such as `g_tilingKey`.

Before returning the linked ELF, the compiler requires one nonempty executable
`.text` section, a global `kernel_entry` at its first byte, no remaining
relocations or unresolved symbols, and valid
section and symbol tables, including a null section at index 0. All section names
must be ASCII so the loader cannot select different bytes by discarding invalid
characters during name decoding. Text extraction keeps only `.text`. Standalone text-only
callees reject all other nonempty allocated sections. When linking generated VPTO
helpers, the loader permits the Bisheng `__CCE_VF_STACK_SIZE` metadata section
with 32-bit stack usage records. Nonempty
`.ascend.meta*` sections are rejected because kernel launch metadata can require
additional SU/SIMT stack or UB provisioning.
Every retained function must have a compiler report
showing **static zero-stack usage**. Function aliases with identical nonempty code
ranges share a frame and need at least one report; every available alias report
must show static zero-stack usage. Zero-sized symbols are checked independently.
Missing reports, dynamic frames and positive
stack sizes fail: the persistent runtime currently exposes no per-task compiler
stack reservation contract. Reports for functions discarded by the linker do
not consume a budget. Compilation, report generation and checking happen in the
same private build directory, which is removed on success or failure.

This opt-in policy applies to A5 AIC/AIV. Simulation and separately compiled
VPTO helpers lack the required stack evidence. Structural checks cannot prove
position independence, resource ownership, scheduling or visibility. The JIT
artifact key includes the policy and READY retains admission evidence. Direct
compilation checks every build. `test_kernel_compiler.py` covers invalid images,
stack reports, cleanup and optional CCEC builds.

### CANNBotDSL call adapter (compile-only)

`pypto.backend.cannbotdsl_abi.build_call_adapter(prepared)` produces an owned
`SourceArtifact` containing `call_adapter.hpp` and the native source, manifest
and headers. It reads no provider directory and imports no optional compiler.
The adapter revalidates the manifest against the prepared contract, native ABI,
execution metadata and source/header digests before generating code.

The generated device function consumes TMR argument storage (tensors first,
then scalar bit slots), preserves the export's physical argument order, applies
element offsets once, and populates dynamic shape/stride arrays. C++ assertions
check the actual function signature, POD layout, pointer and array types,
offsets, sizes and alignment against the manifest. Integer carriers preserve
bits even when their native signedness differs from the logical type. Tensor
element types must match the request; equal byte widths are insufficient. Floating
scalars preserve signed zero and NaN payloads. Bool slots normalize the low byte
to a valid C++ bool. TMR limits are 32 tensors, 16 scalars and tensor rank 1..5;
FP16/BF16 scalar slots are not supported.

The header defines no `kernel_entry`. The runtime bridge supplies the entry,
enforces the execution policy and runs the host checker for every invocation.
Host C++ tests exercise packing and offsets. Optional CCEC tests compile real exports.

### CANNBotDSL per-invocation binding checker

`pypto.backend.cannbotdsl_abi.build_binding_checker(prepared)` produces an owned
`SourceArtifact` containing `binding_check.hpp`. After revalidating the prepared
manifest and source/header digests, it generates a checker for actual TMR
`CoreTaskArgs`. Include it with the A5 TMR orchestration headers and invoke its
exported symbol before packing or submitting those same bindings. Generation
does not import the optional compiler or capture any live tensor addresses.
The checker must run again on every call, including artifact cache hits.

It reuses the TMR binding checks for argument counts, existing output storage,
rank/dtype, static and shared dimensions, positive strides, offset constraints,
storage bounds and arithmetic overflow. CANNBotDSL alignment applies to the
first-element address (`buffer.addr + start_offset * element_bytes`), with at
least natural element alignment. The `c_pointer` bridge retains its separate
allocation-base alignment rule.

Within each nonempty tensor, the checker sorts axes by stride, ignores singleton
axes, and requires each step to clear the span of previously visited axes. This
proves non-overlap for padded and permuted layouts; interleaved layouts that
cannot be proved by this conservative check are rejected. Across parameters,
bounding byte intervals may overlap only when neither parameter writes. Empty
views touch no bytes but still require valid strides, offsets and representable,
aligned pointers. These checks remain active in release builds.

TMR metadata limits are enforced before generating the checker. `INDEX` uses
the runtime `INT64` tensor tag; E4M3FN and E8M0 use their distinct FP8 tags.
E5M2 is rejected because TMR has no corresponding tag. FP8 runtime scalars and
FP16/BF16 runtime scalars are unsupported.

Passing this checker **does not authorize device execution**: byte-level
non-overlap does not establish 64-byte cache-line isolation between tasks.
Resource ownership, stack/loading validation and task completion require the
shared runtime bridge above. The JIT integration enforces the same checks.

### CANNBotDSL cross-invocation cache-line conflicts

`pypto.backend.cannbotdsl_abi.build_conflict_checker(first, second)` produces an
owned `conflict_check.hpp` with both binding checkers. The two `PreparedKernel`
records may have different signatures, dtypes and access effects. Their manifests
must declare 64-byte `serialize_conflicting_cache_lines` GM isolation; missing or
unknown policies are rejected. The optional `within_group` field must equal
`kernel_author_must_ensure`: synchronization within a cooperative kernel group
remains the kernel author's obligation. The generated symbol accepts two `CoreTaskArgs`
objects and returns whether this pair requires serialization.

Both invocations are fully validated before the predicate returns, even when a
conflict is already apparent. It computes each accessed tensor's conservative
byte envelope from its actual allocation address, element offset, dimensions,
strides and element width, then compares inclusive cache-line indices. Using
inclusive indices avoids an overflowing round-up at the top of the address
space. Empty tensors and `Access.NONE` contribute no accesses. Read/read sharing
is allowed; a shared line with at least one write returns `true`. Holes in strided
views are included conservatively.

For example, two one-element FP32 output views at `0x2000` and `0x2004` do not
share bytes, but the predicate returns `true` because both touch line `0x2000`.
Moving the second view to `0x2040` returns `false` when their other accesses are
independent. A write sharing a line with the other invocation's input also
requires serialization. Pointer offsets are applied before computing lines.

Compare every potentially concurrent pair and order conflicts by completion.
Bindings and storage must stay valid until execution completes. A negative
result proves only GM non-conflict for that pair. The batch helper converts
conflicts to TMR dependencies. Ordinary JIT uses whole-line views and
completion-based data dependencies.

### CANNBotDSL ordered batch submission

`pypto.backend.cannbotdsl_submit.build_ordered_submitter(prepared)` accepts a
nonempty tuple of prepared kernels and produces an owned header at
`SourceArtifact.entry`. Its filename includes the batch identity so different
batches do not overwrite one another; identical support headers can be shared.
Its generated function takes `std::array<CoreTaskArgs*, N>` and a synchronous
callback `(size_t index, CoreTaskArgs& args) -> TaskId`, returning the submitted
IDs in batch order. The callback must submit exactly the indexed prepared
kernel, synchronously consume the provided arguments and dependencies, and
return its fresh task ID. This helper does not load kernels or authorize their
execution; the callback's runtime integration must establish those guarantees.

Before the first callback, the helper validates every argument and existing
dependency, checks every pair, and allocates dependency storage. Every
conflicting earlier call contributes `DEP_WAIT`, including nonadjacent calls.
Disjoint and read/read pairs add no edge. Existing dependencies keep their
flags, including `DEP_RETAIN`; a matching edge gains `DEP_WAIT` without losing
retention. A batch with outputs on lines A, B, A therefore adds first-to-third
ordering while allowing the middle task to remain independent.

The helper temporarily binds its dependency arrays to each `CoreTaskArgs` and
disables early dispatch. Original dependency pointers, flags and the early
setting are restored after each callback, including during exception unwinding.
The callback must not retain these temporary pointers or mutate batch bindings.
A failed/invalid or reused task ID stops subsequent submission. Already submitted
tasks cannot be rolled back; a callback failure is not an atomic batch failure.

Keep producers referenceable in the same active TMR scope until submission
of their consumers. Keep bindings and storage alive until completion. Recompute
conflicts for every batch and order or isolate other concurrent calls separately.
The direct runtime combines this helper with checked lowering and compilation.

## Requests and prepared kernels

`KernelRequest` carries ordered `ParameterSpec` records, compile-time constants,
a `CompileTarget` and effective options. `TensorSpec` records dtype, shape,
layout, strides, offset and alignment. Dimensions may be nonnegative integers
or request-local symbol names. Strides and offsets are in elements; an empty
stride tuple is unconstrained, not contiguous. `offset=None` means runtime-bound.
A scalar has an explicit `DataType`. Task IDs are not device scalar arguments.

Records are frozen dataclasses containing immutable tuples/frozensets. The
validators reject mutable nested inputs, duplicate names and non-finite constants.
Tuple-declared fields require actual tuples, including ABI parameters, tensor
dimensions, result bindings and include paths. An immutable set cannot substitute
for an ordered tuple. Constant/option entries also require `(name, value)` tuples;
capability sets remain unordered frozensets.
Container members and scalar metadata must match their declared types too.
Bytes are accepted only in `SourceFile.content`; malformed metadata fails with
`ContractError` before semantic validation or digest serialization.
Do not pass `SpecializeContext`, AST nodes, Python source expressions or actual
data pointers to a provider as normalized signature data.

`ExternalKernelProvider.prepare(kernel, request)` accepts an opaque provider-owned
reference and returns `PreparedKernel`:

| Field | Contract |
| ----- | -------- |
| `request` | Exact normalized input, including target/toolchain/options |
| `contract` | Logical parameters, effects, public returns, writebacks, alias permissions |
| `artifact` | Owned source/header bytes, bundle-relative paths and SHA-256 digests, entry, symbol, ordered include paths |
| `native_abi` | Independently versioned physical argument representation |
| `execution` | Core members, lanes, launch requirements and completion guarantee |
| `identity` | Provider/adapter versions, source/dependency digest and completeness promise |

Each `SourceFile.content` owns immutable `bytes`, retained for the lifetime of the
bundle. Providers snapshot every source/header before returning, so
`RuntimeBridge.lower()` can consume a `PreparedKernel` after provider temporary
directories or cache leases are released. `ExternalTask.source` uses the same
self-contained representation for bridge-generated output.

`validate_prepared` checks each payload against its SHA-256 digest. The top-level
`artifact_manifest.json` name is reserved for the existing artifact store and
cannot be a payload or directory. Bridges materialize validated bytes into private
directories and enforce path/symlink containment on disk. Persistent publication,
restore and leases still use `ArtifactStore`; the bundle is not another cache.
File paths cannot be ancestors of other files: a bundle containing both `include`
and `include/header.h` is rejected regardless of enumeration order.
An include directory and all its ancestors must also be distinct from bundled
files; include directories may contain ordinary bundled headers.

## Public results and writebacks

Every tensor parameter has exactly one `TensorEffect`. Every written parameter
has exactly one `WritebackBinding`, regardless of whether the Python callable
returns it. `ReturnBinding` describes each public tensor return independently;
the standalone provider schema permits repeated and readonly aliases. JIT extern
declarations require the canonical writable tensor results. v1 returns alias the complete
argument view, not necessarily its complete backing allocation. Fresh allocations,
scalar device returns and arbitrary result-view expressions are not v1 results.

```python
from pypto.jit.external.contracts import (
    Access, Coverage, KernelContract, ParameterSpec, ReturnBinding,
    TensorEffect, TensorSpec, WritebackBinding,
)
from pypto.jit.external.normalization import plan_call
from pypto.pypto_core import DataType

parameters = tuple(
    ParameterSpec(name, TensorSpec((32,), DataType.FP32))
    for name in ("x", "state", "out")
)
contract = KernelContract(
    parameters,
    (
        TensorEffect(0, Access.READ),
        TensorEffect(1, Access.READ_WRITE, Coverage.PARTIAL),
        TensorEffect(2, Access.WRITE, Coverage.FULL),
    ),
    public_returns=(ReturnBinding(1), ReturnBinding(2)),
    writebacks=(WritebackBinding(1), WritebackBinding(2)),
)
plan = plan_call(contract)
assert plan.result_parameters == (1, 2)
assert plan.public_slots == (0, 1)
assert plan.writeback_slots == ((1, 0), (2, 1))
```

For `state, result = stage(x, state, out)`, the internal call returns updated
`state` and `out`. The caller can consume either result. The JIT emits
those projections and writeback assignments before parsing and SSA conversion.
Existing inline and storage analysis propagate writes through aliases while keeping
helper-local name rebindings local. Void public calls still capture hidden updates.
Result projections become IR before passes run: slot numbers are not stable across
`NormalizeReturnOrder`.

The internal `SpecializeContext.external_contract` hand-off accepts a prepared
contract for an already bound extern declaration. Its public return mapping must
match the declaration: caller metadata is inferred before this hand-off, so a
different mapping is rejected rather than reusing stale result metadata.
Non-void JIT extern declarations expose every writable parameter, with InOut tensors
first and Out tensors second. Each writeback retains its argument's descriptor,
including dynamic dimensions read through local aliases. Void stubs can keep their
writebacks internal.

Calls must be standalone statements or the complete value of an assignment or
return. Nested external calls and calls inside conditions, loop iterators, or
context-manager headers fail with a diagnostic; bind their results explicitly.
View arguments are evaluated once. Calls in loop/branch bodies stay in those bodies,
so zero-trip loops and untaken branches do not issue a kernel.

## Call-site signature variants

Graphs containing extern kernels specialize each dependency, including ordinary
helpers, by constexpr values and tensor shape/dtype/layout plus scalar dtype.
Equivalent signatures reuse a generated function; incompatible signatures receive
separate names. Dynamic symbols are canonicalized by equality relationships rather
than spelling or sampled bounds. Independent shortened views stay independent.
Omitted layout stays distinct from explicit `ND`: omission can inherit a downstream
declaration, while explicit layout takes precedence. Local allocations retain their
known layout, including explicit or default `ND`.
Bare `pl.Scalar` helper/extern parameters inherit the call-site scalar type; explicit
scalar annotations keep their declared types.
Literal, explicitly typed `pl.const`, arithmetic, cast, dimension-read and local scalar arguments use the
parser's scalar promotion rules. Branches retain a scalar type only when both
paths agree.
Sample-argument binding carries those declared dtypes too; scalar values do not
split the cache. Missing or unsupported external parameter annotations name the
function and parameter in the diagnostic.

Function/call indices are request-local. One metadata walk per caller variant supplies
its call sites, including composed slice/reshape arguments, instead of replaying the
caller prefix at each call. The existing metadata walker handles branch joins.
Returned aliases of direct view arguments retain metadata for subsequent JIT calls.
An inline helper that directly returns an extern call preserves the same result
metadata as one that binds the result to a local before returning it.
Slices that read the same unchanged runtime count share an extent symbol; scalar
rebindings and uncertain control-flow joins invalidate that equality.

IR declarations derive returned aliases from the writable tensor parameters.
Non-void declarations return every InOut tensor followed by every Out tensor,
with matching dtype and shape at each position.
See [existing extern return declarations](04-external-kernels.md).

## Partial writes, views and aliases

| Case | v1 rule |
| ---- | ------- |
| Read or no access | Conservatively `In`; no dependency elimination for unused parameters |
| Write-only, full argument coverage | `Out`; ordinary call-direction derivation still applies |
| Read/write, partial or unknown coverage | `InOut`, preserving incoming dependencies |
| Partial/unknown write without untouched-byte preservation | Reject |
| Full write to a view | Does not imply full write to the root allocation |
| Distinct arguments overlap and either is written | Require explicit `AliasPermission` and bridge support |
| Unproven overlap without a permission | Prove/check disjointness before invocation, otherwise reject |

Missing/unknown access is rejected; unknown *coverage* of a known write may be
conservative. Alias permissions guarantee kernel-internal safety, not merely
scheduling order. Known straight-line aliases and views passed to provider contracts
without the required permission fail during normalization unless constant one-dimensional
sibling slices prove disjoint intervals in the same parent coordinates. Unknown
coordinates, clamped slices, different parents, and reshaped coordinate systems remain conservative.
Name rebindings change
that provenance, including tuple/list unpacking, constant-index projections from
immutable tuple bindings, and keyword-based views. Uncertain
control-flow joins discard the proof. This static check
does not prove distinct input buffers or aliases across helper boundaries disjoint.
The runtime bridge must check those cases, including on cache hits. Legacy externs
retain their existing alias policy.

Do not reinterpret `ReturnedParamIndices == None` as proof of fresh storage.
Full-parameter return lineage deliberately stops at a changed view; storage-region
analysis has a different purpose. Preserve view shape, strides and offset. Zero-trip
loops and untaken branches retain the incoming storage and dependencies.

## Native ABI and execution

`NativeABI` names a layout and version understood by a bridge. Its parameter tuple
is in **physical order**. Each `ABIParameter` names a logical parameter, value kind,
byte size, byte alignment, optional tensor axis, and element/byte unit. Scalar bits
are copied without numeric conversion. Descriptor internals belong to the named
ABI/version; validating a name is not proof that a bridge supports that layout.
`ABIValue.DATA_POINTER` names the allocation base. An accessed tensor with a
runtime-bound or symbolic offset needs an explicit `OFFSET` field.
`ABIValue.VIEW_POINTER` names the first element of the view. The bridge has
already applied the offset, so a separate `OFFSET` is always invalid.
For either pointer kind, accessed tensors need `DIMENSION` fields for symbolic
extents and `STRIDE` fields for unconstrained or symbolic strides on each axis.
Fixed integer constraints are available during provider compilation.
A supported descriptor ABI carries these values in its descriptor; unused
(`Access.NONE`) pointers do not require view metadata slots.

`ExecutionRequirements` declares AIC/AIV membership and AIV lane count. Standalone
AIV uses one lane; mixed tasks may use one or two. Full residency requires a
synchronized start; full-resident mixed tasks require both AIV lanes. Logical
launch context is explicit so wrappers do not substitute physical core numbers.

The only v1 completion guarantee is `ENTRY_RETURN`: all work has finished and
writes are visible at entry return. A bridge must supply the required waits/cache
operations before runtime task completion. Unsupported asynchronous completion
must fail, never silently degrade to a plain call.

`validate_target` checks the exact compile target, supported ABI name/version and
semantic/execution capabilities. Requirements derived from actual effects and
launch fields cannot be hidden by omitting a capability label. It does not prove
per-invocation aliasing, dimensions, alignment or occupancy; the bridge must do so.
Runtime-target fields follow the same exact schema checks as provider records.
Supported ABI entries must be `(str, int)` tuples in a frozenset, with nonempty
names and positive integer versions; booleans and floats cannot authorize an ABI
through Python's numeric equality. Runtime name and version must be nonempty.

## TMR c_pointer bridge

`pypto.backend.tmr_bridge.TMRBridge` lowers `c_pointer` ABI version 1 for
`RuntimeTarget(runtime="tmr", version="1", ...)`, targeting A5/CCEC. This is an
internal runtime-interface version, not the runtime package's release number.
The provider supplies an includable device function returning `void`; a host
launch stub is not callable by this bridge. No optional DSL is imported.

The physical signature may reorder logical parameters. Tensor slots precede scalar
slots in TMR, independently of native argument order. Scalars preserve bits and
must have the declared native C++ type. Metadata uses unsigned 1/2/4/8-byte integers;
its declared units determine element-to-byte conversion. Data pointers name allocation
bases: the native function applies the separately passed or compile-time offset once.
Tensor alignment constrains that allocation-base pointer, independently of the offset;
it does not require the resulting view address to have the same alignment.
Compilation verifies native argument count, types, sizes and alignments.

`lower()` returns owned source bytes plus a self-contained host checker.
`with materialize(task) as native:` gives a private source lease;
`native.configure_context(context)` checks the prepared request and attaches sources,
includes, contract and checker to an existing extern specialization. Keep that lease
alive until the existing runtime has compiled/published its sources. AIC/AIV members,
mixed Groups and vector lane count come from the execution contract.
CANNBotDSL supports direct runtime execution and automatic JIT discovery.

Orchestration invokes the checker after building actual task arguments and before
submission, including direct calls, explicit submits and reordered SPMD/Group wrappers.
It checks rank/dtype, fixed and shared extents, positive strides, offsets, alignment,
storage/address bounds and native metadata widths on each invocation. Unpermitted
write overlaps are rejected using conservative byte intervals; disjoint sibling views
and explicit alias permissions are supported. Checks remain in generated orchestration
on artifact hits. Before the native call, the wrapper disables atomics before saving
CTRL, so restoring control state cannot re-enable an inherited atomic mode. It clears
inherited HF32 mode on AIC cores; AIV preserves that control bit. It drains pipelines,
writes back caches and applies the DDR barrier before returning, then restores control
state with atomics disabled.

The `c_pointer` path rejects `VIEW_POINTER` and descriptor ABIs. PyPTO Pro and
CANNBotDSL each use a dedicated bridge.
The `c_pointer` bridge also rejects non-ND layouts, ranks outside
1–5, FP16/BF16 scalars, other architectures/runtimes, logical launch context,
synchronized/full-resident launches, runtime-allocated output slots and recorded
Graph replay. Allocate output storage before submitting. CPU tests compile and execute
argument conversion and checks against pinned TMR headers. Mocked completion
intrinsics verify sequencing. Visibility requires device execution.

## Raw device-image entry

On A2/A3 and A5, AIC and AIV execute the `.text` bytes of the linked ELF.
`kernel_entry` must be at offset zero of a nonempty executable `.text` section.
PyPTO compiles hardware callers with `-ffunction-sections` so the entry
function has its own input section. It passes the Simpler SDK's linker script
to `ld.lld` with `-T`. The script places `.text.kernel_entry` before all other
code in the output `.text`. The `-e kernel_entry` flag sets the ELF entry
address. Symbol ordering alone can leave earlier code in large images.

PyPTO validates the linked AI Core ELF before returning it from `compile_incore`
and validates source-adjacent cached ELFs again before extraction or cache
publication. Nonzero entry offsets fail with the entry address, `.text` address
and offset. CPU simulator shared libraries resolve `kernel_entry` by symbol
and skip this check.

Ordinary extern validation does not impose the VPTO helper prohibition on other
allocated sections, such as AscendC block-local storage. VPTO's additional
self-contained-image checks remain enabled for helper builds.

Mutable binary caches use schema 4 and include the runtime revision in the
cache key. `BINARY_READY` manifests require schema 5 for single chips and
distributed parents and children. Simpler #3848 removed the URMA workspace
slot, moving `GlobalContext.l2_cache_offset` for A2/A3 TMR kernels. A prebuilt
kernel compiled for the old layout can read the wrong offset for a BYPASS load.
Rebuild all older prebuilt artifacts from source.

For A2/A3 TMR, each chip manifest also records a digest of `dma_workspace.h`
and `intrinsic.h`. Loading compares every chip against the installed Simpler
headers before constructing any callable. This protects standalone distributed
exports even when the build has no Git stamp. Any change to either header
requires rebuilding these prebuilt artifacts.

For HBG, every chip manifest records a digest of `orch_ops.h`. Simpler #3660
requires the orchestration library to export `framework_check_orch_abi` and
match the runtime's `OrchOps` table. Rebuild HBG artifacts from source if the
digest is missing or differs, even for schema 5 manifests.

Simpler #3949 switched A5 SDMA from a fixed 48-channel layout to a queue per
AIV. For TMR and HBG on A5 hardware, each chip that uses the SDMA workspace
includes the revision parsed from `pto_isa.pin` in its digest. External kernels
also require this check because PyPTO cannot infer their workspace use.
Rebuild affected artifacts when the revision changes. Older standalone exports
without kernel provenance also need a matching pin digest. Generated chips
without SDMA keep their existing header checks, as do A5 simulator builds.

Hardware kernels retain their linked ELF so Simpler can recover the alignment
of `.text` from `sh_addralign` on every load. Two kernels with identical code
may require different alignments. Simulator kernels retain their shared
libraries. Older cache stamps invalidate cached payloads and sidecars.

## Versions and cache identity

Unknown schema versions and required capabilities fail with `ContractError`.
Native ABI versions are separate from the schema and host runtime ABI. Add new
semantics with explicit capability checks; do not infer them from provider names.

`preparation_key` covers normalized signature, constants/options, target/toolchain,
provider/adapter versions and the source/dependency digest. Named constants/options
are order-independent; physical argument order and include search order are not.
Incomplete dependency identity returns `None`: prepare again. `prepared_digest`
fingerprints validated output, including effects, ABI and execution requirements.
A downstream executable key must additionally cover bridge version, runtime and
effective build options. Reuse `ArtifactStore` for locking, publication and leases.

For a persistent JIT request, use `CacheConfig(True, cache_dir)` with an
identifiable toolchain. Leave `save_kernels` disabled and `save_kernels_dir`
unset. An explicit output directory or a pass dump forces regeneration.
A GENERATED hit restores packaged sources. The first `load()` can promote
them to BINARY_READY. After clearing process-local objects, a READY hit restores
the callable from binaries on `load()`. Both hits can have `program is None`.
Use [JIT cache counters](../10-jit-cache.md) to distinguish `generated_hits`,
`ready_hits`, `generation_builds` and `binary_builds` from exporter activity.

## Common Diagnostics & Enforcement Boundaries

| Symptom | Where and why | Remedy |
| ------- | ------------- | ------ |
| Whole cache line or alignment error | JIT checks static sizes at preparation, dynamic blocks and strides at submission, and every first-element address | Align the start to 64 bytes. Use whole lines for contiguous blocks and space them by multiples of 64 bytes |
| Overlap or alias permission error | Normalization catches known aliases. The host checker rejects intersecting CANNBotDSL argument intervals if either writes | Supply disjoint input and output regions, including on replay |
| Cannot validate a native tensor, conditional or repeated Graph call | HBG cannot project operands or control flow onto the recorded boundary | Pass the final view and scalar arguments at the boundary. Move branches and loops outside the Graph and use one static block |
| Expected an unconfigured kernel | Discovery received a configured host launch | Call the original `@cb.kernel` object by name |
| Text-only ELF or stack rejection | CCEC admission found an invalid entry, extra allocated data, relocations or missing/nonzero stack evidence | Link `kernel_entry` first, remove unsupported sections and spills, and regenerate static zero-stack reports |
| Missing export statistics or preparation bypass | The optional package lacks `device_export_cache_info` or export caching is disabled | Use `cannbot-dsl >= 0.8.5`. Check `CANNBOTDSL_EXPORT_CACHE_DISABLE`, `CANNBOTDSL_CACHE_MEM_DISABLE` and the export cache entry and byte limits |
| Unsupported prebuilt schema or inconsistent `binary_policy` | The READY reader requires schema 5 and matching per-kernel policy | Rebuild from source with the current toolchain. Editing the version cannot update compiled offsets or restore ELF alignment metadata |

## Validation Evidence & Limits

| Tests under `tests/ut/` | What they check |
| ----------------------- | --------------- |
| `jit/test_external_contract.py` | Immutable requests, effects, results, ABI units, capabilities and source integrity |
| `jit/test_external_registry.py` | Lazy discovery, ambiguity, lifetimes, concurrent capture and builder isolation |
| `jit/test_external_normalization.py` | Inline aliases, control flow, partial writes, views and call-site signatures |
| `jit/test_external_ir_semantics.py` | IR round trips, passes, hidden updates and view-to-root dependencies across topologies |
| `jit/test_external_preparation_cache.py` | PREPARED reuse, invalidation, concurrent writers, corruption and bypasses |
| `jit/test_pypto_pro_provider.py` | Discovery, v1 exports, view pointers, scalar packing, publication and JIT specialization |
| `jit/test_cannbotdsl_provider.py` | Export validation, descriptor packing, binding checks, conflict ordering and MIX completion protocol |
| `jit/test_provider_jit_binding.py` | Shared fake and real provider conformance, Graph checks, GENERATED reuse and simulated READY promotion |
| `jit/test_extern_kernel.py` | C++ declarations, source and include identity, return contracts and legacy hooks |
| `codegen/test_external_runtime_bridge.py` | Generated `c_pointer` wrappers and host checks against pinned TMR headers |
| `runtime/test_prebuilt_artifact.py` | Manifest validation, obsolete schema rejection and ELF alignment preservation |

[PyPTO Pro system tests](../../../../tests/st/runtime/external_kernel/test_pypto_pro.py)
require `pypto_pro.interop`. On A5 HBG they check numerical results and
`deps.json` edges, including a three-frontend chain when CANNBotDSL supports export.

[The A5 system suite](../../../../tests/st/runtime/external_kernel/test_cannbotdsl_runtime.py)
requires the pinned Simpler package, CANN toolchain and public CANNBotDSL export.
`--platform=a5 --codegen-only` builds device and orchestration binaries and loads
callables without launching an NPU. The persistent test requires `cannbot-dsl >= 0.8.5` and checks a READY hit on
TMR and HBG, unchanged build counters and the `a5-text-only` policy.

On A5, omit `--codegen-only` to check repeated direct and JIT AIC/AIV/MIX chains,
Graph replay, changed inputs and NaN-filled outputs. The cache test compares
cold and restored results exactly and checks rejection of a misaligned BF16
view after HBG reload. These cases do not cover intra-group Cube-to-vector
buffer handoffs. Cache counters show work avoided. Device visibility and
latency require device runs and timing measurements, respectively.
