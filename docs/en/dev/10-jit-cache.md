# Persistent JIT Cache

> **Legacy Python API examples:** `platform=` calls on this page are retained for
> compatibility. They emit `DeprecationWarning`; new code should use
> `backend_type` and `execution_mode`. See the [target mapping](08-entry-points.md#legacy-platform-examples).

Persistent caching is opt-in. It reuses generated code and complete binaries
across processes, while each JIT function also retains live compiled objects.
Cached artifacts contain executable code: use a cache with trusted writers.

```python
from pathlib import Path

import pypto
from pypto.runtime import RunConfig
from my_kernels import decode

pypto.configure_cache(pypto.CacheConfig(
    enabled=True,
    root=Path("kernel-cache"),
    extra_source_paths=(Path("kernels"),),
    extra_fingerprint="model-config-v1",
))
prepared = decode.warmup(config=RunConfig(platform="a2a3"))
print(pypto.cache_stats())
```

`decode` has complete tensor annotations. Alternatively, pass sample tensors and
scalars using the ordinary `compile()` argument rules.
Warmup builds every required binary without initializing an NPU or executing a
kernel. The build host still needs the target compiler, SDK and host runtime.

The shared `pypto.runtime.jit_cache` module owns compile-request resolution,
diagnostic bypass, tensor key metadata and resolved compile-option identity.
`RunConfig` and `CompileOptions` use the same compiler keyword mapping. AST
source/global provenance, scalar semantics, dependency layouts and artifact
stores remain frontend-owned. Extracting this boundary preserves the existing
serialized AST key order and tensor record name, so it does not invalidate
persistent artifacts merely by moving the implementation.

## Request flow

1. Capture specialization, source namespaces, effective compiler options and
   cache policy. Diagnostics and explicit output requests compile afresh.
2. Establish source, application-input and policy-selected toolchain identities.
   Unsupported or unreadable identity inputs report a bypass.
3. Look for a compatible live object. Persistent objects additionally match the
   captured cache root and read-only policy.
4. Read GENERATED's JSON hint to select a READY specification and validate the
   complete READY payload. If the hint is missing or unusable, try bounded READY
   discovery under the same key. Otherwise validate and restore GENERATED.
5. On a miss, build privately under the per-key transaction, package extern
   inputs, recheck mutable sources, and publish immutable GENERATED output.
6. Execution or warmup completes the runtime's binary transaction and publishes
   READY. Later processes can load READY without running a compiler stage.

`compile()` does not execute or promise complete binaries. Ordinary execution
publishes missing binaries automatically; callers need no separate load/store.
`specialize()` and `lower()` always produce IR directly. A fresh compiled object
retains `.program`; a restored object has `.program is None`, including when
another process wins the build race. Disable persistence when `compile()` must
return IR. Disabling persistence selects compatible private objects separately.

For L3 distributed programs, the persistent cache key excludes three fields
of `DistributedConfig` — `device_ids`, `num_sub_workers`, and the deprecated
`aicpu_thread_num`.
Restoration binds the caller's configuration, using defaults when it is omitted.
Requests with different configurations keep separate live objects in the process
cache. The disk key still includes the compile-time Simpler runtime ABI selected
by `PassContext`.

The store deduplicates concurrent writable builds across cooperating processes.
Private fallback results are shared only among overlapping calls in one process;
invalid/unwritable storage and read-only misses do not provide cross-process
private-build deduplication. Compiler errors propagate and can be retried.
Unsupported extern packaging and changing application sources stay private.

### Extern kernel include directories

On both onboard and simulator targets, the cache preserves the order of
`@pl.jit.extern(include_dirs=[...])`. It copies local headers into the generated
artifact. For directories under an identified CANN installation or the pinned
PTO-ISA checkout, it stores the SDK name and a canonical path relative to its
root. SDK headers stay in the installation. The cache key includes the CANN
install version or PTO-ISA revision, so equivalent symlinks share an entry and
a version change selects a new one. Quoted includes resolved from compiler-supplied
implicit Simpler runtime or PTO-ISA include directories (such as `"tensor.h"` or
`"intrinsic.h"`) are likewise recognized as runtime/SDK headers in the same search
order as `KernelCompiler.compile_incore`, verified to stay inside their
installation root, and covered by the runtime/PTO-ISA toolchain identity without
being copied into the artifact.

Set `ASCEND_HOME_PATH` to the CANN installation root or its architecture
directory. Use `pypto.runtime.pto_isa_include_dir()` to select the pinned ISA
headers. A READY lookup uses the checkout already resolved by the process.
During promotion from GENERATED to BINARY_READY, PyPTO checks the recorded SDK
version and verifies that each external include directory matches its declared
reference and resolves inside the installed SDK.

## Program build ownership

`pypto.runtime.kernel_compiler.KernelCompiler` owns compiler invocations,
linking, temporary output directories and binary validation. It consumes
metadata from the installed Simpler SDK without inheriting its compiler or
calling its build methods. This works with the existing runtime pin; it does
not introduce kernel execution or change program call semantics.

CPU simulation consumes the complete SDK incore flag metadata, including the
requested A2/A3 or A5 target family and the exported admission marker. Generic
host compiler flags alone do not select a simulator architecture. When no
explicit PTO ISA root is supplied, compilation resolves the SDK's pinned root
so its forced target header uses the same instruction definitions as the runtime.

| Previous inherited responsibility | Current owner |
| --------------------------------- | ------------- |
| SDK root, tool selection, target flags, runtime headers and helper sources | Simpler metadata queries, consumed by PyPTO |
| AICore compilation and `kernel_entry` linking | PyPTO `KernelCompiler.compile_incore` uses Simpler's flags and linker script to place [the entry at offset zero](language/07-external-kernel-contract.md#raw-device-image-entry) |
| Simulator kernel shared libraries | PyPTO `KernelCompiler.compile_incore` |
| Orchestration shared libraries, Build-ID and host threading flags | PyPTO `KernelCompiler.compile_orchestration` |
| Temporary output validation and cleanup on success/failure | PyPTO; optional `build_dir` selects the temporary parent, not retained intermediates |
| Callable assembly, binary publication and restoration | Existing PyPTO device runner, prebuilt loader and artifact store |

HBG orchestration uses the host compiler. TRB uses the host compiler for
simulation and the AArch64 compiler for onboard targets. Required SDK helper
sources must exist; a missing helper fails before invoking the compiler.
Compiler commands retain the SDK's relative path spelling and working directory.
All generated outputs reside in PyPTO-owned temporary or artifact directories.
Build and restoration do not initialize a Worker or execute business logic.

Each compiler or linker invocation has a 900-second timeout. Set
`PYPTO_COMPILER_TIMEOUT` to a positive, finite number of seconds before creating
the compiler to override it. This is a limit per invocation, not for the whole
program build. A timeout raises `RuntimeError` identifying the build stage;
temporary outputs are cleaned up and failed builds do not publish a cache stamp.

Mutable program output directories use binary-context schema 2. A successful
transaction records the context plus SHA-256 hashes of reusable binary files.
The next transaction preserves verified files and discards changed or unrecorded
files; missing files are rebuilt on demand. Old stamps require one rebuild.
The stamp is removed before assembly and published again only after success,
so failed or interrupted transactions cannot authorize partial output.

Persistent GENERATED entries still provide source identity only: promotion
builds their binaries privately. Inherited mutable binaries are never trusted
as READY evidence. Complete READY entries use their existing validated inventory
and restore without compiler invocation or cache writes, including read-only
restoration. Per-directory and per-key locks retain the existing concurrency
contract; no second cache store is introduced.

## Configuration

`CacheConfig` is immutable. Complete per-call `RunConfig.cache_config` objects
replace process defaults from `configure_cache()`, which replace environment
settings. Fields are never partially merged across those levels.

| Field | Default | Meaning |
| ----- | ------- | ------- |
| `enabled` | `False` | Enable persistent lookup and publication. |
| `root` | `None` | Use `~/.cache/pypto/jit`; explicit relative paths resolve when the request is captured. |
| `readonly` | `False` | Prohibit writes, locks and bytecode under the cache root. Private builds and runtime output remain outside it. |
| `extra_source_paths` | `()` | Content-hash files, or recursively hash Python sources in directories, on every request. Missing inputs bypass reuse. |
| `extra_fingerprint` | `None` | Additional application revision/configuration token. It cannot replace missing toolchain evidence. |

Environment configuration uses `PYPTO_CACHE`, `PYPTO_CACHE_DIR`, and
`PYPTO_CACHE_READONLY`. Booleans accept exactly `0` or `1`; invalid values raise
`ValueError`. `configure_cache(None)` restores environment/default precedence.
An in-flight request keeps its captured policy. Configuration changes neither
clear statistics nor delete files.

```python
readonly = RunConfig(cache_config=pypto.CacheConfig(
    enabled=True,
    root=Path("kernel-cache"),
    readonly=True,
    extra_source_paths=(Path("kernels"),),
    extra_fingerprint="model-config-v1",
))
compiled = decode.compile(config=readonly)
with_ir = decode.compile(config=RunConfig(cache_config=pypto.CacheConfig(enabled=False)))
```

Repeat application identity inputs when changing storage policy. A read-only
miss can build privately, so successful warmup alone does not prove publication.
Cache policy is consumed by JIT before object selection; it is not forwarded
to compiler or per-launch options. `PYPTO_PROG_BUILD_DIR` selects the base for
new private build and runtime directories; unset or empty uses `build_output`
in the working directory. It does not force compilation or change artifact
identity. Set it before starting the service: existing cached objects retain
their run directories. A newly restored object uses the current base without
copying shared artifacts; its `output_dir` still names the shared artifact.
If the private base is inside the cache, an unpredictable 0700
temporary parent isolates both private builds and runtime output, without probing
`TMPDIR` for writability. The fallback parent may be created on a cache hit.
Runtime directories and private build trees remain alive with compiled objects;
there is no online cleanup or eviction API. Stop all consumers before offline
removal of cache entries or lock files.

Explicit per-call output, dump and compilation-profiling requests still run
the compiler. `PYPTO_EMIT_DEBUG_RUNNER` and `PYPTO_REBUILD_FROM_PTO` request fresh
compilation only when explicitly enabled; `0`, `false` and `no` (case-insensitive,
ignoring surrounding whitespace) disable the request. Empty-but-set retains
the existing enabled/default behavior. Disabling debug-runner generation does
not delete scripts already present in an immutable shared artifact.

## Toolchain support and cost

The default `PYPTO_CACHE_IDENTITY=build` policy identifies the effective tools
used for compilation. It compares those identities with the artifact's build
identities; it does not add an independent expected-version or pin audit.

| Component | Identity evidence |
| --------- | ----------------- |
| PyPTO | Package Python source and bundled codegen template contents, the actually imported native extension's full GNU ELF Build-ID, and the running Python interpreter's version/ABI, resolved executable path and native Build-ID (or content hash). |
| Runtime | A clean source checkout revision or installed build revision, actual native extension Build-ID, runtime Python sources, and available runtime/PTO-ISA build metadata. A dirty source checkout bypasses persistence. |
| PTO-ISA | The revision selected by the runtime's `pto_isa.pin`. Checkout acquisition and validation happen on compilation misses. |
| PTOAS | For a standard wheel launcher: the selected Python interpreter's version, ABI cache tag and native Build-ID (or content hash), the selected PTOAS wheel's `METADATA`/`WHEEL`/`RECORD`, its selected NumPy wheel record, native compiler Build-ID, interpreter startup `.pth` files and observed non-stdlib startup modules. The `ptoas`, `ptodsl`, `TileOps`, and `SoftOps` package origins and search paths must stay inside that wheel; external redirects bypass persistence. Only PTOAS→NumPy and NumPy→no dependencies are supported; other declared requirements bypass persistence. Missing startup or wheel evidence still bypasses persistence. For non-wheel wrapper launchers (such as `ptoas.sh` or other executable shell wrappers): the launcher's invoked and resolved paths, file digest, complete `ptoas --version` output validated by `check_ptoas_version()`, and Python interpreter/import selection overrides (`PTOAS_PYTHON`, `PYTHONPATH`, `PYTHONHOME`, `PYTHONUSERBASE`, `PYTHONNOUSERSITE`, `PYTHONSAFEPATH`); launchers that are non-executable, fail `--version`, or report an unsupported version bypass persistence, and replacing an underlying binary in place without changing `--version` or the launcher requires bumping `PYPTO_CACHE_EPOCH` or clearing the cache. Standalone ELF builds use Build-ID. |
| Device and orchestration tools | Selected compiler paths/versions, the invoked executable's and executed GCC driver's Build-IDs, and GCC helper Build-IDs, plus CANN installation build version and linker Build-ID. Unrecognized compiler wrappers, non-ELF executed GCC drivers, CCEC compiler or device linker launchers, or missing CANN build versions bypass persistence. The CCEC compiler and device linker must be executable ELF files; ELF files without a Build-ID use a content hash. |

Native files without a usable Build-ID fall back to content hashing. Build IDs
are read from small ELF notes, not by reading the complete shared object. Wheel
PTOAS discovery does not import its compiler package. The selected interpreter's
startup search path, `.pth` file contents, and observed non-stdlib startup
modules (including `sitecustomize`/`usercustomize`) also participate in the key.
Executable startup hooks do not by themselves disable persistence or object
reuse. No full compiler-package import is introduced.

This is observed startup evidence, not a complete dependency trace: a
`python -c` probe cannot reproduce arbitrary console-script startup behavior. For
example, a hook can import a helper only when `sys.argv[0] != "-c"`; changing
that helper alone may leave the cache identity unchanged. Environments with
such conditional startup behavior must bump `PYPTO_CACHE_EPOCH`, clear the
cache, or disable caching when those unobserved inputs change. Hashing the
hook file does not identify every file it may load at runtime. Missing startup
evidence still bypasses persistence; it never creates an `UNKNOWN` cache key.
Existing runtime ABI and minimum PTOAS compatibility checks remain in place
on their normal paths.
PTOAS packages with an `_online` build directory bypass persistence because a
local extension rebuild can leave the reported version unchanged.

Python roots and native origins are resolved from actual imports. This supports
`pip install`, `pip install -e`, and `PYTHONPATH`, including source Python paired
with an editable installation's native extension. Distribution metadata alone
never identifies the imported PyPTO compiler.

This policy trusts published native build/version identifiers. It does not scan
system headers, CPython's standard library, or transitive dynamic libraries.
Source runtime checkouts must have no tracked or untracked Git changes. After
patching installed inputs without changing their published identity, set a new
`PYPTO_CACHE_EPOCH` value or clear the cache. Installed files must remain
immutable within a process; restart after
replacing them. Application extra sources are still refreshed on every request.
The process memo and persisted identity have separate roles. A change to `cwd`,
`PATH`, or tool-selection environment variables (`ASCEND_HOME_PATH`, `PTOAS_ROOT`,
`PTOAS_PYTHON`, `PYTHONPATH`, `PYTHONHOME`, `PYTHONUSERBASE`, `PYTHONNOUSERSITE`,
`PYTHONSAFEPATH`, and `CCACHE_*` wrapper overrides) reruns discovery (including
compiler metadata for relative paths). Their raw spelling is not hashed into the
build identity: if discovery identifies the same effective tools and
dependencies, the disk cache identity stays unchanged. Non-wheel PTOAS wrapper
scripts are an exception: because they are not probed via `_PTOAS_PROBE`, their
build identity retains raw Python-selection values (`PTOAS_PYTHON`, `PYTHONPATH`,
`PYTHONHOME`, `PYTHONUSERBASE`, `PYTHONNOUSERSITE`, `PYTHONSAFEPATH`, plus `cwd`
when a path entry is relative or empty), so equivalent paths with different
spellings (such as `/opt/mods` and `/opt/mods/`) can produce different
identities for wrapper launchers. Actual selected
paths/builds still participate, so selecting or moving a tool can cause a miss.
Policy and execution overrides (`PYPTO_CACHE_IDENTITY`, `PYPTO_CACHE_EPOCH`,
platform, runtime name, sanitizers, incore options, `PYTHONOPTIMIZE`, and
normalized `LD_LIBRARY_PATH`) remain in the build key.
An unset or empty `LD_LIBRARY_PATH` adds no search entries and does not capture
`cwd`; when a non-empty `LD_LIBRARY_PATH` contains a relative or empty entry
(using `:` or `;`), the execution `cwd` also participates, while absolute-only
entries do not force invalidation after `chdir`. Build-policy compiler discovery resolves executable
paths, GCC helpers, and wrapper configuration from `KernelCompiler.project_root`,
and runs compiler probes there, matching actual binary compilation.
`PYPTO_CACHE_IDENTITY` and `PYPTO_CACHE_EPOCH` retain their separate namespaces.

`PYPTO_CACHE_IDENTITY=content` retains the previous Linux dependency inventory:
ELF dependency closures, compiler resources, implicit includes, link inputs and
Python/native runtime contents. It retains the existing PTOAS/CANN reported
version and verified PTO-ISA revision shortcuts; it is not a byte audit of every
vendor installation. Unsupported launchers, sanitizer builds, and unmodeled
implicit search overrides such as `CPATH`, `COMPILER_PATH`, `GCC_EXEC_PREFIX`
or `LIBRARY_PATH` bypass persistence. Both
policies report bypass reasons in `cache_stats().last_bypass_reason`. The
policies have separate identities and do not reuse one another's entries.

Both policies support `LD_PRELOAD` and `LD_AUDIT` under a deployment contract:
injection may provide allocation or observation, but must not change compiler
selection, compilation inputs, or generated semantics. There is no library-name
allowlist and no added preload-library discovery or hashing. Metadata probes
omit these variables and loader tracing/profiling (`LD_DEBUG`, `LD_DEBUG_OUTPUT`,
`LD_PROFILE`, `LD_PROFILE_OUTPUT`) so injected dependencies and diagnostics do
not enter toolchain evidence. The service and actual compilation retain their
original environment. This normalizes probes; it neither unloads libraries
from the parent process nor isolates arbitrary injected code.

If injection does affect compilation, the deployment must identify all such
inputs with `CacheConfig.extra_fingerprint` or `PYPTO_CACHE_EPOCH`, updating the
token whenever they change, or disable caching. Prepare that token outside cache
lookup. It is a caller declaration, not an automatic dependency audit. Search
variables such as `CPATH` and `LD_LIBRARY_PATH` cannot be treated as loader
diagnostics: the former remains unsupported and the latter retains its existing
selection/identity handling. Extra source files continue to be read per request;
do not add allocator libraries there merely to enable cache reuse.

Artifact payloads still undergo complete manifest/content validation. Newly
packaged artifacts carry `kernel_config.json` so READY discovery does not execute
Python configuration. Restoration reuses the lookup's validated manifest and
constructs native callables without importing Worker/communication setup.
If the GENERATED slot is missing or damaged, lookup collects at most 32 matching
spec directories under the exact artifact key. It stops on the 33rd matching
directory, without scanning the remaining entries or validating any candidate.
Nonmatching names and symlinks do not count. Within the limit, each candidate's READY JSON must
derive its directory's spec digest and pass full manifest/payload validation;
multiple valid candidates are rejected.

Measure first hits in independent processes with:

```bash
PYTHONPATH=python python tests/benchmarks/jit_cache_latency.py \
  --cache-root /tmp/pypto-jit-benchmark --runs 5 --output build/jit-latency.json
```

Use an installed environment's Python and omit `PYTHONPATH` to test a wheel.
The first child populates the cache; every measured child must report a READY
hit with zero builds and bypasses. The interval includes first identity capture
and first warmup/callable restoration, excluding Python process startup, initial
imports, tensor creation, and device execution. Slow fallback probes, cold
filesystem pages, or large artifacts can exceed 100 ms; this is a measurement
target, not a latency guarantee. No cross-process timestamp-based identity memo
is used.

## Statistics and CLI

`cache_stats()` returns an immutable, thread-safe, process-local snapshot. It
never scans disk or resets counters. Counters include `requests`, `object_hits`,
`ready_hits`, `generated_hits`, `misses`, `invalid_entries`, `storage_errors`,
`generation_builds`, and `binary_builds`; time totals are `lookup_ns` and `build_ns`.
The following fields distinguish why persistence was not used:

| Field | Meaning |
| ----- | ------- |
| `disabled_requests` | Requests with persistence disabled, including private object hits. |
| `forced_rebuilds` | Diagnostic or explicit-output requests that force compilation, regardless of policy. |
| `bypasses` | Enabled requests that fall back because identity or packaging is unavailable or sources changed. |
| `last_bypass_reason` | Latest enabled-cache bypass diagnostic, or `None` before any bypass. |
| `last_miss_reason` | Latest persistent-cache miss diagnostic comparing short per-field digests, or `None` before any miss. |

On writable publication, the store writes a best-effort, non-authoritative
diagnostic sidecar under `<cache_root>/.diagnostics/<source_digest>.json`
containing only short per-field digests (never raw environment variable values).
On a persistent miss (including in read-only mode), the resolver diffs the
sidecar against the current request's fields, logs the differing field names,
and records `last_miss_reason`. Cache hits never read or write sidecars, and
sidecar I/O failures never fail lookups or builds.

Disabled requests and forced rebuilds do not increment `bypasses`. These counters
are not mutually exclusive: a disabled diagnostic request increments both
`disabled_requests` and `forced_rebuilds`. Initial lookups count once per request;
lock rechecks do not add requests. A miss that later encounters unsupported
packaging also records a bypass. Invalid/storage events are additional counters;
storage failures use typed results independently of diagnostic wording. Build
counts record actual stages, and timings exclude device execution. Compare numeric
fields between snapshots for intervals; `last_bypass_reason` and `last_miss_reason` are cumulative context.

```bash
python -m pypto.jit warm --module my_kernels --config warmup.json
python -m pypto.jit stat --root kernel-cache
```

```json
{
  "schema_version": 1,
  "cache": {"enabled": true, "root": "kernel-cache"},
  "requests": [
    {
      "kernel": "decode",
      "run_config": {"platform": "a2a3"},
      "tensors": {"x": {"shape": [1, 128], "dtype": "FP16"}},
      "scalars": {"block_size": 128}
    }
  ]
}
```

The CLI imports the named trusted module and resolves only explicitly named
module-level JIT functions. It validates the complete list before any build.
Paths are relative to the configuration file. Tensor metadata uses allocation-free
meta tensors; omit it when annotations fully determine tensor parameters. Dtypes
are `FP16`, `BF16`, `FP32`, `INT8`, `INT16`, `INT32`, `INT64`, and `BOOL`. Scalars
are finite JSON numbers or booleans; they complete the binding but no longer
select an artifact, since a scalar parameter is a runtime value. Omit them
unless the request also names sample tensors, which makes the binding positional.

Serializable `run_config` fields are `platform`, `strategy`, `memory_planner`, `sync_strategy`, `enable_software_pipeline`,
`allow_reg_spill`, `distributed_config`, `dump_passes`, `dump_ptoas_passes`, `save_kernels`, and
`save_kernels_dir`; enums use their Python member names. Distributed settings
accept `device_ids`, `num_sub_workers`, and `runtime`. Existing configurations
can include `aicpu_thread_num`, but the platform selects the thread count automatically.
`allow_reg_spill` defaults to `false`, so generated A5 `reg_scope` VF helpers compile
with `--cce-disable-vf-stack-reserved-ubuf`. Set it to `true` to allow register spills.
The two settings use separate cache keys. Bisheng compilation failures retain their original diagnostics.
Warmup reports shared versus private preparation and exits nonzero on failure.
`stat` reads JSON manifests and declared payload sizes without importing cached
code, acquiring write locks or repairing entries.

See [artifact identities](08-artifact-identity.md) and the
[immutable store/runtime protocol](09-artifact-store.md) for internal contracts.
