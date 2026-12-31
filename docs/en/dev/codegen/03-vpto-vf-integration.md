# EmitC and VPTO VF execution

The default pipeline outlines register regions into `FunctionType.VF` helpers
next to SIMT outlining, before SSA and mixed-kernel expansion. Codegen consumes
the explicit calls and helper definitions; physical UB offsets are bound only
after caller memory planning. See [scope outlining](../passes/01-outline_simt_scopes.md#outlineregscopes).

Explicit `pl.reg_scope()` bodies can execute inside an A5 AIV kernel through
the persistent runtime. Ordinary Tile operations use EmitC; each register
scope becomes a separately compiled VPTO helper. This extends the typed VMI
lowering without changing the DSL or automatically selecting vector scopes.

## Artifacts and execution

```mermaid
flowchart TD
  IR[Planned A5 AIV function] --> Bundle[PTOCodegen.generate_bundle]
  Bundle --> Caller[Caller PTO: Tiles and annotated adapter]
  Bundle --> Helper[Helper PTO: UB pointers and view offsets]
  Caller --> EmitC[PTOAS EmitC and caller synchronization]
  EmitC --> Wrapper[C++ kernel_entry wrapper]
  Wrapper --> CallerObj[kernel.o]
  Helper --> Native[PTOAS inserts VF synchronization and emits an AIV object]
  Native --> HelperObj[Add logical export names with ld.lld -r]
  CallerObj --> Link[ld.lld: kernel_entry first]
  HelperObj --> Link
  Link --> ELF[Validate linked device ELF]
  ELF --> Text[Extract .text bytes]
  Text --> Core[CoreCallable child]
  Core --> Chip[ChipCallable with orchestration]
  Chip --> Worker[Persistent ChipWorker on A5]
```

`PTOCodegen.generate()` retains the combined typed-VMI representation for
diagnostics. The execution driver uses `generate_bundle()` and writes helpers
under `vpto/<kernel>/`, with a manifest describing symbols, parameter types,
effects and offsets. `kernel_config.py` attaches their paths as `vpto_sources`.
Multiple explicit scopes produce multiple helpers linked into the same kernel.

The bundle separates helper artifacts from their callers. `helpers` stores each
artifact once; its historical `VFHelper` type also carries SIMT helpers through
`kind="simt"`. `entry_helpers` maps every emitted InCore function name to its
helper symbols, with sorted entry names and no duplicate symbols within a list.
Lists follow first-use order; entries without helpers have empty lists. SIMT
definitions and adapters are not entries. A cached SIMT artifact can appear in
several entries' lists without duplicating its source. Each codegen invocation
resets this relation, and previously returned bundles retain their own metadata.
The execution driver retains this relation in the version-5 helper manifest
and uses emitted entry names when attaching `vpto_sources` to kernel configs.
For a mixed Group, only the AIV entry links VF helpers; the AIC entry has no
helper dependencies. Grouped SIMT execution remains unsupported.

The VF emitter binds storage from the actual AIV call operands. Planned Tiles
share the lowest captured UB address. Each live C2V receive supplies its current
slot pointer through the adapter's `pto.tile_buf_addr`. Dense constant-offset
windows on the same receive share that pointer. The emitter checks that planned
allocations fall outside each captured pipe reservation. The manifest records
the pointer parameter for each capture in `capture_base_indices` (−1 for a
scalar) and its displacement in `capture_byte_offsets`. VMI adds the Tile
view's element origin once at the memory instruction.

For each VF call, PyPTO emits one `pto.assume_divisible` for the shared local
UB base when its planned byte address is a multiple of 32. Casts and pointer
offsets reuse the result. If the base is unaligned, the lowest aligned local
capture can supply the single proof for that address and later addresses.
Earlier captures keep the original pointer.

For a local C2V FIFO, the slot index can vary at runtime. When the reserved
UB base and the slot size are both multiples of 32 bytes, every slot starts
on a 32-byte boundary. PyPTO emits one assumption per distinct receive pointer
and derives all slices from it. Bases without a proof receive no assumption.
PTOAS checks the final address of each masked VMI store, including the view
origin and access offset.

## Two synchronization boundaries

| Boundary | Information supplied by PyPTO | Work performed by PTOAS |
| -------- | ----------------------------- | ----------------------- |
| Caller | Tile operands and `pto.tileop.effects` on a SIMD adapter | Order transfers and the call with pipeline events or barriers |
| VF body | Planned and FIFO pointer bases, constant offsets, VMI memory operations and per-scope policy | In automatic mode, insert barriers for overlapping WR, RW and WW accesses |

The caller adapter keeps Tiles visible during dependency analysis. Only its
body extracts a UB pointer with `pto.tile_buf_addr` and calls the helper.
Each Tile capture is marked `read`, or `readwrite` if any store targets it;
scalar captures have `none`. Effects cover the whole captured Tile. Masked
stores use `readwrite` because they preserve inactive lanes, without implying
that the hardware reads those lanes.

PyPTO leaves caller synchronization to PTOAS. On A5, PTOAS v0.85 can treat
the adapter's nested helper call as opaque and emit `pipe_barrier(PIPE_ALL)`
immediately before and after the adapter. This can limit pipeline overlap.
The normal kernel tail synchronization remains enabled. The boundary
contract relies on A5 VF completion semantics and is restricted to AIV helpers.

In the default `pl.reg_scope(auto_sync=True)` mode, PTOAS owns VF dependency
analysis and barrier placement, including ordering proved by SSA data dependencies.
`pl.reg_scope(auto_sync=False)` passes `--enable-vecscope-mem-bar=false` for
that helper; the author supplies required intra-scope UB barriers through the
statement-only `pl.reg.mem_bar(kind)` API. PyPTO does not override other insertion
settings; their defaults belong to the selected toolchain. Each generated helper
carries `// pypto.reg_auto_sync: true` or `false` in its source header. Runtime
compilation and cache identity resolve the policy from the same source snapshot,
so mixed policies work across separate helpers and artifact relocation. Old
unmarked helpers retain automatic synchronization. Combined diagnostic
`generate()` output, including `skip_ptoas=True`, rejects manual scopes; use
`generate_bundle()` for their compilation. Caller effects, DMA and kernel-tail
synchronization remain in force. PTOAS owns dependency analysis and emits the
device code using the helper's synchronization policy. Compiler diagnostics
propagate to the caller.

In automatic mode, indexed gather/scatter rely on PTOAS v0.77 or newer for conservative
RAW/WAR/WAW synchronization of unknown footprints within a vecscope. This
includes the fix for [PTOAS #1730](https://github.com/hw-native-sys/PTOAS/issues/1730);
PyPTO does not add per-access `VV_ALL` fences. Caller/helper boundary and GM
synchronization continue to use their existing mechanisms.

## Device code and ABI

The LLVM pointer `ptr addrspace(6)`, PTO `!pto.ptr<f32, ub>` and the caller's
`__ubuf__ float*` must describe the same UB address space and parameter ABI.
PyPTO invokes PTOAS once per ordinary VF helper with
`--emit-vpto-device-object` and the helper's synchronization policy. PTOAS uses
the SDK's CANN installation and writes a relocatable AIV ELF. The EmitC caller
is compiled separately.

A relocatable link exposes the logical name of a visible device function when
PTOAS emits it with a CANN ABI suffix (`.vector` or `_mix_aiv`). For example,
the caller can reference `helper` when the object defines `helper.vector`.
The final device link resolves references across the caller and all helpers.
A missing definition produces a linker diagnostic naming the unresolved symbol.
The source snapshot, compiler versions, options and native-object ABI version
participate in the binary cache identity.

For A5 VPTO helpers, PyPTO sets the VMI layout search frontier limit to 512 entries per component.

The runtime consumes raw code bytes. This path extracts only `.text`, so the
linked image must satisfy all of the following:

- Executable little-endian AI Core ELF64 with nonempty `.text`.
- `kernel_entry` at the start of `.text`, where the runtime begins execution.
- No unresolved symbols or remaining relocations.
- No other nonempty allocated sections, including `.rodata`, `.data` or `.bss`.

Symbol and debug tables are used only at build time. The loader requires all
code and data needed at execution to fit the validated text-only image.
Structural validation does not prove that arbitrary handwritten machine code
is position independent; helpers still have to obey the device-call ABI.

### Experimental A5 VF inlining

Set `PYPTO_INLINE_VF=1` before compiling to let Bisheng inline generated
`pl.reg_scope()` wrappers into their AIV caller. The default path still links
separate objects. Changing this setting selects different JIT and kernel cache
entries. Rebuild any prebuilt device image to try the other mode.

PTOAS lowers each marked scope to LLVM IR with its original synchronization
policy. PyPTO marks only the exported wrapper `alwaysinline`, combines the
modules with the CANN SDK's `llvm-link` and imports the bitcode when compiling
the caller. All imported scopes must agree on the VF stack guard because it
applies to the entire caller. A failed import or spill check fails the build.
Scalar access helpers, SIMT and legacy unmarked objects still link separately.

Inlining targets scalar calls to the wrappers. The device still executes VF
instructions. Check call targets in the disassembly when comparing builds,
since unrelated scalar calls can remain and code size can grow.

## Supported execution subset

| Property | Current support |
| -------- | --------------- |
| Target | A5, AIV, ONBOARD |
| Tile storage | VF code generation requires physical addresses from `MemoryPlanner.PYPTO` or `MemoryPlanner.DSA_RP`. Delegating address assignment to PTOAS is unsupported. |
| Grouping | Standalone AIV or a mixed Group with one AIC function and one AIV function; the AIV may execute on one or both vector lanes |
| Scope | Register operations, signed scalar recurrences, scalar branches and up to four nested hardware loops |
| Memory | Register loads/stores and indexed accesses supported by the frontend and PTOAS; mixed dtypes and FIFO/local captures |
| Aliasing | Common pointer for aliases of each receive, static displacements and store SSA aliases |
| Masks and scalars | Runtime masks and supported scalar captures |
| Packaging | Source artifact relocation, helper-aware binary cache |

A mixed Group VF can update a Cube result directly in its AIV FIFO slot.
The caller keeps the receive alive across outlined VF calls and downstream Tile
consumers. Before `tfree`, a caller-local SIMD adapter marks the slot as
`readwrite` on PIPE_V. This models returning its credit. PTOAS can then insert
an MTE3 → V event pair when a GM store still reads that slot. A caller with
manual `get_buf` / `rls_buf` can borrow the slot with `sync_strategy=passes.AutoSyncStrategy.EVENT`
and `ptoas_buffer_id_sync=False` on both peers. With BUFID, the allocator
skips that caller and cannot order the store before the slot is released.
PyPTO checks this at compilation and when replaying edited PTO. Static manual tokens
in the other peer alone still allow automatic ordering in the FIFO caller.
PyPTO also rejects explicit `set_flag` / `wait_flag` in
this caller because PTOAS can skip automatic event insertion.
Parameter-backed Tiles, strided or dynamic FIFO
windows, ungrouped peers, broader Group layouts, grouped SIMT, CPU simulation
of device objects, Bridge operations requiring additional runtime services, and
general helper control flow remain unsupported.
Memory-mode and alignment constraints are checked by the
frontend and toolchain; supported combinations require compiler and hardware
coverage. See the [register operation reference](../language/06-register-operations.md)
for dtype, mask and indexed-access contracts.

For example, the BF16 cast in this mixed region materializes local UB before
the register epilogue. The scope doubles only the first 64 values; the other
960 values retain the rounded matmul result:

```python
@pl.jit
def mixed_reg(a: pl.Tensor[[32, 32], pl.BF16],
              b: pl.Tensor[[32, 32], pl.BF16],
              out: pl.Out[pl.Tensor[[32, 32], pl.BF16]]):
    with pl.at(level=pl.Level.CORE_GROUP):
        product = pl.matmul(pl.load(a, [0, 0], [32, 32]),
                            pl.load(b, [0, 0], [32, 32]))
        local = pl.cast(product, pl.BF16, mode="rint")
        flat = pl.reshape(pl.tile.move(local, target_memory=pl.MemorySpace.Vec), [1024])
        with pl.reg_scope():
            value = pl.reg.load(flat, lanes=64)
            flat = pl.reg.store(flat, value=pl.reg.add(value, value))
        out = pl.store(pl.reshape(flat, [32, 32]), [0, 0], out)
    return out
```

`tests/st/runtime/vpto/test_mixed_reg_onboard.py` covers this path and a split-AIV
variant with two helpers. It checks full-output numerics, untouched regions,
AIC symbol isolation, AIV linking, cache hits, helper-content invalidation and
artifact relocation. The direct FP32 variants exercise seven distinct producer
payloads on a two-slot ring, masked writeback, a subsequent Tile consumer and
the native MTE3 → V edge before credit return.

## Signed loop state

An ordinary sequential `pl.range(stop, init_values=...)` can carry an INT32
or INT64 scalar alongside registers. Its zero-based, unit-step `scf.for`
retains the signed state's width in `iter_args`. Only the induction variable
and bounds use `index`. For example, `reg.compares` consumes the signed
`si32` view of an `i32` remainder even when it drops below zero.

A scalar BOOL predicate lowers to `scf.if` within the same `pto.vecscope`.
This also handles the branch left after folding a single iteration. Arms
can access existing UB captures and yield scalar, VecReg or MaskReg values.
A Tile result must alias the same captured UB view on both paths. A skipped
store leaves its destination unchanged. Tensor joins and Tile or Tensor loop
carries are unsupported. Scopes containing a
squeeze-store stream cannot contain runtime branches.

## Required hardware loops

A5 PTO codegen accepts canonical `pl.hardware_loop(stop)` inside `pl.reg_scope()`
with nesting up to four levels. Required loops can carry VecReg and MaskReg
values across iterations. Scalar, Tile and Tensor carries remain unsupported.
`start` is zero and `step` is one. Integer stops may be static or dynamic. The scalar capture ABI supports signed
and unsigned 8-, 16-, 32-, and 64-bit integers and index values. The verifier
rejects a nonempty loop when the computed stop exceeds 65535. Static evaluation accounts for the result dtype when it can prove the value,
including narrow unsigned wraparound. Unproven bounds pass through; callers must keep counts
and memory accesses within their valid ranges.
Required loops reject runtime branches. All VF helpers reject `while`.

Scalar integer powers with nonnegative constant exponents, such as `n ** 2`,
lower to scalar multiplications without adding loops. Dynamic or negative
exponents are currently unsupported by the scalar PTO emitter; this is an
operator limitation rather than a hardware-loop range requirement.

Codegen preserves these loops as `scf.for` with `index` induction variables inside
`pto.vecscope`. A runtime `i32` stop is captured as a scalar parameter and converted
with `arith.index_cast`. Qualification and regression testing stop at the generated
PTO boundary. PyPTO adds no hardware-loop marker, LLVM counter rewrite, memory
barrier insertion or post-link instruction checker. PTOAS owns subsequent lowering,
synchronization and optimization.

## Run the complete examples

Build PyPTO and its pinned runtime in the current checkout, select PTOAS v0.85
or newer, and configure the matching CANN/Bisheng toolchain. Keep runtime pin
checking enabled. Reserve an idle A5 device before running either command:

```bash
python examples/a5/07_vf_emitc_vpto.py \
  --device "$DEVICE_ID" --timeout 600 --output build/vf-add-example
python examples/a5/08_vf_adapter_ub_overlap.py \
  --device "$DEVICE_ID" --timeout 900 --output build/vf-overlap-example
```

Output directories must be new. The parent process bounds compilation,
device initialization, execution and teardown. Both examples retain actual
compiler outputs, command logs and a machine-readable result. Their recording
hooks observe the production compiler; they do not substitute code bytes.

The add example checks `n = 0, 1, 63, 64, 65, 127, 128, 1023, 1024`, a
32-element Tensor offset, guards and changed inputs. It reuses a persistent
Worker through cold compilation, a cache hit, a helper edit that changes add
to subtract, and artifact relocation after removing the original directory.

The overlap example loads a 640-element Tensor slice, constructs overlapping
views and saves snapshots before and after masked writes. It checks both
caller transfer dependencies and VF-internal WR/RW/WW ordering, including
prefix/suffix masks and unchanged sentinels.

## Focused validation

Unit tests cover bundle interfaces, view origins, rejection cases, ELF checks,
helper-aware caching and artifact paths. Hardware tests under
`tests/st/runtime/vpto/` require explicit opt-in, a reserved device ID and a
timeout. Run them serially:

```bash
PYPTO_RUN_VPTO_ONBOARD=1 PYPTO_VPTO_DEVICE_ID="$DEVICE_ID" \
PYPTO_VPTO_TIMEOUT=900 python -m pytest \
  tests/st/runtime/vpto --platform=a5 -k persistent -v
```

The `st-a5-onboard` job runs onboard and persistent VPTO cases alongside operator tests with
four device workers. Cases that require process isolation run separately.
VF tests keep their own persistent Worker lifecycle and per-card diagnostics.
The suite checks the selected device model through ACL in a bounded child
process; it does not require `torch_npu`. Acceptance workers explicitly pass
their source checkout to `check_runtime_pin(checkout_root=...)`, so wheel-based
CI installs still compare the extension stamp, runtime HEAD and checkout gitlink.
Unknown revisions and mismatches fail acceptance. Each test invocation gets a fresh
output directory, and each child process has an execution timeout.
The source/cache relocation probes also preserve each direct invocation under
a fresh `run-*` directory, with `build-result.json` pointing to the latest run. Other platforms
deselect these A5-only tests. The `vf-a5-results` CI artifact retains JUnit
results, device information, command logs and compiler artifacts even on failure.

Compiler-only checks, standalone ACL launches and persistent Worker execution
are separate evidence. A successful simulator or ACL launch does not establish
that the production `.text` was accepted and scheduled by the Worker. Record
the exact toolchain, runtime pin, device, command and logs for each run.
