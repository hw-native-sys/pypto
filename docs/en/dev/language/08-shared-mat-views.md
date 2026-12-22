# RFC 4023 shared L1 Tile views and acceptance tests

[RFC #4023](https://github.com/hw-native-sys/pypto/issues/4023)
covers an explicit AIC and two AIV lanes within one A5 MIX task. Cross-task reuse is separate.

## Select storage with `pl.Ptr`

In a DSL body a **direct assignment annotated with `pl.Ptr`** selects the existing Ptr type.
Unannotated calls keep the INT32 FIFO result. Both paths use the same functions, parameters
and short names. This needs no new type, `memory_space` argument or BufferIR alias mechanism.
`InitMemRef` records relative byte ranges. Compiler checks cover PYPTO and DSA_RP.
Device acceptance is listed separately.

### W13 migration

```python
# AIC
weights: pl.Ptr = pl.system.reserve_buffer(name="weights", size=327680)
w = pl.tile.from_buffer(weights, [128, 2560], pl.FP8E4M3FN)
results = pl.system.import_peer_buffer(name="results", peer_func="vector")
pl.system.aic_initialize_pipe(results, dir_mask=1, slot_size=16384, slot_num=2, id=1)

# AIV
peer: pl.Ptr = pl.system.import_peer_buffer(name="weights", peer_func="cube")
dst = pl.tile.from_buffer(peer, [128, 1280], pl.BF16)
ring = pl.system.reserve_buffer(name="results", size=32768)
pl.system.aiv_initialize_pipe(ring, dir_mask=1, slot_size=16384, slot_num=2, id=1)
```

Only the two weight definitions need `: pl.Ptr`. Both endpoints address the same 327680
bytes. The example shows one result FIFO. Keep all FIFO parameters, the second draft pipe,
READY/FREE events, unpack and compute unchanged. A binding reads no payload, initializes no
bytes, performs no conversion and inserts no synchronization.

### DSL contract

| Assignment or use | Required behavior |
| --- | --- |
| `x = pl.system.reserve_buffer(...)` or `x: pl.Scalar[pl.INT32] = ...` | Preserve `ScalarType(INT32)`. The same rule applies to import, short names and existing FIFO calls. |
| `x: pl.Ptr = pl.system.reserve_buffer(...)` | Return `PtrType`. In this release the owner is an A5 AIC with Mat storage. |
| `x: pl.Ptr = pl.system.import_peer_buffer(...)` | Return `PtrType`. An AIV imports the AIC reservation in the same Group. Derive space and capacity from the owner. |
| `alias = x` or `alias: pl.Ptr = x` for a Ptr | Retain the same root. Reassigning a name does not carry the annotation to a later call. |
| `x: pl.Ptr = scalar` or annotating a cast | Reject conversion. Only the two recognized direct calls select a Ptr. An existing Ptr alias needs no conversion. |
| Other incompatible result annotation | Diagnose at the annotated source line. A dtype other than INT32 cannot select a FIFO handle. |
| Nested call such as `from_buffer(reserve_buffer(...), ...)` | The inner call defaults to Scalar. Suggest binding it to a named `pl.Ptr` first. Never infer the source type by looking ahead to users. |
| Ordinary Python execution outside DSL parsing | The wrappers still return Scalar. A Python variable annotation alone does not alter runtime execution. |

The signature is `pl.tile.from_buffer(buffer: Ptr, shape: Sequence[int], dtype: DataType, *, byte_offset: IntLike = 0) -> Tile`.
The origin fixes Mat placement. Omit the prototype's `target_memory` when migrating.
The first version accepts static positive rank-two shapes consisting of whole NZ fractals.
Reject unrelated Ptr producers such as ordinary allocations, Scalar handles, literals and
unknown roots. Prevent Ptr use in FIFO initialization, integer arithmetic and the legacy
FIFO `.base` shortcut. A different reservation can still supply a FIFO in the same Group.

### Shared storage and offsets

```python
buf: pl.Ptr = pl.system.reserve_buffer(name="weights", size=8192)
alias = buf
a = pl.tile.from_buffer(buf, [64, 64], pl.FP16)
b = pl.tile.from_buffer(alias, [64, 128], pl.FP8E4M3FN)
c = pl.tile.from_buffer(buf, [64, 32], pl.FP16)
d = pl.tile.from_buffer(buf, [64, 32], pl.FP16, byte_offset=4096)
e = pl.tile.from_buffer(alias, [64, 32], pl.FP16, byte_offset=4096 - 2048)
```

| View | Byte range relative to buf | Local MemRef |
| --- | --- | --- |
| a, b | [0, 8192) | Same full MemRef, independent TileTypes |
| c | [0, 4096) | Same base, shorter extent |
| d | [4096, 8192) | Same base, different offset |
| e | [2048, 6144) | Same base, overlaps c and d |

All five satisfy `SameAllocation` in one function. `MayAlias(c, d)` is false. A common
base alone cannot justify replacing c with d at a branch join. Check descriptor compatibility,
start address and extent. If a join or loop carry has no unique supported window, diagnose it
instead of silently selecting a branch or allocating unrelated storage.

Use integer addition and subtraction in `byte_offset`. Keep the Ptr unchanged. First support
literals and expressions that fold to integers, including specialized constants. Check signed
arithmetic before narrowing and reject overflow, non-integer values and unproved dynamic offsets.
Require aligned base and effective address, compatible NZ orientation and physical row count,
and `view_bytes <= capacity` followed by `0 <= offset <= capacity - view_bytes`.
Compute physical byte counts with checked storage helpers. Each view fits independently.
The data hazard depends on the bytes actually accessed. Order intersecting accesses with at least
one write. Explicit cross-core events remain the author's responsibility.

## Implementation design

### 1. Select the result at the assignment

- In `python/pypto/language/parser/ast_parser.py`, `_ptr_marker` distinguishes `pl.Ptr`
  from `pl.MemRefType`. `_parse_ptr_assignment` retains printed allocation and distributed
  handle parsing. Only direct calls can select a Ptr result.
- In `python/pypto/language/parser/op_parser.py`, `parse_ptr_reservation` handles
  `pl.system.*` and `pl.*` alike. Bind the public signature and defaults before building
  a single typed call. Nested arguments use ordinary parsing. Preserve the span and
  attributes. The variable and call types agree. Ptr bypasses FIFO `track_buffer_meta`.
- JIT specialization preserves annotations and remaps peer names. Inline helpers can
  consume Ptr values traceable to a reservation after inlining. The device ABI is unchanged.

### 2. Python type checking

Keep the Python bodies in `python/pypto/language/op/system_ops.py` returning
Scalar outside the parser. Use type-checking-only signatures for DSL examples, with the
existing bodies in the runtime branch. A constrained Python type variable adds no IR type.

```python
if TYPE_CHECKING:
    from typing_extensions import TypeVar

    _Result = TypeVar("_Result", Scalar, Ptr, default=Scalar)

    def reserve_buffer(*, name: str, size: int, base: int = AUTO, span: Span | None = None) -> _Result: ...
    def import_peer_buffer(*, name: str, peer_func: str = "", span: Span | None = None) -> _Result: ...
```

A standalone Pyright 1.1.407 probe with assignment checks enabled inferred Ptr for both
annotated producers and Scalar for the default and explicit FIFO cases. The previous
Scalar-only signatures raised two assignment errors. The test profile in `pyproject.toml`
disables that diagnostic, so run a strict fixture separately. Verify short re-exports too.
Contextual inference also accepts some nested expressions, and pipe operands have a broad
unwrap protocol. Enforce both restrictions in the compiler even when Pyright accepts the code.
Keep the typing-only import out of runtime initialization. No return-only `@overload` or global
diagnostic suppression is needed.

### 3. Preserve the choice in IR

Keep both existing operation names. Add an optional internal boolean kwarg `as_ptr` to their
schemas in `src/ir/op/sync_ops/cross_core.cpp`. The parser sets
it only for Ptr results. An absent key
preserves the legacy type and exact legacy kwargs. Reject the keyword in public DSL calls.
Deduce the result from this field whenever the registry rebuilds a call.

```cpp
// In the type deduction function shared by both reservation ops.
if (GetKwargOr<bool>(kwargs, "as_ptr", false)) return GetPtrType();
return std::make_shared<ScalarType>(DataType::INT32);
```

Example IR

```text
# Functional IR, before InitMemRef
%buf: Ptr = system.reserve_buffer {name="weights", size=8192, base=-1, as_ptr=true}
%d: Tile = tile.bind_reserved_mat(%buf, (64, 32), 4096) {dtype=FP16}
%ring: i32 = system.import_peer_buffer {name="results", peer_func="vector"}
```

- `python/pypto/language/op/_tile_memory.py` and `python/pypto/ir/op/_tile_memory.py`
  validate the source and normalize an omitted offset to zero. In
  `src/ir/op/tile_ops/cross_core.cpp`, the new binding takes a Ptr, shape tuple and
  integer offset, with dtype in kwargs. Keep the two-operand i32 form only for previously
  generated internal IR at offset zero. Do not expose it through the new DSL.
- Update `src/ir/transforms/expand_mixed_kernel/resident_mat.cpp` to request Ptr
  producers and the three-operand form. Keep FIFO defaults in
  `src/ir/transforms/utils/cross_core_pipe.cpp`. Check result type, internal flag
  and producer/consumer agreement on reconstructed IR as well as source input.
- `src/ir/transforms/python_printer_stmt.cpp` normally suppresses annotations in concise
  mode. Always print `: pl.Ptr` for these definitions, including concise output.
  In `python_printer_expr.cpp`, hide the internal selector on public calls and preserve
  recorded binding operands in dumps. Verify binary serialization, cloning and text
  round trips. A lost annotation would silently restore Scalar semantics.

### 4. Resolve reservations and materialize views

1. Keep `system.import_peer_buffer` visible to the peer rewriter in
   `src/ir/transforms/expand_mixed_kernel/group_abi.cpp`. Resolve the specialized Group,
   owner and name in `src/ir/transforms/utils/reserved_mat.cpp`. Check unconditional
   exported reservations, dominance, direct aliases and unique ownership even with optional
   verification disabled. A Ptr import must resolve to a Ptr owner. Count a declaration
   once across views. Keep FIFO coverage checks separate.
2. At `InitMemRef` (`src/ir/transforms/init_memref.cpp`), build one full
   MemRef per local root using its declared capacity. Owner and importer use separate
   local Ptr variables linked by the Group reservation. Repeated imports share a local
   root and emit a single PTO import per peer and name. The first import must dominate
   later imports. Place it before a branch if both arms need the same reservation. Cross-function identity comes from the Group mapping, never pointer equality.
   Use `MakeAliasingMemRef` in `include/pypto/ir/transforms/utils/memref_utils.h`.
   Reuse exact windows by root, offset and extent. Preserve the descriptor on each Tile.
   Derive external ownership from the defining op. Skip allocation insertion for these
   roots and retain them through writeback, branches and loop carries.
3. `ResolveReserveBufferBases` in `include/pypto/ir/transforms/utils/reserve_buffer_utils.h`
   already sees the owner op. Keep its overlap and capacity calculation authoritative.
   Exclude external MemRefs from private packing, lifetime reuse and address rewriting in
   `src/ir/transforms/memory_reuse/lifetime_analysis.cpp` and `allocate_memory_addr_pass.cpp`,
   including DSA_RP and placement verification. The owner pays once, imports pay zero.
   Private Mat storage stays outside the reserved range. Reject PTOAS-managed placement.
4. `src/backend/ascend/pto_ops_crosscore.cpp` keeps the native i32 reserve/import
   result. Bind the Ptr to that SSA address, zero-extend to i64 and add the **relative**
   offset once. A derived view uses the accumulated relative offset. A zero offset needs
   no add. Example for d with an explicit owner base of 8192, effective address 12288

```text
%root = pto.reserve_buffer {name = "weights", size = 8192, location = #pto.address_space<mat>, auto = false, base = 8192} -> i32
%wide = arith.extui %root : i32 to i64
%delta = arith.constant 4096 : i64
%addr = arith.addi %wide, %delta : i64
%d = pto.alloc_tile addr = %addr ...
```

## Compiler acceptance

### Executable parser check

Run this with the current worktree build. This is a pre-pass parser test, so the import
fixture intentionally has no Group. Check assignment and call types independently, then
round-trip. All twelve cases pass, including the eight existing FIFO cases.

```python
import pypto.language as pl
from pypto import ir

mismatches = []
for ns in ("pl.system", "pl"):
    for kind, call in (
        ("AIC", 'reserve_buffer(name="weights", size=8192)'),
        ("AIV", 'import_peer_buffer(name="weights", peer_func="cube")'),
    ):
        for suffix in ("", ": pl.Scalar[pl.INT32]", ": pl.Ptr"):
            program = pl.parse_program(f"""
@pl.program
class Probe:
    @pl.function(type=pl.FunctionType.{kind})
    def kernel(self):
        buf{suffix} = {ns}.{call}
""")
            stmt = program.get_function("kernel").body
            assert isinstance(stmt, ir.AssignStmt)
            expected = ir.PtrType if suffix == ": pl.Ptr" else ir.ScalarType
            for ty in (stmt.value.type, stmt.var.type):
                if not isinstance(ty, expected):
                    mismatches.append((ns, kind, suffix))
                    break
                if isinstance(ty, ir.ScalarType):
                    assert ty.dtype == pl.INT32
            ir.assert_structural_equal(program, pl.parse_program(str(program)))
assert not mismatches, mismatches
```

### Ordered test and delivery plan

| ID | Location and input | Pass criterion |
| --- | --- | --- |
| P1 | `tests/ut/language/parser/test_system_ops.py`, `tests/ut/ir/test_cross_core_ops.py` and `tests/ut/codegen/test_pto_codegen_cross_core.py` | Run the matrix and existing FIFO baseline. Keep defaults, short names, explicit Scalar, initializer arguments and native i32 results. |
| P2 | `tests/ut/ir/transforms/test_reserved_mat_views.py`, typed declarations and strict Pyright fixture | Preserve Ptr through specialization, inlining, peer renaming, concise and full printing and binary round trips. Reject nested sources, mismatched annotations, Scalar-to-Ptr casts, unrelated Ptr, Ptr in FIFO and mixed owner/import kinds. |
| P3 | `tests/ut/ir/transforms/test_reserved_mat_views.py`, a–e, repeated imports, two Groups, branch and loop joins | Verify actual MemRef identities, relative byte ranges and overlap. Keep adjacent reservations separate. Reject missing or conditional exported owners. |
| P4 | Same suite, 4096-byte view over 8192 bytes | Accept 0, 4096 and folded 4096 − 2048. Reject −32, 1, 4128, overflow, dynamic offsets and incompatible layouts. Check diagnostics with verification disabled. |
| P5 | `tests/ut/codegen/test_resident_mat_codegen.py`, owner base 8192, offset 4096, two imports, private Mat and result FIFO | Both endpoints use 12288. One reservation, no extra weight `tile.alloc`, no overlap with private Mat. Preserve cross-view synchronization. |
| P6 | Same suite and `tests/ut/codegen/test_w13_shared_l1_contract.py` | Migrate weight bindings only. Compare the six reachable mode/width pairs × two planners × two scratch sizes through PTOAS. Keep result id/split, pitch, transfer counts and event order. |

P5 emits one PTO import for the two AIV imports. PYPTO and DSA_RP both produce address
12288 on each endpoint. All 24 P6 combinations passed PTOAS and generated code checks.
The W13 fixture uses a synthetic NZ source in place of unpacking and quantization.
Numerical parity and performance remain device checks under D1–D3.

## Prototype review notes

| Priority | Evidence and gap | Decision |
| --- | --- | --- |
| P0 | The [upstream verifier](https://github.com/hw-native-sys/pypto/blob/228fa15b7934fb117bdceadc508724afe4abf318/src/ir/verifier/mixed_kernel_expanded_verifier.cpp#L224-L302) counts bindings. [#3948](https://github.com/hw-native-sys/pypto/pull/3948/files) deduplicates identical SSA addresses. Provenance still needs verification. | Resolve one reservation by group, owner and name. Follow direct SSA aliases and check capacity, layout, alignment and dominance per view. Diagnose invalid bindings even with optional verification off. |
| P0 | [InitMemRef](https://github.com/hw-native-sys/pypto/blob/228fa15b7934fb117bdceadc508724afe4abf318/src/ir/transforms/init_memref.cpp#L88-L113) uses the binding result as the borrowed root. Distinct roots can share an address. Address equality alone cannot establish ordering. | Track allocation, physical region and descriptor separately. Retain type and addressing through joins, checking view compatibility. Preserve RAW, WAR and WAW dependencies across views. |
| P0 | [A5 events](https://github.com/hw-native-sys/pypto/blob/228fa15b7934fb117bdceadc508724afe4abf318/docs/en/dev/ir/12-intra-block-sync.md#L35-L63) share resources with TPipe. Logical pipe IDs cannot identify the final interval. | Authors pair READY/FREE. Diagnose known conflicts and inspect resolved PTOAS flag_base, AIV1 aliases and startup events. Authors own dynamic ordering. Preserve lane independence. |

## Acceptance cases

Use the [original W13](https://github.com/hw-native-sys/pypto-lib/blob/cccaa2237282ad554d481c7cbe62668d7dcfeb5c/models/deepseek_v4_1_flash_lowlat/routed_expert.py#L254-L565)
and its [AIV writes and drain](https://github.com/hw-native-sys/pypto-lib/blob/cccaa2237282ad554d481c7cbe62668d7dcfeb5c/models/deepseek_v4_1_flash_lowlat/routed_expert.py#L669-L1251).
The [configuration](https://github.com/hw-native-sys/pypto-lib/blob/cccaa2237282ad554d481c7cbe62668d7dcfeb5c/models/deepseek_v4_1_flash_lowlat/config.py#L188) sets D=5120.
N=64 uses result pipe 2 with split=0. Other widths use pipe 1 with split=2. Draft initializes both pipes.

| Mode | used | Panel widths per expert in order | Logical result pushes across all jobs (pipe 1, pipe 2) |
| --- | --- | --- | --- |
| Regular and draft | 4 | 4 × 320, 4 × 256 | 96, 0 |
| Regular | 1 | 9 × 256 | 18, 0 |
| Draft | 1 | 4 × 128, 28 × 64 | 8, 56 |
| Draft | 0 | No jobs | 0, 0 |

### H · Host reference tests available before implementation

`tests/ut/codegen/test_w13_shared_l1_contract.py` checks the reference vectors, byte mapping and ordering oracle.
It runs independently of PyPTO. Compiler and device acceptance require C and D below.

```bash
source .claude/skills/testing/load-env.sh
python -m pytest --confcutdir=tests/ut/codegen tests/ut/codegen/test_w13_shared_l1_contract.py -n "$PYPTO_TEST_JOBS" -q
```

| ID | Inputs | Expected outcome |
| --- | --- | --- |
| H1 | Four widths, two lanes, two banks, two packets, repeatable bytes per slot and generation | AIV [128,1280] BF16 writes and AIC [128,2560] FP8 reads match byte for byte. Narrow-panel gaps stay intact. Pitch is 40 KiB, 160 BF16 or 320 FP8 columns. Packing by active width corrupts the gap and payload. |
| H2 | D=5120, Gate first and Up first, wraparound | Ten rounds per lane and bank. No initial FREE wait, nine reuse waits and one drain. Publish after two writes, wait before first read, release after four reads. Each panel has 80 writes, 160 reads, 40 READY pairs and 40 FREE pairs. |
| H3 | Mutate valid sequences and illustrative FIFO flag ranges | Catch premature publication or release, omitted waits, wrong lane, missing drain and event collisions. |
| H4 | All modes in the table above | Cover 2304 columns per active expert. Count main and tail Gate/Up pushes separately for N=320. |

### C · Compiler tests

`tests/ut/ir/transforms/test_reserved_mat_views.py` checks provenance, capacity, scope and control flow.
`tests/ut/codegen/test_resident_mat_codegen.py` reproduces W13 weight transport with a synthetic NZ
source, simplified arithmetic and result consumption. It compiles a panel for each reachable mode and width, including both 320-column result windows, and checks
addresses, access order and events in PTO and PTOAS C++. Unpacking, quantization, routing
and full model execution remain part of device validation.

`ExpandMixedKernel` checks handles after Group specialization. Multiple bindings count once per
declaration. Identically named reservations in different groups stay independent.
After PTOAS the backend checks static IR events against recognizable EmitC TPipe declarations
for both lanes. Skipping PTOAS leaves the final intervals unresolved. The compiler does not
prove dynamic event IDs, per-iteration pairing or disjoint concurrent accesses.

| ID | Inputs | Expected outcome |
| --- | --- | --- |
| C1 | a, b, c above, a direct SSA alias and two independent groups using the same reservation name | One reservation per group, three views sharing a base, types preserved, groups independent. Verify print/parse, inlining, branches and loops. |
| C2 | Literal address, handle arithmetic, missing dominance, wrong peer, cross-group access, duplicate owner declaration, missing reserve, FIFO sharing | Reject each at binding or declaration. Include two miswired handles with matching counts. |
| C3 | 8192-byte view on 8191 bytes, misaligned base, dynamic or zero extent, partial fractal, incompatible equal-size layout, Vec | Reject each. Accept exact 8192-byte fit. |
| C4 | Write A, read B, write B, read A. Include a write consumed solely through an alias. | Retain writes through optimization and check read and overwrite order. Preserve distinct descriptors. Keep adjacent independent reservations separate. |
| C5 | Original group with PYPTO and DSA_RP, with and without 32 KiB private AIC Mat scratch | One 327680-byte weight reservation, peer imports owner, equal final addresses, no scratch overlap. No binding-induced transfers, handshake, full barrier or GM staging. Diagnose the PTOAS memory planner. |
| C6 | Regular and draft after PTOAS, plus a conflicting interval | Final TPipe intervals avoid local 4–7, startup 14 and Cube +16 aliases. Catch static collisions. PTO emission alone cannot establish this. |

### D · A5 device acceptance

| ID | Inputs | Expected outcome |
| --- | --- | --- |
| D1 | Same weights, activations, scales, routing and compiler settings on #3948 and candidate. Change only bindings and capability detection. Exercise every reachable regular and draft width. | Bitwise parity of Gate, Up and final outputs. Record branch hits and result FIFO traffic. |
| D2 | Consecutive panels per width, delay each lane in turn, repeat C5 scratch perturbation | No timeout, stale packets or residual panel state. Early Gate can start extraction and recycle after its fourth read. Early Up respects the original Cube Gate-first consumption order. |
| D3 | Alternate both versions on one device with fixed warmup, samples and clock settings | Save PTO, final flag_base, event counts, GM traffic, barriers, stalls, kernel and end-to-end latency distributions. Compare with baseline noise. Performance threshold pending agreement. |

#### W13 projection regression

Run `tests/st/runtime/cross_core/test_w13_shared_mat.py` on A5 with
BufferIR disabled (`enable_buffer_ir=False`). The fixture compares the FP32 bit patterns
of both Gate and Up with independent PyTorch products before SwiGLU. Signed E2M1
weights, integer activations and unit MX scales keep every partial sum exact.
Each lane unpacks 40 packets and cycles through both banks ten times.

| Cases | What the device exercises |
| --- | --- |
| Regular N=256, 320 and draft N=64, 128, 256, 320 | The 320 KiB ring, Scalar result FIFO, unsplit draft N=64 and both N=320 windows |
| Regular N=320 with each AIV delayed in turn | Add 32 KiB of private Mat and move both shared views to byte offset 4096 |
| Regular N=320 with split views | One import supplies two BF16 views at byte offsets 4096 and 167936. Each covers 160 KiB. The Cube reads both through one FP8 view at 4096. |

The two AIV descriptors carry disjoint ranges across loop iterations. Carrying
a full view and an overlapping subview as independent loop values fails the
memory reuse check. In the test, a vector operation consumes the FIFO tile
before `tfree_to_aic`. This keeps the GM store independent of slot reuse when
the N=320 tail arrives. The model performs a BF16 conversion at this point.

On Ascend 950DT, the six mode/width cases and both delayed-lane cases matched
all 63,488 FP32 values bit for bit. The separate split-view case passed compilation
and address checks. Device verification for that case is pending.

For an additional compile check, the original W13 groups used 2 and 4 active
experts in regular mode and 1 and 4 in draft mode. In all four pairs, AIC and
AIV ELF `.text` sections matched between the Ptr binding and the retained
two-operand Scalar IR binding in this compiler. This check leaves the independent
#3948 build comparison, quantized output parity and D3 measurements open.
