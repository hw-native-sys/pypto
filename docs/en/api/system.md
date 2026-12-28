# `pl.system`

Synchronization, cache and cross-core primitives. Most operations enqueue work or signal a peer.
Tile pops return a local Tile. GM entry allocation and pop return a Tensor view of the current slot.

Use `pl.system.barrier(pipe=...)` with any `pl.PipeType` member for a pipeline
barrier. A barrier is pipe-scoped: it drains whatever was issued on that pipe,
so the pipe a transfer rides decides which barrier orders it — `MTE2` the
GM → UB/L1 loads, `MTE3` the UB → GM stores and the A5 UB → L1 route, `MTE1` the
L1 → L0A/L0B operand feed, and `FIX` the L0C writeback. `ALL` covers all
pipelines on the current core; cross-core arrival uses `pl.system.syncall(...)`.
The old `bar_v()`, `bar_m()`, and `bar_all()` APIs have been removed.
Directional event handoffs still use a separate
`set_flag` / `wait_flag` pair; see [pipeline ordering](../user/language/04-scopes.md#cross-lane-ordering-is-yours-too).

## AIC and AIV communication (A5)

In a mixed kernel, Cube (AIC) and Vector (AIV) exchange tiles through an
on-chip FIFO. Prefix the calls below with `pl.system.`. The consumer releases
the slot after its last use so the producer can reuse it.

| Path | Producer sends | Consumer receives | Consumer releases |
| ---- | -------------- | ----------------- | ----------------- |
| UB → L1, Vec → Mat | `tpush_to_aic` | `tpop_from_aiv` | `tfree_to_aiv` |
| L0C → UB, Acc → Vec | `tpush_to_aiv` | `tpop_from_aic` | `tfree_to_aic` |

### Pairing events between AIC and one AIV

`set_intra_block(event_id, pipe=..., core_type=...)` signals completion on
the producer pipe. `wait_intra_block` waits on the consumer pipe. Events
signal readiness. The peers agree on data addresses separately.
For example, AIC sends a request on MTE1. The selected AIV waits on MTE2 and acknowledges
after the MTE3 store completes.

| Selected AIV | Request ID (AIC sends → AIV waits) | Reply ID (AIV sends → AIC waits) |
| ------------ | ---------------------------------- | -------------------------------- |
| AIV0 | 4 → 4 | 5 → 5 |
| AIV1 | 20 → 4 | 5 → 21 |

The example adds 16 to AIV1's local IDs on the AIC side. When sharing a
block with a FIFO, reserve manual event IDs outside the FIFO's allocation.
For multiple pipes reusing a slot on one core, see buffer tokens below.

## A5 SSBUF control FIFOs

Use `pl.system` in explicit AIC and AIV functions to exchange a `UINT32`
without a GM control tensor. This requires PTOAS with `pto.initialize_ctrl_pipe`
and PTO-ISA with `CtrlPipeConfig`. Both endpoints must use the same static settings.

```python
# In both the AIC and the AIV function, before the message loop
pl.system.initialize_ctrl_pipe(
    dir_mask=4, slot_num=2, flag_base=0, ssbuf_base=256, aiv_mask=3, merge="or"
)
pl.system.initialize_ctrl_pipe(dir_mask=8, slot_num=2, flag_base=2, ssbuf_base=272, id=1)

# AIV
pl.system.ctrl_push(local_vote)  # pl.Scalar[pl.UINT32]
decision = pl.system.ctrl_pop(id=1)
pl.system.ctrl_free(id=1)

# AIC
vote = pl.system.ctrl_pop()
pl.system.ctrl_push(vote, id=1)
pl.system.ctrl_free()
```

Direction 4 sends AIV votes to the AIC. Select AIV0, AIV1 or both with
`aiv_mask` 1, 2 or 3. Use `merge="none"` for a single raw word, or `"or"`
and `"and"` for nonzero predicates. Direction 8 broadcasts the raw AIC word
with `merge="none"`. An inactive AIV reads zero.

Reserve two events from `flag_base` and a 4-byte aligned SSBUF byte range.
Each slot occupies 8 bytes for two V2C producers and 4 bytes otherwise.
Keep the range clear of runtime allocations. Pair each push with a pop and
a free on every participating reader. Skip the same messages on both sides.

## A5 manual buffer tokens

Use `pl.system.get_buf(buf_id, pipe=...)` before accessing a reusable slot and
`pl.system.rls_buf(buf_id, pipe=...)` after the access. A token orders work
across pipelines on the same core. The DSL emits mode 0 for both calls.

| Core | Supported `pl.PipeType` values |
| ---- | ------------------------------ |
| AIC | `M`, `FIX`, `MTE1`, `MTE2` |
| AIV | `V`, `MTE2`, `MTE3` |

The ID can be a static integer in `[0, 31]` or a dynamic `pl.INDEX` scalar
whose value the author keeps in that range. Assign one ID per independently
reused slot. Pair every acquire with a release on the same pipe and ID along
each executed path. Release the ID before acquiring it again on any pipe.
For example, an AIC kernel can bracket an L0C write on M with one pair and
the subsequent read on FIX with a second pair using the same ID.

A mode-0 acquire blocks its pipe until earlier releases of that ID complete.
A release waits for preceding work on its own pipe. Consecutive pairs on the
same pipe and ID can still require a pipe barrier for dependencies within the
pipe. CANN mode 1 has a nonblocking acquire and adds a same-ID dependency to
release. The PyPTO API exposes mode 0 only. Hardware validation of mode 1 and
framework-managed Mutex ID allocation remain outside this contract.
[CANN acquire](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/C-API/sync/asc_lock.md) ·
[CANN release](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/C-API/sync/asc_unlock.md)

MTE2 belongs to both cores. Use a typed AIC or AIV function to select its
owner. Inside a mixed `pl.Level.CORE_GROUP` scope of a `@pl.jit` or plain
`@pl.function`, place an AIV-owned pair in `pl.split_aiv`. Outside that region,
an MTE2 pair in the mixed scope has ambiguous ownership. Use
`pl.range` for manual loops. The scheduler rejects tokens inside
`pl.pipeline`. PTOAS 0.79 lacks a buffer-token endpoint for `PIPE_S`.

With PTOAS 0.79, PTO-ISA `01439aa7` and CANN 9.3, six A5 device cases
matched their reference exactly over 12 frames each. Each sequence below
ran with a fixed slot and with two alternating slots. The earlier M/FIX
tests used PTOAS 0.79 and the earlier AIV tests used a companion 0.74 build.
[Device tests](../../../tests/st/runtime/ops/test_a5_buffer_tokens.py) ·
[Earlier AIC results](https://github.com/hw-native-sys/pypto/pull/3661) ·
[Earlier AIV results](https://github.com/hw-native-sys/pypto/pull/3436)

| A5 device case | Evidence in the generated kernel |
| -------------- | -------------------------------- |
| AIC L0C reuse | M writes and FIX drains the accumulator with mode-0 tokens and automatic events enabled. |
| AIC L1 staging and L0C reuse | Manual tokens order the MTE2 → MTE1 → M → FIX handoffs. Explicit flags cover prologue and tail only. |
| AIV UB reuse | Manual tokens order MTE2 → V → MTE3. One explicit MTE3 → S event drains the final store. In the alternating case, input IDs 0/1 and output IDs 2/3 follow separate pairs of physical UB slots. |

## GM FIFO entries

Use `tpush_to_*` and `tpop_from_*` to transfer tiles. With the `gm_entry` APIs, the producer
writes the GM slot with `tile.store` and then publishes it. The consumer pops a view and chooses
where to load the data with `tile.load` or `tile.gather_row`.

Pass the same contiguous 2D tensor in ND layout as `gm_slot_tensor` to both peer initializers.
The ring and its entries must have the same dtype. Their shapes may differ because the ring
holds multiple slots. Each direction uses its own pipe ID and ring. The ring needs at least
`slot_size * slot_num` bytes of static storage.
Both peers must agree on `slot_size` and the effective `slot_num` (8 by default for a one-way pipe).
Initialize each pipe once, outside loops, on every path that reaches a transfer.
The producer marks the ring as read-write at task submission. To reuse it in another launch, declare
the ring parameter as `pl.InOut[...]` in each function that returns it. Pass the returned ring to
the next launch so the runtime orders the two tasks.
Use separate ring storage for core groups that execute concurrently. Only the payload tiles consume
on-chip storage. The FIFO slots are in GM.

For a BF16 V2C transfer, two physical AIV lanes each write 16 rows. The AIC pops all 32 rows
and loads them into its existing `[128, 512]` Mat tile. The following statements belong in the
respective kernels. The initialization runs once per peer and the transfer runs once per chunk.

```python
# AIV producer
pl.aiv_initialize_pipe(gm_slot_tensor=slots, dir_mask=2, slot_size=32768, slot_num=2, id=2)
entry = pl.talloc_gm_entry_to_aic(shape=[16, 512], dtype=pl.BF16, split=1, id=2)
pl.tile.store(lane_tile, [0, 0], entry)
pl.tpush_gm_entry_to_aic(entry, split=1, id=2)

# AIC consumer
pl.aic_initialize_pipe(gm_slot_tensor=slots, dir_mask=2, slot_size=32768, slot_num=2, id=2)
entry = pl.tpop_gm_entry_from_aiv(shape=[32, 512], dtype=pl.BF16, split=1, id=2)
assembled = pl.tile.gather_row(assembled, entry, [chunk * 32, 0], [0, 0], [32, 512])
pl.tfree_gm_entry_to_aiv(entry)
```

Use the same dtype, split and pipe ID on both peers. Entry shapes are static 2D shapes local to
the calling core. With row split 1, each AIV supplies half the AIC row count and the same column count.
Keep loads and stores at that lane-local shape. For C2V, use `dir_mask=1`,
`talloc_gm_entry_to_aiv`, `tpush_gm_entry_to_aiv`, `tpop_gm_entry_from_aic` and `tfree_gm_entry_to_aic`.
Finish all stores before publishing and all reads before releasing a slot. Access the descriptor using a tile load,
store or `gather_row(..., transpose=False)`. A transposed gather requires a GM tensor with a raw base
pointer. Scalar pointer access and column-split GM entries require further backend support.
A5 V2C requires row split 1 because the pinned A5 TALLOC applies a lane offset for split 0.
See the [transport matrix](../reference/pto-isa/01-tpush_tpop.md#a5-support-and-evidence) and the
[two-direction example](../../../tests/st/runtime/cross_core/test_global_fifo_entries.py).

## Explicit AIV lane

`tpush_to_aic` and `tpop_from_aic` accept the optional keyword
`aiv_subblockid`. A Python integer 0 or 1 becomes an INT64 constant; a dynamic
operand must have type `pl.Scalar[pl.INT64]`. Cast INDEX or other scalar dtypes
explicitly with `pl.cast(value, pl.INT64)`. The lane is an SSA operand, so it
survives outlining and kernel splitting. Omitting it preserves the backend's
physical lane selection and existing pipe emission.

Inside an AIV kernel with a bidirectional pipe already initialized:

```python
lane = pl.cast(pl.tile.get_subblock_idx(), pl.INT64)
outgoing = pl.tile.full([16, 16], dtype=pl.FP32, value=1.0)
pl.system.tpush_to_aic(outgoing, split=1, aiv_subblockid=lane)
received = pl.system.tpop_from_aic(
    shape=[16, 16], dtype=pl.FP32, split=1, aiv_subblockid=lane
)
# Consume received before releasing its C2V slot.
pl.system.tfree_to_aic(received)
```

Keep `outgoing` live until the AIC consumer releases its V2C slot with
`tfree_to_aiv`. The C2V release shown here only releases `received`.

In FIFO mode, explicit lanes require an AIV-side Vec Tile entry and split
codes 1/2/3/4. Existing split, shape, layout and initialization contracts
still apply, including the restriction on odd V2C push codes 3/4.

On A5, `pl.system.tpush_to_aiv(acc, split=0, dst=mailbox, aiv_subblockid=1)`
selects AIV1 for a direct FixPipe writeback from AIC. This form takes a
compile-time Python integer 0 or 1 and converts the entire FP32 Acc into
a same-shaped contiguous BF16 Vec mailbox at offset `[0, 0]`. The row pitch
must be 32-byte aligned. For a mailbox slice, the compiler must also be able
to prove 32-byte alignment of its base address. The caller supplies the peer
UB address and orders the producer and consumer with explicit synchronization.

For an A5 single-lane FIXPIPE epilogue, pass `pre_relu=True` to apply ReLU
before conversion. Pass `pre_quant` as a Python coefficient, an FP32 scalar,
a raw INT64/UINT64 scalar control word, or a packed `[1, N]` INT64/UINT64
tile in `pl.Mem.Scaling`. The mailbox dtype selects the conversion. FP32 and INT32 accumulators support INT8, UINT8, FP16 and BF16.
FP32 also supports FP8E4M3FN and, for whole-tile and destination-window writes,
HF8. ReLU alone supports FP32 to FP32/FP16/BF16 and INT32 to INT32
for whole-tile and destination-window writes. The low 32 bits of a raw word
carry the FP32 coefficient. Set bit 46 for signed INT8 output. A packed table
uses one word per source column and the PyPTO planner.

| Transfer | Arguments | Geometry |
| -------- | --------- | -------- |
| Whole Acc to mailbox | `dst=mailbox` | Same tile shape. Supports `st_phase=pl.STPhase.Final` with a matching Final accumulator. |
| Source window to mailbox | `dst=mailbox, src_offset=[row, col]` | Reads the full mailbox shape starting at the source origin. The column is a multiple of 16. Packed scales start at word `col`. |
| Acc to destination window | `dst=mailbox, offset=[row, col]` | Inserts the Acc at this position with the mailbox row pitch. The destination byte offset must be 32-byte aligned. |

The source and mailbox must be fully valid. Window offsets are in bounds at
runtime. TINSERT and TEXTRACT accept 16-bit unsigned offsets. For a dynamic
offset, the tile geometry or the expression must bound it to 65,535.
A dynamic source column requires enough scale words for the entire
Acc width. The caller signals each destination lane after the writes on FIX
and waits on the consumer before using the mailbox.

The matrix describes compiler contracts; device execution needs separate
validation for each architecture.

| Path | A3 | A5 |
| ---- | -- | -- |
| Explicit lane, Vec push/pop, split 1/2 | PTOAS operand supported | PTOAS operand supported; V2C layout adapter retained |
| Explicit lane, C2V pop, split 3/4 | Existing GM-backed odd split rules apply | Existing GM-backed odd split rules apply |
| Explicit lane, V2C push, split 3/4 | PyPTO restriction retained | Backend rejects odd V2C |
| FIFO lane with split=0, GlobalTensor, or on the AIC side | Rejected | Rejected |
| Direct `tpush_to_aiv` with BF16 `dst`, split=0, and static lane | Rejected | FixPipe writeback to the selected physical AIV |

In FIFO mode the author must keep dynamic lanes in `{0, 1}`, provide each logical
lane exactly as required by the matching split protocol, and pair push/pop/free
counts and pipe IDs. No runtime range guard is inserted. A constant outside
that range is rejected. Selecting a logical lane does not move the operation
to another physical core or change the executing kernel.

The FIFO lane follows the backend transport. A5's Acc→UB C2V pipe returns
the executing AIV's local UB slot; an explicit pop lane does not remap that
slot to the other physical AIV. Use the matching physical lane on this path.
The GM-backed C2V implementation uses the lane for its GM band offset; that
route is exercised on A5 via the external `DIR_C2V_GM` kernel in
`tests/st/runtime/cross_core/test_explicit_aiv_lane.py`
([#3789](https://github.com/hw-native-sys/pypto/pull/3789)).

PTO-ISA CPU simulation does not implement the explicit-lane FIFO overloads. Such
endpoints report a compile-time diagnostic under `__CPU_SIM`; the lane is
never removed to select a different overload. NPU execution and the PyTorch
reference FIFO are separate paths.

`tests/st/runtime/cross_core/test_explicit_aiv_lane.py` checks omitted,
static and dynamic lanes with exact goldens and twelve transfers through a
four-slot ring. Its A5 V2C cases swap the logical lanes to distinguish explicit
selection from an ignored operand. Local C2V cases use matching physical
lanes, and `test_odd_gm_c2v_lane` verifies A5 GM-backed Tile C2V odd splits 3
and 4 across implicit, matching and swapped lanes over six frames and two
slots. A3 and A5 execution results must be recorded separately.

## L1 to UB boundary

Explicit lane selection does not establish a Mat (L1) to Vec (UB) transfer.
The current PTOAS `verifyTMovGenericPairing` has no Mat→Vec pair, and the 950
memory graph in `src/backend/common/soc.cpp` has no such edge. Keep this
restriction until a legal backend mechanism is demonstrated.

The alternatives require separate contracts:

- Direct TMOV needs a legal Mat→Vec instruction, layouts, dtypes, valid extents
  and producer/consumer ordering. The minimal assembler rejection is covered
  by `tests/ut/codegen/test_pto_codegen_aiv_lane.py`.
- A tile TPipe needs evidence that its C2V producer accepts Mat storage and
  that its AIV consumer receives Vec storage; the existing Acc→Vec pipe is
  not that evidence. A Mat producer probe currently fails on both A3 and A5
  with `tile type must map to a supported producer pipe`.
- A GM route needs a legal L1→GM store, AIV GM→UB load, lifetime, cache
  visibility and synchronization. A3's store verifier permits Mat, but A5's
  permits only Vec or Acc. Reloading the original GM input on AIV can be a
  separately authored algorithm when that input is still available; it does
  not copy an arbitrary existing L1 tile.

PTOAS lowers the raw A5 DMA op `pto.mte_l1_ub` through VPTO to
`copy_cbuf_to_ubuf`, while PyPTO's level-3 EmitC path with automatic
synchronization fails to legalize `pto.mte_l1_ub`. Because subsequent hardware
generations removed the direct L1→UB link, PyPTO withdrew the direct lowering
drafts ([#3543](https://github.com/hw-native-sys/pypto/pull/3543),
[#3667](https://github.com/hw-native-sys/pypto/pull/3667)), and the companion
[PTO-ISA #472](https://github.com/hw-native-sys/pto-isa/issues/472) and
[PTOAS #1802](https://github.com/hw-native-sys/PTOAS/issues/1802) requests were
closed as not planned.

::: pypto.language.system
    options:
      show_root_heading: false
      filters: ["!^_"]
