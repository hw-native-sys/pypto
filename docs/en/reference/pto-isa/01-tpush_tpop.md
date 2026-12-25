# TPUSH/TPOP Instructions

## Overview

`TPUSH` and `TPOP` are the primary data communication instructions for moving tiles between InCore kernels co-scheduled on Cube and Vector cores within the same cluster. They implement a tag-based dual-channel FIFO protocol over a multi-slot ring buffer.

See [Cluster Architecture](00-cluster_architecture.md) for hardware background.

## A5 support and evidence

Updated 2026-12-22 against PyPTO `main` ([PTOAS v0.80](https://github.com/hw-native-sys/PTOAS/tree/v0.80) and [PTO-ISA `0beeffdd`](https://github.com/hw-native-sys/pto-isa/tree/0beeffddf404c17dc7ff26e88c3e90bee1e3413a)) from the 2026-12-02 audit (`524185fea`, [PTOAS v0.79](https://github.com/hw-native-sys/PTOAS/tree/v0.79) and [PTO-ISA `d5008d76`](https://github.com/hw-native-sys/pto-isa/tree/d5008d76c67d180e2a8a184001576b68d81d6c3e)); each linked PR or CI run records its tested toolchain revision. A CPU simulator run and an NPU run are recorded separately. An empty evidence cell (—) means no result is cited for that combination.

| Transport or operation | DSL | IR / lowering | PTOAS compilation | CPU simulator | A5 device |
| ---------------------- | --- | ------------- | ----------------- | ------------- | --------- |
| SRAM Tile, L0C → UB and UB → L1, split 1/2 | Push, pop, free, pipe ID | Consumer ring, V2C layout adaptation | Both directions | [Split cases][sim] | [Split cases][device] |
| SRAM Tile, split 0 | Both directions | No-split protocol | Both directions | [Cases][sim] | [V2C][device]; [generic C2V, bidirectional and SPMD bidirectional][odd-gm] (PTOAS 0.80, PTO-ISA `b226bae3`) |
| GM-backed **Tile**, C2V odd row/column split 3/4 | C2V split (public A5 Tile init selects SRAM; external `DIR_C2V_GM` kernel) | GM workspace **and** consumer buffer | Requires GM. SRAM odd split and V2C odd split rejected | — | [Six exact split-3/4 implicit, matching and swapped lane cases][odd-gm] |
| C2V Fixpipe layout, quantization and ReLU | C2V initializer, split 0 | Typed accumulator and payload | Supported combinations in [Fixpipe tests][fix] | — | [54 numerical cases][fix] |
| FIFO logical lane | AIV push 1/2 and pop 1/2, GM C2V pop 3/4 | Optional i64 lane. A5 SRAM C2V pop reads the executing AIV's own UB | A3 and A5 | Explicit FIFO lane overload unavailable in PTO-ISA `0beeffdd` | [Static and dynamic lanes, 12 frames / 4 slots][lane]; [GM odd-split C2V lanes][odd-gm] |
| Direct Fixpipe mailbox | AIC push with `dst` | FP32 split 1, or BF16 split 0 to one static lane | A5 | — | [FP32 fragments][fragment], [BF16 lanes][mailbox] |
| L1 → UB DMA (retired, not planned) | Rejected: `tile.move(Mat, Vec)` and Mat-source `aiv_shard` have no direct lowering | Direct lowering withdrawn after subsequent generations removed this link ([PTO-ISA #472][isa-472]) | Raw `pto.mte_l1_ub` lowers in VPTO; Level-3 EmitC with automatic sync rejects it ([PTOAS #1802][ptoas-1802], closed not planned) | — | — |
| GM-only Tensor, V2C/C2V | `gm_slot_tensor`, `talloc_gm_entry_to_*`, `tpop_gm_entry_from_*` | Producer stores through the acquired view. Consumer loads before TFREE. No consumer SRAM reservation | [PyPTO row-split kernels on A3 and A5][gm-ut], [PTOAS fixture][gm] | No `TALLOC_IMPL` in PTO-ISA `0beeffdd` | [All 65,536 BF16 values staged into L1 and a six-frame, two-ID round trip][gm-st] |
| Explicit intra-block event | `set_intra_block`, `wait_intra_block` | Cube uses event `e` or `e+16`, AIV uses local `e` | Named operations | — | [AIV0/AIV1 handshakes with payload reuse][events] |
| Explicit Buffer-ID | `get_buf`, `rls_buf` on AIC and AIV | Mode 0 on AIC (`M`, `FIX`, `MTE1`, `MTE2`) and AIV (`V`, `MTE2`, `MTE3`), static ID 0–31 or dynamic `INDEX` | Static and dynamic intrinsics | — | [Six fixed- and alternating-slot cases across AIC L0C, AIC L1+L0C and AIV UB (12 frames each)][token-st], [A5 CI][manual-ci] |
| Automatic Buffer-ID | Compile-wide `AutoSyncStrategy.BUFID` (`EVENT` default), or paired `ptoas_buffer_id_sync=True` on mixed-kernel initializers | Selects `--enable-bufid_sync`, records JIT cache and `.pto` sidecar replay metadata; manual-token functions own their IDs | [Option and replay tests][opts] | — | [EVENT and BUFID loop-reuse parity][auto-st], [A5 CI][auto-ci] |

`local_slot_num` configures A2/A3 Tile storage. A5 rejects it. Split and no-split protocols must agree across peers. A row-narrowed compact accumulator requires compatible physical and valid row pitches for split C2V. See [pipe restrictions][restrictions].

For manual Buffer-ID synchronization ([#3692][manual]), pair each acquire and release in `pl.range` and keep dynamic IDs in `[0, 31]`. Assign one ID per reusable slot across the participating pipelines on that core. Mode 1 hardware validation and framework-managed Mutex ID allocation remain outside the current contract. For automatic synchronization ([#3709][auto]), `passes.AutoSyncStrategy.EVENT` (`--enable-insert-sync`) is the default on all targets; A5 compiles can opt in to `passes.AutoSyncStrategy.BUFID` (`--enable-bufid_sync`), and mixed kernels also retain paired `ptoas_buffer_id_sync=True`. Functions containing manual tokens own their local synchronization. Under BUFID, compilation and replay reject manual tokens in a Vector caller that borrows a C2V FIFO slot, and reject an A5 unit mixing a dynamic-only manual function with an automatic sibling when the installed PTOAS build fails the ownership probe because it cannot skip a dynamic-only function while allocating IDs for its peer ([PTOAS #1804][ptoas-1804]).

The GM Tensor hardware cases use row split 1; A2/A3 hardware CI also verified both cases ([#3661][gm-pr]). Pinned PTO-ISA `0beeffdd` still lacks CPU `TALLOC_IMPL` and explicit-lane FIFO overloads ([#3268][tracker]). The original 910B DeepSeek sparse-decode run is tracked separately in [#2286](https://github.com/hw-native-sys/pypto/issues/2286).

[sim]: https://github.com/hw-native-sys/pypto/actions/runs/46617288663/job/142550355758
[device]: https://github.com/hw-native-sys/pypto/actions/runs/46617288663/job/142541298110
[odd-gm]: https://github.com/hw-native-sys/pypto/pull/3789
[fix]: https://github.com/hw-native-sys/pypto/pull/3433
[lane]: https://github.com/hw-native-sys/pypto/pull/3434
[fragment]: https://github.com/hw-native-sys/pypto/pull/3578
[mailbox]: https://github.com/hw-native-sys/pypto/pull/3611
[isa-472]: https://github.com/hw-native-sys/pto-isa/issues/472#issuecomment-7473746701
[ptoas-1802]: https://github.com/hw-native-sys/PTOAS/issues/1802#issuecomment-7473751107
[events]: https://github.com/hw-native-sys/pypto/pull/3432
[opts]: ../../../../tests/ut/backend/test_ptoas_mixed_options.py
[restrictions]: https://github.com/hw-native-sys/pypto/pull/3523
[manual]: https://github.com/hw-native-sys/pypto/pull/3692
[manual-ci]: https://github.com/hw-native-sys/pypto/actions/runs/47292321561/job/144903776237
[auto]: https://github.com/hw-native-sys/pypto/pull/3709
[auto-ci]: https://github.com/hw-native-sys/pypto/actions/runs/47767617372/job/146456578203
[ptoas-1804]: https://github.com/hw-native-sys/PTOAS/issues/1804#issuecomment-7504268345
[gm]: https://github.com/hw-native-sys/PTOAS/blob/v0.79/test/lit/pto/tpush_tpop_globaltensor_frontend_a5.pto
[gm-pr]: https://github.com/hw-native-sys/pypto/pull/3661
[gm-ut]: ../../../../tests/ut/codegen/test_global_fifo_entries.py
[gm-st]: ../../../../tests/st/runtime/cross_core/test_global_fifo_entries.py
[token-st]: ../../../../tests/st/runtime/ops/test_a5_buffer_tokens.py
[auto-st]: ../../../../tests/st/runtime/test_auto_sync_strategy.py
[tracker]: https://github.com/hw-native-sys/pypto/issues/3268

## Motivation

When a mixed InCore function is decomposed into co-scheduled kernels (e.g., data-movement on Vector, compute on Cube), these kernels need an efficient, synchronized data channel. TPUSH/TPOP with ring buffer flow control provides this.

## Producer / Consumer Roles

Roles are conceptual and not bound to a specific core type:

| Scenario | Producer | Consumer |
| -------- | -------- | -------- |
| Matmul output → post-processing | Cube | Vector |
| Data loading → compute | Vector | Cube |
| Bidirectional | Both (opposite directions) | Both (opposite directions) |

## Ring Buffer Structure

Each ring buffer is a **unidirectional** channel. Slot count (`SLOT_NUM`) depends on the communication pattern:

| Pattern | SLOT_NUM | Flags Used |
| ------- | -------- | ---------- |
| Unidirectional | 8 | All 8 flags per direction |
| Bidirectional (per direction) | 4 | 4 flags per ring buffer |

```text
Unidirectional (SLOT_NUM=8):
    Cube (producer)  ──── slot[0..7], flags 0..7 ────▶  Vector (consumer)

Bidirectional (SLOT_NUM=4 per direction):
    Cube  ──── Ring Buffer A (slot[0..3], flags 0..3) ────▶  Vector
    Cube  ◀──── Ring Buffer B (slot[0..3], flags 4..7) ────  Vector
```

Each slot holds one Tile, identified by a **tag** (0 .. SLOT_NUM-1). Two signal channels carry per-tag notifications:

| Signal | Sender | Receiver | Meaning |
| ------ | ------ | -------- | ------- |
| `SET P2C: tag` | Producer | Consumer | Data in `slot[tag]` is ready |
| `SET C2P: tag` | Consumer | Producer | `slot[tag]` is free for reuse |
| `WAIT P2C: tag` | Consumer | — | Block until `slot[tag]` is ready |
| `WAIT C2P: tag` | Producer | — | Block until `slot[tag]` is free |

## Constants and Parameters

### Platform

```cpp
enum PlatformID : uint8_t {
    PLATFORM_A2A3 = 0,   // Ring buffer in Global Memory
    PLATFORM_A5   = 1,   // Ring buffer in consumer's on-chip SRAM
};
```

`PLATFORM_ID` is a compile-time constant embedded in the kernel binary.

| PLATFORM_ID | Ring Buffer Location | Push Behavior | Pop Behavior |
| ----------- | -------------------- | ------------- | ------------ |
| `PLATFORM_A2A3` | GM | DMA tile → GM slot | DMA GM slot → local tile |
| `PLATFORM_A5` | Consumer's SRAM | DMA tile → consumer's SRAM slot | Zero-copy: reference local SRAM directly |

### Direction

```cpp
enum Direction : uint8_t {
    DIR_C2V = 1,   // Cube → Vector  (0b01)
    DIR_V2C = 2,   // Vector → Cube  (0b10)
};
```

`DIR_MASK` is a bitmask of active directions:

| DIR_MASK | Value | SLOT_NUM |
| -------- | ----- | -------- |
| `DIR_C2V` | `0b01` | 8 |
| `DIR_V2C` | `0b10` | 8 |
| `DIR_C2V \| DIR_V2C` | `0b11` | 4 per direction |

## Initialization APIs

### `aic_initialize_pipe` / `aiv_initialize_pipe`

Called at kernel startup on Cube (AIC) and Vector (AIV) respectively. Both share the same signature:

| Parameter | Type | Description |
| --------- | ---- | ----------- |
| `DIR_MASK` | `uint8_t` | Active directions bitmask |
| `SLOT_SIZE` | `uint32_t` | Bytes per slot (= Tile size) |
| `GM_SLOT_BUFFER` | `__gm__ void*` | GM buffer (A2A3); `nullptr` on A5 |
| `C2V_CONSUMER_BUF` | `uint32_t` | Consumer SRAM base for C2V (A5 only; `0` on A2A3) |
| `V2C_CONSUMER_BUF` | `uint32_t` | Consumer SRAM base for V2C (A5 only; `0` on A2A3) |

**Behavior:**

1. Compute `SLOT_NUM` from `DIR_MASK` (8 if unidirectional, 4 if bidirectional)
2. Bind ring buffer to backing memory based on platform and direction
3. For directions where this core is the **consumer**, pre-signal all slots as free

Ring buffer binding per platform:

| Platform | C2V buffer | V2C buffer |
| -------- | ---------- | ---------- |
| A2A3 | `GM_SLOT_BUFFER` (offset 0) | `GM_SLOT_BUFFER` + `SLOT_NUM * SLOT_SIZE` |
| A5 | `C2V_CONSUMER_BUF` (Vector's UB) | `V2C_CONSUMER_BUF` (Cube's L1) |

**Pseudocode** (showing `aic_initialize_pipe`; `aiv_initialize_pipe` is symmetric with consumer/producer roles swapped):

```text
function aic_initialize_pipe(DIR_MASK, SLOT_SIZE, GM_SLOT_BUFFER,
                             C2V_CONSUMER_BUF, V2C_CONSUMER_BUF):
    SLOT_NUM = 4 if (DIR_MASK == (DIR_C2V | DIR_V2C)) else 8

    if DIR_MASK & DIR_C2V:        // Cube is PRODUCER
        c2v_ring_buf = GM_SLOT_BUFFER if A2A3 else C2V_CONSUMER_BUF
        c2v_target_tag = 0

    if DIR_MASK & DIR_V2C:        // Cube is CONSUMER
        // On A2A3 bidirectional, V2C buffer follows C2V buffer in GM
        v2c_offset = SLOT_NUM * SLOT_SIZE if (A2A3 and DIR_MASK & DIR_C2V) else 0
        v2c_ring_buf = GM_SLOT_BUFFER + v2c_offset if A2A3 else V2C_CONSUMER_BUF
        v2c_target_tag = 0
        for i in 0..SLOT_NUM-1:   // Pre-signal all slots as free
            SET flag_V2C_free: i
```

## Transfer Instructions

Four direction-specific instructions — direction is encoded in the opcode, no runtime `DIR` argument:

| Instruction | Core | Role | Direction |
| ----------- | ---- | ---- | --------- |
| `tpush_to_aiv(TILE, SPLIT)` | Cube | Producer | C2V |
| `tpush_to_aic(TILE, SPLIT)` | Vector | Producer | V2C |
| `tpop_from_aic(TILE, SPLIT)` | Vector | Consumer | C2V |
| `tpop_from_aiv(TILE, SPLIT)` | Cube | Consumer | V2C |

**Parameters (tpush):**

| Parameter | Type | Description |
| --------- | ---- | ----------- |
| `TILE` | `Tile&` | Source tile to push |
| `SPLIT` | `int` | Split mode (0=none, 1=up-down, 2=left-right) |

**Parameters (tpop):**

| Parameter | Type | Description |
| --------- | ---- | ----------- |
| `TILE` | `Tile&` | Destination tile to receive into |
| `SPLIT` | `int` | Split mode (0=none, 1=up-down, 2=left-right) |

### Push Protocol (`tpush_to_aiv` / `tpush_to_aic`)

```text
function tpush_*(TILE, SPLIT):
    // 1. Wait for slot to be free (consumer has released it)
    WAIT flag_free[dir]: target_tag

    // 2. DMA tile data into ring buffer slot
    MTE_copy(src=TILE.data, dst=ring_buf + target_tag * SLOT_SIZE, size=SLOT_SIZE)
    SET mte_flag; WAIT mte_flag           // ensure DMA complete

    // 3. Signal consumer: data in slot is ready
    SET flag_ready[dir]: target_tag

    // 4. Advance to next slot
    target_tag = (target_tag + 1) % SLOT_NUM
```

### Pop Protocol (`tpop_from_aic` / `tpop_from_aiv`)

```text
function tpop_*(TILE, SPLIT):
    // 1. Wait for data to be ready (producer has filled the slot)
    WAIT flag_ready[dir]: target_tag

    // 2. Load tile data from ring buffer slot
    if PLATFORM_A2A3:
        MTE_copy(src=ring_buf + target_tag * SLOT_SIZE, dst=TILE.data, size=SLOT_SIZE)
        SET mte_flag; WAIT mte_flag       // DMA slot → local tile
    else:  // PLATFORM_A5
        TILE.data = ring_buf + target_tag * SLOT_SIZE   // zero-copy

    // 3. Keep the slot live until the consumer finishes reading it.
    // The matching TFREE publishes the free credit.

    // 4. Advance to next slot
    target_tag = (target_tag + 1) % SLOT_NUM
```

## Flag Assignment

```text
Unidirectional (SLOT_NUM=8):
    flag_ready[dir] : P2C channel, flags 0..7   (producer SETs, consumer WAITs)
    flag_free [dir] : C2P channel, flags 0..7   (consumer SETs, producer WAITs)
    Note: ready and free use opposite hardware channels (P2C vs C2P),
          so the same tag indices refer to different physical flags.

Bidirectional (SLOT_NUM=4):
    C2V: flags 0..3   (ready on P2C channel, free on C2P channel)
    V2C: flags 4..7   (ready on P2C channel, free on C2P channel)
```

## Timing Diagram (C2V, SLOT_NUM=4)

```text
          iter 0           iter 1           iter 2           iter 3
tag:        0                1                2                3

Cube:     tpush_to_aiv   tpush_to_aiv   tpush_to_aiv   tpush_to_aiv
          WAIT f:0        WAIT f:1        WAIT f:2        WAIT f:3
          MTE → slot[0]   MTE → slot[1]   MTE → slot[2]   MTE → slot[3]
          SET r:0         SET r:1         SET r:2         SET r:3
              │ ready         │ ready         │ ready         │ ready
              ▼               ▼               ▼               ▼
Vector:       tpop_from_aic  tpop_from_aic  tpop_from_aic  tpop_from_aic
              WAIT r:0       WAIT r:1       WAIT r:2       WAIT r:3
              use [0]        use [1]        use [2]        use [3]
              SET f:0        SET f:1        SET f:2        SET f:3

Legend: r = flag_ready, f = flag_free
        Consumer init pre-SETs f:0..3 so producer does not block initially
```

## Timing Diagram (Bidirectional, SLOT_NUM=4)

```text
          iter 0              iter 1              iter 2              iter 3

AIC (Cube):
  C2V:    tpush_to_aiv      tpush_to_aiv      tpush_to_aiv      tpush_to_aiv
          tag=0               tag=1               tag=2               tag=3
  V2C:         tpop_from_aiv      tpop_from_aiv      tpop_from_aiv      tpop_from_aiv
               tag=0               tag=1               tag=2               tag=3

AIV (Vector):
  V2C:    tpush_to_aic       tpush_to_aic       tpush_to_aic       tpush_to_aic
          tag=0               tag=1               tag=2               tag=3
  C2V:         tpop_from_aic       tpop_from_aic       tpop_from_aic       tpop_from_aic
               tag=0               tag=1               tag=2               tag=3

Flag usage (per AIV peer):
  flags 0..3 : C2V direction (ready + free)
  flags 4..7 : V2C direction (ready + free)
```

## Key Properties

1. **No deadlock** — consumer pre-signals all slots free before the main loop
2. **Backpressure** — producer blocks when all slots full; consumer blocks when empty
3. **FIFO order** — strict round-robin `(tag + 1) % SLOT_NUM`
4. **Decoupled DMA** — async MTE transfer with explicit flag wait
5. **Buddy core selection** — handled by initialization, not per-instruction
6. **Static direction** — direction encoded in opcode, verified at compile time

## API Summary

| API | Core | Role | Description |
| --- | ---- | ---- | ----------- |
| `aic_initialize_pipe(...)` | Cube | Setup | Bind ring buffer, init tags, pre-signal free slots for V2C |
| `aiv_initialize_pipe(...)` | Vector | Setup | Bind ring buffer, init tags, pre-signal free slots for C2V |
| `tpush_to_aiv(TILE, SPLIT)` | Cube | Producer | Wait free → DMA tile → signal ready |
| `tpush_to_aic(TILE, SPLIT)` | Vector | Producer | Wait free → DMA tile → signal ready |
| `tpop_from_aic(TILE, SPLIT)` | Vector | Consumer | Wait ready → obtain tile, retain until TFREE |
| `tpop_from_aiv(TILE, SPLIT)` | Cube | Consumer | Wait ready → obtain tile, retain until TFREE |
