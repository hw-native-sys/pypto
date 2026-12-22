# TPUSH/TPOP 指令（TPUSH/TPOP Instructions）

## 概述

`TPUSH` 和 `TPOP` 是在同一集群内 Cube 和 Vector 核心上协同调度的 InCore 内核之间移动 Tile 的主要数据通信指令。它们在多槽环形缓冲区上实现基于标签（Tag）的双通道 FIFO 协议。

参见 [集群架构](00-cluster_architecture.md) 了解硬件背景。

## A5 支持与验证记录

本表于 2026-12-22 对照 PyPTO `main`（[PTOAS v0.80](https://github.com/hw-native-sys/PTOAS/tree/v0.80)、[PTO-ISA `0beeffdd`](https://github.com/hw-native-sys/pto-isa/tree/0beeffddf404c17dc7ff26e88c3e90bee1e3413a)）更新，延续 2026-12-02 审计基线（`524185fea`、[PTOAS v0.79](https://github.com/hw-native-sys/PTOAS/tree/v0.79)、[PTO-ISA `d5008d76`](https://github.com/hw-native-sys/pto-isa/tree/d5008d76c67d180e2a8a184001576b68d81d6c3e)）；各项真机结果的具体工具链版本见对应 PR 与 CI 记录。CPU 模拟器和 NPU 分别列出；“—”表示尚无对应组合的验证记录。

| 传输或操作 | DSL | IR / 降低 | PTOAS 编译 | CPU 模拟器 | A5 真机 |
| ---------- | --- | --------- | ---------- | ---------- | ------- |
| SRAM Tile，L0C → UB、UB → L1，split 1/2 | Push、pop、free、pipe ID | 消费端环形缓冲，V2C 布局转换 | 两个方向 | [拆分用例][sim] | [拆分用例][device] |
| SRAM Tile，split 0 | 两个方向 | 无拆分协议 | 两个方向 | [模拟器用例][sim] | [V2C][device]；[通用 C2V、双向及 SPMD 双向用例][odd-gm]（PTOAS 0.80，PTO-ISA `b226bae3`） |
| GM 支撑的 **Tile**，C2V 奇数行/列 split 3/4 | C2V 拆分（公开 A5 Tile 初始化默认走 SRAM；外部内核走 `DIR_C2V_GM`） | 同时需要 GM 工作区和消费端缓冲 | 需要 GM，拒绝 SRAM 奇数拆分和 V2C 奇数拆分 | — | [split 3/4 下隐式、同号、交换 lane 共 6 个精确用例][odd-gm] |
| C2V Fixpipe 布局、量化、ReLU | C2V 初始化，split 0 | 检查累加器和载荷类型 | [支持组合][fix] | — | [54 个数值用例][fix] |
| FIFO 逻辑 lane | AIV push 1/2、pop 1/2，GM C2V pop 3/4 | 可选 i64 lane，A5 SRAM C2V pop 读取执行该指令的 AIV 自己的 UB | A3 和 A5 | PTO-ISA `0beeffdd` 未实现显式 lane 重载 | [静态 / 动态 lane，4 槽传 12 帧][lane]；[GM 奇数拆分 C2V lane][odd-gm] |
| 直写 Fixpipe 邮箱 | AIC push 指定 `dst` | FP32 split 1，或 BF16 split 0 指定一个静态 lane | A5 | — | [FP32 分片][fragment]、[BF16 单 lane][mailbox] |
| L1 → UB DMA（已放弃，不计划支持） | 拒绝：`tile.move(Mat, Vec)` 与 Mat 源 `aiv_shard` 无直接降低路径 | 后续代际硬件移除该直连，已撤回直接降低方案（[PTO-ISA #472][isa-472]） | 原始 `pto.mte_l1_ub` 在 VPTO 上可降低；启用自动同步的 level-3 EmitC 拒绝该指令（[PTOAS #1802][ptoas-1802]，按不计划支持关闭） | — | — |
| 纯 GM Tensor，V2C/C2V | `gm_slot_tensor`、`talloc_gm_entry_to_*`、`tpop_gm_entry_from_*` | 生产端通过条目写入，消费端读完再 TFREE，消费侧无需预留 SRAM | [A3 和 A5 上按行拆分的 PyPTO 内核][gm-ut]、[PTOAS 用例][gm] | PTO-ISA `0beeffdd` 缺少 `TALLOC_IMPL` | [校验装入 L1 的全部 65,536 个 BF16 值，以及两个 ID 上六帧往返的结果][gm-st] |
| 显式块内事件 | `set_intra_block`、`wait_intra_block` | Cube 使用 `e` 或 `e+16`，AIV 使用本地 `e` | 具名操作 | — | [AIV0/AIV1 握手并复用载荷][events] |
| 显式 Buffer-ID | AIC 与 AIV 上的 `get_buf`、`rls_buf` | mode 0：AIC 支持 `M`、`FIX`、`MTE1`、`MTE2`，AIV 支持 `V`、`MTE2`、`MTE3`；静态 ID 0–31 或动态 `INDEX` | 静态和动态指令 | — | [AIC L0C、AIC L1+L0C、AIV UB 固定槽与双槽交替共 6 个用例（各 12 帧精确一致）][token-st]、[A5 CI][manual-ci] |
| 自动 Buffer-ID | 编译级 `AutoSyncStrategy.BUFID`（默认 `EVENT`），或混合核两端初始化时设 `ptoas_buffer_id_sync=True` | 选择 `--enable-bufid_sync`，记录 JIT 缓存键与 `.pto` sidecar 回放元数据；含手工令牌的函数自行管理 ID | [选项与回放测试][opts] | — | [EVENT 与 BUFID 循环复用一致性用例][auto-st]、[A5 CI][auto-ci] |

`local_slot_num` 配置 A2/A3 的 Tile 缓冲深度，A5 会报错。两端必须使用一致的拆分协议。行有效范围收窄的 compact 累加器在 split C2V 下需要匹配物理行距和有效行距。[管道限制][restrictions] 列出了具体诊断。

手工使用 Buffer-ID（[#3692][manual]）时，在 `pl.range` 中配对获取与释放，并保证动态 ID 落在 `[0, 31]`。同一核内多条流水复用同一槽位时共用一个 ID。mode 1 的硬件验证以及框架托管的 Mutex ID 分配不在当前契约范围内。自动同步（[#3709][auto]）在所有目标上默认使用 `passes.AutoSyncStrategy.EVENT`（`--enable-insert-sync`）；A5 编译可选择 `passes.AutoSyncStrategy.BUFID`（`--enable-bufid_sync`），混合核初始化也继续支持成对设置 `ptoas_buffer_id_sync=True`。包含手工令牌的函数自行管理局部同步。启用 BUFID 时，若借用 C2V FIFO 槽位的 Vector 调用方插入手工令牌，或同一 A5 编译单元混合了仅使用动态手工 ID 的函数与依赖自动分配的对端且当前安装的 PTOAS 未通过所有权探测（无法在为对端分配 ID 时跳过仅含动态手工令牌的函数，[PTOAS #1804][ptoas-1804]），编译和回放均会报错。

GM Tensor 真机用例使用按行拆分（split 1），A2/A3 硬件 CI 也已验证这两个用例（[#3661][gm-pr]）。当前锁定的 PTO-ISA `0beeffdd` 仍缺少 CPU `TALLOC_IMPL` 与显式 lane 的 FIFO 重载（[#3268][tracker]）。910B 上原始 DeepSeek 稀疏解码模型的验证进度见 [#2286](https://github.com/hw-native-sys/pypto/issues/2286)。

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

## 动机

当混合 InCore 函数被分解为协同调度的内核（如 Vector 上的数据搬运、Cube 上的计算）时，这些内核需要高效的同步数据通道。带环形缓冲区流控的 TPUSH/TPOP 正是为此设计。

## 生产者 / 消费者角色

角色是概念性的，不绑定到特定核心类型：

| 场景 | 生产者 | 消费者 |
| ---- | ------ | ------ |
| 矩阵乘法输出 → 后处理 | Cube | Vector |
| 数据加载 → 计算 | Vector | Cube |
| 双向 | 双方（相反方向） | 双方（相反方向） |

## 环形缓冲区结构

每个环形缓冲区是一个**单向**通道。槽数量（`SLOT_NUM`）取决于通信模式：

| 模式 | SLOT_NUM | 使用的标志位 |
| ---- | -------- | ------------ |
| 单向 | 8 | 每方向全部 8 个标志位 |
| 双向（每方向） | 4 | 每个环形缓冲区 4 个标志位 |

```text
Unidirectional (SLOT_NUM=8):
    Cube (producer)  ──── slot[0..7], flags 0..7 ────▶  Vector (consumer)

Bidirectional (SLOT_NUM=4 per direction):
    Cube  ──── Ring Buffer A (slot[0..3], flags 0..3) ────▶  Vector
    Cube  ◀──── Ring Buffer B (slot[0..3], flags 4..7) ────  Vector
```

每个槽容纳一个 Tile，由**标签**（0 .. SLOT_NUM-1）标识。两个信号通道承载按标签的通知：

| 信号 | 发送方 | 接收方 | 含义 |
| ---- | ------ | ------ | ---- |
| `SET P2C: tag` | 生产者 | 消费者 | `slot[tag]` 中的数据已就绪 |
| `SET C2P: tag` | 消费者 | 生产者 | `slot[tag]` 可复用 |
| `WAIT P2C: tag` | 消费者 | — | 阻塞直到 `slot[tag]` 就绪 |
| `WAIT C2P: tag` | 生产者 | — | 阻塞直到 `slot[tag]` 可用 |

## 常量与参数

### 平台（Platform）

```cpp
enum PlatformID : uint8_t {
    PLATFORM_A2A3 = 0,   // Ring buffer in Global Memory
    PLATFORM_A5   = 1,   // Ring buffer in consumer's on-chip SRAM
};
```

`PLATFORM_ID` 是嵌入内核二进制中的编译时常量。

| PLATFORM_ID | 环形缓冲区位置 | Push 行为 | Pop 行为 |
| ----------- | -------------- | --------- | -------- |
| `PLATFORM_A2A3` | GM | DMA tile → GM 槽 | DMA GM 槽 → 本地 tile |
| `PLATFORM_A5` | 消费者 SRAM | DMA tile → 消费者 SRAM 槽 | 零拷贝：直接引用本地 SRAM |

### 方向（Direction）

```cpp
enum Direction : uint8_t {
    DIR_C2V = 1,   // Cube → Vector  (0b01)
    DIR_V2C = 2,   // Vector → Cube  (0b10)
};
```

`DIR_MASK` 是活跃方向的位掩码：

| DIR_MASK | 值 | SLOT_NUM |
| -------- | -- | -------- |
| `DIR_C2V` | `0b01` | 8 |
| `DIR_V2C` | `0b10` | 8 |
| `DIR_C2V \| DIR_V2C` | `0b11` | 每方向 4 |

## 初始化 API

### `aic_initialize_pipe` / `aiv_initialize_pipe`

分别在 Cube (AIC) 和 Vector (AIV) 核心启动时调用。两者共享相同的函数签名：

| 参数 | 类型 | 说明 |
| ---- | ---- | ---- |
| `DIR_MASK` | `uint8_t` | 活跃方向位掩码 |
| `SLOT_SIZE` | `uint32_t` | 每槽字节数（= Tile 大小） |
| `GM_SLOT_BUFFER` | `__gm__ void*` | GM 缓冲区（A2A3）；A5 上为 `nullptr` |
| `C2V_CONSUMER_BUF` | `uint32_t` | C2V 方向消费者 SRAM 基址（仅 A5；A2A3 上为 `0`） |
| `V2C_CONSUMER_BUF` | `uint32_t` | V2C 方向消费者 SRAM 基址（仅 A5；A2A3 上为 `0`） |

**行为：**

1. 根据 `DIR_MASK` 计算 `SLOT_NUM`（单向为 8，双向为 4）
2. 根据平台和方向绑定环形缓冲区到后端内存
3. 对于本核心作为**消费者**的方向，预先信号通知所有槽为可用状态

各平台的环形缓冲区绑定：

| 平台 | C2V 缓冲区 | V2C 缓冲区 |
| ---- | ---------- | ---------- |
| A2A3 | `GM_SLOT_BUFFER`（偏移 0） | `GM_SLOT_BUFFER` + `SLOT_NUM * SLOT_SIZE` |
| A5 | `C2V_CONSUMER_BUF`（Vector 的 UB） | `V2C_CONSUMER_BUF`（Cube 的 L1） |

**伪代码**（以 `aic_initialize_pipe` 为例；`aiv_initialize_pipe` 对称，消费者/生产者角色互换）：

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

## 数据传输指令

四条方向特定的指令 — 方向编码在操作码中，无需运行时 `DIR` 参数：

| 指令 | 核心 | 角色 | 方向 |
| ---- | ---- | ---- | ---- |
| `tpush_to_aiv(TILE, SPLIT)` | Cube | 生产者 | C2V |
| `tpush_to_aic(TILE, SPLIT)` | Vector | 生产者 | V2C |
| `tpop_from_aic(TILE, SPLIT)` | Vector | 消费者 | C2V |
| `tpop_from_aiv(TILE, SPLIT)` | Cube | 消费者 | V2C |

**参数（tpush）：**

| 参数 | 类型 | 说明 |
| ---- | ---- | ---- |
| `TILE` | `Tile&` | 要推送的源 tile |
| `SPLIT` | `int` | 分割模式（0=无，1=上下，2=左右） |

**参数（tpop）：**

| 参数 | 类型 | 说明 |
| ---- | ---- | ---- |
| `TILE` | `Tile&` | 接收数据的目标 tile |
| `SPLIT` | `int` | 分割模式（0=无，1=上下，2=左右） |

### Push 协议（`tpush_to_aiv` / `tpush_to_aic`）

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

### Pop 协议（`tpop_from_aic` / `tpop_from_aiv`）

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

## 标志位分配（Flag Assignment）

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

## 时序图（C2V，SLOT_NUM=4）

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

## 时序图（双向，SLOT_NUM=4）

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

## 关键特性

1. **无死锁** — 消费者在主循环前预先信号通知所有槽为可用
2. **背压（Backpressure）** — 生产者在所有槽满时阻塞；消费者在无数据时阻塞
3. **FIFO 顺序** — 严格的轮询 `(tag + 1) % SLOT_NUM`
4. **解耦 DMA** — 异步 MTE 传输，显式标志位等待
5. **伙伴核心选择** — 由初始化处理，非逐指令指定
6. **静态方向** — 方向编码在操作码中，编译时验证

## API 总结

| API | 核心 | 角色 | 说明 |
| --- | ---- | ---- | ---- |
| `aic_initialize_pipe(...)` | Cube | 初始化 | 绑定环形缓冲区，初始化标签，预信号 V2C 空闲槽 |
| `aiv_initialize_pipe(...)` | Vector | 初始化 | 绑定环形缓冲区，初始化标签，预信号 C2V 空闲槽 |
| `tpush_to_aiv(TILE, SPLIT)` | Cube | 生产者 | 等待空闲 → DMA tile → 信号就绪 |
| `tpush_to_aic(TILE, SPLIT)` | Vector | 生产者 | 等待空闲 → DMA tile → 信号就绪 |
| `tpop_from_aic(TILE, SPLIT)` | Vector | 消费者 | 等待就绪 → 获取 tile，保留至 TFREE |
| `tpop_from_aiv(TILE, SPLIT)` | Cube | 消费者 | 等待就绪 → 获取 tile，保留至 TFREE |
