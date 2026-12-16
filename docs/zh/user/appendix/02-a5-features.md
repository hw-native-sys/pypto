# A5 新特性

使用 `BackendType.Ascend950` 编译 A5 算子。下表按任务列出 PyPTO 已支持的
[Ascend C 3510 新特性](https://asc.gitcode.com/guide/cross_gen_migration_guide/instructions_for_new_features/3510_new_features.html)
及相关编程接口。跨代支持范围见[特性矩阵](00-feature-matrix.md)。

| 任务 | A5 上的用法 | 相关依赖 | 详细说明 |
| ---- | ----------- | -------- | -------- |
| 把向量结果送入矩阵核 | UB → L1，AIV 发送 Vec，AIC 接收 Mat | [FIFO](../tutorials/03-mixed-kernel.md#a5-fifo)、L1 | [片上通信](../../api/system.md#a5-cv) |
| 用向量核处理矩阵结果 | L0C → UB，AIC 将 Acc 送到 AIV 的 Vec | [FIFO](../tutorials/03-mixed-kernel.md#a5-fifo)、UB | [混合内核](../tutorials/03-mixed-kernel.md) |
| 搬出时转换布局或精度 | FixPipe 在跨核 FIFO 中执行 NZ2ND、NZ2DN 或量化 | `acc_push_epilogue`、[逐列控制表](../../api/tile.md#a5-fixpipe) | [FixPipe](../../api/system.md#a5-cv) |
| 使用低精度矩阵 | `pl.matmul` 处理 FP8 或配置 FP32 输入舍入 | FP8 / `tf32_mode` | [矩阵精度](../../api/language.md#a5-mx) |
| 准备 MX 输入 | `pl.mx.quant_mx` 返回数据与系数 | [raw 接口工作区](../../api/tile.md#a5-mx)、`group_axis` | [MX 布局](../language/00-types.md#a5-mx) |
| 按块量化再做矩阵乘 | `pl.mx.matmul_mx` 配对数据与缩放系数 | [LeftScale、RightScale](../language/03-memory.md#a5)、[FP4](../language/00-types.md#a5-mx) | [MX 乘法与累加](../tutorials/02-matmul.md#a5-mx) |
| 逐行量化 | `pl.quant` 按行应用缩放系数和可选偏移 | FP32、`scale`、`offset` | [量化选择](../../api/language.md#a5-mx) |
| 显式控制向量指令和掩码 | `pl.reg_scope`、`pl.hardware_loop` | Vec、MaskReg | [RegScope 手册](../language/07-reg-scope.md) |
| 逐线程访存和原子更新 | `pl.simt_scope`、`pl.simt.atomic_add`，可与 Tile 计算交替使用 | `dims`、GM / Vec | [SIMT 手册](../language/08-simt-scope.md) |
| 多条流水复用同一槽位 | 用 `get_buf` 和 `rls_buf` 管理核内缓冲区令牌 | `MemRef`、`buf_id`、`pipe` | [手动令牌](../../api/system.md#a5-manual-buffer-tokens) |
| AIC 与单个 AIV 交接 | 用 `set_intra_block` 和 `wait_intra_block` 配对事件 | `event_id`、`pipe`、`core_type` | [核间事件](../../api/system.md#a5-cv) |
| 控制只读数据的缓存分配 | 在作用域或单次加载上选择 `CachePolicy` | `pl.at`、`pl.spmd`、`pl.load` | [读取策略](../../api/language.md#a5-cache) |
