# `pl.tile`

Tile 级算子 —— 在 InCore 函数内接受并返回 `pl.Tile` 值的那一族。什么时候该用它们而不是 `pl.*` 或 `pl.tensor.*` 的对应物，见[选择命名空间](../user/ops/00-dispatch.md)。

::: pypto.language.tile
    options:
      show_root_heading: false
      filters: ["!^_"]

## 向片上 tile 聚合

A5 上，`pl.tile.gather_row` 支持三维 ND 源。源偏移和全有效的静态窗口
按 `[batch, row, col]` 指定，NZ Mat 目标偏移按 `[row, col]` 指定。
搬运保留 GM 采样视图的 batch stride，各矩阵依次写入目标的盒对齐行区间。

## 在 A5 上搬运 MX 操作数

packed FP4 从 Mat 提取到 Left 时，行偏移以载体为单位。每 8 个载体
对应 16 个逻辑行，行偏移须对齐到这个 NZ 边界。
`pl.tile.bind_scale_addr(payload, shape, target_memory=pl.Mem.LeftScale)`
返回与 L0A payload 配对的 scale 句柄。用 `pl.tile.extract_into` 填入
scale 后，即可将两者传给 MX matmul。

在显式 AIV 函数中，`pl.tile.assemble` 可以将单行 BF16 ND Vec
原地写入 ND Mat tile。有效宽度和列偏移须按 32 字节对齐。
