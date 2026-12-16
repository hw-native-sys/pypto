# `pl.tile`

Tile 级算子 —— 在 InCore 函数内接受并返回 `pl.Tile` 值的那一族。什么时候该用它们而不是 `pl.*` 或 `pl.tensor.*` 的对应物，见[选择命名空间](../user/ops/00-dispatch.md)。

## A5 MX

`pl.mx.quant_mx` 返回可供 MX 计算使用的数据和系数。若需自行管理指数布局，
`pl.tile.quant_mx_raw(src, max_workspace, scaling_workspace, group_axis=...)`
返回数据载体和 UINT8 指数。两个工作区都使用源类型，分别用于分组最大值和
缩放计算。按分组数、物理行距和展开方式预留空间，具体容量见下方函数说明。

将连续的左侧指数转换成 ZZ 排布时，可用
`pl.mx.tmov_x2zz(src, tmp, group_axis=1, dst_rows=M, dst_cols=G)`，
其中 `G=K/32`。源缓冲区须容纳 M 向上补齐到 16 行后的全部指数，转换会原地清零
行填充。另为 `tmp` 预留至少 `64 + ceil(M/16) * G` 字节。
[系数布局](../user/language/00-types.md#a5-mx) · [MX 量化测试](../../../tests/st/runtime/ops/test_quant_mx_extended.py)

## A5 FixPipe

以 FP32 Acc 搬出到 INT8 GM 为例。所有列共用系数时，给 `pl.tile.store` 的
`pre_quant` 传标量。逐列配置时，为 N 个源列准备 `[1,N]` 的 INT64 或 UINT64
控制表。每个字的低 32 位保存 FP32 系数的位模式，INT8 输出将第 46 位置 1。
从 GM 加载到 Mat 后，调用 `pl.tile.move(words_mat, pl.Mem.Scaling)`，
把返回的 Tile 传给 `pre_quant`。若启用 `pre_relu=True`，先执行 ReLU 再缩放。

[控制字构造与写回](../../../tests/st/runtime/ops/test_fixpipe_epilogue.py)中的
`_make_vector_scale_gm_words` 展示了逐列打包方式。这里的 Scaling 供搬出时使用，
MX 的 LeftScale 和 RightScale 则在矩阵乘时读取。

::: pypto.language.tile
    options:
      show_root_heading: false
      filters: ["!^_"]
