# `pl.tile`

Tile-level operators — the ones that take and return `pl.Tile` values inside an InCore
function. See [Choosing a namespace](../user/ops/00-dispatch.md) for when to reach for these
rather than their `pl.*` or `pl.tensor.*` counterparts.

## A5 MX

`pl.mx.quant_mx` returns data and scales ready for MX computation. To manage
exponent layout explicitly, use
`pl.tile.quant_mx_raw(src, max_workspace, scaling_workspace, group_axis=...)`.
It returns data carriers and UINT8 exponents. Both workspaces use the source
dtype for group maxima and scaling respectively. Size them for the group count,
physical pitch and unrolling as specified in the function reference below.

For contiguous left exponents, use
`pl.mx.tmov_x2zz(src, tmp, group_axis=1, dst_rows=M, dst_cols=G)` to form ZZ
layout with `G=K/32`. Allow space in the source for M rounded up to 16 rows.
Conversion zeros the row padding in place. Reserve at least
`64 + ceil(M/16) * G` bytes separately for `tmp`.
[Scale layouts](../user/language/00-types.md#a5-mx) · [MX quantization tests](../../../tests/st/runtime/ops/test_quant_mx_extended.py)

## A5 FixPipe

Consider an FP32 Acc written to INT8 GM. For a shared coefficient, pass a
scalar as `pre_quant` to `pl.tile.store`. For per-column scaling, prepare a
`[1,N]` INT64 or UINT64 control table for N source columns. Store the FP32
coefficient's bit pattern in the low 32 bits of each word and set bit 46
for INT8 output. Load the table from GM into Mat, call
`pl.tile.move(words_mat, pl.Mem.Scaling)`, then pass the resulting tile as
`pre_quant`. With `pre_relu=True`, ReLU precedes scaling.

See `_make_vector_scale_gm_words` in the [writeback tests](../../../tests/st/runtime/ops/test_fixpipe_epilogue.py)
for packing. FixPipe consumes Scaling on writeback. Matrix multiplication
reads LeftScale and RightScale on input.

::: pypto.language.tile
    options:
      show_root_heading: false
      filters: ["!^_"]
