# `pl.tile`

Tile-level operators — the ones that take and return `pl.Tile` values inside an InCore
function. See [Choosing a namespace](../user/ops/00-dispatch.md) for when to reach for these
rather than their `pl.*` or `pl.tensor.*` counterparts.

::: pypto.language.tile
    options:
      show_root_heading: false
      filters: ["!^_"]

## Gather into an on-chip tile

On A5, `pl.tile.gather_row` also accepts an ND source of rank 3.
Use `[batch, row, col]` for the source offsets and full static window, and
`[row, col]` for the destination offset into an NZ Mat tile. The batch
stride from a sampled GM view is preserved and the matrices occupy
consecutive aligned row bands in the destination.

## Stage MX operands on A5

For packed FP4 Mat-to-Left extraction, a row offset counts carriers.
Use a multiple of eight carriers to start on a 16-row NZ boundary.
`pl.tile.bind_scale_addr(payload, shape, target_memory=pl.Mem.LeftScale)`
creates the scale handle paired with an L0A payload. Fill that handle with
`pl.tile.extract_into` before using the pair in MX matmul.

In an explicit AIV function, `pl.tile.assemble` can write a single BF16 ND
Vec row into an ND Mat tile in place. The valid width and column offset
must align to 32 bytes.
