# `pl`

The names you reach directly on `pl` — decorators, types, control-flow constructs, and the
type-dispatched operator wrappers. An operator here dispatches on what you hand it: `pl.add`
of two tiles is `pl.tile.add`, of two tensors `pl.tensor.add`. See
[Choosing a namespace](../user/ops/00-dispatch.md).

`pl.select(condition, true_value, false_value)` selects per element using a packed
Tile predicate or a MaskReg inside `pl.reg_scope()`.

## A5 MX

For ordinary FP8 multiplication, call `pl.matmul(a, b)` with E4M3FN or E5M2
chosen independently for each input. For rank-2 FP32 inputs, set
`tf32_mode="round_even"` or `"round_away"` to round inputs to HF32 with ties
to even or away from zero respectively. Accumulation stays FP32.

When 32 elements along K share a scale, use `pl.mx.matmul_mx(a, sa, b, sb)`.
Each data operand is followed by its FP8E8M0 scales. For M=64, K=128 and
N=256 the logical dimensions are as follows.

| Argument | Logical shapes | Meaning |
| -------- | -------------- | ------- |
| `a`, `sa` | `[64, 128]`, `[64, 4]` | Four groups per row |
| `b`, `sb` | `[128, 256]`, `[4, 256]` | Four groups per column |
| Result | `[64, 256]` | FP32 accumulation |

`pl.mx.quant_mx(src, group_axis=1)` returns the left operand and scales.
Use `group_axis=0` for the right operand. Tensor calls materialize results
in GM. Tile calls can feed Cube on chip. The table gives logical matmul
dimensions. See [data types](../user/language/00-types.md) for packed FP4
byte counts and scale layouts and the [quantized matmul examples](../../../tests/st/runtime/ops/test_quantized_matmul_mx.py)
for input layouts when quantizing either side.

To quantize FP32 results per row, use `pl.quant(src, scale)` for INT8 or
`pl.quant(src, scale, offset)` for UINT8. Each row is scaled, optionally
shifted, rounded to nearest with ties to even and saturated to the output range.

## A5 Cache

For read-only streaming weights, place `pl.set_cache_policy(weight, pl.CachePolicy.NOT_ALLOC_KEEP)`
directly in the body of `pl.at` or `pl.spmd`. For one read, pass
`cache=pl.CachePolicy.NOT_ALLOC_KEEP` to the corresponding `pl.load`.
The explicit load policy takes precedence. Keep the bytes read-only throughout
execution, including accesses through aliases.

::: pypto.language
    options:
      show_root_heading: false
      show_submodules: false
      filters:
        - "!^_"
        - "!^(parser|optimizations|adir|array|prefetch|tile|system|tensor)$"
