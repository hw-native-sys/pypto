# `pl`

直接挂在 `pl` 上的名字 —— 装饰器、类型、控制流构造，以及按类型分派的算子包装。这里的算子按你传进去的东西分派：两个 tile 的 `pl.add` 就是 `pl.tile.add`，两个张量的就是 `pl.tensor.add`。见[选择命名空间](../user/ops/00-dispatch.md)。

`pl.select(condition, true_value, false_value)` 根据打包的 Tile 谓词或 `pl.reg_scope()` 内的 MaskReg 逐元素选择。

## A5 MX

普通 FP8 矩阵乘使用 `pl.matmul(a, b)`，两侧可分别选用 E4M3FN 或 E5M2。
对于二维 FP32 输入，`tf32_mode="round_even"` 或 `"round_away"` 让输入按 HF32
舍入，中点分别取偶数或远离零，累加保持 FP32。

当每 32 个 K 方向的元素共用一个缩放系数时，使用 `pl.mx.matmul_mx(a, sa, b, sb)`。
每个数据参数后紧跟自己的 FP8E8M0 系数。以逻辑尺寸 M=64、K=128、N=256 为例：

| 参数 | 逻辑形状 | 含义 |
| ---- | -------- | ---- |
| `a`、`sa` | `[64, 128]`、`[64, 4]` | 每行有 4 组 |
| `b`、`sb` | `[128, 256]`、`[4, 256]` | 每列有 4 组 |
| 返回值 | `[64, 256]` | FP32 累加结果 |

`pl.mx.quant_mx(src, group_axis=1)` 返回左操作数及系数，右操作数使用
`group_axis=0`。Tensor 版本把结果放在 GM，Tile 版本可在片上交给矩阵核。
上表给出矩阵乘的逻辑维度。打包 FP4 的字节数及系数布局见[数据类型](../user/language/00-types.md)。
[量化与乘法示例](../../../tests/st/runtime/ops/test_quantized_matmul_mx.py)展示了两侧分别量化时的输入排布。

若要把 FP32 结果按行量化为整数，使用 `pl.quant(src, scale)` 得到 INT8，
或用 `pl.quant(src, scale, offset)` 得到 UINT8。每行先乘缩放系数，再加可选偏移，
按最近偶数舍入并饱和到目标范围。

## A5 Cache

对整个作用域只读、流式访问的权重，可在 `pl.at` 或 `pl.spmd` 的直接作用域内
单独写一行 `pl.set_cache_policy(weight, pl.CachePolicy.NOT_ALLOC_KEEP)`。
若只有一次读取需要该策略，在对应的 `pl.load` 上传入
`cache=pl.CachePolicy.NOT_ALLOC_KEEP`。显式加载策略优先。执行期间须保证
没有其他写入者修改这些字节，包括通过别名写入。

::: pypto.language
    options:
      show_root_heading: false
      show_submodules: false
      filters:
        - "!^_"
        - "!^(parser|optimizations|adir|array|prefetch|tile|system|tensor)$"
