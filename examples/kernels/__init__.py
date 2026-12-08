# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Kernel patterns for fusion, tiling, and reductions.

01_fused_linear.py       — cube matmul with vector bias-add and ReLU
02_softmax.py            — numerically stable row-wise softmax
03_normalization.py      — RMSNorm and LayerNorm
04_matmul_acc.py         — matmul with K-dimension tiling and accumulation
05_assemble.py           — assembling tiles into a destination
06_dyn_valid_shape.py    — runtime valid extents in branches and loops
07_split_k.py            — parallel K reduction with atomic add
08_auto_tile_matmul.py   — compiler-driven L0 matmul tiling
09_mixed_kernel.py       — cube and vector work in one scope with pl.split
"""

import importlib
import sys

_ALIASES = {
    "fused_linear": "01_fused_linear",
    "softmax": "02_softmax",
    "normalization": "03_normalization",
    "matmul_acc": "04_matmul_acc",
    "assemble": "05_assemble",
    "dyn_valid_shape": "06_dyn_valid_shape",
    "split_k": "07_split_k",
    "auto_tile_matmul": "08_auto_tile_matmul",
    "mixed_kernel": "09_mixed_kernel",
}

for _alias, _numbered in _ALIASES.items():
    _mod = importlib.import_module(f".{_numbered}", __package__)
    globals()[_alias] = _mod
    sys.modules[f"{__package__}.{_alias}"] = _mod
