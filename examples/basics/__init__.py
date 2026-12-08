# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Language fundamentals, one concept per example.

01_hello_world.py           — a 128x128 add
02_elementwise.py           — tile add, multiply, and chunking
03_scalar_ops.py            — scaling a tile by a constant
04_activation.py            — ReLU, SiLU, GELU, SwiGLU, and GeGLU
05_matmul.py                — matrix multiplication on the cube
06_concat.py                — tile concatenation
07_cross_function_calls.py  — calling and inlining JIT helpers
"""

import importlib
import sys

_ALIASES = {
    "hello_world": "01_hello_world",
    "elementwise": "02_elementwise",
    "scalar_ops": "03_scalar_ops",
    "activation": "04_activation",
    "matmul": "05_matmul",
    "concat": "06_concat",
    "cross_function_calls": "07_cross_function_calls",
}

for _alias, _numbered in _ALIASES.items():
    _mod = importlib.import_module(f".{_numbered}", __package__)
    globals()[_alias] = _mod
    sys.modules[f"{__package__}.{_alias}"] = _mod
