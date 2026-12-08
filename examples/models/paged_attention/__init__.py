# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Paged attention examples from basic to SPMD execution.

01_basic.py         — a four-kernel paged attention pipeline
02_batch.py         — batch loops inside the kernels
03_dynamic.py       — dynamic shapes with pl.dynamic
04_multi_config.py  — shape and configuration metadata derived at runtime
05_spmd.py          — batch parallelism across SPMD blocks
"""

import importlib
import sys

_ALIASES = {
    "basic": "01_basic",
    "batch": "02_batch",
    "dynamic": "03_dynamic",
    "multi_config": "04_multi_config",
    "spmd": "05_spmd",
}

for _alias, _numbered in _ALIASES.items():
    _mod = importlib.import_module(f".{_numbered}", __package__)
    globals()[_alias] = _mod
    sys.modules[f"{__package__}.{_alias}"] = _mod
