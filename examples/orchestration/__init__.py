# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Task dependencies, graph routing, and phase coordination.

01_task_graph.py                   — inferred and declared dependency edges
02_vector_dag.py                   — a DAG of three InCore kernels
03_moe_graph_predicate.py          — MoE routing with dispatch predicates in a recorded graph
04_phase_fence_dep_compression.py  — dependency compression across fan-out stages
"""

import importlib
import sys

_ALIASES = {
    "task_graph": "01_task_graph",
    "vector_dag": "02_vector_dag",
    "moe_graph_predicate": "03_moe_graph_predicate",
    "phase_fence_dep_compression": "04_phase_fence_dep_compression",
}

for _alias, _numbered in _ALIASES.items():
    _mod = importlib.import_module(f".{_numbered}", __package__)
    globals()[_alias] = _mod
    sys.modules[f"{__package__}.{_alias}"] = _mod
