# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Multi-kernel models and vLLM Ascend integrations.

01_ffn.py                — FFN modules with a shared matmul kernel
02_flash_attention.py    — flash attention with loop-carried state
03_llama_mini.py          — single-head LLaMA 7B
paged_attention/         — five variants from basic to SPMD
deepseek_v4_flash/       — DeepSeek V4 Flash vLLM Ascend integration
qwen3_tp/                — tensor-parallel Qwen3 vLLM Ascend integration
vllm_ascend_utils.py     — shared utilities for the vLLM Ascend workers
"""

import importlib
import sys

_ALIASES = {
    "ffn": "01_ffn",
    "flash_attention": "02_flash_attention",
    "llama_mini": "03_llama_mini",
}

for _alias, _numbered in _ALIASES.items():
    _mod = importlib.import_module(f".{_numbered}", __package__)
    globals()[_alias] = _mod
    sys.modules[f"{__package__}.{_alias}"] = _mod
