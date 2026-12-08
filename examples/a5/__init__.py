# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Ascend A5 examples for register instructions, SIMT, and VF integration.

01_register_add_mul.py        — register-scope addition and multiplication
02_simt_compaction.py          — warp compaction with ballot or shuffle scan
03_simt_row_update.py          — SIMT row updates in a mixed Tile/SIMT kernel
04_simt_strided_copy.py        — strided copies between GM views
05_simt_atomic_histogram.py    — histogram counts and membership masks
06_simt_scalar_conversion.py   — scalar conversions, rounding, and bitcasts
07_vf_emitc_vpto.py            — persistent Tile/VF adapter with EmitC/VPTO
08_vf_adapter_ub_overlap.py    — overlapping UB views in a Tile/VF adapter
cannbotdsl/                    — optional external DSL examples for PV context and QK scores
"""
