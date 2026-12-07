# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""MX matrix operations, scale layouts, and packed element types."""

from pypto.pypto_core import DataType
from pypto.pypto_core.ir import TensorLayout

from .tile_ops import gemv_mx, gemv_mx_acc, gemv_mx_bias, matmul_mx_acc, matmul_mx_bias, tmov_x2zz
from .unified_ops import matmul_mx, quant_mx

MX_A_ZZ = TensorLayout.MX_A_ZZ
MX_B_NN = TensorLayout.MX_B_NN
MX_A_ND = TensorLayout.MX_A_ND
FP4E2M1X2 = DataType.FP4E2M1X2
FP4E1M2X2 = DataType.FP4E1M2X2

__all__ = [
    "matmul_mx",
    "matmul_mx_acc",
    "matmul_mx_bias",
    "gemv_mx",
    "gemv_mx_acc",
    "gemv_mx_bias",
    "quant_mx",
    "tmov_x2zz",
    "MX_A_ZZ",
    "MX_B_NN",
    "MX_A_ND",
    "FP4E2M1X2",
    "FP4E1M2X2",
]
