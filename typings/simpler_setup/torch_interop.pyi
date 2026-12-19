# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Consumed surface of ``simpler_setup.torch_interop``."""

import torch
from simpler.task_interface import ChipTensor, DataType, Tensor
from simpler.worker import Worker

def torch_dtype_to_datatype(dt: object) -> DataType: ...
def make_chip_tensor_arg(tensor: torch.Tensor) -> ChipTensor: ...
def make_tensor_arg(worker: Worker, tensor: torch.Tensor) -> Tensor: ...

__all__ = [
    "make_chip_tensor_arg",
    "make_tensor_arg",
    "torch_dtype_to_datatype",
]
