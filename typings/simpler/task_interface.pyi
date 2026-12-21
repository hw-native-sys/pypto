# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Consumed surface of ``simpler.task_interface``.

Mirrors the real module's re-exports: the nanobind wire types from
``_task_interface`` plus ``Buffer``/``Tensor`` re-exported through
``simpler.buffer``.
"""

from contextlib import AbstractContextManager
from dataclasses import dataclass

from _task_interface import (
    AddressSpace,
    ArgDirection,
    CallConfig,
    ChipCallable,
    ChipStorageTaskArgs,
    ChipTensor,
    CoreCallable,
    DataType,
    RuntimeEnv,
    TaskArgs,
    TensorArgType,
    get_element_size,
    scalar_to_uint64,
)
from _task_interface import SpmdTaskArgs as _SpmdTaskArgs

from .buffer import Buffer, Tensor, TensorTransfer

__all__ = [
    "MAX_TENSOR_DIMS",
    "AddressSpace",
    "CommBufferSpec",
    "ArgDirection",
    "Buffer",
    "CallConfig",
    "ChipCallable",
    "ChipStorageTaskArgs",
    "ChipTensor",
    "CoreCallable",
    "DataType",
    "RuntimeEnv",
    "SpmdTaskArgs",
    "TaskArgs",
    "Tensor",
    "TensorArgType",
    "TensorTransfer",
    "get_element_size",
    "scalar_to_uint64",
]

MAX_TENSOR_DIMS: int

class SpmdTaskArgs(_SpmdTaskArgs):
    def add_domain_context(self, domain: CommDomainHandle) -> None: ...

@dataclass
class CommBufferSpec:
    name: str
    dtype: str
    count: int
    nbytes: int
    load_from_host: bool = False
    store_to_host: bool = False

class GlobalDomainMember:
    buffers: dict[str, Buffer]

class CommDomainHandle:
    workers: tuple[int, ...]
    name: str
    def member(self, domain_rank: int) -> GlobalDomainMember: ...
    def request(self) -> AbstractContextManager[object]: ...
