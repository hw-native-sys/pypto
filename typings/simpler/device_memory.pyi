# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Consumed surface of ``simpler.device_memory``."""

from .buffer import Buffer, FixedMemoryAddress

class DynamicDeviceMemory:
    def malloc(self, nbytes: int, *, exportable: bool = ...) -> Buffer: ...
    def free(self, handle: Buffer) -> None: ...

class FixedDeviceMemory:
    def get_base_addr(self, memory: str | None = ..., *, coreid: int | None = ...) -> FixedMemoryAddress: ...
