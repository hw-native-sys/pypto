# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Type wrappers for the distributed DSL.

Exposes:

* :class:`DistributedTensor` — annotation form of
  ``ir.DistributedTensorType``.
* :class:`CommCtx` — annotation + value wrapper for
  ``ir.CommCtxType`` (the handle returned by ``pld.system.get_comm_ctx``).

Mirrors :mod:`pypto.language.typing` for the single-device DSL.
"""

from pypto.language.typing.type_utils import register_facade
from pypto.pypto_core.ir import CommCtxType, DistributedTensorType

from .comm_ctx import CommCtx
from .distributed_tensor import DistributedTensor

# Register specialized types here so the shared typing layer stays independent
# of distributed imports and wrapping preserves the distributed tensor subtype.
register_facade(DistributedTensorType, DistributedTensor)
register_facade(CommCtxType, CommCtx)

__all__ = ["CommCtx", "DistributedTensor"]
