# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Type wrappers for PyPTO Language DSL.

This module provides type annotation and runtime wrapper classes for PyPTO's language DSL:
- Scalar: Scalar values with specific data types
- Tensor: Multi-dimensional arrays in global memory
- Tile: Memory tiles in unified buffer memory for tile-level programming
- Tuple: Heterogeneous tuple for multiple return types
"""

from typing import TypeAlias

from pypto.language.typing._runtime_scalar import RuntimeScalar, runtime
from pypto.language.typing.array import Array
from pypto.language.typing.constexpr import ConstexprMarker, constexpr
from pypto.language.typing.direction import InOut, Out
from pypto.language.typing.dynamic import DynVar, dynamic
from pypto.language.typing.memref import MemRef, MemRefScope
from pypto.language.typing.prefetch_handle import AsyncEvent, AsyncSession, PrefetchAsyncContext
from pypto.language.typing.ptr import Ptr
from pypto.language.typing.reg import Reg
from pypto.language.typing.scalar import (
    RUNTIME,
    BoolLike,
    RuntimeScalarMarker,
    Scalar,
    predicate_to_expr,
)
from pypto.language.typing.tensor import Tensor
from pypto.language.typing.tile import Tile
from pypto.language.typing.tuple import Tuple
from pypto.language.typing.type_utils import (  # the facade-conversion funnel
    annotation_to_return_slots,
    annotation_to_return_types,
    annotation_to_type,
    as_int,
    facade_class_for_type,
    from_int,
    to_expr,
    to_int,
    wrap_expr,
)
from pypto.pypto_core.ir import Expr

IntLike: TypeAlias = int | Scalar | Expr
"""Type alias for shape/offset parameters that accept int literals, Scalar DSL values, or raw Expr."""

__all__ = [
    "RUNTIME",
    "Array",
    "AsyncEvent",
    "AsyncSession",
    "BoolLike",
    "ConstexprMarker",
    "DynVar",
    "InOut",
    "IntLike",
    "MemRef",
    "MemRefScope",
    "Out",
    "PrefetchAsyncContext",
    "Ptr",
    "Reg",
    "RuntimeScalar",
    "RuntimeScalarMarker",
    "Scalar",
    "Tensor",
    "Tile",
    "Tuple",
    "constexpr",
    "annotation_to_return_slots",
    "annotation_to_return_types",
    "facade_class_for_type",
    "annotation_to_type",
    "as_int",
    "dynamic",
    "predicate_to_expr",
    "runtime",
    "from_int",
    "to_expr",
    "to_int",
    "wrap_expr",
]
