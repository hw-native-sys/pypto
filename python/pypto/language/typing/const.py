# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The typed-constant builder for executed DSL operands.

This is a facade-value-constructor — it yields an IR ``Const*`` node
wrapped in a ``Scalar`` so that a bind stages a typed local and the
typed staged initialization requirement holds.
"""

from typing import TYPE_CHECKING

from pypto.ir.utils import _const_at_dtype  # noqa: PLC2701
from pypto.pypto_core import DataType
from pypto.pypto_core import ir as _ir

if TYPE_CHECKING:
    # ``Scalar`` is the return type; a top-level runtime import would cycle
    # (``scalar`` imports ``type_utils``), so it is only needed for checking.
    from pypto.language.typing import Scalar


def const(value: bool | int | float, dtype: DataType) -> "Scalar":
    """Create a typed constant with an explicit dtype.

    The parser frontend intercepts ``pl.const()`` at parse time and builds a
    ``ConstBool``, ``ConstInt``, or ``ConstFloat`` with the specified dtype.
    This builder reifies an executed operand as a Scalar wrapping the
    constant node. It is shared by conversion consumers through ``from_int``;
    the public parsing spelling keeps its existing stub behavior.

    Args:
        value: Boolean, integer, or floating-point value
        dtype: DataType for the constant; boolean values require ``BOOL`` and
            non-integral floats require a floating-point dtype

    Returns:
        A ``Scalar`` wrapping the typed constant node.
    """
    from pypto.language.typing import Scalar  # noqa: PLC0415 (avoid import cycles)

    span = _ir.Span.unknown()
    if isinstance(value, bool):
        if dtype != DataType.BOOL:
            raise TypeError("boolean constants require dtype=pl.BOOL")
        expr = _ir.ConstBool(value, span)
    else:
        try:
            expr = _const_at_dtype(value, dtype, span)
        except ValueError as e:
            raise TypeError(str(e)) from e
    return Scalar(expr=expr)
