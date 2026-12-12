# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Static register annotations and runtime wrappers for logical Reg values."""

from typing import TYPE_CHECKING, cast

from pypto.pypto_core import DataType, ir
from pypto.pypto_core.ir import RegKind, RegType

if TYPE_CHECKING:
    from .scalar import Scalar


class Reg:
    """Use ``Reg[lanes, dtype, kind]``; the default kind is VecReg."""

    def __class_getitem__(cls, item: object) -> RegType:
        if not isinstance(item, tuple):
            raise TypeError("Reg requires [lanes, dtype, optional kind] notation")
        fields = cast(tuple[object, ...], item)
        if len(fields) not in (2, 3):
            raise TypeError("Reg requires [lanes, dtype, optional kind] notation")
        shape, dtype = fields[:2]
        kind = fields[2] if len(fields) == 3 else RegKind.VecReg
        if not isinstance(shape, int) or isinstance(shape, bool):
            raise TypeError("Reg lanes must be a static positive integer")
        if not isinstance(dtype, DataType) or not isinstance(kind, RegKind):
            raise TypeError("Reg requires a DataType and a RegKind")
        return RegType(shape, dtype, kind)

    def __init__(self, expr: object) -> None:
        if not isinstance(expr, ir.Expr):
            raise TypeError("Reg requires an expression with VecReg or MaskReg type")
        reg_type = expr.type
        if not isinstance(reg_type, RegType) or reg_type.kind == RegKind.UReg:
            raise TypeError("Reg requires an expression with VecReg or MaskReg type")
        self._expr = expr

    def unwrap(self) -> ir.Expr:
        """Return the underlying register expression."""
        return self._expr

    if TYPE_CHECKING:
        __hash__ = object.__hash__

        # Operator syntax is interpreted by the DSL parser inside reg_scope.
        def __add__(self, other: "Reg | Scalar | int | float") -> "Reg": ...
        def __radd__(self, other: "Reg | Scalar | int | float") -> "Reg": ...
        def __sub__(self, other: "Reg | Scalar | int | float") -> "Reg": ...
        def __rsub__(self, other: "Reg | Scalar | int | float") -> "Reg": ...
        def __mul__(self, other: "Reg | Scalar | int | float") -> "Reg": ...
        def __rmul__(self, other: "Reg | Scalar | int | float") -> "Reg": ...
        def __truediv__(self, other: "Reg | Scalar | int | float") -> "Reg": ...
        def __rtruediv__(self, other: "Reg | Scalar | int | float") -> "Reg": ...
        def __lt__(self, other: "Reg | Scalar | int | float") -> "Reg": ...
        def __le__(self, other: "Reg | Scalar | int | float") -> "Reg": ...
        def __gt__(self, other: "Reg | Scalar | int | float") -> "Reg": ...
        def __ge__(self, other: "Reg | Scalar | int | float") -> "Reg": ...
        def __eq__(self, other: object) -> "Reg": ...  # type: ignore[override]
        def __ne__(self, other: object) -> "Reg": ...  # type: ignore[override]
        def __and__(self, other: "Reg") -> "Reg": ...
        def __or__(self, other: "Reg") -> "Reg": ...
        def __xor__(self, other: "Reg") -> "Reg": ...
        def __lshift__(self, other: "Reg") -> "Reg": ...
        def __rshift__(self, other: "Reg") -> "Reg": ...
        def __neg__(self) -> "Reg": ...
        def __invert__(self) -> "Reg": ...
