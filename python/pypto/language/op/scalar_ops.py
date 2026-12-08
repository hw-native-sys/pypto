# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Scalar GM accesses that bypass the local data cache."""

from collections.abc import Sequence

from pypto.ir.utils import _get_span_or_capture, _to_make_tuple
from pypto.pypto_core import DataType, ir

from ..typing import IntLike, Scalar, Tensor
from ._utils import _normalize_intlike


def _coordinates(indices: IntLike | Sequence[IntLike], span: ir.Span) -> ir.MakeTuple:
    return _to_make_tuple(_normalize_intlike(indices if isinstance(indices, Sequence) else [indices]), span)


def ld_dev(tensor: Tensor, indices: IntLike | Sequence[IntLike]) -> Scalar:
    """Read one GM integer on A5, bypassing the scalar L1 data cache.

    The load provides no acquire ordering for subsequent payload reads.
    """
    span = _get_span_or_capture()
    call = ir.create_op_call("scalar.ld_dev", [tensor.unwrap(), _coordinates(indices, span)], {}, span)
    return Scalar(expr=call)


def st_dev(tensor: Tensor, indices: IntLike | Sequence[IntLike], value: IntLike) -> Tensor:
    """Write one GM integer on A5, bypassing the scalar L1 data cache.

    When publishing a ready flag, order earlier payload writes before this store.
    """
    span = _get_span_or_capture()
    if isinstance(value, ir.ConstInt) and value.dtype == DataType.INDEX:
        value = value.value
    if isinstance(value, int):
        tensor_type = tensor.unwrap().type
        if not isinstance(tensor_type, ir.TensorType):
            raise TypeError("st_dev requires a GM tensor")
        operand = ir.ConstInt(value, tensor_type.dtype, span)
    else:
        operand = value.unwrap() if isinstance(value, Scalar) else value
    call = ir.create_op_call(
        "scalar.st_dev", [tensor.unwrap(), _coordinates(indices, span), operand], {}, span
    )
    return Tensor(expr=call)
