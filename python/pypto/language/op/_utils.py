# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Helpers shared by the DSL op wrappers.

Kept private: these adapt DSL-level values (``Scalar``, ``IntLike``) to the raw
``ir.Expr`` the C++ bindings accept. The tensor, tile, and distributed wrappers
all need the same coercion, so it lives here once rather than as a copy in each
namespace.
"""

from collections.abc import Sequence

from pypto.ir.utils import _get_span_or_capture, _normalize_scalar_operand
from pypto.pypto_core import DataType
from pypto.pypto_core.ir import CachePolicy, Expr

from ..typing import IntLike, Scalar
from ..typing._host import coerce_host_scalar


def _write_value(dest: Expr, value: Scalar | Expr | int | float, op_name: str) -> Expr:
    """Give a bare numeric literal the destination element type at a scalar write."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return _normalize_scalar_operand(
            dest, value, _get_span_or_capture(), fallback_int_dtype=DataType.INDEX
        )
    return value.unwrap() if isinstance(value, Scalar) else coerce_host_scalar(value, op_name, "value")


def _normalize_intlike(seq: Sequence[IntLike]) -> list[int | Expr]:
    """Unwrap Scalar elements to Expr so the sequence matches C++ binding types."""
    return [elem.unwrap() if isinstance(elem, Scalar) else elem for elem in seq]


def _tile_read_cache_policy(cache: CachePolicy | None, op_name: str) -> int | None:
    """Keep omission distinct from an explicit DEFAULT that overrides a scope."""
    if cache is None:
        return None
    # The IR printer also spells DEFAULT and BYPASS as plain integer IDs.
    # Reject bool and unrelated IntEnums before they lose their type.
    if type(cache) not in (CachePolicy, int):
        raise TypeError(f"{op_name} cache must be CachePolicy, got {type(cache).__name__}")
    return int(cache)


__all__ = ["_normalize_intlike", "_tile_read_cache_policy", "_write_value"]
