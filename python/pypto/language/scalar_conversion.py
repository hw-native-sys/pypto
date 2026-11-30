# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Shared policy for declared scalar dtypes and conversion temporary names.

The parser applies this policy to annotated bindings, call arguments and
numeric returns. Additional frontends can use the same decision function.
Implicit conversion admits INDEX and fixed-width integers in either direction;
other mismatches require explicit conversion. See the user type guide under
"Declared scalar dtypes convert" for the supported pairs and value semantics.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from pypto.pypto_core import DataType, ir

__all__ = [
    "CONVERT",
    "REJECT",
    "ArgumentDecision",
    "conversion_target",
    "integer_constant_fits_dtype",
    "conversion_temp_name",
    "classify_scalar_conversion",
]

# Fixed-width integer widths that exist as *scalar* values. Four-bit dtypes are
# packed byte carriers in this IR (``pl.INT4`` / ``pl.UINT4`` are storage
# formats, and both backends reject them end-to-end), so a 4-bit scalar slot has
# no register to occupy. ``TASK_ID`` is an opaque handle and ``BOOL`` is a
# logical value: ``pl.cast`` spells the intended 0/1 mapping for the latter, and
# neither is an integer of some width.
_ADMITTED_INTEGER_BITS = frozenset({8, 16, 32, 64})


def integer_constant_fits_dtype(value: int, dtype: DataType) -> bool:
    """Return whether an integer literal has the declared dtype's value."""
    if dtype == DataType.INDEX:
        return True
    bits = dtype.get_bit()
    if bits == 0 or bits > 64 or not dtype.is_int():
        return False
    if dtype.is_unsigned_int():
        return value >= 0 and (bits >= 64 or value <= (1 << bits) - 1)
    return bits >= 64 or (-(1 << (bits - 1)) <= value <= (1 << (bits - 1)) - 1)


class ArgumentDisposition(Enum):
    """What the declaration says about one call-site argument."""

    ACCEPT = "accept"
    """The argument already is the declared type: nothing to emit."""

    CONVERT = "convert"
    """The argument is an admitted integer pair: convert to ``target``."""

    REJECT = "reject"
    """Outside the lattice: the layer's own refusal stands."""


CONVERT = ArgumentDisposition.CONVERT
REJECT = ArgumentDisposition.REJECT


@dataclass(frozen=True)
class ArgumentDecision:
    """One argument's verdict against its declared parameter type."""

    disposition: ArgumentDisposition
    target: DataType | None = None
    """The dtype the conversion must produce (``CONVERT`` only)."""
    reason: str | None = None
    """Why the pair is refused (``REJECT`` only), in the checker's wording."""


def _is_admitted_integer(dtype: DataType) -> bool:
    """Whether ``dtype`` is a fixed-width integer that exists as a scalar."""
    return dtype.is_int() and dtype.get_bit() in _ADMITTED_INTEGER_BITS


def conversion_target(declared: ir.Type, actual: ir.Type) -> DataType | None:
    """The dtype a conversion must produce, or ``None`` when no conversion applies.

    ``None`` covers both "already the declared type" and "not admitted"; callers
    distinguish them by comparing the dtypes themselves, because the two need
    different diagnostics.
    """
    if not isinstance(declared, ir.ScalarType) or not isinstance(actual, ir.ScalarType):
        return None
    declared_dtype = declared.dtype
    actual_dtype = actual.dtype
    if declared_dtype == actual_dtype:
        return None
    # Exactly one end is INDEX. INDEX -> INDEX and fixed-width -> fixed-width are
    # both outside the lattice: the first is an identity, the second is the
    # signedness/width policy the language does not state.
    if (declared_dtype == DataType.INDEX) == (actual_dtype == DataType.INDEX):
        return None
    other = actual_dtype if declared_dtype == DataType.INDEX else declared_dtype
    if not _is_admitted_integer(other):
        return None
    return declared_dtype


def classify_scalar_conversion(declared: ir.Type, actual: ir.Type) -> ArgumentDecision:
    """Decide one scalar argument against its declared parameter type.

    ``reason`` is filled for a refused dtype pair so the caller can raise in its
    own diagnostic shape without re-deriving the wording; the caller still owns
    every non-dtype mismatch (shape, layout, memory space, kind).
    """
    if not isinstance(declared, ir.ScalarType) or not isinstance(actual, ir.ScalarType):
        return ArgumentDecision(ArgumentDisposition.REJECT, reason="a different type kind")
    target = conversion_target(declared, actual)
    if target is not None:
        return ArgumentDecision(ArgumentDisposition.CONVERT, target=target)
    if declared.dtype == actual.dtype:
        return ArgumentDecision(ArgumentDisposition.ACCEPT)
    return ArgumentDecision(
        ArgumentDisposition.REJECT,
        reason=f"dtype {actual.dtype} against the declared {declared.dtype}",
    )


def conversion_temp_name(param_name: str, target: DataType) -> str:
    """The name both frontends give the temporary that carries a conversion.

    Derived from the parameter and the target dtype, so the same call site
    produces the same name on either lane — which is what lets the parity gate
    compare the two programs structurally instead of tolerating a rename. The
    leading underscore keeps it out of the author's namespace.
    """
    return f"_{param_name}_{str(target).lower()}"
