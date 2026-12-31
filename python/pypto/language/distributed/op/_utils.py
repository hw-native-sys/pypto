# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Shared helpers for ``pld.*`` DSL wrappers."""

from typing import Any, overload

from pypto.language.op._utils import _normalize_intlike
from pypto.language.typing import AsyncEvent
from pypto.language.typing.tensor import TensorT
from pypto.pypto_core import ir as _ir
from pypto.pypto_core.ir import Expr


def _wrap_async_transfer_result(dst: TensorT, call: _ir.Call) -> tuple[TensorT, AsyncEvent]:
    """Return the staged tuple producer for one transfer submission.

    The runtime Tuple facade keeps direct and traced calls on the same
    structural path. It also lets the op boundary attach call-site attrs to
    the shared producer before callers project the destination and event.
    """
    from pypto.language.typing.type_utils import (  # noqa: PLC0415 - avoid the distributed typing cycle
        wrap_expr,
    )

    return wrap_expr(call, call.type)  # type: ignore[return-value]


def _unwrap(value: Any) -> Any:
    """Unwrap a DSL wrapper (Tensor / Tile / Scalar / Ptr / CommCtx / ...) to ``ir.Expr``.

    Falls through unchanged for raw ``ir.Expr`` and primitive ``int`` /
    ``float`` values (which downstream IR builders normalise to ``ConstInt`` /
    ``ConstFloat``).
    """
    if hasattr(value, "unwrap"):
        return value.unwrap()
    return value


@overload
def _unwrap_distributed_tensors(op_name: str, *, target: Any) -> tuple[Expr]: ...


@overload
def _unwrap_distributed_tensors(op_name: str, *, signal: Any) -> tuple[Expr]: ...


@overload
def _unwrap_distributed_tensors(op_name: str, *, target: Any, signal: Any) -> tuple[Expr, Expr]: ...


@overload
def _unwrap_distributed_tensors(op_name: str, *, dst: Any) -> tuple[Expr]: ...


@overload
def _unwrap_distributed_tensors(op_name: str, *, src: Any) -> tuple[Expr]: ...


@overload
def _unwrap_distributed_tensors(op_name: str, *, dst: Any, src: Any) -> tuple[Expr, Expr]: ...


@overload
def _unwrap_distributed_tensors(
    op_name: str, *, target: Any, signal: Any, recv_counts: Any
) -> tuple[Expr, Expr, Expr]: ...


@overload
def _unwrap_distributed_tensors(
    op_name: str, *, target: Any, signal: Any, send_counts: Any
) -> tuple[Expr, Expr, Expr]: ...


def _unwrap_distributed_tensors(op_name: str, **named: Any) -> tuple[Expr, ...]:
    """Unwrap and validate DistributedTensor positional args for a ``pld.*`` op.

    Each kwarg is one positional argument by name (``dst=...``, ``src=...``,
    ``target=...``). Returns the unwrapped ``ir.Expr`` instances in the same
    order. Raises :class:`TypeError` with an op-named, role-tagged diagnostic
    when an argument is not a window-bound :class:`DistributedTensor`.

    Pass only operands that must be window-bound. For asymmetric transfers,
    validate the remote endpoint here and unwrap the local Tensor separately.
    """
    exprs: list[Expr] = []
    for role, value in named.items():
        expr = _unwrap(value)
        if not isinstance(expr, Expr) or not isinstance(expr.type, _ir.DistributedTensorType):
            got = _ir.python_print_type(expr.type) if isinstance(expr, Expr) else type(expr).__name__
            raise TypeError(f"{op_name} expects a DistributedTensor {role} (window-bound); got {got}")
        exprs.append(expr)
    return tuple(exprs)


__all__ = ["_normalize_intlike", "_unwrap", "_unwrap_distributed_tensors", "_wrap_async_transfer_result"]
