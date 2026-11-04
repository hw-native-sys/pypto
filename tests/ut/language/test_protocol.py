# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Contract tests for the shared staged-value protocol."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pypto.language as pl
import pytest
from pypto import DataType, ir
from pypto.ir import IRBuilder
from pypto.language.diagnostics import ParserSyntaxError
from pypto.language.facade import FACADE_TYPES, PARAMETERLESS_FACADES, is_facade
from pypto.language.protocol import (
    SupportsTraceBind,
    SupportsTraceEnter,
    SupportsTraceIter,
    TraceContext,
    is_staged,
    is_staged_annotation,
)

if TYPE_CHECKING:
    from pypto.language.tracing.semantics import PtoFrame


class _TraceIterable:
    def __trace_iter__(self, ctx: object) -> object:
        return ctx


class _TraceContextManager:
    def __trace_enter__(
        self, ctx: object, as_name: str | None = None, single_call_body: bool = False
    ) -> object:
        return (ctx, as_name, single_call_body)


class _HostValue:
    pass


def test_trace_protocols_are_structural() -> None:
    iterable = _TraceIterable()
    context_manager = _TraceContextManager()

    assert isinstance(iterable, SupportsTraceIter)
    assert isinstance(context_manager, SupportsTraceEnter)
    assert not isinstance(_HostValue(), SupportsTraceIter)
    assert is_staged(iterable)
    assert is_staged(context_manager)
    assert not is_staged(_HostValue())


def test_trace_bind_protocol_requires_hook() -> None:
    class Bindable:
        def __trace_bind__(self, ctx: object, name: str) -> None:
            return None

    assert not is_staged(Bindable())
    assert isinstance(Bindable(), SupportsTraceBind)
    assert not isinstance(_HostValue(), SupportsTraceBind)


def test_facade_and_annotation_sets_are_closed() -> None:
    assert FACADE_TYPES
    assert all(isinstance(facade, type) for facade in FACADE_TYPES)
    assert all(isinstance(facade, type) for facade in PARAMETERLESS_FACADES)
    assert all(is_facade(facade()) for facade in PARAMETERLESS_FACADES)
    assert all(is_staged_annotation(facade) for facade in PARAMETERLESS_FACADES)
    assert not is_staged_annotation(_HostValue)


@pytest.mark.parametrize("value", [None, 1, "host", [1], (1,), object(), _HostValue])
def test_host_values_are_not_staged(value: object) -> None:
    assert not is_staged(value)
    assert not is_staged_annotation(value)


@pytest.mark.parametrize(
    "annotation",
    [pl.Tensor[[4], pl.FP32], pl.Tile[[4], pl.FP32], pl.Scalar[pl.INT32], pl.Tuple[pl.Scalar[pl.INT32]]],
)
def test_subscript_facade_annotations(annotation: object) -> None:
    assert is_facade(annotation)
    assert is_staged(annotation)
    assert is_staged_annotation(annotation)
    assert not is_staged_annotation(type(annotation))


def test_raw_expression_requires_facade() -> None:
    expr = ir.ConstInt(1, DataType.INT32, ir.Span.unknown())
    assert not is_staged(expr)
    assert is_staged(pl.Scalar(expr=expr))


def test_register_expression_is_a_facade() -> None:
    expr = ir.Var("mask", ir.RegType(64, DataType.BOOL, ir.RegKind.MaskReg), ir.Span.unknown())
    register = pl.Reg(expr)
    assert is_facade(register)
    assert is_staged(register)


@pytest.mark.parametrize("annotation", [pl.Reg[64, pl.FP32], pl.Reg[64, pl.BOOL, pl.RegKind.MaskReg]])
def test_register_annotations_are_staged_annotations(annotation: object) -> None:
    # Reg subscriptions return raw IR types, unlike other facade annotations.
    assert isinstance(annotation, ir.RegType)
    assert is_staged_annotation(annotation)
    assert not is_facade(annotation)
    assert not is_staged(annotation)
    assert not is_staged_annotation(pl.Reg)


def test_context_function_attrs_use_builder_validation() -> None:
    builder = IRBuilder()
    runtime = SimpleNamespace(collected_statement=lambda: False)
    frame = SimpleNamespace(
        _sema=SimpleNamespace(_builder=builder, _name="contract"),
        _require_rt=lambda: runtime,
    )
    ctx = TraceContext(cast("PtoFrame", frame))
    with builder.function("contract"):
        ctx.collect_func_attr({"contract_key": 1})
        with pytest.raises(ParserSyntaxError, match="contract_key"):
            ctx.collect_func_attr({"contract_key": 2})
        runtime.collected_statement = lambda: True
        with pytest.raises(ParserSyntaxError, match="before every other statement"):
            ctx.collect_func_attr({"late_key": 3})


def test_context_eval_checks_pending_state_before_emission() -> None:
    builder = IRBuilder()
    pending = True

    def reject_pending(reason: str) -> None:
        if pending:
            raise ParserSyntaxError(f"Pending result prevents {reason}")

    frame = SimpleNamespace(
        _sema=SimpleNamespace(_builder=builder),
        _reject_pending_carry=lambda reason: None,
        _require_no_pending_result=reject_pending,
    )
    ctx = TraceContext(cast("PtoFrame", frame))
    expr = ir.ConstInt(7, DataType.INT32, ir.Span.unknown())
    with builder.function("contract") as func:
        with pytest.raises(ParserSyntaxError, match="Pending result"):
            ctx.eval(expr)
        pending = False
        ctx.eval(expr)
    result = func.get_result()
    assert result is not None
    assert isinstance(result.body, ir.EvalStmt)
    assert result.body.expr.same_as(expr)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
