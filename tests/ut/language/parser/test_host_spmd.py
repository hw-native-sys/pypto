# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Logical HOST ranks, reference selection and template scope isolation."""

from textwrap import indent

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto import ir
from pypto.language.parser.diagnostics import (
    ParserError,
    ParserSyntaxError,
    ParserTypeError,
    UndefinedVariableError,
)
from pypto.language.typing import annotation_to_type, wrap_expr


def _parse_host(body: str, *, annotation: str = "pl.Array[2, pl.Tensor[[8], pl.FP32]]") -> ir.Program:
    source = f"""@pl.program
class Program:
    @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
    def chip(self, shard: pl.Tensor[[8], pl.FP32], rank: pl.Scalar[pl.INDEX]):
        return

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host(self, shards: {annotation}, count: pl.Scalar[pl.INDEX]):
{indent(body, "        ")}
"""
    parsed = pl.parse(source)
    assert isinstance(parsed, ir.Program)
    return parsed


def test_host_spmd_tracks_ordered_members_and_array_references():
    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(
            self,
            x: pl.Tensor[[8], pl.FP32],
            weights: pl.Tensor[[8], pl.FP32],
            outputs: pl.Out[pl.Tensor[[8], pl.FP32]],
            rank: pl.Scalar[pl.INDEX],
        ):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(
            self,
            x: pl.Tensor[[2, 8], pl.FP32],
            weights: pl.Array[2, pl.Tensor[[8], pl.FP32]],
            outputs: pl.Out[pl.Array[2, pl.Tensor[[8], pl.FP32]]],
        ):
            with pld.spmd([2, 0]):
                rank = pld.rank_idx()
                self.chip(x[rank], weights[rank], pl.array.get_element(outputs, rank), rank)

    host = Program["host"]
    assert host is not None
    scope = host.body
    assert isinstance(scope, ir.SpmdScopeStmt)
    assert scope.attrs["workers"] == [2, 0]
    assert isinstance(scope.body, ir.SeqStmts)
    rank, launch = scope.body.stmts
    assert isinstance(rank, ir.AssignStmt)
    assert rank.var.type == ir.ScalarType(pl.INDEX)
    assert isinstance(rank.value, ir.Call)
    assert rank.value.op.name == ir.get_op("dist.rank_idx").name
    # A leading index selects a view only for ordinary Tensor inputs.
    assert isinstance(launch, ir.EvalStmt)
    assert isinstance(launch.expr, ir.Call)
    x, w, out, arg = launch.expr.args
    assert isinstance(x, ir.Call) and x.op.name == ir.get_op("tensor.slice").name
    for selection, param in ((w, host.params[1]), (out, host.params[2])):
        assert isinstance(selection, ir.Call)
        assert selection.op.name == ir.get_op("tensor_array.get_element").name
        assert isinstance(param.type, ir.TensorArrayType)
        assert selection.type == param.type.element_type
        assert selection.args[0].same_as(param)
        assert selection.args[1].same_as(rank.var)
    assert arg.same_as(rank.var)
    assert host.param_directions[2] == ir.ParamDirection.Out
    text = ir.python_print(Program, format=False)
    assert "with pld.spmd([2, 0])" in text
    ir.assert_structural_equal(Program, pl.parse(text))


def test_host_spmd_deps_and_capture_stay_on_outer_dispatch():
    program = _parse_host(
        """with pld.spmd(2) as first:
    r = pld.rank_idx()
    self.chip(shards[r], r)
with pld.spmd(workers=[1, 0], deps=[first]) as second:
    r = pld.rank_idx()
    self.chip(shards[r], r)"""
    )
    host = program["host"]
    assert host is not None and isinstance(host.body, ir.SeqStmts)
    first, second = [s for s in host.body if isinstance(s, ir.SpmdScopeStmt)]
    assert first.attrs["workers"] == [0, 1]
    assert second.attrs["workers"] == [1, 0]
    assert second.attrs["manual_dep_edges"][0].same_as(first.attrs["task_id_var"])
    assert isinstance(first.body, ir.SeqStmts) and isinstance(second.body, ir.SeqStmts)
    lhs, rhs = first.body.stmts[0], second.body.stmts[0]
    assert isinstance(lhs, ir.AssignStmt) and isinstance(rhs, ir.AssignStmt)
    assert not lhs.var.same_as(rhs.var)
    ir.assert_structural_equal(program, pl.parse(ir.python_print(program, format=False)))


def test_host_spmd_rank_does_not_write_through_a_shadowed_outer_name():
    program = _parse_host(
        """with pld.spmd(2):
    count = pld.rank_idx()
    self.chip(shards[count], count)
self.chip(shards[0], count, worker=0)"""
    )
    host = program["host"]
    assert host is not None and isinstance(host.body, ir.SeqStmts)
    scope, after = host.body.stmts
    assert isinstance(scope, ir.SpmdScopeStmt) and isinstance(scope.body, ir.SeqStmts)
    local = scope.body.stmts[0]
    assert isinstance(local, ir.AssignStmt) and not local.var.same_as(host.params[1])
    assert isinstance(after, ir.EvalStmt) and isinstance(after.expr, ir.Call)
    assert after.expr.args[1].same_as(host.params[1])


def test_tensor_array_host_dynamic_index_round_trip():
    program = _parse_host(
        """for r in pl.range(2):
    shard = shards[(r + 1) % 2]
    self.chip(shard, r, worker=r)"""
    )
    text = ir.python_print(program, format=False)
    assert "pl.array.get_element(shards," in text
    ir.assert_structural_equal(program, pl.parse(text))


def test_tensor_array_annotation_and_direct_facade_preserve_element_type():
    array_type = annotation_to_type(pl.Array[2, pl.Tensor[[8], pl.FP32]])
    assert isinstance(array_type, ir.TensorArrayType) and array_type.extent == 2
    shards = wrap_expr(ir.Var("shards", array_type, ir.Span.unknown()), array_type)
    assert isinstance(shards, pl.Array)
    item = shards[1]
    assert isinstance(item, pl.Tensor)
    assert item.unwrap().type == array_type.element_type
    with pytest.raises(TypeError, match="replace a Tensor array element"):
        shards[0] = 1
    with pytest.raises(TypeError, match="integer"):
        _ = shards[True]


@pytest.mark.parametrize("workers", ["0", "-1", "False", "[]", "[1, 1]", "[-1, 0]", "[True]", "count"])
def test_host_spmd_rejects_invalid_workers(workers):
    with pytest.raises(ParserTypeError, match="worker"):
        _parse_host(f"with pld.spmd({workers}):\n    self.chip(shards[0], 0)")


@pytest.mark.parametrize("spelling", ["worker=0", "device=0", 'attrs={"worker": 0}'])
def test_host_spmd_rejects_competing_placement(spelling):
    with pytest.raises(ParserSyntaxError, match="already selects workers"):
        _parse_host(f"with pld.spmd(2):\n    self.chip(shards[0], 0, {spelling})")


@pytest.mark.parametrize(
    ("body", "error", "message"),
    [
        ("rank = pld.rank_idx()", ParserSyntaxError, "requires an enclosing"),
        ("for r in pld.spmd(2):\n    self.chip(shards[r], r)", ParserSyntaxError, "HOST scope"),
        ("with pld.spmd(count):\n    self.chip(shards[0], 0)", ParserTypeError, "compile-time"),
        ("with pld.spmd(2):\n    r = pld.rank_idx()", ParserSyntaxError, "exactly one"),
        (
            "with pld.spmd(2):\n    _, tid = pl.submit(self.chip, shards[0], 0)",
            ParserSyntaxError,
            "nested submit",
        ),
        (
            "with pld.spmd(2):\n    self.chip(shards[0], 0)\n    self.chip(shards[1], 1)",
            ParserSyntaxError,
            "exactly one",
        ),
        (
            "with pld.spmd(2):\n    with pld.spmd(1):\n        self.chip(shards[0], 0)",
            ParserSyntaxError,
            "only permits",
        ),
        (
            "with pld.spmd(2):\n    r = pld.rank_idx()\n    self.chip(shards[r], r)\nvalue = r",
            UndefinedVariableError,
            "Undefined variable 'r'",
        ),
        ("shards[0] = shards[1]", ParserTypeError, "replace a Tensor array element"),
        ("value = shards[-1]", ParserError, "out of bounds"),
        ("value = shards[1 + 1]", ParserError, "out of bounds"),
        ("value = shards[False]", ParserError, "integer"),
        ("value = shards[0.5]", ParserError, "integer"),
    ],
)
def test_host_spmd_invalid_body_and_selection(body, error, message):
    with pytest.raises(error, match=message):
        _parse_host(body)


@pytest.mark.parametrize(
    "annotation",
    [
        "pl.Array[0, pl.Tensor[[8], pl.FP32]]",
        "pl.Array[2, pl.Array[2, pl.INT32]]",
        "pl.Array[2, pld.DistributedTensor[[8], pl.FP32]]",
    ],
)
def test_tensor_array_rejects_invalid_annotations(annotation):
    with pytest.raises(ParserTypeError, match="positive|plain Tensor"):
        _parse_host("return", annotation=annotation)


def test_tensor_array_rejects_chip_parameters():
    with pytest.raises(ParserTypeError, match="require a HOST orchestrator"):
        pl.parse(
            """@pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
def chip(shards: pl.Array[2, pl.Tensor[[8], pl.FP32]]):
    return
"""
        )


def test_host_spmd_rejects_chip_nesting():
    with pytest.raises(ParserSyntaxError, match="requires a HOST orchestrator"):
        pl.parse(
            """@pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
def chip(x: pl.Tensor[[2, 8], pl.FP32]):
    with pld.spmd(2):
        r = pld.rank_idx()
"""
        )


def test_host_spmd_rejects_incore_dispatch():
    with pytest.raises(ParserTypeError, match="requires a CHIP orchestrator"):
        pl.parse(
            """@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[8], pl.FP32]):
        return

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host(self, x: pl.Tensor[[2, 8], pl.FP32]):
        with pld.spmd(2):
            self.kernel(x[pld.rank_idx()])
"""
        )


def test_host_spmd_wrapper_reparse_uses_dispatch_level():
    """The printer emits dispatch_level as a prologue after signature parsing."""
    source = """@pl.program
class Program:
    @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
    def chip(self, x: pl.Tensor[[8], pl.FP32], n: pl.Scalar[pl.INT64]):
        return

    @pl.function(type=pl.FunctionType.Spmd)
    def group(self, shards: pl.Array[2, pl.Tensor[[8], pl.FP32]]):
        pl.func_attr({"dispatch_level": "HOST"})
        r = pld.rank_idx()
        self.chip(shards[r], pld.num_workers())

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host(self, shards: pl.Array[2, pl.Tensor[[8], pl.FP32]]):
        self.group(shards, attrs={"workers": [1, 0]})
"""
    parsed = pl.parse(source)
    ir.assert_structural_equal(parsed, pl.parse(ir.python_print(parsed, format=False)))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
