# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for transform_utils functions.

Tests: flatten_to_stmts, collect_def_vars, find_yield_stmt,
get_last_yield_stmt, substitute_expr, substitute_stmt.
"""

import pytest
from pypto import DataType, ir

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _span() -> ir.Span:
    return ir.Span.unknown()


def _var(name: str, dtype: DataType = DataType.INT64) -> ir.Var:
    return ir.Var(name, ir.ScalarType(dtype), _span())


def _const(value: int) -> ir.ConstInt:
    return ir.ConstInt(value, DataType.INT64, _span())


def _assign(name: str, value: ir.Expr) -> tuple[ir.Var, ir.AssignStmt]:
    v = _var(name)
    return v, ir.AssignStmt(v, value, _span())


# ---------------------------------------------------------------------------
# TestFlattenToStmts
# ---------------------------------------------------------------------------


class TestFlattenToStmts:
    """Tests for ir.flatten_to_stmts."""

    def test_single_stmt(self):
        """A non-container stmt returns a single-element list."""
        _, stmt = _assign("x", _const(1))
        result = ir.flatten_to_stmts(stmt)
        assert len(result) == 1
        assert result[0] is stmt

    def test_seq_stmts(self):
        """SeqStmts returns its children."""
        _, s1 = _assign("a", _const(1))
        _, s2 = _assign("b", _const(2))
        seq = ir.SeqStmts([s1, s2], _span())
        result = ir.flatten_to_stmts(seq)
        assert len(result) == 2
        assert result[0] is s1
        assert result[1] is s2

    def test_empty_seq_stmts(self):
        """Empty SeqStmts returns empty list."""
        seq = ir.SeqStmts([], _span())
        result = ir.flatten_to_stmts(seq)
        assert len(result) == 0

    def test_yield_stmt(self):
        """YieldStmt is a leaf — returns single-element list."""
        ys = ir.YieldStmt(_span())
        result = ir.flatten_to_stmts(ys)
        assert len(result) == 1
        assert result[0] is ys


# ---------------------------------------------------------------------------
# TestCollectDefVars
# ---------------------------------------------------------------------------


class TestCollectDefVars:
    """Tests for ir.collect_def_vars."""

    def test_single_assign(self):
        """Single AssignStmt yields one def var."""
        v, stmt = _assign("x", _const(42))
        result = ir.collect_def_vars(stmt)
        assert len(result) == 1
        assert result[0] is v

    def test_seq_assigns(self):
        """Multiple AssignStmts in a SeqStmts yields all def vars."""
        v1, s1 = _assign("a", _const(1))
        v2, s2 = _assign("b", _const(2))
        seq = ir.SeqStmts([s1, s2], _span())
        result = ir.collect_def_vars(seq)
        assert len(result) == 2
        assert result[0] is v1
        assert result[1] is v2

    def test_no_assigns(self):
        """A statement with no AssignStmts returns empty list."""
        ys = ir.YieldStmt(_span())
        result = ir.collect_def_vars(ys)
        assert len(result) == 0

    def test_nested_if(self):
        """Collects vars from both branches of an IfStmt."""
        v1, s1 = _assign("a", _const(1))
        v2, s2 = _assign("b", _const(2))
        cond = _const(1)
        if_stmt = ir.IfStmt(cond, s1, s2, [], _span())
        result = ir.collect_def_vars(if_stmt)
        assert len(result) == 2
        assert result[0] is v1
        assert result[1] is v2

    def test_nested_for(self):
        """Collects vars from ForStmt body."""
        loop_var = _var("i")
        v_body, body_assign = _assign("x", _const(0))
        body = ir.SeqStmts([body_assign, ir.YieldStmt(_span())], _span())
        for_stmt = ir.ForStmt(loop_var, _const(0), _const(10), _const(1), [], body, [], _span())
        result = ir.collect_def_vars(for_stmt)
        assert len(result) == 1
        assert result[0] is v_body

    def test_while_stmt(self):
        """Collects vars from WhileStmt body."""
        v_body, body_assign = _assign("w", _const(5))
        body = ir.SeqStmts([body_assign, ir.YieldStmt(_span())], _span())
        cond = _const(1)
        while_stmt = ir.WhileStmt(cond, [], body, [], _span())
        result = ir.collect_def_vars(while_stmt)
        assert len(result) == 1
        assert result[0] is v_body

    def test_if_no_else(self):
        """Collects vars from IfStmt with no else branch."""
        v1, s1 = _assign("a", _const(1))
        cond = _const(1)
        if_stmt = ir.IfStmt(cond, s1, None, [], _span())
        result = ir.collect_def_vars(if_stmt)
        assert len(result) == 1
        assert result[0] is v1

    def test_scope_stmt(self):
        """Collects vars from ScopeStmt body."""
        v1, s1 = _assign("s", _const(7))
        body = ir.SeqStmts([s1], _span())
        scope = ir.InCoreScopeStmt(body=body, span=_span())
        result = ir.collect_def_vars(scope)
        assert len(result) == 1
        assert result[0] is v1


# ---------------------------------------------------------------------------
# TestFindYieldStmt
# ---------------------------------------------------------------------------


class TestFindYieldStmt:
    """Tests for ir.find_yield_stmt."""

    def test_direct_yield(self):
        """A YieldStmt is found directly."""
        ys = ir.YieldStmt(_span())
        assert ir.find_yield_stmt(ys) is ys

    def test_yield_in_seq(self):
        """Finds YieldStmt inside SeqStmts."""
        _, s1 = _assign("x", _const(1))
        ys = ir.YieldStmt(_span())
        seq = ir.SeqStmts([s1, ys], _span())
        assert ir.find_yield_stmt(seq) is ys

    def test_no_yield(self):
        """Returns None when no YieldStmt exists."""
        _, s1 = _assign("x", _const(1))
        assert ir.find_yield_stmt(s1) is None

    def test_finds_first(self):
        """Finds the first YieldStmt when multiple exist."""
        x = _var("x")
        y = _var("y")
        ys1 = ir.YieldStmt([x], _span())
        ys2 = ir.YieldStmt([y], _span())
        seq = ir.SeqStmts([ys1, ys2], _span())
        found = ir.find_yield_stmt(seq)
        assert found is ys1


# ---------------------------------------------------------------------------
# TestGetLastYieldStmt
# ---------------------------------------------------------------------------


class TestGetLastYieldStmt:
    """Tests for ir.get_last_yield_stmt."""

    def test_direct_yield(self):
        """A YieldStmt is returned directly."""
        ys = ir.YieldStmt(_span())
        assert ir.get_last_yield_stmt(ys) is ys

    def test_last_in_seq(self):
        """Finds the last element in SeqStmts."""
        _, s1 = _assign("x", _const(1))
        ys = ir.YieldStmt(_span())
        seq = ir.SeqStmts([s1, ys], _span())
        assert ir.get_last_yield_stmt(seq) is ys

    def test_non_yield_last(self):
        """Returns None when last element is not a YieldStmt."""
        ys = ir.YieldStmt(_span())
        _, s1 = _assign("x", _const(1))
        seq = ir.SeqStmts([ys, s1], _span())
        assert ir.get_last_yield_stmt(seq) is None

    def test_no_yield(self):
        """Returns None for a non-yield stmt."""
        _, s1 = _assign("x", _const(1))
        assert ir.get_last_yield_stmt(s1) is None

    def test_empty_seq(self):
        """Returns None for empty SeqStmts."""
        seq = ir.SeqStmts([], _span())
        assert ir.get_last_yield_stmt(seq) is None

    def test_last_in_op_stmts(self):
        """Finds trailing YieldStmt in OpStmts."""
        _, s1 = _assign("x", _const(1))
        ys = ir.YieldStmt(_span())
        # OpStmts only takes AssignStmt|EvalStmt, so wrap in SeqStmts
        # that ends with an OpStmts whose last is wrapped in a nested SeqStmts
        inner_seq = ir.SeqStmts([s1, ys], _span())
        outer = ir.SeqStmts([inner_seq], _span())
        assert ir.get_last_yield_stmt(outer) is ys

    @pytest.mark.parametrize(
        "wrap",
        [
            lambda body: ir.RuntimeScopeStmt(manual=True, body=body, span=_span()),
            lambda body: ir.SplitAivScopeStmt(ir.SplitMode.UP_DOWN, body=body, span=_span()),
        ],
        ids=["runtime-scope", "split-aiv-scope"],
    )
    def test_transparent_scope(self, wrap):
        """SSA-transparent scopes do not hide a trailing control-flow yield."""
        value = _var("value")
        ys = ir.YieldStmt([value], _span())
        scope = wrap(ir.SeqStmts([ys], _span()))
        assert ir.get_last_yield_stmt(scope) is ys


# ---------------------------------------------------------------------------
# TestSubstituteExpr
# ---------------------------------------------------------------------------


class TestSubstituteExpr:
    """Tests for ir.substitute_expr."""

    def test_substitute_var(self):
        """Substituting a Var returns the replacement."""
        x = _var("x")
        y = _var("y")
        result = ir.substitute_expr(x, [(x, y)])
        assert result is y

    def test_no_match(self):
        """Non-matching Var is returned unchanged."""
        x = _var("x")
        y = _var("y")
        z = _var("z")
        result = ir.substitute_expr(x, [(y, z)])
        assert result is x

    def test_substitute_iter_arg(self):
        """Substituting an IterArg returns the replacement."""
        ia = ir.IterArg("ia", ir.ScalarType(DataType.INT64), _const(0), _span())
        replacement = _var("ia_new")
        result = ir.substitute_expr(ia, [(ia, replacement)])
        assert result is replacement

    def test_iter_arg_no_match(self):
        """Non-matching IterArg is returned unchanged."""
        ia = ir.IterArg("ia", ir.ScalarType(DataType.INT64), _const(0), _span())
        other = _var("other")
        result = ir.substitute_expr(ia, [(other, _var("z"))])
        assert result is ia

    def test_substitute_in_add(self):
        """Substitutes variables inside a BinaryExpr."""
        x = _var("x")
        y = _var("y")
        x_new = _var("x_new")
        add_expr = ir.Add(x, y, DataType.INT64, _span())
        result = ir.substitute_expr(add_expr, [(x, x_new)])
        assert result is not add_expr
        # Only the mapped operand is replaced; `y` keeps its identity.
        ir.assert_structural_equal(result, ir.Add(x_new, y, DataType.INT64, _span()))

    def test_binary_no_change(self):
        """BinaryExpr with no matching vars is returned as-is."""
        x = _var("x")
        y = _var("y")
        add_expr = ir.Add(x, y, DataType.INT64, _span())
        other = _var("z")
        result = ir.substitute_expr(add_expr, [(other, _var("w"))])
        assert result is add_expr

    def test_const_unchanged(self):
        """Constants are returned as-is."""
        c = _const(42)
        result = ir.substitute_expr(c, [(_var("x"), _var("y"))])
        assert result is c

    def test_empty_map(self):
        """Empty substitution map returns the original expression."""
        x = _var("x")
        result = ir.substitute_expr(x, [])
        assert result is x

    def test_unary_expr(self):
        """Substitutes through a UnaryExpr (Neg)."""
        x = _var("x")
        x_new = _var("x_new")
        neg = ir.Neg(x, DataType.INT64, _span())
        result = ir.substitute_expr(neg, [(x, x_new)])
        assert result is not neg
        ir.assert_structural_equal(result, ir.Neg(x_new, DataType.INT64, _span()))

    def test_unary_no_change(self):
        """UnaryExpr with no matching vars is returned as-is."""
        x = _var("x")
        neg = ir.Neg(x, DataType.INT64, _span())
        other = _var("z")
        result = ir.substitute_expr(neg, [(other, _var("w"))])
        assert result is neg

    def test_call_expr(self):
        """Substitutes through Call args."""
        x = _var("x")
        x_new = _var("x_new")
        op = ir.Op("test_op")
        call = ir.Call(op, [x], ir.ScalarType(DataType.INT64), _span())
        result = ir.substitute_expr(call, [(x, x_new)])
        assert result is not call
        expected = ir.Call(op, [x_new], ir.ScalarType(DataType.INT64), _span())
        ir.assert_structural_equal(result, expected)

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("replace", [False, True])
    def test_call_keyword_references(self, nested, replace):
        x, replacement = _var("x"), _var("replacement")
        value = ir.MakeTuple([x], _span()) if nested else x
        call = ir.Call(ir.Op("test_op"), [], {"reference": value, "scalar": 7}, {}, x.type, _span())
        mapping = [(x if replace else _var("unrelated"), replacement)]
        result = ir.substitute_expr(call, mapping)
        assert isinstance(result, ir.Call)
        ref = result.kwargs["reference"]
        if nested:
            ref = ref.elements[0]
        assert ref.same_as(replacement if replace else x)
        assert result.kwargs["scalar"] == 7
        if not replace:
            assert result.same_as(call)

    def test_call_no_change(self):
        """Call with no matching vars is returned as-is."""
        x = _var("x")
        op = ir.Op("test_op")
        call = ir.Call(op, [x], ir.ScalarType(DataType.INT64), _span())
        other = _var("z")
        result = ir.substitute_expr(call, [(other, _var("w"))])
        assert result is call

    def test_make_tuple(self):
        """Substitutes through MakeTuple elements."""
        x = _var("x")
        y = _var("y")
        x_new = _var("x_new")
        tup = ir.MakeTuple([x, y], _span())
        result = ir.substitute_expr(tup, [(x, x_new)])
        assert result is not tup
        ir.assert_structural_equal(result, ir.MakeTuple([x_new, y], _span()))

    def test_make_tuple_no_change(self):
        """MakeTuple with no matching vars is returned as-is."""
        x = _var("x")
        tup = ir.MakeTuple([x], _span())
        other = _var("z")
        result = ir.substitute_expr(tup, [(other, _var("w"))])
        assert result is tup

    def test_tuple_get_item(self):
        """Substitutes through TupleGetItemExpr."""
        x = _var("x")
        y = _var("y")
        x_new = _var("x_new")
        tup = ir.MakeTuple([x, y], _span())
        get_item = ir.TupleGetItemExpr(tup, 0, _span())
        result = ir.substitute_expr(get_item, [(x, x_new)])
        assert result is not get_item
        expected = ir.TupleGetItemExpr(ir.MakeTuple([x_new, y], _span()), 0, _span())
        ir.assert_structural_equal(result, expected)

    def test_tuple_get_item_no_change(self):
        """TupleGetItemExpr with no matching vars is returned as-is."""
        x = _var("x")
        tup = ir.MakeTuple([x], _span())
        get_item = ir.TupleGetItemExpr(tup, 0, _span())
        other = _var("z")
        result = ir.substitute_expr(get_item, [(other, _var("w"))])
        assert result is get_item


# ---------------------------------------------------------------------------
# TestSubstituteStmt
# ---------------------------------------------------------------------------


class TestSubstituteStmt:
    """Tests for ir.substitute_stmt."""

    def test_substitute_in_assign_value(self):
        """Substitutes a variable in the RHS of an AssignStmt."""
        x = _var("x")
        y = _var("y")
        y_new = _var("y_new")
        stmt = ir.AssignStmt(x, y, _span())
        result = ir.substitute_stmt(stmt, [(y, y_new)])
        # RHS becomes y_new; the LHS def site `x` is untouched. Def fields are
        # auto-mapped by structural equality, so `x` needs an identity check.
        assert isinstance(result, ir.AssignStmt)
        assert result.var is x
        ir.assert_structural_equal(result, ir.AssignStmt(x, y_new, _span()))

    def test_substitute_at_def_site(self):
        """Substitution also rewrites the AssignStmt LHS (definition site).

        Definition sites are compared with auto-mapping by structural equality
        (see StructuralEqualImpl::VisitDefField), so the LHS is asserted by
        object identity — a structural comparison alone would accept the
        unsubstituted Var.
        """
        x = _var("x")
        x_new = _var("x_new")
        stmt = ir.AssignStmt(x, _const(1), _span())
        result = ir.substitute_stmt(stmt, [(x, x_new)])
        assert isinstance(result, ir.AssignStmt)
        assert result.var is x_new
        ir.assert_structural_equal(result, ir.AssignStmt(x_new, _const(1), _span()))

    def test_def_and_use_stay_consistent(self):
        """A Var substituted at its def site is also rewritten at every use."""
        x = _var("x")
        x_new = _var("x_new")
        y, use = _assign("y", ir.Add(x, _const(1), DataType.INT64, _span()))
        seq = ir.SeqStmts([ir.AssignStmt(x, _const(0), _span()), use], _span())
        result = ir.substitute_stmt(seq, [(x, x_new)])
        assert isinstance(result, ir.SeqStmts)
        new_def, new_use = result.stmts
        assert isinstance(new_def, ir.AssignStmt)
        assert isinstance(new_use, ir.AssignStmt)
        assert isinstance(new_use.value, ir.Add)
        # Def and use must both point at the replacement — same object.
        assert new_def.var is x_new
        assert new_use.value.left is x_new
        expected = ir.SeqStmts(
            [
                ir.AssignStmt(x_new, _const(0), _span()),
                ir.AssignStmt(y, ir.Add(x_new, _const(1), DataType.INT64, _span()), _span()),
            ],
            _span(),
        )
        ir.assert_structural_equal(result, expected)

    def test_empty_map(self):
        """Empty substitution map returns the original stmt (copy-on-write)."""
        x = _var("x")
        stmt = ir.AssignStmt(x, _const(1), _span())
        result = ir.substitute_stmt(stmt, [])
        assert result is stmt

    def test_no_match_returns_original(self):
        """A map that matches nothing leaves the subtree untouched."""
        x = _var("x")
        _, inner = _assign("a", x)
        seq = ir.SeqStmts([inner], _span())
        result = ir.substitute_stmt(seq, [(_var("other"), _var("w"))])
        assert result is seq

    def test_substitute_in_seq(self):
        """Substitution works through SeqStmts."""
        x = _var("x")
        y = _var("y")
        x_new = _var("x_new")
        a, s1 = _assign("a", x)
        b, s2 = _assign("b", y)
        seq = ir.SeqStmts([s1, s2], _span())
        result = ir.substitute_stmt(seq, [(x, x_new)])
        expected = ir.SeqStmts([ir.AssignStmt(a, x_new, _span()), ir.AssignStmt(b, y, _span())], _span())
        ir.assert_structural_equal(result, expected)
        # The statement with no match keeps its identity (copy-on-write).
        assert isinstance(result, ir.SeqStmts)
        assert result.stmts[1] is s2

    def test_for_stmt(self):
        """Substitution works through ForStmt start/stop/body."""
        x = _var("x")
        x_new = _var("x_new")
        n = _var("n")
        n_new = _var("n_new")
        loop_var = _var("i")
        r, body_assign = _assign("r", x)
        body = ir.SeqStmts([body_assign, ir.YieldStmt(_span())], _span())
        for_stmt = ir.ForStmt(loop_var, _const(0), n, _const(1), [], body, [], _span())
        result = ir.substitute_stmt(for_stmt, [(x, x_new), (n, n_new)])
        expected_body = ir.SeqStmts([ir.AssignStmt(r, x_new, _span()), ir.YieldStmt(_span())], _span())
        expected = ir.ForStmt(loop_var, _const(0), n_new, _const(1), [], expected_body, [], _span())
        ir.assert_structural_equal(result, expected)

    def test_if_stmt(self):
        """Substitution works through IfStmt condition and branches."""
        x = _var("x")
        x_new = _var("x_new")
        c = _var("c")
        c_new = _var("c_new")
        a, then_assign = _assign("a", x)
        b, else_assign = _assign("b", _const(0))
        if_stmt = ir.IfStmt(c, then_assign, else_assign, [], _span())
        result = ir.substitute_stmt(if_stmt, [(x, x_new), (c, c_new)])
        expected = ir.IfStmt(
            c_new, ir.AssignStmt(a, x_new, _span()), ir.AssignStmt(b, _const(0), _span()), [], _span()
        )
        ir.assert_structural_equal(result, expected)

    def test_while_stmt(self):
        """Substitution works through WhileStmt condition and body."""
        x = _var("x")
        x_new = _var("x_new")
        c = _var("c")
        c_new = _var("c_new")
        w, body_assign = _assign("w", x)
        body = ir.SeqStmts([body_assign, ir.YieldStmt(_span())], _span())
        while_stmt = ir.WhileStmt(c, [], body, [], _span())
        result = ir.substitute_stmt(while_stmt, [(x, x_new), (c, c_new)])
        expected_body = ir.SeqStmts([ir.AssignStmt(w, x_new, _span()), ir.YieldStmt(_span())], _span())
        expected = ir.WhileStmt(c_new, [], expected_body, [], _span())
        ir.assert_structural_equal(result, expected)

    def test_substitute_iter_arg_in_stmt(self):
        """Substitution replaces IterArg references in statement subtree."""
        ia = ir.IterArg("ia", ir.ScalarType(DataType.INT64), _const(0), _span())
        replacement = _var("ia_new")
        out = _var("out")
        stmt = ir.AssignStmt(out, ia, _span())
        result = ir.substitute_stmt(stmt, [(ia, replacement)])
        ir.assert_structural_equal(result, ir.AssignStmt(out, replacement, _span()))

    def test_eval_stmt(self):
        """Substitution works through EvalStmt."""
        x = _var("x")
        x_new = _var("x_new")
        op = ir.Op("test_op")
        call = ir.Call(op, [x], ir.ScalarType(DataType.INT64), _span())
        eval_stmt = ir.EvalStmt(call, _span())
        result = ir.substitute_stmt(eval_stmt, [(x, x_new)])
        expected = ir.EvalStmt(ir.Call(op, [x_new], ir.ScalarType(DataType.INT64), _span()), _span())
        ir.assert_structural_equal(result, expected)


# ---------------------------------------------------------------------------
# TestSubstituteTypeEmbeddedRefs
# ---------------------------------------------------------------------------


def _index_var(name: str) -> ir.Var:
    return ir.Var(name, ir.ScalarType(DataType.INDEX), _span())


def _tile_var_with_valid_shape(name: str, valid_dims: list[ir.Expr]) -> ir.Var:
    """Build a Var of TileType[[16, 128], FP32] whose valid_shape embeds the given dims."""
    shape = [ir.ConstInt(16, DataType.INDEX, _span()), ir.ConstInt(128, DataType.INDEX, _span())]
    tv = ir.TileView(valid_shape=valid_dims)
    tile_type = ir.TileType(shape, DataType.FP32, None, tv, ir.MemorySpace.Vec)
    return ir.Var(name, tile_type, _span())


class TestSubstituteTypeEmbeddedRefs:
    """Tests that Substitute walks Var refs embedded inside type annotations
    (shape dims, TileView/TensorView fields, MemRef base/offset, Call return
    types, function signature). Regression tests for the bug where uses of a
    Var whose type embedded a substituted Var were left dangling."""

    def test_var_type_embedded_ref_is_remapped(self):
        """A Var whose TileType.valid_shape embeds a substituted Var must
        be reissued with the substituted ref inside its type."""
        valid_rows_old = _index_var("valid_rows")
        valid_rows_new = _index_var("valid_rows_new")
        z = _tile_var_with_valid_shape("z", [valid_rows_old])

        stmt = ir.AssignStmt(z, ir.ConstInt(0, DataType.INT64, _span()), _span())
        result = ir.substitute_stmt(stmt, [(valid_rows_old, valid_rows_new)])

        assert isinstance(result, ir.AssignStmt)
        new_tile_type = result.var.type
        assert isinstance(new_tile_type, ir.TileType)
        assert new_tile_type.tile_view is not None
        new_valid = new_tile_type.tile_view.valid_shape[0]
        assert new_valid is valid_rows_new
        assert new_valid is not valid_rows_old

    def test_def_and_use_share_same_fresh_var(self):
        """When a Var appears at both a def site and a use site, and its type
        embeds a substituted Var, both occurrences must resolve to the same
        fresh Var object (preserves def-use closure for structural-equal)."""
        valid_rows_old = _index_var("valid_rows")
        valid_rows_new = _index_var("valid_rows_new")
        z = _tile_var_with_valid_shape("z", [valid_rows_old])

        op = ir.Op("identity")
        defn = ir.AssignStmt(z, ir.ConstInt(0, DataType.INT64, _span()), _span())
        use = ir.EvalStmt(ir.Call(op, [z], z.type, _span()), _span())
        body = ir.SeqStmts([defn, use], _span())

        result = ir.substitute_stmt(body, [(valid_rows_old, valid_rows_new)])
        assert isinstance(result, ir.SeqStmts)
        new_defn, new_use = result.stmts
        assert isinstance(new_defn, ir.AssignStmt)
        assert isinstance(new_use, ir.EvalStmt)
        assert isinstance(new_use.expr, ir.Call)
        # A fresh Var must have been minted (`z`'s type embeds a substituted
        # Var) — without this the shared-identity check below is trivially
        # true for an unsubstituted tree.
        assert new_defn.var is not z
        assert new_defn.var is new_use.expr.args[0]

    def test_chained_substitution_resolves_transitively(self):
        """When the seed map contains both A→B and X→Y, and B's type embeds X,
        uses of A must resolve to a B-with-Y-in-its-type (not raw B)."""
        valid_rows_old = _index_var("valid_rows")
        valid_rows_new = _index_var("valid_rows_new")
        z_old = _tile_var_with_valid_shape("z", [valid_rows_old])
        # z_repl is what the user wants z_old to become — but z_repl's type
        # still references valid_rows_old, which is itself being substituted.
        z_repl = _tile_var_with_valid_shape("z", [valid_rows_old])

        stmt = ir.AssignStmt(z_old, ir.ConstInt(0, DataType.INT64, _span()), _span())
        result = ir.substitute_stmt(
            stmt,
            [(z_old, z_repl), (valid_rows_old, valid_rows_new)],
        )
        assert isinstance(result, ir.AssignStmt)
        new_type = result.var.type
        assert isinstance(new_type, ir.TileType)
        assert new_type.tile_view is not None
        assert new_type.tile_view.valid_shape[0] is valid_rows_new

    @pytest.mark.parametrize("loop_carried", [False, True])
    def test_cross_tensor_dim_remap(self, loop_carried):
        rows, new_rows = _index_var("rows"), _index_var("new_rows")
        source = ir.Var("source", ir.TensorType([rows], DataType.INT32), _span())
        dim = ir.create_op_call("tensor.dim", [source, ir.ConstInt(0, DataType.INDEX, _span())], {}, _span())
        shape = ir.TensorType([dim], DataType.INT32)
        dependent = (
            ir.IterArg("carry", shape, source, _span())
            if loop_carried
            else ir.Var("dependent", shape, _span())
        )
        expr = ir.MakeTuple([dependent, source, dependent], _span())

        substituted = ir.substitute_expr(expr, [(rows, new_rows)])
        assert isinstance(substituted, ir.MakeTuple)
        first, new_source, last = substituted.elements
        assert first is last
        assert isinstance(new_source.type, ir.TensorType)
        assert new_source.type.shape[0] is new_rows
        assert isinstance(first.type, ir.TensorType)
        assert isinstance(first.type.shape[0], ir.Call)
        assert first.type.shape[0].args[0] is new_source
        if loop_carried:
            assert isinstance(first, ir.IterArg)
            assert first.initValue is new_source

    @pytest.mark.parametrize("indirect", [False, True])
    @pytest.mark.parametrize("loop_carried", [False, True])
    def test_cycle_through_tensor_type_is_diagnosed(self, indirect, loop_carried):
        source = ir.Var("source", ir.TensorType([8], DataType.INT32), _span())
        dim = ir.create_op_call("tensor.dim", [source, ir.ConstInt(0, DataType.INDEX, _span())], {}, _span())
        shape = ir.TensorType([dim], DataType.INT32)
        seed = ir.Var("seed", source.type, _span())
        dependent = (
            ir.IterArg("carry", shape, seed, _span()) if loop_carried else ir.Var("dependent", shape, _span())
        )
        # Replacing the operand of dim(source, 0) with the dependent itself
        # would make its rewritten type refer back to the binder being rebuilt.
        bindings = [(source, seed), (seed, dependent)] if indirect else [(source, dependent)]
        with pytest.raises(ValueError, match="Cyclic"):
            ir.substitute_expr(dependent, bindings)
        # Entering the same cycle from the mapped source first must also diagnose it
        # rather than letting dependent cache a self-referential type.
        with pytest.raises(ValueError, match="Cyclic"):
            ir.substitute_expr(ir.MakeTuple([source, dependent], _span()), bindings)

    def test_cyclic_substitution_does_not_infinite_recurse(self):
        """A cyclic substitution map (A→B, B→A) must not stack-overflow.
        Transitive resolution short-circuits via the cycle guard."""
        a = _index_var("a")
        b = _index_var("b")
        # A→B, B→A — uses of either resolve through ResolveVarRemapHit.
        # Without the cycle guard this would recurse indefinitely.
        op = ir.Op("test_op")
        call = ir.Call(op, [a], ir.ScalarType(DataType.INT64), _span())
        # Should complete without crashing or hanging.
        result = ir.substitute_expr(call, [(a, b), (b, a)])
        # The cycle guard stops transitive resolution but must not drop the
        # substitution itself: the use of `a` still becomes `b`.
        expected = ir.Call(op, [b], ir.ScalarType(DataType.INT64), _span())
        ir.assert_structural_equal(result, expected)

    def test_alias_cycle_does_not_cache_a_partial_resolution(self):
        a, b = _index_var("a"), _index_var("b")
        expr = ir.MakeTuple([a, b, a, b], _span())
        result = ir.substitute_expr(expr, [(a, b), (b, a)])
        assert isinstance(result, ir.MakeTuple)
        assert all(actual is expected for actual, expected in zip(result.elements, [b, a, b, a], strict=True))

    def test_alias_cycle_in_tensor_shape_rebuilds_finitely(self):
        a, b = _index_var("a"), _index_var("b")
        x = ir.Var("x", ir.TensorType([a], DataType.FP32), _span())
        # Repeated uses must reuse the terminal rebuilt variable instead of
        # re-applying the swap into an O(N)-deep x -> x1 -> x2 -> ... chain.
        expr = ir.MakeTuple([x] * 256, _span())
        result = ir.substitute_expr(expr, [(a, b), (b, a)])
        assert isinstance(result, ir.MakeTuple)
        assert len(result.elements) == 256
        first = result.elements[0]
        assert all(elem is first for elem in result.elements)
        assert isinstance(first.type, ir.TensorType)
        assert first.type.shape[0] is b

    def test_call_return_type_is_remapped(self):
        """A Call's return type can be a TileType embedding a substituted Var.
        Substitute must rewrite the return type."""
        valid_rows_old = _index_var("valid_rows")
        valid_rows_new = _index_var("valid_rows_new")
        shape = [ir.ConstInt(16, DataType.INDEX, _span()), ir.ConstInt(128, DataType.INDEX, _span())]
        tv = ir.TileView(valid_shape=[valid_rows_old])
        tile_type = ir.TileType(shape, DataType.FP32, None, tv, ir.MemorySpace.Vec)
        op = ir.Op("test_op")
        call = ir.Call(op, [], tile_type, _span())

        result = ir.substitute_expr(call, [(valid_rows_old, valid_rows_new)])
        assert isinstance(result, ir.Call)
        assert result is not call
        assert isinstance(result.type, ir.TileType)
        assert result.type.tile_view is not None
        assert result.type.tile_view.valid_shape[0] is valid_rows_new


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
