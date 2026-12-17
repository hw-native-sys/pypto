# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for the statement dependency analysis utilities.

Covers:
- `build_stmt_dependency_graph`: dataflow dependency graph over a region's
  top-level statements.
- `check_inout_use_discipline`: detection of post-call reads of InOut/Out-passed
  variables (RFC #1026 Phase 1, issue #1027).
"""

import pypto
import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto import ir, passes
from pypto.ir.builder import IRBuilder
from pypto.pypto_core import ir as _ir_core

dep_analysis = passes.stmt_dependency_analysis


def _seq_body(program: ir.Program, name: str) -> ir.SeqStmts:
    """Return the named function's body as a SeqStmts (narrows types for pyright)."""
    func = program.get_function(name)
    assert func is not None, f"function '{name}' not found in program"
    body = func.body
    assert isinstance(body, ir.SeqStmts), (
        f"function '{name}' body is {type(body).__name__}, expected SeqStmts"
    )
    return body


# =============================================================================
# Dependency graph
# =============================================================================


class TestStmtDependencyGraph:
    """Tests for `build_stmt_dependency_graph`."""

    def test_non_seqstmts_region_is_single_node(self):
        """A region that isn't a SeqStmts becomes a one-node graph."""

        @pl.program
        class P:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                result: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                return pl.assemble(destination, result, [0])

        # Drill down to a non-SeqStmts child: the first AssignStmt.
        first_stmt = _seq_body(P, "main").stmts[0]
        graph = dep_analysis.build_stmt_dependency_graph(first_stmt)
        assert len(graph.stmts) == 1
        assert graph.stmts[0] is first_stmt
        assert graph.get_predecessors(first_stmt) == []

    def test_linear_chain(self):
        """a → b → c: each stmt depends only on its immediate predecessor."""

        @pl.program
        class P:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                a: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                b: pl.Tensor[[64], pl.FP32] = pl.add(a, a)
                c: pl.Tensor[[64], pl.FP32] = pl.add(b, b)
                return pl.assemble(destination, c, [0])

        body = _seq_body(P, "main")
        stmts = body.stmts
        # stmts: [a_assign, b_assign, c_assign, return]
        graph = dep_analysis.build_stmt_dependency_graph(body)

        assert graph.get_predecessors(stmts[0]) == []  # a depends on external x only
        assert graph.get_predecessors(stmts[1]) == [stmts[0]]  # b ← a
        assert graph.get_predecessors(stmts[2]) == [stmts[1]]  # c ← b
        # return c depends on c_assign (the defining stmt of c).
        assert graph.get_predecessors(stmts[3]) == [stmts[2]]

    def test_independent_stmts_have_no_edge(self):
        """Two stmts reading only external vars have no intra-region edges."""

        @pl.program
        class P:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                a: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                b: pl.Tensor[[64], pl.FP32] = pl.mul(x, x)
                c: pl.Tensor[[64], pl.FP32] = pl.add(a, b)
                return pl.assemble(destination, c, [0])

        body = _seq_body(P, "main")
        stmts = body.stmts
        graph = dep_analysis.build_stmt_dependency_graph(body)
        assert graph.get_predecessors(stmts[0]) == []
        assert graph.get_predecessors(stmts[1]) == []
        # c reads a and b → depends on both.
        preds_c = graph.get_predecessors(stmts[2])
        assert set(preds_c) == {stmts[0], stmts[1]}

    def test_compound_child_aggregates_subtree_use(self):
        """A subtree read inside an If counts as a use of the If stmt."""

        @pl.program
        class P:
            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                cond: pl.Scalar[pl.BOOL],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                a: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                if cond:
                    b: pl.Tensor[[64], pl.FP32] = pl.add(a, a)
                else:
                    b: pl.Tensor[[64], pl.FP32] = pl.mul(a, a)
                return pl.assemble(destination, b, [0])

        body = _seq_body(P, "main")
        stmts = body.stmts
        # stmts: [a_assign, if_stmt, return]
        graph = dep_analysis.build_stmt_dependency_graph(body)
        # If-stmt depends on a (both branches read a inside).
        assert graph.get_predecessors(stmts[1]) == [stmts[0]]

    def test_compound_child_aggregates_subtree_def(self):
        """A var defined inside a For body is visible on the For stmt."""

        @pl.program
        class P:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                a: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                for i, (acc,) in pl.range(0, 4, 1, init_values=(a,)):
                    acc = pl.yield_(pl.add(acc, a))
                b: pl.Tensor[[64], pl.FP32] = pl.add(acc, x)
                return pl.assemble(destination, b, [0])

        body = _seq_body(P, "main")
        stmts = body.stmts
        # stmts: [a_assign, for_stmt, b_assign, return]
        graph = dep_analysis.build_stmt_dependency_graph(body)
        # for_stmt reads a (init_values + body use).
        assert stmts[0] in graph.get_predecessors(stmts[1])
        # b reads acc — acc is defined by the for_stmt's return_vars.
        assert stmts[1] in graph.get_predecessors(stmts[2])

    def test_uses_outside_region_have_no_edge(self):
        """Uses of vars defined outside the SeqStmts don't create intra-region edges."""

        @pl.program
        class P:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                z: pl.Tensor[[64], pl.FP32] = pl.mul(x, x)  # noqa: F841
                return pl.assemble(destination, y, [0])

        body = _seq_body(P, "main")
        stmts = body.stmts
        graph = dep_analysis.build_stmt_dependency_graph(body)
        # Neither assign has a predecessor in the region — both only read external x.
        assert graph.get_predecessors(stmts[0]) == []
        assert graph.get_predecessors(stmts[1]) == []

    def test_nested_wait_bounds_independent_accesses(self):
        @pl.program
        class P:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                dst: pl.Tensor[[16], pl.FP32],
                src: pld.DistributedTensor[[16], pl.FP32],
                cond: pl.Scalar[pl.BOOL],
            ):
                session = pld.system.make_session(pld.get_comm_ctx(src))
                out, event = pld.tensor.get_async_event(dst, 1, src, session=session)
                _first = pl.tile.load(src, [0], [16])
                _second = pl.tile.load(src, [0], [16])
                if cond:
                    pld.system.wait_event(event)
                _third = pl.tile.load(out, [0], [16])
                _fourth = pl.tile.load(out, [0], [16])

        body = _seq_body(P, "kernel")
        first, second, wait, third, fourth = body.stmts[-5:]
        assert isinstance(wait, ir.IfStmt)
        graph = dep_analysis.build_stmt_dependency_graph(body)
        assert first not in graph.get_predecessors(second)
        assert {first, second} <= set(graph.get_predecessors(wait))
        assert wait in graph.get_predecessors(third)
        assert wait in graph.get_predecessors(fourth)
        assert third not in graph.get_predecessors(fourth)

    @pytest.mark.parametrize("block_stride", [None, 2])
    def test_reg_stores_keep_program_order_when_value_ssa_is_independent(self, block_stride):
        """Two stores of the old Tile version still form a WAW effect edge."""
        span = ir.Span.unknown()
        builder = IRBuilder()
        with builder.function("vf", span=span, type=ir.FunctionType.AIV) as function:
            tile = function.param(
                "tile", ir.TileType([128], ir.DataType.FP32, memory_space=ir.MemorySpace.Vec)
            )
            with builder.reg_scope(span):
                value = builder.emit_reg(
                    "value", "reg.load", [tile, ir.ConstInt(0, ir.DataType.INDEX, span)], {"lanes": 64}
                )
                first = builder.emit_reg_store("first", tile, value, 0, block_stride=block_stride)
                builder.emit_reg_store("second", tile, value, 0, block_stride=block_stride)
            builder.return_stmt(first)
        program = ir.Program([function.get_result()], "RegEffects", span)
        body = _seq_body(program, "vf")
        scope = next(stmt for stmt in body.stmts if isinstance(stmt, ir.RegScopeStmt))
        assert isinstance(scope.body, ir.SeqStmts)
        graph = dep_analysis.build_stmt_dependency_graph(scope.body)
        stores = [
            stmt
            for stmt in scope.body.stmts
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == _ir_core.get_op("reg.store").name
        ]
        assert len(stores) == 2
        assert stores[0] in graph.get_predecessors(stores[1])


# =============================================================================
# InOut-use discipline
# =============================================================================


def _assert_violation(body, program, expected_var: str) -> None:
    """The discipline check must raise, and the error message must name the var."""
    with pytest.raises(pypto.Error, match="InOutUseDiscipline") as excinfo:
        dep_analysis.check_inout_use_discipline(body, program)
    assert f"'{expected_var}'" in str(excinfo.value)


class TestInOutUseDiscipline:
    """Tests for `check_inout_use_discipline` — violations raise and halt compilation."""

    def test_clean_when_return_value_is_used(self):
        """Well-formed: reads after the call go through the returned var."""

        @pl.program
        class P:
            @pl.function
            def mutate(self, T: pl.InOut[pl.Tensor[[64], pl.FP32]]) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = pl.add(T, T)
                return r

            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                T_new: pl.Tensor[[64], pl.FP32] = self.mutate(x)
                y: pl.Tensor[[64], pl.FP32] = pl.add(T_new, T_new)
                return y

        body = _seq_body(P, "main")
        # No exception → clean. Explicit `is None` for pyright.
        assert dep_analysis.check_inout_use_discipline(body, P) is None

    def test_rejects_post_inout_read(self):
        """A read of the InOut-passed var after the call halts compilation."""

        @pl.program
        class P:
            @pl.function
            def mutate(self, T: pl.InOut[pl.Tensor[[64], pl.FP32]]) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = pl.add(T, T)
                return r

            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                T_new: pl.Tensor[[64], pl.FP32] = self.mutate(x)  # noqa: F841
                y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)  # VIOLATION
                return y

        _assert_violation(_seq_body(P, "main"), P, "x")

    def test_out_direction_treated_like_inout(self):
        """Out params cause the same 'dead for read' behavior as InOut."""

        @pl.program
        class P:
            @pl.function
            def produce(self, T: pl.Out[pl.Tensor[[64], pl.FP32]]) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = pl.add(T, T)
                return r

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                T_new: pl.Tensor[[64], pl.FP32] = self.produce(x)  # noqa: F841
                y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)  # VIOLATION: Out is like InOut
                return pl.assemble(destination, y, [0])

        _assert_violation(_seq_body(P, "main"), P, "x")

    def test_rejects_read_in_nested_if_branch(self):
        """A read in an `if` body after the call is still reachable → raises."""

        @pl.program
        class P:
            @pl.function
            def mutate(self, T: pl.InOut[pl.Tensor[[64], pl.FP32]]) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = pl.add(T, T)
                return r

            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32], cond: pl.Scalar[pl.BOOL]) -> pl.Tensor[[64], pl.FP32]:
                T_new: pl.Tensor[[64], pl.FP32] = self.mutate(x)
                if cond:
                    y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)  # VIOLATION
                else:
                    y: pl.Tensor[[64], pl.FP32] = pl.mul(T_new, T_new)
                return y

        _assert_violation(_seq_body(P, "main"), P, "x")

    def test_rejects_read_in_for_body(self):
        """A read inside a for body after the call raises."""

        @pl.program
        class P:
            @pl.function
            def mutate(self, T: pl.InOut[pl.Tensor[[64], pl.FP32]]) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = pl.add(T, T)
                return r

            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                T_new: pl.Tensor[[64], pl.FP32] = self.mutate(x)
                for i, (acc,) in pl.range(0, 4, 1, init_values=(T_new,)):  # noqa: F841
                    acc = pl.yield_(pl.add(acc, x))  # VIOLATION reading x
                return acc

        _assert_violation(_seq_body(P, "main"), P, "x")

    def test_sibling_if_branch_does_not_bleed(self):
        """Call in then-branch; read of same var in else-branch is NOT a violation.

        Without branch-scoping, the then-branch's InOut mark would persist when
        the visitor enters the else-branch and the pl.add(x, x) in the else
        would be flagged. With scoping, the else sees a clean dead-set.
        The return goes through `y`, not `x`, so no post-if read of x occurs.
        """

        @pl.program
        class P:
            @pl.function
            def mutate(self, T: pl.InOut[pl.Tensor[[64], pl.FP32]]) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = pl.add(T, T)
                return r

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                y: pl.Tensor[[64], pl.FP32],
                cond: pl.Scalar[pl.BOOL],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                if cond:
                    a: pl.Tensor[[64], pl.FP32] = self.mutate(x)  # noqa: F841
                else:
                    # x was never passed InOut on this CFG path; safe to read.
                    b: pl.Tensor[[64], pl.FP32] = pl.add(x, x)  # noqa: F841
                return pl.assemble(destination, y, [0])

        assert dep_analysis.check_inout_use_discipline(_seq_body(P, "main"), P) is None

    def test_self_read_in_call_args_is_allowed(self):
        """`f(T, inout=T)` — reading T as an arg on the same call is legal."""

        @pl.program
        class P:
            @pl.function
            def mutate(
                self,
                read_only: pl.Tensor[[64], pl.FP32],
                T: pl.InOut[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = pl.add(read_only, T)
                return r

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                # x passed twice: once as read-only, once as InOut. Arg-side read
                # happens before the call effect, so this is allowed.
                T_new: pl.Tensor[[64], pl.FP32] = self.mutate(x, x)
                return pl.assemble(destination, T_new, [0])

        assert dep_analysis.check_inout_use_discipline(_seq_body(P, "main"), P) is None

    def test_builtin_ops_do_not_kill_vars(self):
        """Built-in ops (tile.*/tensor.*) don't contribute to the dead set."""

        @pl.program
        class P:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                a: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                b: pl.Tensor[[64], pl.FP32] = pl.mul(x, x)
                c: pl.Tensor[[64], pl.FP32] = pl.add(a, b)
                return pl.assemble(destination, c, [0])

        assert dep_analysis.check_inout_use_discipline(_seq_body(P, "main"), P) is None

    def test_loop_backedge_is_flagged(self):
        """A call in a for body kills a var; an earlier read in the same body
        is reachable via the back-edge and must be flagged."""

        @pl.program
        class P:
            @pl.function
            def mutate(self, T: pl.InOut[pl.Tensor[[64], pl.FP32]]) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = pl.add(T, T)
                return r

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                # On iter 2, the read of x happens AFTER iter 1's mutate(x).
                # The back-edge reachability must flag this.
                for i in pl.range(0, 4, 1):  # noqa: F841
                    y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)  # VIOLATION via back-edge  # noqa: F841
                    z: pl.Tensor[[64], pl.FP32] = self.mutate(x)  # noqa: F841
                return pl.assemble(destination, x, [0])

        _assert_violation(_seq_body(P, "main"), P, "x")

    def test_for_loop_var_is_not_flagged(self):
        """The ForStmt's loop_var is a definition at the loop header, not a read.
        Even when the loop body mutates a var of the same name, the loop_var
        definition site itself must not be flagged."""

        # Construct IR where the for-stmt's loop_var shares a Var* with a var
        # killed earlier is not expressible in the DSL directly, but the fix is
        # structural (skip def fields in VisitStmt_). Verify the common case: a
        # clean for-loop over a range doesn't raise even when an outer InOut
        # call has happened.
        @pl.program
        class P:
            @pl.function
            def mutate(self, T: pl.InOut[pl.Tensor[[64], pl.FP32]]) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = pl.add(T, T)
                return r

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                T_new: pl.Tensor[[64], pl.FP32] = self.mutate(x)
                # Loop header `i` and iter_arg `acc` are definitions — must not
                # be flagged as reads even though the body runs after an InOut
                # call has marked `x` dead.
                for i, (acc,) in pl.range(0, 4, 1, init_values=(T_new,)):  # noqa: F841
                    acc = pl.yield_(pl.add(acc, T_new))
                return pl.assemble(destination, acc, [0])

        assert dep_analysis.check_inout_use_discipline(_seq_body(P, "main"), P) is None

    def test_build_graph_raises_on_violation(self):
        """`build_stmt_dependency_graph` must also abort on discipline violations."""

        @pl.program
        class P:
            @pl.function
            def mutate(self, T: pl.InOut[pl.Tensor[[64], pl.FP32]]) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = pl.add(T, T)
                return r

            @pl.function
            def main(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                T_new: pl.Tensor[[64], pl.FP32] = self.mutate(x)  # noqa: F841
                y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)  # VIOLATION
                return y

        with pytest.raises(pypto.Error, match="InOutUseDiscipline"):
            dep_analysis.build_stmt_dependency_graph(_seq_body(P, "main"), P)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
