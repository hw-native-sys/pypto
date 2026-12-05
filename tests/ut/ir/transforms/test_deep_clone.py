# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for DeepClone utility.

Tests that deep cloning creates fresh Var/IterArg objects at definition sites
while preserving IR structure and SSA consistency.
"""

import pypto.language as pl
import pytest
from pypto import DataType, backend, ir, passes
from pypto.backend import BackendType


def _get_function(program: ir.Program, name: str) -> ir.Function:
    """Get a function from a program by name."""
    func = program.get_function(name)
    assert func is not None, f"Function '{name}' not found in program"
    return func


class TestDeepCloneBasic:
    """Basic deep clone tests."""

    def test_clone_simple_body(self):
        """Deep-cloned body should preserve structure."""

        @pl.program
        class P:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                return pl.assemble(destination, x, [0])

        func = _get_function(P, "main")
        cloned_body, var_map = ir.deep_clone(func.body)
        assert cloned_body is not None
        # Simple return has no definition sites, so var_map should be empty
        assert len(var_map) == 0

    def test_clone_assign_stmt(self):
        """Deep clone creates fresh Var for AssignStmt LHS."""

        @pl.program
        class P:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                y: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                return pl.assemble(destination, y, [0])

        func = _get_function(P, "main")
        _cloned_body, var_map = ir.deep_clone(func.body)
        # var_map should contain at least the AssignStmt LHS var 'y'
        assert len(var_map) > 0
        # Each pair should have two distinct Var objects
        for orig, clone in var_map:
            assert orig is not clone

    def test_clone_body_is_distinct(self):
        """Cloned body should be a different object from the original."""

        @pl.program
        class P:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                y: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                return pl.assemble(destination, y, [0])

        func = _get_function(P, "main")
        cloned_body, _var_map = ir.deep_clone(func.body)
        assert cloned_body is not func.body


class TestDeepCloneWindows:
    def test_many_views_share_unchanged_external_window(self):
        """Memoized external slots retain identity without entering the definition map."""
        span = ir.Span.unknown()
        n = ir.Var("n", ir.ScalarType(DataType.INDEX), span)
        size = n
        for _ in range(256):
            size = ir.Add(size, n, DataType.INDEX, span)
        window = ir.WindowBuffer(ir.Var("buffer", ir.PtrType(), span), size)
        tensor_type = ir.DistributedTensorType([ir.ConstInt(64, DataType.INDEX, span)], DataType.FP32, window)
        before = ir.SeqStmts(
            [
                ir.AssignStmt(
                    ir.Var(f"view{i}", tensor_type, span),
                    ir.Call(ir.GlobalVar("view"), [], {}, tensor_type, span),
                    span,
                )
                for i in range(256)
            ],
            span,
        )

        after, mapping = ir.deep_clone(before)

        assert len(mapping) == 256
        assert all(original is not window and original is not n for original, _ in mapping)
        for assignment in ir.flatten_to_stmts(after):
            assert isinstance(assignment, ir.AssignStmt)
            for value in (assignment.var, assignment.value):
                assert isinstance(value.type, ir.DistributedTensorType)
                assert value.type.window_buffer is window

    @pytest.mark.parametrize("storage", ["external", "substituted", "local"])
    @pytest.mark.parametrize("call_kind", ["call", "submit"])
    def test_window_identity_shared_by_definition_and_call(self, storage, call_kind):
        """Captured slots stay external; cloned storage has one shared replacement."""
        span = ir.Span.unknown()
        base = ir.Var("buffer", ir.PtrType(), span)
        replacement = ir.Var("replacement", ir.PtrType(), span)
        window = ir.WindowBuffer(base, ir.ConstInt(256, DataType.INDEX, span))
        tensor_type = ir.DistributedTensorType([ir.ConstInt(64, DataType.INDEX, span)], DataType.FP32, window)
        result_type = (
            tensor_type
            if call_kind == "call"
            else ir.TupleType([tensor_type, ir.ScalarType(DataType.TASK_ID)])
        )
        view = ir.Var("view", result_type, span)
        if call_kind == "call":
            value = ir.Call(ir.GlobalVar("view"), [], {}, result_type, span)
        else:
            value = ir.Submit(ir.GlobalVar("view"), [], [], result_type, span)
        before = ir.AssignStmt(view, value, span)
        if storage == "local":
            allocation = ir.AssignStmt(
                base, ir.Call(ir.GlobalVar("allocate"), [], {}, ir.PtrType(), span), span
            )
            before = ir.SeqStmts([allocation, before], span)
        after, mapping = ir.deep_clone(
            before, var_map=[(base, replacement)] if storage == "substituted" else []
        )
        assignments = ir.flatten_to_stmts(after)
        assignment = assignments[-1]
        assert isinstance(assignment, ir.AssignStmt)
        windows = []
        for result in (assignment.var, assignment.value):
            result_type = result.type
            if isinstance(result_type, ir.TupleType):
                result_type = result_type.types[0]
            assert isinstance(result_type, ir.DistributedTensorType)
            windows.append(result_type.window_buffer)
        assert windows[0] is windows[1]
        cloned_window = windows[0]
        assert cloned_window is not None
        if storage == "external":
            assert cloned_window is window
        else:
            assert cloned_window is not window
            expected_base = replacement if storage == "substituted" else dict(mapping)[base]
            assert cloned_window.base is expected_base
        ir.assert_structural_equal(assignment.var.type, assignment.value.type)


class TestDeepCloneLoopCarries:
    """Only carries defined inside the cloned subtree receive fresh identities."""

    @pytest.mark.parametrize("substitute", [False, True])
    def test_external_iter_arg_is_preserved(self, substitute):
        span = ir.Span.unknown()
        scalar = ir.ScalarType(DataType.INDEX)
        seed = ir.Var("seed", scalar, span)
        carry = ir.IterArg("carry", scalar, seed, span)
        body = ir.ControlFlowBody([], [carry, carry], span, span)

        replacement = seed if substitute else carry
        cloned, var_map = ir.deep_clone(body, var_map=[(carry, seed)] if substitute else [])

        assert isinstance(cloned, ir.ControlFlowBody)
        assert all(value is replacement for value in cloned.yield_values)
        assert not var_map

    def test_external_iter_arg_in_type_is_preserved(self):
        span = ir.Span.unknown()
        scalar = ir.ScalarType(DataType.INDEX)
        seed = ir.Var("seed", scalar, span)
        carry = ir.IterArg("carry", scalar, seed, span)
        tensor = ir.Var("tensor", ir.TensorType([carry], DataType.FP32), span)

        cloned, var_map = ir.deep_clone(ir.AssignStmt(tensor, tensor, span))

        assert isinstance(cloned, ir.AssignStmt)
        assert isinstance(cloned.var.type, ir.TensorType)
        assert cloned.var.type.shape[0] is carry
        assert all(original is not carry for original, _ in var_map)

    @pytest.mark.parametrize("loop_kind", ["for", "while"])
    def test_local_iter_arg_is_cloned_with_external_seed(self, loop_kind):
        span = ir.Span.unknown()
        scalar = ir.ScalarType(DataType.INDEX)
        zero = ir.ConstInt(0, DataType.INDEX, span)
        one = ir.ConstInt(1, DataType.INDEX, span)
        outer = ir.IterArg("outer", scalar, zero, span)
        inner = ir.IterArg("inner", scalar, outer, span)
        result = ir.Var("result", scalar, span)
        body = ir.ControlFlowBody([], [inner], span, span)
        if loop_kind == "for":
            before = ir.ForStmt(ir.Var("i", scalar, span), zero, one, one, [inner], body, [result], span)
        else:
            before = ir.WhileStmt(ir.Lt(inner, one, DataType.BOOL, span), [inner], body, [result], span)

        cloned, var_map = ir.deep_clone(before)

        ir.assert_structural_equal(cloned, before)
        assert isinstance(cloned, (ir.ForStmt, ir.WhileStmt))
        new_inner = cloned.iter_args[0]
        assert new_inner is not inner
        assert new_inner.initValue is outer
        assert isinstance(cloned.body, ir.ControlFlowBody)
        assert cloned.body.yield_values[0] is new_inner
        if loop_kind == "while":
            assert isinstance(cloned, ir.WhileStmt)
            assert isinstance(cloned.condition, ir.Lt)
            assert cloned.condition.left is new_inner
        assert any(original is inner and fresh is new_inner for original, fresh in var_map)
        assert all(original is not outer for original, _ in var_map)


class TestDeepCloneNoSharedIdentity:
    """Tests that deep clone produces no shared Var identity."""

    def test_two_clones_no_shared_vars(self):
        """Two deep clones of the same body should have distinct Var objects."""

        @pl.program
        class P:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                y: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                return pl.assemble(destination, y, [0])

        func = _get_function(P, "main")
        _, map1 = ir.deep_clone(func.body)
        _, map2 = ir.deep_clone(func.body)

        # Both clones should have mappings
        assert len(map1) > 0
        assert len(map2) > 0

        # The cloned Vars from each clone should be different objects
        clones1 = {id(clone) for _, clone in map1}
        clones2 = {id(clone) for _, clone in map2}
        assert clones1.isdisjoint(clones2)


class TestDeepCloneWithExpandMixedKernel:
    """Integration test: ExpandMixedKernel uses DeepClone internally."""

    @pytest.fixture(autouse=True)
    def _setup_backend(self):
        """Configure Ascend950 backend for expand_mixed_kernel tests."""
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)
        yield
        backend.reset_for_testing()

    def test_expand_mixed_kernel_whole_program(self):
        """After ExpandMixedKernel, whole-program structural equality should work."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main_incore_0(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                out_0: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                x_mat: pl.Tile[[16, 128], pl.BF16] = pl.load(
                    x, [0, 0], [16, 128], target_memory=pl.MemorySpace.Mat
                )
                x_left: pl.Tile[[16, 128], pl.BF16] = pl.move(x_mat, target_memory=pl.MemorySpace.Left)
                y_mat: pl.Tile[[128, 128], pl.BF16] = pl.load(
                    y, [0, 0], [128, 128], target_memory=pl.MemorySpace.Mat
                )
                y_right: pl.Tile[[128, 128], pl.BF16] = pl.move(y_mat, target_memory=pl.MemorySpace.Right)
                z_tile: pl.Tile[[16, 128], pl.FP32] = pl.matmul(x_left, y_right)
                z_vec: pl.Tile[[16, 128], pl.FP32] = pl.move(z_tile, target_memory=pl.MemorySpace.Vec)
                out_0: pl.Tensor[[16, 128], pl.FP32] = pl.store(z_vec, [0, 0], out_0)
                return out_0

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                x: pl.Tensor[[16, 128], pl.BF16],
                y: pl.Tensor[[128, 128], pl.BF16],
                destination: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
            ) -> pl.Tensor[[16, 128], pl.FP32]:
                out_0: pl.Tensor[[16, 128], pl.FP32] = pl.create_tensor([16, 128], dtype=pl.FP32)
                z: pl.Tensor[[16, 128], pl.FP32] = self.main_incore_0(x, y, out_0)
                return pl.assemble(destination, z, [0, 0])

        After = passes.expand_mixed_kernel()(passes.infer_tile_memory_space()(Before))

        # Run expand again on the same input — should produce structurally equal result
        After2 = passes.expand_mixed_kernel()(passes.infer_tile_memory_space()(Before))

        # Whole-program structural equality should work now that DeepClone is used
        ir.assert_structural_equal(After, After2)


class TestDeepCloneTypeRemap:
    """Type annotations embed Exprs (shape dims, TileView/TensorView fields,
    MemRef byte_offset) that may reference scope Vars. DeepClone must rewrite
    those embedded Exprs through its expr_map_ — otherwise a cloned Var carries
    a type pointing at out-of-scope originals, which the printer surfaces as
    `pl.dynamic(...)` forward declarations.
    """

    @staticmethod
    def _make_assign_with_tile_var_referencing(loop_var: ir.Var) -> tuple[ir.AssignStmt, ir.Var]:
        """Build `t = loop_var` where t has TileType whose tile_view.valid_shape[0] is loop_var."""
        span = ir.Span.unknown()
        tile_view = ir.TileView(
            valid_shape=[loop_var],
            stride=[ir.ConstInt(1, DataType.INDEX, span)],
            start_offset=ir.ConstInt(0, DataType.INDEX, span),
        )
        tile_type = ir.TileType(
            [ir.ConstInt(4, DataType.INDEX, span)],
            DataType.FP32,
            None,  # memref
            tile_view,
            None,  # memory_space
        )
        t_var = ir.Var("t", tile_type, span)
        # The assignment value isn't the focus — we only inspect the LHS Var's type.
        return ir.AssignStmt(t_var, loop_var, span), t_var

    def test_cloned_tile_type_references_substituted_var(self):
        """valid_shape referencing a scope var gets remapped to the substitute."""
        span = ir.Span.unknown()
        i_orig = ir.Var("i", ir.ScalarType(DataType.INDEX), span)
        j_sub = ir.Var("j", ir.ScalarType(DataType.INDEX), span)

        assign, t_var = self._make_assign_with_tile_var_referencing(i_orig)
        cloned, var_map = ir.deep_clone(assign, var_map=[(i_orig, j_sub)])

        assert isinstance(cloned, ir.AssignStmt)
        cloned_t = cloned.var
        assert cloned_t is not t_var  # fresh Var at the def site
        cloned_tile_type = cloned_t.type
        assert isinstance(cloned_tile_type, ir.TileType)
        assert cloned_tile_type.tile_view is not None

        # The embedded valid_shape[0] must now reference j_sub, not i_orig.
        valid_shape_0 = cloned_tile_type.tile_view.valid_shape[0]
        assert valid_shape_0 is j_sub
        assert valid_shape_0 is not i_orig

        # Sanity: the def-site var_map contains the t clone.
        assert any(orig is t_var and clone is cloned_t for orig, clone in var_map)

    def test_cloned_type_unchanged_when_no_substitution(self):
        """Without substitution, the embedded Expr identity survives intact."""
        span = ir.Span.unknown()
        i_orig = ir.Var("i", ir.ScalarType(DataType.INDEX), span)

        assign, _ = self._make_assign_with_tile_var_referencing(i_orig)
        cloned, _ = ir.deep_clone(assign)  # empty var_map

        assert isinstance(cloned, ir.AssignStmt)
        cloned_tile_type = cloned.var.type
        assert isinstance(cloned_tile_type, ir.TileType)
        assert cloned_tile_type.tile_view is not None
        # External vars pass through VisitExpr_(VarPtr) unchanged (no substitution).
        assert cloned_tile_type.tile_view.valid_shape[0] is i_orig


class TestDeepCloneIterArgScope:
    """Cloning a use must not create a definition for an enclosing loop's state."""

    @pytest.mark.parametrize("substitute", [False, True])
    def test_external_iter_arg_in_value_and_type(self, substitute):
        span = ir.Span.unknown()
        zero = ir.ConstInt(0, DataType.INDEX, span)
        old = ir.IterArg("old", ir.ScalarType(DataType.INDEX), zero, span)
        replacement = ir.Var("replacement", old.type, span)
        view = ir.TileView(valid_shape=[old], stride=[old], start_offset=old)
        # Keep valid_shape distinct from shape: equal expressions are canonicalized away.
        tile_type = ir.TileType([ir.Add(old, zero, DataType.INDEX, span)], DataType.FP32, None, view, None)
        tile = ir.Var("tile", tile_type, span)
        # Deliberately inspect metadata independently of op type inference.
        body = ir.AssignStmt(tile, old, span)
        cloned, mapping = ir.deep_clone(body, [(old, replacement)] if substitute else [])
        expected = replacement if substitute else old

        assert isinstance(cloned, ir.AssignStmt)
        assert cloned.var is not tile
        assert cloned.value is expected
        assert isinstance(cloned.var.type, ir.TileType)
        assert isinstance(cloned.var.type.shape[0], ir.Add)
        assert cloned.var.type.shape[0].left is expected
        cloned_view = cloned.var.type.tile_view
        assert cloned_view is not None
        assert cloned_view.valid_shape[0] is expected
        assert cloned_view.stride[0] is expected
        assert cloned_view.start_offset is expected
        assert all(original is not old for original, _ in mapping)

    @pytest.mark.parametrize("loop_kind", ["for", "while"])
    @pytest.mark.parametrize("substitute", [False, True])
    @pytest.mark.parametrize("reverse", [False, True])
    def test_owned_iter_args_are_fresh_and_capture_outer_state(self, loop_kind, substitute, reverse):
        span = ir.Span.unknown()
        zero = ir.ConstInt(0, DataType.INDEX, span)
        one = ir.ConstInt(1, DataType.INDEX, span)
        stop = ir.ConstInt(4, DataType.INDEX, span)
        scalar = ir.ScalarType(DataType.INDEX)
        # Equal names must not confuse the external capture with the owned definition.
        outer = ir.IterArg("state", scalar, zero, span)
        replacement = ir.Var("replacement", scalar, span)
        state = ir.IterArg("state", scalar, outer, span)
        view = ir.TileView(valid_shape=[state], stride=[one], start_offset=zero)
        tile_type = ir.TileType([stop], DataType.FP32, None, view, None)
        initial_tile = ir.Var("initial_tile", tile_type, span)
        tile_state = ir.IterArg("tile", tile_type, initial_tile, span)
        body = ir.ControlFlowBody([], [ir.Add(state, one, DataType.INDEX, span), tile_state], span, span)
        returns = [ir.Var("result", scalar, span), ir.Var("tile_result", tile_type, span)]
        owned = [state, tile_state]
        if reverse:
            # Type references need not follow iter-arg list order.
            owned.reverse()
            returns.reverse()
            body = ir.ControlFlowBody([], list(reversed(body.yield_values)), span, span)
        if loop_kind == "for":
            loop = ir.ForStmt(ir.Var("i", scalar, span), zero, stop, one, owned, body, returns, span)
        else:
            loop = ir.WhileStmt(ir.Lt(state, stop, DataType.BOOL, span), owned, body, returns, span)

        first, _ = ir.deep_clone(loop, [(outer, replacement)] if substitute else [])
        second, mapping = ir.deep_clone(loop, [(outer, replacement)] if substitute else [])
        assert isinstance(first, (ir.ForStmt, ir.WhileStmt))
        assert isinstance(second, (ir.ForStmt, ir.WhileStmt))
        scalar_index, tile_index = (1, 0) if reverse else (0, 1)
        fresh, fresh_tile = second.iter_args[scalar_index], second.iter_args[tile_index]
        assert fresh is not state and fresh is not first.iter_args[scalar_index]
        assert fresh_tile is not tile_state and fresh_tile is not first.iter_args[tile_index]
        assert fresh.initValue is (replacement if substitute else outer)
        assert fresh_tile.initValue is initial_tile
        assert isinstance(fresh_tile.type, ir.TileType)
        assert fresh_tile.type.tile_view is not None
        assert fresh_tile.type.tile_view.valid_shape[0] is fresh
        assert isinstance(second.body, ir.ControlFlowBody)
        yielded_state = second.body.yield_values[scalar_index]
        assert isinstance(yielded_state, ir.Add)
        assert yielded_state.left is fresh
        assert second.body.yield_values[tile_index] is fresh_tile
        if isinstance(second, ir.WhileStmt):
            assert isinstance(second.condition, ir.Lt)
            assert second.condition.left is fresh
        assert all(original is not outer for original, _ in mapping)
        assert any(original is state and clone is fresh for original, clone in mapping)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
