# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for read-only valid-extent positivity analysis and guard elision."""

import pytest
from pypto import DataType, codegen, ir
from pypto import language as pl
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.pypto_core import passes

_SPAN = ir.Span.unknown()


def _lower_and_codegen(program: ir.Program, *, enable_buffer_ir: bool = False) -> str:
    with passes.PassContext([], enable_buffer_ir=enable_buffer_ir):
        lowered = PassManager(OptimizationStrategy.Default).run_passes(program)
    kernel = lowered.get_function("kernel")
    assert kernel is not None
    assert kernel.ir_stage == (
        ir.FunctionIRStage.Buffer if enable_buffer_ir else ir.FunctionIRStage.Functional
    )
    return codegen.PTOCodegen().generate(lowered, emit_tile_addr=True, emit_source_loc=False)


def _const_idx(value: int) -> ir.ConstInt:
    return ir.ConstInt(value, DataType.INDEX, _SPAN)


def _buf_call(name: str, args: list[ir.Expr], result_type: ir.Type | None = None) -> ir.Call:
    return ir.Call(ir.get_op(name), args, {}, None, result_type or ir.VoidType(), _SPAN)


def _buf_alloc(name: str, valid_exprs: list[ir.Expr]) -> tuple[ir.Var, ir.AssignStmt]:
    buf_type = ir.BufferType([16, 64], DataType.FP32, ir.MemorySpace.Vec, [-1, -1])
    var = ir.Var(name, buf_type, _SPAN)
    alloc = _buf_call("buffer.alloc", [ir.MakeTuple(valid_exprs, _SPAN)], buf_type)
    return var, ir.AssignStmt(var, alloc, _SPAN)


@pytest.mark.usefixtures("ascend_backend")
@pytest.mark.parametrize("enable_buffer_ir", [False, True])
def test_loop_bounded_min_remainder_elides_scf_if(enable_buffer_ir):
    """min(16, n - i) inside `for i in range(0, n, 16)` is strictly positive."""

    @pl.program
    class TailLoop:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(
            self,
            src: pl.Tensor[[256, 64], pl.FP32],
            n: pl.Scalar[pl.INDEX],
            out: pl.Out[pl.Tensor[[256, 64], pl.FP32]],
        ):
            for i in pl.range(0, n, 16):
                rows = pl.min(16, n - i)
                x = pl.tile.load(src, [i, 0], [16, 64], valid_shape=[rows, 64], target_memory=pl.Mem.Vec)
                y = pl.tile.adds(x, 1.0)
                pl.tile.store(y, [i, 0], out)

    pto = _lower_and_codegen(TailLoop, enable_buffer_ir=enable_buffer_ir)
    assert "scf.if" not in pto
    assert "pto.tload" in pto and "pto.tstore" in pto


@pytest.mark.usefixtures("ascend_backend")
@pytest.mark.parametrize("enable_buffer_ir", [False, True])
def test_block_idx_strided_loop_tail_elides_scf_if(enable_buffer_ir):
    """Lowered `buffer.get_block_idx()` keeps its non-negative lower bound without a launcher."""

    @pl.program
    class BlockStrided:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(
            self,
            src: pl.Tensor[[512, 64], pl.FP32],
            out: pl.Out[pl.Tensor[[512, 64], pl.FP32]],
        ):
            worker = pl.tile.get_block_idx()
            for tg_idx in pl.range(worker, 32, 4):
                tg = tg_idx * 16
                rows = pl.min(512 - tg, 16)
                x = pl.tile.load(src, [tg, 0], [16, 64], valid_shape=[rows, 64], target_memory=pl.Mem.Vec)
                pl.tile.store(x, [tg, 0], out)

    pto = _lower_and_codegen(BlockStrided, enable_buffer_ir=enable_buffer_ir)
    assert "scf.if" not in pto
    assert "pto.tload" in pto and "pto.tstore" in pto


@pytest.mark.usefixtures("ascend_backend")
@pytest.mark.parametrize("enable_buffer_ir", [False, True])
def test_subblock_idx_strided_loop_tail_elides_scf_if(enable_buffer_ir):
    """Lowered `buffer.get_subblock_idx()` keeps its non-negative lower bound in codegen."""

    @pl.program
    class SubblockStrided:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(
            self,
            src: pl.Tensor[[512, 64], pl.FP32],
            out: pl.Out[pl.Tensor[[512, 64], pl.FP32]],
        ):
            sb = pl.tile.get_subblock_idx()
            for tg_idx in pl.range(sb, 32, 2):
                tg = tg_idx * 16
                rows = pl.min(512 - tg, 16)
                x = pl.tile.load(src, [tg, 0], [16, 64], valid_shape=[rows, 64], target_memory=pl.Mem.Vec)
                pl.tile.store(x, [tg, 0], out)

    pto = _lower_and_codegen(SubblockStrided, enable_buffer_ir=enable_buffer_ir)
    assert "scf.if" not in pto
    assert "pto.tload" in pto and "pto.tstore" in pto


@pytest.mark.usefixtures("ascend_backend")
@pytest.mark.parametrize("enable_buffer_ir", [False, True])
def test_block_num_min_extent_elides_scf_if(enable_buffer_ir):
    """Lowered `buffer.get_block_num()` keeps its >= 1 lower bound in codegen.

    Use the query in the extent here. A dynamic loop step stays on Tile IR.
    """

    @pl.program
    class BlockNumExtent:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(
            self,
            src: pl.Tensor[[512, 64], pl.FP32],
            out: pl.Out[pl.Tensor[[512, 64], pl.FP32]],
        ):
            rows = pl.min(pl.tile.get_block_num(), 16)
            x = pl.tile.load(src, [0, 0], [16, 64], valid_shape=[rows, 64], target_memory=pl.Mem.Vec)
            pl.tile.store(x, [0, 0], out)

    pto = _lower_and_codegen(BlockNumExtent, enable_buffer_ir=enable_buffer_ir)
    assert "scf.if" not in pto
    assert "pto.tload" in pto and "pto.tstore" in pto


@pytest.mark.usefixtures("ascend_backend")
def test_block_num_step_loop_elides_scf_if():
    """Tile IR loop with `get_block_idx` start and `get_block_num` step elides guards."""

    @pl.program
    class BlockNumStepLoop:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(
            self,
            src: pl.Tensor[[512, 64], pl.FP32],
            n: pl.Scalar[pl.INDEX],
            out: pl.Out[pl.Tensor[[512, 64], pl.FP32]],
        ):
            worker = pl.tile.get_block_idx()
            stride = pl.tile.get_block_num()
            for tg_idx in pl.range(worker, n, stride):
                rows = pl.min(n - tg_idx, 16)
                x = pl.tile.load(src, [tg_idx, 0], [16, 64], valid_shape=[rows, 64], target_memory=pl.Mem.Vec)
                pl.tile.store(x, [tg_idx, 0], out)

    pto = _lower_and_codegen(BlockNumStepLoop, enable_buffer_ir=False)
    assert "pto.tload" in pto and "pto.tstore" in pto
    assert "scf.if" not in pto, pto


@pytest.mark.usefixtures("ascend_backend")
@pytest.mark.parametrize("query_case", ["block_idx", "subblock_idx", "block_num"])
def test_direct_buffer_ir_spmd_queries_elide_scf_if(query_case):
    """Explicit Buffer IR preserves lower bounds for all three SPMD queries without LowerTileToBuffer.

    Direct Buffer IR codegen requires a positive constant ForStmt step, so
    `buffer.get_block_num()` is exercised directly in the transfer extent while
    `buffer.get_block_idx()` and `buffer.get_subblock_idx()` seed strided loops.
    """
    tensor_type = ir.TensorType([512, 64], DataType.FP32)
    src = ir.Var("src", tensor_type, _SPAN)
    out = ir.Var("out", tensor_type, _SPAN)
    rows = ir.Var("rows", ir.ScalarType(DataType.INDEX), _SPAN)
    tile, alloc = _buf_alloc("tile", [rows, _const_idx(64)])
    extents = ir.MakeTuple([rows, _const_idx(64)], _SPAN)
    stmts: list[ir.Stmt]
    if query_case == "block_num":
        count = ir.Var("count", ir.ScalarType(DataType.INDEX), _SPAN)
        offsets = ir.MakeTuple([_const_idx(0), _const_idx(0)], _SPAN)
        stmts = [
            ir.AssignStmt(count, _buf_call("buffer.get_block_num", [], ir.ScalarType(DataType.INDEX)), _SPAN),
            ir.AssignStmt(rows, ir.Min(count, _const_idx(16), DataType.INDEX, _SPAN), _SPAN),
            alloc,
            ir.EvalStmt(_buf_call("buffer.load", [src, offsets, extents, tile]), _SPAN),
            ir.EvalStmt(_buf_call("buffer.store", [tile, offsets, extents, out]), _SPAN),
        ]
    else:
        start = ir.Var("start", ir.ScalarType(DataType.INDEX), _SPAN)
        idx = ir.Var("idx", ir.ScalarType(DataType.INDEX), _SPAN)
        tg = ir.Var("tg", ir.ScalarType(DataType.INDEX), _SPAN)
        op_name = "buffer.get_block_idx" if query_case == "block_idx" else "buffer.get_subblock_idx"
        step = 4 if query_case == "block_idx" else 2
        offsets = ir.MakeTuple([tg, _const_idx(0)], _SPAN)
        body = ir.ControlFlowBody(
            [
                ir.AssignStmt(tg, ir.Mul(idx, _const_idx(16), DataType.INDEX, _SPAN), _SPAN),
                ir.AssignStmt(
                    rows,
                    ir.Min(
                        ir.Sub(_const_idx(512), tg, DataType.INDEX, _SPAN),
                        _const_idx(16),
                        DataType.INDEX,
                        _SPAN,
                    ),
                    _SPAN,
                ),
                alloc,
                ir.EvalStmt(_buf_call("buffer.load", [src, offsets, extents, tile]), _SPAN),
                ir.EvalStmt(_buf_call("buffer.store", [tile, offsets, extents, out]), _SPAN),
            ],
            [],
            _SPAN,
        )
        stmts = [
            ir.AssignStmt(start, _buf_call(op_name, [], ir.ScalarType(DataType.INDEX)), _SPAN),
            ir.ForStmt(idx, start, _const_idx(32), _const_idx(step), [], body, [], _SPAN),
        ]
    fn = ir.Function(
        "kernel",
        [src, (out, ir.ParamDirection.Out)],
        [],
        ir.SeqStmts(stmts, _SPAN),
        _SPAN,
        type=ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    program = ir.Program([fn], f"DirectBuffer_{query_case}", _SPAN)
    pto = codegen.PTOCodegen().generate(program, emit_tile_addr=False, emit_source_loc=False)
    assert "pto.tload" in pto and "pto.tstore" in pto
    assert "scf.if" not in pto, pto


@pytest.mark.usefixtures("ascend_backend")
@pytest.mark.parametrize("enable_buffer_ir", [False, True])
def test_branch_guarded_positive_extent_elides_inner_guard(enable_buffer_ir):
    """Explicit `if rows > 0:` makes inner dynamic load/store proven non-empty on both paths."""

    @pl.program
    class BranchGuarded:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(
            self,
            src: pl.Tensor[[16, 64], pl.FP32],
            rows: pl.Scalar[pl.INDEX],
            out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
        ):
            if rows > 0:
                v = pl.min(rows, 16)
                x = pl.tile.load(src, [0, 0], [16, 64], valid_shape=[v, 64], target_memory=pl.Mem.Vec)
                pl.tile.store(x, [0, 0], out)

    pto = _lower_and_codegen(BranchGuarded, enable_buffer_ir=enable_buffer_ir)
    # Only the user's explicit `if rows > 0:` remains; no nested non-empty guards.
    assert pto.count("scf.if") == 1


@pytest.mark.usefixtures("ascend_backend")
@pytest.mark.parametrize("enable_buffer_ir", [False, True])
def test_unproven_dynamic_extent_keeps_single_guard_per_access(enable_buffer_ir):
    """An unguarded min(batch, 16) keeps one guard per transfer with no duplicate nested scf.if."""

    @pl.program
    class UnguardedBatch:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(
            self,
            src: pl.Tensor[[16, 64], pl.FP32],
            batch: pl.Scalar[pl.INDEX],
            out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
        ):
            rows = pl.min(batch, 16)
            x = pl.tile.load(src, [0, 0], [16, 64], valid_shape=[rows, 64], target_memory=pl.Mem.Vec)
            pl.tile.store(x, [0, 0], out)

    pto = _lower_and_codegen(UnguardedBatch, enable_buffer_ir=enable_buffer_ir)
    # Buffer lowering wraps each unproven access in `if rows > 0:`; PTO codegen
    # re-proves positivity inside that branch and avoids emitting a second guard.
    assert pto.count("scf.if") == 2


@pytest.mark.usefixtures("ascend_backend")
def test_int32_wrapping_sum_keeps_guard():
    """Widening the result to INDEX cannot undo an INT32 overflow."""

    @pl.program
    class WrappingInt32:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(
            self,
            src: pl.Tensor[[16, 64], pl.FP32],
            a: pl.Scalar[pl.INT32],
            b: pl.Scalar[pl.INT32],
            out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
        ):
            if a > 0 and b > 0:
                v = a + b
                x = pl.tile.load(
                    src, [0, 0], [16, 64], valid_shape=[pl.cast(v, pl.INDEX), 64], target_memory=pl.Mem.Vec
                )
                pl.tile.store(x, [0, 0], out)

    pto = _lower_and_codegen(WrappingInt32, enable_buffer_ir=False)
    # Outer `if a > 0 and b > 0:` plus non-empty guards around load and store.
    assert pto.count("scf.if") >= 3


@pytest.mark.usefixtures("ascend_backend")
def test_wrapping_sub_lhs_and_neg_keep_guard():
    """Wrapping `(a + b) - 1` and `-a` (a == INT64_MIN) must keep their non-empty guards."""

    @pl.program
    class WrappingSubLhs:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(
            self,
            src: pl.Tensor[[16, 64], pl.FP32],
            a: pl.Scalar[pl.INDEX],
            b: pl.Scalar[pl.INDEX],
            out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
        ):
            if a > 0 and b > 0:
                s = a + b
                v = s - 1
                x = pl.tile.load(src, [0, 0], [16, 64], valid_shape=[v, 64], target_memory=pl.Mem.Vec)
                pl.tile.store(x, [0, 0], out)

    pto_sub = _lower_and_codegen(WrappingSubLhs, enable_buffer_ir=False)
    assert pto_sub.count("scf.if") >= 3

    @pl.program
    class WrappingNeg:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(
            self,
            src: pl.Tensor[[16, 64], pl.FP32],
            a: pl.Scalar[pl.INDEX],
            out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
        ):
            if a < 0:
                v = -a
                x = pl.tile.load(src, [0, 0], [16, 64], valid_shape=[v, 64], target_memory=pl.Mem.Vec)
                pl.tile.store(x, [0, 0], out)

    pto_neg = _lower_and_codegen(WrappingNeg, enable_buffer_ir=False)
    assert pto_neg.count("scf.if") >= 3


@pytest.mark.usefixtures("ascend_backend")
def test_every_dimension_must_be_nonempty_after_integer_conversion():
    """Narrowing casts and INT32 products of positive operands can still produce zero."""

    @pl.program
    class NarrowOrOverflow:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(
            self,
            src: pl.Tensor[[16, 64], pl.FP32],
            rows: pl.Scalar[pl.INDEX],
            cols: pl.Scalar[pl.INT32],
            out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
        ):
            if rows > 0 and cols > 0:
                width = pl.cast(pl.cast(cols, pl.INT8), pl.INDEX)
                tile = pl.tile.load(src, [0, 0], [16, 64], valid_shape=[rows, width])
                pl.tile.store(tile, [0, 0], out)
                product = pl.cast(cols * cols, pl.INDEX)
                tile2 = pl.tile.load(src, [0, 0], [16, 64], valid_shape=[rows, product])
                pl.tile.store(tile2, [0, 0], out)

    pto = _lower_and_codegen(NarrowOrOverflow, enable_buffer_ir=False)
    # Outer branch plus guards on both loads and both stores.
    assert pto.count("scf.if") == 5


@pytest.mark.usefixtures("ascend_backend")
@pytest.mark.parametrize("enable_buffer_ir", [False, True])
def test_while_condition_proves_current_iter_arg_positive(enable_buffer_ir):
    """Each executed iteration has positive remaining rows, including the partial last tile."""

    @pl.program
    class WhileTail:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(
            self,
            src: pl.Tensor[[48, 64], pl.FP32],
            n: pl.Scalar[pl.INDEX],
            out: pl.Out[pl.Tensor[[48, 64], pl.FP32]],
        ):
            for (remaining,) in pl.while_(init_values=(n,)):
                pl.cond(remaining > 0)
                offset = n - remaining
                x = pl.tile.load(
                    src,
                    [offset, 0],
                    [16, 64],
                    valid_shape=[pl.min(remaining, 16), 64],
                    target_memory=pl.Mem.Vec,
                )
                pl.tile.store(x, [offset, 0], out)
                _end = pl.yield_(remaining - 16)

    pto = _lower_and_codegen(WhileTail, enable_buffer_ir=enable_buffer_ir)
    assert "scf.while" in pto and "scf.condition" in pto
    assert pto.count("pto.tload") == pto.count("pto.tstore") == 1
    assert "scf.if" not in pto


@pytest.mark.usefixtures("ascend_backend")
@pytest.mark.parametrize("enable_buffer_ir", [False, True])
def test_iter_arg_uses_branch_facts_only_in_scope(enable_buffer_ir):
    """The initial 16 becomes zero on the backedge. Only the guarded pair is proven positive."""

    @pl.program
    class CarriedRows:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(
            self,
            src: pl.Tensor[[64, 64], pl.FP32],
            out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ):
            for i, (rows,) in pl.range(2, init_values=(16,)):
                offset = i * 32
                if rows > 0:
                    x = pl.tile.load(
                        src, [offset, 0], [16, 64], valid_shape=[rows, 64], target_memory=pl.Mem.Vec
                    )
                    pl.tile.store(x, [offset, 0], out)
                y = pl.tile.load(
                    src, [offset + 16, 0], [16, 64], valid_shape=[rows, 64], target_memory=pl.Mem.Vec
                )
                pl.tile.store(y, [offset + 16, 0], out)
                _end = pl.yield_(rows - 16)

    pto = _lower_and_codegen(CarriedRows, enable_buffer_ir=enable_buffer_ir)
    assert "scf.for" in pto
    assert pto.count("pto.tload") == pto.count("pto.tstore") == 2
    assert pto.count("scf.if") == 3  # The source branch and both guards outside it.


@pytest.mark.usefixtures("ascend_backend")
def test_nested_tile_access_ignores_stale_attr():
    """Proofs stay scoped to their branch, and hand-attached `proven_non_empty` attrs are ignored."""

    @pl.program
    class LocalScopeAndStaleAttr:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(
            self,
            src: pl.Tensor[[16, 64], pl.FP32],
            rows: pl.Scalar[pl.INDEX],
            out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
        ):
            if rows > 0:
                x = pl.tile.load(src, [0, 0], [16, 64], valid_shape=[rows, 64], target_memory=pl.Mem.Vec)
                pl.tile.store(x, [0, 0], out)
            # Even if a caller stamps `proven_non_empty=True` on a nested load
            # outside the branch, the read-only analysis ignores the attribute.
            y = pl.tile.adds(
                pl.tile.load(
                    src,
                    [0, 0],
                    [16, 64],
                    valid_shape=[rows, 64],
                    target_memory=pl.Mem.Vec,
                    attrs={"proven_non_empty": True},
                ),
                1.0,
            )
            pl.tile.store(y, [0, 0], out, attrs={"proven_non_empty": True})

    pto = _lower_and_codegen(LocalScopeAndStaleAttr)
    # One `if rows > 0:` (inner load/store elided) + two guards for sibling load/store.
    assert pto.count("scf.if") == 3


@pytest.mark.usefixtures("ascend_backend")
@pytest.mark.parametrize("second_width", [3, 5])
@pytest.mark.parametrize("enable_buffer_ir", [False, True])
def test_proof_covers_every_launch_of_a_shared_kernel(second_width, enable_buffer_ir):
    """A fifth block has zero remaining rows, so the wider launch keeps guards for both."""

    @pl.program
    class SharedKernel:
        @pl.function(type=pl.FunctionType.AIV)
        def copy(
            self, x: pl.Tensor[[80, 64], pl.FP32], y: pl.Out[pl.Tensor[[80, 64], pl.FP32]]
        ) -> pl.Tensor[[80, 64], pl.FP32]:
            row = pl.tile.get_block_idx() * 16
            rows = pl.min(16, 64 - row)
            tile = pl.tile.load(x, [row, 0], [16, 64], valid_shape=[rows, 64], target_memory=pl.Mem.Vec)
            result = pl.tile.store(tile, [row, 0], y)
            return result

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            x: pl.Tensor[[80, 64], pl.FP32],
            y: pl.Out[pl.Tensor[[80, 64], pl.FP32]],
            z: pl.Out[pl.Tensor[[80, 64], pl.FP32]],
        ) -> tuple[pl.Tensor[[80, 64], pl.FP32], pl.Tensor[[80, 64], pl.FP32]]:
            with pl.manual_scope():
                a, tid = pl.spmd_submit(self.copy, x, y, core_num=4)
                b, tid2 = pl.spmd_submit(self.copy, x, z, core_num=second_width, deps=[tid])
            return a, b

    with passes.PassContext([], enable_buffer_ir=enable_buffer_ir):
        lowered = PassManager(OptimizationStrategy.Default).run_passes(SharedKernel)
    kernel = lowered.get_function("copy")
    assert kernel is not None
    assert kernel.ir_stage == (
        ir.FunctionIRStage.Buffer if enable_buffer_ir else ir.FunctionIRStage.Functional
    )
    unit = ir.Program([kernel], lowered.name, lowered.span)
    emitter = codegen.PTOCodegen()
    emitter.set_scalar_offset_program(lowered)
    pto = emitter.generate_bundle(unit, emit_source_loc=False).caller_source
    assert "pto.tload" in pto and "pto.tstore" in pto
    assert pto.count("scf.if") == (0 if second_width <= 4 else 2)


@pytest.mark.usefixtures("ascend_backend")
@pytest.mark.parametrize("enable_buffer_ir", [False, True])
def test_standalone_consumers_keep_guards_without_launcher(enable_buffer_ir):
    """Extracting a kernel without its launch sites must retain guards in lowering and codegen."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def copy(
            self, x: pl.Tensor[[80, 64], pl.FP32], y: pl.Out[pl.Tensor[[80, 64], pl.FP32]]
        ) -> pl.Tensor[[80, 64], pl.FP32]:
            row = pl.tile.get_block_idx() * 16
            rows = pl.min(16, 64 - row)
            tile = pl.tile.load(x, [row, 0], [16, 64], valid_shape=[rows, 64])
            result = pl.tile.store(tile, [row, 0], y)
            return result

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            x: pl.Tensor[[80, 64], pl.FP32],
            y: pl.Out[pl.Tensor[[80, 64], pl.FP32]],
        ) -> pl.Tensor[[80, 64], pl.FP32]:
            with pl.manual_scope():
                result, tid = pl.spmd_submit(self.copy, x, y, core_num=4)
            return result

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def copy(
            self, x: pl.Tensor[[80, 64], pl.FP32], y: pl.Out[pl.Tensor[[80, 64], pl.FP32]]
        ) -> pl.Tensor[[80, 64], pl.FP32]:
            row = pl.tile.get_block_idx() * 16
            rows = pl.min(16, 64 - row)
            tile = pl.tile.load(x, [row, 0], [16, 64], valid_shape=[rows, 64])
            result = pl.tile.store(tile, [row, 0], y)
            return result

    def kernel_only(program: ir.Program) -> ir.Program:
        kernel = program.get_function("copy")
        assert kernel is not None
        return ir.Program([kernel], program.name, program.span)

    with passes.PassContext([], enable_buffer_ir=enable_buffer_ir):
        manager = PassManager(OptimizationStrategy.Default)
        planned = Before
        for name, step in zip(manager.pass_names, manager.passes, strict=True):
            if name == "LowerTileToBuffer":
                break
            planned = step(planned)

        isolated = kernel_only(planned)
        assert "proven_non_empty" not in ir.python_print(isolated)
        if enable_buffer_ir:
            lowered_isolated = passes.lower_tile_to_buffer()(isolated)
            ir.assert_structural_equal(lowered_isolated, manager.run_passes(Expected))
            assert ir.python_print(lowered_isolated).count("if ") == 2

        program = manager.run_passes(Before)

    unit = kernel_only(program)
    assert ("buffer.load" in ir.python_print(unit)) == enable_buffer_ir

    prefix = "buffer" if enable_buffer_ir else "tile"
    transfers = {ir.get_op(f"{prefix}.load").name, ir.get_op(f"{prefix}.store").name}

    class StaleProof(ir.IRMutator):
        def visit_call(self, op: ir.Call) -> ir.Expr:
            if op.op.name in transfers:
                return ir.set_call_attrs(op, {**op.attrs, "proven_non_empty": True})
            return super().visit_call(op)

    # Attach legacy metadata after selection so the Buffer case reaches Buffer codegen.
    stale = StaleProof().visit_program(unit)
    assert ir.python_print(stale).count("proven_non_empty") == 2
    emitter = codegen.PTOCodegen()
    for standalone_unit in (unit, stale):
        standalone = emitter.generate(standalone_unit, emit_tile_addr=True, emit_source_loc=False)
        assert "pto.tload" in standalone and "pto.tstore" in standalone
        assert standalone.count("scf.if") == 2
    emitter.set_scalar_offset_program(program)
    launched = emitter.generate_bundle(unit, emit_source_loc=False).caller_source
    assert "pto.tload" in launched and "pto.tstore" in launched
    assert "scf.if" not in launched


@pytest.mark.usefixtures("ascend_backend")
def test_reassigned_bool_condition_does_not_elide_guard():
    """Non-SSA reassignment of a BOOL variable must not substitute the later `n > 0` definition.

    Constructed on Tile IR because Buffer IR codegen enforces SSAVerify up front.
    """
    src = ir.Var("src", ir.TensorType([16, 64], DataType.FP32), _SPAN)
    n = ir.Var("n", ir.ScalarType(DataType.INDEX), _SPAN)
    flag = ir.Var("flag", ir.ScalarType(DataType.BOOL), _SPAN)
    cond = ir.Var("cond", ir.ScalarType(DataType.BOOL), _SPAN)
    zero = _const_idx(0)
    c16 = _const_idx(16)
    c64 = _const_idx(64)
    tile_type = ir.TileType(
        [16, 64], DataType.FP32, tile_view=ir.TileView([n, c64]), memory_space=ir.MemorySpace.Vec
    )
    tile = ir.Var("tile", tile_type, _SPAN)
    load = ir.AssignStmt(
        tile,
        ir.Call(
            ir.get_op("tile.load"),
            [
                src,
                ir.MakeTuple([zero, zero], _SPAN),
                ir.MakeTuple([c16, c64], _SPAN),
                ir.MakeTuple([n, c64], _SPAN),
            ],
            tile_type,
            _SPAN,
        ),
        _SPAN,
    )
    stmts: list[ir.Stmt] = [
        ir.AssignStmt(cond, ir.Le(n, zero, DataType.BOOL, _SPAN), _SPAN),
        ir.IfStmt(
            flag,
            ir.ControlFlowBody([ir.AssignStmt(cond, ir.Gt(n, zero, DataType.BOOL, _SPAN), _SPAN)], [], _SPAN),
            ir.ControlFlowBody([], [], _SPAN),
            [],
            _SPAN,
        ),
        ir.IfStmt(cond, ir.ControlFlowBody([load], [], _SPAN), ir.ControlFlowBody([], [], _SPAN), [], _SPAN),
    ]
    fn = ir.Function(
        "kernel",
        [src, n, flag],
        [],
        ir.SeqStmts(stmts, _SPAN),
        _SPAN,
        type=ir.FunctionType.AIV,
    )
    program = ir.Program([fn], "ReassignedBoolCond", _SPAN)
    pto = codegen.PTOCodegen().generate(program, emit_tile_addr=False, emit_source_loc=False)
    assert "pto.tload" in pto
    # `if flag`, `if cond`, and the retained non-empty guard around `pto.tload`.
    assert pto.count("scf.if") == 3, pto


def _tile_load_call(src: ir.Var, rows: ir.Expr) -> tuple[ir.TileType, ir.Call]:
    zero = _const_idx(0)
    c16 = _const_idx(16)
    c64 = _const_idx(64)
    tile_type = ir.TileType(
        [16, 64], DataType.FP32, tile_view=ir.TileView([rows, c64]), memory_space=ir.MemorySpace.Vec
    )
    call = ir.Call(
        ir.get_op("tile.load"),
        [
            src,
            ir.MakeTuple([zero, zero], _SPAN),
            ir.MakeTuple([c16, c64], _SPAN),
            ir.MakeTuple([rows, c64], _SPAN),
        ],
        tile_type,
        _SPAN,
    )
    return tile_type, call


@pytest.mark.usefixtures("ascend_backend")
def test_deep_scope_prioritizes_local_expression_bounds():
    """An inner fact remains usable even when scanning all enclosing comparisons would exhaust the budget."""
    src = ir.Var("src", ir.TensorType([16, 64], DataType.FP32), _SPAN)
    n = ir.Var("n", ir.ScalarType(DataType.INDEX), _SPAN)

    def remainder(offset: int) -> ir.Expr:
        return ir.Sub(n, _const_idx(offset), DataType.INDEX, _SPAN)

    depth = 96
    stmts: list[ir.Stmt] = []
    for offset in (depth - 1, depth):
        rows = ir.Min(remainder(offset), _const_idx(16), DataType.INDEX, _SPAN)
        tile_type, load = _tile_load_call(src, rows)
        stmts.append(ir.AssignStmt(ir.Var(f"tile_{offset}", tile_type, _SPAN), load, _SPAN))
    for offset in reversed(range(depth)):
        condition = ir.Gt(remainder(offset), _const_idx(0), DataType.BOOL, _SPAN)
        body = ir.ControlFlowBody(stmts, [], _SPAN)
        stmts = [ir.IfStmt(condition, body, ir.ControlFlowBody([], [], _SPAN), [], _SPAN)]

    fn = ir.Function("kernel", [src, n], [], ir.SeqStmts(stmts, _SPAN), _SPAN, type=ir.FunctionType.AIV)
    program = ir.Program([fn], "NestedConditions", _SPAN)
    pto = codegen.PTOCodegen().generate(program, emit_tile_addr=False, emit_source_loc=False)
    assert pto.count("pto.tload") == 2
    assert pto.count("scf.if") == depth + 1  # Only n - depth may be zero.


@pytest.mark.usefixtures("ascend_backend")
@pytest.mark.parametrize("guarded_first", [True, False])
def test_shared_call_node_requires_proof_at_every_site(guarded_first):
    """A shared Call node reused in guarded and unguarded sites must keep guards at both."""
    src = ir.Var("src", ir.TensorType([16, 64], DataType.FP32), _SPAN)
    rows = ir.Var("rows", ir.ScalarType(DataType.INDEX), _SPAN)
    tile_type, shared_load = _tile_load_call(src, rows)
    guarded_stmt = ir.IfStmt(
        ir.Gt(rows, _const_idx(0), DataType.BOOL, _SPAN),
        ir.ControlFlowBody(
            [ir.AssignStmt(ir.Var("tile_guarded", tile_type, _SPAN), shared_load, _SPAN)], [], _SPAN
        ),
        ir.ControlFlowBody([], [], _SPAN),
        [],
        _SPAN,
    )
    unguarded_stmt = ir.AssignStmt(ir.Var("tile_unguarded", tile_type, _SPAN), shared_load, _SPAN)
    stmts: list[ir.Stmt] = [guarded_stmt, unguarded_stmt] if guarded_first else [unguarded_stmt, guarded_stmt]
    fn = ir.Function("kernel", [src, rows], [], ir.SeqStmts(stmts, _SPAN), _SPAN, type=ir.FunctionType.AIV)
    program = ir.Program([fn], "SharedCallMixed", _SPAN)
    pto = codegen.PTOCodegen().generate(program, emit_tile_addr=False, emit_source_loc=False)
    assert pto.count("pto.tload") == 2
    assert pto.count("scf.if") == 3, pto


@pytest.mark.usefixtures("ascend_backend")
def test_shared_call_node_proven_at_every_site_elides_both_guards():
    """When every occurrence of a shared Call node is proven non-empty, both inner guards elide."""
    src = ir.Var("src", ir.TensorType([16, 64], DataType.FP32), _SPAN)
    rows = ir.Var("rows", ir.ScalarType(DataType.INDEX), _SPAN)
    tile_type, shared_load = _tile_load_call(src, rows)
    cond = ir.Gt(rows, _const_idx(0), DataType.BOOL, _SPAN)
    stmts: list[ir.Stmt] = [
        ir.IfStmt(
            cond,
            ir.ControlFlowBody(
                [ir.AssignStmt(ir.Var("tile_a", tile_type, _SPAN), shared_load, _SPAN)], [], _SPAN
            ),
            ir.ControlFlowBody([], [], _SPAN),
            [],
            _SPAN,
        ),
        ir.IfStmt(
            cond,
            ir.ControlFlowBody(
                [ir.AssignStmt(ir.Var("tile_b", tile_type, _SPAN), shared_load, _SPAN)], [], _SPAN
            ),
            ir.ControlFlowBody([], [], _SPAN),
            [],
            _SPAN,
        ),
    ]
    fn = ir.Function("kernel", [src, rows], [], ir.SeqStmts(stmts, _SPAN), _SPAN, type=ir.FunctionType.AIV)
    program = ir.Program([fn], "SharedCallAllGuarded", _SPAN)
    pto = codegen.PTOCodegen().generate(program, emit_tile_addr=False, emit_source_loc=False)
    assert pto.count("pto.tload") == 2
    assert pto.count("scf.if") == 2, pto


@pytest.mark.usefixtures("ascend_backend")
@pytest.mark.parametrize(
    ("case", "expected_ifs"),
    [
        ("branch_rows", 2),
        ("loop_stop", 1),
        ("cond_then_reassign", 2),
        ("expr_bound_reassign", 2),
    ],
)
def test_reassigned_scalar_in_branch_or_loop_keeps_guard(case, expected_ifs):
    """Non-SSA reassignments of signed scalars must invalidate branch, loop, and expr proofs."""
    src = ir.Var("src", ir.TensorType([16, 64], DataType.FP32), _SPAN)
    zero = _const_idx(0)
    stmts: list[ir.Stmt]
    params: list[ir.Var]
    if case == "branch_rows":
        rows = ir.Var("rows", ir.ScalarType(DataType.INDEX), _SPAN)
        params = [src, rows]
        tile_type, load_call = _tile_load_call(src, rows)
        stmts = [
            ir.IfStmt(
                ir.Gt(rows, zero, DataType.BOOL, _SPAN),
                ir.ControlFlowBody(
                    [
                        ir.AssignStmt(rows, zero, _SPAN),
                        ir.AssignStmt(ir.Var("tile", tile_type, _SPAN), load_call, _SPAN),
                    ],
                    [],
                    _SPAN,
                ),
                ir.ControlFlowBody([], [], _SPAN),
                [],
                _SPAN,
            )
        ]
    elif case == "loop_stop":
        n = ir.Var("n", ir.ScalarType(DataType.INDEX), _SPAN)
        idx = ir.Var("i", ir.ScalarType(DataType.INDEX), _SPAN)
        rem = ir.Var("rem", ir.ScalarType(DataType.INDEX), _SPAN)
        params = [src, n]
        tile_type, load_call = _tile_load_call(src, rem)
        body = ir.ControlFlowBody(
            [
                ir.AssignStmt(n, zero, _SPAN),
                ir.AssignStmt(rem, ir.Sub(n, idx, DataType.INDEX, _SPAN), _SPAN),
                ir.AssignStmt(ir.Var("tile", tile_type, _SPAN), load_call, _SPAN),
            ],
            [],
            _SPAN,
        )
        stmts = [ir.ForStmt(idx, zero, n, _const_idx(1), [], body, [], _SPAN)]
    elif case == "cond_then_reassign":
        rows = ir.Var("rows", ir.ScalarType(DataType.INDEX), _SPAN)
        cond = ir.Var("cond", ir.ScalarType(DataType.BOOL), _SPAN)
        params = [src, rows]
        tile_type, load_call = _tile_load_call(src, rows)
        stmts = [
            ir.AssignStmt(cond, ir.Gt(rows, zero, DataType.BOOL, _SPAN), _SPAN),
            ir.AssignStmt(rows, zero, _SPAN),
            ir.IfStmt(
                cond,
                ir.ControlFlowBody(
                    [ir.AssignStmt(ir.Var("tile", tile_type, _SPAN), load_call, _SPAN)], [], _SPAN
                ),
                ir.ControlFlowBody([], [], _SPAN),
                [],
                _SPAN,
            ),
        ]
    else:
        rows = ir.Var("rows", ir.ScalarType(DataType.INDEX), _SPAN)
        clamped = ir.Min(rows, _const_idx(8), DataType.INDEX, _SPAN)
        params = [src, rows]
        tile_type, load_call = _tile_load_call(src, clamped)
        stmts = [
            ir.IfStmt(
                ir.Gt(clamped, zero, DataType.BOOL, _SPAN),
                ir.ControlFlowBody(
                    [
                        ir.AssignStmt(rows, zero, _SPAN),
                        ir.AssignStmt(ir.Var("tile", tile_type, _SPAN), load_call, _SPAN),
                    ],
                    [],
                    _SPAN,
                ),
                ir.ControlFlowBody([], [], _SPAN),
                [],
                _SPAN,
            )
        ]
    fn = ir.Function("kernel", params, [], ir.SeqStmts(stmts, _SPAN), _SPAN, type=ir.FunctionType.AIV)
    program = ir.Program([fn], f"ReassignedScalar_{case}", _SPAN)
    pto = codegen.PTOCodegen().generate(program, emit_tile_addr=False, emit_source_loc=False)
    assert "pto.tload" in pto
    assert pto.count("scf.if") == expected_ifs, pto


@pytest.mark.usefixtures("ascend_backend")
@pytest.mark.parametrize("extent_kind", ["min", "sub"])
@pytest.mark.parametrize("enable_buffer_ir", [False, True])
def test_inline_dynamic_valid_extent_keeps_single_guard_per_access(enable_buffer_ir, extent_kind):
    """Inline valid_shape expressions keep one guard per access in Buffer IR (2, not 4)."""
    if extent_kind == "min":

        @pl.program
        class UnguardedInlineMin:
            @pl.function(type=pl.FunctionType.AIV)
            def kernel(
                self,
                src: pl.Tensor[[16, 64], pl.FP32],
                batch: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ):
                x = pl.tile.load(
                    src, [0, 0], [16, 64], valid_shape=[pl.min(batch, 16), 64], target_memory=pl.Mem.Vec
                )
                pl.tile.store(x, [0, 0], out)

        program = UnguardedInlineMin
    else:

        @pl.program
        class UnguardedInlineSub:
            @pl.function(type=pl.FunctionType.AIV)
            def kernel(
                self,
                src: pl.Tensor[[16, 64], pl.FP32],
                n: pl.Scalar[pl.INDEX],
                k: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
            ):
                x = pl.tile.load(src, [0, 0], [16, 64], valid_shape=[n - k, 64], target_memory=pl.Mem.Vec)
                pl.tile.store(x, [0, 0], out)

        program = UnguardedInlineSub

    pto = _lower_and_codegen(program, enable_buffer_ir=enable_buffer_ir)
    assert "pto.tload" in pto and "pto.tstore" in pto
    assert pto.count("scf.if") == 2, pto


@pytest.mark.usefixtures("ascend_backend")
@pytest.mark.parametrize("enable_buffer_ir", [False, True])
def test_branch_guarded_inline_extent_elides_inner_guard(enable_buffer_ir):
    """Guarding `n - k > 0` proves inline `min(n - k, 16)` positive without inner scf.if."""

    @pl.program
    class GuardedInlineMin:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(
            self,
            src: pl.Tensor[[16, 64], pl.FP32],
            n: pl.Scalar[pl.INDEX],
            k: pl.Scalar[pl.INDEX],
            out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
        ):
            if (n - k) > 0:
                x = pl.tile.load(
                    src, [0, 0], [16, 64], valid_shape=[pl.min(n - k, 16), 64], target_memory=pl.Mem.Vec
                )
                pl.tile.store(x, [0, 0], out)

    pto = _lower_and_codegen(GuardedInlineMin, enable_buffer_ir=enable_buffer_ir)
    assert "pto.tload" in pto and "pto.tstore" in pto
    assert pto.count("scf.if") == 1, pto


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
