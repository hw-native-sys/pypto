# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""PR 2 (C02c) acceptance tests for unified Tile FIFO and reservation allocation."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

import pypto.language as pl
import pytest
from pypto import backend, codegen, ir, passes
from pypto.backend import BackendType
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.language.diagnostics import ParserError
from pypto.language.parser.text_parser import parse_program

_TILE_ALLOC = ir.get_op("tile.alloc").name
_RESERVE_BUFFER = ir.get_op("system.reserve_buffer").name
_IMPORT_PEER_BUFFER = ir.get_op("system.import_peer_buffer").name
_AIC_INIT_PIPE = ir.get_op("system.aic_initialize_pipe").name
_AIV_INIT_PIPE = ir.get_op("system.aiv_initialize_pipe").name
_BUFFER_PEER_RESERVE = ir.get_op("buffer.peer_reserve").name
_BUFFER_PEER_RESERVE_ADDR = ir.get_op("buffer.peer_reserve_addr").name


def _walk_stmts(stmt: ir.Stmt):
    for child in ir.flatten_to_stmts(stmt):
        yield child
        if isinstance(child, ir.ForStmt):
            yield from _walk_stmts(child.body.stmts)
        elif isinstance(child, ir.IfStmt):
            yield from _walk_stmts(child.then_body.stmts)
            if child.has_else():
                yield from _walk_stmts(child.else_body.stmts)


def _const_int(expr: ir.Expr) -> int:
    assert isinstance(expr, ir.ConstInt), f"expected ConstInt, got {type(expr).__name__}"
    return int(expr.value)


def _alloc_calls(func: ir.Function) -> list[tuple[ir.Var, ir.Call]]:
    result: list[tuple[ir.Var, ir.Call]] = []
    for stmt in _walk_stmts(func.body):
        if (
            isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == _TILE_ALLOC
        ):
            result.append((stmt.var, stmt.value))
    return result


def _assert_no_legacy_reserve_ops(program: ir.Program) -> None:
    for func in program.functions.values():
        if not ir.is_incore_type(func.func_type):
            continue
        for stmt in _walk_stmts(func.body):
            call = (
                stmt.value
                if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
                else stmt.expr
                if isinstance(stmt, ir.EvalStmt) and isinstance(stmt.expr, ir.Call)
                else None
            )
            if call is not None:
                assert call.op.name not in (_RESERVE_BUFFER, _IMPORT_PEER_BUFFER), (
                    f"Residual legacy op {call.op.name} in {func.name}:\n{program.as_python()}"
                )


def _run_to_pass(
    program: ir.Program,
    last_pass: str | None = None,
    *,
    planner: passes.MemoryPlanner = passes.MemoryPlanner.PYPTO,
    enable_buffer_ir: bool = False,
) -> ir.Program:
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=enable_buffer_ir):
        manager = PassManager(OptimizationStrategy.Default)
        stop = manager.pass_names.index(last_pass) + 1 if last_pass is not None else len(manager.passes)
        pipeline = passes.PassPipeline()
        for pass_obj in manager.passes[:stop]:
            pipeline.add_pass(pass_obj)
        return pipeline.run(program)


def _generate_pto(
    program: ir.Program,
    *,
    planner: passes.MemoryPlanner = passes.MemoryPlanner.PYPTO,
    enable_buffer_ir: bool = False,
) -> tuple[ir.Program, str]:
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=enable_buffer_ir):
        lowered = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
        core_funcs = [f for f in lowered.functions.values() if ir.is_incore_type(f.func_type)]
        generated = codegen.PTOCodegen().generate(
            ir.Program(core_funcs, "TileFifo", lowered.span),
            emit_tile_addr=planner != passes.MemoryPlanner.PTOAS,
        )
    pto_text = generated if isinstance(generated, str) else "\n".join(generated.values())
    return lowered, pto_text


def _assemble_pto(mlir: str, tmp_path: Path, arch: str = "a5", level: str = "level3") -> None:
    compiler = find_ptoas_binary()
    if not compiler:
        pytest.skip("real PTOAS compiler is not installed")
    src = tmp_path / "kernel.pto"
    out = tmp_path / "kernel.cpp"
    src.write_text(mlir)
    proc = subprocess.run(
        [compiler, f"--pto-arch={arch}", f"--pto-level={level}", str(src), "-o", str(out)],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert out.stat().st_size > 0


def _fifo_ring_signatures(
    program: ir.Program,
) -> dict[tuple[ir.FunctionType, int, int, bool], dict[str, Any]]:
    """Summarize each FIFO tile.alloc bound to an initialize_pipe call.

    Keyed by ``(func_type, pipe_id, dir_idx, is_remote)`` so new omitted-buffer,
    legacy reserve/import, and automatic pipe setups can be compared structurally
    regardless of local variable names or shared_id spellings.
    """
    summary: dict[tuple[ir.FunctionType, int, int, bool], dict[str, Any]] = {}
    for func in program.functions.values():
        if not ir.is_incore_type(func.func_type):
            continue
        alloc_by_var = {var: call for var, call in _alloc_calls(func)}
        for stmt in _walk_stmts(func.body):
            if not (isinstance(stmt, ir.EvalStmt) and isinstance(stmt.expr, ir.Call)):
                continue
            call = stmt.expr
            if call.op.name not in (_AIC_INIT_PIPE, _AIV_INIT_PIPE):
                continue
            dir_mask = int(call.kwargs.get("dir_mask", 0))
            pipe_id = int(call.kwargs.get("id", 0))
            for dir_idx, bit in ((0, 1), (1, 2)):
                if (dir_mask & bit) == 0:
                    continue
                buf_var = call.args[dir_idx]
                assert isinstance(buf_var, ir.Var) and buf_var in alloc_by_var
                alloc = alloc_by_var[buf_var]
                is_remote = bool(alloc.kwargs.get("is_remote", False))
                summary[(func.func_type, pipe_id, dir_idx, is_remote)] = {
                    "space": _const_int(alloc.args[0]),
                    "size": _const_int(alloc.args[1]),
                    "pinned": bool(alloc.kwargs.get("pinned", False)),
                    "shared_id": alloc.kwargs.get("shared_id"),
                    "peer_func": alloc.kwargs.get("peer_func"),
                    "slot_size": int(call.kwargs["slot_size"]),
                    "slot_num": int(call.kwargs.get("slot_num", 8)),
                }
    return summary


# ---------------------------------------------------------------------------
# 1. Canonical KV FIFO IR & 3-way equivalence (omitted vs legacy vs automatic)
# ---------------------------------------------------------------------------


def test_fifo_handle_alias_chain_roundtrips():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def vec(self):
            ring = pl.reserve_buffer(name="ring", size=2048)
            first = ring
            second = first
            pl.aiv_initialize_pipe(second, None, dir_mask=1, slot_size=1024, slot_num=2)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def vec(self):
            ring: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 2048, pinned=True, shared_id="ring")
            first: pl.Ptr = ring
            second: pl.Ptr = first
            pl.aiv_initialize_pipe(second, pl.const(0, pl.INT32), dir_mask=1, slot_size=1024, slot_num=2)

    After = passes.expand_mixed_kernel()(Before)
    ir.assert_structural_equal(After, Expected)
    ir.assert_structural_equal(After, parse_program(After.as_python()))


def test_canonical_dspark_kv_fifo_before_expected_and_roundtrip():
    """Handoff §2 KV FIFO (id=1, 3 slots * 65536 B = 196608 B Mat) lowers to canonical tile.alloc."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def dspark_cube(self, x: pl.Tensor[[64, 512], pl.BF16], out: pl.Out[pl.Tensor[[64, 512], pl.FP32]]):
            pl.system.aic_initialize_pipe(None, None, dir_mask=2, slot_size=65536, slot_num=3, id=1)
            kv: pl.Tile[[64, 512], pl.BF16, pl.Mem.Mat] = pl.tile.tpop_from_aiv(split=0, id=1)
            lhs = pl.tile.move(pl.tile.slice(kv, [16, 16], [0, 0]), target_memory=pl.Mem.Left)
            rhs = pl.tile.move(pl.tile.slice(kv, [16, 16], [0, 0]), target_memory=pl.Mem.Right)
            acc = pl.tile.matmul(lhs, rhs)
            pl.system.tfree_to_aiv(kv, id=1)
            pl.tile.store(acc, [0, 0], out)

        @pl.function(type=pl.FunctionType.AIV)
        def dspark_vector(self, x: pl.Tensor[[64, 512], pl.BF16]):
            pl.system.aiv_initialize_pipe(None, None, dir_mask=2, slot_size=65536, slot_num=3, id=1)
            tile: pl.Tile[
                [64, 512],
                pl.BF16,
                pl.Mem.Vec,
                pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
            ] = pl.tile.load(x, [0, 0], [64, 512], target_memory=pl.Mem.Vec)
            pl.tile.tpush_to_aic(tile, split=0, id=1)

        @pl.function(type=pl.FunctionType.Group)
        def dspark_group(self, x: pl.Tensor[[64, 512], pl.BF16], out: pl.Out[pl.Tensor[[64, 512], pl.FP32]]):
            self.dspark_cube(x, out)
            self.dspark_vector(x)

    @pl.program
    class ExpectedExpanded:
        @pl.function(type=pl.FunctionType.AIC)
        def dspark_cube(self, x: pl.Tensor[[64, 512], pl.BF16], out: pl.Out[pl.Tensor[[64, 512], pl.FP32]]):
            kv_ring: pl.Ptr = pl.tile.alloc(
                pl.Mem.Mat, 196608, pinned=True, shared_id="dspark_group::pipe_1_v2c"
            )
            pl.system.aic_initialize_pipe(
                pl.const(0, pl.INT32), kv_ring, dir_mask=2, slot_size=65536, slot_num=3, id=1
            )
            kv: pl.Tile[[64, 512], pl.BF16, pl.Mem.Mat] = pl.tile.tpop_from_aiv(split=0, id=1)
            lhs = pl.tile.move(pl.tile.slice(kv, [16, 16], [0, 0]), target_memory=pl.Mem.Left)
            rhs = pl.tile.move(pl.tile.slice(kv, [16, 16], [0, 0]), target_memory=pl.Mem.Right)
            acc = pl.tile.matmul(lhs, rhs)
            pl.system.tfree_to_aiv(kv, id=1)
            pl.tile.store(acc, [0, 0], out)

        @pl.function(type=pl.FunctionType.AIV)
        def dspark_vector(self, x: pl.Tensor[[64, 512], pl.BF16], out: pl.Out[pl.Tensor[[64, 512], pl.FP32]]):
            kv_ring_peer: pl.Ptr = pl.tile.alloc(
                pl.Mem.Mat,
                196608,
                pinned=True,
                shared_id="dspark_group::pipe_1_v2c",
                is_remote=True,
                peer_func="dspark_cube",
            )
            pl.system.aiv_initialize_pipe(
                pl.const(0, pl.INT32), kv_ring_peer, dir_mask=2, slot_size=65536, slot_num=3, id=1
            )
            tile: pl.Tile[
                [64, 512],
                pl.BF16,
                pl.Mem.Vec,
                pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
            ] = pl.tile.load(x, [0, 0], [64, 512], target_memory=pl.Mem.Vec)
            pl.tile.tpush_to_aic(tile, split=0, id=1)

        @pl.function(type=pl.FunctionType.Group)
        def dspark_group(self, x: pl.Tensor[[64, 512], pl.BF16], out: pl.Out[pl.Tensor[[64, 512], pl.FP32]]):
            self.dspark_cube(x, out)
            self.dspark_vector(x, out)

    expanded = passes.expand_mixed_kernel()(passes.infer_tile_memory_space()(Before))
    _assert_no_legacy_reserve_ops(expanded)
    ir.assert_structural_equal(expanded, ExpectedExpanded)
    # Print/parse round-trip before and after address allocation.
    ir.assert_structural_equal(expanded, parse_program(expanded.as_python()))

    allocated = _run_to_pass(Before, "AllocateMemoryAddr", planner=passes.MemoryPlanner.PYPTO)
    _assert_no_legacy_reserve_ops(allocated)
    ir.assert_structural_equal(allocated, parse_program(allocated.as_python()))

    cube = allocated.get_function("dspark_cube")
    vec = allocated.get_function("dspark_vector")
    assert cube is not None and vec is not None
    cube_fifo = [c for _, c in _alloc_calls(cube) if c.kwargs.get("shared_id") == "dspark_group::pipe_1_v2c"]
    vec_fifo = [c for _, c in _alloc_calls(vec) if c.kwargs.get("shared_id") == "dspark_group::pipe_1_v2c"]
    assert len(cube_fifo) == 1 and len(vec_fifo) == 1
    assert "addr" in cube_fifo[0].kwargs and int(cube_fifo[0].kwargs["addr"]) >= 0
    assert "addr" not in vec_fifo[0].kwargs


@pytest.mark.parametrize("direction", ["c2v", "v2c", "bidir"])
def test_three_way_equivalence_default_pipe_id(direction: str):
    """Omitted, legacy, and auto mixed-kernel FIFOs produce equivalent tile.alloc storage."""
    if direction == "c2v":
        auto_prog = parse_program("""
@pl.program
class AutoC2V:
    @pl.function(type=pl.FunctionType.InCore)
    def grp(
        self,
        a: pl.Tensor[[16, 16], pl.BF16],
        b: pl.Tensor[[16, 16], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        am = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        bm = pl.load(b, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        acc = pl.matmul(pl.move(am, target_memory=pl.Mem.Left), pl.move(bm, target_memory=pl.Mem.Right))
        v = pl.move(
            acc, target_memory=pl.Mem.Vec, blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.none_box
        )
        pl.store(pl.add(v, v), [0, 0], out)
""")
        omitted_prog = parse_program("""
@pl.program
class OmittedC2V:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self, a: pl.Tensor[[16, 16], pl.BF16], b: pl.Tensor[[16, 16], pl.BF16]):
        pl.system.aic_initialize_pipe(dir_mask=1, slot_size=1024, slot_num=2, id=0)
        am = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        bm = pl.load(b, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        acc = pl.matmul(pl.move(am, target_memory=pl.Mem.Left), pl.move(bm, target_memory=pl.Mem.Right))
        pl.tile.tpush_to_aiv(acc, split=0, id=0)

    @pl.function(type=pl.FunctionType.AIV)
    def vec(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        pl.system.aiv_initialize_pipe(dir_mask=1, slot_size=1024, slot_num=2, id=0)
        v: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec, pl.TileView()] = pl.tile.tpop_from_aic(split=0, id=0)
        pl.store(pl.add(v, v), [0, 0], out)
        pl.system.tfree_to_aic(v, id=0)

    @pl.function(type=pl.FunctionType.Group)
    def grp(
        self,
        a: pl.Tensor[[16, 16], pl.BF16],
        b: pl.Tensor[[16, 16], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        self.cube(a, b)
        self.vec(out)
""")
        legacy_prog = parse_program("""
@pl.program
class LegacyC2V:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self, a: pl.Tensor[[16, 16], pl.BF16], b: pl.Tensor[[16, 16], pl.BF16]):
        peer = pl.system.import_peer_buffer(name="c2v_ring", peer_func="vec")
        pl.system.aic_initialize_pipe(peer, dir_mask=1, slot_size=1024, slot_num=2, id=0)
        am = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        bm = pl.load(b, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        acc = pl.matmul(pl.move(am, target_memory=pl.Mem.Left), pl.move(bm, target_memory=pl.Mem.Right))
        pl.tile.tpush_to_aiv(acc, split=0, id=0)

    @pl.function(type=pl.FunctionType.AIV)
    def vec(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        ring = pl.system.reserve_buffer(name="c2v_ring", size=2048)
        pl.system.aiv_initialize_pipe(ring, dir_mask=1, slot_size=1024, slot_num=2, id=0)
        v: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec, pl.TileView()] = pl.tile.tpop_from_aic(split=0, id=0)
        pl.store(pl.add(v, v), [0, 0], out)
        pl.system.tfree_to_aic(v, id=0)

    @pl.function(type=pl.FunctionType.Group)
    def grp(
        self,
        a: pl.Tensor[[16, 16], pl.BF16],
        b: pl.Tensor[[16, 16], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        self.cube(a, b)
        self.vec(out)
""")
    elif direction == "v2c":
        auto_prog = parse_program("""
@pl.program
class AutoV2C:
    @pl.function(type=pl.FunctionType.InCore)
    def grp(
        self,
        a: pl.Tensor[[16, 16], pl.BF16],
        b: pl.Tensor[[16, 16], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        a0 = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
        av = pl.add(a0, pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Vec))
        am = pl.move(av, target_memory=pl.Mem.Mat)
        bm = pl.load(b, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        acc = pl.matmul(pl.move(am, target_memory=pl.Mem.Left), pl.move(bm, target_memory=pl.Mem.Right))
        pl.store(acc, [0, 0], out)
""")
        omitted_prog = parse_program("""
@pl.program
class OmittedV2C:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self, b: pl.Tensor[[16, 16], pl.BF16], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        pl.system.aic_initialize_pipe(dir_mask=2, slot_size=512, slot_num=2, id=0)
        am: pl.Tile[[16, 16], pl.BF16, pl.Mem.Mat] = pl.tile.tpop_from_aiv(split=0, id=0)
        bm = pl.load(b, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        acc = pl.matmul(pl.move(am, target_memory=pl.Mem.Left), pl.move(bm, target_memory=pl.Mem.Right))
        pl.system.tfree_to_aiv(am, id=0)
        pl.store(acc, [0, 0], out)

    @pl.function(type=pl.FunctionType.AIV)
    def vec(self, a: pl.Tensor[[16, 16], pl.BF16]):
        pl.system.aiv_initialize_pipe(dir_mask=2, slot_size=512, slot_num=2, id=0)
        a0 = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
        av = pl.add(a0, pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Vec))
        pl.tile.tpush_to_aic(av, split=0, id=0)

    @pl.function(type=pl.FunctionType.Group)
    def grp(
        self,
        a: pl.Tensor[[16, 16], pl.BF16],
        b: pl.Tensor[[16, 16], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        self.cube(b, out)
        self.vec(a)
""")
        legacy_prog = parse_program("""
@pl.program
class LegacyV2C:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self, b: pl.Tensor[[16, 16], pl.BF16], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        ring = pl.system.reserve_buffer(name="v2c_ring", size=1024)
        pl.system.aic_initialize_pipe(v2c_consumer_buf=ring, dir_mask=2, slot_size=512, slot_num=2, id=0)
        am: pl.Tile[[16, 16], pl.BF16, pl.Mem.Mat] = pl.tile.tpop_from_aiv(split=0, id=0)
        bm = pl.load(b, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        acc = pl.matmul(pl.move(am, target_memory=pl.Mem.Left), pl.move(bm, target_memory=pl.Mem.Right))
        pl.system.tfree_to_aiv(am, id=0)
        pl.store(acc, [0, 0], out)

    @pl.function(type=pl.FunctionType.AIV)
    def vec(self, a: pl.Tensor[[16, 16], pl.BF16]):
        peer = pl.system.import_peer_buffer(name="v2c_ring", peer_func="cube")
        pl.system.aiv_initialize_pipe(v2c_consumer_buf=peer, dir_mask=2, slot_size=512, slot_num=2, id=0)
        a0 = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
        av = pl.add(a0, pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Vec))
        pl.tile.tpush_to_aic(av, split=0, id=0)

    @pl.function(type=pl.FunctionType.Group)
    def grp(
        self,
        a: pl.Tensor[[16, 16], pl.BF16],
        b: pl.Tensor[[16, 16], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        self.cube(b, out)
        self.vec(a)
""")
    else:
        auto_prog = parse_program("""
@pl.program
class AutoBidir:
    @pl.function(type=pl.FunctionType.InCore)
    def grp(
        self,
        a: pl.Tensor[[16, 16], pl.BF16],
        b: pl.Tensor[[16, 16], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        a0 = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
        av = pl.add(a0, pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Vec))
        am = pl.move(av, target_memory=pl.Mem.Mat)
        bm = pl.load(b, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        acc = pl.matmul(pl.move(am, target_memory=pl.Mem.Left), pl.move(bm, target_memory=pl.Mem.Right))
        v = pl.move(
            acc, target_memory=pl.Mem.Vec, blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.none_box
        )
        pl.store(pl.add(v, v), [0, 0], out)
""")
        omitted_prog = parse_program("""
@pl.program
class OmittedBidir:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self, b: pl.Tensor[[16, 16], pl.BF16]):
        pl.system.aic_initialize_pipe(dir_mask=3, slot_size=1024, slot_num=2, id=0)
        am: pl.Tile[[16, 16], pl.BF16, pl.Mem.Mat] = pl.tile.tpop_from_aiv(split=0, id=0)
        bm = pl.load(b, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        acc = pl.matmul(pl.move(am, target_memory=pl.Mem.Left), pl.move(bm, target_memory=pl.Mem.Right))
        pl.system.tfree_to_aiv(am, id=0)
        pl.tile.tpush_to_aiv(acc, split=0, id=0)

    @pl.function(type=pl.FunctionType.AIV)
    def vec(self, a: pl.Tensor[[16, 16], pl.BF16], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        pl.system.aiv_initialize_pipe(dir_mask=3, slot_size=1024, slot_num=2, id=0)
        a0 = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
        av = pl.add(a0, pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Vec))
        pl.tile.tpush_to_aic(av, split=0, id=0)
        v: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec, pl.TileView()] = pl.tile.tpop_from_aic(split=0, id=0)
        pl.store(pl.add(v, v), [0, 0], out)
        pl.system.tfree_to_aic(v, id=0)

    @pl.function(type=pl.FunctionType.Group)
    def grp(
        self,
        a: pl.Tensor[[16, 16], pl.BF16],
        b: pl.Tensor[[16, 16], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        self.cube(b)
        self.vec(a, out)
""")
        legacy_prog = parse_program("""
@pl.program
class LegacyBidir:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self, b: pl.Tensor[[16, 16], pl.BF16]):
        v2c = pl.system.reserve_buffer(name="v2c_ring", size=2048)
        c2v_peer = pl.system.import_peer_buffer(name="c2v_ring", peer_func="vec")
        pl.system.aic_initialize_pipe(c2v_peer, v2c, dir_mask=3, slot_size=1024, slot_num=2, id=0)
        am: pl.Tile[[16, 16], pl.BF16, pl.Mem.Mat] = pl.tile.tpop_from_aiv(split=0, id=0)
        bm = pl.load(b, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        acc = pl.matmul(pl.move(am, target_memory=pl.Mem.Left), pl.move(bm, target_memory=pl.Mem.Right))
        pl.system.tfree_to_aiv(am, id=0)
        pl.tile.tpush_to_aiv(acc, split=0, id=0)

    @pl.function(type=pl.FunctionType.AIV)
    def vec(self, a: pl.Tensor[[16, 16], pl.BF16], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        c2v = pl.system.reserve_buffer(name="c2v_ring", size=2048)
        v2c_peer = pl.system.import_peer_buffer(name="v2c_ring", peer_func="cube")
        pl.system.aiv_initialize_pipe(c2v, v2c_peer, dir_mask=3, slot_size=1024, slot_num=2, id=0)
        a0 = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
        av = pl.add(a0, pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Vec))
        pl.tile.tpush_to_aic(av, split=0, id=0)
        v: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec, pl.TileView()] = pl.tile.tpop_from_aic(split=0, id=0)
        pl.store(pl.add(v, v), [0, 0], out)
        pl.system.tfree_to_aic(v, id=0)

    @pl.function(type=pl.FunctionType.Group)
    def grp(
        self,
        a: pl.Tensor[[16, 16], pl.BF16],
        b: pl.Tensor[[16, 16], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        self.cube(b)
        self.vec(a, out)
""")

    sigs = []
    for prog in (auto_prog, omitted_prog, legacy_prog):
        after_init = _run_to_pass(prog, "InitMemRef")
        _assert_no_legacy_reserve_ops(after_init)
        ir.assert_structural_equal(after_init, parse_program(after_init.as_python()))
        sig = _fifo_ring_signatures(after_init)
        # Verify owner/peer agree on shared_id within each compilation.
        for (ftype, pipe_id, dir_idx, is_remote), info in sig.items():
            if not is_remote:
                peer_ftype = ir.FunctionType.AIV if ftype == ir.FunctionType.AIC else ir.FunctionType.AIC
                peer_info = sig[(peer_ftype, pipe_id, dir_idx, True)]
                assert info["shared_id"] == peer_info["shared_id"]
                assert info["space"] == peer_info["space"]
                assert info["size"] == peer_info["size"]
                assert peer_info["peer_func"] is not None
        stripped = {
            key: {k: v for k, v in val.items() if k not in ("shared_id", "peer_func")}
            for key, val in sig.items()
        }
        sigs.append(stripped)

    assert sigs[0] == sigs[1] == sigs[2]


def test_manual_multi_id_and_a2a3_local_slot_num():
    """Multi-ID hand-written FIFOs on A5 and local_slot_num sizing on A2/A3 normalize uniformly."""
    multi_id_prog = parse_program("""
@pl.program
class MultiID:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self, b: pl.Tensor[[16, 16], pl.BF16]):
        pl.system.aic_initialize_pipe(dir_mask=1, slot_size=1024, slot_num=2, id=0)
        pl.system.aic_initialize_pipe(dir_mask=2, slot_size=512, slot_num=3, id=1)
        am: pl.Tile[[16, 16], pl.BF16, pl.Mem.Mat] = pl.tile.tpop_from_aiv(split=0, id=1)
        bm = pl.load(b, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        acc = pl.matmul(pl.move(am, target_memory=pl.Mem.Left), pl.move(bm, target_memory=pl.Mem.Right))
        pl.system.tfree_to_aiv(am, id=1)
        pl.tile.tpush_to_aiv(acc, split=0, id=0)

    @pl.function(type=pl.FunctionType.AIV)
    def vec(self, a: pl.Tensor[[16, 16], pl.BF16], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        pl.system.aiv_initialize_pipe(dir_mask=1, slot_size=1024, slot_num=2, id=0)
        pl.system.aiv_initialize_pipe(dir_mask=2, slot_size=512, slot_num=3, id=1)
        av = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
        pl.tile.tpush_to_aic(av, split=0, id=1)
        v: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec, pl.TileView()] = pl.tile.tpop_from_aic(split=0, id=0)
        pl.store(v, [0, 0], out)
        pl.system.tfree_to_aic(v, id=0)

    @pl.function(type=pl.FunctionType.Group)
    def grp(
        self,
        a: pl.Tensor[[16, 16], pl.BF16],
        b: pl.Tensor[[16, 16], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        self.cube(b)
        self.vec(a, out)
""")
    after = _run_to_pass(multi_id_prog, "AllocateMemoryAddr")
    _assert_no_legacy_reserve_ops(after)
    sig = _fifo_ring_signatures(after)
    assert sig[(ir.FunctionType.AIV, 0, 0, False)]["size"] == 2048
    assert sig[(ir.FunctionType.AIC, 1, 1, False)]["size"] == 1536

    # A2/A3 local_slot_num sizes local tile.alloc to slot_size * local_slot_num (not slot_num).
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    try:
        a2a3_omitted = parse_program("""
@pl.program
class A2A3LocalDepth:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self, a: pl.Tensor[[16, 16], pl.BF16], b: pl.Tensor[[16, 16], pl.BF16]):
        pl.system.aic_initialize_pipe(dir_mask=1, slot_size=1024, slot_num=4, local_slot_num=2, id=0)
        am = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        bm = pl.load(b, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        acc = pl.matmul(pl.move(am, target_memory=pl.Mem.Left), pl.move(bm, target_memory=pl.Mem.Right))
        pl.tile.tpush_to_aiv(acc, split=0, id=0)

    @pl.function(type=pl.FunctionType.AIV)
    def vec(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        pl.system.aiv_initialize_pipe(dir_mask=1, slot_size=1024, slot_num=4, local_slot_num=2, id=0)
        v: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tile.tpop_from_aic(split=0, id=0)
        pl.store(v, [0, 0], out)
        pl.system.tfree_to_aic(v, id=0)

    @pl.function(type=pl.FunctionType.Group)
    def grp(
        self,
        a: pl.Tensor[[16, 16], pl.BF16],
        b: pl.Tensor[[16, 16], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        self.cube(a, b)
        self.vec(out)
""")
        a2a3_after = _run_to_pass(a2a3_omitted, "AllocateMemoryAddr")
        _assert_no_legacy_reserve_ops(a2a3_after)
        a2a3_sig = _fifo_ring_signatures(a2a3_after)
        assert a2a3_sig[(ir.FunctionType.AIV, 0, 0, False)]["size"] == 2048
        assert a2a3_sig[(ir.FunctionType.AIV, 0, 0, False)]["slot_num"] == 4
    finally:
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)


# ---------------------------------------------------------------------------
# 2. Mixed direct-shared MemRef + FIFO, two Groups reusing same pair, planners
# ---------------------------------------------------------------------------


def _assert_two_group_fifo_bindings(program: ir.Program) -> None:
    """Follow each Group's calls and check the peer against that Group's actual owner."""
    groups = [f for f in program.functions.values() if f.func_type == ir.FunctionType.Group]
    assert len(groups) == 2
    shared_ids = set()
    for group in groups:
        callees = [
            program.get_function(stmt.expr.op.name)
            for stmt in _walk_stmts(group.body)
            if isinstance(stmt, ir.EvalStmt)
            and isinstance(stmt.expr, ir.Call)
            and isinstance(stmt.expr.op, ir.GlobalVar)
        ]
        (cube,) = [f for f in callees if f and f.func_type == ir.FunctionType.AIC]
        (vec,) = [f for f in callees if f and f.func_type == ir.FunctionType.AIV]
        (owner,) = [c for _, c in _alloc_calls(vec) if "addr" in c.kwargs]
        (peer,) = [c for _, c in _alloc_calls(cube) if c.kwargs.get("is_remote") and "peer_func" in c.kwargs]
        assert peer.kwargs["peer_func"] == vec.name
        assert peer.kwargs["shared_id"] == owner.kwargs["shared_id"]
        assert "addr" not in peer.kwargs
        shared_ids.add(owner.kwargs["shared_id"])
    assert len(shared_ids) == 2


def test_peer_scope_propagates_through_a_shared_group_member():
    """Only the first cube declares a MemRef. Both cubes import the same vector's FIFO."""
    before = parse_program("""
@pl.program
class SharedMember:
    @pl.function(type=pl.FunctionType.AIC)
    def first(self):
        local = pl.MemRef(pl.Mem.Mat)
        peer = pl.import_peer_buffer(name="fifo", peer_func="vec")
        pl.aic_initialize_pipe(peer, dir_mask=1, slot_size=1024, slot_num=2)

    @pl.function(type=pl.FunctionType.AIV)
    def vec(self):
        ring = pl.reserve_buffer(name="fifo", size=2048)
        pl.aiv_initialize_pipe(ring, dir_mask=1, slot_size=1024, slot_num=2)

    @pl.function(type=pl.FunctionType.AIC)
    def second(self):
        peer = pl.import_peer_buffer(name="fifo", peer_func="vec")
        pl.aic_initialize_pipe(peer, dir_mask=1, slot_size=1024, slot_num=2)

    @pl.function(type=pl.FunctionType.Group)
    def grp1(self):
        self.first()
        self.vec()

    @pl.function(type=pl.FunctionType.Group)
    def grp2(self):
        self.second()
        self.vec()
""")
    _assert_two_group_fifo_bindings(_run_to_pass(before, "AllocateMemoryAddr"))


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("legacy_fifo", [False, True], ids=["omitted_fifo", "legacy_peer_func_sync"])
@pytest.mark.ptoas_compile
def test_mixed_memref_and_fifo_two_groups_reuse_same_pair(planner, legacy_fifo: bool, tmp_path: Path):
    """Two Groups reusing one (cube, vec) pair with MemRef + FIFO stay isolated across planners."""
    if legacy_fifo:
        cube_pipe = (
            '        c2v_peer = pl.system.import_peer_buffer(name="fifo_c2v", peer_func="vec")\n'
            "        pl.system.aic_initialize_pipe(c2v_peer, dir_mask=1, slot_size=1024, slot_num=2, id=0)"
        )
        vec_pipe = (
            '        c2v_ring = pl.system.reserve_buffer(name="fifo_c2v", size=2048)\n'
            "        pl.system.aiv_initialize_pipe(c2v_ring, dir_mask=1, slot_size=1024, slot_num=2, id=0)"
        )
    else:
        cube_pipe = "        pl.system.aic_initialize_pipe(dir_mask=1, slot_size=1024, slot_num=2, id=0)"
        vec_pipe = "        pl.system.aiv_initialize_pipe(dir_mask=1, slot_size=1024, slot_num=2, id=0)"

    program = parse_program(f"""
import pypto.language as pl

@pl.program
class MixedReuse:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(
        self,
        a: pl.Tensor[[16, 16], pl.BF16],
        b: pl.Tensor[[16, 16], pl.BF16],
        shared_l1: pl.MemRef,
    ):
{cube_pipe}
        l1_tile: pl.Tile[[16, 16], pl.BF16, shared_l1, pl.Mem.Mat] = pl.tile.create(
            [16, 16], pl.BF16, target_memory=pl.Mem.Mat
        )
        bm = pl.tile.load(b, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(
            pl.tile.move(l1_tile, target_memory=pl.Mem.Left),
            pl.tile.move(bm, target_memory=pl.Mem.Right),
        )
        pl.tile.tpush_to_aiv(acc, split=0, id=0)

    @pl.function(type=pl.FunctionType.AIV)
    def vec(
        self,
        a: pl.Tensor[[16, 16], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        shared_l1: pl.MemRef,
    ):
{vec_pipe}
        patch: pl.Tile[
            [16, 16],
            pl.BF16,
            pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
        ] = pl.tile.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
        l1_dst: pl.Tile[[16, 16], pl.BF16, shared_l1, pl.Mem.Mat] = pl.tile.create(
            [16, 16], pl.BF16, target_memory=pl.Mem.Mat
        )
        _w = pl.tile.assemble(l1_dst, patch, [0, 0])
        popped: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec, pl.TileView()] = pl.tile.tpop_from_aic(split=0, id=0)
        local = pl.tile.full([16, 16], dtype=pl.FP32, value=1.0)
        pl.tile.store(pl.tile.add(popped, local), [0, 0], out)
        pl.system.tfree_to_aic(popped, id=0)

    @pl.function(type=pl.FunctionType.Group)
    def grp1(
        self,
        a: pl.Tensor[[16, 16], pl.BF16],
        b: pl.Tensor[[16, 16], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        shared_l1 = pl.MemRef(pl.Mem.Mat)
        self.cube(a, b, shared_l1)
        self.vec(a, out, shared_l1)

    @pl.function(type=pl.FunctionType.Group)
    def grp2(
        self,
        a: pl.Tensor[[16, 16], pl.BF16],
        b: pl.Tensor[[16, 16], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        shared_l1 = pl.MemRef(pl.Mem.Mat)
        self.cube(a, b, shared_l1)
        self.vec(a, out, shared_l1)
""")

    lowered, pto = _generate_pto(program, planner=planner, enable_buffer_ir=False)
    _assert_no_legacy_reserve_ops(lowered)

    _assert_two_group_fifo_bindings(lowered)
    for f in lowered.functions.values():
        if f.func_type != ir.FunctionType.AIV:
            continue
        fifo_allocs = [c for _, c in _alloc_calls(f) if "addr" in c.kwargs]
        assert len(fifo_allocs) == 1
        fifo_addr = int(fifo_allocs[0].kwargs["addr"])
        fifo_size = _const_int(fifo_allocs[0].args[1])
        # Ordinary local Vec tiles must not overlap the FIFO ring.
        for stmt in _walk_stmts(f.body):
            if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.var.type, ir.TileType):
                tt = stmt.var.type
                if tt.memory_space == pl.Mem.Vec and tt.memref is not None:
                    off = tt.memref.byte_offset_
                    if isinstance(off, ir.ConstInt) and tt.memref.size_ > 0:
                        t_start, t_end = int(off.value), int(off.value) + int(tt.memref.size_)
                        assert t_end <= fifo_addr or fifo_addr + fifo_size <= t_start

    # Direct-shared MemRef emits NO pto.reserve_buffer; only the 2 FIFO rings emit pto.reserve_buffer.
    assert pto.count("pto.reserve_buffer") == 2
    assert pto.count("pto.import_reserved_buffer") == 2
    assert "shared_l1" not in pto
    _assemble_pto(pto, tmp_path)


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_fixed_base_hole_utilization_both_planners(planner):
    """Both PyPTO and DSA-RP pack movable tiles into [0, fixed_base) below a fixed high reservation."""
    # A5 Vec capacity is 245760 B. Fixed reservation sits at [200704, 245760) (45056 B at top).
    # Two 65536 B tiles (131072 B total) ONLY fit because [0, 200704) is utilized!
    program = parse_program("""
@pl.program
class HoleUtil:
    @pl.function(type=pl.FunctionType.AIV)
    def vec(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        b: pl.Tensor[[128, 128], pl.FP32],
        out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        _hi = pl.system.reserve_buffer(name="high_ring", size=45056, base=200704)
        ta = pl.tile.load(a, [0, 0], [128, 128], target_memory=pl.Mem.Vec)
        tb = pl.tile.load(b, [0, 0], [128, 128], target_memory=pl.Mem.Vec)
        tc = pl.tile.add(ta, tb)
        return pl.tile.store(tc, [0, 0], out)
""")
    allocated = _run_to_pass(program, "AllocateMemoryAddr", planner=planner)
    _assert_no_legacy_reserve_ops(allocated)
    vec = allocated.get_function("vec")
    assert vec is not None

    hi_allocs = [c for _, c in _alloc_calls(vec) if c.kwargs.get("shared_id") == "high_ring"]
    assert len(hi_allocs) == 1
    assert hi_allocs[0].kwargs["fixed_base"] == 200704
    assert hi_allocs[0].kwargs["addr"] == 200704

    tile_ranges = []
    for stmt in _walk_stmts(vec.body):
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.var.type, ir.TileType):
            mr = stmt.var.type.memref
            if mr is not None and isinstance(mr.byte_offset_, ir.ConstInt):
                tile_ranges.append((int(mr.byte_offset_.value), int(mr.byte_offset_.value) + int(mr.size_)))
    assert tile_ranges
    # All movable tiles packed cleanly into the [0, 200704) hole below fixed_base!
    assert all(end <= 200704 for _, end in tile_ranges), tile_ranges


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_alignment_prefix_remains_available(planner):
    # Only the 224-byte gap before the 256-byte-aligned ring can hold the 128-byte load.
    program = parse_program("""
@pl.program
class AlignmentGap:
    @pl.function(type=pl.FunctionType.AIV)
    def vec(self, x: pl.Tensor[[1, 32], pl.FP32], out: pl.Out[pl.Tensor[[1, 32], pl.FP32]]):
        fixed = pl.reserve_buffer(name="fixed", size=32, base=0)
        ring = pl.reserve_buffer(name="ring", size=245504)
        t = pl.tile.load(x, [0, 0], [1, 32], target_memory=pl.Mem.Vec)
        pl.tile.store(t, [0, 0], out)
""")
    vec = _run_to_pass(program, "AllocateMemoryAddr", planner=planner).get_function("vec")
    assert vec is not None
    bases = {c.kwargs["shared_id"]: c.kwargs["addr"] for _, c in _alloc_calls(vec) if "addr" in c.kwargs}
    assert bases == {"fixed": 0, "ring": 256}
    (tile,) = [
        stmt.var.type
        for stmt in _walk_stmts(vec.body)
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.var.type, ir.TileType)
    ]
    assert tile.memref is not None
    assert 32 <= _const_int(tile.memref.byte_offset_) <= 256 - tile.memref.size_


@pytest.mark.parametrize("target", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("name", ["grp__pipe_0_c2v", "grp_x3a_x3apipe_0_c2v"])
@pytest.mark.ptoas_compile
def test_qualified_and_literal_fifo_names_stay_distinct(target, name, tmp_path: Path):
    """A literal name can contain the separator or its escaped spelling."""
    program = parse_program(f"""
@pl.program
class SeparateNames:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self, x: pl.Tensor[[1, 32], pl.FP32]):
        pl.aic_initialize_pipe(dir_mask=1, slot_size=1024, slot_num=2)
        peer = pl.import_peer_buffer(name="{name}", peer_func="vec")
        pl.aic_initialize_pipe(peer, dir_mask=1, slot_size=1024, slot_num=2, id=1)

    @pl.function(type=pl.FunctionType.AIV)
    def vec(self, x: pl.Tensor[[1, 32], pl.FP32]):
        pl.aiv_initialize_pipe(dir_mask=1, slot_size=1024, slot_num=2)
        ring = pl.reserve_buffer(name="{name}", size=2048)
        pl.aiv_initialize_pipe(ring, dir_mask=1, slot_size=1024, slot_num=2, id=1)

    @pl.function(type=pl.FunctionType.Group)
    def grp(self, x: pl.Tensor[[1, 32], pl.FP32]):
        self.cube(x)
        self.vec(x)
""")
    backend.reset_for_testing()
    backend.set_backend_type(target)
    try:
        _, pto = _generate_pto(program, enable_buffer_ir=True)
        owners = re.findall(r'pto\.reserve_buffer \{name = "([^"]+)"', pto)
        peers = re.findall(r'pto\.import_reserved_buffer \{name = "([^"]+)", peer_func = @vec', pto)
        assert len(set(owners)) == 2
        assert peers == owners
        _assemble_pto(pto, tmp_path, arch="a2" if target == BackendType.Ascend910 else "a5")
    finally:
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)


@pytest.mark.parametrize("fixed_base", [0, 4096])
def test_ptoas_planning_rejects_fixed_base(fixed_base):
    program = parse_program(f"""
@pl.program
class Fixed:
    @pl.function(type=pl.FunctionType.AIV)
    def vec(self, x: pl.Tensor[[1, 32], pl.FP32]):
        ring = pl.reserve_buffer(name="ring", size=2048, base={fixed_base})
        pl.aiv_initialize_pipe(ring, dir_mask=1, slot_size=1024, slot_num=2)
""")
    with pytest.raises(ValueError, match=rf"fixed base={fixed_base}.*PTOAS"):
        _generate_pto(program, planner=passes.MemoryPlanner.PTOAS)


@pytest.mark.parametrize("omitted", [True, False], ids=["omitted_fifo", "legacy_fifo"])
@pytest.mark.ptoas_compile
def test_memory_planner_ptoas_emits_auto_true_without_base(omitted: bool, tmp_path: Path):
    """Under MemoryPlanner.PTOAS / ptoas_plan_memory=True, PTO emits auto=true without base."""
    if omitted:
        cube_setup = (
            "pl.system.aic_initialize_pipe(\n"
            "            dir_mask=1, slot_size=1024, slot_num=2, id=0, ptoas_plan_memory=True\n"
            "        )"
        )
        vec_setup = (
            "pl.system.aiv_initialize_pipe(\n"
            "            dir_mask=1, slot_size=1024, slot_num=2, id=0, ptoas_plan_memory=True\n"
            "        )"
        )
    else:
        cube_setup = (
            'peer = pl.system.import_peer_buffer(name="p", peer_func="vec")\n'
            "        pl.system.aic_initialize_pipe(\n"
            "            peer, dir_mask=1, slot_size=1024, slot_num=2, id=0, ptoas_plan_memory=True\n"
            "        )"
        )
        vec_setup = (
            'ring = pl.system.reserve_buffer(name="p", size=2048)\n'
            "        pl.system.aiv_initialize_pipe(\n"
            "            ring, dir_mask=1, slot_size=1024, slot_num=2, id=0, ptoas_plan_memory=True\n"
            "        )"
        )
    program = parse_program(f"""
@pl.program
class PtoasPlanned:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self, a: pl.Tensor[[16, 16], pl.BF16], b: pl.Tensor[[16, 16], pl.BF16]):
        {cube_setup}
        am = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        bm = pl.load(b, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        acc = pl.matmul(pl.move(am, target_memory=pl.Mem.Left), pl.move(bm, target_memory=pl.Mem.Right))
        pl.tile.tpush_to_aiv(acc, split=0, id=0)

    @pl.function(type=pl.FunctionType.AIV)
    def vec(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        {vec_setup}
        v: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec, pl.TileView()] = pl.tile.tpop_from_aic(split=0, id=0)
        pl.store(v, [0, 0], out)
        pl.system.tfree_to_aic(v, id=0)

    @pl.function(type=pl.FunctionType.Group)
    def grp(
        self,
        a: pl.Tensor[[16, 16], pl.BF16],
        b: pl.Tensor[[16, 16], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        self.cube(a, b)
        self.vec(out)
""")
    lowered, pto = _generate_pto(program, planner=passes.MemoryPlanner.PTOAS, enable_buffer_ir=False)
    _assert_no_legacy_reserve_ops(lowered)
    vec = lowered.get_function("vec")
    assert vec is not None
    fifo_allocs = [c for _, c in _alloc_calls(vec) if c.kwargs.get("shared_id")]
    assert len(fifo_allocs) == 1
    assert "addr" not in fifo_allocs[0].kwargs

    reserve_lines = [line for line in pto.splitlines() if "pto.reserve_buffer" in line]
    assert len(reserve_lines) == 1
    assert "auto = true" in reserve_lines[0]
    assert "base =" not in reserve_lines[0]
    _assemble_pto(pto, tmp_path, level="level2")


# ---------------------------------------------------------------------------
# 3. Default enable_buffer_ir=True C2V FIFO regression
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target_backend", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("mode", ["omitted", "auto"])
@pytest.mark.ptoas_compile
def test_default_buffer_ir_c2v_fifo_full_pipeline(target_backend, mode: str, tmp_path: Path):
    """Default enable_buffer_ir=True lowers C2V FIFO tile.alloc through Buffer IR (A2/A3) and Tile IR (A5)."""
    backend.reset_for_testing()
    backend.set_backend_type(target_backend)
    try:
        if mode == "omitted":
            program = parse_program("""
@pl.program
class BufferIrOmittedC2V:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self, a: pl.Tensor[[16, 16], pl.BF16], b: pl.Tensor[[16, 16], pl.BF16]):
        pl.system.aic_initialize_pipe(dir_mask=1, slot_size=1024, slot_num=2, id=0)
        am = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        bm = pl.load(b, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        acc = pl.matmul(pl.move(am, target_memory=pl.Mem.Left), pl.move(bm, target_memory=pl.Mem.Right))
        pl.tile.tpush_to_aiv(acc, split=0, id=0)

    @pl.function(type=pl.FunctionType.AIV)
    def vec(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        pl.system.aiv_initialize_pipe(dir_mask=1, slot_size=1024, slot_num=2, id=0)
        v: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec, pl.TileView()] = pl.tile.tpop_from_aic(split=0, id=0)
        pl.store(pl.add(v, v), [0, 0], out)
        pl.system.tfree_to_aic(v, id=0)

    @pl.function(type=pl.FunctionType.Group)
    def grp(
        self,
        a: pl.Tensor[[16, 16], pl.BF16],
        b: pl.Tensor[[16, 16], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        self.cube(a, b)
        self.vec(out)
""")
        else:
            program = parse_program("""
@pl.program
class BufferIrAutoC2V:
    @pl.function(type=pl.FunctionType.InCore)
    def grp(
        self,
        a: pl.Tensor[[16, 16], pl.BF16],
        b: pl.Tensor[[16, 16], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        am = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        bm = pl.load(b, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        acc = pl.matmul(pl.move(am, target_memory=pl.Mem.Left), pl.move(bm, target_memory=pl.Mem.Right))
        v = pl.move(
            acc, target_memory=pl.Mem.Vec, blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.none_box
        )
        pl.store(pl.add(v, v), [0, 0], out)
""")

        lowered, pto = _generate_pto(program, planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=True)
        aiv_funcs = [f for f in lowered.functions.values() if f.func_type == ir.FunctionType.AIV]
        aic_funcs = [f for f in lowered.functions.values() if f.func_type == ir.FunctionType.AIC]
        assert len(aiv_funcs) == 1 and len(aic_funcs) == 1

        if target_backend == BackendType.Ascend910:
            # A2/A3 Buffer IR rollout selects C2V peers and lowers owner tile.alloc to buffer.peer_reserve.
            assert aiv_funcs[0].ir_stage == ir.FunctionIRStage.Buffer
            assert aic_funcs[0].ir_stage == ir.FunctionIRStage.Buffer
            aiv_ops = {
                stmt.value.op.name
                for stmt in _walk_stmts(aiv_funcs[0].body)
                if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
            }
            aic_ops = {
                stmt.value.op.name
                for stmt in _walk_stmts(aic_funcs[0].body)
                if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
            }
            assert _BUFFER_PEER_RESERVE in aiv_ops and _BUFFER_PEER_RESERVE_ADDR in aiv_ops
            assert _IMPORT_PEER_BUFFER in aic_ops
            assert _TILE_ALLOC not in aiv_ops and _TILE_ALLOC not in aic_ops
            arch = "a2"
        else:
            assert aiv_funcs[0].ir_stage == ir.FunctionIRStage.Functional
            assert aic_funcs[0].ir_stage == ir.FunctionIRStage.Functional
            _assert_no_legacy_reserve_ops(lowered)
            arch = "a5"

        assert pto.count("pto.reserve_buffer") == 1
        assert pto.count("pto.import_reserved_buffer") == 1
        _assemble_pto(pto, tmp_path, arch=arch)
    finally:
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)


# ---------------------------------------------------------------------------
# 4. Negative cases with source spans & contract guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "match"),
    [
        # Missing peer initializer for omitted-buffer FIFO
        (
            """
@pl.program
class MissingPeer:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self):
        pl.system.aic_initialize_pipe(dir_mask=1, slot_size=1024, slot_num=2, id=0)
    @pl.function(type=pl.FunctionType.AIV)
    def vec(self):
        _t = pl.tile.full([16, 16], dtype=pl.FP32, value=0.0)
    @pl.function(type=pl.FunctionType.Group)
    def grp(self):
        self.cube()
        self.vec()
""",
            "requires exactly one matching peer initializer",
        ),
        # Standalone omitted-buffer FIFO outside any Group
        (
            """
@pl.program
class StandaloneOmitted:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self):
        pl.system.aic_initialize_pipe(dir_mask=1, slot_size=1024, slot_num=2, id=0)
""",
            "requires a unique paired AIC/AIV Group",
        ),
        # Wrong peer_func in legacy import_peer_buffer
        (
            """
@pl.program
class WrongPeer:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self):
        peer = pl.system.import_peer_buffer(name="c2v", peer_func="nonexistent")
        pl.system.aic_initialize_pipe(peer, dir_mask=1, slot_size=1024, slot_num=2, id=0)
    @pl.function(type=pl.FunctionType.AIV)
    def vec(self):
        ring = pl.system.reserve_buffer(name="c2v", size=2048)
        pl.system.aiv_initialize_pipe(ring, dir_mask=1, slot_size=1024, slot_num=2, id=0)
    @pl.function(type=pl.FunctionType.Group)
    def grp(self):
        self.cube()
        self.vec()
""",
            "nonexistent",
        ),
        # Duplicate omitted-buffer init on same pipe id and direction
        (
            """
@pl.program
class DuplicateInit:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self):
        pl.system.aic_initialize_pipe(dir_mask=1, slot_size=1024, slot_num=2, id=0)
        pl.system.aic_initialize_pipe(dir_mask=1, slot_size=1024, slot_num=2, id=0)
    @pl.function(type=pl.FunctionType.AIV)
    def vec(self):
        pl.system.aiv_initialize_pipe(dir_mask=1, slot_size=1024, slot_num=2, id=0)
    @pl.function(type=pl.FunctionType.Group)
    def grp(self):
        self.cube()
        self.vec()
""",
            "Duplicate omitted-buffer FIFO",
        ),
        # Mismatched slot_size between AIC and AIV
        (
            """
@pl.program
class MismatchedSlotSize:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self):
        pl.system.aic_initialize_pipe(dir_mask=1, slot_size=1024, slot_num=2, id=0)
    @pl.function(type=pl.FunctionType.AIV)
    def vec(self):
        pl.system.aiv_initialize_pipe(dir_mask=1, slot_size=2048, slot_num=2, id=0)
    @pl.function(type=pl.FunctionType.Group)
    def grp(self):
        self.cube()
        self.vec()
""",
            "slot_size",
        ),
        # Mismatched slot_num between AIC and AIV
        (
            """
@pl.program
class MismatchedSlotNum:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self):
        pl.system.aic_initialize_pipe(dir_mask=1, slot_size=1024, slot_num=2, id=0)
    @pl.function(type=pl.FunctionType.AIV)
    def vec(self):
        pl.system.aiv_initialize_pipe(dir_mask=1, slot_size=1024, slot_num=3, id=0)
    @pl.function(type=pl.FunctionType.Group)
    def grp(self):
        self.cube()
        self.vec()
""",
            "slot_num",
        ),
        # Mixing omitted buffer on one side with explicit buffer on the other
        (
            """
@pl.program
class MixedOmittedExplicit:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self):
        pl.system.aic_initialize_pipe(dir_mask=1, slot_size=1024, slot_num=2, id=0)
    @pl.function(type=pl.FunctionType.AIV)
    def vec(self):
        ring = pl.system.reserve_buffer(name="c2v", size=2048)
        pl.system.aiv_initialize_pipe(ring, dir_mask=1, slot_size=1024, slot_num=2, id=0)
    @pl.function(type=pl.FunctionType.Group)
    def grp(self):
        self.cube()
        self.vec()
""",
            "cannot mix omitted",
        ),
        # Undersized legacy reserve_buffer
        (
            """
@pl.program
class UndersizedLegacy:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self):
        peer = pl.system.import_peer_buffer(name="kv", peer_func="vec")
        pl.system.aic_initialize_pipe(peer, dir_mask=1, slot_size=1024, slot_num=4, id=0)
    @pl.function(type=pl.FunctionType.AIV)
    def vec(self):
        ring = pl.system.reserve_buffer(name="kv", size=2048)
        pl.system.aiv_initialize_pipe(ring, dir_mask=1, slot_size=1024, slot_num=4, id=0)
    @pl.function(type=pl.FunctionType.Group)
    def grp(self):
        self.cube()
        self.vec()
""",
            "smaller than required FIFO ring capacity",
        ),
        # Invalid Mat borrow exceeding capacity
        (
            """
@pl.program
class BadMatBorrow:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self):
        base: pl.Ptr = pl.system.reserve_buffer(name="w", size=512)
        _t = pl.tile.from_buffer(base, [64, 64], pl.FP16)
""",
            "capacity",
        ),
    ],
)
def test_negative_normalization_cases(source: str, match: str):
    program = parse_program(source)
    with pytest.raises((ValueError, ParserError), match=match) as exc:
        passes.expand_mixed_kernel()(program)
    # Diagnostic carries source location context.
    assert "<string>:" in str(exc.value) or ":" in str(exc.value)


@pytest.mark.parametrize(
    ("kind", "source"),
    [
        (
            "fifo_and_mat",
            """
@pl.program
class MixFifoMat:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self):
        buf: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 8192, pinned=True, shared_id="shared")
        pl.system.aic_initialize_pipe(
            pl.const(0, pl.INT32), buf, dir_mask=2, slot_size=4096, slot_num=2, id=0
        )
        _w = pl.tile.from_buffer(buf, [64, 64], pl.FP16)
""",
        ),
        (
            "fifo_and_tile_memref",
            """
@pl.program
class MixFifoTile:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self):
        buf: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 8192, pinned=True, shared_id="shared")
        pl.system.aic_initialize_pipe(
            pl.const(0, pl.INT32), buf, dir_mask=2, slot_size=4096, slot_num=2, id=0
        )
        _t: pl.Tile[[64, 64], pl.FP16, pl.MemRef(buf, 0, 8192), pl.Mem.Mat] = pl.tile.create(
            [64, 64], pl.FP16, target_memory=pl.Mem.Mat
        )
""",
        ),
        (
            "mat_and_tile_memref",
            """
@pl.program
class MixMatTile:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self):
        buf: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 8192, pinned=True, shared_id="shared")
        _w = pl.tile.from_buffer(buf, [64, 64], pl.FP16)
        _t: pl.Tile[[64, 64], pl.FP16, pl.MemRef(buf, 0, 8192), pl.Mem.Mat] = pl.tile.create(
            [64, 64], pl.FP16, target_memory=pl.Mem.Mat
        )
""",
        ),
    ],
)
def test_reject_single_tile_alloc_mixed_consumer_kinds(kind: str, source: str):
    """One tile.alloc cannot be consumed by more than one of {FIFO, reserved Mat, Tile MemRef}."""
    del kind
    program = parse_program(source)
    with pytest.raises(ValueError, match="cannot be shared across multiple consumer kinds"):
        passes.init_mem_ref()(program)


@pytest.mark.parametrize("remote", [False, True], ids=["owner", "peer"])
def test_canonical_fifo_capacity_checked_before_optional_verification(remote):
    role = "AIC" if remote else "AIV"
    attrs = ', is_remote=True, peer_func="vec"' if remote else ""
    program = parse_program(f"""
@pl.program
class Undersized:
    @pl.function(type=pl.FunctionType.{role})
    def kernel(self):
        ring: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 32, pinned=True, shared_id="fifo"{attrs})
        handle = ring
        pl.{role.lower()}_initialize_pipe(handle, dir_mask=1, slot_size=1024, slot_num=2)
""")
    with passes.PassContext([], verification_level=passes.VerificationLevel.NONE):
        for transform in (passes.expand_mixed_kernel(), passes.init_mem_ref()):
            with pytest.raises(ValueError, match=r"tile.alloc size .*32 bytes.*ring capacity .*2048 bytes"):
                transform(program)

    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.MixedKernelExpanded)
    assert any("2048 bytes" in d.message for d in passes.PropertyVerifierRegistry.verify(props, program))


def test_malformed_tile_initializer_reports_arity():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def vec(self):
            pl.aiv_initialize_pipe(dir_mask=1, slot_size=1024, slot_num=2)

    class DropOperands(ir.IRMutator):
        def visit_call(self, op: ir.Call) -> ir.Expr:
            assert op.op.name == _AIV_INIT_PIPE
            return ir.Call(op.op, [], dict(op.kwargs), dict(op.attrs), op.type, op.span)

    broken = DropOperands().visit_program(Before)
    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.MixedKernelExpanded)
    assert any(
        "exactly 2 operands" in d.message for d in passes.PropertyVerifierRegistry.verify(props, broken)
    )
    with passes.PassContext([], verification_level=passes.VerificationLevel.NONE):
        with pytest.raises(ValueError, match="exactly 2 operands"):
            passes.init_mem_ref()(broken)


def test_verifier_rejects_unnormalized_legacy_reserve_ops():
    """AllocatedMemoryAddr verifier catches any un-normalized system.reserve_buffer / import_peer_buffer."""
    raw = parse_program("""
@pl.program
class RawLegacy:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self):
        _r = pl.system.reserve_buffer(name="raw", size=1024, base=0)
""")
    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.AllocatedMemoryAddr)
    diagnostics = passes.PropertyVerifierRegistry.verify(props, raw)
    assert any("Un-normalized" in d.message for d in diagnostics)


def test_direct_ir_same_name_distinct_bases_rejected():
    """Two direct-shared MemRefs with the same name string but distinct base Vars must not link."""
    base_a = ir.Var("ring", ir.PtrType(), ir.Span.unknown())
    base_b = ir.Var("ring", ir.PtrType(), ir.Span.unknown())
    program = parse_program("""
@pl.program
class SeparateBases:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self):
        _a: pl.Tile[[16, 16], pl.FP16, pl.MemRef("ring", scope=pl.MemRefScope.Group), pl.Mem.Mat] = (
            pl.tile.create([16, 16], pl.FP16, target_memory=pl.Mem.Mat)
        )
    @pl.function(type=pl.FunctionType.AIV)
    def vec(self):
        _b: pl.Tile[[16, 16], pl.FP16, pl.MemRef("ring", scope=pl.MemRefScope.Group), pl.Mem.Mat] = (
            pl.tile.create([16, 16], pl.FP16, target_memory=pl.Mem.Mat)
        )
    @pl.function(type=pl.FunctionType.Group)
    def grp(self):
        self.cube()
        self.vec()
""")
    # Replace cube and vec MemRef bases with two distinct Vars having the same name_hint.
    rebuilt_funcs = []
    for func in program.functions.values():
        if func.name not in ("cube", "vec"):
            rebuilt_funcs.append(func)
            continue
        target_base = base_a if func.name == "cube" else base_b
        stmt = func.body
        assert isinstance(stmt, ir.AssignStmt) and isinstance(stmt.var.type, ir.TileType)
        old_mr = stmt.var.type.memref
        assert old_mr is not None
        new_mr = ir.MemRef(
            target_base,
            0,
            old_mr.size_,
            old_mr.span,
            old_mr.is_pinned_,
            old_mr.slot_count_,
            old_mr.slot_index_,
            pl.Mem.Mat,
            ir.MemRefScope.Group,
            old_mr.slot_bytes_,
        )
        new_ty = ir.TileType(
            stmt.var.type.shape,
            stmt.var.type.dtype,
            memref=new_mr,
            tile_view=stmt.var.type.tile_view,
            memory_space=stmt.var.type.memory_space,
        )
        new_var = ir.Var(stmt.var.name_hint, new_ty, stmt.var.span)
        new_call = stmt.value
        assert isinstance(new_call, ir.Call)
        new_val = ir.Call(
            new_call.op, new_call.args, dict(new_call.kwargs), new_call.attrs, new_ty, new_call.span
        )
        rebuilt_funcs.append(
            ir.Function(
                func.name,
                list(zip(func.params, func.param_directions)),
                func.return_types,
                ir.AssignStmt(new_var, new_val, stmt.span),
                func.span,
                func.func_type,
                func.level,
                func.role,
                func.attrs,
                func.requires_runtime_binding,
                func.ir_stage,
            )
        )
    broken = ir.Program(rebuilt_funcs, program.name, program.span)
    with pytest.raises(ValueError, match="no matching declaration"):
        passes.init_mem_ref()(broken)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
