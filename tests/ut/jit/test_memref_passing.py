# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for JIT ``pl.MemRef`` parameter passing, capture, and cache identity."""

import importlib.util
import sys
from enum import Enum
from pathlib import Path
from types import ModuleType
from typing import Any

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto import CacheConfig, backend, cache_stats, ir, passes
from pypto._identity import ToolchainIdentity
from pypto.backend import BackendType
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.ir.compile import compile as ir_compile
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.jit.specializer import SpecializeContext, Specializer
from pypto.language import MemRef as MemRefAlias
from pypto.language.parser.diagnostics import ParserTypeError
from pypto.runtime import ExecutionMode, RunConfig

_TILE_ALLOC = ir.get_op("tile.alloc").name


def _run_default_a5(prog: ir.Program, planner: passes.MemoryPlanner) -> ir.Program:
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    with passes.PassContext([], memory_planner=planner):
        return PassManager(OptimizationStrategy.Default).run_passes(prog)


def _body_stmts(body: ir.Stmt | ir.ControlFlowBody) -> list[ir.Stmt]:
    if isinstance(body, (ir.SeqStmts, ir.ControlFlowBody)):
        out: list[ir.Stmt] = []
        for stmt in body.stmts:
            out.extend(_body_stmts(stmt))
        return out
    if isinstance(body, ir.ForStmt):
        return [body, *_body_stmts(body.body)]
    if isinstance(body, ir.IfStmt):
        return [body, *_body_stmts(body.then_body), *_body_stmts(body.else_body)]
    return [body]


def _collect_tile_allocs(func: ir.Function) -> list[ir.AssignStmt]:
    return [
        stmt
        for stmt in _body_stmts(func.body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _TILE_ALLOC
    ]


def _collect_shared_ids(func: ir.Function) -> list[str]:
    ids: list[str] = []
    for stmt in _collect_tile_allocs(func):
        assert isinstance(stmt.value, ir.Call)
        raw = dict(stmt.value.kwargs).get("shared_id")
        if raw is not None:
            ids.append(str(raw))
    return ids


def _group_member_callees(program: ir.Program, group: ir.Function) -> tuple[ir.Function, ir.Function]:
    """Return the unique ``(aic, aiv)`` callees referenced by *group*."""
    callees: list[ir.Function] = []
    for stmt in _body_stmts(group.body):
        expr: ir.Expr | None = None
        if isinstance(stmt, ir.EvalStmt):
            expr = stmt.expr
        elif isinstance(stmt, ir.AssignStmt):
            expr = stmt.value
        if isinstance(expr, (ir.Call, ir.Submit)) and isinstance(expr.op, ir.GlobalVar):
            target = program.get_function(expr.op.name)
            if target is not None:
                callees.append(target)
    aics = [fn for fn in callees if fn.func_type == ir.FunctionType.AIC]
    aivs = [fn for fn in callees if fn.func_type == ir.FunctionType.AIV]
    assert len(aics) == 1 and len(aivs) == 1, f"Expected 1 AIC and 1 AIV in Group {group.name}"
    return aics[0], aivs[0]


def _find_var_memref(func: ir.Function, prefix: str) -> ir.MemRef:
    for stmt in _body_stmts(func.body):
        if (
            isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.var.type, ir.TileType)
            and stmt.var.type.memref is not None
            and stmt.var.name_hint.startswith(prefix)
        ):
            return stmt.var.type.memref
    raise AssertionError(f"No tile variable starting with {prefix!r} found in {func.name}")


def _const_int(expr: ir.Expr) -> int:
    assert isinstance(expr, ir.ConstInt), f"Expected ConstInt, got {expr}"
    return int(expr.value)


def _a5_sim_config(
    *,
    cache_config: CacheConfig | None = None,
    memory_planner: passes.MemoryPlanner = passes.MemoryPlanner.PYPTO,
) -> RunConfig:
    return RunConfig(
        backend_type=BackendType.Ascend950,
        execution_mode=ExecutionMode.SIM,
        memory_planner=memory_planner,
        cache_config=cache_config or CacheConfig(enabled=False),
    )


def _load_tmp_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


# Module-level MemRef fixtures used by cross-Group capture and rebind tests.
_MOD_SHARED_RING = pl.MemRef(pl.Mem.Mat, slots=2, scope=pl.MemRefScope.Group)
_mod_rebind_ring = pl.MemRef(pl.Mem.Mat, slots=2, scope=pl.MemRefScope.Group)
_MOD_SHADOW_BUF = pl.MemRef(pl.Mem.Vec)


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_jit_memref_passing_matches_program_ir(planner: passes.MemoryPlanner, tmp_path: Path):
    @pl.jit.incore(level=pl.Level.AIC)
    def consumer(
        a: pl.Tensor,
        out: pl.Out[pl.Tensor],
        src: pl.MemRef,
        slot: pl.Scalar[pl.INDEX],
    ):
        shared = src[slot].tile([32, 32], pl.BF16)
        rhs = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        lhs_l = pl.tile.move(shared, target_memory=pl.Mem.Left)
        rhs_r = pl.tile.move(rhs, target_memory=pl.Mem.Right)
        pl.tile.store(pl.tile.matmul(lhs_l, rhs_r), [0, 0], out)

    @pl.jit.incore(level=pl.Level.AIV)
    def producer(
        dst: pl.MemRef,
        a: pl.Tensor,
        slot: pl.Scalar[pl.INDEX],
    ):
        patch: pl.Tile[
            [32, 32],
            pl.BF16,
            pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
        ] = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
        dst_tile = dst[slot].tile([32, 32], pl.BF16)
        _written = pl.tile.assemble(dst_tile, patch, [0, 0])

    @pl.jit.incore(level=pl.Level.CORE_GROUP)
    def group(
        a: pl.Tensor,
        out: pl.Out[pl.Tensor],
        slot: pl.Scalar[pl.INDEX],
    ):
        ring = pl.MemRef(pl.Mem.Mat, slots=2)
        producer(ring, a, slot=slot)
        consumer(a, out, src=ring, slot=slot)

    @pl.jit
    def entry(
        a: pl.Tensor[[32, 32], pl.BF16],
        out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
        slot: pl.Scalar[pl.INDEX],
    ):
        group(a, out, slot)
        return out

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIC)
        def consumer(
            self,
            a: pl.Tensor[[32, 32], pl.BF16],
            out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            src: pl.MemRef,
            slot: pl.Scalar[pl.INDEX],
        ):
            shared = src[slot].tile([32, 32], pl.BF16)
            rhs = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            lhs_l = pl.tile.move(shared, target_memory=pl.Mem.Left)
            rhs_r = pl.tile.move(rhs, target_memory=pl.Mem.Right)
            pl.tile.store(pl.tile.matmul(lhs_l, rhs_r), [0, 0], out)

        @pl.function(type=pl.FunctionType.AIV)
        def producer(
            self,
            dst: pl.MemRef,
            a: pl.Tensor[[32, 32], pl.BF16],
            slot: pl.Scalar[pl.INDEX],
        ):
            patch: pl.Tile[
                [32, 32],
                pl.BF16,
                pl.Mem.Vec,
                pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
            ] = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
            dst_tile = dst[slot].tile([32, 32], pl.BF16)
            _written = pl.tile.assemble(dst_tile, patch, [0, 0])

        @pl.function(type=pl.FunctionType.Group)
        def group(
            self,
            a: pl.Tensor[[32, 32], pl.BF16],
            out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            slot: pl.Scalar[pl.INDEX],
        ):
            ring = pl.MemRef(pl.Mem.Mat, slots=2)
            self.producer(ring, a, slot)
            self.consumer(a, out, ring, slot)

        @pl.function(type=pl.FunctionType.Orchestration)
        def entry(
            self,
            a: pl.Tensor[[32, 32], pl.BF16],
            out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            slot: pl.Scalar[pl.INDEX],
        ) -> pl.Tensor[[32, 32], pl.FP32]:
            self.group(a, out, slot)
            return out

    jit_prog = entry.specialize()
    jit_after = _run_default_a5(jit_prog, planner)
    exp_after = _run_default_a5(Expected, planner)
    ir.assert_structural_equal(jit_after, exp_after)

    # Device ABI erasure: memref_binding erases dst/src before passes, and
    # ExpandMixedKernel unifies AIC/AIV onto the Group's runtime ABI without MemRef handles.
    pre_aic = next(f for f in jit_prog.functions.values() if f.func_type == ir.FunctionType.AIC)
    pre_aiv = next(f for f in jit_prog.functions.values() if f.func_type == ir.FunctionType.AIV)
    assert [p.name_hint for p in pre_aic.params] == ["a", "out", "slot"]
    assert [p.name_hint for p in pre_aiv.params] == ["a", "slot"]

    aic = next(f for f in jit_after.functions.values() if f.func_type == ir.FunctionType.AIC)
    aiv = next(f for f in jit_after.functions.values() if f.func_type == ir.FunctionType.AIV)
    assert all(not isinstance(p.type, ir.PtrType) for p in aic.params)
    assert all(not isinstance(p.type, ir.PtrType) for p in aiv.params)
    assert [p.name_hint.split("__ssa_")[0] for p in aic.params] == ["a", "out", "slot"]
    assert [p.name_hint.split("__ssa_")[0] for p in aiv.params] == ["a", "out", "slot"]

    # Owner/peer shared_id must match.
    aic_ids = _collect_shared_ids(aic)
    aiv_ids = _collect_shared_ids(aiv)
    assert len(aic_ids) == 1 and aic_ids == aiv_ids

    # Verify PTO emission with erased ABI and no FIFO reserve markers.
    out_dir = tmp_path / f"pto_{planner.name}"
    ir_compile(
        jit_prog,
        output_dir=str(out_dir),
        backend_type=BackendType.Ascend950,
        memory_planner=planner,
        skip_ptoas=find_ptoas_binary() is None,
    )
    pto_files = list(out_dir.rglob("*.pto"))
    assert pto_files, "Expected generated .pto files"
    combined = "\n".join(p.read_text() for p in pto_files)
    assert "pto.reserve_buffer" not in combined
    assert "pto.import_reserved_buffer" not in combined


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_jit_memref_constant_slot_and_inline_forwarding(planner: passes.MemoryPlanner, tmp_path: Path):
    @pl.jit.inline
    def write_slot(a: pl.Tensor, dst: pl.MemRef):
        patch: pl.Tile[
            [32, 32],
            pl.BF16,
            pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
        ] = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
        dst_tile = dst.tile([32, 32], pl.BF16)
        _written = pl.tile.assemble(dst_tile, patch, [0, 0])

    @pl.jit.incore(level=pl.Level.AIV)
    def producer(a: pl.Tensor, dst: pl.MemRef):
        write_slot(a, dst=dst)

    @pl.jit.incore(level=pl.Level.AIC)
    def consumer(a: pl.Tensor, out: pl.Out[pl.Tensor], src: pl.MemRef):
        shared = src.tile([32, 32], pl.BF16)
        rhs = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        lhs_l = pl.tile.move(shared, target_memory=pl.Mem.Left)
        rhs_r = pl.tile.move(rhs, target_memory=pl.Mem.Right)
        pl.tile.store(pl.tile.matmul(lhs_l, rhs_r), [0, 0], out)

    @pl.jit.incore(level=pl.Level.CORE_GROUP)
    def group(a: pl.Tensor, out: pl.Out[pl.Tensor]):
        ring = pl.MemRef(pl.Mem.Mat, slots=2, slot_bytes=2048)
        producer(a, ring[1])
        consumer(a, out, ring[1])

    @pl.jit
    def entry(
        a: pl.Tensor[[32, 32], pl.BF16],
        out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
    ):
        group(a, out)
        return out

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.Inline)
        def write_slot(self, a: pl.Tensor[[32, 32], pl.BF16], dst: pl.MemRef):
            patch: pl.Tile[
                [32, 32],
                pl.BF16,
                pl.Mem.Vec,
                pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
            ] = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
            dst_tile = dst.tile([32, 32], pl.BF16)
            _written = pl.tile.assemble(dst_tile, patch, [0, 0])

        @pl.function(type=pl.FunctionType.AIV)
        def producer(self, a: pl.Tensor[[32, 32], pl.BF16], dst: pl.MemRef):
            self.write_slot(a, dst)

        @pl.function(type=pl.FunctionType.AIC)
        def consumer(
            self,
            a: pl.Tensor[[32, 32], pl.BF16],
            out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            src: pl.MemRef,
        ):
            shared = src.tile([32, 32], pl.BF16)
            rhs = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            lhs_l = pl.tile.move(shared, target_memory=pl.Mem.Left)
            rhs_r = pl.tile.move(rhs, target_memory=pl.Mem.Right)
            pl.tile.store(pl.tile.matmul(lhs_l, rhs_r), [0, 0], out)

        @pl.function(type=pl.FunctionType.Group)
        def group(
            self,
            a: pl.Tensor[[32, 32], pl.BF16],
            out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
        ):
            ring = pl.MemRef(pl.Mem.Mat, slots=2, slot_bytes=2048)
            self.producer(a, ring[1])
            self.consumer(a, out, ring[1])

        @pl.function(type=pl.FunctionType.Orchestration)
        def entry(
            self,
            a: pl.Tensor[[32, 32], pl.BF16],
            out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
        ) -> pl.Tensor[[32, 32], pl.FP32]:
            self.group(a, out)
            return out

    jit_prog = entry.specialize()
    jit_after = _run_default_a5(jit_prog, planner)
    exp_after = _run_default_a5(Expected, planner)
    ir.assert_structural_equal(jit_after, exp_after)

    aic = next(f for f in jit_after.functions.values() if f.func_type == ir.FunctionType.AIC)
    aiv = next(f for f in jit_after.functions.values() if f.func_type == ir.FunctionType.AIV)
    shared_addr = _const_int(_find_var_memref(aic, "shared").byte_offset_)
    assert shared_addr == _const_int(_find_var_memref(aiv, "dst_tile").byte_offset_)

    out_dir = tmp_path / f"const_slot_{planner.name}"
    ir_compile(
        jit_prog,
        output_dir=str(out_dir),
        backend_type=BackendType.Ascend950,
        memory_planner=planner,
        skip_ptoas=find_ptoas_binary() is None,
    )
    pto_files = list(out_dir.rglob("*.pto"))
    assert pto_files, "Expected generated .pto files"
    combined = "\n".join(p.read_text() for p in pto_files)
    addr_token = f"addr = %c{shared_addr}_i64"
    assert combined.count(addr_token) >= 2, f"Expected shared {addr_token!r} in AIC and AIV codegen"


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_jit_memref_multi_group_reuse_2_and_4_slots(planner: passes.MemoryPlanner):
    @pl.jit.incore(level=pl.Level.AIV)
    def write_ring(a: pl.Tensor, dst: pl.MemRef):
        patch: pl.Tile[
            [32, 32],
            pl.BF16,
            pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
        ] = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
        dst_tile = dst[0].tile([32, 32], pl.BF16)
        _written = pl.tile.assemble(dst_tile, patch, [0, 0])

    @pl.jit.incore(level=pl.Level.AIC)
    def read_ring(a: pl.Tensor, out: pl.Out[pl.Tensor], src: pl.MemRef):
        shared = src[0].tile([32, 32], pl.BF16)
        rhs = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        lhs_l = pl.tile.move(shared, target_memory=pl.Mem.Left)
        rhs_r = pl.tile.move(rhs, target_memory=pl.Mem.Right)
        pl.tile.store(pl.tile.matmul(lhs_l, rhs_r), [0, 0], out)

    @pl.jit.incore(level=pl.Level.CORE_GROUP)
    def group_2slot(a: pl.Tensor, out: pl.Out[pl.Tensor]):
        ring = pl.MemRef(pl.Mem.Mat, slots=2)
        write_ring(a, ring)
        read_ring(a, out, ring)

    @pl.jit.incore(level=pl.Level.CORE_GROUP)
    def group_4slot(a: pl.Tensor, out: pl.Out[pl.Tensor]):
        ring = pl.MemRef(pl.Mem.Mat, slots=4)
        write_ring(a, ring)
        read_ring(a, out, ring)

    @pl.jit
    def entry(
        a: pl.Tensor[[32, 32], pl.BF16],
        out1: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
        out2: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
    ):
        group_2slot(a, out1)
        group_4slot(a, out2)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def write_ring(self, a: pl.Tensor[[32, 32], pl.BF16], dst: pl.MemRef):
            patch: pl.Tile[
                [32, 32],
                pl.BF16,
                pl.Mem.Vec,
                pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
            ] = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
            dst_tile = dst[0].tile([32, 32], pl.BF16)
            _written = pl.tile.assemble(dst_tile, patch, [0, 0])

        @pl.function(type=pl.FunctionType.AIC)
        def read_ring(
            self,
            a: pl.Tensor[[32, 32], pl.BF16],
            out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            src: pl.MemRef,
        ):
            shared = src[0].tile([32, 32], pl.BF16)
            rhs = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            lhs_l = pl.tile.move(shared, target_memory=pl.Mem.Left)
            rhs_r = pl.tile.move(rhs, target_memory=pl.Mem.Right)
            pl.tile.store(pl.tile.matmul(lhs_l, rhs_r), [0, 0], out)

        @pl.function(type=pl.FunctionType.Group)
        def group_2slot(
            self,
            a: pl.Tensor[[32, 32], pl.BF16],
            out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
        ):
            ring = pl.MemRef(pl.Mem.Mat, slots=2)
            self.write_ring(a, ring)
            self.read_ring(a, out, ring)

        @pl.function(type=pl.FunctionType.Group)
        def group_4slot(
            self,
            a: pl.Tensor[[32, 32], pl.BF16],
            out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
        ):
            ring = pl.MemRef(pl.Mem.Mat, slots=4)
            self.write_ring(a, ring)
            self.read_ring(a, out, ring)

        @pl.function(type=pl.FunctionType.Orchestration)
        def entry(
            self,
            a: pl.Tensor[[32, 32], pl.BF16],
            out1: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            out2: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
        ):
            self.group_2slot(a, out1)
            self.group_4slot(a, out2)

    jit_after = _run_default_a5(entry.specialize(), planner)
    exp_after = _run_default_a5(Expected, planner)
    ir.assert_structural_equal(jit_after, exp_after)

    aics = [f for f in jit_after.functions.values() if f.func_type == ir.FunctionType.AIC]
    assert len(aics) == 2
    slot_counts = sorted(_find_var_memref(f, "shared").slot_count_ for f in aics)
    assert slot_counts == [2, 4]


def test_jit_specialize_program_with_annotation_overrides_and_memref():
    @pl.jit.incore(level=pl.Level.AIV)
    def produce(a: pl.Tensor, dst: pl.MemRef):
        patch: pl.Tile[
            [32, 32],
            pl.BF16,
            pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
        ] = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
        dst_tile = dst[0].tile([32, 32], pl.BF16)
        _written = pl.tile.assemble(dst_tile, patch, [0, 0])

    @pl.jit.incore(level=pl.Level.AIC)
    def consume(a: pl.Tensor, out: pl.Out[pl.Tensor], src: pl.MemRef):
        shared = src[0].tile([32, 32], pl.BF16)
        rhs = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        lhs_l = pl.tile.move(shared, target_memory=pl.Mem.Left)
        rhs_r = pl.tile.move(rhs, target_memory=pl.Mem.Right)
        pl.tile.store(pl.tile.matmul(lhs_l, rhs_r), [0, 0], out)

    @pl.jit.incore(level=pl.Level.CORE_GROUP)
    def group(a: pl.Tensor, out: pl.Out[pl.Tensor]):
        ring = pl.MemRef(pl.Mem.Mat, slots=2)
        produce(a, ring)
        consume(a, out, ring)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def produce(self, a: pl.Tensor[[32, 32], pl.BF16], dst: pl.MemRef):
            patch: pl.Tile[
                [32, 32],
                pl.BF16,
                pl.Mem.Vec,
                pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
            ] = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
            dst_tile = dst[0].tile([32, 32], pl.BF16)
            _written = pl.tile.assemble(dst_tile, patch, [0, 0])

        @pl.function(type=pl.FunctionType.AIC)
        def consume(
            self,
            a: pl.Tensor[[32, 32], pl.BF16],
            out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            src: pl.MemRef,
        ):
            shared = src[0].tile([32, 32], pl.BF16)
            rhs = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            lhs_l = pl.tile.move(shared, target_memory=pl.Mem.Left)
            rhs_r = pl.tile.move(rhs, target_memory=pl.Mem.Right)
            pl.tile.store(pl.tile.matmul(lhs_l, rhs_r), [0, 0], out)

        @pl.function(type=pl.FunctionType.Group)
        def group(
            self,
            a: pl.Tensor[[32, 32], pl.BF16],
            out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
        ):
            ring = pl.MemRef(pl.Mem.Mat, slots=2)
            self.produce(a, ring)
            self.consume(a, out, ring)

    prog_obj = group.specialize_program(
        annotations={
            "a": pl.Tensor[[32, 32], pl.BF16],
            "out": pl.Out[pl.Tensor[[32, 32], pl.FP32]],
        }
    )
    prog_str = group.specialize_program(
        annotations={
            "a": "pl.Tensor[[32, 32], pl.BF16]",
            "out": "pl.Out[pl.Tensor[[32, 32], pl.FP32]]",
        }
    )
    ir.assert_structural_equal(
        _run_default_a5(prog_obj, passes.MemoryPlanner.PYPTO),
        _run_default_a5(Expected, passes.MemoryPlanner.PYPTO),
    )
    ir.assert_structural_equal(
        _run_default_a5(prog_str, passes.MemoryPlanner.PYPTO),
        _run_default_a5(Expected, passes.MemoryPlanner.PYPTO),
    )

    # Direct SpecializeContext annotation_overrides={"dst": pl.MemRef} also emits pl.MemRef.
    ctx = SpecializeContext(
        func_name="helper",
        source="def helper(dst):\n    _t = dst.tile([16, 16], pl.FP32)\n",
        func_type="inline",
        level=None,
        param_names=["dst"],
        tensor_meta={},
        scalar_dtypes={},
        dep_names=[],
        annotation_overrides={"dst": pl.MemRef},
    )
    generated = Specializer("_OverrideMemRef", [ctx]).specialize()
    assert "def helper(self, dst: pl.MemRef):" in generated


def test_jit_memref_factory_alias_and_forward_reference(monkeypatch: pytest.MonkeyPatch):
    # Only the evaluated annotation retains a type alias local to the factory.
    from pypto.language import MemRef as Ref  # noqa: PLC0415

    @pl.jit.inline
    def read(x: pl.Tensor, dst: Ref):
        t: pl.Tile[[16, 16], pl.FP32, dst, pl.Mem.Vec] = pl.tile.load(
            x, [0, 0], [16, 16], target_memory=pl.Mem.Vec
        )
        return t

    @pl.jit.inline
    def copy(x: pl.Tensor, dst: "MemRefAlias", out: pl.Tensor):
        pl.tile.store(read(x, dst), [0, 0], out)

    @pl.jit.incore(level=pl.Level.AIV)
    def kernel(x: pl.Tensor, out: pl.Out[pl.Tensor]):
        ring = pl.MemRef(pl.Mem.Vec, slots=2)
        copy(x, ring[1], out)

    @pl.jit
    def entry(x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        kernel(x, out)
        return out

    after = _run_default_a5(entry.specialize(), passes.MemoryPlanner.PYPTO)
    aiv = next(f for f in after.functions.values() if f.func_type == ir.FunctionType.AIV)
    assert len(aiv.params) == 2
    slot = _find_var_memref(aiv, "t").slot_index_
    assert isinstance(slot, ir.ConstInt) and slot.value == 1
    cfg = _a5_sim_config()
    assert entry.compile(config=cfg).program is not None

    # The quoted annotation resolves at specialization time. A later change
    # must not hit an artifact built when the parameter was a handle.
    old_hash = entry._get_source_hash()
    old_digest = entry._persistent_source_digest()
    monkeypatch.setitem(globals(), "MemRefAlias", int)
    assert entry._get_source_hash() != old_hash
    assert entry._persistent_source_digest() != old_digest
    with pytest.raises(ParserTypeError, match="dst"):
        entry.compile(config=cfg)


def test_jit_memref_submit_and_aliased_annotation(monkeypatch: pytest.MonkeyPatch):
    @pl.jit.incore(level=pl.Level.AIV)
    def produce(a: pl.Tensor, dst: MemRefAlias):
        patch: pl.Tile[
            [32, 32],
            pl.BF16,
            pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
        ] = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
        dst_tile = dst[0].tile([32, 32], pl.BF16)
        _written = pl.tile.assemble(dst_tile, patch, [0, 0])

    @pl.jit.incore(level=pl.Level.AIC)
    def consume(a: pl.Tensor, out: pl.Out[pl.Tensor], src: MemRefAlias):
        shared = src[0].tile([32, 32], pl.BF16)
        rhs = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        lhs_l = pl.tile.move(shared, target_memory=pl.Mem.Left)
        rhs_r = pl.tile.move(rhs, target_memory=pl.Mem.Right)
        pl.tile.store(pl.tile.matmul(lhs_l, rhs_r), [0, 0], out)

    @pl.jit.incore(level=pl.Level.CORE_GROUP)
    def group(a: pl.Tensor, out: pl.Out[pl.Tensor]):
        ring = pl.MemRef(pl.Mem.Mat, slots=2)
        _t1 = pl.submit(produce, a, dst=ring)
        _t2 = pl.submit(consume, a, out, src=ring)

    @pl.jit
    def entry(
        a: pl.Tensor[[32, 32], pl.BF16],
        out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
    ):
        group(a, out)
        return out

    # Eager annotations keep the type bound when the function was defined.
    before = entry.specialize()
    hashes = entry._get_source_hash(), entry._persistent_source_digest()
    monkeypatch.setitem(globals(), "MemRefAlias", int)
    ir.assert_structural_equal(entry.specialize(), before)
    assert (entry._get_source_hash(), entry._persistent_source_digest()) == hashes
    after = _run_default_a5(before, passes.MemoryPlanner.PYPTO)
    aic = next(f for f in after.functions.values() if f.func_type == ir.FunctionType.AIC)
    aiv = next(f for f in after.functions.values() if f.func_type == ir.FunctionType.AIV)
    assert _const_int(_find_var_memref(aic, "shared").byte_offset_) == _const_int(
        _find_var_memref(aiv, "dst_tile").byte_offset_
    )


def _make_captured_inline_pair(*, shared: bool):
    buf1 = pl.MemRef(pl.Mem.Vec)
    buf2 = buf1 if shared else pl.MemRef(pl.Mem.Vec)

    @pl.jit.inline
    def write_h1(x: pl.Tensor):
        t1: pl.Tile[[16, 16], pl.FP32, buf1] = pl.tile.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
        return t1

    @pl.jit.inline
    def write_h2(t: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec], out: pl.Tensor):
        t2: pl.Tile[[16, 16], pl.FP32, buf2] = pl.tile.exp(t)
        pl.tile.store(t2, [0, 0], out)

    @pl.jit.incore(level=pl.Level.AIV)
    def kernel(x: pl.Tensor, out: pl.Out[pl.Tensor]):
        mid = write_h1(x)
        write_h2(mid, out)

    @pl.jit
    def entry(
        x: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        kernel(x, out)
        return out

    return entry


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_captured_memref_shared_vs_distinct_inline_helpers(planner: passes.MemoryPlanner):
    shared_entry = _make_captured_inline_pair(shared=True)
    distinct_entry = _make_captured_inline_pair(shared=False)

    # Inspect generated standalone source directly for both topologies.
    shared_spec, _ = shared_entry._resolve_specialization((), {}, allow_signature_mode=True)
    shared_code = Specializer(
        "_Shared",
        shared_entry._build_contexts(
            shared_spec.tensor_meta,
            shared_spec.scalar_dtypes,
            shared_spec.constexpr_values,
            shared_spec.per_func_dyn,
        ),
    ).specialize()
    assert shared_code.count("_captured_memref_0 = pl.MemRef(pl.Mem.Vec)") == 1
    assert "_captured_memref_1" not in shared_code
    assert isinstance(pl.parse(shared_code), ir.Program)

    distinct_spec, _ = distinct_entry._resolve_specialization((), {}, allow_signature_mode=True)
    distinct_code = Specializer(
        "_Distinct",
        distinct_entry._build_contexts(
            distinct_spec.tensor_meta,
            distinct_spec.scalar_dtypes,
            distinct_spec.constexpr_values,
            distinct_spec.per_func_dyn,
        ),
    ).specialize()
    assert distinct_code.count("_captured_memref_0 = pl.MemRef(pl.Mem.Vec)") == 1
    assert distinct_code.count("_captured_memref_1 = pl.MemRef(pl.Mem.Vec)") == 1
    assert isinstance(pl.parse(distinct_code), ir.Program)

    shared_after = _run_default_a5(shared_entry.specialize(), planner)
    distinct_after = _run_default_a5(distinct_entry.specialize(), planner)
    shared_aiv = next(f for f in shared_after.functions.values() if f.func_type == ir.FunctionType.AIV)
    distinct_aiv = next(f for f in distinct_after.functions.values() if f.func_type == ir.FunctionType.AIV)
    assert len(_collect_tile_allocs(shared_aiv)) == 1
    assert len(_collect_tile_allocs(distinct_aiv)) == 2


def test_captured_memref_slot_view_sub_offset_and_metadata_preserved():
    ring = pl.MemRef("named_ring", pl.Mem.Vec, slots=2, slot_bytes=2048)
    slot1 = ring[1]
    sub_hi = pl.MemRef(
        ring.base_,
        1024,
        0,
        is_pinned=True,
        slots=2,
        declared_space=pl.Mem.Vec,
        scope=pl.MemRefScope.Local,
        slot_bytes=2048,
    )[1]

    @pl.jit.incore(level=pl.Level.AIV)
    def kernel(out: pl.Out[pl.Tensor]):
        lo = slot1.tile([16, 16], pl.FP32)
        hi = sub_hi.tile([16, 16], pl.FP32)
        pl.tile.store(pl.tile.add(lo, hi), [0, 0], out)

    @pl.jit
    def entry(out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        kernel(out)
        return out

    spec, _ = entry._resolve_specialization((), {}, allow_signature_mode=True)
    code = Specializer(
        "_SlotAndOffset",
        entry._build_contexts(spec.tensor_meta, spec.scalar_dtypes, spec.constexpr_values, spec.per_func_dyn),
    ).specialize()
    expected_base = "_captured_memref_0 = pl.MemRef('named_ring', pl.Mem.Vec, slots=2, slot_bytes=2048)"
    assert code.count(expected_base) == 1
    assert "_captured_memref_0_v0 = pl.MemRef(_captured_memref_0.base_, 1024, 0, is_pinned=True" in code
    assert "_captured_memref_0[1]" in code
    assert "_captured_memref_0_v0[1]" in code

    prog = entry.specialize()
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    after_init = passes.init_mem_ref()(prog)
    aiv = next(f for f in after_init.functions.values() if f.func_type == ir.FunctionType.AIV)
    lo_mr = _find_var_memref(aiv, "lo")
    hi_mr = _find_var_memref(aiv, "hi")
    assert lo_mr.base_.same_as(hi_mr.base_)
    assert _const_int(lo_mr.byte_offset_) == 2048
    assert _const_int(hi_mr.byte_offset_) == 2048 + 1024
    assert lo_mr.slot_bytes_ == 2048 and hi_mr.slot_bytes_ == 2048


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_captured_memref_cross_group_isolation(planner: passes.MemoryPlanner):
    @pl.jit.incore(level=pl.Level.AIV)
    def produce_captured(a: pl.Tensor):
        patch: pl.Tile[
            [32, 32],
            pl.BF16,
            pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
        ] = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
        dst_tile = _MOD_SHARED_RING[0].tile([32, 32], pl.BF16)
        _written = pl.tile.assemble(dst_tile, patch, [0, 0])

    @pl.jit.incore(level=pl.Level.AIC)
    def consume_captured(a: pl.Tensor, out: pl.Out[pl.Tensor]):
        shared = _MOD_SHARED_RING[0].tile([32, 32], pl.BF16)
        rhs = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        lhs_l = pl.tile.move(shared, target_memory=pl.Mem.Left)
        rhs_r = pl.tile.move(rhs, target_memory=pl.Mem.Right)
        pl.tile.store(pl.tile.matmul(lhs_l, rhs_r), [0, 0], out)

    @pl.jit.incore(level=pl.Level.CORE_GROUP)
    def group1(a: pl.Tensor, out: pl.Out[pl.Tensor]):
        produce_captured(a)
        consume_captured(a, out)

    @pl.jit.incore(level=pl.Level.CORE_GROUP)
    def group2(a: pl.Tensor, out: pl.Out[pl.Tensor]):
        produce_captured(a)
        consume_captured(a, out)

    @pl.jit
    def entry(
        a: pl.Tensor[[32, 32], pl.BF16],
        out1: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
        out2: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
    ):
        group1(a, out1)
        group2(a, out2)

    after = _run_default_a5(entry.specialize(), planner)
    groups = [f for f in after.functions.values() if f.func_type == ir.FunctionType.Group]
    assert len(groups) == 2
    group_shared_ids: list[str] = []
    seen_members: set[str] = set()
    for group in groups:
        aic, aiv = _group_member_callees(after, group)
        assert aic.name not in seen_members and aiv.name not in seen_members
        seen_members.update((aic.name, aiv.name))
        aic_ids = _collect_shared_ids(aic)
        aiv_ids = _collect_shared_ids(aiv)
        assert len(aic_ids) == 1 and len(aiv_ids) == 1
        assert aic_ids == aiv_ids
        group_shared_ids.append(aic_ids[0])
    # Each Group pairs its own AIC and AIV, and the two Groups stay isolated.
    assert len(set(group_shared_ids)) == 2


def test_captured_memref_eager_postponed_annotations_shadowing_and_collision(tmp_path: Path):
    # 1. Eager Tile annotation capturing a factory-local MemRef shared with body use.
    def make_eager_entry():
        ring = pl.MemRef(pl.Mem.Vec, slots=2)

        @pl.jit.inline
        def step(x: pl.Tile[[16, 16], pl.FP32, ring[0], pl.Mem.Vec]):
            y: pl.Tile[[16, 16], pl.FP32, ring[1], pl.Mem.Vec] = pl.tile.exp(x)
            return y

        @pl.jit.incore(level=pl.Level.AIV)
        def kernel(a: pl.Tensor, out: pl.Out[pl.Tensor]):
            # User local intentionally named _captured_memref_0 to test prefix collision avoidance.
            _captured_memref_0: pl.Tile[[16, 16], pl.FP32, ring[0], pl.Mem.Vec] = pl.tile.load(
                a, [0, 0], [16, 16], target_memory=pl.Mem.Vec
            )
            res = step(_captured_memref_0)
            pl.tile.store(res, [0, 0], out)

        @pl.jit
        def entry(
            a: pl.Tensor[[16, 16], pl.FP32],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ):
            kernel(a, out)
            return out

        return entry

    eager_entry = make_eager_entry()
    spec, _ = eager_entry._resolve_specialization((), {}, allow_signature_mode=True)
    eager_code = Specializer(
        "_EagerAnn",
        eager_entry._build_contexts(
            spec.tensor_meta, spec.scalar_dtypes, spec.constexpr_values, spec.per_func_dyn
        ),
    ).specialize()
    assert "__captured_memref_0 = pl.MemRef(pl.Mem.Vec, slots=2)" in eager_code
    assert "def step(self, x: pl.Tile[[16, 16], pl.FP32, __captured_memref_0[0], pl.Mem.Vec]):" in eager_code
    eager_after = _run_default_a5(eager_entry.specialize(), passes.MemoryPlanner.PYPTO)
    eager_aiv = next(f for f in eager_after.functions.values() if f.func_type == ir.FunctionType.AIV)
    assert len(_collect_tile_allocs(eager_aiv)) == 1

    # 2. Postponed annotations (`from __future__ import annotations`) in a separate module.
    postponed_file = tmp_path / "postponed_memref_case.py"
    postponed_file.write_text(
        """from __future__ import annotations
import pypto.language as pl

ring = pl.MemRef(pl.Mem.Vec, slots=2)

@pl.jit.inline
def step(x: pl.Tile[[16, 16], pl.FP32, ring[0], pl.Mem.Vec]):
    y: pl.Tile[[16, 16], pl.FP32, ring[1], pl.Mem.Vec] = pl.tile.exp(x)
    return y

@pl.jit.incore(level=pl.Level.AIV)
def kernel(a: pl.Tensor, out: pl.Out[pl.Tensor]):
    t: pl.Tile[[16, 16], pl.FP32, ring[0], pl.Mem.Vec] = pl.tile.load(
        a, [0, 0], [16, 16], target_memory=pl.Mem.Vec
    )
    res = step(t)
    pl.tile.store(res, [0, 0], out)

@pl.jit
def entry(
    a: pl.Tensor[[16, 16], pl.FP32],
    out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
):
    kernel(a, out)
    return out
""",
        encoding="utf-8",
    )
    mod = _load_tmp_module(postponed_file, "_pypto_test_postponed_memref")
    try:
        post_after = _run_default_a5(mod.entry.specialize(), passes.MemoryPlanner.PYPTO)
        post_aiv = next(f for f in post_after.functions.values() if f.func_type == ir.FunctionType.AIV)
        assert len(_collect_tile_allocs(post_aiv)) == 1
    finally:
        sys.modules.pop("_pypto_test_postponed_memref", None)

    # 3. Local declaration shadowing a module-level MemRef must remain local (not hoisted).
    @pl.jit.incore(level=pl.Level.AIV)
    def shadow_kernel(a: pl.Tensor, out: pl.Out[pl.Tensor]):
        _MOD_SHADOW_BUF = pl.MemRef(pl.Mem.Vec, slots=2)  # noqa: N806
        t: pl.Tile[[16, 16], pl.FP32, _MOD_SHADOW_BUF[0], pl.Mem.Vec] = pl.tile.load(
            a, [0, 0], [16, 16], target_memory=pl.Mem.Vec
        )
        pl.tile.store(t, [0, 0], out)

    @pl.jit
    def shadow_entry(
        a: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        shadow_kernel(a, out)
        return out

    sh_spec, _ = shadow_entry._resolve_specialization((), {}, allow_signature_mode=True)
    sh_code = Specializer(
        "_Shadow",
        shadow_entry._build_contexts(
            sh_spec.tensor_meta, sh_spec.scalar_dtypes, sh_spec.constexpr_values, sh_spec.per_func_dyn
        ),
    ).specialize()
    assert "_captured_memref_0" not in sh_code

    # 4. Eager Tile annotation combining a captured MemRef with a pl.constexpr slot override.
    def make_constexpr_slot_entry():
        SLOT = 0  # noqa: N806
        ring = pl.MemRef(pl.Mem.Vec, slots=2)

        @pl.jit.inline
        def step(SLOT: pl.constexpr, x: pl.Tile[[16, 16], pl.FP32, ring[SLOT], pl.Mem.Vec]):  # noqa: N803
            y: pl.Tile[[16, 16], pl.FP32, ring[SLOT], pl.Mem.Vec] = pl.tile.exp(x)
            return y

        @pl.jit.incore(level=pl.Level.AIV)
        def kernel(a: pl.Tensor, out: pl.Out[pl.Tensor]):
            t: pl.Tile[[16, 16], pl.FP32, ring[1], pl.Mem.Vec] = pl.tile.load(
                a, [0, 0], [16, 16], target_memory=pl.Mem.Vec
            )
            res = step(1, t)
            pl.tile.store(res, [0, 0], out)

        @pl.jit
        def entry(
            a: pl.Tensor[[16, 16], pl.FP32],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ):
            kernel(a, out)
            return out

        return entry

    cs_entry = make_constexpr_slot_entry()
    cs_after = _run_default_a5(cs_entry.specialize(), passes.MemoryPlanner.PYPTO)
    cs_aiv = next(f for f in cs_after.functions.values() if f.func_type == ir.FunctionType.AIV)
    assert len(_collect_tile_allocs(cs_aiv)) == 1
    assert _const_int(_find_var_memref(cs_aiv, "res").byte_offset_) == _const_int(
        _find_var_memref(cs_aiv, "t").byte_offset_
    )


def test_captured_memref_in_memory_cache_and_rebind_invalidation():
    global _mod_rebind_ring  # noqa: PLW0603

    # 1. Source hash & persistent digest invariance for fresh [0, 0] vs divergence for [0, 1].
    shared_a = _make_captured_inline_pair(shared=True)
    shared_b = _make_captured_inline_pair(shared=True)
    distinct_a = _make_captured_inline_pair(shared=False)
    assert shared_a._get_source_hash() == shared_b._get_source_hash()
    assert shared_a._persistent_source_digest() == shared_b._persistent_source_digest()
    assert shared_a._get_source_hash() != distinct_a._get_source_hash()
    assert shared_a._persistent_source_digest() != distinct_a._persistent_source_digest()

    # 2. Annotation-only factory-local MemRef (no body reference) splits cache on topology & slots.
    def make_ann_only(*, shared: bool, slots: int):
        r1 = pl.MemRef(pl.Mem.Vec, slots=slots)
        r2 = r1 if shared else pl.MemRef(pl.Mem.Vec, slots=slots)

        @pl.jit.inline
        def h1(x: pl.Tile[[16, 16], pl.FP32, r1[0], pl.Mem.Vec]):
            return x

        @pl.jit.inline
        def h2(x: pl.Tile[[16, 16], pl.FP32, r2[0], pl.Mem.Vec]):
            return x

        @pl.jit.incore(level=pl.Level.AIV)
        def k(a: pl.Tensor, out: pl.Out[pl.Tensor]):
            t = pl.tile.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
            pl.tile.store(h2(h1(t)), [0, 0], out)

        @pl.jit
        def entry(a: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
            k(a, out)
            return out

        return entry

    ann_s2_a = make_ann_only(shared=True, slots=2)
    ann_s2_b = make_ann_only(shared=True, slots=2)
    ann_d2 = make_ann_only(shared=False, slots=2)
    ann_s4 = make_ann_only(shared=True, slots=4)
    assert ann_s2_a._get_source_hash() == ann_s2_b._get_source_hash()
    assert ann_s2_a._persistent_source_digest() == ann_s2_b._persistent_source_digest()
    assert ann_s2_a._get_source_hash() != ann_d2._get_source_hash()
    assert ann_s2_a._persistent_source_digest() != ann_d2._persistent_source_digest()
    assert ann_s2_a._get_source_hash() != ann_s4._get_source_hash()
    assert ann_s2_a._persistent_source_digest() != ann_s4._persistent_source_digest()

    # 3. Real in-memory compile cache invalidation when rebinding module-level MemRef geometry.
    @pl.jit.incore(level=pl.Level.AIV)
    def prod(a: pl.Tensor):
        patch: pl.Tile[
            [32, 32],
            pl.BF16,
            pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
        ] = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
        dst_tile = _mod_rebind_ring[0].tile([32, 32], pl.BF16)
        _written = pl.tile.assemble(dst_tile, patch, [0, 0])

    @pl.jit.incore(level=pl.Level.AIC)
    def cons(a: pl.Tensor, out: pl.Out[pl.Tensor]):
        shared = _mod_rebind_ring[0].tile([32, 32], pl.BF16)
        rhs = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        lhs_l = pl.tile.move(shared, target_memory=pl.Mem.Left)
        rhs_r = pl.tile.move(rhs, target_memory=pl.Mem.Right)
        pl.tile.store(pl.tile.matmul(lhs_l, rhs_r), [0, 0], out)

    @pl.jit.incore(level=pl.Level.CORE_GROUP)
    def grp(a: pl.Tensor, out: pl.Out[pl.Tensor]):
        prod(a)
        cons(a, out)

    @pl.jit
    def rebind_entry(
        a: pl.Tensor[[32, 32], pl.BF16],
        out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
    ):
        grp(a, out)
        return out

    backend.reset_for_testing()
    cfg = _a5_sim_config(cache_config=CacheConfig(enabled=False))
    saved = _mod_rebind_ring
    try:
        _mod_rebind_ring = pl.MemRef(pl.Mem.Mat, slots=2, scope=pl.MemRefScope.Group)
        c_2slot = rebind_entry.compile(config=cfg)

        _mod_rebind_ring = pl.MemRef(pl.Mem.Mat, slots=4, scope=pl.MemRefScope.Group)
        c_4slot = rebind_entry.compile(config=cfg)
        assert c_4slot is not c_2slot

        _mod_rebind_ring = pl.MemRef(pl.Mem.Mat, slots=2, scope=pl.MemRefScope.Group, slot_bytes=4096)
        c_bytes = rebind_entry.compile(config=cfg)
        assert c_bytes is not c_2slot and c_bytes is not c_4slot

        # Fresh object with identical geometry must hit the cached c_2slot entry.
        _mod_rebind_ring = pl.MemRef(pl.Mem.Mat, slots=2, scope=pl.MemRefScope.Group)
        assert rebind_entry.compile(config=cfg) is c_2slot
    finally:
        _mod_rebind_ring = saved


@pytest.mark.ptoas_compile
def test_captured_memref_persistent_cache_hit_and_topology_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # A persistent entry packages kernel_config.py, which PTO-only emission omits.
    if find_ptoas_binary() is None:
        pytest.skip("Persistent artifact packaging requires PTOAS")
    interface = ModuleType("simpler.task_interface")
    setattr(interface, "ArgDirection", Enum("ArgDirection", "IN OUT INOUT SCALAR"))
    monkeypatch.setitem(sys.modules, "simpler.task_interface", interface)
    monkeypatch.setattr(
        "pypto.jit._persistent.capture_toolchain",
        lambda *_: ToolchainIdentity("1" * 64, "1" * 64, "1" * 64, "1" * 64, "1" * 64),
    )
    backend.reset_for_testing()

    cache_cfg = CacheConfig(enabled=True, root=tmp_path / "persistent_cache")
    cfg = _a5_sim_config(cache_config=cache_cfg)

    # First [0, 0] build misses and publishes.
    e_shared_1 = _make_captured_inline_pair(shared=True)
    before = cache_stats()
    e_shared_1.compile(config=cfg)
    after_first = cache_stats()
    assert after_first.generation_builds == before.generation_builds + 1
    assert after_first.misses == before.misses + 1

    # Fresh JITFunction + fresh pl.MemRef (new id() and unique_id) with same [0, 0] hits disk cache.
    e_shared_2 = _make_captured_inline_pair(shared=True)
    restored_shared = e_shared_2.compile(config=cfg)
    after_hit = cache_stats()
    assert restored_shared.program is None
    assert after_hit.generation_builds == after_first.generation_builds
    assert after_hit.generated_hits == after_first.generated_hits + 1

    # Distinct [0, 1] topology with identical geometry must MISS and compile separately.
    e_distinct_1 = _make_captured_inline_pair(shared=False)
    e_distinct_1.compile(config=cfg)
    after_distinct = cache_stats()
    assert after_distinct.generation_builds == after_hit.generation_builds + 1
    assert after_distinct.misses == after_hit.misses + 1

    # Second fresh [0, 1] invocation hits the [0, 1] persistent entry.
    e_distinct_2 = _make_captured_inline_pair(shared=False)
    restored_distinct = e_distinct_2.compile(config=cfg)
    after_distinct_hit = cache_stats()
    assert restored_distinct.program is None
    assert after_distinct_hit.generation_builds == after_distinct.generation_builds
    assert after_distinct_hit.generated_hits == after_distinct.generated_hits + 1


def test_top_level_jit_rejects_memref_arguments_and_parameters():
    import torch  # noqa: PLC0415

    ring = pl.MemRef(pl.Mem.Vec, slots=2)
    sample = torch.empty((16, 16), dtype=torch.float32)

    @pl.jit
    def bad_param(a: pl.Tensor[[16, 16], pl.FP32], dst: pl.MemRef):
        _t = dst[0].tile([16, 16], pl.FP32)

    for call in (
        lambda: bad_param.compile(),
        lambda: bad_param.lower(),
        lambda: bad_param.specialize(),
        lambda: bad_param.specialize_program(),
        lambda: bad_param.compile(sample, ring),
        lambda: bad_param.compile(sample, 123),
        lambda: bad_param.lower(sample, dst=ring),
    ):
        with pytest.raises(TypeError, match="top-level @pl.jit entry"):
            call()

    @pl.jit
    def plain_entry(a: pl.Tensor[[16, 16], pl.FP32], b: pl.Tensor[[16, 16], pl.FP32]):
        return a

    with pytest.raises(TypeError, match="top-level @pl.jit entry"):
        plain_entry.compile(sample, ring)
    with pytest.raises(TypeError, match="top-level @pl.jit entry"):
        plain_entry.compile(a=sample, b=ring)
    with pytest.raises(TypeError, match="top-level @pl.jit entry"):
        plain_entry.compile(b=ring)
    with pytest.raises(TypeError, match="top-level @pl.jit entry"):
        plain_entry.specialize_program(annotations={"b": pl.MemRef})
    with pytest.raises(TypeError, match="top-level @pl.jit entry"):
        plain_entry.specialize_program(annotations={"b": "pl.MemRef"})

    @pl.jit
    def constexpr_entry(a: pl.Tensor[[16, 16], pl.FP32], cfg: pl.constexpr):
        return a

    with pytest.raises(TypeError, match="top-level @pl.jit entry"):
        constexpr_entry.compile(sample, ring)
    with pytest.raises(TypeError, match="top-level @pl.jit entry"):
        constexpr_entry.compile(cfg=ring)

    @pl.jit.inline
    def bad_constexpr_dep(a: pl.Tensor, cfg: pl.constexpr):
        return a

    @pl.jit.incore(level=pl.Level.AIV)
    def bad_caller(a: pl.Tensor):
        local_ring = pl.MemRef(pl.Mem.Vec)
        bad_constexpr_dep(a, local_ring)

    @pl.jit
    def bad_caller_entry(a: pl.Tensor[[16, 16], pl.FP32]):
        bad_caller(a)

    with pytest.raises(TypeError, match="no compile-time value"):
        bad_caller_entry.specialize()


def test_jit_rejects_local_scoped_memref_across_group_boundary():
    @pl.jit.incore(level=pl.Level.AIC)
    def aic(dst: pl.MemRef):
        _t = dst.tile([16, 16], pl.FP32)

    @pl.jit.incore(level=pl.Level.CORE_GROUP)
    def grp(a: pl.Tensor):
        mr = pl.MemRef(pl.Mem.Mat, scope=pl.MemRefScope.Local)
        aic(mr)

    @pl.jit
    def entry(a: pl.Tensor[[16, 16], pl.FP32]):
        grp(a)

    with pytest.raises(ParserTypeError, match="Local-scoped pl.MemRef"):
        entry.specialize()


def test_captured_memref_in_tensor_and_distributed_tensor_annotations():
    """Declared pinned MemRef handles in Tensor and DistributedTensor annotations specialize and parse."""
    gm_buf = pl.MemRef("gm_buf", pl.Mem.DDR)

    @pl.jit.incore(level=pl.Level.AIV)
    def produce_tensor(x: pl.Tensor) -> pl.Tuple[pl.Tensor[[16, 16], pl.FP32, gm_buf]]:
        y: pl.Tensor[[16, 16], pl.FP32, pl.TensorLayout.ND, gm_buf] = pl.create_tensor([16, 16], pl.FP32)
        t = pl.tile.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
        pl.tile.store(t, [0, 0], y)
        return (y,)

    @pl.jit
    def tensor_entry(x: pl.Tensor[[16, 16], pl.FP32]):
        _t = pl.submit(produce_tensor, x)

    spec, _ = tensor_entry._resolve_specialization((), {}, allow_signature_mode=True)
    code = Specializer(
        "_TensorCapturedMemRef",
        tensor_entry._build_contexts(
            spec.tensor_meta, spec.scalar_dtypes, spec.constexpr_values, spec.per_func_dyn
        ),
    ).specialize()
    assert "_captured_memref_0 = pl.MemRef('gm_buf', pl.Mem.DDR)" in code
    assert "-> pl.Tuple[pl.Tensor[[16, 16], pl.FP32, _captured_memref_0]]:" in code
    assert "pl.Tensor[[16, 16], pl.FP32, pl.TensorLayout.ND, _captured_memref_0]" in code

    prog = tensor_entry.specialize()
    callee = prog.get_function("produce_tensor")
    assert callee is not None
    ret_tuple = callee.return_types[0]
    assert isinstance(ret_tuple, ir.TupleType) and len(ret_tuple.types) == 1
    ret_t = ret_tuple.types[0]
    assert isinstance(ret_t, ir.TensorType) and ret_t.memref is not None
    assert ret_t.memref.is_pinned_ and ret_t.memref.base_.name_hint == "gm_buf"
    y_stmt = next(
        stmt
        for stmt in _body_stmts(callee.body)
        if isinstance(stmt, ir.AssignStmt) and stmt.var.name_hint == "y"
    )
    assert isinstance(y_stmt.var.type, ir.TensorType) and y_stmt.var.type.memref is not None
    assert y_stmt.var.type.memref.base_.same_as(ret_t.memref.base_)

    # Also verify DistributedTensor 3-arg and 4-arg annotations with hoisted captured handles.
    @pl.jit.incore(level=pl.Level.AIV)
    def dist_helper(
        x: pld.DistributedTensor,
    ) -> pl.Tuple[pld.DistributedTensor[[16, 16], pl.FP32, pl.TensorLayout.NZ, gm_buf]]:
        y: pld.DistributedTensor[[16, 16], pl.FP32, gm_buf] = x
        return (y,)

    @pl.jit
    def dist_entry(x: pld.DistributedTensor[[16, 16], pl.FP32]):
        _t = pl.submit(dist_helper, x)

    d_spec, _ = dist_entry._resolve_specialization((), {}, allow_signature_mode=True)
    d_code = Specializer(
        "_DistTensorCapturedMemRef",
        dist_entry._build_contexts(
            d_spec.tensor_meta, d_spec.scalar_dtypes, d_spec.constexpr_values, d_spec.per_func_dyn
        ),
    ).specialize()
    assert "_captured_memref_0 = pl.MemRef('gm_buf', pl.Mem.DDR)" in d_code
    assert "pld.DistributedTensor[[16, 16], pl.FP32, " in d_code
    assert ", _captured_memref_0]]:" in d_code
    assert "pld.DistributedTensor[[16, 16], pl.FP32, _captured_memref_0]" in d_code

    d_prog = dist_entry.specialize()
    d_callee = d_prog.get_function("dist_helper")
    assert d_callee is not None
    d_ret_tuple = d_callee.return_types[0]
    assert isinstance(d_ret_tuple, ir.TupleType) and len(d_ret_tuple.types) == 1
    d_ret = d_ret_tuple.types[0]
    assert isinstance(d_ret, ir.DistributedTensorType) and d_ret.memref is not None
    assert d_ret.tensor_view is not None and d_ret.tensor_view.layout == ir.TensorLayout.NZ
    assert d_ret.memref.is_pinned_ and d_ret.memref.base_.name_hint == "gm_buf"
    d_y = next(
        stmt
        for stmt in _body_stmts(d_callee.body)
        if isinstance(stmt, ir.AssignStmt) and stmt.var.name_hint == "y"
    )
    assert isinstance(d_y.var.type, ir.DistributedTensorType) and d_y.var.type.memref is not None
    assert d_y.var.type.memref.base_.same_as(d_ret.memref.base_)

    # Direct @pl.program parsing also accepts declared handles inside pl.Out[pl.Tensor[...]].
    direct_out = pl.parse_program("""
import pypto.language as pl

gm_out = pl.MemRef("gm_out", pl.Mem.DDR)

@pl.program
class DirectOutTensorMemRef:
    @pl.function(type=pl.FunctionType.AIV)
    def k(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32, gm_out]]):
        pass
""")
    out_fn = direct_out.get_function("k")
    assert out_fn is not None
    out_t = out_fn.params[0].type
    assert isinstance(out_t, ir.TensorType) and out_t.memref is not None
    assert out_t.memref.is_pinned_ and out_t.memref.base_.name_hint == "gm_out"

    # Non-MemRef values in the 3rd or 4th slot keep existing layout/validation behavior.
    for bad_src, pattern in (
        (
            """
import pypto.language as pl
bad_slot = 123
@pl.program
class BadThird:
    @pl.function(type=pl.FunctionType.AIV)
    def k(self, x: pl.Tensor[[16, 16], pl.FP32, bad_slot]):
        pass
""",
            "TensorLayout",
        ),
        (
            """
import pypto.language as pl
bad_slot = 123
@pl.program
class BadFourth:
    @pl.function(type=pl.FunctionType.AIV)
    def k(self, x: pl.Tensor[[16, 16], pl.FP32, pl.TensorLayout.ND, bad_slot]):
        pass
""",
            "4th argument must be pl.MemRef",
        ),
        (
            """
import pypto.language as pl
import pypto.language.distributed as pld
bad_slot = 123
@pl.program
class BadDistFourth:
    @pl.function(type=pl.FunctionType.AIV)
    def k(self, x: pld.DistributedTensor[[16, 16], pl.FP32, pl.TensorLayout.ND, bad_slot]):
        pass
""",
            "4th argument must be pl.MemRef",
        ),
    ):
        with pytest.raises(ParserTypeError, match=pattern):
            pl.parse(bad_src)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
