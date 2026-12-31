# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Group-scoped L1 and UB allocations in Tile IR on Ascend950."""

from pathlib import Path
from typing import Any

import pypto
import pypto.language as pl
import pytest
from pypto import backend, ir, passes
from pypto.backend import BackendType
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.language.diagnostics import InvalidOperationError

from .storage_test_utils import without_call_memrefs

_A5_MAT_BYTES = 524288  # 512 KiB L1
_A5_VEC_BYTES = 245760  # 240 KiB UB
_TILE_ALLOC = ir.get_op("tile.alloc").name


def _run_to_pass(
    program: ir.Program,
    last_pass: str | None = None,
    *,
    planner: passes.MemoryPlanner = passes.MemoryPlanner.PYPTO,
    instruments: list[Any] | None = None,
) -> ir.Program:
    """Run the Default pass strategy up to and including ``last_pass`` (or full pipeline if ``None``)."""
    with passes.PassContext(instruments or [], memory_planner=planner, enable_buffer_ir=False):
        manager = PassManager(OptimizationStrategy.Default)
        stop = manager.pass_names.index(last_pass) + 1 if last_pass is not None else len(manager.passes)
        pipeline = passes.PassPipeline()
        for pass_obj in manager.passes[:stop]:
            pipeline.add_pass(pass_obj)
        return pipeline.run(program)


def _patch_declared_memrefs(
    program: ir.Program,
    overrides: dict[tuple[str, str], dict[str, Any]],
) -> ir.Program:
    """Return a copy of ``program`` with selected ``ir.MemRef`` fields overridden.

    ``overrides`` maps ``(func_name, memref_base_name)`` to any subset of
    ``base``, ``declared_space``, ``scope``, ``slot_bytes``, and ``byte_offset`` (int).
    Uses the integer ``byte_offset`` overload of ``ir.MemRef`` so ``is_pinned_``
    is preserved faithfully (the ``Expr`` overload hardcodes ``is_pinned=False``).
    Preserves each function's ``param_directions`` when rebuilding ``ir.Function``.
    """

    def rebuild_memref(old_mr: ir.MemRef, rule: dict[str, Any]) -> ir.MemRef:
        if "byte_offset" in rule:
            byte_offset = int(rule["byte_offset"])
        else:
            assert isinstance(old_mr.byte_offset_, ir.ConstInt), (
                f"expected constant byte_offset_ on '{old_mr.name_hint}', "
                f"got {type(old_mr.byte_offset_).__name__}"
            )
            byte_offset = int(old_mr.byte_offset_.value)
        return ir.MemRef(
            rule.get("base", old_mr.base_),
            byte_offset,
            old_mr.size_,
            old_mr.span,
            old_mr.is_pinned_,
            old_mr.slot_count_,
            old_mr.slot_index_,
            rule.get("declared_space", old_mr.declared_space_),
            rule.get("scope", old_mr.scope_),
            rule.get("slot_bytes", old_mr.slot_bytes_),
        )

    def rebuild_type(old_type: ir.Type, rule: dict[str, Any]) -> ir.Type:
        assert isinstance(old_type, ir.TileType) and old_type.memref is not None
        return ir.TileType(
            old_type.shape,
            old_type.dtype,
            memref=rebuild_memref(old_type.memref, rule),
            tile_view=old_type.tile_view,
            memory_space=old_type.memory_space,
        )

    def rewrite_func(func: ir.Function) -> ir.Function:
        var_map: list[tuple[ir.Var, ir.Var]] = []
        matching_keys = {base for fn_name, base in overrides if fn_name == func.name}
        if not matching_keys:
            return func

        def rewrite_stmt(stmt: ir.Stmt) -> ir.Stmt:
            if isinstance(stmt, ir.SeqStmts):
                return ir.SeqStmts([rewrite_stmt(child) for child in stmt.stmts], stmt.span)
            if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.var.type, ir.TileType):
                mr = stmt.var.type.memref
                if mr is not None and mr.base_.name_hint in matching_keys:
                    rule = overrides[(func.name, mr.base_.name_hint)]
                    new_type = rebuild_type(stmt.var.type, rule)
                    new_var = ir.Var(stmt.var.name_hint, new_type, stmt.var.span)
                    var_map.append((stmt.var, new_var))
                    new_value = stmt.value
                    if isinstance(stmt.value, ir.Call) and isinstance(stmt.value.type, ir.TileType):
                        val_mr = stmt.value.type.memref
                        val_type = rebuild_type(stmt.value.type, rule) if val_mr is not None else new_type
                        new_value = ir.Call(
                            stmt.value.op,
                            stmt.value.args,
                            dict(stmt.value.kwargs),
                            stmt.value.attrs,
                            val_type,
                            stmt.value.span,
                        )
                    return ir.AssignStmt(new_var, new_value, stmt.span)
            return stmt

        new_body = rewrite_stmt(func.body)
        if var_map:
            new_body = ir.substitute_stmt(new_body, var_map)
        return ir.Function(
            func.name,
            list(zip(func.params, func.param_directions)),
            func.return_types,
            new_body,
            func.span,
            func.func_type,
            func.level,
            func.role,
            func.attrs,
            func.requires_runtime_binding,
            func.ir_stage,
        )

    new_funcs = [rewrite_func(func) for func in program.functions.values()]
    return ir.Program(new_funcs, program.name, program.span)


def _alloc_stmts(func: ir.Function) -> list[ir.AssignStmt]:
    """Return all ``tile.alloc`` assignment statements in ``func``."""
    return [
        stmt
        for stmt in ir.flatten_to_stmts(func.body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _TILE_ALLOC
    ]


def _alloc_call(stmt: ir.AssignStmt) -> ir.Call:
    """Return the ``ir.Call`` RHS of an alloc ``AssignStmt``."""
    assert isinstance(stmt.value, ir.Call)
    return stmt.value


def _alloc_by_shared_id(func: ir.Function, shared_id: str) -> ir.AssignStmt:
    """Return the unique ``tile.alloc`` carrying ``shared_id`` in ``func``."""
    matches = [stmt for stmt in _alloc_stmts(func) if _alloc_call(stmt).kwargs.get("shared_id") == shared_id]
    assert len(matches) == 1, (
        f"expected 1 alloc for shared_id={shared_id!r} in {func.name}, got {len(matches)}"
    )
    return matches[0]


def _walk_stmts(stmt: ir.Stmt):
    """Yield every statement in ``stmt``, recursing into nested control-flow bodies."""
    for child in ir.flatten_to_stmts(stmt):
        yield child
        if isinstance(child, ir.ForStmt):
            yield from _walk_stmts(child.body.stmts)
        elif isinstance(child, ir.IfStmt):
            yield from _walk_stmts(child.then_body.stmts)
            if child.has_else():
                yield from _walk_stmts(child.else_body.stmts)


def _tile_memref(func: ir.Function, var_name: str) -> ir.MemRef:
    """Return the ``ir.MemRef`` attached to ``var_name`` (or its SSA-renamed ``__ssa_v0``) in ``func``."""
    candidates = (var_name, f"{var_name}__ssa_v0")
    for stmt in _walk_stmts(func.body):
        if isinstance(stmt, ir.AssignStmt) and stmt.var.name_hint in candidates:
            assert isinstance(stmt.var.type, ir.TileType) and stmt.var.type.memref is not None
            return stmt.var.type.memref
    raise AssertionError(f"tile assignment {var_name!r} not found in {func.name}")


def _const_int(expr: ir.Expr) -> int:
    assert isinstance(expr, ir.ConstInt), f"expected ConstInt, got {type(expr).__name__}"
    return int(expr.value)


def _reserve_buffer_range(func: ir.Function, name: str) -> tuple[int, int]:
    """Return the resolved ``[addr, addr + size)`` byte range of a normalized reserved ``tile.alloc``."""
    for stmt in ir.flatten_to_stmts(func.body):
        if (
            isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == _TILE_ALLOC
            and stmt.value.kwargs.get("shared_id") == name
            and not stmt.value.kwargs.get("is_remote", False)
        ):
            base = int(stmt.value.kwargs["addr"])
            size = _const_int(stmt.value.args[1])
            return base, base + size
    raise AssertionError(f"reserved tile.alloc {name!r} not found in {func.name}")


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_group_allocation_after_reserved_mat(planner):
    """Only the Cube reserves L1. Both types must reflect its chosen address."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def cube(self):
            _res: pl.Ptr = pl.system.reserve_buffer(name="weights", size=1024)
            _weights = pl.tile.from_buffer(_res, [16, 16], pl.FP16)
            _owner: pl.Tile[[16, 16], pl.FP16, pl.MemRef("data"), pl.Mem.Mat] = pl.tile.create(
                [16, 16], pl.FP16, target_memory=pl.Mem.Mat
            )

        @pl.function(type=pl.FunctionType.AIV)
        def vector(self):
            _peer: pl.Tile[[16, 16], pl.FP16, pl.MemRef("data"), pl.Mem.Mat] = pl.tile.create(
                [16, 16], pl.FP16, target_memory=pl.Mem.Mat
            )

        @pl.function(type=pl.FunctionType.Group)
        def group(self):
            self.cube()
            self.vector()

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIC)
        def cube(self):
            data: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 512, pinned=True, shared_id="group::data")
            _res: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 1024, pinned=True, shared_id="weights", addr=0)
            _weights: pl.Tile[[16, 16], pl.FP16, pl.MemRef(_res, pl.const(0, pl.INDEX), 512), pl.Mem.Mat] = (
                pl.tile.from_buffer(_res, [16, 16], pl.FP16)
            )
            _owner: pl.Tile[
                [16, 16], pl.FP16, pl.MemRef(data, 1024, 512, scope=pl.MemRefScope.Group), pl.Mem.Mat
            ] = pl.tile.create([16, 16], pl.FP16, target_memory=pl.Mem.Mat)

        @pl.function(type=pl.FunctionType.AIV)
        def vector(self):
            data: pl.Ptr = pl.tile.alloc(
                pl.Mem.Mat, 512, pinned=True, shared_id="group::data", is_remote=True
            )
            _peer: pl.Tile[
                [16, 16], pl.FP16, pl.MemRef(data, 1024, 512, scope=pl.MemRefScope.Group), pl.Mem.Mat
            ] = pl.tile.create([16, 16], pl.FP16, target_memory=pl.Mem.Mat)

        @pl.function(type=pl.FunctionType.Group)
        def group(self):
            self.cube()
            self.vector()

    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
        After = passes.allocate_memory_addr()(passes.init_mem_ref()(Before))
    ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))


def _build_reverse_size_program(
    *, explicit_group: bool, reserve_owner_bytes: int = 0, reserve_owner_base: int | None = None
) -> ir.Program:
    """Build an AIC/AIV Group where ``z_act_l1`` is forced to a non-zero L1 base.

    ``a_big_l1`` (256 KiB) and ``z_act_l1`` (128 KiB) both carry 512 B cross-core
    ``Mat`` alignment, so ``SpaceFootprint::OrderBuffers`` places ``a_big_l1`` at
    base 0 (or after any reserve) and ``z_act_l1`` at 262144 (or higher). Any
    peer bug that defaults to 0 or lays out AIV independently will disagree.
    """
    base_arg = f", base={reserve_owner_base}" if reserve_owner_base is not None else ""
    reserve_line = (
        f'        _res = pl.system.reserve_buffer(name="custom_l1", size={reserve_owner_bytes}{base_arg})\n'
        if reserve_owner_bytes > 0
        else ""
    )
    program = pl.parse_program(f"""
import pypto.language as pl

a_big_l1 = pl.MemRef("a_big_l1", slots=2)
z_act_l1 = pl.MemRef("z_act_l1", slots=2)

@pl.program
class ReverseSizeGroup:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(
        self,
        w_in: pl.Tensor[[64, 128], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
{reserve_line}        weight: pl.Tile[[64, 128], pl.FP32, pl.Mem.Mat] = pl.tile.load(
            w_in, [0, 0], [64, 128], target_memory=pl.Mem.Mat
        )
        big0: pl.Tile[[128, 256], pl.FP32, a_big_l1[0], pl.Mem.Mat] = pl.tile.create(
            [128, 256], pl.FP32, target_memory=pl.Mem.Mat
        )
        slot0: pl.Tile[[128, 128], pl.FP32, z_act_l1[0], pl.Mem.Mat] = pl.tile.create(
            [128, 128], pl.FP32, target_memory=pl.Mem.Mat
        )
        slot1: pl.Tile[[128, 128], pl.FP32, z_act_l1[1], pl.Mem.Mat] = pl.tile.create(
            [128, 128], pl.FP32, target_memory=pl.Mem.Mat
        )
        lhs = pl.tile.move(pl.tile.slice(weight, [16, 16], [0, 0]), target_memory=pl.Mem.Left)
        rhs0 = pl.tile.move(pl.tile.slice(big0, [16, 16], [0, 0]), target_memory=pl.Mem.Right)
        rhs1 = pl.tile.move(pl.tile.slice(slot0, [16, 16], [0, 0]), target_memory=pl.Mem.Right)
        rhs2 = pl.tile.move(pl.tile.slice(slot1, [16, 16], [0, 0]), target_memory=pl.Mem.Right)
        acc0 = pl.tile.matmul(lhs, rhs0)
        acc1 = pl.tile.matmul_acc(acc0, lhs, rhs1)
        acc2 = pl.tile.matmul_acc(acc1, lhs, rhs2)
        pl.tile.store(acc2, [0, 0], out)

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(
        self,
        big_in: pl.Tensor[[128, 256], pl.FP32],
        a_in: pl.Tensor[[128, 128], pl.FP32],
    ):
        aiv_big0: pl.Tile[[128, 256], pl.FP32, a_big_l1[0], pl.Mem.Mat] = pl.tile.load(
            big_in, [0, 0], [128, 256], target_memory=pl.Mem.Mat
        )
        aiv_slot0: pl.Tile[[128, 128], pl.FP32, z_act_l1[0], pl.Mem.Mat] = pl.tile.load(
            a_in, [0, 0], [128, 128], target_memory=pl.Mem.Mat
        )
        aiv_slot1: pl.Tile[[128, 128], pl.FP32, z_act_l1[1], pl.Mem.Mat] = pl.tile.load(
            a_in, [0, 0], [128, 128], target_memory=pl.Mem.Mat
        )

    @pl.function(type=pl.FunctionType.Group)
    def grp(
        self,
        w_in: pl.Tensor[[64, 128], pl.FP32],
        big_in: pl.Tensor[[128, 256], pl.FP32],
        a_in: pl.Tensor[[128, 128], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        self.aic(w_in, out)
        self.aiv(big_in, a_in)
""")
    if not explicit_group:
        return program
    return _patch_declared_memrefs(
        program,
        {
            ("aic", "a_big_l1"): {"declared_space": pl.Mem.Mat, "scope": ir.MemRefScope.Group},
            ("aiv", "a_big_l1"): {"declared_space": pl.Mem.Mat, "scope": ir.MemRefScope.Group},
            ("aic", "z_act_l1"): {"declared_space": pl.Mem.Mat, "scope": ir.MemRefScope.Group},
            ("aiv", "z_act_l1"): {"declared_space": pl.Mem.Mat, "scope": ir.MemRefScope.Group},
        },
    )


@pytest.mark.parametrize("explicit_group", [True, False], ids=["explicit_group", "legacy_unowned_bridge"])
def test_reverse_size_alignment_matches_owner_nonzero_base(explicit_group: bool):
    """Peer AIV must mirror AIC's non-zero 256 KiB offset, not coincide at address 0."""
    program = _build_reverse_size_program(explicit_group=explicit_group)
    orig_aic = program.get_function("aic")
    orig_aiv = program.get_function("aiv")
    assert orig_aic is not None and orig_aiv is not None
    assert list(orig_aic.param_directions) == [ir.ParamDirection.In, ir.ParamDirection.Out]
    assert list(orig_aiv.param_directions) == [ir.ParamDirection.In, ir.ParamDirection.In]

    after = _run_to_pass(program, "AllocateMemoryAddr")

    aic = after.get_function("aic")
    aiv = after.get_function("aiv")
    assert aic is not None and aiv is not None

    aic_alloc = _alloc_by_shared_id(aic, "grp::z_act_l1")
    aiv_alloc = _alloc_by_shared_id(aiv, "grp::z_act_l1")
    aic_call = _alloc_call(aic_alloc)
    aiv_call = _alloc_call(aiv_alloc)
    assert not aic_call.kwargs.get("is_remote", False)
    assert aiv_call.kwargs.get("is_remote") is True
    assert _const_int(aic_call.args[1]) == 131072
    assert _const_int(aiv_call.args[1]) == 131072

    # a_big_l1 (256 KiB) and z_act_l1 (128 KiB) are both 512 B-aligned Mat owners,
    # so SpaceFootprint::OrderBuffers places a_big_l1 at 0 and z_act_l1 at 262144.
    big_owner = _const_int(_tile_memref(aic, "big0").byte_offset_)
    big_peer = _const_int(_tile_memref(aiv, "aiv_big0").byte_offset_)
    assert big_owner == big_peer == 0
    owner_base = _const_int(_tile_memref(aic, "slot0").byte_offset_)
    peer_base = _const_int(_tile_memref(aiv, "aiv_slot0").byte_offset_)
    assert owner_base > 0
    assert owner_base == peer_base == 262144
    assert owner_base % 512 == 0
    assert _const_int(_tile_memref(aic, "slot1").byte_offset_) == owner_base + 65536
    assert _const_int(_tile_memref(aiv, "aiv_slot1").byte_offset_) == peer_base + 65536
    assert _const_int(_tile_memref(aic, "weight").byte_offset_) == 393216


def test_bidirectional_unified_slots_ub_compact_and_remote_written(tmp_path: Path):
    """Bidirectional L1/UB sharing keeps UB 32B-aligned and infers remote writes."""
    # AIV UB budget check (245760 B = 240 KiB on A5):
    #   compact_epi: 3 * 41216 = 123648 B (41216 = 1288 * 32 B, NOT 512 B aligned!)
    #   local_ub:    30464 * 4 = 121856 B
    #   out_tile:    64 * 4    =    256 B
    #   total:                   245760 B (100.0% of A5 UB)
    # Rounding compact_epi up to 512 B (41472 B) would yield 246528 B > 245760 B (OOM).
    assert 3 * 41216 + 30464 * 4 + 64 * 4 == 245760 == _A5_VEC_BYTES
    assert 3 * 41472 + 30464 * 4 + 64 * 4 == 246528 > _A5_VEC_BYTES

    program = pl.parse_program("""
import pypto.language as pl

act_l1 = pl.MemRef("act_l1", slots=2)
compact_epi = pl.MemRef("compact_epi", slots=3)

@pl.program
class BidirGroup:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(
        self,
        rhs_in: pl.Tensor[[64, 32], pl.FP32],
    ):
        a_l1: pl.Tile[[32, 64], pl.FP32, act_l1[0], pl.Mem.Mat] = pl.tile.create(
            [32, 64], pl.FP32, target_memory=pl.Mem.Mat
        )
        b_l1: pl.Tile[[64, 32], pl.FP32, pl.Mem.Mat] = pl.tile.load(
            rhs_in, [0, 0], [64, 32], target_memory=pl.Mem.Mat
        )
        lhs = pl.tile.move(a_l1, target_memory=pl.Mem.Left)
        rhs = pl.tile.move(b_l1, target_memory=pl.Mem.Right)
        acc = pl.tile.matmul(lhs, rhs)
        epi_dst: pl.Tile[[32, 32], pl.FP32, compact_epi[1], pl.Mem.Vec] = pl.tile.create(
            [32, 32], pl.FP32, target_memory=pl.Mem.Vec
        )
        pl.tpush_to_aiv(acc, split=0, dst=epi_dst, aiv_subblockid=0)

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(
        self,
        src_bf16: pl.Tensor[[32, 32], pl.BF16],
        out: pl.Out[pl.Tensor[[1, 64], pl.FP32]],
    ):
        patch: pl.Tile[
            [32, 32],
            pl.BF16,
            pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
        ] = pl.tile.load(src_bf16, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
        a_base: pl.Tile[[32, 64], pl.BF16, act_l1[0], pl.Mem.Mat] = pl.tile.create(
            [32, 64], pl.BF16, target_memory=pl.Mem.Mat
        )
        _written = pl.tile.assemble(a_base, patch, [0, 0])

        local_ub = pl.tile.full([30464], dtype=pl.FP32, value=1.0)
        epi_1: pl.Tile[[10304], pl.FP32, compact_epi[1], pl.Mem.Vec] = pl.tile.create(
            [10304], pl.FP32, target_memory=pl.Mem.Vec
        )
        out_tile = pl.tile.create([64], pl.FP32, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            # No manual pl.tile.mark_remote_written: InitMemRef and codegen preconditions
            # must infer remote initialization from AIC's tile.tpush_to_aiv_direct.
            r_epi = pl.reg.load(epi_1, lanes=64)
            r_loc = pl.reg.load(local_ub, lanes=64)
            r_sum = pl.reg.add(r_epi, r_loc)
            mask = pl.reg.full_mask(lanes=64)
            out_tile = pl.reg.store(out_tile, 0, r_sum, mask)
        pl.tile.store(pl.tile.reshape(out_tile, [1, 64]), [0, 0], out)

    @pl.function(type=pl.FunctionType.Group)
    def grp(
        self,
        rhs_in: pl.Tensor[[64, 32], pl.FP32],
        src_bf16: pl.Tensor[[32, 32], pl.BF16],
        out: pl.Out[pl.Tensor[[1, 64], pl.FP32]],
    ):
        self.aic(rhs_in)
        self.aiv(src_bf16, out)
""")
    program = _patch_declared_memrefs(
        program,
        {
            ("aic", "act_l1"): {"declared_space": pl.Mem.Mat, "scope": ir.MemRefScope.Group},
            ("aiv", "act_l1"): {
                "declared_space": pl.Mem.Mat,
                "scope": ir.MemRefScope.Group,
                # Non-512B explicit slot capacity forces L1 alignment rounding to 8704 B (>= 512 B aligned).
                "slot_bytes": 8200,
            },
            ("aic", "compact_epi"): {"declared_space": pl.Mem.Vec, "scope": ir.MemRefScope.Group},
            ("aiv", "compact_epi"): {"declared_space": pl.Mem.Vec, "scope": ir.MemRefScope.Group},
        },
    )

    after_alloc = _run_to_pass(program, "AllocateMemoryAddr")
    aic = after_alloc.get_function("aic")
    aiv = after_alloc.get_function("aiv")
    assert aic is not None and aiv is not None

    # Direction 1 (AIV -> AIC, Mem.Mat): heterogeneous BF16/FP32 unified and >= 512 B aligned.
    aic_l1_alloc = _alloc_by_shared_id(aic, "grp::act_l1")
    aiv_l1_alloc = _alloc_by_shared_id(aiv, "grp::act_l1")
    aic_l1_call = _alloc_call(aic_l1_alloc)
    aiv_l1_call = _alloc_call(aiv_l1_alloc)
    assert not aic_l1_call.kwargs.get("is_remote", False)
    assert aiv_l1_call.kwargs.get("is_remote") is True
    l1_total = _const_int(aic_l1_call.args[1])
    assert l1_total == _const_int(aiv_l1_call.args[1])
    l1_slot_size = l1_total // 2
    assert l1_slot_size == 8704
    assert l1_slot_size >= 512 and l1_slot_size % 512 == 0
    assert _const_int(_tile_memref(aic, "a_l1").byte_offset_) == _const_int(
        _tile_memref(aiv, "a_base").byte_offset_
    )

    # Direction 2 (AIC -> AIV, Mem.Vec): 41216 B stays strictly 32 B aligned (NOT bumped to 512 B).
    aic_ub_alloc = _alloc_by_shared_id(aic, "grp::compact_epi")
    aiv_ub_alloc = _alloc_by_shared_id(aiv, "grp::compact_epi")
    aic_ub_call = _alloc_call(aic_ub_alloc)
    aiv_ub_call = _alloc_call(aiv_ub_alloc)
    assert aic_ub_call.kwargs.get("is_remote") is True
    assert not aiv_ub_call.kwargs.get("is_remote", False)
    ub_total = _const_int(aiv_ub_call.args[1])
    assert ub_total == _const_int(aic_ub_call.args[1]) == 3 * 41216
    assert ub_total // 3 == 41216
    assert 41216 % 512 != 0

    aic_epi1_addr = _const_int(_tile_memref(aic, "epi_dst").byte_offset_)
    aiv_epi1_addr = _const_int(_tile_memref(aiv, "epi_1").byte_offset_)
    assert aic_epi1_addr == aiv_epi1_addr
    assert aic_epi1_addr - 41216 >= 0

    # End-to-end compile through VerifyVFInfrastructureCodegenPreconditions and PTO codegen.
    # Pass the planner via PassContext because tests/ut/conftest.py wraps tests in one.
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        ir.compile(
            program,
            output_dir=str(tmp_path),
            backend_type=BackendType.Ascend950,
            skip_ptoas=True,
        )
    pto_files = list(tmp_path.rglob("*.pto"))
    assert pto_files, f"expected generated .pto files under {tmp_path}"
    combined_pto = "\n".join(path.read_text() for path in pto_files)
    assert "pto.reserve_buffer" not in combined_pto


@pytest.mark.parametrize("in_group", [False, True], ids=["standalone", "group_missing_owner"])
def test_reject_orphan_group_aiv_mat(in_group: bool):
    """AIV Group-scoped Mem.Mat without a matching AIC owner must be rejected."""
    if in_group:
        program = pl.parse_program("""
import pypto.language as pl

orphan_l1 = pl.MemRef("orphan_l1", slots=2)

@pl.program
class OrphanAivInGroup:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self, x: pl.Tensor[[32, 32], pl.FP32]):
        _w = pl.tile.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Mat)

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self, x: pl.Tensor[[32, 32], pl.FP32]):
        _p: pl.Tile[[32, 32], pl.FP32, orphan_l1[0], pl.Mem.Mat] = pl.tile.load(
            x, [0, 0], [32, 32], target_memory=pl.Mem.Mat
        )

    @pl.function(type=pl.FunctionType.Group)
    def grp(self, x: pl.Tensor[[32, 32], pl.FP32]):
        self.aic(x)
        self.aiv(x)
""")
        expected = "no matching declaration in owner kernel"
    else:
        program = pl.parse_program("""
import pypto.language as pl

orphan_l1 = pl.MemRef("orphan_l1", slots=2)

@pl.program
class OrphanAivStandalone:
    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self, x: pl.Tensor[[32, 32], pl.FP32]):
        _p: pl.Tile[[32, 32], pl.FP32, orphan_l1[0], pl.Mem.Mat] = pl.tile.load(
            x, [0, 0], [32, 32], target_memory=pl.Mem.Mat
        )
""")
        expected = "not part of any pl.group"

    program = _patch_declared_memrefs(
        program,
        {("aiv", "orphan_l1"): {"declared_space": pl.Mem.Mat, "scope": ir.MemRefScope.Group}},
    )
    with pytest.raises(ValueError, match=expected):
        passes.init_mem_ref()(program)


@pytest.mark.parametrize("in_group", [False, True], ids=["standalone", "group_missing_owner"])
def test_reject_orphan_group_aic_vec(in_group: bool):
    """AIC Group-scoped Mem.Vec without a matching AIV owner must be rejected."""
    if in_group:
        program = pl.parse_program("""
import pypto.language as pl

orphan_ub = pl.MemRef("orphan_ub", slots=2)

@pl.program
class OrphanAicInGroup:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self):
        _p: pl.Tile[[32, 32], pl.FP32, orphan_ub[0], pl.Mem.Vec] = pl.tile.create(
            [32, 32], pl.FP32, target_memory=pl.Mem.Vec
        )

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self, x: pl.Tensor[[32, 32], pl.FP32]):
        _w = pl.tile.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Vec)

    @pl.function(type=pl.FunctionType.Group)
    def grp(self, x: pl.Tensor[[32, 32], pl.FP32]):
        self.aic()
        self.aiv(x)
""")
        expected = "no matching declaration in owner kernel"
    else:
        program = pl.parse_program("""
import pypto.language as pl

orphan_ub = pl.MemRef("orphan_ub", slots=2)

@pl.program
class OrphanAicStandalone:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self):
        _p: pl.Tile[[32, 32], pl.FP32, orphan_ub[0], pl.Mem.Vec] = pl.tile.create(
            [32, 32], pl.FP32, target_memory=pl.Mem.Vec
        )
""")
        expected = "not part of any pl.group"

    program = _patch_declared_memrefs(
        program,
        {("aic", "orphan_ub"): {"declared_space": pl.Mem.Vec, "scope": ir.MemRefScope.Group}},
    )
    with pytest.raises(ValueError, match=expected):
        passes.init_mem_ref()(program)


def test_reject_slot_count_mismatch():
    """AIC and AIV declaring different slot counts for one shared name must fail."""
    program = pl.parse_program("""
import pypto.language as pl

ring_aic = pl.MemRef("ring", slots=2)
ring_aiv = pl.MemRef("ring", slots=3)

@pl.program
class SlotMismatchGroup:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self, x: pl.Tensor[[32, 32], pl.FP32]):
        _a: pl.Tile[[32, 32], pl.FP32, ring_aic[0], pl.Mem.Mat] = pl.tile.load(
            x, [0, 0], [32, 32], target_memory=pl.Mem.Mat
        )

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self, x: pl.Tensor[[32, 32], pl.FP32]):
        _b: pl.Tile[[32, 32], pl.FP32, ring_aiv[0], pl.Mem.Mat] = pl.tile.load(
            x, [0, 0], [32, 32], target_memory=pl.Mem.Mat
        )

    @pl.function(type=pl.FunctionType.Group)
    def grp(self, x: pl.Tensor[[32, 32], pl.FP32]):
        self.aic(x)
        self.aiv(x)
""")
    program = _patch_declared_memrefs(
        program,
        {
            ("aic", "ring"): {"declared_space": pl.Mem.Mat, "scope": ir.MemRefScope.Group},
            ("aiv", "ring"): {"declared_space": pl.Mem.Mat, "scope": ir.MemRefScope.Group},
        },
    )
    with pytest.raises(ValueError, match="mismatched slot counts"):
        passes.init_mem_ref()(program)


@pytest.mark.parametrize("space", [pl.Mem.Left, pl.Mem.Acc], ids=["Left", "Acc"])
def test_reject_non_shareable_space(space: ir.MemorySpace):
    """Only Mat (L1) and Vec (UB) allow ``MemRefScope.Group``."""
    space_name = "Left" if space == pl.Mem.Left else "Acc"
    program = pl.parse_program(f"""
import pypto.language as pl

bad = pl.MemRef("bad", slots=2)

@pl.program
class BadSpaceGroup:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self):
        _t: pl.Tile[[16, 16], pl.FP32, bad[0], pl.Mem.{space_name}] = pl.tile.create(
            [16, 16], pl.FP32, target_memory=pl.Mem.{space_name}
        )

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self, x: pl.Tensor[[16, 16], pl.FP32]):
        _u = pl.tile.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Vec)

    @pl.function(type=pl.FunctionType.Group)
    def grp(self, x: pl.Tensor[[16, 16], pl.FP32]):
        self.aic()
        self.aiv(x)
""")
    program = _patch_declared_memrefs(
        program,
        {("aic", "bad"): {"declared_space": space, "scope": ir.MemRefScope.Group}},
    )
    with pytest.raises(ValueError, match="only supports Mat \\(L1\\) and Vec \\(UB\\)"):
        passes.init_mem_ref()(program)


def test_reject_offset_plus_view_exceeds_slot_bytes():
    """A sub-offset plus tile view exceeding ``slot_bytes`` must be rejected."""
    program = _build_reverse_size_program(explicit_group=True)
    # slot0 is 65536 B; offset 1024 + 65536 = 66560 B > slot_bytes (65536 B).
    program = _patch_declared_memrefs(
        program,
        {
            ("aic", "z_act_l1"): {
                "declared_space": pl.Mem.Mat,
                "scope": ir.MemRefScope.Group,
                "byte_offset": 1024,
                "slot_bytes": 65536,
            },
        },
    )
    with pytest.raises(ValueError, match="exceeds declared slot_bytes"):
        passes.init_mem_ref()(program)


def test_reject_ptoas_memory_planner():
    """Cross-core MemRef cannot run when PTOAS owns local memory planning."""
    program = _build_reverse_size_program(explicit_group=True)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PTOAS):
        with pytest.raises(ValueError, match="memory_planner=PTOAS"):
            passes.init_mem_ref()(program)


def test_reject_ascend910_backend():
    """Targets requiring GM pipe buffering (A2/A3) must reject cross-core MemRef."""
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    program = _build_reverse_size_program(explicit_group=True)
    with pytest.raises(ValueError, match="Ascend950/A5"):
        passes.init_mem_ref()(program)


def test_reject_kernel_in_two_groups():
    """A member kernel using cross-core MemRef may belong to at most one Group."""
    program = pl.parse_program("""
import pypto.language as pl

act_l1 = pl.MemRef("act_l1", slots=2)

@pl.program
class SharedAcrossTwoGroups:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self, x: pl.Tensor[[32, 32], pl.FP32]):
        _a: pl.Tile[[32, 32], pl.FP32, act_l1[0], pl.Mem.Mat] = pl.tile.load(
            x, [0, 0], [32, 32], target_memory=pl.Mem.Mat
        )

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self, x: pl.Tensor[[32, 32], pl.FP32]):
        _b: pl.Tile[[32, 32], pl.FP32, act_l1[0], pl.Mem.Mat] = pl.tile.load(
            x, [0, 0], [32, 32], target_memory=pl.Mem.Mat
        )

    @pl.function(type=pl.FunctionType.Group)
    def grp1(self, x: pl.Tensor[[32, 32], pl.FP32]):
        self.aic(x)
        self.aiv(x)
""")
    # Construct a second Group directly in IR. The DSL gives each Group its own members.
    group = program.get_function("grp1")
    assert group is not None
    x = ir.Var("x", group.params[0].type, group.span)
    body, _ = ir.deep_clone(group.body, [(group.params[0], x)])
    other = ir.Function("grp2", [x], [], body, group.span, ir.FunctionType.Group)
    program = ir.Program([*program.functions.values(), other], program.name, program.span)
    program = _patch_declared_memrefs(
        program,
        {
            ("aic", "act_l1"): {"declared_space": pl.Mem.Mat, "scope": ir.MemRefScope.Group},
            ("aiv", "act_l1"): {"declared_space": pl.Mem.Mat, "scope": ir.MemRefScope.Group},
        },
    )
    with pytest.raises(ValueError, match="multiple pl.group functions"):
        passes.init_mem_ref()(program)


@pytest.mark.parametrize("scope", [ir.MemRefScope.Local, ir.MemRefScope.Group])
def test_pairing_requires_shared_base_in_ir(scope: ir.MemRefScope):
    """The DSL binds explicit names. Rebuilding a peer with a fresh same-named base breaks the link."""
    program = pl.parse_program(f"""
import pypto.language as pl

@pl.program
class Pair:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self):
        dst: pl.Tile[[16, 16], pl.FP16, pl.MemRef("mbox", scope=pl.MemRefScope.{scope.name}), pl.Mem.Vec] = (
            pl.tile.create([16, 16], pl.FP16, target_memory=pl.Mem.Vec)
        )

    @pl.function(type=pl.FunctionType.AIV)
    def vector(self):
        msg: pl.Tile[[16, 16], pl.FP16, pl.MemRef("mbox", scope=pl.MemRefScope.{scope.name}), pl.Mem.Vec] = (
            pl.tile.create([16, 16], pl.FP16, target_memory=pl.Mem.Vec)
        )

    @pl.function(type=pl.FunctionType.Group)
    def group(self):
        self.cube()
        self.vector()
""")
    cube = program.get_function("cube")
    vector = program.get_function("vector")
    assert cube is not None and vector is not None
    assert _tile_memref(cube, "dst").base_.same_as(_tile_memref(vector, "msg").base_)
    expected = passes.init_mem_ref()(program)
    common = ir.Var("mbox", ir.PtrType(), program.span)
    paired = _patch_declared_memrefs(
        program, {(name, "mbox"): {"base": common} for name in ("cube", "vector")}
    )
    ir.assert_structural_equal(passes.init_mem_ref()(paired), expected)
    separate = _patch_declared_memrefs(program, {("cube", "mbox"): {"base": common}})
    with pytest.raises(ValueError, match="no matching declaration in owner kernel"):
        passes.init_mem_ref()(separate)


def test_reject_implicit_shared_owner_in_multiple_groups():
    """An ordinary owner becomes group-specific when a peer references it."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def cube(self):
            _owner: pl.Tile[[16, 16], pl.FP16, pl.MemRef("data"), pl.Mem.Mat] = pl.tile.create(
                [16, 16], pl.FP16, target_memory=pl.Mem.Mat
            )

        @pl.function(type=pl.FunctionType.AIV)
        def peer(self):
            _peer: pl.Tile[[16, 16], pl.FP16, pl.MemRef("data"), pl.Mem.Mat] = pl.tile.create(
                [16, 16], pl.FP16, target_memory=pl.Mem.Mat
            )

        @pl.function(type=pl.FunctionType.AIV)
        def other(self):
            _local = pl.tile.full([16, 16], dtype=pl.FP16, value=0.0)

        @pl.function(type=pl.FunctionType.Group)
        def first(self):
            self.cube()
            self.peer()

    # Bypass DSL specialization so both Groups intentionally call the very same owner.
    span = Before.span
    calls: list[ir.Stmt] = [
        ir.EvalStmt(ir.Call(ir.GlobalVar(name), [], span), span) for name in ("cube", "other")
    ]
    second = ir.Function("second", [], [], ir.SeqStmts(calls, span), span, ir.FunctionType.Group)
    program = ir.Program([*Before.functions.values(), second], Before.name, span)
    with pytest.raises(ValueError, match="cube.*multiple pl.group functions"):
        passes.init_mem_ref()(program)


@pytest.mark.parametrize("explicit_group", [True, False])
def test_reject_misaligned_mat_view(explicit_group):
    program = _build_reverse_size_program(explicit_group=explicit_group)
    program = _patch_declared_memrefs(program, {("aiv", "z_act_l1"): {"byte_offset": 32}})
    with pytest.raises(ValueError, match="aligned to 512 bytes"):
        passes.init_mem_ref()(program)


def _run_dsa_rp_alloc(program: ir.Program) -> ir.Program:
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        after = passes.allocate_memory_addr()(
            passes.materialize_semantic_aliases()(passes.init_mem_ref()(program))
        )
        props = passes.IRPropertySet()
        props.insert(passes.IRProperty.AllocatedMemoryAddr)
        passes.run_verifier(props)(after)
    return after


@pytest.mark.parametrize("explicit_group", [True, False])
def test_dsa_rp_reverse_size_matches_owner_and_aligns_mat(explicit_group: bool):
    """Under DSA_RP, owner and peer must share the exact 512 B-aligned Mat base address."""
    program = _build_reverse_size_program(explicit_group=explicit_group)
    after = _run_dsa_rp_alloc(program)

    aic = after.get_function("aic")
    aiv = after.get_function("aiv")
    assert aic is not None and aiv is not None

    aic_big = _const_int(_tile_memref(aic, "big0").byte_offset_)
    owner_s0 = _const_int(_tile_memref(aic, "slot0").byte_offset_)
    peer_s0 = _const_int(_tile_memref(aiv, "aiv_slot0").byte_offset_)
    owner_s1 = _const_int(_tile_memref(aic, "slot1").byte_offset_)
    peer_s1 = _const_int(_tile_memref(aiv, "aiv_slot1").byte_offset_)

    assert owner_s0 == peer_s0
    assert owner_s1 == peer_s1
    assert owner_s0 % 512 == 0
    assert owner_s1 - owner_s0 == 65536
    # Shared ring must not overlap the owner's 256 KiB private L1 buffer.
    assert owner_s0 + 131072 <= aic_big or aic_big + 262144 <= owner_s0


def test_dsa_rp_normal_size_owner_with_larger_shared_ring():
    """Under DSA_RP, cross-core owner and peer agree even when the shared ring is largest."""
    program = pl.parse_program("""
import pypto.language as pl

big_ring = pl.MemRef("big_ring", slots=2)
small_priv = pl.MemRef("small_priv")

@pl.program
class NormalSizeGroup:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self, rhs_in: pl.Tensor[[64, 64], pl.FP32], out: pl.Out[pl.Tensor[[64, 64], pl.FP32]]):
        priv: pl.Tile[[32, 64], pl.FP32, small_priv, pl.Mem.Mat] = pl.tile.load(
            rhs_in, [0, 0], [32, 64], target_memory=pl.Mem.Mat
        )
        r0: pl.Tile[[64, 64], pl.FP32, big_ring[0], pl.Mem.Mat] = pl.tile.create(
            [64, 64], pl.FP32, target_memory=pl.Mem.Mat
        )
        r1: pl.Tile[[64, 64], pl.FP32, big_ring[1], pl.Mem.Mat] = pl.tile.create(
            [64, 64], pl.FP32, target_memory=pl.Mem.Mat
        )
        lhs = pl.tile.move(r0, target_memory=pl.Mem.Left)
        rhs = pl.tile.move(r1, target_memory=pl.Mem.Right)
        acc = pl.tile.matmul(lhs, rhs)
        pl.tile.store(acc, [0, 0], out)
        _keep = priv

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self, src_bf16: pl.Tensor[[32, 32], pl.BF16]):
        patch: pl.Tile[
            [32, 32],
            pl.BF16,
            pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
        ] = pl.tile.load(src_bf16, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
        dst0: pl.Tile[[64, 64], pl.BF16, big_ring[0], pl.Mem.Mat] = pl.tile.create(
            [64, 64], pl.BF16, target_memory=pl.Mem.Mat
        )
        _w0 = pl.tile.assemble(dst0, patch, [0, 0])

    @pl.function(type=pl.FunctionType.Group)
    def grp(
        self,
        rhs_in: pl.Tensor[[64, 64], pl.FP32],
        src_bf16: pl.Tensor[[32, 32], pl.BF16],
        out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
    ):
        self.aic(rhs_in, out)
        self.aiv(src_bf16)
""")
    program = _patch_declared_memrefs(
        program,
        {
            ("aic", "big_ring"): {"declared_space": pl.Mem.Mat, "scope": ir.MemRefScope.Group},
            ("aiv", "big_ring"): {"declared_space": pl.Mem.Mat, "scope": ir.MemRefScope.Group},
            ("aic", "small_priv"): {"declared_space": pl.Mem.Mat},
        },
    )
    after = _run_dsa_rp_alloc(program)
    aic = after.get_function("aic")
    aiv = after.get_function("aiv")
    assert aic is not None and aiv is not None
    owner_s0 = _const_int(_tile_memref(aic, "r0").byte_offset_)
    peer_s0 = _const_int(_tile_memref(aiv, "dst0").byte_offset_)
    priv_addr = _const_int(_tile_memref(aic, "priv").byte_offset_)
    assert owner_s0 == peer_s0
    assert owner_s0 % 512 == 0
    assert owner_s0 + 32768 <= priv_addr or priv_addr + 8192 <= owner_s0


def test_dsa_rp_bidirectional_ub_compact_32b():
    """Under DSA_RP, bidirectional L1+UB sharing keeps UB 32 B aligned within 240 KiB."""
    program = pl.parse_program("""
import pypto.language as pl

act_l1 = pl.MemRef("act_l1", slots=2)
compact_epi = pl.MemRef("compact_epi", slots=3)

@pl.program
class DsaBidirGroup:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self, rhs_in: pl.Tensor[[64, 32], pl.FP32]):
        a_l1: pl.Tile[[32, 64], pl.FP32, act_l1[0], pl.Mem.Mat] = pl.tile.create(
            [32, 64], pl.FP32, target_memory=pl.Mem.Mat
        )
        b_l1: pl.Tile[[64, 32], pl.FP32, pl.Mem.Mat] = pl.tile.load(
            rhs_in, [0, 0], [64, 32], target_memory=pl.Mem.Mat
        )
        lhs = pl.tile.move(a_l1, target_memory=pl.Mem.Left)
        rhs = pl.tile.move(b_l1, target_memory=pl.Mem.Right)
        acc = pl.tile.matmul(lhs, rhs)
        epi_dst: pl.Tile[[32, 32], pl.FP32, compact_epi[1], pl.Mem.Vec] = pl.tile.create(
            [32, 32], pl.FP32, target_memory=pl.Mem.Vec
        )
        pl.tpush_to_aiv(acc, split=0, dst=epi_dst, aiv_subblockid=0)

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self, src_bf16: pl.Tensor[[32, 32], pl.BF16], out: pl.Out[pl.Tensor[[1, 64], pl.FP32]]):
        patch: pl.Tile[
            [32, 32],
            pl.BF16,
            pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
        ] = pl.tile.load(src_bf16, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
        a_base: pl.Tile[[32, 64], pl.BF16, act_l1[0], pl.Mem.Mat] = pl.tile.create(
            [32, 64], pl.BF16, target_memory=pl.Mem.Mat
        )
        _written = pl.tile.assemble(a_base, patch, [0, 0])

        local_ub = pl.tile.full([30464], dtype=pl.FP32, value=1.0)
        epi_1: pl.Tile[[10304], pl.FP32, compact_epi[1], pl.Mem.Vec] = pl.tile.create(
            [10304], pl.FP32, target_memory=pl.Mem.Vec
        )
        out_tile = pl.tile.create([64], pl.FP32, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            r_epi = pl.reg.load(epi_1, lanes=64)
            r_loc = pl.reg.load(local_ub, lanes=64)
            r_sum = pl.reg.add(r_epi, r_loc)
            mask = pl.reg.full_mask(lanes=64)
            out_tile = pl.reg.store(out_tile, 0, r_sum, mask)
        pl.tile.store(pl.tile.reshape(out_tile, [1, 64]), [0, 0], out)

    @pl.function(type=pl.FunctionType.Group)
    def grp(
        self,
        rhs_in: pl.Tensor[[64, 32], pl.FP32],
        src_bf16: pl.Tensor[[32, 32], pl.BF16],
        out: pl.Out[pl.Tensor[[1, 64], pl.FP32]],
    ):
        self.aic(rhs_in)
        self.aiv(src_bf16, out)
""")
    program = _patch_declared_memrefs(
        program,
        {
            ("aic", "act_l1"): {"declared_space": pl.Mem.Mat, "scope": ir.MemRefScope.Group},
            ("aiv", "act_l1"): {
                "declared_space": pl.Mem.Mat,
                "scope": ir.MemRefScope.Group,
                "slot_bytes": 8200,
            },
            ("aic", "compact_epi"): {"declared_space": pl.Mem.Vec, "scope": ir.MemRefScope.Group},
            ("aiv", "compact_epi"): {"declared_space": pl.Mem.Vec, "scope": ir.MemRefScope.Group},
        },
    )
    after = _run_dsa_rp_alloc(program)
    aic = after.get_function("aic")
    aiv = after.get_function("aiv")
    assert aic is not None and aiv is not None

    aic_l1_call = _alloc_call(_alloc_by_shared_id(aic, "grp::act_l1"))
    aiv_l1_call = _alloc_call(_alloc_by_shared_id(aiv, "grp::act_l1"))
    assert _const_int(aic_l1_call.args[1]) == _const_int(aiv_l1_call.args[1]) == 2 * 8704
    assert _const_int(_tile_memref(aic, "a_l1").byte_offset_) == _const_int(
        _tile_memref(aiv, "a_base").byte_offset_
    )
    assert _const_int(_tile_memref(aic, "a_l1").byte_offset_) % 512 == 0

    aic_ub_call = _alloc_call(_alloc_by_shared_id(aic, "grp::compact_epi"))
    aiv_ub_call = _alloc_call(_alloc_by_shared_id(aiv, "grp::compact_epi"))
    assert _const_int(aic_ub_call.args[1]) == _const_int(aiv_ub_call.args[1]) == 3 * 41216
    assert _const_int(_tile_memref(aic, "epi_dst").byte_offset_) == _const_int(
        _tile_memref(aiv, "epi_1").byte_offset_
    )
    assert _const_int(_tile_memref(aiv, "epi_1").byte_offset_) % 32 == 0


def test_dsa_rp_reserve_buffer_shifts_owner_and_peer():
    """Owner ``system.reserve_buffer`` under DSA_RP does not overlap owner/peer shared L1 tiles."""
    program = _build_reverse_size_program(explicit_group=True, reserve_owner_bytes=65536)
    after = _run_dsa_rp_alloc(program)
    aic = after.get_function("aic")
    aiv = after.get_function("aiv")
    assert aic is not None and aiv is not None
    res_start, res_end = _reserve_buffer_range(aic, "custom_l1")
    assert res_end - res_start == 65536
    big_owner = _const_int(_tile_memref(aic, "big0").byte_offset_)
    owner_base = _const_int(_tile_memref(aic, "slot0").byte_offset_)
    peer_base = _const_int(_tile_memref(aiv, "aiv_slot0").byte_offset_)
    assert big_owner + 262144 <= res_start or res_end <= big_owner
    assert owner_base == peer_base
    assert owner_base + 131072 <= res_start or res_end <= owner_base
    assert owner_base % 512 == 0


def test_dsa_rp_unaligned_reserve_buffer_and_fallback_capacity():
    """Unaligned ``reserve_buffer`` plus 512 B Mat alignment fits both with and without ``pool_caps``."""
    program = _build_reverse_size_program(explicit_group=True, reserve_owner_bytes=32)

    after_backend = _run_dsa_rp_alloc(program)
    aic_be = after_backend.get_function("aic")
    aiv_be = after_backend.get_function("aiv")
    assert aic_be is not None and aiv_be is not None
    owner_be = _const_int(_tile_memref(aic_be, "slot0").byte_offset_)
    peer_be = _const_int(_tile_memref(aiv_be, "aiv_slot0").byte_offset_)
    assert owner_be == peer_be >= 512
    assert owner_be % 512 == 0

    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        prepared = passes.memory_reuse()(
            passes.materialize_semantic_aliases()(passes.init_mem_ref()(program))
        )
    backend.reset_for_testing()
    try:
        with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
            after_fallback = passes.allocate_memory_addr()(prepared)
            props = passes.IRPropertySet()
            props.insert(passes.IRProperty.AllocatedMemoryAddr)
            passes.run_verifier(props)(after_fallback)
    finally:
        backend.reset_for_testing()

    aic_fb = after_fallback.get_function("aic")
    aiv_fb = after_fallback.get_function("aiv")
    assert aic_fb is not None and aiv_fb is not None
    owner_fb = _const_int(_tile_memref(aic_fb, "slot0").byte_offset_)
    peer_fb = _const_int(_tile_memref(aiv_fb, "aiv_slot0").byte_offset_)
    assert owner_fb == peer_fb >= 512
    assert owner_fb % 512 == 0


def test_dsa_rp_remote_only_peer_backfills_cleanly():
    """A peer kernel with zero local buffers still backfills remote addresses under DSA_RP."""
    program = pl.parse_program("""
import pypto.language as pl

mailbox = pl.MemRef("mailbox", slots=2)

@pl.program
class RemoteOnlyPeer:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self, rhs_in: pl.Tensor[[32, 32], pl.FP32]):
        a_l1: pl.Tile[[32, 32], pl.FP32, pl.Mem.Mat] = pl.tile.load(
            rhs_in, [0, 0], [32, 32], target_memory=pl.Mem.Mat
        )
        lhs = pl.tile.move(a_l1, target_memory=pl.Mem.Left)
        rhs = pl.tile.move(a_l1, target_memory=pl.Mem.Right)
        acc = pl.tile.matmul(lhs, rhs)
        dst: pl.Tile[[32, 32], pl.FP32, mailbox[1], pl.Mem.Vec] = pl.tile.create(
            [32, 32], pl.FP32, target_memory=pl.Mem.Vec
        )
        pl.tpush_to_aiv(acc, split=0, dst=dst, aiv_subblockid=0)

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self, out: pl.Out[pl.Tensor[[32, 32], pl.FP32]]):
        local_ub = pl.tile.full([32, 32], dtype=pl.FP32, value=0.0)
        mb0: pl.Tile[[32, 32], pl.FP32, mailbox[0], pl.Mem.Vec] = pl.tile.create(
            [32, 32], pl.FP32, target_memory=pl.Mem.Vec
        )
        mb1: pl.Tile[[32, 32], pl.FP32, mailbox[1], pl.Mem.Vec] = pl.tile.create(
            [32, 32], pl.FP32, target_memory=pl.Mem.Vec
        )
        pl.tile.store(mb1, [0, 0], out)
        _k0 = local_ub
        _k1 = mb0

    @pl.function(type=pl.FunctionType.Group)
    def grp(self, rhs_in: pl.Tensor[[32, 32], pl.FP32], out: pl.Out[pl.Tensor[[32, 32], pl.FP32]]):
        self.aic(rhs_in)
        self.aiv(out)
""")
    program = _patch_declared_memrefs(
        program,
        {
            ("aic", "mailbox"): {"declared_space": pl.Mem.Vec, "scope": ir.MemRefScope.Group},
            ("aiv", "mailbox"): {"declared_space": pl.Mem.Vec, "scope": ir.MemRefScope.Group},
        },
    )
    after = _run_dsa_rp_alloc(program)
    aic = after.get_function("aic")
    aiv = after.get_function("aiv")
    assert aic is not None and aiv is not None
    # AIC has zero local Vec allocations; its only Vec tile is the remote mailbox proxy.
    assert _const_int(_tile_memref(aic, "dst").byte_offset_) == _const_int(
        _tile_memref(aiv, "mb1").byte_offset_
    )
    assert _const_int(_tile_memref(aic, "dst").byte_offset_) % 32 == 0


def test_reserve_buffer_shifts_owner_and_peer_without_overlap():
    """Owner's ``system.reserve_buffer`` must not overlap owner or peer shared L1 tiles."""
    program = _build_reverse_size_program(explicit_group=True, reserve_owner_bytes=65536)
    # Run the allocation sub-pipeline directly (matching test_allocate_memory_addr_pass.py):
    # ExpandMixedKernel rejects a standalone reserve_buffer with no matching pipe init.
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        after = passes.allocate_memory_addr()(
            passes.memory_reuse()(passes.materialize_semantic_aliases()(passes.init_mem_ref()(program)))
        )

    aic = after.get_function("aic")
    aiv = after.get_function("aiv")
    assert aic is not None and aiv is not None

    res_start, res_end = _reserve_buffer_range(aic, "custom_l1")
    assert res_end - res_start == 65536

    big_owner = _const_int(_tile_memref(aic, "big0").byte_offset_)
    big_peer = _const_int(_tile_memref(aiv, "aiv_big0").byte_offset_)
    owner_base = _const_int(_tile_memref(aic, "slot0").byte_offset_)
    peer_base = _const_int(_tile_memref(aiv, "aiv_slot0").byte_offset_)
    weight_addr = _const_int(_tile_memref(aic, "weight").byte_offset_)
    assert big_owner == big_peer
    assert owner_base == peer_base
    assert big_owner + 262144 <= res_start or res_end <= big_owner
    assert owner_base + 131072 <= res_start or res_end <= owner_base
    assert weight_addr + 32768 <= res_start or res_end <= weight_addr


def _build_dynamic_slot_program() -> ir.Program:
    program = pl.parse_program("""
import pypto.language as pl

a_big_l1 = pl.MemRef("a_big_l1", slots=2)
z_act_l1 = pl.MemRef("z_act_l1", slots=2)

@pl.program
class DynamicSlotGroup:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(
        self,
        slot: pl.Scalar[pl.INDEX],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        big0: pl.Tile[[128, 256], pl.FP32, a_big_l1[0], pl.Mem.Mat] = pl.tile.create(
            [128, 256], pl.FP32, target_memory=pl.Mem.Mat
        )
        act_slot: pl.Tile[[128, 128], pl.FP32, z_act_l1[slot], pl.Mem.Mat] = pl.tile.create(
            [128, 128], pl.FP32, target_memory=pl.Mem.Mat
        )
        lhs = pl.tile.move(pl.tile.slice(big0, [16, 16], [0, 0]), target_memory=pl.Mem.Left)
        rhs = pl.tile.move(pl.tile.slice(act_slot, [16, 16], [0, 0]), target_memory=pl.Mem.Right)
        pl.tile.store(pl.tile.matmul(lhs, rhs), [0, 0], out)

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(
        self,
        big_in: pl.Tensor[[128, 256], pl.FP32],
        a_in: pl.Tensor[[128, 128], pl.FP32],
        slot: pl.Scalar[pl.INDEX],
    ):
        _big0: pl.Tile[[128, 256], pl.FP32, a_big_l1[0], pl.Mem.Mat] = pl.tile.load(
            big_in, [0, 0], [128, 256], target_memory=pl.Mem.Mat
        )
        aiv_slot: pl.Tile[[128, 128], pl.FP32, z_act_l1[slot], pl.Mem.Mat] = pl.tile.load(
            a_in, [0, 0], [128, 128], target_memory=pl.Mem.Mat
        )

    @pl.function(type=pl.FunctionType.Group)
    def grp(
        self,
        big_in: pl.Tensor[[128, 256], pl.FP32],
        a_in: pl.Tensor[[128, 128], pl.FP32],
        slot: pl.Scalar[pl.INDEX],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        self.aic(slot, out)
        self.aiv(big_in, a_in, slot)
""")
    return _patch_declared_memrefs(
        program,
        {
            ("aic", "a_big_l1"): {"declared_space": pl.Mem.Mat, "scope": ir.MemRefScope.Group},
            ("aiv", "a_big_l1"): {"declared_space": pl.Mem.Mat, "scope": ir.MemRefScope.Group},
            ("aic", "z_act_l1"): {"declared_space": pl.Mem.Mat, "scope": ir.MemRefScope.Group},
            ("aiv", "z_act_l1"): {"declared_space": pl.Mem.Mat, "scope": ir.MemRefScope.Group},
        },
    )


def _unpack_dynamic_slot_addr(offset: ir.Expr) -> tuple[int, str, int]:
    """Extract ``(base_addr, index_name, slot_size)`` from ``Add(base, Mul(slot, stride))``."""
    assert isinstance(offset, ir.Add), f"expected Add(base, Mul(slot, stride)), got {type(offset).__name__}"
    assert isinstance(offset.right, ir.Mul), f"expected Mul on Add.right, got {type(offset.right).__name__}"
    assert isinstance(offset.right.left, ir.Var), (
        f"expected Var index, got {type(offset.right.left).__name__}"
    )
    return _const_int(offset.left), offset.right.left.name_hint, _const_int(offset.right.right)


def test_dynamic_slot_index_shares_base_addr():
    """Runtime ``z_act_l1[slot]`` must emit identical non-zero ``base_addr + slot * slot_size``."""
    after = _run_to_pass(_build_dynamic_slot_program(), "AllocateMemoryAddr")
    aic = after.get_function("aic")
    aiv = after.get_function("aiv")
    assert aic is not None and aiv is not None

    aic_base, aic_idx, aic_stride = _unpack_dynamic_slot_addr(_tile_memref(aic, "act_slot").byte_offset_)
    aiv_base, aiv_idx, aiv_stride = _unpack_dynamic_slot_addr(_tile_memref(aiv, "aiv_slot").byte_offset_)
    assert aic_base > 0
    assert aic_base == aiv_base == 262144
    assert aic_idx.startswith("slot") and aiv_idx.startswith("slot")
    assert aic_stride == aiv_stride == 65536


def test_python_print_roundtrip_after_init_and_alloc():
    """``as_python() -> pl.parse_program()`` preserves ``pinned``, ``shared_id``, ``is_remote``, and addrs."""
    program = _build_reverse_size_program(explicit_group=True)

    after_init = _run_to_pass(program, "InitMemRef")
    reparsed_init = pl.parse_program(after_init.as_python())
    ir.assert_structural_equal(after_init, reparsed_init)
    assert ir.structural_hash(after_init) == ir.structural_hash(reparsed_init)
    for func_name, expected_remote in (("aic", False), ("aiv", True)):
        orig_fn = after_init.get_function(func_name)
        parsed_fn = reparsed_init.get_function(func_name)
        assert orig_fn is not None and parsed_fn is not None
        orig_call = _alloc_call(_alloc_by_shared_id(orig_fn, "grp::z_act_l1"))
        parsed_call = _alloc_call(_alloc_by_shared_id(parsed_fn, "grp::z_act_l1"))
        assert parsed_call.kwargs.get("pinned") is True
        assert parsed_call.kwargs.get("shared_id") == "grp::z_act_l1"
        assert parsed_call.kwargs.get("is_remote", False) is expected_remote
        assert _const_int(parsed_call.args[1]) == _const_int(orig_call.args[1])

    after_alloc = _run_to_pass(program, "AllocateMemoryAddr")
    reparsed_alloc = pl.parse_program(after_alloc.as_python())
    ir.assert_structural_equal(after_alloc, reparsed_alloc)
    assert ir.structural_hash(after_alloc) == ir.structural_hash(reparsed_alloc)
    for func_name, var_s0, var_s1, expected_remote in (
        ("aic", "slot0", "slot1", False),
        ("aiv", "aiv_slot0", "aiv_slot1", True),
    ):
        orig_fn = after_alloc.get_function(func_name)
        parsed_fn = reparsed_alloc.get_function(func_name)
        assert orig_fn is not None and parsed_fn is not None
        orig_call = _alloc_call(_alloc_by_shared_id(orig_fn, "grp::z_act_l1"))
        parsed_call = _alloc_call(_alloc_by_shared_id(parsed_fn, "grp::z_act_l1"))
        assert parsed_call.kwargs.get("pinned") is True
        assert parsed_call.kwargs.get("shared_id") == "grp::z_act_l1"
        assert parsed_call.kwargs.get("is_remote", False) is expected_remote
        assert _const_int(parsed_call.args[1]) == _const_int(orig_call.args[1])
        assert (
            _const_int(_tile_memref(parsed_fn, var_s0).byte_offset_)
            == _const_int(_tile_memref(orig_fn, var_s0).byte_offset_)
            == 262144
        )
        assert (
            _const_int(_tile_memref(parsed_fn, var_s1).byte_offset_)
            == _const_int(_tile_memref(orig_fn, var_s1).byte_offset_)
            == 262144 + 65536
        )


def test_msgpack_serialization_roundtrip_preserves_cross_core_fields():
    """Msgpack serialization keeps ``declared_space_``, ``scope_``, and ``slot_bytes_`` intact."""
    program = _patch_declared_memrefs(
        _build_reverse_size_program(explicit_group=True),
        {
            ("aic", "z_act_l1"): {
                "declared_space": pl.Mem.Mat,
                "scope": ir.MemRefScope.Group,
                "slot_bytes": 65536,
            },
        },
    )

    restored_program = ir.deserialize(ir.serialize(program))
    assert isinstance(restored_program, ir.Program)
    restored_aic = restored_program.get_function("aic")
    assert restored_aic is not None
    mr = _tile_memref(restored_aic, "slot0")
    assert mr.declared_space_ == pl.Mem.Mat
    assert mr.scope_ == ir.MemRefScope.Group
    assert mr.slot_bytes_ == 65536

    # Direct MemRef node round-trip (independent of enclosing TileType).
    restored_mr = ir.deserialize(ir.serialize(mr))
    assert isinstance(restored_mr, ir.MemRef)
    assert restored_mr.declared_space_ == pl.Mem.Mat
    assert restored_mr.scope_ == ir.MemRefScope.Group
    assert restored_mr.slot_bytes_ == 65536


def test_mat_owner_base_aligned_to_512b_after_unaligned_reserve():
    """A 128 B fixed-base ``reserve_buffer`` must push cross-core ``Mat`` owners to 512 B on both cores."""
    program = _build_reverse_size_program(explicit_group=True, reserve_owner_bytes=128, reserve_owner_base=0)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        after = passes.allocate_memory_addr()(
            passes.memory_reuse()(passes.materialize_semantic_aliases()(passes.init_mem_ref()(program)))
        )
    aic = after.get_function("aic")
    aiv = after.get_function("aiv")
    assert aic is not None and aiv is not None

    _, res_end = _reserve_buffer_range(aic, "custom_l1")
    assert res_end == 128
    big_owner = _const_int(_tile_memref(aic, "big0").byte_offset_)
    big_peer = _const_int(_tile_memref(aiv, "aiv_big0").byte_offset_)
    assert big_owner == big_peer == 512
    assert big_owner % 512 == 0
    owner_base = _const_int(_tile_memref(aic, "slot0").byte_offset_)
    peer_base = _const_int(_tile_memref(aiv, "aiv_slot0").byte_offset_)
    assert owner_base == peer_base == 512 + 262144
    assert owner_base % 512 == 0
    assert _const_int(_tile_memref(aic, "slot1").byte_offset_) == owner_base + 65536
    assert _const_int(_tile_memref(aiv, "aiv_slot1").byte_offset_) == peer_base + 65536


def test_reject_peer_slot_bytes_smaller_than_owner():
    """Phase B must reject a peer ``slot_bytes`` capacity smaller than the owner's raw slot bytes."""
    program = pl.parse_program("""
import pypto.language as pl

z_act_l1 = pl.MemRef("z_act_l1", slots=2)

@pl.program
class PeerSmallerMinSlotBytes:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self, y: pl.Tensor[[128, 128], pl.FP32]):
        _s0: pl.Tile[[128, 128], pl.FP32, z_act_l1[0], pl.Mem.Mat] = pl.tile.load(
            y, [0, 0], [128, 128], target_memory=pl.Mem.Mat
        )

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self, y: pl.Tensor[[64, 128], pl.FP32]):
        _p0: pl.Tile[[64, 128], pl.FP32, z_act_l1[0], pl.Mem.Mat] = pl.tile.load(
            y, [0, 0], [64, 128], target_memory=pl.Mem.Mat
        )

    @pl.function(type=pl.FunctionType.Group)
    def grp(self, y_big: pl.Tensor[[128, 128], pl.FP32], y_small: pl.Tensor[[64, 128], pl.FP32]):
        self.aic(y_big)
        self.aiv(y_small)
""")
    program = _patch_declared_memrefs(
        program,
        {
            ("aic", "z_act_l1"): {"declared_space": pl.Mem.Mat, "scope": ir.MemRefScope.Group},
            ("aiv", "z_act_l1"): {
                "declared_space": pl.Mem.Mat,
                "scope": ir.MemRefScope.Group,
                "slot_bytes": 32768,
            },
        },
    )
    with pytest.raises(ValueError, match="exceeding slot_bytes"):
        passes.init_mem_ref()(program)


def test_reject_tensor_alloc_cross_core_kwargs():
    """``tensor.alloc`` does not support cross-core ``shared_id`` or ``is_remote`` kwargs."""
    for kw in ('shared_id="grp::x"', "is_remote=True"):
        with pytest.raises(InvalidOperationError, match="accepts no keyword argument"):
            pl.parse_program(f"""
import pypto.language as pl

@pl.program
class BadTensorAlloc:
    @pl.function
    def main(self):
        mem_ddr_0: pl.Ptr = pl.tensor.alloc(pl.Mem.DDR, 64, {kw})
""")


def test_shared_id_with_special_chars_roundtrips():
    """``tile.alloc`` escapes special characters in ``shared_id`` during print/parse round-trip."""
    special_id = 'grp::quote"back\\slash'
    program = pl.parse_program(f"""
import pypto.language as pl

@pl.program
class SpecialId:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self):
        mem_mat_0: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 512, pinned=True, shared_id={special_id!r})
""")
    reparsed = pl.parse_program(program.as_python())
    fn = reparsed.get_function("aic")
    assert fn is not None
    alloc = _alloc_by_shared_id(fn, special_id)
    assert _alloc_call(alloc).kwargs.get("shared_id") == special_id


def test_reject_slot_bytes_mismatch_across_cores():
    """Phase B must reject mismatched explicit ``slot_bytes`` across owner and peer."""
    program = pl.parse_program("""
import pypto.language as pl

z_act_l1 = pl.MemRef("z_act_l1", slots=2)

@pl.program
class MismatchedSlotBytes:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self, y: pl.Tensor[[128, 128], pl.FP32]):
        _s0: pl.Tile[[128, 128], pl.FP32, z_act_l1[0], pl.Mem.Mat] = pl.tile.load(
            y, [0, 0], [128, 128], target_memory=pl.Mem.Mat
        )

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self, y: pl.Tensor[[64, 128], pl.FP32]):
        _p0: pl.Tile[[64, 128], pl.FP32, z_act_l1[0], pl.Mem.Mat] = pl.tile.load(
            y, [0, 0], [64, 128], target_memory=pl.Mem.Mat
        )

    @pl.function(type=pl.FunctionType.Group)
    def grp(self, y_big: pl.Tensor[[128, 128], pl.FP32], y_small: pl.Tensor[[64, 128], pl.FP32]):
        self.aic(y_big)
        self.aiv(y_small)
""")
    program = _patch_declared_memrefs(
        program,
        {
            ("aic", "z_act_l1"): {
                "declared_space": pl.Mem.Mat,
                "scope": ir.MemRefScope.Group,
                "slot_bytes": 65536,
            },
            ("aiv", "z_act_l1"): {
                "declared_space": pl.Mem.Mat,
                "scope": ir.MemRefScope.Group,
                "slot_bytes": 32768,
            },
        },
    )
    with pytest.raises(ValueError, match="mismatched slot_bytes"):
        passes.init_mem_ref()(program)


def test_reject_explicit_group_linking_local_owner():
    """Explicit ``Group`` peer must not silently hijack a ``Local`` owner declaration."""
    program = pl.parse_program("""
import pypto.language as pl

tmp = pl.MemRef("tmp", slots=2)

@pl.program
class ExplicitGroupVsLocalOwner:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self, y: pl.Tensor[[32, 32], pl.FP32]):
        _s0: pl.Tile[[32, 32], pl.FP32, tmp[0], pl.Mem.Mat] = pl.tile.load(
            y, [0, 0], [32, 32], target_memory=pl.Mem.Mat
        )

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self, y: pl.Tensor[[32, 32], pl.FP32]):
        _p0: pl.Tile[[32, 32], pl.FP32, tmp[0], pl.Mem.Mat] = pl.tile.load(
            y, [0, 0], [32, 32], target_memory=pl.Mem.Mat
        )

    @pl.function(type=pl.FunctionType.Group)
    def grp(self, y: pl.Tensor[[32, 32], pl.FP32]):
        self.aic(y)
        self.aiv(y)
""")
    program = _patch_declared_memrefs(
        program,
        {
            ("aic", "tmp"): {"declared_space": pl.Mem.Mat, "scope": ir.MemRefScope.Local},
            ("aiv", "tmp"): {"declared_space": pl.Mem.Mat, "scope": ir.MemRefScope.Group},
        },
    )
    with pytest.raises(ValueError, match="cannot link with Local declaration"):
        passes.init_mem_ref()(program)


def test_reject_orphan_group_owner():
    """An explicit ``Group`` owner with no matching peer declaration must fail loudly."""
    program = pl.parse_program("""
import pypto.language as pl

act_l1 = pl.MemRef("act_l1", slots=2)

@pl.program
class OrphanGroupOwner:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self, y: pl.Tensor[[32, 32], pl.FP32]):
        _s0: pl.Tile[[32, 32], pl.FP32, act_l1[0], pl.Mem.Mat] = pl.tile.load(
            y, [0, 0], [32, 32], target_memory=pl.Mem.Mat
        )

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self, x: pl.Tensor[[32, 32], pl.FP32]):
        _u = pl.tile.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Vec)

    @pl.function(type=pl.FunctionType.Group)
    def grp(self, y: pl.Tensor[[32, 32], pl.FP32], x: pl.Tensor[[32, 32], pl.FP32]):
        self.aic(y)
        self.aiv(x)
""")
    program = _patch_declared_memrefs(
        program,
        {("aic", "act_l1"): {"declared_space": pl.Mem.Mat, "scope": ir.MemRefScope.Group}},
    )
    with pytest.raises(ValueError, match="no matching declaration in its peer Group kernel"):
        passes.init_mem_ref()(program)


def test_reject_shared_id_without_remote_in_verifier():
    """``AllocatedMemoryAddr`` verifier must reject an owner ``shared_id`` with zero remotes."""
    program = pl.parse_program("""
import pypto.language as pl

@pl.program
class OwnerOnlySharedId:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self, y: pl.Tensor[[32, 32], pl.FP32]):
        mem_mat_0: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 4096, pinned=True, shared_id="grp::act_l1")
        _s0: pl.Tile[[32, 32], pl.FP32, pl.MemRef(mem_mat_0, 0, 4096), pl.Mem.Mat] = pl.tile.load(
            y, [0, 0], [32, 32], target_memory=pl.Mem.Mat
        )
""")
    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.AllocatedMemoryAddr)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        with pytest.raises(pypto.Error, match="has no matching remote allocation"):
            passes.run_verifier(props)(program)


def _patch_var_byte_offset(
    program: ir.Program, func_name: str, var_name: str, byte_offset: int
) -> ir.Program:
    """Return a copy of ``program`` with one assignment's ``MemRef.byte_offset_`` overridden."""
    new_funcs = []
    for func in program.functions.values():
        if func.name != func_name:
            new_funcs.append(func)
            continue
        var_map: list[tuple[ir.Var, ir.Var]] = []

        def rewrite(stmt: ir.Stmt) -> ir.Stmt:
            if isinstance(stmt, ir.SeqStmts):
                return ir.SeqStmts([rewrite(child) for child in stmt.stmts], stmt.span)
            if isinstance(stmt, ir.AssignStmt) and stmt.var.name_hint == var_name:
                old_t = stmt.var.type
                assert isinstance(old_t, ir.TileType) and old_t.memref is not None
                mr = old_t.memref
                new_mr = ir.MemRef(
                    mr.base_,
                    byte_offset,
                    mr.size_,
                    mr.span,
                    mr.is_pinned_,
                    mr.slot_count_,
                    mr.slot_index_,
                    mr.declared_space_,
                    mr.scope_,
                    mr.slot_bytes_,
                )
                new_t = ir.TileType(
                    old_t.shape,
                    old_t.dtype,
                    memref=new_mr,
                    tile_view=old_t.tile_view,
                    memory_space=old_t.memory_space,
                )
                new_var = ir.Var(stmt.var.name_hint, new_t, stmt.var.span)
                var_map.append((stmt.var, new_var))
                new_val = stmt.value
                if isinstance(new_val, ir.Call):
                    new_val = ir.Call(
                        new_val.op, new_val.args, dict(new_val.kwargs), new_val.attrs, new_t, new_val.span
                    )
                return ir.AssignStmt(new_var, new_val, stmt.span)
            return stmt

        new_body = rewrite(func.body)
        if var_map:
            new_body = ir.substitute_stmt(new_body, var_map)
        new_funcs.append(
            ir.Function(
                func.name,
                list(zip(func.params, func.param_directions)),
                func.return_types,
                new_body,
                func.span,
                func.func_type,
                func.level,
                func.role,
                func.attrs,
                func.requires_runtime_binding,
                func.ir_stage,
            )
        )
    return ir.Program(new_funcs, program.name, program.span)


def test_single_slot_vec_nonzero_base_and_mat_sub_offset_full_verify():
    """Single-slot ``Vec`` (non-zero base) and positive ``Mat`` sub-offset pass full verification."""
    program = pl.parse_program("""
import pypto.language as pl

z_act_l1 = pl.MemRef("z_act_l1", slots=2)
z_epi_ub = pl.MemRef("z_epi_ub")

@pl.program
class SingleSlotAndSubOffset:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self, w_in: pl.Tensor[[64, 64], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        weight = pl.tile.load(w_in, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        lo: pl.Tile[[64, 64], pl.FP32, z_act_l1[1], pl.Mem.Mat] = pl.tile.create(
            [64, 64], pl.FP32, target_memory=pl.Mem.Mat
        )
        hi: pl.Tile[[64, 64], pl.FP32, z_act_l1[1], pl.Mem.Mat] = pl.tile.create(
            [64, 64], pl.FP32, target_memory=pl.Mem.Mat
        )
        lhs = pl.tile.move(pl.tile.slice(weight, [16, 16], [0, 0]), target_memory=pl.Mem.Left)
        rhs1 = pl.tile.move(pl.tile.slice(lo, [16, 16], [0, 0]), target_memory=pl.Mem.Right)
        rhs2 = pl.tile.move(pl.tile.slice(hi, [16, 16], [0, 0]), target_memory=pl.Mem.Right)
        acc = pl.tile.matmul_acc(pl.tile.matmul(lhs, rhs1), lhs, rhs2)
        epi: pl.Tile[[16, 16], pl.FP32, z_epi_ub, pl.Mem.Vec] = pl.tile.create(
            [16, 16], pl.FP32, target_memory=pl.Mem.Vec
        )
        pl.tpush_to_aiv(acc, split=0, dst=epi, aiv_subblockid=0)
        pl.tile.store(acc, [0, 0], out)

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(
        self,
        a_in: pl.Tensor[[64, 128], pl.FP32],
        x_in: pl.Tensor[[32, 32], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        _s1: pl.Tile[[64, 128], pl.FP32, z_act_l1[1], pl.Mem.Mat] = pl.tile.load(
            a_in, [0, 0], [64, 128], target_memory=pl.Mem.Mat
        )
        priv = pl.tile.load(x_in, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
        epi: pl.Tile[[16, 16], pl.FP32, z_epi_ub, pl.Mem.Vec] = pl.tile.create(
            [16, 16], pl.FP32, target_memory=pl.Mem.Vec
        )
        pl.tile.store(pl.tile.add(epi, pl.tile.slice(priv, [16, 16], [0, 0])), [0, 0], out)

    @pl.function(type=pl.FunctionType.Group)
    def grp(
        self,
        w_in: pl.Tensor[[64, 64], pl.FP32],
        a_in: pl.Tensor[[64, 128], pl.FP32],
        x_in: pl.Tensor[[32, 32], pl.FP32],
        out_c: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        out_v: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        self.aic(w_in, out_c)
        self.aiv(a_in, x_in, out_v)
""")
    program = _patch_declared_memrefs(
        program,
        {
            ("aic", "z_act_l1"): {"declared_space": pl.Mem.Mat, "scope": ir.MemRefScope.Group},
            ("aiv", "z_act_l1"): {"declared_space": pl.Mem.Mat, "scope": ir.MemRefScope.Group},
            ("aic", "z_epi_ub"): {"declared_space": pl.Mem.Vec, "scope": ir.MemRefScope.Group},
            ("aiv", "z_epi_ub"): {"declared_space": pl.Mem.Vec, "scope": ir.MemRefScope.Group},
        },
    )
    program = _patch_var_byte_offset(program, "aic", "hi", 16384)
    patched_aic = program.get_function("aic")
    patched_aiv = program.get_function("aiv")
    assert patched_aic is not None and patched_aiv is not None
    assert list(patched_aic.param_directions) == [ir.ParamDirection.In, ir.ParamDirection.Out]
    assert list(patched_aiv.param_directions) == [
        ir.ParamDirection.In,
        ir.ParamDirection.In,
        ir.ParamDirection.Out,
    ]

    verifier = passes.VerificationInstrument(passes.VerificationMode.AFTER)
    with passes.PassContext([verifier], memory_planner=passes.MemoryPlanner.PYPTO):
        after = PassManager(OptimizationStrategy.Default).run_passes(program)

    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.AllocatedMemoryAddr)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        passes.run_verifier(props)(after)

    aic = after.get_function("aic")
    aiv = after.get_function("aiv")
    assert aic is not None and aiv is not None

    lo_addr = _const_int(_tile_memref(aic, "lo").byte_offset_)
    hi_addr = _const_int(_tile_memref(aic, "hi").byte_offset_)
    aiv_s1_addr = _const_int(_tile_memref(aiv, "_s1").byte_offset_)
    assert lo_addr == aiv_s1_addr
    assert hi_addr == lo_addr + 16384
    assert _tile_memref(aic, "hi").size_ == 32768 - 16384

    aic_epi_addr = _const_int(_tile_memref(aic, "epi").byte_offset_)
    aiv_epi_addr = _const_int(_tile_memref(aiv, "epi").byte_offset_)
    assert aic_epi_addr == aiv_epi_addr > 0


@pytest.mark.parametrize("case", ["standalone", "group_owner", "group_peer"])
def test_reject_const_var_slot_index_out_of_range(case: str):
    """Constant-folded scalar variables must still fail slot upper-bound checks."""
    if case == "standalone":
        program = pl.parse_program("""
import pypto.language as pl

@pl.program
class OobConstVarStandalone:
    @pl.function(type=pl.FunctionType.AIV)
    def aiv(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        k: pl.Scalar[pl.INDEX] = 2
        t: pl.Tile[[16, 16], pl.FP32, pl.MemRef("buf", slots=2)[k], pl.Mem.Vec] = pl.tile.load(
            x, [0, 0], [16, 16], target_memory=pl.Mem.Vec
        )
        return pl.tile.store(t, [0, 0], out)
""")
    else:
        owner_slot = "k" if case == "group_owner" else "0"
        peer_slot = "k" if case == "group_peer" else "0"
        owner_k = "k: pl.Scalar[pl.INDEX] = 2" if case == "group_owner" else ""
        peer_k = "k: pl.Scalar[pl.INDEX] = 2" if case == "group_peer" else ""
        program = pl.parse_program(f"""
import pypto.language as pl

@pl.program
class OobConstVarGroup:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self):
        {owner_k}
        _t: pl.Tile[[16, 16], pl.FP32, pl.MemRef("ring", slots=2)[{owner_slot}], pl.Mem.Mat] = (
            pl.tile.create([16, 16], pl.FP32, target_memory=pl.Mem.Mat)
        )

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self):
        {peer_k}
        _u: pl.Tile[[16, 16], pl.FP32, pl.MemRef("ring", slots=2)[{peer_slot}], pl.Mem.Mat] = (
            pl.tile.create([16, 16], pl.FP32, target_memory=pl.Mem.Mat)
        )

    @pl.function(type=pl.FunctionType.Group)
    def grp(self):
        self.aic()
        self.aiv()
""")
        program = _patch_declared_memrefs(
            program,
            {
                ("aic", "ring"): {"declared_space": pl.Mem.Mat, "scope": ir.MemRefScope.Group},
                ("aiv", "ring"): {"declared_space": pl.Mem.Mat, "scope": ir.MemRefScope.Group},
            },
        )
    with pytest.raises(ValueError, match="out of range"):
        passes.init_mem_ref()(program)


def test_reject_out_of_range_slot_index_in_verifier():
    """AllocatedMemoryAddr verifier catches out-of-range constant slot indices directly."""
    program = pl.parse_program("""
import pypto.language as pl

@pl.program
class VerifierOobSlot:
    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self, x: pl.Tensor[[16, 16], pl.FP32]):
        buf: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 2048, pinned=True)
        _t: pl.Tile[[16, 16], pl.FP32, pl.MemRef(buf, 0, 1024, slots=2)[0], pl.Mem.Vec] = pl.tile.load(
            x, [0, 0], [16, 16], target_memory=pl.Mem.Vec
        )
""")
    aiv = program.get_function("aiv")
    assert aiv is not None and isinstance(aiv.body, ir.SeqStmts)
    load_stmt = aiv.body.stmts[-1]
    assert isinstance(load_stmt, ir.AssignStmt)
    old_t = load_stmt.var.type
    assert isinstance(old_t, ir.TileType) and old_t.memref is not None
    mr = old_t.memref
    oob_mr = ir.MemRef(
        mr.base_,
        2048,
        1024,
        mr.span,
        is_pinned=False,
        slots=2,
        slot=ir.ConstInt(2, ir.DataType.INT64, mr.span),
    )
    oob_type = ir.TileType(
        old_t.shape,
        old_t.dtype,
        memref=oob_mr,
        tile_view=old_t.tile_view,
        memory_space=old_t.memory_space,
    )
    new_var = ir.Var(load_stmt.var.name_hint, oob_type, load_stmt.var.span)
    new_body = ir.SeqStmts(
        [*aiv.body.stmts[:-1], ir.AssignStmt(new_var, load_stmt.value, load_stmt.span)],
        aiv.body.span,
    )
    new_func = ir.Function(
        aiv.name,
        list(zip(aiv.params, aiv.param_directions)),
        aiv.return_types,
        new_body,
        aiv.span,
        aiv.func_type,
        aiv.level,
        aiv.role,
        aiv.attrs,
        aiv.requires_runtime_binding,
        aiv.ir_stage,
    )
    program = ir.Program([new_func], program.name, program.span)

    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.AllocatedMemoryAddr)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        with pytest.raises(pypto.Error, match="out-of-range slot index"):
            passes.run_verifier(props)(program)


@pytest.mark.parametrize("space_name", ["Left", "Right", "Acc", "Bias"])
@pytest.mark.parametrize("in_group", [False, True], ids=["standalone", "group"])
@pytest.mark.parametrize("use_declared_memref", [False, True], ids=["tile_create", "declared_memref"])
def test_reject_aiv_cube_private_space_alloc(space_name: str, in_group: bool, use_declared_memref: bool):
    """AIV kernels must never allocate Cube-private SRAM spaces."""
    if use_declared_memref:
        aiv_stmt = (
            f'_t: pl.Tile[[16, 16], pl.FP32, pl.MemRef("priv"), pl.Mem.{space_name}] = '
            f"pl.tile.create([16, 16], pl.FP32, target_memory=pl.Mem.{space_name})"
        )
    else:
        aiv_stmt = f"_t = pl.tile.create([16, 16], pl.FP32, target_memory=pl.Mem.{space_name})"

    if in_group:
        program = pl.parse_program(f"""
import pypto.language as pl

@pl.program
class AivCubePrivateGroup:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self):
        _w = pl.tile.create([16, 16], pl.FP32, target_memory=pl.Mem.Mat)

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self):
        {aiv_stmt}

    @pl.function(type=pl.FunctionType.Group)
    def grp(self):
        self.aic()
        self.aiv()
""")
    else:
        program = pl.parse_program(f"""
import pypto.language as pl

@pl.program
class AivCubePrivateStandalone:
    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self):
        {aiv_stmt}
""")

    with pytest.raises(ValueError, match="is private to AIC"):
        passes.init_mem_ref()(program)


def test_reject_aiv_cube_private_space_in_verifier():
    """AllocatedMemoryAddr verifier catches raw Cube-private tile.alloc in AIV."""
    program = pl.parse_program("""
import pypto.language as pl

@pl.program
class VerifierAivLeft:
    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self):
        _l0a: pl.Ptr = pl.tile.alloc(pl.Mem.Left, 1024)
""")

    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.AllocatedMemoryAddr)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        with pytest.raises(pypto.Error, match="is private to AIC"):
            passes.run_verifier(props)(program)


def _loop_body_moves(func: ir.Function) -> list[ir.AssignStmt]:
    """Return all ``tile.move`` assignments nested inside ``ForStmt`` loops in ``func``."""
    tile_move = ir.get_op("tile.move").name
    moves: list[ir.AssignStmt] = []
    for stmt in ir.flatten_to_stmts(func.body):
        if isinstance(stmt, ir.ForStmt):
            for inner in _walk_stmts(stmt.body.stmts):
                if (
                    isinstance(inner, ir.AssignStmt)
                    and isinstance(inner.value, ir.Call)
                    and inner.value.op.name == tile_move
                ):
                    moves.append(inner)
    return moves


def test_materialize_semantic_aliases_preserves_shared_loop_write():
    """``MaterializeSemanticAliases`` must not retarget a loop-yielded shared write onto a private carry."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def cube(self, x: pl.Tensor[[64, 16], pl.FP16]):
            data: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 1024, pinned=True, shared_id="group::data")
            mem_mat_1: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 512)
            mem_left_2: pl.Ptr = pl.tile.alloc(pl.Mem.Left, 512)
            mem_left_4: pl.Ptr = pl.tile.alloc(pl.Mem.Left, 512)
            _keep: pl.Tile[
                [16, 16],
                pl.FP16,
                pl.MemRef(data, pl.const(512, pl.INT64), 512, slots=2, scope=pl.MemRefScope.Group)[1],
                pl.Mem.Mat,
            ] = pl.tile.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            seed: pl.Tile[[16, 16], pl.FP16, pl.MemRef(mem_mat_1, pl.const(0, pl.INT64), 512), pl.Mem.Mat] = (
                pl.tile.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            )
            for i, (carry,) in pl.range(3, init_values=(seed,)):
                _use: pl.Tile[
                    [16, 16], pl.FP16, pl.MemRef(mem_left_2, pl.const(0, pl.INT64), 512), pl.Mem.Left
                ] = pl.tile.move(carry, target_memory=pl.Mem.Left)
                msg: pl.Tile[
                    [16, 16],
                    pl.FP16,
                    pl.MemRef(data, pl.const(0, pl.INT64), 512, slots=2, scope=pl.MemRefScope.Group)[0],
                    pl.Mem.Mat,
                ] = pl.tile.load(x, [(i + 1) * 16, 0], [16, 16], target_memory=pl.Mem.Mat)
                result: pl.Tile[
                    [16, 16], pl.FP16, pl.MemRef(mem_mat_1, pl.const(0, pl.INT64), 512), pl.Mem.Mat
                ] = pl.yield_(msg)
            _final: pl.Tile[
                [16, 16], pl.FP16, pl.MemRef(mem_left_4, pl.const(0, pl.INT64), 512), pl.Mem.Left
            ] = pl.tile.move(result, target_memory=pl.Mem.Left)

        @pl.function(type=pl.FunctionType.AIV)
        def vector(self):
            data: pl.Ptr = pl.tile.alloc(
                pl.Mem.Mat, 1024, pinned=True, shared_id="group::data", is_remote=True
            )
            _peer: pl.Tile[
                [16, 16],
                pl.FP16,
                pl.MemRef(data, pl.const(0, pl.INT64), 512, slots=2, scope=pl.MemRefScope.Group)[0],
                pl.Mem.Mat,
            ] = pl.tile.create([16, 16], pl.FP16, target_memory=pl.Mem.Mat)

        @pl.function(type=pl.FunctionType.Group)
        def group(self, x: pl.Tensor[[64, 16], pl.FP16]):
            self.cube(x)
            self.vector()

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIC)
        def cube(self, x: pl.Tensor[[64, 16], pl.FP16]):
            data: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 1024, pinned=True, shared_id="group::data")
            mem_mat_1: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 512)
            mem_left_2: pl.Ptr = pl.tile.alloc(pl.Mem.Left, 512)
            mem_left_4: pl.Ptr = pl.tile.alloc(pl.Mem.Left, 512)
            _keep: pl.Tile[
                [16, 16],
                pl.FP16,
                pl.MemRef(data, pl.const(512, pl.INT64), 512, slots=2, scope=pl.MemRefScope.Group)[1],
                pl.Mem.Mat,
            ] = pl.tile.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            seed: pl.Tile[[16, 16], pl.FP16, pl.MemRef(mem_mat_1, pl.const(0, pl.INT64), 512), pl.Mem.Mat] = (
                pl.tile.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            )
            for i, (carry,) in pl.range(3, init_values=(seed,)):
                _use: pl.Tile[
                    [16, 16], pl.FP16, pl.MemRef(mem_left_2, pl.const(0, pl.INT64), 512), pl.Mem.Left
                ] = pl.tile.move(carry, target_memory=pl.Mem.Left)
                msg: pl.Tile[
                    [16, 16],
                    pl.FP16,
                    pl.MemRef(data, pl.const(0, pl.INT64), 512, slots=2, scope=pl.MemRefScope.Group)[0],
                    pl.Mem.Mat,
                ] = pl.tile.load(x, [(i + 1) * 16, 0], [16, 16], target_memory=pl.Mem.Mat)
                result: pl.Tile[
                    [16, 16], pl.FP16, pl.MemRef(mem_mat_1, pl.const(0, pl.INT64), 512), pl.Mem.Mat
                ] = pl.yield_(msg)
            _final: pl.Tile[
                [16, 16], pl.FP16, pl.MemRef(mem_left_4, pl.const(0, pl.INT64), 512), pl.Mem.Left
            ] = pl.tile.move(result, target_memory=pl.Mem.Left)

        @pl.function(type=pl.FunctionType.AIV)
        def vector(self):
            data: pl.Ptr = pl.tile.alloc(
                pl.Mem.Mat, 1024, pinned=True, shared_id="group::data", is_remote=True
            )
            _peer: pl.Tile[
                [16, 16],
                pl.FP16,
                pl.MemRef(data, pl.const(0, pl.INT64), 512, slots=2, scope=pl.MemRefScope.Group)[0],
                pl.Mem.Mat,
            ] = pl.tile.create([16, 16], pl.FP16, target_memory=pl.Mem.Mat)

        @pl.function(type=pl.FunctionType.Group)
        def group(self, x: pl.Tensor[[64, 16], pl.FP16]):
            self.cube(x)
            self.vector()

    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        After = passes.materialize_semantic_aliases()(Before)
    ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("slots", [1, 2], ids=["single_slot", "two_slots"])
@pytest.mark.parametrize(("space_name", "yielded"), [("Vec", "msg"), ("Mat", "next_tile"), ("Mat", "msg")])
def test_shared_loop_carry_keeps_owner_and_peer_aligned(
    planner: passes.MemoryPlanner, slots: int, space_name: str, yielded: str
):
    """Keep the shared slot fixed and only copy a loop result when that move exists."""
    selected = "shared" if slots == 1 else "shared[0]"
    keep_stmt = (
        ""
        if slots == 1
        else (
            f"keep: pl.Tile[[16, 16], pl.FP16, shared[1], pl.Mem.{space_name}] = "
            f"pl.tile.load(x, [0, 0], [16, 16], target_memory=pl.Mem.{space_name})"
        )
    )
    update = ""
    if space_name == "Mat":
        owner_type, peer_type = "AIC", "AIV"
        use_stmt = "_use = pl.tile.matmul(carry, msg)"
        if yielded == "next_tile":
            update = "next_tile = pl.tile.load(x, [i * 16, 0], [16, 16], target_memory=pl.Mem.Mat)"
        final_stmt = "_final = pl.tile.move(result, target_memory=pl.Mem.Left)"
    else:
        owner_type, peer_type = "AIV", "AIC"
        use_stmt = "_use = pl.tile.add(carry, carry)"
        final_stmt = "_final = pl.tile.add(result, result)"

    program = pl.parse_program(f"""
import pypto.language as pl

shared = pl.MemRef("data", slots={slots})

@pl.program
class SharedLoopCarry:
    @pl.function(type=pl.FunctionType.{owner_type})
    def owner(self, x: pl.Tensor[[64, 16], pl.FP16]):
        {keep_stmt}
        seed = pl.tile.load(x, [0, 0], [16, 16], target_memory=pl.Mem.{space_name})
        for i, (carry,) in pl.range(3, init_values=(seed,)):
            msg: pl.Tile[[16, 16], pl.FP16, {selected}, pl.Mem.{space_name}] = pl.tile.load(
                x, [(i + 1) * 16, 0], [16, 16], target_memory=pl.Mem.{space_name}
            )
            {use_stmt}
            {update}
            result = pl.yield_({yielded})
        {final_stmt}

    @pl.function(type=pl.FunctionType.{peer_type})
    def peer(self):
        peer_tile: pl.Tile[[16, 16], pl.FP16, {selected}, pl.Mem.{space_name}] = pl.tile.create(
            [16, 16], pl.FP16, target_memory=pl.Mem.{space_name}
        )

    @pl.function(type=pl.FunctionType.Group)
    def group(self, x: pl.Tensor[[64, 16], pl.FP16]):
        self.owner(x)
        self.peer()
""")

    if space_name == "Mat" and yielded == "msg":
        # The private carry and the shared write cannot be coalesced. L1 has no L1-to-L1 move.
        with pytest.raises(ValueError, match=r"msg.*Mat -> Mat"):
            _run_to_pass(program, planner=planner)
        return

    after = _run_to_pass(program, planner=planner)
    owner_fn = after.get_function("owner")
    peer_fn = after.get_function("peer")
    assert owner_fn is not None and peer_fn is not None

    owner_alloc = _alloc_by_shared_id(owner_fn, "group::data")
    peer_alloc = _alloc_by_shared_id(peer_fn, "group::data")
    assert _const_int(_alloc_call(owner_alloc).args[1]) == slots * 512
    assert _const_int(_alloc_call(peer_alloc).args[1]) == slots * 512

    msg_mr = _tile_memref(owner_fn, "msg")
    peer_mr = _tile_memref(peer_fn, "peer_tile")
    seed_mr = _tile_memref(owner_fn, "seed")
    assert msg_mr.base_.same_as(owner_alloc.var)
    assert peer_mr.base_.same_as(peer_alloc.var)
    assert _const_int(msg_mr.byte_offset_) == _const_int(peer_mr.byte_offset_)
    assert msg_mr.size_ == peer_mr.size_ == 512
    assert not seed_mr.base_.same_as(owner_alloc.var)
    msg_addr = _const_int(msg_mr.byte_offset_)
    seed_addr = _const_int(seed_mr.byte_offset_)
    assert seed_addr + 512 <= msg_addr or msg_addr + slots * 512 <= seed_addr

    if slots == 2:
        keep_mr = _tile_memref(owner_fn, "keep")
        assert keep_mr.base_.same_as(owner_alloc.var)
        assert _const_int(keep_mr.byte_offset_) == msg_addr + 512

    if space_name == "Mat":
        # The private load can update the carry in place without moving the shared write.
        next_mr = _tile_memref(owner_fn, "next_tile")
        assert next_mr.base_.same_as(seed_mr.base_)
        assert _const_int(next_mr.byte_offset_) == seed_addr
        for move in _loop_body_moves(owner_fn):
            assert isinstance(move.var.type, ir.TileType)
            assert move.var.type.memory_space != ir.MemorySpace.Mat
        return

    # Vec can copy the message back into the private carry buffer.
    backedge_moves = [
        stmt
        for stmt in _loop_body_moves(owner_fn)
        if isinstance(stmt.var.type, ir.TileType)
        and stmt.var.type.memref is not None
        and stmt.var.type.memref.base_.same_as(seed_mr.base_)
        and _const_int(stmt.var.type.memref.byte_offset_) == seed_addr
    ]
    assert len(backedge_moves) == 1


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("slots, other", [(1, "private"), (2, "private"), (2, "sibling"), (2, "same")])
def test_branch_result_preserves_shared_ub(planner: passes.MemoryPlanner, slots: int, other: str):
    """An implicit branch result cannot overwrite a shared input, even through another descriptor."""
    received = "shared" if slots == 1 else "shared[0]"
    if other == "private":
        alternate = "selected = pl.tile.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Vec)"
    else:
        slot = 0 if other == "same" else 1
        alternate = f"""
            alt: pl.Tile[[16, 16], pl.FP16, shared[{slot}], pl.Mem.Vec] = pl.tile.create(
                [16, 16], pl.FP16, target_memory=pl.Mem.Vec
            )
            pl.tile.mark_remote_written(alt)
            selected = alt"""

    program = pl.parse_program(f"""
import pypto.language as pl
shared = pl.MemRef("box", slots={slots})

@pl.program
class SharedBranch:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self):
        peer: pl.Tile[[16, 16], pl.FP16, {received}, pl.Mem.Vec] = pl.tile.create(
            [16, 16], pl.FP16, target_memory=pl.Mem.Vec
        )

    @pl.function(type=pl.FunctionType.AIV)
    def vector(self, x: pl.Tensor[[16, 16], pl.FP16]):
        if pl.tile.get_subblock_idx() == 0:
            msg: pl.Tile[[16, 16], pl.FP16, {received}, pl.Mem.Vec] = pl.tile.create(
                [16, 16], pl.FP16, target_memory=pl.Mem.Vec
            )
            pl.tile.mark_remote_written(msg)
            selected = msg
        else:
            {alternate}
        _first = pl.tile.add(selected, selected)
        again: pl.Tile[[16, 16], pl.FP16, {received}, pl.Mem.Vec] = pl.tile.create(
            [16, 16], pl.FP16, target_memory=pl.Mem.Vec
        )
        pl.tile.mark_remote_written(again)
        _second = pl.tile.add(again, again)

    @pl.function(type=pl.FunctionType.Group)
    def group(self, x: pl.Tensor[[16, 16], pl.FP16]):
        self.cube()
        self.vector(x)
""")
    after = _run_to_pass(program, planner=planner)
    vec = after.get_function("vector")
    assert vec is not None
    mailbox = _alloc_by_shared_id(vec, "group::box").var
    assert _tile_memref(vec, "msg").base_.same_as(mailbox)
    assert _tile_memref(vec, "again").base_.same_as(mailbox)
    branch = next(stmt for stmt in _walk_stmts(vec.body) if isinstance(stmt, ir.IfStmt))
    result = branch.return_vars[0].type
    assert isinstance(result, ir.TileType) and result.memref is not None
    assert result.memref.base_.same_as(mailbox) == (other == "same")
    for arm in (branch.then_body, branch.else_body):
        yielded = arm.yield_values[0].type
        assert isinstance(yielded, ir.TileType) and yielded.memref is not None
        ir.assert_structural_equal(yielded.memref, result.memref)
        for stmt in _walk_stmts(arm.stmts):
            if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call):
                if stmt.value.op.name == ir.get_op("tile.move").name:
                    tile = stmt.var.type
                    assert isinstance(tile, ir.TileType) and tile.memref is not None
                    assert not tile.memref.base_.same_as(mailbox)


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_shared_loop_carry_alias_chain_stays_on_shared_slot(planner: passes.MemoryPlanner):
    """Alias chains (rename + ``set_validshape``) yielding a shared slot stay bound to the shared slot."""
    program = pl.parse_program("""
import pypto.language as pl

shared = pl.MemRef("data", slots=2)

@pl.program
class SharedAliasChainLoop:
    @pl.function(type=pl.FunctionType.AIV)
    def vector(self, x: pl.Tensor[[64, 16], pl.FP16]):
        keep: pl.Tile[[16, 16], pl.FP16, shared[1], pl.Mem.Vec] = pl.tile.load(
            x, [0, 0], [16, 16], target_memory=pl.Mem.Vec
        )
        seed = pl.tile.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
        for i, (carry,) in pl.range(3, init_values=(seed,)):
            _use = pl.tile.add(carry, carry)
            msg: pl.Tile[[16, 16], pl.FP16, shared[0], pl.Mem.Vec] = pl.tile.load(
                x, [(i + 1) * 16, 0], [16, 16], target_memory=pl.Mem.Vec
            )
            alias = msg
            view = pl.tile.set_validshape(alias, 16, 16)
            result = pl.yield_(view)
        _final = pl.tile.add(result, keep)

    @pl.function(type=pl.FunctionType.AIC)
    def cube(self):
        peer: pl.Tile[[16, 16], pl.FP16, shared[0], pl.Mem.Vec] = pl.tile.create(
            [16, 16], pl.FP16, target_memory=pl.Mem.Vec
        )

    @pl.function(type=pl.FunctionType.Group)
    def group(self, x: pl.Tensor[[64, 16], pl.FP16]):
        self.cube()
        self.vector(x)
""")

    after = _run_to_pass(program, last_pass=None, planner=planner)
    vec = after.get_function("vector")
    cube = after.get_function("cube")
    assert vec is not None and cube is not None

    vec_alloc = _alloc_by_shared_id(vec, "group::data")
    msg_mr = _tile_memref(vec, "msg")
    view_mr = _tile_memref(vec, "view")
    keep_mr = _tile_memref(vec, "keep")
    peer_mr = _tile_memref(cube, "peer")
    seed_mr = _tile_memref(vec, "seed")

    assert msg_mr.base_.same_as(vec_alloc.var)
    assert view_mr.base_.same_as(vec_alloc.var)
    assert (
        _const_int(msg_mr.byte_offset_)
        == _const_int(view_mr.byte_offset_)
        == _const_int(peer_mr.byte_offset_)
    )
    assert _const_int(keep_mr.byte_offset_) == _const_int(msg_mr.byte_offset_) + 512
    assert not seed_mr.base_.same_as(vec_alloc.var)


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("update", ["always", "then", "else"])
def test_shared_loop_init_isolated_from_private_yield(planner: passes.MemoryPlanner, update: str):
    """A private loop update must not overwrite a cross-core shared buffer passed as ``init_values``."""
    selection = "selected = nxt"
    if update != "always":
        selection = f"""if i {"!=" if update == "then" else "=="} 0:
                selected = {"nxt" if update == "then" else "carry"}
            else:
                selected = {"carry" if update == "then" else "nxt"}"""
    program = pl.parse_program(f"""
import pypto.language as pl

shared = pl.MemRef("data", slots=2)

@pl.program
class SharedInitPrivateYield:
    @pl.function(type=pl.FunctionType.AIV)
    def vector(self, x: pl.Tensor[[64, 16], pl.FP16]):
        seed: pl.Tile[[16, 16], pl.FP16, shared[0], pl.Mem.Vec] = pl.tile.load(
            x, [0, 0], [16, 16], target_memory=pl.Mem.Vec
        )
        one = pl.tile.full([16, 16], dtype=pl.FP16, value=1.0)
        for i, (carry,) in pl.range(3, init_values=(seed,)):
            nxt = pl.tile.add(carry, one)
            {selection}
            result = pl.yield_(selected)
        keep: pl.Tile[[16, 16], pl.FP16, shared[1], pl.Mem.Vec] = pl.tile.load(
            x, [16, 0], [16, 16], target_memory=pl.Mem.Vec
        )
        _final = pl.tile.add(result, keep)

    @pl.function(type=pl.FunctionType.AIC)
    def cube(self):
        peer: pl.Tile[[16, 16], pl.FP16, shared[0], pl.Mem.Vec] = pl.tile.create(
            [16, 16], pl.FP16, target_memory=pl.Mem.Vec
        )

    @pl.function(type=pl.FunctionType.Group)
    def group(self, x: pl.Tensor[[64, 16], pl.FP16]):
        self.cube()
        self.vector(x)
""")

    after = _run_to_pass(program, last_pass=None, planner=planner)
    vec = after.get_function("vector")
    cube = after.get_function("cube")
    assert vec is not None and cube is not None

    vec_alloc = _alloc_by_shared_id(vec, "group::data")
    seed_mr = _tile_memref(vec, "seed")
    keep_mr = _tile_memref(vec, "keep")
    nxt_mr = _tile_memref(vec, "nxt")
    peer_mr = _tile_memref(cube, "peer")

    assert seed_mr.base_.same_as(vec_alloc.var)
    assert _const_int(seed_mr.byte_offset_) == _const_int(peer_mr.byte_offset_)
    assert _const_int(keep_mr.byte_offset_) == _const_int(seed_mr.byte_offset_) + 512
    loop = next(stmt for stmt in _walk_stmts(vec.body) if isinstance(stmt, ir.ForStmt))
    result = loop.return_vars[0].type
    assert isinstance(result, ir.TileType) and result.memref is not None
    shared_base = _const_int(seed_mr.byte_offset_)
    for private in (nxt_mr, result.memref):
        assert not private.base_.same_as(vec_alloc.var)
        address = _const_int(private.byte_offset_)
        assert address + 512 <= shared_base or shared_base + 1024 <= address


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_private_loop_carry_still_reuses_in_place(planner: passes.MemoryPlanner):
    """Control case: ordinary private loop carries still reuse ``seed`` in-place with zero backedge copy."""
    program = pl.parse_program("""
import pypto.language as pl

@pl.program
class PrivateLoopCarry:
    @pl.function(type=pl.FunctionType.AIV)
    def vector(self, x: pl.Tensor[[64, 16], pl.FP16]):
        seed = pl.tile.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
        for i, (carry,) in pl.range(3, init_values=(seed,)):
            _use = pl.tile.add(carry, carry)
            msg = pl.tile.load(x, [(i + 1) * 16, 0], [16, 16], target_memory=pl.Mem.Vec)
            result = pl.yield_(msg)
        _final = pl.tile.add(result, result)
""")

    after = _run_to_pass(program, last_pass=None, planner=planner)
    vec = after.get_function("vector")
    assert vec is not None

    seed_mr = _tile_memref(vec, "seed")
    msg_mr = _tile_memref(vec, "msg")
    assert msg_mr.base_.same_as(seed_mr.base_)
    assert _const_int(msg_mr.byte_offset_) == _const_int(seed_mr.byte_offset_)
    assert not _loop_body_moves(vec)


def test_python_print_roundtrip_preserves_memref_metadata_and_defaults():
    """Print/parse round-trip preserves ``declared_space``, ``scope``, ``slot_bytes``, and dynamic slots."""
    program = pl.parse_program("""
import pypto.language as pl

@pl.program
class MetadataRoundtrip:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self):
        _s: pl.Tile[
            [16, 16],
            pl.FP16,
            pl.MemRef("single", declared_space=pl.Mem.Vec, scope=pl.MemRefScope.Group, slot_bytes=2048),
            pl.Mem.Vec,
        ] = pl.tile.create([16, 16], pl.FP16, target_memory=pl.Mem.Vec)
        _m: pl.Tile[
            [16, 16],
            pl.FP16,
            pl.MemRef(
                "ring", slots=2, declared_space=pl.Mem.Vec, scope=pl.MemRefScope.Group, slot_bytes=4096
            )[1],
            pl.Mem.Vec,
        ] = pl.tile.create([16, 16], pl.FP16, target_memory=pl.Mem.Vec)

    @pl.function(type=pl.FunctionType.AIV)
    def vector(self, x: pl.Tensor[[64, 16], pl.FP16]):
        _local_single: pl.Tile[[16, 16], pl.FP16, pl.MemRef("scratch"), pl.Mem.Vec] = pl.tile.load(
            x, [0, 0], [16, 16], target_memory=pl.Mem.Vec
        )
        _local_multi: pl.Tile[[16, 16], pl.FP16, pl.MemRef("local_ring", slots=2)[0], pl.Mem.Vec] = (
            pl.tile.load(x, [16, 0], [16, 16], target_memory=pl.Mem.Vec)
        )
        _s: pl.Tile[
            [16, 16],
            pl.FP16,
            pl.MemRef("single", declared_space=pl.Mem.Vec, scope=pl.MemRefScope.Group, slot_bytes=2048),
            pl.Mem.Vec,
        ] = pl.tile.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
        for i in pl.range(2):
            _dyn: pl.Tile[
                [16, 16],
                pl.FP16,
                pl.MemRef(
                    "ring", slots=2, declared_space=pl.Mem.Vec, scope=pl.MemRefScope.Group, slot_bytes=4096
                )[i % 2],
                pl.Mem.Vec,
            ] = pl.tile.load(x, [i * 16, 0], [16, 16], target_memory=pl.Mem.Vec)

    @pl.function(type=pl.FunctionType.Group)
    def group(self, x: pl.Tensor[[64, 16], pl.FP16]):
        self.cube()
        self.vector(x)
""")

    # Default local MemRefs stay concise with no extra metadata kwargs.
    printed_declared = program.as_python()
    assert 'pl.MemRef("scratch")' in printed_declared
    assert 'pl.MemRef("local_ring", slots=2)[0]' in printed_declared

    reparsed_declared = pl.parse_program(printed_declared)
    ir.assert_structural_equal(program, reparsed_declared)
    assert ir.structural_hash(program) == ir.structural_hash(reparsed_declared)

    for stage in ("InitMemRef", "AllocateMemoryAddr"):
        stage_prog = _run_to_pass(program, stage)
        reparsed = pl.parse_program(stage_prog.as_python())
        ir.assert_structural_equal(stage_prog, reparsed)
        assert ir.structural_hash(stage_prog) == ir.structural_hash(reparsed)

    # Full pipeline under make_roundtrip_instrument checks structural equality after every pass.
    after_full = _run_to_pass(program, last_pass=None, instruments=[ir.make_roundtrip_instrument()])
    vec = after_full.get_function("vector")
    assert vec is not None
    assert _const_int(_alloc_call(_alloc_by_shared_id(vec, "group::single")).args[1]) == 2048
    assert _const_int(_alloc_call(_alloc_by_shared_id(vec, "group::ring")).args[1]) == 8192


def test_closure_ir_memref_preserves_metadata_direct_and_subscript():
    """Outer ``ir.MemRef`` variables preserve ``declared_space``, ``scope``, and ``slot_bytes``."""
    single_box = ir.MemRef(
        "single_box",
        declared_space=pl.Mem.Vec,
        scope=ir.MemRefScope.Group,
        slot_bytes=2048,
    )
    multi_box = ir.MemRef(
        "multi_box",
        slots=2,
        declared_space=pl.Mem.Vec,
        scope=ir.MemRefScope.Group,
        slot_bytes=4096,
    )

    @pl.program
    class ClosureBefore:
        @pl.function(type=pl.FunctionType.AIC)
        def cube(self):
            _s: pl.Tile[[16, 16], pl.FP16, single_box, pl.Mem.Vec] = pl.tile.create(
                [16, 16], pl.FP16, target_memory=pl.Mem.Vec
            )
            _m: pl.Tile[[16, 16], pl.FP16, multi_box[1], pl.Mem.Vec] = pl.tile.create(
                [16, 16], pl.FP16, target_memory=pl.Mem.Vec
            )

        @pl.function(type=pl.FunctionType.AIV)
        def vector(self, x: pl.Tensor[[16, 16], pl.FP16]):
            _s: pl.Tile[[16, 16], pl.FP16, single_box, pl.Mem.Vec] = pl.tile.load(
                x, [0, 0], [16, 16], target_memory=pl.Mem.Vec
            )
            _m: pl.Tile[[16, 16], pl.FP16, multi_box[1], pl.Mem.Vec] = pl.tile.load(
                x, [0, 0], [16, 16], target_memory=pl.Mem.Vec
            )

        @pl.function(type=pl.FunctionType.Group)
        def group(self, x: pl.Tensor[[16, 16], pl.FP16]):
            self.cube()
            self.vector(x)

    @pl.program
    class InlineExpected:
        @pl.function(type=pl.FunctionType.AIC)
        def cube(self):
            _s: pl.Tile[
                [16, 16],
                pl.FP16,
                pl.MemRef(
                    "single_box",
                    declared_space=pl.Mem.Vec,
                    scope=pl.MemRefScope.Group,
                    slot_bytes=2048,
                ),
                pl.Mem.Vec,
            ] = pl.tile.create([16, 16], pl.FP16, target_memory=pl.Mem.Vec)
            _m: pl.Tile[
                [16, 16],
                pl.FP16,
                pl.MemRef(
                    "multi_box",
                    slots=2,
                    declared_space=pl.Mem.Vec,
                    scope=pl.MemRefScope.Group,
                    slot_bytes=4096,
                )[1],
                pl.Mem.Vec,
            ] = pl.tile.create([16, 16], pl.FP16, target_memory=pl.Mem.Vec)

        @pl.function(type=pl.FunctionType.AIV)
        def vector(self, x: pl.Tensor[[16, 16], pl.FP16]):
            _s: pl.Tile[
                [16, 16],
                pl.FP16,
                pl.MemRef(
                    "single_box",
                    declared_space=pl.Mem.Vec,
                    scope=pl.MemRefScope.Group,
                    slot_bytes=2048,
                ),
                pl.Mem.Vec,
            ] = pl.tile.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
            _m: pl.Tile[
                [16, 16],
                pl.FP16,
                pl.MemRef(
                    "multi_box",
                    slots=2,
                    declared_space=pl.Mem.Vec,
                    scope=pl.MemRefScope.Group,
                    slot_bytes=4096,
                )[1],
                pl.Mem.Vec,
            ] = pl.tile.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Vec)

        @pl.function(type=pl.FunctionType.Group)
        def group(self, x: pl.Tensor[[16, 16], pl.FP16]):
            self.cube()
            self.vector(x)

    ir.assert_structural_equal(ClosureBefore, InlineExpected)
    assert ir.structural_hash(ClosureBefore) == ir.structural_hash(InlineExpected)

    after = _run_to_pass(ClosureBefore, "AllocateMemoryAddr")
    reparsed = pl.parse_program(after.as_python())
    ir.assert_structural_equal(after, reparsed)
    assert ir.structural_hash(after) == ir.structural_hash(reparsed)

    cube = after.get_function("cube")
    vec = after.get_function("vector")
    assert cube is not None and vec is not None
    assert _const_int(_alloc_call(_alloc_by_shared_id(vec, "group::single_box")).args[1]) == 2048
    assert _const_int(_alloc_call(_alloc_by_shared_id(vec, "group::multi_box")).args[1]) == 8192
    assert _const_int(_tile_memref(cube, "_s").byte_offset_) == _const_int(
        _tile_memref(vec, "_s").byte_offset_
    )
    assert _const_int(_tile_memref(cube, "_m").byte_offset_) == _const_int(
        _tile_memref(vec, "_m").byte_offset_
    )
    assert _tile_memref(vec, "_m").size_ == 4096


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize(
    "variant",
    ["peer_larger", "explicit_slot_bytes", "contiguous_row_slice", "sibling_strided_slice"],
)
def test_fp4_reinterpret_view_in_oversized_shared_slot(
    planner: passes.MemoryPlanner, variant: str, tmp_path: Path
):
    """Oversized slot capacity does not break dense ``UINT8 -> FP4E2M1X2`` ``reinterpret_view``."""
    if variant == "peer_larger":
        program = pl.parse_program("""
import pypto.language as pl

@pl.program
class Fp4PeerLarger:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self):
        _remote: pl.Tile[[32, 512], pl.UINT8, pl.MemRef("box"), pl.Mem.Vec] = pl.tile.create(
            [32, 512], pl.UINT8, target_memory=pl.Mem.Vec
        )

    @pl.function(type=pl.FunctionType.AIV)
    def vector(
        self, x: pl.Tensor[[32, 256], pl.UINT8], out: pl.Out[pl.Tensor[[32, 512], pl.BF16]]
    ) -> pl.Tensor[[32, 512], pl.BF16]:
        payload: pl.Tile[[32, 256], pl.UINT8, pl.MemRef("box"), pl.Mem.Vec] = pl.tile.load(
            x, [0, 0], [32, 256], target_memory=pl.Mem.Vec
        )
        packed = pl.tile.reinterpret_view(payload, pl.FP4E2M1X2)
        return pl.tile.store(pl.tile.cast(packed, pl.BF16), [0, 0], out)

    @pl.function(type=pl.FunctionType.Group)
    def group(
        self, x: pl.Tensor[[32, 256], pl.UINT8], out: pl.Out[pl.Tensor[[32, 512], pl.BF16]]
    ) -> pl.Tensor[[32, 512], pl.BF16]:
        self.cube()
        return self.vector(x, out)
""")
        expected_total = 16384
        expected_delta = 0
        expected_packed_size = 16384
    elif variant == "explicit_slot_bytes":
        program = pl.parse_program("""
import pypto.language as pl

@pl.program
class Fp4ExplicitSlotBytes:
    @pl.function(type=pl.FunctionType.AIV)
    def vector(
        self, x: pl.Tensor[[32, 256], pl.UINT8], out: pl.Out[pl.Tensor[[32, 512], pl.BF16]]
    ) -> pl.Tensor[[32, 512], pl.BF16]:
        payload: pl.Tile[
            [32, 256],
            pl.UINT8,
            pl.MemRef("box", slots=2, declared_space=pl.Mem.Vec, slot_bytes=16384)[1],
            pl.Mem.Vec,
        ] = pl.tile.load(x, [0, 0], [32, 256], target_memory=pl.Mem.Vec)
        packed = pl.tile.reinterpret_view(payload, pl.FP4E2M1X2)
        return pl.tile.store(pl.tile.cast(packed, pl.BF16), [0, 0], out)
""")
        expected_total = 32768
        expected_delta = 0
        expected_packed_size = 16384
    elif variant == "contiguous_row_slice":
        program = pl.parse_program("""
import pypto.language as pl

@pl.program
class Fp4ContiguousRowSlice:
    @pl.function(type=pl.FunctionType.AIV)
    def vector(
        self, x: pl.Tensor[[32, 256], pl.UINT8], out: pl.Out[pl.Tensor[[32, 512], pl.BF16]]
    ) -> pl.Tensor[[32, 512], pl.BF16]:
        payload: pl.Tile[
            [32, 256], pl.UINT8, pl.MemRef("box", declared_space=pl.Mem.Vec, slot_bytes=16384), pl.Mem.Vec
        ] = pl.tile.load(x, [0, 0], [32, 256], target_memory=pl.Mem.Vec)
        rows = pl.tile.slice(payload, [16, 256], [8, 0])
        packed = pl.tile.reinterpret_view(rows, pl.FP4E2M1X2)
        return pl.tile.store(pl.tile.cast(packed, pl.BF16), [0, 0], out)
""")
        expected_total = 16384
        expected_delta = 8 * 256
        expected_packed_size = 16 * 256
    else:
        program = pl.parse_program("""
import pypto.language as pl

@pl.program
class Fp4SiblingStridedSlice:
    @pl.function(type=pl.FunctionType.AIV)
    def vector(
        self, x: pl.Tensor[[32, 256], pl.UINT8], out: pl.Out[pl.Tensor[[32, 512], pl.BF16]]
    ) -> pl.Tensor[[32, 512], pl.BF16]:
        payload: pl.Tile[
            [32, 256], pl.UINT8, pl.MemRef("box", declared_space=pl.Mem.Vec, slot_bytes=16384), pl.Mem.Vec
        ] = pl.tile.load(x, [0, 0], [32, 256], target_memory=pl.Mem.Vec)
        _strided = pl.tile.slice(payload, [32, 128], [0, 0])
        packed = pl.tile.reinterpret_view(payload, pl.FP4E2M1X2)
        return pl.tile.store(pl.tile.cast(packed, pl.BF16), [0, 0], out)
""")
        expected_total = 16384
        expected_delta = 0
        expected_packed_size = 16384

    after = _run_to_pass(program, "AllocateMemoryAddr", planner=planner)
    vec = after.get_function("vector")
    assert vec is not None
    payload_mr = _tile_memref(vec, "payload")
    packed_mr = _tile_memref(vec, "packed")
    box_alloc = [stmt for stmt in _alloc_stmts(vec) if stmt.var.same_as(payload_mr.base_)]
    assert len(box_alloc) == 1
    assert _const_int(_alloc_call(box_alloc[0]).args[1]) == expected_total
    assert packed_mr.base_.same_as(payload_mr.base_)
    assert _const_int(packed_mr.byte_offset_) == _const_int(payload_mr.byte_offset_) + expected_delta
    assert packed_mr.size_ == expected_packed_size

    # Exercise the emitter as well as placement. The cast consumes the packed alias.
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
        ir.compile(program, output_dir=str(tmp_path), backend_type=BackendType.Ascend950, skip_ptoas=True)
    pto = "\n".join(path.read_text() for path in tmp_path.rglob("*.pto"))
    assert any("pto.tcvt " in line and "dtype=!pto.f4E2M1x2" in line for line in pto.splitlines())


@pytest.mark.parametrize("case", ["strided_col_slice", "nested_strided_slice", "dynamic_slot_index"])
def test_fp4_reinterpret_view_rejects_non_contiguous_in_oversized_slot(case: str):
    """Non-contiguous slices and dynamic slot indices inside an oversized slot are still rejected."""
    if case == "strided_col_slice":
        body = """
        payload: pl.Tile[
            [32, 256], pl.UINT8, pl.MemRef("box", declared_space=pl.Mem.Vec, slot_bytes=16384), pl.Mem.Vec
        ] = pl.tile.load(x, [0, 0], [32, 256], target_memory=pl.Mem.Vec)
        sub = pl.tile.slice(payload, [32, 128], [0, 0])
        _packed = pl.tile.reinterpret_view(sub, pl.FP4E2M1X2)
"""
        params = "self, x: pl.Tensor[[32, 256], pl.UINT8]"
    elif case == "nested_strided_slice":
        body = """
        payload: pl.Tile[
            [32, 256], pl.UINT8, pl.MemRef("box", declared_space=pl.Mem.Vec, slot_bytes=16384), pl.Mem.Vec
        ] = pl.tile.load(x, [0, 0], [32, 256], target_memory=pl.Mem.Vec)
        sub = pl.tile.slice(payload, [32, 128], [0, 0])
        nested = pl.tile.slice(sub, [16, 128], [0, 0])
        _packed = pl.tile.reinterpret_view(nested, pl.FP4E2M1X2)
"""
        params = "self, x: pl.Tensor[[32, 256], pl.UINT8]"
    else:
        body = """
        payload: pl.Tile[
            [32, 256],
            pl.UINT8,
            pl.MemRef("box", slots=2, declared_space=pl.Mem.Vec, slot_bytes=16384)[slot],
            pl.Mem.Vec,
        ] = pl.tile.load(x, [0, 0], [32, 256], target_memory=pl.Mem.Vec)
        _packed = pl.tile.reinterpret_view(payload, pl.FP4E2M1X2)
"""
        params = "self, x: pl.Tensor[[32, 256], pl.UINT8], slot: pl.Scalar[pl.INDEX]"

    program = pl.parse_program(f"""
import pypto.language as pl

@pl.program
class Fp4InvalidAlias:
    @pl.function(type=pl.FunctionType.AIV)
    def vector({params}):
{body}
""")
    with pytest.raises(ValueError, match="FP4E2M1X2 UB alias requires a contiguous byte-carrier tile"):
        passes.init_mem_ref()(program)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
