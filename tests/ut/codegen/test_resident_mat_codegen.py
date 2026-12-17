# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""The NZ insert and cube read must refer to the same reserved L1 storage."""

import re

import pypto
import pypto.language as pl
import pytest
from pypto import ir
from pypto.backend import BackendType
from pypto.backend.driver import PartialCodegenError
from pypto.pypto_core import passes


def _tile_update(target_memory=None, mat_dtype=pl.FP32):
    patch_dtype = pl.FP32 if mat_dtype == pl.BF16 else pl.BF16

    @pl.jit
    def _update(
        base: pl.Tensor[[32, 32], mat_dtype],
        patch: pl.Tensor[[16, 32], patch_dtype],
        weight: pl.Tensor[[32, 32], mat_dtype],
        out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
    ):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="resident"):
            mat = pl.load(base, [0, 0], [32, 32], target_memory=target_memory)
            for _ in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                src = pl.cast(pl.load(patch, [0, 0], [16, 32]), mat_dtype)
                mat = pl.assemble(mat, src, [16, 0])
            rhs = pl.load(weight, [0, 0], [32, 32])
            out = pl.store(pl.matmul(mat, rhs), [0, 0], out)
        return out

    return _update


def _compile(tmp_path, planner, program):
    with passes.PassContext([], memory_planner=planner):
        ir.compile(
            program.specialize(),
            output_dir=str(tmp_path),
            backend_type=BackendType.Ascend950,
            dump_passes=False,
            skip_ptoas=True,
        )


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("mat_dtype", [pl.BF16, pl.FP32])
def test_partial_insert_shares_cube_reservation(tmp_path, planner, mat_dtype):
    _compile(tmp_path, planner, _tile_update(mat_dtype=mat_dtype))
    files = list(tmp_path.rglob("*.pto"))
    text = "\n".join(path.read_text() for path in files)
    cube, vec = text.split("func.func @resident_aiv", 1)
    size = 32 * 32 * mat_dtype.get_byte()
    reservation = re.search(rf'pto.reserve_buffer \{{name = "([^"]+)", size = {size}\b', cube)
    assert reservation and f'name = "{reservation[1]}", peer_func = @resident_aic' in vec
    for peer, operation in ((cube, "reserve_buffer"), (vec, "import_reserved_buffer")):
        addr = re.search(rf"(%\w+) = pto\.{operation}\b", peer)
        assert addr
        wide = re.search(rf"(%\w+) = arith.extui {addr[1]} :", peer)
        assert wide
        handle = re.search(rf"(%\w+) = pto.alloc_tile addr = {wide[1]}\b", peer)
        assert handle
        if operation == "import_reserved_buffer":
            assert re.search(rf"pto.tinsert .*outs\({handle[1]} :", peer)
        else:
            assert re.search(rf"pto.(?:subview|treshape|tmov).*{handle[1]}\b", peer)
    vec_events = re.search(
        r"pto.wait_intra_block <PIPE_MTE3>, (\d+).*?pto.tinsert\b.*?pto.set_intra_block <PIPE_MTE3>, (\d+)",
        vec,
        re.DOTALL,
    )
    assert vec_events
    ready, done = map(int, vec_events.groups())
    cube_events = re.findall(r"pto.(set|wait)_intra_block <PIPE_MTE1>, (\d+)", cube)
    assert [(op, int(event)) for op, event in cube_events] == [
        ("set", ready),
        ("wait", done),
        ("set", ready + 16),
        ("wait", done + 16),
    ]
    assert "pto.tstore" not in vec
    assert "pto.tmatmul" in cube


def test_two_mat_descriptors_share_one_reservation(tmp_path):
    """Multiple explicit bindings are lowered to the same reserved L1 address."""

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.AIC)
        def main(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
            address = pl.reserve_buffer(name="mat_slot", size=512)
            lhs = pl.tile.bind_reserved_mat(address, [16, 16], pl.FP16)
            rhs = pl.tile.bind_reserved_mat(address, [16, 16], pl.FP16)
            acc = pl.matmul(lhs, rhs, out_dtype=pl.FP32)
            return pl.store(acc, [0, 0], out)

    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        ir.compile(
            Program,
            output_dir=str(tmp_path),
            backend_type=BackendType.Ascend950,
            dump_passes=False,
            skip_ptoas=True,
        )
    text = next(tmp_path.rglob("main.pto")).read_text()
    reservations = re.findall(r"(%\w+) = pto.reserve_buffer\b", text)
    assert len(reservations) == 1
    widened = re.findall(rf"(%\w+) = arith.extui {reservations[0]} :", text)
    assert len(widened) == 2
    assert all(re.search(rf"pto.alloc_tile addr = {addr}\b", text) for addr in widened)


@pytest.mark.parametrize("mat_dtype", [pl.BF16, pl.FP32])
def test_resident_update_reports_address_planner_requirement(tmp_path, mat_dtype):
    with pytest.raises(PartialCodegenError, match="resident L1 update requires the PyPTO or DSA_RP"):
        _compile(tmp_path, passes.MemoryPlanner.PTOAS, _tile_update(mat_dtype=mat_dtype))


def test_explicit_vec_target_keeps_its_placement(tmp_path):
    with pytest.raises(pypto.Error, match="crosses the AIV -> AIC boundary implicitly"):
        _compile(tmp_path, passes.MemoryPlanner.PYPTO, _tile_update(pl.Mem.Vec))


@pl.jit
def _two_updates(
    base: pl.Tensor[[48, 32], pl.FP32],
    patch: pl.Tensor[[16, 32], pl.BF16],
    weight: pl.Tensor[[32, 32], pl.FP32],
    out: pl.Out[pl.Tensor[[48, 32], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="two_updates"):
        mat = pl.slice(base, [48, 32], [0, 0])
        for _ in pl.split_aiv(2, mode=pl.SplitMode.NONE):
            src = pl.cast(patch, pl.FP32)
            mat = pl.assemble(mat, src, [16, 0])
            mat = pl.assemble(mat, src, [32, 0])
        out[:, :] = pl.matmul(mat, weight, out_dtype=pl.FP32)
    return out


def test_tensor_updates_reuse_one_reservation(tmp_path):
    _compile(tmp_path, passes.MemoryPlanner.PYPTO, _two_updates)
    text = next(tmp_path.rglob("two_updates.pto")).read_text()
    cube, vec = text.split("func.func @two_updates_aiv", 1)
    assert cube.count("pto.reserve_buffer ") == vec.count("pto.import_reserved_buffer ") == 1
    writes = re.findall(r"pto.tinsert .*outs\((%\w+) :", vec)
    assert len(writes) == 2 and writes[0] == writes[1]
    assert "pto.tstore" not in vec
    assert "pto.tmatmul" in cube


@pl.jit
def _loop_updates(
    base: pl.Tensor[[48, 32], pl.FP32],
    patch: pl.Tensor[[16, 32], pl.BF16],
    weight: pl.Tensor[[32, 32], pl.FP32],
    out: pl.Out[pl.Tensor[[48, 32], pl.FP32]],
    steps: pl.Scalar[pl.INDEX],
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="loop_updates"):
        mat = pl.slice(base, [48, 32], [0, 0])
        for _, (carry, row) in pl.range(steps, init_values=(mat, pl.const(16, pl.INDEX))):
            for _lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                carry = pl.assemble(carry, pl.cast(patch, pl.FP32), [row, 0])
            updated, _next_row = pl.yield_(carry, row + 16)
        out[:, :] = pl.matmul(updated, weight, out_dtype=pl.FP32)
    return out


def test_loop_carried_mat_keeps_its_reservation(tmp_path):
    _compile(tmp_path, passes.MemoryPlanner.PYPTO, _loop_updates)
    text = next(tmp_path.rglob("loop_updates.pto")).read_text()
    cube, vec = text.split("func.func @loop_updates_aiv", 1)
    cube_init, cube_loop = cube.split("scf.for", 1)
    vec_init, vec_loop = vec.split("scf.for", 1)
    cube_body, cube_final = cube_loop.split("\n  }", 1)
    vec_body, _ = vec_loop.split("\n  }", 1)
    assert cube_init.count("pto.reserve_buffer ") == vec_init.count("pto.import_reserved_buffer ") == 1
    assert cube_body.count("pto.set_intra_block") == cube_body.count("pto.wait_intra_block") == 2
    assert "pto.tmatmul" in cube_final
    assert (
        vec_body.index("pto.wait_intra_block")
        < vec_body.index("pto.tinsert")
        < vec_body.index("pto.set_intra_block")
    )
    assert re.search(r"iter_args\([^)]*\) -> \(index\)", vec_body)
    assert "scf.yield" in vec_body
    assert "pto.tpush_to_aic" not in vec


def test_shared_update_cannot_overwrite_another_loops_seed(tmp_path):
    @pl.jit
    def update(
        base: pl.Tensor[[32, 32], pl.FP32],
        patch: pl.Tensor[[16, 32], pl.BF16],
        weight: pl.Tensor[[32, 32], pl.FP32],
        out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
        steps: pl.Scalar[pl.INDEX],
    ):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="two_consumers"):
            mat = pl.load(base, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            for _lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                src = pl.cast(pl.load(patch, [0, 0], [16, 32]), pl.FP32)
                updated = pl.assemble(mat, src, [16, 0])
            for i, _original in pl.while_(init_values=(0, mat)):
                pl.cond(i < steps)
                replacement = pl.load(weight, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
                _next, rhs = pl.yield_(i + 1, replacement)
            out = pl.store(pl.matmul(updated, rhs), [0, 0], out)
        return out

    with pytest.raises(ValueError, match="exclusive use of the overwritten SSA value"):
        _compile(tmp_path, passes.MemoryPlanner.PYPTO, update)
