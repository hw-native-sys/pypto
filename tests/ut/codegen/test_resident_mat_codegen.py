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


def _tile_update(target_memory=None):
    @pl.jit
    def _update(
        base: pl.Tensor[[32, 32], pl.FP32],
        patch: pl.Tensor[[16, 32], pl.BF16],
        weight: pl.Tensor[[32, 32], pl.FP32],
        out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
    ):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="resident"):
            mat = pl.load(base, [0, 0], [32, 32], target_memory=target_memory)
            for _ in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                src = pl.cast(pl.load(patch, [0, 0], [16, 32]), pl.FP32)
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
def test_partial_insert_shares_cube_reservation(tmp_path, planner):
    _compile(tmp_path, planner, _tile_update())
    files = list(tmp_path.rglob("*.pto"))
    text = "\n".join(path.read_text() for path in files)
    cube, vec = text.split("func.func @resident_aiv", 1)
    reservation = re.search(r'pto.reserve_buffer \{name = "([^"]+)", size = 4096', cube)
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


def test_resident_update_reports_address_planner_requirement(tmp_path):
    with pytest.raises(PartialCodegenError, match="resident L1 update requires the PyPTO or DSA_RP"):
        _compile(tmp_path, passes.MemoryPlanner.PTOAS, _tile_update())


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
