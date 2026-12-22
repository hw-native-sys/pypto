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


def _w13_panel(width, scratch_cols, draft, startup=30):
    """Keep the W13 weight transport, replacing unpack and scales with a synthetic NZ source."""
    slot = 16 * (256 if draft else 384) * 4
    result_bytes = 2 * slot
    half = width // 2
    result_cols = min(half, 128)
    # Both arms are type-checked before constant folding.
    main_cols = min(width, 256)
    tail_cols = min(width, 128)
    tail_offset = width - tail_cols

    @pl.program
    class W13:
        @pl.function(type=pl.FunctionType.AIC)
        def cube(self, x: pl.Tensor[[16, 2112], pl.FP8E4M3FN]):
            pl.func_attr({"split_aiv": True})
            ring: pl.Ptr = pl.system.reserve_buffer(name="weights", size=327680)
            w = pl.tile.from_buffer(ring, [128, 2560], pl.FP8E4M3FN)
            result = pl.system.import_peer_buffer(name="results", peer_func="vector")
            pl.system.aic_initialize_pipe(result, dir_mask=1, slot_size=slot, slot_num=2, id=1)
            if draft:
                tail = pl.system.import_peer_buffer(name="tail", peer_func="vector")
                pl.system.aic_initialize_pipe(tail, dir_mask=1, slot_size=4096, slot_num=2, id=2)
            pl.system.set_intra_block(14, pipe=pl.PipeType.MTE1)
            pl.system.set_intra_block(startup, pipe=pl.PipeType.MTE1)
            a = pl.load(x, [0, 0], [16, scratch_cols], target_memory=pl.Mem.Mat)
            left = pl.tile.extract(a, 0, 0, [16, 64], target_memory=pl.Mem.Left)
            gate = pl.tile.create([16, width], pl.FP32, target_memory=pl.Mem.Acc)
            up = pl.tile.create([16, width], pl.FP32, target_memory=pl.Mem.Acc)
            for batch in pl.range(10):
                for bank in pl.unroll(2):
                    for part in pl.unroll(4):
                        for lane in pl.unroll(2):
                            if part == 0:
                                pl.system.wait_intra_block(
                                    pl.cast(4 + lane * 16 + bank, pl.INT32), pipe=pl.PipeType.MTE1
                                )
                            right = pl.tile.extract(
                                w,
                                (part % 2) * 64,
                                (lane * 4 + bank * 2 + part // 2) * 320,
                                [64, width],
                                target_memory=pl.Mem.Right,
                            )
                            if part == 3:
                                pl.system.set_intra_block(
                                    pl.cast(6 + lane * 16 + bank, pl.INT32), pipe=pl.PipeType.MTE1
                                )
                            if lane == 0:
                                gate = pl.tile.matmul_acc(
                                    gate, left, right, init_cond=(batch + bank + part == 0)
                                )
                            else:
                                up = pl.tile.matmul_acc(up, left, right, init_cond=(batch + bank + part == 0))
            if width == 64:
                pl.system.tpush_to_aiv(gate, split=0, id=2)
                pl.system.tpush_to_aiv(up, split=0, id=2)
            elif width == 320:
                gate_main = pl.tile.slice(gate, [16, main_cols], [0, 0])
                up_main = pl.tile.slice(up, [16, main_cols], [0, 0])
                gate_tail = pl.tile.slice(gate, [16, tail_cols], [0, tail_offset])
                up_tail = pl.tile.slice(up, [16, tail_cols], [0, tail_offset])
                pl.system.tpush_to_aiv(gate_main, split=2, id=1)
                pl.system.tpush_to_aiv(up_main, split=2, id=1)
                pl.system.tpush_to_aiv(gate_tail, split=2, id=1)
                pl.system.tpush_to_aiv(up_tail, split=2, id=1)
            else:
                pl.system.tpush_to_aiv(gate, split=2, id=1)
                pl.system.tpush_to_aiv(up, split=2, id=1)

        @pl.function(type=pl.FunctionType.AIV)
        def vector(self, x: pl.Tensor[[16, 2112], pl.FP8E4M3FN]):
            pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
            peer: pl.Ptr = pl.system.import_peer_buffer(name="weights", peer_func="cube")
            dst = pl.tile.from_buffer(peer, [128, 1280], pl.BF16)
            ring = pl.system.reserve_buffer(name="results", size=result_bytes)
            pl.system.aiv_initialize_pipe(ring, dir_mask=1, slot_size=slot, slot_num=2, id=1)
            if draft:
                tail = pl.system.reserve_buffer(name="tail", size=8192)
                pl.system.aiv_initialize_pipe(tail, dir_mask=1, slot_size=4096, slot_num=2, id=2)
            pl.system.wait_intra_block(14, pipe=pl.PipeType.MTE3)
            lane = pl.tile.get_subblock_idx()
            src: pl.Tile[
                [128, half],
                pl.BF16,
                pl.Mem.Vec,
                pl.TileView(
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.row_major,
                    fractal=512,
                    compact=pl.CompactMode.row_plus_one,
                ),
            ] = pl.tile.create([128, half], pl.BF16, target_memory=pl.Mem.Vec)
            for batch in pl.range(10):
                for bank in pl.unroll(2):
                    if batch > 0:
                        pl.system.wait_intra_block(pl.cast(6 + bank, pl.INT32), pipe=pl.PipeType.MTE3)
                    for packet in pl.unroll(2):
                        if lane == 0:
                            dst = pl.tile.assemble(dst, src, [0, bank * 320 + packet * 160])
                        else:
                            dst = pl.tile.assemble(dst, src, [0, 640 + bank * 320 + packet * 160])
                    pl.system.set_intra_block(pl.cast(4 + bank, pl.INT32), pipe=pl.PipeType.MTE3)
            for bank in pl.unroll(2):
                pl.system.wait_intra_block(pl.cast(6 + bank, pl.INT32), pipe=pl.PipeType.MTE3)
            for _ in pl.unroll(2):
                if width == 64:
                    narrow = pl.system.tpop_from_aic(shape=[16, 64], dtype=pl.FP32, split=0, id=2)
                    pl.system.tfree_to_aic(narrow, id=2)
                else:
                    value = pl.system.tpop_from_aic(shape=[16, result_cols], dtype=pl.FP32, split=2, id=1)
                    pl.system.tfree_to_aic(value, id=1)
            if width == 320:
                for _ in pl.unroll(2):
                    last = pl.system.tpop_from_aic(shape=[16, 64], dtype=pl.FP32, split=2, id=1)
                    pl.system.tfree_to_aic(last, id=1)

        @pl.function(type=pl.FunctionType.Group)
        def pair(self, x: pl.Tensor[[16, 2112], pl.FP8E4M3FN]):
            self.cube(x)
            self.vector(x)

    return W13


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    ("width", "draft"), [(64, True), (128, True), (256, True), (320, True), (256, False), (320, False)]
)
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("scratch_cols", [64, 2112])
def test_w13_panel(tmp_path, width, draft, planner, scratch_cols):
    with passes.PassContext([], memory_planner=planner):
        ir.compile(
            _w13_panel(width, scratch_cols, draft),
            output_dir=str(tmp_path),
            backend_type=BackendType.Ascend950,
            dump_passes=False,
            skip_ptoas=False,
        )
    text = next(tmp_path.rglob("pair.pto")).read_text()
    assert text.count('pto.reserve_buffer {name = "weights"') == 1
    assert text.count('pto.import_reserved_buffer {name = "weights"') == 1
    assert 'name = "weights", peer_func = @cube' in text
    assert "pto.tstore " not in text and text.count("pto.tload ") == 1
    assert text.count("pto.tpush_to_aiv(") == (4 if width == 320 else 2)
    assert text.count("pto.tpop_from_aic") == (4 if width == 320 else 2)
    fifo = "{id = 2, split = 0}" if width == 64 else "{id = 1, split = 2}"
    assert all(
        fifo in line
        for line in text.splitlines()
        if "pto.tpush_to_aiv" in line or "pto.tpop_from_aic" in line
    )
    writes = re.findall(r"pto.tinsert ins\(%\w+, %c0_index, %c(\d+)_index", text)
    assert list(map(int, writes)) == [0, 640, 160, 800, 320, 960, 480, 1120]
    reads = re.findall(r"pto.textract ins\(%\w+, %c(\d+)_index, %c(\d+)_index .*?rows=128, cols=2560", text)
    assert [(int(r), int(c)) for r, c in reads] == [
        (row, col + lane) for col in (0, 320, 640, 960) for row in (0, 64) for lane in (0, 1280)
    ]
    cpp = (tmp_path / "ptoas" / "pair.cpp").read_text()
    cube, vec = cpp.split("#if defined(__DAV_VEC__)", 1)
    base = _mat_address(cube, 128, 2560)
    assert base == _mat_address(vec, 128, 1280)
    scratch = _mat_address(cube, 16, scratch_cols)
    assert scratch + 16 * scratch_cols <= base or base + 327680 <= scratch
    for side in (cube, vec):
        bases = re.findall(r"= TPipe<(\d+), Direction::DIR_C2V,", side)
        assert len(set(bases)) == len(bases) == (2 if draft else 1)
        occupied = {int(b) + i for b in bases for i in (0, 1, 16, 17)}
        assert occupied.isdisjoint({4, 5, 6, 7, 14, 20, 21, 22, 23, 30})
    assert _transport(cube, "TEXTRACT") == [
        "set14",
        "set30",
        "TEXTRACT",
        "wait4",
        "TEXTRACT",
        "wait20",
        *(["TEXTRACT"] * 6),
        "set6",
        "TEXTRACT",
        "set22",
        "wait5",
        "TEXTRACT",
        "wait21",
        *(["TEXTRACT"] * 6),
        "set7",
        "TEXTRACT",
        "set23",
    ]
    assert _transport(vec, "TINSERT") == [
        "wait14",
        "wait6",
        *(["TINSERT"] * 4),
        "set4",
        "wait7",
        *(["TINSERT"] * 4),
        "set5",
        "wait6",
        "wait7",
    ]


def _mat_address(cpp, rows, cols):
    """Follow EmitC's TASSIGN through the address cast to the physical L1 constant."""
    tile = re.search(rf"Tile<TileType::Mat, \w+, {rows}, {cols}, [^>]+> (\w+)", cpp)
    assert tile
    address = dict(re.findall(r"TASSIGN\((\w+), (\w+)\);", cpp))[tile[1]]
    source = dict(re.findall(r"uint64_t (\w+) = \(uint64_t\) (\w+);", cpp))[address]
    return int(dict(re.findall(r"const int64_t (\w+) = (\d+);", cpp))[source])


def _transport(cpp, operation):
    constants = dict(re.findall(r"const int32_t (\w+) = (\d+);", cpp))
    return [
        access or event + constants.get(arg, arg)
        for access, event, arg in re.findall(
            rf"({operation})\(|(set|wait)_intra_block\(PIPE_MTE[13], (\w+)\)", cpp
        )
    ]


def test_w13_requires_address_planning(tmp_path):
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PTOAS):
        with pytest.raises(RuntimeError, match="PyPTO or DSA_RP"):
            ir.compile(
                _w13_panel(256, 64, False),
                output_dir=str(tmp_path),
                backend_type=BackendType.Ascend950,
                dump_passes=False,
                skip_ptoas=True,
            )


@pytest.mark.ptoas_compile
def test_w13_reject_fifo_alias(tmp_path):
    with pytest.raises(RuntimeError, match="event 16 conflicts with TPipe"):
        ir.compile(
            _w13_panel(128, 64, True, startup=16),
            output_dir=str(tmp_path),
            backend_type=BackendType.Ascend950,
            dump_passes=False,
            skip_ptoas=False,
        )


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.ptoas_compile
@pytest.mark.parametrize("inner", [32, 64])
def test_cross_view_writes_survive_optimization(tmp_path, planner, inner):
    """The CPU-side optimizer cannot see a value use of either gather result."""

    @pl.program
    class Shared:
        @pl.function(type=pl.FunctionType.AIC)
        def kernel(
            self, x: pl.Tensor[[128, 64], pl.FP16], out: pl.Out[pl.Tensor[[64, 64], pl.FP32]]
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            addr: pl.Ptr = pl.system.reserve_buffer(name="shared", size=8192)
            a = pl.tile.from_buffer(addr, [64, 64], pl.FP16)
            alias = addr
            b = pl.tile.from_buffer(alias, [64, inner], pl.FP16)
            _first = pl.tile.gather_row(a, x, [0, 0], [0, 0], [64, 64])
            left = pl.tile.move(b, target_memory=pl.Mem.Left)
            _second = pl.tile.gather_row(b, x, [0, 0], [64, 0], [64, inner])
            right = pl.tile.extract(a, 0, 0, [inner, 64], target_memory=pl.Mem.Right)
            return pl.tile.store(pl.tile.matmul(left, right), [0, 0], out)

    with passes.PassContext([], memory_planner=planner):
        ir.compile(
            Shared,
            output_dir=str(tmp_path),
            backend_type=BackendType.Ascend950,
            dump_passes=False,
            skip_ptoas=False,
        )
    text = next(tmp_path.rglob("*.pto")).read_text()
    assert text.count("pto.reserve_buffer") == 1
    assert text.count("pto.tload ") == 2
    assert re.findall(r"pto\.(tload|tmov|textract) ", text) == ["tload", "tmov", "tload", "textract"]
    addresses = re.findall(r"arith.extui (%\w+) : i32 to i64", text)
    assert len(addresses) == 2 and len(set(addresses)) == 1
    cpp = (tmp_path / "ptoas" / "kernel.cpp").read_text()
    intervals = re.split(r"(?:TLOAD|TMOV|TEXTRACT)\(", cpp)[1:-1]
    for interval, (src, dst) in zip(intervals, [(2, 1), (1, 2), (2, 1)], strict=True):
        pair = rf"PIPE_MTE{src}, PIPE_MTE{dst}, (EVENT_ID\d+)"
        assert re.search(
            rf"set_flag\({pair}\);.*wait_flag\(PIPE_MTE{src}, PIPE_MTE{dst}, \1\)", interval, re.S
        )


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("op", ["transpose_view", "reshape", "assemble"])
def test_reserved_mat_result_handle(tmp_path, planner, op):
    """Views need an SSA definition. A partial Acc insert needs the original Mat destination."""
    operation = {
        "transpose_view": "y = pl.tile.transpose_view(w)",
        "reshape": "y = pl.tile.reshape(w, [32, 128])",
        "assemble": """lhs = pl.tile.move(w, target_memory=pl.Mem.Left)
        rhs = pl.tile.extract(w, 0, 0, [64,32], target_memory=pl.Mem.Right)
        y = pl.tile.assemble(mat, pl.tile.matmul(lhs, rhs), [0,32])""",
    }[op]
    program = pl.parse_program(f"""
@pl.program
class Shared:
    @pl.function(type=pl.FunctionType.AIC)
    def kernel(self, x: pl.Tensor[[64,64],pl.FP16],
               out: pl.Out[pl.Tensor[[32,32],pl.FP32]]) -> pl.Tensor[[32,32],pl.FP32]:
        base: pl.Ptr = pl.reserve_buffer(name="weights", size=8192)
        mat = pl.tile.from_buffer(base, [64,64], pl.FP16)
        w = pl.tile.gather_row(mat, x, [0,0], [0,0], [64,64])
        {operation}
        left = pl.tile.extract(y, 0, 0, [32,32], target_memory=pl.Mem.Left)
        right = pl.tile.extract(y, 0, 0, [32,32], target_memory=pl.Mem.Right)
        return pl.tile.store(pl.tile.matmul(left, right), [0,0], out)
""")
    with passes.PassContext([], memory_planner=planner):
        ir.compile(
            program,
            output_dir=str(tmp_path),
            backend_type=BackendType.Ascend950,
            dump_passes=False,
            skip_ptoas=False,
        )
    text = (tmp_path / "ptoas" / "kernel.pto").read_text()
    assert text.count("pto.reserve_buffer") == 1
    assert "pto.tinsert " in text if op == "assemble" else "pto.treshape " in text


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_reserved_mat_slice_move(tmp_path, planner):
    """Move keeps the slice in codegen, whereas extract can fold it into its offsets."""

    @pl.program
    class Shared:
        @pl.function(type=pl.FunctionType.AIC)
        def kernel(
            self, x: pl.Tensor[[64, 64], pl.FP16], out: pl.Out[pl.Tensor[[64, 64], pl.FP32]]
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            base: pl.Ptr = pl.reserve_buffer(name="weights", size=8192)
            mat = pl.tile.from_buffer(base, [64, 64], pl.FP16)
            w = pl.tile.gather_row(mat, x, [0, 0], [0, 0], [64, 64])
            window = pl.tile.slice(w, [64, 32], [0, 32])
            left = pl.tile.move(window, target_memory=pl.Mem.Left)
            right = pl.tile.extract(w, 0, 0, [32, 64], target_memory=pl.Mem.Right)
            return pl.tile.store(pl.tile.matmul(left, right), [0, 0], out)

    with passes.PassContext([], memory_planner=planner):
        ir.compile(
            Shared,
            output_dir=str(tmp_path),
            backend_type=BackendType.Ascend950,
            dump_passes=False,
            skip_ptoas=False,
        )
    text = (tmp_path / "ptoas" / "kernel.pto").read_text()
    window = re.search(r"(%\w+) = pto\.subview .* sizes \[64, 32\]", text)
    assert window and f"pto.tmov ins({window[1]} " in text


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_adjacent_mat_reservations_stay_distinct(tmp_path, planner):
    @pl.program
    class Adjacent:
        @pl.function(type=pl.FunctionType.AIC)
        def kernel(
            self, x: pl.Tensor[[96, 64], pl.FP16], out: pl.Out[pl.Tensor[[64, 64], pl.FP32]]
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            first: pl.Ptr = pl.system.reserve_buffer(name="first", size=4096, base=0)
            second: pl.Ptr = pl.system.reserve_buffer(name="second", size=4096, base=4096)
            a = pl.tile.from_buffer(first, [64, 32], pl.FP16)
            b = pl.tile.from_buffer(second, [32, 64], pl.FP16)
            lhs = pl.tile.gather_row(a, x, [0, 0], [0, 0], [64, 32])
            rhs = pl.tile.gather_row(b, x, [0, 0], [64, 0], [32, 64])
            left = pl.tile.move(lhs, target_memory=pl.Mem.Left)
            right = pl.tile.move(rhs, target_memory=pl.Mem.Right)
            return pl.tile.store(pl.tile.matmul(left, right), [0, 0], out)

    with passes.PassContext([], memory_planner=planner):
        ir.compile(
            Adjacent,
            output_dir=str(tmp_path),
            backend_type=BackendType.Ascend950,
            dump_passes=False,
            skip_ptoas=False,
        )
    cpp = (tmp_path / "ptoas" / "kernel.cpp").read_text()
    assert _mat_address(cpp, 64, 32) == 0
    assert _mat_address(cpp, 32, 64) == 4096


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_group_mat_offset(tmp_path, planner):
    @pl.program
    class Offset:
        @pl.function(type=pl.FunctionType.AIC)
        def cube(self, x: pl.Tensor[[64, 32], pl.BF16]):
            base: pl.Ptr = pl.reserve_buffer(name="weights", size=8192, base=8192)
            w = pl.tile.from_buffer(base, [64, 32], pl.BF16, byte_offset=4096)
            output = pl.import_peer_buffer(name="result", peer_func="vector")
            pl.system.aic_initialize_pipe(output, dir_mask=1, slot_size=16384, slot_num=2, id=1)
            scratch = pl.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            pl.system.wait_intra_block(5, pipe=pl.PipeType.MTE1)
            left = pl.tile.move(w, target_memory=pl.Mem.Left)
            right = pl.tile.move(scratch, target_memory=pl.Mem.Right)
            result = pl.tile.matmul(left, right)
            pl.system.tpush_to_aiv(result, split=0, id=1)

        @pl.function(type=pl.FunctionType.AIV)
        def vector(self, x: pl.Tensor[[64, 32], pl.BF16]):
            peer: pl.Ptr = pl.import_peer_buffer(name="weights", peer_func="cube")
            other: pl.Ptr = pl.system.import_peer_buffer(name="weights", peer_func="cube")
            a = pl.tile.from_buffer(peer, [64, 32], pl.BF16, byte_offset=4096)
            b = pl.tile.from_buffer(other, [64, 32], pl.BF16, byte_offset=8192 - 4096)
            ring = pl.reserve_buffer(name="result", size=32768)
            pl.system.aiv_initialize_pipe(ring, dir_mask=1, slot_size=16384, slot_num=2, id=1)
            src: pl.Tile[
                [32, 32],
                pl.BF16,
                pl.Mem.Vec,
                pl.TileView(
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.row_major,
                    fractal=512,
                    compact=pl.CompactMode.row_plus_one,
                ),
            ] = pl.tile.create([32, 32], pl.BF16, target_memory=pl.Mem.Vec)
            _first = pl.tile.assemble(a, src, [0, 0])
            _second = pl.tile.assemble(b, src, [32, 0])
            pl.system.set_intra_block(5, pipe=pl.PipeType.MTE3)
            result = pl.system.tpop_from_aic(shape=[64, 32], dtype=pl.FP32, split=0, id=1)
            pl.system.tfree_to_aic(result, split=0, id=1)

        @pl.function(type=pl.FunctionType.Group)
        def pair(self, x: pl.Tensor[[64, 32], pl.BF16]):
            self.cube(x)
            self.vector(x)

    with passes.PassContext([], memory_planner=planner):
        ir.compile(
            Offset,
            output_dir=str(tmp_path),
            backend_type=BackendType.Ascend950,
            dump_passes=False,
            skip_ptoas=False,
        )
    text = next(tmp_path.rglob("pair.pto")).read_text()
    assert text.count('pto.reserve_buffer {name = "weights"') == 1
    assert text.count('pto.import_reserved_buffer {name = "weights"') == 1
    assert text.count("pto.tinsert ") == 2
    cpp = (tmp_path / "ptoas" / "pair.cpp").read_text()
    cube, vec = cpp.split("#if defined(__DAV_VEC__)", 1)
    assert _mat_address(cube, 64, 32) == _mat_address(vec, 64, 32) == 12288
    assert _mat_address(cube, 32, 32) >= 16384
