# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A5 scalar FIFO protocol, including the real PTOAS frontend."""

import re

import pypto.language as pl
import pytest
from pypto import codegen, ir, passes
from pypto.backend import BackendType
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend.pto_backend import (
    _build_group_mapping,
    _extract_peer_function_names,
    _get_ptoas_flags,
    _run_ptoas,
)
from pypto.ir.pass_manager import OptimizationStrategy, PassManager


def _roundtrip(lanes="BOTH", merge="OR", *, depth=2, credit=True, stage=None, reuse=False):
    request = f"pl.CtrlPipe(aivs=pl.CtrlAivs.{lanes}, merge=pl.CtrlMerge.{merge}, enable_backward={credit})"
    reply = f"pl.CtrlPipe(aivs=pl.CtrlAivs.{lanes}, enable_backward={credit})"
    loop = "pl.range(4)" if stage is None else f"pl.pipeline(4, stage={stage})"
    return pl.parse_program(f"""
@pl.program
class Control:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self, out: pl.Out[pl.Tensor[[4], pl.UINT32]]) -> pl.Tensor[[4], pl.UINT32]:
        pl.aic_initialize_pipe(id=20, dir_mask=2, slot_num={depth}, channel="req",
                               peer_func="vec", ctrl={request})
        pl.aic_initialize_pipe(id=21, dir_mask=1, slot_num={depth}, channel="rsp",
                               peer_func="vec", ctrl={reply})
        for i in {loop}:
            msg = pl.tpop_ctrl_from_aiv(id=20)
            {"pl.tfree_ctrl_to_aiv(id=20)" if credit else ""}
            pl.tpush_ctrl_to_aiv(msg, id=21)
            pl.write(out, [i], msg)
        return out

    @pl.function(type=pl.FunctionType.AIV)
    def vec(self, src: pl.Tensor[[4], pl.UINT32]):
        pl.aiv_initialize_pipe(id=8, dir_mask=1, slot_num={depth}, channel="rsp",
                               peer_func="cube", ctrl={reply})
        pl.aiv_initialize_pipe(id=7, dir_mask=2, slot_num={depth}, channel="req",
                               peer_func="cube", ctrl={request})
        for i in {loop}:
            word = pl.read(src, [i])
            pl.tpush_ctrl_to_aic(word, id=7)
            unused = pl.tpop_ctrl_from_aic(id=8)
            {"pl.tfree_ctrl_to_aic(id=8)" if credit else ""}

    @pl.function(type=pl.FunctionType.Group)
    def paired(
        self, src: pl.Tensor[[4], pl.UINT32], out: pl.Out[pl.Tensor[[4], pl.UINT32]]
    ) -> pl.Tensor[[4], pl.UINT32]:
        self.vec(src)
        return self.cube(out)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, src: pl.Tensor[[4], pl.UINT32], out: pl.Out[pl.Tensor[[4], pl.UINT32]]
    ) -> pl.Tensor[[4], pl.UINT32]:
        {"out = self.cube(out)" if reuse else ""}
        return self.paired(src, out)
""")


def _generate(program, *, dual=True):
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        program = PassManager(OptimizationStrategy.Default).run_passes(program)
    members = _build_group_mapping(program)[0]["paired"]
    assert len(members) == 2
    vec = next(f for f in members if f.func_type == ir.FunctionType.AIV)
    assert vec.attrs.get("dual_aiv_dispatch", False) == dual
    module = ir.Program(members, "paired", program.span)
    return codegen.PTOCodegen().generate(module, emit_source_loc=False)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_ctrl_roundtrip(ascend_backend):
    program = _roundtrip()
    cube = program.get_function("cube")
    assert cube is not None
    assert _extract_peer_function_names(cube) == ["vec"]
    ir.assert_structural_equal(program, pl.parse_program(program.as_python()))
    source = _generate(program)
    assert source.count("#pto.ctrl_pipe<payload = i32") == 4
    assert 'channel = "req", peer_func = @vec' in source
    assert "pto.tpop_from_aiv {id = 20, split = 0} -> i32" in source
    assert "pto.tpop_from_aic {id = 8, split = 0} -> i32" in source
    assert "pto.tfree_from_aic {id = 8, split = 0}" in source
    assert " : ui32 to i32" in source
    assert " : i32 to ui32" in source
    assert "slot_size" not in source


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("stage", [1, 3])
def test_pipeline_keeps_ctrl_order(ascend_backend, stage):
    source = _generate(_roundtrip(stage=stage))
    for peer in ("aic", "aiv"):
        push = f"pto.tpush_to_{peer}"
        pop = f"pto.tpop_from_{peer}"
        free = f"pto.tfree_from_{peer}"
        assert source.count(push) == source.count(pop) == source.count(free) == 1
        assert source.index(pop) < source.index(free)
    assert source.index("pto.tpush_to_aic") < source.index("pto.tpop_from_aic")
    assert source.index("pto.tfree_from_aiv") < source.index("pto.tpush_to_aiv")


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_ctrl_group_adapters_rebind_peers(ascend_backend):
    program = passes.convert_to_ssa()(_roundtrip(reuse=True))
    expanded = passes.expand_mixed_kernel()(passes.infer_tile_memory_space()(program))
    first, second = _build_group_mapping(expanded)[0]["paired"]
    assert {first.name, second.name}.isdisjoint({"cube", "vec"})
    assert _extract_peer_function_names(first) == [second.name]
    assert _extract_peer_function_names(second) == [first.name]


@pytest.mark.usefixtures("ascend_backend")
def test_ctrl_requires_a5():
    with pytest.raises(ValueError, match="require A5"):
        _generate(_roundtrip())


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"dir_mask": 1}, "C2V"),
        ({"dir_mask": 3}, "dir_mask"),
        ({"slot_num": 0}, "positive slot_num"),
        ({"slot_size": 4}, "Tile or GM"),
        ({"peer_func": ""}, "peer_func"),
        ({"channel": None}, "channel"),
        ({"ctrl": pl.CtrlPipe(aivs=pl.CtrlAivs.BOTH)}, "OR or AND"),
    ],
)
def test_ctrl_invalid_config(kwargs, message):
    options = dict(
        dir_mask=2,
        slot_num=2,
        channel="req",
        peer_func="vec",
        ctrl=pl.CtrlPipe(aivs=pl.CtrlAivs.BOTH, merge=pl.CtrlMerge.OR),
    )
    with pytest.raises(ValueError, match=message):
        pl.aic_initialize_pipe(**(options | kwargs))


def test_ctrl_message_type():
    with pytest.raises(ValueError, match="UINT32"):
        pl.tpush_ctrl_to_aic(ir.ConstInt(1, pl.INT32, ir.Span.unknown()))


def _assemble_control(source, tmp_path):
    if not find_ptoas_binary():
        pytest.skip("PTOAS unavailable")
    path = tmp_path / "control.pto"
    cpp = tmp_path / "control.cpp"
    path.write_text(source)
    flags = [*_get_ptoas_flags(), "--pto-backend=emitc"]
    try:
        _run_ptoas(str(path), str(cpp), flags)
    except RuntimeError as exc:
        # Released 0.86 and the first supporting master both report 0.86.
        if "A5 control FIFO requires PTOAS" in str(exc):
            pytest.skip("PTOAS predates the A5 control FIFO frontend")
        raise
    return cpp.read_text()


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("credit", [True, False])
@pytest.mark.parametrize(("producer", "consumer", "direction"), [("aiv", "aic", 2), ("aic", "aiv", 1)])
def test_ctrl_while_refreshes_and_releases_each_test(
    ascend_backend, credit, producer, consumer, direction, tmp_path
):
    policy = f"pl.CtrlPipe(aivs=pl.CtrlAivs.AIV0, enable_backward={credit})"
    program = pl.parse_program(f"""
@pl.program
class Poll:
    @pl.function(type=pl.FunctionType.{consumer.upper()})
    def receive(self, out: pl.Out[pl.Tensor[[4], pl.UINT32]]) -> pl.Tensor[[4], pl.UINT32]:
        pl.{consumer}_initialize_pipe(id=20, dir_mask={direction}, slot_num=1, channel="req",
                             peer_func="send", ctrl={policy})
        while pl.tpop_ctrl_from_{producer}(id=20) != pl.const(0, pl.UINT32):
            pl.write(out, [0], pl.const(1, pl.UINT32))
        return out

    @pl.function(type=pl.FunctionType.{producer.upper()})
    def send(self, src: pl.Tensor[[4], pl.UINT32]):
        pl.{producer}_initialize_pipe(id=7, dir_mask={direction}, slot_num=1, channel="req",
                             peer_func="receive", ctrl={policy})
        pl.tpush_ctrl_to_{consumer}(pl.const(0, pl.UINT32), id=7)

    @pl.function(type=pl.FunctionType.Group)
    def paired(
        self, src: pl.Tensor[[4], pl.UINT32], out: pl.Out[pl.Tensor[[4], pl.UINT32]]
    ) -> pl.Tensor[[4], pl.UINT32]:
        self.send(src)
        return self.receive(out)
""")
    source = _generate(program, dual=False)
    before, body = source.split("scf.while")
    for block in (before, body):
        assert block.count(f"pto.tpop_from_{producer}") == 1
        assert block.count(f"pto.tfree_from_{producer}") == int(credit)
    _assemble_control(source, tmp_path)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    ("lanes", "merge", "credit"),
    [
        ("BOTH", "OR", True),
        ("BOTH", "AND", True),
        ("AIV0", "NONE", True),
        ("AIV1", "NONE", False),
    ],
)
def test_ctrl_emitc(ascend_backend, lanes, merge, credit, tmp_path):
    source = _generate(
        _roundtrip(lanes, merge, depth=2 if credit else 1, credit=credit), dual=lanes != "AIV0"
    )
    result = _assemble_control(source, tmp_path)
    assert "DIR_V2C_CTRL" in result and "DIR_C2V_CTRL" in result
    assert f"CtrlMergeMode::{merge}" in result
    assert "PTOAS_CtrlPop(" in result and "PTOAS_CtrlPush(" in result
    assert ("TFREE<" in result) == credit
    if merge == "OR":
        invalid = source.replace('slot_num = 2, channel = "req"', 'slot_num = 3, channel = "req"', 1)
        with pytest.raises(RuntimeError, match="disagree on depth"):
            _assemble_control(invalid, tmp_path)
        invalid = source.replace("pto.tfree_from_aiv {id = 20, split = 0}", "")
        with pytest.raises(RuntimeError, match="requires a matching tfree"):
            _assemble_control(invalid, tmp_path)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_ctrl_with_tile_fifo(ascend_backend, tmp_path):
    """Transfer a tile and return a high-bit acknowledgement on a separate control channel."""

    @pl.program
    class Mixed:
        @pl.function(type=pl.FunctionType.AIC)
        def cube(self, x: pl.Tensor[[16, 16], pl.FP16]):
            data = pl.import_peer_buffer(name="data", peer_func="vec")
            pl.aic_initialize_pipe(data, dir_mask=1, slot_size=1024, slot_num=2)
            pl.aic_initialize_pipe(
                id=1,
                dir_mask=2,
                slot_num=2,
                channel="ack",
                peer_func="vec",
                ctrl=pl.CtrlPipe(aivs=pl.CtrlAivs.AIV0),
            )
            left = pl.load(x, [0, 0], [16, 16])
            right = pl.load(x, [0, 0], [16, 16])
            product = pl.matmul(left, right)
            pl.tpush_to_aiv(product, split=0)
            _ack = pl.tpop_ctrl_from_aiv(id=1)
            pl.tfree_ctrl_to_aiv(id=1)

        @pl.function(type=pl.FunctionType.AIV)
        def vec(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
            pl.aiv_initialize_pipe(
                id=1,
                dir_mask=2,
                slot_num=2,
                channel="ack",
                peer_func="cube",
                ctrl=pl.CtrlPipe(aivs=pl.CtrlAivs.AIV0),
            )
            data = pl.reserve_buffer(name="data", size=2048, base=4096)
            pl.aiv_initialize_pipe(data, dir_mask=1, slot_size=1024, slot_num=2)
            tile: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tpop_from_aic(split=0)
            out = pl.store(tile, [0, 0], out)
            pl.tfree_to_aic(tile)
            pl.tpush_ctrl_to_aic(pl.const(0xFFFFFFFF, pl.UINT32), id=1)
            return out

    lowered = PassManager(OptimizationStrategy.Default).run_passes(Mixed)
    vec = lowered.get_function("vec")
    assert vec is not None and vec.attrs["dual_aiv_dispatch"]
    source = codegen.PTOCodegen().generate(lowered, emit_source_loc=False)
    assert "slot_size = 1024" in source and 'channel = "ack"' in source
    result = _assemble_control(source, tmp_path)
    assert "DIR_V2C_CTRL" in result and "DIR_C2V" in result
    high_word = re.search(r"const int32_t (\w+) = -1;", result)
    assert high_word
    assert re.search(rf"PTOAS_CtrlPush\(\w+, {high_word[1]}\);", result)
