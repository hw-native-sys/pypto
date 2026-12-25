# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A5 SSBUF control FIFOs in explicit mixed-core programs."""

import re

import pypto.language as pl
import pytest
from pypto import DataType, backend, codegen, ir
from pypto.backend import pto_backend
from pypto.ir.op import system_ops
from pypto.ir.pass_manager import OptimizationStrategy, PassManager


@pytest.fixture(autouse=True)
def _backend():
    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend950)
    yield
    backend.reset_for_testing()


def _program(mask=3, merge="or", peer_base=256):
    return pl.parse_program(f"""
@pl.program
class Control:
    @pl.function(type=pl.FunctionType.AIV)
    def vector_ctrl(self, word: pl.Scalar[pl.UINT32]):
        pl.system.initialize_ctrl_pipe(
            dir_mask=4, slot_num=2, flag_base=0, ssbuf_base=256, aiv_mask={mask}, merge="{merge}"
        )
        pl.system.initialize_ctrl_pipe(dir_mask=8, slot_num=2, flag_base=2, ssbuf_base=272, id=1)
        pl.system.ctrl_push(word)
        unused = pl.system.ctrl_pop(id=1)
        pl.system.ctrl_free(id=1)

    @pl.function(type=pl.FunctionType.AIC)
    def cube_ctrl(self, word: pl.Scalar[pl.UINT32]):
        pl.system.initialize_ctrl_pipe(
            dir_mask=4, slot_num=2, flag_base=0, ssbuf_base={peer_base}, aiv_mask={mask}, merge="{merge}"
        )
        pl.system.initialize_ctrl_pipe(dir_mask=8, slot_num=2, flag_base=2, ssbuf_base=272, id=1)
        vote = pl.system.ctrl_pop()
        pl.system.ctrl_push(vote, id=1)
        pl.system.ctrl_free()
""")


def _generate(program):
    lowered = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
    cores = [func for func in lowered.functions.values() if ir.is_incore_type(func.func_type)]
    pto_backend._check_ctrl_pipe_peers(cores)
    modules = codegen.PTOCodegen().generate(ir.Program(cores, "Control", lowered.span))
    return modules if isinstance(modules, str) else "\n".join(modules.values())


@pytest.mark.parametrize("mask,merge", [(1, "none"), (2, "none"), (3, "or"), (3, "and")])
def test_control_messages_and_unused_pop_survive_lowering(mask, merge):
    mlir = _generate(_program(mask, merge))
    assert mlir.count("pto.initialize_ctrl_pipe") == 4
    assert mlir.count(f'aiv_mask = {mask} : i32, merge = "{merge}"') >= 2
    for op in ("ctrl_push", "ctrl_pop", "ctrl_free"):
        assert mlir.count(f"pto.{op} ") == 2
    vote = re.search(
        r"(%\w+) = pto.ctrl_pop (%\w+) : !pto.pipe -> ui32[^\n]*\n\s+pto.ctrl_push (%\w+), \1 ", mlir
    )
    assert vote and vote[2] != vote[3]
    assert "pto.load " not in mlir and "pto.store " not in mlir


def test_control_pipe_checks_both_peers():
    with pytest.raises(ValueError, match="mismatched AIC and AIV"):
        _generate(_program(peer_base=512))


@pytest.mark.parametrize(
    "override,message",
    [
        ({"flag_base": 15}, "flag_base"),
        ({"slot_num": 0}, "slot_num"),
        ({"ssbuf_base": 2}, "aligned"),
        ({"aiv_mask": 0}, "aiv_mask"),
        ({"merge": "none"}, "raw V2C"),
        ({"dir_mask": 8}, "broadcasts"),
        ({"dir_mask": 1}, "dir_mask"),
    ],
)
def test_invalid_control_pipe(override, message):
    config = {"dir_mask": 4, "flag_base": 0, "ssbuf_base": 0, "slot_num": 2, "merge": "or"}
    with pytest.raises(ValueError, match=message):
        system_ops.initialize_ctrl_pipe(**(config | override))


def test_ctrl_word_type():
    assert system_ops.ctrl_pop().type.dtype == DataType.UINT32
    with pytest.raises(ValueError, match="UINT32"):
        system_ops.ctrl_push(ir.ConstInt(1, DataType.INT32, ir.Span.unknown()))


def test_rejects_non_a5():
    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend910)
    with pytest.raises(ValueError, match="requires A5"):
        _generate(_program())


@pytest.mark.parametrize(
    "body,message",
    [
        ("pl.system.ctrl_free(id=4)", "Missing initialize_ctrl_pipe"),
        ("pl.system.ctrl_push(word)", "requires the AIV endpoint"),
        (
            "pl.system.initialize_ctrl_pipe(dir_mask=8, slot_num=2, flag_base=2, ssbuf_base=64)",
            "Duplicate control pipe",
        ),
    ],
)
def test_control_pipe_endpoint_errors(body, message):
    program = pl.parse_program(f"""
@pl.program
class Invalid:
    @pl.function(type=pl.FunctionType.AIC)
    def kernel(self, word: pl.Scalar[pl.UINT32]):
        pl.system.initialize_ctrl_pipe(dir_mask=4, slot_num=2, flag_base=0, ssbuf_base=0, merge="or")
        {body}
""")
    with pytest.raises(ValueError, match=message):
        codegen.PTOCodegen().generate(program)


def test_control_pipe_missing_peer():
    members = list(_program().functions.values())
    with pytest.raises(ValueError, match="both AIC and AIV"):
        pto_backend._check_ctrl_pipe_peers(members[:1])


@pytest.mark.parametrize("event", [0, 1, 16, 17])
def test_control_pipe_conflicts_with_manual_event(event):
    program = pl.parse_program(f"""
@pl.program
class EventConflict:
    @pl.function(type=pl.FunctionType.AIC)
    def kernel(self):
        pl.system.initialize_ctrl_pipe(dir_mask=4, slot_num=2, flag_base=0, ssbuf_base=0, merge="or")
        pl.system.set_intra_block({event}, pipe=pl.PipeType.MTE1)
""")
    cpp = "auto request = TPipe<0, Direction::DIR_V2C_CTRL, 4, 2>();"
    with pytest.raises(ValueError, match="conflicts with TPipe"):
        pto_backend._check_reserved_mat_events(list(program.functions.values()), cpp)
