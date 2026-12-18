# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
Cross-Core Communication (TPUSH/TPOP) System Tests.

Tests:
  V2CUDTest      : Vector→Cube, updown split.      output = (a + b) @ (a - b)
  V2CLRTest      : Vector→Cube, left-right split.  output = (a + b) @ (a - b)
  V2CNoSplitTest : Vector→Cube, no split.          output = (a + b) @ (a - b)
  C2VLRTest      : Cube→Vector, left-right split.  c += a @ b (parallel over N in blocks)
  C2VUDTest      : Cube→Vector, updown split.      c += a @ b (parallel over N in blocks)
  C2VNoSplitTest : Cube→Vector, no split.          c += a @ b (parallel over N in blocks)
  BiDirectUDTest : V↔C, updown split.              c += (a+1) @ b (parallel over N in blocks)
  BiDirectLRTest : V↔C, left-right split.          c += (a+1) @ b (parallel over N in blocks)
  BiDirectNoSplitTest : V↔C, no split.             c += (a+1) @ b (parallel over N in blocks)
  MultiPipeNoSplitTest : two explicit V→C pipes with ids 0 and 1.
"""

import sys
from typing import Any

import pypto.language as pl
import pytest
import torch
from harness import st
from harness.core.harness import DataType, PTOTestCase, TensorSpec
from pypto import ir
from pypto.pypto_core.passes import MemoryPlanner
from pypto.runtime import RunConfig

M = 32
K = 64
N = 512
N_BLOCK = 64
N_BLOCKS = N // N_BLOCK
# Bidirectional cube<->vec fused into one no-split pl.spmd scope. Square per-tile
# ([ROW_TILE, SPMD_N]) so the result can be transposed in place.
SPMD_N = 16
SPMD_ROW_TILE = 16
MULTI_PIPE_DIM = 16
MULTI_PIPE_SLOT_SIZE = MULTI_PIPE_DIM * MULTI_PIPE_DIM * 4
MULTI_PIPE_BUFFER_SIZE = MULTI_PIPE_SLOT_SIZE * 8

# Explicit slot_num / local_slot_num pipe sizing.
# slot_num pins the GM ring depth (here 4, below the default 8); local_slot_num
# pins the local slot count. Reserve-buffer size is arch-dependent:
#   a3 -> slot_size * local_slot_num ; a5 -> slot_size * slot_num.
# Keeping local_slot_num == slot_num makes a single buffer size correct on both.
# NOTE: a5 does not accept the operand at all -- ptoas rejects `local_slot_num`
# on pto.{aic,aiv}_initialize_pipe regardless of its value, so this case is
# a2/a3-only in practice; see the xfail on test_explicit_slot_num.
SLOTNUM_DIM = 16
SLOTNUM_SLOT_SIZE = SLOTNUM_DIM * SLOTNUM_DIM * 4
SLOTNUM_SLOT_NUM = 4
SLOTNUM_LOCAL_SLOT_NUM = 4
SLOTNUM_BUFFER_SIZE = SLOTNUM_SLOT_SIZE * SLOTNUM_LOCAL_SLOT_NUM


_LOAD_POLICIES = [
    policy
    for policy in pl.CachePolicy
    if pl.CachePolicy.NORMAL_FIRST_VICTIM <= policy <= pl.CachePolicy.NOT_ALLOC_DROP
]
_STORE_POLICIES = [
    policy
    for policy in _LOAD_POLICIES
    if policy not in (pl.CachePolicy.NOT_ALLOC_KEEP, pl.CachePolicy.NOT_ALLOC_DROP)
]


@pl.jit
def v2c_ud(
    a: pl.Tensor[[32, 32], pl.FP32],
    b: pl.Tensor[[32, 32], pl.FP32],
    output: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
) -> pl.Tensor[[32, 32], pl.FP32]:
    """V2C updown-split cross-core program.

    Vector producer: loads tiles a and b, computes add and sub, pushes both to Cube.
    Cube consumer: pops tiles, performs matmul, stores result."""
    with pl.at(level=pl.Level.CORE_GROUP):
        for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
            a_half = a[lane * 16 : lane * 16 + 16, :]
            b_half = b[lane * 16 : lane * 16 + 16, :]
            a_plus_b = pl.aic_gather(pl.add(a_half, b_half))
            sub = pl.aic_gather(pl.sub(a_half, b_half))
        out = pl.matmul(a_plus_b, sub)
        output = pl.assemble(output, out, [0, 0])
    return output


class V2CUDTest(PTOTestCase):
    """Cross-core V2C updown: output = (a + b) @ (a - b)."""

    __test__ = False

    def get_name(self) -> str:
        return "cross_core_v2c_updown"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [32, 32], DataType.FP32, init_value=torch.randn),
            TensorSpec("b", [32, 32], DataType.FP32, init_value=torch.randn),
            TensorSpec("output", [32, 32], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        return v2c_ud.specialize()

    def compute_expected(self, tensors: dict[str, torch.Tensor], params=None) -> None:
        a = tensors["a"].float()
        b = tensors["b"].float()
        tensors["output"][:] = torch.matmul(a + b, a - b)


@pl.jit
def v2c_lr(
    a: pl.Tensor[[32, 32], pl.FP32],
    b: pl.Tensor[[32, 32], pl.FP32],
    output: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
) -> pl.Tensor[[32, 32], pl.FP32]:
    """V2C left-right-split cross-core program.

    Vector producer: loads tiles a and b, computes add and sub, pushes both to Cube.
    Cube consumer: pops tiles, performs matmul, stores result."""
    with pl.at(level=pl.Level.CORE_GROUP):
        for lane in pl.split_aiv(2, mode=pl.SplitMode.LEFT_RIGHT):
            a_half = a[:, lane * 16 : lane * 16 + 16]
            b_half = b[:, lane * 16 : lane * 16 + 16]
            a_plus_b = pl.aic_gather(pl.add(a_half, b_half))
            sub = pl.aic_gather(pl.sub(a_half, b_half))
        out = pl.matmul(a_plus_b, sub)
        output = pl.assemble(output, out, [0, 0])
    return output


class V2CLRTest(PTOTestCase):
    """Cross-core V2C left-right: output = (a + b) @ (a - b)."""

    __test__ = False

    def get_name(self) -> str:
        return "cross_core_v2c_leftright"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [32, 32], DataType.FP32, init_value=torch.randn),
            TensorSpec("b", [32, 32], DataType.FP32, init_value=torch.randn),
            TensorSpec("output", [32, 32], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        return v2c_lr.specialize()

    def compute_expected(self, tensors: dict[str, torch.Tensor], params=None) -> None:
        a = tensors["a"].float()
        b = tensors["b"].float()
        tensors["output"][:] = torch.matmul(a + b, a - b)


@pl.jit
def v2c_nosplit(
    a: pl.Tensor[[32, 32], pl.FP32],
    b: pl.Tensor[[32, 32], pl.FP32],
    output: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
) -> pl.Tensor[[32, 32], pl.FP32]:
    """V2C no-split cross-core program.

    Vector producer: loads tiles a and b, computes add and sub, pushes both to Cube.
    Cube consumer: pops tiles, performs matmul, stores result."""
    with pl.at(level=pl.Level.CORE_GROUP):
        a_plus_b = pl.add(a, b)
        sub = pl.sub(a, b)
        out = pl.matmul(a_plus_b, sub)
        output = pl.assemble(output, out, [0, 0])
    return output


class V2CNoSplitTest(PTOTestCase):
    """Cross-core V2C no-split: output = (a + b) @ (a - b)."""

    __test__ = False

    def get_name(self) -> str:
        return "cross_core_v2c_nosplit"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [32, 32], DataType.FP32, init_value=torch.randn),
            TensorSpec("b", [32, 32], DataType.FP32, init_value=torch.randn),
            TensorSpec("output", [32, 32], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        return v2c_nosplit.specialize()

    def compute_expected(self, tensors: dict[str, torch.Tensor], params=None) -> None:
        a = tensors["a"].float()
        b = tensors["b"].float()
        tensors["output"][:] = torch.matmul(a + b, a - b)


@pl.jit
def c2v_lr(
    a: pl.Tensor[[M, K], pl.FP32],
    b: pl.Tensor[[K, N], pl.FP32],
    c: pl.InOut[pl.Tensor[[M, N], pl.FP32]],
) -> pl.Tensor[[M, N], pl.FP32]:
    """C2V left-right-split cross-core program.

    Cube producer: computes matmul in blocks over N, pushes results to Vector.
    Vector consumer: accumulates result into output tensor."""
    with pl.at(level=pl.Level.CORE_GROUP):
        for cb in pl.range(0, N_BLOCKS // 4):
            for ci in pl.range(0, 4):
                nb = cb * 4 + ci
                n0 = nb * N_BLOCK
                b_chunk = pl.slice(b, [K, N_BLOCK], [0, n0])
                acc = pl.matmul(a, b_chunk)
                for lane in pl.split_aiv(2, mode=pl.SplitMode.LEFT_RIGHT):
                    half = pl.aiv_shard(acc)
                    col = n0 + lane * (N_BLOCK // 2)
                    c_prev = pl.slice(c, [M, N_BLOCK // 2], [0, col])
                    c_next = pl.add(c_prev, half)
                    c = pl.assemble(c, c_next, [0, col])
    return c


class C2VLRTest(PTOTestCase):
    """Cross-core C2V left-right: c += a @ b (parallel over N in blocks)."""

    __test__ = False

    def get_name(self) -> str:
        return "cross_core_c2v_leftright"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [M, K], DataType.FP32, init_value=torch.randn),
            TensorSpec("b", [K, N], DataType.FP32, init_value=torch.randn),
            TensorSpec("c", [M, N], DataType.FP32, is_output=True, init_value=torch.randn),
        ]

    def get_program(self) -> Any:
        return c2v_lr.specialize()

    def compute_expected(self, tensors: dict[str, torch.Tensor], params=None) -> None:
        a = tensors["a"]
        b = tensors["b"]
        c_prev = tensors["c"].clone()
        tensors["c"][:] = c_prev + torch.matmul(a, b)


@pl.jit
def c2v_ud(
    a: pl.Tensor[[M, K], pl.FP32],
    b: pl.Tensor[[K, N], pl.FP32],
    c: pl.InOut[pl.Tensor[[M, N], pl.FP32]],
) -> pl.Tensor[[M, N], pl.FP32]:
    """C2V updown-split cross-core program.

    Cube producer: computes matmul in blocks over N, pushes results to Vector.
    Vector consumer: accumulates result into output tensor."""
    with pl.at(level=pl.Level.CORE_GROUP):
        for cb in pl.range(0, N_BLOCKS // 4):
            for ci in pl.range(0, 4):
                nb = cb * 4 + ci
                n0 = nb * N_BLOCK
                b_chunk = pl.slice(b, [K, N_BLOCK], [0, n0])
                acc = pl.matmul(a, b_chunk)
                for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                    half = pl.aiv_shard(acc)
                    row = lane * (M // 2)
                    c_prev = pl.slice(c, [M // 2, N_BLOCK], [row, n0])
                    c_next = pl.add(c_prev, half)
                    c = pl.assemble(c, c_next, [row, n0])
    return c


class C2VUDTest(PTOTestCase):
    """Cross-core C2V updown: c += a @ b (parallel over N in blocks)."""

    __test__ = False

    def get_name(self) -> str:
        return "cross_core_c2v_updown"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [M, K], DataType.FP32, init_value=torch.randn),
            TensorSpec("b", [K, N], DataType.FP32, init_value=torch.randn),
            TensorSpec("c", [M, N], DataType.FP32, is_output=True, init_value=torch.randn),
        ]

    def get_program(self) -> Any:
        return c2v_ud.specialize()

    def compute_expected(self, tensors: dict[str, torch.Tensor], params=None) -> None:
        a = tensors["a"]
        b = tensors["b"]
        c_prev = tensors["c"].clone()
        tensors["c"][:] = c_prev + torch.matmul(a, b)


@pl.jit
def c2v_nosplit(
    a: pl.Tensor[[M, K], pl.FP32],
    b: pl.Tensor[[K, N], pl.FP32],
    c: pl.InOut[pl.Tensor[[M, N], pl.FP32]],
) -> pl.Tensor[[M, N], pl.FP32]:
    """C2V no-split cross-core program.

    Cube producer: computes matmul in blocks over N, pushes results to Vector.
    Vector consumer: accumulates result into output tensor."""
    with pl.at(level=pl.Level.CORE_GROUP):
        for cb in pl.range(0, N_BLOCKS // 4):
            for ci in pl.range(0, 4):
                nb = cb * 4 + ci
                n0 = nb * N_BLOCK
                c_prev = pl.slice(c, [M, N_BLOCK], [0, n0])
                b_chunk = pl.slice(b, [K, N_BLOCK], [0, n0])
                c_next = pl.add(c_prev, pl.matmul(a, b_chunk))
                c = pl.assemble(c, c_next, [0, n0])
    return c


def _c2v_receive_wrap_case(dynamic_wait, planner, enabled):
    @pl.jit.incore(level=pl.Level.AIC)
    def cube(x: pl.Tensor[[48, 16], pl.FP16]):
        peer = pl.import_peer_buffer(name="ring", peer_func="vector")
        pl.aic_initialize_pipe(
            peer, pl.const(0, pl.INT32), dir_mask=1, slot_size=1024, slot_num=3, local_slot_num=2
        )
        right = pl.load(x, [0, 0], [16, 16])
        for i in pl.unroll(3):
            left = pl.load(x, [16 * i, 0], [16, 16])
            pl.tpush_to_aiv(pl.matmul(left, right), split=0)

    @pl.jit.incore(level=pl.Level.AIV)
    def vector(out: pl.Out[pl.Tensor[[48, 16], pl.FP32]]):
        ring = pl.reserve_buffer(name="ring", size=2048, base=4096)
        pl.aiv_initialize_pipe(
            ring, pl.const(0, pl.INT32), dir_mask=1, slot_size=1024, slot_num=3, local_slot_num=2
        )
        if dynamic_wait:
            event = pl.tile.get_block_idx() % 8
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, event)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, event)
        # Three distinct receive sites wrap the two-slot ring.
        for i in pl.unroll(3):
            value: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tpop_from_aic(split=0)
            doubled = pl.add(value, value)
            pl.tfree_to_aic(value)
            out = pl.store(doubled, [16 * i, 0], out)
        return out

    @pl.jit.incore(level=pl.Level.CORE_GROUP)
    def paired(x: pl.Tensor[[48, 16], pl.FP16], out: pl.Out[pl.Tensor[[48, 16], pl.FP32]]):
        cube(x)
        return vector(out)

    @pl.jit(auto_scope=False)
    def main(x: pl.Tensor[[48, 16], pl.FP16], out: pl.Out[pl.Tensor[[48, 16], pl.FP32]]):
        with pl.spmd(1):
            out = paired(x, out)
        return out

    def golden(tensors):
        x = tensors["x"].float()
        return 2 * (x @ x[:16])

    variant = "dynamic_wait" if dynamic_wait else "plain"
    mode = "default" if enabled else "tile"
    name = f"c2v_receive_wrap_{variant}_{planner.name.lower()}_{mode}"
    case = st.case(
        main,
        inputs={
            "x": st.randn((48, 16), torch.float16, seed=0),
            "out": st.zeros((48, 16), torch.float32),
        },
        name=name,
        golden=golden,
    )
    options = {} if enabled else {"enable_buffer_ir": False}
    return pytest.param(
        planner, enabled, case, id=name, marks=pytest.mark.compile(memory_planner=planner, **options)
    )


def _fifo_calls(body: ir.Stmt, name: str) -> list[ir.Call]:
    """Inspect a single straight-line region so one lane cannot mask a missing release in the other."""
    op = ir.get_op(name)
    calls = []
    for stmt in ir.flatten_to_stmts(body):
        if isinstance(stmt, ir.AssignStmt):
            expr = stmt.value
        elif isinstance(stmt, ir.EvalStmt):
            expr = stmt.expr
        else:
            continue
        if isinstance(expr, ir.Call) and expr.op.name == op.name:
            calls.append(expr)
    return calls


@pytest.mark.platforms("a2a3", "a2a3sim")
@pytest.mark.parametrize(
    "planner, enabled, _st_case",
    [
        _c2v_receive_wrap_case(dynamic_wait, planner, enabled)
        for dynamic_wait in (False, True)
        for planner in (MemoryPlanner.PYPTO, MemoryPlanner.DSA_RP)
        for enabled in (True, False)
    ],
)
def test_c2v_receive_wrap(test_runner, _cache_case_run, planner, enabled):
    """Compare three transfers through two local slots against the same golden in both IR modes."""
    case_run, work_dir = _cache_case_run
    case_run.assert_passed()
    assert test_runner.config.memory_planner == case_run.case.get_memory_planner() == planner
    assert case_run.case.get_enable_buffer_ir() == enabled
    receipt = work_dir / "buffer_ir.msgpack"
    if not enabled:
        assert not receipt.exists()
        return

    # The harness permits whole-group fallback. Require the executed FIFO to use Buffer IR.
    program = ir.deserialize(receipt.read_bytes())
    assert isinstance(program, ir.Program)
    (cube,) = [f for f in program.functions.values() if f.func_type == ir.FunctionType.AIC]
    (vector,) = [f for f in program.functions.values() if f.func_type == ir.FunctionType.AIV]
    for endpoint in (cube, vector):
        assert endpoint.ir_stage == ir.FunctionIRStage.Buffer
        assert endpoint.params[-1].name_hint == "__gm_pipe_buffer"
        assert endpoint.param_directions[-1] == ir.ParamDirection.Out

    (init,) = _fifo_calls(vector.body, "system.aiv_initialize_pipe")
    assert init.kwargs["local_slot_num"] == 2
    assert len(_fifo_calls(cube.body, "buffer.peer_push")) == 3
    # The secondary lane replays empty receives but still owes all three FIFO credits.
    assert vector.attrs["dual_aiv_dispatch"]
    branch = ir.flatten_to_stmts(vector.body)[-1]
    assert isinstance(branch, ir.IfStmt) and branch.has_else()
    for lane, extent in ((branch.then_body.stmts, 16), (branch.else_body.stmts, 0)):
        pops = _fifo_calls(lane, "buffer.peer_pop")
        assert len(pops) == 3
        for pop in pops:
            valid = pop.args[1]
            assert isinstance(valid, ir.MakeTuple) and len(valid.elements) == 2
            assert all(isinstance(dim, ir.ConstInt) and dim.value == extent for dim in valid.elements)
        assert len(_fifo_calls(lane, "buffer.peer_free")) == 3
        result = ir.flatten_to_stmts(lane)[-1]
        assert isinstance(result, ir.ReturnStmt)
        assert result.value[-1].same_as(vector.params[-1])


class C2VNoSplitTest(PTOTestCase):
    """Cross-core C2V no-split: c += a @ b (parallel over N in blocks)."""

    __test__ = False

    def get_name(self) -> str:
        return "cross_core_c2v_nosplit"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [M, K], DataType.FP32, init_value=torch.randn),
            TensorSpec("b", [K, N], DataType.FP32, init_value=torch.randn),
            TensorSpec("c", [M, N], DataType.FP32, is_output=True, init_value=torch.randn),
        ]

    def get_program(self) -> Any:
        return c2v_nosplit.specialize()

    def compute_expected(self, tensors: dict[str, torch.Tensor], params=None) -> None:
        a = tensors["a"]
        b = tensors["b"]
        c_prev = tensors["c"].clone()
        tensors["c"][:] = c_prev + torch.matmul(a, b)


@pl.jit
def bidirect_ud(
    a: pl.Tensor[[M, K], pl.FP32],
    b: pl.Tensor[[K, N], pl.FP32],
    c: pl.InOut[pl.Tensor[[M, N], pl.FP32]],
) -> pl.Tensor[[M, N], pl.FP32]:
    """Bidirectional (V→C→V) updown-split cross-core program.

    Vector sends data to Cube for matmul, Cube sends results back to Vector."""
    with pl.at(level=pl.Level.CORE_GROUP):
        for cb in pl.range(0, N_BLOCKS // 4):
            for ci in pl.range(0, 4):
                nb = cb * 4 + ci
                n0 = nb * N_BLOCK
                for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                    a_half = a[lane * (M // 2) : lane * (M // 2) + M // 2, :]
                    a_add = pl.aic_gather(pl.add(a_half, 1.0))
                b_chunk = pl.slice(b, [K, N_BLOCK], [0, n0])
                acc = pl.matmul(a_add, b_chunk)
                for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                    half = pl.aiv_shard(acc)
                    row = lane * (M // 2)
                    c_prev = pl.slice(c, [M // 2, N_BLOCK], [row, n0])
                    c_next = pl.add(c_prev, half)
                    c = pl.assemble(c, c_next, [row, n0])
    return c


class BiDirectUDTest(PTOTestCase):
    """Cross-core V->C->V updown: c += (a+1) @ b (parallel over N in blocks)."""

    __test__ = False

    def get_name(self) -> str:
        return "cross_core_bidirect_updown"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [M, K], DataType.FP32, init_value=torch.randn),
            TensorSpec("b", [K, N], DataType.FP32, init_value=torch.randn),
            TensorSpec("c", [M, N], DataType.FP32, is_output=True, init_value=torch.randn),
        ]

    def get_program(self) -> Any:
        return bidirect_ud.specialize()

    def compute_expected(self, tensors: dict[str, torch.Tensor], params=None) -> None:
        a = tensors["a"]
        b = tensors["b"]
        c_prev = tensors["c"].clone()
        tensors["c"][:] = c_prev + torch.matmul(a + 1, b)


@pl.jit
def bidirect_lr(
    a: pl.Tensor[[M, K], pl.FP32],
    b: pl.Tensor[[K, N], pl.FP32],
    c: pl.InOut[pl.Tensor[[M, N], pl.FP32]],
) -> pl.Tensor[[M, N], pl.FP32]:
    """Bidirectional (V→C→V) left-right-split cross-core program.

    Vector sends data to Cube for matmul, Cube sends results back to Vector."""
    with pl.at(level=pl.Level.CORE_GROUP):
        for cb in pl.range(0, N_BLOCKS // 4):
            for ci in pl.range(0, 4):
                nb = cb * 4 + ci
                n0 = nb * N_BLOCK
                for lane in pl.split_aiv(2, mode=pl.SplitMode.LEFT_RIGHT):
                    a_half = a[:, lane * (K // 2) : lane * (K // 2) + K // 2]
                    a_add = pl.aic_gather(pl.add(a_half, 1.0))
                b_chunk = pl.slice(b, [K, N_BLOCK], [0, n0])
                acc = pl.matmul(a_add, b_chunk)
                for lane in pl.split_aiv(2, mode=pl.SplitMode.LEFT_RIGHT):
                    half = pl.aiv_shard(acc)
                    col = n0 + lane * (N_BLOCK // 2)
                    c_prev = pl.slice(c, [M, N_BLOCK // 2], [0, col])
                    c_next = pl.add(c_prev, half)
                    c = pl.assemble(c, c_next, [0, col])
    return c


class BiDirectLRTest(PTOTestCase):
    """Cross-core V->C->V left-right: c += (a+1) @ b (parallel over N in blocks)."""

    __test__ = False

    def get_name(self) -> str:
        return "cross_core_bidirect_leftright"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [M, K], DataType.FP32, init_value=torch.randn),
            TensorSpec("b", [K, N], DataType.FP32, init_value=torch.randn),
            TensorSpec("c", [M, N], DataType.FP32, is_output=True, init_value=torch.randn),
        ]

    def get_program(self) -> Any:
        return bidirect_lr.specialize()

    def compute_expected(self, tensors: dict[str, torch.Tensor], params=None) -> None:
        a = tensors["a"]
        b = tensors["b"]
        c_prev = tensors["c"].clone()
        tensors["c"][:] = c_prev + torch.matmul(a + 1, b)


@pl.jit
def bidirect_nosplit(
    a: pl.Tensor[[M, K], pl.FP32],
    b: pl.Tensor[[K, N], pl.FP32],
    c: pl.InOut[pl.Tensor[[M, N], pl.FP32]],
) -> pl.Tensor[[M, N], pl.FP32]:
    """Bidirectional (V→C→V) no-split cross-core program.

    Vector sends data to Cube for matmul, Cube sends results back to Vector."""
    with pl.at(level=pl.Level.CORE_GROUP):
        for cb in pl.range(0, N_BLOCKS // 4):
            for ci in pl.range(0, 4):
                nb = cb * 4 + ci
                n0 = nb * N_BLOCK
                c_prev = pl.slice(c, [M, N_BLOCK], [0, n0])
                a_add = pl.add(a, 1.0)
                b_chunk = pl.slice(b, [K, N_BLOCK], [0, n0])
                c_next = pl.add(c_prev, pl.matmul(a_add, b_chunk))
                c = pl.assemble(c, c_next, [0, n0])
    return c


class BiDirectNoSplitTest(PTOTestCase):
    """Cross-core V->C->V no-split: c += (a+1) @ b (parallel over N in blocks)."""

    __test__ = False

    def get_name(self) -> str:
        return "cross_core_bidirect_nosplit"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [M, K], DataType.FP32, init_value=torch.randn),
            TensorSpec("b", [K, N], DataType.FP32, init_value=torch.randn),
            TensorSpec("c", [M, N], DataType.FP32, is_output=True, init_value=torch.randn),
        ]

    def get_program(self) -> Any:
        return bidirect_nosplit.specialize()

    def compute_expected(self, tensors: dict[str, torch.Tensor], params=None) -> None:
        a = tensors["a"]
        b = tensors["b"]
        c_prev = tensors["c"].clone()
        tensors["c"][:] = c_prev + torch.matmul(a + 1, b)


@pl.program
class BidirectSpmdNoSplitProgram:
    """Bidirectional cube<->vec + ``tile.transpose`` fused in one no-split scope.

    ``out = ((a + 1) @ b + 1).T`` per row-tile. A vector op produces the matmul
    operand (V->C) and a vector op consumes the result (C->V), so the fused scope
    runs under dual-AIV dispatch. The ``pl.transpose`` of the consumed vector tile
    then exercises the path this test guards: on the secondary subblock that
    transpose is replayed as a zero-valid tile, which lowers to a ``pto.ttrans``
    that 507018-hangs the AICore unless SplitVectorKernel rewrites it to an empty
    ``tile.create`` (#1761).
    """

    @pl.function(type=pl.FunctionType.Opaque)
    def main(
        self,
        a: pl.Tensor[[M, K], pl.FP32],
        b: pl.Tensor[[K, SPMD_N], pl.FP32],
        out: pl.Out[pl.Tensor[[M, SPMD_N], pl.FP32]],
    ) -> pl.Tensor[[M, SPMD_N], pl.FP32]:
        for ob in pl.spmd(M // SPMD_ROW_TILE, name_hint="bidirect_spmd"):
            m0 = ob * SPMD_ROW_TILE
            a_slice = pl.slice(a, [SPMD_ROW_TILE, K], [m0, 0])
            a_add = pl.add(a_slice, 1.0)  # vector produces the matmul operand (V->C)
            c_tile = pl.matmul(a_add, b)  # cube
            c_vec = pl.add(c_tile, 1.0)  # vector consumes the matmul result (C->V)
            c_t = pl.transpose(c_vec, axis1=0, axis2=1)  # replayed zero-valid on subblock 1
            out = pl.assemble(out, c_t, [m0, 0])
        return out


class BidirectSpmdNoSplitTest(PTOTestCase):
    """Cross-core V<->C bidirectional + transpose, no split, in one pl.spmd scope."""

    __test__ = False

    def get_name(self) -> str:
        return "cross_core_bidirect_spmd_nosplit"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [M, K], DataType.FP32, init_value=torch.randn),
            TensorSpec("b", [K, SPMD_N], DataType.FP32, init_value=torch.randn),
            TensorSpec("out", [M, SPMD_N], DataType.FP32, is_output=True, init_value=torch.randn),
        ]

    def get_program(self) -> Any:
        return BidirectSpmdNoSplitProgram

    def compute_expected(self, tensors: dict[str, torch.Tensor], params=None) -> None:
        a = tensors["a"]
        b = tensors["b"]
        for m0 in range(0, M, SPMD_ROW_TILE):
            c = torch.matmul(a[m0 : m0 + SPMD_ROW_TILE] + 1.0, b) + 1.0
            tensors["out"][m0 : m0 + SPMD_ROW_TILE] = c.t()


@pl.program
class MultiPipeNoSplitProgram:
    """Explicit two-pipe no-split V2C program."""

    @pl.function(type=pl.FunctionType.AIV, attrs={"dual_aiv_dispatch": True})
    def vector_multi_pipe(
        self,
        a: pl.Tensor[[MULTI_PIPE_DIM, MULTI_PIPE_DIM], pl.FP32],
        b: pl.Tensor[[MULTI_PIPE_DIM, MULTI_PIPE_DIM], pl.FP32],
        output: pl.Out[pl.Tensor[[MULTI_PIPE_DIM, MULTI_PIPE_DIM], pl.FP32]],
    ):
        v2c_peer_0 = pl.import_peer_buffer(name="v2c_slot_buffer_0", peer_func="cube_multi_pipe")
        v2c_peer_1 = pl.import_peer_buffer(name="v2c_slot_buffer_1", peer_func="cube_multi_pipe")
        pl.aiv_initialize_pipe(
            pl.const(0, pl.INT32),
            v2c_peer_0,
            dir_mask=2,
            slot_size=MULTI_PIPE_SLOT_SIZE,
            id=0,
        )
        pl.aiv_initialize_pipe(
            pl.const(0, pl.INT32),
            v2c_peer_1,
            dir_mask=2,
            slot_size=MULTI_PIPE_SLOT_SIZE,
            id=1,
        )

        a_tile: pl.Tile[[MULTI_PIPE_DIM, MULTI_PIPE_DIM], pl.FP32, pl.Mem.Vec] = pl.load(
            a,
            [0, 0],
            [MULTI_PIPE_DIM, MULTI_PIPE_DIM],
        )
        b_tile: pl.Tile[[MULTI_PIPE_DIM, MULTI_PIPE_DIM], pl.FP32, pl.Mem.Vec] = pl.load(
            b,
            [0, 0],
            [MULTI_PIPE_DIM, MULTI_PIPE_DIM],
        )
        sum_tile: pl.Tile[[MULTI_PIPE_DIM, MULTI_PIPE_DIM], pl.FP32, pl.Mem.Vec] = pl.add(a_tile, b_tile)
        diff_tile: pl.Tile[[MULTI_PIPE_DIM, MULTI_PIPE_DIM], pl.FP32, pl.Mem.Vec] = pl.sub(a_tile, b_tile)
        # Push in reverse id order so the test fails if ids collapse onto one FIFO.
        pl.tpush_to_aic(diff_tile, split=0, id=1)
        pl.tpush_to_aic(sum_tile, split=0, id=0)

    @pl.function(type=pl.FunctionType.AIC)
    def cube_multi_pipe(
        self,
        a: pl.Tensor[[MULTI_PIPE_DIM, MULTI_PIPE_DIM], pl.FP32],
        b: pl.Tensor[[MULTI_PIPE_DIM, MULTI_PIPE_DIM], pl.FP32],
        output: pl.Out[pl.Tensor[[MULTI_PIPE_DIM, MULTI_PIPE_DIM], pl.FP32]],
    ) -> pl.Tensor[[MULTI_PIPE_DIM, MULTI_PIPE_DIM], pl.FP32]:
        v2c_buf_0 = pl.reserve_buffer(
            name="v2c_slot_buffer_0",
            size=MULTI_PIPE_BUFFER_SIZE,
            base=pl.AUTO,
        )
        v2c_buf_1 = pl.reserve_buffer(
            name="v2c_slot_buffer_1",
            size=MULTI_PIPE_BUFFER_SIZE,
            base=pl.AUTO,
        )
        pl.aic_initialize_pipe(
            pl.const(0, pl.INT32),
            v2c_buf_0,
            dir_mask=2,
            slot_size=MULTI_PIPE_SLOT_SIZE,
            id=0,
        )
        pl.aic_initialize_pipe(
            pl.const(0, pl.INT32),
            v2c_buf_1,
            dir_mask=2,
            slot_size=MULTI_PIPE_SLOT_SIZE,
            id=1,
        )
        sum_tile: pl.Tile[[MULTI_PIPE_DIM, MULTI_PIPE_DIM], pl.FP32, pl.Mem.Mat] = pl.tpop_from_aiv(
            split=0,
            id=0,
        )
        diff_tile: pl.Tile[[MULTI_PIPE_DIM, MULTI_PIPE_DIM], pl.FP32, pl.Mem.Mat] = pl.tpop_from_aiv(
            split=0,
            id=1,
        )
        sum_left = pl.move(sum_tile, target_memory=pl.Mem.Left)
        diff_right = pl.move(diff_tile, target_memory=pl.Mem.Right)
        result: pl.Tile[[MULTI_PIPE_DIM, MULTI_PIPE_DIM], pl.FP32] = pl.matmul(sum_left, diff_right)
        pl.tfree_to_aiv(sum_tile, id=0)
        pl.tfree_to_aiv(diff_tile, id=1)
        return pl.store(result, [0, 0], output)

    @pl.function(type=pl.FunctionType.Group)
    def group_func(
        self,
        a: pl.Tensor[[MULTI_PIPE_DIM, MULTI_PIPE_DIM], pl.FP32],
        b: pl.Tensor[[MULTI_PIPE_DIM, MULTI_PIPE_DIM], pl.FP32],
        output: pl.Out[pl.Tensor[[MULTI_PIPE_DIM, MULTI_PIPE_DIM], pl.FP32]],
    ) -> pl.Tensor[[MULTI_PIPE_DIM, MULTI_PIPE_DIM], pl.FP32]:
        result = self.cube_multi_pipe(a, b, output)
        self.vector_multi_pipe(a, b, output)
        return result

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        a: pl.Tensor[[MULTI_PIPE_DIM, MULTI_PIPE_DIM], pl.FP32],
        b: pl.Tensor[[MULTI_PIPE_DIM, MULTI_PIPE_DIM], pl.FP32],
        output: pl.Out[pl.Tensor[[MULTI_PIPE_DIM, MULTI_PIPE_DIM], pl.FP32]],
    ) -> pl.Tensor[[MULTI_PIPE_DIM, MULTI_PIPE_DIM], pl.FP32]:
        result = self.group_func(a, b, output)
        return result


class MultiPipeNoSplitTest(PTOTestCase):
    """Explicit two-pipe V->C setup: output = (a + b) @ (a - b)."""

    __test__ = False

    def get_name(self) -> str:
        return "cross_core_multiple_pipes_nosplit"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [MULTI_PIPE_DIM, MULTI_PIPE_DIM], DataType.FP32, init_value=torch.randn),
            TensorSpec("b", [MULTI_PIPE_DIM, MULTI_PIPE_DIM], DataType.FP32, init_value=torch.randn),
            TensorSpec("output", [MULTI_PIPE_DIM, MULTI_PIPE_DIM], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        return MultiPipeNoSplitProgram

    def compute_expected(self, tensors: dict[str, torch.Tensor], params=None) -> None:
        tensors["output"][:] = torch.matmul(tensors["a"] + tensors["b"], tensors["a"] - tensors["b"])


@pl.program
class ExplicitSlotNumProgram:
    """Two explicit V2C pipes with caller-pinned slot_num / local_slot_num."""

    @pl.function(type=pl.FunctionType.AIV, attrs={"dual_aiv_dispatch": True})
    def vector_slotnum(
        self,
        a: pl.Tensor[[SLOTNUM_DIM, SLOTNUM_DIM], pl.FP32],
        b: pl.Tensor[[SLOTNUM_DIM, SLOTNUM_DIM], pl.FP32],
        output: pl.Out[pl.Tensor[[SLOTNUM_DIM, SLOTNUM_DIM], pl.FP32]],
    ):
        v2c_peer_0 = pl.import_peer_buffer(name="v2c_slotnum_buffer_0", peer_func="cube_slotnum")
        v2c_peer_1 = pl.import_peer_buffer(name="v2c_slotnum_buffer_1", peer_func="cube_slotnum")
        pl.aiv_initialize_pipe(
            pl.const(0, pl.INT32),
            v2c_peer_0,
            dir_mask=2,
            slot_size=SLOTNUM_SLOT_SIZE,
            slot_num=SLOTNUM_SLOT_NUM,
            local_slot_num=SLOTNUM_LOCAL_SLOT_NUM,
            id=0,
        )
        pl.aiv_initialize_pipe(
            pl.const(0, pl.INT32),
            v2c_peer_1,
            dir_mask=2,
            slot_size=SLOTNUM_SLOT_SIZE,
            slot_num=SLOTNUM_SLOT_NUM,
            local_slot_num=SLOTNUM_LOCAL_SLOT_NUM,
            id=1,
        )
        a_tile: pl.Tile[[SLOTNUM_DIM, SLOTNUM_DIM], pl.FP32, pl.Mem.Vec] = pl.load(
            a, [0, 0], [SLOTNUM_DIM, SLOTNUM_DIM]
        )
        b_tile: pl.Tile[[SLOTNUM_DIM, SLOTNUM_DIM], pl.FP32, pl.Mem.Vec] = pl.load(
            b, [0, 0], [SLOTNUM_DIM, SLOTNUM_DIM]
        )
        sum_tile: pl.Tile[[SLOTNUM_DIM, SLOTNUM_DIM], pl.FP32, pl.Mem.Vec] = pl.add(a_tile, b_tile)
        diff_tile: pl.Tile[[SLOTNUM_DIM, SLOTNUM_DIM], pl.FP32, pl.Mem.Vec] = pl.sub(a_tile, b_tile)
        pl.tpush_to_aic(diff_tile, split=0, id=1)
        pl.tpush_to_aic(sum_tile, split=0, id=0)

    @pl.function(type=pl.FunctionType.AIC)
    def cube_slotnum(
        self,
        a: pl.Tensor[[SLOTNUM_DIM, SLOTNUM_DIM], pl.FP32],
        b: pl.Tensor[[SLOTNUM_DIM, SLOTNUM_DIM], pl.FP32],
        output: pl.Out[pl.Tensor[[SLOTNUM_DIM, SLOTNUM_DIM], pl.FP32]],
    ) -> pl.Tensor[[SLOTNUM_DIM, SLOTNUM_DIM], pl.FP32]:
        v2c_buf_0 = pl.reserve_buffer(name="v2c_slotnum_buffer_0", size=SLOTNUM_BUFFER_SIZE, base=pl.AUTO)
        v2c_buf_1 = pl.reserve_buffer(name="v2c_slotnum_buffer_1", size=SLOTNUM_BUFFER_SIZE, base=pl.AUTO)
        pl.aic_initialize_pipe(
            pl.const(0, pl.INT32),
            v2c_buf_0,
            dir_mask=2,
            slot_size=SLOTNUM_SLOT_SIZE,
            slot_num=SLOTNUM_SLOT_NUM,
            local_slot_num=SLOTNUM_LOCAL_SLOT_NUM,
            id=0,
        )
        pl.aic_initialize_pipe(
            pl.const(0, pl.INT32),
            v2c_buf_1,
            dir_mask=2,
            slot_size=SLOTNUM_SLOT_SIZE,
            slot_num=SLOTNUM_SLOT_NUM,
            local_slot_num=SLOTNUM_LOCAL_SLOT_NUM,
            id=1,
        )
        sum_tile: pl.Tile[[SLOTNUM_DIM, SLOTNUM_DIM], pl.FP32, pl.Mem.Mat] = pl.tpop_from_aiv(split=0, id=0)
        diff_tile: pl.Tile[[SLOTNUM_DIM, SLOTNUM_DIM], pl.FP32, pl.Mem.Mat] = pl.tpop_from_aiv(split=0, id=1)
        sum_left = pl.move(sum_tile, target_memory=pl.Mem.Left)
        diff_right = pl.move(diff_tile, target_memory=pl.Mem.Right)
        result: pl.Tile[[SLOTNUM_DIM, SLOTNUM_DIM], pl.FP32] = pl.matmul(sum_left, diff_right)
        pl.tfree_to_aiv(sum_tile, id=0)
        pl.tfree_to_aiv(diff_tile, id=1)
        return pl.store(result, [0, 0], output)

    @pl.function(type=pl.FunctionType.Group)
    def group_func(
        self,
        a: pl.Tensor[[SLOTNUM_DIM, SLOTNUM_DIM], pl.FP32],
        b: pl.Tensor[[SLOTNUM_DIM, SLOTNUM_DIM], pl.FP32],
        output: pl.Out[pl.Tensor[[SLOTNUM_DIM, SLOTNUM_DIM], pl.FP32]],
    ) -> pl.Tensor[[SLOTNUM_DIM, SLOTNUM_DIM], pl.FP32]:
        result = self.cube_slotnum(a, b, output)
        self.vector_slotnum(a, b, output)
        return result

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        a: pl.Tensor[[SLOTNUM_DIM, SLOTNUM_DIM], pl.FP32],
        b: pl.Tensor[[SLOTNUM_DIM, SLOTNUM_DIM], pl.FP32],
        output: pl.Out[pl.Tensor[[SLOTNUM_DIM, SLOTNUM_DIM], pl.FP32]],
    ) -> pl.Tensor[[SLOTNUM_DIM, SLOTNUM_DIM], pl.FP32]:
        result = self.group_func(a, b, output)
        return result


class ExplicitSlotNumTest(PTOTestCase):
    """Explicit slot_num / local_slot_num V->C setup: output = (a + b) @ (a - b)."""

    __test__ = False

    def get_name(self) -> str:
        return "cross_core_explicit_slot_num"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [SLOTNUM_DIM, SLOTNUM_DIM], DataType.FP32, init_value=torch.randn),
            TensorSpec("b", [SLOTNUM_DIM, SLOTNUM_DIM], DataType.FP32, init_value=torch.randn),
            TensorSpec("output", [SLOTNUM_DIM, SLOTNUM_DIM], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        return ExplicitSlotNumProgram

    def compute_expected(self, tensors: dict[str, torch.Tensor], params=None) -> None:
        tensors["output"][:] = torch.matmul(tensors["a"] + tensors["b"], tensors["a"] - tensors["b"])


class TestCrossCore:
    """Cross-core communication system tests."""

    def test_tpush_tpop_v2c_updown(self, test_runner):
        """V2C updown pipe: compile through full pipeline and verify kernel artifacts."""
        result = test_runner.run(V2CUDTest())
        assert result.passed, f"Cross-core V2C updown compilation failed: {result.error}"

    def test_tpush_tpop_v2c_leftright(self, test_runner):
        """V2C left-right pipe: compile through full pipeline and verify kernel artifacts."""
        result = test_runner.run(V2CLRTest())
        assert result.passed, f"Cross-core V2C left-right compilation failed: {result.error}"

    def test_tpush_tpop_v2c_nosplit(self, test_runner):
        """V2C no-split pipe: compile through full pipeline and verify correctness."""
        result = test_runner.run(V2CNoSplitTest())
        assert result.passed, f"Cross-core V2C no-split compilation failed: {result.error}"

    def test_tpop_c2v_leftright(self, test_runner):
        """C2V left-right pipe: compile through full pipeline and verify correctness."""
        result = test_runner.run(C2VLRTest())
        assert result.passed, f"Cross-core C2V left-right compilation failed: {result.error}"

    def test_tpop_c2v_updown(self, test_runner):
        """C2V updown pipe: compile through full pipeline and verify correctness."""
        result = test_runner.run(C2VUDTest())
        assert result.passed, f"Cross-core C2V updown compilation failed: {result.error}"

    # Re-enable on A5 hardware once the pinned PTO-ISA fixes no-split error 507018.
    @pytest.mark.platforms("a2a3", "a2a3sim", "a5sim")
    def test_tpop_c2v_nosplit(self, test_runner):
        """C2V no-split pipe: compile through full pipeline and verify correctness."""
        result = test_runner.run(C2VNoSplitTest())
        assert result.passed, f"Cross-core C2V no-split compilation failed: {result.error}"

    def test_tpop_bidirect_updown(self, test_runner):
        """Bidirect updown pipe: compile through full pipeline and verify correctness."""
        result = test_runner.run(BiDirectUDTest())
        assert result.passed, f"Cross-core bidirect updown compilation failed: {result.error}"

    def test_tpop_bidirect_leftright(self, test_runner):
        """Bidirect left-right pipe: compile through full pipeline and verify correctness."""
        result = test_runner.run(BiDirectLRTest())
        assert result.passed, f"Cross-core bidirect left-right compilation failed: {result.error}"

    # Re-enable on A5 hardware once the pinned PTO-ISA fixes no-split error 507018.
    @pytest.mark.platforms("a2a3", "a2a3sim", "a5sim")
    def test_tpop_bidirect_nosplit(self, test_runner):
        """Bidirect no-split pipe: compile through full pipeline and verify correctness."""
        result = test_runner.run(BiDirectNoSplitTest())
        assert result.passed, f"Cross-core bidirect no-split compilation failed: {result.error}"

    # Re-enable on A5 hardware once the pinned PTO-ISA fixes no-split error 507018.
    @pytest.mark.platforms("a2a3", "a2a3sim", "a5sim")
    def test_tpop_bidirect_spmd_nosplit(self, test_runner):
        """Bidirect cube<->vec + transpose fused in one no-split pl.spmd scope.

        On-board guard for #1761: the secondary-subblock replay of the scope's
        ``tile.transpose`` must not 507018-hang the AICore.
        """
        result = test_runner.run(BidirectSpmdNoSplitTest())
        assert result.passed, f"Cross-core bidirect spmd no-split failed: {result.error}"

    def test_multiple_pipes_nosplit(self, test_runner):
        """Explicit multiple pipe ids: compile through full pipeline and verify correctness."""
        result = test_runner.run(MultiPipeNoSplitTest())
        assert result.passed, f"Cross-core explicit multi-pipe no-split failed: {result.error}"

    # ptoas rejects the operand outright for the 950 frontend pipe lowering,
    # whatever its value --
    #   error: 'pto.aic_initialize_pipe' op 'local_slot_num' is only supported
    #          for a2/a3 frontend pipe lowering
    # Deselected rather than platform_xfail-ed: xfail says "this ought to work
    # and does not", which would keep a permanent platform limitation on the
    # report as if it were a defect awaiting a fix.
    @pytest.mark.platforms(
        "a2a3",
        "a2a3sim",
        reason=(
            "local_slot_num on pto.{aic,aiv}_initialize_pipe is an a2/a3-only operand, so the "
            "manual pl.{aic,aiv}_initialize_pipe route this case exercises does not exist on 950"
        ),
    )
    def test_explicit_slot_num(self, test_runner):
        """Explicit slot_num / local_slot_num: compile through full pipeline and verify correctness."""
        result = test_runner.run(ExplicitSlotNumTest())
        assert result.passed, f"Cross-core explicit slot_num failed: {result.error}"


def _l2_hint_case(load_hint, store_hint, planner):
    """Exercise explicit hints beside ordinary transfers inside a tile loop."""

    @pl.jit.incore
    def hinted_kernel(
        x: pl.Tensor[[64, 32], pl.FP32],
        y: pl.Tensor[[64, 32], pl.FP32],
        out: pl.Out[pl.Tensor[[64, 32], pl.FP32]],
    ) -> pl.Tensor[[64, 32], pl.FP32]:
        for i, (out_iter,) in pl.range(2, init_values=(out,)):
            a = pl.load(x, [i * 32, 0], [32, 32], cache=load_hint)
            b = pl.load(y, [i * 32, 0], [32, 32])
            updated = pl.store(pl.add(a, b), [i * 32, 0], out_iter, cache=store_hint)
            out = pl.yield_(updated)
        return out

    @pl.jit
    def hinted_add(
        x: pl.Tensor[[64, 32], pl.FP32],
        y: pl.Tensor[[64, 32], pl.FP32],
        out: pl.Out[pl.Tensor[[64, 32], pl.FP32]],
    ) -> pl.Tensor[[64, 32], pl.FP32]:
        return hinted_kernel(x, y, out)

    return pytest.param(
        st.case(
            hinted_add,
            inputs=lambda: {
                "x": (torch.arange(64 * 32).reshape(64, 32) % 127 - 63).float(),
                "y": (torch.arange(64 * 32).reshape(64, 32) % 31 - 15).float(),
                "out": torch.full((64, 32), float("nan"), dtype=torch.float32),
            },
            name=f"l2_{load_hint.name}_{store_hint.name}_{planner.name}",
            golden=lambda tensors: tensors["x"] + tensors["y"],
            rtol=0.0,
            atol=0.0,
        ),
        marks=pytest.mark.compile(memory_planner=planner),
    )


@pytest.mark.platforms("a5", "a5sim")
@st.cases(
    *[
        _l2_hint_case(load_hint, store_hint, planner)
        for load_hint in _LOAD_POLICIES
        for store_hint in _STORE_POLICIES
        for planner in (MemoryPlanner.PYPTO, MemoryPlanner.PTOAS)
    ]
)
def test_l2_hints_preserve_results(_cache_case_run):
    """Check numerical results and the selected ISA modes on A5 CI."""
    case_run, work_dir = _cache_case_run
    case_run.assert_passed()
    sources = list((work_dir / "kernels").rglob("*.cpp"))
    assert sources, "the compiled case must retain its kernel sources"
    cpp = "\n".join(path.read_text() for path in sources)
    load_policy = next(p for p in _LOAD_POLICIES if case_run.case.name.startswith(f"l2_{p.name}_"))
    suffix = case_run.case.name.removeprefix(f"l2_{load_policy.name}_")
    store_policy = next(p for p in _STORE_POLICIES if suffix.startswith(f"{p.name}_"))
    load_hint = "".join(word.title() for word in load_policy.name.split("_"))
    store_hint = "".join(word.title() for word in store_policy.name.split("_"))
    assert f"TLOAD<pto::TLoadL2Hint::{load_hint}" in cpp
    assert f"TSTORE<pto::TStoreL2Hint::{store_hint}" in cpp
    assert "__pypto_l2_hint" not in cpp


@pl.jit
def _gather_cache_windows(
    main_kv: pl.Tensor[[4, 512], pl.INT8],
    extra_kv: pl.Tensor[[4, 512], pl.INT8],
    seed: pl.Tensor[[6, 544], pl.INT8],
    out: pl.Out[pl.Tensor[[6, 544], pl.INT8]],
) -> pl.Tensor[[6, 544], pl.INT8]:
    with pl.at(level=pl.Level.CORE_GROUP):
        buf = pl.load(seed, [0, 0], [6, 544])
        # Finish the sentinel DMA before the two partial writes reuse its UB
        # addresses. The two gathers write disjoint rows and can run together.
        pl.system.barrier(pipe=pl.PipeType.MTE2)
        buf = pl.tile.gather_row(
            buf,
            main_kv,
            [0, 0],
            [2, 0],
            [2, 544],
            valid_shape=[2, 512],
            cache=pl.CachePolicy.NORMAL_LAST_VICTIM,
        )
        buf = pl.tile.gather_row(
            buf, extra_kv, [2, 0], [0, 0], [2, 544], valid_shape=[2, 512], cache=pl.CachePolicy.NOT_ALLOC_KEEP
        )
        out = pl.store(buf, [0, 0], out)
    return out


def _gather_cache_golden(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    # Preserve both the 32-byte pitch gap and the two unaddressed rows.
    expected = tensors["seed"].clone()
    expected[:2, :512] = tensors["main_kv"][2:]
    expected[2:4, :512] = tensors["extra_kv"][:2]
    return expected


@pytest.mark.platforms("a5", "a5sim")
@st.cases(
    st.case(
        _gather_cache_windows,
        inputs=lambda: {
            "main_kv": (torch.arange(4 * 512).reshape(4, 512) % 101 + 1).to(torch.int8),
            "extra_kv": -(torch.arange(4 * 512).reshape(4, 512) % 101 + 1).to(torch.int8),
            "seed": torch.full((6, 544), 113, dtype=torch.int8),
            "out": torch.zeros((6, 544), dtype=torch.int8),
        },
        name="l2_gather_padded_windows",
        golden=_gather_cache_golden,
        rtol=0.0,
        atol=0.0,
    )
)
def test_gather_row_l2_hints_preserve_padding(case_run: st.CaseRun) -> None:
    """Two differently hinted GM reads update disjoint windows of one UB tile."""
    case_run.assert_passed()


def _scope_rebind_case(policy, planner, explicit_default):
    override = pl.CachePolicy.DEFAULT if explicit_default else None

    @pl.jit
    def scoped_rebind(x: pl.Tensor[[32, 32], pl.FP32], out: pl.Out[pl.Tensor[[32, 32], pl.FP32]]):
        with pl.at(level=pl.Level.CORE_GROUP):
            pl.set_cache_policy(out, policy)
            value = pl.add(x, x)
            out = pl.assemble(out, value, [0, 0])
            first = pl.load(out, [0, 0], [32, 32])
            out = pl.store(pl.add(first, first), [0, 0], out)
            second = pl.load(out, [0, 0], [32, 32], cache=override)
            out = pl.store(second, [0, 0], out)
        return out

    name = f"l2_scope_rebind_{policy.name}_{explicit_default}_{planner.name}"
    case = st.case(
        scoped_rebind,
        inputs={
            "x": st.tensor(
                (32, 32),
                torch.float32,
                init=lambda: (torch.arange(32 * 32).reshape(32, 32) % 127 - 63).float(),
            ),
            "out": st.full((32, 32), float("nan"), torch.float32),
        },
        name=name,
        golden=lambda tensors: tensors["x"] * 4,
        rtol=0.0,
        atol=0.0,
    )
    return pytest.param(
        policy,
        explicit_default,
        case,
        id=name,
        marks=pytest.mark.compile(memory_planner=planner),
    )


@pytest.fixture
def _cache_case_run(_st_case, test_runner, tmp_path, monkeypatch):
    # CI runs inline under --forked; keep its sources as well as batch artifacts.
    monkeypatch.setattr(test_runner.config, "save_kernels", True)
    monkeypatch.setattr(test_runner.config, "save_kernels_dir", str(tmp_path))
    run = st.CaseRun(_st_case, test_runner.run(_st_case))
    return run, run.work_dir or (tmp_path / _st_case.name)


@pytest.mark.platforms("a5", "a5sim")
@pytest.mark.parametrize(
    "policy, explicit_default, _st_case",
    [
        _scope_rebind_case(policy, planner, explicit_default)
        for policy in (
            pl.CachePolicy.NORMAL_FIRST_VICTIM,
            pl.CachePolicy.NORMAL_LAST_VICTIM,
            pl.CachePolicy.NORMAL_PERSISTENT,
        )
        for planner in (MemoryPlanner.PYPTO, MemoryPlanner.PTOAS)
        for explicit_default in (False, True)
    ],
)
def test_scope_cache_policy_survives_gm_rebinding(_cache_case_run, policy, explicit_default):
    """Check inherited ISA modes as well as values after assemble/store rebindings."""
    _assert_scope_rebind_hints(_cache_case_run, policy, explicit_default)


def _assert_scope_rebind_hints(scope_rebind_run, policy, explicit_default):
    case_run, work_dir = scope_rebind_run
    case_run.assert_passed()
    sources = list((work_dir / "kernels").rglob("*.cpp"))
    assert sources, "the compiled case must retain its kernel sources"
    cpp = "\n".join(path.read_text() for path in sources)
    hint = {
        pl.CachePolicy.NORMAL_FIRST_VICTIM: "NormalFirstVictim",
        pl.CachePolicy.NORMAL_LAST_VICTIM: "NormalLastVictim",
        pl.CachePolicy.NORMAL_PERSISTENT: "NormalPersistent",
    }[policy]
    assert cpp.count(f"TLOAD<pto::TLoadL2Hint::{hint}>") == (1 if explicit_default else 2)
    assert "TSTORE<pto::TStoreL2Hint" not in cpp, "scope policies govern reads only"


def _rebind_input() -> torch.Tensor:
    return (torch.arange(32 * 32).reshape(32, 32) % 127 - 63).float()


def _rebind_marks(planner, *, replay_on_sim: bool):
    marks = [pytest.mark.compile(memory_planner=planner)]
    if replay_on_sim:
        # The simulator replays this input in the first item's fork. On the
        # board both inputs must go through the harness's device allocation.
        marks.append(pytest.mark.platforms("a5", reason="Second input replayed by the paired A5sim case"))
    return marks


def _replay_rebind_on_sim(scope_rebind_run, config: RunConfig, *, control: int, factor: int) -> None:
    """Change only the runtime INT32 tensor and check a fresh output against its own golden."""
    if config.platform != "a5sim" or config.codegen_only:
        return
    case_run, work_dir = scope_rebind_run
    compiled = ir.CompiledProgram.from_dir(
        work_dir, backend_type=config.backend_type, execution_mode=config.execution_mode
    )
    x = _rebind_input()
    expected = x * factor
    out = torch.full_like(x, float("nan"))
    compiled(x, torch.tensor([control], dtype=torch.int32), out, config=config)
    torch.testing.assert_close(
        out,
        expected,
        rtol=0,
        atol=0,
        msg=lambda detail: f"{case_run.case.name} replay with control={control}: {detail}",
    )


def _scope_conditional_rebind_case(policy, planner, take_then):
    @pl.jit
    def scoped_conditional_rebind(
        x: pl.Tensor[[32, 32], pl.FP32],
        flags: pl.Tensor[[1], pl.INT32],
        out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
    ):
        with pl.at(level=pl.Level.CORE_GROUP):
            pl.set_cache_policy(out, policy)
            if pl.read(flags, [0]) > 0:
                out = pl.assemble(out, pl.add(x, x), [0, 0])
            else:
                value = pl.load(x, [0, 0], [32, 32])
                out = pl.store(pl.add(value, pl.add(value, value)), [0, 0], out)
            first = pl.load(out, [0, 0], [32, 32])
            out = pl.store(pl.add(first, first), [0, 0], out)
            second = pl.load(out, [0, 0], [32, 32])
            out = pl.store(second, [0, 0], out)
        return out

    name = f"l2_scope_if_{take_then}_{policy.name}_{planner.name}"
    factor = 4 if take_then else 6
    case = st.case(
        scoped_conditional_rebind,
        inputs={
            "x": st.tensor((32, 32), torch.float32, init=_rebind_input),
            "flags": st.tensor(
                (1,), torch.int32, init=lambda: torch.tensor([int(take_then)], dtype=torch.int32)
            ),
            "out": st.full((32, 32), float("nan"), torch.float32),
        },
        name=name,
        golden=lambda tensors: tensors["x"] * factor,
        rtol=0.0,
        atol=0.0,
    )
    return pytest.param(policy, case, id=name, marks=_rebind_marks(planner, replay_on_sim=take_then))


@pytest.mark.platforms("a5", "a5sim")
@pytest.mark.parametrize(
    "policy, _st_case",
    [
        _scope_conditional_rebind_case(policy, planner, take_then)
        for policy in (
            pl.CachePolicy.NORMAL_FIRST_VICTIM,
            pl.CachePolicy.NORMAL_LAST_VICTIM,
            pl.CachePolicy.NORMAL_PERSISTENT,
        )
        for planner in (MemoryPlanner.PYPTO, MemoryPlanner.PTOAS)
        for take_then in (False, True)
    ],
)
def test_scope_cache_policy_survives_conditional_gm_rebinding(_cache_case_run, policy, test_config):
    """Both runtime branches retain the selected read mode after their GM merge."""
    _assert_scope_rebind_hints(_cache_case_run, policy, False)
    # The harness already checked the else branch (6*x). Reuse its kernel for then (4*x).
    _replay_rebind_on_sim(_cache_case_run, test_config, control=1, factor=4)


def _scope_loop_rebind_case(policy, planner, explicit_default, use_while, steps):
    override = pl.CachePolicy.DEFAULT if explicit_default else None

    @pl.jit.inline
    def for_rebind(
        x: pl.Tensor[[32, 32], pl.FP32],
        out: pl.Tensor[[32, 32], pl.FP32],
        limit: pl.Scalar[pl.INT32],
    ):
        for i, (carried,) in pl.range(limit, init_values=(out,)):
            updated = pl.assemble(carried, pl.add(carried, x), [0, 0])
            out = pl.yield_(updated)
        return out

    @pl.jit.inline
    def while_rebind(
        x: pl.Tensor[[32, 32], pl.FP32],
        out: pl.Tensor[[32, 32], pl.FP32],
        limit: pl.Scalar[pl.INT32],
    ):
        for i, carried in pl.while_(init_values=(0, out)):
            pl.cond(i < limit)
            updated = pl.assemble(carried, pl.add(carried, x), [0, 0])
            _i, out = pl.yield_(i + 1, updated)
        return out

    rebind = while_rebind if use_while else for_rebind

    @pl.jit
    def scoped_loop_rebind(
        x: pl.Tensor[[32, 32], pl.FP32],
        counts: pl.Tensor[[1], pl.INT32],
        out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
    ):
        with pl.at(level=pl.Level.CORE_GROUP):
            pl.set_cache_policy(out, policy)
            out = pl.assemble(out, pl.add(x, x), [0, 0])
            limit = pl.read(counts, [0])
            out = rebind(x, out, limit)
            second = pl.load(out, [0, 0], [32, 32], cache=override)
            out = pl.store(pl.add(second, second), [0, 0], out)
        return out

    kind = "while" if use_while else "for"
    name = f"l2_scope_loop_{kind}_{steps}_{policy.name}_{explicit_default}_{planner.name}"
    case = st.case(
        scoped_loop_rebind,
        inputs={
            "x": st.tensor((32, 32), torch.float32, init=_rebind_input),
            "counts": st.tensor((1,), torch.int32, init=lambda: torch.tensor([steps], dtype=torch.int32)),
            "out": st.full((32, 32), float("nan"), torch.float32),
        },
        name=name,
        golden=lambda tensors: tensors["x"] * (4 + 2 * steps),
        rtol=0.0,
        atol=0.0,
    )
    return pytest.param(
        policy,
        explicit_default,
        case,
        id=name,
        marks=_rebind_marks(planner, replay_on_sim=steps == 2),
    )


@pytest.mark.platforms("a5", "a5sim")
@pytest.mark.parametrize(
    "policy, explicit_default, _st_case",
    [
        _scope_loop_rebind_case(policy, planner, explicit_default, use_while, steps)
        for policy in (
            pl.CachePolicy.NORMAL_FIRST_VICTIM,
            pl.CachePolicy.NORMAL_LAST_VICTIM,
            pl.CachePolicy.NORMAL_PERSISTENT,
        )
        for planner in (MemoryPlanner.PYPTO, MemoryPlanner.PTOAS)
        for explicit_default in (False, True)
        for use_while in (False, True)
        for steps in (0, 2)
    ],
)
def test_scope_cache_policy_survives_loop_results(_cache_case_run, policy, explicit_default, test_config):
    """Check zero/multiple iterations and ISA hints after for/while GM results."""
    _assert_scope_rebind_hints(_cache_case_run, policy, explicit_default)
    # Zero iterations yield 4*x. Each iteration adds x before the final doubling.
    _replay_rebind_on_sim(_cache_case_run, test_config, control=2, factor=8)


def _acc_store_cache_case(policy, planner, quantized, with_relu):
    scale = 0.5 if quantized else None

    @pl.jit.incore
    def acc_store(
        x: pl.Tensor[[16, 64], pl.FP16],
        y: pl.Tensor[[32, 64], pl.FP16],
        out: pl.Out[pl.Tensor[[16, 32], pl.FP16]],
    ):
        lhs = pl.load(x, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
        rhs = pl.load(y, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        acc = pl.matmul(
            pl.tile.move(lhs, target_memory=pl.Mem.Left),
            pl.tile.move(pl.tile.transpose_view(rhs), target_memory=pl.Mem.Right),
        )
        return pl.store(acc, [0, 0], out, cache=policy, pre_quant=scale, pre_relu=with_relu)

    @pl.jit
    def acc_writeback(
        x: pl.Tensor[[16, 64], pl.FP16],
        y: pl.Tensor[[32, 64], pl.FP16],
        out: pl.Out[pl.Tensor[[16, 32], pl.FP16]],
    ):
        return acc_store(x, y, out)

    def golden(tensors):
        value = tensors["x"].float() @ tensors["y"].float().T
        if with_relu:
            value = torch.relu(value)
        return (value * (0.5 if quantized else 1.0)).half()

    name = f"l2_acc_{policy.name}_quant{quantized}_relu{with_relu}_{planner.name}"
    case = st.case(
        acc_writeback,
        inputs={
            "x": st.tensor(
                (16, 64), torch.float16, init=lambda: (torch.arange(16 * 64).reshape(16, 64) % 7 - 3).half()
            ),
            "y": st.tensor(
                (32, 64), torch.float16, init=lambda: (torch.arange(32 * 64).reshape(32, 64) % 5 - 2).half()
            ),
            "out": st.full((16, 32), float("nan"), torch.float16),
        },
        name=name,
        golden=golden,
        rtol=0.0,
        atol=0.0,
    )
    return pytest.param(policy, case, id=name, marks=pytest.mark.compile(memory_planner=planner))


@pytest.mark.platforms("a5", "a5sim")
@pytest.mark.parametrize(
    "policy, _st_case",
    [
        _acc_store_cache_case(policy, planner, quantized, with_relu)
        for policy in _STORE_POLICIES
        for planner in (MemoryPlanner.PYPTO, MemoryPlanner.PTOAS)
        for quantized in (False, True)
        for with_relu in (False, True)
    ],
)
def test_acc_store_cache_policy_preserves_results(case_run, policy):
    """All four A5 store modes preserve plain/ReLU/quantized ACC writeback."""
    case_run.assert_passed()


def _direct_push(final: bool, *, bf16: bool):
    dtype = pl.BF16 if bf16 else pl.FP32

    @pl.jit.incore(level=pl.Level.AIC)
    def produce(
        a: pl.Tensor[[64, 64], pl.BF16],
        b: pl.Tensor[[64, 128], pl.BF16],
    ):
        mailbox: pl.Tile[[32, 128], dtype, pl.MemRef("ub"), pl.Mem.Vec] = pl.tile.create(
            [32, 128], dtype, target_memory=pl.Mem.Vec
        )
        if bf16:
            right = pl.tile.load(b, [0, 0], [64, 128], target_memory=pl.Mem.Mat)
            left0 = pl.tile.load(a, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
            acc0 = pl.tile.matmul(left0, right)
            pl.tpush_to_aiv(acc0, split=0, dst=mailbox, aiv_subblockid=0)
            left1 = pl.tile.load(a, [32, 0], [32, 64], target_memory=pl.Mem.Mat)
            acc1 = pl.tile.matmul(left1, right)
            pl.tpush_to_aiv(acc1, split=0, dst=mailbox, aiv_subblockid=1)
        elif final:
            left = pl.tile.load(a, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
            right = pl.tile.load(b, [0, 0], [64, 128], target_memory=pl.Mem.Mat)
            acc = pl.tile.matmul(left, right, acc_phase=pl.AccPhase.Partial)
            acc = pl.tile.matmul_acc(acc, left, right, acc_phase=pl.AccPhase.Final)
            pl.tpush_to_aiv(acc, split=1, dst=mailbox, st_phase=pl.STPhase.Final)
        else:
            left = pl.tile.load(a, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
            for part in pl.range(2):
                right = pl.tile.load(b, [0, part * 64], [64, 64], target_memory=pl.Mem.Mat)
                acc = pl.tile.matmul(left, right)
                pl.tpush_to_aiv(acc, split=1, dst=mailbox, offset=[0, part * 64])

        # Signal each lane after FIX has written its full 32 x 128 mailbox.
        pl.system.set_intra_block(4, pipe=pl.PipeType.FIX)
        pl.system.set_intra_block(20, pipe=pl.PipeType.FIX)

    @pl.jit.incore(level=pl.Level.AIV)
    def consume(out: pl.Out[pl.Tensor[[64, 128], dtype]]):
        pl.func_attr({"split_aiv": True, "split": pl.SplitMode.NONE})
        mailbox: pl.Tile[[32, 128], dtype, pl.MemRef("ub"), pl.Mem.Vec] = pl.tile.create(
            [32, 128], dtype, target_memory=pl.Mem.Vec
        )
        pl.system.wait_intra_block(4, pipe=pl.PipeType.MTE3)
        pl.tile.mark_remote_written(mailbox)
        return pl.tile.store(mailbox, [pl.tile.get_subblock_idx() * 32, 0], out)

    @pl.jit.incore(level=pl.Level.CORE_GROUP)
    def group(
        a: pl.Tensor[[64, 64], pl.BF16],
        b: pl.Tensor[[64, 128], pl.BF16],
        out: pl.Out[pl.Tensor[[64, 128], dtype]],
    ):
        produce(a, b)
        return consume(out)

    @pl.jit(auto_scope=False)
    def main(
        a: pl.Tensor[[64, 64], pl.BF16],
        b: pl.Tensor[[64, 128], pl.BF16],
        out: pl.Out[pl.Tensor[[64, 128], dtype]],
    ):
        with pl.spmd(1):
            out = group(a, b, out)
        return out

    return main


def _direct_push_case(final: bool, *, bf16: bool = False):
    def build_inputs():
        a = torch.arange(1, 65, dtype=torch.bfloat16).reshape(64, 1).expand(64, 64).contiguous()
        b = torch.arange(1, 129, dtype=torch.bfloat16).expand(64, 128).contiguous()
        out = torch.zeros(64, 128, dtype=torch.bfloat16 if bf16 else torch.float32)
        return {"a": a, "b": b, "out": out}

    def golden(tensors):
        product = tensors["a"].float() @ tensors["b"].float()
        if bf16:
            # The two 32-row products differ, so swapping or broadcasting either lane fails.
            return product.bfloat16()
        return product * 2 if final else product

    name = "direct_bf16_selected_lane" if bf16 else ("direct_final" if final else "direct_column_fragments")
    return st.case(
        _direct_push(final, bf16=bf16),
        inputs=build_inputs,
        name=name,
        golden=golden,
        rtol=0,
        atol=0,
    )


@pytest.mark.platforms("a5")
@st.cases(_direct_push_case(False), _direct_push_case(True), _direct_push_case(False, bf16=True))
def test_direct_tpush_to_aiv(case_run):
    case_run.assert_passed()


@pl.jit.incore(level=pl.Level.AIC)
def _write_quantized_peer_mailboxes(
    a: pl.Tensor[[64, 64], pl.INT8],
    b: pl.Tensor[[64, 128], pl.INT8],
    coefficient: pl.Tensor[[1], pl.FP32],
    words: pl.Tensor[[1, 128], pl.INT64],
):
    mailbox: pl.Tile[[32, 64], pl.FP16, pl.MemRef("ub"), pl.Mem.Vec] = pl.tile.create(
        [32, 64], pl.FP16, target_memory=pl.Mem.Vec
    )
    left = pl.tile.load(a, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
    right = pl.tile.load(b, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
    whole = pl.tile.matmul(left, right)
    scale = pl.tensor.read(coefficient, [0])
    pl.tpush_to_aiv(whole, split=0, dst=mailbox, aiv_subblockid=0, pre_quant=scale, pre_relu=True)

    # Two controls write the right-hand rectangles of lane 0 independently.
    patch_left = pl.tile.load(a, [48, 0], [16, 64], target_memory=pl.Mem.Mat)
    patch_right = pl.tile.load(b, [0, 64], [64, 32], target_memory=pl.Mem.Mat)
    patch = pl.tile.matmul(patch_left, patch_right)
    pl.tpush_to_aiv(
        patch,
        split=0,
        dst=mailbox,
        aiv_subblockid=0,
        offset=[0, 32],
        pre_quant=pl.const(0x3E000000, pl.UINT64),  # Binary32 encoding of 0.125
    )
    scalar_word = pl.tensor.read(words, [0, 0])
    pl.tpush_to_aiv(
        patch, split=0, dst=mailbox, aiv_subblockid=0, offset=[16, 32], pre_quant=scalar_word, pre_relu=True
    )

    # Lane 1 receives a source window whose first scale is word 32.
    full_left = pl.tile.load(a, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
    full_right = pl.tile.load(b, [0, 0], [64, 128], target_memory=pl.Mem.Mat)
    full = pl.tile.matmul(full_left, full_right)
    factors = pl.tile.move(pl.tile.load(words, [0, 0], [1, 128], target_memory=pl.Mem.Mat), pl.Mem.Scaling)
    pl.tpush_to_aiv(full, split=0, dst=mailbox, aiv_subblockid=1, src_offset=[16, 32], pre_quant=factors)
    pl.system.set_intra_block(4, pipe=pl.PipeType.FIX)
    pl.system.set_intra_block(20, pipe=pl.PipeType.FIX)


@pl.jit.incore(level=pl.Level.AIV)
def _read_quantized_peer_mailbox(out: pl.Out[pl.Tensor[[64, 64], pl.FP16]]):
    pl.func_attr({"split_aiv": True, "split": pl.SplitMode.NONE})
    mailbox: pl.Tile[[32, 64], pl.FP16, pl.MemRef("ub"), pl.Mem.Vec] = pl.tile.create(
        [32, 64], pl.FP16, target_memory=pl.Mem.Vec
    )
    pl.system.wait_intra_block(4, pipe=pl.PipeType.MTE3)
    pl.tile.mark_remote_written(mailbox)
    return pl.tile.store(mailbox, [pl.tile.get_subblock_idx() * 32, 0], out)


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _quantized_peer_group(
    a: pl.Tensor[[64, 64], pl.INT8],
    b: pl.Tensor[[64, 128], pl.INT8],
    coefficient: pl.Tensor[[1], pl.FP32],
    words: pl.Tensor[[1, 128], pl.INT64],
    out: pl.Out[pl.Tensor[[64, 64], pl.FP16]],
):
    _write_quantized_peer_mailboxes(a, b, coefficient, words)
    return _read_quantized_peer_mailbox(out)


@pl.jit(auto_scope=False)
def _quantized_peer_windows(
    a: pl.Tensor[[64, 64], pl.INT8],
    b: pl.Tensor[[64, 128], pl.INT8],
    coefficient: pl.Tensor[[1], pl.FP32],
    words: pl.Tensor[[1, 128], pl.INT64],
    out: pl.Out[pl.Tensor[[64, 64], pl.FP16]],
):
    with pl.spmd(1):
        out = _quantized_peer_group(a, b, coefficient, words, out)
    return out


def _quantized_peer_case():
    def build_inputs():
        generator = torch.Generator().manual_seed(0)
        a = torch.randint(-4, 5, (64, 64), dtype=torch.int8, generator=generator)
        b = torch.randint(-4, 5, (64, 128), dtype=torch.int8, generator=generator)
        factors = (torch.arange(128, dtype=torch.float32) + 1).reshape(1, 128) / 64
        coefficient = torch.tensor([0.5], dtype=torch.float32)
        factors[0, 0] = -0.25  # TINSERT reads word zero as its scalar control. TEXTRACT starts at word 32.
        words = factors.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        return {
            "a": a,
            "b": b,
            "coefficient": coefficient,
            "words": words,
            "out": torch.zeros(64, 64, dtype=torch.float16),
        }

    def golden(tensors):
        factors = (torch.arange(128, dtype=torch.float32) + 1).reshape(1, 128) / 64
        product = (tensors["a"].int() @ tensors["b"].int()).float()
        lane0 = product[:32, :64].relu() * 0.5
        lane0[:16, 32:] = product[48:, 64:96] * 0.125
        lane0[16:, 32:] = product[48:, 64:96].relu() * -0.25
        lane1 = product[16:48, 32:96] * factors[:, 32:96]
        return torch.cat([lane0, lane1]).half()

    return st.case(
        _quantized_peer_windows,
        inputs=build_inputs,
        golden=golden,
        atol=0,
        rtol=0,
    )


@pytest.mark.platforms("a5", reason="Selected-lane FIXPIPE writes target A5 peer UB")
@st.cases(_quantized_peer_case())
def test_quantized_direct_tpush_windows(case_run):
    case_run.assert_passed()


def _layout_writeback(
    layout: str,
    split: int = 0,
    fractal: int = 512,
    partial_source: bool = False,
    transfer: str = "whole",
    integer: bool = False,
):
    rows = 16 if split == 1 or partial_source else 32
    cols = 32 if split == 2 or partial_source else 64
    dtype = pl.INT32 if integer else (pl.FP32 if split else pl.FP16)
    source_dtype = pl.INT8 if integer else pl.FP16
    patch_nz = layout == "nz"
    read_window = transfer == "source"
    write_window = transfer == "destination"
    blayout = pl.TileLayout.row_major if layout == "nd" else pl.TileLayout.col_major
    slayout = pl.TileLayout.row_major if layout == "nz" else pl.TileLayout.none_box

    @pl.jit.incore(level=pl.Level.AIC)
    def produce(a: pl.Tensor[[32, 32], source_dtype], b: pl.Tensor[[32, 64], source_dtype]):
        mailbox: pl.Tile[
            [rows, cols],
            dtype,
            pl.MemRef("ub"),
            pl.Mem.Vec,
            pl.TileView(blayout=blayout, slayout=slayout, fractal=fractal),
        ] = pl.tile.create([rows, cols], dtype, target_memory=pl.Mem.Vec)
        left = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        right = pl.tile.load(b, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        if partial_source:
            full = pl.tile.matmul(left, right)
            rectangle = pl.tile.set_validshape(full, 16, 32)
            pl.tpush_to_aiv(rectangle, split=0, dst=mailbox, aiv_subblockid=0)
            pl.tpush_to_aiv(rectangle, split=0, dst=mailbox, aiv_subblockid=1, pre_quant=0.5)
        elif split:
            product = pl.tile.matmul(left, right)
            if read_window:
                pl.tpush_to_aiv(product, split=split, dst=mailbox, src_offset=[0, 0])
            else:
                pl.tpush_to_aiv(product, split=split, dst=mailbox)
            if write_window:
                lhs = pl.tile.load(a, [0, 0], [16, 32], target_memory=pl.Mem.Mat)
                rhs = pl.tile.load(b, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
                patch = pl.tile.matmul(lhs, rhs)
                pl.tpush_to_aiv(patch, split=split, dst=mailbox, offset=[rows // 2, cols // 2])
        elif integer:
            product = pl.tile.matmul(left, right)
            pl.tpush_to_aiv(product, split=0, dst=mailbox, aiv_subblockid=0)
            pl.tpush_to_aiv(product, split=0, dst=mailbox, aiv_subblockid=1)
        else:
            acc = pl.tile.matmul(left, right, acc_phase=pl.AccPhase.Partial)
            acc = pl.tile.matmul_acc(acc, left, right, acc_phase=pl.AccPhase.Final)
            pl.tpush_to_aiv(acc, split=0, dst=mailbox, aiv_subblockid=0, st_phase=pl.STPhase.Partial)
            pl.tpush_to_aiv(
                acc,
                split=0,
                dst=mailbox,
                aiv_subblockid=1,
                pre_quant=pl.const(0x3F000000, pl.UINT64),
                st_phase=pl.STPhase.Final,
            )
            if patch_nz:
                lhs = pl.tile.load(a, [0, 0], [16, 32], target_memory=pl.Mem.Mat)
                rhs = pl.tile.load(b, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
                patch = pl.tile.matmul(lhs, rhs)
                pl.tpush_to_aiv(patch, split=0, dst=mailbox, aiv_subblockid=0, offset=[16, 32])
        pl.system.set_intra_block(4, pipe=pl.PipeType.FIX)
        pl.system.set_intra_block(20, pipe=pl.PipeType.FIX)

    @pl.jit.incore(level=pl.Level.AIV)
    def consume(out: pl.Out[pl.Tensor[[2 * rows, cols], dtype]]):
        pl.func_attr({"split_aiv": True, "split": pl.SplitMode.NONE})
        mailbox: pl.Tile[
            [rows, cols],
            dtype,
            pl.MemRef("ub"),
            pl.Mem.Vec,
            pl.TileView(blayout=blayout, slayout=slayout, fractal=fractal),
        ] = pl.tile.create([rows, cols], dtype, target_memory=pl.Mem.Vec)
        pl.system.wait_intra_block(4, pipe=pl.PipeType.MTE3)
        pl.tile.mark_remote_written(mailbox)
        # Read the exact bytes at the named mailbox. A logical layout
        # conversion here would mask a producer using the wrong physical pitch.
        raw: pl.Tile[[rows, cols], dtype, pl.MemRef("ub"), pl.Mem.Vec] = pl.tile.create(
            [rows, cols], dtype, target_memory=pl.Mem.Vec
        )
        return pl.tile.store(raw, [pl.tile.get_subblock_idx() * rows, 0], out)

    @pl.jit.incore(level=pl.Level.CORE_GROUP)
    def group(
        a: pl.Tensor[[32, 32], source_dtype],
        b: pl.Tensor[[32, 64], source_dtype],
        out: pl.Out[pl.Tensor[[2 * rows, cols], dtype]],
    ):
        produce(a, b)
        return consume(out)

    @pl.jit(auto_scope=False)
    def main(
        a: pl.Tensor[[32, 32], source_dtype],
        b: pl.Tensor[[32, 64], source_dtype],
        out: pl.Out[pl.Tensor[[2 * rows, cols], dtype]],
    ):
        with pl.spmd(1):
            out = group(a, b, out)
        return out

    def build_inputs():
        generator = torch.Generator().manual_seed(369)
        a = torch.randint(-4, 5, (32, 32), generator=generator).half()
        b = torch.randint(-4, 5, (32, 64), generator=generator).half()
        if integer:
            a, b = a.to(torch.int8), b.to(torch.int8)
        out = torch.zeros(
            2 * rows, cols, dtype=torch.int32 if integer else (torch.float32 if split else torch.float16)
        )
        return {"a": a, "b": b, "out": out}

    def packed(values):
        if layout == "dn":
            return values.T.contiguous().reshape(rows, cols)
        if layout == "nz":
            c0 = fractal // (16 * values.element_size())
            return values.reshape(rows, cols // c0, c0).permute(1, 0, 2).contiguous().reshape(rows, cols)
        return values

    def golden(tensors):
        lhs, rhs = tensors["a"], tensors["b"]
        product = (lhs.int() @ rhs.int()) if integer else (lhs.float() @ rhs.float())
        if partial_source:
            lane0, lane1 = product[:16, :32].half(), (product[:16, :32] * 0.5).half()
        elif split:
            lane0, lane1 = (value.clone() for value in product.chunk(2, dim=split - 1))
            if write_window:
                patch0, patch1 = product[:16, :32].chunk(2, dim=split - 1)
                lane0[rows // 2 :, cols // 2 :] = patch0
                lane1[rows // 2 :, cols // 2 :] = patch1
        elif integer:
            lane0 = lane1 = product
        else:
            lane0, lane1 = (2 * product).half(), product.half()
            if layout == "nz":
                lane0[16:, 32:] = product[:16, :32]

        return torch.cat((packed(lane0), packed(lane1)))

    return st.case(
        main,
        inputs=build_inputs,
        name=f"direct_{layout}_split{split}_f{fractal}_partial{int(partial_source)}_{transfer}_i{int(integer)}",
        golden=golden,
        atol=0,
        rtol=0,
    )


@pytest.mark.platforms("a5", reason="Reads the physical UB of each A5 AIV after a peer FIXPIPE write")
@st.cases(
    *[_layout_writeback(layout) for layout in ("nd", "dn", "nz")],
    *[_layout_writeback(layout, partial_source=True) for layout in ("nd", "dn")],
    *[
        _layout_writeback("nd", split, transfer=op)
        for split in (1, 2)
        for op in ("whole", "source", "destination")
    ],
    *[
        _layout_writeback("nz", split, fractal=1024, transfer="destination", integer=integer)
        for split in (1, 2)
        for integer in (False, True)
    ],
    _layout_writeback("nz", fractal=1024, integer=True),
)
def test_direct_writeback_layout(case_run):
    case_run.assert_passed()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", *sys.argv[1:]]))
