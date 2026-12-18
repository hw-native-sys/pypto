# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Runtime tests for slot selection within one declared allocation.

The three-slot case checks Buffer and Tile execution against the same golden.
Two constant slots are live together before the loop reuses their storage.
The ping-pong cases below exercise the Tile path with two live indices per iteration.

``pl.MemRef("name", slots=2)`` reserves two equally-sized slots of one
allocation and ``[i % 2]`` picks one per iteration. The index is an ordinary
index expression, so the address is computed per iteration -- PTOAS takes
``alloc_tile addr`` by value, so that is a legal target::

    %0 = arith.remsi %i, %c2            // i % 2
    %1 = arith.muli  %0, %c16384        // * slot size
    %2 = arith.addi  %c16384, %1        // + allocation base
    %lo = pto.alloc_tile addr = ...

Both ping-pong kernels hold the two slots **co-live**. Each iteration writes ``[i % 2]`` and
``[(i + 1) % 2]`` and only then consumes them. That is what makes the golden
comparison a check of the addressing rather than a smoke test -- if the two slot
addresses collapsed onto one (an index folded to a constant, a dropped dynamic
offset, a slot sized to the whole allocation so the two ranges overlap), the
second write would clobber the first and the result would be visibly wrong. A
unit test can assert the offset expression survives the pipeline; only the
device shows the address it computes is the right one.

Two cases, one per memory class, because the address reaches a different ISA
operand in each: ``pl.Mem.Acc`` (L0C, matmul output) and ``pl.Mem.Vec`` (UB).

Note the inline ``pl.MemRef("name", slots=2)`` spelling rather than a Python
variable bound to a declaration. Both are valid, but ``@pl.jit`` re-parses a
generated source in a fresh module namespace, so a declaration held in a Python
variable is not in scope there; the named form is self-contained (it is also the
form the IR printer emits).
"""

import pytest

torch = pytest.importorskip("torch")

import pypto.language as pl  # noqa: E402
from harness import st  # noqa: E402
from pypto import ir, passes  # noqa: E402

# Acc case: [M, K] @ [K, N] in NT column tiles. One fp32 slot is M * TN * 4 = 16 KB,
# so the pair fits L0C with room to spare.
M, K, N = 64, 64, 256
TN = 64
NT = N // TN

# Vec case: [TR, TC] row tiles of fp32 -- 16 KB per slot.
TR, TC = 64, 64


@pl.jit
def matmul_slot_pingpong(
    a: pl.Tensor[[M, K], pl.FP32],
    a2: pl.Tensor[[M, K], pl.FP32],
    b: pl.Tensor[[K, N], pl.FP32],
    out1: pl.Out[pl.Tensor[[M, N], pl.FP32]],
    out2: pl.Out[pl.Tensor[[M, N], pl.FP32]],
) -> None:
    """Two matmuls per iteration into the two L0C slots, co-live until drained."""
    for _ in pl.spmd(1, name_hint="memref_slots_acc"):
        la: pl.Tile[[M, K], pl.FP32, pl.Mem.Mat] = pl.load(a, [0, 0], [M, K], target_memory=pl.Mem.Mat)
        la2: pl.Tile[[M, K], pl.FP32, pl.Mem.Mat] = pl.load(a2, [0, 0], [M, K], target_memory=pl.Mem.Mat)
        for i in pl.range(NT):
            lb: pl.Tile[[K, TN], pl.FP32, pl.Mem.Mat] = pl.load(
                b, [0, i * TN], [K, TN], target_memory=pl.Mem.Mat
            )
            # The slot rotates with `i`, so neither address is a constant.
            cur: pl.Tile[[M, TN], pl.FP32, pl.MemRef("l0c", slots=2)[i % 2], pl.Mem.Acc] = pl.tile.matmul(
                la, lb
            )
            other: pl.Tile[[M, TN], pl.FP32, pl.MemRef("l0c", slots=2)[(i + 1) % 2], pl.Mem.Acc] = (
                pl.tile.matmul(la2, lb)
            )
            # Both accumulators are still live here -- collapse the two addresses
            # and one result overwrites the other.
            pl.store(cur, [0, i * TN], out1)
            pl.store(other, [0, i * TN], out2)


@pl.jit
def vector_slot_pingpong(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor], trips: pl.constexpr):
    """Two UB slots co-live per iteration, summed -- `a + b`, which `b + b` cannot fake."""
    for _ in pl.spmd(1, name_hint="memref_slots_vec"):
        for i in pl.range(trips):
            lo: pl.Tile[[TR, TC], pl.FP32, pl.MemRef("ub", slots=2)[i % 2], pl.Mem.Vec] = pl.load(
                a, [i * TR, 0], [TR, TC], target_memory=pl.Mem.Vec
            )
            hi: pl.Tile[[TR, TC], pl.FP32, pl.MemRef("ub", slots=2)[(i + 1) % 2], pl.Mem.Vec] = pl.load(
                b, [i * TR, 0], [TR, TC], target_memory=pl.Mem.Vec
            )
            # If both slots resolved to one address, `lo` is gone by now.
            s: pl.Tile[[TR, TC], pl.FP32, pl.Mem.Vec] = pl.add(lo, hi)
            pl.store(s, [i * TR, 0], out)


def _make_acc_pingpong_inputs() -> dict[str, torch.Tensor]:
    # Draw `a`, `a2`, `b` sequentially from one seed-0 generator so slot 0 and slot 1 see distinct operands.
    gen = torch.Generator().manual_seed(0)
    return {
        "a": torch.randn(M, K, dtype=torch.float32, generator=gen),
        "a2": torch.randn(M, K, dtype=torch.float32, generator=gen),
        "b": torch.randn(K, N, dtype=torch.float32, generator=gen),
        "out1": torch.zeros((M, N), dtype=torch.float32),
        "out2": torch.zeros((M, N), dtype=torch.float32),
    }


def _acc_pingpong_case():
    """L0C ping-pong: each slot keeps its own matmul, so the two outputs differ.

    The golden returns a dict because the kernel has two outputs, each with its
    own reference — the whole point of the test is that ``out2`` is ``a2 @ b``
    and not a second copy of ``a @ b``.
    """
    return st.case(
        matmul_slot_pingpong,
        inputs=_make_acc_pingpong_inputs,
        name="matmul_acc_slot_pingpong",
        golden=lambda tensors: {"out1": tensors["a"] @ tensors["b"], "out2": tensors["a2"] @ tensors["b"]},
        rtol=1e-3,
        atol=1e-3,
    )


def _vec_pingpong_case(trips=NT):
    """UB ping-pong: the sum is ``a + b``, not ``b + b``."""
    rows = TR * trips
    return st.case(
        vector_slot_pingpong,
        inputs={
            "a": st.randn((rows, TC), torch.float32, seed=0),
            "b": st.randn((rows, TC), torch.float32, seed=1),
            "out": st.zeros((rows, TC), torch.float32),
            "trips": trips,
        },
        name="vector_slot_pingpong" if trips == NT else "vector_slot_pingpong_odd",
        golden=lambda tensors: tensors["a"] + tensors["b"],
        rtol=1e-3,
        atol=1e-3,
    )


@pytest.mark.platforms("a2a3", "a2a3sim", "a5")
@st.cases(_acc_pingpong_case(), _vec_pingpong_case(), _vec_pingpong_case(3))
def test_slots_rotate_at_runtime(case_run):
    """Runtime-indexed slots of one declared allocation, on device."""
    case_run.assert_passed()


@pl.jit
def rotating_slots(x: pl.Tensor[[10, 64], pl.FP32], out: pl.InOut[pl.Tensor[[10, 64], pl.FP32]]):
    with pl.at(level=pl.Level.CORE_GROUP):
        first: pl.Tile[[1, 64], pl.FP32, pl.MemRef("ring", slots=3)[0], pl.Mem.Vec] = pl.load(
            x, [0, 0], [1, 64]
        )
        second: pl.Tile[[1, 64], pl.FP32, pl.MemRef("ring", slots=3)[1], pl.Mem.Vec] = pl.load(
            x, [1, 0], [1, 64]
        )
        pl.store(pl.sub(first, second), [0, 0], out)
        for i in pl.range(2, 9):
            tile: pl.Tile[[1, 64], pl.FP32, pl.MemRef("ring", slots=3)[i % 3], pl.Mem.Vec] = pl.load(
                x, [i, 0], [1, 64]
            )
            pl.store(pl.add(tile, 0.25), [i, 0], out)
    return out


def _rotating_golden(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    x = tensors["x"]
    expected = tensors["out"].clone()
    expected[0] = x[0] - x[1]
    expected[2:9] = x[2:9] + 0.25
    return expected


def _rotating_case(planner: passes.MemoryPlanner, enabled: bool):
    mode = "default" if enabled else "tile"
    name = f"rotating_slots_{planner.name.lower()}_{mode}"
    case = st.case(
        rotating_slots,
        inputs={
            "x": st.arange(10 * 64, dtype=pl.FP32, shape=(10, 64)),
            "out": st.full((10, 64), -777.0, pl.FP32),
        },
        name=name,
        golden=_rotating_golden,
        rtol=0,
        atol=0,
    )
    options = {} if enabled else {"enable_buffer_ir": False}
    return pytest.param(
        planner, enabled, case, id=name, marks=pytest.mark.compile(memory_planner=planner, **options)
    )


def _slot_indices(body: ir.Stmt, group: ir.Var) -> list[ir.Expr]:
    indices = []
    for stmt in ir.flatten_to_stmts(body):
        if not isinstance(stmt, ir.AssignStmt) or not isinstance(stmt.value, ir.Call):
            continue
        if stmt.value.op.name == ir.get_op("buffer.slot").name:
            base, index = stmt.value.args
            assert base.same_as(group)
            indices.append(index)
    assert indices
    return indices


@pytest.mark.platforms("a2a3", "a2a3sim")
@pytest.mark.parametrize(
    "planner, enabled, _st_case",
    [
        _rotating_case(planner, enabled)
        for planner in (passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP, passes.MemoryPlanner.PTOAS)
        for enabled in (True, False)
    ],
)
def test_rotating_slot_parity(case_run: st.CaseRun, planner: passes.MemoryPlanner, enabled: bool) -> None:
    """Keep both initial values distinct and leave rows 1 and 9 untouched across two wraps."""
    case_run.assert_passed()
    assert case_run.case.get_memory_planner() == planner
    assert case_run.case.get_enable_buffer_ir() == enabled
    work_dir = case_run.work_dir
    receipt = work_dir / "buffer_ir.msgpack"
    if not enabled:
        assert not receipt.exists()
        return
    program = ir.deserialize(receipt.read_bytes())
    assert isinstance(program, ir.Program)
    (kernel,) = [f for f in program.functions.values() if ir.is_incore_type(f.func_type)]
    assert kernel.ir_stage == ir.FunctionIRStage.Buffer

    # A fixed slot inside the loop can still give the right numbers. Check the actual selection.
    (group,) = [v for v in ir.collect_def_vars(kernel.body) if isinstance(v.type, ir.MultiBufferType)]
    initial = set()
    for index in _slot_indices(kernel.body, group):
        assert isinstance(index, ir.ConstInt)
        initial.add(index.value)
    assert initial == {0, 1}
    (loop,) = [stmt for stmt in ir.flatten_to_stmts(kernel.body) if isinstance(stmt, ir.ForStmt)]
    for index in _slot_indices(loop.body.stmts, group):
        assert isinstance(index, ir.FloorMod) and index.left.same_as(loop.loop_var)
        assert isinstance(index.right, ir.ConstInt) and index.right.value == 3

    # Codegen-only runs without PTOAS leave the source under kernels/.
    (source,) = list((work_dir / "ptoas").glob("*.pto")) or (work_dir / "kernels").rglob("*.pto")
    native = source.read_text()
    (region,) = (line for line in native.splitlines() if " = pto.alloc_multi_tile" in line)
    assert "count=3>" in region
    assert (" addr = " in region) == (planner != passes.MemoryPlanner.PTOAS)
    before_loop, _, loop_body = native.partition("scf.for")
    assert "pto.multi_tile_get" in before_loop
    assert "pto.multi_tile_get" in loop_body


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
