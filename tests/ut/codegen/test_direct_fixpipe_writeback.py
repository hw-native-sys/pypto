# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import subprocess
import sys
from pathlib import Path
from textwrap import indent

import numpy as np
import pypto
import pypto.language as pl
import pytest
import torch
from pypto import backend, codegen, ir
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.language.diagnostics import InvalidOperationError
from pypto.pypto_core import passes

if __name__ == "__main__":
    # Running the file directly puts only its own directory on the import path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tests.benchmarks import a5_fixpipe_store_cast as probe
from tests.benchmarks import a5_fixpipe_valid_rows as masked


@pytest.fixture(autouse=True)
def a5_backend():
    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend950)
    yield
    backend.reset_for_testing()


def lower(program):
    return PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)


def generated_mlir(program, *, planner=passes.MemoryPlanner.PYPTO):
    with passes.PassContext([], memory_planner=planner):
        lowered = lower(program)
    generated = codegen.PTOCodegen().generate(lowered, emit_tile_addr=planner != passes.MemoryPlanner.PTOAS)
    return generated if isinstance(generated, str) else "\n".join(generated.values())


def compile_native(tmp_path, mlir, *, output_name="writeback.cpp", planner=passes.MemoryPlanner.PYPTO):
    ptoas = find_ptoas_binary()
    if ptoas is None:
        pytest.skip("PTOAS is unavailable")
    pto = tmp_path / "writeback.pto"
    output = tmp_path / output_name
    pto.write_text(mlir)
    level = "level2" if planner == passes.MemoryPlanner.PTOAS else "level3"
    subprocess.run(
        [str(ptoas), "--pto-arch=a5", f"--pto-level={level}", str(pto), "-o", str(output)],
        check=True,
        timeout=60,
        capture_output=True,
        text=True,
    )
    return output


@pytest.mark.parametrize("arm", probe.ARMS)
@pytest.mark.parametrize("output_dtype", ["bf16", "fp16"])
def test_two_window_store_cast_routes(tmp_path, arm, output_dtype):
    with passes.PassContext([], enable_fixpipe_store_cast=arm == "fold"):
        ir.compile(
            probe.program(arm, output_dtype),
            output_dir=str(tmp_path),
            backend_type=backend.BackendType.Ascend950,
            skip_ptoas=True,
            dump_passes=False,
        )
    (pto,) = (tmp_path / "kernels").rglob("windows.pto")
    text = pto.read_text()
    stores = [line for line in text.splitlines() if "pto.tstore " in line]
    assert len(stores) == 2
    destination = "f32" if arm == "fp32" else {"fp16": "f16", "bf16": "bf16"}[output_dtype]
    for store in stores:
        source, output = store.split("outs(")
        assert (f"loc=vec, dtype={destination}" if arm == "vector" else "loc=acc, dtype=f32") in source
        assert f"16x32x{destination}" in output
    count = 2 if arm == "vector" else 0
    assert text.count("pto.tpush_to_aiv(") == text.count("pto.tcvt ") == count
    assert text.count("round_mode RINT") == text.count("saturation_mode OFF") == count


@pytest.mark.parametrize("mislabeled", ["product.pt", "vector-0.pt"])
def test_valid_rows_rejects_wrong_saved_dtype(tmp_path, mislabeled):
    case_dir = tmp_path / "bf16"
    case_dir.mkdir()
    # BF16 and FP16 share a word size, so comparing raw bits alone can pass.
    for name, shape in [("product.pt", (64, 128)), ("vector-0.pt", (96, 160))]:
        tensor = torch.full(shape, -4096.0, dtype=torch.float16)
        torch.save(tensor.view(torch.bfloat16) if name == mislabeled else tensor, case_dir / name)
    with pytest.raises(ValueError, match=rf"{mislabeled} has dtype torch.bfloat16, expected torch.float16"):
        masked.check(tmp_path, "bf16", "fp16")


@pytest.mark.parametrize("case", masked.CASES)
@pytest.mark.parametrize("arm", masked.ARMS)
@pytest.mark.parametrize("output_dtype", ["bf16", "fp16"])
def test_valid_rows_apply_to_stored_tile(tmp_path, case, arm, output_dtype):
    with passes.PassContext([], enable_fixpipe_store_cast=arm == "fold"):
        ir.compile(
            masked.program(case, output_dtype),
            output_dir=str(tmp_path),
            backend_type=backend.BackendType.Ascend950,
            skip_ptoas=True,
            dump_passes=False,
        )
    (pto,) = (tmp_path / "kernels").rglob("valid_rows.pto")
    text = pto.read_text()
    masked.check_writeback(text, arm, output_dtype)
    for space in ("left", "acc"):
        (alloc,) = (
            line for line in text.splitlines() if "pto.alloc_tile " in line and f"loc={space}," in line
        )
        assert ("compact=1" in alloc) == (case == "compact")


@pytest.mark.parametrize("direction", ["Out", "InOut"])
def test_overlapping_parameters_keep_both_writes_on_vector(tmp_path, direction):
    # Callers can bind both formals to the same GM allocation. The second
    # write must stay after the first even though only its rounding matches.
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def ordered(self, a: pl.Tensor[[32, 64], pl.BF16], b: pl.Tensor[[64, 64], pl.BF16],
                x: pl.{direction}[pl.Tensor[[32, 64], pl.BF16]],
                y: pl.Out[pl.Tensor[[32, 64], pl.BF16]]):
        lhs = pl.tile.load(a, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        rhs = pl.tile.load(b, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        product = pl.tile.matmul(lhs, rhs)
        first = pl.tile.cast(product, target_type=pl.BF16, mode="floor")
        written_x = pl.tile.store(first, [0, 0], x)
        last = pl.tile.cast(product, target_type=pl.BF16, mode="rint")
        written_y = pl.tile.store(last, [0, 0], y)
""")
    with passes.PassContext([], enable_fixpipe_store_cast=True):
        ir.compile(
            program,
            output_dir=str(tmp_path),
            backend_type=backend.BackendType.Ascend950,
            skip_ptoas=True,
            dump_passes=False,
        )
    (pto,) = (tmp_path / "kernels").rglob("ordered.pto")
    stores = [line for line in pto.read_text().splitlines() if "pto.tstore " in line]
    assert len(stores) == 2
    assert all("loc=vec" in line for line in stores)


def test_store_cast_keeps_vector_when_store_result_is_read(tmp_path):
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def readback(
            self,
            a: pl.Tensor[[32, 64], pl.BF16],
            b: pl.Tensor[[64, 64], pl.BF16],
            y: pl.Out[pl.Tensor[[32, 64], pl.BF16]],
            z: pl.Out[pl.Tensor[[32, 64], pl.BF16]],
        ):
            lhs = pl.tile.load(a, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
            rhs = pl.tile.load(b, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
            product = pl.tile.matmul(lhs, rhs)
            value = pl.tile.cast(product, target_type=pl.BF16, mode="rint")
            written = pl.tile.store(value, [0, 0], y)
            data = pl.tile.load(written, [0, 0], [32, 64], target_memory=pl.Mem.Vec)
            doubled = pl.tile.add(data, data)
            _ = pl.tile.store(doubled, [0, 0], z)

    with passes.PassContext([], enable_fixpipe_store_cast=True):
        ir.compile(
            Program,
            output_dir=str(tmp_path),
            backend_type=backend.BackendType.Ascend950,
            skip_ptoas=True,
            dump_passes=False,
        )
    (pto,) = (tmp_path / "kernels").rglob("readback.pto")
    assert "pto.tcvt " in pto.read_text()


@pytest.mark.parametrize(
    ("index_source", "setup", "source", "offset"),
    [
        ("vec", "", "value", "row"),
        ("acc", "", "value", "row"),
        ("vec", "position = row * 2", "value", "position"),
        ("vec", "valid = pl.tile.set_validshape(value, count, 64)", "valid", "0"),
    ],
)
def test_store_cast_keeps_vector_for_vector_scalar_inputs(tmp_path, index_source, setup, source, offset):
    # A tile.read on an Acc result becomes a Vector read during memory inference.
    index_args = "idx: pl.Tensor[[1, 16], pl.INT32]"
    indices = "indices = pl.tile.load(idx, [0, 0], [1, 16], target_memory=pl.Mem.Vec)"
    if index_source == "acc":
        index_args = "qx: pl.Tensor[[32, 64], pl.INT8], qy: pl.Tensor[[64, 64], pl.INT8]"
        indices = """left = pl.tile.load(qx, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        right = pl.tile.load(qy, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        indices = pl.tile.matmul(left, right)"""
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def position_store(self, a: pl.Tensor[[32, 64], pl.BF16], b: pl.Tensor[[64, 64], pl.BF16],
                       {index_args}, y: pl.Out[pl.Tensor[[64, 64], pl.BF16]]
                       ) -> pl.Tensor[[64, 64], pl.BF16]:
        lhs = pl.tile.load(a, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        rhs = pl.tile.load(b, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(lhs, rhs)
        {indices}
        row = pl.tile.read(indices, [0, 0])
        count = pl.cast(row, pl.INDEX)
        value = pl.tile.cast(acc, target_type=pl.BF16, mode="rint")
        {setup}
        result = pl.tile.store({source}, [{offset}, 0], y)
        return result
""")
    with passes.PassContext([], enable_fixpipe_store_cast=True):
        ir.compile(
            program,
            output_dir=str(tmp_path),
            strategy=OptimizationStrategy.Default,
            backend_type=backend.BackendType.Ascend950,
            skip_ptoas=True,
            dump_passes=False,
        )
    (pto,) = (tmp_path / "kernels").rglob("position_store.pto")
    assert "pto.tcvt " in pto.read_text()


@pytest.mark.parametrize("output_dtype", ["bf16", "fp16"])
def test_store_cast_reference_and_negative_controls(tmp_path, output_dtype):
    probe.freeze(tmp_path, output_dtype)
    with np.load(tmp_path / "fixture.npz") as data:
        ideal, expected = data["ideal"], data["expected"]
    if output_dtype == "fp16":
        assert ideal[0, :6].tolist() == [
            0x3F800FFF,
            0x3F801000,
            0x3F801001,
            0x3F802FFF,
            0x3F803000,
            0x3F803001,
        ]
        assert expected[0, :6].tolist() == [0x3C00, 0x3C00, 0x3C01, 0x3C01, 0x3C02, 0x3C02]
        assert expected[0, 6:11].tolist() == [0x7BFF, 0x7BFF, 0x7C00, 0x7C00, 0x7C00]
        assert expected[0, 11:18].tolist() == [0, 0, 0, 1, 1, 0x03FF, 0x0400]
    else:
        assert ideal[0, :6].tolist() == [
            0x3F807FFF,
            0x3F808000,
            0x3F808001,
            0x3F817FFF,
            0x3F818000,
            0x3F818001,
        ]
        assert expected[0, :6].tolist() == [0x3F80, 0x3F80, 0x3F81, 0x3F81, 0x3F82, 0x3F82]
        assert expected[0, 7:11].tolist() == [0x7F7F, 0x7F80, 0x7F80, 0x7F80]
        assert expected[0, 11:16].tolist() == [0, 0, 0, 1, 0x80]
    assert expected[0, 32:51].tolist() == (expected[0, :19] | 0x8000).tolist()
    for arm in probe.ARMS:
        outputs = probe.initial(arm)
        outputs[:, probe.GUARD : -probe.GUARD] = np.split(ideal if arm == "fp32" else expected, 2, axis=1)
        np.save(tmp_path / f"{arm}.npy", outputs)
    probe.check(tmp_path, output_dtype)

    # Keep the guards in place to prove that payload comparison catches a window swap.
    path = tmp_path / "store.npy"
    original = np.load(path)
    for fault in ("swap", "guard", "last_row"):
        corrupt = original.copy()
        if fault == "swap":
            corrupt[:, probe.GUARD : -probe.GUARD] = original[::-1, probe.GUARD : -probe.GUARD]
        elif fault == "guard":
            corrupt[1, -1, 0] ^= 1
        else:
            corrupt[0, -probe.GUARD - 1, 0] ^= 1
        np.save(path, corrupt)
        with pytest.raises(AssertionError):
            probe.check(tmp_path, output_dtype)

    # A shared error can satisfy route equality and the captured FP32 oracle.
    np.save(path, original)
    for arm in probe.ARMS:
        path = tmp_path / f"{arm}.npy"
        corrupt = np.load(path)
        corrupt[0, probe.GUARD, 11] = 0x3F800000 if arm == "fp32" else 0x3F80
        np.save(path, corrupt)
    with pytest.raises(AssertionError):
        probe.check(tmp_path, output_dtype)


def test_direct_pv_writeback(tmp_path):
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.AIC)
        def kernel(
            self,
            p: pl.Tensor[[64, 128], pl.BF16],
            v: pl.Tensor[[128, 64], pl.BF16],
            row: pl.Scalar[pl.INDEX],
            group: pl.Scalar[pl.INDEX],
        ):
            a = pl.tile.load(p, [0, 0], [64, 128], target_memory=pl.Mem.Mat)
            b = pl.tile.load(v, [0, 0], [128, 64], target_memory=pl.Mem.Mat)
            acc = pl.tile.matmul(a, b)
            # The two AIVs each receive 32 rows at local offset 0 or 32, in
            # one 256-column channel. A compact 64-column scratch is not an equivalent destination.
            pool: pl.Tile[[1, 61440], pl.FP32, pl.MemRef("ub"), pl.Mem.Vec] = pl.tile.create(
                [1, 61440], pl.FP32, target_memory=pl.Mem.Vec
            )
            flat = pl.tile.slice(pool, [1, 16384], [0, group * 16384])
            channel = pl.tile.reshape(flat, [64, 256])
            pl.tpush_to_aiv(acc, split=1, dst=channel, offset=[row, 64])
            pl.system.set_intra_block(12, pipe=pl.PipeType.FIX)

    mlir = generated_mlir(Program)
    insert = next(line for line in mlir.splitlines() if "pto.tinsert " in line)
    assert "rows=64, cols=64" in insert and "rows=64, cols=256" in insert
    assert "#pto.acc_to_vec_mode<dual_mode_split_m>" in insert
    assert "pto.tpush" not in mlir
    # The placement is explicitly controlled by the caller (row 0 or 32
    # in the reference). Do not insert a scalar offset clamp.
    assert "arith.maxsi" not in mlir
    cpp = compile_native(tmp_path, mlir).read_text()
    assert "TINSERT<" in cpp and "AccToVecMode::DualModeSplitM" in cpp


def qk_program(writeback_phase, producer_phase):
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.AIC)
        def kernel(self, x: pl.Tensor[[64, 64], pl.BF16], y: pl.Tensor[[64, 128], pl.BF16]):
            a = pl.tile.load(x, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
            b = pl.tile.load(y, [0, 0], [64, 128], target_memory=pl.Mem.Mat)
            acc = pl.tile.matmul(a, b, acc_phase=pl.AccPhase.Partial)
            acc = pl.tile.matmul_acc(acc, a, b, acc_phase=producer_phase)
            pool: pl.Tile[[1, 61440], pl.FP32, pl.MemRef("ub"), pl.Mem.Vec] = pl.tile.create(
                [1, 61440], pl.FP32, target_memory=pl.Mem.Vec
            )
            flat = pl.tile.slice(pool, [1, 4096], [0, 32768])
            score = pl.tile.reshape(flat, [32, 128])
            pl.system.tpush_to_aiv(acc, split=1, dst=score, st_phase=writeback_phase)
            pl.system.set_intra_block(12, pipe=pl.PipeType.FIX)

    return Program


def test_direct_final_qk_writeback(tmp_path):
    mlir = generated_mlir(qk_program(pl.STPhase.Final, pl.AccPhase.Final))
    assert "#pto<acc_phase final>" in mlir
    move = next(line for line in mlir.splitlines() if "#pto<st_phase final>" in line)
    assert "pto.tmov " in move
    assert "rows=64, cols=128" in move and "rows=32, cols=128" in move
    assert "#pto.acc_to_vec_mode<dual_mode_split_m>" in move
    assert "pto.tinsert " not in mlir and "pto.tpush" not in mlir
    cpp = compile_native(tmp_path, mlir).read_text()
    assert "TMOV<STPhase::Final" in cpp and "AccToVecMode::DualModeSplitM" in cpp


@pytest.mark.parametrize("lane, final", [(0, False), (1, False), (1, True)])
def test_direct_bf16_writeback_to_selected_aiv(tmp_path, lane, final):
    phase = ", st_phase=pl.STPhase.Final" if final else ""
    matmul_phase = ", acc_phase=pl.AccPhase.Partial" if final else ""
    accumulate = "acc = pl.tile.matmul_acc(acc, lhs, rhs, acc_phase=pl.AccPhase.Final)" if final else ""
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIC)
    def kernel(self, x: pl.Tensor[[96, 64], pl.BF16], y: pl.Tensor[[64, 256], pl.BF16]):
        lhs = pl.tile.load(x, [0, 0], [96, 64], target_memory=pl.Mem.Mat)
        rhs = pl.tile.load(y, [0, 0], [64, 256], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(lhs, rhs{matmul_phase})
        {accumulate}
        mailbox = pl.tile.create([96, 256], pl.BF16, target_memory=pl.Mem.Vec)
        pl.tpush_to_aiv(acc, split=0, dst=mailbox, aiv_subblockid={lane}{phase})
""")
    printed = ir.python_print(program)
    assert f"aiv_subblockid={lane}" in printed
    ir.assert_structural_equal(program, pl.parse_program(printed))

    mlir = generated_mlir(program)
    transfers = [line for line in mlir.splitlines() if "accToVecMode" in line]
    assert len(transfers) == 1
    move = transfers[0]
    assert "pto.tmov " in move and f"#pto.acc_to_vec_mode<single_mode_vec{lane}>" in move
    assert "loc=acc, dtype=f32, rows=96, cols=256" in move
    assert "loc=vec, dtype=bf16, rows=96, cols=256" in move
    assert ("#pto<st_phase final>" in move) == final
    assert "pto.tpush" not in mlir and "pto.tinsert " not in mlir
    cpp = compile_native(tmp_path, mlir).read_text()
    assert f"AccToVecMode::SingleModeVec{lane}" in cpp
    assert "bfloat16_t" in cpp
    assert ("TMOV<STPhase::Final" in cpp) == final


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
@pytest.mark.parametrize(
    "pool_shape, slice_shape, offset, drop_dims, contiguous",
    [
        pytest.param([1, 16384], [1, 4096], [0, 4096], [], True, id="flat_pool"),
        pytest.param([4, 8192], [1, 4096], [2, 1024], [], True, id="row_window"),
        pytest.param([4, 8192], [1, 4096], [2, 1024], [0], True, id="rank_reduced_row"),
        pytest.param([4096, 16], [4096, 1], [0, 0], [1], False, id="rank_reduced_column"),
    ],
)
def test_direct_bf16_writeback_checks_reshaped_slice_pitch(
    tmp_path, planner, pool_shape, slice_shape, offset, drop_dims, contiguous
):
    annotation = (
        f': pl.Tile[{pool_shape}, pl.BF16, pl.MemRef("ub"), pl.Mem.Vec]'
        if planner == passes.MemoryPlanner.PYPTO
        else ""
    )
    drop = f", drop_dims={drop_dims}" if drop_dims else ""
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIC)
    def kernel(self, x: pl.Tensor[[32, 64], pl.BF16], y: pl.Tensor[[64, 128], pl.BF16]):
        lhs = pl.tile.load(x, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        rhs = pl.tile.load(y, [0, 0], [64, 128], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(lhs, rhs)
        pool{annotation} = pl.tile.create({pool_shape}, pl.BF16, target_memory=pl.Mem.Vec)
        window = pl.tile.slice(pool, {slice_shape}, {offset}{drop})
        mailbox = pl.tile.reshape(window, [32, 128])
        pl.tpush_to_aiv(acc, split=0, dst=mailbox, aiv_subblockid=0)
""")
    if not contiguous:
        with pytest.raises(ValueError, match="requires a contiguous destination"):
            generated_mlir(program, planner=planner)
        return
    mlir = generated_mlir(program, planner=planner)
    assert "pto.textract " not in mlir
    cpp = compile_native(tmp_path, mlir, planner=planner).read_text()
    assert "AccToVecMode::SingleModeVec0" in cpp


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
@pytest.mark.parametrize("cropped", [False, True], ids=["full_width_rows", "column_crop"])
@pytest.mark.parametrize("binding", ["", "_unused = "], ids=["statement", "assignment"])
@pytest.mark.parametrize(
    "columns, build_mailbox",
    [
        pytest.param(128, "mailbox = pl.tile.slice(parent, [32, 128], [32, 0])", id="slice"),
        pytest.param(128, "mailbox = pl.tile.slice(parent, [32, 128], [row, 0])", id="dynamic_row_slice"),
        pytest.param(
            256,
            "window = pl.tile.slice(parent, [16, 256], [0, 0])\nmailbox = pl.reshape(window, [32, 128])",
            id="reshape",
        ),
        pytest.param(
            128,
            "if choose_first:\n"
            "    mailbox = pl.tile.slice(parent, [32, 128], [0, 0])\n"
            "else:\n"
            "    mailbox = pl.tile.slice(parent, [32, 128], [32, 0])",
            id="if_result",
        ),
    ],
)
def test_direct_bf16_writeback_checks_mailbox_pitch(
    tmp_path, planner, cropped, binding, columns, build_mailbox
):
    parent_cols = columns * (2 if cropped else 1)
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIC)
    def kernel(self, x: pl.Tensor[[32, 64], pl.BF16], y: pl.Tensor[[64, 128], pl.BF16],
               choose_first: pl.Scalar[pl.BOOL], row: pl.Scalar[pl.INDEX]):
        lhs = pl.tile.load(x, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        rhs = pl.tile.load(y, [0, 0], [64, 128], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(lhs, rhs)
        parent = pl.tile.create([64, {parent_cols}], pl.BF16, target_memory=pl.Mem.Vec)
{indent(build_mailbox, "        ")}
        {binding}pl.tpush_to_aiv(acc, split=0, dst=mailbox, aiv_subblockid=0)
""")
    if cropped:
        with pytest.raises(ValueError, match="requires a contiguous destination"):
            generated_mlir(program, planner=planner)
    else:
        mlir = generated_mlir(program, planner=planner)
        assert "pto.textract " not in mlir
        cpp = compile_native(tmp_path, mlir, planner=planner).read_text()
        assert "AccToVecMode::SingleModeVec0" in cpp


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
@pytest.mark.parametrize(
    "parent_cols, build_mailbox",
    [
        pytest.param(128, "mailbox = pl.tile.slice(parent, [32, 128], [32, col])", id="slice"),
        pytest.param(
            128,
            "mailbox = pl.tile.slice(parent, [32, 128], [32, col], valid_shape=[32, 128])",
            id="explicit_valid_shape",
        ),
        pytest.param(
            128,
            "window = pl.tile.slice(parent, [32, 128], [32, col])\nmailbox = window",
            id="alias",
        ),
        pytest.param(
            256,
            "window = pl.tile.slice(parent, [16, 256], [0, col])\nmailbox = pl.reshape(window, [32, 128])",
            id="reshape",
        ),
        pytest.param(
            128,
            "if choose_first:\n"
            "    mailbox = pl.tile.slice(parent, [32, 128], [0, 0])\n"
            "else:\n"
            "    mailbox = pl.tile.slice(parent, [32, 128], [32, col])",
            id="if_result",
        ),
    ],
)
def test_direct_bf16_writeback_rejects_unproven_mailbox_alignment(planner, parent_cols, build_mailbox):
    # The runtime offset may be zero, but its alignment cannot be proved.
    # Extracting the window would make FixPipe write into a different allocation.
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIC)
    def kernel(self, x: pl.Tensor[[32, 64], pl.BF16], y: pl.Tensor[[64, 128], pl.BF16],
               col: pl.Scalar[pl.INDEX], choose_first: pl.Scalar[pl.BOOL]):
        lhs = pl.tile.load(x, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        rhs = pl.tile.load(y, [0, 0], [64, 128], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(lhs, rhs)
        parent = pl.tile.create([64, {parent_cols}], pl.BF16, target_memory=pl.Mem.Vec)
{indent(build_mailbox, "        ")}
        pl.tpush_to_aiv(acc, split=0, dst=mailbox, aiv_subblockid=0)
""")
    with pytest.raises(ValueError, match="tpush_to_aiv.*statically 32-byte aligned"):
        generated_mlir(program, planner=planner)


@pytest.mark.parametrize(
    "store_phase, producer_phase",
    [
        (pl.STPhase.Final, pl.AccPhase.Unspecified),
        (pl.STPhase.Unspecified, pl.AccPhase.Final),
    ],
)
def test_writeback_preserves_unit_flag_check(store_phase, producer_phase):
    with pytest.raises(pypto.Error, match="AccStorePhaseValid"):
        lower(qk_program(store_phase, producer_phase))


def remote_program(marked, read_target="score"):
    # No local tfill/tload: the fixed-address score region is initialized by
    # the peer AIC's FIXPIPE, after a manually managed cross-core event.
    return pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, out:pl.Out[pl.Tensor[[1,64],pl.FP32]]):
        ub:pl.Tile[[1,61440],pl.FP32,pl.MemRef("ub"),pl.Mem.Vec]=pl.tile.create([1,61440],pl.FP32,target_memory=pl.Mem.Vec)
        score:pl.Tile[[1,4096],pl.FP32,pl.Mem.Vec,pl.TileView(valid_shape=[1,4096],stride=[4096,1])]=pl.tile.slice(ub,[1,4096],[0,32768])
        dst:pl.Tile[[1,64],pl.FP32,pl.Mem.Vec,pl.TileView(valid_shape=[1,64],stride=[64,1])]=pl.tile.slice(ub,[1,64],[0,61376])
        neighbor:pl.Tile[[1,64],pl.FP32,pl.Mem.Vec,pl.TileView(valid_shape=[1,64],stride=[64,1])]=pl.tile.slice(ub,[1,64],[0,36864])
        pl.system.wait_intra_block(12,pipe=pl.PipeType.V)
        {"pl.tile.mark_remote_written(score)" if marked else ""}
        with pl.reg_scope():
            x=pl.reg.load({read_target},0,lanes=64)
            dst=pl.reg.store(dst,0,x)
        return pl.tile.store(dst,[0,0],out)
""")


def test_remote_initialized_by_peer(tmp_path):
    mlir = generated_mlir(remote_program(True))
    assert "pto.wait_intra_block" in mlir
    assert "mark_remote_written" not in mlir
    assert "pto.tload " not in mlir
    assert "pto.tfill " not in mlir
    # PTOAS's VF path emits an object rather than C++ source.
    assert compile_native(tmp_path, mlir, output_name="writeback.o").stat().st_size > 0


def test_unmarked_remote_load_still_rejected():
    with pytest.raises(ValueError, match="reg.load reads an uninitialized interval"):
        lower(remote_program(False))


def test_remote_annotation_does_not_initialize_neighbor():
    with pytest.raises(ValueError, match="reg.load reads an uninitialized interval"):
        lower(remote_program(True, "neighbor"))


def test_final_partial_writeback_rejected_at_type_deduction():
    with pytest.raises(InvalidOperationError, match="Phased writeback requires the complete destination"):
        pl.parse_program("""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIC)
    def kernel(self):
        acc = pl.tile.create([64,64],pl.FP32,target_memory=pl.Mem.Acc)
        channel = pl.tile.create([64,256],pl.FP32,target_memory=pl.Mem.Vec)
        pl.tile.tpush_to_aiv(acc,split=1,dst=channel,offset=[32,64],st_phase=pl.STPhase.Final)
""")


def test_unsupported_writeback_split_rejected():
    with pytest.raises(InvalidOperationError, match="requires split=0, 1 or 2"):
        pl.parse_program("""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIC)
    def kernel(self):
        acc = pl.tile.create([64,64],pl.FP32,target_memory=pl.Mem.Acc)
        channel = pl.tile.create([64,256],pl.FP32,target_memory=pl.Mem.Vec)
        pl.tile.tpush_to_aiv(acc,split=3,dst=channel)
""")


@pytest.mark.parametrize(
    "dtype, dst_shape, options, diagnostic",
    [
        ("BF16", "[64, 64]", "split=0", "requires aiv_subblockid 0 or 1"),
        ("BF16", "[64, 64]", "split=0, aiv_subblockid=2", "aiv_subblockid must be 0 or 1"),
        ("BF16", "[64, 64]", "split=0, aiv_subblockid=True", "compile-time Python int"),
        ("BF16", "[64, 64]", "split=0, aiv_subblockid=lane", "compile-time Python int"),
        ("INT8", "[64, 64]", "split=0, aiv_subblockid=0", "Unsupported unscaled"),
        ("BF16", "[32, 64]", "split=1", "requires equal source/destination dtype"),
        ("FP32", "[32, 64]", "split=1, aiv_subblockid=0", "aiv_subblockid requires split=0"),
        (
            "BF16",
            "[96, 64]",
            "split=0, aiv_subblockid=0, st_phase=pl.STPhase.Partial",
            "complete destination",
        ),
        ("BF16", "[96, 64]", "split=0, aiv_subblockid=1, offset=[33, 0]", "exceeds tile capacity"),
    ],
)
def test_invalid_direct_bf16_writeback(dtype, dst_shape, options, diagnostic):
    with pytest.raises(InvalidOperationError, match=diagnostic):
        pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIC)
    def kernel(self, lane: pl.Scalar[pl.INT64]):
        acc = pl.tile.create([64, 64], pl.FP32, target_memory=pl.Mem.Acc)
        mailbox = pl.tile.create({dst_shape}, pl.{dtype}, target_memory=pl.Mem.Vec)
        pl.tile.tpush_to_aiv(acc, dst=mailbox, {options})
""")


def test_public_tpush_roundtrips_direct_mode():
    program = qk_program(pl.STPhase.Final, pl.AccPhase.Final)
    printed = ir.python_print(program)
    # The internal direct operation is not a separately exposed DSL API.
    assert ".tpush_to_aiv(" in printed and "dst=" in printed
    assert "tpush_to_aiv_direct(" not in printed
    ir.assert_structural_equal(program, pl.parse_program(printed))


def test_legacy_fifo_push_keeps_one_operand_and_original_kwargs():
    span = ir.Span.unknown()
    acc = ir.Var("acc", ir.TileType([64, 64], pl.FP32, memory_space=pl.Mem.Acc), span)
    call = ir.op.tile.tpush_to_aiv(acc, split=1, id=3, lane_stride=32)
    assert call.op.name == ir.get_op("tile.tpush_to_aiv").name
    assert len(call.args) == 1
    assert call.kwargs == {"split": 1, "id": 3, "lane_stride": 32}


@pytest.mark.parametrize("kwargs", [{"id": 1}, {"lane_stride": 32}])
def test_direct_push_rejects_fifo_controls(kwargs):
    span = ir.Span.unknown()
    acc = ir.Var("acc", ir.TileType([64, 64], pl.FP32, memory_space=pl.Mem.Acc), span)
    dst = ir.Var("dst", ir.TileType([32, 64], pl.FP32, memory_space=pl.Mem.Vec), span)
    with pytest.raises(ValueError, match="cannot use FIFO id or lane_stride"):
        ir.op.tile.tpush_to_aiv(acc, split=1, dst=dst, **kwargs)


@pytest.mark.parametrize("kwargs", [{"offset": [0, 0]}, {"st_phase": pl.STPhase.Final}])
def test_fifo_push_rejects_direct_controls_without_dst(kwargs):
    span = ir.Span.unknown()
    acc = ir.Var("acc", ir.TileType([64, 64], pl.FP32, memory_space=pl.Mem.Acc), span)
    with pytest.raises(ValueError, match="require an explicit dst"):
        ir.op.tile.tpush_to_aiv(acc, split=1, **kwargs)


def _peer_quant_program(
    *, dst_shape, args, packed=False, final=False, src="INT32", dst="FP16", words=64, layout="nd"
):
    scale = (
        f"packed = pl.tile.move(pl.tile.load(w, [0, 0], [1, {words}], target_memory=pl.Mem.Mat), "
        "pl.Mem.Scaling)"
        if packed
        else ""
    )
    annotation = ""
    if layout != "nd":
        inner = "row_major" if layout == "nz" else "none_box"
        annotation = (
            f": pl.Tile[{dst_shape}, pl.{dst}, pl.Mem.Vec, "
            f"pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.{inner})]"
        )
    inp = "INT8" if src == "INT32" else "BF16"
    phase = ", acc_phase=pl.AccPhase.Partial" if final else ""
    accumulate = "acc = pl.tile.matmul_acc(acc, a, b, acc_phase=pl.AccPhase.Final)" if final else ""
    return pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIC)
    def kernel(self, x: pl.Tensor[[64, 64], pl.{inp}], w: pl.Tensor[[1, {words}], pl.INT64],
               factor: pl.Scalar[pl.FP32], raw: pl.Scalar[pl.UINT64]):
        a = pl.tile.load(x, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        b = pl.tile.load(x, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(a, b{phase})
        {accumulate}
        mailbox{annotation} = pl.tile.create({dst_shape}, pl.{dst}, target_memory=pl.Mem.Vec)
        {scale}
        pl.tpush_to_aiv(acc, dst=mailbox, {args})
""")


@pytest.mark.parametrize("mode", ["whole", "source", "destination"])
@pytest.mark.parametrize("packed", [False, True], ids=["scalar", "packed"])
def test_single_lane_fixpipe_epilogue(tmp_path, mode, packed):
    shape, options, instruction = {
        "whole": ([64, 64], ", st_phase=pl.STPhase.Final", "TMOV"),
        "source": ([32, 32], ", src_offset=[16, 16]", "TEXTRACT"),
        "destination": ([96, 128], ", offset=[16, 32]", "TINSERT"),
    }[mode]
    value = "packed" if packed else "0.5"
    args = f"split=0, aiv_subblockid=1, pre_quant={value}, pre_relu=True{options}"
    program = _peer_quant_program(dst_shape=shape, args=args, packed=packed, final=mode == "whole")
    ir.assert_structural_equal(program, pl.parse_program(ir.python_print(program)))
    mlir = generated_mlir(program)
    (transfer,) = (line for line in mlir.splitlines() if "single_mode_vec1" in line)
    assert f"pto.{instruction.lower()}" in transfer
    assert "normal_relu" in transfer
    assert ("st_phase final" in transfer) == (mode == "whole")
    assert ("loc=scaling" in transfer) == packed
    cpp = compile_native(tmp_path, mlir).read_text()
    (native,) = (line for line in cpp.splitlines() if "AccToVecMode::SingleModeVec1" in line)
    assert f"{instruction}<" in native and ("TileType::Scaling" in native) == packed


@pytest.mark.parametrize(
    ("control", "shape", "window", "instruction"),
    [
        ("factor", [64, 64], "", "tmov"),
        ("raw", [32, 32], ", src_offset=[0, 32]", "textract"),
        ("factor", [96, 128], ", offset=[16, 32]", "tinsert"),
    ],
)
def test_peer_runtime_coefficient_and_raw_word(tmp_path, control, shape, window, instruction):
    args = f"split=0, aiv_subblockid=1, pre_quant={control}{window}"
    program = _peer_quant_program(dst_shape=shape, args=args, dst="INT8")
    ir.assert_structural_equal(program, pl.parse_program(ir.python_print(program)))
    mlir = generated_mlir(program)
    (transfer,) = (line for line in mlir.splitlines() if "single_mode_vec1" in line)
    assert f"pto.{instruction}" in transfer
    # FP32 coefficients include the signed-byte mode bit. Raw words already carry it.
    assert ("arith.bitcast" in mlir and "arith.ori" in mlir) == (control == "factor")
    assert "AccToVecMode::SingleModeVec1" in compile_native(tmp_path, mlir).read_text()


@pytest.mark.parametrize("dtype", ["INT64", "UINT64"])
def test_peer_preserves_typed_constant_control_word(tmp_path, dtype):
    word = 0x3F000000  # Binary32 encoding of 0.5
    args = f"split=0, aiv_subblockid=0, pre_quant=pl.const({word}, pl.{dtype})"
    program = _peer_quant_program(dst_shape=[64, 64], args=args)
    ir.assert_structural_equal(program, pl.parse_program(ir.python_print(program)))
    mlir = generated_mlir(program)
    assert f"arith.constant {word} : " in mlir
    cpp = compile_native(tmp_path, mlir).read_text()
    assert "AccToVecMode::SingleModeVec0" in cpp and str(word) in cpp


@pytest.mark.parametrize(("src", "dst", "window"), [("FP32", "FP16", True), ("INT32", "INT32", False)])
def test_single_lane_relu_without_scale(tmp_path, src, dst, window):
    args = "split=0, aiv_subblockid=0, pre_relu=True"
    if window:
        args += ", src_offset=[16, 32]"
    program = _peer_quant_program(dst_shape=[32, 32] if window else [64, 64], args=args, src=src, dst=dst)
    mlir = generated_mlir(program)
    cpp = compile_native(tmp_path, mlir).read_text()
    assert "ReluPreMode::NormalRelu" in cpp and "AccToVecMode::SingleModeVec0" in cpp


@pytest.mark.parametrize(
    ("width", "dtype", "literal", "expected"),
    [
        (64, "INT8", "0.5", (1 << 46) | 0x3F000000),
        (32, "UINT8", "-0.0", 0x80000000),
        (64, "FP16", 'pl._dump.float64("7ff0000000000000")', 0x7F800000),
        (32, "INT8", 'pl._dump.float64("7ff8000000000000")', (1 << 46) | 0x7FC00000),
    ],
    ids=["signed-byte", "window-negative-zero", "infinity", "window-nan"],
)
def test_folded_peer_scale_preserves_operand_on_roundtrip(width, dtype, literal, expected):
    source_offset = "" if width == 64 else ", src_offset=[0, 32]"
    program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIC)
    def kernel(self, acc: pl.Tile[[64, 64], pl.INT32, pl.Mem.Acc],
               dst: pl.Tile[[64, {width}], pl.{dtype}, pl.Mem.Vec]):
        factor: pl.Scalar[pl.FP32] = pl.const({literal}, pl.FP32)
        pl.tpush_to_aiv(acc, split=0, dst=dst, aiv_subblockid=0, pre_quant=factor{source_offset})
""")
    folded = passes.simplify()(program)
    printed = ir.python_print(folded)
    assert "pl._dump.call(" in printed
    restored = pl.parse_program(printed)
    ir.assert_structural_equal(folded, restored)
    assert ir.python_print(restored) == printed
    mlir = generated_mlir(folded)
    assert f"arith.constant {expected} : i64" in mlir
    assert "arith.bitcast" not in mlir


@pytest.mark.parametrize("extract", [False, True], ids=["destination", "source"])
@pytest.mark.parametrize(
    ("column", "valid"),
    [("65536", False), ("origin", False), ("65504", True), ("(origin % 1024) * 32", True)],
)
def test_peer_window_offset_fits_isa_uint16(extract, column, valid):
    large, small = [16, 65568], [16, 32]
    acc, mailbox = (large, small) if extract else (small, large)
    kw = "src_offset" if extract else "offset"
    program = f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIC)
    def kernel(self, acc: pl.Tile[{acc}, pl.INT32, pl.Mem.Acc],
               dst: pl.Tile[{mailbox}, pl.INT8, pl.Mem.Vec], origin: pl.Scalar[pl.INDEX]):
        pl.tpush_to_aiv(acc, split=0, dst=dst, aiv_subblockid=0, pre_quant=0.5, {kw}=[0, {column}])
"""
    if valid:
        pl.parse_program(program)
    else:
        with pytest.raises(InvalidOperationError, match="uint16"):
            pl.parse_program(program)


@pytest.mark.parametrize("control", ["factor", "packed"])
def test_hif8_peer_extract_preserves_scale(control):
    program = _peer_quant_program(
        dst_shape=[64, 32],
        args=f"split=0, aiv_subblockid=1, src_offset=[0, 16], pre_quant={control}",
        src="FP32",
        dst="HF8",
        packed=control == "packed",
    )
    mlir = generated_mlir(program)
    extract = next(line for line in mlir.splitlines() if "pto.textract ins(" in line)
    assert "loc=acc, dtype=f32" in extract
    assert "loc=vec, dtype=!pto.hif8" in extract
    assert "#pto.acc_to_vec_mode<single_mode_vec1>" in extract
    if control == "packed":
        assert " fp " in extract and "loc=scaling, dtype=i64" in extract
    else:
        assert ", index, index, i64)" in extract


@pytest.mark.parametrize(
    "args,shape,src,dst,words,match",
    [
        ("split=1, pre_quant=0.5", [32, 64], "INT32", "FP16", 64, "require split=0"),
        ("split=0, pre_quant=0.5", [64, 64], "INT32", "FP16", 64, "aiv_subblockid"),
        ("pre_quant=0.5", [64, 64], "FP32", "FP32", 64, "Unsupported direct FIXPIPE scale"),
        ("src_offset=[0, 16], pre_relu=True", [32, 32], "INT32", "INT32", 64, "for a source window"),
        ("src_offset=[0, 16], pre_quant=packed", [32, 32], "INT32", "FP16", 32, "scale word"),
        ("src_offset=[0, 8], pre_quant=packed", [32, 32], "INT32", "FP16", 64, "multiple of 16"),
        ("src_offset=[0, 48], pre_quant=0.5", [32, 32], "INT32", "FP16", 64, "exceeds tile"),
        ("src_offset=[16, 0], offset=[16, 0], pre_quant=0.5", [32, 32], "INT32", "FP16", 64, "combine"),
        ("offset=[4, 8], pre_quant=0.5", [96, 128], "INT32", "FP16", 64, "multiple of 16"),
        (
            "src_offset=[0, 0], st_phase=pl.STPhase.Final, pre_quant=0.5",
            [32, 32],
            "INT32",
            "FP16",
            64,
            "whole-tile",
        ),
    ],
)
def test_single_lane_fixpipe_rejects_invalid_transfers(args, shape, src, dst, words, match):
    if not args.startswith("split="):
        args = "split=0, aiv_subblockid=0, " + args
    with pytest.raises(InvalidOperationError, match=match):
        _peer_quant_program(
            dst_shape=shape, args=args, src=src, dst=dst, packed="packed" in args, words=words
        )


@pytest.mark.parametrize(
    "layout, shape, args, src, dst, packed, instruction",
    [
        ("dn", [64, 64], "", "FP32", "FP16", False, "tmov"),
        ("nz", [64, 64], "pre_quant=packed", "INT32", "FP16", True, "tmov"),
        ("nz", [96, 128], "offset=[16,32], pre_quant=raw", "INT32", "FP16", False, "tinsert"),
        ("nd", [32, 32], "src_offset=[16,16]", "FP32", "FP16", False, "textract"),
        ("nd", [64, 64], "", "INT32", "INT32", False, "tmov"),
    ],
)
def test_native_peer_layouts(tmp_path, layout, shape, args, src, dst, packed, instruction):
    program = _peer_quant_program(
        dst_shape=shape,
        args="split=0, aiv_subblockid=1, " + args,
        layout=layout,
        src=src,
        dst=dst,
        packed=packed,
    )
    mlir = generated_mlir(program)
    move = next(line for line in mlir.splitlines() if "accToVecMode" in line)
    assert f"pto.{instruction}" in move
    block, storage = {
        "nd": ("row_major", "none_box"),
        "dn": ("col_major", "none_box"),
        "nz": ("col_major", "row_major"),
    }[layout]
    assert f"blayout={block}, slayout={storage}" in move.split("loc=vec", 1)[1]
    compile_native(tmp_path, mlir)


@pytest.mark.parametrize(
    "layout, shape, args, src, dst, diagnostic",
    [
        ("dn", [96, 128], "split=0, aiv_subblockid=0, offset=[16,32]", "FP32", "FP16", "TINSERT"),
        ("nz", [32, 32], "split=0, aiv_subblockid=1, src_offset=[16,16]", "FP32", "FP16", "TEXTRACT"),
        ("dn", [32, 64], "split=1", "FP32", "FP32", "Dual-lane"),
        ("nz", [64, 64], "split=0, aiv_subblockid=0", "INT32", "INT32", "1024-byte NZ"),
        ("nd", [64, 32], "split=2, pre_relu=True", "FP32", "FP32", "requires pre_relu=False"),
        ("nz", [32, 64], "split=1", "FP32", "FP32", "1024-byte NZ"),
        ("nd", [64, 32], "split=2, pre_quant=raw", "INT32", "FP16", "require split=0"),
        ("nd", [16, 64], "split=1, src_offset=[16,0]", "FP32", "FP32", "complete source"),
        ("nd", [64, 64], "split=0, aiv_subblockid=1, pre_quant=raw", "INT32", "INT16", "Unsupported"),
    ],
)
def test_peer_rejects_unaddressable_transfers(layout, shape, args, src, dst, diagnostic):
    with pytest.raises(InvalidOperationError, match=diagnostic):
        _peer_quant_program(dst_shape=shape, args=args, src=src, dst=dst, layout=layout)


def test_peer_partial_requires_matching_final():
    program = qk_program(pl.STPhase.Partial, pl.AccPhase.Final)
    with pytest.raises(pypto.Error, match="AccStorePhaseValid"):
        lower(program)


def test_direct_writeback_rejects_stale_acc_shape():
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.AIC)
        def kernel(self, x: pl.Tensor[[32, 64], pl.BF16], y: pl.Tensor[[64, 64], pl.BF16]):
            lhs = pl.tile.load(x, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
            rhs = pl.tile.load(y, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
            acc = pl.tile.matmul(lhs, rhs)
            prefix = pl.tile.set_validshape(acc, 32, 32)
            pl.tile.set_validshape(acc, 32, 64)
            mailbox = pl.tile.create([32, 32], pl.FP16, target_memory=pl.Mem.Vec)
            pl.tpush_to_aiv(prefix, split=0, dst=mailbox, aiv_subblockid=0, pre_quant=0.5)

    with pytest.raises(ValueError, match="live Acc valid shape"):
        generated_mlir(Program)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
