# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Codegen tests for MXFP8, native FP4, and explicit FP4-to-FP8 legalization."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pypto.language as pl
import pytest
from pypto import Error, InternalError, ir
from pypto.backend import BackendType, pto_backend, reset_for_testing, set_backend_type
from pypto.backend._ptoas_fp4 import uses_native_fp4_mx
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend.pto_backend import _run_ptoas
from pypto.ir.compile import _run_pass_pipeline
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.pypto_core import codegen, passes


@pytest.fixture(autouse=True)
def _reset_backend_after_test():
    """Do not leak an explicitly selected backend into later test modules."""
    yield
    reset_for_testing()


def _run_default_pipeline(program, backend_type=BackendType.Ascend950, planner=passes.MemoryPlanner.PYPTO):
    reset_for_testing()
    with passes.PassContext([], memory_planner=planner):
        return _run_pass_pipeline(program, operation="compile", backend_type=backend_type)


def _emit_incore_mlir(program, backend_type=BackendType.Ascend950, planner=passes.MemoryPlanner.PYPTO) -> str:
    """Run the compiler's planner selection and concatenate AIC/AIV MLIR."""
    pipeline = _run_default_pipeline(program, backend_type, planner)
    optimized = pipeline.transformed_program
    planner = pipeline.memory_planner
    parts: list[str] = []
    for func in optimized.functions.values():
        if func.func_type in (pl.FunctionType.Orchestration, pl.FunctionType.Group):
            continue
        single = ir.Program([func], func.name, optimized.span)
        result = codegen.PTOCodegen().generate(single, emit_tile_addr=planner != passes.MemoryPlanner.PTOAS)
        parts.append(result if isinstance(result, str) else "".join(result.values()))
    return "\n".join(parts)


def _assert_fixed_mx_scale_addresses(mlir):
    """Check each Matrix instruction reads the scale allocated for its payload."""
    addresses = {
        name: int(address)
        for name, address in re.findall(r"(%\S+) = pto\.alloc_tile addr = %c(\d+)_i64", mlir)
    }
    for view, base in re.findall(r"(%\S+) = pto\.treshape (%\S+) :", mlir):
        if base in addresses:
            addresses[view] = addresses[base]
    assert "pto.tget_scale_addr" not in mlir
    instructions = re.findall(r"pto\.t(?:matmul|gemv)\.mx(\.acc|\.bias)? ins\((.*?) :", mlir)
    assert instructions
    for variant, operands in instructions:
        names = operands.split(", ")
        start = int(variant == ".acc")
        a, sa, b, sb = names[start : start + 4]
        assert addresses[sa] == addresses[a] >> 4
        assert addresses[sb] == addresses[b] >> 4


def _assemble_mx(mlir, tmp_path, planner=passes.MemoryPlanner.PYPTO, *, require_native_views=True):
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")
    source = tmp_path / "mx.pto"
    output = tmp_path / "mx.cpp"
    source.write_text(mlir)
    level = "level2" if planner == passes.MemoryPlanner.PTOAS else "level3"
    _run_ptoas(str(source), str(output), ["--pto-arch=a5", f"--pto-level={level}"])
    cpp = output.read_text()
    # Acceptance alone is insufficient: MX must retain its packed ISA layout,
    # rather than silently falling back to an ordinary ND GlobalTensor.
    for layout in ("mx_a_zz", "mx_b_nn"):
        if require_native_views and f"#pto.layout<{layout}>" in mlir:
            assert f"pto::Layout::{layout.upper()}" in cpp
    return cpp


_MX_FP8_PAIRS = [
    pytest.param(pl.FP8E4M3FN, pl.FP8E4M3FN, id="e4m3-x-e4m3"),
    pytest.param(pl.FP8E5M2, pl.FP8E5M2, id="e5m2-x-e5m2"),
    pytest.param(pl.FP8E4M3FN, pl.FP8E5M2, id="e4m3-x-e5m2"),
    pytest.param(pl.FP8E5M2, pl.FP8E4M3FN, id="e5m2-x-e4m3"),
]

# tile_buf dtype spelling in emitted PTO, and the pto-isa C++ element type.
_PTO_FP8_SPELLING = {pl.FP8E4M3FN: "f8E4M3FN", pl.FP8E5M2: "f8E5M2"}
_ISA_FP8_SPELLING = {pl.FP8E4M3FN: "float8_e4m3_t", pl.FP8E5M2: "float8_e5m2_t"}


def _simulate_mx_load(program, tmp_path, backing, tile_shape, major, scalar_args=()):
    """Execute the generated TLOAD and return the Mat tile in logical order."""
    compiler = shutil.which("g++-15")
    if compiler is None:
        pytest.skip("GCC 15 is required for the CPU simulator")
    cpp = _assemble_mx(_emit_incore_mlir(program), tmp_path)

    isa_root = os.environ.get("PTO_ISA_ROOT")
    if isa_root:
        include_dir = Path(isa_root) / "include"
    else:
        pytest.importorskip("simpler_setup")
        from pypto.runtime import pto_isa_include_dir  # noqa: PLC0415

        include_dir = pto_isa_include_dir()
    assert (include_dir / "pto/pto-inst.hpp").is_file(), f"PTO-ISA headers missing in {include_dir}"

    rows, cols = tile_shape
    input_bytes = ", ".join(str(value) for value in backing)
    args = "".join(f", {value}" for value in scalar_args)
    source = tmp_path / "probe.cpp"
    source.write_text(
        "#include <array>\n#include <cstdint>\n#include <cstdio>\n"
        + cpp
        + f"""
int main() {{
    pto::NPU_MEMORY_INIT(pto::NPUArch::A5);
    const std::array<uint8_t, {len(backing)}> raw{{{input_bytes}}};
    std::array<float8_e8m0_t, raw.size()> input{{}};
    for (size_t i = 0; i < input.size(); ++i) {{
        input[i] = float8_e8m0_t::FromRaw(raw[i]);
    }}
    load_window(input.data(){args});

    // The generated kernel places its sole Mat tile at byte offset zero.
    Tile<TileType::Mat, float8_e8m0_t, {rows}, {cols}, BLayout::{major}, {rows}, {cols},
         SLayout::{major}, 32, PadValue::Null, CompactMode::Null> tile;
    TASSIGN(tile, 0);
    for (int row = 0; row < {rows}; ++row) {{
        for (int col = 0; col < {cols}; ++col) {{
            std::printf("%u ", static_cast<unsigned>(tile.GetElement(row, col).RawData()));
        }}
    }}
}}
"""
    )
    binary = tmp_path / "probe"
    result = subprocess.run(
        [
            compiler,
            "-std=c++23",
            "-pthread",
            "-D__CPU_SIM",
            "-DPTO_CPU_SIM_TARGET_A5",
            "-D__DAV_CUBE__",
            f"-I{include_dir}",
            str(source),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return [int(value) for value in subprocess.check_output([str(binary)], timeout=30).split()]


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("layout", ["MX_A_ZZ", "MX_B_NN"])
@pytest.mark.parametrize("nonzero_offset", [False, True], ids=["parent-stride", "nonzero-offset"])
def test_packed_mx_scale_subwindow_loads_expected_bytes(tmp_path, layout, nonzero_offset):
    """Test origin within one block and parent stride across two blocks independently."""
    # Both layouts store 16 outer lanes by 2 scale groups per physical fractal.
    # A's outer dimension is rows; B's outer dimension is columns.
    outer, groups = 64, 8
    outer_start, group_start = (16, 2) if nonzero_offset else (0, 0)
    outer_size, group_size = (16, 4) if nonzero_offset else (32, 4)
    logical = np.arange(outer * groups).reshape(outer, groups) % 251
    backing = logical.reshape(outer // 16, 16, groups // 2, 2).transpose(0, 2, 1, 3).ravel()
    window = logical[outer_start : outer_start + outer_size, group_start : group_start + group_size]
    if layout == "MX_A_ZZ":
        shape, offset, sizes, major = (
            (outer, groups),
            (outer_start, group_start),
            (outer_size, group_size),
            "RowMajor",
        )
    else:
        shape, offset, sizes, major = (
            (groups, outer),
            (group_start, outer_start),
            (group_size, outer_size),
            "ColMajor",
        )
        window = window.T
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def load_window(self, scales: pl.Tensor[[{shape[0]}, {shape[1]}], pl.FP8E8M0, pl.{layout}]):
        _ = pl.load(scales, [{offset[0]}, {offset[1]}], [{sizes[0]}, {sizes[1]}], target_memory=pl.Mem.Mat)
""")
    actual = _simulate_mx_load(program, tmp_path, backing, sizes, major)
    np.testing.assert_array_equal(np.array(actual).reshape(sizes), window)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_mx_scale_extract_is_bound_before_the_write(tmp_path, planner):
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            a: pl.Tensor[[64, 256], pl.FP8E4M3FN],
            b: pl.Tensor[[256, 256], pl.FP8E4M3FN],
            sa: pl.Tensor[[64, 8], pl.FP8E8M0, pl.MX_A_ZZ],
            sb: pl.Tensor[[8, 256], pl.FP8E8M0, pl.MX_B_NN],
            out: pl.Out[pl.Tensor[[64, 256], pl.FP32]],
        ) -> pl.Tensor[[64, 256], pl.FP32]:
            am = pl.load(a, [0, 0], [64, 256], target_memory=pl.Mem.Mat)
            bm = pl.load(b, [0, 0], [256, 256], target_memory=pl.Mem.Mat)
            sam = pl.load(sa, [0, 0], [64, 8], target_memory=pl.Mem.Mat)
            sbm = pl.load(sb, [0, 0], [8, 256], target_memory=pl.Mem.Mat)
            a0: pl.Tile[[64, 128], pl.FP8E4M3FN, pl.MemRef("lhs", slots=2)[0], pl.Mem.Left] = pl.tile.extract(
                am, 0, 0, [64, 128], target_memory=pl.Mem.Left
            )
            b0 = pl.tile.extract(bm, 0, 0, [128, 256], target_memory=pl.Mem.Right)
            a1: pl.Tile[[64, 128], pl.FP8E4M3FN, pl.MemRef("lhs", slots=2)[1], pl.Mem.Left] = pl.tile.extract(
                am, 0, 128, [64, 128], target_memory=pl.Mem.Left
            )
            b1 = pl.tile.extract(bm, 128, 0, [128, 256], target_memory=pl.Mem.Right)
            sa0 = pl.tile.extract(sam, 0, 0, [64, 4], target_memory=pl.Mem.LeftScale)
            sb0 = pl.tile.extract(sbm, 0, 0, [4, 256], target_memory=pl.Mem.RightScale)
            sa1 = pl.tile.extract(sam, 0, 4, [64, 4], target_memory=pl.Mem.LeftScale)
            sb1 = pl.tile.extract(sbm, 4, 0, [4, 256], target_memory=pl.Mem.RightScale)
            acc = pl.matmul_mx(a0, sa0, b0, sb0)
            acc = pl.matmul_mx_acc(acc, a1, sa1, b1, sb1)
            return pl.store(acc, [0, 0], out)

    mlir = _emit_incore_mlir(Program, planner=planner)
    lines = mlir.splitlines()
    extracts = [
        (index, line.split("outs(", 1)[1].split(" :", 1)[0])
        for index, line in enumerate(lines)
        if "pto.textract " in line and "loc=scaling" in line.split("outs(", 1)[1]
    ]
    assert len(extracts) == 4
    _assert_fixed_mx_scale_addresses(mlir)
    assert "TEXTRACT(" in _assemble_mx(mlir, tmp_path)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    ("slot", "other", "dtype"),
    [
        ("1", "0", "INDEX"),
        ("slot % 2", "(slot + 1) % 2", "INDEX"),
        ("s0", "s1", "INDEX"),
        ("s0", "s1", "INT64"),
    ],
)
def test_mx_scale_move_uses_payload_slot(tmp_path, slot, other, dtype):
    selectors = "s0 = slot % 2\n        s1 = (slot + 1) % 2" if slot == "s0" else ""
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIC)
    def main(
        self,
        a: pl.Tensor[[64, 128], pl.FP8E4M3FN],
        b: pl.Tensor[[128, 64], pl.FP8E4M3FN],
        sa: pl.Tensor[[64, 8], pl.FP8E8M0, pl.MX_A_ZZ],
        sb: pl.Tensor[[4, 64], pl.FP8E8M0, pl.MX_B_NN],
        out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        slot: pl.Scalar[pl.{dtype}],
    ):
        {selectors}
        am = pl.load(a, [0, 0], [64, 128], target_memory=pl.Mem.Mat)
        bm = pl.load(b, [0, 0], [128, 64], target_memory=pl.Mem.Mat)
        sam = pl.load(sa, [0, 0], [64, 4], target_memory=pl.Mem.Mat)
        sam1 = pl.load(sa, [0, 4], [64, 4], target_memory=pl.Mem.Mat)
        sbm = pl.load(sb, [0, 0], [4, 64], target_memory=pl.Mem.Mat)
        lhs: pl.Tile[[64, 128], pl.FP8E4M3FN, pl.MemRef("a_slots", slots=2)[{slot}], pl.Mem.Left] = (
            pl.move(am, pl.Mem.Left)
        )
        lhs1: pl.Tile[[64, 128], pl.FP8E4M3FN, pl.MemRef("a_slots", slots=2)[{other}], pl.Mem.Left] = (
            pl.move(am, pl.Mem.Left)
        )
        rhs = pl.move(bm, pl.Mem.Right)
        scale = pl.move(sam, pl.Mem.LeftScale)
        scale1 = pl.move(sam1, pl.Mem.LeftScale)
        right_scale = pl.move(sbm, pl.Mem.RightScale)
        result = pl.matmul_mx(lhs, scale, rhs, right_scale)
        alias = pl.set_validshape(lhs, 64, 128)
        result = pl.matmul_mx_acc(result, alias, scale, rhs, right_scale)
        result = pl.matmul_mx_acc(result, lhs1, scale1, rhs, right_scale)
        pl.store(result, [0, 0], out)
""")
    pipeline = _run_default_pipeline(program)
    mlir = codegen.PTOCodegen().generate(pipeline.transformed_program)
    assert "pto.tget_scale_addr" not in mlir
    if slot == "1":
        _assert_fixed_mx_scale_addresses(mlir)
        assert "%c512_i64" in mlir  # 64 * 128 bytes in the second payload slot, shifted by four.
    else:
        assert re.search(r"arith\.shrui %\S+, %c4_i64 : i64", mlir)
    cpp = _assemble_mx(mlir, tmp_path)
    assert "TMATMUL_MX(" in cpp
    assert "GetScaleAddr(" not in cpp


def test_group_with_loop_carried_mx_scale_preserves_ptoas_planner():
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.AIC)
        def cube(
            self,
            a: pl.Tensor[[64, 128], pl.FP8E4M3FN],
            b: pl.Tensor[[128, 64], pl.FP8E4M3FN],
            sa: pl.Tensor[[64, 4], pl.FP8E8M0, pl.MX_A_ZZ],
            sb: pl.Tensor[[4, 64], pl.FP8E8M0, pl.MX_B_NN],
            out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            count: pl.Scalar[pl.INDEX],
        ):
            pl.func_attr({"ptoas_plan_memory": True})
            am = pl.load(a, [0, 0], [64, 128], target_memory=pl.Mem.Mat)
            bm = pl.load(b, [0, 0], [128, 64], target_memory=pl.Mem.Mat)
            sam = pl.load(sa, [0, 0], [64, 4], target_memory=pl.Mem.Mat)
            sbm = pl.load(sb, [0, 0], [4, 64], target_memory=pl.Mem.Mat)
            lhs = pl.move(am, pl.Mem.Left)
            rhs = pl.move(bm, pl.Mem.Right)
            seed = pl.move(sam, pl.Mem.LeftScale)
            right_scale = pl.move(sbm, pl.Mem.RightScale)
            for _, (carry,) in pl.range(count, init_values=(seed,)):
                result = pl.matmul_mx(lhs, carry, rhs, right_scale)
                pl.store(result, [0, 0], out)
                final = pl.yield_(carry)
            result = pl.matmul_mx(lhs, final, rhs, right_scale)
            pl.store(result, [0, 0], out)

        @pl.function(type=pl.FunctionType.AIV)
        def vec(self):
            pl.func_attr({"ptoas_plan_memory": True})
            pl.system.set_intra_block(1, pipe=pl.PipeType.V, core_type=pl.KernelType.AIV)

        @pl.function(type=pl.FunctionType.Group)
        def main(
            self,
            a: pl.Tensor[[64, 128], pl.FP8E4M3FN],
            b: pl.Tensor[[128, 64], pl.FP8E4M3FN],
            sa: pl.Tensor[[64, 4], pl.FP8E8M0, pl.MX_A_ZZ],
            sb: pl.Tensor[[4, 64], pl.FP8E8M0, pl.MX_B_NN],
            out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            count: pl.Scalar[pl.INDEX],
        ):
            self.cube(a, b, sa, sb, out, count)
            self.vec()

    with pytest.raises(ValueError, match="MemoryPlanner.PTOAS does not support MX Cube"):
        _run_default_pipeline(Program, planner=passes.MemoryPlanner.PTOAS)
    pipeline = _run_default_pipeline(Program)
    groups, _ = pto_backend._build_group_mapping(pipeline.transformed_program)
    members = groups["main"]
    assert len(members) == 2
    assert pipeline.memory_planner == passes.MemoryPlanner.PYPTO
    assert pto_backend._group_memory_planner(members, pipeline.memory_planner) == passes.MemoryPlanner.PTOAS
    module = ir.Program(members, "main", Program.span)
    with pytest.raises(ValueError, match="MX Cube scale addresses require"):
        codegen.PTOCodegen().generate(module, emit_tile_addr=False)


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_mx_scale_extract_rejects_scale_before_paired_data(planner):
    """A scale-first write may outlive the data slot reused by the previous pair."""

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            a: pl.Tensor[[64, 256], pl.FP8E4M3FN],
            b: pl.Tensor[[256, 256], pl.FP8E4M3FN],
            sa: pl.Tensor[[64, 8], pl.FP8E8M0, pl.MX_A_ZZ],
            sb: pl.Tensor[[8, 256], pl.FP8E8M0, pl.MX_B_NN],
            out: pl.Out[pl.Tensor[[64, 256], pl.FP32]],
        ) -> pl.Tensor[[64, 256], pl.FP32]:
            am = pl.load(a, [0, 0], [64, 256], target_memory=pl.Mem.Mat)
            bm = pl.load(b, [0, 0], [256, 256], target_memory=pl.Mem.Mat)
            sam = pl.load(sa, [0, 0], [64, 8], target_memory=pl.Mem.Mat)
            sbm = pl.load(sb, [0, 0], [8, 256], target_memory=pl.Mem.Mat)
            a0 = pl.tile.extract(am, 0, 0, [64, 128], target_memory=pl.Mem.Left)
            b0 = pl.tile.extract(bm, 0, 0, [128, 256], target_memory=pl.Mem.Right)
            sa0 = pl.tile.extract(sam, 0, 0, [64, 4], target_memory=pl.Mem.LeftScale)
            sb0 = pl.tile.extract(sbm, 0, 0, [4, 256], target_memory=pl.Mem.RightScale)
            # Both scale pairs are live here, while the two L0 data pairs can
            # be allocated at the same physical address by MemoryReuse.
            sa1 = pl.tile.extract(sam, 0, 4, [64, 4], target_memory=pl.Mem.LeftScale)
            sb1 = pl.tile.extract(sbm, 4, 0, [4, 256], target_memory=pl.Mem.RightScale)
            acc = pl.matmul_mx(a0, sa0, b0, sb0)
            a1 = pl.tile.extract(am, 0, 128, [64, 128], target_memory=pl.Mem.Left)
            b1 = pl.tile.extract(bm, 128, 0, [128, 256], target_memory=pl.Mem.Right)
            acc = pl.matmul_mx_acc(acc, a1, sa1, b1, sb1)
            return pl.store(acc, [0, 0], out)

    with pytest.raises(
        ValueError, match="Define the MX data tile before extracting its corresponding scale tile"
    ):
        _emit_incore_mlir(Program, planner=planner)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_mx_scale_extract_accepts_defined_inplace_data_alias(tmp_path, planner):
    """SetValidShape updates an existing descriptor without allocating another L0 tile."""

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            a: pl.Tensor[[64, 128], pl.FP8E4M3FN],
            b: pl.Tensor[[128, 256], pl.FP8E4M3FN],
            sa: pl.Tensor[[64, 4], pl.FP8E8M0, pl.MX_A_ZZ],
            sb: pl.Tensor[[4, 256], pl.FP8E8M0, pl.MX_B_NN],
            m: pl.Scalar[pl.INDEX],
            out: pl.Out[pl.Tensor[[64, 256], pl.FP32]],
        ) -> pl.Tensor[[64, 256], pl.FP32]:
            am = pl.load(a, [0, 0], [64, 128], valid_shape=[m, 128], target_memory=pl.Mem.Mat)
            bm = pl.load(b, [0, 0], [128, 256], target_memory=pl.Mem.Mat)
            sam = pl.load(sa, [0, 0], [64, 4], valid_shape=[m, 4], target_memory=pl.Mem.Mat)
            sbm = pl.load(sb, [0, 0], [4, 256], target_memory=pl.Mem.Mat)
            a0 = pl.tile.extract(am, 0, 0, [64, 128], target_memory=pl.Mem.Left)
            b0 = pl.tile.extract(bm, 0, 0, [128, 256], target_memory=pl.Mem.Right)
            a_valid = pl.set_validshape(a0, m, 128)
            sa0 = pl.tile.extract(sam, 0, 0, [64, 4], target_memory=pl.Mem.LeftScale)
            sb0 = pl.tile.extract(sbm, 0, 0, [4, 256], target_memory=pl.Mem.RightScale)
            acc = pl.matmul_mx(a_valid, sa0, b0, sb0)
            return pl.store(acc, [0, 0], out)

    mlir = _emit_incore_mlir(Program, planner=planner)
    assert "pto.set_validshape" in mlir
    assert "TEXTRACT(" in _assemble_mx(mlir, tmp_path)


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("alias", [False, True])
@pytest.mark.parametrize("overlap", [False, True])
def test_mx_scale_extract_shared_data_lifetimes(planner, alias, overlap):
    # Distinct scale values bound to the same physical data address must not
    # overlap, even when the data operands are different SSA aliases.
    second_data = "a_valid" if alias else "a0"
    first_mma = "acc = pl.matmul_mx(a0, sa0, b0, sb0)"
    second_extract = "sa1 = pl.tile.extract(sam, 0, 4, [64, 4], target_memory=pl.Mem.LeftScale)"
    body = [second_extract, first_mma] if overlap else [first_mma, second_extract]
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIC)
    def main(
        self,
        a: pl.Tensor[[64, 128], pl.FP8E4M3FN],
        b: pl.Tensor[[128, 256], pl.FP8E4M3FN],
        sa: pl.Tensor[[64, 8], pl.FP8E8M0, pl.MX_A_ZZ],
        sb: pl.Tensor[[4, 256], pl.FP8E8M0, pl.MX_B_NN],
        out: pl.Out[pl.Tensor[[64, 256], pl.FP32]],
    ) -> pl.Tensor[[64, 256], pl.FP32]:
        am = pl.load(a, [0, 0], [64, 128], target_memory=pl.Mem.Mat)
        bm = pl.load(b, [0, 0], [128, 256], target_memory=pl.Mem.Mat)
        sam = pl.load(sa, [0, 0], [64, 8], target_memory=pl.Mem.Mat)
        sbm = pl.load(sb, [0, 0], [4, 256], target_memory=pl.Mem.Mat)
        a0 = pl.tile.extract(am, 0, 0, [64, 128], target_memory=pl.Mem.Left)
        b0 = pl.tile.extract(bm, 0, 0, [128, 256], target_memory=pl.Mem.Right)
        a_valid = pl.set_validshape(a0, 64, 128)
        sa0 = pl.tile.extract(sam, 0, 0, [64, 4], target_memory=pl.Mem.LeftScale)
        sb0 = pl.tile.extract(sbm, 0, 0, [4, 256], target_memory=pl.Mem.RightScale)
        {body[0]}
        {body[1]}
        acc = pl.matmul_mx_acc(acc, {second_data}, sa1, b0, sb0)
        return pl.store(acc, [0, 0], out)
""")
    if overlap:
        with pytest.raises(
            ValueError, match="Overlapping MX scale extractions cannot share a data allocation"
        ):
            _emit_incore_mlir(program, planner=planner)
    else:
        assert "pto.tmatmul.mx.acc" in _emit_incore_mlir(program, planner=planner)


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize(
    "producer", ["bound-extract", "bound-extract-reuse", "move", "move-alias", "extract-alias"]
)
@pytest.mark.parametrize("overlap", [False, True])
def test_mx_scale_extract_interferes_with_other_scale_producers(planner, producer, overlap):
    # Consuming the last extract first lets InsertMxScaleAddr rewrite it to
    # bind_scale_addr + extract_into; the earlier extract still needs codegen's
    # early binding. A TMOV producer also writes to the paired hardware address.
    if producer.startswith("bound-extract") or producer == "extract-alias":
        other = "sa1 = pl.tile.extract(sam, 0, 4, [64, 4], target_memory=pl.Mem.LeftScale)"
    else:
        other = "sa1 = pl.move(sam1, pl.Mem.LeftScale)"
    first, second = ("sa1", "sa0") if producer == "bound-extract" else ("sa0", "sa1")
    direct = "sa0 = pl.tile.extract(sam, 0, 0, [64, 4], target_memory=pl.Mem.LeftScale)"
    mma = f"acc = pl.matmul_mx(a0, {first}, b0, sb0)"
    if producer == "bound-extract-reuse":
        # The already rewritten scale is still used after the second write.
        reuse = "acc = pl.matmul_mx_acc(acc, a0, sa0, b0, sb0)"
        body = [direct, mma, other, reuse] if overlap else [direct, mma, reuse, other]
    elif overlap:
        body = [direct, other, mma]
    else:
        body = [other, mma, direct] if first == "sa1" else [direct, mma, other]
    if producer.endswith("-alias"):
        # The descriptor is defined after the first consumer, but the write
        # happened earlier. Its alias must not shorten the physical lifetime.
        body.append("late = pl.set_validshape(sa1, 64, 4)")
        second = "late"
    body_source = "\n        ".join(body)
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIC)
    def main(
        self,
        a: pl.Tensor[[64, 128], pl.FP8E4M3FN],
        b: pl.Tensor[[128, 256], pl.FP8E4M3FN],
        sa: pl.Tensor[[64, 8], pl.FP8E8M0, pl.MX_A_ZZ],
        sb: pl.Tensor[[4, 256], pl.FP8E8M0, pl.MX_B_NN],
        out: pl.Out[pl.Tensor[[64, 256], pl.FP32]],
    ) -> pl.Tensor[[64, 256], pl.FP32]:
        am = pl.load(a, [0, 0], [64, 128], target_memory=pl.Mem.Mat)
        bm = pl.load(b, [0, 0], [128, 256], target_memory=pl.Mem.Mat)
        sam = pl.load(sa, [0, 0], [64, 8], target_memory=pl.Mem.Mat)
        sam1 = pl.load(sa, [0, 4], [64, 4], target_memory=pl.Mem.Mat)
        sbm = pl.load(sb, [0, 0], [4, 256], target_memory=pl.Mem.Mat)
        a0 = pl.tile.extract(am, 0, 0, [64, 128], target_memory=pl.Mem.Left)
        b0 = pl.tile.extract(bm, 0, 0, [128, 256], target_memory=pl.Mem.Right)
        sb0 = pl.move(sbm, pl.Mem.RightScale)
        {body_source}
        acc = pl.matmul_mx_acc(acc, a0, {second}, b0, sb0)
        return pl.store(acc, [0, 0], out)
""")
    if producer == "extract-alias":
        # Direct TEXTRACT must bind its original destination, not merely an
        # alias defined after the write. Reject this unsupported escape even
        # when the original extract has no direct tget_scale_addr use.
        with pytest.raises(ValueError, match="MX scale TEXTRACT output must only be used"):
            _emit_incore_mlir(program, planner=planner)
    elif overlap:
        lowered = ir.python_print(_run_default_pipeline(program, planner=planner).transformed_program)
        if producer.startswith("bound-extract"):
            assert "tile.bind_scale_addr" in lowered and "tile.extract_into" in lowered
        assert "tile.tget_scale_addr" in lowered
        with pytest.raises(
            ValueError, match="Overlapping MX scale extractions cannot share a data allocation"
        ):
            _emit_incore_mlir(program, planner=planner)
    else:
        assert "pto.tmatmul.mx.acc" in _emit_incore_mlir(program, planner=planner)


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("control", ["if", "for", "while", "for-iter", "while-iter"])
@pytest.mark.parametrize("same_side", [False, True])
def test_mx_scale_extract_tracks_control_flow_scale_lifetimes(planner, control, same_side):
    # An if result or loop-carried scale is not an allocation definition. Its
    # incoming moves still occupy the paired data's scale address. Opposite
    # sides never interfere; simultaneous scales on the same side must fail.
    initial = (
        "sa0 = pl.tile.extract(sam, 0, 0, [64, 4], target_memory=pl.Mem.LeftScale)"
        if same_side
        else "sa0 = pl.tile.extract(sbm, 0, 0, [4, 256], target_memory=pl.Mem.RightScale)"
    )
    if control == "if":
        selected_type = 'pl.Tile[[64, 4], pl.FP8E8M0, pl.MemRef("selected"), pl.Mem.LeftScale]'
        flow = f"""if flag > 0:
            selected: {selected_type} = pl.move(sam, pl.Mem.LeftScale)
        else:
            selected: {selected_type} = pl.move(sam1, pl.Mem.LeftScale)"""
    elif control in {"for", "for-iter"}:
        flow = """seed = pl.move(sam, pl.Mem.LeftScale)
        for i, (carried,) in pl.range(flag, init_values=(seed,)):
            updated = pl.move(sam1, pl.Mem.LeftScale)
            selected = pl.yield_(updated)"""
    else:
        flow = """seed = pl.move(sam, pl.Mem.LeftScale)
        for i, carried in pl.while_(init_values=(0, seed)):
            pl.cond(i < flag)
            updated = pl.move(sam1, pl.Mem.LeftScale)
            _, selected = pl.yield_(i + 1, updated)"""
    if same_side:
        mma = """sb0 = pl.move(sbm, pl.Mem.RightScale)
        acc = pl.matmul_mx(a0, sa0, b0, sb0)
        acc = pl.matmul_mx_acc(acc, a0, selected, b0, sb0)"""
    else:
        mma = "acc = pl.matmul_mx(a0, selected, b0, sa0)"
    if control.endswith("-iter"):
        # Consume the carry inside the loop as well as testing loop results.
        loop_lines = flow.splitlines()
        insert_at = 2 if control == "for-iter" else 3
        loop_lines[insert_at:insert_at] = [
            "            selected = carried",
            "            " + mma.replace("\n        ", "\n            "),
            "            pl.store(acc, [0, 0], out)",
        ]
        flow = "\n".join(loop_lines)
        mma = "return out"
    else:
        mma += "\n        return pl.store(acc, [0, 0], out)"
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIC)
    def main(
        self,
        a: pl.Tensor[[64, 128], pl.FP8E4M3FN],
        b: pl.Tensor[[128, 256], pl.FP8E4M3FN],
        sa: pl.Tensor[[64, 8], pl.FP8E8M0, pl.MX_A_ZZ],
        sb: pl.Tensor[[4, 256], pl.FP8E8M0, pl.MX_B_NN],
        flag: pl.Scalar[pl.INDEX],
        out: pl.Out[pl.Tensor[[64, 256], pl.FP32]],
    ) -> pl.Tensor[[64, 256], pl.FP32]:
        am = pl.load(a, [0, 0], [64, 128], target_memory=pl.Mem.Mat)
        bm = pl.load(b, [0, 0], [128, 256], target_memory=pl.Mem.Mat)
        sam = pl.load(sa, [0, 0], [64, 4], target_memory=pl.Mem.Mat)
        sam1 = pl.load(sa, [0, 4], [64, 4], target_memory=pl.Mem.Mat)
        sbm = pl.load(sb, [0, 0], [4, 256], target_memory=pl.Mem.Mat)
        a0: pl.Tile[[64, 128], pl.FP8E4M3FN, pl.MemRef("a_slots", slots=2)[1], pl.Mem.Left] = (
            pl.tile.extract(am, 0, 0, [64, 128], target_memory=pl.Mem.Left)
        )
        b0 = pl.tile.extract(bm, 0, 0, [128, 256], target_memory=pl.Mem.Right)
        {initial}
        {flow}
        {mma}
""")
    if same_side:
        with pytest.raises(
            ValueError, match="Overlapping MX scale extractions cannot share a data allocation"
        ):
            _emit_incore_mlir(program, planner=planner)
    else:
        mlir = _emit_incore_mlir(program, planner=planner)
        assert "pto.tmatmul.mx" in mlir
        if control == "if":
            _assert_fixed_mx_scale_addresses(mlir)
            writes = re.findall(r"pto\.tmov .*?outs\((%\S+) : !pto.tile_buf<loc=scaling", mlir)
            assert len(writes) == 2
            for write in writes:
                assert f"{write} = pto.alloc_tile addr = %c512_i64" in mlir


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_mx_scale_extract_accepts_dominating_reshape(tmp_path, planner):
    # The reshape may define a fresh pto.treshape handle rather than alloc_tile.
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            a: pl.Tensor[[64, 128], pl.FP8E4M3FN],
            b: pl.Tensor[[256, 256], pl.FP8E4M3FN],
            sa: pl.Tensor[[32, 8], pl.FP8E8M0, pl.MX_A_ZZ],
            sb: pl.Tensor[[8, 256], pl.FP8E8M0, pl.MX_B_NN],
            out: pl.Out[pl.Tensor[[32, 256], pl.FP32]],
        ) -> pl.Tensor[[32, 256], pl.FP32]:
            am = pl.load(a, [0, 0], [64, 128], target_memory=pl.Mem.Mat)
            bm = pl.load(b, [0, 0], [256, 256], target_memory=pl.Mem.Mat)
            sam = pl.load(sa, [0, 0], [32, 8], target_memory=pl.Mem.Mat)
            sbm = pl.load(sb, [0, 0], [8, 256], target_memory=pl.Mem.Mat)
            a0 = pl.tile.extract(am, 0, 0, [64, 128], target_memory=pl.Mem.Left)
            a_view = pl.tile.reshape(a0, [32, 256])
            b0 = pl.move(bm, pl.Mem.Right)
            sa0 = pl.tile.extract(sam, 0, 0, [32, 8], target_memory=pl.Mem.LeftScale)
            sb0 = pl.move(sbm, pl.Mem.RightScale)
            acc = pl.matmul_mx(a_view, sa0, b0, sb0)
            return pl.store(acc, [0, 0], out)

    mlir = _emit_incore_mlir(Program, planner=planner)
    assert "TEXTRACT(" in _assemble_mx(mlir, tmp_path)


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("side, offset", [("left", 128), ("left", 512), ("right", 128)])
@pytest.mark.parametrize("write_into", [False, True])
def test_mx_scale_extract_uses_runtime_binding_for_boxed_l0_subview(
    tmp_path, planner, side, offset, write_into
):
    # Boxed K windows have physical offsets different from their logical
    # MemRef offsets. The scale write must follow the emitted subview handle.
    a_k = offset + 128 if side == "left" else 128
    n = 128 if side == "right" else 256
    b_k = 256 if side == "right" else 128
    if side == "left":
        parent = (
            f"parent = pl.tile.create([64, {a_k}], pl.FP8E4M3FN, target_memory=pl.Mem.Left)"
            if write_into
            else "parent = pl.move(am, pl.Mem.Left)"
        )
        data = [
            parent,
            f"a0 = pl.tile.slice(parent, [64, 128], [0, {offset}])",
            "b0 = pl.move(bm, pl.Mem.Right)",
        ]
        if write_into:
            data.append(f"a0 = pl.tile.extract_into(a0, am, 0, {offset})")
    else:
        parent = (
            f"parent = pl.tile.create([256, {n}], pl.FP8E4M3FN, target_memory=pl.Mem.Right)"
            if write_into
            else "parent = pl.move(bm, pl.Mem.Right)"
        )
        data = [parent, f"b0 = pl.tile.slice(parent, [128, {n}], [128, 0])", "a0 = pl.move(am, pl.Mem.Left)"]
        if write_into:
            data.append("b0 = pl.tile.extract_into(b0, bm, 128, 0)")
    scales = [
        "sa0 = pl.tile.extract(sam, 0, 0, [64, 4], target_memory=pl.Mem.LeftScale)",
        f"sb0 = pl.tile.extract(sbm, 0, 0, [4, {n}], target_memory=pl.Mem.RightScale)",
    ]
    body = "\n        ".join([*data, *scales])
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIC)
    def main(
        self,
        a: pl.Tensor[[64, {a_k}], pl.FP8E4M3FN],
        b: pl.Tensor[[{b_k}, {n}], pl.FP8E4M3FN],
        sa: pl.Tensor[[64, 4], pl.FP8E8M0, pl.MX_A_ZZ],
        sb: pl.Tensor[[4, {n}], pl.FP8E8M0, pl.MX_B_NN],
        flag: pl.Scalar[pl.INDEX],
        out: pl.Out[pl.Tensor[[64, {n}], pl.FP32]],
    ) -> pl.Tensor[[64, {n}], pl.FP32]:
        am = pl.load(a, [0, 0], [64, {a_k}], target_memory=pl.Mem.Mat)
        bm = pl.load(b, [0, 0], [{b_k}, {n}], target_memory=pl.Mem.Mat)
        sam = pl.load(sa, [0, 0], [64, 4], target_memory=pl.Mem.Mat)
        sbm = pl.load(sb, [0, 0], [4, {n}], target_memory=pl.Mem.Mat)
        {body}
        if flag > 0:
            acc = pl.matmul_mx(a0, sa0, b0, sb0)
        else:
            acc = pl.matmul_mx(a0, sa0, b0, sb0)
            acc = pl.matmul_mx_acc(acc, a0, sa0, b0, sb0)
        return pl.store(acc, [0, 0], out)
""")
    # The control-flow boundary preserves the direct scale extract rather than
    # letting InsertMxScaleAddr rewrite it to an explicitly bound destination.
    lowered = ir.python_print(_run_default_pipeline(program, planner=planner).transformed_program)
    assert "tile.tget_scale_addr" in lowered
    mlir = _emit_incore_mlir(program, planner=planner)
    view = re.search(r"(%\S+) = pto\.subview", mlir)
    assert view, mlir
    assert "pto.tget_scale_addr" not in mlir
    ptr = re.search(rf"(%\S+) = pto.tile_buf_addr {re.escape(view[1])} :", mlir)
    assert ptr
    raw = re.search(rf"(%\S+) = pto.castptr {re.escape(ptr[1])} : .* -> i64", mlir)
    assert raw
    shift = re.search(rf"(%\S+) = arith.shrui {re.escape(raw[1])}, %c4_i64", mlir)
    assert shift
    binding = re.search(rf"(%\S+) = pto.alloc_tile addr = {re.escape(shift[1])} ", mlir)
    assert binding
    destination = binding[1]
    extract = re.search(rf"pto\.textract .*?outs\({re.escape(destination)} :", mlir)
    assert extract and view.start() < binding.start() < extract.start(), mlir
    # The fixed-address planner also emits an unused allocation for the
    # logical slice offset; the 128-byte case is not PTOAS-aligned. Keep
    # that regression at the IR level and assemble the aligned case.
    if find_ptoas_binary() is not None and not (side == "left" and offset == 128):
        assert "TMATMUL_MX(" in _assemble_mx(mlir, tmp_path)


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("share_parent", [False, True])
def test_mx_scale_extract_boxed_l0_subview_backing_lifetimes(planner, share_parent):
    # Row-major MemRefs make two row windows of one boxed parent look disjoint.
    # Distinct backing allocations, however, can safely hold co-live scales.
    second_parent = "parent" if share_parent else "pl.move(am1, pl.Mem.Left)"
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIC)
    def main(
        self,
        a: pl.Tensor[[64, 128], pl.FP8E4M3FN],
        a_other: pl.Tensor[[64, 128], pl.FP8E4M3FN],
        b: pl.Tensor[[128, 256], pl.FP8E4M3FN],
        sa: pl.Tensor[[32, 8], pl.FP8E8M0, pl.MX_A_ZZ],
        sb: pl.Tensor[[4, 256], pl.FP8E8M0, pl.MX_B_NN],
        out: pl.Out[pl.Tensor[[32, 256], pl.FP32]],
    ) -> pl.Tensor[[32, 256], pl.FP32]:
        am = pl.load(a, [0, 0], [64, 128], target_memory=pl.Mem.Mat)
        am1 = pl.load(a_other, [0, 0], [64, 128], target_memory=pl.Mem.Mat)
        bm = pl.load(b, [0, 0], [128, 256], target_memory=pl.Mem.Mat)
        sam = pl.load(sa, [0, 0], [32, 8], target_memory=pl.Mem.Mat)
        sbm = pl.load(sb, [0, 0], [4, 256], target_memory=pl.Mem.Mat)
        parent = pl.move(am, pl.Mem.Left)
        other = {second_parent}
        a0 = pl.tile.slice(parent, [32, 128], [0, 0])
        a1 = pl.tile.slice(other, [32, 128], [32, 0])
        b0 = pl.move(bm, pl.Mem.Right)
        sb0 = pl.move(sbm, pl.Mem.RightScale)
        sa0 = pl.tile.extract(sam, 0, 0, [32, 4], target_memory=pl.Mem.LeftScale)
        sa1 = pl.tile.extract(sam, 0, 4, [32, 4], target_memory=pl.Mem.LeftScale)
        acc = pl.matmul_mx(a0, sa0, b0, sb0)
        acc = pl.matmul_mx_acc(acc, a1, sa1, b0, sb0)
        return pl.store(acc, [0, 0], out)
""")
    if share_parent:
        with pytest.raises(
            ValueError, match="Overlapping MX scale extractions cannot share a data allocation"
        ):
            _emit_incore_mlir(program, planner=planner)
    else:
        assert "pto.tmatmul.mx.acc" in _emit_incore_mlir(program, planner=planner)


class TestMxMatmulCodegen:
    @pytest.mark.parametrize("producer", ["pl.transpose(x, 0, 1)", "pl.reshape(x, [64, 16])"])
    def test_vector_only_fp8_producer_preserves_logical_width_for_bf16_add(self, producer):
        program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, x: pl.Tensor[[16, 64], pl.FP8E4M3FN], bias: pl.Tensor[[64, 16], pl.BF16],
             out: pl.Out[pl.Tensor[[64, 16], pl.BF16]]) -> pl.Tensor[[64, 16], pl.BF16]:
        value = {producer}
        return pl.assemble(out, pl.add(pl.cast(value, pl.BF16), bias), [0, 0])
""")
        mlir = _emit_incore_mlir(program)
        add = next(line for line in mlir.splitlines() if "pto.tadd " in line)
        assert "dtype=bf16, rows=64, cols=16," in add

    @pytest.mark.ptoas_compile
    def test_mx_b_dn_gm_windows_lower_to_nn_mat(self, tmp_path):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.AIC)
            def main(self, scale_bytes: pl.Tensor[[10240], pl.FP8E8M0]):
                first = pl.tensor.view(scale_bytes, [2048], offsets=[0])
                tail = pl.tensor.view(scale_bytes, [8192], offsets=[2048])
                first_view = pl.tensor.view(first, [8, 256], layout=pl.MX_B_DN)
                tail_view = pl.tensor.view(tail, [32, 256], layout=pl.MX_B_DN)
                first_nn = pl.load(first_view, [0, 0], [8, 256])
                tail_nn = pl.load(tail_view, [0, 0], [40, 256], valid_shape=[32, 256])
                first_zz = pl.tile.transpose_view(first_nn)
                tail_zz = pl.tile.transpose_view(tail_nn)
                _first = pl.tile.extract(first_zz, 0, 0, [256, 8], target_memory=pl.Mem.LeftScale)
                _tail = pl.tile.extract(tail_zz, 0, 8, [256, 8], target_memory=pl.Mem.LeftScale)

        mlir = _emit_incore_mlir(Program)
        assert mlir.count("#pto.layout<mx_b_dn>") == 4
        assert "!pto.partition_tensor_view<8x256x!pto.f8E8M0>" in mlir
        assert "!pto.partition_tensor_view<32x256x!pto.f8E8M0>" in mlir
        assert mlir.count("pto.textract") == 2
        # The load and its transposed extract source must refer to the same L1 bytes.
        addresses = dict(re.findall(r"(%\S+) = pto\.alloc_tile addr = (%\S+)", mlir))
        loads = re.findall(r"pto\.tload .* outs\((%\S+) :", mlir)
        extracts = re.findall(r"pto\.textract ins\((%[^,]+),", mlir)
        assert len(loads) == len(extracts) == 2
        assert [addresses[name] for name in loads] == [addresses[name] for name in extracts]
        assert "pto::Layout::MX_B_DN" in _assemble_mx(mlir, tmp_path)

    @pytest.mark.ptoas_compile
    def test_nested_mixed_rhs_reaches_codegen(self, tmp_path):
        program = pl.parse_program("""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        a: pl.Tensor[[16, 64], pl.FP8E4M3FN],
        sa: pl.Tensor[[16, 2], pl.FP8E8M0, pl.MX_A_ZZ],
        b_float: pl.Tensor[[64, 32], pl.FP16],
        b_fp8_0: pl.Tensor[[64, 64], pl.FP8E4M3FN],
        b_fp8_1: pl.Tensor[[64, 64], pl.FP8E4M3FN],
        sb: pl.Tensor[[2, 32], pl.FP8E8M0, pl.MX_B_NN],
        flag0: pl.Scalar[pl.INT64],
        flag1: pl.Scalar[pl.INT64],
        ref0: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
        ref1: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
        out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
    ) -> tuple[pl.Tensor[[16, 32], pl.FP32], pl.Tensor[[16, 32], pl.FP32], pl.Tensor[[16, 32], pl.FP32]]:
        panel0 = pl.slice(b_fp8_0, [64, 32], [0, 32])
        panel1 = pl.slice(b_fp8_1, [64, 32], [0, 32])
        ref0 = pl.assemble(ref0, pl.matmul_mx(a, sa, panel0, sb), [0, 0])
        ref1 = pl.assemble(ref1, pl.matmul_mx(a, sa, panel1, sb), [0, 0])
        if flag0 == 0:
            if flag1 == 0:
                inner = pl.yield_(pl.cast(b_float, pl.FP8E4M3FN))
            else:
                inner = pl.yield_(panel0)
            rhs = pl.yield_(inner)
        else:
            rhs = pl.yield_(panel1)
        out = pl.assemble(out, pl.matmul_mx(a, sa, rhs, sb), [0, 0])
        return ref0, ref1, out
""")
        set_backend_type(BackendType.Ascend950)
        with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
            optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
        groups, _ = pto_backend._build_group_mapping(optimized)
        name, members = next(iter(groups.items()))
        mlir, _, _ = pto_backend._generate_pto_bundle(
            ir.Program(members, name, optimized.span),
            skip_ptoas=False,
            memory_planner=passes.MemoryPlanner.PYPTO,
            emit_source_loc=False,
            is_group=True,
        )
        _assemble_mx(mlir, tmp_path)

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize("n", [16, 32])
    @pytest.mark.parametrize("cast_first", [True, False])
    def test_mixed_rhs_if_yields_owned_right_operand(self, n, cast_first, tmp_path):
        # Input to memory inference after tensor lowering: the Mat panel can
        # come directly from GM, while narrowing FP16 runs on the vector lane.
        cast_arm = f"""
            narrow = pl.load(b_float, [0, 0], [64, {n}], target_memory=pl.Mem.Vec)
            boxed = pl.tile.fillpad_expand(narrow, [64, 32])
            active = pl.tile.set_validshape(boxed, 64, {n})
            vec = pl.cast(active, pl.FP8E4M3FN)
            rhs = pl.yield_(vec)"""
        load_arm = f"""
            mat = pl.load(b_fp8, [0, 0], [64, 32], [64, {n}], target_memory=pl.Mem.Mat)
            rhs = pl.yield_(mat)"""
        first, second = (cast_arm, load_arm) if cast_first else (load_arm, cast_arm)
        program = pl.parse_program(f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[16, 64], pl.FP8E4M3FN],
               sa: pl.Tensor[[16, 2], pl.FP8E8M0, pl.MX_A_ZZ],
               b_float: pl.Tensor[[64, {n}], pl.FP16], b_fp8: pl.Tensor[[64, {n}], pl.FP8E4M3FN],
               sb: pl.Tensor[[2, 32], pl.FP8E8M0, pl.MX_B_NN], flag: pl.Scalar[pl.INT64],
               out: pl.Out[pl.Tensor[[16, {n}], pl.FP32]]) -> pl.Tensor[[16, {n}], pl.FP32]:
        if flag == 0:{first}
        else:{second}
        lhs = pl.load(a, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
        lhs_scale = pl.load(sa, [0, 0], [16, 2], target_memory=pl.Mem.Mat)
        rhs_scale = pl.load(sb, [0, 0], [2, 32], [2, {n}], target_memory=pl.Mem.Mat)
        acc = pl.matmul_mx(lhs, lhs_scale, rhs, rhs_scale)
        result = pl.store(acc, [0, 0], out)
        return result
""")
        set_backend_type(BackendType.Ascend950)
        # This is an intermediate Tile IR snapshot. Its two incoming descriptors
        # intentionally differ until this pass runs, as in the normal pipeline.
        with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
            default = PassManager.get_strategy(OptimizationStrategy.Default)
            split = default.pass_names.index("InferTileMemorySpace") + 1
            inferred = program
            for stage in default.passes[:split]:
                inferred = stage(inferred)
        func = next(iter(inferred.functions.values()))
        assert isinstance(func.body, ir.SeqStmts)
        branch = next(stmt for stmt in func.body.stmts if isinstance(stmt, ir.IfStmt))
        for arm in (branch.then_body, branch.else_body):
            tile = arm.yield_values[0].type
            assert isinstance(tile, ir.TileType) and tile.memory_space == pl.Mem.Right
            assert [dim.value for dim in tile.shape if isinstance(dim, ir.ConstInt)] == [64, 32]
            if n != 32:
                assert tile.tile_view is not None
                assert [d.value for d in tile.tile_view.valid_shape if isinstance(d, ir.ConstInt)] == [64, n]

        with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
            remaining = passes.PassPipeline()
            for stage in default.passes[split:]:
                remaining.add_pass(stage)
            optimized = remaining.run(inferred)
        groups, ungrouped = pto_backend._build_group_mapping(optimized)
        assert len(groups) == 1 and not ungrouped
        group_name, members = next(iter(groups.items()))
        grouped = ir.Program(members, group_name, optimized.span)
        mlir, _, _ = pto_backend._generate_pto_bundle(
            grouped,
            skip_ptoas=False,
            memory_planner=passes.MemoryPlanner.PYPTO,
            emit_source_loc=False,
            is_group=True,
        )
        assert mlir.count("pto.tpush_to_aic") == mlir.count("pto.tpop_from_aiv") == 1
        assert mlir.count("pto.tmatmul.mx ") == 1
        _assemble_mx(mlir, tmp_path)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
    @pytest.mark.parametrize("hint", [pl.CachePolicy.NORMAL_FIRST_VICTIM, pl.CachePolicy.NOT_ALLOC_KEEP])
    def test_mx_scale_load_preserves_layout_with_explicit_l2_hint(self, tmp_path, planner, hint):
        if find_ptoas_binary() is None:
            pytest.skip("PTOAS is not available")

        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(self, a_s: pl.Tensor[[128, 8], pl.FP8E8M0, pl.MX_A_ZZ]):
                _ = pl.load(a_s, [0, 0], [16, 2], target_memory=pl.Mem.Mat, cache=hint)

        reset_for_testing()
        set_backend_type(BackendType.Ascend950)
        with passes.PassContext([], memory_planner=planner):
            optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(Program)
        mlir = codegen.PTOCodegen().generate(optimized, emit_tile_addr=planner != passes.MemoryPlanner.PTOAS)
        cpp = pto_backend._compile_pto_module(mlir, "mx_hinted_load", str(tmp_path), planner)
        assert "{layout = #pto.layout<mx_a_zz>}" in mlir
        assert "cache_policy" not in mlir
        expected = "NormalFirstVictim" if hint == pl.CachePolicy.NORMAL_FIRST_VICTIM else "NotAllocKeep"
        assert f"TLOAD<pto::TLoadL2Hint::{expected}>" in cpp
        assert "__pypto_l2_hint" not in cpp

    @pytest.mark.parametrize("dtype, token", [(pl.FP4E2M1X2, "f4E2M1x2"), (pl.FP4E1M2X2, "f4E1M2x2")])
    def test_native_fp4_matmul_keeps_packed_operands(self, dtype, token, monkeypatch, tmp_path):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a: pl.Tensor[[32, 64], dtype],
                sa: pl.Tensor[[32, 4], pl.FP8E8M0, pl.MX_A_ZZ],
                b: pl.Tensor[[64, 64], dtype],
                sb: pl.Tensor[[4, 64], pl.FP8E8M0, pl.MX_B_NN],
                out: pl.Tensor[[32, 64], pl.FP32],
            ):
                a_mat = pl.load(a, [0, 0], [32, 64], target_memory=pl.MemorySpace.Mat)
                b_mat = pl.load(b, [0, 0], [64, 64], target_memory=pl.MemorySpace.Mat)
                lhs = pl.move(a_mat, pl.MemorySpace.Left)
                rhs = pl.move(pl.tile.transpose_view(b_mat), pl.MemorySpace.Right)
                lhs_scale = pl.move(
                    pl.load(sa, [0, 0], [32, 4], target_memory=pl.MemorySpace.Mat), pl.MemorySpace.LeftScale
                )
                rhs_scale = pl.move(
                    pl.load(sb, [0, 0], [4, 64], target_memory=pl.MemorySpace.Mat), pl.MemorySpace.RightScale
                )
                base = pl.matmul_mx(lhs, lhs_scale, rhs, rhs_scale)
                result = pl.matmul_mx_acc(base, lhs, lhs_scale, rhs, rhs_scale)
                pl.store(result, [0, 0], out)

        mlir = _emit_incore_mlir(Program)
        assert "pto.tcvt" not in mlir
        assert f"loc=left, dtype=!pto.{token}, rows=32, cols=128" in mlir
        assert f"loc=right, dtype=!pto.{token}, rows=128, cols=64" in mlir
        assert "loc=acc, dtype=f32, rows=32, cols=64" in mlir
        assert "pto.tmatmul.mx.acc" in mlir
        _assert_fixed_mx_scale_addresses(mlir)

        optimized = _run_default_pipeline(Program).transformed_program
        assert uses_native_fp4_mx(optimized)

        def unsupported():
            raise RuntimeError("missing native FP4 capability")

        monkeypatch.setattr(pto_backend, "check_native_fp4_mx_support", unsupported)

        def generate_bundle(skip_ptoas: bool):
            return pto_backend._generate_pto_bundle(
                optimized,
                skip_ptoas=skip_ptoas,
                memory_planner=passes.MemoryPlanner.PYPTO,
                emit_source_loc=False,
            )

        # IR inspection remains available without an assembler; executable
        # generation must pass the capability gate before producing a bundle.
        generate_bundle(True)
        with pytest.raises(RuntimeError, match="missing native FP4 capability"):
            generate_bundle(False)
        monkeypatch.setattr(pto_backend, "check_native_fp4_mx_support", lambda: None)
        source, _, _ = generate_bundle(False)
        assert "pto.tmatmul.mx.acc" in source
        if find_ptoas_binary() is not None:
            cpp = pto_backend._compile_pto_module(source, "native_fp4", str(tmp_path))
            cpp_dtype = "float4_e2m1x2_t" if dtype == pl.FP4E2M1X2 else "float4_e1m2x2_t"
            assert f"Tile<TileType::Left, {cpp_dtype}, 32, 128," in cpp
            assert f"Tile<TileType::Right, {cpp_dtype}, 128, 64," in cpp
            assert "Tile<TileType::Acc, float, 32, 64," in cpp

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize(
        "planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP, passes.MemoryPlanner.PTOAS]
    )
    @pytest.mark.parametrize(("m", "n"), [(32, 192), (64, 192), (16, 16)])
    @pytest.mark.parametrize("lhs_dtype", [pl.FP4E2M1X2, pl.FP4E1M2X2])
    @pytest.mark.parametrize("rhs_dtype", [pl.FP4E2M1X2, pl.FP4E1M2X2])
    @pytest.mark.parametrize("lhs_layout", [pl.ND, pl.DN])
    @pytest.mark.parametrize("rhs_layout", [pl.ND, pl.DN])
    def test_tensor_native_fp4_matmul(
        self, lhs_dtype, rhs_dtype, lhs_layout, rhs_layout, planner, m, n, tmp_path
    ):
        lhs_rows, lhs_cols = (m // 2, 128) if lhs_layout == pl.DN else (m, 64)
        rhs_rows, rhs_cols = (64, n) if rhs_layout == pl.DN else (128, n // 2)
        lhs_s0, lhs_s1 = (1, lhs_rows) if lhs_layout == pl.DN else (lhs_cols, 1)
        rhs_s0, rhs_s1 = (1, rhs_rows) if rhs_layout == pl.DN else (rhs_cols, 1)

        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a: pl.Tensor[
                    [lhs_rows, lhs_cols], lhs_dtype, pl.TensorView(stride=[lhs_s0, lhs_s1], layout=lhs_layout)
                ],
                sa: pl.Tensor[[m, 4], pl.FP8E8M0, pl.MX_A_ZZ],
                b: pl.Tensor[
                    [rhs_rows, rhs_cols], rhs_dtype, pl.TensorView(stride=[rhs_s0, rhs_s1], layout=rhs_layout)
                ],
                sb: pl.Tensor[[4, n], pl.FP8E8M0, pl.MX_B_NN],
                out: pl.Out[pl.Tensor[[m, n], pl.FP32]],
            ) -> pl.Tensor[[m, n], pl.FP32]:
                out = pl.assemble(out, pl.matmul_mx(a, sa, b, sb), [0, 0])
                return out

        if planner == passes.MemoryPlanner.PTOAS:
            with (
                passes.PassContext([], memory_planner=planner),
                pytest.raises(ValueError, match="MemoryPlanner.PTOAS does not support MX Cube"),
            ):
                ir.compile(Program, backend_type=BackendType.Ascend950, output_dir=str(tmp_path))
            return
        mlir = _emit_incore_mlir(Program, planner=planner)
        lhs_token = "f4E2M1x2" if lhs_dtype == pl.FP4E2M1X2 else "f4E1M2x2"
        rhs_token = "f4E2M1x2" if rhs_dtype == pl.FP4E2M1X2 else "f4E1M2x2"
        assert "pto.tcvt" not in mlir
        assert f"loc=left, dtype=!pto.{lhs_token}, rows={m}, cols=128" in mlir
        assert f"loc=right, dtype=!pto.{rhs_token}, rows=128, cols={n}" in mlir
        assert f"loc=acc, dtype=f32, rows={m}, cols={n}" in mlir
        assert "pto.tmatmul.mx" in mlir
        _assert_fixed_mx_scale_addresses(mlir)
        cpp = _assemble_mx(mlir, tmp_path)
        assert "TMATMUL_MX(" in cpp

    @pytest.mark.parametrize(
        "memory, physical, valid",
        [
            (pl.Mem.Vec, (16, 32), (8, 32)),
            (pl.Mem.Mat, (32, 64), (16, 32)),
            (pl.Mem.Left, (32, 64), (16, 32)),
            (pl.Mem.Right, (64, 64), (8, 64)),
        ],
    )
    def test_fp4_set_validshape_uses_memory_space_units(self, memory, physical, valid):
        carrier_rows = 64 if memory == pl.Mem.Right else 16
        carrier_cols = 64 if memory in (pl.Mem.Mat, pl.Mem.Left) else 32

        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(self):
                created = pl.tile.create(
                    [carrier_rows, carrier_cols], dtype=pl.FP4E2M1X2, target_memory=memory
                )
                pl.set_validshape(created, 8, 32)

        mlir = _emit_incore_mlir(Program)
        alloc = next(line for line in mlir.splitlines() if "pto.alloc_tile" in line and "f4E2M1x2" in line)
        set_valid = next(line for line in mlir.splitlines() if "pto.set_validshape" in line)
        # Vec remains packed; Cube descriptors and their mutable validity use
        # logical units. Storage planning still uses the original IR carriers.
        assert f"valid_row = %c{physical[0]}_index valid_col = %c{physical[1]}_index" in alloc
        assert "v_row=?, v_col=?" in alloc
        assert f", %c{valid[0]}_index, %c{valid[1]}_index :" in set_valid

    def test_fp4_cube_slice_converts_offset_shape_and_validity(self, tmp_path):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(self):
                tile = pl.tile.create([32, 128], dtype=pl.FP4E2M1X2, target_memory=pl.Mem.Mat)
                _ = pl.tile.slice(tile, [16, 128], [16, 0], valid_shape=[8, 64])

        mlir = _emit_incore_mlir(Program)
        view = next(line for line in mlir.splitlines() if "pto.subview" in line)
        # Mat is column-major: rows, row offsets, and valid rows all expand.
        assert "[%c32_index, %c0_index] sizes [32, 128] valid [%c16_index, %c64_index]" in view
        assert "rows=32, cols=128, v_row=16, v_col=64" in view
        if find_ptoas_binary() is not None:
            pto_backend._compile_pto_module(mlir, "fp4_cube_slice", str(tmp_path))

    @pytest.mark.parametrize("dtype", [pl.FP4E2M1X2, pl.FP4E1M2X2])
    @pytest.mark.parametrize("transpose", [False, True])
    def test_fp4_gather_row_converts_only_cube_coordinates(self, dtype, transpose, tmp_path):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(self, src: pl.Tensor[[128, 128], dtype]):
                dst = pl.create_l1([128, 128], dtype, transpose=transpose)
                _ = pl.gather_row(dst, src, [32, 32], [0, 0], [1, 64], transpose=transpose)

        mlir = _emit_incore_mlir(Program)
        if find_ptoas_binary() is not None:
            # This used to fail PTOAS verification: the result type had logical
            # validity, but the subview operands still counted carriers.
            pto_backend._compile_pto_module(mlir, "fp4_gather", str(tmp_path))
        subview = next(line for line in mlir.splitlines() if "pto.subview" in line)
        partition = next(line for line in mlir.splitlines() if "pto.partition_view" in line)
        if transpose:
            assert "[%c32_index, %c64_index] sizes [64, 32] valid [%c64_index, %c2_index]" in subview
            assert "v_row=64, v_col=2" in subview
            assert "sizes = [%c64_index, %c1_index]" in partition
        else:
            assert "[%c64_index, %c32_index] sizes [32, 64] valid [%c2_index, %c64_index]" in subview
            assert "v_row=2, v_col=64" in subview
            assert "sizes = [%c1_index, %c64_index]" in partition

    def test_rejects_ascend910_before_codegen(self):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a: pl.Tensor[[16, 64], pl.FP8E4M3FN],
                a_s: pl.Tensor[[16, 2], pl.FP8E8M0, pl.MX_A_ZZ],
                b: pl.Tensor[[64, 32], pl.FP8E4M3FN],
                b_s: pl.Tensor[[2, 32], pl.FP8E8M0, pl.MX_B_NN],
                out: pl.Tensor[[16, 32], pl.FP32],
            ):
                lhs = pl.move(pl.load(a, [0, 0], [16, 64]), target_memory=pl.Mem.Left)
                lhs_scale = pl.move(
                    pl.load(a_s, [0, 0], [16, 2], target_memory=pl.Mem.Mat),
                    target_memory=pl.Mem.LeftScale,
                )
                rhs = pl.move(pl.load(b, [0, 0], [64, 32]), target_memory=pl.Mem.Right)
                rhs_scale = pl.move(
                    pl.load(b_s, [0, 0], [2, 32], target_memory=pl.Mem.Mat),
                    target_memory=pl.Mem.RightScale,
                )
                pl.store(pl.matmul_mx(lhs, lhs_scale, rhs, rhs_scale), [0, 0], out)

        with pytest.raises(Error, match=r"Backend '910' \(a2a3\): tile\.matmul_mx is not supported"):
            _run_default_pipeline(Program, BackendType.Ascend910)

    @pytest.mark.ptoas_compile
    def test_mx_scale_load_accepts_provable_dynamic_offset(self, tmp_path):
        """Provable MX offsets remain logical; PTOAS performs the physical addressing."""

        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a_s: pl.Tensor[[128, 8], pl.FP8E8M0, pl.MX_A_ZZ],
            ):
                for mt in pl.parallel(128 // 16):
                    row_off = mt * 16
                    for kg in pl.pipeline(2, 8, 2, stage=1):
                        _ = pl.load(a_s, [row_off, kg], [16, 2], target_memory=pl.Mem.Mat)

        mlir = _emit_incore_mlir(Program)
        _assemble_mx(mlir, tmp_path)
        assert "cf.assert" not in mlir
        assert "arith.remui" not in mlir
        assert "arith.floordivsi" not in mlir
        assert "pto.tload" in mlir
        assert "{layout = #pto.layout<mx_a_zz>}" in mlir
        partitions = [line for line in mlir.splitlines() if "partition_view" in line]
        assert any("sizes = [%c16_index, %c2_index]" in line for line in partitions)

    def test_mx_scale_load_preserves_layout_with_a5_bypass(self):
        """A5 NOT_ALLOC_KEEP keeps the MX layout and selects an ISA hint without an offset."""

        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a_s: pl.Tensor[[128, 8], pl.FP8E8M0, pl.MX_A_ZZ],
            ):
                _ = pl.load(
                    a_s, [0, 0], [16, 2], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP
                )

        mlir = _emit_incore_mlir(Program)
        tloads = [line for line in mlir.splitlines() if "pto.tload" in line]
        assert len(tloads) == 1, f"expected one MX scale load:\n{mlir}"
        assert "layout = #pto.layout<mx_a_zz>" in tloads[0]
        assert "cache_policy" not in mlir
        assert "l2_hint = #pto.load_l2_hint<not_alloc_keep>" in tloads[0]

    def test_mx_scale_load_rejects_unprovable_dynamic_offset(self):
        """Unaligned / unprovable dynamic MX offsets fail at LegalizeMxScaleTensorViews."""

        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a_s: pl.Tensor[[128, 8], pl.FP8E8M0, pl.MX_A_ZZ],
                row_off: pl.Scalar[pl.INDEX],
                col_off: pl.Scalar[pl.INDEX],
            ):
                _ = pl.load(a_s, [row_off, col_off], [16, 2], target_memory=pl.Mem.Mat)

        with pytest.raises(ValueError, match=r"MX_A_ZZ.*cannot be proven|multiple of"):
            _emit_incore_mlir(Program)

    @pytest.mark.ptoas_compile
    def test_mx_scale_load_accepts_narrowed_valid_shape(self, tmp_path):
        """Physical shapes stay fractal-aligned; valid_shape may narrow M."""

        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a_s: pl.Tensor[[128, 8], pl.FP8E8M0, pl.MX_A_ZZ],
            ):
                _ = pl.load(
                    a_s,
                    [0, 0],
                    [16, 2],
                    valid_shape=[8, 2],
                    target_memory=pl.Mem.Mat,
                )

        mlir = _emit_incore_mlir(Program)
        _assemble_mx(mlir, tmp_path)
        assert "pto.tload" in mlir
        partitions = [line for line in mlir.splitlines() if "partition_view" in line]
        # Physical TLoad box remains shapes=[16,2] -> one SFractal block row.
        assert any("sizes = [%c16_index, %c2_index]" in line for line in partitions)

    def test_mx_scale_load_rejects_static_misaligned_offset(self):
        with pytest.raises(ValueError, match=r"MX_A_ZZ.*multiple of 16"):

            @pl.program
            class Program:
                @pl.function(type=pl.FunctionType.InCore)
                def main(self, a_s: pl.Tensor[[128, 8], pl.FP8E8M0, pl.MX_A_ZZ]):
                    _ = pl.load(a_s, [8, 0], [16, 2], target_memory=pl.Mem.Mat)

            _emit_incore_mlir(Program)

    def test_mx_scale_load_rejects_static_misaligned_group_offset(self):
        with pytest.raises(ValueError, match=r"MX_A_ZZ.*multiple of 2"):

            @pl.program
            class Program:
                @pl.function(type=pl.FunctionType.InCore)
                def main(self, a_s: pl.Tensor[[128, 8], pl.FP8E8M0, pl.MX_A_ZZ]):
                    _ = pl.load(a_s, [0, 1], [16, 2], target_memory=pl.Mem.Mat)

            _emit_incore_mlir(Program)

    def test_mx_scale_load_floordiv_ks_is_provable(self):
        """Expert-style ``ks = k0 // 32`` must prove group-axis alignment."""

        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a_s: pl.Tensor[[16, 64], pl.FP8E8M0, pl.MX_A_ZZ],
                b_s: pl.Tensor[[64, 32], pl.FP8E8M0, pl.MX_B_NN],
            ):
                for k0 in pl.pipeline(256, 2048, 256, stage=1):
                    ks = k0 // 32
                    _a = pl.load(a_s, [0, ks], [16, 8], target_memory=pl.Mem.Mat)
                    _b = pl.load(b_s, [ks, 0], [8, 32], target_memory=pl.Mem.Mat)

        mlir = _emit_incore_mlir(Program)
        assert "cf.assert" not in mlir
        assert "pto.tload" in mlir
        assert "{layout = #pto.layout<mx_a_zz>}" in mlir
        assert "{layout = #pto.layout<mx_b_nn>}" in mlir

    @pytest.mark.ptoas_compile
    def test_emits_tmatmul_mx_with_paired_scale_addresses(self, tmp_path):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a: pl.Tensor[[128, 64], pl.FP8E4M3FN],
                a_s: pl.Tensor[[128, 2], pl.FP8E8M0, pl.MX_A_ZZ],
                b: pl.Tensor[[64, 64], pl.FP8E4M3FN],
                b_s: pl.Tensor[[2, 64], pl.FP8E8M0, pl.MX_B_NN],
                out: pl.Tensor[[128, 64], pl.FP32],
            ):
                ta = pl.load(a, [0, 0], [128, 64])
                tas = pl.load(a_s, [0, 0], [128, 2])
                tb = pl.load(b, [0, 0], [64, 64])
                tbs = pl.load(b_s, [0, 0], [2, 64])
                c = pl.matmul_mx(ta, tas, tb, tbs)
                pl.store(c, [0, 0], out)

        mlir = _emit_incore_mlir(Program)
        _assemble_mx(mlir, tmp_path)
        assert "pto.tmatmul.mx" in mlir
        _assert_fixed_mx_scale_addresses(mlir)
        assert "loc=scaling" in mlir
        assert "f8E4M3FN" in mlir or "f8E4M3" in mlir
        assert "!pto.f8E8M0" in mlir
        assert "make_tensor_view" in mlir and "#pto.layout<mx_a_zz>" in mlir
        assert "#pto.layout<mx_b_nn>" in mlir
        assert "pto.tload" in mlir
        mx_views = [
            line for line in mlir.splitlines() if "pto.make_tensor_view" in line and "#pto.layout<mx_" in line
        ]
        assert len(mx_views) >= 2
        mx_a_view = next(line for line in mx_views if "mx_a_zz" in line)
        mx_b_view = next(line for line in mx_views if "mx_b_nn" in line)
        assert "shape = [%c128_index, %c2_index]" in mx_a_view
        assert "strides = [%c2_index, %c1_index]" in mx_a_view
        assert "shape = [%c2_index, %c64_index]" in mx_b_view
        assert "strides = [%c64_index, %c1_index]" in mx_b_view

    def test_mx_scale_extract_binds_write_destination(self):
        """Verify that TEXTRACT fills the same bound scale handle the MX matmul reads.

        Binding after the extract can redirect the matmul to an address that the
        extract never filled. Check both the order and the shared destination handle.
        """

        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a: pl.Tensor[[16, 128], pl.FP8E4M3FN],
                a_s: pl.Tensor[[16, 4], pl.FP8E8M0, pl.MX_A_ZZ],
                b: pl.Tensor[[128, 32], pl.FP8E4M3FN],
                b_s: pl.Tensor[[4, 32], pl.FP8E8M0, pl.MX_B_NN],
                out: pl.Tensor[[16, 32], pl.FP32],
            ):
                am = pl.load(a, [0, 0], [16, 128], target_memory=pl.Mem.Mat)
                asm = pl.load(a_s, [0, 0], [16, 4], target_memory=pl.Mem.Mat)
                bm = pl.load(b, [0, 0], [128, 32], target_memory=pl.Mem.Mat)
                bsm = pl.load(b_s, [0, 0], [4, 32], target_memory=pl.Mem.Mat)
                al = pl.tile.extract(am, 0, 64, [16, 64], target_memory=pl.Mem.Left)
                br = pl.tile.extract(bm, 64, 0, [64, 32], target_memory=pl.Mem.Right)
                asl: pl.Tile[[16, 2], pl.FP8E8M0, pl.MemRef("left_scale", slots=2)[1], pl.Mem.LeftScale] = (
                    pl.tile.extract(asm, 0, 2, [16, 2], target_memory=pl.Mem.LeftScale)
                )
                bsr = pl.tile.extract(bsm, 2, 0, [2, 32], target_memory=pl.Mem.RightScale)
                result = pl.matmul_mx(al, asl, br, bsr)
                pl.store(result, [0, 0], out)

        rewritten = passes.insert_mx_scale_addr()(passes.infer_tile_memory_space()(Program))
        rewritten_source = ir.python_print(rewritten)
        assert rewritten_source.count("tile.bind_scale_addr") == 2
        assert rewritten_source.count("tile.extract_into") == 2
        assert "tile.tget_scale_addr(" not in rewritten_source
        ir.assert_structural_equal(rewritten, pl.parse_program(rewritten_source))

        mlir = _emit_incore_mlir(Program)
        lines = mlir.splitlines()
        scale_extracts = [
            i for i, line in enumerate(lines) if "pto.textract" in line and "loc=scaling" in line
        ]
        _assert_fixed_mx_scale_addresses(mlir)
        mx = next(line for line in lines if "pto.tmatmul.mx ins(" in line)
        a, sa, b, sb = mx.split("ins(", 1)[1].split(" :", 1)[0].split(", ")
        assert [lines[i].split(" outs(", 1)[1].split(" :", 1)[0] for i in scale_extracts] == [sa, sb]

    @pytest.mark.ptoas_compile
    def test_nd_backing_alias_emits_logical_mx_views(self, tmp_path):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a: pl.Tensor[[16, 64], pl.FP8E4M3FN],
                a_s: pl.Tensor[[1, 32], pl.FP8E8M0],
                b: pl.Tensor[[64, 32], pl.FP8E4M3FN],
                b_s: pl.Tensor[[1, 64], pl.FP8E8M0],
                out: pl.Tensor[[16, 32], pl.FP32],
            ):
                a_s_mx = pl.tensor.view(a_s, [16, 2], layout=pl.MX_A_ZZ)
                b_s_mx = pl.tensor.view(b_s, [2, 32], layout=pl.MX_B_NN)
                lhs = pl.move(
                    pl.load(a, [0, 0], [16, 64], target_memory=pl.Mem.Mat), target_memory=pl.Mem.Left
                )
                lhs_scale = pl.move(
                    pl.load(a_s_mx, [0, 0], [16, 2], target_memory=pl.Mem.Mat),
                    target_memory=pl.Mem.LeftScale,
                )
                rhs = pl.move(
                    pl.load(b, [0, 0], [64, 32], target_memory=pl.Mem.Mat), target_memory=pl.Mem.Right
                )
                rhs_scale = pl.move(
                    pl.load(b_s_mx, [0, 0], [2, 32], target_memory=pl.Mem.Mat),
                    target_memory=pl.Mem.RightScale,
                )
                pl.store(pl.matmul_mx(lhs, lhs_scale, rhs, rhs_scale), [0, 0], out)

        mlir = _emit_incore_mlir(Program)
        _assemble_mx(mlir, tmp_path)
        mx_views = [
            line for line in mlir.splitlines() if "pto.make_tensor_view" in line and "#pto.layout<mx_" in line
        ]
        assert len(mx_views) == 2
        assert all(line.count("?") == 2 for line in mx_views)
        assert any("#pto.layout<mx_a_zz>" in line for line in mx_views)
        assert any("#pto.layout<mx_b_nn>" in line for line in mx_views)

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize("axis", [0, 1])
    @pytest.mark.parametrize("dtype", [pl.FP8E4M3FN, pl.FP8E5M2, pl.FP4E2M1X2])
    def test_tensor_quant_mx_returns_payload_and_packed_scale(self, axis, dtype, tmp_path):
        rows = 16 if axis == 1 else (64 if dtype == pl.FP4E2M1X2 else 32)
        src_dtype = pl.BF16 if dtype == pl.FP4E2M1X2 else pl.FP32
        payload_rows, payload_cols = (rows, 64) if axis == 1 else (64, rows)
        if dtype == pl.FP4E2M1X2:
            payload_cols //= 2
        scale_shape = (rows, 2) if axis == 1 else (2, rows)
        scale_layout = pl.MX_A_ZZ if axis == 1 else pl.MX_B_NN

        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                src: pl.Tensor[[rows, 64], src_dtype],
                data_out: pl.Out[pl.Tensor[[payload_rows, payload_cols], dtype]],
                scale_out: pl.Out[pl.Tensor[scale_shape, pl.FP8E8M0, scale_layout]],
            ) -> tuple[
                pl.Tensor[[payload_rows, payload_cols], dtype],
                pl.Tensor[scale_shape, pl.FP8E8M0, scale_layout],
            ]:
                data, scale = pl.quant_mx(src, group_axis=axis, dtype=dtype)
                data_out = pl.assemble(data_out, data, [0, 0])
                pl.assemble(scale_out, scale, [0, 0])
                return data_out, scale_out

        pipeline = _run_default_pipeline(Program, planner=passes.MemoryPlanner.PTOAS)
        assert pipeline.memory_planner == passes.MemoryPlanner.PTOAS
        optimized = pipeline.transformed_program
        kernel = next(func for func in optimized.functions.values() if ir.is_incore_type(func.func_type))
        scale_params = [
            param.type
            for param in kernel.params
            if isinstance(param.type, ir.TensorType) and param.type.dtype == pl.FP8E8M0
        ]
        (scale_type,) = scale_params
        assert isinstance(scale_type, ir.TensorType) and scale_type.tensor_view is not None
        assert scale_type.tensor_view.layout == scale_layout
        assert tuple(dim.value for dim in scale_type.shape if isinstance(dim, ir.ConstInt)) == scale_shape
        mlir = _emit_incore_mlir(Program)
        cpp = _assemble_mx(mlir, tmp_path, require_native_views=False)
        # The packed public GM view is metadata-only in this kernel; TSTORE
        # uses the flat backing bytes, not an MX-layout GlobalTensor.
        assert "TSTORE" in cpp and "pto::Layout::ND" in cpp
        stores = [line for line in mlir.splitlines() if "pto.tstore" in line and "!pto.f8E8M0" in line]
        assert len(stores) == 1
        assert "slayout=none_box" in stores[0]
        assert f"!pto.partition_tensor_view<1x{rows * 2}x!pto.f8E8M0>" in stores[0]
        assert f"#pto.layout<{'mx_a_zz' if axis == 1 else 'mx_b_nn'}>" in mlir

    @pytest.mark.ptoas_compile
    def test_full_quant_mx_scale_store_to_explicit_output(self, tmp_path):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self, src: pl.Tensor[[32, 128], pl.BF16], out: pl.Tensor[[32, 4], pl.FP8E8M0, pl.MX_A_ZZ]
            ):
                _data, scale = pl.quant_mx(pl.load(src, [0, 0], [32, 128]), group_axis=1)
                pl.store(scale, [0, 0], out)

        mlir = _emit_incore_mlir(Program)
        _assemble_mx(mlir, tmp_path, require_native_views=False)
        stores = [line for line in mlir.splitlines() if "pto.tstore" in line and "!pto.f8E8M0" in line]
        assert len(stores) == 1
        assert "!pto.partition_tensor_view<1x128x!pto.f8E8M0>" in stores[0]

    @pytest.mark.ptoas_compile
    def test_partial_quant_mx_scale_store_preserves_native_layout_diagnostic(self, tmp_path):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self, src: pl.Tensor[[16, 64], pl.FP16], out: pl.Tensor[[32, 2], pl.FP8E8M0, pl.MX_A_ZZ]
            ):
                _data, scale = pl.quant_mx(pl.load(src, [0, 0], [16, 64]), group_axis=1)
                pl.store(scale, [16, 0], out)

        mlir = _emit_incore_mlir(Program)
        # A subset of a packed tensor need not be contiguous. Do not silently
        # treat a partial window as a full ND byte-buffer write.
        with pytest.raises(RuntimeError, match="expects A5 vec tstore src layout"):
            _assemble_mx(mlir, tmp_path)

    @pytest.mark.parametrize("cast_layout", [None, pl.NZ], ids=["nd", "fused-nz"])
    def test_mxfp4_times_mxfp8_uses_explicit_lhs_cast(self, cast_layout):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a: pl.Tensor[[128, 32], pl.FP4E2M1X2],
                a_s: pl.Tensor[[128, 2], pl.FP8E8M0, pl.MX_A_ZZ],
                b: pl.Tensor[[64, 64], pl.FP8E4M3FN],
                b_s: pl.Tensor[[2, 64], pl.FP8E8M0, pl.MX_B_NN],
                out: pl.Tensor[[128, 64], pl.FP32],
            ):
                ta = pl.cast(pl.load(a, [0, 0], [128, 32]), pl.FP8E4M3FN, layout=cast_layout)
                tas = pl.load(a_s, [0, 0], [128, 2])
                tb = pl.load(b, [0, 0], [64, 64])
                tbs = pl.load(b_s, [0, 0], [2, 64])
                pl.store(pl.matmul_mx(ta, tas, tb, tbs), [0, 0], out)

        assert not uses_native_fp4_mx(_run_default_pipeline(Program).transformed_program)
        mlir = _emit_incore_mlir(Program)
        # E2M1 now widens exactly in one pass. The explicit NZ destination
        # also removes the layout-only Vec move before the MX peer transfer.
        assert mlir.count("pto.tcvt") == 1
        vec_allocs = [line for line in mlir.splitlines() if "pto.alloc_tile" in line and "loc=vec" in line]
        assert all("dtype=bf16" not in line and "dtype=f32" not in line for line in vec_allocs)
        vec_layout_moves = [
            line for line in mlir.splitlines() if "pto.tmov" in line and line.count("loc=vec") == 2
        ]
        assert len(vec_layout_moves) == (1 if cast_layout is None else 0)
        assert "dtype=!pto.f4E2M1x2, rows=128, cols=32" in mlir
        assert "pto.tmatmul.mx" in mlir
        _assert_fixed_mx_scale_addresses(mlir)

    @pytest.mark.parametrize("dtype", [pl.INT4, pl.UINT4, pl.HF4])
    def test_a2a3_rejects_all_four_bit_incore_abis(self, dtype):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                src: pl.Tensor[[16, 64], dtype],
                out: pl.Tensor[[16, 64], dtype],
            ):
                pl.store(pl.load(src, [0, 0], [16, 64]), [0, 0], out)

        with pytest.raises(Error, match=r"(?:4-bit )?dtype .*not supported.*a2a3"):
            _emit_incore_mlir(Program, BackendType.Ascend910)

    @pytest.mark.parametrize("dtype", [pl.INT4, pl.UINT4, pl.HF4])
    def test_a5_rejects_non_fp4_four_bit_incore_abis(self, dtype):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                src: pl.Tensor[[16, 64], dtype],
                out: pl.Tensor[[16, 64], dtype],
            ):
                pl.store(pl.load(src, [0, 0], [16, 64]), [0, 0], out)

        with pytest.raises(Error, match=r"4-bit dtype.*not supported.*a5.*packed FP4E2M1X2"):
            _emit_incore_mlir(Program)

    @pytest.mark.parametrize(
        "compile_with_ptoas", [False, pytest.param(True, marks=pytest.mark.ptoas_compile)]
    )
    def test_matmul_mx_acc_ins_equals_outs(self, tmp_path, compile_with_ptoas):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a: pl.Tensor[[16, 64], pl.FP8E4M3FN],
                a_s: pl.Tensor[[16, 2], pl.FP8E8M0, pl.MX_A_ZZ],
                b: pl.Tensor[[64, 32], pl.FP8E4M3FN],
                b_s: pl.Tensor[[2, 32], pl.FP8E8M0, pl.MX_B_NN],
                out: pl.Tensor[[16, 32], pl.FP32],
            ):
                lhs = pl.move(
                    pl.load(a, [0, 0], [16, 64], target_memory=pl.Mem.Mat), target_memory=pl.Mem.Left
                )
                lhs_scale = pl.move(
                    pl.load(a_s, [0, 0], [16, 2], target_memory=pl.Mem.Mat),
                    target_memory=pl.Mem.LeftScale,
                )
                rhs = pl.move(
                    pl.load(b, [0, 0], [64, 32], target_memory=pl.Mem.Mat), target_memory=pl.Mem.Right
                )
                rhs_scale = pl.move(
                    pl.load(b_s, [0, 0], [2, 32], target_memory=pl.Mem.Mat),
                    target_memory=pl.Mem.RightScale,
                )
                acc = pl.matmul_mx(lhs, lhs_scale, rhs, rhs_scale)
                result = pl.matmul_mx_acc(acc, lhs, lhs_scale, rhs, rhs_scale)
                pl.store(result, [0, 0], out)

        mlir = _emit_incore_mlir(Program)
        # Reuse unchanged bindings: a second bind would hoist across the first
        # MX consumer and is rejected by PTOAS v0.70 (PTOAS #1691).
        _assert_fixed_mx_scale_addresses(mlir)
        acc_line = next(line for line in mlir.splitlines() if "pto.tmatmul.mx.acc" in line)
        ins_acc = acc_line.split("ins(", 1)[1].split(",", 1)[0].strip()
        outs_acc = acc_line.split("outs(", 1)[1].split(":", 1)[0].strip()
        assert ins_acc == outs_acc

        if compile_with_ptoas:
            # PTOAS #1691: v0.70 rejects the second binding after the first MX
            # consumer. Compile with the installed release so a toolchain bump
            # cannot pass solely on textual IR checks or an unreleased repair.
            if find_ptoas_binary() is None:
                pytest.skip("PTOAS is not available")
            cpp = pto_backend._compile_pto_module(mlir, "main", str(tmp_path))
            # Base and accumulating forms use two overloads of TMATMUL_MX.
            assert cpp.count("TMATMUL_MX(") == 2

    @pytest.mark.ptoas_compile
    def test_mx_view_preserves_aligned_logical_offsets(self, tmp_path):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a: pl.Tensor[[32, 128], pl.FP8E4M3FN],
                a_s: pl.Tensor[[32, 4], pl.FP8E8M0, pl.MX_A_ZZ],
                b: pl.Tensor[[128, 32], pl.FP8E4M3FN],
                b_s: pl.Tensor[[4, 32], pl.FP8E8M0, pl.MX_B_NN],
                out: pl.Tensor[[16, 32], pl.FP32],
            ):
                lhs = pl.move(
                    pl.load(a, [16, 64], [16, 64], target_memory=pl.Mem.Mat), target_memory=pl.Mem.Left
                )
                lhs_scale = pl.move(
                    pl.load(a_s, [16, 2], [16, 2], target_memory=pl.Mem.Mat),
                    target_memory=pl.Mem.LeftScale,
                )
                rhs = pl.move(
                    pl.load(b, [64, 0], [64, 32], target_memory=pl.Mem.Mat), target_memory=pl.Mem.Right
                )
                rhs_scale = pl.move(
                    pl.load(b_s, [2, 0], [2, 32], target_memory=pl.Mem.Mat),
                    target_memory=pl.Mem.RightScale,
                )
                pl.store(pl.matmul_mx(lhs, lhs_scale, rhs, rhs_scale), [0, 0], out)

        mlir = _emit_incore_mlir(Program)
        _assemble_mx(mlir, tmp_path)
        partitions = [
            line for line in mlir.splitlines() if "partition_view" in line and "!pto.f8E8M0" in line
        ]
        assert any("offsets = [%c16_index, %c2_index]" in line for line in partitions)
        assert any("offsets = [%c2_index, %c0_index]" in line for line in partitions)

    def test_matmul_mx_bias_emits_pto_op(self):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a: pl.Tensor[[16, 64], pl.FP8E4M3FN],
                a_s: pl.Tensor[[16, 2], pl.FP8E8M0, pl.MX_A_ZZ],
                b: pl.Tensor[[64, 32], pl.FP8E4M3FN],
                b_s: pl.Tensor[[2, 32], pl.FP8E8M0, pl.MX_B_NN],
                bias: pl.Tensor[[1, 32], pl.FP32],
                out: pl.Tensor[[16, 32], pl.FP32],
            ):
                lhs = pl.move(
                    pl.load(a, [0, 0], [16, 64], target_memory=pl.Mem.Mat), target_memory=pl.Mem.Left
                )
                lhs_scale = pl.move(
                    pl.load(a_s, [0, 0], [16, 2], target_memory=pl.Mem.Mat),
                    target_memory=pl.Mem.LeftScale,
                )
                rhs = pl.move(
                    pl.load(b, [0, 0], [64, 32], target_memory=pl.Mem.Mat), target_memory=pl.Mem.Right
                )
                rhs_scale = pl.move(
                    pl.load(b_s, [0, 0], [2, 32], target_memory=pl.Mem.Mat),
                    target_memory=pl.Mem.RightScale,
                )
                bias_mat = pl.move(
                    pl.load(bias, [0, 0], [1, 32], target_memory=pl.Mem.Mat),
                    target_memory=pl.Mem.Mat,
                    blayout=pl.TileLayout.col_major,
                    slayout=pl.TileLayout.row_major,
                )
                bias_tile = pl.move(bias_mat, target_memory=pl.Mem.Bias)
                result = pl.matmul_mx_bias(lhs, lhs_scale, rhs, rhs_scale, bias_tile)
                pl.store(result, [0, 0], out)

        mlir = _emit_incore_mlir(Program)
        assert "pto.tmatmul.mx.bias" in mlir
        _assert_fixed_mx_scale_addresses(mlir)

    @pytest.mark.parametrize(("lhs_dtype", "rhs_dtype"), _MX_FP8_PAIRS)
    @pytest.mark.parametrize(
        "compile_with_ptoas", [False, pytest.param(True, marks=pytest.mark.ptoas_compile)]
    )
    @pytest.mark.parametrize("n", [16, 32, 48])
    def test_every_fp8_pair_emits_its_own_operand_dtypes(
        self, tmp_path, compile_with_ptoas, lhs_dtype, rhs_dtype, n
    ):
        """Each MX FP8 pair reaches PTOAS with per-side dtypes on data, scale-addr and matmul.

        Operand placement is left to the compiler (no hand-written ``pl.move``), which
        is the form the ``matmul_mx`` family is documented to accept and the only one
        whose Bias staging PTOAS lowers.
        """

        rhs_layout = pl.DN if n % 32 else pl.ND
        rhs_s0, rhs_s1 = (1, 64) if rhs_layout == pl.DN else (n, 1)

        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a: pl.Tensor[[16, 64], lhs_dtype],
                a_s: pl.Tensor[[16, 2], pl.FP8E8M0, pl.MX_A_ZZ],
                b: pl.Tensor[[64, n], rhs_dtype, pl.TensorView(stride=[rhs_s0, rhs_s1], layout=rhs_layout)],
                b_s: pl.Tensor[[2, n], pl.FP8E8M0, pl.MX_B_NN],
                bias: pl.Tensor[[1, n], pl.FP32],
                out: pl.Tensor[[16, n], pl.FP32],
                out_acc: pl.Tensor[[16, n], pl.FP32],
                out_bias: pl.Tensor[[16, n], pl.FP32],
            ):
                lhs = pl.load(a, [0, 0], [16, 64])
                lhs_scale = pl.load(a_s, [0, 0], [16, 2])
                rhs = pl.load(b, [0, 0], [64, n])
                rhs_scale = pl.load(b_s, [0, 0], [2, n])
                bias_tile = pl.load(bias, [0, 0], [1, n])
                base = pl.matmul_mx(lhs, lhs_scale, rhs, rhs_scale)
                pl.store(base, [0, 0], out)
                pl.store(pl.matmul_mx_acc(base, lhs, lhs_scale, rhs, rhs_scale), [0, 0], out_acc)
                pl.store(pl.matmul_mx_bias(lhs, lhs_scale, rhs, rhs_scale, bias_tile), [0, 0], out_bias)

        mlir = _emit_incore_mlir(Program)
        lhs_pto = _PTO_FP8_SPELLING[lhs_dtype]
        rhs_pto = _PTO_FP8_SPELLING[rhs_dtype]
        assert f"loc=left, dtype={lhs_pto}," in mlir
        assert f"loc=right, dtype={rhs_pto}," in mlir
        _assert_fixed_mx_scale_addresses(mlir)
        for pto_op in ("pto.tmatmul.mx ", "pto.tmatmul.mx.acc ", "pto.tmatmul.mx.bias "):
            line = next(line for line in mlir.splitlines() if pto_op in line)
            assert f"loc=left, dtype={lhs_pto}," in line
            assert f"loc=right, dtype={rhs_pto}, rows=64, cols={n}" in line
            assert "loc=acc, dtype=f32," in line
        assert "loc=bias, dtype=f32," in mlir

        if compile_with_ptoas:
            cpp = _assemble_mx(mlir, tmp_path)
            assert f"Tile<TileType::Left, {_ISA_FP8_SPELLING[lhs_dtype]}" in cpp
            assert f"Tile<TileType::Right, {_ISA_FP8_SPELLING[rhs_dtype]}" in cpp
            # base + acc + bias all lower to TMATMUL_MX overloads.
            assert cpp.count("TMATMUL_MX(") == 3

    @pytest.mark.parametrize(("lhs_dtype", "rhs_dtype"), _MX_FP8_PAIRS)
    @pytest.mark.parametrize(
        "compile_with_ptoas", [False, pytest.param(True, marks=pytest.mark.ptoas_compile)]
    )
    @pytest.mark.parametrize(
        ("n", "rhs_layout"), [(16, pl.ND), (16, pl.DN), (48, pl.ND), (48, pl.DN), (96, pl.ND)]
    )
    def test_tensor_matmul_mx_emits_per_side_operand_dtypes(
        self, tmp_path, compile_with_ptoas, lhs_dtype, rhs_dtype, n, rhs_layout
    ):
        """The Tensor dispatch reaches PTOAS with each operand's own FP8 format.

        Written on the Tensor surface (GM tensors straight into ``pl.matmul_mx``, no
        ``pl.load`` / ``pl.move``): ``ConvertTensorToTileOps`` synthesizes the operand
        loads, so this covers the whole Tensor path rather than the tile op alone.
        """
        m, k = 32, 256
        groups = k // 32
        rhs_s0, rhs_s1 = (1, k) if rhs_layout == pl.DN else (n, 1)
        physical_n = (n + 31) // 32 * 32

        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a: pl.Tensor[[m, k], lhs_dtype],
                a_s: pl.Tensor[[m, groups], pl.FP8E8M0, pl.MX_A_ZZ],
                b: pl.Tensor[[k, n], rhs_dtype, pl.TensorView(stride=[rhs_s0, rhs_s1], layout=rhs_layout)],
                b_s: pl.Tensor[[groups, n], pl.FP8E8M0, pl.MX_B_NN],
                out_out: pl.Out[pl.Tensor[[m, n], pl.FP32]],
            ) -> pl.Tensor[[m, n], pl.FP32]:
                out: pl.Tensor[[m, n], pl.FP32] = pl.matmul_mx(a, a_s, b, b_s)
                out_out = pl.assemble(out_out, out, [0, 0])
                return out_out

        mlir = _emit_incore_mlir(Program)
        lhs_pto = _PTO_FP8_SPELLING[lhs_dtype]
        rhs_pto = _PTO_FP8_SPELLING[rhs_dtype]
        matmul = next(line for line in mlir.splitlines() if "pto.tmatmul.mx " in line)
        # The two emitted data tile_bufs each carry the dtype their Tensor declared.
        assert f"loc=left, dtype={lhs_pto}, rows={m}, cols={k}" in matmul
        rhs_desc = f"loc=right, dtype={rhs_pto}, rows={k}, cols={physical_n},"
        scale_desc = f"loc=scaling, dtype=!pto.f8E8M0, rows={groups}, cols={physical_n},"
        assert rhs_desc in matmul
        assert f"loc=scaling, dtype=!pto.f8E8M0, rows={m}, cols={groups}" in matmul
        assert scale_desc in matmul
        for desc, rows in ((rhs_desc, k), (scale_desc, groups)):
            alloc = next(line for line in mlir.splitlines() if "pto.alloc_tile" in line and desc in line)
            assert f"valid_row = %c{rows}_index valid_col = %c{n}_index" in alloc
        assert "loc=acc, dtype=f32," in matmul
        _assert_fixed_mx_scale_addresses(mlir)
        # Scale operands keep their MX GM layouts through the synthesized loads.
        assert "#pto.layout<mx_a_zz>" in mlir
        assert "#pto.layout<mx_b_nn>" in mlir
        if physical_n != n:
            assert f"sizes = [%c{groups}_index, %c{n}_index]" in mlir

        if compile_with_ptoas:
            cpp = _assemble_mx(mlir, tmp_path)
            assert f"Tile<TileType::Left, {_ISA_FP8_SPELLING[lhs_dtype]}" in cpp
            assert f"Tile<TileType::Right, {_ISA_FP8_SPELLING[rhs_dtype]}" in cpp
            assert cpp.count("TMATMUL_MX(") == 1

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize("n", [16, 48])
    @pytest.mark.parametrize("rhs_dtype", [pl.FP8E4M3FN, pl.FP8E5M2])
    def test_tensor_matmul_mx_boxes_cast_rhs(self, n, rhs_dtype, tmp_path):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a: pl.Tensor[[16, 64], pl.FP8E4M3FN],
                a_s: pl.Tensor[[16, 2], pl.FP8E8M0, pl.MX_A_ZZ],
                b: pl.Tensor[[64, n], pl.FP16],
                b_s: pl.Tensor[[2, n], pl.FP8E8M0, pl.MX_B_NN],
                out: pl.Out[pl.Tensor[[16, n], pl.FP32]],
            ) -> pl.Tensor[[16, n], pl.FP32]:
                return pl.assemble(out, pl.matmul_mx(a, a_s, pl.cast(b, rhs_dtype), b_s), [0, 0])

        physical_n = (n + 31) // 32 * 32
        pipeline = _run_default_pipeline(Program)
        optimized = pipeline.transformed_program
        groups, ungrouped = pto_backend._build_group_mapping(optimized)
        assert len(groups) == 1
        assert not ungrouped
        group_name, members = next(iter(groups.items()))
        grouped = ir.Program(members, group_name, optimized.span)
        mlir, _, _ = pto_backend._generate_pto_bundle(
            grouped,
            skip_ptoas=False,
            memory_planner=pipeline.memory_planner,
            emit_source_loc=False,
            is_group=True,
        )
        matmul = next(line for line in mlir.splitlines() if "pto.tmatmul.mx " in line)
        assert f"loc=right, dtype={_PTO_FP8_SPELLING[rhs_dtype]}, rows=64, cols={physical_n}" in matmul
        assert f"loc=scaling, dtype=!pto.f8E8M0, rows=2, cols={physical_n}" in matmul
        _assemble_mx(mlir, tmp_path)

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize("n", [16, 48])
    @pytest.mark.parametrize(
        "producer",
        [
            "fp4_cast",
            "fp4_other",
            "fp4_slice",
            "fp8_cast",
            "fp8_reverse",
            "transpose",
            "transpose_e5",
            "reshape",
            "reshape_vec",
            "reshape_vec_e5",
            "reshape_padded_vec",
            "load",
        ],
    )
    def test_tensor_matmul_mx_boxes_rhs_producer_geometry(self, n, producer, tmp_path):
        # Every producer must emit its own legal descriptors before the MX
        # bridge reconciles the data and scale panels' physical N.
        shape, dtype, expression = {
            "fp4_cast": ([64, n // 2], "FP4E2M1X2", "pl.cast(b, pl.FP8E4M3FN)"),
            "fp4_other": ([64, n // 2], "FP4E1M2X2", "pl.cast(b, pl.FP8E4M3FN)"),
            "fp4_slice": (
                [64, 32],
                "FP4E2M1X2",
                f"pl.cast(pl.slice(b, [64, {n // 2}], [0, 0]), pl.FP8E4M3FN)",
            ),
            "fp8_cast": ([64, n], "FP8E5M2", "pl.cast(b, pl.FP8E4M3FN)"),
            "fp8_reverse": ([64, n], "FP8E4M3FN", "pl.cast(b, pl.FP8E5M2)"),
            "transpose": ([n, 64], "FP8E4M3FN", "pl.transpose(b, 0, 1)"),
            "transpose_e5": ([n, 64], "FP8E5M2", "pl.transpose(b, 0, 1)"),
            "reshape": ([32, 2 * n], "FP8E4M3FN", f"pl.reshape(b, [64, {n}])"),
            "reshape_vec": (
                [32, 2 * n],
                "FP16",
                f"pl.reshape(pl.cast(b, pl.FP8E4M3FN), [64, {n}])",
            ),
            "reshape_vec_e5": (
                [32, 2 * n],
                "FP16",
                f"pl.reshape(pl.cast(b, pl.FP8E5M2), [64, {n}])",
            ),
            "reshape_padded_vec": (
                [128, n // 2],
                "FP16",
                f"pl.reshape(pl.cast(b, pl.FP8E4M3FN), [64, {n}])",
            ),
            "load": ([64, n], "FP8E4M3FN", "b"),
        }[producer]
        program = pl.parse_program(
            f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self,
        a: pl.Tensor[[16, 64], pl.FP8E4M3FN],
        a_s: pl.Tensor[[16, 2], pl.FP8E8M0, pl.MX_A_ZZ],
        b: pl.Tensor[{shape}, pl.{dtype}],
        b_s: pl.Tensor[[2, {n}], pl.FP8E8M0, pl.MX_B_NN],
        out: pl.Out[pl.Tensor[[16, {n}], pl.FP32]],
    ) -> pl.Tensor[[16, {n}], pl.FP32]:
        rhs = {expression}
        return pl.assemble(out, pl.matmul_mx(a, a_s, rhs, b_s), [0, 0])
"""
        )
        pipeline = _run_default_pipeline(program)
        optimized = pipeline.transformed_program
        groups, ungrouped = pto_backend._build_group_mapping(optimized)
        if groups:
            assert len(groups) == 1 and not ungrouped
            group_name, members = next(iter(groups.items()))
            grouped = ir.Program(members, group_name, optimized.span)
            mlir, _, _ = pto_backend._generate_pto_bundle(
                grouped,
                skip_ptoas=False,
                memory_planner=pipeline.memory_planner,
                emit_source_loc=False,
                is_group=True,
            )
        else:
            mlir = _emit_incore_mlir(program)
        physical_n = (n + 31) // 32 * 32
        matmul = next(line for line in mlir.splitlines() if "pto.tmatmul.mx " in line)
        rhs_spelling = (
            "f8E5M2" if producer in ("fp8_reverse", "transpose_e5", "reshape_vec_e5") else "f8E4M3FN"
        )
        rhs_desc = f"loc=right, dtype={rhs_spelling}, rows=64, cols={physical_n},"
        scale_desc = f"loc=scaling, dtype=!pto.f8E8M0, rows=2, cols={physical_n},"
        assert rhs_desc in matmul and scale_desc in matmul
        for desc, rows in ((rhs_desc, 64), (scale_desc, 2)):
            alloc = next(line for line in mlir.splitlines() if "pto.alloc_tile" in line and desc in line)
            assert f"valid_row = %c{rows}_index valid_col = %c{n}_index" in alloc
        for line in mlir.splitlines():
            if "pto.alloc_tile" in line and (
                "loc=vec, dtype=f8E" in line or "loc=vec, dtype=!pto.f4" in line
            ):
                match = re.search(r"cols=(\d+),", line)
                assert match is not None
                # Vec FP4 extents count byte carriers, so ISA storage alignment
                # is 32 carriers even when the assembler would accept 16.
                assert int(match.group(1)) % 32 == 0
        if producer.startswith("transpose"):
            trans = next(line for line in mlir.splitlines() if "pto.ttrans " in line)
            assert f"dtype=i8, rows=64, cols={physical_n}," in trans
        if producer.startswith("reshape_"):
            assert "pto.tgather " in mlir
        _assemble_mx(mlir, tmp_path)

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize("n", [16, 32, 48])
    @pytest.mark.parametrize("source", ["gm", "cast", "slice"])
    @pytest.mark.parametrize("case", ["transpose", "transpose_wide_add", "reshape", "identity", "byte_add"])
    @pytest.mark.parametrize("mx_first", [True, False])
    def test_tensor_matmul_mx_shared_rhs_logical_consumers(self, n, source, case, mx_first, tmp_path):
        # Matrix and vector consumers need separate physical layouts for one
        # logical value, regardless of whether the value is in GM or on chip.
        source_dtype = "FP16" if source == "cast" else "FP8E4M3FN"
        rhs = {"gm": "b", "cast": "pl.cast(b, pl.FP8E4M3FN)", "slice": f"pl.slice(b, [64, {n}], [1, 0])"}[
            source
        ]
        shape, dtype, expression = {
            "transpose": ([n, 64], "FP8E4M3FN", "pl.transpose(rhs, 0, 1)"),
            "transpose_wide_add": ([n, 64], "FP16", "pl.add(pl.cast(pl.transpose(rhs, 0, 1), pl.FP16), c)"),
            "reshape": ([32, 2 * n], "FP8E4M3FN", f"pl.reshape(rhs, [32, {2 * n}])"),
            "identity": ([64, n], "FP8E4M3FN", f"pl.reshape(rhs, [64, {n}])"),
            "byte_add": ([64, n], "INT8", "pl.add(pl.reinterpret_view(rhs, pl.INT8), c)"),
        }[case]
        c_param = f"c: pl.Tensor[{shape}, pl.{dtype}]," if case.endswith("add") else ""
        statements = ("mx = pl.matmul_mx(a, a_s, rhs, b_s)", f"other = {expression}")
        if not mx_first:
            statements = statements[::-1]
        body = "\n        ".join(statements)
        program = pl.parse_program(
            f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self,
        a: pl.Tensor[[16, 64], pl.FP8E4M3FN],
        a_s: pl.Tensor[[16, 2], pl.FP8E8M0, pl.MX_A_ZZ],
        b: pl.Tensor[[{65 if source == "slice" else 64}, {n}], pl.{source_dtype}],
        b_s: pl.Tensor[[2, {n}], pl.FP8E8M0, pl.MX_B_NN],
        {c_param}
        mx_out: pl.Out[pl.Tensor[[16, {n}], pl.FP32]],
        vec_out: pl.Out[pl.Tensor[{shape}, pl.{dtype}]],
    ) -> tuple[pl.Tensor[[16, {n}], pl.FP32], pl.Tensor[{shape}, pl.{dtype}]]:
        rhs = {rhs}
        {body}
        return pl.assemble(mx_out, mx, [0, 0]), pl.assemble(vec_out, other, [0, 0])
"""
        )
        pipeline = _run_default_pipeline(program)
        optimized = pipeline.transformed_program
        groups, ungrouped = pto_backend._build_group_mapping(optimized)
        assert len(groups) == 1 and not ungrouped
        name, members = next(iter(groups.items()))
        grouped = ir.Program(members, name, optimized.span)
        mlir, _, _ = pto_backend._generate_pto_bundle(
            grouped,
            skip_ptoas=False,
            memory_planner=pipeline.memory_planner,
            emit_source_loc=False,
            is_group=True,
        )
        physical_n = (n + 31) // 32 * 32
        matmul = next(line for line in mlir.splitlines() if "pto.tmatmul.mx " in line)
        assert f"loc=right, dtype=f8E4M3FN, rows=64, cols={physical_n}," in matmul
        assert f"loc=scaling, dtype=!pto.f8E8M0, rows=2, cols={physical_n}," in matmul
        for line in mlir.splitlines():
            if "pto.alloc_tile" in line and ("loc=vec, dtype=f8E" in line or "loc=vec, dtype=i8" in line):
                match = re.search(r"cols=(\d+),", line)
                assert match is not None and int(match.group(1)) % 32 == 0
        if case.startswith("transpose"):
            trans = next(line for line in mlir.splitlines() if "pto.ttrans " in line)
            assert "dtype=i8" in trans
        out_spelling = {"FP8E4M3FN": "f8E4M3FN", "FP16": "f16", "INT8": "i8"}[dtype]
        store = next(line for line in mlir.splitlines() if "pto.tstore " in line and "%vec_out" in line)
        assert f"!pto.partition_tensor_view<{shape[0]}x{shape[1]}x{out_spelling}>" in store
        if case == "byte_add":
            add = next(line for line in mlir.splitlines() if "pto.tadd " in line)
            assert f"dtype=i8, rows=64, cols={physical_n}," in add
        if case == "reshape" and source != "gm" and n != 32:
            assert "pto.tgather " in mlir
        if case == "reshape" and source == "gm":
            assert "pto.tgather " not in mlir
        _assemble_mx(mlir, tmp_path)

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize("n", [16, 48])
    @pytest.mark.parametrize("case", ["conditional", "for", "while", "shared", "reshape_source"])
    def test_tensor_matmul_mx_cast_rhs_other_consumers(self, n, case, tmp_path):
        if case == "conditional":

            @pl.program
            class Program:
                @pl.function(type=pl.FunctionType.InCore)
                def main(
                    self,
                    a: pl.Tensor[[16, 64], pl.FP8E4M3FN],
                    a_s: pl.Tensor[[16, 2], pl.FP8E8M0, pl.MX_A_ZZ],
                    b: pl.Tensor[[64, n], pl.FP16],
                    c: pl.Tensor[[64, n], pl.FP16],
                    b_s: pl.Tensor[[2, n], pl.FP8E8M0, pl.MX_B_NN],
                    flag: pl.Scalar[pl.INT64],
                    out: pl.Out[pl.Tensor[[16, n], pl.FP32]],
                ) -> pl.Tensor[[16, n], pl.FP32]:
                    if flag == 0:
                        b0 = pl.cast(b, pl.FP8E4M3FN)
                        rhs = pl.yield_(b0)
                    else:
                        b1 = pl.cast(c, pl.FP8E4M3FN)
                        rhs = pl.yield_(b1)
                    return pl.assemble(out, pl.matmul_mx(a, a_s, rhs, b_s), [0, 0])
        elif case == "for":

            @pl.program
            class Program:
                @pl.function(type=pl.FunctionType.InCore)
                def main(
                    self,
                    a: pl.Tensor[[16, 64], pl.FP8E4M3FN],
                    a_s: pl.Tensor[[16, 2], pl.FP8E8M0, pl.MX_A_ZZ],
                    b: pl.Tensor[[64, n], pl.FP16],
                    c: pl.Tensor[[64, n], pl.FP16],
                    b_s: pl.Tensor[[2, n], pl.FP8E8M0, pl.MX_B_NN],
                    flag: pl.Scalar[pl.INT64],
                    out: pl.Out[pl.Tensor[[16, n], pl.FP32]],
                ) -> pl.Tensor[[16, n], pl.FP32]:
                    seed = pl.cast(b, pl.FP8E4M3FN)
                    for i, (carried,) in pl.range(flag, init_values=(seed,)):
                        next_rhs = pl.cast(c, pl.FP8E4M3FN)
                        rhs = pl.yield_(next_rhs)
                    return pl.assemble(out, pl.matmul_mx(a, a_s, rhs, b_s), [0, 0])
        elif case == "while":

            @pl.program
            class Program:
                @pl.function(type=pl.FunctionType.InCore)
                def main(
                    self,
                    a: pl.Tensor[[16, 64], pl.FP8E4M3FN],
                    a_s: pl.Tensor[[16, 2], pl.FP8E8M0, pl.MX_A_ZZ],
                    b: pl.Tensor[[64, n], pl.FP16],
                    c: pl.Tensor[[64, n], pl.FP16],
                    b_s: pl.Tensor[[2, n], pl.FP8E8M0, pl.MX_B_NN],
                    flag: pl.Scalar[pl.INT64],
                    out: pl.Out[pl.Tensor[[16, n], pl.FP32]],
                ) -> pl.Tensor[[16, n], pl.FP32]:
                    seed = pl.cast(b, pl.FP8E4M3FN)
                    for i, carried in pl.while_(init_values=(0, seed)):
                        pl.cond(i < flag)
                        next_rhs = pl.cast(c, pl.FP8E4M3FN)
                        last_i, rhs = pl.yield_(i + 1, next_rhs)
                    return pl.assemble(out, pl.matmul_mx(a, a_s, rhs, b_s), [0, 0])
        elif case == "reshape_source":

            @pl.program
            class Program:
                @pl.function(type=pl.FunctionType.InCore)
                def main(
                    self,
                    a: pl.Tensor[[16, 64], pl.FP8E4M3FN],
                    a_s: pl.Tensor[[16, 2], pl.FP8E8M0, pl.MX_A_ZZ],
                    b: pl.Tensor[[64, n], pl.FP16],
                    b_s: pl.Tensor[[2, n], pl.FP8E8M0, pl.MX_B_NN],
                    mx_out: pl.Out[pl.Tensor[[16, n], pl.FP32]],
                    flat_out: pl.Out[pl.Tensor[[32, 2 * n], pl.FP8E4M3FN]],
                ) -> tuple[pl.Tensor[[16, n], pl.FP32], pl.Tensor[[32, 2 * n], pl.FP8E4M3FN]]:
                    rhs = pl.cast(b, pl.FP8E4M3FN)
                    mx = pl.matmul_mx(a, a_s, rhs, b_s)
                    flat = pl.cast(pl.reshape(b, [32, 2 * n]), pl.FP8E4M3FN)
                    return pl.assemble(mx_out, mx, [0, 0]), pl.assemble(flat_out, flat, [0, 0])
        else:

            @pl.program
            class Program:
                @pl.function(type=pl.FunctionType.InCore)
                def main(
                    self,
                    a: pl.Tensor[[16, 64], pl.FP8E4M3FN],
                    a_s: pl.Tensor[[16, 2], pl.FP8E8M0, pl.MX_A_ZZ],
                    b: pl.Tensor[[64, n], pl.FP16],
                    c: pl.Tensor[[64, n], pl.FP16],
                    b_s: pl.Tensor[[2, n], pl.FP8E8M0, pl.MX_B_NN],
                    mx_out: pl.Out[pl.Tensor[[16, n], pl.FP32]],
                    vec_out: pl.Out[pl.Tensor[[64, n], pl.FP16]],
                ) -> tuple[pl.Tensor[[16, n], pl.FP32], pl.Tensor[[64, n], pl.FP16]]:
                    rhs = pl.cast(b, pl.FP8E4M3FN)
                    mx = pl.matmul_mx(a, a_s, rhs, b_s)
                    vec = pl.add(pl.cast(rhs, pl.FP16), c)
                    return pl.assemble(mx_out, mx, [0, 0]), pl.assemble(vec_out, vec, [0, 0])

        pipeline = _run_default_pipeline(Program)
        optimized = pipeline.transformed_program
        groups, ungrouped = pto_backend._build_group_mapping(optimized)
        assert len(groups) == 1
        assert not ungrouped
        group_name, members = next(iter(groups.items()))
        grouped = ir.Program(members, group_name, optimized.span)
        mlir, _, _ = pto_backend._generate_pto_bundle(
            grouped,
            skip_ptoas=False,
            memory_planner=pipeline.memory_planner,
            emit_source_loc=False,
            is_group=True,
        )
        physical_n = (n + 31) // 32 * 32
        matmul = next(line for line in mlir.splitlines() if "pto.tmatmul.mx " in line)
        assert f"loc=right, dtype={_PTO_FP8_SPELLING[pl.FP8E4M3FN]}, rows=64, cols={physical_n}" in matmul
        assert f"loc=scaling, dtype=!pto.f8E8M0, rows=2, cols={physical_n}" in matmul
        if case == "shared":
            add = next(line for line in mlir.splitlines() if "pto.tadd " in line)
            assert f"dtype=f16, rows=64, cols={n}," in add
        _assemble_mx(mlir, tmp_path)

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize("n", [16, 48])
    @pytest.mark.parametrize("use_while", [False, True])
    @pytest.mark.parametrize("seed_from_gm", [False, True])
    def test_tensor_matmul_mx_cast_rhs_loop_backedge(self, n, use_while, seed_from_gm, tmp_path):
        seed = "b_fp8" if seed_from_gm else "pl.cast(b, pl.FP8E4M3FN)"
        loop = (
            "for i, carried in pl.while_(init_values=(0, seed)):\n"
            "            pl.cond(i < flag)\n"
            "            mx = pl.matmul_mx(a, a_s, carried, b_s)\n"
            "            out[0:16, 0:n] = mx\n"
            "            next_rhs = pl.cast(c, pl.FP8E4M3FN)\n"
            "            last_i, rhs = pl.yield_(i + 1, next_rhs)"
            if use_while
            else "for i, (carried,) in pl.range(flag, init_values=(seed,)):\n"
            "            mx = pl.matmul_mx(a, a_s, carried, b_s)\n"
            "            out[0:16, 0:n] = mx\n"
            "            next_rhs = pl.cast(c, pl.FP8E4M3FN)\n"
            "            rhs = pl.yield_(next_rhs)"
        )
        program = pl.parse_program(
            f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self,
        a: pl.Tensor[[16, 64], pl.FP8E4M3FN],
        a_s: pl.Tensor[[16, 2], pl.FP8E8M0, pl.MX_A_ZZ],
        b: pl.Tensor[[64, {n}], pl.FP16],
        b_fp8: pl.Tensor[[64, {n}], pl.FP8E4M3FN],
        c: pl.Tensor[[64, {n}], pl.FP16],
        b_s: pl.Tensor[[2, {n}], pl.FP8E8M0, pl.MX_B_NN],
        flag: pl.Scalar[pl.INT64],
        out: pl.Out[pl.Tensor[[16, {n}], pl.FP32]],
    ):
        seed = {seed}
        {loop.replace("0:n", f"0:{n}")}
"""
        )
        pipeline = _run_default_pipeline(program)
        optimized = pipeline.transformed_program
        groups, ungrouped = pto_backend._build_group_mapping(optimized)
        assert len(groups) == 1
        assert not ungrouped
        group_name, members = next(iter(groups.items()))
        grouped = ir.Program(members, group_name, optimized.span)
        mlir, _, _ = pto_backend._generate_pto_bundle(
            grouped,
            skip_ptoas=False,
            memory_planner=pipeline.memory_planner,
            emit_source_loc=False,
            is_group=True,
        )
        physical_n = (n + 31) // 32 * 32
        matmul = next(line for line in mlir.splitlines() if "pto.tmatmul.mx " in line)
        assert f"loc=right, dtype={_PTO_FP8_SPELLING[pl.FP8E4M3FN]}, rows=64, cols={physical_n}" in matmul
        _assemble_mx(mlir, tmp_path)

    @pytest.mark.ptoas_compile
    @pytest.mark.parametrize("n", [16, 32, 48])
    @pytest.mark.parametrize(("use_slice", "reuse_gm"), [(False, False), (True, False), (False, True)])
    def test_tensor_matmul_mx_mixed_fp8_rhs_branches(self, n, use_slice, reuse_gm, tmp_path):
        direct = "out = pl.assemble(out, pl.matmul_mx(a, a_s, b_fp8, b_s), [0, 0])" if reuse_gm else ""
        gm_value = f"pl.slice(b_fp8, [64, {n}], [0, 0])" if use_slice else "b_fp8"
        program = pl.parse_program(
            f"""
import pypto.language as pl
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self,
        a: pl.Tensor[[16, 64], pl.FP8E4M3FN],
        a_s: pl.Tensor[[16, 2], pl.FP8E8M0, pl.MX_A_ZZ],
        b_fp16: pl.Tensor[[64, {n}], pl.FP16],
        b_fp8: pl.Tensor[[64, {n}], pl.FP8E4M3FN],
        b_s: pl.Tensor[[2, {n}], pl.FP8E8M0, pl.MX_B_NN],
        flag: pl.Scalar[pl.INT64],
        out: pl.Out[pl.Tensor[[16, {n}], pl.FP32]],
    ) -> pl.Tensor[[16, {n}], pl.FP32]:
        {direct}
        if flag == 0:
            b = pl.cast(b_fp16, pl.FP8E4M3FN)
            rhs = pl.yield_(b)
        else:
            b = {gm_value}
            rhs = pl.yield_(b)
        return pl.assemble(out, pl.matmul_mx(a, a_s, rhs, b_s), [0, 0])
"""
        )
        pipeline = _run_default_pipeline(program)
        optimized = pipeline.transformed_program
        groups, ungrouped = pto_backend._build_group_mapping(optimized)
        assert len(groups) == 1
        assert not ungrouped
        group_name, members = next(iter(groups.items()))
        grouped = ir.Program(members, group_name, optimized.span)
        mlir, _, _ = pto_backend._generate_pto_bundle(
            grouped,
            skip_ptoas=False,
            memory_planner=pipeline.memory_planner,
            emit_source_loc=False,
            is_group=True,
        )
        physical_n = (n + 31) // 32 * 32
        matmuls = [line for line in mlir.splitlines() if "pto.tmatmul.mx " in line]
        assert len(matmuls) == 1 + int(reuse_gm)
        for matmul in matmuls:
            assert f"loc=right, dtype={_PTO_FP8_SPELLING[pl.FP8E4M3FN]}, rows=64, cols={physical_n}" in matmul
            assert f"loc=scaling, dtype=!pto.f8E8M0, rows=2, cols={physical_n}" in matmul
        _assemble_mx(mlir, tmp_path)


class TestMxANDScaleCodegen:
    @pytest.mark.parametrize("row_offset", [0, 5])
    def test_clamped_source_rows_bound_the_dma_partition(self, row_offset):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(self, scales: pl.Tensor[[19, 72], pl.FP8E8M0, pl.MX_A_ND]):
                _ = pl.load(scales, [row_offset, 0], [32, 72], clamp=True)

        mlir = _emit_incore_mlir(Program)
        (tload,) = [line for line in mlir.splitlines() if "pto.tload " in line]
        # Allocating a 32-row tile is valid; transferring 32 rows from the
        # 19-row source would overread, including when valid_shape was omitted.
        assert f"!pto.partition_tensor_view<{19 - row_offset}x72x!pto.f8E8M0>" in tload
        assert "!pto.partition_tensor_view<32x72x!pto.f8E8M0>" not in tload
        assert "loc=mat, dtype=!pto.f8E8M0, rows=32, cols=72" in mlir

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
    def test_compact_a_scales_load_directly_to_zz_mat(self, tmp_path, planner):
        """Keep row-major scale ABI and load the dynamic tail on AIC, without Vec packing."""

        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a_s: pl.Tensor[[37, 72], pl.FP8E8M0, pl.MX_A_ND],
                row_base: pl.Scalar[pl.INDEX],
                valid_rows: pl.Scalar[pl.INDEX],
            ):
                scale = pl.load(a_s, [row_base, 0], [16, 72], valid_shape=[valid_rows, 72])
                _ = pl.move(scale, pl.Mem.LeftScale)

        reset_for_testing()
        set_backend_type(BackendType.Ascend950)
        with passes.PassContext([], memory_planner=planner):
            optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(Program)
        mlir = codegen.PTOCodegen().generate(optimized, emit_tile_addr=planner != passes.MemoryPlanner.PTOAS)
        assert "#pto.layout<mx_a_nd>" in mlir
        assert "loc=mat, dtype=!pto.f8E8M0, rows=16, cols=72" in mlir
        assert "slayout=row_major, fractal=32" in mlir
        assert "pto.tgather" not in mlir
        assert "pto.tpush" not in mlir
        assert "arith.floordivsi" not in mlir
        assert "!pto.partition_tensor_view<?x72x!pto.f8E8M0>" in mlir
        if find_ptoas_binary() is None:
            pytest.skip("PTOAS is not available")
        cpp = pto_backend._compile_pto_module(mlir, "mx_a_nd_compact", str(tmp_path), planner)
        assert "pto::Layout::MX_A_ND" in cpp
        assert "TLOAD(" in cpp
        assert "TMOV(" in cpp
        assert "ScaleLeft" in cpp
        assert "TileShape2D<float8_e8m0_t" in cpp

    def test_nd_backing_view_keeps_row_major_abi(self):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(self, backing: pl.Tensor[[1, 37 * 72], pl.FP8E8M0]):
                scales = pl.tensor.view(backing, [37, 72], layout=pl.MX_A_ND)
                _ = pl.load(scales, [5, 0], [16, 72], valid_shape=[7, 72])

        mlir = _emit_incore_mlir(Program)
        views = [line for line in mlir.splitlines() if "pto.make_tensor_view" in line]
        assert any("#pto.layout<mx_a_nd>" in line for line in views)
        assert "#pto.layout<mx_a_zz>" not in mlir
        assert "pto.tload" in mlir
        assert "pto.tmov" not in mlir

    @pytest.mark.ptoas_compile
    def test_one_row_scale_load_preserves_parent_descriptor_and_offset(self, tmp_path):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def main(self, scales: pl.Tensor[[4, 4], pl.FP8E8M0, pl.MX_A_ND]):
                _ = pl.load(scales, [1, 0], [1, 4])

        mlir = _emit_incore_mlir(Program)
        original = next(line for line in mlir.splitlines() if "= pto.make_tensor_view" in line)
        dense = next(line for line in mlir.splitlines() if "_scale_vector = pto.make_tensor_view" in line)
        # Both descriptors have the same address and parent row pitch. The
        # one-row load keeps its nonzero row offset in the dense ND partition.
        assert (
            original.split("pto.make_tensor_view ")[1].split(" {layout")[0]
            == dense.split("pto.make_tensor_view ")[1].split(" {layout")[0]
        )
        partition = next(line for line in mlir.splitlines() if "pto.partition_view" in line)
        assert "_scale_vector, offsets = [%c1_index, %c0_index]" in partition
        cpp = _assemble_mx(mlir, tmp_path)
        assert "TLOAD(" in cpp


def _mx_scale_writeback_program(source_type="pl.Tensor", *, move_to_right=False):
    consume = (
        "_ = pl.tile.move(pl.tile.transpose_view(scale_zz), target_memory=pl.Mem.RightScale)"
        if move_to_right
        else ""
    )
    return pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def load_window(self, scales: {source_type}[[512, 4], pl.FP8E8M0], row: pl.Scalar[pl.INDEX]):
        source = pl.tensor.view(scales, [512, 4], layout=pl.MX_A_ND)
        scale_zz: pl.Tile[
            [256, 4], pl.FP8E8M0, pl.Mem.Mat,
            pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32),
        ] = pl.tile.create([256, 4], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
        scale_zz = pl.tile.gather_row(scale_zz, source, [0, 0], [256, 0], [128, 4])
        pl.tile.gather_row(scale_zz, source, [128, 0], [row, 0], [128, 4])
        {consume}
""")


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("source_type", ["pl.Tensor", "pld.DistributedTensor"])
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
def test_mx_scale_gather_writes_two_pages_into_one_tile(tmp_path, source_type, planner):
    program = _mx_scale_writeback_program(source_type, move_to_right=True)
    mlir = _emit_incore_mlir(program, planner=planner)
    transfers = [line for line in mlir.splitlines() if "pto.tload " in line]
    assert len(transfers) == 2
    assert all("{layout = #pto.layout<mx_a_nd>}" in line for line in transfers)

    cpp = _assemble_mx(mlir, tmp_path, planner)
    assert cpp.count("TLOAD(") == 2
    assert "pto::Layout::MX_A_ND" in cpp
    assert "ScaleRight" in cpp


def test_mx_scale_gather_eval_uses_its_own_destination():
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def load_window(self, scales: pl.Tensor[[128, 4], pl.FP8E8M0]):
            source = pl.tensor.view(scales, [128, 4], layout=pl.MX_A_ND)
            scale_zz: pl.Tile[
                [128, 4],
                pl.FP8E8M0,
                pl.Mem.Mat,
                pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32),
            ] = pl.tile.create([128, 4], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
            scratch = pl.tile.create([16, 16], dtype=pl.BF16, target_memory=pl.Mem.Mat)
            # This EvalStmt can leave the scratch buffer in the result state.
            pl.tile.set_validshape(scratch, 16, 16)
            pl.tile.gather_row(scale_zz, source, [0, 0], [0, 0], [128, 4])

    mlir = _emit_incore_mlir(Program)
    lines = mlir.splitlines()
    scratch_update = next(line for line in lines if "pto.set_validshape " in line)
    scale_alloc = next(line for line in lines if " = pto.alloc_tile" in line and "dtype=!pto.f8E8M0" in line)
    scale_ssa = scale_alloc.strip().split(" = ", 1)[0]
    assert f"pto.set_validshape {scale_ssa}," not in scratch_update
    assert f"pto.subview {scale_ssa}[" in mlir


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
def test_mx_scale_gather_eval_rejects_slice_destination(planner):
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def load_window(self, scales: pl.Tensor[[256, 4], pl.FP8E8M0]):
            source = pl.tensor.view(scales, [256, 4], layout=pl.MX_A_ND)
            scale_zz: pl.Tile[
                [256, 4],
                pl.FP8E8M0,
                pl.Mem.Mat,
                pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32),
            ] = pl.tile.create([256, 4], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
            window = pl.tile.slice(scale_zz, [128, 4], [128, 0])
            pl.tile.gather_row(window, source, [0, 0], [0, 0], [128, 4])

    with pytest.raises(ValueError, match="MX_A_ND gather destination must be a packed local Mat allocation"):
        _emit_incore_mlir(Program, planner=planner)


def test_mx_scale_gather_eval_rejects_unbound_destination():
    span = ir.Span.unknown()
    source_type = ir.TensorType(
        [128, 4], pl.FP8E8M0, tensor_view=ir.TensorView(layout=ir.TensorLayout.MX_A_ND)
    )
    source = ir.Var("source", source_type, span)
    dst_type = ir.TileType(
        [128, 4],
        pl.FP8E8M0,
        tile_view=ir.TileView(blayout=ir.TileLayout.row_major, slayout=ir.TileLayout.row_major, fractal=32),
        memory_space=ir.MemorySpace.Mat,
    )
    # A well-typed tile operand without an emitted storage binding is malformed IR.
    dst = ir.Var("unbound_scale", dst_type, span)
    gather = ir.op.tile.gather_row(dst, source, [0, 0], [0, 0], [128, 4], span=span)
    func = ir.Function("load_window", [source], [], ir.EvalStmt(gather, span), span, type=ir.FunctionType.AIC)
    program = ir.Program([func], func.name, span)
    set_backend_type(BackendType.Ascend950)

    with pytest.raises(InternalError, match="tile.gather_row dst 'unbound_scale' has no bound tile_buf"):
        codegen.PTOCodegen().generate(program)


@pytest.mark.ptoas_compile
def test_mx_scale_gather_two_pages_has_expected_b_nn_bytes(tmp_path):
    rows = np.arange(512)[:, None]
    groups = np.arange(4)[None, :]
    source = (rows * 13 + groups * 59) % 251
    actual = _simulate_mx_load(
        _mx_scale_writeback_program(), tmp_path, source.ravel(), (4, 256), "ColMajor", scalar_args=(0,)
    )
    expected = np.concatenate((source[256:384], source[:128])).T
    np.testing.assert_array_equal(np.array(actual).reshape(4, 256), expected)


@pytest.mark.parametrize("use_gemv", [False, True], ids=["gemm", "gemv"])
@pytest.mark.parametrize("assemble", [False, pytest.param(True, marks=pytest.mark.ptoas_compile)])
@pytest.mark.parametrize("bias_n, active_n", [(64, 32), (16, 16)])
def test_mx_matrix_family_accumulation_phases(tmp_path, use_gemv, assemble, bias_n, active_n):
    m = 1 if use_gemv else 16
    family = "gemv_mx" if use_gemv else "matmul_mx"
    a_scale_layout = "MX_A_ND" if use_gemv else "MX_A_ZZ"
    lhs_k_physical = 512 if use_gemv else 128
    program = pl.parse_program(f"""import pypto.language as pl

@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def main(
        self,
        a: pl.Tensor[[{m}, 128], pl.FP8E4M3FN],
        a_s: pl.Tensor[[{m}, 4], pl.FP8E8M0, pl.{a_scale_layout}],
        b: pl.Tensor[[128, 32], pl.FP8E5M2],
        b_s: pl.Tensor[[4, 32], pl.FP8E8M0, pl.MX_B_NN],
        bias: pl.Tensor[[1, {bias_n}], pl.FP32],
        out: pl.Out[pl.Tensor[[{m}, 32], pl.FP32]],
        out_bias: pl.Out[pl.Tensor[[{m}, 32], pl.FP32]],
    ):
        lhs = pl.load(a, [0, 0], [{m}, {lhs_k_physical}], valid_shape=[{m}, 128])
        lhs_scale = pl.load(a_s, [0, 0], [{m}, 4])
        rhs = pl.load(b, [0, 0], [128, 32], valid_shape=[128, {active_n}])
        rhs_scale = pl.load(b_s, [0, 0], [4, 32], valid_shape=[4, {active_n}])
        bias_tile = pl.load(bias, [0, 0], [1, {bias_n}])
        c = pl.{family}(lhs, lhs_scale, rhs, rhs_scale, acc_phase=pl.AccPhase.Partial)
        c = pl.{family}_acc(c, lhs, lhs_scale, rhs, rhs_scale, acc_phase=pl.AccPhase.Final)
        pl.store(c, [0, 0], out, st_phase=pl.STPhase.Final)
        c_bias = pl.{family}_bias(lhs, lhs_scale, rhs, rhs_scale, bias_tile, acc_phase=pl.AccPhase.Final)
        pl.store(c_bias, [0, 0], out_bias, st_phase=pl.STPhase.Final)
""")

    mlir = _emit_incore_mlir(program)
    prefix = "pto.tgemv.mx" if use_gemv else "pto.tmatmul.mx"
    for suffix, phase in (("", "partial"), (".acc", "final"), (".bias", "final")):
        line = next(line for line in mlir.splitlines() if f"{prefix}{suffix} ins(" in line)
        assert f"accPhase = #pto<acc_phase {phase}>" in line
        if suffix == ".acc":
            assert line.split("ins(")[1].split(",")[0] == line.split("outs(")[1].split(" :")[0]
    assert mlir.count("stPhase = #pto<st_phase final>") == 2
    _assert_fixed_mx_scale_addresses(mlir)
    if use_gemv:
        scale_view = next(
            line for line in mlir.splitlines() if "_scale_vector = pto.make_tensor_view" in line
        )
        assert "{layout = #pto.layout<nd>}" in scale_view
        bias_op = next(line for line in mlir.splitlines() if "pto.tgemv.mx.bias ins(" in line)
        # Narrow Acc rather than extending a small Bias window beyond its
        # actual allocation. The 16-row Acc pitch remains the same.
        window_n = min(bias_n, 32)
        assert f"loc=bias, dtype=f32, rows=1, cols={window_n}" in bias_op.split("outs(")[0]
        assert f"loc=acc, dtype=f32, rows=16, cols={window_n}" in bias_op.split("outs(")[1]

    if assemble:
        cpp = _assemble_mx(mlir, tmp_path)
        intrinsic = "TGEMV_MX" if use_gemv else "TMATMUL_MX"
        assert cpp.count(f"{intrinsic}<pto::AccPhase::Partial>(") == 1
        assert cpp.count(f"{intrinsic}<pto::AccPhase::Final>(") == 2


@pytest.mark.parametrize("narrow_k", [False, True], ids=["dynamic", "constant-update"])
def test_mx_gemm_checks_live_k_against_physical_scale_groups(narrow_k):
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            k: pl.Scalar[pl.INDEX],
            a: pl.Tensor[[16, 128], pl.FP8E4M3FN],
            a_s: pl.Tensor[[16, 4], pl.FP8E8M0, pl.MX_A_ZZ],
            b: pl.Tensor[[128, 32], pl.FP8E5M2],
            b_s: pl.Tensor[[4, 32], pl.FP8E8M0, pl.MX_B_NN],
            out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
        ):
            lhs = pl.move(pl.load(a, [0, 0], [16, 128], valid_shape=[16, k]), pl.Mem.Left)
            lhs_scale = pl.load(a_s, [0, 0], [16, 4])
            rhs = pl.move(pl.load(b, [0, 0], [128, 32], valid_shape=[k, 32]), pl.Mem.Right)
            rhs_scale = pl.load(b_s, [0, 0], [4, 32])
            if narrow_k:
                pl.tile.set_validshape(lhs, 16, 64)
                pl.tile.set_validshape(rhs, 64, 32)
            pl.store(pl.matmul_mx(lhs, lhs_scale, rhs, rhs_scale), [0, 0], out)

    if narrow_k:
        with pytest.raises(ValueError, match="matching physical and valid K for MX scale groups"):
            _emit_incore_mlir(Program)
        return
    mlir = _emit_incore_mlir(Program)
    before_mad = mlir[: mlir.index("pto.tmatmul.mx ins(")]
    # k=64 needs two scale groups, while physical K=128 requires four.
    assert before_mad.count("MAD_MX requires matching physical and valid K for MX scale groups") == 2
    assert len(re.findall(r"arith.cmpi eq, %c128_index, %\w+ : index", before_mad)) == 2
    # Each operand now equals the same 64-aligned K. No further K guards are needed.
    assert "MAD operands require matching valid K" not in before_mad
    assert "MAD_MX valid K must be divisible by 64" not in before_mad


def test_mx_gemm_checks_specialized_pipeline_tail():
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            a: pl.Tensor[[16, 320], pl.FP8E4M3FN],
            a_s: pl.Tensor[[16, 4], pl.FP8E8M0, pl.MX_A_ZZ],
            b: pl.Tensor[[320, 32], pl.FP8E5M2],
            b_s: pl.Tensor[[4, 32], pl.FP8E8M0, pl.MX_B_NN],
            out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
        ):
            for i in pl.pipeline(0, 3, stage=2):
                k = pl.min(128, 320 - i * 128)
                lhs = pl.load(a, [0, i * 128], [16, 128], valid_shape=[16, k])
                rhs = pl.load(b, [i * 128, 0], [128, 32], valid_shape=[k, 32])
                lhs_scale = pl.load(a_s, [0, 0], [16, 4])
                rhs_scale = pl.load(b_s, [0, 0], [4, 32])
                pl.store(pl.matmul_mx(lhs, lhs_scale, rhs, rhs_scale), [0, 0], out)

    # The final iteration specializes valid K to 64 with storage for K=128.
    with pytest.raises(ValueError, match="matching physical and valid K for MX scale groups"):
        _emit_incore_mlir(Program)


def test_mx_gemv_bias_window_carries_dynamic_validity():
    # The general dynamic GEMV verifier is a separate PTOAS limitation.
    # Even for that case, every generated subview must describe live validity
    # explicitly, including a wider physical Bias source.
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            n: pl.Scalar[pl.INDEX],
            a: pl.Tensor[[1, 128], pl.FP8E4M3FN],
            a_s: pl.Tensor[[1, 4], pl.FP8E8M0, pl.MX_A_ND],
            b: pl.Tensor[[128, 64], pl.FP8E5M2],
            b_s: pl.Tensor[[4, 64], pl.FP8E8M0, pl.MX_B_NN],
            bias: pl.Tensor[[1, 128], pl.FP32],
            out: pl.Out[pl.Tensor[[1, 64], pl.FP32]],
        ):
            lhs = pl.load(a, [0, 0], [1, 512], valid_shape=[1, 128])
            lhs_scale = pl.load(a_s, [0, 0], [1, 4])
            rhs = pl.load(b, [0, 0], [128, 64], valid_shape=[128, n])
            rhs_scale = pl.load(b_s, [0, 0], [4, 64], valid_shape=[4, n])
            bias_tile = pl.load(bias, [0, 0], [1, 128])
            c = pl.gemv_mx_bias(lhs, lhs_scale, rhs, rhs_scale, bias_tile)
            pl.store(c, [0, 0], out)

    mlir = _emit_incore_mlir(Program)
    assert "requires matching physical and valid K for MX scale groups" not in mlir
    window = next(line for line in mlir.splitlines() if "gemv_bias_window = pto.subview" in line)
    assert "sizes [1, 64] valid [" in window
    assert "v_col=?" in window.split("->")[1]


def _assert_n80_panel_extracts(
    mlir: str, *, scale_rows: int, k_offsets: tuple[int, ...], columns: tuple[int, ...]
) -> None:
    """Check the physical source and destination on each extract, including the second N half."""
    payloads = re.findall(
        r"pto\.textract ins\((%\w+), %c(\d+)_index, %c(\d+)_index : "
        r"!pto\.tile_buf<loc=mat, dtype=f8E4M3FN, rows=256, cols=160,.*?outs\(.*?"
        r"loc=right, dtype=f8E4M3FN, rows=128, cols=80,",
        mlir,
    )
    scales = re.findall(
        r"pto\.textract ins\((%\w+), (%\w+), %c(\d+)_index : "
        rf"!pto\.tile_buf<loc=mat, dtype=!pto\.f8E8M0, rows={scale_rows}, cols=160,.*?outs\(.*?"
        r"loc=scaling, dtype=!pto\.f8E8M0, rows=4, cols=80,",
        mlir,
    )
    assert len({src for src, _, _ in payloads}) == 1
    assert len({src for src, _, _ in scales}) == 1
    assert {(int(k), int(n)) for _, k, n in payloads} == {(k, n) for k in k_offsets for n in columns}
    # Scale rows vary with the K block, but both N halves must use the same rows.
    scale_offsets = {row for _, row, _ in scales}
    assert len(scale_offsets) == len(k_offsets)
    assert {(row, int(n)) for _, row, n in scales} == {(row, n) for row in scale_offsets for n in columns}
    assert "loc=acc, dtype=f32, rows=256, cols=80," in mlir
    _assert_fixed_mx_scale_addresses(mlir)


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("assemble", [False, pytest.param(True, marks=pytest.mark.ptoas_compile)])
def test_mx_fp8_shared_n160_panel_extracts_dual_n80_halves(tmp_path, planner, assemble):
    """Keep both dspark-proj MADs at physical N=80 so their shared panels fit in L1."""

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            payload: pl.Tensor[[256, 15360], pl.FP8E4M3FN],
            scales: pl.Tensor[[16, 16 * 480], pl.FP8E8M0],
            weight: pl.Tensor[[5120, 15360], pl.FP8E4M3FN],
            weight_scale_raw: pl.Tensor[[480, 5120], pl.FP8E8M0],
            projected: pl.Out[pl.Tensor[[256, 5120], pl.BF16]],
        ):
            weight_scale = pl.tensor.view(weight_scale_raw, [480, 5120], layout=pl.MX_B_NN)
            activation_scale = pl.tensor.view(
                pl.tensor.view(scales, [16, 16 * 480], offsets=[0, 0]), [256, 480], layout=pl.MX_A_ZZ
            )
            col = pl.tile.get_block_idx() * 160
            acc0 = pl.tile.create([256, 80], pl.FP32, target_memory=pl.Mem.Acc)
            acc1 = pl.tile.create([256, 80], pl.FP32, target_memory=pl.Mem.Acc)

            # Events 0..3 guard the four payload slots, 4..5 the two scale slots.
            # These panels occupy (256 + 160) * (4 * 256 + 2 * 112) = 507 KiB.
            for event in pl.unroll(6):
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, event)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
            for sg in pl.range(0, 480, 112):
                # Each K=256 block consumes eight scale groups. The last chunk has four blocks.
                live = pl.min(112, 480 - sg)
                sfslot = (sg // 112) % 2
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 4 + sfslot)
                sa_mat: pl.Tile[[256, 112], pl.FP8E8M0, pl.MemRef("a_s", slots=2)[sfslot], pl.Mem.Mat] = (
                    pl.load(
                        activation_scale,
                        [0, sg],
                        [256, 112],
                        valid_shape=[256, live],
                        target_memory=pl.Mem.Mat,
                    )
                )
                sb_mat: pl.Tile[[112, 160], pl.FP8E8M0, pl.MemRef("b_s", slots=2)[sfslot], pl.Mem.Mat] = (
                    pl.load(
                        weight_scale, [sg, col], [112, 160], valid_shape=[live, 160], target_memory=pl.Mem.Mat
                    )
                )
                for block in pl.range(live // 8):
                    k = sg * 32 + block * 256
                    slot = (k // 256) % 4
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, slot)
                    a_mat: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("a_l1", slots=4)[slot], pl.Mem.Mat] = (
                        pl.load(payload, [0, k], [256, 256], target_memory=pl.Mem.Mat)
                    )
                    b_mat: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[slot], pl.Mem.Mat] = (
                        pl.load(weight, [col, k], [160, 256], target_memory=pl.Mem.Mat)
                    )
                    b_src = pl.tile.transpose_view(b_mat)
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, slot)
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, slot)
                    for half in pl.unroll(2):
                        # Reuse the same Left tile for both N halves before recycling the Right slots.
                        sk = block * 8 + half * 4
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                        a = pl.tile.extract(a_mat, 0, half * 128, [256, 128], target_memory=pl.Mem.Left)
                        sa = pl.tile.extract(sa_mat, 0, sk, [256, 4], target_memory=pl.Mem.LeftScale)
                        b0: pl.Tile[[128, 80], pl.FP8E4M3FN, pl.MemRef("b", slots=2)[0], pl.Mem.Right] = (
                            pl.tile.extract(b_src, half * 128, 0, [128, 80], target_memory=pl.Mem.Right)
                        )
                        sb0: pl.Tile[[4, 80], pl.FP8E8M0, pl.MemRef("sb", slots=2)[0], pl.Mem.RightScale] = (
                            pl.tile.extract(sb_mat, sk, 0, [4, 80], target_memory=pl.Mem.RightScale)
                        )
                        b1: pl.Tile[[128, 80], pl.FP8E4M3FN, pl.MemRef("b", slots=2)[1], pl.Mem.Right] = (
                            pl.tile.extract(b_src, half * 128, 80, [128, 80], target_memory=pl.Mem.Right)
                        )
                        sb1: pl.Tile[[4, 80], pl.FP8E8M0, pl.MemRef("sb", slots=2)[1], pl.Mem.RightScale] = (
                            pl.tile.extract(sb_mat, sk, 80, [4, 80], target_memory=pl.Mem.RightScale)
                        )
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                        if half == 0 and k == 0:
                            acc0 = pl.matmul_mx(a, sa, b0, sb0, acc_phase=pl.AccPhase.Partial)
                            acc1 = pl.matmul_mx(a, sa, b1, sb1, acc_phase=pl.AccPhase.Partial)
                        elif half == 1 and k == 15360 - 256:
                            acc0 = pl.matmul_mx_acc(acc0, a, sa, b0, sb0, acc_phase=pl.AccPhase.Final)
                            acc1 = pl.matmul_mx_acc(acc1, a, sa, b1, sb1, acc_phase=pl.AccPhase.Final)
                            pl.store(
                                acc0,
                                [0, col],
                                projected,
                                st_phase=pl.STPhase.Final,
                                cache=pl.CachePolicy.NOT_ALLOC_CLEAN,
                            )
                            pl.store(
                                acc1,
                                [0, col + 80],
                                projected,
                                st_phase=pl.STPhase.Final,
                                cache=pl.CachePolicy.NOT_ALLOC_CLEAN,
                            )
                        else:
                            acc0 = pl.matmul_mx_acc(acc0, a, sa, b0, sb0, acc_phase=pl.AccPhase.Partial)
                            acc1 = pl.matmul_mx_acc(acc1, a, sa, b1, sb1, acc_phase=pl.AccPhase.Partial)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, slot)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 4 + sfslot)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
            for event in pl.unroll(6):
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, event)

    mlir = _emit_incore_mlir(Program, planner=planner)
    _assert_n80_panel_extracts(mlir, scale_rows=112, k_offsets=(0, 128), columns=(0, 80))
    stores = [line for line in mlir.splitlines() if "pto.tstore " in line]
    assert len(stores) == 2
    for store in stores:
        assert "loc=acc, dtype=f32, rows=256, cols=80," in store
        assert "256x80xbf16" in store
        assert "stPhase = #pto<st_phase final>" in store
    if assemble:
        cpp = _assemble_mx(mlir, tmp_path, planner)
        assert "TEXTRACT(" in cpp
        assert "TMATMUL_MX" in cpp
        assert cpp.count("TSTORE<pto::TStoreL2Hint::NotAllocClean, STPhase::Final>") == 2


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("assemble", [False, pytest.param(True, marks=pytest.mark.ptoas_compile)])
def test_mx_fp8_extract_into_n80_from_n160_panel(tmp_path, planner, assemble):
    """A preallocated Right slot must accept the second 80 columns without padding to 96."""

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            payload: pl.Tensor[[256, 128], pl.FP8E4M3FN],
            scales: pl.Tensor[[256, 4], pl.FP8E8M0, pl.MX_A_ZZ],
            weight: pl.Tensor[[160, 256], pl.FP8E4M3FN],
            weight_scale: pl.Tensor[[8, 160], pl.FP8E8M0, pl.MX_B_NN],
            projected: pl.Out[pl.Tensor[[256, 80], pl.BF16]],
        ) -> pl.Tensor[[256, 80], pl.BF16]:
            a_mat = pl.load(payload, [0, 0], [256, 128], target_memory=pl.Mem.Mat)
            sa_mat = pl.load(scales, [0, 0], [256, 4], target_memory=pl.Mem.Mat)
            b_mat = pl.load(weight, [0, 0], [160, 256], target_memory=pl.Mem.Mat)
            b_src = pl.tile.transpose_view(b_mat)
            sb_mat = pl.load(weight_scale, [0, 0], [8, 160], target_memory=pl.Mem.Mat)
            a = pl.move(a_mat, pl.Mem.Left)
            sa = pl.move(sa_mat, pl.Mem.LeftScale)
            b_slot = pl.tile.create([128, 80], dtype=pl.FP8E4M3FN, target_memory=pl.Mem.Right)
            b0 = pl.tile.extract_into(b_slot, b_src, 0, 80)
            sb0 = pl.tile.extract(sb_mat, 0, 80, [4, 80], target_memory=pl.Mem.RightScale)
            acc = pl.matmul_mx(a, sa, b0, sb0)
            return pl.store(acc, [0, 0], projected)

    mlir = _emit_incore_mlir(Program, planner=planner)
    _assert_n80_panel_extracts(mlir, scale_rows=8, k_offsets=(0,), columns=(80,))
    assert any("pto.tstore " in line and "256x80xbf16" in line for line in mlir.splitlines())
    if assemble:
        cpp = _assemble_mx(mlir, tmp_path, planner)
        assert "TEXTRACT(" in cpp
        assert "TMATMUL_MX(" in cpp
        assert "TSTORE(" in cpp


def test_mx_fp8_alignment_depends_on_the_consumer():
    reset_for_testing()
    set_backend_type(BackendType.Ascend950)

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            sa: pl.Tensor[[1, 16], pl.FP8E8M0, pl.MX_A_ND],
            sb: pl.Tensor[[16, 32], pl.FP8E8M0, pl.MX_B_NN],
        ):
            first = pl.tile.create([1, 512], pl.FP8E4M3FN, target_memory=pl.Mem.Left)
            scaled = pl.tile.create([1, 512], pl.FP8E4M3FN, target_memory=pl.Mem.Left)
            plain = pl.tile.create([1, 512], pl.FP8E4M3FN, target_memory=pl.Mem.Left)
            right = pl.tile.create([512, 32], pl.FP8E5M2, target_memory=pl.Mem.Right)
            scale_a = pl.move(pl.load(sa, [0, 0], [1, 16]), pl.Mem.LeftScale)
            scale_b = pl.move(pl.load(sb, [0, 0], [16, 32]), pl.Mem.RightScale)
            _a = pl.gemv(first, right)
            _b = pl.gemv_mx(scaled, scale_a, right, scale_b)
            _c = pl.gemv(plain, right)

    program = passes.allocate_memory_addr()(passes.init_mem_ref()(Program))
    body = next(iter(program.functions.values())).body
    assert isinstance(body, ir.SeqStmts)
    offsets = {}
    for stmt in body.stmts:
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.var.type, ir.TileType):
            ref = stmt.var.type.memref
            if ref is not None and isinstance(ref.byte_offset_, ir.ConstInt):
                offsets[stmt.var.name_hint] = ref.byte_offset_.value
    # Place the over-aligned MX buffer first, then the ordinary FP8 buffers
    # back-to-back without forcing 1024-byte alignment on them.
    assert [offsets[name] for name in ("first", "scaled", "plain")] == [512, 0, 1024]


def test_mixed_mx_alignment_fits_full_left_capacity_after_reuse():
    # Four simultaneously live Left tiles exactly fill L0A. A placement
    # ordered by name would interleave two 512-byte gaps before MX buffers;
    # packing and address assignment must instead use the same ordering.
    reset_for_testing()
    set_backend_type(BackendType.Ascend950)

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            sa: pl.Tensor[[64, 12], pl.FP8E8M0, pl.MX_A_ZZ],
            sb: pl.Tensor[[12, 32], pl.FP8E8M0, pl.MX_B_NN],
        ):
            a = pl.tile.create([16, 272], pl.FP16, target_memory=pl.Mem.Left)
            b = pl.tile.create([64, 384], pl.FP8E4M3FN, target_memory=pl.Mem.Left)
            c = pl.tile.create([16, 240], pl.FP16, target_memory=pl.Mem.Left)
            d = pl.tile.create([64, 384], pl.FP8E4M3FN, target_memory=pl.Mem.Left)
            ra = pl.tile.create([272, 32], pl.FP16, target_memory=pl.Mem.Right)
            rb = pl.tile.create([384, 32], pl.FP8E5M2, target_memory=pl.Mem.Right)
            rc = pl.tile.create([240, 32], pl.FP16, target_memory=pl.Mem.Right)
            scale_a = pl.move(pl.load(sa, [0, 0], [64, 12]), pl.Mem.LeftScale)
            scale_b = pl.move(pl.load(sb, [0, 0], [12, 32]), pl.Mem.RightScale)
            _a = pl.matmul(a, ra)
            _b = pl.matmul_mx(b, scale_a, rb, scale_b)
            _c = pl.matmul(c, rc)
            _d = pl.matmul_mx(d, scale_a, rb, scale_b)

    initialized = passes.init_mem_ref()(Program)
    program = passes.allocate_memory_addr()(passes.memory_reuse()(initialized))
    body = next(iter(program.functions.values())).body
    assert isinstance(body, ir.SeqStmts)
    ranges: dict[str, tuple[int, int]] = {}
    for stmt in body.stmts:
        if isinstance(stmt, ir.AssignStmt) and stmt.var.name_hint in ("a", "b", "c", "d"):
            assert isinstance(stmt.var.type, ir.TileType)
            ref = stmt.var.type.memref
            assert ref is not None and isinstance(ref.byte_offset_, ir.ConstInt)
            ranges[stmt.var.name_hint] = (ref.byte_offset_.value, ref.size_)
    assert set(ranges) == {"a", "b", "c", "d"}
    assert all(ranges[name][0] % 1024 == 0 for name in ("b", "d"))
    intervals = sorted(ranges.values())
    assert intervals[0][0] == 0
    assert all(
        offset + size == next_offset for (offset, size), (next_offset, _) in zip(intervals, intervals[1:])
    )
    assert sum(intervals[-1]) == 65536


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(("active_k", "active_n"), [(1024, 64), (64, 32)])
@pytest.mark.parametrize("reset_validity", [False, True])
def test_gemv_mx_packed_fp4_l0a_keeps_one_logical_row(tmp_path, active_k, active_n, reset_validity):
    groups = active_k // 32
    carrier_k = active_k // 2

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            a: pl.Tensor[[1, 512], pl.FP4E2M1X2],
            a_s: pl.Tensor[[1, groups], pl.FP8E8M0, pl.MX_A_ND],
            b: pl.Tensor[[64, 512], pl.FP4E1M2X2],
            b_s: pl.Tensor[[groups, 64], pl.FP8E8M0, pl.MX_B_NN],
            out: pl.Out[pl.Tensor[[1, 64], pl.FP32]],
        ):
            lhs_mat = pl.load(a, [0, 0], [1, 512], valid_shape=[1, carrier_k], target_memory=pl.Mem.Mat)
            lhs = pl.move(lhs_mat, pl.Mem.Left)
            rhs_nk = pl.load(
                b, [0, 0], [64, 512], valid_shape=[active_n, carrier_k], target_memory=pl.Mem.Mat
            )
            rhs = pl.move(pl.tile.transpose_view(rhs_nk), pl.Mem.Right)
            if reset_validity:
                # Setter and allocation definitions use carrier units. L0A's
                # vector packs K, while L0B packs N.
                pl.tile.set_validshape(lhs, 1, carrier_k)
                pl.tile.set_validshape(rhs, active_k, active_n // 2)
            lhs_scale = pl.load(a_s, [0, 0], [1, groups])
            rhs_scale = pl.load(b_s, [0, 0], [groups, 64], valid_shape=[groups, active_n])
            c = pl.gemv_mx(lhs, lhs_scale, rhs, rhs_scale)
            pl.store(c, [0, 0], out)

    assert uses_native_fp4_mx(_run_default_pipeline(Program).transformed_program)
    mlir = _emit_incore_mlir(Program)
    line = next(line for line in mlir.splitlines() if "pto.tgemv.mx ins(" in line)
    assert "loc=left, dtype=!pto.f4E2M1x2, rows=1, cols=1024" in line
    assert "loc=right, dtype=!pto.f4E1M2x2, rows=1024, cols=64" in line
    if active_k == 64:
        assert "v_row=1, v_col=64" in line
        assert "v_row=64, v_col=32" in line
    cpp = _assemble_mx(mlir, tmp_path)
    assert "TGEMV_MX(" in cpp


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
