# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native A5 block sort and merge with runtime controls."""

import shutil
import struct
import subprocess

import pypto.language as pl
import pytest
from pypto import DataType, backend, codegen, ir
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.ir.op import tile


@pytest.fixture
def native_sort_program():
    @pl.program
    class NativeSort:
        @pl.function(type=pl.FunctionType.AIV)
        def sort_merge(
            self,
            values: pl.Tensor[[1, 128], pl.FP32],
            indices: pl.Tensor[[1, 128], pl.UINT32],
            output: pl.Out[pl.Tensor[[1, 256], pl.FP32]],
            repeats: pl.Scalar[pl.INT32],
            offset: pl.Scalar[pl.INDEX],
            count: pl.Scalar[pl.INT64],
            config: pl.Scalar[pl.INT64],
            valid_cols: pl.Scalar[pl.INDEX],
        ) -> pl.Tensor[[1, 256], pl.FP32]:
            keys = pl.load(values, [0, 0], [1, 128])
            ids = pl.load(indices, [0, 0], [1, 128])
            pairs = pl.tile.vbitsort(keys, ids, repeats)
            merged = pl.tile.vmrgsort4(
                pairs,
                pairs,
                pairs,
                pairs,
                count,
                config,
                valid_cols,
                (0, offset, offset * 2, offset * 3),
                out_cols=256,
            )
            return pl.store(merged, [0, 0], output)

    return NativeSort


def test_native_sort_roundtrip(native_sort_program):
    ir.assert_structural_equal(native_sort_program, ir.deserialize(ir.serialize(native_sort_program)))
    printed = ir.python_print(native_sort_program)
    assert "pl.tile.vbitsort" in printed
    assert "pl.tile.vmrgsort4" in printed
    ir.assert_structural_equal(native_sort_program, pl.parse_program(printed))


@pytest.fixture
def native_sort_pto(native_sort_program, default_pass_manager, ascend_backend):
    optimized = default_pass_manager.run_passes(native_sort_program)
    return (
        codegen.PTOCodegen()
        .generate_bundle(optimized, emit_tile_addr=True, emit_source_loc=False)
        .caller_source
    )


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
def test_native_sort_pto_operands(native_sort_pto):
    assert 'pto.backend = "vpto"' in native_sort_pto.splitlines()[0]
    assert "attributes {pto.kernel, pto.kernel_kind = #pto.kernel_kind<vector>}" in native_sort_pto
    bit_sort = next(line for line in native_sort_pto.splitlines() if "pto.vbitsort " in line)
    merge_sort = next(line for line in native_sort_pto.splitlines() if "pto.vmrgsort4 " in line)
    assert bit_sort.endswith("!pto.ptr<f32, ub>, !pto.ptr<f32, ub>, !pto.ptr<ui32, ub>, index")
    assert merge_sort.endswith("!pto.ptr<f32, ub>, i64, i64")
    assert native_sort_pto.count("pto.addptr ") >= 3
    assert "pto.textract" not in native_sort_pto
    assert native_sort_pto.count("pto.barrier <PIPE_ALL>") >= 4


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
def test_native_sort_produces_a5_device_elf(native_sort_pto, tmp_path):
    ptoas = find_ptoas_binary()
    if ptoas is None or shutil.which("bisheng") is None:
        pytest.skip("A5 device assembly requires PTOAS and Bisheng")
    source, output = tmp_path / "sort.pto", tmp_path / "sort.o"
    source.write_text(native_sort_pto)
    result = subprocess.run(
        [
            ptoas,
            "--pto-arch=a5",
            "--pto-backend=vpto",
            "--pto-level=level3",
            "--emit-vpto-device-object",
            str(source),
            "-o",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    elf = output.read_bytes()
    assert elf[:6] == b"\x7fELF\x02\x01"
    # A5 device object, rather than the host ELF from PTOAS's default packaging.
    assert struct.unpack_from("<HH", elf, offset=16) == (1, 0x1029)
    assert b"sort_merge" in elf


def _tile_var(dtype, cols=64):
    return ir.Var("tile", ir.TileType([1, cols], dtype), ir.Span.unknown())


@pytest.mark.parametrize(
    ("repeats", "indices_dtype", "message"),
    [
        (0, DataType.UINT32, "repeat_times in"),
        (256, DataType.UINT32, "repeat_times in"),
        (3, DataType.UINT32, "exceeds an input"),
        (1, DataType.INT32, "requires UINT32 indices"),
    ],
)
def test_vbitsort_rejects_invalid_controls(repeats, indices_dtype, message):
    with pytest.raises(ValueError, match=message):
        tile.vbitsort(_tile_var(DataType.FP32), _tile_var(indices_dtype), repeats)


@pytest.mark.parametrize(
    ("config", "valid_cols", "out_cols", "message"),
    [
        (0x300, 64, 128, "config requires repeat_times"),
        (0x501, 64, 128, "config requires repeat_times"),
        (0x2301, 64, 128, "zero reserved bits"),
        (0x301, 65, 128, "valid_cols must be pair-aligned"),
        (0x301, 64, 64, "merge footprint must fit out_cols"),
        (0x302, 128, 256, "repeated runs must fit their source tile views"),
    ],
)
def test_vmrgsort4_rejects_invalid_controls(config, valid_cols, out_cols, message):
    src = _tile_var(DataType.FP32)
    with pytest.raises(ValueError, match=message):
        tile.vmrgsort4(src, src, src, src, 0x00200020, config, valid_cols, out_cols=out_cols)


@pytest.mark.parametrize(("dtype", "pair_cols"), [(DataType.FP32, 2), (DataType.FP16, 4)])
def test_vmrgsort4_exhaustion_preserves_the_guaranteed_prefix(dtype, pair_cols):
    src = _tile_var(dtype, cols=32 * pair_cols)
    merged = tile.vmrgsort4(src, src, src, src, 0x00200020, 0x1301, 32 * pair_cols, out_cols=64 * pair_cols)
    assert isinstance(merged.type, ir.TileType)
    assert ir.structural_equal(merged.type.shape[1], ir.ConstInt(64 * pair_cols, DataType.INDEX, merged.span))
    assert merged.type.tile_view is not None
    assert ir.structural_equal(
        merged.type.tile_view.valid_shape[1], ir.ConstInt(32 * pair_cols, DataType.INDEX, merged.span)
    )


@pytest.mark.parametrize(
    ("offsets", "message"),
    [
        ((0, 2), "tuple of four"),
        ((0, 1, 0, 0), "source offsets must be nonnegative and pair-aligned"),
        ((0, 2, 0, 0), "repeated runs must fit their source tile views"),
    ],
)
def test_vmrgsort4_rejects_bad_source_offsets(offsets, message):
    src = _tile_var(DataType.FP32)
    with pytest.raises(ValueError, match=message):
        tile.vmrgsort4(src, src, src, src, 0x00200020, 0x301, 128, offsets, out_cols=128)
