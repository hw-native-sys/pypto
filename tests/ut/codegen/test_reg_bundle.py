# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Separate VF execution bundles preserve caller storage and diagnostic codegen."""

import json
import os
import re
import shutil
import subprocess
import textwrap
from contextlib import ExitStack, nullcontext
from pathlib import Path

import pypto.language as pl
import pytest
from pypto import DataType, backend, codegen, ir, passes
from pypto._environment import toolchain_probe_env
from pypto.backend import pto_backend
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend.pto_backend import _generate_pto_bundle
from pypto.ir.builder import IRBuilder
from pypto.ir.op import tile
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.language.parser import parse_program
from pypto.runtime import ExecutionMode, pto_isa_include_dir
from pypto.runtime._vpto import REG_SPILL_GUARD_FLAG, ptoas_flags_for_source
from pypto.runtime.debug.pto_rebuild import rebuild_kernel_cpp_from_pto
from test_reg_codegen import SPAN, build_kernel, compile_review_pto


@pytest.fixture(autouse=True)
def a5_backend():
    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend950)
    yield
    backend.reset_for_testing()


def compile_vf_bundle(bundle, tmp_path):
    """Compile real caller and helper PTO, without rewriting backend output."""
    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable; use --require-ptoas to make this an error")
    units = [("caller", bundle.caller_source, ["--enable-insert-sync"])]
    units.extend(
        (
            f"helper_{index}",
            helper.source,
            list(ptoas_flags_for_source(helper.source, emit_llvm=True)),
        )
        for index, helper in enumerate(bundle.helpers)
    )
    for name, source, flags in units:
        path = tmp_path / f"{name}.pto"
        output = tmp_path / (f"{name}.cpp" if name == "caller" else f"{name}.ll")
        path.write_text(source)
        result = subprocess.run(
            [compiler, str(path), "--pto-arch=a5", "--pto-level=level3", *flags, "-o", str(output)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert result.returncode == 0, f"{path}\n{source}\n{result.stderr}"
        assert output.is_file() and output.stat().st_size > 0


@pytest.mark.ptoas_compile
def test_bundle_column_vector(tmp_path):
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(src: pl.Tensor[[64, 1], pl.FP32]):
        data = pl.tile.load(src, [0, 0], [64, 1], target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            x = pl.reg.load(data, lanes=64)
            _out = pl.reg.store(data, 0, x)

    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        program = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(
            ir.Program([kernel], "ColumnVector", SPAN)
        )
    compile_vf_bundle(codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False), tmp_path)


def test_dynamic_nz_store_does_not_initialize_static_row():
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(offset: pl.Scalar[pl.INDEX]):
        nz: pl.Tile[
            [16, 64],
            pl.FP32,
            pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
        ] = pl.tile.create([16, 64], pl.FP32, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            value = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
            mask = pl.reg.active_mask(8, lanes=64)
            written = pl.reg.store(nz, offset, value, mask, block_stride=16)
            _read = pl.reg.load(written, 0, lanes=64, block_stride=16)

    with passes.PassContext([]), pytest.raises(ValueError, match="uninitialized"):
        passes.init_mem_ref()(ir.Program([kernel], "DynamicNZ", SPAN))


@pytest.mark.parametrize("pitch", [16, 17])
@pytest.mark.parametrize("initialized", [True, False])
def test_external_nz_load(pitch, initialized):
    compact = ", compact=pl.CompactMode.row_plus_one" if pitch == 17 else ""
    annotation = f"""pl.Tile[
        [16, 64], pl.FP32, pl.Mem.Vec,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512{compact}),
    ]"""
    param = f"nz: {annotation}" if initialized else ""
    init = (
        ""
        if initialized
        else f"nz: {annotation} = pl.tile.create([16, 64], pl.FP32, target_memory=pl.Mem.Vec)"
    )
    kernel = pl.parse(
        f"""@pl.function(type=pl.FunctionType.AIV)
def kernel({param}):
    {init}
    with pl.reg_scope():
        x = pl.reg.load(nz, 120, lanes=64, block_stride={pitch})
        _out = pl.reg.store(nz, 0, x)
"""
    )
    assert isinstance(kernel, ir.Function)
    with (
        passes.PassContext([]),
        nullcontext() if initialized else pytest.raises(ValueError, match="uninitialized"),
    ):
        passes.init_mem_ref()(ir.Program([kernel], "ExternalNZ", SPAN))


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("dtype,lanes", [(DataType.FP32, 128), (DataType.BF16, 256)])
def test_bundle_block_strided_register_load(dtype, lanes, tmp_path):
    @pl.function(type=pl.FunctionType.AIV)
    def kernel():
        src = pl.tile.full([lanes * 2], dtype=dtype, value=1.0)
        dst = pl.tile.create([lanes], dtype=dtype, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            value = pl.reg.load(src, lanes=lanes, block_stride=2)
            _out = pl.reg.store(dst, value=value)

    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([kernel], "BlockStridedLoad", SPAN))
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    (helper,) = bundle.helpers
    assert "arith.constant 2 : i16" in helper.source
    vpto = compile_review_pto(helper.source, tmp_path, level="level3").read_text()
    assert vpto.count("pto.vsldb ") == 2
    # The second physical load advances by stride * lanes per register.
    assert f"arith.constant {lanes} : index" in vpto
    compile_vf_bundle(bundle, tmp_path)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    "dtype,pitch",
    [
        ("FP8E4M3FN", 17),
        *((dtype, 16) for dtype in ("FP8E4M3FN", "FP8E5M2", "FP8E8M0", "HF8", "FP4E2M1X2", "FP4E1M2X2")),
    ],
)
def test_bundle_encoded_physical_nz_roundtrip(dtype, pitch, tmp_path):
    # Each panel has 16 data rows and optionally a padding row. The last
    # data row starts at 15 * 32 = 480 byte carriers in the first panel.
    compact = ", compact=pl.CompactMode.row_plus_one" if pitch == 17 else ""
    kernel = pl.parse(
        f"""@pl.function(type=pl.FunctionType.AIV)
def kernel(src: pl.Tensor[[1, 256], pl.{dtype}]):
    data = pl.tile.load(src, [0, 0], [1, 256], target_memory=pl.Mem.Vec)
    nz: pl.Tile[
        [16, 256], pl.{dtype}, pl.Mem.Vec,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512{compact}),
    ] = pl.tile.create([16, 256], pl.{dtype}, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        x = pl.reg.load(data, lanes=256)
        written = pl.reg.store(nz, 480, x, block_stride={pitch})
        y = pl.reg.load(written, 480, lanes=256, block_stride={pitch})
        mask = pl.reg.active_mask(128, lanes=256)
        out = pl.reg.store(data, 0, y, mask)
"""
    )
    assert isinstance(kernel, ir.Function)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        program = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(
            ir.Program([kernel], "EncodedNZ", SPAN)
        )
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    (helper,) = bundle.helpers
    # Scale bytes must survive the E8M0 pointer cast without numeric conversion.
    if dtype == "FP8E8M0":
        inline = codegen.PTOCodegen().generate(program, emit_source_loc=False)
        for source in (inline, helper.source):
            assert "!pto.ptr<!pto.f8E8M0, ub> -> !pto.ptr<ui8, ub>" in source
            assert "!pto.vmi.vreg<256xui8>" in source
            assert "pto.vmi.vcvt" not in source
    assert f"arith.constant {pitch} : i16" in helper.source
    compile_vf_bundle(bundle, tmp_path)
    llvm = (tmp_path / "helper_0.ll").read_text()
    assert re.search(r"getelementptr i8, .*i64 480", llvm)
    # A5 encodes the block stride in the upper half of the control word.
    for op in ("vsstb", "vsldb"):
        assert re.search(rf"call .*@llvm\.hivm\.{op}\.v256i8\(.*i32 {pitch << 16},", llvm)


@pytest.mark.ptoas_compile
def test_bundle_fp8_scale_loads_use_typed_stride(tmp_path):
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(src: pl.Tensor[[16, 288], pl.FP8E4M3FN]):
        records = pl.tile.load(src, [0, 0], [16, 288], target_memory=pl.Mem.Vec)
        dst = pl.tile.create([512], pl.UINT8, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            first = pl.reg.load(records, 256, lanes=256, block_stride=9)
            second = pl.reg.load(records, 2560, lanes=256, block_stride=9)
            lo = pl.reg.interpret_cast(first, dtype=pl.UINT8)
            hi = pl.reg.interpret_cast(second, dtype=pl.UINT8)
            updated = pl.reg.store(dst, value=lo)
            _out = pl.reg.store(updated, 256, hi)

    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([kernel], "ScaleGroups", SPAN))
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    (helper,) = bundle.helpers
    vpto = compile_review_pto(helper.source, tmp_path, level="level3").read_text()
    loads = [line for line in vpto.splitlines() if "pto.vsldb " in line]
    assert len(loads) == 2 and all("!pto.vreg<256xf8E4M3FN>" in line for line in loads)
    compile_vf_bundle(bundle, tmp_path)
    llvm = (tmp_path / "helper_0.ll").read_text()
    # The packed control word carries stride 9 in its high half. The two
    # independent bases advance by 8 * 288 bytes without a post-update.
    calls = [line for line in llvm.splitlines() if "call <256 x i8> @llvm.hivm.vsldb." in line]
    assert len(calls) == 2 and all(f"i32 {9 << 16}, i32 0" in line for line in calls)
    for offset in (256, 2560):
        assert re.search(rf"getelementptr i8, .*i64 {offset}\b", llvm)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("dtype,element", [(pl.FP32, "float"), (pl.UINT32, "i32")])
def test_bundle_repeat_block_loads(dtype, element, tmp_path):
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(src: pl.Tensor[[1, 24], dtype]):
        tile = pl.tile.load(src, [0, 0], [1, 24], target_memory=pl.Mem.Vec)
        buf = pl.reshape(tile, [24])
        dst = pl.tile.create([128], dtype, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            first = pl.reg.load(buf, 8, lanes=64, repeat_block=True)
            last = pl.reg.load(buf, 16, lanes=64, repeat_block=True)
            updated = pl.reg.store(dst, value=first)
            _out = pl.reg.store(updated, 64, last)

    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([kernel], "RepeatBlock", SPAN))
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    (helper,) = bundle.helpers
    inline = codegen.PTOCodegen().generate(program, emit_source_loc=False)
    for source in (inline, helper.source):
        loads = [line for line in source.splitlines() if "pto.vlds " in line]
        assert len(loads) == 2 and all('dist = "BRC_BLK"' in line for line in loads)
        assert "pto.vmi." not in source and "pto.vgather" not in source
    compile_vf_bundle(bundle, tmp_path)
    llvm = (tmp_path / "helper_0.ll").read_text()
    calls = [line for line in llvm.splitlines() if f"call <64 x {element}> @llvm.hivm.vldsx1." in line]
    assert len(calls) == 2 and all("i32 15, i32 0" in line for line in calls)
    # The two RoPE blocks advance by eight words, independent of the 64-lane result.
    for offset in (8, 16):
        assert re.search(rf"getelementptr {element}, .*i64 {offset}\b", llvm)


def test_repeat_block_rejects_strided_access_in_same_scope():
    @pl.function(type=pl.FunctionType.AIV)
    def kernel():
        src = pl.tile.full([128], pl.FP32, 1.0)
        dst = pl.tile.create([64], pl.FP32, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            x = pl.reg.load(src, lanes=64, block_stride=2)
            factor = pl.reg.load(src, 120, lanes=64, repeat_block=True)
            scaled = pl.reg.mul(x, factor)
            _out = pl.reg.store(dst, value=scaled)

    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([kernel], "MixedLoadModes", SPAN))
    with pytest.raises(ValueError, match="micro lowering does not support block_stride"):
        codegen.PTOCodegen().generate_bundle(program)


def test_repeat_block_rejects_squeeze_store_in_same_scope():
    @pl.function(type=pl.FunctionType.AIV)
    def kernel():
        src = pl.tile.full([8], pl.UINT32, 17)
        dst = pl.tile.create([64], pl.UINT32, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            initial = pl.reg.squeeze_store_init(dst)
            value = pl.reg.load(src, 0, lanes=64, repeat_block=True)
            keep = pl.reg.full_mask(lanes=64)
            updated = pl.reg.squeeze_store_step(initial, dst, value, keep)
            _out = pl.reg.squeeze_store_flush(updated, dst)

    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([kernel], "MixedSqueezeStore", SPAN))
    # BRC_BLK selects physical registers for the entire scope, even when the
    # stream opens first. Neither emitter can feed those registers to VMI.
    for emit in (codegen.PTOCodegen().generate, codegen.PTOCodegen().generate_bundle):
        with pytest.raises(
            ValueError, match="separate RegScopes for repeat_block loads and VMI squeeze stores"
        ):
            emit(program)


@pytest.mark.ptoas_compile
def test_repeat_block_preserves_strided_load_in_separate_scope(tmp_path):
    @pl.function(type=pl.FunctionType.AIV)
    def kernel():
        src = pl.tile.full([128], pl.FP32, 1.0)
        dst = pl.tile.create([128], pl.FP32, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            block = pl.reg.load(src, 120, lanes=64, repeat_block=True)
            first = pl.reg.store(dst, value=block)
        with pl.reg_scope():
            strided = pl.reg.load(src, lanes=64, block_stride=2)
            _out = pl.reg.store(first, 64, strided)

    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([kernel], "SeparateLoadModes", SPAN))
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    physical, virtual = bundle.helpers
    assert 'dist = "BRC_BLK"' in physical.source
    assert "pto.vmi.vload " in virtual.source and "arith.constant 2 : i16" in virtual.source
    compile_vf_bundle(bundle, tmp_path)


@pytest.mark.ptoas_compile
def test_repeat_block_rope_and_index_mask(tmp_path):
    @pl.function(type=pl.FunctionType.AIV)
    def kernel():
        factors = pl.tile.full([16], pl.FP32, 1.0)
        indices = pl.tile.full([8], pl.UINT32, 1)
        data = pl.tile.full([128], pl.FP32, 2.0)
        dst = pl.tile.create([64], pl.FP32, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            cos = pl.reg.load(factors, 0, lanes=64, repeat_block=True)
            sin = pl.reg.load(factors, 8, lanes=64, repeat_block=True)
            ids = pl.reg.load(indices, lanes=64, repeat_block=True)
            full = pl.reg.full_mask(lanes=64)
            valid = pl.reg.compares(ids, 32, full, predicate="lt")
            x = pl.reg.load(data, lanes=64)
            y = pl.reg.load(data, 64, lanes=64)
            acc = pl.reg.mul(x, cos)
            neg_sin = pl.reg.neg(sin)
            rotated = pl.reg.mula(acc, y, neg_sin)
            _out = pl.reg.store(dst, value=rotated, mask=valid)

    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([kernel], "BlockConsumers", SPAN))
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    (helper,) = bundle.helpers
    assert helper.source.count('dist = "BRC_BLK"') == 3
    assert all(op in helper.source for op in ("pto.vcmps ", "pto.vmul ", "pto.vneg ", "pto.vmula "))
    compile_vf_bundle(bundle, tmp_path)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("dtype", [DataType.FP16, DataType.BF16, DataType.INT16, DataType.INT32])
@pytest.mark.parametrize("saturate", [True, False])
def test_bundle_masked_register_conversion(dtype, saturate, tmp_path):
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(scalar: pl.Scalar[pl.FP32], count: pl.Scalar[pl.INDEX]):
        dst = pl.tile.create([128], dtype=dtype, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            value = pl.reg.broadcast(scalar, dtype=pl.FP32, lanes=128)
            keep = pl.reg.active_mask(count, lanes=128)
            result = pl.reg.convert(value, dtype=dtype, saturate=saturate, mask=keep)
            _out = pl.reg.store(dst, value=result)

    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([kernel], "MaskedConvert", SPAN))
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    (helper,) = bundle.helpers
    convert = next(line for line in helper.source.splitlines() if "pto.vmi.vcvt" in line)
    if dtype == DataType.BF16:
        assert '%keep {pmode = "zero"}' in helper.source
        assert "pto.vmi.vcvt %convert_masked_input " in convert
        assert "!pto.vmi.mask" not in convert
    else:
        assert "pto.vmi.vcvt %value, %keep" in convert
        assert "!pto.vmi.vreg<128xf32>, !pto.vmi.mask<128xpred>" in convert
    vpto = compile_review_pto(helper.source, tmp_path, level="level3").read_text()
    # 128 FP32 lanes occupy two physical registers, each with a source predicate.
    predicates = re.findall(r"(%[^ ,]+), %[^ ]+ = pto\.plt_b32 ", vpto)
    assert vpto.count("pto.vcvt ") == 2
    predicate_op = r"vor %[^ ,]+," if dtype == DataType.BF16 else "vcvt"
    conversion_masks = re.findall(rf"pto\.{predicate_op} %[^ ,]+, (%[^ ,]+) .*? !pto\.mask<b32>", vpto)
    assert len(predicates) == 2
    assert sorted(conversion_masks) == sorted(predicates)
    compile_vf_bundle(bundle, tmp_path)


@pytest.mark.ptoas_compile
def test_bundle_preserves_call_order_storage_and_diagnostic_output(tmp_path):
    generator = codegen.PTOCodegen()
    program = build_kernel()
    bundle = generator.generate_bundle(program, emit_source_loc=False)
    compile_vf_bundle(bundle, tmp_path)
    assert len(bundle.helpers) == 1
    helper = bundle.helpers[0]
    assert bundle.entry_helpers == {"register_kernel": [helper.symbol]}
    assert helper.parameter_types == ["!pto.ptr<f32, ub>"]
    assert helper.parameter_effects == ["read", "readwrite"]
    assert all(t.startswith("!pto.tile_buf<") for t in helper.caller_parameter_types)
    assert helper.adapter_symbol == helper.symbol + "_tile_adapter"
    caller = bundle.caller_source
    assert "pto.vecscope" not in caller
    assert "pto.vmi." not in caller
    assert caller.count("pto.tile_buf_addr") == 1
    assert f"func.func private @{helper.symbol}(" in caller
    main, adapter = caller.split(f"func.func private @{helper.adapter_symbol}(")
    call = main.index(f"func.call @{helper.adapter_symbol}")
    assert call < main.index("pto.tadd")
    assert "pto.tile_buf_addr" not in main
    assert "pto.barrier" not in caller
    assert 'pto.ptodsl.subkernel_helper = "simd"' in adapter
    assert 'pto.tileop.effects = ["read", "readwrite"]' in adapter
    assert f"func.call @{helper.symbol}(%ptr0)" in adapter
    assert "pto.tile_buf" not in helper.source
    assert "pto.alloc_tile" not in helper.source
    assert "pto.vmi.vadd" in helper.source
    assert "pto.vmi.vstore" in helper.source

    diagnostic = generator.generate(program, emit_source_loc=False)
    assert "pto.vecscope" in diagnostic
    assert "__pypto_vf_" not in diagnostic
    again = generator.generate_bundle(program, emit_source_loc=False)
    assert again.caller_source == caller
    assert again.helpers[0].source == helper.source
    assert again.entry_helpers == bundle.entry_helpers


def test_bundle_ownership_resets_after_other_programs_and_failed_generation():
    generator = codegen.PTOCodegen()
    program = build_kernel()
    bundle = generator.generate_bundle(program, emit_source_loc=False)
    expected = {"register_kernel": [bundle.helpers[0].symbol]}
    assert bundle.entry_helpers == expected
    entries = [
        ir.Function(name, [], [], ir.SeqStmts([], SPAN), SPAN, type=function_type)
        for name, function_type in (
            ("cube", ir.FunctionType.AIC),
            ("vector", ir.FunctionType.AIV),
            ("incore", ir.FunctionType.InCore),
        )
    ]
    empty = generator.generate_bundle(ir.Program(entries, "NoHelpers", SPAN))
    assert empty.helpers == []
    assert empty.entry_helpers == {"cube": [], "incore": [], "vector": []}

    main = program.get_function("register_kernel")
    assert main is not None
    with pytest.raises(ValueError, match="grouped/peer functions"):
        generator.generate_bundle(ir.Program([*entries, main], "UnsupportedPeers", SPAN))
    # A failed invocation and diagnostic generation must not leak entries or
    # mutate a bundle already returned to the caller.
    generator.generate(program, emit_source_loc=False)
    again = generator.generate_bundle(program, emit_source_loc=False)
    assert again.entry_helpers == bundle.entry_helpers == expected


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("stop", [0, 1, 2, 32768, 65535])
def test_required_hardware_loop_bundle_preserves_loop(stop, tmp_path):
    builder = IRBuilder()
    with builder.function("required_loop", span=SPAN, type=ir.FunctionType.AIV) as f:
        tile_type = ir.TileType([128], DataType.FP32, memory_space=ir.MemorySpace.Vec)
        src = builder.let("src", tile.full([128], DataType.FP32, 1.0), type=tile_type)
        dst = builder.let("dst", tile.full([128], DataType.FP32, 0.0), type=tile_type)
        index = ir.Var("chunk", ir.ScalarType(DataType.INDEX), SPAN)
        with builder.reg_scope(SPAN):
            with builder.for_loop(index, 0, stop, 1, hardware_loop_policy=ir.HardwareLoopPolicy.Require):
                offset = ir.Mul(index, ir.ConstInt(0, DataType.INDEX, SPAN), DataType.INDEX, SPAN)
                x = builder.emit_reg("x", "reg.load", [src, offset], {"lanes": 64}, SPAN)
                y = builder.emit_reg("y", "reg.mul", [x, x], span=SPAN)
                builder.emit_reg_store("stored", dst, y, offset=offset, span=SPAN)
    program = ir.Program([f.get_result()], "RequiredLoop", SPAN)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(program)
    generator = codegen.PTOCodegen()
    bundle = generator.generate_bundle(program, emit_source_loc=False)
    compile_vf_bundle(bundle, tmp_path)
    helper = bundle.helpers[0]
    assert "pypto.hardware_loop" not in helper.source
    assert helper.source.count("scf.for") == 1
    assert helper.source.count("pto.vmi.vmul") == 1


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("depth", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("stop_dtype", [None, DataType.INDEX, DataType.INT32, DataType.UINT32])
def test_hardware_loop_depth_and_dynamic_capture(depth, stop_dtype, tmp_path):
    # The former helper gate rejected any nesting/dynamic stop before PTOAS.
    builder = IRBuilder()
    # IRBuilder invokes the IR verifier before a codegen entry point is reached.
    validation = pytest.raises(ValueError, match="HWL_DEPTH") if depth == 5 else nullcontext()
    with validation, builder.function("nested_loop", span=SPAN, type=ir.FunctionType.AIV) as f:
        stop = f.param("stop", ir.ScalarType(stop_dtype)) if stop_dtype is not None else 2
        tile_type = ir.TileType([128], DataType.FP32, memory_space=ir.MemorySpace.Vec)
        dst = builder.let("dst", tile.full([128], DataType.FP32, 0.0), type=tile_type)
        with builder.reg_scope(SPAN), ExitStack() as stack:
            for level in range(depth):
                index = ir.Var(f"i{level}", ir.ScalarType(DataType.INDEX), SPAN)
                stack.enter_context(
                    builder.for_loop(index, 0, stop, 1, hardware_loop_policy=ir.HardwareLoopPolicy.Require)
                )
            offset = ir.Mul(index, ir.ConstInt(64, DataType.INDEX, SPAN), DataType.INDEX, SPAN)
            x = builder.emit_reg("x", "reg.load", [dst, offset], {"lanes": 64}, SPAN)
            builder.emit_reg_store("stored", dst, x, offset=offset, span=SPAN)
    if depth == 5:
        return
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([f.get_result()], "Nested", SPAN))
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    compile_vf_bundle(bundle, tmp_path)
    helper = bundle.helpers[0]
    assert helper.source.count("scf.for") == depth
    assert "pypto.hardware_loop" not in helper.source
    assert "llvm.hivm" not in helper.source
    if stop_dtype is not None:
        assert (
            helper.parameter_types[-1]
            == {DataType.INDEX: "index", DataType.INT32: "i32", DataType.UINT32: "ui32"}[stop_dtype]
        )


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    "feature",
    [
        "dependent_stop",
        "offset_add",
        "scalar_compare",
        "unsigned_add",
        "unsigned_div",
        "unsigned_mod",
        "unsigned_not",
        "unsigned_neg",
        "unsigned_abs",
        "unsigned_logical_not",
        "unsigned_widen",
        "unsigned_to_index",
        "unsigned_compare",
        "unsigned_eq",
        "power",
    ],
)
def test_hardware_loop_scalar_expressions_compile(feature, tmp_path):
    """Former LLVM rewrites confused body adds/comparisons and dependent bounds."""
    builder = IRBuilder()
    with builder.function("loop_expressions", span=SPAN, type=ir.FunctionType.AIV) as f:
        dtype = DataType.UINT32 if feature.startswith("unsigned_") else DataType.INT32
        stop = f.param("stop", ir.ScalarType(dtype))
        if feature.startswith("unsigned_"):
            stop = ir.Add(stop, ir.ConstInt(1, dtype, SPAN), dtype, SPAN)
            if feature in ("unsigned_div", "unsigned_mod"):
                operation = ir.FloorDiv if feature == "unsigned_div" else ir.FloorMod
                stop = operation(stop, ir.ConstInt(2, dtype, SPAN), dtype, SPAN)
            elif feature == "unsigned_not":
                stop = ir.BitNot(stop, dtype, SPAN)
            elif feature == "unsigned_neg":
                stop = ir.Neg(stop, dtype, SPAN)
            elif feature in ("unsigned_widen", "unsigned_to_index"):
                target_dtype = DataType.UINT64 if feature == "unsigned_widen" else DataType.INDEX
                stop = ir.Cast(stop, target_dtype, SPAN)
            elif feature == "unsigned_abs":
                stop = ir.Abs(stop, dtype, SPAN)
            elif feature == "unsigned_logical_not":
                stop = ir.cast(ir.Not(stop, DataType.BOOL, SPAN), DataType.INT32, SPAN)
            elif feature in ("unsigned_compare", "unsigned_eq"):
                comparison = ir.Lt if feature == "unsigned_compare" else ir.Eq
                stop = ir.cast(
                    comparison(stop, ir.ConstInt(65535, dtype, SPAN), DataType.BOOL, SPAN),
                    DataType.INT32,
                    SPAN,
                )
        elif feature == "power":
            stop = ir.Pow(stop, ir.ConstInt(2, dtype, SPAN), dtype, SPAN)
        dst = builder.let("dst", tile.full([192], dtype=DataType.FP32, value=0))
        outer = ir.Var("outer", ir.ScalarType(DataType.INDEX), SPAN)
        with (
            builder.reg_scope(SPAN),
            builder.for_loop(outer, 0, stop, 1, hardware_loop_policy=ir.HardwareLoopPolicy.Require),
            ExitStack() as nested,
        ):
            index = outer
            if feature == "dependent_stop":
                index = ir.Var("inner", ir.ScalarType(DataType.INDEX), SPAN)
                nested.enter_context(
                    builder.for_loop(index, 0, outer, 1, hardware_loop_policy=ir.HardwareLoopPolicy.Require)
                )
            base = (
                ir.Add(index, ir.ConstInt(1, DataType.INDEX, SPAN), DataType.INDEX, SPAN)
                if feature == "offset_add"
                else index
            )
            # Modulo keeps every dynamic count in-bounds without range proofs.
            offset = ir.Mul(
                ir.FloorMod(base, ir.ConstInt(2, DataType.INDEX, SPAN), DataType.INDEX, SPAN),
                ir.ConstInt(64, DataType.INDEX, SPAN),
                DataType.INDEX,
                SPAN,
            )
            x = builder.emit_reg("x", "reg.load", [dst, offset], {"lanes": 64}, SPAN)
            if feature == "scalar_compare":
                flag = builder.let(
                    "flag", ir.Lt(index, ir.ConstInt(8, DataType.INDEX, SPAN), DataType.BOOL, SPAN)
                )
                numeric = builder.let("numeric", ir.cast(flag, DataType.FP32, SPAN))
                value = builder.emit_reg(
                    "value", "reg.broadcast", [numeric], {"lanes": 64, "dtype": DataType.FP32}, SPAN
                )
                x = builder.emit_reg("sum", "reg.add", [x, value], span=SPAN)
            builder.emit_reg_store("stored", dst, x, offset=offset, span=SPAN)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([f.get_result()], "Expressions", SPAN))
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    assert bundle.helpers[0].source.count("scf.for") == (2 if feature == "dependent_stop" else 1)
    if feature.startswith("unsigned_"):
        assert re.search(r"arith.addi .* : i32", bundle.helpers[0].source)
        assert not re.search(r"arith\.\w+ .* : ui32", bundle.helpers[0].source)
        if feature not in ("unsigned_compare", "unsigned_eq", "unsigned_logical_not"):
            assert "arith.index_castui" in bundle.helpers[0].source
    if feature == "power":
        assert bundle.helpers[0].source.count("arith.muli") >= 2
    if feature == "unsigned_compare":
        assert "arith.cmpi ult" in bundle.helpers[0].source
    compile_vf_bundle(bundle, tmp_path)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("dtype", [DataType.INT8, DataType.INT16, DataType.INT64, DataType.UINT64])
def test_hardware_loop_dynamic_integer_stop_needs_no_range_proof(dtype, tmp_path):
    builder = IRBuilder()
    with builder.function("bad_stop", span=SPAN, type=ir.FunctionType.AIV) as f:
        stop = f.param("stop", ir.ScalarType(dtype))
        with (
            builder.reg_scope(SPAN),
            builder.for_loop(
                ir.Var("i", ir.ScalarType(DataType.INDEX), SPAN),
                0,
                stop,
                1,
                hardware_loop_policy=ir.HardwareLoopPolicy.Require,
            ),
        ):
            builder.emit_reg("mask", "reg.full_mask", [], {"lanes": 64}, SPAN)
    bundle = codegen.PTOCodegen().generate_bundle(ir.Program([f.get_result()], "DynamicStop", SPAN))
    compile_vf_bundle(bundle, tmp_path)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    "dtype,element,scalar_type",
    [(DataType.FP32, "f32", "f32"), (DataType.INT32, "si32", "i32"), (DataType.UINT32, "ui32", "ui32")],
)
def test_captures_scalar_once_and_collapses_store_versions(dtype, element, scalar_type, tmp_path):
    builder = IRBuilder()
    with builder.function("scalar_capture", span=SPAN, type=ir.FunctionType.AIV) as f:
        scalar = f.param("scale", ir.ScalarType(dtype))
        dst = builder.let(
            "dst",
            tile.full([128], dtype=dtype, value=0),
            type=ir.TileType([128], dtype, memory_space=ir.MemorySpace.Vec),
        )
        with builder.reg_scope(SPAN):
            x = builder.emit_reg("x", "reg.broadcast", [scalar], {"lanes": 64, "dtype": dtype}, SPAN)
            y = builder.emit_reg("y", "reg.broadcast", [scalar], {"lanes": 64, "dtype": dtype}, SPAN)
            first = builder.emit_reg_store("first", dst, x, span=SPAN)
            builder.emit_reg_store("second", first, y, span=SPAN)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([f.get_result()], "Captures", SPAN))
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    compile_vf_bundle(bundle, tmp_path)
    assert bundle.helpers[0].parameter_types == [f"!pto.ptr<{element}, ub>", scalar_type]
    assert bundle.helpers[0].capture_base_indices == [0, -1]
    assert bundle.helpers[0].parameter_effects == ["readwrite", "none"]
    assert bundle.helpers[0].caller_parameter_types[1] == scalar_type
    assert bundle.caller_source.count("pto.tile_buf_addr") == 1
    assert bundle.helpers[0].source.count("pto.vmi.vstore") == 2


@pytest.mark.ptoas_compile
def test_index_capture_keeps_local_cast_inside_helper(tmp_path):
    builder = IRBuilder()
    with builder.function("index_capture", span=SPAN, type=ir.FunctionType.AIV) as f:
        count = f.param("count", ir.ScalarType(DataType.INDEX))
        with builder.reg_scope(SPAN):
            local = builder.let("count_i32", ir.cast(count, DataType.INT32, SPAN))
            mask = builder.emit_reg("mask", "reg.active_mask", [count], {"lanes": 64}, SPAN)
            x = builder.emit_reg("x", "reg.broadcast", [local], {"lanes": 64, "dtype": DataType.INT32}, SPAN)
            builder.emit_reg("sum", "reg.add", [x, x, mask], span=SPAN)
    bundle = codegen.PTOCodegen().generate_bundle(ir.Program([f.get_result()], "IndexCapture", SPAN))
    compile_vf_bundle(bundle, tmp_path)
    assert bundle.helpers[0].parameter_types == ["index"]
    assert bundle.helpers[0].caller_parameter_types == ["index"]
    assert bundle.helpers[0].parameter_effects == ["none"]
    assert "pto.tile_buf_addr" not in bundle.caller_source
    assert "arith.index_cast" in bundle.helpers[0].source
    assert "arith.index_cast" not in bundle.caller_source
    assert "pto.vmi.create_mask %arg0 : index" in bundle.helpers[0].source


@pytest.mark.ptoas_compile
def test_same_named_scalar_captures_keep_distinct_identity(tmp_path):
    builder = IRBuilder()
    with builder.function("capture_identity", span=SPAN, type=ir.FunctionType.AIV) as f:
        first = f.param("scale", ir.ScalarType(DataType.FP32))
        second = f.param("scale", ir.ScalarType(DataType.FP32))
        with builder.reg_scope(SPAN):
            x = builder.emit_reg("x", "reg.broadcast", [second], {"lanes": 64, "dtype": DataType.FP32}, SPAN)
            y = builder.emit_reg("y", "reg.broadcast", [first], {"lanes": 64, "dtype": DataType.FP32}, SPAN)
            builder.emit_reg("z", "reg.add", [x, y], span=SPAN)
    bundle = codegen.PTOCodegen().generate_bundle(ir.Program([f.get_result()], "CaptureIdentity", SPAN))
    compile_vf_bundle(bundle, tmp_path)
    helper = bundle.helpers[0]
    assert helper.parameter_types == ["f32", "f32"]
    broadcasts = [line for line in helper.source.splitlines() if "pto.vmi.vbr" in line]
    assert len(broadcasts) == 2
    assert "%arg0" in broadcasts[0] and "%arg1" in broadcasts[1]


@pytest.mark.parametrize("dtype", [DataType.FP16, DataType.BF16])
def test_unsupported_scalar_capture_reports_source(dtype):
    builder = IRBuilder()
    with builder.function("unsupported_capture", span=SPAN, type=ir.FunctionType.AIV) as f:
        scalar = f.param("scale", ir.ScalarType(dtype), span=SPAN)
        with builder.reg_scope(SPAN):
            builder.emit_reg("x", "reg.broadcast", [scalar], {"lanes": 64, "dtype": dtype}, SPAN)
    with pytest.raises(ValueError, match="VF scalar capture supports") as error:
        codegen.PTOCodegen().generate_bundle(ir.Program([f.get_result()], "UnsupportedCapture", SPAN))
    assert "register_kernel.py" in str(error.value)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(("preceding_loop", "yield_tile"), [(False, False), (True, False), (False, True)])
def test_vf_uniform_branch_guards_store(preceding_loop, yield_tile, tmp_path):
    builder = IRBuilder()
    with builder.function("conditional_store", span=SPAN, type=ir.FunctionType.AIV) as f:
        row = f.param("row", ir.ScalarType(DataType.INDEX), SPAN)
        tile_type = ir.TileType([128], DataType.INT16, memory_space=ir.MemorySpace.Vec)
        dst = builder.let("dst", tile.full([128], DataType.INT16, 0), type=tile_type)
        with builder.reg_scope(SPAN):
            if preceding_loop:
                index = ir.Var("i", ir.ScalarType(DataType.INDEX), SPAN)
                with builder.for_loop(index, 0, 2, 1, hardware_loop_policy=ir.HardwareLoopPolicy.Require):
                    builder.emit_reg("mask", "reg.full_mask", [], {"lanes": 128}, SPAN)
            condition = ir.Gt(row, ir.ConstInt(0, DataType.INDEX, SPAN), DataType.BOOL, SPAN)
            with builder.if_stmt(condition, SPAN) as branch:
                if yield_tile:
                    branch.return_var("merged", tile_type, SPAN)
                word = builder.emit_reg(
                    "word",
                    "reg.broadcast",
                    [ir.ConstInt(1, DataType.INT16, SPAN)],
                    {"lanes": 128, "dtype": DataType.INT16},
                    SPAN,
                )
                written = builder.emit_reg_store("written", dst, word, span=SPAN)
                if yield_tile:
                    # The merged Tile has no uses inside this VF.
                    builder.set_yield([written], SPAN)
                    branch.else_(SPAN)
                    builder.set_yield([dst], SPAN)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([f.get_result()], "ConditionalStore", SPAN))
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    (helper,) = bundle.helpers
    assert helper.parameter_effects == ["readwrite", "none"]
    assert helper.source.count("scf.for") == int(preceding_loop)
    assert helper.source.count("pto.vmi.vstore") == 1
    assert "pto.vmi.vstore" in helper.source.split("scf.if", 1)[1].split("}", 1)[0]
    compile_vf_bundle(bundle, tmp_path)


@pytest.mark.ptoas_compile
def test_vf_folded_tile_store_yields_capture(tmp_path):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(self, n: pl.Scalar[pl.INDEX], out: pl.Out[pl.Tensor[[2, 128], pl.INT16]]):
            src = pl.tile.full([128], dtype=pl.INT16, value=1)
            dst = pl.tile.full([128], dtype=pl.INT16, value=0)
            # Folding the inner store leaves the captured dst only in the
            # branch yields. The following load targets the merged Tile.
            for u in pl.unroll(0, 1):
                with pl.reg_scope():
                    v = pl.reg.load(src, lanes=128)
                    if n > 0:
                        if u > 0:
                            dst = pl.reg.store(dst, 0, v)
                    r = pl.reg.load(dst, lanes=128)
                    dst = pl.reg.store(dst, 0, r)
            out = pl.store(pl.reshape(dst, [1, 128]), [0, 0], out)
            return out

    program = ir.PassManager(ir.OptimizationStrategy.Default).run_passes(Before)
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    (helper,) = bundle.helpers
    assert "pto.vmi.vload" in helper.source.split("scf.if", 1)[1]
    assert helper.source.count("pto.vmi.vstore") == 1
    compile_vf_bundle(bundle, tmp_path)


@pytest.mark.parametrize("control_flow", ["for", "while"])
def test_control_flow_in_helper_is_explicitly_rejected(control_flow):
    builder = IRBuilder()
    generator = codegen.PTOCodegen()
    message = {
        "while": "WhileStmt.*RegScope",
        "for": "requires a signed scalar carry",
    }[control_flow]
    with pytest.raises(ValueError, match=message):
        with builder.function("control_flow", span=SPAN, type=ir.FunctionType.AIV) as f:
            with builder.reg_scope(SPAN):
                if control_flow == "for":
                    induction = ir.Var("i", ir.ScalarType(DataType.INDEX), SPAN)
                    context = builder.for_loop(induction, 0, 2, 1, span=SPAN)
                else:
                    context = builder.while_loop(ir.ConstBool(True, SPAN), span=SPAN)
                with context:
                    builder.emit_reg("mask", "reg.full_mask", [], {"lanes": 64}, SPAN)
        generator.generate_bundle(ir.Program([f.get_result()], "ControlFlow", SPAN))
    assert len(generator.generate_bundle(build_kernel()).helpers) == 1


def test_execution_driver_rejects_vf_without_physical_addresses():
    with pytest.raises(ValueError, match="physical addresses"):
        _generate_pto_bundle(
            build_kernel(), skip_ptoas=False, memory_planner=passes.MemoryPlanner.PTOAS, emit_source_loc=False
        )


def test_execution_driver_rejects_group_without_aic():
    with pytest.raises(ValueError, match="exactly one AIC and one AIV"):
        _generate_pto_bundle(
            build_kernel(),
            skip_ptoas=False,
            memory_planner=passes.MemoryPlanner.PYPTO,
            emit_source_loc=False,
            is_group=True,
        )


def mixed_local_program():
    vector = build_kernel().get_function("register_kernel")
    assert vector is not None
    cube = ir.Function("cube", [], [], ir.SeqStmts([], SPAN), SPAN, type=ir.FunctionType.AIC)
    return ir.Program([cube, vector], "MixedLocal", SPAN)


def _generate_access_bundle(functions, tmp_path, *, group=False):
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is unavailable")
    program = ir.Program(functions, "MixedAccess", SPAN)
    source, helpers, owners = _generate_pto_bundle(
        program,
        skip_ptoas=False,
        memory_planner=passes.MemoryPlanner.PYPTO,
        emit_source_loc=False,
        is_group=group,
    )
    unit = pto_backend._CodegenUnit(
        name=program.name,
        pto_code=source,
        funcs=functions,
        is_group=group,
        stage_record=pto_backend.StageRecord(name="test", start=0),
        helpers=helpers,
        entry_helpers=owners,
    )
    result = pto_backend._emit_unit(unit, str(tmp_path), skip_ptoas=False, ptoas=pto_backend._PTOASOptions())
    assert result.error is None, result.error
    return unit, result.files


def _access_bundle_compiler():
    if os.environ.get("ASCEND_HOME_PATH") and shutil.which("ccec") and shutil.which("bisheng"):
        compiler_module = pytest.importorskip("pypto.runtime.kernel_compiler")
        return compiler_module.KernelCompiler("a5")
    return None


def _compile_access_bundle(compiler, unit, files, tmp_path):
    for func in unit.funcs:
        core = "aic" if func.func_type == pl.FunctionType.AIC else "aiv"
        wrapper = f"kernels/{core}/{func.name}.cpp"
        sources = unit.runtime_sources()[func.name]
        for name in [wrapper, *sources]:
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(files[name])
        image = compiler.compile_incore(
            str(tmp_path / wrapper),
            core_type=core,
            pto_isa_root=str(Path(pto_isa_include_dir()).parent),
            runtime_name="tensormap_and_ringbuffer",
            vpto_sources=[str(tmp_path / name) for name in sources],
        )
        assert image.startswith(b"\x7fELF")


def _emit_access_bundle(functions, tmp_path, *, group=False):
    unit, files = _generate_access_bundle(functions, tmp_path, group=group)
    compiler = _access_bundle_compiler()
    if compiler is not None:
        _compile_access_bundle(compiler, unit, files, tmp_path)
    return unit, files


def _compile_scalar_helper(helper, tmp_path):
    source = tmp_path / "kernel.pto"
    output = tmp_path / "kernel.ll"
    source.write_text(helper.source)
    pto_backend._run_ptoas(
        str(source), str(output), ptoas_flags=["--pto-level=level3", "--emit-vpto-llvm-ir"]
    )
    return output.read_text()


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("core", ["AIV", "AIC"])
@pytest.mark.parametrize("width", [8, 16, 32, 64])
@pytest.mark.parametrize("signed", [True, False])
def test_scalar_device_helper_integer_widths(core, width, signed, tmp_path):
    dtype = f"{'INT' if signed else 'UINT'}{width}"
    program = pl.parse_program(f"""
@pl.program
class Width:
    @pl.function(type=pl.FunctionType.{core})
    def copy(self, flags: pl.InOut[pl.Tensor[[8], pl.{dtype}]], i: pl.Scalar[pl.INDEX]):
        value = pl.tensor.read(flags, i, cache=pl.CachePolicy.DCACHE_BYPASS)
        pl.tensor.write(flags, 0, value, cache=pl.CachePolicy.DCACHE_BYPASS)
""")
    program = ir.PassManager(ir.OptimizationStrategy.Default).run_passes(program)
    unit, _ = _emit_access_bundle([program.get_function("copy")], tmp_path)
    load, store = unit.helpers
    assert load.kind == store.kind == "scalar"
    assert "pto.ld_dev" in load.source and "pto.st_dev" in store.source
    for helper in (load, store):
        assert f"func.call @{helper.adapter_symbol}(" in unit.pto_code
    assert f"call i64 @llvm.hivm.LD.DEV.u{width}.GM" in _compile_scalar_helper(load, tmp_path)
    assert f"call void @llvm.hivm.ST.DEV.u{width}" in _compile_scalar_helper(store, tmp_path)


@pytest.mark.ptoas_compile
def test_scalar_access_keeps_peer_reservations_in_one_module(tmp_path):
    @pl.function(type=pl.FunctionType.AIC)
    def cube(flags: pl.InOut[pl.Tensor[[2], pl.INT32]]):
        peer = pl.import_peer_buffer(name="slot", peer_func="vector")
        pl.tensor.write(flags, 0, peer, cache=pl.CachePolicy.DCACHE_BYPASS)

    @pl.function(type=pl.FunctionType.AIV)
    def vector(flags: pl.InOut[pl.Tensor[[2], pl.INT32]]):
        base = pl.reserve_buffer(name="slot", size=256, base=256)
        observed = pl.tensor.read(flags, 0, cache=pl.CachePolicy.DCACHE_BYPASS)
        pl.tensor.write(flags, 1, observed + base, cache=pl.CachePolicy.DCACHE_BYPASS)

    unit, files = _emit_access_bundle([cube, vector], tmp_path, group=True)
    assert "pto.reserve_buffer" in unit.pto_code and "peer_func = @vector" in unit.pto_code
    for name, sources in unit.runtime_sources().items():
        core = "aic" if name == "cube" else "aiv"
        assert len(sources) == (1 if name == "cube" else 2)
        for path in sources:
            assert path.endswith(f"_{core}.pto")
            assert files[path].startswith("// pypto.device_callable: scalar ")
            assert f"_mix_{core}(" in files[f"kernels/{core}/{name}.cpp"]


@pytest.fixture
def manual_vf_access_bundle(tmp_path):
    @pl.function(type=pl.FunctionType.AIV)
    def vector(flags: pl.InOut[pl.Tensor[[2], pl.INT32]]):
        observed = pl.tensor.read(flags, 0, cache=pl.CachePolicy.DCACHE_BYPASS)
        with pl.reg_scope(auto_sync=False):
            pl.reg.mem_bar("VST_VLD")
        pl.tensor.write(flags, 1, observed, cache=pl.CachePolicy.DCACHE_BYPASS)

    return _generate_access_bundle([vector], tmp_path)


@pytest.mark.ptoas_compile
def test_scalar_access_preserves_manual_vf_policy(manual_vf_access_bundle):
    unit, files = manual_vf_access_bundle
    sources = unit.runtime_sources()["vector"]
    (vf,) = [path for path in sources if "// pypto.reg_auto_sync:" in files[path]]
    assert "// pypto.reg_auto_sync: false" in files[vf]
    assert 'pto.mem_bar "VST_VLD"' in files[vf]
    assert all(path.endswith(".pto") for path in sources)
    assert sum(files[p].startswith("// pypto.device_callable: scalar ") for p in sources) == 2


@pytest.mark.ptoas_compile
def test_scalar_access_manual_vf_device_compile(manual_vf_access_bundle, tmp_path):
    compiler = _access_bundle_compiler()
    if compiler is None:
        pytest.skip("A5 device toolchain is unavailable")

    # CANN 9.0 Bisheng rejects the spill guard. Remove this probe once all runners support it.
    _, bisheng = compiler._vpto_toolchain()
    target = ["--cce-aicore-arch=dav-c310-vec", "--cce-aicore-only"]
    probe = subprocess.run(
        [bisheng, *target, REG_SPILL_GUARD_FLAG, "-fsyntax-only", "-x", "cce", os.devnull],
        env=toolchain_probe_env(c_locale=True),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    unsupported = f"bisheng: error: unsupported option '{REG_SPILL_GUARD_FLAG}'"
    if probe.returncode == 1 and probe.stderr.strip() == unsupported:
        pytest.skip(f"Bisheng does not support {REG_SPILL_GUARD_FLAG}")
    assert probe.returncode == 0, probe.stderr
    unit, files = manual_vf_access_bundle
    _compile_access_bundle(compiler, unit, files, tmp_path)


@pytest.mark.ptoas_compile
def test_single_aiv_group_with_scalar_access(tmp_path):
    @pl.function(type=pl.FunctionType.AIV)
    def vector(flags: pl.InOut[pl.Tensor[[2], pl.INT32]]):
        word = pl.tensor.read(flags, 0, cache=pl.CachePolicy.DCACHE_BYPASS)
        pl.tensor.write(flags, 1, word, cache=pl.CachePolicy.DCACHE_BYPASS)

    unit, files = _emit_access_bundle([vector], tmp_path, group=True)
    load, store = unit.runtime_sources()["vector"]
    assert "pto.ld_dev" in files[load] and "pto.st_dev" in files[store]
    assert "vector(" in files["kernels/aiv/vector.cpp"]


@pytest.mark.ptoas_compile
def test_mixed_local_bundle_compiles_and_owns_helpers_only_on_aiv(tmp_path):
    program = mixed_local_program()
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    compile_vf_bundle(bundle, tmp_path)
    expected = {"cube": [], "register_kernel": [bundle.helpers[0].symbol]}
    assert bundle.entry_helpers == expected
    caller, helpers, owners = _generate_pto_bundle(
        program,
        skip_ptoas=False,
        memory_planner=passes.MemoryPlanner.PYPTO,
        emit_source_loc=False,
        is_group=True,
    )
    assert caller == bundle.caller_source
    assert [h.symbol for h in helpers] == expected["register_kernel"]
    assert owners == expected
    with pytest.raises(ValueError, match="ungrouped peer functions"):
        _generate_pto_bundle(
            program,
            skip_ptoas=False,
            memory_planner=passes.MemoryPlanner.PYPTO,
            emit_source_loc=False,
        )


def test_group_packaging_routes_helpers_by_entry_not_group_name(tmp_path, monkeypatch):
    entries = list(mixed_local_program().functions.values())
    group = ir.Function(
        "mixed_group",
        [],
        [],
        ir.SeqStmts([ir.EvalStmt(ir.Call(ir.GlobalVar(f.name), [], SPAN), SPAN) for f in entries], SPAN),
        SPAN,
        type=ir.FunctionType.Group,
    )
    main = ir.Function(
        "main",
        [],
        [],
        ir.EvalStmt(ir.Call(ir.GlobalVar(group.name), [], SPAN), SPAN),
        SPAN,
        type=ir.FunctionType.Orchestration,
    )
    program = ir.Program([*entries, group, main], "Mixed", SPAN)
    # build_kernel is a direct-codegen fixture with explicit Tile view types,
    # rather than a frontend program satisfying every generic pass property.
    with passes.PassContext([]):
        program = passes.materialize_runtime_scopes()(program)
    captured = {}
    original = pto_backend._generate_config_file

    def record_config(*args, **kwargs):
        captured.update(kwargs["compile_requirements"].vpto_sources)
        return original(*args, **kwargs)

    # Exercise production partitioning/manifest/config routing; native compiler
    # and device correctness are covered separately by the mixed JIT acceptance.
    monkeypatch.setattr(pto_backend, "_generate_config_file", record_config)
    monkeypatch.setattr(pto_backend, "_compile_pto_module", lambda *args, **kwargs: "")
    monkeypatch.setattr(pto_backend, "_find_ptoas_binary", lambda: "ptoas")
    monkeypatch.setattr(pto_backend, "_check_ptoas_version", lambda _: None)
    files = pto_backend.generate(program, str(tmp_path))
    manifest = json.loads(files["vpto/mixed_group/manifest.json"])
    assert manifest["schema_version"] == 5
    symbols = manifest["entry_helpers"]["register_kernel"]
    assert len(symbols) == 1
    path = f"vpto/mixed_group/{symbols[0]}.pto"
    assert captured == {"cube": [], "register_kernel": [path]}
    assert manifest["entry_helpers"]["cube"] == []
    assert path in files and "pto.vmi.vadd" in files[path]
    assert "kernels/aic/cube.cpp" in files and "kernels/aiv/register_kernel.cpp" in files
    config = files["kernel_config.py"]
    assert config.count('"vpto_sources"') == 1
    assert symbols[0] in config


def test_fifo_writeback_and_reshape_pass_the_same_receive_to_both_adapters():
    """Each call extracts its pointer from the actual receive, including after writeback."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(self):
            buffer = pl.reserve_buffer(name="c2v", size=1024, base=0)
            pl.aiv_initialize_pipe(buffer, pl.const(0, pl.INT32), dir_mask=1, slot_size=512, slot_num=2)
            received: pl.Tile[[128], pl.FP32, pl.Mem.Vec] = pl.tpop_from_aic(split=0)
            with pl.reg_scope():
                value = pl.reg.load(received, lanes=64)
                updated = pl.reg.store(received, value=value)
            view = pl.reshape(updated, [128])
            with pl.reg_scope():
                value2 = pl.reg.load(view, lanes=64)
                _written = pl.reg.store(view, value=value2)
            pl.tfree_to_aic(received, split=0)

    with passes.PassContext([]):
        program = passes.init_mem_ref()(Before)
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    assert len(bundle.helpers) == 2
    caller = bundle.caller_source
    (received,) = re.findall(r"(%\w+) = pto.tpop_from_aic", caller)
    for helper in bundle.helpers:
        assert f"func.call @{helper.adapter_symbol}({received})" in caller
        assert helper.parameter_indices == helper.capture_base_indices == [0]
        assert helper.capture_byte_offsets == [0]
        assert helper.parameter_effects == ["readwrite"]


def _compile_fifo_vf(
    tmp_path,
    instruments,
    strategy,
    *,
    planner=passes.MemoryPlanner.PYPTO,
    buffer_id_sync=False,
    manual_tokens=False,
):
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is required to verify FIFO release ordering")

    @pl.program
    class WithTokens:
        @pl.function(type=pl.FunctionType.InCore)
        def transfer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            b: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ):
            peer = pl.import_peer_buffer(name="c2v")
            pl.aic_initialize_pipe(
                peer, dir_mask=1, slot_size=1024, slot_num=2, ptoas_buffer_id_sync=buffer_id_sync
            )
            local = pl.reserve_buffer(name="c2v", size=2048)
            pl.aiv_initialize_pipe(
                local, dir_mask=1, slot_size=1024, slot_num=2, ptoas_buffer_id_sync=buffer_id_sync
            )
            lhs = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            rhs = pl.load(b, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            acc = pl.matmul(lhs, rhs)
            pl.tpush_to_aiv(acc, split=0)
            received = pl.tpop_from_aic(shape=[16, 16], dtype=pl.FP32, split=0)
            flat = pl.reshape(received, [256])
            if manual_tokens:
                pl.system.get_buf(7, pipe=pl.PipeType.V)
            with pl.reg_scope():
                value = pl.reg.load(flat, lanes=64)
                written = pl.reg.store(flat, value=pl.reg.add(value, value))
            if manual_tokens:
                pl.system.rls_buf(7, pipe=pl.PipeType.V)
            pl.store(pl.reshape(written, [16, 16]), [0, 0], out)
            pl.tfree_to_aic(received)

    with passes.PassContext(instruments, sync_strategy=strategy, memory_planner=planner):
        ir.compile(
            WithTokens,
            output_dir=str(tmp_path),
            backend_type=backend.BackendType.Ascend950,
            execution_mode=ExecutionMode.ONBOARD,
            dump_passes=False,
        )


@pytest.mark.ptoas_compile
def test_dsa_rp_mixed_vf_borrows_fifo_storage_on_aiv(tmp_path, pass_verification_instruments):
    _compile_fifo_vf(
        tmp_path,
        pass_verification_instruments,
        passes.AutoSyncStrategy.EVENT,
        planner=passes.MemoryPlanner.DSA_RP,
    )
    (path,) = (tmp_path / "vpto").glob("*/manifest.json")
    manifest = json.loads(path.read_text())
    (helper,) = manifest["helpers"]
    assert manifest["entry_helpers"] == {"transfer_aic": [], "transfer_aiv": [helper["symbol"]]}
    assert helper["parameter_effects"] == ["readwrite"]


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    ("strategy", "buffer_id_sync"),
    [
        pytest.param(passes.AutoSyncStrategy.EVENT, False, id="event"),
        pytest.param(passes.AutoSyncStrategy.EVENT, True, id="peer-bufid"),
        pytest.param(passes.AutoSyncStrategy.BUFID, False, id="global-bufid"),
    ],
)
@pytest.mark.parametrize("manual_tokens", [False, True], ids=["automatic", "manual"])
def test_ptoas_orders_store_completion_before_fifo_credit(
    tmp_path, pass_verification_instruments, strategy, buffer_id_sync, manual_tokens
):
    # Buffer-ID insertion skips a caller with manual tokens, so it cannot protect the FIFO credit.
    uses_bufid = strategy == passes.AutoSyncStrategy.BUFID or buffer_id_sync
    unsupported = uses_bufid and manual_tokens
    message = r"sync_strategy=passes\.AutoSyncStrategy\.EVENT"
    with pytest.raises(RuntimeError, match=message) if unsupported else nullcontext():
        _compile_fifo_vf(
            tmp_path,
            pass_verification_instruments,
            strategy,
            buffer_id_sync=buffer_id_sync,
            manual_tokens=manual_tokens,
        )
    if unsupported:
        return

    (wrapper,) = (tmp_path / "kernels/aiv").glob("*.cpp")
    cpp = wrapper.read_text()
    body = cpp[cpp.index("TPOP<") : cpp.index("TFREE<")]
    vf, store = body.index("_tile_adapter("), body.index("TSTORE(")
    if manual_tokens:
        assert body.index("get_buf(PIPE_V, 7, 0)") < vf < body.index("rls_buf(PIPE_V, 7, 0)") < store
    if uses_bufid:
        assert re.search(
            r"rls_buf\(PIPE_MTE3, (\d+), 0\);.*?get_buf\(PIPE_V, \1, 0\);", body[store:], re.DOTALL
        )
    else:
        assert re.search(r"wait_flag\(PIPE_V, PIPE_MTE3, EVENT_ID\d+\)", body[vf:store])
        assert re.search(
            r"set_flag\(PIPE_MTE3, PIPE_V, (EVENT_ID\d+)\);.*?wait_flag\(PIPE_MTE3, PIPE_V, \1\);",
            body[store:],
            re.DOTALL,
        )


@pytest.mark.ptoas_compile
def test_bufid_replay_checks_manual_tokens_in_the_fifo_caller(tmp_path, pass_verification_instruments):
    _compile_fifo_vf(tmp_path, pass_verification_instruments, passes.AutoSyncStrategy.BUFID)
    (pto,) = (tmp_path / "ptoas").glob("*.pto")
    source = pto.read_text()

    def add_tokens(operation, pipe):
        (line,) = [line for line in source.splitlines() if operation in line]
        pto.write_text(
            source.replace(line, f'    pto.get_buf "{pipe}", 7, 0\n{line}\n    pto.rls_buf "{pipe}", 7, 0')
        )
        pto.with_suffix(".cpp").unlink(missing_ok=True)

    pto.with_suffix(".cpp").unlink()
    (wrapper,) = (tmp_path / "kernels/aiv").glob("*.cpp")
    assert str(wrapper.relative_to(tmp_path)) in rebuild_kernel_cpp_from_pto(tmp_path)
    cpp = wrapper.read_text()
    store_to_free = cpp[cpp.index("TSTORE(") : cpp.index("TFREE<")]
    assert re.search(r"rls_buf\(PIPE_MTE3, (\d+), 0\);.*?get_buf\(PIPE_V, \1, 0\);", store_to_free, re.DOTALL)

    add_tokens("pto.tmatmul ", "TMATMUL")
    with pytest.raises(ValueError, match="manual and automatic"):
        rebuild_kernel_cpp_from_pto(tmp_path)
    assert wrapper.read_text() == cpp

    add_tokens("func.call @__pypto_vf_transfer_aiv_0_tile_adapter(", "TVEC")
    with pytest.raises(
        ValueError,
        match=r"manual buffer tokens requires sync_strategy=passes\.AutoSyncStrategy\.EVENT",
    ):
        rebuild_kernel_cpp_from_pto(tmp_path)
    assert wrapper.read_text() == cpp


def fifo_program(body, *, base=0, slot_size=1024, reserved=2048, shape=(4, 64), dtype="FP32"):
    return parse_program(
        f"""
@pl.program
class FIFO:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, n: pl.Scalar[pl.INDEX]):
        buffer = pl.reserve_buffer(name="c2v", size={reserved}, base={base})
        pl.aiv_initialize_pipe(buffer, pl.const(0, pl.INT32), dir_mask=1, slot_size={slot_size}, slot_num=2)
        received = pl.tpop_from_aic(shape={list(shape)}, dtype=pl.{dtype}, split=0)
"""
        + textwrap.indent(textwrap.dedent(body), "        ")
    )


@pytest.mark.parametrize(
    ("slot_size", "reserved", "message"),
    [(512, 2048, "fit within the received tile"), (1024, 1024, "covering its ring")],
)
def test_fifo_capture_checks_physical_capacity(slot_size, reserved, message):
    program = fifo_program(
        """
        flat = pl.reshape(received, [256])
        with pl.reg_scope():
            val = pl.reg.load(flat, lanes=64)
            _updated = pl.reg.store(flat, value=val)
        pl.tfree_to_aic(received, split=0)
        """,
        slot_size=slot_size,
        reserved=reserved,
    )
    with passes.PassContext([]):
        program = passes.init_mem_ref()(program)
    with pytest.raises(ValueError, match=message):
        codegen.PTOCodegen().generate_bundle(program)


@pytest.mark.parametrize(
    ("base", "slot_size", "aligned"),
    [(32, 1024, True), (4, 1024, False), (0, 1040, False)],
    ids=["aligned", "unaligned-base", "unaligned-stride"],
)
def test_fifo_slice_and_distinct_live_slots_keep_their_physical_bases(base, slot_size, aligned):
    program = fifo_program(
        """
        second = pl.tpop_from_aic(shape=[4, 64], dtype=pl.FP32, split=0)
        window = pl.slice(received, [1, 64], [2, 0])
        tail = pl.reshape(window, [64])
        flat = pl.reshape(received, [256])
        other = pl.reshape(second, [256])
        with pl.reg_scope():
            value = pl.reg.load(tail, lanes=64)
            _one = pl.reg.store(flat, value=value)
            _two = pl.reg.store(other, value=value)
        pl.tfree_to_aic(received, split=0)
        pl.tfree_to_aic(second, split=0)
        """,
        base=base,
        slot_size=slot_size,
        reserved=2 * slot_size,
    )
    with passes.PassContext([]):
        program = passes.init_mem_ref()(program)
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    (helper,) = bundle.helpers
    assert helper.parameter_indices == [0, 2]
    assert helper.capture_base_indices == [0, 0, 1]
    assert helper.capture_byte_offsets == [512, 0, 0]
    assert helper.parameter_effects == ["read", "readwrite", "readwrite"]
    source = helper.source
    if aligned:
        # The first capture is a slice. Prove its raw slot once and share it with the full view.
        proofs = re.findall(r"(%\w+) = pto\.assume_divisible (%\w+), 32", source)
        assert [operand for _, operand in proofs] == ["%arg0", "%arg1"]
        first, second = (result for result, _ in proofs)
        assert first != second
    else:
        assert "pto.assume_divisible" not in source
        first, second = "%arg0", "%arg1"
    ((tail, offset),) = re.findall(rf"(%\w+) = pto\.addptr {first}, (%\w+) : <f32, ub>", source)
    assert f"{offset} = arith.constant 128 : index" in source
    assert f"pto.vmi.vload {tail}[" in source
    assert f"pto.vmi.vstore %value, {first}[" in source
    assert f"pto.vmi.vstore %value, {second}[" in source
    (operands,) = re.findall(rf"func.call @{helper.adapter_symbol}\(([^)]+)\)", bundle.caller_source)
    actuals = operands.split(", ")
    assert actuals[0] == actuals[1] != actuals[2]
    assert bundle.caller_source.count("func.call @__pypto_c2v_release_") == 2


@pytest.mark.ptoas_compile
def test_fifo_masked_store_keeps_slot_alignment_after_unaligned_slice_load(tmp_path):
    program = fifo_program(
        """
        window = pl.slice(received, [1, 64], [0, 1])
        head = pl.reshape(window, [64])
        flat = pl.reshape(received, [256])
        with pl.reg_scope():
            value = pl.reg.load(head, lanes=64)
            keep = pl.reg.active_mask(17, lanes=64)
            _out = pl.reg.store(flat, 128, value, mask=keep)
        pl.tfree_to_aic(received, split=0)
        """,
        shape=(1, 256),
    )
    with passes.PassContext([]):
        program = passes.init_mem_ref()(program)
    (helper,) = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False).helpers
    assert helper.capture_byte_offsets == [4, 0]
    ((aligned, operand),) = re.findall(r"(%\w+) = pto\.assume_divisible (%\w+), 32", helper.source)
    assert operand == "%arg0"
    assert f"pto.addptr {aligned}," in helper.source
    assert re.search(rf"pto\.vmi\.vstore %value, {aligned}\[.*\], %keep\b", helper.source)
    vpto = compile_review_pto(helper.source, tmp_path, level="level3").read_text()
    assert "pto.vldus " in vpto
    assert "pto.vsts " in vpto


@pytest.mark.parametrize("displacement", [8, 1])
def test_fifo_repeat_block_checks_byte_alignment(displacement):
    program = fifo_program(
        f"""
        window = pl.slice(received, [1, 8], [0, {displacement}])
        flat = pl.reshape(window, [8])
        with pl.reg_scope():
            _values = pl.reg.load(flat, 0, lanes=64, repeat_block=True)
        pl.tfree_to_aic(received, split=0)
        """,
        slot_size=4096,
        reserved=8192,
        shape=(1, 1024),
    )
    with passes.PassContext([]):
        program = passes.init_mem_ref()(program)
    if displacement == 1:
        with pytest.raises(ValueError, match="32-byte aligned"):
            codegen.PTOCodegen().generate_bundle(program)
    else:
        (helper,) = codegen.PTOCodegen().generate_bundle(program).helpers
        assert helper.capture_byte_offsets == [32]
        assert 'dist = "BRC_BLK"' in helper.source


@pytest.mark.parametrize("displacement", [32, 1])
def test_fifo_fp8_scale_load_checks_slice_alignment(displacement):
    # A borrowed FIFO slice has no MemRef. Its displacement becomes known
    # to the VF emitter separately from the aligned register load offset.
    program = fifo_program(
        f"""
        window = pl.slice(received, [1, 2304], [0, {displacement}])
        with pl.reg_scope():
            _scales = pl.reg.load(window, 256, lanes=256, block_stride=9)
        pl.tfree_to_aic(received, split=0)
        """,
        slot_size=4096,
        reserved=8192,
        shape=(1, 4096),
        dtype="FP8E4M3FN",
    )
    with passes.PassContext([]):
        program = passes.init_mem_ref()(program)
    if displacement == 1:
        with pytest.raises(ValueError, match="32-byte aligned"):
            codegen.PTOCodegen().generate_bundle(program)
    else:
        (helper,) = codegen.PTOCodegen().generate_bundle(program).helpers
        assert helper.capture_byte_offsets == [displacement]
        assert "pto.vmi.vload " in helper.source


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("window = pl.slice(received, [2, 32], [0, 0])", "contiguous view of a known AIV C2V receive"),
        ("window = pl.slice(received, [1, 64], [n, 0])", "contiguous view of a known AIV C2V receive"),
        ("window = received", "Cannot prove register offset bounds"),
    ],
)
def test_fifo_capture_rejects_unproven_addresses(body, message):
    offset = "n" if body == "window = received" else "0"
    count = 256 if body == "window = received" else 64
    program = fifo_program(f"""
        {body}
        flat = pl.reshape(window, [{count}])
        with pl.reg_scope():
            value = pl.reg.load(flat, offset={offset}, lanes=64)
            _written = pl.reg.store(flat, value=value)
        pl.tfree_to_aic(received, split=0)
    """)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(program)
    with pytest.raises(ValueError, match=message):
        codegen.PTOCodegen().generate_bundle(program)


@pytest.mark.parametrize("overlap", [False, True])
def test_fifo_and_planned_captures_require_disjoint_storage(overlap):
    program = fifo_program("""
        flat = pl.reshape(received, [256])
        local = pl.tile.full([64], dtype=pl.FP32, value=2.0)
        with pl.reg_scope():
            value = pl.reg.load(local, lanes=64)
            _updated = pl.reg.store(flat, value=value)
        pl.tfree_to_aic(received, split=0)
    """)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(program)
        if not overlap:
            program = passes.allocate_memory_addr()(program)
    if overlap:
        with pytest.raises(ValueError, match="overlaps a reserved C2V buffer"):
            codegen.PTOCodegen().generate_bundle(program)
    else:
        bundle = codegen.PTOCodegen().generate_bundle(program)
        (helper,) = bundle.helpers
        assert helper.capture_base_indices == helper.parameter_indices == [0, 1]
        assert helper.capture_byte_offsets == [0, 0]
        assert bundle.caller_source.count("pto.tile_buf_addr") == 2
        # The planned allocation and the aligned FIFO ring have independent proofs.
        assert re.findall(r"pto\.assume_divisible (%\w+), 32", helper.source) == ["%arg0", "%arg1"]


def test_same_slot_branch_keeps_the_canonical_capture_and_release():
    program = fifo_program("""
        if n > 0:
            left = pl.reshape(received, [256])
            selected = pl.yield_(left)
        else:
            right = pl.reshape(received, [256])
            selected = pl.yield_(right)
        with pl.reg_scope():
            value = pl.reg.load(selected, lanes=64)
            _updated = pl.reg.store(selected, value=value)
        pl.tfree_to_aic(received, split=0)
    """)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(program)
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    (helper,) = bundle.helpers
    calls = re.findall(r"func.call @[^ (]+\((%\w+)\) : \(!pto.tile_buf", bundle.caller_source)
    assert len(calls) == 2 and calls[0] == calls[1]
    assert helper.capture_base_indices == [0]


def test_explicit_caller_flags_disable_fifo_vf_capture():
    program = fifo_program("""
        flat = pl.reshape(received, [256])
        with pl.reg_scope():
            value = pl.reg.load(flat, lanes=64)
            _updated = pl.reg.store(flat, value=value)
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 2)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 2)
        pl.tfree_to_aic(received, split=0)
    """)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(program)
    with pytest.raises(ValueError, match="automatic caller synchronization"):
        codegen.PTOCodegen().generate_bundle(program)


def test_bundle_rejects_peer_functions():
    program = build_kernel()
    main = program.get_function("register_kernel")
    assert main is not None
    peer = ir.Function("peer", [], [], ir.SeqStmts([], SPAN), SPAN, type=ir.FunctionType.AIV)
    with pytest.raises(ValueError, match="grouped/peer functions"):
        codegen.PTOCodegen().generate_bundle(ir.Program([main, peer], "Peers", SPAN))


@pytest.mark.parametrize("function_type", [ir.FunctionType.AIC, ir.FunctionType.InCore])
def test_bundle_rejects_non_aiv_function(function_type):
    scope = ir.RegScopeStmt("vf", ir.SeqStmts([], SPAN), SPAN)
    function = ir.Function("kernel", [], [], scope, SPAN, type=function_type)
    with pytest.raises(ValueError, match="RegScope.*requires.*AIV"):
        codegen.PTOCodegen().generate_bundle(ir.Program([function], "NonAIV", SPAN))


def test_bundle_rejects_non_a5_target():
    program = build_kernel()
    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend910)
    with pytest.raises(ValueError, match="A5"):
        codegen.PTOCodegen().generate_bundle(program)


def test_bundle_rejects_nested_tile_expression_as_memory_capture():
    # Raw IR can use a Tile-valued expression as a reg.load operand. Extraction
    # requires a named external view and must diagnose it before resolving aliases.
    program = build_kernel()
    function = program.get_function("register_kernel")
    assert function is not None and isinstance(function.body, ir.SeqStmts)
    statements = list(function.body.stmts)
    scope_index = next(i for i, stmt in enumerate(statements) if isinstance(stmt, ir.RegScopeStmt))
    scope = statements[scope_index]
    assert isinstance(scope, ir.RegScopeStmt) and isinstance(scope.body, ir.SeqStmts)
    body = list(scope.body.stmts)
    load = body[0]
    assert isinstance(load, ir.AssignStmt) and isinstance(load.value, ir.Call)
    args = list(load.value.args)
    view = tile.reshape(args[0], [1, 128])
    # Keep the proven allocation, as a serialized typed view would. Otherwise
    # initialization validation rejects the missing MemRef before extraction.
    args[0] = ir.Call(view.op, view.args, view.kwargs, args[0].type, SPAN)
    call = ir.Call(load.value.op, args, load.value.kwargs, load.value.type, SPAN)
    body[0] = ir.AssignStmt(load.var, call, SPAN)
    statements[scope_index] = ir.RegScopeStmt("vf", ir.SeqStmts(body, SPAN), SPAN)
    function = ir.Function(
        function.name, [], [], ir.SeqStmts(statements, SPAN), SPAN, type=ir.FunctionType.AIV
    )
    with pytest.raises(ValueError, match="VF memory capture requires an external Tile variable"):
        codegen.PTOCodegen().generate_bundle(ir.Program([function], "NestedTile", SPAN))


def test_missing_tile_addresses_are_diagnosed_and_generator_recovers():
    generator = codegen.PTOCodegen()
    with pytest.raises(ValueError, match="physical addresses"):
        generator.generate_bundle(build_kernel(), emit_tile_addr=False)
    assert len(generator.generate_bundle(build_kernel()).helpers) == 1


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_register_bundle_after_tile_flattening_and_address_assignment(planner):
    # The standard pipeline used to drop RegScope in flattening and retain the
    # old reg.store result MemRef after assigning a nonzero destination address.
    with passes.PassContext([], memory_planner=planner):
        program = build_kernel()
        program = passes.flatten_tile_nd_to_2d()(program)
        if planner == passes.MemoryPlanner.PYPTO:
            program = passes.memory_reuse()(program)
        program = passes.allocate_memory_addr()(program)
    _, (helper,), owners = _generate_pto_bundle(
        program, skip_ptoas=False, memory_planner=planner, emit_source_loc=False
    )
    assert owners == {"register_kernel": [helper.symbol]}
    assert helper.parameter_effects == ["read", "readwrite"]
    assert len(set(helper.capture_byte_offsets)) == 2
    assert "pto.vmi.vstore" in helper.source


@pytest.mark.ptoas_compile
def test_multiple_explicit_scopes_have_distinct_symbols_and_order(tmp_path):
    builder = IRBuilder()
    with builder.function("two_scopes", span=SPAN, type=ir.FunctionType.AIV) as f:
        value = f.param("value", ir.ScalarType(DataType.INT32))
        dst = builder.let(
            "dst",
            tile.full([64], dtype=DataType.INT32, value=0),
            type=ir.TileType([64], DataType.INT32, memory_space=ir.MemorySpace.Vec),
        )
        for i in range(2):
            with builder.reg_scope(SPAN):
                reg = builder.emit_reg(
                    f"x{i}", "reg.broadcast", [value], {"lanes": 64, "dtype": DataType.INT32}, SPAN
                )
                dst = builder.emit_reg_store(f"out{i}", dst, reg, span=SPAN)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([f.get_result()], "TwoScopes", SPAN))
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    compile_vf_bundle(bundle, tmp_path)
    assert len(bundle.helpers) == 2
    first, second = bundle.helpers
    assert first.symbol != second.symbol
    assert bundle.entry_helpers == {"two_scopes": [first.symbol, second.symbol]}
    assert bundle.caller_source.index(f"func.call @{first.adapter_symbol}") < bundle.caller_source.index(
        f"func.call @{second.adapter_symbol}"
    )
    for helper in bundle.helpers:
        assert helper.parameter_types == ["!pto.ptr<si32, ub>", "i32"]
        assert helper.parameter_effects == ["readwrite", "none"]
        assert "builtin.unrealized_conversion_cast" in helper.source
        assert "i32 to si32" in helper.source
        assert "si32 -> !pto.vmi.vreg<64xsi32>" in helper.source


@pytest.mark.ptoas_compile
def test_load_store_load_aliases_share_one_readwrite_capture(tmp_path):
    builder = IRBuilder()
    with builder.function("alias_effect", span=SPAN, type=ir.FunctionType.AIV) as f:
        dst = builder.let(
            "dst",
            tile.full([128], dtype=DataType.FP32, value=0),
            type=ir.TileType([128], DataType.FP32, memory_space=ir.MemorySpace.Vec),
        )
        with builder.reg_scope(SPAN):
            offset = ir.ConstInt(0, DataType.INDEX, SPAN)
            first = builder.emit_reg("first", "reg.load", [dst, offset], {"lanes": 64}, SPAN)
            updated = builder.emit_reg_store("updated", dst, first, span=SPAN)
            builder.emit_reg("second", "reg.load", [updated, offset], {"lanes": 64}, SPAN)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([f.get_result()], "AliasEffect", SPAN))
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    compile_vf_bundle(bundle, tmp_path)
    helper = bundle.helpers[0]
    assert helper.parameter_types == ["!pto.ptr<f32, ub>"]
    assert helper.parameter_effects == ["readwrite"]
    assert bundle.caller_source.count("pto.tile_buf_addr") == 1
    # The local UB alignment proof applies to both versions of this Tile.
    (aligned,) = re.findall(r"(%\w+) = pto\.assume_divisible %arg0, 32", helper.source)
    assert helper.source.count(f"pto.vmi.vload {aligned}[") == 2
    assert f"pto.vmi.vstore %first, {aligned}[" in helper.source


def test_bundle_rejects_dynamic_register_offset():
    offset = ir.Var("offset", ir.ScalarType(DataType.INDEX), SPAN)
    with pytest.raises(ValueError, match="Cannot prove register offset bounds"):
        codegen.PTOCodegen().generate_bundle(build_kernel(offset=offset), emit_source_loc=False)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("origin", [None, 4, 32])
def test_capture_offsets_exclude_tile_view_origin(origin, tmp_path):
    """The adapter extracts MemRef bases; VMI adds each view origin once."""
    builder = IRBuilder()
    with builder.function("view_origin", span=SPAN, type=ir.FunctionType.AIV) as f:
        first = builder.let(
            "first",
            tile.full([128], dtype=DataType.FP32, value=1),
            type=ir.TileType(
                [128],
                DataType.FP32,
                ir.MemRef("first_storage", 128, 512),
                tile_view=ir.TileView([128], [1], origin),
                memory_space=ir.MemorySpace.Vec,
            ),
        )
        second = builder.let(
            "second",
            tile.full([128], dtype=DataType.FP32, value=0),
            type=ir.TileType(
                [128],
                DataType.FP32,
                ir.MemRef("second_storage", 768, 512),
                memory_space=ir.MemorySpace.Vec,
            ),
        )
        with builder.reg_scope(SPAN):
            value = builder.emit_reg(
                "value", "reg.load", [first, ir.ConstInt(0, DataType.INDEX, SPAN)], {"lanes": 64}, SPAN
            )
            builder.emit_reg_store("updated", second, value, span=SPAN)
    bundle = codegen.PTOCodegen().generate_bundle(ir.Program([f.get_result()], "Origins", SPAN))
    compile_vf_bundle(bundle, tmp_path)
    helper = bundle.helpers[0]
    assert helper.capture_base_indices == [0, 0]
    assert helper.capture_byte_offsets == [0, 640]
    assert helper.parameter_indices == [0]
    assert "arith.constant 160 : index" in helper.source
    if origin is not None:
        assert f"arith.constant {origin} : index" in helper.source
    assert helper.source.count("arith.addi") == (origin is not None)
    # Four FP32 elements shift only the load by 16 bytes. The shared
    # alignment proof must not override the access-specific view origin.
    assert helper.source.count("pto.assume_divisible ") == 1
    vpto = compile_review_pto(helper.source, tmp_path, level="level3").read_text()
    assert ("pto.vldus " in vpto) == (origin == 4)
    assert ("pto.vlds " in vpto) == (origin != 4)
    assert "pto.vsts " in vpto


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("store", [False, True])
@pytest.mark.parametrize("dtype", [DataType.INDEX, DataType.UINT32])
def test_loop_captures_dynamic_view_origin_from_tile_type(store, dtype, tmp_path):
    # origin is deliberately absent from the scope's ordinary expressions:
    # only the TileView type exposes the scalar needed by VMI addressing.
    builder = IRBuilder()
    with builder.function("dynamic_view_origin", span=SPAN, type=ir.FunctionType.AIV) as f:
        origin = f.param("origin", ir.ScalarType(dtype))
        view = builder.let(
            "view",
            tile.full([128], dtype=DataType.FP32, value=1),
            type=ir.TileType(
                [128],
                DataType.FP32,
                ir.MemRef("storage", 0, 1024),
                tile_view=ir.TileView([128], [1], origin),
                memory_space=ir.MemorySpace.Vec,
            ),
        )
        with builder.reg_scope(SPAN):
            index = ir.Var("i", ir.ScalarType(DataType.INDEX), SPAN)
            with builder.for_loop(index, 0, 2, 1, hardware_loop_policy=ir.HardwareLoopPolicy.Require):
                value = builder.emit_reg(
                    "value",
                    "reg.load",
                    [view, ir.ConstInt(0, DataType.INDEX, SPAN)],
                    {"lanes": 64},
                    SPAN,
                )
                if store:
                    builder.emit_reg_store("updated", view, value, span=SPAN)
    bundle = codegen.PTOCodegen().generate_bundle(ir.Program([f.get_result()], "DynamicOrigin", SPAN))
    compile_vf_bundle(bundle, tmp_path)
    helper = bundle.helpers[0]
    assert helper.parameter_types == ["!pto.ptr<f32, ub>", "index" if dtype == DataType.INDEX else "ui32"]
    if dtype == DataType.UINT32:
        assert "ui32 to i32" in helper.source
        assert "arith.index_castui" in helper.source
    assert "scf.for" in helper.source
    assert "%arg1" in helper.source
    assert "pto.vmi.vload" in helper.source
    assert ("pto.vmi.vstore" in helper.source) == store


@pytest.mark.ptoas_compile
def test_external_plain_alias_shares_one_capture(tmp_path):
    builder = IRBuilder()
    with builder.function("plain_alias", span=SPAN, type=ir.FunctionType.AIV) as f:
        original = builder.let(
            "original",
            tile.full([128], dtype=DataType.FP32, value=1),
            type=ir.TileType([128], DataType.FP32, memory_space=ir.MemorySpace.Vec),
        )
        alias = builder.let("alias", original, type=original.type)
        with builder.reg_scope(SPAN):
            value = builder.emit_reg(
                "value", "reg.load", [alias, ir.ConstInt(0, DataType.INDEX, SPAN)], {"lanes": 64}, SPAN
            )
            builder.emit_reg_store("updated", original, value, span=SPAN)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([f.get_result()], "Aliases", SPAN))
    bundle = codegen.PTOCodegen().generate_bundle(program)
    compile_vf_bundle(bundle, tmp_path)
    helper = bundle.helpers[0]
    assert helper.parameter_effects == ["readwrite"]
    assert helper.capture_byte_offsets == [0]


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("offset", [0, 32, 64])
@pytest.mark.parametrize("reverse", [False, True])
def test_distinct_captured_views_preserve_shared_base(offset, reverse, tmp_path):
    """The adapter retains both effects; the helper reconstructs static aliases."""
    builder = IRBuilder()
    with builder.function("overlapping_views", span=SPAN, type=ir.FunctionType.AIV) as f:
        base = builder.let(
            "base",
            tile.full([1, 128], dtype=DataType.FP32, value=0),
            type=ir.TileType([1, 128], DataType.FP32, memory_space=ir.MemorySpace.Vec),
        )
        first_slice = builder.let("first_slice", tile.slice(base, [1, 64], [0, offset if reverse else 0]))
        second_slice = builder.let("second_slice", tile.slice(base, [1, 64], [0, 0 if reverse else offset]))
        first = builder.let("first", tile.reshape(first_slice, [64]))
        second = builder.let("second", tile.reshape(second_slice, [64]))
        with builder.reg_scope(SPAN):
            value = builder.emit_reg(
                "value",
                "reg.broadcast",
                [ir.ConstFloat(5.0, DataType.FP32, SPAN)],
                {"lanes": 64, "dtype": DataType.FP32},
                SPAN,
            )
            builder.emit_reg_store("updated", first, value, span=SPAN)
            builder.emit_reg(
                "loaded",
                "reg.load",
                [second, ir.ConstInt(0, DataType.INDEX, SPAN)],
                {"lanes": 64},
                SPAN,
            )
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([f.get_result()], "SharedViews", SPAN))
        program = passes.flatten_tile_nd_to_2d()(program)
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    compile_vf_bundle(bundle, tmp_path)
    helper = bundle.helpers[0]
    assert helper.parameter_types == ["!pto.ptr<f32, ub>"]
    assert helper.capture_byte_offsets == ([offset * 4, 0] if reverse else [0, offset * 4])
    assert helper.parameter_indices == ([1] if reverse and offset else [0])
    # The first use may be displaced from the shared pointer parameter.
    assert helper.source.count("pto.assume_divisible ") == 1
    (aligned,) = re.findall(r"(%\w+) = pto\.assume_divisible %arg0, 32", helper.source)
    assert (f"pto.addptr {aligned}," in helper.source) == (offset != 0)
    assert helper.parameter_effects == ["readwrite", "read"]


def test_bundle_manifest_preserves_both_interfaces_and_effects(tmp_path, monkeypatch):
    program = build_kernel(masked=True)
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    function = program.get_function("register_kernel")
    assert function is not None
    unit = pto_backend._CodegenUnit(
        name="register_kernel",
        pto_code=bundle.caller_source,
        funcs=[function],
        is_group=False,
        stage_record=pto_backend.StageRecord(name="test", start=0),
        helpers=tuple(bundle.helpers),
        entry_helpers=bundle.entry_helpers,
    )
    monkeypatch.setattr(pto_backend, "_emit_single_function_output", lambda *args, **kwargs: None)
    result = pto_backend._emit_unit(unit, str(tmp_path), skip_ptoas=True, ptoas=pto_backend._PTOASOptions())
    assert result.error is None
    manifest = json.loads(result.files["vpto/register_kernel/manifest.json"])
    assert manifest["schema_version"] == 5
    assert manifest["entry_helpers"] == bundle.entry_helpers
    assert manifest["effect_scope"] == "whole-tile"
    assert manifest["synchronization"] == "ptoas-insert-sync"
    entry = manifest["helpers"][0]
    helper = bundle.helpers[0]
    assert entry["adapter_symbol"] == helper.adapter_symbol
    assert entry["caller_parameter_types"] == helper.caller_parameter_types
    assert entry["parameter_types"] == helper.parameter_types
    assert entry["capture_base_indices"] == helper.capture_base_indices
    assert entry["parameter_indices"] == helper.parameter_indices
    assert entry["capture_byte_offsets"] == helper.capture_byte_offsets
    assert entry["parameter_effects"] == ["read", "readwrite"]


def test_execution_rejects_old_ptoas_before_emitting_tile_adapter(tmp_path, monkeypatch):
    program = build_kernel()
    bundle = codegen.PTOCodegen().generate_bundle(program)
    function = program.get_function("register_kernel")
    assert function is not None
    unit = pto_backend._CodegenUnit(
        name="register_kernel",
        pto_code=bundle.caller_source,
        funcs=[function],
        is_group=False,
        stage_record=pto_backend.StageRecord(name="test", start=0),
        helpers=tuple(bundle.helpers),
        entry_helpers=bundle.entry_helpers,
    )
    monkeypatch.setattr(pto_backend, "_find_ptoas_binary", lambda: "old-ptoas")

    def reject(binary):
        raise RuntimeError("VF Tile adapter synchronization requires PTOAS >= v0.70")

    monkeypatch.setattr(pto_backend, "_check_ptoas_version", reject)
    result = pto_backend._emit_unit(unit, str(tmp_path), skip_ptoas=False, ptoas=pto_backend._PTOASOptions())
    assert isinstance(result.error, RuntimeError)
    assert "v0.70" in str(result.error)
    assert result.files == {}


def test_mixed_element_memory_captures_preserve_signed_pointer_types():
    builder = IRBuilder()
    with builder.function("mixed", span=SPAN, type=ir.FunctionType.AIV) as f:
        first = builder.let(
            "first",
            tile.full([64], dtype=DataType.FP32, value=1),
            type=ir.TileType([64], DataType.FP32, memory_space=ir.MemorySpace.Vec),
        )
        second = builder.let(
            "second",
            tile.full([64], dtype=DataType.INT32, value=2),
            type=ir.TileType([64], DataType.INT32, memory_space=ir.MemorySpace.Vec),
        )
        with builder.reg_scope(SPAN):
            for name, view in (("x", first), ("y", second)):
                builder.emit_reg(
                    "loaded_" + name,
                    "reg.load",
                    [view, ir.ConstInt(0, DataType.INDEX, SPAN)],
                    {"lanes": 64},
                    SPAN,
                )
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([f.get_result()], "Mixed", SPAN))
    helper = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False).helpers[0]
    assert helper.parameter_types == ["!pto.ptr<f32, ub>"]
    (aligned,) = re.findall(r"(%\w+) = pto\.assume_divisible %arg0, 32", helper.source)
    assert f"pto.castptr {aligned} : !pto.ptr<f32, ub> -> !pto.ptr<si32, ub>" in helper.source
    assert "!pto.vmi.vreg<64xsi32>" in helper.source
    assert helper.parameter_effects == ["read", "read"]


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("src_offset", [32, 4])
def test_shared_ub_alignment_for_masked_bf16_stores(src_offset, tmp_path):
    # The FP32 load and two BF16 stores share a pointer. Use the higher
    # output first to check that the proof is independent of discovery order.
    builder = IRBuilder()
    with builder.function("shared_alignment", span=SPAN, type=ir.FunctionType.AIV) as f:
        src = builder.let(
            "src",
            tile.full([64], dtype=DataType.FP32, value=1),
            type=ir.TileType(
                [64], DataType.FP32, ir.MemRef("src", src_offset, 256), memory_space=ir.MemorySpace.Vec
            ),
        )
        high, low = [
            builder.let(
                name,
                tile.full([128], dtype=DataType.BF16, value=0),
                type=ir.TileType(
                    [128], DataType.BF16, ir.MemRef(name, start, 256), memory_space=ir.MemorySpace.Vec
                ),
            )
            for name, start in (("high", 544), ("low", 288))
        ]
        with builder.reg_scope(SPAN):
            value = builder.emit_reg(
                "loaded", "reg.load", [src, ir.ConstInt(0, DataType.INDEX, SPAN)], {"lanes": 64}, SPAN
            )
            bf = builder.emit_reg(
                "bf",
                "reg.convert",
                [value],
                {"dtype": DataType.BF16, "rounding": "R", "saturate": False},
                SPAN,
            )
            mask = builder.emit_reg(
                "keep", "reg.active_mask", [ir.ConstInt(32, DataType.INDEX, SPAN)], {"lanes": 64}, SPAN
            )
            updated = builder.emit_reg_store("updated", high, bf, mask=mask, span=SPAN)
            # Reuse the stored Tile to require VST_VLD synchronization after lowering.
            copied = builder.emit_reg(
                "copied", "reg.load", [updated, ir.ConstInt(0, DataType.INDEX, SPAN)], {"lanes": 64}, SPAN
            )
            builder.emit_reg_store("out", low, copied, mask=mask, span=SPAN)
    program = ir.Program([f.get_result()], "SharedAlignment", SPAN)
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    (helper,) = bundle.helpers
    assert helper.parameter_indices == [0]
    assert helper.capture_base_indices == [0, 0, 0]
    assert helper.capture_byte_offsets == [0, 544 - src_offset, 288 - src_offset]
    assert helper.parameter_effects == ["read", "readwrite", "readwrite"]
    source = helper.source
    ((aligned, operand),) = re.findall(r"(%\w+) = pto\.assume_divisible (%\w+), 32", source)
    # The manifest uses bytes from the caller. addptr uses BF16 elements
    # from its operand, which can change when the first aligned Tile is low.
    constants = dict(re.findall(r"(%\w+) = arith\.constant (\d+) : index", source))
    offsets = re.findall(r"pto\.addptr %\w+, (%\w+) : <bf16, ub>", source)
    assert [int(constants[name]) for name in offsets] == ([256, 128] if src_offset == 32 else [142, 128])
    if src_offset == 32:
        assert operand == "%arg0"
        assert f"pto.vmi.vload {aligned}[" in source
        assert f"pto.castptr {aligned} : !pto.ptr<f32, ub> -> !pto.ptr<bf16, ub>" in source
        compile_vf_bundle(bundle, tmp_path)
    else:
        # Explicitly addressed IR can exercise an unaligned VF parameter.
        # Only compile the VF here since caller alloc_tile requires 32-byte alignment.
        assert "pto.vmi.vload %arg0[" in source
        assert f"{operand} = pto.addptr " in source
        assert f"pto.addptr {aligned}," in source
    assert len(re.findall(r"pto\.vmi\.vstore [^\n]*, %keep\b", source)) == 2
    vpto = compile_review_pto(source, tmp_path, level="level3").read_text()
    assert "pto.assume_divisible" not in vpto
    assert ("pto.vldus " in vpto) == (src_offset == 4)
    assert vpto.count("pto.vsts ") == 2
    between_stores = vpto.split("pto.vsts ")[1]
    assert between_stores.index('pto.mem_bar "VST_VLD"') < between_stores.index("pto.vlds ")


@pytest.mark.parametrize("byte_offset", [4, 32])
def test_vmi_alignment_uses_absolute_capture_address(byte_offset):
    # A sole capture always has zero relative displacement. That does not
    # imply alignment for an explicitly addressed input to generate_bundle.
    builder = IRBuilder()
    with builder.function("capture_alignment", span=SPAN, type=ir.FunctionType.AIV) as f:
        value = builder.let(
            "value",
            tile.full([64], dtype=DataType.FP32, value=1),
            type=ir.TileType(
                [64], DataType.FP32, ir.MemRef("storage", byte_offset, 256), memory_space=ir.MemorySpace.Vec
            ),
        )
        with builder.reg_scope(SPAN):
            builder.emit_reg(
                "loaded", "reg.load", [value, ir.ConstInt(0, DataType.INDEX, SPAN)], {"lanes": 64}, SPAN
            )
    bundle = codegen.PTOCodegen().generate_bundle(ir.Program([f.get_result()], "CaptureAlignment", SPAN))
    (helper,) = bundle.helpers
    assert helper.capture_byte_offsets == [0]
    assert ("pto.assume_divisible %arg0, 32" in helper.source) == (byte_offset == 32)


def test_dynamic_physical_capture_address_is_explicitly_rejected():
    builder = IRBuilder()
    with builder.function("dynamic_address", span=SPAN, type=ir.FunctionType.AIV) as f:
        address = f.param("address", ir.ScalarType(DataType.INDEX))
        allocation = ir.MemRef("allocation", 0, 256)
        memref = ir.MemRef(allocation.base_, address, 256, SPAN)
        value = builder.let(
            "value",
            tile.full([64], dtype=DataType.FP32, value=1),
            type=ir.TileType([64], DataType.FP32, memref, memory_space=ir.MemorySpace.Vec),
        )
        with builder.reg_scope(SPAN):
            builder.emit_reg(
                "loaded", "reg.load", [value, ir.ConstInt(0, DataType.INDEX, SPAN)], {"lanes": 64}, SPAN
            )
    with pytest.raises(ValueError, match="Cannot prove register offset bounds"):
        codegen.PTOCodegen().generate_bundle(
            ir.Program([f.get_result()], "DynamicAddress", SPAN), emit_source_loc=False
        )


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("local_name", ["arg0", "arg1", "capture1"])
def test_helper_synthetic_names_do_not_collide(tmp_path, local_name):
    builder = IRBuilder()
    with builder.function("names", span=SPAN, type=ir.FunctionType.AIV) as f:
        scale = f.param("scale", ir.ScalarType(DataType.FP32))
        views = [
            builder.let(
                name,
                tile.full([64], dtype=DataType.FP32, value=0),
                type=ir.TileType(
                    [64],
                    DataType.FP32,
                    ir.MemRef(name, offset, 256),
                    memory_space=ir.MemorySpace.Vec,
                ),
            )
            for name, offset in (("src", 0), ("dst", 256))
        ]
        with builder.reg_scope(SPAN):
            loaded = builder.emit_reg(
                local_name,
                "reg.load",
                [views[0], ir.ConstInt(0, DataType.INDEX, SPAN)],
                {"lanes": 64},
                SPAN,
            )
            factor = builder.emit_reg(
                "factor", "reg.broadcast", [scale], {"lanes": 64, "dtype": DataType.FP32}, SPAN
            )
            value = builder.emit_reg("sum", "reg.add", [loaded, factor], span=SPAN)
            builder.emit_reg_store("updated", views[1], value, span=SPAN)
    helper = codegen.PTOCodegen().generate_bundle(ir.Program([f.get_result()], "Names", SPAN)).helpers[0]
    definitions = re.findall(r"^\s*(%[\w.$]+) =", helper.source, re.MULTILINE)
    definitions += re.findall(r"(%arg\d+):", helper.source)
    assert len(definitions) == len(set(definitions)), helper.source
    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable")
    source = tmp_path / "helper.pto"
    source.write_text(helper.source)
    result = subprocess.run(
        [
            compiler,
            str(source),
            "--pto-arch=a5",
            "--pto-level=level3",
            "--emit-vpto-llvm-ir",
            "-o",
            str(tmp_path / "helper.ll"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("view_kind", ["direct", "slice", "reshape", "alias"])
def test_bundle_rejects_parameter_backed_captures_and_views(view_kind):
    builder = IRBuilder()
    with builder.function("incoming", span=SPAN, type=ir.FunctionType.AIV) as f:
        src = f.param(
            "src",
            ir.TileType(
                [2, 64],
                DataType.FP32,
                tile_view=ir.TileView([2, 64], [64, 1], 0),
                memory_space=ir.MemorySpace.Vec,
            ),
        )
        dst = f.param(
            "dst",
            ir.TileType(
                [2, 64],
                DataType.FP32,
                tile_view=ir.TileView([2, 64], [64, 1], 0),
                memory_space=ir.MemorySpace.Vec,
            ),
        )
        if view_kind == "slice":
            src = builder.let(
                "view",
                tile.slice(src, [1, 64], [1, 0]),
                type=ir.TileType(
                    [1, 64],
                    DataType.FP32,
                    tile_view=ir.TileView([1, 64], [64, 1], 0),
                    memory_space=ir.MemorySpace.Vec,
                ),
            )
        elif view_kind == "reshape":
            src = builder.let("view", tile.reshape(src, [128]))
        elif view_kind == "alias":
            src = builder.let("view", src, type=src.type)
        with builder.reg_scope(SPAN):
            value = builder.emit_reg(
                "value", "reg.load", [src, ir.ConstInt(0, DataType.INDEX, SPAN)], {"lanes": 64}, SPAN
            )
            builder.emit_reg_store("updated", dst, value, span=SPAN)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([f.get_result()], "Incoming", SPAN))
    generator = codegen.PTOCodegen()
    with pytest.raises(ValueError, match="parameter-backed Tiles"):
        generator.generate_bundle(program)
    # Reusing the emitter after rejection must not taint a local allocation.
    assert len(generator.generate_bundle(build_kernel()).helpers) == 1


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("reshape", [False, True])
def test_adapter_preserves_static_view_operand_type(tmp_path, reshape):
    builder = IRBuilder()
    with builder.function("static_view", span=SPAN, type=ir.FunctionType.AIV) as f:
        base = builder.let(
            "base",
            tile.full([2, 64], dtype=DataType.FP32, value=0),
            type=ir.TileType(
                [2, 64],
                DataType.FP32,
                tile_view=ir.TileView([2, 64], [64, 1], 0),
                memory_space=ir.MemorySpace.Vec,
            ),
        )
        view = builder.let(
            "view",
            tile.slice(base, [1, 64], [1, 0]),
            type=ir.TileType(
                [1, 64],
                DataType.FP32,
                tile_view=ir.TileView([1, 64], [64, 1], 0),
                memory_space=ir.MemorySpace.Vec,
            ),
        )
        if reshape:
            view = builder.let("reshaped", tile.reshape(view, [64]))
        with builder.reg_scope(SPAN):
            value = builder.emit_reg(
                "value", "reg.load", [view, ir.ConstInt(0, DataType.INDEX, SPAN)], {"lanes": 64}, SPAN
            )
            builder.emit_reg_store("updated", view, value, span=SPAN)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([f.get_result()], "StaticView", SPAN))
        program = passes.flatten_tile_nd_to_2d()(program)
        program = passes.allocate_memory_addr()(program)
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    helper = bundle.helpers[0]
    # slice emits static valid dimensions; reshape currently emits a dynamic
    # descriptor. Both calls must use their defining SSA type and pass PTOAS.
    validity = "v_row=?, v_col=?" if reshape else "v_row=1, v_col=64"
    assert validity in helper.caller_parameter_types[0]
    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable")
    source = tmp_path / "caller.pto"
    source.write_text(bundle.caller_source)
    result = subprocess.run(
        [
            compiler,
            str(source),
            "--pto-arch=a5",
            "--pto-level=level3",
            "--enable-insert-sync",
            "-o",
            str(tmp_path / "caller.cpp"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("mask_carry", [False, True])
def test_hardware_loop_bundle_carries_register_values(mask_carry, tmp_path):
    builder = IRBuilder()
    with builder.function("carried", span=SPAN, type=ir.FunctionType.AIV) as f:
        dst = builder.let("dst", tile.full([128], dtype=DataType.FP32, value=0))
        index = ir.Var("iteration", ir.ScalarType(DataType.INDEX), SPAN)
        with builder.reg_scope(SPAN):
            value = builder.emit_reg(
                "value", "reg.load", [dst, ir.ConstInt(0, DataType.INDEX, SPAN)], {"lanes": 64}, SPAN
            )
            initial = (
                builder.emit_reg("mask", "reg.full_mask", [], {"lanes": 64}, SPAN) if mask_carry else value
            )
            with builder.for_loop(
                index, 0, 19, 1, hardware_loop_policy=ir.HardwareLoopPolicy.Require
            ) as loop:
                carry = loop.iter_arg("carry", initial, span=SPAN)
                result = loop.return_var("result", span=SPAN)
                if mask_carry:
                    updated = builder.emit_reg("updated", "reg.mask_not", [carry], span=SPAN)
                else:
                    updated = builder.emit_reg("updated", "reg.add", [carry, carry], span=SPAN)
                builder.set_yield([updated], SPAN)
            if mask_carry:
                selected = builder.emit_reg("selected", "reg.select", [result, value, value], span=SPAN)
                builder.emit_reg_store("out", dst, selected, span=SPAN)
            else:
                builder.emit_reg_store("out", dst, result, span=SPAN)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([f.get_result()], "Carried", SPAN))
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    compile_vf_bundle(bundle, tmp_path)
    loop = next(line for line in bundle.helpers[0].source.splitlines() if "scf.for" in line)
    assert "iter_args(" in loop
    assert ("!pto.vmi.mask<64xpred>" if mask_carry else "!pto.vmi.vreg<64xf32>") in loop
    assert "scf.yield" in bundle.helpers[0].source


@pytest.mark.ptoas_compile
def test_vf_signed_range_keeps_first_chunk_branch_and_signed_mask(tmp_path):
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(chunks: pl.Scalar[pl.INDEX], valid: pl.Scalar[pl.INT32], fp8: pl.Scalar[pl.BOOL]):
        dst = pl.tile.full([512], dtype=pl.INT32, value=-1)
        with pl.reg_scope():
            pos = pl.reg.index_gen(0, lanes=128, dtype=pl.INT32)
            full = pl.reg.full_mask(lanes=128)
            for t, (remaining,) in pl.range(chunks, init_values=(valid,)):
                active = pl.reg.compares(pos, remaining, full, predicate="lt")
                _out = pl.reg.store(dst, t * 128, pos, mask=active)
                if fp8 and t == 0:
                    _first = pl.reg.store(dst, 384, pos)
                _final = pl.yield_(remaining - pl.const(128, pl.INT32))

    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([kernel], "SignedRange", SPAN))
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    (helper,) = bundle.helpers
    assert helper.source.count("pto.vecscope") == helper.source.count("scf.for ") == 1
    loop = helper.source.split("scf.for ", 1)[1]
    carry = re.search(r"iter_args\((%\w+) = %\w+\) -> \(i32\)", loop)
    assert carry and f"conversion_cast {carry[1]} : i32 to si32" in loop
    assert "pto.vmi.vcmps " in loop and 'cmp = "lt"' in loop
    assert "arith.andi " in loop and "scf.if " in loop.split("scf.yield", 1)[0]
    assert f"arith.subi {carry[1]}," in loop and "scf.yield " in loop
    compile_vf_bundle(bundle, tmp_path)
    # A signless VMI comparison silently maps negative tails to large unsigned lengths.
    llvm = (tmp_path / "helper_0.ll").read_text()
    assert llvm.count("call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(") == 2


def test_vf_signed_range_rejects_index_yield():
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(valid: pl.Scalar[pl.INT32]):
        with pl.reg_scope():
            for t, (remaining,) in pl.range(3, init_values=(valid,)):
                _final = pl.yield_(pl.cast(remaining, pl.INDEX) - t)

    with pytest.raises(ValueError, match="must match the signed carry dtype"):
        codegen.PTOCodegen().generate_bundle(ir.Program([kernel], "WrongYield", SPAN))


@pytest.mark.parametrize("start,step", [(1, 1), (0, 2)])
def test_vf_signed_range_requires_canonical_bounds(start, step):
    builder = IRBuilder()
    with builder.function("bad_range", span=SPAN, type=ir.FunctionType.AIV) as f:
        length = f.param("length", ir.ScalarType(DataType.INT32), span=SPAN)
        with builder.reg_scope(SPAN):
            iv = ir.Var("i", ir.ScalarType(DataType.INDEX), SPAN)
            with builder.for_loop(iv, start, 9, step) as loop:
                remaining = loop.iter_arg("remaining", length, span=SPAN)
                loop.return_var("result", span=SPAN)
                builder.set_yield([remaining], SPAN)
    with pytest.raises(ValueError, match="start=0, step=1"):
        codegen.PTOCodegen().generate_bundle(ir.Program([f.get_result()], "BadRange", SPAN))


@pytest.mark.parametrize("tile_join", [False, True])
def test_vf_branch_checks_condition_and_results(tile_join):
    builder = IRBuilder()
    with builder.function("bad_branch", span=SPAN, type=ir.FunctionType.AIV) as f:
        condition = f.param("condition", ir.ScalarType(DataType.BOOL if tile_join else DataType.INT32))
        buf = builder.let("buf", tile.full([64], dtype=DataType.INT32, value=0))
        with builder.reg_scope(SPAN):
            with builder.if_stmt(condition, SPAN) as branch:
                if tile_join:
                    branch.return_var("out", buf.type, SPAN)
                    builder.set_yield([buf], SPAN)
                    branch.else_(SPAN)
                    builder.set_yield([buf], SPAN)
                else:
                    builder.emit_reg("mask", "reg.full_mask", [], {"lanes": 64}, SPAN)
    with pytest.raises(ValueError, match="VF branch results" if tile_join else "BOOL scalar"):
        codegen.PTOCodegen().generate_bundle(ir.Program([f.get_result()], "BadBranch", SPAN))


@pytest.mark.parametrize("kind", ["tile", "tensor", "unsigned", "index", "float"])
def test_vf_range_rejects_unsupported_carries(kind):
    builder = IRBuilder()
    with builder.function("bad_carry", span=SPAN, type=ir.FunctionType.AIV) as f:
        types = {
            "tile": ir.TileType([64], DataType.INT32, memory_space=ir.MemorySpace.Vec),
            "tensor": ir.TensorType([64], DataType.INT32),
            "unsigned": ir.ScalarType(DataType.UINT32),
            "index": ir.ScalarType(DataType.INDEX),
            "float": ir.ScalarType(DataType.FP32),
        }
        init = f.param("init", types[kind], span=SPAN)
        length = f.param("length", ir.ScalarType(DataType.INT32), span=SPAN)
        with builder.reg_scope(SPAN):
            with builder.for_loop(ir.Var("i", ir.ScalarType(DataType.INDEX), SPAN), 0, 3, 1) as loop:
                remaining = loop.iter_arg("remaining", length, span=SPAN)
                extra = loop.iter_arg("extra", init, span=SPAN)
                loop.return_var("result", span=SPAN)
                loop.return_var("other", span=SPAN)
                builder.set_yield([remaining, extra], SPAN)
    with pytest.raises(ValueError, match="VF range carries"):
        codegen.PTOCodegen().generate_bundle(ir.Program([f.get_result()], "BadCarry", SPAN))


@pytest.mark.parametrize("dtype", [DataType.INDEX, DataType.INT32])
def test_hardware_loop_bundle_rejects_scalar_carries(dtype):
    builder = IRBuilder()
    with builder.function("scalar_carry", span=SPAN, type=ir.FunctionType.AIV) as f:
        with builder.reg_scope(SPAN):
            with builder.for_loop(
                ir.Var("iteration", ir.ScalarType(DataType.INDEX), SPAN),
                0,
                19,
                1,
                hardware_loop_policy=ir.HardwareLoopPolicy.Require,
            ) as loop:
                carry = loop.iter_arg("carry", ir.ConstInt(0, dtype, SPAN), span=SPAN)
                loop.return_var("result", span=SPAN)
                builder.set_yield([carry], SPAN)
    with pytest.raises(ValueError, match="register or mask loop-carried values only"):
        codegen.PTOCodegen().generate_bundle(ir.Program([f.get_result()], "ScalarCarry", SPAN))


@pytest.mark.ptoas_compile
def test_manual_scope_bundle_policy_and_barrier(tmp_path):
    ib = IRBuilder()
    with ib.function("manual_kernel", span=SPAN, type=ir.FunctionType.AIV) as f:
        with ib.reg_scope(SPAN, auto_sync=False):
            ib.emit_reg_mem_bar("VST_VLD", SPAN)
    program = ir.Program([f.get_result()], "ManualSync", SPAN)
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    assert len(bundle.helpers) == 1
    assert bundle.helpers[0].source.startswith("// pypto.reg_auto_sync: false\n")
    assert bundle.helpers[0].source.count('pto.mem_bar "VST_VLD"') == 1
    review = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False, diagnostic_only=True)
    assert [h.source for h in review.helpers] == [bundle.helpers[0].source]
    compile_vf_bundle(bundle, tmp_path)
    llvm = (tmp_path / "helper_0.ll").read_text()
    assert "llvm.hivm.mem.bar" in llvm
    with pytest.raises(ValueError, match="generate_bundle"):
        codegen.PTOCodegen().generate(program, emit_source_loc=False)


@pytest.mark.parametrize(
    "kind",
    [
        "VV_ALL",
        "VST_VLD",
        "VLD_VST",
        "VST_VST",
        "VS_ALL",
        "VST_LD",
        "VLD_ST",
        "VST_ST",
        "SV_ALL",
        "ST_VLD",
        "LD_VST",
        "ST_VST",
        "SS_ALL",
        "ST_LD",
        "LD_ST",
        "ST_ST",
    ],
)
def test_explicit_barrier_codegen_exact_kind(kind):
    ib = IRBuilder()
    with ib.function("barrier_kernel", span=SPAN, type=ir.FunctionType.AIV) as f:
        with ib.reg_scope(SPAN):
            ib.emit_reg_mem_bar(kind, SPAN)
    program = ir.Program([f.get_result()], "BarrierKind", SPAN)
    source = codegen.PTOCodegen().generate(program, emit_source_loc=False)
    assert source.count(f'pto.mem_bar "{kind}"') == 1


def test_mixed_scope_sync_policies_have_independent_helpers():
    ib = IRBuilder()
    with ib.function("mixed_policy", span=SPAN, type=ir.FunctionType.AIV) as f:
        with ib.reg_scope(SPAN):
            ib.emit_reg_mem_bar("VLD_VST", SPAN)
        with ib.reg_scope(SPAN, auto_sync=False):
            ib.emit_reg_mem_bar("VST_VLD", SPAN)
    program = ir.Program([f.get_result()], "MixedPolicy", SPAN)
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    assert len(bundle.helpers) == 2
    assert bundle.helpers[0].source.startswith("// pypto.reg_auto_sync: true\n")
    assert bundle.helpers[1].source.startswith("// pypto.reg_auto_sync: false\n")
    assert 'pto.mem_bar "VLD_VST"' in bundle.helpers[0].source
    assert 'pto.mem_bar "VST_VLD"' in bundle.helpers[1].source
    assert all(not h.parameter_types for h in bundle.helpers)


@pytest.mark.ptoas_compile
def test_manual_store_load_barrier_survives_ptoas(tmp_path):
    # The fence orders real aliasing UB memory, not merely an empty scope.
    ib = IRBuilder()
    with ib.function("manual_overlap", span=SPAN, type=ir.FunctionType.AIV) as f:
        dst = ib.let("dst", tile.full([128], dtype=DataType.FP32, value=1))
        with ib.reg_scope(SPAN, auto_sync=False):
            value = ib.emit_reg(
                "value", "reg.load", [dst, ir.ConstInt(0, DataType.INDEX, SPAN)], {"lanes": 64}, SPAN
            )
            updated = ib.emit_reg_store("updated", dst, value, span=SPAN)
            ib.emit_reg_mem_bar("VST_VLD", SPAN)
            loaded = ib.emit_reg(
                "loaded", "reg.load", [updated, ir.ConstInt(0, DataType.INDEX, SPAN)], {"lanes": 64}, SPAN
            )
            ib.emit_reg_store("out", updated, loaded, offset=64, span=SPAN)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([f.get_result()], "ManualOverlap", SPAN))
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    helper = bundle.helpers[0]
    assert helper.source.count('pto.mem_bar "VST_VLD"') == 1
    assert helper.parameter_effects == ["readwrite"]
    compile_vf_bundle(bundle, tmp_path)
    llvm = (tmp_path / "helper_0.ll").read_text()
    assert len(re.findall(r"call void @llvm\.hivm\.mem\.bar", llvm)) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
