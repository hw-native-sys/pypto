# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Register lowering tests assert typed VMI, external storage and lexical scope."""

import hashlib
import json
import re
import subprocess
from types import SimpleNamespace
from typing import cast

import pypto.language as pl
import pytest
from pypto import DataType, backend, codegen, ir, passes
from pypto.backend import pto_backend
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.compile_profiling import StageRecord
from pypto.ir.builder import IRBuilder
from pypto.ir.op import tile
from pypto.runtime._vpto import LLVM_IR_FLAG, PTOAS_FLAGS

SPAN = ir.Span("register_kernel.py", 10, 1, 10, 60)


@pytest.mark.ptoas_compile
def test_dynamic_active_mask_compiles_without_vector_comparison(tmp_path):
    ib = IRBuilder()
    with ib.function("dynamic_mask", span=SPAN, type=ir.FunctionType.AIV) as f:
        count = f.param("count", ir.ScalarType(DataType.INDEX), SPAN)
        dst = ib.let("dst", tile.full([64], dtype=DataType.FP32, value=0))
        with ib.reg_scope(SPAN):
            mask = ib.let("mask", pl.reg.active_mask(count, lanes=64).unwrap())
            value = ib.emit_reg(
                "value",
                "reg.broadcast",
                [ir.ConstFloat(1, DataType.FP32, SPAN)],
                {"lanes": 64, "dtype": DataType.FP32},
                SPAN,
            )
            ib.emit_reg_store("out", dst, value, mask=mask, span=SPAN)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([f.get_result()], "DynamicMask", SPAN))
    source = generate(program)
    assert "pto.vmi.create_mask %arg0 : index" in source
    assert "pto.vmi.vcmp" not in source
    compile_review_pto(source, tmp_path)


@pytest.fixture(autouse=True)
def a5_backend():
    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend950)
    yield
    backend.reset_for_testing()


def integer(n):
    return ir.ConstInt(n, DataType.INDEX, SPAN)


def build_kernel(
    operation="add", dtype=DataType.FP32, offset: int | ir.Expr = 0, masked=False, dynamic_valid=False
):
    ib = IRBuilder()
    with ib.function("register_kernel", span=SPAN, type=ir.FunctionType.AIV) as f:
        if isinstance(offset, ir.Var):
            offset = f.param(offset.name_hint, offset.type, SPAN)
        valid_col = f.param("valid_col", ir.ScalarType(DataType.INDEX), SPAN) if dynamic_valid else 128
        view = ir.TileView([1, valid_col], [128, 1], integer(0))
        tile_type = ir.TileType([1, 128], dtype, tile_view=view, memory_space=ir.MemorySpace.Vec)
        fill = 1.0 if dtype in (DataType.FP16, DataType.BF16, DataType.FP32) else 1
        src = ib.let("src", tile.full([1, 128], dtype=dtype, value=fill), type=tile_type)
        dst = ib.let("dst", tile.full([1, 128], dtype=dtype, value=0), type=tile_type)
        with ib.reg_scope(SPAN):
            x = ib.emit_reg(
                "x",
                "reg.load",
                [src, (integer(offset) if isinstance(offset, int) else offset)],
                {"lanes": 64},
                SPAN,
            )
            m = ib.emit_reg("mask", "reg.active_mask", [integer(32)], {"lanes": 64}, SPAN)
            if operation == "convert":
                y = ib.emit_reg("y", "reg.convert", [x], {"dtype": DataType.FP16, "saturate": False}, SPAN)
            elif operation == "compare":
                y = ib.emit_reg("y", "reg.compare", [x, x, m], {"predicate": "lt"}, SPAN)
                y = ib.emit_reg("selected", "reg.select", [y, x, x], span=SPAN)
            elif operation.startswith("mask_"):
                args = [m] if operation == "mask_not" else [m, m]
                mask = ib.emit_reg("logic", "reg." + operation, args, span=SPAN)
                y = ib.emit_reg("selected", "reg.select", [mask, x, x], span=SPAN)
            else:
                y = ib.emit_reg("y", "reg." + operation, [x, x, m] if masked else [x, x], span=SPAN)
            # This result must be bound to dst's outer tile handle. No vstore
            # result or vecscope-local tile handle is legal outside the scope.
            out = ib.emit_reg_store("out", dst, y, offset=offset, mask=m if masked else None, span=SPAN)
        ib.let("consumer", tile.add(out, src))
    program = ir.Program([f.get_result()], "RegisterKernel", SPAN)
    with passes.PassContext([]):
        return passes.init_mem_ref()(program)


def generate(program):
    return codegen.PTOCodegen().generate(program, emit_tile_addr=False, emit_source_loc=False)


@pytest.mark.parametrize("active", [0, 67, 128], ids=["all_false", "mixed", "all_true"])
def test_elementwise_select_mask_lanes(active):
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(src: pl.Tile[[128], pl.FP32, pl.Mem.Vec]):
        with pl.reg_scope():
            v = pl.reg.load(src, lanes=128)
            mask = pl.reg.active_mask(active, lanes=128)
            selected = pl.select(mask, -1.0, v)
            _stored = pl.reg.store(src, value=selected)

    with passes.PassContext([]):
        program = passes.flatten_call_expr()(ir.Program([kernel], "SelectMask", SPAN))
        source = codegen.PTOCodegen().generate(passes.init_mem_ref()(program), emit_source_loc=False)
    assert "pto.vmi.vbrc " in source and "pto.vmi.vsel " in source
    assert "!pto.vmi.mask<128xpred>" in source


@pytest.mark.parametrize(
    "dtype,lanes",
    [
        ("FP32", 128),
        ("FP32", 256),
        ("FP16", 256),
        ("BF16", 256),
        ("INT32", 128),
        ("UINT32", 128),
        ("INT16", 256),
        ("UINT16", 256),
        ("INT8", 256),
        ("UINT8", 256),
    ],
)
@pytest.mark.ptoas_compile
def test_elementwise_select_full_pipeline(dtype, lanes, tmp_path):
    if dtype in ("FP16", "BF16"):
        # The VF helper ABI does not support half-precision runtime scalar captures.
        scalar_params = ""
        threshold, lower, upper = "1.0", "-2.0", "2.0"
    else:
        scalar_params = (
            f", threshold: pl.Scalar[pl.{dtype}], lower: pl.Scalar[pl.{dtype}], upper: pl.Scalar[pl.{dtype}]"
        )
        threshold, lower, upper = "threshold", "lower", "upper"
    program = pl.parse_program(f"""
@pl.program
class Select:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, src: pl.Tensor[[1, {lanes}], pl.{dtype}],
               dst: pl.Out[pl.Tensor[[4, {lanes}], pl.{dtype}]]{scalar_params}):
        tile = pl.load(src, [0, 0], [1, {lanes}], target_memory=pl.Mem.Vec)
        flat = pl.reshape(tile, [{lanes}])
        result = pl.tile.full([{4 * lanes}], dtype=pl.{dtype}, value=0)
        with pl.reg_scope():
            v = pl.reg.load(flat, lanes={lanes})
            shift = pl.select(v > {threshold}, v - {threshold}, 0)
            positive = pl.select(v < 0, 0, v)
            clamp = pl.select(v < {lower}, {lower}, pl.select(v > {upper}, {upper}, v))
            ne = pl.select(v != v, 7, v)
            result = pl.reg.store(result, 0, shift)
            result = pl.reg.store(result, {lanes}, positive)
            result = pl.reg.store(result, {2 * lanes}, clamp)
            result = pl.reg.store(result, {3 * lanes}, ne)
        pl.store(pl.reshape(result, [4, {lanes}]), [0, 0], dst)
""")
    with passes.PassContext([]):
        optimized = ir.PassManager(ir.OptimizationStrategy.Default).run_passes(program)
    emitter = codegen.PTOCodegen()
    source = emitter.generate(optimized, emit_source_loc=False)
    bundle = emitter.generate_bundle(optimized, emit_source_loc=False)
    assert len(bundle.helpers) == 1
    helper = bundle.helpers[0].source
    for pto in (source, helper):
        for instruction in ("vcmps", "vcmp", "vbrc", "vsub", "vsel"):
            assert f"pto.vmi.{instruction} " in pto
        assert pto.count("pto.vmi.vsel ") == 5
        assert ("pto.vmi.vnot " in pto) == getattr(pl, dtype).is_float()
        assert f"!pto.vmi.mask<{lanes}xpred>" in pto
        predicates = ("ogt", "olt", "oeq") if getattr(pl, dtype).is_float() else ("gt", "lt", "ne")
        for predicate in predicates:
            assert f'cmp = "{predicate}"' in pto
    compile_review_pto(source, tmp_path, level="level3")
    compile_review_pto(helper, tmp_path, level="level3")


def test_typed_load_store_and_external_tile_alias():
    mlir = generate(build_kernel())
    before, region = mlir.split("pto.vecscope {", 1)
    body, after = region.split("\n  }", 1)
    assert before.count("pto.tile_buf_addr") == 2
    assert "pto.tile_buf_addr" not in body
    load = next(line for line in body.splitlines() if "pto.vmi.vload " in line)
    assert load.endswith(" : !pto.ptr<f32, ub>, index -> !pto.vmi.vreg<64xf32>")
    store = next(line.strip() for line in body.splitlines() if "pto.vmi.vstore" in line)
    assert store.startswith("pto.vmi.vstore ")
    assert store.endswith(" : !pto.vmi.vreg<64xf32>, !pto.ptr<f32, ub>, index")
    assert "pto.tadd" in after
    assert "pto.alloc_tile" not in body
    assert "scf.yield" not in body


def test_register_module_selects_vpto():
    assert 'pto.backend = "vpto"' in generate(build_kernel())


def test_ordinary_module_keeps_emitc_default():
    @pl.function(type=pl.FunctionType.AIV)
    def ordinary():
        _tile = pl.tile.full([1, 128], pl.FP32, 0.0)

    program = ir.Program([ordinary], "Ordinary", SPAN)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(program)
    assert "pto.backend" not in generate(program)


def frontend_tile_kernel():
    @pl.function(type=pl.FunctionType.AIV)
    def register_kernel(
        src: pl.Tile[[128], pl.FP32, pl.MemorySpace.Vec],
        dst: pl.InOut[pl.Tile[[128], pl.FP32, pl.MemorySpace.Vec]],
    ):
        with pl.reg_scope():
            x = pl.reg.load(src, lanes=64)
            y = pl.reg.add(x, x)
            out = pl.reg.store(dst, value=y)
        _unused = pl.tile.add(out, out)

    return ir.Program([register_kernel], "RegisterKernel", SPAN)


def test_frontend_register_scope_survives_flattening():
    with passes.PassContext([]):
        lowered = passes.flatten_tile_nd_to_2d()(frontend_tile_kernel())
        lowered = passes.init_mem_ref()(lowered)
    mlir = codegen.PTOCodegen().generate(lowered, emit_source_loc=False)
    assert "!pto.ptr<f32, ub>" in mlir.splitlines()[1]
    assert "pto.castptr %arg0 : !pto.ptr<f32, ub> -> i64" in mlir


@pytest.mark.ptoas_compile
def test_frontend_register_kernel_compiles_with_vpto(tmp_path):
    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable")
    # Exercise the same Python example that previously produced a GM pointer
    # consumed as a tile_buf. Level3 preserves caller-owned UB addresses.
    with passes.PassContext([]):
        lowered = passes.flatten_tile_nd_to_2d()(frontend_tile_kernel())
        lowered = passes.init_mem_ref()(lowered)
        lowered = passes.allocate_memory_addr()(lowered)
    source = tmp_path / "register_kernel.pto"
    source.write_text(codegen.PTOCodegen().generate(lowered, emit_source_loc=False))
    output = tmp_path / "register_kernel.vpto"
    result = subprocess.run(
        [compiler, str(source), "--pto-arch=a5", "--pto-level=level3", "--emit-vpto", "-o", str(output)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "pto.vecscope" in output.read_text()


@pytest.mark.ptoas_compile
def test_frontend_fp32_8x256_muladd_register_loop_compiles_with_vpto(tmp_path):
    @pl.function(type=pl.FunctionType.AIV)
    def multiply_add(
        a: pl.Tile[
            [8, 256],
            pl.FP32,
            pl.MemorySpace.Vec,
            pl.TileView(valid_shape=[8, 256], stride=[256, 1], start_offset=0),
        ],
        b: pl.Tile[
            [8, 256],
            pl.FP32,
            pl.MemorySpace.Vec,
            pl.TileView(valid_shape=[8, 256], stride=[256, 1], start_offset=0),
        ],
        c: pl.Tile[
            [8, 256],
            pl.FP32,
            pl.MemorySpace.Vec,
            pl.TileView(valid_shape=[8, 256], stride=[256, 1], start_offset=0),
        ],
        dst: pl.Out[
            pl.Tile[
                [8, 256],
                pl.FP32,
                pl.MemorySpace.Vec,
                pl.TileView(valid_shape=[8, 256], stride=[256, 1], start_offset=0),
            ]
        ],
    ):
        with pl.reg_scope():
            # One 256-byte FP32 register covers 64 elements. The 32 iterations
            # cover all 8*256 elements; offsets are in elements, not bytes.
            for block in pl.range(32):
                offset = block * 64
                x = pl.reg.load(a, offset=offset, lanes=64)
                y = pl.reg.load(b, offset=offset, lanes=64)
                z = pl.reg.load(c, offset=offset, lanes=64)
                product = pl.reg.mul(x, y)
                result = pl.reg.add(product, z)
                _out = pl.reg.store(dst, offset=offset, value=result)

    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable")
    with passes.PassContext([]):
        program = ir.Program([multiply_add], "RegisterMulAdd", SPAN)
        program = passes.flatten_tile_nd_to_2d()(program)
        program = passes.init_mem_ref()(program)
        program = passes.allocate_memory_addr()(program)
    source = codegen.PTOCodegen().generate(program, emit_source_loc=False)
    body = source.split("pto.vecscope {", 1)[1]
    assert "scf.for" in body
    assert "arith.muli" in body
    assert body.count("pto.vmi.vload ") == 3
    assert body.count("pto.vmi.vstore ") == 1
    assert "pto.vmi.vmul " in body and "pto.vmi.vadd " in body
    assert "!pto.vmi.vreg<64xf32>" in body
    assert "rows=8, cols=256" in source
    path = tmp_path / "reg_muladd_fp32_8x256.pto"
    output = tmp_path / "reg_muladd_fp32_8x256.vpto"
    path.write_text(source)
    compiled = subprocess.run(
        [compiler, str(path), "--pto-arch=a5", "--pto-level=level3", "--emit-vpto", "-o", str(output)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert compiled.returncode == 0, compiled.stderr
    assert "pto.vecscope" in output.read_text()


@pytest.mark.ptoas_compile
def test_review_reg_access_adds_tile_view_origin(tmp_path):
    ib = IRBuilder()
    with ib.function("view_origin", span=SPAN, type=ir.FunctionType.AIV) as f:
        src = ib.let(
            "src",
            tile.full([128], dtype=DataType.FP32, value=1.0),
            type=ir.TileType(
                [128],
                DataType.FP32,
                tile_view=ir.TileView([128], [1], ir.ConstInt(32, DataType.INT64, SPAN)),
                memory_space=ir.MemorySpace.Vec,
            ),
        )
        dst = ib.let("dst", tile.create([128], dtype=DataType.FP32, target_memory=ir.MemorySpace.Vec))
        with ib.reg_scope(SPAN):
            x = ib.emit_reg("x", "reg.load", [src, integer(0)], {"lanes": 64}, SPAN)
            ib.emit_reg_store("out", dst, x, span=SPAN)
    with passes.PassContext([]):
        source = generate(passes.init_mem_ref()(ir.Program([f.get_result()], "Review", SPAN)))
    assert "arith.addi" in source
    compile_review_pto(source, tmp_path)


@pytest.mark.ptoas_compile
def test_review_parameter_plain_alias_keeps_caller_backing(tmp_path):
    ib = IRBuilder()
    with ib.function("parameter_alias", span=SPAN, type=ir.FunctionType.AIV) as f:
        src_type = ir.TileType([128], DataType.FP32, memory_space=ir.MemorySpace.Vec)
        src = f.param("src", src_type, SPAN)
        alias = ib.let("alias", src, type=src_type)
        with ib.reg_scope(SPAN):
            ib.emit_reg("x", "reg.load", [alias, integer(0)], {"lanes": 64}, SPAN)
    with passes.PassContext([]):
        program = ir.Program([f.get_result()], "Review", SPAN)
        program = passes.allocate_memory_addr()(passes.init_mem_ref()(program))
    source = codegen.PTOCodegen().generate(program, emit_source_loc=False)
    assert "pto.tile_buf_addr %src_tile" in source
    assert "pto.tile_buf_addr %alias" not in source
    compile_review_pto(source, tmp_path, level="level3")


@pytest.mark.ptoas_compile
def test_review_branch_accepts_equivalent_external_tile_alias(tmp_path):
    """Branch results compare canonical external handles, not Var identity."""
    ib = IRBuilder()
    with ib.function("branch_alias", span=SPAN, type=ir.FunctionType.AIV) as f:
        condition = f.param("condition", ir.ScalarType(DataType.BOOL), SPAN)
        src_type = ir.TileType([128], DataType.FP32, memory_space=ir.MemorySpace.Vec)
        src = f.param("src", src_type, SPAN)
        alias = ib.let("alias", src, type=src_type)
        with ib.reg_scope(SPAN):
            value = ib.emit_reg(
                "value",
                "reg.broadcast",
                [ir.ConstFloat(1.0, DataType.FP32, SPAN)],
                {"lanes": 64, "dtype": DataType.FP32},
                SPAN,
            )
            with ib.if_stmt(condition, SPAN) as branch:
                branch.return_var("out", src_type, SPAN)
                then_out = ib.emit_reg_store("then_out", src, value, span=SPAN)
                ib.set_yield([then_out], SPAN)
                branch.else_(SPAN)
                else_out = ib.emit_reg_store("else_out", alias, value, span=SPAN)
                ib.set_yield([else_out], SPAN)
            out = branch.output(0)
            ib.emit_reg("loaded", "reg.load", [out, integer(0)], {"lanes": 64}, SPAN)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([f.get_result()], "Review", SPAN))
        program = passes.allocate_memory_addr()(program)
    source = codegen.PTOCodegen().generate(program, emit_source_loc=False)
    assert source.count("pto.tile_buf_addr %src") == 1
    assert "pto.tile_buf_addr %alias" not in source
    compile_review_pto(source, tmp_path, level="level3")


@pytest.mark.parametrize("separate_calls", [False, True])
def test_review_tile_alias_provenance_resets_between_functions(separate_calls):
    """A Var reused in a later IR must not inherit an earlier alias binding."""
    tile_type = ir.TileType([128], DataType.FP32, memory_space=ir.MemorySpace.Vec)
    src = ir.Var("old_source", tile_type, SPAN)
    alias = ir.Var("alias", tile_type, SPAN)
    first = ir.Function("first", [src], [], ir.AssignStmt(alias, src, SPAN), SPAN, type=ir.FunctionType.AIV)
    with passes.PassContext([]):
        first_program = passes.init_mem_ref()(ir.Program([first], "First", SPAN))
    first = first_program.get_function("first")
    assert first is not None
    assert isinstance(first.body, ir.SeqStmts)
    assignment = first.body.stmts[-1]
    assert isinstance(assignment, ir.AssignStmt)
    alias = assignment.var
    load = ir.create_op_call("reg.load", [alias, integer(0)], {"lanes": 64}, SPAN)
    loaded = ir.Var("loaded", load.type, SPAN)
    second = ir.Function(
        "second",
        [alias],
        [],
        ir.RegScopeStmt("reg", ir.AssignStmt(loaded, load, SPAN), SPAN),
        SPAN,
        type=ir.FunctionType.AIV,
    )
    # Reusing the same node deterministically exercises the stale raw-pointer
    # key, without relying on allocator address reuse after an IR is destroyed.
    emitter = codegen.PTOCodegen()
    program = ir.Program([second], "Second", SPAN)
    fresh = codegen.PTOCodegen().generate(program, emit_source_loc=False)
    if separate_calls:
        emitter.generate(first_program, emit_source_loc=False)
        reused = emitter.generate(program, emit_source_loc=False)
        assert reused == fresh
    else:
        reused = emitter.generate(ir.Program([first, second], "Both", SPAN), emit_source_loc=False)
        second_body = reused.split("func.func @second", 1)[1]
        assert "old_source" not in second_body
        assert "pto.tile_buf_addr %alias_tile" in second_body


def test_index_gen_bf16_rejected_by_builder_before_codegen():
    ib = IRBuilder()
    with pytest.raises(ValueError, match="index_gen.*BF16|BF16.*VCI"):
        with ib.function("bf16_index_gen", span=SPAN, type=ir.FunctionType.AIV):
            with ib.reg_scope(SPAN):
                ib.emit_reg(
                    "indices",
                    "reg.index_gen",
                    [ir.ConstFloat(0.0, DataType.BF16, SPAN)],
                    {"lanes": 64, "dtype": DataType.BF16, "order": "ascending"},
                    SPAN,
                )


@pytest.mark.ptoas_compile
def test_review_parameter_view_keeps_caller_backing(tmp_path):
    ib = IRBuilder()
    with ib.function("parameter_view", span=SPAN, type=ir.FunctionType.AIV) as f:
        src = f.param(
            "src",
            ir.TileType([128], DataType.FP32, memory_space=ir.MemorySpace.Vec),
            SPAN,
        )
        view = ib.let(
            "view",
            tile.reshape(src, [1, 128]),
            type=ir.TileType(
                [1, 128],
                DataType.FP32,
                tile_view=ir.TileView([1, 128], [128, 1], integer(0)),
                memory_space=ir.MemorySpace.Vec,
            ),
        )
        with ib.reg_scope(SPAN):
            ib.emit_reg("x", "reg.load", [view, integer(0)], {"lanes": 64}, SPAN)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([f.get_result()], "Review", SPAN))
        program = passes.allocate_memory_addr()(program)
    source = codegen.PTOCodegen().generate(program, emit_source_loc=False)
    assert source.count("pto.alloc_tile") == 1
    assert "pto.alloc_tile addr = %src_addr" in source
    compile_review_pto(source, tmp_path, level="level3")


def frontend_tensor_kernel():
    # Tensor parameters are the public GM ABI; Tile parameters above exercise
    # the lower-level caller-owned UB ABI. Both must reach valid codegen.
    @pl.function(type=pl.FunctionType.AIV)
    def register_tensor_kernel(
        src: pl.Tensor[[1, 128], pl.FP32],
        dst: pl.InOut[pl.Tensor[[1, 128], pl.FP32]],
    ):
        tile_src: pl.Tile[
            [1, 128], pl.FP32, pl.MemorySpace.Vec, pl.TileView(valid_shape=[1, 128], stride=[128, 1])
        ] = pl.tile.load(src, [0, 0], [1, 128], [1, 128], target_memory=pl.MemorySpace.Vec)
        tile_dst: pl.Tile[
            [1, 128], pl.FP32, pl.MemorySpace.Vec, pl.TileView(valid_shape=[1, 128], stride=[128, 1])
        ] = pl.tile.load(dst, [0, 0], [1, 128], [1, 128], target_memory=pl.MemorySpace.Vec)
        with pl.reg_scope():
            x = pl.reg.load(tile_src, lanes=64)
            y = pl.reg.add(x, x)
            out = pl.reg.store(tile_dst, value=y)
        _stored = pl.tile.store(out, [0, 0], dst)

    return ir.Program([register_tensor_kernel], "RegisterTensor", SPAN)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
def test_tensor_frontend_default_pipeline(tmp_path, planner):
    with passes.PassContext([], memory_planner=planner):
        ir.compile(
            frontend_tensor_kernel(),
            output_dir=str(tmp_path),
            backend_type=backend.BackendType.Ascend950,
            skip_ptoas=True,
        )
    source = tmp_path / "kernels/aiv/register_tensor_kernel.pto"
    assert 'pto.backend = "vpto"' in source.read_text()
    compiler = find_ptoas_binary()
    if compiler is not None:
        level = "level2" if planner == passes.MemoryPlanner.PTOAS else "level3"
        result = subprocess.run(
            [compiler, str(source), "--pto-arch=a5", f"--pto-level={level}", "--emit-vpto"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert result.returncode == 0, result.stderr


def test_vpto_object_artifact_is_not_wrapped_as_cpp(tmp_path, monkeypatch):
    binary = b"\x7fELF\x00\xff"

    def fake_ptoas(pto_path, output_path, ptoas_flags=None):
        assert output_path.endswith(".o")
        with open(output_path, "wb") as output:
            output.write(binary)

    monkeypatch.setattr(pto_backend, "_run_ptoas", fake_ptoas)
    # Explicit diagnostic VPTO modules retain their object-output route. The
    # execution driver now generates an EmitC caller plus separate helpers.
    program = build_kernel()
    function = program.get_function("register_kernel")
    assert function is not None
    files = {}
    pto_backend._emit_single_function_output(
        files,
        function,
        generate(program),
        str(tmp_path),
        skip_ptoas=False,
    )
    assert (tmp_path / "kernels/aiv/register_kernel.o").read_bytes() == binary
    assert not (tmp_path / "kernels/aiv/register_kernel.cpp").exists()
    assert '"artifact_kind": "fatobj"' in files["kernels/aiv/register_kernel.o.json"]


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    "operation,opcode",
    [
        ("add", "vadd"),
        ("sub", "vsub"),
        ("mul", "vmul"),
        ("div", "vdiv"),
        ("minimum", "vmin"),
        ("maximum", "vmax"),
        ("compare", "vcmp"),
        ("mask_and", "vand"),
        ("mask_or", "vor"),
        ("mask_xor", "vxor"),
        ("mask_not", "vnot"),
    ],
)
def test_schema_opcode_and_typed_operands(operation, opcode, tmp_path):
    mlir = generate(build_kernel(operation))
    assert "pto.vmi." + opcode + " " in mlir
    assert "!pto.vmi.mask<64xpred>" in mlir
    if operation == "compare":
        assert 'cmp = "lt"' in mlir
        assert "pto.vmi.vsel" in mlir
    compile_review_pto(mlir, tmp_path)


@pytest.mark.parametrize("dtype,spelling", [(DataType.INT32, "si32"), (DataType.UINT32, "ui32")])
def test_register_signedness_is_explicit(dtype, spelling):
    mlir = generate(build_kernel(dtype=dtype))
    assert f"!pto.vmi.vreg<64x{spelling}>" in mlir


@pytest.mark.ptoas_compile
def test_dynamic_offset_passes_through_to_vpto(tmp_path):
    offset = ir.Var("offset", ir.ScalarType(DataType.INDEX), SPAN)
    source = generate(build_kernel(offset=offset))
    assert "pto.vmi.vload" in source
    assert "arith.addi %arg0," in source
    compile_review_pto(source, tmp_path)


@pytest.mark.ptoas_compile
def test_dynamic_valid_shape_passes_through_to_vpto(tmp_path):
    source = generate(build_kernel(dynamic_valid=True))
    assert "valid_col = %arg0" in source
    compile_review_pto(source, tmp_path)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    "dtype",
    [
        DataType.FP16,
        DataType.BF16,
        DataType.FP32,
        DataType.INT8,
        DataType.UINT8,
        DataType.INT16,
        DataType.UINT16,
        DataType.INT32,
        DataType.UINT32,
    ],
)
@pytest.mark.parametrize("active", [0, 32, 64])
def test_vf_storage_generators_and_masks_compile(dtype, active, tmp_path):
    """Exercise each documented storage dtype and empty/partial/full predication."""
    ib = IRBuilder()
    with ib.function("generators", span=SPAN, type=ir.FunctionType.AIV) as f:
        src = ib.let("src", tile.full([128], dtype=dtype, value=1))
        dst = ib.let("dst", tile.full([128], dtype=dtype, value=0))
        with ib.reg_scope(SPAN):
            x = ib.emit_reg("x", "reg.load", [src, integer(0)], {"lanes": 64}, SPAN)
            literal = ir.ConstFloat(1, dtype, SPAN) if dtype.is_float() else ir.ConstInt(1, dtype, SPAN)
            value = ib.emit_reg("value", "reg.broadcast", [literal], {"lanes": 64, "dtype": dtype}, SPAN)
            if dtype != DataType.BF16:
                zero = ir.ConstFloat(0, dtype, SPAN) if dtype.is_float() else ir.ConstInt(0, dtype, SPAN)
                value = ib.emit_reg("indices", "reg.index_gen", [zero], {"lanes": 64, "dtype": dtype}, SPAN)
            full = ib.emit_reg("full", "reg.full_mask", [], {"lanes": 64}, SPAN)
            prefix = ib.emit_reg("prefix", "reg.active_mask", [integer(active)], {"lanes": 64}, SPAN)
            predicate = ib.emit_reg("predicate", "reg.mask_and", [full, prefix], span=SPAN)
            result = ib.emit_reg("sum", "reg.add", [x, value, predicate], span=SPAN)
            ib.emit_reg_store("out", dst, result, mask=predicate, span=SPAN)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([f.get_result()], "Generators", SPAN))
    source = generate(program)
    assert "pto.vmi.vbr" in source and "pto.vmi.pset" in source
    assert "pto.vmi.vload" in source and "pto.vmi.vstore" in source
    assert 'pmode = "merge"' in source
    compile_review_pto(source, tmp_path)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("scalar", [False, True])
@pytest.mark.parametrize(
    "dtype, lanes, value, predicate",
    [
        (dtype, lanes, value, predicate)
        for dtype, lanes, value in [
            (DataType.FP32, 64, 2.0),
            (DataType.FP16, 128, 2.0),
            (DataType.BF16, 128, 2.0),
            (DataType.INT8, 256, -2),
            (DataType.INT16, 128, -2),
            (DataType.UINT8, 256, 128),
            (DataType.UINT16, 128, 32768),
        ]
        for predicate in ("eq", "ne", "lt", "le", "gt", "ge")
        + (("oeq", "one", "olt", "ole", "ogt", "oge") if dtype.is_float() else ())
    ],
)
def test_vf_comparison_predicates_compile(scalar, dtype, lanes, value, predicate, tmp_path):
    ib = IRBuilder()
    with ib.function("comparison", span=SPAN, type=ir.FunctionType.AIV) as f:
        dst = ib.let("dst", tile.full([lanes], dtype=dtype, value=0))
        with ib.reg_scope(SPAN):
            lhs = (
                ir.ConstFloat(float(value), dtype, SPAN)
                if dtype.is_float()
                else ir.ConstInt(int(value), dtype, SPAN)
            )
            threshold = ir.ConstFloat(1, dtype, SPAN) if dtype.is_float() else ir.ConstInt(1, dtype, SPAN)
            attrs = {"lanes": lanes, "dtype": dtype}
            x = ib.emit_reg("x", "reg.broadcast", [lhs], attrs, SPAN)
            y = ib.emit_reg("y", "reg.broadcast", [threshold], attrs, SPAN)
            seed = ib.emit_reg("seed", "reg.full_mask", [], {"lanes": lanes}, SPAN)
            condition = ib.emit_reg(
                "condition",
                "reg.compares" if scalar else "reg.compare",
                [x, threshold if scalar else y, seed],
                {"predicate": predicate},
                SPAN,
            )
            selected = ib.emit_reg("selected", "reg.select", [condition, x, y], span=SPAN)
            ib.emit_reg_store("out", dst, selected, span=SPAN)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([f.get_result()], "Comparison", SPAN))
    source = generate(program)
    assert f'cmp = "{predicate}"' in source
    assert ("pto.vmi.vcmps " if scalar else "pto.vmi.vcmp ") in source
    assert f"!pto.vmi.mask<{lanes}xpred>" in source
    assert "pto.vmi.vsel " in source
    if dtype.is_float() and predicate in ("ne", "one"):
        llvm = compile_review_pto(source, tmp_path, emit=LLVM_IR_FLAG).read_text()
        assert "@llvm.hivm.vcmp.ne." in llvm
    else:
        compile_review_pto(source, tmp_path)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    "dtype,index_dtype,lanes",
    [
        (DataType.INT8, DataType.UINT8, 64),
        (DataType.INT8, DataType.UINT8, 128),
        (DataType.INT8, DataType.UINT8, 256),
        (DataType.FP16, DataType.UINT16, 64),
        (DataType.FP16, DataType.UINT16, 128),
        (DataType.FP32, DataType.UINT32, 64),
    ],
)
def test_vf_gather_lane_widths_compile(dtype, index_dtype, lanes, tmp_path):
    ib = IRBuilder()
    with ib.function("gather", span=SPAN, type=ir.FunctionType.AIV) as f:
        dst = ib.let("dst", tile.full([256], dtype=dtype, value=0))
        with ib.reg_scope(SPAN):
            value = ib.emit_reg("value", "reg.load", [dst, integer(0)], {"lanes": lanes}, SPAN)
            indices = ib.emit_reg(
                "indices",
                "reg.index_gen",
                [ir.ConstInt(0, index_dtype, SPAN)],
                {"lanes": lanes, "dtype": index_dtype},
                SPAN,
            )
            result = ib.emit_reg("result", "reg.gather_lanes", [value, indices], span=SPAN)
            ib.emit_reg_store("out", dst, result, span=SPAN)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([f.get_result()], "Gather", SPAN))
    source = generate(program)
    assert "pto.vmi.vselr" in source
    compile_review_pto(source, tmp_path)


def test_vf_fp32_to_fp16_rejects_backend_unsupported_h_rounding():
    x = vector(DataType.FP32)
    with pytest.raises(ValueError, match="Unsupported rounding"):
        pl.reg.convert(x, dtype=DataType.FP16, rounding="H", saturate=False)


def test_non_a5_codegen_rejects_registers():
    program = build_kernel()
    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend910)
    with pytest.raises(ValueError, match="A5|register|RegScope"):
        generate(program)


def compile_review_pto(source, tmp_path, level="level2", *, extra_flags=(), emit="--emit-vpto"):
    """Compile generated PTO through PTOAS."""
    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable")
    path = tmp_path / "review.pto"
    output = tmp_path / ("review.ll" if emit == LLVM_IR_FLAG else "review.vpto")
    path.write_text(source)
    result = subprocess.run(
        [
            compiler,
            str(path),
            "--pto-arch=a5",
            f"--pto-level={level}",
            *extra_flags,
            emit,
            "-o",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return output


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("operation", ["reduce_sum", "reduce_max", "reduce_min"])
@pytest.mark.parametrize(
    "dtype", [DataType.FP16, DataType.FP32, DataType.INT16, DataType.UINT16, DataType.INT32, DataType.UINT32]
)
def test_reduction_register_broadcast(operation, dtype, tmp_path):
    ib = IRBuilder()
    with ib.function("reduction_broadcast", span=SPAN, type=ir.FunctionType.AIV) as f:
        dst = ib.let("dst", tile.create([64], dtype=dtype, target_memory=ir.MemorySpace.Vec))
        with ib.reg_scope(SPAN):
            x = ib.emit_reg(
                "x",
                "reg.broadcast",
                [ir.ConstFloat(1.0, dtype, SPAN) if dtype.is_float() else ir.ConstInt(1, dtype, SPAN)],
                {"lanes": 64, "dtype": dtype},
                SPAN,
            )
            m = ib.emit_reg("m", "reg.full_mask", [], {"lanes": 64}, SPAN)
            reduced = ib.emit_reg(
                "reduced",
                f"reg.{operation}",
                [x, m],
                {"reassoc": True} if operation == "reduce_sum" else {},
                SPAN,
            )
            result = ib.emit_reg("result", "reg.broadcast", [reduced], {"lanes": 64, "dtype": dtype}, SPAN)
            ib.emit_reg_store("out", dst, result, span=SPAN)
    with passes.PassContext([]):
        source = generate(passes.init_mem_ref()(ir.Program([f.get_result()], "Broadcast", SPAN)))
    broadcast = next(line for line in source.splitlines() if "pto.vmi.vbrc %reduced" in line)
    assert "!pto.vmi.vreg<1x" in broadcast and "-> !pto.vmi.vreg<64x" in broadcast
    compile_review_pto(source, tmp_path)


@pytest.mark.ptoas_compile
def test_review_masked_store_preserves_inactive_lanes(tmp_path):
    source = generate(build_kernel(masked=True))
    store = next(line for line in source.splitlines() if "pto.vmi.vstore" in line)
    assert 'pmode = "merge"' in store
    assert store.endswith(" : !pto.vmi.vreg<64xf32>, !pto.ptr<f32, ub>, index, !pto.vmi.mask<64xpred>")
    compile_review_pto(source, tmp_path)


_CONVERT_FP8_DTYPES = (DataType.FP8E4M3FN, DataType.FP8E5M2)
_CONVERT_PACKED_FP4_DTYPES = (DataType.FP4E2M1X2, DataType.FP4E1M2X2)
_CONVERT_BYTE_DTYPES = (*_CONVERT_FP8_DTYPES, *_CONVERT_PACKED_FP4_DTYPES, DataType.HF8)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize(
    "src_dtype,dst_dtype,attrs",
    [
        (DataType.FP16, DataType.FP32, {}),
        (DataType.BF16, DataType.FP32, {}),
        *[
            (DataType.FP32, DataType.BF16, {"saturate": sat, "rounding": rounding})
            for rounding in ("R", "A", "Z")
            for sat in (False, True)
        ],
        (DataType.INT32, DataType.FP32, {}),
        (DataType.INT8, DataType.FP16, {}),
        (DataType.INT8, DataType.INT16, {}),
        (DataType.INT16, DataType.INT32, {}),
        (DataType.UINT8, DataType.UINT16, {}),
        (DataType.UINT16, DataType.UINT32, {}),
        (DataType.INT32, DataType.INT8, {"saturate": False}),
        (DataType.INT16, DataType.INT8, {"saturate": False}),
        (DataType.INT8, DataType.INT32, {}),
        (DataType.UINT8, DataType.UINT32, {}),
        (DataType.UINT32, DataType.INT8, {"saturate": False}),
        (DataType.UINT16, DataType.INT8, {"saturate": False}),
        (DataType.FP16, DataType.BF16, {"rounding": "H"}),
        (DataType.FP16, DataType.INT32, {"rounding": "Z"}),
        *[
            (src, dst, {"saturate": sat, **({"rounding": rounding} if rounding else {})})
            for src, dst, rounding in [
                (DataType.BF16, DataType.FP16, "H"),
                (DataType.FP32, DataType.INT16, "Z"),
                (DataType.FP16, DataType.INT16, "Z"),
                (DataType.FP16, DataType.INT8, "Z"),
                (DataType.FP16, DataType.UINT8, "Z"),
                (DataType.BF16, DataType.INT32, "Z"),
                (DataType.INT32, DataType.INT16, None),
                (DataType.UINT32, DataType.UINT16, None),
                (DataType.UINT32, DataType.UINT8, None),
                (DataType.UINT16, DataType.UINT8, None),
                (DataType.INT32, DataType.UINT16, None),
                (DataType.INT32, DataType.UINT8, None),
                (DataType.INT16, DataType.UINT8, None),
                (DataType.UINT32, DataType.INT16, None),
            ]
            for sat in (False, True)
        ],
        *[(DataType.HF8, fp, {}) for fp in (DataType.FP16, DataType.BF16, DataType.FP32)],
        *[
            (fp, DataType.HF8, {"saturate": sat})
            for fp in (DataType.FP16, DataType.FP32)
            for sat in (False, True)
        ],
        *[(DataType.BF16, fp4, {"rounding": "R"}) for fp4 in _CONVERT_PACKED_FP4_DTYPES],
        *[
            (src, dst, {"saturate": False, "rounding": "R"} if dst in _CONVERT_FP8_DTYPES else {})
            for fp8 in _CONVERT_FP8_DTYPES
            for fp in (DataType.FP16, DataType.BF16, DataType.FP32)
            for src, dst in ((fp, fp8), (fp8, fp))
        ],
        *[
            (DataType.FP32, DataType.FP16, {"saturate": sat, "rounding": rounding})
            for rounding in ("R", "A", "Z")
            for sat in (False, True)
        ],
        *[
            (DataType.FP32, DataType.INT32, {"saturate": sat, "rounding": rounding})
            for rounding in ("R", "A", "F", "C", "Z")
            for sat in (False, True)
        ],
    ],
)
def test_review_conversion_attribute_presence(src_dtype, dst_dtype, attrs, masked, tmp_path):
    ib = IRBuilder()
    with ib.function("convert", span=SPAN, type=ir.FunctionType.AIV) as f:
        storage_dtype = DataType.UINT8 if dst_dtype in _CONVERT_BYTE_DTYPES else dst_dtype
        dst = ib.let("dst", tile.create([128], dtype=storage_dtype, target_memory=ir.MemorySpace.Vec))
        with ib.reg_scope(SPAN):
            seed_dtype = DataType.FP32 if src_dtype in _CONVERT_BYTE_DTYPES else src_dtype
            scalar = (
                ir.ConstFloat(1.0, seed_dtype, SPAN)
                if seed_dtype.is_float()
                else ir.ConstInt(1, seed_dtype, SPAN)
            )
            lanes = 128 if dst_dtype in _CONVERT_PACKED_FP4_DTYPES else 64
            x = ib.emit_reg("x", "reg.broadcast", [scalar], {"lanes": lanes, "dtype": seed_dtype}, SPAN)
            if src_dtype in (*_CONVERT_FP8_DTYPES, DataType.HF8):
                x = ib.emit_reg(
                    "packed",
                    "reg.convert",
                    [x],
                    {
                        "dtype": src_dtype,
                        "saturate": False,
                        **({"rounding": "R"} if src_dtype in _CONVERT_FP8_DTYPES else {}),
                    },
                    SPAN,
                )
            args = [x]
            if masked:
                args.append(
                    ib.emit_reg("keep", "reg.active_mask", [integer(lanes // 2 + 1)], {"lanes": lanes}, SPAN)
                )
            y = ib.emit_reg("y", "reg.convert", args, {"dtype": dst_dtype, **attrs}, SPAN)
            if dst_dtype in _CONVERT_BYTE_DTYPES:
                y = ib.emit_reg("bytes", "reg.interpret_cast", [y], {"dtype": storage_dtype}, SPAN)
            ib.emit_reg_store("out", dst, y, span=SPAN)
    with passes.PassContext([]):
        source = generate(passes.init_mem_ref()(ir.Program([f.get_result()], "Review", SPAN)))
    cvt = next(line for line in source.splitlines() if "%y = pto.vmi.vcvt" in line)
    source_zeroing = masked and (
        dst_dtype in _CONVERT_PACKED_FP4_DTYPES
        or (src_dtype, dst_dtype)
        in {
            (DataType.INT8, DataType.FP16),
            (DataType.FP16, DataType.BF16),
            (DataType.BF16, DataType.FP16),
            (DataType.FP16, DataType.HF8),
            (DataType.FP32, DataType.HF8),
            (DataType.FP32, DataType.BF16),
            (DataType.FP32, DataType.FP8E4M3FN),
            (DataType.FP32, DataType.FP8E5M2),
        }
        or (
            src_dtype.is_int()
            and dst_dtype.is_int()
            and (src_dtype.get_bit() < dst_dtype.get_bit() or attrs.get("saturate") is False)
        )
    )
    assert ("!pto.vmi.mask<" in cvt) == (masked and not source_zeroing)
    assert ("pto.vmi.vor " in source) == source_zeroing
    if source_zeroing:
        assert '%keep {pmode = "zero"}' in source
        if src_dtype.is_float():
            assert f"!pto.vmi.vreg<{lanes}xui{src_dtype.get_bit()}>" in source
            assert "%convert_masked_input = pto.vmi.vinterpret_cast %convert_masked_carrier" in source
    assert "pto.vmi.vsel " not in source
    assert ("rounding" in cvt) == ("rounding" in attrs)
    assert ("saturate" in cvt) == ("saturate" in attrs)
    compile_review_pto(source, tmp_path)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    "src_dtype,dst_dtype", [(DataType.INT8, DataType.INT16), (DataType.UINT16, DataType.UINT32)]
)
def test_masked_convert_integer_unpack(src_dtype, dst_dtype, tmp_path):
    @pl.function(type=pl.FunctionType.AIV)
    def kernel():
        dst = pl.tile.create([64], dtype=dst_dtype, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            x = pl.reg.broadcast(1, dtype=src_dtype, lanes=8)
            keep = pl.reg.active_mask(5, lanes=8)
            y = pl.reg.convert(x, dtype=dst_dtype, mask=keep)
            _out = pl.reg.store(dst, value=y)

    with passes.PassContext([]):
        source = generate(passes.init_mem_ref()(ir.Program([kernel], "MaskedIntegerUnpack", SPAN)))
    assert 'pto.vmi.vor %x, %x, %keep {pmode = "zero"}' in source
    assert "pto.vmi.vcvt %convert_masked_carrier" in source
    assert "pto.vmi.vsel " not in source
    compile_review_pto(source, tmp_path)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("dtype", [DataType.INT8, DataType.INT16, DataType.INT32])
def test_review_signed_broadcast(dtype, tmp_path):
    ib = IRBuilder()
    with ib.function("broadcast", span=SPAN, type=ir.FunctionType.AIV) as f:
        dst = ib.let("dst", tile.create([128], dtype=dtype, target_memory=ir.MemorySpace.Vec))
        with ib.reg_scope(SPAN):
            x = ib.emit_reg(
                "x", "reg.broadcast", [ir.ConstInt(-1, dtype, SPAN)], {"lanes": 64, "dtype": dtype}, SPAN
            )
            ib.emit_reg_store("out", dst, x, span=SPAN)
    with passes.PassContext([]):
        source = generate(passes.init_mem_ref()(ir.Program([f.get_result()], "Review", SPAN)))
    compile_review_pto(source, tmp_path)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("dtype", [DataType.FP4E2M1X2, DataType.FP4E1M2X2])
@pytest.mark.parametrize("masked", [False, True])
def test_packed_fp4_decode(dtype, masked, tmp_path):
    ib = IRBuilder()
    with ib.function("packed_fp4_decode", span=SPAN, type=ir.FunctionType.AIV) as f:
        src = f.param("src", ir.TileType([64], dtype, memory_space=ir.MemorySpace.Vec), SPAN)
        dst = ib.let("dst", tile.create([128], dtype=DataType.BF16, target_memory=ir.MemorySpace.Vec))
        with ib.reg_scope(SPAN):
            raw = ib.emit_reg("raw", "reg.load", [src, integer(0)], {"lanes": 64}, SPAN)
            args = [raw]
            if masked:
                args.append(ib.emit_reg("keep", "reg.active_mask", [integer(33)], {"lanes": 64}, SPAN))
            decoded = ib.emit_reg("decoded", "reg.convert", args, {"dtype": DataType.BF16}, SPAN)
            ib.emit_reg_store("out", dst, decoded, span=SPAN)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([f.get_result()], "PackedDecode", SPAN))
        program = passes.allocate_memory_addr()(program)
    source = codegen.PTOCodegen().generate(program, emit_tile_addr=True, emit_source_loc=False)
    (cvt,) = [line for line in source.splitlines() if " = pto.vmi.vcvt " in line]
    assert ("!pto.vmi.mask<64xpred>" in cvt) == masked
    assert "pto.vmi.vor " not in source
    assert "pto.vmi.vsel " not in source
    compile_review_pto(source, tmp_path, level="level3")


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("kind", ["for", "if"])
@pytest.mark.parametrize("mask_carry", [False, True])
def test_review_register_control_flow_ssa(kind, mask_carry, tmp_path):
    ib = IRBuilder()
    with ib.function("control", span=SPAN, type=ir.FunctionType.AIV) as f:
        condition = f.param("condition", ir.ScalarType(DataType.BOOL), SPAN)
        dst = ib.let("dst", tile.create([128], dtype=DataType.FP32, target_memory=ir.MemorySpace.Vec))
        with ib.reg_scope(SPAN):
            if mask_carry:
                initial = ib.emit_reg("mask", "reg.full_mask", [], {"lanes": 64}, SPAN)
            else:
                initial = ib.emit_reg(
                    "x",
                    "reg.broadcast",
                    [ir.ConstFloat(1, DataType.FP32, SPAN)],
                    {"lanes": 64, "dtype": DataType.FP32},
                    SPAN,
                )
            op = "reg.mask_not" if mask_carry else "reg.add"
            if kind == "if":
                with ib.if_stmt(condition, SPAN) as branch:
                    branch.return_var("result", initial.type, SPAN)
                    value = ib.emit_reg(
                        "next", op, [initial] if mask_carry else [initial, initial], span=SPAN
                    )
                    ib.set_yield([value], SPAN)
                    branch.else_(SPAN)
                    ib.set_yield([initial], SPAN)
                result = branch.output(0)
            else:
                with ib.for_loop(
                    ib.var("i", ir.ScalarType(DataType.INDEX), SPAN), 0, 3, 1, span=SPAN
                ) as loop:
                    carry = loop.iter_arg("carry", initial, span=SPAN)
                    result = loop.return_var("result", span=SPAN)
                    value = ib.emit_reg("next", op, [carry] if mask_carry else [carry, carry], span=SPAN)
                    ib.set_yield([value], SPAN)
            # Consume the carried mask through select: arbitrary-mask stores
            # additionally require PTOAS to prove the UB pointer's alignment.
            if mask_carry:
                x = ib.emit_reg(
                    "x",
                    "reg.broadcast",
                    [ir.ConstFloat(1, DataType.FP32, SPAN)],
                    {"lanes": 64, "dtype": DataType.FP32},
                    SPAN,
                )
                result = ib.emit_reg("selected", "reg.select", [result, x, x], span=SPAN)
            ib.emit_reg_store("out", dst, result, span=SPAN)
    with passes.PassContext([]):
        initialized = passes.init_mem_ref()(ir.Program([f.get_result()], "Review", SPAN))
        allocated = passes.allocate_memory_addr()(initialized)
        source = codegen.PTOCodegen().generate(allocated, emit_source_loc=False)
    control = next(line for line in source.splitlines() if f"scf.{kind}" in line)
    expected = "!pto.vmi.mask<64xpred>" if mask_carry else "!pto.vmi.vreg<64xf32>"
    assert expected in control
    assert "scf.yield" in source
    # The consumer must use the control-flow result, not the initial value.
    result_ssa = control.strip().split(" = scf.", 1)[0]
    opcode = "pto.vmi.vsel" if mask_carry else "pto.vmi.vstore"
    consumer = next(line for line in source.splitlines() if opcode in line)
    assert f" {result_ssa}," in consumer
    compile_review_pto(source, tmp_path, level="level3")


@pytest.mark.ptoas_compile
def test_review_partial_valid_tile_parameter(tmp_path):
    ib = IRBuilder()
    with ib.function("partial", span=SPAN, type=ir.FunctionType.AIV) as f:
        src = f.param(
            "src",
            ir.TileType(
                [1, 128],
                DataType.FP32,
                tile_view=ir.TileView([1, 64], [128, 1], integer(0)),
                memory_space=ir.MemorySpace.Vec,
            ),
            SPAN,
        )
        dst = ib.let("dst", tile.create([128], dtype=DataType.FP32, target_memory=ir.MemorySpace.Vec))
        with ib.reg_scope(SPAN):
            x = ib.emit_reg("x", "reg.load", [src, integer(0)], {"lanes": 64}, SPAN)
            ib.emit_reg_store("out", dst, x, span=SPAN)
    with passes.PassContext([]):
        initialized = passes.init_mem_ref()(ir.Program([f.get_result()], "Review", SPAN))
        # Parameter handles require the level3 UB pointer ABI.
        allocated = passes.allocate_memory_addr()(initialized)
    source = codegen.PTOCodegen().generate(allocated, emit_source_loc=False)
    assert "pto.vmi.vload" in source
    compile_review_pto(source, tmp_path, level="level3")


@pytest.mark.ptoas_compile
def test_review_address_annotation_uses_actual_view_ssa_type(tmp_path):
    ib = IRBuilder()
    with ib.function("view_address", span=SPAN, type=ir.FunctionType.AIV) as f:
        base = ib.let("base", tile.full([2, 128], dtype=DataType.FP32, value=1.0))
        view = ib.let(
            "view",
            tile.slice(base, [1, 128], [0, 0]),
            type=ir.TileType(
                [1, 128],
                DataType.FP32,
                tile_view=ir.TileView([1, 128], [128, 1], integer(0)),
                memory_space=ir.MemorySpace.Vec,
            ),
        )
        dst = ib.let("dst", tile.create([128], dtype=DataType.FP32, target_memory=ir.MemorySpace.Vec))
        with ib.reg_scope(SPAN):
            x = ib.emit_reg("x", "reg.load", [view, integer(0)], {"lanes": 64}, SPAN)
            ib.emit_reg_store("out", dst, x, span=SPAN)
    with passes.PassContext([]):
        source = generate(passes.init_mem_ref()(ir.Program([f.get_result()], "Review", SPAN)))
    compile_review_pto(source, tmp_path)


@pytest.mark.ptoas_compile
def test_review_loop_returned_view_address(tmp_path):
    ib = IRBuilder()
    with ib.function("loop_view", span=SPAN, type=ir.FunctionType.AIV) as f:
        base = ib.let("base", tile.full([2, 128], dtype=DataType.FP32, value=1.0))
        view = ib.let(
            "view",
            tile.slice(base, [1, 128], [0, 0]),
            type=ir.TileType(
                [1, 128],
                DataType.FP32,
                tile_view=ir.TileView([1, 128], [128, 1], integer(0)),
                memory_space=ir.MemorySpace.Vec,
            ),
        )
        with ib.reg_scope(SPAN):
            x = ib.emit_reg("x", "reg.load", [view, integer(0)], {"lanes": 64}, SPAN)
            with ib.for_loop(ib.var("i", ir.ScalarType(DataType.INDEX), SPAN), 0, 3, 1, span=SPAN) as loop:
                carry = loop.iter_arg("carry", view, span=SPAN)
                result = loop.return_var("result", span=SPAN)
                updated = ib.emit_reg_store("updated", carry, x, span=SPAN)
                ib.set_yield([updated], SPAN)
            # The loop result has the slice type, while root fallback has [2,128].
            y = ib.emit_reg("y", "reg.load", [result, integer(0)], {"lanes": 64}, SPAN)
            ib.emit_reg_store("out", view, y, span=SPAN)
    with passes.PassContext([]):
        initialized = passes.init_mem_ref()(ir.Program([f.get_result()], "Review", SPAN))
        source = generate(initialized)
    compile_review_pto(source, tmp_path)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("addressed", [False, True])
@pytest.mark.parametrize("nested_loop", [False, True])
def test_review_branch_returned_view_address(tmp_path, addressed, nested_loop):
    ib = IRBuilder()
    with ib.function("branch_view", span=SPAN, type=ir.FunctionType.AIV) as f:
        condition = f.param("condition", ir.ScalarType(DataType.BOOL), SPAN)
        base = ib.let("base", tile.full([2, 128], dtype=DataType.FP32, value=1.0))
        view = ib.let(
            "view",
            tile.slice(base, [1, 128], [0, 0]),
            type=ir.TileType(
                [1, 128],
                DataType.FP32,
                tile_view=ir.TileView([1, 128], [128, 1], integer(0)),
                memory_space=ir.MemorySpace.Vec,
            ),
        )
        with ib.reg_scope(SPAN):
            x = ib.emit_reg("x", "reg.load", [view, integer(0)], {"lanes": 64}, SPAN)
            with ib.if_stmt(condition, SPAN) as branch:
                branch.return_var("result", view.type, SPAN)
                updated = ib.emit_reg_store("then_updated", view, x, span=SPAN)
                if nested_loop:
                    with ib.for_loop(
                        ib.var("i", ir.ScalarType(DataType.INDEX), SPAN), 0, 3, 1, span=SPAN
                    ) as loop:
                        carry = loop.iter_arg("carry", updated, span=SPAN)
                        updated = loop.return_var("loop_result", span=SPAN)
                        stored = ib.emit_reg_store("loop_updated", carry, x, span=SPAN)
                        ib.set_yield([stored], SPAN)
                ib.set_yield([updated], SPAN)
                branch.else_(SPAN)
                updated = ib.emit_reg_store("else_updated", view, x, span=SPAN)
                ib.set_yield([updated], SPAN)
            # Hoisting precedes if-result binding. Resolve the shared external
            # slice, not its differently shaped [2,128] allocation fallback.
            y = ib.emit_reg("y", "reg.load", [branch.output(0), integer(0)], {"lanes": 64}, SPAN)
            ib.emit_reg_store("out", view, y, span=SPAN)
    with passes.PassContext([]):
        initialized = passes.init_mem_ref()(ir.Program([f.get_result()], "Review", SPAN))
        if addressed:
            initialized = passes.allocate_memory_addr()(initialized)
        source = codegen.PTOCodegen().generate(initialized, emit_tile_addr=addressed, emit_source_loc=False)
    # Every store updates the shared external view; no phi-buffer copy belongs
    # inside the register scope, under either memory-planning mode.
    assert "pto.tmov" not in source.split("pto.vecscope {", 1)[1]
    compile_review_pto(source, tmp_path, level="level3" if addressed else "level2")


FAMILY_SPAN = ir.Span.unknown()
UNARY = ["abs", "neg", "relu", "exp", "log", "sqrt", "bitwise_not"]
BINARY = ["bitwise_and", "bitwise_or", "bitwise_xor", "shift_left", "shift_right"]
SCALAR = ["adds", "muls", "maximums", "minimums", "shift_lefts", "shift_rights"]
REDUCE = ["reduce_sum", "reduce_max", "reduce_min"]
OPS = UNARY + BINARY + SCALAR + REDUCE + ["compares", "gather_lanes"]
OPCODES = dict(
    zip(
        OPS,
        [
            "vabs",
            "vneg",
            "vrelu",
            "vexp",
            "vln",
            "vsqrt",
            "vnot",
            "vand",
            "vor",
            "vxor",
            "vshl",
            "vshr",
            "vadds",
            "vmuls",
            "vmaxs",
            "vmins",
            "vshls",
            "vshrs",
            "vcadd",
            "vcmax",
            "vcmin",
            "vcmps",
            "vselr",
        ],
        strict=True,
    )
)


def vector(dtype=DataType.FP32, lanes=64):
    return ir.Var("x", ir.RegType(lanes, dtype, ir.RegKind.VecReg), FAMILY_SPAN)


def mask(lanes=64):
    return ir.Var("m", ir.RegType(lanes, DataType.BOOL, ir.RegKind.MaskReg), FAMILY_SPAN)


def invoke(op, x, m, masked=True):
    fn = getattr(pl.reg, op)
    if op in UNARY:
        return fn(x, m if masked else None).unwrap()
    if op in BINARY:
        return fn(x, x, m if masked else None).unwrap()
    if op in SCALAR:
        return fn(x, 1, m).unwrap()
    if op in REDUCE:
        return fn(x, m, **({"reassoc": True} if op == "reduce_sum" else {})).unwrap()
    if op == "compares":
        return fn(x, 1, m, predicate="ge").unwrap()
    idx_dtype = {1: DataType.UINT8, 2: DataType.UINT16, 4: DataType.UINT32}[x.type.dtype.get_byte()]
    idx = pl.reg.index_gen(0, lanes=64, dtype=idx_dtype)
    return fn(x, idx).unwrap()


def kernel(op, dtype, masked):
    ib = IRBuilder()
    with ib.function("extended", type=ir.FunctionType.AIV, span=FAMILY_SPAN) as f:
        ty = ir.TileType(
            [1, 128],
            dtype,
            tile_view=ir.TileView([1, 128], [128, 1], ir.ConstInt(0, DataType.INDEX, FAMILY_SPAN)),
            memory_space=ir.MemorySpace.Vec,
        )
        src = ib.let("src", tile.full([1, 128], dtype=dtype, value=1), type=ty)
        dst = ib.let("dst", tile.full([1, 128], dtype=dtype, value=0), type=ty)
        with ib.reg_scope(FAMILY_SPAN):
            x = ib.emit_reg(
                "x",
                "reg.load",
                [src, ir.ConstInt(0, DataType.INDEX, FAMILY_SPAN)],
                {"lanes": 64},
                FAMILY_SPAN,
            )
            m = ib.emit_reg(
                "m",
                "reg.active_mask",
                [ir.ConstInt(32, DataType.INDEX, FAMILY_SPAN)],
                {"lanes": 64},
                FAMILY_SPAN,
            )
            if op == "gather_lanes":
                idx = ib.emit_reg(
                    "idx",
                    "reg.index_gen",
                    [ir.ConstInt(0, DataType.UINT32, FAMILY_SPAN)],
                    {"lanes": 64, "dtype": DataType.UINT32},
                    FAMILY_SPAN,
                )
                call = pl.reg.gather_lanes(x, idx).unwrap()
            else:
                call = invoke(op, x, m, masked)
            y = ib.let("y", call)
            if op == "compares":
                y = ib.emit_reg("selected", "reg.select", [y, x, x], span=FAMILY_SPAN)
            ib.emit_reg_store("out", dst, y, span=FAMILY_SPAN)
    with passes.PassContext([]):
        return passes.init_mem_ref()(ir.Program([f.get_result()], "Extended", FAMILY_SPAN))


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("masked", [False, True])
def test_basic_family_compiles(op, masked, tmp_path):
    dtype = (
        DataType.INT32
        if op in BINARY or op in ("bitwise_not", "shift_lefts", "shift_rights")
        else DataType.FP32
    )
    mlir = codegen.PTOCodegen().generate(
        kernel(op, dtype, masked), emit_tile_addr=False, emit_source_loc=False
    )
    assert f"pto.vmi.{OPCODES[op]} " in mlir
    if op in REDUCE:
        assert "-> !pto.vmi.vreg<1xf32>" in mlir
    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable")
    source = tmp_path / "extended.pto"
    source.write_text(mlir)
    result = subprocess.run(
        [compiler, str(source), "--pto-arch=a5", "--emit-vpto", "-o", str(tmp_path / "out.vpto")],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, f"{mlir}\n{result.stderr}"


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    "op, masked", [("abs", False), ("abs", True), ("adds", True), ("maximums", True), ("minimums", True)]
)
def test_bf16_elementwise_compiles(op, masked, tmp_path):
    source = codegen.PTOCodegen().generate(
        kernel(op, DataType.BF16, masked), emit_tile_addr=False, emit_source_loc=False
    )
    line = next(line for line in source.splitlines() if f"pto.vmi.{OPCODES[op]} " in line)
    assert "!pto.vmi.vreg<64xbf16>" in line
    if op in SCALAR:
        assert ", bf16," in line
    compile_review_pto(source, tmp_path)


@pytest.mark.parametrize(
    "op", ["adds", "muls", "maximums", "minimums", "compares", "shift_lefts", "shift_rights"]
)
@pytest.mark.parametrize("dtype", [DataType.INT32, DataType.UINT32])
@pytest.mark.ptoas_compile
def test_integer_scalar_compiles(op, dtype, tmp_path):
    mlir = codegen.PTOCodegen().generate(kernel(op, dtype, True), emit_tile_addr=False, emit_source_loc=False)
    source = tmp_path / "integer.pto"
    source.write_text(mlir)
    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable")
    result = subprocess.run(
        [compiler, str(source), "--pto-arch=a5", "--emit-vpto", "-o", str(tmp_path / "out.vpto")],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, f"{mlir}\n{result.stderr}"


@pytest.mark.parametrize(
    "op,dtype",
    [
        ("abs", DataType.UINT32),
        ("neg", DataType.BF16),
        ("relu", DataType.INT16),
        ("exp", DataType.INT32),
        ("log", DataType.INT32),
        ("sqrt", DataType.INT32),
        ("bitwise_not", DataType.BF16),
        ("shift_left", DataType.FP32),
        ("muls", DataType.INT8),
        ("reduce_sum", DataType.INT8),
        ("reduce_max", DataType.BF16),
        ("compares", DataType.INT64),
    ],
)
def test_unsupported_dtype_rejected(op, dtype):
    with pytest.raises((ValueError, TypeError), match="dtype|type|support"):
        invoke(op, vector(dtype), mask())


def test_float_sum_requires_explicit_reassociation():
    with pytest.raises(ValueError, match="reassoc"):
        pl.reg.reduce_sum(vector(), mask())


@pytest.mark.parametrize("op", UNARY + BINARY + SCALAR + REDUCE + ["compares"])
def test_mask_lane_mismatch_rejected(op):
    dtype = DataType.INT32 if "bitwise" in op or "shift" in op else DataType.FP32
    with pytest.raises(ValueError, match="[Mm]ask|lane"):
        invoke(op, vector(dtype), mask(32))


def test_scalar_ssa_is_not_implicitly_cast():
    with pytest.raises(ValueError, match="[Ss]calar|dtype"):
        pl.reg.adds(vector(), ir.Var("s", ir.ScalarType(DataType.INT32), FAMILY_SPAN), mask())


def test_scalar_shift_requires_i16_ssa():
    with pytest.raises(ValueError, match="[Ss]calar|i16|dtype"):
        pl.reg.shift_lefts(
            vector(DataType.INT32), ir.Var("s", ir.ScalarType(DataType.INT32), FAMILY_SPAN), mask()
        )


@pytest.mark.parametrize("lanes,dtype", [(8, DataType.UINT32), (64, DataType.UINT16)])
def test_gather_rejects_unsupported_lanes_or_index_width(lanes, dtype):
    with pytest.raises(ValueError, match="lane|width"):
        pl.reg.gather_lanes(vector(lanes=lanes), vector(dtype, lanes))


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
@pytest.mark.parametrize(
    "direction,policy",
    [
        ("load", policy)
        for policy in pl.CachePolicy
        if pl.CachePolicy.NORMAL_FIRST_VICTIM <= policy <= pl.CachePolicy.NOT_ALLOC_DROP
    ]
    + [("load", pl.CachePolicy.BYPASS)]
    + [
        ("store", policy)
        for policy in pl.CachePolicy
        if pl.CachePolicy.NORMAL_FIRST_VICTIM <= policy <= pl.CachePolicy.NOT_ALLOC_DROP
        and policy not in (pl.CachePolicy.NOT_ALLOC_KEEP, pl.CachePolicy.NOT_ALLOC_DROP)
    ],
)
@pytest.mark.ptoas_compile
def test_register_unit_native_verifier_rejects_a5_cache_modes(tmp_path, planner, direction, policy):
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is unavailable")

    load_cache = f", cache=pl.{type(policy).__name__}.{policy.name}" if direction == "load" else ""
    store_cache = f", cache=pl.CachePolicy.{policy.name}" if direction == "store" else ""
    program = pl.parse_program(f"""
@pl.program
class RegisterCache:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, src: pl.Tensor[[1, 128], pl.FP32],
               dst: pl.InOut[pl.Tensor[[1, 128], pl.FP32]]):
        tile_src: pl.Tile[
            [1, 128], pl.FP32, pl.Mem.Vec, pl.TileView(valid_shape=[1, 128], stride=[128, 1])
        ] = pl.load(
            src, [0, 0], [1, 128], target_memory=pl.Mem.Vec{load_cache})
        tile_dst: pl.Tile[
            [1, 128], pl.FP32, pl.Mem.Vec, pl.TileView(valid_shape=[1, 128], stride=[128, 1])
        ] = pl.load(
            dst, [0, 0], [1, 128], target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            value = pl.reg.load(tile_src, lanes=64)
            doubled = pl.reg.add(value, value)
            out = pl.reg.store(tile_dst, value=doubled)
        stored = pl.store(out, [0, 0], dst{store_cache})
""")
    with passes.PassContext([], memory_planner=planner):
        optimized = ir.PassManager(ir.OptimizationStrategy.Default).run_passes(program)
    source = codegen.PTOCodegen().generate(
        optimized, emit_tile_addr=planner != passes.MemoryPlanner.PTOAS, emit_source_loc=False
    )
    assert 'pto.backend = "vpto"' in source.partition("\n")[0]
    assert f"l2_hint = #pto.{direction}_l2_hint<" in source
    # Validation belongs to PTOAS, including standalone binary compilation.
    with pytest.raises(RuntimeError, match="l2_hint requires the EmitC backend"):
        pto_backend._compile_pto_module(source, "register_cache", str(tmp_path), planner)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("rounding", ["R", "A", "Z"])
@pytest.mark.parametrize("saturate", [False, True])
def test_fp32_to_fp8_register_conversion_preserves_compact_bytes(tmp_path, rounding, saturate):
    """Window publication needs 64 contiguous FP8 bytes after FP32 conversion."""
    ib = IRBuilder()
    with ib.function("fp8_publish", span=SPAN, type=ir.FunctionType.AIV) as f:
        src = ib.let("src", tile.full([64], dtype=DataType.FP32, value=1.0))
        dst = ib.let("dst", tile.create([64], dtype=DataType.UINT8, target_memory=ir.MemorySpace.Vec))
        with ib.reg_scope(SPAN):
            value = ib.emit_reg("value", "reg.load", [src, integer(0)], {"lanes": 64}, SPAN)
            fp8 = ib.emit_reg(
                "fp8",
                "reg.convert",
                [value],
                {"dtype": DataType.FP8E4M3FN, "rounding": rounding, "saturate": saturate},
                SPAN,
            )
            packed = ib.emit_reg("packed", "reg.interpret_cast", [fp8], {"dtype": DataType.UINT8}, SPAN)
            ib.emit_reg_store("written", dst, packed, span=SPAN)
    with passes.PassContext([]):
        source = generate(passes.init_mem_ref()(ir.Program([f.get_result()], "FP8Publish", SPAN)))
    assert "!pto.vmi.vreg<64xf8E4M3FN>" in source
    compile_review_pto(source, tmp_path)


def mx_quantize_kernel():
    """A V-side MX scaling scope: per-group amax, broadcast back, then divide."""

    @pl.function(type=pl.FunctionType.AIV)
    def quantize(
        src: pl.Tile[[64], pl.FP32, pl.MemorySpace.Vec],
        dst: pl.InOut[pl.Tile[[64], pl.FP32, pl.MemorySpace.Vec]],
    ):
        with pl.reg_scope():
            value = pl.reg.load(src, lanes=64)
            mask = pl.reg.full_mask(lanes=64)
            magnitude = pl.reg.abs(value, mask)
            amax = pl.reg.reduce_max(magnitude, mask, group_size=32)
            scale = pl.reg.group_broadcast(amax, lanes=64)
            scaled = pl.reg.div(value, scale, mask)
            _out = pl.reg.store(dst, value=scaled)

    return ir.Program([quantize], "MxQuantize", SPAN)


def test_mx_quantize_emits_typed_vmi():
    # The grouped maximum replaces a five-step rotate-and-max butterfly over
    # gather_lanes. The attribute PTOAS reads is the group COUNT, not the group
    # width, and the result carries one lane per group.
    with passes.PassContext([]):
        lowered = passes.flatten_tile_nd_to_2d()(mx_quantize_kernel())
        lowered = passes.init_mem_ref()(lowered)
    mlir = codegen.PTOCodegen().generate(lowered, emit_source_loc=False)
    assert "{group = 2} : !pto.vmi.vreg<64xf32>" in mlir
    assert "-> !pto.vmi.vreg<2xf32>" in mlir
    assert "pto.vmi.group_broadcast %amax {num_groups = 2}" in mlir


def test_grouped_sum_combines_group_and_reassoc_attributes():
    # Both attributes land on the same reduction; neither may overwrite the
    # other, and the floating sum still requires reassoc.
    @pl.function(type=pl.FunctionType.AIV)
    def grouped_sum(
        src: pl.Tile[[64], pl.FP32, pl.MemorySpace.Vec],
        dst: pl.InOut[pl.Tile[[64], pl.FP32, pl.MemorySpace.Vec]],
    ):
        with pl.reg_scope():
            x = pl.reg.load(src, lanes=64)
            mask = pl.reg.full_mask(lanes=64)
            totals = pl.reg.reduce_sum(x, mask, reassoc=True, group_size=8)
            spread = pl.reg.group_broadcast(totals, lanes=64)
            _out = pl.reg.store(dst, value=spread)

    with passes.PassContext([]):
        lowered = passes.flatten_tile_nd_to_2d()(ir.Program([grouped_sum], "GroupedSum", SPAN))
        lowered = passes.init_mem_ref()(lowered)
    mlir = codegen.PTOCodegen().generate(lowered, emit_source_loc=False)
    assert "pto.vmi.vcadd %x, %mask {group = 8, reassoc}" in mlir


@pytest.mark.ptoas_compile
def test_mx_quantize_compiles_with_vpto(tmp_path):
    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable")
    with passes.PassContext([]):
        lowered = passes.flatten_tile_nd_to_2d()(mx_quantize_kernel())
        lowered = passes.init_mem_ref()(lowered)
        lowered = passes.allocate_memory_addr()(lowered)
    source = tmp_path / "mx_quantize.pto"
    source.write_text(codegen.PTOCodegen().generate(lowered, emit_source_loc=False))
    output = tmp_path / "mx_quantize.vpto"
    result = subprocess.run(
        [compiler, str(source), "--pto-arch=a5", "--pto-level=level3", "--emit-vpto", "-o", str(output)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "pto.vecscope" in output.read_text()


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("lanes", [128, 256])
@pytest.mark.parametrize("active", [None, 0, 37, "full"])
def test_bf16_block_stride_lowers_to_vsstb(lanes, active, tmp_path):
    ib = IRBuilder()
    with ib.function("strided_store", span=SPAN, type=ir.FunctionType.AIV) as f:
        src = f.param("src", ir.TileType([lanes], DataType.BF16, memory_space=ir.MemorySpace.Vec), SPAN)
        dst = f.param("dst", ir.TileType([4096], DataType.BF16, memory_space=ir.MemorySpace.Vec), SPAN)
        with ib.reg_scope(SPAN):
            value = ib.emit_reg("value", "reg.load", [src, integer(0)], {"lanes": lanes}, SPAN)
            mask = None
            if active == "full":
                mask = ib.emit_reg("mask", "reg.full_mask", [], {"lanes": lanes}, SPAN)
            elif active is not None:
                mask = ib.emit_reg("mask", "reg.active_mask", [integer(active)], {"lanes": lanes}, SPAN)
            ib.emit_reg_store("out", dst, value, offset=16, mask=mask, span=SPAN, block_stride=16)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([f.get_result()], "StridedStore", SPAN))
        program = passes.allocate_memory_addr()(program)
    # Caller-owned UB Tile parameters use PyPTO address planning, matching the
    # level3 assembler invocation below; generate() selects PTOAS planning.
    source = codegen.PTOCodegen().generate(program, emit_tile_addr=True, emit_source_loc=False)
    store = next(line for line in source.splitlines() if "pto.vmi.vstore " in line)
    operands, types = store.split(" : ")
    assert "reg_block_stride" in operands
    assert types == f"!pto.vmi.vreg<{lanes}xbf16>, !pto.ptr<bf16, ub>, index, !pto.vmi.mask<{lanes}xpred>"
    mask_ssa = operands.rsplit(", ", 1)[1]
    if active is None or active == "full":
        # Omitting the DSL mask writes every logical lane, including in later blocks.
        assert f'{mask_ssa} = pto.vmi.pset "PAT_ALL" : !pto.vmi.mask<{lanes}xpred>' in source
    else:
        assert f"{mask_ssa} = pto.vmi.create_mask " in source
    assert "arith.constant 16 : i16" in source
    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable")
    path = tmp_path / "strided.pto"
    path.write_text(source)
    output = tmp_path / "strided.vpto"
    result = subprocess.run(
        [compiler, str(path), "--pto-arch=a5", "--pto-level=level3", "--emit-vpto", "-o", str(output)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    lowered = output.read_text()
    assert lowered.count("pto.vsstb ") == lanes // 128


def squeeze_store_program(dtype="UINT32", lanes=64, trips=4, *, partial_load=False):
    extra = "\n            _partial = pl.reg.load(src, lanes=8)" if partial_load else ""
    function = pl.parse(f"""
@pl.function(type=pl.FunctionType.AIV)
def squeeze_chunks():
    src = pl.tile.full([{lanes * 4}], pl.{dtype}, 17)
    dst = pl.tile.full([{lanes * 4 + 64}], pl.{dtype}, 123)
    with pl.reg_scope():
        init_ureg = pl.reg.squeeze_store_init(dst, offset=7)
        for i, (curr_ureg,) in pl.range(0, {trips}, init_values=(init_ureg,)):
            value = pl.reg.load(src, offset=i * {lanes}, lanes={lanes}){extra}
            lane = pl.reg.index_gen(0, lanes={lanes}, dtype=pl.{dtype})
            delta = pl.reg.sub(value, lane)
            added = pl.reg.add(value, delta)
            seed = pl.reg.full_mask(lanes={lanes})
            keep = pl.reg.compares(added, 9, seed, predicate="gt")
            next_ureg = pl.reg.squeeze_store_step(curr_ureg, dst, added, keep)
            curr_ureg = pl.yield_(next_ureg)
        _written = pl.reg.squeeze_store_flush(curr_ureg, dst)
""")
    assert isinstance(function, ir.Function)
    program = ir.Program([function], "SqueezeChunks", SPAN)
    with passes.PassContext([]):
        program = passes.convert_to_ssa()(program)
        return passes.init_mem_ref()(program)


@pytest.mark.parametrize("dtype,lanes", [("UINT16", 128), ("UINT32", 64)])
@pytest.mark.parametrize("trips", [0, 1, 4])
def test_squeeze_store_carries_vmi_pointer(dtype, lanes, trips):
    source = generate(squeeze_store_program(dtype, lanes, trips))
    pointer = f"!pto.ptr<ui{dtype[4:]}, ub>"
    assert f"-> ({pointer})" in source
    assert "iter_args(%curr_ureg = %squeeze_base" in source
    assert source.count("pto.vmi.compress_store ") == 1
    step = next(line for line in source.splitlines() if "pto.vmi.compress_store " in line)
    added = next(line.split(" = ")[0].strip() for line in source.splitlines() if "pto.vmi.vadd " in line)
    assert f"pto.vmi.compress_store {added}, %curr_ureg[" in step and step.endswith(f", {pointer}")
    assert "pto.vmi.vsub " in source and "pto.vmi.vadd " in source and "pto.vmi.vcmps " in source
    assert source.count("pto.vmi.vload ") == 1 and "pto.vmi.vstore " not in source
    assert source.index("scf.for") < source.index(step) < source.index("scf.yield %next_ureg")
    assert "!pto.align" not in source and "pto.vstar" not in source


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("dtype,lanes", [("UINT16", 128), ("UINT32", 64)])
def test_squeeze_store_fused_by_ptoas(dtype, lanes, tmp_path):
    lowered = compile_review_pto(generate(squeeze_store_program(dtype, lanes)), tmp_path).read_text()
    assert lowered.count('pto.sprclr "AR"') == 1
    assert lowered.count("pto.init_align") == lowered.count("pto.vstar") == 1
    assert lowered.count("pto.vsqz") == lowered.count("pto.vstur") == 1
    # Tile initialization can introduce other loops before the stream. A
    # single static SPRCLR inside the append loop would reset AR on every trip.
    loop = lowered.index("scf.for", lowered.index("pto.init_align"))
    assert lowered.index('pto.sprclr "AR"') < loop
    stream = lowered[loop:]
    assert stream.index("pto.vsqz") < stream.index("pto.vstur")
    assert stream.index("pto.vstur") < stream.index("scf.yield") < stream.index("pto.vstar")
    assert '"POST_UPDATE"' in lowered


def mixed_stream_source(operation, active, *, barrier=False):
    offset = 65 if operation == "unaligned_load" else 64
    store = "_stored = pl.reg.store(scratch, 1, first)" if operation == "unaligned_store" else ""
    split = "even, _odd = pl.reg.dintlv(second, second)" if operation == "tuple_squeeze" else ""
    value = "even" if split else "second"
    squeeze = f"packed = pl.reg.squeeze({value}, seven)" if operation.endswith("squeeze") else ""
    function = pl.parse(f"""
@pl.function(type=pl.FunctionType.AIV)
def mixed_stream(count: pl.Scalar[pl.INDEX]):
    src = pl.tile.full([192], pl.UINT32, 17)
    dst = pl.tile.full([192], pl.UINT32, 123)
    scratch = pl.tile.create([128], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    status = pl.tile.create([8], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        initial = pl.reg.squeeze_store_init(dst, offset=7)
        first = pl.reg.load(src, lanes=64)
        keep = pl.reg.active_mask({active}, lanes=64)
        current = pl.reg.squeeze_store_step(initial, dst, first, keep)
        {'pl.reg.mem_bar("VST_VLD")' if barrier else ""}
        {store}
        second = pl.reg.load(src, offset={offset}, lanes=64)
        {split}
        seven = pl.reg.active_mask(7, lanes=64)
        {squeeze}
        three = pl.reg.active_mask(3, lanes=64)
        final = pl.reg.squeeze_store_step(current, dst, {"packed" if squeeze else "second"}, three)
        written = pl.reg.squeeze_store_flush(final, dst)
        _bytes = pl.reg.squeeze_store_status(written, status)
""")
    assert isinstance(function, ir.Function)
    with passes.PassContext([]):
        program = passes.convert_to_ssa()(ir.Program([function], "MixedStream", SPAN))
        program = passes.outline_reg_scopes()(program)
        program = passes.init_mem_ref()(program)
    return codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False).helpers[0].source


@pytest.mark.parametrize("operation", ["squeeze", "unaligned_load", "unaligned_store"])
def test_squeeze_store_rejects_interference_after_barrier(operation):
    with pytest.raises(ValueError, match="reg.mem_bar prevents reordering"):
        mixed_stream_source(operation, "4", barrier=True)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("active", ["4", "count"], ids=["static", "dynamic"])
@pytest.mark.parametrize(
    "operation", ["squeeze", "tuple_squeeze", "unaligned_load", "unaligned_store", "aligned_after_barrier"]
)
def test_squeeze_store_with_intervening_register_ops(operation, active, tmp_path):
    barrier = operation == "aligned_after_barrier"
    source = mixed_stream_source(operation, active, barrier=barrier)
    assert "pto.assume_divisible " in source
    if barrier:
        assert (
            source.index("pto.vmi.compress_store ")
            < source.index('pto.mem_bar "VST_VLD"')
            < source.rindex("pto.vmi.vload ")
        )
    if operation.endswith("squeeze"):
        assert source.index("pto.vmi.compress ") < source.index("pto.vmi.compress_store ")
    lowered = compile_review_pto(source, tmp_path).read_text()
    if operation == "unaligned_load":
        assert "pto.vldus " in lowered
    if operation == "unaligned_store":
        assert "pto.vstus " in lowered
    assert lowered.count("pto.vstur ") == 2
    assert lowered.count('pto.sprclr "AR"') == lowered.count("pto.vstar ") == 1
    assert (
        lowered.index('pto.sprclr "AR"')
        < lowered.index("pto.vstur ")
        < lowered.rindex("pto.vstur ")
        < lowered.index("pto.vstar ")
        < lowered.index('pto.sprsts "AR"')
    )
    if active == "count":
        compile_review_pto(source, tmp_path, emit=LLVM_IR_FLAG)


@pytest.mark.ptoas_compile
def test_uint16_comparisons_feed_squeeze_store(tmp_path):
    function = pl.parse("""
@pl.function(type=pl.FunctionType.AIV)
def select_positions():
    src = pl.tile.full([128], pl.UINT16, 32768)
    dst = pl.tile.full([128], pl.UINT16, 65535)
    with pl.reg_scope():
        keys = pl.reg.load(src, lanes=128)
        cutoff = pl.reg.broadcast(32767, lanes=128, dtype=pl.UINT16)
        seed = pl.reg.full_mask(lanes=128)
        above_cutoff = pl.reg.compare(keys, cutoff, seed, predicate="gt")
        keep = pl.reg.compares(keys, 127, above_cutoff, predicate="gt")
        indices = pl.reg.index_gen(0, lanes=128, dtype=pl.UINT16)
        state = pl.reg.squeeze_store_init(dst)
        packed = pl.reg.squeeze_store_step(state, dst, indices, keep)
        _written = pl.reg.squeeze_store_flush(packed, dst)
""")
    assert isinstance(function, ir.Function)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([function], "SelectPositions", SPAN))
    source = generate(program)
    assert "pto.vmi.vcmp " in source and "pto.vmi.vcmps " in source
    assert "pto.vmi.vci " in source and "pto.vmi.compress_store %indices," in source
    assert "!pto.vmi.mask<128xpred>" in source
    assert source.count("pto.vmi.vload ") == 1 and "pto.vmi.vstore " not in source
    compile_review_pto(source, tmp_path)


@pytest.mark.ptoas_compile
def test_scalar_select_in_squeeze_store(tmp_path):
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(s: pl.Scalar[pl.UINT16]):
        dst = pl.tile.full([128], dtype=pl.UINT16, value=0)
        with pl.reg_scope():
            v = pl.reg.load(dst, lanes=128)
            m = pl.reg.active_mask(65, lanes=128)
            x = pl.select(m, s, v)
            y = pl.select(m, x, 1)
            state = pl.reg.squeeze_store_init(dst)
            state = pl.reg.squeeze_store_step(state, dst, y, m)
            _written = pl.reg.squeeze_store_flush(state, dst)

    with passes.PassContext([]):
        program = ir.Program([kernel], "SelectSqueeze", SPAN)
        program = passes.convert_to_ssa()(passes.outline_reg_scopes()(program))
        program = passes.init_mem_ref()(passes.flatten_call_expr()(program))
    source = codegen.PTOCodegen().generate_bundle(program).helpers[0].source
    assert source.count("pto.vmi.vsel ") == 2 and source.count("pto.vmi.vbrc ") == 2
    compile_review_pto(source, tmp_path)


@pytest.mark.ptoas_compile
def test_squeeze_store_allows_partial_load_and_resets_pointer_type(tmp_path):
    emitter = codegen.PTOCodegen()
    source = emitter.generate(squeeze_store_program(partial_load=True), emit_tile_addr=False)
    assert source.count("index -> !pto.vmi.vreg<8xui32>") == 1
    assert "!pto.vmi.vreg<32xui32>" not in source
    assert "-> (!pto.ptr<ui32, ub>)" in source
    compile_review_pto(source, tmp_path)
    source = emitter.generate(squeeze_store_program("UINT16", 128), emit_tile_addr=False)
    assert "-> (!pto.ptr<ui16, ub>)" in source


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("nested", [False, True])
def test_squeeze_store_with_register_carry(tmp_path, nested):
    update = "next_value = pl.reg.load(src, offset=(i + 1) * 64, lanes=64)"
    if nested:
        update = """for j, (_cached,) in pl.range(0, rows, init_values=(value,)):
                loaded = pl.reg.load(src, offset=(i + 1) * 64, lanes=64)
                next_value = pl.yield_(loaded)"""
    function = pl.parse(f"""
@pl.function(type=pl.FunctionType.AIV)
def squeeze_carried_value(rows: pl.Scalar[pl.INDEX]):
    src = pl.tile.full([256], pl.UINT32, 17)
    dst = pl.tile.full([320], pl.UINT32, 123)
    with pl.reg_scope():
        first = pl.reg.load(src, lanes=64)
        keep = pl.reg.active_mask(9, lanes=64)
        initial = pl.reg.squeeze_store_init(dst, offset=7)
        for i, (current, value) in pl.range(0, rows, init_values=(initial, first)):
            updated = pl.reg.squeeze_store_step(current, dst, value, keep)
            {update}
            final, _last = pl.yield_(updated, next_value)
        _written = pl.reg.squeeze_store_flush(final, dst)
""")
    assert isinstance(function, ir.Function)
    with passes.PassContext([]):
        program = passes.convert_to_ssa()(ir.Program([function], "SqueezeCarriedValue", SPAN))
        program = passes.init_mem_ref()(program)
        program = passes.allocate_memory_addr()(program)
    source = codegen.PTOCodegen().generate(program, emit_tile_addr=True, emit_source_loc=False)
    assert "iter_args(%current = " in source
    assert ", %value = " in source
    assert source.count("scf.for") == (2 if nested else 1)
    lowered = compile_review_pto(source, tmp_path, level="level3").read_text()
    stream = lowered.split("pto.init_align", 1)[1]
    body, after = stream.split("scf.yield", 1)
    assert body.index("scf.for") < body.index("pto.vsqz") < body.index("pto.vstur")
    assert "pto.vstar" in after


@pytest.mark.parametrize("source_row", [0, 1])
def test_squeeze_store_gather_checks_outlined_destination_window(source_row):
    # Outlining gives the view and destination distinct formal parameters.
    # Binding the caller's captures reveals which 512-byte windows overlap.
    function = pl.parse(f"""
@pl.function(type=pl.FunctionType.AIV)
def pending_view():
    pool = pl.tile.full([2, 128], pl.UINT32, 7)
    dst = pl.tile.slice(pool, [1, 128], [0, 0])
    row = pl.tile.slice(pool, [1, 128], [{source_row}, 0])
    view = pl.tile.reshape(row, [128])
    with pl.reg_scope():
        indices = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        one = pl.reg.active_mask(1, lanes=64)
        state = pl.reg.squeeze_store_init(dst)
        state = pl.reg.squeeze_store_step(state, dst, indices, one)
        pending = pl.reg.gather(view, indices, one)
        state = pl.reg.squeeze_store_step(state, dst, pending, one)
        written = pl.reg.squeeze_store_flush(state, dst)
""")
    assert isinstance(function, ir.Function)
    with passes.PassContext([]):
        program = passes.convert_to_ssa()(ir.Program([function], "PendingView", SPAN))
        program = passes.outline_reg_scopes()(program)
        if source_row == 0:
            with pytest.raises(ValueError, match="Flush the squeeze stream before accessing its destination"):
                passes.init_mem_ref()(program)
            return
        program = passes.init_mem_ref()(program)
    source = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False).helpers[0].source
    assert source.count("pto.vmi.compress_store ") == 2
    assert (
        source.index("pto.vmi.compress_store ")
        < source.index("pto.vmi.vgather ")
        < source.rindex("pto.vmi.compress_store ")
    )


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("dtype,offset_dtype,lanes", [("FP32", "UINT32", 64), ("UINT8", "UINT16", 128)])
def test_squeeze_gather_adds_view_and_dynamic_base_once(dtype, offset_dtype, lanes, tmp_path):
    function = pl.parse(f"""
@pl.function(type=pl.FunctionType.AIV)
def gather_stream(src: pl.Tile[[256], pl.{dtype}, pl.Mem.Vec, pl.TileView(start_offset=32)],
                  dst: pl.Tile[[{lanes}], pl.{offset_dtype}, pl.Mem.Vec],
                  base: pl.Scalar[pl.INDEX]):
    with pl.reg_scope():
        lane = pl.reg.index_gen(0, lanes={lanes}, dtype=pl.{offset_dtype})
        keep = pl.reg.active_mask(17, lanes={lanes})
        state = pl.reg.squeeze_store_init(dst)
        values = pl.reg.gather(src, lane, keep, base_offset=base)
        bits = pl.reg.interpret_cast(values, dtype=pl.{offset_dtype})
        state = pl.reg.squeeze_store_step(state, dst, bits, keep)
        written = pl.reg.squeeze_store_flush(state, dst)
""")
    assert isinstance(function, ir.Function)
    with passes.PassContext([]):
        program = passes.convert_to_ssa()(ir.Program([function], "GatherStream", SPAN))
        program = passes.init_mem_ref()(program)
        program = passes.allocate_memory_addr()(program)
    source = codegen.PTOCodegen().generate(program, emit_source_loc=False)
    assert source.count("%reg_indexed_base = pto.addptr ") == 1 and "arith.constant 32 : index" in source
    assert "%reg_indexed_offset_base = pto.addptr %reg_indexed_base, %arg2" in source
    assert "pto.vmi.vgather %reg_indexed_offset_base," in source
    assert "pto.vmi.vadds" not in source
    compile_review_pto(source, tmp_path, level="level3")


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("dtype,lanes", [("UINT16", 128), ("UINT32", 64)])
def test_squeeze_store_offset_adds_view_origin_once(dtype, lanes, tmp_path):
    # The explicit 2D stride is dense. Its view origin and init offset are
    # element counts; step/flush keep the private cursor established at init.
    function = pl.parse(f"""
@pl.function(type=pl.FunctionType.AIV)
def view_origin(src: pl.Tile[[{lanes}], pl.{dtype}, pl.Mem.Vec],
                dst: pl.Tile[[2, {lanes}], pl.{dtype}, pl.Mem.Vec,
                    pl.TileView(stride=[{lanes}, 1], start_offset=32)],
                status: pl.Tile[[8], pl.UINT32, pl.Mem.Vec, pl.TileView(start_offset=3)]):
    with pl.reg_scope():
        initial = pl.reg.squeeze_store_init(dst, offset=7)
        value = pl.reg.load(src, lanes={lanes})
        keep = pl.reg.active_mask(3, lanes={lanes})
        updated = pl.reg.squeeze_store_step(initial, dst, value, keep)
        written = pl.reg.squeeze_store_flush(updated, dst)
        stored = pl.reg.squeeze_store_status(written, status)
        _count = pl.tile.read(stored, [0])
""")
    assert isinstance(function, ir.Function)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([function], "StreamViewOrigin", SPAN))
        program = passes.allocate_memory_addr()(program)
    source = codegen.PTOCodegen().generate(program, emit_source_loc=False)
    assert source.count("%squeeze_view_offset = arith.addi") == 1
    assert "arith.constant 32 : index" in source
    assert "arith.constant 7 : index" in source
    three = next(
        line.split(" = ")[0].strip() for line in source.splitlines() if "arith.constant 3 : index" in line
    )
    origin = next(
        line.split(" = ")[0].strip()
        for line in source.splitlines()
        if "arith.addi" in line and f", {three} : index" in line
    )
    status_ptr = next(
        line.split(" = ")[0].strip()
        for line in source.splitlines()
        if "pto.addptr" in line and f", {origin} :" in line
    )
    assert f"pto.load {status_ptr}[" in source
    assert f'pto.sprsts "AR", {status_ptr}[' in source
    store = next(line for line in source.splitlines() if "pto.vmi.compress_store " in line)
    assert "%squeeze_base[" in store
    compile_review_pto(source, tmp_path, level="level3")


@pytest.mark.ptoas_compile
def test_reg_copy_and_descending_in_squeeze_store_scope(tmp_path):
    function = pl.parse("""
@pl.function(type=pl.FunctionType.AIV)
def kernel(src: pl.Tile[[64], pl.FP32, pl.Mem.Vec], dst: pl.Tile[[128], pl.UINT32, pl.Mem.Vec]):
    with pl.reg_scope():
        initial = pl.reg.squeeze_store_init(dst)
        values = pl.reg.load(src, lanes=64)
        full = pl.reg.full_mask(lanes=64)
        first = pl.reg.active_mask(16, lanes=64)
        keep = pl.reg.copy_mask(full, first)
        inverted = pl.reg.bitwise_not(values, keep)
        ramp = pl.reg.index_gen(10.0, lanes=64, dtype=pl.FP32, order="descending")
        merged = pl.reg.copy(ramp, inverted, keep)
        bits = pl.reg.interpret_cast(merged, dtype=pl.UINT32)
        updated = pl.reg.squeeze_store_step(initial, dst, bits, keep)
        written = pl.reg.squeeze_store_flush(updated, dst)
""")
    assert isinstance(function, ir.Function)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([function], "SqueezeStoreRegCopy", SPAN))
        program = passes.allocate_memory_addr()(program)
    source = codegen.PTOCodegen().generate(program, emit_source_loc=False)
    for opcode in ("pto.vmi.vand ", "pto.vmi.vnot ", 'order = "DESC"', "pto.vmi.vsel "):
        assert opcode in source
    compile_review_pto(source, tmp_path, level="level3")


@pytest.mark.ptoas_compile
def test_descending_byte_indices_in_squeeze_store_scope(tmp_path):
    function = pl.parse("""
@pl.function(type=pl.FunctionType.AIV)
def kernel(dst: pl.Tile[[128], pl.UINT32, pl.Mem.Vec]):
    with pl.reg_scope():
        initial = pl.reg.squeeze_store_init(dst)
        ramp = pl.reg.index_gen(255, lanes=256, dtype=pl.UINT8, order="descending")
        bits = pl.reg.interpret_cast(ramp, dtype=pl.UINT32)
        keep = pl.reg.full_mask(lanes=64)
        updated = pl.reg.squeeze_store_step(initial, dst, bits, keep)
        written = pl.reg.squeeze_store_flush(updated, dst)
""")
    assert isinstance(function, ir.Function)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([function], "SqueezeStoreByteIndices", SPAN))
        program = passes.allocate_memory_addr()(program)
    source = codegen.PTOCodegen().generate(program, emit_source_loc=False)
    assert 'order = "DESC"' in source and "!pto.vmi.vreg<256xui8>" in source
    compile_review_pto(source, tmp_path, level="level3")


@pytest.mark.parametrize("trips", [0, 1, 4])
def test_squeeze_stream_state_serialization_and_simplify_preserve_effects(trips):
    program = squeeze_store_program(trips=trips)
    restored = ir.deserialize(ir.serialize(program))
    assert isinstance(restored, ir.Program)
    ir.assert_structural_equal(program, restored)
    assert ir.structural_hash(program) == ir.structural_hash(restored)
    with passes.PassContext([]):
        simplified = passes.simplify()(restored)
    source = generate(simplified)
    assert source.count("pto.vmi.compress_store ") == (0 if trips == 0 else 1)
    assert source.count('pto.sprclr "AR"') == (1 if trips == 0 else 0)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("auto_sync", [True, False])
def test_squeeze_store_status_read_in_same_vf(auto_sync, tmp_path):
    before = "" if auto_sync else 'pl.reg.mem_bar("VST_VLD")'
    after = "" if auto_sync else 'pl.reg.mem_bar("VST_LD")'
    function = pl.parse(f"""
@pl.function(type=pl.FunctionType.AIV)
def read_status():
    dst = pl.tile.create([128], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    status = pl.tile.create([8], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    out = pl.tile.create([128], dtype=pl.INT16, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync={auto_sync}):
        initial = pl.reg.squeeze_store_init(dst)
        x = pl.reg.broadcast(1, lanes=128, dtype=pl.UINT16)
        keep = pl.reg.active_mask(17, lanes=128)
        updated = pl.reg.squeeze_store_step(initial, dst, x, keep)
        packed = pl.reg.squeeze_store_flush(updated, dst)
        {before}
        written = pl.reg.squeeze_store_status(packed, status)
        {after}
        count = pl.cast(pl.tile.read(written, [0]), pl.INT16)
        value = pl.reg.broadcast(count, lanes=128, dtype=pl.INT16)
        _stored = pl.reg.store(out, 0, value)
""")
    assert isinstance(function, ir.Function)
    with passes.PassContext([]):
        program = passes.convert_to_ssa()(ir.Program([function], "ReadStatus", SPAN))
        program = passes.outline_reg_scopes()(program)
        program = passes.flatten_call_expr()(program)
        program = passes.init_mem_ref()(program)
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    (helper,) = bundle.helpers
    source = helper.source
    assert "pto.tgetval" not in source
    assert (
        source.index("pto.vmi.compress_store ") < source.index('pto.sprsts "AR"') < source.index("pto.load ")
    )
    assert "index -> ui32" in source
    flags = (f"--enable-vecscope-mem-bar={str(auto_sync).lower()}",)
    lowered = compile_review_pto(source, tmp_path, extra_flags=flags).read_text()
    store = lowered.index('pto.sprsts "AR"')
    assert lowered.index("pto.vstar ") < store
    assert store < lowered.index('pto.mem_bar "VST_LD"', store) < lowered.index("pto.load ", store)


def test_squeeze_store_status_read_in_same_vf_requires_first_word():
    function = pl.parse("""
@pl.function(type=pl.FunctionType.AIV)
def read_unwritten_word():
    dst = pl.tile.create([128], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    status = pl.tile.create([8], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        initial = pl.reg.squeeze_store_init(dst)
        packed = pl.reg.squeeze_store_flush(initial, dst)
        written = pl.reg.squeeze_store_status(packed, status)
        _count = pl.tile.read(written, [1])
""")
    assert isinstance(function, ir.Function)
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([function], "InvalidStatusRead", SPAN))
    with pytest.raises(ValueError, match="first word"):
        generate(program)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("dtype,lanes", [("UINT16", 128), ("UINT32", 64)])
@pytest.mark.parametrize("auto_sync", [True, False])
def test_squeeze_store_reopen_preserves_outlined_caller_storage(dtype, lanes, auto_sync, tmp_path):
    # Early outlining leaves formal Tiles unbound. The first flush alias must
    # recover caller storage before a second independent sequence uses it.
    scope = "pl.reg_scope()" if auto_sync else "pl.reg_scope(auto_sync=False)"
    before = "" if auto_sync else 'pl.reg.mem_bar("VST_VLD")'
    after = "" if auto_sync else 'pl.reg.mem_bar("VST_LD")'
    function = pl.parse(f"""
@pl.function(type=pl.FunctionType.AIV)
def reopen_stream():
    src = pl.tile.full([{2 * lanes}], pl.{dtype}, 17)
    dst = pl.tile.full([{4 * lanes}], pl.{dtype}, 123)
    status = pl.tile.full([8], pl.UINT32, 42)
    with {scope}:
        initial = pl.reg.squeeze_store_init(dst, offset=7)
        for i, (current,) in pl.range(0, 2, init_values=(initial,)):
            value = pl.reg.load(src, offset=i * {lanes}, lanes={lanes})
            keep = pl.reg.active_mask(3, lanes={lanes})
            updated = pl.reg.squeeze_store_step(current, dst, value, keep)
            current = pl.yield_(updated)
        written = pl.reg.squeeze_store_flush(current, dst)
        {before}
        first_status = pl.reg.squeeze_store_status(written, status)
        {after}
        last = pl.reg.load(src, offset={lanes}, lanes={lanes})
        second = pl.reg.squeeze_store_init(written, offset={3 * lanes})
        keep_last = pl.reg.active_mask(3, lanes={lanes})
        second = pl.reg.squeeze_store_step(second, written, last, keep_last)
        final = pl.reg.squeeze_store_flush(second, written)
        {before}
        _second_status = pl.reg.squeeze_store_status(final, first_status)
        {after}
""")
    assert isinstance(function, ir.Function)
    with passes.PassContext([]):
        program = passes.convert_to_ssa()(ir.Program([function], "ReopenStream", SPAN))
        program = passes.outline_reg_scopes()(program)
        program = passes.init_mem_ref()(program)
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    assert len(bundle.helpers) == 1
    source = bundle.helpers[0].source
    policy = str(auto_sync).lower()
    assert f"// pypto.reg_auto_sync: {policy}" in source
    parts = source.split("pto.vmi.compress_store ")[1:]
    assert len(parts) == 2
    for tail in parts:
        assert tail.count('pto.sprsts "AR"') == 1
        if auto_sync:
            assert "pto.mem_bar" not in tail
        else:
            assert tail.count("pto.mem_bar") == 2
            assert (
                tail.index('pto.mem_bar "VST_VLD"')
                < tail.index('pto.sprsts "AR"')
                < tail.index('pto.mem_bar "VST_LD"')
            )
    lowered = compile_review_pto(
        source, tmp_path, extra_flags=(f"--enable-vecscope-mem-bar={policy}",)
    ).read_text()
    assert lowered.count("pto.init_align") == lowered.count("pto.vstar") == 2
    # Preserve the first stream's cumulative byte count until it is read.
    # The second stream starts from an independent counter.
    clear = 'pto.sprclr "AR"'
    assert lowered.count(clear) == 2
    assert (
        lowered.index(clear)
        < lowered.index("scf.for")
        < lowered.index("scf.yield")
        < lowered.index("pto.vstar")
    )
    assert lowered.index('pto.sprsts "AR"') < lowered.rindex(clear) < lowered.rindex("pto.vstar")
    for tail in lowered.split("pto.vstar ")[1:]:
        assert tail.count('pto.sprsts "AR"') == 1


def test_explicit_squeeze_state_supports_named_loop_carry():
    function = pl.parse("""
@pl.function(type=pl.FunctionType.AIV)
def squeeze_named_carry():
    src = pl.tile.full([256], pl.UINT32, 17)
    dst = pl.tile.full([320], pl.UINT32, 123)
    with pl.reg_scope():
        initial = pl.reg.squeeze_store_init(dst, offset=7)
        for i, (current,) in pl.range(0, 4, init_values=(initial,)):
            value = pl.reg.load(src, offset=i * 64, lanes=64)
            keep = pl.reg.active_mask(9, lanes=64)
            updated = pl.reg.squeeze_store_step(current, dst, value, keep)
            final = pl.yield_(updated)
        _flushed = pl.reg.squeeze_store_flush(final, dst)
""")
    assert isinstance(function, ir.Function)
    program = ir.Program([function], "NamedSqueezeCarry", SPAN)
    with passes.PassContext([]):
        program = passes.convert_to_ssa()(program)
        program = passes.init_mem_ref()(program)
    source = generate(program)
    assert "iter_args(" in source and "-> (!pto.ptr<ui32, ub>)" in source
    assert source.count("pto.vmi.compress_store ") == 1


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("empty_loop", [False, True])
def test_empty_explicit_squeeze_state_compiles(empty_loop, tmp_path):
    # An empty sequence still closes its state. Use the loop result bound by
    # yield, even when zero iterations forward the initial state unchanged.
    loop = (
        """
        for i, (current,) in pl.range(0, 0, init_values=(initial,)):
            value = pl.reg.load(src, lanes=64)
            keep = pl.reg.full_mask(lanes=64)
            updated = pl.reg.squeeze_store_step(current, dst, value, keep)
            final = pl.yield_(updated)
"""
        if empty_loop
        else ""
    )
    final = "final" if empty_loop else "initial"
    function = pl.parse(f"""
@pl.function(type=pl.FunctionType.AIV)
def empty_squeeze():
    src = pl.tile.full([64], pl.UINT32, 17)
    dst = pl.tile.full([128], pl.UINT32, 123)
    status = pl.tile.full([8], pl.UINT32, 42)
    with pl.reg_scope():
        initial = pl.reg.squeeze_store_init(dst, offset=7)
{loop}
        flushed = pl.reg.squeeze_store_flush({final}, dst)
        _count = pl.reg.squeeze_store_status(flushed, status)
""")
    assert isinstance(function, ir.Function)
    with passes.PassContext([]):
        program = passes.convert_to_ssa()(ir.Program([function], "EmptySqueeze", SPAN))
        program = passes.simplify()(program)
        program = passes.init_mem_ref()(program)
    source = generate(program)
    assert source.count('pto.sprclr "AR"') == 1
    assert "pto.vmi.compress_store " not in source
    assert source.index('pto.sprclr "AR"') < source.index('pto.sprsts "AR"')
    compile_review_pto(source, tmp_path)


@pytest.mark.ptoas_compile
def test_squeeze_store_status_after_ptoas_folds_empty_loop(tmp_path):
    function = pl.parse("""
@pl.function(type=pl.FunctionType.AIV)
def empty_after_write(count: pl.Scalar[pl.INDEX]):
    src = pl.tile.full([128], pl.UINT32, 17)
    dst = pl.tile.full([128], pl.UINT32, 123)
    status = pl.tile.create([8], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        initial = pl.reg.squeeze_store_init(dst)
        first = pl.reg.load(src, lanes=64)
        keep = pl.reg.active_mask(3, lanes=64)
        current = pl.reg.squeeze_store_step(initial, dst, first, keep)
        written = pl.reg.squeeze_store_flush(current, dst)
        later = pl.reg.squeeze_store_init(written, offset=8)
        end = count + 1
        remaining = end - count
        bound = remaining - 1
        for i, (carry,) in pl.range(0, bound, init_values=(later,)):
            second = pl.reg.load(src, offset=64, lanes=64)
            updated = pl.reg.squeeze_store_step(carry, written, second, keep)
            final = pl.yield_(updated)
        complete = pl.reg.squeeze_store_flush(final, written)
        _bytes = pl.reg.squeeze_store_status(complete, status)
""")
    assert isinstance(function, ir.Function)
    with passes.PassContext([]):
        program = passes.convert_to_ssa()(ir.Program([function], "EmptyAfterWrite", SPAN))
        program = passes.outline_reg_scopes()(program)
        program = passes.init_mem_ref()(program)
    source = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False).helpers[0].source
    assert "scf.for" in source and source.count("pto.vmi.compress_store ") == 2
    lowered = compile_review_pto(source, tmp_path, level="level3").read_text()
    assert "scf.for" not in lowered and lowered.count("pto.vstar ") == 1
    assert lowered.index("pto.vstar ") < lowered.rindex('pto.sprclr "AR"') < lowered.index('pto.sprsts "AR"')


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    "options,policy", [({}, "deny"), ({"allow_reg_spill": True}, "allow")], ids=["default", "opt-in"]
)
def test_ir_compile_reg_spill_policy(tmp_path, options, policy):
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is unavailable")

    ir.compile(
        frontend_tensor_kernel(),
        output_dir=str(tmp_path),
        backend_type=backend.BackendType.Ascend950,
        dump_passes=False,
        **options,
    )
    (helper,) = (tmp_path / "vpto").rglob("*.pto")
    assert helper.read_text().startswith(f"// pypto.reg_spill: {policy}\n")


@pytest.mark.parametrize("allowed", [False, True])
def test_reg_spill_policy_only_stamps_vf_helpers(tmp_path, monkeypatch, allowed):
    def helper(kind):
        return SimpleNamespace(
            kind=kind,
            symbol=kind,
            source="module {}",
            adapter_symbol="adapter",
            parameter_types=[],
            caller_parameter_types=[],
            parameter_effects=[],
            parameter_indices=[],
            capture_base_indices=[],
            capture_byte_offsets=[],
        )

    monkeypatch.setattr(pto_backend, "_emit_single_function_output", lambda *args, **kwargs: None)
    unit = pto_backend._CodegenUnit(
        name="mixed",
        pto_code="",
        funcs=list(build_kernel().functions.values()),
        is_group=False,
        stage_record=StageRecord(name="test", start=0),
        helpers=(cast(codegen.VFHelper, helper("vf")), cast(codegen.VFHelper, helper("simt"))),
        allow_reg_spill=allowed,
    )
    result = pto_backend._emit_unit(unit, str(tmp_path), skip_ptoas=True, ptoas=pto_backend._PTOASOptions())
    assert result.error is None
    vf = result.files["vpto/mixed/vf.pto"]
    assert vf.startswith(f"// pypto.reg_spill: {'allow' if allowed else 'deny'}\n")
    assert result.files["vpto/mixed/simt.pto"] == "module {}"
    manifest = json.loads(result.files["vpto/mixed/manifest.json"])
    assert manifest["helpers"][0]["source_sha256"] == hashlib.sha256(vf.encode()).hexdigest()


@pytest.mark.parametrize("allowed", [None, False, True], ids=["default", "deny", "allow"])
@pytest.mark.parametrize(
    "compile_ptoas",
    [False, pytest.param(True, marks=pytest.mark.ptoas_compile)],
    ids=["codegen", "ptoas"],
)
def test_reg_spill_policy_on_generated_reg_scope_helper(tmp_path, monkeypatch, allowed, compile_ptoas):
    compiler = find_ptoas_binary() if compile_ptoas else None
    if compile_ptoas and compiler is None:
        pytest.skip("PTOAS is unavailable")

    @pl.function(type=pl.FunctionType.AIV)
    def register_policy_kernel():
        src = pl.tile.full([128], pl.FP32, 1.0)
        with pl.reg_scope():
            x = pl.reg.load(src, lanes=64)
            y = pl.reg.add(x, x)
            out = pl.reg.store(src, value=y)
        _consumer = pl.tile.add(out, out)

    with passes.PassContext([]):
        program = passes.flatten_tile_nd_to_2d()(ir.Program([register_policy_kernel], "Policy", SPAN))
        program = passes.init_mem_ref()(program)
        program = passes.allocate_memory_addr()(program)
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    assert len(bundle.helpers) == 1
    helper = bundle.helpers[0]
    assert helper.kind == "vf"
    assert "pto.vmi.vadd" in helper.source
    assert "pto.vmi.vstore" in helper.source

    monkeypatch.setattr(pto_backend, "_emit_single_function_output", lambda *args, **kwargs: None)
    unit = pto_backend._CodegenUnit(
        name="register_kernel",
        pto_code=bundle.caller_source,
        funcs=list(program.functions.values()),
        is_group=False,
        stage_record=StageRecord(name="test", start=0),
        helpers=tuple(bundle.helpers),
        entry_helpers=bundle.entry_helpers,
    )
    if allowed is not None:
        unit.allow_reg_spill = allowed
    result = pto_backend._emit_unit(unit, str(tmp_path), skip_ptoas=True, ptoas=pto_backend._PTOASOptions())
    assert result.error is None
    source = result.files[f"vpto/register_kernel/{helper.symbol}.pto"]
    policy = "allow" if allowed is True else "deny"
    assert source == f"// pypto.reg_spill: {policy}\n" + helper.source
    manifest = json.loads(result.files["vpto/register_kernel/manifest.json"])
    assert manifest["helpers"][0]["source_sha256"] == hashlib.sha256(source.encode()).hexdigest()
    if compile_ptoas:
        helper_path = tmp_path / f"{helper.symbol}.pto"
        helper_path.write_text(source)
        llvm_path = helper_path.with_suffix(".ll")
        # Check that PTOAS can lower the stamped source to LLVM.
        assert compiler is not None
        lowered = subprocess.run(
            [compiler, str(helper_path), *PTOAS_FLAGS, LLVM_IR_FLAG, "-o", str(llvm_path)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert lowered.returncode == 0, lowered.stderr
        llvm = llvm_path.read_text()
        assert f"@{helper.symbol}(" in llvm
        assert "llvm.hivm." in llvm


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
def test_register_load_after_conditional_tile_load(planner, tmp_path):
    @pl.program
    class ConditionalLoad:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(
            self,
            x: pl.Tensor[[32, 256], pl.BF16],
            flag: pl.Scalar[pl.INDEX],
            dst: pl.Out[pl.Tensor[[32, 256], pl.BF16]],
        ):
            selected = pl.tile.full([32, 256], dtype=pl.BF16, value=0.0)
            if flag != 0:
                selected = pl.tile.load(x, [0, 0], [32, 256], valid_shape=[32, 256], target_memory=pl.Mem.Vec)
            flat = pl.reshape(selected, [8192])
            with pl.reg_scope():
                value = pl.reg.load(flat, 0, lanes=128)
                updated = pl.reg.store(flat, value=value)
            output = pl.reshape(updated, [32, 256])
            pl.tile.store(output, [0, 0], dst)

    with passes.PassContext([], memory_planner=planner):
        optimized = ir.PassManager(ir.OptimizationStrategy.Default).run_passes(ConditionalLoad)
    addressed = planner == passes.MemoryPlanner.PYPTO
    source = codegen.PTOCodegen().generate(optimized, emit_tile_addr=addressed, emit_source_loc=False)
    assert "scf.if" in source and "pto.vmi.vload" in source and "pto.vmi.vstore" in source
    compile_review_pto(source, tmp_path, level="level3" if addressed else "level2")


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("local_producer", [False, True])
def test_parallel_if_tile_yields_stage_swap(tmp_path, local_producer):
    ib = IRBuilder()
    with ib.function("parallel_swap", span=SPAN, type=ir.FunctionType.AIV) as f:
        flag = f.param("flag", ir.ScalarType(DataType.BOOL), SPAN)
        a = ib.let("a", tile.create([64], DataType.FP32, ir.MemorySpace.Vec))
        with ib.reg_scope(SPAN):
            fill = ib.emit_reg(
                "fill",
                "reg.broadcast",
                [ir.ConstFloat(1, DataType.FP32, SPAN)],
                {"lanes": 64, "dtype": DataType.FP32},
            )
            ib.emit_reg_store("filled", a, fill, span=SPAN)
        b = ib.let("b", tile.create([64], DataType.FP32, ir.MemorySpace.Vec))
        with ib.if_stmt(flag, SPAN) as branch:
            branch.return_var("first", a.type, SPAN)
            branch.return_var("second", b.type, SPAN)
            with ib.reg_scope(SPAN):
                value = ib.emit_reg("value", "reg.load", [a, integer(0)], {"lanes": 64})
                ib.emit_reg_store("updated", b, value, span=SPAN)
            ib.set_yield([a, b], SPAN)
            branch.else_(SPAN)
            incoming = ib.let("twice", tile.add(a, a)) if local_producer else b
            ib.set_yield([incoming, a], SPAN)
        with ib.reg_scope(SPAN):
            ib.emit_reg("read", "reg.load", [branch.output(1), integer(0)], {"lanes": 64})
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PTOAS):
        program = passes.init_mem_ref()(ir.Program([f.get_result()], "ParallelSwap", SPAN))
    source = generate(program)
    before, after = source.split("} else {")
    assert "pto.tmov" not in before
    moves = re.findall(r"pto\.tmov ins\((%\w+) : [^\n]+?\) outs\((%\w+) :", after)
    assert len(moves) == 3, source
    (original, scratch), (other, first), (saved, second) = moves
    assert len({original, other, scratch}) == 3
    assert (first, saved) == (original, scratch)
    if local_producer:
        add = next(line for line in after.splitlines() if "pto.tadd " in line)
        assert f"outs({other} :" in add and second != other
    else:
        assert second == other
    assert f"{scratch} = pto.alloc_tile" in before.split("scf.if")[0]
    compile_review_pto(source, tmp_path, level="level2")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
