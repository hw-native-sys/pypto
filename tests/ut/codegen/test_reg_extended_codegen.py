# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Extended register APIs through parsing, passes and VMI lowering."""

import re
import subprocess

import pypto.language as pl
import pytest
from pypto import DataType, backend, codegen, ir, passes
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.ir.builder import IRBuilder
from pypto.ir.op import tile
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.ir.printer import python_print
from pypto.language.parser import ParserError
from pypto.runtime._vpto import ptoas_flags_for_source

SPAN = ir.Span.unknown()
CASES = [
    ("mask_prefix_sum", "INT32", "y = pl.reg.mask_prefix_sum(m)"),
    *[("div", dtype, "y = pl.reg.div(x, x, m)") for dtype in ("INT16", "UINT16", "INT32", "UINT32")],
    ("expdif", "FP32", "y = pl.reg.expdif(x, x, m)"),
    ("expdif", "FP16", "y = pl.reg.expdif(x, x, m)"),
    ("axpy", "FP32", "y = pl.reg.axpy(x, x, 0.5, m)"),
    ("axpy", "FP16", "y = pl.reg.axpy(x, x, 0.5, m)"),
    ("mula", "FP32", "y = pl.reg.mula(x, x, x, m)"),
    ("mula", "INT32", "y = pl.reg.mula(x, x, x)"),
    ("lrelu", "FP32", "y = pl.reg.lrelu(x, 0.25, m)"),
    ("prelu", "FP32", "y = pl.reg.prelu(x, x, m)"),
    ("mull", "INT32", "y, second = pl.reg.mull(x, x, m)"),
    ("mull", "UINT32", "y, second = pl.reg.mull(x, x, m)"),
    ("addc", "UINT32", "y, carry = pl.reg.addc(x, x, m)"),
    ("subc", "UINT32", "y, carry = pl.reg.subc(x, x, m)"),
    ("addcs", "INT32", "y, carry = pl.reg.addcs(x, x, m, m)"),
    ("subcs", "INT32", "y, carry = pl.reg.subcs(x, x, m, m)"),
    ("gather", "FP32", "y = pl.reg.gather(src, indices, m)"),
    ("gather", "FP16", "y = pl.reg.gather(src, indices, m)"),
    ("gather", "INT8", "y = pl.reg.gather(src, indices, m)"),
    ("scatter", "FP32", "out = pl.reg.scatter(dst, indices, x, m)"),
    ("scatter", "INT8", "out = pl.reg.scatter(dst, indices, x, m)"),
    ("gather", "FP32", "y = pl.reg.gather(src, indices, m, base_offset=64)"),
    ("gather", "FP16", "y = pl.reg.gather(src, indices, m, base_offset=64)"),
    ("scatter", "FP32", "out = pl.reg.scatter(dst, indices, x, m, base_offset=64)"),
    ("scatter", "FP16", "out = pl.reg.scatter(dst, indices, x, m, base_offset=64)"),
    ("intlv", "FP32", "y, second = pl.reg.intlv(x, x, m)"),
    ("dintlv", "FP32", "y, second = pl.reg.dintlv(x, x, m)"),
    *[
        (name, dtype, f"y, second = pl.reg.{name}(x, x)")
        for name in ("intlv", "dintlv")
        for dtype in ("BF16", "FP32")
    ],
    *[
        (name, dtype, f"y, second = pl.reg.{name}(x, x, m)")
        for name in ("intlv", "dintlv")
        for dtype in ("FP16", "BF16", "INT32", "UINT32")
    ],
]


@pytest.fixture(autouse=True)
def a5_backend():
    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend950)
    yield
    backend.reset_for_testing()


def frontend(name, dtype, statement, tensor_io=False):
    output_dtype = "FP32" if name == "expdif" else "INT16" if name == "gather" and dtype == "INT8" else dtype
    index_dtype = "UINT16" if dtype in ("FP16", "INT8") else "UINT32"
    lines = ["@pl.function(type=pl.FunctionType.AIV)"]
    if tensor_io:
        lines.append(
            f"def kernel(input: pl.Tensor[[1, 256], pl.{dtype}], "
            f"output: pl.InOut[pl.Tensor[[1, 256], pl.{output_dtype}]]):"
        )
        for local, param, element in (("src", "input", dtype), ("dst", "output", output_dtype)):
            lines.append(
                f"    {local}: pl.Tile[[1, 256], pl.{element}, pl.MemorySpace.Vec, "
                "pl.TileView(valid_shape=[1, 256], stride=[256, 1])] = "
                f"pl.tile.load({param}, [0, 0], [1, 256], [1, 256], target_memory=pl.MemorySpace.Vec)"
            )
    else:
        lines.extend(
            [
                "def kernel():",
                f"    src = pl.tile.full([256], pl.{dtype}, 1)",
                f"    dst = pl.tile.full([256], pl.{output_dtype}, 0)",
            ]
        )
    lines.extend(
        [
            "    with pl.reg_scope():",
            "        x = pl.reg.load(src, lanes=64)",
            "        m = pl.reg.active_mask(32, lanes=64)",
            f"        indices = pl.reg.index_gen(0, lanes=64, dtype=pl.{index_dtype})",
            f"        {statement}",
        ]
    )
    if "carry" in statement:
        lines.append("        y = pl.reg.select(carry, y, x)")
    if "second" in statement:
        lines.append("        dst = pl.reg.store(dst, offset=64, value=second, mask=m)")
    if name == "mask_prefix_sum":
        # Store the counts for false lanes as well.
        lines.append("        out = pl.reg.store(dst, value=y)")
    elif name != "scatter":
        lines.append("        out = pl.reg.store(dst, value=y, mask=m)")
    lines.append(
        "    _stored = pl.tile.store(out, [0, 0], output)"
        if tensor_io
        else "    _consumer = pl.tile.add(out, out)"
    )
    function = pl.parse("\n".join(lines))
    assert isinstance(function, ir.Function)
    return function


def lower(function):
    with passes.PassContext([]):
        program = ir.Program([function], "ExtendedRegisters", SPAN)
        program = passes.convert_to_ssa()(program)
        program = passes.flatten_tile_nd_to_2d()(program)
        program = passes.init_mem_ref()(program)
        return passes.allocate_memory_addr()(program)


@pytest.mark.parametrize("name,dtype,statement", CASES)
def test_roundtrip_and_codegen(name, dtype, statement):
    function = frontend(name, dtype, statement)
    printed = python_print(function, format=False)
    ir.assert_structural_equal(function, pl.parse(printed), enable_auto_mapping=True)
    source = codegen.PTOCodegen().generate(lower(function), emit_source_loc=False)
    # Tuple projections must not duplicate the hardware operation.
    opcode = "pto.vmi.active_prefix_index" if name == "mask_prefix_sum" else f"pto.vmi.v{name}"
    assert source.count(opcode) == 1
    line = next(line for line in source.splitlines() if opcode in line)
    if name == "mask_prefix_sum":
        assert line.endswith("(!pto.vmi.mask<64xpred>) -> !pto.vmi.vreg<64xi32>")
        assert "!pto.vmi.vreg<64xi32> -> !pto.vmi.vreg<64xsi32>" in source
    if "second" in statement or "carry" in statement:
        assert "," in line.split(" = ", 1)[0]
        assert "," in line.split(" -> ", 1)[1]
    if name in ("addc", "subc", "addcs", "subcs"):
        assert "pmode" not in line
        assert "xpred>" in line.split(" -> ", 1)[1]
    if name in ("intlv", "dintlv"):
        # PTOAS >= 0.74 clears both results natively, including BF16.
        assert "pto.vmi.vsel" not in source
        assert "interleave_zero" not in source
        assert "pto.vmi.vinterpret_cast" not in source
    if name == "div":
        # PTOAS interprets signless integer division as unsigned.
        element = {"INT16": "si16", "UINT16": "ui16", "INT32": "si32", "UINT32": "ui32"}[dtype]
        assert line.count(f"!pto.vmi.vreg<64x{element}>") == 3
    if name == "expdif":
        assert line.endswith("!pto.vmi.vreg<64xf32>")
    if name == "scatter":
        assert " = " not in line and " -> " not in line
        assert "pto.tadd" in source.split("pto.vmi.vscatter", 1)[1]
    if name == "mull" and dtype == "INT32":
        assert "si32" not in line and "xi32>" in line
        assert source.count("pto.vmi.vinterpret_cast") == 4


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("name,dtype,statement", CASES)
def test_extended_ops_compile_with_ptoas(name, dtype, statement, tmp_path):
    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable")
    source = codegen.PTOCodegen().generate(lower(frontend(name, dtype, statement)), emit_source_loc=False)
    path = tmp_path / "extended.pto"
    path.write_text(source)
    result = subprocess.run(
        [
            compiler,
            str(path),
            "--pto-arch=a5",
            "--pto-level=level3",
            "--emit-vpto",
            "-o",
            str(tmp_path / "extended.vpto"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("op", ["intlv", "dintlv"])
@pytest.mark.parametrize(
    "dtype", ["INT8", "UINT8", "INT16", "UINT16", "INT32", "UINT32", "FP16", "BF16", "FP32"]
)
@pytest.mark.parametrize("lanes", [8, 64, 128, 256])
@pytest.mark.parametrize("mask", ["empty", "partial", "full", "omitted"])
def test_interleave_results_reach_both_unmasked_stores(op, dtype, lanes, mask):
    active = {"empty": 0, "partial": lanes // 2, "full": lanes, "omitted": lanes}[mask]
    arguments = "lhs, rhs" if mask == "omitted" else "lhs, rhs, mask"
    function = pl.parse(f"""
@pl.function(type=pl.FunctionType.AIV)
def kernel():
    src = pl.tile.full([1024], pl.{dtype}, 1)
    dst = pl.tile.full([1024], pl.{dtype}, 2)
    with pl.reg_scope():
        lhs = pl.reg.load(src, lanes={lanes})
        rhs = pl.reg.load(src, offset=512, lanes={lanes})
        mask = pl.reg.active_mask({active}, lanes={lanes})
        low, high = pl.reg.{op}({arguments})
        dst = pl.reg.store(dst, value=low)
        dst = pl.reg.store(dst, offset=512, value=high)
    result = pl.tile.add(dst, dst)
""")
    source = codegen.PTOCodegen().generate(lower(function), emit_source_loc=False)
    stores = [line for line in source.splitlines() if "pto.vmi.vstore " in line]
    assert len(stores) == 2
    # Observing complete results is essential: a store using the governing
    # mask would hide a missing clear on either result.
    assert all("!pto.vmi.mask" not in line for line in stores)
    assert "pto.vmi.vsel " not in source
    assert "pto.vmi.vinterpret_cast " not in source
    values = [line.split("vstore ", 1)[1].split(",", 1)[0] for line in stores]
    pair = re.search(rf"(%[\w]+), (%[\w]+) = pto.vmi.v{op} ", source)
    assert pair is not None
    assert tuple(values) == pair.groups()
    operation = next(line for line in source.splitlines() if f"pto.vmi.v{op} " in line)
    assert "!pto.vmi.mask" in operation
    assert 'pmode = "zero"' in operation
    predicate = operation.split(" = ", 1)[1].split(" {", 1)[0].split(", ")[-1]
    definitions = dict(re.findall(r"(%[\w]+) = (.*)", source))
    # Omitted-mask calls keep their existing all-active mask, which enables
    # PTOAS fusion. Explicit calls must retain the user's governing mask.
    producer = 'pto.vmi.pset "PAT_ALL"' if mask == "omitted" else "pto.vmi.create_mask "
    assert definitions[predicate].startswith(producer)


REG_PARITY_CASES = [
    (
        "FP32",
        "src_reg = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)\n        y = pl.reg.copy(x, src_reg, m)",
        "vsel",
    ),
    ("BF16", "y = pl.reg.copy(x, x, m)", "vsel"),
    ("FP32", "copied = pl.reg.copy_mask(m, m)\n        y = pl.reg.select(copied, x, x)", "vand"),
    ("FP16", "y = pl.reg.bitwise_not(x, m)", "vnot"),
    ("FP32", "y = pl.reg.bitwise_not(x, m)", "vnot"),
    ("FP32", 'y = pl.reg.index_gen(10.0, lanes=64, dtype=pl.FP32, order="descending")', "vci"),
]


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("dtype,statement,opcode", REG_PARITY_CASES)
def test_reg_parity_roundtrip_and_compile(dtype, statement, opcode, tmp_path):
    function = frontend("parity", dtype, statement)
    ir.assert_structural_equal(
        function, pl.parse(python_print(function, format=False)), enable_auto_mapping=True
    )
    source = codegen.PTOCodegen().generate(lower(function), emit_source_loc=False)
    assert f"pto.vmi.{opcode}" in source
    if opcode == "vsel" and dtype == "FP32":
        definitions = {
            op: ssa for ssa, op in re.findall(r"(%[\w]+) = (pto\.vmi\.(?:vload|vbrc|create_mask))\b", source)
        }
        select = next(line for line in source.splitlines() if "pto.vmi.vsel " in line)
        expected = [definitions[f"pto.vmi.{op}"] for op in ("create_mask", "vbrc", "vload")]
        assert select.split("pto.vmi.vsel ", 1)[1].split(" : ", 1)[0].split(", ") == expected
    if opcode == "vci":
        assert 'order = "DESC"' in source
    elif opcode == "vnot":
        assert source.count("pto.vmi.vinterpret_cast") == 2

    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable")
    path = tmp_path / "parity.pto"
    path.write_text(source)
    result = subprocess.run(
        [
            compiler,
            str(path),
            "--pto-arch=a5",
            "--pto-level=level3",
            "--emit-vpto",
            "-o",
            str(tmp_path / "out"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "name,dtype,statement",
    [case for case in CASES if case[0] in ("mull", "scatter", "gather") and case[1] != "INT8"],
)
def test_vf_helper_capture_and_effects(name, dtype, statement):
    bundle = codegen.PTOCodegen().generate_bundle(
        lower(frontend(name, dtype, statement)), emit_source_loc=False
    )
    assert len(bundle.helpers) == 1
    helper = bundle.helpers[0]
    assert f"pto.vmi.v{name}" in helper.source
    assert "readwrite" in helper.parameter_effects


def test_paired_result_cannot_escape_reg_scope():
    with pytest.raises((ValueError, ParserError), match="escape|outside|RegScope"):
        pl.parse("""
@pl.function(type=pl.FunctionType.AIV)
def kernel():
    with pl.reg_scope():
        x = pl.reg.broadcast(1, lanes=64, dtype=pl.UINT32)
        m = pl.reg.full_mask(lanes=64)
        pair = pl.reg.mull(x, x, m)
    escaped = pair[0]
""")


@pytest.mark.parametrize("op_name", ["mull", "addc", "subc", "addcs", "subcs", "intlv", "dintlv"])
@pytest.mark.parametrize("index", [0, 1])
def test_direct_paired_call_projection_rejected_before_codegen(op_name, index):
    args = "x, x, m, m" if op_name in ("addcs", "subcs") else "x, x, m"
    # Direct indexing leaves the call nested inside TupleGetItemExpr. Reject it
    # during verification rather than reaching an unbound codegen SSA lookup.
    with pytest.raises((ValueError, ParserError), match="bind the paired call before indexing"):
        pl.parse(f"""
@pl.function(type=pl.FunctionType.AIV)
def kernel():
    with pl.reg_scope():
        x = pl.reg.broadcast(2, lanes=64, dtype=pl.UINT32)
        m = pl.reg.full_mask(lanes=64)
        component = pl.reg.{op_name}({args})[{index}]
""")


def test_unused_pair_projection_and_alias():
    function = pl.parse("""
@pl.function(type=pl.FunctionType.AIV)
def kernel():
    dst = pl.tile.full([128], pl.UINT32, 0)
    with pl.reg_scope():
        x = pl.reg.broadcast(2, lanes=64, dtype=pl.UINT32)
        m = pl.reg.full_mask(lanes=64)
        pair = pl.reg.mull(x, x, m)
        alias = pair
        lo = alias[0]
        out = pl.reg.store(dst, value=lo)
""")
    source = codegen.PTOCodegen().generate(lower(function), emit_source_loc=False)
    assert source.count("pto.vmi.vmull ") == 1
    assert "pto.vmi.vstore" in source


@pytest.mark.parametrize("op_name", ["expdif", "mull", "gather"])
def test_builder_defaults_roundtrip(op_name):
    builder = IRBuilder()
    dtype = DataType.UINT32 if op_name == "mull" else DataType.FP32
    with builder.function("kernel", type=ir.FunctionType.AIV) as function:
        src = builder.let("src", tile.full([128], dtype=dtype, value=1))
        with builder.reg_scope():
            x = builder.emit_reg("x", "reg.load", [src, ir.ConstInt(0, DataType.INDEX, SPAN)], {"lanes": 64})
            m = builder.emit_reg("m", "reg.full_mask", [], {"lanes": 64})
            indices = builder.emit_reg(
                "indices",
                "reg.index_gen",
                [ir.ConstInt(0, DataType.UINT32, SPAN)],
                {"lanes": 64, "dtype": DataType.UINT32},
            )
            args = [src, indices, m] if op_name == "gather" else [x, x, m]
            builder.emit_reg("result", f"reg.{op_name}", args)
    original = function.get_result()
    ir.assert_structural_equal(
        original, pl.parse(python_print(original, format=False)), enable_auto_mapping=True
    )


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("base_offset", [0, 16])
def test_indexed_view_origin_and_scatter_alias_compile(tmp_path, base_offset):
    builder = IRBuilder()
    with builder.function("kernel", type=ir.FunctionType.AIV) as function:
        view = ir.TileView([128], [1], ir.ConstInt(32, DataType.INDEX, SPAN))
        src = builder.let(
            "src",
            tile.full([128], dtype=DataType.FP32, value=1.0),
            type=ir.TileType([128], DataType.FP32, tile_view=view, memory_space=ir.MemorySpace.Vec),
        )
        with builder.reg_scope():
            indices = builder.emit_reg(
                "indices",
                "reg.index_gen",
                [ir.ConstInt(0, DataType.UINT32, SPAN)],
                {"lanes": 64, "dtype": DataType.UINT32},
            )
            m = builder.emit_reg("m", "reg.full_mask", [], {"lanes": 64})
            base = [ir.ConstInt(base_offset, DataType.INDEX, SPAN)] if base_offset else []
            value = builder.emit_reg("value", "reg.gather", [src, indices, m, *base])
            updated = builder.emit_reg("updated", "reg.scatter", [src, indices, value, m, *base])
            builder.emit_reg("reread", "reg.gather", [updated, indices, m, *base])
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([function.get_result()], "View", SPAN))
        program = passes.allocate_memory_addr()(program)
    source = codegen.PTOCodegen().generate(program, emit_source_loc=False)
    assert source.count("pto.tile_buf_addr") == 1
    # Each access adds its view origin once and, when present, the scalar base.
    assert source.count("pto.addptr") == (6 if base_offset else 3)
    # The pinned PTOAS handles unknown indexed dependencies, including aliases.
    assert 'pto.mem_bar "VV_ALL"' not in source
    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable")
    path = tmp_path / "view.pto"
    path.write_text(source)
    result = subprocess.run(
        [
            compiler,
            str(path),
            "--pto-arch=a5",
            "--pto-level=level3",
            "--emit-vpto",
            "-o",
            str(tmp_path / "view.vpto"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("name,dtype,statement", CASES)
def test_extended_ops_survive_default_pipeline(name, dtype, statement, tmp_path):
    # Tensor IO keeps the operation observable through the complete default
    # pipeline, including DCE, memory reuse and alias propagation.
    kernel = frontend(name, dtype, statement, tensor_io=True)
    with passes.PassContext([]):
        ir.compile(
            ir.Program([kernel], "ExtendedDefault", SPAN),
            output_dir=str(tmp_path),
            backend_type=backend.BackendType.Ascend950,
            skip_ptoas=True,
        )
    generated = (tmp_path / "kernels/aiv/kernel.pto").read_text()
    opcode = "pto.vmi.active_prefix_index" if name == "mask_prefix_sum" else f"pto.vmi.v{name}"
    assert opcode in generated


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    "name,dtype,statement",
    [case for case in CASES if (case[0], case[1]) not in (("expdif", "FP16"), ("gather", "INT8"))],
)
def test_extended_vf_helpers_compile_to_llvm(name, dtype, statement, tmp_path):
    # Widening variants above are covered through the direct VMI/VPTO path.
    bundle = codegen.PTOCodegen().generate_bundle(
        lower(frontend(name, dtype, statement)), emit_source_loc=False
    )
    llvm = _compile_reg_helper(bundle.helpers[0].source, tmp_path)
    if name == "mask_prefix_sum":
        assert "call <64 x i32> @llvm.hivm.vusqz" in llvm


def _compile_reg_helper(source, tmp_path):
    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable")
    path = tmp_path / "helper.pto"
    path.write_text(source)
    output = tmp_path / "helper.ll"
    result = subprocess.run(
        [compiler, str(path), *ptoas_flags_for_source(source, emit_llvm=True), "-o", str(output)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return output.read_text()


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    "dtype,lanes,masked",
    [("UINT8", 256, True), ("INT16", 128, False), ("BF16", 128, True), ("FP32", 64, True)],
)
def test_duplicate_highest_vmi(dtype, lanes, masked, tmp_path):
    function = pl.parse(f"""
@pl.function(type=pl.FunctionType.AIV)
def kernel():
    src = pl.tile.full([{lanes}], pl.{dtype}, 1)
    dst = pl.tile.full([{lanes}], pl.{dtype}, 0)
    with pl.reg_scope():
        x = pl.reg.load(src, lanes={lanes})
        m = pl.reg.active_mask(7, lanes={lanes})
        last = pl.reg.duplicate_highest(x{", m" if masked else ""})
        written = pl.reg.store(dst, 0, last)
""")
    source = codegen.PTOCodegen().generate_bundle(lower(function), emit_source_loc=False).helpers[0].source
    assert f"arith.constant {lanes - 1} : i{2048 // lanes}" in source
    assert "pto.vmi.vselr " in source
    assert ("pto.vmi.vsel " in source) == masked
    assert "@llvm.hivm.vselr" in _compile_reg_helper(source, tmp_path)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("bits", [8, 16, 32])
@pytest.mark.parametrize("micro", [False, True], ids=["vmi", "squeeze"])
def test_controlled_predication_codegen(bits, micro, tmp_path):
    lanes = 2048 // bits
    stream = (
        """
        words = pl.reg.interpret_cast(merged, dtype=pl.UINT32)
        keep = pl.reg.full_mask(lanes=64)
        state = pl.reg.squeeze_store_init(buffer)
        state = pl.reg.squeeze_store_step(state, buffer, words, keep)
        flushed = pl.reg.squeeze_store_flush(state, buffer)
"""
        if micro
        else ""
    )
    function = pl.parse(f"""
@pl.function(type=pl.FunctionType.AIV)
def kernel():
    src = pl.tile.full([{lanes}], pl.UINT{bits}, 1)
    dst = pl.tile.full([{3 * lanes}], pl.UINT{bits}, 0)
    buffer = pl.tile.full([64], pl.UINT32, 0)
    with pl.reg_scope():
        x = pl.reg.load(src, lanes={lanes})
        full = pl.reg.full_mask(lanes={lanes})
        active = pl.reg.active_mask(41, lanes={lanes})
        m = pl.reg.compares(x, 3, full, predicate="lt")
        inverse = pl.reg.mask_not(m, active)
        combined = pl.reg.mask_or(m, inverse, active)
        marked = pl.reg.broadcast(23, combined, lanes={lanes}, dtype=pl.UINT{bits})
        flip = pl.reg.broadcast(127, lanes={lanes}, dtype=pl.UINT{bits})
        zeroed = pl.reg.bitwise_xor(x, flip, m)
        merged = pl.reg.bitwise_xor(x, flip, m, pmode="merge")
        dst = pl.reg.store(dst, 0, marked)
        dst = pl.reg.store(dst, {lanes}, zeroed)
        dst = pl.reg.store(dst, {2 * lanes}, merged)
{stream}
""")
    source = codegen.PTOCodegen().generate_bundle(lower(function), emit_source_loc=False).helpers[0].source
    prefix = "pto." if micro else "pto.vmi."
    assert ("pto.vmi." in source) != micro
    xors = re.findall(r"(%\w+) = pto\.(?:vmi\.)?vxor (%\w+), (%\w+), (%\w+) ", source)
    assert len(xors) == 2
    computed, lhs, rhs, mask = xors[1]
    assert xors[0][1:] == (lhs, rhs, mask)
    assert source.count(f"{prefix}vsel ") == 1
    operands = f"{computed}, {lhs}, {mask}" if micro else f"{mask}, {computed}, {lhs}"
    assert f"{prefix}vsel {operands} :" in source
    guard_op = f"pto.plt_b{bits} " if micro else "pto.vmi.create_mask "
    guard = next(line.split(",")[0].split()[0] for line in source.splitlines() if guard_op in line)
    if micro:
        for op in ("pnot", "por"):
            assert any(f"pto.{op} " in line and f", {guard} :" in line for line in source.splitlines())
        assert source.count("pto.vdup ") == source.count("pto.vbr ") == 1
    else:
        assert sum("pto.vmi.vxor " in line and 'pmode = "zero"' in line for line in source.splitlines()) == 2
        assert source.count("pto.vmi.vbrc ") == 2
        assert re.search(r'pto\.vmi\.vor (%\w+), \1, %\w+ \{pmode = "zero"\}', source)
        assert sum("pto.vmi.vand " in line and f", {guard} :" in line for line in source.splitlines()) == 2
    llvm = _compile_reg_helper(source, tmp_path)
    assert "@llvm.hivm.vxor" in llvm
    if micro:
        assert "@llvm.hivm.vdups.z" in llvm


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    "dtype,lanes,operand",
    [("FP32", 64, "s"), ("FP16", 128, "-1.25"), ("BF16", 128, "-1.25"), ("FP32", 64, "total")],
)
def test_masked_float_broadcast_preserves_bits(dtype, lanes, operand, tmp_path):
    # VF scalar captures support FP32. Use typed literals for FP16 and BF16.
    params = "s: pl.Scalar[pl.FP32]" if operand == "s" else ""
    reduction = ""
    if operand == "total":
        reduction = """
        x = pl.reg.load(dst, lanes=64)
        total = pl.reg.reduce_sum(x, mask, reassoc=True)
"""
    function = pl.parse(f"""
@pl.function(type=pl.FunctionType.AIV)
def kernel({params}):
    dst = pl.tile.full([{lanes}], pl.{dtype}, 0)
    with pl.reg_scope():
        mask = pl.reg.active_mask(19, lanes={lanes})
{reduction}
        value = pl.reg.broadcast({operand}, mask, lanes={lanes}, dtype=pl.{dtype})
        written = pl.reg.store(dst, 0, value)
""")
    source = codegen.PTOCodegen().generate_bundle(lower(function), emit_source_loc=False).helpers[0].source
    assert source.count("pto.vmi.vinterpret_cast ") == 2
    assert f"pto.vmi.vreg<{lanes}xui{2048 // lanes}>" in source
    assert "pto.vmi.vor " in source
    assert "pto.vmi.vcvt " not in source
    _compile_reg_helper(source, tmp_path)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("bits", [8, 16, 32])
@pytest.mark.parametrize("masked", [False, True])
def test_squeeze_compute_stream(bits, masked, tmp_path):
    lanes = 2048 // bits
    predicate = ", m" if masked else ""
    function = pl.parse(f"""
@pl.function(type=pl.FunctionType.AIV)
def kernel():
    src = pl.tile.full([{lanes}], pl.INT{bits}, 1)
    dst = pl.tile.full([64], pl.UINT32, 0)
    status = pl.tile.create([8], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        x = pl.reg.load(src, lanes={lanes})
        m = pl.reg.active_mask(17, lanes={lanes})
        state = pl.reg.squeeze_store_init(dst)
        last = pl.reg.duplicate_highest(x{predicate})
        added = pl.reg.add(x, last{predicate})
        shifted = pl.reg.adds(added, 7, m)
        mixed = pl.reg.bitwise_xor(shifted, x{predicate})
        words = pl.reg.interpret_cast(mixed, dtype=pl.UINT32)
        keep = pl.reg.active_mask(13, lanes=64)
        state = pl.reg.squeeze_store_step(state, dst, words, keep)
        written = pl.reg.squeeze_store_flush(state, dst)
        stored = pl.reg.squeeze_store_status(written, status)
        indices = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        selected = pl.reg.gather(written, indices, keep)
        out = pl.reg.store(dst, 0, selected)
""")
    source = codegen.PTOCodegen().generate_bundle(lower(function), emit_source_loc=False).helpers[0].source
    assert "pto.vmi." not in source
    assert 'position = "HIGHEST"' in source
    assert source.index("pto.init_align") < source.index("pto.vdup ") < source.index("pto.vsqz ")
    assert source.index("pto.vstar ") < source.index('pto.sprsts "AR"') < source.index("pto.vgather2 ")
    active = next(line.split(",")[0].strip() for line in source.splitlines() if f"pto.plt_b{bits} " in line)
    for opcode in ("vdup", "vadd", "vadds", "vxor"):
        line = next(line for line in source.splitlines() if f"pto.{opcode} " in line)
        predicate = line.split(", ")[1 if opcode == "vdup" else 2].split()[0]
        if masked or opcode == "vadds":
            assert predicate == active
        else:
            assert f'{predicate} = pto.pset_b{bits} "PAT_ALL"' in source
    llvm = _compile_reg_helper(source, tmp_path)
    for opcode in ("vdupm", "vadd", "vadds", "vxor", "vgather2", "vstur", "vstar"):
        assert f"@llvm.hivm.{opcode}." in llvm or f"@llvm.hivm.{opcode}(" in llvm


@pytest.mark.ptoas_compile
def test_mask_prefix_sum_compiles_in_squeeze_store_scope(tmp_path):
    function = pl.parse("""
@pl.function(type=pl.FunctionType.AIV)
def kernel():
    dst = pl.tile.full([64], pl.UINT32, 0)
    with pl.reg_scope():
        mask = pl.reg.active_mask(17, lanes=64)
        prefix = pl.reg.mask_prefix_sum(mask)
        values = pl.reg.interpret_cast(prefix, dtype=pl.UINT32)
        state = pl.reg.squeeze_store_init(dst)
        state = pl.reg.squeeze_store_step(state, dst, values, mask)
        written = pl.reg.squeeze_store_flush(state, dst)
    consumer = pl.tile.add(written, written)
""")
    artifact = codegen.PTOCodegen().generate_bundle(lower(function), emit_source_loc=False)
    llvm = _compile_reg_helper(artifact.helpers[0].source, tmp_path)
    assert "call <64 x i32> @llvm.hivm.vusqz" in llvm
    assert "@llvm.hivm.vstur" in llvm


@pytest.mark.ptoas_compile
def test_signed_vf_adapter_compiles_with_ptoas(tmp_path):
    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable")
    bundle = codegen.PTOCodegen().generate_bundle(
        lower(frontend("mull", "INT32", "y, second = pl.reg.mull(x, x, m)")), emit_source_loc=False
    )
    # A signed VMI pointer cannot be extracted directly from signless Tile storage.
    assert "pto.castptr %storage" in bundle.caller_source
    path = tmp_path / "caller.pto"
    path.write_text(bundle.caller_source)
    result = subprocess.run(
        [
            compiler,
            str(path),
            "--pto-arch=a5",
            "--pto-level=level3",
            "--pto-backend=emitc",
            "-o",
            str(tmp_path / "caller.cpp"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("bins", [128, 256])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("reverse_captures", [False, True])
def test_histogram_group_mask_and_reinterpret_codegen(bins, dynamic, reverse_captures, tmp_path):
    extra = (
        "dm = pl.reg.create_group_mask(n, num_groups=4, group_size=16)\n"
        "        zero = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)\n"
        "        words = pl.reg.select(dm, words, zero)"
        if dynamic
        else ""
    )
    loads = ["x = pl.reg.load(src, lanes=256)", f"acc = pl.reg.load(dst, offset=768, lanes={bins})"]
    if reverse_captures:
        loads.reverse()
    load_statements = "\n        ".join(loads)
    function = pl.parse(f"""
@pl.function(type=pl.FunctionType.AIV)
def kernel(n: pl.Scalar[pl.INDEX]):
    src = pl.tile.full([256], pl.UINT8, 1)
    dst = pl.tile.full([1024], pl.UINT16, 3)
    with pl.reg_scope():
        {load_statements}
        m = pl.reg.create_group_mask({"n" if dynamic else 7}, num_groups=16, group_size=16)
        h = pl.reg.chist(acc, x, m)
        d = pl.reg.dhist(acc, x, m)
        words = pl.reg.interpret_cast(x, dtype=pl.UINT32)
        {extra}
        halves = pl.reg.interpret_cast(words, dtype=pl.UINT16)
        out = pl.reg.store(dst, value=h)
        out = pl.reg.store(out, offset=256, value=d)
        hm = pl.reg.create_group_mask({"n" if dynamic else 7}, num_groups=8, group_size=16)
        out = pl.reg.store(out, offset=512, value=halves, mask=hm)
    _consumer = pl.tile.add(out, out)
""")
    ir.assert_structural_equal(
        function, pl.parse(python_print(function, format=False)), enable_auto_mapping=True
    )
    bundle = codegen.PTOCodegen().generate_bundle(lower(function), emit_source_loc=False)
    helper = bundle.helpers[0]
    assert helper.parameter_types[0] == "!pto.ptr<ui8, ub>"
    assert helper.parameter_indices[0] == (1 if reverse_captures else 0)
    assert "pto.castptr" in helper.source
    assert helper.source.count("pto.vmi.create_group_mask") == (3 if dynamic else 2)
    for name in ("vchist", "vdhist"):
        assert helper.source.count(f"pto.vmi.{name}") == 1
    assert "num_groups = 16, group_size = 16" in helper.source
    assert "!pto.vmi.vreg<64xui32>" in helper.source
    assert helper.source.count("pto.vmi.vinterpret_cast") == 2
    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable")
    source = tmp_path / "histogram.pto"
    llvm = tmp_path / "histogram.ll"
    source.write_text(helper.source)
    result = subprocess.run(
        [
            compiler,
            str(source),
            *ptoas_flags_for_source(helper.source, emit_llvm=True),
            "-o",
            str(llvm),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "llvm.hivm.chistv2" in llvm.read_text()
    assert "llvm.hivm.dhistv2" in llvm.read_text()


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    "dtype, byte_alias",
    [("FP4E2M1X2", True), ("FP4E1M2X2", True), ("FP8E4M3FN", True), ("FP8E4M3FN", False), ("FP8E5M2", False)],
)
def test_native_encoded_register_decode(dtype, byte_alias, tmp_path):
    packed = dtype.startswith("FP4")
    result = "BF16" if packed else "FP32"
    lanes = 128 if packed else 64
    # Sparse caches carry raw bytes; FP8 can also be loaded directly from GM.
    params = "" if byte_alias else f"input: pl.Tensor[[1, 64], pl.{dtype}]"
    if byte_alias:
        storage = "UINT8" if packed else "INT8"
        load = (
            f"raw = pl.tile.full([1, 64], pl.{storage}, 17)\n"
            f"    src = pl.tile.reinterpret_view(raw, pl.{dtype})"
        )
    else:
        load = "src = pl.tile.load(input, [0, 0], [1, 64], [1, 64], target_memory=pl.Mem.Vec)"
    function = pl.parse(
        f"""@pl.function(type=pl.FunctionType.AIV)
def kernel({params}):
    {load}
    dst = pl.tile.create([{lanes}], pl.{result}, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        x = pl.reg.load(src, lanes=64)
        y = pl.reg.convert(x, dtype=pl.{result})
        out = pl.reg.store(dst, value=y)
    consumer = pl.tile.add(out, out)
"""
    )
    assert isinstance(function, ir.Function)
    printed = python_print(function, format=False)
    ir.assert_structural_equal(function, pl.parse(printed), enable_auto_mapping=True)
    program = lower(function)
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_tile_addr=True, emit_source_loc=False)
    assert len(bundle.helpers) == 1
    source = bundle.helpers[0].source
    assert "pto.vmi.vload" in source and "pto.vmi.vcvt" in source
    if packed:
        assert "!pto.vmi.vreg<64x!pto.bf16x2>" in source
        assert "-> !pto.vmi.vreg<128xbf16>" in source
    lowered = _compile_native_register_source(source, tmp_path)
    assert re.search(r'pto.vlds .*dist = "UNPK4"', lowered)
    assert re.search(r'pto.vcvt .*part = "P0"', lowered)
    assert "pto.vmi." not in lowered


def _compile_native_register_source(source, tmp_path):
    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable")
    path = tmp_path / "native_register.pto"
    output = tmp_path / "native_register.vpto"
    path.write_text(source)
    result = subprocess.run(
        [compiler, str(path), "--pto-arch=a5", "--pto-level=level3", "--emit-vpto", "-o", str(output)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return output.read_text()


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("rows, cols, size", [(16, 512, 17408), (32, 128, 8448)])
def test_bf16_row_plus_one_register_store_and_insert(rows, cols, size, tmp_path):
    # Fill every row of every NZ panel. Offsets count physical BF16 elements;
    # the row pitch includes one extra 32-byte block per panel.
    function = pl.parse(
        f"""@pl.function(type=pl.FunctionType.AIV)
def kernel(row_offset: pl.Scalar[pl.INDEX]):
    src = pl.tile.full([128], pl.FP32, 1)
    nz: pl.Tile[
        [{rows}, {cols}], pl.BF16, pl.Mem.Vec,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                    fractal=512, compact=pl.CompactMode.row_plus_one),
    ] = pl.tile.create([{rows}, {cols}], pl.BF16, target_memory=pl.Mem.Vec)
    l1 = pl.tile.create([{rows * 2}, {cols}], pl.BF16, target_memory=pl.Mem.Mat)
    with pl.reg_scope():
        a = pl.reg.load(src, lanes=64)
        b = pl.reg.load(src, 64, lanes=64)
        b0 = pl.reg.convert(a, dtype=pl.BF16, rounding="R", saturate=False)
        b1 = pl.reg.convert(b, dtype=pl.BF16, rounding="R", saturate=False)
        mask = pl.reg.full_mask(lanes=64)
        for row in pl.hardware_loop({rows}):
            for chunk in pl.hardware_loop({cols // 128}):
                offset = row * 16 + chunk * {128 * (rows + 1)}
                out = pl.reg.store(nz, offset, b0, mask, block_stride={rows + 1})
                out = pl.reg.store(out, offset + {64 * (rows + 1)}, b1, mask, block_stride={rows + 1})
    result = pl.tile.assemble(l1, nz, [row_offset, 0])
"""
    )
    assert isinstance(function, ir.Function)
    printed = python_print(function, format=False)
    ir.assert_structural_equal(function, pl.parse(printed), enable_auto_mapping=True)
    program = lower(function)
    assert re.search(rf"pl.tile.alloc\(pl.Mem.Vec, {size}\)", python_print(program, format=False))
    source = codegen.PTOCodegen().generate(program, emit_tile_addr=True, emit_source_loc=False)
    assert re.search(rf"rows={rows}, cols={cols}, .*compact=2>", source)
    assert source.count("pto.vmi.vstore") == 2
    assert f"arith.constant {rows + 1} : i16" in source
    assert "pto.tinsert" in source
    # The execution ABI separates the VPTO VF from the EmitC tile caller;
    # PTOAS's VPTO tile-template library does not support Vec->Mat TINSERT.
    # Run the production pass pipeline as well, including outlining the VF.
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(
            ir.Program([function], "PaddedNZ", SPAN)
        )
    bundle = codegen.PTOCodegen().generate_bundle(optimized, emit_tile_addr=True, emit_source_loc=False)
    assert len(bundle.helpers) == 1
    lowered = _compile_native_register_source(bundle.helpers[0].source, tmp_path)
    assert re.search(r'pto.vcvt .*part = "EVEN".*rnd = "R".*sat = "NOSAT"', lowered)
    assert "pto.vsstb" in lowered
    assert "pto.tinsert" in bundle.caller_source
    path = tmp_path / "caller.pto"
    output = tmp_path / "caller.cpp"
    path.write_text(bundle.caller_source)
    compiler = find_ptoas_binary()
    assert compiler is not None
    result = subprocess.run(
        [compiler, str(path), "--pto-arch=a5", "--pto-level=level3", "-o", str(output)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    cpp = output.read_text()
    assert "TINSERT(" in cpp
    assert "CompactMode::RowPlusOne" in cpp


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@pytest.mark.parametrize("name", ["gather", "scatter"])
def test_indexed_scalar_base_offset_codegen(name):
    statement = (
        "y = pl.reg.gather(src, indices, m, base_offset=64)"
        if name == "gather"
        else "out = pl.reg.scatter(dst, indices, x, m, base_offset=64)"
    )
    function = frontend(name, "FP32", statement)
    printed = python_print(function, format=False)
    ir.assert_structural_equal(function, pl.parse(printed), enable_auto_mapping=True)
    source = codegen.PTOCodegen().generate(lower(function), emit_source_loc=False)
    assert "reg_indexed_offset_base" in source
    assert source.count("pto.addptr") == 1
    assert source.count(f"pto.vmi.v{name}") == 1
    # Pointer movement must not create a vector add or broadcast of the base.
    assert "pto.vmi.vadds" not in source


def test_dynamic_indexed_scalar_base_codegen():
    function = pl.parse("""
@pl.function(type=pl.FunctionType.AIV)
def kernel(base: pl.Scalar[pl.INDEX]):
    src = pl.tile.full([256], pl.FP32, 1)
    dst = pl.tile.full([256], pl.FP32, 0)
    with pl.reg_scope():
        indices = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        mask = pl.reg.full_mask(lanes=64)
        value = pl.reg.gather(src, indices, mask, base_offset=base)
        out = pl.reg.scatter(dst, indices, value, mask, base_offset=base)
    consumer = pl.tile.add(out, out)
""")
    printed = python_print(function, format=False)
    ir.assert_structural_equal(function, pl.parse(printed), enable_auto_mapping=True)
    source = codegen.PTOCodegen().generate(lower(function), emit_source_loc=False)
    assert source.count("pto.addptr") == 2
    assert "pto.vmi.vadds" not in source
    assert source.count("pto.vmi.vgather") == 1
    assert source.count("pto.vmi.vscatter") == 1


@pytest.mark.ptoas_compile
def test_unmasked_deinterleave_fuses_bf16_load_and_grouped_reduction(tmp_path):
    # Omitting the mask makes every lane active. This all-active chain must
    # compile through PTOAS without an interleave_zero operation and retain
    # the paired-load and EVEN/ODD conversion fusion opportunities.
    function = pl.parse("""
@pl.function(type=pl.FunctionType.AIV)
def kernel():
    src = pl.tile.full([256], pl.BF16, 1)
    dst = pl.tile.full([128], pl.FP32, 0)
    with pl.reg_scope():
        first = pl.reg.load(src, offset=0, lanes=128)
        second = pl.reg.load(src, offset=128, lanes=128)
        even, odd = pl.reg.dintlv(first, second)
        x = pl.reg.convert(even, dtype=pl.FP32)
        y = pl.reg.convert(odd, dtype=pl.FP32)
        mask = pl.reg.full_mask(lanes=128)
        mx = pl.reg.abs(x, mask)
        my = pl.reg.abs(y, mask)
        mag = pl.reg.maximum(mx, my, mask)
        maximum = pl.reg.reduce_max(mag, mask, group_size=16)
        spread = pl.reg.group_broadcast(maximum, lanes=128)
        out = pl.reg.store(dst, value=spread)
    consumer = pl.tile.add(out, out)
""")
    source = codegen.PTOCodegen().generate(lower(function), emit_source_loc=False)
    assert "interleave_zero" not in source
    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable")
    path = tmp_path / "deinterleave.pto"
    output = tmp_path / "deinterleave.vpto"
    path.write_text(source)
    result = subprocess.run(
        [compiler, str(path), "--pto-arch=a5", "--pto-level=level3", "--emit-vpto", "-o", str(output)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    lowered = output.read_text()
    assert lowered.count('"DINTLV_B16"') == 1
    assert lowered.count('part = "EVEN"') == 2
    assert lowered.count('part = "ODD"') == 2
    assert lowered.count("pto.vcgmax") == 1


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("kind", ["scale_pairs", "float_payload"])
def test_compact_scale_packing_and_float_payload_interleave(kind, tmp_path):
    # vselr does not accept compact exponent vectors in PTOAS 0.72. These
    # same-source unmasked deinterleaves preserve the low four packed pairs
    # using only supported logical operations. For payloads, interleave before
    # FP8 conversion: interleave_store over two logical 128-byte vectors has no
    # registered layout relation in the pinned PTOAS.
    bodies = {
        "scale_pairs": """
    dst = pl.tile.full([128], pl.UINT16, 0)
    with pl.reg_scope():
        exp = pl.reg.index_gen(0, lanes=8, dtype=pl.INT32)
        even, odd = pl.reg.dintlv(exp, exp)
        mask = pl.reg.full_mask(lanes=8)
        odd_shift = pl.reg.shift_lefts(odd, 8, mask)
        packed = pl.reg.bitwise_or(even, odd_shift, mask)
        halves = pl.reg.interpret_cast(packed, dtype=pl.UINT16)
        pairs, unused = pl.reg.dintlv(halves, halves)
        lane = pl.reg.index_gen(0, lanes=16, dtype=pl.UINT16)
        full = pl.reg.full_mask(lanes=16)
        offsets = pl.reg.shift_lefts(lane, 4, full)
        first_four = pl.reg.active_mask(4, lanes=16)
        out = pl.reg.scatter(dst, offsets, pairs, first_four)
    consumer = pl.tile.add(out, out)
""",
        "float_payload": """
    src = pl.tile.full([256], pl.BF16, 1)
    dst = pl.tile.full([256], pl.INT8, 0)
    with pl.reg_scope():
        first = pl.reg.load(src, offset=0, lanes=128)
        second = pl.reg.load(src, offset=128, lanes=128)
        even, odd = pl.reg.dintlv(first, second)
        x = pl.reg.convert(even, dtype=pl.FP32)
        y = pl.reg.convert(odd, dtype=pl.FP32)
        lo, hi = pl.reg.intlv(x, y)
        ql = pl.reg.convert(lo, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
        qh = pl.reg.convert(hi, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
        bl = pl.reg.interpret_cast(ql, dtype=pl.INT8)
        bh = pl.reg.interpret_cast(qh, dtype=pl.INT8)
        updated = pl.reg.store(dst, offset=0, value=bl)
        out = pl.reg.store(updated, offset=128, value=bh)
    consumer = pl.tile.add(out, out)
""",
    }
    function = pl.parse("@pl.function(type=pl.FunctionType.AIV)\ndef kernel():\n" + bodies[kind])
    source = codegen.PTOCodegen().generate(lower(function), emit_source_loc=False)
    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable")
    path = tmp_path / f"{kind}.pto"
    output = tmp_path / f"{kind}.vpto"
    path.write_text(source)
    result = subprocess.run(
        [compiler, str(path), "--pto-arch=a5", "--pto-level=level3", "--emit-vpto", "-o", str(output)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    lowered = output.read_text()
    assert "pto.vmi." not in lowered
    if kind == "scale_pairs":
        assert lowered.count("pto.vdintlv") == 2
        assert lowered.count("pto.vscatter") == 1
    else:
        assert lowered.count('"DINTLV_B16"') == 1
        assert lowered.count("pto.vcvt") == 4
