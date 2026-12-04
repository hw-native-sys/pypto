# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""SIMT pointer ABI, physical addressing and module reachability from explicit IR."""

import ctypes
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import textwrap

import pytest
from pypto import DataType, backend, codegen, ir, passes
from pypto.backend import pto_backend
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.ir.op import simt
from pypto.language.parser import parse_program
from pypto.language.parser.diagnostics import UnsupportedFeatureError

SPAN = ir.Span.unknown()


@pytest.fixture(autouse=True)
def a5_backend():
    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend950)
    yield
    backend.reset_for_testing()


def make_copy(*, stride: int | ir.Var = 32, dtype=DataType.FP32, dims=(32, 2, 1), repeats=1, ub_source=False):
    """Logical rows have 17 elements; physical rows deliberately have padding."""
    plain = (
        ir.TileType([2, 32], dtype, memory_space=ir.MemorySpace.Vec)
        if ub_source
        else ir.TensorType([2, 17], dtype)
    )
    a = ir.Var("a", plain, SPAN)
    b = ir.Var("b", ir.TensorType([2, 32], dtype) if ub_source else plain, SPAN)
    n = ir.Var("n", ir.ScalarType(DataType.INT32), SPAN)
    x, y = (ir.Var(name, ir.ScalarType(DataType.INT32), SPAN) for name in ("x", "y"))
    value = ir.Var("value", ir.ScalarType(dtype), SPAN)
    helper = ir.Function(
        "copy",
        [a, (b, ir.ParamDirection.InOut), n],
        [],
        ir.SeqStmts(
            [
                ir.AssignStmt(x, simt.thread_idx(ir.SimtAxis.X), SPAN),
                ir.AssignStmt(y, simt.thread_idx(ir.SimtAxis.Y), SPAN),
                ir.IfStmt(
                    ir.Lt(x, n, DataType.BOOL, SPAN),
                    ir.ControlFlowBody(
                        ir.SeqStmts(
                            [
                                ir.AssignStmt(value, simt.load(a, [y, x]), SPAN),
                                ir.EvalStmt(simt.store(b, [y, x], value), SPAN),
                            ],
                            SPAN,
                        ),
                        [],
                        SPAN,
                    ),
                    ir.ControlFlowBody(SPAN),
                    [],
                    SPAN,
                ),
            ],
            SPAN,
        ),
        SPAN,
        ir.FunctionType.SIMT,
    )
    view = ir.TensorView(stride=[stride, 1], layout=ir.TensorLayout.ND)
    actual = (
        ir.TileType(
            [2, 32],
            dtype,
            memory_space=ir.MemorySpace.Vec,
            tile_view=ir.TileView(
                valid_shape=[2, 17], stride=[stride, 1], start_offset=ir.ConstInt(8, DataType.INDEX, SPAN)
            ),
        )
        if ub_source
        else ir.TensorType([2, 17], dtype, tensor_view=view)
    )
    src = ir.Var("src", actual, SPAN)
    dst = ir.Var("dst", ir.TensorType([2, 32], dtype, tensor_view=view) if ub_source else actual, SPAN)
    valid = ir.Var("valid", n.type, SPAN)
    parameters = [src, (dst, ir.ParamDirection.InOut), valid]
    if isinstance(stride, ir.Var):
        parameters.append(stride)
    statements = []
    for i in range(repeats):
        result = ir.Var(f"updated{i}", dst.type, SPAN)
        statements.append(
            ir.SimtLaunchStmt(
                ir.GlobalVar("copy"),
                [ir.ConstInt(d, DataType.INT32, SPAN) for d in dims],
                [src, dst, valid],
                [result],
                [1],
                SPAN,
            )
        )
        dst = result
    kernel = ir.Function(
        "kernel",
        parameters,
        [dst.type],
        ir.SeqStmts([*statements, ir.ReturnStmt([dst], SPAN)], SPAN),
        SPAN,
        ir.FunctionType.AIV,
    )
    return passes.specialize_simt_helpers()(ir.Program([helper, kernel], "Copy", SPAN))


def test_gm_bundle_preserves_native_abi_and_physical_stride():
    bundle = codegen.PTOCodegen().generate_bundle(make_copy(), emit_source_loc=False)
    assert len(bundle.helpers) == 1
    helper = bundle.helpers[0]
    assert bundle.entry_helpers == {"kernel": [helper.symbol]}
    assert helper.kind == "simt"
    assert helper.parameter_types == ["!pto.ptr<f32, gm>", "!pto.ptr<f32, gm>", "i32"]
    assert helper.capture_base_indices == [0, 1, -1]
    assert helper.parameter_effects == ["read", "readwrite", "none"]
    assert "pto.get_tid_y" in helper.source
    assert "arith.constant 32 : index" in helper.source
    assert "arith.constant 17 : index" not in helper.source
    assert "pto.ldg" in helper.source and "pto.stg" in helper.source
    assert "pto.tload" not in helper.source and ", ub>" not in helper.source
    assert "pto.simt_max_threads = 64 : i32" in helper.source
    assert 'pto.ptodsl.subkernel_helper = "simd"' in bundle.caller_source
    assert 'pto.tileop.effects = ["read", "readwrite", "none"]' in bundle.caller_source


def test_dynamic_stride_is_captured_by_value():
    stride = ir.Var("row_stride", ir.ScalarType(DataType.INDEX), SPAN)
    # Explicit IR permits metadata to name a later parameter. The text parser
    # resolves annotations in declaration order, so use binary roundtrip here.
    with passes.PassContext([]):
        program = make_copy(stride=stride)
    ir.assert_structural_equal(program, ir.deserialize(ir.serialize(program)), enable_auto_mapping=True)
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    helper = bundle.helpers[0]
    assert helper.parameter_types[-1] == "index"
    assert "arith.muli" in helper.source and ", %arg3 : index" in helper.source
    assert helper.parameter_effects[-1] == "none"


def test_ub_view_uses_physical_stride_and_origin_once():
    program = passes.init_mem_ref()(make_copy(ub_source=True))
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False)
    helper = bundle.helpers[0]
    assert helper.parameter_types[:2] == ["!pto.ptr<f32, ub>", "!pto.ptr<f32, gm>"]
    assert "pto.tile_buf_addr" in bundle.caller_source
    assert "pto.load" in helper.source and "pto.stg" in helper.source
    assert "pto.ldg" not in helper.source
    assert "arith.constant 32 : index" in helper.source
    assert "arith.constant 17 : index" not in helper.source
    assert "arith.constant 8 : index" in helper.source
    # The adapter passes the allocation base; only the native body adds origin.
    assert "pto.addptr" not in bundle.caller_source


def test_repeated_launches_share_one_helper_and_preserve_results():
    program = make_copy(repeats=2)
    generator = codegen.PTOCodegen()
    bundle = generator.generate_bundle(program, emit_source_loc=False)
    assert len(bundle.helpers) == 1
    assert bundle.entry_helpers == {"kernel": [bundle.helpers[0].symbol]}
    assert bundle.caller_source.count("func.call @" + bundle.helpers[0].adapter_symbol) == 2
    combined = generator.generate(program, emit_source_loc=False)
    assert combined.count("pto.simt_launch @") == 2
    assert combined.count("attributes {pto.simt_entry,") == 1
    assert "__pypto_simt_" not in combined


@pytest.mark.parametrize("shared", [True, False])
def test_multi_entry_bundle_records_simt_ownership_on_cache_hits(shared):
    # Low-level bundle metadata must cover every entry even though the
    # executable Python backend still rejects grouped SIMT execution.
    program = make_copy(repeats=2)
    kernel = program.get_function("kernel")
    assert kernel is not None and isinstance(kernel.body, ir.SeqStmts)
    launch = kernel.body.stmts[0]
    assert isinstance(launch, ir.SimtLaunchStmt)
    helper = program.get_function(launch.callee.name)
    assert helper is not None
    other = ir.Function(
        "other_copy",
        list(zip(helper.params, helper.param_directions, strict=True)),
        helper.return_types,
        helper.body,
        SPAN,
        ir.FunctionType.SIMT,
        attrs=helper.attrs,
    )
    peer_launch = ir.SimtLaunchStmt(
        launch.callee if shared else ir.GlobalVar(other.name),
        launch.block_dims,
        launch.args,
        [ir.Var(f"peer_result_{i}", result.type, SPAN) for i, result in enumerate(launch.results)],
        launch.result_param_indices,
        SPAN,
    )
    peer = ir.Function(
        "peer",
        list(zip(kernel.params, kernel.param_directions, strict=True)),
        [],
        ir.SeqStmts([peer_launch, launch], SPAN),
        SPAN,
        ir.FunctionType.AIV,
    )
    cube = ir.Function("cube", [], [], ir.SeqStmts([], SPAN), SPAN, ir.FunctionType.AIC)
    functions = [*program.functions.values(), other, peer, cube]
    multi = ir.Program(functions, "MultiEntry", SPAN)
    generator = codegen.PTOCodegen()
    bundle = generator.generate_bundle(multi, emit_source_loc=False)
    assert len(bundle.helpers) == (1 if shared else 2)
    expected = {
        "cube": [],
        "kernel": [bundle.helpers[0].symbol],
        # For distinct helpers, this entry uses them in the opposite order to
        # bundle emission. Ownership follows local use order, not artifact order.
        "peer": [bundle.helpers[0].symbol]
        if shared
        else [bundle.helpers[1].symbol, bundle.helpers[0].symbol],
    }
    assert bundle.entry_helpers == expected
    assert list(bundle.entry_helpers) == sorted(expected)
    # Helper definitions (including the unused one) are not caller entries.
    # A cache hit creates another dependency, never a duplicate artifact.
    for artifact in bundle.helpers:
        assert bundle.caller_source.count(f"func.func private @{artifact.symbol}(") == 1
        assert artifact.source.count(f"func.func @{artifact.symbol}(") == 1
    generator.generate(multi, emit_source_loc=False)
    again = generator.generate_bundle(multi, emit_source_loc=False)
    assert again.entry_helpers == bundle.entry_helpers == expected
    assert again.caller_source == bundle.caller_source
    assert [artifact.source for artifact in again.helpers] == [artifact.source for artifact in bundle.helpers]


@pytest.mark.parametrize(
    "threads,registers",
    [(1, 128), (256, 128), (257, 64), (512, 64), (513, 32), (1024, 32), (1025, 16), (2048, 16)],
)
def test_specialized_resource_annotations(threads, registers):
    helper = codegen.PTOCodegen().generate_bundle(make_copy(dims=(threads, 1, 1))).helpers[0]
    assert f"pto.simt_max_threads = {threads} : i32" in helper.source
    assert f"pto.simt_max_regs = {registers} : i32" in helper.source


def test_python_backend_keeps_only_reachable_helpers(tmp_path):
    files = pto_backend.generate(make_copy(repeats=2), str(tmp_path), skip_ptoas=True)
    kernels = [source for name, source in files.items() if name.endswith(".pto")]
    assert len(kernels) == 1
    assert kernels[0].count("pto.simt_launch @") == 2
    assert "func.func @copy_simt_0" in kernels[0]
    assert "func.func @copy(" not in kernels[0]
    assert len([name for name in files if name.endswith(".pto")]) == 1


def test_unused_simt_definition_does_not_select_vpto():
    program = make_copy()
    empty = ir.Function("empty", [], [], ir.SeqStmts([], SPAN), SPAN, ir.FunctionType.AIV)
    helper = program.get_function("copy")
    assert helper is not None
    source = codegen.PTOCodegen().generate(ir.Program([helper, empty], "Unused", SPAN))
    assert "pto.backend" not in source
    assert "pto.simt_entry" not in source


def test_unsupported_fp8_storage_fails_before_native_compilation():
    with pytest.raises(ValueError, match="SIMT.*supports"):
        codegen.PTOCodegen().generate_bundle(make_copy(dtype=DataType.FP8E4M3FN))


def test_grouped_simt_execution_remains_rejected():
    program = make_copy()
    cube = ir.Function("cube", [], [], ir.SeqStmts([], SPAN), SPAN, ir.FunctionType.AIC)
    with pytest.raises(ValueError, match="SIMT execution does not yet support grouped functions"):
        pto_backend._generate_pto_bundle(
            ir.Program([*program.functions.values(), cube], "MixedSimt", SPAN),
            skip_ptoas=False,
            memory_planner=passes.MemoryPlanner.PYPTO,
            emit_source_loc=False,
            is_group=True,
        )


def scalar_program(body, dtype="INT32", *, preamble="", scalar_dtype="INT32"):
    program = parse_program(f"""
{preamble}
@pl.program
class Scalars:
    @pl.function(type=pl.FunctionType.SIMT)
    def helper(self, dst: pl.InOut[pl.Tensor[[1, 128], pl.{dtype}]], n: pl.Scalar[pl.{scalar_dtype}]):
{textwrap.indent(textwrap.dedent(body).strip(), "        ")}

    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, dst: pl.InOut[pl.Tensor[[1, 128], pl.{dtype}]], n: pl.Scalar[pl.{scalar_dtype}]):
        updated = pl.simt.launch(self.helper, dst, n, block_dims=(128, 1, 1), result_param_indices=(0,))
        return updated
""")
    return passes.specialize_simt_helpers()(passes.convert_to_ssa()(program))


@pytest.mark.parametrize(
    "query,operation",
    [
        (f"{query}(axis=pl.SimtAxis.{axis.upper()})", f"{operation}_{axis}")
        for query, operation in [
            ("thread_idx", "get_tid"),
            ("block_idx", "get_block_idx"),
            ("block_dim", "get_block_dim"),
            ("grid_dim", "get_grid_dim"),
        ]
        for axis in ("x", "y", "z")
    ]
    + [("lane_id()", "get_laneid")],
)
def test_queries(query, operation):
    program = scalar_program(f"value = pl.simt.{query}\npl.simt.store(dst, [0, 0], value)")
    source = codegen.PTOCodegen().generate_bundle(program).helpers[0].source
    assert f"pto.{operation} : i32" in source


def test_signed_division_modulo_and_structured_loops():
    program = scalar_program("""
        x = pl.simt.thread_idx(axis=pl.SimtAxis.X)
        total = pl.const(0, pl.INT32)
        for i in pl.range(3):
            total = total + n // pl.const(3, pl.INT32)
        j = pl.const(0, pl.INT32)
        while j < 2:
            total = total + n % pl.const(3, pl.INT32)
            j = j + pl.const(1, pl.INT32)
        pl.simt.store(dst, [0, x], total)
    """)
    source = codegen.PTOCodegen().generate_bundle(program).helpers[0].source
    assert "scf.for" in source and "scf.while" in source
    assert "iter_args" in source and "scf.yield" in source
    assert "arith.floordivsi" in source and "arith.remsi" in source
    assert "arith.select" in source  # Negative remainders need floor correction.


def test_nan_inequality_and_gm_cache_policies():
    program = scalar_program(
        """
        x = pl.simt.thread_idx(axis=pl.SimtAxis.X)
        value = pl.simt.load(dst, [0, x], l1cache="uncache", l2cache="nmpref")
        if value != value:
            pl.simt.store(dst, [0, x], pl.const(0.0, pl.FP32), l2cache="napi")
    """,
        dtype="FP32",
    )
    source = codegen.PTOCodegen().generate_bundle(program).helpers[0].source
    assert "arith.cmpf une" in source
    assert "l1cache(uncache) l2cache(nmpref)" in source
    assert "l2cache(napi)" in source


def test_early_return_has_an_actionable_error():
    program = scalar_program("""
        if n == 0:
            return
        pl.simt.store(dst, [0, 0], n)
    """)
    with pytest.raises(ValueError, match="early return; predicate the body"):
        codegen.PTOCodegen().generate_bundle(program)


@pytest.mark.parametrize("dtype,predicate", [("INT32", "arith.cmpi ne"), ("FP32", "arith.cmpf une")])
def test_numeric_bool_conversion_compares_with_zero(dtype, predicate):
    program = scalar_program(
        """
        value = pl.simt.load(dst, [0, 0])
        truth = pl.cast(value, pl.BOOL)
        if truth:
            pl.simt.store(dst, [0, 1], value)
    """,
        dtype=dtype,
    )
    source = codegen.PTOCodegen().generate_bundle(program).helpers[0].source
    assert predicate in source
    assert "arith.trunci" not in source and "arith.fptosi" not in source


@pytest.mark.parametrize("dtype,exponent", [("FP32", "2.0"), ("INT32", "2")])
def test_runtime_scalar_power_is_rejected(dtype, exponent):
    # A nonconstant base survives Simplify. The generic visitor used to leave
    # the exponent as the result, silently storing 2 instead of the square.
    program = scalar_program(
        f"""
        value = pl.simt.load(dst, [0, 0])
        squared = value ** pl.const({exponent}, pl.{dtype})
        pl.simt.store(dst, [0, 0], squared)
        """,
        dtype=dtype,
    )
    with pytest.raises(ValueError, match="SIMT scalar exponentiation.*explicit multiplication"):
        codegen.PTOCodegen().generate_bundle(program)


@pytest.mark.parametrize(
    "shape,layout,expected",
    [
        ([3, 4], ir.TensorLayout.DN, [1, 3]),
        ([2, 3, 4], ir.TensorLayout.DN, [12, 1, 3]),
        ([2, 3, 4, 5], ir.TensorLayout.DN, [60, 20, 1, 4]),
        ([2, 3, 4], ir.TensorLayout.ND, [12, 4, 1]),
    ],
)
def test_tensor_fallback_strides_keep_batch_axes_outermost(shape, layout, expected):
    # Deliberately bypass MaterializeTensorStrides: generate_bundle accepts
    # specialized IR directly and must agree with the caller's tensor view.
    tensor = ir.TensorType(shape, DataType.FP32, tensor_view=ir.TensorView(layout=layout))
    src = ir.Var("src", tensor, SPAN)
    indices = [ir.Var(f"i{i}", ir.ScalarType(DataType.INDEX), SPAN) for i in range(len(shape))]
    helper = ir.Function(
        "read", [src, *indices], [], ir.EvalStmt(simt.load(src, indices), SPAN), SPAN, ir.FunctionType.SIMT
    )
    args = [ir.Var("arg", tensor, SPAN), *[ir.Var(v.name_hint, v.type, SPAN) for v in indices]]
    launch = ir.SimtLaunchStmt(
        ir.GlobalVar("read"), [ir.ConstInt(1, DataType.INT32, SPAN)] * 3, [*args], [], [], SPAN
    )
    caller = ir.Function("kernel", args, [], launch, SPAN, ir.FunctionType.AIV)
    program = passes.specialize_simt_helpers()(ir.Program([helper, caller], "Strides", SPAN))
    source = codegen.PTOCodegen().generate_bundle(program).helpers[0].source
    constants = {
        int(value): name for name, value in re.findall(r"(%\w+) = arith.constant (\d+) : index", source)
    }
    for axis, stride in enumerate(expected):
        assert f"arith.muli %arg{axis + 1}, {constants[stride]} : index" in source


@pytest.mark.parametrize("emit_tile_addr", [False, True])
@pytest.mark.parametrize("valid", [(8, 16), (16, 32)])
def test_simt_borrows_partial_tpop_with_unchanged_physical_pitch(emit_tile_addr, valid):
    """A validity-only TPOP reshape keeps the dense 32-element physical row pitch."""
    rows, cols = valid
    program = parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.SIMT)
    def read(self, src: pl.Tile[[16, 32], pl.FP32, pl.Mem.Vec],
             dst: pl.InOut[pl.Tensor[[1, 1], pl.FP32]]):
        value = pl.simt.load(src, [1, 0])
        pl.simt.store(dst, [0, 0], value)

    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, dst: pl.InOut[pl.Tensor[[1, 1], pl.FP32]]):
        popped: pl.Tile[[16, 32], pl.FP32, pl.Mem.Vec,
                        pl.TileView(valid_shape=[{rows}, {cols}])] = pl.tpop_from_aic(split=0)
        result = pl.simt.launch(self.read, popped, dst,
                               block_dims=(1, 1, 1), result_param_indices=(1,))
        pl.tfree_to_aic(popped)
        return result
""")
    program = passes.init_mem_ref()(passes.specialize_simt_helpers()(passes.convert_to_ssa()(program)))
    program = passes.stamp_tfree_split()(program)
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_tile_addr=emit_tile_addr)
    assert "func.call @__pypto_simt_" in bundle.caller_source
    assert "pto.tpop_from_aic" in bundle.caller_source
    assert "pto.tfree_from_aic" in bundle.caller_source
    if valid == (8, 16):
        assert "tpop_logical" in bundle.caller_source
    assert "pto.load" in bundle.helpers[0].source
    assert "arith.constant 32 : index" in bundle.helpers[0].source


@pytest.mark.parametrize("offset", [0, 8])
@pytest.mark.parametrize("alias_depth", [0, 1, 2])
@pytest.mark.parametrize("local_tile,emit_tile_addr", [(False, True), (True, False), (True, True)])
@pytest.mark.parametrize("materialized", [False, True])
def test_borrowed_ub_slice_requires_materialization(
    offset, alias_depth, local_tile, emit_tile_addr, materialized
):
    # A [4, 32] window of [4, 64] retains row pitch 64. Its specialized
    # TileType has no stride, so deriving pitch 32 from shape would misread it.
    # Local aliases get separate alloc_tile handles with emit_tile_addr=True;
    # unlike parameter aliases, they must be traced through IR provenance.
    aliases = ["window", *[f"borrowed{i}" for i in range(alias_depth)]]
    alias_stmt = "\n        ".join(f"{right} = {left}" for left, right in zip(aliases, aliases[1:]))
    source_param = (
        "input: pl.Tensor[[4, 64], pl.FP32]" if local_tile else "src: pl.Tile[[4, 64], pl.FP32, pl.Mem.Vec]"
    )
    source_stmt = "src = pl.tile.load(input, [0, 0], [4, 64], target_memory=pl.Mem.Vec)" if local_tile else ""
    window = (
        f"pl.tile.extract(src, 0, {offset}, [4, 32], target_memory=pl.Mem.Vec)"
        if materialized
        else f"pl.tile.slice(src, [4, 32], [0, {offset}])"
    )
    program = parse_program(f"""
@pl.program
class Sliced:
    @pl.function(type=pl.FunctionType.SIMT)
    def read(self, src: pl.Tile[[4, 32], pl.FP32, pl.Mem.Vec],
             dst: pl.InOut[pl.Tensor[[1, 1], pl.FP32]]):
        value = pl.simt.load(src, [1, 0])
        pl.simt.store(dst, [0, 0], value)

    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, {source_param},
               dst: pl.InOut[pl.Tensor[[1, 1], pl.FP32]]):
        {source_stmt}
        window = {window}
        {alias_stmt}
        result = pl.simt.launch(self.read, {aliases[-1]}, dst,
                               block_dims=(1, 1, 1), result_param_indices=(1,))
        return result
""")
    program = passes.init_mem_ref()(passes.specialize_simt_helpers()(passes.convert_to_ssa()(program)))
    if local_tile and emit_tile_addr:
        program = passes.allocate_memory_addr()(passes.flatten_tile_nd_to_2d()(program))
    if materialized:
        bundle = codegen.PTOCodegen().generate_bundle(program, emit_tile_addr=emit_tile_addr)
        assert "pto.textract" in bundle.caller_source
        assert "pto.load" in bundle.helpers[0].source
    else:
        with pytest.raises(ValueError, match="SIMT cannot borrow a Tile view.*tile.extract"):
            codegen.PTOCodegen().generate_bundle(program, emit_tile_addr=emit_tile_addr)


@pytest.mark.parametrize("view_op", ["reshape", "reinterpret_view"])
@pytest.mark.parametrize("alias", [False, True])
@pytest.mark.parametrize("emit_tile_addr", [False, True])
@pytest.mark.parametrize("offset", [0, 8])
def test_borrowed_reshaped_ub_slice_is_rejected(view_op, alias, emit_tile_addr, offset):
    # Fixed-address reshape/reinterpret can reuse an alloc_tile without emitting
    # treshape. The view still has the sliced parent's pitch: logical [0, 32]
    # names parent [1, offset], not parent [0, offset + 32].
    dtype = "FP32" if view_op == "reshape" else "INT32"
    view = (
        "pl.tile.reshape(window, [2, 64])"
        if view_op == "reshape"
        else "pl.tile.reinterpret_view(window, pl.INT32, shape=[2, 64])"
    )
    alias_stmt = "borrowed = view" if alias else ""
    argument = "borrowed" if alias else "view"
    program = parse_program(f"""
@pl.program
class Reshaped:
    @pl.function(type=pl.FunctionType.SIMT)
    def read(self, src: pl.Tile[[2, 64], pl.{dtype}, pl.Mem.Vec],
             dst: pl.InOut[pl.Tensor[[1, 1], pl.{dtype}]]):
        value = pl.simt.load(src, [0, 32])
        pl.simt.store(dst, [0, 0], value)

    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, input: pl.Tensor[[4, 64], pl.FP32],
               dst: pl.InOut[pl.Tensor[[1, 1], pl.{dtype}]]):
        src = pl.tile.load(input, [0, 0], [4, 64], target_memory=pl.Mem.Vec)
        window = pl.tile.slice(src, [4, 32], [0, {offset}])
        view = {view}
        {alias_stmt}
        result = pl.simt.launch(self.read, {argument}, dst,
                               block_dims=(1, 1, 1), result_param_indices=(1,))
        return result
""")
    program = passes.init_mem_ref()(passes.specialize_simt_helpers()(passes.convert_to_ssa()(program)))
    if emit_tile_addr:
        program = passes.allocate_memory_addr()(passes.flatten_tile_nd_to_2d()(program))
    with pytest.raises(ValueError, match="SIMT cannot borrow a Tile view.*tile.extract"):
        codegen.PTOCodegen().generate_bundle(program, emit_tile_addr=emit_tile_addr)


def prepare_control_flow_storage(program, reuse):
    program = passes.convert_to_ssa()(program)
    program = passes.specialize_simt_helpers()(program)
    program = passes.init_mem_ref()(program)
    program = passes.flatten_tile_nd_to_2d()(program)
    if reuse:
        program = passes.memory_reuse()(program)
    return passes.allocate_memory_addr()(program)


@pytest.mark.parametrize("view_branch", ["none", "then", "else", "both"])
@pytest.mark.parametrize("forward", ["direct", "nested", "loop"])
@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("offset", [0, 8])
def test_conditional_tile_views_require_materialization(view_branch, forward, reuse, offset):
    # The addressed phi may share the then branch's strided storage while
    # having a fresh, unmarked SSA handle. Either branch can introduce a view.
    def window(source, branch):
        if view_branch in (branch, "both"):
            return f"pl.tile.slice({source}, [4, 32], [0, {offset}])"
        return f"pl.tile.extract({source}, 0, {offset}, [4, 32], target_memory=pl.Mem.Vec)"

    forwarding = {
        "direct": "forwarded = selected",
        "nested": """
        if n > 1:
            forwarded = pl.yield_(selected)
        else:
            forwarded = pl.yield_(selected)
        """,
        "loop": """
        for i, (carry,) in pl.range(n, init_values=(selected,)):
            forwarded = pl.yield_(carry)
        """,
    }[forward]
    forwarding = textwrap.indent(textwrap.dedent(forwarding).strip(), "        ")
    program = parse_program(f"""
@pl.program
class Conditional:
    @pl.function(type=pl.FunctionType.SIMT)
    def read(self, src: pl.Tile[[4, 32], pl.FP32, pl.Mem.Vec],
             dst: pl.InOut[pl.Tensor[[1, 1], pl.FP32]]):
        value = pl.simt.load(src, [1, 0])
        pl.simt.store(dst, [0, 0], value)

    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, a: pl.Tensor[[4, 64], pl.FP32], b: pl.Tensor[[4, 64], pl.FP32],
               dst: pl.InOut[pl.Tensor[[1, 1], pl.FP32]], n: pl.Scalar[pl.INT32]):
        left = pl.tile.load(a, [0, 0], [4, 64], target_memory=pl.Mem.Vec)
        right = pl.tile.load(b, [0, 0], [4, 64], target_memory=pl.Mem.Vec)
        if n > 0:
            then_window = {window("left", "then")}
            selected = pl.yield_(then_window)
        else:
            else_window = {window("right", "else")}
            selected = pl.yield_(else_window)
{forwarding}
        result = pl.simt.launch(self.read, forwarded, dst,
                               block_dims=(1, 1, 1), result_param_indices=(1,))
        return result
""")
    if reuse and offset == 0 and view_branch == "then":
        # YieldFixup already rejects this mixed view/materialized destination
        # before codegen. Keep that earlier fail-closed boundary covered too.
        with pytest.raises(ValueError, match="cannot reconcile ambiguous views of one destination"):
            prepare_control_flow_storage(program, reuse)
        return
    program = prepare_control_flow_storage(program, reuse)
    if view_branch == "none":
        bundle = codegen.PTOCodegen().generate_bundle(program)
        assert "scf.if" in bundle.caller_source
        assert "pto.textract" in bundle.caller_source
        assert "pto.load" in bundle.helpers[0].source
    else:
        with pytest.raises(ValueError, match="SIMT cannot borrow a Tile view.*tile.extract"):
            codegen.PTOCodegen().generate_bundle(program)


@pytest.mark.parametrize("loop", ["for", "while"])
@pytest.mark.parametrize("materialized", [False, True])
@pytest.mark.parametrize("reuse", [False, True])
def test_loop_backedge_tile_view_requires_materialization(loop, materialized, reuse):
    # The init value is dense. A later iteration can replace it with a view,
    # so checking only the iter_arg's init chain cannot prove the result safe.
    window = (
        "pl.tile.extract(src, 0, 8, [4, 32], target_memory=pl.Mem.Vec)"
        if materialized
        else "pl.tile.slice(src, [4, 32], [0, 8])"
    )
    loop_body = (
        f"for i in pl.range(n):\n    carried = {window}"
        if loop == "for"
        else (
            f"i = pl.const(0, pl.INT32)\nwhile i < n:\n    carried = {window}\n"
            "    i = i + pl.const(1, pl.INT32)"
        )
    )
    program = parse_program(f"""
@pl.program
class Backedge:
    @pl.function(type=pl.FunctionType.SIMT)
    def read(self, src: pl.Tile[[4, 32], pl.FP32, pl.Mem.Vec],
             dst: pl.InOut[pl.Tensor[[1, 1], pl.FP32]]):
        value = pl.simt.load(src, [1, 0])
        pl.simt.store(dst, [0, 0], value)

    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, a: pl.Tensor[[4, 64], pl.FP32],
               dst: pl.InOut[pl.Tensor[[1, 1], pl.FP32]], n: pl.Scalar[pl.INT32]):
        src = pl.tile.load(a, [0, 0], [4, 64], target_memory=pl.Mem.Vec)
        carried = pl.tile.extract(src, 0, 0, [4, 32], target_memory=pl.Mem.Vec)
{textwrap.indent(loop_body, "        ")}
        result = pl.simt.launch(self.read, carried, dst,
                               block_dims=(1, 1, 1), result_param_indices=(1,))
        return result
""")
    program = prepare_control_flow_storage(program, reuse)
    if materialized:
        bundle = codegen.PTOCodegen().generate_bundle(program)
        assert f"scf.{loop}" in bundle.caller_source
        assert "pto.load" in bundle.helpers[0].source
    else:
        with pytest.raises(ValueError, match="SIMT cannot borrow a Tile view.*tile.extract"):
            codegen.PTOCodegen().generate_bundle(program)


@pytest.mark.parametrize("dtype", ["FP32", "INT32"])
@pytest.mark.parametrize("emit_tile_addr", [False, True])
@pytest.mark.parametrize("target_view", [False, True])
@pytest.mark.parametrize("source_view", [False, True])
@pytest.mark.parametrize("conditional", [False, True])
def test_assemble_inherits_destination_provenance(
    dtype, emit_tile_addr, target_view, source_view, conditional
):
    target = (
        "pl.tile.slice(parent, [4, 32], [0, 8])"
        if target_view
        else "pl.tile.extract(parent, 0, 8, [4, 32], target_memory=pl.Mem.Vec)"
    )
    source = (
        "pl.tile.slice(patch_parent, [2, 32], [0, 8])"
        if source_view
        else "pl.tile.extract(patch_parent, 0, 8, [2, 32], target_memory=pl.Mem.Vec)"
    )
    forwarding = (
        "if n > 0:\n    selected = pl.yield_(updated)\nelse:\n    selected = pl.yield_(updated)"
        if conditional
        else "selected = updated"
    )
    program = parse_program(f"""
@pl.program
class Assembled:
    @pl.function(type=pl.FunctionType.SIMT)
    def read(self, src: pl.Tile[[4, 32], pl.{dtype}, pl.Mem.Vec],
             dst: pl.InOut[pl.Tensor[[1, 1], pl.{dtype}]]):
        value = pl.simt.load(src, [1, 0])
        pl.simt.store(dst, [0, 0], value)

    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, a: pl.Tensor[[4, 64], pl.{dtype}], b: pl.Tensor[[4, 64], pl.{dtype}],
               dst: pl.InOut[pl.Tensor[[1, 1], pl.{dtype}]], n: pl.Scalar[pl.INT32]):
        parent = pl.tile.load(a, [0, 0], [4, 64], target_memory=pl.Mem.Vec)
        patch_parent = pl.tile.load(b, [0, 0], [4, 64], target_memory=pl.Mem.Vec)
        target = {target}
        source = {source}
        updated = pl.tile.assemble(target, source, [1, 0])
{textwrap.indent(forwarding, "        ")}
        result = pl.simt.launch(self.read, selected, dst,
                               block_dims=(1, 1, 1), result_param_indices=(1,))
        return result
""")
    program = prepare_control_flow_storage(program, reuse=True)
    if target_view:
        with pytest.raises(ValueError, match="SIMT cannot borrow a Tile view.*tile.extract"):
            codegen.PTOCodegen().generate_bundle(program, emit_tile_addr=emit_tile_addr)
    else:
        bundle = codegen.PTOCodegen().generate_bundle(program, emit_tile_addr=emit_tile_addr)
        if dtype == "FP32":
            assert "pto.tinsert" in bundle.caller_source
        else:
            assert "pto.subview" in bundle.caller_source
            assert "pto.tmov" in bundle.caller_source
        assert "pto.load" in bundle.helpers[0].source


@pytest.mark.parametrize("keyword", [False, True])
def test_collectives_text_round_trip_and_keywords(keyword):
    shuffle = "value=lane, index=0, width=16" if keyword else "lane, 0, width=16"
    predicate = "predicate=lane > 0" if keyword else "lane > 0"
    program = parse_program(
        textwrap.dedent(f"""
        @pl.program
        class Collectives:
            @pl.function(type=pl.FunctionType.SIMT)
            def helper(self, dst: pl.InOut[pl.Tensor[[32], pl.INT32]]):
                lane = pl.simt.lane_id()
                moved = pl.simt.shuffle_idx({shuffle})
                bits = pl.simt.vote_ballot({predicate})
                pl.simt.store(dst, (lane,), moved + bits)
                return
    """)
    )
    ir.assert_structural_equal(program, parse_program(ir.python_print(program)))


@pytest.mark.parametrize(
    "name,native,arity",
    [
        ("abs", "absf", 1),
        ("min", "minf", 2),
        ("max", "maxf", 2),
        ("exp", "exp", 1),
        ("log", "log", 1),
        ("sqrt", "sqrt", 1),
        ("sin", "sin", 1),
        ("cos", "cos", 1),
        ("ceil", "ceil", 1),
        ("floor", "floor", 1),
        ("rint", "rint", 1),
        ("round", "round", 1),
        ("pow", "pow", 2),
        ("fma", "fma", 3),
        ("prmt", "prmt", 3),
        ("mulhi", "mulhi", 2),
    ],
)
def test_math_canonical_parser_codegen_round_trip(name, native, arity):
    dtype = "INT32" if name in {"prmt", "mulhi"} else "FP32"
    body = f"""
        x = pl.simt.load(dst, (0, 0))
        result = pl.simt.{name}({", ".join(["x"] * arity)})
        pl.simt.store(dst, (0, 0), result)
    """
    program = scalar_program(body, dtype)
    restored = parse_program(str(program))
    ir.assert_structural_equal(program, restored)
    source = codegen.PTOCodegen().generate_bundle(program).helpers[0].source
    assert f"pto.{native} " in source


@pytest.mark.parametrize("rounding", ["r", "a", "f", "c", "z"])
@pytest.mark.parametrize("unsigned", [False, True])
def test_explicit_conversion_codegen(rounding, unsigned):
    program = scalar_program(
        f"""
        x = pl.simt.load(dst, (0, 0))
        integer = pl.simt.ftoi(x, rounding="{rounding}", unsigned={unsigned})
        result = pl.simt.itof(integer, rounding="{rounding}", unsigned={unsigned})
        pl.simt.store(dst, (0, 0), result)
    """,
        "FP32",
    )
    source = codegen.PTOCodegen().generate_bundle(program).helpers[0].source
    signedness = "unsigned" if unsigned else "signed"
    assert f"{signedness} round({rounding}) sat : f32 -> i32" in source
    assert f"{signedness} round({rounding}) : i32 -> f32" in source


@pytest.mark.parametrize(
    "positional,keyword",
    [
        ("abs(-0.0)", "abs(value=-0.0)"),
        ("min(x, 0.0)", "min(lhs=x, rhs=0.0)"),
        ("max(x, -1.5)", "max(x, rhs=-1.5)"),
        ("pow(x, 2.0)", "pow(rhs=2.0, lhs=x)"),
        ("fma(x, 2.0, -1.5)", "fma(lhs=x, rhs=2.0, acc=-1.5)"),
        (
            'ftoi(1.5, rounding="f", unsigned=True)',
            'ftoi(value=1.5, rounding="f", unsigned=True)',
        ),
        ("itof(pl.const(3, pl.INT32))", "itof(value=pl.const(3, pl.INT32))"),
        (
            "mulhi(pl.const(3, pl.INT32), pl.const(2, pl.INT32), unsigned=True)",
            "mulhi(lhs=pl.const(3, pl.INT32), rhs=pl.const(2, pl.INT32), unsigned=True)",
        ),
        (
            "prmt(pl.const(1, pl.INT32), pl.const(2, pl.INT32), pl.const(3, pl.INT32))",
            "prmt(lhs=pl.const(1, pl.INT32), rhs=pl.const(2, pl.INT32), selector=pl.const(3, pl.INT32))",
        ),
    ],
)
def test_math_keyword_operands_match_positional_parsing(positional, keyword):
    # Both spellings must preserve expression dtypes; rounding/signedness
    # remain compile-time values, even when all operands are passed by name.
    programs = [
        scalar_program(f"x = pl.simt.load(dst, (0, 0))\nresult = pl.simt.{expr}", "FP32")
        for expr in (positional, keyword)
    ]
    ir.assert_structural_equal(programs[0], programs[1])
    assert (
        codegen.PTOCodegen().generate_bundle(programs[0]).helpers[0].source
        == codegen.PTOCodegen().generate_bundle(programs[1]).helpers[0].source
    )


@pytest.mark.parametrize("keyword", [False, True])
@pytest.mark.parametrize(
    "name,attribute,operand,dtype",
    [
        ("sin", "math.pi", "{value}", "FP32"),
        ("cos", "math.e", "{value}", "FP32"),
        ("sin", "-math.pi", "{value}", "FP32"),
        ("abs", "math.inf", "{value}", "FP32"),
        ("abs", "-math.inf", "{value}", "FP32"),
        ("abs", "math.nan", "{value}", "FP32"),
        ("abs", 'pl._dump.float64("7ff0000000000000")', "{value}", "FP32"),
        ("abs", '-pl._dump.float64("7ff0000000000000")', "{value}", "FP32"),
        ("abs", 'pl._dump.float64("7ff8000000000000")', "{value}", "FP32"),
        ("ftoi", "math.pi", "{value}", "INT32"),
        ("itof", "sys.hash_info.width", "pl.cast({value}, pl.INT32)", "FP32"),
    ],
)
def test_math_numeric_attribute_operands(name, attribute, operand, dtype, keyword):
    # Numeric closure names already become typed IR constants. Attribute and
    # negated-attribute spellings must produce exactly the same IR and PTO,
    # including inside a cast whose dtype argument must remain wrapper metadata.
    preamble = f"import math\nimport sys\nVALUE = {attribute}\n"
    programs = []
    for value in (attribute, "VALUE"):
        argument = operand.replace("{value}", value)
        if keyword:
            argument = f"value={argument}"
        programs.append(
            scalar_program(
                f"result = pl.simt.{name}({argument})\npl.simt.store(dst, (0, 0), result)",
                dtype,
                preamble=preamble,
            )
        )
    ir.assert_structural_equal(programs[0], programs[1])
    ir.assert_structural_equal(programs[0], parse_program(ir.python_print(programs[0])))
    assert (
        codegen.PTOCodegen().generate_bundle(programs[0]).helpers[0].source
        == codegen.PTOCodegen().generate_bundle(programs[1]).helpers[0].source
    )


@pytest.mark.parametrize("keyword", [False, True])
@pytest.mark.parametrize("operand", ["math.pi", "-math.inf"])
def test_math_attribute_operands_respect_runtime_shadowing(keyword, operand):
    # A runtime parameter named math must win over the imported module. Folding
    # the global math.pi/math.inf here would silently compile a different value.
    argument = f"value={operand}" if keyword else operand
    with pytest.raises(UnsupportedFeatureError, match="attribute access not supported on IR variable"):
        parse_program(f"""
import math
@pl.program
class ShadowedMath:
    @pl.function(type=pl.FunctionType.SIMT)
    def helper(self, math: pl.Scalar[pl.FP32]):
        result = pl.simt.sin({argument})
""")


@pytest.mark.parametrize("relation", ["eq", "le", "lt", "ge", "gt"])
def test_lane_mask_codegen(relation):
    test_queries(f"lanemask_{relation}()", f"get_lanemask_{relation}")


@pytest.mark.parametrize("keyword", [False, True])
def test_bitcast_parser_and_codegen(keyword):
    args = "value=x, dtype=pl.FP32" if keyword else "x, pl.FP32"
    program = scalar_program(f"""
        x = pl.simt.load(dst, (0, 0))
        floating = pl.simt.bitcast({args})
        bits = pl.simt.bitcast(floating, pl.INT32)
        pl.simt.store(dst, (0, 0), bits)
    """)
    ir.assert_structural_equal(program, parse_program(str(program)))
    source = codegen.PTOCodegen().generate_bundle(program).helpers[0].source
    assert source.count("pto.bitcast ") == 2
    assert " : i32 -> f32" in source and " : f32 -> i32" in source


@pytest.mark.parametrize("name", ["shuffle_idx", "shuffle_up", "shuffle_down", "shuffle_bfly"])
@pytest.mark.parametrize("width", [16, 32])
@pytest.mark.parametrize("bound", [None, 0, 15])
@pytest.mark.parametrize("dtype", ["INT32", "FP32"])
def test_shuffle_bound_codegen_round_trip(name, width, bound, dtype):
    attribute = "" if bound is None else f", bound={bound}"
    program = scalar_program(
        f"""
        x = pl.simt.load(dst, (0, 0))
        value = pl.simt.{name}(x, 1, width={width}{attribute})
        pl.simt.store(dst, (0, 0), value)
    """,
        dtype,
    )
    ir.assert_structural_equal(program, parse_program(str(program)))
    source = codegen.PTOCodegen().generate_bundle(program).helpers[0].source
    assert f"width = {width} : i32" in source
    if bound is None:
        assert "bound =" not in source
    else:
        assert f"bound = {bound} : i32" in source


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("dtype", ["INT32", "FP32"])
@pytest.mark.parametrize("width", [16, 32])
def test_shuffle_window_native_compile(tmp_path, dtype, width):
    binary = find_ptoas_binary()
    if binary is None:
        pytest.skip("PTOAS is unavailable; use --require-ptoas to make this an error")
    lines = ["x = pl.simt.load(dst, (0, 0))"]
    for name in ("shuffle_idx", "shuffle_up", "shuffle_down", "shuffle_bfly"):
        for bound in (0, width - 1):
            lines.append(f"x = pl.simt.{name}(x, 1, width={width}, bound={bound})")
    lines.append("pl.simt.store(dst, (0, 0), x)")
    source = codegen.PTOCodegen().generate_bundle(scalar_program("\n".join(lines), dtype)).helpers[0].source
    input_path = tmp_path / "windows.pto"
    input_path.write_text(source)
    result = subprocess.run(
        [
            binary,
            str(input_path),
            "--pto-arch=a5",
            "--pto-backend=vpto",
            "--emit-vpto-llvm-ir",
            "-o",
            str(tmp_path / "windows.ll"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("name", ["atomic_min", "atomic_max", "redux_min", "redux_max"])
@pytest.mark.parametrize("attribute", ["", ", unsigned=False", ", unsigned=True"])
def test_unsigned_extrema_codegen_round_trip(name, attribute):
    args = "dst, (0, 0), x" if name.startswith("atomic") else "x"
    program = scalar_program(f"""
        x = pl.simt.load(dst, (0, 0))
        value = pl.simt.{name}({args}{attribute})
        pl.simt.store(dst, (0, 0), value)
    """)
    ir.assert_structural_equal(program, parse_program(str(program)))
    source = codegen.PTOCodegen().generate_bundle(program).helpers[0].source
    signedness = "unsigned" if "True" in attribute else "signed"
    assert f" {signedness} :" in source


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    "dtype", ["FP16", "BF16", "INT8", "UINT8", "INT16", "UINT16", "UINT32", "INT64", "UINT64"]
)
@pytest.mark.parametrize("ub_source", [False, True])
def test_extended_scalar_storage_native_compile(tmp_path, dtype, ub_source):
    program = make_copy(dtype=getattr(DataType, dtype), ub_source=ub_source)
    if ub_source:
        program = passes.init_mem_ref()(program)
    bundle = codegen.PTOCodegen().generate_bundle(program)
    _compile_extended_simt(tmp_path, bundle.helpers[0].source)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("dtype", ["FP16", "BF16", "INT64", "UINT8", "UINT16", "UINT32", "UINT64"])
def test_extended_scalar_parameter_native_compile(tmp_path, dtype):
    program = scalar_program("pl.simt.store(dst, (0, 0), n)", dtype, scalar_dtype=dtype)
    _compile_extended_simt(tmp_path, codegen.PTOCodegen().generate_bundle(program).helpers[0].source)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    "source,destination",
    [
        ("UINT8", "INT8"),
        ("UINT16", "FP16"),
        ("UINT16", "BF16"),
        ("UINT32", "FP32"),
        ("UINT64", "INT64"),
        ("BF16", "FP16"),
    ],
)
def test_extended_bitcast_native_compile(tmp_path, source, destination):
    program = scalar_program(
        f"""
        x = pl.simt.load(dst, (0, 0))
        y = pl.simt.bitcast(x, pl.{destination})
        z = pl.simt.bitcast(y, pl.{source})
        pl.simt.store(dst, (0, 0), z)
    """,
        source,
    )
    _compile_extended_simt(tmp_path, codegen.PTOCodegen().generate_bundle(program).helpers[0].source)


def _compile_extended_simt(tmp_path, source):
    binary = find_ptoas_binary()
    if binary is None:
        pytest.skip("PTOAS is unavailable; use --require-ptoas to make this an error")
    input_path = tmp_path / "extended.pto"
    input_path.write_text(source)
    output_path = tmp_path / "extended.ll"
    result = subprocess.run(
        [
            binary,
            str(input_path),
            "--pto-arch=a5",
            "--pto-backend=vpto",
            "--emit-vpto-llvm-ir",
            "-o",
            str(output_path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return output_path.read_text()


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("dtype", ["UINT8", "UINT16", "UINT32", "UINT64", "INT64"])
def test_extended_integer_arithmetic_native_compile(tmp_path, dtype):
    program = scalar_program(
        f"""
        x = pl.simt.load(dst, (0, 0))
        one = pl.const(1, pl.{dtype})
        two = pl.const(2, pl.{dtype})
        y = ((x + one) * two) ^ x
        z = (y >> one) // two
        if pl.cast(x, pl.BOOL) and x >= two:
            z = z | (x % two)
        pl.simt.store(dst, (0, 0), z)
    """,
        dtype,
    )
    _compile_extended_simt(tmp_path, codegen.PTOCodegen().generate_bundle(program).helpers[0].source)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("dtype,other", [("FP16", "BF16"), ("BF16", "FP16")])
def test_half_arithmetic_and_ordinary_cast_native_compile(tmp_path, dtype, other):
    program = scalar_program(
        f"""
        x = pl.simt.load(dst, (0, 0))
        y = pl.cast(x, pl.{other})
        z = pl.cast(y, pl.{dtype})
        pl.simt.store(dst, (0, 0), (x + z) * x)
    """,
        dtype,
    )
    _compile_extended_simt(tmp_path, codegen.PTOCodegen().generate_bundle(program).helpers[0].source)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("dtype", ["FP16", "BF16", "UINT32", "INT64", "UINT64"])
def test_extended_atomic_collective_native_compile(tmp_path, dtype):
    lines = ["x = pl.simt.load(dst, (0, 0))"]
    operations = ["add", "sub", "min", "max", "exch"]
    if dtype not in ("FP16", "BF16"):
        operations += ["and", "or", "xor", "cas"]
    for operation in operations:
        extra = ", x" if operation == "cas" else ""
        lines.append(f"x = pl.simt.atomic_{operation}(dst, (0, 0), x{extra})")
    if dtype != "BF16":
        lines.append("x = pl.simt.shuffle_idx(x, 0)")
    if dtype in ("FP16", "UINT32"):
        lines.append("x = pl.simt.redux_max(x)")
    lines.append("pl.simt.store(dst, (0, 0), x)")
    program = scalar_program("\n".join(lines), dtype)
    ir.assert_structural_equal(program, parse_program(str(program)))
    source = codegen.PTOCodegen().generate_bundle(program).helpers[0].source
    if dtype.startswith("UINT"):
        assert " unsigned :" in source
    _compile_extended_simt(tmp_path, source)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    "source,destination",
    [
        ("FP32", "FP16"),
        ("FP32", "BF16"),
        ("BF16", "FP16"),
        ("FP16", "BF16"),
        ("FP16", "FP32"),
        ("BF16", "FP32"),
    ],
)
@pytest.mark.parametrize("rounding", ["r", "a", "f", "c", "z"])
def test_ftof_native_compile(tmp_path, source, destination, rounding):
    program = scalar_program(
        f"""
        x = pl.simt.load(dst, (0, 0))
        y = pl.simt.ftof(x, pl.{destination}, rounding="{rounding}", saturate=True)
        z = pl.simt.ftof(y, pl.{source})
        pl.simt.store(dst, (0, 0), z)
    """,
        source,
    )
    ir.assert_structural_equal(program, parse_program(str(program)))
    _compile_extended_simt(tmp_path, codegen.PTOCodegen().generate_bundle(program).helpers[0].source)


@pytest.mark.ptoas_compile
def test_ftof_round_to_odd_native_compile(tmp_path):
    test_ftof_native_compile(tmp_path, "FP32", "FP16", "o")


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    "floating,integer", [("FP16", "INT32"), ("BF16", "UINT32"), ("FP32", "INT64"), ("FP32", "UINT64")]
)
def test_extended_integer_conversion_native_compile(tmp_path, floating, integer):
    program = scalar_program(
        f"""
        x = pl.simt.load(dst, (0, 0))
        y = pl.simt.ftoi(x, dtype=pl.{integer}, rounding="f")
        z = pl.simt.itof(y, dtype=pl.{floating}, rounding="c")
        pl.simt.store(dst, (0, 0), z)
    """,
        floating,
    )
    ir.assert_structural_equal(program, parse_program(str(program)))
    _compile_extended_simt(tmp_path, codegen.PTOCodegen().generate_bundle(program).helpers[0].source)


@pytest.mark.ptoas_compile
def test_explicit_precision_and_runtime_diagnostics_native_compile(tmp_path):
    program = scalar_program(
        """
        x = pl.simt.load(dst, (0, 0))
        y = pl.simt.div(x, x, precision="precision_0ulp_ftz_true")
        z = pl.simt.rem(y, x)
        core = pl.simt.veccore_id()
        pl.simt.assert_(n >= core)
        if n < 0:
            pl.simt.trap()
        pl.simt.store(dst, (0, 0), z)
    """,
        "FP32",
    )
    ir.assert_structural_equal(program, parse_program(str(program)))
    source = codegen.PTOCodegen().generate_bundle(program).helpers[0].source
    assert "precision_0ulp_ftz_true" in source and "pto.remf" not in source
    assert "pto.assert" in source and "pto.trap" in source and "pto.get_veccoreid" in source
    llvm = _compile_extended_simt(tmp_path, source)
    assert "llvm.hivm.TRAP" in llvm


@pytest.mark.ptoas_compile
def test_remainder_lowering_numerics(tmp_path):
    """Execute the emitted integer algorithm, with only GM access adapted to host memory.

    This checks lowering semantics independently of device availability. Device
    selection is covered separately through KernelCompiler, and the onboard
    fixture checks execution on A5, including divergent lanes and subnormals.
    """
    clang = shutil.which("clang")
    if clang is None:
        pytest.skip("Host clang is required to execute exported LLVM")
    program = scalar_program(
        """
        x = pl.simt.load(dst, (0, 0))
        value = pl.simt.rem(x, n)
        pl.simt.store(dst, (0, 0), value)
        """,
        "FP32",
        scalar_dtype="FP32",
    )
    source = codegen.PTOCodegen().generate_bundle(program, emit_source_loc=False).helpers[0].source
    assert "pto.remf" not in source
    llvm = _compile_extended_simt(tmp_path, source)
    assert not re.search(r"\bfrem\b", llvm)
    entry = re.search(
        r"^define linkonce_odr simt_entry void @[^ (]+\(([^\n]*)\)[^\n]*\{\n(.*?)^\}",
        llvm,
        re.M | re.S,
    )
    assert entry, llvm
    arguments, body = entry.groups()
    # Retain every arithmetic instruction, branch and phi from PTOAS. Replacing
    # one load/store intrinsic with one LLVM instruction preserves SSA numbering.
    arguments = arguments.replace("ptr addrspace(1)", "ptr")
    body = body.replace("ptr addrspace(1)", "ptr")
    body, loads = re.subn(
        r"call i32 @llvm\.hivm\.ldg\.cache\.s32\(ptr (%\w+), i32 0\)",
        r"load i32, ptr \1",
        body,
    )
    body, stores = re.subn(
        r"call void @llvm\.hivm\.stg\.cache\.b32\(ptr (%\w+), i32 (%\w+), i32 0\)",
        r"store i32 \2, ptr \1",
        body,
    )
    assert loads == stores == 1
    assert "llvm.hivm" not in body
    host_llvm = tmp_path / "remainder-host.ll"
    host_llvm.write_text(f"define void @remainder({arguments}) {{\n{body}}}\n")
    library = tmp_path / "remainder-host.so"
    result = subprocess.run(
        [clang, "-shared", "-fPIC", "-O2", str(host_llvm), "-o", str(library)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    function = ctypes.CDLL(str(library)).remainder
    function.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_float]
    function.restype = None
    # Cross all signs and magnitude boundaries, then sample arbitrary bit
    # patterns. Comparing bits catches negative zero and one-ULP errors.
    magnitudes = [
        0,
        1,
        3,
        0x7FFFFF,
        0x800000,
        0x800001,
        0x3F800000,
        0x40400000,
        0x7F7FFFFF,
        0x7F800000,
        0x7FC00001,
    ]
    edges = [bits | sign for bits in magnitudes for sign in (0, 0x80000000)]
    pairs = [(x, y) for x in edges for y in edges]
    rng = random.Random(3505)
    pairs.extend((rng.getrandbits(32), rng.getrandbits(32)) for _ in range(10000))
    for x_bits, y_bits in pairs:
        x, y = (struct.unpack("=f", struct.pack("=I", bits))[0] for bits in (x_bits, y_bits))
        output = ctypes.c_float(x)
        function(ctypes.byref(output), y)
        if not math.isfinite(x) or math.isnan(y) or y == 0:
            assert math.isnan(output.value), (hex(x_bits), hex(y_bits), output.value)
        else:
            expected = struct.pack("=f", math.fmod(x, y))
            assert bytes(output) == expected, (hex(x_bits), hex(y_bits), output.value, expected.hex())


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("unsigned", [False, True])
def test_widened_product_native_compile(tmp_path, unsigned):
    program = scalar_program(
        f"""
        x = pl.simt.lane_id()
        value = pl.simt.mul_i32toi64(x, n, unsigned={unsigned})
        pl.simt.store(dst, (0, 0), value)
    """,
        "INT64",
    )
    ir.assert_structural_equal(program, parse_program(str(program)))
    _compile_extended_simt(tmp_path, codegen.PTOCodegen().generate_bundle(program).helpers[0].source)


@pytest.mark.parametrize("attributes", ["pl.FP16", "dtype=pl.FP16", 'pl.FP16, rounding="o"'])
def test_ftof_preserves_positional_dtype_and_omitted_defaults(attributes):
    program = scalar_program(
        f"""
        x = pl.simt.load(dst, (0, 0))
        y = pl.simt.ftof(x, {attributes})
        z = pl.simt.ftof(y, pl.FP32)
        pl.simt.store(dst, (0, 0), z)
    """,
        "FP32",
    )
    ir.assert_structural_equal(program, parse_program(str(program)))


@pytest.mark.parametrize("value", ["1.0", "math.inf", "-math.inf", "math.pi", "-math.pi"])
@pytest.mark.parametrize(
    "arguments",
    ["VALUE, pl.FP16", "VALUE, dtype=pl.FP16", "value=VALUE, dtype=pl.FP16", "dtype=pl.FP16, value=VALUE"],
)
def test_ftof_scalar_operands_match_across_argument_spellings(value, arguments):
    # Numeric attributes used to escape as Python floats only in positional
    # slots. All value spellings must match an explicitly typed FP32 operand.
    body = """
        y = pl.simt.ftof(ARGUMENTS, saturate=True)
        z = pl.simt.ftof(y, pl.FP32)
        pl.simt.store(dst, (0, 0), z)
    """
    expected = scalar_program(
        body.replace("ARGUMENTS", f"pl.const({value}, pl.FP32), pl.FP16"), "FP32", preamble="import math"
    )
    actual = scalar_program(
        body.replace("ARGUMENTS", arguments.replace("VALUE", value)), "FP32", preamble="import math"
    )
    ir.assert_structural_equal(expected, actual)


@pytest.fixture(params=["i32", "i64", "f16", "bf16", "f32"])
def keep_resume_native_pair(request):
    # Both entries must belong to one outer launch sequence. This native
    # contract regression also exercises the two-word, even-aligned i64 slot.
    dtype = request.param
    return f"""
module attributes {{pto.target_arch = "a5", pto.backend = "vpto"}} {{
  func.func @state_pair(%src: !pto.ptr<{dtype}, gm>, %dst: !pto.ptr<{dtype}, gm>) attributes {{pto.aiv}} {{
    %width = arith.constant 32 : i32
    %one = arith.constant 1 : i32
    pto.simt_launch @state_producer<<<%width, %one, %one>>>(%src) : (!pto.ptr<{dtype}, gm>) -> ()
    pto.simt_launch @state_consumer<<<%width, %one, %one>>>(%dst) : (!pto.ptr<{dtype}, gm>) -> ()
    return
  }}
  func.func @state_producer(%src: !pto.ptr<{dtype}, gm>)
      attributes {{pto.simt_entry, pto.simt_max_threads = 32 : i32, pto.simt_max_regs = 128 : i32}} {{
    %tid = pto.get_tid_x : i32
    %index = arith.index_cast %tid : i32 to index
    %value = pto.ldg %src[%index] : !pto.ptr<{dtype}, gm>, index -> {dtype}
    pto.keep %value {{slot = 0 : i64}} : {dtype}
    return
  }}
  func.func @state_consumer(%dst: !pto.ptr<{dtype}, gm>)
      attributes {{pto.simt_entry, pto.simt_max_threads = 32 : i32, pto.simt_max_regs = 128 : i32}} {{
    %value = pto.resume {{slot = 0 : i64}} : {dtype}
    %tid = pto.get_tid_x : i32
    %index = arith.index_cast %tid : i32 to index
    pto.stg %value, %dst[%index] : !pto.ptr<{dtype}, gm>, index, {dtype}
    return
  }}
}}
"""


@pytest.mark.ptoas_compile
def test_keep_resume_native_pair_contract(tmp_path, keep_resume_native_pair):
    llvm = _compile_extended_simt(tmp_path, keep_resume_native_pair)
    assert "@state_producer" in llvm and "@state_consumer" in llvm
    assert llvm.count("asm sideeffect") >= 2


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("caller_environment", ["unset", "different"])
def test_keep_resume_device_object_compile(tmp_path, keep_resume_native_pair, caller_environment):
    """Keep/resume must use native size validation and retain the caller ABI."""
    if os.environ.get("PYPTO_RUN_VPTO_VF_VALIDATION") != "1":
        pytest.skip("Opt in to the A5 compiler with PYPTO_RUN_VPTO_VF_VALIDATION=1")
    source = tmp_path / "state_pair.pto"
    source.write_text(keep_resume_native_pair)
    # Unit-suite SDK stubs must not hide the real toolchain's inline-asm output.
    script = r"""
import os
import re
import subprocess
import sys
from pathlib import Path
from pypto.runtime.kernel_compiler import KernelCompiler
from pypto.runtime._device_image import device_object_exports
from pypto.runtime.pto_isa import ensure_pto_isa_root

output = Path(sys.argv[1])
compiler = KernelCompiler("a5")
sources = (str(output / "state_pair.pto"),)
objects = compiler._compile_vpto_helpers(sources, output)
assert len(objects) == 1 and objects[0].stat().st_size > 0
llvm = (output / "vpto_0.ll").read_text()
assert "@state_producer" in llvm and "@state_consumer" in llvm
assert llvm.count("asm sideeffect") >= 2
assert "state_pair" in device_object_exports(objects[0].read_bytes())
wrapper = output / "wrapper.cpp"
wrapper.write_text('''#include <cstdint>
extern "C" __aicore__ void state_pair(__gm__ void*, __gm__ void*);
extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
  state_pair((__gm__ void*)args[0], (__gm__ void*)args[1]);
}
''')
image = output / "kernel.elf"
image.write_bytes(compiler.compile_incore(str(wrapper), pto_isa_root=ensure_pto_isa_root(),
                                        vpto_sources=sources, build_dir=str(output)))
# The SDK already selected the compiler. A later caller override must not
# redirect inspection to another installation or require the variable to exist.
os.environ.pop("ASCEND_HOME_PATH", None)
if sys.argv[2] == "different":
    os.environ["ASCEND_HOME_PATH"] = str(output / "unselected-cann")
disassembler = Path(compiler._vpto_toolchain()[1]).with_name("llvm-objdump")
disassembly = subprocess.check_output([disassembler, "-d", image], text=True, timeout=30)
symbols = subprocess.check_output(["readelf", "-Ws", image], text=True, timeout=30)
(output / "kernel.disasm").write_text(disassembly)
(output / "kernel.symbols").write_text(symbols)
logical = re.search(r"\s+([0-9a-f]+)\s+\d+\s+FUNC\s+GLOBAL\s+DEFAULT\s+\d+\s+state_pair$", symbols, re.M)
native = re.search(
    r"\s+([0-9a-f]+)\s+\d+\s+FUNC\s+GLOBAL\s+DEFAULT\s+\d+\s+state_pair(?:\.vector|_mix_aiv)$",
    symbols, re.M,
)
assert logical is not None and native is not None and logical[1] == native[1]
sizes = re.findall(r"\bVF_SIMT\s+[^\n#]*#(\d+)", disassembly)
assert len(sizes) == 2
for size, name in zip(sizes, ("state_producer", "state_consumer"), strict=True):
    symbol = re.search(rf"\s+(\d+)\s+FUNC\s+WEAK\s+DEFAULT\s+\d+\s+{name}_simt_entry$", symbols, re.M)
    assert symbol is not None
    assert int(size) != 65535 and int(size) * 4 == int(symbol[1])
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), caller_environment],
        env={**os.environ, "PYPTO_SKIP_RUNTIME_PIN_CHECK": "0", "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
