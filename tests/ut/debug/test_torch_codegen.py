# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tests for PyTorch code emission from PyPTO IR."""

import importlib
import threading
from typing import Any

import pypto.language as pl
import pytest
import torch
from pypto import DataType, backend, ir
from pypto.debug import torch_codegen
from pypto.debug.torch_codegen import TorchCodegen

torch_codegen_module = importlib.import_module("pypto.debug.torch_codegen")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_span = ir.Span.unknown


def _scalar(name: str, dtype: DataType = DataType.INT64) -> ir.Var:
    return ir.Var(name, ir.ScalarType(dtype), _span())


def _tensor_var(name: str, shape: list[int], dtype: DataType = DataType.FP32) -> ir.Var:
    return ir.Var(name, ir.TensorType(shape, dtype), _span())


def _tile_var(name: str, shape: list[int], dtype: DataType = DataType.FP32) -> ir.Var:
    return ir.Var(name, ir.TileType(shape, dtype), _span())


def _int(val: int) -> ir.ConstInt:
    return ir.ConstInt(val, DataType.INT64, _span())


def _float(val: float) -> ir.ConstFloat:
    return ir.ConstFloat(val, DataType.FP32, _span())


def _make_tuple(*exprs: ir.Expr) -> ir.MakeTuple:
    return ir.MakeTuple(list(exprs), _span())


def _op_call(op_name: str, args: list[ir.Expr], kwargs: dict | None = None) -> ir.Call:
    if kwargs:
        return ir.create_op_call(op_name, args, kwargs, _span())
    return ir.create_op_call(op_name, args, _span())


def _simple_function(
    name: str, params: list[ir.Var], body: ir.Stmt, return_types: list[ir.Type] | None = None
) -> ir.Function:
    return ir.Function(name, params, return_types or [], body, _span())


def _program(funcs: list[ir.Function]) -> ir.Program:
    return ir.Program(funcs, "test_program", _span())


# ---------------------------------------------------------------------------
# Test: basic tensor ops
# ---------------------------------------------------------------------------


def test_tensor_add():
    """tensor.add should emit torch.add(a, b)."""
    a = _tensor_var("a", [64, 128])
    b = _tensor_var("b", [64, 128])
    c = _tensor_var("c", [64, 128])
    call = _op_call("tensor.add", [a, b])
    assign = ir.AssignStmt(c, call, _span())
    func = _simple_function("main", [a, b], assign)
    code = torch_codegen(func)
    assert "torch.add(a, b)" in code


def test_tensor_view_codegen_and_execution():
    """tensor.view should preserve logical shape and layout semantics."""
    src = _tensor_var("src", [2, 4])
    reshaped = _tensor_var("reshaped", [4, 2])
    transposed = ir.Var(
        "transposed",
        ir.op.tensor.view(src, layout=ir.TensorLayout.DN).type,
        _span(),
    )
    shape_call = ir.op.tensor.view(src, [4, 2])
    layout_call = ir.op.tensor.view(src, layout=ir.TensorLayout.DN)
    body = ir.SeqStmts(
        [
            ir.AssignStmt(reshaped, shape_call, _span()),
            ir.AssignStmt(transposed, layout_call, _span()),
            ir.ReturnStmt([reshaped, transposed], _span()),
        ],
        _span(),
    )
    func = _simple_function("view_main", [src], body, [reshaped.type, transposed.type])

    code = torch_codegen(func)
    assert "_tensor_view(src, (4, 2), False)" in code
    assert "src.mT" in code

    ns: dict = {}
    exec(code, ns)  # noqa: S102
    value = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    actual_reshape, actual_transpose = ns["view_main"](value)
    assert torch.equal(actual_reshape, value.reshape(4, 2))
    assert torch.equal(actual_transpose, value.mT)


def test_tensor_view_shape_and_layout_uses_target_stride():
    """A combined shape/layout view should use the target canonical stride."""
    src = _tensor_var("src", [2, 4])
    result = ir.op.tensor.view(src, [4, 2], layout=ir.TensorLayout.DN)
    out = ir.Var("out", result.type, _span())
    body = ir.SeqStmts(
        [ir.AssignStmt(out, result, _span()), ir.ReturnStmt([out], _span())],
        _span(),
    )
    func = _simple_function("combined_view", [src], body, [out.type])

    code = torch_codegen(func)
    assert "_tensor_view(src, (4, 2), True)" in code

    ns: dict = {}
    exec(code, ns)  # noqa: S102
    value = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    actual = ns["combined_view"](value)
    expected = torch.as_strided(value, (4, 2), (1, 4))
    assert torch.equal(actual, expected)
    assert actual.stride() == (1, 4)


def test_tensor_view_explicit_valid_shape_codegen_and_execution():
    """A three-argument view should reshape and preserve target validity metadata."""
    src_view = ir.TensorView(
        [_int(2048), _int(128), _int(1)],
        ir.TensorLayout.ND,
        valid_shape=[_int(1), _int(16), _int(128)],
    )
    src = ir.Var("src", ir.TensorType([2, 16, 128], DataType.FP32, None, src_view), _span())
    result = ir.op.tensor.view(src, [32, 128], [16, 128])
    out = ir.Var("out", result.type, _span())
    body = ir.SeqStmts(
        [ir.AssignStmt(out, result, _span()), ir.ReturnStmt([out], _span())],
        _span(),
    )
    func = _simple_function("partial_view", [src], body, [out.type])

    code = torch_codegen(func)
    assert "_tensor_view(src, (32, 128), False, (16, 128))" in code

    ns: dict = {}
    exec(code, ns)  # noqa: S102
    value = torch.arange(4096, dtype=torch.float32).reshape(2, 16, 128)
    actual = ns["partial_view"](value)
    assert actual.shape == (32, 128)
    assert actual.stride() == (128, 1)
    assert actual._pypto_valid_shape == (16, 128)
    assert actual._pypto_full_shape == (32, 128)


def test_window_view_preserves_parent_origin_and_disjoint_columns():
    src = _tensor_var("src", [8, 16])
    row = _scalar("row", DataType.INDEX)
    window = ir.op.tensor.view(src, [2, 4], offsets=[row, 1], steps=[3, 2])
    v = ir.Var("v", window.type, _span())
    inner = ir.op.tensor.view(v, [1, 2], offsets=[1, 1], steps=[1, 2])
    w = ir.Var("w", inner.type, _span())
    body = ir.SeqStmts(
        [ir.AssignStmt(v, window, _span()), ir.AssignStmt(w, inner, _span()), ir.ReturnStmt([w], _span())],
        _span(),
    )
    func = _simple_function("nested_window", [src, row], body, [w.type])
    ns: dict = {}
    exec(torch_codegen(func), ns)  # noqa: S102
    x = torch.arange(128, dtype=torch.float32).reshape(8, 16)
    expected = x.clone()
    result = ns["nested_window"](x, 2)
    assert torch.equal(result, x[5:6, 3:8:4])
    result.fill_(-1)
    expected[5:6, 3:8:4] = -1
    assert torch.equal(x, expected)


def test_tensor_view_same_layout_is_identity():
    """A layout-only view targeting the current layout should be an identity."""
    src = _tensor_var("src", [2, 4])
    result = ir.op.tensor.view(src, layout=ir.TensorLayout.ND)
    out = ir.Var("out", result.type, _span())
    func = _simple_function("same_layout", [src], ir.AssignStmt(out, result, _span()))

    code = torch_codegen(func)
    assert "out = src" in code


def test_tensor_scalar_add():
    """tensor.adds should emit (a + scalar)."""
    a = _tensor_var("a", [64])
    c = _tensor_var("c", [64])
    scalar = _float(1.0)
    call = _op_call("tensor.adds", [a, scalar])
    assign = ir.AssignStmt(c, call, _span())
    func = _simple_function("main", [a], assign)
    code = torch_codegen(func)
    assert "(a + 1.0)" in code


def test_tensor_unary_ops():
    """Unary tensor ops should emit correct torch functions."""
    a = _tensor_var("a", [64])
    for op_name, expected in [
        ("tensor.exp", "torch.exp(a)"),
        ("tensor.neg", "torch.neg(a)"),
        ("tensor.sqrt", "torch.sqrt(a)"),
        ("tensor.rsqrt", "torch.rsqrt(a)"),
        ("tensor.recip", "torch.reciprocal(a)"),
    ]:
        out = _tensor_var("out", [64])
        call = _op_call(op_name, [a])
        assign = ir.AssignStmt(out, call, _span())
        func = _simple_function("f", [a], assign)
        code = torch_codegen(func)
        assert expected in code, f"{op_name}: expected '{expected}' in output"


def test_tensor_matmul_with_transpose():
    """tensor.matmul with a_trans/b_trans should emit .mT."""
    # When a_trans=True, K is lhs_shape[0] and M is lhs_shape[1].
    # a = [K=128, M=64], b = [K=128, N=64] -> output [M=64, N=64]
    a = _tensor_var("a", [128, 64])
    b = _tensor_var("b", [128, 64])
    out = _tensor_var("out", [64, 64])
    call = _op_call("tensor.matmul", [a, b], {"a_trans": True, "b_trans": False, "c_matrix_nz": False})
    assign = ir.AssignStmt(out, call, _span())
    func = _simple_function("f", [a, b], assign)
    code = torch_codegen(func)
    assert "a.mT" in code
    # Matmul emission routes through the `_cube_matmul` preamble helper, which
    # widens 1-byte / mixed float operand pairs before calling torch.
    assert "_cube_matmul" in code


def test_tensor_matmul_respects_out_dtype():
    """tensor.matmul with out_dtype should cast result to the requested dtype."""
    a = _tensor_var("a", [64, 128], DataType.BF16)
    b = _tensor_var("b", [128, 64], DataType.BF16)
    out = _tensor_var("out", [64, 64], DataType.FP32)
    call = _op_call("tensor.matmul", [a, b], {"a_trans": False, "b_trans": False, "out_dtype": DataType.FP32})
    assign = ir.AssignStmt(out, call, _span())
    func = _simple_function("f", [a, b], assign)
    code = torch_codegen(func)
    assert "_cube_matmul(a, b).to(torch.float32)" in code


@pytest.mark.parametrize("op_name", ["tensor.matmul", "tile.matmul"])
def test_int8_matmul_reference_accumulates_in_int32(op_name):
    var = _tensor_var if op_name == "tensor.matmul" else _tile_var
    lhs, rhs = var("a", [16, 32], DataType.INT8), var("b", [32, 16], DataType.INT8)
    call = _op_call(op_name, [lhs, rhs])
    func = _simple_function("product", [lhs, rhs], ir.ReturnStmt([call], _span()), [call.type])
    namespace = {}
    exec(torch_codegen(func), namespace)  # noqa: S102

    # Even one 100 * 2 term exceeds INT8. The native accumulator retains every term.
    actual = namespace["product"](
        torch.full((16, 32), 100, dtype=torch.int8), torch.full((32, 16), 2, dtype=torch.int8)
    )
    torch.testing.assert_close(actual, torch.full((16, 16), 6400, dtype=torch.int32))


@pytest.mark.parametrize("mode", ["round_even", "round_away"])
@pytest.mark.parametrize(
    "op_name", ["tensor.matmul", "tensor.matmul_acc", "tile.matmul", "tile.matmul_acc", "tile.matmul_bias"]
)
def test_hf32_matmul_reference_rounds_inputs_per_operation(mode, op_name):
    """HF32 must round both inputs, while bias/accumulator and later FP32 ops stay exact."""
    tensor_op = op_name.startswith("tensor.")
    var = _tensor_var if tensor_op else _tile_var
    a, b = var("a", [2, 2]), var("b", [2, 2])
    seed = var("seed", [1, 2] if op_name.endswith("bias") else [2, 2])
    init = _scalar("init", DataType.BOOL)
    params = [a, b]
    args: list[ir.Expr] = [a, b]
    if op_name.endswith("acc"):
        args = [seed, a, b, init]
        params += [seed, init]
    elif op_name.endswith("bias"):
        args += [seed]
        params += [seed]
    # Exercise transposed, noncontiguous Tensor inputs as well as Tile handlers.
    kwargs = {"a_trans": True, "b_trans": True} if tensor_op else {}
    call = _op_call(op_name, args, {**kwargs, "tf32_mode": mode})
    result, plain = var("result", [2, 2]), var("plain", [2, 2])
    body = ir.SeqStmts(
        [
            ir.AssignStmt(result, call, _span()),
            ir.AssignStmt(plain, _op_call(op_name.split(".")[0] + ".matmul", [a, b], kwargs), _span()),
            ir.ReturnStmt([result, plain], _span()),
        ],
        _span(),
    )
    namespace = {}
    exec(torch_codegen(_simple_function("hf32", params, body, [result.type, plain.type])), namespace)  # noqa: S102
    lhs = torch.tensor([[1 + 2**-11, -1], [-1 - 3 * 2**-11, 1]], dtype=torch.float32)
    rhs = torch.tensor([[1024, 1 + 2**-11], [1024, 1 + 3 * 2**-11]], dtype=torch.float32)
    # Hand-rounded ties include positive/negative values and even/odd retained LSBs.
    rounded_one = 1 if mode == "round_even" else 1 + 2**-10
    rounded_lhs = torch.tensor([[rounded_one, -1], [-1 - 2**-9, 1]])
    rounded_rhs = torch.tensor([[1024, rounded_one], [1024, 1 + 2**-9]])
    product = rounded_lhs @ rounded_rhs
    plain_expected = lhs @ rhs
    seed_data = torch.full((1, 2) if op_name.endswith("bias") else (2, 2), 3 + 2**-11)
    for initialize in (False, True):
        inputs: list[Any] = [lhs.T, rhs.T] if tensor_op else [lhs, rhs]
        expected = product
        if op_name.endswith("acc"):
            inputs += [seed_data, initialize]
            expected = product if initialize else seed_data + product
        elif op_name.endswith("bias"):
            inputs += [seed_data]
            expected = product + seed_data
        actual, plain_actual = namespace["hf32"](*inputs)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(plain_actual, plain_expected, rtol=0, atol=0)
        assert actual.dtype == torch.float32


@pytest.mark.parametrize("mode", ["round_even", "round_away"])
def test_hf32_rounding_boundaries(mode):
    """Rounding must preserve special values and carry across fraction/exponent boundaries."""
    namespace = {}
    exec(torch_codegen_module._PREAMBLE, namespace)  # noqa: S102
    values = torch.tensor(
        [
            0.0,
            -0.0,
            float("inf"),
            -float("inf"),
            float("nan"),
            2 - 2**-11,
            1 + 2**-12,
            1 + 3 * 2**-12,
            -1 - 2**-11,
            -1 - 3 * 2**-11,
        ]
    )
    negative_tie = -1 if mode == "round_even" else -1 - 2**-10
    expected = torch.tensor(
        [0.0, -0.0, float("inf"), -float("inf"), float("nan"), 2, 1, 1 + 2**-10, negative_tie, -1 - 2**-9]
    )
    actual = namespace["_hf32_round"](values, mode)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    assert torch.equal(torch.signbit(actual[:2]), torch.signbit(values[:2]))


def test_tensor_cast():
    """tensor.cast should emit .to(dtype)."""
    a = _tensor_var("a", [64])
    out = _tensor_var("out", [64])
    call = _op_call("tensor.cast", [a], {"target_type": DataType.FP16, "mode": 0})
    assign = ir.AssignStmt(out, call, _span())
    func = _simple_function("f", [a], assign)
    code = torch_codegen(func)
    assert ".to(torch.float16)" in code


@pytest.mark.parametrize("saturation", [None, "off"])
def test_tile_cast_preserves_region_and_saturation(saturation):
    src = _tile_var("src", [2, 4])
    call = ir.op.tile.cast(src, DataType.INT32, mode="round", saturation_mode=saturation)
    out = ir.Var("out", call.type, _span())
    body = ir.SeqStmts([ir.AssignStmt(out, call, _span()), ir.ReturnStmt([out], _span())], _span())
    code = torch_codegen(_simple_function("convert", [src], body, [out.type]))
    ns: dict[str, Any] = {}
    exec(code, ns)  # noqa: S102
    values = torch.tensor([[1.5, -2.5, 3e9, -3e9]]).repeat(2, 1)
    setattr(values, "_pypto_valid_shape", (1, 4))
    setattr(values, "_pypto_full_shape", (2, 4))

    result = ns["convert"](values)
    # Native overflow on some hosts already saturates, so check the emitted policy too.
    assert f"saturation_mode={int(saturation != 'off')}" in code
    expected = values.to(torch.int32)
    expected[:, :2] = torch.tensor([2, -3])
    if saturation != "off":
        expected[:, 2:] = torch.tensor([2**31 - 1, -(2**31)])
    torch.testing.assert_close(result, expected)
    assert result._pypto_valid_shape == (1, 4)
    assert result._pypto_full_shape == (2, 4)


def test_nested_call_arg_preserves_call_codegen():
    """Nested call arg (cast(slice(...))) should emit slice expression, not tuple."""
    hidden_states = _tensor_var("hidden_states", [16, 512], DataType.BF16)
    out = _tensor_var("out", [16, 512], DataType.FP32)
    shapes = _make_tuple(_int(16), _int(512))
    offsets = _make_tuple(_int(0), _int(0))
    slice_call = _op_call("tensor.slice", [hidden_states, shapes, offsets])
    cast_call = _op_call("tensor.cast", [slice_call], {"target_type": DataType.FP32, "mode": 2})
    assign = ir.AssignStmt(out, cast_call, _span())
    func = _simple_function("f", [hidden_states], assign)
    code = torch_codegen(func)

    assert "_tensor_slice(hidden_states, (0, 0), (16, 512)).to(torch.float32)" in code
    assert "(0, 0).to(torch.float32)" not in code


def test_tensor_row_reduction():
    """tensor.row_sum/max/min should emit appropriate reductions."""
    a = _tensor_var("a", [64, 128])
    out = _tensor_var("out", [64, 1])
    call = _op_call("tensor.row_sum", [a])
    assign = ir.AssignStmt(out, call, _span())
    func = _simple_function("f", [a], assign)
    code = torch_codegen(func)
    assert ".sum(dim=-1, keepdim=True)" in code


# ---------------------------------------------------------------------------
# Test: tile ops
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("explicit_shape", [False, True])
def test_tile_load_store(explicit_shape):
    """tile.load and tile.store should emit _tile_load/_tile_store helpers."""
    tensor = _tensor_var("t", [256, 256])
    offsets = _make_tuple(_int(0), _int(0))
    shapes = _make_tuple(_int(64), _int(64))
    valid_shape = _make_tuple(_int(64), _int(64))
    tile = _tile_var("tile", [64, 64])
    output = _tensor_var("out", [1, 256, 256] if explicit_shape else [256, 256])
    off2 = _make_tuple(_int(0), _int(64), _int(0)) if explicit_shape else _make_tuple(_int(64), _int(0))

    load_call = _op_call(
        "tile.load",
        [tensor, offsets, shapes, valid_shape],
        {"target_memory": ir.MemorySpace.Vec},
    )
    store_args: list[ir.Expr] = [tile, off2, output]
    if explicit_shape:
        store_args.append(_make_tuple(_int(1), _int(64), _int(64)))
    store_call = _op_call("tile.store", store_args)

    body = ir.SeqStmts(
        [
            ir.AssignStmt(tile, load_call, _span()),
            ir.EvalStmt(store_call, _span()),
        ],
        _span(),
    )
    func = _simple_function("f", [tensor, output], body)
    code = torch_codegen(func)
    assert "_tile_load" in code
    assert "_tile_store" in code


def test_scalar_read_keeps_its_value_across_an_aliasing_write():
    @pl.program
    class Snapshot:
        @pl.function(type=pl.FunctionType.AIV)
        def core(self, src: pl.InOut[pl.Tensor[[1], pl.INT32]], dst: pl.Out[pl.Tensor[[1], pl.INT32]]):
            old = pl.read(src, 0)
            pl.write(src, 0, old + old)
            pl.write(dst, 0, old)

    namespace: dict[str, Any] = {}
    exec(torch_codegen(Snapshot), namespace)  # noqa: S102
    src = torch.tensor([7], dtype=torch.int32)
    dst = torch.zeros_like(src)
    namespace["core"](src, dst)
    assert src.item() == 14
    assert dst.item() == 7


@pytest.mark.parametrize(("rows", "cols"), [(0, 10), (7, 0), (5, 11), (8, 16)])
def test_tile_store_reads_arithmetic_result_valid_region(rows, cols):
    """Fresh Torch results lose tensor attributes but retain the IR operation's valid extent."""

    @pl.program
    class Partial:
        @pl.function(type=pl.FunctionType.InCore)
        def core(
            self,
            src: pl.Tensor[[8, 16], pl.FP32],
            dst: pl.InOut[pl.Tensor[[8, 16], pl.FP32]],
            height: pl.Scalar[pl.INDEX],
            width: pl.Scalar[pl.INDEX],
        ):
            x = pl.load(src, [0, 0], [8, 16], valid_shape=[height, width])
            y = pl.tile.adds(x, 3.0)
            pl.store(y, [0, 0], dst)

    namespace: dict[str, Any] = {}
    exec(torch_codegen(Partial), namespace)  # noqa: S102
    source = torch.arange(128, dtype=torch.float32).reshape(8, 16)
    result = torch.full_like(source, -99.0)
    expected = result.clone()
    expected[:rows, :cols] = source[:rows, :cols] + 3.0
    namespace["core"](source, result, rows, cols)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_unscaled_mat_move_reference_preserves_relu_and_cast():
    acc = ir.Var("acc", ir.TileType([16, 32], DataType.FP32, memory_space=ir.MemorySpace.Acc), _span())
    call = ir.op.tile.move(acc, ir.MemorySpace.Mat, dtype=DataType.FP16, pre_relu=True)
    func = _simple_function("relu_move", [acc], ir.ReturnStmt([call], _span()))
    assert "torch.relu(acc).to(torch.float16)" in torch_codegen(func)


def test_vector_fixpipe_move_rejected_by_torch_codegen():
    acc = ir.Var("acc", ir.TileType([16, 32], DataType.INT32, memory_space=ir.MemorySpace.Acc), _span())
    scale = ir.Var(
        "scale", ir.TileType([1, 32], DataType.UINT64, memory_space=ir.MemorySpace.Scaling), _span()
    )
    call = ir.op.tile.move(acc, ir.MemorySpace.Mat, pre_quant=scale, dtype=DataType.FP16)
    func = _simple_function("per_channel", [acc, scale], ir.EvalStmt(call, _span()))
    with pytest.raises(ValueError, match="does not implement per-channel FIXPIPE conversion for tile.move"):
        torch_codegen(func)


@pytest.mark.parametrize("control", ["zero", "relu", "fp32", "int64", "uint64", "per_channel"])
def test_assemble_fixpipe_epilogues_are_rejected_by_torch_codegen(control):
    acc_type = DataType.FP32 if control == "relu" else DataType.INT32
    acc = ir.Var("acc", ir.TileType([16, 32], acc_type, memory_space=ir.MemorySpace.Acc), _span())
    mat = ir.Var("mat", ir.TileType([16, 32], DataType.FP16, memory_space=ir.MemorySpace.Mat), _span())
    params = [mat, acc]
    if control in ("zero", "relu"):
        call = ir.op.tile.assemble(
            mat, acc, [0, 0], pre_quant=0.0 if control == "zero" else None, pre_relu=control == "relu"
        )
    else:
        if control == "per_channel":
            param_type = ir.TileType([1, 32], DataType.UINT64, memory_space=ir.MemorySpace.Scaling)
        else:
            param_type = ir.ScalarType(
                {"fp32": DataType.FP32, "int64": DataType.INT64, "uint64": DataType.UINT64}[control]
            )
        scale = ir.Var("scale", param_type, _span())
        params.append(scale)
        call = ir.op.tile.assemble(mat, acc, [0, 0], pre_quant=scale)
    func = _simple_function("scaled_insert", params, ir.EvalStmt(call, _span()))
    with pytest.raises(ValueError, match="does not implement FIXPIPE epilogues for tile.assemble"):
        torch_codegen(func)


@pytest.mark.parametrize("packed", [False, True])
def test_runtime_scalar_store_reference(packed):
    acc = ir.Var("acc", ir.TileType([16, 32], DataType.INT32, memory_space=ir.MemorySpace.Acc), _span())
    scale = _scalar("scale", DataType.INT64 if packed else DataType.FP32)
    out = _tensor_var("out", [16, 32], DataType.FP16)
    call = ir.op.tile.store(acc, [0, 0], out, pre_quant=scale)
    func = _simple_function("f", [acc, scale, out], ir.EvalStmt(call, _span()))
    namespace: dict[str, Any] = {}
    exec(torch_codegen(func), namespace)  # noqa: S102
    source = torch.arange(-256, 256, dtype=torch.int32).reshape(16, 32)
    target = torch.zeros_like(source, dtype=torch.float16)
    namespace["f"](source, 0xBF400000 if packed else -0.75, target)
    torch.testing.assert_close(target, (source.float() * -0.75).half())
    if packed:
        with pytest.raises(ValueError, match="packed FIXPIPE mode bits"):
            namespace["f"](source, 0xDEADBEEFBF400000, target)


def test_per_column_store_reference_uses_source_columns_inside_nd_window():
    acc = ir.Var("acc", ir.TileType([16, 32], DataType.INT32, memory_space=ir.MemorySpace.Acc), _span())
    scale = ir.Var(
        "scale", ir.TileType([1, 48], DataType.INT64, memory_space=ir.MemorySpace.Scaling), _span()
    )
    out = _tensor_var("out", [2, 32, 64], DataType.INT8)
    call = ir.op.tile.store(acc, [1, 8, 16], out, shapes=[1, 16, 32], pre_quant=scale, pre_relu=True)
    func = _simple_function("f", [acc, scale, out], ir.EvalStmt(call, _span()))
    namespace: dict[str, Any] = {}
    exec(torch_codegen(func), namespace)  # noqa: S102
    source = torch.arange(-256, 256, dtype=torch.int32).reshape(16, 32)
    factors = ((torch.arange(48) % 7).float() - 3) / 8
    words = ((factors.view(torch.int32).long() & 0xFFFFFFFF) | (1 << 46))[None, :]
    target = torch.full((2, 32, 64), 29, dtype=torch.int8)
    expected = target.clone()
    expected[1, 8:24, 16:48] = (source.relu() * factors[:32]).round().clamp(-128, 127).to(torch.int8)
    namespace["f"](source, words, target)
    torch.testing.assert_close(target, expected)


@pytest.mark.parametrize(
    "dst_dtype,torch_dtype", [(pl.FP32, torch.float32), (pl.BF16, torch.bfloat16), (pl.FP16, torch.float16)]
)
def test_a5_fixpipe_reference_matches_hardware_scale_and_float_overflow(dst_dtype, torch_dtype):
    acc = ir.Var("acc", ir.TileType([16, 32], DataType.FP32, memory_space=ir.MemorySpace.Acc), _span())
    scale = _scalar("scale", DataType.FP32)
    out = _tensor_var("out", [16, 32], dst_dtype)
    call = ir.op.tile.store(acc, [0, 0], out, pre_quant=scale)
    func = _simple_function("f", [acc, scale, out], ir.EvalStmt(call, _span()))
    namespace: dict[str, Any] = {}
    exec(torch_codegen(func, backend_type=backend.BackendType.Ascend950), namespace)  # noqa: S102
    source = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0, 1.3203125, 2.0784912109375, 0.0]).repeat(16, 4)
    for control, effective in [(0x3F80FDFD, 0x3F80E000), (0x7F7FFFFF, 0x7F7FE000)]:
        output = torch.empty_like(source, dtype=torch_dtype)
        coefficient, expected = torch.tensor([control, effective], dtype=torch.int32).view(torch.float32)
        namespace["f"](source, coefficient.item(), output)
        torch.testing.assert_close(output, (source * expected).to(torch_dtype), rtol=0, atol=0)


@pytest.mark.parametrize("arch", [backend.BackendType.Ascend910, backend.BackendType.Ascend950])
def test_fixpipe_reference_limits_a5_scale_precision_to_the_selected_target(arch):
    acc = ir.Var("acc", ir.TileType([16, 32], DataType.INT32, memory_space=ir.MemorySpace.Acc), _span())
    scale = _scalar("scale", DataType.FP32)
    out = _tensor_var("out", [16, 32], DataType.FP16)
    call = ir.op.tile.store(acc, [0, 0], out, pre_quant=scale)
    func = _simple_function("f", [acc, scale, out], ir.EvalStmt(call, _span()))
    namespace: dict[str, Any] = {}
    exec(torch_codegen(func, backend_type=arch), namespace)  # noqa: S102
    source = torch.ones(16, 32, dtype=torch.int32)
    output = torch.empty_like(source, dtype=torch.float16)
    scale_bits = torch.tensor(0x3F80FDFD, dtype=torch.int32)
    namespace["f"](source, scale_bits.view(torch.float32).item(), output)
    expected = 1.0068359375 if arch == backend.BackendType.Ascend950 else 1.0078125
    torch.testing.assert_close(output, torch.full_like(output, expected), rtol=0, atol=0)


@pytest.mark.parametrize(
    "dtype,torch_dtype,c0",
    [
        (DataType.FP32, torch.float32, 8),
        (DataType.FP32, torch.float32, 16),
        (DataType.INT32, torch.int32, 16),
    ],
)
def test_nz_store_reference_respects_c0(dtype, torch_dtype, c0):
    source = torch.arange(32 * 32, dtype=torch_dtype).reshape(32, 32)
    seed = torch.full((32, 64), -100, dtype=torch_dtype)
    expected = seed.clone()
    expected[:, 16:48] = source
    view = ir.TensorView(layout=ir.TensorLayout.NZ, c0=c0)
    acc = ir.Var("acc", ir.TileType([32, 32], dtype, memory_space=ir.MemorySpace.Acc), _span())
    out = ir.Var("out", ir.TensorType([32, 64], dtype, tensor_view=view), _span())
    store = _op_call("tile.store", [acc, _make_tuple(_int(0), _int(16)), out])
    func = _simple_function("writeback", [acc, out], ir.EvalStmt(store, _span()))
    namespace: dict[str, Any] = {}
    exec(torch_codegen(func), namespace)  # noqa: S102

    def pack(x):
        return x.reshape(2, 16, 64 // c0, c0).permute(2, 0, 1, 3).contiguous().reshape(32, 64)

    actual = pack(seed)
    namespace["writeback"](source, actual)
    torch.testing.assert_close(actual, pack(expected), rtol=0, atol=0)


@pytest.mark.parametrize("layout", ["nd", "nz", "blocked_nz"])
def test_runtime_scalar_store_reference_writes_only_selected_panel(layout):
    source = torch.arange(-256, 256, dtype=torch.int32).reshape(16, 32)
    expected = torch.full((3, 16, 64), 11, dtype=torch.float16)
    expected[1, :, 16:48] = source.float() * -0.75
    shape, offsets, window = [3, 16, 64], [1, 0, 16], [1, 16, 32]
    view = None
    if layout != "nd":
        view = ir.TensorView(layout=ir.TensorLayout.NZ)
        expected = expected.reshape(3, 1, 16, 4, 16).permute(0, 3, 1, 2, 4).contiguous()
        if layout == "blocked_nz":
            shape, offsets, window = [3, 4, 1, 16, 16], [1, 1, 0, 0, 0], [1, 2, 1, 16, 16]
    acc = ir.Var("acc", ir.TileType([16, 32], DataType.INT32, memory_space=ir.MemorySpace.Acc), _span())
    scale = _scalar("scale", DataType.FP32)
    out = ir.Var("out", ir.TensorType(shape, DataType.FP16, tensor_view=view), _span())
    call = ir.op.tile.store(acc, offsets, out, shapes=window, pre_quant=scale)
    func = _simple_function("f", [acc, scale, out], ir.EvalStmt(call, _span()))
    namespace: dict[str, Any] = {}
    exec(torch_codegen(func), namespace)  # noqa: S102
    target = torch.full(shape, 11, dtype=torch.float16)
    namespace["f"](source, -0.75, target)
    torch.testing.assert_close(target, expected.reshape(shape))


@pytest.mark.parametrize("blocked", [False, True])
def test_reference_nz_dma_reinterprets_equal_width_values_with_nonzero_offsets(blocked):
    span = _span()
    layout = ir.TensorView(layout=ir.TensorLayout.NZ)
    src_shape = [1, 4, 4, 16, 16] if blocked else [64, 64]
    dst_shape = [1, 6, 4, 16, 16] if blocked else [64, 96]
    src = ir.Var("src", ir.TensorType(src_shape, pl.INT16, tensor_view=layout), span)
    dst = ir.Var("dst", ir.TensorType(dst_shape, pl.BF16, tensor_view=layout), span)
    offsets = [0, 1, 1, 0, 0] if blocked else [16, 16]
    sizes = [1, 2, 2, 16, 16] if blocked else [32, 32]
    read = ir.op.tile.load(src, offsets, sizes, target_memory=ir.MemorySpace.Vec)
    local = ir.Var("local", ir.TileType([32, 32], pl.INT16, memory_space=ir.MemorySpace.Vec), span)
    to = [0, 2, 1, 0, 0] if blocked else [16, 32]
    write = ir.op.tile.store(local, to, dst, shapes=sizes, atomic=1)
    body = ir.SeqStmts([ir.AssignStmt(local, read, span), ir.EvalStmt(write, span)], span)
    namespace: dict[str, Any] = {}
    exec(torch_codegen(_simple_function("copy", [src, dst], body)), namespace)  # noqa: S102

    def pack(x, shape):
        return x.reshape(4, 16, -1, 16).permute(2, 0, 1, 3).contiguous().reshape(shape)

    values = (torch.arange(4096).reshape(64, 64) % 33 - 16).bfloat16()
    expected = torch.full((64, 96), 23, dtype=torch.bfloat16)
    actual = pack(expected, dst_shape).clone()
    expected[16:48, 32:64] += values[16:48, 16:48]
    namespace["copy"](pack(values.view(torch.int16), src_shape), actual)
    torch.testing.assert_close(actual, pack(expected, dst_shape), rtol=0, atol=0)


def test_tile_transpose_view():
    """tile.transpose_view should emit .mT (matrix transpose of the trailing dims)."""
    src = _tile_var("src", [64, 32])
    view = _tile_var("view", [32, 64])

    call = _op_call("tile.transpose_view", [src])
    assign = ir.AssignStmt(view, call, _span())
    func = _simple_function("f", [src], assign)
    code = torch_codegen(func)
    assert ".mT" in code


def test_tile_compute_ops():
    """Tile compute ops should emit torch equivalents."""
    a = _tile_var("a", [64, 64])
    b = _tile_var("b", [64, 64])
    out = _tile_var("out", [64, 64])

    call = _op_call("tile.add", [a, b])
    assign = ir.AssignStmt(out, call, _span())
    func = _simple_function("f", [a, b], assign)
    code = torch_codegen(func)
    assert "torch.add(a, b)" in code


@pytest.mark.parametrize(
    ("op_name", "expected_expr"),
    [
        ("addc", "(a + b + carry)"),
        ("subc", "(a - b + carry)"),
        ("addsc", "(a + 2.0 + carry)"),
        ("subsc", "(a - 2.0 + carry)"),
    ],
)
def test_tile_carry_codegen_and_execution(op_name, expected_expr):
    """Carry-in debug references use ``+ carry`` for add and subtract forms."""
    a = _tile_var("a", [2, 2])
    carry = _tile_var("carry", [2, 2])
    out = _tile_var("out", [2, 2])
    if op_name in {"addc", "subc"}:
        b = _tile_var("b", [2, 2])
        args: list[ir.Expr] = [a, b, carry]
        params: list[ir.Var] = [a, b, carry]
    else:
        args = [a, _float(2.0), carry]
        params = [a, carry]

    call = _op_call(f"tile.{op_name}", args)
    body = ir.SeqStmts(
        [ir.AssignStmt(out, call, _span()), ir.ReturnStmt([out], _span())],
        _span(),
    )
    func = _simple_function("carry_ref", params, body, [out.type])
    code = torch_codegen(func)
    assert expected_expr in code

    ns: dict = {}
    exec(code, ns)  # noqa: S102
    a_value = torch.tensor([[5.0, -3.0], [8.0, 1.0]])
    carry_value = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    if op_name in {"addc", "subc"}:
        b_value = torch.tensor([[2.0, 4.0], [-1.0, 3.0]])
        actual = ns["carry_ref"](a_value, b_value, carry_value)
        expected = a_value + b_value + carry_value if op_name == "addc" else a_value - b_value + carry_value
    else:
        actual = ns["carry_ref"](a_value, carry_value)
        expected = a_value + 2.0 + carry_value if op_name == "addsc" else a_value - 2.0 + carry_value
    assert torch.equal(actual, expected)


# (op leaf, expected torch snippet) for the integer bitwise / shift family. The
# reference map registers these for the `tensor` and `tile` prefixes from one shared
# loop, so both namespaces are asserted below (issue #2216).
_BITWISE_REFERENCE = [
    ("and", "torch.bitwise_and(a, b)"),
    ("or", "torch.bitwise_or(a, b)"),
    ("xor", "torch.bitwise_xor(a, b)"),
    ("shl", "(a << b)"),
    ("shr", "(a >> b)"),
]


@pytest.mark.parametrize(("op_leaf", "expected"), _BITWISE_REFERENCE)
def test_tensor_bitwise_ops(op_leaf, expected):
    """Tensor bitwise/shift ops have a torch reference implementation."""
    a = _tensor_var("a", [64, 64], DataType.INT16)
    b = _tensor_var("b", [64, 64], DataType.INT16)
    out = _tensor_var("out", [64, 64], DataType.INT16)

    call = _op_call(f"tensor.{op_leaf}", [a, b])
    func = _simple_function("f", [a, b], ir.AssignStmt(out, call, _span()))
    assert expected in torch_codegen(func)


@pytest.mark.parametrize(("op_leaf", "expected"), _BITWISE_REFERENCE)
def test_tile_bitwise_ops_still_covered(op_leaf, expected):
    """Moving the tile entries into the shared prefix loop must not drop them."""
    a = _tile_var("a", [64, 64], DataType.INT16)
    b = _tile_var("b", [64, 64], DataType.INT16)
    out = _tile_var("out", [64, 64], DataType.INT16)

    # tile.xor takes a trailing scratch operand that the reference ignores.
    if op_leaf == "xor":
        tmp = _tile_var("tmp", [64, 64], DataType.INT16)
        call = _op_call("tile.xor", [a, b, tmp])
        func = _simple_function("f", [a, b, tmp], ir.AssignStmt(out, call, _span()))
    else:
        call = _op_call(f"tile.{op_leaf}", [a, b])
        func = _simple_function("f", [a, b], ir.AssignStmt(out, call, _span()))
    assert expected in torch_codegen(func)


@pytest.mark.parametrize(
    ("op_leaf", "expected"),
    [
        ("ands", "torch.bitwise_and(a, 3)"),
        ("ors", "torch.bitwise_or(a, 3)"),
        ("xors", "torch.bitwise_xor(a, 3)"),
        ("shls", "(a << 3)"),
        ("shrs", "(a >> 3)"),
    ],
)
def test_tensor_bitwise_scalar_ops(op_leaf, expected):
    """The tensor-scalar bitwise/shift forms have a torch reference too."""
    a = _tensor_var("a", [64], DataType.INT16)
    out = _tensor_var("out", [64], DataType.INT16)

    call = _op_call(f"tensor.{op_leaf}", [a, ir.ConstInt(3, DataType.INT16, _span())])
    func = _simple_function("f", [a], ir.AssignStmt(out, call, _span()))
    assert expected in torch_codegen(func)


def test_bitwise_not_reference():
    """tensor.not / tile.not map to torch.bitwise_not."""
    for prefix, var_factory in (("tensor", _tensor_var), ("tile", _tile_var)):
        a = var_factory("a", [64], DataType.INT16)
        out = var_factory("out", [64], DataType.INT16)
        call = _op_call(f"{prefix}.not", [a])
        func = _simple_function("f", [a], ir.AssignStmt(out, call, _span()))
        assert "torch.bitwise_not(a)" in torch_codegen(func)


def test_tile_sels_and_prelu():
    """Selection and PReLU debug codegen must ignore scratch operands."""
    mask = _tile_var("mask", [16, 32], DataType.UINT8)
    src = _tile_var("src", [16, 16])
    slope = _tile_var("slope", [16, 16])
    sels_tmp = _tile_var("sels_tmp", [1, 32], DataType.UINT8)
    prelu_tmp = _tile_var("prelu_tmp", [17, 32], DataType.UINT8)
    sels_out = _tile_var("sels_out", [16, 16])
    prelu_out = _tile_var("prelu_out", [16, 16])

    sels_call = _op_call("tile.sels", [mask, src, sels_tmp, _float(-1.0)])
    prelu_call = _op_call("tile.prelu", [src, slope, prelu_tmp])
    body = ir.SeqStmts(
        [
            ir.AssignStmt(sels_out, sels_call, _span()),
            ir.AssignStmt(prelu_out, prelu_call, _span()),
        ],
        _span(),
    )
    func = _simple_function("f", [mask, src, slope, sels_tmp, prelu_tmp], body)

    code = torch_codegen(func)

    assert "torch.where(mask, src, -1.0)" in code
    assert "torch.where(src > 0, src, src * slope)" in code


def test_tile_matmul_acc():
    """tile.matmul_acc should emit (acc + _cube_matmul(lhs, rhs))."""
    acc = _tile_var("acc", [64, 64])
    a = _tile_var("a", [64, 128])
    b = _tile_var("b", [128, 64])
    out = _tile_var("out", [64, 64])

    call = _op_call("tile.matmul_acc", [acc, a, b])
    assign = ir.AssignStmt(out, call, _span())
    func = _simple_function("f", [acc, a, b], assign)
    code = torch_codegen(func)
    assert "acc + _cube_matmul(a, b, accumulator=True)" in code


def test_tile_matmul_acc_runtime_init_cond_overwrites():
    """A runtime init_cond must overwrite the accumulator, not accumulate into it."""

    @pl.program
    class SplitKFromNonZeroAcc:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            seed: pl.Tensor[[16, 16], pl.FP32],
            lhs: pl.Tensor[[16, 32], pl.FP32],
            rhs: pl.Tensor[[32, 16], pl.FP32],
            output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            # A *non-zero* accumulator is what separates overwrite from
            # accumulate; the tile.create zero seed the compiler emits today
            # makes the two coincide. Seeding it with a matmul both keeps the
            # accumulator in Acc and gives it a value the k0 == 0 step must drop.
            seed_tile: pl.Tile[[16, 16], pl.FP32] = pl.load(
                seed, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat
            )
            head: pl.Tile[[16, 16], pl.FP32] = pl.load(
                lhs, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat
            )
            acc_tile: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Acc] = pl.matmul(seed_tile, head)
            for k0 in pl.range(0, 32, 16):
                a: pl.Tile[[16, 16], pl.FP32] = pl.load(
                    lhs, [0, k0], [16, 16], target_memory=pl.MemorySpace.Mat
                )
                b: pl.Tile[[16, 16], pl.FP32] = pl.load(
                    rhs, [k0, 0], [16, 16], target_memory=pl.MemorySpace.Mat
                )
                acc_tile = pl.matmul_acc(acc_tile, a, b, init_cond=(k0 == 0))
            return pl.store(acc_tile, [0, 0], output)

    code = torch_codegen(SplitKFromNonZeroAcc)
    assert "_acc_init(acc_tile, _cube_matmul(a, b, accumulator=True), (k0 == 0))" in code

    ns: dict = {}
    exec(code, ns)  # noqa: S102
    seed = torch.full((16, 16), 3.0)
    lhs = torch.ones(16, 32)
    rhs = torch.ones(32, 16)
    out = torch.zeros(16, 16)
    ns["kernel"](seed, lhs, rhs, out)

    # k0 == 0 overwrites the seeded accumulator; k0 == 16 accumulates into it.
    overwrite = lhs[:, :16] @ rhs[:16, :] + lhs[:, 16:] @ rhs[16:, :]
    assert torch.allclose(out, overwrite)
    # Dropping the predicate would fold the seed product in instead.
    assert not torch.allclose(out, seed @ lhs[:, :16] + overwrite)


def test_tile_matmul_acc_literal_init_cond_folds():
    """A literal init_cond picks one arm outright, mirroring the pto backend."""

    @pl.program
    class MatmulAccInitTrue:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            lhs: pl.Tensor[[16, 16], pl.FP32],
            rhs: pl.Tensor[[16, 16], pl.FP32],
            output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            a: pl.Tile[[16, 16], pl.FP32] = pl.load(lhs, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat)
            b: pl.Tile[[16, 16], pl.FP32] = pl.load(rhs, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat)
            acc: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Acc] = pl.matmul(a, b)
            out_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.matmul_acc(acc, a, b, init_cond=True)
            return pl.store(out_tile, [0, 0], output)

    @pl.program
    class MatmulAccInitFalse:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            lhs: pl.Tensor[[16, 16], pl.FP32],
            rhs: pl.Tensor[[16, 16], pl.FP32],
            output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            a: pl.Tile[[16, 16], pl.FP32] = pl.load(lhs, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat)
            b: pl.Tile[[16, 16], pl.FP32] = pl.load(rhs, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat)
            acc: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Acc] = pl.matmul(a, b)
            out_tile: pl.Tile[[16, 16], pl.FP32] = pl.tile.matmul_acc(acc, a, b, init_cond=False)
            return pl.store(out_tile, [0, 0], output)

    # True selects the overwrite arm outright -- the accumulator drops out.
    assert "out_tile = _cube_matmul(a, b, accumulator=True)" in torch_codegen(MatmulAccInitTrue)
    # False selects the accumulating arm, identical to carrying no predicate.
    assert "out_tile = (acc + _cube_matmul(a, b, accumulator=True))" in torch_codegen(MatmulAccInitFalse)


def test_tile_gemv_acc_runtime_init_cond_overwrites():
    """GEMV carries the same predicate as matmul, so the reference must honour it.

    ``tile.gemv_acc`` shares the ``_tile_matmul_acc`` handler -- GEMV is a matmul
    whose M is 1 on the same cube MAD. This pins that the shared handler reads
    the predicate for GEMV too, rather than modelling an overwrite as an
    accumulate.
    """

    @pl.program
    class GemvSplitKFromNonZeroAcc:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            seed: pl.Tensor[[1, 32], pl.FP32],
            seed_rhs: pl.Tensor[[32, 16], pl.FP32],
            lhs: pl.Tensor[[1, 64], pl.FP32],
            rhs: pl.Tensor[[64, 16], pl.FP32],
            output: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
        ) -> pl.Tensor[[1, 16], pl.FP32]:
            # Seed with a plain gemv so the accumulator is both Acc-resident and
            # non-zero -- a zero seed would make overwrite and accumulate agree.
            seed_tile = pl.load(seed, [0, 0], [1, 32], target_memory=pl.MemorySpace.Mat)
            seed_rhs_tile = pl.load(seed_rhs, [0, 0], [32, 16], target_memory=pl.MemorySpace.Mat)
            acc_tile = pl.tile.gemv(seed_tile, seed_rhs_tile)
            for k0 in pl.range(0, 64, 32):
                a = pl.load(lhs, [0, k0], [1, 32], target_memory=pl.MemorySpace.Mat)
                b = pl.load(rhs, [k0, 0], [32, 16], target_memory=pl.MemorySpace.Mat)
                acc_tile = pl.tile.gemv_acc(acc_tile, a, b, init_cond=(k0 == 0))
            return pl.store(acc_tile, [0, 0], output)

    code = torch_codegen(GemvSplitKFromNonZeroAcc)
    assert "_acc_init(acc_tile, _cube_matmul(a, b, accumulator=True), (k0 == 0))" in code

    ns: dict = {}
    exec(code, ns)  # noqa: S102
    seed = torch.full((1, 32), 3.0)
    seed_rhs = torch.full((32, 16), 2.0)
    lhs = torch.ones(1, 64)
    rhs = torch.ones(64, 16)
    out = torch.zeros(1, 16)
    ns["kernel"](seed, seed_rhs, lhs, rhs, out)

    # k0 == 0 overwrites the seeded accumulator; k0 == 32 accumulates into it.
    overwrite = lhs[:, :32] @ rhs[:32, :] + lhs[:, 32:] @ rhs[32:, :]
    assert torch.allclose(out, overwrite)
    # Dropping the predicate would fold the seed product in instead.
    assert not torch.allclose(out, seed @ seed_rhs + overwrite)


def test_tensor_matmul_acc_init_cond_with_transpose():
    """tensor.matmul_acc must honour init_cond alongside a_trans/b_trans."""

    @pl.program
    class TensorSplitK:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            acc: pl.Tensor[[16, 16], pl.FP32],
            # a_trans=True, so lhs is [K=32, M=16] and the product is [16, 16].
            lhs: pl.Tensor[[32, 16], pl.FP32],
            rhs: pl.Tensor[[32, 16], pl.FP32],
            output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            result: pl.Tensor[[16, 16], pl.FP32] = acc
            for k0 in pl.range(0, 2):
                result = pl.matmul_acc(result, lhs, rhs, a_trans=True, init_cond=(k0 == 0))
            return pl.assemble(output, result, [0, 0])

    code = torch_codegen(TensorSplitK)
    assert "_acc_init(result, _cube_matmul(lhs.mT, rhs), (k0 == 0))" in code


def test_tile_cmp():
    """tile.cmp should emit correct comparison operator."""
    a = _tile_var("a", [64])
    b = _tile_var("b", [64])
    out = _tile_var("mask", [64])

    # cmp_type=2 is LT
    call = _op_call("tile.cmp", [a, b], {"cmp_type": 2})
    assign = ir.AssignStmt(out, call, _span())
    func = _simple_function("f", [a, b], assign)
    code = torch_codegen(func)
    assert "(a < b)" in code


def test_tile_get_block_idx():
    """tile.get_block_idx should emit 0."""
    out = _scalar("idx", DataType.UINT64)
    call = _op_call("tile.get_block_idx", [])
    assign = ir.AssignStmt(out, call, _span())
    func = _simple_function("f", [], assign)
    code = torch_codegen(func)
    assert "idx = 0" in code


# ---------------------------------------------------------------------------
# Test: format-2 merge sort
# ---------------------------------------------------------------------------


def _proposals(dtype: torch.dtype, keys: list[int], indices: list[int]) -> torch.Tensor:
    """Pack 8-byte proposals without converting index bits to floating-point values."""
    records = torch.empty((len(keys), 2), dtype=torch.int32)
    records[:, 1] = torch.tensor(indices, dtype=torch.int32)
    lanes = records.view(dtype)
    lanes[:, 0] = torch.tensor(keys, dtype=dtype)
    if dtype == torch.float16:
        # Nonzero padding includes signaling NaNs to catch floating-point round trips.
        records.view(torch.int16)[:, 1] = torch.arange(len(keys), dtype=torch.int16) + 0x7C01
    return lanes.reshape(1, -1)


def test_tile_mrgsort_format2_issue_3926() -> None:
    """The gate reference slices a 32-column result out of a wider scratch tile."""

    @pl.jit
    def merge(x: pl.Tensor[[1, 32], pl.FP32], y: pl.Out[pl.Tensor[[1, 32], pl.FP32]]):
        for row in pl.spmd(1):
            first = pl.load(x, [row, 0], [1, 16], target_memory=pl.Mem.Vec)
            second = pl.load(x, [row, 16], [1, 16], target_memory=pl.Mem.Vec)
            scratch = pl.create_tile([1, 48], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            merged = pl.tile.mrgsort(first, second, tmp=scratch)
            y = pl.store(pl.tile.slice(merged, [1, 32], [0, 0]), [row, 0], y)
        return y

    namespace: dict[str, Any] = {}
    exec(torch_codegen(merge.specialize(), check_shapes=True), namespace)
    indices = [0, 1, 2, 0x7FC01234, 0x7F800001, *range(5, 16)]
    even = _proposals(torch.float32, list(range(16, 0, -2)), indices[::2])
    odd = _proposals(torch.float32, list(range(15, 0, -2)), indices[1::2])
    x = torch.cat([even, odd], dim=1)
    actual = namespace["merge"](x, torch.empty_like(x))
    assert torch.equal(actual[0, ::2], torch.arange(16, 0, -1, dtype=torch.float32))
    assert torch.equal(actual.view(torch.int32)[0, 1::2], torch.tensor(indices, dtype=torch.int32))


def _run_mrgsort_format2(
    srcs: list[torch.Tensor], *, tmp_cols: int | None = None, exhausted: bool = False
) -> torch.Tensor:
    """Run the IR call with the deduced result type so shape checks cover both forms."""
    dtype = DataType.FP16 if srcs[0].dtype == torch.float16 else DataType.FP32
    make_var = _tensor_var if tmp_cols is None else _tile_var
    params = [make_var(f"src{k}", list(src.shape), dtype) for k, src in enumerate(srcs)]
    args = list(srcs)
    if tmp_cols is None:
        call = ir.op.tensor.mrgsort_format2(*params, exhausted=exhausted)
    else:
        # Only the shape of tmp contributes to the result, even when its dtype differs.
        params.append(_tile_var("tmp", [1, tmp_cols], DataType.INT32))
        args.append(torch.ones((1, tmp_cols), dtype=torch.int32))
        call = ir.op.tile.mrgsort_format2(*params, exhausted=exhausted)
    out = ir.Var("out", call.type, _span())
    body = ir.SeqStmts([ir.AssignStmt(out, call, _span()), ir.ReturnStmt([out], _span())], _span())
    func = _simple_function("merge", params, body, [out.type])
    namespace: dict[str, Any] = {}
    exec(torch_codegen(func, check_shapes=True), namespace)
    return namespace["merge"](*args)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("tile", [True, False], ids=["tile", "tensor"])
@pytest.mark.parametrize(
    ("ways", "order"),
    [
        (2, [4, 0, 1, 2, 5, 3, 6]),
        (3, [4, 0, 7, 1, 2, 5, 8, 3, 6]),
        (4, [9, 4, 0, 7, 1, 2, 5, 8, 10, 3, 6]),
    ],
)
def test_mrgsort_format2_stable_proposals(
    dtype: torch.dtype, tile: bool, ways: int, order: list[int]
) -> None:
    # Positions in the concatenated inputs. At key 5 src0's larger indices win
    # in FIFO order, while at key 1 its smaller index wins. Neither uses index order.
    srcs = [
        _proposals(dtype, [9, 5, 5, 1], [1, 9, 8, 0]),
        _proposals(dtype, [10, 5, 1], [0x7F800001, 2, 0x7FC01234]),
        _proposals(dtype, [8, 5], [3, 4]),
        _proposals(dtype, [11, 5], [5, 6]),
    ][:ways]
    records = torch.cat([src.view(torch.uint8).reshape(-1, 8) for src in srcs])
    expected = records[order].reshape(1, -1).view(dtype)
    # A slice starting one lane into storage is contiguous but unaligned for int64.
    srcs[1] = torch.cat([torch.zeros((1, 1), dtype=dtype), srcs[1]], dim=1)[:, 1:]
    if tile:
        expected = torch.cat([expected, torch.zeros((1, 8), dtype=dtype)], dim=1)
    actual = _run_mrgsort_format2(srcs, tmp_cols=expected.shape[1] if tile else None)
    assert actual.dtype == dtype
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("tmp_cols", [1, 4, 5])
def test_tile_mrgsort_format2_truncation(tmp_cols: int) -> None:
    srcs = [_proposals(torch.float32, [8, 6], [1, 2]), _proposals(torch.float32, [9, 7], [3, 4])]
    actual = _run_mrgsort_format2(srcs, tmp_cols=tmp_cols)
    # A leftover column cannot hold half of a proposal.
    expected = torch.zeros((1, tmp_cols))
    if tmp_cols >= 4:
        expected[:, :4] = _proposals(torch.float32, [9, 8], [3, 1])
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("tmp_cols", [None, 10], ids=["tensor", "tile"])
def test_mrgsort_format2_exhausted(tmp_cols: int | None) -> None:
    srcs = [_proposals(torch.float32, [8, 6, 4], [1, 2, 3]), _proposals(torch.float32, [9, 7], [4, 5])]
    actual = _run_mrgsort_format2(srcs, tmp_cols=tmp_cols, exhausted=True)
    # The second source runs out at 7, leaving 6 and 4 unread.
    expected = _proposals(torch.float32, [9, 8, 7, 0, 0], [4, 1, 5, 0, 0])
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("valid_cols", [0, 8, 9])
@pytest.mark.parametrize("exhausted", [False, True])
def test_tile_mrgsort_format2_valid_shape(valid_cols: int, exhausted: bool) -> None:
    namespace: dict[str, Any] = {}
    exec(torch_codegen_module._PREAMBLE, namespace)
    x = _proposals(torch.float32, list(range(8, 0, -1)), list(range(8)))
    first = namespace["_tile_load"](x, (0, 0), (1, 16), (1, valid_cols))
    # Masked zeros would outrank the negative key if the merge read beyond valid_shape.
    second = _proposals(torch.float32, [-1], [42])
    actual = _run_mrgsort_format2([first, second], tmp_cols=18, exhausted=exhausted)
    expected = torch.zeros((1, 18))
    complete_cols = valid_cols // 2 * 2
    expected[:, :complete_cols] = x[:, :complete_cols]
    if not exhausted:
        expected[:, complete_cols : complete_cols + 2] = second
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("count", [1, 5])
def test_mrgsort_format2_handler_arity(count: int) -> None:
    srcs = [f"src{k}" for k in range(count)]
    with pytest.raises(ValueError, match="2-4 sources and tmp"):
        torch_codegen_module._handle_tile_mrgsort_format2([*srcs, "tmp"], {})
    with pytest.raises(ValueError, match="2-4 sources"):
        torch_codegen_module._handle_tensor_mrgsort_format2(srcs, {})


def test_mrgsort_format2_invalid_inputs() -> None:
    # Exercise runtime checks directly, since IR type deduction rejects mixed dtypes.
    namespace: dict[str, Any] = {}
    exec(torch_codegen_module._PREAMBLE, namespace)
    merge = namespace["_tile_mrgsort_format2"]
    src = torch.zeros((1, 16))
    multirow = torch.zeros((2, 16))
    for count in (1, 5):
        with pytest.raises(ValueError, match="2-4 sources"):
            merge([src] * count, src)
    with pytest.raises(ValueError, match="src1.*single-row"):
        merge([src, multirow], src)
    with pytest.raises(ValueError, match="tmp.*single-row"):
        merge([src, src], multirow)
    with pytest.raises(ValueError, match="float16 or float32.*int32"):
        merge([src.int(), src.int()], src)
    with pytest.raises(ValueError, match="src1.*match src0 dtype"):
        merge([src, src.half()], src)


# ---------------------------------------------------------------------------
# Test: SSA for loop conversion
# ---------------------------------------------------------------------------


def test_for_loop_with_iter_args():
    """ForStmt with iter_args should be converted to imperative mutable pattern."""
    i = _scalar("i")
    init_val = _float(0.0)
    acc_type = ir.ScalarType(DataType.FP32)
    acc = ir.IterArg("acc", acc_type, init_val, _span())
    x = _scalar("x", DataType.FP32)

    # Body: new_acc = acc + x; yield new_acc
    new_acc = _scalar("new_acc", DataType.FP32)
    add_expr = ir.Add(acc, x, DataType.FP32, _span())
    body = ir.ControlFlowBody([ir.AssignStmt(new_acc, add_expr, _span())], [new_acc], _span(), _span())

    result = _scalar("result", DataType.FP32)
    for_stmt = ir.ForStmt(i, _int(0), _int(10), _int(1), [acc], body, [result], _span())

    func = _simple_function("f", [x], for_stmt)
    code = torch_codegen(func)

    # Should have: acc = 0.0 (init), for i in range(0, 10, 1):, acc = ... (yield)
    assert "acc = 0.0" in code
    assert "for i in range(0, 10, 1):" in code
    # The yield should assign back to acc
    assert "acc = " in code


# ---------------------------------------------------------------------------
# Test: while loop
# ---------------------------------------------------------------------------


def test_while_loop_with_iter_args():
    """WhileStmt with iter_args should convert to imperative mutable pattern."""
    init_val = _int(0)
    acc = ir.IterArg("counter", ir.ScalarType(DataType.INT64), init_val, _span())

    # Condition: counter < 10
    cond = ir.Lt(acc, _int(10), DataType.BOOL, _span())

    # Body: counter = counter + 1; yield counter
    one = _int(1)
    new_counter = _scalar("new_counter")
    add_expr = ir.Add(acc, one, DataType.INT64, _span())
    body = ir.ControlFlowBody(
        [ir.AssignStmt(new_counter, add_expr, _span())], [new_counter], _span(), _span()
    )

    result = _scalar("result")
    while_stmt = ir.WhileStmt(cond, [acc], body, [result], _span())

    func = _simple_function("f", [], while_stmt)
    code = torch_codegen(func)

    assert "counter = 0" in code
    assert "while" in code


# ---------------------------------------------------------------------------
# Test: if/else with return_vars
# ---------------------------------------------------------------------------


def test_if_else_with_return_vars():
    """IfStmt with return_vars should use yield to assign in each branch."""
    cond_var = _scalar("cond", DataType.BOOL)
    a = _scalar("a", DataType.FP32)
    b = _scalar("b", DataType.FP32)

    result = _scalar("result", DataType.FP32)
    then_body = ir.ControlFlowBody([], [a], _span(), _span())
    else_body = ir.ControlFlowBody([], [b], _span(), _span())

    if_stmt = ir.IfStmt(cond_var, then_body, else_body, [result], _span())
    func = _simple_function("f", [cond_var, a, b], if_stmt)
    code = torch_codegen(func)

    assert "if cond:" in code
    assert "else:" in code
    # Both branches should assign to result
    assert "result = a" in code
    assert "result = b" in code


# ---------------------------------------------------------------------------
# Test: system ops (no-ops)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "op_name",
    [
        "system.sync_src",
        "system.sync_set",
        "system.sync_wait",
        "system.set_flag",
        "system.wait_flag",
        "system.set_ffts",
    ],
)
def test_system_ops_are_noops(op_name):
    """System ops should emit no-op comments."""
    params = []
    if op_name == "system.sync_src":
        call = _op_call(op_name, [], {"set_pipe": 4, "wait_pipe": 5, "event_id": 0})
    elif op_name in ("system.sync_set", "system.sync_wait"):
        call = _op_call(op_name, [], {"pipe": ir.PipeType.MTE2, "event_id": 0})
    elif op_name in ("system.set_flag", "system.wait_flag"):
        call = _op_call(
            op_name,
            [],
            {"src_pipe": ir.PipeType.MTE2, "dst_pipe": ir.PipeType.V, "event_id": 0},
        )
    else:
        workspace = _tensor_var("workspace", [256], DataType.INT64)
        params = [workspace]
        call = _op_call(op_name, [workspace])
    body = ir.EvalStmt(call, _span())
    func = _simple_function("f", params, body)
    code = torch_codegen(func)
    assert f"# {op_name.split('.')[-1]}" in code


# ---------------------------------------------------------------------------
# Test: cross-core pipe ops
# ---------------------------------------------------------------------------


def test_pipe_ops():
    """tile.tpush/tpop should emit pipe simulation."""
    tile = _tile_var("tile", [64, 64])
    push_call = _op_call("tile.tpush_to_aiv", [tile], {"split": 0})
    body = ir.EvalStmt(push_call, _span())
    func = _simple_function("f", [tile], body)
    code = torch_codegen(func)
    assert "_cross_core_rt.push_to_aiv(tile, 0)" in code


def test_get_subblock_idx():
    """tile.get_subblock_idx should emit thread-local lane helper."""
    idx = _scalar("idx", DataType.INDEX)
    call = _op_call("tile.get_subblock_idx", [])
    assign = ir.AssignStmt(idx, call, _span())
    ret = ir.ReturnStmt([idx], _span())
    body = ir.SeqStmts([assign, ret], _span())
    func = _simple_function("f", [], body, [ir.ScalarType(DataType.INDEX)])
    code = torch_codegen(func)
    assert "_get_subblock_idx()" in code
    ns: dict = {}
    exec(code, ns)  # noqa: S102
    assert ns["f"]() == 0


def test_group_cross_core_split_runs_with_runtime_scheduler():
    """Group calls with split cross-core ops should route through _run_group_call."""

    @pl.program
    class SplitCrossCoreProgram:
        @pl.function(type=pl.FunctionType.AIC, attrs={"split": pl.SplitMode.UP_DOWN})
        def cross_aic(
            self,
            inp: pl.Tensor[[4, 2], pl.FP32],
            out: pl.Out[pl.Tensor[[4, 2], pl.FP32]],
        ):
            recv: pl.Tile[[4, 2], pl.FP32, pl.MemorySpace.Mat] = pl.tpop_from_aiv(
                shape=[4, 2], dtype=pl.FP32, split=1
            )
            out = pl.store(recv, [0, 0], out)

        @pl.function(type=pl.FunctionType.AIV, attrs={"split": pl.SplitMode.UP_DOWN})
        def cross_aiv(
            self,
            inp: pl.Tensor[[4, 2], pl.FP32],
            out: pl.Out[pl.Tensor[[4, 2], pl.FP32]],
        ) -> pl.Tensor[[4, 2], pl.FP32]:
            lane: pl.Scalar[pl.INDEX] = pl.tile.get_subblock_idx()
            tile: pl.Tile[[2, 2], pl.FP32, pl.MemorySpace.Vec] = pl.load(inp, [lane * 2, 0], [2, 2])
            pl.tpush_to_aic(tile, split=1)
            return out

        @pl.function(type=pl.FunctionType.Group, attrs={"split": pl.SplitMode.UP_DOWN})
        def cross(
            self,
            inp: pl.Tensor[[4, 2], pl.FP32],
            out: pl.Out[pl.Tensor[[4, 2], pl.FP32]],
        ) -> pl.Tensor[[4, 2], pl.FP32]:
            self.cross_aic(inp, out)
            result: pl.Tensor[[4, 2], pl.FP32] = self.cross_aiv(inp, out)
            return result

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            inp: pl.Tensor[[4, 2], pl.FP32],
            out: pl.Out[pl.Tensor[[4, 2], pl.FP32]],
        ) -> pl.Tensor[[4, 2], pl.FP32]:
            return self.cross(inp, out)

    code = torch_codegen(SplitCrossCoreProgram)
    assert "_run_group_call('cross'" in code
    ns: dict = {}
    exec(code, ns)  # noqa: S102
    src = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    dst = torch.zeros_like(src)
    out = ns["main"](src, dst)
    assert torch.allclose(out, src)


def test_group_cross_core_left_right_c2v_runs_with_runtime_scheduler():
    """LEFT_RIGHT split C->V path should route through _run_group_call and preserve data."""

    @pl.program
    class SplitLeftRightC2VProgram:
        @pl.function(type=pl.FunctionType.AIC, attrs={"split": pl.SplitMode.LEFT_RIGHT})
        def cross_aic(
            self,
            inp: pl.Tensor[[2, 4], pl.FP32],
            out: pl.Out[pl.Tensor[[2, 4], pl.FP32]],
        ):
            tile: pl.Tile[[2, 4], pl.FP32, pl.MemorySpace.Mat] = pl.load(
                inp, [0, 0], [2, 4], target_memory=pl.MemorySpace.Mat
            )
            pl.tpush_to_aiv(tile, split=2)

        @pl.function(type=pl.FunctionType.AIV, attrs={"split": pl.SplitMode.LEFT_RIGHT})
        def cross_aiv(
            self,
            inp: pl.Tensor[[2, 4], pl.FP32],
            out: pl.Out[pl.Tensor[[2, 4], pl.FP32]],
        ) -> pl.Tensor[[2, 4], pl.FP32]:
            lane: pl.Scalar[pl.INDEX] = pl.tile.get_subblock_idx()
            recv: pl.Tile[[2, 2], pl.FP32, pl.MemorySpace.Vec] = pl.tpop_from_aic(
                shape=[2, 2], dtype=pl.FP32, split=2
            )
            out = pl.store(recv, [0, lane * 2], out)
            return out

        @pl.function(type=pl.FunctionType.Group, attrs={"split": pl.SplitMode.LEFT_RIGHT})
        def cross(
            self,
            inp: pl.Tensor[[2, 4], pl.FP32],
            out: pl.Out[pl.Tensor[[2, 4], pl.FP32]],
        ) -> pl.Tensor[[2, 4], pl.FP32]:
            self.cross_aic(inp, out)
            result: pl.Tensor[[2, 4], pl.FP32] = self.cross_aiv(inp, out)
            return result

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            inp: pl.Tensor[[2, 4], pl.FP32],
            out: pl.Out[pl.Tensor[[2, 4], pl.FP32]],
        ) -> pl.Tensor[[2, 4], pl.FP32]:
            return self.cross(inp, out)

    code = torch_codegen(SplitLeftRightC2VProgram)
    assert "_run_group_call('cross'" in code
    ns: dict = {}
    exec(code, ns)  # noqa: S102
    src = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    dst = torch.zeros_like(src)
    out = ns["main"](src, dst)
    assert torch.allclose(out, src)


@pytest.mark.parametrize("pipe_id", [0, 7])
def test_group_cross_core_no_split_bidirect_runs_with_runtime_scheduler(pipe_id):
    """No-split bidirectional path should run concurrently without deadlock."""

    @pl.program
    class NoSplitBidirectProgram:
        @pl.function(type=pl.FunctionType.AIC)
        def cross_aic(
            self,
            inp: pl.Tensor[[4, 2], pl.FP32],
            out: pl.Out[pl.Tensor[[4, 2], pl.FP32]],
        ):
            recv: pl.Tile[[4, 2], pl.FP32, pl.MemorySpace.Mat] = pl.tpop_from_aiv(
                shape=[4, 2], dtype=pl.FP32, split=0, id=pipe_id
            )
            twice: pl.Tile[[4, 2], pl.FP32, pl.MemorySpace.Mat] = pl.add(recv, recv)
            pl.tpush_to_aiv(twice, split=0, id=pipe_id)

        @pl.function(type=pl.FunctionType.AIV)
        def cross_aiv(
            self,
            inp: pl.Tensor[[4, 2], pl.FP32],
            out: pl.Out[pl.Tensor[[4, 2], pl.FP32]],
        ) -> pl.Tensor[[4, 2], pl.FP32]:
            tile: pl.Tile[[4, 2], pl.FP32, pl.MemorySpace.Vec] = pl.load(inp, [0, 0], [4, 2])
            pl.tpush_to_aic(tile, split=0, id=pipe_id)
            recv: pl.Tile[[4, 2], pl.FP32, pl.MemorySpace.Vec] = pl.tpop_from_aic(
                shape=[4, 2], dtype=pl.FP32, split=0, id=pipe_id
            )
            out = pl.store(recv, [0, 0], out)
            return out

        @pl.function(type=pl.FunctionType.Group)
        def cross(
            self,
            inp: pl.Tensor[[4, 2], pl.FP32],
            out: pl.Out[pl.Tensor[[4, 2], pl.FP32]],
        ) -> pl.Tensor[[4, 2], pl.FP32]:
            self.cross_aic(inp, out)
            result: pl.Tensor[[4, 2], pl.FP32] = self.cross_aiv(inp, out)
            return result

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            inp: pl.Tensor[[4, 2], pl.FP32],
            out: pl.Out[pl.Tensor[[4, 2], pl.FP32]],
        ) -> pl.Tensor[[4, 2], pl.FP32]:
            return self.cross(inp, out)

    code = torch_codegen(NoSplitBidirectProgram)
    assert "_run_group_call('cross'" in code
    if pipe_id:
        assert code.count(f"pipe_id={pipe_id})") == 4
    ns: dict = {}
    exec(code, ns)  # noqa: S102
    src = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    dst = torch.zeros_like(src)
    out = ns["main"](src, dst)
    assert torch.allclose(out, src * 2)


def test_sequential_group_after_dual_aiv_dispatch():
    """The second Group sends one V2C payload even though the first sends two."""

    @pl.program
    class Groups:
        @pl.function(type=pl.FunctionType.AIV)
        def dual_send(self, x: pl.Tensor[[4, 2], pl.FP32], y: pl.Out[pl.Tensor[[4, 2], pl.FP32]]):
            pl.func_attr({"dual_aiv_dispatch": True})
            tile = pl.load(x, [0, 0], [4, 2])
            pl.tpush_to_aic(tile, split=0)

        @pl.function(type=pl.FunctionType.AIV)
        def single_send(self, x: pl.Tensor[[4, 2], pl.FP32], y: pl.Out[pl.Tensor[[4, 2], pl.FP32]]):
            tile = pl.load(x, [0, 0], [4, 2])
            pl.tpush_to_aic(tile, split=0)

        @pl.function(type=pl.FunctionType.AIC)
        def receive(self, x: pl.Tensor[[4, 2], pl.FP32], y: pl.Out[pl.Tensor[[4, 2], pl.FP32]]):
            tile = pl.tpop_from_aiv(shape=[4, 2], dtype=pl.FP32, split=0)
            pl.store(tile, [0, 0], y)

        @pl.function(type=pl.FunctionType.Group)
        def dual(self, x: pl.Tensor[[4, 2], pl.FP32], y: pl.Out[pl.Tensor[[4, 2], pl.FP32]]):
            self.dual_send(x, y)
            self.receive(x, y)

        @pl.function(type=pl.FunctionType.Group)
        def single(self, x: pl.Tensor[[4, 2], pl.FP32], y: pl.Out[pl.Tensor[[4, 2], pl.FP32]]):
            self.single_send(x, y)
            self.receive(x, y)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            x: pl.Tensor[[4, 2], pl.FP32],
            tmp: pl.Out[pl.Tensor[[4, 2], pl.FP32]],
            y: pl.Out[pl.Tensor[[4, 2], pl.FP32]],
        ):
            self.dual(x, tmp)
            self.single(tmp, y)

    ns: dict[str, Any] = {}
    exec(torch_codegen(Groups, backend_type=backend.BackendType.Ascend910), ns)  # noqa: S102
    assert set(ns["_GROUP_META"]) == {"dual"}
    x = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    y = torch.zeros_like(x)
    ns["main"](x, torch.zeros_like(x), y)
    torch.testing.assert_close(y, x, rtol=0, atol=0)


@pytest.mark.parametrize("pipe_id", [0, 7])
@pytest.mark.parametrize("plain_init", ["implicit", "default", "fp32"])
@pytest.mark.parametrize("check_shapes", [False, True])
def test_ordinary_groups_reset_c2v_epilogue(pipe_id, plain_init, check_shapes):
    """An ordinary Group uses its own epilogue even if it has no explicit pipe initializer."""
    plain_aic = plain_aiv = ""
    if plain_init != "implicit":
        options = ", c2v_dtype=pl.FP32" if plain_init == "fp32" else ""
        plain_aic = f"""
        peer = pl.import_peer_buffer(name="plain", peer_func="plain_consumer")
        pl.aic_initialize_pipe(c2v_consumer_buf=peer, dir_mask=1,
            slot_size=32768, slot_num=2, id={pipe_id}{options})"""
        plain_aiv = f"""
        buf = pl.reserve_buffer(name="plain", size=65536)
        pl.aiv_initialize_pipe(c2v_consumer_buf=buf, dir_mask=1,
            slot_size=32768, slot_num=2, id={pipe_id}{options})"""
    source = f"""@pl.program
class SequentialGroups:
    @pl.function(type=pl.FunctionType.AIC)
    def producer(self, a: pl.Tensor[[64, 128], pl.FP32],
                 b: pl.Tensor[[128, 128], pl.FP32],
                 out: pl.Out[pl.Tensor[[64, 128], pl.BF16]],
                 raw: pl.Out[pl.Tensor[[64, 128], pl.FP32]]):
        peer = pl.import_peer_buffer(name="rounded", peer_func="consumer")
        pl.aic_initialize_pipe(c2v_consumer_buf=peer, dir_mask=1,
            slot_size=16384, slot_num=2, id={pipe_id}, c2v_dtype=pl.BF16, pre_relu=True)
        a_mat = pl.load(a, [0, 0], [64, 128], target_memory=pl.Mem.Mat)
        b_mat = pl.load(b, [0, 0], [128, 128], target_memory=pl.Mem.Mat)
        left = pl.move(a_mat, target_memory=pl.Mem.Left)
        right = pl.move(b_mat, target_memory=pl.Mem.Right)
        acc = pl.matmul(left, right)
        pl.tpush_to_aiv(acc, split=0, id={pipe_id})
        pl.store(acc, [0, 0], raw)

    @pl.function(type=pl.FunctionType.AIV)
    def consumer(self, a: pl.Tensor[[64, 128], pl.FP32],
                 b: pl.Tensor[[128, 128], pl.FP32],
                 out: pl.Out[pl.Tensor[[64, 128], pl.BF16]],
                 raw: pl.Out[pl.Tensor[[64, 128], pl.FP32]]):
        buf = pl.reserve_buffer(name="rounded", size=32768)
        pl.aiv_initialize_pipe(c2v_consumer_buf=buf, dir_mask=1,
            slot_size=16384, slot_num=2, id={pipe_id}, c2v_dtype=pl.BF16, pre_relu=True)
        value = pl.tpop_from_aic(shape=[64, 128], dtype=pl.BF16, split=0, id={pipe_id})
        pl.store(value, [0, 0], out)
        pl.tfree_to_aic(value, id={pipe_id})

    @pl.function(type=pl.FunctionType.Group)
    def rounded(self, a: pl.Tensor[[64, 128], pl.FP32],
                b: pl.Tensor[[128, 128], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 128], pl.BF16]],
                raw: pl.Out[pl.Tensor[[64, 128], pl.FP32]]):
        self.producer(a, b, out, raw)
        self.consumer(a, b, out, raw)

    @pl.function(type=pl.FunctionType.AIC)
    def plain_producer(self, a: pl.Tensor[[64, 128], pl.FP32],
                       b: pl.Tensor[[128, 128], pl.FP32],
                       out: pl.Out[pl.Tensor[[64, 128], pl.FP32]]):{plain_aic}
        a_mat = pl.load(a, [0, 0], [64, 128], target_memory=pl.Mem.Mat)
        b_mat = pl.load(b, [0, 0], [128, 128], target_memory=pl.Mem.Mat)
        left = pl.move(a_mat, target_memory=pl.Mem.Left)
        right = pl.move(b_mat, target_memory=pl.Mem.Right)
        acc = pl.matmul(left, right)
        pl.tpush_to_aiv(acc, split=0, id={pipe_id})

    @pl.function(type=pl.FunctionType.AIV)
    def plain_consumer(self, a: pl.Tensor[[64, 128], pl.FP32],
                       b: pl.Tensor[[128, 128], pl.FP32],
                       out: pl.Out[pl.Tensor[[64, 128], pl.FP32]]):{plain_aiv}
        value = pl.tpop_from_aic(shape=[64, 128], dtype=pl.FP32, split=0, id={pipe_id})
        pl.store(value, [0, 0], out)
        pl.tfree_to_aic(value, id={pipe_id})

    @pl.function(type=pl.FunctionType.Group)
    def plain(self, a: pl.Tensor[[64, 128], pl.FP32],
              b: pl.Tensor[[128, 128], pl.FP32],
              out: pl.Out[pl.Tensor[[64, 128], pl.FP32]]):
        self.plain_producer(a, b, out)
        self.plain_consumer(a, b, out)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, a: pl.Tensor[[64, 128], pl.FP32],
             b: pl.Tensor[[128, 128], pl.FP32],
             rounded_out: pl.Out[pl.Tensor[[64, 128], pl.BF16]],
             plain_out: pl.Out[pl.Tensor[[64, 128], pl.FP32]],
             raw: pl.Out[pl.Tensor[[64, 128], pl.FP32]]):
        self.rounded(a, b, rounded_out, raw)
        self.plain(a, b, plain_out)
"""
    namespace: dict[str, Any] = {}
    exec(torch_codegen(pl.parse(source), check_shapes=check_shapes), namespace)  # noqa: S102
    assert namespace["_GROUP_META"] == {}
    a = torch.zeros(64, 128)
    a[:, :2] = 1
    b = torch.zeros(128, 128)
    b[0] = torch.tensor([1.0, 1.0078125, -1.0, -1.0078125] * 32)
    b[1] = torch.tensor([2**-8, 2**-11, -(2**-8), -(2**-11)] * 32)
    expected = a @ b
    rounded = torch.empty_like(expected, dtype=torch.bfloat16)
    plain = torch.empty_like(expected)
    raw = torch.empty_like(expected)
    for _ in range(3):
        namespace["main"](a, b, rounded, plain, raw)
        torch.testing.assert_close(rounded, expected.clamp_min(0).to(torch.bfloat16), rtol=0, atol=0)
        torch.testing.assert_close(plain, expected, rtol=0, atol=0)
        torch.testing.assert_close(raw, expected, rtol=0, atol=0)
        assert namespace["_cross_core_rt"].snapshot(pipe_id)["to_aiv"] == 0


@pytest.mark.parametrize("pipe_id", [0, 7])
@pytest.mark.parametrize("dir_mask", [1, 3])
def test_default_c2v_initializer_keeps_other_pipe_epilogues(pipe_id, dir_mask):
    """Reset one payload contract without dropping queued data or another pipe's epilogue."""
    namespace: dict[str, Any] = {}
    exec(torch_codegen_module._PREAMBLE, namespace)  # noqa: S102
    runtime = namespace["_cross_core_rt"]
    other_id = 7 if pipe_id == 0 else 0
    runtime.initialize_c2v_pipe(torch.bfloat16, True, pipe_id)
    runtime.initialize_c2v_pipe(torch.bfloat16, True, other_id)
    acc = torch.tensor([[-1.00390625, 1.00390625]], dtype=torch.float32)
    original = acc.clone()
    runtime.push_to_aiv(acc, 0, pipe_id=other_id)
    code = torch_codegen_module._handle_aic_initialize_pipe([], {"dir_mask": dir_mask, "id": pipe_id})
    exec(code, namespace)  # noqa: S102
    runtime.push_to_aiv(acc, 0, pipe_id=pipe_id)
    torch.testing.assert_close(runtime.pop_from_aic(0, pipe_id), original, rtol=0, atol=0)
    torch.testing.assert_close(
        runtime.pop_from_aic(0, other_id), original.clamp_min(0).to(torch.bfloat16), rtol=0, atol=0
    )
    torch.testing.assert_close(acc, original, rtol=0, atol=0)


def test_v2c_only_initializer_preserves_c2v_epilogue():
    """A V2C-only initializer does not replace the C2V contract on the same ID."""
    namespace: dict[str, Any] = {}
    exec(torch_codegen_module._PREAMBLE, namespace)  # noqa: S102
    runtime = namespace["_cross_core_rt"]
    runtime.initialize_c2v_pipe(torch.bfloat16, True, 7)
    code = torch_codegen_module._handle_aic_initialize_pipe([], {"dir_mask": 2, "id": 7})
    exec(code, namespace)  # noqa: S102
    acc = torch.tensor([[-1.00390625, 1.00390625]], dtype=torch.float32)
    runtime.push_to_aiv(acc, 0, pipe_id=7)
    torch.testing.assert_close(
        runtime.pop_from_aic(0, 7), acc.clamp_min(0).to(torch.bfloat16), rtol=0, atol=0
    )


def test_split_mode_to_int_invalid_value_raises():
    """Invalid split value should fail fast with a clear error."""
    with pytest.raises(ValueError, match="Invalid split mode"):
        torch_codegen_module._split_mode_to_int("bad_split")


@pytest.fixture
def _reference_fifo_namespace():
    # Execute only the trusted helper definitions, never a generated kernel or simulator.
    namespace: dict[str, Any] = {}
    exec(torch_codegen_module._PREAMBLE, namespace)
    return namespace


@pytest.mark.parametrize("split", [1, 2])
@pytest.mark.parametrize("pipe_id", [0, 7])
@pytest.mark.parametrize("explicit", [False, True])
def test_v2c_fifo_frame_order_follows_physical_aiv(_reference_fifo_namespace, split, pipe_id, explicit):
    """One producer can advance two frames without pairing with itself."""
    namespace = _reference_fifo_namespace
    runtime = namespace["_cross_core_rt"]
    set_lane = namespace["_set_subblock_idx"]
    axis = 0 if split == 1 else 1
    frames = [torch.arange(16).reshape(4, 4).float() + frame * 100 for frame in (0, 1)]
    other_id = 7 if pipe_id == 0 else 0
    other = torch.arange(16).reshape(4, 4).float() + 900
    for physical in (0, 1):
        set_lane(physical)
        # Physical AIV0 runs both iterations before AIV1 starts. Logical band
        # choice changes while each producer's FIFO frame sequence stays fixed.
        for frame in (0, 1):
            logical = physical ^ frame if explicit else physical
            kwargs = {"aiv_subblockid": logical} if explicit else {}
            runtime.push_to_aic(frames[frame].narrow(axis, logical * 2, 2), split, pipe_id, **kwargs)
        runtime.push_to_aic(other.narrow(axis, physical * 2, 2), split, other_id)
    for expected in frames:
        torch.testing.assert_close(runtime.pop_from_aiv(split, pipe_id), expected, rtol=0, atol=0)
    torch.testing.assert_close(runtime.pop_from_aiv(split, other_id), other, rtol=0, atol=0)


@pytest.mark.parametrize("split", [1, 2, 3, 4])
@pytest.mark.parametrize("pipe_id", [0, 7])
@pytest.mark.parametrize("explicit", [False, True])
def test_c2v_fifo_frame_order_follows_physical_aiv(_reference_fifo_namespace, split, pipe_id, explicit):
    """Each physical reader consumes its next frame, then selects its logical band."""
    namespace = _reference_fifo_namespace
    runtime = namespace["_cross_core_rt"]
    set_lane = namespace["_set_subblock_idx"]
    axis = 0 if split in (1, 3) else 1
    frames = [torch.arange(16).reshape(4, 4).float() + frame * 100 for frame in (0, 1)]
    other_id = 7 if pipe_id == 0 else 0
    other = torch.arange(16).reshape(4, 4).float() + 900
    valid_shape = [4, 4]
    if split in (3, 4):
        valid_shape[axis] = 3
    for tile, target_id in ((frames[0], pipe_id), (other, other_id), (frames[1], pipe_id)):
        setattr(tile, "_pypto_valid_shape", tuple(valid_shape))
        setattr(tile, "_pypto_full_shape", (4, 4))
        runtime.push_to_aiv(tile, split, pipe_id=target_id)
    for physical in (0, 1):
        set_lane(physical)
        for frame in (0, 1):
            logical = physical ^ frame if explicit else physical
            kwargs = {"aiv_subblockid": logical} if explicit else {}
            actual = runtime.pop_from_aic(split, pipe_id, **kwargs)
            torch.testing.assert_close(actual, frames[frame].narrow(axis, logical * 2, 2), rtol=0, atol=0)
            expected_valid = [4, 4]
            expected_valid[axis] = 1 if split in (3, 4) and logical == 1 else 2
            assert getattr(actual, "_pypto_valid_shape") == tuple(expected_valid)
        # Frame progress belongs to the pipe too, not to a global reader cursor.
        actual = runtime.pop_from_aic(split, other_id)
        torch.testing.assert_close(actual, other.narrow(axis, physical * 2, 2), rtol=0, atol=0)


def test_c2v_fifo_frame_readers_have_independent_storage(_reference_fifo_namespace):
    """A physical reader must not mutate another reader's queued GM band."""
    namespace = _reference_fifo_namespace
    runtime = namespace["_cross_core_rt"]
    tile = torch.arange(16).reshape(4, 4).float()
    runtime.push_to_aiv(tile, 1, pipe_id=7)
    namespace["_set_subblock_idx"](0)
    first = runtime.pop_from_aic(1, 7, aiv_subblockid=0)
    first.add_(100)
    namespace["_set_subblock_idx"](1)
    second = runtime.pop_from_aic(1, 7, aiv_subblockid=0)
    torch.testing.assert_close(second, tile[:2], rtol=0, atol=0)


def test_cross_core_split_merge_preserves_region_attrs():
    """Split/merge path should preserve valid/full region metadata."""
    ns: dict[str, Any] = {}
    exec(torch_codegen_module._PREAMBLE, ns)  # noqa: S102

    rt = ns["_cross_core_rt"]
    set_lane = ns["_set_subblock_idx"]

    tile = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    setattr(tile, "_pypto_valid_shape", (2, 3))
    setattr(tile, "_pypto_full_shape", (2, 4))

    rt.push_to_aiv(tile, 2)
    set_lane(0)
    lane0 = rt.pop_from_aic(2)
    set_lane(1)
    lane1 = rt.pop_from_aic(2)

    assert getattr(lane0, "_pypto_valid_shape", None) == (2, 2)
    assert getattr(lane1, "_pypto_valid_shape", None) == (2, 1)
    assert getattr(lane0, "_pypto_full_shape", None) == (2, 2)
    assert getattr(lane1, "_pypto_full_shape", None) == (2, 2)

    set_lane(0)
    rt.push_to_aic(lane0, 2)
    set_lane(1)
    rt.push_to_aic(lane1, 2)
    set_lane(0)
    merged = rt.pop_from_aiv(2)

    assert tuple(merged.shape) == (2, 4)
    assert getattr(merged, "_pypto_valid_shape", None) == (2, 3)
    assert getattr(merged, "_pypto_full_shape", None) == (2, 4)


@pytest.mark.parametrize("rows", [96, 160, 192])
def test_cross_core_split_valid_rows_uses_matmul_result_type(rows):
    """Matmul carries runtime row validity in IR even when its Torch result has no tile attribute."""

    @pl.program
    class Producer:
        @pl.function(type=pl.FunctionType.AIC)
        def produce(
            self,
            lhs: pl.Tensor[[192, 16], pl.FP32],
            rhs: pl.Tensor[[16, 16], pl.FP32],
            valid_rows: pl.Scalar[pl.INDEX],
        ):
            left = pl.move(
                pl.load(lhs, [0, 0], [192, 16], valid_shape=[valid_rows, 16]), target_memory=pl.Mem.Left
            )
            right = pl.move(pl.load(rhs, [0, 0], [16, 16]), target_memory=pl.Mem.Right)
            acc = pl.matmul(left, right)
            pl.tpush_to_aiv(acc, split=1)

    namespace: dict[str, Any] = {}
    exec(torch_codegen(Producer, backend_type=backend.BackendType.Ascend950), namespace)  # noqa: S102
    lhs = torch.arange(192 * 16, dtype=torch.float32).reshape(192, 16)
    rhs = torch.eye(16)
    namespace["produce"](lhs, rhs, rows)
    half = rows // 2
    for lane in (0, 1):
        namespace["_set_subblock_idx"](lane)
        payload = namespace["_cross_core_rt"].pop_from_aic(1)
        assert payload.shape == (96, 16)
        assert getattr(payload, "_pypto_valid_shape", None) == (half, 16)
        torch.testing.assert_close(payload[:half], lhs[lane * half : (lane + 1) * half])


def test_cross_core_rebalanced_split_slices_at_the_box_but_starts_at_the_stride():
    """`lane_stride` moves lane 1's START; the slice WIDTH stays the physical box.

    A ragged boundary rebalanced onto its valid region (16-row box, 13 valid,
    stride 7) gives both lanes the compiler's 8-row box — lane 0 rows 0-7 and
    lane 1 rows 7-14 — with per-lane valid extents 7 and 6. Cutting at the
    stride instead would hand the lanes 7- and 9-row payloads that no longer
    match the tile types the IR carries.
    """
    ns: dict[str, Any] = {}
    exec(torch_codegen_module._PREAMBLE, ns)  # noqa: S102

    rt = ns["_cross_core_rt"]
    set_lane = ns["_set_subblock_idx"]

    tile = torch.arange(16 * 2, dtype=torch.float32).reshape(16, 2)
    setattr(tile, "_pypto_valid_shape", (13, 2))
    setattr(tile, "_pypto_full_shape", (16, 2))

    rt.push_to_aiv(tile, 3, 7)
    set_lane(0)
    lane0 = rt.pop_from_aic(3)
    set_lane(1)
    lane1 = rt.pop_from_aic(3)

    assert tuple(lane0.shape) == (8, 2)
    assert tuple(lane1.shape) == (8, 2)
    # Lane 1 begins at the stride, not at the box half.
    assert torch.equal(lane0, tile[0:8])
    assert torch.equal(lane1, tile[7:15])
    # clamp(13 - lane * 7, 0, 7) -> 7 and 6.
    assert getattr(lane0, "_pypto_valid_shape", None) == (7, 2)
    assert getattr(lane1, "_pypto_valid_shape", None) == (6, 2)


def test_cross_core_odd_split_rejects_lanes_that_are_not_one_apart():
    """The _ODD codes exist to say "lane 1 is one cell shorter" — enforce it."""
    ns: dict[str, Any] = {}
    exec(torch_codegen_module._PREAMBLE, ns)  # noqa: S102

    rt = ns["_cross_core_rt"]
    tile = torch.zeros(16, 2, dtype=torch.float32)
    setattr(tile, "_pypto_valid_shape", (13, 2))

    # Box partition (stride 8) over 13 valid rows gives 8 and 5.
    with pytest.raises(ValueError, match="lanes one cell apart"):
        rt.push_to_aiv(tile, 3)


def test_cross_core_vector_to_cube_rejects_the_odd_codes():
    """pto-isa has no odd Vector -> Cube transport, so the runtime refuses it."""
    ns: dict[str, Any] = {}
    exec(torch_codegen_module._PREAMBLE, ns)  # noqa: S102

    rt = ns["_cross_core_rt"]
    tile = torch.zeros(8, 2, dtype=torch.float32)

    with pytest.raises(ValueError, match="Unsupported odd split mode for push_to_aic"):
        rt.push_to_aic(tile, 3)
    with pytest.raises(ValueError, match="Unsupported odd split mode for pop_from_aiv"):
        rt.pop_from_aiv(4)


def test_cross_core_no_split_dual_dispatch_runtime_pipe_pairing():
    """No-split dual-dispatch runtime should broadcast AIC->AIV and pair AIV->AIC traffic."""
    ns: dict[str, Any] = {}
    exec(torch_codegen_module._PREAMBLE, ns)  # noqa: S102

    rt = ns["_cross_core_rt"]
    set_lane = ns["_set_subblock_idx"]

    rt.reset(no_split_dual_aiv_dispatch=True)
    assert rt.snapshot()["no_split_dual_aiv_dispatch"] is True

    to_aiv_tile = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    rt.push_to_aiv(to_aiv_tile, 0)
    set_lane(0)
    lane0_recv = rt.pop_from_aic(0)
    set_lane(1)
    lane1_recv = rt.pop_from_aic(0)
    assert torch.equal(lane0_recv, to_aiv_tile)
    assert torch.equal(lane1_recv, to_aiv_tile)
    assert rt.snapshot()["to_aiv_dual_nosplit"] == {0: 0, 1: 0}

    lane0_tile = torch.full((2, 2), 1.0, dtype=torch.float32)
    lane1_tile = torch.full((2, 2), 2.0, dtype=torch.float32)
    set_lane(0)
    rt.push_to_aic(lane0_tile, 0)
    set_lane(1)
    rt.push_to_aic(lane1_tile, 0)
    set_lane(0)
    paired = rt.pop_from_aiv(0)
    assert torch.equal(paired, lane0_tile)
    assert rt.snapshot()["to_aic_dual_nosplit"] == {0: 0, 1: 0}


@pytest.mark.parametrize("split,dual", [(0, False), (0, True), (1, False), (2, False)])
def test_cross_core_pipe_ids_isolate_queues_in_both_directions(split, dual):
    """Reverse pipe order must not exchange payloads, including per-lane queues."""
    ns: dict[str, Any] = {}
    exec(torch_codegen_module._PREAMBLE, ns)  # noqa: S102
    rt = ns["_cross_core_rt"]
    set_lane = ns["_set_subblock_idx"]
    rt.reset(no_split_dual_aiv_dispatch=dual)
    payloads = {0: torch.full((4, 4), 1.0), 7: torch.full((4, 4), -3.0)}
    for pipe_id, payload in payloads.items():
        rt.push_to_aiv(payload, split, pipe_id=pipe_id)
    for pipe_id in (7, 0):
        for lane in range(2 if split or dual else 1):
            set_lane(lane)
            actual = rt.pop_from_aic(split, pipe_id=pipe_id)
            expected = payloads[pipe_id]
            if split:
                expected = rt._split_tile(expected, split)[lane]
            torch.testing.assert_close(actual, expected)

    for pipe_id, payload in payloads.items():
        parts = rt._split_tile(payload, split) if split else (payload, payload)
        for lane in range(2 if split or dual else 1):
            set_lane(lane)
            rt.push_to_aic(parts[lane], split, pipe_id=pipe_id)
    for pipe_id in (7, 0):
        actual = rt.pop_from_aiv(split, pipe_id=pipe_id)
        torch.testing.assert_close(actual, payloads[pipe_id])
    rt.reset()
    assert rt.snapshot(7)["to_aiv"] == 0
    assert rt.snapshot(7)["to_aic"] == 0


def test_mixed_kernel_timeout_cancels_waiters_and_runtime_recovers():
    """Timeout should wake blocked waiters without cancelling the next Group."""
    ns: dict[str, Any] = {}
    exec(torch_codegen_module._PREAMBLE, ns)  # noqa: S102

    ns["_PIPE_WAIT_TIMEOUT_SEC"] = 60.0
    ns["_MIXED_KERNEL_TIMEOUT_SEC"] = 0.2

    def blocked_aic(_x):
        ns["_cross_core_rt"].push_to_aiv(_x, 0, pipe_id=7)
        return ns["_cross_core_rt"].pop_from_aiv(0)

    cancelled = threading.Event()

    def blocked_aiv(_x):
        try:
            return ns["_cross_core_rt"].pop_from_aic(0)
        except RuntimeError as error:
            if "cancelled" in str(error):
                cancelled.set()
            raise

    ns["blocked_aic"] = blocked_aic
    ns["blocked_aiv"] = blocked_aiv

    with pytest.raises(RuntimeError, match="Mixed-kernel execution timeout"):
        ns["_run_mixed_kernels"](
            "blocked_group",
            {"aic": "blocked_aic", "aiv": "blocked_aiv", "split": 0},
            torch.tensor(0.0),
        )

    assert cancelled.wait(timeout=5)
    assert ns["_cross_core_rt"].snapshot(7)["to_aiv"] == 0

    def ok_aic(_x):
        return None

    def ok_aiv(_x):
        return torch.tensor([1.0], dtype=torch.float32)

    ns["ok_aic"] = ok_aic
    ns["ok_aiv"] = ok_aiv
    out = ns["_run_mixed_kernels"](
        "ok_group",
        {"aic": "ok_aic", "aiv": "ok_aiv", "split": 0},
        torch.tensor(0.0),
    )
    assert torch.equal(out, torch.tensor([1.0], dtype=torch.float32))


def test_mixed_kernel_retry_ignores_late_push_from_timed_out_worker():
    """The first producer resumes only after the retry is using the same pipe ID."""
    ns: dict[str, Any] = {}
    exec(torch_codegen_module._PREAMBLE, ns)  # noqa: S102
    resume = threading.Event()
    sent = threading.Event()

    def late_producer():
        if resume.wait(timeout=10):
            ns["_cross_core_rt"].push_to_aiv(torch.tensor([1.0]), 0)
            sent.set()

    def retry_producer():
        resume.set()
        assert sent.wait(timeout=5)
        ns["_cross_core_rt"].push_to_aiv(torch.tensor([2.0]), 0)

    def consume():
        return ns["_cross_core_rt"].pop_from_aic(0)

    ns.update(late=late_producer, retry=retry_producer, consume=consume)
    ns["_MIXED_KERNEL_TIMEOUT_SEC"] = 0.2
    try:
        with pytest.raises(RuntimeError, match="Mixed-kernel execution timeout"):
            ns["_run_mixed_kernels"]("first", {"aic": "late", "aiv": "consume"})

        ns["_MIXED_KERNEL_TIMEOUT_SEC"] = 10
        result = ns["_run_mixed_kernels"]("second", {"aic": "retry", "aiv": "consume"})
        torch.testing.assert_close(result, torch.tensor([2.0]))
    finally:
        resume.set()


def test_mixed_kernel_no_split_dual_aiv_dispatch_bidirect_pipe_runs():
    """No-split dual-dispatch bidirectional pipe should complete without deadlock."""
    ns: dict[str, Any] = {}
    exec(torch_codegen_module._PREAMBLE, ns)  # noqa: S102

    def aic(_x):
        recv = ns["_cross_core_rt"].pop_from_aiv(0)
        ns["_cross_core_rt"].push_to_aiv(recv + 10.0, 0)

    def aiv(_x):
        lane = ns["_get_subblock_idx"]()
        payload = torch.tensor([float(lane + 1)], dtype=torch.float32)
        ns["_cross_core_rt"].push_to_aic(payload, 0)
        recv = ns["_cross_core_rt"].pop_from_aic(0)
        if lane == 0:
            return recv
        return None

    ns["aic"] = aic
    ns["aiv"] = aiv
    out = ns["_run_mixed_kernels"](
        "dual_bidirect_group",
        {"aic": "aic", "aiv": "aiv", "split": 0, "dual_aiv_dispatch": True},
        torch.tensor(0.0),
    )
    assert torch.equal(out, torch.tensor([11.0], dtype=torch.float32))


def test_mixed_kernel_no_split_dual_aiv_dispatch_runs_two_lanes():
    """No-split + dual_aiv_dispatch should dispatch AIV on lane0 and lane1."""
    ns: dict[str, Any] = {}
    exec(torch_codegen_module._PREAMBLE, ns)  # noqa: S102

    lanes_seen: list[int] = []
    lane_lock = ns["threading"].Lock()

    def aic(_x):
        return None

    def aiv(_x):
        lane = ns["_get_subblock_idx"]()
        with lane_lock:
            lanes_seen.append(lane)
        if lane == 0:
            return torch.tensor([1.0], dtype=torch.float32)
        return None

    ns["aic"] = aic
    ns["aiv"] = aiv
    out = ns["_run_mixed_kernels"](
        "dual_dispatch_group",
        {"aic": "aic", "aiv": "aiv", "split": 0, "dual_aiv_dispatch": True},
        torch.tensor(0.0),
    )
    assert torch.equal(out, torch.tensor([1.0], dtype=torch.float32))
    assert sorted(lanes_seen) == [0, 1]


def test_mixed_kernel_no_split_without_dual_dispatch_runs_single_lane():
    """No-split without dual_aiv_dispatch should only run AIV lane0."""
    ns: dict[str, Any] = {}
    exec(torch_codegen_module._PREAMBLE, ns)  # noqa: S102

    lanes_seen: list[int] = []
    lane_lock = ns["threading"].Lock()

    def aic(_x):
        return None

    def aiv(_x):
        lane = ns["_get_subblock_idx"]()
        with lane_lock:
            lanes_seen.append(lane)
        return torch.tensor([1.0], dtype=torch.float32)

    ns["aic"] = aic
    ns["aiv"] = aiv
    out = ns["_run_mixed_kernels"](
        "single_dispatch_group",
        {"aic": "aic", "aiv": "aiv", "split": 0},
        torch.tensor(0.0),
    )
    assert torch.equal(out, torch.tensor([1.0], dtype=torch.float32))
    assert lanes_seen == [0]


# ---------------------------------------------------------------------------
# Test: preamble and program-level
# ---------------------------------------------------------------------------


def test_preamble_included():
    """Generated code should include the preamble with imports and helpers."""
    a = _tensor_var("a", [64])
    body = ir.ReturnStmt([a], _span())
    func = _simple_function("main", [a], body)
    code = torch_codegen(func)
    assert "import torch" in code
    assert "def _tile_load" in code
    assert "def _tile_store" in code


def test_program_with_multiple_functions():
    """torch_codegen on a Program should emit all functions."""
    a = _tensor_var("a", [64])
    b = _tensor_var("b", [64])
    f1 = _simple_function("func_a", [a], ir.ReturnStmt([a], _span()), [ir.TensorType([64], DataType.FP32)])
    f2 = _simple_function("func_b", [b], ir.ReturnStmt([b], _span()), [ir.TensorType([64], DataType.FP32)])
    prog = _program([f1, f2])
    code = torch_codegen(prog)
    assert "def func_a" in code
    assert "def func_b" in code


# ---------------------------------------------------------------------------
# Test: scope transparency
# ---------------------------------------------------------------------------


def test_scope_is_transparent():
    """ScopeStmt should not add any extra output, just emit the body."""
    a = _tensor_var("a", [64])
    b = _tensor_var("b", [64])
    call = _op_call("tensor.neg", [a])
    assign = ir.AssignStmt(b, call, _span())
    scope = ir.InCoreScopeStmt(body=assign, span=_span())
    func = _simple_function("f", [a], scope)
    code = torch_codegen(func)
    assert "torch.neg(a)" in code
    # Should not contain scope markers
    assert "InCore" not in code


# ---------------------------------------------------------------------------
# Test: binary/unary IR expressions (not op calls)
# ---------------------------------------------------------------------------


def test_binary_ir_expressions():
    """IR binary expressions (Add, Sub, etc.) should emit Python operators."""
    a = _scalar("a", DataType.FP32)
    b = _scalar("b", DataType.FP32)
    c = _scalar("c", DataType.FP32)

    add = ir.Add(a, b, DataType.FP32, _span())
    assign = ir.AssignStmt(c, add, _span())
    func = _simple_function("f", [a, b], assign)
    code = torch_codegen(func)
    assert "(a + b)" in code


@pytest.mark.parametrize("kind", ["if", "for", "while"])
@pytest.mark.parametrize("nested", [True, False])
def test_regions_with_no_emitted_statements_execute(kind, nested):
    body = ir.ControlFlowBody([ir.SeqStmts([], _span())] if nested else [], [], _span())
    flag = _scalar("flag", DataType.BOOL)
    if kind == "if":
        region = ir.IfStmt(flag, body, body, [], _span())
    elif kind == "for":
        region = ir.ForStmt(_scalar("i"), _int(0), _int(3), _int(1), [], body, [], _span())
    else:
        region = ir.WhileStmt(ir.ConstBool(False, _span()), [], body, [], _span())
    function = _simple_function(
        "kernel",
        [flag],
        ir.SeqStmts([region, ir.ReturnStmt([_int(7)], _span())], _span()),
        [ir.ScalarType(DataType.INT64)],
    )
    namespace = {}
    exec(torch_codegen(function), namespace)  # noqa: S102
    assert namespace["kernel"](False) == 7
    assert namespace["kernel"](True) == 7


def test_break_continue():
    """BreakStmt and ContinueStmt should emit break/continue."""
    i = _scalar("i")
    body = ir.SeqStmts(
        [
            ir.BreakStmt(_span()),
            ir.ContinueStmt(_span()),
        ],
        _span(),
    )
    for_stmt = ir.ForStmt(
        i, _int(0), _int(10), _int(1), [], ir.ControlFlowBody(body, [], _span()), [], _span()
    )
    func = _simple_function("f", [], for_stmt)
    code = torch_codegen(func)
    assert "break" in code
    assert "continue" in code


# ---------------------------------------------------------------------------
# Test: numerical round-trip (exec generated code)
# ---------------------------------------------------------------------------


def test_numerical_roundtrip_tensor_add():
    """Generated code from tensor.add should be executable and produce correct results."""
    a = _tensor_var("a", [4, 4])
    b = _tensor_var("b", [4, 4])
    c = _tensor_var("c", [4, 4])
    call = _op_call("tensor.add", [a, b])
    assign = ir.AssignStmt(c, call, _span())
    ret = ir.ReturnStmt([c], _span())
    body = ir.SeqStmts([assign, ret], _span())
    func = _simple_function("main", [a, b], body, [ir.TensorType([4, 4], DataType.FP32)])
    code = torch_codegen(func)

    ns: dict = {}
    exec(code, ns)  # noqa: S102
    t_a = torch.ones(4, 4)
    t_b = torch.ones(4, 4) * 2
    result = ns["main"](t_a, t_b)
    assert torch.allclose(result, torch.ones(4, 4) * 3)


def test_numerical_roundtrip_for_loop():
    """Generated for loop code should be executable and accumulate correctly."""
    x = _scalar("x", DataType.FP32)
    i = _scalar("i")
    init_val = _float(0.0)
    acc = ir.IterArg("acc", ir.ScalarType(DataType.FP32), init_val, _span())

    new_acc = _scalar("new_acc", DataType.FP32)
    add_expr = ir.Add(acc, x, DataType.FP32, _span())
    body = ir.ControlFlowBody([ir.AssignStmt(new_acc, add_expr, _span())], [new_acc], _span(), _span())

    result = _scalar("result", DataType.FP32)
    for_stmt = ir.ForStmt(i, _int(0), _int(5), _int(1), [acc], body, [result], _span())
    ret = ir.ReturnStmt([result], _span())
    full_body = ir.SeqStmts([for_stmt, ret], _span())
    func = _simple_function("accumulate", [x], full_body, [ir.ScalarType(DataType.FP32)])
    code = torch_codegen(func)

    ns: dict = {}
    exec(code, ns)  # noqa: S102
    # acc starts at 0.0, adds x=3.0 five times -> 15.0
    result_val = ns["accumulate"](3.0)
    assert result_val == pytest.approx(15.0)


def test_type_error_on_invalid_input():
    """torch_codegen should raise TypeError for non-Program/Function input."""
    with pytest.raises(TypeError, match="torch_codegen expects"):
        torch_codegen(ir.ConstInt(42, DataType.INT64, _span()))  # type: ignore[arg-type]


@pytest.mark.parametrize("action", ["set", "wait"])
@pytest.mark.parametrize("dtype", [None, DataType.INT32, DataType.INT64])
def test_named_intra_block_debug_rejects_unmodeled_ordering(action, dtype):
    """Generation must fail before a mixed-thread reference can elide a rendezvous."""
    event = ir.Var("event", ir.ScalarType(dtype), _span()) if dtype is not None else None
    params = [event] if event is not None else []
    args: list[ir.Expr] = list(params)
    kwargs = {"pipe": int(pl.PipeType.MTE2)}
    if event is None:
        kwargs["event_id"] = 17
    call = _op_call(f"system.{action}_intra_block", args, kwargs)
    function = _simple_function("named_event", params, ir.EvalStmt(call, _span()))
    with pytest.raises(ValueError, match="cannot model named intra-block synchronization.*native PTO"):
        torch_codegen(function)


def test_unsupported_op_raises():
    """torch_codegen should raise ValueError for unregistered ops."""
    a = _tensor_var("a", [64])
    out = _tensor_var("out", [64])
    # Construct a Call with a plain Op (not GlobalVar, not in _OP_MAP)
    fake_op = ir.Op("fake.nonexistent_op")
    call = ir.Call(fake_op, [a], _span())
    assign = ir.AssignStmt(out, call, _span())
    func = _simple_function("f", [a], assign)
    with pytest.raises(ValueError, match="Unsupported op 'fake.nonexistent_op'"):
        torch_codegen(func)


@pytest.mark.parametrize("dtype", [DataType.FP4E2M1X2, DataType.FP4E1M2X2])
def test_fp4_debug_reference_rejects_instead_of_emitting_float32(dtype):
    src = _tensor_var("src", [32, 64], dtype)
    func = _simple_function("fp4_identity", [src], ir.ReturnStmt([src], _span()), [src.type])
    with pytest.raises(ValueError, match="does not implement packed FP4 encoding or decoding"):
        torch_codegen(func)


# ---------------------------------------------------------------------------
# Test: write ops return container (not None)
# ---------------------------------------------------------------------------


def test_tile_write_returns_tile():
    """tile.write in AssignStmt context should return the tile, not None."""
    tile = _tile_var("tile", [64, 64])
    idx = _make_tuple(_int(0), _int(0))
    val = _float(1.0)
    result = _tile_var("result", [64, 64])

    call = _op_call("tile.write", [tile, idx, val])
    assign = ir.AssignStmt(result, call, _span())
    ret = ir.ReturnStmt([result], _span())
    body = ir.SeqStmts([assign, ret], _span())
    func = _simple_function("f", [tile], body, [ir.TileType([64, 64], DataType.FP32)])
    code = torch_codegen(func)

    assert "_write_and_return" in code
    # Execute and verify the result is the tile, not None
    ns: dict = {}
    exec(code, ns)  # noqa: S102
    t = torch.zeros(64, 64)
    result_val = ns["f"](t)
    assert isinstance(result_val, torch.Tensor)
    assert result_val.shape == (64, 64)
    assert result_val[0, 0] == 1.0


def test_tensor_write_returns_tensor():
    """tensor.write in AssignStmt context should return the tensor, not None."""
    tensor = _tensor_var("t", [4, 4])
    idx = _make_tuple(_int(1), _int(2))
    val = _float(42.0)
    result = _tensor_var("result", [4, 4])

    call = _op_call("tensor.write", [tensor, idx, val])
    assign = ir.AssignStmt(result, call, _span())
    ret = ir.ReturnStmt([result], _span())
    body = ir.SeqStmts([assign, ret], _span())
    func = _simple_function("f", [tensor], body, [ir.TensorType([4, 4], DataType.FP32)])
    code = torch_codegen(func)

    assert "_write_and_return" in code
    ns: dict = {}
    exec(code, ns)  # noqa: S102
    t = torch.zeros(4, 4)
    result_val = ns["f"](t)
    assert result_val is not None
    assert result_val[1, 2] == 42.0


# ---------------------------------------------------------------------------
# Test: assemble applies source write
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("runtime", [False, True])
def test_tile_extract_scaled_reference(runtime):
    source = ir.Var("src", ir.TileType([32, 64], DataType.INT32, memory_space=ir.MemorySpace.Acc), _span())
    scalar = ir.Var("scale", ir.ScalarType(DataType.FP32), _span())
    scale_args = [scalar] if runtime else []
    kwargs: dict[str, Any] = {"target_memory": ir.MemorySpace.Mat, "dtype": DataType.INT8, "pre_relu": True}
    if not runtime:
        kwargs["pre_quant"] = -0.5
    call = _op_call(
        "tile.extract",
        [source, _int(16), _int(32), _make_tuple(_int(16), _int(32)), *scale_args],
        kwargs,
    )
    result = ir.Var("result", call.type, _span())
    body = ir.SeqStmts([ir.AssignStmt(result, call, _span()), ir.ReturnStmt([result], _span())], _span())
    func = _simple_function("f", [source, *scale_args], body, [call.type])
    namespace: dict = {}
    exec(torch_codegen(func), namespace)  # noqa: S102
    values = torch.arange(32 * 64, dtype=torch.int32).reshape(32, 64) - 1261
    # Negative scale distinguishes the pre-activation order; the slice contains
    # negative, positive, half-integer and saturated results.
    expected = (values[16:, 32:].relu().float() * -0.5).round().clamp(-128, 127).to(torch.int8)
    torch.testing.assert_close(namespace["f"](values, *([-0.5] if runtime else [])), expected)


@pytest.mark.parametrize("kwargs", [{}, {"pre_relu": False}])
def test_tile_assemble_writes_source(kwargs):
    """tile.assemble should write source into target at offset."""
    target = _tile_var("target", [8, 8])
    source = _tile_var("source", [4, 4])
    offset = _make_tuple(_int(2), _int(2))
    result = _tile_var("result", [8, 8])

    call = _op_call("tile.assemble", [target, source, offset], kwargs)
    assign = ir.AssignStmt(result, call, _span())
    ret = ir.ReturnStmt([result], _span())
    body = ir.SeqStmts([assign, ret], _span())
    func = _simple_function("f", [target, source], body, [ir.TileType([8, 8], DataType.FP32)])
    code = torch_codegen(func)

    assert "_assemble" in code
    ns: dict = {}
    exec(code, ns)  # noqa: S102
    tgt = torch.zeros(8, 8)
    src = torch.ones(4, 4)
    result_val = ns["f"](tgt, src)
    # Source should be written at offset [2:6, 2:6]
    assert result_val[2, 2] == 1.0
    assert result_val[5, 5] == 1.0
    # Outside the write region should be zero
    assert result_val[0, 0] == 0.0
    assert result_val[7, 7] == 0.0


def test_tensor_assemble_writes_source():
    """tensor.assemble should write source into target at offset."""
    target = _tensor_var("target", [8, 8])
    source = _tensor_var("source", [4, 4])
    offset = _make_tuple(_int(0), _int(0))
    result = _tensor_var("result", [8, 8])

    call = _op_call("tensor.assemble", [target, source, offset])
    assign = ir.AssignStmt(result, call, _span())
    ret = ir.ReturnStmt([result], _span())
    body = ir.SeqStmts([assign, ret], _span())
    func = _simple_function("f", [target, source], body, [ir.TensorType([8, 8], DataType.FP32)])
    code = torch_codegen(func)

    assert "_assemble" in code
    ns: dict = {}
    exec(code, ns)  # noqa: S102
    tgt = torch.zeros(8, 8)
    src = torch.ones(4, 4) * 5
    result_val = ns["f"](tgt, src)
    assert result_val[0, 0] == 5.0
    assert result_val[3, 3] == 5.0
    assert result_val[4, 4] == 0.0


def test_tensor_slice_out_of_bounds_is_padded():
    """tensor.slice should pad to requested shape when slicing out of bounds.

    The window (rows 64..128 of a 96-row source) deliberately overhangs the
    source, so the slice must say so with clamp=True; its valid region is then
    the 32 rows that actually exist and the tail is padded.
    """
    src = _tensor_var("src", [96, 64], DataType.FP32)
    result = _tensor_var("result", [64, 64], DataType.FP32)
    shapes = _make_tuple(_int(64), _int(64))
    offsets = _make_tuple(_int(64), _int(0))
    call = _op_call("tensor.slice", [src, shapes, offsets], {"clamp": True})
    assign = ir.AssignStmt(result, call, _span())
    ret = ir.ReturnStmt([result], _span())
    body = ir.SeqStmts([assign, ret], _span())
    func = _simple_function("f", [src], body, [ir.TensorType([64, 64], DataType.FP32)])
    code = torch_codegen(func)

    ns: dict = {}
    exec(code, ns)  # noqa: S102
    x = torch.ones(96, 64, dtype=torch.float32)
    out = ns["f"](x)
    assert out.shape == (64, 64)
    assert torch.allclose(out[:32, :], torch.ones(32, 64))
    assert torch.allclose(out[32:, :], torch.zeros(32, 64))


def test_tensor_fillpad_min_uses_valid_shape():
    """tensor.fillpad should apply pad_value outside valid_shape metadata."""
    src = _tensor_var("src", [8, 64], DataType.FP32)
    result = _tensor_var("result", [8, 64], DataType.FP32)
    shapes = _make_tuple(_int(8), _int(64))
    offsets = _make_tuple(_int(0), _int(0))
    valid_shape = _make_tuple(_int(8), _int(32))
    sliced = _op_call("tensor.slice", [src, shapes, offsets, valid_shape])
    padded = _op_call("tensor.fillpad", [sliced], {"pad_value": ir.PadValue.min})
    assign = ir.AssignStmt(result, padded, _span())
    ret = ir.ReturnStmt([result], _span())
    body = ir.SeqStmts([assign, ret], _span())
    func = _simple_function("f", [src], body, [ir.TensorType([8, 64], DataType.FP32)])
    code = torch_codegen(func)

    ns: dict = {}
    exec(code, ns)  # noqa: S102
    x = torch.rand(8, 64, dtype=torch.float32)
    out = ns["f"](x)
    assert out.shape == (8, 64)
    assert torch.allclose(out[:, :32], x[:, :32])
    assert torch.all(out[:, 32:] == torch.finfo(torch.float32).min)


# ---------------------------------------------------------------------------
# Test: valid_shape masking in tile.load
# ---------------------------------------------------------------------------


def test_tile_load_valid_shape_masks_invalid():
    """tile.load should zero out data beyond valid_shape."""
    tensor = _tensor_var("t", [8, 8])
    offsets = _make_tuple(_int(0), _int(0))
    shapes = _make_tuple(_int(8), _int(8))
    valid_shape = _make_tuple(_int(4), _int(4))
    tile = _tile_var("tile", [8, 8])

    call = _op_call(
        "tile.load",
        [tensor, offsets, shapes, valid_shape],
        {"target_memory": ir.MemorySpace.Vec},
    )
    assign = ir.AssignStmt(tile, call, _span())
    ret = ir.ReturnStmt([tile], _span())
    body = ir.SeqStmts([assign, ret], _span())
    func = _simple_function("f", [tensor], body, [ir.TileType([8, 8], DataType.FP32)])
    code = torch_codegen(func)

    ns: dict = {}
    exec(code, ns)  # noqa: S102
    t = torch.ones(8, 8)
    result = ns["f"](t)
    # Valid region [0:4, 0:4] should have ones
    assert result[0, 0] == 1.0
    assert result[3, 3] == 1.0
    # Invalid region should be masked to zero
    assert result[4, 4] == 0.0
    assert result[7, 7] == 0.0


def test_tile_load_passes_valid_shape():
    """tile.load codegen should pass valid_shape as 4th arg to _tile_load."""
    tensor = _tensor_var("t", [64, 64])
    offsets = _make_tuple(_int(0), _int(0))
    shapes = _make_tuple(_int(32), _int(32))
    valid_shape = _make_tuple(_int(16), _int(16))
    tile = _tile_var("tile", [32, 32])

    call = _op_call(
        "tile.load",
        [tensor, offsets, shapes, valid_shape],
        {"target_memory": ir.MemorySpace.Vec},
    )
    assign = ir.AssignStmt(tile, call, _span())
    func = _simple_function("f", [tensor], assign)
    code = torch_codegen(func)
    # Should pass all 4 args including valid_shape
    assert "_tile_load(t, (0, 0), (32, 32), (16, 16))" in code


# ---------------------------------------------------------------------------
# Test: variable name sanitization
# ---------------------------------------------------------------------------


def test_variable_name_sanitization():
    """Variable names with invalid Python chars should be sanitized."""
    cg = TorchCodegen()
    # Names with double underscores (from BuildName) should be collapsed
    assert cg._unique_name("x__y") == "x_y"

    # Names starting with digits
    assert cg._unique_name("0abc") == "v_0abc"

    # Python keywords
    assert cg._unique_name("for") == "for_v"

    # Names with special chars
    assert cg._unique_name("a.b-c") == "a_b_c"


def test_variable_name_uniquing():
    """Repeated name hints should produce unique suffixed names."""
    cg = TorchCodegen()
    assert cg._unique_name("a") == "a"
    assert cg._unique_name("a") == "a_1"
    assert cg._unique_name("a") == "a_2"


def test_var_semantic_key_separates_unknown_span_vars():
    """Two distinct vars must not share a key, even with no source location.

    The regression this guards: keying on name/type/span merged two unknown-span
    vars that agreed on name and type, so ``_name_of`` handed them one generated
    name and the emitted Torch code could merge their values.
    """
    type_ = ir.ScalarType(DataType.INT64)
    a = ir.Var("x", type_, ir.Span.unknown())
    b = ir.Var("x", type_, ir.Span.unknown())

    assert TorchCodegen._var_semantic_key(a) != TorchCodegen._var_semantic_key(b)


def test_var_semantic_key_carries_no_span_coordinates():
    """The key must not embed span coordinates at all.

    An unknown span used to contribute the sentinel ("", -1, -1, -1, -1), which
    reads as a real source location. Identity now comes from ``unique_id``, so
    no span tuple — real or sentinel — belongs in the key.
    """
    var = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span("f.py", 3, 7, 3, 9))

    key = TorchCodegen._var_semantic_key(var)

    assert ("f.py", 3, 7, 3, 9) not in key
    assert ("", -1, -1, -1, -1) not in key
    assert var.unique_id in key


def test_var_semantic_key_is_stable_across_wrappers():
    """Two Python wrappers of one underlying Var must agree.

    This is the property the key exists for: ``id(var)`` is not stable across
    visits, so a per-wrapper identity would split one variable into two names.
    """
    type_ = ir.ScalarType(DataType.INT64)
    a = ir.Var("x", type_, ir.Span.unknown())
    add = ir.Add(a, a, DataType.INT64, ir.Span.unknown())
    left, right = add.left, add.right
    assert isinstance(left, ir.Var) and isinstance(right, ir.Var)

    assert TorchCodegen._var_semantic_key(left) == TorchCodegen._var_semantic_key(a)
    assert TorchCodegen._var_semantic_key(right) == TorchCodegen._var_semantic_key(a)


def test_var_semantic_key_distinguishes_spans():
    """Same name and type, different vars -> different keys."""
    type_ = ir.ScalarType(DataType.INT64)
    a = ir.Var("x", type_, ir.Span("f.py", 1, 1, 1, 2))
    b = ir.Var("x", type_, ir.Span("f.py", 9, 1, 9, 2))

    assert TorchCodegen._var_semantic_key(a) != TorchCodegen._var_semantic_key(b)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
