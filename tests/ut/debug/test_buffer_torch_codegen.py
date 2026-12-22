# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Numerical debugging of the default Buffer pipeline and its pass dumps."""

import pypto.language as pl
import pytest
import torch
from pypto import ir, passes
from pypto.debug import torch_codegen
from pypto.jit.decorator import jit
from pypto.runtime.runner import RunConfig

_PLANNERS = [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP, passes.MemoryPlanner.PTOAS]


@jit.incore
def _arithmetic(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    rows, cols = a.shape
    x = pl.load(a, [0, 0], [rows, cols])
    y = pl.load(b, [0, 0], [rows, cols])
    pl.store(pl.mul(pl.add(x, y), y), [0, 0], out)
    return out


@jit
def buffer_debug(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    return _arithmetic(a, b, out)


@jit
def matrix_debug(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        out[:, :] = pl.matmul(a[:, :], b[:, :], b_trans=True, out_dtype=pl.FP32)
    return out


@pytest.mark.parametrize("matrix", [False, True])
@pytest.mark.parametrize("planner", _PLANNERS)
def test_public_lower_and_compiled_pass_dumps_remain_numerically_debuggable(
    tmp_path, monkeypatch, planner, pass_verification_instruments, matrix
):
    monkeypatch.setenv("PTOAS_ROOT", str(tmp_path / "missing_ptoas"))
    a = torch.arange(512, dtype=torch.float32).reshape(16, 32) / 32
    b = torch.linspace(-1, 1, 512).reshape(16, 32)
    out = torch.empty((16, 16)) if matrix else torch.empty_like(a)
    expected = a @ b.T if matrix else (a + b) * b
    kernel = matrix_debug if matrix else buffer_debug
    config = RunConfig(
        platform="a2a3sim",
        save_kernels_dir=str(tmp_path / "compiled"),
        dump_passes=True,
    )
    with passes.PassContext(pass_verification_instruments, memory_planner=planner):
        program = kernel.lower(a, b, out, config=config)
    assert any(function.ir_stage == ir.FunctionIRStage.Buffer for function in program.functions.values())
    entry = next(
        function for function in program.functions.values() if ir.is_orchestration_like(function.func_type)
    )
    namespace = {}
    exec(torch_codegen(program, check_shapes=True), namespace)  # noqa: S102
    namespace[entry.name](a, b, out)
    torch.testing.assert_close(out, expected)

    with passes.PassContext(pass_verification_instruments, memory_planner=planner):
        compiled = kernel.compile(a, b, out, config=config)
    final_dump = next((compiled.output_dir / "passes_dump").glob("*LowerTileToBuffer.py"))
    final_program = ir.deserialize(final_dump.with_suffix(".msgpack").read_bytes())
    assert isinstance(final_program, ir.Program)
    assert any(
        function.ir_stage == ir.FunctionIRStage.Buffer for function in final_program.functions.values()
    )
    compiled.validate_ir({"a": a, "b": b, "out": torch.empty_like(out)}, {"out": expected})


@jit
def hf32_matrix_debug(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor], mode: pl.constexpr):
    with pl.at(level=pl.Level.CORE_GROUP):
        product = pl.matmul(a[:, :], b[:, :], tf32_mode=mode)
        accumulated = pl.matmul_acc(product, a[:, :], b[:, :], tf32_mode=mode)
        out[:, :] = pl.matmul_acc(accumulated, a[:, :], b[:, :])
    return out


@pytest.mark.parametrize("mode", ["round_even", "round_away"])
def test_hf32_compiled_pass_dumps_preserve_rounding(tmp_path, monkeypatch, mode):
    """validate_ir must accept HF32 results throughout the default A5 pipeline."""
    monkeypatch.setenv("PTOAS_ROOT", str(tmp_path / "missing_ptoas"))
    a = torch.zeros((16, 16))
    b = torch.zeros((16, 16))
    a[:, 0], a[:, 1] = 1 + 2**-11, -1
    b[0, :], b[1, :] = 1024, 1024
    # Each HF32 product is 0 (ties-even) or 1 (ties-away). The final FP32
    # product is 0.5 and must not inherit rounding from either preceding op.
    expected = torch.full((16, 16), 0.5 if mode == "round_even" else 2.5)
    config = RunConfig(platform="a5sim", save_kernels_dir=str(tmp_path / "compiled"), dump_passes=True)
    with passes.PassContext([], enable_buffer_ir=True):
        compiled = hf32_matrix_debug.compile(a, b, torch.empty_like(expected), mode, config=config)
    compiled.validate_ir(
        {"a": a, "b": b, "out": torch.empty_like(expected)}, {"out": expected}, rtol=0, atol=0
    )


@pytest.mark.parametrize("mode", ["round_even", "round_away"])
@pytest.mark.parametrize("accumulate", [False, True])
def test_hf32_buffer_matmul_reference(mode, accumulate):
    """Exercise explicit Buffer IR; A5's default pipeline currently selects Tile IR."""
    span = ir.Span.unknown()
    lhs = ir.Var("lhs", ir.BufferType([16, 16], pl.FP32, ir.MemorySpace.Left), span)
    rhs = ir.Var("rhs", ir.BufferType([16, 16], pl.FP32, ir.MemorySpace.Right), span)
    out = ir.Var("out", ir.BufferType([16, 16], pl.FP32, ir.MemorySpace.Acc), span)
    op = "buffer.matmul_acc" if accumulate else "buffer.matmul"
    call = ir.Call(ir.get_op(op), [lhs, rhs, out], {"tf32_mode": mode}, ir.VoidType(), span)
    function = ir.Function(
        "kernel", [lhs, rhs, out], [], ir.EvalStmt(call, span), span, ir_stage=ir.FunctionIRStage.Buffer
    )
    namespace = {}
    exec(torch_codegen(function), namespace)  # noqa: S102
    a, b = torch.zeros((16, 16)), torch.zeros((16, 16))
    # Put a halfway value in each operand; rounding only one side is insufficient.
    a[:, 0], a[:, 1], a[:, 2] = 1 + 2**-11, -1, 1024
    b[0, :], b[1, :], b[2, :] = 1024, 1024, 1 + 2**-11
    result = torch.full((16, 16), 3 + 2**-11)
    for value in (a, b, result):
        namespace["_buffer_set_valid"](value, (16, 16))
    namespace["kernel"](a, b, result)
    product = 1024 if mode == "round_even" else 1026
    expected = product + (3 + 2**-11 if accumulate else 0)
    torch.testing.assert_close(result, torch.full_like(result, expected), rtol=0, atol=0)


@pytest.mark.parametrize("saturation", [0, 1])
def test_buffer_cast_respects_saturation_and_valid_extent(saturation):
    span = ir.Span.unknown()
    src = ir.Var("src", ir.BufferType([2, 2], pl.FP32, ir.MemorySpace.Vec), span)
    dst = ir.Var("dst", ir.BufferType([2, 2], pl.INT32, ir.MemorySpace.Vec), span)
    attrs = {"mode": 5, "saturation_mode": saturation}
    call = ir.Call(ir.get_op("buffer.cast"), [src, dst], attrs, ir.VoidType(), span)
    function = ir.Function(
        "convert", [src, dst], [], ir.EvalStmt(call, span), span, ir_stage=ir.FunctionIRStage.Buffer
    )
    code = torch_codegen(function)
    namespace = {}
    exec(code, namespace)  # noqa: S102
    values = torch.tensor([[3e9, -3.75], [1.0, 2.0]])
    result = torch.full((2, 2), -1, dtype=torch.int32)
    namespace["_buffer_set_valid"](values, (1, 2))
    namespace["_buffer_set_valid"](result, (1, 2))
    namespace["convert"](values, result)

    assert f"saturation_mode={saturation}" in code
    expected = values.to(torch.int32)
    if saturation:
        expected[0, 0] = 2**31 - 1
    expected[1] = -1
    torch.testing.assert_close(result, expected)


def test_fifo_replay_preserves_distinct_slots_and_wraps_with_odd_byte_stride():
    namespace = {}
    exec(torch_codegen(ir.Program([], "fifo", ir.Span.unknown())), namespace)  # noqa: S102
    reserve = namespace["_PeerReserve"](34)
    reserve.initialize(stride=17, depth=2)
    first, second, third = (torch.full((2, 2), value, dtype=torch.float32) for value in (1, 2, 3))

    descriptor = ((2, 2), torch.float32, (2, 2))
    with pytest.raises(ValueError, match="payload and receive descriptor disagree"):
        reserve.pop(first.half(), *descriptor)
    first_view = reserve.pop(first, *descriptor)
    second_view = reserve.pop(second, *descriptor)
    assert second_view.data_ptr() - first_view.data_ptr() == 17
    torch.testing.assert_close(first_view, first)
    reserve.free(first_view)
    third_view = reserve.pop(third, *descriptor)
    assert third_view.data_ptr() == first_view.data_ptr()
    torch.testing.assert_close(third_view, third)
    torch.testing.assert_close(second_view, second)
    reserve.free(second_view)
    reserve.free(third_view)


@pytest.mark.parametrize("valid", [(8, 16), (16, 7), (0, 0)])
def test_fifo_replay_copies_only_the_valid_region_into_a_physical_slot(valid):
    namespace = {}
    exec(torch_codegen(ir.Program([], "fifo", ir.Span.unknown())), namespace)  # noqa: S102
    shape = (16, 16)
    source = torch.arange(256, dtype=torch.float32).view(shape)
    size = source.nbytes
    reserve = namespace["_PeerReserve"](size)
    reserve.initialize(stride=size, depth=1)
    previous = reserve.pop(torch.full_like(source, -1), shape, source.dtype, shape)
    reserve.free(previous)

    with pytest.raises(ValueError, match="payload and receive descriptor disagree"):
        reserve.pop(source[:1], shape, source.dtype, valid)
    payload = namespace["_buffer_read"](source, valid) if valid[0] else source
    view = reserve.pop(payload, shape, source.dtype, valid)
    expected = torch.full_like(source, -1)
    rows, cols = valid
    expected[:rows, :cols] = source[:rows, :cols]
    torch.testing.assert_close(view, expected)
    assert view._pypto_valid_shape == valid
    reserve.free(view)


def test_buffer_storage_views_alias_bytes_and_destination_writes():
    span = ir.Span.unknown()
    byte_type = ir.BufferType([4, 32], pl.UINT8, ir.MemorySpace.Vec)
    window_type = ir.BufferType([2, 32], pl.UINT8, ir.MemorySpace.Vec)
    value_type = ir.BufferType([2, 8], pl.FP32, ir.MemorySpace.Vec)
    storage = ir.Var("storage", byte_type, span)
    window = ir.Var("window", window_type, span)
    value = ir.Var("value", value_type, span)
    alias = ir.Var("alias", value_type, span)
    src = ir.Var("src", ir.TensorType([2, 8], pl.FP32), span)
    out = ir.Var("out", ir.TensorType([2, 8], pl.FP32), span)

    def dims(*values):
        return ir.MakeTuple([ir.ConstInt(value, pl.INDEX, span) for value in values], span)

    def call(name, args, type_):
        return ir.Call(ir.get_op(name), args, {}, type_, span)

    body = ir.SeqStmts(
        [
            ir.AssignStmt(storage, call("buffer.alloc", [dims()], byte_type), span),
            ir.AssignStmt(window, call("buffer.subview", [storage, dims(2, 0)], window_type), span),
            ir.AssignStmt(value, call("buffer.reshape", [window], value_type), span),
            ir.AssignStmt(alias, call("buffer.reshape", [window], value_type), span),
            ir.EvalStmt(call("buffer.load", [src, dims(0, 0), dims(2, 8), value], ir.VoidType()), span),
            ir.EvalStmt(call("buffer.add", [value, value, value], ir.VoidType()), span),
            ir.EvalStmt(call("buffer.store", [alias, dims(0, 0), dims(2, 8), out], ir.VoidType()), span),
        ],
        span,
    )
    function = ir.Function("kernel", [src, out], [], body, span, ir_stage=ir.FunctionIRStage.Buffer)
    namespace = {}
    exec(torch_codegen(function), namespace)  # noqa: S102
    source = torch.arange(16, dtype=torch.float32).reshape(2, 8)
    output = torch.empty_like(source)
    namespace["kernel"](source, output)
    torch.testing.assert_close(output, source * 2)


@pytest.mark.parametrize("storage", ["allocated", "addressed", "reshaped"])
def test_uint32_scratch_replay_without_torch_uint32(monkeypatch, storage):
    """Scratch keeps four-byte elements even when Torch has no unsigned dtype."""
    span = ir.Span.unknown()
    scratch_type = ir.BufferType([1, 16], pl.UINT32, ir.MemorySpace.Vec)
    value_type = ir.BufferType([1, 16], pl.FP32, ir.MemorySpace.Vec)
    scratch = ir.Var("scratch", scratch_type, span)
    value = ir.Var("value", value_type, span)
    out = ir.Var("out", ir.TensorType([1, 16], pl.FP32), span)

    def dims(*values):
        return ir.MakeTuple([ir.ConstInt(value, pl.INDEX, span) for value in values], span)

    def call(name, args, type_):
        return ir.Call(ir.get_op(name), args, {}, type_, span)

    statements = []
    if storage == "reshaped":
        byte_type = ir.BufferType([2, 32], pl.UINT8, ir.MemorySpace.Vec)
        root = ir.Var("root", byte_type, span)
        statements.append(ir.AssignStmt(root, call("buffer.alloc", [dims()], byte_type), span))
        allocation = call("buffer.reshape", [root], scratch_type)
    else:
        args = [dims(), ir.ConstInt(0, pl.INDEX, span)] if storage == "addressed" else [dims()]
        allocation = call("buffer.alloc", args, scratch_type)
    statements.extend(
        [
            ir.AssignStmt(scratch, allocation, span),
            # This equal-width view also rejects an accidental INT64 fallback.
            ir.AssignStmt(value, call("buffer.reshape", [scratch], value_type), span),
            ir.EvalStmt(
                call("buffer.full", [ir.ConstFloat(1.25, pl.FP32, span), value], ir.VoidType()), span
            ),
            ir.EvalStmt(call("buffer.store", [value, dims(0, 0), dims(1, 16), out], ir.VoidType()), span),
        ]
    )
    function = ir.Function(
        "kernel", [out], [], ir.SeqStmts(statements, span), span, ir_stage=ir.FunctionIRStage.Buffer
    )
    result = torch.empty((1, 16))
    with monkeypatch.context() as legacy_torch:
        legacy_torch.delattr(torch, "uint32", raising=False)
        namespace = {}
        exec(torch_codegen(function), namespace)  # noqa: S102
        namespace["kernel"](result)
    torch.testing.assert_close(result, torch.full_like(result, 1.25), rtol=0, atol=0)


@pytest.mark.parametrize("address", [0, 64])
@pytest.mark.parametrize("valid_rows", [1, 2])
def test_addressed_vec_allocations_share_partial_storage(address, valid_rows):
    span = ir.Span.unknown()
    whole_type = ir.BufferType([4, 8], pl.FP32, ir.MemorySpace.Vec)
    window_type = ir.BufferType([2, 8], pl.FP32, ir.MemorySpace.Vec, valid_shape=[valid_rows, 8])
    whole = ir.Var("whole", whole_type, span)
    window = ir.Var("window", window_type, span)
    source = ir.Var("source", ir.TensorType([4, 8], pl.FP32), span)
    output = ir.Var("output", source.type, span)

    def dims(*values):
        return ir.MakeTuple([ir.ConstInt(value, pl.INDEX, span) for value in values], span)

    def call(name, args, type_=None):
        return ir.Call(ir.get_op(name), args, {}, type_ or ir.VoidType(), span)

    body = ir.SeqStmts(
        [
            ir.AssignStmt(
                whole, call("buffer.alloc", [dims(), ir.ConstInt(address, pl.INDEX, span)], whole_type), span
            ),
            ir.AssignStmt(
                window,
                call("buffer.alloc", [dims(), ir.ConstInt(address + 32, pl.INDEX, span)], window_type),
                span,
            ),
            ir.EvalStmt(call("buffer.load", [source, dims(0, 0), dims(4, 8), whole]), span),
            ir.EvalStmt(call("buffer.add", [window, window, window]), span),
            ir.EvalStmt(call("buffer.store", [whole, dims(0, 0), dims(4, 8), output]), span),
        ],
        span,
    )
    function = ir.Function("kernel", [source, output], [], body, span, ir_stage=ir.FunctionIRStage.Buffer)
    namespace = {}
    exec(torch_codegen(function), namespace)  # noqa: S102
    data = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    result = torch.empty_like(data)
    namespace["kernel"](data, result)
    expected = data.clone()
    expected[1 : 1 + valid_rows] *= 2
    torch.testing.assert_close(result, expected)


@jit.incore
def _overlapping_window(source: pl.Tensor, out: pl.Out[pl.Tensor]):
    whole = pl.load(source, [0, 0], [32, 64])
    window = pl.tile.slice(whole, [32, 32], [0, 0])
    placed = pl.tile.assemble(whole, window, [0, 16])
    return pl.store(placed, [0, 0], out)


@jit
def window_debug(source: pl.Tensor, out: pl.Out[pl.Tensor]):
    return _overlapping_window(source, out)


@pytest.mark.parametrize("planner", _PLANNERS)
def test_public_compiled_window_snapshot_replays_buffer_dump(tmp_path, monkeypatch, planner):
    monkeypatch.setenv("PTOAS_ROOT", str(tmp_path / "missing_ptoas"))
    source = torch.arange(2048, dtype=torch.float32).reshape(32, 64)
    expected = source.clone()
    expected[:, 16:48] = source[:, :32]
    config = RunConfig(platform="a2a3sim", save_kernels_dir=str(tmp_path / "compiled"), dump_passes=True)
    with passes.PassContext([], memory_planner=planner):
        compiled = window_debug.compile(source, torch.empty_like(source), config=config)
    dump = next((compiled.output_dir / "passes_dump").glob("*LowerTileToBuffer.msgpack"))
    program = ir.deserialize(dump.read_bytes())
    assert isinstance(program, ir.Program)
    assert any(function.ir_stage == ir.FunctionIRStage.Buffer for function in program.functions.values())
    compiled.validate_ir({"source": source, "out": torch.empty_like(source)}, {"out": expected})


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
