# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A statically compiled InCore parameter must address every dispatched argument correctly."""

import pypto.language as pl
import pytest
import torch
from pypto import ir, passes
from pypto.runtime import RunConfig

from tests.view_stride_cases import make_dynamic_width_calls, make_stride_views


def _compile_and_observe(entry, tmp_path):
    snapshots = []

    def after(current, program):
        if current.get_name() == "DeduplicateOutlinedKernels":
            snapshots.append(program)

    with passes.PassContext([passes.CallbackInstrument(after_pass=after)]):
        entry.compile(config=RunConfig(codegen_only=True, save_kernels_dir=str(tmp_path)))
    (program,) = snapshots
    return program


@pytest.mark.parametrize("direct", [False, True], ids=["inline", "explicit_scope"])
@pytest.mark.parametrize("pitches", [(4096, 32768), (32768, 4096), (4096, 4096), (32768, 32768)])
def test_outlined_input_views(tmp_path, direct, pitches):
    entry = make_stride_views(pitches[0] == 4096, pitches[1] == 4096, direct)
    program = _compile_and_observe(entry, tmp_path)
    kernels = {f.name: f for f in program.functions.values() if f.func_type == ir.FunctionType.InCore}
    assert len(kernels) == len(set(pitches))
    dispatched = []

    class Calls(ir.IRVisitor):
        def visit_call(self, op):
            if isinstance(op.op, ir.GlobalVar) and op.op.name in kernels:
                dispatched.append(kernels[op.op.name])
            super().visit_call(op)

    main = program.get_function("stride_views")
    assert main is not None
    Calls().visit_function(main)
    for kernel, pitch in zip(dispatched, pitches, strict=True):
        ((index, source),) = [
            (i, param.type)
            for i, (param, direction) in enumerate(zip(kernel.params, kernel.param_directions, strict=True))
            if isinstance(param.type, ir.TensorType) and direction == ir.ParamDirection.In
        ]
        view = source.tensor_view
        if pitch == 4096:
            assert view is None or not view.stride
        else:
            assert view is not None
            for dim, expected in zip(view.stride, (pitch, 1), strict=True):
                assert isinstance(dim, ir.ConstInt) and dim.value == expected
        (pto,) = tmp_path.rglob(f"{kernel.name}.pto")
        (line,) = [s for s in pto.read_text().splitlines() if f"pto.make_tensor_view %arg{index}," in s]
        assert f"strides = [%c{pitch}_index, %c1_index]" in line


@pytest.mark.parametrize("wide_first", [False, True])
def test_dynamic_packed_width_keeps_one_kernel(tmp_path, wide_first):
    program = _compile_and_observe(make_dynamic_width_calls(wide_first), tmp_path)
    kernels = [f for f in program.functions.values() if f.func_type == ir.FunctionType.InCore]
    (kernel,) = kernels
    assert kernel.name == "copy_dynamic_width"
    for param in kernel.params:
        if isinstance(param.type, ir.TensorType):
            assert isinstance(param.type.shape[1], ir.Var)
            assert param.type.tensor_view is None or not param.type.tensor_view.stride


@pl.jit.incore
def copy_chunk(x: pl.Tensor[[8, 256], pl.FP32], out: pl.Out[pl.Tensor[[8, 256], pl.FP32]]):
    tile = pl.load(x, [0, 0], [8, 256])
    out = pl.store(tile, [0, 0], out)
    return out


def test_specialized_kernel_derives_packed_pitch_from_actual_width(tmp_path):
    width = pl.dynamic("width")

    @pl.jit
    def unknown_pitch(x: pl.Tensor[[8, width], pl.FP32], out: pl.Out[pl.Tensor[[8, 256], pl.FP32]]):
        return copy_chunk(x, out)

    program = _compile_and_observe(unknown_pitch, tmp_path)
    kernel = program.get_function("copy_chunk")
    assert kernel is not None
    source = kernel.params[0].type
    assert isinstance(source, ir.TensorType) and isinstance(source.shape[1], ir.Var)
    (pto,) = tmp_path.rglob("copy_chunk.pto")
    (view,) = [line for line in pto.read_text().splitlines() if "pto.make_tensor_view %arg0," in line]
    assert "shape = [%c8_index, %arg2], strides = [%arg2, %c1_index]" in view


def test_static_incore_requires_provable_packed_pitch(tmp_path):
    width = pl.dynamic("width")

    @pl.program
    class UnknownPitch:
        @pl.function(type=pl.FunctionType.InCore)
        def copy_fixed(
            self, x: pl.Tensor[[8, 256], pl.FP32], out: pl.Out[pl.Tensor[[8, 256], pl.FP32]]
        ) -> pl.Tensor[[8, 256], pl.FP32]:
            tile = pl.load(x, [0, 0], [8, 256])
            return pl.store(tile, [0, 0], out)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self, x: pl.Tensor[[8, width], pl.FP32], out: pl.Out[pl.Tensor[[8, 256], pl.FP32]]
        ) -> pl.Tensor[[8, 256], pl.FP32]:
            return self.copy_fixed(x, out)

    with pytest.raises(ValueError, match=r"copy_fixed: .*stride"):
        ir.compile(UnknownPitch, output_dir=str(tmp_path))


def shared_inputs(first_width, second_width):
    if first_width > 256 and second_width > 256:

        @pl.jit
        def two_slices(a: pl.Tensor, b: pl.Tensor, ao: pl.Out[pl.Tensor], bo: pl.Out[pl.Tensor]):
            x = pl.slice(a, [8, 256], [0, 0])
            y = pl.slice(b, [8, 256], [0, 0])
            ao = copy_chunk(x, ao)
            bo = copy_chunk(y, bo)
            return ao, bo

        return two_slices

    if first_width == 256:

        @pl.jit
        def dense_first(a: pl.Tensor, b: pl.Tensor, ao: pl.Out[pl.Tensor], bo: pl.Out[pl.Tensor]):
            y = pl.slice(b, [8, 256], [0, 0])
            ao = copy_chunk(a, ao)
            bo = copy_chunk(y, bo)
            return ao, bo

        return dense_first

    @pl.jit
    def dense_second(a: pl.Tensor, b: pl.Tensor, ao: pl.Out[pl.Tensor], bo: pl.Out[pl.Tensor]):
        x = pl.slice(a, [8, 256], [0, 0])
        ao = copy_chunk(x, ao)
        bo = copy_chunk(b, bo)
        return ao, bo

    return dense_second


@pytest.mark.parametrize("widths", [(256, 384), (384, 256), (384, 512), (512, 384)])
def test_shared_kernel_reports_conflicting_input_views(tmp_path, widths):
    first, second = widths
    args = (torch.empty(8, first), torch.empty(8, second), torch.empty(8, 256), torch.empty(8, 256))
    with pytest.raises(
        ValueError,
        match=r"copy_chunk: conflicting physical strides or layouts for tensor parameter 'x",
    ):
        shared_inputs(first, second).compile(
            *args, config=RunConfig(codegen_only=True, save_kernels_dir=str(tmp_path))
        )


@pl.jit.incore
def local_reassignment(a: pl.Tensor[[4, 32], pl.FP32], out: pl.Out[pl.Tensor[[4, 16], pl.FP32]]):
    acc = a[:, :16]
    acc = pl.add(acc, 1.0)
    out = pl.assemble(out, acc, [0, 0])
    return out


@pl.jit.incore
def loop_slice_assign(cos: pl.Tensor[[4, 16], pl.FP32], cos_b: pl.Out[pl.Tensor[[4, 16], pl.FP32]]):
    for i in pl.range(4):
        cos_b[i : i + 1, 0:16] = cos[i : i + 1, 0:16]
    return cos_b


@pl.jit
def local_slice_assignments(
    a: pl.Tensor[[4, 32], pl.FP32],
    mid: pl.Out[pl.Tensor[[4, 16], pl.FP32]],
    out: pl.Out[pl.Tensor[[4, 16], pl.FP32]],
):
    mid = local_reassignment(a, mid)
    out = loop_slice_assign(mid, out)
    return mid, out


def test_incore_local_slice_assignments_compile(tmp_path):
    local_slice_assignments.compile(config=RunConfig(codegen_only=True, save_kernels_dir=str(tmp_path)))
    assert {p.stem for p in tmp_path.rglob("*.pto")} == {"local_reassignment", "loop_slice_assign"}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
