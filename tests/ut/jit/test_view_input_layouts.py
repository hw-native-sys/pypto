# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Physical input layouts survive inline expansion, outlining, and deduplication."""

import pypto.language as pl
import pytest
from pypto import ir
from pypto.runtime import RunConfig


@pl.jit.inline
def add_one(x: pl.Tensor, out: pl.Tensor):
    for r in pl.parallel(0, 32, 8):
        with pl.at(level=pl.Level.CORE_GROUP):
            for c in pl.range(0, 4096, 256):
                out = pl.assemble(out, pl.add(x[r : r + 8, c : c + 256], 1.0), [r, c])
    return out


@pl.jit
def stride_views(
    backing: pl.Tensor[[32, 32768], pl.FP32],
    dense_out: pl.Out[pl.Tensor[[32, 4096], pl.FP32]],
    strided_out: pl.Out[pl.Tensor[[32, 4096], pl.FP32]],
    reverse: pl.constexpr = False,
    same_layout: pl.constexpr = False,
):
    dense = pl.reshape(backing[:4, :], [32, 4096])
    if same_layout:
        second = pl.reshape(backing[:4, :], [32, 4096])
    else:
        second = backing[:, :4096]
    if reverse:
        strided_out = add_one(second, strided_out)
        dense_out = add_one(dense, dense_out)
    else:
        dense_out = add_one(dense, dense_out)
        strided_out = add_one(second, strided_out)
    return dense_out, strided_out


@pytest.mark.parametrize(
    ("same_layout", "reverse"),
    [(False, False), (False, True), (True, False)],
    ids=["different_layouts-dense_first", "different_layouts-second_first", "matching_layouts-dense_first"],
)
def test_outlined_calls_preserve_input_layout(tmp_path, reverse, same_layout):
    program = stride_views.lower(reverse=reverse, same_layout=same_layout)

    class InputPitches(ir.IRVisitor):
        def __init__(self):
            super().__init__()
            self.pitches = []
            self.targets = set()

        def visit_call(self, op):
            if isinstance(op.op, ir.GlobalVar):
                kernel = program.get_function(op.op.name)
                assert kernel is not None
                self.targets.add(op.op.name)
                for param, direction in zip(kernel.params, kernel.param_directions, strict=True):
                    if direction == ir.ParamDirection.In and isinstance(param.type, ir.TensorType):
                        view = param.type.tensor_view
                        pitch = view.stride[0] if view and view.stride else param.type.shape[1]
                        assert isinstance(pitch, ir.ConstInt)
                        self.pitches.append(pitch.value)
            super().visit_call(op)

    calls = InputPitches()
    main = program.get_function("stride_views")
    assert main is not None
    calls.visit_function(main)
    expected = [4096, 4096 if same_layout else 32768]
    if reverse:
        expected.reverse()
    # Second-row offsets differ despite equal logical shapes. Equal layouts
    # should still share a kernel, rather than disabling deduplication outright.
    assert calls.pitches == expected
    assert len(calls.targets) == (1 if same_layout else 2)
    compiled = stride_views.compile(
        reverse=reverse,
        same_layout=same_layout,
        config=RunConfig(save_kernels_dir=str(tmp_path)),
    )
    assert compiled is not None


_DYNAMIC_WIDTH = pl.dynamic("DYNAMIC_INPUT_WIDTH")


@pl.jit.incore
def copy_dynamic_width(
    x: pl.Tensor[[8, _DYNAMIC_WIDTH], pl.FP32],
    out: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
):
    value = pl.load(x, [1, 0], [1, 32])
    out = pl.store(value, [0, 0], out)
    return out


@pl.jit
def dynamic_width_calls(
    narrow: pl.Tensor[[8, 256], pl.FP32],
    wide: pl.Tensor[[8, 320], pl.FP32],
    narrow_out: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
    wide_out: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
    reverse: pl.constexpr = False,
):
    if reverse:
        wide_out = copy_dynamic_width(wide, wide_out)
        narrow_out = copy_dynamic_width(narrow, narrow_out)
    else:
        narrow_out = copy_dynamic_width(narrow, narrow_out)
        wide_out = copy_dynamic_width(wide, wide_out)
    return narrow_out, wide_out


@pytest.mark.parametrize("reverse", [False, True], ids=["narrow_first", "wide_first"])
def test_packed_dynamic_dimensions_compile_for_each_call(tmp_path, reverse):
    # The wrapper recovers W from each descriptor's width. Both actuals
    # remain packed even though their row pitches differ numerically.
    compiled = dynamic_width_calls.compile(
        reverse=reverse,
        config=RunConfig(codegen_only=True, save_kernels_dir=str(tmp_path)),
    )
    assert compiled is not None


@pytest.mark.parametrize("widths", [(256, 320), (320, 256)], ids=["narrow_first", "wide_first"])
@pytest.mark.usefixtures("ascend_backend")
def test_void_shared_dimension_keeps_each_input_pitch(tmp_path, widths):
    # Tensor-only void calls retain their per-operand dimensions. The compiled
    # wrapper has one W, so each unequal physical pitch needs its own refinement.
    x_width, y_width = widths
    program = pl.parse_program(f"""
import pypto.language as pl
W = pl.dynamic("W")

@pl.program
class SharedWidthVoid:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[8, W], pl.FP32],
               y: pl.Tensor[[8, W], pl.FP32],
               out: pl.Out[pl.Tensor[[1, 32], pl.FP32]]):
        a = pl.load(x, [1, 0], [1, 32], target_memory=pl.MemorySpace.Vec)
        b = pl.load(y, [1, 0], [1, 32], target_memory=pl.MemorySpace.Vec)
        out = pl.store(pl.add(a, b), [0, 0], out)
        return

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[8, {x_width}], pl.FP32],
             y: pl.Tensor[[8, {y_width}], pl.FP32],
             out: pl.Out[pl.Tensor[[1, 32], pl.FP32]]) -> pl.Tensor[[1, 32], pl.FP32]:
        self.kernel(x, y, out)
        return out
""")
    assert ir.compile(program, skip_ptoas=True, output_dir=str(tmp_path)) is not None
    pto = (tmp_path / "kernels" / "aiv" / "kernel.pto").read_text()
    x_view = next(line for line in pto.splitlines() if "%x__ssa_v0_view =" in line)
    y_view = next(line for line in pto.splitlines() if "%y__ssa_v0_view =" in line)
    # W is recovered from x, so x may use that runtime index or its constant.
    # y must retain its different pitch instead of sharing the same W.
    assert any(f"strides = [{pitch}, %c1_index]" in x_view for pitch in (f"%c{x_width}_index", "%arg3"))
    assert f"strides = [%c{y_width}_index, %c1_index]" in y_view


@pytest.mark.usefixtures("ascend_backend")
def test_void_dn_inputs_preserve_pitch_with_first_out_shape_anchor(tmp_path):
    # The first tensor parameter, including an unused Out, supplies M/N to the
    # wrapper. Its [64, 128] cannot define the canonical DN pitch of [128, 64].
    program = pl.parse_program("""
import pypto.language as pl
M = pl.dynamic("M")
N = pl.dynamic("N")

@pl.program
class OutShapeAnchor:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, anchor: pl.Out[pl.Tensor[[M, N], pl.FP32]],
               x: pl.Tensor[[M, N], pl.FP32], y: pl.Tensor[[M, N], pl.FP32],
               out: pl.Out[pl.Tensor[[1, 32], pl.FP32]]):
        a = pl.load(x, [0, 0], [1, 32], target_memory=pl.MemorySpace.Vec)
        b = pl.load(y, [0, 0], [1, 32], target_memory=pl.MemorySpace.Vec)
        out = pl.store(pl.add(a, b), [0, 0], out)
        return

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, anchor: pl.Out[pl.Tensor[[64, 128], pl.FP32]],
             x: pl.Tensor[[64, 128], pl.FP32], y: pl.Tensor[[64, 128], pl.FP32],
             out: pl.Out[pl.Tensor[[1, 32], pl.FP32]]) -> pl.Tensor[[1, 32], pl.FP32]:
        xt = pl.transpose(x, 0, 1)
        yt = pl.transpose(y, 0, 1)
        self.kernel(anchor, xt, yt, out)
        return out
""")
    assert ir.compile(program, skip_ptoas=True, output_dir=str(tmp_path)) is not None
    pto = (tmp_path / "kernels" / "aiv" / "kernel.pto").read_text()
    for name in ("x", "y"):
        view = next(line for line in pto.splitlines() if f"%{name}__ssa_v0_view =" in line)
        assert "strides = [%c1_index, %c128_index]" in view
        assert "layout = #pto.layout<dn>" in view


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
