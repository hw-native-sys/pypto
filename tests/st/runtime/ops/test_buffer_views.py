# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Numerical proof that automatic Buffer views preserve one allocation's bytes."""

from functools import partial

import pypto.language as pl
import pytest
import torch
from harness import st
from pypto import ir, passes

_PLANNERS = (passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP, passes.MemoryPlanner.PTOAS)


@pl.jit.incore
def _view_kernel(source: pl.Tensor, out: pl.InOut[pl.Tensor]):
    loaded = pl.load(source, [0, 0], [16, 32])
    first = pl.reshape(loaded, [8, 64])
    out = pl.store(first, [0, 0], out)
    out = pl.store(loaded, [16, 0], out)
    second = pl.reshape(first, [4, 128])
    out = pl.store(second, [40, 0], out)
    return out


@pl.jit
def _view_entry(source: pl.Tensor, out: pl.InOut[pl.Tensor]):
    out = _view_kernel(source, out)
    return out


def _golden(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    source = tensors["source"]
    out = tensors["out"].clone()
    # Store each independent interpretation plus the original, with untouched
    # sentinel rows and columns. No inverse chain can hide a bad intermediate.
    out[:8, :64] = source.reshape(8, 64)
    out[16:32, :32] = source
    out[40:44, :128] = source.reshape(4, 128)
    return {"out": out}


def _make_source(dtype: torch.dtype) -> torch.Tensor:
    return ((torch.arange(512, dtype=torch.float32).reshape(16, 32) * 13 - 1777) / 16).to(dtype)


@st.cases(
    *[
        pytest.param(
            st.case(
                _view_entry,
                inputs={
                    "source": st.tensor((16, 32), dtype, init=lambda dtype=dtype: _make_source(dtype)),
                    "out": st.full((48, 128), -777, dtype),
                },
                name=f"buffer_views_{planner.name.lower()}_{str(dtype).removeprefix('torch.')}",
                golden=_golden,
                rtol=0,
                atol=0,
            ),
            marks=pytest.mark.compile(memory_planner=planner, enable_buffer_ir=True),
        )
        for planner in _PLANNERS
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.int32)
    ]
)
@pytest.mark.platforms("a2a3", "a2a3sim", reason="Default Buffer rollout is limited to a2/a3.")
def test_public_buffer_views(case_run, request):
    case_run.assert_passed()
    assert case_run.case.get_enable_buffer_ir()
    if (
        request.config.getoption("--precompile-workers") is not None
        or request.config.getoption("--prepared-cases") is not None
    ):
        assert case_run.work_dir is not None, "Buffer case bypassed the precompile pipeline"
        program = ir.deserialize((case_run.work_dir / "buffer_ir.msgpack").read_bytes())
        assert isinstance(program, ir.Program)
        kernels = [
            function for function in program.functions.values() if ir.is_incore_type(function.func_type)
        ]
        assert len(kernels) == 1 and kernels[0].ir_stage == ir.FunctionIRStage.Buffer
        properties = passes.IRPropertySet()
        properties.insert(passes.IRProperty.BufferIR)
        assert passes.PropertyVerifierRegistry.verify(properties, program) == []
        sources = list((case_run.work_dir / "ptoas").glob("*.pto"))
        assert len(sources) == 1, "Expected the source of the executed device kernel"
        text = sources[0].read_text()
        assert text.count("pto.alloc_tile") == 1
        assert text.count("pto.treshape") == 3
        assert text.count("pto.tload ins(") == 1 and text.count("pto.tstore ins(") == 3
        assert "pto.tmov" not in text and "pto.textract" not in text
        assert (" addr = " in text) == (case_run.case.get_memory_planner() != passes.MemoryPlanner.PTOAS)


@pl.jit.incore
def _static_windows_kernel(source: pl.Tensor, out: pl.InOut[pl.Tensor]):
    whole = pl.load(source, [0, 0], [64, 64])
    outer = pl.tile.slice(whole, [32, 48], [16, 16])
    window = pl.tile.slice(outer, [16, 32], [0, 16])
    doubled = pl.add(window, window)
    target = pl.load(source, [0, 0], [32, 32])
    placed = pl.tile.assemble(target, doubled, [16, 0])
    out = pl.store(placed, [0, 0], out)
    out = pl.store(whole, [64, 0], out)
    return out


@pl.jit
def _static_windows_entry(source: pl.Tensor, out: pl.InOut[pl.Tensor]):
    return _static_windows_kernel(source, out)


@pl.jit.incore
def _overlapping_assemble_kernel(source: pl.Tensor, out: pl.Out[pl.Tensor]):
    whole = pl.load(source, [0, 0], [32, 64])
    window = pl.tile.slice(whole, [32, 32], [0, 0])
    placed = pl.tile.assemble(whole, window, [0, 16])
    return pl.store(placed, [0, 0], out)


@pl.jit
def _overlapping_assemble_entry(source: pl.Tensor, out: pl.Out[pl.Tensor]):
    return _overlapping_assemble_kernel(source, out)


@pl.jit.incore
def _disjoint_assemble_kernel(source: pl.Tensor, out: pl.Out[pl.Tensor]):
    whole = pl.load(source, [0, 0], [128, 256])
    outer = pl.tile.slice(whole, [96, 256], [0, 0])
    window = pl.tile.slice(outer, [64, 256], [0, 0])
    placed = pl.tile.assemble(whole, window, [64, 0])
    return pl.store(placed, [0, 0], out)


@pl.jit
def _disjoint_assemble_entry(source: pl.Tensor, out: pl.Out[pl.Tensor]):
    return _disjoint_assemble_kernel(source, out)


@pl.jit.incore
def _chained_disjoint_assemble_kernel(source: pl.Tensor, out: pl.Out[pl.Tensor]):
    whole = pl.load(source, [0, 0], [128, 256])
    window = pl.tile.slice(whole, [32, 256], [0, 0])
    first = pl.tile.assemble(whole, window, [32, 0])
    second = pl.tile.assemble(first, window, [64, 0])
    updated = pl.tile.slice(second, [32, 256], [64, 0])
    third = pl.tile.assemble(second, updated, [96, 0])
    return pl.store(third, [0, 0], out)


@pl.jit
def _chained_disjoint_assemble_entry(source: pl.Tensor, out: pl.Out[pl.Tensor]):
    return _chained_disjoint_assemble_kernel(source, out)


@pl.jit.incore
def _reinterpret_window_kernel(source: pl.Tensor, out: pl.Out[pl.Tensor]):
    whole = pl.load(source, [0, 0], [32, 64])
    window = pl.tile.slice(whole, [16, 64], [16, 0])
    bits = pl.tile.reinterpret_view(window, pl.INT32)
    return pl.store(bits, [0, 0], out)


@pl.jit
def _reinterpret_window_entry(source: pl.Tensor, out: pl.Out[pl.Tensor]):
    return _reinterpret_window_kernel(source, out)


def _static_windows_golden(tensors):
    source = tensors["source"]
    out = tensors["out"].clone()
    out[:32, :32] = source[:32, :32]
    out[16:32, :32] = source[16:32, 32:] * 2
    out[64:] = source
    return {"out": out}


def _overlapping_assemble_golden(tensors):
    source = tensors["source"]
    out = source.clone()
    out[:, 16:48] = source[:, :32]
    return {"out": out}


def _disjoint_assemble_golden(tensors):
    source = tensors["source"]
    out = source.clone()
    out[64:] = source[:64]
    return {"out": out}


def _chained_disjoint_assemble_golden(tensors):
    return {"out": tensors["source"][:32].repeat(4, 1)}


def _reinterpret_window_golden(tensors):
    return {"out": tensors["source"][16:].view(torch.int32)}


@st.cases(
    *[
        pytest.param(
            st.case(
                _static_windows_entry,
                inputs={
                    "source": st.tensor(
                        (64, 64),
                        dtype,
                        init=lambda dtype=dtype: torch.arange(4096, dtype=torch.float32)
                        .reshape(64, 64)
                        .to(dtype),
                    ),
                    "out": st.full((128, 64), -777, dtype),
                },
                name=f"static_windows_{planner.name.lower()}_{str(dtype).removeprefix('torch.')}",
                golden=_static_windows_golden,
                rtol=0,
                atol=0,
            ),
            marks=pytest.mark.compile(memory_planner=planner),
        )
        for planner in _PLANNERS
        for dtype in (torch.float16, torch.float32, torch.int32)
    ],
    *[
        pytest.param(
            st.case(
                _overlapping_assemble_entry,
                inputs={
                    "source": st.arange(2048, dtype=torch.float32, shape=(32, 64)),
                    "out": st.empty((32, 64), torch.float32),
                },
                name=f"overlapping_assemble_{planner.name.lower()}",
                golden=_overlapping_assemble_golden,
                rtol=0,
                atol=0,
            ),
            marks=pytest.mark.compile(memory_planner=planner),
        )
        for planner in _PLANNERS
    ],
    *[
        pytest.param(
            st.case(
                _disjoint_assemble_entry,
                inputs={
                    "source": st.arange(128 * 256, dtype=torch.float32, shape=(128, 256)),
                    "out": st.empty((128, 256), torch.float32),
                },
                name=f"disjoint_assemble_{planner.name.lower()}",
                golden=_disjoint_assemble_golden,
                rtol=0,
                atol=0,
            ),
            marks=pytest.mark.compile(memory_planner=planner),
        )
        for planner in _PLANNERS
    ],
    *[
        pytest.param(
            st.case(
                _chained_disjoint_assemble_entry,
                inputs={
                    "source": st.arange(128 * 256, dtype=torch.float32, shape=(128, 256)),
                    "out": st.empty((128, 256), torch.float32),
                },
                name=f"chained_disjoint_assemble_{planner.name.lower()}",
                golden=_chained_disjoint_assemble_golden,
                rtol=0,
                atol=0,
            ),
            marks=pytest.mark.compile(memory_planner=planner),
        )
        for planner in _PLANNERS
    ],
    *[
        pytest.param(
            st.case(
                _reinterpret_window_entry,
                inputs={
                    "source": st.arange(2048, dtype=torch.float32, shape=(32, 64)),
                    "out": st.empty((16, 64), torch.int32),
                },
                name=f"reinterpret_window_{planner.name.lower()}",
                golden=_reinterpret_window_golden,
                rtol=0,
                atol=0,
            ),
            marks=pytest.mark.compile(memory_planner=planner),
        )
        for planner in _PLANNERS
    ],
)
@pytest.mark.platforms("a2a3", "a2a3sim", reason="Static Buffer views default to a2/a3.")
def test_default_static_buffer_windows(case_run, request):
    case_run.assert_passed()
    if (
        request.config.getoption("--precompile-workers") is not None
        or request.config.getoption("--prepared-cases") is not None
    ):
        assert case_run.work_dir is not None
        program = ir.deserialize((case_run.work_dir / "buffer_ir.msgpack").read_bytes())
        assert isinstance(program, ir.Program)
        kernels = [
            function for function in program.functions.values() if ir.is_incore_type(function.func_type)
        ]
        assert len(kernels) == 1 and kernels[0].ir_stage == ir.FunctionIRStage.Buffer
        sources = list((case_run.work_dir / "ptoas").glob("*.pto"))
        assert len(sources) == 1
        assert "pto.subview" in sources[0].read_text()
        if "disjoint_assemble" in request.node.name:
            assert sources[0].read_text().count("pto.alloc_tile") == 1


@pl.jit.incore
def _dynamic_nested_kernel(
    source: pl.Tensor,
    out: pl.InOut[pl.Tensor],
    row: pl.Scalar[pl.INDEX],
    col: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX],
    cols: pl.Scalar[pl.INDEX],
    base: pl.Scalar[pl.INDEX],
):
    whole = pl.load(source, [0, 0], [64, 64])
    outer = pl.tile.slice(whole, [32, 48], [row, 0])
    window = pl.tile.slice(outer, [16, 32], [8, col * 16])
    value = pl.add(window, window)
    out = pl.store(whole, [base, 0], out)
    return pl.store(value, [base, 0], out)


@pl.jit
def _dynamic_nested_entry(source: pl.Tensor, out: pl.InOut[pl.Tensor]):
    # All invocations share one kernel artifact; empty -> partial -> full ->
    # empty catches metadata left over from a preceding nonempty invocation.
    for index in pl.range(7):
        row = index * 5
        col = index % 2
        if index == 1:
            rows = 1
            cols = 1
        elif index == 2:
            rows = 7
            cols = 13
        elif index == 3:
            rows = 16
            cols = 32
        elif index == 4:
            rows = 16
            cols = 0
        elif index == 5:
            rows = 0
            cols = 0
        else:
            rows = 0
            cols = 32
        base = index * 64
        out = _dynamic_nested_kernel(source, out, row, col, rows, cols, base)
    return out


@pl.jit.incore
def _dynamic_assemble_kernel(
    source: pl.Tensor,
    out: pl.InOut[pl.Tensor],
    row: pl.Scalar[pl.INDEX],
    col: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX],
    cols: pl.Scalar[pl.INDEX],
    base: pl.Scalar[pl.INDEX],
):
    whole = pl.load(source, [0, 0], [64, 64])
    outer = pl.tile.slice(whole, [32, 64], [row, 0])
    window = pl.tile.slice(outer, [16, 64], [8, 0])
    value = pl.tile.assemble(whole, window, [col * 16, 0])
    return pl.store(value, [base, 0], out)


@pl.jit
def _dynamic_assemble_entry(source: pl.Tensor, out: pl.InOut[pl.Tensor]):
    # All invocations share one kernel artifact; empty -> partial -> full ->
    # empty catches metadata left over from a preceding nonempty invocation.
    for index in pl.range(7):
        row = index * 5
        col = index % 2
        if index == 1:
            rows = 1
            cols = 1
        elif index == 2:
            rows = 7
            cols = 13
        elif index == 3:
            rows = 16
            cols = 32
        elif index == 4:
            rows = 16
            cols = 0
        elif index == 5:
            rows = 0
            cols = 0
        else:
            rows = 0
            cols = 32
        base = index * 64
        out = _dynamic_assemble_kernel(source, out, row, col, rows, cols, base)
    return out


@pl.jit.incore
def _dynamic_valid_load_kernel(
    source: pl.Tensor,
    out: pl.InOut[pl.Tensor],
    row: pl.Scalar[pl.INDEX],
    col: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX],
    cols: pl.Scalar[pl.INDEX],
    base: pl.Scalar[pl.INDEX],
):
    loaded = pl.load(source, [0, 0], [16, 32], valid_shape=[rows, cols])
    value = pl.add(loaded, loaded)
    return pl.store(value, [base, 0], out)


@pl.jit
def _dynamic_valid_load_entry(source: pl.Tensor, out: pl.InOut[pl.Tensor]):
    # All invocations share one kernel artifact; empty -> partial -> full ->
    # empty catches metadata left over from a preceding nonempty invocation.
    for index in pl.range(7):
        row = index * 5
        col = index % 2
        if index == 1:
            rows = 1
            cols = 1
        elif index == 2:
            rows = 7
            cols = 13
        elif index == 3:
            rows = 16
            cols = 32
        elif index == 4:
            rows = 16
            cols = 0
        elif index == 5:
            rows = 0
            cols = 0
        else:
            rows = 0
            cols = 32
        base = index * 64
        out = _dynamic_valid_load_kernel(source, out, row, col, rows, cols, base)
    return out


@pl.jit.incore
def _dynamic_valid_setter_kernel(
    source: pl.Tensor,
    out: pl.InOut[pl.Tensor],
    row: pl.Scalar[pl.INDEX],
    col: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX],
    cols: pl.Scalar[pl.INDEX],
    base: pl.Scalar[pl.INDEX],
):
    whole = pl.load(source, [0, 0], [16, 32])
    loaded = pl.tile.set_validshape(whole, rows, cols)
    value = pl.add(loaded, loaded)
    return pl.store(value, [base, 0], out)


@pl.jit
def _dynamic_valid_setter_entry(source: pl.Tensor, out: pl.InOut[pl.Tensor]):
    # All invocations share one kernel artifact; empty -> partial -> full ->
    # empty catches metadata left over from a preceding nonempty invocation.
    for index in pl.range(7):
        row = index * 5
        col = index % 2
        if index == 1:
            rows = 1
            cols = 1
        elif index == 2:
            rows = 7
            cols = 13
        elif index == 3:
            rows = 16
            cols = 32
        elif index == 4:
            rows = 16
            cols = 0
        elif index == 5:
            rows = 0
            cols = 0
        else:
            rows = 0
            cols = 32
        base = index * 64
        out = _dynamic_valid_setter_kernel(source, out, row, col, rows, cols, base)
    return out


@pl.jit.incore
def _dynamic_valid_mixed_kernel(
    source: pl.Tensor,
    out: pl.InOut[pl.Tensor],
    row: pl.Scalar[pl.INDEX],
    col: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX],
    cols: pl.Scalar[pl.INDEX],
    base: pl.Scalar[pl.INDEX],
):
    whole = pl.load(source, [0, 0], [64, 64])
    window = pl.tile.slice(whole, [16, 32], [row, col * 16], valid_shape=[16, cols])
    loaded = pl.load(source, [row, col * 16], [16, 32], valid_shape=[16, cols])
    value = pl.add(window, loaded)
    return pl.store(value, [base, 0], out)


@pl.jit
def _dynamic_valid_mixed_entry(source: pl.Tensor, out: pl.InOut[pl.Tensor]):
    # All invocations share one kernel artifact; empty -> partial -> full ->
    # empty catches metadata left over from a preceding nonempty invocation.
    for index in pl.range(7):
        row = index * 5
        col = index % 2
        if index == 1:
            rows = 1
            cols = 1
        elif index == 2:
            rows = 7
            cols = 13
        elif index == 3:
            rows = 16
            cols = 32
        elif index == 4:
            rows = 16
            cols = 0
        elif index == 5:
            rows = 0
            cols = 0
        else:
            rows = 0
            cols = 32
        base = index * 64
        out = _dynamic_valid_mixed_kernel(source, out, row, col, rows, cols, base)
    return out


def _dynamic_golden(tensors: dict[str, torch.Tensor], *, kind: str) -> dict[str, torch.Tensor]:
    source = tensors["source"]
    expected = tensors["out"].clone()
    for index, (rows, cols) in enumerate([(0, 32), (1, 1), (7, 13), (16, 32), (16, 0), (0, 0), (0, 32)]):
        row, col, base = index * 5, (index % 2) * 16, index * 64
        if kind == "nested":
            expected[base : base + 64] = source
            expected[base : base + 16, :32] = 2 * source[row + 8 : row + 24, col : col + 32]
        elif kind == "assemble":
            expected[base : base + 64] = source
            expected[base + col : base + col + 16] = source[row + 8 : row + 24].clone()
        elif kind == "valid_mixed":
            expected[base : base + 16, :cols] = 2 * source[row : row + 16, col : col + cols]
        else:
            expected[base : base + rows, :cols] = 2 * source[:rows, :cols]
    return {"out": expected}


@st.cases(
    *[
        pytest.param(
            st.case(
                entry,
                inputs={
                    "source": st.tensor(
                        (64, 64),
                        dtype,
                        init=lambda dtype=dtype: (
                            (torch.arange(4096).reshape(64, 64).remainder(37) - 18).to(dtype)
                        ),
                    ),
                    "out": st.full((448, 64), -777, dtype),
                },
                name=f"dynamic_{kind}_{planner.name.lower()}_{str(dtype).removeprefix('torch.')}",
                golden=partial(_dynamic_golden, kind=kind),
                rtol=0,
                atol=0,
            ),
            marks=pytest.mark.compile(memory_planner=planner),
        )
        for kind, entry in (
            ("nested", _dynamic_nested_entry),
            ("assemble", _dynamic_assemble_entry),
            ("valid_load", _dynamic_valid_load_entry),
            ("valid_setter", _dynamic_valid_setter_entry),
            ("valid_mixed", _dynamic_valid_mixed_entry),
        )
        for planner in _PLANNERS
        for dtype in (torch.float16, torch.float32, torch.int32)
    ]
)
@pytest.mark.platforms("a2a3", "a2a3sim", reason="Dynamic Vec Buffer rollout is limited to a2/a3.")
def test_default_dynamic_buffer_windows(case_run, request):
    case_run.assert_passed()
    if (
        request.config.getoption("--precompile-workers") is not None
        or request.config.getoption("--prepared-cases") is not None
    ):
        assert case_run.work_dir is not None
        program = ir.deserialize((case_run.work_dir / "buffer_ir.msgpack").read_bytes())
        assert isinstance(program, ir.Program)
        kernels = [f for f in program.functions.values() if ir.is_incore_type(f.func_type)]
        assert len(kernels) == 1 and kernels[0].ir_stage == ir.FunctionIRStage.Buffer
        sources = list((case_run.work_dir / "ptoas").glob("*.pto"))
        assert len(sources) == 1
        text = sources[0].read_text()
        if "valid" in case_run.case.name:
            assert "pto.set_validshape" in text and "scf.if" in text
        if (
            "nested" in case_run.case.name
            or "assemble" in case_run.case.name
            or "mixed" in case_run.case.name
        ):
            assert "pto.subview" in text


@pl.jit.incore
def _dynamic_state_kernel(
    source: pl.Tensor,
    out: pl.InOut[pl.Tensor],
    row: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX],
    cols: pl.Scalar[pl.INDEX],
    count: pl.Scalar[pl.INDEX],
    base: pl.Scalar[pl.INDEX],
):
    whole = pl.load(source, [0, 0], [64, 64])
    window = pl.tile.slice(whole, [16, 32], [row, 16])
    narrowed = pl.tile.set_validshape(window, rows, cols)
    out = pl.store(pl.add(narrowed, narrowed), [base, 0], out)
    out = pl.store(pl.add(window, window), [base + 16, 0], out)
    loaded = pl.load(source, [0, 0], [16, 32])
    partial = pl.tile.set_validshape(loaded, rows, cols)
    out = pl.store(pl.add(partial, partial), [base + 32, 0], out)
    out = pl.store(pl.add(loaded, loaded), [base + 48, 0], out)

    # A dynamic-valid Tile carry preserves its valid expressions. The same
    # allocation may have different metadata after the old-alias reads above.
    if count > 1:
        selected = pl.yield_(pl.add(partial, partial))
    else:
        selected = pl.yield_(partial)
    for _tile_index, (for_value,) in pl.range(count, init_values=(selected,)):
        for_result = pl.yield_(pl.add(for_value, for_value))
    for while_index, while_value in pl.while_(init_values=(0, for_result)):
        pl.cond(while_index < count)
        while_result_index, while_result = pl.yield_(while_index + 1, pl.add(while_value, while_value))
    out = pl.store(while_result, [base + 64, 0], out)

    # Changing valid extents travel as scalar SSA, including simultaneous
    # swaps. Zero iterations must retain the initial scalar state.
    for for_index, (for_width, for_other) in pl.range(count, init_values=(cols, 32)):
        for_view = pl.tile.set_validshape(window, 16, for_width)
        out = pl.store(for_view, [base + 96 + for_index * 16, 0], out)
        final_for_width, final_for_other = pl.yield_(for_other, for_width)
    final_for_view = pl.tile.set_validshape(window, 16, final_for_width)
    out = pl.store(final_for_view, [base + 144, 0], out)
    for state_index, state_width, state_other in pl.while_(init_values=(0, cols, 32)):
        pl.cond(state_index < count)
        state_view = pl.tile.set_validshape(window, 16, state_width)
        out = pl.store(state_view, [base + 160 + state_index * 16, 0], out)
        final_state_index, final_state_width, final_state_other = pl.yield_(
            state_index + 1, state_other, state_width
        )
    final_state_view = pl.tile.set_validshape(window, 16, final_state_width)
    out = pl.store(final_state_view, [base + 208, 0], out)
    return pl.store(whole, [base + 256, 0], out)


@pl.jit
def _dynamic_state_entry(source: pl.Tensor, config: pl.Tensor, out: pl.InOut[pl.Tensor]):
    for index in pl.range(7):
        rows = pl.tensor.read(config, [index, 0])
        cols = pl.tensor.read(config, [index, 1])
        count = pl.tensor.read(config, [index, 2])
        row = index * 5
        base = index * 320
        out = _dynamic_state_kernel(source, out, row, rows, cols, count, base)
    return out


def _make_state_config() -> torch.Tensor:
    return torch.tensor(
        [(0, 0, 0), (1, 1, 1), (7, 13, 2), (16, 32, 3), (16, 0, 2), (0, 32, 1), (0, 0, 0)],
        dtype=torch.int64,
    )


def _dynamic_state_golden(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    source = tensors["source"]
    expected = tensors["out"].clone()
    for index, (rows, cols, count) in enumerate(tensors["config"].tolist()):
        base = index * 320
        window = source[index * 5 : index * 5 + 16, 16:48]
        expected[base : base + rows, :cols] = 2 * window[:rows, :cols]
        expected[base + 16 : base + 32, :32] = 2 * window
        expected[base + 32 : base + 32 + rows, :cols] = 2 * source[:rows, :cols]
        expected[base + 48 : base + 64, :32] = 2 * source[:16, :32]
        factor = (2 if count > 1 else 1) * 4**count
        expected[base + 64 : base + 64 + rows, :cols] = factor * source[:rows, :cols]
        for offset in (96, 160):
            for iteration in range(count):
                width = cols if iteration % 2 == 0 else 32
                start = base + offset + iteration * 16
                expected[start : start + 16, :width] = window[:, :width]
        width = cols if count % 2 == 0 else 32
        for offset in (144, 208):
            expected[base + offset : base + offset + 16, :width] = window[:, :width]
        expected[base + 256 : base + 320] = source
    return {"out": expected}


@st.cases(
    *[
        pytest.param(
            st.case(
                _dynamic_state_entry,
                inputs={
                    "source": st.tensor(
                        (64, 64),
                        dtype,
                        init=lambda dtype=dtype: (
                            (torch.arange(4096).reshape(64, 64).remainder(17) - 8).to(dtype)
                        ),
                    ),
                    "config": st.tensor((7, 3), torch.int64, init=_make_state_config),
                    "out": st.full((2240, 64), -777, dtype),
                },
                name=f"dynamic_state_{planner.name.lower()}_{str(dtype).removeprefix('torch.')}",
                golden=_dynamic_state_golden,
                rtol=0,
                atol=0,
            ),
            marks=pytest.mark.compile(memory_planner=planner),
        )
        for planner in _PLANNERS
        for dtype in (torch.float16, torch.float32, torch.int32)
    ]
)
@pytest.mark.platforms("a2a3", "a2a3sim", reason="Dynamic Buffer state rollout is limited to a2/a3.")
def test_default_dynamic_buffer_state(case_run, request):
    case_run.assert_passed()
    if (
        request.config.getoption("--precompile-workers") is not None
        or request.config.getoption("--prepared-cases") is not None
    ):
        assert case_run.work_dir is not None
        program = ir.deserialize((case_run.work_dir / "buffer_ir.msgpack").read_bytes())
        assert isinstance(program, ir.Program)
        kernels = [f for f in program.functions.values() if ir.is_incore_type(f.func_type)]
        assert len(kernels) == 1 and kernels[0].ir_stage == ir.FunctionIRStage.Buffer
        properties = passes.IRPropertySet()
        properties.insert(passes.IRProperty.BufferIR)
        assert passes.PropertyVerifierRegistry.verify(properties, program) == []
        sources = list((case_run.work_dir / "ptoas").glob("*.pto"))
        assert len(sources) == 1
        text = sources[0].read_text()
        assert "pto.subview" in text and "pto.set_validshape" in text
        assert "scf.if" in text and "scf.for" in text and "scf.while" in text


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
