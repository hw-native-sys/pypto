# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Migrate existing compute contracts with live inputs and explicit scratch."""

import pypto.language as pl
import pytest
import torch
from buffer_pipeline_utils import buffer_recipe_pipeline
from pypto import ir, passes
from pypto.backend import BackendType
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend.pto_backend import _run_ptoas
from pypto.debug import torch_codegen
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.pypto_core import codegen

pytestmark = pytest.mark.usefixtures("ascend_backend")
_PLANNERS = (passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP, passes.MemoryPlanner.PTOAS)
_NATIVE_PLANNER_GROUPS = (
    pytest.param((passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP), id="addressed"),
    pytest.param((passes.MemoryPlanner.PTOAS,), id="ptoas"),
)
_ROWS = (("min", "add"), ("prod", "mul"), ("sum", "max"), ("max", "min"))

# STs exercise the related compute paths on device. Retain the isolated
# serialize/deserialize and direct assembler matrices too: the JIT route is
# not a substitute for assembling the UT's exact lowered artifact.


def _lower(program, planner, enabled):
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=enabled):
        return PassManager(OptimizationStrategy.Default).run_passes(program)


def _emit(lowered, planner):
    return codegen.PTOCodegen().generate(
        lowered, emit_tile_addr=planner != passes.MemoryPlanner.PTOAS, emit_source_loc=False
    )


def _roundtrip(lowered):
    restored = ir.deserialize(ir.serialize(lowered))
    assert isinstance(restored, ir.Program)
    ir.assert_structural_equal(lowered, restored, enable_auto_mapping=True)
    return restored


@pytest.fixture(scope="module")
def compute_mlir_cache():
    """Reuse only immutable MLIR for matching pure and native cases in one worker."""
    return {}


def _cached_emit(cache, key, planner, lower):
    if key not in cache:
        cache[key] = _emit(lower(), planner)
    return cache[key]


def _require_native():
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")


def _assemble_distinct(tmp_path, artifacts, *, arch="a2"):
    """Assemble each distinct source and flag set, not each planner name.

    The two addressed planners can emit identical slots for these kernels.
    Lower under *both* planners; if their bytes differ, exercise both assembler
    paths. PTOAS-managed allocation has a distinct compilation level.
    """
    outputs = {}
    for index, (planner, enabled, text) in enumerate(artifacts):
        level = "level2" if planner == passes.MemoryPlanner.PTOAS else "level3"
        flags = (f"--pto-arch={arch}", f"--pto-level={level}")
        key = (text, flags)
        if key not in outputs:
            source = tmp_path / f"{index}-{'buffer' if enabled else 'tile'}.pto"
            source.write_text(text)
            output = source.with_suffix(".cpp")
            _run_ptoas(str(source), str(output), list(flags))
            outputs[key] = output
        assert outputs[key].is_file()


def _row_program(reduction, broadcast, valid=(16, 64), dtype="FP32", extra_scratch=False):
    row, col = valid
    scalar = "cols: pl.Scalar[pl.INDEX], " if isinstance(col, str) else ""
    tmp = ", scratch" if extra_scratch else ""
    return pl.parse_program(f"""
@pl.program
class RowCompute:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, {scalar}a: pl.Tensor[[16, 64], pl.{dtype}],
               out: pl.InOut[pl.Tensor[[32, 64], pl.{dtype}]]) -> pl.Tensor[[32, 64], pl.{dtype}]:
        source = pl.load(a, [0, 0], [16, 64], valid_shape=[{row}, {col}])
        scratch = pl.create_tile([16, 64], dtype=pl.{dtype}, target_memory=pl.MemorySpace.Vec)
        column = pl.tile.row_{reduction}(source, scratch)
        result = pl.tile.row_expand_{broadcast}(source, column{tmp})
        out = pl.store(result, [0, 0], out)
        return pl.store(source, [16, 0], out)
""")


@pytest.mark.parametrize("planner", _PLANNERS)
@pytest.mark.parametrize("valid", [(16, 64), (13, 57)])
@pytest.mark.parametrize("reduction,broadcast", _ROWS)
def test_default_row_compute_matches_tile_and_buffer(
    planner, valid, reduction, broadcast, compute_mlir_cache
):
    source = torch.rand((16, 64), generator=torch.Generator().manual_seed(28)) * 0.02 + 0.99
    rows, cols = valid
    active = source[:rows, :cols]
    column = {"min": torch.amin, "prod": torch.prod, "sum": torch.sum, "max": torch.amax}[reduction](
        active, dim=-1, keepdim=True
    )
    expected = torch.full((32, 64), -777.0)
    expected[:rows, :cols] = {"add": torch.add, "mul": torch.mul, "max": torch.maximum, "min": torch.minimum}[
        broadcast
    ](active, column)
    expected[16 : 16 + rows, :cols] = active
    for enabled in (False, True):
        lowered = _lower(_row_program(reduction, broadcast, valid), planner, enabled)
        kernel = lowered.get_function("kernel")
        assert kernel is not None
        assert (kernel.ir_stage == ir.FunctionIRStage.Buffer) == enabled
        restored = _roundtrip(lowered)
        # Legacy Torch arithmetic drops Tile valid metadata and reduces padded
        # cells. Partial Tile behavior is checked by native/device tests; Buffer
        # replay carries explicit valid descriptors and must preserve sentinels.
        if enabled or valid == (16, 64):
            namespace = {}
            exec(torch_codegen(restored), namespace)  # noqa: S102
            output = torch.full_like(expected, -777.0)
            namespace["kernel"](source, output)
            torch.testing.assert_close(output, expected)
        # The second store observes the old input after scratch and destination
        # writes, while sentinel cells expose any enlarged valid rectangle.
        key = ("row", planner, valid, reduction, broadcast, enabled)
        text = _cached_emit(compute_mlir_cache, key, planner, lambda: restored)
        assert text.count(f"pto.trow{reduction} ins(") == 1
        assert text.count(f"pto.trowexpand{broadcast} ins(") == 1


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("planners", _NATIVE_PLANNER_GROUPS)
@pytest.mark.parametrize("valid", [(16, 64), (13, 57)])
@pytest.mark.parametrize("reduction,broadcast", _ROWS)
def test_native_row_compute(tmp_path, planners, valid, reduction, broadcast, compute_mlir_cache):
    _require_native()
    artifacts = []
    for planner in planners:
        for enabled in (False, True):
            key = ("row", planner, valid, reduction, broadcast, enabled)
            text = _cached_emit(
                compute_mlir_cache,
                key,
                planner,
                lambda: _roundtrip(_lower(_row_program(reduction, broadcast, valid), planner, enabled)),
            )
            artifacts.append((planner, enabled, text))
    _assemble_distinct(tmp_path, artifacts)


@pytest.mark.parametrize("planner", _PLANNERS)
@pytest.mark.parametrize("kind", ["fp16", "dynamic", "optional_scratch"])
def test_new_row_selection_preserves_unverified_forms(planner, kind):
    program = _row_program(
        "min",
        "add",
        (16, "cols" if kind == "dynamic" else 64),
        "FP16" if kind == "fp16" else "FP32",
        extra_scratch=kind == "optional_scratch",
    )
    kernel = _lower(program, planner, True).get_function("kernel")
    assert kernel is not None and kernel.ir_stage != ir.FunctionIRStage.Buffer


_COLUMNS = (("sum", "add"), ("max", "sub"), ("min", "mul"), ("prod", "div"), ("max", "max"), ("min", "min"))


def _column_program(reduction, broadcast, valid=(16, 64), dtype="FP32", extra_scratch=False, preserve=True):
    rows, cols = valid
    scalar = "rows: pl.Scalar[pl.INDEX], " if isinstance(rows, str) else ""
    scratch = (
        f"scratch = pl.create_tile([16, 64], dtype=pl.{dtype}, target_memory=pl.MemorySpace.Vec)"
        if extra_scratch
        else ""
    )
    extra = ", scratch" if extra_scratch else ""
    old = "out = pl.store(source, [16, 0], out)" if preserve else ""
    return pl.parse_program(f"""
@pl.program
class ColumnCompute:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, {scalar}a: pl.Tensor[[16, 64], pl.{dtype}],
               out: pl.InOut[pl.Tensor[[32, 64], pl.{dtype}]]) -> pl.Tensor[[32, 64], pl.{dtype}]:
        source = pl.load(a, [0, 0], [16, 64], valid_shape=[{rows}, {cols}])
        {scratch}
        row = pl.tile.col_{reduction}(source{extra})
        result = pl.tile.col_expand_{broadcast}(source, row)
        out = pl.store(result, [0, 0], out)
        {old}
        return out
""")


@pytest.mark.parametrize("planner", _PLANNERS)
@pytest.mark.parametrize("valid", [(16, 64), (13, 57)])
@pytest.mark.parametrize("reduction,broadcast", _COLUMNS)
@pytest.mark.parametrize("preserve", [False, True])
def test_default_column_compute_matches_tile_and_buffer(
    planner, valid, reduction, broadcast, preserve, compute_mlir_cache
):
    source = torch.rand((16, 64), generator=torch.Generator().manual_seed(29)) * 0.02 + 0.99
    rows, cols = valid
    active = source[:rows, :cols]
    row = {"min": torch.amin, "prod": torch.prod, "sum": torch.sum, "max": torch.amax}[reduction](
        active, dim=0, keepdim=True
    )
    expected = torch.full((32, 64), -777.0)
    expected[:rows, :cols] = {
        "add": torch.add,
        "sub": torch.sub,
        "mul": torch.mul,
        "div": torch.div,
        "max": torch.maximum,
        "min": torch.minimum,
    }[broadcast](active, row)
    if preserve:
        expected[16 : 16 + rows, :cols] = active
    for enabled in (False, True):
        lowered = _lower(_column_program(reduction, broadcast, valid, preserve=preserve), planner, enabled)
        kernel = lowered.get_function("kernel")
        assert kernel is not None and (kernel.ir_stage == ir.FunctionIRStage.Buffer) == enabled
        restored = _roundtrip(lowered)
        # Buffer replay tracks valid rectangles. Legacy Tile replay does not;
        # partial Tile inputs are checked through native compilation and devices.
        if enabled or valid == (16, 64):
            namespace = {}
            exec(torch_codegen(restored), namespace)  # noqa: S102
            output = torch.full_like(expected, -777.0)
            namespace["kernel"](source, output)
            torch.testing.assert_close(output, expected)
        key = ("column", planner, valid, reduction, broadcast, preserve, enabled)
        text = _cached_emit(compute_mlir_cache, key, planner, lambda: restored)
        assert text.count(f"pto.tcol{reduction} ins(") == 1
        assert text.count(f"pto.tcolexpand{broadcast} ins(") == 1


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("planners", _NATIVE_PLANNER_GROUPS)
@pytest.mark.parametrize("valid", [(16, 64), (13, 57)])
@pytest.mark.parametrize("reduction,broadcast", _COLUMNS)
@pytest.mark.parametrize("preserve", [False, True])
def test_native_column_compute(tmp_path, planners, valid, reduction, broadcast, preserve, compute_mlir_cache):
    """Native placement differs when the isolated source is live or dead."""
    _require_native()
    artifacts = []
    for planner in planners:
        for enabled in (False, True):
            key = ("column", planner, valid, reduction, broadcast, preserve, enabled)
            text = _cached_emit(
                compute_mlir_cache,
                key,
                planner,
                lambda: _roundtrip(
                    _lower(_column_program(reduction, broadcast, valid, preserve=preserve), planner, enabled)
                ),
            )
            artifacts.append((planner, enabled, text))
    _assemble_distinct(tmp_path, artifacts)


@pytest.mark.parametrize("planner", _PLANNERS)
@pytest.mark.parametrize("kind", ["fp16", "dynamic", "optional_scratch"])
def test_column_selection_preserves_unverified_forms(planner, kind):
    program = _column_program(
        "sum",
        "add",
        ("rows" if kind == "dynamic" else 16, 64),
        "FP16" if kind == "fp16" else "FP32",
        extra_scratch=kind == "optional_scratch",
    )
    kernel = _lower(program, planner, True).get_function("kernel")
    assert kernel is not None and kernel.ir_stage != ir.FunctionIRStage.Buffer


def _transpose_program(shape=(16, 32), dtype="FP32", partial=False):
    rows, cols = shape
    return pl.parse_program(f"""
@pl.program
class TransposeCompute:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[{rows}, {cols}], pl.{dtype}],
               out: pl.Out[pl.Tensor[[{cols}, {rows}], pl.{dtype}]],
               old: pl.Out[pl.Tensor[[{rows}, {cols}], pl.{dtype}]]) -> tuple[
                   pl.Tensor[[{cols}, {rows}], pl.{dtype}], pl.Tensor[[{rows}, {cols}], pl.{dtype}]]:
        source = pl.load(a, [0, 0], [{rows}, {cols}], valid_shape=[{rows - int(partial)}, {cols}])
        result = pl.tile.transpose(source, -2, -1)
        out = pl.store(result, [0, 0], out)
        old = pl.store(source, [0, 0], old)
        return out, old
""")


@pytest.mark.parametrize("planner", _PLANNERS)
@pytest.mark.parametrize("shape", [(16, 32), (32, 64), (24, 40)])
def test_default_transpose_reuses_planned_scratch_and_preserves_input(planner, shape, compute_mlir_cache):
    source = torch.arange(shape[0] * shape[1], dtype=torch.float32).reshape(shape)
    for enabled in (False, True):
        lowered = _lower(_transpose_program(shape), planner, enabled)
        kernel = lowered.get_function("kernel")
        assert kernel is not None
        assert (kernel.ir_stage == ir.FunctionIRStage.Buffer) == enabled
        restored = _roundtrip(lowered)
        namespace = {}
        exec(torch_codegen(restored), namespace)  # noqa: S102
        output, old = torch.zeros_like(source.T), torch.zeros_like(source)
        namespace["kernel"](source, output, old)
        torch.testing.assert_close(output, source.T)
        torch.testing.assert_close(old, source)
        key = ("transpose", planner, shape, enabled)
        text = _cached_emit(compute_mlir_cache, key, planner, lambda: restored)
        assert text.count("pto.ttrans ins(") == 1
        if enabled:
            printed = ir.python_print(restored)
            assert "buffer.transpose(" in printed
            assert "tile.transpose(" not in printed


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("planners", _NATIVE_PLANNER_GROUPS)
@pytest.mark.parametrize("shape", [(16, 32), (32, 64), (24, 40)])
def test_native_transpose_compute(tmp_path, planners, shape, compute_mlir_cache):
    _require_native()
    artifacts = []
    for planner in planners:
        for enabled in (False, True):
            key = ("transpose", planner, shape, enabled)
            text = _cached_emit(
                compute_mlir_cache,
                key,
                planner,
                lambda: _roundtrip(_lower(_transpose_program(shape), planner, enabled)),
            )
            artifacts.append((planner, enabled, text))
    _assemble_distinct(tmp_path, artifacts)


@pytest.mark.parametrize("planner", _PLANNERS)
@pytest.mark.parametrize("kind", ["partial", "fp16"])
def test_transpose_selection_preserves_unverified_forms(planner, kind):
    program = _transpose_program(dtype="FP16" if kind == "fp16" else "FP32", partial=kind == "partial")
    kernel = _lower(program, planner, True).get_function("kernel")
    assert kernel is not None and kernel.ir_stage != ir.FunctionIRStage.Buffer


_A5_COMPUTE = (
    *(("row", operation) for operation in _ROWS),
    ("transpose", ()),
    *(("column", operation) for operation in _COLUMNS),
)


def _a5_compute_program(kind, operation):
    if kind == "transpose":
        return _transpose_program()
    return (_row_program if kind == "row" else _column_program)(*operation)


def _explicit_buffer(program, planner):
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=True):
        return buffer_recipe_pipeline().run(program)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("planner", _PLANNERS)
@pytest.mark.parametrize("kind,operation", _A5_COMPUTE)
def test_explicit_a5_compute_keeps_default_boundary(
    ascend_backend, planner, kind, operation, compute_mlir_cache
):
    assert ascend_backend == BackendType.Ascend950
    program = _a5_compute_program(kind, operation)
    kernel = _lower(program, planner, True).get_function("kernel")
    assert kernel is not None and kernel.ir_stage != ir.FunctionIRStage.Buffer
    # Explicit recipes are available without enabling default A5 selection
    # before that platform's device rollout is complete.
    lowered = _explicit_buffer(program, planner)
    kernel = lowered.get_function("kernel")
    assert kernel is not None and kernel.ir_stage == ir.FunctionIRStage.Buffer
    key = ("a5", kind, operation, planner)
    text = _cached_emit(compute_mlir_cache, key, planner, lambda: lowered)
    if kind == "transpose":
        assert text.count("pto.ttrans ins(") == 1
    else:
        reduction, broadcast = operation
        prefix = "row" if kind == "row" else "col"
        assert text.count(f"pto.t{prefix}{reduction} ins(") == 1
        assert text.count(f"pto.t{prefix}expand{broadcast} ins(") == 1


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("kind,operation", _A5_COMPUTE)
@pytest.mark.parametrize("planners", _NATIVE_PLANNER_GROUPS)
def test_native_explicit_a5_compute(tmp_path, ascend_backend, kind, operation, planners, compute_mlir_cache):
    _require_native()
    assert ascend_backend == BackendType.Ascend950
    artifacts = []
    for planner in planners:
        key = ("a5", kind, operation, planner)
        text = _cached_emit(
            compute_mlir_cache,
            key,
            planner,
            lambda: _explicit_buffer(_a5_compute_program(kind, operation), planner),
        )
        artifacts.append((planner, True, text))
    _assemble_distinct(tmp_path, artifacts, arch="a5")


def _column_reduction_program(reduction, valid):
    rows, cols = valid
    return pl.parse_program(f"""
@pl.program
class ColumnReduction:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[16, 64], pl.FP32],
               out: pl.InOut[pl.Tensor[[1, 64], pl.FP32]]) -> pl.Tensor[[1, 64], pl.FP32]:
        source = pl.load(a, [0, 0], [16, 64], valid_shape=[{rows}, {cols}])
        row = pl.tile.col_{reduction}(source)
        return pl.store(row, [0, 0], out)
""")


@pytest.mark.parametrize("planner", _PLANNERS)
@pytest.mark.parametrize("reduction", ["sum", "max", "min", "prod"])
@pytest.mark.parametrize("valid", [(16, 64), (13, 57)])
def test_column_reduction_dead_source_uses_disjoint_destination(
    planner, reduction, valid, compute_mlir_cache
):
    # With no later source use, an unconstrained planner could reuse a prefix of
    # its allocation. Buffer requires disjoint reduction storage before lowering.
    lowered = _lower(_column_reduction_program(reduction, valid), planner, True)
    kernel = lowered.get_function("kernel")
    assert kernel is not None and kernel.ir_stage == ir.FunctionIRStage.Buffer
    rows, cols = valid
    source = torch.rand((16, 64), generator=torch.Generator().manual_seed(30)) * 0.02 + 0.99
    output = torch.full((1, 64), -777.0)
    expected = output.clone()
    expected[:, :cols] = {"sum": torch.sum, "max": torch.amax, "min": torch.amin, "prod": torch.prod}[
        reduction
    ](source[:rows, :cols], dim=0, keepdim=True)
    namespace = {}
    exec(torch_codegen(lowered), namespace)  # noqa: S102
    namespace["kernel"](source, output)
    torch.testing.assert_close(output, expected)
    key = ("dead-source", reduction, valid, planner)
    text = _cached_emit(compute_mlir_cache, key, planner, lambda: lowered)
    assert text.count(f"pto.tcol{reduction} ins(") == 1


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("planners", _NATIVE_PLANNER_GROUPS)
@pytest.mark.parametrize("reduction", ["sum", "max", "min", "prod"])
@pytest.mark.parametrize("valid", [(16, 64), (13, 57)])
def test_native_column_reduction_dead_source(tmp_path, reduction, valid, planners, compute_mlir_cache):
    """Cover the reduction-only allocation path not exercised by the live-source ST."""
    _require_native()
    artifacts = []
    for planner in planners:
        key = ("dead-source", reduction, valid, planner)
        text = _cached_emit(
            compute_mlir_cache,
            key,
            planner,
            lambda: _lower(_column_reduction_program(reduction, valid), planner, True),
        )
        artifacts.append((planner, True, text))
    _assemble_distinct(tmp_path, artifacts)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
