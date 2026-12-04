# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Pipeline-source diagnostics for memory reuse, independent of packing choices."""

import re
from pathlib import Path

import pypto.language as pl
import pytest
from pypto import ir, passes
from pypto.backend import BackendType

from .storage_test_utils import without_call_memrefs


@pytest.fixture(autouse=True)
def legacy_storage_context(pass_verification_instruments, ascend_backend):
    """Exercise the PYPTO reuse planner without changing its storage policy."""
    with passes.PassContext(pass_verification_instruments, enable_buffer_ir=False):
        yield


def _pipeline_spans(program: ir.Program) -> list[ir.Span]:
    spans: list[ir.Span] = []

    class Collector(ir.IRVisitor):
        def visit_for_stmt(self, op: ir.ForStmt) -> None:
            if op.kind == ir.ForKind.Pipeline:
                spans.append(op.span)
            # A fresh trampoline lets nested loops reach this same Python override.
            Collector().visit_control_flow_body(op.body)

    Collector().visit_program(program)
    return spans


def _reuse(program: ir.Program) -> ir.Program:
    return passes.memory_reuse()(passes.materialize_semantic_aliases()(passes.init_mem_ref()(program)))


def _lower_and_reuse(program: ir.Program) -> ir.Program:
    lowered = passes.lower_pipeline_loops()(program)
    scheduled = passes.canonicalize_io_order()(lowered)
    return _reuse(scheduled)


def _warnings(stderr: str) -> list[str]:
    return [line for line in stderr.splitlines() if "[warning] [MemoryReuse]" in line]


def _origin(group: int, stage: int, span: ir.Span) -> str:
    """Encode a fixture's origin using the existing string-attribute surface."""
    filename = span.filename.replace("\\", "\\\\").replace('"', '\\"')
    return (
        f"{group} {stage} {span.begin_line} {span.begin_column} "
        f'{span.end_line} {span.end_column} "{filename}"\n'
    )


def _with_pipeline_origins(program: ir.Program, origins: dict[str, str | bool | int]) -> ir.Program:
    """Insert native attribute values without interpreting closure values as IR expressions."""

    class OriginInjector(ir.IRMutator):
        def visit_call(self, op: ir.Call) -> ir.Expr:
            membership = op.attrs.get("pipeline_membership")
            if not isinstance(membership, str) or membership not in origins:
                return super().visit_call(op)
            attrs = dict(op.attrs)
            attrs["pipeline_origins"] = origins[membership]
            return ir.Call(op.op, op.args, op.kwargs, attrs, op.type, op.span)

    return OriginInjector().visit_program(program)


def _rms_program(stage: int, tile_rows: int = 64) -> ir.Program:
    """The public compile path must diagnose scratch pressure as well as loads."""

    @pl.program
    class RmsReduction:
        @pl.function(type=pl.FunctionType.Opaque)
        def main(
            self,
            x: pl.Tensor[[32, 16384], pl.FP32],
            partial: pl.Out[pl.Tensor[[8, 64], pl.FP32]],
        ):
            rows = pl.tensor.dim(x, 0)
            for task in pl.spmd(((rows + tile_rows - 1) // tile_rows) * 8, name_hint="hc_head_rms"):
                row_start = task // 8 * tile_rows
                slice_id = task % 8
                slice_start = slice_id * 2048
                valid_rows = pl.min(tile_rows, rows - row_start)
                sq_sum = pl.full([1, tile_rows], dtype=pl.FP32, value=0.0)
                for block in pl.pipeline(8, stage=stage):
                    k_start = slice_start + block * 256
                    if valid_rows == tile_rows:
                        values = x[row_start : row_start + tile_rows, k_start : k_start + 256]
                        squared = pl.mul(values, values)
                        row_sums = pl.row_sum(squared)
                        sq_sum = pl.add(sq_sum, pl.reshape(row_sums, [1, tile_rows]))
                    else:
                        tail = pl.slice(
                            x,
                            [tile_rows, 256],
                            [row_start, k_start],
                            valid_shape=[valid_rows, 256],
                        )
                        squared_tail = pl.mul(tail, tail)
                        tail_sums = pl.row_sum(squared_tail)
                        sq_sum = pl.add(sq_sum, pl.reshape(tail_sums, [1, tile_rows]))
                partial = pl.assemble(partial, sq_sum, [slice_id, row_start])
            return partial

    return RmsReduction


@pytest.mark.parametrize("stage", [2, 4])
@pytest.mark.parametrize("enable_buffer_ir", [False, True], ids=["legacy-storage", "buffer-ir"])
def test_compile_reports_reduction_pipeline_overflow(
    stage: int, enable_buffer_ir: bool, tmp_path: Path, capfd, pass_verification_instruments
):
    """The full entry point names the loop even when only scratch makes it overflow."""
    program = _rms_program(stage)
    loop_span = _pipeline_spans(program)[0]

    with passes.PassContext(pass_verification_instruments, enable_buffer_ir=enable_buffer_ir):
        with pytest.raises(ValueError, match=r"Vec buffer usage .* exceeds platform limit"):
            ir.compile(
                program,
                backend_type=BackendType.Ascend910,
                skip_ptoas=True,
                dump_passes=False,
                output_dir=str(tmp_path),
            )

    warnings = _warnings(capfd.readouterr().err)
    assert len(warnings) == 1
    warning = warnings[0]
    assert "Vec reuse plan exceeds capacity" in warning
    assert "hc_head_rms" in warning
    assert f"pipeline(stage={stage})" in warning
    assert loop_span.to_string() in warning
    footprint = re.search(r"\((\d+) B > (\d+) B\)", warning)
    assert footprint is not None
    required, capacity = map(int, footprint.groups())
    assert capacity == 184 * 1024
    # Stage 2's input tiles alone need only 128 KiB: scratch must be counted.
    assert required >= (stage + 1) * 64 * 1024
    assert required > capacity


def test_successful_reuse_does_not_report_overflow(tmp_path: Path, capfd):
    """A smaller physical tile must not warn merely because stage=4 is requested."""
    ir.compile(
        _rms_program(stage=4, tile_rows=16),
        backend_type=BackendType.Ascend910,
        skip_ptoas=True,
        dump_passes=False,
        output_dir=str(tmp_path),
    )
    assert not _warnings(capfd.readouterr().err)


def _paired_reduction_program(trips: int, stage: int) -> ir.Program:
    """Two co-live payloads plus scratch overflow Vec even in a short tail."""

    @pl.program
    class PairedReduction:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            x: pl.Tensor[[64, 2048], pl.FP32],
            out: pl.Out[pl.Tensor[[64, 8], pl.FP32]],
        ) -> pl.Tensor[[64, 8], pl.FP32]:
            for k, (out_iter,) in pl.pipeline(trips, stage=stage, init_values=(out,)):
                a = pl.tile.load(x, [0, k * 256], [64, 256], target_memory=pl.Mem.Vec)
                b = pl.tile.load(x, [0, 1024 + k * 256], [64, 256], target_memory=pl.Mem.Vec)
                squared_a = pl.tile.mul(a, a)
                tmp_a = pl.tile.create([64, 256], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                sum_a = pl.tile.row_sum(squared_a, tmp_a)
                squared_b = pl.tile.mul(b, b)
                tmp_b = pl.tile.create([64, 256], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                sum_b = pl.tile.row_sum(squared_b, tmp_b)
                value = pl.tile.add(sum_a, sum_b)
                stored = pl.tile.store(value, [0, k], out_iter)
                result = pl.yield_(stored)
            return result

    return PairedReduction


def test_tail_reports_requested_stage(capfd):
    """A two-clone tail from source stage=4 must not be attributed to stage=2."""
    program = _paired_reduction_program(trips=2, stage=4)
    loop_span = _pipeline_spans(program)[0]
    after = _lower_and_reuse(program)
    warnings = _warnings(capfd.readouterr().err)

    assert len(warnings) == 1
    assert "pipeline(stage=4)" in warnings[0]
    assert "pipeline(stage=2)" not in warnings[0]
    assert loop_span.to_string() in warnings[0]
    assert "pipeline_origins" not in str(after)
    with pytest.raises(ValueError, match="Vec buffer usage"):
        passes.allocate_memory_addr()(after)


@pytest.mark.parametrize("loop_kind", ["for", "while"])
def test_loop_carries_preserve_pipeline_diagnostics(loop_kind: str, capfd):
    """Visiting loop-carry bindings once must preserve nested pipeline origins."""
    header = (
        "for outer_out, step in pl.while_(init_values=(out, 0)):\n            pl.cond(step < 2)"
        if loop_kind == "while"
        else "for _outer, (outer_out, step) in pl.range(2, init_values=(out, 0)):"
    )
    # Both loop kinds carry a tensor and a scalar. The inner initializer refers
    # to the scalar twice, so body references must not re-expand its binding.
    program = pl.parse_program(
        f"""
@pl.program
class CarriedReduction:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[64, 2048], pl.FP32],
               out: pl.Out[pl.Tensor[[64, 8], pl.FP32]]) -> pl.Tensor[[64, 8], pl.FP32]:
        {header}
            for k, (out_iter, repeated_step) in pl.pipeline(
                2, stage=4, init_values=(outer_out, step + step)):
                a = pl.tile.load(x, [0, k * 256], [64, 256], target_memory=pl.Mem.Vec)
                b = pl.tile.load(x, [0, 1024 + k * 256], [64, 256], target_memory=pl.Mem.Vec)
                squared_a = pl.tile.mul(a, a)
                tmp_a = pl.tile.create([64, 256], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                sum_a = pl.tile.row_sum(squared_a, tmp_a)
                squared_b = pl.tile.mul(b, b)
                tmp_b = pl.tile.create([64, 256], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                sum_b = pl.tile.row_sum(squared_b, tmp_b)
                value = pl.tile.add(sum_a, sum_b)
                stored = pl.tile.store(value, [0, k], out_iter)
                inner_result, _inner_step = pl.yield_(stored, repeated_step)
            result, _final_step = pl.yield_(inner_result, step + 1)
        return result
""",
        filename="pipeline_carry_diagnostics.py",
    )
    loop_spans = _pipeline_spans(program)
    assert len(loop_spans) == 1

    after = _lower_and_reuse(program)
    warnings = _warnings(capfd.readouterr().err)

    assert len(warnings) == 1
    assert "Vec reuse plan exceeds capacity in 'kernel'" in warnings[0]
    assert warnings[0].count("pipeline(stage=4)") == 1
    assert warnings[0].count(loop_spans[0].to_string()) == 1
    assert "pipeline_origins" not in str(after)
    assert "pipeline_membership" not in str(after)


def test_nested_pipeline_origins_are_not_overwritten(capfd):
    """Nested cloning retains both original loops rather than only the inner one."""

    @pl.program
    class NestedReduction:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            x: pl.Tensor[[64, 2048], pl.FP32],
            out: pl.Out[pl.Tensor[[64, 4], pl.FP32]],
        ) -> pl.Tensor[[64, 4], pl.FP32]:
            for outer, (outer_out,) in pl.pipeline(2, stage=2, init_values=(out,)):
                for inner, (inner_out,) in pl.pipeline(2, stage=4, init_values=(outer_out,)):
                    k = outer * 2 + inner
                    a = pl.tile.load(x, [0, k * 256], [64, 256], target_memory=pl.Mem.Vec)
                    b = pl.tile.load(x, [0, 1024 + k * 256], [64, 256], target_memory=pl.Mem.Vec)
                    squared_a = pl.tile.mul(a, a)
                    tmp_a = pl.tile.create([64, 256], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                    sum_a = pl.tile.row_sum(squared_a, tmp_a)
                    squared_b = pl.tile.mul(b, b)
                    tmp_b = pl.tile.create([64, 256], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                    sum_b = pl.tile.row_sum(squared_b, tmp_b)
                    value = pl.tile.add(sum_a, sum_b)
                    stored = pl.tile.store(value, [0, k], inner_out)
                    inner_result = pl.yield_(stored)
                outer_result = pl.yield_(inner_result)
            return outer_result

    loop_spans = _pipeline_spans(NestedReduction)
    assert len(loop_spans) == 2
    _lower_and_reuse(NestedReduction)
    warnings = _warnings(capfd.readouterr().err)
    assert len(warnings) == 1
    for span in loop_spans:
        assert warnings[0].count(span.to_string()) == 1
    assert "check pipelines" in warnings[0]
    assert "stage=2" in warnings[0]
    assert "stage=4" in warnings[0]


def _four_live_inputs(first_origin: str | bool | int, second_origin: str | bool | int) -> ir.Program:
    """Represent two unrelated lowered pipeline groups sharing the Vec budget."""

    @pl.program
    class TwoGroups:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            x: pl.Tensor[[64, 1024], pl.FP32],
            out0: pl.Out[pl.Tensor[[64, 1], pl.FP32]],
            out1: pl.Out[pl.Tensor[[64, 1], pl.FP32]],
            out2: pl.Out[pl.Tensor[[64, 1], pl.FP32]],
            out3: pl.Out[pl.Tensor[[64, 1], pl.FP32]],
        ) -> pl.Tensor[[64, 1], pl.FP32]:
            a = pl.tile.load(
                x,
                [0, 0],
                [64, 256],
                target_memory=pl.Mem.Vec,
                attrs={"pipeline_membership": "0:0"},
            )
            b = pl.tile.load(
                x,
                [0, 256],
                [64, 256],
                target_memory=pl.Mem.Vec,
                attrs={"pipeline_membership": "0:1"},
            )
            c = pl.tile.load(
                x,
                [0, 512],
                [64, 256],
                target_memory=pl.Mem.Vec,
                attrs={"pipeline_membership": "1:0"},
            )
            d = pl.tile.load(
                x,
                [0, 768],
                [64, 256],
                target_memory=pl.Mem.Vec,
                attrs={"pipeline_membership": "1:1"},
            )
            a2 = pl.tile.mul(a, a)
            tmp_a = pl.tile.create([64, 256], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            sa = pl.tile.row_sum(a2, tmp_a)
            out0 = pl.tile.store(sa, [0, 0], out0)
            b2 = pl.tile.mul(b, b)
            tmp_b = pl.tile.create([64, 256], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            sb = pl.tile.row_sum(b2, tmp_b)
            out1 = pl.tile.store(sb, [0, 0], out1)
            c2 = pl.tile.mul(c, c)
            tmp_c = pl.tile.create([64, 256], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            sc = pl.tile.row_sum(c2, tmp_c)
            out2 = pl.tile.store(sc, [0, 0], out2)
            d2 = pl.tile.mul(d, d)
            tmp_d = pl.tile.create([64, 256], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            sd = pl.tile.row_sum(d2, tmp_d)
            out3 = pl.tile.store(sd, [0, 0], out3)
            return out3

    return _with_pipeline_origins(
        TwoGroups,
        {"0:0": first_origin, "0:1": first_origin, "1:0": second_origin, "1:1": second_origin},
    )


def test_overflow_reports_all_pipeline_origins(capfd):
    """One function-wide footprint is associated with both participating loops."""
    first = ir.Span("kernels/first.py", 11, 5, 20, 1)
    second = ir.Span("kernels/second.py", 23, 9, 35, 1)
    _reuse(_four_live_inputs(_origin(0, 4, first), _origin(1, 2, second)))
    warnings = _warnings(capfd.readouterr().err)

    assert len(warnings) == 1
    assert "Vec reuse plan exceeds capacity in 'kernel'" in warnings[0]
    assert "check pipelines" in warnings[0]
    assert warnings[0].count("stage=4") == 1
    assert warnings[0].count("stage=2") == 1
    assert warnings[0].count(first.to_string()) == 1
    assert warnings[0].count(second.to_string()) == 1


def test_non_vector_pipeline_reports_its_memory_space(capfd):
    """The same diagnostic applies to L0 operands without any reduction scratch."""
    source = ir.Span("kernels/matmul.py", 17, 9, 25, 1)
    origins = _origin(0, 2, source)

    @pl.program
    class MatmulPair:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            a: pl.Tensor[[16, 128], pl.BF16],
            b: pl.Tensor[[128, 384], pl.BF16],
            out0: pl.Out[pl.Tensor[[16, 192], pl.FP32]],
            out1: pl.Out[pl.Tensor[[16, 192], pl.FP32]],
        ) -> pl.Tensor[[16, 192], pl.FP32]:
            am = pl.tile.load(a, [0, 0], [16, 128], target_memory=pl.Mem.Mat)
            left = pl.tile.move(am, target_memory=pl.Mem.Left)
            bm0 = pl.tile.load(b, [0, 0], [128, 192], target_memory=pl.Mem.Mat)
            right0 = pl.tile.move(
                bm0,
                target_memory=pl.Mem.Right,
                attrs={"pipeline_membership": "0:0"},
            )
            bm1 = pl.tile.load(b, [0, 192], [128, 192], target_memory=pl.Mem.Mat)
            right1 = pl.tile.move(
                bm1,
                target_memory=pl.Mem.Right,
                attrs={"pipeline_membership": "0:1"},
            )
            c0 = pl.tile.matmul(left, right0)
            out0 = pl.tile.store(c0, [0, 0], out0)
            c1 = pl.tile.matmul(left, right1)
            out1 = pl.tile.store(c1, [0, 0], out1)
            return out1

    after = _reuse(_with_pipeline_origins(MatmulPair, {"0:0": origins, "0:1": origins}))
    warnings = _warnings(capfd.readouterr().err)
    assert len(warnings) == 1
    assert "Right reuse plan exceeds capacity in 'kernel' (98304 B > 65536 B)" in warnings[0]
    assert "pipeline(stage=2)" in warnings[0]
    assert source.to_string() in warnings[0]
    with pytest.raises(ValueError, match="Right buffer usage"):
        passes.allocate_memory_addr()(after)


@pytest.mark.parametrize(
    "origin",
    [
        "",
        "invalid pipeline origin",
        True,
        7,
        '0 4 11 5 -7 -1 "bad.py"\n',
        '0 4 11 5 20 1 ""\n',
        '0 4 11 5 10 1 "bad.py"\n',
    ],
    ids=["missing", "malformed", "bool", "int", "invalid-end", "empty-filename", "reversed-span"],
)
def test_missing_origin_keeps_generic_warning(origin: str | bool | int, capfd):
    """Old or incomplete IR must keep its existing warning rather than crash."""
    _reuse(_four_live_inputs(origin, origin))
    warnings = _warnings(capfd.readouterr().err)

    assert len(warnings) == 1
    assert "fell back to the legacy packing" in warnings[0]
    assert "pipeline(stage=" not in warnings[0]


def test_origin_metadata_roundtrips_without_changing_allocations(capfd):
    """Diagnostic attrs survive printing but do not change aliases or allocation sizes."""
    first = ir.Span('kernels/"quoted"\\first.py', 11, 5, 20, 1)
    second = ir.Span("kernels/second.py", 23, 9, 35, 1)
    program = _four_live_inputs(_origin(0, 4, first), _origin(1, 2, second))
    roundtripped = pl.parse_program(str(program))
    ir.assert_structural_equal(program, roundtripped)

    with_origins = _reuse(roundtripped)
    warnings = _warnings(capfd.readouterr().err)
    assert len(warnings) == 1
    assert first.to_string() in warnings[0]
    assert second.to_string() in warnings[0]

    without_origins = _reuse(_four_live_inputs("", ""))
    capfd.readouterr()
    ir.assert_structural_equal(without_call_memrefs(with_origins), without_call_memrefs(without_origins))
    assert "pipeline_origins" not in str(with_origins)
    assert "pipeline_membership" not in str(with_origins)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
