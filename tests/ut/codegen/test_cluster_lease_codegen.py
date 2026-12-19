# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Orchestration codegen and validation for task cluster pins and local memory leases."""

import re

import pypto.language as pl
import pytest
from pypto import Error, ir
from pypto.backend import BackendType
from pypto.backend.driver import PartialCodegenError
from pypto.ir.op import system_ops
from pypto.pypto_core import DataType, backend, passes


def _aic_pair_program(space_mask=5, emit_placement=True):
    @pl.program
    class ClusterL1Pair:
        @pl.function(type=pl.FunctionType.AIC)
        def produce(
            self,
            lhs_in: pl.Tensor[[16, 32], pl.FP16],
            rhs_in: pl.Tensor[[32, 16], pl.FP16],
            out: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            lhs = pl.move(
                pl.load(lhs_in, [0, 0], [16, 32], target_memory=pl.Mem.Mat), target_memory=pl.Mem.Left
            )
            rhs = pl.move(
                pl.load(rhs_in, [0, 0], [32, 16], target_memory=pl.Mem.Mat), target_memory=pl.Mem.Right
            )
            return pl.store(pl.matmul(lhs, rhs), [0, 0], out)

        @pl.function(type=pl.FunctionType.AIC)
        def consume(
            self,
            lhs_in: pl.Tensor[[16, 32], pl.FP16],
            rhs_in: pl.Tensor[[32, 16], pl.FP16],
            out: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            lhs = pl.move(
                pl.load(lhs_in, [0, 0], [16, 32], target_memory=pl.Mem.Mat), target_memory=pl.Mem.Left
            )
            rhs = pl.move(
                pl.load(rhs_in, [0, 0], [32, 16], target_memory=pl.Mem.Mat), target_memory=pl.Mem.Right
            )
            return pl.store(pl.matmul(lhs, rhs), [0, 0], out)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            lhs_in: pl.Tensor[[16, 32], pl.FP16],
            rhs_in: pl.Tensor[[32, 16], pl.FP16],
            out: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            with pl.manual_scope():
                out, producer = pl.submit(self.produce, lhs_in, rhs_in, out)
                if emit_placement:
                    pl.system.set_task_cluster_pin(producer, 4)
                out, consumer = pl.submit(self.consume, lhs_in, rhs_in, out, deps=[producer])
                if emit_placement:
                    pl.system.set_task_cluster_pin(consumer, 4)
                    pl.system.set_task_cluster_lease(consumer, producer, space_mask)
            return out

    return ClusterL1Pair


@pl.program
class ClusterUBPair:
    @pl.function(type=pl.FunctionType.AIV)
    def produce(
        self, x: pl.Tensor[[16, 32], pl.FP16], out: pl.InOut[pl.Tensor[[16, 32], pl.FP16]]
    ) -> pl.Tensor[[16, 32], pl.FP16]:
        tile = pl.load(x, [0, 0], [16, 32], target_memory=pl.Mem.Vec)
        return pl.store(tile, [0, 0], out)

    @pl.function(type=pl.FunctionType.AIV)
    def consume(
        self, x: pl.Tensor[[16, 32], pl.FP16], out: pl.InOut[pl.Tensor[[16, 32], pl.FP16]]
    ) -> pl.Tensor[[16, 32], pl.FP16]:
        tile = pl.load(x, [0, 0], [16, 32], target_memory=pl.Mem.Vec)
        return pl.store(tile, [0, 0], out)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, x: pl.Tensor[[16, 32], pl.FP16], out: pl.InOut[pl.Tensor[[16, 32], pl.FP16]]
    ) -> pl.Tensor[[16, 32], pl.FP16]:
        with pl.manual_scope():
            out, producer = pl.submit(self.produce, x, out)
            pl.system.set_task_cluster_pin(producer, 4)
            out, consumer = pl.submit(self.consume, x, out, deps=[producer])
            pl.system.set_task_cluster_pin(consumer, 4)
            pl.system.set_task_cluster_lease(consumer, producer, 2)
        return out


def _compile(
    program,
    output,
    runtime=passes.RuntimeKind.HOST_BUILD_GRAPH,
    backend_type=BackendType.Ascend950,
):
    backend.reset_for_testing()
    with passes.PassContext([], runtime=runtime, memory_planner=passes.MemoryPlanner.PYPTO):
        ir.compile(program, output_dir=str(output), backend_type=backend_type, skip_ptoas=True)


@pytest.mark.parametrize(
    ("program", "mask"),
    [(_aic_pair_program(), 5), (ClusterUBPair, 2)],
)
def test_cluster_lease_preserves_submit_dependencies_and_emits_placement(tmp_path, program, mask):
    _compile(program, tmp_path)
    orch = (tmp_path / "orchestration/main.cpp").read_text()
    producer = "static_cast<int64_t>(TaskId::to_uint64(producer))"
    consumer = "static_cast<int64_t>(TaskId::to_uint64(consumer))"
    assert f"rt_set_task_cluster_lease({consumer}, {producer}, {mask});" in orch
    assert "set_dependencies(" in orch
    assert orch.index("consumer = ") < orch.index("rt_set_task_cluster_lease")
    assert f"rt_set_task_cluster_pin({producer}, 4);" in orch
    assert f"rt_set_task_cluster_pin({consumer}, 4);" in orch
    if mask == 5:
        baseline = tmp_path / "baseline"
        _compile(_aic_pair_program(emit_placement=False), baseline)
        original = (baseline / "orchestration/main.cpp").read_text()
        added_by_placement = re.compile(
            r"^\s*(?:TaskId consumer = task_1_outs\.task_id\(\)|rt_set_task_cluster_(?:pin|lease)\(.*\));\s*$"
        )
        stripped = [line for line in orch.splitlines() if not added_by_placement.match(line)]
        assert stripped == original.splitlines()
        assert "params_t1_deps[params_t1_deps_count++] = producer;" in orch


def test_cluster_placement_rejects_unsupported_backend_and_runtime(tmp_path):
    a5_spec = backend.get_ascend_target_spec(backend.get_backend_instance(BackendType.Ascend950))
    a2a3_spec = backend.get_ascend_target_spec(backend.get_backend_instance(BackendType.Ascend910))
    assert a5_spec is not None and a5_spec.supports_task_cluster_placement
    assert a2a3_spec is not None and not a2a3_spec.supports_task_cluster_placement

    backend.reset_for_testing()
    with pytest.raises(Error, match="BackendCapabilitiesValid"):
        with passes.PassContext([], passes.VerificationLevel.BASIC):
            ir.compile(
                _aic_pair_program(),
                output_dir=str(tmp_path / "a2a3"),
                backend_type=BackendType.Ascend910,
                skip_ptoas=True,
            )

    with pytest.raises(PartialCodegenError, match="host_build_graph"):
        _compile(
            _aic_pair_program(),
            tmp_path / "ringbuffer",
            runtime=passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER,
        )


def test_cluster_placement_rejects_recorded_graph_subtask_ids(tmp_path):
    @pl.program
    class RecordedGraphPlacement:
        @pl.function(type=pl.FunctionType.AIV)
        def leaf(
            self, x: pl.Tensor[[16, 32], pl.FP16], out: pl.InOut[pl.Tensor[[16, 32], pl.FP16]]
        ) -> pl.Tensor[[16, 32], pl.FP16]:
            tile = pl.load(x, [0, 0], [16, 32], target_memory=pl.Mem.Vec)
            return pl.store(tile, [0, 0], out)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self, x: pl.Tensor[[16, 32], pl.FP16], out: pl.InOut[pl.Tensor[[16, 32], pl.FP16]]
        ) -> pl.Tensor[[16, 32], pl.FP16]:
            with pl.graph("sub"):
                with pl.manual_scope():
                    out, tid = pl.submit(self.leaf, x, out)
                    pl.system.set_task_cluster_pin(tid, 0)
            return out

    with pytest.raises(PartialCodegenError, match="outer HBG TaskIds"):
        _compile(RecordedGraphPlacement, tmp_path)


@pytest.mark.parametrize("assign_lease", [False, True])
def test_cluster_placement_rejects_assignment(tmp_path, assign_lease):
    @pl.program
    class AssignedPlacement:
        @pl.function(type=pl.FunctionType.AIV)
        def leaf(
            self, x: pl.Tensor[[16, 32], pl.FP16], out: pl.InOut[pl.Tensor[[16, 32], pl.FP16]]
        ) -> pl.Tensor[[16, 32], pl.FP16]:
            tile = pl.load(x, [0, 0], [16, 32], target_memory=pl.Mem.Vec)
            return pl.store(tile, [0, 0], out)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self, x: pl.Tensor[[16, 32], pl.FP16], out: pl.InOut[pl.Tensor[[16, 32], pl.FP16]]
        ) -> pl.Tensor[[16, 32], pl.FP16]:
            with pl.manual_scope():
                out, producer = pl.submit(self.leaf, x, out)
                if assign_lease:
                    out, consumer = pl.submit(self.leaf, x, out, deps=[producer])
                    _ = pl.system.set_task_cluster_lease(consumer, producer, 2)
                else:
                    _ = pl.system.set_task_cluster_pin(producer, 0)
            return out

    with pytest.raises(PartialCodegenError, match="cannot be assigned"):
        _compile(AssignedPlacement, tmp_path)


@pytest.mark.parametrize("use_lease", [False, True])
def test_cluster_placement_rejects_parallel_task_id_carry(tmp_path, use_lease):
    @pl.program
    class ParallelCarryPlacement:
        @pl.function(type=pl.FunctionType.AIV)
        def leaf(
            self, x: pl.Tensor[[16, 32], pl.FP16], out: pl.InOut[pl.Tensor[[16, 32], pl.FP16]]
        ) -> pl.Tensor[[16, 32], pl.FP16]:
            tile = pl.load(x, [0, 0], [16, 32], target_memory=pl.Mem.Vec)
            return pl.store(tile, [0, 0], out)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self, x: pl.Tensor[[16, 32], pl.FP16], out: pl.InOut[pl.Tensor[[16, 32], pl.FP16]]
        ) -> pl.Tensor[[16, 32], pl.FP16]:
            with pl.manual_scope():
                out, tid = pl.submit(self.leaf, x, out)
                for _i in pl.parallel(2):
                    out, tid = pl.submit(self.leaf, x, out)
                if use_lease:
                    out, consumer = pl.submit(self.leaf, x, out, deps=[tid])
                    pl.system.set_task_cluster_lease(consumer, tid, 2)
                else:
                    pl.system.set_task_cluster_pin(tid, 0)
            return out

    with pytest.raises(PartialCodegenError, match="parallel loop-carried multi-task binding"):
        _compile(ParallelCarryPlacement, tmp_path)


def test_cluster_placement_rejects_closed_scope_task_id(tmp_path):
    @pl.program
    class ClosedScopePlacement:
        @pl.function(type=pl.FunctionType.AIV)
        def leaf(
            self, x: pl.Tensor[[16, 32], pl.FP16], out: pl.InOut[pl.Tensor[[16, 32], pl.FP16]]
        ) -> pl.Tensor[[16, 32], pl.FP16]:
            tile = pl.load(x, [0, 0], [16, 32], target_memory=pl.Mem.Vec)
            return pl.store(tile, [0, 0], out)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self, x: pl.Tensor[[16, 32], pl.FP16], out: pl.InOut[pl.Tensor[[16, 32], pl.FP16]]
        ) -> pl.Tensor[[16, 32], pl.FP16]:
            with pl.manual_scope():
                out, tid = pl.submit(self.leaf, x, out)
            pl.system.set_task_cluster_pin(tid, 0)
            return out

    with pytest.raises(PartialCodegenError, match="after the scope that produced it has closed"):
        _compile(ClosedScopePlacement, tmp_path)


def test_cluster_placement_accepts_sequential_loop_carry(tmp_path):
    @pl.program
    class SequentialCarryPlacement:
        @pl.function(type=pl.FunctionType.AIV)
        def leaf(
            self, x: pl.Tensor[[16, 32], pl.FP16], out: pl.InOut[pl.Tensor[[16, 32], pl.FP16]]
        ) -> pl.Tensor[[16, 32], pl.FP16]:
            tile = pl.load(x, [0, 0], [16, 32], target_memory=pl.Mem.Vec)
            return pl.store(tile, [0, 0], out)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self, x: pl.Tensor[[16, 32], pl.FP16], out: pl.InOut[pl.Tensor[[16, 32], pl.FP16]]
        ) -> pl.Tensor[[16, 32], pl.FP16]:
            with pl.manual_scope():
                out, prev = pl.submit(self.leaf, x, out)
                pl.system.set_task_cluster_pin(prev, 2)
                for _i in pl.range(2):
                    out, cur = pl.submit(self.leaf, x, out, deps=[prev])
                    pl.system.set_task_cluster_pin(cur, 2)
                    pl.system.set_task_cluster_lease(cur, prev, 2)
                    prev = cur
            return out

    _compile(SequentialCarryPlacement, tmp_path)
    orch = (tmp_path / "orchestration/main.cpp").read_text()
    assert "rt_set_task_cluster_pin(" in orch
    assert "rt_set_task_cluster_lease(" in orch


def test_cluster_placement_ir_validation():
    tid0 = ir.Var("tid0", ir.ScalarType(DataType.TASK_ID), ir.Span.unknown())
    tid1 = ir.Var("tid1", ir.ScalarType(DataType.TASK_ID), ir.Span.unknown())
    non_tid = ir.Var("x", ir.ScalarType(DataType.INT32), ir.Span.unknown())

    with pytest.raises(TypeError, match="compile-time integer"):
        system_ops.set_task_cluster_pin(tid0, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="uint16_t"):
        system_ops.set_task_cluster_pin(tid0, -1)
    with pytest.raises(ValueError, match="uint16_t"):
        system_ops.set_task_cluster_pin(tid0, 65536)
    with pytest.raises(ValueError, match="Scalar\\[TASK_ID\\]"):
        system_ops.set_task_cluster_pin(non_tid, 0)
    with pytest.raises(ValueError, match="valid dispatched TaskId"):
        system_ops.set_task_cluster_pin(system_ops.task_invalid(), 0)

    with pytest.raises(ValueError, match="distinct tasks"):
        system_ops.set_task_cluster_lease(tid0, tid0, 1)
    for bad_mask in (0, 4, 8, -1):
        with pytest.raises(ValueError, match="space_mask"):
            system_ops.set_task_cluster_lease(tid1, tid0, bad_mask)


def test_cluster_placement_python_printer_roundtrip():
    prog = _aic_pair_program()
    printed = ir.python_print(prog)
    assert "pl.system.set_task_cluster_pin(" in printed
    assert "pl.system.set_task_cluster_lease(" in printed
    reparsed = pl.parse_program(printed)
    ir.assert_structural_equal(prog, reparsed)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
