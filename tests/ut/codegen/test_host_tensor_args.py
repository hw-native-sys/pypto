# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""HBG control tensor transfer selection and rejection of mixed storage roles."""

import sys
from types import ModuleType, SimpleNamespace

import pypto.language as pl
import pytest
from pypto.backend._host_tensor_args import host_tensor_indices
from pypto.backend.pto_backend import _generate_config_file
from pypto.ir import DistributedConfig
from pypto.ir.compile import compile as ir_compile
from pypto.pypto_core import ir, passes
from pypto.runtime import ExecutionMode


@pl.program
class HostControl:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        data: pl.Tensor[[8], pl.FP32],
        n: pl.Scalar[pl.INT32],
        control: pl.InOut[pl.Tensor[[2], pl.INT32]],
    ):
        value = pl.tensor.read(control, [0])
        pl.tensor.write(control, [1], value + n)


@pl.program
class MixedControl:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, data: pl.Tensor[[8], pl.INT32]):
        pass

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, control: pl.Tensor[[8], pl.INT32]):
        pl.tensor.read(control, [0])
        self.kernel(control)


@pl.program
class SlicedControl:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, control: pl.Tensor[[8], pl.INT32]):
        view = pl.slice(control, [2], [2])
        pl.tensor.read(view, [0])


def _main(program: ir.Program) -> ir.Function:
    func = program.get_function("main")
    assert func is not None
    return func


def test_host_reads_and_writes_use_tensor_pool_indices():
    assert host_tensor_indices(_main(HostControl)) == [1]


def test_hbg_manifest_retains_host_control_transfers():
    config = _generate_config_file(
        "main",
        [],
        runtime=passes.RuntimeKind.HOST_BUILD_GRAPH,
        host_tensor_indices=host_tensor_indices(_main(HostControl)),
    )
    namespace: dict[str, object] = {"__file__": "kernel_config.py"}
    exec(config, namespace)
    runtime_config = namespace["RUNTIME_CONFIG"]
    assert isinstance(runtime_config, dict)
    assert runtime_config["host_tensor_indices"] == [1]


def test_mixed_host_and_device_control_is_rejected():
    with pytest.raises(ValueError, match="separate tensor arguments"):
        host_tensor_indices(_main(MixedControl))


def test_host_access_through_slice_selects_source_parameter():
    assert host_tensor_indices(_main(SlicedControl)) == [0]


def test_host_access_through_reassigned_write_selects_source_parameter():
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            data: pl.Tensor[[8], pl.FP32],
            flag: pl.Scalar[pl.INT32],
            control: pl.Out[pl.Tensor[[2], pl.INT32]],
        ) -> pl.Tensor[[2], pl.INT32]:
            control = pl.write(control, [0], flag)
            if flag > 0:
                control = pl.write(control, [1], flag)
            return control

    assert host_tensor_indices(_main(passes.convert_to_ssa()(Program))) == [1]


def test_device_use_of_reassigned_host_write_is_rejected():
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(self, data: pl.Tensor[[2], pl.INT32]):
            pass

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, control: pl.InOut[pl.Tensor[[2], pl.INT32]], flag: pl.Scalar[pl.INT32]):
            control = pl.write(control, [0], flag)
            self.kernel(control)

    with pytest.raises(ValueError, match="separate tensor arguments"):
        host_tensor_indices(_main(passes.convert_to_ssa()(Program)))


def test_l2_raw_pto_skips_manifest_transfer_validation(tmp_path):
    # The diagnostic path emits no manifest. The mixed-storage check belongs
    # to transfer selection and must not prevent inspecting the generated PTO.
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        ir_compile(MixedControl, output_dir=str(tmp_path), execution_mode=ExecutionMode.SIM, skip_ptoas=True)
    assert list((tmp_path / "kernels").rglob("*.pto"))
    assert not (tmp_path / "kernel_config.py").exists()


def test_l3_raw_pto_preserves_chip_control_slots(tmp_path):
    # Even without a CHIP manifest, the HOST code must keep the CPU flag on HOST.
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(self, data: pl.Tensor[[8], pl.INT32]):
            pass

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, data: pl.Tensor[[8], pl.INT32], flag: pl.Tensor[[1], pl.INT32]):
            if pl.read(flag, [0]) != 0:
                self.kernel(data)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, data: pl.Tensor[[8], pl.INT32], flag: pl.Tensor[[1], pl.INT32]):
            self.chip(data, flag, worker=0)

    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        ir_compile(
            Program,
            output_dir=str(tmp_path),
            execution_mode=ExecutionMode.SIM,
            skip_ptoas=True,
            distributed_config=DistributedConfig(device_ids=[0]),
        )
    assert not (tmp_path / "next_levels/chip/kernel_config.py").exists()
    source = (tmp_path / "orchestration/host_orch.py").read_text()
    assert "host control tensor slot 1" in source
    assert source.count("transfer=TensorTransfer.NONE") == 1


def test_compile_emits_host_control_metadata(tmp_path, monkeypatch):
    from pypto.ir.compiled_program import CompiledProgram  # noqa: PLC0415
    from pypto.runtime._artifact_sources import read_kernel_config  # noqa: PLC0415

    # Configuration loading needs only signature enum names, not a native runtime.
    task_interface = ModuleType("simpler.task_interface")
    setattr(task_interface, "ArgDirection", SimpleNamespace(IN=0, OUT=1, INOUT=2, SCALAR=3))
    monkeypatch.setitem(sys.modules, "simpler.task_interface", task_interface)
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        compiled = ir_compile(HostControl, output_dir=str(tmp_path), platform="a2a3sim")
    config = read_kernel_config(tmp_path / "kernel_config.py")
    assert config.RUNTIME_CONFIG["host_tensor_indices"] == [1]
    assert isinstance(compiled, CompiledProgram)
    assert compiled._host_tensor_indices() == [1]


@pl.program
class PredicateControl:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, data: pl.Tensor[[8], pl.INT32]):
        pass

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, data: pl.Tensor[[8], pl.INT32], gate: pl.Tensor[[8], pl.INT32]):
        with pl.manual_scope():
            _ = pl.spmd_submit(self.kernel, data, core_num=1, predicate=(gate[0] > 0))


@pl.program
class MixedPredicateControl:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, data: pl.Tensor[[8], pl.INT32]):
        pass

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, data: pl.Tensor[[8], pl.INT32], gate: pl.Tensor[[8], pl.INT32]):
        pl.tensor.read(gate, [0])
        with pl.manual_scope():
            _ = pl.spmd_submit(self.kernel, data, core_num=1, predicate=(gate[0] > 0))


@pl.program
class InternalPredicateControl:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, data: pl.Tensor[[8], pl.INT32]):
        pass

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, data: pl.Tensor[[8], pl.INT32]):
        gate = pl.create_tensor([8], dtype=pl.INT32)
        with pl.manual_scope():
            _ = pl.spmd_submit(self.kernel, data, core_num=1, predicate=(gate[0] > 0))


@pytest.mark.parametrize("program", [PredicateControl, InternalPredicateControl])
def test_scheduler_predicate_is_not_a_host_read(program):
    assert host_tensor_indices(_main(program)) == []


def test_predicate_and_host_read_of_same_storage_is_rejected():
    with pytest.raises(ValueError, match="separate tensor arguments"):
        host_tensor_indices(_main(MixedPredicateControl))


def test_nested_loop_host_control_alias():
    @pl.program
    class NestedLoopControl:
        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, control: pl.Tensor[[8], pl.INT32]):
            for outer in pl.range(2):
                for inner, (carry,) in pl.range(2, init_values=(control,)):
                    pl.tensor.read(carry, [0])
                    _result = pl.yield_(carry)

    assert host_tensor_indices(_main(NestedLoopControl)) == [0]


@pytest.mark.parametrize("kind", ["if", "while"])
def test_nested_yields_use_the_nearest_control_statement(kind):
    # Different yield arities expose accidental association with the outer
    # callback. Reuse the ordinary host-read/write body and its parameter roles.
    template = _main(HostControl)
    span = template.span
    control = template.params[2]
    result = ir.Var("inner_result", control.type, span)
    statements = list(template.body.stmts) if isinstance(template.body, ir.SeqStmts) else [template.body]
    statements = [stmt for stmt in statements if not isinstance(stmt, ir.ReturnStmt)]
    condition = ir.ConstBool(False, span)
    if kind == "if":
        body = ir.ControlFlowBody([*statements], [control], span, span)
        inner = ir.IfStmt(condition, body, ir.ControlFlowBody([], [control], span, span), [result], span)
        outer = ir.IfStmt(
            condition, ir.ControlFlowBody([inner], [], span, span), ir.ControlFlowBody(span), [], span
        )
    else:
        carry = ir.IterArg("carry", control.type, control, span)
        body = ir.ControlFlowBody([*statements], [carry], span, span)
        inner = ir.WhileStmt(condition, [carry], body, [result], span)
        outer = ir.WhileStmt(condition, [], ir.ControlFlowBody([inner], [], span, span), [], span)
    function = ir.Function(
        "main",
        list(zip(template.params, template.param_directions, strict=True)),
        [],
        outer,
        span,
        type=ir.FunctionType.Orchestration,
    )
    assert host_tensor_indices(function) == [1]
