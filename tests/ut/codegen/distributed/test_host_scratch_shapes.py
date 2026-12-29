# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""HOST scratch uses the current invocation and control-flow scope."""

from unittest.mock import MagicMock

import pypto.language as pl
import pytest
from pypto import ir
from pypto.backend import BackendType


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910, BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("dynamic_scratch", [True, False])
def test_host_scratch_uses_current_shape(tmp_path, ascend_backend, dynamic_scratch):
    # A tensor extent can share the spelling of the worker count without sharing its value.
    rows = pl.dynamic("world_size")
    extent = rows if dynamic_scratch else 3

    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(self, x: pl.Tensor[[rows, 4], pl.FP32], scratch: pl.Tensor[[extent, 4], pl.FP32]):
            pass

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, x: pl.Tensor[[rows, 4], pl.FP32]):
            scratch = pl.create_tensor([extent, 4], dtype=pl.FP32)
            self.chip(x, scratch, worker=0)

    def compile_program():
        return ir.compile(
            Program,
            output_dir=str(tmp_path),
            backend_type=ascend_backend,
            distributed_config=ir.DistributedConfig(device_ids=[0, 1]),
            dump_passes=False,
            skip_ptoas=True,
        )

    code = (compile_program().output_dir / "orchestration" / "host_orch.py").read_text()
    assert "_intermediate_specs" not in code
    interface = pytest.importorskip("simpler.task_interface")
    namespace = {}
    exec(code, namespace)
    namespace["TaskArgs"] = MagicMock
    for rows_now in (2, 7):
        orch = MagicMock()
        args = MagicMock()
        args.tensor.return_value.shapes = (rows_now, 4)
        namespace["host"](
            orch, args, None, tensors={}, callables={"chip": 1}, sub_ids={}, _keep=[], world_size=2
        )
        args.tensor.assert_called_once_with(0)
        shape = (rows_now if dynamic_scratch else 3, 4)
        orch.alloc.assert_called_once_with(shape, interface.DataType.FLOAT32)
        orch.alloc.return_value.tensor.assert_called_once_with(shape, interface.DataType.FLOAT32)
        child = orch.submit_next_level.call_args.args[1]
        assert child.add_tensor.call_args.args[0] is orch.alloc.return_value.tensor.return_value


def test_loop_carried_scratch_survives_the_iteration():
    pytest.importorskip("simpler.task_interface")
    from pypto import codegen, passes  # noqa: PLC0415

    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(self, x: pl.Tensor[[4], pl.FP32]):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, x: pl.Tensor[[4], pl.FP32], n: pl.Scalar[pl.INT32]):
            current = x
            for i in pl.range(n):
                self.chip(current, worker=0)
                current = pl.create_tensor([4], dtype=pl.FP32)
            self.chip(current, worker=0)

    namespace = {}
    source = codegen.DistributedCodegen().generate(passes.convert_to_ssa()(Program))
    # CHIP input snapshots have their own scope. The loop allocation must outlive it.
    assert source.index("with orch.scope():") < source.index("orch.alloc(")
    assert source.count("with orch.scope():") == 2
    exec(source, namespace)
    namespace["TaskArgs"] = MagicMock
    orch, args = MagicMock(), MagicMock()
    buffers = [MagicMock(), MagicMock()]
    orch.alloc.side_effect = buffers
    args.scalar.return_value = 2
    namespace["host"](orch, args, None, tensors={}, callables={"chip": 1}, sub_ids={}, _keep=[], world_size=1)
    dispatched = [c.args[1].add_tensor.call_args.args[0] for c in orch.submit_next_level.call_args_list]
    assert dispatched == [args.tensor.return_value, *(b.tensor.return_value for b in buffers)]


def test_conditional_scratch_uses_a_real_simpler_scope():
    interface = pytest.importorskip("simpler.task_interface")
    from pypto import codegen, passes  # noqa: PLC0415
    from simpler.worker import Worker, WorkerSpec  # noqa: PLC0415

    @pl.program
    class Program:
        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, n: pl.Scalar[pl.INT32]):
            for i in pl.range(n):
                if i > 0:
                    _tmp = pl.create_tensor([4], dtype=pl.FP32)

    namespace = {}
    source = codegen.DistributedCodegen().generate(passes.convert_to_ssa()(Program))
    exec(source, namespace)
    seen = []

    def root(orch, args, config):
        tracked = MagicMock(wraps=orch)
        tracked.scope.side_effect = orch.scope
        tracked.alloc.side_effect = orch.alloc
        namespace["host"](tracked, args, config, tensors={}, callables={}, sub_ids={}, _keep=[], world_size=1)
        seen.append((tracked.scope.call_count, tracked.alloc.call_count))

    with Worker(
        WorkerSpec(3), platform="a2a3sim", runtime="tensormap_and_ringbuffer", transport="mailbox"
    ) as worker:
        handle = worker.register(root, kind="orch")
        worker.init()
        for count in (0, 1, 4):
            args = interface.TaskArgs()
            args.add_scalar(count)
            worker.run(handle, args)
    assert seen == [(0, 0), (1, 0), (4, 3)]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
