# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Hand-written L3 over a PyPTO L2-only program.

This ST covers the pattern where PyPTO is used only as an L2 (CHIP) compiler
and the user describes the entire L3 layer directly against the simpler
runtime API — no HOST-level DSL, no generated ``host_orch.py`` /
``sub_workers/*.py``.

The test exercises the public boundary that PyPTO's own
``DistributedCompiledProgram`` relies on:

  * :func:`_compile_and_assemble` to obtain a ``ChipCallable`` from an L2 build
  * An L3 ``simpler.Worker`` with manual ``register``/``init``/``run``
  * ``TaskArgs`` + ``make_tensor_arg`` + ``TensorArgType`` for argument marshalling
  * A Python SubWorker that captures a reference tensor and the path to a
    shared flag. It checks ``f = a + b`` and signals completion to the parent.
"""

import sys

import pypto.language as pl
import pytest
import torch
from pypto import ir
from pypto.runtime.device_runner import _compile_and_assemble
from pypto.runtime.distributed_runner import _tensor_from_continuous


@pl.program
class L2OnlyAddProgram:
    """L2 only: ``tile_add`` + ``chip_orch``. No HOST-level functions.

    ``ir.compile()`` returns a :class:`CompiledProgram` (not a
    :class:`DistributedCompiledProgram`) for this shape, and the chip
    artefacts land directly under ``output_dir/`` rather than under
    ``output_dir/next_levels/<name>/``.
    """

    @pl.function(type=pl.FunctionType.InCore)
    def tile_add(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        b: pl.Tensor[[128, 128], pl.FP32],
        f: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        tile_a = pl.load(a, [0, 0], [128, 128])
        tile_b = pl.load(b, [0, 0], [128, 128])
        tile_f = pl.add(tile_a, tile_b)
        return pl.store(tile_f, [0, 0], f)

    @pl.function(type=pl.FunctionType.Orchestration)
    def chip_orch(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        b: pl.Tensor[[128, 128], pl.FP32],
        f: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        pl.system.set_outer_calendar_hash(0)
        # NOTE: must bind the call to a local; `return self.tile_add(...)` is
        # silently dropped by OrchestrationCodegen::VisitStmt_(ReturnStmtPtr)
        # (no-op), producing an empty chip orch that traps in AICPU sync
        # (RuntimeError 507018). Matches the test_l3_distributed.py shape.
        out_f = self.tile_add(a, b, f)
        return out_f


class TestL3Manual:
    """Drive an L2 PyPTO build from a hand-written L3 using simpler directly."""

    def test_manual_l3(self, test_config, device_ids, tmp_path, request):
        # Conftest's session fixture inserts ``simpler`` into ``sys.path``.
        # Runtime imports stay below the compile-only exit because Simpler is
        # neither configured nor required under --codegen-only.
        if not device_ids:
            pytest.skip("manual L3 test needs at least one device")

        # 1) Compile L2 only. The result is a CompiledProgram; ``output_dir``
        # itself is the chip's work dir (contains kernel_config.py, kernels/,
        # orchestration/).
        out_dir = tmp_path / "l2_build"
        ir.compile(
            L2OnlyAddProgram,
            output_dir=str(out_dir),
            platform=test_config.platform,
        )
        if test_config.codegen_only:
            pytest.skip("--codegen-only disables distributed runtime execution")

        from simpler import Worker, WorkerSpec  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
        from simpler.task_interface import (  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
            CallConfig,
            TaskArgs,
            TensorArgType,
        )
        from simpler_setup.torch_interop import (  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
            make_tensor_arg,
        )

        # 2) Assemble the ChipCallable ourselves — the same call
        # ``_execute_distributed`` makes per next_levels/<name>/, but pointed at
        # the L2 root because no HOST-level outlining happened.
        chip_callable, runtime_name, _ = _compile_and_assemble(out_dir, platform=test_config.platform)

        # 3) Allocate shared host buffers before startup for the TaskArgs below.
        a = torch.full((128, 128), 2.0, dtype=torch.float32).share_memory_()
        b = torch.full((128, 128), 3.0, dtype=torch.float32).share_memory_()
        f = torch.zeros((128, 128), dtype=torch.float32).share_memory_()

        # Simpler serializes callbacks even when registered before init().
        # Captured tensors are copied, so reopen the same flag in both processes.
        flag_path = tmp_path / "verify.flag"

        def open_flag() -> torch.Tensor:
            return torch.from_file(str(flag_path), shared=True, size=1, dtype=torch.int32)

        done_flag = open_flag().zero_()
        request.addfinalizer(flag_path.unlink)
        expected = torch.full((128, 128), 5.0, dtype=torch.float32)

        def verify(args) -> None:
            f_view = _tensor_from_continuous(args[0])
            if not torch.allclose(f_view, expected, rtol=1e-5, atol=1e-5):
                raise AssertionError(
                    f"manual SubWorker verify failed: max diff = {(f_view - expected).abs().max().item()}"
                )
            open_flag().fill_(1)

        # 4) Register both programs before init() publishes them to the children.
        w = Worker(
            WorkerSpec(3, children=[WorkerSpec(2, device_id=device_ids[0]), WorkerSpec(kind="sub")]),
            transport="mailbox",
            platform=test_config.platform,
            runtime=runtime_name,
        )
        chip_cid = w.register(chip_callable)
        verify_cid = w.register(verify, kind="sub")
        w.init()

        # 5) Simpler selects the AICPU thread count for the chip dispatch.
        call_config = CallConfig()

        # 6) Hand-written L3 orchestrator. ``submit_next_level`` queues chip
        # work; ``submit_sub`` queues the Python SubWorker. Both calls are
        # non-blocking; the implicit scope around ``orch_fn`` waits at return.
        # ``worker=`` names the exact chip: simpler #1436 removed the
        # unconstrained mode, so a NEXT_LEVEL submit must target a chip itself.
        # This program has one chip, so that is chip 0.
        def orch_fn(orch, _unused_args, _unused_cfg) -> None:
            del _unused_args, _unused_cfg  # required by simpler's orch_fn signature
            chip_ta = TaskArgs()
            chip_ta.add_tensor(make_tensor_arg(w, a), TensorArgType.INPUT)
            chip_ta.add_tensor(make_tensor_arg(w, b), TensorArgType.INPUT)
            chip_ta.add_tensor(make_tensor_arg(w, f), TensorArgType.OUTPUT_EXISTING)
            orch.submit_next_level(chip_cid, chip_ta, call_config, worker=0)

            verify_ta = TaskArgs()
            verify_ta.add_tensor(make_tensor_arg(w, f), TensorArgType.INPUT)
            orch.submit_sub(verify_cid, verify_ta)

        try:
            w.run(w.register(orch_fn, kind="orch"))
        finally:
            w.close()

        # 7) Check device write and SubWorker side-effect.
        torch.testing.assert_close(f, expected, rtol=1e-5, atol=1e-5)
        assert done_flag.item() == 1, "verify SubWorker did not set the shared flag"


if __name__ == "__main__":
    pytest.main([__file__, "-v", *sys.argv[1:]])
