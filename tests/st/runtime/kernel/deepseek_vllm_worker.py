# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Device validation worker: reject compilation and expose graph counters."""

import os
from pathlib import Path
from unittest.mock import patch

import pypto.torch
import torch.distributed as dist
from pypto.jit.decorator import JITFunction
from pypto.runtime import ChipWorker
from pypto.runtime.kernel.context import KernelState
from pypto.runtime.kernel_compiler import KernelCompiler
from vllm_ascend.compilation.acl_graph import ACLGraphWrapper

from examples.models.deepseek_v4_flash.runner import Runner
from examples.models.deepseek_v4_flash.vllm_ascend_worker import DeepSeekPyPTOAscendWorker


def prebuilt_only(*args, **kwargs):
    raise RuntimeError("DeepSeek device validation requires CPU-prepared KERNEL binaries")


class ValidationWorker(DeepSeekPyPTOAscendWorker):
    """Observe actual graph reuse in every vLLM worker process."""

    def init_device(self) -> None:
        # Exercise the real executor bootstrap with HCCL group creation disabled,
        # including temporary groups that would disappear before result collection.
        def reject_hccl(*args, **kwargs):
            raise AssertionError("PyPTO DeepSeek attempted to create an HCCL process group")

        plugins = dist.Backend._plugins
        if "HCCL" in plugins:
            plugins["HCCL"] = plugins["HCCL"]._replace(creator_fn=reject_hccl)
        super().init_device()

    def load_model(self) -> None:
        ChipWorker.init = prebuilt_only
        JITFunction._compile = prebuilt_only
        KernelCompiler.compile_incore = prebuilt_only
        KernelCompiler.compile_orchestration = prebuilt_only
        heap_bytes = self.vllm_config.additional_config.get("validation_heap_bytes")
        if heap_bytes is None:
            super().load_model()
        else:
            # The executor only propagates EngineDeadError to the client. Keep
            # this negative test's native bind diagnostic with its worker PID.
            log_dir = Path(self.vllm_config.additional_config["validation_log_dir"])
            with (log_dir / f"worker-{os.getpid()}.log").open("w") as log:
                os.dup2(log.fileno(), 2)
            initialize = pypto.torch.init

            def constrained_init(**kwargs):
                kwargs["ring_heap"] = heap_bytes
                return initialize(**kwargs)

            with patch.object(pypto.torch, "init", constrained_init):
                super().load_model()
        self._forward_steps = 0

    def _forward(self, runner: Runner, tokens: list[int]) -> int:
        token = super()._forward(runner, tokens)
        self._forward_steps += 1
        return token

    def validate_peer_errors(self, prompt: list[int]) -> int:
        """Exercise the production broadcast and first-capture paths on every worker."""
        runner = self._runner
        assert runner is not None and self._capture and runner.position > 0
        position = runner.position
        if self.rank == 0:
            with runner.npu.stream(runner.stream):
                runner.buffers["decode"]["logits"][0].fill_(float("nan"))
        try:
            runner.finish_step(1)
        except RuntimeError as exc:
            if "nonfinite logits" not in str(exc):
                raise
        else:
            raise AssertionError("A rank accepted the nonfinite logits")
        assert runner.position == position

        runner.npu.synchronize()
        self._reset_acl_graphs()
        runner.reset()
        capture = ACLGraphWrapper.__call__
        message = "injected ACL graph capture failure on rank 1"

        def fail_one_capture(wrapper):
            result = capture(wrapper)
            if self.rank == 1:
                raise RuntimeError(message)
            return result

        with patch.object(ACLGraphWrapper, "__call__", fail_one_capture):
            try:
                self._forward(runner, prompt)
            except RuntimeError as exc:
                if message not in str(exc):
                    raise
            else:
                raise AssertionError("A rank replayed after a peer capture failure")
        assert self._runner is None and not self._acl_graphs
        assert runner.state is not None and runner.state.state is KernelState.CLOSED
        return self.rank

    def validate_shutdown_sync_error(self) -> int:
        runner = self._runner
        assert runner is not None and runner.state is not None
        synchronize = runner.npu.synchronize
        fault = RuntimeError("injected DeepSeek shutdown synchronization error")
        first = True

        def synchronize_once_failed(*args, **kwargs):
            nonlocal first
            if first:
                first = False
                raise fault
            return synchronize(*args, **kwargs)

        with patch.object(runner.npu, "synchronize", synchronize_once_failed):
            try:
                self.shutdown()
            except RuntimeError as exc:
                if exc is not fault:
                    raise
            else:
                raise AssertionError("Worker did not report the injected shutdown error")
        assert self._runner is None and not self._acl_graphs
        assert runner.state.state is KernelState.CLOSED
        self.shutdown()
        return self.rank

    def validation_result(self) -> dict[str, int | str]:
        assert self._runner is not None
        assert self._runner.gloo_group is dist.group.WORLD
        backend = dist.get_backend()
        assert backend == "gloo"
        assert all(len(w.peer_bases) == 8 for w in self._runner.windows)
        graphs = [
            entry.aclgraph
            for wrapper in self._acl_graphs.values()
            for entry in wrapper.concrete_aclgraph_entries.values()
        ]
        assert len(graphs) == len(self._acl_graphs) and all(graph is not None for graph in graphs)
        return {
            "world_backend": backend,
            "rank": self.rank,
            "pid": os.getpid(),
            "forward_steps": self._forward_steps,
            "captured_graphs": len(graphs),
            "graph_replays": self._graph_replays,
        }
