# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Shared ACL graph lifecycle and greedy request contract for PyPTO vLLM workers."""

import logging
from functools import partial
from typing import Any

from vllm.compilation import monitor
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.sampling_params import SamplingParams
from vllm_ascend.compilation.acl_graph import ACLGraphWrapper
from vllm_ascend.worker.worker import NPUWorker

from examples.distributed.gloo_shmem_utils import collective_graph_capture

logger = logging.getLogger(__name__)


def validate_sampling(params: SamplingParams | None) -> None:
    if params is None:
        raise ValueError("PyPTO worker requires generation sampling parameters")
    allowed = {
        "temperature": 0.0,
        "n": 1,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "repetition_penalty": 1.0,
        "min_tokens": 0,
        "logprobs": None,
        "prompt_logprobs": None,
        "logprob_token_ids": None,
        "structured_outputs": None,
        "logit_bias": None,
        "allowed_token_ids": None,
        "thinking_token_budget": None,
    }
    unsupported = [name for name, value in allowed.items() if getattr(params, name) != value]
    if params.bad_words:
        unsupported.append("bad_words")
    if unsupported:
        raise ValueError(f"PyPTO worker supports greedy generation with default modifiers: {unsupported}")


class PyPTOAscendWorker(NPUWorker):
    """Own the recorded graphs until the runner fences and closes its runtime."""

    _runner: Any
    _acl_graphs: dict[tuple[int, int], ACLGraphWrapper]
    _graph_replays: int

    def _replay_acl_graph(self, runner: Any, key: tuple[int, int], n_tok: int, prefill: bool) -> None:
        with (
            runner.npu.stream(runner.stream),
            set_forward_context(
                None,
                self.vllm_config,
                num_tokens=n_tok,
                cudagraph_runtime_mode=CUDAGraphMode.FULL,
                batch_descriptor=BatchDescriptor(num_tokens=n_tok, num_reqs=1),
            ),
        ):
            if key not in self._acl_graphs:
                try:
                    with collective_graph_capture(runner.gloo_group):
                        wrapper = ACLGraphWrapper(
                            partial(runner.submit_forward, n_tok, prefill),
                            self.vllm_config,
                            runtime_mode=CUDAGraphMode.FULL,
                        )
                        # Shutdown must own even a partly recorded graph.
                        self._acl_graphs[key] = wrapper
                        enabled = monitor.cudagraph_capturing_enabled
                        try:
                            monitor.set_cudagraph_capturing_enabled(True)
                            wrapper()
                        finally:
                            monitor.set_cudagraph_capturing_enabled(enabled)
                except BaseException:
                    try:
                        self.shutdown()
                    except Exception:
                        logger.exception("Cleanup also failed after ACL graph capture failed")
                    raise
            self._acl_graphs[key]()
            self._graph_replays += 1

    @staticmethod
    def _reset_acl_graph(wrapper: ACLGraphWrapper) -> None:
        for entry in wrapper.concrete_aclgraph_entries.values():
            if entry.aclgraph is not None:
                entry.aclgraph.reset()
        wrapper.concrete_aclgraph_entries.clear()

    def _reset_acl_graphs(self) -> None:
        for wrapper in self._acl_graphs.values():
            self._reset_acl_graph(wrapper)
        self._acl_graphs.clear()

    def shutdown(self) -> None:
        runner = getattr(self, "_runner", None)
        if runner is not None:
            # Stop further forwards and make repeated worker shutdown idempotent.
            self._runner = None
            runner.close(self._reset_acl_graphs)
