# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exercise vLLM Ascend LLM.generate on two NPUs with a prepared PyPTO Qwen3."""

import argparse
import json
from pathlib import Path

import torch
from pypto.jit.decorator import JITFunction
from pypto.runtime import ChipWorker
from pypto.runtime.kernel_compiler import KernelCompiler
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

from examples.models.qwen3_tp.runner import Runner
from examples.models.qwen3_tp.vllm_ascend_worker import Qwen3PyPTOAscendWorker


def _prebuilt_only(*args, **kwargs):
    raise RuntimeError("The device stage requires CPU-prepared KERNEL binaries")


class ValidationWorker(Qwen3PyPTOAscendWorker):
    """Check the logits from every scheduler step in both TP worker processes."""

    def load_model(self) -> None:
        # Guard native compilation and PROGRAM initialization. Assembly can
        # still read and validate the binaries produced on the CPU.
        ChipWorker.init = _prebuilt_only
        JITFunction._compile = _prebuilt_only
        KernelCompiler.compile_incore = _prebuilt_only
        KernelCompiler.compile_orchestration = _prebuilt_only
        super().load_model()
        self._expected_logits = None
        self._exact_steps = 0

    def set_reference(self, path: str) -> None:
        reference = torch.load(path, map_location="cpu", weights_only=True)
        if reference["world_size"] != 2 or not reference["logits"]:
            raise ValueError("The reference must contain TP2 logits")
        self._expected_logits = reference["logits"]
        self._exact_steps = 0

    def _forward(self, runner: Runner, tokens: list[int]) -> torch.Tensor:
        logits = super()._forward(runner, tokens)
        if self._expected_logits is not None:
            expected = self._expected_logits[self._exact_steps % len(self._expected_logits)]
            torch.testing.assert_close(logits, expected, atol=0, rtol=0)
        self._exact_steps += 1
        return logits

    def validation_result(self) -> dict[str, int]:
        runner = self._runner
        assert runner is not None
        return {
            "rank": self.rank,
            "peers": len(runner.window.peer_bases),
            "layers": len(runner.layers),
            "exact_logits": self._exact_steps if self._expected_logits is not None else 0,
            "forward_steps": self._exact_steps,
            "captured_graphs": len(self._acl_graphs),
            "graph_replays": self._graph_replays,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--reference", type=Path)
    inputs.add_argument("--prompts", type=Path, help="CPU-prepared JSON list of token ID lists")
    parser.add_argument("--mode", choices=("eager", "capture"), default="eager")
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stop-timeout", type=float, help="Engine process graceful-exit timeout in seconds")
    args = parser.parse_args()
    reference = torch.load(args.reference, map_location="cpu", weights_only=True) if args.reference else None
    expected = reference["generated_ids"] if reference else None
    prompt_ids = (
        [reference["prompt_ids"], reference["prompt_ids"]]
        if reference
        else json.loads(args.prompts.read_text())
    )
    max_tokens = len(expected) if expected else args.max_tokens
    capture = args.mode == "capture"
    llm = LLM(
        model=str(args.model),
        tensor_parallel_size=2,
        distributed_executor_backend="mp",
        worker_cls=f"{Path(__file__).stem}.ValidationWorker",
        additional_config={
            "pypto_qwen3_tp": {
                "artifacts": str(args.artifacts.resolve()),
                "weights": str(args.weights.resolve()),
            }
        },
        dtype="bfloat16",
        enforce_eager=not capture,
        compilation_config={"mode": 0, "cudagraph_mode": "FULL" if capture else "NONE"},
        max_model_len=128,
        max_num_seqs=1,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        async_scheduling=False,
        block_size=128,
    )
    try:
        if args.reference:
            llm.collective_rpc("set_reference", args=(str(args.reference.resolve()),))
        prompts = [TokensPrompt(prompt_token_ids=ids) for ids in prompt_ids]
        params = SamplingParams(temperature=0, max_tokens=max_tokens, ignore_eos=True)
        requests = llm.generate(prompts, params, use_tqdm=False)
        actual = [list(request.outputs[0].token_ids) for request in requests]
        if expected is not None:
            assert actual == [expected, expected], f"Unexpected output tokens {actual}"
        result = llm.collective_rpc("validation_result")
        assert sorted(row["rank"] for row in result) == [0, 1]
        steps = len(prompts) * max_tokens
        keys = {(0, len(ids)) for ids in prompt_ids}
        keys.update((len(ids) + step, 1) for ids in prompt_ids for step in range(max_tokens - 1))
        assert all(
            row["peers"] == 2
            and row["layers"] == 40
            and row["forward_steps"] == steps
            and row["captured_graphs"] == (len(keys) if capture else 0)
            and row["graph_replays"] == (steps if capture else 0)
            for row in result
        ), result
        payload = {
            "mode": args.mode,
            "prompt_ids": prompt_ids,
            "requests": actual,
            "texts": [request.outputs[0].text for request in requests],
            "workers": result,
        }
        if args.output:
            args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(payload, ensure_ascii=False), flush=True)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=args.stop_timeout)


if __name__ == "__main__":
    main()
