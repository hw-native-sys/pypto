# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Generate greedy DeepSeek V4 Flash tokens using native prefill and optional DSpark decode."""

import argparse
import json
from pathlib import Path

from vllm import LLM, SamplingParams

from .dspark_weights import native_backbone_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bundle", type=Path, help="CPU-prepared DSpark kernels and weights")
    mode.add_argument("--native", action="store_true", help="Use the native decode worker as a reference")
    parser.add_argument("--prompt", type=Path, required=True, help="JSON array of 128 vocabulary IDs")
    parser.add_argument("--max-tokens", type=int, choices=range(1, 65), default=64, metavar="1..64")
    parser.add_argument("--output", type=Path, required=True, help="Write the generated token IDs as JSON")
    args = parser.parse_args()
    prompt = json.loads(args.prompt.read_text())
    if not isinstance(prompt, list) or len(prompt) != 128 or any(type(t) is not int or t < 0 for t in prompt):
        parser.error("--prompt must contain an array of 128 nonnegative integer token IDs")
    worker = "NativeReferenceWorker" if args.native else "DSparkWorker"
    engine = LLM(
        model=str(args.model.resolve()),
        hf_overrides=native_backbone_config,
        dtype="bfloat16",
        tensor_parallel_size=8,
        enable_expert_parallel=True,
        load_format="dspark_w8a8",
        worker_cls=f"{__package__}.dspark_worker.{worker}",
        additional_config={"dspark_bundle": str(args.bundle.resolve())} if args.bundle else {},
        kv_cache_memory_bytes=2 << 30,
        enforce_eager=True,
        max_model_len=256,
        max_num_seqs=1,
        max_num_batched_tokens=256,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        async_scheduling=False,
        block_size=128,
        gpu_memory_utilization=0.85,
        skip_tokenizer_init=True,
        compilation_config={"mode": 0, "cudagraph_mode": "NONE"},
    )
    try:
        sampling = SamplingParams(
            temperature=0, max_tokens=args.max_tokens, ignore_eos=True, detokenize=False
        )
        (result,) = engine.generate([{"prompt_token_ids": prompt}], sampling, use_tqdm=False)
        tokens = list(result.outputs[0].token_ids)
        if len(tokens) != args.max_tokens:
            raise RuntimeError(f"Expected {args.max_tokens} tokens, received {len(tokens)}")
        args.output.write_text(json.dumps(tokens) + "\n")
    finally:
        engine.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
