# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Measure warm native vLLM Ascend requests with fixed DeepSeek V4 token IDs."""

import argparse
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter


def remaining_worker_pids(workers: list[dict]) -> list[int]:
    remaining = []
    for worker in workers:
        try:
            os.kill(worker["pid"], 0)
        except ProcessLookupError:
            continue
        remaining.append(worker["pid"])
    return remaining


def build_model_config(args, devices, parser) -> dict:
    if args.inject_shutdown_sync_error and (args.backend != "pypto" or args.expect_prepare_failure):
        parser.error("Shutdown fault injection requires successful PyPTO generation")
    config = {
        "model": str(args.model),
        "dtype": "bfloat16",
        "quantization": args.quantization,
        "tensor_parallel_size": len(devices),
        "enable_expert_parallel": True,
        "enforce_eager": True,
        "max_model_len": 256,
        "max_num_seqs": 1,
        "max_num_batched_tokens": 256,
        "enable_prefix_caching": False,
        "enable_chunked_prefill": True,
        "async_scheduling": False,
        "block_size": 128,
        "gpu_memory_utilization": 0.85,
        "skip_tokenizer_init": True,
        "disable_log_stats": False,
    }
    if args.backend == "pypto":
        if not all((args.artifacts, args.inputs, args.sidecar)):
            parser.error("PyPTO requires artifacts, inputs and sidecar")
        config.update(
            worker_cls="deepseek_vllm_worker.ValidationWorker",
            enforce_eager=not args.capture,
            enable_chunked_prefill=False,
            compilation_config={"mode": 0, "cudagraph_mode": "FULL" if args.capture else "NONE"},
            additional_config={
                # PyPTO owns the model's parallel layout. Native FlashComm1
                # would constrain one-token graph shapes to TP-size multiples.
                "enable_flashcomm1": False,
                "pypto_deepseek_v4": {
                    "artifacts": str(args.artifacts.resolve()),
                    "inputs": str(args.inputs.resolve()),
                    "sidecar": str(args.sidecar.resolve()),
                    "runtime": args.runtime,
                },
            },
        )
        if args.expect_prepare_failure:
            config["additional_config"]["validation_heap_bytes"] = 1 << 20
    elif args.capture:
        parser.error("This baseline explicitly measures native eager execution")
    return config


def validate_prepare_failure(llm, params, tokens, report, output, log_dir: Path) -> None:
    from vllm.v1.engine.exceptions import EngineDeadError  # noqa: PLC0415

    report["workers"] = llm.collective_rpc("validation_result")
    try:
        llm.generate([{"prompt_token_ids": tokens}], params, use_tqdm=False)
    except EngineDeadError as error:
        report["error"] = str(error)
    else:
        raise AssertionError("The constrained HBG heap did not refuse preparation")
    finally:
        llm.llm_engine.engine_core.shutdown()
    remaining = remaining_worker_pids(report["workers"])
    report["worker_pids_after_shutdown"] = remaining
    refusals = {}
    for worker in report["workers"]:
        path = log_dir / f"worker-{worker['pid']}.log"
        with path.open(errors="replace") as log:
            for line in log:
                match = re.search(r"HBG heap capacity exceeded: required=(\d+) configured=(\d+) bytes", line)
                if match:
                    required, configured = map(int, match.groups())
                    if configured == 1 << 20 and required > configured:
                        refusals[worker["rank"]] = {"required": required, "configured": configured}
                        break
    report["heap_refusals"] = refusals
    report["expected_engine_failure_observed"] = bool(refusals)
    output.write_text(json.dumps(report, indent=2) + "\n")
    assert not remaining, f"Failed workers remain alive after shutdown: {remaining}"
    assert refusals, "Engine died without a worker reporting the constrained HBG heap refusal"


def load_reference(args, tokens, parser):
    reference = None
    reuse_reference = None
    native = json.loads(args.reference.read_text()) if args.reference else None
    if native is not None:
        reference = native["rows"][0]["token_ids"]
    if args.reuse_prompts and args.backend == "pypto":
        if native is None or native.get("backend") != "native_vllm_ascend":
            parser.error(
                "--reuse-prompts for PyPTO requires a native --reference generated with --reuse-prompts"
            )
        reuse_reference = native.get("reuse_rows", [])
        prompts = [tokens, tokens[64:] + tokens[:64], tokens]
        if [row["prompt_token_ids"] for row in reuse_reference] != prompts:
            parser.error("Native reference must contain the same three A/B/A prompts")
        if reuse_reference[0]["token_ids"] == reuse_reference[1]["token_ids"]:
            parser.error("Use native A/B prompts with distinct outputs to detect stale inputs")
    return reference, reuse_reference


def validate_workers(llm, args, tokens, report):
    workers = llm.collective_rpc("validation_result")
    steps = (args.warmups + args.rounds + (3 if args.reuse_prompts else 0)) * args.steps
    assert len(workers) == 8
    assert all(w["forward_steps"] == steps for w in workers)
    assert all(w["captured_graphs"] == (2 if args.capture else 0) for w in workers)
    assert all(w["graph_replays"] == (steps if args.capture else 0) for w in workers)
    report["workers"] = workers
    if args.inject_shutdown_sync_error:
        ranks = sorted(llm.collective_rpc("validate_shutdown_sync_error"))
        assert ranks == list(range(8))
        report["shutdown_sync_error_verified_ranks"] = ranks
    if args.inject_peer_errors:
        ranks = sorted(llm.collective_rpc("validate_peer_errors", args=(tokens,)))
        assert ranks == list(range(8))
        report["peer_errors_verified_ranks"] = ranks
    args.output.write_text(json.dumps(report, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompt-ids", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quantization")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--backend", choices=("native", "pypto"), default="native")
    parser.add_argument("--runtime", choices=("tmr", "hbg"), default="tmr")
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--sidecar", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--reuse-prompts", action="store_true")
    parser.add_argument("--expect-prepare-failure", action="store_true")
    faults = parser.add_mutually_exclusive_group()
    faults.add_argument("--inject-shutdown-sync-error", action="store_true")
    faults.add_argument("--inject-peer-errors", action="store_true")
    args = parser.parse_args()
    if args.inject_peer_errors and (
        args.backend != "pypto" or not args.capture or args.expect_prepare_failure
    ):
        parser.error("Peer-error validation requires successful PyPTO graph generation")
    if args.expect_prepare_failure and (args.backend != "pypto" or args.runtime != "hbg"):
        parser.error("Preparation-failure validation requires the PyPTO HBG backend")

    if args.backend == "pypto":
        # The PyPTO worker owns its compressed KV buffers and advertises no
        # vLLM cache groups. Ascend's native DSV4 patch unconditionally selects
        # a hybrid coordinator requiring multiple groups. Select the standard
        # no-prefix-cache coordinator before platform imports (and spawning).
        os.environ["VLLM_ASCEND_APPLY_DSV4_PATCH"] = "0"
        os.environ["VLLM_ASCEND_ENABLE_FLASHCOMM1"] = "0"

    import torch  # noqa: PLC0415
    import torch_npu  # noqa: PLC0415
    import vllm  # noqa: PLC0415
    import vllm_ascend  # noqa: PLC0415
    from vllm_ascend.utils import (  # noqa: PLC0415
        enable_custom_op,
    )

    devices = os.environ["TASK_DEVICE"].split(",")
    assert torch.npu.device_count() == len(devices)
    assert enable_custom_op(), "DeepSeek V4 requires the vLLM Ascend custom operator extension"
    for op in ("npu_hc_pre", "npu_sparse_attn_sharedkv", "npu_quant_lightning_indexer"):
        assert hasattr(torch.ops._C_ascend, op), f"Missing custom operator {op}"

    tokens = json.loads(args.prompt_ids.read_text())
    if len(tokens) != 128 or args.rounds < 1 or args.steps < 2 or args.warmups < 0:
        parser.error("Expected 128 input tokens, positive rounds and at least two output tokens")
    config = build_model_config(args, devices, parser)
    reference, reuse_reference = load_reference(args, tokens, parser)
    report = {
        "backend": "native_vllm_ascend" if args.backend == "native" else f"pypto_kernel_{args.runtime}",
        "capture": args.capture,
        "versions": {
            "torch": torch.__version__,
            "torch_npu": torch_npu.__version__,
            "vllm": vllm.__version__,
            "vllm_ascend_package": vllm_ascend.__file__,
        },
        "devices": devices,
        "config": config,
        "prompt_token_ids": tokens,
        "warmups": args.warmups,
        "measurement_rounds": args.rounds,
        "output_tokens": args.steps,
        "rows": [],
    }
    print(json.dumps({k: v for k, v in report.items() if k != "prompt_token_ids"}), flush=True)
    params = vllm.SamplingParams(temperature=0, max_tokens=args.steps, ignore_eos=True, detokenize=False)
    if args.expect_prepare_failure:
        with TemporaryDirectory(dir=args.output.parent) as directory:
            log_dir = Path(directory).resolve()
            config["additional_config"]["validation_log_dir"] = str(log_dir)
            validate_prepare_failure(vllm.LLM(**config), params, tokens, report, args.output, log_dir)
        return
    llm = vllm.LLM(**config)
    try:
        for trial in range(args.warmups + args.rounds):
            start = perf_counter()
            (output,) = llm.generate([{"prompt_token_ids": tokens}], params, use_tqdm=False)
            wall_ms = (perf_counter() - start) * 1_000
            (result,) = output.outputs
            ids = list(result.token_ids)
            assert len(ids) == args.steps
            if reference is not None:
                assert ids == reference, f"Generated tokens differ from reference: {ids}"
            if report["rows"]:
                assert ids == report["rows"][0]["token_ids"], "Repeated request changed output"
            stats = output.metrics
            assert stats is not None and not stats.is_corrupted
            assert stats.scheduled_ts > 0 and stats.last_token_ts > stats.first_token_ts
            row = {
                "trial": trial + 1,
                "warmup": trial < args.warmups,
                "token_ids": ids,
                "wall_ms": wall_ms,
                "ttft_ms": stats.first_token_latency * 1_000,
                "scheduled_to_first_token_ms": (stats.first_token_ts - stats.scheduled_ts) * 1_000,
                "decode_ms_per_token": (stats.last_token_ts - stats.first_token_ts)
                * 1_000
                / (args.steps - 1),
            }
            report["rows"].append(row)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(row), flush=True)
        if args.reuse_prompts:
            report["reuse_rows"] = []
            for prompt in (tokens, tokens[64:] + tokens[:64], tokens):
                (output,) = llm.generate([{"prompt_token_ids": prompt}], params, use_tqdm=False)
                ids = list(output.outputs[0].token_ids)
                assert len(ids) == args.steps
                report["reuse_rows"].append({"prompt_token_ids": prompt, "token_ids": ids})
            if reuse_reference is not None:
                assert report["reuse_rows"] == reuse_reference, "A/B/A tokens differ from native vLLM"
            assert report["reuse_rows"][0]["token_ids"] == report["reuse_rows"][2]["token_ids"]
            assert report["reuse_rows"][0]["token_ids"] == report["rows"][0]["token_ids"]
            args.output.write_text(json.dumps(report, indent=2) + "\n")
        if args.backend == "pypto":
            validate_workers(llm, args, tokens, report)
    finally:
        llm.llm_engine.engine_core.shutdown()
    if args.backend == "pypto":
        remaining = remaining_worker_pids(report["workers"])
        report["worker_pids_after_shutdown"] = remaining
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        assert not remaining, f"Workers remain alive after shutdown: {remaining}"


if __name__ == "__main__":
    main()
