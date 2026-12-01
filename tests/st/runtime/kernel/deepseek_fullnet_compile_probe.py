# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compile full 43-layer DeepSeek entries on CPU before seven-way device validation."""

import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("prefill", "decode", "lm_head"), required=True)
    parser.add_argument("--runtime", choices=("hbg", "tmr"), required=True)
    parser.add_argument("--execution", choices=("program", "kernel"), required=True)
    parser.add_argument("--fuse-head", action="store_true")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--codegen-only", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    sys.path[:0] = [str(args.model_source), str(args.model_source.parents[1])]
    shape = "prefill" if args.phase == "lm_head" else args.phase
    sys.argv = [sys.argv[0], "--ep", "8", "--tp", "8", "--num-layers", "43", "--moe-shape", shape]
    if args.phase == "prefill" and args.runtime == "hbg":
        # HBG retains every intermediate until the whole forward completes.
        # Specialize the CP arena to this probe's fixed request length instead
        # of reserving the model's default four tiles per segment.
        sys.argv.extend(["--num-tokens", "128"])
    config = importlib.import_module("config")
    config.PREFILL_HOST_PLAN = args.phase == "prefill" and args.runtime == "hbg"
    if args.phase == "decode":
        config.DECODE_BATCH, config.DECODE_SEQ, config.DECODE_TOKENS = 8, 1, 8
        config.MOE_TOKENS, config.DECODE_RECV_MAX, config.RECV_MAX = 8, 64, 64
    module = importlib.import_module("lm_head" if args.phase == "lm_head" else args.phase + "_fwd")
    import pypto.language as pl  # noqa: PLC0415
    from pypto import ir, passes  # noqa: PLC0415
    from pypto._artifact_contract import (  # noqa: PLC0415
        ArtifactExecutionMode,
    )
    from pypto.ir.compile import (  # noqa: PLC0415
        _compile_artifact,
    )
    from pypto.ir.distributed_compiled_program import (  # noqa: PLC0415
        DistributedCompiledProgram,
        DistributedConfig,
    )
    from pypto.runtime import ExecutionMode, device_runner  # noqa: PLC0415
    from pypto.runtime.distributed_runner import (  # noqa: PLC0415
        _assemble_chip_callables,
    )

    # Artifact assembly currently chooses up to 64 compiler workers internally.
    # Enforce the preparation process's explicit CPU budget at that boundary.
    compiler_pool = device_runner.ThreadPoolExecutor

    def bounded_compiler_pool(*, max_workers):
        return compiler_pool(max_workers=min(args.jobs, max_workers))

    device_runner.ThreadPoolExecutor = bounded_compiler_pool

    runtime = getattr(
        passes.RuntimeKind, {"hbg": "HOST_BUILD_GRAPH", "tmr": "TENSORMAP_AND_RINGBUFFER"}[args.runtime]
    )
    args.output.mkdir(parents=True, exist_ok=True)
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.model_source.glob("*.py")}
    (args.output / "source-manifest.json").write_text(json.dumps(sources, indent=2) + "\n")
    entry_name = (
        ("l3_" + args.phase + "_fwd")
        if args.execution == "program"
        else ("_prefill_request" if args.phase == "prefill" else "l2_decode_kernel_fwd")
    )
    if args.phase == "lm_head":
        assert args.execution == "kernel"
        entry_name = "lm_head_kernel"
    if args.fuse_head:
        assert args.execution == "kernel" and args.phase == "prefill"
        entry_name = "l2_prefill_kernel"
    entry = getattr(module, entry_name)
    print(
        json.dumps(
            {
                "phase": args.phase,
                "runtime": args.runtime,
                "execution": args.execution,
                "entry": entry_name,
                "layers": getattr(module, "FWD_NUM_LAYERS", None),
            }
        ),
        flush=True,
    )
    if args.phase != "lm_head":
        assert module.FWD_NUM_LAYERS == 43
    if args.execution == "program":
        compiled = ir.compile(
            entry.specialize(),
            output_dir=str(args.output),
            execution_mode=ExecutionMode.ONBOARD,
            distributed_config=DistributedConfig(device_ids=list(range(8))),
            runtime=runtime,
            skip_ptoas=args.codegen_only,
        )
        assert isinstance(compiled, DistributedCompiledProgram)
        if not args.codegen_only:
            _assemble_chip_callables(compiled)
    else:
        spec, _ = entry._resolve_specialization((), {}, allow_signature_mode=True)
        program, _ = entry._compile_to_program_with_rename_map(
            spec.tensor_meta, spec.scalar_dtypes, spec.constexpr_values, spec.per_func_dyn, pl
        )
        artifact = _compile_artifact(
            program,
            contract=ArtifactExecutionMode.KERNEL,
            _explicit_comm_contexts=True,
            output_dir=str(args.output),
            platform="a2a3",
            runtime=runtime,
            skip_ptoas=args.codegen_only,
        )
        if not args.codegen_only:
            artifact.load()
    stage = "code generation" if args.codegen_only else "CPU compilation"
    print(f"Full-network {stage} completed", flush=True)


if __name__ == "__main__":
    main()
