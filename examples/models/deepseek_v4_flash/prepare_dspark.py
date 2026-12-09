# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Prepare the fixed-shape, native-prefill DSpark example on a CPU host."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from pypto import CacheConfig, configure_cache
from pypto._artifact_contract import ArtifactExecutionMode
from pypto.runtime import CompileOptions
from pypto.runtime.kernel.session import KernelConfig


def compile_kernel(directory: Path, phase: str) -> None:
    from decode_fwd_dspark import l2_decode_fwd_dspark  # noqa: PLC0415
    from prefill_bootstrap_one_l2 import l2_bootstrap_one_l2  # noqa: PLC0415

    entry = l2_bootstrap_one_l2 if phase == "bootstrap" else l2_decode_fwd_dspark
    configure_cache(CacheConfig(enabled=True, root=directory))
    artifact, _, _ = entry._resolve_compiled(
        (),
        {"config": CompileOptions()},
        allow_signature_mode=True,
        _contract=ArtifactExecutionMode.KERNEL,
        _kernel_config=KernelConfig("a2a3", "tensormap_and_ringbuffer", 0),
    )
    artifact.load()
    runtime = artifact._artifact_runtime
    if runtime is None:
        raise RuntimeError("DSpark preparation requires a persistent kernel artifact")
    manifest = runtime.directory / "artifact_manifest.json"
    (directory / "kernel.json").write_text(
        json.dumps([str(manifest.relative_to(directory)), hashlib.sha256(manifest.read_bytes()).hexdigest()])
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("bootstrap", "decode", "weights"))
    parser.add_argument("--pypto-lib", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    repo = args.pypto_lib.resolve()
    sys.path[:0] = [str(repo / "models/deepseek_v4_flash_dspark"), str(repo)]
    sys.argv[1:] = ["--tp", "4", "--ep", "8", "--dp", "2", "--lm-head-tp", "4", "--weight-bank-size", "43"]
    if args.phase == "weights":
        from .dspark_inputs import prepare_inputs  # noqa: PLC0415

        if args.model is None:
            parser.error("--model is required for weights")
        prepare_inputs(args.model, args.output)
    else:
        compile_kernel(args.output / args.phase, args.phase)


if __name__ == "__main__":
    main()
