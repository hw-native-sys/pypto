# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Build the RDMA hardware cases before requesting device allocation."""

import argparse
import importlib.util
import sys
from pathlib import Path

from pypto.backend import BackendType
from pypto.runtime import ExecutionMode, RunConfig
from pypto.runtime._prebuilt import BuildKind, prepare_prebuilt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--operation", choices=("get", "put"), default="get")
    parser.add_argument("--layer", choices=("tile",), default="tile")
    args = parser.parse_args()
    path = Path(__file__).resolve().parents[1] / "st/distributed/test_l3_rdma_events.py"
    spec = importlib.util.spec_from_file_location("_rdma_onboard_case", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    for failure in (False, True) if args.operation == "get" else (False,):
        completion = "defer"
        for nbytes in (256,) if failure else (256, 4096, 65536):
            prefix = (
                f"tile-{args.operation}-"
                if args.layer == "tile"
                else ("put-" if args.operation == "put" else "")
            )
            if failure:
                prefix = "failure-get-"
            root = args.output.resolve() / f"{prefix}{completion}-{nbytes}"
            for entry in module._programs(nbytes, completion, args.operation, args.layer, failure=failure):
                compiled = entry.compile(
                    config=RunConfig(
                        backend_type=BackendType.Ascend910,
                        execution_mode=ExecutionMode.ONBOARD,
                        save_kernels_dir=str(root / entry.__name__),
                    )
                )
                prepare_prebuilt(compiled.output_dir, "a2a3", BuildKind.DISTRIBUTED)
                print("PREPARED", args.operation, completion, nbytes, entry.__name__, flush=True)


if __name__ == "__main__":
    main()
