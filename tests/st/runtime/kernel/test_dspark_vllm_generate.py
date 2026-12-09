# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Whole-model comparison on eight A3 NPUs with a CPU-prepared DSpark bundle."""

import json
import os
import subprocess
import sys

import pytest


@pytest.mark.skipif(
    not os.getenv("PYPTO_DSPARK_MODEL") or not os.getenv("PYPTO_DSPARK_BUNDLE"),
    reason="requires eight allocated A3 NPUs, the DSpark W8A8 checkpoint and prepared binaries",
)
def test_native_prefill_dspark_decode_matches_native_generate(tmp_path):
    prompt = tmp_path / "prompt.json"
    prompt.write_text(json.dumps(list(range(1024, 1152))))
    command = [
        sys.executable,
        "-m",
        "examples.models.deepseek_v4_flash.run_dspark",
        "--model",
        os.environ["PYPTO_DSPARK_MODEL"],
        "--prompt",
        str(prompt),
        "--max-tokens",
        "64",
    ]
    results = []
    for name, args in (("native", ["--native"]), ("dspark", ["--bundle", os.environ["PYPTO_DSPARK_BUNDLE"]])):
        output = tmp_path / f"{name}.json"
        subprocess.run([*command, *args, "--output", str(output)], check=True)
        results.append(json.loads(output.read_text()))
    assert len(results[0]) == 64
    assert results[1] == results[0]
