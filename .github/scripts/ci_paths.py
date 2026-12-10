# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Select CI jobs from the PR's pinned GitHub comparison."""

from __future__ import annotations

import os
import re
import subprocess

from ci_control import api, changed_paths, comparison_files, is_doc_path, output, sha
from example_paths import is_simulator_example

QWEN_WEIGHTS = "examples/models/qwen3_tp/weights.py"
VERSIONS = "toolchain/versions.env"
STANDALONE_A5_EXAMPLES = {"examples/a5/01_register_add_mul.py", "examples/a5/10_register_softmax.py"}


def ptoas_version(repo: str, revision: str) -> str:
    raw = subprocess.check_output(
        [
            "gh",
            "api",
            "-H",
            "Accept: application/vnd.github.raw+json",
            f"repos/{repo}/contents/{VERSIONS}?ref={revision}",
        ],
        text=True,
    )
    (version,) = re.findall(r"^PTOAS_VERSION=(\S+)$", raw, re.MULTILINE)
    return version


def classify(repo: str, event: str, number: str, base: str, merge: str, workflow_sha: str) -> dict[str, bool]:
    full = {
        "docs_only": False,
        "docs_changed": True,
        "run_core": True,
        "run_project_tests": True,
        "run_examples": True,
        "qwen_weights_changed": bool(number),
        "ptoas_version_changed": bool(number) or event == "workflow_dispatch",
    }
    if not number:
        return full
    try:
        files = comparison_files(repo, base, merge)
        if not files:
            raise ValueError("Empty or missing comparison files")
        if len(files) >= 300:
            # GitHub caps the file list on the first page. The pin itself can still be compared.
            print("Compare file list reached 300 paths. Selecting all test suites.")
            return {**full, "ptoas_version_changed": ptoas_version(repo, base) != ptoas_version(repo, merge)}

        paths, removed = changed_paths(files)
        code = {path for path in paths if not is_doc_path(path)}
        examples = {path for path in code if is_simulator_example(path)}
        # The simulator discovers scripts in the test checkout. A removed entry can
        # disappear from that matrix while its former consumers still import it.
        core_paths = (code - examples - {QWEN_WEIGHTS}) | (removed & code)
        core = bool(core_paths)
        if core_paths:
            print(f"Full core tests selected by {min(core_paths)!a}.")
        if examples and not core and event == "workflow_dispatch" and base != workflow_sha:
            # The tested base must have the same simulator matrix and test consumers.
            tree = api(f"repos/{repo}/git/trees/{sha(base)}")["tree"]
            tested_tests = next(entry["sha"] for entry in tree if entry["path"] == "tests")
            trusted_tests = subprocess.check_output(["git", "rev-parse", "HEAD:tests"], text=True).strip()
            core = tested_tests != trusted_tests
            if core:
                print("The pinned base uses a different tests tree. Selecting full core tests.")

        # The teaching packages eagerly load their examples on import. Project
        # tests also load the A5 SIMT examples directly by filename.
        project_tests = core or any(
            not path.startswith("examples/distributed/") and path not in STANDALONE_A5_EXAMPLES
            for path in examples
        )
        return {
            "docs_only": not code,
            "docs_changed": any(path.startswith("docs/") for path in paths),
            "run_core": core,
            "run_project_tests": project_tests,
            "run_examples": core or bool(examples),
            "qwen_weights_changed": QWEN_WEIGHTS in paths,
            "ptoas_version_changed": VERSIONS in paths
            and ptoas_version(repo, base) != ptoas_version(repo, merge),
        }
    except (ValueError, TypeError, KeyError, StopIteration, OSError, subprocess.CalledProcessError) as error:
        print(f"Could not classify the pinned revisions ({str(error)!a}). Selecting all test suites.")
        return full


if __name__ == "__main__":
    selection = classify(
        os.environ["REPO"],
        os.environ["EVENT_NAME"],
        os.environ["PR_NUMBER"],
        os.environ["PR_BASE_SHA"],
        os.environ["TEST_MERGE_SHA"],
        os.environ["WORKFLOW_SHA"],
    )
    selection["run_unit_tests"] = selection["run_project_tests"] or selection["qwen_weights_changed"]
    outputs = {name: str(selected).lower() for name, selected in selection.items()}
    print("CI selection:", outputs)
    output(outputs)
