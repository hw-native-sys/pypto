# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Select CI jobs from the PR's pinned GitHub comparison."""

import os
import re
import subprocess
from typing import Any

from ci_control import api, is_doc_path, output, sha
from run_examples import is_simulator_example

QWEN_WEIGHTS = "examples/models/qwen3_tp/weights.py"
EXAMPLE_RUNNER = "tests/docs/run_examples.py"
VERSIONS = "toolchain/versions.env"


def changed_paths(files: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
    paths: set[str] = set()
    removed: set[str] = set()
    for file in files:
        path = file["filename"]
        status = file["status"]
        previous = file.get("previous_filename")
        if not isinstance(path, str) or not path:
            raise ValueError("Missing filename")
        if status not in {"added", "removed", "modified", "renamed", "copied", "changed", "unchanged"}:
            raise ValueError("Unknown comparison file status")
        paths.add(path)
        if status == "removed":
            removed.add(path)
        if previous is not None or status == "renamed":
            if not isinstance(previous, str) or not previous:
                raise ValueError("Missing rename source")
            paths.add(previous)
            removed.add(previous)
    return paths, removed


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


def classify(repo: str, event: str, number: str, base: str, head: str, workflow_sha: str) -> dict[str, bool]:
    full = {
        "docs_only": False,
        "docs_changed": True,
        "run_core": True,
        "run_examples": True,
        "qwen_weights_changed": bool(number),
        "ptoas_version_changed": bool(number) or event == "workflow_dispatch",
    }
    if not number:
        return full
    try:
        comparison = api(f"repos/{repo}/compare/{sha(base)}...{sha(head)}?per_page=1")
        files = comparison["files"]
        if not isinstance(files, list) or not files:
            raise ValueError("Empty or missing comparison files")
        if len(files) >= 300:
            # GitHub caps the file list on the first page. The pin itself can still be compared.
            print("Compare file list reached 300 paths. Selecting all test suites.")
            return {**full, "ptoas_version_changed": ptoas_version(repo, base) != ptoas_version(repo, head)}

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
            # A PR may test an older main. Only narrow the run if its simulator
            # discovers the same examples as the trusted classifier imported above.
            tested_runner = api(f"repos/{repo}/contents/{EXAMPLE_RUNNER}?ref={base}")
            trusted_blob = subprocess.check_output(["git", "hash-object", EXAMPLE_RUNNER], text=True).strip()
            core = tested_runner["sha"] != trusted_blob
            if core:
                print("The pinned base uses a different example runner. Selecting full core tests.")
        return {
            "docs_only": not code,
            "docs_changed": any(path.startswith("docs/") for path in paths),
            "run_core": core,
            "run_examples": core or bool(examples),
            "qwen_weights_changed": QWEN_WEIGHTS in paths,
            "ptoas_version_changed": VERSIONS in paths
            and ptoas_version(repo, base) != ptoas_version(repo, head),
        }
    except (ValueError, TypeError, KeyError, OSError, subprocess.CalledProcessError) as error:
        print(f"Could not classify the pinned revisions ({str(error)!a}). Selecting all test suites.")
        return full


if __name__ == "__main__":
    selection = classify(
        os.environ["REPO"],
        os.environ["EVENT_NAME"],
        os.environ["PR_NUMBER"],
        os.environ["PR_BASE_SHA"],
        os.environ["PR_HEAD_SHA"],
        os.environ["WORKFLOW_SHA"],
    )
    selection["run_unit_tests"] = selection["run_core"] or selection["qwen_weights_changed"]
    outputs = {name: str(selected).lower() for name, selected in selection.items()}
    print("CI selection:", outputs)
    output(outputs)
