# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check trusted distributed-job routing without an NPU or runtime build."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("has_suite", [False, True])
@pytest.mark.parametrize("exit_code", [0, 1])
def test_distributed_job_routes_and_propagates_failure(
    tmp_path: Path, has_suite: bool, exit_code: int
) -> None:
    """Run the composite suite action with the A5 distributed workflow inputs and recording substitutes."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci-a5-distributed.yml").read_text())
    steps = workflow["jobs"]["onboard-tests-a5-distributed"]["steps"]
    suite_step = next(step for step in steps if step.get("uses") == "./.github/actions/run-ci-suite")
    inputs = suite_step["with"]
    assert inputs["checkout-path"] == "a5-dist-checkout"
    assert inputs["suite"] == "st-a5-dist-optin"
    assert inputs["task-submit-device"] == "auto"
    assert inputs["placeholder-if-missing"] == "tests/st/distributed/test_l3_urma_async.py"
    assert "kill-orphaned-tasks" not in inputs
    kill_steps = [s for s in steps if s.get("uses") == "./.github/actions/kill-orphaned-tasks"]
    assert len(kill_steps) == 1
    assert kill_steps[0].get("if") == "always()"
    assert kill_steps[0]["with"] == {"checkout-path": "a5-dist-checkout"}

    action = yaml.safe_load((ROOT / ".github/actions/run-ci-suite/action.yml").read_text())
    execute_script = next(s["run"] for s in action["runs"]["steps"] if s.get("id") == "execute")

    checkout = tmp_path / "a5-dist-checkout"
    checkout.mkdir()
    (checkout / "activate.sh").touch()
    if has_suite:
        suite = checkout / "tests/st/distributed/test_l3_urma_async.py"
        suite.parent.mkdir(parents=True)
        suite.touch()

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "commands.log"
    prepare_args_file = tmp_path / "prepare_args.txt"
    pytest_args_file = tmp_path / "pytest_args.txt"
    python_wrapper = bin_dir / "python"
    python_wrapper.write_text(
        "#!/bin/bash\n"
        'printf "python %s\\n" "$*" >> "$COMMAND_LOG"\n'
        'if [[ "$1" == "-m" && "$2" == "tests.ci.run_suite" ]]; then\n'
        f'  exec "{sys.executable}" "$@"\n'
        "fi\n"
        f"exit {exit_code}\n"
    )
    python_wrapper.chmod(0o755)
    pytest_stub = tmp_path / "site" / "pytest.py"
    pytest_stub.parent.mkdir()
    pytest_stub.write_text(
        "import os, pathlib, subprocess, sys\n"
        "args = sys.argv[1:]\n"
        "if '--collect-only' in args:\n"
        "    pathlib.Path(os.environ['PREPARE_ARGS_FILE']).write_text('\\n'.join(args) + '\\n')\n"
        "    raise SystemExit(0)\n"
        "pathlib.Path(os.environ['PYTEST_ARGS_FILE']).write_text('\\n'.join(args) + '\\n')\n"
        "opts = {k: v for a in args if '=' in a and a.startswith('--') for k, v in [a.split('=', 1)]}\n"
        "if '--device-workers' in opts:\n"
        "    cards = int(opts['--device-workers']) * int(opts.get('--cards-per-worker', '1'))\n"
        "    dev = opts.get('--task-submit-device', 'auto')\n"
        "    q_to = opts.get('--task-queue-timeout', '3600')\n"
        "    m_to = opts.get('--task-max-time', '1800')\n"
        "    res = subprocess.run(\n"
        "        ['task-submit', '--device', dev, '--device-num', str(cards), "
        "'--timeout', q_to, '--max-time', m_to, '--run', ' '.join(args)],\n"
        "        check=False,\n"
        "    )\n"
        "    raise SystemExit(res.returncode)\n"
        f"raise SystemExit({exit_code})\n"
    )
    task_submit = bin_dir / "task-submit"
    task_submit.write_text(
        f'#!/bin/bash\nprintf "task-submit %s\\n" "$*" >> "$COMMAND_LOG"\nexit {exit_code}\n'
    )
    task_submit.chmod(0o755)

    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", execute_script],
        cwd=checkout,
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "PYTHONPATH": f"{pytest_stub.parent}:{ROOT}",
            "GITHUB_WORKSPACE": str(tmp_path),
            "COMMAND_LOG": str(log),
            "PREPARE_ARGS_FILE": str(prepare_args_file),
            "PYTEST_ARGS_FILE": str(pytest_args_file),
            "SUITE_NAME": inputs["suite"],
            "OUTPUT_DIR": f"build/ci/{inputs['suite']}",
            "TASK_SUBMIT_DEVICE_IN": inputs["task-submit-device"],
            "PLACEHOLDER_IF_MISSING": inputs["placeholder-if-missing"],
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == exit_code, result.stdout + result.stderr
    executed = log.read_text()
    if has_suite:
        prepare_argv = prepare_args_file.read_text().splitlines()
        pytest_argv = pytest_args_file.read_text().splitlines()
        assert "--collect-only" in prepare_argv
        assert "--precompile-workers=16" in prepare_argv
        assert any(a.startswith("--prepared-cases=") for a in prepare_argv)
        assert any(a.startswith("--prepared-cases=") for a in pytest_argv)
        assert "--device-workers=1" in pytest_argv
        assert "--cards-per-worker=2" in pytest_argv
        assert "--task-submit-device=auto" in pytest_argv
        assert "python -m tests.ci.run_suite --suite st-a5-dist-optin" in executed
        assert "task-submit --device auto --device-num 2 --timeout 3600 --max-time 1800" in executed
        for expected_target in (
            "tests/st/distributed/collectives/test_l3_ccu_bf16_allgather.py",
            "tests/st/distributed/test_l3_deferred_completion.py",
            "tests/st/distributed/test_l3_host_comm_domain.py",
            "tests/st/distributed/test_l3_urma_async.py",
            "tests/st/distributed/test_shared_domain.py",
        ):
            assert expected_target in executed
        assert "test_ci_placeholder.py" not in executed
        assert (checkout / "build/ci/st-a5-dist-optin/ascend").is_dir()
    else:
        assert "python -m pytest tests/lint/test_ci_placeholder.py" in executed
        assert "task-submit" not in executed


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
