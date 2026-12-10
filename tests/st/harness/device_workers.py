# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Run a system-test selection with one physical device per pytest-xdist worker."""

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from harness.core.environment import activated_shell_command


def allocated_devices(raw: str, count: int) -> list[int]:
    parts = raw.split(",")
    if all(part.isascii() and part.isdecimal() for part in parts):
        devices = [int(part) for part in parts]
        if len(devices) == count and len(set(devices)) == count:
            return devices
    raise pytest.UsageError(f"Expected {count} distinct device IDs in TASK_DEVICE, got {raw!r}")


def run(config: pytest.Config, project_root: Path) -> int | None:
    count = config.getoption("--device-workers")
    if count < 1:
        raise pytest.UsageError("--device-workers must be positive")
    if any(
        config.getoption(opt, False)
        for opt in (
            "help",
            "version",
            "markers",
            "showfixtures",
            "show_fixtures_per_test",
            "setupplan",
            "--codegen-only",
        )
    ):
        return None
    if config.option.collectonly:
        if (
            config.getoption("--precompile-workers") is not None
            and config.getoption("--prepared-cases") is None
        ):
            raise pytest.UsageError(
                "Card-free preparation with --device-workers requires --prepared-cases=DIR"
            )
        return None
    if hasattr(config, "workerinput"):
        # execnet gives each child only its card, including subprocesses it starts.
        config.option.device = str(allocated_devices(os.environ.get("TASK_DEVICE", ""), 1)[0])
        return None
    if not config.pluginmanager.hasplugin("xdist"):
        raise pytest.UsageError("--device-workers requires pytest-xdist")
    if config.option.numprocesses is not None or config.option.tx or config.option.dist != "no":
        raise pytest.UsageError("--device-workers manages xdist; omit -n, --tx and --dist")
    if config.getoption("--execute-via-task-submit") or config.getoption("--precompile-workers") is not None:
        raise pytest.UsageError(
            "--device-workers runs the device phase; prepare with --collect-only --prepared-cases first "
            "and omit --execute-via-task-submit and --precompile-workers during execution"
        )
    if (
        config.getoption("--device") != "0"
        or config.getoption("--device-group-size") not in (0, 1)
        or config.getoption("--task-submit-device") != "auto"
    ):
        raise pytest.UsageError("--device-workers assigns devices from TASK_DEVICE; omit device overrides")

    allocation = os.environ.get("TASK_DEVICE")
    if allocation:
        devices = allocated_devices(allocation, count)
        config.option.dist = "load"
        config.option.tx = [f"popen//env:TASK_DEVICE={card}" for card in devices]
        config.option.maxworkerrestart = 0
        return None

    # Keep the caller's relative selectors and literal argv, even when invoked
    # outside the checkout root. A broken allocation must never submit recursively.
    pytest_cmd = shlex.join([sys.executable, "-m", "pytest", *config.invocation_params.args])
    cwd = shlex.quote(str(config.invocation_params.dir))
    child = activated_shell_command(
        project_root, f'cd {cwd} && : "${{TASK_DEVICE:?missing allocation}}" && exec {pytest_cmd}'
    )
    try:
        return subprocess.run(
            [
                "task-submit",
                "--device",
                "auto",
                "--device-num",
                str(count),
                "--timeout",
                str(config.getoption("--task-queue-timeout")),
                "--max-time",
                str(config.getoption("--task-max-time")),
                "--run",
                child,
            ],
            check=False,
        ).returncode
    except OSError as exc:
        raise pytest.UsageError(f"Cannot start task-submit for {count} device workers: {exc}") from exc
