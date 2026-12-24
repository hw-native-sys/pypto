# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build single-line task-submit commands shared by pytest and the suite runner."""

import shlex
from pathlib import Path


def activated_shell_command(project_root: Path, command: str) -> str:
    """Enter the checkout and restore its CI environment for a task-submit child."""
    activate = "{ [ ! -f activate.sh ] || source activate.sh; }"
    return f"cd {shlex.quote(str(project_root))} && {activate} && {command}"


def task_command(command: str, *, device: str, cards: int, queue_timeout: int, max_time: int) -> list[str]:
    """Borrow exactly the requested card count for the lifetime of the child."""
    return [
        "task-submit",
        "--device",
        device,
        "--device-num",
        str(cards),
        "--timeout",
        str(queue_timeout),
        "--max-time",
        str(max_time),
        "--run",
        command,
    ]
