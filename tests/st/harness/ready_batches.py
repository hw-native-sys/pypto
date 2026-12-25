# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Hand off completed compile keys to the device process within one prepared-cases directory."""

import json
import queue
import threading
import time
from collections.abc import Set
from concurrent.futures import Future
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from harness.core.test_runner import CompileArtifact


class ReadyBatches:
    """Publish independent cases in completion order, with a separate deadline per worker binding."""

    def __init__(
        self,
        directory: Path,
        batch_size: int,
        items: dict[str, list[str]],
        max_wait: float = 10.0,
        *,
        native: bool = False,
    ):
        self.directory = directory
        self.batch_size = batch_size
        self.items = items
        self.max_wait = max_wait
        self.native = native
        self.count = 0
        self._timing_lock = threading.Lock()
        self._times = {"compile_worker_sec": 0.0, "golden_worker_sec": 0.0}

    def record_time(self, name: str, elapsed: float) -> None:
        """Sum worker durations separately from elapsed suite time."""
        with self._timing_lock:
            self._times[name] += elapsed

    def publish(self, binding: tuple[str, str], keys: list[str]) -> None:
        batch = {
            "platform": binding[0],
            "runtime": binding[1],
            "keys": keys,
            "nodeids": [nodeid for key in keys for nodeid in self.items[key]],
            "published_at": time.monotonic(),
        }
        path = self.directory / f"ready-{self.count}.json"
        staging = path.with_suffix(".tmp")
        staging.write_text(json.dumps(batch), encoding="utf-8")
        staging.replace(path)
        self.count += 1

    def drain(self, futures: dict[str, "Future[CompileArtifact]"], allowed_error_keys: Set[str]) -> None:
        completed: queue.Queue[str] = queue.Queue()
        for key, future in futures.items():
            future.add_done_callback(lambda _, key=key: completed.put(key))

        pending: dict[tuple[str, str], list[str]] = {}
        deadlines: dict[tuple[str, str], float] = {}
        remaining = len(futures)
        while remaining or pending:
            now = time.monotonic()
            for binding, deadline in list(deadlines.items()):
                if not remaining or len(pending[binding]) >= self.batch_size or now >= deadline:
                    self.publish(binding, pending.pop(binding))
                    del deadlines[binding]
            if not remaining:
                break
            timeout = max(0.0, min(deadlines.values()) - time.monotonic()) if deadlines else None
            try:
                key = completed.get(timeout=timeout)
            except queue.Empty:
                continue
            remaining -= 1
            artifact = futures[key].result()
            if artifact.error is not None:
                if key not in allowed_error_keys:
                    raise pytest.UsageError(f"Failed to prepare {key}: {artifact.error}")
                continue
            if key not in self.items or artifact.codegen_only or artifact.resolved_platform.endswith("sim"):
                continue
            # Distributed and compile-handle cases need their own pytest body to
            # bind ranks, prepare inputs and validate. Never send them to the L2 executor.
            if not self.native and (
                artifact.stage1_only or artifact.is_distributed or not artifact.runtime_name
            ):
                continue
            binding = (artifact.resolved_platform, artifact.runtime_name or "distributed")
            pending.setdefault(binding, []).append(key)
            deadlines.setdefault(binding, time.monotonic() + self.max_wait)
        (self.directory / "prepare-times.json").write_text(json.dumps(self._times), encoding="utf-8")
