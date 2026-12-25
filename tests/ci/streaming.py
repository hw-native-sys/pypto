# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Queue published batches for the suite's workers and track progress across allocations."""

import json
import shlex
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from tests.st.task_submit import activated_shell_command, task_command

from .progress import GroupedSession, counts_str, group_name
from .suites import SuiteSpec

_ROOT = Path(__file__).resolve().parents[2]
MAX_BATCH_SIZE = 64
MAX_BATCHES = 4
DEFAULT_WAIT = 10.0


@dataclass(frozen=True)
class ReadyBatch:
    platform: str
    runtime: str
    keys: list[str]
    nodeids: list[str]

    @classmethod
    def read(cls, directory: Path, index: int, size: int) -> "ReadyBatch":
        path = directory / f"ready-{index}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        batch = cls(data["platform"], data["runtime"], data["keys"], data["nodeids"])
        # Only a direct child of this run's fresh directory may be sent to the device.
        if (
            not batch.platform
            or not batch.runtime
            or not 0 < len(batch.keys) <= size <= MAX_BATCH_SIZE
            or not batch.nodeids
            or len(set(batch.keys)) != len(batch.keys)
            or len(set(batch.nodeids)) != len(batch.nodeids)
            or any((directory / k).resolve().parent != directory or Path(k).name != k for k in batch.keys)
        ):
            raise ValueError(f"Invalid or repeated entries in {path}")
        return batch


def check_producer(directory: Path) -> None:
    if (directory / "stream-aborted").exists():
        raise RuntimeError("Streaming case preparation failed")


def wait_for_batch(directory: Path, index: int, timeout: int) -> bool:
    """Only the host waits. Read the final manifest first to avoid losing a concurrent last publish."""
    deadline = time.monotonic() + timeout
    while True:
        check_producer(directory)
        done = (directory / "prepared.json").is_file()
        if (directory / f"ready-{index}.json").is_file():
            return True
        if done:
            return False
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Timed out waiting for ready-{index}.json")
        time.sleep(0.05)


def _group_elapsed(intervals: list[tuple[float, float]]) -> float:
    """Count overlapping pytest passes once and omit gaps between allocations."""
    elapsed = last = 0.0
    for start, end in sorted(intervals):
        elapsed += max(0.0, end - max(last, start))
        last = max(last, end)
    return elapsed


class StreamProgress:
    """Display device work as it completes and count each pytest result just once."""

    def __init__(self, start: float) -> None:
        self.start = start
        self.session: GroupedSession | None = None
        self._executed = 0
        self._lock = threading.Lock()
        self._passes: dict[str, dict[str, tuple[dict[str, int], float, float]]] = {}

    def begin(self, items: list[str], suite: SuiteSpec) -> None:
        totals = Counter(group_name(item) for item in items)
        label = "worker" if suite.device_workers == 1 else "workers"
        workers = f"{suite.precompile_workers} preparation workers, {suite.device_workers} device {label}"
        if suite.cards_per_worker > 1:
            workers += f" × {suite.cards_per_worker} cards"
        self.session = GroupedSession(totals, workers, self.start)

    def record(self, items: list[str]) -> None:
        if self.session is None:
            return
        # Device receipts confirm outputs only. Pytest verifies these same IDs later.
        self._executed += len(items)
        self.session.running(self._executed, f"executed={self._executed}/{self.session.layout.total}")

    def update(self, line: str) -> None:
        """Combine cumulative snapshots from disjoint pytest passes, including concurrent validation."""
        session = self.session
        if session is None or not line.startswith("PYPTO_PROGRESS="):
            return
        stem, snapshot = json.loads(line.split("=", 1)[1])
        with self._lock:
            self._passes[stem] = snapshot
            results: dict[str, Counter[str]] = defaultdict(Counter)
            intervals: dict[str, list[tuple[float, float]]] = defaultdict(list)
            for groups in self._passes.values():
                for name, (counts, start, end) in groups.items():
                    results[name].update(counts)
                    intervals[name].append((start, end))
            total = sum(results.values(), Counter[str]())
            done = total.total()
            # Only the final, reconciled case list can close the suite.
            for name, counts in results.items():
                if counts.total() != session.totals[name]:
                    continue
                elapsed = _group_elapsed(intervals[name])
                if name not in session.results and done < session.layout.total:
                    session.complete(name, counts, elapsed, done=done)
                else:
                    session.elapsed[name] = elapsed
            session.running(done, counts_str(total))

    def finish(
        self, cases: Mapping[str, str | None], report: Path, elapsed: float, *, exit_code: int = 0
    ) -> None:
        if exit_code and not {"fail", "err"}.intersection(cases.values()):
            print(f"Execution failed (exit {exit_code}), see {report}", flush=True)
            return
        session = self.session
        if session is None or not report.is_file():
            return
        results: dict[str, Counter[str]] = defaultdict(Counter)
        for nodeid, status in cases.items():
            if status is not None:
                results[group_name(nodeid)][status] += 1
        if not results:
            return
        # Never replay collection order as live progress. The case files remain
        # authoritative if a pass stopped before its last progress update.
        total = sum(results.values(), Counter[str]())
        if total.total() == session.layout.total:
            print(
                session.layout.line(
                    session.layout.groups, total.total(), "complete", counts_str(total), elapsed
                ),
                flush=True,
            )
        session.results = results
        session.summary(report, elapsed, streaming=True)


@dataclass(frozen=True)
class Stream:
    directory: Path
    suite: SuiteSpec
    device: str
    size: int
    max_batches: int

    def task(self, module: str, args: list[str], *, cwd: Path = _ROOT) -> list[str]:
        """Request disjoint card groups for all workers in one queue operation."""
        command = shlex.join([sys.executable, "-m", module, *args])
        return task_command(
            activated_shell_command(_ROOT, f"cd {shlex.quote(str(cwd))} && exec {command}"),
            device=self.device,
            cards=self.suite.device_workers * self.suite.cards_per_worker,
            queue_timeout=self.suite.queue_timeout_sec,
            max_time=self.suite.max_time_sec,
        )

    def _submit(self, index: int, session: str, env: dict[str, str]) -> dict:
        """Run a single-card artifact batch. Native pytest owns other topologies."""
        argv = self.task(
            "tests.st.execute_ready",
            [str(self.directory), str(index), str(self.size), str(self.max_batches), session],
        )
        log = self.directory.parent / "stream-logs" / f"allocation-{index}.log"
        log.parent.mkdir(exist_ok=True)
        with log.open("w", encoding="utf-8") as output:
            result = subprocess.run(argv, env=env, stdout=output, stderr=subprocess.STDOUT, check=False)
        receipt = self.directory / f"allocation-{index}.json"
        if result.returncode or not receipt.is_file():
            output = log.read_text(encoding="utf-8", errors="replace")
            # Later PASS lines can push the failing artifact and traceback out of the log tail.
            failed = next(
                (s for s in output.splitlines() if "PYPTO_EXEC_RESULT=" in s and "=PASS " not in s),
                None,
            )
            detail = (failed or "\n".join(output.splitlines()[-5:]))[-800:]
            raise RuntimeError(f"Batch {index} failed (exit {result.returncode}), see {log.name}\n{detail}")
        record = json.loads(receipt.read_text(encoding="utf-8"))
        count, device = record["count"], record["device"]
        if record["session"] != session or not 1 <= count <= self.max_batches or device < 0:
            raise RuntimeError(f"Invalid device receipt {receipt}")
        return record

    def _native_tail(self, index: int, pending: set[str], devices: dict[str, int]) -> int:
        """After preparation, share the last short group with an already necessary native pass."""
        directory = self.directory
        if (
            not index
            or self.max_batches == 1
            or len(pending) > self.max_batches * self.size
            or not (directory / "prepared.json").is_file()
        ):
            return 0
        remaining = len(list(directory.glob("ready-*.json"))) - index
        if not 0 < remaining <= self.max_batches:
            return 0

        native = pending.copy()
        seen = set(devices)
        for i in range(index, index + remaining):
            batch = ReadyBatch.read(directory, i, self.size)
            if not native.issuperset(batch.nodeids) or seen.intersection(batch.keys):
                raise ValueError(f"Overlapping final batch ready-{i}.json")
            native.difference_update(batch.nodeids)
            seen.update(batch.keys)
        if not seen.issubset(json.loads((directory / "prepared.json").read_text(encoding="utf-8"))):
            raise ValueError("Final batch missing from the preparation manifest")
        return remaining if native else 0

    def dispatch(self, env: dict[str, str], progress: StreamProgress) -> tuple[str, list[str]]:
        """Return the validation session ID and the ordered native IDs still requiring a device."""
        if env.get("TASK_DEVICE"):
            raise RuntimeError("Streaming requires a host outside an existing device allocation")
        directory = self.directory
        items = json.loads((directory / "stream-items.json").read_text(encoding="utf-8"))
        pending = set(items)
        if not items:
            raise ValueError("Empty preparation collection")
        if len(pending) != len(items):
            raise ValueError("Duplicate item IDs in the preparation collection")
        progress.begin(items, self.suite)
        session = uuid.uuid4().hex
        index = 0
        submit_sec = execute_sec = 0.0
        early_keys = 0
        devices: dict[str, int] = {}
        folded = 0
        while wait_for_batch(directory, index, self.suite.max_time_sec):
            folded = self._native_tail(index, pending, devices)
            if folded:
                break
            if not index:
                (directory / "first-dispatch").write_text(str(time.monotonic()), encoding="utf-8")
            started = time.monotonic()
            record = self._submit(index, session, env)
            elapsed = time.monotonic() - started
            submit_sec += elapsed
            execute_sec += record["execute_sec"]
            early_keys += record["early_keys"]
            count, device = record["count"], record["device"]
            completed = []
            for i in range(index, index + count):
                batch = ReadyBatch.read(directory, i, self.size)
                if not pending.issuperset(batch.nodeids) or devices.keys() & set(batch.keys):
                    raise ValueError(f"Unknown or repeated streaming items in ready-{i}.json")
                pending.difference_update(batch.nodeids)
                completed.extend(batch.nodeids)
                for key in batch.keys:
                    marker = directory / key / ".executed.session"
                    if marker.read_text(encoding="utf-8").strip() != session:
                        raise RuntimeError(f"Missing current execution for {key}")
                    devices[key] = device
            index += count
            progress.record(completed)
        prepared = json.loads((directory / "prepared.json").read_text(encoding="utf-8"))
        if (
            not devices
            or not devices.keys() <= set(prepared)
            or index + folded != len(list(directory.glob("ready-*.json")))
        ):
            raise ValueError("Published batches do not match the final manifest")
        tail = [nodeid for nodeid in items if nodeid in pending]
        validation = {
            "session": session,
            "devices": devices,
            "deferred": tail,
            "metrics": {
                "batch_submit_sec": round(submit_sec, 3),
                "batch_execute_sec": round(execute_sec, 3),
                "keys_executed_before_manifest": early_keys,
                "streamed_keys": len(devices),
                "batches_in_native_pass": folded,
                "deferred_items": len(tail),
            },
        }
        (directory / "stream-results.json").write_text(json.dumps(validation), encoding="utf-8")
        return session, tail
