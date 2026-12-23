# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Stream prepared tests through the suite's own xdist workers and card groups."""

import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from .bundle import run_streaming_command
from .progress import counts_str, group_name
from .streaming import ReadyBatch, Stream, StreamProgress, check_producer, wait_for_batch


def _run_pass(
    directory: Path,
    cmd: list[str],
    name: str,
    items: list[str],
    keys: list[str] | None,
    *,
    targets: int,
    forked: bool,
) -> int:
    """Run a disjoint selection in a fresh pytest process inside the current allocation."""
    window = directory / f"{name}.json"
    window.write_text(json.dumps({"nodeids": items, "keys": keys}), encoding="utf-8")
    args = [*cmd, f"--stream-window={window}"]
    if keys is not None or forked:
        # Collect unrelated modules (including module-level skips) only once,
        # in the final ordinary pass. The worker also enforces this exact ID set.
        args[3 : 3 + targets] = items
    args[args.index(f"--junitxml={directory.parent / 'junit.xml'}")] = f"--junitxml={directory / name}.xml"
    if forked:
        args.append("--forked")
    # Each child must see the allocation marker. The device plugin consumes it
    # before creating the xdist workers, which each receive a disjoint slice.
    status = subprocess.run(args, env={**os.environ, "PYPTO_TASK_SUBMIT_ALLOCATED": "1"}, check=False)
    if status.returncode:
        return status.returncode
    report = directory.parent / "stream-logs" / f"{name}.cases.json"
    outcomes = json.loads(report.read_text(encoding="utf-8"))
    if set(outcomes) != set(items) or None in outcomes.values() or not window.with_suffix(".xml").is_file():
        raise RuntimeError(f"Incomplete streaming pass {name}, expected {len(items)} results")
    print(f"PYPTO_WINDOW_DONE={json.dumps(Counter(outcomes.values()))}", flush=True)
    return 0


def _execute(directory: Path, first: int, cmd: list[str]) -> int:
    """Decide the work at queue grant, so time spent queued can fill the allocation."""
    if not os.environ.get("TASK_DEVICE"):
        raise RuntimeError("Missing TASK_DEVICE for native streaming")
    start = time.monotonic()
    request = json.loads((directory / f"request-{first}.json").read_text(encoding="utf-8"))
    pending = dict.fromkeys(request["pending"])
    isolated = set(json.loads((directory / "native-items.json").read_text(encoding="utf-8")))
    manifest = directory / "prepared.json"
    index, limit = first, request["limit"]
    completed: list[str] = []
    used: set[str] = set()
    early_keys = 0
    while pending:
        check_producer(directory)
        # Once preparation has finished, reuse ordinary pytest for the entire
        # remainder. Its isolated pass gets a separate process on the same cards.
        # An explicit one-batch policy still releases after every ready batch.
        done = manifest.is_file()
        ready = (directory / f"ready-{index}.json").is_file()
        if done and (limit > 1 or (not ready and index == first)):
            for forked in (False, True):
                items = [nid for nid in pending if (nid in isolated) == forked]
                if items:
                    name = "native-isolated" if forked else "native-main"
                    code = _run_pass(
                        directory, cmd, name, items, None, targets=request["targets"], forked=forked
                    )
                    if code:
                        return code
                    completed.extend(items)
            break
        if not ready or index - first >= limit:
            break
        # Snapshot only published keys. A worker must never wait for compilation
        # while holding its card group. xdist balances individual tests within it.
        items = []
        keys = []
        name = f"native-ready-{index}"
        while index - first < limit and (directory / f"ready-{index}.json").is_file():
            batch = ReadyBatch.read(directory, index, request["size"])
            if (
                not set(batch.nodeids).issubset(pending)
                or isolated.intersection(batch.nodeids)
                or used.intersection(batch.keys)
                or set(batch.keys).intersection(request["previous_keys"])
            ):
                raise ValueError(f"Invalid native streaming assignment at batch {index}")
            for nid in batch.nodeids:
                del pending[nid]
            used.update(batch.keys)
            keys.extend(batch.keys)
            items.extend(batch.nodeids)
            index += 1
        code = _run_pass(directory, cmd, name, items, keys, targets=request["targets"], forked=False)
        if code:
            return code
        completed.extend(items)
        if not manifest.is_file():
            early_keys += len(keys)
    check_producer(directory)
    record = {
        "count": index - first,
        "completed": completed,
        "keys": sorted(used),
        "early_keys": early_keys,
        "execute_sec": time.monotonic() - start,
    }
    (directory / f"allocation-{first}.json").write_text(json.dumps(record), encoding="utf-8")
    return 0


def dispatch(
    stream: Stream, cmd: list[str], env: dict[str, str], cwd: Path, progress: StreamProgress
) -> tuple[int, str]:
    """Run native assignments until every selected ID has exactly one result."""
    directory = stream.directory
    if env.get("TASK_DEVICE"):
        raise RuntimeError("Streaming requires a host outside an existing device allocation")
    items = json.loads((directory / "stream-items.json").read_text(encoding="utf-8"))
    pending = dict.fromkeys(items)
    if not items or len(items) != len(pending):
        raise ValueError("Expected unique, nonempty native streaming selection")
    progress.begin(items, stream.suite)
    index = early_keys = 0
    submitted = executed = 0.0
    keys: set[str] = set()
    counts: Counter[str] = Counter()

    def update(line: str) -> None:
        if line.startswith(("PYPTO_WINDOW_COUNTS=", "PYPTO_WINDOW_DONE=")) and progress.session is not None:
            part = Counter(json.loads(line.split("=", 1)[1]))
            current = counts + part
            progress.session.running(current.total(), counts_str(current))
            if line.startswith("PYPTO_WINDOW_DONE="):
                counts.update(part)

    while pending:
        wait_for_batch(directory, index, stream.suite.max_time_sec)
        request = {
            "targets": len(stream.suite.targets),
            "size": stream.size,
            "limit": stream.max_batches,
            "pending": list(pending),
            "previous_keys": sorted(keys),
        }
        (directory / f"request-{index}.json").write_text(json.dumps(request), encoding="utf-8")
        if not index:
            (directory / "first-dispatch").write_text(str(time.monotonic()), encoding="utf-8")
        argv = stream.task("tests.ci.native_stream", [str(directory), str(index), *cmd], cwd=cwd)
        log = directory.parent / "stream-logs" / f"allocation-{index}.log"
        started = time.monotonic()
        code, output, elapsed = run_streaming_command(
            argv, env=env, cwd=cwd, transcript_path=log, echo=False, on_line=update
        )
        if code:
            tail = "\n".join(output.splitlines()[-6:])[-1000:]
            print(f"Streaming request {index} failed (exit {code}), see {log.name}\n{tail}", file=sys.stderr)
            return code, output
        receipt = json.loads((directory / f"allocation-{index}.json").read_text(encoding="utf-8"))
        completed = receipt["completed"]
        if not completed or not set(completed).issubset(pending) or len(completed) != len(set(completed)):
            raise RuntimeError(f"Invalid completion receipt for streaming request {index}")
        for nid in completed:
            del pending[nid]
            progress.first_run.setdefault(group_name(nid), started)
        if (
            keys.intersection(receipt["keys"])
            or not 0 <= receipt["count"] <= stream.max_batches
            or (pending and not receipt["count"])
        ):
            raise RuntimeError(f"Repeated keys or invalid batch count in streaming request {index}")
        keys.update(receipt["keys"])
        submitted += elapsed
        executed += receipt["execute_sec"]
        early_keys += receipt["early_keys"]
        index += receipt["count"]
    # The last early batch can finish before unrelated, non-executing keys.
    if (
        wait_for_batch(directory, index, stream.suite.max_time_sec)
        and not (directory / "prepared.json").is_file()
    ):
        raise RuntimeError("Unexpected extra native batch after the last test")
    if not keys.issubset(json.loads((directory / "prepared.json").read_text(encoding="utf-8"))):
        raise RuntimeError("Missing streaming keys in final preparation")
    metrics = {
        "device_workers": stream.suite.device_workers,
        "cards_per_worker": stream.suite.cards_per_worker,
        "keys_executed_before_manifest": early_keys,
        "streamed_keys": len(keys),
        "batch_submit_sec": round(submitted, 3),
        "batch_execute_sec": round(executed, 3),
    }
    (directory / "stream-results.json").write_text(json.dumps({"metrics": metrics}), encoding="utf-8")
    return 0, ""


if __name__ == "__main__":
    raise SystemExit(_execute(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]))
