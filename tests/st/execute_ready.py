# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Device side of the streaming CI runner. Run only inside one task-submit allocation."""

import argparse
import fcntl
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path

from pypto.runtime.execute_artifact import execute_batch_manifest

from tests.ci.streaming import MAX_BATCHES, ReadyBatch, check_producer


def _execute(directory: Path, index: int, batch: ReadyBatch, device: int, session: str) -> None:
    # Keep the prepared-case lock through publication, just like TestRunner._run_prepared.
    # A failed batch has no successful receipt and must never be replayed by host validation.
    paths = [directory / key for key in batch.keys]
    with ExitStack() as locks:
        for path in paths:
            lock = locks.enter_context((path / ".execute.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if (path / ".executed.session").exists() or (path / "data/actual").exists():
                raise RuntimeError(f"Refusing to replay {path}")
        manifest = directory / f"execute-{index}.json"
        entries = [{"platform": batch.platform, "work_dir": str(path)} for path in paths]
        manifest.write_text(json.dumps(entries), encoding="utf-8")
        if not execute_batch_manifest(manifest, device, validate=False):
            raise RuntimeError(f"Device execution failed for {manifest}")
        for path in paths:
            if not any((path / "data/actual").iterdir()):
                raise RuntimeError(f"No device output for {path}")
            (path / ".executed.session").write_text(f"{session}\n", encoding="utf-8")


def run(directory: Path, first: int, size: int, limit: int, session: str) -> None:
    """Reuse this allocation for consecutive compatible batches that are already visible."""
    raw = os.environ.get("TASK_DEVICE", "")
    if not raw.isascii() or not raw.isdecimal() or not 1 <= limit <= MAX_BATCHES:
        raise ValueError(f"Expected one TASK_DEVICE and 1..{MAX_BATCHES} batches, got {raw!r}, {limit}")
    device = int(raw)
    started = time.monotonic()
    binding = None
    count = 0
    early_keys = 0
    for index in range(first, first + limit):
        check_producer(directory)
        if count and not (directory / f"ready-{index}.json").is_file():
            break
        batch = ReadyBatch.read(directory, index, size)
        if binding is not None and binding != (batch.platform, batch.runtime):
            break
        binding = batch.platform, batch.runtime
        # Each call owns one bounded ChipWorker lifetime, even when the card is reused.
        _execute(directory, index, batch, device, session)
        count += 1
        if not (directory / "prepared.json").is_file():
            early_keys += len(batch.keys)
    record = {
        "session": session,
        "device": device,
        "count": count,
        "execute_sec": time.monotonic() - started,
        "early_keys": early_keys,
    }
    (directory / f"allocation-{first}.json").write_text(json.dumps(record), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("first", type=int)
    parser.add_argument("size", type=int)
    parser.add_argument("limit", type=int)
    parser.add_argument("session")
    args = parser.parse_args()
    run(args.directory.resolve(), args.first, args.size, args.limit, args.session)
