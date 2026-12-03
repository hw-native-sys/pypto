# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host-only locks. Never unlink lock files or pass their descriptors to Docker."""

from __future__ import annotations

import fcntl
import os
import re
import stat
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path


def private_lock(path: Path) -> int:
    """Open a private regular lock file without following symlinks."""
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1:
            raise ValueError("untrusted lock file")
        os.fchmod(fd, 0o600)
        return fd
    except BaseException:
        os.close(fd)
        raise


@contextmanager
def file_lock(path: Path, operation: int = fcntl.LOCK_EX) -> Iterator[int]:
    """Hold a lock on one open file description until the context exits."""
    fd = private_lock(path)
    try:
        fcntl.flock(fd, operation)
        yield fd
    finally:
        # Closing, rather than LOCK_UN, preserves an inherited parent's lock.
        os.close(fd)


def pr_lock_path(state: Path, volume: str) -> Path:
    """Resolve the shared host/driver lock identity for one PR."""
    match = re.fullmatch(r"pypto-gemini-sessions-([1-9][0-9]*)-([1-9][0-9]*)", volume)
    if not match:
        raise ValueError("invalid PR session volume")
    directory = state / "pr-locks"
    directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
        raise ValueError("untrusted PR lock directory")
    directory.chmod(0o700)
    return directory / ("-".join(match.groups()) + ".lock")


@contextmanager
def review_lock(
    state: Path, volume: str, inherited_fd: int | None = None, *, legacy_guard: bool = True
) -> Iterator[int]:
    """Serialize one PR through cleanup/checkpoint publication, respecting older global writers."""
    path = pr_lock_path(state, volume)
    # Shared with new drivers, exclusive with old drivers during migration.
    with ExitStack() as stack:
        if legacy_guard:
            stack.enter_context(file_lock(state / "ci.lock", fcntl.LOCK_SH))
        if inherited_fd is None:
            with file_lock(path) as fd:
                yield fd
        else:
            if inherited_fd < 3:
                raise ValueError("invalid inherited PR lock descriptor")
            fd = os.dup(inherited_fd)
            try:
                expected = path.lstat()
                actual = os.fstat(fd)
                if (
                    not stat.S_ISREG(expected.st_mode)
                    or expected.st_uid != os.getuid()
                    or expected.st_nlink != 1
                    or (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino)
                ):
                    raise ValueError("inherited PR lock does not match this PR")
                # Reassert the same open-file-description lock; never block on an unrelated holder.
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                yield fd
            finally:
                os.close(fd)
