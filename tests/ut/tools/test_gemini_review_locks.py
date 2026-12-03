# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Verify real flock behavior across review, cleanup, OAuth snapshots, and legacy drivers."""

import fcntl
import importlib.util
import os
import select
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[3] / ".github/scripts"


@pytest.fixture
def locks(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("gemini_review_locks", SCRIPTS / "gemini_review_locks.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def children():
    processes = []
    yield processes
    for process in processes:
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=5)


def child(children, tmp_path, expression, pass_fds=()):
    script = (
        "import sys,fcntl;from pathlib import Path;"
        f"sys.path.insert(0,{str(SCRIPTS)!r});"
        "from gemini_review_locks import review_lock,file_lock;"
        f"root=Path({str(tmp_path)!r})\n"
        f"with {expression}:\n"
        ' print("acquired",flush=True)\n'
        " sys.stdin.readline()\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-B", "-c", script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        pass_fds=pass_fds,
    )
    children.append(process)
    return process


def acquired(process):
    assert select.select([process.stdout], [], [], 5)[0], "lock acquisition timed out"
    assert process.stdout.readline().strip() == "acquired", process.stderr.read()


def blocked(process):
    assert not select.select([process.stdout], [], [], 0.2)[0]
    assert process.poll() is None


def finish(process):
    _, error = process.communicate("\n", timeout=5)
    assert process.returncode == 0, error


def test_different_prs_overlap_but_cleanup_of_same_pr_waits(locks, children, tmp_path):
    with locks.review_lock(tmp_path, "pypto-gemini-sessions-42-12"):
        other = child(children, tmp_path, "review_lock(root,'pypto-gemini-sessions-42-13')")
        acquired(other)
        same = child(children, tmp_path, "review_lock(root,'pypto-gemini-sessions-42-12')")
        blocked(same)
        finish(other)
    acquired(same)
    finish(same)


def test_old_global_writer_and_new_reader_exclude_each_other(locks, children, tmp_path):
    with locks.file_lock(tmp_path / "ci.lock"):
        new = child(children, tmp_path, "review_lock(root,'pypto-gemini-sessions-42-12')")
        blocked(new)
    acquired(new)
    old = child(children, tmp_path, "file_lock(root/'ci.lock')")
    blocked(old)
    finish(new)
    acquired(old)
    finish(old)


def test_inherited_lock_does_not_unlock_parent_or_deadlock_behind_legacy_waiter(locks, children, tmp_path):
    with locks.review_lock(tmp_path, "pypto-gemini-sessions-42-12") as fd:
        old = child(children, tmp_path, "file_lock(root/'ci.lock')")
        blocked(old)
        inherited = child(
            children,
            tmp_path,
            f"review_lock(root,'pypto-gemini-sessions-42-12',{fd})",
            (fd,),
        )
        acquired(inherited)
        finish(inherited)
        same = child(children, tmp_path, "review_lock(root,'pypto-gemini-sessions-42-12')")
        blocked(same)
    # Either waiting process can win; release the reader before waiting for the writer.
    ready, _, _ = select.select([same.stdout, old.stdout], [], [], 5)
    assert ready
    if same.stdout in ready:
        acquired(same)
        finish(same)
        acquired(old)
        finish(old)
    else:
        acquired(old)
        finish(old)
        acquired(same)
        finish(same)


def test_legacy_exclusive_parent_can_launch_new_host(locks, children, tmp_path):
    with locks.file_lock(tmp_path / "ci.lock"):
        host = child(
            children,
            tmp_path,
            "review_lock(root,'pypto-gemini-sessions-42-12',legacy_guard=False)",
        )
        acquired(host)
        same_host = child(
            children,
            tmp_path,
            "review_lock(root,'pypto-gemini-sessions-42-12',legacy_guard=False)",
        )
        blocked(same_host)
        finish(host)
        acquired(same_host)
        finish(same_host)


def test_inherited_lock_cannot_target_another_pr(locks, tmp_path):
    with locks.review_lock(tmp_path, "pypto-gemini-sessions-42-12") as fd:
        other = locks.pr_lock_path(tmp_path, "pypto-gemini-sessions-42-13")
        other.touch(mode=0o600)
        with pytest.raises(ValueError, match="does not match"):
            with locks.review_lock(tmp_path, "pypto-gemini-sessions-42-13", fd):
                pytest.fail("accepted a different PR lock")


def test_auth_writers_wait_only_for_snapshot_copy_not_review(locks, children, tmp_path):
    with locks.review_lock(tmp_path, "pypto-gemini-sessions-42-12"):
        with locks.file_lock(tmp_path / "session.lock", fcntl.LOCK_SH):
            reader = child(children, tmp_path, "file_lock(root/'session.lock',fcntl.LOCK_SH)")
            acquired(reader)
            writer = child(children, tmp_path, "file_lock(root/'session.lock')")
            blocked(writer)
            finish(reader)
        acquired(writer)
        finish(writer)


def test_killed_holder_releases_the_pr_lock(locks, children, tmp_path):
    holder = child(children, tmp_path, "review_lock(root,'pypto-gemini-sessions-42-12')")
    acquired(holder)
    waiter = child(children, tmp_path, "review_lock(root,'pypto-gemini-sessions-42-12')")
    blocked(waiter)
    holder.kill()
    holder.wait(timeout=5)
    acquired(waiter)
    finish(waiter)


@pytest.mark.parametrize(
    "volume",
    ["../outside", "pypto-gemini-sessions-0-1", "pypto-gemini-sessions-42-../3"],
)
def test_invalid_volume_is_rejected(locks, tmp_path, volume):
    with pytest.raises(ValueError, match="invalid PR"):
        locks.pr_lock_path(tmp_path, volume)


def test_lock_symlinks_are_rejected(locks, tmp_path):
    target = tmp_path / "target"
    target.touch()
    (tmp_path / "ci.lock").symlink_to(target)
    with pytest.raises(OSError):
        with locks.review_lock(tmp_path, "pypto-gemini-sessions-42-12"):
            pytest.fail("accepted symlink")


def test_driver_passes_only_the_lock_fd_and_keeps_credentials_out(locks, monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("gemini_driver", SCRIPTS / "run_gemini_review.py")
    assert spec is not None and spec.loader is not None
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    monkeypatch.setattr(driver.Path, "home", lambda: tmp_path)
    for key, value in {
        "GITHUB_REPOSITORY_ID": "42",
        "GITHUB_RUN_ID": "100",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_TOKEN": "DO_NOT_PASS",
        "GH_TOKEN": "DO_NOT_PASS",
    }.items():
        monkeypatch.setenv(key, value)
    launcher = tmp_path / ".local/share/pypto-gemini-review/run"
    launcher.parent.mkdir(parents=True)
    launcher.write_text(
        f"#!{sys.executable}\nimport os,sys,fcntl\n"
        'fd=int(sys.argv[sys.argv.index("--session-lock-fd")+1])\n'
        "fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)\n"
        'assert "GITHUB_TOKEN" not in os.environ and "GH_TOKEN" not in os.environ\n'
        'assert sys.argv[-1]=="result-dir"\n'
    )
    launcher.chmod(0o700)
    with locks.review_lock(tmp_path, "pypto-gemini-sessions-42-12") as fd:
        driver.launch(
            ["review-session", "--model", "test", "input-dir", "result-dir"],
            session_lock_fd=fd,
        )
        assert os.fstat(fd)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
