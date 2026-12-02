# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise review checkout preparation with real Git histories and missing blobs."""

import fcntl
import importlib
import json
import os
import select
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


def git(repository: Path, *arguments: str) -> str:
    """Run Git against a test repository and return its output."""
    return subprocess.run(
        ["git", "-C", str(repository), *arguments], check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def review_history(tmp_path, monkeypatch):
    """Create diverged base/head commits with an older compile.py blob."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_AUTHOR_NAME", "Review checkout test")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "review-checkout@example.invalid")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "Review checkout test")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "review-checkout@example.invalid")
    origin = tmp_path / "origin"
    origin.mkdir()
    git(origin, "init", "--initial-branch=main")
    source = origin / "python/pypto/ir/compile.py"
    source.parent.mkdir(parents=True)
    source.write_text("# original compile implementation\n")
    git(origin, "add", "python/pypto/ir/compile.py")
    git(origin, "commit", "-m", "Create merge base")
    merge_base = git(origin, "rev-parse", "HEAD")
    old_blob = git(origin, "rev-parse", "HEAD:python/pypto/ir/compile.py")
    source.write_text("# updated compile implementation\n")
    git(origin, "commit", "-am", "Update compile implementation")
    head = git(origin, "rev-parse", "HEAD")
    git(origin, "checkout", "-b", "base", merge_base)
    (origin / "base-only.txt").write_text("Base advanced independently\n")
    git(origin, "add", "base-only.txt")
    git(origin, "commit", "-m", "Advance base")
    base = git(origin, "rev-parse", "HEAD")
    return origin, base, head, merge_base, old_blob


@pytest.fixture
def review_steps():
    """Load the actual trusted shell steps instead of reimplementing preparation."""
    root = Path(__file__).resolve().parents[3]
    workflow = yaml.safe_load((root / ".github/workflows/ai-review.yml").read_text())
    return {step["name"]: step for step in workflow["jobs"]["review"]["steps"]}


def verify_checkout(repository, steps, base, head):
    """Execute the workflow's preparation step with the test routing identity."""
    step = steps["Fetch and verify complete review objects"]
    return subprocess.run(
        ["bash", "-c", step["run"]],
        cwd=repository,
        env=os.environ
        | {"BASE_SHA": base, "HEAD_SHA": head, "TRUSTED_WORKFLOW_SHA": base}
        | {"GIT_NO_LAZY_FETCH": step["env"]["GIT_NO_LAZY_FETCH"]},
        capture_output=True,
        text=True,
        check=False,
    )


def damaged_checkout(destination, history):
    """Keep current source and commits while removing the old file-content object."""
    origin, _, head, _, old_blob = history
    git(destination.parent, "clone", "--no-hardlinks", str(origin), str(destination))
    git(destination, "checkout", "--detach", head)
    (destination / ".git/objects" / old_blob[:2] / old_blob[2:]).unlink()
    assert (destination / "python/pypto/ir/compile.py").read_text() == "# updated compile implementation\n"
    assert git(destination, "rev-parse", "HEAD") == head


def test_fresh_checkout_ignores_incomplete_runner_repository(tmp_path, review_history, review_steps):
    """A fresh checkout recovers readable merge-base contents despite a broken cache."""
    origin, base, head, merge_base, old_blob = review_history
    workspace = tmp_path / "runner-workspace"
    damaged_checkout(workspace, review_history)
    git(workspace, "config", "remote.origin.promisor", "true")
    git(workspace, "config", "remote.origin.partialclonefilter", "blob:none")
    output = tmp_path / "step-output"
    subprocess.run(
        ["bash", "-c", review_steps["Create a fresh review checkout directory"]["run"]],
        cwd=workspace,
        env=os.environ | {"GITHUB_WORKSPACE": str(workspace), "GITHUB_OUTPUT": str(output)},
        check=True,
        capture_output=True,
        text=True,
    )
    relative = output.read_text().strip().removeprefix("path=")
    fresh = workspace / relative
    assert fresh.is_dir() and not (fresh / ".git").exists()
    assert fresh.stat().st_mode & 0o777 == 0o755
    git(workspace, "clone", "--no-local", "--no-checkout", str(origin), str(fresh))
    git(fresh, "checkout", "--detach", head)
    result = verify_checkout(fresh, review_steps, base, head)
    assert result.returncode == 0, result.stderr
    assert f"Complete review diff verified: {merge_base}..{head}" in result.stdout
    assert git(fresh, "cat-file", "-p", old_blob) == "# original compile implementation"


def test_missing_historical_blob_stops_review(tmp_path, review_history, review_steps):
    """Commit presence and current source cannot pass the complete-object gate."""
    _, base, head, _, _ = review_history
    checkout = tmp_path / "incomplete-checkout"
    damaged_checkout(checkout, review_history)
    result = verify_checkout(checkout, review_steps, base, head)
    assert result.returncode != 0
    assert "Complete review diff verified" not in result.stdout


def test_partial_clone_stops_review(tmp_path, review_history, review_steps):
    """Reject partial-clone metadata even when the immediate diff is readable."""
    origin, base, head, _, _ = review_history
    checkout = tmp_path / "partial-checkout"
    git(tmp_path, "clone", "--no-local", str(origin), str(checkout))
    git(checkout, "checkout", "--detach", head)
    git(checkout, "config", "remote.origin.promisor", "true")
    git(checkout, "config", "remote.origin.partialclonefilter", "blob:none")
    result = verify_checkout(checkout, review_steps, base, head)
    assert result.returncode != 0
    assert "Review checkout must not be a partial clone" in result.stderr


def test_preparation_and_container_use_fresh_checkout(review_steps):
    """The validated repository must be the one mounted read-only for review."""
    checkout = review_steps["Checkout PR head"]["with"]
    verification = review_steps["Fetch and verify complete review objects"]
    container = review_steps["Review in an isolated container"]
    assert checkout["path"] == verification["working-directory"] == container["working-directory"]
    assert checkout["fetch-depth"] == 0 and checkout["filter"] == ""
    assert checkout["persist-credentials"] is False
    names = list(review_steps)
    assert names.index("Fetch and verify complete review objects") < names.index(
        "Review in an isolated container"
    )
    assert "src=$PWD,dst=/workspace,readonly" in container["run"]


def test_gemini_workflow_resumes_only_a_validated_pr_session(tmp_path, review_history, monkeypatch, capsys):
    """Use real Git/launcher arguments and native envelopes; substitute only GitHub and the index volume."""
    origin, base, head, merge_base, _ = review_history
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / ".github/scripts"))
    driver = importlib.import_module("run_gemini_review")
    job = yaml.safe_load((root / ".github/workflows/ai-review.yml").read_text())["jobs"]["gemini"]
    assert job["timeout-minutes"] == job["steps"][0]["env"]["JOB_TIMEOUT_MINUTES"] == 50
    steps = {step.get("id"): step for step in job["steps"]}
    prepare = steps["workspace"]["run"]
    remove = job["steps"][-1]["run"]
    model = "gemini-4-hydrogen-medium"
    effort = "medium"
    assert f"run_gemini_review.py review --model {model} --effort {effort}" in steps["model"]["run"]
    remote = tmp_path / "owner/repo.git"
    remote.parent.mkdir()
    git(tmp_path, "clone", "--bare", str(origin), str(remote))
    for name, value in {
        "GITHUB_SERVER_URL": tmp_path.as_uri(),
        "GITHUB_REPOSITORY": "owner/repo",
        "GH_REPO": "owner/repo",
        "REPOSITORY_ID": "42",
        "GITHUB_REPOSITORY_ID": "42",
        "GITHUB_RUN_ID": "111",
        "GITHUB_RUN_ATTEMPT": "2",
        "GEMINI_JOB_DEADLINE": str(int(driver.time.time()) + job["timeout-minutes"] * 60),
        "PR_NUMBER": "12",
        "RUNNER_TEMP": str(tmp_path),
        "BASE_SHA": base,
        "HEAD_SHA": head,
        "HOME": str(tmp_path / "home"),
        "GH_TOKEN": "host-only",
        "GITHUB_TOKEN": "host-only",
        "ACTIONS_RUNTIME_TOKEN": "host-only",
        "GITHUB_OUTPUT": str(tmp_path / "outputs"),
    }.items():
        monkeypatch.setenv(name, value)
    snapshot = tmp_path / "ai-review-context/discussion.json"
    snapshot.parent.mkdir()
    snapshot.write_text(
        json.dumps(
            {
                "repository": "owner/repo",
                "number": 12,
                "base": base,
                "head": head,
                "base_ref": "main",
                "body": "review context",
            }
        )
    )
    session_id = "12345678-1234-1234-1234-123456789abc"
    record = tmp_path / "native.json"
    args_file = tmp_path / "arguments"
    valid = {"verdict": "pass", "summary": "Examined all changes.", "findings": []}
    native = {"status": "SUCCESS", "conversation_id": session_id, "structured_output": valid}
    record.write_text(json.dumps(native))
    launcher = Path.home() / ".local/share/pypto-gemini-review/run"
    launcher.parent.mkdir(parents=True)
    launcher.write_text(
        "#!/bin/bash\nset -eu\n"
        'test -z "${GH_TOKEN-}${GITHUB_TOKEN-}${ACTIONS_RUNTIME_TOKEN-}${GITHUB_OUTPUT-}"\n'
        f'printf "%s\\n" "$@" >"{args_file}"\n'
        f'cp "{record}" "${{@: -1}}/result.json"\n'
    )
    launcher.chmod(0o755)
    saved = {}

    def checkpoint(name, session=None):
        assert name == "pypto-gemini-sessions-42-12-index"
        if session is not None:
            if turn == "write_error":
                raise subprocess.CalledProcessError(1, ["docker", "private command"], stderr="private error")
            saved[name] = session
        return saved.get(name, "")

    def authorize(repo, number, repo_id, mode, sha, *, provider):
        assert (repo, number, repo_id, mode, sha, provider) == (
            "owner/repo",
            "12",
            "42",
            "review",
            head,
            "gemini",
        )
        return "ready"

    monkeypatch.setattr(driver, "reconcile", lambda *args, **kwargs: None)
    monkeypatch.setattr(driver, "checkpoint", checkpoint)
    monkeypatch.setattr(driver, "manage_session", authorize)
    for turn in ("new", "resume", "write_error", "wrong_id", "failed_result"):
        subprocess.run(["bash", "-c", prepare], check=True, capture_output=True)
        workdir = Path((tmp_path / "outputs").read_text().splitlines()[-1].removeprefix("path="))
        inputs = workdir / "input"
        assert (inputs / "pr.diff").read_text().strip() == git(origin, "diff", "--binary", merge_base, head)
        assert git(inputs / "workspace", "rev-parse", "HEAD") == head
        assert (inputs / "workspace/python/pypto/ir/compile.py").is_file()
        if turn == "write_error":
            capsys.readouterr()
            with pytest.raises(subprocess.CalledProcessError) as failure:
                driver.review(workdir, model, effort)
            log = capsys.readouterr().err
            assert failure.value.returncode == 1
            assert "host launcher exited status=0" in log and "checkpoint write failed status=1" in log
            assert "private command" not in log and "private error" not in log
        elif turn == "wrong_id":
            record.write_text(
                json.dumps(dict(native, conversation_id="aaaaaaaa-1234-1234-1234-123456789abc"))
            )
            with pytest.raises(ValueError, match="requested conversation"):
                driver.review(workdir, model, effort)
            assert not (workdir / "response.txt").exists()
        elif turn == "failed_result":
            record.write_text(json.dumps(dict(native, status="ERROR")))
            with pytest.raises(ValueError, match="did not complete"):
                driver.review(workdir, model, effort)
            assert not (workdir / "response.txt").exists()
        else:
            assert driver.review(workdir, model, effort)
            assert json.loads((workdir / "response.txt").read_text()) == valid
        args = args_file.read_text().splitlines()
        assert args[:7] == [
            "review-session",
            "--model",
            model,
            "--effort",
            effort,
            "--session-volume",
            "pypto-gemini-sessions-42-12",
        ]
        assert args[7:9] == ["--print-timeout", "20m"]
        assert args[9:-2] == ([] if turn == "new" else ["--conversation", session_id])
        assert saved == {"pypto-gemini-sessions-42-12-index": session_id}
        assert (inputs / "discussion.json").read_bytes() == snapshot.read_bytes()
        assert (inputs / "schema.json").read_bytes() == (root / ".github/ai-review-schema.json").read_bytes()
        assert "review-discussion.json" in (inputs / "prompt.txt").read_text()
        subprocess.run(["bash", "-c", remove], check=True, env=os.environ | {"REVIEW_DIR": str(workdir)})
        assert not workdir.exists()


def test_gemini_reports_lock_and_process_phases_while_the_launcher_is_running(tmp_path):
    scripts = Path(__file__).resolve().parents[3] / ".github/scripts"
    state = tmp_path / ".local/state/pypto-gemini-review"
    (state / "diagnostics/42/111/2/call-1").mkdir(parents=True)
    pr_locks = state / "pr-locks"
    pr_locks.mkdir(mode=0o700)
    launcher = tmp_path / ".local/share/pypto-gemini-review/run"
    launcher.parent.mkdir(parents=True)
    launcher.write_text(
        """#!/bin/sh
set -eu
timing="$HOME/.local/state/pypto-gemini-review/diagnostics/42/111/2/call-1/timing.json"
echo '{"agy_started_at":"2026-11-30T08:00:01Z","agy_finished_at":"private detail"}' > "$timing.tmp"
mv "$timing.tmp" "$timing"
echo "private detail" >&2
read -r release < "$HOME/release"
cat > "$timing.tmp" <<'TIMING'
{"agy_started_at":"2026-11-30T08:00:01Z","agy_finished_at":"2026-11-30T08:00:05.123456Z"}
TIMING
mv "$timing.tmp" "$timing"
exit 3
"""
    )
    launcher.chmod(0o755)
    gate = tmp_path / "release"
    os.mkfifo(gate)
    entry = """
import subprocess, sys
import run_gemini_review as driver
def review(*args, session_lock_fd):
    driver.launch(["review-session"], attempt=1, session_lock_fd=session_lock_fd)
driver.review = review
try:
    driver.main()
except subprocess.CalledProcessError as error:
    sys.exit(error.returncode)
"""
    env = os.environ | {
        "HOME": str(tmp_path),
        "PYTHONPATH": str(scripts),
        "REPOSITORY_ID": "42",
        "PR_NUMBER": "12",
        "GITHUB_REPOSITORY_ID": "42",
        "GITHUB_RUN_ID": "111",
        "GITHUB_RUN_ATTEMPT": "2",
    }
    with (
        (pr_locks / "42-12.lock").open("w") as lock,
        os.fdopen(os.open(gate, os.O_RDWR), "w", buffering=1) as release,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX)
        with subprocess.Popen(
            [sys.executable, "-c", entry, "review", "--model", "test", "--effort", "high", str(tmp_path)],
            env=env,
            bufsize=0,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ) as process:
            stream = process.stdout
            assert stream is not None

            def next_phase(expected):
                assert select.select([stream], [], [], 10)[0], expected
                assert expected in stream.readline().decode()

            try:
                next_phase("review waiting for PR session lock")
                fcntl.flock(lock, fcntl.LOCK_UN)
                next_phase("review acquired transaction lock")
                next_phase("call 1 starting host launcher")
                next_phase("call 1 agy_started_at=2026-11-30T08:00:01Z")
                assert process.poll() is None
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
                release.write("go\n")
            output = process.communicate(timeout=10)[0].decode()
    assert process.returncode == 3
    assert "agy_finished_at=2026-11-30T08:00:05.123456Z" in output
    assert "call 1 host launcher exited status=3 elapsed=" in output
    assert "private detail" not in output and "agy_started_at" not in output


def test_gemini_does_not_launch_when_the_first_call_will_not_fit(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / ".github/scripts"))
    driver = importlib.import_module("run_gemini_review")
    monkeypatch.setenv("GEMINI_JOB_DEADLINE", str(1000 + 31 * 60 - 1))
    monkeypatch.setattr(driver.time, "time", lambda: 1000)
    with pytest.raises(driver.ReviewResultError, match="Insufficient Gemini job time for the first call"):
        driver.run_review_turn(tmp_path, ["review-session"], "")
    assert not (tmp_path / "attempt-1").exists()


@pytest.mark.parametrize(
    ("fields", "detail"),
    [
        ({}, "field=$ reason=missing_field expected=structured_output object actual=missing"),
        ({"structured_output": None}, "field=$ reason=wrong_type expected=object actual=null"),
        (
            {"structured_output": "private model text"},
            "field=$ reason=wrong_type expected=object actual=string",
        ),
        (
            {"structured_output": {"verdict": "pass", "summary": " \t", "findings": []}},
            "field=$.summary reason=blank_string expected=non-blank string actual=string",
        ),
        (
            {"structured_output": {"verdict": "findings", "summary": "private", "findings": []}},
            "field=$.findings reason=verdict_mismatch "
            "expected=non-empty array for findings actual=array(length=0)",
        ),
        (
            {"structured_output": {"verdict": "private model text", "summary": "private", "findings": []}},
            "field=$.verdict reason=invalid_verdict expected=pass, findings or incomplete actual=string",
        ),
        (
            {
                "structured_output": {
                    "verdict": "pass",
                    "summary": "private",
                    "findings": [],
                    "private field": 1,
                }
            },
            "field=$ reason=unexpected_field expected=only verdict, summary, findings actual=object",
        ),
        (
            {
                "structured_output": {
                    "verdict": "findings",
                    "summary": "private",
                    "findings": [{"title": "private", "body": "private"}, {"title": "private", "body": True}],
                }
            },
            "field=$.findings[1].body reason=wrong_type expected=string actual=boolean",
        ),
    ],
)
def test_gemini_reports_the_first_format_error_without_model_content(tmp_path, monkeypatch, fields, detail):
    scripts = Path(__file__).resolve().parents[3] / ".github/scripts"
    monkeypatch.syspath_prepend(str(scripts))
    driver = importlib.import_module("run_gemini_review")
    path = tmp_path / "result.json"
    session = "12345678-1234-1234-1234-123456789abc"
    path.write_text(json.dumps({"status": "SUCCESS", "conversation_id": session, **fields}))
    with pytest.raises(driver.ReviewResultError) as failure:
        driver.extract_result(path, session)
    assert str(failure.value) == f"Gemini structured output failed review validation: {detail}"


@pytest.mark.parametrize(
    ("scenario", "exit_code", "expected_calls"),
    [
        ("transient", 3, 2),
        ("transient", 0, 2),
        ("timeout", 3, 1),
        ("nonretryable", 3, 1),
        ("low_budget", 3, 1),
        ("late_wakeup", 3, 1),
        ("no_summary", 3, 1),
        ("invalid_output", 0, 1),
        ("persistent", 3, 2),
    ],
)
def test_gemini_retries_only_a_budgeted_transient_failure(
    tmp_path, monkeypatch, capsys, scenario, exit_code, expected_calls
):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / ".github/scripts"))
    driver = importlib.import_module("run_gemini_review")
    monkeypatch.setenv("HOME", str(tmp_path))
    for key, value in (("GITHUB_REPOSITORY_ID", "42"), ("GITHUB_RUN_ID", "111"), ("GITHUB_RUN_ATTEMPT", "2")):
        monkeypatch.setenv(key, value)
    now = 1000
    remaining = 31 * 60 if scenario == "low_budget" else 31 * 60 + 10
    monkeypatch.setenv("GEMINI_JOB_DEADLINE", str(now + remaining))
    monkeypatch.setattr(driver.time, "time", lambda: now)
    sleeps = []

    def sleep(delay):
        nonlocal now
        sleeps.append(delay)
        now += delay
        if scenario == "late_wakeup":
            now += 1

    monkeypatch.setattr(driver.time, "sleep", sleep)
    calls = []
    session = "12345678-1234-1234-1234-123456789abc"
    valid = {"verdict": "pass", "summary": "Reviewed.", "findings": []}

    def launch(args, *, attempt, session_lock_fd):
        output = Path(args[-1])
        calls.append(output.name)
        assert attempt == len(calls)
        assert session_lock_fd == held_fd
        if len(calls) == 2 and scenario != "persistent":
            (output / "result.json").write_text(
                json.dumps({"status": "SUCCESS", "conversation_id": session, "structured_output": valid})
            )
            return
        if scenario != "no_summary":
            directory = (
                tmp_path / ".local/state/pypto-gemini-review/diagnostics/42/111/2" / f"call-{len(calls)}"
            )
            directory.mkdir(parents=True)
            (directory / "summary.json").write_text(
                json.dumps(
                    {
                        "exit_code": exit_code,
                        "status": "ERROR",
                        "print_timeout": scenario == "timeout",
                        "agy_errors": [
                            {
                                "codes": {"status": "UNAVAILABLE", "detail": "private diagnostic"},
                                "retryable": scenario != "nonretryable",
                                "message": "private diagnostic",
                            }
                        ],
                    }
                )
            )
        if exit_code:
            raise subprocess.CalledProcessError(exit_code, args)
        result = {"status": "ERROR"}
        if scenario == "invalid_output":
            result = {
                "status": "SUCCESS",
                "conversation_id": session,
                "structured_output": {"private diagnostic": 1},
            }
        (output / "result.json").write_text(json.dumps(result))

    monkeypatch.setattr(driver, "launch", launch)
    with driver.review_lock(tmp_path, "pypto-gemini-sessions-42-12") as held_fd:
        if scenario == "transient":
            saved, text = driver.run_review_turn(tmp_path, ["review-session"], "", session_lock_fd=held_fd)
            assert saved == session and json.loads(text) == valid
        else:
            with pytest.raises((subprocess.CalledProcessError, driver.ReviewResultError)) as failure:
                driver.run_review_turn(tmp_path, ["review-session"], "", session_lock_fd=held_fd)
            if exit_code:
                assert failure.value.returncode == exit_code
            if scenario == "invalid_output":
                assert "field=$.verdict reason=missing_field" in str(failure.value)
                assert "private diagnostic" not in str(failure.value)
    assert len(calls) == expected_calls
    assert sleeps == ([10] if expected_calls == 2 or scenario == "late_wakeup" else [])
    log = capsys.readouterr().err
    assert "private diagnostic" not in log
    if scenario in {"low_budget", "late_wakeup"}:
        assert "Insufficient Gemini job time for a second call" in log
    assert ("diagnostics unavailable" if scenario == "no_summary" else "UNAVAILABLE") in log


@pytest.mark.parametrize(
    ("message", "delays"),
    [
        ("error: RPC failed; curl 92 HTTP/2 stream was not closed cleanly", ["5", "15"]),
        ("fatal: remote error: upload-pack: not our ref", []),
    ],
)
def test_gemini_source_fetch_retries_transport_errors_only(tmp_path, message, delays):
    root = Path(__file__).resolve().parents[3]
    job = yaml.safe_load((root / ".github/workflows/ai-review.yml").read_text())["jobs"]["gemini"]
    step = next(step for step in job["steps"] if step.get("id") == "workspace")
    shim = """
git() {
  if [[ " $* " == *" fetch "* ]]; then
    echo "$FETCH_ERROR" >&2
    return 128
  fi
  command git "$@"
}
sleep() { echo "$1" >> "$RUNNER_TEMP/delays"; }
"""
    env = os.environ | {
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_OUTPUT": str(tmp_path / "output"),
        "FETCH_ERROR": message,
        "GITHUB_SERVER_URL": "file:///unused",
        "GITHUB_REPOSITORY": "owner/repo",
        "BASE_SHA": "a",
        "HEAD_SHA": "b",
    }
    rc = subprocess.run(["bash", "-c", shim + step["run"]], env=env, capture_output=True, check=False)
    assert rc.returncode == 128
    waits = tmp_path / "delays"
    assert (waits.read_text().splitlines() if waits.exists() else []) == delays


def test_gemini_auth_maintenance_runs_without_pr_data(tmp_path):
    root = Path(__file__).resolve().parents[3]
    workflow = yaml.safe_load((root / ".github/workflows/ai-review-auth-maintenance.yml").read_text())
    step = workflow["jobs"]["gemini-auth-maintenance"]["steps"][-1]
    launcher = tmp_path / ".local/share/pypto-gemini-review/run"
    launcher.parent.mkdir(parents=True)
    launcher.write_text(
        "#!/bin/sh\nset -eu\n"
        'test "$#" = 3 && test "$1" = auth-maintenance && test "$2" = --model\n'
        'test -z "${GH_TOKEN-}${GITHUB_TOKEN-}${ACTIONS_RUNTIME_TOKEN-}" && test -z "$(ls -A)"\n'
        f'pwd > "{tmp_path}/refreshed"\n'
    )
    launcher.chmod(0o755)
    subprocess.run(
        ["bash", "-c", step["run"]],
        check=True,
        cwd=root,
        env=os.environ
        | {
            "HOME": str(tmp_path),
            "RUNNER_TEMP": str(tmp_path),
            "GH_TOKEN": "host-only",
            "GITHUB_TOKEN": "host-only",
            "ACTIONS_RUNTIME_TOKEN": "host-only",
        },
    )
    empty = Path((tmp_path / "refreshed").read_text().strip())
    assert empty.parent == tmp_path and not empty.exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
