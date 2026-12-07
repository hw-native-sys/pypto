# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run the host-managed Gemini container with a PR-scoped, verified conversation checkpoint."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

from cleanup_ai_review_resources import reconcile
from gemini_review_locks import file_lock, review_lock
from manage_ai_review_session import manage_session
from publish_ai_review import GEMINI_MARKER, MAX_BYTES, ReviewFormatError, parse_review, unique_object

UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
SHA = re.compile(r"[0-9a-f]{40}")
POLICY = Path(__file__).resolve().parents[1]
PRINT_TIMEOUT = "20m"
# Reserve 21m for the host, 6m40s for uploads and backoff, 2m for Docker cleanup,
# and 1m20s for result verification and other overhead.
MIN_CALL_MINUTES = 31
RETRY_DELAY_SECONDS = 10
AGY_TIMESTAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?Z")
NATIVE_STATUSES = {"SUCCESS", "ERROR", "CANCELED", "INTERRUPTED", "INVALID", "WAITING", "RUNNING"}
GRPC_STATUSES = frozenset(
    "OK CANCELLED UNKNOWN INVALID_ARGUMENT DEADLINE_EXCEEDED NOT_FOUND ALREADY_EXISTS PERMISSION_DENIED "
    "RESOURCE_EXHAUSTED FAILED_PRECONDITION ABORTED OUT_OF_RANGE UNIMPLEMENTED INTERNAL UNAVAILABLE "
    "DATA_LOSS UNAUTHENTICATED".split()
)


class ReviewResultError(ValueError):
    """A fixed, public error message that contains no model output."""


class UnsuccessfulTurn(ReviewResultError):
    """The native envelope did not report a successful turn."""


def public_error_codes(codes: dict) -> list[str]:
    # The host can supply multiple codes. Arbitrary keys, messages and request IDs stay private.
    values = (str(value) for value in codes.values() if type(value) in (str, int))
    return sorted(
        {
            value
            for value in values
            if value in GRPC_STATUSES or re.fullmatch(r"[0-9]|1[0-6]|[1-5][0-9]{2}", value)
        }
    )


def read_call_record(attempt: int, name: str) -> dict:
    """Read a bounded record from this host-owned call directory."""
    directory = Path.home() / ".local/state/pypto-gemini-review/diagnostics"
    for key in ("GITHUB_REPOSITORY_ID", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT"):
        value = os.environ[key]
        if not re.fullmatch(r"[0-9]+", value):
            raise ValueError
        directory /= value
    path = directory / f"call-{attempt}" / name
    if path.is_symlink() or not path.is_file():
        raise ValueError
    with path.open("rb") as stream:
        data = stream.read(64 * 1024 + 1)
    if len(data) > 64 * 1024:
        raise ValueError
    record = json.loads(data, object_pairs_hook=unique_object)
    if not isinstance(record, dict):
        raise ValueError
    return record


def report_diagnostics(attempt: int, launcher_exit: int) -> bool:
    """Log only public status codes. Retry only an explicitly retryable host-reported failure."""
    try:
        summary = read_call_record(attempt, "summary.json")
        status, timeout, errors = summary["status"], summary["print_timeout"], summary["agy_errors"]
        host_exit = summary["exit_code"]
        if (
            type(host_exit) is not int
            or not -255 <= host_exit <= 255
            or type(timeout) is not bool
            or not isinstance(errors, list)
        ):
            raise ValueError
        retryable = (
            bool(errors)
            and not timeout
            and host_exit == launcher_exit
            and 0 <= launcher_exit < 128
            and (status == "ERROR" or (status is None and launcher_exit != 0))
        )
        status = status if status in NATIVE_STATUSES else "unknown"
        print(
            f"Gemini call {attempt}: launcher_exit={launcher_exit} host_exit={host_exit} "
            f"status={status} print_timeout={timeout}",
            file=sys.stderr,
        )
        for error in errors:
            codes = error["codes"]
            retry = error.get("retryable")
            if not isinstance(codes, dict):
                raise ValueError
            safe_codes = public_error_codes(codes)
            print(
                f"Gemini AGY_ERROR codes={','.join(safe_codes) or 'unknown'} "
                f"retryable={retry if type(retry) is bool else 'unknown'}",
                file=sys.stderr,
            )
            retryable = retryable and bool(safe_codes) and retry is True
        return retryable
    except (OSError, KeyError, TypeError, ValueError, RecursionError):
        print(
            f"Gemini call {attempt}: launcher_exit={launcher_exit}, diagnostics unavailable", file=sys.stderr
        )
        return False


def log_phase(message: str) -> None:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"{now} Gemini {message}", file=sys.stderr, flush=True)


@contextmanager
def host_phase(name: str) -> Iterator[None]:
    """Identify review setup and checkpoint failures without logging host commands."""
    start = time.monotonic()
    log_phase(f"{name} started")
    outcome = "did not finish"
    try:
        yield
        outcome = "finished"
    except subprocess.CalledProcessError as error:
        outcome = f"failed status={error.returncode}"
        raise
    except subprocess.TimeoutExpired:
        outcome = "timed out"
        raise
    finally:
        log_phase(f"{name} {outcome} elapsed={time.monotonic() - start:.1f}s")


def report_agy_timing(attempt: int, reported: dict[str, datetime]) -> None:
    """Report only timestamps actually observed by the trusted host, once per call."""
    if "agy_finished_at" in reported:
        return
    try:
        timing = read_call_record(attempt, "timing.json")
        for key in ("agy_started_at", "agy_finished_at"):
            value = timing.get(key)
            if not isinstance(value, str) or not AGY_TIMESTAMP.fullmatch(value):
                return
            fmt = "%Y-%m-%dT%H:%M:%S.%fZ" if "." in value else "%Y-%m-%dT%H:%M:%SZ"
            stamp = datetime.strptime(value, fmt)
            if key in reported:
                if stamp != reported[key]:
                    return
                continue
            if key == "agy_finished_at" and stamp < reported["agy_started_at"]:
                return
            reported[key] = stamp
            log_phase(f"call {attempt} {key}={stamp.isoformat()}Z")
    except (OSError, KeyError, TypeError, ValueError, RecursionError):
        return  # Timing is optional and never determines the review result.


def launch(
    arguments: list[str],
    *,
    cwd: str | None = None,
    attempt: int | None = None,
    session_lock_fd: int | None = None,
) -> None:
    """Keep Actions credentials and runner command files out of the host adapter."""
    allowed = (
        "HOME",
        "PATH",
        "USER",
        "LOGNAME",
        "LANG",
        "LC_ALL",
        "TMPDIR",
        "RUNNER_TEMP",
        "XDG_RUNTIME_DIR",
    )
    env = {key: os.environ[key] for key in allowed if key in os.environ}
    if arguments[0] == "review-session":
        # Resource ownership labels only, never the Actions command files or credentials.
        for key in ("GITHUB_REPOSITORY_ID", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT"):
            env[key] = os.environ[key]
    pass_fds = ()
    if session_lock_fd is not None:
        if arguments[0] != "review-session":
            raise ValueError("Only review-session accepts an inherited PR lock")
        arguments = [
            arguments[0],
            "--session-lock-fd",
            str(session_lock_fd),
            *arguments[1:],
        ]
        pass_fds = (session_lock_fd,)
    command = [str(Path.home() / ".local/share/pypto-gemini-review/run"), *arguments]
    started = time.monotonic()
    if attempt is not None:
        log_phase(f"call {attempt} starting host launcher")
    try:
        process = subprocess.Popen(
            command,
            pass_fds=pass_fds,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError as error:
        if attempt is not None:
            log_phase(f"call {attempt} could not start host launcher errno={error.errno}")
        raise
    with process:
        try:
            if attempt is None:
                process.wait()
            else:
                reported = {}
                while process.poll() is None:
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        report_agy_timing(attempt, reported)
                elapsed = time.monotonic() - started
                report_agy_timing(attempt, reported)
                log_phase(
                    f"call {attempt} host launcher exited status={process.returncode} "
                    f"elapsed={elapsed:.1f}s agy_events={len(reported)}/2"
                )
        except BaseException:
            process.kill()
            raise
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)


class ReviewCheckpoint(NamedTuple):
    session_id: str
    merge_base: str = ""
    head: str = ""


def checkpoint(index: str, update: ReviewCheckpoint | None = None) -> ReviewCheckpoint | None:
    """Keep Neon's native ID and last covered revision together outside the model container."""
    # Older drivers write only /index/id and cannot establish coverage under this policy.
    script = "if test -e /index/neon-round; then cat /index/neon-round; fi"
    mount = f"type=volume,src={index},dst=/index,volume-nocopy"
    args = []
    if update is None:
        mount += ",readonly"
    else:
        script = (
            'umask 077; printf "%s\\n" "$1" > /index/neon-round.tmp && '
            "mv /index/neon-round.tmp /index/neon-round"
        )
        args = ["sh", " ".join(update).rstrip()]
    result = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--user",
            "0:0",
            "--mount",
            mount,
            "--entrypoint",
            "/bin/sh",
            os.environ["GEMINI_REVIEW_IMAGE"],
            "-ec",
            script,
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    if update is not None:
        return update
    if not result.stdout:
        return None
    fields = result.stdout.rstrip("\n").split(" ")
    if (
        len(fields) not in (1, 3)
        or not UUID.fullmatch(fields[0])
        or not all(SHA.fullmatch(value) for value in fields[1:])
    ):
        raise ValueError("Invalid Gemini conversation checkpoint")
    return ReviewCheckpoint(*fields)


def prepare_context(
    inputs: Path,
    discussion: Path,
    repo: str,
    number: str,
    base: str,
    head: str,
    previous: ReviewCheckpoint | None,
) -> str:
    """Bind the discussion, diff and review mode to the authorized Git history."""
    snapshot = json.loads(discussion.read_bytes(), object_pairs_hook=unique_object)
    if (
        snapshot["repository"],
        snapshot["number"],
        snapshot["base"],
        snapshot["head"],
        snapshot["base_ref"],
    ) != (repo, int(number), base, head, "main"):
        raise ValueError("Gemini discussion does not match the authorized PR revision")
    git = ["git", "-C", str(inputs / "workspace")]
    merge_base = subprocess.check_output([*git, "merge-base", base, head], text=True).strip()
    start = merge_base
    mode = "Fresh review"
    if previous and previous.merge_base == merge_base:
        # A force-pushed head may no longer exist in this checkout. Fall back to the full PR.
        ancestor = subprocess.run(
            [*git, "merge-base", "--is-ancestor", previous.head, head], stderr=subprocess.DEVNULL, check=False
        )
        if ancestor.returncode == 0:
            start = previous.head
            mode = "Resumed review"
    with (inputs / "pr.diff").open("wb") as diff:
        subprocess.run(
            [
                *git,
                "diff",
                "--no-color",
                "--no-ext-diff",
                "--no-textconv",
                "--binary",
                "--ignore-submodules=none",
                start,
                head,
            ],
            stdout=diff,
            check=True,
        )
    shutil.copyfile(discussion, inputs / "discussion.json")
    shutil.copyfile(POLICY / "ai-review-schema.json", inputs / "schema.json")
    policy = (POLICY / "ai-review-prompt.txt").read_text()
    (inputs / "prompt.txt").write_text(
        f"You are the Gemini reviewer ({GEMINI_MARKER}). {mode}. PR merge base {merge_base}, head {head}.\n"
        f"/pr.diff covers {start}..{head} for this round. The read-only Git checkout is in /workspace.\n"
        + policy
    )
    for name in ("discussion.json", "schema.json", "prompt.txt", "pr.diff"):
        (inputs / name).chmod(0o644)
    return merge_base


def extract_result(path: Path, previous: str) -> tuple[str, str]:
    """Accept only the successful native result for the requested conversation."""
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 1024 * 1024:
        raise ReviewResultError("Invalid Gemini result file")
    try:
        result = json.loads(path.read_bytes(), object_pairs_hook=unique_object)
    except (OSError, ValueError, RecursionError):
        raise ReviewResultError("Could not read a valid Gemini result JSON object") from None
    if not isinstance(result, dict):
        raise ReviewResultError("Invalid Gemini result envelope")
    if result.get("status") == "ERROR":
        raise UnsuccessfulTurn("Gemini did not complete its review")
    if result.get("status") != "SUCCESS":
        raise ReviewResultError("Gemini did not return a completed review status")
    session_id = result.get("conversation_id")
    if (
        not isinstance(session_id, str)
        or not UUID.fullmatch(session_id)
        or (previous and session_id != previous)
    ):
        raise ReviewResultError("Gemini did not return the requested conversation")
    try:
        text = json.dumps(result.get("structured_output"), ensure_ascii=False)
        size = len(text.encode())
    except (ValueError, RecursionError):
        raise ReviewResultError("Invalid Gemini structured output encoding") from None
    if size > MAX_BYTES:
        raise ReviewResultError("Gemini review exceeds the publication limit")
    try:
        if "structured_output" not in result:
            raise ReviewFormatError("$", "missing_field", "structured_output object")
        parse_review(text)
    except ReviewFormatError as error:
        raise ReviewResultError(f"Gemini structured output failed review validation: {error}") from None
    except (ValueError, TypeError, KeyError, RecursionError):
        raise ReviewResultError("Gemini structured output failed review validation") from None
    return session_id, text


def run_review_turn(
    workdir: Path,
    arguments: list[str],
    previous: str,
    *,
    session_lock_fd: int | None = None,
) -> tuple[str, str]:
    try:
        latest_start = int(os.environ["GEMINI_JOB_DEADLINE"]) - MIN_CALL_MINUTES * 60
    except (KeyError, ValueError):
        raise ReviewResultError("Missing or invalid Gemini job deadline") from None
    if time.time() > latest_start:
        raise ReviewResultError(
            f"Insufficient Gemini job time for the first call ({MIN_CALL_MINUTES} minutes required)"
        )
    attempt = 1
    while True:
        results = workdir / f"attempt-{attempt}"
        results.mkdir(mode=0o700)
        try:
            launch(
                [*arguments, str(workdir / "input"), str(results)],
                attempt=attempt,
                session_lock_fd=session_lock_fd,
            )
            return extract_result(results / "result.json", previous)
        except (subprocess.CalledProcessError, ReviewResultError) as error:
            code = error.returncode if isinstance(error, subprocess.CalledProcessError) else 0
            retryable = report_diagnostics(attempt, code)
            service_failure = isinstance(error, (subprocess.CalledProcessError, UnsuccessfulTurn))
            if attempt == 2 or not retryable or not service_failure:
                raise
            if time.time() + RETRY_DELAY_SECONDS <= latest_start:
                print(
                    f"Retrying a transient Gemini failure in {RETRY_DELAY_SECONDS} seconds",
                    file=sys.stderr,
                )
                time.sleep(RETRY_DELAY_SECONDS)
                if time.time() <= latest_start:
                    attempt += 1
                    continue
            print(
                f"Insufficient Gemini job time for a second call ({MIN_CALL_MINUTES} minutes required)",
                file=sys.stderr,
            )
            raise


def review(workdir: Path, model: str, effort: str, *, session_lock_fd: int | None = None) -> bool:
    """Resume only this PR and record its ID after a complete schema-valid CLI turn."""
    repo, number, repo_id = (os.environ[k] for k in ("GH_REPO", "PR_NUMBER", "REPOSITORY_ID"))
    base, head = os.environ["BASE_SHA"], os.environ["HEAD_SHA"]
    with host_phase("resource reconciliation"):
        reconcile(repo, repo_id, provider="gemini")
    with host_phase("PR session preparation"):
        if manage_session(repo, number, repo_id, "review", head, provider="gemini") == "skipped":
            return False
    volume = f"pypto-gemini-sessions-{repo_id}-{number}"
    with host_phase("checkpoint read"):
        previous = checkpoint(volume + "-index")
    inputs = workdir / "input"
    merge_base = prepare_context(
        inputs,
        Path(os.environ["RUNNER_TEMP"]) / "ai-review-context/discussion.json",
        repo,
        number,
        base,
        head,
        previous,
    )
    arguments = [
        "review-session",
        "--model",
        model,
        "--effort",
        effort,
        "--session-volume",
        volume,
        "--print-timeout",
        PRINT_TIMEOUT,
    ]
    conversation = previous.session_id if previous else ""
    if conversation:
        arguments += ["--conversation", conversation]
    session_id, text = run_review_turn(workdir, arguments, conversation, session_lock_fd=session_lock_fd)
    with host_phase("checkpoint write"):
        covered = ReviewCheckpoint(session_id, merge_base, head)
        if json.loads(text)["verdict"] == "incomplete":
            covered = ReviewCheckpoint(session_id)
        checkpoint(volume + "-index", covered)
    (workdir / "response.txt").write_text(text, encoding="utf-8")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    session = commands.add_parser("review")
    session.add_argument("--model", required=True)
    session.add_argument("--effort", required=True)
    session.add_argument("workdir", type=Path)
    commands.add_parser("cleanup")
    commands.add_parser("auth-maintenance").add_argument("--model", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    state = Path.home() / ".local/state/pypto-gemini-review"
    # Keep a shared legacy lock so old drivers still exclude these transactions.
    # New drivers serialize only a single PR, including cleanup and checkpoint writes.
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    with ExitStack() as locks:
        waiting = time.monotonic()
        session_lock_fd = None
        if args.command == "auth-maintenance":
            log_phase("auth-maintenance waiting for legacy compatibility lock")
            locks.enter_context(file_lock(state / "ci.lock", fcntl.LOCK_SH))
        else:
            volume = f"pypto-gemini-sessions-{os.environ['REPOSITORY_ID']}-{os.environ['PR_NUMBER']}"
            log_phase(f"{args.command} waiting for PR session lock")
            session_lock_fd = locks.enter_context(review_lock(state, volume))
        log_phase(f"{args.command} acquired transaction lock after {time.monotonic() - waiting:.1f}s")
        if args.command == "cleanup":
            reconcile(os.environ["GH_REPO"], os.environ["REPOSITORY_ID"], provider="gemini")
            print(
                manage_session(
                    os.environ["GH_REPO"],
                    os.environ["PR_NUMBER"],
                    os.environ["REPOSITORY_ID"],
                    "cleanup",
                    provider="gemini",
                )
            )
        elif args.command == "auth-maintenance":
            with TemporaryDirectory(dir=os.environ.get("RUNNER_TEMP"), prefix="gemini-auth-") as empty:
                launch(["auth-maintenance", "--model", args.model], cwd=empty)
        elif review(args.workdir, args.model, args.effort, session_lock_fd=session_lock_fd):
            with Path(os.environ["GITHUB_OUTPUT"]).open("a") as outputs:
                outputs.write(f"artifact={args.workdir / 'response.txt'}\ncompleted=true\n")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        print(f"Gemini host command failed with status {error.returncode}", file=sys.stderr)
        sys.exit(error.returncode if error.returncode > 0 else 1)
    except subprocess.TimeoutExpired:
        sys.exit("Gemini host command timed out")
    except ReviewResultError as error:
        sys.exit(str(error))
    except (OSError, KeyError, TypeError, ValueError, RecursionError):
        sys.exit("Gemini session, review result, or credential maintenance could not be verified")
