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
from pathlib import Path
from tempfile import TemporaryDirectory

from cleanup_ai_review_resources import reconcile
from manage_ai_review_session import manage_session
from publish_ai_review import GEMINI_MARKER, MAX_BYTES, parse_review, unique_object

UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
POLICY = Path(__file__).resolve().parents[1]
PRINT_TIMEOUT = "20m"
# Allow the host's 21-minute deadline and three minutes for verification and cleanup.
MIN_RETRY_SECONDS = 24 * 60
RETRY_DELAY_SECONDS = 10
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


def report_diagnostics(attempt: int, launcher_exit: int) -> bool:
    """Log only public status codes. Retry only an explicitly retryable host-reported failure."""
    directory = Path.home() / ".local/state/pypto-gemini-review/diagnostics"
    try:
        for key in ("GITHUB_REPOSITORY_ID", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT"):
            value = os.environ[key]
            if not re.fullmatch(r"[0-9]+", value):
                raise ValueError
            directory /= value
        path = directory / f"call-{attempt}" / "summary.json"
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 * 1024:
            raise ValueError
        summary = json.loads(path.read_bytes(), object_pairs_hook=unique_object)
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


def launch(arguments: list[str], *, cwd: str | None = None) -> None:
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
    subprocess.run(
        [str(Path.home() / ".local/share/pypto-gemini-review/run"), *arguments],
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )


def checkpoint(index: str, session_id: str | None = None) -> str:
    """Only a trusted, offline helper can read or atomically replace this index."""
    script = "if test -e /index/id; then cat /index/id; fi"
    mount = f"type=volume,src={index},dst=/index,volume-nocopy"
    args = []
    if session_id is None:
        mount += ",readonly"
    else:
        if not UUID.fullmatch(session_id):
            raise ValueError("Invalid Gemini conversation ID")
        script = 'umask 077; printf "%s\\n" "$1" > /index/id.tmp && mv /index/id.tmp /index/id'
        args = ["sh", session_id]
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
    saved = result.stdout.rstrip("\n")
    if saved and not UUID.fullmatch(saved):
        raise ValueError("Invalid Gemini conversation checkpoint")
    return saved


def prepare_context(inputs: Path, discussion: Path, repo: str, number: str, base: str, head: str) -> None:
    """Bind the discussion and the workflow's trusted review policy to the fetched revision."""
    snapshot = json.loads(discussion.read_bytes(), object_pairs_hook=unique_object)
    if (
        snapshot["repository"],
        snapshot["number"],
        snapshot["base"],
        snapshot["head"],
        snapshot["base_ref"],
    ) != (repo, int(number), base, head, "main"):
        raise ValueError("Gemini discussion does not match the authorized PR revision")
    shutil.copyfile(discussion, inputs / "discussion.json")
    shutil.copyfile(POLICY / "ai-review-schema.json", inputs / "schema.json")
    policy = (POLICY / "ai-review-prompt.txt").read_text()
    (inputs / "prompt.txt").write_text(
        f"You are the Gemini reviewer ({GEMINI_MARKER}). Base {base}, head {head}. "
        "The complete diff is in /pr.diff and the read-only Git checkout is in /workspace.\n" + policy
    )
    for name in ("discussion.json", "schema.json", "prompt.txt"):
        (inputs / name).chmod(0o644)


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
        parse_review(text)
    except (ValueError, TypeError, KeyError, RecursionError):
        raise ReviewResultError("Gemini structured output failed review validation") from None
    return session_id, text


def run_review_turn(workdir: Path, arguments: list[str], previous: str) -> tuple[str, str]:
    attempt = 1
    while True:
        results = workdir / f"attempt-{attempt}"
        results.mkdir(mode=0o700)
        try:
            launch([*arguments, str(workdir / "input"), str(results)])
            return extract_result(results / "result.json", previous)
        except (subprocess.CalledProcessError, ReviewResultError) as error:
            code = error.returncode if isinstance(error, subprocess.CalledProcessError) else 0
            retryable = report_diagnostics(attempt, code)
            service_failure = isinstance(error, (subprocess.CalledProcessError, UnsuccessfulTurn))
            if attempt == 2 or not retryable or not service_failure:
                raise
            deadline = int(os.environ.get("GEMINI_JOB_DEADLINE", "0"))
            if deadline - time.time() < MIN_RETRY_SECONDS + RETRY_DELAY_SECONDS:
                print("Insufficient Gemini job time for a second call", file=sys.stderr)
                raise
            print("Retrying a transient Gemini failure in 10 seconds", file=sys.stderr)
            time.sleep(RETRY_DELAY_SECONDS)
            if deadline - time.time() < MIN_RETRY_SECONDS:
                raise
            attempt += 1


def review(workdir: Path, model: str, effort: str) -> bool:
    """Resume only this PR and record its ID after a complete schema-valid CLI turn."""
    repo, number, repo_id = (os.environ[k] for k in ("GH_REPO", "PR_NUMBER", "REPOSITORY_ID"))
    base, head = os.environ["BASE_SHA"], os.environ["HEAD_SHA"]
    reconcile(repo, repo_id, provider="gemini")
    if manage_session(repo, number, repo_id, "review", head, provider="gemini") == "skipped":
        return False
    volume = f"pypto-gemini-sessions-{repo_id}-{number}"
    previous = checkpoint(volume + "-index")
    inputs = workdir / "input"
    prepare_context(
        inputs,
        Path(os.environ["RUNNER_TEMP"]) / "ai-review-context/discussion.json",
        repo,
        number,
        base,
        head,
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
    if previous:
        arguments += ["--conversation", previous]
    session_id, text = run_review_turn(workdir, arguments, previous)
    (workdir / "response.txt").write_text(text, encoding="utf-8")
    checkpoint(volume + "-index", session_id)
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
    # Closing/reopening a PR and a review must observe the same volume generation.
    # The host launcher uses its own OAuth lock for login and credential refresh.
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(state / "ci.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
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
        elif review(args.workdir, args.model, args.effort):
            with Path(os.environ["GITHUB_OUTPUT"]).open("a") as outputs:
                outputs.write(f"artifact={args.workdir / 'response.txt'}\ncompleted=true\n")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        print(f"Gemini host command failed with status {error.returncode}", file=sys.stderr)
        sys.exit(error.returncode if error.returncode > 0 else 1)
    except ReviewResultError as error:
        sys.exit(str(error))
    except (OSError, KeyError, TypeError, ValueError, RecursionError):
        sys.exit("Gemini session, review result, or credential maintenance could not be verified")
