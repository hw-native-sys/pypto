# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Authorize comment CI, pin test revisions, and publish a trusted full status.

Preparation and aggregation use the tested workflow revision. The command and
publisher on main verify GitHub metadata and the request binding without
executing PR files or downloading test artifacts.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path
from typing import Any

WORKFLOW = ".github/workflows/ci-full.yml"
LINT_WORKFLOW = ".github/workflows/ci.yml"
PR_WORKFLOW = ".github/workflows/ci-full-pr.yml"
# Old main dispatches keep their original workflow path during native reruns.
FULL_WORKFLOWS = {WORKFLOW, LINT_WORKFLOW}
FULL_TITLE = re.compile(
    r"CI full PR #([1-9][0-9]*) @([0-9a-f]{40}) "
    r"(?:base:([0-9a-f]{40})(?: request:([1-9][0-9]*-[1-9][0-9]*))?|merge:([0-9a-f]{40}))"
)
LINT_TITLE = re.compile(r"CI lint PR #([1-9][0-9]*) @([0-9a-f]{40}) base:([0-9a-f]{40})")
UNFINISHED = ("queued", "in_progress", "requested", "waiting", "pending")
REQUIRED = {
    "changes",
    "toolchain",
    "lint-gate",
    "unit-tests",
    "examples-tests",
    "codegen-tests",
    "system-tests",
    "system-tests-direct",
    "dist-system-tests",
    "pypto-lib-compile",
    "pypto-lib-model",
    "onboard-tests-a5",
    "system-tests-a5sim",
}
OPTIONAL = {"pre-commit", "clang-tidy"}
SERVING_RESULTS = {"serving-guard-a2a3": "a2a3-result", "serving-guard-a5": "a5-result"}
CONDITIONAL = {
    "docs-examples": "docs_changed",
    **dict.fromkeys(SERVING_RESULTS, "ptoas_version_changed"),
}
MERGE_WAIT_SECONDS = 60
MERGE_POLL_SECONDS = 5
RERUN_WAIT_SECONDS = 60
REBASE_BEHIND_LIMIT = 10


class UntrustedRunError(ValueError):
    """Reject unrelated runs without granting them permission to write statuses."""


class MergePendingError(ValueError):
    """The current PR snapshot and GitHub's test merge are not consistent yet."""


def api(path: str, payload: dict[str, Any] | None = None, *, method: str = "POST") -> Any:
    """Use gh's token handling and pass JSON through stdin, never the shell."""
    command = ["gh", "api", "-H", "X-GitHub-Api-Version: 2022-11-28", path]
    if payload is not None:
        command += ["--method", method, "--input", "-"]
    result = subprocess.run(
        command,
        input=json.dumps(payload) if payload is not None else None,
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(result.stdout) if result.stdout.strip() else None


def pages(path: str, key: str | None = None) -> list[dict[str, Any]]:
    """Fail closed rather than silently accept a truncated set of jobs or runs."""
    result: list[dict[str, Any]] = []
    separator = "&" if "?" in path else "?"
    # Filtered workflow-run searches stop at 1,000 results on the API side.
    # Do not treat the empty page after that cap as proof of completeness.
    page_limit = 10 if key == "workflow_runs" else 100
    for page in range(1, page_limit + 1):
        response = api(f"{path}{separator}per_page=100&page={page}")
        batch = response[key] if key else response
        result.extend(batch)
        if len(batch) < 100:
            return result
    raise ValueError("CI metadata exceeded the pagination limit")


def report(message: str) -> None:
    print(message)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(summary).open("a") as stream:
            stream.write(f"{message}\n\n")


def full_workflow(repo: str, run: dict[str, Any]) -> dict[str, Any]:
    """Verify a current or legacy full workflow, never an arbitrary path or ID."""
    if run.get("path") not in FULL_WORKFLOWS | {PR_WORKFLOW}:
        raise UntrustedRunError("Full CI result did not originate from the trusted workflow")
    workflow = api(f"repos/{repo}/actions/workflows/{Path(run['path']).name}")
    if workflow["id"] != run["workflow_id"]:
        raise UntrustedRunError("Full CI result did not originate from the trusted workflow")
    return workflow


def newer_run(candidate: dict[str, Any], run: dict[str, Any]) -> bool:
    """Workflow-local sequence numbers cannot order runs across the split."""
    if candidate["workflow_id"] == run["workflow_id"]:
        return candidate["run_number"] > run["run_number"]
    # Compare original creation times, not updated_at (which changes on rerun).
    # Unique run IDs break ties between requests created in the same second.
    created = datetime.strptime(candidate["created_at"], "%Y-%m-%dT%H:%M:%SZ")
    previous = datetime.strptime(run["created_at"], "%Y-%m-%dT%H:%M:%SZ")
    return (created, candidate["id"]) > (previous, run["id"])


def newer_request_exists(repo: str, number: int, head: str, run: dict[str, Any]) -> bool:
    """Order historical main dispatches, including across tested bases."""
    path = (
        f"repos/{repo}/actions/runs?event=workflow_dispatch&branch=main"
        f"&created=>={run['created_at']}&per_page=100"
    )
    for page in range(1, 11):
        batch = api(f"{path}&page={page}")["workflow_runs"]
        for candidate in batch:
            match = FULL_TITLE.fullmatch(candidate.get("display_title", ""))
            if (
                match
                and int(match[1]) == number
                and match[2] == head
                and candidate.get("head_branch") == "main"
                and candidate.get("path") in FULL_WORKFLOWS
                and newer_run(candidate, run)
            ):
                if candidate["path"] == run["path"]:
                    if candidate["workflow_id"] != run["workflow_id"]:
                        continue
                else:
                    full_workflow(repo, candidate)
                return True
        if len(batch) < 100:
            return False
    raise ValueError("Recent CI requests exceeded the pagination limit")


def newer_status_exists(repo: str, number: int, head: str, run: dict[str, Any]) -> bool:
    """Preserve pending commands or newer writers without searching run history."""
    if run.get("path") == PR_WORKFLOW:
        # An automatic PR run cannot claim a gate by choosing a run title or
        # job name. Only CI Command binds a run ID to this head before rerun.
        return not owns_pr_attempt(repo, pr_full_status(repo, head), run["id"], run["run_attempt"])
    statuses = pages(f"repos/{repo}/commits/{head}/status", "statuses")
    status = next((status for status in statuses if status["context"] == "ci/full"), None)
    if not status:
        return False
    if (
        status.get("state") == "pending"
        and status.get("target_url") == f"https://github.com/{repo}/pull/{number}"
    ):
        marker = re.fullmatch(
            r"Full CI requested; waiting for dispatch(?: \(request ([1-9][0-9]*-[1-9][0-9]*)\))?",
            status.get("description") or "",
        )
        if marker:
            source = FULL_TITLE.fullmatch(run.get("display_title") or "")
            # A lost dispatch response or binding write must not strand the
            # accepted run. Only that command attempt can recover its marker;
            # legacy markers have no identity and remain protected.
            return not (source and marker[1] and source[4] == marker[1])
    target = re.fullmatch(
        rf"https://github\.com/{re.escape(repo)}/actions/runs/([1-9][0-9]*)(?:/attempts/([1-9][0-9]*))?",
        status.get("target_url") or "",
    )
    if not target:
        return False
    candidate_path = f"repos/{repo}/actions/runs/{target[1]}"
    same_run = int(target[1]) == run["id"]
    if same_run:
        if target[2] is None or int(target[2]) <= run["run_attempt"]:
            return False
        # A delayed event can predate a completed native rerun. Verify the
        # exact published attempt independently of the failed live-run lookup;
        # the status URL alone cannot establish a newer trusted writer.
        candidate_path += f"/attempts/{target[2]}"
    candidate = api(candidate_path)
    if candidate.get("path") == PR_WORKFLOW:
        match = FULL_TITLE.fullmatch(candidate.get("display_title") or "")
        if (
            match
            and int(match[1]) == number
            and match[2] == head
            and candidate.get("head_sha") == head
            and candidate.get("event") == "pull_request"
            and candidate.get("repository", {}).get("id") == run["repository"]["id"]
            and candidate.get("id") == int(target[1])
            and (pr_full_status(repo, head) or {}).get("id") == status["id"]
        ):
            full_workflow(repo, candidate)
            return True
        return False
    if same_run and (
        candidate.get("id") != run["id"]
        or candidate.get("run_attempt") != int(target[2])
        or candidate.get("run_number") != run["run_number"]
        or candidate.get("display_title") != run["display_title"]
        or candidate.get("path") != run["path"]
        or candidate.get("repository", {}).get("full_name") != repo
        or candidate.get("repository", {}).get("id") != run["repository"]["id"]
        or candidate.get("head_repository", {}).get("id") != run["repository"]["id"]
    ):
        return False
    match = FULL_TITLE.fullmatch(candidate.get("display_title", ""))
    if not (
        match
        and int(match[1]) == number
        and match[2] == head
        and candidate.get("path") in FULL_WORKFLOWS
        and candidate.get("repository", {}).get("full_name") == repo
        and candidate.get("repository", {}).get("id") == run["repository"]["id"]
        and candidate.get("head_repository", {}).get("id") == run["repository"]["id"]
        and candidate["event"] == "workflow_dispatch"
        and candidate["head_branch"] == "main"
        and (same_run or newer_run(candidate, run))
    ):
        return False
    # Same-workflow ownership remains verifiable from the trusted source even
    # when the workflow lookup itself is the API call that failed publication.
    if candidate["path"] == run["path"]:
        return candidate["workflow_id"] == run["workflow_id"]
    full_workflow(repo, candidate)
    return True


def output(values: dict[str, str]) -> None:
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as stream:
        for key, value in values.items():
            if "\n" in value or "\r" in value:
                raise ValueError(f"Multiline output is not allowed: {key}")
            stream.write(f"{key}={value}\n")


def sha(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError("Expected a full lowercase commit SHA")
    return value


def pull(repo: str, number: int) -> dict[str, Any]:
    pr = api(f"repos/{repo}/pulls/{number}")
    if (
        pr["state"] != "open"
        or pr["base"]["ref"] != "main"
        or pr["base"]["repo"]["full_name"] != repo
        or not pr["head"]["repo"]
    ):
        raise ValueError("CI commands require an open PR targeting this repository's main branch")
    return pr


def current_base(repo: str) -> str:
    """Read the live target ref; a PR's base.sha can lag behind main indefinitely."""
    ref = api(f"repos/{repo}/git/ref/heads/main")
    if ref.get("ref") != "refs/heads/main" or ref.get("object", {}).get("type") != "commit":
        raise ValueError("Expected main to resolve to a commit")
    return sha(ref["object"]["sha"])


def verify_branch_freshness(repo: str, head: str, base: str) -> None:
    """Limit missing main commits, not PR-owned commits or the age of PR metadata."""
    # Compare immutable revisions in this direction: behind_by counts commits
    # reachable from main but absent from the PR, including for fork PRs. The
    # summary count is independent of the paginated head-only commit list.
    comparison = api(f"repos/{repo}/compare/{sha(base)}...{sha(head)}?per_page=1")
    behind = comparison.get("behind_by")
    if type(behind) is not int or behind < 0:
        raise ValueError("Cannot determine how many commits the PR is behind main")
    if behind > REBASE_BEHIND_LIMIT:
        raise ValueError(
            f"PR is {behind} commits behind main (must be at most {REBASE_BEHIND_LIMIT}); "
            "rebase onto the latest main, wait for lint to pass, then post /ci full again"
        )


def verify_merge(repo: str, pr: dict[str, Any], head: str, base: str | None, merge: str) -> str:
    """Select an eligible merge base, or verify an already pinned one."""
    for value in (head, merge):
        sha(value)
    if base is not None:
        sha(base)
    if pr["head"]["sha"] != head:
        raise ValueError("PR changed; post /ci full again for the new revision")
    if pr.get("mergeable") is False:
        raise ValueError("PR has merge conflicts; rebase and post /ci full again")
    if pr.get("mergeable") is not True:
        raise MergePendingError("GitHub has not confirmed PR mergeability yet")
    if pr.get("merge_commit_sha") != merge:
        raise ValueError("merge_sha is not the PR's current test merge; post /ci full again")
    return verify_snapshot(repo, head, base, merge)


def verify_snapshot(repo: str, head: str, base: str | None, merge: str) -> str:
    """A PR rerun retains its original merge even if GitHub has since refreshed the PR ref."""
    commit = api(f"repos/{repo}/git/commits/{merge}")
    parents = [parent["sha"] for parent in commit["parents"]]
    if len(parents) != 2 or parents[1] != head or (base is not None and parents[0] != base):
        raise MergePendingError("Test merge does not have the authorized base and head parents")
    tested_base = sha(parents[0])
    verify_result_freshness(repo, head, tested_base)
    return tested_base


def verify_result_freshness(repo: str, head: str, tested_base: str) -> None:
    """Apply the admission limit to results while rejecting rewritten base history."""
    base = current_base(repo)
    verify_branch_freshness(repo, head, base)
    verify_tested_base(repo, tested_base, base, "/ci full")


def verify_tested_base(repo: str, tested_base: str, live_base: str, command: str) -> None:
    """Accept the actual merge parent if it is within the CI window on main."""
    if tested_base == live_base:
        return
    comparison = api(f"repos/{repo}/compare/{sha(tested_base)}...{live_base}?per_page=1")
    if comparison.get("merge_base_commit", {}).get("sha") != tested_base:
        raise ValueError(f"main no longer contains the tested base; rebase and post {command} again")
    behind = comparison.get("ahead_by")
    if type(behind) is not int or behind < 0:
        raise ValueError("Cannot determine how many commits the tested base is behind main")
    if behind > REBASE_BEHIND_LIMIT:
        raise ValueError(
            f"Tested base is {behind} commits behind main (must be at most {REBASE_BEHIND_LIMIT}); "
            f"rebase onto the latest main, wait for lint, and post {command} again"
        )


def unfinished_request_exists(repo: str, title: str, start: datetime, end: datetime) -> bool:
    """Scan status-independent time ranges; split ranges at the API search cap."""
    if start > end:
        raise ValueError("PR creation time is later than the duplicate-check cutoff")
    windows = [(start, end)]
    while windows:
        lower, upper = windows.pop()
        created = f"{lower:%Y-%m-%dT%H:%M:%SZ}..{upper:%Y-%m-%dT%H:%M:%SZ}"
        path = f"repos/{repo}/actions/runs?event=workflow_dispatch&branch=main&created={created}&per_page=100"
        for page in range(1, 11):
            runs = api(f"{path}&page={page}")["workflow_runs"]
            if any(
                re.sub(r" request:[1-9][0-9]*-[1-9][0-9]*$", "", run.get("display_title") or "") == title
                and run.get("head_branch") == "main"
                and run.get("event") == "workflow_dispatch"
                and run.get("path") in FULL_WORKFLOWS
                and run["status"] in UNFINISHED
                for run in runs
            ):
                return True
            if len(runs) < 100:
                break
        else:
            # Never treat page 11 as evidence of completeness: filtered queries
            # stop at 1,000. Creation time is immutable across status transitions
            # and native reruns, so disjoint subranges preserve every candidate.
            if lower == upper:
                raise ValueError("Too many CI requests in one second; cannot verify duplicates")
            middle = lower + timedelta(seconds=int((upper - lower).total_seconds()) // 2)
            windows.extend(((lower, middle), (middle + timedelta(seconds=1), upper)))
    return False


def effective_jobs(repo: str, run: dict[str, Any]) -> list[dict[str, Any]]:
    """Overlay attempts by job name, preserving dependencies omitted by a rerun."""
    attempt = run["run_attempt"]
    if type(attempt) is not int or not 1 <= attempt <= 100:
        raise ValueError("Cannot reconstruct CI jobs: invalid or excessive attempt count")
    latest: dict[str, dict[str, Any]] = {}
    for number in range(1, attempt + 1):
        jobs = pages(f"repos/{repo}/actions/runs/{run['id']}/attempts/{number}/jobs", "jobs")
        names = [job["name"] for job in jobs]
        if len(set(names)) != len(names):
            raise ValueError("CI job names must be unique within an attempt")
        latest.update({job["name"]: job for job in jobs})
    return list(latest.values())


def matching_lint_run(repo: str, pr: dict[str, Any], command: str = "/ci full") -> dict[str, Any]:
    """Reuse the latest automatic run for this PR head across event base snapshots."""
    # PR metadata and separate pull_request events can name different bases for
    # the same head. Filtering by base can select a cancelled run over its newer
    # successful replacement, or hide a newer failure behind an old success.
    head = pr["head"]["sha"]
    workflow = api(f"repos/{repo}/actions/workflows/ci.yml")
    runs = pages(
        f"repos/{repo}/actions/workflows/ci.yml/runs?event=pull_request&head_sha={head}", "workflow_runs"
    )
    candidates = [
        run
        for run in runs
        if (match := LINT_TITLE.fullmatch(run.get("display_title") or ""))
        and int(match[1]) == pr["number"]
        and match[2] == head
        and run.get("event") == "pull_request"
        and run.get("path") == LINT_WORKFLOW
        and run.get("workflow_id") == workflow["id"]
        and run.get("head_sha") == head
        and run.get("repository", {}).get("full_name") == repo
        and run.get("head_repository", {}).get("id") == pr["head"]["repo"]["id"]
    ]
    base = current_base(repo)
    ancestry = {base: True}
    run = None
    for candidate in sorted(candidates, key=lambda item: item["run_number"], reverse=True):
        match = LINT_TITLE.fullmatch(candidate["display_title"])
        assert match is not None
        lint_base = match[3]
        if lint_base not in ancestry:
            comparison = api(f"repos/{repo}/compare/{lint_base}...{base}?per_page=1")
            ancestry[lint_base] = comparison.get("merge_base_commit", {}).get("sha") == lint_base
        if ancestry[lint_base]:
            run = candidate
            break
    if run is None:
        raise ValueError(f"No matching PR lint run; update the PR branch and wait for lint before {command}")
    # Wait for the attempt to finish so not-yet-indexed rerun jobs cannot make
    # an earlier success look reusable while that check is actually rerunning.
    if run["status"] != "completed":
        raise ValueError(f"PR lint run is still running; wait before {command}")
    jobs = effective_jobs(repo, run)
    for name in ("changes", "pre-commit", "clang-tidy"):
        selected = [job for job in jobs if job["name"] == name]
        if len(selected) != 1 or selected[0]["status"] != "completed":
            raise ValueError(f"PR lint job {name} is missing or still running; wait before {command}")
        result = selected[0]["conclusion"]
        if name == "clang-tidy" and result == "skipped":
            files = pages(f"repos/{repo}/pulls/{pr['number']}/files")
            # Match the workflow's docs-only exemption, including rename sources.
            # The PR files API caps at 3,000; never accept truncated classification.
            paths = [
                value
                for file in files
                for value in (file["filename"], file.get("previous_filename"))
                if value
            ]
            if (
                files
                and len(files) < 3000
                and all(
                    path.startswith("docs/") or path.endswith(".md") or path == "mkdocs.yml" for path in paths
                )
            ):
                continue
        if result != "success":
            raise ValueError(f"PR lint job {name} did not pass; fix or rerun lint before {command}")
    # The PR can add lint jobs beyond the required checks above.
    if run["conclusion"] != "success":
        raise ValueError(f"PR lint workflow did not pass; fix or rerun lint before {command}")
    report(f"Reusing lint from https://github.com/{repo}/actions/runs/{run['id']}")
    return run


def already_running_or_passed(repo: str, pr: dict[str, Any]) -> bool:
    """Honor a verified bound run before consulting eventually indexed history."""
    statuses = pages(f"repos/{repo}/commits/{pr['head']['sha']}/status", "statuses")
    status = next((item for item in statuses if item["context"] == "ci/full"), None)
    if status is None:
        return False
    target = re.fullmatch(
        rf"https://github\.com/{re.escape(repo)}/actions/runs/([1-9][0-9]*)/attempts/([1-9][0-9]*)",
        status.get("target_url") or "",
    )
    if not target:
        return False
    run = api(f"repos/{repo}/actions/runs/{target[1]}")
    match = FULL_TITLE.fullmatch(run.get("display_title") or "")
    if run.get("path") == PR_WORKFLOW:
        if not matches_pr_run(repo, pr, run) or run["id"] != int(target[1]):
            return False
        binding = pr_full_status(repo, pr["head"]["sha"])
        if binding is None or binding.get("target_url") != status["target_url"]:
            return False
        full_workflow(repo, run)
        if int(target[2]) == run["run_attempt"] + 1 and status["state"] == "pending":
            # The rerun POST may already have succeeded while GET still shows
            # the previous attempt. A command interrupted before the POST must
            # also become retryable without administrative intervention.
            created = datetime.strptime(binding["created_at"], "%Y-%m-%dT%H:%M:%SZ").replace(
                tzinfo=timezone.utc
            )
            return datetime.now(timezone.utc) - created < timedelta(seconds=RERUN_WAIT_SECONDS)
        if not owns_pr_attempt(repo, binding, run["id"], run["run_attempt"]):
            return False
        if run["status"] in UNFINISHED:
            return True
        if status["state"] != "success" or run["run_attempt"] != int(target[2]):
            return False
        assert match
        try:
            return completed_full_passed(repo, run, match)
        except ValueError:
            return False
    if (
        run.get("id") != int(target[1])
        or not match
        or int(match[1]) != pr["number"]
        or match[2] != pr["head"]["sha"]
        or run.get("event") != "workflow_dispatch"
        or run.get("head_branch") != "main"
        or run.get("path") not in FULL_WORKFLOWS
        or run.get("repository", {}).get("full_name") != repo
        or run.get("repository", {}).get("id") != pr["base"]["repo"]["id"]
        or run.get("head_repository", {}).get("id") != pr["base"]["repo"]["id"]
        or type(run.get("run_attempt")) is not int
        or run["run_attempt"] < int(target[2])
    ):
        return False
    try:
        full_workflow(repo, run)
    except UntrustedRunError:
        return False
    if run.get("status") in UNFINISHED:
        # The binding is available before run-list indexing. A native rerun may
        # also have advanced beyond the attempt recorded in the status URL.
        return True
    if (
        status["state"] != "success"
        or run["run_attempt"] != int(target[2])
        or run.get("status") != "completed"
        or run.get("conclusion") == "cancelled"
    ):
        return False
    try:
        return completed_full_passed(repo, run, match)
    except ValueError:
        return False


def is_full_command(event: dict[str, Any]) -> bool:
    return (
        event.get("action") == "created"
        and "pull_request" in event.get("issue", {})
        and event.get("comment", {}).get("body", "").strip() == "/ci full"
    )


def validated_request(repo: str, event: dict[str, Any]) -> dict[str, Any] | None:
    if not is_full_command(event):
        return None
    # Anyone who can comment may request full CI. Keep the first head/base
    # fixed while GitHub refreshes its synthetic merge; never authorize a push
    # that arrives during this wait or while joining the writer queue.
    number = int(event["issue"]["number"])
    deadline = time.monotonic() + MERGE_WAIT_SECONDS
    pr = pull(repo, number)
    head, base = pr["head"]["sha"], current_base(repo)
    routed_head = os.environ.get("CI_ROUTED_HEAD")
    if routed_head and routed_head != head:
        raise ValueError("PR head changed after queue admission; post /ci full again")
    verify_branch_freshness(repo, head, base)
    while True:
        if pr["head"]["sha"] != head or current_base(repo) != base:
            raise ValueError(
                "PR head or base changed while waiting; wait for matching lint and post /ci full again"
            )
        if pr.get("mergeable") is False:
            raise ValueError(
                "PR has merge conflicts; update the branch, wait for lint and post /ci full again"
            )
        if pr.get("mergeable") is True and pr.get("merge_commit_sha"):
            try:
                verify_merge(repo, pr, head, None, pr["merge_commit_sha"])
                return pr
            except MergePendingError:
                # Retry an absent or inconsistent merge for this head. A base
                # 0-10 commits behind live main is already eligible; a rewritten
                # or older base fails immediately with an actionable reason.
                pass
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ValueError(
                "GitHub merge information did not become consistent within 60 seconds; retry /ci full later"
            )
        report("Waiting for GitHub to refresh this PR's test merge.")
        time.sleep(min(MERGE_POLL_SECONDS, remaining))
        pr = pull(repo, number)


def command_feedback(repo: str, event: dict[str, Any]) -> None:
    """Report command failures from a separate job with comment-only writes."""
    if not is_full_command(event):
        return
    number = int(event["issue"]["number"])
    run_id, attempt = os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_RUN_ATTEMPT"]
    if not all(re.fullmatch(r"[1-9][0-9]*", value) for value in (run_id, attempt)):
        raise ValueError("Expected positive command run and attempt IDs")
    marker = f"<!-- ci-command-feedback:{run_id}:{attempt} -->"
    comments = pages(f"repos/{repo}/issues/{number}/comments")
    if any(
        item.get("user", {}).get("login") == "github-actions[bot]" and marker in item.get("body", "")
        for item in comments
    ):
        return
    # Checkout failures and runner failures may produce no script output.
    reason = json.loads(
        os.environ.get("CI_COMMAND_ERROR")
        or '"Command validation or dispatch failed; see the logs for details."'
    )
    if not isinstance(reason, str):
        raise ValueError("Expected a command failure message")
    url = f"https://github.com/{repo}/actions/runs/{run_id}/attempts/{attempt}"
    api(
        f"repos/{repo}/issues/{number}/comments",
        {
            "body": f"{marker}\nYour `/ci full` request could not be completed.\n\n"
            f"<pre>{escape(reason[:2000])}</pre>\n\n[CI Command logs]({url}). "
            "Check whether a full run was already created before retrying."
        },
    )


def command_route(repo: str, event: dict[str, Any]) -> None:
    """Validate the PR revision before joining the shared writer queue."""
    pr = validated_request(repo, event)
    if pr is not None:
        head = pr["head"]["sha"]
        output({"key": f"{pr['number']}-{head}", "head": head})


def owns_pr_attempt(repo: str, status: dict[str, Any] | None, run_id: int, attempt: int) -> bool:
    if not status:
        return False
    target = re.fullmatch(
        rf"https://github\.com/{re.escape(repo)}/actions/runs/{run_id}/attempts/([1-9][0-9]*)",
        status.get("target_url") or "",
    )
    return bool(target and 2 <= int(target[1]) <= attempt)


def pr_full_status(repo: str, head: str) -> dict[str, Any] | None:
    # The combined status omits creator. Individual statuses are newest first;
    # never skip past another writer's latest entry to find an older binding.
    for page in range(1, 101):
        batch: list[dict[str, Any]] = api(
            f"repos/{repo}/commits/{sha(head)}/statuses?per_page=100&page={page}"
        )
        for status in batch:
            if status["context"] == "ci/full":
                creator: dict[str, Any] = status.get("creator") or {}
                return status if creator.get("login") == "github-actions[bot]" else None
        if len(batch) < 100:
            return None
    raise ValueError("Cannot find the full CI binding within the status history limit")


def matches_pr_run(repo: str, pr: dict[str, Any], run: dict[str, Any]) -> bool:
    match = FULL_TITLE.fullmatch(run.get("display_title") or "")
    repository: dict[str, Any] = run.get("repository") or {}
    head_repository: dict[str, Any] = run.get("head_repository") or {}
    return bool(
        match
        and match[5]
        and int(match[1]) == pr["number"]
        and match[2] == run.get("head_sha") == pr["head"]["sha"]
        and run.get("event") == "pull_request"
        and run.get("path") == PR_WORKFLOW
        and repository.get("full_name") == repo
        and repository.get("id") == pr["base"]["repo"]["id"]
        and run.get("head_branch") == pr["head"]["ref"]
        and pr["head"]["repo"]
        and head_repository.get("id") == pr["head"]["repo"]["id"]
    )


def pr_full_run(repo: str, pr: dict[str, Any]) -> dict[str, Any]:
    # The base repository owns fork PR runs. A fork branch name is neither a
    # dispatchable base-repository ref nor an immutable test revision.
    path = f"repos/{repo}/actions/workflows/{Path(PR_WORKFLOW).name}/runs"
    runs = pages(f"{path}?event=pull_request&head_sha={pr['head']['sha']}", "workflow_runs")
    candidate = max(
        (r for r in runs if matches_pr_run(repo, pr, r)), key=lambda r: r["run_number"], default=None
    )
    if candidate is None:
        raise ValueError("No matching CI Full PR run; update or reopen the PR and wait for its checks")
    # Lists can lag native reruns. Derive the next attempt from the live run.
    run = api(f"repos/{repo}/actions/runs/{candidate['id']}")
    if run.get("id") != candidate["id"] or not matches_pr_run(repo, pr, run):
        raise UntrustedRunError("The live CI Full PR run does not match the authorized PR")
    full_workflow(repo, run)
    match = FULL_TITLE.fullmatch(run["display_title"])
    assert match
    verify_snapshot(repo, match[2], match[3], match[5])
    return run


def dispatch(repo: str, event: dict[str, Any]) -> None:
    pr = validated_request(repo, event)
    if pr is None:
        return
    number = pr["number"]
    head, merge = pr["head"]["sha"], pr["merge_commit_sha"]
    if os.environ.get("CI_ROUTED_HEAD") != head:
        raise ValueError("PR head changed after queue admission; post /ci full again")
    if already_running_or_passed(repo, pr):
        report(
            "Full CI is already queued, running, or passed for this PR revision; keeping the existing gate."
        )
        return
    matching_lint_run(repo, pr)
    # Metadata reads can overlap a push; revalidate before writing or dispatching.
    base = verify_merge(repo, pull(repo, number), head, None, merge)
    title = f"CI full PR #{number} @{head} base:{base}"
    # A full request cannot predate its PR. Fix the upper bound for pagination;
    # never filter by mutable run status, which can move between queries.
    created = datetime.strptime(pr["created_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    cutoff = datetime.now(timezone.utc).replace(microsecond=0)
    if unfinished_request_exists(repo, title, created, cutoff):
        report(f"Full CI for PR #{number} at {head} is already queued or running.")
        return
    run = pr_full_run(repo, pr)
    run_id, attempt = run["id"], run["run_attempt"] + 1
    if run["status"] != "completed":
        raise ValueError("Wait for the current CI Full PR attempt to finish before posting /ci full")
    # The run ID is known before the POST. Bind the next attempt first so a
    # lost response is recoverable and a delayed older event cannot turn green.
    verify_merge(repo, pull(repo, number), head, None, merge)
    api(
        f"repos/{repo}/statuses/{head}",
        {
            "context": "ci/full",
            "state": "pending",
            "description": "Full CI requested for the PR workflow",
            "target_url": f"https://github.com/{repo}/actions/runs/{run_id}/attempts/{attempt}",
        },
    )
    # Arm the observer before the rerun POST: losing an accepted rerun's
    # response cannot strand a pending status without a completion publisher.
    api(
        f"repos/{repo}/actions/workflows/ci-full-progress.yml/dispatches",
        {"ref": "main", "inputs": {"run_id": str(run_id), "attempt": str(attempt)}},
    )
    api(f"repos/{repo}/actions/runs/{run_id}/rerun", {})
    report(f"Requested {run['display_title']} (run {run_id}, attempt {attempt}).")


def prepare(repo: str, event: dict[str, Any]) -> None:
    kind = os.environ["GITHUB_EVENT_NAME"]
    inputs: dict[str, str] = event.get("inputs") or {}
    if any(inputs.get(key) for key in ("pr_number", "base_sha", "head_sha", "merge_sha")):
        raise ValueError("Request PR full CI with /ci full on the pull request")
    pr_full = kind == "pull_request" and os.environ.get("CI_PR_FULL") == "true"
    checkout = sha(os.environ["GITHUB_SHA"])
    outputs = {
        "full": str(pr_full or kind != "pull_request").lower(),
        "checkout_sha": checkout,
        "reuse_lint": str(pr_full).lower(),
    }
    if pr_full:
        snapshot = event["pull_request"]
        head = sha(snapshot["head"]["sha"])
        pr = pull(repo, snapshot["number"])
        if pr["head"]["sha"] != head or pr.get("mergeable") is not True:
            raise ValueError("PR changed or is no longer mergeable; post /ci full for the current revision")
        outputs["base_sha"] = verify_snapshot(repo, head, None, checkout)
        status = pr_full_status(repo, head)
        if not owns_pr_attempt(
            repo, status, int(os.environ["GITHUB_RUN_ID"]), int(os.environ["GITHUB_RUN_ATTEMPT"])
        ):
            raise ValueError("This PR attempt has no /ci full request")
        matching_lint_run(repo, pr)
    output(outputs)


def aggregate(needs: dict[str, Any]) -> None:
    """Matrix job results aggregate all legs; skipped required jobs never pass."""
    expected = REQUIRED | OPTIONAL | set(CONDITIONAL)
    if set(needs) != expected:
        raise ValueError(f"Full CI dependency set changed: expected {sorted(expected)}, got {sorted(needs)}")
    failed = [name for name in REQUIRED if needs[name]["result"] != "success"]
    classification = needs["changes"].get("outputs", {})
    for name, flag in CONDITIONAL.items():
        value = classification.get(flag)
        allowed = {"success"} if value == "true" else {"skipped", "success"}
        if value not in {"true", "false"} or needs[name]["result"] not in allowed:
            failed.append(name)
        elif value == "true" and name in SERVING_RESULTS:
            # A reusable workflow can succeed with skipped jobs. Require the selected job itself.
            if needs[name].get("outputs", {}).get(SERVING_RESULTS[name]) != "success":
                failed.append(name)
    if failed:
        raise ValueError(f"Full CI did not pass required jobs: {', '.join(sorted(failed))}")
    report("All required full CI jobs passed.")


def verified_event_run(repo: str, event: dict[str, Any], *, require_title: bool = True) -> dict[str, Any]:
    """Validate event provenance for routing or invalidation, never to pass a gate."""
    try:
        run, workflow, repository = event["workflow_run"], event["workflow"], event["repository"]
        native = run["path"] == PR_WORKFLOW
        if native:
            match = FULL_TITLE.fullmatch(run.get("display_title") or "")
            origin = (
                run["event"] == "pull_request"
                and run["run_attempt"] >= 2
                and (not require_title or bool(match and match[5] and match[2] == run.get("head_sha")))
            )
        else:
            origin = (
                run["path"] in FULL_WORKFLOWS
                and run["event"] == "workflow_dispatch"
                and run["head_branch"] == "main"
                and run["head_repository"]["id"] == repository["id"]
            )
        if (
            event["action"] not in {"requested", "in_progress", "completed"}
            or not origin
            or workflow["id"] != run["workflow_id"]
            or run["path"] != workflow["path"]
            or repository["full_name"] != repo
            or run["repository"]["full_name"] != repo
            or run["repository"]["id"] != repository["id"]
            or (require_title and not FULL_TITLE.fullmatch(run.get("display_title", "")))
            or any(
                type(run[key]) is not int or run[key] <= 0
                for key in ("id", "workflow_id", "run_number", "run_attempt")
            )
            or type(repository["id"]) is not int
            or repository["id"] <= 0
        ):
            raise UntrustedRunError("Cannot validate workflow_run event provenance")
    except (KeyError, TypeError):
        raise UntrustedRunError("Incomplete workflow_run event provenance") from None
    return run


def resolved_event(
    repo: str, event: dict[str, Any], *, allow_failure_route: bool = False
) -> dict[str, Any] | None:
    """Resolve routing metadata from REST, not the webhook's display title."""
    routing_failed = False
    if "workflow_run" not in event:
        if (
            os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
            or os.environ.get("GITHUB_REF") != "refs/heads/main"
        ):
            raise UntrustedRunError("Status reconciliation must run from main")
        inputs: dict[str, Any] = event.get("inputs") or {}
        run_id = inputs.get("run_id", "")
        if not isinstance(run_id, str) or not re.fullmatch(r"[1-9][0-9]*", run_id):
            raise ValueError("Expected a positive workflow run ID")
        run = api(f"repos/{repo}/actions/runs/{run_id}")
        if run["id"] != int(run_id):
            raise UntrustedRunError("Unexpected reconciliation run ID")
        workflow = full_workflow(repo, run)
        event = {
            "action": "completed",
            "repository": run["repository"],
            "workflow": workflow,
            "workflow_run": run,
        }
        verified_event_run(repo, event)
    else:
        source = verified_event_run(repo, event, require_title=False)
        # Resolve the event's exact attempt. A delayed event must not select a
        # later attempt for progress; the status writer separately reads live state.
        try:
            run = api(f"repos/{repo}/actions/runs/{source['id']}/attempts/{source['run_attempt']}")
        except subprocess.CalledProcessError:
            if not allow_failure_route:
                raise
            # Event provenance and a complete PR title can identify which old
            # gate to invalidate, but can never establish a successful result.
            run = verified_event_run(repo, event)
            routing_failed = True
            report("Run lookup failed; routing the verified event for failure-only publication.")
        resolved = {**event, "workflow_run": run}
        verified_event_run(repo, resolved, require_title=False)
        for key in ("id", "workflow_id", "run_number", "run_attempt", "head_sha"):
            if run.get(key) != source.get(key):
                raise UntrustedRunError(f"Workflow event and API disagree on {key}")
        if not FULL_TITLE.fullmatch(run.get("display_title", "")):
            report("Ignoring a main CI run without PR full inputs.")
            return None
        event = resolved
    if run["path"] == PR_WORKFLOW:
        verified_event_run(repo, event)
        match = FULL_TITLE.fullmatch(run["display_title"])
        assert match
        if newer_status_exists(repo, int(match[1]), match[2], run):
            report("Ignoring a PR attempt without the current command binding.")
            return None
    # Pass only routing identity between trusted jobs. Do not carry commit
    # messages or other bulky repository content in Actions job outputs.
    repository = {key: run["repository"][key] for key in ("id", "full_name")}
    identity = {
        key: run[key]
        for key in (
            "id",
            "workflow_id",
            "run_number",
            "run_attempt",
            "path",
            "event",
            "head_branch",
            "display_title",
        )
    }
    # Retain original creation time for cross-workflow ordering even if a later
    # live lookup fails and publication has only this routed identity available.
    if "created_at" in run:
        identity["created_at"] = run["created_at"]
    if "head_sha" in run:
        identity["head_sha"] = run["head_sha"]
    identity.update(repository=repository, head_repository={"id": run["head_repository"]["id"]})
    return {
        "action": event["action"],
        "repository": repository,
        "workflow": {key: event["workflow"][key] for key in ("id", "path")},
        "workflow_run": identity,
        "routing_failed": routing_failed,
    }


def route(repo: str, event: dict[str, Any]) -> None:
    """Reject unrelated events before they can join the status writer queue."""
    routed = resolved_event(repo, event, allow_failure_route=True)
    if routed is None:
        return
    event = routed
    run = verified_event_run(repo, event)
    match = FULL_TITLE.fullmatch(run["display_title"])
    assert match is not None  # Already validated along with workflow identity.
    output({"key": f"{match[1]}-{match[2]}", "event": json.dumps(event)})


def publication_run(repo: str, event: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Read the live attempt, or return verified identity that can only invalidate."""
    if routed := os.environ.get("CI_ROUTED_EVENT"):
        # Produced by the read-only router on a separate trusted runner. This
        # also preserves failure invalidation when the live API is unavailable.
        event = json.loads(routed)
        verified_event_run(repo, event)
        if event.get("routing_failed") is True:
            # Retain the failed event's attempt for newer-writer protection. A
            # delayed failed route cannot invalidate a later successful attempt.
            return event["workflow_run"], True
    # Success requires the live attempt: a delayed completion event may describe
    # a previous successful attempt while a native rerun is already in progress.
    try:
        return api(f"repos/{repo}/actions/runs/{int(event['workflow_run']['id'])}"), False
    except (ValueError, subprocess.CalledProcessError):
        return verified_event_run(repo, event), True


def passed_finalizer(repo: str, run: dict[str, Any], name: str) -> bool:
    jobs = pages(f"repos/{repo}/actions/runs/{run['id']}/attempts/{run['run_attempt']}/jobs", "jobs")
    finalizers = [job for job in jobs if job["name"] == name]
    return len(finalizers) == 1 and finalizers[0]["conclusion"] == "success"


def pr_result_passed(repo: str, run: dict[str, Any]) -> bool:
    """Verify the called workflow revision and the result of its aggregate job."""
    if run.get("status") != "completed" or run.get("conclusion") not in {"success", "failure"}:
        return False
    match = FULL_TITLE.fullmatch(run.get("display_title") or "")
    if not match or not match[5]:
        return False
    # Actions records this independently of PR-authored run and job names.
    # A different PR, main, or a replacement job named full-result is ineligible.
    referenced: list[dict[str, Any]] = run.get("referenced_workflows") or []
    if not any(
        workflow.get("path", "").partition("@")[0] == f"{repo}/{WORKFLOW}"
        and workflow.get("sha") == match[5]
        and workflow.get("ref") == f"refs/pull/{match[1]}/merge"
        for workflow in referenced
    ):
        return False
    if not passed_finalizer(repo, run, "full / full-result"):
        return False
    if run["conclusion"] == "success":
        return True
    # The PR aggregate validates the job graph from its own revision, including
    # required/conditional skips. Keep rolling backward compatibility for
    # historical or in-flight PR runs from older revisions where advisory wheel
    # warm-up jobs could fail while full-result succeeded.
    failures = {
        job["name"].partition(" (")[0]
        for job in effective_jobs(repo, run)
        if job["conclusion"] not in {"success", "skipped"}
    }
    return bool(failures) and failures <= {"full / prebuild-wheels", "full / prebuild-wheels-github"}


def completed_full_passed(repo: str, run: dict[str, Any], match: re.Match[str]) -> bool:
    """Apply the same result and freshness checks for publishing and reuse."""
    if run["path"] == PR_WORKFLOW:
        if not pr_result_passed(repo, run):
            return False
        verify_snapshot(repo, match[2], None, match[5])
    else:
        if run["conclusion"] == "cancelled" or not passed_finalizer(repo, run, "full-result"):
            return False
        verify_result_freshness(repo, match[2], match[3])
    return True


def publish(repo: str, event: dict[str, Any]) -> None:
    run, lookup_failed = publication_run(repo, event)
    match = FULL_TITLE.fullmatch(run.get("display_title", ""))
    native = run.get("path") == PR_WORKFLOW
    if not match or (not native and run["event"] != "workflow_dispatch"):
        return
    if native:
        # Recheck after acquiring the PR/head writer queue. API errors here
        # cannot authorize even a failure write against an unrelated PR.
        if (
            run["event"] != "pull_request"
            or not match[5]
            or run.get("head_sha") != match[2]
            or run["repository"]["full_name"] != repo
        ):
            raise UntrustedRunError("Full CI event does not match the PR workflow revision")
        if newer_status_exists(repo, int(match[1]), match[2], run):
            return
    elif (
        run["path"] not in FULL_WORKFLOWS
        or run["head_branch"] != "main"
        or run["repository"]["full_name"] != repo
        or run["head_repository"]["id"] != run["repository"]["id"]
    ):
        raise ValueError("Full CI result did not originate from the trusted workflow")
    number, head = int(match[1]), match[2]
    failure_reason = None
    # Live metadata or the validated event identifies the expected origin.
    # Lookup failures and obsolete PR revisions invalidate old green statuses;
    # untrusted workflow origins never write.
    try:
        if lookup_failed:
            raise ValueError("Cannot read the live CI attempt; event data cannot prove success")
        full_workflow(repo, run)
        if not native and newer_status_exists(repo, number, head, run):
            report("Preserving a pending command or a verified newer CI writer.")
            return
        pr = api(f"repos/{repo}/pulls/{number}")
        if (
            pr["state"] != "open"
            or pr["head"]["sha"] != head
            or pr["base"]["ref"] != "main"
            or pr["base"]["repo"]["full_name"] != repo
            or (native and not matches_pr_run(repo, pr, run))
        ):
            # The PR may later return to this SHA (or reopen/retarget). Keep its
            # old success from surviving a failed rerun while it was ineligible.
            # Use the guarded invalidation path to preserve a verified newer writer.
            raise ValueError("PR no longer targets the tested revision")
        # New requests supersede old runs before their first event arrives.
        # Old native reruns cannot overwrite a newer request's status either.
        if not native and newer_request_exists(repo, number, head, run):
            report("Ignoring a superseded full CI request.")
            return
        state = "pending"
        if run["status"] == "completed":
            # Use the current attempt's finalizer. Its needs includes successful
            # earlier jobs as well as rerun jobs; never count only the failed subset.
            state = "success" if completed_full_passed(repo, run, match) else "failure"
    except UntrustedRunError:
        raise
    except (ValueError, subprocess.CalledProcessError) as error:
        # A failed check must not preserve this run's previously green status.
        # The combined-status API returns only the latest entry per context,
        # so a known newer writer can still be protected without a run search.
        try:
            if newer_status_exists(repo, number, head, run):
                report("Preserving the verified newer request or attempt's full CI status.")
                return
        except (ValueError, subprocess.CalledProcessError):
            report("Could not verify the published full CI status either.")
        if isinstance(error, ValueError):
            failure_reason = str(error)
            report(failure_reason)
        report("Cannot verify full CI metadata; invalidating ci/full. Post /ci full again.")
        state = "failure"
    api(
        f"repos/{repo}/statuses/{head}",
        {
            "context": "ci/full",
            "state": state,
            "description": failure_reason[:140]
            if failure_reason
            else f"Full CI: {state} (attempt {run['run_attempt']})",
            "target_url": f"https://github.com/{repo}/actions/runs/{run['id']}/attempts/{run['run_attempt']}",
        },
    )
    report(f"PR #{number} at {head}: ci/full = {state}.")


def main() -> None:
    command = sys.argv[1]
    try:
        if command == "aggregate":
            aggregate(json.loads(os.environ["CI_NEEDS"]))
            return
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
        repo = os.environ["GITHUB_REPOSITORY"]
        commands = {
            "command-route": command_route,
            "command-feedback": command_feedback,
            "dispatch": dispatch,
            "prepare": prepare,
            "route": route,
            "publish": publish,
        }
        commands[command](repo, event)
    except (ValueError, subprocess.CalledProcessError) as error:
        detail = (
            error.stderr or str(error) if isinstance(error, subprocess.CalledProcessError) else str(error)
        )
        # GitHub errors may contain repository-controlled text. Escape markup,
        # redact the token, and indent log lines so they cannot be commands.
        for key in ("GH_TOKEN", "GITHUB_TOKEN"):
            if token := os.environ.get(key):
                detail = detail.replace(token, "[REDACTED]")
        if command in {"command-route", "dispatch"} and os.environ.get("GITHUB_OUTPUT"):
            # Only send a public error to the comment job; raw API stderr may
            # include repository-controlled text or authentication diagnostics.
            reason = (
                "GitHub API validation or dispatch failed; "
                "check the logs and any existing full run before retrying."
                if isinstance(error, subprocess.CalledProcessError)
                else detail
            )
            output({"command_error": json.dumps(reason)})
        print(f"{command} failed:\n" + "\n".join(f"  {line}" for line in detail.splitlines()))
        if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
            with Path(summary).open("a") as stream:
                stream.write(f"{escape(command)} failed:<pre>{escape(detail)}</pre>\n")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
