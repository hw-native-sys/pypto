# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Regression tests for automated PR approval boundaries, without GitHub writes."""

import ast
import importlib.util
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

HEAD = "a" * 40
BASE = "b" * 40
COMMON_EDGE = {"trigger_scope": "common_edge", "pre_existing": False}


@pytest.fixture
def publisher():
    """Load the trusted publisher without importing the compiler extension."""
    path = Path(__file__).resolve().parents[3] / ".github/scripts/publish_ai_review.py"
    spec = importlib.util.spec_from_file_location("publish_ai_review", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def review_file(tmp_path):
    """Create a complete clean review artifact for publication tests."""
    path = tmp_path / "review.json"
    path.write_text(json.dumps({"verdict": "pass", "summary": "Reviewed all changes.", "findings": []}))
    return path


@pytest.fixture
def api(publisher, monkeypatch):
    """Model GitHub reads, writes, and revision races without network access."""
    state: dict[str, Any] = {
        "pr": {
            "state": "open",
            "draft": False,
            "user": {"login": "contributor"},
            "head": {"sha": HEAD},
            "base": {"sha": BASE, "ref": "main"},
            "changed_files": 1,
        },
        "files": [{"filename": "src/example.cpp"}],
        "reviews": [],
        "comments": [],
        "posted": [],
        "dismissed": [],
        "reads": 0,
    }

    def request(endpoint, payload=None, *, paginate=False):
        """Return API fixtures and inject the requested publication race."""
        if payload is not None:
            assert endpoint.endswith("/reviews"), "Review publishing must not merge pull requests"
            state["posted"].append(payload)
            if state.get("retarget_at") == "post":
                state["pr"]["base"]["ref"] = "release"
            return {"id": 42}
        if "/files?" in endpoint:
            assert paginate
            return state["files"]
        if "/rules/" in endpoint:
            raise AssertionError("Review approval must not depend on branch protection rules")
        if "/reviews?" in endpoint:
            return state["reviews"]
        if "/comments?" in endpoint:
            assert paginate
            return state["comments"]
        if "/compare/" in endpoint:
            base_sha = endpoint.split("/compare/", 1)[1].split("...", 1)[0]
            if state.get("invalid_merge_base"):
                return {"merge_base_commit": {"sha": "invalid"}}
            changed = state.get("merge_base_changed") and base_sha != BASE
            return {"merge_base_commit": {"sha": ("f" if changed else "e") * 40}}
        state["reads"] += 1
        if state.get("retarget_at") == state["reads"]:
            state["pr"]["base"]["ref"] = "release"
        if state.get("change_at") == state["reads"]:
            state["pr"]["head"]["sha"] = "c" * 40
        if state.get("base_change_at") == state["reads"]:
            state["pr"]["base"]["sha"] = "d" * 40
        return json.loads(json.dumps(state["pr"]))

    def run(command, **kwargs):
        """Record approval dismissals instead of invoking GitHub."""
        assert command[-4:] == ["--method", "PUT", "--input", "-"]
        state["dismissed"].append(command)

    monkeypatch.setattr(publisher, "github_api", request)
    monkeypatch.setattr(publisher.subprocess, "run", run)
    return state


@pytest.fixture
def located_review(review_file, api):
    """Supply a replacement hunk with unequal old and new line numbers."""
    api["files"] = [
        {
            "filename": "src/example.cpp",
            "patch": "@@ -10,3 +20,3 @@\n context\n-old\n+new\n tail",
        }
    ]

    def write(location, **extra):
        finding = {
            **COMMON_EDGE,
            "title": "[P2] Bug",
            "body": "This change breaks empty inputs.",
            "location": location,
        }
        finding.update(extra)
        review_file.write_text(
            json.dumps({"verdict": "findings", "summary": "Needs attention", "findings": [finding]})
        )
        return finding

    return write


@pytest.mark.parametrize("side,line", [("RIGHT", 21), ("LEFT", 11), ("RIGHT", 20)])
def test_inline_findings(publisher, review_file, api, located_review, side, line):
    """Anchor added, deleted and context lines to the examined commit."""
    location = {"path": "src/example.cpp", "side": side, "line": line}
    finding = located_review(location)
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    posted = api["posted"][0]
    assert posted["commit_id"] == HEAD and posted["event"] == "COMMENT"
    expected = f"{publisher.GEMINI_MARKER}\n**Gemini Review**\n\n### {finding['title']}\n\n{finding['body']}"
    assert posted["comments"] == [{**location, "body": expected}]
    assert finding["body"] not in posted["body"]


@pytest.mark.parametrize(
    "location",
    [
        None,
        {},
        "src/example.cpp:21",
        {"path": "../secret", "line": 21, "side": "RIGHT"},
        {"path": "/src/example.cpp", "line": 21, "side": "RIGHT"},
        {"path": "src/example.cpp", "line": True, "side": "RIGHT"},
        {"path": "src/example.cpp", "line": 0, "side": "RIGHT"},
        {"path": "src/example.cpp", "line": 21, "side": "WRONG"},
        {"path": "src/example.cpp", "line": 11, "side": "RIGHT"},
        {"path": "src/example.cpp", "line": 500, "side": "RIGHT"},
        {"path": "src/unchanged.cpp", "line": 21, "side": "RIGHT"},
    ],
)
def test_unanchored_findings_survive(publisher, review_file, api, located_review, location):
    """Invalid, absent and out-of-diff locations never hide actionable findings."""
    finding = located_review(location)
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    posted = api["posted"][0]
    assert posted["event"] == "COMMENT"
    assert not posted.get("comments")
    assert finding["body"] in posted["body"]
    if isinstance(location, dict) and location.get("line") == 500:
        assert f"/blob/{HEAD}/src/example.cpp#L500" in posted["body"]


def test_deleted_fallback_links_merge_base_before_rename(publisher, review_file, api, located_review):
    """LEFT coordinates refer to the merge base, not the potentially advanced base tip."""
    located_review({"path": "src/example.cpp", "line": 500, "side": "LEFT"})
    api["files"][0]["previous_filename"] = "src/old name.cpp"
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    assert f"/blob/{'e' * 40}/src/old%20name.cpp#L500" in api["posted"][0]["body"]


@pytest.mark.parametrize("location", [None, {}, {"path": "../invalid", "line": 1, "side": "RIGHT"}])
def test_unanchored_review_needs_no_metadata(
    publisher, review_file, api, located_review, monkeypatch, location
):
    """Summary-only reviews publish even when location metadata APIs are unavailable."""
    finding = located_review(location)
    request = publisher.github_api

    def fail_metadata(endpoint, *args, **kwargs):
        assert "/files?" not in endpoint and "/comments?" not in endpoint
        return request(endpoint, *args, **kwargs)

    monkeypatch.setattr(publisher, "github_api", fail_metadata)
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    assert finding["body"] in api["posted"][0]["body"]
    assert api["posted"][0]["event"] == "COMMENT"


@pytest.mark.parametrize("failure", ["request", "json", "missing"])
def test_merge_base_lookup_failure_keeps_findings(
    publisher, review_file, api, located_review, monkeypatch, failure
):
    """A failed diff check keeps findings visible without approving."""
    finding = located_review({"path": "src/example.cpp", "line": 500, "side": "LEFT"})
    request = publisher.github_api

    def fail_compare(endpoint, *args, **kwargs):
        if "/compare/" in endpoint:
            if failure == "request":
                raise publisher.subprocess.CalledProcessError(1, ["gh", "api"])
            if failure == "json":
                raise json.JSONDecodeError("Invalid response", "", 0)
            return {}
        return request(endpoint, *args, **kwargs)

    monkeypatch.setattr(publisher, "github_api", fail_compare)
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    posted = api["posted"][0]
    assert posted["event"] == "COMMENT"
    assert finding["body"] in posted["body"]
    assert "Cannot verify that the reviewed PR diff is current" in posted["body"]
    assert "/blob/" not in posted["body"]
    assert not posted.get("comments")


@pytest.mark.parametrize("endpoint_part", ["/files?", "/comments?"])
@pytest.mark.parametrize("failure", ["request", "json"])
def test_location_metadata_failure_keeps_findings(
    publisher, review_file, api, located_review, monkeypatch, endpoint_part, failure
):
    """Optional location and deduplication reads cannot suppress a valid review."""
    finding = located_review({"path": "src/example.cpp", "line": 21, "side": "RIGHT"})
    request = publisher.github_api

    def fail_metadata(endpoint, *args, **kwargs):
        if endpoint_part in endpoint:
            if failure == "json":
                raise json.JSONDecodeError("Invalid response", "", 0)
            raise publisher.subprocess.CalledProcessError(1, ["gh", "api"])
        return request(endpoint, *args, **kwargs)

    monkeypatch.setattr(publisher, "github_api", fail_metadata)
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    posted = api["posted"][0]
    assert finding["body"] in posted["body"]
    assert "src/example.cpp:21 (RIGHT)" in posted["body"]
    assert not posted.get("comments") and posted["event"] == "COMMENT"


@pytest.mark.parametrize("patch", ["", "@@ -10,3 +20,3 @@\n context\n-old", "not a patch"])
def test_unusable_patch_falls_back(publisher, review_file, api, located_review, patch):
    """Missing and truncated patches cannot create unverified inline comments."""
    finding = located_review({"path": "src/example.cpp", "line": 20, "side": "RIGHT"})
    api["files"][0]["patch"] = patch
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    assert not api["posted"][0].get("comments")
    assert finding["body"] in api["posted"][0]["body"]


@pytest.mark.parametrize(
    "patch,expected",
    [
        ("@@ -0,0 +1,2 @@\n+a\n+b", {("RIGHT", 1), ("RIGHT", 2)}),
        ("@@ -1 +0,0 @@\n-a\n\\ No newline at end of file", {("LEFT", 1)}),
        (
            "@@ -1 +1 @@\n-a\n+b\n@@ -20 +30 @@\n-c\n+d",
            {("LEFT", 1), ("RIGHT", 1), ("LEFT", 20), ("RIGHT", 30)},
        ),
    ],
)
def test_patch_coordinates(publisher, patch, expected):
    """Handle new/deleted files, omitted counts, multiple hunks and newline markers."""
    assert publisher.patch_lines(patch) == expected


@pytest.mark.parametrize(
    "previous_head,original_head,author,duplicate",
    [
        (HEAD, HEAD, "github-actions[bot]", True),
        (BASE, BASE, "github-actions[bot]", False),
        (HEAD, HEAD, "human", False),
        (HEAD, BASE, "github-actions[bot]", False),
        (HEAD, None, "github-actions[bot]", False),
    ],
)
def test_inline_rerun_deduplication(
    publisher, review_file, api, located_review, previous_head, original_head, author, duplicate
):
    """Only identical workflow comments on the same commit suppress a new thread."""
    located_review({"path": "src/example.cpp", "line": 21, "side": "RIGHT"})
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    comment = api["posted"][0]["comments"][0]
    api["comments"] = [
        {
            **comment,
            "commit_id": previous_head,
            "original_commit_id": original_head,
            "user": {"login": author},
        }
    ]
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    assert bool(api["posted"][1].get("comments")) is not duplicate
    if duplicate:
        assert "src/example.cpp:21 (RIGHT)" in api["posted"][1]["body"]


def test_inline_result_skipped_after_push(publisher, review_file, api, located_review):
    """Recheck revision after fetching anchors and comments, before publishing."""
    located_review({"path": "src/example.cpp", "line": 21, "side": "RIGHT"})
    api["change_at"] = 2
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    assert not api["posted"]


@pytest.mark.parametrize("author_metadata", [{"user": None}, {}])
def test_authorless_prior_comment_does_not_block_publication(
    publisher, review_file, api, located_review, author_metadata
):
    """Deleted or unavailable comment authors cannot break the deduplication scan."""
    located_review({"path": "src/example.cpp", "line": 21, "side": "RIGHT"})
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    comment = api["posted"][0]["comments"][0]
    api["comments"] = [{**comment, "original_commit_id": HEAD, **author_metadata}]
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    assert api["posted"][1]["event"] == "COMMENT"
    assert api["posted"][1]["comments"] == [comment]


def test_mixed_findings_and_batch_limit(publisher, review_file, api, located_review):
    """A full inline batch must retain every remaining finding in the summary."""
    finding = located_review({"path": "src/example.cpp", "line": 21, "side": "RIGHT"})
    findings = [{**finding, "title": f"Bug {index}"} for index in range(101)]
    findings.append({**COMMON_EDGE, "title": "General issue", "body": "Unanchored issue", "location": None})
    review_file.write_text(json.dumps({"verdict": "findings", "summary": "Issues", "findings": findings}))
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    posted = api["posted"][0]
    assert len(posted["comments"]) == 100
    assert "Bug 100" in posted["body"] and "Unanchored issue" in posted["body"]


def test_inline_size_budget(publisher, review_file, api, located_review):
    """Include inline comment text in the existing rendered-output byte budget."""
    located_review({"path": "src/example.cpp", "line": 21, "side": "RIGHT"}, body="x" * 30000)
    # The artifact is small enough to load; the rendered review exceeds this budget.
    publisher.MAX_BYTES = review_file.stat().st_size + 1
    with pytest.raises(ValueError, match="Rendered review"):
        publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    assert not api["posted"]


def test_single_validated_gemini_pass_approves_the_reviewed_commit(publisher, review_file, api):
    """The current Gemini artifact alone produces exactly one review on the authorized head."""
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", enabled=True)
    (review,) = api["posted"]
    assert review["event"] == "APPROVE" and review["commit_id"] == HEAD
    # Older workflow revisions must also be able to revoke this approval.
    assert review["body"].startswith("<!-- pypto-codex-review -->\n## AI Review")
    assert "Review verdict: `pass`" in review["body"]


def test_actions_bot_authored_pr_is_comment_only(publisher, review_file, api):
    """Keep a clean review visible when the bot cannot approve its own PR."""
    api["pr"]["user"]["login"] = "github-actions[bot]"
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    assert api["posted"][0]["event"] == "COMMENT"
    assert "cannot approve its own pull request" in api["posted"][0]["body"]


@pytest.mark.parametrize("body", [None, ""])
def test_bodyless_prior_bot_approval_does_not_block_review(publisher, review_file, api, body):
    """Skip unmarked bodyless approvals while replacing this workflow's review."""
    api["reviews"] = [
        {"id": 1, "user": {"login": "github-actions[bot]"}, "state": "APPROVED", "body": body},
        {
            "id": 2,
            "user": {"login": "github-actions[bot]"},
            "state": "APPROVED",
            "body": publisher.APPROVAL_MARKER,
        },
    ]
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    assert len(api["dismissed"]) == 1
    assert "/reviews/2/dismissals" in api["dismissed"][0][2]
    assert api["posted"][0]["event"] == "APPROVE"


@pytest.mark.parametrize(
    "verdict,findings",
    [
        ("findings", [{**COMMON_EDGE, "title": "[P1] Bug", "body": "src/example.cpp:10 has an overflow."}]),
        ("incomplete", []),
    ],
)
def test_nonpassing_review_never_approves(publisher, review_file, api, verdict, findings):
    """Publish findings and incomplete reviews without approving."""
    review_file.write_text(
        json.dumps({"verdict": verdict, "summary": "Needs attention", "findings": findings})
    )
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    assert api["posted"][0]["event"] == "COMMENT"


@pytest.mark.parametrize(
    "contents",
    [
        "",
        "Everything looks good",
        "{}",
        "[]",
        "null",
        '{"verdict":"pass"}',
        '{"verdict":"pass","summary":"ok","findings":[],"extra":true}',
        '{"verdict":"pass","summary":"ok","findings":[],"verdict":"pass"}',
        '{"verdict":"pass","summary":"ok","findings":[{"title":"bug","body":"bad"}]}',
        '{"verdict":"findings","summary":"ok","findings":[]}',
        '{"verdict":"pass","summary":"","findings":[]}',
        '{"verdict":"pass","summary":"ok","findings":null}',
        '{"verdict":"approved","summary":"ok","findings":[]}',
        '{"verdict":"findings","summary":"ok","findings":[{"title":"bug"}]}',
        "x" * 60001,
    ],
)
def test_invalid_results_cannot_approve(publisher, review_file, api, contents):
    """Reject malformed or inconsistent artifacts before publication."""
    review_file.write_text(contents)
    with pytest.raises(ValueError):
        publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    assert not api["posted"]


@pytest.mark.parametrize(
    "invalid",
    [
        {},
        {"pre_existing": False},
        {"trigger_scope": "mainline_dsl"},
        {"trigger_scope": "unknown", "pre_existing": False},
        {"trigger_scope": "mainline_dsl", "pre_existing": 0},
        {"trigger_scope": "mainline_dsl", "pre_existing": "false"},
    ],
)
def test_finding_requires_valid_scope_and_provenance(publisher, review_file, api, invalid):
    finding = {"title": "[P2] Failure", "body": "Details", **invalid}
    review_file.write_text(json.dumps({"verdict": "findings", "summary": "Reviewed", "findings": [finding]}))
    with pytest.raises(publisher.ReviewFormatError):
        publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    assert not api["posted"]


@pytest.mark.parametrize(
    "remaining_scope,verdict,event",
    [
        (None, "findings", "APPROVE"),
        (None, "incomplete", "COMMENT"),
        ("mainline_dsl", "findings", "COMMENT"),
        ("common_edge", "findings", "COMMENT"),
        ("changed_public_api", "findings", "COMMENT"),
    ],
)
def test_only_pr_induced_supported_findings_reach_github(
    publisher, api, review_file, located_review, remaining_scope, verdict, event
):
    base = located_review({"path": "src/example.cpp", "line": 21, "side": "RIGHT"})
    findings = [
        {**base, "title": "[P1] Excluded synthetic case", "trigger_scope": "raw_ir_or_synthetic"},
        {**base, "title": "[P2] Excluded prior defect", "pre_existing": True},
        {**base, "title": "[P3] Excluded wording"},
    ]
    if remaining_scope:
        findings.append({**base, "title": "[P2] Supported regression", "trigger_scope": remaining_scope})
    review_file.write_text(
        json.dumps({"verdict": verdict, "summary": "Excluded content", "findings": findings})
    )
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    (posted,) = api["posted"]
    assert posted["event"] == event
    assert "Excluded" not in json.dumps(posted)
    if remaining_scope:
        (inline,) = posted["comments"]
        assert "Supported regression" in inline["body"]
    else:
        assert "comments" not in posted
    if verdict == "incomplete":
        assert "incomplete" in posted["body"]


def test_review_schema_and_publisher_agree_on_finding_classification(publisher):
    schema = json.loads((Path(__file__).resolve().parents[3] / ".github/ai-review-schema.json").read_text())
    finding = schema["properties"]["findings"]["items"]
    assert {"trigger_scope", "pre_existing"} <= set(finding["required"])
    assert set(finding["properties"]["trigger_scope"]["enum"]) == set(publisher.TRIGGER_SCOPES)
    assert finding["properties"]["pre_existing"]["type"] == "boolean"


def test_symlink_rejected(publisher, review_file, api, tmp_path):
    """Reject an artifact symlink before reading model output."""
    link = tmp_path / "link"
    link.symlink_to(review_file)
    with pytest.raises(ValueError, match="regular file"):
        publisher.publish(link, "owner/repo", "12", HEAD, BASE, "main", True)
    assert not api["posted"]


def test_gemini_escapes_feedback_on_reviewed_commit(publisher, api, review_file):
    review_file.write_text(
        json.dumps(
            {
                "verdict": "incomplete",
                "summary": "Line 12: a < b\n</pre><img src='example'>",
                "findings": [],
            }
        )
    )
    api["pr"]["base"]["sha"] = "d" * 40  # Same merge base, so the reviewed diff is still current.
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    (review,) = api["posted"]
    assert review["event"] == "COMMENT" and review["commit_id"] == HEAD
    assert "## Gemini Review" in review["body"]
    assert "a &lt; b\n&lt;/pre&gt;&lt;img" in review["body"]
    assert not api["dismissed"]


def test_gemini_reuses_only_its_own_inline_thread(publisher, api, located_review, review_file):
    location = {"path": "src/example.cpp", "line": 21, "side": "RIGHT"}
    located_review(location, existing_comment_id=123)
    thread = {
        "id": 123,
        "path": location["path"],
        "user": {"login": "github-actions[bot]"},
        "body": publisher.APPROVAL_MARKER,
    }
    api["comments"] = [thread]
    target = ("owner/repo", "12", HEAD, BASE, "main")
    publisher.publish(review_file, *target, enabled=True)
    (inline,) = api["posted"][-1]["comments"]
    assert inline["line"] == 21 and inline["body"].startswith(publisher.GEMINI_MARKER)
    thread["body"] = inline["body"]
    publisher.publish(review_file, *target, enabled=True)
    assert "comments" not in api["posted"][-1] and "#discussion_r123" in api["posted"][-1]["body"]


@pytest.mark.parametrize("change", ["head", "merge_base"])
def test_gemini_skips_stale_diff(publisher, api, review_file, change):
    if change == "head":
        api["pr"]["head"]["sha"] = "c" * 40
    else:
        api["pr"]["base"]["sha"] = "d" * 40
        api["merge_base_changed"] = True
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    assert not api["posted"] and not api["dismissed"]


@pytest.mark.parametrize(
    "response",
    [
        b" \n",
        b"x" * 60001,
        b"\xff",
        json.dumps({"verdict": "pass", "summary": "<" * 20000, "findings": []}).encode(),
    ],
)
def test_gemini_rejects_invalid_feedback(publisher, api, tmp_path, response):
    feedback = tmp_path / "response.txt"
    feedback.write_bytes(response)
    with pytest.raises(ValueError):
        publisher.publish(feedback, "owner/repo", "12", HEAD, BASE, "main", True)
    assert not api["posted"] and not api["dismissed"]


@pytest.mark.parametrize(
    "path",
    [
        ".github/workflows/new.yml",
        ".github/scripts/new.py",
        "AGENTS.md",
        "src/AGENTS.md",
        "AGENTS.override.md",
        "src/AGENTS.override.md",
        ".codex/config.toml",
        ".claude/rules/review.md",
        ".agents/skills/policy",
        ".gitmodules",
    ],
)
@pytest.mark.parametrize("rename", [False, True])
def test_policy_changes_require_human_review(publisher, review_file, api, path, rename):
    """Withhold approval for policy paths and their renamed originals."""
    api["files"] = [{"filename": "renamed.txt", "previous_filename": path} if rename else {"filename": path}]
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    assert api["posted"][0]["event"] == "COMMENT"


@pytest.mark.parametrize(
    "change",
    [
        {"filename": "runtime", "status": "modified"},
        {"filename": "runtime", "status": "removed"},
        {"filename": "runtime", "status": "added"},
        {"filename": "runtime", "status": "changed"},
        {"filename": "renamed", "status": "renamed", "previous_filename": "runtime"},
        {"filename": "runtime", "status": "renamed", "previous_filename": "old"},
    ],
)
def test_runtime_gitlink_requires_human_review_even_on_pass(publisher, review_file, api, change):
    api["files"] = [change]
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    (posted,) = api["posted"]
    assert posted["event"] == "COMMENT" and "Submodule changes require human review" in posted["body"]


@pytest.mark.parametrize("path", ["src/runtime", "runtime_helpers.py", "examples/runtime/example.py"])
def test_runtime_gate_checks_the_root_gitlink_path(publisher, review_file, api, path):
    api["files"] = [{"filename": path}]
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    assert api["posted"][0]["event"] == "APPROVE"


@pytest.mark.parametrize("change", [{}, {"filename": ""}, {"filename": "renamed", "status": "renamed"}])
def test_unverifiable_changed_paths_require_human_review(publisher, review_file, api, change):
    api["files"] = [change]
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    (posted,) = api["posted"]
    assert posted["event"] == "COMMENT" and "Cannot verify the complete changed-file list" in posted["body"]


@pytest.mark.parametrize(
    "gate",
    [
        "disabled",
        "truncated_files",
        "no_files",
    ],
)
def test_review_gates_fail_closed(publisher, review_file, api, gate):
    """Withhold approval when a required review input is absent."""
    if gate == "truncated_files":
        api["pr"]["changed_files"] = 2
    if gate == "no_files":
        api["files"] = []
        api["pr"]["changed_files"] = 0
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", gate != "disabled")
    assert api["posted"][0]["event"] == "COMMENT"


def test_file_list_request_failure_keeps_clean_gemini_feedback(publisher, review_file, api, monkeypatch):
    request = publisher.github_api

    def fail_files(endpoint, *args, **kwargs):
        if "/files?" in endpoint:
            raise publisher.subprocess.CalledProcessError(1, ["gh", "api"])
        return request(endpoint, *args, **kwargs)

    monkeypatch.setattr(publisher, "github_api", fail_files)
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", enabled=True)
    (review,) = api["posted"]
    assert review["event"] == "COMMENT"
    assert "Reviewed all changes." in review["body"]
    assert "Cannot verify the complete changed-file list" in review["body"]


@pytest.mark.parametrize("change", ["head", "draft", "closed"])
def test_obsolete_or_closed_pr_skipped(publisher, review_file, api, change):
    """Skip artifacts whose PR state no longer matches the review event."""
    if change == "head":
        api["pr"][change]["sha"] = "d" * 40
    elif change == "draft":
        api["pr"]["draft"] = True
    else:
        api["pr"]["state"] = "closed"
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    assert not api["posted"]


@pytest.mark.parametrize("base_change_at", [1, 2, 3])
def test_base_advance_does_not_invalidate_approval(publisher, review_file, api, base_change_at):
    """A base-branch commit must not invalidate a review of the same PR head."""
    api["base_change_at"] = base_change_at
    assert publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True).startswith("Approved")
    assert api["pr"]["base"]["sha"] != BASE
    assert api["posted"][0]["event"] == "APPROVE"
    assert not api["dismissed"]


@pytest.mark.parametrize("base_change_at", [1, 2, 3])
def test_merge_base_change_blocks_stale_approval(publisher, review_file, api, base_change_at):
    """Reject a base rewrite that changes the diff despite an unchanged PR head."""
    api["base_change_at"] = base_change_at
    api["merge_base_changed"] = True
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    if base_change_at == 3:
        assert api["posted"][0]["event"] == "APPROVE"
        assert len(api["dismissed"]) == 1
        assert "/reviews/42/dismissals" in api["dismissed"][0][2]
    else:
        assert not api["posted"]


def test_invalid_merge_base_fails_closed(publisher, review_file, api):
    """Do not publish an approval from an invalid GitHub compare response."""
    api["invalid_merge_base"] = True
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    assert api["posted"][0]["event"] == "COMMENT"


@pytest.mark.parametrize("failure_at", [3, 4])
def test_compare_failure_around_publication(publisher, review_file, api, monkeypatch, failure_at):
    """Comment before posting or dismiss approval if diff verification fails later."""
    request = publisher.github_api
    compare_reads = 0

    def fail_late_compare(endpoint, *args, **kwargs):
        nonlocal compare_reads
        if "/compare/" in endpoint:
            compare_reads += 1
            if compare_reads == failure_at:
                raise publisher.subprocess.CalledProcessError(1, ["gh", "api"])
        return request(endpoint, *args, **kwargs)

    monkeypatch.setattr(publisher, "github_api", fail_late_compare)
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    if failure_at == 3:
        assert api["posted"][0]["event"] == "COMMENT"
        assert not api["dismissed"]
    else:
        assert api["posted"][0]["event"] == "APPROVE"
        assert len(api["dismissed"]) == 1
        assert "/reviews/42/dismissals" in api["dismissed"][0][2]


def test_prepost_compare_failure_moves_findings_to_summary(
    publisher, review_file, api, located_review, monkeypatch
):
    """Avoid inline anchors when the reviewed diff cannot be verified."""
    finding = located_review({"path": "src/example.cpp", "line": 21, "side": "RIGHT"})
    request = publisher.github_api
    compare_reads = 0

    def fail_prepost_compare(endpoint, *args, **kwargs):
        nonlocal compare_reads
        if "/compare/" in endpoint:
            compare_reads += 1
            if compare_reads == 3:
                raise publisher.subprocess.CalledProcessError(1, ["gh", "api"])
        return request(endpoint, *args, **kwargs)

    monkeypatch.setattr(publisher, "github_api", fail_prepost_compare)
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    posted = api["posted"][0]
    assert posted["event"] == "COMMENT"
    assert finding["body"] in posted["body"]
    assert not posted.get("comments")


def test_post_publication_pr_read_failure_dismisses_approval(publisher, review_file, api, monkeypatch):
    """Dismiss an approval if GitHub cannot confirm the PR after posting."""
    request = publisher.github_api
    pr_reads = 0

    def fail_final_read(endpoint, *args, **kwargs):
        nonlocal pr_reads
        if endpoint == "repos/owner/repo/pulls/12":
            pr_reads += 1
            if pr_reads == 3:
                raise publisher.subprocess.CalledProcessError(1, ["gh", "api"])
        return request(endpoint, *args, **kwargs)

    monkeypatch.setattr(publisher, "github_api", fail_final_read)
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    assert api["posted"][0]["event"] == "APPROVE"
    assert len(api["dismissed"]) == 1


@pytest.mark.parametrize("change_at", [2, 3])
def test_revision_races(publisher, review_file, api, change_at):
    """Skip or revoke approvals when the head changes around posting."""
    api["change_at"] = change_at
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    if change_at == 2:
        assert not api["posted"]
    else:
        assert api["posted"][0]["event"] == "APPROVE"
        assert len(api["dismissed"]) == 1
        assert "/reviews/42/dismissals" in api["dismissed"][0][2]


@pytest.mark.parametrize("retarget_at", [1, 2, "post", 3])
def test_same_sha_base_retarget_invalidates_review(publisher, review_file, api, retarget_at):
    """Detect base retargets even when the commit SHA stays unchanged."""
    api["retarget_at"] = retarget_at
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    assert api["pr"]["base"]["sha"] == BASE
    if retarget_at in {1, 2}:
        assert not api["posted"]
    else:
        assert api["posted"][0]["event"] == "APPROVE"
        assert len(api["dismissed"]) == 1
        assert "/reviews/42/dismissals" in api["dismissed"][0][2]


@pytest.mark.parametrize("missing", [False, True])
def test_invalid_replacement_revokes_only_our_approval(publisher, review_file, api, missing):
    """Revoke our earlier approval before rejecting a bad replacement."""
    api["reviews"] = [
        {
            "id": 1,
            "user": {"login": "github-actions[bot]"},
            "state": "APPROVED",
            "body": publisher.APPROVAL_MARKER,
        },
        {"id": 2, "user": {"login": "maintainer"}, "state": "APPROVED", "body": publisher.APPROVAL_MARKER},
        {"id": 3, "user": {"login": "github-actions[bot]"}, "state": "APPROVED", "body": "Other workflow"},
    ]
    if missing:
        publisher.publish(None, "owner/repo", "12", HEAD, BASE, "main", False)
    else:
        review_file.write_text("not JSON")
        with pytest.raises(ValueError):
            publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    assert len(api["dismissed"]) == 1
    assert "/reviews/1/dismissals" in api["dismissed"][0][2]
    assert not api["posted"]


def test_model_output_is_only_api_data(publisher, review_file, api):
    """Preserve model text as API data without shell interpolation."""
    text = "$(touch /tmp/should-not-exist) `echo secret` \n::set-output name=approve::true"
    review_file.write_text(json.dumps({"verdict": "incomplete", "summary": text, "findings": []}))
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    assert text in api["posted"][0]["body"]
    assert api["posted"][0]["event"] == "COMMENT"


def test_retarget_revokes_only_workflow_approvals(publisher, api):
    """Revoke only this workflow's active approvals, even on an ineligible PR."""
    api["pr"]["draft"] = True
    api["pr"]["base"]["ref"] = "release"
    api["reviews"] = [
        {
            "id": 1,
            "user": {"login": "github-actions[bot]"},
            "state": "APPROVED",
            "body": publisher.APPROVAL_MARKER,
        },
        {"id": 2, "user": {"login": "maintainer"}, "state": "APPROVED", "body": publisher.APPROVAL_MARKER},
        {"id": 3, "user": {"login": "other[bot]"}, "state": "APPROVED", "body": publisher.APPROVAL_MARKER},
        {"id": 4, "user": {"login": "github-actions[bot]"}, "state": "APPROVED", "body": "Other workflow"},
        {
            "id": 5,
            "user": {"login": "github-actions[bot]"},
            "state": "DISMISSED",
            "body": publisher.APPROVAL_MARKER,
        },
    ]
    publisher.revoke_approvals("owner/repo", "12")
    assert len(api["dismissed"]) == 1
    assert "/reviews/1/dismissals" in api["dismissed"][0][2]
    assert not api["posted"]
    assert api["reads"] == 0


@pytest.mark.parametrize("operation", ["revoke", "publish"])
@pytest.mark.parametrize("failure", ["list", "dismiss"])
def test_revocation_errors_fail_closed(publisher, review_file, api, monkeypatch, operation, failure):
    """Abort invalidation or replacement publication if revocation cannot finish."""
    api["reviews"] = [
        {
            "id": 1,
            "user": {"login": "github-actions[bot]"},
            "state": "APPROVED",
            "body": publisher.APPROVAL_MARKER,
        }
    ]
    request = publisher.github_api

    def fail(*args, **kwargs):
        """Simulate a denied or unavailable dismissal API."""
        raise RuntimeError("GitHub unavailable")

    def fail_listing(endpoint, *args, **kwargs):
        """Fail only the review-list read used by approval revocation."""
        if "/reviews?" in endpoint:
            return fail()
        return request(endpoint, *args, **kwargs)

    if failure == "list":
        monkeypatch.setattr(publisher, "github_api", fail_listing)
    else:
        monkeypatch.setattr(publisher.subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="GitHub unavailable"):
        if operation == "revoke":
            publisher.revoke_approvals("owner/repo", "12")
        else:
            publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    assert not api["posted"]


def load_workflow(name: str) -> dict:
    path = Path(__file__).resolve().parents[3] / ".github/workflows" / f"{name}.yml"
    config = yaml.safe_load(path.read_text())
    if True in config:  # PyYAML reads the unquoted YAML 1.1 key `on` as True.
        config["on"] = config.pop(True)
    return config


@pytest.fixture
def workflow():
    return load_workflow("ai-review")


def workflow_expression(expression, context, *, cancelled=False, success=True):
    """Evaluate the boolean subset used by this workflow against event fixtures."""

    def evaluate(node):
        """Interpret context reads, boolean comparisons, and supported status checks."""
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return context[node.id]
        if isinstance(node, ast.Attribute):
            value = evaluate(node.value)
            assert isinstance(value, dict)
            return value.get(node.attr, {})
        if isinstance(node, ast.Call):
            assert isinstance(node.func, ast.Name) and not node.keywords
            if node.func.id == "format":
                template, *args = (evaluate(arg) for arg in node.args)
                return template.format(*args)
            assert not node.args
            return {"always": True, "cancelled": cancelled, "success": success}[node.func.id]
        if isinstance(node, ast.BoolOp):
            value = evaluate(node.values[0])
            for operand in node.values[1:]:
                if bool(value) == isinstance(node.op, ast.Or):
                    break
                value = evaluate(operand)
            return value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not evaluate(node.operand)
        if isinstance(node, ast.Compare):
            assert len(node.ops) == len(node.comparators) == 1
            left, right = evaluate(node.left), evaluate(node.comparators[0])
            if isinstance(node.ops[0], ast.Eq):
                return left == right
            assert isinstance(node.ops[0], ast.NotEq)
            return left != right
        raise AssertionError(f"Unsupported workflow expression: {ast.dump(node)}")

    if expression.startswith("${{"):
        expression = expression[3:]
    if expression.endswith("}}"):
        expression = expression[:-2]
    expression = expression.replace("&&", "and").replace("||", "or").replace("== false", "== False")
    expression = re.sub(r"!(?!=)", "not ", expression)
    tree = ast.parse(f"({expression.strip()})", mode="eval")
    # Actions adds success() unless the expression contains a status function.
    has_status_function = any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"always", "success", "cancelled"}
        for node in ast.walk(tree)
    )
    return (has_status_function or success) and evaluate(tree.body)


def test_ordinary_prs_create_only_review_checks(workflow):
    """GitHub filters the event before creating a run or registering any of its checks."""
    assert workflow["on"] == {
        "pull_request_target": {
            "branches": ["main"],
            "types": ["opened", "synchronize", "reopened", "ready_for_review"],
        },
        "issue_comment": {"types": ["created"]},
        "workflow_call": None,
    }
    jobs = workflow["jobs"]
    assert workflow["name"] == "AI Review"
    assert {job.get("name", key) for key, job in jobs.items()} == {
        "prepare",
        "gemini-review",
        "publish",
    }
    assert "needs" not in jobs["prepare"]
    assert jobs["gemini"]["needs"] == "prepare"
    assert set(jobs["publish"]["needs"]) == {"prepare", "gemini"}


def test_retarget_entry_requires_revocation_before_calling_review():
    retarget_workflow = load_workflow("ai-review-retarget")
    assert retarget_workflow["on"] == {"pull_request_target": {"types": ["edited"]}}
    call = retarget_workflow["jobs"]["review"]
    assert call["needs"] == "invalidate"
    assert call["uses"] == "./.github/workflows/ai-review.yml"
    assert "secrets" not in call


@pytest.mark.parametrize(
    "action,retarget,actor,draft,enabled,invalidation,invalidates,reviews",
    [
        ("opened", False, "User", False, "true", "skipped", False, True),
        ("opened", False, "Bot", False, "true", "skipped", False, False),
        ("edited", False, "User", False, "true", "skipped", False, False),
        ("edited", True, "User", False, "true", "success", True, True),
        ("edited", True, "Bot", False, "true", "success", True, True),
        ("edited", True, "Bot", True, "false", "success", True, False),
        ("edited", True, "User", False, "true", "failure", True, False),
        ("edited", True, "User", False, "true", "cancelled", True, False),
    ],
)
@pytest.mark.parametrize("base_ref", ["main", "release"])
def test_workflow_retarget_gates(
    workflow, action, retarget, actor, draft, enabled, invalidation, invalidates, reviews, base_ref
):
    """Retargets invalidate first and unrelated edits never enqueue review jobs."""
    retarget_workflow = load_workflow("ai-review-retarget")
    invalidate = retarget_workflow["jobs"]["invalidate"]
    call = retarget_workflow["jobs"]["review"]
    caller = "ai-review-retarget" if action == "edited" else "ai-review"
    context = {
        "github": {
            "event_name": "pull_request_target",
            "repository": "owner/repo",
            "ref": "refs/heads/main",
            "workflow_ref": f"owner/repo/.github/workflows/{caller}.yml@refs/heads/main",
            "event": {
                "action": action,
                "changes": {"base": {"ref": {"from": "main"}}} if retarget else {},
                "sender": {"type": actor},
                "pull_request": {"draft": draft, "number": 12, "base": {"ref": base_ref}},
            },
        },
        "vars": {"AI_REVIEW_ENABLED": enabled},
    }
    assert bool(action == "edited" and workflow_expression(invalidate["if"], context)) == invalidates
    prepare = workflow["jobs"]["prepare"]["if"]
    if action == "edited":
        # An unsuccessful or skipped prerequisite prevents a reusable-workflow call.
        starts = workflow_expression(call["if"], context, success=invalidation == "success")
    else:
        starts = action in workflow["on"]["pull_request_target"]["types"]
    assert bool(starts and workflow_expression(prepare, context)) == (reviews and base_ref == "main")


@pytest.mark.parametrize(
    "gemini,completed,downloaded,decision,cancelled,downloads,publishes,withdraws",
    [
        ("success", "true", "success", "success", False, True, True, False),
        ("failure", "", "skipped", "skipped", False, False, False, True),
        ("success", "", "skipped", "skipped", False, False, False, True),
        ("success", "true", "failure", "skipped", False, True, False, True),
        ("success", "true", "success", "failure", False, True, True, True),
        ("cancelled", "", "skipped", "skipped", True, False, False, True),
    ],
)
def test_publish_or_withdraw_gemini_review(
    workflow, gemini, completed, downloaded, decision, cancelled, downloads, publishes, withdraws
):
    job = workflow["jobs"]["publish"]
    prepare_outputs = {"ready": "true"}
    context = {
        "needs": {
            "prepare": {"result": "success", "outputs": prepare_outputs},
            "gemini": {"result": gemini, "outputs": {"completed": completed}},
        },
        "steps": {
            "trusted": {"outcome": "success"},
            "gemini_result": {"outcome": downloaded},
            "decision": {"outcome": decision},
        },
    }
    assert workflow_expression(job["if"], context, cancelled=cancelled, success=False)
    steps = {step.get("id"): step for step in job["steps"]}
    for step, expected in (
        (steps["gemini_result"], downloads),
        (steps["decision"], publishes),
        (job["steps"][-1], withdraws),
    ):
        assert workflow_expression(step["if"], context, cancelled=cancelled, success=False) == expected
    result = steps["gemini_result"]["with"]
    assert result["name"] == "gemini-review-${{ github.run_id }}-${{ github.run_attempt }}"
    assert result["path"] == "${{ runner.temp }}/gemini-review-artifact"
    assert steps["decision"]["run"].endswith('"$RUNNER_TEMP/gemini-review-artifact/response.txt"')
    assert steps["decision"]["env"]["AUTO_APPROVE"] == (
        "${{ vars.AI_REVIEW_AUTO_APPROVE || vars.CODEX_REVIEW_AUTO_APPROVE }}"
    )
    assert "--withdraw-current" in job["steps"][-1]["run"]
    prepare_outputs["ready"] = ""
    assert not workflow_expression(job["if"], context)


def test_invalidation_is_independent_of_review_cancellation(workflow):
    """New review events cannot cancel a running approval revocation job."""
    assert "concurrency" not in workflow
    retarget = load_workflow("ai-review-retarget")
    assert "concurrency" not in retarget and "concurrency" not in retarget["jobs"]["review"]
    revoke = retarget["jobs"]["invalidate"]["concurrency"]
    review = workflow["jobs"]["gemini"]["concurrency"]
    publish = workflow["jobs"]["publish"]["concurrency"]
    assert revoke["cancel-in-progress"] is False
    assert review["cancel-in-progress"] is True and publish["cancel-in-progress"] is False
    assert len({revoke["group"], review["group"], publish["group"]}) == 3


@pytest.mark.parametrize(
    "script_name",
    [
        "publish_ai_review",
        "prepare_ai_review",
        "rerun_ai_review",
        "manage_ai_review_session",
        "perf_guard",
    ],
)
def test_ci_helpers_import_on_supported_python(monkeypatch, script_name):
    """Exercise actual imports on the CI matrix, including evaluated type annotations."""
    scripts = Path(__file__).resolve().parents[3] / ".github/scripts"
    path = scripts / f"{script_name}.py"
    ast.parse(path.read_text(), filename=str(path), feature_version=8)
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location(script_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


def test_review_workflow_has_no_merge_permission(workflow):
    """Review publishing can approve but cannot write repository contents."""
    jobs = workflow["jobs"]
    assert jobs["publish"]["permissions"]["pull-requests"] == "write"
    for config in (
        workflow,
        load_workflow("ai-review-retarget"),
        load_workflow("ai-review-cleanup"),
        load_workflow("ai-review-auth-maintenance"),
    ):
        assert config["permissions"] == {}
        assert all(job["permissions"].get("contents") != "write" for job in config["jobs"].values())


@pytest.mark.parametrize(
    "reference_author,root,marked,links",
    [
        ("github-actions[bot]", True, True, True),
        ("maintainer", True, True, False),
        ("github-actions[bot]", False, True, False),
        ("github-actions[bot]", True, False, False),
    ],
)
def test_repeat_finding_links_existing_thread(
    publisher, review_file, api, located_review, reference_author, root, marked, links
):
    """Reworded cross-commit findings reuse only verified workflow-owned root comments."""
    located_review({"path": "src/example.cpp", "line": 21, "side": "RIGHT"}, existing_comment_id=123)
    api["comments"] = [
        {
            "id": 123,
            "user": {"login": reference_author},
            "body": publisher.GEMINI_MARKER + "previous wording" if marked else "unrelated review",
            "in_reply_to_id": None if root else 12,
            "path": "src/example.cpp",
            "line": 10,
            "side": "RIGHT",
            "original_commit_id": "c" * 40,
        }
    ]
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    posted = api["posted"][0]
    assert posted["event"] == "COMMENT"
    assert ("#discussion_r123" in posted["body"]) == links
    assert bool(posted.get("comments")) != links


@pytest.mark.parametrize("side", ["LEFT", "RIGHT"])
def test_repeat_finding_keeps_current_location(publisher, review_file, api, located_review, side):
    """An old thread link must not replace the current finding's reported coordinates."""
    located_review({"path": "src/example.cpp", "line": 21, "side": side}, existing_comment_id=123)
    api["comments"] = [
        {
            "id": 123,
            "user": {"login": "github-actions[bot]"},
            "body": publisher.GEMINI_MARKER + "previous finding",
            "path": "src/example.cpp",
            "line": None,
            "original_line": 10,
            "side": "RIGHT",
            "original_commit_id": "c" * 40,
        }
    ]
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    posted = api["posted"][0]
    assert posted["event"] == "COMMENT"
    assert f"Reported location: src/example.cpp:21 ({side})." in posted["body"]
    assert "#discussion_r123" in posted["body"]
    assert not posted.get("comments")


@pytest.mark.parametrize(
    "previous_path,status,rename_source,location,links",
    [
        ("src/example.cpp", "modified", None, True, True),
        ("src/other.cpp", "modified", None, True, False),
        ("src/old.cpp", "renamed", "src/old.cpp", True, True),
        ("src/old.cpp", "modified", "src/old.cpp", True, False),
        ("src/other.cpp", "renamed", "src/old.cpp", True, False),
        ("src/new.cpp", "added", "reused", True, False),
        (None, "modified", None, True, False),
        ("src/example.cpp", "modified", None, False, False),
    ],
)
def test_thread_reference_requires_matching_file(
    publisher, review_file, api, located_review, previous_path, status, rename_source, location, links
):
    """Only same-file or explicit current-PR rename references can suppress a new thread."""
    located_review(
        {"path": "src/example.cpp", "line": 21, "side": "RIGHT"} if location else None,
        existing_comment_id=123,
    )
    api["files"][0].update(status=status)
    if rename_source == "reused":
        api["files"].append(
            {"filename": "src/new.cpp", "status": "renamed", "previous_filename": "src/example.cpp"}
        )
    elif rename_source:
        api["files"][0]["previous_filename"] = rename_source
    api["comments"] = [
        {
            "id": 123,
            "user": {"login": "github-actions[bot]"},
            "body": publisher.GEMINI_MARKER + "old finding",
            "path": previous_path,
            "line": 9,
            "side": "LEFT",
            "original_commit_id": "c" * 40,
        }
    ]
    publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    posted = api["posted"][0]
    assert posted["event"] == "COMMENT"
    assert ("#discussion_r123" in posted["body"]) == links
    assert bool(posted.get("comments")) == (location and not links)
    if not location:
        assert "## Gemini Review" in posted["body"]


@pytest.mark.parametrize("reference", [True, 0, -1, "123"])
def test_invalid_thread_reference_rejected(publisher, review_file, api, located_review, reference):
    """Model-supplied references are data, never an unchecked URL or command."""
    located_review(None, existing_comment_id=reference)
    with pytest.raises(ValueError, match="comment ID"):
        publisher.publish(review_file, "owner/repo", "12", HEAD, BASE, "main", True)
    assert not api["posted"]


@pytest.mark.parametrize("ready,result", [("true", "success"), ("", "success"), ("true", "failure")])
def test_review_requires_authorized_context(workflow, ready, result):
    context = {"needs": {"prepare": {"result": result, "outputs": {"ready": ready}}}}
    assert bool(workflow_expression(workflow["jobs"]["gemini"]["if"], context)) == (
        ready == "true" and result == "success"
    )
    assert not workflow_expression(workflow["jobs"]["gemini"]["if"], context, cancelled=True)


def test_comment_command_requires_a_trusted_caller(workflow):
    context = {
        "vars": {"CODEX_REVIEW_ENABLED": "true"},
        "github": {
            "event_name": "issue_comment",
            "repository": "owner/repo",
            "ref": "refs/heads/main",
            "workflow_ref": "owner/repo/.github/workflows/ai-review.yml@refs/heads/main",
            "event": {"issue": {"pull_request": {"url": "/pulls/1"}}, "sender": {"type": "User"}},
        },
    }
    prepare = workflow["jobs"]["prepare"]["if"]
    assert workflow_expression(prepare, context)
    context["github"]["workflow_ref"] = "owner/repo/.github/workflows/other.yml@refs/heads/main"
    assert not workflow_expression(prepare, context)


def test_comment_trigger_and_session_isolation(workflow):
    """Only trusted default-branch comment events can enter the persistent review sandbox."""
    jobs = workflow["jobs"]
    for job in (
        jobs["prepare"],
        jobs["publish"],
        load_workflow("ai-review-retarget")["jobs"]["invalidate"],
    ):
        checkout = next(step for step in job["steps"] if "checkout@" in step.get("uses", ""))
        assert checkout["with"]["ref"] == "${{ github.workflow_sha }}"
    gemini = jobs["gemini"]
    checkout = next(step for step in gemini["steps"] if step.get("id") == "trusted")
    assert checkout["with"]["ref"] == "${{ github.workflow_sha }}"
    assert checkout["with"]["persist-credentials"] is False
    assert jobs["prepare"]["permissions"]["pull-requests"] == gemini["permissions"]["pull-requests"] == "read"
    upload = next(step for step in gemini["steps"] if step["name"] == "Upload review result")
    assert upload["if"] == "steps.model.outputs.completed == 'true'"


def test_close_cleanup_is_independent_of_review_eligibility():
    """Every close reaches trusted cleanup even with reviews disabled or the PR in draft."""
    workflow = load_workflow("ai-review-cleanup")
    assert workflow["on"] == {"pull_request_target": {"types": ["closed"]}}
    jobs = workflow["jobs"]
    assert set(jobs) == {"gemini-cleanup-sessions", "legacy-cleanup-sessions"}
    for job in jobs.values():
        assert {"needs", "if", "concurrency"}.isdisjoint(job)
        assert job["timeout-minutes"] == 30
        assert job["permissions"]["actions"] == "read"
        checkout, verify = job["steps"][:2]
        assert checkout["uses"].startswith("actions/checkout@")
        assert {"ref", "repository"}.isdisjoint(checkout["with"])
        assert not checkout["with"].get("allow-unsafe-pr-checkout")
        assert checkout["with"]["persist-credentials"] is False
        assert verify["env"]["TRUSTED_WORKFLOW_SHA"] == "${{ github.workflow_sha }}"
        assert verify["run"] == 'test "$(git rev-parse HEAD)" = "$TRUSTED_WORKFLOW_SHA"'
        assert all("if" not in step and not step.get("continue-on-error") for step in job["steps"])
    gemini = jobs["gemini-cleanup-sessions"]["steps"][-1]
    legacy = jobs["legacy-cleanup-sessions"]["steps"][-1]
    assert "run_gemini_review.py cleanup" in gemini["run"]
    assert legacy["env"] == gemini["env"]
    assert 'if [ -f "$lock" ]; then' in legacy["run"]


@pytest.mark.parametrize("resource_exit,volume_exit", [(0, 0), (17, 0), (0, 23), (17, 23)])
def test_legacy_cleanup_runs_both_operations_under_lock(tmp_path, monkeypatch, resource_exit, volume_exit):
    job = load_workflow("ai-review-cleanup")["jobs"]["legacy-cleanup-sessions"]
    run = job["steps"][-1]["run"].replace("/home/ci-runner/.codex-ci/auth.lock", "auth.lock")
    (tmp_path / "auth.lock").touch()
    monkeypatch.setenv("RESOURCE_EXIT", str(resource_exit))
    monkeypatch.setenv("VOLUME_EXIT", str(volume_exit))
    stub = """
python() {
    if flock --nonblock auth.lock true; then
        echo "cleanup ran without the legacy lock" >&2
        return 99
    fi
    echo "$*"
    case "$1" in
        .github/scripts/cleanup_ai_review_resources.py) return "$RESOURCE_EXIT" ;;
        .github/scripts/manage_ai_review_session.py) return "$VOLUME_EXIT" ;;
        *) return 99 ;;
    esac
}
"""
    result = subprocess.run(
        ["bash", "-c", stub + run], cwd=tmp_path, capture_output=True, text=True, timeout=5, check=False
    )
    assert result.stdout.splitlines() == [
        ".github/scripts/cleanup_ai_review_resources.py",
        ".github/scripts/manage_ai_review_session.py cleanup",
    ], result.stderr
    assert result.returncode == (volume_exit or resource_exit)


def test_auth_maintenance_only_runs_on_schedule_or_dispatch():
    workflow = load_workflow("ai-review-auth-maintenance")
    assert set(workflow["on"]) == {"schedule", "workflow_dispatch"}
    assert set(workflow["jobs"]) == {"gemini-auth-maintenance"}
    job = workflow["jobs"]["gemini-auth-maintenance"]
    assert job["steps"][-1]["run"] == (
        "python .github/scripts/run_gemini_review.py auth-maintenance --model gemini-4-neon-high"
    )
    assert workflow_expression(job["if"], {"vars": {"CODEX_REVIEW_ENABLED": "true"}})
    assert not workflow_expression(
        job["if"], {"vars": {"AI_REVIEW_ENABLED": "false", "CODEX_REVIEW_ENABLED": "true"}}
    )


@pytest.mark.parametrize(
    "completed,outcomes,cancel_after,waits,publishes",
    [
        (True, ("success",), None, [], True),
        (True, ("failure", "success"), None, [10], True),
        (True, ("failure", "failure", "success"), None, [10, 30], True),
        (True, ("failure", "failure", "failure"), None, [10, 30], False),
        (False, (), None, [], False),
        (True, (), 0, [], False),
        (True, ("failure",), 1, [], False),
        (True, ("failure", "failure"), 2, [10], False),
        (True, ("cancelled",), None, [], False),
        (True, ("failure", "failure", "cancelled"), None, [10, 30], False),
    ],
)
def test_review_upload_retries_preserve_publish_gate(
    workflow, completed, outcomes, cancel_after, waits, publishes
):
    """Evaluate real step gates, including outcome before continue-on-error conversion."""
    jobs = workflow["jobs"]
    steps = jobs["gemini"]["steps"]
    first = next(i for i, step in enumerate(steps) if step["name"] == "Upload review result")
    last = next(i for i, step in enumerate(steps) if step.get("id") == "upload_review_final") + 1
    context: dict[str, Any] = {"steps": {"model": {"outputs": {"completed": "true" if completed else ""}}}}
    cancelled = cancel_after == 0
    success = True
    attempts = 0
    actual_waits = []
    for step in steps[first:last]:
        if not workflow_expression(
            step["if"], context, cancelled=cancelled, success=success and not cancelled
        ):
            if "id" in step:
                context["steps"][step["id"]] = {"outcome": "skipped", "conclusion": "skipped"}
            continue
        if "uses" not in step:
            assert step["run"].startswith("sleep ")
            actual_waits.append(int(step["run"].removeprefix("sleep ")))
            continue
        outcome = outcomes[attempts]
        attempts += 1
        conclusion = "success" if outcome == "failure" and step.get("continue-on-error", False) else outcome
        context["steps"][step["id"]] = {"outcome": outcome, "conclusion": conclusion}
        success = success and conclusion == "success"
        cancelled = cancelled or outcome == "cancelled" or attempts == cancel_after
    assert attempts == len(outcomes)
    assert actual_waits == waits
    publish_context = {
        "steps": {"trusted": {"outcome": "success"}},
        "needs": {
            "gemini": {
                "result": "cancelled" if cancelled else "success" if success else "failure",
                "outputs": context["steps"]["model"]["outputs"],
            }
        },
    }
    download = next(step for step in jobs["publish"]["steps"] if step.get("id") == "gemini_result")
    assert bool(workflow_expression(download["if"], publish_context, cancelled=cancelled)) == publishes


def test_review_upload_attempts_replace_only_current_run_artifact(workflow):
    """Partial uploads cannot conflict on retry, and the final failure stays fatal."""
    steps = workflow["jobs"]["gemini"]["steps"]
    uploads = [step for step in steps if step.get("id", "").startswith("upload_review")]
    assert len(uploads) == 3
    expected = {
        "name": "gemini-review-${{ github.run_id }}-${{ github.run_attempt }}",
        "path": "${{ steps.model.outputs.artifact }}",
        "if-no-files-found": "error",
        "retention-days": 1,
        "compression-level": 9,
        "include-hidden-files": False,
        "overwrite": True,
    }
    for upload in uploads:
        assert upload["uses"] == "actions/upload-artifact@043fb46d1a93c77aae656e7c1c64a875d1fc6a0a"
        assert upload["timeout-minutes"] == 2
        assert upload["with"] == expected
    assert all(upload["continue-on-error"] for upload in uploads[:2])
    assert not uploads[-1].get("continue-on-error", False)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
