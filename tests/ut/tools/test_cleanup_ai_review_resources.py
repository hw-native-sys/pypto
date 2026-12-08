# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise cancelled-review recovery without touching host Docker resources."""

import importlib.util
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
LABEL = "org.pypto.gemini-review."


@pytest.fixture
def cleaner(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / ".github/scripts"))
    spec = importlib.util.spec_from_file_location(
        "cleanup_ai_review_resources", ROOT / ".github/scripts/cleanup_ai_review_resources.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def host(cleaner, monkeypatch):
    """Model Docker's label-filtered listing and exact GitHub attempt responses."""
    state: dict[str, Any] = {"network": {}, "container": {}, "runs": {}, "removed": [], "calls": []}

    def command(*args):
        state["calls"].append(args)
        if args[0] == "gh":
            endpoint = args[-1].split("/")
            assert endpoint[:5] == ["repos", "owner", "repo", "actions", "runs"]
            record = state["runs"][(endpoint[5], endpoint[7])]
            if isinstance(record, Exception):
                raise record
            return json.dumps(record)
        assert args[0] == "docker" and args[1] in {"network", "container"}
        kind, action = args[1:3]
        if action == "ls":
            assert "--no-trunc" in args
            assert ("--all" in args) == (kind == "container")
            if "--quiet" in args:
                return "\n".join(state[kind])
            key, expected = args[args.index("--filter") + 1].removeprefix("label=").split("=")
            prefix = key.removesuffix("repository")
            assert prefix == LABEL and args[-1] == cleaner.RESOURCE_FORMAT
            return "\n".join(
                json.dumps([identity, labels.get(prefix + "run", ""), labels.get(prefix + "attempt", "")])
                for identity, labels in state[kind].items()
                if labels.get(key) == expected
            )
        assert action == "rm"
        identity = args[-1]
        assert ("--force" in args) == (kind == "container")
        state["removed"].append((kind, identity))
        del state[kind][identity]
        return ""

    monkeypatch.setattr(cleaner, "command", command)
    return state


def add_attempt(host, run="100", attempt="1", *, status="completed", repository="42"):
    labels = {LABEL + "repository": repository, LABEL + "run": run, LABEL + "attempt": attempt}
    for kind in ("container", "network"):
        host[kind][f"{kind}-{run}-{attempt}"] = labels.copy()
    host["runs"][(run, attempt)] = {
        "id": int(run),
        "run_attempt": int(attempt),
        "repository": {"id": int(repository), "full_name": "owner/repo"},
        "path": ".github/workflows/neon-review.yml",
        "status": status,
        "conclusion": "cancelled",
    }


def test_gemini_cancellation_finishes_during_launcher_cleanup(cleaner, host, monkeypatch):
    add_attempt(host, repository="43")
    labels = {
        "org.pypto.gemini-review.repository": "42",
        "org.pypto.gemini-review.run": "100",
        "org.pypto.gemini-review.attempt": "1",
    }
    host["container"].update({"gemini": labels, "sidecar": labels})
    host["network"].update(
        {
            "private": labels,
            "shared": {},
            "other-attempt": dict(labels, **{"org.pypto.gemini-review.attempt": "2"}),
        }
    )
    docker = cleaner.command
    attempts = {"sidecar": 0, "private": 0}

    def racing_docker(*args):
        identity = args[-1]
        if args[2] == "rm" and identity in attempts:
            attempts[identity] += 1
            if identity == "sidecar":
                if attempts[identity] == 2:
                    del host["container"][identity]  # The launcher finished the concurrent removal.
                raise subprocess.CalledProcessError(1, args, stderr="container removal in progress")
            if attempts[identity] == 1:
                raise subprocess.CalledProcessError(1, args, stderr="network has active endpoints")
        return docker(*args)

    monkeypatch.setattr(cleaner, "command", racing_docker)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    cleaner.reconcile("owner/repo", "42", current_attempt=("100", "1"))
    assert attempts == {"sidecar": 2, "private": 2}
    assert host["removed"] == [("container", "gemini"), ("network", "private")]
    assert set(host["container"]) == {"container-100-1"}
    assert set(host["network"]) == {"network-100-1", "shared", "other-attempt"}
    assert all(call[0] != "gh" for call in host["calls"])


@pytest.mark.parametrize(
    "conclusion,workflow",
    [
        ("cancelled", "neon-review.yml"),
        ("failure", "ai-review.yml"),
        ("success", "neon-review-retarget.yml"),
        ("timed_out", "ai-review-retarget.yml@refs/heads/main"),
    ],
)
def test_completed_attempt_releases_containers_before_networks(cleaner, host, conclusion, workflow):
    add_attempt(host)
    host["runs"][("100", "1")].update(conclusion=conclusion, path=f".github/workflows/{workflow}")
    cleaner.reconcile("owner/repo", "42")
    assert host["removed"] == [("container", "container-100-1"), ("network", "network-100-1")]
    cleaner.reconcile("owner/repo", "42")  # Cleanup is idempotent.
    assert not host["network"] and not host["container"]


@pytest.mark.parametrize("status", ["in_progress", "queued", "waiting", "pending", None])
def test_active_or_unknown_status_retains_resources(cleaner, host, status):
    add_attempt(host, status=status)
    cleaner.reconcile("owner/repo", "42")
    assert not host["removed"]


def test_rerun_retains_active_attempt_and_cleans_old_attempt(cleaner, host):
    add_attempt(host)
    add_attempt(host, attempt="2", status="in_progress")
    cleaner.reconcile("owner/repo", "42")
    assert host["removed"] == [("container", "container-100-1"), ("network", "network-100-1")]
    assert "container-100-2" in host["container"] and "network-100-2" in host["network"]


@pytest.mark.parametrize(
    "error", [subprocess.CalledProcessError(1, ["gh"]), subprocess.TimeoutExpired("gh", 30)]
)
def test_unverifiable_owner_aborts_before_any_removal(cleaner, host, error):
    add_attempt(host)
    add_attempt(host, run="101")
    host["runs"][("101", "1")] = error
    with pytest.raises(type(error)):
        cleaner.reconcile("owner/repo", "42")
    assert not host["removed"]


@pytest.mark.parametrize(
    "change",
    [
        {"id": 101},
        {"run_attempt": 2},
        {"repository": {"id": 43, "full_name": "owner/repo"}},
        {"repository": {"id": 42, "full_name": "other/repo"}},
        {"path": ".github/workflows/codex-review.yml"},
        {"path": ".github/workflows/neon-review-cleanup.yml"},
        {"path": None},
    ],
)
def test_wrong_github_identity_never_authorizes_removal(cleaner, host, change):
    add_attempt(host)
    host["runs"][("100", "1")].update(change)
    with pytest.raises(ValueError, match="Unexpected workflow identity"):
        cleaner.reconcile("owner/repo", "42")
    assert not host["removed"]


def test_foreign_legacy_and_shared_resources_are_untouched(cleaner, host):
    add_attempt(host, repository="43")
    retired = {
        "org.pypto.codex-review.repository": "42",
        "org.pypto.codex-review.run": "100",
        "org.pypto.codex-review.attempt": "1",
    }
    host["network"].update({"egress": {}, "codex-network": retired})
    host["container"].update({"relay": {}, "codex-proxy-100-1-12345": {}})
    cleaner.reconcile("owner/repo", "42")
    assert not host["removed"]
    assert not any(call[0] == "gh" for call in host["calls"])


@pytest.mark.parametrize("field,value", [("run", ""), ("attempt", ""), ("attempt", "invalid")])
def test_incomplete_or_invalid_ownership_is_preserved(cleaner, host, field, value):
    add_attempt(host)
    for kind in ("container", "network"):
        host[kind][f"{kind}-100-1"][LABEL + field] = value
    cleaner.reconcile("owner/repo", "42")
    assert not host["removed"]


def test_labelled_container_without_private_network_is_recovered(cleaner, host):
    add_attempt(host)
    host["network"].clear()
    cleaner.reconcile("owner/repo", "42")
    assert host["removed"] == [("container", "container-100-1")]


@pytest.mark.parametrize("kind", ["container", "network"])
@pytest.mark.parametrize("still_exists", [False, True])
def test_failed_removal_rechecks_existence(cleaner, monkeypatch, kind, still_exists):
    """Ignore concurrent deletion, but propagate failures for resources still present."""

    def command(*args):
        if args[2] == "rm":
            raise subprocess.CalledProcessError(1, args, stderr="Docker error")
        assert args[:3] == ("docker", kind, "ls")
        assert ("--all" in args) == (kind == "container")
        return "abc123" if still_exists else ""

    monkeypatch.setattr(cleaner, "command", command)
    monkeypatch.setattr(cleaner, "REMOVAL_RETRY_SECONDS", 0)
    if still_exists:
        with pytest.raises(subprocess.CalledProcessError):
            cleaner.remove(kind, "abc123")
    else:
        cleaner.remove(kind, "abc123")


def test_workflow_uses_trusted_cleaner_after_gemini_runs():
    workflow = yaml.safe_load((ROOT / ".github/workflows/neon-review.yml").read_text())
    job = workflow["jobs"]["gemini"]
    trusted = next(step for step in job["steps"] if step.get("id") == "trusted")
    assert trusted["with"]["ref"] == "${{ github.workflow_sha }}"
    assert job["permissions"]["actions"] == "read"
    cleanup, remove_files = job["steps"][-2:]
    assert cleanup["run"] == "python .github/scripts/cleanup_ai_review_resources.py --current-gemini"
    assert cleanup["if"] == (
        "${{ always() && steps.trusted.outcome == 'success' && steps.model.outcome != 'skipped' }}"
    )
    assert cleanup["timeout-minutes"] == 2
    assert "REVIEW_DIR" in remove_files["env"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
