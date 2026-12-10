# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise the CI wheel cache using the action's shell and local download fixtures."""

import hashlib
import os
import subprocess
import textwrap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


def _cache_script() -> str:
    action = (ROOT / ".github/actions/setup-ci-job/action.yml").read_text()
    # Execute the real download/cache block without toolchain activation or pip.
    start = action.index('        PTOAS_ARCH="$(uname -m)"')
    end = action.index("        # activate.sh gives both", start)
    return textwrap.dedent(action[start:end])


def _run_cache(cache: Path, payload: Path, arch: str, digest: str) -> subprocess.CompletedProcess[str]:
    mocks = """
uname() { printf '%s\n' "$TEST_ARCH"; }
curl() {
    # Older self-hosted runners reject this option before starting a download.
    for arg in "$@"; do
        if [ "$arg" = --retry-all-errors ]; then
            printf 'curl: option --retry-all-errors: is unknown\n' >&2
            return 2
        fi
    done
    printf 'download\n'
    cp "$TEST_PAYLOAD" "${@: -1}"
}
"""
    return subprocess.run(
        ["bash", "-euo", "pipefail", "-c", mocks + _cache_script()],
        env={
            **os.environ,
            "TEST_ARCH": arch,
            "TEST_PAYLOAD": str(payload),
            "PTOAS_CACHE_DIR": str(cache),
            "PTOAS_VERSION": "v0.72",
            "PTOAS_SHA256_AARCH64": digest,
            "PTOAS_SHA256_X86_64": digest,
        },
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )


def _wheel_name(arch: str) -> str:
    return f"ptoas-0.72-cp310-cp310-manylinux_2_34_{arch}.whl"


@pytest.mark.parametrize("arch", ["aarch64", "x86_64"])
def test_republished_wheel_ignores_old_cache_and_reuses_verified_download(tmp_path: Path, arch: str) -> None:
    cache = tmp_path / "shared cache"
    cache.mkdir()
    old = b"original release"
    new = b"republished release"
    name = _wheel_name(arch)
    # Both the historical flat cache and an older digest must remain untouched.
    legacy = cache / name
    legacy.write_bytes(old)
    old_digest = hashlib.sha256(old).hexdigest()
    old_path = cache / old_digest / name
    old_path.parent.mkdir()
    old_path.write_bytes(old)
    payload = tmp_path / "download"
    payload.write_bytes(new)
    digest = hashlib.sha256(new).hexdigest()

    result = _run_cache(cache, payload, arch, digest)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Cache miss" in result.stdout
    assert (cache / digest / name).read_bytes() == new
    assert legacy.read_bytes() == old
    assert old_path.read_bytes() == old
    assert not list(cache.rglob(".ptoas-*"))

    # A valid cache hit must work even when downloading is impossible.
    payload.unlink()
    result = _run_cache(cache, payload, arch, digest)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Cache hit" in result.stdout
    assert "download\n" not in result.stdout


@pytest.mark.parametrize("arch", ["aarch64", "x86_64"])
def test_invalid_download_is_never_published(tmp_path: Path, arch: str) -> None:
    payload = tmp_path / "download"
    payload.write_bytes(b"invalid release")
    digest = hashlib.sha256(b"expected release").hexdigest()
    cache = tmp_path / "cache"
    result = _run_cache(cache, payload, arch, digest)
    assert result.returncode != 0
    assert "FAILED" in result.stdout
    assert not list(cache.rglob("*.whl"))
    assert not list(cache.rglob(".ptoas-*"))


@pytest.mark.parametrize("same_pin", [False, True])
def test_concurrent_jobs_preserve_each_pinned_wheel(tmp_path: Path, same_pin: bool) -> None:
    cache = tmp_path / "cache"
    payloads = [tmp_path / "first", tmp_path / "second"]
    payloads[0].write_bytes(b"first release")
    payloads[1].write_bytes(b"first release" if same_pin else b"second release")
    digests = [hashlib.sha256(path.read_bytes()).hexdigest() for path in payloads]
    # Same-version jobs may share a pin or use different republished assets.
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(_run_cache, cache, payload, "aarch64", digest)
            for payload, digest in zip(payloads, digests)
        ]
        results = [future.result() for future in futures]
    for result in results:
        assert result.returncode == 0, result.stdout + result.stderr
    for payload, digest in zip(payloads, digests):
        assert (cache / digest / _wheel_name("aarch64")).read_bytes() == payload.read_bytes()
    assert not list(cache.rglob(".ptoas-*"))


def _bundle_activate_ld_sanitize_script() -> str:
    action = (ROOT / ".github/actions/setup-ci-job/action.yml").read_text()
    start = action.index('        _PYPTO_LD_CLEAN=""')
    end = action.index("        # BASH_SOURCE, not $GITHUB_WORKSPACE:", start)
    return textwrap.dedent(action[start:end])


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, None),
        ("", None),
        (":", None),
        (":::", None),
        ("/opt/pypto/lib:", "/opt/pypto/lib"),
        (":/opt/pypto/lib", "/opt/pypto/lib"),
        (":/a::/b with space:/c:", "/a:/b with space:/c"),
        ("/a:/b", "/a:/b"),
    ],
)
def test_bundle_activate_sanitizes_ld_library_path(raw: str | None, expected: str | None) -> None:
    env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    if raw is not None:
        env["LD_LIBRARY_PATH"] = raw
    script = (
        _bundle_activate_ld_sanitize_script()
        + '\nif [ "${LD_LIBRARY_PATH+x}" = x ]; then\n'
        + '  printf "SET:%s\\n" "$LD_LIBRARY_PATH"\n'
        + "else\n"
        + '  printf "UNSET\\n"\n'
        + "fi\n"
    )
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    if expected is None:
        assert result.stdout == "UNSET\n"
    else:
        assert result.stdout == f"SET:{expected}\n"


def test_setup_ci_job_exports_per_job_tmpdir() -> None:
    action = (ROOT / ".github/actions/setup-ci-job/action.yml").read_text()
    assert 'echo "TMPDIR=$RUNNER_TEMP/pypto-tmp" >> "$GITHUB_ENV"' in action
    assert action.count('echo "_PYPTO_TMPDIR=$RUNNER_TEMP/pypto-tmp" >> activate.sh') == 2
    assert action.count('export TMPDIR="$_PYPTO_TMPDIR"') == 2


def test_unit_tests_step_isolates_stray_runner_ptoas(tmp_path: Path) -> None:
    workflow = (ROOT / ".github/workflows/ci-full.yml").read_text()
    start = workflow.index('          PTOAS_ROOT="$(mktemp -d "$RUNNER_TEMP/pypto-ut-no-ptoas.XXXXXX")"')
    end = workflow.index("          python -m pytest tests/ut tests/lint", start)
    snippet = textwrap.dedent(workflow[start:end])

    stray = tmp_path / "home-local-bin"
    stray.mkdir()
    (stray / "ptoas").write_text("#!/bin/sh\necho 'ptoas 0.58'\n")
    (stray / "ptoas").chmod(0o755)
    bundle = tmp_path / "toolchain/bin"
    bundle.mkdir(parents=True)
    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir()

    env = os.environ.copy()
    env["RUNNER_TEMP"] = str(runner_temp)
    env["_PYPTO_TOOLCHAIN"] = str(tmp_path / "toolchain")
    env["PATH"] = f"{bundle}:{stray}:/usr/bin:/bin"
    probe = (
        snippet
        + '\n[ -d "$PTOAS_ROOT" ]\n'
        + "if command -v ptoas >/dev/null 2>&1; then exit 1; fi\n"
        + 'printf "%s\\n" "$PATH"\n'
    )
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    cleaned_entries = result.stdout.strip().split(":")
    assert str(bundle) in cleaned_entries
    assert str(stray) not in cleaned_entries
    assert "/usr/bin" in cleaned_entries


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
