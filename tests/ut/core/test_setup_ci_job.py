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
import re
import subprocess
import tarfile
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


@pytest.mark.parametrize(
    ("install", "targets", "runtime", "needs_hccp"),
    [
        ("true", "build_package_a2a3;build_package_sim", "sim-onboard-cann", True),
        ("true", "build_package_sim;build_package_a2a3", "sim", True),
        ("true", "", "sim-onboard-cann", True),
        ("true", "", "sim", False),
        ("true", "build_package_sim", "sim-onboard-cann", False),
        ("true", "build_package_a5;build_package_sim", "sim-onboard-cann", False),
        ("false", "build_package_a2a3", "sim-onboard-cann", False),
    ],
)
def test_rdma_preparation(tmp_path: Path, install: str, targets: str, runtime: str, needs_hccp: bool) -> None:
    action = (ROOT / ".github/actions/setup-ci-job/action.yml").read_text()
    start = action.index('        if [[ "$INSTALL_TOOLCHAIN" == true &&')
    end = action.index('        if [ -n "${RUNTIME_TARGETS:-}" ]; then', start)
    script = textwrap.dedent(action[start:end])
    # Keep the real extraction and checksum verification, with a tiny offline archive.
    headers = {
        "libibverbs/verbs.h": "infiniband/verbs.h",
        "libibverbs/verbs_api.h": "infiniband/verbs_api.h",
        "kernel-headers/rdma/ib_user_ioctl_verbs.h": "infiniband/ib_user_ioctl_verbs.h",
        "kernel-headers/rdma/ib_user_verbs.h": "rdma/ib_user_verbs.h",
    }
    archive = tmp_path / "fixture.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for path in headers:
            tar.addfile(tarfile.TarInfo(f"rdma-core-test/{path}"))
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    script = re.sub(r"rdma_revision=[0-9a-f]{40}", "rdma_revision=test", script)
    script = re.sub(r"rdma_sha256=[0-9a-f]{64}", f"rdma_sha256={digest}", script)
    helper = tmp_path / "runtime/tools/ci/prepare_a2a3_rdma.sh"
    helper.parent.mkdir(parents=True)
    helper.write_text(
        "mkdir -p runtime/build/ci-rdma/hcomm\n"
        "echo 'export PTO_HCCP_INCLUDE_DIR=/test/include' > runtime/build/ci-rdma/env.sh\n"
    )
    github_env = tmp_path / "github_env"
    github_env.touch()
    result = subprocess.run(
        [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            'git() { [[ "$*" == *"rev-parse HEAD" ]] && echo 0123456789abcdef; }\n'
            'curl() { cp fixture.tar.gz "${@: -1}"; }\n'
            + script
            + "if [[ -d runtime/build ]]; then printenv PTO_HCCP_INCLUDE_DIR CMAKE_INCLUDE_PATH; fi\n"
            + 'echo "$simpler_rt"\n',
        ],
        cwd=tmp_path,
        env={
            "PATH": os.environ["PATH"],
            "GITHUB_ENV": str(github_env),
            "CMAKE_INCLUDE_PATH": "/existing",
            "INSTALL_TOOLCHAIN": install,
            "RUNTIME_TARGETS": targets,
            "simpler_rt": runtime,
        },
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    # The wheel builder runs in this step, before GitHub applies GITHUB_ENV.
    if needs_hccp:
        include = tmp_path.resolve() / "runtime/build/ci-rdma/include"
        for header in headers.values():
            assert (include / header).is_file()
        rdma_id = hashlib.sha256(f"0123456789abcdef-{digest}".encode()).hexdigest()[:12]
        assert result.stdout.splitlines() == [
            "/test/include",
            f"{include}:/existing",
            f"{runtime}-rdma{rdma_id}",
        ]
        assert github_env.read_text().splitlines() == [
            "PTO_HCCP_INCLUDE_DIR=/test/include",
            f"CMAKE_INCLUDE_PATH={include}:/existing",
        ]
    else:
        assert result.stdout.splitlines() == [runtime]
        assert not github_env.read_text()
        assert not (tmp_path / "runtime/build").exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
