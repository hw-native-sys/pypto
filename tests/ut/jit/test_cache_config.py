# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Public cache policy precedence and immutable statistics snapshots."""

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace

import pypto
import pytest
from pypto._artifact_contract import ArtifactExecutionMode
from pypto._cache_config import capture_cache_config, record_miss, record_stats
from pypto._identity import ToolchainIdentity, digest_record
from pypto.jit import _persistent, _toolchain
from pypto.jit.artifact_cache import ArtifactBuild, ArtifactHandle, BuildDisposition, LookupStatus
from pypto.jit.cache import CacheKey
from pypto.runtime import RunConfig


@pytest.fixture(autouse=True)
def clean_policy(monkeypatch):
    pypto.configure_cache(None)
    for name in ("PYPTO_CACHE", "PYPTO_CACHE_DIR", "PYPTO_CACHE_READONLY"):
        monkeypatch.delenv(name, raising=False)
    yield
    pypto.configure_cache(None)


def test_default_and_complete_precedence(tmp_path, monkeypatch):
    assert not capture_cache_config(None).enabled
    monkeypatch.setenv("PYPTO_CACHE", "1")
    monkeypatch.setenv("PYPTO_CACHE_DIR", str(tmp_path / "environment"))
    assert capture_cache_config(None).enabled
    process = pypto.CacheConfig(enabled=True, root=tmp_path / "process", readonly=True)
    pypto.configure_cache(process)
    assert capture_cache_config(None) == process
    local = capture_cache_config(pypto.CacheConfig())
    assert not local.enabled and not local.readonly
    assert local.root != process.root
    pypto.configure_cache(None)
    assert capture_cache_config(None).root == tmp_path / "environment"


@pytest.mark.parametrize("name", ["PYPTO_CACHE", "PYPTO_CACHE_READONLY"])
@pytest.mark.parametrize("value", ["", "true", "false", "2", " 1"])
def test_environment_booleans_are_strict(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        capture_cache_config(None)
    # Explicit policy replaces malformed lower-precedence environment too.
    assert not capture_cache_config(pypto.CacheConfig()).enabled


def test_config_capture_is_immutable(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pypto.configure_cache(pypto.CacheConfig(enabled=True, root=Path("relative")))
    captured = capture_cache_config(None)
    pypto.configure_cache(pypto.CacheConfig())
    assert captured.enabled and captured.root == tmp_path / "relative"
    with pytest.raises(FrozenInstanceError):
        setattr(captured, "enabled", False)
    assert RunConfig(cache_config=captured).cache_config is captured
    assert "cache_config" not in RunConfig(cache_config=captured).compile_kwargs()


def test_statistics_are_thread_safe_snapshots():
    before = pypto.cache_stats()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(
            pool.map(
                lambda _: record_stats(requests=1, preparation_requests=1, preparation_builds=1), range(100)
            )
        )
    after = pypto.cache_stats()
    assert after.requests - before.requests == 100
    assert after.preparation_requests - before.preparation_requests == 100
    assert after.preparation_builds - before.preparation_builds == 100
    assert after.preparation_hits == before.preparation_hits
    assert after.preparation_bypasses == before.preparation_bypasses
    assert pypto.cache_stats() == after
    with pytest.raises(FrozenInstanceError):
        setattr(after, "requests", 0)


@pytest.mark.parametrize(
    "values", [{"enabled": 1}, {"root": "cache"}, {"extra_source_paths": []}, {"extra_fingerprint": 3}]
)
def test_invalid_explicit_config(values):
    with pytest.raises(TypeError):
        pypto.CacheConfig(**values)


def test_disabled_policy_does_not_probe_filesystem(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("disabled dispatch probed the filesystem")

    monkeypatch.setattr(Path, "resolve", forbidden)
    assert not capture_cache_config(None).enabled
    assert not capture_cache_config(pypto.CacheConfig(root=Path("unused"))).enabled


def test_cache_policy_does_not_change_compiler_or_launcher_options():
    ordinary = RunConfig()
    cached = RunConfig(cache_config=pypto.CacheConfig(enabled=True))
    assert cached.compile_options() == ordinary.compile_options()
    assert cached.run_options() == ordinary.run_options()


def test_record_miss_updates_last_miss_reason_without_incrementing_counters():
    before = pypto.cache_stats()
    record_miss("differing identity fields: toolchain.ptoas")
    after = pypto.cache_stats()
    assert after.last_miss_reason == "differing identity fields: toolchain.ptoas"
    assert after.misses == before.misses
    assert after.bypasses == before.bypasses


def _make_toolchain_identity(monkeypatch, *, ptoas="ptoas-1", epoch=None):
    monkeypatch.setattr(_toolchain, "_incore_compile_options", lambda compiler: ())
    component = _toolchain.ComponentInputs(unavailable_reason=None, reported_version="same")
    ptoas_component = _toolchain.ComponentInputs(unavailable_reason=None, reported_version=ptoas)
    inputs = _toolchain.ToolchainInputs(component, component, component, ptoas_component, component)
    monkeypatch.setattr(_toolchain, "_identities", {})
    monkeypatch.setattr(_toolchain, "find_ptoas_binary", lambda: ptoas)
    monkeypatch.setattr(_toolchain, "_selected_compiler", lambda platform: None)
    monkeypatch.setattr("pypto.jit._build_identity.discover_builds", lambda *args: inputs)
    monkeypatch.setenv("PYPTO_CACHE_IDENTITY", "build")
    if epoch is None:
        monkeypatch.delenv("PYPTO_CACHE_EPOCH", raising=False)
    else:
        monkeypatch.setenv("PYPTO_CACHE_EPOCH", epoch)
    return _toolchain.capture_toolchain("a2a3sim", "tensormap_and_ringbuffer")


def test_miss_diagnostic_sidecar_roundtrip_and_readonly(tmp_path, monkeypatch, caplog):
    cache_root = tmp_path / "cache"
    private_root = tmp_path / "private"
    sentinel_env = "secret-hash-seed-987654"
    monkeypatch.setenv("PYTHONHASHSEED", sentinel_env)
    monkeypatch.setattr(_persistent, "_default_private_root", lambda root: private_root)
    monkeypatch.setattr(_persistent, "_finish_persistent_build", lambda *args, **kwargs: "compiled")
    monkeypatch.setattr(_persistent, "_lookup_or_restore", lambda *args, **kwargs: (LookupStatus.MISS, None))

    def fake_get_or_build(self, key, spec, builder):
        return ArtifactBuild(
            BuildDisposition.PUBLISHED,
            handle=ArtifactHandle(self._slot(key, spec), key, spec, self.root),
        )

    monkeypatch.setattr(_persistent.JITArtifactStore, "get_or_build", fake_get_or_build)

    owner_a = SimpleNamespace(_artifact_objects={})
    key_a = CacheKey("src-a", "a2a3sim", None, (), None, (("k", 1),))
    id_a = _make_toolchain_identity(monkeypatch, ptoas="ptoas-1", epoch="epoch-secret-1")
    monkeypatch.setattr(_persistent, "capture_toolchain", lambda *args: id_a)

    cfg_rw = pypto.CacheConfig(enabled=True, root=cache_root, readonly=False)
    target = _persistent.PersistentTarget("a2a3sim", "tensormap_and_ringbuffer", distributed=False)
    _persistent.resolve_persistent(
        owner_a, key_a, cfg_rw, lambda **kw: "compiled", lambda: "src-a", target=target
    )

    diag_files = list((cache_root / ".diagnostics").glob("*.json"))
    assert len(diag_files) == 1
    raw_sidecar = diag_files[0].read_text(encoding="utf-8")
    assert sentinel_env not in raw_sidecar
    assert "epoch-secret-1" not in raw_sidecar
    sidecar = json.loads(raw_sidecar)
    assert sidecar["schema"] == 1
    assert "toolchain.ptoas" in sidecar["fields"]
    assert "build_context.PYPTO_CACHE_EPOCH" in sidecar["fields"]
    assert "semantic_environment.PYTHONHASHSEED" in sidecar["fields"]
    assert "specialization" in sidecar["fields"]
    assert "kind" in sidecar["fields"]
    assert "contract" in sidecar["fields"]

    # Cross-request miss in readonly mode diffs the sidecar without writing to cache_root.
    before_files = {p.relative_to(cache_root): p.read_bytes() for p in cache_root.rglob("*") if p.is_file()}
    owner_b = SimpleNamespace(_artifact_objects={})
    id_b = _make_toolchain_identity(monkeypatch, ptoas="ptoas-2", epoch="epoch-secret-2")
    monkeypatch.setattr(_persistent, "capture_toolchain", lambda *args: id_b)
    monkeypatch.setenv("PYTHONHASHSEED", "different-seed")
    cfg_ro = pypto.CacheConfig(enabled=True, root=cache_root, readonly=True)
    target_b = _persistent.PersistentTarget(
        "a2a3sim", "tensormap_and_ringbuffer", distributed=False, contract=ArtifactExecutionMode.KERNEL
    )
    key_b = CacheKey("src-a", "a2a3sim", None, (), None, (("k", 2),))
    with caplog.at_level(logging.INFO, logger=_persistent.logger.name):
        _persistent.resolve_persistent(
            owner_b, key_b, cfg_ro, lambda **kw: "compiled", lambda: "src-a", target=target_b
        )
    after_files = {p.relative_to(cache_root): p.read_bytes() for p in cache_root.rglob("*") if p.is_file()}
    assert after_files == before_files
    reason = pypto.cache_stats().last_miss_reason
    assert reason is not None
    assert "toolchain.ptoas" in reason
    assert "build_context.PYPTO_CACHE_EPOCH" in reason
    assert "semantic_environment.PYTHONHASHSEED" in reason
    assert "specialization" in reason
    assert "contract" in reason
    assert "epoch-secret-2" not in reason
    assert "different-seed" not in reason
    assert "Persistent JIT cache miss:" in caplog.text


def test_readonly_never_writes_diagnostic_sidecar(tmp_path, monkeypatch):
    cache_root = tmp_path / "ro-cache"
    private_root = tmp_path / "private"
    identity = ToolchainIdentity(
        pypto=digest_record("p"),
        runtime=digest_record("r"),
        pto_isa=digest_record("i"),
        ptoas=digest_record("a"),
        device_toolchain=digest_record("d"),
    )
    monkeypatch.setattr(_persistent, "capture_toolchain", lambda *args: identity)
    monkeypatch.setattr(_persistent, "_default_private_root", lambda root: private_root)
    monkeypatch.setattr(_persistent, "_finish_persistent_build", lambda *args, **kwargs: "compiled")
    monkeypatch.setattr(_persistent, "_lookup_or_restore", lambda *args, **kwargs: (LookupStatus.MISS, None))
    monkeypatch.setattr(
        _persistent.JITArtifactStore,
        "get_or_build",
        lambda self, key, spec, builder: ArtifactBuild(BuildDisposition.PRIVATE, value="compiled"),
    )
    owner = SimpleNamespace(_artifact_objects={})
    key = CacheKey("src-ro", "a2a3sim", None, (), None, ())
    cfg = pypto.CacheConfig(enabled=True, root=cache_root, readonly=True)
    target = _persistent.PersistentTarget("a2a3sim", "tensormap_and_ringbuffer", distributed=False)
    _persistent.resolve_persistent(owner, key, cfg, lambda **kw: "compiled", lambda: "src-ro", target=target)
    assert not cache_root.exists()


def test_cache_hit_never_reads_or_writes_diagnostic_sidecar(tmp_path, monkeypatch):
    cache_root = tmp_path / "hit-cache"
    private_root = tmp_path / "private"
    identity = ToolchainIdentity(
        pypto=digest_record("p"),
        runtime=digest_record("r"),
        pto_isa=digest_record("i"),
        ptoas=digest_record("a"),
        device_toolchain=digest_record("d"),
    )
    monkeypatch.setattr(_persistent, "capture_toolchain", lambda *args: identity)
    monkeypatch.setattr(_persistent, "_default_private_root", lambda root: private_root)
    monkeypatch.setattr(
        _persistent, "_lookup_or_restore", lambda *args, **kwargs: (LookupStatus.HIT, "hit-obj")
    )

    def forbidden(*args, **kwargs):
        pytest.fail("cache hit must not touch diagnostic sidecar")

    monkeypatch.setattr(_persistent, "_read_diagnostics", forbidden)
    monkeypatch.setattr(_persistent, "_write_diagnostics", forbidden)
    monkeypatch.setattr(_persistent, "_diagnose_miss", forbidden)

    owner = SimpleNamespace(_artifact_objects={})
    key = CacheKey("src-hit", "a2a3sim", None, (), None, ())
    cfg = pypto.CacheConfig(enabled=True, root=cache_root, readonly=False)
    target = _persistent.PersistentTarget("a2a3sim", "tensormap_and_ringbuffer", distributed=False)
    assert (
        _persistent.resolve_persistent(
            owner, key, cfg, lambda **kw: "built", lambda: "src-hit", target=target
        )
        == "hit-obj"
    )
    # Second call is an object_hit.
    assert (
        _persistent.resolve_persistent(
            owner, key, cfg, lambda **kw: "built", lambda: "src-hit", target=target
        )
        == "hit-obj"
    )


def test_diagnostic_sidecar_failures_never_break_cache(tmp_path, monkeypatch):
    cache_root = tmp_path / "fail-cache"
    private_root = tmp_path / "private"
    cache_root.mkdir()
    # Replace .diagnostics with a regular file so sidecar mkdir/write fails with OSError.
    (cache_root / ".diagnostics").write_text("not a directory")
    identity = ToolchainIdentity(
        pypto=digest_record("p"),
        runtime=digest_record("r"),
        pto_isa=digest_record("i"),
        ptoas=digest_record("a"),
        device_toolchain=digest_record("d"),
    )
    monkeypatch.setattr(_persistent, "capture_toolchain", lambda *args: identity)
    monkeypatch.setattr(_persistent, "_default_private_root", lambda root: private_root)
    monkeypatch.setattr(_persistent, "_finish_persistent_build", lambda *args, **kwargs: "compiled")
    monkeypatch.setattr(_persistent, "_lookup_or_restore", lambda *args, **kwargs: (LookupStatus.MISS, None))
    monkeypatch.setattr(
        _persistent.JITArtifactStore,
        "get_or_build",
        lambda self, key, spec, builder: ArtifactBuild(
            BuildDisposition.PUBLISHED,
            handle=ArtifactHandle(self._slot(key, spec), key, spec, self.root),
        ),
    )
    owner = SimpleNamespace(_artifact_objects={})
    key = CacheKey("src-err", "a2a3sim", None, (), None, ())
    cfg = pypto.CacheConfig(enabled=True, root=cache_root, readonly=False)
    target = _persistent.PersistentTarget("a2a3sim", "tensormap_and_ringbuffer", distributed=False)
    result = _persistent.resolve_persistent(
        owner, key, cfg, lambda **kw: "compiled", lambda: "src-err", target=target
    )
    assert result == "compiled"

    # Also verify corrupt sidecar JSON and OSError on os.replace do not raise.
    diag_dir = tmp_path / "corrupt-cache" / ".diagnostics"
    diag_dir.mkdir(parents=True)
    digest = "a" * 64
    (diag_dir / f"{digest}.json").write_text("{corrupt json")
    assert _persistent._read_diagnostics(tmp_path / "corrupt-cache", digest) is None

    def fail_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail_replace)
    _persistent._write_diagnostics(tmp_path / "corrupt-cache", digest, {"kind": "0" * 12})
    assert not list(diag_dir.glob(".tmp.*"))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
