# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Preparation cache identity, publication, recovery, and owned-byte lifetimes."""

import json
import multiprocessing
import os
import shutil
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier, Event
from typing import TypedDict

import pytest
from pypto import CacheConfig, cache_stats
from pypto._identity import ToolchainIdentity
from pypto.backend.cannbotdsl_abi import build_binding_checker
from pypto.jit._artifact_manifest import encode_manifest, inventory
from pypto.jit.external.contracts import CompileTarget, KernelRequest, ParameterSpec, TensorSpec
from pypto.jit.external.registry import ProviderRegistry
from pypto.pypto_core import DataType

from . import test_cannbotdsl_provider as cb_tests
from .test_external_registry import FakeProvider, Kernel

export_compiler = cb_tests.compiler

_ENV = ToolchainIdentity("1" * 64, "1" * 64, "1" * 64, "1" * 64, "1" * 64)
_REQUEST = KernelRequest(
    (ParameterSpec("x", TensorSpec((32,), DataType.FP32)),), CompileTarget("a5", "ccec", "1")
)


def _capture(provider, payload=b"native", request=_REQUEST):
    registry = ProviderRegistry()
    registry.register(provider.name, matches=lambda _: True, load=lambda: provider)
    return registry.bind(Kernel(payload), provider=provider.name).capture(request)


class _PrepareOptions(TypedDict):
    cache_config: CacheConfig
    toolchain: ToolchainIdentity | None
    private_root: Path
    bridge_identity: tuple[str, ...] | None
    force_rebuild: bool


def _options(root: Path) -> _PrepareOptions:
    return {
        "cache_config": CacheConfig(True, root / "cache"),
        "toolchain": _ENV,
        "private_root": root / "private",
        "bridge_identity": None,
        "force_rebuild": False,
    }


def _snapshot(root: Path) -> dict[Path, int]:
    return {p.relative_to(root): p.lstat().st_mtime_ns for p in (root, *root.rglob("*"))}


def test_cold_warm_and_readonly_owned_bytes(tmp_path):
    provider = FakeProvider()
    captured = _capture(provider)
    options = _options(tmp_path)
    before = cache_stats()
    cold = captured.prepare(**options)
    root = options["cache_config"].root
    assert root is not None
    state = _snapshot(root)
    options["cache_config"] = replace(options["cache_config"], readonly=True)
    warm = captured.prepare(**options)
    after = cache_stats()
    assert cold == warm and provider.compilations == 1
    assert after.preparation_requests - before.preparation_requests == 2
    assert after.preparation_hits - before.preparation_hits == 1
    assert after.preparation_builds - before.preparation_builds == 1
    assert after.preparation_bypasses == before.preparation_bypasses
    private = _capture(provider, b"private").prepare(**options)
    assert not list(options["private_root"].iterdir())
    assert state == _snapshot(root)
    shutil.rmtree(root)
    shutil.rmtree(options["private_root"])
    assert warm.artifact.files[0].content == b"native"
    assert private.artifact.files[0].content == b"private"


def test_named_values_are_canonical_but_returned_request_is_exact(tmp_path):
    provider = FakeProvider()
    request = replace(_REQUEST, constants=(("z", 4.0), ("a", True)), options=(("y", 2), ("b", 3)))
    first = _capture(provider, request=request).prepare(**_options(tmp_path))
    other = replace(request, constants=request.constants[::-1], options=request.options[::-1])
    hit = _capture(provider, request=other).prepare(**_options(tmp_path))
    assert first.request is request and hit.request is other
    assert provider.compilations == 1


def test_automatic_toolchain_and_private_placement(tmp_path, monkeypatch):
    provider = FakeProvider()
    captured = _capture(provider)
    root = tmp_path / "cache"
    config = CacheConfig(True, root)
    calls = []

    def toolchain(platform, runtime):
        calls.append((platform, runtime))
        return _ENV

    monkeypatch.setattr("pypto.jit.external.cache.capture_toolchain", toolchain)
    # Both TMPDIR and the default private output root may point into a sealed cache.
    monkeypatch.setenv("TMPDIR", str(root))
    monkeypatch.setenv("PYPTO_PROG_BUILD_DIR", str(root / "output"))
    captured.prepare(cache_config=config, platform="a5", runtime_name="host_build_graph")
    state = _snapshot(root)
    captured.prepare(
        cache_config=replace(config, readonly=True), platform="a5", runtime_name="host_build_graph"
    )
    assert _snapshot(root) == state and not (root / "output").exists()
    assert calls == [("a5", "host_build_graph")] * 2
    assert provider.compilations == 1


def test_lock_failure_retains_owned_private_bytes(tmp_path):
    provider = FakeProvider()
    captured = _capture(provider)
    options = _options(tmp_path)
    root = options["cache_config"].root
    assert root is not None
    root.mkdir()
    (root / "locks").write_text("not a directory")
    before = cache_stats()
    assert captured.prepare(**options).artifact.files[0].content == b"native"
    assert cache_stats().storage_errors == before.storage_errors + 1
    assert not list(root.rglob("prepared_kernel.json"))
    assert not list(options["private_root"].iterdir())


def test_oversized_metadata_retains_owned_private_bytes(tmp_path, monkeypatch):
    provider = FakeProvider()
    captured = _capture(provider)
    options = _options(tmp_path)
    monkeypatch.setattr("pypto.jit._artifact_manifest._MAX_MANIFEST_BYTES", 1)

    before = cache_stats()
    result = captured.prepare(**options)
    after = cache_stats()
    assert after.storage_errors == before.storage_errors + 1
    assert after.preparation_bypasses == before.preparation_bypasses + 1
    assert provider.compilations == 1
    assert not list(tmp_path.rglob("prepared_kernel.json"))
    assert not list(options["private_root"].iterdir())
    assert result.request is captured.request
    assert result.artifact.files[0].content == b"native"


@pytest.mark.parametrize("inside_cache", [False, True])
def test_readonly_miss_and_hit_with_invalid_private_root(tmp_path, inside_cache):
    options = _options(tmp_path)
    root = options["cache_config"].root
    assert root is not None
    published = _capture(FakeProvider()).prepare(**options)
    if inside_cache:
        options["private_root"] = root / "private"
    else:
        options["private_root"] = tmp_path / "blocked"
        options["private_root"].write_text("not a directory")
    options["cache_config"] = replace(options["cache_config"], readonly=True)
    state = _snapshot(root)

    provider = FakeProvider()
    captured = _capture(provider, b"private")
    before = cache_stats()
    result = captured.prepare(**options)
    after = cache_stats()
    assert after.storage_errors == before.storage_errors + 1
    assert after.preparation_bypasses == before.preparation_bypasses + 1
    assert result.request is captured.request
    assert result.artifact.files[0].content == b"private"

    assert _capture(provider).prepare(**options) == published
    assert cache_stats().preparation_hits == after.preparation_hits + 1
    assert cache_stats().storage_errors == after.storage_errors
    assert provider.compilations == 1
    assert _snapshot(root) == state


def test_private_manifest_failure_retains_completed_build(tmp_path, monkeypatch):
    provider = FakeProvider()
    captured = _capture(provider)
    options = _options(tmp_path)

    def fail(*args):
        raise ValueError("invalid private manifest")

    monkeypatch.setattr("pypto.jit.artifact_cache.make_manifest", fail)
    before = cache_stats()
    result = captured.prepare(**options)
    after = cache_stats()
    assert after.storage_errors == before.storage_errors + 1
    assert after.preparation_bypasses == before.preparation_bypasses + 1
    assert after.last_bypass_reason == "invalid private manifest"
    assert provider.compilations == 1
    assert not list(tmp_path.rglob("prepared_kernel.json"))
    assert not list(options["private_root"].iterdir())
    assert result.request is captured.request
    assert result.artifact.files[0].content == b"native"


@pytest.mark.parametrize(
    "change",
    [
        "payload",
        "constants",
        "options",
        "shape",
        "dtype",
        "target",
        "provider_version",
        "adapter_version",
        "bridge",
        "extra_path",
        "extra_fingerprint",
        "toolchain",
    ],
)
def test_key_covers_inputs(tmp_path, change):
    provider = FakeProvider()
    captured = _capture(provider)
    options = _options(tmp_path)
    extra = tmp_path / "application"
    extra.write_text("before")
    config = options["cache_config"] = replace(options["cache_config"], extra_source_paths=(extra,))
    captured.prepare(**options)
    if change == "payload":
        captured = _capture(provider, b"changed")
    elif change == "constants":
        captured = _capture(provider, request=replace(_REQUEST, constants=(("x", 1),)))
    elif change == "options":
        captured = _capture(provider, request=replace(_REQUEST, options=(("x", 1),)))
    elif change in ("shape", "dtype"):
        parameter = _REQUEST.parameters[0]
        assert isinstance(parameter.type, TensorSpec)
        spec = (
            replace(parameter.type, shape=(64,))
            if change == "shape"
            else replace(parameter.type, dtype=DataType.INT32)
        )
        captured = _capture(provider, request=replace(_REQUEST, parameters=(replace(parameter, type=spec),)))
    elif change == "target":
        captured = _capture(
            provider, request=replace(_REQUEST, target=replace(_REQUEST.target, compiler_version="2"))
        )
    elif change in ("provider_version", "adapter_version"):
        identity = captured.inputs.identity
        identity = (
            replace(identity, provider_version="2")
            if change == "provider_version"
            else replace(identity, adapter_version="2")
        )
        captured = replace(captured, inputs=replace(captured.inputs, identity=identity))
    elif change == "bridge":
        options["bridge_identity"] = ("tmr", "2")
    elif change == "extra_path":
        extra.write_text("after")
    elif change == "extra_fingerprint":
        options["cache_config"] = replace(config, extra_fingerprint="other")
    else:
        options["toolchain"] = replace(_ENV, runtime="2" * 64)
    captured.prepare(**options)
    captured.prepare(**options)
    assert provider.compilations == 2


@pytest.mark.parametrize("case", ["disabled", "incomplete", "forced", "unusable", "missing", "no_toolchain"])
def test_direct_bypass(tmp_path, case):
    provider = FakeProvider(complete=case != "incomplete")
    captured = _capture(provider)
    options = _options(tmp_path)
    if case == "disabled":
        options["cache_config"] = CacheConfig()
    if case == "forced":
        options["force_rebuild"] = True
    if case == "unusable":
        options["toolchain"] = replace(_ENV, ptoas=None)
    if case == "missing":
        options["cache_config"] = replace(options["cache_config"], extra_source_paths=(tmp_path / "absent",))
    if case == "no_toolchain":
        options["toolchain"] = None
    before = cache_stats()
    captured.prepare(**options)
    after = cache_stats()
    assert after.preparation_requests - before.preparation_requests == 1
    assert after.preparation_bypasses - before.preparation_bypasses == (case != "disabled")
    assert after.preparation_builds - before.preparation_builds == provider.compilations == 1
    assert not list(tmp_path.iterdir())


def test_mutation_keeps_private_result(tmp_path, monkeypatch):
    extra = tmp_path / "app"
    extra.write_text("old")
    provider = FakeProvider()
    original = provider.prepare

    def mutate(*args):
        extra.write_text("new")
        return original(*args)

    monkeypatch.setattr(provider, "prepare", mutate)
    options = _options(tmp_path)
    options["cache_config"] = replace(options["cache_config"], extra_source_paths=(extra,))
    result = _capture(provider).prepare(**options)
    assert result.artifact.files[0].content == b"native"
    assert cache_stats().last_bypass_reason == "Application sources changed during preparation"
    assert not list(tmp_path.rglob("prepared_kernel.json"))
    assert not list(options["private_root"].iterdir())


@pytest.mark.parametrize(
    "failure",
    [OSError("compiler failed"), ValueError("invalid compiler input"), KeyboardInterrupt("cancelled")],
)
def test_provider_errors_propagate_once(tmp_path, failure, monkeypatch):
    provider = FakeProvider()
    calls = []

    def fail(*args):
        calls.append(1)
        raise failure

    monkeypatch.setattr(provider, "prepare", fail)
    with pytest.raises(type(failure), match=str(failure)):
        _capture(provider).prepare(**_options(tmp_path))
    assert calls == [1]
    assert not list(tmp_path.rglob("prepared_kernel.json"))
    assert not list(tmp_path.rglob("pypto-build-*"))


def test_waiting_callers_receive_provider_error_without_retry(tmp_path, monkeypatch):
    provider = FakeProvider()
    captured = _capture(provider)
    waiting = Event()
    failure = OSError("compiler failed")
    calls = []

    class WaitingFuture(Future):
        def result(self, timeout=None):
            waiting.set()
            return super().result(timeout)

    def fail(*args):
        calls.append(1)
        assert waiting.wait(timeout=10)
        raise failure

    monkeypatch.setattr("pypto.jit.artifact_cache.Future", WaitingFuture)
    monkeypatch.setattr(provider, "prepare", fail)
    with ThreadPoolExecutor(max_workers=2) as pool:
        requests = [pool.submit(captured.prepare, **_options(tmp_path)) for _ in range(2)]
        for request in requests:
            with pytest.raises(OSError, match="compiler failed") as caught:
                request.result(timeout=10)
            assert caught.value is failure
    assert calls == [1]


def test_threads_wait_for_single_provider_invocation(tmp_path, monkeypatch):
    provider = FakeProvider()
    captured = _capture(provider)
    original = provider.prepare
    barrier = Barrier(4)

    def slow(*args):
        time.sleep(0.05)
        return original(*args)

    monkeypatch.setattr(provider, "prepare", slow)

    def run(_):
        barrier.wait(timeout=10)
        return captured.prepare(**_options(tmp_path))

    before = cache_stats()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run, range(4)))
    assert results == [results[0]] * 4
    assert provider.compilations == 1
    assert cache_stats().preparation_hits == before.preparation_hits + 3


def _child_build(root, barrier):
    class LoggedProvider(FakeProvider):
        def prepare(self, captured, request):
            with (root / "calls").open("a") as log:
                log.write("build\n")
            time.sleep(0.1)
            return super().prepare(captured, request)

    captured = _capture(LoggedProvider())
    barrier.wait(timeout=30)
    assert captured.prepare(**_options(root)).artifact.files[0].content == b"native"


def test_processes_recheck_under_lock(tmp_path):
    ctx = multiprocessing.get_context("fork")
    barrier = ctx.Barrier(3)
    workers = [ctx.Process(target=_child_build, args=(tmp_path, barrier)) for _ in range(3)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(40)
        assert worker.exitcode == 0
    assert (tmp_path / "calls").read_text() == "build\n"


@pytest.mark.parametrize(
    "damage",
    ["outer", "schema", "duplicate", "identity", "constant", "abi", "path", "digest", "symlink", "fifo"],
)
def test_corruption_is_private_and_never_repaired(tmp_path, damage):
    provider = FakeProvider()
    captured = _capture(provider, request=replace(_REQUEST, constants=(("x", 1),)))
    options = _options(tmp_path)
    good = captured.prepare(**options)
    (manifest,) = tmp_path.rglob("prepared_kernel.json")
    slot = manifest.parent
    outer = slot / "artifact_manifest.json"
    marker = json.loads(outer.read_bytes())
    record = json.loads(manifest.read_bytes())
    if damage == "outer":
        outer.write_text("incomplete")
    elif damage in ("symlink", "fifo"):
        payload = slot / "files/entry.cpp"
        payload.unlink()
        if damage == "symlink":
            payload.symlink_to(manifest)
        else:
            os.mkfifo(payload)
    else:
        if damage == "schema":
            record["schema"] = True
        elif damage == "identity":
            record["identity"]["provider_version"] = "wrong"
        elif damage == "constant":
            record["request"]["constants"][0][1] = True
        elif damage == "abi":
            record["native_abi"]["version"] = True
        elif damage in ("path", "digest"):
            field, value = ("path", "../outside") if damage == "path" else ("sha256", "0" * 64)
            record["artifact"]["files"][0][field] = value
        data = encode_manifest(record)
        if damage == "duplicate":
            data = b'{"schema":1,' + data[1:]
        manifest.write_bytes(data)
        # A valid outer inventory must not mask broken preparation semantics.
        marker["files"] = inventory(slot)
        outer.write_bytes(encode_manifest(marker))
    state = _snapshot(slot)
    before = cache_stats()
    assert captured.prepare(**options) == good
    assert provider.compilations == 2 and cache_stats().invalid_entries == before.invalid_entries + 1
    assert _snapshot(slot) == state


def test_interrupted_staging_is_ignored(tmp_path):
    provider = FakeProvider()
    captured = _capture(provider)
    options = _options(tmp_path)
    first = captured.prepare(**options)
    (slot,) = tmp_path.rglob("prepared")
    staging = slot.rename(slot.with_name(".tmp.interrupted"))
    assert captured.prepare(**options) == first and staging.exists()
    assert provider.compilations == 2


def test_restored_checker_still_validates_each_binding(tmp_path, export_compiler):
    # This capturing fixture owns an already exported bundle. Its identity covers
    # the entire fixed export, independent of the original live DSL callable.
    exported = cb_tests._prepare_call(export_compiler)

    class SnapshotProvider(FakeProvider):
        def prepare(self, captured, request):
            self.compilations += 1
            return replace(exported, identity=captured.identity)

    provider = SnapshotProvider()
    captured = _capture(provider, cb_tests.prepared_digest(exported).encode(), exported.request)
    options = _options(tmp_path)
    captured.prepare(**options)
    hit = captured.prepare(**options)
    root = options["cache_config"].root
    assert root is not None
    offline = root.rename(tmp_path / "offline")
    shutil.rmtree(options["private_root"])
    cb_tests._run_binding_checker(
        build_binding_checker(hit),
        tmp_path,
        """
    check();
    out.buffer.addr++; if (!rejects("alignment")) return 1; out.buffer.addr--;
    out.start_offset = 1024; if (!rejects("storage bounds")) return 2; out.start_offset = 7;
    out.buffer.addr = x.buffer.addr; if (!rejects("overlap needs alias permission")) return 3;
    """,
    )
    offline.rename(root)
    assert captured.prepare(**options) == hit
    assert provider.compilations == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
