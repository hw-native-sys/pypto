# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Artifact promotion and read-only reconstruction without device dependencies."""

import importlib
import json
import shutil
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, replace
from enum import Enum
from functools import lru_cache
from pathlib import Path
from threading import Event
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock, patch

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto import CacheConfig, cache_stats, codegen, ir, passes
from pypto._artifact_contract import ArtifactExecutionMode, ExecutionCapabilities
from pypto._identity import ToolchainIdentity, digest_record
from pypto.backend import BackendType
from pypto.ir.compiled_artifact import CompiledArtifact
from pypto.ir.compiled_program import _COMPILED_META_SCHEMA, CompiledProgram
from pypto.ir.distributed_compiled_program import _META_SCHEMA, DistributedCompiledProgram, DistributedConfig
from pypto.jit import _artifact_manifest
from pypto.jit._artifact_manifest import ArtifactKey, ArtifactSpec, ArtifactState, BuildKind
from pypto.jit._persistent import JITArtifactStore
from pypto.jit._toolchain import identified_sdk_roots
from pypto.jit.artifact_cache import ArtifactStore, BuildDisposition, LookupStatus
from pypto.runtime import ExecutionMode, RunConfig, _prebuilt, pto_isa
from pypto.runtime._artifact_runtime import ArtifactRuntime, bind_artifact, restore_artifact
from pypto.runtime._artifact_sources import (
    UnsupportedArtifactInput,
    _package_external,
    package_generated_sources,
    read_kernel_config,
    resolve_sdk_include_dir,
    validate_generated_sources,
)
from pypto.runtime.distributed_runner import (
    _assemble_chip_callables,
    _load_generated_module,
    _write_dispatch_name_map,
)
from pypto.runtime.runner import DfxOptions, _execute_compiled, _write_name_map


class Direction(Enum):
    SCALAR = 0
    IN = 1
    OUT = 2
    INOUT = 3


def _key():
    identity = ToolchainIdentity(
        pypto=digest_record("pypto"),
        runtime=digest_record("runtime"),
        pto_isa=digest_record("pto_isa"),
        ptoas=digest_record("ptoas"),
        device_toolchain=digest_record("device_toolchain"),
    )
    return ArtifactKey(identity, digest_record("source"), digest_record("spec"))


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _chip(root: Path) -> None:
    _write(root / "kernels/kernel.cpp", "// kernel")
    _write(root / "orchestration/main.cpp", "// orchestration")
    _write(
        root / "kernel_config.py",
        "\n".join(
            [
                "from pathlib import Path",
                "from simpler.task_interface import ArgDirection as D",
                "ROOT = Path(__file__).parent",
                "KERNELS = [dict(func_id=7, name='kernel', core_type='aiv', "
                "source=str(ROOT / 'kernels/kernel.cpp'), signature=[D.IN, D.OUT])]",
                "ORCHESTRATION = dict(function_name='entry', source=str(ROOT / 'orchestration/main.cpp'), "
                "signature=[D.INOUT])",
                "RUNTIME_CONFIG = dict(runtime='test_runtime', enable_sdma=True, aicpu_thread_num=2)",
            ]
        ),
    )


def _generated(
    root: Path,
    kind: BuildKind,
    platform: str = "a2a3sim",
    *,
    distributed_config: DistributedConfig | None = None,
) -> None:
    meta: dict[str, Any] = dict(
        schema=_COMPILED_META_SCHEMA,
        supported_execution_modes=["program"],
        params=[],
        lowered_params=[],
        return_aliases=[],
        num_return_types=0,
        platform=platform,
        backend_type="Ascend950" if platform in ("a5", "a5sim") else "Ascend910",
    )
    if kind is BuildKind.SINGLE_CHIP:
        _chip(root)
        _write(root / "compiled_meta.json", json.dumps(meta))
    else:
        for name in ("left", "right"):
            _chip(root / "next_levels" / name)
        meta.update(
            schema=_META_SCHEMA,
            distributed_config=asdict(
                distributed_config
                or DistributedConfig(device_ids=[0, 1], runtime="test_runtime", aicpu_thread_num=2)
            ),
        )
        _write(root / "distributed_meta.json", json.dumps(meta))
        _write(
            root / "orchestration/host_orch.py", "def entry(): pass\nentry._pypto_distributed_entry = True"
        )


def _spec(kind=BuildKind.SINGLE_CHIP):
    metadata = "compiled_meta.json" if kind is BuildKind.SINGLE_CHIP else "distributed_meta.json"
    configs = (
        ("kernel_config.py",)
        if kind is BuildKind.SINGLE_CHIP
        else ("next_levels/left/kernel_config.py", "next_levels/right/kernel_config.py")
    )
    return ArtifactSpec(ArtifactState.GENERATED, kind, (metadata, *configs))


@pytest.fixture
def fake_runtime(monkeypatch, device_elf):
    task_interface: Any = ModuleType("simpler.task_interface")
    task_interface.ArgDirection = Direction
    task_interface.CoreCallable = SimpleNamespace(build=Mock(side_effect=lambda **kwargs: kwargs))
    task_interface.ChipCallable = SimpleNamespace(build=Mock(side_effect=lambda **kwargs: kwargs))
    simpler: Any = ModuleType("simpler")
    simpler.__path__ = []
    simpler.task_interface = task_interface
    monkeypatch.setitem(sys.modules, "simpler", simpler)
    monkeypatch.setitem(sys.modules, "simpler.task_interface", task_interface)
    monkeypatch.setitem(sys.modules, "pypto.runtime.task_interface", task_interface)
    monkeypatch.setitem(sys.modules, "_task_interface", task_interface)
    runner: Any = ModuleType("pypto.runtime.device_runner")
    runner.register_callable_identity = Mock()
    monkeypatch.setattr("pypto.runtime._callable_identity.register_callable_identity", Mock())
    runner._execute_on_device = Mock()

    def compile_(root, platform, *, save_prebuilt=False):
        assert save_prebuilt
        config = read_kernel_config(root / "kernel_config.py")
        _prebuilt.write_chip_binaries(
            root,
            platform,
            config.ORCHESTRATION,
            [(k, b"kernel bytes" if platform.endswith("sim") else device_elf()) for k in config.KERNELS],
            b"orchestration bytes",
            config.RUNTIME_CONFIG.get("runtime", "test_runtime"),
            config.RUNTIME_CONFIG,
        )

    runner._compile_and_assemble = Mock(side_effect=compile_)
    monkeypatch.setitem(sys.modules, "pypto.runtime.device_runner", runner)
    return SimpleNamespace(runner=runner, interface=task_interface)


def test_spmd_variants_restore_distinct_signatures_from_one_binary(tmp_path, fake_runtime):
    root = tmp_path / "program"
    kind = BuildKind.DISTRIBUTED
    _generated(root, kind)
    config = root / "next_levels/left/kernel_config.py"
    config.write_text(
        config.read_text().replace("signature=[D.INOUT]", "signature=[D.OUT, D.IN, D.OUT]")
        + "\nRUNTIME_CONFIG['spmd_inout_slots'] = [[0], [0, 2]]\n"
    )
    _prebuilt.prepare_prebuilt(root, "a2a3sim", kind)
    chips = _prebuilt.load_prebuilt(root, "a2a3sim", kind)
    assert fake_runtime.runner._compile_and_assemble.call_count == 2
    assert set(chips) == {"left", "left$inout$0", "left$inout$0$2", "right"}
    base = chips["left"][0]
    assert base["signature"] == [Direction.OUT, Direction.IN, Direction.OUT]
    assert chips["left$inout$0"][0]["signature"] == [Direction.INOUT, Direction.IN, Direction.OUT]
    both = chips["left$inout$0$2"][0]
    assert both["signature"] == [Direction.INOUT, Direction.IN, Direction.INOUT]
    assert both["binary"] is base["binary"]
    assert both["children"] is base["children"]


@pytest.mark.parametrize("slot", [-1, 0, 2, True, "1"])
def test_spmd_variant_rejects_invalid_output_slot(slot):
    with pytest.raises(ValueError, match="Invalid SPMD output slot"):
        _prebuilt._spmd_signatures("write", {"spmd_inout_slots": [[slot]]}, ["IN", "OUT"])


def _publish(tmp_path, kind):
    store = ArtifactStore(tmp_path / "cache", private_root=tmp_path / "private")
    result = store.get_or_build(_key(), _spec(kind), lambda root: _generated(root, kind))
    assert result.disposition is BuildDisposition.PUBLISHED and result.handle is not None
    return store, result.handle


def test_single_chip_restore_rejects_distributed_config(tmp_path):
    store, handle = _publish(tmp_path, BuildKind.SINGLE_CHIP)
    with pytest.raises(ValueError, match="distributed_config is only valid for distributed artifacts"):
        restore_artifact(store, handle, tmp_path / "runs", distributed_config=DistributedConfig())


def test_export_named_ready_chip_without_loading_host_entry(tmp_path, fake_runtime, monkeypatch):
    _generated(tmp_path, BuildKind.DISTRIBUTED)
    entry = tmp_path / "orchestration" / "host_orch.py"
    entry.write_text("raise AssertionError('HOST entry loaded during CHIP export')\n")
    right = tmp_path / "next_levels" / "right" / "kernel_config.py"
    right.write_text(right.read_text().replace("function_name='entry'", "function_name='right_entry'"))
    _prebuilt.prepare_prebuilt(tmp_path, "a2a3sim", BuildKind.DISTRIBUTED)
    fake_runtime.interface.ChipCallable.build.side_effect = lambda **args: SimpleNamespace(
        **args, sig_count=len(args["signature"]), sig=args["signature"].__getitem__
    )
    monkeypatch.setitem(sys.modules, "pypto.runtime.device_runner", None)
    monkeypatch.setitem(sys.modules, "simpler.worker", None)

    compiled = DistributedCompiledProgram.from_dir(tmp_path)
    with pytest.raises(KeyError, match="Unknown CHIP entry 'other'"):
        compiled.get_simpler_callable("other")
    exported = compiled.get_simpler_callable("right")

    assert exported.callable.func_name == "right_entry"
    assert exported.runtime_name == "test_runtime"
    assert exported.abi == (Direction.INOUT,)


def test_export_generated_chip_builds_only_the_selected_entry(tmp_path, fake_runtime, monkeypatch):
    _generated(tmp_path, BuildKind.DISTRIBUTED)
    chip = SimpleNamespace(sig_count=0)
    fake_runtime.runner._compile_and_assemble.side_effect = None
    fake_runtime.runner._compile_and_assemble.return_value = (chip, "test_runtime", {})
    monkeypatch.setitem(sys.modules, "simpler.worker", None)

    exported = DistributedCompiledProgram.from_dir(tmp_path).get_simpler_callable("right")

    assert exported.callable is chip
    assert exported.abi == ()
    fake_runtime.runner._compile_and_assemble.assert_called_once_with(
        tmp_path / "next_levels/right", "a2a3sim"
    )


@pytest.mark.parametrize("host_sdma", [False, True], ids=["no-sdma", "host-only"])
def test_export_host_sdma_without_chip_prefetch(tmp_path, fake_runtime, simpler_elf, host_sdma):
    _generated(tmp_path, BuildKind.DISTRIBUTED, platform="a2a3")
    # Neither CHIP uses prefetch. Only the HOST entry can request peer mappings.
    for config in (tmp_path / "next_levels").glob("*/kernel_config.py"):
        config.write_text(config.read_text().replace("enable_sdma=True, ", ""))
    if host_sdma:
        entry = tmp_path / "orchestration/host_orch.py"
        entry.write_text(entry.read_text() + "\nentry._requires_sdma = True\n")
    _prebuilt.prepare_prebuilt(tmp_path, "a2a3", BuildKind.DISTRIBUTED)

    exported = DistributedCompiledProgram.from_dir(tmp_path).get_simpler_callable()
    assert exported.enable_sdma is host_sdma


def test_export_ready_host_and_bind_registered_dependencies(tmp_path, fake_runtime, monkeypatch):
    _generated(tmp_path, BuildKind.DISTRIBUTED)
    _write(
        tmp_path / "orchestration/host_orch.py",
        "def _intermediate_specs(): yield 'scratch', (2,), 'int32'\n"
        "def entry(orch, args, config, *, tensors, callables, sub_ids, _keep, world_size):\n"
        "    orch.record(args, config, tensors, callables, sub_ids, _keep, world_size)\n"
        "entry._pypto_distributed_entry = True\n",
    )
    _write(tmp_path / "sub_workers/inspect.py", "def inspect(args): raise RuntimeError('unbound')\n")
    _write(tmp_path / "sub_workers/record.py", "def record(args): return args\n")
    _write(tmp_path / "sub_workers/__required__.json", '["inspect"]')
    _prebuilt.prepare_prebuilt(tmp_path, "a2a3sim", BuildKind.DISTRIBUTED)
    monkeypatch.setitem(sys.modules, "pypto.runtime.device_runner", None)
    monkeypatch.setitem(sys.modules, "simpler.worker", None)

    exported = DistributedCompiledProgram.from_dir(tmp_path).get_simpler_callable()
    assert exported.entry.__name__ == "entry"
    assert exported.runtime_name == "test_runtime"
    assert exported.enable_sdma
    assert set(exported.chip_callables) == {"left", "right"}
    assert exported.required_callbacks == {"inspect"}
    assert set(exported.sub_workers) == {"record"}
    with pytest.raises(ValueError, match="inspect.*must be supplied"):
        exported.bind_sub_workers()
    with pytest.raises(ValueError, match="typo"):
        exported.bind_sub_workers({"typo": lambda args: None})
    with pytest.raises(TypeError, match="inspect.*single positional"):
        exported.bind_sub_workers({"inspect": lambda: None})
    callback = Mock()
    bound = exported.bind_sub_workers({"inspect": callback})
    assert bound == {"record": exported.sub_workers["record"], "inspect": callback}
    assert exported.alloc_intermediates is not None
    tensors: dict[str, Any] = {}
    exported.alloc_intermediates(tensors)
    assert tensors["scratch"].tolist() == [0, 0]

    chips: dict[str, Any] = {"left": object(), "right": object()}
    subs: dict[str, Any] = {name: object() for name in bound}
    keepalive: list[Any] = []
    with pytest.raises(ValueError, match="SubWorker handles.*inspect"):
        exported.bind(
            tensors=tensors,
            callables=chips,
            sub_ids={"record": subs["record"]},
            keepalive=keepalive,
            world_size=2,
        )
    run = exported.bind(tensors=tensors, callables=chips, sub_ids=subs, keepalive=keepalive, world_size=2)
    orch = SimpleNamespace(record=Mock())
    args, config = object(), object()
    run(orch, args, config)
    orch.record.assert_called_once_with(args, config, tensors, chips, subs, keepalive, 2)


def test_export_single_hbg_chip_preserves_host_tensor_callable(tmp_path, fake_runtime):
    _generated(tmp_path, BuildKind.SINGLE_CHIP, platform="a5sim")
    with (tmp_path / "kernel_config.py").open("a") as config:
        config.write("\nRUNTIME_CONFIG.update(runtime='host_build_graph', host_tensor_indices=[0])\n")
    chip = Mock()
    fake_runtime.runner._compile_and_assemble.side_effect = None
    fake_runtime.runner._compile_and_assemble.return_value = (
        chip,
        "host_build_graph",
        {"host_tensor_indices": [0]},
    )
    compiled = CompiledProgram.from_dir(tmp_path)

    assert compiled.get_simpler_callable().callable is chip
    chip._with_calendar_pgo_disabled.assert_not_called()


def test_export_single_chip_reuses_loaded_callable(tmp_path, fake_runtime, monkeypatch):
    store, generated = _publish(tmp_path, BuildKind.SINGLE_CHIP)
    compiled = restore_artifact(store, generated, tmp_path / "runs")
    monkeypatch.setitem(sys.modules, "simpler.worker", None)

    exported = compiled.get_simpler_callable()

    assert exported.callable is compiled.chip_callable
    assert exported.runtime_name == "test_runtime"
    fake_runtime.runner._compile_and_assemble.assert_called_once()


@pytest.mark.parametrize("kind", list(BuildKind))
def test_promote_all_children_and_restore_readonly(tmp_path, fake_runtime, monkeypatch, kind):
    store, generated = _publish(tmp_path, kind)
    runtime = ArtifactRuntime(store, generated, "a2a3sim", tmp_path / "runs")
    chips = runtime.load()
    expected = 1 if kind is BuildKind.SINGLE_CHIP else 2
    assert len(chips) == expected
    assert fake_runtime.runner._compile_and_assemble.call_count == expected
    assert runtime.handle.spec.state is ArtifactState.BINARY_READY
    assert runtime.load() is chips
    assert store.lookup(generated.key, generated.spec).status is LookupStatus.HIT
    # All compilation and source access becomes forbidden for ready restoration.
    fake_runtime.runner._compile_and_assemble.side_effect = AssertionError("unexpected compilation")
    monkeypatch.setattr(
        "pypto.runtime._artifact_sources.read_kernel_config", Mock(side_effect=AssertionError)
    )
    monkeypatch.setitem(sys.modules, "pypto.runtime.device_runner", None)
    monkeypatch.setitem(sys.modules, "pypto.runtime.kernel_compiler", None)
    monkeypatch.setitem(sys.modules, "simpler_setup", None)
    readonly = ArtifactStore(store.root, readonly=True)
    restored = restore_artifact(readonly, runtime.handle, tmp_path / "readonly-runs")
    assert restored.program is None
    assert restored._artifact_runtime.load() == chips
    if isinstance(restored, DistributedCompiledProgram):
        assert restored.get_simpler_callable("right").callable == chips["right"][0]
    assert not list(store.root.rglob("__pycache__"))
    assert not (tmp_path / "readonly-runs").exists()


@pytest.mark.parametrize("kind", list(BuildKind))
def test_private_a5_load_keeps_inline_vf_policy(tmp_path, fake_runtime, monkeypatch, kind):
    from pypto._environment import inline_vf_enabled  # noqa: PLC0415

    monkeypatch.setenv("PYPTO_INLINE_VF", "1")
    _generated(tmp_path, kind, platform="a5")
    cls = CompiledProgram if kind is BuildKind.SINGLE_CHIP else DistributedCompiledProgram
    compiled = cls.from_dir(tmp_path)
    monkeypatch.delenv("PYPTO_INLINE_VF")
    modes = []

    def observe(root, platform, **kwargs):
        modes.append(inline_vf_enabled(platform))
        return SimpleNamespace(sig_count=0), "test_runtime", {}

    fake_runtime.runner._compile_and_assemble.side_effect = observe
    if kind is BuildKind.SINGLE_CHIP:
        compiled.load()
        assert modes == [True]
    else:
        compiled.get_simpler_callable("right")
        _assemble_chip_callables(compiled)
        assert modes == [True, True, True]
    assert not inline_vf_enabled("a5")


@pytest.fixture
def jit_sdk_flags(monkeypatch):
    from pypto._identity import ComponentInputs, ToolchainInputs  # noqa: PLC0415
    from pypto.backend import pto_backend  # noqa: PLC0415
    from pypto.jit import _build_identity, _toolchain, decorator  # noqa: PLC0415
    from pypto.runtime import _device_image  # noqa: PLC0415

    # Keep the installation fixed. Only the effective compiler options change.
    # Exercise the real toolchain memo, JIT object lookup and on-disk READY lookup.
    flags = ["-DPTO_RDMA_SUPPORTED", "-DPTO_RDMA_BACKEND_IN_DIE_SUPPORTED"]
    sdk = SimpleNamespace(incore_compile_cache_token=lambda core: {"flags": list(flags)})
    compiler = SimpleNamespace(sdk=sdk)
    component = ComponentInputs(unavailable_reason=None, reported_version="fixed")
    inventory = ToolchainInputs(component, component, component, component, component)
    monkeypatch.setenv("PYPTO_CACHE_IDENTITY", "build")
    monkeypatch.setattr(_toolchain, "_identities", {})
    monkeypatch.setattr(_toolchain, "_selected_compiler", lambda platform: compiler)
    monkeypatch.setattr(_toolchain, "find_ptoas_binary", lambda: "ptoas")
    monkeypatch.setattr(_build_identity, "discover_builds", lambda *args: inventory)
    monkeypatch.setattr(_prebuilt, "_dispatch_header_digest", lambda *_: "a" * 64)
    # The fake runtime emits a fixture ELF. Do not load the SDK text extractor
    # when the public load() path restores that same image from disk.
    monkeypatch.setattr(_device_image, "extract_device_text", lambda image: image)
    monkeypatch.setattr(decorator, "_ptoas_available", lambda: True)
    monkeypatch.setattr(
        pto_backend,
        "_run_ptoas",
        lambda source, target, **kwargs: Path(target).write_text("// external PTOAS output\n"),
    )
    return flags


@pytest.mark.parametrize("enabled", [False, True])
def test_lazy_a5_build_uses_requested_inline_vf(tmp_path, fake_runtime, jit_sdk_flags, monkeypatch, enabled):
    from pypto._environment import inline_vf_enabled  # noqa: PLC0415

    @pl.jit.incore
    def add(x: pl.Tensor[[16, 16], pl.FP32], y: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        tile = pl.load(x, [0, 0], [16, 16])
        return pl.store(pl.add(tile, tile), [0, 0], y)

    @pl.jit
    def entry(x: pl.Tensor[[16, 16], pl.FP32], y: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        return add(x, y)

    config = RunConfig(
        backend_type=BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        cache_config=CacheConfig(enabled=True, root=tmp_path / "cache"),
    )
    assemble = fake_runtime.runner._compile_and_assemble
    publish = assemble.side_effect
    modes = []

    def record_build(root, platform, **kwargs):
        modes.append(inline_vf_enabled(platform))
        return publish(root, platform, **kwargs)

    assemble.side_effect = record_build
    with passes.PassContext([]):
        monkeypatch.setenv("PYPTO_INLINE_VF", str(int(enabled)))
        compiled = entry.compile(config=config)
        assert not modes
        monkeypatch.setenv("PYPTO_INLINE_VF", str(int(not enabled)))
        compiled.load()
        assert modes == [enabled]
        assert inline_vf_enabled("a5") is not enabled
        monkeypatch.setenv("PYPTO_INLINE_VF", str(int(enabled)))
        entry._artifact_objects.clear()
        before = cache_stats()
        entry.compile(config=config).load()
        assert cache_stats().ready_hits == before.ready_hits + 1
        assert modes == [enabled]


def test_rdma_persistent_jit_ready_rejects_disabled_sdk(tmp_path, fake_runtime, monkeypatch, jit_sdk_flags):
    from pypto.jit import _toolchain  # noqa: PLC0415

    flags = jit_sdk_flags
    assemble = fake_runtime.runner._compile_and_assemble
    publish = assemble.side_effect

    def compile_with_flags(*args, **kwargs):
        if "-DPTO_RDMA_BACKEND_IN_DIE_SUPPORTED" not in flags:
            raise RuntimeError("A3 RDMA kernels require the PTO IN_DIE backend")
        return publish(*args, **kwargs)

    assemble.side_effect = compile_with_flags

    @pl.jit.incore
    def transfer(
        src: pld.DistributedTensor[[1, 64], pl.FP32],
        dst: pl.InOut[pld.DistributedTensor[[1, 64], pl.FP32]],
        peer: pl.Scalar[pl.INT32],
    ):
        scratch = pl.tile.create([1, 512], pl.UINT8, target_memory=pl.Mem.Vec)
        session = pld.system.make_session(pld.get_comm_ctx(src), scratch, engine=pld.CommEngine.RDMA)
        pair = pld.tensor.get_async(dst, peer, src, session)
        pld.system.defer_wait_event(pair[1], session)
        return pair[0]

    @pl.jit
    def entry(
        src: pld.DistributedTensor[[1, 64], pl.FP32],
        dst: pl.InOut[pld.DistributedTensor[[1, 64], pl.FP32]],
        peer: pl.Scalar[pl.INT32],
    ):
        return transfer(src, dst, peer)

    config = RunConfig(
        backend_type=BackendType.Ascend910,
        execution_mode=ExecutionMode.ONBOARD,
        cache_config=CacheConfig(enabled=True, root=tmp_path / "cache"),
    )
    # The unit harness installs pass-dump hooks, which deliberately bypass
    # persistence. Use the ordinary no-diagnostics context for this cache test.
    with passes.PassContext([]):
        identity = _toolchain.capture_toolchain("a2a3", "tensormap_and_ringbuffer")
        assert identity.usable, identity.failures
        compiled = entry.compile(config=config)
        compiled.load()
        before = cache_stats()
        entry._artifact_objects.clear()
        entry.compile(config=config).load()
        assert cache_stats().ready_hits == before.ready_hits + 1, "must exercise an actual disk READY hit"
        # Keep the in-memory object and persistent READY files. SDK capability
        # removal must change identity before either path can return these ELFs.
        assert assemble.call_count == 1
        flags.pop()
        with pytest.raises(RuntimeError, match="IN_DIE backend"):
            entry.compile(config=config).load()
        assert cache_stats().ready_hits == before.ready_hits + 1
        assert assemble.call_count == 2


@pytest.mark.parametrize("kind", list(BuildKind))
def test_jit_warmup_promotes_and_reuses_readonly_ready(tmp_path, fake_runtime, monkeypatch, kind):
    store, generated = _publish(tmp_path, kind)
    compiled = restore_artifact(store, generated, tmp_path / "runs")

    @pl.jit
    def kernel():
        pass

    # Automatic JIT artifact lookup remains separate; exercise the explicit
    # adapter when it supplies the compiled object to the public warmup path.
    monkeypatch.setattr(kernel, "compile", lambda *args, **kwargs: compiled)
    monkeypatch.setitem(sys.modules, "simpler.worker", None)
    assert kernel.warmup() is compiled
    runtime = compiled._artifact_runtime
    assert runtime is not None
    assert runtime.handle.spec.state is ArtifactState.BINARY_READY
    expected = 1 if kind is BuildKind.SINGLE_CHIP else 2
    assert fake_runtime.runner._compile_and_assemble.call_count == expected
    assert len(runtime.load()) == expected
    assert kernel.warmup() is compiled
    assert fake_runtime.runner._compile_and_assemble.call_count == expected
    fake_runtime.runner._execute_on_device.assert_not_called()

    monkeypatch.setitem(sys.modules, "pypto.runtime.device_runner", None)
    monkeypatch.setitem(sys.modules, "pypto.runtime.kernel_compiler", None)
    monkeypatch.setitem(sys.modules, "simpler_setup", None)
    readonly = ArtifactStore(store.root, readonly=True)
    compiled = restore_artifact(readonly, runtime.handle, tmp_path / "readonly-runs")
    before = {path: path.read_bytes() for path in store.root.rglob("*") if path.is_file()}
    assert kernel.warmup() is compiled
    assert compiled.program is None
    assert len(compiled._artifact_runtime.load()) == expected
    after = {path: path.read_bytes() for path in store.root.rglob("*") if path.is_file()}
    assert after == before
    assert not (tmp_path / "readonly-runs").exists()


def test_ready_relocation_does_not_need_original_sources(tmp_path, fake_runtime):
    store, generated = _publish(tmp_path, BuildKind.SINGLE_CHIP)
    runtime = ArtifactRuntime(store, generated, "a2a3sim", tmp_path / "run")
    runtime.load()
    relocated = tmp_path / "relocated"
    shutil.copytree(runtime.directory, relocated)
    shutil.rmtree(store.root)
    fake_runtime.runner._compile_and_assemble.side_effect = AssertionError("compiler called")
    result = _prebuilt.load_prebuilt(relocated, "a2a3sim", BuildKind.SINGLE_CHIP)
    assert result["."][0]["children"][0][0] == 7
    assert result["."][0]["signature"] == [Direction.INOUT]


@pytest.mark.parametrize(
    "damage", ["bytes", "missing", "size", "path", "symlink", "duplicate", "signature", "platform"]
)
def test_invalid_prebuilt_fails_before_any_callable(tmp_path, fake_runtime, damage):
    _chip(tmp_path)
    _prebuilt.prepare_prebuilt(tmp_path, "a2a3sim", BuildKind.SINGLE_CHIP)
    manifest = tmp_path / _prebuilt.BINARY_MANIFEST
    data = json.loads(manifest.read_text())
    kernel = data["kernels"][0]
    binary = tmp_path / kernel["binary"]["path"]
    if damage == "bytes":
        binary.write_bytes(b"x" * binary.stat().st_size)
    elif damage == "missing":
        binary.unlink()
    elif damage == "size":
        kernel["binary"]["size"] = True
    elif damage == "path":
        kernel["binary"]["path"] = "../outside.bin"
    elif damage == "symlink":
        outside = tmp_path / "outside.bin"
        binary.rename(outside)
        binary.symlink_to(outside)
    elif damage == "duplicate":
        data["kernels"].append(dict(kernel))
    elif damage == "signature":
        kernel["signature"] = ["__dict__"]
    else:
        data["platform"] = "a5"
    manifest.write_text(json.dumps(data))
    with pytest.raises((ValueError, FileNotFoundError)):
        _prebuilt.load_prebuilt(tmp_path, "a2a3sim", BuildKind.SINGLE_CHIP)
    fake_runtime.interface.CoreCallable.build.assert_not_called()
    fake_runtime.interface.ChipCallable.build.assert_not_called()


def test_legacy_experimental_hbg_prebuilt_rejected_by_schema_not_name(tmp_path, fake_runtime):
    """Current manifests reject binaries for the retired A5 scheduler even when their
    manifest records the current runtime name, ``host_build_graph``.
    """
    _chip(tmp_path)
    _prebuilt.prepare_prebuilt(tmp_path, "a2a3sim", BuildKind.SINGLE_CHIP)
    manifest = tmp_path / _prebuilt.BINARY_MANIFEST
    data = json.loads(manifest.read_text())
    data["schema"] = 2
    data["runtime_name"] = "host_build_graph"
    data["runtime_config"]["runtime"] = "host_build_graph"
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="[Rr]ebuild"):
        _prebuilt.load_prebuilt(tmp_path, "a2a3sim", BuildKind.SINGLE_CHIP)
    fake_runtime.interface.CoreCallable.build.assert_not_called()
    fake_runtime.interface.ChipCallable.build.assert_not_called()


def test_distributed_manifest_must_cover_every_child(tmp_path, fake_runtime):
    _generated(tmp_path, BuildKind.DISTRIBUTED)
    _prebuilt.prepare_prebuilt(tmp_path, "a2a3sim", BuildKind.DISTRIBUTED)
    manifest = tmp_path / _prebuilt.BINARY_MANIFEST
    data = json.loads(manifest.read_text())
    data["chips"].pop()
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="all chip"):
        _prebuilt.load_prebuilt(tmp_path, "a2a3sim", BuildKind.DISTRIBUTED)
    fake_runtime.interface.ChipCallable.build.assert_not_called()


@pytest.mark.parametrize("platform", ["a2a3", "a5"])
@pytest.mark.parametrize("schema", [1, 3, 4])
@pytest.mark.parametrize("legacy_manifest", ["single", "parent", "child"])
def test_pre_entry_validation_prebuilt_rejected_before_callable(
    tmp_path, fake_runtime, platform, legacy_manifest, schema
):
    """Older READY artifacts cannot certify entry validation, ELF alignment or the current dispatch ABI."""
    kind = BuildKind.SINGLE_CHIP if legacy_manifest == "single" else BuildKind.DISTRIBUTED
    _generated(tmp_path, kind)
    _prebuilt.prepare_prebuilt(tmp_path, platform, kind)
    # Control: new manifests are loadable, including distributed children.
    assert _prebuilt.read_prebuilt(tmp_path, platform, kind)
    root = tmp_path / "next_levels/left" if legacy_manifest == "child" else tmp_path
    manifest = root / _prebuilt.BINARY_MANIFEST
    data = json.loads(manifest.read_text())
    data["schema"] = schema
    manifest.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="[Rr]ebuild"):
        _prebuilt.load_prebuilt(tmp_path, platform, kind)
    fake_runtime.interface.CoreCallable.build.assert_not_called()
    fake_runtime.interface.ChipCallable.build.assert_not_called()


@pytest.mark.parametrize("header", ["dma_workspace.h", "intrinsic.h"])
def test_standalone_prebuilt_checks_tmr_layout_before_export(tmp_path, fake_runtime, monkeypatch, header):
    """A matching schema alone cannot identify the offset embedded by an off-pin compiler."""
    root = tmp_path / "program"
    _generated(root, BuildKind.DISTRIBUTED)
    for path in (root / "next_levels").glob("*/kernel_config.py"):
        path.write_text(path.read_text().replace("test_runtime", "tensormap_and_ringbuffer"))

    # Model a wheel without a Git stamp or an available compiler.
    package = tmp_path / "simpler_setup"
    _write(package / "__init__.py", "")
    monkeypatch.setitem(sys.modules, "simpler_setup", SimpleNamespace(__file__=str(package / "__init__.py")))
    src = package / "_assets/src"
    headers = {
        "dma_workspace.h": src / "common/platform/include/common/dma_workspace.h",
        "intrinsic.h": src / "a2a3/runtime/tensormap_and_ringbuffer/common/intrinsic.h",
    }
    for path in headers.values():
        _write(path, "// original layout")
    _prebuilt.prepare_prebuilt(root, "a2a3sim", BuildKind.DISTRIBUTED)
    compiled = DistributedCompiledProgram.from_dir(root)

    headers[header].write_text("// changed layout")
    with pytest.raises(ValueError, match="dispatch headers.*Rebuild"):
        compiled.get_simpler_callable("right")
    fake_runtime.interface.CoreCallable.build.assert_not_called()
    fake_runtime.interface.ChipCallable.build.assert_not_called()

    headers[header].write_text("// original layout")
    assert compiled.get_simpler_callable("right").runtime_name == "tensormap_and_ringbuffer"


@pytest.mark.parametrize("platform", ["a2a3sim", "a5sim"])
@pytest.mark.parametrize("legacy", [True, False])
def test_hbg_checks_all_children_before_export(tmp_path, fake_runtime, monkeypatch, platform, legacy):
    """Reject a pre-ABI-check child or a changed OrchOps table before building any callable."""
    root = tmp_path / "program"
    _generated(root, BuildKind.DISTRIBUTED, platform)
    for path in (root / "next_levels").glob("*/kernel_config.py"):
        path.write_text(path.read_text().replace("test_runtime", "host_build_graph"))

    package = tmp_path / "simpler_setup"
    _write(package / "__init__.py", "")
    monkeypatch.setitem(sys.modules, "simpler_setup", SimpleNamespace(__file__=str(package / "__init__.py")))
    header = package / "_assets/src/common/host_build_graph/host/orch_ops.h"
    _write(header, "// ABI v2")
    _prebuilt.prepare_prebuilt(root, platform, BuildKind.DISTRIBUTED)
    compiled = DistributedCompiledProgram.from_dir(root)

    manifest = root / "next_levels/right" / _prebuilt.BINARY_MANIFEST
    original = manifest.read_text()
    if legacy:
        manifest.write_text(json.dumps({**json.loads(original), "dispatch_header_digest": None}))
    else:
        header.write_text("// changed OrchOps")
    with pytest.raises(ValueError, match="dispatch headers.*Rebuild"):
        compiled.get_simpler_callable("left")
    fake_runtime.interface.CoreCallable.build.assert_not_called()
    fake_runtime.interface.ChipCallable.build.assert_not_called()

    manifest.write_text(original)
    header.write_text("// ABI v2")
    assert compiled.get_simpler_callable("left").runtime_name == "host_build_graph"


@pytest.fixture
def a5_pin(tmp_path, monkeypatch):
    """Model the SDK's revision parser on hosts without an installed Simpler."""
    package = tmp_path / "simpler_setup"
    _write(package / "__init__.py", "")
    monkeypatch.setitem(sys.modules, "simpler_setup", SimpleNamespace(__file__=str(package / "__init__.py")))
    monkeypatch.setitem(
        sys.modules,
        "simpler_setup.pto_isa",
        SimpleNamespace(read_pto_isa_pin=lambda p: p.read_text().strip().lower()),
    )
    _write(package / "_assets/src/common/host_build_graph/host/orch_ops.h", "// OrchOps")
    pin = package / "_assets/pto_isa.pin"
    _write(pin, "a" * 40)
    return pin


@pytest.mark.parametrize("runtime", ["tensormap_and_ringbuffer", "host_build_graph"])
@pytest.mark.parametrize("legacy", [True, False])
def test_a5_prebuilt_validates_sdma_layout_before_export(
    tmp_path, fake_runtime, monkeypatch, runtime, legacy, a5_pin
):
    from pypto.runtime import _device_image  # noqa: PLC0415

    root = tmp_path / "program"
    _generated(root, BuildKind.SINGLE_CHIP, "a5")
    config = root / "kernel_config.py"
    config.write_text(config.read_text().replace("test_runtime", runtime))

    pin = a5_pin
    _prebuilt.prepare_prebuilt(root, "a5", BuildKind.SINGLE_CHIP)

    manifest = root / _prebuilt.BINARY_MANIFEST
    original = manifest.read_text()
    if legacy:
        # The previous device manifests carried only the orchestration
        # digest for HBG and no digest for TMR, just like simulator builds.
        old_digest = _prebuilt._dispatch_header_digest("a5sim", runtime)
        manifest.write_text(json.dumps({**json.loads(original), "dispatch_header_digest": old_digest}))
    else:
        pin.write_text("b" * 40)

    with pytest.raises(ValueError, match="dispatch headers.*Rebuild"):
        _prebuilt.load_prebuilt(root, "a5", BuildKind.SINGLE_CHIP)
    fake_runtime.interface.CoreCallable.build.assert_not_called()
    fake_runtime.interface.ChipCallable.build.assert_not_called()

    manifest.write_text(original)
    # The SDK resolves the same revision after a Windows checkout.
    pin.write_bytes(b"A" * 40 + b"\r\n")
    monkeypatch.setattr(_device_image, "extract_device_text", lambda image: image)
    assert _prebuilt.load_prebuilt(root, "a5", BuildKind.SINGLE_CHIP)["."][1] == runtime


@pytest.mark.parametrize("runtime", ["tensormap_and_ringbuffer", "host_build_graph"])
@pytest.mark.parametrize("dependency", ["none", "sdma", "external"])
def test_a5_checks_pin_per_child(tmp_path, fake_runtime, monkeypatch, a5_pin, runtime, dependency):
    """A plain first chip must neither require a pin nor hide a stale second chip."""
    from pypto.runtime import _device_image  # noqa: PLC0415

    root = tmp_path / "program"
    _generated(root, BuildKind.DISTRIBUTED, "a5")
    for config in (root / "next_levels").glob("*/kernel_config.py"):
        source = config.read_text().replace("test_runtime", runtime)
        if config.parent.name == "left" or dependency != "sdma":
            # The backend omits enable_sdma for ordinary generated kernels.
            source = source.replace("enable_sdma=True, ", "")
        if config.parent.name == "right" and dependency == "external":
            source += "\nKERNELS[0]['external'] = True\n"
        config.write_text(source)
    _prebuilt.prepare_prebuilt(root, "a5", BuildKind.DISTRIBUTED)
    records = _prebuilt.read_prebuilt(root, "a5", BuildKind.DISTRIBUTED)
    # Non-SDMA records retain the pre-upgrade TMR or HBG header digest.
    assert records["left"]["dispatch_header_digest"] == _prebuilt._dispatch_header_digest("a5sim", runtime)
    monkeypatch.setattr(_device_image, "extract_device_text", lambda image: image)
    a5_pin.write_text("b" * 40)
    if dependency != "none":
        with pytest.raises(ValueError, match="dispatch headers.*Rebuild"):
            _prebuilt.load_prebuilt(root, "a5", BuildKind.DISTRIBUTED)
        fake_runtime.interface.CoreCallable.build.assert_not_called()
        fake_runtime.interface.ChipCallable.build.assert_not_called()
        a5_pin.write_text("a" * 40)
    loaded = _prebuilt.load_prebuilt(root, "a5", BuildKind.DISTRIBUTED)
    assert {name: result[1] for name, result in loaded.items()} == {"left": runtime, "right": runtime}


@pytest.mark.parametrize("runtime", ["tensormap_and_ringbuffer", "host_build_graph"])
def test_a5_legacy_kernel_provenance(tmp_path, fake_runtime, monkeypatch, a5_pin, runtime):
    """A legacy standalone manifest may omit both provenance and the SDMA flag."""
    from pypto.runtime import _device_image  # noqa: PLC0415

    root = tmp_path / "program"
    kind = BuildKind.SINGLE_CHIP
    _generated(root, kind, "a5")
    config = root / "kernel_config.py"
    config.write_text(config.read_text().replace("test_runtime", runtime).replace("enable_sdma=True, ", ""))
    _prebuilt.prepare_prebuilt(root, "a5", kind)
    manifest = root / _prebuilt.BINARY_MANIFEST
    record = json.loads(manifest.read_text())
    del record["kernels"][0]["external"]
    manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="dispatch headers.*Rebuild"):
        _prebuilt.load_prebuilt(root, "a5", kind)
    fake_runtime.interface.CoreCallable.build.assert_not_called()

    # A packaged config identifies generated kernels even for legacy binaries.
    monkeypatch.setattr(_device_image, "extract_device_text", lambda image: image)
    metadata = root / "kernel_config.json"
    metadata.write_text(json.dumps({"kernels": [{"func_id": 7}]}))
    assert _prebuilt.load_prebuilt(root, "a5", kind)["."][1] == runtime
    metadata.write_text(json.dumps({"kernels": [{"func_id": 7, "external": True}]}))
    with pytest.raises(ValueError, match="dispatch headers.*Rebuild"):
        _prebuilt.load_prebuilt(root, "a5", kind)


def test_failed_child_never_publishes_ready_and_can_retry(tmp_path, fake_runtime):
    store, handle = _publish(tmp_path, BuildKind.DISTRIBUTED)
    runtime = ArtifactRuntime(store, handle, "a2a3sim", tmp_path / "runs")
    compile_ = fake_runtime.runner._compile_and_assemble.side_effect

    def fail(root, platform, **kwargs):
        if root.name == "right":
            raise OSError("compiler failure")
        compile_(root, platform, **kwargs)

    fake_runtime.runner._compile_and_assemble.side_effect = fail
    with pytest.raises(OSError, match="compiler failure"):
        runtime.load()
    assert not list(store.root.rglob("ready"))
    assert store.lookup(handle.key, handle.spec).status is LookupStatus.HIT
    fake_runtime.runner._compile_and_assemble.side_effect = compile_
    assert len(runtime.load()) == 2


@pytest.mark.parametrize("readonly", [False, True])
def test_storage_failure_retains_usable_private_output(tmp_path, fake_runtime, monkeypatch, readonly):
    store, handle = _publish(tmp_path, BuildKind.SINGLE_CHIP)
    store = ArtifactStore(store.root, private_root=tmp_path / "fallback", readonly=readonly)
    if not readonly:
        monkeypatch.setattr(
            "pypto.jit.artifact_cache._rename_noreplace", Mock(side_effect=OSError("storage failure"))
        )
    runtime = ArtifactRuntime(store, handle, "a2a3sim", tmp_path / "runs")
    result = runtime.load()
    assert runtime.directory.is_relative_to(tmp_path / "fallback")
    assert runtime.load() is result
    assert fake_runtime.runner._compile_and_assemble.call_count == 1
    assert (runtime.directory / _prebuilt.BINARY_MANIFEST).is_file()


def test_concurrent_runtime_loads_compile_once(tmp_path, fake_runtime):
    store, handle = _publish(tmp_path, BuildKind.DISTRIBUTED)
    runtimes = [ArtifactRuntime(store, handle, "a2a3sim", tmp_path / f"run{i}") for i in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda runtime: runtime.load(), runtimes))
    assert all(result == results[0] for result in results)
    assert fake_runtime.runner._compile_and_assemble.call_count == 2


def test_binding_retains_ir_and_path_hash_during_promotion(tmp_path, fake_runtime):
    store, handle = _publish(tmp_path, BuildKind.SINGLE_CHIP)
    compiled = CompiledProgram.from_dir(handle.directory)
    program = ir.Program([], "Retained", ir.Span.unknown())
    compiled._program = program
    bind_artifact(compiled, store, handle, tmp_path / "runs")
    before = hash(compiled)
    compiled.load()
    assert hash(compiled) == before
    assert compiled.program is program
    assert compiled.output_dir == handle.directory
    assert compiled._artifact_runtime is not None
    assert compiled._artifact_runtime.handle.spec.state is ArtifactState.BINARY_READY


def test_runtime_outputs_must_be_outside_cache(tmp_path, fake_runtime):
    store, handle = _publish(tmp_path, BuildKind.SINGLE_CHIP)
    with pytest.raises(ValueError, match="outside"):
        ArtifactRuntime(store, handle, "a2a3sim", store.root / "runs")


def test_generated_python_loader_never_creates_bytecode(tmp_path):
    path = tmp_path / "host_orch.py"
    path.write_text("def entry(): return 7")
    assert _load_generated_module(path).entry() == 7
    assert not list(tmp_path.rglob("*.pyc"))


def test_extern_packaging_preserves_nested_includes_after_relocation(tmp_path, fake_runtime):
    root = tmp_path / "generated"
    _chip(root)
    external = tmp_path / "external"
    _write(external / "src/kernel.cpp", '#include "../include/local.hpp"\n')
    _write(external / "include/local.hpp", "#include <other.hpp>\n")
    _write(external / "extra/other.hpp", "// external header")
    config = root / "kernel_config.py"
    with config.open("a") as stream:
        stream.write(
            f"\nKERNELS[0].update(external=True, source={str(external / 'src/kernel.cpp')!r}, "
            f"extra_include_dirs=[{str(external / 'extra')!r}])\n"
        )
    package_generated_sources(root, BuildKind.SINGLE_CHIP)
    relocated = tmp_path / "relocated"
    shutil.move(root, relocated)
    shutil.rmtree(external)
    config = read_kernel_config(relocated / "kernel_config.py")
    source = Path(config.KERNELS[0]["source"])
    assert (source.parent / "../include/local.hpp").is_file()
    assert (Path(config.KERNELS[0]["extra_include_dirs"][0]) / "other.hpp").is_file()
    _prebuilt.prepare_prebuilt(relocated, "a2a3sim", BuildKind.SINGLE_CHIP)


@pytest.fixture
def cann_root(tmp_path, monkeypatch):
    root = tmp_path / "toolkits/cann-9.3.0"
    arch = root / "aarch64-linux"
    _write(arch / "ascend_toolkit_install.info", "innerversion=build1\n")
    _write(arch / "asc/sdk.h", '#ifdef SOME_STUB\n#include "stub_def.h"\n#endif\n')
    (root / "asc").symlink_to("aarch64-linux/asc")
    (root.parent / "latest").symlink_to(root)
    monkeypatch.setenv("ASCEND_HOME_PATH", str(root))
    return root


def _configure_extern(directory, source, includes):
    with (directory / "kernel_config.py").open("a") as stream:
        stream.write(
            f"\nKERNELS[0].update(external=True, source={str(source)!r}, "
            f"extra_include_dirs={list(map(str, includes))!r})\n"
        )


@pytest.mark.parametrize("home", ["root", "arch", "alias"])
def test_sdk_includes_survive_relocation_in_compiler_order(
    tmp_path, fake_runtime, cann_root, monkeypatch, home
):
    homes = {"root": cann_root, "arch": cann_root / "aarch64-linux", "alias": cann_root.parent / "latest"}
    monkeypatch.setenv("ASCEND_HOME_PATH", str(homes[home]))
    workspace = tmp_path / "workspace"
    _write(workspace / "src/kernel.cpp", '#include <first.h>\n#include "sdk.h"\n#include <sdk.h>\n')
    _write(workspace / "first/first.h", '#include "last.h"')
    _write(workspace / "last/last.h", "// local header")
    alias = tmp_path / "user-home"
    alias.symlink_to(workspace)
    root = tmp_path / "generated"
    _chip(root)
    includes = [alias / "first", cann_root / "asc", alias / "last"]
    _configure_extern(root, alias / "src/kernel.cpp", includes)
    package_generated_sources(root, BuildKind.SINGLE_CHIP)
    assert {p.name for p in (root / "extern").rglob("*") if p.is_file()} == {
        "kernel.cpp",
        "first.h",
        "last.h",
    }
    ref = {"sdk": "cann", "relpath": "aarch64-linux/asc"}
    assert json.loads((root / "kernel_config.json").read_bytes())["kernels"][0]["extra_include_dirs"] == [
        "extern/0/first",
        ref,
        "extern/0/last",
    ]
    relocated = root.rename(tmp_path / "relocated")
    shutil.rmtree(workspace)
    validate_generated_sources(relocated, BuildKind.SINGLE_CHIP)
    roots = identified_sdk_roots()
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path / "unavailable"))
    validate_generated_sources(relocated, BuildKind.SINGLE_CHIP, sdk_roots=roots)
    config = read_kernel_config(relocated / "kernel_config.py", sdk_roots=roots)
    assert config.KERNELS[0]["extra_include_dirs"] == [
        str(relocated / "extern/0/first"),
        str(cann_root / ref["relpath"]),
        str(relocated / "extern/0/last"),
    ]


@pytest.mark.parametrize("include", ["#include <sdk.h>", '#include "sdk.h"'], ids=["angle", "quoted"])
def test_sdk_header_shadows_later_local_header(tmp_path, cann_root, include):
    source = tmp_path / "kernel.cpp"
    local_shadow = tmp_path / "local_shadow"
    artifact = tmp_path / "artifact"
    _write(source, include)
    # Traversing the shadowed local header would fail on its quoted include.
    _write(local_shadow / "sdk.h", '#include "missing.h"')
    kernel = {"source": str(source), "extra_include_dirs": [str(cann_root / "asc"), str(local_shadow)]}

    _package_external(artifact, kernel, 0)

    assert not list(artifact.rglob("sdk.h"))


def test_local_header_shadows_later_sdk_header(tmp_path, cann_root):
    source = tmp_path / "kernel.cpp"
    local_first = tmp_path / "local_first"
    artifact = tmp_path / "artifact"
    _write(source, "#include <sdk.h>")
    _write(local_first / "sdk.h", "// local header")
    kernel = {"source": str(source), "extra_include_dirs": [str(local_first), str(cann_root / "asc")]}

    _package_external(artifact, kernel, 0)

    assert (artifact / "extern/0/local_first/sdk.h").read_text() == "// local header"


def test_escaping_sdk_header_prevents_local_fallback(tmp_path, cann_root):
    source = tmp_path / "kernel.cpp"
    local_fallback = tmp_path / "local_fallback"
    outside_header = tmp_path / "outside.h"
    _write(source, "#include <sdk.h>")
    _write(local_fallback / "sdk.h", "// local header")
    _write(outside_header, "// outside the SDK")
    sdk_header = cann_root / "asc/sdk.h"
    sdk_header.unlink()
    sdk_header.symlink_to(outside_header)
    kernel = {"source": str(source), "extra_include_dirs": [str(cann_root / "asc"), str(local_fallback)]}

    with pytest.raises(UnsupportedArtifactInput, match="Extern include escapes the SDK directory"):
        _package_external(tmp_path / "artifact", kernel, 0)


@pytest.mark.parametrize(
    "damage", ["outside", "missing_json", "wrong_position", "traversal", "version", "missing_sdk_versions"]
)
def test_sdk_validation_requires_matching_reference(tmp_path, fake_runtime, cann_root, damage):
    root = tmp_path / "artifact"
    _chip(root)
    _configure_extern(root, root / "kernels/kernel.cpp", [tmp_path, cann_root / "asc"])
    package_generated_sources(root, BuildKind.SINGLE_CHIP)
    metadata = root / "kernel_config.json"
    record = json.loads(metadata.read_bytes())
    if damage == "missing_json":
        metadata.unlink()
    elif damage == "outside":
        with (root / "kernel_config.py").open("a") as stream:
            stream.write(f"\nKERNELS[0]['extra_include_dirs'][1] = {str(cann_root.parent)!r}\n")
    elif damage == "wrong_position":
        record["kernels"][0]["extra_include_dirs"].reverse()
        metadata.write_text(json.dumps(record))
    elif damage == "traversal":
        record["kernels"][0]["extra_include_dirs"][1]["relpath"] = "aarch64-linux/../asc"
        metadata.write_text(json.dumps(record))
    elif damage == "missing_sdk_versions":
        del record["sdk_versions"]
        metadata.write_text(json.dumps(record))
    else:
        (cann_root / "aarch64-linux/ascend_toolkit_install.info").write_text("innerversion=build2\n")
    with pytest.raises(
        ValueError,
        match="outside the artifact|Invalid SDK include reference|SDK version changed|sdk_versions",
    ):
        validate_generated_sources(root, BuildKind.SINGLE_CHIP)


@pytest.mark.parametrize(
    ("with_sdk_ref", "versions", "error"),
    [
        (True, {}, "sdk_versions.*missing.*cann"),
        (True, {"pto_isa": "revision"}, "sdk_versions.*missing.*cann"),
        (True, None, "sdk_versions.*strings"),
        (True, [], "sdk_versions.*strings"),
        (True, {"cann": 1}, "sdk_versions.*strings"),
        (False, [], "sdk_versions.*strings"),
    ],
)
def test_sdk_validation_rejects_invalid_versions(
    tmp_path, fake_runtime, cann_root, with_sdk_ref, versions, error
):
    _chip(tmp_path)
    if with_sdk_ref:
        _configure_extern(tmp_path, tmp_path / "kernels/kernel.cpp", [cann_root / "asc"])
    package_generated_sources(tmp_path, BuildKind.SINGLE_CHIP)
    metadata = tmp_path / "kernel_config.json"
    record = json.loads(metadata.read_bytes())
    record["sdk_versions"] = versions
    metadata.write_text(json.dumps(record))
    with pytest.raises(ValueError, match=error):
        validate_generated_sources(tmp_path, BuildKind.SINGLE_CHIP)


@pytest.mark.parametrize("inside_sdk", [True, False], ids=["sibling-directory", "outside-sdk"])
def test_sdk_header_symlink_is_bounded_by_installation_root(tmp_path, cann_root, inside_sdk):
    include = cann_root / "asc/include/tiling/reglu"
    include.mkdir(parents=True)
    target = "../../adv_api/activation/reglu_tiling.h" if inside_sdk else str(tmp_path / "outside.h")
    _write(include / target, '#include "stub_def.h"')
    (include / "reglu_tiling.h").symlink_to(target)
    source = tmp_path / "workspace/kernel.cpp"
    _write(source, '#include "reglu_tiling.h"')
    kernel = {"source": str(source), "extra_include_dirs": [str(include)]}
    artifact = tmp_path / "artifact"
    if inside_sdk:
        _package_external(artifact, kernel, 0)
        assert [p.name for p in artifact.rglob("*") if p.is_file()] == ["kernel.cpp"]
    else:
        with pytest.raises(UnsupportedArtifactInput, match="escapes the SDK"):
            _package_external(artifact, kernel, 0)


def test_sdk_packaging_fails_closed_on_missing_or_escaping_headers(tmp_path, cann_root):
    source = tmp_path / "workspace/src/kernel.cpp"
    kernel = {"source": str(source), "extra_include_dirs": [str(cann_root / "asc")]}
    _write(source, '#include "missing_local.h"')
    with pytest.raises(UnsupportedArtifactInput, match="Unresolved local extern include"):
        _package_external(tmp_path / "artifact", kernel, 0)
    _write(tmp_path / "outside.h", "// outside SDK")
    source.write_text('#include "../../../../outside.h"')
    with pytest.raises(UnsupportedArtifactInput, match="escapes the SDK directory"):
        _package_external(tmp_path / "artifact", kernel, 0)
    (source.parent / "link.h").symlink_to(tmp_path / "outside.h")
    source.write_text('#include "link.h"')
    with pytest.raises(UnsupportedArtifactInput, match="Symbolic links"):
        _package_external(tmp_path / "artifact", kernel, 0)
    source.write_text('#include "sdk.h"')
    with pytest.raises(UnsupportedArtifactInput, match="Symbolic links"):
        _package_external(tmp_path / "artifact", kernel, 0, sdk_roots={})
    _package_external(tmp_path / "artifact", kernel, 0)
    assert kernel["extra_include_dirs"] == [{"sdk": "cann", "relpath": "aarch64-linux/asc"}]


@pytest.mark.parametrize(
    "relpath", ["/tmp", "a/../b", "", "a//b", "a/.", "./a", "a/", "a\\b", "a\x00b", None]
)
def test_sdk_include_relpath_must_be_canonical(cann_root, relpath):
    with pytest.raises(ValueError, match="Invalid SDK include reference"):
        resolve_sdk_include_dir("cann", relpath)


def test_sdk_directory_must_exist_inside_identified_root(cann_root):
    (cann_root / "escape").symlink_to(cann_root.parent)
    for name in ("escape", "missing", "aarch64-linux/asc/sdk.h"):
        with pytest.raises(ValueError, match="SDK include directory"):
            resolve_sdk_include_dir("cann", name)
    with pytest.raises(ValueError, match="Invalid SDK include reference"):
        resolve_sdk_include_dir("unknown", ".")
    assert resolve_sdk_include_dir("cann", ".") == str(cann_root)


@pytest.mark.parametrize("layout", ["wheel", "source"])
@pytest.mark.parametrize("with_target", [True, False], ids=["target-scoped", "standalone"])
def test_implicit_simpler_runtime_quoted_includes_are_not_copied(tmp_path, monkeypatch, layout, with_target):
    from pypto.jit import _toolchain  # noqa: PLC0415

    if layout == "wheel":
        setup_root = tmp_path / "site-packages/simpler_setup"
        runtime_root = setup_root / "_assets"
    else:
        runtime_root = tmp_path / "runtime"
        setup_root = runtime_root / "simpler_setup"

    _write(setup_root / "__init__.py", "")
    _write(setup_root / "incore/pipe_sync.h", '#include "internal_missing.h"\n')
    rt_dir = runtime_root / "src/a2a3/runtime/tensormap_and_ringbuffer"
    _write(rt_dir / "runtime/tensor.h", '#include "task_interface/tensor.h"\n#include "missing_impl.h"\n')
    _write(rt_dir / "common/intrinsic.h", '#include "common/dma_workspace.h"\n')
    monkeypatch.setitem(
        sys.modules, "simpler_setup", SimpleNamespace(__file__=str(setup_root / "__init__.py"))
    )

    if with_target:
        fake_compiler = SimpleNamespace(
            project_root=runtime_root,
            get_incore_include_dirs=lambda: [str(setup_root / "incore")],
            get_kernel_include_dirs=lambda name: [str(rt_dir / "runtime"), str(rt_dir / "common")],
        )
        monkeypatch.setattr(_toolchain, "_selected_compiler", lambda platform: fake_compiler)

    source = tmp_path / "workspace/kernel.cpp"
    _write(
        source,
        '#include "tensor.h"\n#include "intrinsic.h"\n#include "pipe_sync.h"\n#include "local_helper.h"\n',
    )
    _write(tmp_path / "workspace/local_helper.h", "// local helper\n")
    artifact = tmp_path / "artifact"
    kernel = {"source": str(source), "extra_include_dirs": []}

    if with_target:
        _package_external(
            artifact,
            kernel,
            0,
            sdk_roots={},
            platform="a2a3",
            runtime_name="tensormap_and_ringbuffer",
        )
    else:
        _package_external(artifact, kernel, 0, sdk_roots={})

    packaged = sorted(p.name for p in artifact.rglob("*") if p.is_file())
    assert packaged == ["kernel.cpp", "local_helper.h"]
    assert kernel["extra_include_dirs"] == []


def test_package_implicit_cann_header(tmp_path, cann_root, monkeypatch):
    from pypto.jit import _toolchain  # noqa: PLC0415

    runtime = tmp_path / "runtime"
    runtime.mkdir()
    compiler = SimpleNamespace(
        project_root=runtime,
        get_incore_include_dirs=lambda: [str(cann_root / "asc")],
    )
    monkeypatch.setattr(_toolchain, "_selected_compiler", lambda platform: compiler)
    source = tmp_path / "workspace/kernel.cpp"
    _write(source, '#include "sdk.h"\n')
    kernel = {"source": str(source)}
    artifact = tmp_path / "artifact"
    roots = {"cann": _toolchain.SdkRoot(cann_root.resolve(), "build1")}
    _package_external(artifact, kernel, 0, sdk_roots=roots, platform="a5")
    assert (artifact / "extern/0/kernel.cpp").is_file()
    assert not list(artifact.rglob("sdk.h"))


def test_implicit_runtime_include_precedence_and_containment(tmp_path, monkeypatch):
    from pypto.jit import _toolchain  # noqa: PLC0415

    runtime_root = tmp_path / "runtime"
    setup_root = runtime_root / "simpler_setup"
    _write(setup_root / "__init__.py", "")
    rt_inc = runtime_root / "src/a2a3/runtime/tensormap_and_ringbuffer/runtime"
    _write(rt_inc / "tensor.h", '#include "internal_only.h"\n')
    monkeypatch.setitem(
        sys.modules, "simpler_setup", SimpleNamespace(__file__=str(setup_root / "__init__.py"))
    )
    fake_compiler = SimpleNamespace(
        project_root=runtime_root,
        get_incore_include_dirs=lambda: [],
        get_kernel_include_dirs=lambda name: [str(rt_inc)],
    )
    monkeypatch.setattr(_toolchain, "_selected_compiler", lambda platform: fake_compiler)

    # 1. Implicit Simpler include shadows extra_include_dirs (matching KernelCompiler.compile_incore).
    shadow_dir = tmp_path / "extra_shadow"
    _write(shadow_dir / "tensor.h", '#include "must_not_visit.h"\n')
    source = tmp_path / "work1/kernel.cpp"
    _write(source, '#include "tensor.h"\n')
    artifact1 = tmp_path / "artifact1"
    _package_external(
        artifact1,
        {"source": str(source), "extra_include_dirs": [str(shadow_dir)]},
        0,
        sdk_roots={},
        platform="a2a3",
        runtime_name="tensormap_and_ringbuffer",
    )
    assert not list(artifact1.rglob("tensor.h"))

    # 2. Local sibling next to source still wins over implicit Simpler include for quoted #include.
    source2 = tmp_path / "work2/kernel.cpp"
    _write(source2, '#include "tensor.h"\n')
    _write(source2.parent / "tensor.h", "// local sibling\n")
    artifact2 = tmp_path / "artifact2"
    _package_external(
        artifact2,
        {"source": str(source2), "extra_include_dirs": []},
        0,
        sdk_roots={},
        platform="a2a3",
        runtime_name="tensormap_and_ringbuffer",
    )
    assert (artifact2 / "extern/0/tensor.h").read_text() == "// local sibling\n"

    # 3. Escaping symlink inside implicit Simpler include dir fails closed.
    outside = tmp_path / "outside.h"
    _write(outside, "// outside runtime\n")
    (rt_inc / "escaped.h").symlink_to(outside)
    source3 = tmp_path / "work3/kernel.cpp"
    _write(source3, '#include "escaped.h"\n')
    with pytest.raises(UnsupportedArtifactInput, match="Extern include escapes the SDK directory"):
        _package_external(
            tmp_path / "artifact3",
            {"source": str(source3), "extra_include_dirs": []},
            0,
            sdk_roots={},
            platform="a2a3",
            runtime_name="tensormap_and_ringbuffer",
        )

    # 4. Truly missing quoted include still fails closed.
    source4 = tmp_path / "work4/kernel.cpp"
    _write(source4, '#include "does_not_exist.h"\n')
    with pytest.raises(UnsupportedArtifactInput, match="Unresolved local extern include"):
        _package_external(
            tmp_path / "artifact4",
            {"source": str(source4), "extra_include_dirs": []},
            0,
            sdk_roots={},
            platform="a2a3",
            runtime_name="tensormap_and_ringbuffer",
        )


def test_implicit_extern_include_dirs_gracefully_handles_missing_simpler(tmp_path, monkeypatch):
    from pypto.jit._toolchain import SdkRoot, implicit_extern_include_dirs  # noqa: PLC0415

    monkeypatch.setitem(sys.modules, "simpler_setup", None)
    # Real compiler regressions may already have imported this adapter. Hide
    # both import surfaces to model a cold process without the optional SDK.
    monkeypatch.setitem(sys.modules, "pypto.runtime.kernel_compiler", None)
    assert implicit_extern_include_dirs() == ()
    assert implicit_extern_include_dirs("a2a3", "tensormap_and_ringbuffer") == ()

    isa_root = tmp_path / "pto-isa"
    (isa_root / "include/pto").mkdir(parents=True)
    (isa_root / "pkg_inc/pto").mkdir(parents=True)
    roots = {"pto_isa": SdkRoot(isa_root.resolve(), "rev1")}
    dirs = implicit_extern_include_dirs("a2a3", sdk_roots=roots)
    assert implicit_extern_include_dirs("a2a3sim", sdk_roots=roots) == dirs[:2]
    assert dirs == (
        ((isa_root / "include").resolve(), isa_root.resolve()),
        ((isa_root / "include/pto").resolve(), isa_root.resolve()),
        ((isa_root / "pkg_inc").resolve(), isa_root.resolve()),
        ((isa_root / "pkg_inc/pto").resolve(), isa_root.resolve()),
    )


def test_sdk_discovery_prefers_selected_compiler_and_bounds_path_lookup(cann_root, monkeypatch):
    ccec = cann_root / "tools/bisheng_compiler/bin/ccec"
    _write(ccec, "")
    compiler = SimpleNamespace(sdk=SimpleNamespace(ccec=SimpleNamespace(cxx_path=str(ccec))))
    monkeypatch.setenv("ASCEND_HOME_PATH", str(cann_root / "missing"))
    assert identified_sdk_roots(compiler)["cann"].root == cann_root
    monkeypatch.delenv("ASCEND_HOME_PATH")
    which = Mock(return_value=str(ccec))
    monkeypatch.setattr(shutil, "which", which)
    assert "cann" not in identified_sdk_roots()
    which.assert_not_called()
    assert resolve_sdk_include_dir("cann", ".") == str(cann_root)
    which.assert_called_once_with("ccec")


def test_pinned_isa_discovery_only_resolves_an_explicit_artifact_ref(tmp_path, monkeypatch, fake_runtime):
    root = tmp_path / "isa"
    _write(root / "include/pto.h", '#include "unavailable.h"')
    calls = Mock(return_value=str(root))
    cached = lru_cache(maxsize=1)(calls)
    monkeypatch.setattr(pto_isa, "_resolve_pinned_pto_isa_root", cached)
    ensure = Mock(side_effect=cached)
    monkeypatch.setattr(pto_isa, "ensure_pto_isa_root", ensure)
    module = SimpleNamespace(read_pto_isa_pin=lambda: "abcd" * 10)
    monkeypatch.setitem(sys.modules, "simpler_setup.pto_isa", module)
    assert "pto_isa" not in identified_sdk_roots()
    calls.assert_not_called()
    assert resolve_sdk_include_dir("pto_isa", "include") == str(root / "include")
    ensure.assert_called_once_with()
    ensure.reset_mock()
    source = tmp_path / "src/kernel.cpp"
    _write(source, '#include "pto.h"')
    artifact = tmp_path / "generated"
    _chip(artifact)
    _configure_extern(artifact, source, [root / "include"])
    package_generated_sources(artifact, BuildKind.SINGLE_CHIP)
    ensure.assert_not_called()
    record = json.loads((artifact / "kernel_config.json").read_bytes())
    assert record["kernels"][0]["extra_include_dirs"] == [{"sdk": "pto_isa", "relpath": "include"}]
    assert record["sdk_versions"] == {"pto_isa": "abcd" * 10}
    validate_generated_sources(artifact, BuildKind.SINGLE_CHIP)
    calls.assert_called_once_with()


@pytest.mark.parametrize("platform", ["a2a3", "a2a3sim"])
def test_sdk_aliases_share_ready_hits_and_version_changes_rebuild(
    tmp_path, fake_runtime, cann_root, monkeypatch, platform, device_elf, simpler_elf
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYPTO_PROG_BUILD_DIR", raising=False)
    monkeypatch.setattr("pypto.jit._persistent.capture_toolchain", lambda *args: _key().environment)
    builds = []
    source = tmp_path / "kernel.cpp"
    source.write_text('#include "sdk.h"\n#include <local.h>')
    local = tmp_path / "include"
    _write(local / "local.h", "// app header")
    sdk_header = cann_root / "aarch64-linux/asc/sdk.h"
    original_open = Path.open

    def checked_open(path, *args, **kwargs):
        assert path != sdk_header, "cache lookup or packaging read an SDK header"
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", checked_open)
    monkeypatch.setattr(
        pto_isa, "ensure_pto_isa_root", Mock(side_effect=AssertionError("unexpected checkout"))
    )

    def make_entry(include):
        @pl.jit.extern(source=source, include_dirs=[local, include])
        def extern(): ...

        @pl.jit
        def kernel():
            extern()

        def compile_(*args, **kwargs):
            directory = Path(kwargs["output_dir"])
            _generated(directory, BuildKind.SINGLE_CHIP, platform)
            builds.append(directory)
            _configure_extern(directory, source, [local, include])
            return CompiledProgram.from_dir(directory)

        monkeypatch.setattr(kernel, "_compile", compile_)
        return kernel

    alias = make_entry(cann_root / "asc")
    real = make_entry(sdk_header.parent)
    initial_digest = alias._persistent_source_digest()
    assert real._persistent_source_digest() == initial_digest
    config = RunConfig(
        backend_type=BackendType.Ascend910,
        execution_mode=ExecutionMode.SIM if platform == "a2a3sim" else ExecutionMode.ONBOARD,
        cache_config=CacheConfig(enabled=True, root=tmp_path / "cache"),
    )
    with passes.PassContext([]):
        alias.warmup(config=config)
        before = cache_stats()
        assert real.warmup(config=config).program is None
        assert cache_stats().ready_hits == before.ready_hits + 1
        assert len(builds) == 1
        (cann_root / "aarch64-linux/ascend_toolkit_install.info").write_text("innerversion=build2\n")
        assert real._persistent_source_digest() != initial_digest
        real.compile(config=config)
        assert len(builds) == 2
        (local / "local.h").write_text("// updated app header")
        real.compile(config=config)
        assert len(builds) == 3


def test_ordinary_jit_never_discovers_extern_sdks(tmp_path, automatic_jit_case, monkeypatch):
    kernel, _ = automatic_jit_case
    unexpected = Mock(side_effect=AssertionError("unexpected SDK discovery"))
    monkeypatch.setattr("pypto.jit.decorator.identified_sdk_roots", unexpected)
    monkeypatch.setattr("pypto.runtime._artifact_sources.identified_sdk_roots", unexpected)
    config = RunConfig(cache_config=CacheConfig(enabled=True, root=tmp_path / "cache"))
    with passes.PassContext([]):
        kernel.warmup(config=config)
        kernel._artifact_objects.clear()
        kernel.warmup(config=config)
    unexpected.assert_not_called()


@pytest.mark.parametrize("include", ["#include HEADER", '#include "/outside.h"', '#include "missing.h"'])
def test_unsupported_extern_include_fails_closed(tmp_path, fake_runtime, include):
    _chip(tmp_path)
    _write(tmp_path / "external.cpp", include)
    with (tmp_path / "kernel_config.py").open("a") as stream:
        stream.write(f"\nKERNELS[0].update(external=True, source={str(tmp_path / 'external.cpp')!r})\n")
    with pytest.raises(UnsupportedArtifactInput):
        package_generated_sources(tmp_path, BuildKind.SINGLE_CHIP)


@pytest.mark.parametrize("failure", [False, True])
def test_attached_execution_uses_ready_bytes_and_never_retries(tmp_path, fake_runtime, monkeypatch, failure):
    store, generated = _publish(tmp_path, BuildKind.SINGLE_CHIP)
    runtime = ArtifactRuntime(store, generated, "a2a3sim", tmp_path / "runs")
    runtime.load()
    headers = Mock(side_effect=AssertionError("header rewrite"))
    monkeypatch.setattr(importlib.import_module("pypto.ir.compile"), "_ensure_orchestration_headers", headers)
    fake_runtime.runner._compile_and_assemble.reset_mock()
    fake_runtime.runner._compile_and_assemble.side_effect = AssertionError("compilation on ready hit")
    execute = fake_runtime.runner._execute_on_device
    if failure:
        execute.side_effect = RuntimeError("device failure")
        with pytest.raises(RuntimeError, match="device failure"):
            _execute_compiled(
                generated.directory, [], platform="a2a3sim", device_id=0, artifact_runtime=runtime
            )
    else:
        _execute_compiled(
            generated.directory,
            [],
            platform="a2a3sim",
            device_id=0,
            artifact_runtime=runtime,
            dfx=DfxOptions(enable_dump_args=True),
        )
        assert execute.call_args.kwargs["output_prefix"] == str(tmp_path / "runs/dfx_outputs")
    execute.assert_called_once()
    headers.assert_not_called()
    fake_runtime.runner._compile_and_assemble.assert_not_called()
    assert not (store.root / "dfx_outputs").exists()


def test_distributed_assembly_uses_attached_runtime(tmp_path, fake_runtime):
    store, generated = _publish(tmp_path, BuildKind.DISTRIBUTED)
    compiled = restore_artifact(store, generated, tmp_path / "runs")
    chips, runtime_name, sdma = _assemble_chip_callables(compiled)
    assert set(chips) == {"left", "right"}
    assert runtime_name == "test_runtime" and sdma
    assert compiled._artifact_runtime is not None
    assert compiled._artifact_runtime.handle.spec.state is ArtifactState.BINARY_READY


def test_ready_diagnostic_labels_do_not_execute_config(tmp_path, fake_runtime, monkeypatch):
    _chip(tmp_path / "ready")
    _prebuilt.prepare_prebuilt(tmp_path / "ready", "a2a3sim", BuildKind.SINGLE_CHIP)
    (tmp_path / "ready/kernel_config.py").write_text("raise AssertionError('config executed')")
    run = tmp_path / "run"
    run.mkdir()
    # The ready label path must not import the optional compiler-tool package.
    monkeypatch.setitem(sys.modules, "simpler_setup.tools.swimlane_converter", None)
    for name_map in (
        _write_name_map(tmp_path / "ready", run, prebuilt=True),
        _write_dispatch_name_map(run, tmp_path / "ready", {}, prebuilt=True),
    ):
        assert name_map is not None and name_map.parent == run
        assert json.loads(name_map.read_text())["callable_id_to_name"] == {"7": "kernel"}
    assert not list((tmp_path / "ready").rglob("*.pyc"))


def test_prebuilt_preserves_editable_runtime_source_guard(tmp_path, fake_runtime, monkeypatch):
    source = tmp_path / "runtime/python/simpler/__init__.py"
    source.parent.mkdir(parents=True)
    (tmp_path / "runtime/.git").write_text("gitdir: elsewhere")
    monkeypatch.setattr(sys.modules["simpler"], "__file__", str(source), raising=False)
    original = _prebuilt.importlib.import_module

    def import_module(name):
        if name == "simpler.task_interface":
            raise ImportError("runtime source/binary revision mismatch")
        return original(name)

    monkeypatch.setattr(_prebuilt.importlib, "import_module", import_module)
    with pytest.raises(ImportError, match="revision mismatch"):
        _prebuilt._native_callable_interface()


def test_ready_spec_uses_packaged_json_without_executing_python(tmp_path, fake_runtime, monkeypatch):
    _generated(tmp_path, BuildKind.SINGLE_CHIP)
    package_generated_sources(tmp_path, BuildKind.SINGLE_CHIP)
    expected = _prebuilt.ready_spec(tmp_path, _spec(BuildKind.SINGLE_CHIP))
    monkeypatch.setattr(
        "pypto.runtime._artifact_sources.read_kernel_config",
        Mock(side_effect=AssertionError("READY must not execute kernel_config.py")),
    )
    assert _prebuilt.ready_spec(tmp_path, _spec(BuildKind.SINGLE_CHIP)) == expected


@pytest.mark.parametrize("hint", [b"[" * 2000 + b"0" + b"]" * 2000, b"\xff"])
def test_invalid_ready_hint_falls_back_to_generated_lookup(tmp_path, hint):
    store = JITArtifactStore(tmp_path / "cache", private_root=tmp_path / "private")
    key, generated = _key(), _spec()
    slot = store._slot(key, generated)
    slot.mkdir(parents=True)
    (slot / "kernel_config.py").write_text("KERNELS = []\n")
    (slot / "kernel_config.json").write_bytes(hint)
    assert store.lookup_ready(key, generated).status is LookupStatus.MISS


@pytest.mark.parametrize("kind", list(BuildKind))
@pytest.mark.parametrize("damage", ["removed", "invalid_json"])
def test_readonly_ready_hit_survives_generated_slot_loss(tmp_path, fake_runtime, kind, damage):
    store = ArtifactStore(tmp_path / "cache", private_root=tmp_path / "private")

    def packaged(root):
        _generated(root, kind)
        package_generated_sources(root, kind)

    published = store.get_or_build(_key(), _spec(kind), packaged)
    assert published.handle is not None
    generated = published.handle
    runtime = ArtifactRuntime(store, generated, "a2a3sim", tmp_path / "run")
    runtime.load()
    assert runtime.handle.spec.state is ArtifactState.BINARY_READY
    if damage == "removed":
        shutil.rmtree(generated.directory)
    else:
        chip = (
            generated.directory if kind is BuildKind.SINGLE_CHIP else generated.directory / "next_levels/left"
        )
        (chip / "kernel_config.json").write_bytes(b"\xff")

    readonly = JITArtifactStore(store.root, readonly=True)
    fake_runtime.runner._compile_and_assemble.side_effect = AssertionError("unexpected compilation")
    hit = readonly.lookup_ready(generated.key, generated.spec)
    assert hit.status is LookupStatus.HIT and hit.handle is not None and hit.manifest is not None
    assert hit.handle.directory == runtime.handle.directory
    restored = restore_artifact(
        readonly, hit.handle, tmp_path / "readonly-run", _validated_manifest=hit.manifest
    )
    assert restored.program is None
    assert restored._artifact_runtime.load()
    assert not (tmp_path / "readonly-run").exists()


def test_orphan_ready_rejects_ambiguous_valid_stages(tmp_path, fake_runtime):
    store = ArtifactStore(tmp_path / "cache", private_root=tmp_path / "private")
    kind = BuildKind.DISTRIBUTED

    def packaged(root):
        _generated(root, kind)
        package_generated_sources(root, kind)

    published = store.get_or_build(_key(), _spec(kind), packaged)
    assert published.handle is not None
    generated = published.handle
    runtime = ArtifactRuntime(store, generated, "a2a3sim", tmp_path / "run")
    runtime.load()
    first_ready = runtime.handle.directory
    alternative = tmp_path / "alternative"
    shutil.copytree(first_ready, alternative)
    (alternative / "artifact_manifest.json").unlink()
    # Binary count no longer changes the READY contract. Different chip sets
    # still produce distinct stages under one key and must remain ambiguous.
    shutil.copytree(alternative / "next_levels/left", alternative / "next_levels/extra")
    metadata = json.loads((alternative / "distributed_meta.json").read_text())
    metadata["distributed_config"]["device_ids"].append(2)
    (alternative / "distributed_meta.json").write_text(json.dumps(metadata))
    binary = json.loads((alternative / "binary_manifest.json").read_text())
    binary["chips"].append("extra")
    (alternative / "binary_manifest.json").write_text(json.dumps(binary))
    second_spec = _prebuilt.ready_spec(alternative, generated.spec, metadata_only=True)
    assert second_spec != runtime.handle.spec
    second_ready = store.get_or_build(
        generated.key, second_spec, lambda root: shutil.copytree(alternative, root, dirs_exist_ok=True)
    )
    assert second_ready.handle is not None
    assert store.lookup(generated.key, second_spec).status is LookupStatus.HIT
    shutil.rmtree(generated.directory)
    result = JITArtifactStore(store.root, readonly=True).lookup_ready(generated.key, generated.spec)
    assert result.status is LookupStatus.INVALID and result.handle is None
    assert result.reason is not None and "Ambiguous READY stages" in result.reason


def test_orphan_ready_rejects_malformed_candidate(tmp_path, fake_runtime):
    store = ArtifactStore(tmp_path / "cache", private_root=tmp_path / "private")

    def packaged(root):
        _generated(root, BuildKind.SINGLE_CHIP)
        package_generated_sources(root, BuildKind.SINGLE_CHIP)

    published = store.get_or_build(_key(), _spec(), packaged)
    assert published.handle is not None
    generated = published.handle
    runtime = ArtifactRuntime(store, generated, "a2a3sim", tmp_path / "run")
    runtime.load()
    shutil.rmtree(generated.directory)
    (runtime.handle.directory / "kernel_config.json").write_bytes(b"\xff")
    result = JITArtifactStore(store.root, readonly=True).lookup_ready(generated.key, generated.spec)
    assert result.status is LookupStatus.MISS and result.handle is None


@pytest.mark.parametrize("count", [32, 33])
def test_orphan_ready_candidate_limit_stops_directory_iteration(tmp_path, monkeypatch, count):
    store = JITArtifactStore(tmp_path / "cache", readonly=True)
    key, generated = _key(), _spec()
    parent = store._slot(key, generated).parent.parent
    parent.mkdir(parents=True)
    visited = []
    closed = []

    def entries():
        for index in range(count):
            visited.append(index)
            yield SimpleNamespace(name=f"{index:064x}", is_dir=lambda **kwargs: True)
        if count > 32:
            raise AssertionError("scanned past the first excess candidate")

    @contextmanager
    def scandir(directory):
        assert directory == parent
        try:
            yield entries()
        finally:
            closed.append(True)

    monkeypatch.setattr("pypto.jit._persistent.os.scandir", scandir)
    result = store.lookup_ready(key, generated)
    assert len(visited) == count and closed == [True]
    assert result.handle is None
    if count == 32:
        assert result.status is LookupStatus.MISS
    else:
        assert result.status is LookupStatus.INVALID
        assert result.reason is not None and "Too many READY candidates" in result.reason


def test_ready_spec_requires_child_manifests_and_inventories_binaries(tmp_path, fake_runtime):
    store, generated = _publish(tmp_path, BuildKind.DISTRIBUTED)
    runtime = ArtifactRuntime(store, generated, "a2a3sim", tmp_path / "run")
    runtime.load()
    required = set(runtime.handle.spec.required_files)
    inventory = _artifact_manifest.read_manifest(runtime.directory, runtime.handle.key, runtime.handle.spec)
    files = {entry["path"] for entry in inventory["files"]}
    assert "binary_manifest.json" in required
    for name in ("left", "right"):
        for file in ("binary_manifest.json", "prebuilt/orchestration.bin"):
            assert f"next_levels/{name}/{file}" in required
        assert f"next_levels/{name}/prebuilt/kernel_0.bin" in files


def test_altered_handle_fails_before_source_execution(tmp_path, fake_runtime):
    store, handle = _publish(tmp_path, BuildKind.SINGLE_CHIP)
    runtime = ArtifactRuntime(store, handle, "a2a3sim", tmp_path / "run")
    (handle.directory / "kernel_config.py").write_text("raise AssertionError('must not execute')")
    with pytest.raises(ValueError, match="manifest"):
        runtime.load()
    fake_runtime.runner._compile_and_assemble.assert_not_called()


def test_distributed_missing_declared_child_config_cannot_be_published(tmp_path, fake_runtime):
    store = ArtifactStore(tmp_path / "cache", private_root=tmp_path / "private")

    def incomplete(root):
        _generated(root, BuildKind.DISTRIBUTED)
        (root / "next_levels/right/kernel_config.py").unlink()

    with pytest.raises(ValueError, match="missing required files.*right/kernel_config"):
        store.get_or_build(_key(), _spec(BuildKind.DISTRIBUTED), incomplete)
    fake_runtime.runner._compile_and_assemble.assert_not_called()


def test_distributed_auxiliary_directories_are_not_chip_builds(tmp_path, fake_runtime):
    def generated(root):
        _generated(root, BuildKind.DISTRIBUTED)
        _write(root / "next_levels/scratch/notes.txt", "auxiliary data")
        package_generated_sources(root, BuildKind.DISTRIBUTED)

    store = ArtifactStore(tmp_path / "cache", private_root=tmp_path / "private")
    result = store.get_or_build(_key(), _spec(BuildKind.DISTRIBUTED), generated)
    assert result.handle is not None
    runtime = ArtifactRuntime(store, result.handle, "a2a3sim", tmp_path / "run")
    assert set(runtime.load()) == {"left", "right"}
    assert fake_runtime.runner._compile_and_assemble.call_count == 2
    assert (runtime.directory / "next_levels/scratch/notes.txt").is_file()


@pytest.mark.parametrize("include_dirs", ["empty", "none"])
def test_packaged_extern_promotes_after_store_drops_empty_directories(tmp_path, fake_runtime, include_dirs):
    external = tmp_path / "extern-source"
    _write(external / "kernel.cpp", "// external kernel")
    empty = external / "empty"
    empty.mkdir()
    configured = [str(empty)] if include_dirs == "empty" else None

    def generated(root):
        _generated(root, BuildKind.SINGLE_CHIP)
        with (root / "kernel_config.py").open("a") as stream:
            stream.write(
                f"\nKERNELS[0].update(external=True, source={str(external / 'kernel.cpp')!r}, "
                f"extra_include_dirs={configured!r})\n"
            )
        package_generated_sources(root, BuildKind.SINGLE_CHIP)

    store = ArtifactStore(tmp_path / "cache", private_root=tmp_path / "private")
    result = store.get_or_build(_key(), _spec(), generated)
    assert result.handle is not None
    shutil.rmtree(external)
    runtime = ArtifactRuntime(store, result.handle, "a2a3sim", tmp_path / "run")
    assert runtime.load()["."][1] == "test_runtime"
    assert runtime.handle.spec.state is ArtifactState.BINARY_READY


@pytest.mark.parametrize("unknown", [False, True])
def test_text_only_packaging_and_binary_admission(tmp_path, fake_runtime, unknown):
    root = tmp_path / "chip"
    _generated(root, BuildKind.SINGLE_CHIP)
    external = tmp_path / "bundle"
    _write(external / "entry.cpp", '#include "call_adapter.hpp"')
    _write(external / "call_adapter.hpp", '#include "native/device_callable.hpp"')
    _write(external / "native/device_callable.hpp", '#include "asc_ext/local.h"')
    headers = [
        "c_api/asc_simd.h",
        "c_api/scalar_compute/scalar_compute.h",
        "tensormap_and_ringbuffer/tensor.h",
        "host_build_graph/tensor.h",
    ]
    if unknown:
        headers.append("c_api/unknown.h")
    _write(external / "asc_ext/local.h", "\n".join(f'#include "{name}"' for name in headers))
    with (root / "kernel_config.py").open("a") as stream:
        stream.write(
            f"\nKERNELS[0].update(external=True, binary_policy='a5-text-only', "
            f"source={str(external / 'entry.cpp')!r}, extra_include_dirs=[{str(external)!r}])\n"
        )
    if unknown:
        with pytest.raises(UnsupportedArtifactInput, match="unknown.h"):
            package_generated_sources(root, BuildKind.SINGLE_CHIP)
        return
    package_generated_sources(root, BuildKind.SINGLE_CHIP)
    for file in external.rglob("*"):
        if file.is_file():
            assert (root / "extern/0" / file.relative_to(external)).read_bytes() == file.read_bytes()
    shutil.rmtree(external)
    validate_generated_sources(root, BuildKind.SINGLE_CHIP)
    _prebuilt.prepare_prebuilt(root, "a5", BuildKind.SINGLE_CHIP)
    loaded = _prebuilt.read_prebuilt(root, "a5", BuildKind.SINGLE_CHIP)
    assert loaded["."]["kernels"][0]["binary_policy"] == "a5-text-only"
    manifest = root / _prebuilt.BINARY_MANIFEST
    record = json.loads(manifest.read_bytes())
    for value in (None, "ordinary", "unknown"):
        if value is None:
            del record["kernels"][0]["binary_policy"]
        else:
            record["kernels"][0]["binary_policy"] = value
        manifest.write_text(json.dumps(record))
        with pytest.raises(ValueError, match="binary_policy"):
            _prebuilt.read_prebuilt(root, "a5", BuildKind.SINGLE_CHIP)


@pytest.mark.parametrize("link_kind", ["header", "include_dir", "parent_traversal"])
def test_extern_symlinks_fail_before_generated_publication(tmp_path, fake_runtime, link_kind):
    external = tmp_path / "extern-source"
    _write(external / "kernel.cpp", '#include "alias/header.hpp"')
    _write(external / "real/header.hpp", "// header")
    if link_kind == "parent_traversal":
        (external / "real/deep").mkdir()
        (external / "alias").symlink_to(external / "real/deep", target_is_directory=True)
        _write(external / "header.hpp", "// wrong lexical parent")
        _write(external / "kernel.cpp", '#include "alias/../header.hpp"')
    elif link_kind == "include_dir":
        (external / "alias").symlink_to(external / "real", target_is_directory=True)
    else:
        (external / "alias").mkdir()
        (external / "alias/header.hpp").symlink_to(external / "real/header.hpp")

    def generated(root):
        _generated(root, BuildKind.SINGLE_CHIP)
        with (root / "kernel_config.py").open("a") as stream:
            stream.write(f"\nKERNELS[0].update(external=True, source={str(external / 'kernel.cpp')!r})\n")
        package_generated_sources(root, BuildKind.SINGLE_CHIP)

    store = ArtifactStore(tmp_path / "cache", private_root=tmp_path / "private")
    with pytest.raises(UnsupportedArtifactInput, match="Symbolic links in extern inputs"):
        store.get_or_build(_key(), _spec(), generated)
    assert store.lookup(_key(), _spec()).status is LookupStatus.MISS


@pytest.mark.parametrize("kind", list(BuildKind))
@pytest.mark.parametrize("attach", ["restore", "bind"])
def test_ready_attachment_hashes_each_payload_once(tmp_path, fake_runtime, kind, attach):
    store, generated = _publish(tmp_path, kind)
    runtime = ArtifactRuntime(store, generated, "a2a3sim", tmp_path / "run")
    runtime.load()
    handle = runtime.handle
    cls = CompiledProgram if kind is BuildKind.SINGLE_CHIP else DistributedCompiledProgram
    compiled = cls.from_dir(handle.directory) if attach == "bind" else None
    metadata_cls = CompiledArtifact if kind is BuildKind.SINGLE_CHIP else DistributedCompiledProgram
    with (
        patch.object(_artifact_manifest, "_file_digest", wraps=_artifact_manifest._file_digest) as digest,
        patch.object(metadata_cls, "from_dir", wraps=metadata_cls.from_dir) as from_dir,
        patch.object(_prebuilt.hashlib, "sha256", wraps=_prebuilt.hashlib.sha256) as sha,
    ):
        if attach == "restore":
            compiled = restore_artifact(store, handle, tmp_path / "restored-run")
        else:
            bind_artifact(compiled, store, handle, tmp_path / "bound-run")
        assert compiled is not None and compiled._artifact_runtime is not None
        payload_hashes = sha.call_count
        compiled._artifact_runtime.load()
        compiled._artifact_runtime.load()
        paths = [call.args[0] for call in digest.call_args_list]
        expected = {
            p for p in handle.directory.rglob("*") if p.is_file() and p.name != "artifact_manifest.json"
        }
        assert set(paths) == expected and len(paths) == len(expected)
        # No additional SHA pass over binaries while reconstructing callables.
        assert sha.call_count == payload_hashes
        from_dir.assert_called_once_with(handle.directory)


@pytest.mark.parametrize("damage", ["payload", "inner_digest"])
def test_ready_attachment_rejects_corruption_before_callables(tmp_path, fake_runtime, damage):
    store, generated = _publish(tmp_path, BuildKind.SINGLE_CHIP)
    runtime = ArtifactRuntime(store, generated, "a2a3sim", tmp_path / "run")
    runtime.load()
    handle = runtime.handle
    if damage == "payload":
        (handle.directory / "prebuilt/kernel_0.bin").write_bytes(b"wrong kernel")
    else:
        # Even an outer inventory certifying these bytes cannot override a
        # contradictory digest in the binary loader's inner contract.
        marker = handle.directory / _prebuilt.BINARY_MANIFEST
        record = json.loads(marker.read_bytes())
        record["kernels"][0]["binary"]["sha256"] = "0" * 64
        marker.write_text(json.dumps(record))
        outer = _artifact_manifest.make_manifest(handle.directory, handle.key, handle.spec)
        (handle.directory / "artifact_manifest.json").write_bytes(_artifact_manifest.encode_manifest(outer))
    fake_runtime.interface.CoreCallable.build.reset_mock()
    fake_runtime.interface.ChipCallable.build.reset_mock()
    with pytest.raises(ValueError):
        restored = restore_artifact(store, handle, tmp_path / "restored-run")
        restored.load()
    fake_runtime.interface.CoreCallable.build.assert_not_called()
    fake_runtime.interface.ChipCallable.build.assert_not_called()


@pytest.mark.parametrize("with_includes", [False, True])
def test_extern_workspace_ancestor_symlink_is_relocatable(tmp_path, fake_runtime, with_includes):
    workspace = tmp_path / "workspace"
    _write(workspace / "extern/src/kernel.cpp", '#include "../include/header.hpp"')
    _write(workspace / "extern/include/header.hpp", "// header")
    alias = tmp_path / "alias"
    alias.symlink_to(workspace, target_is_directory=True)
    root = tmp_path / "generated"
    _chip(root)
    source = alias / "extern/src/kernel.cpp"
    includes = [str(alias / "extern/include")] if with_includes else []
    with (root / "kernel_config.py").open("a") as stream:
        stream.write(
            f"\nKERNELS[0].update(external=True, source={str(source)!r}, extra_include_dirs={includes!r})\n"
        )
    package_generated_sources(root, BuildKind.SINGLE_CHIP)
    shutil.rmtree(workspace)
    config = read_kernel_config(root / "kernel_config.py")
    packaged = Path(config.KERNELS[0]["source"])
    assert (packaged.parent / "../include/header.hpp").read_bytes() == b"// header"


@pytest.mark.parametrize(
    "source",
    [
        b'/*\n#include MACRO\n*/\n#include "header.hpp"\n',
        b'#if 0\n#include "gone.h"\n#endif\n#include "header.hpp"\n',
        b'// caf\xe9\n#include "header.hpp"\n',
    ],
)
def test_extern_scanning_preserves_original_bytes(tmp_path, fake_runtime, source):
    root = tmp_path / "generated"
    _chip(root)
    external = tmp_path / "external"
    external.mkdir()
    (external / "kernel.cpp").write_bytes(source)
    (external / "header.hpp").write_bytes(b"// caf\xe9")
    with (root / "kernel_config.py").open("a") as stream:
        stream.write(f"\nKERNELS[0].update(external=True, source={str(external / 'kernel.cpp')!r})\n")
    package_generated_sources(root, BuildKind.SINGLE_CHIP)
    shutil.rmtree(external)
    packaged = Path(read_kernel_config(root / "kernel_config.py").KERNELS[0]["source"])
    assert packaged.read_bytes() == source
    assert (packaged.parent / "header.hpp").read_bytes() == b"// caf\xe9"


@pytest.mark.parametrize("kind", list(BuildKind))
def test_ready_publication_prunes_all_chip_caches_and_sidecars(tmp_path, fake_runtime, kind):
    store, generated = _publish(tmp_path, kind)
    compile_ = fake_runtime.runner._compile_and_assemble.side_effect

    def with_legacy_outputs(root, platform, **kwargs):
        compile_(root, platform, **kwargs)
        _write(root / "cache/.binary_context.lock", "")
        _write(root / "cache/binary_context.json", "{}")
        _write(root / "cache/kernel.bin", "duplicate kernel")
        _write(root / "kernels/kernel.o", "intermediate kernel")
        _write(root / "kernels/kernel.so", "duplicate kernel")
        _write(root / "orchestration/main.so", "duplicate orchestration")
        _write(root / "extern/input.o", "extern input must survive")

    fake_runtime.runner._compile_and_assemble.side_effect = with_legacy_outputs
    runtime = ArtifactRuntime(store, generated, "a2a3sim", tmp_path / "run")
    runtime.load()
    for chip in _prebuilt.chip_directories(runtime.directory, kind).values():
        assert not (chip / "cache").exists()
        assert not (chip / "kernels/kernel.o").exists()
        assert not (chip / "kernels/kernel.so").exists()
        assert not (chip / "orchestration/main.so").exists()
        assert (chip / "extern/input.o").read_text() == "extern input must survive"
        assert (chip / "kernels/kernel.cpp").is_file()
        assert (chip / "orchestration/main.cpp").is_file()
    assert store.lookup(runtime.handle.key, runtime.handle.spec).status is LookupStatus.HIT


def test_ready_spec_drops_declared_legacy_outputs_but_retains_sources(tmp_path, fake_runtime):
    store = ArtifactStore(tmp_path / "cache", private_root=tmp_path / "private")
    legacy = ("cache/binary_context.json", "kernels/kernel.o", "orchestration/main.so")
    source = "kernels/kernel.cpp"
    spec = ArtifactSpec(
        ArtifactState.GENERATED, BuildKind.SINGLE_CHIP, (*_spec().required_files, *legacy, source)
    )

    def generated(root):
        _generated(root, BuildKind.SINGLE_CHIP)
        for name in legacy:
            _write(root / name, "inherited output")

    built = store.get_or_build(_key(), spec, generated)
    assert built.handle is not None
    runtime = ArtifactRuntime(store, built.handle, "a2a3sim", tmp_path / "run")
    runtime.load()
    assert not set(legacy).intersection(runtime.handle.spec.required_files)
    assert source in runtime.handle.spec.required_files
    assert (runtime.directory / source).is_file()
    assert store.lookup(runtime.handle.key, runtime.handle.spec).status is LookupStatus.HIT


@pytest.mark.parametrize("kind", list(BuildKind))
def test_automatic_jit_publication_ready_restore_and_disabled_ir(tmp_path, fake_runtime, monkeypatch, kind):
    factory = pl.jit.host if kind is BuildKind.DISTRIBUTED else pl.jit

    @factory
    def kernel():
        pass

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYPTO_PROG_BUILD_DIR", raising=False)
    monkeypatch.setattr("pypto.jit._persistent.capture_toolchain", lambda *args: _key().environment)
    builds = []

    def compile_(*args, **kwargs):
        root = Path(kwargs.get("output_dir", tmp_path / f"private-{len(builds)}"))
        _generated(root, kind)
        cls = CompiledProgram if kind is BuildKind.SINGLE_CHIP else DistributedCompiledProgram
        compiled = cls.from_dir(root)
        compiled._program = ir.Program([], "fixture", ir.Span.unknown())
        builds.append(compiled)
        return compiled

    monkeypatch.setattr(kernel, "_compile", compile_)
    config = RunConfig(platform="a2a3sim", cache_config=CacheConfig(enabled=True, root=tmp_path / "cache"))
    # Runtime UTs install verification instruments, which intentionally bypass caches.
    with passes.PassContext([]):
        before = cache_stats()
        fresh = kernel.compile(config=config)
        assert fresh.program is not None
        assert fresh._artifact_runtime.handle.spec.state is ArtifactState.GENERATED
        assert kernel.warmup(config=config) is fresh
        assert fresh._artifact_runtime.handle.spec.state is ArtifactState.BINARY_READY
        assert len(builds) == 1
        count = 1 if kind is BuildKind.SINGLE_CHIP else 2
        assert fake_runtime.runner._compile_and_assemble.call_count == count
        # Independent JIT object caches exercise the same path used in a new process.
        kernel._artifact_objects.clear()
        fake_runtime.runner._compile_and_assemble.side_effect = AssertionError(
            "unexpected binary compilation"
        )
        restored = kernel.warmup(config=config)
        assert restored.program is None
        assert len(builds) == 1
        delta = cache_stats()
        assert delta.requests - before.requests == 3
        assert delta.generation_builds - before.generation_builds == 1
        assert delta.binary_builds - before.binary_builds == 1
        assert delta.ready_hits - before.ready_hits == 1
        assert delta.object_hits - before.object_hits == 1
        readonly = RunConfig(
            platform="a2a3sim", cache_config=CacheConfig(enabled=True, readonly=True, root=tmp_path / "cache")
        )
        files_before = {p: p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()}
        assert kernel.warmup(config=readonly).program is None
        assert files_before == {p: p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()}
        assert not list((tmp_path / "cache").rglob("__pycache__"))
        private_config = RunConfig(platform="a2a3sim", cache_config=CacheConfig(enabled=False))
        private = kernel.compile(config=private_config)
        assert private.program is not None and len(builds) == 2
        assert kernel.compile(config=private_config) is private


@pytest.fixture
def distributed_jit_case(tmp_path, fake_runtime, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYPTO_PROG_BUILD_DIR", raising=False)
    monkeypatch.setattr("pypto.jit._persistent.capture_toolchain", lambda *args: _key().environment)

    def compile_(*args, output_dir, distributed_config=None, **kwargs):
        context = passes.PassContext.current()
        assert context is not None
        runtime = passes.runtime_kind_to_name(context.get_runtime())
        dc = replace(distributed_config or DistributedConfig(), runtime=runtime)
        root = Path(output_dir)
        _generated(root, BuildKind.DISTRIBUTED, distributed_config=dc)
        return DistributedCompiledProgram.from_dir(root)

    build = Mock(side_effect=compile_)

    def make_kernel():
        @pl.jit.host
        def kernel():
            pass

        monkeypatch.setattr(kernel, "_compile", build)
        return kernel

    return make_kernel, build


@pytest.mark.parametrize("stage", (ArtifactState.GENERATED, ArtifactState.BINARY_READY))
@pytest.mark.parametrize(
    ("original_dc", "requested_dc"),
    [
        pytest.param(DistributedConfig([0, 1]), DistributedConfig([2, 3]), id="device-ids"),
        pytest.param(None, DistributedConfig([0, 1, 2, 3]), id="default-to-four-devices"),
        pytest.param(DistributedConfig([0]), DistributedConfig([0, 1, 2, 3]), id="one-to-four-devices"),
        pytest.param(DistributedConfig(), DistributedConfig(num_sub_workers=2), id="sub-workers"),
        pytest.param(DistributedConfig(), DistributedConfig(aicpu_thread_num=4), id="aicpu-threads"),
        pytest.param(
            DistributedConfig([0, 1], num_sub_workers=2, aicpu_thread_num=4), None, id="restore-defaults"
        ),
    ],
)
def test_distributed_runtime_config_reuses_persistent_artifacts(
    tmp_path, distributed_jit_case, fake_runtime, stage, original_dc, requested_dc
):
    make_kernel, build = distributed_jit_case
    kernel = make_kernel()
    cache = CacheConfig(enabled=True, root=tmp_path / "cache")
    original = RunConfig(execution_mode=ExecutionMode.SIM, cache_config=cache, distributed_config=original_dc)
    if requested_dc is not None:
        requested_dc = replace(requested_dc, device_ids=list(requested_dc.device_ids))
    requested = replace(original, distributed_config=requested_dc)
    use = kernel.compile if stage is ArtifactState.GENERATED else kernel.warmup
    binary_build = fake_runtime.runner._compile_and_assemble

    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        first = use(config=original)
        handle = first._artifact_runtime.handle
        assert handle.spec.state is stage
        assert first._distributed_config == replace(
            original_dc or DistributedConfig(), runtime="host_build_graph"
        )
        build.assert_called_once()
        assert binary_build.call_count == (2 if stage is ArtifactState.BINARY_READY else 0)
        build.reset_mock(side_effect=True)
        build.side_effect = AssertionError("unexpected generation")
        binary_build.reset_mock(side_effect=True)
        binary_build.side_effect = AssertionError("unexpected binary compilation")

        same_process = use(config=requested)
        assert same_process is not first
        assert set(kernel._artifact_objects.values()) == {first, same_process}
        assert use(config=original) is first
        assert use(config=requested) is same_process
        kernel._artifact_objects.clear()
        fresh_process = use(config=requested)

    expected = replace(requested_dc or DistributedConfig(), runtime="host_build_graph")
    assert fresh_process is not same_process
    if requested_dc is not None:
        expected = replace(expected, device_ids=list(expected.device_ids))
        requested_dc.device_ids.append(9)
    for restored in (same_process, fresh_process):
        assert isinstance(restored, DistributedCompiledProgram)
        assert restored._artifact_runtime is not None
        assert restored._artifact_runtime.handle == handle
        assert restored._distributed_config == expected
    build.assert_not_called()
    binary_build.assert_not_called()


def test_distributed_persistent_key_tracks_pass_context_runtime(tmp_path, distributed_jit_case):
    make_kernel, build = distributed_jit_case
    kernel = make_kernel()
    config = RunConfig(
        execution_mode=ExecutionMode.SIM,
        cache_config=CacheConfig(enabled=True, root=tmp_path / "cache"),
        distributed_config=DistributedConfig(device_ids=[2, 3]),
    )
    with passes.PassContext([], runtime=passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER):
        tmr = kernel.compile(config=config)
    kernel._artifact_objects.clear()
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        hbg = kernel.compile(config=config)
    assert tmr._artifact_runtime.handle.key != hbg._artifact_runtime.handle.key
    assert tmr._distributed_config.runtime == "tensormap_and_ringbuffer"
    assert hbg._distributed_config.runtime == "host_build_graph"
    assert build.call_count == 2


@pytest.mark.parametrize("mode", ["readonly", "published", "unpackageable"])
def test_distributed_build_flight_rebinds_shared_result(tmp_path, distributed_jit_case, monkeypatch, mode):
    make_kernel, build = distributed_jit_case
    leader_kernel, follower_kernel = make_kernel(), make_kernel()
    root = tmp_path / "cache"
    config = RunConfig(
        execution_mode=ExecutionMode.SIM,
        cache_config=CacheConfig(enabled=True, root=root, readonly=mode == "readonly"),
    )
    leader_started, follower_waiting, release_build = Event(), Event(), Event()
    compile_ = build.side_effect

    def wait_then_build(*args, **kwargs):
        leader_started.set()
        assert release_build.wait(timeout=10)
        return compile_(*args, **kwargs)

    class ObservedFuture(Future):
        def result(self, timeout=None):
            follower_waiting.set()
            return super().result(timeout)

    build.side_effect = wait_then_build
    monkeypatch.setattr("pypto.jit.artifact_cache.Future", ObservedFuture)
    if mode == "unpackageable":
        monkeypatch.setattr(
            "pypto.runtime._artifact_sources.package_generated_sources",
            Mock(side_effect=UnsupportedArtifactInput("cannot package fixture")),
        )

    def compile_on(kernel, device_ids):
        with passes.PassContext([]):
            return kernel.compile(config=replace(config, distributed_config=DistributedConfig(device_ids)))

    # Each JIT function has its own object-cache lock. Both resolve the same store key.
    with ThreadPoolExecutor(max_workers=2) as pool:
        leader = pool.submit(compile_on, leader_kernel, [0, 1])
        try:
            assert leader_started.wait(timeout=10)
            follower = pool.submit(compile_on, follower_kernel, [2, 3])
            assert follower_waiting.wait(timeout=10)
        finally:
            release_build.set()
        first, second = leader.result(timeout=10), follower.result(timeout=10)

    build.assert_called_once()
    assert first is not second
    assert first._distributed_config.device_ids == [0, 1]
    assert second._distributed_config.device_ids == [2, 3]
    assert first.output_dir == second.output_dir
    if mode == "readonly":
        assert not root.exists()


@pytest.fixture
def automatic_jit_case(tmp_path, fake_runtime, monkeypatch):
    @pl.jit
    def kernel():
        pass

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYPTO_PROG_BUILD_DIR", raising=False)
    monkeypatch.setattr("pypto.jit._persistent.capture_toolchain", lambda *args: _key().environment)
    builds = []

    def compile_(*args, **kwargs):
        root = Path(kwargs.get("output_dir", tmp_path / f"private-{len(builds)}"))
        _generated(root, BuildKind.SINGLE_CHIP)
        compiled = CompiledProgram.from_dir(root)
        compiled._program = ir.Program([], "fixture", ir.Span.unknown())
        builds.append(compiled)
        return compiled

    monkeypatch.setattr(kernel, "_compile", compile_)
    return kernel, builds


def test_orphan_ready_warmup_is_a_readonly_hit(tmp_path, automatic_jit_case, fake_runtime):
    kernel, builds = automatic_jit_case
    root = tmp_path / "cache"
    writable = RunConfig(platform="a2a3sim", cache_config=CacheConfig(enabled=True, root=root))
    readonly = RunConfig(platform="a2a3sim", cache_config=CacheConfig(enabled=True, readonly=True, root=root))
    with passes.PassContext([]):
        kernel.warmup(config=writable)
        generated = list((root / "artifacts").rglob("generated"))
        assert len(generated) == 1
        shutil.rmtree(generated[0])
        kernel._artifact_objects.clear()
        fake_runtime.runner._compile_and_assemble.side_effect = AssertionError("unexpected compilation")
        before = cache_stats()
        restored = kernel.warmup(config=readonly)
        after = cache_stats()
    assert restored.program is None
    assert len(builds) == 1
    assert after.ready_hits - before.ready_hits == 1
    for field in ("misses", "bypasses", "generation_builds", "binary_builds"):
        assert getattr(after, field) - getattr(before, field) == 0


def test_ready_hit_validates_once_and_does_not_execute_generated_configuration(
    tmp_path, automatic_jit_case, monkeypatch
):
    from pypto.jit import artifact_cache  # noqa: PLC0415

    kernel, builds = automatic_jit_case
    config = RunConfig(platform="a2a3sim", cache_config=CacheConfig(enabled=True, root=tmp_path / "cache"))
    with passes.PassContext([]):
        compiled = kernel.warmup(config=config)
        kernel._artifact_objects.clear()
        reads = Mock(wraps=artifact_cache.read_manifest)
        monkeypatch.setattr(artifact_cache, "read_manifest", reads)
        monkeypatch.setattr(
            "pypto.runtime._artifact_runtime.read_manifest",
            Mock(side_effect=AssertionError("must reuse the validated lookup manifest")),
        )
        monkeypatch.setattr(
            "pypto.runtime._artifact_sources.read_kernel_config",
            Mock(side_effect=AssertionError("must not execute generated Python")),
        )
        restored = kernel.warmup(config=config)
    assert len(builds) == 1
    assert restored is not compiled
    assert reads.call_count == 1
    assert reads.call_args.args[2].state is ArtifactState.BINARY_READY


def test_published_artifact_is_restored_for_a_different_scalar_value(tmp_path, fake_runtime, monkeypatch):
    """A second process reuses the published artifact when only a scalar differs.

    A scalar parameter is a runtime value (issue #2751), so it is absent from
    both the in-process key and the persisted specialization identity. Clearing
    the object cache is the same path a new process takes.
    """

    @pl.jit
    def kernel(n: pl.Scalar[pl.INT32]):
        pass

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYPTO_PROG_BUILD_DIR", raising=False)
    monkeypatch.setattr("pypto.jit._persistent.capture_toolchain", lambda *args: _key().environment)
    builds = []

    def compile_(*args, **kwargs):
        root = Path(kwargs.get("output_dir", tmp_path / f"private-{len(builds)}"))
        _generated(root, BuildKind.SINGLE_CHIP)
        compiled = CompiledProgram.from_dir(root)
        compiled._program = ir.Program([], "fixture", ir.Span.unknown())
        builds.append(compiled)
        return compiled

    monkeypatch.setattr(kernel, "_compile", compile_)
    config = RunConfig(platform="a2a3sim", cache_config=CacheConfig(enabled=True, root=tmp_path / "cache"))
    # Runtime UTs install verification instruments, which intentionally bypass caches.
    with passes.PassContext([]):
        published = kernel.compile(n=1, config=config)
        assert published.program is not None
        kernel._artifact_objects.clear()
        restored = kernel.compile(n=999, config=config)
    assert restored is not published
    assert restored.program is None  # came back from the store, not from a build
    assert len(builds) == 1


def test_constexpr_values_publish_separate_artifacts(tmp_path, fake_runtime, monkeypatch):
    """Two constants publish two artifacts, and each is restored on its own key.

    A scalar would share one entry (issue #2751); a ``pl.constexpr`` must not,
    or a second process would restore the artifact built for the other constant.
    """

    @pl.jit
    def kernel(BLOCK: pl.constexpr):
        pass

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYPTO_PROG_BUILD_DIR", raising=False)
    monkeypatch.setattr("pypto.jit._persistent.capture_toolchain", lambda *args: _key().environment)
    builds = []

    def compile_(*args, **kwargs):
        root = Path(kwargs.get("output_dir", tmp_path / f"private-{len(builds)}"))
        _generated(root, BuildKind.SINGLE_CHIP)
        compiled = CompiledProgram.from_dir(root)
        compiled._program = ir.Program([], "fixture", ir.Span.unknown())
        builds.append(compiled)
        return compiled

    monkeypatch.setattr(kernel, "_compile", compile_)
    config = RunConfig(platform="a2a3sim", cache_config=CacheConfig(enabled=True, root=tmp_path / "cache"))
    # Runtime UTs install verification instruments, which intentionally bypass caches.
    with passes.PassContext([]):
        small = kernel.compile(BLOCK=16, config=config)
        large = kernel.compile(BLOCK=32, config=config)
        assert small is not large
        assert len(builds) == 2
        # Clearing the object cache is the path a new process takes.
        kernel._artifact_objects.clear()
        restored_small = kernel.compile(BLOCK=16, config=config)
        restored_large = kernel.compile(BLOCK=32, config=config)
    assert restored_small is not restored_large
    assert restored_small.program is None and restored_large.program is None
    assert len(builds) == 2, "restoration must not rebuild either constant"


def test_automatic_jit_refreshes_sources_before_object_hit(tmp_path, automatic_jit_case):
    kernel, builds = automatic_jit_case
    source = tmp_path / "extra.py"
    source.write_text("value = 1")
    config = RunConfig(
        cache_config=CacheConfig(enabled=True, root=tmp_path / "cache", extra_source_paths=(source,))
    )
    with passes.PassContext([]):
        first = kernel.compile(config=config)
        source.write_text("value = 2")
        second = kernel.compile(config=config)
        assert first is not second and len(builds) == 2
        assert kernel.compile(config=config) is second
        source.unlink()
        private = kernel.compile(config=config)
        assert private.program is not None and private._artifact_runtime is None
        assert len(builds) == 3


@pytest.mark.parametrize("fallback", ["readonly", "invalid", "storage_error"])
def test_automatic_jit_private_fallback_reuses_concurrent_object(tmp_path, automatic_jit_case, fallback):
    kernel, builds = automatic_jit_case
    root = tmp_path / "cache"
    config = RunConfig(cache_config=CacheConfig(enabled=True, root=root, readonly=fallback == "readonly"))
    if fallback == "storage_error":
        root.write_text("not a directory")
    elif fallback == "invalid":
        with passes.PassContext([]):
            first = kernel.compile(config=config)
        handle = first._artifact_runtime.handle
        (handle.directory / "compiled_meta.json").write_text("corrupt payload")
        kernel._artifact_objects.clear()
    count_before = len(builds)

    def compile_(_):
        with passes.PassContext([]):
            return kernel.compile(config=config)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(compile_, range(8)))
    assert len(builds) - count_before == 1
    assert all(result is results[0] for result in results)
    assert results[0].program is not None and results[0]._artifact_runtime is None
    if fallback == "readonly":
        assert not root.exists()
    elif fallback == "storage_error":
        assert root.read_text() == "not a directory"
    else:
        assert (handle.directory / "compiled_meta.json").read_text() == "corrupt payload"


def test_automatic_jit_changing_source_during_build_stays_private(tmp_path, automatic_jit_case, monkeypatch):
    kernel, builds = automatic_jit_case
    source = tmp_path / "extra.py"
    source.write_text("before")
    original = kernel._compile

    def compile_(*args, **kwargs):
        compiled = original(*args, **kwargs)
        source.write_text("after")
        return compiled

    monkeypatch.setattr(kernel, "_compile", compile_)
    root = tmp_path / "cache"
    config = RunConfig(cache_config=CacheConfig(enabled=True, root=root, extra_source_paths=(source,)))
    with passes.PassContext([]):
        private = kernel.compile(config=config)
        assert private._artifact_runtime is None
        assert not list(root.rglob("artifact_manifest.json"))
        published = kernel.compile(config=config)
        assert published._artifact_runtime is not None and len(builds) == 2


def test_cache_statistics_distinguish_disabled_forced_and_unavailable(
    tmp_path, automatic_jit_case, monkeypatch
):
    kernel, builds = automatic_jit_case
    disabled = RunConfig(cache_config=CacheConfig(enabled=False))
    before = cache_stats()
    with passes.PassContext([]):
        first = kernel.compile(config=disabled)
        assert kernel.compile(config=disabled) is first
        after = cache_stats()
        assert after.disabled_requests - before.disabled_requests == 2
        assert after.bypasses == before.bypasses
        assert after.forced_rebuilds == before.forced_rebuilds
        assert after.object_hits - before.object_hits == 1
        assert after.generation_builds - before.generation_builds == 1
        forced = RunConfig(
            cache_config=CacheConfig(enabled=True), save_kernels_dir=str(tmp_path / "diagnostics")
        )
        kernel.compile(config=forced)
        diagnostic = cache_stats()
        assert diagnostic.forced_rebuilds - after.forced_rebuilds == 1
        assert diagnostic.bypasses == after.bypasses
        assert diagnostic.disabled_requests == after.disabled_requests
        # A future hashable specialization component is valid for private JIT,
        # but unsupported by the persistent record encoder.
        from pypto.jit import decorator  # noqa: PLC0415

        make_key = decorator.make_cache_key
        monkeypatch.setattr(
            decorator,
            "make_cache_key",
            lambda **kwargs: make_key(**kwargs)._replace(compile_opts=(object(),)),
        )
        cache_root = tmp_path / "cache"
        config = RunConfig(cache_config=CacheConfig(enabled=True, root=cache_root))
        private = kernel.compile(config=config)
        assert private.program is not None and private._artifact_runtime is None
        unavailable = cache_stats()
        assert unavailable.bypasses - diagnostic.bypasses == 1
        last_bypass_reason = unavailable.last_bypass_reason
        assert last_bypass_reason is not None
        assert "Unsupported specialization identity type: object" in last_bypass_reason
        assert unavailable.disabled_requests == diagnostic.disabled_requests
        assert unavailable.forced_rebuilds == diagnostic.forced_rebuilds
        assert len(builds) == 3 and not cache_root.exists()
        # The fallback compiler is outside the catch boundary and runs once.
        calls = []

        def fail(*args, **kwargs):
            calls.append(None)
            raise TypeError("actual compiler failure")

        monkeypatch.setattr(kernel, "_compile", fail)
        with pytest.raises(TypeError, match="actual compiler failure"):
            kernel.compile(config=config)
        assert len(calls) == 1


def test_private_fallback_parent_is_secure_for_builds_and_restored_runtime(
    tmp_path, automatic_jit_case, monkeypatch
):
    import os  # noqa: PLC0415
    import stat  # noqa: PLC0415

    from pypto.jit import _persistent  # noqa: PLC0415

    kernel, _ = automatic_jit_case
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    monkeypatch.chdir(cache_root)
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    attacker = tmp_path / "attacker"
    attacker.mkdir()
    (temporary / "pypto-jit-private").symlink_to(attacker, target_is_directory=True)
    mkdtemp = _persistent.tempfile.mkdtemp
    parents = []

    def allocate(*, prefix, dir):
        # Redirect only the explicit OS temp parent to the fixture's temp tree.
        if dir == Path("/tmp"):
            directory = mkdtemp(prefix=prefix, dir=temporary)
            parents.append(Path(directory))
            return directory
        return mkdtemp(prefix=prefix, dir=dir)

    monkeypatch.setattr(_persistent.tempfile, "mkdtemp", allocate)
    monkeypatch.setenv("TMPDIR", str(cache_root))
    config = RunConfig(cache_config=CacheConfig(enabled=True, root=cache_root))
    with passes.PassContext([]):
        kernel.compile(config=config)
        kernel._artifact_objects.clear()
        restored = kernel.compile(config=config)
        assert restored.program is None
    assert len(parents) == 1
    parent = parents[0]
    assert parent.stat().st_uid == os.getuid()
    assert stat.S_IMODE(parent.stat().st_mode) == 0o700
    assert list(parent.glob("pypto-build-*"))
    assert not list(attacker.iterdir())
    assert not (cache_root / "build_output").exists()
    # Runtime output is also rooted in the protected parent.
    assert parent in restored._artifact_runtime.run_directory.parents


@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize("failure", ["lock", "publication"])
def test_storage_statistics_use_typed_failure_despite_changed_message(
    tmp_path, automatic_jit_case, monkeypatch, binary, failure
):
    from dataclasses import replace  # noqa: PLC0415

    from pypto.jit import artifact_cache  # noqa: PLC0415

    kernel, _ = automatic_jit_case
    config = RunConfig(cache_config=CacheConfig(enabled=True, root=tmp_path / "cache"))
    with passes.PassContext([]):
        if binary:
            kernel.compile(config=config)
        transact = artifact_cache.ArtifactStore._get_or_build

        def changed_message(self, *args):
            return replace(transact(self, *args), reason="Completely different diagnostic wording")

        def fail(*args):
            raise OSError("injected failure")

        monkeypatch.setattr(artifact_cache.ArtifactStore, "_get_or_build", changed_message)
        monkeypatch.setattr(artifact_cache, "file_lock" if failure == "lock" else "_rename_noreplace", fail)
        before = cache_stats()
        if binary:
            kernel.warmup(config=config)
        else:
            kernel.compile(config=config)
        assert cache_stats().storage_errors - before.storage_errors == 1


@pytest.mark.parametrize("command", ["GROUP ( libdependency.a )", "INPUT ( -ldependency )"])
def test_unresolved_linker_dependency_compiles_privately(tmp_path, automatic_jit_case, monkeypatch, command):
    monkeypatch.setenv("PYPTO_CACHE_IDENTITY", "content")
    from types import SimpleNamespace  # noqa: PLC0415

    from pypto.jit import _persistent, _toolchain  # noqa: PLC0415

    monkeypatch.setattr(_toolchain, "_incore_compile_options", lambda compiler: ())
    kernel, builds = automatic_jit_case
    script = tmp_path / "wrapper.so"
    script.write_text(command)
    monkeypatch.setattr(_persistent, "capture_toolchain", _toolchain.capture_toolchain)
    monkeypatch.setitem(
        sys.modules,
        "pypto.runtime.kernel_compiler",
        SimpleNamespace(KernelCompiler=SimpleNamespace(_sanitizers=None)),
    )
    monkeypatch.setattr(
        _toolchain, "_compiler", lambda *args: SimpleNamespace(project_root=tmp_path, _sanitizers=None)
    )
    monkeypatch.setattr(_toolchain, "find_ptoas_binary", lambda: script)

    def discover(*args):
        _toolchain._linker_script_inputs({script}, None)
        pytest.fail("Unresolved linker inputs must not produce a toolchain identity")

    monkeypatch.setattr(_toolchain, "_discover", discover)
    root = tmp_path / "cache"
    config = RunConfig(cache_config=CacheConfig(enabled=True, root=root))
    before = cache_stats()
    with passes.PassContext([]):
        for contents in (b"!<arch>\nold", b"!<arch>\nnew"):
            (tmp_path / "libdependency.a").write_bytes(contents)
            monkeypatch.setattr(_toolchain, "_identities", {})
            monkeypatch.setattr(_toolchain, "_identity_cache", _toolchain.InstallationIdentityCache())
            private = kernel.compile(config=config)
            assert private.program is not None and private._artifact_runtime is None
            bypass_reason = cache_stats().last_bypass_reason
            assert bypass_reason is not None
            assert "requires search-path resolution" in bypass_reason
    assert len(builds) == 2 and not root.exists()
    assert cache_stats().bypasses - before.bypasses == 2


@pytest.mark.parametrize("kind", list(BuildKind))
def test_promotion_preserves_execution_capabilities(tmp_path, fake_runtime, kind):
    store = ArtifactStore(tmp_path / "cache", private_root=tmp_path / "private")
    generated = store.get_or_build(_key(), _spec(kind), lambda root: _generated(root, kind)).handle
    assert generated is not None
    compiled = restore_artifact(store, generated, tmp_path / "run")
    assert compiled.execution_capabilities == generated.spec.execution_capabilities
    compiled._artifact_runtime.load()
    ready = compiled._artifact_runtime.handle
    assert ready.spec.state is ArtifactState.BINARY_READY
    assert ready.spec.execution_capabilities == generated.spec.execution_capabilities
    restored = restore_artifact(store, ready, tmp_path / "second-run")
    assert restored.execution_capabilities == compiled.execution_capabilities


@pytest.mark.parametrize("direct", [False, True])
def test_runtime_rejects_manifest_metadata_capability_mismatch(tmp_path, fake_runtime, direct):
    store = ArtifactStore(tmp_path / "cache", private_root=tmp_path / "private")
    spec = ArtifactSpec(
        ArtifactState.GENERATED,
        BuildKind.SINGLE_CHIP,
        _spec().required_files,
        ExecutionCapabilities((ArtifactExecutionMode.PROGRAM, ArtifactExecutionMode.KERNEL)),
    )
    handle = store.get_or_build(_key(), spec, lambda root: _generated(root, BuildKind.SINGLE_CHIP)).handle
    assert handle is not None
    with pytest.raises(ValueError, match="capabilities do not match"):
        if direct:
            ArtifactRuntime(store, handle, "a2a3sim", tmp_path / "run").load()
        else:
            restore_artifact(store, handle, tmp_path / "run")


def test_generated_hit_checks_capabilities_of_ready_payload(tmp_path, fake_runtime):
    store, generated = _publish(tmp_path, BuildKind.SINGLE_CHIP)
    first = ArtifactRuntime(store, generated, "a2a3sim", tmp_path / "first-run")
    first.load()
    ready = first.handle
    meta_path = ready.directory / "compiled_meta.json"
    meta = json.loads(meta_path.read_text())
    meta["supported_execution_modes"] = ["kernel"]
    meta_path.write_text(json.dumps(meta))
    # A producer can write a self-consistent inventory with an incompatible
    # consumer contract. Both must be checked when promoting a generated hit.
    marker = _artifact_manifest.make_manifest(ready.directory, ready.key, ready.spec)
    (ready.directory / _artifact_manifest.MANIFEST_NAME).write_bytes(
        _artifact_manifest.encode_manifest(marker)
    )
    with patch("pypto.runtime._artifact_runtime.load_prebuilt") as load:
        with pytest.raises(ValueError, match="capabilities do not match"):
            ArtifactRuntime(store, generated, "a2a3sim", tmp_path / "next-run").load()
    load.assert_not_called()


@pytest.mark.parametrize("platform", ["a2a3", "a5"])
def test_prebuilt_preserves_distinct_alignments_for_identical_text(
    tmp_path, fake_runtime, device_elf, simpler_elf, platform
):
    _chip(tmp_path)
    images = [device_elf(alignment=alignment) for alignment in (64, 256, 64)]
    _prebuilt.write_chip_binaries(
        tmp_path,
        platform,
        {"source": "main.cpp", "function_name": "entry"},
        [({"func_id": i}, image) for i, image in enumerate(images)],
        b"orchestration",
        "test_runtime",
        {},
    )
    loaded = _prebuilt.load_prebuilt(tmp_path, platform, BuildKind.SINGLE_CHIP)
    children = [child["binary"] for _, child in loaded["."][0]["children"]]
    assert all(type(child) is simpler_elf.ExtractedText for child in children)
    assert [child.alignment for child in children] == [64, 256, 64]
    assert children[0] == children[1] == children[2]
    assert children[0] is children[2]
    assert len(list((tmp_path / "prebuilt").glob("kernel_*.bin"))) == 2


def test_shared_binary_keeps_distinct_registrations(tmp_path, fake_runtime):
    kernels = [
        ({"func_id": 0, "name": "step", "signature": [Direction.IN]}, b"same code"),
        ({"func_id": 1, "name": "step", "signature": [Direction.INOUT]}, b"same code"),
    ]
    _prebuilt.write_chip_binaries(
        tmp_path,
        "a2a3sim",
        {"source": "main.cpp", "function_name": "entry"},
        kernels,
        b"orchestration",
        "test_runtime",
        {},
    )
    record = json.loads((tmp_path / _prebuilt.BINARY_MANIFEST).read_text())
    assert record["kernels"][0]["binary"] == record["kernels"][1]["binary"]
    assert len(list((tmp_path / "prebuilt").glob("kernel_*.bin"))) == 1
    loaded = _prebuilt._read_chip(tmp_path, "a2a3sim", None)
    assert [k["func_id"] for k in loaded["kernels"]] == [0, 1]
    assert loaded["kernels"][0]["binary"] is loaded["kernels"][1]["binary"]
    assert loaded["kernels"][0]["signature"] != loaded["kernels"][1]["signature"]
    # Sharing cannot hide inconsistent integrity claims in a later reference.
    record["kernels"][1]["binary"]["sha256"] = "0" * 64
    (tmp_path / _prebuilt.BINARY_MANIFEST).write_text(json.dumps(record))
    with pytest.raises(ValueError, match="digest mismatch"):
        _prebuilt._read_chip(tmp_path, "a2a3sim", None)


@pytest.mark.parametrize("kind", list(BuildKind))
@pytest.mark.parametrize("packaged", [False, True])
def test_shared_binary_promotes_and_restores_with_distinct_signatures(
    tmp_path, fake_runtime, monkeypatch, kind, packaged
):
    store = ArtifactStore(tmp_path / "cache", private_root=tmp_path / "private")
    digest = "a" * 24

    def generated(root):
        _generated(root, kind)
        for chip in _prebuilt.chip_directories(root, kind).values():
            config_path = chip / "kernel_config.py"
            config_path.write_text(
                config_path.read_text()
                + "\nKERNELS[0]['code_name'] = 'kernel'\n"
                + "KERNELS.append(dict(KERNELS[0], func_id=8, signature=[D.INOUT, D.OUT]))\n"
            )
            # Stale hashed outputs can also be inherited from GENERATED.
            _write(chip / f"kernels/kernel_{'b' * 24}.o", "inherited raw output")
        if packaged:
            package_generated_sources(root, kind)

    built = store.get_or_build(_key(), _spec(kind), generated)
    assert built.handle is not None
    compile_ = fake_runtime.runner._compile_and_assemble.side_effect

    def with_hashed_outputs(root, platform, **kwargs):
        compile_(root, platform, **kwargs)
        for extension in ("o", "so"):
            _write(root / f"kernels/kernel_{digest}.{extension}", "raw compiler output")
        _write(root / "extern/input.o", "external input")

    fake_runtime.runner._compile_and_assemble.side_effect = with_hashed_outputs
    runtime = ArtifactRuntime(store, built.handle, "a2a3sim", tmp_path / "run")
    chips = runtime.load()
    assert runtime.handle.spec.state is ArtifactState.BINARY_READY
    assert store.lookup(runtime.handle.key, runtime.handle.spec).status is LookupStatus.HIT
    for chip in _prebuilt.chip_directories(runtime.directory, kind).values():
        assert len(list((chip / "prebuilt").glob("kernel_*.bin"))) == 1
        assert not list((chip / "kernels").glob("kernel_*.o"))
        assert not list((chip / "kernels").glob("kernel_*.so"))
        assert (chip / "extern/input.o").read_text() == "external input"
    for callable_, _, _ in chips.values():
        children = callable_["children"]
        assert [child[0] for child in children] == [7, 8]
        assert children[0][1]["binary"] is children[1][1]["binary"]
        assert children[0][1]["signature"] != children[1][1]["signature"]

    fake_runtime.runner._compile_and_assemble.side_effect = AssertionError("unexpected compilation")
    monkeypatch.setattr(
        "pypto.runtime._artifact_sources.read_kernel_config", Mock(side_effect=AssertionError)
    )
    readonly = ArtifactStore(store.root, readonly=True)
    restored = restore_artifact(readonly, runtime.handle, tmp_path / "readonly")
    assert restored._artifact_runtime.load() == chips
    # Shared files remain protected by the READY inventory even though the
    # pre-compilation spec cannot predict their count or filenames.
    next(runtime.directory.rglob("kernel_0.bin")).unlink()
    assert readonly.lookup(runtime.handle.key, runtime.handle.spec).status is LookupStatus.INVALID


def test_hashed_sidecar_pruning_preserves_configured_and_unrelated_inputs(tmp_path):
    source = tmp_path / "kernel[0].cpp"
    output = tmp_path / f"kernel[0]_{'a' * 24}.o"
    configured = tmp_path / f"kernel[0]_{'b' * 24}.so"
    unrelated = tmp_path / "kernel[0]_notes.o"
    external = tmp_path / "external.cpp"
    external_binary = tmp_path / f"external_{'c' * 24}.o"
    for path in (source, output, configured, unrelated, external, external_binary):
        path.write_bytes(b"input or compiler output")
    config: Any = ModuleType("_pruning_config")
    config.KERNELS = [
        dict(source=str(source), code_name="kernel"),
        dict(source=str(configured), external=True),
        dict(source=str(external), code_name="external", external=True),
    ]
    config.ORCHESTRATION = dict(source=str(tmp_path / "main.cpp"))
    outputs = _prebuilt._build_outputs(config)
    assert output in outputs
    assert not {source, configured, unrelated, external, external_binary}.intersection(outputs)


def test_kernel_artifact_uses_existing_cache_promotion_and_loading(tmp_path, fake_runtime):
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415
    from dataclasses import replace  # noqa: PLC0415

    from pypto.ir.compiled_artifact import CompiledArtifact  # noqa: PLC0415

    capabilities = ExecutionCapabilities((ArtifactExecutionMode.KERNEL,))
    store = ArtifactStore(tmp_path / "cache", private_root=tmp_path / "private")
    key = replace(_key(), contract=ArtifactExecutionMode.KERNEL)
    spec = replace(_spec(), execution_capabilities=capabilities)

    def build(root):
        _generated(root, BuildKind.SINGLE_CHIP)
        path = root / "compiled_meta.json"
        record = json.loads(path.read_text())
        record["supported_execution_modes"] = ["kernel"]
        path.write_text(json.dumps(record))

    handle = store.get_or_build(key, spec, build).handle
    assert handle is not None
    with pytest.raises(ValueError, match="requires 'program'"):
        restore_artifact(store, handle, tmp_path / "invalid-consumer")
    artifact = restore_artifact(store, handle, tmp_path / "run", consumer=ArtifactExecutionMode.KERNEL)
    assert isinstance(artifact, CompiledArtifact)
    assert artifact._chip_callable is None
    source_path = artifact.output_dir
    with ThreadPoolExecutor(max_workers=4) as pool:
        callables = list(pool.map(lambda _: artifact.chip_callable, range(8)))
    assert all(cc is callables[0] for cc in callables)
    assert artifact.output_dir == source_path
    assert artifact._artifact_runtime is not None
    assert artifact._artifact_runtime.handle.spec.state is ArtifactState.BINARY_READY
    ready = artifact._artifact_runtime.handle
    restored = restore_artifact(store, ready, tmp_path / "second-run", consumer=ArtifactExecutionMode.KERNEL)
    assert isinstance(restored, CompiledArtifact)
    restored.load()
    assert restored._chip_callable is not None
    assert restored.execution_capabilities == capabilities


def test_vpto_sources_survive_artifact_relocation(tmp_path, fake_runtime):
    root = tmp_path / "generated"
    _generated(root, BuildKind.SINGLE_CHIP)
    helper = tmp_path / "helper.pto"
    helper.write_text("module {}")
    with (root / "kernel_config.py").open("a") as stream:
        stream.write(f"\nKERNELS[0]['vpto_sources'] = [{str(helper)!r}]\n")
    package_generated_sources(root, BuildKind.SINGLE_CHIP)
    relocated = tmp_path / "relocated"
    shutil.copytree(root, relocated)
    shutil.rmtree(root)
    helper.unlink()
    validate_generated_sources(relocated, BuildKind.SINGLE_CHIP)
    config = read_kernel_config(relocated / "kernel_config.py")
    sources = config.KERNELS[0]["vpto_sources"]
    assert len(sources) == 1
    assert Path(sources[0]).read_text() == "module {}"
    assert Path(sources[0]).is_relative_to(relocated)
    assert json.loads((relocated / "kernel_config.json").read_text())["kernels"][0]["vpto_sources"] == [
        "vpto/0/0/helper.pto"
    ]


@pytest.mark.parametrize("relative", [False, True])
def test_private_output_base_does_not_change_persistent_artifacts(
    tmp_path, automatic_jit_case, fake_runtime, monkeypatch, relative
):
    kernel, builds = automatic_jit_case
    root = tmp_path / "cache"
    run_base = Path("private") if relative else tmp_path / "private"
    monkeypatch.setenv("PYPTO_PROG_BUILD_DIR", str(run_base))
    resolutions = []
    resolve = Path.resolve

    def track_resolution(path, *args, **kwargs):
        if path in (run_base, tmp_path / "private", tmp_path / "other"):
            resolutions.append(path)
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", track_resolution)
    config = RunConfig(
        backend_type=BackendType.Ascend910,
        execution_mode=ExecutionMode.SIM,
        cache_config=CacheConfig(enabled=True, root=root),
    )
    with passes.PassContext([]):
        fresh = kernel.warmup(config=config)
        assert fresh._artifact_runtime.run_directory.parent == tmp_path / "private"
        assert fresh.output_dir.is_relative_to(root)
        assert len(builds) == 1
        monkeypatch.setenv("PYPTO_PROG_BUILD_DIR", str(tmp_path / "other"))
        assert kernel.warmup(config=config) is fresh
        assert fresh._artifact_runtime.run_directory.parent == tmp_path / "private"
        files_before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
        kernel._artifact_objects.clear()
        fake_runtime.runner._compile_and_assemble.side_effect = AssertionError("unexpected rebuild")
        before = cache_stats()
        restored = kernel.warmup(config=config)
        after = cache_stats()
    assert restored._artifact_runtime.run_directory.parent == tmp_path / "other"
    # A fresh object retains its GENERATED source directory after promotion;
    # restoration binds READY directly. Both must consume the same binary tree.
    assert restored._artifact_runtime.handle.directory == fresh._artifact_runtime.handle.directory
    assert len(builds) == 1
    assert after.ready_hits - before.ready_hits == 1
    assert after.forced_rebuilds == before.forced_rebuilds
    assert after.generation_builds == before.generation_builds
    assert after.binary_builds == before.binary_builds
    assert files_before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert not list((tmp_path / "other").rglob("*.so"))
    # One traversal per new object, with none on an in-memory hit.
    assert len(resolutions) == 2


@pytest.mark.parametrize("placement", ["direct", "parent", "cache_symlink", "output_symlink"])
def test_private_output_base_inside_cache_keeps_runtime_outside(
    tmp_path, automatic_jit_case, fake_runtime, monkeypatch, placement
):
    kernel, builds = automatic_jit_case
    root = tmp_path / "cache"
    root.mkdir()
    cache_location = root
    selected = root / "runs"
    if placement == "parent":
        selected = root / "nested" / ".." / "runs"
    elif placement == "cache_symlink":
        cache_location = tmp_path / "cache-alias"
        cache_location.symlink_to(root, target_is_directory=True)
        selected = cache_location / "runs"
    elif placement == "output_symlink":
        selected = tmp_path / "run-alias"
        selected.symlink_to(root / "runs", target_is_directory=True)
    monkeypatch.setenv("PYPTO_PROG_BUILD_DIR", str(selected))
    config = RunConfig(
        backend_type=BackendType.Ascend910,
        execution_mode=ExecutionMode.SIM,
        cache_config=CacheConfig(enabled=True, root=cache_location),
    )
    readonly = RunConfig(
        backend_type=BackendType.Ascend910,
        execution_mode=ExecutionMode.SIM,
        cache_config=CacheConfig(enabled=True, readonly=True, root=cache_location),
    )
    with passes.PassContext([]):
        compiled = kernel.warmup(config=config)
        assert kernel.warmup(config=config) is compiled
        files_before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
        kernel._artifact_objects.clear()
        fake_runtime.runner._compile_and_assemble.side_effect = AssertionError("unexpected rebuild")
        before = cache_stats()
        restored = kernel.warmup(config=readonly)
        after = cache_stats()
    assert not compiled._artifact_runtime.run_directory.is_relative_to(root)
    assert not restored._artifact_runtime.run_directory.is_relative_to(root)
    assert restored._artifact_runtime.handle.directory == compiled._artifact_runtime.handle.directory
    assert after.ready_hits - before.ready_hits == 1
    assert len(builds) == 1
    assert files_before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert not (root / "runs").exists()


def test_ccu_sources_and_binary_package_preserve_order(tmp_path, fake_runtime, device_elf, simpler_elf):
    _chip(tmp_path)
    modules = [{"ccu_id": i, "source": f"ccu/module_{i}.cpp"} for i in range(2)]
    for module in modules:
        _write(tmp_path / module["source"], "// native module")
    with (tmp_path / "kernel_config.py").open("a") as stream:
        stream.write(f"\nCCU_MODULES = {modules!r}\n")
        stream.write("CCU_DOMAIN_ABI_VERSION = 2\nCCU_RUNTIME_SUPPORTED = False\n")
        stream.write("CCU_BUILD_IDENTITY = {'pypto_ccu_module_abi': 1}\n")
    package_generated_sources(tmp_path, BuildKind.SINGLE_CHIP)
    validate_generated_sources(tmp_path, BuildKind.SINGLE_CHIP)
    config = read_kernel_config(tmp_path / "kernel_config.py")
    assert config.CCU_MODULES == modules
    assert config.CCU_DOMAIN_ABI_VERSION == 2
    assert config.CCU_RUNTIME_SUPPORTED is False
    assert config.CCU_BUILD_IDENTITY == {"pypto_ccu_module_abi": 1}
    _prebuilt.write_chip_binaries(
        tmp_path,
        "a5",
        config.ORCHESTRATION,
        [(kernel, device_elf()) for kernel in config.KERNELS],
        b"orchestration",
        "test_runtime",
        config.RUNTIME_CONFIG,
        ccu_modules=[b"first native ELF", b"second native ELF"],
    )
    loaded = _prebuilt.load_prebuilt(tmp_path, "a5", BuildKind.SINGLE_CHIP)
    assert loaded["."][0]["ccu_modules"] == [b"first native ELF", b"second native ELF"]
    (tmp_path / "prebuilt/ccu_0.so").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="size mismatch"):
        _prebuilt.load_prebuilt(tmp_path, "a5", BuildKind.SINGLE_CHIP)


@pytest.mark.parametrize("platform", ["a2a3sim", "a5sim"])
def test_exported_hbg_chips_preserve_original_callables(tmp_path, fake_runtime, platform):
    """External callers can register either a HOST dependency or a named CHIP directly."""
    _generated(
        tmp_path,
        BuildKind.DISTRIBUTED,
        platform=platform,
        distributed_config=DistributedConfig(device_ids=[0, 1], runtime="host_build_graph"),
    )

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.Orchestration)
        def right(self, x: pl.Tensor[[4], pl.FP32], count: pl.Scalar[pl.INDEX]):
            pass

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def entry(self, x: pl.Tensor[[4], pl.FP32], count: pl.Scalar[pl.INDEX]):
            _tid = pl.submit(self.right, x, count, worker=0)
            self.right(x, count, worker=0)

    source = codegen.DistributedCodegen().generate(Program)
    assert "pypto.runtime" not in source
    fake_runtime.interface.CommBufferSpec = Mock()
    fake_runtime.interface.DataType = Mock()
    fake_runtime.interface.TensorArgType = Mock()
    # Building the submission only requires writes to TaskArgs. Bucket selection
    # must not inspect the tensor layout, aliases or packed scalar arguments.
    args = Mock(spec=["add_tensor", "add_scalar"])
    fake_runtime.interface.TaskArgs = Mock(return_value=args)
    _write(tmp_path / "orchestration/host_orch.py", source)
    dynamic = Mock()
    fixed = Mock()
    chips = {
        "left": (dynamic, "host_build_graph", {"host_tensor_indices": [0]}),
        "right": (fixed, "host_build_graph", {}),
    }
    fake_runtime.runner._compile_and_assemble.side_effect = (
        lambda root, platform, *, spmd_variants=None: chips[root.name]
    )
    compiled = DistributedCompiledProgram.from_dir(tmp_path)
    exported = compiled.get_simpler_callable()
    assert exported.chip_callables["left"] is dynamic
    assert exported.chip_callables["right"] is fixed
    assert compiled.get_simpler_callable("left").callable is dynamic
    assert compiled.get_simpler_callable("right").callable is fixed
    dynamic._with_calendar_pgo_disabled.assert_not_called()
    fixed._with_calendar_pgo_disabled.assert_not_called()

    tensors = {"x": object(), "count": 1}
    run = exported.bind(
        tensors=tensors, callables={"left": Mock(), "right": Mock()}, sub_ids={}, keepalive=[], world_size=2
    )
    orch = MagicMock()
    config = SimpleNamespace(output_prefix="")
    for count in (1, 0, 2):
        tensors["count"] = count
        run(orch, None, config)
    assert orch.submit_next_level.call_count == 6
    assert all(call.args[2] is config for call in orch.submit_next_level.call_args_list)
    assert not hasattr(config, "outer_calendar_hash")
    assert "outer_calendar_hash" not in source


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
