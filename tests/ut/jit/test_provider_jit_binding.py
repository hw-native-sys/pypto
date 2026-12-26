# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Provider preparation through ordinary JIT, including all native topologies."""

import gc
import hashlib
import inspect
import re
import sys
import weakref
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pypto.language as pl
import pytest
from pypto import CacheConfig, backend, cache_stats, passes
from pypto._identity import ToolchainIdentity
from pypto.backend import _a5_device_callable, pto_backend
from pypto.backend.cannbotdsl_jit import CANNBotDSLBinding
from pypto.backend.external_bridge import RuntimeTarget
from pypto.backend.pypto_pro_jit import PyPTOProBinding
from pypto.backend.tmr_bridge import TMRBridge, _file, publish
from pypto.jit._source import capture_namespaces
from pypto.jit.external.compatibility import request_from_context
from pypto.jit.external.contracts import (
    ABIParameter,
    ABIValue,
    Access,
    CompileTarget,
    Completion,
    Core,
    Coverage,
    ExecutionRequirements,
    KernelContract,
    NativeABI,
    PreparationIdentity,
    PreparedKernel,
    SourceArtifact,
    SourceFile,
    TensorEffect,
    TensorSpec,
    WritebackBinding,
)
from pypto.jit.external.discovery import JITDeclaration, JITProvider, discover_jit
from pypto.jit.external.identity import prepared_digest
from pypto.jit.external.protocols import ContentIdentifiedJITBinding
from pypto.jit.external.providers.cannbotdsl import CANNBotDSLProvider
from pypto.jit.external.providers.pypto_pro import PyPTOProProvider
from pypto.jit.external.validation import ContractError
from pypto.jit.specializer import DynDim, TensorMeta, build_specialize_context
from pypto.pypto_core import ir
from pypto.runtime import ExecutionMode, RunConfig, _prebuilt
from pypto.runtime._artifact_sources import read_kernel_config

from . import test_cannbotdsl_provider as cb_tests
from .test_pypto_pro_provider import mock_pro_kernel

export_compiler = cb_tests.compiler


class _Binding:
    def __init__(self, core, *, require_completion=True):
        self.core = core
        self.require_completion = require_completion
        self.requests = []

    def prepare(self, context, platform, runtime, output_dir):
        ctx = context
        assert platform == "a5"
        if runtime == passes.RuntimeKind.HOST_BUILD_GRAPH:
            ctx.external_runtime = "host_build_graph"
        else:
            assert runtime == passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER
        request = request_from_context(ctx, CompileTarget("a5", "ccec", "test"))
        self.requests.append(request)
        path = Path(output_dir) / "callback.cpp"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"// export {len(self.requests)}\n")
        ctx.external_core_type = self.core
        ctx.external_aic_source = str(path) if self.core != "aiv" else None
        ctx.external_aiv_source = str(path) if self.core != "aic" else None
        ctx.external_dual_aiv_dispatch = self.core == "mixed"
        ctx.external_binary_policy = "a5-text-only" if self.require_completion else "ordinary"
        ctx.external_preflight_symbol = "test_native_preflight"
        ctx.external_preflight_source = "inline void test_native_preflight(const CoreTaskArgs&) {}"
        ctx.external_contract = KernelContract(
            request.parameters,
            (TensorEffect(0, Access.READ), TensorEffect(1, Access.WRITE, Coverage.FULL)),
            writebacks=(WritebackBinding(1),),
        )


class _Native:
    __hash__ = None

    def __init__(self, binding):
        self.binding = binding
        self.configured = False

    def __call__(self, x, out):
        raise AssertionError("discovery must not execute the native kernel")

    def __eq__(self, other):
        raise AssertionError("discovery must compare kernel identity")


@pytest.fixture
def native_api(monkeypatch):
    """Exercise the real adapter against the optional package's public protocol."""
    cb = ModuleType("cannbotdsl")
    cb.inspect_kernel = lambda kernel: (  # type: ignore[attr-defined]
        SimpleNamespace(signature=inspect.signature(kernel.__call__), configured=kernel.configured)
        if isinstance(kernel, _Native)
        else None
    )
    monkeypatch.setitem(sys.modules, "cannbotdsl", cb)
    monkeypatch.setattr(CANNBotDSLBinding, "prepare", lambda self, *args: self.kernel.binding.prepare(*args))


def _automatic_entry(native):
    alias = native

    @pl.jit
    def entry(
        x: pl.Tensor[[32], pl.FP32], tmp: pl.Tensor[[32], pl.FP32], out: pl.Out[pl.Tensor[[32], pl.FP32]]
    ):
        native(x, tmp)
        alias(tmp, out=out)
        return out

    return entry


@pytest.mark.parametrize("core", ["aic", "aiv", "mixed"])
def test_binding_prepares_owned_variants_without_jit_cache(monkeypatch, native_api, core):
    backend.reset_for_testing()
    monkeypatch.setattr("pypto.jit.decorator._ptoas_available", lambda: False)
    binding = _Binding(core)
    entry = _automatic_entry(_Native(binding))
    config = RunConfig(backend_type=backend.BackendType.Ascend950, execution_mode=ExecutionMode.ONBOARD)
    first = entry.compile(config=config)
    second = entry.compile(config=config)
    assert first is not second
    assert len(binding.requests) == 2
    assert not entry._cache
    with pytest.raises(ValueError, match="requires tensormap_and_ringbuffer"):
        pto_backend._validate_external_bridge_runtime(first.program, passes.RuntimeKind.HOST_BUILD_GRAPH)
    with pytest.raises(RuntimeError, match="cannot request recompilation"):
        entry._resolve_compiled((), {"config": config}, allow_signature_mode=True, _lookup_only=True)
    # A second preparation cannot replace the first program's owned export.
    first_sources = [f for f in first.program.functions.values() if "external_source" in f.attrs]
    assert len(first_sources) == (2 if core == "mixed" else 1)
    for function in first_sources:
        assert function.attrs["external_binary_policy"] == "a5-text-only"
        assert Path(function.attrs["external_source"]).read_text() == "// export 1\n"
    output = Path(first.output_dir)
    config_source = (output / "kernel_config.py").read_text()
    assert config_source.count("a5-text-only") == len(first_sources)
    orchestration = "\n".join(path.read_text() for path in output.rglob("*.cpp"))
    assert orchestration.count(".set_allow_early_resolve(false)") >= 2
    if core == "mixed":
        assert "MixedKernels" in orchestration


@pytest.mark.parametrize("core", ["aic", "aiv", "mixed"])
def test_hbg_graph_checks_actual_native_arguments_before_every_submit(
    tmp_path, monkeypatch, native_api, core
):
    backend.reset_for_testing()
    monkeypatch.setattr("pypto.jit.decorator._ptoas_available", lambda: False)
    native = _Native(_Binding(core))

    @pl.jit.graph
    def stage(x: pl.Tensor, out: pl.InOut[pl.Tensor]):
        native(x, out)
        return out

    @pl.jit
    def entry(x: pl.Tensor[[32], pl.FP32], out: pl.InOut[pl.Tensor[[32], pl.FP32]]):
        for i in pl.range(2):
            out = stage(x, out)
        return out

    config = RunConfig(
        backend_type=backend.BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        save_kernels=True,
        save_kernels_dir=str(tmp_path),
    )
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        compiled = entry.compile(config=config)
    with pytest.raises(ValueError, match="requires host_build_graph"):
        pto_backend._validate_external_bridge_runtime(
            compiled.program, passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER
        )
    (orchestration,) = Path(compiled.output_dir).rglob("orchestration/*.cpp")
    source = orchestration.read_text()
    check = source.index(".check_bindings(")
    assert check < source.index("rt_submit_graph(", check)
    assert source.count("test_native_preflight(bindings);") == 1
    assert "bindings.add_input(args.tensor(" in source
    assert "host_build_graph" in (Path(compiled.output_dir) / "kernel_config.py").read_text()


def test_hbg_graph_validates_hoisted_view_at_each_call(tmp_path, native_api, monkeypatch):
    backend.reset_for_testing()
    monkeypatch.setattr("pypto.jit.decorator._ptoas_available", lambda: False)
    native = _Native(_Binding("aiv"))

    @pl.jit.graph
    def stage(x: pl.Tensor, out: pl.InOut[pl.Tensor], offset: pl.Scalar[pl.INDEX]):
        view = pl.tensor.slice(x, [64], [offset])
        native(view, out)
        return out

    @pl.jit
    def entry(
        x: pl.Tensor[[128], pl.BF16], out: pl.InOut[pl.Tensor[[64], pl.BF16]], step: pl.Scalar[pl.INDEX]
    ):
        for i in pl.range(2):
            offset = i * step
            out = stage(x, out, offset)
        return out

    config = RunConfig(
        backend_type=backend.BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        save_kernels=True,
        save_kernels_dir=str(tmp_path),
    )
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        compiled = entry.compile(config=config)
    (path,) = Path(compiled.output_dir).rglob("orchestration/*.cpp")
    source = path.read_text()
    check = source.index(".check_bindings(")
    assert source.index(".view(") < check < source.index("rt_submit_graph(", check)


@pytest.mark.parametrize("core", ["aiv", "mixed"])
def test_hbg_graph_supports_producer_consumer_chain_with_hoisted_create(
    tmp_path, native_api, monkeypatch, core
):
    backend.reset_for_testing()
    monkeypatch.setattr("pypto.jit.decorator._ptoas_available", lambda: False)
    native = _Native(_Binding(core))

    @pl.jit.incore
    def add_one(x: pl.Tensor, out: pl.Out[pl.Tensor]):
        return pl.store(pl.tile.adds(pl.load(x, [0, 0], [16, 16]), 1.0), [0, 0], out)

    @pl.jit.graph
    def stage(x: pl.Tensor, out: pl.InOut[pl.Tensor]):
        tmp = pl.create_tensor([16, 16], dtype=pl.FP32)
        tmp = add_one(x, tmp)
        native(tmp, out)
        out = add_one(out, out)
        return out

    @pl.jit
    def entry(x: pl.Tensor[[16, 16], pl.FP32], out: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]):
        return stage(x, out)

    config = RunConfig(
        backend_type=backend.BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        save_kernels=True,
        save_kernels_dir=str(tmp_path),
    )
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        compiled = entry.compile(config=config)
    (path,) = Path(compiled.output_dir).rglob("orchestration/*.cpp")
    source = path.read_text()
    check = source.index(".check_bindings(")
    assert check < source.index("rt_submit_graph(", check)
    assert source.count("test_native_preflight(bindings);") == 1
    pto_backend._validate_external_bridge_runtime(compiled.program, passes.RuntimeKind.HOST_BUILD_GRAPH)
    with pytest.raises(ValueError, match="requires host_build_graph"):
        pto_backend._validate_external_bridge_runtime(
            compiled.program, passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER
        )


@pytest.mark.parametrize(
    "case,match",
    [
        ("loop", "Move the conditional or loop around the native call"),
        ("core_num", "CANNBotDSL Graph calls require one static block"),
        ("sync_start", "CANNBotDSL Graph calls require one static block"),
        ("reshape", "Cannot validate native tensor"),
    ],
)
def test_hbg_graph_rejects_uncheckable_native_patterns(tmp_path, native_api, monkeypatch, case, match):
    backend.reset_for_testing()
    monkeypatch.setattr("pypto.jit.decorator._ptoas_available", lambda: False)
    native = _Native(_Binding("aiv"))

    if case == "loop":

        @pl.jit.graph
        def stage(x: pl.Tensor, out: pl.InOut[pl.Tensor]):
            for _ in pl.range(2):
                native(x, out)
            return out

        @pl.jit
        def entry(x: pl.Tensor[[32], pl.FP32], out: pl.InOut[pl.Tensor[[32], pl.FP32]]):
            return stage(x, out)

    elif case == "core_num":

        @pl.jit.graph
        def stage(x: pl.Tensor, out: pl.InOut[pl.Tensor]):
            pl.spmd_submit(native, x, out, core_num=2)
            return out

        @pl.jit
        def entry(x: pl.Tensor[[32], pl.FP32], out: pl.InOut[pl.Tensor[[32], pl.FP32]]):
            return stage(x, out)

    elif case == "sync_start":

        @pl.jit.graph
        def stage(x: pl.Tensor, out: pl.InOut[pl.Tensor]):
            pl.spmd_submit(native, x, out, core_num=1, sync_start=True)
            return out

        @pl.jit
        def entry(x: pl.Tensor[[32], pl.FP32], out: pl.InOut[pl.Tensor[[32], pl.FP32]]):
            return stage(x, out)

    else:

        @pl.jit.graph
        def stage(x: pl.Tensor, out: pl.InOut[pl.Tensor]):
            flat = pl.reshape(x, [256])
            native(flat, out)
            return out

        @pl.jit
        def entry(x: pl.Tensor[[16, 16], pl.FP32], out: pl.InOut[pl.Tensor[[256], pl.FP32]]):
            return stage(x, out)

    config = RunConfig(
        backend_type=backend.BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        save_kernels=True,
        save_kernels_dir=str(tmp_path),
    )
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        with pytest.raises(RuntimeError, match=match):
            entry.compile(config=config)


@pytest.mark.parametrize("core", ["aic", "aiv", "mixed"])
@pytest.mark.parametrize("core_num,sync_start", [(2, False), (1, True)])
def test_binding_preflight_observes_explicit_launch(monkeypatch, native_api, core, core_num, sync_start):
    backend.reset_for_testing()
    monkeypatch.setattr("pypto.jit.decorator._ptoas_available", lambda: False)

    native = _Native(_Binding(core))

    @pl.jit
    def entry(x: pl.Tensor[[32], pl.FP32], out: pl.Out[pl.Tensor[[32], pl.FP32]]):
        pl.spmd_submit(native, x, out, core_num=core_num, sync_start=sync_start)
        return out

    config = RunConfig(backend_type=backend.BackendType.Ascend950, execution_mode=ExecutionMode.ONBOARD)
    compiled = entry.compile(config=config)
    source = "\n".join(path.read_text() for path in Path(compiled.output_dir).rglob("*.cpp"))
    # Native launch validation must see the explicit settings, not the default
    # one-block launch. These requests violate the real binding's contract.
    checker = source.index("test_native_preflight(params_t0);")
    assert source.index(f".launch_spec.set_block_num({core_num})") < checker
    if sync_start:
        assert source.index(".launch_spec.set_require_sync_start(true)") < checker
    assert checker < source.index("rt_submit_")


@pytest.mark.parametrize("core", ["aic", "aiv", "mixed"])
@pytest.mark.parametrize("producer_style", ["submit", "at"])
@pytest.mark.parametrize("require_completion", [False, True])
def test_binding_completion_overrides_explicit_hints(
    monkeypatch, native_api, core, producer_style, require_completion
):
    backend.reset_for_testing()
    monkeypatch.setattr("pypto.jit.decorator._ptoas_available", lambda: False)

    native = _Native(_Binding(core, require_completion=require_completion))

    @pl.jit.incore
    def producer(x: pl.Tensor, out: pl.Out[pl.Tensor]):
        return pl.store(pl.add(pl.load(x, [0, 0], [16, 16]), 1.0), [0, 0], out)

    @pl.jit
    def entry(x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        tmp = pl.create_tensor([16, 16], dtype=pl.FP32)
        if producer_style == "submit":
            tmp, done = pl.submit(producer, x, tmp, allow_early_resolve=True)
        else:
            with pl.at(level=pl.Level.CORE_GROUP, allow_early_resolve=True):
                tmp = pl.store(pl.add(pl.load(x, [0, 0], [16, 16]), 1.0), [0, 0], tmp)
        pl.submit(native, tmp, out, allow_early_resolve=True)
        return out

    config = RunConfig(backend_type=backend.BackendType.Ascend950, execution_mode=ExecutionMode.ONBOARD)
    compiled = entry.compile(config=config)
    source = "\n".join(path.read_text() for path in Path(compiled.output_dir).rglob("*.cpp"))
    # Both the ordinary producer and native task opt in. Policy-bearing programs
    # must keep both tasks completion-based; ordinary programs retain the hints.
    assert source.count(".set_allow_early_resolve(true)") == (0 if require_completion else 2)
    assert source.count(".set_allow_early_resolve(false)") == (2 if require_completion else 0)


def _compile_fixture_binaries(directory, platform, *, save_prebuilt):
    """Replace hardware compilation only. Promotion writes and validates real manifests."""
    assert save_prebuilt
    config = read_kernel_config(directory / "kernel_config.py")
    _prebuilt.write_chip_binaries(
        directory,
        platform,
        config.ORCHESTRATION,
        [(kernel, b"device") for kernel in config.KERNELS],
        b"host",
        config.RUNTIME_CONFIG["runtime"],
        config.RUNTIME_CONFIG,
    )


@pytest.fixture
def cache_target(tmp_path, monkeypatch):
    # Generated kernel_config.py only needs the runtime's argument-direction enum.
    interface = ModuleType("simpler.task_interface")
    setattr(interface, "ArgDirection", Enum("ArgDirection", "IN OUT INOUT SCALAR"))
    monkeypatch.setitem(sys.modules, "simpler.task_interface", interface)
    monkeypatch.setattr(
        "pypto.jit._persistent.capture_toolchain",
        lambda *_: ToolchainIdentity("1" * 64, "1" * 64, "1" * 64, "1" * 64, "1" * 64),
    )
    monkeypatch.setattr("pypto.jit.decorator._ptoas_available", lambda: False)
    backend.reset_for_testing()

    return tmp_path / "cache"


def test_live_jit_restores_generated_export(cache_target, monkeypatch):
    for name in (
        "CANNBOTDSL_EXPORT_CACHE_DISABLE",
        "CANNBOTDSL_CACHE_MEM_DISABLE",
        "CANNBOTDSL_EXPORT_CACHE_MAX_ENTRIES",
        "CANNBOTDSL_EXPORT_CACHE_MAX_BYTES",
    ):
        monkeypatch.delenv(name, raising=False)
    cb = pytest.importorskip("cannbotdsl")
    if not callable(getattr(cb, "device_export_cache_info", None)):
        pytest.skip("requires cannbot-dsl 0.8.5 export statistics")

    @cb.kernel
    def increment(x, out):
        for i in cb.range(x.shape[0]):
            out[i] = x[i] + 1.0

    @pl.jit
    def entry(x: pl.Tensor[[64], pl.FP32], out: pl.InOut[pl.Tensor[[64], pl.FP32]]):
        increment(x, out)
        return out

    config = RunConfig(
        backend_type=backend.BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        cache_config=CacheConfig(True, cache_target),
    )
    entry.compile(config=config)
    before = cache_stats()
    entry._artifact_objects.clear()
    restored = entry.compile(config=config)
    assert restored.program is None
    assert cache_stats().generated_hits == before.generated_hits + 1
    assert cache_stats().preparation_hits == before.preparation_hits + 1
    assert cache_stats().generation_builds == before.generation_builds


class _PointerBinding(ContentIdentifiedJITBinding):
    """A small independent DSL that exports a strided FP32 row via c_pointer v1."""

    increment = 1

    def prepare(self, context, platform, runtime, output_dir):
        self.attach_task(context, self.prepare_task(context, platform, runtime), output_dir)

    def prepare_task(self, context, platform, runtime):
        assert runtime == passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER
        request = request_from_context(context, CompileTarget(platform, "ccec", "test"))
        x, out = (p.type for p in request.parameters)
        assert isinstance(x, TensorSpec) and x == out and x.dtype == pl.FP32 and x.shape[0] == 1
        source = f"""inline __aicore__ void increment(
    const __gm__ float* x, uint64_t xo, uint32_t xr, uint32_t xs,
    __gm__ float* out, uint64_t yo, uint32_t yr, uint32_t ys) {{
    for (int i = 0; i < {x.shape[1]}; ++i) out[yo + i * ys] = x[xo + i * xs] + {self.increment}.0f;
}}
""".encode()
        digest = hashlib.sha256(source).hexdigest()
        header = SourceFile("increment.hpp", digest, source)
        abi = tuple(
            arg
            for i in (0, 1)
            for arg in (
                ABIParameter(i, ABIValue.DATA_POINTER, 8, 8),
                ABIParameter(i, ABIValue.OFFSET, 8, 8),
                ABIParameter(i, ABIValue.STRIDE, 4, 4, axis=0),
                ABIParameter(i, ABIValue.STRIDE, 4, 4, axis=1),
            )
        )
        prepared = PreparedKernel(
            request,
            KernelContract(
                request.parameters,
                (TensorEffect(0, Access.READ), TensorEffect(1, Access.WRITE, Coverage.UNKNOWN)),
                writebacks=(WritebackBinding(1),),
            ),
            SourceArtifact((header,), header.path, "increment"),
            NativeABI("c_pointer", 1, abi),
            ExecutionRequirements((Core.AIV,), 1, Completion.ENTRY_RETURN),
            PreparationIdentity("row", "1", "1", digest, True),
        )
        target = RuntimeTarget(
            "tmr",
            "1",
            request.target,
            frozenset({("c_pointer", 1)}),
            frozenset(
                {
                    "core:aiv",
                    "aiv_lanes:1",
                    "completion:entry_return_visible",
                    "tensor_writeback",
                    "partial_write",
                }
            ),
        )
        return TMRBridge().lower(prepared, target)

    def task_identity(self, task):
        return (
            prepared_digest(task.prepared),
            task.bridge_version,
            task.target.runtime,
            task.target.version,
            task.binary_policy,
        )

    def attach_task(self, context, task, output_dir):
        publish(task, output_dir).configure_context(context)


class _PointerProvider(JITProvider):
    def discover(self, kernel):
        if isinstance(kernel, _Native):
            return JITDeclaration(inspect.signature(kernel.__call__), kernel.binding)
        return None


@pytest.fixture(params=["c_pointer", "cannbotdsl", "pypto_pro"])
def discovered_kernel(request, monkeypatch):
    """Return a live kernel and a way to change its export without rebinding it."""
    backend.reset_for_testing()
    monkeypatch.setattr("pypto.jit.decorator._ptoas_available", lambda: False)
    if request.param == "pypto_pro":
        return mock_pro_kernel(monkeypatch)
    if request.param == "c_pointer":
        monkeypatch.setattr("pypto.jit.external.discovery._providers", lambda: (_PointerProvider(),))
        binding = _PointerBinding()
        return _Native(binding), lambda: setattr(binding, "increment", 2)

    cb = pytest.importorskip("cannbotdsl")
    if not callable(getattr(cb, "export_device", None)):
        pytest.skip("installed CANNBotDSL lacks public device export")
    increment = 1.0

    @cb.kernel
    def add_row(x, out):
        for i in cb.range(x.shape[1]):
            out[0, i] = x[0, i] + increment

    def change_export():
        nonlocal increment
        increment = 2.0

    return add_row, change_export


def _compile_tmr(entry, cache_config=None):
    config = RunConfig(
        backend_type=backend.BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        cache_config=cache_config or CacheConfig(False),
    )
    with passes.PassContext([], runtime=passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER):
        return entry.compile(config=config)


def _external_declarations(compiled):
    return [f for f in compiled.program.functions.values() if "external_source" in f.attrs]


def _orchestration(compiled):
    (source,) = Path(compiled.output_dir).glob("orchestration/*.cpp")
    return source.read_text()


def test_provider_hidden_writeback_chain(discovered_kernel):
    native, _ = discovered_kernel

    @pl.jit.incore
    def producer(x: pl.Tensor, out: pl.Out[pl.Tensor]):
        return pl.store(pl.tile.adds(pl.load(x, [0, 0], [1, 64]), 1.0), [0, 0], out)

    @pl.jit.incore
    def consumer(x: pl.Tensor, out: pl.Out[pl.Tensor]):
        return pl.store(pl.tile.muls(pl.load(x, [0, 0], [1, 64]), 2.0), [0, 0], out)

    @pl.jit
    def entry(x: pl.Tensor[[1, 64], pl.FP32], out: pl.Out[pl.Tensor[[1, 64], pl.FP32]]):
        tmp = pl.create_tensor([1, 64], dtype=pl.FP32)
        tmp = producer(x, tmp)
        state = pl.create_tensor([1, 64], dtype=pl.FP32)
        native(tmp, state)
        out = consumer(state, out)
        return out

    compiled = _compile_tmr(entry)
    (external,) = _external_declarations(compiled)
    assert ir.returned_param_indices(external, compiled.program) == [1]
    assert external.param_directions[1] == ir.ParamDirection.InOut
    source = _orchestration(compiled)
    assert re.findall(r"// Task \d+: (\w+)", source) == ["producer", external.name, "consumer"]
    # The two storage dependencies must survive the void call and lowering.
    (produced,) = re.findall(r"params_t0\.add_output\((\w+)\);", source)
    (written,) = re.findall(r"params_t1\.add_inout\((\w+)\);", source)
    assert produced != written
    assert f"params_t1.add_input({produced});" in source
    (updated,) = re.findall(rf"Tensor (\w+) = {written};", source)
    assert f"params_t2.add_input({updated});" in source
    assert source.count("rt_submit_aiv_task(") == 3


def test_provider_call_site_specializations(discovered_kernel):
    native, _ = discovered_kernel

    @pl.jit
    def entry(
        x: pl.Tensor[[1, 64], pl.FP32],
        y: pl.Tensor[[1, 128], pl.FP32],
        small: pl.InOut[pl.Tensor[[1, 64], pl.FP32]],
        large: pl.InOut[pl.Tensor[[1, 128], pl.FP32]],
    ):
        native(x, small)
        native(y, large)
        native(x, small)
        return small, large

    compiled = _compile_tmr(entry)
    first, second = _external_declarations(compiled)
    assert first.attrs["external_source"] != second.attrs["external_source"]
    assert first.attrs["external_preflight_symbol"] != second.attrs["external_preflight_symbol"]
    calls = re.findall(r"// Task \d+: (\w+)", _orchestration(compiled))
    assert set(calls) == {first.name, second.name}
    assert len(calls) == 3 and calls[0] == calls[2] != calls[1]


def test_provider_coexists_with_cpp_extern(tmp_path, discovered_kernel):
    native, _ = discovered_kernel
    source = tmp_path / "legacy.cpp"
    source.write_text('extern "C" void kernel_entry(__gm__ int64_t* args) {}\n')

    @pl.jit.extern(core_type="aiv", source=str(source))
    def legacy(x: pl.Tensor, out: pl.Out[pl.Tensor]) -> pl.Tensor: ...

    @pl.jit
    def entry(x: pl.Tensor[[1, 64], pl.FP32], out: pl.InOut[pl.Tensor[[1, 64], pl.FP32]]):
        tmp = pl.create_tensor([1, 64], dtype=pl.FP32)
        tmp = legacy(x, tmp)
        native(tmp, out)
        return out

    compiled = _compile_tmr(entry)
    declarations = {f.name: f.attrs for f in _external_declarations(compiled)}
    assert declarations.pop("legacy")["external_source"] == str(source)
    ((name, attrs),) = declarations.items()
    assert attrs["external_preflight_symbol"] and Path(attrs["external_source"]).is_file()
    assert re.findall(r"// Task \d+: (\w+)", _orchestration(compiled)) == ["legacy", name]


def test_provider_generated_reuse_and_invalidation(discovered_kernel, cache_target, monkeypatch):
    native, change_export = discovered_kernel
    # Supply the pinned runtime headers even when the CPU fixture has no device compiler.
    runtime = Path(__file__).resolve().parents[3] / "runtime"
    monkeypatch.setattr(
        "pypto.runtime._artifact_sources.implicit_extern_include_dirs",
        lambda *args, **kwargs: ((runtime / "src/common", runtime),),
    )

    @pl.jit
    def entry(x: pl.Tensor[[1, 64], pl.FP32], out: pl.InOut[pl.Tensor[[1, 64], pl.FP32]]):
        native(x, out)
        return out

    config = CacheConfig(True, cache_target)
    before = cache_stats()
    cold = _compile_tmr(entry, config)
    (external,) = _external_declarations(cold)
    symbol = external.attrs["external_preflight_symbol"]
    built = cache_stats()
    assert built.generation_builds == before.generation_builds + 1
    entry._artifact_objects.clear()
    restored = _compile_tmr(entry, config)
    assert restored.program is None
    assert cache_stats().generated_hits == built.generated_hits + 1
    assert cache_stats().generation_builds == built.generation_builds
    source = _orchestration(restored)
    assert (
        source.index("params_t0.add_inout(")
        < source.index(f"{symbol}(params_t0);")
        < source.index("rt_submit_aiv_task(")
    )

    change_export()
    changed = _compile_tmr(entry, config)
    assert changed.program is not None
    assert changed.output_dir != cold.output_dir
    assert cache_stats().generation_builds == built.generation_builds + 1


@pytest.mark.parametrize("persistent", [False, True])
def test_two_phase_jit_reuses_verified_export(
    export_compiler, tmp_path, monkeypatch, persistent, cache_target
):
    compiler = export_compiler
    native = cb_tests._kernel
    cb_tests._aiv_runtime_manifest(compiler)
    cb_tests._prepare_binding(compiler, TensorSpec((64,), pl.FP32, strides=(1,), alignment=64))
    compiler.calls.clear()
    compiler.cb.inspect_kernel = lambda kernel: (
        SimpleNamespace(configured=False, signature=inspect.signature(native)) if kernel is native else None
    )

    @pl.jit
    def entry(
        x: pl.Tensor[[64], pl.FP32], out: pl.InOut[pl.Tensor[[64], pl.FP32]], scale: pl.Scalar[pl.FP32]
    ):
        native(scale, x, out)
        return out

    config = RunConfig(
        backend_type=backend.BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        cache_config=CacheConfig(persistent, cache_target),
    )
    before = cache_stats()
    first = entry.compile(config=config)
    assert len(compiler.calls) == 1
    assert "check_cache_lines" not in _orchestration(first)
    assert entry.compile(config=config) is first
    assert len(compiler.calls) == 2
    if persistent:
        entry._artifact_objects.clear()
        restored = entry.compile(config=config)
        assert restored.program is None
        assert cache_stats().generated_hits == before.generated_hits + 1
        (source,) = Path(restored.output_dir).glob("orchestration/*.cpp")
        assert "pypto_cannbotdsl_check_" in source.read_text()
        # Promote the packaged sources and restore through the real READY lookup.
        # Device compilation and callable construction are the two hardware boundaries.
        # Keep the real A5 manifest digest even on hosts without Simpler.
        (tmp_path / "pto_isa.pin").write_text("a" * 40)
        monkeypatch.setitem(
            sys.modules,
            "simpler_setup.pto_isa",
            SimpleNamespace(read_pto_isa_pin=lambda p: p.read_text().strip()),
        )
        monkeypatch.setattr("pypto.jit._toolchain._simpler_roots_from_package", lambda: (None, tmp_path))
        runner = SimpleNamespace(_compile_and_assemble=_compile_fixture_binaries)
        monkeypatch.setitem(sys.modules, "pypto.runtime.device_runner", runner)
        monkeypatch.setattr("pypto.runtime._artifact_runtime.load_prebuilt", lambda *args, **kwargs: {})
        restored._artifact_runtime.load()
        entry._artifact_objects.clear()
        ready = entry.compile(config=config)
        assert cache_stats().ready_hits == before.ready_hits + 1
        manifest = _prebuilt.read_prebuilt(
            Path(ready.output_dir), "a5", ready._artifact_runtime.handle.spec.build_kind
        )
        assert {k.get("binary_policy") for k in manifest["."]["kernels"]} == {"a5-text-only"}
    assert cache_stats().generation_builds == before.generation_builds + 1

    # Simulate a different verified post-trace export with the same live callable.
    compiler.export.source += "// changed helper body\n"
    compiler.manifest["source_sha256"] = hashlib.sha256(compiler.export.source.encode()).hexdigest()
    changed = entry.compile(config=config)
    assert changed is not first and changed.program is not None
    assert cache_stats().generation_builds == before.generation_builds + 2
    for cfg in (
        RunConfig(
            backend_type=backend.BackendType.Ascend950,
            execution_mode=ExecutionMode.ONBOARD,
            cache_config=config.cache_config,
            dump_passes=True,
        ),
        RunConfig(
            backend_type=backend.BackendType.Ascend950,
            execution_mode=ExecutionMode.ONBOARD,
            cache_config=config.cache_config,
            save_kernels=True,
            save_kernels_dir=str(tmp_path / "saved"),
        ),
    ):
        count = len(compiler.calls)
        assert entry.compile(config=cfg) is not changed
        assert len(compiler.calls) == count + 1
    assert cache_stats().forced_rebuilds == before.forced_rebuilds + 2
    calls = len(compiler.calls)
    with pytest.raises(RuntimeError, match="prepare outside capture"):
        entry._resolve_compiled((), {"config": config}, allow_signature_mode=True, _lookup_only=True)
    assert len(compiler.calls) == calls


def test_discovered_kernel_requires_target(native_api):
    with pytest.raises(ValueError, match="explicit target"):
        _automatic_entry(_Native(_Binding("aiv"))).specialize()


def _context(shape, output_shape=None):
    def native(x: pl.Tensor, out: pl.Tensor): ...

    return build_specialize_context(
        native,
        "native",
        "extern",
        None,
        {
            "x": TensorMeta(shape, pl.FP32),
            "out": TensorMeta(shape if output_shape is None else output_shape, pl.FP32),
        },
        {},
        [],
    )


@pytest.mark.parametrize("shape", [(3,), (0,), (0, 32), ("n", 0), ()])
def test_cannbot_binding_rejects_unproven_cache_line_views(tmp_path, shape):
    binding = CANNBotDSLBinding(CANNBotDSLProvider(), object())
    with pytest.raises(ContractError, match="positive static|whole 64-byte"):
        binding.prepare(_context(shape), "a5", passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER, str(tmp_path))


def test_pypto_pro_binding_still_requires_static_views():
    binding = PyPTOProBinding(PyPTOProProvider(), object())
    with pytest.raises(ContractError, match="positive static"):
        binding.prepare_task(_context(("n",)), "a5", passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER)


@pytest.mark.parametrize(
    "shape,expected,strides",
    [
        (("n",), ("n",), (1,)),
        ((DynDim("M", "M", 17), 32), ("d0", 32), ("stride_0_0", 1)),
        (("d0", "d1"), ("d0", "d1"), ("stride_0_0", 1)),
        ((16, 32), (16, 32), (32, 1)),
    ],
)
def test_cannbot_nd_request(shape, expected, strides):
    context = _context(shape)
    request = _a5_device_callable.dynamic_nd_request(context, "CANNBotDSL")
    assert request.parameters[0].type == TensorSpec(expected, pl.FP32, strides=strides, alignment=64)
    if shape == (16, 32):
        assert request == _a5_device_callable.static_nd_request(context, "CANNBotDSL")


def test_cannbot_stride_symbols_avoid_later_extents():
    context = _context(("n", 32), ("stride_0_0", "stride_0_0_"))
    x, out = _a5_device_callable.dynamic_nd_request(context, "CANNBotDSL").parameters
    assert isinstance(x.type, TensorSpec) and isinstance(out.type, TensorSpec)
    assert x.type.strides[0] not in (*x.type.shape, *out.type.shape, *out.type.strides)
    assert out.type.strides == ("stride_1_0", 1)


def _dynamic_export(compiler, shape, *, independent_rows=False):
    """Model a scalar followed by two tensors with independent pitches."""
    native = cb_tests._kernel
    cb_tests._aiv_runtime_manifest(compiler)
    outer = tuple(f"stride_1_{axis}" for axis in range(len(shape) - 1))
    cb_tests._prepare_binding(compiler, TensorSpec(shape, pl.FP32, strides=(*outer, 1), alignment=64))
    # The direct-bridge fixture shares the stride expressions between x and out.
    contract = compiler.manifest["contract"]
    out = contract["parameters"][2]["argument"]
    if independent_rows:
        # Separate subscript views can carry independent descriptor extents.
        out["shape"] = [{"kind": "dimension", "name": "d1"}, *out["shape"][1:]]
        contract["dimensions"].append({"name": "d1", "min": 0, "max": None, "multiple_of": 1})
    output_strides = list(out["stride"])
    for axis in range(len(outer)):
        name = f"stride_2_{axis}"
        output_strides[axis] = {"kind": "dimension", "name": name}
        contract["dimensions"].append({"name": name, "min": 1, "max": None, "multiple_of": 1})
    out["stride"] = output_strides
    compiler.calls.clear()
    compiler.cb.inspect_kernel = lambda kernel: (
        SimpleNamespace(configured=False, signature=inspect.signature(native)) if kernel is native else None
    )
    return native


@pytest.mark.parametrize(
    "runtime", [passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER, passes.RuntimeKind.HOST_BUILD_GRAPH]
)
@pytest.mark.parametrize("case", ["full", "pitched", "parameters", "graph"])
def test_cannbot_dynamic_jit_views(export_compiler, monkeypatch, runtime, case):
    """A runtime slice has its own extent even when inference retains the parent bound 17."""
    backend.reset_for_testing()
    monkeypatch.setattr("pypto.jit.decorator._ptoas_available", lambda: False)
    width = 16 if case == "pitched" else 32
    shape = ("d0", "d1" if case == "parameters" else width)
    native = _dynamic_export(export_compiler, shape, independent_rows=case != "parameters")

    if case == "parameters":
        M, N = pl.dynamic("M"), pl.dynamic("N")

        @pl.jit
        def entry(
            x: pl.Tensor[[M, N], pl.FP32],
            output: pl.InOut[pl.Tensor[[M, N], pl.FP32]],
            scale: pl.Scalar[pl.FP32],
        ):
            native(scale, x, output)
            return output

    elif case == "graph":

        @pl.jit.graph
        def stage(x: pl.Tensor, out: pl.InOut[pl.Tensor], scale: pl.Scalar[pl.FP32]):
            native(scale, x, out)
            return out

        @pl.jit
        def entry(
            x: pl.Tensor[[17, 32], pl.FP32],
            output: pl.InOut[pl.Tensor[[17, 32], pl.FP32]],
            valid: pl.Scalar[pl.INDEX],
            scale: pl.Scalar[pl.FP32],
        ):
            src = x[0:valid, :]
            view = output[0:valid, :]
            for _ in pl.range(2):
                view = stage(src, view, scale)
            return output

    elif case == "pitched":

        @pl.jit
        def entry(
            x: pl.Tensor[[17, 32], pl.FP32],
            output: pl.InOut[pl.Tensor[[17, 32], pl.FP32]],
            valid: pl.Scalar[pl.INDEX],
            scale: pl.Scalar[pl.FP32],
        ):
            src = x[0:valid, 0:16]
            view = output[0:valid, 0:16]
            native(scale, src, view)
            return output

    else:

        @pl.jit
        def entry(
            x: pl.Tensor[[17, 32], pl.FP32],
            output: pl.InOut[pl.Tensor[[17, 32], pl.FP32]],
            valid: pl.Scalar[pl.INDEX],
            scale: pl.Scalar[pl.FP32],
        ):
            src = x[0:valid, :]
            view = output[0:valid, :]
            native(scale, src, view)
            return output

    config = RunConfig(
        backend_type=backend.BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        cache_config=CacheConfig(False),
    )
    with passes.PassContext([], runtime=runtime):
        compiled = entry.compile(config=config)
    ((_, (_, src, view), _),) = export_compiler.calls
    assert src.shape[0].name == "d0"
    assert view.shape[0].name == ("d0" if case == "parameters" else "d1")
    assert view.shape[0].min == 0
    assert (view.shape[1].name if case == "parameters" else view.shape[1]) == shape[1]
    assert src.stride[0] is not view.stride[0]
    assert view.stride[0].name == "stride_2_0" and view.stride[1] == 1
    (external,) = _external_declarations(compiled)
    symbol = external.attrs["external_preflight_symbol"]
    source = _orchestration(compiled)
    assert symbol.endswith("_jit") and "check_cache_lines" in source
    if case == "graph" and runtime == passes.RuntimeKind.HOST_BUILD_GRAPH:
        assert f"{symbol}(bindings);" in source
        assert source.index(".view(") < source.index(".check_bindings(") < source.index("rt_submit_graph(")
    else:
        assert source.index(f"{symbol}(params_t0);") < source.index("rt_submit_aiv_task(")


def test_live_cannbot_mixed_static_and_dynamic_descriptors(monkeypatch):
    cb = pytest.importorskip("cannbotdsl")
    if not callable(getattr(cb, "export_device", None)):
        pytest.skip("installed CANNBotDSL lacks public device export")
    backend.reset_for_testing()
    monkeypatch.setattr("pypto.jit.decorator._ptoas_available", lambda: False)

    @cb.kernel
    def copy_rows(x, out):
        for row in cb.range(out.shape[0]):
            for col in cb.range(16):
                out[row, col] = x[row, col]

    @pl.jit
    def entry(
        x: pl.Tensor[[17, 32], pl.FP32],
        output: pl.InOut[pl.Tensor[[17, 32], pl.FP32]],
        valid: pl.Scalar[pl.INDEX],
    ):
        view = output[0:valid, 0:16]
        copy_rows(x, view)
        return output

    compiled = _compile_tmr(entry)
    (external,) = _external_declarations(compiled)
    adapter = Path(external.attrs["external_source"]).with_name("call_adapter.hpp").read_text()
    # Only the output needs metadata registers. Both views still undergo isolation checks.
    assert "t0.shapes" not in adapter and "t0.strides" not in adapter
    assert "t1.shapes[0]" in adapter and "t1.strides[0]" in adapter
    assert _orchestration(compiled).count("check_cache_lines(args.tensor(") == 2


@pytest.mark.parametrize("runtime_name", ["tensormap_and_ringbuffer", "host_build_graph"])
@pytest.mark.parametrize(
    "rank,body",
    [
        (
            1,
            """
    x.shapes[0] = out.shapes[0] = 16;
    x.strides[0] = out.strides[0] = 1;
    check();
    out.start_offset = 1;
    if (!rejects("alignment")) return 1;
    out.start_offset = 0;
    args.launch_spec.set_block_num(2);
    if (!rejects("one block required")) return 2;
    args.launch_spec.set_block_num(1);
    args.launch_spec.set_require_sync_start(true);
    if (!rejects("no sync start")) return 3;
    args.launch_spec.set_require_sync_start(false);
    x.shapes[0] = out.shapes[0] = 17;
    if (!rejects("whole 64-byte")) return 4;
""",
        ),
        (
            2,
            """
    auto bind = [&](unsigned rows, unsigned cols, unsigned pitch) {
        x.shapes[0] = out.shapes[0] = rows;
        x.shapes[1] = out.shapes[1] = cols;
        x.strides[0] = out.strides[0] = pitch;
    };
    bind(3, 32, 32); check();
    out.strides[0] = 33;
    if (!rejects("outer stride")) return 1;
    bind(0, 32, 32); check();
    bind(3, 16, 32); check();
    x.strides[0] = 16; check();
    bind(4, 4, 4); check();  // One whole line across four short rows.
    x.strides[0] = 8;
    if (!rejects("outer stride")) return 2;
    bind(4, 4, 16);
    if (!rejects("whole 64-byte")) return 3;
    bind(1, 3, 32);
    if (!rejects("whole 64-byte")) return 4;
    bind(1, 16, 3); check();  // Singleton axes never step to another block.
""",
        ),
        (
            3,
            """
    x.shapes[0] = out.shapes[0] = 2;
    x.shapes[1] = out.shapes[1] = 3;
    x.shapes[2] = out.shapes[2] = 16;
    x.strides[0] = out.strides[0] = 96;
    x.strides[1] = out.strides[1] = 32;
    x.strides[2] = out.strides[2] = 1;
    check();
    out.strides[0] = 97;
    if (!rejects("outer stride")) return 1;
    // The physically contiguous block spans axes 2 and 0 in this permutation.
    x.shapes[2] = out.shapes[2] = 8;
    x.strides[0] = out.strides[0] = 8;
    check();
""",
        ),
    ],
    ids=["vector", "matrix", "volume"],
)
def test_cannbot_dynamic_preflight(export_compiler, tmp_path, rank, body, runtime_name):
    """Execute the emitted JIT checker against mutable host bindings under NDEBUG."""
    shape = tuple(f"d{i}" for i in range(rank))
    native = _dynamic_export(export_compiler, shape)
    dims = tuple(DynDim(name, name, 32) for name in shape)
    context = build_specialize_context(
        native,
        "_kernel",
        "extern",
        None,
        {name: TensorMeta(dims, pl.FP32) for name in ("x", "out")},
        {"alpha": pl.FP32},
        [],
    )
    runtime = (
        passes.RuntimeKind.HOST_BUILD_GRAPH
        if runtime_name == "host_build_graph"
        else passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER
    )
    binding = CANNBotDSLBinding(CANNBotDSLProvider(), native)
    task = binding.prepare_task(context, "a5", runtime)
    binding.attach_task(context, task, str(tmp_path / "task"))
    if rank == 1:
        # The direct bridge handles conflicts separately and still accepts count=17.
        body += f"    {task.preflight_symbol}(args);\n"
    assert context.external_preflight_source and context.external_preflight_symbol
    header = _file("jit_check.hpp", context.external_preflight_source.encode())
    artifact = SourceArtifact((header,), header.path, context.external_preflight_symbol)
    cb_tests._run_binding_checker(
        artifact,
        tmp_path,
        f"x.ndims = out.ndims = {rank}; x.start_offset = out.start_offset = 0;\n{body}",
        runtime_name=runtime_name,
    )


@pytest.mark.parametrize(
    "platform,runtime",
    [
        ("a5sim", passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER),
        ("a2a3", passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER),
    ],
)
def test_cannbot_binding_rejects_unsupported_target(tmp_path, platform, runtime):
    binding = CANNBotDSLBinding(CANNBotDSLProvider(), object())
    with pytest.raises(ContractError, match="requires platform a5"):
        binding.prepare(_context((32,)), platform, runtime, str(tmp_path))


def test_cannbot_binding_accepts_a5_hbg(tmp_path, monkeypatch):
    """The A5 HBG target passes the guard and reaches provider preparation."""

    class _Marker(Exception):
        pass

    def _raise_marker(self, kernel, request):
        raise _Marker

    monkeypatch.setattr(CANNBotDSLProvider, "prepare", _raise_marker)
    binding = CANNBotDSLBinding(CANNBotDSLProvider(), object())
    context = _context((32,))
    with pytest.raises(_Marker):
        binding.prepare(context, "a5", passes.RuntimeKind.HOST_BUILD_GRAPH, str(tmp_path))


def test_automatic_discovery_is_request_owned_and_identity_based(native_api):
    first = _Native(_Binding("aic"))
    second = _Native(_Binding("mixed"))
    with capture_namespaces():
        wrapper = discover_jit(first)
        assert wrapper is not None
        assert discover_jit(first) is wrapper
        assert discover_jit(second) is not wrapper
    with capture_namespaces():
        assert discover_jit(first) is not wrapper
    assert discover_jit(object()) is None


def test_automatic_discovery_does_not_import_optional_dsl(monkeypatch):
    monkeypatch.delitem(sys.modules, "cannbotdsl", raising=False)
    assert discover_jit(object()) is None
    assert "cannbotdsl" not in sys.modules


def test_automatic_discovery_rejects_configured_kernel(native_api):
    native = _Native(_Binding("aiv"))
    native.configured = True
    with pytest.raises(ContractError, match="unconfigured kernel"):
        discover_jit(native)


def test_rebinding_one_of_three_native_aliases_changes_source_identity(native_api):
    first = _Native(_Binding("aiv"))
    second = _Native(_Binding("mixed"))
    alias = first

    @pl.jit
    def entry(x: pl.Tensor[[32], pl.FP32], out: pl.InOut[pl.Tensor[[32], pl.FP32]]):
        first(x, out)
        second(x, out)
        alias(x, out)
        return out

    def identities():
        with capture_namespaces():
            return entry._get_source_hash(), entry._persistent_source_digest()

    original = identities()
    assert identities() == original
    alias = second
    # The first two calls keep both native declarations in their original order.
    # Only the third call's target changed, so the wrapper wiring must identify it.
    assert all(after != before for after, before in zip(identities(), original, strict=True))


def test_automatic_discovery_refreshes_rebound_native(monkeypatch, native_api):
    backend.reset_for_testing()
    monkeypatch.setattr("pypto.jit.decorator._ptoas_available", lambda: False)
    first = _Binding("aic")
    second = _Binding("mixed")
    native = _Native(first)
    previous = weakref.ref(native)

    @pl.jit
    def entry(x: pl.Tensor[[32], pl.FP32], out: pl.Out[pl.Tensor[[32], pl.FP32]]):
        native(x, out)
        return out

    config = RunConfig(backend_type=backend.BackendType.Ascend950, execution_mode=ExecutionMode.ONBOARD)
    entry.compile(config=config)
    native = _Native(second)
    gc.collect()
    assert previous() is None
    compiled = entry.compile(config=config)
    assert len(first.requests) == len(second.requests) == 1
    sources = [f for f in compiled.program.functions.values() if "external_source" in f.attrs]
    assert len(sources) == 2


def test_discovery_releases_native_and_signature_with_wrapper(monkeypatch):
    class Provider:
        def discover(self, kernel):
            if not isinstance(kernel, _Native):
                return None
            return JITDeclaration(
                inspect.signature(kernel.__call__), CANNBotDSLBinding(CANNBotDSLProvider(), kernel)
            )

    monkeypatch.setattr("pypto.jit.external.discovery._providers", lambda: (Provider(),))
    native = _Native(_Binding("aiv"))
    reference = weakref.ref(native)
    wrapper = discover_jit(native)
    assert wrapper is not None
    filename = inspect.getsourcefile(wrapper._func)
    assert filename is not None
    path = Path(filename)
    del native
    gc.collect()
    assert reference() is not None
    assert path.exists()
    del wrapper
    gc.collect()
    assert reference() is None
    assert not path.exists()


def test_discovery_rejects_ambiguous_providers(monkeypatch):
    class Provider:
        def discover(self, kernel):
            return JITDeclaration(inspect.Signature(), _Binding("aiv"))

    monkeypatch.setattr("pypto.jit.external.discovery._providers", lambda: (Provider(), Provider()))
    with pytest.raises(ContractError, match="ambiguous providers"):
        discover_jit(object())


@pytest.mark.parametrize("signature", ["(x, out=None)", "(x, *, out)", "(*args)", "(self, out)"])
def test_discovery_rejects_unsupported_signatures(monkeypatch, signature):
    namespace = {}
    exec(f"def native{signature}: pass", namespace)

    class Provider:
        def discover(self, kernel):
            return JITDeclaration(inspect.signature(namespace["native"]), _Binding("aiv"))

    monkeypatch.setattr("pypto.jit.external.discovery._providers", lambda: (Provider(),))
    with pytest.raises(ContractError, match="explicit positional parameters"):
        discover_jit(object())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
