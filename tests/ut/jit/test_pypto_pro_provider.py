# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""PyPTO Pro device export, physical ABI, and automatic JIT binding."""

import importlib
import importlib.util
import inspect
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pypto.language as pl
import pytest
from pypto import backend
from pypto.backend.external_bridge import RuntimeTarget
from pypto.backend.pypto_pro_jit import PyPTOProBinding
from pypto.backend.pypto_pro_runtime import lower, prepare_task
from pypto.backend.tmr_bridge import _CAPABILITIES, TMRBridge, publish
from pypto.jit.external.contracts import (
    ABIParameter,
    ABIValue,
    Access,
    CompileTarget,
    Coverage,
    KernelRequest,
    ParameterSpec,
    ScalarSpec,
    TensorEffect,
    TensorSpec,
    WritebackBinding,
)
from pypto.jit.external.identity import preparation_key, prepared_digest
from pypto.jit.external.normalization import plan_call
from pypto.jit.external.protocols import supports_content_cache
from pypto.jit.external.providers.pypto_pro import ABI_NAME, PyPTOProProvider
from pypto.jit.external.validation import ContractError, validate_prepared
from pypto.pypto_core import DataType, ir, passes
from pypto.runtime import ExecutionMode, RunConfig

_SHAPE = (1, 64)
_VIEW = TensorSpec(_SHAPE, DataType.FP32, (64, 1), alignment=64)


def _request(scalar=None, view=_VIEW):
    parameters = [ParameterSpec("x", view)]
    if scalar is not None:
        parameters.append(ParameterSpec("step", ScalarSpec(scalar)))
    parameters.append(ParameterSpec("out", view))
    return KernelRequest(tuple(parameters), CompileTarget("a5", "ccec", "test"))


def _export(shape=_SHAPE, scalar=None, *, access="write", symbol="increment"):
    parameters = [SimpleNamespace(name="x", dtype="float", shape=shape, access="read")]
    argument = ""
    if scalar is not None:
        parameters.append(SimpleNamespace(name="step", dtype=scalar, shape=None, access="scalar"))
        argument = f"{scalar} step, "
    parameters.append(SimpleNamespace(name="out", dtype="float", shape=shape, access=access))
    return SimpleNamespace(
        source='#include "support.h"\n'
        f"__aicore__ inline void {symbol}(__gm__ float* x, {argument}__gm__ float* out)"
        " { out[0] = x[0] + 1.0f; }",
        symbol=symbol,
        parameters=tuple(parameters),
        headers=(("support.h", b"#pragma once\n"),),
        compiler_version="1.0.0",
        abi_version=1,
        cores=("aiv",),
    )


@pytest.mark.parametrize("runtime,ns", [("host_build_graph", "hbg"), ("tmr", "tmr")])
@pytest.mark.parametrize("access", [Access.WRITE, Access.READ_WRITE])
def test_view_pointer_writeback_and_publication(tmp_path, runtime, ns, access):
    task = prepare_task(_request(), _export(access=access.value), runtime=runtime)
    prepared = task.prepared
    assert preparation_key(prepared.request, prepared.identity) is None
    assert prepared.native_abi.parameters == tuple(
        ABIParameter(i, ABIValue.VIEW_POINTER, 8, 8) for i in range(2)
    )
    assert prepared.contract.effects == (
        TensorEffect(0, Access.READ),
        TensorEffect(1, access, Coverage.UNKNOWN),
    )
    assert prepared.contract.writebacks == (WritebackBinding(1),)
    plan = plan_call(prepared.contract)
    assert plan.public_slots == () and plan.writeback_slots == ((1, 0),)
    assert plan.parameter_directions == (ir.ParamDirection.In, ir.ParamDirection.InOut)
    assert task.bridge_version == f"{ns}-pypto-pro-1"
    assert task.binary_policy == "a5-text-only"
    assert "(t0.buffer.addr + begin0) % 64" in task.preflight_source
    assert "overlap needs alias permission" in task.preflight_source
    if runtime == "tmr":
        assert TMRBridge().lower(prepared, task.target) == task
    published = publish(task, tmp_path)
    root = Path(published.source).parent
    for file in task.source.files:
        assert (root / file.path).read_bytes() == file.content
    assert (Path(published.include_dirs[0]) / "support.h").read_bytes() == b"#pragma once\n"
    header = (root / "pro_call.hpp").read_text()
    assert f"simpler::{ns}::Tensor" in header
    assert "reinterpret_cast<__gm__ float*>(t0.buffer.addr) + t0.start_offset" in header
    assert "std::is_same_v<decltype(::increment), ProEntry>" in header
    assert f"pypto_pro_{prepared_digest(prepared)}::invoke(args)" in Path(published.source).read_text()
    with pytest.raises(ContractError, match="unmodified"):
        publish(replace(task, preflight_source=""), tmp_path)


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"layout": ir.TensorLayout.DN}, "packed"),
        ({"strides": (65, 1)}, "packed"),
        ({"strides": ()}, "packed"),
        ({"shape": ("N", 64)}, "static"),
        ({"shape": (1, 0)}, "positive"),
        ({"shape": (1, 63)}, "cache lines"),
        ({"alignment": 32}, "alignment"),
    ],
)
def test_invalid_views_rejected_before_export(changes, match):
    with pytest.raises(ContractError, match=match):
        PyPTOProProvider().prepare(object(), _request(view=replace(_VIEW, **changes)))


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"constants": (("size", 1),)}, "constants"),
        ({"options": (("mode", "default"),)}, "options"),
        ({"target": CompileTarget("a2a3", "ccec", "test")}, "a5/ccec"),
    ],
)
def test_unsupported_request_inputs(changes, match):
    with pytest.raises(ContractError, match=match):
        PyPTOProProvider().prepare(object(), replace(_request(), **changes))


@pytest.mark.parametrize("field,value", [("shape", (1,)), ("access", "read")])
def test_scalar_requires_by_value_export(field, value):
    export = _export(scalar="int64_t")
    setattr(export.parameters[1], field, value)
    with pytest.raises(ContractError, match="by-value scalar"):
        prepare_task(_request(DataType.INDEX), export)


@pytest.mark.parametrize(
    "field,value",
    [
        ("shape", (2, 64)),
        ("shape", (True, 64)),
        ("shape", [1, 64]),
        ("dtype", "half"),
        ("access", "none"),
        ("name", "other"),
    ],
)
def test_parameter_mismatch(field, value):
    export = _export()
    setattr(export.parameters[0], field, value)
    with pytest.raises(ContractError, match=field):
        prepare_task(_request(), export)


@pytest.mark.parametrize(
    "field,value",
    [
        ("abi_version", True),
        ("cores", ("aiv", "aic")),
        ("source", ""),
        ("source", b"code"),
        ("compiler_version", 1),
        ("headers", (("file.h", "text"),)),
        ("headers", (("../escape.h", b""),)),
        ("parameters", ()),
        ("symbol", 3),
        ("symbol", "kernel_entry"),
        ("symbol", "bad::name"),
    ],
)
def test_invalid_export(field, value):
    export = _export()
    setattr(export, field, value)
    with pytest.raises(ContractError):
        prepare_task(_request(), export)


def test_view_pointer_already_includes_offset():
    task = prepare_task(_request(view=replace(_VIEW, offset="offset")), _export(), runtime="tmr")
    prepared = task.prepared
    abi = prepared.native_abi
    extra = ABIParameter(0, ABIValue.OFFSET, 8, 8)
    with pytest.raises(ContractError, match="ABI: view pointer already includes offset"):
        validate_prepared(replace(prepared, native_abi=replace(abi, parameters=(extra, *abi.parameters))))
    with pytest.raises(ContractError, match="c_pointer v1 requires an allocation-base pointer"):
        TMRBridge().lower(
            replace(prepared, native_abi=replace(abi, name="c_pointer")),
            replace(task.target, supported_abis=frozenset({("c_pointer", 1)})),
        )


@pytest.mark.parametrize(
    "changes,field",
    [({"shape": ("N", 64)}, "DIMENSION"), ({"strides": ()}, "STRIDE"), ({"strides": ("pitch", 1)}, "STRIDE")],
)
def test_view_pointer_requires_dynamic_fields(changes, field):
    prepared = prepare_task(_request(), _export()).prepared
    request = _request(view=replace(_VIEW, **changes))
    with pytest.raises(ContractError, match=f"runtime-bound {field}"):
        validate_prepared(
            replace(
                prepared, request=request, contract=replace(prepared.contract, parameters=request.parameters)
            )
        )


@pytest.mark.parametrize("dtype", [DataType.INT64, DataType.INDEX, DataType.BOOL, DataType.FP32])
def test_runtime_scalar_between_tensor_arguments(dtype):
    task = prepare_task(_request(dtype), _export(scalar=dtype.to_c_type_string()))
    width = dtype.get_byte()
    assert task.prepared.native_abi.parameters[1] == ABIParameter(1, ABIValue.SCALAR, width, width)
    header = next(f.content.decode() for f in task.source.files if f.path == "pro_call.hpp")
    assert "#include <cstdint>" in header
    assert "bits1 = uint64_t(args[2])" in header
    assert "t2 = *reinterpret_cast<__gm__ simpler::hbg::Tensor*>(args[1])" in header
    if dtype == DataType.BOOL:
        assert "a1 = (bits1 & 255ULL) != 0;" in header
        assert "__builtin_memcpy" not in header
    else:
        assert "__builtin_memcpy(&a1, &bits1, sizeof(a1))" in header


@pytest.mark.parametrize("symbol", ["ProEntry", "invoke", "pro_invoke"])
def test_adapter_namespace_isolates_native_symbols(symbol):
    task = prepare_task(_request(), _export(symbol=symbol))
    header = next(f.content.decode() for f in task.source.files if f.path == "pro_call.hpp")
    scope = header.index(f"namespace pypto_pro_{prepared_digest(task.prepared)} {{")
    assert scope < header.index("using ProEntry") < header.index("void invoke(")
    assert f"decltype(::{symbol})" in header and f"    ::{symbol}(" in header


@pytest.mark.parametrize(
    "changes",
    [
        {"aiv_lanes": 1},
        {"sync_start": True},
        {"full_residency": True, "sync_start": True},
        {"logical_launch_context": True},
    ],
)
def test_runtime_rejects_unsupported_execution(changes):
    export = _export()
    export.cores = ("aic", "aiv")
    task = prepare_task(_request(), export)
    execution = replace(task.prepared.execution, **changes)
    # Even a target advertising extra capabilities cannot expand this bridge's implementation.
    target = replace(task.target, capabilities=task.target.capabilities | frozenset(changes))
    with pytest.raises(ContractError, match="AIC"):
        lower(replace(task.prepared, execution=execution), target)


@pytest.mark.parametrize("changes", [{"alignment": 32}, {"strides": (128, 1)}])
def test_runtime_revalidates_view_constraints(changes):
    task = prepare_task(_request(), _export())
    request = _request(view=replace(_VIEW, **changes))
    contract = replace(task.prepared.contract, parameters=request.parameters)
    with pytest.raises(ContractError, match="alignment|packed"):
        lower(replace(task.prepared, request=request, contract=contract), task.target)


def test_runtime_revalidates_physical_order():
    task = prepare_task(_request(), _export())
    abi = task.prepared.native_abi
    with pytest.raises(ContractError, match="native ABI"):
        lower(replace(task.prepared, native_abi=replace(abi, parameters=abi.parameters[::-1])), task.target)


def test_no_discovery_import(monkeypatch):
    monkeypatch.delitem(sys.modules, "pypto_pro", raising=False)
    monkeypatch.setattr(importlib, "import_module", lambda name: pytest.fail(f"unexpected import {name}"))
    assert PyPTOProProvider().discover(object()) is None


def test_missing_interop_only_rejects_pro_objects(monkeypatch):
    monkeypatch.setitem(sys.modules, "pypto_pro", ModuleType("pypto_pro"))
    monkeypatch.delitem(sys.modules, "pypto_pro.interop", raising=False)
    provider = PyPTOProProvider()
    assert provider.discover(object()) is None
    for module in ("pypto_pro", "pypto_pro.runtime.jit"):
        kernel = type("Kernel", (), {"__module__": module})()
        with pytest.raises(ContractError, match="requires a version with pypto_pro.interop"):
            provider.discover(kernel)
    with pytest.raises(ContractError, match="pypto_pro.interop"):
        provider.prepare(object(), _request())


@pytest.mark.parametrize("error", [ImportError("broken"), ModuleNotFoundError("broken", name="dependency")])
def test_transitive_import_errors_propagate(monkeypatch, error):
    def broken_import(name):
        assert name == "pypto_pro.interop"
        raise error

    monkeypatch.setitem(sys.modules, "pypto_pro", ModuleType("pypto_pro"))
    monkeypatch.setattr(importlib, "import_module", broken_import)
    with pytest.raises(type(error), match="broken"):
        PyPTOProProvider().discover(object())


def mock_pro_kernel(monkeypatch, *, scalar=False):
    """Provide a live kernel whose header content can change without rebinding the kernel."""

    def increment(x, out):
        raise AssertionError("discovery executed the kernel")

    def increment_by(x, step, out):
        raise AssertionError("discovery executed the kernel")

    native = increment_by if scalar else increment
    header = b"#pragma once\n"

    def change_export():
        nonlocal header
        header += b"// updated\n"

    def export_device(kernel, *, shapes, arch):
        assert kernel is native and arch == "3510"
        assert shapes == {"x": shapes["x"], "out": shapes["x"]}
        export = _export(shapes["x"], "int64_t" if scalar else None)
        export.headers = (("support.h", header),)
        return export

    interop = SimpleNamespace(
        inspect_kernel=lambda kernel: inspect.signature(native) if kernel is native else None,
        export_device=export_device,
    )
    monkeypatch.setitem(sys.modules, "pypto_pro", ModuleType("pypto_pro"))
    monkeypatch.setitem(sys.modules, "pypto_pro.interop", interop)
    return native, change_export


def test_discovery_and_content_identity(monkeypatch):
    native, change = mock_pro_kernel(monkeypatch)
    provider = PyPTOProProvider()
    assert provider.discover(object()) is None
    declaration = provider.discover(native)
    assert declaration is not None and declaration.signature == inspect.signature(native)
    binding = declaration.binding
    assert isinstance(binding, PyPTOProBinding) and supports_content_cache(binding)
    first = prepare_task(_request(), _export())
    assert binding.task_identity(first) == (
        prepared_digest(first.prepared),
        "hbg-pypto-pro-1",
        "host_build_graph",
        "1",
        "a5-text-only",
    )
    assert provider.prepare(native, _request()) == first.prepared
    change()
    changed = lower(provider.prepare(native, _request()), first.target)
    assert changed.prepared.identity.kernel_digest != first.prepared.identity.kernel_digest
    assert binding.task_identity(changed) != binding.task_identity(first)
    monkeypatch.setattr(PyPTOProBinding, "prepare", lambda *args: None)
    assert not supports_content_cache(binding)


@pytest.mark.parametrize(
    "runtime", [passes.RuntimeKind.HOST_BUILD_GRAPH, passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER]
)
def test_jit_index_specialization(monkeypatch, runtime):
    backend.reset_for_testing()
    monkeypatch.setattr("pypto.jit.decorator._ptoas_available", lambda: False)
    native, _ = mock_pro_kernel(monkeypatch, scalar=True)

    @pl.jit
    def entry(
        x: pl.Tensor[[1, 64], pl.FP32], out: pl.InOut[pl.Tensor[[1, 64], pl.FP32]], step: pl.Scalar[pl.INDEX]
    ):
        native(x, step, out)
        native(x, 2, out)
        native(x, x.shape[1], out)
        for i in pl.range(3):
            native(x, i, out)
        return out

    config = RunConfig(backend_type=backend.BackendType.Ascend950, execution_mode=ExecutionMode.ONBOARD)
    with passes.PassContext([], runtime=runtime):
        compiled = entry.compile(config=config)
    (external,) = [f for f in compiled.program.functions.values() if "external_source" in f.attrs]
    assert external.param_directions[2] == ir.ParamDirection.InOut
    assert external.params[1].type.dtype == DataType.INDEX
    header = Path(external.attrs["external_source"]).with_name("pro_call.hpp").read_text()
    ns = "hbg" if runtime == passes.RuntimeKind.HOST_BUILD_GRAPH else "tmr"
    assert f"simpler::{ns}::Tensor" in header and "int64_t a1" in header
    (source,) = Path(compiled.output_dir).glob("orchestration/*.cpp")
    assert source.read_text().count(".set_allow_early_resolve(false)") >= 4


def test_jit_rejects_non_a5(monkeypatch):
    backend.reset_for_testing()
    native, _ = mock_pro_kernel(monkeypatch)

    @pl.jit
    def entry(x: pl.Tensor[[1, 64], pl.FP32], out: pl.InOut[pl.Tensor[[1, 64], pl.FP32]]):
        native(x, out)
        return out

    config = RunConfig(backend_type=backend.BackendType.Ascend910, execution_mode=ExecutionMode.ONBOARD)
    with pytest.raises(ContractError, match="requires platform a5"):
        entry.compile(config=config)


def _require_pro_interop() -> None:
    spec = importlib.util.find_spec("pypto_pro")
    if spec is None or not any(
        (Path(root) / "interop.py").exists() for root in spec.submodule_search_locations or ()
    ):
        pytest.skip("PyPTO Pro with interop.py is unavailable")


@pytest.mark.parametrize("first", ["pypto", "pypto_pro"])
def test_optional_compilers_share_one_process(first):
    _require_pro_interop()
    second = "pypto_pro" if first == "pypto" else "pypto"
    code = f"""
import {first}
import {second}
import pypto_pro.interop
import pypto_pro.ir
from pypto import pypto_core

assert pypto.ir.Function is pypto_core.ir.Function
assert pypto.ir.Function is not pypto_pro.ir.Function
assert pypto_pro.interop.inspect_kernel(object()) is None
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_real_pro_export_and_lowering(tmp_path):
    _require_pro_interop()
    pro = importlib.import_module("pypto_pro.language")

    @pro.jit(auto_mutex=False)
    def increment(x: pro.Tensor[[1, 64], pro.DT_FP32], out: pro.Tensor[[1, 64], pro.DT_FP32]):  # pyright: ignore[reportInvalidTypeForm]
        tt = pro.TileType(shape=[1, 64], dtype=pro.DT_FP32, target_memory=pro.MemorySpace.Vec)
        src = pro.make_tile(tt, addr=0)
        dst = pro.make_tile(tt, addr=256)
        with pro.section_vector():
            pro.load(src, x, [0, 0])
            pro.system.bar_all()
            pro.add(dst, src, 2.0)
            pro.system.bar_all()
            pro.store(out, dst, [0, 0])

    provider = PyPTOProProvider()
    declaration = provider.discover(increment)
    assert declaration is not None
    assert tuple(declaration.signature.parameters) == ("x", "out")
    request = _request()
    prepared = provider.prepare(increment, request)
    symbol = prepared.artifact.symbol
    for runtime, ns in (("host_build_graph", "hbg"), ("tmr", "tmr")):
        target = RuntimeTarget(runtime, "1", request.target, frozenset({(ABI_NAME, 1)}), _CAPABILITIES)
        task = lower(prepared, target)
        published = publish(task, tmp_path)
        bridge = Path(published.source)
        assert bridge.name == "bridge.cpp"
        root = bridge.parent
        assert (Path(published.include_dirs[0]) / "pypto_block_meta.h").is_file()
        source = (root / "native/pro.hpp").read_text()
        assert "pypto_block_meta.h" in source
        assert f"void {symbol}(" in source
        load = source.index("TLOAD(")
        add = source.index("TADDS(", load)
        store = source.index("TSTORE(", add)
        assert "pipe_barrier(PIPE_ALL)" in source[load:add]
        assert "pipe_barrier(PIPE_ALL)" in source[add:store]

        adapter = (root / "pro_call.hpp").read_text()
        assert '#include "native/pro.hpp"' in adapter
        assert f"::{symbol}(" in adapter
        assert f"simpler::{ns}::Tensor" in adapter
        for i in range(2):
            assert f"reinterpret_cast<__gm__ float*>(t{i}.buffer.addr) + t{i}.start_offset" in adapter

        wrapper = bridge.read_text()
        assert '#include "pro_call.hpp"' in wrapper
        before, after = wrapper.split(f"pypto_pro_{prepared_digest(prepared)}::invoke(args)")
        assert "pipe_barrier(PIPE_ALL)" in before
        assert "pipe_barrier(PIPE_ALL)" in after


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
