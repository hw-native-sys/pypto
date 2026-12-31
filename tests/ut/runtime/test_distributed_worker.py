# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for ``DistributedWorker`` (the ``prepare()`` reuse handle).

Runs without a device or the ``simpler`` package by patching the module-level
setup helpers in :mod:`pypto.runtime.distributed_runner`, so construction does
no real compile/fork. The tests cover both ordinary prepared dispatch and the
persistent contract: bounded asynchronous submission, retained per-program
domains, handle-owned input lifetimes, and complete cleanup before publication.
"""

import ctypes
import gc
import importlib.util
import io
import json
import sys
import threading
import warnings
import weakref
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, call, patch

import pytest
import torch
from pypto.ir import DistributedConfig
from pypto.ir.compiled_program import _ParamInfo, _validate_stacked_tensor
from pypto.pypto_core import DataType
from pypto.pypto_core.ir import ParamDirection
from pypto.runtime import DeviceTensor, StackedDeviceTensor, TensorBinding, tensor_arg
from pypto.runtime._prebuilt import _BINARY_SCHEMA
from pypto.runtime.bench import (
    _L3_SWIMLANE_GRAPH_BEGIN,
    _L3_SWIMLANE_GRAPH_END,
    _L3_SWIMLANE_TIMING_BEGIN,
    _L3_SWIMLANE_TIMING_END,
)
from pypto.runtime.distributed_runner import (
    DistributedRunHandle,
    DistributedWorker,
    ReadOnlyHostTensor,
    _assemble_chip_callables,
    _clear_dfx_dispatch_dirs,
    _collect_l3_swimlane,
    _construct_worker,
    _load_orch_entry,
    _make_call_config,
    _register_callables,
    _RootOrchestration,
    _submit_dispatch,
    validate_host_domain_runtime,
)
from pypto.runtime.runner import RunConfig


def _param(name: str, shape: list[int], direction: ParamDirection = ParamDirection.In) -> _ParamInfo:
    return _ParamInfo(name=name, direction=direction, shape=shape, dtype=DataType.FP32)


def _array_param(name: str, extent: int, local_shape: list[int]) -> _ParamInfo:
    return _ParamInfo(name, ParamDirection.In, local_shape, DataType.FP32, array_extent=extent)


def _fake_compiled(param_infos, output_indices):
    """A minimal stand-in for DistributedCompiledProgram used by DistributedWorker."""
    compiled = MagicMock(name="DistributedCompiledProgram")
    compiled._get_metadata.return_value = (param_infos, output_indices, [])
    compiled._distributed_config = DistributedConfig()
    compiled.platform = "a2a3sim"
    return compiled


class _ImmediateNativeHandle:
    """Minimal Simpler RunHandle stand-in used by prepared-worker tests."""

    done = True

    def result(self, timeout=None):
        del timeout


class _ControlledNativeHandle:
    """RunHandle stand-in with an explicit terminal-completion gate."""

    def __init__(
        self,
        error: BaseException | None = None,
        on_result: Callable[[], None] | None = None,
    ) -> None:
        self._terminal = threading.Event()
        self.result_started = threading.Event()
        self.error = error
        self._on_result = on_result

    @property
    def done(self) -> bool:
        return self._terminal.is_set()

    def complete(self, error: BaseException | None = None) -> None:
        self.error = error
        self._terminal.set()

    def result(self, timeout=None):
        self.result_started.set()
        if not self._terminal.wait(timeout):
            raise TimeoutError("native handle timed out")
        if self._on_result is not None:
            self._on_result()
        if self.error is not None:
            raise self.error


class _NamedHostRange:
    """What ``wrap_fork_inherited`` returns: a host range named in place, never copied."""

    def __init__(self, data_ptr, nbytes, owner, buffer_id, *, access=None, backend_kind=None) -> None:
        self.base = data_ptr
        self.nbytes = nbytes
        self.owner = owner
        self.buffer_id = buffer_id
        self.access = access
        self.backend_kind = backend_kind


class _FakeBuffer:
    def __init__(self, base: int, nbytes: int, *, host: bool = False, owner_worker_id: int = 0) -> None:
        self.nbytes = nbytes
        self.owner_worker_id = owner_worker_id
        self.access = "READWRITE"
        self._backing = (ctypes.c_ubyte * nbytes)() if host else None
        self.base = ctypes.addressof(self._backing) if self._backing is not None else base

    def tensor(self, shapes, dtype):
        return shapes, dtype


def _alloc_by_worker(worker_mock, buffers):
    """Make the fake allocator return a buffer chosen by ``worker_id``, not by call order.

    A ``side_effect`` list is consumed in call order, which couples the fixture to the order
    the shards happen to be uploaded in. Since `alloc_stacked_tensor` uploads the shards
    concurrently, that order is not defined — and the real
    ``alloc_child_tensor(worker_id, ...)`` returns the buffer belonging to the worker it is
    asked about, so keying on the worker is also the more faithful fake.
    """
    worker_mock.alloc_child_tensor.side_effect = lambda worker_id, *args, **kwargs: buffers[worker_id]
    return buffers


def test_exportable_allocation_and_retirement_preserve_distributed_owner(kernel_env, patched_setup):
    runtime = DistributedWorker(_fake_compiled([], []))
    backend = patched_setup["worker"]
    tensor = runtime.alloc_tensor((64,), torch.float32, worker_id=1, exportable=True)
    assert isinstance(tensor, DeviceTensor)
    assert backend.alloc_child_tensor.call_args.kwargs == {"exportable": True}
    exported = runtime.export_buffer(tensor, worker_id=1)
    backend.export_buffer.assert_called_once_with(tensor.buffer)
    backend.check_exports_retired.side_effect = RuntimeError("external exports")
    with pytest.raises(RuntimeError, match="external"):
        runtime.close()
    assert not runtime._closed and (1, tensor.data_ptr) in runtime._owned_tensors
    backend.free.assert_not_called()
    backend.close.assert_not_called()
    runtime.release_export(exported)
    backend.release_export.assert_called_once_with(exported)
    backend.check_exports_retired.side_effect = None
    runtime.close()
    assert runtime._closed
    backend.free.assert_called_once_with(tensor.buffer)
    backend.close.assert_called_once()


@pytest.fixture
def patched_setup():
    """Patch every setup helper so DistributedWorker() does no real work.

    Yields a dict of the mocks so individual tests can assert call counts.
    The worker mock records malloc/copy_to/free for alloc_tensor checks.
    """
    simpler = ModuleType("simpler")
    simpler.__path__ = []
    task_interface = ModuleType("simpler.task_interface")
    setattr(task_interface, "TaskArgs", MagicMock)
    setattr(task_interface, "DataType", SimpleNamespace(UINT8=object(), INT32=object()))
    setattr(task_interface, "RuntimeEnv", SimpleNamespace)
    setattr(simpler, "task_interface", task_interface)
    # `simpler.buffer` is the zero-copy naming path: a test can tell a named range from a
    # staged copy by which of these two the worker was handed.
    buffer_mod = ModuleType("simpler.buffer")
    setattr(buffer_mod, "AccessMode", SimpleNamespace(READ="READ", READWRITE="READWRITE"))
    setattr(buffer_mod, "BackendKind", SimpleNamespace(FORK_SHM="FORK_SHM", FORK_COW="FORK_COW"))
    setattr(buffer_mod, "mint_owner_instance_id", lambda: b"owner-id")
    setattr(
        buffer_mod,
        "wrap_fork_inherited",
        lambda data_ptr, nbytes, owner, buffer_id, **kwargs: _NamedHostRange(
            data_ptr, nbytes, owner, buffer_id, **kwargs
        ),
    )
    setattr(simpler, "buffer", buffer_mod)

    worker = MagicMock(name="Worker(WorkerSpec(3))")
    worker.chip_contexts = []
    worker._live_domains = {}
    worker._building_run_resources = None
    worker.alloc_child_tensor.return_value = _FakeBuffer(0xDEAD0000, 1 << 20)
    worker.create_buffer.side_effect = lambda nbytes: _FakeBuffer(0, nbytes, host=True)
    # This fake uses the registered root function itself as its opaque handle.
    worker.register.side_effect = lambda fn, **kwargs: fn if kwargs.get("kind") == "orch" else MagicMock()
    worker.submit.side_effect = lambda fn: (fn(worker._orch, None, None), _ImmediateNativeHandle())[1]

    mod = "pypto.runtime.distributed_runner"
    chip_callables = ({"chip_orch": object()}, "rt_name", False)
    with (
        patch.dict(
            sys.modules,
            {
                "simpler": simpler,
                "simpler.task_interface": task_interface,
                "simpler.buffer": buffer_mod,
            },
        ),
        patch.object(
            tensor_arg,
            "make_tensor_arg",
            new=lambda worker, arg: arg.buffer if isinstance(arg, DeviceTensor) else object(),
        ),
        patch(f"{mod}._assemble_chip_callables", return_value=chip_callables) as assemble,
        patch(
            f"{mod}._load_orch_entry",
            return_value=(MagicMock(name="entry_fn"), None),
        ) as load_entry,
        patch(f"{mod}._load_sub_worker_fns", return_value={}) as load_subs,
        patch(f"{mod}._load_required_callbacks", return_value=set()) as load_required,
        patch(f"{mod}._construct_worker", return_value=worker) as construct,
        patch(f"{mod}._register_callables", return_value=({}, {"chip_orch": 0})) as register,
        patch(f"{mod}._make_call_config", return_value=MagicMock(name="CallConfig")) as make_call_config,
        patch(f"{mod}._dispatch") as dispatch,
        patch(f"{mod}._submit_dispatch", return_value=_ImmediateNativeHandle()) as submit_dispatch,
    ):
        yield {
            "worker": worker,
            "assemble": assemble,
            "load_entry": load_entry,
            "load_subs": load_subs,
            "load_required": load_required,
            "construct": construct,
            "register": register,
            "make_call_config": make_call_config,
            "dispatch": dispatch,
            "submit_dispatch": submit_dispatch,
        }


def _resident(
    rt: DistributedWorker,
    shape: tuple[int, ...],
    *,
    worker_id: int = 0,
) -> DeviceTensor:
    """Allocate a uniquely addressed resident tensor through the public API."""
    nbytes = torch.empty((), dtype=torch.float32).element_size()
    for dim in shape:
        nbytes *= dim
    base = 0x10000000 + (len(rt._device_buffers) + 1) * 0x100000
    rt._w.alloc_child_tensor.return_value = _FakeBuffer(base, nbytes)
    tensor = rt.alloc_tensor(shape, torch.float32, worker_id=worker_id)
    assert isinstance(tensor, DeviceTensor)
    return tensor


@pytest.fixture
def stack_wires(patched_setup, monkeypatch):
    """Provide real descriptor geometry to the array validator without importing Simpler."""
    backend = sys.modules["simpler.buffer"]
    monkeypatch.setattr(backend, "Tensor", SimpleNamespace, raising=False)
    monkeypatch.setattr(backend, "AccessMode", SimpleNamespace(READ="R", WRITE="W"))
    monkeypatch.setattr("pypto.runtime.distributed_args._element_dtypes", lambda _info: (0,))

    def wire(_worker, shard):
        strides = torch.empty(shard.shape, device="meta").stride()
        return SimpleNamespace(buffer=shard.buffer, shapes=shard.shape, strides=strides, dtype=0)

    with patch.object(tensor_arg, "make_tensor_arg", wire):
        yield wire


@pytest.mark.usefixtures("stack_wires")
def test_prepared_host_entry_receives_bound_shards_in_logical_order(patched_setup):
    compiled = _fake_compiled([_array_param("w", 2, [-1, 4])], [])
    compiled._distributed_config = DistributedConfig(device_ids=[0, 1])
    worker = patched_setup["worker"]
    buffers = _alloc_by_worker(worker, [_FakeBuffer(0x1000, 64), _FakeBuffer(0x2000, 64)])

    def submit(_worker, _entry, tensors, *_args, **_kwargs):
        bound = tensors["w"]
        assert isinstance(bound, tuple)
        assert [item.shapes for item in bound] == [(4, 4), (4, 4)]
        assert [item.buffer for item in bound] == buffers[::-1]
        return _ImmediateNativeHandle()

    patched_setup["submit_dispatch"].side_effect = submit
    with DistributedWorker(compiled) as rt:
        stacked = rt.alloc_stacked_tensor(torch.zeros(2, 4, 4), worker_ids=[1, 0])
        rt.run(compiled, stacked)
    patched_setup["submit_dispatch"].assert_called_once()


def test_root_registration_is_reused_and_releases_each_dispatch():
    """An opaque registered handle survives rejection. A rejected callback must not."""
    native = MagicMock()
    handle = object()
    native.register.return_value = handle
    root = _RootOrchestration(native)
    first = MagicMock(side_effect=ValueError("rejected"))
    second = MagicMock()
    args = MagicMock()

    def submit(entry, frame=None):
        assert entry is handle
        native.register.call_args.args[0](native._orch, frame, None)
        return _ImmediateNativeHandle()

    native.submit.side_effect = submit
    with pytest.raises(ValueError, match="rejected"):
        root.submit(first)
    assert root._callback is None
    root.submit(second, args).result()
    native.register.assert_called_once_with(root._invoke, kind="orch")
    second.assert_called_once_with(native._orch, args, None)
    assert root._callback is None


class TestSetupOnce:
    @pytest.mark.parametrize("one_shot", [True, False])
    def test_kernel_mode_blocks_distributed_initialization(self, kernel_env, patched_setup, one_shot):
        from pypto.runtime.distributed_runner import _execute_distributed  # noqa: PLC0415

        kernel_env.state.ensure_worker(kernel_env.config)
        compiled = _fake_compiled([_param("a", [8, 8])], [])
        with pytest.raises(RuntimeError, match="already claimed kernel"):
            if one_shot:
                _execute_distributed(compiled, [torch.zeros(8, 8)])
            else:
                DistributedWorker(compiled)
        patched_setup["worker"].init.assert_not_called()
        patched_setup["dispatch"].assert_not_called()
        kernel_env.state.close()

    @pytest.mark.parametrize("dfx_enabled", [False, True])
    def test_kernel_mode_rejection_preserves_one_shot_inputs_and_diagnostics(
        self, kernel_env, patched_setup, tmp_path, dfx_enabled
    ):
        from pypto.runtime.distributed_runner import _execute_distributed  # noqa: PLC0415

        kernel_env.state.ensure_worker(kernel_env.config)
        compiled = _fake_compiled([_param("a", [8, 8])], [])
        compiled.output_dir = tmp_path
        arg = torch.zeros(8, 8)
        original_ptr = arg.data_ptr()
        # This directory is deliberately eligible for stale-dispatch cleanup.
        # A rejected call must leave both it and the caller's storage untouched.
        diagnostic = tmp_path / "dfx_outputs" / "rank0" / "d0" / "deps.json"
        diagnostic.parent.mkdir(parents=True)
        diagnostic.write_text("previous run")
        config = RunConfig(enable_dep_gen=True) if dfx_enabled else None

        with pytest.raises(RuntimeError, match="already claimed kernel"):
            _execute_distributed(compiled, [arg], config)

        assert not arg.is_shared() and arg.data_ptr() == original_ptr
        assert diagnostic.read_text() == "previous run"
        patched_setup["assemble"].assert_not_called()
        patched_setup["construct"].assert_not_called()
        patched_setup["dispatch"].assert_not_called()
        kernel_env.state.close()

    def test_setup_runs_once_dispatch_many(self, patched_setup):
        m = patched_setup
        compiled = _fake_compiled([_param("a", [128, 128]), _param("b", [128, 128])], [])

        rt = DistributedWorker(compiled)
        # All expensive setup happened exactly once at construction.
        m["assemble"].assert_called_once()
        m["construct"].assert_called_once()
        m["register"].assert_called_once()
        m["worker"].init.assert_called_once()
        assert m["worker"].__dict__["_pypto_tensor_owner_ref"]() is rt
        # Simpler's public init owns eager hierarchy startup.
        m["worker"]._start_hierarchical.assert_not_called()

        a = _resident(rt, (128, 128))
        b = _resident(rt, (128, 128))
        rt(a, b)
        rt(a, b)
        rt(a, b)

        # Setup still once; dispatch ran per call.
        assert m["submit_dispatch"].call_count == 3
        m["assemble"].assert_called_once()
        m["construct"].assert_called_once()
        assert m["worker"].init.call_count == 1
        rt.close()


def test_bind_tensors_reuses_descriptors_and_isolates_dispatch_frames(patched_setup, stack_wires):
    params = [
        _array_param("weights", 2, [4]),
        _ParamInfo("n", ParamDirection.In, None, DataType.INT32),
        _array_param("io", 2, [4]),
        _param("resident", [4]),
    ]
    compiled = _fake_compiled(params, [])
    compiled._distributed_config = DistributedConfig(device_ids=[0, 1])
    submit = patched_setup["submit_dispatch"]
    with DistributedWorker(compiled) as rt:
        shards = [_resident(rt, (4,), worker_id=i) for i in (1, 0)]
        stack = StackedDeviceTensor(shards, (2, 4), [1, 0])
        io_array = [stack_wires(None, shard) for shard in reversed(shards)]
        scratch = ({"scratch": object()}, {"scratch": object()})
        rt._states[compiled]["base_tensor_frames"] = scratch
        with pytest.raises(ValueError, match="expects 2 elements"):
            rt.bind_tensors(compiled, stack, io_array[:1], shards[1])
        misplaced = StackedDeviceTensor(shards, (2, 4), [0, 1])
        with pytest.raises(ValueError, match="shard 0"):
            rt.bind_tensors(compiled, misplaced, io_array, shards[1])
        binding = rt.bind_tensors(compiled, stack, io_array, shards[1])
        assert isinstance(binding, TensorBinding)
        assert not rt._validated_shards
        assert not any(frame.in_use for frame in rt._dispatch_frames)
        submit.assert_not_called()

        with patch.object(rt, "_bind_prepared_dispatch_arg", side_effect=AssertionError("rebound")):
            first = rt.submit(compiled, binding, -1)
            a = submit.call_args.args[2]
            assert "entry_args" not in submit.call_args.kwargs
            a["temporary"] = a["resident"]  # A generated HOST alias belongs to one invocation.
            second = rt.submit(compiled, binding, 2)
            b = submit.call_args.args[2]
            assert a["n"] == -1 and b["n"] == 2
            assert a["scratch"] is scratch[0]["scratch"]
            assert b["scratch"] is scratch[1]["scratch"]
            assert "temporary" not in b
            assert a["weights"] is b["weights"]
            assert [t.buffer for t in a["weights"]] == [s.buffer for s in shards]
            assert a["io"] is b["io"] and a["io"] == tuple(io_array)
            assert a["resident"] is b["resident"]
            first.result()
            second.result()
            rt.run(compiled, binding, 3)
        # Ordinary calls still take the full interleaved signature.
        rt.run(compiled, stack, 4, io_array, shards[1])
        assert submit.call_count == 4


def test_bind_tensors_checks_inputs_and_scalar_arity_before_admission(patched_setup):
    scalar = _ParamInfo("n", ParamDirection.In, None, DataType.INT32)
    compiled = _fake_compiled([scalar, _param("x", [4])], [])
    with DistributedWorker(compiled) as rt, patch.object(rt, "_next_dispatch_frame") as reserve:
        with pytest.raises(TypeError, match="expects 1 arguments"):
            rt.bind_tensors(compiled, 3, torch.zeros(4))
        with pytest.raises(TypeError, match="shared memory"):
            rt.bind_tensors(compiled, torch.zeros(4))
        with pytest.raises(TypeError, match="shape"):
            rt.bind_tensors(compiled, _resident(rt, (2,)))
        with pytest.raises(TypeError, match=r"StackedDeviceTensor.*pl\.Array"):
            rt.bind_tensors(compiled, StackedDeviceTensor([_resident(rt, (4,))], (1, 4), [0]))
        binding = rt.bind_tensors(compiled, _resident(rt, (4,)))
        for scalars in ((), (1, 2)):
            with pytest.raises(TypeError, match="expects 1 scalar"):
                rt.submit(compiled, binding, *scalars)
        reserve.assert_not_called()
    with pytest.raises(RuntimeError, match="after close"):
        rt.bind_tensors(compiled)


def test_bound_dispatch_keeps_source_alive_until_retirement(patched_setup):
    compiled = _fake_compiled([_param("x", [4])], [])
    native = _ControlledNativeHandle()
    patched_setup["submit_dispatch"].return_value = native
    host = torch.ones(4).share_memory_()
    ref = weakref.ref(host)
    with DistributedWorker(compiled) as rt:
        binding = rt.bind_tensors(compiled, host)
        assert not rt._bound_host_views
        handle = rt.submit(compiled, binding)
        patched_setup["submit_dispatch"].reset_mock()
        del binding, host
        gc.collect()
        try:
            assert ref() is not None
        finally:
            native.complete()
        handle.result()
        gc.collect()
        assert ref() is None


def test_tensor_array_frame_owns_ordered_bindings(patched_setup, stack_wires):
    """Two in-flight submissions retain separate snapshots even after list mutation."""
    from pypto.runtime import distributed_args  # noqa: PLC0415

    param = _ParamInfo("w", ParamDirection.In, [4], DataType.FP32, array_extent=2)
    compiled = _fake_compiled([param], [])
    compiled._distributed_config = DistributedConfig(device_ids=[0, 1])
    submit = patched_setup["submit_dispatch"]
    handles = [_ControlledNativeHandle(), _ControlledNativeHandle()]
    submit.side_effect = handles
    with DistributedWorker(compiled) as rt:
        shards = [_resident(rt, (4,), worker_id=i) for i in [1, 0]]
        for shard in shards:
            assert shard.buffer is not None
            shard.buffer.access = "R"
        stacked = StackedDeviceTensor(shards, (2, 4), [1, 0])
        with pytest.raises(TypeError, match="ordered list or tuple"):
            rt(torch.zeros(2, 4).share_memory_())
        with pytest.raises(ValueError, match="expects 2"):
            rt([stack_wires(None, shards[0])])
        submit.assert_not_called()
        first = rt.submit(compiled, stacked)
        try:
            original = submit.call_args.args[2]["w"]
            assert isinstance(original, tuple)
            assert [t.buffer for t in original] == [shard.buffer for shard in shards]
            edited = list(reversed(original))
            second = rt.submit(compiled, edited)
            edited.clear()
            assert submit.call_args.args[2]["w"] == tuple(reversed(original))
            assert submit.call_args_list[0].args[2]["w"] == original
        finally:
            for handle in handles:
                handle.complete()
        first.result()
        second.result()
        # A stack can reuse its validated tuple within the same dispatch slot.
        # User lists still bind anew, and freeing any shard invalidates the hit.
        cached = rt._bind_prepared_dispatch_arg(param, stacked, 0)
        with patch(
            "pypto.runtime.distributed_runner.bind_tensor_array", wraps=distributed_args.bind_tensor_array
        ) as bind:
            assert rt._bind_prepared_dispatch_arg(param, stacked, 0) is cached
            bind.assert_not_called()
            assert rt._bind_prepared_dispatch_arg(param, list(reversed(original)), 0) == tuple(
                reversed(original)
            )
            bind.assert_called_once()
        rt.free_tensor(shards[0], worker_id=1)
        with pytest.raises(ValueError, match="shard 0"):
            rt(stacked)
        assert submit.call_count == 2


@pytest.mark.parametrize("spmd", [False, True])
def test_stacked_tensor_requires_array_signature_before_submission(patched_setup, spmd):
    compiled = _fake_compiled([_param("x", [2, 4])], [])
    compiled._distributed_config = DistributedConfig(device_ids=[0, 1])
    patched_setup["load_entry"].return_value[0]._requires_group_task_args = spmd
    with DistributedWorker(compiled) as rt:
        stack = StackedDeviceTensor([_resident(rt, (4,), worker_id=i) for i in (0, 1)], (2, 4), [0, 1])
        with patch.object(rt, "_next_dispatch_frame") as reserve:
            for dispatch in (rt.run, rt.submit):
                with pytest.raises(TypeError, match=r"'x'.*StackedDeviceTensor.*pl\.Array"):
                    dispatch(compiled, stack)
            reserve.assert_not_called()
        patched_setup["submit_dispatch"].assert_not_called()
        rt.run(compiled, torch.zeros(2, 4).share_memory_())
        patched_setup["submit_dispatch"].assert_called_once()


def test_spmd_preflight_requires_template_support(tmp_path, patched_setup):
    entry = tmp_path / "orchestration" / "host_orch.py"
    entry.parent.mkdir()
    entry.write_text(
        "def host(): pass\nhost._pypto_distributed_entry = True\nhost._requires_group_task_args = True\n"
    )
    with pytest.raises(RuntimeError, match="GroupTaskArgs"):
        _load_orch_entry(tmp_path)
    patched_setup["construct"].assert_not_called()


class TestAsyncDispatchHandle:
    def test_submit_returns_handle_and_retires_frame_on_result(self, patched_setup):
        m = patched_setup
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        native = _ControlledNativeHandle()
        m["submit_dispatch"].return_value = native
        rt = DistributedWorker(compiled)

        handle = rt.submit(compiled, _resident(rt, (16, 16)))

        assert isinstance(handle, DistributedRunHandle)
        assert handle.done is False
        assert len(rt._active_dispatch_handles) == 1
        native.complete()
        handle.result()
        assert handle.done is True
        assert not rt._active_dispatch_handles
        assert all(not frame.in_use for frame in rt._dispatch_frames)
        rt.close()

    def test_timeout_keeps_frame_owned_until_later_completion(self, patched_setup):
        m = patched_setup
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        native = _ControlledNativeHandle()
        m["submit_dispatch"].return_value = native
        rt = DistributedWorker(compiled)
        handle = rt.submit(compiled, _resident(rt, (16, 16)))

        with pytest.raises(TimeoutError):
            handle.result(timeout=0.0)
        assert handle.done is False
        assert any(frame.in_use for frame in rt._dispatch_frames)
        with pytest.raises(ValueError, match="non-negative finite"):
            handle.result(timeout=-1.0)

        native.complete()
        handle.result()
        assert all(not frame.in_use for frame in rt._dispatch_frames)
        rt.close()

    def test_handle_keeps_input_alive_until_completion(self, patched_setup):
        m = patched_setup
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        native = _ControlledNativeHandle()
        m["submit_dispatch"].return_value = native
        rt = DistributedWorker(compiled)
        arg = torch.zeros((16, 16), dtype=torch.float32).share_memory_()
        arg_ref = weakref.ref(arg)

        handle = rt.submit(compiled, arg)
        m["submit_dispatch"].reset_mock()
        del arg
        gc.collect()
        assert arg_ref() is not None

        native.complete()
        handle.result()
        gc.collect()
        assert arg_ref() is None
        rt.close()

    def test_third_submit_drains_oldest_before_allocating_metadata(self, patched_setup):
        m = patched_setup
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        natives = [_ControlledNativeHandle() for _ in range(3)]
        m["submit_dispatch"].side_effect = natives
        rt = DistributedWorker(compiled)
        arg = _resident(rt, (16, 16))
        first = rt.submit(compiled, arg)
        second = rt.submit(compiled, arg)
        assert m["make_call_config"].call_count == 2  # two accepted dispatches

        third_result: list[DistributedRunHandle] = []
        third_error: list[BaseException] = []

        def submit_third() -> None:
            try:
                third_result.append(rt.submit(compiled, arg))
            except BaseException as exc:  # noqa: BLE001 - asserted below
                third_error.append(exc)

        caller = threading.Thread(target=submit_third)
        caller.start()
        assert natives[0].result_started.wait(timeout=2)
        # Backpressure happens before a CallConfig or frame-local tensor map is
        # created for the third dispatch.
        assert m["make_call_config"].call_count == 2
        assert not third_result

        natives[0].complete()
        caller.join(timeout=2)
        assert not caller.is_alive()
        assert not third_error
        assert len(third_result) == 1
        assert first.done is True
        assert m["make_call_config"].call_count == 3

        natives[1].complete()
        natives[2].complete()
        second.result()
        third_result[0].result()
        rt.close()

    def test_backpressure_does_not_rethrow_an_older_handle_error(self, patched_setup):
        m = patched_setup
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        natives = [_ControlledNativeHandle() for _ in range(3)]
        m["submit_dispatch"].side_effect = natives
        rt = DistributedWorker(compiled)
        arg = _resident(rt, (16, 16))
        first = rt.submit(compiled, arg)
        second = rt.submit(compiled, arg)

        natives[0].complete(RuntimeError("first dispatch failed"))
        third = rt.submit(compiled, arg)

        with pytest.raises(RuntimeError, match="first dispatch failed"):
            first.result()
        natives[1].complete()
        natives[2].complete()
        second.result()
        third.result()
        rt.close()

    def test_in_flight_dispatches_use_distinct_host_scratch(self, patched_setup):
        m = patched_setup
        allocated: list[object] = []

        def alloc_intermediates(tensors):
            scratch = object()
            allocated.append(scratch)
            tensors["scratch"] = scratch

        m["load_entry"].return_value = (
            MagicMock(name="entry_fn"),
            alloc_intermediates,
        )
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        natives = [_ControlledNativeHandle(), _ControlledNativeHandle()]
        m["submit_dispatch"].side_effect = natives
        rt = DistributedWorker(compiled)
        arg = _resident(rt, (16, 16))

        first = rt.submit(compiled, arg)
        second = rt.submit(compiled, arg)

        assert len(allocated) == 2
        first_tensors = m["submit_dispatch"].call_args_list[0].args[2]
        second_tensors = m["submit_dispatch"].call_args_list[1].args[2]
        assert first_tensors["scratch"] is allocated[0]
        assert second_tensors["scratch"] is allocated[1]
        natives[0].complete()
        natives[1].complete()
        first.result()
        second.result()
        rt.close()

    def test_dfx_submit_waits_for_earlier_dispatch(self, patched_setup, tmp_path):
        m = patched_setup
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        compiled.output_dir = tmp_path
        native = _ControlledNativeHandle()
        natives = [native, _ImmediateNativeHandle()]
        m["submit_dispatch"].side_effect = natives
        rt = DistributedWorker(compiled)
        arg = _resident(rt, (16, 16))
        first = rt.submit(compiled, arg)
        submitted: list[DistributedRunHandle] = []

        with patch("pypto.runtime.distributed_runner._clear_dfx_dispatch_dirs") as clear:
            caller = threading.Thread(
                target=lambda: submitted.append(
                    rt.submit(compiled, arg, config=RunConfig(platform="a2a3sim", enable_dep_gen=True))
                )
            )
            caller.start()
            assert native.result_started.wait(timeout=2)
            clear.assert_not_called()
            assert m["submit_dispatch"].call_count == 1

            native.complete()
            caller.join(timeout=2)
            assert not caller.is_alive()
            clear.assert_called_once_with(tmp_path / "dfx_outputs")

        first.result()
        submitted[0].result()
        rt.close()

    def test_failed_handle_recycles_frame_and_caches_error(self, patched_setup):
        m = patched_setup
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        failed = _ControlledNativeHandle()
        m["submit_dispatch"].return_value = failed
        rt = DistributedWorker(compiled)
        handle = rt.submit(compiled, _resident(rt, (16, 16)))
        failed.complete(RuntimeError("dispatch failed"))

        with pytest.raises(RuntimeError, match="dispatch failed"):
            handle.result()
        with pytest.raises(RuntimeError, match="dispatch failed"):
            handle.result()
        assert all(not frame.in_use for frame in rt._dispatch_frames)
        rt.close()

    def test_close_drains_outstanding_handle_before_worker_close(self, patched_setup):
        m = patched_setup
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        native = _ControlledNativeHandle()
        m["submit_dispatch"].return_value = native
        rt = DistributedWorker(compiled)
        arg = _resident(rt, (16, 16))
        rt.submit(compiled, arg)

        closed = threading.Event()
        closer = threading.Thread(target=lambda: (rt.close(), closed.set()))
        closer.start()
        assert native.result_started.wait(timeout=2)
        assert not closed.is_set()
        m["worker"].close.assert_not_called()

        native.complete()
        closer.join(timeout=2)
        assert closed.is_set()
        m["worker"].close.assert_called_once_with()
        with pytest.raises(RuntimeError, match="after close"):
            rt.submit(compiled, DeviceTensor(0x1000, (16, 16), torch.float32))

    def test_interrupted_native_handle_publication_keeps_frame_until_close(self, patched_setup):
        m = patched_setup
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        native = _ControlledNativeHandle()
        m["worker"]._accepted_run_handles = set()
        m["worker"]._hierarchical_start_cv = threading.Condition()

        def interrupt_after_acceptance(*_args, **_kwargs):
            with m["worker"]._hierarchical_start_cv:
                m["worker"]._accepted_run_handles.add(native)
            raise KeyboardInterrupt("interrupted after native acceptance")

        m["submit_dispatch"].side_effect = interrupt_after_acceptance
        rt = DistributedWorker(compiled)
        arg = _resident(rt, (16, 16))

        with pytest.raises(KeyboardInterrupt, match="after native acceptance"):
            rt.submit(compiled, arg)

        assert len(rt._active_dispatch_handles) == 1
        assert sum(frame.in_use for frame in rt._dispatch_frames) == 1
        closer = threading.Thread(target=rt.close)
        closer.start()
        assert native.result_started.wait(timeout=2)
        assert closer.is_alive()

        native.complete()
        closer.join(timeout=2)
        assert not closer.is_alive()
        assert not rt._active_dispatch_handles
        assert all(not frame.in_use for frame in rt._dispatch_frames)
        m["worker"].close.assert_called_once_with()


class TestWorkerRingSizing:
    """Each dispatch gets a fresh CallConfig while the worker keeps its ring capacities."""

    # ``_submit_dispatch(root, entry_fn, tensors, chip_cids, sub_ids, call_config, ...)``
    _CALL_CONFIG_ARG = 5

    def test_no_config_builds_fresh_call_config_for_each_dispatch(self, patched_setup):
        m = patched_setup
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        with DistributedWorker(compiled) as rt:
            m["worker"].init.assert_called_once_with(runtime_env=None)
            m["make_call_config"].assert_not_called()
            first, second = object(), object()
            m["make_call_config"].side_effect = [first, second]
            arg = _resident(rt, (16, 16))
            rt(arg)
            rt(arg)

        assert m["make_call_config"].call_count == 2
        assert [c.args[self._CALL_CONFIG_ARG] for c in m["submit_dispatch"].call_args_list] == [first, second]

    def test_matching_capacities_allow_per_dispatch_config(self, patched_setup):
        m = patched_setup
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        initial = RunConfig(ring_task_window=64, ring_heap=4 * 1024 * 1024)
        with DistributedWorker(compiled, config=initial) as rt:
            rc = RunConfig(ring_task_window=[64] * 4, calendar_pgo_mode="graph_only")
            rt(_resident(rt, (16, 16)), config=rc)

        m["make_call_config"].assert_called_once()
        rebuild = m["make_call_config"].call_args
        assert rebuild.args[0] is compiled._distributed_config
        assert rebuild.args[1] is rc
        assert (
            m["submit_dispatch"].call_args.args[self._CALL_CONFIG_ARG] is m["make_call_config"].return_value
        )

    def test_run_inherits_capacities_across_prepared_programs(self, patched_setup):
        m = patched_setup
        first = _fake_compiled([], [])
        second = _fake_compiled([], [])
        rc = RunConfig(ring_dep_pool=256)
        with DistributedWorker([first, second], config=rc) as rt:
            rt.run(first, config=rc)
            rt.run(second)
            with pytest.raises(ValueError, match="ring_dep_pool"):
                rt.register(second)(config=RunConfig(ring_dep_pool=512))
        m["worker"].init.assert_called_once()
        assert m["make_call_config"].call_count == 2
        assert m["make_call_config"].call_args_list[0].args[1] is rc
        assert m["submit_dispatch"].call_count == 2

    def test_mutating_preparation_config_cannot_resize_worker(self, patched_setup):
        compiled = _fake_compiled([], [])
        initial = RunConfig(ring_heap=[4096, 0, 8192, 0])
        with DistributedWorker(compiled, config=initial) as rt:
            assert isinstance(initial.ring_heap, list)
            initial.ring_heap[0] *= 2
            with pytest.raises(ValueError, match="ring_heap"):
                rt.submit(compiled, config=initial)
            patched_setup["submit_dispatch"].assert_not_called()
            rt(config=RunConfig(ring_heap=[4096, 0, 8192, 0]))
        patched_setup["submit_dispatch"].assert_called_once()

    def test_default_worker_rejects_late_sizes_before_dispatch(self, patched_setup):
        compiled = _fake_compiled([], [])
        with DistributedWorker(compiled) as rt:
            with pytest.raises(ValueError, match="ring_task_window"):
                rt(config=RunConfig(ring_task_window=64))
            patched_setup["make_call_config"].assert_not_called()
            patched_setup["submit_dispatch"].assert_not_called()


class TestPreparedSwimlaneTwoPass:
    """Prepared onboard L3 captures deps, then measures without dep_gen."""

    _CALL_CONFIG_ARG = 5

    @pytest.mark.parametrize("prebuilt", [False, True])
    def test_consecutive_runs_retain_and_convert_only_their_captures(
        self, patched_setup, tmp_path, monkeypatch, fake_swimlane_converter, prebuilt
    ):
        compiled = _fake_compiled([], [])
        compiled.platform = "a2a3"
        compiled.output_dir = tmp_path / "program"
        run_dir = tmp_path / "runs" if prebuilt else compiled.output_dir
        if prebuilt:
            compiled._artifact_runtime = SimpleNamespace(directory=compiled.output_dir, run_directory=run_dir)
        programs = {name: SimpleNamespace(hashid=f"sha256:{name}") for name in ("target", "drafter")}
        patched_setup["register"].return_value = ({}, programs)
        for program in programs:
            _write_chip_program(compiled.output_dir, program, f"{program}_kernel")
            if prebuilt:
                manifest = {
                    "schema": _BINARY_SCHEMA,
                    "kernels": [{"func_id": 0, "name": f"{program}_kernel"}],
                }
                (compiled.output_dir / "next_levels" / program / "binary_manifest.json").write_text(
                    json.dumps(manifest)
                )
        converted = TestCollectL3Swimlane._spy_generate_swimlane(monkeypatch)
        config = RunConfig(platform="a2a3", enable_chip_swimlane=1)
        captures: list[Path] = []

        def emit_pass(*args, **_kwargs):
            cfg = args[self._CALL_CONFIG_ARG]
            k = len(captures)
            program = ("target", "drafter")[k // 2]
            capture = _write_capture(
                Path(cfg.output_prefix) / "rank0",
                f"d{k}",
                deps=cfg.enable_dep_gen,
                records=bool(cfg.enable_chip_swimlane),
                run_id=k,
                capture_index=k,
                digest=program,
            )
            captures.append(capture)
            return _ImmediateNativeHandle()

        with DistributedWorker(compiled) as worker:
            monkeypatch.setattr(
                sys.modules["simpler.task_interface"], "CallConfig", _BoolStrictCallConfig, raising=False
            )
            patched_setup["make_call_config"].side_effect = _make_call_config
            patched_setup["submit_dispatch"].side_effect = emit_pass
            worker.run(compiled, config=config)
            worker.run(compiled, config=config)

        assert [call.out_dir for call in converted] == captures[::2]
        for capture, program in zip(captures[::2], ("target", "drafter"), strict=True):
            assert (capture / "deps.json").is_file()
            assert (capture / "chip_swimlane_records.json").is_file()
            assert (capture / "dispatch_identity.timing.json").is_file()
            assert json.loads((capture / "dispatch_program.json").read_text())["program"] == program
            assert json.loads((capture / "name_map.json").read_text())["callable_id_to_name"]["0"] == (
                f"{program}_kernel"
            )
        assert captures[0].parent.parent != captures[2].parent.parent
        assert all(capture.is_relative_to(run_dir / "dfx_outputs") for capture in captures)

    def test_new_session_cleans_only_closed_workers(self, patched_setup, tmp_path):
        compiled = _fake_compiled([], [])
        compiled.output_dir = tmp_path
        config = RunConfig(platform="a2a3sim", enable_chip_swimlane=1)

        def capture(worker: DistributedWorker) -> Path:
            handle = worker.submit(compiled, config=config)
            handle.result()
            directory = handle.capture_directory
            assert directory is not None
            _write_dfx_dispatch_dirs(directory, "rank0/d0")
            return directory

        with DistributedWorker(compiled) as first:
            first_dir = capture(first)
            first.run(compiled, config=RunConfig(platform="a2a3sim", enable_dep_gen=True))
            assert (first_dir / "rank0/d0/chip_swimlane_records.json").is_file()
            with DistributedWorker(compiled) as second:
                second_dir = capture(second)
                assert second_dir != first_dir
            assert second_dir.is_dir()
            with DistributedWorker(compiled) as third:
                third_dir = capture(third)
                assert third_dir.is_dir()
                assert first_dir.is_dir()
                assert not second_dir.exists()

    def test_onboard_reuses_worker_for_graph_then_clean_timing(self, patched_setup, tmp_path, capsys):
        m = patched_setup
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        compiled.platform = "a2a3"
        compiled.output_dir = tmp_path
        rt = DistributedWorker(compiled)

        # Ignore the baseline config constructed during prepare(); this test
        # observes the two configs built for the caller-visible dispatch.
        m["make_call_config"].reset_mock()
        deps_call_config = MagicMock(name="DepsCallConfig")
        timing_call_config = MagicMock(name="TimingCallConfig")
        m["make_call_config"].side_effect = [deps_call_config, timing_call_config]
        events: list[str] = []
        m["submit_dispatch"].side_effect = lambda *args, **_kwargs: (
            events.append("deps" if args[self._CALL_CONFIG_ARG] is deps_call_config else "timing"),
            _ImmediateNativeHandle(),
        )[1]

        run_config = RunConfig(
            platform="a2a3",
            enable_chip_swimlane=1,  # AICore-timing level, not just "on"
            enable_pmu=3,
            enable_scope_stats=True,
            enable_dump_args=2,
        )
        with patch(
            "pypto.runtime.distributed_runner._collect_l3_swimlane",
            side_effect=lambda *args, **kwargs: events.append("collect"),
        ) as collect:
            handle = rt.submit(compiled, _resident(rt, (16, 16)), config=run_config)
            handle.result()

        assert events == ["deps", "timing", "collect"]
        assert m["submit_dispatch"].call_count == 2
        assert rt._root._worker is m["worker"]
        assert all(call.args[0] is rt._root for call in m["submit_dispatch"].call_args_list)
        assert m["construct"].call_count == 1
        assert m["worker"].init.call_count == 1
        assert handle.capture_directory is not None
        collect.assert_called_once_with(tmp_path, "a2a3", dfx_base=handle.capture_directory)

        assert m["make_call_config"].call_count == 2
        deps_build, timing_build = m["make_call_config"].call_args_list
        assert deps_build.kwargs["dfx_base"] == timing_build.kwargs["dfx_base"] == handle.capture_directory
        deps_config = deps_build.args[1]
        assert deps_config.enable_chip_swimlane == 0
        assert deps_config.enable_dep_gen is True
        assert deps_config.enable_pmu == 0
        assert deps_config.enable_scope_stats is False
        assert deps_config.enable_dump_args == 0

        timing_config = timing_build.args[1]
        assert timing_config.enable_chip_swimlane == 1
        assert timing_config.enable_dep_gen is False
        assert timing_config.enable_pmu == 3
        assert timing_config.enable_scope_stats is True
        assert timing_config.enable_dump_args == 2
        assert timing_build.kwargs["co_enable_swimlane_dep_gen"] is False
        captured = capsys.readouterr()
        assert [line for line in captured.err.splitlines() if "l3_swimlane_pass=" in line] == [
            _L3_SWIMLANE_GRAPH_BEGIN,
            _L3_SWIMLANE_GRAPH_END,
            _L3_SWIMLANE_TIMING_BEGIN,
            _L3_SWIMLANE_TIMING_END,
        ]
        rt.close()

    def test_simulator_keeps_single_pass(self, patched_setup, tmp_path):
        m = patched_setup
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        compiled.output_dir = tmp_path
        rt = DistributedWorker(compiled)

        m["make_call_config"].reset_mock()
        call_config = MagicMock(name="SimCallConfig")
        m["make_call_config"].return_value = call_config
        run_config = RunConfig(
            platform="a2a3sim",
            enable_chip_swimlane=1,  # AICore-timing level, not just "on"
        )
        with patch("pypto.runtime.distributed_runner._collect_l3_swimlane") as collect:
            handle = rt.submit(compiled, _resident(rt, (16, 16)), config=run_config)
            handle.result()

        m["submit_dispatch"].assert_called_once()
        assert m["submit_dispatch"].call_args.args[self._CALL_CONFIG_ARG] is call_config
        m["make_call_config"].assert_called_once_with(
            compiled._distributed_config,
            run_config,
            dfx_base=handle.capture_directory,
        )
        assert handle.capture_directory is not None
        collect.assert_called_once_with(tmp_path, "a2a3sim", dfx_base=handle.capture_directory)
        rt.close()

    def test_dep_gen_without_swimlane_keeps_single_pass(self, patched_setup, tmp_path):
        m = patched_setup
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        compiled.platform = "a2a3"
        compiled.output_dir = tmp_path
        rt = DistributedWorker(compiled)

        m["make_call_config"].reset_mock()
        run_config = RunConfig(platform="a2a3", enable_dep_gen=True)
        with patch("pypto.runtime.distributed_runner._collect_l3_swimlane") as collect:
            rt(_resident(rt, (16, 16)), config=run_config)

        m["submit_dispatch"].assert_called_once()
        m["make_call_config"].assert_called_once_with(
            compiled._distributed_config,
            run_config,
            dfx_base=tmp_path / "dfx_outputs",
        )
        collect.assert_not_called()
        rt.close()

    def test_persistent_route_waits_for_graph_then_timing_requests(self, patched_setup, tmp_path):
        m = patched_setup
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        compiled.platform = "a2a3"
        compiled.output_dir = tmp_path
        rt = DistributedWorker(compiled)

        # Exercise the persistent two-pass path without starting a
        # background thread: the two-pass fallback still fences both requests.
        rt._persistent = True
        m["make_call_config"].reset_mock()
        deps_call_config = MagicMock(name="DepsCallConfig")
        timing_call_config = MagicMock(name="TimingCallConfig")
        m["make_call_config"].side_effect = [deps_call_config, timing_call_config]
        with (
            patch.object(
                rt,
                "_submit_prepared_native",
                return_value=_ImmediateNativeHandle(),
            ) as submit_persistent,
            patch("pypto.runtime.distributed_runner._collect_l3_swimlane"),
        ):
            rt(
                _resident(rt, (16, 16)),
                config=RunConfig(platform="a2a3", enable_chip_swimlane=True),
            )

        assert [call.args[2] for call in submit_persistent.call_args_list] == [
            deps_call_config,
            timing_call_config,
        ]
        rt.close()


class TestRuntimeEnvAtInit:
    @pytest.mark.parametrize("one_shot", [True, False], ids=["one-shot", "prepared"])
    def test_ring_capacities_reach_worker_initialization(self, patched_setup, one_shot):
        from pypto.runtime.distributed_runner import _execute_distributed  # noqa: PLC0415

        compiled = _fake_compiled([], [])
        rc = RunConfig(ring_task_window=[64] * 4, ring_heap=[4096, 0, 8192, 0], ring_dep_pool=[256] * 4)
        if one_shot:
            _execute_distributed(compiled, [], config=rc)
            patched_setup["dispatch"].assert_called_once()
        else:
            with DistributedWorker(compiled, config=rc) as rt:
                patched_setup["make_call_config"].assert_not_called()
                rt()
            patched_setup["submit_dispatch"].assert_called_once()

        init = patched_setup["worker"].init
        init.assert_called_once()
        env = init.call_args.kwargs["runtime_env"]
        assert env.ring_task_window == [64] * 4
        assert env.ring_heap == [4096, 0, 8192, 0]
        assert env.ring_dep_pool == [256] * 4
        patched_setup["make_call_config"].assert_called_once()


class TestPerCallValidation:
    def test_accepts_device_tensor_allocated_by_same_worker(self, patched_setup):
        submitted_tensors: dict[str, Any] = {}

        def submit_dispatch(*args, **_kwargs):
            submitted_tensors.update(args[2])
            return _ImmediateNativeHandle()

        patched_setup["submit_dispatch"].side_effect = submit_dispatch
        compiled = _fake_compiled([_param("a", [128, 128]), _param("b", [128, 128])], [])
        rt = DistributedWorker(compiled)
        rt(_resident(rt, (128, 128)), _resident(rt, (128, 128)))
        patched_setup["submit_dispatch"].assert_called_once()
        assert set(submitted_tensors) == {"a", "b"}
        rt.close()

    def test_rejects_raw_device_tensor_before_dispatch(self, patched_setup):
        compiled = _fake_compiled([_param("a", [128, 128])], [])
        rt = DistributedWorker(compiled)

        with pytest.raises(
            TypeError, match=r"raw-pointer DeviceTensor.*same DistributedWorker\.alloc_tensor"
        ):
            rt(DeviceTensor(0x1000, (128, 128), torch.float32))

        patched_setup["submit_dispatch"].assert_not_called()
        rt.close()

    def test_rejects_device_tensor_owned_by_another_worker(self, patched_setup):
        compiled = _fake_compiled([_param("a", [128, 128])], [])
        owner = DistributedWorker(compiled)
        foreign = _resident(owner, (128, 128))
        consumer = DistributedWorker(compiled)

        with pytest.raises(ValueError, match="not a live allocation owned by this DistributedWorker"):
            consumer(foreign)

        patched_setup["submit_dispatch"].assert_not_called()
        consumer.close()
        owner.close()

    def test_rejects_stacked_tensor_with_raw_shard(self, patched_setup):
        compiled = _fake_compiled([_array_param("a", 1, [128, 128])], [])
        rt = DistributedWorker(compiled)
        raw = DeviceTensor(0x1000, (128, 128), torch.float32)
        stacked = StackedDeviceTensor((raw,), (1, 128, 128), (0,))

        with pytest.raises(TypeError, match=r"shard 0.*raw-pointer DeviceTensor"):
            rt(stacked)

        patched_setup["submit_dispatch"].assert_not_called()
        rt.close()

    def test_accepts_shared_host_torch_tensor(self, patched_setup):
        compiled = _fake_compiled([_param("a", [128, 128]), _param("b", [128, 128])], [])
        rt = DistributedWorker(compiled)
        host_a = torch.zeros(128, 128, dtype=torch.float32).share_memory_()
        rt(host_a, _resident(rt, (128, 128)))
        patched_setup["submit_dispatch"].assert_called_once()
        rt.close()

    def test_host_views_reuse_each_dispatch_slot_and_clear_on_close(self, patched_setup):
        compiled = _fake_compiled([_param("x", [4])], [])
        storage = torch.zeros(12).share_memory_()
        submit = patched_setup["submit_dispatch"]
        natives = [_ControlledNativeHandle() for _ in range(5)]
        submit.side_effect = natives
        with DistributedWorker(compiled) as rt:
            handles = []
            wires = []
            # Alternate two live slots, then replace only the first slot's binding.
            for i, start in enumerate((0, 4, 0, 4, 8)):
                if i >= 2:
                    handles[i - 2].result()
                handles.append(rt.submit(compiled, storage[start : start + 4]))
                natives[i].complete()
                wires.append(submit.call_args.args[2]["x"])
            assert wires[0] is wires[2] and wires[1] is wires[3]
            assert wires[4] is not wires[0]
            assert len(rt._bound_host_views) == 2
        assert not rt._bound_host_views

    def test_host_views_are_local_to_each_worker(self, patched_setup):
        info = _param("x", [4])
        compiled = _fake_compiled([info], [])
        x = torch.zeros(4).share_memory_()
        with DistributedWorker(compiled) as first, DistributedWorker(compiled) as second:
            view = first._bind_prepared_dispatch_arg(info, x)
            assert second._bind_prepared_dispatch_arg(info, x) is not view
            assert first._bind_prepared_dispatch_arg(info, x) is view

    def test_host_view_hit_respects_torch_function_mode(self, patched_setup):
        class ReportUnshared(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                if func is torch.Tensor.is_shared:
                    return False
                return func(*args, **(kwargs or {}))

        info = _param("x", [4])
        x = torch.zeros(4).share_memory_()
        with DistributedWorker(_fake_compiled([info], [])) as rt:
            rt._bind_prepared_dispatch_arg(info, x)
            with ReportUnshared(), pytest.raises(TypeError, match="shared memory"):
                rt._bind_prepared_dispatch_arg(info, x)

    def test_prebound_tensor_uses_cached_task_interface(self, patched_setup):
        info = _param("a", [4])
        interface = SimpleNamespace(Tensor=SimpleNamespace)
        wire = interface.Tensor()
        with DistributedWorker(_fake_compiled([info], [])) as rt:
            with patch.object(tensor_arg, "_modules", return_value=(interface, None, None)):
                assert rt._bind_prepared_dispatch_arg(info, wire) is wire
                # The module is cached, but the Tensor type must still follow replacements.
                interface.Tensor = _FakeBuffer
                with pytest.raises(TypeError, match="expected a shared-memory"):
                    rt._bind_prepared_dispatch_arg(info, wire)

    def test_invalid_argument_without_simpler_reports_type_error(self, patched_setup):
        with DistributedWorker(_fake_compiled([_param("a", [4])], [])) as rt:
            with patch.object(tensor_arg, "_modules", side_effect=ImportError):
                with pytest.raises(TypeError, match="got object"):
                    rt(object())
        patched_setup["submit_dispatch"].assert_not_called()

    def test_rejects_non_shared_host_torch_tensor(self, patched_setup):
        compiled = _fake_compiled([_param("a", [128, 128]), _param("b", [128, 128])], [])
        rt = DistributedWorker(compiled)
        with pytest.raises(TypeError, match="shared memory"):
            rt(torch.zeros(128, 128), _resident(rt, (128, 128)))
        rt.close()

    def test_releasing_compatibility_refs_does_not_disable_staged_uploads(self, patched_setup):
        compiled = _fake_compiled([_param("weight", [4, 4])], [])
        weight = torch.zeros(4, 4, dtype=torch.float32)
        rt = DistributedWorker(compiled, inherited_host_tensors=[weight])

        rt.release_inherited_host_tensor_refs()
        rt.release_inherited_host_tensor_refs()

        assert rt._inherited_host_tensors == ()
        rt.alloc_tensor(weight.shape, weight.dtype, init=weight)
        patched_setup["worker"].copy_to.assert_called_once()
        rt.close()

    def test_registered_tensor_still_requires_shared_memory_for_dispatch(self, patched_setup):
        compiled = _fake_compiled([_param("buffer", [128, 128])], [])
        buffer = torch.zeros(128, 128, dtype=torch.float32)
        rt = DistributedWorker(compiled, inherited_host_tensors=[buffer])

        with pytest.raises(TypeError, match="shared memory"):
            rt(buffer)

        rt.close()

    @pytest.mark.parametrize(
        ("weight", "expected_exception"),
        [
            (object(), TypeError),
            (torch.zeros(128, 128, dtype=torch.float32).t(), ValueError),
            (torch.empty(1, device="meta"), ValueError),
        ],
    )
    def test_rejects_invalid_prefork_tensor_registration(self, patched_setup, weight, expected_exception):
        compiled = _fake_compiled([_param("weight", [128, 128])], [])

        with pytest.raises(expected_exception, match=r"torch\.Tensor|contiguous CPU"):
            DistributedWorker(compiled, inherited_host_tensors=[weight])

    def test_scalar_param_forwarded_as_is(self, patched_setup):
        # Scalar params (shape=None, e.g. seq_len) bypass tensor validation and
        # are forwarded verbatim to the entry — common in serving dispatch.
        submitted_tensors: dict[str, Any] = {}

        def submit_dispatch(*args, **_kwargs):
            submitted_tensors.update(args[2])
            return _ImmediateNativeHandle()

        patched_setup["submit_dispatch"].side_effect = submit_dispatch
        scalar = _ParamInfo(name="seq_len", direction=ParamDirection.In, shape=None, dtype=DataType.FP32)
        compiled = _fake_compiled([scalar, _param("kv", [16, 16])], [])
        rt = DistributedWorker(compiled)
        rt(7, _resident(rt, (16, 16)))
        assert submitted_tensors["seq_len"] == 7
        rt.close()

    def test_rejects_wrong_arg_count(self, patched_setup):
        compiled = _fake_compiled([_param("a", [128, 128]), _param("b", [128, 128])], [])
        rt = DistributedWorker(compiled)
        with pytest.raises(TypeError, match="expects 2 arguments"):
            rt(DeviceTensor(0x1000, (128, 128), torch.float32))
        rt.close()

    def test_validates_device_tensor_shape(self, patched_setup):
        compiled = _fake_compiled([_param("a", [128, 128]), _param("b", [128, 128])], [])
        rt = DistributedWorker(compiled)
        wrong = _resident(rt, (64, 64))
        valid = _resident(rt, (128, 128))
        with pytest.raises(TypeError, match="shape"):
            rt(wrong, valid)
        rt.close()


@pytest.mark.usefixtures("stack_wires")
class TestPreparedStackValidation:
    def test_reuses_stack_per_frame_while_rebinding_scalars(self, patched_setup):
        length = _ParamInfo("length", ParamDirection.In, None, DataType.INT32)
        compiled = _fake_compiled([_array_param("x", 1, [4]), length], [])
        natives = [_ControlledNativeHandle() for _ in range(4)]
        submit = patched_setup["submit_dispatch"]
        submit.side_effect = natives
        with DistributedWorker(compiled) as rt:
            stacks = [StackedDeviceTensor([_resident(rt, (4,))], (1, 4), [0]) for _ in range(2)]
            with patch(
                "pypto.ir.compiled_program._validate_stacked_tensor", wraps=_validate_stacked_tensor
            ) as check:
                # Keep the other slot occupied to force A, B, A, B reuse.
                handles = []
                lengths = []
                for i, native in enumerate(natives):
                    if i >= 2:
                        handles[i - 2].result()
                    handles.append(rt.submit(compiled, stacks[i % 2], i))
                    native.complete()
                    tensors = submit.call_args.args[2]
                    assert tensors["x"][0].buffer is stacks[i % 2].shards[0].buffer
                    lengths.append(tensors["length"])
                assert lengths == [0, 1, 2, 3]
                assert check.call_count == 2

    def test_borrowed_shard_checks_live_base_even_after_address_reuse(self, patched_setup):
        compiled = _compiled_2cards()
        with DistributedWorker(compiled) as rt:
            first = _resident(rt, (4, 4))
            owner = _resident(rt, (8, 4), worker_id=1)
            view = rt.view_tensor(owner, (4, 4), byte_offset=64, worker_id=1)
            stack = StackedDeviceTensor([first, view], (2, 4, 4), [0, 1])
            rt(stack)
            with patch(
                "pypto.ir.compiled_program._validate_stacked_tensor", wraps=_validate_stacked_tensor
            ) as check:
                rt(stack)
                check.assert_not_called()

            swapped = StackedDeviceTensor([first, view], (2, 4, 4), [1, 0])
            with pytest.raises(ValueError, match=r"Parameter 'b' shard 0.*worker_id=1"):
                rt(swapped)

            rt.free_tensor(owner, worker_id=1)
            with pytest.raises(ValueError, match=r"Parameter 'b' shard 1.*worker_id=1") as freed:
                rt(stack)
            # _resident reuses the most recently released base, with a distinct Buffer.
            replacement = _resident(rt, (8, 4), worker_id=1)
            assert replacement.data_ptr == owner.data_ptr and replacement.buffer is not owner.buffer
            with pytest.raises(ValueError) as stale:
                rt(stack)
            assert str(stale.value) == str(freed.value)
            assert patched_setup["submit_dispatch"].call_count == 2
            new_view = rt.view_tensor(replacement, (4, 4), byte_offset=64, worker_id=1)
            rt(StackedDeviceTensor([first, new_view], (2, 4, 4), [0, 1]))

    def test_exact_parameter_and_stack_identity_without_retaining_inputs(self, patched_setup):
        info = _array_param("x", 1, [-1])
        with DistributedWorker(_fake_compiled([info], [])) as rt:
            shard = _resident(rt, (4,))
            stack = StackedDeviceTensor([shard], (1, 4), [0])
            bound = rt._bind_prepared_dispatch_arg(info, stack)
            _resident(rt, (4,))  # Unrelated allocations do not invalidate a live stack.
            with patch(
                "pypto.ir.compiled_program._validate_stacked_tensor", wraps=_validate_stacked_tensor
            ) as check:
                assert rt._bind_prepared_dispatch_arg(info, stack) is bound
                check.assert_not_called()
                equal_stack = StackedDeviceTensor([shard], (1, 4), [0])
                rt._bind_prepared_dispatch_arg(info, equal_stack)
                assert check.call_count == 1
                wrong = _array_param("x", 1, [5])
                for _ in range(2):  # A failed metadata check must never populate the cache.
                    with pytest.raises(TypeError, match="expects shape"):
                        rt._bind_prepared_dispatch_arg(wrong, equal_stack)
            ref = weakref.ref(equal_stack)
            del equal_stack, check
            gc.collect()
            assert ref() is None

    def test_cached_stack_still_requires_ready_worker(self, patched_setup):
        info = _array_param("x", 1, [4])
        with DistributedWorker(_fake_compiled([info], [])) as rt:
            stack = StackedDeviceTensor([_resident(rt, (4,))], (1, 4), [0])
            rt(stack)
            with patch.object(rt, "_closed", True), pytest.raises(RuntimeError, match="after close"):
                rt._bind_prepared_dispatch_arg(info, stack)

    def test_mpi_shards_always_check_ownership(self, patched_setup):
        info = _array_param("x", 1, [4])
        with DistributedWorker(_fake_compiled([info], [])) as rt:
            buf = SimpleNamespace(access="READWRITE")
            shard = DeviceTensor._from_mpi((4,), torch.float32, buf, 0, rt._mpi_tensor_owner)
            rt._mpi_tensors[id(buf)] = shard
            stack = StackedDeviceTensor([shard], (1, 4), [0])
            rt(stack)
            del rt._mpi_tensors[id(buf)]
            with pytest.raises(ValueError, match="MPI device tensor is not a live allocation"):
                rt(stack)


class TestDeviceMemoryApi:
    def test_pointer_reuse_old_tensor_cannot_free_new_allocation(self, patched_setup):
        old_buffer = _FakeBuffer(0xDEAD0000, 1024)
        new_buffer = _FakeBuffer(0xDEAD0000, 1024)
        worker = patched_setup["worker"]
        worker.alloc_child_tensor.side_effect = [old_buffer, new_buffer]
        rt = DistributedWorker(_fake_compiled([_param("a", [16, 16])], []))

        old = rt.alloc_tensor((16, 16), torch.float32)
        rt.free_tensor(old)
        new = rt.alloc_tensor((16, 16), torch.float32)
        assert isinstance(new, DeviceTensor)

        worker.free.reset_mock()
        with pytest.raises(ValueError, match="stale DeviceTensor"):
            rt.free_tensor(old)
        worker.free.assert_not_called()
        assert rt._buffer_for_ptr(new.data_ptr) is new_buffer

        rt.free_tensor(new)
        worker.free.assert_called_once_with(new_buffer)
        rt.close()

    def test_free_tensor_failure_retains_buffer_for_retry(self, patched_setup):
        rt = DistributedWorker(_fake_compiled([_param("a", [16, 16])], []))
        dev = rt.alloc_tensor((16, 16), torch.float32)
        assert isinstance(dev, DeviceTensor)
        worker = patched_setup["worker"]
        worker.free.side_effect = RuntimeError("admission failed")

        with pytest.raises(RuntimeError, match="admission failed"):
            rt.free_tensor(dev)
        assert (0, dev.data_ptr) in rt._owned_tensors
        assert rt._buffer_for_ptr(dev.data_ptr) is dev.buffer

        worker.free.side_effect = None
        rt.free_tensor(dev)
        assert (0, dev.data_ptr) not in rt._owned_tensors
        assert worker.free.call_count == 2
        rt.close()

    def test_copy_rejects_interior_pointer_with_precise_guidance(self, patched_setup):
        rt = DistributedWorker(_fake_compiled([_param("a", [16, 16])], []))
        ptr = rt.malloc(64)
        host = (ctypes.c_ubyte * 32)()
        with pytest.raises(ValueError, match="interior pointer"):
            rt.copy_to(ptr + 32, ctypes.addressof(host), 32)
        rt.free(ptr)
        rt.close()

    def test_copy_to_with_offset_writes_into_device_region(self, patched_setup):
        rt = DistributedWorker(_fake_compiled([_param("a", [16, 16])], []))
        ptr = rt.malloc(128)
        host = (ctypes.c_ubyte * 16)()
        for i in range(16):
            host[i] = i
        rt.copy_to(ptr, ctypes.addressof(host), 16, dst_offset=32)

        call_args = patched_setup["worker"].copy_to.call_args
        assert call_args.args[0] is rt._buffer_for_ptr(ptr)
        assert call_args.args[1] != host
        assert call_args.kwargs.get("dst_offset") == 32
        assert call_args.kwargs["nbytes"] == 16
        assert ctypes.string_at(call_args.args[1].base, 16) == ctypes.string_at(ctypes.addressof(host), 16)
        patched_setup["worker"].release_buffer.assert_called_once_with(call_args.args[1])
        rt.free(ptr)
        rt.close()

    def test_named_host_offsets_reuse_one_runtime_buffer(self, patched_setup):
        rt = DistributedWorker(_fake_compiled([_param("a", [16, 16])], []))
        ptr = rt.malloc(128)
        host = (ctypes.c_ubyte * 64)()
        host_ptr = ctypes.addressof(host)
        rt._inherited_host_spans = (((host_ptr, host_ptr + 64), False),)

        rt.copy_to(ptr, host_ptr, 16, dst_offset=4, src_offset=8)
        first_copy = patched_setup["worker"].copy_to.call_args
        rt.copy_to(ptr, host_ptr, 16, dst_offset=20, src_offset=24)
        second_copy = patched_setup["worker"].copy_to.call_args
        rt.copy_from(host_ptr + 40, ptr, 8)
        reverse_copy = patched_setup["worker"].copy_from.call_args

        first_host = first_copy.args[1]
        second_host = second_copy.args[1]
        reverse_host = reverse_copy.args[0]
        assert first_host.base == second_host.base == reverse_host.base == host_ptr
        assert first_host.nbytes == second_host.nbytes == reverse_host.nbytes == 64
        assert first_host is second_host is reverse_host
        assert (first_host.owner, first_host.buffer_id) == (second_host.owner, second_host.buffer_id)
        assert (first_host.owner, first_host.buffer_id) == (reverse_host.owner, reverse_host.buffer_id)
        assert first_host.access == second_host.access == reverse_host.access == "READWRITE"
        assert first_copy.kwargs["src_offset"] == 8
        assert second_copy.kwargs["src_offset"] == 24
        assert reverse_copy.kwargs["dst_offset"] == 40
        assert first_copy.kwargs["nbytes"] == second_copy.kwargs["nbytes"] == 16
        assert reverse_copy.kwargs["nbytes"] == 8

        rt.free(ptr)
        rt.close()

    def test_copy_to_with_offset_checks_parameters(self, patched_setup):
        rt = DistributedWorker(_fake_compiled([_param("a", [16, 16])], []))
        patched_setup["worker"].alloc_child_tensor.return_value = _FakeBuffer(0xDEAD0000, 64)
        ptr = rt.malloc(64)
        host = (ctypes.c_ubyte * 32)()
        bad_offset: Any = "0"

        with pytest.raises(ValueError, match="dst_offset must be a non-negative int"):
            rt.copy_to(ptr, ctypes.addressof(host), 16, dst_offset=-1)
        with pytest.raises(ValueError, match="dst_offset must be a non-negative int"):
            rt.copy_to(ptr, ctypes.addressof(host), 16, dst_offset=bad_offset)
        with pytest.raises(ValueError, match="src_offset must be a non-negative int"):
            rt.copy_to(ptr, ctypes.addressof(host), 16, src_offset=-1)
        with pytest.raises(ValueError, match="src_offset must be a non-negative int"):
            rt.copy_to(ptr, ctypes.addressof(host), 16, src_offset=bad_offset)
        with pytest.raises(ValueError, match="must be a positive int"):
            rt.copy_to(ptr, ctypes.addressof(host), 0, dst_offset=0)
        with pytest.raises(ValueError, match="must be a positive int"):
            rt.copy_to(ptr, ctypes.addressof(host), -1, dst_offset=0)
        with pytest.raises(ValueError, match="exceeds allocation size"):
            rt.copy_to(ptr, ctypes.addressof(host), 16, dst_offset=60)
        with pytest.raises(ValueError, match="interior pointer"):
            rt.copy_to(ptr + 32, ctypes.addressof(host), 16, dst_offset=0)

        rt.free(ptr)
        rt.close()

    def test_copy_to_with_offset_supports_non_default_worker_id(self, patched_setup):
        rt = DistributedWorker(_fake_compiled([_param("a", [16, 16])], []))
        ptr = rt.malloc(64, worker_id=1)
        host = (ctypes.c_ubyte * 16)()
        rt.copy_to(ptr, ctypes.addressof(host), 8, dst_offset=8, worker_id=1)

        call_args = patched_setup["worker"].copy_to.call_args
        assert call_args.args[0] is rt._buffer_for_ptr(ptr, worker_id=1)
        assert call_args.kwargs["dst_offset"] == 8

        with pytest.raises(ValueError, match="worker_id=0"):
            rt.copy_to(ptr, ctypes.addressof(host), 8, worker_id=0)
        rt.free(ptr, worker_id=1)
        rt.close()

    def test_copy_from_with_offset_reads_a_device_sub_range(self, patched_setup):
        """A staged D2H reads `src_offset` into `dst_host_ptr + dst_offset`."""
        rt = DistributedWorker(_fake_compiled([_param("a", [16, 16])], []))
        patched_setup["worker"].alloc_child_tensor.return_value = _FakeBuffer(0xDEAD0000, 128)
        ptr = rt.malloc(128)
        host = (ctypes.c_ubyte * 64)()

        def _fill(dst_buffer, _src, **_kwargs):
            ctypes.memset(int(dst_buffer.base), 0xAB, int(dst_buffer.nbytes))

        patched_setup["worker"].copy_from.side_effect = _fill
        rt.copy_from(ctypes.addressof(host), ptr, 16, dst_offset=8, src_offset=32)

        call_args = patched_setup["worker"].copy_from.call_args
        assert call_args.args[1] is rt._buffer_for_ptr(ptr)
        assert call_args.kwargs["src_offset"] == 32
        assert call_args.kwargs["nbytes"] == 16
        # dst_offset is resolved host-side for a staged copy, so the staging buffer starts at 0
        # and the payload lands at `dst_offset` in the caller's memory.
        assert bytes(host[:8]) == b"\x00" * 8
        assert bytes(host[8:24]) == b"\xab" * 16
        assert bytes(host[24:]) == b"\x00" * 40
        patched_setup["worker"].release_buffer.assert_called_once_with(call_args.args[0])
        rt.free(ptr)
        rt.close()

    def test_mailbox_copy_single_element_tensor(self, patched_setup, monkeypatch):
        native = patched_setup["worker"]
        source = torch.tensor([17], dtype=torch.int32)
        destination = torch.zeros_like(source)
        nbytes = source.element_size()
        memmove = ctypes.memmove

        def checked_memmove(dst, src, size):
            assert size == nbytes
            if native.copy_to.called:
                assert dst == destination.data_ptr()
            else:
                assert src == source.data_ptr()
            return memmove(dst, src, size)

        def read_back(dst, _src, **_kwargs):
            memmove(dst.base, source.data_ptr(), nbytes)

        monkeypatch.setattr(
            "pypto.runtime.distributed_runner.ctypes", SimpleNamespace(memmove=checked_memmove)
        )
        native.copy_from.side_effect = read_back
        with DistributedWorker(_fake_compiled([], []), l2_transport="mailbox") as rt:
            ptr = rt.malloc(nbytes * 2)
            try:
                rt.copy_to(ptr, source, nbytes)
                host_buffer = native.copy_to.call_args.args[1]
                assert ctypes.c_int32.from_address(host_buffer.base).value == 17

                rt.copy_from(destination, ptr, nbytes)
                torch.testing.assert_close(destination, source)
                with pytest.raises(ValueError, match="exceeds host tensor size"):
                    rt.copy_to(ptr, source, nbytes * 2)
                with pytest.raises(ValueError, match="exceeds host tensor size"):
                    rt.copy_from(destination, ptr, nbytes * 2)
            finally:
                rt.free(ptr)

    def test_copy_from_with_offset_checks_parameters(self, patched_setup):
        rt = DistributedWorker(_fake_compiled([_param("a", [16, 16])], []))
        patched_setup["worker"].alloc_child_tensor.return_value = _FakeBuffer(0xDEAD0000, 64)
        ptr = rt.malloc(64)
        host = (ctypes.c_ubyte * 32)()
        bad_offset: Any = "0"

        with pytest.raises(ValueError, match="dst_offset must be a non-negative int"):
            rt.copy_from(ctypes.addressof(host), ptr, 16, dst_offset=-1)
        with pytest.raises(ValueError, match="dst_offset must be a non-negative int"):
            rt.copy_from(ctypes.addressof(host), ptr, 16, dst_offset=bad_offset)
        with pytest.raises(ValueError, match="src_offset must be a non-negative int"):
            rt.copy_from(ctypes.addressof(host), ptr, 16, src_offset=-1)
        with pytest.raises(ValueError, match="src_offset must be a non-negative int"):
            rt.copy_from(ctypes.addressof(host), ptr, 16, src_offset=bad_offset)
        with pytest.raises(ValueError, match="must be a positive int"):
            rt.copy_from(ctypes.addressof(host), ptr, 0)
        with pytest.raises(ValueError, match="exceeds allocation size"):
            rt.copy_from(ctypes.addressof(host), ptr, 16, src_offset=60)
        with pytest.raises(ValueError, match="interior pointer"):
            rt.copy_from(ctypes.addressof(host), ptr + 32, 16)

        rt.free(ptr)
        rt.close()

    def test_copy_from_offsets_reach_a_named_span_without_a_second_buffer(self, patched_setup):
        """A named D2H applies the host offset within the span's one Buffer."""
        host = torch.zeros(16, 4, dtype=torch.float32).share_memory_()
        rt = DistributedWorker(
            _fake_compiled([_param("a", [4, 4])], []),
            inherited_host_tensors=[host],
        )
        dev = _resident(rt, (4, 4))

        rt.copy_from(host.data_ptr(), dev.data_ptr, 32, dst_offset=64, src_offset=16)

        call_args = patched_setup["worker"].copy_from.call_args
        named = call_args.args[0]
        assert (named.base, named.nbytes) == (host.data_ptr(), host.numel() * host.element_size())
        assert call_args.kwargs["dst_offset"] == 64
        assert call_args.kwargs["src_offset"] == 16
        assert call_args.kwargs["nbytes"] == 32
        patched_setup["worker"].create_buffer.assert_not_called()
        rt.close()

    def test_alloc_tensor_forwards_malloc_and_copy(self, patched_setup):
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        rt = DistributedWorker(compiled)
        # init must be a CPU, contiguous, shared-memory tensor (read by the
        # forked chip worker via the inherited mapping).
        host = torch.arange(256, dtype=torch.float32).view(16, 16).share_memory_()

        dev = rt.alloc_tensor((16, 16), torch.float32, init=host)

        assert isinstance(dev, DeviceTensor)
        assert dev.data_ptr == 0xDEAD0000
        assert dev.shape == (16, 16)
        child = patched_setup["worker"].alloc_child_tensor.return_value
        assert dev.buffer is child
        alloc_args = patched_setup["worker"].alloc_child_tensor.call_args.args
        assert alloc_args[:2] == (0, (16 * 16 * 4,))
        # PyPTO stages the raw host-pointer API through a self-describing host
        # Buffer because forked L3 children cannot dereference parent pointers.
        copy_args = patched_setup["worker"].copy_to.call_args.args
        assert copy_args[0] is child
        staging = copy_args[1]
        assert ctypes.string_at(staging.base, 16 * 16 * 4) == ctypes.string_at(host.data_ptr(), 16 * 16 * 4)
        patched_setup["worker"].release_buffer.assert_called_once_with(staging)
        rt.close()

    def test_alloc_tensor_accepts_ordinary_post_prepare_init(self, patched_setup):
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        rt = DistributedWorker(compiled)
        dev = rt.alloc_tensor((16, 16), torch.float32, init=torch.zeros(16, 16, dtype=torch.float32))
        assert dev.buffer is patched_setup["worker"].alloc_child_tensor.return_value
        patched_setup["worker"].copy_to.assert_called_once()
        rt.close()

    def test_alloc_tensor_rolls_back_on_copy_failure(self, patched_setup):
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        rt = DistributedWorker(compiled)
        patched_setup["worker"].copy_to.side_effect = RuntimeError("boom")
        host = torch.zeros(16, 16, dtype=torch.float32).share_memory_()

        with pytest.raises(RuntimeError, match="boom"):
            rt.alloc_tensor((16, 16), torch.float32, init=host)

        # malloc'd pointer is freed on the failure path.
        child = patched_setup["worker"].alloc_child_tensor.return_value
        patched_setup["worker"].free.assert_called_once_with(child)
        staging = patched_setup["worker"].copy_to.call_args.args[1]
        patched_setup["worker"].release_buffer.assert_called_once_with(staging)
        rt.close()

    def test_alloc_tensor_forwards_nonzero_worker_id(self, patched_setup):
        # A non-default worker_id is supported through alloc_child_tensor and
        # tracked under (worker_id, ptr) for per-worker auto-free.
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        rt = DistributedWorker(compiled)
        dev = rt.alloc_tensor((16, 16), torch.float32, worker_id=1)
        assert isinstance(dev, DeviceTensor)
        alloc_args = patched_setup["worker"].alloc_child_tensor.call_args.args
        assert alloc_args[:2] == (1, (16 * 16 * 4,))
        assert (1, dev.data_ptr) in rt._owned_tensors
        rt.free_tensor(dev, worker_id=1)
        patched_setup["worker"].free.assert_called_once_with(dev.buffer)
        rt.close()


def _compiled_2cards():
    compiled = _fake_compiled([_array_param("b", 2, [4, 4])], [])
    compiled._distributed_config = DistributedConfig(device_ids=[0, 1])
    return compiled


class TestAllocStackedTensor:
    """``alloc_stacked_tensor`` uploads each leading-dim shard to its worker once."""

    def test_identity_uploads_shard_per_worker(self, patched_setup):
        buffers = {0: _FakeBuffer(0xA000, 64), 1: _FakeBuffer(0xB000, 64)}
        _alloc_by_worker(patched_setup["worker"], buffers)
        rt = DistributedWorker(_compiled_2cards())
        host = torch.arange(2 * 4 * 4, dtype=torch.float32).view(2, 4, 4).share_memory_()

        stacked = rt.alloc_stacked_tensor(host)  # default worker_ids = range(2)

        assert stacked.full_shape == (2, 4, 4)
        assert stacked.worker_ids == (0, 1)
        assert tuple(s.shape for s in stacked.shards) == ((4, 4), (4, 4))
        worker = patched_setup["worker"]
        # shard 0 -> worker 0, shard 1 -> worker 1. The pairing is asserted; the order the
        # two uploads are issued in is not, because they now run concurrently.
        nbytes = 4 * 4 * 4
        allocs = worker.alloc_child_tensor.call_args_list
        assert sorted(call.args[:2] for call in allocs) == [(0, (nbytes,)), (1, (nbytes,))]
        assert sorted(call.args[0].base for call in worker.copy_to.call_args_list) == sorted(
            buffer.base for buffer in buffers.values()
        )
        # Tracked per (worker_id, ptr) for auto-free.
        assert (0, 0xA000) in rt._owned_tensors
        assert (1, 0xB000) in rt._owned_tensors
        rt.close()

    def test_registered_inherited_storage_uploads_without_shared_memory(self, patched_setup):
        buffers = {0: _FakeBuffer(0xA000, 64), 1: _FakeBuffer(0xB000, 64)}
        _alloc_by_worker(patched_setup["worker"], buffers)
        host = torch.arange(2 * 4 * 4, dtype=torch.float32).view(2, 4, 4)
        rt = DistributedWorker(_compiled_2cards(), inherited_host_tensors=[host])

        stacked = rt.alloc_stacked_tensor(host)

        assert stacked.worker_ids == (0, 1)
        worker = patched_setup["worker"]
        assert sorted(call.args[0].base for call in worker.copy_to.call_args_list) == sorted(
            buffer.base for buffer in buffers.values()
        )
        rt.close()

    def test_permuted_worker_ids_place_shards(self, patched_setup):
        buffers = {1: _FakeBuffer(0xA000, 64), 0: _FakeBuffer(0xB000, 64)}
        _alloc_by_worker(patched_setup["worker"], buffers)
        rt = DistributedWorker(_compiled_2cards())
        host = torch.zeros(2, 4, 4, dtype=torch.float32).share_memory_()

        stacked = rt.alloc_stacked_tensor(host, worker_ids=[1, 0])

        assert stacked.worker_ids == (1, 0)
        worker = patched_setup["worker"]
        nbytes = 4 * 4 * 4
        # shard 0 -> worker 1, shard 1 -> worker 0: the placement, not the issue order.
        allocs = worker.alloc_child_tensor.call_args_list
        assert sorted(call.args[:2] for call in allocs) == [(0, (nbytes,)), (1, (nbytes,))]
        assert (1, 0xA000) in rt._owned_tensors
        assert (0, 0xB000) in rt._owned_tensors
        rt.close()

    def test_free_stacked_tensor_releases_each_shard(self, patched_setup):
        buffers = {1: _FakeBuffer(0xA000, 64), 0: _FakeBuffer(0xB000, 64)}
        _alloc_by_worker(patched_setup["worker"], buffers)
        rt = DistributedWorker(_compiled_2cards())
        host = torch.zeros(2, 4, 4, dtype=torch.float32).share_memory_()
        stacked = rt.alloc_stacked_tensor(host, worker_ids=[1, 0])

        patched_setup["worker"].free.reset_mock()
        rt.free_stacked_tensor(stacked)

        worker = patched_setup["worker"]
        worker.free.assert_any_call(buffers[1])
        worker.free.assert_any_call(buffers[0])
        assert (1, 0xA000) not in rt._owned_tensors
        assert (0, 0xB000) not in rt._owned_tensors
        rt.close()

    def test_close_auto_frees_stacked_shards(self, patched_setup):
        buffers = {0: _FakeBuffer(0xA000, 64), 1: _FakeBuffer(0xB000, 64)}
        _alloc_by_worker(patched_setup["worker"], buffers)
        rt = DistributedWorker(_compiled_2cards())
        host = torch.zeros(2, 4, 4, dtype=torch.float32).share_memory_()
        rt.alloc_stacked_tensor(host)  # leak — close() must release both shards

        patched_setup["worker"].free.reset_mock()
        rt.close()
        worker = patched_setup["worker"]
        worker.free.assert_any_call(buffers[0])
        worker.free.assert_any_call(buffers[1])

    def test_worker_ids_out_of_range_rejected(self, patched_setup):
        rt = DistributedWorker(_compiled_2cards())
        host = torch.zeros(2, 4, 4, dtype=torch.float32).share_memory_()
        with pytest.raises(ValueError, match="out of range"):
            rt.alloc_stacked_tensor(host, worker_ids=[0, 5])
        rt.close()

    def test_empty_leading_dim_rejected(self, patched_setup):
        # B == 0 must fail cleanly (before any malloc), not build an empty
        # StackedDeviceTensor that IndexErrors on .dtype / __repr__.
        rt = DistributedWorker(_compiled_2cards())
        host = torch.zeros(0, 4, 4, dtype=torch.float32).share_memory_()
        with pytest.raises(ValueError, match="at least one shard"):
            rt.alloc_stacked_tensor(host)
        patched_setup["worker"].alloc_child_tensor.assert_not_called()
        rt.close()

    def test_worker_ids_length_mismatch_rejected(self, patched_setup):
        rt = DistributedWorker(_compiled_2cards())
        host = torch.zeros(2, 4, 4, dtype=torch.float32).share_memory_()
        with pytest.raises(ValueError, match="entries"):
            rt.alloc_stacked_tensor(host, worker_ids=[0])
        rt.close()

    def test_non_shared_host_is_staged_and_uploaded(self, patched_setup):
        patched_setup["worker"].alloc_child_tensor.side_effect = [
            _FakeBuffer(0xA000, 64),
            _FakeBuffer(0xB000, 64),
        ]
        rt = DistributedWorker(_compiled_2cards())
        host = torch.zeros(2, 4, 4, dtype=torch.float32)  # NOT shared

        stacked = rt.alloc_stacked_tensor(host)
        assert stacked.worker_ids == (0, 1)
        assert patched_setup["worker"].copy_to.call_count == 2
        rt.close()


class TestCopyStackedFrom:
    """``copy_stacked_from`` reads each resident shard back into host[i] (D2H)."""

    def _make_stacked(self, patched_setup, worker_ids=None):
        patched_setup["worker"].alloc_child_tensor.side_effect = [
            _FakeBuffer(0xA000, 64),
            _FakeBuffer(0xB000, 64),
        ]
        rt = DistributedWorker(_compiled_2cards())
        host = torch.zeros(2, 4, 4, dtype=torch.float32).share_memory_()
        stacked = rt.alloc_stacked_tensor(host, worker_ids=worker_ids)
        patched_setup["worker"].copy_from.reset_mock()
        patched_setup["worker"].release_buffer.reset_mock()
        return rt, stacked

    def test_reads_each_shard_back(self, patched_setup):
        rt, stacked = self._make_stacked(patched_setup)  # worker_ids == (0, 1)
        out = torch.zeros(2, 4, 4, dtype=torch.float32).share_memory_()

        rt.copy_stacked_from(stacked, out)

        worker = patched_setup["worker"]
        calls = worker.copy_from.call_args_list
        assert [call.args[1] for call in calls] == [stacked.shards[0].buffer, stacked.shards[1].buffer]
        assert all(isinstance(call.args[0], _FakeBuffer) for call in calls)
        assert worker.release_buffer.call_count == 2
        assert worker.copy_from.call_count == 2
        rt.close()

    def test_permuted_worker_ids(self, patched_setup):
        rt, stacked = self._make_stacked(patched_setup, worker_ids=[1, 0])
        out = torch.zeros(2, 4, 4, dtype=torch.float32).share_memory_()

        rt.copy_stacked_from(stacked, out)

        worker = patched_setup["worker"]
        # shard 0 resides on worker 1, shard 1 on worker 0.
        calls = worker.copy_from.call_args_list
        assert [call.args[1] for call in calls] == [stacked.shards[0].buffer, stacked.shards[1].buffer]
        rt.close()

    def test_shape_mismatch_rejected(self, patched_setup):
        rt, stacked = self._make_stacked(patched_setup)
        out = torch.zeros(3, 4, 4, dtype=torch.float32).share_memory_()
        with pytest.raises(ValueError, match="does not match stacked full_shape"):
            rt.copy_stacked_from(stacked, out)
        rt.close()

    def test_dtype_mismatch_rejected(self, patched_setup):
        rt, stacked = self._make_stacked(patched_setup)
        out = torch.zeros(2, 4, 4, dtype=torch.float16).share_memory_()
        with pytest.raises(ValueError, match="does not match stacked dtype"):
            rt.copy_stacked_from(stacked, out)
        rt.close()

    def test_non_shared_post_prepare_host_is_accepted(self, patched_setup):
        rt, stacked = self._make_stacked(patched_setup)
        out = torch.zeros(2, 4, 4, dtype=torch.float32)  # NOT shared
        rt.copy_stacked_from(stacked, out)
        assert patched_setup["worker"].copy_from.call_count == 2
        rt.close()

    def test_non_contiguous_host_rejected(self, patched_setup):
        rt, stacked = self._make_stacked(patched_setup)
        # Shared but transposed -> non-contiguous; still rejected.
        out = torch.zeros(2, 4, 4, dtype=torch.float32).share_memory_().transpose(1, 2)
        assert not out.is_contiguous()
        with pytest.raises(ValueError, match="CPU, contiguous"):
            rt.copy_stacked_from(stacked, out)
        rt.close()

    def test_wrong_type_rejected(self, patched_setup):
        rt, _stacked = self._make_stacked(patched_setup)
        out = torch.zeros(2, 4, 4, dtype=torch.float32).share_memory_()
        with pytest.raises(TypeError, match="expects a StackedDeviceTensor"):
            rt.copy_stacked_from(object(), out)  # type: ignore[arg-type]  # runtime guard under test
        rt.close()

    def test_after_close_raises(self, patched_setup):
        rt, stacked = self._make_stacked(patched_setup)
        out = torch.zeros(2, 4, 4, dtype=torch.float32).share_memory_()
        rt.close()
        with pytest.raises(RuntimeError, match="called after close"):
            rt.copy_stacked_from(stacked, out)


class TestLifecycle:
    def test_close_idempotent_and_closes_worker(self, patched_setup):
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        rt = DistributedWorker(compiled)
        rt.close()
        rt.close()  # second close is a no-op
        assert patched_setup["worker"].close.call_count == 1

    def test_close_retries_worker_cleanup_after_failure(self, patched_setup):
        compiled = _fake_compiled([_param("weight", [16, 16])], [])
        weight = torch.zeros(16, 16, dtype=torch.float32)
        rt = DistributedWorker(compiled, inherited_host_tensors=[weight])
        worker = patched_setup["worker"]
        worker.close.side_effect = [RuntimeError("worker close failed"), None]

        with pytest.raises(RuntimeError, match="worker close failed"):
            rt.close()

        assert rt._closed is True
        assert rt._close_complete is False
        assert rt._inherited_host_tensors == ()
        with pytest.raises(RuntimeError, match="after close"):
            rt(DeviceTensor(0x1000, (16, 16), torch.float32))

        rt.close()
        assert rt._close_complete is True
        rt.close()  # cleanup completed, so further calls are no-ops
        assert worker.close.call_count == 2

    def test_concurrent_close_runs_teardown_once(self, patched_setup):
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        rt = DistributedWorker(compiled)
        worker = patched_setup["worker"]
        close_started = threading.Event()
        allow_close = threading.Event()

        def worker_close() -> None:
            close_started.set()
            assert allow_close.wait(timeout=2)

        worker.close.side_effect = worker_close
        first = threading.Thread(target=rt.close)
        second = threading.Thread(target=rt.close)
        first.start()
        assert close_started.wait(timeout=2)
        second.start()
        second.join(timeout=2)
        assert not second.is_alive()
        worker.close.assert_called_once_with()

        allow_close.set()
        first.join(timeout=2)
        assert not first.is_alive()
        assert rt._close_complete is True

    def test_context_manager_closes(self, patched_setup):
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        with DistributedWorker(compiled) as rt:
            assert rt is not None
        assert patched_setup["worker"].close.call_count == 1

    def test_call_after_close_raises(self, patched_setup):
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        rt = DistributedWorker(compiled)
        rt.close()
        with pytest.raises(RuntimeError, match="after close"):
            rt(DeviceTensor(0x1000, (16, 16), torch.float32))


class TestCallbacks:
    @pytest.mark.parametrize("transport", [None, "mpi", "mailbox"])
    def test_callback_reaches_register(self, patched_setup, transport):
        m = patched_setup
        placeholder = object()

        def real(args):
            return None

        m["load_subs"].return_value = {"sample_and_prepare": placeholder}
        compiled = _fake_compiled([_param("a", [8, 8])], [])

        rt = DistributedWorker(compiled, callbacks={"sample_and_prepare": real}, l2_transport=transport)
        assert m["construct"].call_args.kwargs["l2_transport"] == transport

        # _register_callables(w, sub_worker_fns, chip_callables): arg[1] is the bound set.
        passed = m["register"].call_args.args[1]
        assert passed == {"sample_and_prepare": real}
        rt.close()

    def test_no_callback_passes_loaded_unchanged(self, patched_setup):
        m = patched_setup
        loaded = {"sample_and_prepare": object()}
        m["load_subs"].return_value = loaded
        compiled = _fake_compiled([_param("a", [8, 8])], [])

        rt = DistributedWorker(compiled)

        assert m["register"].call_args.args[1] == loaded
        assert m["construct"].call_args.kwargs["l2_transport"] is None
        rt.close()

    def test_callback_unknown_name_raises(self, patched_setup):
        m = patched_setup
        m["load_subs"].return_value = {"sample_and_prepare": object()}
        compiled = _fake_compiled([_param("a", [8, 8])], [])

        with pytest.raises(ValueError, match="not sub-workers"):
            DistributedWorker(compiled, callbacks={"typo": lambda args: None})

    def test_missing_required_callback_raises(self, patched_setup):
        m = patched_setup
        m["load_subs"].return_value = {"sample": object()}
        m["load_required"].return_value = {"sample"}
        compiled = _fake_compiled([_param("a", [8, 8])], [])

        with pytest.raises(ValueError, match="runtime-bound callbacks"):
            DistributedWorker(compiled)  # abstract SubWorker not supplied

    def test_deprecated_alias_warns_and_binds(self, patched_setup):
        m = patched_setup

        def real(args):
            return None

        m["load_subs"].return_value = {"sample_and_prepare": object()}
        compiled = _fake_compiled([_param("a", [8, 8])], [])

        with pytest.warns(DeprecationWarning, match="sub_worker_overrides is deprecated"):
            rt = DistributedWorker(compiled, sub_worker_overrides={"sample_and_prepare": real})

        assert m["register"].call_args.args[1] == {"sample_and_prepare": real}
        assert m["construct"].call_args.kwargs["l2_transport"] is None
        rt.close()


class TestBindSubWorkers:
    def test_none_callbacks_returns_equal_set(self):
        from pypto.runtime.distributed_runner import _bind_sub_workers  # noqa: PLC0415

        loaded = {"a": object()}
        assert _bind_sub_workers(loaded, None, set()) == loaded
        assert _bind_sub_workers(loaded, {}, set()) == loaded

    def test_valid_callback_replaces(self):
        from pypto.runtime.distributed_runner import _bind_sub_workers  # noqa: PLC0415

        placeholder, other = object(), object()

        def real(args):
            return None

        loaded = {"a": placeholder, "b": other}
        bound = _bind_sub_workers(loaded, {"a": real}, set())
        assert bound == {"a": real, "b": other}

    def test_unknown_name_raises_listing_available(self):
        from pypto.runtime.distributed_runner import _bind_sub_workers  # noqa: PLC0415

        with pytest.raises(ValueError, match=r"not sub-workers.*Available sub-workers"):
            _bind_sub_workers({"a": object()}, {"b": lambda args: None}, set())

    def test_missing_required_raises(self):
        from pypto.runtime.distributed_runner import _bind_sub_workers  # noqa: PLC0415

        with pytest.raises(ValueError, match="runtime-bound callbacks"):
            _bind_sub_workers({"sample": object()}, None, {"sample"})

    def test_bad_arity_callback_rejected(self):
        from pypto.runtime.distributed_runner import _bind_sub_workers  # noqa: PLC0415

        with pytest.raises(TypeError, match="single positional"):
            _bind_sub_workers({"a": object()}, {"a": lambda: None}, set())


class TestOneShotRegression:
    """The one-shot _execute_distributed path still works after helper extraction."""

    def test_one_shot_setup_dispatch_close(self, patched_setup):
        from pypto.runtime.distributed_runner import _execute_distributed  # noqa: PLC0415

        compiled = _fake_compiled([_param("a", [8, 8]), _param("b", [8, 8])], [])
        a = torch.zeros(8, 8, dtype=torch.float32)
        b = torch.zeros(8, 8, dtype=torch.float32)

        _execute_distributed(compiled, [a, b])

        patched_setup["assemble"].assert_called_once()
        patched_setup["construct"].assert_called_once()
        patched_setup["worker"].init.assert_called_once()
        patched_setup["dispatch"].assert_called_once()
        patched_setup["worker"].close.assert_called_once()

    @pytest.mark.parametrize(
        ("dtype", "torch_dtype", "value"),
        [
            (DataType.INT32, torch.int32, 7),
            (DataType.FP32, torch.float32, 1.25),
            (DataType.BOOL, torch.bool, False),
        ],
    )
    def test_one_shot_prebinds_only_tensor_parameters(self, patched_setup, dtype, torch_dtype, value):
        from pypto.runtime.distributed_runner import _execute_distributed  # noqa: PLC0415

        scalar = _ParamInfo(name="n", direction=ParamDirection.In, shape=None, dtype=dtype)
        compiled = _fake_compiled([_param("x", [4]), scalar], [])
        x = torch.zeros(4)
        # The one-shot API carries scalar values in typed, zero-dimensional CPU tensors.
        n = torch.tensor(value, dtype=torch_dtype)
        with patch.object(tensor_arg, "make_tensor_arg") as bind:
            _execute_distributed(compiled, [x, n])

        bind.assert_called_once_with(patched_setup["worker"], x)
        bound = patched_setup["dispatch"].call_args.args[2]
        assert bound["x"] is bind.return_value
        assert type(bound["n"]) is type(value)
        assert bound["n"] == value
        assert x.is_shared()
        assert not n.is_shared()

    def test_one_shot_rejects_vector_for_scalar_parameter(self, patched_setup):
        from pypto.runtime.distributed_runner import _execute_distributed  # noqa: PLC0415

        scalar = _ParamInfo(name="n", direction=ParamDirection.In, shape=None, dtype=DataType.INT32)
        compiled = _fake_compiled([scalar], [])
        # Even a one-element vector supports .item(), but it is not a scalar carrier.
        with pytest.raises(ValueError, match="Parameter 'n'.*zero-dimensional"):
            _execute_distributed(compiled, [torch.tensor([7], dtype=torch.int32)])
        patched_setup["construct"].assert_not_called()

    def test_one_shot_rejects_resident_tensor_before_setup(self, patched_setup):
        from pypto.runtime.distributed_runner import _execute_distributed  # noqa: PLC0415

        compiled = _fake_compiled([_param("a", [8, 8])], [])
        with pytest.raises(TypeError, match=r"same prepared DistributedWorker"):
            _execute_distributed(compiled, [DeviceTensor(0x1000, (8, 8), torch.float32)])
        patched_setup["assemble"].assert_not_called()

    def test_one_shot_chip_sdma_allows_default_transport(self, patched_setup):
        from pypto.runtime.distributed_runner import _execute_distributed  # noqa: PLC0415

        patched_setup["assemble"].return_value = ({"chip_orch": object()}, "rt_name", True)
        compiled = _fake_compiled([_param("a", [8, 8])], [])

        _execute_distributed(compiled, [torch.zeros(8, 8, dtype=torch.float32)])

        assert patched_setup["construct"].call_args.kwargs["l2_transport"] is None

    def test_one_shot_retries_incomplete_worker_cleanup(self, patched_setup):
        from pypto.runtime.distributed_runner import _execute_distributed  # noqa: PLC0415

        worker = patched_setup["worker"]
        worker.close.side_effect = [RuntimeError("cleanup pending"), None]
        compiled = _fake_compiled([_param("a", [8, 8])], [])

        _execute_distributed(compiled, [torch.zeros(8, 8, dtype=torch.float32)])

        assert worker.close.call_count == 2


class TestWorkerConstruction:
    @pytest.fixture
    def worker_cls(self, monkeypatch, fake_worker_spec):
        factory = MagicMock(name="simpler.Worker", return_value=SimpleNamespace())
        module = SimpleNamespace(Worker=factory, WorkerSpec=fake_worker_spec)
        monkeypatch.setitem(sys.modules, "simpler.worker", module)
        monkeypatch.setitem(sys.modules, "_task_interface", SimpleNamespace())
        return factory

    @pytest.mark.parametrize("native_mpi", [False, True])
    @pytest.mark.parametrize("has_mpi4py", [False, True])
    @pytest.mark.parametrize("host", ["linux", "darwin"])
    def test_selects_transport_for_installed_binding(
        self, monkeypatch, worker_cls, native_mpi, has_mpi4py, host
    ):
        monkeypatch.setattr(sys, "platform", host)
        binding = SimpleNamespace(_MpiDirectProgress=object()) if native_mpi else SimpleNamespace()
        monkeypatch.setitem(sys.modules, "_task_interface", binding)
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if has_mpi4py else None)
        use_mpi = host == "linux" and native_mpi and has_mpi4py
        for runtime, num_sub in (
            ("tensormap_and_ringbuffer", 0),
            ("tensormap_and_ringbuffer", 1),
            ("host_build_graph", 0),
        ):
            worker = _construct_worker(DistributedConfig(device_ids=[0]), "a2a3", runtime, num_sub)
            assert worker_cls.call_args.kwargs["transport"] == ("mpi" if use_mpi else "mailbox")
            spec = worker_cls.call_args.args[0]
            assert spec.level == 3
            assert [c.kind for c in spec.children] == ["worker"] + ["sub"] * num_sub
            assert getattr(worker, "_pypto_uses_direct_mpi", False) is use_mpi

        dc = DistributedConfig(device_ids=[0])
        _construct_worker(dc, "a2a3", "host_build_graph", 1, l2_transport="mailbox")
        assert worker_cls.call_args.kwargs["transport"] == "mailbox"
        if use_mpi:
            _construct_worker(dc, "a2a3", "host_build_graph", 1, l2_transport="mpi")
            assert worker_cls.call_args.kwargs["transport"] == "mpi"
        else:
            with pytest.raises(ValueError, match="MPI-enabled Simpler"):
                _construct_worker(dc, "a2a3", "host_build_graph", 1, l2_transport="mpi")

    @pytest.mark.parametrize(
        ("platform", "runtime"), [("a2a3", "tensormap_and_ringbuffer"), ("a5", "host_build_graph")]
    )
    def test_transport_uses_runtime_managed_sdma(
        self, monkeypatch, worker_cls, fake_worker_spec, platform, runtime
    ):
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setitem(sys.modules, "_task_interface", SimpleNamespace(_MpiDirectProgress=object()))
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
        dc = DistributedConfig(device_ids=[0, 1])

        _construct_worker(dc, platform, runtime, 0)

        devices = [fake_worker_spec(2, device_id=0), fake_worker_spec(2, device_id=1)]
        worker_cls.assert_called_once_with(
            fake_worker_spec(3, children=devices),
            transport="mpi" if platform == "a2a3" else "mailbox",
            platform=platform,
            runtime=runtime,
            disable_pgo=False,
        )

    def test_forwards_disable_pgo_to_simpler_worker(self, worker_cls):
        _construct_worker(DistributedConfig(device_ids=[0]), "a5", "host_build_graph", 0, disable_pgo=True)
        assert worker_cls.call_args.kwargs["disable_pgo"] is True

    def test_forwards_startup_timeout_to_simpler_worker(self, worker_cls, fake_worker_spec):
        # Device order determines rank assignment. Additional CPU workers follow the devices.
        dc = DistributedConfig(device_ids=[4, 1])
        _construct_worker(
            dc,
            "a2a3",
            "tensormap_and_ringbuffer",
            3,
            startup_timeout_s=1800.0,
        )

        devices = [fake_worker_spec(2, device_id=4), fake_worker_spec(2, device_id=1)]
        subs = [fake_worker_spec(kind="sub") for _ in range(3)]
        worker_cls.assert_called_once_with(
            fake_worker_spec(3, children=[*devices, *subs]),
            transport="mailbox",
            platform="a2a3",
            runtime="tensormap_and_ringbuffer",
            disable_pgo=False,
            startup_timeout_s=1800.0,
        )

    @pytest.mark.parametrize(
        "startup_timeout_s",
        [0.0, -1.0, float("inf"), float("-inf"), float("nan")],
    )
    def test_rejects_invalid_startup_timeout_before_worker_construction(self, worker_cls, startup_timeout_s):
        dc = DistributedConfig(device_ids=[0, 1])

        with pytest.raises(ValueError, match="positive finite"):
            _construct_worker(
                dc,
                "a2a3",
                "tensormap_and_ringbuffer",
                3,
                startup_timeout_s=startup_timeout_s,
            )

        worker_cls.assert_not_called()

    def test_distributed_worker_rejects_unsupported_transport(self, patched_setup):
        compiled = _fake_compiled([], [])

        with pytest.raises(ValueError, match=r"l2_transport must be None, 'mailbox' or 'mpi', got 'mpich'"):
            DistributedWorker(compiled, l2_transport="mpich")

        patched_setup["construct"].assert_not_called()

    def test_distributed_worker_forwards_startup_timeout(self, patched_setup):
        compiled = _fake_compiled([_param("a", [8, 8])], [])

        rt = DistributedWorker(compiled, startup_timeout_s=1800.0)

        assert patched_setup["construct"].call_args.kwargs["startup_timeout_s"] == 1800.0
        rt.close()

    @pytest.mark.parametrize(
        ("array", "spmd", "transport"),
        [
            pytest.param(True, False, None, id="array-loop"),
            pytest.param(False, True, None, id="dense-spmd"),
            pytest.param(True, True, None, id="array-spmd"),
            pytest.param(True, True, "mailbox", id="explicit-mailbox"),
        ],
    )
    def test_prepare_array_and_spmd_transport(self, patched_setup, monkeypatch, array, spmd, transport):
        monkeypatch.setattr(sys, "platform", "linux")
        param = _array_param("x", 2, [8]) if array else _param("x", [2, 8])
        compiled = _fake_compiled([param], [])
        compiled._distributed_config = DistributedConfig(device_ids=[0, 1])
        patched_setup["assemble"].return_value = ({"chip": object()}, "tensormap_and_ringbuffer", False)
        patched_setup["load_entry"].return_value = (SimpleNamespace(_requires_group_task_args=spmd), None)

        with DistributedWorker(compiled, l2_transport=transport):
            assert patched_setup["construct"].call_args.kwargs["l2_transport"] == transport

    def test_one_shot_spmd_uses_default_transport(self, patched_setup):
        from pypto.runtime.distributed_runner import _execute_distributed  # noqa: PLC0415

        compiled = _fake_compiled([_param("x", [2, 8])], [])
        compiled._distributed_config = DistributedConfig(device_ids=[0, 1])
        patched_setup["assemble"].return_value = ({"chip": object()}, "tensormap_and_ringbuffer", False)
        patched_setup["load_entry"].return_value = (SimpleNamespace(_requires_group_task_args=True), None)

        _execute_distributed(compiled, [torch.zeros(2, 8)])

        assert patched_setup["construct"].call_args.kwargs["l2_transport"] is None

    def test_inherited_host_tensors_require_mailbox(self, patched_setup):
        compiled = _fake_compiled([], [])
        inherited = [torch.zeros(4).share_memory_()]
        with DistributedWorker(compiled, inherited_host_tensors=inherited):
            assert patched_setup["construct"].call_args.kwargs["l2_transport"] == "mailbox"
        with pytest.raises(ValueError, match="inherited_host_tensors"):
            DistributedWorker(compiled, l2_transport="mpi", inherited_host_tensors=inherited)
        patched_setup["construct"].assert_called_once()

    def test_prepare_sdma_flag_does_not_force_mailbox(self, patched_setup):
        from pypto.ir import DistributedCompiledProgram  # noqa: PLC0415

        compiled = _fake_compiled([], [])
        compiled.platform = "a2a3"
        patched_setup["assemble"].return_value = ({"chip": object()}, "tensormap_and_ringbuffer", False)

        with DistributedCompiledProgram.prepare(compiled, enable_sdma=True):
            options = patched_setup["construct"].call_args.kwargs
            assert "enable_sdma" not in options
            assert options["l2_transport"] is None

    def test_prepare_disables_calendar_pgo_for_worker(self, patched_setup):
        from pypto.ir import DistributedCompiledProgram  # noqa: PLC0415

        compiled = _fake_compiled([], [])
        compiled.platform = "a5sim"
        patched_setup["assemble"].return_value = ({"chip": object()}, "host_build_graph", False)
        with DistributedCompiledProgram.prepare(compiled, disable_pgo=True):
            assert patched_setup["construct"].call_args.kwargs["disable_pgo"] is True

    def test_prepare_disables_calendar_pgo_by_chip_name(self, patched_setup):
        from pypto.ir import DistributedCompiledProgram  # noqa: PLC0415

        primary, extra = _fake_compiled([], []), _fake_compiled([], [])
        primary.platform = extra.platform = "a5sim"
        first, second, third, fourth = object(), object(), object(), object()
        patched_setup["assemble"].side_effect = [
            ({"shared": first, "other": second}, "host_build_graph", False),
            ({"shared": third, "decode": fourth}, "host_build_graph", False),
        ]
        patched_setup["register"].side_effect = _register_callables
        worker = patched_setup["worker"]
        with DistributedCompiledProgram.prepare(
            primary, extra_compiled=[extra], disable_pgo_for=["shared", "decode"]
        ):
            assert patched_setup["construct"].call_args.kwargs["disable_pgo"] is False
            assert worker.register.call_args_list == [
                call(first, disable_pgo=True),
                call(second),
                call(third, disable_pgo=True),
                call(fourth, disable_pgo=True),
            ]

    def test_disable_pgo_only_applies_to_chips(self):
        worker = MagicMock()
        callback, chip = object(), object()
        variant = object()
        _register_callables(
            worker, {"f": callback}, {"f": chip, "f$inout$1": variant}, disable_pgo_for=frozenset({"f"})
        )
        assert worker.register.call_args_list == [
            call(callback, kind="sub"),
            call(chip, disable_pgo=True),
            call(variant, disable_pgo=True),
        ]

    @pytest.mark.parametrize(
        ("names", "error"), [("chip", TypeError), ([42], TypeError), (["unknown"], ValueError)]
    )
    def test_prepare_rejects_invalid_chip_names_before_startup(self, patched_setup, names, error):
        compiled = _fake_compiled([], [])
        compiled.platform = "a5sim"
        patched_setup["assemble"].return_value = ({"chip": object()}, "host_build_graph", False)
        with pytest.raises(error, match="disable_pgo_for"):
            DistributedWorker(compiled, disable_pgo_for=names)
        patched_setup["construct"].assert_not_called()

    @pytest.mark.parametrize("options", [{"disable_pgo": True}, {"disable_pgo_for": ["chip_orch"]}])
    def test_disable_pgo_requires_a5_hbg(self, patched_setup, options):
        with pytest.raises(ValueError, match="A5 host_build_graph"):
            DistributedWorker(_fake_compiled([], []), **options)
        patched_setup["construct"].assert_not_called()

    @pytest.mark.parametrize("one_shot", [False, True], ids=["prepare", "one-shot"])
    @pytest.mark.parametrize("peer", [False, True], ids=["local", "mapped-peer"])
    def test_internal_host_domain_sdma_without_prefetch(self, patched_setup, one_shot, peer):
        from pypto.runtime.distributed_runner import _execute_distributed  # noqa: PLC0415

        compiled = _fake_compiled([], [])
        compiled.platform = "a2a3"
        patched_setup["assemble"].return_value = ({"chip": object()}, "tensormap_and_ringbuffer", False)
        entry = SimpleNamespace(_requires_host_domain=True, _has_internal_domains=True)
        if peer:
            entry._requires_sdma = True
        patched_setup["load_entry"].return_value = (entry, None)

        if one_shot:
            _execute_distributed(compiled, [])
        else:
            # Host peer access on the second program must still permit a shared MPI worker.
            first = _fake_compiled([], [])
            first.platform = compiled.platform
            patched_setup["load_entry"].side_effect = [(SimpleNamespace(), None), (entry, None)]
            with DistributedWorker([first, compiled]):
                assert patched_setup["construct"].call_args.kwargs["l2_transport"] is None
        assert "enable_sdma" not in patched_setup["construct"].call_args.kwargs

    @pytest.mark.parametrize("one_shot", [False, True], ids=["prepare", "one-shot"])
    def test_mpi_startup_error_preserves_cause_and_suggests_mailbox(self, patched_setup, one_shot):
        from pypto.runtime.distributed_runner import _execute_distributed  # noqa: PLC0415

        native = patched_setup["worker"]
        native._pypto_uses_direct_mpi = True
        failure = ModuleNotFoundError("No module named 'mpi4py'")
        native.init.side_effect = failure
        compiled = _fake_compiled([_param("a", [8, 8])], [])

        with pytest.raises(RuntimeError, match="Could not start L3 Direct MPI") as error:
            if one_shot:
                _execute_distributed(compiled, [torch.zeros(8, 8)])
            else:
                DistributedWorker(compiled)

        assert str(failure) in str(error.value)
        assert 'compiled.prepare(l2_transport="mailbox")' in str(error.value)
        assert error.value.__cause__ is failure
        native.init.assert_called_once()
        native.close.assert_called_once()
        patched_setup["dispatch"].assert_not_called()

    def test_failure_preserves_primary_error_when_cleanup_retry_fails(self, patched_setup, caplog):
        worker = patched_setup["worker"]
        worker.init.side_effect = RuntimeError("init failed")
        worker.close.side_effect = [
            RuntimeError("cleanup pending"),
            RuntimeError("cleanup still pending"),
        ]
        compiled = _fake_compiled([_param("a", [8, 8])], [])

        with pytest.raises(RuntimeError, match="init failed"):
            DistributedWorker(compiled)

        assert worker.close.call_count == 2
        assert "Worker cleanup was interrupted or still failed after one retry" in caplog.text

    def test_interrupted_failure_still_retries_cleanup_and_preserves_primary(self, patched_setup, caplog):
        worker = patched_setup["worker"]
        worker.init.side_effect = KeyboardInterrupt("init interrupted")
        worker.close.side_effect = [KeyboardInterrupt("cleanup interrupted"), None]
        compiled = _fake_compiled([_param("a", [8, 8])], [])

        with pytest.raises(KeyboardInterrupt, match="init interrupted"):
            DistributedWorker(compiled)

        assert worker.close.call_count == 2
        assert "Worker cleanup was interrupted or still failed after one retry" in caplog.text


class TestExplicitDispatchAPI:
    """The new ``run`` / ``register`` surface that mirrors ChipWorker.

    DistributedWorker.run() and ``__call__`` are blocking submit/result
    compositions. register() returns a :class:`RegistrationHandle` whose call
    delegates to run().
    """

    def test_run_delegates_to_call(self, patched_setup):
        from pypto.runtime import RegistrationHandle  # noqa: PLC0415

        compiled = _fake_compiled([_param("a", [4]), _param("b", [4])], [])
        rt = DistributedWorker(compiled)

        a = torch.zeros(4).share_memory_()
        b = torch.zeros(4).share_memory_()
        rt.run(compiled, a, b)
        patched_setup["submit_dispatch"].assert_called_once()

        # register() returns a usable handle.
        rt2 = DistributedWorker(compiled)
        h = rt2.register(compiled)
        assert isinstance(h, RegistrationHandle)
        assert h.compiled is compiled
        rt.close()
        rt2.close()

    def test_run_rejects_unregistered_compiled(self, patched_setup):
        compiled_a = _fake_compiled([_param("a", [4])], [])
        compiled_b = _fake_compiled([_param("a", [4])], [])
        rt = DistributedWorker(compiled_a)
        a = torch.zeros(4).share_memory_()
        with pytest.raises(ValueError, match="registered when this worker"):
            rt.run(compiled_b, a)
        rt.close()

    def test_register_rejects_unregistered_compiled(self, patched_setup):
        compiled_a = _fake_compiled([_param("a", [4])], [])
        compiled_b = _fake_compiled([_param("a", [4])], [])
        rt = DistributedWorker(compiled_a)
        with pytest.raises(ValueError, match="registered when this worker"):
            rt.register(compiled_b)
        rt.close()

    def test_register_rejects_after_close(self, patched_setup):
        """register() after close() must raise; mirrors ChipWorker behaviour."""
        compiled = _fake_compiled([_param("a", [4])], [])
        rt = DistributedWorker(compiled)
        rt.close()
        with pytest.raises(RuntimeError, match="register"):
            rt.register(compiled)

    def test_handle_call_dispatches(self, patched_setup):
        compiled = _fake_compiled([_param("a", [4]), _param("b", [4])], [])
        rt = DistributedWorker(compiled)
        a = torch.zeros(4).share_memory_()
        b = torch.zeros(4).share_memory_()

        h = rt.register(compiled)
        patched_setup["submit_dispatch"].reset_mock()
        h(a, b)
        patched_setup["submit_dispatch"].assert_called_once()
        rt.close()

    def test_close_marks_handle_closed(self, patched_setup):
        compiled = _fake_compiled([_param("a", [4])], [])
        rt = DistributedWorker(compiled)
        h = rt.register(compiled)
        assert h.closed is False
        rt.close()
        assert h.closed is True

    def test_close_auto_frees_owned_device_tensors(self, patched_setup):
        """alloc_tensor on DistributedWorker is also tracked through the ABC."""
        compiled = _fake_compiled([_param("a", [4])], [])
        rt = DistributedWorker(compiled)

        # alloc_tensor goes through Worker ABC -> records in _owned_tensors.
        host = torch.zeros(4, dtype=torch.float32).share_memory_()
        t = rt.alloc_tensor((4,), torch.float32, init=host)
        assert isinstance(t, DeviceTensor)
        assert (0, t.data_ptr) in rt._owned_tensors

        # Spy on Simpler's public free so we can assert close drove auto-free.
        worker = patched_setup["worker"]
        worker.free.reset_mock()
        rt.close()
        assert worker.free.called


class TestLoadOrchEntry:
    """Entry resolution in ``_load_orch_entry`` (issue #1678).

    The dispatch entry is the unique module-level function tagged with the
    ``_pypto_distributed_entry`` marker — resolution must not depend on the
    function's Python name nor fall back to scanning callables by name.
    """

    @staticmethod
    def _write_orch(tmp_path, src: str):
        orch_dir = tmp_path / "orchestration"
        orch_dir.mkdir()
        (orch_dir / "host_orch.py").write_text(src)
        return tmp_path

    def test_resolves_marked_function_not_imported_class(self, tmp_path):
        """Resolution follows the marker, never an alphabetically-earlier import
        such as ``CommBufferSpec`` (the original failure mode of issue #1678)."""
        from pypto.runtime.distributed_runner import _load_orch_entry  # noqa: PLC0415

        root = self._write_orch(
            tmp_path,
            "class CommBufferSpec:\n"
            "    def __init__(self, **kw):\n"
            "        raise AssertionError('wrong callable resolved')\n\n\n"
            "def moe_ep_l3(orch, _args, config, **kw):\n"
            "    return 'ok'\n\n\n"
            "moe_ep_l3._pypto_distributed_entry = True\n",
        )
        entry_fn, alloc_fn = _load_orch_entry(root)
        assert entry_fn.__name__ == "moe_ep_l3"
        assert alloc_fn is None

    @pytest.mark.parametrize("initialized", [False, True])
    def test_host_capabilities_checked_at_load_not_dispatch(self, tmp_path, monkeypatch, initialized):
        from pypto.runtime.distributed_runner import _load_orch_entry  # noqa: PLC0415

        orch_type = object()
        runtime = ModuleType("simpler.orchestrator")
        setattr(runtime, "Orchestrator", orch_type)
        monkeypatch.setitem(sys.modules, "simpler.orchestrator", runtime)
        root = self._write_orch(
            tmp_path,
            "def host(orch, args, config, **kw):\n    return 'ok'\n"
            "host._pypto_distributed_entry = True\n"
            "host._requires_host_domain = True\n"
            f"host._window_source_keys = {('table',) if initialized else ()!r}\n",
        )
        with patch("pypto.runtime.distributed_runner.validate_host_domain_runtime") as check:
            entry, _ = _load_orch_entry(root)
            check.assert_called_once_with(orch_type, initialized=initialized)
            for _ in range(3):
                assert entry(None, None, None) == "ok"
            assert check.call_count == 1

    def test_allocates_shared_scratch_from_intermediate_specs(self, tmp_path):
        from pypto.runtime.distributed_runner import _load_orch_entry  # noqa: PLC0415

        root = self._write_orch(
            tmp_path,
            "def host_orch(orch, _args, config, **kw):\n"
            "    return 'ok'\n\n\n"
            "host_orch._pypto_distributed_entry = True\n\n\n"
            "def _intermediate_specs():\n"
            "    yield 'scratch', (4,), 'int32'\n",
        )
        entry_fn, alloc_fn = _load_orch_entry(root)
        assert entry_fn.__name__ == "host_orch"
        assert alloc_fn is not None
        tensors = {}
        alloc_fn(tensors)
        assert set(tensors) == {"scratch"}
        scratch = tensors["scratch"]
        assert scratch.is_shared()
        torch.testing.assert_close(scratch, torch.zeros(4, dtype=torch.int32))

    def test_no_marker_raises(self, tmp_path):
        from pypto.runtime.distributed_runner import _load_orch_entry  # noqa: PLC0415

        root = self._write_orch(
            tmp_path,
            "def moe_ep_l3(orch, _args, config, **kw):\n    return 'ok'\n",
        )
        with pytest.raises(RuntimeError, match="exactly one entry function"):
            _load_orch_entry(root)

    def test_multiple_markers_raise(self, tmp_path):
        from pypto.runtime.distributed_runner import _load_orch_entry  # noqa: PLC0415

        root = self._write_orch(
            tmp_path,
            "def a(orch, _args, config, **kw):\n    return 'a'\n\n\n"
            "def b(orch, _args, config, **kw):\n    return 'b'\n\n\n"
            "a._pypto_distributed_entry = True\n"
            "b._pypto_distributed_entry = True\n",
        )
        with pytest.raises(RuntimeError, match="exactly one entry function"):
            _load_orch_entry(root)


class TestMultiProgram:
    """Multiple compatible programs share one L3 worker (issue #1698).

    Each program registers its own callables/entry/state; dispatch selects the
    program via ``run(compiled, ...)``. The shared worker is constructed and
    init()'d exactly once across all programs.
    """

    def test_prepares_multiple_programs_on_one_worker(self, patched_setup):
        m = patched_setup
        prog_a = _fake_compiled([_param("a", [4])], [])
        prog_b = _fake_compiled([_param("b", [8])], [])

        rt = DistributedWorker([prog_a, prog_b])

        # One worker, init()'d once; per-program setup ran twice.
        m["construct"].assert_called_once()
        m["worker"].init.assert_called_once()
        assert m["assemble"].call_count == 2
        assert m["load_entry"].call_count == 2
        assert m["register"].call_count == 2
        # Both programs are dispatchable; the first is primary.
        assert set(rt._states) == {prog_a, prog_b}
        assert rt._compiled is prog_a
        rt.close()

    def test_run_selects_program_state(self, patched_setup):
        m = patched_setup
        # Distinct entry_fns per program so we can prove dispatch picks the
        # selected program's state, not the primary's.
        entry_a, entry_b = MagicMock(name="entry_a"), MagicMock(name="entry_b")
        m["load_entry"].side_effect = [(entry_a, None), (entry_b, None)]
        prog_a = _fake_compiled([_param("a", [4])], [])
        prog_b = _fake_compiled([_param("b", [8])], [])
        rt = DistributedWorker([prog_a, prog_b])

        a = torch.zeros(4).share_memory_()
        b = torch.zeros(8).share_memory_()

        rt.run(prog_b, b)
        assert m["submit_dispatch"].call_args.args[1] is entry_b
        rt.run(prog_a, a)
        assert m["submit_dispatch"].call_args.args[1] is entry_a
        rt.close()

    def test_unregister_releases_only_the_removed_programs_host_views(self, patched_setup):
        prog_a = _fake_compiled([_param("a", [4])], [])
        prog_b = _fake_compiled([_param("b", [4])], [])
        x = torch.zeros(4).share_memory_()
        submit = patched_setup["submit_dispatch"]
        with DistributedWorker([prog_a, prog_b]) as rt:
            rt.run(prog_a, x)
            handle = rt.submit(prog_b, x)
            view_b = submit.call_args.args[2]["b"]
            handle.result()
            assert len(rt._bound_host_views) == 2
            assert rt.unregister_program(prog_a)
            assert len(rt._bound_host_views) == 1
            handle = rt.submit(prog_b, x)
            assert submit.call_args.args[2]["b"] is view_b
            handle.result()

    def test_num_sub_workers_is_max_across_programs(self, patched_setup):
        m = patched_setup
        m["load_subs"].side_effect = [{"s0": object()}, {"s0": object(), "s1": object()}]
        prog_a = _fake_compiled([_param("a", [4])], [])
        prog_b = _fake_compiled([_param("b", [8])], [])

        rt = DistributedWorker([prog_a, prog_b])

        # _construct_worker(dc, platform, runtime_name, num_sub) — num_sub is the
        # max sub-worker count across all programs (2 here).
        assert m["construct"].call_args.args[3] == 2
        rt.close()

    @pytest.mark.parametrize("chip_sdma", [False, True])
    def test_multi_program_chip_sdma_uses_default_transport(self, patched_setup, chip_sdma):
        patched_setup["assemble"].side_effect = [
            ({"chip_a": object()}, "tensormap_and_ringbuffer", False),
            ({"chip_b": object()}, "tensormap_and_ringbuffer", chip_sdma),
        ]
        programs = [_fake_compiled([_param(name, [4])], []) for name in ("a", "b")]
        for program in programs:
            program.platform = "a2a3"
        with DistributedWorker(programs):
            assert patched_setup["construct"].call_args.kwargs["l2_transport"] is None

    def test_single_program_list_keeps_call_shortcut(self, patched_setup):
        # A one-element list is what ``compiled.prepare()`` builds; the
        # ``rt(*args)`` shortcut must keep working for it.
        prog = _fake_compiled([_param("a", [4])], [])
        rt = DistributedWorker([prog])
        assert rt._multi_program is False
        rt(torch.zeros(4).share_memory_())
        patched_setup["submit_dispatch"].assert_called_once()
        rt.close()

    def test_call_raises_in_multi_program_mode(self, patched_setup):
        prog_a = _fake_compiled([_param("a", [4])], [])
        prog_b = _fake_compiled([_param("b", [8])], [])
        rt = DistributedWorker([prog_a, prog_b])
        with pytest.raises(TypeError, match="ambiguous"):
            rt(torch.zeros(4).share_memory_())
        rt.close()

    def test_shared_device_tensor_across_programs(self, patched_setup):
        m = patched_setup
        submitted_tensors: list[dict[str, Any]] = []

        def submit_dispatch(*args, **_kwargs):
            submitted_tensors.append(dict(args[2]))
            return _ImmediateNativeHandle()

        m["submit_dispatch"].side_effect = submit_dispatch
        # Both programs take a same-shaped KV param; one resident DeviceTensor
        # is dispatched through both (the serving KV-cache sharing contract).
        prog_a = _fake_compiled([_param("kv", [16, 16])], [])
        prog_b = _fake_compiled([_param("kv", [16, 16])], [])
        rt = DistributedWorker([prog_a, prog_b])

        kv = _resident(rt, (16, 16))
        rt.run(prog_a, kv)
        rt.run(prog_b, kv)

        assert m["submit_dispatch"].call_count == 2
        for tensors in submitted_tensors:
            assert tensors["kv"] is kv.buffer
        rt.close()

    def test_register_each_program_returns_handle(self, patched_setup):
        from pypto.runtime import RegistrationHandle  # noqa: PLC0415

        m = patched_setup
        entry_a, entry_b = MagicMock(name="entry_a"), MagicMock(name="entry_b")
        m["load_entry"].side_effect = [(entry_a, None), (entry_b, None)]
        prog_a = _fake_compiled([_param("a", [4])], [])
        prog_b = _fake_compiled([_param("b", [8])], [])
        rt = DistributedWorker([prog_a, prog_b])

        h_a = rt.register(prog_a)
        h_b = rt.register(prog_b)
        assert isinstance(h_a, RegistrationHandle) and isinstance(h_b, RegistrationHandle)
        assert h_a.compiled is prog_a
        assert h_b.compiled is prog_b

        # Each handle dispatches its own program's state.
        h_a(torch.zeros(4).share_memory_())
        assert m["submit_dispatch"].call_args.args[1] is entry_a
        h_b(torch.zeros(8).share_memory_())
        assert m["submit_dispatch"].call_args.args[1] is entry_b

        # close() marks every program's handle closed and tears down the one worker.
        rt.close()
        assert h_a.closed is True
        assert h_b.closed is True
        assert m["worker"].close.call_count == 1

    def test_callbacks_apply_per_program(self, patched_setup):
        m = patched_setup

        # prog_a declares sub-worker 'sample'; prog_b declares 'route'. A callback
        # for each binds only to the program that declares it — heterogeneous
        # sub-worker sets across programs must not raise.
        def cb_sample(args):
            return None

        def cb_route(args):
            return None

        m["load_subs"].side_effect = [{"sample": object()}, {"route": object()}]
        prog_a = _fake_compiled([_param("a", [4])], [])
        prog_b = _fake_compiled([_param("b", [8])], [])

        rt = DistributedWorker([prog_a, prog_b], callbacks={"sample": cb_sample, "route": cb_route})

        bound_sets = [call.args[1] for call in m["register"].call_args_list]
        assert {"sample": cb_sample} in bound_sets
        assert {"route": cb_route} in bound_sets
        rt.close()

    def test_callback_matching_no_program_raises(self, patched_setup):
        m = patched_setup
        m["load_subs"].side_effect = [{"sample": object()}, {"route": object()}]
        prog_a = _fake_compiled([_param("a", [4])], [])
        prog_b = _fake_compiled([_param("b", [8])], [])
        with pytest.raises(ValueError, match="not sub-workers of any prepared program"):
            DistributedWorker([prog_a, prog_b], callbacks={"typo": lambda args: None})

    def test_prepare_extra_compiled_forwards_program_list(self):
        from pypto.ir import DistributedCompiledProgram  # noqa: PLC0415

        primary = _fake_compiled([_param("a", [4])], [])
        extra = _fake_compiled([_param("b", [8])], [])
        with patch("pypto.runtime.distributed_runner.DistributedWorker") as fake_worker:
            DistributedCompiledProgram.prepare(primary, extra_compiled=[extra])
        # prepare() delegates to DistributedWorker([primary, *extra_compiled], ...).
        assert fake_worker.call_args.args[0] == [primary, extra]

    def test_prepare_forwards_persistent_flag(self):
        from pypto.ir import DistributedCompiledProgram  # noqa: PLC0415

        primary = _fake_compiled([_param("a", [4])], [])
        with patch("pypto.runtime.distributed_runner.DistributedWorker") as fake_worker:
            DistributedCompiledProgram.prepare(primary, persistent=True)
        assert fake_worker.call_args.kwargs["persistent"] is True

    def test_prepare_forwards_inherited_host_tensors(self):
        """The documented entry point is ``compiled.prepare(inherited_host_tensors=...)``.

        Regression: the keyword existed only on the DistributedWorker constructor, so the
        call the user manual shows raised TypeError and the zero-copy path was reachable
        only through the lower-level API.
        """
        from pypto.ir import DistributedCompiledProgram  # noqa: PLC0415

        primary = _fake_compiled([_param("a", [4])], [])
        host = torch.zeros(4, dtype=torch.float32).share_memory_()
        with patch("pypto.runtime.distributed_runner.DistributedWorker") as fake_worker:
            DistributedCompiledProgram.prepare(primary, inherited_host_tensors=[host])
        assert fake_worker.call_args.kwargs["inherited_host_tensors"] == [host]

    def test_prepare_forwards_startup_timeout(self):
        from pypto.ir import DistributedCompiledProgram  # noqa: PLC0415

        primary = _fake_compiled([_param("a", [4])], [])
        with patch("pypto.runtime.distributed_runner.DistributedWorker") as fake_worker:
            DistributedCompiledProgram.prepare(primary, startup_timeout_s=1800.0)
        assert fake_worker.call_args.kwargs["startup_timeout_s"] == 1800.0

    def test_empty_sequence_raises(self, patched_setup):
        with pytest.raises(ValueError, match="at least one compiled program"):
            DistributedWorker([])

    def test_rejects_mismatched_platform(self, patched_setup):
        prog_a = _fake_compiled([_param("a", [4])], [])
        prog_b = _fake_compiled([_param("b", [8])], [])
        prog_b.platform = "different_platform"
        with pytest.raises(ValueError, match="same platform"):
            DistributedWorker([prog_a, prog_b])

    def test_rejects_mismatched_device_ids(self, patched_setup):
        prog_a = _fake_compiled([_param("a", [4])], [])
        prog_b = _fake_compiled([_param("b", [8])], [])
        prog_b._distributed_config = DistributedConfig(device_ids=[0, 1])
        with pytest.raises(ValueError, match="same device_ids"):
            DistributedWorker([prog_a, prog_b])

    def test_rejects_mismatched_runtime(self, patched_setup):
        m = patched_setup
        m["assemble"].side_effect = [
            ({"chip_orch": object()}, "rt_name", False),
            ({"chip_orch": object()}, "other_rt", False),
        ]
        prog_a = _fake_compiled([_param("a", [4])], [])
        prog_b = _fake_compiled([_param("b", [8])], [])
        with pytest.raises(ValueError, match="same runtime"):
            DistributedWorker([prog_a, prog_b])


class TestAssembleChipCallables:
    """``_assemble_chip_callables`` is driven by the on-disk ``next_levels/``
    layout (no live IR), so it works for both freshly-compiled programs and ones
    reconstructed via ``from_dir`` (the L3 runtime_dir replay path, #1689)."""

    @staticmethod
    def _build(tmp_path, chip_names, *, stray=False) -> Any:
        nl = tmp_path / "next_levels"
        for name in chip_names:
            (nl / name).mkdir(parents=True, exist_ok=True)
            (nl / name / "kernel_config.py").write_text("KERNELS = []\nORCHESTRATION = {}\n")
        if stray:  # a dir without kernel_config.py must be skipped, not assembled
            (nl / "_not_a_chip").mkdir(parents=True, exist_ok=True)
        return SimpleNamespace(output_dir=tmp_path, platform="a2a3sim")

    def test_picks_up_chip_dirs_with_kernel_config(self, tmp_path, stub_device_runner):
        compiled = self._build(tmp_path, ["chip_a", "chip_b"], stray=True)
        ca = stub_device_runner._compile_and_assemble
        chip_callables, runtime_name, enable_sdma = _assemble_chip_callables(compiled)

        assert set(chip_callables) == {"chip_a", "chip_b"}  # stray dir skipped
        assert runtime_name == "tensormap_and_ringbuffer"
        assert enable_sdma is False
        called_dirs = {call.args[0] for call in ca.call_args_list}
        assert called_dirs == {tmp_path / "next_levels" / "chip_a", tmp_path / "next_levels" / "chip_b"}
        assert all(call.args[1] == "a2a3sim" for call in ca.call_args_list)

    def test_aggregates_enable_sdma_across_chip_configs(self, tmp_path, stub_device_runner):
        compiled = self._build(tmp_path, ["chip_a", "chip_b"])
        stub_device_runner._compile_and_assemble.side_effect = [
            (MagicMock(name="ChipCallableA"), "tensormap_and_ringbuffer", {}),
            (MagicMock(name="ChipCallableB"), "tensormap_and_ringbuffer", {"enable_sdma": True}),
        ]

        _, _, enable_sdma = _assemble_chip_callables(compiled)

        assert enable_sdma is True

    @pytest.mark.parametrize("artifact_cached", [False, True])
    @pytest.mark.parametrize(
        ("platform", "disable_pgo_for"),
        [("a2a3sim", ()), ("a5sim", ()), ("a5sim", ("chip_a",))],
    )
    def test_host_control_respects_explicit_pgo_policy(
        self, tmp_path, stub_device_runner, artifact_cached, platform, disable_pgo_for
    ):
        compiled = self._build(tmp_path, ["chip_a", "chip_b"])
        compiled.platform = platform
        chips = {
            "chip_a": (object(), "host_build_graph", {"host_tensor_indices": [1]}),
            "chip_b": (object(), "host_build_graph", {}),
        }
        if artifact_cached:
            compiled._artifact_runtime = SimpleNamespace(load=lambda: chips)
        else:
            stub_device_runner._compile_and_assemble.side_effect = list(chips.values())
        callables, _, _ = _assemble_chip_callables(compiled)
        worker = MagicMock()
        # A host read can feed the program's own Calendar key. Its metadata
        # alone must not override the caller's per-chip PGO selection.
        _, registered = _register_callables(worker, {}, callables, disable_pgo_for=frozenset(disable_pgo_for))
        assert set(registered) == set(chips)
        options = {"disable_pgo": True} if "chip_a" in disable_pgo_for else {}
        assert worker.register.call_args_list == [
            call(chips["chip_a"][0], **options),
            call(chips["chip_b"][0]),
        ]

    def test_raises_on_inconsistent_runtime(self, tmp_path, stub_device_runner):
        compiled = self._build(tmp_path, ["chip_a", "chip_b"])
        stub_device_runner._compile_and_assemble.side_effect = [
            (MagicMock(name="ChipCallable"), "rt_one", {}),
            (MagicMock(name="ChipCallable"), "rt_two", {}),
        ]
        with pytest.raises(RuntimeError, match="Inconsistent runtime"):
            _assemble_chip_callables(compiled)

    def test_raises_when_no_chip_dirs(self, tmp_path):
        # No next_levels/, so the helpful error must surface without importing the
        # device_runner toolchain (the import is deferred until a chip is found).
        compiled: Any = SimpleNamespace(output_dir=tmp_path, platform="a2a3sim")
        with pytest.raises(RuntimeError, match="No chip-level tasks found"):
            _assemble_chip_callables(compiled)


def test_rdma_config_does_not_change_external_entry_arguments():
    import pypto.runtime.distributed_runner as dr  # noqa: PLC0415

    entry = MagicMock()
    dispatch = dr._make_dispatch_orchestration(entry, {}, {}, {}, None, 2, [], rdma_config=object())
    dispatch(SimpleNamespace(), None, None)
    assert "_rdma_config" not in entry.call_args.kwargs
    assert "_domain_provider" not in entry.call_args.kwargs


def _write_dfx_dispatch_dirs(dfx: Path, *rels: str) -> None:
    """Lay down ``<dfx>/<rel>/chip_swimlane_records.json`` for each dispatch dir.

    Shared by the cleaner and collector tests below so the on-disk DFX layout
    they both assume is spelled out once.
    """
    for rel in rels:
        (dfx / rel).mkdir(parents=True)
        (dfx / rel / "chip_swimlane_records.json").write_text("{}", encoding="utf-8")


def _write_capture(
    rank_dir: Path,
    name: str,
    *,
    records: bool = False,
    deps: bool = False,
    run_id: int | None = None,
    capture_index: int | None = None,
    digest: str = "deadbeef",
) -> Path:
    """Lay down one ``rank{r}/d{k}`` capture the way the ChipWorker child does.

    The child writes ``deps.json`` in a dep_gen run and the records in a swimlane
    run — never both in one capture — plus the ``dispatch_identity.json`` sidecar
    that says which run the capture came from. ``run_id=None`` omits the sidecar,
    which is what an older runtime's layout looks like.
    """
    capture = rank_dir / name
    capture.mkdir(parents=True)
    if records:
        (capture / "chip_swimlane_records.json").write_text(json.dumps({"capture": name}), encoding="utf-8")
    if deps:
        (capture / "deps.json").write_text('{"edges": []}', encoding="utf-8")
    if run_id is not None:
        (capture / "dispatch_identity.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "run_id": run_id,
                    "task_slot": 0,
                    "chip_rank": int(rank_dir.name.removeprefix("rank")),
                    "local_capture_index": capture_index,
                    "callable_digest": digest,
                }
            ),
            encoding="utf-8",
        )
    return capture


def _write_chip_program(output_dir: Path, program: str, *kernel_names: str) -> None:
    """Lay down ``next_levels/<program>/kernel_config.py`` naming *kernel_names*.

    Every L2 program numbers its kernels from ``func_id`` 0 — that shared
    numbering is exactly what makes a name map merged across programs wrong
    (issue #2169), so each program written here starts at 0 on purpose.
    """
    chip_dir = output_dir / "next_levels" / program
    chip_dir.mkdir(parents=True)
    kernels = [{"func_id": i, "name": name} for i, name in enumerate(kernel_names)]
    (chip_dir / "kernel_config.py").write_text(f"KERNELS = {kernels!r}\n", encoding="utf-8")


def _mark_dispatch_program(disp_dir: Path, program: str) -> None:
    """Stamp the marker ``_label_dispatches`` writes for a dispatch of *program*."""
    (disp_dir / "dispatch_program.json").write_text(json.dumps({"program": program}), encoding="utf-8")


@pytest.fixture
def fake_swimlane_converter(monkeypatch):
    """Register a fake ``simpler_setup.tools.swimlane_converter``.

    The real module ships with the optional ``simpler`` runtime package, which is
    not installed in CI. The fake reproduces the one function pypto calls,
    ``load_kernel_config``, with the real contract: import the ``kernel_config.py``
    and return its ``func_id`` (as ``str``) -> ``name`` mapping. Tests therefore
    still exercise the genuine on-disk layout.
    """
    pkg = ModuleType("simpler_setup")
    tools = ModuleType("simpler_setup.tools")
    mod = ModuleType("simpler_setup.tools.swimlane_converter")

    def load_kernel_config(config_path: str) -> dict[str, str]:
        spec = importlib.util.spec_from_file_location("kernel_config", config_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return {str(k["func_id"]): k["name"] for k in module.KERNELS}

    mod.load_kernel_config = load_kernel_config  # pyright: ignore[reportAttributeAccessIssue]
    tools.swimlane_converter = mod  # pyright: ignore[reportAttributeAccessIssue]
    pkg.tools = tools  # pyright: ignore[reportAttributeAccessIssue]
    monkeypatch.setitem(sys.modules, "simpler_setup", pkg)
    monkeypatch.setitem(sys.modules, "simpler_setup.tools", tools)
    monkeypatch.setitem(sys.modules, "simpler_setup.tools.swimlane_converter", mod)
    return mod


class TestClearDfxDispatchDirs:
    """``_clear_dfx_dispatch_dirs`` drops stale ``rank*/d{k}`` dirs before a run."""

    def test_removes_only_dispatch_dirs(self, tmp_path):
        # A prior run left rank0/{d0,d1,d2} and rank1/d0; the current run will
        # only write d0, so the stale d1/d2 must be cleared. A sibling non-d{k}
        # dir (e.g. a future diagnostic) is preserved.
        dfx = tmp_path / "dfx_outputs"
        _write_dfx_dispatch_dirs(dfx, "rank0/d0", "rank0/d1", "rank0/d2", "rank1/d0", "rank0/keepme")

        _clear_dfx_dispatch_dirs(dfx)

        # All d{k} dirs gone, on every card...
        assert not (dfx / "rank0" / "d0").exists()
        assert not (dfx / "rank0" / "d1").exists()
        assert not (dfx / "rank0" / "d2").exists()
        assert not (dfx / "rank1" / "d0").exists()
        # ...but the non-dispatch dir and the rank dirs themselves remain.
        assert (dfx / "rank0" / "keepme").is_dir()
        assert (dfx / "rank0").is_dir()

    def test_missing_base_is_noop(self, tmp_path):
        # No dfx_outputs yet (first dispatch) -> nothing to clear, no error.
        _clear_dfx_dispatch_dirs(tmp_path / "dfx_outputs")


class TestCollectL3Swimlane:
    """``_collect_l3_swimlane`` converts every ``rank*/d{k}`` dispatch's records."""

    @staticmethod
    def _spy_generate_swimlane(monkeypatch) -> list[SimpleNamespace]:
        """Record each converter invocation (dispatch dir, ``-k`` dir, name map)."""
        import pypto.runtime.runner as _runner  # noqa: PLC0415

        seen: list[SimpleNamespace] = []

        def _fake(work_dir, out_dir, records, func_names=None, deps_json=None):  # noqa: ANN001
            seen.append(
                SimpleNamespace(
                    work_dir=work_dir,
                    out_dir=out_dir,
                    records=records,
                    func_names=func_names,
                    deps_json=deps_json,
                )
            )

        monkeypatch.setattr(_runner, "_generate_swimlane", _fake)
        return seen

    @pytest.mark.usefixtures("simpler_dfx_output")
    def test_one_shot_host_graph_with_nested_records(self, tmp_path, monkeypatch):
        seen = self._spy_generate_swimlane(monkeypatch)
        dispatch = tmp_path / "dfx_outputs/rank0/d0"
        records = dispatch / "recording_0/execution_1/chip_swimlane_records.json"
        records.parent.mkdir(parents=True)
        records.touch()
        deps = dispatch / "deps.json"
        deps.touch()

        _collect_l3_swimlane(tmp_path, "a2a3")
        assert [(s.records, s.deps_json) for s in seen] == [(records, deps)]

    @pytest.mark.usefixtures("simpler_dfx_output")
    def test_nested_recordings_keep_rank_and_dispatch_identity(self, tmp_path, monkeypatch):
        seen = self._spy_generate_swimlane(monkeypatch)
        expected = []
        for rank in ("rank0", "rank1"):
            root = tmp_path / "dfx_outputs" / rank
            graph = _write_capture(root, "d0", run_id=1, capture_index=0)
            timing = _write_capture(root, "d1", run_id=2, capture_index=1)
            deps = graph / "recording_0/execution_3/deps.json"
            records = timing / "recording_0/execution_7/chip_swimlane_records.json"
            for path in (records, deps):
                path.parent.mkdir(parents=True)
                path.touch()
            expected.append((timing, records, deps))

        _collect_l3_swimlane(tmp_path, "a2a3")
        assert [(s.out_dir, s.records, s.deps_json) for s in seen] == expected
        for timing, records, deps in expected:
            assert records.is_file() and deps.is_file()
            assert (timing / "dispatch_identity.json").is_file()

    def test_collects_every_cards_dispatch_dirs(self, tmp_path, monkeypatch):
        # Discover ranks from completed dispatches because a run may use only
        # a subset of the configured workers.
        seen = self._spy_generate_swimlane(monkeypatch)
        dfx = tmp_path / "dfx_outputs"
        # ``rank0/keepme`` carries a records file like a real dispatch dir, so
        # only the ``d[0-9]*`` filter can exclude it — that makes the assertion
        # below a genuine discriminator for the glob rather than for the
        # ``records.exists()`` guard.
        _write_dfx_dispatch_dirs(dfx, "rank0/d0", "rank0/d1", "rank1/d0", "rank0/keepme")
        # A dispatch dir with no records (DFX wrote nothing) is skipped.
        (dfx / "rank1" / "d1").mkdir(parents=True)

        _collect_l3_swimlane(tmp_path, "a2a3")

        assert sorted(str(s.out_dir.relative_to(dfx)) for s in seen) == [
            "rank0/d0",
            "rank0/d1",
            "rank1/d0",
        ]

    def test_simulator_platform_skips_conversion(self, tmp_path, monkeypatch):
        # Onboard-only: the simulator emits records but not the task metadata
        # the converter joins against, so the raw records are kept as-is.
        seen = self._spy_generate_swimlane(monkeypatch)
        _write_dfx_dispatch_dirs(tmp_path / "dfx_outputs", "rank0/d0")

        _collect_l3_swimlane(tmp_path, "a2a3sim")

        assert seen == []

    def test_missing_dfx_base_is_noop(self, tmp_path, monkeypatch):
        # DFX was off (or nothing was written) -> nothing to convert, no error.
        seen = self._spy_generate_swimlane(monkeypatch)

        _collect_l3_swimlane(tmp_path, "a2a3")

        assert seen == []

    def test_name_map_is_scoped_to_each_dispatchs_own_program(
        self, tmp_path, monkeypatch, fake_swimlane_converter
    ):
        # Regression for issue #2169. Two L2 programs both number their kernels
        # from func_id 0, so a name map merged across them relabels one
        # program's tasks with the other's names — silently and plausibly
        # (``lm_head_dispatch_wait``, a cross-card spin-wait, printed as
        # ``mtp_projection_norm``). Each dispatch must get its own program's map.
        seen = self._spy_generate_swimlane(monkeypatch)
        _write_chip_program(tmp_path, "lm_head", "lm_head_dispatch_push", "lm_head_dispatch_wait")
        _write_chip_program(tmp_path, "mtp_decode_layer", "mtp_projection_rms", "mtp_projection_norm")
        dfx = tmp_path / "dfx_outputs"
        _write_dfx_dispatch_dirs(dfx, "rank0/d0", "rank0/d1")
        _mark_dispatch_program(dfx / "rank0" / "d0", "mtp_decode_layer")
        _mark_dispatch_program(dfx / "rank0" / "d1", "lm_head")

        _collect_l3_swimlane(tmp_path, "a2a3")

        by_dir = {s.out_dir.name: s for s in seen}
        assert set(by_dir) == {"d0", "d1"}
        # Each dispatch's name map holds its own program's kernels...
        for disp, program, names in (
            ("d0", "mtp_decode_layer", ["mtp_projection_rms", "mtp_projection_norm"]),
            ("d1", "lm_head", ["lm_head_dispatch_push", "lm_head_dispatch_wait"]),
        ):
            name_map = json.loads((dfx / "rank0" / disp / "name_map.json").read_text())
            assert name_map["callable_id_to_name"] == {"0": names[0], "1": names[1]}
            assert by_dir[disp].func_names == dfx / "rank0" / disp / "name_map.json"
            # ...and the converter's ``-k`` fallback names the same program, so
            # the two label sources can never disagree.
            assert by_dir[disp].work_dir == tmp_path / "next_levels" / program

    def test_sole_program_names_an_unmarked_dispatch(self, tmp_path, monkeypatch, fake_swimlane_converter):
        # Only one L2 program in the build: there is no namespace to confuse, so
        # a dispatch without a marker (e.g. artifacts from an older run) is still
        # labelled rather than degraded to anonymous tasks.
        seen = self._spy_generate_swimlane(monkeypatch)
        _write_chip_program(tmp_path, "only_chip", "rms", "matmul")
        dfx = tmp_path / "dfx_outputs"
        _write_dfx_dispatch_dirs(dfx, "rank0/d0")

        _collect_l3_swimlane(tmp_path, "a2a3")

        name_map = json.loads((dfx / "rank0" / "d0" / "name_map.json").read_text())
        assert name_map["callable_id_to_name"] == {"0": "rms", "1": "matmul"}
        assert seen[0].work_dir == tmp_path / "next_levels" / "only_chip"

    def test_unresolvable_dispatch_converts_without_names(
        self, tmp_path, monkeypatch, fake_swimlane_converter, capsys
    ):
        # Several programs and no marker: the program is genuinely unknown. The
        # records still convert, but with anonymous labels — a wrong name is
        # worse than no name, since it reads as a real measurement.
        seen = self._spy_generate_swimlane(monkeypatch)
        _write_chip_program(tmp_path, "lm_head", "lm_head_dispatch_push")
        _write_chip_program(tmp_path, "mtp_decode_layer", "mtp_projection_rms")
        dfx = tmp_path / "dfx_outputs"
        _write_dfx_dispatch_dirs(dfx, "rank0/d0")

        _collect_l3_swimlane(tmp_path, "a2a3")

        assert len(seen) == 1
        assert seen[0].func_names is None
        assert not (dfx / "rank0" / "d0" / "name_map.json").exists()
        # ``work_dir`` holds no kernel_config.py, so no other program's table is
        # handed to the converter's ``-k`` fallback either.
        assert not (seen[0].work_dir / "kernel_config.py").exists()
        assert "No L2 program recorded for rank0/d0" in capsys.readouterr().out

    def test_unresolvable_dispatch_drops_a_stale_name_map(
        self, tmp_path, monkeypatch, fake_swimlane_converter
    ):
        # With no map passed, the converter auto-discovers a sibling
        # ``name_map*.json`` — so a map left by an earlier run would quietly
        # resurrect the mislabelling this fix removes.
        self._spy_generate_swimlane(monkeypatch)
        _write_chip_program(tmp_path, "lm_head", "lm_head_dispatch_push")
        _write_chip_program(tmp_path, "mtp_decode_layer", "mtp_projection_rms")
        dfx = tmp_path / "dfx_outputs"
        _write_dfx_dispatch_dirs(dfx, "rank0/d0")
        stale = dfx / "rank0" / "d0" / "name_map.json"
        stale.write_text('{"callable_id_to_name": {"0": "mtp_projection_rms"}}', encoding="utf-8")

        _collect_l3_swimlane(tmp_path, "a2a3")

        assert not stale.exists()

    def test_resolved_program_without_a_table_drops_a_stale_name_map(
        self, tmp_path, monkeypatch, fake_swimlane_converter
    ):
        # The program resolves, but its ``kernel_config.py`` names no kernels, so
        # no map is written for this run. A previous run's map must not survive to
        # be picked up in its place — this dispatch renders anonymously.
        self._spy_generate_swimlane(monkeypatch)
        _write_chip_program(tmp_path, "lm_head")  # KERNELS = []
        dfx = tmp_path / "dfx_outputs"
        _write_dfx_dispatch_dirs(dfx, "rank0/d0")
        _mark_dispatch_program(dfx / "rank0" / "d0", "lm_head")
        stale = dfx / "rank0" / "d0" / "name_map.json"
        stale.write_text('{"callable_id_to_name": {"0": "mtp_projection_rms"}}', encoding="utf-8")

        _collect_l3_swimlane(tmp_path, "a2a3")

        assert not stale.exists()

    def test_stray_subdir_does_not_hide_the_sole_program(
        self, tmp_path, monkeypatch, fake_swimlane_converter
    ):
        # ``next_levels/`` may hold a subdir that is not an L2 program (no
        # kernel_config.py). Counting it would make the build look multi-program
        # and needlessly drop the unmarked dispatch to anonymous labels.
        seen = self._spy_generate_swimlane(monkeypatch)
        _write_chip_program(tmp_path, "only_chip", "rms")
        (tmp_path / "next_levels" / "scratch").mkdir()
        dfx = tmp_path / "dfx_outputs"
        _write_dfx_dispatch_dirs(dfx, "rank0/d0")

        _collect_l3_swimlane(tmp_path, "a2a3")

        assert seen[0].work_dir == tmp_path / "next_levels" / "only_chip"
        assert json.loads((dfx / "rank0" / "d0" / "name_map.json").read_text())["callable_id_to_name"] == {
            "0": "rms"
        }

    def test_two_pass_captures_are_paired_for_their_task_graph(
        self, tmp_path, monkeypatch, fake_swimlane_converter
    ):
        # The swimlane two-pass is two runs, and the child numbers captures per
        # process -> the graph pass's deps.json is in d0 while the timing pass's
        # records are in d1. Unpaired, the converter finds no graph beside the
        # records and renders a swimlane with zero dependency edges: task
        # timings survive, every arrow is gone.
        seen = self._spy_generate_swimlane(monkeypatch)
        _write_chip_program(tmp_path, "only_chip", "rms")
        rank = tmp_path / "dfx_outputs" / "rank0"
        graph = _write_capture(rank, "d0", deps=True, run_id=1, capture_index=0)
        timing = _write_capture(rank, "d1", records=True, run_id=2, capture_index=1)

        _collect_l3_swimlane(tmp_path, "a2a3")

        # One dispatch, one directory — and the graph pass's ``d0`` is the one
        # kept, since the timing pass's index is only that ordinal plus an
        # offset. Every consumer that looks for a dispatch's files together
        # (the converter, critical_path, the viewers) finds them in one place.
        assert not timing.exists()
        assert sorted(f.name for f in graph.iterdir()) == [
            "chip_swimlane_records.json",
            "deps.json",
            "dispatch_identity.json",
            "dispatch_identity.timing.json",
            "name_map.json",
        ]
        assert json.loads((graph / "chip_swimlane_records.json").read_text()) == {"capture": "d1"}
        # The graph is now the records' own sibling, which is the converter's
        # default, so no explicit path is needed.
        assert [s.out_dir for s in seen] == [graph]
        assert seen[0].deps_json is None

    def test_pairing_recovers_the_program_marker_from_the_graph_capture(
        self, tmp_path, monkeypatch, fake_swimlane_converter
    ):
        # Older artifacts (or the one-shot layout) carry the marker only on the
        # graph capture, and the records' own capture has none. With two
        # programs in the build the single-program fallback cannot save it
        # (issue #2169), so the pairing has to carry the marker across.
        seen = self._spy_generate_swimlane(monkeypatch)
        _write_chip_program(tmp_path, "lm_head", "lm_head_dispatch_push")
        _write_chip_program(tmp_path, "mtp_decode_layer", "mtp_projection_rms")
        rank = tmp_path / "dfx_outputs" / "rank0"
        graph = _write_capture(rank, "d0", deps=True, run_id=1, capture_index=0)
        _mark_dispatch_program(graph, "mtp_decode_layer")
        _write_capture(rank, "d1", records=True, run_id=2, capture_index=1)

        _collect_l3_swimlane(tmp_path, "a2a3")

        assert seen[0].work_dir == tmp_path / "next_levels" / "mtp_decode_layer"
        assert json.loads((graph / "name_map.json").read_text())["callable_id_to_name"] == {
            "0": "mtp_projection_rms"
        }

    def test_two_persistent_runs_each_resolve_their_own_program(
        self, tmp_path, monkeypatch, fake_swimlane_converter
    ):
        # A prepared/persistent worker's child keeps counting across runs, so the
        # second run's captures start above zero (d2/d3). Each run's marker must
        # land on its own graph capture and resolve its own program; two programs
        # in the build rule out the single-program fallback (plan 135, RC2).
        seen = self._spy_generate_swimlane(monkeypatch)
        _write_chip_program(tmp_path, "first_prog", "first_kernel")
        _write_chip_program(tmp_path, "second_prog", "second_kernel")
        rank = tmp_path / "dfx_outputs" / "rank0"

        run1_graph = _write_capture(rank, "d0", deps=True, run_id=1, capture_index=0)
        _mark_dispatch_program(run1_graph, "first_prog")
        run1_timing = _write_capture(rank, "d1", records=True, run_id=2, capture_index=1)
        _mark_dispatch_program(run1_timing, "first_prog")

        run2_graph = _write_capture(rank, "d2", deps=True, run_id=3, capture_index=2)
        _mark_dispatch_program(run2_graph, "second_prog")
        run2_timing = _write_capture(rank, "d3", records=True, run_id=4, capture_index=3)
        _mark_dispatch_program(run2_timing, "second_prog")

        _collect_l3_swimlane(tmp_path, "a2a3")

        assert not run1_timing.exists()
        assert not run2_timing.exists()
        by_dir = {s.out_dir: s for s in seen}
        assert by_dir[run1_graph].work_dir == tmp_path / "next_levels" / "first_prog"
        assert by_dir[run2_graph].work_dir == tmp_path / "next_levels" / "second_prog"

    def test_folding_keeps_the_timing_pass_marker(self, tmp_path, monkeypatch, fake_swimlane_converter):
        # Both passes are marked once the counter spans the process. Folding must
        # not drop the timing pass's marker, and must not leave the timing dir
        # behind just because the graph dir already has one.
        seen = self._spy_generate_swimlane(monkeypatch)
        _write_chip_program(tmp_path, "only_chip", "rms")
        rank = tmp_path / "dfx_outputs" / "rank0"
        graph = _write_capture(rank, "d0", deps=True, run_id=1, capture_index=0)
        _mark_dispatch_program(graph, "only_chip")
        timing = _write_capture(rank, "d1", records=True, run_id=2, capture_index=1)
        _mark_dispatch_program(timing, "only_chip")

        _collect_l3_swimlane(tmp_path, "a2a3")

        assert not timing.exists()
        assert json.loads((graph / "dispatch_program.json").read_text()) == {"program": "only_chip"}
        assert json.loads((graph / "dispatch_program.timing.json").read_text()) == {"program": "only_chip"}
        assert [s.out_dir for s in seen] == [graph]

    def test_folding_promotes_the_timing_marker_when_the_graph_pass_left_none(
        self, tmp_path, monkeypatch, fake_swimlane_converter
    ):
        # ``_label_dispatches`` is best-effort, so the graph pass can fail
        # to write its marker while the timing pass succeeds. Filing the survivor
        # as ``dispatch_program.timing.json`` would hide it from
        # ``_read_dispatch_program`` and lose the labels (plan 135 review).
        seen = self._spy_generate_swimlane(monkeypatch)
        _write_chip_program(tmp_path, "first_prog", "first_kernel")
        _write_chip_program(tmp_path, "second_prog", "second_kernel")
        rank = tmp_path / "dfx_outputs" / "rank0"
        graph = _write_capture(rank, "d0", deps=True, run_id=1, capture_index=0)
        timing = _write_capture(rank, "d1", records=True, run_id=2, capture_index=1)
        _mark_dispatch_program(timing, "second_prog")  # graph pass wrote none

        _collect_l3_swimlane(tmp_path, "a2a3")

        assert not timing.exists()
        assert json.loads((graph / "dispatch_program.json").read_text()) == {"program": "second_prog"}
        assert not (graph / "dispatch_program.timing.json").exists()
        assert [s.out_dir for s in seen] == [graph]
        # The promoted marker is what lets the converter resolve the labels.
        assert seen[0].work_dir == tmp_path / "next_levels" / "second_prog"
        assert json.loads((graph / "name_map.json").read_text())["callable_id_to_name"] == {
            "0": "second_kernel"
        }

    def test_pairing_follows_the_dispatch_not_the_directory_order(
        self, tmp_path, monkeypatch, fake_swimlane_converter
    ):
        # A card that ran two dispatches per pass fills d0-d1 in the graph pass
        # and d2-d3 in the timing pass. Pairing by bare ``d{k}`` order or by
        # ``local_capture_index`` would hand d2 the *second* dispatch's graph;
        # the ordinal within a run plus the callable digest is what keeps each
        # dispatch with its own edges.
        seen = self._spy_generate_swimlane(monkeypatch)
        _write_chip_program(tmp_path, "only_chip", "rms")
        rank = tmp_path / "dfx_outputs" / "rank0"
        first_graph = _write_capture(rank, "d0", deps=True, run_id=1, capture_index=0, digest="aaa")
        second_graph = _write_capture(rank, "d1", deps=True, run_id=1, capture_index=1, digest="bbb")
        _write_capture(rank, "d2", records=True, run_id=2, capture_index=2, digest="aaa")
        _write_capture(rank, "d3", records=True, run_id=2, capture_index=3, digest="bbb")

        _collect_l3_swimlane(tmp_path, "a2a3")

        # ``d0``/``d1`` are the two dispatches; ``d2``/``d3`` were the same two
        # captured again. Each set of records lands on its own dispatch, and the
        # card is left with exactly one directory per dispatch.
        assert sorted(d.name for d in rank.iterdir()) == ["d0", "d1"]
        assert json.loads((first_graph / "chip_swimlane_records.json").read_text()) == {"capture": "d2"}
        assert json.loads((second_graph / "chip_swimlane_records.json").read_text()) == {"capture": "d3"}
        assert sorted(s.out_dir.name for s in seen) == ["d0", "d1"]

    def test_colocated_graph_and_records_pass_no_explicit_path(
        self, tmp_path, monkeypatch, fake_swimlane_converter
    ):
        # A runtime that files both passes under one capture needs no pairing:
        # the converter's own default (the records' sibling) is already right, so
        # the collector must not start overriding it.
        seen = self._spy_generate_swimlane(monkeypatch)
        _write_chip_program(tmp_path, "only_chip", "rms")
        rank = tmp_path / "dfx_outputs" / "rank0"
        _write_capture(rank, "d0", records=True, deps=True, run_id=1, capture_index=0)

        _collect_l3_swimlane(tmp_path, "a2a3")

        assert seen[0].deps_json is None

    def test_sole_graph_capture_pairs_without_identity_sidecars(
        self, tmp_path, monkeypatch, fake_swimlane_converter
    ):
        # An older runtime writes no identity sidecar. Exactly one graph capture
        # and exactly one timing capture on the card leaves nothing to confuse,
        # so the edges are still recovered rather than dropped for want of a
        # sidecar.
        seen = self._spy_generate_swimlane(monkeypatch)
        _write_chip_program(tmp_path, "only_chip", "rms")
        rank = tmp_path / "dfx_outputs" / "rank0"
        graph = _write_capture(rank, "d0", deps=True)
        _write_capture(rank, "d1", records=True)

        _collect_l3_swimlane(tmp_path, "a2a3")

        assert sorted(d.name for d in rank.iterdir()) == ["d0"]
        assert seen[0].out_dir == graph
        assert seen[0].deps_json is None

    def test_legacy_layout_will_not_reuse_one_graph_for_several_captures(
        self, tmp_path, monkeypatch, fake_swimlane_converter, capsys
    ):
        # Without sidecars, one graph capture beside two sets of records says
        # nothing about which dispatch that graph belongs to. Handing it to both
        # gives two dispatches the same edges — each individually plausible.
        seen = self._spy_generate_swimlane(monkeypatch)
        _write_chip_program(tmp_path, "only_chip", "rms")
        rank = tmp_path / "dfx_outputs" / "rank0"
        _write_capture(rank, "d0", deps=True)
        _write_capture(rank, "d1", records=True)
        _write_capture(rank, "d2", records=True)

        _collect_l3_swimlane(tmp_path, "a2a3")

        assert [s.deps_json for s in seen] == [None, None]
        assert "No task graph paired with rank0/d1" in capsys.readouterr().out

    def test_repeated_callable_pairs_by_position_when_the_passes_agree(
        self, tmp_path, monkeypatch, fake_swimlane_converter
    ):
        # A card that dispatches the same callable twice per pass has two
        # captures with identical digests, so the digest alone cannot pair them.
        # Identical sequences make the position meaningful, which is what keeps
        # each dispatch with its own edges.
        self._spy_generate_swimlane(monkeypatch)
        _write_chip_program(tmp_path, "only_chip", "rms")
        rank = tmp_path / "dfx_outputs" / "rank0"
        first = _write_capture(rank, "d0", deps=True, run_id=1, capture_index=0, digest="aaa")
        second = _write_capture(rank, "d1", deps=True, run_id=1, capture_index=1, digest="aaa")
        _write_capture(rank, "d2", records=True, run_id=2, capture_index=2, digest="aaa")
        _write_capture(rank, "d3", records=True, run_id=2, capture_index=3, digest="aaa")

        _collect_l3_swimlane(tmp_path, "a2a3")

        assert sorted(d.name for d in rank.iterdir()) == ["d0", "d1"]
        assert json.loads((first / "chip_swimlane_records.json").read_text()) == {"capture": "d2"}
        assert json.loads((second / "chip_swimlane_records.json").read_text()) == {"capture": "d3"}

    def test_a_shorter_timing_pass_rejects_the_whole_run_pair(
        self, tmp_path, monkeypatch, fake_swimlane_converter, capsys
    ):
        # The passes do not restore mutable arguments between them, so a
        # dispatch count that depends on data can differ. Graph ``[A, A]``
        # against timing ``[A]``: the surviving dispatch may logically be the
        # second, and pairing it with the first ``A``'s graph would put wrong
        # edges on a trace that reads as complete.
        seen = self._spy_generate_swimlane(monkeypatch)
        _write_chip_program(tmp_path, "only_chip", "rms")
        rank = tmp_path / "dfx_outputs" / "rank0"
        _write_capture(rank, "d0", deps=True, run_id=1, capture_index=0, digest="aaa")
        _write_capture(rank, "d1", deps=True, run_id=1, capture_index=1, digest="aaa")
        _write_capture(rank, "d2", records=True, run_id=2, capture_index=2, digest="aaa")

        _collect_l3_swimlane(tmp_path, "a2a3")

        assert seen[0].deps_json is None
        assert "No task graph paired with rank0/d2" in capsys.readouterr().out

    def test_a_longer_timing_pass_rejects_the_whole_run_pair(
        self, tmp_path, monkeypatch, fake_swimlane_converter
    ):
        # The mirror case: the timing pass dispatched more than the graph pass
        # saw, so the extra dispatch has no graph and the ones before it are no
        # longer guaranteed to line up either.
        seen = self._spy_generate_swimlane(monkeypatch)
        _write_chip_program(tmp_path, "only_chip", "rms")
        rank = tmp_path / "dfx_outputs" / "rank0"
        _write_capture(rank, "d0", deps=True, run_id=1, capture_index=0, digest="aaa")
        _write_capture(rank, "d1", records=True, run_id=2, capture_index=1, digest="aaa")
        _write_capture(rank, "d2", records=True, run_id=2, capture_index=2, digest="aaa")

        _collect_l3_swimlane(tmp_path, "a2a3")

        assert [s.deps_json for s in seen] == [None, None]

    def test_a_reordered_timing_pass_rejects_the_whole_run_pair(
        self, tmp_path, monkeypatch, fake_swimlane_converter
    ):
        # Same dispatch count, different order: position no longer identifies a
        # dispatch, and every pairing in the run is suspect rather than just the
        # moved one.
        seen = self._spy_generate_swimlane(monkeypatch)
        _write_chip_program(tmp_path, "only_chip", "rms")
        rank = tmp_path / "dfx_outputs" / "rank0"
        _write_capture(rank, "d0", deps=True, run_id=1, capture_index=0, digest="aaa")
        _write_capture(rank, "d1", deps=True, run_id=1, capture_index=1, digest="bbb")
        _write_capture(rank, "d2", records=True, run_id=2, capture_index=2, digest="bbb")
        _write_capture(rank, "d3", records=True, run_id=2, capture_index=3, digest="aaa")

        _collect_l3_swimlane(tmp_path, "a2a3")

        assert [s.deps_json for s in seen] == [None, None]

    def test_later_timing_runs_reuse_the_graph_pass(self, tmp_path, monkeypatch, fake_swimlane_converter):
        # A benchmark loop captures several timing runs against one graph pass.
        # Each is the same dispatch sequence, so each keeps the graph's edges.
        seen = self._spy_generate_swimlane(monkeypatch)
        _write_chip_program(tmp_path, "only_chip", "rms")
        rank = tmp_path / "dfx_outputs" / "rank0"
        graph = _write_capture(rank, "d0", deps=True, run_id=1, capture_index=0)
        _write_capture(rank, "d1", records=True, run_id=2, capture_index=1)
        _write_capture(rank, "d2", records=True, run_id=3, capture_index=2)

        _collect_l3_swimlane(tmp_path, "a2a3")

        # Folding both into ``d0`` would have them overwrite each other, so each
        # timing run keeps its own directory and is converted against the shared
        # graph by path.
        assert sorted(d.name for d in rank.iterdir()) == ["d0", "d1", "d2"]
        assert [s.deps_json for s in seen] == [graph / "deps.json", graph / "deps.json"]

    def test_ambiguous_graph_captures_render_without_edges(
        self, tmp_path, monkeypatch, fake_swimlane_converter, capsys
    ):
        # Two candidate graphs and no identity to tell them apart: guessing would
        # attach another dispatch's edges, which reads as a real measurement.
        # Convert without edges and say so instead.
        seen = self._spy_generate_swimlane(monkeypatch)
        _write_chip_program(tmp_path, "only_chip", "rms")
        rank = tmp_path / "dfx_outputs" / "rank0"
        _write_capture(rank, "d0", deps=True)
        _write_capture(rank, "d1", deps=True)
        _write_capture(rank, "d2", records=True)

        _collect_l3_swimlane(tmp_path, "a2a3")

        assert seen[0].deps_json is None
        assert "No task graph paired with rank0/d2" in capsys.readouterr().out

    def test_pairing_stays_inside_the_card(self, tmp_path, monkeypatch, fake_swimlane_converter):
        # Ranks run different data and their task graphs are not interchangeable,
        # so a card with no graph of its own must not borrow its neighbour's.
        seen = self._spy_generate_swimlane(monkeypatch)
        _write_chip_program(tmp_path, "only_chip", "rms")
        dfx = tmp_path / "dfx_outputs"
        _write_capture(dfx / "rank0", "d0", deps=True, run_id=1, capture_index=0)
        _write_capture(dfx / "rank1", "d1", records=True, run_id=2, capture_index=1)

        _collect_l3_swimlane(tmp_path, "a2a3")

        assert [s.out_dir.parent.name for s in seen] == ["rank1"]
        assert seen[0].deps_json is None


class _BoolStrictCallConfig:
    """Fake ``CallConfig`` whose ``enable_dep_gen`` mirrors simpler's pybind setter.

    The real ``CallConfig.enable_dep_gen`` pybind overload accepts only ``bool``
    and raises ``TypeError`` on an ``int`` — exactly the crash issue #1952
    reproduces when the int ``enable_chip_swimlane`` collection level (0-4) leaks through
    the ``and``/``or`` chain unwrapped. ``bool`` is a subclass of ``int``, so
    ``isinstance(value, bool)`` matches the pybind behavior (rejects ``1``/``0``).
    """

    def __init__(self) -> None:
        self.enable_dump_args = 0
        self.enable_pmu = 0
        self.enable_scope_stats = False
        self.enable_chip_swimlane: Any = 0
        self.output_prefix = ""
        self._enable_dep_gen = False

    @property
    def enable_dep_gen(self) -> bool:
        return self._enable_dep_gen

    @enable_dep_gen.setter
    def enable_dep_gen(self, value: object) -> None:
        if not isinstance(value, bool):
            raise TypeError(
                f"incompatible function arguments: enable_dep_gen expects bool, got {type(value).__name__}"
            )
        self._enable_dep_gen = value


@pytest.fixture
def fake_simpler_task_interface(monkeypatch):
    """Register a fake ``simpler.task_interface`` exposing a bool-strict ``CallConfig``.

    Lets ``_make_call_config`` run without the real (optional) ``simpler`` runtime
    package while still enforcing the pybind ``bool``-only contract on
    ``enable_dep_gen``.
    """
    pkg = ModuleType("simpler")
    mod = ModuleType("simpler.task_interface")
    mod.CallConfig = _BoolStrictCallConfig  # pyright: ignore[reportAttributeAccessIssue]
    pkg.task_interface = mod  # pyright: ignore[reportAttributeAccessIssue]
    monkeypatch.setitem(sys.modules, "simpler", pkg)
    monkeypatch.setitem(sys.modules, "simpler.task_interface", mod)
    return mod


class TestMakeCallConfigDepGenType:
    """``_make_call_config`` must assign a ``bool`` to ``enable_dep_gen``.

    Regression for issue #1952: ``enable_chip_swimlane`` is a collection level
    (0-4), so the
    ``dfx.enable_dep_gen or (co_enable_swimlane_dep_gen and dfx.enable_chip_swimlane)``
    chain can yield an int, which the ``bool``-only pybind setter rejects.
    """

    def test_int_swimlane_flag_yields_bool_dep_gen(self, tmp_path, fake_simpler_task_interface):
        # ``--enable-chip-swimlane 1`` reaches RunConfig as the int ``1``; the
        # co-enable path must still hand ``enable_dep_gen`` a genuine ``bool``.
        run_config = RunConfig(enable_chip_swimlane=1)
        cfg = _make_call_config(DistributedConfig(), run_config, dfx_base=tmp_path / "dfx")
        assert cfg.enable_dep_gen is True
        assert cfg.enable_chip_swimlane == 1

    def test_int_zero_swimlane_yields_bool_false_dep_gen(self, tmp_path, fake_simpler_task_interface):
        # Another DFX flag opens the block while swimlane is the int ``0``; the
        # ``and``/``or`` chain would otherwise assign int ``0`` and still crash.
        run_config = RunConfig(enable_dump_args=1, enable_chip_swimlane=0)
        cfg = _make_call_config(DistributedConfig(), run_config, dfx_base=tmp_path / "dfx")
        assert cfg.enable_dep_gen is False

    def test_clean_timing_suppresses_implicit_dep_gen(self, tmp_path, fake_simpler_task_interface):
        run_config = RunConfig(enable_chip_swimlane=1)
        cfg = _make_call_config(
            DistributedConfig(),
            run_config,
            dfx_base=tmp_path / "dfx",
            co_enable_swimlane_dep_gen=False,
        )
        assert cfg.enable_dep_gen is False

    def test_explicit_dep_gen_still_wins_when_co_enable_is_off(self, tmp_path, fake_simpler_task_interface):
        run_config = RunConfig(
            enable_chip_swimlane=1,  # AICore-timing level, not just "on"
            enable_dep_gen=True,
        )
        cfg = _make_call_config(
            DistributedConfig(),
            run_config,
            dfx_base=tmp_path / "dfx",
            co_enable_swimlane_dep_gen=False,
        )
        assert cfg.enable_dep_gen is True


class _PersistentRunResources:
    """Small model of Simpler's per-run domain journal."""

    def __init__(self) -> None:
        self.live_domains: dict[str, Any] = {}
        self.pending_release_domains: list[Any] = []
        self.retired = False
        self.domain_lock = threading.Lock()
        self.requires_ordered_cleanup = False


class _PersistentHostMapping:
    def __init__(self, data: bytearray) -> None:
        self.data = data

    @property
    def buf(self) -> memoryview:
        return memoryview(self.data)


class _PersistentDomainHandle:
    def __init__(
        self,
        name: str,
        workers: list[int],
        window_size: int,
        allocation_index: int,
        worker: Any,
        owner: _PersistentRunResources,
        buffers: list[Any],
    ) -> None:
        self.name = name
        self.workers = tuple(workers)
        self.contexts = {}
        self.buffer_specs = buffers
        self.host_data = {worker: bytearray(window_size) for worker in workers}
        for worker_id in workers:
            local_window_base = 0x10000000 + allocation_index * 0x100000 + worker_id * 0x10000
            offset = 0
            named_buffers = {}
            for spec in buffers:
                named_buffers[spec.name] = _FakeBuffer(
                    local_window_base + offset,
                    int(spec.nbytes),
                    owner_worker_id=worker_id,
                )
                setattr(named_buffers[spec.name], "shm", _PersistentHostMapping(self.host_data[worker_id]))
                offset += int(spec.nbytes)
            self.contexts[worker_id] = SimpleNamespace(
                local_window_base=local_window_base,
                actual_window_size=window_size,
                buffers=named_buffers,
            )
        self.worker = worker
        self.owner = owner
        self.release_count = 0
        self.close_sweep_count = 0
        self.backend_release_count = 0
        self.released = False
        self.freed = False
        self.release_error: BaseException | None = None

    def buffer_range(self, name):
        offset = 0
        for spec in self.buffer_specs:
            if spec.name == name:
                return offset, spec.nbytes
            offset += spec.nbytes
        raise KeyError(name)

    def member(self, rank):
        return self.contexts[self.workers[rank]]

    def __getitem__(self, worker_id: int):
        return self.contexts[worker_id]

    def release(self) -> None:
        if self.released:
            return
        self.released = True
        self.release_count += 1
        with self.owner.domain_lock:
            if not self.owner.retired:
                self.owner.pending_release_domains.append(self)
                self.owner.live_domains.pop(self.name, None)
                if self.worker._live_domains.get(self.name) is self:
                    self.worker._live_domains.pop(self.name)
                return
        self._free_from_global_registry()

    def close_sweep(self) -> None:
        """Model Worker.close()'s direct global live-domain sweep."""
        self.close_sweep_count += 1
        self.released = True
        self._free_from_global_registry()

    def _free_from_global_registry(self) -> None:
        if self.freed:
            return
        if self.backend_release_count == 0:
            self.backend_release_count = 1
        if self.release_error is not None:
            raise self.release_error
        self.freed = True
        if self.worker._live_domains.get(self.name) is self:
            self.worker._live_domains.pop(self.name)


class _PersistentOrch:
    def __init__(self, worker: Any) -> None:
        self.worker = worker
        self.allocate_calls: list[dict[str, Any]] = []
        self.reuse_calls: list[dict[str, Any]] = []
        self.handles: list[_PersistentDomainHandle] = []
        self.resources: list[_PersistentRunResources] = []
        self.worker.close.side_effect = self._close_live_domains

    def _begin_run(self) -> _PersistentRunResources:
        resources = _PersistentRunResources()
        self.resources.append(resources)
        self.worker._building_run_resources = resources
        return resources

    def _retire_run(self, resources: _PersistentRunResources) -> None:
        assert self.worker._building_run_resources is resources
        self.worker._building_run_resources = None
        with resources.domain_lock:
            resources.retired = True
            resources.live_domains.clear()

    def run(self, fn, *, before_retire=None, on_error=None):
        resources = self._begin_run()
        try:
            result = fn(self, None, None)
        except BaseException:
            if on_error is not None:
                on_error()
            raise
        else:
            if before_retire is not None:
                before_retire()
            return result
        finally:
            self._retire_run(resources)

    def run_with_abandoned_finalization(self, fn):
        """Leave the owner unretired, as an ambiguous finalizer boundary does."""
        resources = self._begin_run()
        try:
            fn(self, None, None)
        finally:
            assert self.worker._building_run_resources is resources
            self.worker._building_run_resources = None
        raise RuntimeError("run finalization abandoned")

    def get_or_allocate_domain(self, **kwargs):
        # Apply the physical-size constraints used by Simpler.
        if kwargs["window_size"] % 64:
            raise ValueError("domain window_size must be a multiple of 64 bytes")
        for buffer in kwargs["buffers"]:
            if buffer.nbytes % 64:
                raise ValueError(
                    f"domain buffer {buffer.name!r}: nbytes={buffer.nbytes} must be a multiple of 64 bytes"
                )
        self.reuse_calls.append(kwargs)
        assert kwargs["retain_after_run"] is True
        resources = self.worker._building_run_resources
        assert isinstance(resources, _PersistentRunResources)
        handle = self.worker._live_domains.get(kwargs["name"])
        if handle is None:
            self.allocate_calls.append(kwargs)
            handle = _PersistentDomainHandle(
                kwargs["name"],
                list(kwargs["members"]),
                int(kwargs["window_size"]),
                len(self.handles),
                self.worker,
                resources,
                list(kwargs["buffers"]),
            )
            if initializer := kwargs.get("initializer"):
                initializer(handle)
            self.handles.append(handle)
            self.worker._live_domains[handle.name] = handle
        # Public reuse registers the domain with each run and moves its
        # release fence to the latest use; PyPTO must not remove this claim.
        handle.owner = resources
        resources.live_domains[handle.name] = handle
        resources.requires_ordered_cleanup = True
        return handle

    def _close_live_domains(self) -> None:
        first_error: BaseException | None = None
        for handle in list(self.worker._live_domains.values())[::-1]:
            try:
                handle.close_sweep()
            except BaseException as exc:  # noqa: BLE001 - model best-effort close
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error


def _persistent_entry(
    window_size: int,
    seen_handles: list[Any],
    *,
    buffer_nbytes: tuple[int, ...] | None = None,
    memory_source: str | None = None,
):
    sizes = (window_size,) if buffer_nbytes is None else buffer_nbytes

    def entry(
        orch,
        _args,
        config,
        *,
        tensors,
        callables,
        sub_ids,
        _keep,
        world_size,
        persistent,
        domain_prefix,
    ):
        del _args, config, tensors, callables, sub_ids, _keep
        resource_kwargs = (
            {} if memory_source is None else {"memory_source": memory_source, "workspace_engines": ("urma",)}
        )
        domain = orch.get_or_allocate_domain(
            **resource_kwargs,
            name=domain_prefix + "comm_d0",
            retain_after_run=persistent,
            members=[*range(world_size)],
            window_size=window_size,
            buffers=[
                SimpleNamespace(name=f"buffer_{index}", dtype="opaque", count=size, nbytes=size)
                for index, size in enumerate(sizes)
            ],
        )
        seen_handles.append(domain)

    setattr(entry, "_has_internal_domains", True)
    return entry


@pytest.mark.parametrize("persistent", [False, True])
def test_window_sources_are_forwarded_only_at_runtime(patched_setup, persistent):
    m = patched_setup
    seen = []

    def entry(*args, _window_sources, **kwargs):
        seen.append(_window_sources)

    setattr(entry, "_window_source_keys", ("engram",))
    m["load_entry"].return_value = (entry, None)
    compiled = _fake_compiled([_param("a", [16, 16])], [])
    source = io.BytesIO(b"shard")
    files = [source]
    m["worker"].submit.side_effect = lambda fn: (fn(MagicMock(), None, None), _ImmediateNativeHandle())[1]
    m["submit_dispatch"].side_effect = _submit_dispatch
    with DistributedWorker(compiled, persistent=persistent, window_sources={"engram": files}) as rt:
        files.clear()
        rt(_resident(rt, (16, 16)))
    assert seen == [{"engram": (source,)}]
    assert not source.closed


@pytest.mark.parametrize("bindings,pattern", [({}, "Missing window_sources"), ({"typo": []}, "not used")])
def test_window_sources_validate_before_worker_init(patched_setup, bindings, pattern):
    m = patched_setup

    def entry(*args, **kwargs):
        pass

    setattr(entry, "_window_source_keys", ("engram",) if not bindings else ())
    m["load_entry"].return_value = (entry, None)
    compiled = _fake_compiled([_param("a", [16, 16])], [])
    with pytest.raises(ValueError, match=pattern):
        DistributedWorker(compiled, window_sources=bindings)
    m["worker"].init.assert_not_called()


class TestPersistentDistributedWorker:
    @pytest.fixture(autouse=True)
    def _use_real_submit(self, patched_setup):
        patched_setup["submit_dispatch"].side_effect = _submit_dispatch

    def test_mpi_domain_cross_thread_submission_and_timeout(self, patched_setup, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        worker = patched_setup["worker"]
        worker._pypto_uses_direct_mpi = True
        first = _ControlledNativeHandle()
        second = _ControlledNativeHandle()
        handles = iter((_ImmediateNativeHandle(), first, second))

        def entry(orch, args, config, *, domain_prefix, persistent, **options):
            assert persistent
            orch.get_or_allocate_domain(name=domain_prefix + "comm_d0", retain_after_run=persistent)

        def submit(fn):
            fn(worker._orch, None, None)
            return next(handles)

        setattr(entry, "_has_internal_domains", True)
        patched_setup["load_entry"].return_value = (entry, None)
        patched_setup["assemble"].return_value = ({"chip_orch": object()}, "tensormap_and_ringbuffer", False)
        worker.submit.side_effect = submit
        compiled = _fake_compiled([], [])
        with DistributedWorker(compiled, persistent=True) as rt:
            assert patched_setup["construct"].call_args.kwargs["l2_transport"] is None
            # A cold persistent domain must complete its first Run before sharing windows.
            rt.submit(compiled).result()
            pending = rt.submit(compiled)
            with ThreadPoolExecutor(max_workers=1) as pool:
                try:
                    successor = pool.submit(rt.submit, compiled).result(timeout=10)
                    assert not first.done
                    assert "success_predecessor" not in worker.submit.call_args.kwargs
                    with pytest.raises(TimeoutError):
                        successor.result(timeout=0)
                    second.complete(RuntimeError("failed task"))
                    with pytest.raises(RuntimeError, match="failed task"):
                        successor.result()
                finally:
                    first.complete()
                    if not second.done:
                        second.complete()
            pending.result()
            worker.run.assert_not_called()
            assert worker._orch.get_or_allocate_domain.call_count == 3
            assert sum(c.kwargs.get("kind") == "orch" for c in worker.register.call_args_list) == 1
            assert rt._root._callback is None

    def test_host_domain_reuse_preserves_window_contents(self, patched_setup):
        m = patched_setup
        m["worker"]._live_domains = {}
        orch = _PersistentOrch(m["worker"])

        def worker_submit(fn):
            orch.run(fn)
            return _ImmediateNativeHandle()

        m["worker"].submit.side_effect = worker_submit
        handles = []
        m["load_entry"].return_value = (
            _persistent_entry(256, handles, buffer_nbytes=(64, 192), memory_source="host"),
            None,
        )
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        compiled._distributed_config = DistributedConfig(device_ids=[0, 1])
        rt = DistributedWorker(compiled, persistent=True)
        arg = _resident(rt, (16, 16))
        try:
            rt(arg)
            for data in handles[0].host_data.values():
                data[:] = b"\xa5" * len(data)
            m["worker"].create_buffer.reset_mock()
            rt(arg)
            assert handles[0] is handles[1]
            assert len(orch.allocate_calls) == 1
            assert len(orch.reuse_calls) == 2
            for request in orch.reuse_calls:
                assert request["memory_source"] == "host"
                assert request["workspace_engines"] == ("urma",)
            m["worker"].create_buffer.assert_not_called()
            for data in handles[0].host_data.values():
                assert data == b"\xa5" * 256
        finally:
            rt.close()

    @pytest.mark.parametrize("tensor_source", [False, True])
    def test_initialized_window_is_loaded_only_once(self, patched_setup, tensor_source):
        from pypto.runtime.window_sources import make_window_initializer  # noqa: PLC0415

        m = patched_setup
        m["worker"]._live_domains = {}
        orch = _PersistentOrch(m["worker"])
        m["worker"].submit.side_effect = lambda fn: (orch.run(fn), _ImmediateNativeHandle())[1]
        m["worker"].create_buffer.side_effect = lambda size: _FakeBuffer(0, size, host=True)
        source = torch.tensor(list(b"table"), dtype=torch.uint8) if tensor_source else io.BytesIO(b"table")
        device_entry = _persistent_entry(64, [])
        loaded = []

        def entry(orch, *args, _window_sources, persistent, domain_prefix, **kwargs):
            initializer = make_window_initializer(_window_sources, (("data", "engram", 5),), 1)
            spec = SimpleNamespace(name="data", dtype="opaque", count=5, nbytes=64)
            domain = orch.get_or_allocate_domain(
                name=domain_prefix + "host_table",
                retain_after_run=persistent,
                members=[1],
                window_size=64,
                buffers=[spec],
                memory_source="host",
                workspace_engines=("urma",),
                initializer=initializer,
            )
            loaded.append(domain.host_data[1][:5])
            device_entry(orch, *args, persistent=persistent, domain_prefix=domain_prefix, **kwargs)

        setattr(entry, "_has_internal_domains", True)
        setattr(entry, "_window_source_keys", ("engram",))
        m["load_entry"].return_value = (entry, None)
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        with DistributedWorker(compiled, persistent=True, window_sources={"engram": [source]}) as rt:
            arg = _resident(rt, (16, 16))
            rt(arg)
            # Reuse must neither reread a closed file nor copy mutated tensor data.
            if isinstance(source, torch.Tensor):
                source.zero_()
            else:
                source.close()
            rt(arg)
            assert loaded == [b"table", b"table"]
            assert len(orch.allocate_calls) == 2
            assert len(orch.reuse_calls) == 4

    def test_initialization_does_not_require_private_retention_hooks(self, patched_setup):
        m = patched_setup
        del m["worker"]._live_domains
        del m["worker"]._building_run_resources
        m["load_entry"].return_value = (_persistent_entry(64, []), None)
        compiled = _fake_compiled([_param("a", [16, 16])], [])

        rt = DistributedWorker(compiled, persistent=True)
        m["worker"].init.assert_called_once()
        rt.close()

    def test_request_run_fences_reused_domain(self, patched_setup):
        m = patched_setup
        m["worker"]._live_domains = {}
        orch = _PersistentOrch(m["worker"])
        submit_threads: list[int] = []

        def assert_domain_owned_by_current_run() -> None:
            resources = m["worker"]._building_run_resources
            assert resources.live_domains == {"p0:comm_d0": orch.handles[0]}
            assert orch.handles[0].owner is resources

        def worker_submit(fn):
            submit_threads.append(threading.get_ident())
            orch.run(fn, before_retire=assert_domain_owned_by_current_run)
            return _ImmediateNativeHandle()

        m["worker"].submit.side_effect = worker_submit
        seen_handles: list[Any] = []
        window_size = (1 << 20) + 64
        m["load_entry"].return_value = (
            _persistent_entry(window_size, seen_handles, buffer_nbytes=(1 << 20, 64)),
            None,
        )
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        compiled._distributed_config = DistributedConfig(device_ids=[0, 1])

        rt = DistributedWorker(compiled, persistent=True)
        arg = _resident(rt, (16, 16))
        rt(arg)
        handle = orch.handles[0]
        owner = orch.resources[0]
        assert owner.live_domains == {}
        assert owner.retired
        assert owner.requires_ordered_cleanup
        assert m["worker"]._live_domains == {"p0:comm_d0": handle}
        assert not handle.released
        assert not handle.freed
        rt(arg)
        rt.close()

        assert m["worker"].submit.call_count == 2
        assert submit_threads == [threading.get_ident(), threading.get_ident()]
        assert [call["name"] for call in orch.allocate_calls] == ["p0:comm_d0"]
        assert len(seen_handles) == 2
        assert seen_handles[0] is seen_handles[1]
        # A retained domain survives both request run-fences and is released
        # once when the persistent worker closes.
        assert handle.release_count == 0
        assert handle.close_sweep_count == 1
        assert handle.backend_release_count == 1
        assert handle.freed
        assert m["worker"]._live_domains == {}

    def test_warm_domain_supports_two_bounded_handles_and_single_close_release(self, patched_setup):
        m = patched_setup
        m["worker"]._live_domains = {}
        orch = _PersistentOrch(m["worker"])
        first_native = _ControlledNativeHandle()
        second_native = _ControlledNativeHandle()
        natives = [_ImmediateNativeHandle(), first_native, second_native]

        # The native API must receive the normal submit call, even on reuse.
        def worker_submit(fn):
            orch.run(fn)
            return natives.pop(0)

        m["worker"].submit.side_effect = worker_submit
        seen_handles: list[Any] = []
        m["load_entry"].return_value = (_persistent_entry(64, seen_handles), None)
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        rt = DistributedWorker(compiled, persistent=True)
        arg = _resident(rt, (16, 16))

        rt(arg)
        rt.submit(compiled, arg)
        rt.submit(compiled, arg)
        domain = orch.handles[0]
        assert len(rt._active_dispatch_handles) == 2
        assert len(orch.allocate_calls) == 1
        assert seen_handles == [domain, domain, domain]
        assert len(orch.reuse_calls) == 3
        assert not first_native.result_started.is_set()
        assert all(call["members"] == [0] for call in orch.reuse_calls)
        assert domain.owner is orch.resources[-1]

        closer = threading.Thread(target=rt.close)
        closer.start()
        assert first_native.result_started.wait(timeout=2)
        first_native.complete()
        assert second_native.result_started.wait(timeout=2)
        second_native.complete()
        closer.join(timeout=2)

        assert not closer.is_alive()
        assert domain.close_sweep_count == 1
        assert domain.backend_release_count == 1
        assert domain.freed

    def test_task_args_stay_alive_through_request_drain(self, patched_setup):
        m = patched_setup
        m["worker"]._live_domains = {}
        orch = _PersistentOrch(m["worker"])
        task_args_ref = None

        class TaskArgsSentinel:
            pass

        def entry(
            orch,
            _args,
            config,
            *,
            tensors,
            callables,
            sub_ids,
            _keep,
            world_size,
        ):
            del orch, _args, config, tensors, callables, sub_ids, world_size
            nonlocal task_args_ref
            task_args = TaskArgsSentinel()
            task_args_ref = weakref.ref(task_args)
            _keep.append(task_args)

        def assert_task_args_alive() -> None:
            assert task_args_ref is not None
            assert task_args_ref() is not None

        native = _ControlledNativeHandle(on_result=assert_task_args_alive)

        def worker_submit(fn):
            orch.run(fn, before_retire=assert_task_args_alive)
            native.complete()
            return native

        m["worker"].submit.side_effect = worker_submit
        m["load_entry"].return_value = (entry, None)
        compiled = _fake_compiled([_param("a", [16, 16])], [])

        rt = DistributedWorker(compiled, persistent=True)
        rt(_resident(rt, (16, 16)))

        assert task_args_ref is not None
        # Once the caller waits the handle, its bounded frame releases the
        # request keepalive instead of retaining it for the worker lifetime.
        assert task_args_ref() is None
        rt.close()

    def test_multi_program_domains_are_isolated_and_reused(self, patched_setup):
        m = patched_setup
        m["worker"]._live_domains = {}
        orch = _PersistentOrch(m["worker"])
        m["worker"].submit.side_effect = lambda fn: (orch.run(fn), _ImmediateNativeHandle())[1]
        seen_a: list[Any] = []
        seen_b: list[Any] = []
        m["load_entry"].side_effect = [
            (_persistent_entry(64, seen_a), None),
            (_persistent_entry(128, seen_b), None),
        ]
        compiled_a = _fake_compiled([_param("a", [16, 16])], [])
        compiled_b = _fake_compiled([_param("b", [16, 16])], [])
        compiled_a._distributed_config = DistributedConfig(device_ids=[0, 1])
        compiled_b._distributed_config = DistributedConfig(device_ids=[0, 1])
        rt = DistributedWorker(
            [compiled_a, compiled_b],
            persistent=True,
        )
        arg = _resident(rt, (16, 16))
        rt.run(compiled_a, arg)
        rt.run(compiled_b, arg)
        rt.run(compiled_a, arg)
        rt.close()

        assert m["worker"].submit.call_count == 3
        assert [call["name"] for call in orch.allocate_calls] == ["p0:comm_d0", "p1:comm_d0"]
        assert seen_a[0] is seen_a[1]
        assert seen_a[0] is not seen_b[0]
        # Isolation does not change final ownership: each retained domain is
        # released exactly once when the shared persistent worker closes.
        assert [handle.release_count for handle in orch.handles] == [0, 0]
        assert [handle.close_sweep_count for handle in orch.handles] == [1, 1]
        assert [handle.backend_release_count for handle in orch.handles] == [1, 1]

    def test_domain_release_error_reaches_close(self, patched_setup):
        m = patched_setup
        m["worker"]._live_domains = {}
        orch = _PersistentOrch(m["worker"])
        m["worker"].submit.side_effect = lambda fn: (orch.run(fn), _ImmediateNativeHandle())[1]
        m["load_entry"].return_value = (_persistent_entry(64, []), None)
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        rt = DistributedWorker(compiled, persistent=True)
        rt(_resident(rt, (16, 16)))
        handle = orch.handles[0]
        handle.release_error = RuntimeError("persistent domain release failed")

        with pytest.raises(RuntimeError, match="persistent domain release failed"):
            rt.close()

        assert handle.release_count == 0
        assert handle.close_sweep_count == 1
        assert handle.backend_release_count == 1
        assert not handle.freed
        assert m["worker"]._live_domains == {"p0:comm_d0": handle}
        m["worker"].close.assert_called_once_with()

    def test_dispatch_error_defers_domain_to_worker_close(self, patched_setup):
        m = patched_setup
        m["worker"]._live_domains = {}
        orch = _PersistentOrch(m["worker"])
        m["worker"].submit.side_effect = lambda fn: (orch.run(fn), _ImmediateNativeHandle())[1]

        acquire = _persistent_entry(64, [])

        def failing_entry(*args, **kwargs):
            acquire(*args, **kwargs)
            raise RuntimeError("persistent dispatch failed")

        setattr(failing_entry, "_has_internal_domains", True)
        m["load_entry"].return_value = (failing_entry, None)
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        rt = DistributedWorker(compiled, persistent=True)
        arg = _resident(rt, (16, 16))

        with pytest.raises(RuntimeError, match="persistent dispatch failed"):
            rt(arg)
        handle = orch.handles[0]
        owner = orch.resources[0]
        assert owner.retired
        assert owner.live_domains == {}
        assert handle.release_count == 0
        assert handle.close_sweep_count == 0
        assert m["worker"]._live_domains == {"p0:comm_d0": handle}

        rt.close()

        # A failed request never calls handle.release(): even a conservatively
        # unretired owner must stay globally reachable for whole-tree teardown.
        assert handle.release_count == 0
        assert handle.close_sweep_count == 1
        assert handle.backend_release_count == 1
        assert handle.freed
        assert m["worker"]._live_domains == {}
        assert m["worker"].submit.call_count == 1

    def test_abandoned_run_keeps_domain_reachable_for_worker_close(self, patched_setup):
        m = patched_setup
        orch = _PersistentOrch(m["worker"])
        m["worker"].submit.side_effect = orch.run_with_abandoned_finalization
        m["load_entry"].return_value = (_persistent_entry(64, []), None)
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        rt = DistributedWorker(compiled, persistent=True)
        arg = _resident(rt, (16, 16))

        with pytest.raises(RuntimeError, match="run finalization abandoned"):
            rt(arg)

        handle = orch.handles[0]
        owner = orch.resources[0]
        assert not owner.retired
        # An unfinished run keeps its ownership claim until Simpler drains it.
        assert owner.live_domains == {"p0:comm_d0": handle}
        assert owner.pending_release_domains == []
        assert handle.release_count == 0
        assert m["worker"]._live_domains == {"p0:comm_d0": handle}

        rt.close()

        assert handle.release_count == 0
        assert handle.close_sweep_count == 1
        assert handle.backend_release_count == 1
        assert handle.freed
        assert m["worker"]._live_domains == {}

    def test_native_failure_waits_for_handle_finalization(self, patched_setup):
        m = patched_setup
        m["worker"]._live_domains = {}
        native = _ControlledNativeHandle()

        def worker_submit(fn):
            del fn
            return native

        m["worker"].submit.side_effect = worker_submit

        def persistent_entry(
            orch,
            _args,
            config,
            *,
            tensors,
            callables,
            sub_ids,
            _keep,
            world_size,
        ):
            del orch, _args, config, tensors, callables, sub_ids, _keep, world_size

        m["load_entry"].return_value = (persistent_entry, None)
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        rt = DistributedWorker(compiled, persistent=True)
        arg = _resident(rt, (16, 16))
        caller_done = threading.Event()
        errors: list[BaseException] = []

        def call_worker() -> None:
            try:
                rt(arg)
            except BaseException as exc:  # noqa: BLE001 - asserted below
                errors.append(exc)
            finally:
                caller_done.set()

        caller = threading.Thread(target=call_worker)
        caller.start()
        assert native.result_started.wait(timeout=2)
        # A native failure is not published while its handle is still running.
        assert not caller_done.is_set()

        native.complete(RuntimeError("persistent dispatch failed before cleanup"))
        caller.join(timeout=2)
        assert not caller.is_alive()
        assert caller_done.is_set()
        assert len(errors) == 1
        assert isinstance(errors[0], RuntimeError)
        assert str(errors[0]) == "persistent dispatch failed before cleanup"
        rt.close()


class TestNamedInheritedHostRanges:
    """The zero-copy H2D/D2H path and, more importantly, where it must NOT engage.

    Staging a copy through shm costs a full host-side memcpy of the payload, which a
    fork-inherited MAP_SHARED range does not need. The boundary matters more than the
    optimisation: a MAP_PRIVATE range is inherited too, but copy-on-write freezes the
    child's view at fork, so naming one would upload stale bytes the moment the parent
    writes. These tests pin that boundary.
    """

    @staticmethod
    def _dev(rt):
        return _resident(rt, (4, 4))

    def test_copy_to_names_a_contained_shared_range(self, patched_setup):
        host = torch.zeros(4, 4, dtype=torch.float32).share_memory_()
        rt = DistributedWorker(_fake_compiled([_param("a", [4, 4])], []), inherited_host_tensors=[host])
        dev = self._dev(rt)
        nbytes = host.numel() * host.element_size()
        patched_setup["worker"].create_buffer.reset_mock()

        rt.copy_to(dev.data_ptr, host.data_ptr(), nbytes)

        named = patched_setup["worker"].copy_to.call_args.args[1]
        assert isinstance(named, _NamedHostRange)
        assert (named.base, named.nbytes) == (host.data_ptr(), nbytes)
        # One registered span has one descriptor in both copy directions.
        assert (named.backend_kind, named.access) == ("FORK_SHM", "READWRITE")
        # The point of naming it: no staging buffer is created at all.
        patched_setup["worker"].create_buffer.assert_not_called()
        rt.close()

    def test_copy_to_stages_an_unlisted_range(self, patched_setup):
        # Reachability, not backing: a tensor the caller never listed has no guarantee attached,
        # so it stages and the memmove reads the parent's current contents.
        #
        # This replaces test_copy_to_stages_a_private_inherited_range, which asserted the
        # opposite for a *listed* private tensor: that listing a MAP_PRIVATE range was safe
        # because the runtime would infer it from `is_shared()` and stage it anyway. Under the
        # caller-guarantee contract that inference is gone, so a listed private range is now
        # named and uploads stale bytes. That is a deliberate narrowing of the contract, agreed
        # in review; if it is ever rejected, restore the `is_shared()` gate in
        # `_named_host_buffer` rather than weakening this test.
        host = torch.zeros(4, 4, dtype=torch.float32)
        rt = DistributedWorker(_fake_compiled([_param("a", [4, 4])], []))
        dev = self._dev(rt)
        nbytes = host.numel() * host.element_size()
        host.fill_(1.0)

        rt.copy_to(dev.data_ptr, host.data_ptr(), nbytes)

        staged = patched_setup["worker"].copy_to.call_args.args[1]
        assert not isinstance(staged, _NamedHostRange)
        assert ctypes.string_at(staged.base, nbytes) == ctypes.string_at(host.data_ptr(), nbytes)
        rt.close()

    def test_a_listed_range_is_named_even_when_not_shared(self, patched_setup):
        """The case no portable check can reach: safe to name, but `is_shared()` says otherwise.

        A read-only `MAP_SHARED` file mapping wrapped through `mmap` + `from_numpy` is shared at
        the OS level and reports `is_shared() == False`. Listing it is the caller's guarantee,
        so it is named rather than staged — which is the whole point of the facility.
        """
        host = torch.zeros(4, 4, dtype=torch.float32)  # NOT torch-shared
        rt = DistributedWorker(
            _fake_compiled([_param("a", [4, 4])], []),
            inherited_host_tensors=[host],
        )
        dev = self._dev(rt)
        nbytes = host.numel() * host.element_size()
        patched_setup["worker"].create_buffer.reset_mock()

        rt.copy_to(dev.data_ptr, host.data_ptr(), nbytes)

        named = patched_setup["worker"].copy_to.call_args.args[1]
        assert isinstance(named, _NamedHostRange)
        assert (named.base, named.nbytes) == (host.data_ptr(), nbytes)
        patched_setup["worker"].create_buffer.assert_not_called()
        rt.close()

    def test_a_read_back_into_a_listed_range_is_named(self, patched_setup):
        """Both directions, deliberately: one guarantee, no direction rule.

        The guarantee is about visibility, so it holds whichever way the bytes move. Writability
        is the MMU's business — a range mapped MAP_SHARED from a read-only fd faults on write
        instead of corrupting anything, so the runtime does not need to police it.
        """
        host = torch.zeros(4, 4, dtype=torch.float32)
        rt = DistributedWorker(
            _fake_compiled([_param("a", [4, 4])], []),
            inherited_host_tensors=[host],
        )
        dev = self._dev(rt)
        nbytes = host.numel() * host.element_size()

        rt.copy_from(host.data_ptr(), dev.data_ptr, nbytes)

        assert isinstance(patched_setup["worker"].copy_from.call_args.args[0], _NamedHostRange)
        rt.close()

    def test_a_named_upload_source_uses_the_shared_readwrite_descriptor(self, patched_setup):
        """An upload reuses the span's direction-independent descriptor."""
        host = torch.zeros(4, 4, dtype=torch.float32)
        rt = DistributedWorker(
            _fake_compiled([_param("a", [4, 4])], []),
            inherited_host_tensors=[host],
        )
        dev = self._dev(rt)
        nbytes = host.numel() * host.element_size()

        rt.copy_to(dev.data_ptr, host.data_ptr(), nbytes)

        named = patched_setup["worker"].copy_to.call_args.args[1]
        assert (named.backend_kind, named.access) == ("FORK_SHM", "READWRITE")
        rt.close()

    def test_a_named_read_back_destination_is_granted_readwrite(self, patched_setup):
        """A destination is written, so the descriptor must say so."""
        host = torch.zeros(4, 4, dtype=torch.float32).share_memory_()
        rt = DistributedWorker(_fake_compiled([_param("a", [4, 4])], []), inherited_host_tensors=[host])
        dev = self._dev(rt)
        nbytes = host.numel() * host.element_size()

        rt.copy_from(host.data_ptr(), dev.data_ptr, nbytes)

        named = patched_setup["worker"].copy_from.call_args.args[0]
        assert (named.backend_kind, named.access) == ("FORK_SHM", "READWRITE")
        rt.close()

    def test_an_unverifiable_listed_tensor_warns_once(self, patched_setup):
        """`is_shared()` survives as a best-effort signal: False is inconclusive, so warn.

        One warning per worker, not per tensor and not per copy, and it neither rejects the
        tensor nor falls back to staging — falling back would silently reinstate the copy this
        facility removes.
        """
        unverifiable = torch.zeros(4, 4, dtype=torch.float32)
        confirmed = torch.zeros(4, 4, dtype=torch.float32).share_memory_()

        with pytest.warns(RuntimeWarning, match="cannot be verified as cross-process visible") as rec:
            rt = DistributedWorker(
                _fake_compiled([_param("a", [4, 4])], []),
                inherited_host_tensors=[unverifiable, confirmed],
            )

        assert len(rec) == 1
        assert "1 of 2" in str(rec[0].message)
        dev = self._dev(rt)
        nbytes = unverifiable.numel() * unverifiable.element_size()
        rt.copy_to(dev.data_ptr, unverifiable.data_ptr(), nbytes)
        assert isinstance(patched_setup["worker"].copy_to.call_args.args[1], _NamedHostRange)
        rt.close()

    def test_all_confirmed_tensors_warn_not_at_all(self, patched_setup):
        """`is_shared() == True` is conclusive, so there is nothing to caveat."""
        host = torch.zeros(4, 4, dtype=torch.float32).share_memory_()

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rt = DistributedWorker(
                _fake_compiled([_param("a", [4, 4])], []),
                inherited_host_tensors=[host],
            )
        rt.close()

    def test_a_listed_range_must_still_be_inherited(self, patched_setup):
        """The guarantee says nothing about reachability: a post-fork tensor has no mapping in
        the child, so it stages regardless of what the caller promises."""
        host = torch.zeros(4, 4, dtype=torch.float32)
        rt = DistributedWorker(_fake_compiled([_param("a", [4, 4])], []))
        dev = self._dev(rt)
        nbytes = host.numel() * host.element_size()

        rt.copy_to(dev.data_ptr, host.data_ptr(), nbytes)

        assert not isinstance(patched_setup["worker"].copy_to.call_args.args[1], _NamedHostRange)
        rt.close()

    def test_listing_a_range_does_not_name_its_neighbours(self, patched_setup):
        """The guarantee is per listed range, so an unlisted tensor still stages."""
        listed = torch.zeros(4, 4, dtype=torch.float32)
        other = torch.zeros(4, 4, dtype=torch.float32)
        rt = DistributedWorker(
            _fake_compiled([_param("a", [4, 4])], []),
            inherited_host_tensors=[listed],
        )
        dev = self._dev(rt)
        nbytes = other.numel() * other.element_size()

        rt.copy_to(dev.data_ptr, other.data_ptr(), nbytes)

        assert not isinstance(patched_setup["worker"].copy_to.call_args.args[1], _NamedHostRange)
        rt.close()

    def test_a_range_listed_through_prepare_is_named(self, patched_setup):
        """End to end through the documented entry point, not just the constructor."""
        from pypto.ir import DistributedCompiledProgram  # noqa: PLC0415

        host = torch.zeros(4, 4, dtype=torch.float32).share_memory_()
        rt = DistributedCompiledProgram.prepare(
            _fake_compiled([_param("a", [4, 4])], []),
            inherited_host_tensors=[host],
        )
        dev = self._dev(rt)
        nbytes = host.numel() * host.element_size()
        patched_setup["worker"].create_buffer.reset_mock()

        rt.copy_to(dev.data_ptr, host.data_ptr(), nbytes)

        assert isinstance(patched_setup["worker"].copy_to.call_args.args[1], _NamedHostRange)
        patched_setup["worker"].create_buffer.assert_not_called()
        rt.close()

    def test_the_same_span_in_both_directions_reuses_one_buffer(self, patched_setup):
        """One memory span has one READWRITE descriptor in both copy directions."""
        host = torch.zeros(4, 4, dtype=torch.float32).share_memory_()
        rt = DistributedWorker(_fake_compiled([_param("a", [4, 4])], []), inherited_host_tensors=[host])
        dev = self._dev(rt)
        nbytes = host.numel() * host.element_size()

        rt.copy_to(dev.data_ptr, host.data_ptr(), nbytes)
        rt.copy_from(host.data_ptr(), dev.data_ptr, nbytes)

        src = patched_setup["worker"].copy_to.call_args.args[1]
        dst = patched_setup["worker"].copy_from.call_args.args[0]
        assert (src.access, dst.access) == ("READWRITE", "READWRITE")
        assert src is dst

        # Re-copying either direction must still reuse the span's Buffer object.
        rt.copy_to(dev.data_ptr, host.data_ptr(), nbytes)
        assert patched_setup["worker"].copy_to.call_args.args[1] is src
        rt.close()

    def test_copy_to_stages_a_partially_overlapping_range(self, patched_setup):
        host = torch.zeros(8, dtype=torch.float32).share_memory_()
        rt = DistributedWorker(_fake_compiled([_param("a", [4, 4])], []), inherited_host_tensors=[host])
        dev = self._dev(rt)
        nbytes = host.numel() * host.element_size()
        patched_setup["worker"].create_buffer.reset_mock()

        # Starts inside the span but runs past its end: naming it would hand the child a
        # Buffer longer than the mapping it vouches for.
        rt.copy_to(dev.data_ptr, host.data_ptr() + 4, nbytes)

        assert not isinstance(patched_setup["worker"].copy_to.call_args.args[1], _NamedHostRange)
        patched_setup["worker"].create_buffer.assert_called_once()
        rt.close()

    def test_copy_from_names_a_shared_range(self, patched_setup):
        host = torch.zeros(4, 4, dtype=torch.float32).share_memory_()
        rt = DistributedWorker(_fake_compiled([_param("a", [4, 4])], []), inherited_host_tensors=[host])
        dev = self._dev(rt)
        nbytes = host.numel() * host.element_size()
        patched_setup["worker"].create_buffer.reset_mock()

        rt.copy_from(host.data_ptr(), dev.data_ptr, nbytes)

        named = patched_setup["worker"].copy_from.call_args.args[0]
        assert isinstance(named, _NamedHostRange)
        assert named.backend_kind == "FORK_SHM"
        patched_setup["worker"].create_buffer.assert_not_called()
        rt.close()

    def test_releasing_inherited_refs_sends_later_copies_back_to_staging(self, patched_setup):
        host = torch.zeros(4, 4, dtype=torch.float32).share_memory_()
        rt = DistributedWorker(_fake_compiled([_param("a", [4, 4])], []), inherited_host_tensors=[host])
        dev = self._dev(rt)
        nbytes = host.numel() * host.element_size()

        rt.release_inherited_host_tensor_refs()
        rt.copy_to(dev.data_ptr, host.data_ptr(), nbytes)

        # The parent has dropped its references, so nobody vouches for the mapping anymore.
        assert not isinstance(patched_setup["worker"].copy_to.call_args.args[1], _NamedHostRange)
        rt.close()

    def test_one_range_keeps_one_buffer_across_copies(self, patched_setup):
        """Re-copying a range must reuse its Buffer object, not mint a new one.

        Two reasons, both in the consumer: ``ImportRegistry.materialize`` refuses a second
        descriptor for an identity it already handed out, so a fresh id per copy would make the
        second copy of a range fail outright; and a consumer only drops an entry when the owner
        releases the Buffer, which the named path never does — so per-copy identities would
        leave one permanent ``ImportedBuffer`` per copy in every chip child. A per-step D2H
        read-back would grow that registry for the life of the process.
        """
        host = torch.zeros(4, 4, dtype=torch.float32).share_memory_()
        rt = DistributedWorker(_fake_compiled([_param("a", [4, 4])], []), inherited_host_tensors=[host])
        dev = self._dev(rt)
        nbytes = host.numel() * host.element_size()

        rt.copy_to(dev.data_ptr, host.data_ptr(), nbytes)
        first = patched_setup["worker"].copy_to.call_args.args[1]
        rt.copy_to(dev.data_ptr, host.data_ptr(), nbytes)
        second = patched_setup["worker"].copy_to.call_args.args[1]

        assert first is second
        rt.close()

    @pytest.mark.parametrize(
        "views",
        [("overlapping", slice(0, 3), slice(1, 4)), ("disjoint", slice(0, 2), slice(2, 4))],
    )
    def test_views_of_one_storage_reuse_one_buffer(self, patched_setup, views):
        """A listed view names its whole storage, so any set of views yields one Buffer.

        The disjoint case is the one a range-overlap heuristic gets wrong: ``host[:2]`` and
        ``host[2:]`` do not intersect, yet they are one allocation and must not be named twice.
        """
        _label, first_view, second_view = views
        host = torch.zeros(4, 4, dtype=torch.float32).share_memory_()
        rt = DistributedWorker(
            _fake_compiled([_param("a", [4, 4])], []),
            inherited_host_tensors=[host[first_view], host[second_view]],
        )
        dev = self._dev(rt)
        nbytes = host.numel() * host.element_size()
        half = nbytes // 2

        rt.copy_to(dev.data_ptr, host.data_ptr(), half)
        first_call = patched_setup["worker"].copy_to.call_args
        rt.copy_to(dev.data_ptr, host.data_ptr() + half, half)
        second_call = patched_setup["worker"].copy_to.call_args

        first = first_call.args[1]
        second = second_call.args[1]
        assert (first.base, first.nbytes) == (host.data_ptr(), nbytes)
        assert first is second
        assert first_call.kwargs["src_offset"] == 0
        assert second_call.kwargs["src_offset"] == half
        rt.close()

    def test_a_read_only_listing_is_named_read_and_refuses_a_read_back(self, patched_setup):
        """A ReadOnlyHostTensor span uploads in place but is refused as a D2H destination.

        One Buffer carries one access mode, so the marker is the only way to say a shared
        backing is not writable; declaring it READWRITE would grant the child a write right
        over memory that faults on the store.
        """
        host = torch.zeros(4, 4, dtype=torch.float32).share_memory_()
        rt = DistributedWorker(
            _fake_compiled([_param("a", [4, 4])], []),
            inherited_host_tensors=[ReadOnlyHostTensor(host)],
        )
        dev = self._dev(rt)
        nbytes = host.numel() * host.element_size()

        rt.copy_to(dev.data_ptr, host.data_ptr(), nbytes)
        named = patched_setup["worker"].copy_to.call_args.args[1]
        assert (named.backend_kind, named.access) == ("FORK_SHM", "READ")
        patched_setup["worker"].create_buffer.assert_not_called()

        with pytest.raises(ValueError, match="ReadOnlyHostTensor"):
            rt.copy_from(host.data_ptr(), dev.data_ptr, nbytes)
        rt.close()

    def test_one_allocation_listed_both_ways_is_refused(self, patched_setup):
        """One allocation has one access mode, so a contradictory listing cannot be resolved."""
        host = torch.zeros(4, 4, dtype=torch.float32).share_memory_()
        with pytest.raises(ValueError, match="one allocation has one access mode"):
            DistributedWorker(
                _fake_compiled([_param("a", [4, 4])], []),
                inherited_host_tensors=[host, ReadOnlyHostTensor(host[1:])],
            )

    def test_a_read_only_marking_leaves_other_allocations_writable(self, patched_setup):
        """The marker is per allocation, not a mode for the whole list."""
        weights = torch.zeros(4, 4, dtype=torch.float32).share_memory_()
        cache = torch.zeros(4, 4, dtype=torch.float32).share_memory_()
        rt = DistributedWorker(
            _fake_compiled([_param("a", [4, 4])], []),
            inherited_host_tensors=[ReadOnlyHostTensor(weights), cache],
        )
        dev = self._dev(rt)
        nbytes = cache.numel() * cache.element_size()

        rt.copy_from(cache.data_ptr(), dev.data_ptr, nbytes)
        named = patched_setup["worker"].copy_from.call_args.args[0]
        assert (named.base, named.access) == (cache.data_ptr(), "READWRITE")

        with pytest.raises(ValueError, match="ReadOnlyHostTensor"):
            rt.copy_from(weights.data_ptr(), dev.data_ptr, nbytes)
        rt.close()

    def test_concurrent_sub_ranges_share_one_identity_and_keep_their_offsets(self, patched_setup):
        """Concurrent shard resolution reuses one span identity without losing offsets."""
        host = torch.zeros(64, 4, dtype=torch.float32).share_memory_()
        rt = DistributedWorker(_fake_compiled([_param("a", [4, 4])], []), inherited_host_tensors=[host])
        row = 4 * host.element_size()
        rows = 64
        seen: list[tuple[int, int]] = []
        lock = threading.Lock()

        def _copy(index: int) -> None:
            offset = host.data_ptr() + index * row
            named = rt._named_host_buffer(offset, row)
            assert named is not None
            buffer, relative_offset, _read_only = named
            with lock:
                seen.append((relative_offset, id(buffer)))

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(_copy, range(rows)))

        buffer_ids = [buffer_id for _, buffer_id in seen]
        assert len(seen) == rows
        assert len(set(buffer_ids)) == 1
        assert {offset for offset, _ in seen} == {index * row for index in range(rows)}
        rt.close()

    def test_buffer_cache_is_dropped_with_the_ranges_it_names(self, patched_setup):
        """After the parent releases its references, nothing may keep naming those ranges."""
        host = torch.zeros(4, 4, dtype=torch.float32).share_memory_()
        rt = DistributedWorker(_fake_compiled([_param("a", [4, 4])], []), inherited_host_tensors=[host])
        dev = self._dev(rt)
        nbytes = host.numel() * host.element_size()
        rt.copy_to(dev.data_ptr, host.data_ptr(), nbytes)
        assert rt._named_host_buffers

        rt.release_inherited_host_tensor_refs()

        assert not rt._named_host_buffers
        rt.close()


class TestDeviceMemoryInfo:
    """``DistributedWorker.device_memory_info`` forwards a device-wide HBM query.

    Distinct from ``committed_device_memory``, which reports only what this
    worker's own allocator committed; this one is what the driver sees for the
    whole card, so a serving process can size a KV cache against it.
    """

    @staticmethod
    def _worker(patched_setup):
        return DistributedWorker(_fake_compiled([_param("a", [16, 16])], []))

    def test_forwards_the_logical_worker_id_unchanged(self, patched_setup):
        """The id names a logical chip worker, so it must not be remapped on the way down."""
        m = patched_setup
        m["worker"].device_memory_info.return_value = SimpleNamespace(free_bytes=1024, total_bytes=4096)
        rt = self._worker(patched_setup)

        rt.device_memory_info(3)

        m["worker"].device_memory_info.assert_called_once_with(3)
        rt.close()

    def test_defaults_to_worker_zero(self, patched_setup):
        m = patched_setup
        m["worker"].device_memory_info.return_value = SimpleNamespace(free_bytes=1, total_bytes=2)
        rt = self._worker(patched_setup)

        rt.device_memory_info()

        m["worker"].device_memory_info.assert_called_once_with(0)
        rt.close()

    def test_returns_plain_ints_not_the_simpler_struct(self, patched_setup):
        """simpler answers with a ``DeviceMemoryInfo``; callers are promised ints.

        Returning the struct would leak a simpler type through the facade, which is
        the coupling this method exists to avoid.
        """
        m = patched_setup
        m["worker"].device_memory_info.return_value = SimpleNamespace(free_bytes=1234, total_bytes=5678)
        rt = self._worker(patched_setup)

        free, total = rt.device_memory_info(0)

        assert (free, total) == (1234, 5678)
        assert type(free) is int and type(total) is int
        rt.close()

    def test_normalizes_non_int_byte_counts(self, patched_setup):
        """A binding may hand back a numpy-ish scalar; the tuple stays plain ints."""

        class _IntLike:
            def __init__(self, value):
                self._value = value

            def __index__(self):
                return self._value

            __int__ = __index__

        m = patched_setup
        m["worker"].device_memory_info.return_value = SimpleNamespace(
            free_bytes=_IntLike(7), total_bytes=_IntLike(9)
        )
        rt = self._worker(patched_setup)

        free, total = rt.device_memory_info(0)

        assert (free, total) == (7, 9)
        assert type(free) is int and type(total) is int
        rt.close()

    def test_rejects_use_after_close(self, patched_setup):
        """Consistent with every other DistributedWorker method."""
        m = patched_setup
        m["worker"].device_memory_info.return_value = SimpleNamespace(free_bytes=1, total_bytes=2)
        rt = self._worker(patched_setup)
        rt.close()

        with pytest.raises(RuntimeError, match="after close"):
            rt.device_memory_info(0)

    def test_propagates_unsupported_backend(self, patched_setup):
        """Simulator backends have no device-wide memory to report.

        The error must reach the caller: a swallowed one would look like a card
        with no free memory.
        """
        m = patched_setup
        m["worker"].device_memory_info.side_effect = NotImplementedError(
            "device_memory_info is not supported on simulator backends"
        )
        rt = self._worker(patched_setup)

        with pytest.raises(NotImplementedError, match="simulator backends"):
            rt.device_memory_info(0)
        rt.close()

    def test_does_not_soften_a_failed_query_into_zero(self, patched_setup):
        """``committed_device_memory`` answers 0 when it cannot ask; this must not.

        A caller sizing an allocation from a fabricated ``(0, 0)`` would silently
        under-allocate instead of failing, so the runtime error propagates.
        """
        m = patched_setup
        m["worker"].device_memory_info.side_effect = RuntimeError("query failed")
        rt = self._worker(patched_setup)

        with pytest.raises(RuntimeError, match="query failed"):
            rt.device_memory_info(0)
        rt.close()


def test_host_domain_runtime_capability_check():
    class OldOrch:
        def allocate_domain(self, *, workers, window_size):
            raise AssertionError("validation must not allocate")

    class NewOrch:
        def allocate_domain(self, *, memory_source, workspace_engines):
            raise AssertionError("validation must not allocate")

    setattr(NewOrch, "get_or_allocate_domain", NewOrch.allocate_domain)
    with pytest.raises(RuntimeError, match="#2913"):
        validate_host_domain_runtime(OldOrch())
    validate_host_domain_runtime(NewOrch())
    with pytest.raises(RuntimeError, match="#2939"):
        validate_host_domain_runtime(NewOrch(), initialized=True)

    class InitializingOrch:
        def allocate_domain(self, *, memory_source, workspace_engines, initializer):
            raise AssertionError("validation must not allocate")

        get_or_allocate_domain = allocate_domain

    validate_host_domain_runtime(InitializingOrch, initialized=True)


def test_a3_host_peer_window_with_explicit_sdma(patched_setup, monkeypatch, tmp_path):
    from pypto.runtime import DomainBufferSpec  # noqa: PLC0415

    # remote_load requires mapped peers but does not request a prefetch workspace.
    param = _ParamInfo("table", ParamDirection.In, (4,), DataType.FP32, "ND", is_distributed=True)
    compiled = _fake_compiled([param], [])
    compiled.output_dir = tmp_path
    compiled.platform = "a2a3"
    compiled._distributed_config = DistributedConfig(device_ids=[0, 1])
    patched_setup["assemble"].return_value = ({"chip": object()}, "tensormap_and_ringbuffer", False)
    entry, _ = patched_setup["load_entry"].return_value
    entry._window_requirements = {0: (True, (), "mapped")}

    monkeypatch.setitem(
        sys.modules, "simpler.comm_domain", SimpleNamespace(normalize_workspace_engines=tuple)
    )
    interface = sys.modules["simpler.task_interface"]
    monkeypatch.setattr(interface, "MAX_TENSOR_DIMS", 5, raising=False)
    monkeypatch.setattr(interface, "AddressSpace", SimpleNamespace(HOST="host"), raising=False)
    monkeypatch.setattr(interface, "CommBufferSpec", SimpleNamespace, raising=False)
    allocate = patched_setup["worker"]._orch.allocate_domain
    native = allocate.return_value
    native.ref = MagicMock(owner_instance_id=b"instance", domain_id=1, generation=1)
    native.freed = False
    native.release.side_effect = lambda: setattr(native, "freed", True)

    with DistributedWorker(compiled, enable_sdma=True) as worker:
        assert patched_setup["construct"].call_args.kwargs["l2_transport"] is None
        with worker.create_comm_domain(
            members=[0, 1],
            buffers=[DomainBufferSpec("table", (4,), DataType.FP32)],
            memory_source="host",
            workspace_engines=("sdma",),
            window_sources={"table": [torch.zeros(4), torch.ones(4)]},
        ) as domain:
            assert allocate.call_args.kwargs["workspace_engines"] == ("sdma",)
            worker.submit(compiled, domain.tensor("table")).result()
            patched_setup["submit_dispatch"].assert_called_once()


def _external_window_domain(worker, domain_id, names=("table",)):
    from pypto.runtime.comm_domain import (  # noqa: PLC0415
        CommDomain,
        DomainBufferSpec,
        DomainState,
        build_domain_layout,
    )

    slots, _ = build_domain_layout([DomainBufferSpec(name, (4,), DataType.FP32) for name in names])
    domain = CommDomain(worker, (0,), slots, "device", ())
    domain._native = MagicMock(freed=False)
    domain._native.release.side_effect = lambda: setattr(domain._native, "freed", True)
    domain._ref = MagicMock(owner_instance_id=b"instance", domain_id=domain_id, generation=1)
    domain._state = DomainState.LIVE
    worker._external_domains[domain.ref] = domain
    return domain


@pytest.fixture
def external_window_worker(patched_setup, tmp_path, request):
    direction = getattr(request, "param", ParamDirection.In)
    param = _ParamInfo("a", direction, (4,), DataType.FP32, "ND", is_distributed=True)
    compiled = _fake_compiled([param], [])
    compiled.output_dir = tmp_path
    compiled.platform = "a2a3"
    entry, _ = patched_setup["load_entry"].return_value
    entry._window_requirements = {0: (True, (), None)}
    patched_setup["worker"]._accepted_run_handles = set()
    patched_setup["worker"]._abandoned_run_handles = []
    patched_setup["worker"]._hierarchical_start_cv = threading.Condition()
    with DistributedWorker(compiled) as worker:
        yield worker, compiled, _external_window_domain(worker, 10)


def test_bound_static_windows_copy_entry_and_track_release(
    patched_setup, external_window_worker, monkeypatch
):
    rt, compiled, domain = external_window_worker
    with pytest.raises(TypeError, match="requires DomainTensor"):
        rt.bind_tensors(compiled, torch.zeros(4).share_memory_())
    copies = [object(), object(), object()]
    template = MagicMock()
    template._copy_for_submit.side_effect = copies
    monkeypatch.setattr(sys.modules["simpler.task_interface"], "TaskArgs", lambda: template)
    binding = rt.bind_tensors(compiled, domain.tensor("table"))
    submit = patched_setup["submit_dispatch"]
    with patch("pypto.runtime.distributed_runner.pack_window_args", side_effect=AssertionError("repacked")):
        first = rt.submit(compiled, binding)
        second = rt.submit(compiled, binding)
        assert [c.kwargs["entry_args"] for c in submit.call_args_list] == copies[:2]
        domain.release()
        assert first.done and second.done
        with pytest.raises(RuntimeError, match="released"):
            rt.submit(compiled, binding)
    assert submit.call_count == 2
    assert not any(frame.in_use for frame in rt._dispatch_frames)


def test_bound_windows_replace_only_scalar_slots(patched_setup, monkeypatch):
    # The mock native boundary records the complete uint64 vector. In particular,
    # a negative int32 occupies only the low 32 bits of its slot.
    task_interface = sys.modules["simpler.task_interface"]
    template = MagicMock()
    words: list[int] = []

    def encode(value):
        return value if isinstance(value, int) else int.from_bytes(bytes(value), sys.byteorder)

    template.add_scalar.side_effect = lambda value: words.append(encode(value))
    template.scalar_count.side_effect = lambda: len(words)
    template.scalar.side_effect = words.__getitem__
    template._with_scalar_values.side_effect = tuple
    monkeypatch.setattr(task_interface, "TaskArgs", lambda: template)
    monkeypatch.setattr(task_interface, "scalar_to_uint64", encode, raising=False)
    params = [
        _ParamInfo("a", ParamDirection.In, (4,), DataType.FP32, "ND", is_distributed=True),
        _ParamInfo("n", ParamDirection.In, None, DataType.INT32),
        _param("x", [4]),
        _ParamInfo("b", ParamDirection.In, (4,), DataType.FP32, "ND", is_distributed=True),
        _ParamInfo("scale", ParamDirection.In, None, DataType.FP32),
    ]
    compiled = _fake_compiled(params, [])
    entry, _ = patched_setup["load_entry"].return_value
    entry._window_requirements = {i: (True, (), None) for i in (0, 3)}
    submit = patched_setup["submit_dispatch"]
    with DistributedWorker(compiled) as rt:
        a = _external_window_domain(rt, 10, ("other", "table"))
        b = _external_window_domain(rt, 11)
        binding = rt.bind_tensors(compiled, a.tensor("table"), _resident(rt, (4,)), b.tensor("table"))
        owner = int.from_bytes(b"instance", "little")
        suffix = (owner, 10, 1, owner, 11, 1)
        assert tuple(words) == (1, 0, 0, 0, *suffix)
        with pytest.raises(TypeError):
            rt.submit(compiled, binding, 1.5, 1.25)  # An int32 slot cannot encode a float.
        submit.assert_not_called()
        assert not any(frame.in_use for frame in rt._dispatch_frames)
        first = rt.submit(compiled, binding, -7, 1.25)
        second = rt.submit(compiled, binding, 5, -0.5)
        for invocation, n, scale in zip(submit.call_args_list, (-7, 5), (1.25, -0.5), strict=True):
            assert invocation.args[2]["n"] == n and invocation.args[2]["scale"] == scale
            assert invocation.kwargs["entry_args"] == (
                1,
                n & 0xFFFFFFFF,
                0,
                encode(ctypes.c_float(scale)),
                *suffix,
            )
        assert tuple(words) == (1, 0, 0, 0, *suffix)
        second.result()
        first.result()


@pytest.mark.parametrize("external_window_worker", [ParamDirection.In, ParamDirection.InOut], indirect=True)
def test_submit_reuses_external_domain_while_first_run_is_active(patched_setup, external_window_worker):
    worker, compiled, domain = external_window_worker
    native = _ControlledNativeHandle()
    patched_setup["submit_dispatch"].side_effect = _submit_dispatch
    submit = patched_setup["worker"].submit
    submit.side_effect = [native, _ImmediateNativeHandle()]
    table = domain.tensor("table")
    first = worker.submit(compiled, table)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            second = pool.submit(worker.submit, compiled, table).result(timeout=2)
            assert not native.result_started.is_set()
            assert first._frame is not second._frame
            assert submit.call_args_list[0].kwargs == {}
            assert submit.call_args_list[1].kwargs == {}
            for handle in (first, second):
                assert handle._frame is not None
                assert handle._frame.external_domains == (domain,)
                assert not handle._frame.tensors
        finally:
            native.complete()
    domain.release()
    assert first.done and second.done


def test_a5_mixed_windows_wait_only_for_first_internal_creation(patched_setup):
    """The first reuse fences creation. Both warm frames share the original domain."""
    param = _ParamInfo("a", ParamDirection.In, (4,), DataType.FP32, "ND", is_distributed=True)
    compiled = _fake_compiled([param], [])
    compiled.platform = "a5"
    seen: list[Any] = []
    entry = _persistent_entry(64, seen)
    setattr(entry, "_window_requirements", {0: (True, (), None)})
    patched_setup["load_entry"].return_value = (entry, None)
    patched_setup["assemble"].return_value = ({"chip_orch": object()}, "host_build_graph", False)
    patched_setup["submit_dispatch"].side_effect = _submit_dispatch
    native = patched_setup["worker"]
    orch = _PersistentOrch(native)
    creator, warm = _ControlledNativeHandle(), _ControlledNativeHandle()
    handles = [creator, warm, _ImmediateNativeHandle()]

    def submit(fn, entry_args):
        orch.run(fn)
        return handles.pop(0)

    native.submit.side_effect = submit
    with DistributedWorker(compiled, persistent=True) as worker, ThreadPoolExecutor(max_workers=1) as pool:
        table = _external_window_domain(worker, 10).tensor("table")
        first = worker.submit(compiled, table)
        try:
            reuse = pool.submit(worker.submit, compiled, table)
            assert creator.result_started.wait(timeout=2)
            assert native.submit.call_count == 1
            creator.complete()
            second = reuse.result(timeout=2)
            assert first.done
            third = pool.submit(worker.submit, compiled, table).result(timeout=2)
            assert not warm.result_started.is_set()
            assert worker._active_dispatch_handles == {second, third}
            assert len(orch.allocate_calls) == 1
            assert seen == [orch.handles[0]] * 3
        finally:
            creator.complete()
            warm.complete()


def test_independent_successor_failure_survives_predecessor_error(patched_setup, external_window_worker):
    worker, compiled, domain = external_window_worker
    failed, successor = _ControlledNativeHandle(), _ControlledNativeHandle()
    patched_setup["submit_dispatch"].side_effect = [failed, successor]
    table = domain.tensor("table")
    first = worker.submit(compiled, table)
    second = worker.submit(compiled, table)
    failed.complete(RuntimeError("device error"))
    successor.complete(RuntimeError("successor preparation failed"))
    with pytest.raises(RuntimeError, match="successor preparation failed"):
        second.result()
    with pytest.raises(RuntimeError, match="device error"):
        first.result()


def test_polling_shared_window_waits_only_for_own_result(patched_setup, external_window_worker):
    worker, compiled, domain = external_window_worker
    failed, successor = _ControlledNativeHandle(), _ControlledNativeHandle()
    patched_setup["submit_dispatch"].side_effect = [failed, successor]
    table = domain.tensor("table")
    first = worker.submit(compiled, table)
    second = worker.submit(compiled, table)
    error = RuntimeError("device error")
    failed.complete(error)
    try:
        assert not second.done
        assert not failed.result_started.is_set()
    finally:
        successor.complete()
    second.result()
    # An already accepted dispatch has its own result. The earlier failure
    # must remain available on its own handle even after the later one retires.
    with pytest.raises(RuntimeError, match="device error") as raised:
        first.result()
    assert raised.value is error


def test_reverse_wait_timeout_keeps_both_shared_runs_live(patched_setup, external_window_worker):
    worker, compiled, domain = external_window_worker
    native, successor = _ControlledNativeHandle(), _ControlledNativeHandle()
    patched_setup["submit_dispatch"].side_effect = [native, successor]
    table = domain.tensor("table")
    first = worker.submit(compiled, table)
    second = worker.submit(compiled, table)
    try:
        with pytest.raises(TimeoutError):
            second.result(timeout=0)
        assert worker._active_dispatch_handles == {first, second}
        assert successor.result_started.is_set()
        assert not native.result_started.is_set()
        successor.complete()
        second.result(timeout=2)
        assert worker._active_dispatch_handles == {first}
    finally:
        native.complete()
        successor.complete()
    first.result(timeout=2)
    assert first.done and second.done


def test_releasing_domain_only_blocks_its_own_submissions(patched_setup, external_window_worker):
    worker, compiled, domain = external_window_worker
    other = _external_window_domain(worker, 11)
    table = domain.tensor("table")
    native = _ControlledNativeHandle()
    patched_setup["submit_dispatch"].side_effect = [native, _ImmediateNativeHandle()]
    worker.submit(compiled, table)
    with ThreadPoolExecutor(max_workers=2) as pool:
        release = pool.submit(domain.release)
        try:
            assert native.result_started.wait(timeout=2)
            with pytest.raises(RuntimeError, match="closing"):
                pool.submit(worker.submit, compiled, table).result(timeout=2)
            other_submit = pool.submit(worker.submit, compiled, other.tensor("table"))
            other_submit.result(timeout=2).result()
            assert patched_setup["submit_dispatch"].call_args.kwargs.get("success_predecessor") is None
            assert not release.done()
            domain._native.release.assert_not_called()
        finally:
            native.complete()
        release.result(timeout=2)
    domain._native.release.assert_called_once()
    assert domain.ref not in worker._external_domains


def test_failed_internal_domain_creation_prevents_reuse(patched_setup):
    compiled = _fake_compiled([_param("a", [16, 16])], [])
    patched_setup["load_entry"].return_value = (_persistent_entry(64, []), None)
    failed = _ControlledNativeHandle()
    submit = patched_setup["submit_dispatch"]
    submit.side_effect = [failed, _ImmediateNativeHandle()]
    with DistributedWorker(compiled, persistent=True) as worker:
        arg = _resident(worker, (16, 16))
        first = worker.submit(compiled, arg)
        failed.complete(RuntimeError("domain creation failed"))
        with pytest.raises(RuntimeError, match="domain creation failed"):
            worker.submit(compiled, arg)
        assert submit.call_count == 1
        assert first.done


@pytest.mark.parametrize("wait", ["release", "successor", "recycle"])
def test_releasing_second_domain_leaves_unrelated_error_on_first_handle(patched_setup, wait):
    params = [
        _ParamInfo(name, ParamDirection.In, (4,), DataType.FP32, "ND", is_distributed=True)
        for name in ("x", "y")
    ]
    compiled = _fake_compiled(params, [])
    compiled.platform = "a2a3"
    entry, _ = patched_setup["load_entry"].return_value
    entry._window_requirements = {i: (True, (), None) for i in range(2)}
    failed, successor = _ControlledNativeHandle(), _ControlledNativeHandle()
    patched_setup["submit_dispatch"].side_effect = [failed, successor, _ImmediateNativeHandle()]
    with DistributedWorker(compiled) as worker:
        x = _external_window_domain(worker, 10)
        y = _external_window_domain(worker, 11)
        z = _external_window_domain(worker, 12)
        with y:
            first = worker.submit(compiled, x.tensor("table"), x.tensor("table"))
            second = worker.submit(compiled, x.tensor("table"), y.tensor("table"))
            failed.complete(RuntimeError("device error"))
            successor.complete()
            if wait == "successor":
                second.result()
            elif wait == "recycle":
                worker.submit(compiled, z.tensor("table"), z.tensor("table")).result()
        second.result()
        if wait != "recycle":
            assert not failed.result_started.is_set()
        with pytest.raises(RuntimeError, match="device error"):
            first.result()
        assert not worker._active_dispatch_handles
        assert y._native.freed
        assert not x._native.freed


@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize("source_internal", [False, True])
def test_shared_window_never_implies_reuse_of_another_program_internal_domain(
    patched_setup, persistent, source_internal
):
    param = _ParamInfo("a", ParamDirection.InOut, (4,), DataType.FP32, "ND", is_distributed=True)
    source, target = (_fake_compiled([param], []) for _ in range(2))
    source.platform = target.platform = "a5"
    patched_setup["load_entry"].side_effect = [
        (MagicMock(_window_requirements={0: (True, (), None)}, _has_internal_domains=internal), None)
        for internal in (source_internal, not source_internal)
    ]
    native = _ControlledNativeHandle()
    submit = patched_setup["submit_dispatch"]
    submit.side_effect = [native, _ImmediateNativeHandle()]
    with DistributedWorker([source, target], persistent=persistent) as worker:
        table = _external_window_domain(worker, 10).tensor("table")
        first = worker.submit(source, table)
        with ThreadPoolExecutor(max_workers=1) as pool:
            try:
                second = pool.submit(worker.submit, target, table).result(timeout=2)
                assert not native.result_started.is_set()
                assert "success_predecessor" not in submit.call_args.kwargs
            finally:
                native.complete()
        second.result()
        first.result()


@pytest.mark.parametrize("scope", ["worker", "domain"])
@pytest.mark.parametrize("observe_failure", [True, False])
def test_shared_window_exit_preserves_first_run_error(
    patched_setup, external_window_worker, scope, observe_failure, caplog
):
    worker, compiled, domain = external_window_worker
    failed, later = _ControlledNativeHandle(), _ControlledNativeHandle()
    patched_setup["submit_dispatch"].side_effect = _submit_dispatch
    submit = patched_setup["worker"].submit
    submit.side_effect = [_ImmediateNativeHandle(), failed, later]
    error = RuntimeError("device failed with code -100801")
    with pytest.raises(RuntimeError) as raised:
        with worker if scope == "worker" else domain:
            table = domain.tensor("table")
            worker.submit(compiled, table)
            second = worker.submit(compiled, table)
            # The third run reuses slot zero. Its failure must not hide slot one's earlier error.
            worker.submit(compiled, table)
            failed.complete(error)
            later.complete(RuntimeError("third dispatch failed"))
            if observe_failure:
                second.result()

    assert submit.call_args_list[2].kwargs == {}
    assert raised.value is error
    assert later.result_started.is_set()
    if observe_failure:
        assert "third dispatch failed" in caplog.text
    assert not worker._active_dispatch_handles
    assert domain._native.freed


@pytest.mark.parametrize("direct_mpi", [False, True], ids=["mailbox", "mpi"])
def test_release_waits_for_implicit_l2_hold(patched_setup, external_window_worker, direct_mpi):
    worker, compiled, domain = external_window_worker
    worker._uses_direct_mpi = direct_mpi
    other = _external_window_domain(worker, 11)
    domain._native.released = False
    domain._native.release.side_effect = lambda: setattr(domain._native, "released", True)
    pending = _ControlledNativeHandle(on_result=lambda: setattr(domain._native, "freed", True))
    patched_setup["submit_dispatch"].return_value = pending
    run = worker.submit(compiled, other.tensor("table"))
    with ThreadPoolExecutor(max_workers=1) as pool:
        release = pool.submit(domain.release)
        try:
            assert pending.result_started.wait(timeout=10)
            assert domain._native.released and not domain._native.freed
            patched_setup["worker"].release_buffer.assert_not_called()
        finally:
            pending.complete()
        release.result(timeout=10)
    assert run.done and domain._native.freed
    domain._native.release.assert_called_once()
    patched_setup["worker"].release_buffer.assert_not_called()


def test_external_release_drains_other_users_after_a_failed_run(patched_setup, external_window_worker):
    worker, compiled, domain = external_window_worker
    failed, pending = _ControlledNativeHandle(), _ControlledNativeHandle()
    patched_setup["submit_dispatch"].side_effect = [failed, pending]
    table = domain.tensor("table")
    worker.submit(compiled, table)
    failed.complete(RuntimeError("first run failed"))
    worker.submit(compiled, table)
    with ThreadPoolExecutor(max_workers=1) as pool:
        release = pool.submit(domain.release)
        try:
            assert pending.result_started.wait(timeout=2)
            domain._native.release.assert_not_called()
        finally:
            pending.complete()
        with pytest.raises(RuntimeError, match="first run failed"):
            release.result(timeout=2)
    domain._native.release.assert_called_once()


@pytest.mark.parametrize("scope", ["worker", "domain"])
@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("observed", [True, False])
def test_exit_drains_cached_interrupt_without_masking_block_error(
    patched_setup, external_window_worker, scope, interrupt, observed
):
    worker, compiled, domain = external_window_worker
    failed, later = _ControlledNativeHandle(), _ControlledNativeHandle()
    patched_setup["submit_dispatch"].side_effect = [failed, later]
    with pytest.raises(ValueError, match="block failed"):
        with worker if scope == "worker" else domain:
            table = domain.tensor("table")
            first = worker.submit(compiled, table)
            worker.submit(compiled, table)
            failed.complete(interrupt("cached interrupt"))
            later.complete(RuntimeError("second dispatch failed"))
            if observed:
                with pytest.raises(interrupt, match="cached interrupt"):
                    first.result()
            raise ValueError("block failed")
    assert later.result_started.is_set()
    assert not worker._active_dispatch_handles
    assert domain._native.freed


@pytest.mark.parametrize("scope", ["worker", "domain"])
def test_new_wait_interrupt_keeps_dispatch_live_for_retry(patched_setup, external_window_worker, scope):
    worker, compiled, domain = external_window_worker
    native = _ControlledNativeHandle()
    patched_setup["submit_dispatch"].return_value = native
    handle = worker.submit(compiled, domain.tensor("table"))
    cleanup = worker.close if scope == "worker" else domain.release
    try:
        with patch.object(native, "result", side_effect=KeyboardInterrupt("new interrupt")):
            with pytest.raises(KeyboardInterrupt, match="new interrupt"):
                cleanup()
            assert handle in worker._active_dispatch_handles
            assert not domain._native.freed
    finally:
        native.complete()
        cleanup()
    assert domain._native.freed


@pytest.mark.parametrize("scope", ["worker", "domain"])
def test_exit_propagates_terminal_interrupt_after_cleanup(patched_setup, external_window_worker, scope):
    worker, compiled, domain = external_window_worker
    native = _ControlledNativeHandle()
    patched_setup["submit_dispatch"].return_value = native
    error = SystemExit("terminal failure")
    with pytest.raises(SystemExit) as raised:
        with worker if scope == "worker" else domain:
            worker.submit(compiled, domain.tensor("table"))
            native.complete(error)
    assert raised.value is error
    assert domain._native.freed


def test_terminal_interrupt_precedes_retryable_release_failure(patched_setup, external_window_worker):
    worker, compiled, domain = external_window_worker
    native = _ControlledNativeHandle()
    patched_setup["submit_dispatch"].return_value = native
    worker.submit(compiled, domain.tensor("table"))
    error = SystemExit("terminal failure")
    native.complete(error)
    with patch.object(domain._native, "release"), pytest.raises(SystemExit) as raised:
        domain.release()
    assert raised.value is error
    assert "release has not completed" in str(error.__context__)
    assert worker._external_domains[domain.ref] is domain
    domain._native.release.assert_not_called()
    domain.release()
    assert domain.ref not in worker._external_domains
    domain._native.release.assert_called_once()


@pytest.mark.parametrize("stage", ["building", "accepted", "published"])
def test_interrupted_shared_window_recovers_submission(patched_setup, external_window_worker, stage):
    worker, compiled, domain = external_window_worker
    table = domain.tensor("table")
    native_worker = patched_setup["worker"]
    patched_setup["submit_dispatch"].return_value = _ImmediateNativeHandle()
    worker.submit(compiled, table)
    task = SimpleNamespace(id=12)
    run = MagicMock(
        finalized=False, _run_id=task.id, _completion=task, _in_hierarchical_fifo=stage == "published"
    )
    native_worker._orch._run_accepted.return_value = stage == "accepted"
    if stage == "building":
        native_worker._building_run_resources = run._resources
        native_worker._cancel_graph_submission.return_value = None

    def interrupt(*_args, **kwargs):
        assert "success_predecessor" not in kwargs
        native_worker._accepted_run_handles.add(run)
        raise KeyboardInterrupt("accepted successor")

    patched_setup["submit_dispatch"].side_effect = interrupt
    with pytest.raises(KeyboardInterrupt, match="accepted successor"):
        worker.submit(compiled, table)
    if stage == "building":
        native_worker._cancel_graph_submission.assert_called_once_with(task, "interrupted graph submission")
        assert native_worker._building_run_resources is None
    else:
        native_worker._cancel_graph_submission.assert_not_called()
        assert run._in_hierarchical_fifo
    native_worker._abandon_unsettled_run.assert_not_called()
    domain.release()
    run.result.assert_called_once()


@pytest.mark.parametrize("unsettled", [False, True])
def test_interrupted_open_run_cancels_before_drain(patched_setup, external_window_worker, unsettled):
    worker, compiled, domain = external_window_worker
    native_worker = patched_setup["worker"]
    task = SimpleNamespace(id=21)
    run = MagicMock(finalized=False, _run_id=task.id, _completion=task, _in_hierarchical_fifo=False)
    native_worker._orch._run_accepted.return_value = False
    error = RuntimeError("cancel failed") if unsettled else None
    native_worker._cancel_graph_submission.return_value = error

    def interrupt(*_args, **_kwargs):
        native_worker._accepted_run_handles.add(run)
        raise KeyboardInterrupt("before graph construction")

    patched_setup["submit_dispatch"].side_effect = interrupt
    with pytest.raises(KeyboardInterrupt, match="before graph construction"):
        worker.submit(compiled, domain.tensor("table"))
    native_worker._orch._run_accepted.assert_called_once_with(task.id)
    native_worker._cancel_graph_submission.assert_called_once_with(task, "interrupted graph submission")
    if unsettled:
        native_worker._abandon_unsettled_run.assert_called_once()
        assert native_worker._abandon_unsettled_run.call_args.args[2] is error
    else:
        native_worker._abandon_unsettled_run.assert_not_called()


def test_external_release_fences_interrupted_submission(patched_setup, external_window_worker):
    """An accepted run can outlive the submit() call that raised."""
    worker, compiled, domain = external_window_worker
    native = _ControlledNativeHandle()

    def accepted(*_args, **_kwargs):
        patched_setup["worker"]._accepted_run_handles.add(native)
        raise KeyboardInterrupt("accepted")

    patched_setup["submit_dispatch"].side_effect = accepted
    table = domain.tensor("table")
    with pytest.raises(KeyboardInterrupt, match="accepted"):
        worker.submit(compiled, table)
    with ThreadPoolExecutor(max_workers=1) as pool:
        release = pool.submit(domain.release)
        try:
            assert native.result_started.wait(timeout=2)
            domain._native.release.assert_not_called()
        finally:
            native.complete()
        release.result(timeout=2)
    domain._native.release.assert_called_once()
    assert domain.ref not in worker._external_domains
    with pytest.raises(RuntimeError, match="released"):
        worker.submit(compiled, table)


@pytest.mark.parametrize("interrupted_pass", [1, 2])
def test_interrupted_swimlane_pass_retains_window(patched_setup, external_window_worker, interrupted_pass):
    worker, compiled, domain = external_window_worker
    native = _ControlledNativeHandle()
    handles = [_ImmediateNativeHandle()] * (interrupted_pass - 1) + [native]
    patched_setup["submit_dispatch"].side_effect = handles
    table = domain.tensor("table")
    try:
        with patch.object(native, "result", side_effect=KeyboardInterrupt), pytest.raises(KeyboardInterrupt):
            worker.submit(compiled, table, config=RunConfig(platform="a2a3", enable_chip_swimlane=1))
        assert patched_setup["submit_dispatch"].call_count == interrupted_pass
        (frame,) = [f for f in worker._dispatch_frames if f.in_use]
        assert frame.external_domains == (domain,)
        assert table in frame.keepalive
        assert frame.handle in worker._active_dispatch_handles
    finally:
        native.complete()
    domain.release()
    assert native.result_started.is_set()
    assert not frame.in_use
    domain._native.release.assert_called_once()


def test_abandoned_submit_retains_resources_through_close_retry(patched_setup, external_window_worker):
    worker, compiled, domain = external_window_worker
    native = MagicMock(done=True, _finalization_abandoned=True)
    native.result.side_effect = RuntimeError("native cancellation unsettled")
    native_worker = patched_setup["worker"]

    def abandon(_state, _tensors, _config, _keepalive):
        native_worker._abandoned_run_handles.append(native)
        raise KeyboardInterrupt("submit interrupted")

    with (
        patch.object(worker, "_submit_prepared_native", side_effect=abandon),
        pytest.raises(KeyboardInterrupt),
    ):
        worker.submit(compiled, domain.tensor("table"))
    with pytest.raises(RuntimeError, match="native cancellation unsettled"):
        domain.release()
    (frame,) = [f for f in worker._dispatch_frames if f.in_use]
    assert frame.abandoned
    assert domain in frame.external_domains
    native_worker.close.side_effect = RuntimeError("teardown not complete")
    with pytest.raises(RuntimeError, match="teardown not complete"):
        worker.close()
    assert frame.in_use and frame.keepalive
    domain._native.release.assert_not_called()
    native_worker.release_buffer.assert_not_called()

    native_worker.close.side_effect = lambda: setattr(domain._native, "freed", True)
    worker.close()
    assert not frame.in_use
    assert not frame.keepalive


def test_terminal_failure_retires_frame_before_concurrent_release(patched_setup, external_window_worker):
    worker, compiled, domain = external_window_worker
    native = _ControlledNativeHandle()
    patched_setup["submit_dispatch"].return_value = native
    handle = worker.submit(compiled, domain.tensor("table"))
    native.complete(RuntimeError("run failed"))
    retiring = threading.Event()
    resume = threading.Event()
    original_retire = worker._retire_dispatch_handle
    release_waiting = threading.Event()
    original_wait = handle._cv.wait

    def observe_wait(*args, **kwargs):
        release_waiting.set()
        return original_wait(*args, **kwargs)

    def pause_before_retire(*args, **kwargs):
        retiring.set()
        assert resume.wait(timeout=5)
        original_retire(*args, **kwargs)

    with (
        patch.object(worker, "_retire_dispatch_handle", side_effect=pause_before_retire),
        patch.object(handle._cv, "wait", side_effect=observe_wait),
    ):
        with ThreadPoolExecutor(max_workers=2) as pool:
            waiting = pool.submit(handle.result)
            try:
                assert retiring.wait(timeout=2)
                assert not handle.done
                release = pool.submit(domain.release)
                assert release_waiting.wait(timeout=2)
            finally:
                resume.set()
            with pytest.raises(RuntimeError, match="run failed"):
                waiting.result(timeout=2)
            with pytest.raises(RuntimeError, match="run failed"):
                release.result(timeout=2)
    domain._native.release.assert_called_once()
    assert domain.ref not in worker._external_domains


@pytest.mark.parametrize(
    ("options", "error_type", "message"),
    [
        ({"worker_id": 7}, ValueError, "worker_id must be a logical rank in [0, 2), got 7"),
        (
            {"shape": (4, 0)},
            ValueError,
            "shape must be a non-empty sequence of positive integers, got (4, 0)",
        ),
        ({"dtype": "float32"}, TypeError, "dtype must be a torch.dtype, got 'float32'"),
        (
            {"init": torch.zeros(2, 2, dtype=torch.float32)},
            ValueError,
            "init must have shape=(4,) dtype=torch.float32, got shape=(2, 2) dtype=torch.float32",
        ),
        (
            {"init": torch.zeros(4, dtype=torch.int32)},
            ValueError,
            "init must have shape=(4,) dtype=torch.float32, got shape=(4,) dtype=torch.int32",
        ),
    ],
)
def test_mpi_tensor_validation_reports_rejected_input(
    patched_setup, monkeypatch, options, error_type, message
):
    patched_setup["worker"]._pypto_uses_direct_mpi = True
    allocate = MagicMock()
    monkeypatch.setattr("pypto.runtime.distributed_runner.allocate_simpler_buffer", allocate)
    args: dict[str, Any] = {"shape": (4,), "dtype": torch.float32, "worker_id": 0}
    args.update(options)
    program = _fake_compiled([], [])
    program._distributed_config = DistributedConfig(device_ids=[5, 7])

    with DistributedWorker(program) as worker, pytest.raises(error_type) as error:
        worker.alloc_tensor(**args)

    assert str(error.value) == message
    allocate.assert_not_called()


def test_mpi_tensor_free_reuses_original_handle_after_refusal(monkeypatch):
    worker = DistributedWorker.__new__(DistributedWorker)
    worker._closed = False
    worker._closing = False
    worker._uses_direct_mpi = True
    worker._world_size = 2
    worker._rank_to_worker = (3, 7)
    worker._w = object()
    worker._mpi_tensor_owner = object()
    worker._mpi_tensor_cv = threading.Condition()
    worker._mpi_initializing = set()
    worker._mpi_tensors = {}
    handle = SimpleNamespace(base=0, nbytes=16)
    allocate = MagicMock(return_value=handle)
    release = MagicMock(side_effect=[RuntimeError("allocation is in use"), None])
    monkeypatch.setattr("pypto.runtime.distributed_runner.allocate_simpler_buffer", allocate)
    monkeypatch.setattr("pypto.runtime.distributed_runner.release_simpler_buffer", release)

    tensor = worker.alloc_tensor((4,), torch.float32, worker_id=1)
    assert type(tensor) is DeviceTensor and tensor.is_mpi
    assert tensor.worker_id == 1 and tensor.buffer is handle
    with pytest.raises(AttributeError, match="data_ptr"):
        _ = tensor.data_ptr
    handles = {tensor}
    allocate.assert_called_once_with(worker._w, 16, worker_id=7)
    with pytest.raises(ValueError, match="owning logical rank 1, got worker_id=0"):
        worker.free_tensor(tensor, worker_id=0)
    release.assert_not_called()
    with pytest.raises(RuntimeError, match="in use"):
        worker.free_tensor(tensor)
    worker._require_mpi_tensor(tensor)
    worker.free_tensor(tensor)
    worker.free_tensor(tensor)
    assert release.call_count == 2
    assert tensor in handles and tensor.buffer is handle and tensor.worker_id == 1
    assert all(
        entry.args == (worker._w, handle) and entry.kwargs == {"worker_id": 7}
        for entry in release.call_args_list
    )
    with pytest.raises(ValueError, match="not a live allocation"):
        worker._require_mpi_tensor(tensor)


def test_mpi_exportable_allocation_export_and_release_preserve_owner(patched_setup):
    backend = patched_setup["worker"]
    backend._pypto_uses_direct_mpi = True
    handle = _FakeBuffer(0, 256)
    lease = object()
    backend.alloc_child_tensor.return_value = handle
    backend.export_buffer.return_value = lease
    program = _fake_compiled([], [])
    program._distributed_config = DistributedConfig(device_ids=[5, 7])
    runtime = DistributedWorker(program)

    tensor = runtime.alloc_tensor((64,), torch.float32, worker_id=1, exportable=True)
    assert type(tensor) is DeviceTensor and tensor.is_mpi
    assert tensor.worker_id == 1 and tensor.buffer is handle
    assert backend.alloc_child_tensor.call_args.args[0] == 1
    assert backend.alloc_child_tensor.call_args.kwargs == {"exportable": True}

    exported = runtime.export_buffer(tensor)
    assert exported is lease
    backend.export_buffer.assert_called_once_with(handle)

    assert runtime.export_buffer(tensor, worker_id=1) is lease
    assert backend.export_buffer.call_count == 2
    assert backend.export_buffer.call_args.args == (handle,)

    backend.check_exports_retired.side_effect = RuntimeError("external exports")
    with pytest.raises(RuntimeError, match="external exports"):
        runtime.close()
    assert not runtime._closed and id(handle) in runtime._mpi_tensors
    backend.free.assert_not_called()
    backend.close.assert_not_called()

    runtime.release_export(exported)
    backend.release_export.assert_called_once_with(exported)
    backend.check_exports_retired.side_effect = None
    runtime.close()
    assert runtime._closed
    backend.free.assert_called_once_with(handle)
    backend.close.assert_called_once()


def test_mpi_export_buffer_rejects_invalid_state_and_inputs(monkeypatch):
    worker = DistributedWorker.__new__(DistributedWorker)
    worker._closed = False
    worker._closing = False
    worker._uses_direct_mpi = True
    worker._world_size = 2
    worker._rank_to_worker = (3, 7)
    backend = MagicMock()
    worker._w = backend
    worker._mpi_tensor_owner = object()
    worker._mpi_tensor_cv = threading.Condition()
    worker._mpi_initializing = set()
    worker._mpi_exporting = 0
    worker._mpi_tensors = {}
    handle = SimpleNamespace(base=0, nbytes=16)
    monkeypatch.setattr(
        "pypto.runtime.distributed_runner.allocate_simpler_buffer",
        MagicMock(return_value=handle),
    )
    monkeypatch.setattr("pypto.runtime.distributed_runner.release_simpler_buffer", MagicMock())

    tensor = worker.alloc_tensor((4,), torch.float32, worker_id=1, exportable=True)
    with pytest.raises(ValueError, match="worker_id must be an int or None, got True"):
        worker.export_buffer(tensor, worker_id=True)
    with pytest.raises(ValueError, match="worker_id must be an int or None, got False"):
        worker.export_buffer(tensor, worker_id=False)
    with pytest.raises(ValueError, match="owning logical rank 1, got worker_id=0"):
        worker.export_buffer(tensor, worker_id=0)

    foreign = DeviceTensor._from_mpi((4,), torch.float32, handle, 1, object())
    with pytest.raises(ValueError, match="different DistributedWorker"):
        worker.export_buffer(foreign)

    offset_view = DeviceTensor._from_mpi((2,), torch.float32, handle, 1, worker._mpi_tensor_owner)
    object.__setattr__(offset_view, "byte_offset", 8)
    with pytest.raises(ValueError, match="not a view"):
        worker.export_buffer(offset_view)

    alias_view = DeviceTensor._from_mpi((4,), torch.float32, handle, 1, worker._mpi_tensor_owner)
    with pytest.raises(ValueError, match="not a view"):
        worker.export_buffer(alias_view)

    worker._mpi_initializing.add(id(handle))
    with pytest.raises(RuntimeError, match="still uploading"):
        worker.export_buffer(tensor)
    worker._mpi_initializing.clear()

    worker._closing = True
    with pytest.raises(RuntimeError, match="while closing"):
        worker.export_buffer(tensor)
    worker._closing = False

    worker._closed = True
    with pytest.raises(RuntimeError, match="after close"):
        worker.export_buffer(tensor)
    worker._closed = False

    worker.free_tensor(tensor)
    with pytest.raises(ValueError, match="not a live allocation"):
        worker.export_buffer(tensor)

    backend.export_buffer.assert_not_called()


def test_mpi_export_buffer_releases_lock_before_backend_call(monkeypatch):
    worker = DistributedWorker.__new__(DistributedWorker)
    worker._closed = False
    worker._closing = False
    worker._uses_direct_mpi = True
    worker._world_size = 1
    worker._rank_to_worker = (0,)
    worker._mpi_tensor_owner = object()
    worker._mpi_tensor_cv = threading.Condition()
    worker._mpi_initializing = set()
    worker._mpi_exporting = 0
    worker._mpi_tensors = {}
    handle = SimpleNamespace(base=0, nbytes=16)
    monkeypatch.setattr(
        "pypto.runtime.distributed_runner.allocate_simpler_buffer",
        MagicMock(return_value=handle),
    )

    lock_acquired_from_other_thread = False

    def fake_export(buf):
        nonlocal lock_acquired_from_other_thread
        assert buf is handle

        def probe():
            nonlocal lock_acquired_from_other_thread
            acquired = worker._mpi_tensor_cv.acquire(blocking=False)
            if acquired:
                worker._mpi_tensor_cv.release()
            lock_acquired_from_other_thread = acquired

        probe_thread = threading.Thread(target=probe)
        probe_thread.start()
        probe_thread.join(timeout=5)
        return "lease"

    worker._w = SimpleNamespace(export_buffer=fake_export)
    tensor = worker.alloc_tensor((4,), torch.float32, worker_id=0, exportable=True)
    assert worker.export_buffer(tensor) == "lease"
    assert lock_acquired_from_other_thread is True


def test_mpi_export_buffer_and_close_race_waits_and_keeps_worker_open(patched_setup, monkeypatch):
    backend = patched_setup["worker"]
    backend._pypto_uses_direct_mpi = True
    handles = [_FakeBuffer(0, 16), _FakeBuffer(0, 16)]
    backend.alloc_child_tensor.side_effect = lambda worker_id, *_args, **_kwargs: handles[worker_id]
    release = MagicMock()
    monkeypatch.setattr("pypto.runtime.distributed_runner.release_simpler_buffer", release)
    program = _fake_compiled([], [])
    program._distributed_config = DistributedConfig(device_ids=[0, 1])
    rt = DistributedWorker(program)
    t0 = rt.alloc_tensor((4,), torch.float32, worker_id=0, exportable=True)
    t1 = rt.alloc_tensor((4,), torch.float32, worker_id=1, exportable=True)

    # Case A: export_buffer wins _closing=False and blocks inside backend.export_buffer;
    # close() must wait for export to finish, then check_exports_retired() rejects it,
    # leaving the worker open, _closing reset, and all tensors intact.
    export_entered = threading.Event()
    finish_export = threading.Event()
    close_waiting = threading.Event()
    active_lease = False
    wait_for = rt._mpi_tensor_cv.wait_for

    def fake_export(buf):
        nonlocal active_lease
        assert buf is handles[0]
        export_entered.set()
        assert finish_export.wait(timeout=5)
        active_lease = True
        return "lease"

    def wait_for_export(predicate):
        close_waiting.set()
        return wait_for(predicate)

    def fake_check_exports_retired():
        if active_lease:
            raise RuntimeError("active export lease")

    backend.export_buffer.side_effect = fake_export
    backend.check_exports_retired.side_effect = fake_check_exports_retired
    monkeypatch.setattr(rt._mpi_tensor_cv, "wait_for", wait_for_export)

    with ThreadPoolExecutor(max_workers=2) as pool:
        export_future = pool.submit(rt.export_buffer, t0)
        try:
            assert export_entered.wait(timeout=5)
            close_future = pool.submit(rt.close)
            assert close_waiting.wait(timeout=5)
            assert rt._closing is True
            assert rt._mpi_exporting == 1
            assert not close_future.done()
            backend.check_exports_retired.assert_not_called()
            release.assert_not_called()
            backend.close.assert_not_called()
        finally:
            finish_export.set()

        assert export_future.result(timeout=5) == "lease"
        with pytest.raises(RuntimeError, match="active export lease"):
            close_future.result(timeout=5)

    assert rt._mpi_exporting == 0
    assert rt._closed is False
    assert rt._closing is False
    assert rt._accepting_dispatches is True
    assert id(handles[0]) in rt._mpi_tensors
    assert id(handles[1]) in rt._mpi_tensors
    release.assert_not_called()
    backend.close.assert_not_called()

    # After the lease retires, Case B: close() sets _closing=True first while draining
    # an in-flight upload; concurrent export_buffer() must reject without calling backend.
    active_lease = False
    backend.export_buffer.reset_mock()
    upload_key = id(handles[1])
    rt._mpi_initializing.add(upload_key)
    close_waiting.clear()

    with ThreadPoolExecutor(max_workers=1) as pool:
        close_future = pool.submit(rt.close)
        try:
            assert close_waiting.wait(timeout=5)
            with pytest.raises(RuntimeError, match="while closing"):
                rt.export_buffer(t0)
            backend.export_buffer.assert_not_called()
        finally:
            with rt._mpi_tensor_cv:
                rt._mpi_initializing.discard(upload_key)
                rt._mpi_tensor_cv.notify_all()
        close_future.result(timeout=5)

    assert rt._closed is True
    assert rt._closing is False
    assert rt._mpi_exporting == 0
    assert release.call_count == 2
    assert {call.args[1] for call in release.call_args_list} == set(handles)
    backend.close.assert_called_once()
    assert t1.buffer is handles[1]


@pytest.mark.parametrize("upload", [True, False], ids=["upload", "readback"])
def test_mpi_copy_keeps_temporary_host_tensor_alive(patched_setup, monkeypatch, upload):
    native = patched_setup["worker"]
    native._pypto_uses_direct_mpi = True
    buffer = _FakeBuffer(0, 16)
    monkeypatch.setattr(
        "pypto.runtime.distributed_runner.allocate_simpler_buffer", MagicMock(return_value=buffer)
    )
    monkeypatch.setattr("pypto.runtime.distributed_runner.release_simpler_buffer", MagicMock())
    host_ref = None

    def temporary_host_tensor():
        nonlocal host_ref
        tensor = torch.arange(4, dtype=torch.float32)
        host_ref = weakref.ref(tensor)
        return tensor

    def copy_with_live_host(dst, src, nbytes):
        # Passing a temporary leaves the copy call as its sole owner.
        assert host_ref is not None
        host = host_ref()
        assert host is not None
        assert (src if upload else dst) == host.data_ptr() + 4
        assert nbytes == 4
        return ctypes.memmove(dst, src, nbytes)

    copy = MagicMock(side_effect=copy_with_live_host)
    with DistributedWorker(_fake_compiled([_param("a", [2, 4])], [])) as rt:
        device = rt.alloc_tensor((4,), torch.float32)
        assert type(device) is DeviceTensor and device.is_mpi
        with pytest.raises(TypeError, match=r"require a host torch\.Tensor, got int"):
            if upload:
                rt.copy_to(device, 0)
            else:
                rt.copy_from(0, device)

        wrong_rank_host = torch.zeros(4, dtype=torch.float32)
        with pytest.raises(ValueError, match="owning logical rank 0, got worker_id=1"):
            if upload:
                rt.copy_to(device, wrong_rank_host, worker_id=1)
            else:
                rt.copy_from(wrong_rank_host, device, worker_id=1)
        native.copy_to.assert_not_called()
        native.copy_from.assert_not_called()

        monkeypatch.setattr("pypto.runtime.distributed_runner.ctypes", SimpleNamespace(memmove=copy))
        if upload:
            rt.copy_to(device, temporary_host_tensor(), nbytes=4, src_offset=4, dst_offset=8)
            assert native.copy_to.call_args.kwargs == {"dst_offset": 8, "nbytes": 4}
        else:
            rt.copy_from(temporary_host_tensor(), device, nbytes=4, src_offset=8, dst_offset=4)
            assert native.copy_from.call_args.kwargs == {"src_offset": 8, "nbytes": 4}
        copy.assert_called_once()


@pytest.mark.parametrize(
    ("upload", "host_offset", "device_offset", "nbytes", "expected"),
    [
        (True, 12, 4, 8, "nbytes=8, host_offset=12, host_nbytes=16, device_offset=4, device_nbytes=24"),
        (False, 4, 20, 8, "nbytes=8, host_offset=4, host_nbytes=16, device_offset=20, device_nbytes=24"),
        (True, 4, 8, 0, "nbytes=0, host_offset=4, host_nbytes=16, device_offset=8, device_nbytes=24"),
        (True, -4, 0, 4, "host_offset must be a non-negative int, got -4"),
        (False, 0, -8, 4, "device_offset must be a non-negative int, got -8"),
    ],
    ids=["host-overflow", "device-overflow", "zero-length", "negative-host", "negative-device"],
)
def test_mpi_copy_reports_invalid_range(
    patched_setup, monkeypatch, upload, host_offset, device_offset, nbytes, expected
):
    native = patched_setup["worker"]
    native._pypto_uses_direct_mpi = True
    monkeypatch.setattr(
        "pypto.runtime.distributed_runner.allocate_simpler_buffer",
        MagicMock(return_value=_FakeBuffer(0, 24)),
    )
    monkeypatch.setattr("pypto.runtime.distributed_runner.release_simpler_buffer", MagicMock())
    host = torch.zeros(4, dtype=torch.float32)
    with DistributedWorker(_fake_compiled([], [])) as rt:
        device = rt.alloc_tensor((6,), torch.float32)
        assert type(device) is DeviceTensor and device.is_mpi
        with pytest.raises(ValueError, match=expected):
            if upload:
                rt.copy_to(device, host, nbytes, dst_offset=device_offset, src_offset=host_offset)
            else:
                rt.copy_from(host, device, nbytes, dst_offset=host_offset, src_offset=device_offset)
        native.copy_to.assert_not_called()
        native.copy_from.assert_not_called()


@pytest.mark.parametrize("upload_fails", [False, True])
def test_mpi_stacked_initialization_overlaps_and_close_drains(patched_setup, monkeypatch, upload_fails):
    native = patched_setup["worker"]
    native._pypto_uses_direct_mpi = True
    program = _fake_compiled([_param("a", [2, 4])], [])
    program._distributed_config = DistributedConfig(device_ids=[0, 1])
    rt = DistributedWorker(program)
    handles = [SimpleNamespace(base=0, nbytes=16), SimpleNamespace(base=0, nbytes=16)]
    release = MagicMock()
    monkeypatch.setattr(
        "pypto.runtime.distributed_runner.allocate_simpler_buffer",
        lambda _worker, _nbytes, *, worker_id: handles[worker_id],
    )
    monkeypatch.setattr("pypto.runtime.distributed_runner.release_simpler_buffer", release)

    uploads_started = threading.Barrier(3, timeout=5)
    finish_uploads = threading.Event()
    close_waiting = threading.Event()
    wait_for = rt._mpi_tensor_cv.wait_for

    def copy_to(tensor, _host):
        # Both shards must reach the transfer before either can finish.
        uploads_started.wait()
        assert finish_uploads.wait(timeout=5)
        if upload_fails and tensor.worker_id == 0:
            raise RuntimeError("simulated upload failure")

    def wait_for_uploads(predicate):
        close_waiting.set()
        return wait_for(predicate)

    monkeypatch.setattr(rt, "copy_to", copy_to)
    monkeypatch.setattr(rt._mpi_tensor_cv, "wait_for", wait_for_uploads)
    with ThreadPoolExecutor(max_workers=2) as pool:
        allocation = pool.submit(rt.alloc_stacked_tensor, torch.zeros(2, 4))
        try:
            uploads_started.wait()
            with pytest.raises(RuntimeError, match="still uploading"):
                rt.free_tensor(rt._mpi_tensors[id(handles[0])])

            closing = pool.submit(rt.close)
            assert close_waiting.wait(timeout=5)
            with pytest.raises(RuntimeError, match="while closing"):
                rt.alloc_tensor((4,), torch.float32)
            release.assert_not_called()
            native.close.assert_not_called()
        finally:
            finish_uploads.set()

        if upload_fails:
            with pytest.raises(RuntimeError, match="simulated upload failure"):
                allocation.result(timeout=5)
        else:
            assert len(allocation.result(timeout=5).shards) == 2
        closing.result(timeout=5)

    native.close.assert_called_once()
    assert sorted(call.kwargs["worker_id"] for call in release.call_args_list) == [0, 1]
    assert not rt._mpi_initializing
    assert not rt._mpi_tensors


@pytest.mark.parametrize("chip_name", ["chip", "chip$inout$2"])
def test_completed_capture_uses_simpler_callable_digest(tmp_path, chip_name):
    from pypto.runtime.distributed_runner import _label_dispatches  # noqa: PLC0415

    directory = tmp_path / "rank1" / "d4"
    directory.mkdir(parents=True)
    (directory / "dispatch_identity.json").write_text('{"callable_digest": "abcd"}')
    _label_dispatches(tmp_path, {chip_name: SimpleNamespace(hashid="sha256:abcd")})
    assert (directory / "dispatch_program.json").read_text() == '{"program": "chip"}'


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
