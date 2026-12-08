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
from unittest.mock import MagicMock, patch

import pytest
import torch
from pypto.ir import DistributedConfig
from pypto.ir.compiled_program import _ParamInfo
from pypto.pypto_core import DataType
from pypto.pypto_core.ir import ParamDirection
from pypto.runtime import DeviceTensor, StackedDeviceTensor, tensor_arg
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
    _ChipCallables,
    _clear_dfx_dispatch_dirs,
    _collect_l3_swimlane,
    _construct_worker,
    _make_call_config,
    _register_callables,
    _reset_dfx_dispatch_state,
    _submit_chip,
    _submit_dispatch,
    add_chip_tensor_arg,
    prepare_rank_column,
    validate_host_domain_runtime,
)
from pypto.runtime.runner import RunConfig


def test_rank_column_tracks_registered_storage(monkeypatch):
    source = torch.arange(8).reshape(2, 4)
    storage = source.untyped_storage()
    registry = {}
    worker = SimpleNamespace(_fork_tensor_handles=registry)
    callables = _ChipCallables()
    pack = MagicMock(side_effect=lambda *_: object())
    monkeypatch.setattr(tensor_arg, "make_tensor_arg", pack)

    def prepare():
        column = prepare_rank_column(callables, worker, "host.x", source, (2, 4))
        assert column is not None
        return column

    views, wires = prepare()
    assert views is wires
    assert pack.call_count == 0
    registry[storage.data_ptr()] = SimpleNamespace(nbytes=storage.nbytes())
    views, wires = prepare()
    assert pack.call_count == 2
    views[1].fill_(7)
    assert source[1].tolist() == [7] * 4
    assert prepare()[1] is wires
    registry[storage.data_ptr()] = SimpleNamespace(nbytes=storage.nbytes())
    assert prepare()[1] is not wires
    assert pack.call_count == 4
    assert prepare_rank_column(callables, worker, "host.x", source, (2, 3)) is None
    assert prepare_rank_column(callables, worker, "host.x", source.T, (4, 2)) is None


def _param(name: str, shape: list[int], direction: ParamDirection = ParamDirection.In) -> _ParamInfo:
    return _ParamInfo(name=name, direction=direction, shape=shape, dtype=DataType.FP32)


def _fake_compiled(param_infos, output_indices):
    """A minimal stand-in for DistributedCompiledProgram used by DistributedWorker."""
    compiled = MagicMock(name="DistributedCompiledProgram")
    compiled._get_metadata.return_value = (param_infos, output_indices, [])
    compiled._distributed_config = DistributedConfig()
    compiled.platform = "a2a3sim"
    return compiled


def _bind_native(handle, kwargs):
    handle._submission_callbacks = kwargs
    handle._completion_mu = threading.RLock()
    handle.finalized = False
    handle._final_error = None
    return handle


def _finish_native(handle, error=None):
    with handle._completion_mu:
        if handle.finalized:
            if handle._final_error is not None:
                raise handle._final_error
            return
        _finalize_native(handle, error)


def _finalize_native(handle, error):
    callbacks = getattr(handle, "_submission_callbacks", {})
    predecessor = callbacks.get("success_predecessor")
    if predecessor is not None:
        try:
            predecessor.result()
        except BaseException as predecessor_error:
            error = predecessor_error
    on_result = getattr(handle, "_on_result", None)
    if on_result is not None:
        on_result()
    callback = callbacks.pop("completion_callback", None)
    if callback is not None:
        try:
            callback(error)
        except BaseException as callback_error:
            if error is None:
                error = callback_error
    handle._final_error = error
    handle.finalized = True
    if error is not None:
        raise error


class _ImmediateNativeHandle:
    """Minimal Simpler RunHandle stand-in used by prepared-worker tests."""

    done = True
    _run_id: int | None = None
    _on_result: Callable[[], None] | None = None

    def __init__(self, **kwargs):
        _bind_native(self, kwargs)

    def result(self, timeout=None):
        del timeout
        _finish_native(self)


class _ControlledNativeHandle:
    """RunHandle stand-in with an explicit terminal-completion gate."""

    finalized: bool

    def __init__(
        self,
        error: BaseException | None = None,
        on_result: Callable[[], None] | None = None,
    ) -> None:
        _bind_native(self, {})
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
        _finish_native(self, self.error)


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


class _UnconfirmedReclamation(RuntimeError):
    pass


@pytest.fixture
def native_completion_protocol(monkeypatch):
    module = ModuleType("simpler.worker")
    setattr(module, "RunReclamationUnconfirmed", _UnconfirmedReclamation)
    monkeypatch.setitem(sys.modules, "simpler.worker", module)
    return module


@pytest.fixture
def patched_setup(native_completion_protocol):
    """Patch every setup helper so DistributedWorker() does no real work.

    Yields a dict of the mocks so individual tests can assert call counts.
    The worker mock records malloc/copy_to/free for alloc_tensor checks.
    """
    simpler = ModuleType("simpler")
    simpler.__path__ = []
    task_interface = ModuleType("simpler.task_interface")
    setattr(task_interface, "TaskArgs", MagicMock)
    setattr(task_interface, "DataType", SimpleNamespace(UINT8=object()))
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

    worker = MagicMock(name="Worker(level=3)")
    worker.chip_contexts = []
    worker._live_domains = {}
    worker._building_run_resources = None
    worker.alloc_child_tensor.return_value = _FakeBuffer(0xDEAD0000, 1 << 20)
    worker.create_buffer.side_effect = lambda nbytes: _FakeBuffer(0, nbytes, host=True)
    worker.submit.side_effect = lambda fn, **kwargs: (
        fn(worker._orch, None, None),
        _ImmediateNativeHandle(**kwargs),
    )[1]

    configure_frames = DistributedWorker._configure_dispatch_frames

    def configure_test_frames(runtime):
        # This broad fixture models two granted identities and explicit result
        # observation. Dedicated tests below exercise native event retirement.
        class Capacity:
            def wait_any(self, handles):
                return None

            def wake_wait_any(self):
                pass

            def cancel_wait_any(self):
                pass

            @property
            def run_identity_capacity(self):
                return 2

        backend = runtime._w
        runtime._w = Capacity()
        try:
            configure_frames(runtime)
        finally:
            runtime._w = backend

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
        patch.object(DistributedWorker, "_configure_dispatch_frames", configure_test_frames),
        patch.object(DistributedWorker, "_start_completion_reaper"),
        patch(f"{mod}._assemble_chip_callables", return_value=chip_callables) as assemble,
        patch(f"{mod}._load_orch_entry", return_value=(MagicMock(name="entry_fn"), None)) as load_entry,
        # This fixture supplies mocked entry functions without source artifacts.
        # Static source classification is covered by test_communication_resources.
        patch(f"{mod}.entry_has_control_effects", return_value=False),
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
            "configure_frames": configure_frames,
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
    return rt.alloc_tensor(shape, torch.float32, worker_id=worker_id)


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


class TestAsyncDispatchHandle:
    @pytest.mark.parametrize("error_type", [KeyboardInterrupt, RuntimeError])
    def test_nonterminal_wait_error_keeps_frame_owned(self, patched_setup, error_type):
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        native = _ControlledNativeHandle()
        patched_setup["submit_dispatch"].return_value = native
        rt = DistributedWorker(compiled)
        handle = rt.submit(compiled, _resident(rt, (16, 16)))
        with patch.object(native, "result", side_effect=error_type("wait interrupted")):
            with pytest.raises(error_type, match="wait interrupted"):
                handle.result()
            with pytest.raises(error_type, match="wait interrupted"):
                _ = handle.done
        assert handle in rt._active_dispatch_handles
        assert any(frame.in_use for frame in rt._dispatch_frames)
        assert not handle._terminal
        native.complete()
        handle.result()
        assert all(not frame.in_use for frame in rt._dispatch_frames)
        rt.close()

    def test_terminal_timeout_error_retires_frame(self, patched_setup):
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        native = _ControlledNativeHandle()
        patched_setup["submit_dispatch"].return_value = native
        rt = DistributedWorker(compiled)
        handle = rt.submit(compiled, _resident(rt, (16, 16)))
        native.complete(error=TimeoutError("terminal execution failure"))
        with pytest.raises(TimeoutError, match="terminal execution failure"):
            handle.result()
        assert handle.done
        assert all(not frame.in_use for frame in rt._dispatch_frames)
        rt.close()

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

    def test_submit_waits_for_frame_retirement_before_allocating_metadata(self, patched_setup):
        m = patched_setup
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        natives = [_ControlledNativeHandle() for _ in range(3)]
        m["submit_dispatch"].side_effect = natives
        rt = DistributedWorker(compiled)
        arg = _resident(rt, (16, 16))
        first = rt.submit(compiled, arg)
        second = rt.submit(compiled, arg)
        assert m["make_call_config"].call_count == 3  # prepare + two accepted dispatches

        third_result: list[DistributedRunHandle] = []
        third_error: list[BaseException] = []

        def submit_third() -> None:
            try:
                third_result.append(rt.submit(compiled, arg))
            except BaseException as exc:  # noqa: BLE001 - asserted below
                third_error.append(exc)

        caller = threading.Thread(target=submit_third)
        caller.start()
        assert not natives[0].result_started.is_set()
        # Backpressure happens before a CallConfig or frame-local tensor map is
        # created for the third dispatch.
        assert m["make_call_config"].call_count == 3
        assert not third_result

        natives[0].complete()
        first.result()
        caller.join(timeout=2)
        assert not caller.is_alive()
        assert not third_error
        assert len(third_result) == 1
        assert first.done is True
        assert m["make_call_config"].call_count == 4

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
        with pytest.raises(RuntimeError, match="first dispatch failed"):
            first.result()
        third = rt.submit(compiled, arg)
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

        m["load_entry"].return_value = (MagicMock(name="entry_fn"), alloc_intermediates)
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


class TestPerTaskRingSizing:
    """A per-dispatch ``RunConfig`` sizes that dispatch's runtime ring buffers.

    ``_make_call_config`` runs once at construction to build the program's
    prewarm baseline. Every accepted asynchronous dispatch receives a fresh
    snapshot; a ``RunConfig`` adds that dispatch's overrides.
    """

    # ``_submit_dispatch(w, entry_fn, tensors, chip_cids, sub_ids, call_config, ...)``
    _CALL_CONFIG_ARG = 5

    def test_no_config_snapshots_prepared_baseline(self, patched_setup):
        m = patched_setup
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        rt = DistributedWorker(compiled)
        # Construction builds the baseline exactly once.
        assert m["make_call_config"].call_count == 1
        baseline = m["make_call_config"].return_value
        fresh = MagicMock(name="FreshCallConfig")
        m["make_call_config"].return_value = fresh

        rt(_resident(rt, (16, 16)))

        assert m["make_call_config"].call_count == 2
        assert fresh is not baseline
        assert m["submit_dispatch"].call_args.args[self._CALL_CONFIG_ARG] is fresh
        rt.close()

    def test_per_dispatch_config_rebuilds_call_config(self, patched_setup):
        from pypto.runtime import RunConfig  # noqa: PLC0415

        m = patched_setup
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        rt = DistributedWorker(compiled)
        assert m["make_call_config"].call_count == 1  # baseline at construction

        rc = RunConfig(platform="a2a3sim", ring_task_window=64, ring_heap=4 * 1024 * 1024)
        rt(_resident(rt, (16, 16)), config=rc)

        # A per-dispatch config rebuilds from (program DistributedConfig, rc).
        assert m["make_call_config"].call_count == 2
        rebuild = m["make_call_config"].call_args
        assert rebuild.args[0] is compiled._distributed_config
        assert rebuild.args[1] is rc
        # The freshly built config (not None) is what reaches _dispatch.
        assert (
            m["submit_dispatch"].call_args.args[self._CALL_CONFIG_ARG] is m["make_call_config"].return_value
        )
        rt.close()

    def test_run_method_forwards_per_dispatch_config(self, patched_setup):
        from pypto.runtime import RunConfig  # noqa: PLC0415

        m = patched_setup
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        rt = DistributedWorker(compiled)

        rc = RunConfig(platform="a2a3sim", ring_dep_pool=256)
        rt.run(compiled, _resident(rt, (16, 16)), config=rc)

        # rt.run(...) honors the same per-dispatch ring sizing as rt(...).
        assert m["make_call_config"].call_count == 2
        assert m["make_call_config"].call_args.args[1] is rc
        rt.close()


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
        programs = {"target": object(), "drafter": object()}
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

        def emit_pass(*args, dfx_dispatch_idx, **_kwargs):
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
            orch = _RecordingOrch()
            _reset_dfx_dispatch_state(orch, programs, dispatch_idx=dfx_dispatch_idx)
            _submit_chip(orch, programs[program], None, cfg, 0)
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
        assert all(call.args[0] is m["worker"] for call in m["submit_dispatch"].call_args_list)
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
                "_submit_persistent",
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


class TestArenaPrewarm:
    """``init`` prewarms the prebuilt runtime-arena cache with the ring sizing the
    first dispatch will use, so the ~800ms cold build lands at prepare() time
    rather than inside the first (usually timed) dispatch.
    """

    def test_prewarms_with_prepared_baseline_when_no_config(self, patched_setup):
        m = patched_setup
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        rt = DistributedWorker(compiled)

        # No worker RunConfig → the program's baseline CallConfig (the same one
        # config-less dispatches reuse) is what init prewarms with; no rebuild.
        assert m["make_call_config"].call_count == 1
        assert m["worker"].init.call_args.kwargs["prewarm_config"] is m["make_call_config"].return_value
        rt.close()

    def test_prewarms_with_worker_config_ring_sizing(self, patched_setup):
        from pypto.runtime import RunConfig  # noqa: PLC0415

        m = patched_setup
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        rc = RunConfig(platform="a2a3sim", ring_heap=4 * 1024 * 1024)

        rt = DistributedWorker(compiled, rc)

        # A worker RunConfig builds a second CallConfig from (program
        # DistributedConfig, rc) — the same construction a dispatch with rc uses,
        # so the prewarmed arena's sizing key matches that dispatch's.
        assert m["make_call_config"].call_count == 2
        prewarm_build = m["make_call_config"].call_args
        assert prewarm_build.args[0] is compiled._distributed_config
        assert prewarm_build.args[1] is rc
        assert m["worker"].init.call_args.kwargs["prewarm_config"] is m["make_call_config"].return_value
        rt.close()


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
        compiled = _fake_compiled([_param("a", [1, 128, 128])], [])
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
        alloc_args = patched_setup["worker"].alloc_child_tensor.call_args.args
        assert alloc_args[:2] == (1, (16 * 16 * 4,))
        assert (1, dev.data_ptr) in rt._owned_tensors
        rt.free_tensor(dev, worker_id=1)
        patched_setup["worker"].free.assert_called_once_with(dev.buffer)
        rt.close()


def _compiled_2cards():
    compiled = _fake_compiled([_param("b", [2, 4, 4])], [])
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
    def test_callback_reaches_register(self, patched_setup):
        m = patched_setup
        placeholder = object()

        def real(args):
            return None

        m["load_subs"].return_value = {"sample_and_prepare": placeholder}
        compiled = _fake_compiled([_param("a", [8, 8])], [])

        rt = DistributedWorker(compiled, callbacks={"sample_and_prepare": real})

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

    def test_one_shot_rejects_resident_tensor_before_setup(self, patched_setup):
        from pypto.runtime.distributed_runner import _execute_distributed  # noqa: PLC0415

        compiled = _fake_compiled([_param("a", [8, 8])], [])
        with pytest.raises(TypeError, match=r"same prepared DistributedWorker"):
            _execute_distributed(compiled, [DeviceTensor(0x1000, (8, 8), torch.float32)])
        patched_setup["assemble"].assert_not_called()

    def test_one_shot_enables_sdma_when_a_chip_requires_it(self, patched_setup):
        from pypto.runtime.distributed_runner import _execute_distributed  # noqa: PLC0415

        patched_setup["assemble"].return_value = ({"chip_orch": object()}, "rt_name", True)
        compiled = _fake_compiled([_param("a", [8, 8])], [])

        _execute_distributed(compiled, [torch.zeros(8, 8, dtype=torch.float32)])

        assert patched_setup["construct"].call_args.kwargs["enable_sdma"] is True

    def test_one_shot_retries_incomplete_worker_cleanup(self, patched_setup):
        from pypto.runtime.distributed_runner import _execute_distributed  # noqa: PLC0415

        worker = patched_setup["worker"]
        worker.close.side_effect = [RuntimeError("cleanup pending"), None]
        compiled = _fake_compiled([_param("a", [8, 8])], [])

        _execute_distributed(compiled, [torch.zeros(8, 8, dtype=torch.float32)])

        assert worker.close.call_count == 2


class TestWorkerConstruction:
    def test_forwards_enable_sdma_to_simpler_worker(self, monkeypatch):
        worker_cls = MagicMock(name="simpler.Worker")
        monkeypatch.setitem(sys.modules, "simpler.worker", SimpleNamespace(Worker=worker_cls))
        dc = DistributedConfig(device_ids=[0, 1])

        _construct_worker(dc, "a2a3", "tensormap_and_ringbuffer", 3, enable_sdma=True)

        worker_cls.assert_called_once_with(
            level=3,
            device_ids=[0, 1],
            num_sub_workers=3,
            platform="a2a3",
            runtime="tensormap_and_ringbuffer",
            enable_sdma=True,
        )

    def test_forwards_startup_timeout_to_simpler_worker(self, monkeypatch):
        worker_cls = MagicMock(name="simpler.Worker")
        monkeypatch.setitem(sys.modules, "simpler.worker", SimpleNamespace(Worker=worker_cls))
        dc = DistributedConfig(device_ids=[0, 1])

        _construct_worker(
            dc,
            "a2a3",
            "tensormap_and_ringbuffer",
            3,
            startup_timeout_s=1800.0,
        )

        assert worker_cls.call_args.kwargs["startup_timeout_s"] == 1800.0

    @pytest.mark.parametrize(
        "startup_timeout_s",
        [0.0, -1.0, float("inf"), float("-inf"), float("nan")],
    )
    def test_rejects_invalid_startup_timeout_before_worker_construction(self, monkeypatch, startup_timeout_s):
        worker_cls = MagicMock(name="simpler.Worker")
        monkeypatch.setitem(sys.modules, "simpler.worker", SimpleNamespace(Worker=worker_cls))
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

    def test_distributed_worker_forwards_startup_timeout(self, patched_setup):
        compiled = _fake_compiled([_param("a", [8, 8])], [])

        rt = DistributedWorker(compiled, startup_timeout_s=1800.0)

        assert patched_setup["construct"].call_args.kwargs["startup_timeout_s"] == 1800.0
        rt.close()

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

    def test_returns_alloc_intermediates_when_present(self, tmp_path):
        from pypto.runtime.distributed_runner import _load_orch_entry  # noqa: PLC0415

        root = self._write_orch(
            tmp_path,
            "def host_orch(orch, _args, config, **kw):\n"
            "    return 'ok'\n\n\n"
            "host_orch._pypto_distributed_entry = True\n\n\n"
            "def _alloc_intermediates(tensors):\n"
            "    return None\n",
        )
        entry_fn, alloc_fn = _load_orch_entry(root)
        assert entry_fn.__name__ == "host_orch"
        assert alloc_fn is not None and alloc_fn.__name__ == "_alloc_intermediates"

    def test_alloc_intermediates_accepts_both_signatures(self, tmp_path):
        """The runtime must call a one-arg allocator without ``world_size``.

        Codegen emits ``_alloc_intermediates(tensors, world_size=1)`` so it can size the
        per-rank comm ordering tokens, but a ``build_output/`` produced by an older pypto
        is still replayable via ``from_dir``, and callers may inject their own allocator.
        Both shapes must work.
        """
        from pypto.runtime.distributed_runner import (  # noqa: PLC0415
            _call_alloc_intermediates,
        )

        seen: dict[str, object] = {}

        def old_style(tensors):
            seen["old"] = True

        def new_style(tensors, world_size=1):
            seen["new"] = world_size

        _call_alloc_intermediates(old_style, {}, 4)
        _call_alloc_intermediates(new_style, {}, 4)
        assert seen == {"old": True, "new": 4}

        # A TypeError raised *inside* the allocator must propagate, not be mistaken for a
        # signature mismatch and retried with fewer arguments.
        def boom(tensors, world_size=1):
            raise TypeError("inner failure")

        with pytest.raises(TypeError, match="inner failure"):
            _call_alloc_intermediates(boom, {}, 4)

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

    def test_enables_sdma_when_any_program_requires_it(self, patched_setup):
        m = patched_setup
        m["assemble"].side_effect = [
            ({"chip_a": object()}, "rt_name", False),
            ({"chip_b": object()}, "rt_name", True),
        ]
        prog_a = _fake_compiled([_param("a", [4])], [])
        prog_b = _fake_compiled([_param("b", [8])], [])

        rt = DistributedWorker([prog_a, prog_b])

        assert m["construct"].call_args.kwargs["enable_sdma"] is True
        rt.close()

    def test_single_program_preserves_default_sdma_capability(self, patched_setup):
        rt = DistributedWorker(_fake_compiled([_param("a", [4])], []))

        assert patched_setup["construct"].call_args.kwargs["enable_sdma"] is False
        rt.close()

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
            assert tensors["kv"] is kv  # same pointer in both tensor maps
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
        assert fake_worker.call_args.kwargs["reset_persistent_windows"] is None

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
    def test_host_transfer_contract_survives_registration(
        self, tmp_path, stub_device_runner, monkeypatch, artifact_cached
    ):
        compiled = self._build(tmp_path, ["chip_a", "chip_b"])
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
        _, registered = _register_callables(worker, {}, callables)
        buffer_module = ModuleType("simpler.buffer")
        none_transfer = object()
        setattr(buffer_module, "TensorTransfer", SimpleNamespace(NONE=none_transfer))
        monkeypatch.setitem(sys.modules, "simpler.buffer", buffer_module)
        # Inputs below are torch/DeviceTensor objects. Keep this registration
        # unit test from importing native Simpler through the partially mocked
        # package (which can retry an extension import after a failed import).
        monkeypatch.setattr("pypto.runtime.distributed_runner._is_simpler_tensor", lambda tensor: False)
        tensor = torch.zeros(2)
        wire = object()
        args = MagicMock()
        with patch.object(
            importlib.import_module("pypto.runtime.tensor_arg"), "make_tensor_arg", return_value=wire
        ):
            add_chip_tensor_arg(args, worker, tensor, "INOUT", registered, "chip_a", 1)
            args.add_tensor.assert_called_once_with(wire, "INOUT", transfer=none_transfer)
            args.reset_mock()
            add_chip_tensor_arg(args, worker, tensor, "INPUT", registered, "chip_a", 0)
            args.add_tensor.assert_called_once_with(wire, "INPUT")
            args.reset_mock()
            add_chip_tensor_arg(args, worker, tensor, "INOUT", registered, "chip_b", 1)
            args.add_tensor.assert_called_once_with(wire, "INOUT")
            resident = DeviceTensor(0xABCD, (2,), torch.float32)
            with pytest.raises(ValueError, match="host control tensor slot 1 requires a CPU tensor"):
                add_chip_tensor_arg(args, worker, resident, "INOUT", registered, "chip_a", 1)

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


class _SpyDfxConfig:
    """Minimal stand-in for ``CallConfig`` exposing a mutable ``output_prefix``."""

    def __init__(self, output_prefix: str = "") -> None:
        self.output_prefix = output_prefix


class _RecordingOrch:
    """Records the ``output_prefix`` each ``submit_next_level`` was handed."""

    def __init__(self, chip_count: int | None = None) -> None:
        self.calls: list[tuple[Any, int, str]] = []
        # ``_submit_chip`` reads/writes this per-card dispatch counter on the
        # orch; declare it so the attribute is known to the type checker.
        self._dfx_dispatch_idx: dict[str, int] = {}
        # ``_dispatch.orch_fn`` stamps the placement state on the real
        # Orchestrator; mirror it here. Leaving ``chip_count`` unset models a
        # caller that bypassed ``orch_fn``.
        if chip_count is not None:
            self._pypto_chip_count: int = chip_count
        self._pypto_commless_seq: int = 0

    def submit_next_level(self, callable_id: Any, task_args: Any, config: Any, *, worker: int) -> str:
        self.calls.append((callable_id, worker, config.output_prefix))
        return "submitted"


class TestSubmitChip:
    """``_submit_chip`` derives each dispatch's DFX dir; the runtime applies it."""

    @pytest.mark.parametrize("dfx", [False, True])
    @pytest.mark.parametrize("bindings", [[], [object(), object()]])
    def test_forwards_ccu_bindings_to_selected_worker(self, tmp_path, dfx, bindings):
        orch = _RecordingOrch()
        submit = MagicMock(return_value="submitted")
        orch.submit_next_level = submit
        config = _SpyDfxConfig(output_prefix=str(tmp_path) if dfx else "")
        assert _submit_chip(orch, "chip", "args", config, 1, ccu_bindings=bindings) == "submitted"
        submit.assert_called_once_with("chip", "args", config, worker=1, ccu_bindings=bindings)
        assert submit.call_args.kwargs["ccu_bindings"] is bindings

    def test_forwards_the_base_prefix_unchanged(self):
        orch = _RecordingOrch()
        cfg = _SpyDfxConfig(output_prefix="/work/dfx_outputs")
        ret = _submit_chip(orch, "chip_a", "ta", cfg, 3)
        # The ChipWorker child appends ``rank{r}/d{k}``; this side must not.
        assert orch.calls == [("chip_a", 3, "/work/dfx_outputs")]
        assert cfg.output_prefix == "/work/dfx_outputs"
        assert ret == "submitted"

    def test_distinct_ranks_get_distinct_dirs(self, tmp_path):
        chip_cids = {"chip": object()}
        orch = _RecordingOrch()
        _reset_dfx_dispatch_state(orch, chip_cids)
        cfg = _SpyDfxConfig(output_prefix=str(tmp_path))
        for r in (0, 1, 2):
            _submit_chip(orch, chip_cids["chip"], "ta", cfg, r)
        # Each card's first dispatch is ``d0``, named by where the marker lands.
        for r in (0, 1, 2):
            assert (tmp_path / f"rank{r}" / "d0" / "dispatch_program.json").is_file()
        assert [c[2] for c in orch.calls] == [str(tmp_path)] * 3

    def test_multiple_dispatches_same_card_get_distinct_dirs(self, tmp_path):
        # Several dispatches to ONE card must not share a dir (the runtime
        # rewrites fixed-name artifacts per run, so a shared dir means
        # all-but-the-last are clobbered). Each gets ``d{k}``.
        chip_cids = {"chip_a": object(), "chip_b": object()}
        orch = _RecordingOrch()
        _reset_dfx_dispatch_state(orch, chip_cids)
        cfg = _SpyDfxConfig(output_prefix=str(tmp_path))
        _submit_chip(orch, chip_cids["chip_a"], "ta", cfg, 0)
        _submit_chip(orch, chip_cids["chip_b"], "ta", cfg, 0)  # different program, same card
        _submit_chip(orch, chip_cids["chip_a"], "ta", cfg, 0)  # repeat dispatch, same card
        assert sorted(d.name for d in (tmp_path / "rank0").iterdir()) == ["d0", "d1", "d2"]
        assert [c[2] for c in orch.calls] == [str(tmp_path)] * 3

    def test_oneshot_counter_resets_between_passes(self, tmp_path):
        # The one-shot path forks a fresh child per pass, so its capture counter
        # restarts; the reset with no ``dispatch_idx`` must mirror that.
        chip_cids = {"chip": object()}
        orch = _RecordingOrch()
        cfg = _SpyDfxConfig(output_prefix=str(tmp_path))
        _reset_dfx_dispatch_state(orch, chip_cids)
        _submit_chip(orch, chip_cids["chip"], "ta", cfg, 0)  # pass 1: d0
        _reset_dfx_dispatch_state(orch, chip_cids)  # fresh child per pass
        _submit_chip(orch, chip_cids["chip"], "ta", cfg, 0)  # pass 2: d0 again
        assert [d.name for d in (tmp_path / "rank0").iterdir()] == ["d0"]

    def test_shared_counter_spans_prepared_runs(self, tmp_path):
        # A prepared or persistent worker reuses one child, whose
        # ``local_capture_index`` spans the process. The worker-owned dict must
        # therefore keep counting across runs instead of restarting at d0, or
        # the marker lands in a directory with no capture (plan 135, RC2).
        chip_cids = {"chip": object()}
        shared: dict[str, int] = {}
        orch = _RecordingOrch()
        cfg = _SpyDfxConfig(output_prefix=str(tmp_path))

        for _ in range(2):  # one two-pass run: graph then timing
            _reset_dfx_dispatch_state(orch, chip_cids, dispatch_idx=shared)
            _submit_chip(orch, chip_cids["chip"], "ta", cfg, 0)

        # A later run on the same worker continues the child's numbering.
        _reset_dfx_dispatch_state(orch, chip_cids, dispatch_idx=shared)
        _submit_chip(orch, chip_cids["chip"], "ta", cfg, 0)

        assert sorted(d.name for d in (tmp_path / "rank0").iterdir()) == ["d0", "d1", "d2"]
        for name in ("d0", "d1", "d2"):
            assert (tmp_path / "rank0" / name / "dispatch_program.json").is_file()

    def test_rejected_submit_does_not_advance_the_shared_counter(self, tmp_path):
        # A synchronous rejection creates no capture. Counting it would put every
        # later marker one directory ahead of the child's numbering -- which the
        # per-run reset used to hide and a prepared worker's shared counter would
        # not (plan 135 review, codex P2).
        chip_cids = {"chip": object()}
        shared: dict[str, int] = {}
        cfg = _SpyDfxConfig(output_prefix=str(tmp_path))

        class _RejectingOrch(_RecordingOrch):
            def submit_next_level(self, *args, **kwargs):  # noqa: ANN002, ANN003, ANN201
                raise RuntimeError("stale simpler tensor")

        orch = _RejectingOrch()
        _reset_dfx_dispatch_state(orch, chip_cids, dispatch_idx=shared)
        with pytest.raises(RuntimeError, match="stale simpler tensor"):
            _submit_chip(orch, chip_cids["chip"], "ta", cfg, 0)
        assert shared.get("rank0", 0) == 0, shared

        # The next accepted submit reuses d0 and overwrites the stale marker.
        ok = _RecordingOrch()
        _reset_dfx_dispatch_state(ok, chip_cids, dispatch_idx=shared)
        _submit_chip(ok, chip_cids["chip"], "ta", cfg, 0)
        assert shared["rank0"] == 1
        assert [d.name for d in (tmp_path / "rank0").iterdir()] == ["d0"]

    def test_dfx_off_forwards_unchanged(self):
        orch = _RecordingOrch()
        cfg = _SpyDfxConfig(output_prefix="")
        _submit_chip(orch, "chip", "ta", cfg, 5)
        assert orch.calls == [("chip", 5, "")]
        assert cfg.output_prefix == ""

    def test_commless_dispatches_round_robin_over_chips(self, tmp_path):
        # A comm-less dispatch (``worker=None``) names no chip, but simpler
        # #1436 requires an exact target, so consecutive ones are handed out
        # round-robin over the program's chips — a host_orch with one comm-less
        # dispatch per chip still spreads across them.
        chip_cids = {"chip": object()}
        orch = _RecordingOrch(chip_count=2)
        _reset_dfx_dispatch_state(orch, chip_cids)
        cfg = _SpyDfxConfig(output_prefix=str(tmp_path))
        for _ in range(3):
            _submit_chip(orch, chip_cids["chip"], "ta", cfg, None)
        assert [c[1] for c in orch.calls] == [0, 1, 0]
        # Each resolved chip gets its own dispatch counter.
        for rel in ("rank0/d0", "rank1/d0", "rank0/d1"):
            assert (tmp_path / rel / "dispatch_program.json").is_file()
        assert [c[2] for c in orch.calls] == [str(tmp_path)] * 3

    def test_commless_dispatch_without_chip_count_falls_back_to_chip_zero(self):
        # A caller that bypassed ``orch_fn`` leaves no chip count on ``orch``;
        # chip 0 always exists, so it is the safe fallback.
        orch = _RecordingOrch()
        cfg = _SpyDfxConfig(output_prefix="")
        _submit_chip(orch, "chip", "ta", cfg, None)
        _submit_chip(orch, "chip", "ta", cfg, None)
        assert [c[1] for c in orch.calls] == [0, 0]

    def test_pinned_dispatch_keeps_its_rank(self):
        # A ``device=``-pinned dispatch is never re-placed, even when comm-less
        # dispatches are round-robining alongside it.
        orch = _RecordingOrch(chip_count=2)
        cfg = _SpyDfxConfig(output_prefix="")
        _submit_chip(orch, "chip", "ta", cfg, 1)
        _submit_chip(orch, "chip", "ta", cfg, None)
        _submit_chip(orch, "chip", "ta", cfg, 1)
        assert [c[1] for c in orch.calls] == [1, 0, 1]

    def test_records_each_dispatchs_l2_program(self, tmp_path):
        # Issue #2169: ``rank{w}/d{k}`` says where a dispatch ran, not what it
        # ran, and ``func_id`` only means something within one L2 program. The
        # marker written here is what lets the offline post-pass label a
        # dispatch's records with its own program's kernel names.
        chip_cids = {"lm_head": object(), "mtp_decode_layer": object()}
        orch = _RecordingOrch()
        _reset_dfx_dispatch_state(orch, chip_cids)
        cfg = _SpyDfxConfig(output_prefix=str(tmp_path))

        # One card, two different programs -> d0 and d1 name their own program.
        _submit_chip(orch, chip_cids["mtp_decode_layer"], "ta", cfg, 0)
        _submit_chip(orch, chip_cids["lm_head"], "ta", cfg, 0)

        assert json.loads((tmp_path / "rank0" / "d0" / "dispatch_program.json").read_text()) == {
            "program": "mtp_decode_layer"
        }
        assert json.loads((tmp_path / "rank0" / "d1" / "dispatch_program.json").read_text()) == {
            "program": "lm_head"
        }

    def test_no_marker_when_chip_names_unstamped(self, tmp_path):
        # A caller that bypassed ``_reset_dfx_dispatch_state`` leaves no name
        # table on ``orch``; the dispatch must still go through (the marker is a
        # diagnostic, never a precondition).
        orch = _RecordingOrch()
        cfg = _SpyDfxConfig(output_prefix=str(tmp_path))

        _submit_chip(orch, "chip_a", "ta", cfg, 0)

        assert orch.calls == [("chip_a", 0, str(tmp_path))]
        assert not (tmp_path / "rank0" / "d0" / "dispatch_program.json").exists()


class TestDfxCounterWiring:
    """The prepared paths hand their process-scoped counter to the run closure."""

    def test_prepared_native_dispatch_passes_the_worker_counter(self, monkeypatch):
        import pypto.runtime.distributed_runner as dr  # noqa: PLC0415

        seen: dict[str, object] = {}

        def _fake_submit(*_args: object, **kwargs: object) -> str:
            seen.update(kwargs)
            return "handle"

        monkeypatch.setattr(dr, "_submit_dispatch", _fake_submit)
        worker = dr.DistributedWorker.__new__(dr.DistributedWorker)
        worker._persistent = False
        worker._w = object()
        worker._dfx_dispatch_idx = {}
        state = {"entry_fn": None, "chip_cids": {}, "sub_ids": {}, "device_nums": 1, "window_sources": {}}

        assert worker._submit_prepared_native(state, {}, None, [], []) == "handle"
        assert seen["dfx_dispatch_idx"] is worker._dfx_dispatch_idx

    def test_persistent_request_passes_the_worker_counter(self, monkeypatch):
        import pypto.runtime.distributed_runner as dr  # noqa: PLC0415

        seen: dict[str, object] = {}

        def _fake_reset(_orch: object, _chip_cids: object, **kwargs: object) -> None:
            seen.update(kwargs)

        class _FakeWorker:
            def submit(self, request, **kwargs):  # noqa: ANN001
                request(object(), None, None)
                return "handle"

        monkeypatch.setattr(dr, "_reset_dfx_dispatch_state", _fake_reset)
        worker = dr.DistributedWorker.__new__(dr.DistributedWorker)
        worker._initialize_dispatch_tracking()
        worker._persistent_error = None
        worker._persistent_error_reported = False
        worker._persistent_domains_by_program = {}
        worker._reset_persistent_windows = False
        worker._dfx_dispatch_idx = {}
        worker._w = _FakeWorker()

        def _entry(*_args: object, **_kwargs: object) -> None:
            return None

        state = {
            "persistent_id": "p",
            "chip_cids": {},
            "sub_ids": {},
            "device_nums": 1,
            "entry_fn": _entry,
            "window_sources": {},
        }

        assert worker._submit_persistent(state, {}, None, [], []) == "handle"
        assert seen["dispatch_idx"] is worker._dfx_dispatch_idx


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
    """Stamp the marker ``_submit_chip`` writes for a dispatch of *program*."""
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

    def test_collects_every_cards_dispatch_dirs(self, tmp_path, monkeypatch):
        # Globbing ``rank*`` (rather than iterating a rank count) is what lets a
        # run whose cards are not known up front — e.g. a comm-less program
        # whose dispatches were placed round-robin — get converted at all.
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
        # ``_record_dispatch_program`` is best-effort, so the graph pass can fail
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
        self.aicpu_thread_num = 0
        self.enable_dump_args = 0
        self.enable_pmu = 0
        self.enable_scope_stats = False
        self.enable_chip_swimlane: Any = 0
        self.output_prefix = ""
        self.runtime_env = SimpleNamespace(ring_task_window=0, ring_heap=0, ring_dep_pool=0)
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
        self.free_on_release = True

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
        self._free_from_global_registry(from_close=False)

    def close_sweep(self) -> None:
        """Model Worker.close()'s direct global live-domain sweep."""
        self.close_sweep_count += 1
        self.released = True
        self._free_from_global_registry(from_close=True)

    def _free_from_global_registry(self, *, from_close: bool) -> None:
        if self.freed:
            return
        if not from_close and not self.free_on_release:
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
        self.copy_calls: list[tuple[_FakeBuffer, _FakeBuffer, bytes]] = []
        self.host_buffer_ids: set[int] = set()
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

    def run_with_abandoned_finalization(self, fn, **kwargs):
        """Leave the owner unretired, as an ambiguous finalizer boundary does."""
        resources = self._begin_run()
        try:
            fn(self, None, None)
        finally:
            assert self.worker._building_run_resources is resources
            self.worker._building_run_resources = None
        raise RuntimeError("run finalization abandoned")

    def get_or_allocate_domain(self, **kwargs):
        # Match Simpler's physical-size constraints so lifecycle tests cannot
        # reach reset/reuse assertions with domains the real runtime rejects.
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
            if kwargs.get("memory_source") == "host":
                self.host_buffer_ids.update(
                    id(buffer) for context in handle.contexts.values() for buffer in context.buffers.values()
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

    def copy_to(self, dst: _FakeBuffer, src: _FakeBuffer) -> None:
        if id(dst) in self.host_buffer_ids:
            raise ValueError(
                "Worker.copy_to: use Buffer.shm.buf for CPU copies of Host-source domain buffers"
            )
        payload = ctypes.string_at(int(src.base), int(src.nbytes))
        self.copy_calls.append((dst, src, payload))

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
        _domain_provider=None,
    ):
        del orch, _args, config, tensors, callables, sub_ids, _keep
        assert _domain_provider is not None
        resource_kwargs = (
            {} if memory_source is None else {"memory_source": memory_source, "workspace_engines": ("urma",)}
        )
        with _domain_provider(
            **resource_kwargs,
            name="comm_d0",
            workers=[*range(world_size)],
            window_size=window_size,
            buffers=[
                SimpleNamespace(name=f"buffer_{index}", dtype="opaque", count=size, nbytes=size)
                for index, size in enumerate(sizes)
            ],
        ) as domain:
            seen_handles.append(domain)

    return entry


@pytest.mark.parametrize("persistent", [False, True])
def test_window_sources_are_forwarded_only_at_runtime(patched_setup, persistent):
    m = patched_setup
    seen = []

    def entry(*args, _window_sources, _domain_provider=None, **kwargs):
        seen.append(_window_sources)

    setattr(entry, "_window_source_keys", ("engram",))
    m["load_entry"].return_value = (entry, None)
    compiled = _fake_compiled([_param("a", [16, 16])], [])
    source = io.BytesIO(b"shard")
    files = [source]
    m["worker"].submit.side_effect = lambda fn, **kwargs: (
        fn(MagicMock(), None, None),
        _ImmediateNativeHandle(**kwargs),
    )[1]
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
    @pytest.mark.parametrize("reset", [None, False, True])
    def test_host_domain_reuse_and_reset_policy(self, patched_setup, reset):
        m = patched_setup
        m["worker"]._live_domains = {}
        m["worker"].create_buffer.side_effect = lambda size: _FakeBuffer(0, size, host=True)
        orch = _PersistentOrch(m["worker"])

        def worker_submit(fn, **kwargs):
            orch.run(fn)
            return _ImmediateNativeHandle(**kwargs)

        m["worker"].submit.side_effect = worker_submit
        handles = []
        m["load_entry"].return_value = (
            _persistent_entry(256, handles, buffer_nbytes=(64, 192), memory_source="host"),
            None,
        )
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        compiled._distributed_config = DistributedConfig(device_ids=[0, 1])
        rt = DistributedWorker(compiled, persistent=True, reset_persistent_windows=reset)
        arg = _resident(rt, (16, 16))
        try:
            rt(arg)
            for worker_id, data in handles[0].host_data.items():
                data[:] = b"\xa5" * 320
                handles[0][worker_id].actual_window_size = 320
            m["worker"].create_buffer.reset_mock()
            rt(arg)
            assert handles[0] is handles[1]
            assert len(orch.allocate_calls) == 1
            assert orch.allocate_calls[0]["memory_source"] == "host"
            assert orch.allocate_calls[0]["workspace_engines"] == ("urma",)
            assert orch.copy_calls == []
            m["worker"].create_buffer.assert_not_called()
            expected_window = b"\xa5" * 256 if reset is False else bytes(256)
            for data in handles[0].host_data.values():
                assert data == expected_window + b"\xa5" * 64
                # A leaked memoryview export would prevent resizing on cleanup.
                data.extend(b"done")
        finally:
            rt.close()

    @pytest.mark.parametrize("tensor_source", [False, True])
    @pytest.mark.parametrize("reset", [None, False, True])
    def test_initialized_host_and_device_reuse_share_reset_policy(self, patched_setup, tensor_source, reset):
        from pypto.runtime.window_sources import make_window_initializer  # noqa: PLC0415

        m = patched_setup
        m["worker"]._live_domains = {}
        orch = _PersistentOrch(m["worker"])
        m["worker"].submit.side_effect = lambda fn, **kwargs: (
            orch.run(fn),
            _ImmediateNativeHandle(**kwargs),
        )[1]
        m["worker"].create_buffer.side_effect = lambda size: _FakeBuffer(0, size, host=True)
        source = torch.tensor(list(b"table"), dtype=torch.uint8) if tensor_source else io.BytesIO(b"table")
        device_entry = _persistent_entry(64, [])
        loaded = []

        def entry(orch, *args, _window_sources, _domain_provider, **kwargs):
            initializer = make_window_initializer(_window_sources, (("data", "engram", 5),), 1)
            spec = SimpleNamespace(name="data", dtype="opaque", count=5, nbytes=64)
            with _domain_provider(
                name="host_table",
                workers=[1],
                window_size=64,
                buffers=[spec],
                memory_source="host",
                workspace_engines=("urma",),
                initializer=initializer,
            ) as domain:
                loaded.append(domain.host_data[1][:5])
            device_entry(orch, *args, _domain_provider=_domain_provider, **kwargs)

        setattr(entry, "_window_source_keys", ("engram",))
        m["load_entry"].return_value = (entry, None)
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        with DistributedWorker(
            compiled, persistent=True, reset_persistent_windows=reset, window_sources={"engram": [source]}
        ) as rt:
            arg = _resident(rt, (16, 16))
            rt(arg)
            # Reuse must neither reread a closed file nor copy mutated tensor data.
            if isinstance(source, torch.Tensor):
                source.zero_()
            else:
                source.close()
            rt(arg)
            assert loaded == [b"table", b"table" if reset is False else bytes(5)]
            assert len(orch.allocate_calls) == 2
            # Host bytes above follow the same reset policy as the Device
            # window, but only the Device window may use orch.copy_to.
            expected_copies = [] if reset is False else [(0, 64)]
            assert [(dst.owner_worker_id, dst.nbytes) for dst, _src, _payload in orch.copy_calls] == (
                expected_copies
            )
            assert all(payload == bytes(dst.nbytes) for dst, _src, payload in orch.copy_calls)
            assert len(orch.reuse_calls) == 4

    def test_window_reset_requires_persistent_mode(self):
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        with pytest.raises(ValueError, match="requires persistent=True"):
            DistributedWorker(compiled, reset_persistent_windows=True)

    def test_rejects_artifact_without_domain_provider_hook(self, patched_setup):
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        with pytest.raises(ValueError, match="requires regenerated host orchestration"):
            DistributedWorker(compiled, persistent=True)

    def test_initialization_does_not_require_private_retention_hooks(self, patched_setup):
        m = patched_setup
        del m["worker"]._live_domains
        del m["worker"]._building_run_resources
        m["load_entry"].return_value = (_persistent_entry(64, []), None)
        compiled = _fake_compiled([_param("a", [16, 16])], [])

        rt = DistributedWorker(compiled, persistent=True)
        m["worker"].init.assert_called_once()
        rt.close()

    def test_request_run_fences_reuse_and_zero_domain_by_default(self, patched_setup):
        m = patched_setup
        m["worker"]._live_domains = {}
        created_zero_buffers: list[_FakeBuffer] = []
        released_zero_buffers: list[_FakeBuffer] = []

        def create_dirty_host_buffer(nbytes: int) -> _FakeBuffer:
            buffer = _FakeBuffer(0, nbytes, host=True)
            ctypes.memset(int(buffer.base), 0xA5, nbytes)
            created_zero_buffers.append(buffer)
            return buffer

        def release_host_buffer(buffer: _FakeBuffer) -> None:
            # Simpler holds a non-reentrant submit lock during the callback, so
            # release is only safe after its run journal has been retired.
            assert m["worker"]._building_run_resources is None
            released_zero_buffers.append(buffer)

        m["worker"].create_buffer.side_effect = create_dirty_host_buffer
        m["worker"].release_buffer.side_effect = release_host_buffer
        orch = _PersistentOrch(m["worker"])
        submit_threads: list[int] = []

        def assert_domain_owned_by_current_run() -> None:
            resources = m["worker"]._building_run_resources
            assert resources.live_domains == {"p0:comm_d0": orch.handles[0]}
            assert orch.handles[0].owner is resources

        def worker_submit(fn, **kwargs):
            submit_threads.append(threading.get_ident())
            orch.run(fn, before_retire=assert_domain_owned_by_current_run)
            return _ImmediateNativeHandle(**kwargs)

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
        # The first request receives the freshly-zeroed allocation. The second
        # resets each of its two named buffers on both workers through Buffer
        # handles, reusing one runtime-owned host buffer per distinct size.
        assert [(dst.owner_worker_id, dst.nbytes) for dst, _src, _payload in orch.copy_calls] == [
            (0, 1 << 20),
            (1, 1 << 20),
            (0, 64),
            (1, 64),
        ]
        assert all(payload == bytes(dst.nbytes) for dst, _src, payload in orch.copy_calls)
        assert [src for _dst, src, _payload in orch.copy_calls] == [
            created_zero_buffers[0],
            created_zero_buffers[0],
            created_zero_buffers[1],
            created_zero_buffers[1],
        ]
        assert released_zero_buffers == created_zero_buffers
        assert [call.args[0] for call in m["worker"].release_buffer.call_args_list] == created_zero_buffers
        # A retained domain survives both request run-fences and is released
        # once when the persistent worker closes.
        assert handle.release_count == 1
        assert handle.close_sweep_count == 0
        assert handle.backend_release_count == 1
        assert handle.freed
        assert m["worker"]._live_domains == {}

    @pytest.mark.parametrize("reset_windows", [False, True])
    def test_warm_domain_submission_respects_reset_and_releases_once(self, patched_setup, reset_windows):
        m = patched_setup
        m["worker"]._live_domains = {}
        orch = _PersistentOrch(m["worker"])
        first_native = _ControlledNativeHandle()
        second_native = _ControlledNativeHandle()
        natives = [_ImmediateNativeHandle(), first_native, second_native]

        def worker_submit(fn, **kwargs):
            orch.run(fn)
            return _bind_native(natives.pop(0), kwargs)

        m["worker"].submit.side_effect = worker_submit
        seen_handles: list[Any] = []
        m["load_entry"].return_value = (_persistent_entry(64, seen_handles), None)
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        rt = DistributedWorker(compiled, persistent=True, reset_persistent_windows=reset_windows)
        arg = _resident(rt, (16, 16))

        rt(arg)
        rt.submit(compiled, arg)
        if reset_windows:
            submit_errors = []

            def submit_successor():
                try:
                    rt.submit(compiled, arg)
                except BaseException as error:
                    submit_errors.append(error)

            submitter = threading.Thread(target=submit_successor)
            submitter.start()
            try:
                assert first_native.result_started.wait(timeout=2)
                assert m["worker"].submit.call_count == 2
            finally:
                first_native.complete()
                submitter.join(timeout=2)
            assert not submitter.is_alive()
            assert not submit_errors
        else:
            rt.submit(compiled, arg)
        domain = orch.handles[0]
        assert len(rt._active_dispatch_handles) == 2
        assert first_native.finalized is reset_windows
        assert len(orch.allocate_calls) == 1
        assert seen_handles == [domain, domain, domain]
        assert len(orch.reuse_calls) == 3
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
        assert domain.release_count == 1
        assert domain.backend_release_count == 1
        assert domain.freed

    def test_reused_domain_skips_window_reset_when_disabled(self, patched_setup):
        m = patched_setup
        m["worker"]._live_domains = {}
        orch = _PersistentOrch(m["worker"])
        m["worker"].submit.side_effect = lambda fn, **kwargs: (
            orch.run(fn),
            _ImmediateNativeHandle(**kwargs),
        )[1]
        seen_handles: list[Any] = []
        m["load_entry"].return_value = (_persistent_entry(64, seen_handles), None)
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        compiled._distributed_config = DistributedConfig(device_ids=[0, 1])

        rt = DistributedWorker(compiled, persistent=True, reset_persistent_windows=False)
        arg = _resident(rt, (16, 16))
        rt(arg)
        rt(arg)
        rt.close()

        assert len(orch.allocate_calls) == 1
        assert seen_handles[0] is seen_handles[1]
        assert orch.copy_calls == []
        assert m["worker"].submit.call_count == 2

    @pytest.mark.parametrize("mapping_nbytes", [4096, 2 << 20])
    def test_reset_accepts_aligned_physical_window(self, patched_setup, mapping_nbytes):
        m = patched_setup
        m["worker"]._live_domains = {}
        orch = _PersistentOrch(m["worker"])
        m["worker"].submit.side_effect = lambda fn, **kwargs: (
            orch.run(fn),
            _ImmediateNativeHandle(**kwargs),
        )[1]
        seen_handles: list[Any] = []
        m["load_entry"].return_value = (_persistent_entry(64, seen_handles), None)
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        compiled._distributed_config = DistributedConfig(device_ids=[0, 1])
        rt = DistributedWorker(compiled, persistent=True)
        arg = _resident(rt, (16, 16))
        try:
            rt(arg)
            # A5 reports its aligned physical mapping; named buffers still
            # cover only the requested extent, so padding must not be copied.
            for context in orch.handles[0].contexts.values():
                context.actual_window_size = mapping_nbytes
            rt(arg)

            assert len(orch.allocate_calls) == 1
            assert seen_handles[0] is seen_handles[1]
            assert [(dst.owner_worker_id, len(payload)) for dst, _src, payload in orch.copy_calls] == [
                (0, 64),
                (1, 64),
            ]
            assert all(payload == bytes(64) for _dst, _src, payload in orch.copy_calls)
        finally:
            rt.close()
        assert orch.handles[0].backend_release_count == 1
        assert orch.handles[0].freed

    def test_reset_rejects_undersized_physical_window(self, patched_setup):
        m = patched_setup
        m["worker"]._live_domains = {}
        orch = _PersistentOrch(m["worker"])
        m["worker"].submit.side_effect = lambda fn, **kwargs: (
            orch.run(fn),
            _ImmediateNativeHandle(**kwargs),
        )[1]
        m["load_entry"].return_value = (_persistent_entry(64, []), None)
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        compiled._distributed_config = DistributedConfig(device_ids=[0, 1])
        rt = DistributedWorker(compiled, persistent=True)
        arg = _resident(rt, (16, 16))
        try:
            rt(arg)
            # Validate every rank before any copy, including a short mapping
            # on a later rank after an earlier rank passed the size check.
            orch.handles[0].contexts[1].actual_window_size = 32
            with pytest.raises(RuntimeError, match="window.*worker 1"):
                rt(arg)
            assert orch.copy_calls == []
        finally:
            rt.close()

    def test_reset_rejects_unnamed_window_slack(self, patched_setup):
        m = patched_setup
        m["worker"]._live_domains = {}
        orch = _PersistentOrch(m["worker"])
        m["worker"].submit.side_effect = lambda fn, **kwargs: (
            orch.run(fn),
            _ImmediateNativeHandle(**kwargs),
        )[1]
        m["load_entry"].return_value = (
            _persistent_entry(128, [], buffer_nbytes=(64,)),
            None,
        )
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        rt = DistributedWorker(compiled, persistent=True)
        arg = _resident(rt, (16, 16))
        rt(arg)
        m["worker"].create_buffer.reset_mock()

        with pytest.raises(RuntimeError, match="named buffers to cover its window"):
            rt(arg)

        m["worker"].create_buffer.assert_not_called()
        assert m["worker"].submit.call_count == 1
        rt.close()

    def test_reset_buffer_is_released_after_failed_run(self, patched_setup):
        m = patched_setup
        m["worker"]._live_domains = {}
        orch = _PersistentOrch(m["worker"])
        m["worker"].submit.side_effect = lambda fn, **kwargs: (
            orch.run(fn),
            _ImmediateNativeHandle(**kwargs),
        )[1]
        m["load_entry"].return_value = (_persistent_entry(64, []), None)
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        rt = DistributedWorker(compiled, persistent=True)
        arg = _resident(rt, (16, 16))
        rt(arg)

        created: list[_FakeBuffer] = []
        released: list[_FakeBuffer] = []

        def create_dirty_host_buffer(nbytes: int) -> _FakeBuffer:
            buffer = _FakeBuffer(0, nbytes, host=True)
            ctypes.memset(int(buffer.base), 0xA5, nbytes)
            created.append(buffer)
            return buffer

        def release_after_run(buffer: _FakeBuffer) -> None:
            assert m["worker"]._building_run_resources is None
            released.append(buffer)

        m["worker"].create_buffer.side_effect = create_dirty_host_buffer
        m["worker"].release_buffer.side_effect = release_after_run
        original_copy_to = orch.copy_to

        def fail_copy(dst: _FakeBuffer, src: _FakeBuffer) -> None:
            original_copy_to(dst, src)
            raise RuntimeError("persistent reset copy failed")

        orch.copy_to = fail_copy
        with pytest.raises(RuntimeError, match="persistent reset copy failed"):
            rt(arg)

        assert len(created) == 1
        assert released == created
        assert orch.copy_calls[-1][2] == bytes(64)
        rt.close()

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
            _domain_provider=None,
        ):
            del orch, _args, config, tensors, callables, sub_ids, world_size, _domain_provider
            nonlocal task_args_ref
            task_args = TaskArgsSentinel()
            task_args_ref = weakref.ref(task_args)
            _keep.append(task_args)

        def assert_task_args_alive() -> None:
            assert task_args_ref is not None
            assert task_args_ref() is not None

        native = _ControlledNativeHandle(on_result=assert_task_args_alive)

        def worker_submit(fn, **kwargs):
            orch.run(fn, before_retire=assert_task_args_alive)
            native.complete()
            return _bind_native(native, kwargs)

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
        m["worker"].submit.side_effect = lambda fn, **kwargs: (
            orch.run(fn),
            _ImmediateNativeHandle(**kwargs),
        )[1]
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
            reset_persistent_windows=True,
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
        # Only program A is reused; program B's first use needs no reset.
        assert [(dst.owner_worker_id, dst.nbytes) for dst, _src, _payload in orch.copy_calls] == [
            (0, 64),
            (1, 64),
        ]
        # Isolation does not change final ownership: each retained domain is
        # released exactly once when the shared persistent worker closes.
        assert [handle.release_count for handle in orch.handles] == [1, 1]
        assert [handle.close_sweep_count for handle in orch.handles] == [0, 0]
        assert [handle.backend_release_count for handle in orch.handles] == [1, 1]

    def test_domain_release_error_reaches_close(self, patched_setup):
        m = patched_setup
        m["worker"]._live_domains = {}
        orch = _PersistentOrch(m["worker"])
        m["worker"].submit.side_effect = lambda fn, **kwargs: (
            orch.run(fn),
            _ImmediateNativeHandle(**kwargs),
        )[1]
        m["load_entry"].return_value = (_persistent_entry(64, []), None)
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        rt = DistributedWorker(compiled, persistent=True)
        rt(_resident(rt, (16, 16)))
        handle = orch.handles[0]
        handle.release_error = RuntimeError("persistent domain release failed")

        with pytest.raises(RuntimeError, match="persistent domain release failed"):
            rt.close()

        assert handle.release_count == 1
        assert handle.close_sweep_count == 1
        # Worker.close() observes the cached backend failure instead of
        # issuing the collective release a second time.
        assert handle.backend_release_count == 1
        assert not handle.freed
        assert m["worker"]._live_domains == {"p0:comm_d0": handle}
        m["worker"].close.assert_called_once_with()

    def test_unfreed_domain_release_reaches_close(self, patched_setup):
        m = patched_setup
        orch = _PersistentOrch(m["worker"])
        m["worker"].submit.side_effect = lambda fn, **kwargs: (
            orch.run(fn),
            _ImmediateNativeHandle(**kwargs),
        )[1]
        m["load_entry"].return_value = (_persistent_entry(64, []), None)
        compiled = _fake_compiled([_param("a", [16, 16])], [])
        rt = DistributedWorker(compiled, persistent=True)
        rt(_resident(rt, (16, 16)))
        handle = orch.handles[0]
        handle.free_on_release = False

        with pytest.raises(RuntimeError, match="did not free.*p0:comm_d0"):
            rt.close()

        assert handle.release_count == 1
        assert handle.close_sweep_count == 1
        assert handle.backend_release_count == 1
        assert handle.freed
        assert m["worker"]._live_domains == {}
        m["worker"].close.assert_called_once_with()

    def test_dispatch_error_defers_domain_to_worker_close(self, patched_setup):
        m = patched_setup
        m["worker"]._live_domains = {}
        orch = _PersistentOrch(m["worker"])
        m["worker"].submit.side_effect = lambda fn, **kwargs: (
            orch.run(fn),
            _ImmediateNativeHandle(**kwargs),
        )[1]

        def failing_entry(
            orch,
            _args,
            config,
            *,
            tensors,
            callables,
            sub_ids,
            _keep,
            world_size,
            _domain_provider=None,
        ):
            del orch, _args, config, tensors, callables, sub_ids, _keep
            assert _domain_provider is not None
            with _domain_provider(
                name="comm_d0",
                workers=[*range(world_size)],
                window_size=64,
                buffers=[SimpleNamespace(name="signal", dtype="opaque", count=64, nbytes=64)],
            ):
                raise RuntimeError("persistent dispatch failed")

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

        def worker_submit(fn, **kwargs):
            del fn
            return _bind_native(native, kwargs)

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
            _domain_provider=None,
        ):
            del orch, _args, config, tensors, callables, sub_ids, _keep, world_size, _domain_provider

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


def test_persistent_domain_identity_includes_source_and_workspace():
    base = {"workers": [0, 1], "window_size": 256, "buffers": []}
    device = DistributedWorker._persistent_domain_spec(base)
    host = DistributedWorker._persistent_domain_spec({**base, "memory_source": "host"})
    urma = DistributedWorker._persistent_domain_spec({**base, "workspace_engines": ("urma",)})
    assert len({device, host, urma}) == 3


@pytest.fixture
def external_window_worker(patched_setup, tmp_path, request):
    from pypto.runtime.comm_domain import (  # noqa: PLC0415
        CommDomain,
        DomainBufferSpec,
        DomainState,
        build_domain_layout,
    )

    compiled = _fake_compiled(
        [_ParamInfo("a", ParamDirection.In, (4,), DataType.FP32, "ND", is_distributed=True)], []
    )
    compiled.output_dir = tmp_path
    compiled.platform = "a2a3"

    def entry(_orch, _args, _config, *, _domain_provider=None, **_kwargs):
        pass

    setattr(entry, "_window_requirements", {0: (True, (), None)})
    patched_setup["load_entry"].return_value = entry, None
    patched_setup["worker"]._accepted_run_handles = set()
    patched_setup["worker"]._abandoned_run_handles = []
    patched_setup["worker"]._hierarchical_start_cv = threading.Condition()
    with DistributedWorker(compiled, persistent=getattr(request, "param", False)) as worker:
        slots, _ = build_domain_layout([DomainBufferSpec("table", (4,), DataType.FP32)])
        domain = CommDomain(worker, (0,), slots, "device", ())
        domain._native = MagicMock(freed=False)
        domain._native.release.side_effect = lambda: setattr(domain._native, "freed", True)
        domain._ref = MagicMock(owner_instance_id=b"instance", domain_id=10, generation=1)
        domain._state = DomainState.LIVE
        domain._tokens[0] = MagicMock()
        worker._external_domains[domain.ref] = domain
        yield worker, compiled, domain


@pytest.mark.parametrize("external_window_worker", [True], indirect=True)
def test_persistent_submit_forwards_shared_window_args_and_completion(patched_setup, external_window_worker):
    worker, compiled, domain = external_window_worker
    backend = patched_setup["worker"]
    seen = []

    def submit(fn, args, **kwargs):
        seen.append((args, kwargs))
        fn(backend._orch, args, None)
        return _ImmediateNativeHandle(**kwargs)

    backend.submit.side_effect = submit
    table = domain.tensor("table")
    first = worker.submit(compiled, table)
    first_native = first._native_handle
    second = worker.submit(compiled, table)
    second.result()
    first.result()
    assert len(seen) == 2
    assert seen[0][0] is not seen[1][0]
    for args, kwargs in seen:
        assert args.add_scalar.call_count == 4
        assert callable(kwargs["completion_callback"])
    assert seen[0][1]["success_predecessor"] is None
    assert first_native.finalized
    assert seen[1][1]["success_predecessor"] is first_native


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
            patched_setup["worker"].release_buffer.assert_not_called()
        finally:
            native.complete()
        release.result(timeout=2)
    domain._native.release.assert_called_once()
    patched_setup["worker"].release_buffer.assert_called_once()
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
    cleanup = MagicMock()

    def abandon(_state, _tensors, _config, _keepalive, callbacks, **_kwargs):
        callbacks.append(cleanup)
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
    cleanup.assert_not_called()
    domain._native.release.assert_not_called()
    native_worker.release_buffer.assert_not_called()

    native_worker.close.side_effect = lambda: setattr(domain._native, "freed", True)
    worker.close()
    assert not frame.in_use
    assert not frame.keepalive
    assert not frame.cleanup
    cleanup.assert_not_called()  # Native whole-worker teardown reclaimed the buffers.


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
    patched_setup["worker"].release_buffer.assert_called_once()


@pytest.mark.parametrize("directory, expected", [(1, 1), (2, 2), (7, 3)])
def test_dispatch_frame_capacity_uses_host_bytes_and_native_directory(
    monkeypatch, native_completion_protocol, directory, expected
):
    import pypto.runtime.distributed_runner as dr  # noqa: PLC0415

    class Backend:
        def wait_any(self, handles):
            return None

        def wake_wait_any(self):
            pass

        def cancel_wait_any(self):
            pass

        @property
        def run_identity_capacity(self):
            return directory

    worker = DistributedWorker.__new__(DistributedWorker)
    worker._w = Backend()
    worker._dispatch_frames = [dr._DispatchFrame(0)]
    compiled = _fake_compiled([], [])
    worker._states = {compiled: {"alloc_fn": None, "base_tensor_frames": ({},), "device_nums": 2}}
    worker._pool_budget = {}
    monkeypatch.setattr(dr.os, "sysconf", lambda key: 4096 if key == "SC_PAGE_SIZE" else 128)
    monkeypatch.setattr(worker, "_host_frame_resources", lambda states: (4096, 0))
    worker._configure_dispatch_frames()
    assert len(worker._dispatch_frames) == expected
    assert len(worker._states[compiled]["base_tensor_frames"]) == expected
    assert worker._pool_budget["host_extra_bytes"] == 8192


@pytest.mark.parametrize(
    "shared, observable, expected", [(True, True, 4), (False, True, 64), (True, False, 1)]
)
def test_dispatch_frame_budget_accounts_shared_storage_descriptors(
    monkeypatch, native_completion_protocol, shared, observable, expected
):
    import pypto.runtime.distributed_runner as dr  # noqa: PLC0415

    class Backend:
        run_identity_capacity = 64
        wait_any = wake_wait_any = cancel_wait_any = lambda *args: None

    def allocate(tensors, world_size):
        values = [torch.zeros(1) for _ in range(world_size)]
        if shared:
            values = [value.share_memory_() for value in values]
        tensors["values"] = values
        tensors["aliases"] = [value.view(-1) for value in values]

    initial = {}
    allocate(initial, 8)
    worker = DistributedWorker.__new__(DistributedWorker)
    worker._w = Backend()
    worker._dispatch_frames = [dr._DispatchFrame(0)]
    worker._states = {
        _fake_compiled([], []): {"alloc_fn": allocate, "base_tensor_frames": (initial,), "device_nums": 8}
    }
    worker._pool_budget = {}
    monkeypatch.setattr(dr.resource, "getrlimit", lambda kind: (128, 128))
    original_listdir = dr.os.listdir

    def listdir(path):
        if path != "/proc/self/fd":
            return original_listdir(path)
        if not observable:
            raise FileNotFoundError(path)
        return list(range(16))

    monkeypatch.setattr(dr.os, "listdir", listdir)
    monkeypatch.setattr(dr.os, "sysconf", lambda key: 4096 if key == "SC_PAGE_SIZE" else 2**20)
    worker._configure_dispatch_frames()
    assert len(worker._dispatch_frames) == expected
    if shared:
        assert worker._pool_budget["host_frame_shared_storages"] == 8
        assert worker._pool_budget["host_extra_descriptors"] == (28 if observable else 0)


def test_declared_device_cost_limits_host_replication_before_fork(monkeypatch, native_completion_protocol):
    import pypto.runtime.distributed_runner as dr  # noqa: PLC0415

    class Backend:
        run_identity_capacity = 4096
        wait_any = wake_wait_any = cancel_wait_any = lambda *args: None

    worker = DistributedWorker.__new__(DistributedWorker)
    worker._w = Backend()
    worker._dispatch_frames = [dr._DispatchFrame(0)]
    allocations = []
    domain = SimpleNamespace(workers=(0, 1), window_size=64 * 1024 * 1024)
    worker._states = {
        _fake_compiled([], []): {
            "alloc_fn": lambda tensors, world_size: allocations.append(world_size),
            "base_tensor_frames": ({},),
            "device_nums": 2,
            "domain_plan": SimpleNamespace(declarations=(domain,)),
        }
    }
    worker._pool_budget = {}
    monkeypatch.setattr(dr.os, "sysconf", lambda key: 4096 if key == "SC_PAGE_SIZE" else 2**20)
    worker._configure_dispatch_frames()
    assert len(worker._dispatch_frames) == 2
    assert allocations == [2]


@pytest.mark.parametrize("extra_copies", [None, 0, 1, 2, 5])
def test_domain_pool_capacity_uses_weakest_rank_budget(monkeypatch, extra_copies):
    import pypto.runtime.distributed_runner as dr  # noqa: PLC0415

    cost = 10 * 1024 * 1024
    calls = []
    queries = {0: 0, 1: 0}

    def memory(rank):
        if extra_copies is None:
            raise NotImplementedError("simulator has no physical-memory telemetry")
        queries[rank] += 1
        # Rank 0 has room for more copies; rank 1 determines the common pool.
        free = (5 if rank == 0 else extra_copies) * cost * 64
        return SimpleNamespace(free_bytes=free + (cost if queries[rank] == 1 else 0))

    worker = DistributedWorker.__new__(DistributedWorker)
    worker._persistent = True
    worker._active_dispatch_handles = set()
    worker._accepting_dispatches = False
    worker._pool_budget = {}
    worker.dc = DistributedConfig(device_ids=[0, 1])
    worker._w = SimpleNamespace(device_memory_info=memory)
    worker._dispatch_frames = [dr._DispatchFrame(i) for i in range(7)]
    state: dict[str, Any] = {
        "persistent_id": "p",
        "domain_plan": object(),
        "base_tensor_frames": tuple({} for _ in range(7)),
    }
    worker._states = {_fake_compiled([], []): state}
    worker._persistent_domains_by_program = {}

    def prewarm(state, slot):
        calls.append(slot)
        handle = SimpleNamespace(
            contexts={rank: SimpleNamespace(actual_window_size=cost - 2 * 1024 * 1024) for rank in (0, 1)}
        )
        worker._persistent_domains_by_program[f"p:frame{slot}"] = {"comm": ((), handle)}

    monkeypatch.setattr(worker, "_prewarm_domain_frame", prewarm)
    worker._prewarm_dispatch_domains()
    expected = 1 + (extra_copies or 0)
    assert calls == list(range(expected))
    assert len(worker._dispatch_frames) == 7
    assert len(state["domain_pool_ids"]) == expected
    if extra_copies is not None:
        assert worker._pool_budget["device_p_rank_1_frame_bytes"] == cost


def test_large_scratch_program_does_not_reduce_other_programs_to_one_slot(monkeypatch):
    import pypto.runtime.distributed_runner as dr  # noqa: PLC0415

    mib = 1024 * 1024
    sizes = {"prefill": 800 * mib, "decode": 13 * mib}
    calls = []
    worker = DistributedWorker.__new__(DistributedWorker)
    worker._persistent = True
    worker._active_dispatch_handles = set()
    worker._accepting_dispatches = False
    worker._pool_budget = {}
    worker._dispatch_frames = [dr._DispatchFrame(i) for i in range(2)]
    worker._persistent_domains_by_program = {}
    worker._states = {
        _fake_compiled([], []): {
            "persistent_id": name,
            "domain_plan": object(),
            "base_tensor_frames": ({}, {}),
        }
        for name in sizes
    }
    worker.dc = DistributedConfig(device_ids=[0, 1])
    worker._w = SimpleNamespace(device_memory_info=lambda rank: SimpleNamespace(free_bytes=4096 * mib))

    def prewarm(state, slot):
        name = state["persistent_id"]
        calls.append((name, slot))
        handle = SimpleNamespace(
            contexts={rank: SimpleNamespace(actual_window_size=sizes[name]) for rank in (0, 1)}
        )
        worker._persistent_domains_by_program[f"{name}:frame{slot}"] = {"comm": ((), handle)}

    monkeypatch.setattr(worker, "_prewarm_domain_frame", prewarm)
    worker._prewarm_dispatch_domains()
    assert calls == [("prefill", 0), ("decode", 0), ("decode", 1)]
    assert [len(state["domain_pool_ids"]) for state in worker._states.values()] == [1, 2]


def test_completion_reaper_retires_any_terminal_frame_without_oldest_wait():
    import pypto.runtime.distributed_runner as dr  # noqa: PLC0415

    class Events:
        def __init__(self):
            self.cv = threading.Condition()
            self.ready = []
            self.entered = threading.Event()

        def wait_any(self, handles):
            with self.cv:
                self.entered.set()
                self.cv.wait_for(lambda: bool(self.ready))
                return self.ready.pop(0)

        def publish(self, handle):
            with self.cv:
                self.ready.append(handle)
                self.cv.notify_all()

    backend = Events()
    worker = DistributedWorker.__new__(DistributedWorker)
    worker._w = backend
    worker._dispatch_cv = threading.Condition()
    worker._completion_stop = False
    worker._completion_thread = None
    worker._persistent = True
    worker._persistent_error = None
    worker._persistent_error_reported = False
    first_native = _ControlledNativeHandle()
    second_native = _ImmediateNativeHandle()
    frames = [dr._DispatchFrame(i, in_use=True) for i in range(2)]
    first = DistributedRunHandle(worker, first_native, frames[0], 1)
    second = DistributedRunHandle(worker, second_native, frames[1], 2)
    frames[0].handle, frames[1].handle = first, second
    worker._unobserved_dispatch_errors = {}
    worker._active_dispatch_handles = {first, second}
    thread = threading.Thread(target=worker._reclaim_completed_dispatches)
    thread.start()
    try:
        assert backend.entered.wait(2)
        backend.publish(second_native)
        with worker._dispatch_cv:
            assert worker._dispatch_cv.wait_for(lambda: not frames[1].in_use, timeout=2)
        assert frames[0].in_use
        assert not first_native.result_started.is_set()
        assert second.done
    finally:
        worker._completion_stop = True
        backend.publish(None)
        thread.join(2)
        assert not thread.is_alive()


@pytest.mark.parametrize("failure_stage", ["cleanup", "postprocess"])
def test_native_success_publication_includes_pypto_cleanup_and_postprocess(domain_pool, failure_stage):
    env = domain_pool
    callbacks = []
    calls = []

    class Native:
        def __init__(self, callback):
            _bind_native(self, {"completion_callback": callback})

        def result(self, timeout=None):
            _finish_native(self)

    def submit(fn, **kwargs):
        callbacks.append(kwargs)
        fn(env.orch, None, None)
        return Native(kwargs["completion_callback"])

    env.backend.submit.side_effect = submit
    arg = _resident(env.worker, (16, 16))
    first = env.worker.submit(env.compiled, arg)

    def cleanup():
        calls.append("cleanup")
        if failure_stage == "cleanup":
            raise RuntimeError("cleanup failed")

    def postprocess():
        calls.append("postprocess")
        raise RuntimeError("postprocess failed")

    first._frame.cleanup.append(cleanup)
    first._postprocess = postprocess
    second = env.worker.submit(env.compiled, arg)
    assert callbacks[0]["success_predecessor"] is None
    assert callbacks[1]["success_predecessor"] is first._native_handle
    for _ in range(2):
        with pytest.raises(RuntimeError, match=f"{failure_stage} failed"):
            first.result()
    assert calls == (["cleanup"] if failure_stage == "cleanup" else ["cleanup", "postprocess"])
    # The native unit tests cover dependency cancellation. This fixture checks
    # callback/dependency wiring and exactly-once outer result publication.
    second.result()


def test_worker_without_native_event_api_preserves_mainline_dispatch(patched_setup, monkeypatch):
    compiled = _fake_compiled([], [])
    backend = patched_setup["worker"]
    # Use the pinned Simpler signature, without native completion callbacks.
    backend.submit.side_effect = lambda fn: _ImmediateNativeHandle()
    patched_setup["load_entry"].return_value = (_persistent_entry(64, []), None)
    monkeypatch.setattr(DistributedWorker, "_configure_dispatch_frames", patched_setup["configure_frames"])
    with DistributedWorker(compiled, persistent=True) as worker:
        assert len(worker._dispatch_frames) == 2
        assert not worker._completion_events
        for _ in range(3):
            last = worker.submit(compiled)
        last.result()
    backend.wait_any.assert_not_called()
    backend.wake_wait_any.assert_not_called()
    backend.cancel_wait_any.assert_not_called()


def test_worker_without_reclamation_outcome_uses_legacy_submit(
    patched_setup, native_completion_protocol, monkeypatch
):
    monkeypatch.delattr(native_completion_protocol, "RunReclamationUnconfirmed")
    compiled = _fake_compiled([], [])
    backend = patched_setup["worker"]
    backend.submit.side_effect = lambda fn: _ImmediateNativeHandle()
    patched_setup["load_entry"].return_value = (_persistent_entry(64, []), None)

    with DistributedWorker(compiled, persistent=True) as worker:
        assert not worker._completion_events
        worker.submit(compiled).result()

    backend.wait_any.assert_not_called()


def test_submit_failure_does_not_repeat_native_completion_cleanup(domain_pool, monkeypatch):
    env = domain_pool
    cleanup = []
    monkeypatch.setattr(
        env.worker, "_release_persistent_reset_buffers", lambda buffers: cleanup.append(buffers)
    )

    def reject(fn, **kwargs):
        error = RuntimeError("submission rejected after callback")
        kwargs["completion_callback"](error)
        raise error

    env.backend.submit.side_effect = reject
    arg = _resident(env.worker, (16, 16))
    with pytest.raises(RuntimeError, match="submission rejected"):
        env.worker.submit(env.compiled, arg)
    assert cleanup == [{}]
    assert not env.worker._active_dispatch_handles


def test_unconfirmed_native_callback_retains_frame_after_submit_error(domain_pool, monkeypatch):
    env = domain_pool
    cleanup = MagicMock()
    monkeypatch.setattr(env.worker, "_release_persistent_reset_buffers", cleanup)

    error = ValueError("graph failed")

    def reject(_fn, **kwargs):
        kwargs["completion_callback"](_UnconfirmedReclamation())
        raise error

    env.backend.submit.side_effect = reject
    with pytest.raises(ValueError, match="graph failed") as exc_info:
        env.worker.submit(env.compiled, _resident(env.worker, (16, 16)))
    assert exc_info.value is error
    (frame,) = [frame for frame in env.worker._dispatch_frames if frame.in_use]
    assert frame.abandoned and frame.keepalive and frame.cleanup
    assert not env.worker._active_dispatch_handles
    cleanup.assert_not_called()

    # The native framework close can confirm reclamation and still return the original failure.
    monkeypatch.setattr(type(env.backend), "_close_framework", lambda _backend: error, raising=False)
    with pytest.raises(ValueError, match="graph failed") as close_info:
        env.worker.close()
    assert close_info.value is error
    assert not frame.in_use and not frame.keepalive and not frame.cleanup
    cleanup.assert_not_called()


def test_dynamic_domain_fallback_submits_without_a_settled_predecessor(patched_setup):
    compiled = _fake_compiled([], [])
    backend = patched_setup["worker"]
    patched_setup["load_entry"].return_value = (_persistent_entry(64, []), None)
    submissions = []

    def submit(fn, **kwargs):
        assert kwargs["success_predecessor"] is None
        fn(backend._orch, None, None)
        native = _ImmediateNativeHandle(**kwargs)
        submissions.append(native)
        return native

    backend.submit.side_effect = submit
    with DistributedWorker(compiled, persistent=True) as worker:
        worker.submit(compiled)
        second = worker.submit(compiled)
        assert worker._reset_persistent_windows
        assert submissions[0].finalized
        assert worker._success_predecessor is submissions[1]
        second.result()


@pytest.fixture
def domain_pool(monkeypatch, patched_setup, request):
    import pypto.runtime.distributed_runner as dr  # noqa: PLC0415
    from pypto.runtime.communication_resources import DomainDeclaration, DomainPlan  # noqa: PLC0415

    calls = []
    declarations = []
    allocations = []
    window_reads = []
    spec = SimpleNamespace(name="window", dtype="opaque", count=64, nbytes=64)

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
        _domain_provider=None,
        _window_sources=None,
    ):
        assert _domain_provider is not None
        with _domain_provider(
            name="comm", workers=list(range(world_size)), window_size=64, buffers=[spec]
        ) as domain:
            calls.append(domain)
            window_reads.append(domain.contents)

    plan = DomainPlan(
        (DomainDeclaration("comm", (0,), 64, (("window", "opaque", 64, 64),)),),
        dispatch_scratch=getattr(request, "param", True),
    )
    monkeypatch.setattr(
        sys.modules["simpler.task_interface"], "CommBufferSpec", SimpleNamespace, raising=False
    )
    monkeypatch.setattr(dr, "load_domain_plan", lambda *args: plan)
    patched_setup["load_entry"].return_value = entry, None
    backend = patched_setup["worker"]
    backend.device_memory_info.return_value = SimpleNamespace(free_bytes=1 << 30)

    def allocate(**kwargs):
        if kwargs["name"] in backend._live_domains:
            return backend._live_domains[kwargs["name"]]
        handle = SimpleNamespace(
            name=kwargs["name"],
            retain_after_run=True,
            freed=False,
            contents=0,
            contexts={0: SimpleNamespace(actual_window_size=64)},
        )
        handle.release = lambda: setattr(handle, "freed", True)
        backend._live_domains[handle.name] = handle
        allocations.append(handle)
        return handle

    orch = SimpleNamespace(
        _worker=backend,
        get_or_allocate_domain=allocate,
        get_domain=lambda name: backend._live_domains[name],
        declare_comm_domains=lambda handles: declarations.append(handles),
    )
    backend._orch = orch
    backend.submit.side_effect = lambda fn, **kwargs: (
        fn(orch, None, None),
        _ImmediateNativeHandle(**kwargs),
    )[1]
    compiled = _fake_compiled([_param("a", [16, 16])], [])
    worker = DistributedWorker(compiled, persistent=True, reset_persistent_windows=False)
    try:
        yield SimpleNamespace(
            worker=worker,
            backend=backend,
            compiled=compiled,
            orch=orch,
            calls=calls,
            declarations=declarations,
            allocations=allocations,
            window_reads=window_reads,
        )
    finally:
        worker.close()


def test_domain_pool_keeps_each_frame_bound_to_its_own_domain(domain_pool):
    env = domain_pool
    assert len(env.allocations) == 2
    assert not env.calls
    arg = _resident(env.worker, (16, 16))
    first = env.worker.submit(env.compiled, arg)
    second = env.worker.submit(env.compiled, arg)
    assert not first._native_handle.finalized
    assert env.declarations == [(env.allocations[0],), (env.allocations[1],)]
    assert env.calls == env.allocations
    first.result()
    second.result()


@pytest.mark.parametrize("domain_pool", [False], indirect=True)
def test_complete_resource_contract_preserves_stateful_window_between_queued_calls(domain_pool):
    env = domain_pool
    assert not env.allocations
    arg = _resident(env.worker, (16, 16))
    first = env.worker.submit(env.compiled, arg)
    original = env.calls[0]
    first._native_handle._on_result = lambda: setattr(original, "contents", 7)

    second = env.worker.submit(env.compiled, arg)
    second.result()

    assert original.contents == 7
    assert env.calls == [original, original]
    assert env.window_reads == [0, 7]
    assert env.allocations == [original]
    assert not env.declarations


def test_native_run_id_survives_background_retirement(domain_pool):
    env = domain_pool

    def submit(fn, **kwargs):
        fn(env.orch, None, None)
        native = _ImmediateNativeHandle(**kwargs)
        native._run_id = 41
        native._on_result = lambda: setattr(native, "_run_id", None)
        return native

    env.backend.submit.side_effect = submit
    handle = env.worker.submit(env.compiled, _resident(env.worker, (16, 16)))
    native = handle._native_handle

    handle._result(None, observe_error=False)

    assert handle._native_handle is None
    assert native._run_id is None
    assert handle.native_run_id == 41


def test_close_wakes_a_submitter_waiting_for_frame_capacity(patched_setup):
    env = patched_setup
    compiled = _fake_compiled([_param("a", [16, 16])], [])
    natives = [_ControlledNativeHandle(), _ControlledNativeHandle()]
    env["submit_dispatch"].side_effect = natives
    worker = DistributedWorker(compiled)
    arg = _resident(worker, (16, 16))
    worker.submit(compiled, arg)
    worker.submit(compiled, arg)
    entered = threading.Event()
    submit_errors = []
    close_errors = []

    def blocked_submit():
        entered.set()
        try:
            worker.submit(compiled, arg)
        except BaseException as exc:
            submit_errors.append(exc)

    def close():
        try:
            worker.close()
        except BaseException as exc:
            close_errors.append(exc)

    submitter = threading.Thread(target=blocked_submit)
    submitter.start()
    assert entered.wait(2)
    closer = threading.Thread(target=close)
    closer.start()
    assert natives[0].result_started.wait(2)
    submitter.join(2)
    assert not submitter.is_alive()
    assert len(submit_errors) == 1
    assert "closing" in str(submit_errors[0])
    for native in natives:
        native.complete()
    closer.join(2)
    assert not closer.is_alive()
    assert not close_errors


def test_observer_failure_is_terminal_and_wakes_capacity_waiters():
    worker = DistributedWorker.__new__(DistributedWorker)
    worker._initialize_dispatch_tracking()
    worker._persistent_error = None
    worker._persistent_error_reported = False
    worker._persistent = False
    worker._accepting_dispatches = True
    error = RuntimeError("event observer failed")
    backend = MagicMock()
    backend.wait_any.side_effect = error
    worker._w = backend
    thread = threading.Thread(target=worker._reclaim_completed_dispatches)
    worker._completion_thread = thread
    thread.start()
    thread.join(2)
    assert not thread.is_alive()
    backend.wait_any.assert_called_once()
    with pytest.raises(RuntimeError, match="event observer failed"):
        worker._acquire_dispatch_frame()


def test_observer_start_failure_rolls_back_initialized_native_worker(patched_setup, monkeypatch):
    def fail_start(worker):
        worker._completion_thread = SimpleNamespace(ident=None)
        raise RuntimeError("cannot start observer")

    monkeypatch.setattr(DistributedWorker, "_start_completion_reaper", fail_start)
    with pytest.raises(RuntimeError, match="cannot start observer"):
        DistributedWorker(_fake_compiled([], []))
    patched_setup["worker"].close.assert_called_once()
    patched_setup["worker"].cancel_wait_any.assert_called_once()


def test_done_query_does_not_mark_failure_delivered_to_caller():
    import pypto.runtime.distributed_runner as dr  # noqa: PLC0415

    owner = MagicMock()
    owner._completion_thread = None
    owner._persistent_error_reported = False
    native = _ControlledNativeHandle()
    native.complete(RuntimeError("late failure"))
    handle = DistributedRunHandle(owner, native, dr._DispatchFrame(0, in_use=True), 1)
    assert handle.done
    assert not owner._persistent_error_reported
    with pytest.raises(RuntimeError, match="late failure"):
        handle.result()
    assert owner._persistent_error_reported


def test_close_reports_retired_nonpersistent_failure_after_done_query(patched_setup):
    compiled = _fake_compiled([], [])
    worker = DistributedWorker(compiled)
    native = _ControlledNativeHandle()
    patched_setup["submit_dispatch"].return_value = native
    handle = worker.submit(compiled)
    native.complete(RuntimeError("unobserved dispatch failure"))
    assert handle.done
    with pytest.raises(RuntimeError, match="unobserved dispatch failure"):
        worker.close()
    patched_setup["worker"].close.assert_called_once()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
