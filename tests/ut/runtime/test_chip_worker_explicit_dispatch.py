# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for the explicit dispatch surface on :class:`ChipWorker`.

Exercises ``ChipWorker.run / register`` and the :class:`RegistrationHandle`
returned by ``register`` without touching the device: ``_SimplerWorker`` is
patched so construction does no real work, and ``CompiledProgram`` extraction
helpers (``chip_callable / _build_orch_args / _build_call_config``) are stubbed
to return mocks the tests can inspect.
"""

import gc
import sys
import weakref
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
from pypto.runtime import ChipWorker, RegistrationHandle, RunConfig


@pytest.fixture
def fake_simpler_worker():
    """Patch ``simpler.worker.Worker`` so ChipWorker construction does no I/O."""
    with patch("pypto.runtime.worker._SimplerWorker") as cls:
        instance = MagicMock()
        instance.register.side_effect = lambda cc: 100 + id(cc) % 100  # deterministic cid
        instance.aicpu_dlopen_count = 0
        instance.host_dlopen_count = 0
        cls.return_value = instance
        yield instance


def _fake_compiled(
    platform="a2a3sim",
    runtime="tensormap_and_ringbuffer",
    *,
    enable_sdma=False,
):
    """Build a CompiledProgram mock matching ChipWorker(...) bindings."""
    cc = MagicMock(name="chip_callable")
    compiled = MagicMock(name="CompiledProgram")
    compiled.platform = platform
    compiled.runtime_name = runtime
    compiled.runtime_config = {"enable_sdma": True} if enable_sdma else {}
    compiled.chip_callable = cc
    compiled.output_dir = "/tmp/fake_compiled"
    compiled.output_indices = [2]
    compiled._build_orch_args.return_value = ("orch_args", ["arg0", "arg1", "out_tensor"], False)
    compiled._build_call_config.return_value = MagicMock(name="CallConfig")
    return compiled


# ---------------------------------------------------------------------------
# Worker.run
# ---------------------------------------------------------------------------


def test_run_dispatches_via_run_chip(fake_simpler_worker):
    w = ChipWorker(config=RunConfig(platform="a2a3sim"))
    compiled = _fake_compiled()
    w.run(compiled, 1, 2, 3)
    # simpler.Worker.run called exactly once on this run.
    assert fake_simpler_worker.run.call_count == 1
    cid, orch_args, _cfg = fake_simpler_worker.run.call_args.args
    assert orch_args == "orch_args"
    # cid is the value returned by simpler register for this chip_callable.
    assert cid == fake_simpler_worker.register.return_value or isinstance(cid, int)
    w.close()


def test_run_reuses_cid_across_calls(fake_simpler_worker):
    """Two run() calls with the same compiled hit register once, run twice."""
    w = ChipWorker(config=RunConfig(platform="a2a3sim"))
    compiled = _fake_compiled()
    w.run(compiled, 1, 2, 3)
    w.run(compiled, 1, 2, 3)
    assert fake_simpler_worker.register.call_count == 1
    assert fake_simpler_worker.run.call_count == 2
    w.close()


def test_run_rejects_platform_mismatch(fake_simpler_worker):
    w = ChipWorker(config=RunConfig(platform="a2a3sim"))
    compiled = _fake_compiled(platform="a5sim")
    with pytest.raises(ValueError, match="platform"):
        w.run(compiled, 1, 2, 3)
    w.close()


def test_run_rejects_runtime_mismatch(fake_simpler_worker):
    w = ChipWorker(config=RunConfig(platform="a2a3sim"), runtime="host_build_graph")
    compiled = _fake_compiled(runtime="tensormap_and_ringbuffer")
    with pytest.raises(ValueError, match="runtime"):
        w.run(compiled, 1, 2, 3)
    w.close()


def test_run_requires_init(fake_simpler_worker):
    w = ChipWorker(config=RunConfig(platform="a2a3sim"), auto_init=False)
    compiled = _fake_compiled()
    with pytest.raises(RuntimeError, match="initialized ChipWorker"):
        w.run(compiled, 1, 2, 3)


def test_run_inplace_returns_none(fake_simpler_worker):
    w = ChipWorker(config=RunConfig(platform="a2a3sim"))
    compiled = _fake_compiled()
    # _build_orch_args returns return_style=False — in-place call.
    result = w.run(compiled, 1, 2, 3)
    assert result is None
    w.close()


def test_run_return_style_packs_outputs(fake_simpler_worker):
    """When _build_orch_args reports return_style, run() should pack outputs."""
    w = ChipWorker(config=RunConfig(platform="a2a3sim"))
    compiled = _fake_compiled()
    out_tensor = MagicMock(name="out_tensor")
    compiled._build_orch_args.return_value = ("orch_args", [1, 2, out_tensor], True)
    compiled.output_indices = [2]
    ret = w.run(compiled, 1, 2)
    assert ret is out_tensor
    w.close()


# ---------------------------------------------------------------------------
# Worker.register + RegistrationHandle
# ---------------------------------------------------------------------------


def test_register_returns_handle(fake_simpler_worker):
    w = ChipWorker(config=RunConfig(platform="a2a3sim"))
    compiled = _fake_compiled()
    h = w.register(compiled)
    assert isinstance(h, RegistrationHandle)
    assert h.compiled is compiled
    assert h.closed is False
    w.close()


def test_register_eager_invokes_simpler_register(fake_simpler_worker):
    w = ChipWorker(config=RunConfig(platform="a2a3sim"))
    compiled = _fake_compiled()
    n0 = fake_simpler_worker.register.call_count
    w.register(compiled)
    assert fake_simpler_worker.register.call_count == n0 + 1
    w.close()


def test_calendar_pgo_registrations_are_independent(fake_simpler_worker):
    compiled = _fake_compiled("a5sim", "host_build_graph")
    cc = compiled.chip_callable
    args = MagicMock()
    compiled._build_orch_args.return_value = (args, [1, 2, 3], False)
    compiled._build_call_config.side_effect = lambda *a, **kw: SimpleNamespace(outer_calendar_hash=0)
    fake_simpler_worker.register.side_effect = [101, 102]
    with ChipWorker(config=RunConfig(platform="a5sim"), runtime="host_build_graph") as worker:
        disabled = worker.register(compiled, disable_pgo=True)
        default = worker.register(compiled)
        alias = worker.register(compiled, disable_pgo=True)
        assert disabled.cid == alias.cid == 101
        assert default.cid == 102
        disabled(1, 2, 3)
        worker.run(compiled, 1, 2, 3)
        alias(1, 2, 3)
        default(1, 2, 3)
        worker._run_chip(cc, args, SimpleNamespace(outer_calendar_hash=0))
        keys = [entry.args[2].outer_calendar_hash for entry in fake_simpler_worker.run.call_args_list]
        assert keys == [0] * 5
        assert fake_simpler_worker.register.call_args_list == [call(cc, disable_pgo=True), call(cc)]
        assert [entry.args[0] for entry in fake_simpler_worker.run.call_args_list] == [
            101,
            102,
            101,
            102,
            102,
        ]
    assert fake_simpler_worker.unregister.call_args_list == [call(101), call(102)]


@pytest.mark.parametrize(
    ("platform", "runtime"), [("a2a3sim", "host_build_graph"), ("a5sim", "tensormap_and_ringbuffer")]
)
def test_disable_pgo_requires_a5_hbg(fake_simpler_worker, platform, runtime):
    config = RunConfig(platform=platform)
    with pytest.raises(ValueError, match="A5 host_build_graph"):
        ChipWorker(config=config, runtime=runtime, disable_pgo=True)
    with ChipWorker(config=config, runtime=runtime) as worker:
        with pytest.raises(ValueError, match="A5 host_build_graph"):
            worker.register(_fake_compiled(platform, runtime), disable_pgo=True)
        fake_simpler_worker.register.assert_not_called()


@pytest.mark.parametrize("invalid", [0, 1, None, "false"])
def test_disable_pgo_requires_bool_even_on_cache_hit(fake_simpler_worker, invalid):
    config = RunConfig(platform="a5sim")
    with pytest.raises(TypeError, match="disable_pgo must be a bool"):
        ChipWorker(config=config, runtime="host_build_graph", disable_pgo=invalid)
    with ChipWorker(config=config, runtime="host_build_graph") as worker:
        compiled = _fake_compiled("a5sim", "host_build_graph")
        worker.register(compiled)
        with pytest.raises(TypeError, match="disable_pgo must be a bool"):
            worker.register(compiled, disable_pgo=invalid)
        fake_simpler_worker.register.assert_called_once_with(compiled.chip_callable)


def test_register_rejects_binding_mismatch(fake_simpler_worker):
    w = ChipWorker(config=RunConfig(platform="a2a3sim"))
    compiled = _fake_compiled(platform="a5sim")
    with pytest.raises(ValueError, match="platform"):
        w.register(compiled)
    w.close()


def test_register_accepts_sdma_artifact_on_default_worker(fake_simpler_worker):
    with ChipWorker(config=RunConfig(platform="a2a3sim")) as worker:
        compiled = _fake_compiled(enable_sdma=True)
        handle = worker.register(compiled)
        assert isinstance(handle, RegistrationHandle)
        fake_simpler_worker.register.assert_called_once()


def test_register_accepts_ordinary_artifact_on_sdma_worker(fake_simpler_worker):
    w = ChipWorker(config=RunConfig(platform="a2a3sim"), enable_sdma=True)
    compiled = _fake_compiled()

    handle = w.register(compiled)

    assert isinstance(handle, RegistrationHandle)
    fake_simpler_worker.register.assert_called_once()
    w.close()


def test_handle_call_dispatches(fake_simpler_worker):
    """RegistrationHandle.__call__ dispatches the registered callable."""
    w = ChipWorker(config=RunConfig(platform="a2a3sim"))
    compiled = _fake_compiled()
    h = w.register(compiled)
    fake_simpler_worker.run.reset_mock()
    h(1, 2, 3)
    assert fake_simpler_worker.run.call_count == 1
    w.close()


def test_handle_inherits_ring_capacity_and_rejects_changes(fake_simpler_worker, fake_runtime_env):
    config = RunConfig(ring_heap=4096)
    with ChipWorker(config=config) as worker:
        handle = worker.register(_fake_compiled())
        handle(1, 2, 3)
        handle(1, 2, 3, config=RunConfig(ring_heap=[4096] * 4))
        config.ring_heap = 8192
        with pytest.raises(ValueError, match="ring_heap"):
            handle(1, 2, 3, config=config)
    assert fake_simpler_worker.run.call_count == 2


def test_handle_unregister_marks_closed(fake_simpler_worker):
    w = ChipWorker(config=RunConfig(platform="a2a3sim"))
    compiled = _fake_compiled()
    h = w.register(compiled)
    h.unregister()
    assert h.closed is True
    with pytest.raises(RuntimeError, match="unregistered"):
        h(1, 2, 3)
    w.close()


def test_handle_unregister_does_not_release_simpler_cid(fake_simpler_worker):
    """unregister() must NOT call simpler.Worker.unregister — that's deferred to close()."""
    w = ChipWorker(config=RunConfig(platform="a2a3sim"))
    compiled = _fake_compiled()
    h = w.register(compiled)
    n0 = fake_simpler_worker.unregister.call_count
    h.unregister()
    assert fake_simpler_worker.unregister.call_count == n0
    w.close()


def test_handle_context_manager(fake_simpler_worker):
    w = ChipWorker(config=RunConfig(platform="a2a3sim"))
    compiled = _fake_compiled()
    with w.register(compiled) as h:
        assert h.closed is False
    assert h.closed is True
    w.close()


def test_close_marks_alive_handles_closed(fake_simpler_worker):
    w = ChipWorker(config=RunConfig(platform="a2a3sim"))
    compiled = _fake_compiled()
    h = w.register(compiled)
    assert h.closed is False
    w.close()
    assert h.closed is True


def test_close_releases_all_cids(fake_simpler_worker):
    w = ChipWorker(config=RunConfig(platform="a2a3sim"))
    a = _fake_compiled()
    b = _fake_compiled()
    w.register(a)
    w.register(b)
    n0 = fake_simpler_worker.unregister.call_count
    w.close()
    # Two distinct cids registered → two unregister calls.
    assert fake_simpler_worker.unregister.call_count - n0 == 2


# ---------------------------------------------------------------------------
# Diagnostic property passthrough
# ---------------------------------------------------------------------------


def test_aicpu_dlopen_count_passthrough(fake_simpler_worker):
    w = ChipWorker(config=RunConfig(platform="a2a3sim"))
    fake_simpler_worker.aicpu_dlopen_count = 7
    assert w.aicpu_dlopen_count == 7
    w.close()


def test_host_dlopen_count_passthrough(fake_simpler_worker):
    w = ChipWorker(config=RunConfig(platform="a2a3sim"))
    fake_simpler_worker.host_dlopen_count = 3
    assert w.host_dlopen_count == 3
    w.close()


def test_hbg_forwards_the_user_bucket_without_reading_arguments(fake_simpler_worker, monkeypatch):
    """A reused registration forwards the exact bucket, even with a new scalar."""
    from pypto.runtime.runner import _build_call_config  # noqa: PLC0415

    # Exercise the real config builder without requiring Simpler in CPU-only CI.
    fake_task_interface = SimpleNamespace(CallConfig=SimpleNamespace)
    monkeypatch.setitem(sys.modules, "pypto.runtime.task_interface", fake_task_interface)

    compiled = _fake_compiled(platform="a5sim", runtime="host_build_graph")
    compiled._build_call_config.side_effect = lambda config, **kw: _build_call_config(
        config, runtime_config=compiled.runtime_config, **kw
    )
    # Opaque arguments have no tensor or scalar accessors for Calendar to inspect.
    compiled._build_orch_args.side_effect = lambda *args, **kw: (object(), args, False)
    with ChipWorker(config=RunConfig(platform="a5sim"), runtime="host_build_graph") as worker:
        handle = worker.register(compiled)
        worker.run(compiled, 1, 2, 3)
        handle(1, 2, 3, config=RunConfig(outer_calendar_hash=17))
        handle(2, 2, 3, config=RunConfig(outer_calendar_hash=17))
        worker.run(compiled, 2, 2, 3, config=RunConfig(outer_calendar_hash=2**64 - 1))
    keys = [call.args[2].outer_calendar_hash for call in fake_simpler_worker.run.call_args_list]
    assert keys == [0, 17, 17, 2**64 - 1]
    fake_simpler_worker.register.assert_called_once_with(compiled.chip_callable)


def test_hbg_host_tensor_branch_bypasses_plan_cache(fake_simpler_worker):
    """The chip can read different loop bounds from the same HOST tensor."""
    compiled = _fake_compiled(platform="a5sim", runtime="host_build_graph")
    compiled.runtime_config["host_tensor_indices"] = (0,)
    fake_simpler_worker.register.side_effect = None
    with ChipWorker(config=RunConfig(platform="a5sim"), runtime="host_build_graph") as worker:
        handle = worker.register(compiled)
        handle(1, 2, 3)
    fake_simpler_worker.register.assert_called_once_with(compiled.chip_callable, disable_pgo=True)


def test_hbg_registration_keeps_the_original_callable_alive(fake_simpler_worker):
    """A registration using a private copy must not leave its identity cache key dangling."""
    compiled = _fake_compiled(platform="a5sim", runtime="host_build_graph")
    compiled.runtime_config["host_tensor_indices"] = (0,)
    fake_simpler_worker.register = lambda target, *, disable_pgo: 77
    original = weakref.ref(compiled.chip_callable)
    with ChipWorker(config=RunConfig(platform="a5sim"), runtime="host_build_graph") as worker:
        worker.run(compiled, 1, 2, 3)
        del compiled.chip_callable
        gc.collect()
        assert original() is not None
    gc.collect()
    assert original() is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
