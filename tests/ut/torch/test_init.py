# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Public initialization preflight and optional-dependency isolation."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from pypto.runtime import _execution_mode
from pypto.runtime.kernel import session
from pypto.runtime.kernel.context import KernelState
from pypto.torch import init, interop, launch


@pytest.fixture
def framework(kernel_env, monkeypatch):
    fake = SimpleNamespace(__version__="2.6.0.post2", device=0, capture=False)
    fake._C = SimpleNamespace(_npu_shutdown_synchronize=lambda: None, _npu_shutdown=lambda: None)
    fake.npu = SimpleNamespace(
        current_device=lambda: fake.device,
        current_stream=lambda device: SimpleNamespace(stream_id=12),
    )
    monkeypatch.setattr(interop, "_load_torch_npu", lambda: fake)

    class RuntimeEnv:
        def validate(self):
            if fake.env_error is not None:
                raise fake.env_error

    class CallConfig:
        def validate(self):
            if fake.config_error is not None:
                raise fake.config_error

    fake.config_error = None
    fake.env_error = None
    monkeypatch.setattr(
        session, "require_runtime", lambda: SimpleNamespace(CallConfig=CallConfig, RuntimeEnv=RuntimeEnv)
    )
    monkeypatch.setattr(
        launch,
        "_load_native",
        lambda: SimpleNamespace(
            check_call=lambda stream, device: fake.capture,
            borrow_context=lambda device: 123,
        ),
    )
    return fake


@pytest.mark.parametrize(
    "platform,runtime",
    [("a2a3", "tensormap_and_ringbuffer"), ("a2a3", "host_build_graph"), ("a5", "host_build_graph")],
)
def test_public_init_is_idempotent_and_binds_current_device(kernel_env, framework, platform, runtime):
    framework.device = 3
    with pytest.warns(DeprecationWarning, match="aicpu_thread_num") as notices:
        init(platform=platform, runtime=runtime, ring_heap=4096, aicpu_thread_num=4)
    assert len(notices) == 1 and notices[0].filename == __file__
    init(device=3, platform=platform, runtime=runtime, ring_heap=(4096,) * 4)
    assert len(kernel_env.calls.inits) == 1
    assert kernel_env.state.require_config().device_id == 3
    assert kernel_env.calls.inits[0].platform == platform
    assert kernel_env.calls.inits[0].runtime == runtime
    with pytest.raises(ValueError, match="configuration conflict"):
        init(platform=platform, runtime=runtime, ring_heap=8192)
    kernel_env.state.close()


@pytest.mark.parametrize(
    "options,error",
    [
        ({"device": "0"}, TypeError),
        ({"device": True}, TypeError),
        ({"device": -1}, ValueError),
        ({"device": 1}, ValueError),
        ({"platform": "a2a3sim"}, ValueError),
        ({"platform": "a5", "runtime": "tensormap_and_ringbuffer"}, ValueError),
        ({"platform": "a5sim", "runtime": "host_build_graph"}, ValueError),
        ({"runtime": "missing"}, ValueError),
        ({"aicpu_thread_num": 1}, ValueError),
        ({"calendar_pgo_mode": True}, TypeError),
        ({"calendar_pgo_mode": "other"}, ValueError),
        ({"enable_dep_gen": 1}, TypeError),
        ({"enable_dump_args": -1}, ValueError),
        ({"enable_dump_args": 4}, ValueError),
        ({"enable_dump_args": "unknown"}, ValueError),
        ({"enable_dump_args": 1.5}, TypeError),
        ({"enable_pmu": True}, TypeError),
        ({"enable_pmu": 0.5}, TypeError),
        ({"enable_pmu": -1}, ValueError),
        ({"enable_scope_stats": 1}, TypeError),
        ({"ring_heap": (1, 2)}, ValueError),
        ({"workspace_budget_bytes": True}, ValueError),
        ({"workspace_budget_bytes": 1023}, ValueError),
    ],
)
def test_invalid_config_does_not_claim_mode(kernel_env, framework, options, error):
    with pytest.raises(error):
        init(**options)
    assert not kernel_env.calls.workers and _execution_mode._gate.mode is None
    init()
    kernel_env.state.close()


@pytest.mark.parametrize(
    "options",
    [
        {"enable_chip_swimlane": True},
        {"enable_dump_args": "hybrid"},
        {"enable_pmu": 2},
        {"enable_dep_gen": True},
        {"enable_scope_stats": True},
    ],
)
def test_each_family_requires_output_dir(kernel_env, framework, options):
    with pytest.raises(ValueError, match="DFX requires output_dir"):
        init(**options)
    assert not kernel_env.calls.workers


def test_calendar_pgo_configuration_identity(kernel_env, framework):
    init(platform="a5", runtime="host_build_graph", calendar_pgo_mode="disabled")
    init(platform="a5", runtime="host_build_graph", calendar_pgo_mode=2)
    assert len(kernel_env.calls.inits) == 1
    config = kernel_env.state.require_config()
    assert session.make_call_config(config, session.require_runtime().CallConfig).calendar_pgo_mode == 2
    with pytest.raises(ValueError, match="configuration conflict"):
        init(platform="a5", runtime="host_build_graph")
    kernel_env.state.close()


@pytest.mark.parametrize("value,level", [(True, 1), ("hybrid", 2), (3, 3)])
def test_dfx_configuration_identity(kernel_env, framework, tmp_path, value, level):
    init(enable_dump_args=value, enable_pmu=2, enable_scope_stats=True, output_dir=tmp_path)
    init(enable_dump_args=level, enable_pmu=2, enable_scope_stats=True, output_dir=tmp_path)
    config = kernel_env.state.require_config()
    assert config.enable_dump_args == level and config.enable_pmu == 2 and config.enable_scope_stats
    assert len(kernel_env.calls.inits) == 1
    with pytest.raises(ValueError, match="configuration conflict"):
        init(
            enable_dump_args=(2 if level == 3 else 3),
            enable_pmu=2,
            enable_scope_stats=True,
            output_dir=tmp_path,
        )
    kernel_env.state.close()


@pytest.mark.parametrize(
    "failure", ["capture", "framework", "runtime", "context", "shutdown", "call_config", "runtime_env"]
)
def test_preflight_failure_is_retryable(kernel_env, framework, monkeypatch, failure):
    with monkeypatch.context() as patch:
        if failure == "capture":
            patch.setattr(framework, "capture", True)
        elif failure == "framework":
            patch.setattr(framework, "__version__", "0.0.0")
        elif failure == "call_config":
            patch.setattr(framework, "config_error", ValueError("invalid native DFX configuration"))
        elif failure == "runtime_env":
            patch.setattr(framework, "env_error", ValueError("invalid native ring sizing"))
        elif failure == "shutdown":
            patch.delattr(framework._C, "_npu_shutdown")
        elif failure == "runtime":

            def fail_runtime():
                raise NotImplementedError("missing borrowed init")

            patch.setattr(session, "require_runtime", fail_runtime)
        else:

            def fail_context(device):
                raise RuntimeError("torn-down context")

            patch.setattr(
                launch,
                "_load_native",
                lambda: SimpleNamespace(
                    check_call=lambda *args: False,
                    borrow_context=fail_context,
                ),
            )
        with pytest.raises((RuntimeError, NotImplementedError, ValueError)):
            init()
    assert kernel_env.state.state is KernelState.UNINITIALIZED
    assert _execution_mode._gate.mode is None
    init()
    kernel_env.state.close()


def test_concurrent_public_initialization(kernel_env, framework):
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: init(), range(16)))
    assert len(kernel_env.calls.workers) == len(kernel_env.calls.inits) == 1
    kernel_env.state.close()


def test_program_claim_and_closed_state_reject_init(kernel_env, framework):
    _execution_mode.claim_program_mode()
    with pytest.raises(RuntimeError, match="already claimed program"):
        init()
    assert not kernel_env.calls.workers
    kernel_env.state.close()
    with pytest.raises(RuntimeError, match="closing or closed"):
        init()


def test_new_modules_import_without_optional_runtime(run_without_optional_runtime):
    result = run_without_optional_runtime("""
import pypto.torch
from pypto.runtime.kernel import context, pending, session
from pypto.torch import execution, launch, shutdown
assert pypto.torch.__all__ == ['init']
config = session.KernelConfig('a2a3', 'host_build_graph', 0, enable_dump_args='full', output_dir='.')
assert config.enable_dump_args == 3
assert context.get_process_kernel_state().state is context.KernelState.UNINITIALIZED
""")
    assert result.returncode == 0, result.stderr


def test_native_loader_reports_missing_and_incomplete_adapter(monkeypatch):
    def missing(name):
        raise ModuleNotFoundError(name=name)

    monkeypatch.setattr(launch.importlib, "import_module", missing)
    with pytest.raises(RuntimeError, match="PYPTO_BUILD_TORCH_NPU"):
        launch._load_native()
    monkeypatch.setattr(launch.importlib, "import_module", lambda name: SimpleNamespace())
    with pytest.raises(NotImplementedError, match="check_call"):
        launch._load_native()
    stale = SimpleNamespace(
        check_call=bool,
        borrow_context=int,
        bind_context=int,
        framework_alive=bool,
        retain_until_exit=list,
        StorageLease=object,
    )
    monkeypatch.setattr(launch.importlib, "import_module", lambda name: stale)
    with pytest.raises(NotImplementedError, match=r"StorageLease\.native_owner"):
        launch._load_native()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
