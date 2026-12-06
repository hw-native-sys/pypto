# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for :mod:`pypto.runtime.debug.replay`.

``_execute_compiled`` is mocked so these tests run without a device and
without the optional ``simpler`` runtime package.
"""

from __future__ import annotations

import importlib
import json
import warnings
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from pypto import ir
from pypto.backend import BackendType
from pypto.ir._artifact_metadata import ArtifactMetadata
from pypto.ir.param_info import ParamInfo
from pypto.pypto_core import DataType
from pypto.runtime import ExecutionMode, RunConfig, execute_compiled, runner

# ``pypto.runtime.debug.__init__`` re-exports ``replay`` (the function),
# which shadows the ``replay`` submodule on attribute lookup. Resolve the
# module via importlib so ``patch.object(replay_module, "...")`` works.
replay_module = importlib.import_module("pypto.runtime.debug.replay")
_load_named_inputs_from_golden = replay_module._load_named_inputs_from_golden
_main = replay_module._main
invalidate_binary_cache = replay_module.invalidate_binary_cache
replay = replay_module.replay


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


def _make_build_output(tmp_path: Path) -> Path:
    """Minimal build_output skeleton with just the marker file."""
    (tmp_path / "kernel_config.py").write_text("KERNELS = []\nORCHESTRATION = {}\n")
    return tmp_path


def _make_selected_layout_artifact(tmp_path: Path) -> None:
    _make_build_output(tmp_path)
    weight = ParamInfo("w", ir.ParamDirection.In, (16, 16), DataType.FP32, "ND")
    output = ParamInfo("dst", ir.ParamDirection.Out, (16, 16), DataType.FP32, "ND")
    packed = replace(weight, layout="NZ", shape=(1, 2, 1, 16, 8))
    ArtifactMetadata((weight, output), (packed, output), 0, "a2a3", BackendType.Ascend910).write(tmp_path)
    (tmp_path / "golden.py").write_text(
        "import torch\n"
        "__outputs__ = ['dst']\n"
        "def generate_inputs(params):\n"
        "    return [('w', torch.arange(256, dtype=torch.float32).reshape(16, 16)),\n"
        "            ('dst', torch.zeros(16, 16))]\n"
        "def compute_golden(tensors, params):\n"
        "    tensors['dst'].copy_(tensors['w'])\n"
    )


def _emulate_nz_weight(args: list[torch.Tensor]) -> None:
    weight, output = args
    logical = torch.arange(256, dtype=torch.float32).reshape(16, 16)
    expected = torch.cat([block.flatten() for block in logical.split(8, dim=1)]).reshape_as(logical)
    torch.testing.assert_close(weight, expected, rtol=0, atol=0)
    output.copy_(torch.cat([block.reshape(16, 8) for block in weight.flatten().split(128)], dim=1))


# ---------------------------------------------------------------------------
# invalidate_binary_cache
# ---------------------------------------------------------------------------


def test_invalidate_binary_cache_removes_bin_files(tmp_path: Path) -> None:
    bin_a = _touch(tmp_path / "cache" / "incore_aiv_foo.bin")
    bin_b = _touch(tmp_path / "cache" / "orch_main.bin")
    invalidate_binary_cache(tmp_path)
    assert not bin_a.exists()
    assert not bin_b.exists()


def test_invalidate_binary_cache_removes_sibling_so_and_o(tmp_path: Path) -> None:
    so_aiv = _touch(tmp_path / "kernels" / "aiv" / "foo.so")
    o_aic = _touch(tmp_path / "kernels" / "aic" / "bar.o")
    so_orch = _touch(tmp_path / "orchestration" / "main.so")
    cpp = _touch(tmp_path / "kernels" / "aiv" / "foo.cpp")  # must survive
    invalidate_binary_cache(tmp_path)
    assert not so_aiv.exists()
    assert not o_aic.exists()
    assert not so_orch.exists()
    assert cpp.exists(), "cpp source must not be deleted"


def test_invalidate_binary_cache_walks_next_levels(tmp_path: Path) -> None:
    """L3 builds keep per-rank binaries under next_levels/{rank}/ — invalidate them too."""
    bin_r0 = _touch(tmp_path / "next_levels" / "rank0" / "cache" / "incore_aiv_foo.bin")
    so_r0 = _touch(tmp_path / "next_levels" / "rank0" / "kernels" / "aiv" / "k.so")
    o_r1 = _touch(tmp_path / "next_levels" / "rank1" / "orchestration" / "m.o")
    cpp_r0 = _touch(tmp_path / "next_levels" / "rank0" / "kernels" / "aiv" / "k.cpp")  # survives
    invalidate_binary_cache(tmp_path)
    assert not bin_r0.exists()
    assert not so_r0.exists()
    assert not o_r1.exists()
    assert cpp_r0.exists(), "cpp source must not be deleted"


def test_invalidate_binary_cache_discards_context_stamps(tmp_path: Path) -> None:
    """Manual replay invalidation cannot leave partial rebuilds authorized."""
    root_stamp = _touch(tmp_path / "cache" / "binary_context.json")
    rank_stamp = _touch(tmp_path / "next_levels" / "rank0" / "cache" / "binary_context.json")

    invalidate_binary_cache(tmp_path)

    assert not root_stamp.exists()
    assert not rank_stamp.exists()


def test_invalidate_binary_cache_noop_on_empty_dir(tmp_path: Path) -> None:
    invalidate_binary_cache(tmp_path)  # must not raise


def test_invalidate_binary_cache_prints_status_when_files_removed(tmp_path: Path, capsys) -> None:
    _touch(tmp_path / "cache" / "foo.bin")
    _touch(tmp_path / "kernels" / "aiv" / "bar.so")
    invalidate_binary_cache(tmp_path)
    out = capsys.readouterr().out
    assert "[cpp->.so] invalidated 2 cached binary file(s)" in out


def test_invalidate_binary_cache_prints_status_when_nothing_to_do(tmp_path: Path, capsys) -> None:
    invalidate_binary_cache(tmp_path)
    out = capsys.readouterr().out
    assert "[cpp->.so] no cached binaries to invalidate" in out


# ---------------------------------------------------------------------------
# replay
# ---------------------------------------------------------------------------


def test_directory_calls_prepare_selected_weight_and_preserve_output(tmp_path: Path) -> None:
    _make_selected_layout_artifact(tmp_path)
    logical = torch.arange(256, dtype=torch.float32).reshape(16, 16)
    prepared = ir.CompiledProgram.from_dir(tmp_path).prepare_inputs({"w": logical})["w"]
    output = torch.zeros_like(logical)

    def execute(_directory, args, **_kwargs):
        assert args[1] is output
        _emulate_nz_weight(args)

    with patch.object(replay_module, "_execute_compiled", side_effect=execute):
        for weight in (logical, prepared):
            output.zero_()
            replay(tmp_path, weight, output, validate=True, recompile=False, rebuild_from_pto=False)
            torch.testing.assert_close(output, logical)

    output.zero_()
    config = RunConfig(platform="a2a3sim", ring_heap=1024 * 1024)
    with (
        patch.object(runner, "_execute_compiled", side_effect=execute) as runtime,
        pytest.warns(DeprecationWarning),
    ):
        execute_compiled(
            tmp_path, [logical, output], platform="a2a3", device_id=3, aicpu_thread_num=2, config=config
        )
    assert runtime.call_args.kwargs["platform"] == "a2a3"
    assert runtime.call_args.kwargs["device_id"] == 3
    assert runtime.call_args.kwargs["aicpu_thread_num"] == 2
    assert runtime.call_args.kwargs["config"] is config
    torch.testing.assert_close(output, logical)


def test_artifact_golden_and_dep_capture_prepare_selected_weight(tmp_path, monkeypatch, device_runner):
    from pypto.runtime import _dep_gen_capture, _execution_mode  # noqa: PLC0415
    from pypto.runtime.execute_artifact import execute_artifact_dir  # noqa: PLC0415

    _make_selected_layout_artifact(tmp_path)
    calls = []

    def execute(_chip, args, *_runtime_args, **kwargs):
        calls.append(kwargs["enable_dep_gen"])
        _emulate_nz_weight(args)

    def capture(spec, *_args):
        path = tmp_path / "dep_spec.json"
        path.write_text(json.dumps(spec))
        assert _dep_gen_capture.main([str(path)]) == 0

    monkeypatch.setattr(_execution_mode, "_gate", _execution_mode._ModeGate())
    monkeypatch.setattr(runner, "_collect_dfx_artifacts", lambda *_args: None)
    monkeypatch.setattr(runner, "_capture_deps_subprocess", capture)
    monkeypatch.setattr(device_runner, "_execute_on_device", execute)
    monkeypatch.setattr(
        device_runner, "_compile_and_assemble", lambda *_args: (object(), "tensormap_and_ringbuffer", {})
    )

    execute_artifact_dir(tmp_path, "a2a3", 0, dfx=runner.DfxOptions(enable_chip_swimlane=2))
    assert calls == [True, False]
    actual = torch.load(tmp_path / "data" / "actual" / "dst.pt", weights_only=True)
    torch.testing.assert_close(actual, torch.arange(256, dtype=torch.float32).reshape(16, 16))


def test_replay_routes_to_execute_compiled(tmp_path: Path) -> None:
    work_dir = _make_build_output(tmp_path)
    a = torch.zeros(2)
    b = torch.zeros(2)
    config = RunConfig(platform="a2a3sim", device_id=3, ring_heap=512 * 1024 * 1024)
    with patch.object(replay_module, "_execute_compiled") as ec:
        replay(work_dir, a, b, config=config)
    ec.assert_called_once()
    call_args = ec.call_args
    assert call_args.args[0] == work_dir
    assert call_args.args[1] == [a, b]
    assert call_args.kwargs["platform"] == "a2a3sim"
    assert call_args.kwargs["device_id"] == 3
    assert call_args.kwargs["config"] is config


def test_replay_forwards_dfx_flags(tmp_path: Path) -> None:
    work_dir = _make_build_output(tmp_path)
    config = RunConfig(
        platform="a2a3sim",
        enable_chip_swimlane=True,
        enable_pmu=2,
        enable_dump_args=True,
        enable_dep_gen=True,
        enable_scope_stats=True,
    )
    with patch.object(replay_module, "_execute_compiled") as ec:
        replay(work_dir, config=config)
    dfx = ec.call_args.kwargs["dfx"]
    assert dfx.enable_chip_swimlane == 4  # True normalizes to the full level
    assert dfx.enable_pmu == 2
    assert dfx.enable_dump_args is True
    assert dfx.enable_dep_gen is True
    assert dfx.enable_scope_stats is True


def test_replay_invalidates_by_default(tmp_path: Path) -> None:
    work_dir = _make_build_output(tmp_path)
    bin_file = _touch(work_dir / "cache" / "incore_aiv_foo.bin")
    so_file = _touch(work_dir / "kernels" / "aiv" / "foo.so")
    with patch.object(replay_module, "_execute_compiled"):
        replay(work_dir)
    assert not bin_file.exists()
    assert not so_file.exists()


def test_replay_skips_invalidation_when_recompile_false(tmp_path: Path) -> None:
    work_dir = _make_build_output(tmp_path)
    bin_file = _touch(work_dir / "cache" / "incore_aiv_foo.bin")
    so_file = _touch(work_dir / "kernels" / "aiv" / "foo.so")
    with patch.object(replay_module, "_execute_compiled"):
        replay(work_dir, recompile=False)
    assert bin_file.exists()
    assert so_file.exists()


def test_replay_calls_rebuild_before_invalidate(tmp_path: Path) -> None:
    """rebuild_from_pto must run *before* invalidate_binary_cache so the
    freshly-spliced cpp is the one that drives the subsequent cpp -> .so
    rebuild step."""
    work_dir = _make_build_output(tmp_path)
    call_order: list[str] = []

    def _record_rebuild(*_a, **_kw):
        call_order.append("rebuild")
        return []

    def _record_invalidate(*_a, **_kw):
        call_order.append("invalidate")

    with (
        patch.object(replay_module, "_execute_compiled"),
        patch.object(replay_module, "rebuild_kernel_cpp_from_pto", side_effect=_record_rebuild),
        patch.object(replay_module, "invalidate_binary_cache", side_effect=_record_invalidate),
    ):
        replay(work_dir)
    assert call_order == ["rebuild", "invalidate"]


def test_replay_skips_rebuild_from_pto_when_disabled(tmp_path: Path) -> None:
    work_dir = _make_build_output(tmp_path)
    with (
        patch.object(replay_module, "_execute_compiled"),
        patch.object(replay_module, "rebuild_kernel_cpp_from_pto") as rb,
    ):
        replay(work_dir, rebuild_from_pto=False)
    rb.assert_not_called()


def test_replay_prints_execute_banner(tmp_path: Path, capsys) -> None:
    work_dir = _make_build_output(tmp_path)
    with patch.object(replay_module, "_execute_compiled"):
        replay(work_dir, rebuild_from_pto=False, recompile=False)
    out = capsys.readouterr().out
    assert "[execute] running on device..." in out


def test_replay_missing_kernel_config_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"kernel_config\.py"):
        replay(tmp_path)


# ---------------------------------------------------------------------------
# L3 distributed builds route through DistributedCompiledProgram (#1689)
# ---------------------------------------------------------------------------


_L3_FROM_DIR = "pypto.ir.distributed_compiled_program.DistributedCompiledProgram.from_dir"


def _make_l3_build_output(tmp_path: Path) -> Path:
    """L3 skeleton: a HOST orchestrator and no top-level kernel_config.py."""
    (tmp_path / "orchestration").mkdir(parents=True, exist_ok=True)
    (tmp_path / "orchestration" / "host_orch.py").write_text("# host orch\n")
    return tmp_path


def test_replay_routes_l3_through_distributed_compiled_program(tmp_path: Path) -> None:
    work_dir = _make_l3_build_output(tmp_path)
    a, b = torch.zeros(2), torch.zeros(2)
    with (
        patch(_L3_FROM_DIR) as from_dir,
        patch.object(replay_module, "_execute_compiled") as ec,
    ):
        replay(work_dir, a, b, config=RunConfig(platform="a2a3sim"), rebuild_from_pto=False, recompile=False)
    from_dir.assert_called_once_with(
        work_dir, backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.SIM
    )
    ec.assert_not_called()  # single-chip path must not be taken for L3
    compiled = from_dir.return_value
    compiled.assert_called_once()
    assert compiled.call_args.args == (a, b)
    assert compiled.call_args.kwargs["config"].platform == "a2a3sim"


def test_replay_explains_how_to_bind_external_windows(tmp_path: Path) -> None:
    work_dir = _make_l3_build_output(tmp_path)
    with patch(_L3_FROM_DIR) as from_dir:
        compiled = from_dir.return_value
        compiled._get_metadata.return_value = ([SimpleNamespace(is_distributed=True)], [], [])
        with pytest.raises(ValueError, match=r"cannot bind external communication windows.*domain\.tensor"):
            replay(work_dir, config=RunConfig(platform="a2a3sim"), rebuild_from_pto=False, recompile=False)
        compiled.assert_not_called()


def test_replay_l3_runs_l3_aware_rebuild_and_invalidate(tmp_path: Path) -> None:
    """The L3 path still runs the (now L3-aware) rebuild + invalidate helpers."""
    work_dir = _make_l3_build_output(tmp_path)
    order: list[str] = []

    def _rebuild(*_a, **_k):
        order.append("rebuild")
        return []

    def _invalidate(*_a, **_k):
        order.append("invalidate")

    with (
        patch(_L3_FROM_DIR),
        patch.object(replay_module, "rebuild_kernel_cpp_from_pto", side_effect=_rebuild),
        patch.object(replay_module, "invalidate_binary_cache", side_effect=_invalidate),
    ):
        replay(work_dir, torch.zeros(1))
    assert order == ["rebuild", "invalidate"]


def test_replay_uses_default_run_config_when_none(tmp_path: Path) -> None:
    work_dir = _make_build_output(tmp_path)
    with patch.object(replay_module, "_execute_compiled") as ec:
        replay(work_dir)
    default_cfg = RunConfig()
    assert ec.call_args.kwargs["platform"] == default_cfg.platform
    assert ec.call_args.kwargs["device_id"] == default_cfg.device_id


# ---------------------------------------------------------------------------
# validate=True path
# ---------------------------------------------------------------------------


def _write_add_golden(work_dir: Path) -> None:
    """Write a minimal golden.py: outputs[0] = inputs[0] + inputs[1]."""
    (work_dir / "golden.py").write_text(
        "import torch\n"
        "__outputs__ = ['c']\n"
        "RTOL = 1e-5\n"
        "ATOL = 1e-5\n"
        "def generate_inputs(params):\n"
        "    return [('a', torch.zeros(4)), ('b', torch.zeros(4)), ('c', torch.zeros(4))]\n"
        "def compute_golden(tensors, params=None):\n"
        "    tensors['c'].copy_(tensors['a'] + tensors['b'])\n"
    )


def test_replay_validate_passes_when_outputs_match(tmp_path: Path) -> None:
    work_dir = _make_build_output(tmp_path)
    _write_add_golden(work_dir)
    a = torch.full((4,), 2.0)
    b = torch.full((4,), 3.0)
    c = torch.full((4,), 5.0)  # already correct: a+b

    with patch.object(replay_module, "_execute_compiled"):
        replay(work_dir, a, b, c, validate=True)  # must not raise


def test_replay_validate_fails_when_outputs_mismatch(tmp_path: Path) -> None:
    work_dir = _make_build_output(tmp_path)
    _write_add_golden(work_dir)
    a = torch.full((4,), 2.0)
    b = torch.full((4,), 3.0)
    c = torch.zeros(4)  # wrong: should be 5.0

    with patch.object(replay_module, "_execute_compiled"):
        with pytest.raises(AssertionError, match="does not match golden"):
            replay(work_dir, a, b, c, validate=True)


def test_replay_validate_missing_golden_raises(tmp_path: Path) -> None:
    work_dir = _make_build_output(tmp_path)
    with pytest.raises(FileNotFoundError, match=r"golden\.py"):
        replay(work_dir, torch.zeros(1), validate=True)


def test_replay_validate_tensor_count_mismatch_raises(tmp_path: Path) -> None:
    work_dir = _make_build_output(tmp_path)
    _write_add_golden(work_dir)
    with pytest.raises(ValueError, match="expected 3 tensors"):
        replay(work_dir, torch.zeros(4), torch.zeros(4), validate=True)


def test_replay_validate_false_does_not_open_golden(tmp_path: Path) -> None:
    work_dir = _make_build_output(tmp_path)
    # No golden.py exists; validate=False must not care.
    with patch.object(replay_module, "_execute_compiled"):
        replay(work_dir, torch.zeros(4), validate=False)


# ---------------------------------------------------------------------------
# _load_named_inputs_from_golden
# ---------------------------------------------------------------------------


def test_load_inputs_from_golden_returns_named_tuples_in_order(tmp_path: Path) -> None:
    (tmp_path / "golden.py").write_text(
        "import torch\n"
        "def generate_inputs(params):\n"
        "    return [\n"
        "        ('x', torch.zeros(2)),\n"
        "        ('y', torch.ones(3)),\n"
        "        ('z', torch.full((4,), 7.0)),\n"
        "    ]\n"
    )
    named = _load_named_inputs_from_golden(tmp_path)
    assert [n for n, _ in named] == ["x", "y", "z"]
    assert named[0][1].shape == (2,)
    assert named[1][1].shape == (3,)
    assert named[2][1].shape == (4,)
    assert named[2][1][0].item() == 7.0


def test_load_inputs_from_golden_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"golden\.py"):
        _load_named_inputs_from_golden(tmp_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_invokes_replay_with_dfx_flags(tmp_path: Path) -> None:
    work_dir = _make_build_output(tmp_path)
    captured: dict = {}

    def fake_replay(wd, *tensors, config, recompile, rebuild_from_pto, validate):
        captured["work_dir"] = wd
        captured["tensors"] = tensors
        captured["config"] = config
        captured["recompile"] = recompile
        captured["validate"] = validate

    with (
        patch.object(replay_module, "replay", side_effect=fake_replay),
        patch.object(replay_module, "_load_named_inputs_from_golden", return_value=[("a", torch.zeros(1))]),
    ):
        rc = _main([str(work_dir), "--pmu", "2", "--swimlane", "--scope-stats", "--device-id", "5"])
    assert rc == 0
    assert captured["work_dir"] == work_dir
    assert captured["recompile"] is True
    assert captured["validate"] is False
    cfg = captured["config"]
    assert cfg.enable_pmu == 2
    assert cfg.enable_chip_swimlane == 4  # bare --swimlane = full level
    assert cfg.enable_scope_stats is True
    assert cfg.device_id == 5


def test_cli_swimlane_accepts_explicit_level(tmp_path: Path) -> None:
    # Regression (issue #2385): --swimlane-level requests a specific level;
    # --swimlane stays valueless so it cannot eat the work_dir positional.
    work_dir = _make_build_output(tmp_path)
    captured: dict = {}

    def fake_replay(wd, *tensors, config=None, **kwargs):
        captured["config"] = config

    with (
        patch.object(replay_module, "replay", side_effect=fake_replay),
        patch.object(replay_module, "_load_named_inputs_from_golden", return_value=[("a", torch.zeros(1))]),
    ):
        rc = _main([str(work_dir), "--swimlane-level", "2", "--device-id", "5"])
    assert rc == 0
    assert captured["config"].enable_chip_swimlane == 2


def test_cli_no_recompile_flag(tmp_path: Path) -> None:
    work_dir = _make_build_output(tmp_path)
    captured: dict = {}

    def fake_replay(wd, *tensors, config, recompile, rebuild_from_pto, validate):
        captured["recompile"] = recompile

    with (
        patch.object(replay_module, "replay", side_effect=fake_replay),
        patch.object(replay_module, "_load_named_inputs_from_golden", return_value=[]),
    ):
        _main([str(work_dir), "--no-recompile"])
    assert captured["recompile"] is False


def test_cli_validate_flag(tmp_path: Path) -> None:
    work_dir = _make_build_output(tmp_path)
    captured: dict = {}

    def fake_replay(wd, *tensors, config, recompile, rebuild_from_pto, validate):
        captured["validate"] = validate

    with (
        patch.object(replay_module, "replay", side_effect=fake_replay),
        patch.object(replay_module, "_load_named_inputs_from_golden", return_value=[]),
    ):
        _main([str(work_dir), "--validate"])
    assert captured["validate"] is True


def test_cli_log_level_calls_configure_log(tmp_path: Path) -> None:
    work_dir = _make_build_output(tmp_path)
    captured: dict = {}

    def fake_configure_log(level, *, sync_pypto):
        captured["level"] = level
        captured["sync_pypto"] = sync_pypto

    with (
        patch.object(replay_module, "replay"),
        patch.object(replay_module, "_load_named_inputs_from_golden", return_value=[]),
        patch("pypto.runtime.log_config.configure_log", side_effect=fake_configure_log),
    ):
        _main([str(work_dir), "--log-level", "debug", "--log-sync-pypto"])
    assert captured["level"] == "debug"
    assert captured["sync_pypto"] is True


def test_cli_no_log_level_skips_configure_log(tmp_path: Path) -> None:
    work_dir = _make_build_output(tmp_path)
    called: dict = {"count": 0}

    def fake_configure_log(*a, **kw):
        called["count"] += 1

    with (
        patch.object(replay_module, "replay"),
        patch.object(replay_module, "_load_named_inputs_from_golden", return_value=[]),
        patch("pypto.runtime.log_config.configure_log", side_effect=fake_configure_log),
    ):
        _main([str(work_dir)])
    assert called["count"] == 0


# ---------------------------------------------------------------------------
# CLI: auto-runner kwargs (inline_inputs / user_compare / default_platform)
# ---------------------------------------------------------------------------


def test_cli_inline_inputs_fallback_when_golden_missing(tmp_path: Path) -> None:
    """When the auto-runner passes ``inline_inputs`` and ``golden.py`` is
    absent, ``_main`` must use the inline tensors and skip validation —
    instead of raising FileNotFoundError as the standalone path does."""
    work_dir = _make_build_output(tmp_path)
    inline_tensors = [torch.zeros(2), torch.ones(3)]
    captured: dict = {}

    def fake_replay(wd, *tensors, config, recompile, rebuild_from_pto, validate):
        captured["tensors"] = tensors
        captured["validate"] = validate

    with patch.object(replay_module, "replay", side_effect=fake_replay):
        rc = _main([str(work_dir)], inline_inputs=lambda: inline_tensors)
    assert rc == 0
    assert list(captured["tensors"]) == inline_tensors
    assert captured["validate"] is False


def test_cli_inline_inputs_default_validates_when_golden_exists(tmp_path: Path) -> None:
    """Auto-runner default is validate=on; when golden.py exists, use golden
    tensors and propagate validate=True to ``replay`` so ``compute_golden``
    actually runs."""
    work_dir = _make_build_output(tmp_path)
    _write_add_golden(work_dir)
    captured: dict = {}

    def fake_replay(wd, *tensors, config, recompile, rebuild_from_pto, validate):
        captured["validate"] = validate
        captured["tensor_count"] = len(tensors)

    with patch.object(replay_module, "replay", side_effect=fake_replay):
        _main([str(work_dir)], inline_inputs=lambda: [torch.zeros(99)])
    assert captured["validate"] is True
    assert captured["tensor_count"] == 3  # came from golden, not inline


def test_cli_no_validate_uses_inline_even_with_golden(tmp_path: Path) -> None:
    """``--no-validate`` from the auto-runner must short-circuit golden
    loading entirely and use the inline tensors. Otherwise a JIT user
    skipping validation would still pay the golden import cost."""
    work_dir = _make_build_output(tmp_path)
    _write_add_golden(work_dir)
    inline_marker = [torch.full((4,), 42.0)]
    captured: dict = {}

    def fake_replay(wd, *tensors, config, recompile, rebuild_from_pto, validate):
        captured["tensors"] = tensors
        captured["validate"] = validate

    with patch.object(replay_module, "replay", side_effect=fake_replay):
        _main([str(work_dir), "--no-validate"], inline_inputs=lambda: inline_marker)
    assert captured["validate"] is False
    assert captured["tensors"][0][0].item() == 42.0


def test_cli_user_compare_invoked_when_validation_skipped(tmp_path: Path) -> None:
    """``user_compare`` is the JIT comparison hook — it must run after
    replay when validation did NOT happen, with the same tensors that
    replay saw, so hand-written asserts can read in-place outputs."""
    work_dir = _make_build_output(tmp_path)
    inline_tensors = [torch.zeros(4), torch.ones(4)]
    seen: dict = {}

    def fake_compare(*tensors):
        seen["tensors"] = tensors

    with patch.object(replay_module, "replay"):
        _main([str(work_dir)], inline_inputs=lambda: inline_tensors, user_compare=fake_compare)
    assert seen["tensors"] == tuple(inline_tensors)


def test_cli_user_compare_not_invoked_when_validation_runs(tmp_path: Path) -> None:
    """Validation success and the user-compare hook are mutually exclusive
    — running both would make a hand-edited inline assertion fire against
    golden tensors and break the JIT user's mental model."""
    work_dir = _make_build_output(tmp_path)
    _write_add_golden(work_dir)
    seen: dict = {"called": False}

    def fake_compare(*tensors):
        seen["called"] = True

    with patch.object(replay_module, "replay"):
        _main(
            [str(work_dir)],
            inline_inputs=lambda: [torch.zeros(1)],
            user_compare=fake_compare,
        )
    assert seen["called"] is False


def test_cli_default_platform_kwarg_used_when_flag_omitted(tmp_path: Path) -> None:
    """The auto-runner bakes the compile-time platform into the
    ``default_platform`` kwarg so ``python debug/run.py`` (no flags) picks
    the right target. ``--platform`` on the CLI must still override."""
    work_dir = _make_build_output(tmp_path)
    captured: dict = {}

    def fake_replay(wd, *tensors, config, recompile, rebuild_from_pto, validate):
        captured["platform"] = config.platform

    with (
        patch.object(replay_module, "replay", side_effect=fake_replay),
        patch.object(replay_module, "_load_named_inputs_from_golden", return_value=[]),
    ):
        _main([str(work_dir)], default_platform="a5sim")
    assert captured["platform"] == "a5sim"


def test_cli_default_platform_overridden_by_explicit_flag(tmp_path: Path) -> None:
    work_dir = _make_build_output(tmp_path)
    captured: dict = {}

    def fake_replay(wd, *tensors, config, recompile, rebuild_from_pto, validate):
        captured["platform"] = config.platform

    with (
        patch.object(replay_module, "replay", side_effect=fake_replay),
        patch.object(replay_module, "_load_named_inputs_from_golden", return_value=[]),
    ):
        _main([str(work_dir), "--platform", "a2a3sim"], default_platform="a5sim")
    assert captured["platform"] == "a2a3sim"


def test_cli_standalone_missing_golden_still_raises(tmp_path: Path) -> None:
    """Back-compat: when ``inline_inputs`` is not provided (standalone CLI),
    a missing ``golden.py`` must still raise — otherwise the standalone
    invocation would silently run with no tensors."""
    work_dir = _make_build_output(tmp_path)
    with pytest.raises(FileNotFoundError, match=r"golden\.py"):
        _main([str(work_dir)])


@pytest.mark.parametrize("explicit_flag", [False, True])
@pytest.mark.parametrize(
    ("platform", "backend", "mode"),
    [
        ("a2a3", BackendType.Ascend910, ExecutionMode.ONBOARD),
        ("a2a3sim", BackendType.Ascend910, ExecutionMode.SIM),
        ("a5", BackendType.Ascend950, ExecutionMode.ONBOARD),
        ("a5sim", BackendType.Ascend950, ExecutionMode.SIM),
    ],
)
def test_cli_platform_remains_supported_with_warnings_as_errors(
    tmp_path, platform, backend, mode, explicit_flag
):
    """CLI flags and generated runner defaults must not use deprecated Python inputs."""
    work_dir = _make_build_output(tmp_path)
    argv = [str(work_dir)]
    if explicit_flag:
        argv.extend(["--platform", platform])
    with (
        warnings.catch_warnings(),
        patch.object(replay_module, "replay") as dispatch,
        patch.object(replay_module, "_load_named_inputs_from_golden", return_value=[]),
    ):
        warnings.simplefilter("error", DeprecationWarning)
        assert _main(argv, default_platform="a5sim" if explicit_flag else platform) == 0
    dispatch.assert_called_once()
    config = dispatch.call_args.kwargs["config"]
    assert config.backend_type == backend
    assert config.execution_mode is mode
    assert config.platform == platform


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
