# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for ``DistributedCompiledProgram.__call__`` argument acceptance.

These tests compile a small L3 program (no device needed, ``skip_ptoas=True``)
and mock ``_execute_distributed`` so the calling convention can be exercised
without a Worker. Resident tensors require a prepared Worker because their
owner Buffer/provenance cannot belong to a temporary one-shot Worker.
"""

import importlib
import json
import warnings
from unittest.mock import patch

import pypto.language as pl
import pytest
import torch
from pypto import DataType, ir
from pypto._artifact_contract import ArtifactExecutionMode, ExecutionCapabilities
from pypto.backend import BackendType
from pypto.backend.pto_backend import PartialCodegenError
from pypto.ir._distributed_input_layout import _artifact_marker, _make_layout
from pypto.ir.distributed_compiled_program import (
    _DISTRIBUTED_META_FILENAME,
    DistributedCompiledProgram,
    DistributedConfig,
)
from pypto.ir.param_info import ParamInfo
from pypto.pypto_core.ir import ParamDirection
from pypto.runtime import DeviceTensor, ExecutionMode, StackedDeviceTensor


@pl.program
class _L3AddProgram:
    """L3: HOST orch → CHIP worker (a + b → f)."""

    @pl.function(type=pl.FunctionType.InCore)
    def tile_add(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        b: pl.Tensor[[128, 128], pl.FP32],
        f: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        tile_a = pl.load(a, [0, 0], [128, 128])
        tile_b = pl.load(b, [0, 0], [128, 128])
        tile_f = pl.add(tile_a, tile_b)
        return pl.store(tile_f, [0, 0], f)

    @pl.function(type=pl.FunctionType.Orchestration)
    def chip_orch(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        b: pl.Tensor[[128, 128], pl.FP32],
        f: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        return self.tile_add(a, b, f)

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host_orch(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        b: pl.Tensor[[128, 128], pl.FP32],
        f: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        return self.chip_orch(a, b, f)


@pytest.fixture
def compiled(tmp_path) -> DistributedCompiledProgram:
    prog = ir.compile(
        _L3AddProgram,
        output_dir=str(tmp_path),
        platform="a2a3sim",
        skip_ptoas=True,
        dump_passes=False,
    )
    assert isinstance(prog, DistributedCompiledProgram)
    return prog


def test_one_shot_rejects_device_tensor_with_prepare_guidance(compiled):
    a = torch.zeros(128, 128, dtype=torch.float32)
    weight = DeviceTensor(0xABCD0000, (128, 128), torch.float32)  # worker-resident
    out = torch.zeros(128, 128, dtype=torch.float32)

    with patch("pypto.runtime.distributed_runner._execute_distributed") as mock_exec:
        with pytest.raises(TypeError, match=r"compiled\.prepare.*worker\.alloc_tensor"):
            compiled(a, weight, out)
    mock_exec.assert_not_called()


def test_call_rejects_non_tensor(compiled):
    """One-shot arguments must be host tensors."""
    a = torch.zeros(128, 128, dtype=torch.float32)
    out = torch.zeros(128, 128, dtype=torch.float32)

    with patch("pypto.runtime.distributed_runner._execute_distributed"):
        with pytest.raises(TypeError, match=r"host torch\.Tensor"):
            compiled(a, "not a tensor", out)  # type: ignore[arg-type]


def test_call_validates_device_tensor_shape(compiled):
    """Ownership guidance precedes shape validation on the one-shot path."""
    a = torch.zeros(128, 128, dtype=torch.float32)
    bad = DeviceTensor(0xABCD0000, (64, 64), torch.float32)  # wrong shape
    out = torch.zeros(128, 128, dtype=torch.float32)

    with patch("pypto.runtime.distributed_runner._execute_distributed"):
        with pytest.raises(TypeError, match=r"compiled\.prepare"):
            compiled(a, bad, out)


def _stacked(full_shape):
    """Build a StackedDeviceTensor of ``full_shape`` (B shards resident per rank)."""
    b = full_shape[0]
    tail = tuple(full_shape[1:])
    shards = [DeviceTensor(0x10000 + i * 0x1000, tail, torch.float32) for i in range(b)]
    return StackedDeviceTensor(shards, full_shape, tuple(range(b)))


def test_one_shot_rejects_stacked_device_tensor_with_prepare_guidance(compiled):
    a = torch.zeros(128, 128, dtype=torch.float32)
    stacked = _stacked((128, 128))  # per-card resident shards for the [128,128] param
    out = torch.zeros(128, 128, dtype=torch.float32)

    with patch("pypto.runtime.distributed_runner._execute_distributed") as mock_exec:
        with pytest.raises(TypeError, match=r"worker\.alloc_stacked_tensor"):
            compiled(a, stacked, out)
    mock_exec.assert_not_called()


def test_call_validates_stacked_device_tensor_shape(compiled):
    """A StackedDeviceTensor whose full_shape mismatches the param is rejected."""
    a = torch.zeros(128, 128, dtype=torch.float32)
    bad = _stacked((64, 64))  # wrong full_shape for the [128,128] param
    out = torch.zeros(128, 128, dtype=torch.float32)

    with patch("pypto.runtime.distributed_runner._execute_distributed"):
        with pytest.raises(TypeError, match=r"compiled\.prepare"):
            compiled(a, bad, out)


# ---------------------------------------------------------------------------
# from_dir / distributed_meta.json (replay an already-compiled L3 build, #1689)
# ---------------------------------------------------------------------------


def test_compile_persists_distributed_meta(compiled, tmp_path):
    """ir.compile() of an L3 program writes a distributed_meta.json sidecar."""
    meta_path = tmp_path / _DISTRIBUTED_META_FILENAME
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text())
    assert meta["schema"] == 3

    # Param metadata mirrors the HOST orchestrator (post-SSA names that match
    # the generated host_orch.py): a, b are In; f is Out; all 128x128 fp32.
    directions = [p["direction"] for p in meta["params"]]
    dtypes = {p["dtype"] for p in meta["params"]}
    shapes = [p["shape"] for p in meta["params"]]
    assert directions == ["In", "In", "Out"]
    assert dtypes == {"fp32"}
    assert shapes == [[128, 128], [128, 128], [128, 128]]
    assert meta["num_return_types"] == 1
    assert meta["platform"] == "a2a3sim"
    assert meta["backend_type"] == "Ascend910"
    assert meta["distributed_config"]["runtime"] == "tensormap_and_ringbuffer"
    assert meta["distributed_config"]["aicpu_thread_num"] == 0


def test_from_dir_preserves_backend_metadata(compiled, tmp_path):
    """Reload the backend identity without rewriting L3 artifact metadata."""
    meta_path = tmp_path / _DISTRIBUTED_META_FILENAME
    persisted = meta_path.read_bytes()

    reloaded = DistributedCompiledProgram.from_dir(tmp_path)

    assert reloaded.backend_type is BackendType.Ascend910
    assert reloaded.backend_type.name == "Ascend910"
    assert reloaded.platform == "a2a3sim"
    assert meta_path.read_bytes() == persisted


def test_from_dir_round_trips_param_metadata(compiled, tmp_path):
    """from_dir reconstructs the same param metadata as the live compile."""
    reloaded = DistributedCompiledProgram.from_dir(tmp_path)

    def _key(prog):
        infos, _, _ = prog._get_metadata()
        return [(p.name, p.direction, p.shape, str(p.dtype)) for p in infos]

    assert _key(reloaded) == _key(compiled)
    assert reloaded.program is None  # reconstructed from disk, no live IR
    assert reloaded.platform == "a2a3sim"


def test_from_dir_dispatches_via_runner(compiled, tmp_path):
    """A reconstructed program is callable and reaches _execute_distributed."""
    reloaded = DistributedCompiledProgram.from_dir(tmp_path)
    a = torch.zeros(128, 128, dtype=torch.float32)
    b = torch.zeros(128, 128, dtype=torch.float32)
    f = torch.zeros(128, 128, dtype=torch.float32)
    with patch("pypto.runtime.distributed_runner._execute_distributed") as mock_exec:
        reloaded(a, b, f)
    mock_exec.assert_called_once()
    # arg 0 is the compiled program; arg 1 the coerced args in param order.
    assert mock_exec.call_args.args[0] is reloaded
    assert list(mock_exec.call_args.args[1]) == [a, b, f]


def test_from_dir_does_not_clobber_debug_runner(compiled, tmp_path):
    """Reloading must preserve a hand-edited debug/run.py (the replay workflow)."""
    run_py = tmp_path / "debug" / "run.py"
    if not run_py.exists():
        pytest.skip("debug/run.py not emitted for this program")
    sentinel = "# hand-edited by the user — must survive from_dir\n"
    run_py.write_text(sentinel)
    DistributedCompiledProgram.from_dir(tmp_path)
    assert run_py.read_text() == sentinel


def test_from_dir_missing_meta_raises(tmp_path):
    """A directory without distributed_meta.json raises with a recompile hint."""
    with pytest.raises(FileNotFoundError, match=r"distributed_meta\.json"):
        DistributedCompiledProgram.from_dir(tmp_path)


def test_from_dir_incompatible_schema_raises(compiled, tmp_path):
    """A distributed_meta.json written under a different schema version is rejected."""
    meta_path = tmp_path / _DISTRIBUTED_META_FILENAME
    meta = json.loads(meta_path.read_text())
    meta["schema"] = 999  # simulate an incompatible future format
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="schema"):
        DistributedCompiledProgram.from_dir(tmp_path)


def test_from_dir_rejects_non_member_backend_type(compiled, tmp_path):
    """A 'backend_type' naming a class attribute is not a backend.

    ``getattr(BackendType, "mro")`` resolves to a bound method, so a lax lookup
    would accept it and only fail much later inside backend dispatch.
    """
    meta_path = tmp_path / _DISTRIBUTED_META_FILENAME
    meta = json.loads(meta_path.read_text())
    for bogus in ("mro", "AscendNope", 7):
        meta_path.write_text(json.dumps({**meta, "backend_type": bogus}))
        with pytest.raises(ValueError, match=r"backend_type") as excinfo:
            DistributedCompiledProgram.from_dir(tmp_path)
        assert "ir.compile()" in str(excinfo.value), f"{bogus!r}: message lacks a recompile hint"

    # An explicit override does not excuse the payload: the sidecar is loaded as
    # a whole, and every other field (the params!) is still being trusted.
    with pytest.raises(ValueError, match=r"backend_type"):
        DistributedCompiledProgram.from_dir(tmp_path, backend_type=BackendType.Ascend950)


def test_malformed_meta_raises_value_error(compiled, tmp_path):
    """Every malformed payload surfaces as ValueError naming the file, not a raw KeyError.

    Same contract as the L2 ``compiled_meta.json`` (both sidecars share
    ``_load_meta``): a build directory is user-supplied input, so a hand-edited
    or truncated sidecar must fail like bad input rather than leaking whichever
    ``JSONDecodeError`` / ``KeyError`` / ``TypeError`` the offending field
    happened to raise.
    """
    meta_path = tmp_path / _DISTRIBUTED_META_FILENAME
    good = json.loads(meta_path.read_text())
    serialised = json.dumps(good)

    def _param(**overrides):
        """Serialise ``good`` with its first param entry field-patched."""
        return json.dumps({**good, "params": [{**good["params"][0], **overrides}]})

    def _dist_config(value):
        return json.dumps({**good, "distributed_config": value})

    broken = {
        "not JSON": "{ this is not json",
        # A non-atomic writer used to be able to leave exactly this behind.
        "truncated mid-write": serialised[: len(serialised) // 2],
        "top-level list": json.dumps([good]),
        "params not a list": json.dumps({**good, "params": "abc"}),
        "param entry not an object": json.dumps({**good, "params": ["abc"]}),
        "param missing a key": json.dumps({**good, "params": [{"name": "a"}]}),
        # ``getattr(ParamDirection, "mro")`` resolves to a bound method.
        "direction names an attribute": _param(direction="mro"),
        "shape holds a bool": _param(shape=[128, True]),
        "bad dtype": _param(dtype="fp99"),
        "negative return count": json.dumps({**good, "num_return_types": -1}),
        "backend names an attribute": json.dumps({**good, "backend_type": "mro"}),
        "non-string platform": json.dumps({**good, "platform": 7}),
        "distributed_config not an object": _dist_config("abc"),
        "distributed_config unknown key": _dist_config({"device_id": 0}),
        "device_ids not a list": _dist_config({"device_ids": "0"}),
        "device_ids holds a bool": _dist_config({"device_ids": [True]}),
        "non-int aicpu_thread_num": _dist_config({"aicpu_thread_num": "two"}),
        "non-string runtime": _dist_config({"runtime": 7}),
        # Correctly typed but violating the constraints DistributedConfig
        # documents — the reload is held to the same bar as a live config.
        "empty device_ids": _dist_config({"device_ids": []}),
        "duplicate device_ids": _dist_config({"device_ids": [0, 0]}),
        "negative device id": _dist_config({"device_ids": [-1]}),
        "negative num_sub_workers": _dist_config({"num_sub_workers": -1}),
        "aicpu_thread_num below the floor": _dist_config({"aicpu_thread_num": 1}),
    }
    for label, payload in broken.items():
        meta_path.write_text(payload)
        with pytest.raises(ValueError, match=_DISTRIBUTED_META_FILENAME) as excinfo:
            DistributedCompiledProgram.from_dir(tmp_path)
        assert "ir.compile()" in str(excinfo.value), f"{label}: message lacks a recompile hint"


def test_distributed_config_rejects_values_it_documents_as_invalid():
    """The constraints in the class docstring are enforced at construction.

    Validated on the dataclass rather than at either call site so a reloaded
    ``distributed_meta.json`` cannot express a config the live API rejects.
    """
    with pytest.raises(ValueError, match="device_ids must not be empty"):
        DistributedConfig(device_ids=[])  # nothing to run on
    with pytest.raises(ValueError, match="device_ids must be distinct"):
        DistributedConfig(device_ids=[0, 0])  # two ranks would drive one card
    with pytest.raises(ValueError, match="device_ids must be non-negative"):
        DistributedConfig(device_ids=[1, -1])
    with pytest.raises(ValueError, match="num_sub_workers must be non-negative"):
        DistributedConfig(num_sub_workers=-1)
    # 0 means "architecture default"; 1 is below the runtime's floor.
    with pytest.raises(ValueError, match="aicpu_thread_num"):
        DistributedConfig(aicpu_thread_num=1)

    # The documented defaults and the shapes the suite actually uses stay valid.
    DistributedConfig()
    DistributedConfig(device_ids=[0, 1], num_sub_workers=1, aicpu_thread_num=4)
    DistributedConfig(aicpu_thread_num=0)


def test_unextractable_recompile_drops_stale_meta(tmp_path):
    """Recompiling into a reused dir must not leave the previous program's ABI behind.

    ``ir.compile`` never clears ``output_dir``, so a sidecar the new compile
    declines to write would otherwise survive and drive the new artifacts with
    the old parameter ABI — a mismatch ``from_dir`` cannot detect.
    """
    span = ir.Span.unknown()
    tensor_type = ir.TensorType([128, 128], DataType.FP32)
    body = ir.SeqStmts([], span)
    orch = ir.Function(
        "orch",
        [
            (ir.Var("a", tensor_type, span), ParamDirection.In),
            (ir.Var("b", tensor_type, span), ParamDirection.In),
            (ir.Var("c", tensor_type, span), ParamDirection.Out),
        ],
        [],
        body,
        span,
        ir.FunctionType.Orchestration,
    )
    DistributedCompiledProgram(ir.Program([orch], "WithSignature", span), str(tmp_path))
    assert (tmp_path / _DISTRIBUTED_META_FILENAME).exists()  # sanity: written by the first compile

    # No Orchestration and several InCore functions — no resolvable signature,
    # so this compile writes nothing and must remove what the previous one left.
    unextractable = ir.Program(
        [
            ir.Function("k1", [], [], body, span, ir.FunctionType.InCore),
            ir.Function("k2", [], [], body, span, ir.FunctionType.InCore),
        ],
        "NoSignature",
        span,
    )
    DistributedCompiledProgram(unextractable, str(tmp_path))

    assert not (tmp_path / _DISTRIBUTED_META_FILENAME).exists()
    with pytest.raises(FileNotFoundError, match=r"distributed_meta\.json"):
        DistributedCompiledProgram.from_dir(tmp_path)


def test_no_temp_files_left_behind(compiled, tmp_path):
    """The atomic write leaves no ``.tmp`` residue next to the sidecar."""
    assert (tmp_path / _DISTRIBUTED_META_FILENAME).exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_from_dir_overrides_platform_and_config(compiled, tmp_path):
    """Explicit platform / distributed_config override the persisted defaults."""
    dc = DistributedConfig(device_ids=[0, 1], aicpu_thread_num=3)
    reloaded = DistributedCompiledProgram.from_dir(tmp_path, platform="a2a3", distributed_config=dc)
    dc.device_ids.append(2)
    assert reloaded.platform == "a2a3"
    assert reloaded._distributed_config.device_ids == [0, 1]
    assert reloaded._distributed_config.aicpu_thread_num == 3


def test_compile_copies_distributed_config_device_ids(tmp_path):
    dc = DistributedConfig(device_ids=[0, 1])
    compiled = ir.compile(
        _L3AddProgram,
        output_dir=str(tmp_path),
        execution_mode=ExecutionMode.SIM,
        skip_ptoas=True,
        dump_passes=False,
        distributed_config=dc,
    )
    dc.device_ids.append(2)
    assert isinstance(compiled, DistributedCompiledProgram)
    assert compiled._distributed_config.device_ids == [0, 1]


def test_from_dir_validates_persisted_config_before_override(compiled, tmp_path):
    meta_path = tmp_path / _DISTRIBUTED_META_FILENAME
    meta = json.loads(meta_path.read_text())
    meta["distributed_config"]["device_ids"] = []
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match=r"distributed_meta\.json.*device_ids"):
        DistributedCompiledProgram.from_dir(tmp_path, distributed_config=DistributedConfig())


def test_from_dir_rejects_invalid_config_override(compiled, tmp_path):
    with pytest.raises(TypeError, match="distributed_config must be a DistributedConfig"):
        DistributedCompiledProgram.from_dir(tmp_path, distributed_config={})  # pyright: ignore[reportArgumentType]

    dc = DistributedConfig(device_ids=[0, 1])
    dc.device_ids.clear()
    with pytest.raises(ValueError, match="device_ids must not be empty"):
        DistributedCompiledProgram.from_dir(tmp_path, distributed_config=dc)


def test_from_dir_output_indices_match_out_params(compiled, tmp_path):
    """output_indices are rederived from persisted directions (f is the lone Out)."""
    reloaded = DistributedCompiledProgram.from_dir(tmp_path)
    param_infos, output_indices, _ = reloaded._get_metadata()
    assert output_indices == [2]
    assert param_infos[2].direction == ParamDirection.Out


def test_distributed_types_are_reexported_from_pypto_ir():
    """``pypto.ir`` is the supported spelling; the defining module stays importable.

    ``pypto.runtime`` imports the defining module directly to avoid an import
    cycle, so the re-export must be an alias of the same objects rather than a
    second definition — otherwise an ``isinstance`` check would depend on which
    spelling the caller used.
    """
    assert ir.DistributedCompiledProgram is DistributedCompiledProgram
    assert ir.DistributedConfig is DistributedConfig
    assert "DistributedCompiledProgram" in ir.__all__
    assert "DistributedConfig" in ir.__all__


def test_distributed_capabilities_round_trip_without_workers(compiled, tmp_path):
    with patch("pypto.runtime.distributed_runner._execute_distributed") as execute:
        restored = DistributedCompiledProgram.from_dir(tmp_path)
        assert restored.execution_capabilities == compiled.execution_capabilities == ExecutionCapabilities()
        with pytest.raises(ValueError, match="requires 'kernel'"):
            restored.execution_capabilities.require(ArtifactExecutionMode.KERNEL)
    execute.assert_not_called()


@pytest.mark.parametrize("legacy", [True, False])
def test_distributed_reload_rejects_legacy_or_kernel_metadata(compiled, tmp_path, legacy):
    path = tmp_path / _DISTRIBUTED_META_FILENAME
    meta = json.loads(path.read_text())
    if legacy:
        meta["schema"] = 2
        del meta["supported_execution_modes"]
    else:
        meta["supported_execution_modes"] = ["kernel"]
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="recompile"):
        DistributedCompiledProgram.from_dir(tmp_path)


@pytest.mark.filterwarnings("error::DeprecationWarning")
@pytest.mark.parametrize(
    ("persisted_backend", "target_backend", "target_name"),
    [
        (BackendType.Ascend910, BackendType.Ascend950, "a5"),
        (BackendType.Ascend950, BackendType.Ascend910, "a2a3"),
    ],
)
@pytest.mark.parametrize("persisted_mode", [None, ExecutionMode.SIM, ExecutionMode.ONBOARD])
@pytest.mark.parametrize("override_mode", [None, ExecutionMode.SIM, ExecutionMode.ONBOARD])
def test_reload_backend_override_keeps_target_consistent(
    tmp_path, persisted_backend, target_backend, target_name, persisted_mode, override_mode
):
    DistributedCompiledProgram(
        _L3AddProgram,
        str(tmp_path),
        backend_type=persisted_backend,
        execution_mode=persisted_mode or ExecutionMode.SIM,
    )
    meta_path = tmp_path / _DISTRIBUTED_META_FILENAME
    if persisted_mode is None:
        payload = json.loads(meta_path.read_text())
        del payload["platform"]
        meta_path.write_text(json.dumps(payload))
    metadata = meta_path.read_bytes()

    restored = DistributedCompiledProgram.from_dir(
        tmp_path, backend_type=target_backend, execution_mode=override_mode
    )
    expected_mode = override_mode or persisted_mode or ExecutionMode.SIM
    assert restored.backend_type == target_backend
    assert restored.execution_mode is expected_mode
    assert restored.platform == target_name + ("sim" if expected_mode is ExecutionMode.SIM else "")
    assert meta_path.read_bytes() == metadata


def test_from_dir_overrides_execution_mode(compiled, tmp_path):
    restored = DistributedCompiledProgram.from_dir(tmp_path, execution_mode=ExecutionMode.ONBOARD)
    assert restored.backend_type == compiled.backend_type
    assert restored.execution_mode is ExecutionMode.ONBOARD
    assert restored.platform == "a2a3"


def test_reload_platform_warns_but_explicit_mode_and_metadata_are_silent(compiled, tmp_path):
    metadata = (tmp_path / _DISTRIBUTED_META_FILENAME).read_bytes()
    with pytest.warns(DeprecationWarning, match=r"DistributedCompiledProgram.from_dir\(platform=") as caught:
        legacy = DistributedCompiledProgram.from_dir(tmp_path, platform="a2a3")
    assert len(caught) == 1
    assert caught[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        explicit = DistributedCompiledProgram.from_dir(tmp_path, execution_mode=ExecutionMode.ONBOARD)
        persisted = DistributedCompiledProgram.from_dir(tmp_path)
        assert explicit.platform == legacy.platform == "a2a3"
        assert persisted.execution_mode is ExecutionMode.SIM
    assert (tmp_path / _DISTRIBUTED_META_FILENAME).read_bytes() == metadata


def _packing_artifact(tmp_path, logical_shape, dtype, target, *, external_window=False):
    world_size = 1 if len(logical_shape) == 2 else logical_shape[0]
    weight = ParamInfo("weight_0", ParamDirection.In, logical_shape, dtype, "ND")
    scales = ParamInfo("scales", ParamDirection.In, (world_size, 1), DataType.FP32, "ND")
    fixed = ParamInfo(
        "fixed_nz", ParamDirection.In, logical_shape, dtype, "ND", is_distributed=external_window
    )
    params = [weight, scales, fixed]
    layouts = {0: _make_layout(0, "weight", weight, target)}
    host = tmp_path / "orchestration" / "host_orch.py"
    host.parent.mkdir(parents=True)
    host.write_bytes(_artifact_marker(params, layouts, world_size) + b"# generated HOST entry\n")
    compiled = DistributedCompiledProgram(
        None,
        str(tmp_path),
        distributed_config=DistributedConfig(device_ids=list(range(world_size))),
        _param_infos=params,
        _output_indices=[],
        _return_types=[],
        _input_layouts=layouts,
        _input_layout_world_size=world_size,
    )
    compiled._persist_metadata()
    return compiled


def test_reload_legacy_layout_schema_four(tmp_path):
    compiled = _packing_artifact(tmp_path, (2, 32, 96), DataType.BF16, "NZ")
    path = tmp_path / _DISTRIBUTED_META_FILENAME
    meta = json.loads(path.read_text())
    meta["schema"] = 4
    path.write_text(json.dumps(meta))
    assert DistributedCompiledProgram.from_dir(tmp_path).input_layouts == compiled.input_layouts


def test_window_and_selected_weight_reload_together(tmp_path):
    compiled = _packing_artifact(tmp_path, (2, 32, 96), DataType.BF16, "NZ", external_window=True)
    path = tmp_path / _DISTRIBUTED_META_FILENAME
    meta = json.loads(path.read_text())
    assert meta["schema"] == 5
    restored = DistributedCompiledProgram.from_dir(tmp_path)
    assert restored.input_layouts == compiled.input_layouts
    assert restored._get_metadata()[0][-1].is_distributed
    del meta["entry_digest"]
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="External window parameter metadata"):
        DistributedCompiledProgram.from_dir(tmp_path)


def _blocked_offset_oracle(logical):
    """Place every individual cell using the hardware row/column block offsets."""
    matrix_rows, matrix_cols = logical.shape[-2:]
    matrix_area = matrix_rows * matrix_cols
    c0 = 32 // logical.element_size()
    row_blocks = matrix_rows // 16
    indices = []
    for m in range(logical.numel() // matrix_area):
        for r in range(matrix_rows):
            for c in range(matrix_cols):
                offset = ((c // c0) * row_blocks + r // 16) * 16 * c0 + (r % 16) * c0 + c % c0
                indices.append(m * matrix_area + offset)
    packed = torch.empty(logical.numel(), dtype=logical.dtype)
    packed[torch.tensor(indices)] = logical.flatten()
    return packed.reshape(logical.shape)


@pytest.mark.parametrize("shape", [(32, 96), (2, 32, 96), (2, 3, 32, 96)])
@pytest.mark.parametrize("torch_dtype,dtype", [(torch.bfloat16, DataType.BF16), (torch.int8, DataType.INT8)])
def test_distributed_input_storage_oracle_and_roundtrip(tmp_path, shape, torch_dtype, dtype):
    compiled = _packing_artifact(tmp_path, shape, dtype, "NZ")
    reloaded = DistributedCompiledProgram.from_dir(tmp_path)
    assert compiled.input_layouts == reloaded.input_layouts
    world_size = len(reloaded._distributed_config.device_ids)
    layers = shape[1] if len(shape) == 4 else 1
    dtype_bytes = torch.empty((), dtype=torch_dtype).element_size()
    assert reloaded.input_layouts[0].physical_shape == (
        world_size * layers,
        96 * dtype_bytes // 32,
        2,
        16,
        32 // dtype_bytes,
    )

    rows = torch.arange(32)[:, None]
    cols = torch.arange(96)[None, :]
    matrices = [
        (rows * 13 + cols * 7 + 19 * rank + 41 * layer).remainder(127).to(torch_dtype)
        for rank in range(world_size)
        for layer in range(layers)
    ]
    logical = torch.stack(matrices).reshape(shape)
    expected = _blocked_offset_oracle(logical)
    scale = torch.randn(world_size, 1)
    fixed = expected.clone()
    with patch("pypto.runtime.distributed_runner._execute_distributed") as execute:
        compiled(logical, scale, fixed)
        args = execute.call_args.args[1]
        assert torch.equal(args[0], expected)
        assert args[1] is scale and args[2] is fixed

        prepared = reloaded.prepare_input(0, expected, source_layout="NZ")
        expected.zero_()
        reloaded(prepared, scale, fixed)
        first = execute.call_args.args[1][0]
        reloaded(prepared, scale, fixed)
        assert first is execute.call_args.args[1][0]
        assert torch.equal(first, fixed)

        nd = _packing_artifact(tmp_path / "nd", shape, dtype, "ND")
        nd(first, scale, fixed)  # Bare tensors have the ND caller contract.
        assert torch.equal(execute.call_args.args[1][0], first)
        nd(nd.prepare_input(0, first, source_layout="NZ"), scale, fixed)
        assert torch.equal(execute.call_args.args[1][0], logical)
        with pytest.raises(ValueError, match="does not match"):
            nd(prepared, scale, fixed)


def test_distributed_input_nd_snapshot_and_validation(tmp_path):
    shape = (2, 32, 96)
    compiled = _packing_artifact(tmp_path, shape, DataType.INT8, "ND")
    logical = torch.ones(shape, dtype=torch.int8)
    prepared = compiled.prepare_input(0, logical)
    logical.zero_()
    assert torch.count_nonzero(prepared._tensor) == logical.numel()
    assert not logical.is_shared()
    with pytest.raises(ValueError, match="logical shape"):
        compiled.prepare_input(0, logical[:, :, :-1])
    with pytest.raises(ValueError, match="dtype int8"):
        compiled.prepare_input(0, logical.to(torch.bfloat16))
    with pytest.raises(ValueError, match="contiguous"):
        compiled.prepare_input(
            0, logical.transpose(-2, -1).contiguous().transpose(-2, -1), source_layout="NZ"
        )
    with pytest.raises(ValueError, match="source layout"):
        compiled.prepare_input(0, logical, source_layout="DN")
    with pytest.raises(ValueError, match="no selectable"):
        compiled.prepare_input(1, logical)


@pytest.mark.parametrize("corruption", ["missing", "empty", "physical", "layout", "dtype", "index", "legacy"])
def test_distributed_input_manifest_rejects_stale_metadata(tmp_path, corruption):
    _packing_artifact(tmp_path, (2, 32, 96), DataType.BF16, "NZ")
    meta_path = tmp_path / _DISTRIBUTED_META_FILENAME
    meta = json.loads(meta_path.read_text())
    if corruption == "missing":
        del meta["input_layouts"]
    elif corruption == "empty":
        meta["input_layouts"] = []
    elif corruption == "legacy":
        del meta["input_layouts"]
        meta["schema"] = 3
    else:
        weight = meta["input_layouts"][0]
        if corruption == "physical":
            weight["physical_shape"][1] += 1
        elif corruption == "layout":
            weight["layout"] = "ND"
            weight["physical_shape"] = weight["logical_shape"]
        elif corruption == "dtype":
            weight["dtype"] = "int8"
        else:
            weight["index"] = len(meta["params"])
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match=r"Invalid distributed_meta.json"):
        DistributedCompiledProgram.from_dir(tmp_path)


def test_failed_codegen_cannot_reload_previous_packing_artifact(tmp_path, monkeypatch, ascend_backend):
    compiled = _packing_artifact(tmp_path, (2, 32, 96), DataType.BF16, "NZ")
    partial = {"orchestration/host_orch.py": "# no layout marker\n", "partial.pto": "partial kernel"}

    def fail(*args, **kwargs):
        raise PartialCodegenError("codegen failed", partial)

    compile_module = importlib.import_module("pypto.ir.compile")
    monkeypatch.setattr(compile_module, "generate", fail)
    with pytest.raises(PartialCodegenError, match="codegen failed"):
        ir.compile(_L3AddProgram, output_dir=str(tmp_path), skip_ptoas=True)
    assert (tmp_path / "partial.pto").read_text() == "partial kernel"
    with pytest.raises(FileNotFoundError, match="distributed_meta.json"):
        DistributedCompiledProgram.from_dir(tmp_path)
    with pytest.raises(ValueError, match="does not match the generated HOST"):
        compiled._validate_artifact_layouts(compiled._get_metadata()[0], world_size=2)


def test_reload_selected_input_requires_compiled_rank_count(tmp_path):
    compiled = _packing_artifact(tmp_path, (2, 32, 96), DataType.BF16, "NZ")
    remapped = DistributedConfig(device_ids=[8, 4])
    reloaded = DistributedCompiledProgram.from_dir(tmp_path, distributed_config=remapped)
    assert reloaded.input_layouts == compiled.input_layouts
    assert reloaded._distributed_config.device_ids == [8, 4]

    bigger = DistributedConfig(device_ids=[0, 1, 2])
    with pytest.raises(ValueError, match="compiled rank count 2, got 3 device IDs"):
        DistributedCompiledProgram.from_dir(tmp_path, distributed_config=bigger)

    meta_path = tmp_path / _DISTRIBUTED_META_FILENAME
    meta = json.loads(meta_path.read_text())
    meta["distributed_config"]["device_ids"] = bigger.device_ids
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match=r"rank extent \(2\) to match the configured device count \(3\)"):
        DistributedCompiledProgram.from_dir(tmp_path, distributed_config=bigger)


def test_reload_rank_two_input_requires_one_device(tmp_path):
    compiled = _packing_artifact(tmp_path, (32, 96), DataType.BF16, "NZ")
    remapped = DistributedConfig(device_ids=[8])
    reloaded = DistributedCompiledProgram.from_dir(tmp_path, distributed_config=remapped)
    assert reloaded.input_layouts == compiled.input_layouts
    assert reloaded._distributed_config.device_ids == [8]

    bigger = DistributedConfig(device_ids=[8, 9])
    with pytest.raises(ValueError, match="compiled rank count 1, got 2 device IDs"):
        DistributedCompiledProgram.from_dir(tmp_path, distributed_config=bigger)

    meta_path = tmp_path / _DISTRIBUTED_META_FILENAME
    meta = json.loads(meta_path.read_text())
    meta["distributed_config"]["device_ids"] = bigger.device_ids
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="requires exactly one device, got 2"):
        DistributedCompiledProgram.from_dir(tmp_path)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
