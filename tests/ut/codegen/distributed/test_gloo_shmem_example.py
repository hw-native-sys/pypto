# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compile the real Path B kernels without creating a device context."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pypto.language as pl
import pytest
import torch
from pypto import DataType
from pypto._artifact_contract import ArtifactExecutionMode
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.ir._compile_contract import analyze_contract
from pypto.ir.compiled_artifact import CompiledArtifact

from examples.distributed import gloo_shmem_utils
from examples.distributed.gloo_shmem_utils import compile_eager_kernel, load_eager_kernel
from examples.models.deepseek_v4_flash import runner as deepseek_runner
from examples.models.qwen3_tp import runner as qwen_runner


@pytest.fixture(scope="module")
def example():
    path = Path(__file__).resolve().parents[4] / "examples/distributed/08_gloo_shmem_collectives.py"
    spec = importlib.util.spec_from_file_location("gloo_shmem_collectives", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(path.parent))
        spec.loader.exec_module(module)
        yield module
    sys.modules.pop(spec.name, None)


@pytest.fixture(scope="module")
def require_ptoas() -> None:
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is required to assemble the SHMEM kernels")


@pytest.mark.ptoas_compile
@pytest.mark.usefixtures("require_ptoas")
@pytest.mark.parametrize(
    "name,tensors,data_indices",
    [
        ("tstore_chip", 2, (1,)),
        ("tput_chip", 3, (1, 2)),
        ("publish_chip", 2, (1,)),
        ("consume_chip", 2, (0,)),
        ("allreduce_chip", 2, (0,)),
        ("local_compute_chip", 2, ()),
    ],
)
def test_eager_compile_preserves_storage_and_explicit_contexts(
    example, tmp_path, monkeypatch, name, tensors, data_indices
):
    monkeypatch.setattr(CompiledArtifact, "load", lambda self: None)
    meta = torch.empty((1, example.SIZE), dtype=torch.float16)
    artifact = compile_eager_kernel(getattr(example, name), *([meta] * tensors), output_dir=str(tmp_path))
    artifact.execution_capabilities.require(ArtifactExecutionMode.KERNEL)
    with pytest.raises(ValueError):
        artifact.execution_capabilities.require(ArtifactExecutionMode.PROGRAM)
    metadata = artifact.metadata
    assert metadata is not None
    restored = load_eager_kernel(tmp_path)
    assert restored.metadata == metadata
    contexts = len(data_indices)
    assert metadata.comm_context_bindings == tuple(enumerate(data_indices, start=tensors))
    params = metadata.parameters
    assert len(params) == tensors + contexts
    assert all(p.shape == (1, example.SIZE) for p in params[:tensors])
    assert all(p.shape is None and p.dtype == DataType.UINT64 for p in params[tensors:])
    config = (tmp_path / "kernel_config.py").read_text()
    orchestration = config.split("ORCHESTRATION = {", 1)[1].split("}", 1)[0]
    # KERNEL lowering adds the context slots once; C++ codegen must not add them again.
    assert orchestration.count("_D.SCALAR") == contexts
    assert list(tmp_path.rglob("*.pto"))


def test_ordinary_kernel_contract_explains_missing_communication_context(example):
    jit = example.tput_chip
    spec, _ = jit._resolve_specialization((), {}, allow_signature_mode=True)
    program, _ = jit._compile_to_program_with_rename_map(
        spec.tensor_meta, spec.scalar_dtypes, spec.constexpr_values, spec.per_func_dyn, pl
    )
    with pytest.raises(ValueError, match="require explicit communication contexts"):
        analyze_contract(program, ArtifactExecutionMode.KERNEL)


@pytest.mark.ptoas_compile
@pytest.mark.usefixtures("require_ptoas")
def test_qwen_runner_rejects_legacy_artifact_before_assembly(example, monkeypatch, tmp_path):
    # Put an incompatible entry after a valid one. The Runner must validate
    # the entire selected bundle before loading even the first callable.
    with monkeypatch.context() as patch:
        patch.setattr(CompiledArtifact, "load", lambda self: None)
        meta = torch.empty((1, example.SIZE), dtype=torch.float16)
        fresh = compile_eager_kernel(
            example.local_compute_chip, meta, meta, output_dir=str(tmp_path / "fresh")
        )
    assert fresh.metadata is not None
    legacy = fresh.metadata.record()
    del legacy["comm_context_bindings"]
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    (legacy_dir / "compiled_meta.json").write_text(json.dumps(legacy))
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "world_size": qwen_runner.k.TP_WORLD,
                "source_sha256": hashlib.sha256(Path(qwen_runner.k.__file__).read_bytes()).hexdigest(),
                "entries": ["fresh", "legacy"],
            }
        )
    )

    def forbidden(*args, **kwargs):
        pytest.fail("A legacy artifact must be rejected before callable or device initialization")

    monkeypatch.setattr(CompiledArtifact, "load", forbidden)
    monkeypatch.setattr(qwen_runner.pypto.torch, "init", forbidden)
    monkeypatch.setattr(qwen_runner, "acquire_gloo_shmem_window", forbidden)
    monkeypatch.setattr(qwen_runner.dist, "barrier", forbidden)
    with pytest.raises(ValueError, match="legacy requires explicit communication-context metadata"):
        qwen_runner.Runner(tmp_path, tmp_path, rank=0, local_rank=0, capture=False)


@pytest.mark.parametrize("capture", [False, True])
def test_qwen_runner_clears_signal_before_rank_rendezvous(monkeypatch, tmp_path, capture):
    events = []
    device = "npu:0"
    signal = SimpleNamespace(device=device, zero_=lambda: events.append("zero"))

    def synchronize(target):
        assert target == device
        events.append("sync")

    def shmem_view(slot, shape, dtype):
        return signal if slot == "signal" else object()

    def barrier(group=None):
        assert group is None
        assert events == ["zero", "sync"]
        events.append("barrier")

    artifact = SimpleNamespace(runtime_name="host_build_graph")
    session = SimpleNamespace(require_config=lambda: None, ensure_callable=lambda *_: None)
    monkeypatch.setattr(qwen_runner, "get_process_kernel_state", lambda: session)
    monkeypatch.setattr(qwen_runner, "load_eager_kernel", lambda *_: artifact)
    monkeypatch.setattr(qwen_runner.pypto.torch, "init", lambda **_: None)
    monkeypatch.setattr(
        qwen_runner.torch,
        "npu",
        SimpleNamespace(synchronize=synchronize, Stream=lambda **_: None),
        raising=False,
    )
    monkeypatch.setattr(
        qwen_runner, "acquire_gloo_shmem_window", lambda **_: SimpleNamespace(as_torch_tensor=shmem_view)
    )
    monkeypatch.setattr(qwen_runner.dist, "barrier", barrier)
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "world_size": qwen_runner.k.TP_WORLD,
                "source_sha256": hashlib.sha256(Path(qwen_runner.k.__file__).read_bytes()).hexdigest(),
                "entries": ["local"],
            }
        )
    )
    qwen_runner.Runner(tmp_path, tmp_path, rank=0, local_rank=0, capture=capture)
    assert events == ["zero", "sync", "barrier"]


def test_qwen_prepare_updates_inputs_without_advancing_position():
    runner = qwen_runner.Runner.__new__(qwen_runner.Runner)
    runner.position = 0
    runner.ids = torch.zeros(qwen_runner.k.TOK, dtype=torch.int32)
    runner.attention = {
        mode: (torch.empty(0), torch.empty(0), torch.empty(qwen_runner.k.TOK, width))
        for mode, width in ((True, qwen_runner.k.TOK), (False, qwen_runner.k.MAX_CACHE))
    }
    runner.npu = SimpleNamespace(synchronize=lambda: None)
    address = runner.ids.data_ptr()
    assert runner.prepare_step([11, 12, 13]) == (3, True)
    assert runner.position == 0
    assert runner.ids[:4].tolist() == [11, 12, 13, 0]
    assert runner.attention[True][2][2, :4].tolist() == [0, 0, 0, -1e9]
    assert runner.prepare_step([21, 22, 23]) == (3, True)
    assert runner.ids.data_ptr() == address
    assert runner.ids[:3].tolist() == [21, 22, 23]
    runner.position = 3
    assert runner.prepare_step([31]) == (1, False)
    assert runner.position == 3
    assert runner.attention[False][2][0, :5].tolist() == [0, 0, 0, 0, -1e9]


@pytest.mark.parametrize("capture", [False, True])
def test_qwen_finish_retains_captured_resources_until_graph_destruction(capture, monkeypatch):
    events = []
    runner = qwen_runner.Runner.__new__(qwen_runner.Runner)
    runner.capture = capture
    runner.position = 5
    runner.logits = torch.arange(12).reshape(3, 4)
    runner.npu = SimpleNamespace(synchronize=lambda: events.append("sync"))
    monkeypatch.setattr(runner, "state", SimpleNamespace(drain=lambda: events.append("drain")), raising=False)
    torch.testing.assert_close(runner.finish_step(1), runner.logits[0])
    assert runner.position == 6
    assert events == (["sync"] if capture else ["sync", "drain"])


@pytest.mark.parametrize("runner_class", [qwen_runner.Runner, deepseek_runner.Runner])
def test_runner_close_retires_failed_submissions_before_reporting_error(runner_class):
    events = []
    error = RuntimeError("preparation refused")

    def drain():
        events.append("drain")
        raise error

    def close():
        events.append("close")
        raise error

    runner = runner_class.__new__(runner_class)
    runner.npu = SimpleNamespace(synchronize=lambda: events.append("sync"))
    runner.graphs = {"decode": SimpleNamespace(reset=lambda: events.append("reset"))}
    runner.state = SimpleNamespace(drain=drain, close=close)
    with pytest.raises(RuntimeError) as raised:
        runner.close()
    assert raised.value is error
    assert "close" in events
    assert events[0] == "sync"
    if runner_class is qwen_runner.Runner:
        assert events.index("reset") < events.index("close")


@pytest.mark.parametrize(
    "requested,prefill,decode,phase",
    [
        ("hbg", "tensormap_and_ringbuffer", "tensormap_and_ringbuffer", "prefill"),
        ("tmr", "host_build_graph", "host_build_graph", "prefill"),
        ("hbg", "host_build_graph", "tensormap_and_ringbuffer", "decode"),
    ],
)
def test_deepseek_rejects_mismatched_artifacts_before_device_setup(
    monkeypatch, tmp_path, requested, prefill, decode, phase
):
    names = {f"kernel-{requested}-prefill-head": prefill, f"kernel-{requested}-decode": decode}
    monkeypatch.setattr(
        deepseek_runner, "load_eager_kernel", lambda path: SimpleNamespace(runtime_name=names[path.name])
    )
    with pytest.raises(ValueError, match=rf"{phase} artifact uses .* for requested runtime '{requested}'"):
        deepseek_runner.Runner(
            tmp_path, tmp_path, tmp_path, 0, 0, runtime=requested, capture=False, gloo_group=Mock()
        )


@pytest.mark.parametrize("runner_class", [deepseek_runner.Runner, qwen_runner.Runner])
def test_runner_close_retries_fence_before_destroying_graphs(runner_class):
    runner = runner_class.__new__(runner_class)
    runner.graphs = {}
    events = Mock()
    runner.npu, runner.state = events.npu, events.state
    error = RuntimeError("asynchronous error")
    runner.npu.synchronize.side_effect = [error, None]
    with pytest.raises(RuntimeError) as raised:
        runner.close(events.reset_graphs)
    assert raised.value is error
    assert [call[0] for call in events.mock_calls] == [
        "npu.synchronize",
        "npu.synchronize",
        "reset_graphs",
        "state.close",
    ]


@pytest.mark.parametrize("failure", ["fence", "reset"])
@pytest.mark.parametrize("runner_class", [deepseek_runner.Runner, qwen_runner.Runner])
def test_runner_close_retains_owners_when_teardown_is_unsafe(monkeypatch, failure, runner_class):
    runner = runner_class.__new__(runner_class)
    runner.graphs = {}
    runner.npu, runner.state = Mock(), Mock()
    reset, native = Mock(), Mock()
    monkeypatch.setattr(gloo_shmem_utils, "_load_native", lambda: native)
    error = RuntimeError(failure)
    if failure == "fence":
        runner.npu.synchronize.side_effect = [RuntimeError("first fence failed"), error]
    else:
        reset.side_effect = error
    with pytest.raises(RuntimeError) as raised:
        runner.close(reset)
    assert raised.value is error
    assert reset.call_count == (0 if failure == "fence" else 1)
    ((retained_runner, retained_reset),) = native.retain_until_exit.call_args.args
    assert retained_runner is runner and callable(retained_reset)
    runner.state.retain_shutdown_failure.assert_called_once_with(error)
    runner.state.close.assert_not_called()


def test_deepseek_nonfinite_owner_releases_peer_without_advancing(monkeypatch):
    sent = []

    def broadcast(token, src, group):
        assert src == 0
        if sent:
            token.copy_(sent[0])
        else:
            sent.append(token.clone())

    monkeypatch.setattr(deepseek_runner.dist, "broadcast", broadcast)
    for rank in (0, 1):
        runner = deepseek_runner.Runner.__new__(deepseek_runner.Runner)
        runner.rank, runner.position, runner.gloo_group = rank, 0, Mock(spec=torch.distributed.ProcessGroup)
        runner.stream = Mock()
        runner.buffers = {"prefill": {"logits": torch.tensor([[float("nan")]])}}
        with pytest.raises(RuntimeError, match="nonfinite logits"):
            runner.finish_step(1)
        assert runner.position == 0
    assert sent[0].item() == -1


@pytest.mark.parametrize("failed_here", [True, False])
def test_capture_reports_peer_failure_before_replay(monkeypatch, failed_here):
    group = Mock(spec=torch.distributed.ProcessGroup)
    local = RuntimeError("injected capture failure")
    monkeypatch.setattr(gloo_shmem_utils.dist, "get_world_size", lambda pg: 2)

    def exchange(errors, message, *, group):
        assert message == (str(local) if failed_here else None)
        errors[:] = [None, str(local)]

    monkeypatch.setattr(gloo_shmem_utils.dist, "all_gather_object", exchange)
    with pytest.raises(RuntimeError, match="injected capture failure") as error:
        with gloo_shmem_utils.collective_graph_capture(group):
            if failed_here:
                raise local
    if failed_here:
        assert error.value is local
    else:
        assert "rank 1" in str(error.value)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
