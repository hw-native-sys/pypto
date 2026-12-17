# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU tests for the prepared rank capture and ordinary submission boundary."""

import importlib.util
import sys
import textwrap
import weakref
from enum import Enum
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
from pypto import DataType
from pypto.ir import ParamDirection
from pypto.ir.param_info import ParamInfo
from pypto.runtime import DistributedWorker
from pypto.runtime.device_tensor import DeviceTensor
from pypto.runtime.distributed_runner import _submit_chip
from pypto.runtime.prepared_decode import PreparedDecode, load, static_rank_host_entry


def _param(shape: tuple[int, ...] | None) -> ParamInfo:
    return ParamInfo("x", ParamDirection.In, shape, DataType.FP32)


class _Snapshot:
    """Mutable builder with an immutable snapshot for the CPU runner fixture."""

    def __init__(self, value):
        self.value = value

    def snapshot_for_replay(self):
        return _Snapshot(self.value)


class _Worker:
    def __init__(self):
        self.live_domains = {}
        self.domain_uses = []
        self.dispatches = []

    def submit(self, request):
        request(self, None, None)
        return "submitted"

    def get_or_allocate_domain(self, *, name, **kwargs):
        self.domain_uses.append((name, kwargs))
        return self.live_domains.setdefault(name, object())

    def submit_next_level(self, callable_id, args, config, *, worker):
        self.dispatches.append((worker, callable_id, args.value, config.output_prefix))


def test_replay_with_native_simpler_argument_snapshot():
    task_interface = pytest.importorskip("simpler.task_interface")
    args_type = task_interface.TaskArgs
    if not hasattr(args_type, "snapshot_for_replay"):
        pytest.skip("the installed Simpler does not provide replay snapshots")
    values = []
    orch = SimpleNamespace(
        submit_next_level=lambda _callable, args, _config, **_kw: values.append(args.scalar(0))
    )
    tensor = torch.zeros(1).share_memory_()
    config = SimpleNamespace(output_prefix="")
    builds = []

    def entry(orch, _args, config, **_bindings):
        builds.append(1)
        args = args_type()
        args.add_scalar(42)
        _submit_chip(orch, "chip", args, config, 0)
        args.clear()

    generated = static_rank_host_entry(entry)
    prepared = PreparedDecode(entry)
    for _ in range(2):
        generated(
            orch,
            None,
            config,
            tensors={"x": tensor},
            callables={"chip": "chip"},
            _keep=[],
            world_size=1,
            replay_plan=prepared,
        )
    assert builds == [1]
    assert values == [42, 42]


def test_native_remote_sidecar_reports_unsupported_snapshot():
    task_interface = pytest.importorskip("simpler.task_interface")
    required = ("TaskArgs", "RemoteTensorRef", "DataType", "TensorArgType")
    if any(not hasattr(task_interface, name) for name in required):
        pytest.skip("the installed Simpler does not provide remote descriptor fixtures")
    if not hasattr(task_interface.TaskArgs, "snapshot_for_replay"):
        pytest.skip("the installed Simpler does not provide replay snapshots")

    remote = task_interface.RemoteTensorRef.host_inline(
        bytes(4), shape=(1,), dtype=task_interface.DataType.FLOAT32
    )
    submitted = []
    orch = SimpleNamespace(
        submit_next_level=lambda _callable, args, _config, **_kw: submitted.append(args.tensor_count())
    )
    config = SimpleNamespace(output_prefix="")
    tensor = torch.zeros(1).share_memory_()

    def entry(orch, _args, config, **_bindings):
        args = task_interface.TaskArgs()
        args.add_tensor(remote, task_interface.TensorArgType.INPUT)
        _submit_chip(orch, "chip", args, config, 0)

    prepared = PreparedDecode(entry)
    generated = static_rank_host_entry(entry)
    with pytest.warns(RuntimeWarning, match="Simpler declined a descriptor snapshot"):
        generated(
            orch,
            None,
            config,
            tensors={"x": tensor},
            callables={"chip": "chip"},
            _keep=[],
            world_size=1,
            replay_plan=prepared,
        )
    assert submitted == [1]
    assert not prepared._entries


def test_loader_requires_tensor_inputs_and_snapshot_capability(monkeypatch, tmp_path):
    infos = [_param((2,))]
    _stub_task_args(monkeypatch, _Snapshot)
    entry = _host_entry(tmp_path)
    assert load(infos, entry) is not None
    assert load([_param(None)], entry) is None
    _stub_task_args(monkeypatch, object)
    assert load(infos, entry) is None


def _stub_task_args(monkeypatch, args_type):
    module = ModuleType("simpler.task_interface")
    module.__dict__.update(
        TaskArgs=args_type,
        CallConfig=SimpleNamespace,
        CommBufferSpec=_CommBufferSpec,
        DataType=_DataType,
        TensorArgType=_TensorArgType,
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)


def _dispatch_fixture(monkeypatch, ranks=(0, 1), requested_domain=True):
    _stub_task_args(monkeypatch, _Snapshot)
    builds = []

    def entry(orch, _args, config, *, tensors, callables, _keep, domain_prefix="", **kwargs):
        builds.append(tuple(tensors))
        if requested_domain:
            handle = orch.get_or_allocate_domain(
                name=f"{domain_prefix}:signals", members=(0, 1), window_size=64, retain_after_run=True
            )
            _keep.append(handle)
        for rank in ranks:
            args = _Snapshot(40 + rank)
            _submit_chip(orch, callables[rank], args, config, rank)
            args.value = -1

    worker = DistributedWorker.__new__(DistributedWorker)
    worker._persistent_error = None
    worker._persistent = True
    worker._dfx_dispatch_idx = {}
    worker._w = _Worker()
    generated = static_rank_host_entry(entry)
    generated.__dict__["_has_internal_domains"] = requested_domain
    state: dict[str, Any] = {
        "domain_prefix": "p" if requested_domain else "",
        "chip_cids": {0: "a", 1: "b"},
        "sub_ids": {},
        "device_nums": 2,
        "entry_fn": generated,
        "window_sources": {},
        "prepared_decode": PreparedDecode(entry),
    }
    # Capture tests exercise the real chip entry and persistent submit wrapper.
    monkeypatch.setattr("pypto.runtime.distributed_runner._reset_dfx_dispatch_state", lambda *_a, **_k: None)
    return worker, state, builds


def _submit(worker, state, arg, *, dfx="", **frame_bindings):
    keepalive = []
    assert (
        worker._submit_prepared_native(
            state, {"x": arg, **frame_bindings}, SimpleNamespace(output_prefix=dfx), keepalive
        )
        == "submitted"
    )
    return keepalive


def test_warm_call_replays_rank_order_and_renews_domain_use(monkeypatch):
    worker, state, builds = _dispatch_fixture(monkeypatch)
    arg = torch.zeros(2).share_memory_()
    _submit(worker, state, arg)
    keepalive = _submit(worker, state, arg)

    assert builds == [("x",)]
    assert worker._w.dispatches == [(0, "a", 40, ""), (1, "b", 41, "")] * 2
    assert [name for name, _ in worker._w.domain_uses] == ["p:signals"] * 2
    assert keepalive[0] is arg
    assert keepalive[1] is worker._w.live_domains["p:signals"]


def test_generated_domain_order_tokens_replay_and_keep_original_elements(monkeypatch):
    worker, state, builds = _dispatch_fixture(monkeypatch)
    arg = torch.zeros(2).share_memory_()
    ordering = [torch.zeros(1, dtype=torch.int32).share_memory_() for _ in range(2)]
    original = weakref.ref(ordering[0])

    _submit(worker, state, arg, __comm_d0_ord=ordering)
    _submit(worker, state, arg, __comm_d0_ord=tuple(ordering))
    assert len(builds) == 1

    ordering[0] = torch.zeros(1, dtype=torch.int32).share_memory_()
    assert original() is not None
    _submit(worker, state, arg, __comm_d0_ord=ordering)
    assert len(builds) == 2
    assert [name for name, _ in worker._w.domain_uses] == ["p:signals"] * 3


def test_reallocated_domain_and_changed_bindings_rebuild_the_graph(monkeypatch):
    worker, state, builds = _dispatch_fixture(monkeypatch)
    arg = torch.zeros(2).share_memory_()
    _submit(worker, state, arg)
    worker._w.live_domains["p:signals"] = object()
    _submit(worker, state, arg)
    _submit(worker, state, torch.ones(2).share_memory_())

    assert len(builds) == 3
    assert len(worker._w.dispatches) == 6
    assert len(worker._w.domain_uses) == 3


@pytest.mark.parametrize("ranks", [(1, 0), (0,), (0, 1, 1)])
def test_ineligible_rank_pattern_keeps_ordinary_execution(monkeypatch, ranks):
    worker, state, builds = _dispatch_fixture(monkeypatch, ranks=ranks, requested_domain=False)
    arg = torch.zeros(2).share_memory_()
    _submit(worker, state, arg)
    _submit(worker, state, arg)
    assert len(builds) == 2
    assert [row[0] for row in worker._w.dispatches] == list(ranks) * 2


def test_dfx_uses_original_entry_even_after_a_warm_capture(monkeypatch, tmp_path):
    worker, state, builds = _dispatch_fixture(monkeypatch, requested_domain=False)
    monkeypatch.setattr("pypto.runtime.distributed_runner._record_dispatch_program", lambda *_a: None)
    arg = torch.zeros(2).share_memory_()
    _submit(worker, state, arg)
    _submit(worker, state, arg, dfx=str(tmp_path))
    _submit(worker, state, arg)
    assert len(builds) == 2
    assert [row[3] for row in worker._w.dispatches] == ["", "", str(tmp_path), str(tmp_path), "", ""]


class _DataType(Enum):
    INT32 = 0


class _TensorArgType(Enum):
    INPUT = 0
    INOUT = 1


class _CommBufferSpec:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.__dict__.update(kwargs)


class _Builder(_Snapshot):
    def __init__(self):
        super().__init__(0)

    def add_tensor(self, tensor, kind):
        pass

    def add_scalar(self, value):
        self.value = value


_HOST_IMPORTS = """\
from simpler.task_interface import TaskArgs, CommBufferSpec, DataType, TensorArgType
from pypto.runtime.tensor_arg import make_tensor_arg
from pypto.runtime.distributed_runner import add_chip_tensor_arg, _submit_chip, prepare_rank_column
import torch
"""
_HOST_SIGNATURE = (
    "def host(orch, _args, config, *, tensors, callables, sub_ids, "
    "_keep, world_size, _window_sources=None, domain_prefix='', persistent=True):\n"
)
_STATIC_BODY = """\
domain = orch.get_or_allocate_domain(
    name=domain_prefix + "signals", members=[0, 1], window_size=64,
    buffers=[CommBufferSpec(name="data", dtype="opaque", count=64, nbytes=64)],
    retain_after_run=persistent,
)
for rank in range(0, 2, 1):
    tensors["t__tmp_v0"] = tensors["x"][rank, 0:4]
    args = TaskArgs()
    add_chip_tensor_arg(
        args, orch._worker, tensors["t__tmp_v0"], TensorArgType.INPUT, callables, "chip", 0
    )
    view = domain[rank].buffers["data"].tensor(shapes=(16,), dtype=DataType.INT32)
    args.add_tensor(view, TensorArgType.INOUT)
    args.add_scalar(domain[rank].device_ctx)
    _keep.append(args)
    _submit_chip(orch, callables["chip"], args, config, rank)
"""


def _host_entry(tmp_path, body=_STATIC_BODY, helpers=""):
    path = tmp_path / "host_orch.py"
    path.write_text(_HOST_IMPORTS + helpers + _HOST_SIGNATURE + textwrap.indent(body, "    "))
    spec = importlib.util.spec_from_file_location("prepared_decode_host", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    generated = static_rank_host_entry(module.host)
    generated.__dict__["_has_internal_domains"] = "orch.get_or_allocate_domain(" in body
    return generated


@pytest.mark.parametrize("use_helper", [False, True])
def test_generated_static_rank_dispatch_is_eligible(monkeypatch, tmp_path, use_helper):
    _stub_task_args(monkeypatch, _Builder)
    helpers = """\
STATE_OFFSET = 64
BACKING_BYTES = 1024
CARRY_ROWS = 4
CARRY_WORDS = 16
CARRY_OFFSET = 128

def build_private_arg(args, worker, rank_state, owner_counts):
    backing = getattr(rank_state, "buffer", None)
    if backing is not None and rank_state.byte_offset == STATE_OFFSET and backing.nbytes == BACKING_BYTES:
        carry = backing.tensor(
            shapes=(CARRY_ROWS, CARRY_WORDS), dtype=DataType.INT32, byte_offset=CARRY_OFFSET
        )
        args.add_tensor(carry, TensorArgType.INOUT)
    else:
        args.add_tensor(make_tensor_arg(worker, owner_counts), TensorArgType.INPUT)
"""
    body = _STATIC_BODY
    if use_helper:
        body = body.replace(
            "    args.add_scalar",
            "    build_private_arg(args, orch._worker, tensors['t__tmp_v0'], tensors['t__tmp_v0'])\n"
            "    args.add_scalar",
        )
    assert load([_param((2, 4))], _host_entry(tmp_path, body, helpers)) is not None


@pytest.mark.parametrize(
    "operation",
    [
        'tensors["dst"][0:4] = tensors["src"][0:4]',
        'tensors["t__tmp_v0"] = tensors["src"][[0, 1]]',
        'indices = [0, 1]\ntensors["t__tmp_v0"] = tensors["src"][indices]',
        'tensors["t__tmp_v0"] = tensors["src"][True]',
        'index = True\ntensors["t__tmp_v0"] = tensors["src"][index]',
        'tensors["t__tmp_v0"] = tensors["src"][0:4, [0, 1]]',
        'dst = tensors["dst"]\ndst[0:4] = tensors["src"][0:4]',
        'tensors["dst"] += tensors["src"]',
        'tensors["dst"].copy_(tensors["src"])',
        'tensors["dst"].fill_(2)',
        'tensors["dst"].zero_()',
        'tensors["tmp"] = torch.zeros(4)',
        'tensors["dst"] = tensors["src"]',
        'tensors["t__tmp_v0"] = tensors["src"]\ntensors["t__tmp_v0"][0:4] = tensors["src"]',
        'alias = tensors\nalias["dst"] = tensors["src"]',
        'orch.copy_to(tensors["dst"], tensors["src"])',
        'orch.submit_sub("callback", TaskArgs(), config)',
        'if tensors["src"][0]:\n    tensors["dst"].fill_(2)',
        'args = TaskArgs()\nargs.add_scalar(tensors["src"][0])',
        "args = TaskArgs()\nargs.add_scalar(mutable[0])",
        "args = TaskArgs()\nunknown(args)",
        'handle = _submit_chip(orch, callables["chip"], TaskArgs(), config, 0)',
        'del tensors["dst"]',
        'return tensors["src"]',
    ],
)
def test_host_operations_fail_closed(monkeypatch, tmp_path, operation):
    _stub_task_args(monkeypatch, _Builder)
    entry = _host_entry(tmp_path, operation + "\n" + _STATIC_BODY, "mutable = [1]\nunknown = len\n")
    infos = [ParamInfo(name, ParamDirection.InOut, (2, 4), DataType.FP32) for name in ("x", "src", "dst")]
    assert load(infos, entry) is None


@pytest.mark.parametrize(
    "operation",
    [
        "rank_state[0:4] = owner_counts[0:4]",
        "rank_state.copy_(owner_counts)",
        "args.add_scalar(mutable[0])",
        "args.add_scalar(len(owner_counts))",
        "hidden(args, worker, rank_state, owner_counts)",
    ],
)
def test_builder_helpers_cannot_hide_host_effects(monkeypatch, tmp_path, operation):
    _stub_task_args(monkeypatch, _Builder)
    helpers = (
        "mutable = [1]\nhidden = len\ndef builder(args, worker, rank_state, owner_counts):\n"
        + textwrap.indent(operation, "    ")
        + "\n"
    )
    body = _STATIC_BODY.replace(
        "    args.add_scalar",
        "    builder(args, orch._worker, tensors['t__tmp_v0'], tensors['t__tmp_v0'])\n    args.add_scalar",
    )
    assert load([_param((2, 4))], _host_entry(tmp_path, body, helpers)) is None


def test_uninspectable_source_falls_back(monkeypatch, tmp_path):
    _stub_task_args(monkeypatch, _Builder)
    entry = _host_entry(tmp_path)
    monkeypatch.setattr(
        "pypto.runtime.prepared_decode.inspect.getsource",
        lambda _: (_ for _ in ()).throw(OSError("no source")),
    )
    assert load([_param((2, 4))], entry) is None
    assert load([_param((2, 4))], len) is None


def test_parameter_named_like_generated_temporary_cannot_be_rebound(monkeypatch, tmp_path):
    _stub_task_args(monkeypatch, _Builder)
    info = ParamInfo("t__tmp_v0", ParamDirection.In, (2, 4), DataType.FP32)
    assert load([info], _host_entry(tmp_path)) is None


def test_assemble_write_runs_on_every_dispatch_with_same_tensor_objects(monkeypatch, tmp_path):
    """YunjiQin's pl.assemble repro, using the exact generated HOST slice write."""
    worker, state, builds = _dispatch_fixture(monkeypatch, requested_domain=False)
    _stub_task_args(monkeypatch, _Builder)
    entry = _host_entry(
        tmp_path,
        """\
tensors["dst"][0:4] = tensors["src"][0:4]
args = TaskArgs()
_submit_chip(orch, callables[0], args, config, 0)
""",
    )
    infos = [ParamInfo(name, ParamDirection.InOut, (4,), DataType.FP32) for name in ("src", "dst")]
    # One chip task is a complete capture, so an unsafe replay would skip the second copy.
    state["device_nums"] = 1
    state["prepared_decode"] = load(infos, entry)
    assert state["prepared_decode"] is None

    def counted_entry(*args, **kwargs):
        builds.append(1)
        entry(*args, **kwargs)

    state["entry_fn"] = counted_entry
    src = torch.ones(4).share_memory_()
    dst = torch.zeros(4).share_memory_()
    observed = []
    for value in (1, 2):
        src.fill_(value)
        _submit(worker, state, src, src=src, dst=dst)
        observed.append(dst[0].item())
    assert observed == [1, 2]
    assert builds == [1, 1]
    assert len(worker._w.dispatches) == 2


def test_rebound_global_invalidates_replay(monkeypatch, tmp_path):
    _stub_task_args(monkeypatch, _Builder)
    entry = _host_entry(
        tmp_path,
        """\
args = TaskArgs()
args.add_scalar(VALUE)
_submit_chip(orch, callables[0], args, config, 0)
""",
        "VALUE = 1\n",
    )
    prepared = load([_param((2,))], entry)
    assert prepared is not None
    worker, state, _ = _dispatch_fixture(monkeypatch, requested_domain=False)
    state.update(entry_fn=entry, prepared_decode=prepared, device_nums=1)
    tensor = torch.zeros(2).share_memory_()
    _submit(worker, state, tensor)
    entry.__dict__["__wrapped__"].__globals__["VALUE"] = 2
    _submit(worker, state, tensor)
    assert [d[2] for d in worker._w.dispatches] == [1, 2]


def test_jit_assemble_artifact_is_ineligible(monkeypatch, tmp_path):
    import pypto.language as pl  # noqa: PLC0415
    from pypto.runtime import RunConfig  # noqa: PLC0415
    from pypto.runtime.distributed_runner import _load_orch_entry  # noqa: PLC0415

    @pl.jit
    def chip(x: pl.InOut[pl.Tensor[[4], pl.FP32]]):
        return x

    @pl.jit.host
    def host(src: pl.Tensor[[4], pl.FP32], dst: pl.InOut[pl.Tensor[[4], pl.FP32]]):
        dst = pl.assemble(dst, src, [0])
        chip(dst, device=0)
        return dst

    compiled = host.compile(output_dir=str(tmp_path / "compiled"), config=RunConfig(platform="a2a3sim"))
    source = (compiled.output_dir / "orchestration" / "host_orch.py").read_text()
    assert 'tensors["dst__ssa_v0"][0:4] = tensors["src__ssa_v0"][0:4]' in source
    _stub_task_args(monkeypatch, _Builder)
    entry, _ = _load_orch_entry(compiled.output_dir)
    assert load(compiled._get_metadata()[0], entry) is None


class _TensorArgs:
    """CPU descriptor fixture retaining views exactly as a native snapshot does."""

    def __init__(self):
        self.tensors = []

    def add_tensor(self, tensor, _kind, **_kwargs):
        self.tensors.append(tensor)

    def add_scalar(self, _value):
        pass

    def snapshot_for_replay(self):
        snapshot = _TensorArgs()
        snapshot.tensors = list(self.tensors)
        return snapshot


class _TensorWorker(_Worker):
    def __init__(self):
        super().__init__()
        self._worker = self
        self.observed = []

    def submit_next_level(self, callable_id, args, config, *, worker):
        self.observed.append((worker, args.tensors[0].clone()))

    def get_or_allocate_domain(self, *, name, **kwargs):
        self.domain_uses.append((name, kwargs))
        if name not in self.live_domains:
            buffer = SimpleNamespace(tensor=lambda **_kw: torch.zeros(16))
            self.live_domains[name] = {
                rank: SimpleNamespace(buffers={"data": buffer}, device_ctx=rank) for rank in kwargs["members"]
            }
        return self.live_domains[name]


def _validated_tensor_dispatch(monkeypatch, entry, infos):
    worker, state, builds = _dispatch_fixture(monkeypatch, requested_domain=False)

    class CountingTensorArgs(_TensorArgs):
        def __init__(self):
            super().__init__()
            builds.append(1)

    _stub_task_args(monkeypatch, CountingTensorArgs)
    entry.__wrapped__.__globals__["TaskArgs"] = CountingTensorArgs
    monkeypatch.setattr("pypto.runtime.tensor_arg.make_tensor_arg", lambda _w, tensor: tensor)
    prepared = load(infos, entry)
    assert prepared is not None

    worker._w = _TensorWorker()
    state.update(entry_fn=entry, prepared_decode=prepared, chip_cids={"chip": "chip"})
    return worker, state, builds


@pytest.mark.parametrize("contiguous", [True, False])
def test_compiled_rank_columns_replay_current_tensor_values(monkeypatch, tmp_path, contiguous):
    import pypto.language as pl  # noqa: PLC0415
    from pypto.runtime import RunConfig  # noqa: PLC0415
    from pypto.runtime.distributed_runner import _load_orch_entry  # noqa: PLC0415

    @pl.jit
    def chip(x: pl.InOut[pl.Tensor[[4], pl.FP32]]):
        return x

    @pl.jit.host
    def host(x: pl.InOut[pl.Tensor[[2, 4], pl.FP32]]):
        for rank in pl.range(2):
            row = x[rank]
            chip(row, device=rank)
        return x

    compiled = host.compile(output_dir=str(tmp_path / "compiled"), config=RunConfig(platform="a2a3sim"))
    source = (compiled.output_dir / "orchestration/host_orch.py").read_text()
    assert "prepare_rank_column(" in source
    assert " is None:" in source and " is not None else " in source
    assert 'tensors["row__ssa_v0"] =' in source
    _stub_task_args(monkeypatch, _TensorArgs)
    entry, _ = _load_orch_entry(compiled.output_dir)
    infos = compiled._get_metadata()[0]
    worker, state, builds = _validated_tensor_dispatch(monkeypatch, entry, infos)
    tensor = torch.zeros((2, 4) if contiguous else (4, 2)).share_memory_()
    if not contiguous:
        tensor = tensor.T
    for value in (1, 2):
        tensor.fill_(value)
        keepalive = []
        worker._submit_prepared_native(
            state, {infos[0].name: tensor}, SimpleNamespace(output_prefix=""), keepalive
        )
        for rank, observed in worker._w.observed[-2:]:
            torch.testing.assert_close(observed, tensor[rank], rtol=0, atol=0)
    assert len(builds) == 2  # Two rank builders on the first invocation only.
    assert len(state["prepared_decode"]._entries) == 1


def test_all_rank_domain_and_named_view_activate_replay(monkeypatch, tmp_path):
    _stub_task_args(monkeypatch, _TensorArgs)
    body = _STATIC_BODY.replace("members=[0, 1]", "members=[*range(world_size)]")
    body = body.replace("t__tmp_v0", "row__ssa_v0")
    entry = _host_entry(tmp_path, body)
    worker, state, builds = _validated_tensor_dispatch(monkeypatch, entry, [_param((2, 4))])
    tensor = torch.ones(2, 4).share_memory_()
    for value in (1, 2):
        tensor.fill_(value)
        _submit(worker, state, tensor)
        for rank, observed in worker._w.observed[-2:]:
            torch.testing.assert_close(observed, tensor[rank], rtol=0, atol=0)
    assert len(builds) == 2
    assert len(worker._w.domain_uses) == 2


def test_exported_host_callable_selects_explicit_plans(monkeypatch, tmp_path):
    import pypto.language as pl  # noqa: PLC0415
    from pypto.runtime import RunConfig  # noqa: PLC0415
    from pypto.runtime.distributed_runner import _ChipCallables  # noqa: PLC0415

    @pl.jit
    def chip(x: pl.InOut[pl.Tensor[[4], pl.FP32]]):
        return x

    @pl.jit.host
    def host(x: pl.InOut[pl.Tensor[[2, 4], pl.FP32]]):
        for rank in pl.range(2):
            chip(x[rank], device=rank)
        return x

    compiled = host.compile(output_dir=str(tmp_path / "compiled"), config=RunConfig(platform="a2a3sim"))
    _stub_task_args(monkeypatch, _TensorArgs)
    monkeypatch.setattr("pypto.runtime.tensor_arg.make_tensor_arg", lambda _worker, tensor: tensor)
    chips = _ChipCallables()
    chips["chip"] = object()
    monkeypatch.setattr(
        "pypto.runtime.distributed_runner._assemble_chip_callables",
        lambda _compiled, **_options: (chips, "host_build_graph", False),
    )
    exported = compiled.get_simpler_callable()
    worker = _TensorWorker()
    config = SimpleNamespace(output_prefix="")
    callables: dict[str, Any] = {"chip": object()}
    plan_a = exported.prepare_static_rank()
    plan_b = exported.prepare_static_rank()
    a = torch.ones(2, 4).share_memory_()
    b = torch.full((2, 4), 2.0).share_memory_()

    def run(tensor, plan, mode):
        callback = exported.bind(
            tensors={exported.parameter_names[0]: tensor},
            callables=callables,
            sub_ids={},
            keepalive=[],
            world_size=2,
            replay_plan=plan,
            replay_mode=mode,
        )
        callback(worker, None, config)

    run(a, plan_a, "capture")
    run(b, plan_b, "capture")
    a.fill_(3.0)
    b.fill_(4.0)
    run(a, plan_a, "replay")
    run(b, plan_b, "replay")

    assert [observed[0].item() for _, observed in worker.observed] == [1, 1, 2, 2, 3, 3, 4, 4]
    with pytest.raises(ValueError, match="No captured static rank plan matches"):
        run(a, plan_b, "replay")
    assert len(worker.observed) == 8


class _MpiArgs(_Builder):
    def add_tensor(self, tensor, kind):
        self.value = tensor.buffer


def test_snapshot_capable_mpi_tensor_replays_and_recaptures_replaced_binding(monkeypatch, tmp_path):
    worker, state, builds = _dispatch_fixture(monkeypatch, requested_domain=False)
    worker._w._worker = SimpleNamespace()

    class CountingMpiArgs(_MpiArgs):
        def __init__(self):
            super().__init__()
            builds.append(1)

    _stub_task_args(monkeypatch, CountingMpiArgs)
    monkeypatch.setattr("pypto.runtime.tensor_arg.make_tensor_arg", lambda _w, tensor: tensor)
    entry = _host_entry(
        tmp_path,
        """\
args = TaskArgs()
add_chip_tensor_arg(args, orch._worker, tensors["x"], TensorArgType.INPUT, callables, "chip", 0)
_submit_chip(orch, callables[0], args, config, 0)
""",
    )
    prepared = load([_param((4,))], entry)
    assert prepared is not None

    state.update(entry_fn=entry, prepared_decode=prepared, device_nums=1)
    owner = object()
    first = DeviceTensor._from_mpi((4,), torch.float32, object(), 0, owner)
    second = DeviceTensor._from_mpi((4,), torch.float32, object(), 0, owner)
    for tensor in (first, first, second, second):
        _submit(worker, state, tensor)
    assert len(builds) == 2
    assert [row[2] for row in worker._w.dispatches] == [first.buffer] * 2 + [second.buffer] * 2
    assert len(prepared._entries) == 2


@pytest.mark.parametrize(
    "operation",
    [
        'column = tensors["x"]\nif column is None:\n    tensors["local"] = tensors["x"]',
        'column = tensors["x"]\ntensors["local"] = column[0][0] if column is not None else tensors["x"]',
        'tensors["local"] = tensors["x"] if tensors["x"][0] > 0 else tensors["x"]',
        'tensors["local"] = torch.cat([tensors["x"], tensors["x"]])',
        'tensors["local"] = torch.stack([tensors["x"], tensors["x"]])',
        'tensors["local"] = tensors["x"][[0, 1]]',
        "args = TaskArgs()\nargs.add_scalar(orch._state)",
        'workers = [*tensors["x"]]',
        'tensors["x"] = tensors["other"]',
    ],
)
def test_rank_optimization_support_still_rejects_host_effects(monkeypatch, tmp_path, operation):
    _stub_task_args(monkeypatch, _Builder)
    assert load([_param((2, 4))], _host_entry(tmp_path, operation)) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
