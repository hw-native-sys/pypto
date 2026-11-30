# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU tests for the prepared rank capture and ordinary submission boundary."""

import sys
import weakref
from types import ModuleType, SimpleNamespace

import pytest
import torch
from pypto.runtime import DistributedWorker, static_rank_orchestration
from pypto.runtime.distributed_runner import _submit_chip
from pypto.runtime.prepared_decode import load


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

    @static_rank_orchestration
    def entry(_provider):
        builds.append(1)
        args = args_type()
        args.add_scalar(42)
        _submit_chip(orch, "chip", args, config, 0)
        args.clear()

    prepared = load(entry, [SimpleNamespace(shape=(1,))])
    assert prepared is not None
    for _ in range(2):
        prepared.submit(
            orch,
            config,
            {"x": tensor},
            [],
            world_size=1,
            live_domains=dict,
            domain_prefix="p",
            provider=lambda **_kwargs: None,
            entry=entry,
        )
    assert builds == [1]
    assert values == [42, 42]


def test_loader_requires_producer_opt_in_tensor_inputs_and_snapshot_capability(monkeypatch):
    def entry():
        pass

    infos = [SimpleNamespace(shape=(2,))]
    assert load(entry, infos) is None
    assert static_rank_orchestration(entry) is entry
    _stub_task_args(monkeypatch, _Snapshot)
    assert load(entry, infos) is not None
    assert load(entry, [SimpleNamespace(shape=None)]) is None
    _stub_task_args(monkeypatch, object)
    assert load(entry, infos) is None


def _stub_task_args(monkeypatch, args_type):
    module = ModuleType("simpler.task_interface")
    module.__dict__["TaskArgs"] = args_type
    monkeypatch.setitem(sys.modules, module.__name__, module)


def _dispatch_fixture(monkeypatch, ranks=(0, 1), requested_domain=True):
    _stub_task_args(monkeypatch, _Snapshot)
    builds = []

    @static_rank_orchestration
    def entry(orch, _args, config, *, tensors, callables, _domain_provider, _keep, **kwargs):
        builds.append(tuple(tensors))
        if requested_domain:
            with _domain_provider(name="signals", workers=(0, 1), window_size=64) as handle:
                _keep.append(handle)
        for rank in ranks:
            args = _Snapshot(40 + rank)
            _submit_chip(orch, callables[rank], args, config, rank)
            args.value = -1

    worker = DistributedWorker.__new__(DistributedWorker)
    worker._persistent_error = None
    worker._persistent_error_reported = False
    worker._persistent_domains_by_program = {}
    worker._reset_persistent_windows = False
    worker._dfx_dispatch_idx = {}
    worker._w = _Worker()
    state = {
        "persistent_id": "p",
        "chip_cids": ("a", "b"),
        "sub_ids": {},
        "device_nums": 2,
        "entry_fn": entry,
        "window_sources": {},
        "prepared_decode": load(entry, [SimpleNamespace(shape=(2,))]),
    }
    # Capture tests exercise the real chip entry and persistent submit wrapper.
    monkeypatch.setattr("pypto.runtime.distributed_runner._reset_dfx_dispatch_state", lambda *_a, **_k: None)
    return worker, state, builds


def _submit(worker, state, arg, *, dfx="", **frame_bindings):
    keepalive = []
    assert (
        worker._submit_persistent(
            state, {"x": arg, **frame_bindings}, SimpleNamespace(output_prefix=dfx), keepalive, []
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
