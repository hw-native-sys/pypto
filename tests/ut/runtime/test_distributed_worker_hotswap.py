# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for dynamic post-init program registration on ``DistributedWorker``."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from pypto.ir import DistributedConfig
from pypto.runtime import distributed_runner
from pypto.runtime.distributed_runner import DistributedWorker, _ChipCallables


class _DummySimplerWorker:
    def __init__(self, *, fail_on_register_index: int | None = None) -> None:
        self.fail_on_register_index = fail_on_register_index
        self.registered: list[object] = []
        self.unregistered: list[object] = []
        self._counter = 0

    def init(self, prewarm_config=None, **kwargs) -> None:
        del prewarm_config, kwargs

    def register(self, target):
        self._counter += 1
        if self.fail_on_register_index is not None and self._counter == self.fail_on_register_index:
            raise RuntimeError("simulated chip register failure")
        handle = SimpleNamespace(id=self._counter, target=target)
        self.registered.append(handle)
        return handle

    def unregister(self, handle) -> None:
        self.unregistered.append(handle)

    def check_exports_retired(self) -> None:
        pass

    def close(self) -> None:
        pass


def _make_compiled(name: str):
    prog = MagicMock(name=f"Compiled_{name}")
    prog.platform = "a2a3sim"
    prog.output_dir = Path(f"/tmp/fake_{name}")
    prog._distributed_config = DistributedConfig(device_ids=[0, 1], num_sub_workers=1)
    prog._get_metadata.return_value = ([], [], [])
    return prog


def _wire_mocks(monkeypatch, simpler_worker, alloc_map, sub_map):
    monkeypatch.setattr(distributed_runner, "_construct_worker", lambda *a, **kw: simpler_worker)
    monkeypatch.setattr(distributed_runner, "_make_call_config", lambda *a, **kw: object())
    monkeypatch.setattr("pypto.runtime._execution_mode.claim_program_mode", lambda: None)
    monkeypatch.setattr(distributed_runner, "_load_required_callbacks", lambda *_: set())
    monkeypatch.setattr(distributed_runner, "_load_sub_worker_fns", lambda d: dict(sub_map.get(d, {})))

    def fake_assemble(prog):
        c = _ChipCallables()
        c[f"chip_{prog.output_dir.name}"] = object()
        return c, "tensormap_and_ringbuffer", False

    def fake_load_orch(output_dir):
        def entry_fn(*a, **kw):
            pass

        alloc_fn = alloc_map.get(output_dir)
        return entry_fn, alloc_fn

    monkeypatch.setattr(distributed_runner, "_assemble_chip_callables", fake_assemble)
    monkeypatch.setattr(distributed_runner, "_load_orch_entry", fake_load_orch)


def test_match_base_tensors_validation():
    t1 = torch.zeros((1,), dtype=torch.int32)
    t2 = torch.zeros((1,), dtype=torch.int32)
    t_bad_shape = torch.zeros((2,), dtype=torch.int32)
    assert DistributedWorker._match_base_tensors({"ord": [t1]}, {"ord": [t2]})
    assert not DistributedWorker._match_base_tensors({"ord": [t1]}, {"ord": [t_bad_shape]})
    assert not DistributedWorker._match_base_tensors({"ord": [t1]}, {"other": [t2]})
    assert not DistributedWorker._match_base_tensors({"ord": [t1]}, {"ord": [t2, t2]})


def test_register_unregister_and_reuse_base_tensors(monkeypatch):
    p0 = _make_compiled("p0")
    p1 = _make_compiled("p1")
    p2_bad = _make_compiled("p2_bad")

    def alloc_common(tensors, world_size=1):
        tensors["comm_ord"] = [torch.zeros((1,), dtype=torch.int32) for _ in range(world_size)]

    def alloc_mismatch(tensors, world_size=1):
        tensors["new_shm"] = torch.zeros((4,), dtype=torch.int32)

    dummy_w = _DummySimplerWorker()
    _wire_mocks(
        monkeypatch,
        dummy_w,
        {p0.output_dir: alloc_common, p1.output_dir: alloc_common, p2_bad.output_dir: alloc_mismatch},
        {p0.output_dir: {"sub0": lambda args: None}, p1.output_dir: {"sub0": lambda args: None}},
    )

    dw = DistributedWorker([p0])
    try:
        # Without reuse_base_tensors_from, non-empty alloc_fn fails closed.
        with pytest.raises(RuntimeError, match="reuse_base_tensors_from"):
            dw.register_program(p1)

        # Incompatible intermediate layout fails closed even when reuse_base_tensors_from is supplied.
        with pytest.raises(RuntimeError, match="reuse_base_tensors_from"):
            dw.register_program(p2_bad, reuse_base_tensors_from=p0)

        # Compatible replacement succeeds and reuses pre-fork base_tensor_frames.
        dw.replace_program(p0, p1, unregister_old=False)
        assert p1 in dw._states
        assert dw._states[p1]["base_tensor_frames"] is dw._states[p0]["base_tensor_frames"]

        # Idempotent second registration is a no-op.
        before_count = len(dummy_w.registered)
        dw.register_program(p1, reuse_base_tensors_from=p0)
        assert len(dummy_w.registered) == before_count

        # Dynamically registered program receives monotonic domain_prefix / state entry.
        assert "domain_prefix" in dw._states[p1]
        assert dw.unregister_program(p0) is True
        assert dw.unregister_program(p0) is False
        assert len(dummy_w.unregistered) == 2
        assert p0 not in dw._states
    finally:
        dw.close()


def test_register_program_atomic_rollback_on_worker_error(monkeypatch):
    p0 = _make_compiled("p0")
    p1 = _make_compiled("p1")
    # p0 registers sub + chip (2 calls); p1 succeeds on sub (3rd) and fails on chip (4th).
    dummy_w = _DummySimplerWorker(fail_on_register_index=4)
    _wire_mocks(
        monkeypatch,
        dummy_w,
        {},
        {p0.output_dir: {"sub0": lambda args: None}, p1.output_dir: {"sub0": lambda args: None}},
    )

    dw = DistributedWorker([p0])
    try:
        with pytest.raises(RuntimeError, match="simulated chip register failure"):
            dw.register_program(p1)
        assert p1 not in dw._states
        # The partially registered sub handle from p1 (id=3) must have been rolled back cleanly.
        assert [h.id for h in dummy_w.unregistered] == [3]
    finally:
        dw.close()
