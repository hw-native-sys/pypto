# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for dynamic post-init program registration on ``DistributedWorker``."""

import io
import logging
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
from pypto.ir import DistributedConfig
from pypto.ir.param_info import ParamInfo
from pypto.pypto_core import DataType
from pypto.pypto_core.ir import ParamDirection
from pypto.runtime import distributed_runner
from pypto.runtime.distributed_runner import (
    DistributedWorker,
    _BoundHostView,
    _ChipCallables,
    _ValidatedShards,
)


class _DummyDomainHandle:
    def __init__(self, name: str, *, fail_once: bool = False) -> None:
        self.name = name
        self.released = False
        self.release_calls = 0
        self.fail_once = fail_once

    def release(self) -> None:
        self.release_calls += 1
        if self.fail_once:
            self.fail_once = False
            raise RuntimeError(f"simulated domain release failure for {self.name}")
        self.released = True


class _DummySimplerWorker:
    def __init__(
        self,
        *,
        fail_on_register_index: int | None = None,
        fail_on_unregister_ids: set[int] | None = None,
    ) -> None:
        self.fail_on_register_index = fail_on_register_index
        self.fail_on_unregister_ids: set[int] = set(fail_on_unregister_ids or ())
        self.registered: list[SimpleNamespace] = []
        self.unregistered: list[SimpleNamespace] = []
        self.unregister_attempts: list[int] = []
        self._counter = 0
        self._domains: dict[str, _DummyDomainHandle] = {}
        self.submitted_entries: list[str] = []

    @property
    def live_domains(self) -> dict[str, _DummyDomainHandle]:
        return {name: handle for name, handle in self._domains.items() if not handle.released}

    def init(self, prewarm_config: Any = None, **kwargs: Any) -> None:
        del prewarm_config, kwargs

    def register(self, target: Any, *, kind: str | None = None, disable_pgo: bool = False) -> SimpleNamespace:
        self._counter += 1
        if self.fail_on_register_index is not None and self._counter == self.fail_on_register_index:
            raise RuntimeError("simulated chip register failure")
        handle = SimpleNamespace(id=self._counter, target=target, kind=kind, disable_pgo=disable_pgo)
        self.registered.append(handle)
        return handle

    def unregister(self, handle: SimpleNamespace) -> None:
        self.unregister_attempts.append(handle.id)
        if handle.id in self.fail_on_unregister_ids:
            raise RuntimeError(f"simulated unregister failure for handle {handle.id}")
        self.unregistered.append(handle)

    def check_exports_retired(self) -> None:
        pass

    def close(self) -> None:
        pass


class _LegacySimplerWorker(_DummySimplerWorker):
    """Test worker simulating an older Simpler release without ``live_domains``."""

    @property
    def live_domains(self) -> dict[str, _DummyDomainHandle]:  # type: ignore[override]
        raise AttributeError("live_domains is not supported on legacy worker")


class _PinnedSimplerWorker(_LegacySimplerWorker):
    """Test worker modeling pinned Simpler with ``_live_domains`` dict only."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._live_domains: dict[str, _DummyDomainHandle] = {}


def _make_compiled(
    name: str,
    *,
    num_sub_workers: int = 1,
    param_infos: list[ParamInfo] | None = None,
) -> MagicMock:
    prog = MagicMock(name=f"Compiled_{name}")
    prog.platform = "a2a3sim"
    prog.output_dir = Path(f"/tmp/fake_{name}")
    prog._distributed_config = DistributedConfig(device_ids=[0, 1], num_sub_workers=num_sub_workers)
    prog._get_metadata.return_value = (list(param_infos or []), [], [])
    return prog


def _wire_mocks(
    monkeypatch: pytest.MonkeyPatch,
    simpler_worker: Any,
    alloc_map: dict[Path, Callable[..., Any]],
    sub_map: dict[Path, dict[str, Callable[..., Any]]],
    *,
    required_map: dict[Path, set[str]] | None = None,
    entry_attrs_map: dict[Path, dict[str, Any]] | None = None,
    chip_sdma_map: dict[Path, bool] | None = None,
) -> None:
    monkeypatch.setattr(distributed_runner, "_construct_worker", lambda *a, **kw: simpler_worker)
    monkeypatch.setattr(distributed_runner, "_make_call_config", lambda *a, **kw: object())
    monkeypatch.setattr(
        distributed_runner.tensor_arg,
        "make_tensor_arg",
        lambda worker, arg: SimpleNamespace(bound_from=arg),
    )
    monkeypatch.setattr("pypto.runtime._execution_mode.claim_program_mode", lambda: None)
    monkeypatch.setattr(
        distributed_runner,
        "_load_required_callbacks",
        lambda d: set((required_map or {}).get(d, set())),
    )
    monkeypatch.setattr(distributed_runner, "_load_sub_worker_fns", lambda d: dict(sub_map.get(d, {})))

    def fake_assemble(prog: Any) -> tuple[_ChipCallables, str, bool]:
        c = _ChipCallables()
        c[f"chip_{prog.output_dir.name}"] = object()
        chip_sdma = bool((chip_sdma_map or {}).get(prog.output_dir, False))
        return c, "tensormap_and_ringbuffer", chip_sdma

    def fake_load_orch(output_dir: Path) -> tuple[Callable[..., Any], Callable[..., Any] | None]:
        def entry_fn(*a: Any, **kw: Any) -> None:
            del a, kw
            simpler_worker.submitted_entries.append(output_dir.name)

        for attr, val in (entry_attrs_map or {}).get(output_dir, {}).items():
            setattr(entry_fn, attr, val)
        alloc_fn = alloc_map.get(output_dir)
        return entry_fn, alloc_fn

    def fake_submit_dispatch(
        w: Any,
        entry_fn: Callable[..., Any],
        tensors: dict[str, Any],
        chip_cids: dict[str, Any],
        sub_ids: dict[str, Any],
        call_config: Any,
        device_nums: int,
        keepalive: list[Any],
        **kwargs: Any,
    ) -> SimpleNamespace:
        del w, tensors, chip_cids, sub_ids, call_config, device_nums, keepalive, kwargs
        entry_fn()
        return SimpleNamespace(done=True, result=lambda timeout=None: None)

    monkeypatch.setattr(distributed_runner, "_assemble_chip_callables", fake_assemble)
    monkeypatch.setattr(distributed_runner, "_load_orch_entry", fake_load_orch)
    monkeypatch.setattr(distributed_runner, "_submit_dispatch", fake_submit_dispatch)


def test_match_base_tensors_validation() -> None:
    t1 = torch.zeros((1,), dtype=torch.int32)
    t2 = torch.zeros((1,), dtype=torch.int32)
    t_bad_shape = torch.zeros((2,), dtype=torch.int32)
    t_bad_dtype = torch.zeros((1,), dtype=torch.float32)
    assert DistributedWorker._match_base_tensors({"s": t1}, {"s": t2})
    assert not DistributedWorker._match_base_tensors({"s": t1}, {"s": t_bad_shape})
    assert not DistributedWorker._match_base_tensors({"s": t1}, {"s": t_bad_dtype})
    assert not DistributedWorker._match_base_tensors({"s": t1}, {"other": t2})
    assert not DistributedWorker._match_base_tensors({"s": t1}, {"s": t2, "other": t2})


def test_register_unregister_and_reuse_base_tensors(monkeypatch: pytest.MonkeyPatch) -> None:
    p0 = _make_compiled("p0")
    p1 = _make_compiled("p1")
    p2_bad = _make_compiled("p2_bad")

    def alloc_common(tensors: dict[str, Any]) -> None:
        tensors["scratch"] = torch.zeros((1,), dtype=torch.int32)

    def alloc_mismatch(tensors: dict[str, Any]) -> None:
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

        assert dw.unregister_program(p0) is True
        assert dw.unregister_program(p0) is False
        assert len(dummy_w.unregistered) == 2
        assert p0 not in dw._states
    finally:
        dw.close()


def test_single_program_dispatch_sync_across_replace_and_re_register(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p0 = _make_compiled("p0")
    p1 = _make_compiled("p1")
    p2 = _make_compiled("p2")
    p3 = _make_compiled("p3")
    dummy_w = _DummySimplerWorker()
    _wire_mocks(monkeypatch, dummy_w, {}, {})

    dw = DistributedWorker([p0])
    try:
        dw()
        assert dummy_w.submitted_entries == ["fake_p0"]

        # replace_program(..., unregister_old=True) restores single-program dispatch for p1.
        dw.replace_program(p0, p1, unregister_old=True)
        assert dw._multi_program is False
        assert dw._compiled is p1
        dw()
        assert dummy_w.submitted_entries[-1] == "fake_p1"
        with pytest.raises(ValueError, match="DistributedCompiledProgram"):
            dw.run(p0)

        # Unregistering the sole program leaves registry empty; registering p2 rebinds _compiled.
        assert dw.unregister_program(p1) is True
        assert dw._multi_program is False
        with pytest.raises(ValueError, match="DistributedCompiledProgram"):
            dw()

        dw.register_program(p2)
        assert dw._multi_program is False
        assert dw._compiled is p2
        dw()
        assert dummy_w.submitted_entries[-1] == "fake_p2"

        # Keeping two programs enters multi-program mode; removing one restores single-program mode.
        dw.replace_program(p2, p3, unregister_old=False)
        assert dw._multi_program is True
        with pytest.raises(TypeError, match="ambiguous"):
            dw()
        assert dw.unregister_program(p2) is True
        assert dw._multi_program is False
        assert dw._compiled is p3
        dw()
        assert dummy_w.submitted_entries[-1] == "fake_p3"
    finally:
        dw.close()


def test_internal_domains_monotonic_prefix_and_live_domains_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p0 = _make_compiled("p0")
    p1 = _make_compiled("p1")
    p2 = _make_compiled("p2")
    dummy_w = _DummySimplerWorker()
    _wire_mocks(
        monkeypatch,
        dummy_w,
        {},
        {},
        entry_attrs_map={
            p0.output_dir: {"_has_internal_domains": True},
            p1.output_dir: {"_has_internal_domains": True},
            p2.output_dir: {"_has_internal_domains": True},
        },
    )

    dw = DistributedWorker([p0], persistent=True)
    try:
        prefix0 = dw._states[p0]["domain_prefix"]
        ext_handle = _DummyDomainHandle("external:0")
        other_handle = _DummyDomainHandle("p10:comm_d0")
        p0_dom0 = _DummyDomainHandle(f"{prefix0}comm_d0")
        p0_dom1 = _DummyDomainHandle(f"{prefix0}comm_d1")
        dummy_w._domains = {
            ext_handle.name: ext_handle,
            other_handle.name: other_handle,
            p0_dom0.name: p0_dom0,
            p0_dom1.name: p0_dom1,
        }
        # Register an external CommDomain wrapper pointing at ext_handle as well.
        dw._external_domains["ext_ref"] = SimpleNamespace(_native=ext_handle)  # type: ignore[assignment]

        # Replace p0 -> p1 with unregister_old=True: releases p0's domains only.
        dw.replace_program(p0, p1, unregister_old=True)
        prefix1 = dw._states[p1]["domain_prefix"]
        assert p0_dom0.released is True
        assert p0_dom1.released is True
        assert ext_handle.released is False
        assert other_handle.released is False

        # Empty the registry and register p2; verify all three prefixes are non-empty and distinct.
        assert dw.unregister_program(p1) is True
        dw.register_program(p2)
        prefix2 = dw._states[p2]["domain_prefix"]

        prefixes = (prefix0, prefix1, prefix2)
        assert all(p for p in prefixes)
        assert len(set(prefixes)) == 3
        indices = [int(p.removeprefix("p").removesuffix(":")) for p in prefixes]
        assert indices == sorted(indices) and indices[0] < indices[1] < indices[2]
    finally:
        dw._external_domains.clear()
        dw.close()


def test_unregister_tolerates_worker_without_live_domains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p0 = _make_compiled("p0")
    legacy_w = _LegacySimplerWorker()
    _wire_mocks(
        monkeypatch,
        legacy_w,
        {},
        {},
        entry_attrs_map={p0.output_dir: {"_has_internal_domains": True}},
    )

    dw = DistributedWorker([p0], persistent=True)
    try:
        assert not hasattr(legacy_w, "live_domains")
        assert not hasattr(legacy_w, "_live_domains")
        assert dw.unregister_program(p0) is True
        assert p0 not in dw._states
    finally:
        dw.close()


def test_unregister_falls_back_to_private_live_domains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p0 = _make_compiled("p0")
    pinned_w = _PinnedSimplerWorker()
    _wire_mocks(
        monkeypatch,
        pinned_w,
        {},
        {},
        entry_attrs_map={p0.output_dir: {"_has_internal_domains": True}},
    )

    dw = DistributedWorker([p0], persistent=True)
    try:
        prefix0 = dw._states[p0]["domain_prefix"]
        dom = _DummyDomainHandle(f"{prefix0}comm_d0")
        ext_dom = _DummyDomainHandle("external:0")
        pinned_w._live_domains = {dom.name: dom, ext_dom.name: ext_dom}
        assert not hasattr(pinned_w, "live_domains")
        assert dw.unregister_program(p0) is True
        assert dom.released is True
        assert ext_dom.released is False
        assert p0 not in dw._states
    finally:
        dw.close()


def test_register_program_host_sdma_check(monkeypatch: pytest.MonkeyPatch) -> None:
    p0 = _make_compiled("p0")
    p_host_sdma = _make_compiled("p_host_sdma")
    dummy_w = _DummySimplerWorker()
    _wire_mocks(
        monkeypatch,
        dummy_w,
        {},
        {},
        entry_attrs_map={p_host_sdma.output_dir: {"_requires_sdma": True}},
        chip_sdma_map={p_host_sdma.output_dir: False},
    )

    dw_no_sdma = DistributedWorker([p0], enable_sdma=False)
    try:
        with pytest.raises(ValueError, match="enable_sdma=True"):
            dw_no_sdma.register_program(p_host_sdma)
        assert p_host_sdma not in dw_no_sdma._states
    finally:
        dw_no_sdma.close()

    dw_sdma = DistributedWorker([p0], enable_sdma=True)
    try:
        dw_sdma.register_program(p_host_sdma)
        assert p_host_sdma in dw_sdma._states
    finally:
        dw_sdma.close()


def test_register_program_callbacks_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    p0 = _make_compiled("p0", num_sub_workers=2)
    p_concrete = _make_compiled("p_concrete", num_sub_workers=1)
    p_abstract = _make_compiled("p_abstract", num_sub_workers=1)
    dummy_w = _DummySimplerWorker()
    _wire_mocks(
        monkeypatch,
        dummy_w,
        {},
        {
            p0.output_dir: {"sub0": lambda args: None},
            p_concrete.output_dir: {"sub0": lambda args: None},
            p_abstract.output_dir: {},
        },
        required_map={p_abstract.output_dir: {"sampler_cb"}},
    )

    dw = DistributedWorker([p0])
    try:
        # Unknown/misspelled callback must raise instead of silently falling back to generated sub0.
        with pytest.raises(ValueError, match="subO"):
            dw.register_program(p_concrete, callbacks={"subO": lambda args: None})

        # Missing required abstract callback must raise.
        with pytest.raises(ValueError, match="sampler_cb"):
            dw.register_program(p_abstract)

        # Supplying required abstract callback (with no file in loaded_subs) succeeds and registers it.
        dw.register_program(p_abstract, callbacks={"sampler_cb": lambda args: None})
        assert dw._states[p0]["sub_ids"]["sub0"].kind == "sub"
        assert dw._states[p_abstract]["sub_ids"]["sampler_cb"].kind == "sub"
    finally:
        dw.close()


def test_register_program_window_sources_snapshot_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p0 = _make_compiled("p0")
    p_win = _make_compiled("p_win")
    p_win_bad = _make_compiled("p_win_bad")
    dummy_w = _DummySimplerWorker()
    _wire_mocks(
        monkeypatch,
        dummy_w,
        {},
        {},
        entry_attrs_map={
            p_win.output_dir: {"_window_source_keys": ("weights",)},
            p_win_bad.output_dir: {"_window_source_keys": ("weights",)},
        },
    )

    dw = DistributedWorker([p0])
    try:
        t0 = torch.arange(4, dtype=torch.float32)
        t1 = torch.arange(4, dtype=torch.float32)
        caller_list = [t0, t1]
        dw.register_program(p_win, window_sources={"weights": caller_list})
        caller_list.clear()
        saved = dw._states[p_win]["window_sources"]["weights"]
        assert isinstance(saved, tuple)
        assert saved == (t0, t1)

        # Unused window_sources key must be rejected.
        with pytest.raises(ValueError, match="not used"):
            dw.register_program(
                p_win_bad,
                window_sources={"weights": [t0, t1], "extra_key": [t0, t1]},
            )

        # Non-contiguous tensor source must fail validation at registration time.
        non_contig = torch.arange(8, dtype=torch.float32).view(2, 4).t()
        with pytest.raises(ValueError, match="contiguous CPU tensor"):
            dw.register_program(p_win_bad, window_sources={"weights": [non_contig, t1]})

        # Closed binary stream must fail validation at registration time.
        closed_buf = io.BytesIO(b"1234")
        closed_buf.close()
        with pytest.raises(ValueError, match="open, readable and seekable"):
            dw.register_program(p_win_bad, window_sources={"weights": [closed_buf, t1]})
    finally:
        dw.close()


def test_unregister_program_rejects_closing_and_abandoned_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p0 = _make_compiled("p0")
    dummy_w = _DummySimplerWorker()
    _wire_mocks(monkeypatch, dummy_w, {}, {p0.output_dir: {"sub0": lambda args: None}})

    dw = DistributedWorker([p0])
    try:
        dw._closing = True
        with pytest.raises(RuntimeError, match="closing"):
            dw.unregister_program(p0)
        assert dummy_w.unregister_attempts == []
        dw._closing = False

        dw._dispatch_frames[0].abandoned = True
        with pytest.raises(RuntimeError, match="abandoned"):
            dw.unregister_program(p0)
        assert dummy_w.unregister_attempts == []
    finally:
        dw._dispatch_frames[0].abandoned = False
        dw.close()


def test_partial_unregister_failure_retains_state_for_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p0 = _make_compiled("p0")
    p1 = _make_compiled("p1")
    # p0 registers sub0 (id=1) and chip_fake_p0 (id=2); fail unregister on id=1 once.
    dummy_w = _DummySimplerWorker(fail_on_unregister_ids={1})
    _wire_mocks(
        monkeypatch,
        dummy_w,
        {},
        {p0.output_dir: {"sub0": lambda args: None}, p1.output_dir: {"sub0": lambda args: None}},
    )

    dw = DistributedWorker([p0, p1])
    try:
        with pytest.raises(RuntimeError, match="simulated unregister failure"):
            dw.unregister_program(p0)

        # Partial state stays retained: chip handle (id=2) removed, sub handle (id=1) retained.
        assert p0 in dw._states
        assert dw._states[p0]["chip_cids"] == {}
        assert list(dw._states[p0]["sub_ids"].keys()) == ["sub0"]
        assert dummy_w.unregister_attempts == [2, 1]

        with pytest.raises(RuntimeError, match="unregister failed"):
            dw.run(p0)
        with pytest.raises(RuntimeError, match="incomplete unregister"):
            dw.register_program(p0)

        # Retry only unregisters remaining id=1, pops p0, and restores single-program dispatch for p1.
        dummy_w.fail_on_unregister_ids.clear()
        assert dw.unregister_program(p0) is True
        assert dummy_w.unregister_attempts == [2, 1, 1]
        assert p0 not in dw._states
        assert dw._multi_program is False
        assert dw._compiled is p1
        assert dw.unregister_program(p0) is False
    finally:
        dw.close()


def test_partial_domain_release_failure_retains_state_for_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p0 = _make_compiled("p0")
    dummy_w = _DummySimplerWorker()
    _wire_mocks(
        monkeypatch,
        dummy_w,
        {},
        {},
        entry_attrs_map={p0.output_dir: {"_has_internal_domains": True}},
    )

    dw = DistributedWorker([p0], persistent=True)
    try:
        prefix0 = dw._states[p0]["domain_prefix"]
        dom = _DummyDomainHandle(f"{prefix0}comm_d0", fail_once=True)
        dummy_w._domains[dom.name] = dom

        with pytest.raises(RuntimeError, match="simulated domain release failure"):
            dw.unregister_program(p0)

        # Callable handles were cleaned, while the failed domain keeps p0 retained for retry.
        assert p0 in dw._states
        assert dw._states[p0]["pending_domain_releases"] == [dom]
        assert dw._states[p0]["chip_cids"] == {}
        assert len(dummy_w.unregistered) == 1

        # Retry releases the domain without re-unregistering callables.
        assert dw.unregister_program(p0) is True
        assert dom.release_calls == 2
        assert dom.released is True
        assert p0 not in dw._states
        assert len(dummy_w.unregistered) == 1
    finally:
        dw.close()


def test_register_program_atomic_rollback_on_worker_error(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    p0 = _make_compiled("p0")
    p1 = _make_compiled("p1")
    # p0 registers sub + chip (2 calls); p1 succeeds on sub (3rd) and fails on chip (4th).
    # Also simulate rollback unregister failing on handle id=3 to verify error preservation.
    dummy_w = _DummySimplerWorker(fail_on_register_index=4, fail_on_unregister_ids={3})
    _wire_mocks(
        monkeypatch,
        dummy_w,
        {},
        {p0.output_dir: {"sub0": lambda args: None}, p1.output_dir: {"sub0": lambda args: None}},
    )

    dw = DistributedWorker([p0])
    try:
        with caplog.at_level(logging.WARNING):
            with pytest.raises(RuntimeError, match="simulated chip register failure") as exc_info:
                dw.register_program(p1)
        assert p1 not in dw._states
        assert dummy_w.unregister_attempts == [3]
        notes = getattr(exc_info.value, "__notes__", ())
        assert notes or exc_info.value.__context__ is not None
        assert "Rollback unregister failed" in caplog.text
    finally:
        dw.close()


def test_register_program_atomic_rollback_succeeds_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p0 = _make_compiled("p0")
    p1 = _make_compiled("p1")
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
        assert [h.id for h in dummy_w.unregistered] == [3]
    finally:
        dw.close()


def test_replace_program_holds_submit_lock_across_register_and_unregister(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p0 = _make_compiled("p0")
    p1 = _make_compiled("p1")
    dummy_w = _DummySimplerWorker()
    _wire_mocks(monkeypatch, dummy_w, {}, {})

    dw = DistributedWorker([p0])
    lock_states: list[tuple[str, bool]] = []
    orig_register = dummy_w.register
    orig_unregister = dummy_w.unregister

    def tracked_register(target: Any, *, disable_pgo: bool = False) -> SimpleNamespace:
        lock_states.append(("register", dw._dispatch_submit_mu.locked()))
        return orig_register(target, disable_pgo=disable_pgo)

    def tracked_unregister(handle: SimpleNamespace) -> None:
        lock_states.append(("unregister", dw._dispatch_submit_mu.locked()))
        orig_unregister(handle)

    monkeypatch.setattr(dummy_w, "register", tracked_register)
    monkeypatch.setattr(dummy_w, "unregister", tracked_unregister)
    try:
        dw.replace_program(p0, p1, unregister_old=True)
        assert lock_states == [("register", True), ("unregister", True)]
    finally:
        dw.close()


def test_register_program_preserves_calendar_and_pgo_opt_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p0 = _make_compiled("p0")
    p1 = _make_compiled("p1")
    p0.platform = "a5sim"
    p1.platform = "a5sim"
    dummy_w = _DummySimplerWorker()
    _wire_mocks(monkeypatch, dummy_w, {}, {})

    def fake_assemble(prog: Any) -> tuple[_ChipCallables, str, bool]:
        c = _ChipCallables()
        if prog is p0:
            c["shared_chip"] = object()
            c["other_chip"] = object()
            return c, "host_build_graph", False
        c.uses_calendar = True
        c["shared_chip"] = object()
        c["hbg_chip"] = object()
        c["plain_chip"] = object()
        c.host_tensor_indices["hbg_chip"] = frozenset({0})
        return c, "host_build_graph", False

    monkeypatch.setattr(distributed_runner, "_assemble_chip_callables", fake_assemble)

    dw = DistributedWorker([p0], disable_pgo_for=("shared_chip",))
    try:
        dw.register_program(p1)
        chip_cids = dw._states[p1]["chip_cids"]
        assert chip_cids.uses_calendar is True
        assert chip_cids.host_tensor_indices == {"hbg_chip": frozenset({0})}
        assert chip_cids["shared_chip"].disable_pgo is True
        assert chip_cids["hbg_chip"].disable_pgo is True
        assert chip_cids["plain_chip"].disable_pgo is False
    finally:
        dw.close()


def _fake_param(name: str) -> ParamInfo:
    return ParamInfo(name=name, shape=[4], dtype=DataType.FP32, direction=ParamDirection.InOut)


def _seed_descriptor_caches(dw: DistributedWorker, compiled: Any) -> list[tuple[int, int]]:
    """Populate both _bound_host_views and _validated_shards for every param & slot of *compiled*."""
    keys: list[tuple[int, int]] = []
    for info in dw._states[compiled]["param_infos"]:
        for frame in dw._dispatch_frames:
            key = (frame.slot_id, id(info))
            dw._bound_host_views[key] = _BoundHostView(
                info,
                MagicMock(),
                (0, 16, 0, torch.Size([4]), (1,), torch.float32),
                MagicMock(),
            )
            dw._validated_shards[key] = _ValidatedShards(info, MagicMock(), ((0, 100),), (MagicMock(),))
            keys.append(key)
    return keys


def test_fork_shm_layout_signature(monkeypatch: pytest.MonkeyPatch) -> None:
    p0 = _make_compiled("p0")
    p_unreg = _make_compiled("p_unreg")
    p_empty = _make_compiled("p_empty")
    p_bad = _make_compiled("p_bad")
    calls: dict[str, int] = {"p0": 0, "p_unreg": 0}

    def alloc_p0(tensors: dict[str, Any]) -> None:
        calls["p0"] += 1
        tensors["b"] = torch.zeros((2, 3), dtype=torch.float16)
        tensors["a"] = torch.zeros((4,), dtype=torch.int32)

    def alloc_unreg(tensors: dict[str, Any]) -> None:
        calls["p_unreg"] += 1
        tensors["z"] = torch.zeros((1,), dtype=torch.float32)
        tensors["a"] = torch.zeros((2,), dtype=torch.int64)

    def alloc_bad(tensors: dict[str, Any]) -> None:
        tensors["not_a_tensor"] = "bad_value"

    dummy_w = _DummySimplerWorker()
    _wire_mocks(
        monkeypatch,
        dummy_w,
        {p0.output_dir: alloc_p0, p_unreg.output_dir: alloc_unreg, p_bad.output_dir: alloc_bad},
        {},
    )

    dw = DistributedWorker([p0])
    try:
        # __init__ probes p0 once per dispatch frame (2 slots);
        # querying the live donor must not re-invoke alloc_fn.
        assert calls["p0"] == 2
        expected_p0 = (("a", (4,), torch.int32), ("b", (2, 3), torch.float16))
        assert dw.fork_shm_layout_signature(p0) == expected_p0
        assert calls["p0"] == 2

        # Unregistered program probes via _load_orch_entry into a fresh temp dict
        # and returns the sorted canonical order.
        expected_unreg = (("a", (2,), torch.int64), ("z", (1,), torch.float32))
        assert dw.fork_shm_layout_signature(p_unreg) == expected_unreg
        assert calls["p_unreg"] == 1

        # Missing alloc_fn produces an empty signature.
        assert dw.fork_shm_layout_signature(p_empty) == ()

        # Non-tensor layout entry raises a contextual TypeError naming the key and actual type.
        with pytest.raises(TypeError, match="not_a_tensor.*str"):
            dw.fork_shm_layout_signature(p_bad)
    finally:
        dw.close()


def test_is_fork_shm_layout_compatible(monkeypatch: pytest.MonkeyPatch) -> None:
    p_donor = _make_compiled("donor")
    p_same = _make_compiled("same")
    p_empty = _make_compiled("empty")
    p_added = _make_compiled("added")
    p_removed = _make_compiled("removed")
    p_reshaped = _make_compiled("reshaped")
    p_retyped = _make_compiled("retyped")
    p_unreg_donor = _make_compiled("unreg_donor")

    def alloc_donor(tensors: dict[str, Any]) -> None:
        tensors["k1"] = torch.zeros((2,), dtype=torch.int32)
        tensors["k2"] = torch.zeros((3, 4), dtype=torch.float16)

    def alloc_same_reordered(tensors: dict[str, Any]) -> None:
        tensors["k2"] = torch.zeros((3, 4), dtype=torch.float16)
        tensors["k1"] = torch.zeros((2,), dtype=torch.int32)

    def alloc_added(tensors: dict[str, Any]) -> None:
        alloc_donor(tensors)
        tensors["k3"] = torch.zeros((5,), dtype=torch.uint8)

    def alloc_removed(tensors: dict[str, Any]) -> None:
        tensors["k1"] = torch.zeros((2,), dtype=torch.int32)

    def alloc_reshaped(tensors: dict[str, Any]) -> None:
        tensors["k1"] = torch.zeros((4,), dtype=torch.int32)
        tensors["k2"] = torch.zeros((3, 4), dtype=torch.float16)

    def alloc_retyped(tensors: dict[str, Any]) -> None:
        tensors["k1"] = torch.zeros((2,), dtype=torch.int32)
        tensors["k2"] = torch.zeros((3, 4), dtype=torch.float32)

    dummy_w = _DummySimplerWorker()
    _wire_mocks(
        monkeypatch,
        dummy_w,
        {
            p_donor.output_dir: alloc_donor,
            p_same.output_dir: alloc_same_reordered,
            p_added.output_dir: alloc_added,
            p_removed.output_dir: alloc_removed,
            p_reshaped.output_dir: alloc_reshaped,
            p_retyped.output_dir: alloc_retyped,
            p_unreg_donor.output_dir: alloc_donor,
        },
        {},
    )

    dw = DistributedWorker([p_donor])
    try:
        assert dw.is_fork_shm_layout_compatible(p_donor, p_same) is True
        assert dw.is_fork_shm_layout_compatible(p_donor, p_empty) is True
        assert dw.is_fork_shm_layout_compatible(p_unreg_donor, p_empty) is True

        assert dw.is_fork_shm_layout_compatible(p_donor, p_added) is False
        assert dw.is_fork_shm_layout_compatible(p_donor, p_removed) is False
        assert dw.is_fork_shm_layout_compatible(p_donor, p_reshaped) is False
        assert dw.is_fork_shm_layout_compatible(p_donor, p_retyped) is False
        assert dw.is_fork_shm_layout_compatible(p_unreg_donor, p_same) is False

        dw._states[p_donor]["_unregistering"] = True
        try:
            assert dw.is_fork_shm_layout_compatible(p_donor, p_same) is False
            assert dw.is_fork_shm_layout_compatible(p_donor, p_empty) is True
        finally:
            dw._states[p_donor].pop("_unregistering", None)
    finally:
        dw.close()


def test_replace_program_mismatch_diffs_preserve_live_state(monkeypatch: pytest.MonkeyPatch) -> None:
    p0 = _make_compiled("p0")
    p_added = _make_compiled("p_added")
    p_removed = _make_compiled("p_removed")
    p_reshaped = _make_compiled("p_reshaped")
    p_retyped = _make_compiled("p_retyped")
    p_unreg_donor = _make_compiled("p_unreg_donor")

    def alloc_base(tensors: dict[str, Any]) -> None:
        tensors["a"] = torch.zeros((2,), dtype=torch.int32)
        tensors["b"] = torch.zeros((4,), dtype=torch.float16)

    def alloc_added(tensors: dict[str, Any]) -> None:
        alloc_base(tensors)
        tensors["extra"] = torch.zeros((8,), dtype=torch.float32)

    def alloc_removed(tensors: dict[str, Any]) -> None:
        tensors["a"] = torch.zeros((2,), dtype=torch.int32)

    def alloc_reshaped(tensors: dict[str, Any]) -> None:
        tensors["a"] = torch.zeros((6,), dtype=torch.int32)
        tensors["b"] = torch.zeros((4,), dtype=torch.float16)

    def alloc_retyped(tensors: dict[str, Any]) -> None:
        tensors["a"] = torch.zeros((2,), dtype=torch.int32)
        tensors["b"] = torch.zeros((4,), dtype=torch.float32)

    dummy_w = _DummySimplerWorker()
    _wire_mocks(
        monkeypatch,
        dummy_w,
        {
            p0.output_dir: alloc_base,
            p_added.output_dir: alloc_added,
            p_removed.output_dir: alloc_removed,
            p_reshaped.output_dir: alloc_reshaped,
            p_retyped.output_dir: alloc_retyped,
        },
        {},
    )

    dw = DistributedWorker([p0])
    try:
        orig_frames = dw._states[p0]["base_tensor_frames"]
        orig_layout = dw._states[p0]["base_tensor_layout"]
        orig_registered = len(dummy_w.registered)

        with pytest.raises(RuntimeError, match=r"added 'extra': got \(\(8,\), torch\.float32\)"):
            dw.replace_program(p0, p_added, unregister_old=True)

        with pytest.raises(RuntimeError, match=r"removed 'b': expected \(\(4,\), torch\.float16\)"):
            dw.replace_program(p0, p_removed, unregister_old=True)

        with pytest.raises(
            RuntimeError,
            match=r"'a': expected \(\(2,\), torch\.int32\), got \(\(6,\), torch\.int32\)",
        ):
            dw.replace_program(p0, p_reshaped, unregister_old=True)

        with pytest.raises(
            RuntimeError,
            match=r"'b': expected \(\(4,\), torch\.float16\), got \(\(4,\), torch\.float32\)",
        ):
            dw.replace_program(p0, p_retyped, unregister_old=True)

        with pytest.raises(RuntimeError, match="not registered"):
            dw.replace_program(p_unreg_donor, p_added, unregister_old=True)

        dw._states[p0]["_unregistering"] = True
        try:
            with pytest.raises(RuntimeError, match="incomplete unregister"):
                dw.register_program(p_added, reuse_base_tensors_from=p0)
        finally:
            dw._states[p0].pop("_unregistering", None)

        assert list(dw._states.keys()) == [p0]
        assert dw._states[p0]["base_tensor_frames"] is orig_frames
        assert dw._states[p0]["base_tensor_layout"] is orig_layout
        assert len(dummy_w.registered) == orig_registered
        assert dummy_w.unregistered == []
    finally:
        dw.close()


def test_unregister_and_replace_evict_descriptor_caches_synchronously(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p0 = _make_compiled("p0", param_infos=[_fake_param("x0")])
    p1 = _make_compiled("p1", param_infos=[_fake_param("x1")])
    p2 = _make_compiled("p2", param_infos=[_fake_param("x2")])
    dummy_w = _DummySimplerWorker()
    _wire_mocks(monkeypatch, dummy_w, {}, {})

    dw = DistributedWorker([p0, p1])
    try:
        keys_p0 = _seed_descriptor_caches(dw, p0)
        keys_p1 = _seed_descriptor_caches(dw, p1)
        assert set(dw._bound_host_views) == set(keys_p0 + keys_p1)
        assert set(dw._validated_shards) == set(keys_p0 + keys_p1)

        # Direct unregister evicts both caches for p0 only; p1 stays intact.
        assert dw.unregister_program(p0) is True
        assert set(dw._bound_host_views) == set(keys_p1)
        assert set(dw._validated_shards) == set(keys_p1)

        # replace_program(..., unregister_old=True) evicts p1's entries while keeping p2's intact.
        dw.replace_program(p1, p2, unregister_old=True)
        assert not dw._bound_host_views
        assert not dw._validated_shards

        keys_p2 = _seed_descriptor_caches(dw, p2)
        assert set(dw._bound_host_views) == set(keys_p2)
        assert set(dw._validated_shards) == set(keys_p2)
    finally:
        dw.close()


def test_repeated_replace_and_rollback_cycles_leave_no_stale_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def alloc_common(tensors: dict[str, Any]) -> None:
        tensors["scratch"] = torch.zeros((2,), dtype=torch.int32)

    def alloc_bad(tensors: dict[str, Any]) -> None:
        tensors["scratch"] = torch.zeros((8,), dtype=torch.int32)

    programs = [_make_compiled(f"v{i}", param_infos=[_fake_param(f"arg_{i}")]) for i in range(4)]
    bad_candidate = _make_compiled("bad", param_infos=[_fake_param("arg_bad")])
    alloc_map: dict[Path, Callable[..., Any]] = {p.output_dir: alloc_common for p in programs}
    alloc_map[bad_candidate.output_dir] = alloc_bad
    entry_attrs = {p.output_dir: {"_has_internal_domains": True} for p in programs}
    entry_attrs[bad_candidate.output_dir] = {"_has_internal_domains": True}
    sub_map = {p.output_dir: {"sub0": lambda args: None} for p in programs}
    sub_map[bad_candidate.output_dir] = {"sub0": lambda args: None}

    dummy_w = _DummySimplerWorker()
    _wire_mocks(monkeypatch, dummy_w, alloc_map, sub_map, entry_attrs_map=entry_attrs)

    dw = DistributedWorker([programs[0]], persistent=True)
    try:
        current = programs[0]
        seen_prefixes: set[str] = set()
        for next_prog in (*programs[1:], programs[0]):
            old_prefix = dw._states[current]["domain_prefix"]
            seen_prefixes.add(old_prefix)
            dw._ready_domain_prefixes.add(old_prefix)
            old_keys = _seed_descriptor_caches(dw, current)
            assert set(dw._bound_host_views) == set(old_keys)
            assert set(dw._validated_shards) == set(old_keys)

            # A failing candidate must leave the live program, caches, and ready prefix untouched.
            with pytest.raises(
                RuntimeError,
                match=r"'scratch': expected \(\(2,\), torch\.int32\), got \(\(8,\), torch\.int32\)",
            ):
                dw.replace_program(current, bad_candidate, unregister_old=True)
            assert list(dw._states) == [current]
            assert old_prefix in dw._ready_domain_prefixes
            assert set(dw._bound_host_views) == set(old_keys)
            assert set(dw._validated_shards) == set(old_keys)

            # Successful replacement retires old handles, prefix, and both descriptor caches.
            dw.replace_program(current, next_prog, unregister_old=True)
            assert list(dw._states) == [next_prog]
            assert old_prefix not in dw._ready_domain_prefixes
            assert not dw._bound_host_views
            assert not dw._validated_shards
            current = next_prog

        # Every replacement cycle minted a distinct prefix and reclaimed every retired callable handle.
        seen_prefixes.add(dw._states[current]["domain_prefix"])
        assert len(seen_prefixes) == len(programs) + 1
        live_handles = {
            h.id
            for state in dw._states.values()
            for cid_map in (state["chip_cids"], state["sub_ids"])
            for h in cid_map.values()
        }
        assert len(live_handles) == 2
        assert len(dummy_w.registered) - len(dummy_w.unregistered) == 2
        assert dw._multi_program is False
        assert dw._compiled is current
    finally:
        dw.close()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
