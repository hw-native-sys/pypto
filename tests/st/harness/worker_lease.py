# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Worker-session L2 ``ChipWorker`` lease with periodic rotation and automatic yield.

Manages cross-item single-chip ``ChipWorker`` reuse at the pytest worker-session
layer so ``TestRunner`` remains a stateless single-case executor while both
``TestRunner`` and direct ``@pl.jit`` single-card system tests reuse one warm
device context via ``ChipWorker.current()``.
"""

from __future__ import annotations

import os
import threading
from contextlib import suppress
from typing import Any

from pypto._target import _parse_platform
from pypto.runtime import ChipWorker, RunConfig
from pypto.runtime.worker import (
    _get_simpler_worker_cls,
    get_session_worker_lease,
    set_session_worker_lease,
)

DEFAULT_LEASE_MAX_DISPATCHES = 64


class WorkerLeaseManager:
    """Process-local L2 ``ChipWorker`` lease resolved by ``ChipWorker.current()``."""

    def __init__(self, *, max_dispatches: int = DEFAULT_LEASE_MAX_DISPATCHES) -> None:
        if max_dispatches < 1:
            raise ValueError(f"max_dispatches must be >= 1, got {max_dispatches}")
        self._max_dispatches = max_dispatches
        self._owner_pid = os.getpid()
        self._owner_tid = threading.get_ident()
        self._lock = threading.RLock()
        self._worker: ChipWorker | None = None
        self._dispatch_count = 0
        self._rotation_count = 0
        self._opening = False
        self._suppressed_for_item = False
        self._patched_simpler_cls: Any = None
        self._original_simpler_init: Any = None

    @property
    def active_worker(self) -> ChipWorker | None:
        with self._lock:
            return self._worker

    @property
    def dispatch_count(self) -> int:
        with self._lock:
            return self._dispatch_count

    @property
    def rotation_count(self) -> int:
        with self._lock:
            return self._rotation_count

    def is_leased(self, worker: ChipWorker) -> bool:
        with self._lock:
            return self._worker is not None and worker is self._worker

    def _in_owner_context(self) -> bool:
        return os.getpid() == self._owner_pid and threading.get_ident() == self._owner_tid

    def _ensure_simpler_init_hook(self) -> None:
        """Evict the leased worker before any raw ``simpler.worker.Worker.init`` call."""
        if self._patched_simpler_cls is not None:
            return
        simpler_cls = _get_simpler_worker_cls()
        if not isinstance(simpler_cls, type):
            return
        original_init = simpler_cls.init
        manager = self

        def _cooperative_init(worker_self: Any, *args: Any, **kwargs: Any) -> Any:
            if os.getpid() == manager._owner_pid:
                with manager._lock:
                    should_evict = (
                        not manager._opening
                        and manager._worker is not None
                        and worker_self is not manager._worker._impl
                    )
                if should_evict:
                    manager.evict(suppress_close_error=True)
            return original_init(worker_self, *args, **kwargs)

        simpler_cls.init = _cooperative_init  # type: ignore[attr-defined]
        self._patched_simpler_cls = simpler_cls
        self._original_simpler_init = original_init

    def _restore_simpler_init_hook(self) -> None:
        if self._patched_simpler_cls is None or os.getpid() != self._owner_pid:
            self._patched_simpler_cls = None
            self._original_simpler_init = None
            return
        self._patched_simpler_cls.init = self._original_simpler_init
        self._patched_simpler_cls = None
        self._original_simpler_init = None

    def resolve_current(
        self,
        *,
        level: int,
        platform: str,
        device_id: int,
        runtime: str,
        require_sdma: bool = False,
        callable_id: int | None = None,
    ) -> ChipWorker | None:
        if not self._in_owner_context():
            return None
        if level != 2 or platform.endswith("sim"):
            return None

        with self._lock:
            if self._suppressed_for_item:
                return None
            target = (level, platform, device_id, runtime)
            worker = self._worker
            if worker is not None:
                needs_new_registration = callable_id is not None and callable_id not in worker._cid_cache
                over_budget = self._dispatch_count >= self._max_dispatches or (
                    needs_new_registration and len(worker._cid_cache) >= self._max_dispatches
                )
                capability_ok = (
                    worker.initialized
                    and worker._binding == target
                    and (worker._enable_sdma or not require_sdma)
                )
                if capability_ok and not over_budget:
                    return worker
                self._rotation_count += 1
                self.evict(suppress_close_error=True)

            self._ensure_simpler_init_hook()
            backend_type, execution_mode = _parse_platform(platform)
            cfg = RunConfig(
                backend_type=backend_type,
                execution_mode=execution_mode,
                device_id=device_id,
            )
            self._opening = True
            try:
                fresh = ChipWorker(
                    config=cfg,
                    level=level,
                    runtime=runtime,
                    enable_sdma=require_sdma,
                )
            finally:
                self._opening = False
            self._worker = fresh
            self._dispatch_count = 0
            return fresh

    def on_dispatch_succeeded(self, worker: ChipWorker) -> None:
        with self._lock:
            if worker is self._worker:
                self._dispatch_count += 1

    def on_dispatch_failed(self, worker: ChipWorker) -> None:
        with self._lock:
            if worker is self._worker:
                self.evict(suppress_close_error=True)

    def prepare_for_item(self, *, suppress_lease: bool) -> None:
        """Yield before incompatible items or rotate cleanly at item boundaries."""
        if not self._in_owner_context():
            return
        with self._lock:
            self._suppressed_for_item = suppress_lease
            if suppress_lease:
                self.evict(suppress_close_error=True)
            elif self._worker is not None and self._dispatch_count >= self._max_dispatches:
                self._rotation_count += 1
                self.evict(suppress_close_error=True)

    def finish_item(self) -> None:
        if self._in_owner_context():
            with self._lock:
                self._suppressed_for_item = False

    def evict(
        self,
        *,
        excluding: ChipWorker | None = None,
        suppress_close_error: bool = False,
    ) -> None:
        with self._lock:
            if self._opening:
                return
            worker = self._worker
            if worker is None or (excluding is not None and worker is excluding):
                return
            self._worker = None
            self._dispatch_count = 0
        if os.getpid() != self._owner_pid:
            return
        if suppress_close_error:
            with suppress(BaseException):
                worker.close()
        else:
            worker.close()

    def reset_in_forked_child(self) -> None:
        """Drop inherited parent worker state in a forked child without closing parent FDs."""
        self._lock = threading.RLock()
        self._worker = None
        self._dispatch_count = 0
        self._patched_simpler_cls = None
        self._original_simpler_init = None

    def shutdown(self) -> None:
        with self._lock:
            self._suppressed_for_item = False
            self.evict(suppress_close_error=True)
            self._restore_simpler_init_hook()


_active_manager: WorkerLeaseManager | None = None


def _reset_after_fork_in_child() -> None:
    global _active_manager  # noqa: PLW0603
    mgr = _active_manager
    _active_manager = None
    if mgr is not None:
        mgr.reset_in_forked_child()
    if get_session_worker_lease() is mgr:
        set_session_worker_lease(None)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork_in_child)


def install_worker_lease(*, max_dispatches: int = DEFAULT_LEASE_MAX_DISPATCHES) -> WorkerLeaseManager:
    """Install (or replace) the worker-session ``ChipWorker`` lease manager."""
    global _active_manager  # noqa: PLW0603
    if _active_manager is not None:
        _active_manager.shutdown()
    mgr = WorkerLeaseManager(max_dispatches=max_dispatches)
    _active_manager = mgr
    set_session_worker_lease(mgr)
    return mgr


def get_worker_lease() -> WorkerLeaseManager | None:
    """Return the active ``WorkerLeaseManager``, if installed."""
    return _active_manager


def prepare_item_worker_lease(*, suppress_lease: bool) -> None:
    """Prepare the worker lease before a pytest item runs."""
    if _active_manager is not None:
        _active_manager.prepare_for_item(suppress_lease=suppress_lease)


def finish_item_worker_lease() -> None:
    """Clear per-item lease suppression during pytest item teardown."""
    if _active_manager is not None:
        _active_manager.finish_item()


def evict_worker_lease() -> None:
    """Synchronously close any leased ``ChipWorker`` (e.g. before ``os.fork()``)."""
    if _active_manager is not None:
        _active_manager.evict(suppress_close_error=True)


def shutdown_worker_lease() -> None:
    """Close any leased ``ChipWorker`` and uninstall the session lease controller."""
    global _active_manager  # noqa: PLW0603
    mgr = _active_manager
    _active_manager = None
    if mgr is not None:
        mgr.shutdown()
    if get_session_worker_lease() is mgr:
        set_session_worker_lease(None)
