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
    """Process-local L2 ``ChipWorker`` lease resolved by ``ChipWorker.current()``.

    ``self._lock`` is strictly a leaf lock guarding in-memory pointer/counter
    transitions; it is never held across ``ChipWorker(...)``, ``init()``, or
    ``close()`` so it cannot invert lock order with ``_device_init_lock``.
    """

    def __init__(self, *, max_dispatches: int = DEFAULT_LEASE_MAX_DISPATCHES) -> None:
        if max_dispatches < 1:
            raise ValueError(f"max_dispatches must be >= 1, got {max_dispatches}")
        self._max_dispatches = max_dispatches
        self._owner_pid = os.getpid()
        self._owner_tid = threading.get_ident()
        self._lock = threading.Lock()
        self._worker: ChipWorker | None = None
        self._dispatch_count = 0
        self._rotation_count = 0
        self._opening = False
        self._evict_after_open = False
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
        simpler_cls = _get_simpler_worker_cls()
        if not isinstance(simpler_cls, type):
            return
        with self._lock:
            if self._patched_simpler_cls is not None:
                return
            original_init = simpler_cls.init
            manager = self

            def _cooperative_init(worker_self: Any, *args: Any, **kwargs: Any) -> Any:
                if os.getpid() == manager._owner_pid:
                    should_evict = False
                    with manager._lock:
                        if not manager._opening or threading.get_ident() != manager._owner_tid:
                            should_evict = (
                                manager._worker is not None and worker_self is not manager._worker._impl
                            )
                            if manager._opening and threading.get_ident() != manager._owner_tid:
                                manager._evict_after_open = True
                    if should_evict:
                        manager.evict(suppress_close_error=True)
                return original_init(worker_self, *args, **kwargs)

            simpler_cls.init = _cooperative_init  # type: ignore[attr-defined]
            self._patched_simpler_cls = simpler_cls
            self._original_simpler_init = original_init

    def _restore_simpler_init_hook(self) -> None:
        with self._lock:
            patched_cls = self._patched_simpler_cls
            original_init = self._original_simpler_init
            self._patched_simpler_cls = None
            self._original_simpler_init = None
        if patched_cls is not None and os.getpid() == self._owner_pid:
            patched_cls.init = original_init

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

        target = (level, platform, device_id, runtime)
        stale_worker: ChipWorker | None = None
        with self._lock:
            if self._suppressed_for_item:
                return None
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
                stale_worker = worker
                self._worker = None
                self._dispatch_count = 0
            self._opening = True
            self._evict_after_open = False

        # Close any rotated worker and open the new worker OUTSIDE self._lock.
        if stale_worker is not None and os.getpid() == self._owner_pid:
            with suppress(BaseException):
                stale_worker.close()

        self._ensure_simpler_init_hook()
        backend_type, execution_mode = _parse_platform(platform)
        cfg = RunConfig(
            backend_type=backend_type,
            execution_mode=execution_mode,
            device_id=device_id,
        )
        try:
            fresh = ChipWorker(
                config=cfg,
                level=level,
                runtime=runtime,
                enable_sdma=require_sdma,
            )
        except BaseException:
            with self._lock:
                self._opening = False
                self._evict_after_open = False
            raise

        discard = False
        with self._lock:
            self._opening = False
            if self._evict_after_open or self._suppressed_for_item:
                self._evict_after_open = False
                discard = True
            else:
                self._worker = fresh
                self._dispatch_count = 0
        if discard:
            with suppress(BaseException):
                fresh.close()
            return None
        return fresh

    def on_dispatch_succeeded(self, worker: ChipWorker) -> None:
        with self._lock:
            if worker is self._worker:
                self._dispatch_count += 1

    def on_dispatch_failed(self, worker: ChipWorker) -> None:
        to_close: ChipWorker | None = None
        with self._lock:
            if worker is self._worker:
                to_close = worker
                self._worker = None
                self._dispatch_count = 0
        if to_close is not None and os.getpid() == self._owner_pid:
            with suppress(BaseException):
                to_close.close()

    def prepare_for_item(self, *, suppress_lease: bool) -> None:
        """Yield before incompatible items or rotate cleanly at item boundaries."""
        if not self._in_owner_context():
            return
        to_close: ChipWorker | None = None
        with self._lock:
            self._suppressed_for_item = suppress_lease
            if suppress_lease and self._worker is not None:
                to_close = self._worker
                self._worker = None
                self._dispatch_count = 0
            elif self._worker is not None and self._dispatch_count >= self._max_dispatches:
                self._rotation_count += 1
                to_close = self._worker
                self._worker = None
                self._dispatch_count = 0
        if to_close is not None and os.getpid() == self._owner_pid:
            with suppress(BaseException):
                to_close.close()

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
        to_close: ChipWorker | None = None
        with self._lock:
            if self._opening and threading.get_ident() == self._owner_tid:
                return
            if self._opening:
                self._evict_after_open = True
            worker = self._worker
            if worker is None or (excluding is not None and worker is excluding):
                return
            to_close = worker
            self._worker = None
            self._dispatch_count = 0
        if to_close is None or os.getpid() != self._owner_pid:
            return
        if suppress_close_error:
            with suppress(BaseException):
                to_close.close()
        else:
            to_close.close()

    def reset_in_forked_child(self) -> None:
        """Drop inherited parent worker state in a forked child without closing parent FDs."""
        self._lock = threading.Lock()
        self._worker = None
        self._dispatch_count = 0
        self._opening = False
        self._evict_after_open = False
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
