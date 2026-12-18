# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Worker-session L2 ``ChipWorker`` lease with periodic rotation and automatic yield.

Manages cross-item single-chip ``ChipWorker`` reuse strictly inside ``tests/st/``
using ``ChipWorker``'s unmodified context manager via :class:`contextlib.ExitStack`.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import Any

from pypto._target import _parse_platform
from pypto.ir.compiled_program import CompiledProgram
from pypto.runtime import ChipWorker, RunConfig, execute_artifact
from pypto.runtime.runner import DfxOptions, _execute_golden_case
from pypto.runtime.worker import _ACTIVE_WORKERS

DEFAULT_LEASE_MAX_DISPATCHES = 64

_ORIG_EXECUTE_ARTIFACT_DIR = execute_artifact.execute_artifact_dir
_ORIG_EXECUTE_GOLDEN_CASE = _execute_golden_case


class WorkerLeaseManager:
    """Owner-thread L2 ``ChipWorker`` lease managed via ``ExitStack``."""

    def __init__(self, *, max_dispatches: int = DEFAULT_LEASE_MAX_DISPATCHES) -> None:
        if max_dispatches < 1:
            raise ValueError(f"max_dispatches must be >= 1, got {max_dispatches}")
        self._max_dispatches = max_dispatches
        self._owner_pid = os.getpid()
        self._owner_tid = threading.get_ident()
        self._stack: ExitStack | None = None
        self._worker: ChipWorker | None = None
        # Hold strong references to registered callables for the current lease
        # window so GC cannot recycle ``id(chip_callable)`` while cached.
        self._live_callables: list[Any] = []
        self._dispatch_count = 0
        self._rotation_count = 0
        self._suppressed_for_item = False

    @property
    def active_worker(self) -> ChipWorker | None:
        return self._worker

    @property
    def dispatch_count(self) -> int:
        return self._dispatch_count

    @property
    def rotation_count(self) -> int:
        return self._rotation_count

    @property
    def live_callable_count(self) -> int:
        return len(self._live_callables)

    def _in_owner_context(self) -> bool:
        return os.getpid() == self._owner_pid and threading.get_ident() == self._owner_tid

    def _can_reuse(self, platform: str, dfx: DfxOptions) -> bool:
        if not self._in_owner_context():
            return False
        if (
            self._suppressed_for_item
            or platform.endswith("sim")
            or dfx.any()
            or any(w is not self._worker for w in _ACTIVE_WORKERS.get())
        ):
            self.evict()
            return False
        return True

    def _ensure_worker(
        self,
        *,
        platform: str,
        device_id: int,
        runtime: str,
        enable_sdma: bool,
        chip_callable: Any,
    ) -> ChipWorker:
        target = (2, platform, device_id, runtime)
        worker = self._worker
        if worker is not None:
            needs_new_reg = id(chip_callable) not in worker._cid_cache
            over_budget = self._dispatch_count >= self._max_dispatches or (
                needs_new_reg and len(worker._cid_cache) >= self._max_dispatches
            )
            capability_ok = (
                worker.initialized and worker._binding == target and (worker._enable_sdma or not enable_sdma)
            )
            if capability_ok and not over_budget:
                return worker
            self._rotation_count += 1
            self.evict()

        backend_type, execution_mode = _parse_platform(platform)
        cfg = RunConfig(
            backend_type=backend_type,
            execution_mode=execution_mode,
            device_id=device_id,
        )
        stack = ExitStack()
        try:
            fresh = stack.enter_context(
                ChipWorker(
                    config=cfg,
                    level=2,
                    runtime=runtime,
                    enable_sdma=enable_sdma,
                )
            )
        except BaseException:
            with suppress(Exception):
                stack.close()
            raise
        self._stack = stack
        self._worker = fresh
        self._dispatch_count = 0
        return fresh

    @contextmanager
    def _dispatch(self) -> Iterator[None]:
        try:
            yield
        except BaseException:
            self.evict()
            raise
        self._dispatch_count += 1

    def execute_artifact_dir(
        self,
        work_dir: Path,
        platform: str,
        device_id: int,
        *,
        dfx: DfxOptions = DfxOptions(),
        validate: bool = False,
    ) -> None:
        """Execute *work_dir* reusing the leased ``ChipWorker`` when eligible."""
        if not self._can_reuse(platform, dfx):
            execute_artifact.execute_artifact_dir(
                work_dir,
                platform,
                device_id,
                dfx=dfx,
                validate=validate,
            )
            return

        chip_callable, runtime_name, enable_sdma = execute_artifact._reconstruct_artifact(work_dir, platform)
        self._ensure_worker(
            platform=platform,
            device_id=device_id,
            runtime=runtime_name,
            enable_sdma=enable_sdma,
            chip_callable=chip_callable,
        )
        self._live_callables.append(chip_callable)
        with self._dispatch():
            execute_artifact._run_on_device(
                work_dir,
                platform,
                device_id,
                chip_callable,
                runtime_name,
                enable_sdma,
                dfx=dfx,
                validate=validate,
            )

    def execute_golden_case(  # noqa: PLR0913
        self,
        work_dir: Path,
        golden_path: Path,
        chip_callable: Any,
        runtime_name: str,
        platform: str,
        device_id: int,
        *,
        dfx: DfxOptions = DfxOptions(),
        enable_sdma: bool = False,
        validate: bool = True,
        actual_out_dir: Path | None = None,
    ) -> None:
        """Execute an inline golden case reusing the leased ``ChipWorker`` when eligible."""
        if not self._can_reuse(platform, dfx):
            _execute_golden_case(
                work_dir,
                golden_path,
                chip_callable,
                runtime_name,
                platform,
                device_id,
                dfx=dfx,
                enable_sdma=enable_sdma,
                validate=validate,
                actual_out_dir=actual_out_dir,
            )
            return

        self._ensure_worker(
            platform=platform,
            device_id=device_id,
            runtime=runtime_name,
            enable_sdma=enable_sdma,
            chip_callable=chip_callable,
        )
        self._live_callables.append(chip_callable)
        with self._dispatch():
            _execute_golden_case(
                work_dir,
                golden_path,
                chip_callable,
                runtime_name,
                platform,
                device_id,
                dfx=dfx,
                enable_sdma=enable_sdma,
                validate=validate,
                actual_out_dir=actual_out_dir,
            )

    def prepare_for_item(self, *, suppress_lease: bool) -> None:
        """Yield before incompatible items or rotate cleanly at item boundaries."""
        if not self._in_owner_context():
            return
        self._suppressed_for_item = suppress_lease
        if suppress_lease:
            self.evict()
        elif self._worker is not None and self._dispatch_count >= self._max_dispatches:
            self._rotation_count += 1
            self.evict()

    def finish_item(self) -> None:
        if self._in_owner_context():
            self._suppressed_for_item = False

    def evict(self) -> None:
        """Close the active ``ExitStack`` (popping ``_ACTIVE_WORKERS``) and release retained callables."""
        if not self._in_owner_context():
            return
        stack = self._stack
        worker = self._worker
        self._stack = None
        self._worker = None
        self._dispatch_count = 0
        try:
            if stack is not None:
                try:
                    stack.close()
                except ValueError:
                    _ACTIVE_WORKERS.set(tuple(w for w in _ACTIVE_WORKERS.get() if w is not worker))
                    if worker is not None:
                        worker.close()
        except Exception:  # noqa: BLE001 — evict must never leave a poisoned worker stranded
            pass
        finally:
            self._live_callables.clear()

    def reset_in_forked_child(self) -> None:
        """Drop inherited parent worker state in a forked child without closing parent FDs."""
        worker = self._worker
        self._stack = None
        self._worker = None
        self._dispatch_count = 0
        self._live_callables.clear()
        if worker is not None:
            finalizer = getattr(worker, "_impl_finalizer", None)
            if finalizer is not None:
                with suppress(Exception):
                    finalizer.detach()
            _ACTIVE_WORKERS.set(tuple(w for w in _ACTIVE_WORKERS.get() if w is not worker))

    def shutdown(self) -> None:
        self._suppressed_for_item = False
        self.evict()


_active_manager: WorkerLeaseManager | None = None


def _reset_after_fork_in_child() -> None:
    global _active_manager  # noqa: PLW0603
    mgr = _active_manager
    _active_manager = None
    if mgr is not None:
        mgr.reset_in_forked_child()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork_in_child)


def install_worker_lease(*, max_dispatches: int = DEFAULT_LEASE_MAX_DISPATCHES) -> WorkerLeaseManager:
    """Install (or replace) the worker-session ``ChipWorker`` lease manager."""
    global _active_manager  # noqa: PLW0603
    if _active_manager is not None:
        _active_manager.shutdown()
    mgr = WorkerLeaseManager(max_dispatches=max_dispatches)
    _active_manager = mgr
    return mgr


def get_worker_lease() -> WorkerLeaseManager | None:
    """Return the active ``WorkerLeaseManager``, if installed."""
    return _active_manager


@contextmanager
def register_case_with_lease(compiled: CompiledProgram, config: RunConfig) -> Iterator[Callable[..., Any]]:
    """Register once for a sequence of calls, rotating only between cases."""
    mgr = _active_manager
    runtime = compiled.runtime_name
    enable_sdma = bool(compiled.runtime_config.get("enable_sdma", False))
    # Session workers use default capacities. A case that sizes the rings needs
    # its own worker for all its dispatches, even when its device matches.
    if mgr is not None and any(
        value is not None for value in (config.ring_task_window, config.ring_heap, config.ring_dep_pool)
    ):
        mgr.evict()
        mgr = None
    if mgr is None or not mgr._can_reuse(config.platform, config.dfx_options()):
        with ChipWorker(config=config, runtime=runtime, enable_sdma=enable_sdma) as worker:
            with worker.register(compiled) as handle:
                yield handle
        return

    worker = mgr._ensure_worker(
        platform=config.platform,
        device_id=config.device_id,
        runtime=runtime,
        enable_sdma=enable_sdma,
        chip_callable=compiled.chip_callable,
    )
    mgr._live_callables.append(compiled.chip_callable)
    try:
        handle = worker.register(compiled)
    except BaseException:
        mgr.evict()
        raise

    def dispatch(*args: Any, **kwargs: Any) -> Any:
        with mgr._dispatch():
            return handle(*args, **kwargs)

    with handle:
        yield dispatch


def execute_artifact_with_lease(
    work_dir: Path,
    platform: str,
    device_id: int,
    *,
    dfx: DfxOptions = DfxOptions(),
    validate: bool = False,
) -> None:
    """Run *work_dir* through the session worker lease when installed and unpatched."""
    mgr = _active_manager
    if mgr is None or execute_artifact.execute_artifact_dir is not _ORIG_EXECUTE_ARTIFACT_DIR:
        execute_artifact.execute_artifact_dir(
            work_dir,
            platform,
            device_id,
            dfx=dfx,
            validate=validate,
        )
        return
    mgr.execute_artifact_dir(
        work_dir,
        platform,
        device_id,
        dfx=dfx,
        validate=validate,
    )


def execute_golden_case_with_lease(  # noqa: PLR0913
    run_fn: Any,
    work_dir: Path,
    golden_path: Path,
    chip_callable: Any,
    runtime_name: str,
    platform: str,
    device_id: int,
    *,
    dfx: DfxOptions = DfxOptions(),
    enable_sdma: bool = False,
    validate: bool = True,
    actual_out_dir: Path | None = None,
) -> None:
    """Run an inline golden case through the session worker lease when installed and unpatched."""
    mgr = _active_manager
    if mgr is None or run_fn is not _ORIG_EXECUTE_GOLDEN_CASE:
        run_fn(
            work_dir,
            golden_path,
            chip_callable,
            runtime_name,
            platform,
            device_id,
            dfx=dfx,
            enable_sdma=enable_sdma,
            validate=validate,
            actual_out_dir=actual_out_dir,
        )
        return
    mgr.execute_golden_case(
        work_dir,
        golden_path,
        chip_callable,
        runtime_name,
        platform,
        device_id,
        dfx=dfx,
        enable_sdma=enable_sdma,
        validate=validate,
        actual_out_dir=actual_out_dir,
    )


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
        _active_manager.evict()


def shutdown_worker_lease() -> None:
    """Close any leased ``ChipWorker`` and clear the active manager."""
    global _active_manager  # noqa: PLW0603
    mgr = _active_manager
    _active_manager = None
    if mgr is not None:
        mgr.shutdown()
