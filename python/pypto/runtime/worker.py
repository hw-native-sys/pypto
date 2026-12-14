# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L2 :class:`ChipWorker` — the single-chip concrete runtime handle.

Inside a ``with ChipWorker(...) as _:`` block, calls to ``CompiledProgram(...)``
reuse the active worker instead of creating a fresh one. Outside such a block,
behavior is unchanged from one-shot construction in
:func:`pypto.runtime.device_runner._execute_on_device`.

For explicit dispatch (no ``ContextVar`` discovery), call
:meth:`ChipWorker.run` directly, or pre-register with :meth:`ChipWorker.register`
and call the returned :class:`RegistrationHandle`.

Example — implicit reuse::

    from pypto.runtime import ChipWorker, ExecutionMode, RunConfig

    with ChipWorker(config=RunConfig(execution_mode=ExecutionMode.ONBOARD)):
        out1 = Add(*tensors1)   # uses active ChipWorker
        out2 = Mul(*tensors2)   # reuses same ChipWorker
    # close() runs once on exit

Example — explicit dispatch::

    w = ChipWorker(config=RunConfig(execution_mode=ExecutionMode.ONBOARD))
    try:
        out = w.run(compiled_add, a, b)
        h = w.register(compiled_mul)        # pre-register hot path
        for _ in range(1000):
            h(a, b, out)
    finally:
        w.close()
"""

from __future__ import annotations

import contextvars
import ctypes
import threading
import weakref
from contextlib import suppress
from typing import TYPE_CHECKING, Any, Protocol

from pypto._target import ExecutionMode
from pypto.backend import BackendType
from pypto.ir.param_info import collect_output_values
from pypto.pypto_core.passes import RuntimeKind, runtime_kind_to_name

from .runner import RunConfig, _dfx_executions
from .runtime_base import Worker, allocate_simpler_buffer, release_simpler_buffer

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from pypto.ir.compiled_program import CallArg, CompiledProgram

    from .device_tensor import DeviceTensor

# ``simpler`` is loaded lazily on first ``ChipWorker(...)`` instantiation,
# matching the pattern used by ``device_runner.py`` (imported via lazy
# ``from .device_runner import ...`` inside function bodies). Eager loading
# would make ``simpler`` a hard import-time dependency of ``pypto.runtime`` and
# break unit-test environments that do not install simpler.
_SimplerWorker: type | None = None
_SimplerCallConfig: type | None = None


def _get_simpler_worker_cls() -> type:
    global _SimplerWorker  # noqa: PLW0603 - module-level cache that tests patch directly
    if _SimplerWorker is None:
        from .task_interface import (  # noqa: PLC0415
            Worker as _W,
        )

        _SimplerWorker = _W
    assert _SimplerWorker is not None
    return _SimplerWorker


def _get_simpler_call_config_cls() -> type:
    global _SimplerCallConfig  # noqa: PLW0603 - module-level cache that tests patch directly
    if _SimplerCallConfig is None:
        from .task_interface import (  # noqa: PLC0415
            CallConfig as _CC,
        )

        _SimplerCallConfig = _CC
    assert _SimplerCallConfig is not None
    return _SimplerCallConfig


# Stack of active ChipWorkers (most-recent last). ContextVar gives correct
# scoping under nested ``with`` blocks and ``asyncio`` tasks.
_ACTIVE_WORKERS: contextvars.ContextVar[tuple[ChipWorker, ...]] = contextvars.ContextVar(
    "_pypto_active_workers", default=()
)


class SessionWorkerLease(Protocol):
    """Cooperative worker-session lease controller for cross-item L2 worker reuse."""

    def is_leased(self, worker: ChipWorker) -> bool:
        raise NotImplementedError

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
        raise NotImplementedError

    def on_dispatch_succeeded(self, worker: ChipWorker) -> None:
        raise NotImplementedError

    def on_dispatch_failed(self, worker: ChipWorker) -> None:
        raise NotImplementedError

    def evict(self, *, excluding: ChipWorker | None = None) -> None:
        raise NotImplementedError


_session_lease: SessionWorkerLease | None = None


def set_session_worker_lease(lease: SessionWorkerLease | None) -> None:
    """Install or clear the active worker-session lease controller."""
    global _session_lease  # noqa: PLW0603
    _session_lease = lease


def get_session_worker_lease() -> SessionWorkerLease | None:
    """Return the installed worker-session lease controller, if any."""
    return _session_lease


def evict_session_worker_lease(*, excluding: ChipWorker | None = None) -> None:
    """Close and unpublish any active session-leased ChipWorker."""
    lease = _session_lease
    if lease is not None:
        lease.evict(excluding=excluding)


def notify_leased_dispatch_succeeded(worker: ChipWorker) -> None:
    """Notify the session lease controller that *worker* completed a dispatch."""
    lease = _session_lease
    if lease is not None and lease.is_leased(worker):
        lease.on_dispatch_succeeded(worker)


def notify_leased_dispatch_failed(worker: ChipWorker) -> None:
    """Immediately evict *worker* if a dispatch failed on a session-leased lane."""
    lease = _session_lease
    if lease is not None and lease.is_leased(worker):
        lease.on_dispatch_failed(worker)


# Default runtime name — matches the runtime that ``pto_backend`` bakes into
# every generated ``kernel_config.py`` (``RUNTIME_CONFIG["runtime"]``). That is
# the value ``CompiledProgram.runtime_name`` reports and the one the reuse
# lookup in ``device_runner._execute_on_device`` searches for, so a
# default-constructed ``with ChipWorker():`` bind-matches a freshly compiled
# program instead of silently falling through to a one-shot worker. Derived from
# the RuntimeKind enum that compilation selects, so the two cannot drift apart.
_DEFAULT_RUNTIME = runtime_kind_to_name(RuntimeKind.TENSORMAP_AND_RINGBUFFER)


def _close_simpler_worker_best_effort(impl: Any) -> None:
    """Retry terminal simpler cleanup when a wrapper becomes unreachable."""
    try:
        impl.close()
    except BaseException:
        # Finalizers cannot surface cleanup failures.  Simpler keeps cleanup
        # retryable, so this still gives an abandoned construction one final
        # opportunity to drain its native cleanup journal.
        pass


# Serialises device-context opening across threads in one process.
#
# ``simpler_init`` levels CANN's process-global dlog and then opens the device
# context (``rtSetDevice`` inside ``attach_current_thread``), and CANN snapshots
# that global state at context-open time. Two threads opening contexts at once
# can therefore each capture the other's half-applied state.
#
# Measured on a2a3: four concurrent inits in one process fail
# non-deterministically -- ``simpler_init failed with code 507018`` (AICPU init
# stream sync) or ``107000`` (param-invalid), on a different case each time --
# while four separate *processes* doing the same four inits are clean, because
# each owns its CANN globals. Serialising the open makes four-way clean over
# five runs.
#
# Only the open is serialised. Registration, dispatch and close stay concurrent,
# and the open is short enough that concurrency still pays: 19 profiled cases
# across four cards go from 122s (one at a time) to 35s.
_device_init_lock = threading.Lock()


class ChipWorker(Worker):
    """L2 single-chip execution handle, bound to one ``(platform, device_id, runtime)``.

    A ``ChipWorker`` auto-initializes device state in ``__init__`` so that an
    immediate ``with chipworker:`` block can dispatch runs without further
    setup. Construction without entering a ``with`` block also works — call
    :meth:`close` manually when done, or re-enter via ``with`` later.

    Inside a ``with`` block, ``CompiledProgram.__call__`` finds this worker via
    a ``ContextVar`` and reuses its initialized device context instead of
    creating a fresh worker per call.
    Reuse only happens when all four binding fields match and the worker has
    every capability required by the artifact — otherwise the caller either
    falls through to the one-shot path (binding mismatch) or raises (capability
    mismatch on the same device).

    .. note::
       Distinct from ``simpler.worker.ChipWorker`` (the C++ L2 backend handle
       that this class wraps internally via ``self._impl``). pypto users
       interact only with this class; the simpler C++ name is not re-exported
       through ``pypto.runtime.task_interface``.

    Args:
        config: Run configuration providing ``platform`` and ``device_id``.
            Defaults to :class:`RunConfig` defaults.
        level: Hierarchy level. Only ``2`` (single-chip) is currently
            supported on ``ChipWorker``; pass ``level=2`` explicitly or rely
            on the default. L3+ goes through
            :class:`~pypto.runtime.distributed_runner.DistributedWorker`.
        runtime: Runtime implementation name. Must match the runtime the
            program is compiled against; otherwise reuse silently falls
            through to the one-shot path. Defaults to
            ``"tensormap_and_ringbuffer"``.
        enable_sdma: Whether the underlying runtime worker provisions the SDMA
            workspace required by prefetch artifacts. Defaults to ``False``.
        auto_init: If ``True``, call :meth:`init` from ``__init__``. Default
            is ``True``.
    """

    def __init__(
        self,
        config: RunConfig | None = None,
        *,
        level: int = 2,
        runtime: str = _DEFAULT_RUNTIME,
        enable_sdma: bool = False,
        auto_init: bool | None = None,
    ) -> None:
        if level != 2:
            raise ValueError(
                f"ChipWorker only supports level=2; got level={level}. "
                f"L3+ runtimes go through DistributedWorker."
            )

        super().__init__()  # initialize Worker ABC state (_owned_tensors)

        self._config = config or RunConfig()
        self._level = level
        self._runtime = runtime
        self._enable_sdma = bool(enable_sdma)
        self._token: contextvars.Token[tuple[ChipWorker, ...]] | None = None
        # Simpler's owner-side memory API now returns Buffer objects, while
        # PyPTO intentionally keeps its public raw-pointer surface stable.
        self._device_buffers: dict[tuple[int, int], Any] = {}

        self._impl = self._new_impl()
        # ``auto_init=True`` can raise from __init__.  If both startup and its
        # immediate cleanup fail, callers never receive the wrapper and cannot
        # call close() themselves.  Keep an impl-only finalizer armed until a
        # successful close so that unreachable wrappers retry that journal.
        self._impl_finalizer = weakref.finalize(self, _close_simpler_worker_best_effort, self._impl)
        self._impl_close_pending = False
        self._impl_needs_rebuild = False
        self._initialized = False
        # Maps id(chip_callable) -> handle returned by simpler Worker.register()
        # (an opaque ``CallableHandle`` since runtime #891; typed ``Any`` to
        # avoid a hard import of the simpler type). Simpler's L2 ABI requires
        # every ChipCallable to be registered before dispatch (see runtime PR
        # #710); we cache per-callable handles so repeated runs of the same
        # compiled program inside one `with ChipWorker:` block re-use the same
        # registration.
        self._cid_cache: dict[int, Any] = {}
        # Retain strong references to registered callables for the worker's
        # lifetime so GC cannot recycle ``id(chip_callable)`` while cached.
        self._registered_callables: list[Any] = []
        # Live RegistrationHandles, so close() can mark them closed
        # synchronously. Weak refs so handles GC'd before close() don't
        # keep the dict alive forever.
        self._handles: weakref.WeakSet[RegistrationHandle] = weakref.WeakSet()

        if auto_init is None:
            auto_init = True
        if auto_init:
            try:
                self.init()
            except BaseException:
                # __init__ is about to abandon the wrapper, so callers cannot
                # drive Simpler's retryable cleanup themselves.  Retry once
                # synchronously; if it is still pending, the impl-only
                # finalizer above remains armed for eventual reclamation.
                if self._impl_close_pending:
                    with suppress(BaseException):
                        self.close()
                raise

    def _new_impl(self) -> Any:
        """Construct a fresh simpler Worker for this immutable binding."""
        impl = _get_simpler_worker_cls()(
            level=self._level,
            device_id=self._config.device_id,
            platform=self._config.platform,
            runtime=self._runtime,
            enable_sdma=self._enable_sdma,
        )
        from .tensor_arg import bind_tensor_arg_owner  # noqa: PLC0415

        bind_tensor_arg_owner(impl, self)
        return impl

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def init(self) -> None:
        """Initialize device state. Idempotent — a second call is a no-op."""
        if self._initialized:
            return
        evict_session_worker_lease(excluding=self)
        if self._impl_close_pending:
            raise RuntimeError(
                "ChipWorker.init() cannot reuse a simpler Worker whose close() failed; "
                "call ChipWorker.close() again to finish cleanup first."
            )
        # simpler Worker.close() is terminal. Preserve PyPTO's documented
        # close→init contract by creating a new backend object after the prior
        # one has closed successfully.
        if self._impl_needs_rebuild:
            self._impl = self._new_impl()
            self._impl_finalizer = weakref.finalize(self, _close_simpler_worker_best_effort, self._impl)
            self._impl_needs_rebuild = False
        # Prewarm the prebuilt runtime-arena cache so the first run() hits it
        # instead of paying the ~800ms cold build inside a (usually timed)
        # dispatch. Only ring sizing keys the cache, and dispatch takes its ring
        # sizing from the *per-call* RunConfig (``_dispatch``) — never from this
        # worker's ``_config`` — so a bare CallConfig is what an unsized dispatch
        # resolves to (runtime_env 0 -> the runtime's compile-time default).
        # Transcribing ``_config``'s rings here would instead build an arena no
        # dispatch asks for. A per-call RunConfig that sizes the rings differently
        # rebuilds once, as before. No-op without a prebuilt arena.
        from ._execution_mode import claim_program_mode  # noqa: PLC0415

        claim_program_mode()
        try:
            with _device_init_lock:
                self._impl.init(prewarm_config=_get_simpler_call_config_cls()())
        except BaseException:
            # Simpler marks a partially failed startup terminal. Drive its
            # retryable cleanup immediately; if cleanup itself fails, retain
            # this exact impl so a later close() can replay its journal.
            try:
                self._impl.close()
            except BaseException:
                self._impl_close_pending = True
            else:
                self._impl_finalizer.detach()
                self._impl_needs_rebuild = True
            raise
        self._initialized = True

    def close(self) -> None:
        """Release device state. Idempotent; a later :meth:`init` uses a new backend."""
        if not self._initialized and not self._impl_close_pending:
            return
        if self._initialized:
            self._impl.check_exports_retired()
            # Auto-free tracked DeviceTensors while public memory ops are still
            # admitted. Any failed free is logged by the shared helper and the
            # backend's own close journal remains the final reclamation owner.
            self._close_owned_tensors()
            # Explicit unregister is best-effort. Simpler.close() owns the full
            # registry teardown; retain the cache until close succeeds so a
            # failed close never looks like completed cleanup in PyPTO state.
            for cid in self._cid_cache.values():
                with suppress(Exception):
                    self._impl.unregister(cid)
            for handle in list(self._handles):
                handle._mark_closed()
            self._initialized = False
            self._impl_close_pending = True

        try:
            self._impl.close()
        except BaseException:
            # Simpler close is terminal but retryable: keep the impl, Buffer
            # map, and registration cache intact so the same cleanup journal
            # can be driven again.
            raise
        self._impl_close_pending = False
        self._impl_needs_rebuild = True
        self._impl_finalizer.detach()
        self._owned_tensors.clear()
        self._cid_cache.clear()
        self._registered_callables.clear()
        self._handles.clear()
        self._device_buffers.clear()

    # ------------------------------------------------------------------
    # Device memory primitives (forwarded to the underlying chip worker)
    #
    # All methods require an active init(). ``worker_id`` is kept as a keyword
    # for forward compatibility with L3, even though ChipWorker currently only
    # supports level=2 with worker_id=0.
    # ------------------------------------------------------------------

    def _require_initialized(self, op: str) -> None:
        if not self._initialized:
            raise RuntimeError(
                f"ChipWorker.{op}() requires an initialized ChipWorker. "
                f"Use `with chipworker:` or call `chipworker.init()` first."
            )

    def _require_ready(self, op: str) -> None:
        # Worker ABC hook: device-memory ops need an initialized ChipWorker.
        self._require_initialized(op)

    @staticmethod
    def _require_local_worker_id(worker_id: int, op: str) -> None:
        if worker_id != 0:
            raise ValueError(f"ChipWorker.{op}() only supports worker_id=0, got {worker_id}")

    def alloc_tensor(
        self,
        shape: Sequence[int],
        dtype: torch.dtype,
        *,
        init: torch.Tensor | None = None,
        worker_id: int = 0,
        exportable: bool = False,
    ) -> DeviceTensor:
        """Allocate a pointer-backed tensor on this in-process chip."""
        return self._alloc_pointer_tensor(shape, dtype, init=init, worker_id=worker_id, exportable=exportable)

    def malloc(self, nbytes: int, *, worker_id: int = 0, exportable: bool = False) -> int:
        """Allocate ``nbytes`` of device memory; returns an opaque pointer.

        The returned pointer lives in *worker_id*'s address space.  Pair every
        ``malloc()`` with a matching :meth:`free` before this ChipWorker is
        closed, otherwise the device memory is leaked. exportable=True requests onboard VMM
        storage; external consumer leases must retire before free() or close().
        """
        self._require_initialized("malloc")
        self._require_local_worker_id(worker_id, "malloc")
        if type(nbytes) is not int or nbytes <= 0:
            raise ValueError(f"nbytes must be a positive int, got {nbytes!r}")
        handle = allocate_simpler_buffer(self._impl, nbytes, exportable=exportable)
        try:
            ptr = int(handle.base)
        except (AttributeError, TypeError, ValueError) as e:
            with suppress(Exception):
                release_simpler_buffer(self._impl, handle)
            raise TypeError("simpler device allocation must return a Buffer with an integer base") from e
        if ptr <= 0:
            with suppress(Exception):
                release_simpler_buffer(self._impl, handle)
            raise ValueError(f"simpler device allocation returned an invalid Buffer base {ptr!r}")
        self._device_buffers[(worker_id, ptr)] = handle
        return ptr

    def _device_buffer(self, ptr: int, worker_id: int, op: str) -> Any:
        self._require_local_worker_id(worker_id, op)
        try:
            return self._device_buffers[(worker_id, ptr)]
        except KeyError as e:
            raise ValueError(
                f"ChipWorker.{op}() requires the allocation base returned by "
                f"this ChipWorker.malloc(..., worker_id={worker_id}); got 0x{ptr:x}. "
                "PyPTO cannot safely reconstruct an owner Buffer for an interior pointer."
            ) from e

    def _buffer_for_ptr(self, ptr: int, *, worker_id: int = 0) -> Any:
        return self._device_buffer(ptr, worker_id, "alloc_tensor")

    def free(self, ptr: int, *, worker_id: int = 0) -> None:
        """Release a pointer previously returned by :meth:`malloc`."""
        self._require_initialized("free")
        handle = self._device_buffer(ptr, worker_id, "free")
        release_simpler_buffer(self._impl, handle)
        # Retain the owner handle until cleanup succeeds. Simpler keeps a
        # cleanup-only identity after partial VMM release; retrying free does
        # not authorize the retired Buffer for computation or copying.
        del self._device_buffers[(worker_id, ptr)]

    def copy_to(
        self,
        dst_dev_ptr: int,
        src_host_ptr: int,
        nbytes: int,
        *,
        worker_id: int = 0,
    ) -> None:
        """H2D copy: ``nbytes`` bytes from host *src_host_ptr* to device *dst_dev_ptr*.

        *src_host_ptr* is typically obtained from ``host_tensor.data_ptr()``;
        the caller is responsible for keeping the host tensor alive until
        this call returns.
        """
        self._require_initialized("copy_to")
        dst = self._device_buffer(dst_dev_ptr, worker_id, "copy_to")
        if nbytes <= 0:
            raise ValueError(f"nbytes must be a positive int, got {nbytes!r}")
        src = (ctypes.c_ubyte * nbytes).from_address(src_host_ptr)
        self._impl.copy_to(dst, src)

    def copy_from(
        self,
        dst_host_ptr: int,
        src_dev_ptr: int,
        nbytes: int,
        *,
        worker_id: int = 0,
    ) -> None:
        """D2H copy: ``nbytes`` bytes from device *src_dev_ptr* back to host *dst_host_ptr*."""
        self._require_initialized("copy_from")
        src = self._device_buffer(src_dev_ptr, worker_id, "copy_from")
        if nbytes <= 0:
            raise ValueError(f"nbytes must be a positive int, got {nbytes!r}")
        dst = (ctypes.c_ubyte * nbytes).from_address(dst_host_ptr)
        self._impl.copy_from(dst, src)

    # ``alloc_tensor`` / ``free_tensor`` are inherited from Worker (ABC).
    # L2 uses the default ``_prepare_init`` (a defensive contiguous CPU copy);
    # only ``_require_ready`` is overridden above to require an initialized
    # ChipWorker.

    # ------------------------------------------------------------------
    # Binding accessors
    # ------------------------------------------------------------------

    @property
    def level(self) -> int:
        return self._level

    @property
    def backend_type(self) -> BackendType:
        """Target architecture selected by this worker's configuration."""
        return self._config.backend_type

    @property
    def execution_mode(self) -> ExecutionMode:
        """Simulator or onboard execution."""
        return self._config.execution_mode

    @property
    def platform(self) -> str:
        return self._config.platform

    @property
    def device_id(self) -> int:
        return self._config.device_id

    @property
    def runtime(self) -> str:
        return self._runtime

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def _binding(self) -> tuple[int, str, int, str]:
        return (self._level, self._config.platform, self._config.device_id, self._runtime)

    # ------------------------------------------------------------------
    # Diagnostic counters — direct passthrough to simpler.
    # ------------------------------------------------------------------

    @property
    def aicpu_dlopen_count(self) -> int:
        """Distinct cids the AICPU has dlopened for.

        Useful in tests to verify that ``register`` + repeated ``run`` of the
        same callable does NOT retrigger the AICPU dlopen.
        """
        return self._impl.aicpu_dlopen_count

    @property
    def host_dlopen_count(self) -> int:
        """Host-side orch SO dlopens (host_build_graph variant)."""
        return self._impl.host_dlopen_count

    # ------------------------------------------------------------------
    # Active-Worker discovery (mirrors PassContext.Current pattern)
    # ------------------------------------------------------------------

    @classmethod
    def current(
        cls,
        *,
        level: int,
        platform: str,
        device_id: int,
        runtime: str,
        require_sdma: bool = False,
        allow_session_lease: bool = True,
        callable_id: int | None = None,
    ) -> ChipWorker | None:
        """Return the topmost active ChipWorker matching the binding, or ``None``.

        Used by :func:`pypto.runtime.device_runner._execute_on_device` to
        decide whether to reuse a user-published ChipWorker or fall through
        to constructing a fresh one-shot worker. A matching worker without a
        required SDMA capability raises instead of opening a second worker on
        the same device.
        """
        target = (level, platform, device_id, runtime)
        active_stack = _ACTIVE_WORKERS.get()
        for w in reversed(active_stack):
            if w._binding == target:
                if require_sdma and not w._enable_sdma:
                    raise RuntimeError("active ChipWorker was created without enable_sdma=True")
                return w
        lease = _session_lease
        if allow_session_lease and lease is not None and not active_stack:
            return lease.resolve_current(
                level=level,
                platform=platform,
                device_id=device_id,
                runtime=runtime,
                require_sdma=require_sdma,
                callable_id=callable_id,
            )
        return None

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def _check_binding(self, compiled: CompiledProgram) -> None:
        """Raise on a binding or worker-capability mismatch.

        ``compiled.runtime_name`` triggers ``_compile_and_assemble`` lazily,
        which is acceptable because any subsequent dispatch needs it anyway.
        """
        if compiled.platform != self.platform:
            raise ValueError(
                f"CompiledProgram.platform={compiled.platform!r} does not match "
                f"ChipWorker.platform={self.platform!r}. Compile for the matching "
                "platform, or construct ChipWorker(config=RunConfig("
                "backend_type=compiled.backend_type, execution_mode=compiled.execution_mode))."
            )
        if compiled.runtime_name != self._runtime:
            raise ValueError(
                f"CompiledProgram requires runtime={compiled.runtime_name!r} but "
                f"ChipWorker was constructed with runtime={self._runtime!r}. "
                f"Construct ChipWorker(..., runtime={compiled.runtime_name!r})."
            )
        requires_sdma = bool(compiled.runtime_config.get("enable_sdma", False))
        if requires_sdma and not self._enable_sdma:
            raise RuntimeError("ChipWorker was created without enable_sdma=True")

    def run(
        self,
        compiled: CompiledProgram,
        *args: CallArg,
        config: RunConfig | None = None,
    ) -> Any:
        """Dispatch *compiled* on this ChipWorker explicitly.

        Equivalent to ``compiled(*args, config=config)`` running under
        ``with chipworker:``, but the binding (platform / runtime_name) is
        checked against this ChipWorker up-front rather than relying on
        ``ContextVar`` discovery. Falls through to the same internal
        ``_run_chip`` path, so the cid cache is shared with the implicit path.

        Returns the same shape as ``compiled(...)``: ``None`` for in-place
        calls, a single ``torch.Tensor`` for one-output return-style calls,
        or a tuple of tensors otherwise.

        Raises:
            ValueError: ``compiled.platform`` != ``self.platform`` or
                ``compiled.runtime_name`` != ``self.runtime``.
            RuntimeError: ChipWorker not initialized, or the compiled program
                requires SDMA but this worker was created without it.
        """
        outputs = self._dispatch(compiled, args, config, op="run")
        return outputs

    def _dispatch(
        self,
        compiled: CompiledProgram,
        args: tuple[CallArg, ...],
        config: RunConfig | None,
        *,
        op: str,
    ) -> Any:
        """Dispatch core for :meth:`run`.

        Returns *outputs* following :meth:`run`'s contract (``None`` for
        in-place calls, a single tensor for one-output return-style calls, or
        a tuple otherwise). *op* is the calling method name, used so the
        not-initialized error names the public entry point the caller used.
        """
        self._require_initialized(op)
        self._check_binding(compiled)

        # Import lazily to avoid a cycle: compiled_program imports from
        # pypto.runtime.runner which imports worker for ChipWorker.current.
        from pathlib import Path  # noqa: PLC0415

        rc = config if config is not None else RunConfig()

        dfx_dir: Path | None = None
        if rc.any_dfx_enabled():
            from ._artifact_runtime import runtime_output_directory  # noqa: PLC0415

            dfx_dir = runtime_output_directory(compiled) / "dfx_outputs"
            dfx_dir.mkdir(parents=True, exist_ok=True)

        orch_args, coerced, return_style = compiled._build_orch_args(*args, worker=self._impl)
        cfg = compiled._build_call_config(rc, dfx_dir=dfx_dir)
        previous = _dfx_executions(dfx_dir)
        self._run_chip(compiled.chip_callable, orch_args, cfg)

        if dfx_dir is not None:
            from .runner import _collect_dfx_artifacts  # noqa: PLC0415

            runtime = vars(compiled).get("_artifact_runtime")
            if runtime is None:
                _collect_dfx_artifacts(dfx_dir, self.platform, rc.dfx_options(), previous)
            else:
                _collect_dfx_artifacts(
                    dfx_dir, self.platform, rc.dfx_options(), previous, prebuilt_directory=runtime.directory
                )

        return collect_output_values(coerced, compiled.output_indices, return_style=return_style)

    def register(self, compiled: CompiledProgram) -> RegistrationHandle:
        """Pre-register *compiled* on this ChipWorker. Returns a callable handle.

        Eager registration: triggers ``_compile_and_assemble`` on *compiled*
        and ``simpler.Worker.register`` immediately, so configuration errors
        surface here rather than at first dispatch. The handle reuses the
        ChipWorker's existing cid cache (multiple ``register`` calls for the
        same *compiled* return aliases of the same cid).

        Raises:
            ValueError: Binding mismatch (see :meth:`run`).
            RuntimeError: ChipWorker not initialized, or the compiled program
                requires SDMA but this worker was created without it.
        """
        self._require_initialized("register")
        self._check_binding(compiled)
        cc = compiled.chip_callable  # triggers _compile_and_assemble lazily
        key = id(cc)
        cid = self._cid_cache.get(key)
        if cid is None:
            cid = self._impl.register(cc)
            self._cid_cache[key] = cid
            self._registered_callables.append(cc)
        handle = RegistrationHandle(self, compiled, cid)
        self._handles.add(handle)
        return handle

    # ------------------------------------------------------------------
    # Internal hook for the runner reuse path
    # ------------------------------------------------------------------

    def _run_chip(self, chip_callable: Any, orch_args: Any, cfg: Any) -> None:
        """Dispatch *chip_callable* on the underlying simpler ``Worker``.

        Registers the callable (caching its cid) and runs it. The simpler
        ``Worker.run`` returns ``None`` (per-run timing is read from the
        runtime's ``[STRACE]`` log markers, simpler PR #1177); this method
        returns ``None`` as well.
        """
        if not self._initialized:
            raise RuntimeError("ChipWorker is not initialized; call init() or use `with chipworker:`")
        key = id(chip_callable)
        cid = self._cid_cache.get(key)
        if cid is None:
            cid = self._impl.register(chip_callable)
            self._cid_cache[key] = cid
            self._registered_callables.append(chip_callable)
        self._impl.run(cid, orch_args, cfg)

    # ------------------------------------------------------------------
    # Context manager — publishes ``self`` on the active stack
    # ------------------------------------------------------------------

    def __enter__(self) -> ChipWorker:
        evict_session_worker_lease(excluding=self)
        stack = _ACTIVE_WORKERS.get()
        if any(w._binding == self._binding for w in stack):
            level, platform, device_id, runtime = self._binding
            raise ValueError(
                f"A ChipWorker for (level={level}, platform={platform!r}, "
                f"device_id={device_id}, runtime={runtime!r}) is already "
                f"active in an enclosing scope. Reuse the outer ChipWorker instead of nesting "
                f"a second one with identical binding."
            )
        if not self._initialized:
            self.init()
        self._token = _ACTIVE_WORKERS.set(stack + (self,))
        return self

    def __exit__(self, *_exc: Any) -> None:
        assert self._token is not None
        _ACTIVE_WORKERS.reset(self._token)
        self._token = None
        self.close()


class RegistrationHandle:
    """Bound dispatcher for one ``(Worker, compiled)`` pair.

    Returned by :meth:`Worker.register` (implemented on both
    :class:`ChipWorker` and
    :class:`~pypto.runtime.distributed_runner.DistributedWorker`).

    Three usage styles, all equivalent in steady state:

    Direct call (most common)::

        h = worker.register(compiled)
        h(a, b)
        h.unregister()

    Context manager (auto-release on scope exit)::

        with worker.register(compiled) as h:
            h(a, b)

    Manual control over cid lifetime (rare; cf. benchmarks)::

        h = worker.register(compiled)
        for _ in range(1000):
            h(a, b)
        # h.unregister() optional — Worker.close() releases everything

    Calling a handle after :meth:`unregister` or after the parent
    ``Worker.close()`` raises ``RuntimeError``.

    **cid reuse semantics (L2):** Multiple :meth:`ChipWorker.register` calls
    for the same ``compiled.chip_callable`` return aliases of the same
    underlying cid. :meth:`unregister` only marks the handle closed; it does
    NOT call ``simpler.Worker.unregister``. Real cid release happens once,
    in :meth:`Worker.close`. ``cid`` is informational only.

    **L3 note:** ``DistributedWorker`` doesn't expose a per-callable cid the
    way ChipWorker does (its chip / sub registrations are baked at prepare()
    time). For L3 handles, ``cid`` is ``0``; the dispatch path still routes
    through the orchestrator via ``DistributedWorker.run``.
    """

    __test__ = False  # Not a pytest test class

    def __init__(
        self,
        worker: Worker,
        compiled: Any,
        cid: Any,
    ) -> None:
        # Strong ref to the worker so the handle stays usable across the
        # parent Worker's scope; the worker tracks the handle weakly so this
        # strong ref doesn't outlive close().
        self._worker = worker
        self._compiled = compiled
        self._cid = cid
        self._closed = False

    @property
    def cid(self) -> Any:
        return self._cid

    @property
    def compiled(self) -> Any:
        return self._compiled

    @property
    def closed(self) -> bool:
        return self._closed

    def __call__(self, *args: Any, config: RunConfig | None = None) -> Any:
        """Dispatch the bound compiled program on the bound worker.

        Delegates to :meth:`Worker.run`. Same return contract.
        """
        if self._closed:
            raise RuntimeError(
                "RegistrationHandle has been unregistered (or its parent Worker was closed). "
                "Re-register via worker.register(compiled) to get a fresh handle."
            )
        return self._worker.run(self._compiled, *args, config=config)

    def unregister(self) -> None:
        """Mark this handle closed. Idempotent.

        Does NOT call ``simpler.Worker.unregister`` — other handle aliases
        for the same cid would silently break. The real reverse-registration
        happens once, in :meth:`Worker.close`.
        """
        self._closed = True

    def _mark_closed(self) -> None:
        """Internal: called by Worker.close() to invalidate the handle."""
        self._closed = True

    def __enter__(self) -> RegistrationHandle:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.unregister()
