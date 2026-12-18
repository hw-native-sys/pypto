# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""One lazy kernel Worker per process, with shared initialization and registration."""

import itertools
import os
import threading
from collections.abc import Callable, Hashable
from concurrent.futures import Future
from enum import Enum
from types import SimpleNamespace
from typing import Any

from pypto._artifact_contract import ArtifactExecutionMode
from pypto.ir.compiled_artifact import CompiledArtifact
from pypto.runtime._execution_mode import claim_kernel_mode

from .arguments import BorrowedArguments
from .callable import KernelRegistration, artifact_identity
from .capture import CaptureInUseError
from .pending import PendingTicket
from .session import KernelConfig, _BorrowedWorkerSession


class KernelState(Enum):
    UNINITIALIZED = "uninitialized"
    INITIALIZING = "initializing"
    READY = "ready"
    FAILED = "failed"
    CLOSING = "closing"
    CLOSED = "closed"


_generations = itertools.count(1)
_MAX_PENDING_EAGER = 16
_NOT_INITIALIZED = (
    "Kernel execution is not initialized; call pypto.torch.init(...) once in this process "
    "before the first kernel call, outside graph capture"
)


class _ProcessKernelState:
    def __init__(self) -> None:
        self.pid = os.getpid()
        self.generation = next(_generations)
        self.state = KernelState.UNINITIALIZED
        self.config: KernelConfig | None = None
        self._condition = threading.Condition()
        self._initializing_thread: threading.Thread | None = None
        self._closing_thread: threading.Thread | None = None
        self._stop_requested = False
        self._worker: Any = None
        self._failure: BaseException | None = None
        self._registrations: dict[Hashable, KernelRegistration] = {}
        self._specializations: dict[Hashable, KernelRegistration] = {}
        self._preparing: dict[Hashable, Future[KernelRegistration]] = {}
        self._prepare_threads: dict[Hashable, threading.Thread] = {}
        self._submissions: list[Any] = []
        # Capture must advance outstanding eager work without walking the
        # growing list of recorded nodes or changing their retirement order.
        self._warmup_submissions: list[Any] = []
        self._submission_lock = threading.Lock()
        self._bound_inputs: dict[BorrowedArguments, Callable[[], None]] = {}

    def _check_pid(self) -> None:
        if self.pid != os.getpid():
            raise RuntimeError("Kernel state belongs to another PID; use a fresh spawned process")

    def _on_owner_thread(self) -> bool:
        return self._worker is not None and self._worker.on_owner_thread()

    def _require_ready(self) -> None:
        if self.state is not KernelState.READY or self._stop_requested:
            status = (
                "stopping" if self._stop_requested and self.state is KernelState.READY else self.state.value
            )
            raise RuntimeError(f"Kernel Worker is {status}, expected ready") from self._failure

    def ensure_worker(self, config: KernelConfig) -> Any:
        """Initialize for ``pypto.torch.init``; incompatible requests never create another Worker."""
        self._check_pid()
        with self._condition:
            if self._stop_requested:
                raise RuntimeError("Kernel Worker is closing or closed; new initialization is disabled")
            if self.config is not None and self.config != config:
                raise ValueError(
                    f"Kernel Worker configuration conflict: bound {self.config}, requested {config}"
                )
            while self.state is KernelState.INITIALIZING:
                if self._initializing_thread is threading.current_thread() or self._on_owner_thread():
                    raise RuntimeError("Reentrant kernel Worker initialization is not supported")
                self._condition.wait()
            if self.state is KernelState.READY:
                self._require_ready()
                self._worker.check_context()
                return self._worker
            if self.state is not KernelState.UNINITIALIZED:
                self._require_ready()
            claim_kernel_mode()
            self.config = config
            self._initializing_thread = threading.current_thread()
            self.state = KernelState.INITIALIZING
        try:
            self._worker = _BorrowedWorkerSession(config, self)
            self._worker.init(config)
        except BaseException as exc:
            with self._condition:
                self._failure = exc
                self.state = KernelState.FAILED
                self._condition.notify_all()
            raise
        with self._condition:
            if self.state is KernelState.INITIALIZING:
                self.state = KernelState.READY
            self._condition.notify_all()
            if self.state is not KernelState.READY:
                self._require_ready()
            return self._worker

    def require_config(self) -> KernelConfig:
        """Return the configuration bound by ``pypto.torch.init``; kernel calls never initialize."""
        self._check_pid()
        with self._condition:
            while (
                self.state is KernelState.INITIALIZING
                and self._initializing_thread is not threading.current_thread()
                and not self._on_owner_thread()
            ):
                self._condition.wait()
            if self.state is KernelState.UNINITIALIZED and not self._stop_requested:
                raise RuntimeError(_NOT_INITIALIZED)
            self._require_ready()
            if self.config is None:
                raise RuntimeError("Internal error: a ready kernel Worker has no bound configuration")
            return self.config

    def bound_worker(self, config: KernelConfig) -> Any:
        """Return the initialized Worker for a matching configuration without initializing one."""
        bound = self.require_config()
        if bound != config:
            raise ValueError(f"Kernel Worker configuration conflict: bound {bound}, requested {config}")
        with self._condition:
            self._require_ready()
            return self._worker

    def ensure_callable(self, artifact: CompiledArtifact, config: KernelConfig) -> KernelRegistration:
        """Prepare an entire artifact once; concurrent callers share success or failure."""
        self._check_pid()
        artifact.execution_capabilities.require(ArtifactExecutionMode.KERNEL)
        if artifact.platform != config.platform:
            raise ValueError("Kernel artifact platform does not match the Worker configuration")
        worker = self.bound_worker(config)
        worker.check_context()
        if self._on_owner_thread():
            raise RuntimeError("Reentrant kernel callable preparation on the owner thread")
        identity = artifact_identity(artifact)
        with self._condition:
            self._require_ready()
            if identity in self._registrations:
                return self._registrations[identity]
            future = self._preparing.get(identity)
            leader = future is None
            if future is None:
                future = self._preparing[identity] = Future()
                self._prepare_threads[identity] = threading.current_thread()
            elif self._prepare_threads[identity] is threading.current_thread():
                raise RuntimeError("Reentrant prepare of the same kernel callable is not supported")
        if not leader:
            return future.result()
        try:
            artifact.load()
            if artifact.runtime_name != config.runtime:
                raise ValueError("Kernel artifact runtime does not match the Worker configuration")
            callable_ = artifact.chip_callable
            # Simpler mutates its callable registry only after earlier eager
            # runs retire. Serialize fresh registration with submission. The
            # hit path above remains asynchronous and live graph owners survive.
            with self._submission_lock:
                self._drain_eager_locked()
                handle = worker.prepare(callable_)
            registration = KernelRegistration(
                identity, self.pid, self.generation, handle, self, callable_, artifact
            )
            with self._condition:
                self._registrations[identity] = registration
            future.set_result(registration)
            return registration
        except BaseException as exc:
            future.set_exception(exc)
            raise
        finally:
            with self._condition:
                del self._preparing[identity]
                del self._prepare_threads[identity]
                self._condition.notify_all()

    def require_callable(self, artifact: CompiledArtifact, config: KernelConfig) -> KernelRegistration:
        """Look up completed warmup without initializing, loading or registering."""
        self._check_pid()
        identity = artifact_identity(artifact)
        with self._condition:
            if self.state is KernelState.UNINITIALIZED and not self._stop_requested:
                raise RuntimeError(_NOT_INITIALIZED)
            self._require_ready()
            if self.config != config:
                raise ValueError(
                    f"Kernel Worker configuration conflict: bound {self.config}, requested {config}"
                )
            registration = self._registrations.get(identity)
            if registration is not None:
                return registration
            raise RuntimeError("Kernel callable has not been prepared in this Worker")

    def publish_specialization(self, key: Hashable, registration: KernelRegistration) -> None:
        """Retain completed preparation independently of the JIT compilation cache."""
        self._check_pid()
        with self._condition:
            self.require_registration(registration)
            self._specializations[key] = registration

    def find_specialization(self, key: Hashable, config: KernelConfig) -> KernelRegistration | None:
        """Find a prepared specialization only in this live Worker generation."""
        self._check_pid()
        with self._condition:
            self._require_ready()
            if self.config != config:
                raise ValueError(
                    f"Kernel Worker configuration conflict: bound {self.config}, requested {config}"
                )
            registration = self._specializations.get(key)
            if registration is not None:
                self.require_registration(registration)
            return registration

    def require_registration(self, registration: KernelRegistration) -> None:
        self._check_pid()
        with self._condition:
            self._require_ready()
            if (
                registration.owner is not self
                or registration.pid != self.pid
                or registration.generation != self.generation
                or self._registrations.get(registration.identity) is not registration
            ):
                raise RuntimeError("Kernel registration does not belong to this live Worker generation")

    def _fail_admission(self, error: BaseException) -> None:
        """Retain the first observed submission error without interrupting close."""
        with self._condition:
            if self._failure is None:
                self._failure = error
            if self.state is not KernelState.CLOSING:
                self.state = KernelState.FAILED

    def bind_eager_inputs(
        self, registration: KernelRegistration, frame: Any, drop_owners: Callable[[], None]
    ) -> BorrowedArguments:
        """Acquire persistent sources under the same lock as admission and shutdown."""
        self._check_pid()
        with self._submission_lock:
            self.require_registration(registration)
            self._worker.check_context()
            self._worker.check_eager_admission()
            inputs = BorrowedArguments(frame, self._worker.sources, self._worker.device_location)
            self._bound_inputs[inputs] = drop_owners
            return inputs

    def _release_inputs_locked(self, inputs: BorrowedArguments) -> None:
        # A failed release keeps the entry and every external owner for retry.
        inputs.release()
        drop_owners = self._bound_inputs.pop(inputs)
        drop_owners()

    def release_eager_inputs(
        self, inputs: BorrowedArguments, ticket: PendingTicket | None, stream: int
    ) -> None:
        """Drain and revoke a binding once, serialized with admission and shutdown."""
        self._check_pid()
        with self._submission_lock:
            if inputs in self._bound_inputs:
                self._worker.check_context()
                if ticket is not None and not ticket.retired:
                    self._worker.check_drain_stream(stream)
                    self._drain_eager_locked()
                self._release_inputs_locked(inputs)

    def check_eager_admission(self, config: KernelConfig) -> None:
        with self._submission_lock:
            self.bound_worker(config).check_eager_admission()

    def submit(
        self, registration: KernelRegistration, prepare: Callable[[Any], Any], *, capturing: bool = False
    ) -> None:
        """Serialize admission and retain native tickets before any enqueue can fail."""
        self._check_pid()
        with self._submission_lock:
            self.require_registration(registration)
            self._worker.check_context()
            if not capturing:
                self._worker.check_eager_admission()
            try:
                if capturing:
                    self._warmup_submissions = [
                        ticket for ticket in self._warmup_submissions if not ticket.poll_capture()
                    ]
                else:
                    self._submissions = [ticket for ticket in self._submissions if not ticket.done()]
                    self._warmup_submissions = [
                        ticket for ticket in self._submissions if getattr(ticket, "capture", None) is None
                    ]
                    # Bound retained frames even if Torch stops dispatching callbacks.
                    # Only pressure takes the checked blocking path, never graph tickets.
                    if len(self._warmup_submissions) >= _MAX_PENDING_EAGER and self._worker.defer_observation:
                        oldest = self._warmup_submissions[0]
                        self._worker.wait(oldest)
                        self._submissions.remove(oldest)
                        self._warmup_submissions.pop(0)
            except BaseException as exc:
                self._submissions = [
                    ticket for ticket in self._submissions if not getattr(ticket, "retired", False)
                ]
                self._fail_admission(exc)
                raise RuntimeError("Kernel Worker failed after an earlier asynchronous launch error") from exc
            if capturing and self._warmup_submissions:
                # Incomplete eager work is retryable. Keep the Worker ready and
                # let the caller synchronize outside the recording boundary.
                raise RuntimeError("Kernel eager work is still pending; synchronize the NPU before capture")
            ticket = prepare(self._worker)
            self._submissions.append(ticket)
            try:
                ticket.enqueue()
                if not capturing:
                    self._warmup_submissions.append(ticket)
            except BaseException as exc:
                if getattr(ticket, "retired", False):
                    self._submissions.remove(ticket)
                self._fail_admission(exc)
                raise

    def _wait_submissions(self, *, allow_live_captures: bool = False) -> None:
        pending: list[Any] = []
        error = None
        for ticket in self._submissions:
            try:
                self._worker.wait(ticket)
            except BaseException as exc:
                if not getattr(ticket, "retired", False):
                    pending.append(ticket)
                if error is None and not (allow_live_captures and isinstance(exc, CaptureInUseError)):
                    error = exc
        self._submissions = pending
        self._warmup_submissions = [ticket for ticket in pending if getattr(ticket, "capture", None) is None]
        if self._worker is not None and not self._warmup_submissions:
            try:
                self._worker.observe_streams()
            except BaseException as observation_error:
                if error is not None:
                    raise error from observation_error
                raise
        if error is not None:
            raise error

    def _drain_eager_locked(self) -> None:
        # A queued stream join can hide capture from the caller. Refuse before
        # touching any ticket, outside the terminal retirement error handler.
        self._worker.check_eager_admission()
        try:
            self._wait_submissions(allow_live_captures=True)
        except BaseException as exc:
            self._fail_admission(exc)
            raise

    def drain(self) -> None:
        """Wait eager work and reclaim destroyed graphs, retaining live graph owners."""
        self._check_pid()
        with self._submission_lock:
            if self._worker is not None:
                self._worker.check_context()
                self._drain_eager_locked()

    def close(self) -> None:
        """Stop admission, join in-flight operations and finalize on the native owner."""
        self._check_pid()
        with self._condition:
            current = threading.current_thread()
            if self._on_owner_thread():
                raise RuntimeError("Cannot close kernel Worker from its lifecycle owner thread")
            if (self.state is KernelState.INITIALIZING and self._initializing_thread is current) or (
                self.state is KernelState.CLOSING and self._closing_thread is current
            ):
                raise RuntimeError(f"Cannot close kernel Worker while {self.state.value} on this thread")
            if current in self._prepare_threads.values():
                raise RuntimeError("Cannot close kernel Worker from within prepare")
            self._stop_requested = True
            self._condition.notify_all()
            while self.state in (KernelState.INITIALIZING, KernelState.CLOSING):
                self._condition.wait()
            if self.state is KernelState.CLOSED:
                return
            self._closing_thread = current
            self.state = KernelState.CLOSING
            self._condition.notify_all()
            while self._preparing:
                self._condition.wait()
        try:
            with self._submission_lock:
                retirement_error = None
                worker_close_error = None
                try:
                    self._wait_submissions()
                except BaseException as exc:
                    if self._submissions or (self._worker is not None and self._worker.has_pending_streams):
                        raise
                    retirement_error = exc
                # Tickets have retired. Release persistent input leases before closing
                # the session, including bindings whose callers omitted close().
                for inputs in tuple(self._bound_inputs):
                    self._release_inputs_locked(inputs)
                if self._worker is not None:
                    worker_close_error = self._worker.close()
                self._submissions.clear()
        except BaseException as exc:
            with self._condition:
                self._failure = exc
                self.state = KernelState.FAILED
                self._closing_thread = None
                self._condition.notify_all()
            raise
        with self._condition:
            self._specializations.clear()
            self._registrations.clear()
            self._worker = None
            self._failure = None
            self.state = KernelState.CLOSED
            self._closing_thread = None
            self._condition.notify_all()

        if retirement_error is not None:
            raise retirement_error
        if worker_close_error is not None:
            raise worker_close_error

    def retain_shutdown_failure(self, error: BaseException) -> None:
        """Stop admission without touching device resources after unsafe teardown."""
        self._check_pid()
        with self._condition:
            self._stop_requested = True
            if self.state is not KernelState.CLOSED:
                self._failure = error
                self.state = KernelState.FAILED
            self._condition.notify_all()


_process = SimpleNamespace(state=_ProcessKernelState())


def _reset_unused_state_after_fork() -> None:
    # The child is still single-threaded here. Publishing now avoids competing
    # lazy replacements on first use, without acquiring inherited mutexes.
    # Preserve initialized/failed state so lookup rejects inherited resources.
    if _process.state.pid != os.getpid() and _process.state.state is KernelState.UNINITIALIZED:
        _process.state = _ProcessKernelState()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_unused_state_after_fork)


def get_process_kernel_state() -> _ProcessKernelState:
    """Return the process-owned manager shared by all internal kernel consumers."""
    _process.state._check_pid()
    return _process.state
