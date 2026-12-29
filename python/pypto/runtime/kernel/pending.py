# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Python owner retention around Simpler's GIL-free prepared submissions."""

import importlib
import threading
from collections.abc import Callable
from typing import Any

from .callable import KernelRegistration
from .capture import CaptureResources
from .session import DeferredStream


class PendingTicket:
    """Retain external owners until Simpler proves safe retirement.

    Register this ticket before preparation. An enqueue exception can occur
    after native consumption starts; cancellation alone is not a cleanup proof.
    """

    def __init__(
        self,
        registration: KernelRegistration,
        *,
        enqueue: Callable[["PendingTicket"], None],
        synchronize: Callable[[], None],
        release: Callable[[], None],
        owners: tuple[Any, ...],
    ) -> None:
        self.registration = registration
        self.submission: Any = None
        self.capture: CaptureResources | None = None
        self.framework_stream: DeferredStream | None = None
        self._enqueue_error: BaseException | None = None
        self._enqueue: Callable[[PendingTicket], None] | None = enqueue
        self._synchronize: Callable[[], None] | None = synchronize
        self._release: Callable[[], None] | None = release
        self._owners = owners
        self._retire_lock = threading.Lock()
        self._enqueued = False
        self.retired = False

    @property
    def framework_owned(self) -> bool:
        return self.framework_stream is not None

    def enqueue(self) -> None:
        if self._enqueued:
            raise RuntimeError("Kernel ticket can only be enqueued once")
        self._enqueued = True
        assert self._enqueue is not None
        try:
            self._enqueue(self)
        except BaseException as error:
            self._enqueue_error = error
            try:
                self._cancel()
            except BaseException as cleanup_error:
                raise error from cleanup_error
            raise

    def _cancel(self) -> None:
        try:
            if self.submission is not None:
                # False means already consumed/cancelled. Cancellation may
                # also raise after establishing safe retirement.
                if self.capture is None:
                    self.submission.cancel()
                else:
                    # Cancellation does not retire a captured model. Keep native
                    # preparation and external owners for checked graph cleanup.
                    self.capture.native.cancel()
        finally:
            self._release_if_safe()

    def _release_if_safe(self) -> None:
        if self.retired or (self.submission is not None and not self.submission.safe_to_release):
            return
        assert self._release is not None
        self._release()
        if self.capture is not None:
            self.capture.forget()
            self.capture = None
        self._owners = ()
        self._enqueue = None
        self._synchronize = None
        self._release = None
        self.submission = None
        self.framework_stream = None
        self.retired = True

    def _retire(self, timeout: float | None = None, *, poll: bool = False) -> None:
        with self._retire_lock:
            if self.retired:
                return
            try:
                if self.submission is not None:
                    if poll:
                        # Transfer only this execution, never synchronize a later launch.
                        assert self.framework_stream is not None
                        if self.submission._retire_framework():
                            self.framework_stream.pending = True
                    elif self.framework_stream is not None:
                        self.submission._wait_framework(timeout=timeout)
                        self.framework_stream.pending = True
                    else:
                        self.submission.wait(timeout=timeout)
            except BaseException as error:
                try:
                    # Native cleanup can report an error after transferring stream observation.
                    if (
                        self.framework_stream is not None
                        and self.submission is not None
                        and self.submission.safe_to_release
                        and self.submission._native_submission._framework_transferred
                    ):
                        self.framework_stream.pending = True
                    self._release_if_safe()
                except BaseException as cleanup_error:
                    raise error from cleanup_error
                raise
            self._release_if_safe()

    def poll_capture(self) -> bool:
        """Advance completed eager execution without finalizing it during capture.

        Simpler must remove completed warmup from its execution lane before
        capture preparation. Its full wait/finalize can synchronize streams,
        so retain the Python ticket and defer that observation until later.
        """
        if self.retired or self.submission is None:
            return True
        if self.framework_owned:
            return self.submission._retire_framework()
        return self.submission.done

    def done(self) -> bool:
        if self.retired:
            return True
        if self.capture is not None:
            if not self.capture.retained or not self.capture.native._model_destroyed():
                return False
            # Called by admission only outside capture, before the new callback
            # is enqueued. Reclaim prior graph work without waiting for this call.
            self.wait()
            return self.retired
        if self.framework_owned:
            self._retire(poll=True)
            return self.retired
        if self.submission is None or not self.submission.done:
            return False
        try:
            # Physical completion need not make observation/cleanup nonblocking.
            self._retire(timeout=0)
        except TimeoutError:
            if self.retired:
                raise
            return False
        return self.retired

    def _poll_before_wait(self) -> bool:
        # Surface a published callback failure before Torch reports a generic
        # queue error. A failed query alone is not a cleanup proof.
        try:
            return self.done()
        except BaseException as error:
            if not self.retired:
                try:
                    self._retire()
                except BaseException as cleanup_error:
                    if cleanup_error is not error:
                        raise error from cleanup_error
            raise

    def wait(self) -> None:
        if self.retired:
            return
        if self.capture is not None:
            cancelled = self.capture.release()
            try:
                self._retire(timeout=0)
            except BaseException as error:
                refused = importlib.import_module("simpler.task_interface").RunPreparationRefused

                if not (cancelled and self.retired and isinstance(error, refused)):
                    raise
            if self._enqueue_error is not None:
                raise self._enqueue_error
            if not self.retired:
                raise RuntimeError("Kernel capture cleanup is incomplete; owners retained")
            return
        if self.framework_owned and self._poll_before_wait():
            return
        if self.submission is not None and (self.framework_owned or not self.submission.done):
            assert self._synchronize is not None
            try:
                self._synchronize()
            except BaseException as error:
                # A failed native callback makes Torch discard later callbacks.
                # Their unconsumed tokens must be cancelled before waiting.
                try:
                    self._cancel()
                except BaseException as cleanup_error:
                    raise error from cleanup_error
                self._retire()  # Already-consumed work still needs a cleanup proof.
                raise
        self._retire()
        if not self.retired:
            raise RuntimeError("Kernel submission cleanup is incomplete; owners retained")
