# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Submit eager kernels at the Torch host-queue boundary using public Worker APIs."""

import importlib
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pypto.runtime.kernel.arguments import BorrowedArguments
    from pypto.runtime.kernel.pending import PendingTicket
    from pypto.runtime.kernel.session import KernelConfig

    from .interop import CallFrame


def _load_native() -> Any:
    try:
        native = importlib.import_module("pypto._torch_npu")
    except ModuleNotFoundError as exc:
        if exc.name != "pypto._torch_npu":
            raise
        raise RuntimeError(
            "Torch kernel initialization requires the optional pypto._torch_npu adapter; "
            "build with PYPTO_BUILD_TORCH_NPU=ON and matching torch/torch_npu/CANN"
        ) from exc
    for name in (
        "check_call",
        "borrow_context",
        "bind_context",
        "framework_alive",
        "retain_until_exit",
        "StorageLease",
    ):
        if not callable(getattr(native, name, None)):
            raise NotImplementedError(f"Torch lifecycle adapter requires {name}; rebuild the adapter")
    if not callable(getattr(native.StorageLease, "native_owner", None)):
        raise NotImplementedError(
            "Torch lifecycle adapter requires StorageLease.native_owner; rebuild the adapter"
        )
    return native


def _check_capture(stream_id: int, device: int, config: "KernelConfig") -> int:
    native = _load_native()
    if not native.check_call(stream_id, device):
        return 0
    if config.any_dfx_enabled():
        raise ValueError("Kernel graph capture requires diagnostics disabled at pypto.torch.init")
    if not all(callable(getattr(native, name, None)) for name in ("capture_model", "recording_on_stream")):
        raise NotImplementedError("Kernel capture requires capture stream queries; rebuild the Torch adapter")
    model = native.capture_model(stream_id, device)
    if type(model) is not int or model <= 0:
        raise RuntimeError("Kernel capture requires a nonzero active ACL model identity")
    return model


def check_eager_call(config: Any) -> bool:
    """Reject capture/device mismatch before specialization or compilation."""
    from pypto.runtime.kernel.context import get_process_kernel_state  # noqa: PLC0415

    from .interop import _load_torch_npu  # noqa: PLC0415

    npu = _load_torch_npu().npu
    device = npu.current_device()
    if device != config.device_id:
        raise ValueError(f"Kernel call device {device} differs from initialized NPU {config.device_id}")
    stream = npu.current_stream(device)
    capturing = bool(_check_capture(stream.stream_id, device, config))
    if not capturing:
        get_process_kernel_state().check_eager_admission(config)
    return capturing


def check_frame(frame: Any, config: Any) -> int:
    from pypto.runtime.kernel.arguments import check_tensor_dtype  # noqa: PLC0415

    if frame.device_index != config.device_id:
        raise ValueError("Kernel call device differs from its initialized Worker device")
    for argument in frame.tensors:
        check_tensor_dtype(argument.tensor.dtype)
        meta = argument.metadata
        if not 1 <= len(meta.shape) <= 5 or any(
            extent <= 0 or extent > 0xFFFFFFFF for extent in (*meta.shape, *meta.strides)
        ):
            raise ValueError("Kernel tensors require rank 1..5 and positive u32 extents/strides")
    return _check_capture(frame.stream.stream_id, frame.device_index, config)


def _submission_adapter() -> Any:
    native = _load_native()
    if not all(callable(getattr(native, name, None)) for name in ("enqueue", "caller_stream")):
        raise NotImplementedError(
            "Torch eager adapter requires native enqueue/caller_stream; rebuild the optional adapter"
        )
    return native


def invoke(artifact: Any, frame: Any, config: Any, *, outer_calendar_hash: int = 0) -> Any:
    """Register a shared artifact, retain a ticket, then enqueue without waiting."""
    from pypto.runtime.kernel.arguments import BorrowedArguments  # noqa: PLC0415
    from pypto.runtime.kernel.capture import CaptureResources  # noqa: PLC0415
    from pypto.runtime.kernel.context import get_process_kernel_state  # noqa: PLC0415
    from pypto.runtime.kernel.pending import PendingTicket  # noqa: PLC0415
    from pypto.runtime.kernel.session import make_call_config  # noqa: PLC0415

    capturing = check_frame(frame, config)
    state = get_process_kernel_state()
    native = _submission_adapter()
    registration = (
        state.require_callable(artifact, config) if capturing else state.ensure_callable(artifact, config)
    )

    def prepare(session: Any) -> PendingTicket:
        caller_stream = native.caller_stream(frame.stream.stream_id, frame.device_index)
        if type(caller_stream) is not int or caller_stream <= 0:
            raise ValueError("Kernel submission requires a nonzero RTS stream handle")
        if capturing:
            # Simpler accepts a shared destruction notice only on its original
            # recording stream. Reject a joined stream before acquiring leases
            # or creating a ticket, so ordinary admission remains available.
            anchor = session.capture_anchors.get(capturing)
            if anchor is not None and anchor.stream != caller_stream and not anchor.native._model_destroyed():
                raise ValueError("Record PyPTO calls for one graph on a single NPU stream")
        output_prefix = session.next_dfx_output_dir(config)
        call_config = make_call_config(
            config,
            session._api.CallConfig,
            output_prefix=output_prefix,
            outer_calendar_hash=outer_calendar_hash,
        )
        tensors = [arg.tensor for arg in frame.tensors]
        arguments = BorrowedArguments(frame, session.sources, session.device_location)

        def enqueue(ticket: PendingTicket) -> None:
            session.check_context()
            ticket.submission = session.worker.prepare_submission(
                registration.handle,
                arguments.task_args,
                call_config,
                caller_stream=caller_stream,
                keepalive=(arguments, frame),
            )
            if capturing:
                ticket.capture = CaptureResources(
                    ticket.submission,
                    capturing,
                    caller_stream,
                    session.capture_anchors,
                    session.synchronize_device,
                )
                ticket.capture.retain()
            arguments.validate_storage(frame)
            if not capturing and session.defer_observation:
                # Simpler must own deferred observation before native_handle escapes.
                ticket.framework_owned = session.claim_observation(
                    ticket.submission, frame.stream, caller_stream
                )
            native.enqueue(
                tensors,
                frame.stream.stream_id,
                frame.device_index,
                session._context,
                ticket.submission.native_handle,
            )

        return PendingTicket(
            registration,
            enqueue=enqueue,
            synchronize=frame.stream.synchronize,
            release=arguments.release,
            owners=(session, arguments, call_config, frame),
        )

    state.submit(registration, prepare, capturing=bool(capturing))
    return frame.alias_result()


class BoundEager:
    """Serial A5 HBG calls with a fixed frame and a fresh native ticket for each submission."""

    def __init__(
        self, artifact: Any, frame: "CallFrame", config: "KernelConfig", *, outer_calendar_hash: int = 0
    ) -> None:
        from pypto.runtime.kernel.context import get_process_kernel_state  # noqa: PLC0415
        from pypto.runtime.kernel.session import make_call_config  # noqa: PLC0415

        from .interop import bind_view_check  # noqa: PLC0415

        if config.platform != "a5" or config.runtime != "host_build_graph" or config.any_dfx_enabled():
            raise ValueError("Bound eager calls require A5 host_build_graph with diagnostics disabled")
        if check_frame(frame, config):
            raise RuntimeError("Cannot bind eager inputs during graph capture")
        self._native = _submission_adapter()
        if not callable(getattr(self._native, "recording_on_stream", None)):
            raise NotImplementedError("Bound eager cleanup requires recording_on_stream; rebuild the adapter")
        self._config = config
        self._frame: CallFrame | None = frame
        self._stream = self._current_stream(frame)
        if artifact.metadata is None:
            raise ValueError("Bound eager calls require kernel artifact metadata")
        self._verify: Callable[[], None] | None = bind_view_check(frame, artifact.metadata)
        self._state = get_process_kernel_state()
        self._registration = self._state.ensure_callable(artifact, config)
        session = self._state.bound_worker(config)
        self._cfg = make_call_config(config, session._api.CallConfig, outer_calendar_hash=outer_calendar_hash)
        self._tensors = [arg.tensor for arg in frame.tensors]
        self._ticket: PendingTicket | None = None
        self._lock = threading.Lock()
        self._closed = False
        self._inputs: BorrowedArguments | None = self._state.bind_eager_inputs(
            self._registration, frame, self._drop_owners
        )

    def _current_stream(self, frame: "CallFrame") -> int:
        from .interop import _load_torch_npu  # noqa: PLC0415

        npu = _load_torch_npu().npu
        device = frame.device_index
        logical = frame.stream.stream_id
        if npu.current_device() != device or npu.current_stream(device).stream_id != logical:
            raise RuntimeError("Bound eager call requires the original NPU device and stream")
        stream = self._native.caller_stream(logical, device)
        if type(stream) is not int or stream <= 0:
            raise ValueError("Bound eager call requires a nonzero RTS stream handle")
        return stream

    def _prepare(self, session: Any) -> "PendingTicket":
        from pypto.runtime.kernel.pending import PendingTicket  # noqa: PLC0415

        # Admission polls earlier tickets under the submission lock before calling us.
        if self._ticket is not None and not self._ticket.retired:
            raise RuntimeError("Previous bound eager call is still in flight")
        frame = self._frame
        inputs = self._inputs
        assert frame is not None and inputs is not None and self._verify is not None
        self._verify()

        def enqueue(ticket: PendingTicket) -> None:
            session.check_context()
            ticket.submission = session.worker.prepare_submission(
                self._registration.handle,
                inputs.task_args,
                self._cfg,
                caller_stream=self._stream,
                keepalive=(inputs, frame),
            )
            inputs.validate_storage(frame)
            self._native.enqueue(
                self._tensors,
                frame.stream.stream_id,
                frame.device_index,
                session._context,
                ticket.submission.native_handle,
            )

        self._ticket = PendingTicket(
            self._registration,
            enqueue=enqueue,
            synchronize=frame.stream.synchronize,
            # The binding owns the sources across ticket retirements.
            release=lambda: None,
            owners=(session, inputs, self._cfg, frame),
        )
        return self._ticket

    def submit(self) -> Any:
        """Enqueue once outside capture and return the original output aliases."""
        self._state.require_registration(self._registration)
        with self._lock:
            # Shutdown may revoke the binding as soon as state.submit releases
            # the submission lock. Preserve the admitted call's output aliases.
            frame = self._frame
            if self._closed or frame is None:
                raise RuntimeError("Bound eager call is closed")
            if self._current_stream(frame) != self._stream:
                raise RuntimeError("Bound eager RTS stream changed")
            if _check_capture(frame.stream.stream_id, frame.device_index, self._config):
                raise RuntimeError("Cannot submit bound eager inputs during graph capture")
            self._state.submit(self._registration, self._prepare, capturing=False)
            return frame.alias_result()

    def _drop_owners(self) -> None:
        # Called under the submission lock after successful retirement and
        # lease release. Never take the binding lock in this direction.
        self._inputs = self._frame = self._verify = self._ticket = None
        self._tensors.clear()

    def close(self) -> None:
        """Stop reuse and release the persistent inputs after safe retirement. Cleanup is retryable."""
        self._state._check_pid()
        with self._lock:
            inputs = self._inputs
            if inputs is None:
                return
            self._closed = True
            self._state.release_eager_inputs(inputs, self._ticket, self._stream)


def bind_eager(
    artifact: Any, frame: "CallFrame", config: "KernelConfig", *, outer_calendar_hash: int = 0
) -> BoundEager:
    """Bind a fixed frame and Calendar bucket for serial eager submission until close()."""
    return BoundEager(artifact, frame, config, outer_calendar_hash=outer_calendar_hash)


__all__ = ["_load_native", "bind_eager"]
