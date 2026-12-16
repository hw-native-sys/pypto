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
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pypto.runtime.kernel.session import KernelConfig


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


def invoke(artifact: Any, frame: Any, config: Any) -> Any:
    """Register a shared artifact, retain a ticket, then enqueue without waiting."""
    from pypto.runtime.kernel.arguments import BorrowedArguments  # noqa: PLC0415
    from pypto.runtime.kernel.capture import CaptureResources  # noqa: PLC0415
    from pypto.runtime.kernel.context import get_process_kernel_state  # noqa: PLC0415
    from pypto.runtime.kernel.pending import PendingTicket  # noqa: PLC0415
    from pypto.runtime.kernel.session import make_call_config  # noqa: PLC0415

    capturing = check_frame(frame, config)
    state = get_process_kernel_state()
    native = _load_native()
    if not all(callable(getattr(native, name, None)) for name in ("enqueue", "caller_stream")):
        raise NotImplementedError(
            "Torch eager adapter requires native enqueue/caller_stream; rebuild the optional adapter"
        )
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
        call_config = make_call_config(config, session._api.CallConfig, output_prefix=output_prefix)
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


__all__ = ["_load_native"]
