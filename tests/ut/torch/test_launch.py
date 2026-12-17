# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Queue ordering, public TaskArgs and ownership across delayed eager submissions."""

import gc
import threading
import weakref
from dataclasses import replace

import pytest
import torch
from pypto._artifact_contract import ArtifactExecutionMode, ExecutionCapabilities
from pypto.backend import BackendType
from pypto.ir._artifact_metadata import ArtifactMetadata
from pypto.ir.compiled_artifact import CompiledArtifact
from pypto.ir.param_info import ParamInfo
from pypto.pypto_core import DataType
from pypto.pypto_core.ir import ParamDirection
from pypto.runtime.kernel.arguments import BorrowedArguments
from pypto.runtime.kernel.context import KernelState
from pypto.runtime.shmem_gloo import COMM_CONTEXT_SIZE, COMM_CTX_SLOT, ShmemWindow, align_up
from pypto.torch import interop, launch

from examples.distributed.gloo_shmem_utils import run_eager_kernel


@pytest.fixture
def prepared(eager_env, tmp_path):
    return _prepare(eager_env, tmp_path)


def _prepare(env, tmp_path, **options):
    env.init(**options)
    params = (
        ParamInfo("x", ParamDirection.In, (16, 16), DataType.FP32),
        ParamInfo("step", ParamDirection.In, None, DataType.INT32),
        ParamInfo("out", ParamDirection.InOut, (16, 16), DataType.FP32),
    )
    meta = ArtifactMetadata(
        params,
        params,
        1,
        "a2a3",
        BackendType.Ascend910,
        (2,),
        ExecutionCapabilities((ArtifactExecutionMode.KERNEL,)),
    )
    artifact = CompiledArtifact(tmp_path, "a2a3", meta)
    # These are state/interop tests. Real JIT compilation has separate coverage.
    config = env.state.require_config()
    artifact._chip_callable, artifact._runtime_name = object(), config.runtime
    signature = interop.CallSignature(params, return_aliases=(2,), platform="a2a3")
    return artifact, config, signature


def _invoke(env, prepared, *, x=None, out=None):
    artifact, config, signature = prepared
    x = env.tensor() if x is None else x
    out = env.tensor() if out is None else out
    frame = signature.describe_call((x, -2, out))
    assert launch.invoke(artifact, frame, config) is out
    return frame


@pytest.fixture
def observation(eager_env, monkeypatch):
    env = eager_env
    roots = {}

    def retain(stream_id, device):
        assert (stream_id, device) == (env.stream_id, env.device)
        raw = env.rts_stream
        return lambda: raw

    def claim(token, owner, identity, resolve):
        assert not token.consumed
        assert identity == (env.state.generation, env.device, owner.stream_id, token.caller_stream)
        if resolve() != token.caller_stream:
            raise RuntimeError("original stream changed")
        assert roots.setdefault(identity, (owner, resolve))[0] is owner

    def retire(token):
        if token.error:
            raise token.error
        if not token.run or not token.run.complete:
            return False
        token.safe = True
        token.keepalive = ()
        return True

    def observe(worker):
        assert env.state._worker.on_owner_thread()
        for identity, (_, resolve) in roots.items():
            assert resolve() == identity[-1]
        roots.clear()
        env.events.append("observe")

    api = env.api.PreparedSubmission
    monkeypatch.setattr(env.native, "retain_stream", retain, raising=False)
    monkeypatch.setattr(api, "_claim_framework_observation", claim, raising=False)
    monkeypatch.setattr(api, "_retire_framework", retire, raising=False)
    monkeypatch.setattr(api, "_wait_framework", api.wait, raising=False)
    monkeypatch.setattr(env.api.Worker, "_observe_framework_submissions", observe, raising=False)
    return roots


def test_retire_completed_without_waiting_for_successor(eager_env, observation, prepared):
    env = eager_env
    env.queued = False
    _invoke(env, prepared)
    _invoke(env, prepared)
    first, successor = env.state._submissions
    # A stream-wide wait for the completed call would also block on its unfinished successor.
    env.runs[0].complete = True
    env.stream_id, env.rts_stream = 8, 67890
    _invoke(env, prepared)
    assert first.retired and not first._owners
    assert not successor.retired and successor._owners
    assert "wait" not in env.events and "synchronize" not in env.events
    assert len(observation) == 2
    env.state.drain()
    assert not observation and not env.state._submissions
    assert env.events.count("observe") == 1
    env.state.close()


def test_failed_poll_retries_checked_wait(eager_env, observation, prepared, monkeypatch):
    env = eager_env
    _invoke(env, prepared)
    env.run_queue()
    ticket = env.state._submissions[0]

    def fail():
        raise RuntimeError("completion query failed")

    # A failed query gives no cleanup proof; close must still try a checked wait.
    monkeypatch.setattr(ticket.submission, "_retire_framework", fail)
    with pytest.raises(RuntimeError, match="completion query failed"):
        env.state.close()
    assert ticket.retired and not observation
    assert env.events.index("wait") < env.events.index("observe") < env.events.index("close")


def test_retirement_keeps_original_error_when_cleanup_fails(eager_env, observation, prepared):
    env = eager_env
    _invoke(env, prepared)
    env.run_queue()
    ticket = env.state._submissions[0]
    # Cleanup can fail independently, but must not replace the original execution error.
    ticket.submission.error = ValueError("execution failed")
    ticket.submission.safe = True
    env.buffers[0].close_error = RuntimeError("release failed")
    with pytest.raises(ValueError, match="execution failed") as caught:
        ticket.done()
    assert str(caught.value.__cause__) == "release failed"
    assert not ticket.retired and ticket._owners
    env.buffers[0].close_error = None
    with pytest.raises(ValueError, match="execution failed"):
        env.state.close()
    assert ticket.retired and all(b.closed for b in env.buffers)


def test_changed_stream_mapping_refuses_enqueue(eager_env, observation, prepared):
    env = eager_env
    _invoke(env, prepared)
    # Reuse the logical ID with a different RTS handle while the original binding is live.
    env.rts_stream += 1
    with pytest.raises(RuntimeError, match="original stream changed"):
        _invoke(env, prepared)
    assert len(env.queue) == len(env.state._submissions) == len(observation) == 1
    env.state.close()
    assert not observation and all(b.closed for b in env.buffers)


def test_capture_defers_warmup_owner_release(eager_env, observation, prepared):
    env = eager_env
    _invoke(env, prepared)
    env.run_queue()
    warmup = env.state._submissions[0]
    env.capture = 42
    with pytest.raises(RuntimeError, match="still pending"):
        _invoke(env, prepared)
    # Capture needs the native lane free, but finalizing Python owners can synchronize
    # the recording stream. Retain them until cleanup outside capture.
    env.runs[0].complete = True
    _invoke(env, prepared)
    assert warmup._owners and not warmup.retired
    assert not env.state._submissions[-1].framework_owned
    assert "synchronize" not in env.events and "observe" not in env.events
    env.run_queue()
    env.capture = False
    env.models[42].destroyed = True
    env.state.close()
    assert warmup.retired and not observation


def test_empty_drain_reports_deferred_stream_error(eager_env, observation, prepared, monkeypatch):
    env = eager_env
    _invoke(env, prepared)
    env.run_queue()
    env.runs[0].complete = True
    # A later admission can retire the last ticket before preparation fails.
    env.rts_stream = 0
    with pytest.raises(ValueError, match="nonzero"):
        _invoke(env, prepared)
    assert not env.state._submissions and observation

    def fail():
        raise RuntimeError("late stream error")

    with monkeypatch.context() as patch:
        patch.setattr(env.workers[0], "_observe_framework_submissions", fail)
        owner = env.state._worker._owner
        with pytest.raises(RuntimeError, match="late stream error"):
            env.state.drain()
        with pytest.raises(RuntimeError, match="late stream error"):
            env.state.close()
        assert "close" not in env.events
        assert owner.thread.is_alive()
    assert observation and env.state.state is KernelState.FAILED
    env.state.close()
    assert not observation and not owner.thread.is_alive()


def test_close_reports_sticky_error_after_binding_cleanup(eager_env, observation, prepared, monkeypatch):
    env = eager_env
    _invoke(env, prepared)
    worker = env.workers[0]
    error = RuntimeError("previous observation failed")
    worker._framework_observation_roots = observation
    worker._framework_observation_error = error

    def observe():
        # Simpler can replay an earlier error even after proving every binding safe.
        observation.clear()
        raise error

    monkeypatch.setattr(worker, "_observe_framework_submissions", observe)
    monkeypatch.setattr(worker, "_close_framework", lambda: error)
    owner = env.state._worker._owner
    with pytest.raises(RuntimeError, match="previous observation failed"):
        env.state.close()
    assert env.state.state is KernelState.CLOSED and not observation
    assert not owner.thread.is_alive()


def test_close_keeps_owner_when_framework_cleanup_is_unconfirmed(eager_env, prepared, monkeypatch):
    env = eager_env
    _invoke(env, prepared)
    worker = env.workers[0]
    owner = env.state._worker._owner

    def fail_close():
        raise RuntimeError("framework cleanup pending")

    monkeypatch.setattr(worker, "_close_framework", fail_close)
    with pytest.raises(RuntimeError, match="framework cleanup pending"):
        env.state.close()
    assert env.state.state is KernelState.FAILED and owner.thread.is_alive()

    monkeypatch.setattr(worker, "_close_framework", lambda: None)
    env.state.close()
    assert env.state.state is KernelState.CLOSED and not owner.thread.is_alive()


def test_backpressure_keeps_unpublished_owners_bounded(eager_env, observation, prepared, monkeypatch):
    env = eager_env
    monkeypatch.setattr("pypto.runtime.kernel.context._MAX_PENDING_EAGER", 2)
    _invoke(env, prepared)
    _invoke(env, prepared)
    oldest, second = env.state._submissions
    assert not env.runs and oldest._owners and second._owners
    # Only the third admission exceeds the bound and must synchronize the oldest callback.
    _invoke(env, prepared)
    assert oldest.retired and second._owners and len(env.state._submissions) == 2
    assert env.synchronized_streams == [7]
    env.state.close()
    assert not observation and all(b.closed for b in env.buffers)


def test_eager_dfx_destinations(eager_env, tmp_path, observation):
    prepared = _prepare(eager_env, tmp_path, enable_dump_args="full", output_dir=tmp_path)
    for _ in range(2):
        _invoke(eager_env, prepared)
    eager_env.run_queue()
    configs = [e[3] for e in eager_env.events if isinstance(e, tuple) and e[0] == "submit"]
    assert not observation
    dirs = [tmp_path / "run_000001", tmp_path / "run_000002"]
    assert [cfg.output_prefix for cfg in configs] == [str(path) for path in dirs]
    assert all(path.is_dir() for path in dirs)
    eager_env.state.close()


@pytest.mark.parametrize("runtime", ["tensormap_and_ringbuffer", "host_build_graph"])
@pytest.mark.parametrize(
    "family,value",
    [
        ("enable_chip_swimlane", 1),
        ("enable_dump_args", 1),
        ("enable_pmu", 1),
        ("enable_dep_gen", True),
        ("enable_scope_stats", True),
    ],
)
def test_capture_rejects_diagnostics_before_admission(eager_env, tmp_path, runtime, family, value):
    prepared = _prepare(eager_env, tmp_path, runtime=runtime, output_dir=tmp_path, **{family: value})
    eager_env.capture = 42
    with pytest.raises(ValueError, match="diagnostics disabled"):
        _invoke(eager_env, prepared)
    assert not list(tmp_path.glob("run_*")) and not list(tmp_path.glob("capture_*"))
    assert not eager_env.queue
    assert "register" not in eager_env.events and "prepare" not in eager_env.events
    assert eager_env.state.state is KernelState.READY

    eager_env.capture = False
    _invoke(eager_env, prepared)
    eager_env.run_queue()
    assert len(eager_env.runs) == 1
    assert eager_env.state.state is KernelState.READY
    eager_env.state.close()


@pytest.mark.parametrize("queued", [False, True])
def test_callback_order_and_stream_snapshot(eager_env, prepared, queued):
    env = eager_env
    env.queued = queued
    if queued:
        env.queue.append(lambda: env.events.append("torch.before"))
    else:
        env.events.append("torch.before")
    _invoke(env, prepared)
    if queued:
        assert not env.runs
        env.queue.append(lambda: env.events.append("torch.after"))
    else:
        env.events.append("torch.after")
    env.stream_id, env.rts_stream = 8, 67890
    env.run_queue()
    submit_index = next(i for i, event in enumerate(env.events) if isinstance(event, tuple))
    assert env.events.index("torch.before") < submit_index < env.events.index("torch.after")
    assert env.events[submit_index][4] == 12345  # Captured RTS stream, not current/logical ID.
    assert not env.runs[0].done and not env.state._submissions[0].done()
    assert "wait" not in env.events and "synchronize" not in env.events
    env.state.close()


def test_storage_offset_and_aliases_share_one_source(eager_env, prepared):
    env = eager_env
    base = env.tensor((32, 16))
    view = base[16:]
    _invoke(env, prepared, x=view, out=view)
    env.run_queue()
    args = next(e[2] for e in env.events if isinstance(e, tuple))
    assert len(env.buffers) == 1
    assert env.buffers[0].address == base.untyped_storage().data_ptr()
    assert env.buffers[0].nbytes == base.untyped_storage().nbytes()
    assert [view.byte_offset for view, _ in args.tensors] == [16 * 16 * 4] * 2
    assert args.tensors[0][0].buffer is args.tensors[1][0].buffer
    assert [tag for _, tag in args.tensors] == ["IN", "INOUT"]
    assert type(args.scalars[0]).__name__ == "c_int" and args.scalars[0].value == -2
    env.state.close()


def test_rebinding_after_frame_creation_refuses_enqueue(eager_env, prepared):
    env = eager_env
    artifact, config, signature = prepared
    x = env.tensor()
    frame = signature.describe_call((x, -2, env.tensor()))
    x.set_(env.tensor())
    with pytest.raises(ValueError, match="storage owner changed"):
        launch.invoke(artifact, frame, config)
    assert "recordStream" not in env.events and not env.queue
    assert env.buffers and all(buffer.closed for buffer in env.buffers)
    env.state.close()


def test_repeated_retirement_releases_worker_imports(eager_env, prepared):
    env = eager_env
    worker = env.workers[0]
    x, out = env.tensor(), env.tensor()
    for _ in range(3):
        _invoke(env, prepared, x=x, out=out)
        _invoke(env, prepared, x=x, out=out)
        env.run_queue()
        assert len(worker.imports) == 2
        first, second = env.state._submissions[-2:]
        env.runs[-2].complete = True
        assert first.done() and len(worker.imports) == 2
        env.runs[-1].complete = True
        assert second.done() and not worker.imports
    env.state.close()


@pytest.fixture
def shmem_arguments(eager_env, prepared):
    artifact, _, _ = prepared
    metadata = artifact.metadata
    assert metadata is not None
    # An ordinary UINT64 and a generated context share the wire dtype.
    parameters = (
        metadata.parameters[0],
        replace(metadata.parameters[1], dtype=DataType.UINT64),
        metadata.parameters[2],
        ParamInfo("x_ctx", ParamDirection.In, None, DataType.UINT64),
    )
    artifact.metadata = replace(
        metadata, parameters=parameters, lowered_parameters=parameters, comm_context_bindings=((3, 0),)
    )
    offset = align_up(COMM_CONTEXT_SIZE)
    backing = eager_env.tensor((offset + 1024,), torch.uint8)
    address = backing.data_ptr()
    window = ShmemWindow(
        tensor=backing,
        handle=object(),
        window_bytes=backing.nbytes,
        local_base=address,
        peer_bases=[address],
        offsets={COMM_CTX_SLOT: 0, "data": offset},
        device_ctx_tensor=None,
        device_ctx_ptr=address,
    )
    view = window.as_torch_tensor("data", (16, 16), torch.float32)
    return [artifact, view, window]


@pytest.mark.parametrize(
    "invalid, message",
    [
        ("integer", "Expected 3 kernel arguments"),
        ("private", "requires a view from ShmemWindow"),
        ("other_window", "must be a contiguous data view"),
        ("reserved", "must be a contiguous data view"),
        ("legacy_metadata", "requires explicit communication-context metadata"),
    ],
)
def test_shmem_rejects_invalid_context_and_storage(eager_env, shmem_arguments, invalid, message):
    artifact, data, window = shmem_arguments
    if invalid == "private":
        data = eager_env.tensor()
    elif invalid == "other_window":
        data.__dict__["_pypto_shmem_window"] = replace(window, tensor=window.tensor.clone())
    elif invalid == "reserved":
        data = window.tensor[:1024].view(torch.float32).reshape(16, 16)
        data.__dict__["_pypto_shmem_window"] = window
    elif invalid == "legacy_metadata":
        artifact.metadata = replace(artifact.metadata, comm_context_bindings=None)
    injected = (1,) if invalid == "integer" else ()
    with pytest.raises((TypeError, ValueError), match=message):
        run_eager_kernel(artifact, data, 17, eager_env.tensor(), *injected)
    assert not eager_env.state._submissions and not eager_env.runs
    eager_env.state.close()


def test_external_mapping_owner_lives_until_retirement(eager_env, shmem_arguments):
    env = eager_env
    # Empty the fixture reference so the ticket is the only window owner.
    artifact, data, window = shmem_arguments
    shmem_arguments.clear()
    reference = weakref.ref(window)
    pointer = window.device_ctx_ptr
    run_eager_kernel(artifact, data, 17, env.tensor())
    ticket = env.state._submissions[0]
    del data, window
    gc.collect()
    assert reference() is not None
    env.run_queue()
    assert not ticket.done()
    args = next(e[2] for e in env.events if isinstance(e, tuple))
    assert [scalar.value for scalar in args.scalars] == [17, pointer]
    gc.collect()
    assert reference() is not None
    env.runs[0].complete = True
    assert ticket.done()
    gc.collect()
    assert reference() is None
    env.state.close()


def test_owners_live_until_retirement_and_closures_are_released(eager_env, prepared):
    env = eager_env
    frame = _invoke(env, prepared)
    owner = weakref.ref(frame.tensors[0].tensor)
    ticket = env.state._submissions[0]
    del frame
    gc.collect()
    assert owner() is not None and not ticket.done()
    env.run_queue()
    assert not ticket.done()
    gc.collect()
    assert owner() is not None
    env.runs[0].complete = True
    assert ticket.done()
    gc.collect()
    assert owner() is None and ticket.submission is None and ticket._owners == ()
    env.state.close()


@pytest.mark.parametrize("consumed", [False, True])
def test_partial_enqueue_failure_cancels_or_tracks_consumed_submission(
    eager_env, prepared, monkeypatch, consumed
):
    env = eager_env
    env.queued = not consumed
    native_enqueue = env.native.enqueue

    def enqueue_then_fail(*args):
        native_enqueue(*args)
        raise RuntimeError("failed after queue admission")

    monkeypatch.setattr(env.native, "enqueue", enqueue_then_fail)
    with pytest.raises(RuntimeError, match="after queue admission"):
        _invoke(env, prepared)
    if consumed:
        ticket = env.state._submissions[0]
        assert ticket._owners and not ticket.submission.safe_to_release
        assert env.workers[0].storage_owners
    else:
        assert not env.state._submissions
        assert not env.workers[0].storage_owners
        assert all(buffer.closed for buffer in env.buffers)
    env.state.close()
    env.run_queue()  # A cancelled token may still be held by the queue.
    assert len(env.runs) == int(consumed)
    assert not env.workers[0].storage_owners
    assert all(buffer.closed for buffer in env.buffers)


@pytest.mark.parametrize("failure", ["enqueue", "stream", "prepare"])
def test_prelaunch_failure_releases_sources_and_preserves_error(eager_env, prepared, monkeypatch, failure):
    env = eager_env
    error = ValueError("test preparation failure")
    if failure == "enqueue":
        env.enqueue_error = error
    elif failure == "stream":
        env.rts_stream = 0
    else:

        def fail(*args, **kwargs):
            raise error

        monkeypatch.setattr(env.workers[0], "prepare_submission", fail)
    with pytest.raises(ValueError) as caught:
        _invoke(env, prepared)
    if failure != "stream":
        assert caught.value is error
    assert not env.state._submissions and not env.runs
    assert all(b.closed for b in env.buffers)
    env.state.close()


def test_unknown_native_failure_retains_owners_and_original_error(eager_env, prepared):
    env = eager_env
    _invoke(env, prepared)
    error = env.submit_error = ValueError("native submit failed")
    env.run_queue()
    ticket = env.state._submissions[0]
    with pytest.raises(ValueError) as caught:
        env.state.close()
    assert caught.value is error
    assert ticket._owners and not any(b.closed for b in env.buffers)
    assert env.state.state is KernelState.FAILED and "close" not in env.events


@pytest.mark.parametrize("framework", [False, True])
def test_failed_queue_cancels_discarded_submissions(eager_env, tmp_path, framework, request):
    env = eager_env
    if framework:
        request.getfixturevalue("observation")
    prepared = _prepare(env, tmp_path)
    _invoke(env, prepared)
    _invoke(env, prepared)
    first, discarded = env.state._submissions
    assert first.framework_owned is framework
    error = env.submit_error = ValueError("native submit failed")
    env.run_queue()
    assert not discarded.submission.consumed and not env.queue
    # The first call has a proven safe failure; its successor was never submitted.
    first.submission.safe = True
    with pytest.raises(ValueError) as caught:
        env.state.close()
    assert caught.value is error
    assert first.retired and discarded.retired
    assert not env.state._submissions
    assert all(b.closed for b in env.buffers)
    assert env.state.state is KernelState.CLOSED


@pytest.mark.parametrize("boundary", ["done", "close"])
def test_safely_retired_failure_releases_owners_and_reports_error(eager_env, prepared, boundary):
    env = eager_env
    _invoke(env, prepared)
    env.run_queue()
    ticket = env.state._submissions[0]
    error = ticket.submission.error = ValueError("retired failure")
    ticket.submission.safe = True
    with pytest.raises(ValueError) as caught:
        ticket.done() if boundary == "done" else env.state.close()
    assert caught.value is error
    assert ticket.retired and not ticket._owners
    assert all(b.closed for b in env.buffers)
    env.state.close()
    assert env.state.state is KernelState.CLOSED


def test_cancel_cleanup_failure_keeps_ticket(eager_env, prepared, monkeypatch):
    env = eager_env
    error = RuntimeError("enqueue failed")

    def enqueue(*args):
        args[-1].cancel_error = RuntimeError("cancel cleanup failed")
        raise error

    monkeypatch.setattr(env.native, "enqueue", enqueue)
    with pytest.raises(RuntimeError) as caught:
        _invoke(env, prepared)
    assert caught.value is error
    ticket = env.state._submissions[0]
    assert ticket.submission.cancelled and ticket._owners
    assert not any(b.closed for b in env.buffers)
    with pytest.raises(RuntimeError, match="cancel cleanup"):
        env.state.close()


def test_cancel_error_with_cleanup_proof_releases_owners(eager_env, prepared, monkeypatch):
    env = eager_env
    error = RuntimeError("enqueue failed")

    def enqueue(*args):
        submission = args[-1]

        def cancel():
            submission.safe = True
            raise ValueError("cancel observation failed after retirement")

        submission.cancel = cancel
        raise error

    monkeypatch.setattr(env.native, "enqueue", enqueue)
    with pytest.raises(RuntimeError) as caught:
        _invoke(env, prepared)
    assert caught.value is error
    assert not env.state._submissions
    assert all(b.closed for b in env.buffers)
    env.state.close()


def test_done_observation_timeout_is_nonblocking_and_retains_owners(eager_env, prepared):
    env = eager_env
    _invoke(env, prepared)
    env.run_queue()
    env.runs[0].complete = True
    env.runs[0].wait_error = TimeoutError("observation not ready")
    ticket = env.state._submissions[0]
    assert not ticket.done() and ticket._owners
    assert "synchronize" not in env.events
    env.runs[0].wait_error = None
    assert ticket.done()
    env.state.close()


@pytest.mark.parametrize("failure", ["wait", "source"])
def test_retirement_failure_preserves_resources_for_retry(eager_env, prepared, failure):
    env = eager_env
    _invoke(env, prepared)
    env.run_queue()
    run = env.runs[0]
    run.complete = True
    if failure == "wait":
        run.wait_error = RuntimeError("retirement failed")
    else:
        env.buffers[0].close_error = RuntimeError("retirement failed")
    ticket = env.state._submissions[0]
    with pytest.raises(RuntimeError, match="retirement failed"):
        ticket.done()
    assert ticket._owners
    assert not env.buffers[0].closed
    assert env.workers[0].imports
    run.wait_error = env.buffers[0].close_error = None
    assert ticket.done()
    env.state.close()
    assert all(b.closed for b in env.buffers)
    assert not env.workers[0].imports


def test_close_can_finish_queued_callback_without_admission_lock_deadlock(eager_env, prepared):
    env = eager_env
    _invoke(env, prepared)
    errors = []

    def close():
        try:
            env.state.close()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=close)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive() and not errors
    assert env.events.index("synchronize") < env.events.index("wait") < env.events.index("close")
    assert env.state.state is KernelState.CLOSED


def test_close_synchronizes_the_retained_stream(eager_env, prepared):
    env = eager_env
    _invoke(env, prepared)
    assert not env.runs
    env.stream_id = 8
    env.state.close()
    assert env.synchronized_streams == [7]


def test_sources_reject_another_worker_location(eager_env, prepared):
    env = eager_env
    frame = _invoke(env, prepared)
    session = env.state.bound_worker(prepared[1])
    with pytest.raises(ValueError, match="different Worker"):
        BorrowedArguments(frame, session.sources, object())
    env.state.close()


def test_native_nz_uses_physical_shape_and_no_transfer(eager_env, prepared, monkeypatch):
    env = eager_env
    monkeypatch.setattr(env.framework, "get_npu_format", lambda tensor: 29)
    monkeypatch.setattr(interop, "_native_storage_shape", lambda tensor: (1, 2, 1, 16, 16))
    info = ParamInfo("x", ParamDirection.In, (16, 32), DataType.FP16, layout="NZ")
    tensor = env.tensor((16, 32), dtype=torch.float16)
    frame = interop.CallSignature([info], platform="a2a3").describe_call((tensor,))
    session = env.state.bound_worker(prepared[1])
    args = BorrowedArguments(frame, session.sources, session.device_location)
    view, tag = args.task_args.tensors[0]
    assert view.shapes == (1, 2, 1, 16, 16) and view.strides == (512, 256, 256, 16, 1)
    assert view.byte_offset == 0 and view.buffer.nbytes == 1024 and tag == "IN"
    args.release()
    env.state.close()


def test_empty_frame_and_changed_device_rejected(eager_env, prepared):
    env = eager_env
    frame = _invoke(env, prepared)
    with pytest.raises(ValueError, match="device"):
        launch.check_frame(replace(frame, device_index=1), prepared[1])
    bad = replace(frame.tensors[0], metadata=replace(frame.tensors[0].metadata, shape=(0, 16)))
    with pytest.raises(ValueError, match="positive"):
        launch.check_frame(replace(frame, tensors=(bad,)), prepared[1])
    env.state.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
