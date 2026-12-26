# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Verify the pypto-owned ``make_tensor_arg`` used by generated distributed
orchestration code.

It must:
- derive an address-free wire ``Tensor`` from a worker-resident
  :class:`DeviceTensor`'s retained ``Buffer``, and build it only once per handle;
- leave liveness validation to the runtime on an L3 dispatch, whose
  ``submit_next_level`` runs an identity-keyed provenance guard, while still
  validating on an L2 dispatch, whose submit path has no equivalent;
- pass an already-built ``Tensor`` through unchanged;
- delegate a host ``torch.Tensor`` to simpler's worker-aware wire helper.
"""

import gc
import weakref
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from pypto.ir.distributed_compiled_program import SimplerHostCallable
from pypto.ir.param_info import ParamInfo
from pypto.pypto_core import DataType as PyPTOType
from pypto.pypto_core.ir import ParamDirection
from pypto.runtime import DeviceTensor
from pypto.runtime.distributed_args import bind_tensor_arrays
from pypto.runtime.distributed_runner import DistributedWorker

# ``task_interface`` eagerly imports the optional ``simpler`` runtime package;
# skip the module when simpler is unavailable (same pattern as
# test_execute_compiled_device_tensor.py).
try:
    import simpler  # noqa: F401  # pyright: ignore[reportMissingImports, reportUnusedImport] — presence probe
except ImportError:
    _has_simpler = False
else:
    _has_simpler = True

pytestmark = pytest.mark.skipif(not _has_simpler, reason="make_tensor_arg requires the simpler package")


def _worker(level: int, name: str = "worker") -> MagicMock:
    """A stand-in simpler Worker at *level*.

    ``level`` is what decides whether this module validates DeviceTensor
    liveness itself (L2) or defers to the runtime's submit-time guard (L3+).
    """
    worker = MagicMock(name=name)
    worker.level = level
    return worker


class _RecordingBuffer:
    """Retained owner Buffer that records every wire-descriptor build."""

    def __init__(self, base: int = 0xABCD) -> None:
        self.base = base
        self.owner_worker_id = 0
        self.tensor_calls: list[tuple[tuple[int, ...], object]] = []

    def tensor(self, *, shapes, dtype):
        self.tensor_calls.append((tuple(shapes), dtype))
        return MagicMock(name=f"wire_tensor_{len(self.tensor_calls)}")


class _RejectingBuffer:
    """Retained owner Buffer whose descriptor build must never be reached."""

    def __init__(self, base: int = 0xABCD) -> None:
        self.base = base
        self.owner_worker_id = 0

    def tensor(self, *, shapes, dtype):
        raise AssertionError("a rejected DeviceTensor must not reach buffer.tensor()")


def test_device_tensor_derives_wire_tensor_from_retained_buffer():
    buffer = _RecordingBuffer()
    dt = DeviceTensor(buffer.base, (8, 16), torch.float16, buffer=buffer)
    worker = _worker(3)

    from pypto.runtime.tensor_arg import make_tensor_arg  # noqa: PLC0415

    with patch(
        "pypto.runtime.task_interface.torch_dtype_to_datatype",
        side_effect=lambda d: f"<dtype:{d}>",
    ):
        make_tensor_arg(worker, dt)

    assert len(buffer.tensor_calls) == 1
    shapes, dtype = buffer.tensor_calls[0]
    assert shapes == (8, 16)
    assert dtype == "<dtype:torch.float16>"


def test_wire_tensor_is_built_once_per_device_tensor():
    """A stable handle re-dispatched every step must not rebuild its descriptor.

    The wire ``Tensor`` is address-free and a pure function of the handle's
    (Buffer, shape, dtype), all immutable — so rebuilding it per rank per
    dispatch was pure host-side latency.
    """
    buffer = _RecordingBuffer()
    dt = DeviceTensor(buffer.base, (8, 16), torch.float16, buffer=buffer)
    worker = _worker(3)

    from pypto.runtime.tensor_arg import make_tensor_arg  # noqa: PLC0415

    with patch(
        "pypto.runtime.task_interface.torch_dtype_to_datatype",
        side_effect=lambda d: f"<dtype:{d}>",
    ):
        first = make_tensor_arg(worker, dt)
        second = make_tensor_arg(worker, dt)
        third = make_tensor_arg(_worker(3, "another_rank"), dt)

    assert first is second is third
    assert len(buffer.tensor_calls) == 1


def test_memo_is_per_handle_so_pointer_reuse_cannot_share_a_descriptor():
    """Two handles at one address must not share a cached descriptor.

    ``DeviceTensor`` excludes ``buffer`` from ``__eq__`` / ``__hash__``, so a
    freed handle and the fresh allocation that reuses its address compare equal.
    Memoizing per handle keeps them apart; a dict keyed on the handle would not.
    """
    freed_buffer = _RecordingBuffer(0x1000)
    fresh_buffer = _RecordingBuffer(0x1000)
    freed = DeviceTensor(0x1000, (8, 16), torch.float16, buffer=freed_buffer)
    fresh = DeviceTensor(0x1000, (8, 16), torch.float16, buffer=fresh_buffer)
    assert freed == fresh and hash(freed) == hash(fresh)

    from pypto.runtime.tensor_arg import make_tensor_arg  # noqa: PLC0415

    with patch(
        "pypto.runtime.task_interface.torch_dtype_to_datatype",
        side_effect=lambda d: f"<dtype:{d}>",
    ):
        freed_wire = make_tensor_arg(_worker(3), freed)
        fresh_wire = make_tensor_arg(_worker(3), fresh)

    assert freed_wire is not fresh_wire
    assert len(freed_buffer.tensor_calls) == 1
    assert len(fresh_buffer.tensor_calls) == 1


def test_l3_dispatch_defers_liveness_validation_to_the_runtime():
    """Regression guard for the DP8 host-dispatch staircase (O(N^2) packing).

    ``orch.submit_next_level`` validates every device argument against the
    owner's identity-keyed allocation table, under a lock held through the
    native submit. Re-deriving a weaker answer here cost a walk of the whole
    buffer table per argument per rank.
    """
    buffer = _RecordingBuffer()
    dt = DeviceTensor(buffer.base, (4,), torch.float32, buffer=buffer)
    worker = _worker(3)
    owner = MagicMock(name="pypto_owner")

    from pypto.runtime.tensor_arg import bind_tensor_arg_owner, make_tensor_arg  # noqa: PLC0415

    bind_tensor_arg_owner(worker, owner)

    with patch(
        "pypto.runtime.task_interface.torch_dtype_to_datatype",
        side_effect=lambda d: f"<dtype:{d}>",
    ):
        make_tensor_arg(worker, dt)

    owner._require_owned_resident_tensor.assert_not_called()


def test_l2_dispatch_still_validates_against_the_owning_worker():
    """L2's ``_submit_l2_locked`` has no provenance guard, so this is the only one."""
    buffer = _RecordingBuffer()
    dt = DeviceTensor(buffer.base, (4,), torch.float32, buffer=buffer)
    worker = _worker(2)
    owner = MagicMock(name="pypto_owner")

    from pypto.runtime.tensor_arg import bind_tensor_arg_owner, make_tensor_arg  # noqa: PLC0415

    bind_tensor_arg_owner(worker, owner)

    with patch(
        "pypto.runtime.task_interface.torch_dtype_to_datatype",
        side_effect=lambda d: f"<dtype:{d}>",
    ):
        make_tensor_arg(worker, dt)

    owner._require_owned_resident_tensor.assert_called_once_with(dt, "Tensor argument")


def test_l2_validation_runs_again_on_every_reuse_of_a_cached_descriptor():
    """The memo must not become a way around the L2 liveness check.

    A cached descriptor is exactly as stale as the handle it was built from, so
    validation has to precede the cache lookup rather than sit behind it.
    """
    buffer = _RecordingBuffer()
    dt = DeviceTensor(buffer.base, (4,), torch.float32, buffer=buffer)
    worker = _worker(2)
    owner = MagicMock(name="pypto_owner")

    from pypto.runtime.tensor_arg import bind_tensor_arg_owner, make_tensor_arg  # noqa: PLC0415

    bind_tensor_arg_owner(worker, owner)

    with patch(
        "pypto.runtime.task_interface.torch_dtype_to_datatype",
        side_effect=lambda d: f"<dtype:{d}>",
    ):
        make_tensor_arg(worker, dt)
        owner._require_owned_resident_tensor.side_effect = ValueError("not a live allocation")
        with pytest.raises(ValueError, match="not a live allocation"):
            make_tensor_arg(worker, dt)

    assert owner._require_owned_resident_tensor.call_count == 2
    assert len(buffer.tensor_calls) == 1


def test_unrecognizable_worker_level_falls_back_to_validating():
    """A Worker whose level cannot be read must fail closed into checking."""
    buffer = _RejectingBuffer()
    dt = DeviceTensor(buffer.base, (4,), torch.float32, buffer=buffer)

    from pypto.runtime.tensor_arg import make_tensor_arg  # noqa: PLC0415

    # No ``level`` an int check accepts, and no owner binding: the fallback path
    # rejects rather than silently converting.
    with pytest.raises(TypeError, match="one-shot or raw simpler Worker"):
        make_tensor_arg(MagicMock(name="unbound_worker"), dt)


def test_l2_retained_buffer_is_rejected_without_pypto_owner_binding():
    buffer = _RejectingBuffer()
    dt = DeviceTensor(buffer.base, (4,), torch.float32, buffer=buffer)

    from pypto.runtime.tensor_arg import make_tensor_arg  # noqa: PLC0415

    with pytest.raises(TypeError, match="one-shot or raw simpler Worker"):
        make_tensor_arg(_worker(2, "unbound_worker"), dt)


def test_l2_owner_liveness_failure_prevents_wire_tensor_creation():
    buffer = _RejectingBuffer()
    dt = DeviceTensor(buffer.base, (4,), torch.float32, buffer=buffer)
    worker = _worker(2)
    owner = MagicMock(name="pypto_owner")
    owner._require_owned_resident_tensor.side_effect = ValueError("not a live allocation")

    from pypto.runtime.tensor_arg import bind_tensor_arg_owner, make_tensor_arg  # noqa: PLC0415

    bind_tensor_arg_owner(worker, owner)

    with pytest.raises(ValueError, match="not a live allocation"):
        make_tensor_arg(worker, dt)


def test_l2_stale_raw_backend_is_rejected_before_owner_validation():
    buffer = _RejectingBuffer()
    dt = DeviceTensor(buffer.base, (4,), torch.float32, buffer=buffer)
    old_worker = _worker(2, "old_worker")
    owner = MagicMock(name="pypto_owner")

    from pypto.runtime.tensor_arg import bind_tensor_arg_owner, make_tensor_arg  # noqa: PLC0415

    bind_tensor_arg_owner(old_worker, owner)
    owner._tensor_arg_worker = MagicMock(name="replacement_worker")

    with pytest.raises(ValueError, match="stale simpler Worker backend"):
        make_tensor_arg(old_worker, dt)
    owner._require_owned_resident_tensor.assert_not_called()


def test_raw_pointer_device_tensor_is_rejected_for_wire_dispatch():
    from pypto.runtime.tensor_arg import make_tensor_arg  # noqa: PLC0415

    with pytest.raises(TypeError, match="raw-pointer DeviceTensor"):
        make_tensor_arg(_worker(3), DeviceTensor(0x1000, (4,), torch.float32))


def test_wire_tensor_passes_through():
    from pypto.runtime.tensor_arg import make_tensor_arg  # noqa: PLC0415

    class FakeWireTensor:
        pass

    wire = FakeWireTensor()
    with patch("pypto.runtime.task_interface.Tensor", FakeWireTensor):
        assert make_tensor_arg(_worker(3), wire) is wire


def test_host_tensor_delegates_to_simpler():
    host = torch.zeros(4, 4, dtype=torch.float32)
    sentinel = MagicMock(name="Tensor(host)")
    worker = _worker(3)

    with patch("simpler_setup.torch_interop.make_tensor_arg", return_value=sentinel) as impl:
        from pypto.runtime.tensor_arg import make_tensor_arg  # noqa: PLC0415

        result = make_tensor_arg(worker, host)

    impl.assert_called_once_with(worker, host)
    assert result is sentinel


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.int16])
def test_l2_disjoint_frombuffer_views_share_the_containing_storage(reverse, dtype):
    from pypto.runtime.runner import _coerced_to_orch_args  # noqa: PLC0415
    from simpler.worker import Worker, WorkerSpec  # noqa: PLC0415
    from simpler_setup.torch_interop import torch_dtype_to_datatype  # noqa: PLC0415

    raw = bytearray(512)
    left = torch.frombuffer(raw, dtype=torch.float32)[:64]
    right = torch.frombuffer(raw, dtype=dtype, offset=256)
    inputs = [right, left] if reverse else [left, right]
    with Worker(WorkerSpec(2, device_id=0)) as worker:
        args = _coerced_to_orch_args(list(inputs), worker)
        assert args.tensor(0).buffer.identity == args.tensor(1).buffer.identity
        assert [args.tensor(i).byte_offset for i in range(2)] == ([256, 0] if reverse else [0, 256])
        assert [args.tensor(i).dtype for i in range(2)] == [
            torch_dtype_to_datatype(x.dtype).value for x in inputs
        ]
        assert [args.tensor(i).shapes for i in range(2)] == [tuple(x.shape) for x in inputs]


def test_l2_mixed_width_views_can_share_an_aligned_suffix():
    from pypto.runtime.runner import _coerced_to_orch_args  # noqa: PLC0415
    from pypto.runtime.worker import _retire_l2_host_imports  # noqa: PLC0415
    from simpler.worker import Worker, WorkerSpec  # noqa: PLC0415

    raw = bytearray(512)
    first = torch.frombuffer(raw, dtype=torch.float16, offset=2)[31:63]
    second = torch.frombuffer(raw, dtype=torch.float32, offset=256)
    with Worker(WorkerSpec(2, device_id=0)) as worker:
        args = _coerced_to_orch_args([second, first], worker)
        assert args.tensor(0).buffer.identity == args.tensor(1).buffer.identity
        for i, tensor in enumerate((second, first)):
            view = args.tensor(i)
            assert int.from_bytes(view.buffer.body, "little") + view.byte_offset == tensor.data_ptr()
        run_id, *_ = getattr(worker, "_reserve_l2_args")(0, args, None)
        try:
            # An interrupted wait may unwind the PyPTO call before the
            # underlying reservation is retired. TaskArgs only has descriptors.
            _retire_l2_host_imports(worker, args)
            other = _coerced_to_orch_args([first, second], worker)
            assert other.tensor(0).buffer.identity == args.tensor(0).buffer.identity
        finally:
            getattr(worker, "_discard_l2_reservation")(run_id, safe=True)


def test_l2_failed_launch_retains_only_affected_storage_through_close_retry():
    from pypto.runtime.runner import _coerced_to_orch_args  # noqa: PLC0415
    from pypto.runtime.worker import ChipWorker, _retire_l2_host_imports  # noqa: PLC0415

    owner = ChipWorker(auto_init=False)
    worker = getattr(owner, "_impl")
    with patch.object(worker, "init"):
        owner.init()
    tensor = torch.ones(128)[8:]
    storage = weakref.ref(tensor.untyped_storage())
    args = _coerced_to_orch_args([tensor], worker)
    run_id, *_ = worker._reserve_l2_args(0, args, None)
    pending = _coerced_to_orch_args([tensor], worker)
    worker._discard_l2_reservation(run_id, safe=False)
    _retire_l2_host_imports(worker, args)
    # A second packet can be abandoned before it ever reaches submission.
    del tensor, args, pending
    gc.collect()
    assert storage() is not None

    raw = bytearray(512)
    fresh = torch.frombuffer(raw, dtype=torch.float32)
    with pytest.raises(ValueError, match="not contiguous"):
        _coerced_to_orch_args([fresh, fresh[::2]], worker)
    narrow = torch.frombuffer(raw, dtype=torch.float32, count=64)
    retry = _coerced_to_orch_args([narrow], worker)
    _retire_l2_host_imports(worker, retry)

    def fail_after_buffer_cleanup():
        # Simpler can drop the registry before native finalization fails.
        worker._fork_tensor_handles.clear()
        raise RuntimeError("teardown pending")

    with patch.object(worker, "close", fail_after_buffer_cleanup):
        with pytest.raises(RuntimeError, match="teardown pending"):
            owner.close()
    gc.collect()
    assert storage() is not None
    owner.close()
    gc.collect()
    assert storage() is None


def test_l2_descriptor_failure_rolls_back_the_unpacked_tensor():
    from pypto.runtime.runner import _coerced_to_orch_args  # noqa: PLC0415
    from simpler.worker import Worker, WorkerSpec  # noqa: PLC0415

    raw = bytearray(512)
    first = torch.frombuffer(raw, dtype=torch.float32)[:64]
    narrower = torch.frombuffer(raw, dtype=torch.float32, count=64)
    with Worker(WorkerSpec(2, device_id=0)) as worker:
        bind = worker.make_tensor_arg

        def fail_after_registration(*args, **kwargs):
            bind(*args, **kwargs)
            raise ValueError("descriptor rejected")

        with patch.object(worker, "make_tensor_arg", fail_after_registration):
            with pytest.raises(ValueError, match="descriptor rejected"):
                _coerced_to_orch_args([first], worker)
        assert _coerced_to_orch_args([narrower], worker).tensor_count() == 1


def test_l2_packing_failure_allows_a_narrower_retry():
    from pypto.runtime.runner import _coerced_to_orch_args  # noqa: PLC0415
    from simpler.worker import Worker, WorkerSpec  # noqa: PLC0415

    raw = bytearray(512)
    first = torch.frombuffer(raw, dtype=torch.float32)[:64]
    narrower = torch.frombuffer(raw, dtype=torch.float32, count=64)
    with Worker(WorkerSpec(2, device_id=0)) as worker:
        with pytest.raises(ValueError, match="not contiguous"):
            _coerced_to_orch_args([first, torch.ones(128)[::2]], worker)
        with pytest.raises(ValueError, match="null host address"):
            _coerced_to_orch_args([first[:0]], worker)
        assert _coerced_to_orch_args([narrower], worker).tensor_count() == 1


@pytest.mark.parametrize("fail_packing", [False, True])
def test_l2_pending_packet_keeps_its_identity_across_another_calls_cleanup(fail_packing):
    from pypto.runtime.runner import _coerced_to_orch_args  # noqa: PLC0415
    from pypto.runtime.worker import _retire_l2_host_imports  # noqa: PLC0415
    from simpler.worker import Worker, WorkerSpec  # noqa: PLC0415

    tensor = torch.ones(128)
    with Worker(WorkerSpec(2, device_id=0)) as worker:
        first = _coerced_to_orch_args([tensor], worker)
        pending = _coerced_to_orch_args([tensor], worker)
        _retire_l2_host_imports(worker, first)
        if fail_packing:
            with pytest.raises(ValueError, match="not contiguous"):
                _coerced_to_orch_args([tensor, tensor[::2]], worker)
        next_args = _coerced_to_orch_args([tensor], worker)
        assert next_args.tensor(0).buffer.identity == pending.tensor(0).buffer.identity
        _retire_l2_host_imports(worker, next_args)
        _retire_l2_host_imports(worker, pending)
        narrower = torch.frombuffer(tensor.numpy(), dtype=tensor.dtype, count=64)
        assert _coerced_to_orch_args([narrower], worker).tensor_count() == 1


def test_l2_active_host_binding_survives_another_calls_cleanup():
    from pypto.runtime.runner import _coerced_to_orch_args  # noqa: PLC0415
    from pypto.runtime.worker import _retire_l2_host_imports  # noqa: PLC0415
    from simpler.worker import Worker, WorkerSpec  # noqa: PLC0415

    tensor = torch.ones(128)
    with Worker(WorkerSpec(2, device_id=0)) as worker:
        args = _coerced_to_orch_args([tensor], worker)
        run_id, *_ = getattr(worker, "_reserve_l2_args")(0, args, None)
        try:
            _retire_l2_host_imports(worker, args)
            other = _coerced_to_orch_args([tensor], worker)
            assert other.tensor(0).buffer.identity == args.tensor(0).buffer.identity
        finally:
            getattr(worker, "_discard_l2_reservation")(run_id, safe=True)
        _retire_l2_host_imports(worker, other)
        narrower = torch.frombuffer(tensor.numpy(), dtype=tensor.dtype, count=64)
        assert _coerced_to_orch_args([narrower], worker).tensor_count() == 1


def test_l2_overlapping_inputs_keep_one_origin():
    from pypto.runtime.runner import _coerced_to_orch_args  # noqa: PLC0415
    from simpler.worker import Worker, WorkerSpec  # noqa: PLC0415

    raw = bytearray(512)
    left = torch.frombuffer(raw, dtype=torch.float32)[:64]
    right = torch.frombuffer(raw, dtype=torch.float32, offset=128, count=64)
    with Worker(WorkerSpec(2, device_id=0)) as worker:
        args = _coerced_to_orch_args([left, right], worker)
        assert args.tensor(0).buffer.identity == args.tensor(1).buffer.identity
        assert args.tensor(1).byte_offset == 128


def test_l2_conflicting_wrappers_still_require_one_storage():
    from pypto.runtime.runner import _coerced_to_orch_args  # noqa: PLC0415
    from simpler.worker import Worker, WorkerSpec  # noqa: PLC0415

    raw = bytearray(512)
    first = torch.frombuffer(raw, dtype=torch.float32, count=96)
    second = torch.frombuffer(raw, dtype=torch.float32, offset=256)
    with Worker(WorkerSpec(2, device_id=0)) as worker, pytest.raises(ValueError, match="overlapping extent"):
        _coerced_to_orch_args([first, second], worker)


def _submit_host_arg(wire, *, control=True):
    from types import SimpleNamespace  # noqa: PLC0415

    import pypto.language as pl  # noqa: PLC0415
    from pypto import codegen  # noqa: PLC0415

    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(self, x: pl.Tensor[[4], pl.FP32]):
            pass

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, x: pl.Tensor[[4], pl.FP32]):
            self.chip(x, worker=0)

    module = {}
    source = codegen.DistributedCodegen().generate(
        Program, host_tensor_indices={"chip": [0]} if control else {}
    )
    assert "ImportRegistry" not in source
    exec(source, module)
    submit = MagicMock()
    module["host"](
        SimpleNamespace(submit_next_level=submit),
        None,
        None,
        tensors={"x": wire},
        callables={"chip": 1},
        sub_ids={},
        _keep=[],
        world_size=1,
    )
    submit.assert_called_once()
    return submit.call_args.args[1]


@pytest.mark.parametrize("backend", ["fork", "posix"])
def test_host_control_accepts_existing_host_wire_tensor(backend):
    from simpler.buffer import (  # noqa: PLC0415
        AccessMode,
        BackendKind,
        create_host_shared_buffer,
        mint_owner_instance_id,
        wrap_fork_inherited,
    )
    from simpler.task_interface import (  # noqa: PLC0415
        DataType,
        TensorTransfer,
    )

    source = torch.zeros(16, dtype=torch.float32).share_memory_()
    if backend == "fork":
        backing = wrap_fork_inherited(
            source.data_ptr(),
            source.numel() * source.element_size(),
            mint_owner_instance_id(),
            1,
            access=AccessMode.READ,
            backend_kind=BackendKind.FORK_SHM,
        )
    else:
        backing = create_host_shared_buffer(64, mint_owner_instance_id(), 1, access=AccessMode.READ)
    try:
        wire = backing.tensor(shapes=(4,), dtype=DataType.FLOAT32, byte_offset=16)
        with patch("simpler_setup.torch_interop.make_tensor_arg", side_effect=AssertionError("wire rebuilt")):
            args = _submit_host_arg(wire)
        assert args.tensor_count() == 1
        assert args.tensor(0) == wire
        assert args.transfer(0) == TensorTransfer.NONE
    finally:
        backing.close()


def test_host_control_rejects_existing_device_wire_tensor():
    from simpler.buffer import mint_owner_instance_id, wrap_device_malloc  # noqa: PLC0415
    from simpler.task_interface import DataType  # noqa: PLC0415

    backing = wrap_device_malloc(0x1000, 16, mint_owner_instance_id(), 1)
    wire = backing.tensor(shapes=(4,), dtype=DataType.FLOAT32)
    with pytest.raises(ValueError, match="host control tensor slot 0 requires a HOST Tensor"):
        _submit_host_arg(wire)


def test_existing_host_wire_keeps_default_transfer_outside_control_slot():
    from simpler.buffer import create_host_shared_buffer, mint_owner_instance_id  # noqa: PLC0415
    from simpler.task_interface import DataType, TensorTransfer  # noqa: PLC0415

    backing = create_host_shared_buffer(16, mint_owner_instance_id(), 1)
    try:
        wire = backing.tensor(shapes=(4,), dtype=DataType.FLOAT32)
        args = _submit_host_arg(wire, control=False)
        assert args.tensor(0) == wire
        assert args.transfer(0) == TensorTransfer.H2D
    finally:
        backing.close()


def test_bound_host_orchestration_slices_once_per_input_and_preserves_aliases():
    from types import SimpleNamespace  # noqa: PLC0415

    import pypto.language as pl  # noqa: PLC0415
    from pypto import codegen  # noqa: PLC0415
    from pypto.runtime.distributed_runner import bind_host_tensors  # noqa: PLC0415
    from simpler.task_interface import TensorTransfer  # noqa: PLC0415
    from simpler.worker import Worker, WorkerSpec  # noqa: PLC0415

    size = pl.dynamic("size")

    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(self, x: pl.Tensor[[size, 4], pl.FP32], y: pl.Tensor[[1, 4], pl.FP32]):
            pass

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, x: pl.Tensor[[2, size, 4], pl.FP32], y: pl.Tensor[[1, 8], pl.FP32]):
            for r in pl.range(2):
                row = x[1 - r]
                part = pl.tensor.slice(y, [1, 4], [0, r * 4])
                self.chip(row, part, worker=r)

    module = {}
    source = codegen.DistributedCodegen().generate(Program, host_tensor_indices={"chip": [1]})
    assert "pypto.runtime" not in source and "torch" not in source
    exec(source, module)
    chips = {"chip": 1}
    storage = torch.arange(96, dtype=torch.float32).share_memory_()
    received = []

    def submit(cid, args, config, *, worker):
        received.append((worker, args.tensor(0), args.tensor(1)))
        assert args.transfer(0) == TensorTransfer.H2D
        assert args.transfer(1) == TensorTransfer.NONE

    spec = WorkerSpec(3, children=[WorkerSpec(2, device_id=0)])
    with Worker(spec, platform="a2a3sim", runtime="tensormap_and_ringbuffer", transport="mailbox") as owner:
        for n in (2, 3):
            x = storage[8:].as_strided((2, n, 4), (16, 4, 1))
            y = storage[48:56].reshape(1, 8)
            bound = bind_host_tensors(owner, {"x": x, "y": y})
            received.clear()
            with patch(
                "pypto.runtime.tensor_arg.make_tensor_arg", side_effect=AssertionError("late binding")
            ):
                module["host"](
                    SimpleNamespace(submit_next_level=submit),
                    None,
                    SimpleNamespace(output_prefix=None),
                    tensors=bound,
                    callables=chips,
                    sub_ids={},
                    _keep=[],
                    world_size=2,
                )
            assert [r for r, _, _ in received] == [0, 1]
            for r, row, part in received:
                assert row.buffer.identity == part.buffer.identity
                assert row.shapes == (n, 4)
                assert row.byte_offset == (8 + (1 - r) * 16) * 4
                assert part.byte_offset == (48 + r * 4) * 4
                assert row.strides == x.stride()[1:]
                assert part.strides == y.stride()


@pytest.fixture
def prepared_host_worker():
    """Exercise the real Simpler registration table without starting chip workers."""
    from simpler.worker import Worker, WorkerSpec  # noqa: PLC0415

    spec = WorkerSpec(3, children=[WorkerSpec(2, device_id=0)])
    with Worker(spec, platform="a2a3sim", runtime="tensormap_and_ringbuffer", transport="mailbox") as owner:
        rt = DistributedWorker.__new__(DistributedWorker)
        rt._w = owner
        rt._closed = False
        yield rt


def test_prepared_host_reuses_equivalent_views_without_retaining_storage(prepared_host_worker):
    rt = prepared_host_worker
    info = ParamInfo("x", ParamDirection.In, [4, 4], PyPTOType.FP32)
    x = torch.zeros(4, 4).share_memory_()
    storage_ref = weakref.ref(x.untyped_storage())
    first = rt._bind_prepared_dispatch_arg(info, x)
    x.copy_(torch.ones_like(x))
    with patch.object(rt._w, "make_tensor_arg", side_effect=AssertionError("unexpected rebind")):
        assert rt._bind_prepared_dispatch_arg(info, x.view_as(x)) is first
    del x
    gc.collect()
    assert storage_ref() is None


def test_prepared_host_preserves_tensor_subclass_binding(prepared_host_worker):
    info = ParamInfo("x", ParamDirection.In, [4], PyPTOType.FP32)
    x = torch.zeros(4).share_memory_()
    bind = prepared_host_worker._bind_prepared_dispatch_arg
    first = bind(info, x)
    # A subclass sharing the cached view can override Torch operations.
    assert bind(info, torch.nn.Parameter(x, requires_grad=False)) is not first
    assert bind(info, x) is first


def test_prepared_host_rebinds_changed_view_and_storage(prepared_host_worker):
    rt = prepared_host_worker
    info = ParamInfo("x", ParamDirection.In, [-1, -1], PyPTOType.FP32)
    storage = torch.arange(64, dtype=torch.float32).share_memory_()
    x = storage[:16].view(4, 4)
    bind = rt._bind_prepared_dispatch_arg
    first = bind(info, x)
    x.transpose_(0, 1)
    transposed = bind(info, x)
    assert transposed.strides == (1, 4)
    assert bind(info, x) is transposed
    x.as_strided_((4, 4), (1, 4), 16)
    assert bind(info, x).byte_offset == 64
    x.as_strided_((2, 4), (1, 4), 16)
    assert bind(info, x).shapes == (2, 4)
    flat = storage[:16].view(4, 4)
    assert bind(info, flat.view(torch.int32)).dtype != bind(info, flat).dtype

    # set_ can replace the backing without changing the Python object or its shape.
    replacement = torch.zeros_like(flat).share_memory_()
    flat.set_(replacement.untyped_storage(), 0, (4, 4))
    changed = bind(info, flat)
    assert changed.buffer.identity != first.buffer.identity
    assert bind(info, flat.view_as(flat)) is changed
    flat.set_(torch.zeros_like(flat).untyped_storage(), 0, (4, 4))
    with pytest.raises(TypeError, match="shared memory"):
        bind(info, flat)


def test_prepared_host_cache_does_not_mask_negative_view(prepared_host_worker):
    info = ParamInfo("x", ParamDirection.In, [2], PyPTOType.FP32)
    storage = torch.ones(2, dtype=torch.complex64).share_memory_()
    bind = prepared_host_worker._bind_prepared_dispatch_arg
    normal = bind(info, storage.imag)
    # The lazy sign bit is the only difference in the metadata of these views.
    with pytest.raises(ValueError, match="resolve_neg"):
        bind(info, storage.conj().imag)
    assert bind(info, storage.imag) is normal


def test_prepared_host_failed_rebind_keeps_previous_view(prepared_host_worker):
    rt = prepared_host_worker
    info = ParamInfo("x", ParamDirection.In, [4], PyPTOType.FP32)
    x = torch.zeros(8).share_memory_()
    first = rt._bind_prepared_dispatch_arg(info, x[:4])
    with patch.object(rt._w, "make_tensor_arg", side_effect=ValueError("binding failed")):
        with pytest.raises(ValueError, match="binding failed"):
            rt._bind_prepared_dispatch_arg(info, x[4:])
        assert rt._bind_prepared_dispatch_arg(info, x[:4]) is first
    assert rt._bind_prepared_dispatch_arg(info, x[4:]).byte_offset == 16


@pytest.mark.parametrize("size", [1, 2])
def test_host_binding_rejects_lazy_negative_views(size):
    from pypto.runtime.distributed_runner import bind_host_tensors  # noqa: PLC0415

    storage = torch.tensor([2 + 1j, 4 + 3j], dtype=torch.complex64).share_memory_()
    view = storage.conj().imag[:size]
    assert view.is_neg() and view.is_contiguous() == (size == 1)
    owner = _worker(3)
    with pytest.raises(ValueError, match="resolve_neg"):
        bind_host_tensors(owner, {"x": view})
    owner.make_tensor_arg.assert_not_called()


@pytest.mark.parametrize(
    "dim_name",
    [
        "rows",
        "sum",
        "zip",
        "__host_view",
        "builtins",
        "closing",
        "torch",
        "AddressSpace",
        "BufferCapability",
        "ImportContext",
        "ImportRegistry",
        "MappedArg",
        "HOST_CPU",
    ],
)
def test_host_read_controls_dispatch_from_a_strided_descriptor(dim_name):
    from types import SimpleNamespace  # noqa: PLC0415

    import pypto.language as pl  # noqa: PLC0415
    from pypto import codegen  # noqa: PLC0415
    from simpler.buffer import mint_owner_instance_id, wrap_fork_inherited  # noqa: PLC0415
    from simpler.task_interface import DataType  # noqa: PLC0415

    rows = pl.dynamic(dim_name)

    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(self, x: pl.Tensor[[rows, 2], pl.INT32]):
            pass

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, x: pl.Tensor[[rows, 2], pl.INT32]):
            count = pl.read(x, [1, 1])
            for r in pl.range(count):
                rank = rows - 1 - r
                self.chip(x, worker=rank)

    module = {}
    source = codegen.DistributedCodegen().generate(Program)
    assert "simpler_setup" not in source
    storage = torch.zeros((3, 4), dtype=torch.int32).share_memory_()
    backing = wrap_fork_inherited(storage.data_ptr(), storage.nbytes, mint_owner_instance_id(), 1)
    wire = backing.tensor((3, 4), DataType.INT32)[1:, 1::2]
    with patch.dict("sys.modules", {"simpler_setup": None, "simpler_setup.torch_interop": None}):
        exec(source, module)
        for count in (2, 1):
            storage[2, 3] = count
            ranks = []
            orch = SimpleNamespace(submit_next_level=lambda *_, worker: ranks.append(worker))
            module["host"](
                orch,
                None,
                None,
                tensors={"x": wire},
                callables={"chip": 1},
                sub_ids={},
                _keep=[],
                world_size=2,
            )
            assert ranks == [1 - r for r in range(count)]


def test_host_assemble_maps_strided_aliases_without_setup():
    import pypto.language as pl  # noqa: PLC0415
    from pypto import codegen  # noqa: PLC0415
    from simpler.buffer import (  # noqa: PLC0415
        create_host_shared_buffer,
        mint_owner_instance_id,
        wrap_device_malloc,
        wrap_fork_inherited,
    )
    from simpler.task_interface import DataType  # noqa: PLC0415

    @pl.program
    class Program:
        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, x: pl.Tensor[[2, 4], pl.FP32], out: pl.Out[pl.Tensor[[4, 8], pl.FP32]]):
            out = pl.assemble(out, x, [1, 2])

    module = {}
    source = codegen.DistributedCodegen().generate(Program)
    assert "simpler_setup" not in source and "pypto.runtime" not in source
    assert source.count("ImportRegistry(ImportContext(") == 1

    def run(x, out):
        module["host"](
            None, None, None, tensors={"x": x, "out": out}, callables={}, sub_ids={}, _keep=[], world_size=1
        )

    storage = create_host_shared_buffer(8 * 8 * 4 + 1, mint_owner_instance_id(), 1)
    try:
        wire = storage.tensor((8, 8), DataType.FLOAT32)
        with storage.host_view() as raw:
            torch.frombuffer(raw, dtype=torch.float32, count=64).copy_(torch.arange(64))
        with patch.dict("sys.modules", {"simpler_setup": None, "simpler_setup.torch_interop": None}):
            exec(source, module)
            run(wire[:2, 1::2], wire[3:7])
            device = wrap_device_malloc(1, 32, mint_owner_instance_id(), 2)
            with pytest.raises(ValueError, match="requires a HOST tensor"):
                run(device.tensor((2, 4), DataType.FLOAT32), wire[3:7])
            readonly = torch.zeros((4, 8), dtype=torch.float32)
            backing = wrap_fork_inherited(readonly.data_ptr(), readonly.nbytes, mint_owner_instance_id(), 3)
            with pytest.raises(ValueError, match="DIRECT_STORE"):
                run(wire[:2, 1::2], backing.tensor((4, 8), DataType.FLOAT32))
            assert not readonly.any()

        expected = torch.arange(64, dtype=torch.float32).reshape(8, 8)
        expected[4:6, 2:6] = expected[:2, 1::2]
        with storage.host_view() as raw:
            torch.testing.assert_close(
                torch.frombuffer(raw, dtype=torch.float32, count=64).view(8, 8), expected
            )
    finally:
        storage.close()


def test_bound_tensor_array_keeps_descriptor_identity_and_dynamic_shape():
    from simpler.buffer import AccessMode, create_host_shared_buffer, mint_owner_instance_id  # noqa: PLC0415
    from simpler.task_interface import DataType  # noqa: PLC0415

    params = (
        ParamInfo("w", ParamDirection.In, [-1, 4], PyPTOType.FP32, array_extent=2),
        ParamInfo("x", ParamDirection.In, [-1], PyPTOType.FP32),
    )
    store = create_host_shared_buffer(256, mint_owner_instance_id(), 1, access=AccessMode.READ)
    try:
        a = store.tensor(shapes=(2, 4), dtype=DataType.FLOAT32, byte_offset=16)
        b = store.tensor(shapes=(2, 4), dtype=DataType.FLOAT32, byte_offset=64)
        shared = store.tensor(shapes=(3,), dtype=DataType.FLOAT32)
        supplied = [b, a]
        entry = MagicMock()
        host = SimplerHostCallable(entry, None, ("w", "x"), {}, {}, frozenset(), "test", False, params)
        callback = host.bind(
            tensors={"w": supplied, "x": shared}, callables={}, sub_ids={}, keepalive=[], world_size=2
        )
        supplied.reverse()
        callback(SimpleNamespace(), None, None)
        bound = entry.call_args.kwargs["tensors"]["w"]
        assert bound[0] is b and bound[1] is a
        assert entry.call_args.kwargs["tensors"]["x"] is shared
        with pytest.raises(TypeError, match="dtype"):
            bind_tensor_arrays(params, {"w": [a, store.tensor(shapes=(2, 4), dtype=DataType.FLOAT16)]})
        with pytest.raises(TypeError, match="bound shape"):
            bind_tensor_arrays(params, {"w": [a, store.tensor(shapes=(3, 4), dtype=DataType.FLOAT32)]})
        with pytest.raises(TypeError, match="layout"):
            non_nd = store.tensor(shapes=(2, 4), dtype=DataType.FLOAT32, strides=(1, 2))
            bind_tensor_arrays(params, {"w": [a, non_nd]})
        with pytest.raises(TypeError, match="registered Simpler Tensor"):
            bind_tensor_arrays(params, {"w": [a, 4096]})
        out = ParamInfo("out", ParamDirection.Out, [2, 4], PyPTOType.FP32, array_extent=2)
        with pytest.raises(ValueError, match="writable"):
            bind_tensor_arrays([out], {"out": [a, b]})
    finally:
        store.close()


@pytest.mark.parametrize("batch", [None, 3])
def test_tensor_array_nz_rebinds_logical_shape_without_changing_storage(batch):
    from simpler.buffer import create_host_shared_buffer, mint_owner_instance_id  # noqa: PLC0415
    from simpler.task_interface import DataType  # noqa: PLC0415

    logical = (32, 64) if batch is None else (batch, 32, 64)
    blocked = (batch or 1, 4, 2, 16, 16)
    param = ParamInfo(
        "w",
        ParamDirection.In,
        (1 if batch is None else -1, *blocked[1:]),
        PyPTOType.BF16,
        layout="NZ",
        array_extent=2,
    )
    store = create_host_shared_buffer(32768, mint_owner_instance_id(), 1)
    try:
        # The bytes are already NZ. Only the descriptor changes, once, at binding time.
        a = store.tensor(logical, DataType.BFLOAT16, byte_offset=32)
        b = store.tensor(blocked, DataType.BFLOAT16, byte_offset=16384)
        tensors = {"w": [a, b]}
        bind_tensor_arrays([param], tensors)
        first, second = tensors["w"]
        assert first.shapes == blocked and first.strides == (2048, 512, 256, 16, 1)
        assert first.buffer == a.buffer and first.byte_offset == 32
        assert second is b
        assert a.shapes == logical
        if batch is None:
            padded = store.tensor((32, 64), DataType.BFLOAT16, strides=(80, 1))
            with pytest.raises(TypeError, match="contiguous"):
                bind_tensor_arrays([param], {"w": [padded, b]})
        else:
            wrong_batch = store.tensor((2, 32, 64), DataType.BFLOAT16)
            with pytest.raises(TypeError, match="bound shape"):
                bind_tensor_arrays([param], {"w": [a, wrong_batch]})
    finally:
        store.close()


@pytest.mark.parametrize(
    "dtype,carrier,c0", [(PyPTOType.HF8, torch.uint8, 32), (PyPTOType.UINT16, torch.int16, 16)]
)
def test_unmapped_nz_array_binds_matching_resident_carriers(monkeypatch, dtype, carrier, c0):
    from pypto.ir import param_info  # noqa: PLC0415
    from pypto.runtime.tensor_arg import make_tensor_arg  # noqa: PLC0415
    from simpler.buffer import mint_owner_instance_id, wrap_device_malloc  # noqa: PLC0415
    from simpler.task_interface import DataType  # noqa: PLC0415

    monkeypatch.delitem(param_info._DATATYPE_TO_TORCH, str(dtype), raising=False)
    shape = (1, 64 // c0, 2, 16, c0)
    info = ParamInfo("w", ParamDirection.In, shape, dtype, "NZ", array_extent=2)
    owner = mint_owner_instance_id()
    buffers = [wrap_device_malloc(0x10000 * i, 8192, owner, i) for i in (1, 2)]
    shards = [DeviceTensor(b.base, (32, 64), carrier, buffer=b) for b in buffers]
    wires = tuple(make_tensor_arg(_worker(3), shard) for shard in shards)
    tensors = {"w": wires}
    bind_tensor_arrays([info], tensors)
    for bound, wire in zip(tensors["w"], wires, strict=True):
        assert bound.shapes == shape
        assert bound.dtype == wire.dtype and bound.buffer == wire.buffer

    wrong_width = buffers[1].tensor((32, 64), DataType.FLOAT32)
    with pytest.raises(TypeError, match="dtype"):
        bind_tensor_arrays([info], {"w": [wrong_width, wrong_width]})
    mixed = buffers[1].tensor((32, 64), DataType.INT8 if c0 == 32 else DataType.FLOAT16)
    with pytest.raises(TypeError, match="must match the first element"):
        bind_tensor_arrays([info], {"w": [wires[0], mixed]})
    nd = ParamInfo("w", ParamDirection.In, (32, 64), dtype, "ND", array_extent=2)
    with pytest.raises(TypeError, match="unsupported Simpler dtype"):
        bind_tensor_arrays([nd], {"w": wires})


def test_nz_array_with_torch_mapping_requires_exact_wire_dtype():
    from simpler.buffer import mint_owner_instance_id, wrap_device_malloc  # noqa: PLC0415
    from simpler.task_interface import DataType  # noqa: PLC0415

    info = ParamInfo("w", ParamDirection.In, (1, 4, 2, 16, 16), PyPTOType.BF16, "NZ", array_extent=1)
    wire = wrap_device_malloc(0x10000, 4096, mint_owner_instance_id(), 1).tensor((32, 64), DataType.FLOAT16)
    with pytest.raises(TypeError, match="dtype"):
        bind_tensor_arrays([info], {"w": [wire]})


def test_six_dimensional_host_tensor_keeps_full_view_and_multi_axis_indexing():
    from pypto.runtime.distributed_runner import _bind_host_tensor  # noqa: PLC0415
    from simpler.buffer import mint_owner_instance_id, wrap_fork_inherited  # noqa: PLC0415

    storage = torch.empty((3, 3, 2, 4, 1, 8), dtype=torch.float32)
    source = storage[1:]
    backing = wrap_fork_inherited(storage.data_ptr(), storage.nbytes, mint_owner_instance_id(), 1)
    worker = _worker(3)
    worker.make_tensor_arg.side_effect = lambda t, **kw: backing.tensor(
        byte_offset=t.data_ptr() - storage.data_ptr(), **kw
    )
    bound = _bind_host_tensor(worker, source)
    worker.make_tensor_arg.assert_called_once()
    assert bound.shapes == tuple(source.shape)
    assert bound.strides == source.stride()
    assert bound[1, 2, :, :, 0, :].shapes == (2, 4, 8)
    assert bound[1, 2, :, :, 0, :].byte_offset == source[1, 2].data_ptr() - storage.data_ptr()
    assert bound[0].byte_offset == storage[0].nbytes
    assert bound[1].byte_offset == 2 * storage[0].nbytes
    assert bound[1].shapes == tuple(source.shape[1:])
    assert bound[1].strides == source.stride()[1:]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
