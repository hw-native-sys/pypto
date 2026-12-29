# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Verify direct L2 dispatch builds worker-owned wire ``TaskArgs``.

The high-level simpler ``Worker.run`` contract accepts ``TaskArgs`` containing
address-free ``Tensor`` values. It must never receive the direct-chip
``ChipStorageTaskArgs`` / ``ChipTensor`` pair.
"""

import ctypes
import sys
from enum import Enum, auto
from types import ModuleType
from unittest.mock import MagicMock, patch

import pypto.runtime as runtime_module
import pytest
import torch
from pypto.runtime import DeviceTensor


class FakeTag(Enum):
    INPUT = auto()
    OUTPUT_EXISTING = auto()
    INOUT = auto()


class FakeBuffer:
    def __init__(self, base: int) -> None:
        self.base = base
        self.tensor_calls: list[tuple[tuple[int, ...], object]] = []
        self.wire_tensor = MagicMock(name=f"Tensor(0x{base:x})")

    def tensor(self, *, shapes, dtype):
        self.tensor_calls.append((tuple(shapes), dtype))
        return self.wire_tensor


@pytest.fixture
def task_args_fixture():
    task_args = MagicMock(name="TaskArgs")
    owner = MagicMock(name="simpler_worker")
    task_interface = ModuleType("pypto.runtime.task_interface")
    setattr(task_interface, "TaskArgs", MagicMock(return_value=task_args))
    setattr(task_interface, "Tensor", type("Tensor", (), {}))
    setattr(task_interface, "TensorArgType", FakeTag)
    setattr(task_interface, "scalar_to_uint64", lambda scalar: int(scalar.value))
    setattr(task_interface, "torch_dtype_to_datatype", lambda dtype: dtype)

    simpler_setup = ModuleType("simpler_setup")
    simpler_setup.__path__ = []
    torch_interop = ModuleType("simpler_setup.torch_interop")
    setattr(torch_interop, "make_tensor_arg", MagicMock(name="make_tensor_arg"))
    setattr(simpler_setup, "torch_interop", torch_interop)

    from pypto.runtime.tensor_arg import _modules  # noqa: PLC0415

    _modules.cache_clear()
    with (
        patch.dict(
            sys.modules,
            {
                "pypto.runtime.task_interface": task_interface,
                "simpler_setup": simpler_setup,
                "simpler_setup.torch_interop": torch_interop,
            },
        ),
        patch.object(runtime_module, "task_interface", task_interface, create=True),
    ):
        yield task_args, owner
    _modules.cache_clear()


def test_host_tensor_uses_worker_aware_tensor_helper(task_args_fixture):
    task_args, owner = task_args_fixture
    host = torch.zeros(4, 4, dtype=torch.float32)
    wire_tensor = MagicMock(name="wire_tensor")

    with patch("simpler_setup.torch_interop.make_tensor_arg", return_value=wire_tensor) as make:
        from pypto.runtime.runner import _coerced_to_orch_args  # noqa: PLC0415

        result = _coerced_to_orch_args([host], owner, tensor_directions=("IN",))

    assert result is task_args
    make.assert_called_once_with(owner, host)
    task_args.add_tensor.assert_called_once_with(wire_tensor, FakeTag.INPUT)


def test_device_tensor_uses_retained_buffer_tensor(task_args_fixture):
    task_args, raw_worker = task_args_fixture
    buffer = FakeBuffer(0xABCD)
    device_tensor = DeviceTensor(buffer.base, (8, 16), torch.float16, buffer=buffer)

    from pypto.runtime.runner import _coerced_to_orch_args  # noqa: PLC0415
    from pypto.runtime.tensor_arg import bind_tensor_arg_owner  # noqa: PLC0415

    pypto_owner = MagicMock(name="pypto_owner")
    bind_tensor_arg_owner(raw_worker, pypto_owner)

    _coerced_to_orch_args([device_tensor], raw_worker, tensor_directions=("OUT",))

    pypto_owner._require_owned_resident_tensor.assert_called_once_with(device_tensor, "Tensor argument")
    assert len(buffer.tensor_calls) == 1
    shapes, _dtype = buffer.tensor_calls[0]
    assert shapes == (8, 16)
    task_args.add_tensor.assert_called_once_with(buffer.wire_tensor, FakeTag.OUTPUT_EXISTING)


def test_raw_pointer_device_tensor_is_rejected(task_args_fixture):
    _task_args, owner = task_args_fixture
    raw = DeviceTensor(0xABCD, (8,), torch.float16)

    from pypto.runtime.runner import _coerced_to_orch_args  # noqa: PLC0415

    with pytest.raises(ValueError, match="raw-pointer DeviceTensor"):
        _coerced_to_orch_args([raw], owner)


def test_tensors_keep_order_and_scalars_use_separate_pool(task_args_fixture):
    task_args, owner = task_args_fixture
    first = torch.zeros(2, dtype=torch.float32)
    second = torch.ones(2, dtype=torch.float32)
    scalar = ctypes.c_int32(7)
    wire_first = MagicMock(name="wire_first")
    wire_second = MagicMock(name="wire_second")

    with patch("simpler_setup.torch_interop.make_tensor_arg", side_effect=[wire_first, wire_second]):
        from pypto.runtime.runner import _coerced_to_orch_args  # noqa: PLC0415

        _coerced_to_orch_args([first, scalar, second], owner, tensor_directions=("IN", "INOUT"))

    assert task_args.add_tensor.call_args_list[0].args == (wire_first, FakeTag.INPUT)
    assert task_args.add_tensor.call_args_list[1].args == (wire_second, FakeTag.INOUT)
    assert task_args.add_scalar.call_count == 1


def test_host_control_transfer_leaves_device_data_uploaded(request):
    from pypto.runtime.runner import _coerced_to_orch_args  # noqa: PLC0415

    TensorTransfer = pytest.importorskip("simpler.buffer").TensorTransfer

    # Import native bindings before patch.dict snapshots sys.modules.
    task_args, owner = request.getfixturevalue("task_args_fixture")
    with patch("simpler_setup.torch_interop.make_tensor_arg", side_effect=["data", "control"]):
        _coerced_to_orch_args(
            [torch.zeros(4), ctypes.c_int32(7), torch.ones(2)], owner, [1], tensor_directions=("IN", "IN")
        )
    assert task_args.add_tensor.call_args_list[0].args == ("data", FakeTag.INPUT)
    assert task_args.add_tensor.call_args_list[0].kwargs == {}
    assert task_args.add_tensor.call_args_list[1].args == ("control", FakeTag.INPUT)
    assert task_args.add_tensor.call_args_list[1].kwargs == {"transfer": TensorTransfer.NONE}


def test_device_tensor_cannot_supply_host_control(task_args_fixture):
    from pypto.runtime.runner import _coerced_to_orch_args  # noqa: PLC0415

    _, owner = task_args_fixture
    device = DeviceTensor(0xABCD, (8,), torch.int32)
    with pytest.raises(ValueError, match="host control flow; pass a CPU tensor"):
        _coerced_to_orch_args([device], owner, [0])


def test_real_runtime_preserves_host_control_transfer():
    pytest.importorskip("simpler.task_interface")
    from pypto.runtime.runner import _coerced_to_orch_args  # noqa: PLC0415

    buffer_module = pytest.importorskip("simpler.buffer")
    TensorTransfer = buffer_module.TensorTransfer
    DataType = pytest.importorskip("simpler.task_interface").DataType

    host = torch.ones(4)
    backing = buffer_module.wrap_fork_inherited(
        host.data_ptr(), 16, buffer_module.mint_owner_instance_id(), 1
    )
    try:
        tensor = backing.tensor(shapes=(4,), dtype=DataType.FLOAT32)
        with patch("pypto.runtime.tensor_arg.make_tensor_arg", return_value=tensor):
            args = _coerced_to_orch_args(
                [host, ctypes.c_int32(7), host], object(), [1], tensor_directions=("IN", "IN")
            )
        assert args.transfer(0) == TensorTransfer.H2D
        assert args.transfer(1) == TensorTransfer.NONE
        assert args.tensor(0).buffer == args.tensor(1).buffer
    finally:
        backing.close()


@pytest.mark.parametrize("signature_size", [0, 1, 4])
def test_native_l2_task_tags_follow_callable_signature(signature_size):
    """Missing signature entries retain upload and copyback, including on legacy artifacts."""
    ti = pytest.importorskip("simpler.task_interface")
    worker_module = pytest.importorskip("simpler.worker")
    from pypto.runtime.runner import _coerced_to_orch_args  # noqa: PLC0415

    direction = ti.ArgDirection
    tag = ti.TensorArgType
    signature = [direction.IN, direction.OUT, direction.INOUT, direction.SCALAR][:signature_size]
    chip = ti.ChipCallable.build(signature=signature, func_name="call", binary=b"x", children=[])
    src, out, acc = torch.ones(4), torch.zeros(4), torch.ones(4)
    worker = worker_module.Worker(worker_module.WorkerSpec(2, device_id=0))
    try:
        args = _coerced_to_orch_args([src, ctypes.c_int32(7), out, acc], worker, chip_callable=chip)
        expected = [tag.INPUT, tag.OUTPUT_EXISTING, tag.INOUT]
        assert [args.tag(i) for i in range(3)] == [
            expected[i] if i < signature_size else tag.INOUT for i in range(3)
        ]
        assert args.scalar(0) == 7
    finally:
        worker.close()
