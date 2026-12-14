# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Kernel argument packing stays independent of the program tensor adapter."""

import ctypes
import weakref

import pytest
from pypto.ir.param_info import ParamInfo
from pypto.pypto_core import DataType
from pypto.pypto_core.ir import ParamDirection
from pypto.runtime.kernel.arguments import BorrowedArguments
from pypto.torch.interop import CallSignature


def _frame(tensors, scalars=()):
    params = [
        ParamInfo(f"x{i}", ParamDirection.In, tuple(tensor.shape), DataType.FP32)
        for i, tensor in enumerate(tensors)
    ] + [ParamInfo(f"s{i}", ParamDirection.In, None, dtype) for i, (dtype, _) in enumerate(scalars)]
    return CallSignature(params, platform="a2a3").describe_call([*tensors, *(value for _, value in scalars)])


def test_kernel_packer_never_enters_program_helpers(eager_env, monkeypatch):
    from pypto.runtime import runner, tensor_arg  # noqa: PLC0415

    env = eager_env
    env.init()
    session = env.state.bound_worker(env.state.require_config())
    first, second = env.tensor(), env.tensor()
    frame = _frame(
        [first, second],
        [(DataType.INT32, -7), (DataType.UINT64, 2**63 + 1), (DataType.FP32, 1.25), (DataType.BOOL, True)],
    )
    monkeypatch.setattr(tensor_arg, "make_tensor_arg", lambda *a, **kw: pytest.fail("program tensor helper"))
    monkeypatch.setattr(runner, "_coerced_to_orch_args", lambda *a, **kw: pytest.fail("program packer"))
    arguments = BorrowedArguments(frame, session.sources, session.device_location)
    args = arguments.task_args
    assert [type(v) for v in args.scalars] == [ctypes.c_int32, ctypes.c_uint64, ctypes.c_float, ctypes.c_bool]
    assert [v.value for v in args.scalars] == [-7, 2**63 + 1, 1.25, True]
    assert [view.buffer.address for view, _ in args.tensors] == [
        first.untyped_storage().data_ptr(),
        second.untyped_storage().data_ptr(),
    ]
    assert args.transfers == ["NONE", "NONE"]
    arguments.release()
    env.state.close()


@pytest.mark.parametrize(
    ("platform", "runtime"),
    [("a2a3", "tensormap_and_ringbuffer"), ("a2a3", "host_build_graph"), ("a5", "host_build_graph")],
)
def test_external_storage_leases_span_multiple_calls(eager_env, platform, runtime):
    env = eager_env
    env.init(platform=platform, runtime=runtime)
    worker = env.workers[0]
    pool, location = env.state.bound_worker(env.state.require_config()).sources, worker.device_location
    base = env.tensor((32, 16))
    view = base[16:]
    first = BorrowedArguments(_frame([base, view]), pool, location)
    second = BorrowedArguments(_frame([view]), pool, location)
    args = first.task_args
    assert len(env.buffers) == 1
    assert args.tensors[0][0].buffer is args.tensors[1][0].buffer
    assert args.tensors[1][0].byte_offset == 16 * 16 * 4
    lease = weakref.ref(next(iter(pool._sources.values())).lease)
    first.release()
    assert lease() is not None
    assert len(worker.storage_owners) == int(platform == "a2a3")
    assert not env.buffers[0].closed
    second.release()
    assert lease() is None
    assert not worker.storage_owners
    assert env.buffers[0].closed
    env.state.close()


def test_registration_refusal_unwinds_prior_source_without_fallback(eager_env, monkeypatch):
    env = eager_env
    env.init()
    session = env.state.bound_worker(env.state.require_config())
    worker = session.worker
    register = worker.register_device_storage

    def refuse_second(owner, **kwargs):
        if worker.storage_owners:
            raise ValueError("storage rejected")
        return register(owner, **kwargs)

    monkeypatch.setattr(worker, "register_device_storage", refuse_second)
    with pytest.raises(ValueError, match="storage rejected"):
        BorrowedArguments(_frame([env.tensor(), env.tensor()]), session.sources, session.device_location)
    assert len(env.buffers) == 1 and env.buffers[0].closed
    assert not worker.storage_owners and not session.sources._sources
    assert not env.runs and not env.queue
    env.state.close()


@pytest.mark.parametrize("close_fails", [False, True])
def test_partial_argument_construction_rolls_back_or_retains_storage(eager_env, monkeypatch, close_fails):
    env = eager_env
    env.init()
    pool = env.state.bound_worker(env.state.require_config()).sources
    tensor = env.tensor()

    def fail_scalar(self, value):
        if close_fails:
            env.buffers[0].close_error = RuntimeError("source close failed")
        raise ValueError("scalar packing failed")

    monkeypatch.setattr(env.api.TaskArgs, "add_scalar", fail_scalar)
    with pytest.raises((ValueError, RuntimeError), match="scalar packing failed|source close failed"):
        BorrowedArguments(_frame([tensor], [(DataType.INT32, 1)]), pool, env.workers[0].device_location)
    assert not env.runs and not env.queue
    assert env.buffers[0].closed is not close_fails
    if close_fails:
        storage = tensor.untyped_storage()
        assert pool._sources[(storage.data_ptr(), storage.nbytes())].storage is storage
        env.buffers[0].close_error = None
        pool.close()
    assert not pool._sources
    env.state.close()


@pytest.mark.parametrize("same_call", [False, True])
def test_distinct_owners_of_the_same_address_are_not_aliased(eager_env, same_call):
    import torch  # noqa: PLC0415
    from torch.utils.dlpack import from_dlpack  # noqa: PLC0415

    env = eager_env
    env.init()
    session = env.state.bound_worker(env.state.require_config())
    base = env.tensor()
    alias = from_dlpack(base.as_subclass(torch.Tensor)).as_subclass(type(base))
    assert base.data_ptr() == alias.data_ptr()
    assert base.untyped_storage() is not alias.untyped_storage()
    pool, location = session.sources, session.device_location
    first = None if same_call else BorrowedArguments(_frame([base]), pool, location)
    with pytest.raises(ValueError, match="Distinct Torch storage owners"):
        BorrowedArguments(_frame([base, alias] if same_call else [alias]), pool, location)
    if first is not None:
        assert not env.buffers[0].closed
        first.release()
    assert env.buffers[0].closed and not pool._sources
    env.state.close()


def test_storage_rebind_and_failed_release_keep_original_lease(eager_env):
    env = eager_env
    env.init()
    session = env.state.bound_worker(env.state.require_config())
    tensor = env.tensor()
    frame = _frame([tensor])
    args = BorrowedArguments(frame, session.sources, session.device_location)
    lease = weakref.ref(next(iter(session.sources._sources.values())).lease)
    args.validate_storage(frame)
    tensor.set_(env.tensor())
    with pytest.raises(ValueError, match="storage owner changed"):
        args.validate_storage(frame)
    env.buffers[0].close_error = RuntimeError("busy")
    with pytest.raises(RuntimeError, match="busy"):
        args.release()
    assert session.worker.storage_owners
    assert lease() is not None
    env.buffers[0].close_error = None
    args.release()
    args.release()
    assert lease() is None and not session.sources._sources
    assert not session.worker.storage_owners
    env.state.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
