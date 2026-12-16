# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L3 distributed st: a leading-dim-stacked ``[B, N, M]`` weight uploaded once and
made resident per card via :meth:`DistributedWorker.alloc_stacked_tensor`.

A HOST orchestrator slices a ``[B, N, M]`` weight along its leading dimension and
dispatches a per-rank ``f = a + b`` child, where ``a`` / ``f`` are per-call host
IO and ``b`` is the stacked resident weight. ``b`` is uploaded **once** (shard
``i`` to card ``worker_ids[i]``) and reused across multiple dispatches, exactly
like the single-card resident weight in ``test_l3_device_tensor.py`` but spread
across cards.

For the shared-memory source, residency is proven the same way as the single-card
test: after uploading the stack, the host source buffer is zeroed, so a kernel
re-reading host memory would compute ``a + 0``. For an ordinary inherited
source, where parent writes are copy-on-write, the test instruments Host tensor
conversion and rejects any dispatch-time read from the source storage.

Two placements are covered:

* :meth:`test_identity` — canonical ``for r in range(world_size): child(x[r],
  worker=r)``; shard ``i`` resides on card ``i`` (default ``worker_ids``).
* :meth:`test_permuted` — a non-identity placement: the orchestrator dispatches
  ``x[0]`` to card 1 and ``x[1]`` to card 0 (literal ``worker=``), so the
  stack must be uploaded with ``worker_ids=[1, 0]`` to keep each shard on the card
  its consumer runs on.
"""

import sys
from dataclasses import replace
from inspect import signature

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from pypto.ir import DistributedConfig
from pypto.runtime import DeviceTensor, DistributedWorker, StackedDeviceTensor

N_RANKS = 2
DIM = 128


@pl.jit.incore
def tile_add(
    a: pl.Tensor[[DIM, DIM], pl.FP32],
    b: pl.Tensor[[DIM, DIM], pl.FP32],
    f: pl.Out[pl.Tensor[[DIM, DIM], pl.FP32]],
) -> pl.Tensor[[DIM, DIM], pl.FP32]:
    tile_a = pl.load(a, [0, 0], [DIM, DIM])
    tile_b = pl.load(b, [0, 0], [DIM, DIM])
    tile_f = pl.add(tile_a, tile_b)
    return pl.store(tile_f, [0, 0], f)


@pl.jit
def chip_add(
    a: pl.Tensor[[DIM, DIM], pl.FP32],
    b: pl.Tensor[[DIM, DIM], pl.FP32],
    f: pl.Out[pl.Tensor[[DIM, DIM], pl.FP32]],
) -> pl.Tensor[[DIM, DIM], pl.FP32]:
    return tile_add(a, b, f)


@pl.jit.host
def stacked_identity(
    a: pl.Tensor[[N_RANKS, DIM, DIM], pl.FP32],
    b: pl.Tensor[[N_RANKS, DIM, DIM], pl.FP32],
    f: pl.Out[pl.Tensor[[N_RANKS, DIM, DIM], pl.FP32]],
) -> None:
    for r in pl.range(pld.world_size()):
        chip_add(a[r], b[r], f[r], worker=r)


@pl.jit.host
def stacked_permuted(
    a: pl.Tensor[[N_RANKS, DIM, DIM], pl.FP32],
    b: pl.Tensor[[N_RANKS, DIM, DIM], pl.FP32],
    f: pl.Out[pl.Tensor[[N_RANKS, DIM, DIM], pl.FP32]],
) -> None:
    # Keep each shard on its consumer's rank via worker_ids=[1, 0].
    chip_add(a[0], b[0], f[0], worker=1)
    chip_add(a[1], b[1], f[1], worker=0)


def _run_stacked(
    test_config,
    device_ids,
    program,
    worker_ids,
    *,
    inherited_source=False,
    monkeypatch=None,
    l2_transport=None,
):
    """Upload a [N_RANKS, DIM, DIM] weight once via alloc_stacked_tensor, dispatch
    twice with different per-call inputs, and assert ``f == a + b`` each time."""
    # Shared-memory IO, allocated before worker creation so the forked chip
    # workers inherit the mappings.
    host_a = torch.zeros((N_RANKS, DIM, DIM), dtype=torch.float32).share_memory_()
    host_f = torch.zeros((N_RANKS, DIM, DIM), dtype=torch.float32).share_memory_()
    # Distinct per-shard weight so a wrong shard->card placement is caught.
    host_b = torch.empty((N_RANKS, DIM, DIM), dtype=torch.float32)
    if not inherited_source:
        host_b.share_memory_()
    for i in range(N_RANKS):
        host_b[i].fill_(10.0 + i)  # shard i holds 10 + i
    # D2H read-back destination — like every host buffer the forked worker writes,
    # it must be shared memory allocated BEFORE prepare() (see copy_stacked_from).
    host_readback = torch.zeros((N_RANKS, DIM, DIM), dtype=torch.float32).share_memory_()

    compiled = program.compile(
        host_a,
        host_b,
        host_f,
        config=replace(test_config, distributed_config=DistributedConfig(device_ids=device_ids[:N_RANKS])),
    )
    worker = (
        DistributedWorker(compiled, inherited_host_tensors=[host_b])
        if inherited_source
        else compiled.prepare(l2_transport=l2_transport)
    )
    with worker as rt:
        weight = rt.alloc_stacked_tensor(host_b, worker_ids=worker_ids)
        assert isinstance(weight, StackedDeviceTensor)  # fail fast if the API contract changes
        if inherited_source:
            rt.release_inherited_host_tensor_refs()
        else:
            # Shared-memory writes are visible to the forked workers, so this
            # detects any dispatch-time re-read of the upload source.
            host_b.zero_()
        host_tensor_args = []
        if inherited_source:
            assert monkeypatch is not None
            from simpler_setup import torch_interop  # pyright: ignore[reportMissingImports]  # noqa: PLC0415

            make_tensor_arg = torch_interop.make_tensor_arg

            def record_host_tensor_arg(worker, arg):
                host_tensor_args.append(arg)
                return make_tensor_arg(worker, arg)

            monkeypatch.setattr(torch_interop, "make_tensor_arg", record_host_tensor_arg)
        try:
            for host_a_val in (2.0, 7.0):
                host_a.fill_(host_a_val)
                host_f.zero_()
                rt(host_a, weight, host_f)

                expected = torch.empty((N_RANKS, DIM, DIM), dtype=torch.float32)
                for i in range(N_RANKS):
                    expected[i].fill_(host_a_val + 10.0 + i)  # a + (10 + i)
                torch.testing.assert_close(host_f, expected, rtol=1e-5, atol=1e-5)

            if inherited_source:
                expected_host_storage_ptrs = {
                    host_a.untyped_storage().data_ptr(),
                    host_f.untyped_storage().data_ptr(),
                }
                assert host_tensor_args
                for arg in host_tensor_args:
                    assert isinstance(arg, torch.Tensor)
                    assert arg.untyped_storage().data_ptr() in expected_host_storage_ptrs

            # Read the resident stack back to the host (D2H). The kernel only
            # reads ``b``, so each shard still holds ``10 + i`` after dispatch.
            host_readback.zero_()
            rt.copy_stacked_from(weight, host_readback)
            for i in range(N_RANKS):
                torch.testing.assert_close(
                    host_readback[i], torch.full((DIM, DIM), 10.0 + i), rtol=1e-5, atol=1e-5
                )
        finally:
            rt.free_stacked_tensor(weight)


class TestL3StackedDeviceTensor:
    """L3 distributed runtime: per-card resident stacked weight, reused across dispatches."""

    def test_identity(self, test_config, device_ids):
        """Default ``worker_ids=range(B)`` with a ``worker=r`` orchestrator."""
        if len(device_ids) < N_RANKS:
            pytest.skip(f"stacked-device-tensor identity needs {N_RANKS} devices, got {device_ids}")
        _run_stacked(test_config, device_ids, stacked_identity, worker_ids=None)

    def test_identity_inherited_source(self, test_config, device_ids, monkeypatch):
        """Upload from registered ordinary CPU storage, then release its parent reference."""
        if len(device_ids) < N_RANKS:
            pytest.skip(f"stacked-device-tensor identity needs {N_RANKS} devices, got {device_ids}")
        _run_stacked(
            test_config,
            device_ids,
            stacked_identity,
            worker_ids=None,
            inherited_source=True,
            monkeypatch=monkeypatch,
        )

    def test_permuted(self, test_config, device_ids):
        """Non-identity ``worker_ids=[1, 0]`` matching a permuted ``worker=`` dispatch."""
        if len(device_ids) < N_RANKS:
            pytest.skip(f"stacked-device-tensor permuted needs {N_RANKS} devices, got {device_ids}")
        _run_stacked(test_config, device_ids, stacked_permuted, worker_ids=[1, 0], l2_transport="mailbox")

    def test_mpi_buffer_handles(self, test_config, device_ids):
        """Round trip two MPI ranks' owned buffers through resident CHIP tasks."""
        platform = test_config.platform
        if platform not in ("a2a3", "a2a3sim") or len(device_ids) < N_RANKS:
            pytest.skip("requires two A3 devices or simulator ranks")
        import _task_interface  # noqa: PLC0415 - optional Simpler native binding
        from pypto.runtime.task_interface import device_tensor_to_chip_tensor  # noqa: PLC0415
        from simpler.worker import Worker  # noqa: PLC0415 - required only on the selected platforms

        # Check the runtime's API before starting a worker. A regression in
        # PyPTO's transport selection must still fail the assertions below.
        if "device_ips" not in signature(Worker).parameters:
            pytest.skip("requires a Simpler runtime with default L3 Direct MPI")
        pytest.importorskip("mpi4py")
        if not hasattr(_task_interface, "_MpiDirectProgress"):
            pytest.skip("requires a Simpler binding built with MPI development libraries")
        a = torch.ones((N_RANKS, DIM, DIM), dtype=torch.float32).share_memory_()
        b = 2 * torch.ones_like(a)
        actual = torch.empty_like(a).share_memory_()
        dc = DistributedConfig(device_ids=device_ids[:N_RANKS])
        compiled = stacked_identity.compile(
            a,
            b,
            actual,
            config=replace(test_config, distributed_config=dc),
        )
        with compiled.prepare() as worker:
            left = worker.alloc_stacked_tensor(a)
            right = worker.alloc_stacked_tensor(b)
            out = StackedDeviceTensor(
                [worker.alloc_tensor((DIM, DIM), a.dtype, worker_id=rank) for rank in range(N_RANKS)],
                a.shape,
                range(N_RANKS),
            )
            shard = left.shards[1]
            assert type(shard) is DeviceTensor and shard.is_mpi and shard.buffer.base == 0
            with pytest.raises(TypeError, match="ChipTensor requires a device pointer"):
                device_tensor_to_chip_tensor(shard)
            assert right.shards[1].buffer is not shard.buffer
            a[1, 0].fill_(5)
            worker.copy_to(shard, a[1, 0])
            worker.run(compiled, left, right, out)
            worker.copy_stacked_from(out, actual)
            torch.testing.assert_close(actual, a + b)
            actual.zero_()
            worker.run(compiled, a, right, actual)
            torch.testing.assert_close(actual, a + b)

            with pytest.raises(ValueError, match="different rank"):
                worker.free_tensor(shard, worker_id=0)
            worker.free_stacked_tensor(left)
            worker.free_stacked_tensor(left)
            with pytest.raises(ValueError, match="not a live allocation"):
                worker.copy_from(torch.empty_like(a[1]), shard)
            worker.free_stacked_tensor(right)
            worker.free_stacked_tensor(out)


if __name__ == "__main__":
    pytest.main([__file__, "-v", *sys.argv[1:]])
