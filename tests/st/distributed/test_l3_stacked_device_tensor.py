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

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from harness import st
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
    b: pl.Array[N_RANKS, pl.Tensor[[DIM, DIM], pl.FP32]],
    f: pl.Out[pl.Tensor[[N_RANKS, DIM, DIM], pl.FP32]],
) -> None:
    for r in pl.range(pld.world_size()):
        chip_add(a[r], b[r], f[r], worker=r)


@pl.jit.host
def stacked_permuted(
    a: pl.Tensor[[N_RANKS, DIM, DIM], pl.FP32],
    b: pl.Array[N_RANKS, pl.Tensor[[DIM, DIM], pl.FP32]],
    f: pl.Out[pl.Tensor[[N_RANKS, DIM, DIM], pl.FP32]],
) -> None:
    # Keep each shard on its consumer's rank via worker_ids=[1, 0].
    chip_add(a[0], b[0], f[0], worker=1)
    chip_add(a[1], b[1], f[1], worker=0)


@pl.jit.host
def stacked_all_resident(
    a: pl.Array[N_RANKS, pl.Tensor[[DIM, DIM], pl.FP32]],
    b: pl.Array[N_RANKS, pl.Tensor[[DIM, DIM], pl.FP32]],
    f: pl.Out[pl.Array[N_RANKS, pl.Tensor[[DIM, DIM], pl.FP32]]],
) -> None:
    for r in pl.range(pld.world_size()):
        chip_add(a[r], b[r], f[r], worker=r)


@pl.jit.host
def array_spmd(
    a: pl.Tensor[[N_RANKS, DIM, DIM], pl.FP32],
    b: pl.Array[N_RANKS, pl.Tensor[[DIM, DIM], pl.FP32]],
    f: pl.Out[pl.Array[N_RANKS, pl.Tensor[[DIM, DIM], pl.FP32]]],
) -> None:
    with pld.spmd([1, 0]):
        r = pld.rank_idx()
        chip_add(a[1 - r], b[r], f[r])


@pl.jit.host
def array_spmd_overwrite(
    a: pl.Tensor[[N_RANKS, DIM, DIM], pl.FP32],
    b: pl.Array[N_RANKS, pl.Tensor[[DIM, DIM], pl.FP32]],
    f: pl.Out[pl.Array[N_RANKS, pl.Tensor[[DIM, DIM], pl.FP32]]],
) -> None:
    # The same CHIP runs with OUT then INOUT. No explicit wait connects them.
    with pld.spmd([1, 0]) as _first:
        r = pld.rank_idx()
        chip_add(a[r], b[r], f[r])
    with pld.spmd([1, 0]):
        r = pld.rank_idx()
        chip_add(a[1 - r], b[r], f[r])


@pl.jit.incore
def nz_product(
    x: pl.Tensor[[16, 64], pl.FP16],
    w: pl.Tensor[[32, 64], pl.FP16, pl.NZ],
    out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
) -> pl.Tensor[[16, 32], pl.FP32]:
    xt = pl.load(x, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
    wt = pl.load(w, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
    return pl.store(pl.matmul(xt, pl.tile.transpose_view(wt)), [0, 0], out)


@pl.jit
def chip_nz_product(
    x: pl.Tensor[[16, 64], pl.FP16],
    w: pl.Tensor[[32, 64], pl.FP16, pl.NZ],
    out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
) -> pl.Tensor[[16, 32], pl.FP32]:
    return nz_product(x, w, out)


@pl.jit.host
def array_nz_spmd(
    x: pl.Tensor[[N_RANKS, 16, 64], pl.FP16],
    w: pl.Array[N_RANKS, pl.Tensor[[32, 64], pl.FP16, pl.NZ]],
    out: pl.Out[pl.Tensor[[N_RANKS, 16, 32], pl.FP32]],
) -> None:
    with pld.spmd([1, 0]):
        r = pld.rank_idx()
        chip_nz_product(x[r], w[r], out[r])


_ARRAY_SPMD_CASE = st.case(array_spmd, name="l3_array_spmd")
_ARRAY_NZ_SPMD_CASE = st.case(array_nz_spmd, name="l3_array_nz_spmd")
_STACKED_IDENTITY_CASE = st.case(stacked_identity, name="l3_stacked_identity")
_ALL_RESIDENT_CASE = st.case(stacked_all_resident, name="l3_stacked_all_resident")
_STACKED_PERMUTED_CASE = st.case(stacked_permuted, name="l3_stacked_permuted")


def _run_stacked(
    compiled,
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


@pytest.mark.multi_card(2)
@pytest.mark.stages("compile")
class TestL3StackedDeviceTensor:
    """L3 distributed runtime: per-card resident stacked weight, reused across dispatches."""

    @st.cases(_ARRAY_SPMD_CASE)
    def test_spmd_array(self, case_run):
        """Reverse host rows, then add independently placed resident weights."""
        self._check_spmd_array(case_run.compiled)

    @st.cases(st.case(array_spmd_overwrite, name="l3_array_spmd_overwrite"))
    def test_spmd_array_overwrite(self, case_run, monkeypatch):
        """Two 128 KiB input snapshots must fit sequentially in a 192 KiB ring."""
        from simpler.worker import Worker  # noqa: PLC0415

        init = Worker.__init__

        def small_heap(worker, *args, **kwargs):
            init(worker, *args, **kwargs, heap_ring_size=192 * 1024)

        monkeypatch.setattr(Worker, "__init__", small_heap)
        self._check_spmd_array(case_run.compiled)

    @staticmethod
    def _check_spmd_array(compiled):
        shape = (N_RANKS, DIM, DIM)
        a = torch.arange(N_RANKS * DIM * DIM, dtype=torch.float32).reshape(shape).share_memory_()
        b = torch.stack([torch.full((DIM, DIM), value) for value in (11.0, 29.0)]).share_memory_()
        result = torch.zeros_like(a).share_memory_()
        with compiled.prepare() as rt:
            weights = rt.alloc_stacked_tensor(b, worker_ids=[1, 0])
            outputs = rt.alloc_stacked_tensor(result, worker_ids=[1, 0])
            try:
                for _ in range(2):
                    a.add_(3.0)
                    rt(a, weights, outputs)
                    rt.copy_stacked_from(outputs, result)
                    torch.testing.assert_close(result, a.flip(0) + b)
            finally:
                rt.free_stacked_tensor(outputs)
                rt.free_stacked_tensor(weights)

    @st.cases(_ARRAY_NZ_SPMD_CASE)
    def test_spmd_nz_array(self, case_run):
        """Logical and blocked descriptors must address the same per-worker NZ bytes."""
        rng = torch.Generator().manual_seed(72)
        x = torch.randint(-3, 4, (N_RANKS, 16, 64), generator=rng).half().share_memory_()
        w = torch.randint(-3, 4, (N_RANKS, 32, 64), generator=rng).half()
        expected = x.float() @ w.float().transpose(1, 2)
        # Pack each matrix separately. The leading rank never participates in NZ blocking.
        packed = w.reshape(N_RANKS, 2, 16, 4, 16).permute(0, 3, 1, 2, 4).contiguous().share_memory_()
        out = torch.empty_like(expected).share_memory_()
        with case_run.compiled.prepare(l2_transport="mailbox") as rt:
            for local_shape in ((32, 64), (1, 4, 2, 16, 16)):
                weights = rt.alloc_stacked_tensor(packed.view(N_RANKS, *local_shape), worker_ids=[1, 0])
                try:
                    out.zero_()
                    rt(x, weights, out)
                    torch.testing.assert_close(out, expected, rtol=0, atol=0)
                finally:
                    rt.free_stacked_tensor(weights)

    @st.cases(_STACKED_IDENTITY_CASE)
    def test_identity(self, case_run):
        """Default ``worker_ids=range(B)`` with a ``worker=r`` orchestrator."""
        _run_stacked(case_run.compiled, worker_ids=None)

    @st.cases(_STACKED_IDENTITY_CASE)
    def test_identity_inherited_source(self, case_run, monkeypatch):
        """Upload from registered ordinary CPU storage, then release its parent reference."""
        _run_stacked(
            case_run.compiled,
            worker_ids=None,
            inherited_source=True,
            monkeypatch=monkeypatch,
        )

    @st.cases(_STACKED_PERMUTED_CASE)
    def test_permuted(self, case_run):
        """Non-identity ``worker_ids=[1, 0]`` matching a permuted ``worker=`` dispatch."""
        _run_stacked(case_run.compiled, worker_ids=[1, 0], l2_transport="mailbox")

    @pytest.mark.platforms("a2a3", "a2a3sim", reason="Direct MPI L3 buffer handles target A2/A3")
    @st.cases(_ALL_RESIDENT_CASE)
    def test_mpi_buffer_handles(self, case_run):
        """Round trip two MPI ranks' owned buffers through resident CHIP tasks."""
        compiled = case_run.compiled
        import _task_interface  # noqa: PLC0415 - optional Simpler native binding
        from pypto.runtime.task_interface import device_tensor_to_chip_tensor  # noqa: PLC0415

        # Check only platform and MPI availability. The assertions below must
        # catch a regression in PyPTO's default transport selection.
        if sys.platform != "linux":
            pytest.skip("L3 Direct MPI requires Linux")
        pytest.importorskip("mpi4py")
        if not hasattr(_task_interface, "_MpiDirectProgress"):
            pytest.skip("requires a Simpler binding built with MPI development libraries")
        a = torch.ones((N_RANKS, DIM, DIM), dtype=torch.float32).share_memory_()
        b = 2 * torch.ones_like(a)
        actual = torch.empty_like(a).share_memory_()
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
            with pytest.raises(TypeError, match="ordered list or tuple"):
                worker.run(compiled, a, right, actual)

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
