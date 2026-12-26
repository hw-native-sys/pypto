# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Read two external windows through a generated HOST Group on the same Direct MPI domain."""

import sys

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from harness import st
from pypto import DataType, passes
from pypto.runtime import DomainBufferSpec
from pypto.runtime.distributed_runner import local_l2_transport


@pl.jit.incore
def store_window(
    src: pl.Tensor[[1, 64], pl.FP32],
    dst: pl.InOut[pld.DistributedTensor[[1, 64], pl.FP32]],
) -> pld.DistributedTensor[[1, 64], pl.FP32]:
    return pl.store(pl.load(src, [0, 0], [1, 64]), [0, 0], dst)


@pl.jit
def seed_chip(
    src: pl.Tensor[[1, 64], pl.FP32],
    dst: pl.InOut[pld.DistributedTensor[[1, 64], pl.FP32]],
) -> pld.DistributedTensor[[1, 64], pl.FP32]:
    return store_window(src, dst)


@pl.jit.host
def seed(
    src: pl.Tensor[[2, 1, 64], pl.FP32],
    dst: pl.InOut[pld.DistributedTensor[[1, 64], pl.FP32]],
) -> pld.DistributedTensor[[1, 64], pl.FP32]:
    for r in pl.range(pld.world_size()):
        dst = seed_chip(src[r], dst, worker=r)
    return dst


@pl.jit.incore
def remote_add(
    window: pld.DistributedTensor[[1, 64], pl.FP32],
    inp: pl.Tensor[[1, 64], pl.FP32],
    out: pl.Out[pl.Tensor[[1, 64], pl.FP32]],
    peer: pl.Scalar[pl.INT32],
) -> pl.Tensor[[1, 64], pl.FP32]:
    remote = pld.tile.remote_load(window, peer=peer, offsets=[0, 0], shape=[1, 64])
    local = pl.load(inp, [0, 0], [1, 64])
    return pl.store(pl.add(local, remote), [0, 0], out)


@pl.jit
def read_chip(
    window: pld.DistributedTensor[[1, 64], pl.FP32],
    inp: pl.Tensor[[1, 64], pl.FP32],
    out: pl.Out[pl.Tensor[[1, 64], pl.FP32]],
    peer: pl.Scalar[pl.INT32],
) -> pl.Tensor[[1, 64], pl.FP32]:
    return remote_add(window, inp, out, peer)


@pl.jit.host
def peer_read(
    window: pld.DistributedTensor[[1, 64], pl.FP32],
    inputs: pl.Tensor[[2, 1, 64], pl.FP32],
    outputs: pl.Out[pl.Tensor[[2, 1, 64], pl.FP32]],
):
    with pld.spmd(2):
        r = pld.rank_idx()
        read_chip(window, inputs[r], outputs[r], pl.cast(1 - r, pl.INT32))


_SEED = st.case(seed, name="direct_mpi_seed_window")
_READ = st.case(peer_read, name="direct_mpi_group_peer_read")


@pytest.mark.platforms("a2a3sim", reason="Two simulated L2s with a Direct MPI controller")
@pytest.mark.multi_card(2)
@pytest.mark.compile(runtime=passes.RuntimeKind.HOST_BUILD_GRAPH)
@pytest.mark.stages("compile")
@st.precompile(_SEED, _READ)
def test_direct_mpi_same_domain(test_runner):
    """Submit A and B together, then recycle A as soon as its own result is available."""
    if local_l2_transport() is not None:
        pytest.skip("requires Linux, mpi4py and MPI-enabled Simpler")
    reader = test_runner.compile(_READ)
    writer = test_runner.compile(_SEED)
    host = (reader.output_dir / "orchestration" / "host_orch.py").read_text()
    assert host.count("orch.submit_next_level_group(") == 1 and "orch.submit_next_level(" not in host

    names = ("A", "B")
    layout = [DomainBufferSpec(name, (1, 64), DataType.FP32) for name in names]
    pattern = torch.arange(128, dtype=torch.float32).reshape(2, 1, 64)
    windows = [(pattern + base).share_memory_() for base in (1000, 2000)]
    xs = [torch.empty_like(pattern).share_memory_() for _ in names]
    ys = [torch.empty_like(pattern).share_memory_() for _ in names]
    with reader.prepare(l2_transport="mpi", extra_compiled=[writer]) as worker:
        assert worker._uses_direct_mpi
        with worker.create_comm_domain(members=[0, 1], buffers=layout, memory_source="device") as domain:
            native = domain._native
            assert not native.contexts and len(native.members) == 2
            a, b = (domain.tensor(name) for name in names)
            assert a.domain_ref == b.domain_ref == domain.ref and a.buffer_index != b.buffer_index
            for window, tensor in zip(windows, (a, b), strict=True):
                worker.submit(writer, window, tensor).result()

            def submit(step):
                slot = step % 2
                xs[slot].copy_(pattern * 2 + 10 * step)
                ys[slot].fill_(float("nan"))
                return worker.submit(reader, (a, b)[slot], xs[slot], ys[slot])

            def check(handle, step):
                slot = step % 2
                handle.result()
                expected = pattern * 2 + 10 * step + (pattern + 1000 * (slot + 1)).flip(0)
                torch.testing.assert_close(ys[slot], expected, atol=0, rtol=0)
                assert not native.freed and domain.ref == a.domain_ref

            # The two requests own different IO slots. Only the third reuses the first slot.
            first = submit(0)
            second = submit(1)
            check(first, 0)
            third = submit(2)
            check(second, 1)
            check(third, 2)
        assert native.freed


if __name__ == "__main__":
    pytest.main([__file__, "-v", *sys.argv[1:]])
