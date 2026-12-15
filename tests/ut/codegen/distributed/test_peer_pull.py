# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU coverage for the ring schedule, parser, IR, and publish/pull lowering."""

import struct

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto import Error, backend, codegen, ir
from pypto.backend import BackendType
from pypto.ir.op.distributed import tile_ops
from pypto.ir.pass_manager import OptimizationStrategy, PassManager


def _peer(rank: int, step: int, nranks: int) -> int:
    expr = pld.ring_peer(rank, step, nranks).unwrap()
    assert isinstance(expr, ir.ConstInt)
    return expr.value


@pytest.mark.parametrize("nranks", [1, 2, 3, 4, 8])
def test_ring_peer_is_a_permutation_in_each_step(nranks):
    logical_ranks = list(range(nranks))
    schedule = [[_peer(rank, step, nranks) for step in logical_ranks] for rank in logical_ranks]
    for rank, peers in enumerate(schedule):
        assert peers == logical_ranks[rank:] + logical_ranks[:rank]
    for segment in zip(*schedule):
        assert sorted(segment) == logical_ranks


@pytest.mark.parametrize("nranks", [2, 4, 8])
def test_ring_pull_stages_by_rank_for_fp32_reduction(nranks):
    def sum_fp32(values: list[float]) -> bytes:
        total = values[0]
        for value in values[1:]:
            total = struct.unpack("<f", struct.pack("<f", total + value))[0]
        return struct.pack("<f", total)

    values = [float(2**24), 1.0, float(-(2**24)), 2.0][:nranks] + [0.0] * max(0, nranks - 4)
    logical_sum = sum_fp32(values)
    ring_sums = set()
    for rank in range(nranks):
        staged = [0.0] * nranks
        arrival = []
        for step in range(nranks):
            peer = _peer(rank, step, nranks)
            staged[peer] = values[peer]
            arrival.append(values[peer])
        ring_sums.add(sum_fp32(arrival))
        assert sum_fp32(staged) == logical_sum
    if nranks > 2:
        assert len(ring_sums) > 1


@pytest.mark.parametrize(
    "rank,step,nranks,error,message",
    [
        (0, 0, 0, ValueError, "world_size must be positive"),
        (0, 0, -1, ValueError, "world_size must be positive"),
        (-1, 0, 2, ValueError, "rank must be in"),
        (2, 0, 2, ValueError, "rank must be in"),
        (0, -1, 2, ValueError, "step must be in"),
        (0, 2, 2, ValueError, "step must be in"),
        (True, 0, 2, TypeError, "rank must be an integer"),
        (0, 1.0, 2, TypeError, "step must be an integer"),
    ],
)
def test_ring_peer_rejects_invalid_arguments(rank, step, nranks, error, message):
    with pytest.raises(error, match=message):
        pld.ring_peer(rank, step, nranks)


@pytest.mark.parametrize(
    "peer,offsets,cache,error",
    [
        (-1, [0, 0], pl.CachePolicy.NOT_ALLOC_KEEP, "peer rank must be nonnegative"),
        (1.5, [0, 0], pl.CachePolicy.NOT_ALLOC_KEEP, "integer or index dtype"),
        (0, [0], pl.CachePolicy.NOT_ALLOC_KEEP, "offsets rank"),
        (0, [0, 0], pl.CachePolicy.DCACHE_BYPASS, "DCACHE_BYPASS"),
        (0, [0, 0], pl.CachePolicy.BYPASS, "DMA cache hint"),
    ],
)
def test_remote_load_ir_validation(peer, offsets, cache, error):
    span = ir.Span.unknown()
    window = ir.Var("win", ir.DistributedTensorType([1, 32], pl.FP32), span)
    with pytest.raises((Error, ValueError), match=error):
        tile_ops.remote_load(window, peer, offsets, [1, 32], cache=cache)


@pytest.mark.parametrize("cache", [pl.CachePolicy.DEFAULT, pl.CachePolicy.NOT_ALLOC_KEEP])
def test_peer_pull_cache_policy_on_a2a3(cache):
    @pl.program
    class Pull:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            win: pld.DistributedTensor[[1, 32], pl.FP32],
            out: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
        ):
            tile = pld.tile.peer_pull(win, 0, [0, 0], [1, 32], cache=cache)
            pl.store(tile, [0, 0], out)

    ir.assert_structural_equal(pl.parse_program(Pull.as_python()), Pull)
    backend.reset_for_testing()
    try:
        backend.set_backend_type(BackendType.Ascend910)
        manager = PassManager.get_strategy(OptimizationStrategy.Default)
        if cache == pl.CachePolicy.DEFAULT:
            pto = codegen.PTOCodegen().generate(manager.run_passes(Pull))
            assert "pto.tload" in pto
            assert "l2_hint" not in pto
        else:
            with pytest.raises((Error, ValueError), match="only supported on A5"):
                codegen.PTOCodegen().generate(manager.run_passes(Pull))
    finally:
        backend.reset_for_testing()


def _build_pull_program(cache: pl.CachePolicy):
    @pl.program
    class Pull:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            x: pl.Tensor[[1, 32], pl.FP32],
            win: pl.InOut[pld.DistributedTensor[[1, 32], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[4, 8], pl.INT32]],
            out: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
        ):
            ctx = pld.get_comm_ctx(win)
            rank = pld.rank(ctx)
            peer = pld.ring_peer(rank=rank, step=1, world_size=pld.nranks(ctx))
            local = pl.load(x, [0, 0], [1, 32])
            win = pl.tile.store(local, [0, 0], win, cache=cache)
            pld.system.notify(signal, peer, [rank, 0], 1, op=pld.NotifyOp.Set)
            pld.system.wait(signal, [peer, 0], 1, cmp=pld.WaitCmp.Ge)
            tile = pld.tile.peer_pull(win, peer, [0, 0], [1, 32], valid_shape=[1, 16])
            pl.store(tile, [0, 0], out)

    return Pull


@pytest.mark.parametrize("cache", [pl.CachePolicy.DEFAULT, pl.CachePolicy.NOT_ALLOC_CLEAN])
def test_peer_pull_roundtrips_and_lowers_with_publish_and_acquire(cache):
    program = _build_pull_program(cache)
    printed = program.as_python()
    assert "pld.tile.remote_load(" in printed
    assert "cache=pl.CachePolicy.NOT_ALLOC_KEEP" in printed
    ir.assert_structural_equal(pl.parse_program(printed), program)

    backend.reset_for_testing()
    try:
        backend.set_backend_type(BackendType.Ascend950)
        lowered = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
        pto = codegen.PTOCodegen().generate(lowered)
    finally:
        backend.reset_for_testing()

    store = pto.index("pto.tstore")
    release = pto.index("pto.fence.barrier_all #pto.fence_scope<gm>", store)
    notify = pto.index("pto.comm.tnotify", release)
    wait = pto.index("pto.comm.twait", notify)
    acquire = pto.index("pto.cmo.cacheinvalid all", wait)
    pull = pto.index("pto.tload", acquire)
    assert "l2_hint = #pto.load_l2_hint<not_alloc_keep>" in pto[pull:].splitlines()[0]
    assert "pto.addptr" in pto[acquire:pull]
    assert "!pto.partition_tensor_view<1x16xf32>" in pto[pull:].splitlines()[0]
    store_line = pto[store:].splitlines()[0]
    assert ("#pto.store_l2_hint<not_alloc_clean>" in store_line) == (cache == pl.CachePolicy.NOT_ALLOC_CLEAN)
