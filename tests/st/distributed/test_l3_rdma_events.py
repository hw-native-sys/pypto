# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: F722, F821
"""A3 registered-window PUT/GET: explicit Tile requests and deferred task dependency.

Codegen-only preparation is distinct from hardware acceptance. Hardware runs
require two assigned, idle A3 devices and an RDMA-enabled matching runtime.
"""

import os
from pathlib import Path

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from pypto import DataType
from pypto.backend import BackendType
from pypto.ir import DistributedCompiledProgram, DistributedConfig
from pypto.runtime import DomainBufferSpec, ExecutionMode, RunConfig
from pypto.runtime.comm_domain import DomainState

# Failure reclamation is tracked in simpler#2823. Keep ownership reachable
# until this isolated negative-test process exits if native close is unconfirmed.
_RETAINED_FAILED_RUNS: list[tuple[object, object]] = []


def _programs(nbytes, completion="defer", operation="get", layer="tile", failure=False):
    count, guard = nbytes // 4, 16
    # Each request retains its full size, with separate guards on both sides.
    stride = count + 2 * guard
    columns = 2 * stride
    payload = 2 * count

    @pl.jit.incore
    def fill(
        data: pl.Tensor[[1, columns], pl.FP32],
        src: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
        dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
    ):
        for part in pl.range(2):
            tile = pl.load(data, [0, part * stride], [1, stride])
            src = pl.store(tile, [0, part * stride], src)
            dst = pl.store(tile, [0, part * stride], dst)
        return src, dst

    @pl.jit
    def fill_chip(
        data: pl.Tensor[[1, columns], pl.FP32],
        src: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
        dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
    ):
        return fill(data, src, dst)

    @pl.jit.host
    def fill_all(
        data: pl.Tensor[[2, 1, columns], pl.FP32],
        src: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
        dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
    ):
        for rank in pl.range(2):
            src, dst = fill_chip(data[rank], src, dst, worker=rank)

    @pl.jit.incore
    def get_defer(
        src: pld.DistributedTensor[[1, columns], pl.FP32],
        dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
    ) -> pld.DistributedTensor[[1, columns], pl.FP32]:
        context = pld.get_comm_ctx(src)
        peer = 1 - pld.rank(context)
        source = pl.tensor.view(src, [1, count], offsets=[0, guard])
        target = pl.tensor.view(dst, [1, count], offsets=[0, guard])
        scratch = pl.tile.create([1, 512], pl.UINT8, target_memory=pl.Mem.Vec)
        session = pld.system.make_session(context, scratch, engine=pld.CommEngine.RDMA)
        pair = pld.tile.get_async(target, peer, source, session)
        pld.system.defer_wait_event(pair[1], session)
        second_src = pl.tensor.view(src, [1, count], offsets=[0, stride + guard])
        second_dst = pl.tensor.view(dst, [1, count], offsets=[0, stride + guard])
        second_dst, event = pld.tile.get_async(second_dst, peer, second_src, session)
        pld.system.defer_wait_event(event)
        return dst

    @pl.jit.incore
    def put_defer(
        src: pld.DistributedTensor[[1, columns], pl.FP32],
        dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
    ) -> pld.DistributedTensor[[1, columns], pl.FP32]:
        context = pld.get_comm_ctx(dst)
        peer = 1 - pld.rank(context)
        source = pl.tensor.view(src, [1, count], offsets=[0, guard])
        target = pl.tensor.view(dst, [1, count], offsets=[0, guard])
        scratch = pl.tile.create([1, 512], pl.UINT8, target_memory=pl.Mem.Vec)
        session = pld.system.make_session(context, scratch, engine=pld.CommEngine.RDMA)
        pair = pld.tile.put_async(target, peer, source, session)
        pld.system.defer_wait_event(pair[1], session)
        second_src = pl.tensor.view(src, [1, count], offsets=[0, stride + guard])
        second_dst = pl.tensor.view(dst, [1, count], offsets=[0, stride + guard])
        second_dst, event = pld.tile.put_async(second_dst, peer, second_src, session)
        pld.system.defer_wait_event(event)
        return dst

    @pl.jit.incore
    def consume(
        dst: pld.DistributedTensor[[1, columns], pl.FP32],
        output: pl.Out[pl.Tensor[[1, payload], pl.FP32]],
    ):
        for part in pl.range(2):
            value = pl.load(dst, [0, part * stride + guard], [1, count])
            output = pl.store(pl.add(value, 1.0), [0, part * count], output)
        return output

    @pl.jit.incore
    def consume_after_put(
        src: pld.DistributedTensor[[1, columns], pl.FP32],
        dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
        output: pl.Out[pl.Tensor[[1, payload], pl.FP32]],
    ):
        # Depend on this rank's PUT task, but read only its unchanged source.
        # A local PUT completion does not prove that the peer has written dst.
        for part in pl.range(2):
            value = pl.load(src, [0, part * stride + guard], [1, count])
            output = pl.store(pl.add(value, 1.0), [0, part * count], output)
        return dst, output

    if failure:

        @pl.jit.incore
        def invalid_get(
            src: pld.DistributedTensor[[1, columns], pl.FP32],
            dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
        ) -> pld.DistributedTensor[[1, columns], pl.FP32]:
            source = pl.tensor.view(src, [1, count], offsets=[0, guard])
            target = pl.tensor.view(dst, [1, count], offsets=[0, guard])
            scratch = pl.tile.create([1, 512], pl.UINT8, target_memory=pl.Mem.Vec)
            session = pld.system.make_session(pld.get_comm_ctx(src), scratch, engine=pld.CommEngine.RDMA)
            # The two-rank context rejects rank 2 before posting any WQE.
            pair = pld.tile.get_async(target, 2, source, session)
            pld.system.defer_wait_event(pair[1], session)
            return dst

        @pl.jit
        def transfer_chip(
            src: pld.DistributedTensor[[1, columns], pl.FP32],
            dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
            output: pl.Out[pl.Tensor[[1, payload], pl.FP32]],
        ):
            received = invalid_get(src, dst)
            return received, consume(received, output)
    elif operation == "put":

        @pl.jit
        def transfer_chip(
            src: pld.DistributedTensor[[1, columns], pl.FP32],
            dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
            output: pl.Out[pl.Tensor[[1, payload], pl.FP32]],
        ):
            updated = put_defer(src, dst)
            return consume_after_put(src, updated, output)
    else:

        @pl.jit
        def transfer_chip(
            src: pld.DistributedTensor[[1, columns], pl.FP32],
            dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
            output: pl.Out[pl.Tensor[[1, payload], pl.FP32]],
        ):
            received = get_defer(src, dst)
            result = consume(received, output)
            return received, result

    @pl.jit.host
    def transfer_all(
        src: pld.DistributedTensor[[1, columns], pl.FP32],
        dst: pl.InOut[pld.DistributedTensor[[1, columns], pl.FP32]],
        output: pl.Out[pl.Tensor[[2, 1, payload], pl.FP32]],
    ):
        for rank in pl.range(2):
            dst, updated = transfer_chip(src, dst, output[rank], worker=rank)

    @pl.jit.incore
    def readback(
        src: pld.DistributedTensor[[1, columns], pl.FP32],
        dst: pld.DistributedTensor[[1, columns], pl.FP32],
        a: pl.Out[pl.Tensor[[1, columns], pl.FP32]],
        b: pl.Out[pl.Tensor[[1, columns], pl.FP32]],
    ):
        for part in pl.range(2):
            a = pl.store(pl.load(src, [0, part * stride], [1, stride]), [0, part * stride], a)
            b = pl.store(pl.load(dst, [0, part * stride], [1, stride]), [0, part * stride], b)
        return a, b

    @pl.jit
    def readback_chip(
        src: pld.DistributedTensor[[1, columns], pl.FP32],
        dst: pld.DistributedTensor[[1, columns], pl.FP32],
        a: pl.Out[pl.Tensor[[1, columns], pl.FP32]],
        b: pl.Out[pl.Tensor[[1, columns], pl.FP32]],
    ):
        return readback(src, dst, a, b)

    @pl.jit.host
    def readback_all(
        src: pld.DistributedTensor[[1, columns], pl.FP32],
        dst: pld.DistributedTensor[[1, columns], pl.FP32],
        a: pl.Out[pl.Tensor[[2, 1, columns], pl.FP32]],
        b: pl.Out[pl.Tensor[[2, 1, columns], pl.FP32]],
    ):
        for rank in pl.range(2):
            readback_chip(src, dst, a[rank], b[rank], worker=rank)

    return fill_all, transfer_all, readback_all


@pytest.mark.platforms("a2a3", reason="A3 explicit Tile deferred-completion acceptance")
@pytest.mark.parametrize("nbytes", [256, 4096, 65536])
@pytest.mark.parametrize("operation", ["get", "put"])
def test_registered_rdma_tile_events(test_config, device_ids, tmp_path, operation, nbytes, request):
    _run_registered_rdma_events(
        test_config, device_ids, tmp_path, nbytes, "defer", request, operation, "tile"
    )


@pytest.mark.platforms("a2a3", reason="A3 deferred submission failure acceptance")
def test_failed_rdma_blocks_successor(test_config, device_ids, tmp_path, request):
    _run_registered_rdma_events(
        test_config, device_ids, tmp_path, 256, "defer", request, "get", "tile", failure=True
    )


def _run_registered_rdma_events(
    test_config, device_ids, tmp_path, nbytes, completion, request, operation, layer="tile", failure=False
):
    # This opt-in reserves hardware execution for the dedicated two-device suite.
    # The pinned SDK supplies the A3 IN_DIE compiler flags independently.
    if not test_config.codegen_only and os.environ.get(
        "SIMPLER_ENABLE_PTO_RDMA_WORKSPACE", ""
    ).strip().upper() not in {"1", "ON", "TRUE", "YES", "Y"}:
        pytest.skip("set SIMPLER_ENABLE_PTO_RDMA_WORKSPACE=ON for the dedicated two-device RDMA suite")
    prepared = request.config.getoption("--rdma-prepared-dir")
    names = ("fill_all", "transfer_all", "readback_all")
    if prepared:
        prefix = "failure-get-" if failure else f"tile-{operation}-"
        artifact_root = Path(prepared) / f"{prefix}{completion}-{nbytes}"
        # Fail rather than silently compiling while the queue holds devices.
        for name in names:
            assert (artifact_root / name / "binary_manifest.json").is_file(), f"Unprepared {name}"
    else:
        artifact_root = tmp_path
        for entry in _programs(nbytes, completion, operation, layer, failure):
            entry.compile(
                config=RunConfig(
                    backend_type=BackendType.Ascend910,
                    execution_mode=ExecutionMode.ONBOARD,
                    save_kernels_dir=str(artifact_root / entry.__name__),
                )
            )
    if test_config.codegen_only:
        return
    assert len(device_ids) >= 2, "hardware acceptance requires two assigned A3 devices"
    config = DistributedConfig(device_ids=device_ids[:2], num_sub_workers=0)
    compiled = [
        DistributedCompiledProgram.from_dir(artifact_root / name, distributed_config=config) for name in names
    ]
    count, guard = nbytes // 4, 16
    stride = count + 2 * guard
    columns = 2 * stride
    # The prepared worker forks chip children. Shared Host buffers must exist
    # before prepare() and retain their storage across every dispatch.
    pattern = torch.arange(2 * columns, dtype=torch.float32).reshape(2, 1, columns)
    data = torch.empty_like(pattern).share_memory_()
    output = torch.zeros((2, 1, 2 * count), dtype=torch.float32).share_memory_()
    a = torch.zeros_like(pattern).share_memory_()
    b = torch.zeros_like(pattern).share_memory_()
    if failure:
        data.copy_(pattern)
        _run_rejected_rdma(compiled, data, output, columns, request)
        return
    with compiled[0].prepare(extra_compiled=compiled[1:], rdma_config={"qp_num": 1}) as worker:
        with worker.create_comm_domain(
            members=[0, 1],
            workspace_engines=("rdma",),
            buffers=[DomainBufferSpec(name, (1, columns), DataType.FP32) for name in ("src", "dst")],
        ) as domain:
            src, dst = domain.tensor("src"), domain.tensor("dst")
            for round_index in range(3):
                data.copy_(pattern + round_index * 1000)
                output.zero_()
                a.zero_()
                b.zero_()
                worker.submit(compiled[0], data, src, dst).result()
                worker.submit(compiled[1], src, dst, output).result()
                worker.submit(compiled[2], src, dst, a, b).result()
                torch.testing.assert_close(a, data, rtol=0, atol=0)
                peer_data = data.flip(0)
                for part in range(2):
                    base = part * stride
                    region = slice(base + guard, base + guard + count)
                    expected = peer_data[..., region]
                    torch.testing.assert_close(b[..., region], expected, rtol=0, atol=0)
                    consumed = expected if operation == "get" else data[..., region]
                    result = output[..., part * count : (part + 1) * count]
                    torch.testing.assert_close(result, consumed + 1, rtol=0, atol=0)
                    for start in (base, base + guard + count):
                        edge = slice(start, start + guard)
                        torch.testing.assert_close(b[..., edge], data[..., edge], rtol=0, atol=0)


def _close_rejected_rdma(worker, domain):
    """Observe normal close without force-freeing an unconfirmed failed run."""
    native = domain._native
    tokens = dict(domain._tokens)
    release_error = None
    expected = "communication domain release has not completed"
    try:
        try:
            domain.release()
        except RuntimeError as error:
            if str(error) != expected:
                raise
            release_error = error
    finally:
        try:
            worker.close()
        except RuntimeError as error:
            if release_error is None or str(error) != expected:
                raise
    if domain._state is DomainState.RELEASED:
        assert native.freed and worker._close_complete
        return "reclaimed"
    # A poisoned lane currently cannot confirm domain reclamation. Test this
    # fail-closed state explicitly; do not misreport it as successful cleanup.
    assert release_error is not None
    assert domain._state is DomainState.CLEANUP_FAILED
    assert not native.freed and not worker._close_complete
    assert domain._tokens == tokens and len(tokens) == 2
    _RETAINED_FAILED_RUNS.append((worker, domain))
    return "retained; tracked by hw-native-sys/simpler#2823"


def _run_rejected_rdma(compiled, data, output, columns, request):
    worker = compiled[0].prepare(extra_compiled=compiled[1:], rdma_config={"qp_num": 1})
    domain = None
    rejected = False
    try:
        domain = worker.create_comm_domain(
            members=[0, 1],
            workspace_engines=("rdma",),
            buffers=[DomainBufferSpec(name, (1, columns), DataType.FP32) for name in ("src", "dst")],
        )
        src, dst = domain.tensor("src"), domain.tensor("dst")
        worker.submit(compiled[0], data, src, dst).result()
        # The real CHIP callable also contains a consumer dependent on received.
        with pytest.raises(RuntimeError, match="(?i)error|fail|completion") as failure:
            worker.submit(compiled[1], src, dst, output).result()
        rejected = True
        print("RDMA_REJECTED_REQUEST", str(failure.value), flush=True)
        assert torch.count_nonzero(output).item() == 0
        request.node.user_properties.append(("rdma_rejected_request", "error propagated; successor blocked"))
    finally:
        if domain is None:
            worker.close()
        elif rejected:
            cleanup = _close_rejected_rdma(worker, domain)
            print("RDMA_FAILURE_CLEANUP", cleanup, flush=True)
            request.node.user_properties.append(("rdma_failure_cleanup", cleanup))
        else:
            try:
                domain.release()
            finally:
                worker.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
