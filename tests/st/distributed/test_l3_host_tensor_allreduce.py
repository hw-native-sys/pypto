# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L3 distributed ST: host-orchestrator ``pld.tensor.allreduce`` builtin dispatch."""

import sys
from typing import Any

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from harness import st
from pypto import passes
from pypto.runtime.distributed_runner import local_l2_transport

SIZE = 256
NR = pl.dynamic("NR")


def _expected_allreduce(inputs: torch.Tensor, op_name: str = "sum") -> torch.Tensor:
    if op_name == "sum":
        reduced = inputs.sum(dim=0)
    elif op_name == "max":
        reduced = inputs.max(dim=0).values
    elif op_name == "min":
        reduced = inputs.min(dim=0).values
    elif op_name == "prod":
        reduced = inputs.prod(dim=0)
    else:
        raise ValueError(f"unsupported golden allreduce op: {op_name}")
    return torch.stack([reduced] * inputs.shape[0])


def _make_rank_inputs(
    n_ranks: int,
    size: int = SIZE,
    *,
    dtype: torch.dtype = torch.float32,
    op_name: str = "sum",
    round_offset: float = 0.0,
) -> torch.Tensor:
    """Build per-rank distinct inputs; ``round_offset`` distinguishes reuse rounds."""
    if op_name == "prod":
        rows = [
            (1.0 + r * 0.125 + torch.arange(size, dtype=torch.float32).remainder(5) * 0.0625).reshape(1, size)
            for r in range(n_ranks)
        ]
    else:
        rows = [
            torch.arange(
                r * 100.0 + round_offset, r * 100.0 + round_offset + size, dtype=torch.float32
            ).reshape(1, size)
            for r in range(n_ranks)
        ]
    return torch.stack(rows).to(dtype)


def _build_host_allreduce_sum():
    @pl.jit.incore
    def publish_step(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
        local = pl.load(inp, [0, 0], [1, SIZE])
        return pl.store(local, [0, 0], data)

    @pl.jit
    def publish_orch(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
        return publish_step(inp, data)

    @pl.jit.incore
    def consume_step(
        data: pld.DistributedTensor[[1, SIZE], pl.FP32],
        out: pl.Out[pl.Tensor[[1, SIZE], pl.FP32]],
    ) -> pl.Tensor[[1, SIZE], pl.FP32]:
        reduced = pl.load(data, [0, 0], [1, SIZE])
        return pl.store(reduced, [0, 0], out)

    @pl.jit
    def consume_orch(
        data: pld.DistributedTensor[[1, SIZE], pl.FP32],
        out: pl.Out[pl.Tensor[[1, SIZE], pl.FP32]],
    ) -> pl.Tensor[[1, SIZE], pl.FP32]:
        return consume_step(data, out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[NR, 1, SIZE], pl.FP32],
        outputs: pl.Out[pl.Tensor[[NR, 1, SIZE], pl.FP32]],
    ) -> pl.Tensor[[NR, 1, SIZE], pl.FP32]:
        data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(pld.world_size() * pl.INT32.get_byte())

        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
            publish_orch(inputs[r], data, device=r)

        data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
        signal = pld.window(signal_buf, [pld.world_size()], dtype=pl.INT32)
        data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)

        for r in pl.range(pld.world_size()):
            consume_orch(data, outputs[r], device=r)

        return outputs

    return host_orch


def _build_host_allreduce_max():
    @pl.jit.incore
    def publish_step(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
        return pl.store(pl.load(inp, [0, 0], [1, SIZE]), [0, 0], data)

    @pl.jit
    def publish_orch(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
        return publish_step(inp, data)

    @pl.jit.incore
    def consume_step(
        data: pld.DistributedTensor[[1, SIZE], pl.FP32],
        out: pl.Out[pl.Tensor[[1, SIZE], pl.FP32]],
    ) -> pl.Tensor[[1, SIZE], pl.FP32]:
        return pl.store(pl.load(data, [0, 0], [1, SIZE]), [0, 0], out)

    @pl.jit
    def consume_orch(
        data: pld.DistributedTensor[[1, SIZE], pl.FP32],
        out: pl.Out[pl.Tensor[[1, SIZE], pl.FP32]],
    ) -> pl.Tensor[[1, SIZE], pl.FP32]:
        return consume_step(data, out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[NR, 1, SIZE], pl.FP32],
        outputs: pl.Out[pl.Tensor[[NR, 1, SIZE], pl.FP32]],
    ) -> pl.Tensor[[NR, 1, SIZE], pl.FP32]:
        data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(pld.world_size() * pl.INT32.get_byte())

        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
            publish_orch(inputs[r], data, device=r)

        data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
        signal = pld.window(signal_buf, [pld.world_size()], dtype=pl.INT32)
        data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Max)

        for r in pl.range(pld.world_size()):
            consume_orch(data, outputs[r], device=r)
        return outputs

    return host_orch


def _build_host_allreduce(
    size: int,
    *,
    dtype,
    dtype_bytes: int,
    reduce_op: pld.ReduceOp = pld.ReduceOp.Sum,
):
    """Build a host-builtin allreduce with chunked stage-in/out helpers."""

    sz = size
    DTYPE = dtype
    DTYPE_BYTES = dtype_bytes
    alignment = 32 // dtype_bytes
    stage_rows = alignment if size == 1 else 1
    if size == 1:
        stage_cols = 1
    else:
        stage_cols = min(4096, ((size + alignment - 1) // alignment) * alignment)

    @pl.jit.incore
    def publish_step(
        inp: pl.Tensor[[1, sz], DTYPE],
        data: pl.InOut[pld.DistributedTensor[[1, sz], DTYPE]],
    ) -> pld.DistributedTensor[[1, sz], DTYPE]:
        for col, (data_iter,) in pl.range(0, sz, stage_cols, init_values=(data,)):
            valid = pl.min(stage_cols, sz - col)
            local = pl.load(
                inp,
                [0, col],
                [stage_rows, stage_cols],
                valid_shape=[1, valid],
            )
            data_iter = pl.store(local, [0, col], data_iter)
            staged_data = pl.yield_(data_iter)
        return staged_data

    @pl.jit
    def publish_orch(
        inp: pl.Tensor[[1, sz], DTYPE],
        data: pl.InOut[pld.DistributedTensor[[1, sz], DTYPE]],
    ) -> pld.DistributedTensor[[1, sz], DTYPE]:
        return publish_step(inp, data)

    @pl.jit.incore
    def consume_step(
        data: pld.DistributedTensor[[1, sz], DTYPE],
        out: pl.Out[pl.Tensor[[1, sz], DTYPE]],
    ) -> pl.Tensor[[1, sz], DTYPE]:
        for col, (out_iter,) in pl.range(0, sz, stage_cols, init_values=(out,)):
            valid = pl.min(stage_cols, sz - col)
            reduced = pl.load(
                data,
                [0, col],
                [stage_rows, stage_cols],
                valid_shape=[1, valid],
            )
            out_iter = pl.store(reduced, [0, col], out_iter)
            staged_out = pl.yield_(out_iter)
        return staged_out

    @pl.jit
    def consume_orch(
        data: pld.DistributedTensor[[1, sz], DTYPE],
        out: pl.Out[pl.Tensor[[1, sz], DTYPE]],
    ) -> pl.Tensor[[1, sz], DTYPE]:
        return consume_step(data, out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[NR, 1, sz], DTYPE],
        outputs: pl.Out[pl.Tensor[[NR, 1, sz], DTYPE]],
    ) -> pl.Tensor[[NR, 1, sz], DTYPE]:
        data_buf = pld.alloc_window_buffer(sz * DTYPE_BYTES)
        signal_buf = pld.alloc_window_buffer(pld.world_size() * pl.INT32.get_byte())

        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [1, sz], dtype=DTYPE)
            publish_orch(inputs[r], data, device=r)

        data = pld.window(data_buf, [1, sz], dtype=DTYPE)
        signal = pld.window(signal_buf, [pld.world_size()], dtype=pl.INT32)
        data = pld.tensor.allreduce(data, signal, op=reduce_op)

        for r in pl.range(pld.world_size()):
            consume_orch(data, outputs[r], device=r)
        return outputs

    return host_orch


def _build_host_allreduce_signal_reuse():
    """Host allreduce reusing ONE signal buffer across 3 back-to-back calls.

    The program unrolls exactly three rounds (the HOST rail rejects allreduce
    under a dynamic-trip-count loop), each reusing the shared ``signal`` — the
    self-clearing credit-barrier epilogue's target case. Before the epilogue a
    reused signal carried stale credits and the second call's Ge(1) wait passed
    spuriously (NPU-visible; the sim executor is sequentially consistent, so the
    real proof is the NPU developer gate).
    """

    ROUNDS = 3

    @pl.jit.incore
    def publish_step(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
        local = pl.load(inp, [0, 0], [1, SIZE])
        return pl.store(local, [0, 0], data)

    @pl.jit
    def publish_orch(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
        return publish_step(inp, data)

    @pl.jit.incore
    def consume_step(
        data: pld.DistributedTensor[[1, SIZE], pl.FP32],
        out: pl.Out[pl.Tensor[[1, SIZE], pl.FP32]],
    ) -> pl.Tensor[[1, SIZE], pl.FP32]:
        reduced = pl.load(data, [0, 0], [1, SIZE])
        return pl.store(reduced, [0, 0], out)

    @pl.jit
    def consume_orch(
        data: pld.DistributedTensor[[1, SIZE], pl.FP32],
        out: pl.Out[pl.Tensor[[1, SIZE], pl.FP32]],
    ) -> pl.Tensor[[1, SIZE], pl.FP32]:
        return consume_step(data, out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[ROUNDS, NR, 1, SIZE], pl.FP32],
        outputs: pl.Out[pl.Tensor[[ROUNDS, NR, 1, SIZE], pl.FP32]],
    ) -> pl.Tensor[[ROUNDS, NR, 1, SIZE], pl.FP32]:
        data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
        signal_buf = pld.alloc_window_buffer(pld.world_size() * pl.INT32.get_byte())
        signal = pld.window(signal_buf, [pld.world_size()], dtype=pl.INT32)

        # Round 1 — every round below reuses the shared ``signal``.
        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
            publish_orch(inputs[0, r], data, device=r)
        data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
        data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
        for r in pl.range(pld.world_size()):
            # Finish reading the local result before reusing its data window.
            _out, read_done = pl.submit(consume_orch, data, outputs[0, r], worker=r)
            next_data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
            _data, _published = pl.submit(publish_orch, inputs[1, r], next_data, worker=r, deps=[read_done])

        data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
        data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
        for r in pl.range(pld.world_size()):
            _out, read_done = pl.submit(consume_orch, data, outputs[1, r], worker=r)
            next_data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
            _data, _published = pl.submit(publish_orch, inputs[2, r], next_data, worker=r, deps=[read_done])

        data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
        data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
        for r in pl.range(pld.world_size()):
            consume_orch(data, outputs[2, r], device=r)

        return outputs

    return host_orch


def _build_host_allreduce_loop(rounds: int = 3):
    """Host allreduce whose implicit-signal call sits INSIDE a ``for`` loop.

    SynthesizeAllReduceSignals hoists ONE shared signal (keyed to the data
    buffer's lineage) and rewrites the in-loop call to use it (previously
    rejected as a single-use signal inside a repeating scope). Loop-carried
    reuse is safe because the builtin kernels self-clear their barrier cells
    after each call (self-clearing epilogue).
    """

    ROUNDS = rounds

    @pl.jit.incore
    def publish_step(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
        local = pl.load(inp, [0, 0], [1, SIZE])
        return pl.store(local, [0, 0], data)

    @pl.jit
    def publish_orch(
        inp: pl.Tensor[[1, SIZE], pl.FP32],
        data: pl.InOut[pld.DistributedTensor[[1, SIZE], pl.FP32]],
    ) -> pld.DistributedTensor[[1, SIZE], pl.FP32]:
        return publish_step(inp, data)

    @pl.jit.incore
    def consume_step(
        data: pld.DistributedTensor[[1, SIZE], pl.FP32],
        out: pl.Out[pl.Tensor[[1, SIZE], pl.FP32]],
    ) -> pl.Tensor[[1, SIZE], pl.FP32]:
        reduced = pl.load(data, [0, 0], [1, SIZE])
        return pl.store(reduced, [0, 0], out)

    @pl.jit
    def consume_orch(
        data: pld.DistributedTensor[[1, SIZE], pl.FP32],
        out: pl.Out[pl.Tensor[[1, SIZE], pl.FP32]],
    ) -> pl.Tensor[[1, SIZE], pl.FP32]:
        return consume_step(data, out)

    @pl.jit.host
    def host_orch(
        inputs: pl.Tensor[[ROUNDS, NR, 1, SIZE], pl.FP32],
        outputs: pl.Out[pl.Tensor[[ROUNDS, NR, 1, SIZE], pl.FP32]],
    ) -> pl.Tensor[[ROUNDS, NR, 1, SIZE], pl.FP32]:
        data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())

        # Every iteration's allreduce is implicit-signal; one shared signal
        # is synthesized for this buffer's lineage and reused across
        # iterations.
        for r in pl.range(pld.world_size()):
            data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
            publish_orch(inputs[0, r], data, worker=r)

        for it in pl.range(ROUNDS):
            data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
            data = pld.tensor.allreduce(data, op=pld.ReduceOp.Sum)
            for r in pl.range(pld.world_size()):
                _out, read_done = pl.submit(consume_orch, data, outputs[it, r], worker=r)
                # Finish reading this rank's result before overwriting its window.
                if it + 1 < ROUNDS:
                    next_data = pld.window(data_buf, [1, SIZE], dtype=pl.FP32)
                    _data, _published = pl.submit(
                        publish_orch, inputs[it + 1, r], next_data, worker=r, deps=[read_done]
                    )

        return outputs

    return host_orch


_HOST_ALLREDUCE_SUM = _build_host_allreduce_sum()
_HOST_ALLREDUCE_MAX = _build_host_allreduce_max()
_HOST_ALLREDUCE_SIGNAL_REUSE = _build_host_allreduce_signal_reuse()
_HOST_ALLREDUCE_LOOP = _build_host_allreduce_loop(3)
_FP16_OP_BY_CASE: dict[str, str] = {}


def _make_allreduce_sum_param(n_ranks: int) -> Any:
    return pytest.param(
        st.case(
            _HOST_ALLREDUCE_SUM,
            name=f"l3_host_allreduce_sum_p{n_ranks}",
            inputs={
                "inputs": st.tensor((n_ranks, 1, SIZE), pl.FP32, init=lambda: _make_rank_inputs(n_ranks)),
                "outputs": st.zeros((n_ranks, 1, SIZE), pl.FP32),
            },
            golden=lambda t: _expected_allreduce(t["inputs"]),
            atol=1e-8,
        ),
        marks=pytest.mark.multi_card(n_ranks),
        id=str(n_ranks),
    )


def _make_allreduce_rounds_param(kernel: Any, tag: str, n_ranks: int, rounds: int = 3) -> Any:
    return pytest.param(
        st.case(
            kernel,
            name=f"l3_host_allreduce_{tag}_p{n_ranks}",
            inputs={
                "inputs": st.tensor(
                    (rounds, n_ranks, 1, SIZE),
                    pl.FP32,
                    init=lambda: torch.stack(
                        [_make_rank_inputs(n_ranks, round_offset=rd * 10000.0) for rd in range(rounds)]
                    ),
                ),
                "outputs": st.zeros((rounds, n_ranks, 1, SIZE), pl.FP32),
            },
            golden=lambda t: torch.stack(
                [_expected_allreduce(t["inputs"][rd]) for rd in range(t["inputs"].shape[0])]
            ),
            atol=1e-8,
        ),
        marks=pytest.mark.multi_card(n_ranks),
        id=str(n_ranks),
    )


def _make_fp16_length_case(size: int) -> st.Case:
    n_ranks = 2
    return st.case(
        _build_host_allreduce(size, dtype=pl.FP16, dtype_bytes=2),
        name=f"l3_host_allreduce_fp16_len_{size}",
        inputs={
            "inputs": st.tensor(
                (n_ranks, 1, size),
                pl.FP16,
                init=lambda: _make_rank_inputs(n_ranks, size, dtype=torch.float16),
            ),
            "outputs": st.zeros((n_ranks, 1, size), pl.FP16),
        },
        golden=lambda t: _expected_allreduce(t["inputs"]),
        rtol=2e-2,
        atol=2e-2,
    )


def _make_fp16_op_case(reduce_op: pld.ReduceOp, op_name: str) -> st.Case:
    n_ranks = 2
    size = 17
    case_name = f"l3_host_allreduce_fp16_{op_name}"
    _FP16_OP_BY_CASE[case_name] = op_name
    return st.case(
        _build_host_allreduce(size, dtype=pl.FP16, dtype_bytes=2, reduce_op=reduce_op),
        name=case_name,
        inputs={
            "inputs": st.tensor(
                (n_ranks, 1, size),
                pl.FP16,
                init=lambda: _make_rank_inputs(n_ranks, size, dtype=torch.float16, op_name=op_name),
            ),
            "outputs": st.zeros((n_ranks, 1, size), pl.FP16),
        },
        golden=lambda t: _expected_allreduce(t["inputs"], op_name),
        rtol=2e-2,
        atol=2e-2,
    )


def _make_fp32_length_case(size: int) -> st.Case:
    n_ranks = 2
    return st.case(
        _build_host_allreduce(size, dtype=pl.FP32, dtype_bytes=4),
        name=f"l3_host_allreduce_fp32_len_{size}",
        inputs={
            "inputs": st.tensor((n_ranks, 1, size), pl.FP32, init=lambda: _make_rank_inputs(n_ranks, size)),
            "outputs": st.zeros((n_ranks, 1, size), pl.FP32),
        },
        golden=lambda t: _expected_allreduce(t["inputs"]),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.platforms("a2a3sim", reason="Exercise Direct MPI with two simulated A2/A3 chips")
@pytest.mark.compile(runtime=passes.RuntimeKind.HOST_BUILD_GRAPH)
@pytest.mark.stages("compile")
@st.cases(_make_allreduce_sum_param(2))
def test_direct_mpi_allreduce_reuses_domain(case_run: st.CaseRun) -> None:
    """The controller has descriptors for both ranks and no local device contexts."""
    case_run.assert_passed()
    if local_l2_transport() is not None:
        pytest.skip("requires Linux, mpi4py and MPI-enabled Simpler")

    compiled = case_run.compiled
    inputs = _make_rank_inputs(2).share_memory_()
    outputs = torch.empty_like(inputs).share_memory_()
    with compiled.prepare(persistent=True, l2_transport="mpi") as worker:
        assert worker._uses_direct_mpi
        domains = []
        for offset in (0.0, 10000.0):
            inputs.copy_(_make_rank_inputs(2, round_offset=offset))
            expected = _expected_allreduce(inputs)
            outputs.fill_(float("nan"))
            # Both runs write the same data and signal windows. Retire the first before reusing them.
            worker.submit(compiled, inputs, outputs).result()
            torch.testing.assert_close(outputs, expected, rtol=0, atol=0)
            (domain,) = worker._w.live_domains.values()
            assert len(domain.members) == 2 and not domain.contexts
            domains.append(domain)
        assert domains[0] is domains[1]
    assert domains[0].freed


class TestL3HostTensorAllReduce:
    @st.cases(_make_allreduce_sum_param(2), _make_allreduce_sum_param(4))
    def test_host_tensor_allreduce(self, case_run):
        case_run.assert_passed()
        assert case_run.work_dir is not None

        variant_dir = case_run.work_dir / "next_levels" / "builtin.tensor.allreduce__sum__fp32"
        assert variant_dir.is_dir()
        assert (variant_dir / "kernel_config.py").is_file()

    @st.cases(
        _make_allreduce_rounds_param(_HOST_ALLREDUCE_SIGNAL_REUSE, "signal_reuse", 2),
        _make_allreduce_rounds_param(_HOST_ALLREDUCE_SIGNAL_REUSE, "signal_reuse", 4),
    )
    def test_host_tensor_allreduce_signal_reuse(self, case_run):
        """Reuse ONE signal buffer across 3 back-to-back allreduce calls."""
        case_run.assert_passed()
        assert case_run.work_dir is not None

        variant_dir = case_run.work_dir / "next_levels" / "builtin.tensor.allreduce__sum__fp32"
        assert variant_dir.is_dir()

    @st.cases(
        _make_allreduce_rounds_param(_HOST_ALLREDUCE_LOOP, "loop", 2),
        _make_allreduce_rounds_param(_HOST_ALLREDUCE_LOOP, "loop", 4),
    )
    def test_host_tensor_allreduce_loop(self, case_run):
        """Implicit-signal allreduce inside a ``for`` loop in host_orch."""
        case_run.assert_passed()
        assert case_run.work_dir is not None

        variant_dir = case_run.work_dir / "next_levels" / "builtin.tensor.allreduce__sum__fp32"
        assert variant_dir.is_dir()

    @pytest.mark.multi_card(2)
    @st.cases(
        st.case(
            _HOST_ALLREDUCE_MAX,
            name="l3_host_allreduce_max_p2",
            inputs={
                "inputs": st.tensor((2, 1, SIZE), pl.FP32, init=lambda: _make_rank_inputs(2)),
                "outputs": st.zeros((2, 1, SIZE), pl.FP32),
            },
            golden=lambda t: _expected_allreduce(t["inputs"], "max"),
            rtol=0.0,
            atol=0.0,
        ),
    )
    def test_host_tensor_allreduce_max(self, case_run):
        """Cover a non-default op in the materialized host builtin."""
        case_run.assert_passed()
        assert case_run.work_dir is not None

        variant_dir = case_run.work_dir / "next_levels" / "builtin.tensor.allreduce__max__fp32"
        assert variant_dir.is_dir()

    @pytest.mark.multi_card(2)
    @st.cases(*(_make_fp16_length_case(sz) for sz in (1, 17, 257, 8193)))
    def test_host_tensor_allreduce_fp16_arbitrary_lengths(self, case_run):
        """Cover aligned transfer tails and more than one builtin tile."""
        case_run.assert_passed()
        assert case_run.work_dir is not None

        variant_dir = case_run.work_dir / "next_levels" / "builtin.tensor.allreduce__sum__fp16"
        assert variant_dir.is_dir()

    @pytest.mark.multi_card(2)
    @st.cases(
        _make_fp16_op_case(pld.ReduceOp.Max, "max"),
        _make_fp16_op_case(pld.ReduceOp.Min, "min"),
        _make_fp16_op_case(pld.ReduceOp.Prod, "prod"),
    )
    def test_host_tensor_allreduce_fp16_reduce_ops(self, case_run):
        """Exercise non-default FP16 reductions through the host builtin."""
        case_run.assert_passed()
        assert case_run.work_dir is not None

        op_name = _FP16_OP_BY_CASE[case_run.case.name]
        variant_dir = case_run.work_dir / f"next_levels/builtin.tensor.allreduce__{op_name}__fp16"
        assert variant_dir.is_dir()

    @pytest.mark.multi_card(2)
    @st.cases(_make_fp32_length_case(17), _make_fp32_length_case(257))
    def test_host_tensor_allreduce_fp32_arbitrary_lengths(self, case_run):
        """Cover an odd tail and the first two-chunk FP32 input."""
        case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v", *sys.argv[1:]])
