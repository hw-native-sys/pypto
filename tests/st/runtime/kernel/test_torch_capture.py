# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native Torch graph capture after eager warmup, with no graph method hooks."""

import ctypes
import importlib
import os
import subprocess
import sys
from pathlib import Path

import pypto.language as pl
import pytest
import torch
from pypto.torch import init

from tests.st.runtime.kernel.test_torch_eager import eager_add_bias, require_kernel_npu


@pl.jit.incore
def _nz_mm_core(
    x: pl.Tensor[[16, 64], pl.BF16],
    w: pl.Tensor[[32, 64], pl.BF16, pl.NZ],
    out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
):
    a = pl.load(x, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
    b = pl.load(w, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
    pl.store(pl.matmul(a, pl.tile.transpose_view(b)), [0, 0], out)
    return out


@pl.jit
def nz_matmul(
    x: pl.Tensor[[16, 64], pl.BF16],
    w: pl.Tensor[[32, 64], pl.BF16, pl.NZ],
    out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
):
    out = _nz_mm_core(x, w, out)
    return out


def _nz_inputs() -> tuple[torch.Tensor, torch.Tensor]:
    # Asymmetric, nonconstant blocks expose a swapped row/column layout.
    x = (torch.arange(16 * 64).reshape(16, 64) % 13 - 6).to(torch.bfloat16)
    w = (torch.arange(32 * 64).reshape(32, 64) % 19 - 9).to(torch.bfloat16)
    return x, w


def _run_native_nz(device: int) -> None:
    """Check format-29 borrowing on eager launch and changed-input graph replay."""
    torch_npu = importlib.import_module("torch_npu")
    npu = torch_npu.npu
    npu.config.allow_internal_format = True
    x, w = _nz_inputs()
    stream = npu.Stream(device=device)
    with npu.stream(stream):
        source = x.to(f"npu:{device}")
        dense = w.to(source.device)
        weight = torch_npu.npu_format_cast(dense, 29)
        assert torch_npu.get_npu_format(weight) == 29
        out = torch.full((16, 32), float("nan"), device=source.device, dtype=torch.float32)
        assert nz_matmul(source, weight, out) is out
        stream.synchronize()
        torch.testing.assert_close(out.cpu(), x.float() @ w.float().T, rtol=0, atol=0)
        # A cached specialization must still reject ND storage of the same shape.
        with pytest.raises(ValueError, match="requires native NZ storage"):
            nz_matmul(source, dense, out)

        graph = npu.NPUGraph()
        with npu.graph(graph, stream=stream):
            assert nz_matmul(source, weight, out) is out
        for delta in (1, -2):
            updated = x + delta
            source.copy_(updated)
            out.fill_(float("nan"))
            graph.replay()
            stream.synchronize()
            torch.testing.assert_close(out.cpu(), updated.float() @ w.float().T, rtol=0, atol=0)
        graph.reset()


def _reference_input() -> torch.Tensor:
    return torch.arange(32 * 64, dtype=torch.float32).reshape(32, 64) / 64


def _run_capture_cases(device: int, runtime: str, platform: str, cases: list[str]) -> None:
    torch_npu = importlib.import_module("torch_npu")
    if not torch_npu.npu.is_available():
        sys.exit(77)
    npu = torch_npu.npu
    npu.set_device(device)
    graph_type = npu.NPUGraph
    original_methods = tuple(
        getattr(graph_type, name) for name in ("capture_begin", "capture_end", "replay", "reset")
    )
    init(device=device, platform=platform, runtime=runtime)
    for case in cases:
        # The parent includes the child's stderr on failure, even for native errors.
        print(f"Running Torch capture scenario {case!r}", file=sys.stderr, flush=True)
        if case == "native_nz":
            _run_native_nz(device)
        else:
            _check_capture_case(case, device, npu, original_methods)


def _check_capture_case(case: str, device: int, npu, original_methods: tuple) -> None:
    reference = _reference_input()
    graph_type = npu.NPUGraph
    stream = npu.Stream(device=device)
    replay_stream = npu.Stream(device=device)
    graphs = []
    frames = []
    with npu.stream(stream):
        x = reference.to(device=f"npu:{device}")
        warm = torch.empty_like(x)
        if case == "cold":
            graph = graph_type()
            with npu.graph(graph, stream=stream):
                with pytest.raises(RuntimeError, match="not prepared"):
                    eager_add_bias(x, 1.5, warm)
                torch.add(x, x, out=warm)
            graph.replay()
            stream.synchronize()
            torch.testing.assert_close(warm.cpu(), reference * 2, rtol=0, atol=0)
            graph.reset()
            return
        eager_add_bias(x, 1.5, warm)
        stream.synchronize()
        if case == "joined":
            graph = graph_type()
            with npu.graph(graph, stream=stream):
                eager_add_bias(x, 1.5, warm)
                replay_stream.wait_stream(stream)
                with npu.stream(replay_stream), pytest.raises(ValueError, match="single NPU stream"):
                    eager_add_bias(x, 2.0, warm)
                stream.wait_stream(replay_stream)
            graph.replay()
            stream.synchronize()
            torch.testing.assert_close(warm.cpu(), reference + 1.5, rtol=0, atol=0)
            graph.reset()
            eager_add_bias(x, 2.0, warm)
            stream.synchronize()
            torch.testing.assert_close(warm.cpu(), reference + 2.0, rtol=0, atol=0)
            return
        assert case == "multi"
        for _ in range(3):
            pre, mid, out, result = [torch.full_like(x, float("nan")) for _ in range(4)]
            graph = graph_type()
            scalar = ctypes.c_float(1.5)
            with npu.graph(graph, stream=stream):
                torch.add(x, 0.25, out=pre)
                assert eager_add_bias(pre, scalar, mid) is mid
                assert eager_add_bias(mid, -0.5, out) is out
                torch.mul(out, 2, out=result)
            scalar.value = 99  # Replay uses the capture-time scalar snapshot.
            graphs.append(graph)
            frames.append((pre, mid, out, result))
        # End/reset/replay remain the original framework methods.
        assert original_methods == tuple(
            getattr(graph_type, name) for name in ("capture_begin", "capture_end", "replay", "reset")
        )
        stream.synchronize()
    with npu.stream(replay_stream):
        for offset in (0, 3, -2):
            x.copy_(reference + offset)
            for graph in graphs:
                graph.replay()
            replay_stream.synchronize()
            for *_, result in frames:
                torch.testing.assert_close(result.cpu(), (reference + offset + 1.25) * 2, rtol=0, atol=0)
    from pypto.runtime.kernel.context import get_process_kernel_state  # noqa: PLC0415

    state = get_process_kernel_state()
    captured = [ticket for ticket in state._submissions if ticket.capture is not None]
    assert len(captured) == 6
    eager_add_bias(x, 2, warm)  # Live graph owners survive subsequent ordinary calls.
    assert all(not ticket.retired for ticket in captured)
    npu.synchronize()
    graphs.pop(0).reset()
    eager_add_bias(x, 2, warm)  # Reclaim one model while two remain live.
    assert all(ticket.retired for ticket in captured[:2])
    assert all(not ticket.retired for ticket in captured[2:])
    npu.synchronize()
    with npu.stream(replay_stream):
        x.fill_(7)
        for graph in graphs:
            graph.replay()
        replay_stream.synchronize()
    for *_, result in frames[1:]:
        torch.testing.assert_close(result.cpu(), torch.full_like(reference, 16.5), rtol=0, atol=0)
    for graph in graphs:
        graph.reset()
    # The next ordinary op reclaims every remaining model before its enqueue.
    eager_add_bias(x, 2, warm)
    assert all(ticket.retired for ticket in captured)
    npu.synchronize()
    torch.testing.assert_close(warm.cpu(), torch.full_like(reference, 9), rtol=0, atol=0)


@pytest.mark.parametrize("task_queue", ["0", "1"])
@pytest.mark.parametrize("runtime", ["tensormap_and_ringbuffer", "host_build_graph"])
@pytest.mark.parametrize(
    "cases",
    [
        # Refusal must precede warmup. Multi retires every graph before joined
        # tests rejection on a second stream. NZ changes process-wide format policy.
        pytest.param(("cold", "multi", "joined"), id="cold-multi-joined"),
        pytest.param(("native_nz",), id="native_nz", marks=pytest.mark.platforms("a5")),
    ],
)
def test_torch_capture_execution(test_config, runtime, cases, task_queue):
    require_kernel_npu(test_config, runtime)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys; ns = runpy.run_path(sys.argv[1]); "
            "ns['_run_capture_cases'](int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5:])",
            str(Path(__file__).resolve()),
            str(test_config.device_id),
            runtime,
            test_config.platform,
            *cases,
        ],
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(sys.path),
            "TASK_QUEUE_ENABLE": task_queue,
            "ASCEND_LAUNCH_BLOCKING": "0",
            "PYTHONOPTIMIZE": "0",
        },
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if result.returncode == 77:
        pytest.skip("torch_npu reports no available NPU in the child process")
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
