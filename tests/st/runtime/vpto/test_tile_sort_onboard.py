# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""A5 standalone VPTO acceptance for block sorting and two rounds of merging."""

import ctypes
import importlib
import os
import runpy
import sys
from contextlib import ExitStack
from pathlib import Path

import pypto.language as pl
import pytest
import torch
from pypto import backend, ir

pytestmark = pytest.mark.platforms("a5", reason="Direct UB sorting requires A5 vector instructions")
_FIXTURE = Path(__file__).resolve().parents[3] / "ut/backend/vpto_vf_validation/test_validation.py"


def _generate_sort(directory: Path, dtype, width: int) -> Path:
    step = 32 * width
    capacity = 320 * width
    cols = 256 * width
    lanes = 32 * width

    @pl.jit.incore
    def sort_topk(
        src: pl.Tensor[[1, 320], dtype],
        ids: pl.Tensor[[1, 320], pl.UINT32],
        blocks: pl.Out[pl.Tensor[[1, capacity], dtype]],
        result: pl.Out[pl.Tensor[[1, cols], dtype]],
        repeats: pl.Scalar[pl.INT32],
    ) -> tuple[pl.Tensor[[1, capacity], dtype], pl.Tensor[[1, cols], dtype]]:
        values = pl.load(src, [0, 0], [1, 320], target_memory=pl.MemorySpace.Vec)
        indices = pl.load(ids, [0, 0], [1, 320])
        # Check the dependency from an inline VF to the native sort. Only
        # the first register is updated, so stale reads alter the final order.
        flat = pl.reshape(values, [320])
        with pl.reg_scope():
            r = pl.reg.load(flat, offset=0, lanes=lanes)
            updated = pl.reg.store(flat, offset=0, value=pl.reg.add(r, r))
        row = pl.reshape(updated, [1, 320])
        a = pl.tile.sort32(row, indices, repeat_times=repeats)
        blocks = pl.store(a, [0, 0], blocks)
        b = pl.tile.mrgsort(
            a,
            a,
            a,
            a,
            lengths=(32, 32, 32, 32),
            offsets=(0, step, 2 * step, 3 * step),
            out_cols=cols,
            repeat_times=2,
        )
        c = pl.tile.mrgsort(
            b,
            b,
            b,
            b,
            lengths=(128, 128, 0, 0),
            offsets=(0, 4 * step, 0, 0),
            out_cols=cols,
        )
        result = pl.store(c, [0, 0], result)
        return blocks, result

    ir.compile(
        sort_topk.specialize(),
        output_dir=str(directory),
        backend_type=backend.BackendType.Ascend950,
        skip_ptoas=True,
        dump_passes=False,
    )
    return directory / "kernels/aiv/sort_topk.pto"


def _compile(source: Path, fp16: bool):
    # The native VPTO object has a standalone launch ABI. Use PTOAS's own
    # launcher on the PyPTO-generated file, without an orchestration wrapper.
    pto = importlib.import_module("ptodsl.pto")
    score = pto.f16 if fp16 else pto.f32

    @pto.jit(
        name="sort_topk", target="a5", backend="vpto", mode="explicit", insert_sync=True, source=str(source)
    )
    def launch(
        src: pto.ptr(score, "gm"),
        ids: pto.ptr(pto.ui32, "gm"),
        blocks: pto.ptr(score, "gm"),
        result: pto.ptr(score, "gm"),
        repeats: pto.i32,
    ):
        pass

    return launch.compile()


def _execute(kernel, device: int, tensors: tuple[torch.Tensor, ...]) -> None:
    """Only the bounded worker owns an ACL context. The CI image needs no torch_npu."""
    acl = ctypes.CDLL("libascendcl.so")

    def check(status: int, operation: str) -> None:
        assert status == 0, f"{operation} failed with ACL status {status}"

    with ExitStack() as cleanup:
        check(acl.aclInit(None), "init")
        cleanup.callback(acl.aclFinalize)
        check(acl.aclrtSetDevice(device), "set device")
        cleanup.callback(acl.aclrtResetDevice, device)
        stream = ctypes.c_void_p()
        check(acl.aclrtCreateStream(ctypes.byref(stream)), "create stream")
        cleanup.callback(acl.aclrtDestroyStream, stream)
        buffers = []
        for tensor in tensors:
            ptr = ctypes.c_void_p()
            size = ctypes.c_size_t(tensor.nbytes)
            host = ctypes.c_void_p(tensor.data_ptr())
            check(acl.aclrtMalloc(ctypes.byref(ptr), size, 0), "allocate")
            cleanup.callback(acl.aclrtFree, ptr)
            check(acl.aclrtMemcpy(ptr, size, host, size, 1), "copy to device")
            buffers.append(ptr)
        kernel[1, stream](*buffers, 8)
        check(acl.aclrtSynchronizeStream(stream), "synchronize sort")
        for tensor, ptr in zip(tensors[2:], buffers[2:], strict=True):
            size = ctypes.c_size_t(tensor.nbytes)
            check(acl.aclrtMemcpy(ctypes.c_void_p(tensor.data_ptr()), size, ptr, size, 2), "copy to host")


def _worker(directory: Path, precision: str, device: int) -> None:
    fp16 = precision == "fp16"
    dtype, width = (torch.float16, 4) if fp16 else (torch.float32, 2)
    source = _generate_sort(directory, pl.FP16 if fp16 else pl.FP32, width)
    kernel = _compile(source, fp16)
    if device < 0:
        return

    # The 64 unused elements would outrank all 192 candidates. Only the
    # initialized 256-position prefix may participate in either stage.
    scores = torch.full((320,), 99, dtype=dtype)
    scores[:192] = torch.arange(192).remainder(17)
    scores[192:256] = -float("inf")
    indices = torch.arange(320, 0, -1, dtype=torch.int32)
    blocks = torch.full((320 * width,), -777, dtype=dtype)
    merged = torch.full((256 * width,), -777, dtype=dtype)
    _execute(kernel, device, (scores, indices, blocks, merged))
    scores[: 32 * width] *= 2
    assert torch.all(blocks[256 * width :] == -777)
    for actual, length in ((blocks, 32), (merged, 256)):
        # Stable order matters for ties. The index is the second 32-bit
        # word even for FP16, whose first word includes padding.
        runs = scores[:256].reshape(-1, length)
        order = torch.argsort(runs, descending=True, stable=True)
        expected_ids = indices[:256].reshape_as(runs).gather(1, order)
        assert torch.equal(actual[: 256 * width : width], runs.gather(1, order).flatten())
        assert torch.equal(actual.view(torch.int32)[1:512:2], expected_ids.flatten())


@pytest.mark.parametrize("precision", ["fp16", "fp32"])
def test_sort32_mrgsort_onboard(precision: str, request: pytest.FixtureRequest, tmp_path: Path) -> None:
    support = runpy.run_path(str(_FIXTURE))
    codegen_only = request.config.getoption("--codegen-only")
    if not codegen_only and os.environ.get("PYPTO_RUN_VPTO_ONBOARD") != "1":
        pytest.skip("Set PYPTO_RUN_VPTO_ONBOARD=1 on a reserved A5 device")
    directory = tmp_path if codegen_only else Path(os.environ["PYPTO_VPTO_RUNTIME_OUTPUT"])
    device = "-1" if codegen_only else os.environ["PYPTO_VPTO_DEVICE_ID"]
    if not codegen_only:
        assert int(device) >= 0
        assert not os.environ.get("MSPROF_SIMULATOR_MODE")
    support["run"](
        directory,
        "sort",
        [sys.executable, Path(__file__).resolve(), "--worker", directory, precision, device],
        env={**os.environ, "PTOAS_BIN": support["require_ptoas"]()},
        timeout=int(os.environ.get("PYPTO_VPTO_TIMEOUT", "600")),
    )


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        _worker(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
    else:
        raise SystemExit(pytest.main([__file__, "-v", *sys.argv[1:]]))
