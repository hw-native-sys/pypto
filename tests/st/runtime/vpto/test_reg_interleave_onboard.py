# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check native masked and omitted-mask interleave on A5.

Both outputs are stored without the governing mask so ignored masks cannot hide
behind masked stores. Pass --lanes 8 to opt into short-vector qualification.
"""

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pypto.language as pl
import pytest
import torch

_ST_DIR = Path(__file__).resolve().parents[2]
if str(_ST_DIR) not in sys.path:
    sys.path.insert(0, str(_ST_DIR))

from harness import st  # noqa: E402

pytestmark = pytest.mark.platforms("a5", reason="Interleave qualification requires A5")
ROOT = Path(__file__).resolve().parents[4]
DTYPES = ("INT8", "UINT8", "INT16", "UINT16", "INT32", "UINT32", "FP16", "BF16", "FP32")
VECTOR_LENGTHS = (8, 64, 128, 256)
MODES = ("masked", "omitted")
OFFSETS = (256, 640, 1024, 1408)


def _storage(dtype: str) -> tuple[Any, np.dtype]:
    bits = 8 if dtype.endswith("8") else 16 if dtype.endswith("16") else 32
    return getattr(pl, f"UINT{bits}"), np.dtype(f"uint{bits}")


def _interleave_body(dtype_name: str, lanes: int, omitted: bool):
    storage, _ = _storage(dtype_name)
    dtype = getattr(pl, dtype_name)

    @pl.jit.incore
    def body(
        src: pl.Tensor[[1, 1024], storage],
        out: pl.InOut[pl.Tensor[[1, 2048], storage]],
        n: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[1, 2048], storage]:
        a = pl.reshape(pl.load(src, [0, 0], [1, 1024], target_memory=pl.MemorySpace.Vec), [1024])
        c = pl.reshape(pl.load(out, [0, 0], [1, 2048], target_memory=pl.MemorySpace.Vec), [2048])
        if not omitted:
            count = pl.cast(n, pl.INDEX)
        with pl.reg_scope():
            first = pl.reg.load(a, lanes=lanes)
            second = pl.reg.load(a, offset=512, lanes=lanes)
            x = pl.reg.interpret_cast(first, dtype=dtype)
            y = pl.reg.interpret_cast(second, dtype=dtype)
            if omitted:
                low, high = pl.reg.intlv(x, y)
                even, odd = pl.reg.dintlv(x, y)
            else:
                mask = pl.reg.active_mask(count, lanes=lanes)
                low, high = pl.reg.intlv(x, y, mask)
                even, odd = pl.reg.dintlv(x, y, mask)
            low_bits = pl.reg.interpret_cast(low, dtype=storage)
            high_bits = pl.reg.interpret_cast(high, dtype=storage)
            even_bits = pl.reg.interpret_cast(even, dtype=storage)
            odd_bits = pl.reg.interpret_cast(odd, dtype=storage)
            c = pl.reg.store(c, offset=256, value=low_bits)
            c = pl.reg.store(c, offset=640, value=high_bits)
            c = pl.reg.store(c, offset=1024, value=even_bits)
            c = pl.reg.store(c, offset=1408, value=odd_bits)
        pl.store(pl.reshape(c, [1, 2048]), [0, 0], out)
        return out

    return body


def _program(dtype_name: str, lanes: int, omitted: bool):
    storage, _ = _storage(dtype_name)
    body = _interleave_body(dtype_name, lanes, omitted)

    @pl.jit
    def dispatch(
        src: pl.Tensor[[1, 1024], storage],
        out: pl.InOut[pl.Tensor[[1, 2048], storage]],
        n: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[1, 2048], storage]:
        return body(src, out, n)

    return dispatch


def _inputs(dtype: str, repeat: int) -> np.ndarray:
    _, storage = _storage(dtype)
    # Independent deterministic streams distinguish the two sources and result
    # halves. All nonzero payloads expose inactive lanes left unmasked.
    rng = np.random.default_rng(1732 + repeat)
    data = rng.integers(1, np.iinfo(storage).max, size=1024, dtype=storage)
    if dtype == "BF16":
        # Include signed zeros, subnormals, infinities and several NaN payloads.
        special = np.array([0, 0x8000, 1, 0x807F, 0x7F80, 0xFF80, 0x7FC1, 0x7F81], dtype=storage)
        data[:8] = np.roll(special, repeat)
        data[512:520] = np.roll(special[::-1], repeat)
    return data


def _golden(data: np.ndarray, lanes: int, active: int) -> np.ndarray:
    lhs, rhs = data[:lanes], data[512 : 512 + lanes]
    interleaved = np.stack((lhs, rhs), axis=1).reshape(-1)
    joined = np.concatenate((lhs, rhs))
    outputs = (interleaved[:lanes], interleaved[lanes:], joined[::2], joined[1::2])
    expected = np.full(2048, 0x5A, dtype=data.dtype)
    for offset, values in zip(OFFSETS, outputs, strict=True):
        expected[offset : offset + lanes] = 0
        expected[offset : offset + active] = values[:active]
    return expected


def _check_emitted_vpto(work_dir: Path) -> None:
    helpers = sorted((work_dir / "vpto").rglob("*.pto"))
    assert len(helpers) == 1
    assert "vpto_sources" in (work_dir / "kernel_config.py").read_text()
    source = helpers[0].read_text()
    assert source.count("pto.vmi.vintlv ") == 1
    assert source.count("pto.vmi.vdintlv ") == 1
    assert "pto.vmi.vsel " not in source
    assert "interleave_zero" not in source
    # Only the two input and four output bit transports remain.
    assert source.count("pto.vmi.vinterpret_cast ") == 6


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Choose the requested lane counts before Stage 1 case discovery."""
    selected = metafunc.config.getoption("--lanes", default=None)
    cases = []
    for dtype in DTYPES:
        _, storage = _storage(dtype)
        lengths = selected or [n for n in VECTOR_LENGTHS if n >= 256 // storage.itemsize]
        for lanes in lengths:
            for mode in MODES:
                name = f"reg_interleave_{dtype.lower()}_{lanes}_{mode}"
                case = st.case(_program(dtype, lanes, mode == "omitted"), name=name)
                cases.append(pytest.param(case, dtype, lanes, mode, id=name))
    metafunc.parametrize(("_st_case", "dtype", "lanes", "mode"), cases)


@pytest.fixture(autouse=True)
def _require_prepared_binary(case_run: st.CaseRun, test_config, monkeypatch: pytest.MonkeyPatch) -> None:
    """Guard the first load in vpto_worker without blocking other Stage 1 compilations."""
    if test_config.codegen_only:
        return
    from pypto.runtime.kernel_compiler import KernelCompiler  # noqa: PLC0415

    compile_incore = KernelCompiler.compile_incore
    work_dir = case_run.work_dir.resolve()

    def guard(self, source_path, *args, **kwargs):
        if Path(source_path).resolve().is_relative_to(work_dir):
            raise AssertionError("Device execution must reuse prepared binaries")
        return compile_incore(self, source_path, *args, **kwargs)

    monkeypatch.setattr(KernelCompiler, "compile_incore", guard)


@pytest.mark.stages("compile")
def test_reg_interleave_onboard(case_run: st.CaseRun, vpto_worker, dtype: str, lanes: int, mode: str) -> None:
    _check_emitted_vpto(case_run.work_dir)
    if vpto_worker is None:
        return
    handle = vpto_worker.register(case_run.compiled)
    counts = (lanes,) if mode == "omitted" else (0, 1, lanes // 2, lanes - 1, lanes)
    for repeat in range(2):
        data = _inputs(dtype, repeat)
        src = torch.from_numpy(data.reshape(1, 1024).copy())
        for active in counts:
            expected = _golden(data, lanes, active)
            actual = torch.from_numpy(np.full((1, 2048), 0x5A, dtype=data.dtype))
            handle(src, actual, active)
            # Compare raw bits across all four results and the untouched guard regions.
            np.testing.assert_array_equal(
                actual.numpy().reshape(-1), expected, err_msg=f"repeat={repeat}, active={active}"
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v", *sys.argv[1:]])
