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
behind masked stores. Default lengths cover physical registers and larger vectors.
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

_STORAGE_TO_CARRIER: dict[str, torch.dtype] = {
    "uint8": torch.uint8,
    "uint16": torch.int16,
    "uint32": torch.int32,
}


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


def _np_to_carrier(arr: np.ndarray, np_storage: np.dtype) -> torch.Tensor:
    carrier = _STORAGE_TO_CARRIER[np_storage.name]
    raw = np.ascontiguousarray(arr).view(np.uint8)
    return torch.from_numpy(raw.copy()).view(carrier).reshape(arr.shape)


def _carrier_to_np(tensor: torch.Tensor, np_storage: np.dtype) -> np.ndarray:
    return tensor.detach().contiguous().view(torch.uint8).numpy().view(np_storage).reshape(tensor.shape)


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


def _make_interleave_case(dtype_name: str, lanes: int, mode: str) -> st.Case:
    ir_storage, np_storage = _storage(dtype_name)
    omitted = mode == "omitted"
    body = _interleave_body(dtype_name, lanes, omitted)
    counts = (lanes,) if omitted else (0, 1, lanes // 2, lanes - 1, lanes)
    subcases = tuple((repeat, active) for repeat in range(2) for active in counts)
    num_subcases = len(subcases)
    case_label = f"{dtype_name.lower()}_{lanes}_{mode}"

    @pl.jit
    def sweep(
        src: pl.Tensor[[num_subcases, 1024], ir_storage],
        actives: pl.Tensor[[num_subcases], pl.INT32],
        out: pl.InOut[pl.Tensor[[num_subcases, 2048], ir_storage]],
    ) -> pl.Tensor[[num_subcases, 2048], ir_storage]:
        for step in pl.range(num_subcases):
            active_val = pl.tensor.read(actives, [step])
            s_row = pl.slice(src, [1, 1024], [step, 0])
            o_row = pl.slice(out, [1, 2048], [step, 0])
            o_row = body(s_row, o_row, active_val)
            out = pl.assemble(out, o_row, [step, 0])
        return out

    def make_src() -> torch.Tensor:
        by_repeat = {repeat: _inputs(dtype_name, repeat) for repeat in range(2)}
        stacked = np.stack([by_repeat[repeat] for repeat, _ in subcases], axis=0)
        return _np_to_carrier(stacked, np_storage)

    def make_actives() -> torch.Tensor:
        return torch.tensor([active for _, active in subcases], dtype=torch.int32)

    def make_out() -> torch.Tensor:
        stacked = np.full((num_subcases, 2048), 0x5A, dtype=np_storage)
        return _np_to_carrier(stacked, np_storage)

    def golden(_tensors: dict[str, torch.Tensor]) -> torch.Tensor:
        by_repeat = {repeat: _inputs(dtype_name, repeat) for repeat in range(2)}
        stacked = np.stack([_golden(by_repeat[repeat], lanes, active) for repeat, active in subcases], axis=0)
        return _np_to_carrier(stacked, np_storage)

    def compare(actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]) -> None:
        act_np = _carrier_to_np(actual["out"], np_storage)
        exp_np = _carrier_to_np(expected["out"], np_storage)
        guard = np.ones(2048, dtype=bool)
        for start in OFFSETS:
            guard[start : start + lanes] = False
        for step, (repeat, active) in enumerate(subcases):
            observed = act_np[step]
            ref = exp_np[step]
            for label, start in zip(("low", "high", "even", "odd"), OFFSETS, strict=True):
                np.testing.assert_array_equal(
                    observed[start : start + lanes],
                    ref[start : start + lanes],
                    err_msg=f"{case_label}, repeat={repeat}, active={active}, output={label}",
                )
            assert np.array_equal(observed[guard], ref[guard]), f"{case_label} guard mismatch"

    return st.case(
        sweep,
        inputs={
            "src": st.tensor((num_subcases, 1024), ir_storage, init=make_src),
            "actives": st.tensor((num_subcases,), pl.INT32, init=make_actives),
            "out": st.tensor((num_subcases, 2048), ir_storage, init=make_out),
        },
        name=f"reg_interleave_{case_label}",
        golden=golden,
        compare=compare,
    )


def _all_interleave_cases() -> list[st.Case]:
    cases: list[st.Case] = []
    for dtype_name in DTYPES:
        _, np_storage = _storage(dtype_name)
        min_lanes = 256 // np_storage.itemsize
        for lanes in VECTOR_LENGTHS:
            if lanes >= min_lanes:
                for mode in MODES:
                    cases.append(_make_interleave_case(dtype_name, lanes, mode))
    return cases


@st.cases(*_all_interleave_cases())
def test_reg_interleave_onboard(case_run: st.CaseRun) -> None:
    case_run.assert_passed()
    if case_run.work_dir is not None:
        _check_emitted_vpto(case_run.work_dir)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
