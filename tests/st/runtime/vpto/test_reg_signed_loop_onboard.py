# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A5 numerical coverage for the signed KV index recurrence and first-window check in one VF."""

from collections.abc import Callable

import pypto.language as pl
import pytest
import torch
from harness import st

pytestmark = pytest.mark.platforms("a5", reason="RegScope VF execution requires A5")

_FP8_ROW_BYTES = 528
_FP4_ROW_BYTES = 288
_KV_ROWS = 1024


@pl.jit.incore
def _process_indices(
    ids: pl.Tensor[[1, 384], pl.INT32],
    out: pl.InOut[pl.Tensor[[1, 448], pl.INT32]],
    valid_len: pl.Scalar[pl.INT32],
    chunks: pl.Scalar[pl.INT32],
    row_bytes: pl.Scalar[pl.INT32],
) -> pl.Tensor[[1, 448], pl.INT32]:
    src = pl.reshape(pl.load(ids, [0, 0], [1, 384], target_memory=pl.Mem.Vec), [384])
    dst = pl.reshape(pl.load(out, [0, 0], [1, 448], target_memory=pl.Mem.Vec), [448])
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        low = pl.reg.index_gen(0, lanes=64, dtype=pl.INT32)
        high = pl.reg.index_gen(64, lanes=64, dtype=pl.INT32)
        even_pos, odd_pos = pl.reg.dintlv(low, high)
        for t, (remaining,) in pl.range(chunks, init_values=(valid_len,)):
            left = pl.reg.load(src, t * 128, lanes=64)
            right = pl.reg.load(src, t * 128 + 64, lanes=64)
            even, odd = pl.reg.dintlv(left, right)
            even_valid = pl.reg.compares(even_pos, remaining, full, predicate="lt")
            odd_valid = pl.reg.compares(odd_pos, remaining, full, predicate="lt")
            a = pl.reg.select(even_valid, even, _KV_ROWS)
            b = pl.reg.select(odd_valid, odd, _KV_ROWS)
            small = pl.reg.minimum(a, b, full)
            large = pl.reg.maximum(a, b, full)

            if row_bytes == _FP8_ROW_BYTES and t == 0:
                # A contiguous window has the same base in every sorted lane,
                # including the last pair, and never reaches the padding row.
                d0 = pl.reg.sub(small, even_pos, full)
                d1 = pl.reg.sub(large, odd_pos, full)
                first = pl.reg.reduce_min(pl.reg.minimum(d0, d1, full), full)
                last = pl.reg.reduce_max(pl.reg.maximum(d0, d1, full), full)
                largest = pl.reg.reduce_max(large, full)
                single = pl.reg.full_mask(lanes=1)
                same = pl.reg.compare(first, last, single, predicate="eq")
                valid = pl.reg.compares(largest, _KV_ROWS, single, predicate="lt")
                one = pl.reg.broadcast(1, lanes=1, dtype=pl.INT32)
                flag = pl.reg.select(pl.reg.mask_and(same, valid), one, 0)
                _flag = pl.reg.store(dst, 384, flag)

            stored = pl.reg.store(dst, t * 128, small)
            _both = pl.reg.store(stored, t * 128 + 64, large)
            _final = pl.yield_(remaining - pl.const(128, pl.INT32))
    pl.store(pl.reshape(dst, [1, 448]), [0, 0], out)
    return out


@pl.jit
def _dispatch(
    ids: pl.Tensor[[1, 384], pl.INT32],
    out: pl.InOut[pl.Tensor[[1, 448], pl.INT32]],
    valid_len: pl.Scalar[pl.INT32],
    chunks: pl.Scalar[pl.INT32],
    row_bytes: pl.Scalar[pl.INT32],
) -> pl.Tensor[[1, 448], pl.INT32]:
    return _process_indices(ids, out, valid_len, chunks, row_bytes)


def _reference(ids: torch.Tensor, length: int, chunks: int, row_bytes: int) -> torch.Tensor:
    # Mask by absolute position independently of the kernel's signed recurrence.
    masked = ids.flatten().clone()
    masked[length:] = _KV_ROWS
    pairs = masked.reshape(3, 64, 2).sort(dim=-1).values
    expected = torch.full((1, 448), -1, dtype=torch.int32)
    expected[0, : chunks * 128] = pairs[:chunks].transpose(1, 2).reshape(-1)
    if chunks and row_bytes == _FP8_ROW_BYTES:
        window = pairs[0].flatten()
        consecutive = torch.all(window.diff() == 1) and window[-1] < _KV_ROWS
        expected[0, 384] = int(consecutive)
    return expected


@pytest.mark.stages("compile")
@st.cases(st.case(_dispatch, name="reg_signed_loop"))
def test_reg_signed_loop_onboard(case_run: st.CaseRun, case_handle: Callable | None) -> None:
    helpers = list((case_run.work_dir / "vpto").rglob("*.pto"))
    assert len(helpers) == 1
    source = helpers[0].read_text()
    assert source.count("scf.for ") == 1 and "iter_args(" in source
    assert "scf.if " in source and "arith.subi " in source
    if case_handle is None:
        return

    # Reverse each pair to exercise sorting. Break the second window so a
    # repeated FP8 check would overwrite the first chunk's successful flag.
    offsets = torch.arange(384, dtype=torch.int32).reshape(-1, 2).flip(1).reshape(1, 384)
    offsets[0, 130] += 7
    for length, chunks, row_bytes, base in (
        (0, 0, _FP8_ROW_BYTES, 11),  # Ordinary zero-trip loop leaves every sentinel untouched.
        (0, 1, _FP8_ROW_BYTES, 11),  # Empty decode still writes a masked chunk and clears the flag.
        (1, 3, _FP8_ROW_BYTES, 11),  # Later thresholds are negative. Unsigned compares leak indices.
        (127, 1, _FP8_ROW_BYTES, 11),
        (128, 1, _FP8_ROW_BYTES, 11),
        (128, 1, _FP8_ROW_BYTES, _KV_ROWS - 127),  # Consecutive but ends on the invalid row.
        (129, 2, _FP8_ROW_BYTES, 11),
        (383, 3, _FP8_ROW_BYTES, 11),
        (384, 3, _FP4_ROW_BYTES, 11),
    ):
        ids = offsets + base
        expected = _reference(ids, length, chunks, row_bytes)
        actual = torch.full_like(expected, -1)
        case_handle(ids, actual, length, chunks, row_bytes)
        torch.testing.assert_close(
            actual, expected, rtol=0, atol=0, msg=f"{length=}, {chunks=}, {row_bytes=}, {base=}"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
