# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Cross-core release/acquire handshake through the persistent A5 task ABI."""

import sys
from pathlib import Path
from typing import Any

import pypto.language as pl
import pytest
import torch

_ST_DIR = Path(__file__).resolve().parents[2]
if str(_ST_DIR) not in sys.path:
    sys.path.insert(0, str(_ST_DIR))

from harness import st  # noqa: E402

pytestmark = pytest.mark.platforms("a5", reason="Native scalar GM accesses require A5")

PAYLOADS = (42, -1234567, 7654321)
_NUM_PAYLOADS = len(PAYLOADS)
# Keep each per-step GM slice 32-byte aligned (8 x INT32 = 32 bytes).
_SLOT_STRIDE = 8
_TOTAL_ELEMS = _NUM_PAYLOADS * _SLOT_STRIDE


def _make_poll_kernel(core: Any):
    @pl.jit.incore(level=core)
    def poll(
        flags: pl.InOut[pl.Tensor[[3], pl.INT32]],
        result: pl.Out[pl.Tensor[[2], pl.INT32]],
        payload: pl.Scalar[pl.INT32],
    ) -> tuple[pl.Tensor[[3], pl.INT32], pl.Tensor[[2], pl.INT32]]:
        if pl.get_block_idx() == 0:
            # The consumer takes its first sample before allowing the producer to publish.
            entered = pl.tensor.read(flags, 2, cache=pl.CachePolicy.DCACHE_BYPASS)
            attempts = 0
            while entered == 0 and attempts < 1000000:
                entered = pl.tensor.read(flags, 2, cache=pl.CachePolicy.DCACHE_BYPASS)
                attempts = attempts + 1
            if entered == 1:
                pl.tensor.write(flags, 1, payload, cache=pl.CachePolicy.DCACHE_BYPASS)
                pl.system.fence()
                pl.tensor.write(flags, 0, 1, cache=pl.CachePolicy.DCACHE_BYPASS)
        else:
            ready = pl.tensor.read(flags, 0, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.tensor.write(result, 0, ready, cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.system.fence()
            pl.tensor.write(flags, 2, 1, cache=pl.CachePolicy.DCACHE_BYPASS)
            retries = 0
            while ready == 0 and retries < 1000000:
                ready = pl.tensor.read(flags, 0, cache=pl.CachePolicy.DCACHE_BYPASS)
                retries = retries + 1
            if ready == 1:
                pl.system.fence()
                value = pl.tensor.read(flags, 1, cache=pl.CachePolicy.DCACHE_BYPASS)
                pl.tensor.write(result, 1, value, cache=pl.CachePolicy.DCACHE_BYPASS)
            else:
                pl.tensor.write(result, 1, -1, cache=pl.CachePolicy.DCACHE_BYPASS)
        return flags, result

    @pl.jit
    def sweep(
        payloads: pl.Tensor[[_NUM_PAYLOADS], pl.INT32],
        flags: pl.InOut[pl.Tensor[[_TOTAL_ELEMS], pl.INT32]],
        result: pl.InOut[pl.Tensor[[_TOTAL_ELEMS], pl.INT32]],
    ) -> tuple[pl.Tensor[[_TOTAL_ELEMS], pl.INT32], pl.Tensor[[_TOTAL_ELEMS], pl.INT32]]:
        for step in pl.range(_NUM_PAYLOADS):
            payload = pl.tensor.read(payloads, [step])
            f_slot = pl.slice(flags, [3], [step * _SLOT_STRIDE])
            r_slot = pl.slice(result, [2], [step * _SLOT_STRIDE])
            with pl.spmd(2, sync_start=True):
                f_slot, r_slot = poll(f_slot, r_slot, payload)
            flags = pl.assemble(flags, f_slot, [step * _SLOT_STRIDE])
            result = pl.assemble(result, r_slot, [step * _SLOT_STRIDE])
        return flags, result

    return sweep


def _make_payloads() -> torch.Tensor:
    return torch.tensor(PAYLOADS, dtype=torch.int32)


def _flag_poll_golden(_tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    expected_flags = torch.zeros(_TOTAL_ELEMS, dtype=torch.int32)
    expected_result = torch.full((_TOTAL_ELEMS,), -99, dtype=torch.int32)
    for step, payload in enumerate(PAYLOADS):
        base = step * _SLOT_STRIDE
        expected_flags[base : base + 3] = torch.tensor([1, payload, 1], dtype=torch.int32)
        expected_result[base : base + 2] = torch.tensor([0, payload], dtype=torch.int32)
    return {"flags": expected_flags, "result": expected_result}


def _make_flag_poll_case(core: Any) -> st.Case:
    return st.case(
        _make_poll_kernel(core),
        inputs={
            "payloads": st.tensor((_NUM_PAYLOADS,), pl.INT32, init=_make_payloads),
            "flags": st.zeros((_TOTAL_ELEMS,), pl.INT32),
            "result": st.full((_TOTAL_ELEMS,), -99, pl.INT32),
        },
        name=f"scalar_flag_poll_{core.name.lower()}",
        golden=_flag_poll_golden,
        rtol=0.0,
        atol=0.0,
    )


@st.cases(
    _make_flag_poll_case(pl.Level.AIC),
    _make_flag_poll_case(pl.Level.AIV),
)
def test_persistent_scalar_flag_poll(case_run: st.CaseRun) -> None:
    case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
