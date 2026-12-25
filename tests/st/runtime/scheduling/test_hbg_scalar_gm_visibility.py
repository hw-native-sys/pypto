# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check scalar reads of reused GM across ordered tasks on a single A5 HBG device."""

from pathlib import Path

import pypto.language as pl
import pytest
import torch
from harness import st
from pypto import passes


@pl.jit.incore
def snapshot(
    payload: pl.Tensor[[1, 32], pl.INT32],
    out: pl.InOut[pl.Tensor[[2, 2], pl.INT32]],
    row: pl.Scalar[pl.INDEX],
) -> pl.Tensor[[2, 2], pl.INT32]:
    out = pl.write(out, [row, 0], pl.read(payload, [0, 0]))
    return pl.write(out, [row, 1], pl.read(payload, [0, 16]))


@pl.jit.incore
def publish(
    new_values: pl.Tensor[[1, 32], pl.INT32],
    payload: pl.InOut[pl.Tensor[[1, 32], pl.INT32]],
) -> pl.Tensor[[1, 32], pl.INT32]:
    return pl.store(pl.load(new_values, [0, 0], [1, 32]), [0, 0], payload)


@pl.jit
def observe_reused_gm(
    new_values: pl.Tensor[[1, 32], pl.INT32],
    payload: pl.InOut[pl.Tensor[[1, 32], pl.INT32]],
    out: pl.InOut[pl.Tensor[[2, 2], pl.INT32]],
):
    pl.system.set_outer_calendar_hash(0)
    with pl.manual_scope():
        out, warm = pl.submit(snapshot, payload, out, 0)
        payload, done = pl.submit(publish, new_values, payload, deps=[warm])
        out, _ = pl.submit(snapshot, payload, out, 1, deps=[done])


def _observe_reused_gm_golden(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        "payload": tensors["new_values"].clone(),
        "out": torch.tensor([[-17, -17], [0, 16]], dtype=torch.int32),
    }


def _read_emitted_pto(work_dir: Path, filename: str) -> str:
    ptoas_path = work_dir / "ptoas" / filename
    if ptoas_path.is_file():
        return ptoas_path.read_text()
    roots = [(work_dir / sub).resolve() for sub in ("kernels", "ptoas") if (work_dir / sub).exists()] or [
        work_dir.resolve()
    ]
    matches = sorted({path.resolve() for root in roots for path in root.rglob(filename)})
    assert matches, f"Expected emitted {filename} under {work_dir}"
    return matches[0].read_text()


@pytest.mark.platforms("a5", reason="A5 HBG consumers own scalar D-cache invalidation")
@pytest.mark.compile(runtime=passes.RuntimeKind.HOST_BUILD_GRAPH)
@st.cases(
    st.case(
        observe_reused_gm,
        inputs={
            "new_values": st.arange(32, dtype=pl.INT32, shape=(1, 32)),
            "payload": st.full((1, 32), -17, pl.INT32),
            "out": st.full((2, 2), -1, pl.INT32),
        },
        name="observe_reused_gm",
        golden=_observe_reused_gm_golden,
        rtol=0,
        atol=0,
    ),
)
def test_scalar_read_after_mte_publication(case_run: st.CaseRun) -> None:
    case_run.assert_passed()
    assert case_run.work_dir is not None

    # Scheduling can put the two snapshots on different cores. Also check the
    # entry acquire, so a cold D-cache cannot hide its removal from codegen.
    consumer = _read_emitted_pto(case_run.work_dir, "snapshot.pto")
    before_load = consumer[: consumer.index("pto.load ")]
    assert before_load.count("pto.cmo.cacheinvalid all") == 1
    assert "pto.fence.barrier_all" not in before_load
    assert "pto.cmo.cacheinvalid" not in _read_emitted_pto(case_run.work_dir, "publish.pto")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
