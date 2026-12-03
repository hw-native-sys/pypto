# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check scalar reads of reused GM across ordered tasks on a single A5 HBG device."""

import pypto.language as pl
import pytest
import torch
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
    with pl.manual_scope():
        out, warm = pl.submit(snapshot, payload, out, 0)
        payload, done = pl.submit(publish, new_values, payload, deps=[warm])
        out, _ = pl.submit(snapshot, payload, out, 1, deps=[done])


@pytest.mark.platforms("a5", reason="A5 HBG consumers own scalar D-cache invalidation")
def test_scalar_read_after_mte_publication(test_config):
    new_values = torch.arange(32, dtype=torch.int32).reshape(1, 32)
    payload = torch.full_like(new_values, -17)
    out = torch.full((2, 2), -1, dtype=torch.int32)
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        compiled = observe_reused_gm.compile(new_values, payload, out, config=test_config)
    # Scheduling can put the two snapshots on different cores. Also check the
    # entry acquire, so a cold D-cache cannot hide its removal from codegen.
    pto_dir = compiled.output_dir / "ptoas"
    consumer = (pto_dir / "snapshot.pto").read_text()
    before_load = consumer[: consumer.index("pto.load ")]
    assert before_load.count("pto.cmo.cacheinvalid all") == 1
    assert "pto.fence.barrier_all" not in before_load
    assert "pto.cmo.cacheinvalid" not in (pto_dir / "publish.pto").read_text()
    if test_config.codegen_only:
        return
    compiled(new_values, payload, out, config=test_config)
    assert out.tolist() == [[-17, -17], [0, 16]]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
