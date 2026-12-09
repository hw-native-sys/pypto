# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A real Pro task between kernels from two other frontends on A5 HBG."""

import json
from dataclasses import replace

import pypto.language as pl
import pytest
from pypto import passes


@pl.jit.incore
def _plus_one(x: pl.Tensor, out: pl.Out[pl.Tensor]):
    tile = pl.load(x, [0, 0], [1, 64])
    return pl.store(pl.tile.adds(tile, 1.0), [0, 0], out)


@pl.jit.incore
def _minus_one(x: pl.Tensor, out: pl.Out[pl.Tensor]):
    tile = pl.load(x, [0, 0], [1, 64])
    return pl.store(pl.tile.adds(tile, -1.0), [0, 0], out)


@pytest.mark.platforms("a5", reason="PyPTO Pro device callables target the A5 HBG executor")
def test_three_frontends_on_one_graph(test_config, tmp_path):
    import torch  # noqa: PLC0415

    pro = pytest.importorskip("pypto_pro.language")
    pytest.importorskip("pypto_pro.interop")
    cb = pytest.importorskip("cannbotdsl")
    if not hasattr(cb, "export_device"):
        pytest.skip("CANNBotDSL device export is required")

    @pro.jit(auto_mutex=False)
    def pro_double(x: pro.Tensor[[1, 64], pro.DT_FP32], out: pro.Tensor[[1, 64], pro.DT_FP32]):
        kind = pro.TileType(shape=[1, 64], dtype=pro.DT_FP32, target_memory=pro.MemorySpace.Vec)
        a = pro.make_tile(kind, addr=0)
        b = pro.make_tile(kind, addr=256)
        with pro.section_vector():
            pro.load(a, x, [0, 0])
            pro.system.bar_all()
            pro.add(b, a, a)
            pro.system.bar_all()
            pro.store(out, b, [0, 0])

    @cb.kernel
    def plus_three(x, out):
        for j in cb.range(64):
            out[0, j] = x[0, j] + 3.0

    @pl.jit
    def pipeline(x: pl.Tensor, out: pl.Out[pl.Tensor]):
        a = pl.create_tensor([1, 64], dtype=pl.FP32)
        b = pl.create_tensor([1, 64], dtype=pl.FP32)
        c = pl.create_tensor([1, 64], dtype=pl.FP32)
        a = _plus_one(x, a)
        pro_double(a, b)
        plus_three(b, c)
        return _minus_one(c, out)

    x = torch.arange(-32, 32, dtype=torch.float32).reshape(1, 64)
    out = torch.full_like(x, float("nan"))
    config = replace(test_config, save_kernels=True, save_kernels_dir=str(tmp_path), enable_dep_gen=True)
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        compiled = pipeline.compile(x, out, config=config)
    compiled.load()
    if config.codegen_only:
        return
    for values in (x, x.flip(1)):
        out.fill_(float("nan"))
        compiled(values, out, config=config)
        torch.testing.assert_close(out, 2 * values + 4, rtol=0, atol=0)

    captured = json.loads((compiled.output_dir / "dfx_outputs" / "deps.json").read_text())
    assert captured["runtime"] == "host_build_graph"
    tasks = [task["task_id"] for task in captured["tasks"] if any(i >= 0 for i in task["kernel_ids"])]
    assert len(tasks) == 4
    edges = {
        (edge["pred"], edge["succ"])
        for edge in captured["edges"]
        if edge["pred"] in tasks and edge["succ"] in tasks
    }
    assert edges == set(zip(tasks, tasks[1:]))
