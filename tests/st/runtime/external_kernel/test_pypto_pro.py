# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check A5 host_build_graph dependencies across native PyPTO and optional DSLs."""

import importlib
import importlib.util
import json
from pathlib import Path

import pypto.language as pl
import pytest
import torch
from pypto import passes
from pypto.backend import BackendType
from pypto.runtime import ExecutionMode, RunConfig

pytestmark = pytest.mark.platforms("a5", reason="PyPTO Pro device callbacks require A5 onboard execution")


def _pro_increment():
    # Older CANN wheels import an incompatible pypto.pypto_impl during
    # initialization. Probe the package directory without importing the parent.
    spec = importlib.util.find_spec("pypto_pro")
    if spec is None or not any(
        (Path(root) / "interop.py").exists() for root in spec.submodule_search_locations or ()
    ):
        pytest.skip("PyPTO Pro with interop.py is unavailable")
    pro = importlib.import_module("pypto_pro.language")

    @pro.jit(auto_mutex=False)
    def increment(x: pro.Tensor[[1, 64], pro.DT_FP32], out: pro.Tensor[[1, 64], pro.DT_FP32]):  # pyright: ignore[reportInvalidTypeForm]
        tt = pro.TileType(shape=[1, 64], dtype=pro.DT_FP32, target_memory=pro.MemorySpace.Vec)
        src = pro.make_tile(tt, addr=0)
        dst = pro.make_tile(tt, addr=256)
        with pro.section_vector():
            pro.load(src, x, [0, 0])
            pro.system.bar_all()
            pro.add(dst, src, 2.0)
            pro.system.bar_all()
            pro.store(out, dst, [0, 0])

    return increment


@pl.jit.incore
def _produce(x: pl.Tensor, out: pl.Out[pl.Tensor]):
    value = pl.load(x, [0, 0], [1, 64])
    return pl.store(pl.tile.adds(value, 1.0), [0, 0], out)


@pl.jit.incore
def _consume(x: pl.Tensor, out: pl.Out[pl.Tensor]):
    value = pl.load(x, [0, 0], [1, 64])
    return pl.store(pl.tile.muls(value, 2.0), [0, 0], out)


def _run_chain(entry, test_config, tmp_path, *, with_cannbotdsl):
    config = RunConfig(
        backend_type=BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        device_id=test_config.device_id,
        codegen_only=test_config.codegen_only,
        save_kernels=True,
        save_kernels_dir=str(tmp_path),
        enable_dep_gen=True,
    )
    x = torch.arange(64, dtype=torch.float32).reshape(1, 64)
    out = torch.empty_like(x)
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        compiled = entry.compile(x, out, config=config)
    compiled.load()
    if config.codegen_only:
        return

    for value in (x, x.flip(1)):
        out.fill_(float("nan"))
        compiled(value, out, config=config)
        torch.testing.assert_close(out, (value + (7 if with_cannbotdsl else 3)) * 2, rtol=0, atol=0)

    # HBG records tasks in submission order. Every consecutive pair consumes
    # the preceding write, including each void external call's hidden result.
    paths = list(Path(compiled.output_dir).rglob("deps.json"))
    assert paths
    for path in paths:
        graph = json.loads(path.read_text())
        assert graph["runtime"] == "host_build_graph"
        tasks = [
            task["task_id"] for task in graph["tasks"] if any(i >= 0 for i in task.get("kernel_ids", ()))
        ]
        assert len(tasks) == (4 if with_cannbotdsl else 3)
        edges = {(edge["pred"], edge["succ"]) for edge in graph["edges"]}
        assert set(zip(tasks, tasks[1:])) <= edges


def test_native_and_pro(tmp_path, test_config):
    increment = _pro_increment()

    @pl.jit
    def chain(x: pl.Tensor, out: pl.Out[pl.Tensor]):
        pl.system.set_outer_calendar_hash(0)
        tmp = pl.create_tensor([1, 64], dtype=pl.FP32)
        tmp = _produce(x, tmp)
        state = pl.create_tensor([1, 64], dtype=pl.FP32)
        increment(tmp, state)
        out = _consume(state, out)
        return out

    _run_chain(chain, test_config, tmp_path, with_cannbotdsl=False)


def test_native_pro_and_cannbotdsl(tmp_path, test_config):
    increment = _pro_increment()
    cb = pytest.importorskip("cannbotdsl")
    if not callable(getattr(cb, "export_device", None)):
        pytest.skip("CANNBotDSL with export_device is unavailable")

    @cb.kernel
    def add_four(x, out):
        for i in cb.range(x.shape[1]):
            out[0, i] = x[0, i] + 4.0

    @pl.jit
    def chain(x: pl.Tensor, out: pl.Out[pl.Tensor]):
        pl.system.set_outer_calendar_hash(0)
        tmp = pl.create_tensor([1, 64], dtype=pl.FP32)
        tmp = _produce(x, tmp)
        state = pl.create_tensor([1, 64], dtype=pl.FP32)
        increment(tmp, state)
        updated = pl.create_tensor([1, 64], dtype=pl.FP32)
        add_four(state, updated)
        out = _consume(updated, out)
        return out

    _run_chain(chain, test_config, tmp_path, with_cannbotdsl=True)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
