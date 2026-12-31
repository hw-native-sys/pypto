# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Execute a generated HOST orchestration with a caller-owned Simpler Worker.

Run with `python examples/runtime/export_host_orchestration.py` on the A3 simulator.
Use Direct MPI when available and pass shared CPU tensors through TaskArgs.
"""

import pypto.language as pl
import torch
from pypto.backend import BackendType
from pypto.ir import DistributedCompiledProgram, DistributedConfig
from pypto.runtime import ExecutionMode, RunConfig
from pypto.runtime.distributed_runner import local_l2_transport
from simpler import Worker, WorkerSpec

SHAPE = (128, 128)


@pl.jit.incore
def add_tile(x: pl.Tensor, y: pl.Tensor, out: pl.Out[pl.Tensor]):
    a = pl.load(x, [0, 0], [128, 128])
    b = pl.load(y, [0, 0], [128, 128])
    return pl.store(pl.add(a, b), [0, 0], out)


@pl.jit
def add_on_chip(x: pl.Tensor, y: pl.Tensor, out: pl.Out[pl.Tensor]):
    return add_tile(x, y, out)


@pl.jit.host
def add_twice(x: pl.Tensor, y: pl.Tensor, out: pl.Out[pl.Tensor]):
    intermediate = pl.create_tensor([128, 128], dtype=pl.FP32)
    intermediate = add_on_chip(x, y, intermediate, worker=0)
    return add_on_chip(intermediate, y, out, worker=0)


def main() -> None:
    """Compile, register the exported dependencies, and run the HOST entry."""
    device_ids = [0]
    world_size = len(device_ids)
    x = torch.full(SHAPE, 2.0, dtype=torch.float32).share_memory_()
    y = torch.full(SHAPE, 3.0, dtype=torch.float32).share_memory_()
    out = torch.zeros_like(x).share_memory_()
    compiled = add_twice.compile(
        x,
        y,
        out,
        config=RunConfig(
            backend_type=BackendType.Ascend910,
            execution_mode=ExecutionMode.SIM,
            distributed_config=DistributedConfig(device_ids=device_ids),
        ),
    )
    assert isinstance(compiled, DistributedCompiledProgram)
    exported = compiled.get_simpler_callable()
    sub_workers = exported.bind_sub_workers()

    children = [WorkerSpec(2, device_id=device_id) for device_id in device_ids]
    children.extend(WorkerSpec(kind="sub") for _ in sub_workers)
    worker = Worker(
        WorkerSpec(3, children=children),
        platform="a2a3sim",
        runtime=exported.runtime_name,
        transport=local_l2_transport() or "auto",
    )
    try:
        chips = {name: worker.register(chip) for name, chip in exported.chip_callables.items()}
        subs = {name: worker.register(fn, kind="sub") for name, fn in sub_workers.items()}
        worker.init()
        args = exported.pack_args(worker, x, y, out)
        entry = exported.bind(callables=chips, sub_ids=subs, keepalive=[], world_size=world_size)
        worker.run(worker.register(entry, kind="orch"), args)
    finally:
        worker.close()

    torch.testing.assert_close(out, x + y + y)
    print("Exported HOST orchestration: PASS")


if __name__ == "__main__":
    main()
