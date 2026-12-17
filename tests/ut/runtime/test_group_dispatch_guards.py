# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU-simulator regressions for ordering and attribution across single/group submits."""

import json
import shutil
import time

import pypto.language as pl
import pytest
import torch
from pypto import ir
from pypto.backend import BackendType
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.pypto_core import passes
from pypto.runtime import ExecutionMode
from pypto.runtime.distributed_runner import (
    _assemble_chip_callables,
    _load_generated_module,
    _make_dispatch_orchestration,
    _read_dispatch_program,
    _register_callables,
    _write_dispatch_name_map,
)
from pypto.runtime.tensor_arg import make_tensor_arg
from simpler.task_interface import CallConfig, TaskArgs, TensorArgType
from simpler.worker import Worker

pytestmark = pytest.mark.ptoas_compile


@pl.program
class MixedDispatches:
    @pl.function(type=pl.FunctionType.Orchestration)
    def first(self, gate: pl.Tensor[[1, 16], pl.FP32], dst: pl.Out[pl.Tensor[[1, 16], pl.FP32]]):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="first_writer"):
            value = pl.add(pl.load(gate, [0, 0], [1, 16]), 1.0)
            pl.store(value, [0, 0], dst)

    @pl.function(type=pl.FunctionType.Orchestration)
    def grouped(self, gate: pl.Tensor[[1, 16], pl.FP32], dst: pl.Out[pl.Tensor[[1, 16], pl.FP32]]):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="group_writer"):
            value = pl.add(pl.load(gate, [0, 0], [1, 16]), 2.0)
            pl.store(value, [0, 0], dst)

    @pl.function(type=pl.FunctionType.Orchestration)
    def slow(self, seed: pl.Tensor[[1, 16], pl.FP32], gate: pl.Out[pl.Tensor[[1, 16], pl.FP32]]):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="gate_writer"):
            value = pl.exp(pl.load(seed, [0, 0], [1, 16]))
            pl.store(value, [0, 0], gate)

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host(
        self,
        seed: pl.Tensor[[1, 16], pl.FP32],
        gate: pl.Tensor[[1, 16], pl.FP32],
        first: pl.InOut[pl.Tensor[[1, 1, 16], pl.FP32]],
        group: pl.InOut[pl.Tensor[[2, 1, 16], pl.FP32]],
        slow_out: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
    ):
        self.slow(seed, slow_out, worker=0)
        self.first(gate, first[0], worker=0)
        for rank in pl.range(2):
            row = pl.slice(group, [1, 1, 16], [rank, 0, 0], drop_dims=[0])
            self.grouped(gate, row, worker=rank)


@pytest.fixture(scope="module")
def compiled_mixed(tmp_path_factory):
    if not shutil.which("g++-15") or find_ptoas_binary() is None:
        pytest.skip("A5 simulator compilation requires g++-15 and PTOAS")
    return ir.compile(
        MixedDispatches,
        backend_type=BackendType.Ascend950,
        execution_mode=ExecutionMode.SIM,
        runtime=passes.runtime_kind_from_name("host_build_graph"),
        distributed_config=ir.DistributedConfig(device_ids=[0, 1]),
        output_dir=str(tmp_path_factory.mktemp("mixed-dispatch-build")),
        dump_passes=False,
    )


def _run_case(compiled, tmp_path, *, group_offset, dfx=True):
    seed = torch.zeros((1, 16), dtype=torch.float32).share_memory_()
    gate = torch.zeros((1, 16), dtype=torch.float32).share_memory_()
    storage = torch.zeros(48, dtype=torch.float32).share_memory_()
    first = storage[:16].view(1, 1, 16)
    group = storage[group_offset : group_offset + 32].view(2, 1, 16)
    args = [seed, gate, first, group, gate]
    parameters = compiled._get_metadata()[0]
    tensors = {param.name: value for param, value in zip(parameters, args, strict=True)}
    module = _load_generated_module(compiled.output_dir / "orchestration/host_orch.py")
    assert "_submit_chip_group(orch" in (compiled.output_dir / "orchestration/host_orch.py").read_text()
    chip_callables, runtime, _ = _assemble_chip_callables(compiled)
    worker = Worker(level=3, device_ids=[0, 1], num_sub_workers=1, platform="a5sim", runtime=runtime)
    release = tmp_path / "release"

    def wait_for_release(_args):
        # Hold the first CHIP dispatch until both consumers are submitted.
        # When slow completes, the queued single and group become ready together.
        deadline = time.monotonic() + 10
        while not release.exists():
            if time.monotonic() > deadline:
                raise TimeoutError(f"HOST did not submit all writers: {release}")
            time.sleep(0.001)

    try:
        sub, chip = _register_callables(worker, {"gate": wait_for_release}, chip_callables)
        worker.init()
        cfg = CallConfig()
        if dfx:
            cfg.output_prefix = str(tmp_path / "captures")
            cfg.enable_dep_gen = True
        entry = _make_dispatch_orchestration(module.host, tensors, chip, sub, cfg, 2, [])

        def orchestrate(orch, _args, _cfg):
            gate_args = TaskArgs()
            gate_args.add_tensor(make_tensor_arg(worker, seed), TensorArgType.OUTPUT_EXISTING)
            orch.submit_sub(sub["gate"], gate_args)
            try:
                entry(orch, _args, _cfg)
            finally:
                release.touch()

        worker.run(orchestrate)
        identities = {handle.digest.hex(): name for name, handle in chip.items()}
        captures = []
        name_map_cache = {}
        for sidecar in sorted((tmp_path / "captures").rglob("dispatch_identity.json")):
            actual = json.loads(sidecar.read_text())
            recorded = _read_dispatch_program(sidecar.parent)
            captures.append((actual, identities[actual["callable_digest"]], recorded))
            if recorded is not None:
                config_dir = compiled.output_dir / "next_levels" / recorded
                _write_dispatch_name_map(sidecar.parent, config_dir, name_map_cache)
        assert len(captures) == (4 if dfx else 0)
        (tmp_path / "observed.json").write_text(
            json.dumps({"writes": storage.tolist(), "captures": captures}, indent=2)
        )
        return storage, captures
    finally:
        worker.close()


def test_single_before_group_preserves_overlapping_output(compiled_mixed, tmp_path):
    storage, captures = _run_case(compiled_mixed, tmp_path, group_offset=0)
    by_chip = [name for meta, name, _ in captures if meta["chip_rank"] == 0]
    assert storage.tolist() == [3.0] * 32 + [0.0] * 16
    assert by_chip == ["slow", "first", "grouped"]


def test_partial_overlap_is_ordered_without_dfx(compiled_mixed, tmp_path):
    storage, _ = _run_case(compiled_mixed, tmp_path, group_offset=8, dfx=False)
    assert storage.tolist() == [2.0] * 8 + [3.0] * 32 + [0.0] * 8


def test_adjacent_single_group_labels_follow_actual_order(compiled_mixed, tmp_path):
    storage, captures = _run_case(compiled_mixed, tmp_path, group_offset=16)
    assert storage.tolist() == [2.0] * 16 + [3.0] * 32
    first = [(meta, name) for meta, name, _ in captures if meta["chip_rank"] == 0]
    assert [name for _, name in first] == ["slow", "grouped", "first"]
    assert all(actual == recorded for _, actual, recorded in captures)
    expected = {"slow": "gate_writer", "first": "first_writer", "grouped": "group_writer"}
    for meta, actual, _ in captures:
        capture_dir = tmp_path / "captures" / f"rank{meta['chip_rank']}" / f"d{meta['local_capture_index']}"
        labels = json.loads((capture_dir / "name_map.json").read_text())
        assert labels["callable_id_to_name"] == {"0": expected[actual]}
