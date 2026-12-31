# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Production mixed Group VF packaging, native cache and persistent A5 execution.

The BF16 kernels exercise planned UB. The FP32 kernels update consecutive
C2V slots in place, including masked lanes and an asynchronous store.
"""

import json
import os
import re
import runpy
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pypto.language as pl
import pytest
import torch
from pypto import CacheConfig
from pypto.backend import BackendType
from pypto.ir.compiled_program import CompiledProgram
from pypto.jit._artifact_manifest import BuildKind
from pypto.runtime import ChipWorker, ExecutionMode, RunConfig
from pypto.runtime._artifact_sources import validate_generated_sources
from pypto.runtime.runtime_pin import check_runtime_pin

_ST_DIR = Path(__file__).resolve().parents[2]
if str(_ST_DIR) not in sys.path:
    sys.path.insert(0, str(_ST_DIR))

from harness import st  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
SUPPORT = ROOT / "tests/ut/backend/vpto_vf_validation/test_validation.py"
pytestmark = pytest.mark.platforms("a5", reason="Grouped VF helpers require A5")


@pl.jit
def mixed_bf16(
    a: pl.Tensor[[32, 32], pl.BF16],
    b: pl.Tensor[[32, 32], pl.BF16],
    dst: pl.Out[pl.Tensor[[32, 32], pl.BF16]],
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="mixed_reg"):
        lhs = pl.load(a, [0, 0], [32, 32])
        rhs = pl.load(b, [0, 0], [32, 32])
        product = pl.matmul(lhs, rhs)
        rounded = pl.cast(product, pl.BF16, mode="rint")
        vector = pl.tile.move(rounded, target_memory=pl.MemorySpace.Vec)
        flat = pl.reshape(vector, [1024])
        with pl.reg_scope():
            value = pl.reg.load(flat, lanes=64)
            flat = pl.reg.store(flat, value=pl.reg.add(value, value))
        dst = pl.store(pl.reshape(flat, [32, 32]), [0, 0], dst)
    return dst


@pl.jit
def mixed_bf16_dual(
    a: pl.Tensor[[32, 32], pl.BF16],
    b: pl.Tensor[[32, 32], pl.BF16],
    dst: pl.Out[pl.Tensor[[32, 32], pl.BF16]],
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="mixed_reg_dual"):
        lhs = pl.load(a, [0, 0], [32, 32])
        rhs = pl.load(b, [0, 0], [32, 32])
        product = pl.matmul(lhs, rhs)
        for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
            received = pl.aiv_shard(product)
            rounded = pl.cast(received, pl.BF16, mode="rint")
            flat = pl.reshape(rounded, [512])
            with pl.reg_scope():
                value = pl.reg.load(flat, lanes=64)
                flat = pl.reg.store(flat, value=pl.reg.add(value, value))
            # Two helpers exercise per-entry lists and ordering on both lanes.
            with pl.reg_scope():
                value = pl.reg.load(flat, offset=64, lanes=64)
                flat = pl.reg.store(flat, offset=64, value=pl.reg.mul(value, value))
            dst = pl.store(pl.reshape(flat, [16, 32]), [lane * 16, 0], dst)
    return dst


def _fifo_kernel(dual: bool):
    rows = 16 if dual else 32

    @pl.jit.inline(auto_scope=False)
    def epilogue(received: pl.Tile[[rows, 32], pl.FP32, pl.Mem.Vec]):
        flat = pl.reshape(received, [rows * 32])
        bias = pl.tile.full([64], dtype=pl.FP32, value=3.0)
        with pl.reg_scope():
            index = pl.reg.index_gen(0, lanes=64, dtype=pl.INT32)
            limit = pl.reg.broadcast(17, lanes=64, dtype=pl.INT32)
            prefix = pl.reg.compare(index, limit, pl.reg.full_mask(lanes=64), predicate="lt")
            val = pl.reg.load(flat, lanes=64)
            delta = pl.reg.load(bias, lanes=64)
            updated = pl.reg.store(flat, value=pl.reg.add(val, delta), mask=prefix)
        local = pl.tile.add(updated, updated)
        with pl.reg_scope():
            val = pl.reg.load(local, lanes=64)
            written = pl.reg.store(updated, offset=64, value=val)
        return pl.reshape(written, [rows, 32])

    @pl.jit(auto_scope=False)
    def fifo(
        a: pl.Tensor[[224, 32], pl.BF16],
        b: pl.Tensor[[32, 32], pl.BF16],
        dst: pl.Out[pl.Tensor[[224, 32], pl.FP32]],
    ):
        with pl.spmd(1, name_hint="fifo_group", optimizations=[pl.cross_core_slot(slot_num=2)]):
            for step in pl.range(7):
                lhs = pl.tile.load(a, [step * 32, 0], [32, 32], target_memory=pl.Mem.Mat)
                rhs = pl.tile.load(b, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
                product = pl.tile.matmul(lhs, rhs)
                if dual:
                    for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                        shard = pl.aiv_shard(product)
                        dst = pl.store(epilogue(shard), [step * 32 + lane * 16, 0], dst)
                else:
                    received = pl.tile.move(
                        product,
                        target_memory=pl.Mem.Vec,
                        blayout=pl.TileLayout.row_major,
                        slayout=pl.TileLayout.none_box,
                    )
                    dst = pl.store(epilogue(received), [step * 32, 0], dst)
        return dst

    return fifo


def _check_mixed_reg_codegen(directory: Path, *, dual: bool, fifo: bool) -> list[str]:
    aic_wrappers = sorted((directory / "kernels/aic").glob("*.cpp"))
    aiv_wrappers = sorted((directory / "kernels/aiv").glob("*.cpp"))
    assert len(aic_wrappers) == 1 and len(aiv_wrappers) == 1
    cube_name = aic_wrappers[0].stem
    vector_name = aiv_wrappers[0].stem
    config_text = (directory / "kernel_config.py").read_text()
    assert config_text.count("core_type") == 2
    assert config_text.count("vpto_sources") == 1
    manifests = sorted((directory / "vpto").glob("*/manifest.json"))
    assert len(manifests) == 1
    manifest_path = manifests[0]
    manifest = json.loads(manifest_path.read_text())
    assert manifest["schema_version"] == 5
    assert manifest["entry_helpers"][cube_name] == []
    helper_stems = manifest["entry_helpers"][vector_name]
    assert len(helper_stems) == (2 if dual or fifo else 1)
    helpers = [str(manifest_path.parent / f"{stem}.pto") for stem in helper_stems]
    assert all(Path(p).is_file() for p in helpers)
    if fifo:
        assert manifest["helpers"][0]["capture_base_indices"] == [0, 1]
        caller = aiv_wrappers[0].read_text()
        body = caller[caller.index("TPOP<") :]
        assert "4096, 2," in body[: body.index(">(")]
        wait = re.search(
            r"wait_flag\(PIPE_MTE3, PIPE_V, (EVENT_ID\d+)\)",
            body[body.index("TSTORE(") : body.index("TFREE<")],
        )
        assert wait, "The store must finish reading the slot before TFREE returns its credit"
    return helpers


def _build_variants(output: Path, dual: bool, fifo: bool = False):
    from pypto.runtime import device_runner  # noqa: PLC0415
    from pypto.runtime.kernel_compiler import KernelCompiler  # noqa: PLC0415

    assert os.environ.get("PYPTO_SKIP_RUNTIME_PIN_CHECK", "0") == "0"
    pin = check_runtime_pin(checkout_root=ROOT)
    assert pin.matches and pin.pinned == pin.installed, pin
    output.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=output))
    directory = run_dir / "original"
    kernel = _fifo_kernel(dual) if fifo else (mixed_bf16_dual if dual else mixed_bf16)
    compiled = kernel.compile(
        config=RunConfig(
            backend_type=BackendType.Ascend950,
            execution_mode=ExecutionMode.ONBOARD,
            cache_config=CacheConfig(enabled=False),
            save_kernels_dir=str(directory),
            dump_passes=True,
        )
    )
    helpers = _check_mixed_reg_codegen(directory, dual=dual, fifo=fifo)
    support = runpy.run_path(str(SUPPORT))
    original_compile = KernelCompiler.compile_incore
    calls = []

    def observe_compile(self, *args, **kwargs):
        core = kwargs["core_type"]
        assert bool(kwargs.get("vpto_sources")) == (core == "aiv")
        binary = original_compile(self, *args, **kwargs)
        elf = run_dir / f"{len(calls)}-{core}.elf"
        elf.write_bytes(binary)
        symbols = support["run"](run_dir, f"{len(calls)}-symbols", ["readelf", "-Ws", elf])
        relocs = support["run"](run_dir, f"{len(calls)}-relocs", ["readelf", "-r", elf])
        assert not re.search(r"\bUND[ \t]+\S", symbols), symbols
        assert "There are no relocations" in relocs
        assert ("__pypto_vf_" in symbols) == (core == "aiv")
        calls.append(core)
        return binary

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(KernelCompiler, "compile_incore", observe_compile)
        patch.setattr(device_runner, "ThreadPoolExecutor", lambda max_workers: ThreadPoolExecutor(1))
        compiled.load()
        assert sorted(calls) == ["aic", "aiv"]
        yield "cold", compiled
        warm = CompiledProgram.from_dir(directory)
        warm.load()
        assert len(calls) == 2, "Warm load must reuse both native binaries"
        yield "warm", warm
        # Deliberate cache-invalidation probe only.
        helper = Path(helpers[0])
        source = helper.read_text()
        assert source.count("pto.vmi.vadd") == 1
        helper.write_text(source.replace("pto.vmi.vadd", "pto.vmi.vsub"))
        changed = CompiledProgram.from_dir(directory)
        changed.load()
        assert calls.count("aic") == 1 and calls.count("aiv") == 2
        yield "changed", changed
        relocated = run_dir / "relocated"
        directory.rename(relocated)
        validate_generated_sources(relocated, BuildKind.SINGLE_CHIP)
        moved = CompiledProgram.from_dir(relocated)
        moved.load()
        assert len(calls) == 3, "Relocation must preserve the valid binary cache"
        yield "relocated", moved
    report = {"dual": dual, "compile_calls": calls, "runtime": pin.installed, "run_directory": str(run_dir)}
    (output / "build-result.json").write_text(json.dumps(report, indent=2) + "\n")


def _make_base_a(repeat: int = 1) -> torch.Tensor:
    index = torch.arange(1024, dtype=torch.float32).reshape(32, 32)
    return ((index.remainder(7) - 3 + repeat % 3) * 0.125).to(torch.bfloat16)


def _make_base_b(repeat: int = 1) -> torch.Tensor:
    index = torch.arange(1024, dtype=torch.float32).reshape(32, 32)
    return ((index.remainder(11) - 5 - repeat % 2) * 0.0625).to(torch.bfloat16)


def _make_mixed_bf16_case(dual: bool) -> st.Case:
    kernel = mixed_bf16_dual if dual else mixed_bf16
    label = "dual" if dual else "single"

    def golden(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
        expected = (tensors["a"].float() @ tensors["b"].float()).to(torch.bfloat16)
        chunks = expected.reshape(2 if dual else 1, -1)
        chunks[:, :64] = chunks[:, :64] * 2
        if dual:
            chunks[:, 64:128] = chunks[:, 64:128] * chunks[:, 64:128]
        return expected

    return st.case(
        kernel,
        inputs={
            "a": st.tensor((32, 32), pl.BF16, init=_make_base_a),
            "b": st.tensor((32, 32), pl.BF16, init=_make_base_b),
            "dst": st.full((32, 32), -123.0, pl.BF16),
        },
        name=f"mixed_reg_{label}",
        golden=golden,
        rtol=0.0,
        atol=0.0,
    )


def _make_fifo_case(dual: bool) -> st.Case:
    kernel = _fifo_kernel(dual)
    label = "dual" if dual else "single"

    def make_fifo_a() -> torch.Tensor:
        base_a = _make_base_a()
        return torch.cat([base_a + step for step in range(7)], dim=0)

    def golden(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
        expected = tensors["a"].float() @ tensors["b"].float()
        chunks = expected.reshape(7, 2 if dual else 1, -1)
        chunks[:, :, :17] += 3.0
        chunks[:, :, 64:128] = chunks[:, :, :64] * 2.0
        return expected

    return st.case(
        kernel,
        inputs={
            "a": st.tensor((224, 32), pl.BF16, init=make_fifo_a),
            "b": st.tensor((32, 32), pl.BF16, init=_make_base_b),
            "dst": st.full((224, 32), -123.0, pl.FP32),
        },
        name=f"fifo_vf_{label}",
        golden=golden,
        rtol=0.0,
        atol=0.0,
    )


@st.cases(_make_mixed_bf16_case(False), _make_mixed_bf16_case(True))
def test_mixed_reg_onboard(case_run: st.CaseRun) -> None:
    case_run.assert_passed()
    if case_run.work_dir is not None:
        _check_mixed_reg_codegen(case_run.work_dir, dual=case_run.case.name.endswith("_dual"), fifo=False)


@st.cases(_make_fifo_case(False), _make_fifo_case(True))
def test_fifo_vf_ring_wrap_onboard(case_run: st.CaseRun) -> None:
    case_run.assert_passed()
    if case_run.work_dir is not None:
        _check_mixed_reg_codegen(case_run.work_dir, dual=case_run.case.name.endswith("_dual"), fifo=True)


def _execute_mixed_reg_variants(output: Path, device: int, dual: bool, fifo: bool) -> None:
    config = RunConfig(
        backend_type=BackendType.Ascend950, execution_mode=ExecutionMode.ONBOARD, device_id=device
    )
    index = torch.arange(1024, dtype=torch.float32).reshape(32, 32)
    stages: list[str] = []
    checks = 0

    def check(worker: ChipWorker, stage: str, compiled: CompiledProgram) -> None:
        nonlocal checks
        stages.append(stage)
        handle = worker.register(compiled)
        for repeat in range(8):
            a = ((index.remainder(7) - 3 + repeat % 3) * 0.125).to(torch.bfloat16)
            b = ((index.remainder(11) - 5 - repeat % 2) * 0.0625).to(torch.bfloat16)
            if fifo:
                a = torch.cat([a + step for step in range(7)])
                expected = a.float() @ b.float()
                chunks = expected.reshape(7, 2 if dual else 1, -1)
                chunks[:, :, :17] += -3 if stage in ("changed", "relocated") else 3
                chunks[:, :, 64:128] = chunks[:, :, :64] * 2
            else:
                expected = (a.float() @ b.float()).to(torch.bfloat16)
                chunks = expected.reshape(2 if dual else 1, -1)
                chunks[:, :64] = 0 if stage in ("changed", "relocated") else chunks[:, :64] * 2
                if dual:
                    chunks[:, 64:128] = chunks[:, 64:128] * chunks[:, 64:128]
            actual = torch.full_like(expected, -123)
            handle(a, b, actual)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            checks += 1

    # The generator holds process-wide compiler hooks across yields. A failed
    # worker can leave it suspended in a traceback until the next test.
    with closing(_build_variants(output, dual, fifo)) as variants:
        first = next(variants)
        with ChipWorker(config=config, runtime=first[1].runtime_name) as worker:
            check(worker, *first)
            for stage, compiled in variants:
                check(worker, stage, compiled)
    assert stages == ["cold", "warm", "changed", "relocated"]
    assert checks == 32


@pytest.mark.parametrize(
    "dual,fifo",
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["mixed-single", "mixed-dual", "fifo-single", "fifo-dual"],
)
def test_mixed_reg_persistent_cache_relocation(
    dual: bool, fifo: bool, tmp_path: Path, test_config: RunConfig
) -> None:
    if test_config.codegen_only:
        pytest.skip("--codegen-only skips binary cache invalidation and relocation check")
    run_onboard = os.environ.get("PYPTO_RUN_VPTO_ONBOARD") == "1"
    run_validation = os.environ.get("PYPTO_RUN_VPTO_VF_VALIDATION") == "1"
    if not run_onboard and not run_validation:
        pytest.skip("Opt in with PYPTO_RUN_VPTO_ONBOARD=1 or PYPTO_RUN_VPTO_VF_VALIDATION=1")
    if run_onboard:
        device_id = int(os.environ.get("PYPTO_VPTO_DEVICE_ID", test_config.device_id))
        _execute_mixed_reg_variants(tmp_path, device_id, dual, fifo)
    else:
        stages = [stage for stage, _ in _build_variants(tmp_path, dual, fifo)]
        assert stages == ["cold", "warm", "changed", "relocated"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
