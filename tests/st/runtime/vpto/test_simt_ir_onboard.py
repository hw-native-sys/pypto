# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Public SIMT scopes through JIT, production linking and persistent A5 execution."""

import json
import os
import re
import runpy
import sys
from pathlib import Path
from typing import Any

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

pytestmark = pytest.mark.platforms("a5", reason="SIMT lowering requires A5")
ROOT = Path(__file__).resolve().parents[4]
FIXTURE = ROOT / "tests/ut/backend/vpto_vf_validation"
LENGTHS = (0, 1, 31, 32, 33, 127, 128)
ROW_VALIDS = (0, 1, 31, 32, 33, 63, 64)
STRIDED_DIMS = [(n, 1, 1) for n in (1, 256, 257, 512, 513, 1024, 1025, 2048)] + [(8, 4, 8)]
STRIDED_LENGTHS = (0, 1, 255, 256, 257, 2047, 2048)

_ROW_EXAMPLE: dict[str, Any] | None = None
_STRIDED_EXAMPLE: dict[str, Any] | None = None


def _get_row_example() -> dict[str, Any]:
    global _ROW_EXAMPLE  # noqa: PLW0603
    if _ROW_EXAMPLE is None:
        _ROW_EXAMPLE = runpy.run_path(str(ROOT / "examples/a5/03_simt_row_update.py"))
    return _ROW_EXAMPLE


def _get_strided_example() -> dict[str, Any]:
    global _STRIDED_EXAMPLE  # noqa: PLW0603
    if _STRIDED_EXAMPLE is None:
        _STRIDED_EXAMPLE = runpy.run_path(str(ROOT / "examples/a5/04_simt_strided_copy.py"))
    return _STRIDED_EXAMPLE


@pl.jit.aiv
def copy_kernel(
    src: pl.Tensor[[1, 128], pl.FP32],
    dst: pl.InOut[pl.Tensor[[1, 128], pl.FP32]],
    snapshot: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
    n: pl.Scalar[pl.INT32],
):
    with pl.simt_scope(dims=(128, 1, 1)):
        x = pl.simt.thread_idx(pl.simt.Axis.X)
        if x < n:
            value = pl.simt.load(src, [0, x])
            pl.simt.store(dst, [0, x], value)
    value = pl.load(dst, [0, 0], [1, 128])
    result = pl.store(value, [0, 0], snapshot)
    return dst, result


@pl.jit
def copy_entry(
    src: pl.Tensor[[1, 192], pl.FP32],
    dst: pl.InOut[pl.Tensor[[1, 192], pl.FP32]],
    snapshot: pl.InOut[pl.Tensor[[1, 192], pl.FP32]],
    n: pl.Scalar[pl.INT32],
):
    a = pl.slice(src, [1, 128], [0, 32])
    b = pl.slice(dst, [1, 128], [0, 32])
    c = pl.slice(snapshot, [1, 128], [0, 32])
    updated, copied = copy_kernel(a, b, c, n)
    dst = pl.assemble(dst, updated, [0, 32])
    snapshot = pl.assemble(snapshot, copied, [0, 32])
    return dst, snapshot


@pl.jit.aiv
def gather_kernel(
    src: pl.Tensor[[4, 32], pl.FP32],
    indices: pl.Tensor[[4, 32], pl.INT32],
    old: pl.Tensor[[4, 32], pl.FP32],
    dst: pl.Out[pl.Tensor[[4, 32], pl.FP32]],
    snapshot: pl.Out[pl.Tensor[[4, 32], pl.FP32]],
    n: pl.Scalar[pl.INT32],
):
    loaded = pl.load(src, [0, 0], [4, 32])
    values = pl.add(loaded, 1.0)
    offsets = pl.load(indices, [0, 0], [4, 32])
    previous = pl.load(old, [0, 0], [4, 32])
    saved_value = previous
    with pl.simt_scope(dims=(32, 4, 1)):
        x = pl.simt.thread_idx(pl.simt.Axis.X)
        y = pl.simt.thread_idx(axis=pl.simt.Axis.Y)
        linear = y * 32 + x
        if linear < n:
            index = pl.simt.load(offsets, [y, x])
            value = pl.simt.load(values, [index // 32, index % 32])
            pl.simt.store(previous, [y, x], value)
    result = pl.store(previous, [0, 0], dst)
    saved = pl.store(saved_value, [0, 0], snapshot)
    return result, saved


@pl.jit
def gather_entry(
    src: pl.Tensor[[4, 32], pl.FP32],
    indices: pl.Tensor[[4, 32], pl.INT32],
    old: pl.Tensor[[4, 32], pl.FP32],
    dst: pl.Out[pl.Tensor[[4, 32], pl.FP32]],
    snapshot: pl.Out[pl.Tensor[[4, 32], pl.FP32]],
    n: pl.Scalar[pl.INT32],
):
    result, saved = gather_kernel(src, indices, old, dst, snapshot, n)
    return result, saved


def compile_scope(directory: Path, case: str) -> CompiledProgram:
    entry = copy_entry if case == "gm" else gather_entry
    return entry.compile(
        config=RunConfig(
            backend_type=BackendType.Ascend950,
            execution_mode=ExecutionMode.ONBOARD,
            cache_config=CacheConfig(enabled=False),
            save_kernels_dir=str(directory),
            dump_passes=True,
        ),
    )


def compile_row_update(directory: Path, use_simt: bool) -> CompiledProgram:
    example = _get_row_example()
    return example["row_update"].compile(
        USE_SIMT=use_simt,
        config=RunConfig(
            backend_type=BackendType.Ascend950,
            execution_mode=ExecutionMode.ONBOARD,
            cache_config=CacheConfig(enabled=False),
            save_kernels_dir=str(directory),
            dump_passes=True,
        ),
    )


def row_inputs(repeat: int):
    src = torch.arange(512, dtype=torch.float32).reshape(8, 64) * 0.25 + repeat
    scales = torch.tensor([[0.0, -2.0, 0.5, 4.0, -0.25, 1.0, 2.0, -4.0]]) + repeat * 0.25
    seed = -src - 100.0 - repeat
    return src, scales, seed, torch.zeros_like(src), torch.zeros_like(src)


def check_row_update(args, valid: int):
    src, scales, seed, dst, snapshot = args
    expected = seed.clone()
    expected[:, :valid] = ((src + 1.0) * scales.reshape(8, 1))[:, :valid]
    torch.testing.assert_close(dst, expected + 2.0, rtol=0, atol=0)
    torch.testing.assert_close(snapshot, seed, rtol=0, atol=0)


def _check_simt_ir_codegen(directory: Path, case: str) -> list[str]:
    helpers = sorted((directory / "vpto").rglob("*.pto"))
    assert len(helpers) == 1
    manifest = json.loads(helpers[0].with_name("manifest.json").read_text())
    assert manifest["helpers"][0]["kind"] == "simt"
    assert manifest["effect_scope"] == "whole-storage"
    config_text = (directory / "kernel_config.py").read_text()
    assert '"core_type": "aiv"' in config_text or "'core_type': 'aiv'" in config_text
    assert "vpto_sources" in config_text
    wrappers = sorted((directory / "kernels/aiv").glob("*.cpp"))
    assert len(wrappers) == 1 and not list((directory / "kernels/aic").glob("*.cpp"))
    native = helpers[0].read_text()
    assert "pto.simt_entry" in native and "pto.simt_launch" in native
    assert ("pto.ldg" if case == "gm" else "pto.load") in native
    launch_targets = re.findall(r"pto\.simt_launch @([\w]+)<<<", native)
    assert len(launch_targets) == 1
    caller = wrappers[0].read_text()
    # PTOAS fences adapters with nested calls. A kernel-tail
    # barrier or an event for an unrelated tile cannot cover this call.
    adapter = re.escape(manifest["helpers"][0]["adapter_symbol"])
    call = re.search(rf"\n\s+{adapter}\(v[^;\n]*\);", caller)
    assert call is not None
    before, after = caller[: call.start()], caller[call.end() :]
    barrier = "pipe_barrier(PIPE_ALL);"
    if not (before.rstrip().endswith(barrier) and after.lstrip().startswith(barrier)):
        if case == "ub":
            assert "wait_flag(PIPE_MTE2, PIPE_V," in before[before.rindex("  TLOAD(") :]
        consumer = "MTE2" if case == "gm" else "MTE3"
        transfer = "  TLOAD(" if case == "gm" else "  TSTORE("
        pair = f"PIPE_V, PIPE_{consumer}"
        assert re.search(
            rf"set_flag\({pair}, (EVENT_ID\d+)\);.*?wait_flag\({pair}, \1\);",
            after[: after.index(transfer)],
            re.DOTALL,
        )
    return launch_targets


def _variants(output: Path, case: str):
    pin = check_runtime_pin(checkout_root=ROOT)
    assert pin.matches and pin.installed == pin.pinned, pin
    directory = output / "original"
    compiled = compile_scope(directory, case)
    assert isinstance(compiled, CompiledProgram)
    launch_targets = _check_simt_ir_codegen(directory, case)
    record = runpy.run_path(str(ROOT / "examples/a5/07_vf_emitc_vpto.py"))["_record_compilation"]
    with record(output) as calls:
        compiled.load()
        assert len(calls) == 1
        validation = runpy.run_path(str(FIXTURE / "simt_validation.py"))
        validation["check_simt_launch_size"](output / "compilation-1", launch_targets[0])
        yield "cold", compiled
        warm = CompiledProgram.from_dir(directory)
        warm.load()
        assert len(calls) == 1
        yield "warm", warm
        relocated = output / "relocated"
        directory.rename(relocated)
        validate_generated_sources(relocated, BuildKind.SINGLE_CHIP)
        moved = CompiledProgram.from_dir(relocated)
        moved.load()
        assert len(calls) == 1
        yield "relocated", moved


@pytest.mark.stages("compile")
@st.cases(st.case(copy_entry, name="simt_ir_gm"), st.case(gather_entry, name="simt_ir_ub"))
def test_simt_ir_onboard(case_run: st.CaseRun, case_handle) -> None:
    case_kind = "gm" if case_run.case.name == "simt_ir_gm" else "ub"
    _check_simt_ir_codegen(case_run.work_dir, case_kind)
    if case_handle is not None:
        _numerics(case_handle, case_kind)


@pytest.mark.stages("compile")
@st.cases(
    st.case(_get_row_example()["row_update"], inputs={"USE_SIMT": True}, name="simt_row_update_simt"),
    st.case(_get_row_example()["row_update"], inputs={"USE_SIMT": False}, name="simt_row_update_simd"),
)
def test_simt_row_update_onboard(case_handle) -> None:
    if case_handle is None:
        return
    for repeat in range(3):
        for valid in ROW_VALIDS:
            args = row_inputs(repeat)
            inputs = [arg.clone() for arg in args[:3]]
            case_handle(*args, valid)
            check_row_update(args, valid)
            for actual, original in zip(args[:3], inputs, strict=True):
                torch.testing.assert_close(actual, original, rtol=0, atol=0)


@pytest.mark.stages("compile")
@st.cases(
    *[
        st.case(
            _get_strided_example()["strided_copy"],
            inputs={"X": x, "Y": y, "Z": z},
            name=f"simt_strided_{x}x{y}x{z}",
        )
        for x, y, z in STRIDED_DIMS
    ]
)
def test_simt_strided_onboard(case_run: st.CaseRun, tmp_path: Path, case_handle) -> None:
    helpers = list((case_run.work_dir / "vpto").rglob("*.pto"))
    assert len(helpers) == 1
    target = re.findall(r"pto\.simt_launch @([\w]+)<<<", helpers[0].read_text())
    assert len(target) == 1
    if case_handle is None:
        return
    cache_dir = case_run.work_dir / "cache"
    (binary,) = cache_dir.glob("incore_*.bin")
    (tmp_path / "kernel.elf").write_bytes(binary.read_bytes())
    validation = runpy.run_path(str(FIXTURE / "simt_validation.py"))
    validation["check_simt_launch_size"](tmp_path, target[0])

    example = _get_strided_example()
    dims = tuple(case_run.case.inputs[axis] for axis in ("X", "Y", "Z"))
    for repeat in range(2):
        for valid in STRIDED_LENGTHS:
            src, dst, tags = example["inputs"](repeat)
            original = src.clone()
            expected, expected_tags = example["expected_outputs"](src, dst, tags, valid, dims)
            case_handle(src, dst, tags, valid)
            torch.testing.assert_close(src, original, rtol=0, atol=0)
            torch.testing.assert_close(dst, expected, rtol=0, atol=0)
            torch.testing.assert_close(tags, expected_tags, rtol=0, atol=0)


def _numerics(handle, case: str) -> int:
    checks = 0
    for repeat in range(3):
        for n in LENGTHS:
            if case == "gm":
                src = torch.arange(192, dtype=torch.float32).reshape(1, 192) * 0.25 + repeat
                dst = torch.full_like(src, -777 - repeat)
                snapshot = torch.full_like(src, -999)
                expected = dst.clone()
                expected[:, 32 : 32 + n] = src[:, 32 : 32 + n]
                saved = snapshot.clone()
                saved[:, 32:160] = expected[:, 32:160]
                handle(src, dst, snapshot, n)
            else:
                src = torch.arange(128, dtype=torch.float32).reshape(4, 32) * 0.25 + repeat
                indices = ((torch.arange(128, dtype=torch.int32) * 37 + repeat) % 128).reshape(4, 32)
                old = torch.full_like(src, -777 - repeat)
                dst, snapshot = torch.zeros_like(src), torch.zeros_like(src)
                expected = old.clone()
                expected.view(-1)[:n] = src.view(-1)[indices.view(-1)[:n].long()] + 1
                saved = old.clone()
                handle(src, indices, old, dst, snapshot, n)
                torch.testing.assert_close(old, saved, rtol=0, atol=0)
            torch.testing.assert_close(dst, expected, rtol=0, atol=0)
            torch.testing.assert_close(snapshot, saved, rtol=0, atol=0)
            checks += 1
    return checks


@pytest.mark.parametrize("case", ["gm", "ub"])
def test_simt_ir_persistent_cache_relocation(case: str, tmp_path: Path, test_config: RunConfig) -> None:
    if test_config.codegen_only:
        pytest.skip("--codegen-only skips binary launch-size and relocation check")
    run_onboard = os.environ.get("PYPTO_RUN_VPTO_ONBOARD") == "1"
    run_validation = os.environ.get("PYPTO_RUN_VPTO_VF_VALIDATION") == "1"
    if not run_onboard and not run_validation:
        pytest.skip("Opt in with PYPTO_RUN_VPTO_ONBOARD=1 or PYPTO_RUN_VPTO_VF_VALIDATION=1")
    variants = _variants(tmp_path, case)
    if not run_onboard:
        stages = [stage for stage, _ in variants]
        assert stages == ["cold", "warm", "relocated"]
        return

    stage, compiled = next(variants)
    stages = [stage]
    config = RunConfig(
        backend_type=BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        device_id=int(os.environ.get("PYPTO_VPTO_DEVICE_ID", test_config.device_id)),
    )
    checks = 0
    with ChipWorker(config=config, runtime=compiled.runtime_name) as worker:
        checks += _numerics(worker.register(compiled), case)
        for stage, compiled in variants:
            stages.append(stage)
            checks += _numerics(worker.register(compiled), case)
    assert stages == ["cold", "warm", "relocated"]
    assert checks == 63


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
