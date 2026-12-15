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

_IR_SUBCASES = tuple((repeat, n) for repeat in range(3) for n in LENGTHS)
_NUM_IR_SUBCASES = len(_IR_SUBCASES)
_ROW_SUBCASES = tuple((repeat, valid) for repeat in range(3) for valid in ROW_VALIDS)
_NUM_ROW_SUBCASES = len(_ROW_SUBCASES)
_STRIDED_SUBCASES = tuple((repeat, valid) for repeat in range(2) for valid in STRIDED_LENGTHS)
_NUM_STRIDED_SUBCASES = len(_STRIDED_SUBCASES)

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
    pipes = ("PIPE_V, PIPE_MTE2",) if case == "gm" else ("PIPE_MTE2, PIPE_V", "PIPE_V, PIPE_MTE3")
    for pair in pipes:
        assert f"set_flag({pair}," in caller and f"wait_flag({pair}," in caller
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


@pl.jit
def copy_sweep(
    src: pl.Tensor[[_NUM_IR_SUBCASES, 192], pl.FP32],
    ns: pl.Tensor[[_NUM_IR_SUBCASES], pl.INT32],
    dst: pl.InOut[pl.Tensor[[_NUM_IR_SUBCASES, 192], pl.FP32]],
    snapshot: pl.InOut[pl.Tensor[[_NUM_IR_SUBCASES, 192], pl.FP32]],
):
    for step in pl.range(_NUM_IR_SUBCASES):
        n_val = pl.tensor.read(ns, [step])
        a = pl.slice(src, [1, 128], [step, 32])
        b = pl.slice(dst, [1, 128], [step, 32])
        c = pl.slice(snapshot, [1, 128], [step, 32])
        updated, copied = copy_kernel(a, b, c, n_val)
        dst = pl.assemble(dst, updated, [step, 32])
        snapshot = pl.assemble(snapshot, copied, [step, 32])
    return dst, snapshot


@pl.jit
def gather_sweep(
    src: pl.Tensor[[_NUM_IR_SUBCASES * 4, 32], pl.FP32],
    indices: pl.Tensor[[_NUM_IR_SUBCASES * 4, 32], pl.INT32],
    old: pl.Tensor[[_NUM_IR_SUBCASES * 4, 32], pl.FP32],
    ns: pl.Tensor[[_NUM_IR_SUBCASES], pl.INT32],
    dst: pl.InOut[pl.Tensor[[_NUM_IR_SUBCASES * 4, 32], pl.FP32]],
    snapshot: pl.InOut[pl.Tensor[[_NUM_IR_SUBCASES * 4, 32], pl.FP32]],
):
    for step in pl.range(_NUM_IR_SUBCASES):
        n_val = pl.tensor.read(ns, [step])
        s_blk = pl.slice(src, [4, 32], [step * 4, 0])
        i_blk = pl.slice(indices, [4, 32], [step * 4, 0])
        o_blk = pl.slice(old, [4, 32], [step * 4, 0])
        d_blk = pl.slice(dst, [4, 32], [step * 4, 0])
        sn_blk = pl.slice(snapshot, [4, 32], [step * 4, 0])
        d_blk, sn_blk = gather_kernel(s_blk, i_blk, o_blk, d_blk, sn_blk, n_val)
        dst = pl.assemble(dst, d_blk, [step * 4, 0])
        snapshot = pl.assemble(snapshot, sn_blk, [step * 4, 0])
    return dst, snapshot


def _make_gm_case() -> st.Case:
    def make_src() -> torch.Tensor:
        base = torch.arange(192, dtype=torch.float32) * 0.25
        return torch.stack([base + repeat for repeat, _ in _IR_SUBCASES], dim=0)

    def make_ns() -> torch.Tensor:
        return torch.tensor([n for _, n in _IR_SUBCASES], dtype=torch.int32)

    def make_dst() -> torch.Tensor:
        return torch.stack(
            [torch.full((192,), -777.0 - repeat, dtype=torch.float32) for repeat, _ in _IR_SUBCASES], dim=0
        )

    def golden(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        src = tensors["src"]
        expected = tensors["dst"].clone()
        saved = tensors["snapshot"].clone()
        for step, (_, n) in enumerate(_IR_SUBCASES):
            expected[step, 32 : 32 + n] = src[step, 32 : 32 + n]
            saved[step, 32:160] = expected[step, 32:160]
        return {"dst": expected, "snapshot": saved}

    return st.case(
        copy_sweep,
        inputs={
            "src": st.tensor((_NUM_IR_SUBCASES, 192), pl.FP32, init=make_src),
            "ns": st.tensor((_NUM_IR_SUBCASES,), pl.INT32, init=make_ns),
            "dst": st.tensor((_NUM_IR_SUBCASES, 192), pl.FP32, init=make_dst),
            "snapshot": st.full((_NUM_IR_SUBCASES, 192), -999.0, pl.FP32),
        },
        name="simt_ir_gm",
        golden=golden,
        rtol=0.0,
        atol=0.0,
    )


def _make_ub_case() -> st.Case:
    def make_src() -> torch.Tensor:
        base = torch.arange(128, dtype=torch.float32).reshape(4, 32) * 0.25
        return torch.cat([base + repeat for repeat, _ in _IR_SUBCASES], dim=0)

    def make_indices() -> torch.Tensor:
        base = torch.arange(128, dtype=torch.int32)
        return torch.cat([((base * 37 + repeat) % 128).reshape(4, 32) for repeat, _ in _IR_SUBCASES], dim=0)

    def make_old() -> torch.Tensor:
        return torch.cat(
            [torch.full((4, 32), -777.0 - repeat, dtype=torch.float32) for repeat, _ in _IR_SUBCASES], dim=0
        )

    def make_ns() -> torch.Tensor:
        return torch.tensor([n for _, n in _IR_SUBCASES], dtype=torch.int32)

    def golden(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        src = tensors["src"]
        indices = tensors["indices"]
        old = tensors["old"]
        expected = old.clone()
        saved = old.clone()
        for step, (_, n) in enumerate(_IR_SUBCASES):
            s_blk = src[step * 4 : (step + 1) * 4]
            i_blk = indices[step * 4 : (step + 1) * 4]
            e_blk = expected[step * 4 : (step + 1) * 4]
            e_blk.view(-1)[:n] = s_blk.view(-1)[i_blk.view(-1)[:n].long()] + 1.0
        return {"dst": expected, "snapshot": saved}

    return st.case(
        gather_sweep,
        inputs={
            "src": st.tensor((_NUM_IR_SUBCASES * 4, 32), pl.FP32, init=make_src),
            "indices": st.tensor((_NUM_IR_SUBCASES * 4, 32), pl.INT32, init=make_indices),
            "old": st.tensor((_NUM_IR_SUBCASES * 4, 32), pl.FP32, init=make_old),
            "ns": st.tensor((_NUM_IR_SUBCASES,), pl.INT32, init=make_ns),
            "dst": st.zeros((_NUM_IR_SUBCASES * 4, 32), pl.FP32),
            "snapshot": st.zeros((_NUM_IR_SUBCASES * 4, 32), pl.FP32),
        },
        name="simt_ir_ub",
        golden=golden,
        rtol=0.0,
        atol=0.0,
    )


def _make_row_update_case(use_simt: bool) -> st.Case:
    row_update_kernel = _get_row_example()["row_update_kernel"]

    @pl.jit
    def row_sweep(
        src: pl.Tensor[[_NUM_ROW_SUBCASES * 8, 64], pl.FP32],
        scales: pl.Tensor[[_NUM_ROW_SUBCASES, 8], pl.FP32],
        seed: pl.Tensor[[_NUM_ROW_SUBCASES * 8, 64], pl.FP32],
        valids: pl.Tensor[[_NUM_ROW_SUBCASES], pl.INT32],
        dst: pl.InOut[pl.Tensor[[_NUM_ROW_SUBCASES * 8, 64], pl.FP32]],
        snapshot: pl.InOut[pl.Tensor[[_NUM_ROW_SUBCASES * 8, 64], pl.FP32]],
        USE_SIMT: pl.constexpr,
    ):
        for step in pl.range(_NUM_ROW_SUBCASES):
            valid_val = pl.tensor.read(valids, [step])
            s_blk = pl.slice(src, [8, 64], [step * 8, 0])
            sc_row = pl.slice(scales, [1, 8], [step, 0])
            sd_blk = pl.slice(seed, [8, 64], [step * 8, 0])
            d_blk = pl.slice(dst, [8, 64], [step * 8, 0])
            sn_blk = pl.slice(snapshot, [8, 64], [step * 8, 0])
            d_blk, sn_blk = row_update_kernel(s_blk, sc_row, sd_blk, d_blk, sn_blk, valid_val, USE_SIMT)
            dst = pl.assemble(dst, d_blk, [step * 8, 0])
            snapshot = pl.assemble(snapshot, sn_blk, [step * 8, 0])
        return dst, snapshot

    def make_src() -> torch.Tensor:
        return torch.cat([row_inputs(repeat)[0] for repeat, _ in _ROW_SUBCASES], dim=0)

    def make_scales() -> torch.Tensor:
        return torch.cat([row_inputs(repeat)[1] for repeat, _ in _ROW_SUBCASES], dim=0)

    def make_seed() -> torch.Tensor:
        return torch.cat([row_inputs(repeat)[2] for repeat, _ in _ROW_SUBCASES], dim=0)

    def make_valids() -> torch.Tensor:
        return torch.tensor([valid for _, valid in _ROW_SUBCASES], dtype=torch.int32)

    def golden(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        src = tensors["src"]
        scales = tensors["scales"]
        seed = tensors["seed"]
        expected_dst = torch.empty_like(seed)
        for step, (_, valid) in enumerate(_ROW_SUBCASES):
            s_blk = src[step * 8 : (step + 1) * 8]
            sc_row = scales[step : step + 1]
            sd_blk = seed[step * 8 : (step + 1) * 8]
            exp = sd_blk.clone()
            exp[:, :valid] = ((s_blk + 1.0) * sc_row.reshape(8, 1))[:, :valid]
            expected_dst[step * 8 : (step + 1) * 8] = exp + 2.0
        return {"dst": expected_dst, "snapshot": seed.clone()}

    label = "simt" if use_simt else "simd"
    return st.case(
        row_sweep,
        inputs={
            "src": st.tensor((_NUM_ROW_SUBCASES * 8, 64), pl.FP32, init=make_src),
            "scales": st.tensor((_NUM_ROW_SUBCASES, 8), pl.FP32, init=make_scales),
            "seed": st.tensor((_NUM_ROW_SUBCASES * 8, 64), pl.FP32, init=make_seed),
            "valids": st.tensor((_NUM_ROW_SUBCASES,), pl.INT32, init=make_valids),
            "dst": st.zeros((_NUM_ROW_SUBCASES * 8, 64), pl.FP32),
            "snapshot": st.zeros((_NUM_ROW_SUBCASES * 8, 64), pl.FP32),
            "USE_SIMT": use_simt,
        },
        name=f"simt_row_update_{label}",
        golden=golden,
        rtol=0.0,
        atol=0.0,
    )


def _make_strided_case(dims: tuple[int, int, int]) -> st.Case:
    example = _get_strided_example()
    strided_copy_kernel = example["strided_copy_kernel"]
    dim_label = "x".join(str(d) for d in dims)

    @pl.jit
    def strided_sweep(
        src: pl.Tensor[[_NUM_STRIDED_SUBCASES * 10, 288], pl.FP32],
        valids: pl.Tensor[[_NUM_STRIDED_SUBCASES], pl.INT32],
        dst: pl.InOut[pl.Tensor[[_NUM_STRIDED_SUBCASES * 12, 320], pl.FP32]],
        tags: pl.InOut[pl.Tensor[[_NUM_STRIDED_SUBCASES * 10, 352], pl.INT32]],
        X: pl.constexpr,
        Y: pl.constexpr,
        Z: pl.constexpr,
    ):
        for step in pl.range(_NUM_STRIDED_SUBCASES):
            valid_val = pl.tensor.read(valids, [step])
            source = pl.slice(src, [8, 256], [step * 10 + 1, 7])
            destination = pl.slice(dst, [8, 256], [step * 12 + 2, 11])
            thread_tags = pl.slice(tags, [8, 256], [step * 10 + 1, 13])
            updated, written_tags = strided_copy_kernel(source, destination, thread_tags, valid_val, X, Y, Z)
            dst = pl.assemble(dst, updated, [step * 12 + 2, 11])
            tags = pl.assemble(tags, written_tags, [step * 10 + 1, 13])
        return dst, tags

    def make_src() -> torch.Tensor:
        return torch.cat([example["inputs"](repeat)[0] for repeat, _ in _STRIDED_SUBCASES], dim=0)

    def make_valids() -> torch.Tensor:
        return torch.tensor([valid for _, valid in _STRIDED_SUBCASES], dtype=torch.int32)

    def make_dst() -> torch.Tensor:
        return torch.cat([example["inputs"](repeat)[1] for repeat, _ in _STRIDED_SUBCASES], dim=0)

    def make_tags() -> torch.Tensor:
        return torch.cat([example["inputs"](repeat)[2] for repeat, _ in _STRIDED_SUBCASES], dim=0)

    def golden(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        src = tensors["src"]
        dst = tensors["dst"]
        tags = tensors["tags"]
        expected_dst_blocks = []
        expected_tag_blocks = []
        for step, (_, valid) in enumerate(_STRIDED_SUBCASES):
            s_blk = src[step * 10 : (step + 1) * 10]
            d_blk = dst[step * 12 : (step + 1) * 12]
            t_blk = tags[step * 10 : (step + 1) * 10]
            exp_d, exp_t = example["expected_outputs"](s_blk, d_blk, t_blk, valid, dims)
            expected_dst_blocks.append(exp_d)
            expected_tag_blocks.append(exp_t)
        return {
            "dst": torch.cat(expected_dst_blocks, dim=0),
            "tags": torch.cat(expected_tag_blocks, dim=0),
        }

    return st.case(
        strided_sweep,
        inputs={
            "src": st.tensor((_NUM_STRIDED_SUBCASES * 10, 288), pl.FP32, init=make_src),
            "valids": st.tensor((_NUM_STRIDED_SUBCASES,), pl.INT32, init=make_valids),
            "dst": st.tensor((_NUM_STRIDED_SUBCASES * 12, 320), pl.FP32, init=make_dst),
            "tags": st.tensor((_NUM_STRIDED_SUBCASES * 10, 352), pl.INT32, init=make_tags),
            "X": dims[0],
            "Y": dims[1],
            "Z": dims[2],
        },
        name=f"simt_strided_{dim_label}",
        golden=golden,
        rtol=0.0,
        atol=0.0,
    )


@st.cases(_make_gm_case(), _make_ub_case())
def test_simt_ir_onboard(case_run: st.CaseRun) -> None:
    case_run.assert_passed()
    if case_run.work_dir is not None:
        case_kind = "gm" if case_run.case.name == "simt_ir_gm" else "ub"
        _check_simt_ir_codegen(case_run.work_dir, case_kind)


@st.cases(_make_row_update_case(True), _make_row_update_case(False))
def test_simt_row_update_onboard(case_run: st.CaseRun) -> None:
    case_run.assert_passed()


@st.cases(*[_make_strided_case(dims) for dims in STRIDED_DIMS])
def test_simt_strided_onboard(case_run: st.CaseRun, tmp_path: Path) -> None:
    case_run.assert_passed()
    if case_run.work_dir is not None:
        vpto_dir = (
            (case_run.work_dir / "vpto").resolve()
            if (case_run.work_dir / "vpto").exists()
            else case_run.work_dir.resolve()
        )
        helpers = list(vpto_dir.rglob("*.pto"))
        assert len(helpers) == 1
        target = re.findall(r"pto\.simt_launch @([\w]+)<<<", helpers[0].read_text())
        assert len(target) == 1
        if not (case_run.config is not None and case_run.config.codegen_only):
            cache_dir = (case_run.work_dir / "cache").resolve()
            binaries = sorted(cache_dir.glob("incore_*.bin"))
            assert len(binaries) == 1, f"Expected compiled A5 kernel ELF under {cache_dir}, got {binaries}"
            (tmp_path / "kernel.elf").write_bytes(binaries[0].read_bytes())
            validation = runpy.run_path(str(FIXTURE / "simt_validation.py"))
            validation["check_simt_launch_size"](tmp_path, target[0])


def _numerics(worker: ChipWorker, compiled: CompiledProgram, case: str) -> int:
    handle = worker.register(compiled)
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
        checks += _numerics(worker, compiled, case)
        for stage, compiled in variants:
            stages.append(stage)
            checks += _numerics(worker, compiled, case)
    assert stages == ["cold", "warm", "relocated"]
    assert checks == 63


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
