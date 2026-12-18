# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check A5 FIXPIPE row limits and surrounding output words against an exact product."""

import argparse
import os
from pathlib import Path

import pypto.language as pl
import torch
from pypto import backend, ir, passes
from pypto.jit._artifact_manifest import BuildKind
from pypto.runtime import ChipWorker, ExecutionMode, RunConfig
from pypto.runtime._prebuilt import prepare_prebuilt

from tests.benchmarks.a5_fixpipe_store_cast import load_probe, require_host

CASES = ("bf16", "fp16", "fp32", "mx", "compact")
ROWS = (0, 1, 15, 16, 17, 33, 63, 64)
OUTPUT_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}
ARMS = ("vector", "fold")


def program(case: str, output_dtype: str = "bf16") -> ir.Program:
    out_type = {"fp16": pl.FP16, "bf16": pl.BF16}[output_dtype]
    dtype = {"fp16": pl.FP16, "fp32": pl.FP32}.get(case, pl.BF16)
    compact = case == "compact"

    @pl.jit
    def projection(
        a: pl.Tensor[[64, 128], dtype],
        b: pl.Tensor[[128, 128], dtype],
        out: pl.InOut[pl.Tensor[[96, 160], out_type]],
        rows: pl.Scalar[pl.INDEX],
    ):
        for block in pl.spmd(1, name_hint="valid_rows"):
            if compact:
                lhs = pl.slice(a, [64, 128], [block, 0], valid_shape=[rows, 128])
            else:
                lhs = a[block : block + 64, :]
            product = pl.matmul(lhs, b, out_dtype=pl.FP32)
            result = pl.cast(product, out_type, mode="rint")
            out[16:80, 16:144] = pl.set_validshape(result, rows, 128)
        return out

    @pl.jit
    def scaled_projection(
        a: pl.Tensor[[64, 128], pl.FP8E4M3FN],
        sa: pl.Tensor[[64, 4], pl.FP8E8M0, pl.MX_A_ZZ],
        b: pl.Tensor[[128, 128], pl.FP8E4M3FN],
        sb: pl.Tensor[[4, 128], pl.FP8E8M0, pl.MX_B_NN],
        out: pl.InOut[pl.Tensor[[96, 160], out_type]],
        rows: pl.Scalar[pl.INDEX],
    ):
        for block in pl.spmd(1, name_hint="valid_rows"):
            lhs = pl.load(a, [block, 0], [64, 128])
            lhs_scale = pl.load(sa, [0, 0], [64, 4])
            rhs = pl.load(b, [0, 0], [128, 128])
            rhs_scale = pl.load(sb, [0, 0], [4, 128])
            product = pl.matmul_mx(lhs, lhs_scale, rhs, rhs_scale)
            result = pl.cast(product, out_type, mode="rint")
            out = pl.store(pl.set_validshape(result, rows, 128), [16, 16], out)
        return out

    return (scaled_projection if case == "mx" else projection).specialize()


def fixture(case: str, output_dtype: str = "bf16") -> tuple[list[torch.Tensor], torch.Tensor]:
    generator = torch.Generator().manual_seed(691)
    dtype = {"fp16": torch.float16, "fp32": torch.float32, "mx": torch.float8_e4m3fn}.get(
        case, torch.bfloat16
    )
    a = (torch.randint(-15, 16, (64, 128), generator=generator) / 8).to(dtype)
    b = (torch.randint(-15, 16, (128, 128), generator=generator) / 8).to(dtype)
    # All partial sums are exact multiples of 1/64 in FP32. Equal scale
    # bytes are independent of the physical permutation of the MX layouts.
    out_type = {"fp16": torch.float16, "bf16": torch.bfloat16}[output_dtype]
    product = (a.double() @ b.double()).to(out_type)
    if case == "mx":
        sa = torch.full((64, 4), 128, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        sb = torch.full((4, 128), 126, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        return [a, sa, b, sb], product
    return [a, b], product


def check_writeback(text: str, arm: str, output_dtype: str = "bf16") -> None:
    """The row limit must apply to the buffer that actually reaches GM."""
    (store,) = (line for line in text.splitlines() if "pto.tstore ins(" in line)
    source, destination = store.split("outs(")
    element = "f16" if output_dtype == "fp16" else "bf16"
    expected = f"loc=vec, dtype={element}" if arm == "vector" else "loc=acc, dtype=f32"
    assert expected in source
    if "compact=1" in source:
        # The producer already has the right extent. No descriptor change is needed.
        assert "pto.set_validshape " not in text
        (acc,) = (line for line in text.splitlines() if "pto.alloc_tile " in line and "loc=acc" in line)
        tile = acc.split(" = ")[0].strip()
        assert "valid_row = %arg" in acc
    else:
        (limit,) = (line for line in text.splitlines() if "pto.set_validshape " in line)
        tile = limit.split("pto.set_validshape ")[1].split(",")[0]
        assert expected in limit
    assert f"ins({tile} :" in source
    assert f"x{element}>" in destination
    assert text.count("pto.tcvt ") == int(arm == "vector")


def build(root: Path, case: str, output_dtype: str = "bf16") -> None:
    require_host()
    target = backend.BackendType.Ascend950
    backend.set_backend_type(target)
    pg = program(case, output_dtype)
    for arm in ARMS:
        with passes.PassContext(
            [], memory_planner=passes.MemoryPlanner.PYPTO, enable_fixpipe_store_cast=arm == "fold"
        ):
            path = root / case / arm
            compiled = ir.compile(
                pg,
                backend_type=target,
                execution_mode=ExecutionMode.ONBOARD,
                strategy=ir.OptimizationStrategy.Default,
                dump_passes=True,
                output_dir=str(path),
            )
            assert isinstance(compiled, ir.CompiledProgram)
            prepare_prebuilt(compiled.output_dir, compiled.platform, BuildKind.SINGLE_CHIP)
        text = (path / "ptoas" / "valid_rows.pto").read_text()
        check_writeback(text, arm, output_dtype)
        print("Built", case, arm, flush=True)
    inputs, product = fixture(case, output_dtype)
    torch.save(inputs, root / case / "inputs.pt")
    torch.save(product, root / case / "product.pt")


def row_counts(case: str) -> tuple[int, ...]:
    # Only the compact case uses rows as the MAD input extent, which must be positive.
    return ROWS[1:] if case == "compact" else ROWS


def dispatch(root: Path, case: str, output_dtype: str = "bf16") -> None:
    if os.environ.get("TASKQUEUE_INSIDE") != "1":
        raise RuntimeError("Use TaskQueue for all hardware runs")
    config = RunConfig(
        backend_type=backend.BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        device_id=int(os.environ["TASK_DEVICE"]),
    )
    inputs = torch.load(root / case / "inputs.pt", weights_only=True)
    dtype = OUTPUT_DTYPES[output_dtype]
    programs = {arm: load_probe(root / case / arm) for arm in ARMS}
    with ChipWorker(config, runtime=programs["vector"].runtime_name) as worker:
        for arm, compiled in programs.items():
            for n in row_counts(case):
                out = torch.full((96, 160), -4096.0, dtype=dtype)
                worker.run(compiled, *inputs, out, n)
                torch.save(out, root / case / f"{arm}-{n}.pt")


def _load_result(path: Path, dtype: torch.dtype) -> torch.Tensor:
    result = torch.load(path, weights_only=True)
    if result.dtype != dtype:
        raise ValueError(f"{path.name} has dtype {result.dtype}, expected {dtype}")
    return result


def check(root: Path, case: str, output_dtype: str = "bf16") -> None:
    require_host()
    dtype = OUTPUT_DTYPES[output_dtype]
    product = _load_result(root / case / "product.pt", dtype)
    for arm in ARMS:
        for n in row_counts(case):
            out = _load_result(root / case / f"{arm}-{n}.pt", dtype)
            expected = torch.full((96, 160), -4096.0, dtype=dtype)
            expected[16 : 16 + n, 16:144] = product[:n]
            torch.testing.assert_close(out.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0)
            print("PASS", output_dtype, case, arm, n, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("build", "dispatch", "check"))
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--output-dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--device", type=int, help=argparse.SUPPRESS)  # Appended by TaskQueue.
    args = parser.parse_args()
    for selected in args.cases or CASES:
        if selected not in CASES:
            parser.error(f"unknown case {selected}")
        {"build": build, "dispatch": dispatch, "check": check}[args.stage](
            args.root, selected, args.output_dtype
        )
