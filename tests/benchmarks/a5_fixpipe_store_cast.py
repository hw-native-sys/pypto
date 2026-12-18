# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compare explicit A5 Vector rounding with unscaled Acc stores. Only dispatch inside TaskQueue."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pypto.language as pl
import torch
from pypto import backend, ir, passes
from pypto.jit._artifact_manifest import BuildKind
from pypto.runtime import ChipWorker, ExecutionMode, RunConfig
from pypto.runtime._prebuilt import load_prebuilt, prepare_prebuilt

ROWS = 128
WIDTH = 32
GUARD = 16
ARMS = ("vector", "store", "fp32", "fold")


def require_host() -> None:
    if os.environ.get("TASKQUEUE_INSIDE") == "1":
        raise RuntimeError("Build fixtures and binaries and check results outside TaskQueue")


def load_probe(path: Path) -> ir.CompiledProgram:
    """Load only validated binaries. CompiledProgram.load() could compile a cache miss."""
    program = ir.CompiledProgram.from_dir(path)
    chip, runtime, config = load_prebuilt(path, program.platform, BuildKind.SINGLE_CHIP)["."]
    # Keep the program's argument binding while bypassing its lazy source build.
    artifact = program._artifact
    artifact._chip_callable, artifact._runtime_name, artifact._runtime_config = chip, runtime, config
    return program


def narrow(bits: np.ndarray, output_dtype: str) -> np.ndarray:
    """Round FP32 words to nearest with ties to even. Quiet reference NaNs."""
    if output_dtype == "fp16":
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            half = bits.view(np.float32).astype(np.float16)
        words = half.view(np.uint16)
        words[np.isnan(half)] |= 0x0200
        return words
    high = bits >> 16
    low = bits & 0xFFFF
    carry = (low > 0x8000) | ((low == 0x8000) & ((high & 1) != 0))
    # The quiet bit here is a reference convention. Compare NaN payloads between routes separately.
    nan = (bits & 0x7FFFFFFF) > 0x7F800000
    return np.where(nan, high | 0x40, high + carry).astype(np.uint16)


def fixture(output_dtype: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One distinct dot product per column. Mirror signs in the second window."""
    x = torch.ones((ROWS, 16), dtype=torch.bfloat16)
    x[:, 12:15] = torch.tensor([2.0**-23, 2.0**-8, 2.0**-7])
    x[:, 15] = torch.arange(1, ROWS + 1)
    w = torch.zeros((WIDTH, 16), dtype=torch.bfloat16)
    # Adjacent FP32 words below, on and above both tie parities.
    half_ulp = 2.0**-11 if output_dtype == "fp16" else 2.0**-8
    for column in range(6):
        w[column, :3] = torch.tensor([1, (1 + 2 * (column // 3)) * half_ulp, (column % 3 - 1) * 2.0**-23])
    # Lane 11 is all zeros. All factors in x are positive, including in the mirrored window.
    if output_dtype == "fp16":
        # Largest finite half, the overflow midpoint and its FP32 neighbours.
        w[6, :2] = torch.tensor([65280, 224])
        for column in range(7, 10):
            w[column, :3] = torch.tensor([65280, 240, (column - 8) * 2.0**-8])
        w[10, 0] = 65536
        # Halfway to the minimum subnormal, then the subnormal/normal boundary.
        for column in range(12, 15):
            w[column, :2] = torch.tensor([2.0**-25, (column - 13) * 2.0**-48])
        w[15, 0] = 2.0**-24
        w[16, :2] = torch.tensor([2.0**-14, -(2.0**-24)])
        w[17, 0] = 2.0**-14
    else:
        maximum = torch.finfo(torch.bfloat16).max
        w[6, 0] = maximum
        for column in range(7, 10):
            w[column, :3] = torch.tensor([maximum, 2.0**119, (column - 8) * 2.0**104])
        w[10, :4] = torch.tensor([maximum, 2.0**119, 255 * 2.0**111, 127 * 2.0**104])
        w[12, 12] = w[13, 13] = w[14, 14] = w[15, 0] = 2.0**-126
        w[16, :2] = torch.tensor([2.0**-126, -(2.0**-133)])
        w[17, 0] = 2.0**-133
    w[18:21, 0].view(torch.uint16).copy_(torch.tensor([0x7F80, 0x7FC5, 0x7F81], dtype=torch.uint16))
    w[21, :2] = torch.tensor([float("inf"), -float("inf")])
    w[22:, 15] = torch.arange(1, WIDTH - 21)
    weights = torch.cat((w, w.view(torch.int16).bitwise_xor(-32768).view(torch.bfloat16)))
    # The finite sums fit exactly in double. No Torch BF16 cast is used as the narrowing oracle.
    ideal = (x.double() @ weights.double().T).float().numpy().view(np.uint32)
    ideal[:, WIDTH + 11] = 0x80000000
    return x.view(torch.uint16).numpy(), weights.view(torch.uint16).numpy(), ideal


def freeze(root: Path, output_dtype: str = "bf16") -> None:
    """Save immutable inputs and nominal outputs ahead of device execution."""
    require_host()
    x, w, ideal = fixture(output_dtype)
    expected = narrow(ideal, output_dtype)
    with (root / "fixture.npz").open("xb") as stream:
        np.savez(stream, x=x, w=w, ideal=ideal, expected=expected)
    print(hashlib.sha256((root / "fixture.npz").read_bytes()).hexdigest())


def program(arm: str, output_dtype: str = "bf16") -> ir.Program:
    """Build the same producer with two adjacent windows and guarded destinations."""
    vector = arm in ("vector", "fold")
    dtype = pl.FP32 if arm == "fp32" else {"bf16": pl.BF16, "fp16": pl.FP16}[output_dtype]

    @pl.jit
    def probe(
        x: pl.Tensor[[128, 16], pl.BF16],
        w: pl.Tensor[[64, 16], pl.BF16],
        left: pl.InOut[pl.Tensor[[160, 32], dtype]],
        right: pl.InOut[pl.Tensor[[160, 32], dtype]],
    ):
        for block in pl.spmd(8, name_hint="windows", optimizations=[pl.cross_core_slot(slot_num=1)]):
            row = block * 16
            dest = row + 16
            acc = pl.matmul(x[row : row + 16, :], w, b_trans=True, out_dtype=pl.FP32)
            if vector:
                left[dest : dest + 16, :] = pl.cast(acc[:, 0:32], target_type=dtype, mode="rint")
                right[dest : dest + 16, :] = pl.cast(acc[:, 32:64], target_type=dtype, mode="rint")
            else:
                left[dest : dest + 16, :] = acc[:, 0:32]
                right[dest : dest + 16, :] = acc[:, 32:64]
        return left, right

    return probe.specialize()


def build(root: Path, arm: str, output_dtype: str = "bf16") -> None:
    require_host()
    target = backend.BackendType.Ascend950
    backend.set_backend_type(target)
    with passes.PassContext(
        [], memory_planner=passes.MemoryPlanner.PYPTO, enable_fixpipe_store_cast=arm == "fold"
    ):
        compiled = ir.compile(
            program(arm, output_dtype),
            backend_type=target,
            execution_mode=ExecutionMode.ONBOARD,
            strategy=ir.OptimizationStrategy.Default,
            dump_passes=True,
            output_dir=str(root / arm),
        )
        assert isinstance(compiled, ir.CompiledProgram)
        prepare_prebuilt(compiled.output_dir, compiled.platform, BuildKind.SINGLE_CHIP)
    assert compiled.param_names == ["x", "w", "left", "right"] and compiled.has_return


def initial(arm: str) -> np.ndarray:
    dtype = np.uint32 if arm == "fp32" else np.uint16
    buffers = np.empty((2, ROWS + 2 * GUARD, WIDTH), dtype=dtype)
    buffers[0].fill(0x5A5A)
    buffers[1].fill(0xA5A5)
    return buffers


def dispatch(root: Path, output_dtype: str = "bf16") -> None:
    if os.environ.get("TASKQUEUE_INSIDE") != "1":
        raise RuntimeError("Use task-submit --device auto --device-num 1")

    config = RunConfig(
        backend_type=backend.BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        device_id=int(os.environ["TASK_DEVICE"]),
    )
    with np.load(root / "fixture.npz") as data:
        inputs = [torch.from_numpy(data[key]).view(torch.bfloat16) for key in ("x", "w")]
    programs = {arm: load_probe(root / arm) for arm in ARMS}
    with ChipWorker(config, runtime=programs["vector"].runtime_name) as worker:
        for arm, compiled in programs.items():
            outputs = initial(arm)
            dtype = (
                torch.float32
                if arm == "fp32"
                else {"bf16": torch.bfloat16, "fp16": torch.float16}[output_dtype]
            )
            worker.run(compiled, *inputs, *(torch.from_numpy(buf).view(dtype) for buf in outputs))
            np.save(root / f"{arm}.npy", outputs)


def payload(arm: str, outputs: np.ndarray) -> np.ndarray:
    guards = np.r_[:GUARD, GUARD + ROWS : 2 * GUARD + ROWS]
    np.testing.assert_array_equal(outputs[:, guards], initial(arm)[:, guards])
    return np.concatenate(outputs[:, GUARD:-GUARD], axis=1)


def check(root: Path, output_dtype: str = "bf16") -> None:
    require_host()
    data = np.load(root / "fixture.npz")
    vector, store, acc, fold = (payload(arm, np.load(root / f"{arm}.npy")) for arm in ARMS)
    ideal = data["ideal"]
    expected = narrow(acc, output_dtype)
    nan = (acc & 0x7FFFFFFF) > 0x7F800000
    # Report producer changes independently. A lost input does not test its intended conversion.
    mismatch = (vector != store) | (vector != fold)
    report = {
        "producer_changes": int((acc != ideal).sum()),
        "route_differences": int(mismatch.sum()),
        "first_difference": np.argwhere(mismatch)[:1].tolist(),
        "first_row_hex": {
            key: [f"{int(v):x}" for v in values[0]]
            for key, values in (
                ("ideal", ideal),
                ("acc", acc),
                ("reference", expected),
                ("vector", vector),
                ("store", store),
                ("fold", fold),
            )
        },
    }
    (root / "comparison.json").write_text(json.dumps(report, indent=2))
    for start in (0, WIDTH):
        np.testing.assert_array_equal(
            acc[:, start + 22 : start + WIDTH], ideal[:, start + 22 : start + WIDTH]
        )
        np.testing.assert_array_equal(acc[:, start : start + 11], ideal[:, start : start + 11])
        if output_dtype == "fp16":
            np.testing.assert_array_equal(acc[:, start + 12 : start + 18], ideal[:, start + 12 : start + 18])
        np.testing.assert_array_equal(acc[:, start + 18], ideal[:, start + 18])
        assert nan[:, start + 19 : start + 22].all()
    # Positive zero must survive the producer. Summing negative zeros can
    # produce either zero sign, but a nonzero value is never acceptable.
    np.testing.assert_array_equal(acc[:, 11], ideal[:, 11])
    np.testing.assert_array_equal(acc[:, WIDTH + 11] & 0x7FFFFFFF, 0)
    np.testing.assert_array_equal(vector, store)
    np.testing.assert_array_equal(vector, fold)
    np.testing.assert_array_equal(vector[~nan], expected[~nan])
    quiet_nan = 0x7E00 if output_dtype == "fp16" else 0x7FC0
    assert np.all((vector[nan] & quiet_nan) == quiet_nan)
    survived = (acc == ideal) & ~nan
    np.testing.assert_array_equal(vector[survived], data["expected"][survived])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("freeze", *ARMS, "dispatch", "check"))
    parser.add_argument("--output-dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--device", help="TaskQueue may append this. Dispatch always uses TASK_DEVICE.")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.action in ARMS:
        build(args.root, args.action, args.output_dtype)
    else:
        {"freeze": freeze, "dispatch": dispatch, "check": check}[args.action](args.root, args.output_dtype)


if __name__ == "__main__":
    main()
