# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Production Tile adapters: persistent A5 execution and inter-helper dependencies."""

import json
import os
import runpy
import shlex
import sys
from pathlib import Path

import pypto.language as pl
import pytest
import torch
from pypto import CacheConfig
from pypto.backend import BackendType
from pypto.runtime import ExecutionMode, RunConfig
from pypto.runtime._device_image import device_object_exports
from test_vpto_vf_onboard import FIXTURE, ROOT

_ST_DIR = Path(__file__).resolve().parents[2]
if str(_ST_DIR) not in sys.path:
    sys.path.insert(0, str(_ST_DIR))

from harness import st  # noqa: E402

pytestmark = pytest.mark.platforms("a5", reason="VPTO helpers require the A5 AIV backend")

LENGTHS = (0, 1, 63, 64, 65, 127, 128, 1023, 1024)
_MULTI_SUBCASES = tuple((repeat, n) for repeat in range(3) for n in LENGTHS)
_NUM_MULTI_SUBCASES = len(_MULTI_SUBCASES)
# Workers run from evidence directories; examples is not an installed package.
_record_compilation = runpy.run_path(str(ROOT / "examples/a5/07_vf_emitc_vpto.py"))["_record_compilation"]


def _environment() -> tuple[int, int, Path]:
    if os.environ.get("PYPTO_RUN_VPTO_ONBOARD") != "1":
        pytest.skip("Opt in with PYPTO_RUN_VPTO_ONBOARD=1 on a reserved device")
    device = int(os.environ["PYPTO_VPTO_DEVICE_ID"])
    timeout = int(os.environ.get("PYPTO_VPTO_TIMEOUT", "600"))
    assert device >= 0 and timeout > 0
    assert os.environ.get("PYPTO_SKIP_RUNTIME_PIN_CHECK", "0") == "0"
    for key in ("LD_LIBRARY_PATH", "LD_PRELOAD"):
        assert not any(
            word in os.environ.get(key, "").lower() for word in ("simulator", "camodel", "msopprof")
        )
    output = Path(os.environ.get("PYPTO_VPTO_RUNTIME_OUTPUT", ROOT / "build/vf-tile-sync/onboard"))
    output.mkdir(parents=True, exist_ok=True)
    return device, timeout, output.resolve()


@pl.jit.incore
def body(
    lhs: pl.Tensor[[1, 1024], pl.FP32],
    rhs: pl.Tensor[[1, 1024], pl.FP32],
    out: pl.InOut[pl.Tensor[[1, 1024], pl.FP32]],
    n: pl.Scalar[pl.INT32],
) -> pl.Tensor[[1, 1024], pl.FP32]:
    a = pl.load(lhs, [0, 0], [1, 1024], target_memory=pl.MemorySpace.Vec)
    b = pl.load(rhs, [0, 0], [1, 1024], target_memory=pl.MemorySpace.Vec)
    c = pl.load(out, [0, 0], [1, 1024], target_memory=pl.MemorySpace.Vec)
    a = pl.reshape(a, [1024])
    b = pl.reshape(b, [1024])
    c = pl.reshape(c, [1024])
    with pl.reg_scope():
        for chunk in pl.unroll(16):
            x = pl.reg.load(a, offset=chunk * 64, lanes=64)
            y = pl.reg.load(b, offset=chunk * 64, lanes=64)
            base = pl.cast(chunk * 64, pl.INT32)
            index = pl.reg.index_gen(base, lanes=64, dtype=pl.INT32)
            limit = pl.reg.broadcast(n, lanes=64, dtype=pl.INT32)
            seed = pl.reg.full_mask(lanes=64)
            mask = pl.reg.compare(index, limit, seed, predicate="lt")
            value = pl.reg.add(x, y)
            c = pl.reg.store(c, offset=chunk * 64, value=value, mask=mask)
    # Exercise VF -> ordinary Tile operation -> VF on the first helper's
    # store-version alias. The second scope writes the same output storage.
    doubled = pl.add(c, c)
    with pl.reg_scope():
        for chunk2 in pl.unroll(16):
            x2 = pl.reg.load(doubled, offset=chunk2 * 64, lanes=64)
            y2 = pl.reg.load(b, offset=chunk2 * 64, lanes=64)
            base2 = pl.cast(chunk2 * 64, pl.INT32)
            index2 = pl.reg.index_gen(base2, lanes=64, dtype=pl.INT32)
            limit2 = pl.reg.broadcast(n, lanes=64, dtype=pl.INT32)
            seed2 = pl.reg.full_mask(lanes=64)
            mask2 = pl.reg.compare(index2, limit2, seed2, predicate="lt")
            value2 = pl.reg.sub(x2, y2)
            c = pl.reg.store(c, offset=chunk2 * 64, value=value2, mask=mask2)
    c = pl.reshape(c, [1, 1024])
    pl.store(c, [0, 0], out)
    return out


def _prepare_multiple(directory: Path):
    @pl.jit
    def dispatch(
        lhs: pl.Tensor[[1, 1088], pl.FP32],
        rhs: pl.Tensor[[1, 1088], pl.FP32],
        out: pl.InOut[pl.Tensor[[1, 1088], pl.FP32]],
        n: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[1, 1088], pl.FP32]:
        a = pl.slice(lhs, [1, 1024], [0, 32])
        b = pl.slice(rhs, [1, 1024], [0, 32])
        c = pl.slice(out, [1, 1024], [0, 32])
        result = body(a, b, c, n)
        out = pl.assemble(out, result, [0, 32])
        return out

    return dispatch.compile(
        config=RunConfig(
            backend_type=BackendType.Ascend950,
            execution_mode=ExecutionMode.ONBOARD,
            cache_config=CacheConfig(enabled=False),
            save_kernels_dir=str(directory),
            dump_passes=True,
        )
    )


@pl.jit
def multi_helper_sweep(
    lhs: pl.Tensor[[_NUM_MULTI_SUBCASES, 1088], pl.FP32],
    rhs: pl.Tensor[[_NUM_MULTI_SUBCASES, 1088], pl.FP32],
    ns: pl.Tensor[[_NUM_MULTI_SUBCASES], pl.INT32],
    out: pl.InOut[pl.Tensor[[_NUM_MULTI_SUBCASES, 1088], pl.FP32]],
) -> pl.Tensor[[_NUM_MULTI_SUBCASES, 1088], pl.FP32]:
    for step in pl.range(_NUM_MULTI_SUBCASES):
        n_val = pl.tensor.read(ns, [step])
        a = pl.slice(lhs, [1, 1024], [step, 32])
        b = pl.slice(rhs, [1, 1024], [step, 32])
        c = pl.slice(out, [1, 1024], [step, 32])
        result = body(a, b, c, n_val)
        out = pl.assemble(out, result, [step, 32])
    return out


def _make_multi_lhs() -> torch.Tensor:
    indices = torch.arange(1088, dtype=torch.float32)
    return torch.stack([indices.remainder(31) * 0.25 - 4.0 + repeat for repeat, _ in _MULTI_SUBCASES], dim=0)


def _make_multi_rhs() -> torch.Tensor:
    indices = torch.arange(1088, dtype=torch.float32)
    return torch.stack(
        [indices.remainder(17) * 0.5 + 2.0 - 2.0 * repeat for repeat, _ in _MULTI_SUBCASES], dim=0
    )


def _make_multi_ns() -> torch.Tensor:
    return torch.tensor([n for _, n in _MULTI_SUBCASES], dtype=torch.int32)


def _multi_helper_golden(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    lhs = tensors["lhs"]
    rhs = tensors["rhs"]
    expected = tensors["out"].clone()
    for step, (_, n) in enumerate(_MULTI_SUBCASES):
        expected[step, 32 : 32 + n] = (2.0 * lhs[step] + rhs[step])[32 : 32 + n]
    return expected


def _check_multiple_helpers_codegen(directory: Path) -> None:
    helpers = sorted((directory / "vpto/body").glob("*.pto"))
    assert len(helpers) == 2
    assert "vpto_sources" in (directory / "kernel_config.py").read_text()
    manifest = json.loads((directory / "vpto/body/manifest.json").read_text())
    assert len(manifest["helpers"]) == 2
    assert all(h["parameter_effects"] == ["read", "read", "readwrite", "none"] for h in manifest["helpers"])
    caller = (directory / "ptoas/body.pto").read_text()
    assert "pto.barrier" not in caller
    first, second = manifest["helpers"]
    assert caller.index(f"func.call @{first['adapter_symbol']}") < caller.index("pto.tadd")
    assert caller.index("pto.tadd") < caller.index(f"func.call @{second['adapter_symbol']}")


@st.cases(
    st.case(
        multi_helper_sweep,
        inputs={
            "lhs": st.tensor((_NUM_MULTI_SUBCASES, 1088), pl.FP32, init=_make_multi_lhs),
            "rhs": st.tensor((_NUM_MULTI_SUBCASES, 1088), pl.FP32, init=_make_multi_rhs),
            "ns": st.tensor((_NUM_MULTI_SUBCASES,), pl.INT32, init=_make_multi_ns),
            "out": st.full((_NUM_MULTI_SUBCASES, 1088), -777.0, pl.FP32),
        },
        name="multiple_helpers_and_tile_operation",
        golden=_multi_helper_golden,
        rtol=0.0,
        atol=0.0,
    ),
)
def test_multiple_helpers_and_tile_operation_onboard(case_run: st.CaseRun) -> None:
    case_run.assert_passed()
    if case_run.work_dir is not None:
        _check_multiple_helpers_codegen(case_run.work_dir)


# Cold, warm, mutated and relocated runs each check three inputs at 9 add or 16 overlap lengths.
@pytest.mark.parametrize(
    "example_name,checks", [("07_vf_emitc_vpto.py", 108), ("08_vf_adapter_ub_overlap.py", 192)]
)
def test_tile_adapter_persistent_onboard(
    example_name: str, checks: int, request: pytest.FixtureRequest
) -> None:
    if request.config.getoption("--codegen-only", default=False):
        pytest.skip("--codegen-only skips standalone example execution")
    device, timeout, output = _environment()
    example = ROOT / "examples/a5" / example_name
    runpy.run_path(str(FIXTURE / "test_validation.py"))["run"](
        output,
        "production-example",
        [sys.executable, example, "--device", device, "--output", output / "example", "--timeout", timeout],
        timeout=timeout + 30,
    )
    result = json.loads((output / "example/result.json").read_text())
    assert result["numerical_checks"] == checks
    assert result["production_tile_adapter"]
    assert result["compile_calls"] == 2
    # Verify which compiler path produced the cold and helper-mutated images.
    for index in (1, 2):
        compilation = output / f"example/compilation-{index}"
        command = shlex.split((compilation / "vpto_0.native.o.command.txt").read_text())
        assert "--emit-vpto-device-object" in command
        assert not (compilation / "vpto_0.ll.command.txt").exists()
        assert device_object_exports((compilation / "vpto_0.native.o").read_bytes())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
