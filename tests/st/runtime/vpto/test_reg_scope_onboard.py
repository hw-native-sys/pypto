# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""End-to-end DSL RegScope -> production .text -> persistent A5 Worker.

Unlike the independent link control, this test never replaces generated source
or inserts vpto_sources. The JIT must generate and package every helper itself.
"""

import json
import os
import sys
from pathlib import Path

import pypto.language as pl
import pytest
from pypto import CacheConfig
from pypto.backend import BackendType
from pypto.runtime import ExecutionMode, RunConfig
from test_vpto_vf_onboard import _acceptance, _build_variants, _numerics

_ST_DIR = Path(__file__).resolve().parents[2]
if str(_ST_DIR) not in sys.path:
    sys.path.insert(0, str(_ST_DIR))

from harness import st  # noqa: E402

pytestmark = pytest.mark.platforms("a5", reason="VPTO helpers require the A5 AIV backend")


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
    # Static unrolling gives one helper fixed bounds while n remains a
    # runtime scalar. Masked stores preserve the initialized output tail.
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
    c = pl.reshape(c, [1, 1024])
    pl.store(c, [0, 0], out)
    return out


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


def _check_reg_scope_codegen(directory: Path) -> None:
    config_text = (directory / "kernel_config.py").read_text()
    assert '"core_type": "aiv"' in config_text or "'core_type': 'aiv'" in config_text
    assert "vpto_sources" in config_text, "Normal JIT lost the structured helper bundle"
    helpers = sorted((directory / "vpto").rglob("*.pto"))
    assert helpers, "Normal JIT lost the structured helper bundle"
    assert all("pto.vmi." in p.read_text() for p in helpers)
    wrappers = sorted((directory / "kernels/aiv").glob("*.cpp"))
    assert len(wrappers) == 1
    wrapper = wrappers[0].read_text()
    assert "__pypto_vf_" in wrapper
    assert "args[3]" in wrapper


def _prepare(directory: Path):
    compiled = dispatch.compile(
        config=RunConfig(
            backend_type=BackendType.Ascend950,
            execution_mode=ExecutionMode.ONBOARD,
            cache_config=CacheConfig(enabled=False),
            save_kernels_dir=str(directory),
            dump_passes=True,
        ),
    )
    _check_reg_scope_codegen(directory)
    return compiled


@pytest.mark.stages("compile")
@st.cases(st.case(dispatch, name="reg_scope_add_all_lengths"))
def test_reg_scope_onboard(case_run: st.CaseRun, vpto_worker) -> None:
    _check_reg_scope_codegen(case_run.work_dir)
    if vpto_worker is not None:
        _numerics(vpto_worker, case_run.compiled, subtract=False, stage="prepared")


def test_reg_scope_persistent_cache_relocation(tmp_path: Path, test_config: RunConfig) -> None:
    if test_config.codegen_only:
        pytest.skip("--codegen-only skips binary cache invalidation and relocation check")
    run_onboard = os.environ.get("PYPTO_RUN_VPTO_ONBOARD") == "1"
    run_validation = os.environ.get("PYPTO_RUN_VPTO_VF_VALIDATION") == "1"
    if not run_onboard and not run_validation:
        pytest.skip("Opt in with PYPTO_RUN_VPTO_ONBOARD=1 or PYPTO_RUN_VPTO_VF_VALIDATION=1")
    if run_onboard:
        device_id = int(os.environ.get("PYPTO_VPTO_DEVICE_ID", test_config.device_id))
        _acceptance(tmp_path, device_id, _prepare)
        assert json.loads((tmp_path / "result.json").read_text())["numerical_checks"] == 108
    else:
        stages = [stage for stage, _ in _build_variants(tmp_path, _prepare)]
        assert stages == ["cold", "warm", "changed", "relocated"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
