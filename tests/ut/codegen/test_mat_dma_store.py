# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Ascend 910 L1 DMA stores through the public tile.store API."""

import pypto.language as pl
import pytest
from pypto import Error, ir
from pypto.backend import BackendType, reset_for_testing, set_backend_type
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend.pto_backend import _run_ptoas
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.pypto_core import codegen, passes


@pytest.fixture(autouse=True)
def _reset_backend():
    reset_for_testing()
    yield
    reset_for_testing()


def _program(
    shape=(4, 16),
    gm=(4, 16),
    *,
    src="FP16",
    dst="FP16",
    col=False,
    dn=False,
    valid=None,
    boxed=False,
    options="",
):
    rows, cols = shape
    tensor = f"pl.Tensor[{list(gm)}, pl.{dst}"
    if dn:
        tensor += f", pl.TensorView(stride=[1, {gm[0]}], layout=pl.TensorLayout.DN)"
    tensor += "]"
    dims = [cols, rows] if col else [rows, cols]
    step = "pl.tile.transpose_view(tile)" if col else "tile"
    take = f"pl.tile.set_validshape(source, {valid[0]}, {valid[1]})" if valid else "source"
    return pl.parse_program(f"""
@pl.program
class MatStore:
    @pl.function(type=pl.FunctionType.AIC)
    def kernel(self, out: pl.Out[{tensor}]) -> {tensor}:
        tile = pl.tile.create({dims}, pl.{src}, target_memory=pl.Mem.Mat, flat_layout={not boxed})
        source = {step}
        data = {take}
        return pl.tile.store(data, {[0] * len(gm)}, out{options})
""")


def _generate(program, target=BackendType.Ascend910):
    set_backend_type(target)
    with passes.PassContext([], enable_buffer_ir=False):
        lowered = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
        kernels = [f for f in lowered.functions.values() if ir.is_incore_type(f.func_type)]
        result = codegen.PTOCodegen().generate(ir.Program(kernels, "mat_store", lowered.span))
    return result if isinstance(result, str) else "\n".join(result.values())


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(shape=(4, 32), gm=(4, 48), valid=(3, 16), dst="INT16"),
        dict(shape=(8, 16), gm=(2, 4, 32), options=", shapes=[2, 4, 16]"),
        dict(shape=(1, 16), gm=(2, 16 * 65537)),
        dict(shape=(32, 4), gm=(48, 4), valid=(16, 3), col=True, dn=True),
        dict(shape=(1, 16), gm=(1, 16), dn=True),
        dict(shape=(16, 1), gm=(16, 1), col=True),
        dict(shape=(1, 4), gm=(1, 4), src="INT64", dst="UINT64"),
        dict(shape=(4, 1), gm=(4, 1), src="UINT64", dst="INT64", col=True, dn=True),
    ],
)
def test_mat_store_emits_910_dma(kwargs, tmp_path):
    mlir = _generate(_program(**kwargs))
    stores = [line for line in mlir.splitlines() if "pto.tstore " in line]
    assert len(stores) == 1 and "loc=mat" in stores[0], mlir
    if find_ptoas_binary() is not None:
        pto, cpp = tmp_path / "mat.pto", tmp_path / "mat.cpp"
        pto.write_text(mlir)
        _run_ptoas(str(pto), str(cpp), ["--pto-arch=a3", "--pto-level=level3"])
        assert "TSTORE(" in cpp.read_text()


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        (dict(src="INT8"), "equal-width"),
        (dict(options=", shapes=[4, 8]"), "valid DMA lines"),
        (dict(boxed=True, shape=(16, 16), gm=(16, 16)), "flat row-major or column-major"),
        (dict(dn=True), "matching ND/DN layouts"),
        (dict(shape=(16, 1), gm=(16, 8), col=True), "unit GM stride"),
        (dict(shape=(1, 4), gm=(1, 4), src="INT64", dst="UINT64", dn=True), "matching ND/DN layouts"),
        (dict(shape=(4, 16), gm=(4, 16), valid=(4, 8)), "whole 32-byte blocks"),
        (dict(gm=(4, 17)), "inter-burst gaps"),
        (dict(gm=(4, 16 * 65537)), "inter-burst gaps"),
        (dict(shape=(4096, 16), gm=(4096, 16)), "fewer than 4096 bursts"),
        (dict(options=", pre_quant=1.0"), "FIXPIPE"),
        (dict(options=", st_phase=pl.STPhase.Final"), "st_phase|phased|Final"),
    ],
)
def test_mat_store_rejects_unsupported_910_transfers(kwargs, error):
    with pytest.raises((ValueError, Error), match=error):
        _generate(_program(**kwargs))


def test_a5_has_no_plain_mat_to_gm_route():
    with pytest.raises((ValueError, Error), match="Mat-to-GM|Mat.*DDR"):
        _generate(_program(), BackendType.Ascend950)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
