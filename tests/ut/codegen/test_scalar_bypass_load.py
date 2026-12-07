# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for A5 HBG L1-bypassing scalar GM read codegen and C++ adapters."""

import shutil
import subprocess

import pypto.language as pl
import pytest
from pypto import backend, codegen
from pypto.backend.pto_backend import _generate_scalar_bypass_adapter
from pypto.ir import OptimizationStrategy, PassManager
from pypto.pypto_core import passes


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
def test_scalar_bypass_load_mlir_and_cpp_adapter(ascend_backend, tmp_path):
    @pl.program
    class BypassReads:
        @pl.function(type=pl.FunctionType.AIV)
        def read_control(
            self,
            route: pl.Tensor[[8], pl.INT32],
            scales: pl.Tensor[[8], pl.BF16],
            src: pl.Tensor[[1, 8], pl.INT32],
            dst: pl.Out[pl.Tensor[[1, 8], pl.INT32]],
        ):
            r = pl.read(route, [0])
            if r > 0:
                _s = pl.read(scales, [0])
                t = pl.load(src, [0, 0], [1, 8])
                pl.store(t, [0, 0], dst)

    pm = PassManager.get_strategy(OptimizationStrategy.Default)
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        optimized = pm.run_passes(BypassReads)

    mlir = codegen.PTOCodegen().generate(optimized, emit_tile_addr=False, emit_source_loc=False)
    assert "pto.cmo.cacheinvalid all" not in mlir
    assert "pto.load " not in mlir
    assert "func.call @pypto_gm_ld_dev_i32(" in mlir
    assert "func.call @pypto_gm_ld_dev_bf16(" in mlir
    assert "func.func private @pypto_gm_ld_dev_i32(!pto.ptr<i32>, index) -> i32" in mlir
    assert "func.func private @pypto_gm_ld_dev_bf16(!pto.ptr<bf16>, index) -> bf16" in mlir

    adapter = _generate_scalar_bypass_adapter(*optimized.functions.values())
    assert "pypto_gm_ld_dev_i32" in adapter
    assert "pypto_gm_ld_dev_bf16" in adapter
    assert "ld_dev(ptr + off, 0)" in adapter
    assert "ld_dev(reinterpret_cast<__gm__ uint16_t*>(ptr + off), 0)" in adapter

    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is not None:
        stub = tmp_path / "adapter_check.cpp"
        stub.write_text(
            "#include <cstdint>\n"
            "#define __CPU_SIM 1\n"
            "#define __aicore__\n"
            "#define __gm__\n"
            "struct bfloat16_t { uint16_t bits; };\n"
            + adapter
            + 'extern "C" __aicore__ int32_t pypto_gm_ld_dev_i32(__gm__ int32_t*, int64_t);\n'
            + 'extern "C" __aicore__ bfloat16_t pypto_gm_ld_dev_bf16(__gm__ bfloat16_t*, int64_t);\n'
            + "int main() { int32_t a[2] = {7, 9}; bfloat16_t b[2] = {{1}, {2}}; "
            + "return (pypto_gm_ld_dev_i32(a, 1) == 9 && pypto_gm_ld_dev_bf16(b, 0).bits == 1) ? 0 : 1; }\n"
        )
        exe = tmp_path / "adapter_check"
        subprocess.run([cxx, "-std=c++17", "-Wall", "-Wextra", str(stub), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend910], indirect=True)
def test_scalar_bypass_load_falls_back_on_ascend910(ascend_backend):
    @pl.program
    class ExplicitBypassOnA3:
        @pl.function(type=pl.FunctionType.AIV)
        def read_control(
            self,
            route: pl.Tensor[[8], pl.INT32],
            src: pl.Tensor[[1, 8], pl.INT32],
            dst: pl.Out[pl.Tensor[[1, 8], pl.INT32]],
        ):
            r = pl.read(route, [0], bypass_l1=True)
            if r > 0:
                t = pl.load(src, [0, 0], [1, 8])
                pl.store(t, [0, 0], dst)

    pm = PassManager.get_strategy(OptimizationStrategy.Default)
    optimized = pm.run_passes(ExplicitBypassOnA3)
    mlir = codegen.PTOCodegen().generate(optimized, emit_tile_addr=False, emit_source_loc=False)
    assert "pypto_gm_ld_dev_" not in mlir
    assert "pto.load " in mlir


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
