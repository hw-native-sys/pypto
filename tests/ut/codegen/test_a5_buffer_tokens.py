# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A5 mode-0 hardware buffer tokens on the Cube and Vector pipelines."""

import pypto.language as pl
import pytest
from pypto import backend, codegen, ir, passes
from pypto.backend import BackendType, pto_backend
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.ir.pass_manager import OptimizationStrategy, PassManager


def _generate_mlir(program, target=BackendType.Ascend950):
    backend.reset_for_testing()
    backend.set_backend_type(target)
    lowered = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
    functions = [f for f in lowered.functions.values() if ir.is_incore_type(f.func_type)]
    return codegen.PTOCodegen().generate(ir.Program(functions, "Kernel", lowered.span))


def test_buffer_tokens_emit_exact_matrix_and_fix_calls(tmp_path):
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.AIC)
        def kernel(self, slot: pl.Scalar[pl.INDEX]):
            pl.system.get_buf(14, pipe=pl.PipeType.M)
            pl.system.rls_buf(14, pipe=pl.PipeType.M)
            pl.system.get_buf(slot + 14, pipe=pl.PipeType.FIX)
            pl.system.rls_buf(slot + 14, pipe=pl.PipeType.FIX)

    mlir = _generate_mlir(Prog)
    assert 'pto.get_buf "TMATMUL", 14, 0' in mlir
    assert 'pto.rls_buf "TMATMUL", 14, 0' in mlir
    assert 'pto.get_buf_dyn "TSTORE_ACC", %' in mlir
    assert 'pto.rls_buf_dyn "TSTORE_ACC", %' in mlir

    if find_ptoas_binary() is not None:
        cpp = pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))
        assert "get_buf(PIPE_M, 14, 0)" in cpp
        assert "rls_buf(PIPE_M, 14, 0)" in cpp
        assert "get_buf(PIPE_FIX," in cpp
        assert "rls_buf(PIPE_FIX," in cpp


def _token_program(core, pipe):
    return pl.parse_program(f"""
@pl.program
class Prog:
    @pl.function(type=pl.FunctionType.{core})
    def kernel(self, slot: pl.Scalar[pl.INDEX]):
        pl.system.get_buf(31, pipe=pl.PipeType.{pipe})
        pl.system.rls_buf(31, pipe=pl.PipeType.{pipe})
        pl.system.get_buf(slot, pipe=pl.PipeType.{pipe})
        pl.system.rls_buf(slot, pipe=pl.PipeType.{pipe})
""")


@pytest.mark.parametrize(
    "core, pipe, endpoint",
    [
        ("AIC", "M", "TMATMUL"),
        ("AIC", "FIX", "TSTORE_ACC"),
        ("AIC", "MTE1", "TMOV_M2L"),
        ("AIC", "MTE2", "TLOAD"),
        ("AIV", "MTE2", "TLOAD"),
        ("AIV", "V", "TVEC"),
        ("AIV", "MTE3", "TSTORE_VEC"),
    ],
)
def test_buffer_token_endpoints(core, pipe, endpoint, tmp_path):
    mlir = _generate_mlir(_token_program(core, pipe))
    for op in ("get_buf", "rls_buf"):
        assert f'pto.{op} "{endpoint}", 31, 0' in mlir
        assert f'pto.{op}_dyn "{endpoint}", %' in mlir
    if find_ptoas_binary() is not None:
        cpp = pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))
        for op in ("get_buf", "rls_buf"):
            assert f"{op}(PIPE_{pipe}, 31, 0)" in cpp
            assert cpp.count(f"{op}(PIPE_{pipe},") == 2


@pytest.mark.parametrize("op", [pl.system.get_buf, pl.system.rls_buf])
def test_buffer_tokens_reject_invalid_static_id_and_pipe(op):
    for token_id in (-1, 32):
        with pytest.raises(ValueError, match="buffer ID must be in"):
            op(token_id, pipe=pl.PipeType.M)
    for pipe in (pl.PipeType.S, pl.PipeType.ALL):
        with pytest.raises(ValueError, match="unsupported buffer token pipe"):
            op(14, pipe=pipe)


@pytest.mark.parametrize(
    "core, pipe, owner",
    [
        ("AIC", "V", "AIV"),
        ("AIC", "MTE3", "AIV"),
        ("AIV", "MTE1", "AIC"),
        ("AIV", "M", "AIC"),
        ("AIV", "FIX", "AIC"),
    ],
)
def test_buffer_tokens_reject_incompatible_core(core, pipe, owner):
    with pytest.raises(ValueError, match=f"PIPE_{pipe} requires an {owner} function"):
        _generate_mlir(_token_program(core, pipe))


def test_buffer_tokens_require_a5():
    with pytest.raises(ValueError, match="requires A5"):
        _generate_mlir(_token_program("AIV", "V"), BackendType.Ascend910)


@pytest.mark.parametrize("op", ["get_buf", "rls_buf"])
def test_buffer_tokens_reject_scheduled_pipeline(op):
    program = pl.parse_program(f"""
@pl.program
class Prog:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self):
        for i in pl.pipeline(0, 4, stage=1):
            pl.system.{op}(i, pipe=pl.PipeType.V)
""")
    with passes.PassContext([], passes.VerificationLevel.NONE):
        with pytest.raises(ValueError, match="cannot be used inside pl.pipeline"):
            passes.canonicalize_io_order()(program)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_mixed_mte2_requires_an_owner(ascend_backend):
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self):
            pl.system.get_buf(0, pipe=pl.PipeType.M)
            pl.system.rls_buf(0, pipe=pl.PipeType.M)
            pl.system.get_buf(1, pipe=pl.PipeType.V)
            pl.system.rls_buf(1, pipe=pl.PipeType.V)
            pl.system.get_buf(2, pipe=pl.PipeType.MTE2)
            pl.system.rls_buf(2, pipe=pl.PipeType.MTE2)

    with pytest.raises(ValueError, match="PIPE_MTE2 in a mixed kernel"):
        passes.expand_mixed_kernel()(Prog)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_mixed_mte2_in_vector_region_has_one_owner(ascend_backend):
    @pl.program
    class Prog:
        @pl.function
        def main(self):
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="kernel"):
                pl.system.get_buf(0, pipe=pl.PipeType.FIX)
                pl.system.rls_buf(0, pipe=pl.PipeType.FIX)
                for _ in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                    pl.system.get_buf(1, pipe=pl.PipeType.MTE2)
                    pl.system.rls_buf(1, pipe=pl.PipeType.MTE2)
                    pl.system.get_buf(2, pipe=pl.PipeType.V)
                    pl.system.rls_buf(2, pipe=pl.PipeType.V)

    after = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(Prog)
    for suffix, endpoints in [("aic", ["TSTORE_ACC"]), ("aiv", ["TLOAD", "TVEC"])]:
        function = after.get_function(f"kernel_{suffix}")
        assert function is not None
        mlir = codegen.PTOCodegen().generate(ir.Program([function], "Kernel", after.span))
        for op in ("get_buf", "rls_buf"):
            assert mlir.count(f"pto.{op} ") == len(endpoints)
            for endpoint in endpoints:
                assert f'pto.{op} "{endpoint}"' in mlir


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
