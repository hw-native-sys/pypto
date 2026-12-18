# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Codegen and cross-leaf verification for fixed on-chip cluster buffer bindings."""

import re

import pypto.language as pl
import pytest
from pypto import Error, backend, ir
from pypto.backend import BackendType
from pypto.backend.driver import PartialCodegenError
from pypto.ir.op import system_ops, tile_ops
from pypto.pypto_core import DataType, passes


def _l1_program(consumer_base=180224, consumer_size=1024, consumer_dtype=pl.FP16):
    @pl.program
    class L1:
        @pl.function(type=pl.FunctionType.AIC)
        def prime(
            self, weight: pl.Tensor[[16, 32], pl.FP16], out: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            addr = pl.reserve_buffer(name="oa_l1_panel", size=1024, base=180224)
            dst = pl.tile.bind_cluster_buffer(addr, [16, 32], pl.FP16, target_memory=pl.Mem.Mat)
            pl.tile.gather_row(dst, weight, [0, 0], [0, 0], [16, 32])
            return out

        @pl.function(type=pl.FunctionType.AIC)
        def consume(
            self, rhs: pl.Tensor[[32, 16], consumer_dtype], out: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            addr = pl.reserve_buffer(name="oa_l1_panel", size=consumer_size, base=consumer_base)
            src = pl.tile.bind_cluster_buffer(addr, [16, 32], consumer_dtype, target_memory=pl.Mem.Mat)
            lhs = pl.move(src, target_memory=pl.Mem.Left)
            right = pl.move(
                pl.load(rhs, [0, 0], [32, 16], target_memory=pl.Mem.Mat), target_memory=pl.Mem.Right
            )
            return pl.store(pl.matmul(lhs, right), [0, 0], out)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            weight: pl.Tensor[[16, 32], pl.FP16],
            rhs: pl.Tensor[[32, 16], consumer_dtype],
            out: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            out = self.prime(weight, out)
            out = self.consume(rhs, out)
            return out

    return L1


@pl.program
class UB:
    @pl.function(type=pl.FunctionType.AIV)
    def prime(
        self, x: pl.Tensor[[16, 32], pl.FP16], out: pl.InOut[pl.Tensor[[16, 32], pl.FP16]]
    ) -> pl.Tensor[[16, 32], pl.FP16]:
        addr = pl.reserve_buffer(name="same_lane_panel", size=1024, base=4096)
        dst = pl.tile.bind_cluster_buffer(addr, [16, 32], pl.FP16, target_memory=pl.Mem.Vec)
        pl.tile.gather_row(dst, x, [0, 0], [0, 0], [16, 32])
        return out

    @pl.function(type=pl.FunctionType.AIV)
    def consume(self, out: pl.InOut[pl.Tensor[[16, 32], pl.FP16]]) -> pl.Tensor[[16, 32], pl.FP16]:
        addr = pl.reserve_buffer(name="same_lane_panel", size=1024, base=4096)
        src = pl.tile.bind_cluster_buffer(addr, [16, 32], pl.FP16, target_memory=pl.Mem.Vec)
        pl.tile.mark_remote_written(src)
        return pl.store(src, [0, 0], out)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, x: pl.Tensor[[16, 32], pl.FP16], out: pl.InOut[pl.Tensor[[16, 32], pl.FP16]]
    ) -> pl.Tensor[[16, 32], pl.FP16]:
        out = self.prime(x, out)
        out = self.consume(out)
        return out


def _compile(
    program,
    output,
    planner=passes.MemoryPlanner.PYPTO,
    backend_type=BackendType.Ascend950,
):
    backend.reset_for_testing()
    with passes.PassContext([], memory_planner=planner):
        ir.compile(program, output_dir=str(output), backend_type=backend_type, skip_ptoas=True)


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize(
    ("program", "name", "base"),
    [(_l1_program(), "oa_l1_panel", 180224), (UB, "same_lane_panel", 4096)],
)
def test_bind_cluster_buffer_emits_fixed_reserve_and_alloc_tile(tmp_path, planner, program, name, base):
    _compile(program, tmp_path, planner=planner)
    pto = "\n".join(path.read_text() for path in tmp_path.rglob("*.pto"))
    assert len(re.findall(rf'pto.reserve_buffer {{name = "{name}", size = 1024[^}}]*base = {base}', pto)) == 2
    assert pto.count("pto.alloc_tile addr =") >= 2


@pytest.mark.parametrize(
    ("base", "size", "dtype", "message"),
    [
        (180352, 1024, pl.FP16, "differs in address"),
        (180224, 1024, pl.BF16, "differs in address, extent, or layout"),
        (180224, 512, pl.FP16, "exceeds its fixed reservation"),
        (524288, 1024, pl.FP16, "exceeds local memory capacity"),
        (180225, 1024, pl.FP16, "not aligned to its local memory space"),
        (-1, 1024, pl.FP16, "explicit base"),
    ],
)
def test_invalid_cluster_buffer_contract_rejects_before_codegen(tmp_path, base, size, dtype, message):
    with pytest.raises(ValueError, match=message):
        _compile(_l1_program(base, size, dtype), tmp_path)


def test_multiple_cluster_buffer_bindings_share_one_reservation(tmp_path):
    """Two descriptors bound to one fixed reservation require a single reserve_buffer."""

    @pl.program
    class SharedReservation:
        @pl.function(type=pl.FunctionType.AIC)
        def kernel(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
            addr = pl.reserve_buffer(name="shared_panel", size=1024, base=4096)
            lhs = pl.tile.bind_cluster_buffer(addr, [16, 16], pl.FP16, target_memory=pl.Mem.Mat)
            rhs = pl.tile.bind_cluster_buffer(addr, [16, 16], pl.FP16, target_memory=pl.Mem.Mat)
            lhs_l0 = pl.move(lhs, target_memory=pl.Mem.Left)
            rhs_l0 = pl.move(rhs, target_memory=pl.Mem.Right)
            return pl.store(pl.matmul(lhs_l0, rhs_l0), [0, 0], out)

    _compile(SharedReservation, tmp_path)
    pto = next(tmp_path.rglob("kernel.pto")).read_text()
    reserves = re.findall(r"(%\w+) = pto.reserve_buffer\b", pto)
    assert len(reserves) == 1
    widened = re.findall(rf"(%\w+) = arith.extui {reserves[0]} :", pto)
    assert len(widened) == 2
    assert all(re.search(rf"pto.alloc_tile addr = {addr}\b", pto) for addr in widened)


def test_bind_cluster_buffer_rejects_ptoas_planner_and_a2a3_backend(tmp_path):
    with pytest.raises(PartialCodegenError, match="PyPTO or DSA_RP memory planner"):
        _compile(_l1_program(), tmp_path / "ptoas", planner=passes.MemoryPlanner.PTOAS)

    backend.reset_for_testing()
    with pytest.raises(Error, match="BackendCapabilitiesValid"):
        with passes.PassContext([], passes.VerificationLevel.BASIC):
            ir.compile(
                _l1_program(),
                output_dir=str(tmp_path / "a2a3"),
                backend_type=BackendType.Ascend910,
                skip_ptoas=True,
            )


def test_bind_cluster_buffer_rejects_non_local_address_and_wrong_leaf_space(tmp_path):
    @pl.program
    class NonLocalAddr:
        @pl.function(type=pl.FunctionType.AIC)
        def kernel(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
            addr = pl.const(4096, pl.INT32)
            tile = pl.tile.bind_cluster_buffer(addr, [16, 16], pl.FP16, target_memory=pl.Mem.Mat)
            lhs = pl.move(tile, target_memory=pl.Mem.Left)
            rhs = pl.move(tile, target_memory=pl.Mem.Right)
            return pl.store(pl.matmul(lhs, rhs), [0, 0], out)

    with pytest.raises(ValueError, match="fixed reserve_buffer declared in its own leaf"):
        _compile(NonLocalAddr, tmp_path / "non_local")

    @pl.program
    class WrongLeafSpace:
        @pl.function(type=pl.FunctionType.AIC)
        def kernel(self, out: pl.Out[pl.Tensor[[16, 32], pl.FP16]]) -> pl.Tensor[[16, 32], pl.FP16]:
            addr = pl.reserve_buffer(name="bad_space", size=1024, base=4096)
            tile = pl.tile.bind_cluster_buffer(addr, [16, 32], pl.FP16, target_memory=pl.Mem.Vec)
            return pl.store(tile, [0, 0], out)

    with pytest.raises(ValueError, match="Cube leaf and Vec belongs to a Vector leaf"):
        _compile(WrongLeafSpace, tmp_path / "wrong_space")


def test_empty_slice_of_cluster_buffer_compiles(tmp_path):
    @pl.program
    class EmptySlice:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(self, out: pl.InOut[pl.Tensor[[16, 32], pl.FP16]]) -> pl.Tensor[[16, 32], pl.FP16]:
            addr = pl.reserve_buffer(name="empty_slice_ub", size=1024, base=4096)
            src = pl.tile.bind_cluster_buffer(addr, [16, 32], pl.FP16, target_memory=pl.Mem.Vec)
            pl.tile.mark_remote_written(src)
            empty = pl.tile.slice(src, [16, 32], [0, 0], valid_shape=[0, 32])
            return pl.store(empty, [0, 0], out)

    _compile(EmptySlice, tmp_path)
    pto = next(tmp_path.rglob("kernel.pto")).read_text()
    assert "pto.alloc_tile addr =" in pto
    assert "pto.set_validshape" in pto


def test_scalar_alias_of_local_reservation_binds_and_deduplicates(tmp_path):
    @pl.program
    class AliasedReservation:
        @pl.function(type=pl.FunctionType.AIC)
        def kernel(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
            addr = pl.reserve_buffer(name="aliased_panel", size=1024, base=4096)
            alias = addr
            alias2 = alias
            lhs = pl.tile.bind_cluster_buffer(addr, [16, 16], pl.FP16, target_memory=pl.Mem.Mat)
            rhs = pl.tile.bind_cluster_buffer(alias2, [16, 16], pl.FP16, target_memory=pl.Mem.Mat)
            lhs_l0 = pl.move(lhs, target_memory=pl.Mem.Left)
            rhs_l0 = pl.move(rhs, target_memory=pl.Mem.Right)
            return pl.store(pl.matmul(lhs_l0, rhs_l0), [0, 0], out)

    _compile(AliasedReservation, tmp_path)
    pto = next(tmp_path.rglob("kernel.pto")).read_text()
    assert len(re.findall(r"pto\.reserve_buffer\b", pto)) == 1
    assert pto.count("pto.alloc_tile addr =") >= 2


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_bool_cluster_buffer_uses_byte_storage_width(tmp_path, planner):
    def _vec_program(dtype, size):
        @pl.program
        class VecFootprint:
            @pl.function(type=pl.FunctionType.AIV)
            def kernel(self, out: pl.InOut[pl.Tensor[[16, 32], dtype]]) -> pl.Tensor[[16, 32], dtype]:
                addr = pl.reserve_buffer(name="footprint_ub", size=size, base=4096)
                src = pl.tile.bind_cluster_buffer(addr, [16, 32], dtype, target_memory=pl.Mem.Vec)
                pl.tile.mark_remote_written(src)
                return pl.store(src, [0, 0], out)

        return VecFootprint

    with pytest.raises(ValueError, match="exceeds its fixed reservation"):
        _compile(_vec_program(pl.BOOL, 64), tmp_path / "bool_too_small", planner=planner)

    _compile(_vec_program(pl.BOOL, 512), tmp_path / "bool_exact", planner=planner)

    # Packed 4-bit dtypes retain nibble packing (16 * 32 * 4 bits = 256 bytes) at AllocateMemoryAddr.
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    with passes.PassContext([], memory_planner=planner):
        passes.allocate_memory_addr()(passes.init_mem_ref()(_vec_program(pl.INT4, 256)))
        with pytest.raises(ValueError, match="exceeds its fixed reservation"):
            passes.allocate_memory_addr()(passes.init_mem_ref()(_vec_program(pl.INT4, 128)))


def test_mixed_incore_cluster_reservation_stays_on_owning_lane(tmp_path):
    @pl.program
    class MixedMatReservation:
        @pl.function
        def kernel(
            self,
            lhs_in: pl.Tensor[[16, 32], pl.FP16],
            rhs_in: pl.Tensor[[32, 16], pl.FP16],
            vec_in: pl.Tensor[[16, 32], pl.FP16],
            out_c: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
            out_v: pl.InOut[pl.Tensor[[16, 32], pl.FP16]],
        ) -> tuple[pl.Tensor[[16, 16], pl.FP32], pl.Tensor[[16, 32], pl.FP16]]:
            with pl.at(level=pl.Level.CORE_GROUP):
                mat_addr = pl.reserve_buffer(name="mixed_l1", size=1024, base=4096)
                mat_alias = mat_addr
                mat_tile = pl.tile.bind_cluster_buffer(mat_alias, [16, 32], pl.FP16, target_memory=pl.Mem.Mat)
                pl.tile.gather_row(mat_tile, lhs_in, [0, 0], [0, 0], [16, 32])
                lhs = pl.move(mat_tile, target_memory=pl.Mem.Left)
                rhs = pl.move(
                    pl.load(rhs_in, [0, 0], [32, 16], target_memory=pl.Mem.Mat), target_memory=pl.Mem.Right
                )
                out_c = pl.store(pl.matmul(lhs, rhs), [0, 0], out_c)
                for _aiv in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                    v = pl.load(vec_in, [0, 0], [16, 32], target_memory=pl.Mem.Vec)
                    out_v = pl.store(v, [0, 0], out_v)
            return out_c, out_v

    def _split_cube_vector_pto(out_dir):
        pto = "\n".join(path.read_text() for path in sorted(out_dir.rglob("*.pto")))
        cube_match = re.search(r"func\.func @\w+_aic\(.*?^\s*return\s*$", pto, re.M | re.S)
        vec_match = re.search(r"func\.func @\w+_aiv\(.*?^\s*return\s*$", pto, re.M | re.S)
        assert cube_match is not None and vec_match is not None
        return cube_match.group(0), vec_match.group(0)

    _compile(MixedMatReservation, tmp_path / "mixed_mat")
    aic_pto, aiv_pto = _split_cube_vector_pto(tmp_path / "mixed_mat")
    assert 'name = "mixed_l1"' in aic_pto
    assert 'name = "mixed_l1"' not in aiv_pto

    @pl.program
    class MixedVecReservation:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            lhs_in: pl.Tensor[[16, 32], pl.FP16],
            rhs_in: pl.Tensor[[32, 16], pl.FP16],
            out_c: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
            out_v: pl.InOut[pl.Tensor[[16, 32], pl.FP16]],
        ) -> tuple[pl.Tensor[[16, 16], pl.FP32], pl.Tensor[[16, 32], pl.FP16]]:
            vec_addr = pl.reserve_buffer(name="mixed_ub", size=1024, base=4096)
            vec_tile = pl.tile.bind_cluster_buffer(vec_addr, [16, 32], pl.FP16, target_memory=pl.Mem.Vec)
            pl.tile.mark_remote_written(vec_tile)
            out_v = pl.store(vec_tile, [0, 0], out_v)
            lhs = pl.move(
                pl.load(lhs_in, [0, 0], [16, 32], target_memory=pl.Mem.Mat), target_memory=pl.Mem.Left
            )
            rhs = pl.move(
                pl.load(rhs_in, [0, 0], [32, 16], target_memory=pl.Mem.Mat), target_memory=pl.Mem.Right
            )
            out_c = pl.store(pl.matmul(lhs, rhs), [0, 0], out_c)
            return out_c, out_v

    _compile(MixedVecReservation, tmp_path / "mixed_vec")
    aic_pto, aiv_pto = _split_cube_vector_pto(tmp_path / "mixed_vec")
    assert 'name = "mixed_ub"' in aiv_pto
    assert 'name = "mixed_ub"' not in aic_pto


def test_bind_cluster_buffer_ir_validation():
    addr = system_ops.reserve_buffer(name="buf", size=1024, base=4096)
    dyn = ir.Var("cols", ir.ScalarType(DataType.INDEX), ir.Span.unknown())
    with pytest.raises(ValueError, match="positive static physical shape"):
        tile_ops.bind_cluster_buffer(addr, [16, dyn], DataType.FP16, ir.MemorySpace.Mat)
    with pytest.raises(ValueError, match="positive static physical shape"):
        tile_ops.bind_cluster_buffer(addr, [0, 32], DataType.FP16, ir.MemorySpace.Mat)
    with pytest.raises(ValueError, match="Mat \\(L1\\) or Vec \\(UB\\)"):
        tile_ops.bind_cluster_buffer(addr, [16, 32], DataType.FP16, ir.MemorySpace.Left)


def test_bind_cluster_buffer_python_printer_roundtrip():
    prog = _l1_program()
    printed = ir.python_print(prog)
    assert "pl.tile.bind_cluster_buffer(" in printed
    reparsed = pl.parse_program(printed)
    ir.assert_structural_equal(prog, reparsed)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
