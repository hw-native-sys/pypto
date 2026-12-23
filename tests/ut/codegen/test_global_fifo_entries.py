# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exercise GM entry descriptors through the same pass pipeline and PTOAS used by kernels."""

import re

import pypto.language as pl
import pytest
from pypto import backend, codegen, ir, passes
from pypto.backend import BackendType, pto_backend
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.ir.pass_manager import OptimizationStrategy, PassManager


def _generate(program, arch):
    backend.reset_for_testing()
    backend.set_backend_type(arch)
    lowered = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
    kernels = [f for f in lowered.functions.values() if ir.is_incore_type(f.func_type)]
    return codegen.PTOCodegen().generate(ir.Program(kernels, "Transfer", lowered.span))


def _check_gm_entry_roundtrip(program, producer, consumer):
    # Push, pop and free share IR ops with tile transfers. The printer must
    # recover the GM spellings for the descriptor operands to round-trip.
    printed = program.as_python()
    assert f"pl.system.talloc_gm_entry_to_{consumer}(" in printed
    assert f"pl.system.tpush_gm_entry_to_{consumer}(" in printed
    assert f"pl.system.tpop_gm_entry_from_{producer}(" in printed
    assert f"pl.system.tfree_gm_entry_to_{producer}(" in printed
    ir.assert_structural_equal(program, pl.parse_program(printed))


def _v2c_program():
    @pl.program
    class Transfer:
        @pl.function(type=pl.FunctionType.AIV)
        def producer(self, slots: pl.Tensor[[64, 512], pl.BF16], source: pl.Tensor[[128, 512], pl.BF16]):
            pl.aiv_initialize_pipe(gm_slot_tensor=slots, dir_mask=2, slot_size=32768, slot_num=2, id=2)
            lane = pl.tile.get_subblock_idx()
            for chunk in pl.range(4):
                entry = pl.talloc_gm_entry_to_aic(shape=[16, 512], dtype=pl.BF16, split=1, id=2)
                data = pl.tile.load(source, [chunk * 32 + lane * 16, 0], [16, 512], target_memory=pl.Mem.Vec)
                written = pl.tile.store(data, [0, 0], entry)
                pl.tpush_gm_entry_to_aic(written, split=1, id=2)

        @pl.function(type=pl.FunctionType.AIC)
        def consumer(
            self,
            slots: pl.Tensor[[64, 512], pl.BF16],
            rhs: pl.Tensor[[512, 16], pl.BF16],
            out: pl.Out[pl.Tensor[[128, 16], pl.FP32]],
        ):
            pl.aic_initialize_pipe(gm_slot_tensor=slots, dir_mask=2, slot_size=32768, slot_num=2, id=2)
            assembled = pl.tile.create([128, 512], pl.BF16, target_memory=pl.Mem.Mat)
            for chunk in pl.range(4):
                entry = pl.tpop_gm_entry_from_aiv(shape=[32, 512], dtype=pl.BF16, split=1, id=2)
                assembled = pl.tile.gather_row(assembled, entry, [chunk * 32, 0], [0, 0], [32, 512])
                pl.tfree_gm_entry_to_aiv(entry)
            factor = pl.tile.load(rhs, [0, 0], [512, 16], target_memory=pl.Mem.Mat)
            right = pl.tile.move(factor, target_memory=pl.Mem.Right)
            for band in pl.range(4):
                left = pl.tile.extract(assembled, band * 32, 0, [32, 512], target_memory=pl.Mem.Left)
                product = pl.tile.matmul(left, right)
                pl.tile.store(product, [band * 32, 0], out)

    return Transfer


@pytest.mark.parametrize("arch", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.ptoas_compile
def test_v2c_to_resident_l1(arch, tmp_path):
    program = _v2c_program()
    _check_gm_entry_roundtrip(program, producer="aiv", consumer="aic")
    mlir = _generate(program, arch)
    assert mlir.count("gm_slot_tensor =") == 2
    assert not any(
        op in mlir
        for op in (
            "gm_slot_buffer =",
            "consumer_buf =",
            "pto.reserve_buffer",
            "pto.import_reserved_buffer",
            "__gm_pipe_buffer",
        )
    )
    assert re.search(r"pto.talloc_to_aic .* -> !pto.tensor_view<16x512xbf16>", mlir)
    assert re.search(r"pto.tpop_from_aiv .* -> !pto.tensor_view<32x512xbf16>", mlir)
    # The AIV already addresses its own 16 rows via get_subblock_idx().
    assert re.search(
        r"pto.tload ins\([^\n]*!pto.partition_tensor_view<16x512xbf16>\) outs\([^\n]*rows=16", mlir
    )
    assert re.search(r"pto.tfree_from_aiv\(%.*\) \{id = 2, split = 1\}", mlir)
    assert "pto.subview" in mlir and "pto.tload" in mlir
    assert not re.search(r"pto.tmov[^\n]*loc=mat[^\n]*outs\([^\n]*loc=mat", mlir)
    if find_ptoas_binary() is not None:
        cpp = pto_backend._compile_pto_module(mlir, "transfer", str(tmp_path))
        for op in ("TALLOC<", "TPUSH<", "TPOP<", "TFREE<", "TSTORE(", "TLOAD("):
            assert op in cpp


def _gm_fifo_with_tile_transfers(gm_id):
    @pl.program
    class Transfer:
        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            q: pl.Tensor[[32, 512], pl.BF16],
            fifo: pl.Tensor[[64, 512], pl.BF16],
            out: pl.Out[pl.Tensor[[32, 512], pl.FP32]],
        ):
            with pl.spmd(1, name_hint="mixed_fifo"):
                blk = pl.tile.get_block_idx()
                pl.aiv_initialize_pipe(gm_slot_tensor=fifo, dir_mask=2, slot_size=32768, slot_num=2, id=gm_id)
                pl.aic_initialize_pipe(gm_slot_tensor=fifo, dir_mask=2, slot_size=32768, slot_num=2, id=gm_id)
                kv = pl.tile.create([32, 512], pl.BF16, target_memory=pl.Mem.Mat)
                for _ in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                    entry = pl.talloc_gm_entry_to_aic(shape=[16, 512], dtype=pl.BF16, split=1, id=gm_id)
                    data = pl.tile.full([16, 512], dtype=pl.BF16, value=1.0)
                    written = pl.tile.store(data, [0, 0], entry)
                    pl.tpush_gm_entry_to_aic(written, split=1, id=gm_id)
                received = pl.tpop_gm_entry_from_aiv(shape=[32, 512], dtype=pl.BF16, split=1, id=gm_id)
                kv = pl.tile.gather_row(kv, received, [0, 0], [0, 0], [32, 512])
                pl.tfree_gm_entry_to_aiv(received)
                qt = pl.tile.load(q, [blk, 0], [32, 512], target_memory=pl.Mem.Mat)
                raw = pl.matmul(qt, pl.tile.transpose_view(kv))
                for _ in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                    shard = pl.aiv_shard(raw)
                    w = pl.aic_gather(pl.cast(shard, target_type=pl.BF16, mode="rint"))
                pl.tile.store(pl.matmul(w, kv), [0, 0], out)

    return Transfer


@pytest.mark.parametrize("arch", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.ptoas_compile
def test_gm_fifo_preserves_automatic_tile_pipe(arch, tmp_path):
    """The explicit GM ring and the implicit shard/gather pipe have independent storage."""
    mlir = _generate(_gm_fifo_with_tile_transfers(2), arch)
    assert mlir.count("gm_slot_tensor =") == 2
    assert mlir.count("pto.reserve_buffer") == 2
    assert mlir.count('slot_buffer", size = 8192') == 2
    assert mlir.count("pto.import_reserved_buffer") == 2
    for side in ("aic", "aiv"):
        init = f"pto.{side}_initialize_pipe"
        assert mlir.count(init + " {id = 2, dir_mask = 2, slot_size = 32768, slot_num = 2}") == 1
        # Automatic initializers omit the default ID (0).
        assert mlir.count(init + " {dir_mask = 3, slot_size = 4096, slot_num = 2}") == 1
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "mixed_fifo", str(tmp_path))


def test_gm_fifo_cannot_share_automatic_tile_pipe_id():
    with pytest.raises(ValueError, match="GM FIFO.*id 0.*Tile"):
        _generate(_gm_fifo_with_tile_transfers(0), BackendType.Ascend950)


@pytest.mark.parametrize("arch", [BackendType.Ascend910, BackendType.Ascend950])
def test_row_split_gm_fifo_rejects_unsplit_c2v_pop(arch):
    """The automatic C2V payload must stay on AIV0 while both lanes write the GM entry."""

    @pl.program
    class Transfer:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            fifo: pl.Tensor[[64, 512], pl.BF16],
            q: pl.Tensor[[32, 512], pl.BF16],
            out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
        ):
            pl.aiv_initialize_pipe(gm_slot_tensor=fifo, dir_mask=2, slot_size=32768, slot_num=2, id=2)
            pl.aic_initialize_pipe(gm_slot_tensor=fifo, dir_mask=2, slot_size=32768, slot_num=2, id=2)
            entry = pl.talloc_gm_entry_to_aic(shape=[16, 512], dtype=pl.BF16, split=1, id=2)
            data = pl.tile.full([16, 512], dtype=pl.BF16, value=1.0)
            written = pl.tile.store(data, [0, 0], entry)
            pl.tpush_gm_entry_to_aic(written, split=1, id=2)
            recv = pl.tpop_gm_entry_from_aiv(shape=[32, 512], dtype=pl.BF16, split=1, id=2)
            kv = pl.tile.create([32, 512], pl.BF16, target_memory=pl.Mem.Mat)
            kv = pl.tile.gather_row(kv, recv, [0, 0], [0, 0], [32, 512])
            pl.tfree_gm_entry_to_aiv(recv)
            qt = pl.tile.load(q, [0, 0], [32, 512], target_memory=pl.Mem.Mat)
            raw = pl.matmul(qt, pl.tile.transpose_view(kv))
            vec = pl.tile.move(raw, target_memory=pl.Mem.Vec)
            pl.tile.store(vec, [0, 0], out)

    with pytest.raises(ValueError, match="Row-split GM FIFO.*unsplit Tile.*split_aiv"):
        _generate(Transfer, arch)


@pytest.mark.parametrize("arch", [BackendType.Ascend910, BackendType.Ascend950])
def test_row_split_gm_fifo_rejects_unsplit_v2c_push(arch):
    """Even a manually initialized Tile pipe cannot carry a full payload from both lanes."""

    @pl.program
    class Transfer:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            fifo: pl.Tensor[[64, 512], pl.BF16],
            q: pl.Tensor[[32, 512], pl.BF16],
            out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
        ):
            pl.aiv_initialize_pipe(gm_slot_tensor=fifo, dir_mask=2, slot_size=32768, slot_num=2, id=2)
            pl.aic_initialize_pipe(gm_slot_tensor=fifo, dir_mask=2, slot_size=32768, slot_num=2, id=2)
            local = pl.reserve_buffer(name="manual", size=65536, base=pl.AUTO)
            peer = pl.import_peer_buffer(name="manual", peer_func="")
            pl.aic_initialize_pipe(pl.const(0, pl.INT32), local, dir_mask=2, slot_size=32768, slot_num=2)
            pl.aiv_initialize_pipe(pl.const(0, pl.INT32), peer, dir_mask=2, slot_size=32768, slot_num=2)
            lane = pl.tile.get_subblock_idx()
            entry = pl.talloc_gm_entry_to_aic(shape=[16, 512], dtype=pl.BF16, split=1, id=2)
            data = pl.tile.load(q, [lane * 16, 0], [16, 512], target_memory=pl.Mem.Vec)
            written = pl.tile.store(data, [0, 0], entry)
            pl.tpush_gm_entry_to_aic(written, split=1, id=2)
            recv = pl.tpop_gm_entry_from_aiv(shape=[32, 512], dtype=pl.BF16, split=1, id=2)
            kv = pl.tile.create([32, 512], pl.BF16, target_memory=pl.Mem.Mat)
            kv = pl.tile.gather_row(kv, recv, [0, 0], [0, 0], [32, 512])
            pl.tfree_gm_entry_to_aiv(recv)
            vec = pl.tile.load(q, [0, 0], [32, 512], target_memory=pl.Mem.Vec)
            pl.tpush_to_aic(vec, split=0)
            qt: pl.Tile[[32, 512], pl.BF16, pl.Mem.Mat] = pl.tpop_from_aiv(split=0)
            raw = pl.matmul(qt, pl.tile.transpose_view(kv))
            pl.tfree_to_aiv(qt)
            pl.tile.store(raw, [0, 0], out)

    with pytest.raises(ValueError, match="Row-split GM FIFO.*unsplit Tile.*split_aiv"):
        _generate(Transfer, arch)


@pytest.mark.parametrize("arch", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.ptoas_compile
def test_automatic_tile_pipe_preserves_manual_buffer_name_and_base(arch, tmp_path):
    """Pipe 4 owns both the default buffer name and the first 4096 bytes of L1."""

    @pl.program
    class Transfer:
        @pl.function(type=pl.FunctionType.InCore)
        def main(self):
            pl.func_attr({"slot_num": 1})
            local = pl.reserve_buffer(name="main_v2c_slot_buffer", size=4096, base=0)
            peer = pl.import_peer_buffer(name="main_v2c_slot_buffer", peer_func="")
            pl.aic_initialize_pipe(pl.const(0, pl.INT32), local, dir_mask=2, slot_size=2048, slot_num=2, id=4)
            pl.aiv_initialize_pipe(pl.const(0, pl.INT32), peer, dir_mask=2, slot_size=2048, slot_num=2, id=4)
            large = pl.tile.full([32, 32], dtype=pl.FP16, value=1.0)
            small = pl.tile.full([16, 16], dtype=pl.FP16, value=1.0)
            pl.tpush_to_aic(large, split=0, id=4)
            pl.tpush_to_aic(small, split=0)
            manual: pl.Tile[[32, 32], pl.FP16, pl.Mem.Mat] = pl.tpop_from_aiv(split=0, id=4)
            auto: pl.Tile[[16, 16], pl.FP16, pl.Mem.Mat] = pl.tpop_from_aiv(split=0)
            pl.tfree_to_aiv(auto)
            pl.tfree_to_aiv(manual)

    mlir = _generate(Transfer, arch)
    for name, size, base in (("main_v2c_slot_buffer", 4096, 0), ("main_v2c_slot_buffer_1", 512, 4096)):
        assert re.search(rf'pto.reserve_buffer {{name = "{name}", size = {size}, [^\n]*base = {base}}}', mlir)
        assert f'pto.import_reserved_buffer {{name = "{name}", peer_func = @main_aic}}' in mlir
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "manual_and_auto", str(tmp_path))


@pytest.mark.parametrize("arch", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.ptoas_compile
def test_c2v_global_entry(arch, tmp_path):
    @pl.program
    class Transfer:
        @pl.function(type=pl.FunctionType.AIC)
        def producer(self, slots: pl.Tensor[[64, 32], pl.FP32], a: pl.Tensor[[32, 32], pl.FP16]):
            pl.aic_initialize_pipe(gm_slot_tensor=slots, dir_mask=1, slot_size=4096, slot_num=2, id=4)
            entry = pl.talloc_gm_entry_to_aiv(shape=[32, 32], dtype=pl.FP32, split=1, id=4)
            local = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            product = pl.tile.matmul(pl.tile.move(local, pl.Mem.Left), pl.tile.move(local, pl.Mem.Right))
            pl.tile.store(product, [0, 0], entry)
            pl.tpush_gm_entry_to_aiv(entry, split=1, id=4)

        @pl.function(type=pl.FunctionType.AIV)
        def receiver(self, slots: pl.Tensor[[64, 32], pl.FP32], out: pl.Out[pl.Tensor[[32, 32], pl.FP32]]):
            pl.aiv_initialize_pipe(gm_slot_tensor=slots, dir_mask=1, slot_size=4096, slot_num=2, id=4)
            entry = pl.tpop_gm_entry_from_aic(shape=[16, 32], dtype=pl.FP32, split=1, id=4)
            tile = pl.tile.load(entry, [0, 0], [16, 32], target_memory=pl.Mem.Vec)
            pl.tile.store(tile, [pl.tile.get_subblock_idx() * 16, 0], out)
            pl.tfree_gm_entry_to_aic(entry)

    _check_gm_entry_roundtrip(Transfer, producer="aic", consumer="aiv")
    mlir = _generate(Transfer, arch)
    assert mlir.count("gm_slot_tensor =") == 2
    assert "pto.talloc_to_aiv" in mlir and "pto.tfree_from_aic(" in mlir
    assert "pto.reserve_buffer" not in mlir and "gm_slot_buffer =" not in mlir
    if find_ptoas_binary() is not None:
        cpp = pto_backend._compile_pto_module(mlir, "transfer", str(tmp_path))
        assert "TALLOC<" in cpp and "TFREE<" in cpp


@pytest.mark.parametrize(
    ("tile_op", "gm_op"),
    [
        (pl.tpush_to_aic, pl.tpush_gm_entry_to_aic),
        (pl.tpush_to_aiv, pl.tpush_gm_entry_to_aiv),
        (pl.tfree_to_aic, pl.tfree_gm_entry_to_aic),
        (pl.tfree_to_aiv, pl.tfree_gm_entry_to_aiv),
    ],
)
def test_fifo_rejects_mixed_tile_and_gm_entry_apis(tile_op, gm_op):
    tile = pl.tile.full([16, 16], dtype=pl.FP32, value=1.0)
    entry = pl.talloc_gm_entry_to_aic(shape=[16, 16], dtype=pl.FP32, split=1)
    with pytest.raises(TypeError, match=gm_op.__name__):
        tile_op(entry, split=1)
    with pytest.raises(TypeError, match=tile_op.__name__):
        gm_op(tile, split=1)


def test_global_entry_rejects_invalid_ring_and_shape():
    slots = ir.Var("slots", ir.TensorType([32, 32], pl.FP32), ir.Span.unknown())
    with pytest.raises(ValueError, match="at least 8192 bytes"):
        pl.aiv_initialize_pipe(gm_slot_tensor=slots, dir_mask=2, slot_size=4096, slot_num=2)
    with pytest.raises(ValueError, match="mutually exclusive"):
        pl.aic_initialize_pipe(1, gm_slot_tensor=slots, dir_mask=1, slot_size=512)
    with pytest.raises(ValueError, match="local_slot_num"):
        pl.aiv_initialize_pipe(gm_slot_tensor=slots, dir_mask=2, slot_size=512, local_slot_num=1)
    with pytest.raises(ValueError, match="positive static dimensions"):
        pl.talloc_gm_entry_to_aic(shape=[0, 16], dtype=pl.BF16, split=1)
    with pytest.raises(ValueError, match="split=0 or row split=1"):
        pl.tpop_gm_entry_from_aiv(shape=[16, 16], dtype=pl.BF16, split=2)


@pytest.mark.parametrize("shape", [[1024], [2, 32, 16]])
def test_global_ring_requires_two_dimensions(shape):
    slots = ir.Var("slots", ir.TensorType(shape, pl.BF16), ir.Span.unknown())
    with pytest.raises(ValueError, match=rf"gm_slot_tensor.*2D.*rank {len(shape)}"):
        pl.aiv_initialize_pipe(gm_slot_tensor=slots, dir_mask=2, slot_size=1024, slot_num=2)


def test_global_entry_allocation_requires_ring_dtype():
    @pl.program
    class Invalid:
        @pl.function(type=pl.FunctionType.AIV)
        def producer(self, slots: pl.Tensor[[64, 16], pl.BF16]):
            pl.aiv_initialize_pipe(gm_slot_tensor=slots, dir_mask=2, slot_size=1024, slot_num=2, id=2)
            entry = pl.talloc_gm_entry_to_aic(shape=[16, 16], dtype=pl.FP16, split=1, id=2)
            pl.tpush_gm_entry_to_aic(entry, split=1, id=2)

    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    with pytest.raises(ValueError, match="pipe 2.*entry dtype FP16.*gm_slot_tensor dtype BF16") as error:
        PassManager.get_strategy(OptimizationStrategy.Default).run_passes(Invalid)
    assert "test_global_fifo_entries.py" in str(error.value)


def test_global_pipe_requires_same_ring_dtype_across_branches():
    @pl.program
    class Invalid:
        @pl.function(type=pl.FunctionType.AIV)
        def producer(
            self, a: pl.Tensor[[64, 16], pl.FP16], b: pl.Tensor[[64, 16], pl.BF16], flag: pl.Scalar[pl.BOOL]
        ):
            if flag:
                pl.aiv_initialize_pipe(gm_slot_tensor=a, dir_mask=2, slot_size=1024, slot_num=2)
            else:
                pl.aiv_initialize_pipe(gm_slot_tensor=b, dir_mask=2, slot_size=1024, slot_num=2)
            entry = pl.talloc_gm_entry_to_aic(shape=[16, 16], dtype=pl.BF16, split=1)
            pl.tpush_gm_entry_to_aic(entry, split=1)

    with pytest.raises(ValueError, match="matching gm_slot_tensor dtype"):
        _generate(Invalid, BackendType.Ascend910)


@pytest.mark.parametrize("row_stride", [32, 64])
def test_global_ring_storage_is_dense(row_stride):
    view = ir.TensorView(stride=[row_stride, 1], layout=ir.TensorLayout.ND)
    slots = ir.Var("slots", ir.TensorType([32, 32], pl.FP32, tensor_view=view), ir.Span.unknown())
    if row_stride == 32:
        pl.aiv_initialize_pipe(gm_slot_tensor=slots, dir_mask=2, slot_size=2048, slot_num=2)
    else:
        with pytest.raises(ValueError, match="contiguous ND storage"):
            pl.aiv_initialize_pipe(gm_slot_tensor=slots, dir_mask=2, slot_size=2048, slot_num=2)


def test_global_entry_cannot_publish_an_unacquired_parameter():
    @pl.program
    class Invalid:
        @pl.function(type=pl.FunctionType.AIV)
        def producer(self, slots: pl.Tensor[[32, 32], pl.FP32]):
            pl.aiv_initialize_pipe(gm_slot_tensor=slots, dir_mask=2, slot_size=2048, slot_num=2)
            pl.tpush_gm_entry_to_aic(slots, split=1)

    with pytest.raises(ValueError, match="matching TALLOC"):
        _generate(Invalid, BackendType.Ascend950)


def test_global_entry_cannot_supply_scalar_store_pointer():
    @pl.program
    class Invalid:
        @pl.function(type=pl.FunctionType.AIV)
        def producer(self, slots: pl.Tensor[[32, 32], pl.FP32]):
            pl.aiv_initialize_pipe(gm_slot_tensor=slots, dir_mask=2, slot_size=2048, slot_num=2)
            entry = pl.talloc_gm_entry_to_aic(shape=[8, 32], dtype=pl.FP32, split=1)
            pl.write(entry, [0, 0], pl.const(1.0, pl.FP32))
            pl.tpush_gm_entry_to_aic(entry, split=1)

    with pytest.raises(ValueError, match="requires a raw GM pointer"):
        _generate(Invalid, BackendType.Ascend950)


def _paired_fifo(*, rows=32, cols=512, dtype=pl.BF16, split=1, slot_size=32768, slot_num=8):
    @pl.program
    class Pair:
        @pl.function(type=pl.FunctionType.AIV)
        def producer(self, slots: pl.InOut[pl.Tensor[[256, 512], pl.BF16]]) -> pl.Tensor[[256, 512], pl.BF16]:
            pl.aiv_initialize_pipe(gm_slot_tensor=slots, dir_mask=2, slot_size=32768, id=2)
            entry = pl.talloc_gm_entry_to_aic(shape=[16, 512], dtype=pl.BF16, split=1, id=2)
            data = pl.tile.full([16, 512], dtype=pl.BF16, value=1.0)
            pl.tile.store(data, [0, 0], entry)
            pl.tpush_gm_entry_to_aic(entry, split=1, id=2)
            return slots

        @pl.function(type=pl.FunctionType.AIC)
        def consumer(self, slots: pl.Tensor[[256, 512], pl.BF16]):
            pl.aic_initialize_pipe(
                gm_slot_tensor=slots, dir_mask=2, slot_size=slot_size, slot_num=slot_num, id=2
            )
            entry = pl.tpop_gm_entry_from_aiv(shape=[rows, cols], dtype=dtype, split=split, id=2)
            pl.tfree_gm_entry_to_aiv(entry)

        @pl.function(type=pl.FunctionType.Group)
        def group(self, slots: pl.InOut[pl.Tensor[[256, 512], pl.BF16]]) -> pl.Tensor[[256, 512], pl.BF16]:
            written = self.producer(slots)
            self.consumer(slots)
            return written

        @pl.function(type=pl.FunctionType.Spmd)
        def launch(self, slots: pl.InOut[pl.Tensor[[256, 512], pl.BF16]]) -> pl.Tensor[[256, 512], pl.BF16]:
            return self.group(slots)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, slots: pl.Tensor[[256, 512], pl.BF16]):
            ring = self.launch(slots)
            self.launch(ring)

    return Pair


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"dtype": pl.FP32, "cols": 256}, "pipe 2.*entry dtype FP32.*gm_slot_tensor dtype BF16"),
        ({"rows": 16, "cols": 1024}, "entry dtype, shape and split"),
        ({"split": 0}, "entry dtype, shape and split"),
        ({"slot_size": 16384}, "slot_size"),
        ({"slot_num": 4}, "effective slot_num"),
    ],
)
def test_paired_fifo_rejects_incompatible_peers(overrides, reason):
    with pytest.raises(ValueError, match=reason):
        _generate(_paired_fifo(**overrides), BackendType.Ascend950)


def test_paired_fifo_accepts_equivalent_implicit_slot_count():
    mlir = _generate(_paired_fifo(), BackendType.Ascend950)
    assert mlir.count("gm_slot_tensor =") == 2
    assert "slot_num = 8" in mlir


def test_reused_gm_ring_orders_both_task_submissions():
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    lowered = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(_paired_fifo())
    functions = {f.name: f for f in lowered.functions.values()}
    assert functions["consumer"].param_directions == [ir.ParamDirection.In]
    for name in ("producer", "group", "launch", "main"):
        assert functions[name].param_directions == [ir.ParamDirection.InOut], name
    # The runtime TensorMap serializes the two tasks through the read/write ring argument.
    orchestration = codegen.generate_orchestration(lowered, functions["main"]).code
    assert orchestration.count(".add_inout(ext_slots)") == 2


@pytest.mark.parametrize(
    ("op", "producer_direction", "consumer_direction"),
    [("system.aic_initialize_pipe", 1, 2), ("system.aiv_initialize_pipe", 2, 1)],
)
def test_gm_ring_effect_follows_the_producer(op, producer_direction, consumer_direction):
    assert ir.get_op_arg_effect(op, 0, dir_mask=producer_direction) == ir.ArgEffect.ReadWrite
    assert ir.get_op_arg_effect(op, 0, dir_mask=consumer_direction) == ir.ArgEffect.Read
    assert ir.get_op_write_channel(op) == ir.WriteChannel.Dma


def test_outlined_tile_pipe_handle_stays_a_scalar_input():
    @pl.program
    class TilePipe:
        @pl.function
        def main(self, base: pl.Scalar[pl.INT32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
            with pl.at(level=pl.Level.CORE_GROUP):
                pl.aiv_initialize_pipe(c2v_consumer_buf=base, dir_mask=2, slot_size=1024, slot_num=2)
                data = pl.tile.full([16, 16], dtype=pl.FP32, value=1.0)
                pl.tile.store(data, [0, 0], out)
            return out

    outlined = passes.outline_incore_scopes()(TilePipe)
    kernel = next(f for f in outlined.functions.values() if f.func_type == ir.FunctionType.InCore)
    assert [p.name_hint for p in kernel.params] == ["base", "out"]
    assert kernel.param_directions == [ir.ParamDirection.In, ir.ParamDirection.Out]


@pytest.mark.parametrize(
    ("setup", "reason"),
    [
        ("if flag:", "dominating gm_slot_tensor initializer"),
        ("for i in pl.range(4):", "outside the transfer loop"),
    ],
)
def test_fifo_setup_must_dominate_transfers_and_run_once(setup, reason):
    program = pl.parse(
        f"""@pl.program
class BadSetup:
    @pl.function(type=pl.FunctionType.AIV)
    def producer(self, slots: pl.Tensor[[64, 512], pl.BF16], flag: pl.Scalar[pl.BOOL]):
        {setup}
            pl.aiv_initialize_pipe(gm_slot_tensor=slots, dir_mask=2, slot_size=32768, slot_num=2)
        entry = pl.talloc_gm_entry_to_aic(shape=[16, 512], dtype=pl.BF16, split=1)
        pl.tpush_gm_entry_to_aic(entry, split=1)
""",
        filename=__file__,
    )
    with pytest.raises(ValueError, match=reason) as error:
        _generate(program, BackendType.Ascend950)
    assert "test_global_fifo_entries.py" in str(error.value)


def test_transposed_fifo_gather_reports_the_source_before_codegen():
    @pl.program
    class Transfer:
        @pl.function(type=pl.FunctionType.AIC)
        def consumer(self, slots: pl.Tensor[[64, 32], pl.FP32], out: pl.Out[pl.Tensor[[32, 16], pl.FP32]]):
            pl.aic_initialize_pipe(gm_slot_tensor=slots, dir_mask=2, slot_size=2048, slot_num=2)
            entry = pl.tpop_gm_entry_from_aiv(shape=[16, 32], dtype=pl.FP32, split=1)
            tile = pl.tile.create([32, 16], pl.FP32, target_memory=pl.Mem.Mat)
            tile = pl.tile.gather_row(tile, entry, [0, 0], [0, 0], [1, 32], transpose=True)
            pl.tfree_gm_entry_to_aiv(entry)
            pl.tile.store(tile, [0, 0], out)

    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    with pytest.raises(ValueError, match="transpose=True cannot read a GM FIFO entry") as error:
        PassManager.get_strategy(OptimizationStrategy.Default).run_passes(Transfer)
    assert "test_global_fifo_entries.py" in str(error.value)


@pytest.mark.ptoas_compile
def test_fifo_store_alias_survives_for_while_and_if(tmp_path):
    @pl.program
    class Transfer:
        @pl.function(type=pl.FunctionType.AIV)
        def producer(
            self,
            slots: pl.Tensor[[64, 512], pl.BF16],
            source: pl.Tensor[[8, 512], pl.BF16],
            flag: pl.Scalar[pl.BOOL],
        ):
            pl.aiv_initialize_pipe(gm_slot_tensor=slots, dir_mask=2, slot_size=32768, slot_num=2, id=2)
            entry = pl.talloc_gm_entry_to_aic(shape=[16, 512], dtype=pl.BF16, split=1, id=2)
            data = pl.tile.load(source, [0, 0], [8, 512], target_memory=pl.Mem.Vec)
            for k in pl.range(2):
                entry = pl.tile.store(data, [8 * k, 0], entry)
            index = pl.const(0, pl.INDEX)
            while index < 2:
                entry = pl.tile.store(data, [8 * index, 0], entry)
                index = index + 1
            if flag:
                entry = pl.tile.store(data, [0, 0], entry)
            else:
                entry = pl.tile.store(data, [8, 0], entry)
            pl.tpush_gm_entry_to_aic(entry, split=1, id=2)

    mlir = _generate(Transfer, BackendType.Ascend950)
    assert all(op in mlir for op in ("scf.for", "scf.while", "scf.if"))
    assert mlir.count("pto.tstore") == 4
    if find_ptoas_binary() is not None:
        cpp = pto_backend._compile_pto_module(mlir, "fifo_writebacks", str(tmp_path))
        assert "TSTORE(" in cpp and "TPUSH<" in cpp


@pytest.mark.parametrize("stages", [1, 2])
def test_pipeline_stores_fifo_payload_before_publishing(stages):
    @pl.program
    class Transfer:
        @pl.function(type=pl.FunctionType.AIV)
        def producer(self, slots: pl.Tensor[[64, 512], pl.BF16], source: pl.Tensor[[64, 512], pl.BF16]):
            pl.aiv_initialize_pipe(gm_slot_tensor=slots, dir_mask=2, slot_size=32768, slot_num=2)
            for k in pl.pipeline(4, stage=stages):
                entry = pl.talloc_gm_entry_to_aic(shape=[16, 512], dtype=pl.BF16, split=1)
                data = pl.tile.load(source, [16 * k, 0], [16, 512], target_memory=pl.Mem.Vec)
                pl.tile.store(data, [0, 0], entry)
                pl.tpush_gm_entry_to_aic(entry, split=1)

        @pl.function(type=pl.FunctionType.AIV)
        def receiver(self, slots: pl.Tensor[[64, 512], pl.BF16], out: pl.Out[pl.Tensor[[64, 512], pl.BF16]]):
            pl.aiv_initialize_pipe(gm_slot_tensor=slots, dir_mask=1, slot_size=32768, slot_num=2)
            for k in pl.pipeline(4, stage=stages):
                entry = pl.tpop_gm_entry_from_aic(shape=[16, 512], dtype=pl.BF16, split=1)
                data = pl.tile.load(entry, [0, 0], [16, 512], target_memory=pl.Mem.Vec)
                pl.tile.store(data, [16 * k, 0], out)
                pl.tfree_gm_entry_to_aic(entry)

    mlir = _generate(Transfer, BackendType.Ascend950)
    producer = mlir[mlir.index("pto.talloc_to_aic") :]
    assert producer.index("pto.tstore") < producer.index("pto.tpush_to_aic")
    receiver = mlir[mlir.index("pto.tpop_from_aic") :]
    assert receiver.index("pto.tload") < receiver.index("pto.tfree_from_aic")


def test_v2c_nosplit_matches_target_slot_addressing(tmp_path):
    @pl.program
    class Producer:
        @pl.function(type=pl.FunctionType.AIV)
        def producer(self, slots: pl.Tensor[[32, 32], pl.FP32]):
            pl.aiv_initialize_pipe(gm_slot_tensor=slots, dir_mask=2, slot_size=2048, slot_num=2, nosplit=True)
            entry = pl.talloc_gm_entry_to_aic(shape=[16, 32], dtype=pl.FP32, split=0)
            pl.tpush_gm_entry_to_aic(entry, split=0)

    # A5 TALLOC applies a column offset to lane 1 for split=0. A2/A3 keeps
    # both lanes at the unsplit GM base, so the same program may assemble there.
    with pytest.raises(ValueError, match="A5 V2C GM FIFO requires row split=1"):
        _generate(Producer, BackendType.Ascend950)
    mlir = _generate(Producer, BackendType.Ascend910)
    if find_ptoas_binary() is not None:
        assert "TALLOC<" in pto_backend._compile_pto_module(mlir, "nosplit", str(tmp_path))


def test_legacy_a2a3_tile_fifo_assemble_reports_dsl_source():
    # An A2/A3 Tile pop borrows the FIFO's L1 slot. It cannot copy that slot
    # into a different L1 allocation with tile.assemble.
    @pl.program
    class Legacy:
        @pl.function(type=pl.FunctionType.AIC)
        def consumer(self, rhs: pl.Tensor[[512, 16], pl.BF16], out: pl.Out[pl.Tensor[[32, 16], pl.FP32]]):
            buf = pl.reserve_buffer(name="v2c", size=65536, base=0)
            pl.aic_initialize_pipe(dir_mask=2, slot_size=32768, slot_num=2, v2c_consumer_buf=buf)
            assembled = pl.tile.create([128, 512], pl.BF16, target_memory=pl.Mem.Mat)
            chunk = pl.tpop_from_aiv(shape=[32, 512], dtype=pl.BF16, split=1)
            assembled = pl.tile.assemble(assembled, chunk, [32, 0])
            pl.tfree_to_aiv(chunk)
            left = pl.tile.extract(assembled, 32, 0, [32, 512], target_memory=pl.Mem.Left)
            factor = pl.tile.load(rhs, [0, 0], [512, 16], target_memory=pl.Mem.Mat)
            pl.tile.store(pl.tile.matmul(left, pl.tile.move(factor, pl.Mem.Right)), [0, 0], out)

    with pytest.raises(ValueError, match="tpop_gm_entry_from_aiv.*tile.gather_row") as exc:
        _generate(Legacy, BackendType.Ascend910)
    assert "test_global_fifo_entries.py" in str(exc.value)


def test_a2a3_gather_into_existing_l1_reports_dsl_source():
    # aic_gather lowers to the same borrowed L1 slot as an explicit Tile pop.
    @pl.program
    class Gather:
        @pl.function
        def inner(
            self,
            source: pl.Tensor[[32, 512], pl.BF16],
            rhs: pl.Tensor[[512, 16], pl.BF16],
            out: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
        ):
            with pl.at(level=pl.Level.CORE_GROUP):
                assembled = pl.tile.create([128, 512], pl.BF16, target_memory=pl.Mem.Mat)
                for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                    part = pl.tile.load(source, [lane * 16, 0], [16, 512], target_memory=pl.Mem.Vec)
                    chunk = pl.aic_gather(part)
                assembled = pl.tile.assemble(assembled, chunk, [32, 0])
                left = pl.tile.extract(assembled, 32, 0, [32, 512], target_memory=pl.Mem.Left)
                factor = pl.tile.load(rhs, [0, 0], [512, 16], target_memory=pl.Mem.Mat)
                pl.tile.store(pl.tile.matmul(left, pl.tile.move(factor, pl.Mem.Right)), [0, 0], out)

    with pytest.raises(ValueError, match="tpop_gm_entry_from_aiv.*tile.gather_row") as exc:
        _generate(Gather, BackendType.Ascend910)
    assert "test_global_fifo_entries.py" in str(exc.value)
