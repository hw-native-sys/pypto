# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""PTO codegen for a zero-copy view (reshape) over a cross-core tpop result.

A ``tile.tpop_from_aic`` result has no general-pool address: its data lives in
the reserved C2V slot, delivered via the pipe. Since InitMemRef now leaves the
tpop result MemRef-less, a ``pl.reshape`` over it inherits no MemRef and codegen
lowers it to ``pto.treshape`` reading the popped tile directly — instead of a
fresh, disconnected ``pto.alloc_tile`` the popped data is never moved into.
"""

import re
from pathlib import Path

import pypto.language as pl
import pytest
from pypto import backend, codegen, ir, passes
from pypto.backend import BackendType, pto_backend
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.ir import OptimizationStrategy, PassManager

PTOCodegen = codegen.PTOCodegen


@pytest.fixture(autouse=True)
def _setup_backend():
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    yield
    backend.reset_for_testing()


def _generate_default_mlir(program_cls) -> str:
    pm = PassManager.get_strategy(OptimizationStrategy.Default)
    program = pm.run_passes(program_cls)
    result = PTOCodegen().generate(program)
    return result if isinstance(result, str) else "".join(result.values())


def _function_body(mlir: str, func_name: str) -> str:
    """Return the text of a single ``func.func @<name>`` block from a module."""
    lines = mlir.splitlines()
    out: list[str] = []
    depth = 0
    capturing = False
    for line in lines:
        if not capturing and f"func.func @{func_name}" in line:
            capturing = True
        if capturing:
            out.append(line)
            depth += line.count("{") - line.count("}")
            if depth <= 0 and "{" in "\n".join(out):
                break
    return "\n".join(out)


def _generate_mixed_tile_mlir(program: ir.Program, planner: passes.MemoryPlanner) -> str:
    """Lower a mixed InCore program through the legacy Tile pipeline."""
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
    # Group is a host dispatch wrapper; PTO codegen takes its device members.
    members = [
        func
        for func in optimized.functions.values()
        if func.func_type in (ir.FunctionType.AIC, ir.FunctionType.AIV)
    ]
    assert len(members) == 2
    device_program = ir.Program(members, optimized.name, optimized.span)
    mlir = PTOCodegen().generate(device_program, emit_tile_addr=planner != passes.MemoryPlanner.PTOAS)
    assert isinstance(mlir, str)
    return mlir


def _compile_borrowed_program(
    program: ir.Program, planner: passes.MemoryPlanner, tmp_path: Path, backend_type: BackendType
) -> str:
    """Check the legacy Tile path with both address and PTOAS memory planning."""
    backend.reset_for_testing()
    backend.set_backend_type(backend_type)

    @pl.program
    class Peer:
        @pl.function(type=pl.FunctionType.AIC)
        def producer(self):
            peer = pl.import_peer_buffer(name="c2v", peer_func="kernel")
            pl.aic_initialize_pipe(peer, pl.const(0, pl.INT32), dir_mask=1, slot_size=1024, slot_num=2)

    # PTOAS validates both ends of a reserved FIFO even in compile-only tests.
    program = ir.Program([*program.functions.values(), *Peer.functions.values()], program.name, program.span)
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
    mlir = PTOCodegen().generate(optimized, emit_tile_addr=planner != passes.MemoryPlanner.PTOAS)
    assert isinstance(mlir, str)
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")
    pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path), memory_planner=planner)
    return mlir


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
def test_borrowed_if_result_codegen(tmp_path: Path, planner: passes.MemoryPlanner, backend_type: BackendType):
    """An ordinary Tile if-result must retain the received handle without an allocation."""

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(
            self, flag: pl.Scalar[pl.BOOL], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            buffer = pl.reserve_buffer(name="c2v", size=2048, base=0)
            pl.aiv_initialize_pipe(buffer, pl.const(0, pl.INT32), dir_mask=1, slot_size=1024, slot_num=2)
            received: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tpop_from_aic(split=0)
            if flag:
                selected = pl.yield_(received)
            else:
                selected = pl.yield_(received)
            out = pl.store(selected, [0, 0], out)
            pl.tfree_to_aic(received)
            return out

    mlir = _compile_borrowed_program(Program, planner, tmp_path, backend_type)
    assert "scf.if" in mlir
    assert "pto.alloc_tile" not in mlir
    assert "pto.tmov" not in mlir


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
def test_dynamic_reinterpret_after_borrowed_if(
    tmp_path: Path, planner: passes.MemoryPlanner, backend_type: BackendType
):
    """Both arms yield the same descriptor, including its runtime valid rows."""

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(
            self,
            flag: pl.Scalar[pl.BOOL],
            rows: pl.Scalar[pl.INDEX],
            out: pl.Out[pl.Tensor[[16, 16], pl.INT32]],
        ) -> pl.Tensor[[16, 16], pl.INT32]:
            buffer = pl.reserve_buffer(name="c2v", size=2048, base=0)
            pl.aiv_initialize_pipe(buffer, pl.const(0, pl.INT32), dir_mask=1, slot_size=1024, slot_num=2)
            received: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec, pl.TileView(valid_shape=[rows, 8])] = (
                pl.tpop_from_aic(split=0)
            )
            if flag:
                selected = pl.yield_(received)
            else:
                selected = pl.yield_(received)
            view = pl.tile.reinterpret_view(selected, pl.INT32)
            out = pl.store(view, [0, 0], out)
            pl.tfree_to_aic(received)
            return out

    mlir = _compile_borrowed_program(Program, planner, tmp_path, backend_type)
    body = _function_body(mlir, "kernel")
    pop = re.search(r"(%\w+) = pto\.tpop_from_aic", body)
    assert pop is not None
    view = re.search(rf"(%\w+) = pto\.treshape {pop[1]} :", body)
    assert view is not None
    assert body.index("scf.if") < view.start() < body.index("pto.tfree_from_aic")
    assert f"pto.set_validshape {view[1]}," in body
    assert "pto.alloc_tile" not in body and "pto.tmov" not in body


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
def test_borrowed_if_view_result_codegen(
    tmp_path: Path, planner: passes.MemoryPlanner, backend_type: BackendType
):
    """Branch-local views must remain defined at the merged borrowed result."""

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(
            self, flag: pl.Scalar[pl.BOOL], out: pl.Out[pl.Tensor[[8, 32], pl.FP32]]
        ) -> pl.Tensor[[8, 32], pl.FP32]:
            buffer = pl.reserve_buffer(name="c2v", size=2048, base=0)
            pl.aiv_initialize_pipe(buffer, pl.const(0, pl.INT32), dir_mask=1, slot_size=1024, slot_num=2)
            received: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tpop_from_aic(split=0)
            if flag:
                flat = pl.reshape(received, [8, 32])
                selected = pl.yield_(flat)
            else:
                other = pl.reshape(received, [8, 32])
                selected = pl.yield_(other)
            out = pl.store(selected, [0, 0], out)
            pl.tfree_to_aic(received)
            return out

    mlir = _compile_borrowed_program(Program, planner, tmp_path, backend_type)
    assert "scf.if" in mlir
    assert "pto.alloc_tile" not in mlir
    assert "pto.tmov" not in mlir


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
def test_different_borrowed_if_sources_keep_phi_copy(
    tmp_path: Path, planner: passes.MemoryPlanner, backend_type: BackendType
):
    """Selecting distinct slots must copy before their FIFO lifetimes end."""

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(
            self, flag: pl.Scalar[pl.BOOL], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            buffer = pl.reserve_buffer(name="c2v", size=2048, base=0)
            pl.aiv_initialize_pipe(buffer, pl.const(0, pl.INT32), dir_mask=1, slot_size=1024, slot_num=2)
            first: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tpop_from_aic(split=0)
            second: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tpop_from_aic(split=0)
            if flag:
                selected = pl.yield_(first)
            else:
                selected = pl.yield_(second)
            pl.tfree_to_aic(first)
            pl.tfree_to_aic(second)
            out = pl.store(selected, [0, 0], out)
            return out

    mlir = _compile_borrowed_program(Program, planner, tmp_path, backend_type)
    assert mlir.count("pto.alloc_tile") == 1
    assert mlir.count("pto.tmov") == 2
    assert mlir.rindex("pto.tmov") < mlir.index("pto.tfree_from_aic") < mlir.index("pto.tstore")


@pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
def test_outer_mat_fifo_if_merge_rejected(planner: passes.MemoryPlanner, backend_type: BackendType):
    """Automatic V2C receives before an if must not fall through to Mat-to-Mat copies."""
    backend.reset_for_testing()
    backend.set_backend_type(backend_type)

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            flag: pl.Scalar[pl.BOOL],
            x: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            vector = pl.load(x, [0, 0], [16, 16])
            first = pl.move(
                vector,
                target_memory=pl.Mem.Mat,
                blayout=pl.TileLayout.col_major,
                slayout=pl.TileLayout.row_major,
            )
            vector2 = pl.add(vector, 1.0)
            second = pl.move(
                vector2,
                target_memory=pl.Mem.Mat,
                blayout=pl.TileLayout.col_major,
                slayout=pl.TileLayout.row_major,
            )
            if flag:
                selected = pl.yield_(first)
            else:
                selected = pl.yield_(second)
            left = pl.move(selected, target_memory=pl.Mem.Left)
            right_mat = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            right = pl.move(right_mat, target_memory=pl.Mem.Right)
            product = pl.matmul(left, right)
            out = pl.store(product, [0, 0], out)
            return out

    # Expansion succeeds because both receives dominate the if. Codegen must
    # diagnose its unsupported phi copy before handing invalid MLIR to PTOAS.
    with pytest.raises(ValueError, match="Merging a FIFO-backed Tile.*only supported in Vec memory"):
        _generate_mixed_tile_mlir(Program, planner)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
def test_same_mat_fifo_if_result_codegen(
    tmp_path: Path, planner: passes.MemoryPlanner, backend_type: BackendType
):
    """Selecting one shared Mat receive remains legal because no phi copy is needed."""
    backend.reset_for_testing()
    backend.set_backend_type(backend_type)

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            flag: pl.Scalar[pl.BOOL],
            x: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            vector = pl.load(x, [0, 0], [16, 16])
            received = pl.move(
                vector,
                target_memory=pl.Mem.Mat,
                blayout=pl.TileLayout.col_major,
                slayout=pl.TileLayout.row_major,
            )
            if flag:
                selected = pl.yield_(received)
            else:
                selected = pl.yield_(received)
            left = pl.move(selected, target_memory=pl.Mem.Left)
            right_mat = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            right = pl.move(right_mat, target_memory=pl.Mem.Right)
            product = pl.matmul(left, right)
            out = pl.store(product, [0, 0], out)
            return out

    mlir = _generate_mixed_tile_mlir(Program, planner)
    body = _function_body(mlir, "kernel_aic")
    pop = re.search(r"(%\w+) = pto\.tpop_from_aiv", body)
    assert pop is not None
    assert body.index("scf.if") < body.index(f"pto.tmov ins({pop[1]} :")
    assert not any("pto.tmov" in line and line.count("loc=mat") == 2 for line in body.splitlines()), body
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")
    pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path), memory_planner=planner)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
@pytest.mark.parametrize("ordinary_else", [False, True])
def test_branch_local_borrowed_result_copied_before_free(
    tmp_path: Path, planner: passes.MemoryPlanner, backend_type: BackendType, ordinary_else: bool
):
    """A branch-local received view must be copied before its slot is released."""
    backend.reset_for_testing()
    backend.set_backend_type(backend_type)

    if ordinary_else:

        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self, flag: pl.Scalar[pl.BOOL], out: pl.Out[pl.Tensor[[8, 32], pl.FP32]]
            ) -> pl.Tensor[[8, 32], pl.FP32]:
                cube: pl.Tile[[16, 16], pl.FP16, pl.Mem.Mat] = pl.tpop_from_aiv(split=0)
                pl.tfree_to_aiv(cube)
                if flag:
                    received: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tpop_from_aic(split=0)
                    view = pl.reshape(received, [8, 32])
                    selected = pl.yield_(view)
                else:
                    ordinary = pl.tile.full([8, 32], pl.FP32, 1.0)
                    selected = pl.yield_(ordinary)
                out = pl.store(selected, [0, 0], out)
                return out

    else:

        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self, flag: pl.Scalar[pl.BOOL], out: pl.Out[pl.Tensor[[8, 32], pl.FP32]]
            ) -> pl.Tensor[[8, 32], pl.FP32]:
                cube: pl.Tile[[16, 16], pl.FP16, pl.Mem.Mat] = pl.tpop_from_aiv(split=0)
                pl.tfree_to_aiv(cube)
                if flag:
                    received: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tpop_from_aic(split=0)
                    view = pl.reshape(received, [8, 32])
                    selected = pl.yield_(view)
                else:
                    other: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tpop_from_aic(split=0)
                    other_view = pl.reshape(other, [8, 32])
                    selected = pl.yield_(other_view)
                out = pl.store(selected, [0, 0], out)
                return out

    mlir = _generate_mixed_tile_mlir(Program, planner)
    body = _function_body(mlir, "kernel_aiv")
    # A2/A3 may also emit a secondary-lane handshake replay. Check the first
    # execution of each original branch, where the result feeds the store.
    branch_count = 1 if ordinary_else else 2
    pops = list(re.finditer("pto.tpop_from_aic", body))
    assert len(pops) >= branch_count, body
    for pop in pops[:branch_count]:
        view = body.index("pto.treshape", pop.end())
        copy = body.index("pto.tmov", view)
        release = body.index("pto.tfree_from_aic", pop.end())
        assert pop.start() < view < copy < release, body
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")
    pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path), memory_planner=planner)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
def test_borrowed_fillpad_writeback_codegen(
    tmp_path: Path, planner: passes.MemoryPlanner, backend_type: BackendType
):
    """Fillpad needs a defined alias with its own pad metadata, under either planner."""

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
            buffer = pl.reserve_buffer(name="c2v", size=2048, base=0)
            pl.aiv_initialize_pipe(buffer, pl.const(0, pl.INT32), dir_mask=1, slot_size=1024, slot_num=2)
            received: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tpop_from_aic(split=0)
            padded = pl.tile.fillpad_inplace(received, pad_value=pl.PadValue.zero)
            out = pl.store(padded, [0, 0], out)
            pl.tfree_to_aic(received)
            return out

    mlir = _compile_borrowed_program(Program, planner, tmp_path, backend_type)
    fill = next(line for line in mlir.splitlines() if "pto.tfillpad " in line)
    destination = re.search(r"outs\((%[\w.$]+)", fill)
    assert destination is not None, fill
    assert f"{destination[1]} = pto.treshape" in mlir
    types = re.findall(r"!pto\.tile_buf<[^>]+>", fill)
    assert len(types) == 2 and "pad=0>" in types[0] and "pad=1>" in types[1], fill
    assert "pto.alloc_tile" not in mlir


@pl.program
class TpopReshapeView:
    """Vector consumer that reshapes a popped (cross-core) tile in place."""

    @pl.function(type=pl.FunctionType.AIV)
    def vector_consumer(
        self,
        a: pl.Tensor[[16, 16], pl.FP32],
        output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        c2v_buf = pl.reserve_buffer(name="c2v_slot_buffer", size=4096, base=0x2000)
        v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="cube_producer")
        pl.aiv_initialize_pipe(
            dir_mask=3, slot_size=1024, c2v_consumer_buf=c2v_buf, v2c_consumer_buf=v2c_peer
        )

        tile_a: pl.Tile[[16, 16], pl.FP32] = pl.load(a, [0, 0], [16, 16])
        pl.tpush_to_aic(tile_a, split=0)

        # Popped tile: lives in the reserved C2V slot, no general-pool address.
        t: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tpop_from_aic(split=0)

        v: pl.Tile[[256], pl.FP32, pl.MemorySpace.Vec] = pl.reshape(t, [256])
        pl.tfree_to_aic(t)
        vv: pl.Tile[[16, 16], pl.FP32] = pl.reshape(v, [16, 16])
        out: pl.Tile[[16, 16], pl.FP32] = pl.exp(vv)

        updated: pl.Tensor[[16, 16], pl.FP32] = pl.store(out, [0, 0], output)
        return updated

    @pl.function(type=pl.FunctionType.AIC)
    def cube_producer(self, arg: pl.Tensor[[16, 16], pl.FP32]):
        v2c_buf = pl.reserve_buffer(name="v2c_slot_buffer", size=4096, base=0x1000)
        c2v_peer = pl.import_peer_buffer(name="c2v_slot_buffer", peer_func="vector_consumer")
        pl.aic_initialize_pipe(
            dir_mask=3, slot_size=1024, c2v_consumer_buf=c2v_peer, v2c_consumer_buf=v2c_buf
        )
        received: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Mat] = pl.tpop_from_aiv(split=0)
        pl.tpush_to_aiv(received, split=0)
        pl.tfree_to_aiv(received)


def test_pto_codegen_reshape_over_tpop_lowers_to_treshape():
    mlir = _generate_default_mlir(TpopReshapeView)
    consumer = _function_body(mlir, "vector_consumer")

    # The popped tile is the source of the reshape view.
    assert "pto.tpop_from_aic" in consumer, consumer

    # Both the direct view (reshape(t)) and the chained view (reshape(reshape(t)))
    # reinterpret the popped tile in place via pto.treshape reading the source SSA.
    assert consumer.count("pto.treshape") == 2, (
        "both reshapes over the tpop result must lower to pto.treshape; got:\n" + consumer
    )

    # The views own no buffer: the only alloc_tiles are the loaded input and the
    # exp output — neither reshape result gets a (disconnected) alloc_tile.
    assert consumer.count("pto.alloc_tile") == 2, (
        "a view over a tpop result must not allocate a buffer; got:\n" + consumer
    )

    # Each treshape carries its `: src_type -> dst_type` annotation (the source is
    # MemRef-less, so the type must come from the TileType, not the MemRef).
    for line in consumer.splitlines():
        if "pto.treshape" in line:
            assert " : " in line and " -> " in line, (
                "pto.treshape must carry its source/result type annotation; got:\n" + line
            )


@pl.program
class TpopTransposeView:
    """Vector consumer that transpose_views a popped (cross-core) tile in place."""

    @pl.function(type=pl.FunctionType.AIV)
    def vector_consumer(
        self,
        a: pl.Tensor[[16, 32], pl.FP32],
        output: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
    ) -> pl.Tensor[[32, 16], pl.FP32]:
        c2v_buf = pl.reserve_buffer(name="c2v_slot_buffer", size=4096, base=0x2000)
        v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="cube_producer")
        pl.aiv_initialize_pipe(
            dir_mask=3, slot_size=1024, c2v_consumer_buf=c2v_buf, v2c_consumer_buf=v2c_peer
        )

        tile_a: pl.Tile[[16, 32], pl.FP32] = pl.load(a, [0, 0], [16, 32])
        pl.tpush_to_aic(tile_a, split=0)

        # Popped tile: lives in the reserved C2V slot, no general-pool address.
        t: pl.Tile[[16, 32], pl.FP32, pl.MemorySpace.Vec] = pl.tpop_from_aic(split=0)

        # Zero-copy NZ<->ZN reinterpret of the popped tile (DSL-exposed op).
        vt: pl.Tile[[32, 16], pl.FP32, pl.MemorySpace.Vec] = pl.tile.transpose_view(t)
        out: pl.Tile[[32, 16], pl.FP32] = pl.exp(vt)
        pl.tfree_to_aic(t)

        updated: pl.Tensor[[32, 16], pl.FP32] = pl.store(out, [0, 0], output)
        return updated

    @pl.function(type=pl.FunctionType.AIC)
    def cube_producer(self, arg: pl.Tensor[[16, 32], pl.FP32]):
        v2c_buf = pl.reserve_buffer(name="v2c_slot_buffer", size=4096, base=0x1000)
        c2v_peer = pl.import_peer_buffer(name="c2v_slot_buffer", peer_func="vector_consumer")
        pl.aic_initialize_pipe(
            dir_mask=3, slot_size=1024, c2v_consumer_buf=c2v_peer, v2c_consumer_buf=v2c_buf
        )
        received: pl.Tile[[16, 32], pl.FP32, pl.MemorySpace.Mat] = pl.tpop_from_aiv(split=0)
        pl.tpush_to_aiv(received, split=0)
        pl.tfree_to_aiv(received)


def test_pto_codegen_transpose_view_over_tpop_lowers_to_treshape():
    mlir = _generate_default_mlir(TpopTransposeView)
    consumer = _function_body(mlir, "vector_consumer")

    assert "pto.tpop_from_aic" in consumer, consumer

    # The transpose_view over the MemRef-less popped tile reinterprets the slot in
    # place via pto.treshape reading the source SSA — NOT a real data-moving
    # transpose (pto.ttrans) and NOT a fresh, disconnected alloc_tile.
    assert "pto.treshape" in consumer, "transpose_view over a tpop must lower to pto.treshape:\n" + consumer
    assert "pto.ttrans" not in consumer, "must not materialise a real transpose:\n" + consumer

    # The view owns no buffer: its result comes from pto.treshape, not a fresh
    # (disconnected) alloc_tile. The treshape must READ the popped tile's SSA so
    # the data is connected, and carry its `: src -> dst` type annotation
    # (the MemRef-less source's type comes from the TileType, not a MemRef).
    tpop_lines = [ln for ln in consumer.splitlines() if "= pto.tpop_from_aic" in ln]
    assert len(tpop_lines) == 1, consumer
    tpop_ssa = tpop_lines[0].split("=", 1)[0].strip()
    treshape_lines = [ln for ln in consumer.splitlines() if "pto.treshape" in ln]
    assert treshape_lines, consumer
    for line in treshape_lines:
        assert "pto.alloc_tile" not in line, "view must not allocate a buffer:\n" + line
        assert f"pto.treshape {tpop_ssa}" in line, "treshape must read the popped tile:\n" + line
        assert " : " in line and " -> " in line, "pto.treshape needs src/dst annotation:\n" + line

    # tfree must follow the consuming op (lifetime extended through the view),
    # else the FIFO slot is freed before the transpose view is read.
    assert consumer.find("pto.tfree_from_aic") > consumer.find("pto.treshape") > 0, (
        "tfree must come after the treshape view:\n" + consumer
    )


@pytest.mark.parametrize("view_op", ["reshape", "reinterpret_view", "transpose_view"])
@pytest.mark.parametrize("valid_shape", ["runtime", "partial_source", (0, 0), (0, 8), (8, 0), (8, 8)])
@pytest.mark.parametrize("emit_tile_addr", [False, True])
@pytest.mark.parametrize("target", ["aic", "aiv"])
def test_tpop_view_initializes_dynamic_validity(view_op, valid_shape, emit_tile_addr, target):
    """PTOAS >= 0.74 initializes a view descriptor without allocating FIFO payload.

    Cover both pipe directions and the all-zero marker before replay lowering;
    static positive views still encode validity in their type.
    """
    span = ir.Span.unknown()
    rows = ir.Var("rows", ir.ScalarType(pl.INDEX), span)
    shape = [ir.ConstInt(16, pl.INDEX, span) for _ in range(2)]
    valid = (
        [rows, ir.ConstInt(8, pl.INDEX, span)]
        if valid_shape in ("runtime", "partial_source")
        else [ir.ConstInt(v, pl.INDEX, span) for v in valid_shape]
    )
    memory_space = ir.MemorySpace.Vec if target == "aic" else ir.MemorySpace.Mat
    # A static partial C2V pop first gets a logical treshape in the pipe emitter.
    # Later dynamic views must follow that alias back to the original TPOP root.
    source_valid = [ir.ConstInt(8, pl.INDEX, span)] * 2 if valid_shape == "partial_source" else valid
    source_type = ir.TileType(shape, pl.FP32, None, ir.TileView(valid_shape=source_valid), memory_space)
    result_type = ir.TileType(
        shape,
        pl.INT32 if view_op == "reinterpret_view" else pl.FP32,
        None,
        ir.TileView(valid_shape=list(reversed(valid)) if view_op == "transpose_view" else valid),
        memory_space,
    )
    source = ir.Var("popped", source_type, span)
    result = ir.Var("view", result_type, span)
    args = [source, ir.MakeTuple(shape, span)] if view_op == "reshape" else [source]
    body = ir.SeqStmts(
        [
            ir.AssignStmt(
                source, ir.Call(ir.Op(f"tile.tpop_from_{target}"), [], {"split": 0}, source_type, span), span
            ),
            ir.AssignStmt(result, ir.Call(ir.Op(f"tile.{view_op}"), args, {}, result_type, span), span),
        ],
        span,
    )
    function_type = ir.FunctionType.AIV if target == "aic" else ir.FunctionType.AIC
    function = ir.Function("consumer", [rows], [], body, span, function_type)
    program = ir.Program([function], "TpopView", span)
    mlir = PTOCodegen().generate(program, emit_tile_addr=emit_tile_addr)
    assert "pto.treshape" in mlir
    assert "pto.alloc_tile" not in mlir
    setters = [line for line in mlir.splitlines() if "pto.set_validshape" in line]
    if valid_shape == (8, 8):
        assert not setters, mlir
    else:
        assert len(setters) == 1, mlir
        # Initialize only the newly created view, never the source pop descriptor.
        views = [line for line in mlir.splitlines() if " = pto.treshape " in line]
        view_ssa = views[-1].split("=", 1)[0].strip()
        assert f"pto.set_validshape {view_ssa}," in setters[0], mlir


@pytest.mark.parametrize("program", [TpopReshapeView, TpopTransposeView])
@pytest.mark.parametrize("planner", list(passes.MemoryPlanner), ids=lambda planner: planner.name)
def test_tpop_view_replay_compiles(tmp_path, program, planner):
    """Replay initializes allocation-free views while preserving FIFO handshakes."""
    consumer = program.get_function("vector_consumer")
    assert consumer is not None
    replay_consumer = ir.Function(
        consumer.name,
        list(zip(consumer.params, consumer.param_directions)),
        consumer.return_types,
        consumer.body,
        consumer.span,
        consumer.func_type,
        attrs={**consumer.attrs, "dual_aiv_dispatch": True},
    )
    # Use a supported Acc -> Vec producer for native compilation. The older
    # text-only fixtures push a Mat tile, which PTOAS does not accept as C2V.
    shape = [dim.value for dim in consumer.params[0].type.shape]
    producer_program = pl.parse(f"""
@pl.program
class Producer:
    @pl.function(type=pl.FunctionType.AIC)
    def cube_producer(self):
        local = pl.reserve_buffer(name="v2c_slot_buffer", size=4096, base=4096)
        peer = pl.import_peer_buffer(name="c2v_slot_buffer", peer_func="vector_consumer")
        pl.aic_initialize_pipe(dir_mask=3, slot_size=1024, c2v_consumer_buf=peer, v2c_consumer_buf=local)
        received: pl.Tile[{shape}, pl.FP32, pl.MemorySpace.Mat] = pl.tpop_from_aiv(split=0)
        source: pl.Tile[{shape}, pl.FP32, pl.MemorySpace.Acc] = pl.tile.create(
            {shape}, dtype=pl.FP32, target_memory=pl.MemorySpace.Acc
        )
        pl.tpush_to_aiv(source, split=0)
        pl.tfree_to_aiv(received)
""")
    assert isinstance(producer_program, ir.Program)
    producer = producer_program.get_function("cube_producer")
    assert producer is not None
    functions = [replay_consumer, producer]
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(
            ir.Program(functions, program.name, program.span)
        )
    mlir = PTOCodegen().generate(optimized, emit_tile_addr=planner != passes.MemoryPlanner.PTOAS)
    body = _function_body(mlir, "vector_consumer")
    assert body.count("pto.tpop_from_aic") == 2, body
    assert body.count("pto.tfree_from_aic") == 2, body
    # Both lanes retain their views; only the replay views need runtime-zero metadata.
    view_count = 2 if program is TpopReshapeView else 1
    assert body.count("pto.treshape") == 2 * view_count, body
    assert body.count("pto.set_validshape") == view_count, body
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(mlir, "vector_consumer", str(tmp_path), memory_planner=planner)


@pytest.mark.parametrize(
    "expression", ["pl.reshape(popped, [128, 128])", "pl.tile.reinterpret_view(popped, pl.INT32)"]
)
@pytest.mark.parametrize("planner", list(passes.MemoryPlanner), ids=lambda planner: planner.name)
def test_tpop_replay_views_do_not_allocate_payload(tmp_path, expression, planner):
    """A 128 KiB ring leaves less than one 64 KiB payload in A2/A3 Vec memory."""
    program = pl.parse(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIV)
    def vector_consumer(self):
        pl.func_attr({{"dual_aiv_dispatch": True}})
        local = pl.reserve_buffer(name="c2v_slot_buffer", size=131072, base=0)
        peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="cube_producer")
        pl.aiv_initialize_pipe(dir_mask=3, slot_size=65536, slot_num=2,
                               c2v_consumer_buf=local, v2c_consumer_buf=peer)
        popped: pl.Tile[[64, 256], pl.FP32, pl.MemorySpace.Vec] = pl.tpop_from_aic(split=0)
        view = {expression}
        pl.tpush_to_aic(view, split=0)
        pl.tfree_to_aic(popped)

    @pl.function(type=pl.FunctionType.AIC)
    def cube_producer(self):
        local = pl.reserve_buffer(name="v2c_slot_buffer", size=131072, base=0)
        peer = pl.import_peer_buffer(name="c2v_slot_buffer", peer_func="vector_consumer")
        pl.aic_initialize_pipe(dir_mask=3, slot_size=65536, slot_num=2,
                               c2v_consumer_buf=peer, v2c_consumer_buf=local)
        source: pl.Tile[[64, 256], pl.FP32, pl.MemorySpace.Acc] = pl.tile.create(
            [64, 256], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc
        )
        pl.tpush_to_aiv(source, split=0)
""")
    assert isinstance(program, ir.Program)
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
    mlir = PTOCodegen().generate(optimized, emit_tile_addr=planner != passes.MemoryPlanner.PTOAS)
    consumer = _function_body(mlir, "vector_consumer")
    assert "pto.alloc_tile" not in consumer, consumer
    assert consumer.count("pto.treshape") == 2, consumer
    assert consumer.count("pto.set_validshape") == 1, consumer
    for operation in ("pto.tpop_from_aic", "pto.tpush_to_aic", "pto.tfree_from_aic"):
        assert consumer.count(operation) == 2, consumer
    if find_ptoas_binary() is not None:
        cpp = pto_backend._compile_pto_module(mlir, "vector_consumer", str(tmp_path), memory_planner=planner)
        # The backend must keep a distinct initialized replay descriptor that
        # aliases the popped storage, rather than silently losing the setter.
        aliases = re.findall(r"TRESHAPE\((\w+), (\w+)\);", cpp)
        assert aliases, cpp
        initialized = [(view, source) for view, source in aliases if f"{view}.SetValidShape(" in cpp]
        assert len(initialized) == 1, cpp
        view, source = initialized[0]
        assert view != source
        assert cpp.index(f"TRESHAPE({view}, {source});") < cpp.index(f"{view}.SetValidShape(")


def _gather_column_owner(body: str, height: int) -> str:
    """Only the native gather's destination operand should be a row view."""
    (gather,) = [line for line in body.splitlines() if "pto.tgather ins(" in line]
    assert "dtype=f32, rows=32, cols=32" in gather
    assert f"dtype=f32, rows=1, cols={height}," in gather
    (packed,) = re.findall(r"outs\((%[\w.$]+)", gather)
    (column,) = re.findall(rf"{re.escape(packed)} = pto.treshape (%[\w.$]+) ", body)
    alloc = next(line for line in body.splitlines() if f"{column} = pto.alloc_tile " in line)
    assert f"rows={height}, cols=1, v_row=?, v_col=?, blayout=col_major" in alloc
    assert body.index(alloc) < body.index(f"{packed} = pto.treshape") < body.index(gather)
    assert f"pto.set_validshape {packed}," not in body
    assert "pto.tmov " not in body
    assert "pto.tinsert " not in body
    return column


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
@pytest.mark.parametrize("buffer_ir", [True, False])
@pytest.mark.parametrize(
    ("height", "valid", "index_dtype"),
    [(32, 32, pl.INT32), (16, 8, pl.INT32), (16, 1, pl.INT64), (16, 7, pl.INDEX)],
)
def test_direct_c2v_column_codegen(
    tmp_path: Path, height: int, valid: int, index_dtype, planner: passes.MemoryPlanner, buffer_ir: bool
):
    """A single A5 column reader gathers directly from its live C2V slot (#3897)."""
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            a: pl.Tensor[[32, 32], pl.BF16],
            b: pl.Tensor[[32, 32], pl.BF16],
            scratch: pl.InOut[pl.Tensor[[32, 32], pl.FP32]],
            out: pl.Out[pl.Tensor[[valid, 1], pl.FP32]],
            row: pl.Scalar[index_dtype],
            col: pl.Scalar[index_dtype],
        ) -> tuple[pl.Tensor[[32, 32], pl.FP32], pl.Tensor[[valid, 1], pl.FP32]]:
            left = pl.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            right = pl.load(b, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            lhs = pl.move(left, target_memory=pl.Mem.Left)
            rhs = pl.move(right, target_memory=pl.Mem.Right)
            acc = pl.matmul(lhs, rhs)
            scratch = pl.store(acc, [0, 0], scratch)
            value = pl.load(scratch, [row, col], [height, 1], valid_shape=[valid, 1])
            result = pl.add(value, 1.0)
            out = pl.store(result, [0, 0], out)
            return scratch, out

    has_ptoas = find_ptoas_binary() is not None
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=buffer_ir):
        ir.compile(
            Program,
            output_dir=str(tmp_path),
            backend_type=BackendType.Ascend950,
            dump_passes=False,
            skip_ptoas=not has_ptoas,
        )
    mlir = (tmp_path / ("ptoas" if has_ptoas else "kernels") / "kernel.pto").read_text()
    body = _function_body(mlir, "kernel_aiv")
    column = _gather_column_owner(body, height)
    if valid < height:
        assert body.index("pto.tmins") < body.index("pto.tgather")
        setter = f"pto.set_validshape {column}, %c{valid}_index, %c1_index"
        assert body.index("pto.tgather") < body.index(setter)
    else:
        assert "pto.set_validshape" not in body
    if has_ptoas:
        # A row-major subview -> column-major TMOV can return correct numbers
        # even when its per-row vector loads and stores violate UB alignment.
        aiv = (tmp_path / "kernels" / "aiv" / "kernel_aiv.cpp").read_text()
        consumer = aiv.split("TPOP<", 1)[1]
        assert consumer.index("TGATHER(") < consumer.index("TFREE<")
        assert "TMOV(" not in consumer


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
@pytest.mark.parametrize("buffer_ir", [True, False])
@pytest.mark.parametrize("valid", [16, 8])
def test_direct_c2v_column_load_metadata(
    tmp_path: Path, planner: passes.MemoryPlanner, buffer_ir: bool, valid: int
):
    """A promoted load keeps its declared storage and accepts a later dynamic valid shape."""
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    # Only the addressed planner supports single-slot user bindings.
    binding = ""
    if planner == passes.MemoryPlanner.PYPTO:
        binding = (
            ': pl.Tile[[16, 1], pl.FP32, pl.MemRef("col_buf"), pl.Mem.Vec, '
            f"pl.TileView(valid_shape=[{valid}, 1])]"
        )
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[32, 32], pl.BF16], scratch: pl.InOut[pl.Tensor[[32, 32], pl.FP32]],
               out: pl.Out[pl.Tensor[[16, 1], pl.FP32]], rows: pl.Scalar[pl.INDEX]
               ) -> tuple[pl.Tensor[[32, 32], pl.FP32], pl.Tensor[[16, 1], pl.FP32]]:
        mat = pl.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        lhs = pl.move(mat, target_memory=pl.Mem.Left)
        rhs = pl.move(mat, target_memory=pl.Mem.Right)
        acc = pl.matmul(lhs, rhs)
        scratch = pl.store(acc, [0, 0], scratch)
        value{binding} = pl.load(scratch, [0, 7], [16, 1], valid_shape=[{valid}, 1])
        narrowed = pl.set_validshape(value, rows, 1)
        result = pl.add(narrowed, 1.0)
        out = pl.store(result, [0, 0], out)
        return scratch, out
""")
    has_ptoas = find_ptoas_binary() is not None
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=buffer_ir):
        ir.compile(
            program,
            output_dir=str(tmp_path),
            backend_type=BackendType.Ascend950,
            dump_passes=bool(binding),
            skip_ptoas=not has_ptoas,
        )
    mlir = (tmp_path / ("ptoas" if has_ptoas else "kernels") / "kernel.pto").read_text()
    body = _function_body(mlir, "kernel_aiv")
    column = _gather_column_owner(body, 16)
    assert body.index("pto.tgather") < body.index(f"pto.set_validshape {column}, %arg")
    if binding:
        (dump,) = (tmp_path / "passes_dump").glob("*_after_InitMemRef.py")
        owner = next(
            line for line in dump.read_text().splitlines() if line.strip().startswith(f"{column[1:]}:")
        )
        assert "pl.MemRef(col_buf," in owner
    if has_ptoas:
        aiv = (tmp_path / "kernels" / "aiv" / "kernel_aiv.cpp").read_text()
        (row,) = re.findall(r"TGATHER\((\w+),", aiv)
        (owner,) = re.findall(rf"TRESHAPE\({row}, (\w+)\);", aiv)
        assert aiv.index("TGATHER(") < aiv.index(f"{owner}.SetValidShape(")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
