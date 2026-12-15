# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Workspace injection and writeback contracts for cross-core pipes."""

import pypto.language as pl
import pytest
from pypto import backend, ir, passes
from pypto.backend import BackendType


@pytest.fixture(autouse=True)
def _setup_backend():
    """Configure Ascend910 backend before each test and reset afterward."""
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    yield
    backend.reset_for_testing()


def _run_inject(program: ir.Program) -> ir.Program:
    """Run injection on explicit, already split AIC/AIV programs and check the resulting ABI."""
    after = passes.inject_gm_pipe_buffer()(passes.convert_to_ssa()(program))
    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.SignatureContractValid)
    passes.verify_properties(props, after, "InjectGMPipeBuffer")
    return after


def test_inject_gm_pipe_buffer_is_no_op_on_non_gm_backend():
    """Ascend950 uses direct cross-core transport, so the pipe needs no GM parameter or allocation."""
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def cube_kernel(self):
            c2v_peer = pl.import_peer_buffer(name="c2v_slot_buffer", peer_func="vector_kernel")
            v2c_buf = pl.reserve_buffer(name="v2c_slot_buffer", size=32768, base=0x1000)
            pl.aic_initialize_pipe(c2v_peer, pl.const(0, pl.INT32), dir_mask=1, slot_size=8192, id=0)
            pl.aic_initialize_pipe(pl.const(0, pl.INT32), v2c_buf, dir_mask=2, slot_size=4096, id=1)

        @pl.function(type=pl.FunctionType.AIV)
        def vector_kernel(self):
            c2v_buf = pl.reserve_buffer(name="c2v_slot_buffer", size=65536, base=0x2000)
            v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="cube_kernel")
            pl.aiv_initialize_pipe(c2v_buf, pl.const(0, pl.INT32), dir_mask=1, slot_size=8192, id=0)
            pl.aiv_initialize_pipe(pl.const(0, pl.INT32), v2c_peer, dir_mask=2, slot_size=4096, id=1)

        @pl.function(type=pl.FunctionType.Group)
        def group_func(self):
            self.cube_kernel()
            self.vector_kernel()

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self):
            self.group_func()

    # The expected post-pass IR is exactly the SSA-converted input, unchanged.
    ssa = passes.convert_to_ssa()(Before)
    after = passes.inject_gm_pipe_buffer()(ssa)
    ir.assert_structural_equal(after, ssa)


@pytest.mark.parametrize("packed", [False, True], ids=["flat", "packed"])
def test_workspace_writeback_through_tuple_wrapper(packed):
    """A Group forwards two same-type outputs. A dependent Submit consumes the original task ID."""
    pair = "pl.Tuple" if packed else "tuple"
    before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self, state: pl.InOut[pl.Tensor[[1], pl.FP32]], out: pl.Out[pl.Tensor[[1], pl.FP32]]
    ) -> tuple[pl.Tensor[[1], pl.FP32], pl.Tensor[[1], pl.FP32]]:
        buf = pl.reserve_buffer(name="c2v", size=4096, base=0x1000)
        pl.aiv_initialize_pipe(buf, pl.const(0, pl.INT32), dir_mask=1, slot_size=512)
        return state, out

    @pl.function(type=pl.FunctionType.Group)
    def group(
        self, state: pl.InOut[pl.Tensor[[1], pl.FP32]], out: pl.Out[pl.Tensor[[1], pl.FP32]]
    ) -> {pair}[pl.Tensor[[1], pl.FP32], pl.Tensor[[1], pl.FP32]]:
        result = self.kernel(state, out)
        return result

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, state: pl.InOut[pl.Tensor[[1], pl.FP32]], out: pl.Out[pl.Tensor[[1], pl.FP32]]
    ) -> tuple[pl.Tensor[[1], pl.FP32], pl.Tensor[[1], pl.FP32]]:
        with pl.manual_scope():
            first = pl.submit(self.group, state, out)
            done = first[{1 if packed else 2}]
            second = pl.submit(self.group, state, out, deps=[done])
            {"pair = second[0]" if packed else ""}
            a = {"pair" if packed else "second"}[0]
            b = {"pair" if packed else "second"}[1]
        return a, b
""")
    after = _run_inject(before)
    ir.assert_structural_equal(passes.inject_gm_pipe_buffer()(after), after)
    expected = pl.parse_program(f"""
@pl.program
class Expected:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self, state: pl.InOut[pl.Tensor[[1], pl.FP32]], out: pl.Out[pl.Tensor[[1], pl.FP32]],
        scratch: pl.Out[pl.Tensor[[1], pl.FP32]]
    ) -> tuple[pl.Tensor[[1], pl.FP32], pl.Tensor[[1], pl.FP32], pl.Tensor[[1], pl.FP32]]:
        buf = pl.reserve_buffer(name="c2v", size=4096, base=0x1000)
        pl.aiv_initialize_pipe(buf, pl.const(0, pl.INT32), dir_mask=1, slot_size=512)
        return state, out, scratch

    @pl.function(type=pl.FunctionType.Group)
    def group(
        self, state: pl.InOut[pl.Tensor[[1], pl.FP32]], out: pl.Out[pl.Tensor[[1], pl.FP32]],
        scratch: pl.Out[pl.Tensor[[1], pl.FP32]]
    ) -> tuple[pl.Tensor[[1], pl.FP32], pl.Tensor[[1], pl.FP32], pl.Tensor[[1], pl.FP32]]:
        result = self.kernel(state, out, scratch)
        return result[0], result[1], scratch

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, state: pl.InOut[pl.Tensor[[1], pl.FP32]], out: pl.Out[pl.Tensor[[1], pl.FP32]]
    ) -> tuple[pl.Tensor[[1], pl.FP32], pl.Tensor[[1], pl.FP32]]:
        with pl.manual_scope():
            buf0 = pl.tensor.create([1], dtype=pl.FP32, layout=pl.TensorLayout.ND, manual_dep=True)
            first = pl.submit(self.group, state, out, buf0)
            done = first[3]
            buf1 = pl.tensor.create([1], dtype=pl.FP32, layout=pl.TensorLayout.ND, manual_dep=True)
            second = pl.submit(self.group, state, out, buf1, deps=[done])
            {"pair = (second[0], second[1])" if packed else ""}
            a = {"pair" if packed else "second"}[0]
            b = {"pair" if packed else "second"}[1]
        return a, b
""")
    ir.assert_structural_equal(after, passes.convert_to_ssa()(expected))


def test_workspace_only_writeback_preserves_empty_payload():
    """A packed empty tuple has no data slots, even when returned through a variable."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(self, x: pl.Tensor[[1], pl.FP32]) -> pl.Tuple[()]:
            buf = pl.reserve_buffer(name="c2v", size=4096, base=0x1000)
            pl.aiv_initialize_pipe(buf, pl.const(0, pl.INT32), dir_mask=1, slot_size=512)
            empty = ()
            return empty

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, x: pl.Tensor[[1], pl.FP32]):
            result = self.kernel(x)
            _alias = result
            with pl.manual_scope():
                launch = pl.submit(self.kernel, x)
                _payload = launch[0]
                done = launch[1]
                _fence = pl.system.task_dummy(deps=[done])

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(
            self, x: pl.Tensor[[1], pl.FP32], scratch: pl.Out[pl.Tensor[[1], pl.FP32]]
        ) -> pl.Tensor[[1], pl.FP32]:
            buf = pl.reserve_buffer(name="c2v", size=4096, base=0x1000)
            pl.aiv_initialize_pipe(buf, pl.const(0, pl.INT32), dir_mask=1, slot_size=512)
            _empty = ()
            return scratch

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, x: pl.Tensor[[1], pl.FP32]):
            buf0 = pl.tensor.create([1], dtype=pl.FP32, layout=pl.TensorLayout.ND, manual_dep=True)
            _result = self.kernel(x, buf0)
            _alias = ()
            with pl.manual_scope():
                buf1 = pl.tensor.create([1], dtype=pl.FP32, layout=pl.TensorLayout.ND, manual_dep=True)
                launch = pl.submit(self.kernel, x, buf1)
                _payload = ()
                done = launch[1]
                _fence = pl.system.task_dummy(deps=[done])

    ir.assert_structural_equal(_run_inject(Before), passes.convert_to_ssa()(Expected))


def test_empty_launch_directions_allow_inference_after_workspace_injection():
    """The low-level constructors accept explicit empty lists that the DSL normally omits."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(self, x: pl.Tensor[[1], pl.FP32]):
            buf = pl.reserve_buffer(name="c2v", size=4096, base=0x1000)
            pl.aiv_initialize_pipe(buf, pl.const(0, pl.INT32), dir_mask=1, slot_size=512)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, x: pl.Tensor[[1], pl.FP32]):
            self.kernel(x)
            with pl.manual_scope():
                _done = pl.submit(self.kernel, x)

    class EmptyDirections(ir.IRMutator):
        def visit_call(self, op):
            if isinstance(op.op, ir.GlobalVar):
                return ir.Call(op.op, op.args, op.kwargs, {"arg_directions": []}, op.type, op.span)
            return super().visit_call(op)

        def visit_submit(self, op):
            return ir.Submit(op.op, op.args, op.deps, op.kwargs, {"arg_directions": []}, op.type, op.span)

    ssa = passes.convert_to_ssa()(Before)
    after = passes.inject_gm_pipe_buffer()(EmptyDirections().visit_program(ssa))
    derive = passes.derive_call_directions()
    ir.assert_structural_equal(derive(after), derive(passes.inject_gm_pipe_buffer()(ssa)))


def test_gm_pipe_injection_handles_submit_launched_group():
    """Submit projects the original output and skips the workspace before the task ID."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV, attrs={"split": pl.SplitMode.UP_DOWN})
        def vector_producer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ):
            v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="cube_consumer")
            pl.aiv_initialize_pipe(dir_mask=2, slot_size=512, v2c_consumer_buf=v2c_peer)
            tile_a: pl.Tile[[16, 16], pl.FP16] = pl.load(a, [0, 0], [16, 16])
            pl.tpush_to_aic(tile_a, split=0)

        @pl.function(type=pl.FunctionType.AIC, attrs={"split": pl.SplitMode.UP_DOWN})
        def cube_consumer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            pipe_buf = pl.reserve_buffer(name="v2c_slot_buffer", size=4096, base=0x1000)
            pl.aic_initialize_pipe(dir_mask=2, slot_size=512, v2c_consumer_buf=pipe_buf)
            received: pl.Tile[[16, 16], pl.FP16, pl.MemorySpace.Mat] = pl.tpop_from_aiv(split=0)
            pl.tfree_to_aiv(received)
            updated: pl.Tensor[[16, 16], pl.FP16] = pl.store(received, [0, 0], out)
            return updated

        @pl.function(type=pl.FunctionType.Group)
        def group_func(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            updated = self.cube_consumer(a, out)
            self.vector_producer(a, out)
            return updated

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            with pl.manual_scope():
                updated, _tid = pl.submit(self.group_func, a, out)
            return updated

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIC, attrs={"split": pl.SplitMode.UP_DOWN})
        def cube_consumer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
            gm_pipe_buffer: pl.Out[pl.Tensor[[1], pl.FP32]],
        ) -> tuple[pl.Tensor[[16, 16], pl.FP16], pl.Tensor[[1], pl.FP32]]:
            pipe_buf = pl.reserve_buffer(name="v2c_slot_buffer", size=4096, base=0x1000)
            pl.aic_initialize_pipe(pl.const(0, pl.INT32), pipe_buf, dir_mask=2, slot_size=512)
            received: pl.Tile[[16, 16], pl.FP16, pl.MemorySpace.Mat] = pl.tpop_from_aiv(split=0)
            pl.tfree_to_aiv(received)
            updated: pl.Tensor[[16, 16], pl.FP16] = pl.store(received, [0, 0], out)
            return updated, gm_pipe_buffer

        @pl.function(type=pl.FunctionType.AIV, attrs={"split": pl.SplitMode.UP_DOWN})
        def vector_producer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
            gm_pipe_buffer: pl.Out[pl.Tensor[[1], pl.FP32]],
        ):
            v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="cube_consumer")
            pl.aiv_initialize_pipe(pl.const(0, pl.INT32), v2c_peer, dir_mask=2, slot_size=512)
            tile_a: pl.Tile[[16, 16], pl.FP16] = pl.load(a, [0, 0], [16, 16])
            pl.tpush_to_aic(tile_a, split=0)

        @pl.function(type=pl.FunctionType.Group)
        def group_func(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
            gm_pipe_buffer: pl.Out[pl.Tensor[[1], pl.FP32]],
        ) -> tuple[pl.Tensor[[16, 16], pl.FP16], pl.Tensor[[1], pl.FP32]]:
            updated_results = self.cube_consumer(a, out, gm_pipe_buffer)
            updated = updated_results[0]
            self.vector_producer(a, out, gm_pipe_buffer)
            return updated, gm_pipe_buffer

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            with pl.manual_scope():
                gm_pipe_buffer_0: pl.Tensor[[1], pl.FP32] = pl.tensor.create(
                    [1],
                    dtype=pl.FP32,
                    layout=pl.TensorLayout.ND,
                    manual_dep=True,
                )
                updated_results = pl.submit(self.group_func, a, out, gm_pipe_buffer_0)
                updated = updated_results[0]
                _tid = updated_results[2]
            return updated

    After = _run_inject(Before)
    ir.assert_structural_equal(After, Expected)


def test_gm_pipe_injection_preserves_split_mode_for_a2a3_cross_core_functions():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV, attrs={"split": pl.SplitMode.UP_DOWN})
        def vector_producer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ):
            v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="cube_consumer")
            pl.aiv_initialize_pipe(dir_mask=2, slot_size=512, v2c_consumer_buf=v2c_peer)
            tile_a: pl.Tile[[16, 16], pl.FP16] = pl.load(a, [0, 0], [16, 16])
            pl.tpush_to_aic(tile_a, split=0)

        @pl.function(type=pl.FunctionType.AIC, attrs={"split": pl.SplitMode.UP_DOWN})
        def cube_consumer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            pipe_buf = pl.reserve_buffer(name="v2c_slot_buffer", size=4096, base=0x1000)
            pl.aic_initialize_pipe(dir_mask=2, slot_size=512, v2c_consumer_buf=pipe_buf)
            received: pl.Tile[[16, 16], pl.FP16, pl.MemorySpace.Mat] = pl.tpop_from_aiv(split=0)
            pl.tfree_to_aiv(received)
            updated: pl.Tensor[[16, 16], pl.FP16] = pl.store(received, [0, 0], out)
            return updated

        @pl.function(type=pl.FunctionType.Group)
        def group_func(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            updated = self.cube_consumer(a, out)
            self.vector_producer(a, out)
            return updated

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            updated = self.group_func(a, out)
            return updated

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIC, attrs={"split": pl.SplitMode.UP_DOWN})
        def cube_consumer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
            gm_pipe_buffer: pl.Out[pl.Tensor[[1], pl.FP32]],
        ) -> tuple[pl.Tensor[[16, 16], pl.FP16], pl.Tensor[[1], pl.FP32]]:
            pipe_buf = pl.reserve_buffer(name="v2c_slot_buffer", size=4096, base=0x1000)
            pl.aic_initialize_pipe(pl.const(0, pl.INT32), pipe_buf, dir_mask=2, slot_size=512)
            received: pl.Tile[[16, 16], pl.FP16, pl.MemorySpace.Mat] = pl.tpop_from_aiv(split=0)
            pl.tfree_to_aiv(received)
            updated: pl.Tensor[[16, 16], pl.FP16] = pl.store(received, [0, 0], out)
            return updated, gm_pipe_buffer

        @pl.function(type=pl.FunctionType.AIV, attrs={"split": pl.SplitMode.UP_DOWN})
        def vector_producer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
            gm_pipe_buffer: pl.Out[pl.Tensor[[1], pl.FP32]],
        ):
            v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="cube_consumer")
            pl.aiv_initialize_pipe(pl.const(0, pl.INT32), v2c_peer, dir_mask=2, slot_size=512)
            tile_a: pl.Tile[[16, 16], pl.FP16] = pl.load(a, [0, 0], [16, 16])
            pl.tpush_to_aic(tile_a, split=0)

        @pl.function(type=pl.FunctionType.Group)
        def group_func(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
            gm_pipe_buffer: pl.Out[pl.Tensor[[1], pl.FP32]],
        ) -> tuple[pl.Tensor[[16, 16], pl.FP16], pl.Tensor[[1], pl.FP32]]:
            updated_results = self.cube_consumer(a, out, gm_pipe_buffer)
            updated = updated_results[0]
            self.vector_producer(a, out, gm_pipe_buffer)
            return updated, gm_pipe_buffer

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            gm_pipe_buffer_0: pl.Tensor[[1], pl.FP32] = pl.tensor.create(
                [1],
                dtype=pl.FP32,
                layout=pl.TensorLayout.ND,
                manual_dep=True,
            )
            updated_results = self.group_func(a, out, gm_pipe_buffer_0)
            updated = updated_results[0]
            return updated

    After = _run_inject(Before)
    ir.assert_structural_equal(After, Expected)


def test_gm_pipe_injection_sizes_multiple_single_direction_pipes():
    """InjectGMPipeBuffer keeps GM workspace sizing as a codegen concern."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def cube_kernel(self):
            c2v_peer = pl.import_peer_buffer(name="c2v_slot_buffer", peer_func="vector_kernel")
            v2c_buf = pl.reserve_buffer(name="v2c_slot_buffer", size=32768, base=0x1000)
            pl.aic_initialize_pipe(c2v_peer, pl.const(0, pl.INT32), dir_mask=1, slot_size=8192, id=0)
            pl.aic_initialize_pipe(pl.const(0, pl.INT32), v2c_buf, dir_mask=2, slot_size=4096, id=1)

        @pl.function(type=pl.FunctionType.AIV)
        def vector_kernel(self):
            c2v_buf = pl.reserve_buffer(name="c2v_slot_buffer", size=65536, base=0x2000)
            v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="cube_kernel")
            pl.aiv_initialize_pipe(c2v_buf, pl.const(0, pl.INT32), dir_mask=1, slot_size=8192, id=0)
            pl.aiv_initialize_pipe(pl.const(0, pl.INT32), v2c_peer, dir_mask=2, slot_size=4096, id=1)

        @pl.function(type=pl.FunctionType.Group)
        def group_func(self):
            self.cube_kernel()
            self.vector_kernel()

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self):
            self.group_func()

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIC)
        def cube_kernel(self, gm_pipe_buffer: pl.Out[pl.Tensor[[1], pl.FP32]]):
            c2v_peer = pl.import_peer_buffer(name="c2v_slot_buffer", peer_func="vector_kernel")
            v2c_buf = pl.reserve_buffer(name="v2c_slot_buffer", size=32768, base=0x1000)
            pl.aic_initialize_pipe(c2v_peer, pl.const(0, pl.INT32), dir_mask=1, slot_size=8192, id=0)
            pl.aic_initialize_pipe(pl.const(0, pl.INT32), v2c_buf, dir_mask=2, slot_size=4096, id=1)

        @pl.function(type=pl.FunctionType.AIV)
        def vector_kernel(self, gm_pipe_buffer: pl.Out[pl.Tensor[[1], pl.FP32]]):
            c2v_buf = pl.reserve_buffer(name="c2v_slot_buffer", size=65536, base=0x2000)
            v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="cube_kernel")
            pl.aiv_initialize_pipe(c2v_buf, pl.const(0, pl.INT32), dir_mask=1, slot_size=8192, id=0)
            pl.aiv_initialize_pipe(pl.const(0, pl.INT32), v2c_peer, dir_mask=2, slot_size=4096, id=1)

        @pl.function(type=pl.FunctionType.Group)
        def group_func(self, gm_pipe_buffer: pl.Out[pl.Tensor[[1], pl.FP32]]):
            self.cube_kernel(gm_pipe_buffer)
            self.vector_kernel(gm_pipe_buffer)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self):
            gm_pipe_buffer_0: pl.Tensor[[1], pl.FP32] = pl.tensor.create(
                [1],
                dtype=pl.FP32,
                layout=pl.TensorLayout.ND,
                manual_dep=True,
            )
            self.group_func(gm_pipe_buffer_0)

    After = _run_inject(Before)
    ir.assert_structural_equal(After, Expected)


def test_gm_pipe_injection_handles_nested_initialize_pipe_ops():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV, attrs={"split": pl.SplitMode.UP_DOWN})
        def vector_producer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ):
            v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="cube_consumer")
            if True:
                pl.aiv_initialize_pipe(dir_mask=2, slot_size=512, v2c_consumer_buf=v2c_peer)
            tile_a: pl.Tile[[16, 16], pl.FP16] = pl.load(a, [0, 0], [16, 16])
            pl.tpush_to_aic(tile_a, split=0)

        @pl.function(type=pl.FunctionType.AIC, attrs={"split": pl.SplitMode.UP_DOWN})
        def cube_consumer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            pipe_buf = pl.reserve_buffer(name="v2c_slot_buffer", size=4096, base=0x1000)
            if True:
                pl.aic_initialize_pipe(dir_mask=2, slot_size=512, v2c_consumer_buf=pipe_buf)
            received: pl.Tile[[16, 16], pl.FP16, pl.MemorySpace.Mat] = pl.tpop_from_aiv(split=0)
            pl.tfree_to_aiv(received)
            updated: pl.Tensor[[16, 16], pl.FP16] = pl.store(received, [0, 0], out)
            return updated

        @pl.function(type=pl.FunctionType.Group)
        def group_func(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            updated = self.cube_consumer(a, out)
            self.vector_producer(a, out)
            return updated

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            updated = self.group_func(a, out)
            return updated

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIC, attrs={"split": pl.SplitMode.UP_DOWN})
        def cube_consumer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
            gm_pipe_buffer: pl.Out[pl.Tensor[[1], pl.FP32]],
        ) -> tuple[pl.Tensor[[16, 16], pl.FP16], pl.Tensor[[1], pl.FP32]]:
            pipe_buf = pl.reserve_buffer(name="v2c_slot_buffer", size=4096, base=0x1000)
            if True:
                pl.aic_initialize_pipe(pl.const(0, pl.INT32), pipe_buf, dir_mask=2, slot_size=512)
            received: pl.Tile[[16, 16], pl.FP16, pl.MemorySpace.Mat] = pl.tpop_from_aiv(split=0)
            pl.tfree_to_aiv(received)
            updated: pl.Tensor[[16, 16], pl.FP16] = pl.store(received, [0, 0], out)
            return updated, gm_pipe_buffer

        @pl.function(type=pl.FunctionType.AIV, attrs={"split": pl.SplitMode.UP_DOWN})
        def vector_producer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
            gm_pipe_buffer: pl.Out[pl.Tensor[[1], pl.FP32]],
        ):
            v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="cube_consumer")
            if True:
                pl.aiv_initialize_pipe(pl.const(0, pl.INT32), v2c_peer, dir_mask=2, slot_size=512)
            tile_a: pl.Tile[[16, 16], pl.FP16] = pl.load(a, [0, 0], [16, 16])
            pl.tpush_to_aic(tile_a, split=0)

        @pl.function(type=pl.FunctionType.Group)
        def group_func(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
            gm_pipe_buffer: pl.Out[pl.Tensor[[1], pl.FP32]],
        ) -> tuple[pl.Tensor[[16, 16], pl.FP16], pl.Tensor[[1], pl.FP32]]:
            updated_results = self.cube_consumer(a, out, gm_pipe_buffer)
            updated = updated_results[0]
            self.vector_producer(a, out, gm_pipe_buffer)
            return updated, gm_pipe_buffer

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            gm_pipe_buffer_0: pl.Tensor[[1], pl.FP32] = pl.tensor.create(
                [1],
                dtype=pl.FP32,
                layout=pl.TensorLayout.ND,
                manual_dep=True,
            )
            updated_results = self.group_func(a, out, gm_pipe_buffer_0)
            updated = updated_results[0]
            return updated

    # NOTE: This Before intentionally places aic/aiv_initialize_pipe inside an
    # `if True:` block (non-dominating) to exercise the pass on nested init_pipe
    # ops. The MixedKernelExpanded property verifier rejects this as invalid
    # input, so this test keeps a local VerificationLevel.NONE wrapper rather
    # than going through the full-verification _run_inject path.
    with passes.PassContext([], ir.VerificationLevel.NONE):
        After = passes.inject_gm_pipe_buffer()(passes.convert_to_ssa()(Before))
    ir.assert_structural_equal(After, Expected)


def test_gm_pipe_buffer_per_call_allocation():
    """Independent calls must not share a GM buffer across scopes or concurrent launches."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV, attrs={"split": pl.SplitMode.UP_DOWN})
        def vector_producer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ):
            v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="cube_consumer")
            pl.aiv_initialize_pipe(dir_mask=2, slot_size=512, v2c_consumer_buf=v2c_peer)
            tile_a: pl.Tile[[16, 16], pl.FP16] = pl.load(a, [0, 0], [16, 16])
            pl.tpush_to_aic(tile_a, split=0)

        @pl.function(type=pl.FunctionType.AIC, attrs={"split": pl.SplitMode.UP_DOWN})
        def cube_consumer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            pipe_buf = pl.reserve_buffer(name="v2c_slot_buffer", size=4096, base=0x1000)
            pl.aic_initialize_pipe(dir_mask=2, slot_size=512, v2c_consumer_buf=pipe_buf)
            received: pl.Tile[[16, 16], pl.FP16, pl.MemorySpace.Mat] = pl.tpop_from_aiv(split=0)
            pl.tfree_to_aiv(received)
            updated: pl.Tensor[[16, 16], pl.FP16] = pl.store(received, [0, 0], out)
            return updated

        @pl.function(type=pl.FunctionType.Group)
        def group_func(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            updated = self.cube_consumer(a, out)
            self.vector_producer(a, out)
            return updated

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            out = self.group_func(a, out)
            out = self.group_func(a, out)
            return out

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIC, attrs={"split": pl.SplitMode.UP_DOWN})
        def cube_consumer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
            gm_pipe_buffer: pl.Out[pl.Tensor[[1], pl.FP32]],
        ) -> tuple[pl.Tensor[[16, 16], pl.FP16], pl.Tensor[[1], pl.FP32]]:
            pipe_buf = pl.reserve_buffer(name="v2c_slot_buffer", size=4096, base=0x1000)
            pl.aic_initialize_pipe(pl.const(0, pl.INT32), pipe_buf, dir_mask=2, slot_size=512)
            received: pl.Tile[[16, 16], pl.FP16, pl.MemorySpace.Mat] = pl.tpop_from_aiv(split=0)
            pl.tfree_to_aiv(received)
            updated: pl.Tensor[[16, 16], pl.FP16] = pl.store(received, [0, 0], out)
            return updated, gm_pipe_buffer

        @pl.function(type=pl.FunctionType.AIV, attrs={"split": pl.SplitMode.UP_DOWN})
        def vector_producer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
            gm_pipe_buffer: pl.Out[pl.Tensor[[1], pl.FP32]],
        ):
            v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="cube_consumer")
            pl.aiv_initialize_pipe(pl.const(0, pl.INT32), v2c_peer, dir_mask=2, slot_size=512)
            tile_a: pl.Tile[[16, 16], pl.FP16] = pl.load(a, [0, 0], [16, 16])
            pl.tpush_to_aic(tile_a, split=0)

        @pl.function(type=pl.FunctionType.Group)
        def group_func(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
            gm_pipe_buffer: pl.Out[pl.Tensor[[1], pl.FP32]],
        ) -> tuple[pl.Tensor[[16, 16], pl.FP16], pl.Tensor[[1], pl.FP32]]:
            updated_results = self.cube_consumer(a, out, gm_pipe_buffer)
            updated = updated_results[0]
            self.vector_producer(a, out, gm_pipe_buffer)
            return updated, gm_pipe_buffer

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            gm_pipe_buffer_0: pl.Tensor[[1], pl.FP32] = pl.tensor.create(
                [1],
                dtype=pl.FP32,
                layout=pl.TensorLayout.ND,
                manual_dep=True,
            )
            out_1_results = self.group_func(a, out, gm_pipe_buffer_0)
            out_1 = out_1_results[0]
            gm_pipe_buffer_1: pl.Tensor[[1], pl.FP32] = pl.tensor.create(
                [1],
                dtype=pl.FP32,
                layout=pl.TensorLayout.ND,
                manual_dep=True,
            )
            out_2_results = self.group_func(a, out_1, gm_pipe_buffer_1)
            out_2 = out_2_results[0]
            return out_2

    After = _run_inject(Before)
    ir.assert_structural_equal(After, Expected)


def test_gm_pipe_buffer_per_call_inside_for_loop():
    """Per-call gm_pipe_buffer must also work inside for-loops."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV, attrs={"split": pl.SplitMode.UP_DOWN})
        def vector_producer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ):
            v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="cube_consumer")
            pl.aiv_initialize_pipe(dir_mask=2, slot_size=512, v2c_consumer_buf=v2c_peer)
            tile_a: pl.Tile[[16, 16], pl.FP16] = pl.load(a, [0, 0], [16, 16])
            pl.tpush_to_aic(tile_a, split=0)

        @pl.function(type=pl.FunctionType.AIC, attrs={"split": pl.SplitMode.UP_DOWN})
        def cube_consumer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            pipe_buf = pl.reserve_buffer(name="v2c_slot_buffer", size=4096, base=0x1000)
            pl.aic_initialize_pipe(dir_mask=2, slot_size=512, v2c_consumer_buf=pipe_buf)
            received: pl.Tile[[16, 16], pl.FP16, pl.MemorySpace.Mat] = pl.tpop_from_aiv(split=0)
            pl.tfree_to_aiv(received)
            updated: pl.Tensor[[16, 16], pl.FP16] = pl.store(received, [0, 0], out)
            return updated

        @pl.function(type=pl.FunctionType.Group)
        def group_func(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            updated = self.cube_consumer(a, out)
            self.vector_producer(a, out)
            return updated

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            for b in pl.range(4):
                out = self.group_func(a, out)
            return out

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIC, attrs={"split": pl.SplitMode.UP_DOWN})
        def cube_consumer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
            gm_pipe_buffer: pl.Out[pl.Tensor[[1], pl.FP32]],
        ) -> tuple[pl.Tensor[[16, 16], pl.FP16], pl.Tensor[[1], pl.FP32]]:
            pipe_buf = pl.reserve_buffer(name="v2c_slot_buffer", size=4096, base=0x1000)
            pl.aic_initialize_pipe(pl.const(0, pl.INT32), pipe_buf, dir_mask=2, slot_size=512)
            received: pl.Tile[[16, 16], pl.FP16, pl.MemorySpace.Mat] = pl.tpop_from_aiv(split=0)
            pl.tfree_to_aiv(received)
            updated: pl.Tensor[[16, 16], pl.FP16] = pl.store(received, [0, 0], out)
            return updated, gm_pipe_buffer

        @pl.function(type=pl.FunctionType.AIV, attrs={"split": pl.SplitMode.UP_DOWN})
        def vector_producer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
            gm_pipe_buffer: pl.Out[pl.Tensor[[1], pl.FP32]],
        ):
            v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="cube_consumer")
            pl.aiv_initialize_pipe(pl.const(0, pl.INT32), v2c_peer, dir_mask=2, slot_size=512)
            tile_a: pl.Tile[[16, 16], pl.FP16] = pl.load(a, [0, 0], [16, 16])
            pl.tpush_to_aic(tile_a, split=0)

        @pl.function(type=pl.FunctionType.Group)
        def group_func(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
            gm_pipe_buffer: pl.Out[pl.Tensor[[1], pl.FP32]],
        ) -> tuple[pl.Tensor[[16, 16], pl.FP16], pl.Tensor[[1], pl.FP32]]:
            updated_results = self.cube_consumer(a, out, gm_pipe_buffer)
            updated = updated_results[0]
            self.vector_producer(a, out, gm_pipe_buffer)
            return updated, gm_pipe_buffer

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            for b, (out_iter,) in pl.range(4, init_values=(out,)):
                gm_pipe_buffer_0: pl.Tensor[[1], pl.FP32] = pl.tensor.create(
                    [1],
                    dtype=pl.FP32,
                    layout=pl.TensorLayout.ND,
                    manual_dep=True,
                )
                out_new_results = self.group_func(a, out_iter, gm_pipe_buffer_0)
                out_new = out_new_results[0]
                out_yield: pl.Tensor[[16, 16], pl.FP16] = pl.yield_(out_new)
            return out_yield

    After = _run_inject(Before)
    ir.assert_structural_equal(After, Expected)


def test_gm_pipe_buffer_per_submit_inside_manual_scope():
    """Per-submit gm_pipe_buffer must preserve Submit and append the buffer arg."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV, attrs={"split": pl.SplitMode.UP_DOWN})
        def vector_producer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ):
            v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="cube_consumer")
            pl.aiv_initialize_pipe(dir_mask=2, slot_size=512, v2c_consumer_buf=v2c_peer)
            tile_a: pl.Tile[[16, 16], pl.FP16] = pl.load(a, [0, 0], [16, 16])
            pl.tpush_to_aic(tile_a, split=0)

        @pl.function(type=pl.FunctionType.AIC, attrs={"split": pl.SplitMode.UP_DOWN})
        def cube_consumer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            pipe_buf = pl.reserve_buffer(name="v2c_slot_buffer", size=4096, base=0x1000)
            pl.aic_initialize_pipe(dir_mask=2, slot_size=512, v2c_consumer_buf=pipe_buf)
            received: pl.Tile[[16, 16], pl.FP16, pl.MemorySpace.Mat] = pl.tpop_from_aiv(split=0)
            pl.tfree_to_aiv(received)
            updated: pl.Tensor[[16, 16], pl.FP16] = pl.store(received, [0, 0], out)
            return updated

        @pl.function(type=pl.FunctionType.Group)
        def group_func(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            updated = self.cube_consumer(a, out)
            self.vector_producer(a, out)
            return updated

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            with pl.manual_scope():
                out, _tid = pl.submit(self.group_func, a, out)
            return out

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIC, attrs={"split": pl.SplitMode.UP_DOWN})
        def cube_consumer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
            gm_pipe_buffer: pl.Out[pl.Tensor[[1], pl.FP32]],
        ) -> tuple[pl.Tensor[[16, 16], pl.FP16], pl.Tensor[[1], pl.FP32]]:
            pipe_buf = pl.reserve_buffer(name="v2c_slot_buffer", size=4096, base=0x1000)
            pl.aic_initialize_pipe(pl.const(0, pl.INT32), pipe_buf, dir_mask=2, slot_size=512)
            received: pl.Tile[[16, 16], pl.FP16, pl.MemorySpace.Mat] = pl.tpop_from_aiv(split=0)
            pl.tfree_to_aiv(received)
            updated: pl.Tensor[[16, 16], pl.FP16] = pl.store(received, [0, 0], out)
            return updated, gm_pipe_buffer

        @pl.function(type=pl.FunctionType.AIV, attrs={"split": pl.SplitMode.UP_DOWN})
        def vector_producer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
            gm_pipe_buffer: pl.Out[pl.Tensor[[1], pl.FP32]],
        ):
            v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="cube_consumer")
            pl.aiv_initialize_pipe(pl.const(0, pl.INT32), v2c_peer, dir_mask=2, slot_size=512)
            tile_a: pl.Tile[[16, 16], pl.FP16] = pl.load(a, [0, 0], [16, 16])
            pl.tpush_to_aic(tile_a, split=0)

        @pl.function(type=pl.FunctionType.Group)
        def group_func(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
            gm_pipe_buffer: pl.Out[pl.Tensor[[1], pl.FP32]],
        ) -> tuple[pl.Tensor[[16, 16], pl.FP16], pl.Tensor[[1], pl.FP32]]:
            updated_results = self.cube_consumer(a, out, gm_pipe_buffer)
            updated = updated_results[0]
            self.vector_producer(a, out, gm_pipe_buffer)
            return updated, gm_pipe_buffer

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out__ssa_v0: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            with pl.manual_scope():
                gm_pipe_buffer_0: pl.Tensor[[1], pl.FP32] = pl.tensor.create(
                    [1],
                    dtype=pl.FP32,
                    layout=pl.TensorLayout.ND,
                    manual_dep=True,
                )
                out__ssa_v1_results = pl.submit(self.group_func, a, out__ssa_v0, gm_pipe_buffer_0)
                out__ssa_v1 = out__ssa_v1_results[0]
                _tid = out__ssa_v1_results[2]
            return out__ssa_v1

    After = _run_inject(Before)
    ir.assert_structural_equal(After, Expected)


def test_gm_pipe_buffer_param_direction_is_out():
    """Structural comparison checks that every injected parameter is Out."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV, attrs={"split": pl.SplitMode.UP_DOWN})
        def vector_producer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ):
            v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="cube_consumer")
            pl.aiv_initialize_pipe(dir_mask=2, slot_size=512, v2c_consumer_buf=v2c_peer)
            tile_a: pl.Tile[[16, 16], pl.FP16] = pl.load(a, [0, 0], [16, 16])
            pl.tpush_to_aic(tile_a, split=0)

        @pl.function(type=pl.FunctionType.AIC, attrs={"split": pl.SplitMode.UP_DOWN})
        def cube_consumer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            pipe_buf = pl.reserve_buffer(name="v2c_slot_buffer", size=4096, base=0x1000)
            pl.aic_initialize_pipe(dir_mask=2, slot_size=512, v2c_consumer_buf=pipe_buf)
            received: pl.Tile[[16, 16], pl.FP16, pl.MemorySpace.Mat] = pl.tpop_from_aiv(split=0)
            pl.tfree_to_aiv(received)
            updated: pl.Tensor[[16, 16], pl.FP16] = pl.store(received, [0, 0], out)
            return updated

        @pl.function(type=pl.FunctionType.Group)
        def group_func(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            updated = self.cube_consumer(a, out)
            self.vector_producer(a, out)
            return updated

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            updated = self.group_func(a, out)
            return updated

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIC, attrs={"split": pl.SplitMode.UP_DOWN})
        def cube_consumer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
            gm_pipe_buffer: pl.Out[pl.Tensor[[1], pl.FP32]],
        ) -> tuple[pl.Tensor[[16, 16], pl.FP16], pl.Tensor[[1], pl.FP32]]:
            pipe_buf = pl.reserve_buffer(name="v2c_slot_buffer", size=4096, base=0x1000)
            pl.aic_initialize_pipe(pl.const(0, pl.INT32), pipe_buf, dir_mask=2, slot_size=512)
            received: pl.Tile[[16, 16], pl.FP16, pl.MemorySpace.Mat] = pl.tpop_from_aiv(split=0)
            pl.tfree_to_aiv(received)
            updated: pl.Tensor[[16, 16], pl.FP16] = pl.store(received, [0, 0], out)
            return updated, gm_pipe_buffer

        @pl.function(type=pl.FunctionType.AIV, attrs={"split": pl.SplitMode.UP_DOWN})
        def vector_producer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
            gm_pipe_buffer: pl.Out[pl.Tensor[[1], pl.FP32]],
        ):
            v2c_peer = pl.import_peer_buffer(name="v2c_slot_buffer", peer_func="cube_consumer")
            pl.aiv_initialize_pipe(pl.const(0, pl.INT32), v2c_peer, dir_mask=2, slot_size=512)
            tile_a: pl.Tile[[16, 16], pl.FP16] = pl.load(a, [0, 0], [16, 16])
            pl.tpush_to_aic(tile_a, split=0)

        @pl.function(type=pl.FunctionType.Group)
        def group_func(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
            gm_pipe_buffer: pl.Out[pl.Tensor[[1], pl.FP32]],
        ) -> tuple[pl.Tensor[[16, 16], pl.FP16], pl.Tensor[[1], pl.FP32]]:
            updated_results = self.cube_consumer(a, out, gm_pipe_buffer)
            updated = updated_results[0]
            self.vector_producer(a, out, gm_pipe_buffer)
            return updated, gm_pipe_buffer

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ) -> pl.Tensor[[16, 16], pl.FP16]:
            gm_pipe_buffer_0: pl.Tensor[[1], pl.FP32] = pl.tensor.create(
                [1],
                dtype=pl.FP32,
                layout=pl.TensorLayout.ND,
                manual_dep=True,
            )
            updated_results = self.group_func(a, out, gm_pipe_buffer_0)
            updated = updated_results[0]
            return updated

    After = _run_inject(Before)
    ir.assert_structural_equal(After, Expected)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
