# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""PTO codegen tests for distributed N6 ops.

Covers the InCore PTO codegen for ``pld.tile.remote_load``,
``pld.system.notify``, ``pld.system.wait`` and ``pld.system.defer_wait``:

- MaterializeDistTensorCtx adds one explicit CommContext IR parameter per
  ``DistributedTensor`` IR param; PTO codegen lowers each one to
  ``!pto.ptr<i64>``.
- Peer addressing is emitted **inline** in the caller's own ``func.func``:
  the CommContext reads plus the byte→element division that yield the
  delta between the local rank's window slice and the peer's slice, then
  ``pto.addptr`` + ``pto.make_tensor_view``. There is no module-level
  ``@CommRemoteOffset_<dtype>`` helper and no ``func.call`` — a mixed
  cube+vector kernel group is one MLIR module holding both the AIC and
  the AIV function, and a helper carrying no ``pto.kernel_kind`` strands
  its value-returning ``return`` outside PTOAS's ``__DAV_VEC__`` section
  guard, breaking the cube compile.
- ``pto.addptr`` and ``pto.make_tensor_view`` MUST live at the call site
  regardless: PTOAS verifies per-function that ``addptr`` directly feeds
  ``make_tensor_view`` / ``initialize_l2g2l_pipe(gm_addr)`` /
  ``load|store``, AND ``make_tensor_view`` lowers to a strided
  memref whose layout cannot be encoded in a ``!pto.tensor_view<…>``
  return type — so the view could not be returned across a func boundary
  either.
- The inline arithmetic's byte-offset literals are pinned to the constants
  in ``include/pypto/codegen/distributed/comm_layout.h``.
- ``pto.tload`` (remote_load), ``pto.comm.tnotify`` (notify) and
  ``pto.comm.twait`` (wait) consume the partition views with the PTOAS
  attribute spellings (``notifyOp = #pto<notify_op …>`` and
  ``cmp = #pto<wait_cmp …>``).
"""

import os
import re

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from _pto_loc_common import strip_loc
from pypto import DataType, Error, backend, codegen, ir, passes
from pypto.backend import BackendType
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend.pto_backend import generate
from pypto.ir.builder import IRBuilder
from pypto.ir.instruments import make_roundtrip_instrument
from pypto.ir.op import tile as tile_ops
from pypto.ir.op.distributed import system_ops as dist_system
from pypto.ir.op.distributed import tile_ops as dist_tile_ops
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.pypto_core import passes as _core_passes


@pytest.fixture(autouse=True)
def _setup_backend():
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    yield
    backend.reset_for_testing()


def _generate_mlir(program_cls) -> str:
    pm = PassManager.get_strategy(OptimizationStrategy.Default)
    optimized = pm.run_passes(program_cls)
    return codegen.PTOCodegen().generate(optimized)


def _generate_mlir_a5(program_cls) -> str:
    """Generate PTO MLIR with the A5 backend, the only target with URMA."""
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    try:
        return _generate_mlir(program_cls)
    finally:
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)


def _generate_outlined_waiter_mlir(program_cls) -> str:
    """Run production waiter outlining before the fully instrumented pipeline.

    Default orders hierarchy outlining before InCore outlining.  These focused
    fixtures have no outer hierarchy, so a verification instrument would inspect
    the still-nested distributed op too early.  Production programs reach the
    same state after their enclosing hierarchy is outlined; make that validated
    waiter + orchestration call-site state explicit here.
    """
    outlined = passes.outline_incore_scopes()(passes.convert_to_ssa()(program_cls))
    pm = PassManager.get_strategy(OptimizationStrategy.Default)
    optimized = pm.run_passes(outlined)
    incore = [
        func
        for func in optimized.functions.values()
        if func.func_type not in (pl.FunctionType.Orchestration, pl.FunctionType.Group)
    ]
    assert len(incore) == 1, f"expected one waiter kernel, got {[func.name for func in incore]}"
    return codegen.PTOCodegen().generate(ir.Program(incore, incore[0].name, optimized.span))


def test_ctx_arg_materialized_per_distributed_tensor():
    """One explicit ``!pto.ptr<i64>`` arg is emitted per DistributedTensor param."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            data: pld.DistributedTensor[[16, 64], pl.FP16],
            signal: pld.DistributedTensor[[16, 16], pl.INT32],
            out: pl.Tensor[[16, 32], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            # Touch both DistributedTensor params so neither is DCE'd.
            t = pld.tile.remote_load(data, peer=peer, offsets=[0, 0], shape=[16, 32])
            pl.store(t, [0, 0], out)
            pld.system.wait(signal, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Eq)

    mlir = _generate_mlir(P)
    # Function header has 6 args: 3 tensors (data, signal, out) + 1 scalar
    # (peer) + 2 ctx ptrs (one per DistributedTensor).
    header = next(line for line in mlir.splitlines() if "func.func @kernel" in line)
    assert header.count("%arg") == 6, header
    # Args after user scalars are the explicit ctx ptrs materialized in IR.
    assert "%arg4: !pto.ptr<i64>" in header, header
    assert "%arg5: !pto.ptr<i64>" in header, header
    # The CtxArg type only appears in the func header at this point (later
    # body uses bind to %argK references). Two DistributedTensors → two ptr
    # declarations.
    assert header.count("!pto.ptr<i64>") == 2, header


def test_defer_wait_registers_strided_counter_without_blocking_twait():
    """defer_wait forwards AsyncCtx ABI data and the exact logical element offset."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            signal: pld.DistributedTensor[
                [4, 8],
                pl.INT32,
                pl.TensorView(stride=[16, 1], layout=pl.TensorLayout.ND),
            ],
            row: pl.Scalar[pl.INT32],
            expected: pl.Scalar[pl.INT32],
        ):
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="kernel"):
                pld.system.defer_wait(
                    signal,
                    offsets=[row, 2],
                    expected=expected,
                    cmp=pld.WaitCmp.Ge,
                )

    mlir = _generate_outlined_waiter_mlir(P)
    funcs = _split_module(mlir)
    kernel = funcs["kernel"]
    header = kernel.splitlines()[0]

    assert "%__pypto_deferred_raw_args: !pto.ptr<i64>" in header, header
    assert "pto.comm.twait" not in kernel
    assert "arith.muli" in kernel
    assert "%c16_index" in kernel
    assert kernel.count("arith.cmpi slt") == 2
    assert kernel.count("arith.cmpi sge") == 2
    assert "arith.select" in kernel
    assert "%cn1_index" in kernel
    assert "arith.index_cast" in kernel and "index to i64" in kernel
    assert "arith.extsi" in kernel and ": i32 to i64" in kernel
    assert ("func.call @pypto_register_counter_completion(%__pypto_deferred_raw_args, %arg0, ") in kernel
    assert ") : (!pto.ptr<i64>, !pto.ptr<i32>, i64, i64) -> ()" in kernel
    assert (
        mlir.count(
            "func.func private @pypto_register_counter_completion(!pto.ptr<i64>, !pto.ptr<i32>, i64, i64)"
        )
        == 1
    )


def test_defer_wait_rejects_kernel_name_reserved_for_runtime_adapter():
    """Fail before emitting two MLIR functions with the same adapter symbol."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, signal: pld.DistributedTensor[[1], pl.INT32]):
            with pl.at(
                level=pl.Level.CORE_GROUP,
                name_hint="pypto_register_counter_completion",
            ):
                pld.system.defer_wait(
                    signal,
                    offsets=[0],
                    expected=1,
                    cmp=pld.WaitCmp.Ge,
                )

    with pytest.raises(ValueError, match="reserved for PyPTO's deferred-completion runtime adapter"):
        _generate_outlined_waiter_mlir(P)


def test_defer_wait_preserves_wide_dynamic_expected_for_runtime_range_check():
    """A dynamic i64 expected value reaches the checked adapter without truncation."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            signal: pld.DistributedTensor[[8], pl.INT32],
            expected: pl.Scalar[pl.INT64],
        ):
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="kernel"):
                pld.system.defer_wait(signal, offsets=[0], expected=expected, cmp=pld.WaitCmp.Ge)

    kernel = _split_module(_generate_outlined_waiter_mlir(P))["kernel"]
    assert "arith.trunci" not in kernel
    assert re.search(
        r"func\.call @pypto_register_counter_completion\("
        r"%__pypto_deferred_raw_args, %arg0, %[A-Za-z0-9_.$]+, %arg1\)",
        kernel,
    )


def test_defer_wait_zero_extends_unsigned_offset_before_index_cast():
    """Unsigned coordinates keep their value when the source high bit is set."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            signal: pld.DistributedTensor[[256], pl.INT32],
            offset: pl.Scalar[pl.UINT8],
        ):
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="kernel"):
                pld.system.defer_wait(
                    signal,
                    offsets=[offset],
                    expected=1,
                    cmp=pld.WaitCmp.Ge,
                )

    mlir = _generate_outlined_waiter_mlir(P)
    kernel = _split_module(mlir)["kernel"]
    assert "builtin.unrealized_conversion_cast" in kernel
    assert ": ui8 to i8" in kernel
    assert "arith.extui" in kernel and ": i8 to i64" in kernel
    assert "arith.index_cast" in kernel and ": i64 to index" in kernel
    assert "arith.index_cast" not in kernel.split(": ui8 to i8", 1)[0]


def test_defer_wait_zero_extends_unsigned_expected_before_runtime_range_check():
    """UINT32 values above INT32_MAX must not wrap negative before the adapter."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            signal: pld.DistributedTensor[[8], pl.INT32],
            expected: pl.Scalar[pl.UINT32],
        ):
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="kernel"):
                pld.system.defer_wait(signal, offsets=[0], expected=expected, cmp=pld.WaitCmp.Ge)

    kernel = _split_module(_generate_outlined_waiter_mlir(P))["kernel"]
    assert "builtin.unrealized_conversion_cast" in kernel and ": ui32 to i32" in kernel
    assert "arith.extui" in kernel and ": i32 to i64" in kernel
    assert "arith.trunci" not in kernel


def test_defer_wait_guards_dynamic_offsets_against_runtime_valid_shape():
    """Each dynamic coordinate is checked against zero and the logical valid extent."""
    valid_rows = pl.dynamic("DEFER_VALID_ROWS")

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            signal: pld.DistributedTensor[
                [8, 4],
                pl.INT32,
                pl.TensorView(
                    valid_shape=[valid_rows, 4],
                    stride=[4, 1],
                    layout=pl.TensorLayout.ND,
                ),
            ],
            row: pl.Scalar[pl.INT32],
        ):
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="kernel"):
                pld.system.defer_wait(signal, offsets=[row, 0], expected=1, cmp=pld.WaitCmp.Ge)

    # A type-only DynVar currently has no module-level declaration in printed
    # IR, so use the normal structural verifier without RoundtripInstrument.
    ctx = _core_passes.PassContext(
        [_core_passes.VerificationInstrument(_core_passes.VerificationMode.BEFORE_AND_AFTER)]
    )
    with ctx:
        kernel = _split_module(_generate_outlined_waiter_mlir(P))["kernel"]
    assert re.search(r"arith\.cmpi slt, %[A-Za-z0-9_.$]+, %c0_index : index", kernel)
    # The type-only valid_shape symbol is materialized as a dynamic index
    # parameter; the upper-bound check must use it instead of physical shape 8.
    assert re.search(r"arith\.cmpi sge, %[A-Za-z0-9_.$]+, %arg1 : index", kernel)
    assert "arith.select" in kernel and "%cn1_index" in kernel


def test_defer_wait_rejects_slice_alias_without_encoded_logical_origin():
    """A slice must not silently register an address relative to its parent base."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, signal: pld.DistributedTensor[[8], pl.INT32]):
            pl.func_attr({"deferred_completion_waiter": True})
            sub = pl.tensor.slice(signal, [4], [2])
            pld.system.defer_wait(sub, offsets=[0], expected=1, cmp=pld.WaitCmp.Ge)

    # ConvertTensorToTileOps turns the sliced alias into a Tile. Disable the
    # print/parse round-trip instrument to verify the pass itself fails closed
    # while rebuilding the op, before malformed IR can reach PTO lowering.
    ctx = _core_passes.PassContext(
        [_core_passes.VerificationInstrument(_core_passes.VerificationMode.BEFORE_AND_AFTER)]
    )
    with ctx, pytest.raises(ValueError, match=r"signal must be a DistributedTensor.*got TileType"):
        _generate_mlir(P)


def test_remote_load_ragged_tail_partitions_only_valid_extent():
    """A fixed physical remote tile must not read beyond its valid tail."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            data: pld.DistributedTensor[[1, 17], pl.FP32],
            out: pl.Out[pl.Tensor[[1, 17], pl.FP32]],
            peer: pl.Scalar[pl.INT32],
        ):
            tile = pld.tile.remote_load(
                data,
                peer=peer,
                offsets=[0, 0],
                shape=[1, 8192],
                valid_shape=[1, 17],
            )
            return pl.store(tile, [0, 0], out)

    mlir = _generate_mlir(P)
    remote_partition = next(
        line for line in mlir.splitlines() if "pto.partition_view" in line and "_peer" in line
    )
    assert "sizes = [%c1_index, %c17_index]" in remote_partition, remote_partition
    alloc = next(line for line in mlir.splitlines() if "pto.alloc_tile" in line)
    assert "valid_row = %c1_index" in alloc, alloc
    assert "valid_col = %c17_index" in alloc, alloc


def test_remote_load_intersects_requested_and_source_valid_extent():
    """remote_load must not partition beyond the source's valid region."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            data: pld.DistributedTensor[
                [1, 16],
                pl.FP32,
                pl.TensorView(valid_shape=[1, 8], stride=[], layout=pl.TensorLayout.ND),
            ],
            out: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
            peer: pl.Scalar[pl.INT32],
        ):
            tile = pld.tile.remote_load(
                data,
                peer=peer,
                offsets=[0, 0],
                shape=[1, 16],
                valid_shape=[1, 16],
            )
            return pl.store(tile, [0, 0], out)

    mlir = _generate_mlir(P)
    remote_partition = next(
        line for line in mlir.splitlines() if "pto.partition_view" in line and "_peer" in line
    )
    assert "sizes = [%c1_index, %c8_index]" in remote_partition, remote_partition
    alloc = next(line for line in mlir.splitlines() if "pto.alloc_tile" in line)
    assert "valid_row = %c1_index" in alloc, alloc
    assert "valid_col = %c8_index" in alloc, alloc


def test_remote_load_without_valid_shape_uses_source_valid_extent():
    """The four-argument form still partitions only the source's real data."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            data: pld.DistributedTensor[
                [1, 16],
                pl.FP32,
                pl.TensorView(valid_shape=[1, 8], stride=[], layout=pl.TensorLayout.ND),
            ],
            out: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
            peer: pl.Scalar[pl.INT32],
        ):
            tile = pld.tile.remote_load(data, peer=peer, offsets=[0, 0], shape=[1, 16])
            return pl.store(tile, [0, 0], out)

    mlir = _generate_mlir(P)
    remote_partition = next(
        line for line in mlir.splitlines() if "pto.partition_view" in line and "_peer" in line
    )
    assert "sizes = [%c1_index, %c8_index]" in remote_partition, remote_partition


def test_remote_load_binds_type_only_dynamic_partition_extent():
    """A type-only symbol becomes a runtime argument instead of being rejected.

    Was ``..._rejects_...``: a symbol named only in a valid_shape used to have no
    binding, so codegen refused it. MaterializeValidShapeSymbols now prepends it as
    a Scalar[INDEX] parameter fed from the call site, so the partition extent is a
    real SSA value. The ``shape_anchor`` trick in the next test remains valid; it
    is simply no longer the only way to supply the extent.
    """
    n = pl.dynamic("REMOTE_VALID_N")

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            data: pld.DistributedTensor[
                [1, 16],
                pl.FP32,
                pl.TensorView(valid_shape=[1, n], stride=[], layout=pl.TensorLayout.ND),
            ],
            out: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
            peer: pl.Scalar[pl.INT32],
        ):
            tile = pld.tile.remote_load(
                data,
                peer=peer,
                offsets=[0, 0],
                shape=[1, 16],
                valid_shape=[1, n],
            )
            return pl.store(tile, [0, 0], out)

    mlir = _generate_mlir(P)
    assert "func.func @kernel" in mlir
    # The symbol is a scalar parameter now, so the peer partition reads a real
    # SSA value rather than an empty operand.
    remote_partition = next(
        line for line in mlir.splitlines() if "pto.partition_view" in line and "_peer" in line
    )
    assert re.search(r"sizes = \[%c1_index, %[A-Za-z0-9_.$]+\]", remote_partition), remote_partition
    assert "sizes = [%c1_index, ]" not in remote_partition, remote_partition


def test_remote_load_intersects_runtime_bound_dynamic_source_valid_extent():
    """A source-valid symbol bound by a tensor shape narrows the partition."""
    n = pl.dynamic("REMOTE_PHYSICAL_N")

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            data: pld.DistributedTensor[
                [1, 16],
                pl.FP32,
                pl.TensorView(valid_shape=[1, n], stride=[], layout=pl.TensorLayout.ND),
            ],
            shape_anchor: pl.Tensor[[1, n], pl.FP32],
            out: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
            peer: pl.Scalar[pl.INT32],
        ):
            tile = pld.tile.remote_load(
                data,
                peer=peer,
                offsets=[0, 0],
                shape=[1, 16],
                valid_shape=[1, 16],
            )
            return pl.store(tile, [0, 0], out)

    mlir = _generate_mlir(P)
    assert "func.func @kernel" in mlir
    assert "REMOTE_PHYSICAL_N" not in mlir
    remote_partition = next(
        line for line in mlir.splitlines() if "pto.partition_view" in line and "_peer" in line
    )
    assert "sizes = [%c1_index, %c16_index]" not in remote_partition, remote_partition
    assert re.search(r"sizes = \[%c1_index, %[A-Za-z0-9_.$]+\]", remote_partition), remote_partition


def test_remote_load_clamps_runtime_bound_fully_valid_dynamic_source():
    """Both call forms clamp a fully-valid dynamic source to its runtime extent."""
    n = pl.dynamic("REMOTE_FULLY_VALID_N")

    @pl.program
    class DefaultCall:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            data: pld.DistributedTensor[[1, n], pl.FP32],
            shape_anchor: pl.Tensor[[1, n], pl.FP32],
            out: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
            peer: pl.Scalar[pl.INT32],
        ):
            tile = pld.tile.remote_load(
                data,
                peer=peer,
                offsets=[0, 0],
                shape=[1, 16],
            )
            return pl.store(tile, [0, 0], out)

    @pl.program
    class ExplicitCall:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            data: pld.DistributedTensor[[1, n], pl.FP32],
            shape_anchor: pl.Tensor[[1, n], pl.FP32],
            out: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
            peer: pl.Scalar[pl.INT32],
        ):
            tile = pld.tile.remote_load(
                data,
                peer=peer,
                offsets=[0, 0],
                shape=[1, 16],
                valid_shape=[1, 16],
            )
            return pl.store(tile, [0, 0], out)

    for program in (DefaultCall, ExplicitCall):
        mlir = _generate_mlir(program)
        min_results = {
            match.group(1)
            for line in mlir.splitlines()
            if (match := re.match(r"\s*(%[A-Za-z0-9_.$]+) = arith\.minsi ", line))
        }
        remote_partitions = [
            line for line in mlir.splitlines() if "pto.partition_view" in line and "_peer" in line
        ]
        assert len(remote_partitions) == 1
        remote_partition = remote_partitions[0]
        assert "sizes = [%c1_index, %c16_index]" not in remote_partition, remote_partition
        size_match = re.search(r"sizes = \[%c1_index, (%[A-Za-z0-9_.$]+)\]", remote_partition)
        assert size_match is not None, remote_partition
        assert size_match.group(1) in min_results, remote_partition


def test_remote_load_codegen_uses_runtime_min_of_source_and_requested_valid_extents():
    """The peer partition consumes the exact min of two bound symbolic extents."""
    source_cols = pl.dynamic("REMOTE_SOURCE_COLS")

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            data: pld.DistributedTensor[
                [1, 16],
                pl.FP32,
                pl.TensorView(valid_shape=[1, source_cols], stride=[], layout=pl.TensorLayout.ND),
            ],
            shape_anchor: pl.Tensor[[1, source_cols], pl.FP32],
            out: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
            peer: pl.Scalar[pl.INT32],
            requested_cols: pl.Scalar[pl.INDEX],
        ):
            tile = pld.tile.remote_load(
                data,
                peer=peer,
                offsets=[0, 0],
                shape=[1, 16],
                valid_shape=[1, requested_cols],
            )
            return pl.store(tile, [0, 0], out)

    class RemoteLoadCollector(ir.IRVisitor):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[ir.Call] = []

        def visit_call(self, op: ir.Call) -> None:
            if op.op.name == ir.get_op("pld.tile.remote_load").name:
                self.calls.append(op)
            super().visit_call(op)

    collector = RemoteLoadCollector()
    collector.visit_program(P)
    assert len(collector.calls) == 1
    inferred_type = collector.calls[0].type
    assert isinstance(inferred_type, ir.TileType)
    assert inferred_type.tile_view is not None
    valid_cols = inferred_type.tile_view.valid_shape[1]
    assert isinstance(valid_cols, ir.Min)

    def collect_min_vars(expr: ir.Expr) -> set[str]:
        if isinstance(expr, ir.Var):
            return {expr.name_hint}
        if isinstance(expr, ir.Min):
            return collect_min_vars(expr.left) | collect_min_vars(expr.right)
        return set()

    assert collect_min_vars(valid_cols) == {"REMOTE_SOURCE_COLS", "requested_cols"}

    mlir = _generate_mlir(P)
    min_dependencies = {
        match.group(1): (match.group(2), match.group(3))
        for line in mlir.splitlines()
        if (
            match := re.match(
                r"\s*(%[A-Za-z0-9_.$]+) = arith\.minsi "
                r"(%[A-Za-z0-9_.$]+), (%[A-Za-z0-9_.$]+) : index",
                line,
            )
        )
    }
    assert min_dependencies, mlir
    remote_partition = next(
        line for line in mlir.splitlines() if "pto.partition_view" in line and "_peer" in line
    )
    size_match = re.search(r"sizes = \[%c1_index, (%[A-Za-z0-9_.$]+)\]", remote_partition)
    assert size_match is not None, remote_partition

    def collect_argument_dependencies(value: str) -> set[str]:
        if re.fullmatch(r"%arg[0-9]+", value):
            return {value}
        if value in min_dependencies:
            left, right = min_dependencies[value]
            return collect_argument_dependencies(left) | collect_argument_dependencies(right)
        return set()

    partition_size = size_match.group(1)
    assert partition_size in min_dependencies, remote_partition
    assert len(collect_argument_dependencies(partition_size)) == 2, remote_partition


def test_remote_load_accepts_scalar_bound_dynamic_partition_extent():
    """An explicit scalar valid extent is already bound in the kernel."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            data: pld.DistributedTensor[[1, 16], pl.FP32],
            out: pl.Out[pl.Tensor[[1, 16], pl.FP32]],
            peer: pl.Scalar[pl.INT32],
            valid_cols: pl.Scalar[pl.INT32],
        ):
            tile = pld.tile.remote_load(
                data,
                peer=peer,
                offsets=[0, 0],
                shape=[1, 16],
                valid_shape=[1, valid_cols],
            )
            return pl.store(tile, [0, 0], out)

    mlir = _generate_mlir(P)
    remote_partition = next(
        line for line in mlir.splitlines() if "pto.partition_view" in line and "_peer" in line
    )
    assert re.search(r"sizes = \[%c1_index, %[A-Za-z0-9_.$]+\]", remote_partition), remote_partition
    index_casts = re.findall(r"arith\.index_cast %[A-Za-z0-9_.$]+ : i32 to index", mlir)
    assert len(index_casts) >= 2, mlir  # peer plus valid_cols


def _split_module(mlir: str) -> dict[str, str]:
    """Split ``module {...}`` into a mapping of ``func_name -> body``.

    Handles both ``func.func @name(...)`` and ``func.func private @name(...)``.
    """
    funcs: dict[str, str] = {}
    current_name: str | None = None
    current_lines: list[str] = []
    for line in mlir.splitlines():
        stripped = line.strip()
        if stripped.startswith("func.func ") and "@" in stripped:
            if current_name is not None:
                funcs[current_name] = "\n".join(current_lines)
            after_at = stripped.split("@", 1)[1]
            current_name = after_at.split("(", 1)[0]
            current_lines = [line]
        elif current_name is not None:
            current_lines.append(line)
    if current_name is not None:
        funcs[current_name] = "\n".join(current_lines)
    return funcs


def test_remote_load_emits_inline_offset_arithmetic_with_addptr_at_call_site():
    """remote_load lowers to inline peer-offset arithmetic + addptr + make_tensor_view at call site."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            data: pld.DistributedTensor[[16, 64], pl.FP16],
            out: pl.Tensor[[16, 32], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            t = pld.tile.remote_load(data, peer=peer, offsets=[0, 0], shape=[16, 32])
            pl.store(t, [0, 0], out)

    mlir = _generate_mlir(P)
    funcs = _split_module(mlir)

    # No module-level offset helper, and no call to one: the arithmetic is
    # emitted inline so every line sits inside a kernel_kind-guarded section.
    assert not any(name.startswith("CommRemoteOffset") for name in funcs), (
        f"no module-level offset helper may be emitted, got {list(funcs)}"
    )
    assert "CommRemoteOffset" not in mlir, mlir
    assert "func.call" not in funcs["kernel"], funcs["kernel"]

    # The kernel does the CommContext reads itself, then emits addptr +
    # make_tensor_view locally so PTOAS sees the addptr→make_tensor_view
    # chain within a single func.func.
    kernel = funcs["kernel"]
    # Inline body: load_scalar reads (rankId + 2 window slots) + divsi.
    assert kernel.count("pto.load ") >= 3, kernel
    assert "arith.divsi" in kernel, kernel
    assert "pto.addptr" in kernel, "addptr must live at the call site"
    # The addptr's direct downstream is a make_tensor_view in the same func —
    # that's what makes PTOAS happy.
    addptr_line_idx = next(i for i, line in enumerate(kernel.splitlines()) if "pto.addptr" in line)
    following = "\n".join(kernel.splitlines()[addptr_line_idx + 1 : addptr_line_idx + 4])
    assert "pto.make_tensor_view" in following, (
        f"addptr must be followed shortly by make_tensor_view, but next lines were:\n{following}"
    )


def test_remote_store_emits_tstore_with_partition_view_pattern():
    """remote_store lowers to inline peer-offset arithmetic + addptr +
    make_tensor_view + partition_view + pto.tstore at the call site."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            data: pld.DistributedTensor[[16, 64], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            tile = pld.tile.remote_load(data, peer=peer, offsets=[0, 0], shape=[16, 32])
            pld.tile.remote_store(tile, target=data, peer=peer, offsets=[0, 0])

    mlir = _generate_mlir(P)
    funcs = _split_module(mlir)
    kernel = funcs["kernel"]

    # The 2-D tile partition view type for the store side carries the tile's
    # height×width (16×32) and the target's dtype.
    assert "!pto.partition_tensor_view<16x32xf16>" in kernel, kernel
    # tstore uses the peer-addressed partition_view, naming the peer view per
    # the EmitPartitionViewPTO contract.
    assert "pto.tstore" in kernel, kernel
    assert "_peer_pview" in kernel, kernel
    # Address translation lives at the call site (same constraints as remote_load).
    assert "CommRemoteOffset" not in mlir, mlir
    assert kernel.count("pto.load ") >= 3, kernel
    assert "pto.addptr" in kernel, kernel
    assert "pto.make_tensor_view" in kernel, kernel


def test_remote_store_materializes_unaligned_slice_source():
    """An EvalStmt remote_store receives a fresh aligned tile instead of an
    FP32 column subview whose base is only four bytes past its source."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            src: pl.Tensor[[16, 8], pl.FP32],
            data: pld.DistributedTensor[[16, 1], pl.FP32],
            peer: pl.Scalar[pl.INT32],
        ):
            local = pl.tile.load(src, [0, 0], [16, 8], target_memory=pl.Mem.Vec)
            head = pl.tile.slice(local, [16, 1], [0, 1])
            pld.tile.remote_store(head, target=data, peer=peer, offsets=[0, 0])

    mlir = _generate_mlir(P)
    funcs = _split_module(mlir)
    kernel = funcs["kernel"]
    assert "pto.subview" not in kernel, kernel
    assert kernel.count("pto.textract") == 1, kernel
    assert kernel.count("pto.tstore") == 1, kernel
    assert kernel.index("pto.textract") < kernel.index("pto.tstore"), kernel


def test_remote_store_accepts_nd_tile_with_unit_leading_dims():
    """A `[1, H, W]` tile pushed into a `[1, H, W]` window lowers end-to-end.

    The deducer's push contract runs at authoring time, before FlattenTileNdTo2D
    collapses N-D tiles, so it has to admit leading unit dims — rejecting rank > 2
    outright would refuse a program that compiles to a correct 3-D partition view.
    """

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            inp: pl.Tensor[[1, 16, 32], pl.FP16],
            data: pld.DistributedTensor[[1, 16, 32], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            tile = pl.load(inp, [0, 0, 0], [1, 16, 32])
            pld.tile.remote_store(tile, target=data, peer=peer, offsets=[0, 0, 0])

    kernel = _split_module(_generate_mlir(P))["kernel"]
    assert "pto.tstore" in kernel, kernel
    assert "!pto.partition_tensor_view<1x16x32xf16>" in kernel, kernel
    assert "_peer_pview" in kernel, kernel


def test_remote_store_emits_atomic_add_attr():
    """``atomic=AtomicType.Add`` makes the cross-rank push a combine.

    Same ``atomicType`` attr ``tile.store`` already emits for split-K
    accumulation — this is what an all-to-all combine needs to sum every peer's
    contribution in place instead of overwriting it.
    """

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            data: pld.DistributedTensor[[16, 64], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            tile = pld.tile.remote_load(data, peer=peer, offsets=[0, 0], shape=[16, 32])
            pld.tile.remote_store(tile, target=data, peer=peer, offsets=[0, 0], atomic=pld.AtomicType.Add)

    kernel = _split_module(_generate_mlir(P))["kernel"]
    assert "pto.tstore" in kernel, kernel
    assert "{atomicType = #pto<atomic_type atomic_add>}" in kernel, kernel


def test_remote_store_omits_atomic_attr_for_plain_store():
    """A plain push emits no atomicType attr — non-atomic codegen is unchanged."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            data: pld.DistributedTensor[[16, 64], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            tile = pld.tile.remote_load(data, peer=peer, offsets=[0, 0], shape=[16, 32])
            pld.tile.remote_store(tile, target=data, peer=peer, offsets=[0, 0])

    kernel = _split_module(_generate_mlir(P))["kernel"]
    assert "pto.tstore" in kernel, kernel
    assert "atomicType" not in kernel, kernel


def test_tensor_remote_store_of_computed_value_emits_tstore_without_tput():
    """A computed value pushed with ``pld.tensor.remote_store`` reaches the peer
    as a single ``pto.tstore`` — no TPUT, no staging tile, no GM round-trip.

    This is the end-to-end shape issue #2349 asked for: before it, the value was
    rejected from both directions and the only way to push it was to store it
    back to global memory and TPUT from there.
    """

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            x: pl.Tensor[[16, 64], pl.FP16],
            data: pld.DistributedTensor[[16, 64], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            scaled = pl.tensor.add(x, x)
            pld.tensor.remote_store(scaled, data, peer, [0, 0])

    kernel = _split_module(_generate_mlir(P))["kernel"]
    assert "pto.tstore" in kernel, kernel
    assert "_peer_pview" in kernel, kernel
    # Peer address translation still happens, but inline at the call site: the
    # module-level @CommRemoteOffset_<dtype> helper carried no pto.kernel_kind and
    # broke the AIC half of a mixed module, so it was replaced by inline arithmetic.
    assert "CommRemoteOffset" not in kernel, kernel
    assert "pto.addptr" in kernel, kernel
    assert "pto.make_tensor_view" in kernel, kernel
    # The push is a direct tstore of the computed tile: no TPUT bounce buffer.
    assert "pto.comm.tput" not in kernel, kernel
    # ...and the vector add's result feeds it directly rather than being spilled
    # to global memory first.
    assert "pto.vadd" in kernel or "pto.add" in kernel, kernel


def test_remote_store_pads_partition_view_with_ones_for_3d_target():
    """For an N-D (N > 2) target, the partition_view rank matches the target
    rank — leading dims are size-1 (matching notify's one_dims(rank, "1")
    pattern) so the 2-D tile lands on the inner two dims of the peer slice
    without forcing the caller to reshape.

    This is the regression guard for the previous hidden bug where a 3-D
    DistributedTensor target passed the verifier (target_rank > 0) but the
    codegen emitted a rank-mismatched ``pto.partition_view`` that PTOAS
    would reject.
    """

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            inp: pl.Tensor[[16, 32], pl.FP16],
            data: pld.DistributedTensor[[4, 16, 64], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            tile = pl.load(inp, [0, 0], [16, 32])
            pld.tile.remote_store(tile, target=data, peer=peer, offsets=[0, 0, 0])

    mlir = _generate_mlir(P)
    funcs = _split_module(mlir)
    kernel = funcs["kernel"]

    # The partition view on the store side must be 3-D, with a leading 1 in
    # the outermost dim and the tile's two inner dims appended.
    assert "!pto.partition_tensor_view<1x16x32xf16>" in kernel, kernel
    assert "pto.tstore" in kernel, kernel


def test_inline_offset_arithmetic_emits_one_element_size_per_dtype():
    """The inline peer-offset arithmetic divides by each op's own element size."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            data: pld.DistributedTensor[[16, 64], pl.FP16],
            signal: pld.DistributedTensor[[16, 16], pl.INT32],
            out: pl.Tensor[[16, 32], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            t = pld.tile.remote_load(data, peer=peer, offsets=[0, 0], shape=[16, 32])
            pl.store(t, [0, 0], out)
            pld.system.notify(signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.Set)

    mlir = _generate_mlir(P)
    funcs = _split_module(mlir)
    # No module-level helper of any dtype survives — the arithmetic is inline.
    assert "CommRemoteOffset" not in mlir, mlir
    kernel = funcs["kernel"]
    # f16 (data) + i32 (signal) — both dtypes are consumed by a cross-rank op
    # (notify counts; wait stays local-only), so both element-size divisors
    # appear in the same function.
    assert "arith.constant 2 : i64" in kernel, kernel
    assert "arith.constant 4 : i64" in kernel, kernel
    # Two remote ops → two independent inline offset computations.
    assert kernel.count("arith.divsi") == 2, kernel


def test_remote_load_uses_comm_layout_constants():
    """Inline peer-offset literal offsets equal the comm_layout::k* values."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            data: pld.DistributedTensor[[16, 64], pl.FP16],
            out: pl.Tensor[[16, 32], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            t = pld.tile.remote_load(data, peer=peer, offsets=[0, 0], shape=[16, 32])
            pl.store(t, [0, 0], out)

    mlir = _generate_mlir(P)
    funcs = _split_module(mlir)
    kernel = funcs["kernel"]

    layout = ir.comm_layout
    rank_idx_unit = layout.RANK_ID_OFFSET // layout.WINDOW_SLOT_STRIDE  # 16 / 8 = 2
    win_idx_unit = layout.WINDOWS_IN_OFFSET // layout.WINDOW_SLOT_STRIDE  # 32 / 8 = 4

    # The inline scaffolding references the rank-slot offset and the
    # windowsIn-array base in *u64-units*, derived from comm_layout constants.
    #
    # Pin each constant to its ROLE, not merely its presence in the function:
    # the inline arithmetic emits constants through GetOrEmitConstant, which
    # hoists and dedups them into the function's shared constants section, so a
    # bare `arith.constant 2 : index` may equally be an unrelated shape or
    # stride. Matching the *uses* keeps the comm_layout pin load-bearing.
    rank_slot_reads = [
        line for line in kernel.splitlines() if "pto.load " in line and f"[%c{rank_idx_unit}_index]" in line
    ]
    assert rank_slot_reads, kernel
    assert f"arith.addi %c{win_idx_unit}_index," in kernel, kernel
    # Element-size for FP16 is 2 bytes; the byte-delta is divided by 2 to
    # reach a pto.addptr-compatible element offset.
    divsi_lines = [line for line in kernel.splitlines() if "arith.divsi" in line]
    assert any("%c2_i64" in line for line in divsi_lines), kernel


@pytest.mark.parametrize(
    "cache", [None, pl.CachePolicy.DEFAULT, pl.CachePolicy.NOT_ALLOC_KEEP, pl.CachePolicy.BYPASS]
)
def test_remote_load_cache_policy_support_matches_codegen(cache):
    """A2/A3's local BYPASS offset cannot be applied to a peer window."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            data: pld.DistributedTensor[[2, 64], pl.BF16],
            out: pl.Out[pl.Tensor[[1, 64], pl.BF16]],
            peer: pl.Scalar[pl.INT32],
        ):
            tile = pld.tile.remote_load(
                data,
                peer,
                [0, 0],
                [1, 64],
                cache=cache,
            )
            return pl.store(tile, [0, 0], out)

    assert not ir.check_backend_support(P, BackendType.Ascend950)
    kernel = _split_module(_generate_mlir_a5(P))["kernel"]
    peer_loads = [line for line in kernel.splitlines() if "pto.tload" in line and "_peer_pview" in line]
    assert len(peer_loads) == 1, kernel
    diagnostics = ir.check_backend_support(P, BackendType.Ascend910)
    if cache in (None, pl.CachePolicy.DEFAULT):
        assert not diagnostics
        assert "l2_hint" not in peer_loads[0]
        assert "l2_hint" not in _generate_mlir(P)
        return

    assert "l2_hint = #pto.load_l2_hint<not_alloc_keep>" in peer_loads[0]
    assert len(diagnostics) == 1
    assert diagnostics[0].rule_name == "BackendCapabilitiesValid"
    assert "pld.tile.remote_load" in diagnostics[0].message
    assert "A2/A3 supports only DEFAULT" in diagnostics[0].message
    with pytest.raises(ValueError, match="A2/A3 supports only DEFAULT"):
        _generate_mlir(P)


def test_remote_load_peer_view_preserves_explicit_tensor_view_layout_and_strides():
    """remote_load reuses explicit TensorView metadata for the peer view."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            data: pld.DistributedTensor[[4, 8], pl.FP32],
            out: pl.Tensor[[8, 4], pl.FP32],
            peer: pl.Scalar[pl.INT32],
        ):
            viewed: pld.DistributedTensor[
                [8, 4],
                pl.FP32,
                pl.TensorView(stride=[1, 8], layout=pl.TensorLayout.DN),
            ] = pl.tensor.view(data, [8, 4], layout=pl.TensorLayout.DN)
            t = pld.tile.remote_load(viewed, peer=peer, offsets=[0, 0], shape=[8, 4])
            pl.store(t, [0, 0], out)

    mlir = _generate_mlir(P)
    funcs = _split_module(mlir)
    kernel = funcs["kernel"]
    addptr_line = next(line for line in kernel.splitlines() if "pto.addptr %arg0" in line)
    peer_ptr = re.search(r"(%\d+) = pto\.addptr", addptr_line)
    assert peer_ptr is not None, addptr_line
    peer_view_line = next(
        line for line in kernel.splitlines() if f"pto.make_tensor_view {peer_ptr.group(1)}" in line
    )
    assert "shape = [%c8_index, %c4_index]" in peer_view_line, peer_view_line
    assert "strides = [%c1_index, %c8_index]" in peer_view_line, peer_view_line
    assert "{layout = #pto.layout<dn>}" in peer_view_line, peer_view_line


def test_remote_load_peer_view_matches_column_vector_layout():
    """A column-vector peer view uses the same forced-DN metadata as its local view."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            data: pld.DistributedTensor[[1, 1], pl.FP32],
            out: pl.Out[pl.Tensor[[8, 1], pl.FP32]],
            peer: pl.Scalar[pl.INT32],
        ):
            tile = pld.tile.remote_load(
                data,
                peer=peer,
                offsets=[0, 0],
                shape=[8, 1],
                valid_shape=[1, 1],
            )
            return pl.store(tile, [0, 0], out)

    mlir = _generate_mlir(P)
    funcs = _split_module(mlir)
    kernel = funcs["kernel"]
    addptr_line = next(line for line in kernel.splitlines() if "pto.addptr %arg0" in line)
    peer_ptr = re.search(r"(%\d+) = pto\.addptr", addptr_line)
    assert peer_ptr is not None, addptr_line
    peer_view_line = next(
        line for line in kernel.splitlines() if f"pto.make_tensor_view {peer_ptr.group(1)}" in line
    )
    assert "shape = [%c1_index, %c1_index]" in peer_view_line, peer_view_line
    assert "strides = [%c1_index, %c1_index]" in peer_view_line, peer_view_line
    assert "{layout = #pto.layout<dn>}" in peer_view_line, peer_view_line


def test_remote_load_peer_view_respects_explicit_nd_column_vector_view():
    """An explicit ND identity view overrides the default column-vector convention."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            data: pld.DistributedTensor[[8, 1], pl.FP32],
            out: pl.Out[pl.Tensor[[8, 1], pl.FP32]],
            peer: pl.Scalar[pl.INT32],
        ):
            viewed: pld.DistributedTensor[
                [8, 1],
                pl.FP32,
                pl.TensorView(stride=[1, 1], layout=pl.TensorLayout.ND),
            ] = pl.tensor.view(data, [8, 1], layout=pl.TensorLayout.ND)
            tile = pld.tile.remote_load(
                viewed,
                peer=peer,
                offsets=[0, 0],
                shape=[8, 1],
                valid_shape=[8, 1],
            )
            return pl.store(tile, [0, 0], out)

    mlir = _generate_mlir(P)
    funcs = _split_module(mlir)
    kernel = funcs["kernel"]
    addptr_line = next(line for line in kernel.splitlines() if "pto.addptr %arg0" in line)
    peer_ptr = re.search(r"(%\d+) = pto\.addptr", addptr_line)
    assert peer_ptr is not None, addptr_line
    peer_view_line = next(
        line for line in kernel.splitlines() if f"pto.make_tensor_view {peer_ptr.group(1)}" in line
    )
    assert "shape = [%c8_index, %c1_index]" in peer_view_line, peer_view_line
    assert "strides = [%c1_index, %c1_index]" in peer_view_line, peer_view_line
    assert "{layout = #pto.layout<nd>}" in peer_view_line, peer_view_line


def test_remote_store_rank3_implicit_column_vector_matches_local_view_strides():
    """Rank-3 implicit column-vector peer and local views use identical DN strides."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            inp: pl.Tensor[[3, 1], pl.FP32],
            data: pld.DistributedTensor[[2, 3, 1], pl.FP32],
            peer: pl.Scalar[pl.INT32],
        ):
            tile = pl.load(inp, [0, 0], [3, 1])
            pld.tile.remote_store(tile, data, peer=peer, offsets=[0, 0, 0])

    mlir = _generate_mlir(P)
    kernel = _split_module(mlir)["kernel"]
    rank3_views = [
        line
        for line in kernel.splitlines()
        if "pto.make_tensor_view" in line and "shape = [%c2_index, %c3_index, %c1_index]" in line
    ]
    assert len(rank3_views) == 2, kernel
    assert all("strides = [%c3_index, %c1_index, %c1_index]" in line for line in rank3_views), rank3_views
    assert all("{layout = #pto.layout<dn>}" in line for line in rank3_views), rank3_views


def test_window_scalar_write_publishes_written_line_before_notify():
    """Window scalar writes at nonzero/dynamic/strided offsets emit a unit-shaped
    partition_view at the written coordinates feeding pto.cmo.cacheinvalid before
    the GM fence and tnotify (distinct from the signal partition_view)."""

    @pl.program
    class ConstOffset:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            payload: pld.DistributedTensor[[1, 64], pl.INT32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            pl.write(payload, [0, 16], val)
            pld.system.notify(signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    mlir = _generate_mlir(ConstOffset)
    lines = [line.strip() for line in mlir.splitlines()]
    store_idx = next(i for i, line in enumerate(lines) if "pto.store " in line)
    cmo_idx = next(i for i, line in enumerate(lines) if "pto.cmo.cacheinvalid " in line)
    fence_idx = next(
        i for i, line in enumerate(lines) if "pto.fence.barrier_all #pto.fence_scope<gm>" in line
    )
    notify_idx = next(i for i, line in enumerate(lines) if "pto.comm.tnotify(" in line)
    assert store_idx < cmo_idx < fence_idx < notify_idx, mlir
    assert "single_cache_line" in lines[cmo_idx]
    assert "!pto.partition_tensor_view<1x1xi32>" in lines[cmo_idx], lines[cmo_idx]
    cmo_ssa = re.search(r"pto\.cmo\.cacheinvalid\s+(%\S+)\s+single_cache_line", lines[cmo_idx])
    assert cmo_ssa is not None, lines[cmo_idx]
    pv_line = next(line for line in lines if line.startswith(f"{cmo_ssa.group(1)} = pto.partition_view "))
    assert "payload" in pv_line and "signal" not in pv_line, f"expected payload view, got: {pv_line}"
    off_match = re.search(r"offsets = \[([^,]+),\s*([^\]]+)\]", pv_line)
    assert off_match is not None, pv_line
    row_ssa, col_ssa = off_match.group(1).strip(), off_match.group(2).strip()
    assert row_ssa == "%c0_index" or any(
        line.startswith(f"{row_ssa} = arith.constant 0 : index") for line in lines
    ), f"expected row offset 0 for {row_ssa}, pv_line={pv_line}\n{mlir}"
    assert any(line.startswith(f"{col_ssa} = arith.constant 16 : index") for line in lines), (
        f"expected col offset 16 for {col_ssa}, pv_line={pv_line}\n{mlir}"
    )

    @pl.program
    class DynamicAndStrided:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            payload: pld.DistributedTensor[[1, 64], pl.INT32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            idx: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            sub = pl.tensor.view(payload, [1, 16], offsets=[0, 1], steps=[1, 2])
            pl.write(sub, [0, idx], val)
            pld.system.notify(signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    dyn_mlir = _generate_mlir(DynamicAndStrided)
    dyn_lines = [line.strip() for line in dyn_mlir.splitlines()]
    d_store = next(i for i, line in enumerate(dyn_lines) if "pto.store " in line)
    d_cmo = next(i for i, line in enumerate(dyn_lines) if "pto.cmo.cacheinvalid " in line)
    d_fence = next(
        i for i, line in enumerate(dyn_lines) if "pto.fence.barrier_all #pto.fence_scope<gm>" in line
    )
    d_notify = next(i for i, line in enumerate(dyn_lines) if "pto.comm.tnotify(" in line)
    assert d_store < d_cmo < d_fence < d_notify, dyn_mlir
    assert (
        "single_cache_line" in dyn_lines[d_cmo] and "!pto.partition_tensor_view<1x1xi32>" in dyn_lines[d_cmo]
    )
    dyn_ssa = re.search(r"pto\.cmo\.cacheinvalid\s+(%\S+)\s+single_cache_line", dyn_lines[d_cmo])
    assert dyn_ssa is not None, dyn_lines[d_cmo]
    dyn_pv = next(line for line in dyn_lines if line.startswith(f"{dyn_ssa.group(1)} = pto.partition_view "))
    pv_src = re.search(r"pto\.partition_view\s+(%\S+),\s*offsets = \[([^,]+),\s*([^\]]+)\]", dyn_pv)
    assert pv_src is not None, dyn_pv
    view_def = next(
        line for line in dyn_lines if line.startswith(f"{pv_src.group(1)} = pto.make_tensor_view ")
    )
    assert "strides = [" in view_def and "%c2_index" in view_def, (
        f"expected strided sub tensor_view, got: {view_def}\n{dyn_mlir}"
    )
    view_ptr = re.search(r"pto\.make_tensor_view\s+(%\S+),", view_def)
    assert view_ptr is not None, view_def
    assert any(line.startswith(f"{view_ptr.group(1)} = pto.addptr ") for line in dyn_lines), (
        f"expected offset subview base pointer via pto.addptr, got: {view_def}\n{dyn_mlir}"
    )
    dyn_row = pv_src.group(2).strip()
    assert dyn_row == "%c0_index" or any(
        line.startswith(f"{dyn_row} = arith.constant 0 : index") for line in dyn_lines
    ), f"expected row offset 0 for {dyn_row}, got: {dyn_pv}\n{dyn_mlir}"
    dyn_col = pv_src.group(3).strip()
    assert dyn_col != "%c0_index" and not any(
        line.startswith(f"{dyn_col} = arith.constant ") for line in dyn_lines
    ), f"expected dynamic col offset, got: {dyn_pv}\n{dyn_mlir}"

    @pl.program
    class Rank1Window:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            payload: pld.DistributedTensor[[64], pl.INT32],
            signal: pld.DistributedTensor[[1, 1], pl.INT32],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            pl.write(payload, [16], val)
            pld.system.notify(signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    r1_mlir = _generate_mlir(Rank1Window)
    r1_lines = [line.strip() for line in r1_mlir.splitlines()]
    r1_cmo = next(line for line in r1_lines if "pto.cmo.cacheinvalid " in line)
    assert "single_cache_line" in r1_cmo and "!pto.partition_tensor_view<1xi32>" in r1_cmo, r1_cmo
    r1_ssa = re.search(r"pto\.cmo\.cacheinvalid\s+(%\S+)\s+single_cache_line", r1_cmo)
    assert r1_ssa is not None, r1_cmo
    r1_pv = next(line for line in r1_lines if line.startswith(f"{r1_ssa.group(1)} = pto.partition_view "))
    r1_off = re.search(r"offsets = \[([^\]]+)\]", r1_pv)
    assert r1_off is not None, r1_pv
    assert any(
        line.startswith(f"{r1_off.group(1).strip()} = arith.constant 16 : index") for line in r1_lines
    ), f"expected 1D offset 16, pv={r1_pv}\n{r1_mlir}"


def test_window_scalar_bypass_write_bundle_emits_fence_only_without_cmo():
    """On A5, DCACHE_BYPASS scalar window write lowers via st_dev + GM fence + tnotify with no CMO."""

    @pl.program
    class BypassWindowWrite:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            payload: pl.InOut[pld.DistributedTensor[[1, 64], pl.INT32]],
            signal: pl.InOut[pld.DistributedTensor[[1, 1], pl.INT32]],
            peer: pl.Scalar[pl.INT32],
            val: pl.Scalar[pl.INT32],
        ):
            pl.tensor.write(payload, [0, 16], val, cache=pl.CachePolicy.DCACHE_BYPASS)
            pld.system.notify(signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend950)
    pm = PassManager.get_strategy(OptimizationStrategy.Default)
    opt = pm.run_passes(BypassWindowWrite)
    bundle = codegen.PTOCodegen().generate_bundle(opt)
    lines = [line.strip() for line in bundle.caller_source.splitlines()]
    st_idx = next(i for i, line in enumerate(lines) if "func.call @__pypto_st_dev_" in line)
    fence_idx = next(
        i for i, line in enumerate(lines) if "pto.fence.barrier_all #pto.fence_scope<gm>" in line
    )
    notify_idx = next(i for i, line in enumerate(lines) if "pto.comm.tnotify(" in line)
    assert st_idx < fence_idx < notify_idx, bundle.caller_source
    assert not any("pto.cmo.cacheinvalid" in line for line in lines), bundle.caller_source


def test_notify_emits_comm_tnotify_with_attr():
    """notify codegen emits pto.comm.tnotify with #pto<notify_op …> attr."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            signal: pld.DistributedTensor[[16, 16], pl.INT32],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.system.notify(signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.Set)

    mlir = _generate_mlir(P)
    assert "pto.comm.tnotify(" in mlir
    assert "#pto<notify_op set>" in mlir
    lines = mlir.splitlines()
    notify_idx = next(i for i, line in enumerate(lines) if "pto.comm.tnotify(" in line)
    # No pto.barrier may precede tnotify. Pipeline synchronisation before TNOTIFY
    # is PTOAS's responsibility (its TNotify lowering drains what it issued), so
    # PyPTO must not assert PTOAS's internals with a pipe-scoped barrier. Pinned
    # here so the removal cannot be silently reintroduced.
    assert not lines[notify_idx - 1].lstrip().startswith("pto.barrier"), (
        f"expected NO pto.barrier immediately before tnotify, got: {lines[notify_idx - 1]}"
    )
    # AtomicAdd variant should also lower correctly.

    @pl.program
    class PAdd:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            signal: pld.DistributedTensor[[16, 16], pl.INT32],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.system.notify(signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd)

    mlir_add = _generate_mlir(PAdd)
    assert "#pto<notify_op atomic_add>" in mlir_add


def test_remote_store_release_and_terminal_wait():
    """Order the peer store before notify. A terminal wait has no cached consumer."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            inp: pl.Tensor[[1, 32], pl.FP32],
            dst: pld.DistributedTensor[[1, 32], pl.FP32],
            signal: pld.DistributedTensor[[16, 16], pl.INT32],
            peer: pl.Scalar[pl.INT32],
        ):
            local = pl.load(inp, [0, 0], [1, 32])
            pld.tile.remote_store(local, target=dst, peer=peer, offsets=[0, 0])
            pld.system.notify(signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.Set)
            pld.system.wait(signal, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Ge)

    mlir = _generate_mlir(P)
    lines = mlir.splitlines()
    stores = [i for i, line in enumerate(lines) if "pto.tstore" in line]
    assert len(stores) == 1
    (store_idx,) = stores
    assert "pto.comm.tput" not in mlir
    assert "!pto.partition_tensor_view<1x32xf32>" in lines[store_idx]
    fence_idx = next(i for i, line in enumerate(lines) if "pto.fence.barrier_all" in line)
    tnotify_idx = next(i for i, line in enumerate(lines) if "pto.comm.tnotify(" in line)
    assert store_idx < fence_idx < tnotify_idx
    assert "#pto.fence_scope<gm>" in lines[fence_idx], lines[fence_idx]
    between = "\n".join(lines[store_idx + 1 : fence_idx])
    assert "pto.barrier <PIPE_ALL>" not in between, between
    assert "single_cache_line" not in mlir, mlir
    wait_idx = next(i for i, line in enumerate(lines) if "pto.comm.twait(" in line)
    assert tnotify_idx < wait_idx
    assert "pto.cmo.cacheinvalid all" not in mlir


def test_wait_emits_comm_twait_with_attr():
    """wait codegen emits pto.comm.twait on the local signal slot."""

    @pl.program
    class PEq:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            signal: pld.DistributedTensor[[16, 16], pl.INT32],
        ):
            pld.system.wait(signal, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Eq)

    mlir_eq = _generate_mlir(PEq)
    assert "pto.comm.twait(" in mlir_eq
    assert "#pto<wait_cmp eq>" in mlir_eq
    # Wait operates on the local signal view — no pto.addptr / peer
    # arithmetic should appear between the function header and the twait.
    twait_prefix = mlir_eq.split("pto.comm.twait", 1)[0]
    assert "pto.addptr" not in twait_prefix
    assert "_local_pview" in mlir_eq

    @pl.program
    class PGe:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            signal: pld.DistributedTensor[[16, 16], pl.INT32],
        ):
            pld.system.wait(signal, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Ge)

    mlir_ge = _generate_mlir(PGe)
    assert "#pto<wait_cmp ge>" in mlir_ge


def test_notify_value_type_matches_value_ir_dtype():
    """Notify value's MLIR type annotation is sourced from the value IR ScalarType, not the signal's dtype.

    The PTOAS contract requires the value's MLIR type to match the signal
    element type — this assertion documents that pypto preserves the value's
    declared scalar type so any mismatch surfaces as a PTOAS verifier error
    rather than silent DMA garbling.
    """

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            signal: pld.DistributedTensor[[16, 16], pl.INT32],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.system.notify(signal, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.Set)

    mlir = _generate_mlir(P)
    tnotify_line = next(line for line in mlir.splitlines() if "pto.comm.tnotify(" in line)
    # The element type tag inside the partition_tensor_view is the signal dtype
    # (i32) — confirm it survived the lowering.
    assert "!pto.partition_tensor_view<1x1xi32>" in tnotify_line


def test_wait_casts_loop_induction_expected_to_i32():
    """A pl.range loop induction variable used as ``expected`` is cast to i32.

    ``pl.range``'s induction variable defaults to DataType.INDEX; arithmetic
    on it (``step + 1``) stays INDEX. PTOAS's TWaitOp declares ``cmpValue``
    as AnySignlessInteger with a 32-bit-width verifier check, so an
    uncast ``index`` operand fails to parse ("invalid kind of type
    specified"). Regression for issue #2222.
    """

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            signal: pld.DistributedTensor[[16, 16], pl.INT32],
        ):
            for step in pl.range(4):
                pld.system.wait(signal, offsets=[0, 0], expected=step + 1, cmp=pld.WaitCmp.Ge)

    mlir = _generate_mlir(P)
    twait_line = next(line for line in mlir.splitlines() if "pto.comm.twait(" in line)
    assert strip_loc(twait_line).endswith("i32) {cmp = #pto<wait_cmp ge>}"), twait_line
    body = mlir.split("func.func @kernel", 1)[1]
    assert "arith.index_cast" in body and "to i32" in body, body


def test_notify_casts_loop_induction_value_to_i32():
    """A pl.range loop induction variable used as ``value`` is cast to i32.

    Same root cause as ``test_wait_casts_loop_induction_expected_to_i32``,
    for TNotifyOp's ``value`` operand. Regression for issue #2222.
    """

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            signal: pld.DistributedTensor[[16, 16], pl.INT32],
            peer: pl.Scalar[pl.INT32],
        ):
            for step in pl.range(4):
                pld.system.notify(signal, peer=peer, offsets=[0, 0], value=step + 1, op=pld.NotifyOp.Set)

    mlir = _generate_mlir(P)
    tnotify_line = next(line for line in mlir.splitlines() if "pto.comm.tnotify(" in line)
    assert strip_loc(tnotify_line).endswith("i32) {notifyOp = #pto<notify_op set>}"), tnotify_line
    body = mlir.split("func.func @kernel", 1)[1]
    assert "arith.index_cast" in body and "to i32" in body, body


def test_get_comm_ctx_emits_no_mlir_aliases_ctx_arg():
    """``pld.system.get_comm_ctx(dist_t)`` is a pure SSA alias.

    The op codegen lambda sets ``current_expr_value`` to the matching
    ``!pto.ptr<i64>`` ctx arg's SSA without emitting any MLIR line. The
    surrounding ``VisitStmt_(AssignStmt)`` then binds the LHS Var to the
    same SSA — so the literal op name must NOT appear in the emitted MLIR.
    """

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, data: pld.DistributedTensor[[16, 16], pl.FP32]):
            ctx = pld.system.get_comm_ctx(data)  # noqa: F841 — exercise the alias
            # Touch ``data`` again so it is not DCE'd before the get_comm_ctx call.
            pld.system.wait(data, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Eq)

    mlir = _generate_mlir(P)
    # No literal op name in the emitted MLIR — get_comm_ctx is alias-only.
    assert "pld.system.get_comm_ctx" not in mlir, mlir
    # The ctx ptr arg is still in the func header.
    header = next(line for line in mlir.splitlines() if "func.func @kernel" in line)
    assert "!pto.ptr<i64>" in header, header


def test_plain_distributed_alias_preserves_comm_ctx():
    """A direct AssignStmt alias keeps the source view, base pointer, and ctx."""
    ty = ir.DistributedTensorType([16, 16], DataType.INT32)

    ib = IRBuilder()
    with ib.function("alias_wait", type=ir.FunctionType.InCore) as f:
        data = f.param("data", ty)
        f.param("data_ctx", ir.CommCtxType.get())
        alias = ib.let("alias", data)
        ib.eval_stmt(dist_system.wait(alias, [0, 0], 1, ir.WaitCmp.Eq))
        ib.return_stmt()

    program = ir.Program([f.get_result()], "alias_wait", ir.Span.unknown())
    mlir = codegen.PTOCodegen().generate(program)
    body = mlir.split("func.func @alias_wait", 1)[1]
    assert "pto.comm.twait" in body, body


def test_tensor_view_preserves_loop_carried_distributed_metadata():
    """Post-loop views keep the distributed tensor's base pointer and ctx."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, data: pld.DistributedTensor[[16, 16], pl.INT32]):
            for _i, (carried,) in pl.range(1, init_values=(data,)):
                result = pl.yield_(carried)
            viewed = pl.tensor.view(result, [16, 16])
            pld.system.wait(viewed, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Eq)

    mlir = _generate_mlir(P)
    body = mlir.split("func.func @kernel", 1)[1]
    assert body.count("pto.make_tensor_view %arg0") >= 2, body
    assert "pto.comm.twait" in body, body


def test_tensor_view_preserves_while_carried_distributed_metadata():
    """The while-loop return alias keeps the distributed base pointer and ctx."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, data: pld.DistributedTensor[[16, 16], pl.INT32]):
            limit: pl.Scalar[pl.INT64] = 1
            for (carried,) in pl.while_(init_values=(data,)):
                pl.cond(limit > 0)
                result = pl.yield_(carried)
            viewed = pl.tensor.view(result, [16, 16])
            pld.system.wait(viewed, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Eq)

    mlir = _generate_mlir(P)
    body = mlir.split("func.func @kernel", 1)[1]
    assert body.count("pto.make_tensor_view %arg0") >= 2, body
    assert "pto.comm.twait" in body, body


def test_tensor_view_preserves_if_merged_distributed_metadata():
    """A distributed tensor merged by an if keeps its base pointer and ctx."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            data: pld.DistributedTensor[[16, 16], pl.INT32],
            cond: pl.Scalar[pl.BOOL],
        ):
            result = data
            if cond:
                result = data
            viewed = pl.tensor.view(result, [16, 16])
            pld.system.wait(viewed, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Eq)

    mlir = _generate_mlir(P)
    body = mlir.split("func.func @kernel", 1)[1]
    assert "scf.if" in body, body
    assert body.count("pto.make_tensor_view %arg0") >= 2, body
    assert "pto.comm.twait" in body, body


def test_if_merged_distributed_metadata_rejects_conflicting_contexts():
    """An in-place if cannot select data and context from different allocations."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            lhs: pld.DistributedTensor[[16, 16], pl.INT32],
            rhs: pld.DistributedTensor[[16, 16], pl.INT32],
            cond: pl.Scalar[pl.BOOL],
        ):
            result = lhs
            if cond:
                result = rhs
            pld.system.wait(result, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Eq)

    with pytest.raises(
        ValueError,
        match="Assigning a different DistributedTensor in each branch of an `if` is not supported",
    ):
        _generate_mlir(P)


def test_rank_emits_pto_load_at_slot_2_plus_trunci():
    """``pld.system.rank(ctx)`` reads slot 2 (= kRankIdOffset /
    kWindowSlotStride = 16/8) then truncates to signless ``i32`` for PTOAS.

    Asserts that the emitted MLIR contains ``pto.load %argN[%cK] :
    !pto.ptr<i64>, index -> i64`` and ``arith.trunci`` — no ``arith.shrui`` (that
    is the nranks path).
    """

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, data: pld.DistributedTensor[[16, 16], pl.FP32]):
            ctx = pld.system.get_comm_ctx(data)
            _r = pld.system.rank(ctx)  # noqa: F841 — exercise rank-only path
            pld.system.wait(data, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Eq)

    mlir = _generate_mlir(P)
    body = mlir.split("func.func @kernel", 1)[1]
    # rank lowering line.
    assert "pto.load " in body and "!pto.ptr<i64>, index -> i64" in body, body
    assert "arith.trunci" in body and "to i32" in body, body
    assert "to ui32" not in body, body
    # rank does not shrui — only nranks does.
    assert "arith.shrui" not in body, body


def test_nranks_emits_pto_load_plus_shrui_32_plus_trunci():
    """``pld.system.nranks(ctx)`` reads the SAME slot 2 then
    ``arith.shrui ..., 32`` (high 32 bits = rankNum) then ``arith.trunci``.

    Uses the static_asserted invariant ``kRankNumOffset == kRankIdOffset
    + 4`` (see include/pypto/codegen/distributed/comm_layout.h) to fold
    the rankNum read into the same slot as rankId, saving one load.
    """

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, data: pld.DistributedTensor[[16, 16], pl.FP32]):
            ctx = pld.system.get_comm_ctx(data)
            _n = pld.system.nranks(ctx)  # noqa: F841 — exercise nranks
            pld.system.wait(data, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Eq)

    mlir = _generate_mlir(P)
    body = mlir.split("func.func @kernel", 1)[1]
    # nranks lowering: pto.load + arith.shrui + arith.trunci.
    assert "pto.load " in body and "!pto.ptr<i64>, index -> i64" in body, body
    assert "arith.shrui" in body, body
    assert "arith.trunci" in body and "to i32" in body, body
    assert "to ui32" not in body, body


def test_rank_var_reuse_no_ui32_in_notify_and_compare():
    """``pld.rank`` SSA stays signless ``i32`` when reused in compare and notify offsets.

    Mirrors ``test_l3_allreduce`` ``reduce_step`` barrier pattern: without this,
    ``EmitCastToIndex`` / ``VisitCmpExpr`` treat IR unsigned scalars as ``ui32`` while
    rank lowering defines the var as ``i32``, and PTOAS rejects mixed uses.
    """

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            data: pld.DistributedTensor[[16, 16], pl.FP32],
            signal: pld.DistributedTensor[[2, 1], pl.INT32],
        ):
            ctx = pld.system.get_comm_ctx(data)
            my_rank = pld.system.rank(ctx)
            for peer in pl.range(2):
                if peer != my_rank:
                    pld.system.notify(
                        signal,
                        peer=peer,
                        offsets=[my_rank, 0],
                        value=1,
                        op=pld.NotifyOp.AtomicAdd,
                    )

    mlir = _generate_mlir(P)
    body = mlir.split("func.func @kernel", 1)[1]
    assert "arith.trunci" in body and "to i32" in body, body
    assert "ui32" not in body, body
    assert "unrealized_conversion_cast" not in body, body
    assert "my_rank" in body, body
    assert "arith.index_cast" in body and "i32 to index" in body, body


def test_put_emits_comm_tput_with_attr_and_staging_tile():
    """put codegen emits pto.comm.tput with #pto<atomic_type …> attr + an IR-allocated VEC staging tile."""

    @pl.program
    class PNone:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16, 64], pl.FP16],
            src: pld.DistributedTensor[[16, 64], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.tensor.put(dst, peer=peer, src=src, atomic=pld.AtomicType.None_)

    mlir = _generate_mlir(PNone)
    tput_line = next(line for line in mlir.splitlines() if "pto.comm.tput(" in line)
    # Plain-store combine mode.
    assert "#pto<atomic_type atomic_none>" in tput_line
    # dst (peer-addressed) and src (local) full-slice partition views, same type.
    assert tput_line.count("!pto.partition_tensor_view<16x64xf16>") == 2
    # A VEC staging tile_buf is materialised in IR (via tile.create) and threaded through buf(...).
    assert "buf(" in tput_line
    assert "!pto.tile_buf<loc=vec" in mlir
    # The staging tile must carry an explicit UB address — PTOAS level3 requires
    # PyPTO to do all tile allocation, so the IR-materialized stage from ConvertTensorToTileOps
    # must flow through AllocateMemoryAddr.
    stage_alloc_line = next(
        line for line in mlir.splitlines() if "pto.alloc_tile" in line and "tput_stage" in line
    )
    assert "addr = " in stage_alloc_line, (
        f"staging tile must have an explicit addr at level3, got: {stage_alloc_line}"
    )
    # dst is peer-addressed (inline peer-offset + addptr); src is local (no
    # addptr needed for its own view).
    assert "CommRemoteOffset" not in mlir, mlir
    # Pin the element-size divisor, not just "some scalar read happened":
    # pto.load alone is emitted by unrelated lowerings (pld.system.rank,
    # tensor.read), so it would not catch a wrong dtype reaching the inline
    # peer-offset arithmetic. FP16 => 2 bytes.
    assert "arith.constant 2 : i64" in mlir, mlir
    assert "arith.divsi" in mlir, mlir
    assert "pto.addptr" in mlir
    assert "_peer_pview" in mlir
    assert "_local_pview" in mlir


def test_put_chunk_shrinks_staging_tile_keeping_full_partition_view():
    """``chunk_rows`` / ``chunk_cols`` shrink the VEC staging tile while the
    partition views keep the full transfer extent — pto-isa TPUT then 2-D-slides
    the full transfer through the sub-tile, so transfers larger than UB no longer
    need a full tile."""

    @pl.program
    class PChunk:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16, 64], pl.FP16],
            src: pld.DistributedTensor[[16, 64], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.tensor.put(dst, peer=peer, src=src, atomic=pld.AtomicType.None_, chunk_rows=4, chunk_cols=32)

    mlir = _generate_mlir(PChunk)
    tput_line = next(line for line in mlir.splitlines() if "pto.comm.tput(" in line)
    # Partition views still describe the FULL 16x64 transfer (TPUT reads the full
    # extent from these and chunks internally).
    assert tput_line.count("!pto.partition_tensor_view<16x64xf16>") == 2
    # The staging tile is the [4, 32] chunk, not the full [16, 64] transfer.
    stage_alloc_line = next(
        line for line in mlir.splitlines() if "pto.alloc_tile" in line and "tput_stage" in line
    )
    assert "rows=4" in stage_alloc_line and "cols=32" in stage_alloc_line, (
        f"staging tile must be the [4, 32] chunk, got: {stage_alloc_line}"
    )
    lines = mlir.splitlines()
    tput_idx = next(i for i, line in enumerate(lines) if "pto.comm.tput(" in line)
    assert "pto.barrier <PIPE_ALL>" in lines[tput_idx - 1]
    assert "pto.fence.barrier_all #pto.fence_scope<gm>" in lines[tput_idx + 1]


def test_put_pipeline_emits_two_staging_buffers_in_one_buf_group():
    """``pipeline=True`` emits two VEC staging tiles inside a single ``buf(...)``
    operand group, each contributing a trailing ``!pto.tile_buf`` type — pto-isa's
    ping-pong TPUT overload."""

    @pl.program
    class PPipe:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16, 64], pl.FP16],
            src: pld.DistributedTensor[[16, 64], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.tensor.put(
                dst,
                peer=peer,
                src=src,
                atomic=pld.AtomicType.None_,
                chunk_rows=4,
                chunk_cols=32,
                pipeline=True,
            )

    mlir = _generate_mlir(PPipe)
    tput_line = next(line for line in mlir.splitlines() if "pto.comm.tput(" in line)
    # Both ping/pong tiles ride in a single buf(...) group: two comma-separated
    # SSA tile operands and two trailing tile_buf types.
    buf_inner = tput_line.split("buf(", 1)[1].split(")", 1)[0]
    assert buf_inner.count(",") == 1, f"expected two staging tiles in buf(...), got: {tput_line}"
    assert tput_line.count("!pto.tile_buf<loc=vec") == 2, (
        f"double-buffered tput must list two tile_buf types, got: {tput_line}"
    )
    # Two distinct staging tiles are allocated (ping + pong), each the [4, 32] chunk.
    ping = next(line for line in mlir.splitlines() if "pto.alloc_tile" in line and "tput_stage_ping" in line)
    pong = next(line for line in mlir.splitlines() if "pto.alloc_tile" in line and "tput_stage_pong" in line)
    for line in (ping, pong):
        assert "rows=4" in line and "cols=32" in line, f"staging tile must be [4, 32], got: {line}"


def test_get_pipeline_emits_two_staging_buffers_in_one_buf_group():
    """``pipeline=True`` on get emits the two-buffer ping-pong TGET form."""

    @pl.program
    class PGetPipe:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16, 64], pl.FP16],
            src: pld.DistributedTensor[[16, 64], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.tensor.get(dst, peer=peer, src=src, chunk_rows=4, chunk_cols=32, pipeline=True)

    mlir = _generate_mlir(PGetPipe)
    tget_line = next(line for line in mlir.splitlines() if "pto.comm.tget(" in line)
    buf_inner = tget_line.split("buf(", 1)[1].split(")", 1)[0]
    assert buf_inner.count(",") == 1, f"expected two staging tiles in buf(...), got: {tget_line}"
    assert tget_line.count("!pto.tile_buf<loc=vec") == 2, (
        f"double-buffered tget must list two tile_buf types, got: {tget_line}"
    )
    assert any("tget_stage_ping" in line for line in mlir.splitlines())
    assert any("tget_stage_pong" in line for line in mlir.splitlines())


def test_put_subregion_dynamic_shape_with_chunk():
    """A dynamic subregion transfer extent emits a dynamic partition view while
    the staging tile stays statically sized from the chunk — pto-isa chunks the
    runtime extent. The fixed window stays static; only the transfer is dynamic."""

    @pl.program
    class PDyn:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16, 64], pl.FP16],
            src: pld.DistributedTensor[[16, 64], pl.FP16],
            peer: pl.Scalar[pl.INT32],
            n: pl.Scalar[pl.INT32],
        ):
            pld.tensor.put(
                dst,
                peer=peer,
                src=src,
                dst_offsets=[0, 0],
                src_offsets=[0, 0],
                shape=[n, 64],
                chunk_rows=4,
                chunk_cols=32,
            )

    mlir = _generate_mlir(PDyn)
    tput_line = next(line for line in mlir.splitlines() if "pto.comm.tput(" in line)
    # Dynamic rows in the partition view (the `n` runtime extent), static cols.
    assert tput_line.count("!pto.partition_tensor_view<?x64xf16>") == 2, tput_line
    # Staging tile is the static [4, 32] chunk (UB allocation is static).
    stage_alloc_line = next(
        line for line in mlir.splitlines() if "pto.alloc_tile" in line and "tput_stage" in line
    )
    assert "rows=4" in stage_alloc_line and "cols=32" in stage_alloc_line, stage_alloc_line


def test_put_atomic_add_variant():
    """put with AtomicType.Add lowers to the atomic_add combine attr."""

    @pl.program
    class PAdd:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[128], pl.FP32],
            src: pld.DistributedTensor[[128], pl.FP32],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.tensor.put(dst, peer=peer, src=src, atomic=pld.AtomicType.Add)

    mlir_add = _generate_mlir(PAdd)
    assert "#pto<atomic_type atomic_add>" in mlir_add
    # 1-D [128] transfer flattens to a 1x128 VEC staging tile.
    assert "!pto.partition_tensor_view<128xf32>" in mlir_add


def test_put_atomic_add_bf16_on_ascend910():
    """A bf16 remote atomic-add is legal on A2/A3 (pto-isa set_atomic_bf16).

    TPUT lands its chunks through the same store pipe as ``tile.store``, so the
    bf16 gate is the shared ``Backend::CheckOpSupport``. The
    Ascend950 rejection lives in the ``AtomicAddDtypeValid`` verifier — see
    ``tests/ut/ir/verifier/test_atomic_add_dtype.py``; here the 910 fixture
    backend must let the put through and emit the combine attr.
    """

    @pl.program
    class PBf16:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16, 64], pl.BF16],
            src: pld.DistributedTensor[[16, 64], pl.BF16],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.tensor.put(dst, peer=peer, src=src, atomic=pld.AtomicType.Add)

    mlir = _generate_mlir(PBf16)
    tput_line = next(line for line in mlir.splitlines() if "pto.comm.tput(" in line)
    assert "#pto<atomic_type atomic_add>" in tput_line
    assert tput_line.count("!pto.partition_tensor_view<16x64xbf16>") == 2


def test_put_subregion_uses_offset_partition_views():
    """offset put lowers dst/src subregions to matching partition views."""

    @pl.program
    class PSubregion:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16, 64], pl.FP16],
            src: pld.DistributedTensor[[8, 64], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.tensor.put(
                dst,
                peer=peer,
                src=src,
                dst_offsets=[3, 0],
                src_offsets=[1, 0],
                shape=[1, 64],
                atomic=pld.AtomicType.None_,
            )

    mlir = _generate_mlir(PSubregion)
    tput_line = next(line for line in mlir.splitlines() if "pto.comm.tput(" in line)
    assert tput_line.count("!pto.partition_tensor_view<1x64xf16>") == 2
    assert re.search(r"offsets = \[%c3(?:_\w+)?, %c0(?:_\w+)?\]", mlir), mlir
    assert re.search(r"offsets = \[%c1(?:_\w+)?, %c0(?:_\w+)?\]", mlir), mlir
    assert "pto.barrier <PIPE_ALL>" in mlir
    assert "!pto.tile_buf<loc=vec" in mlir


def test_get_emits_comm_tget_with_staging_tile():
    """get codegen emits pto.comm.tget with a VEC staging tile."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16, 64], pl.FP16],
            src: pld.DistributedTensor[[16, 64], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.tensor.get(dst, peer=peer, src=src)

    mlir = _generate_mlir(P)
    tget_line = next(line for line in mlir.splitlines() if "pto.comm.tget(" in line)
    # dst (local) and src (peer-addressed) full-slice partition views, same type.
    assert tget_line.count("!pto.partition_tensor_view<16x64xf16>") == 2
    # A VEC staging tile_buf is materialised in IR (via tile.create) and threaded through buf(...).
    assert "buf(" in tget_line
    assert "!pto.tile_buf<loc=vec" in mlir
    stage_alloc_line = next(
        line for line in mlir.splitlines() if "pto.alloc_tile" in line and "tget_stage" in line
    )
    assert "addr = " in stage_alloc_line, (
        f"staging tile must have an explicit addr at level3, got: {stage_alloc_line}"
    )
    # src is peer-addressed (inline peer-offset + addptr); dst is local.
    assert "CommRemoteOffset" not in mlir, mlir
    # Element-size divisor pinned per dtype (FP16 => 2 bytes); see the note in
    # test_put_emits_comm_tput_with_attr_and_staging_tile.
    assert "arith.constant 2 : i64" in mlir, mlir
    assert "arith.divsi" in mlir, mlir
    assert "pto.addptr" in mlir
    assert "_peer_pview" in mlir
    assert "_local_pview" in mlir
    assert "pto.barrier <PIPE_ALL>" in mlir


def _sync_put_get_program():
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16, 64], pl.FP16],
            src: pld.DistributedTensor[[16, 64], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.tensor.put(dst, peer=peer, src=src)
            pld.tensor.get(dst, peer=peer, src=src)

    return P


def test_sync_put_get_keep_their_synchronous_lowering():
    """V1 guardrail: the async URMA path must not change the sync put/get lowering.

    The sync ops keep their PTOAS ``pto.comm.tput`` / ``pto.comm.tget`` calls
    and never emit the URMA external helper. If a future change routes the sync
    path through the async helper, or makes the async helper the default, this
    test fails.
    """

    mlir = _generate_mlir_a5(_sync_put_get_program())
    assert "pto.comm.tput(" in mlir, mlir
    assert "pto.comm.tget(" in mlir, mlir
    assert "pypto_urma_put_async" not in mlir, mlir
    assert "pypto_urma_get_async" not in mlir, mlir


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_bufid_put_get_use_distinct_stages(tmp_path, planner):
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")

    backend.reset_for_testing()
    with passes.PassContext([], memory_planner=planner, sync_strategy=passes.AutoSyncStrategy.BUFID):
        ir.compile(_sync_put_get_program(), output_dir=str(tmp_path), backend_type=BackendType.Ascend950)
    source = (tmp_path / "ptoas/kernel.pto").read_text()
    stages = re.findall(r"%t(?:put|get)_stage\w* = pto.alloc_tile addr = (%\w+)", source)
    assert len(set(stages)) == 2


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("is_put", [True, False], ids=["put", "get"])
@pytest.mark.parametrize("strategy", [passes.AutoSyncStrategy.BUFID, passes.AutoSyncStrategy.EVENT])
def test_sync_transfer_preserves_order_with_auto_sync(tmp_path, is_put, strategy):
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")

    @pl.program
    class Transfer:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16, 64], pl.FP16],
            src: pld.DistributedTensor[[16, 64], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            if is_put:
                pld.tensor.put(dst, peer=peer, src=src)
            else:
                pld.tensor.get(dst, peer=peer, src=src)

    backend.reset_for_testing()
    with passes.PassContext([], sync_strategy=strategy):
        ir.compile(Transfer, output_dir=str(tmp_path), backend_type=BackendType.Ascend950)
    source = (tmp_path / "ptoas/kernel.pto").read_text()
    body = (tmp_path / "ptoas/kernel.cpp").read_text().split("void kernel(", 1)[1]
    before, after = body.split("pto::comm::TPUT(" if is_put else "pto::comm::TGET(")
    if strategy == passes.AutoSyncStrategy.BUFID:
        assert "pto.barrier <PIPE_ALL>" not in source
        assert "get_buf(" in before and "rls_buf(" in after
    else:
        assert "pto.barrier <PIPE_ALL>" in source
    assert "pipe_barrier(PIPE_ALL)" in before
    if not is_put:
        assert "pipe_barrier(PIPE_ALL)" in after.split("PTOAS__DCCI", 1)[0]


def test_get_subregion_uses_offset_partition_views():
    """offset get lowers dst/src subregions to matching partition views."""

    @pl.program
    class PSubregion:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16, 64], pl.FP16],
            src: pld.DistributedTensor[[8, 64], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.tensor.get(
                dst,
                peer=peer,
                src=src,
                dst_offsets=[3, 0],
                src_offsets=[1, 0],
                shape=[1, 64],
            )

    mlir = _generate_mlir(PSubregion)
    tget_line = next(line for line in mlir.splitlines() if "pto.comm.tget(" in line)
    assert tget_line.count("!pto.partition_tensor_view<1x64xf16>") == 2
    assert re.search(r"offsets = \[%c3(?:_\w+)?, %c0(?:_\w+)?\]", mlir), mlir
    assert re.search(r"offsets = \[%c1(?:_\w+)?, %c0(?:_\w+)?\]", mlir), mlir
    assert "pto.barrier <PIPE_ALL>" in mlir
    assert "!pto.tile_buf<loc=vec" in mlir


def test_get_rank1_transfer_uses_full_slice_partition_view():
    """get on a rank-1 tensor lowers to a full 1-D partition view."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[128], pl.FP32],
            src: pld.DistributedTensor[[128], pl.FP32],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.tensor.get(dst, peer=peer, src=src)

    mlir = _generate_mlir(P)
    assert "pto.comm.tget(" in mlir
    assert "!pto.partition_tensor_view<128xf32>" in mlir
    assert "CommRemoteOffset" not in mlir, mlir
    # The suite's only FP32 remote op: pins the 4-byte element-size divisor of
    # the inline peer-offset arithmetic. A wrong dtype reaching
    # EmitCommRemoteOffsetInline would emit 2 here and silently address one full
    # window past the peer's slice.
    assert "arith.constant 4 : i64" in mlir, mlir
    assert "arith.divsi" in mlir, mlir
    assert "pto.addptr" in mlir, mlir


def test_mixed_cube_vector_kernel_emits_no_module_level_offset_helper():
    """A comm op in a *mixed* cube+vector kernel emits no module-level helper.

    This is the configuration the inline lowering exists for, and the only one
    where the old module-level ``@CommRemoteOffset_<dtype>`` helper was fatal:
    ExpandMixedKernel splits the kernel into an AIC and an AIV function that
    ptoas compiles from ONE module into ONE ``.cpp``, compiled once per core.
    The helper carried no ``pto.kernel_kind``, so ptoas emitted its body under
    ``#if defined(__DAV_VEC__)`` while leaving the value-returning ``return``
    outside the guard — and the cube compile failed on undeclared identifiers.

    Every other test in this file uses a single InCore function, which never
    produces a second kernel_kind and so cannot catch a regression here.

    What this test does NOT model is comm placement. With no ``pl.split_aiv``
    region, ``pld.system.notify`` classifies SHARED and ExpandMixedKernel copies
    it onto BOTH lanes — the very duplication a region exists to prevent. That
    is deliberate here: pinning the comm phase needs a region, which cannot be
    written inside a function declared ``pl.FunctionType.InCore``, and which,
    written in a plain ``@pl.function``, outlines the comm phase into its own
    AIV function and so dissolves the single mixed module this test is about.
    The kernel is a codegen fixture for the offset lowering, not an authoring
    example; ``test_split_aiv_region_keeps_notify_off_the_cube_lane`` below is
    where placement is under test.
    """

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            a: pl.Tensor[[16, 256], pl.BF16],
            w: pl.Tensor[[256, 256], pl.BF16],
            win: pld.DistributedTensor[[16, 256], pl.FP32],
            sig: pld.DistributedTensor[[4, 4], pl.INT32],
            out: pl.Out[pl.Tensor[[16, 256], pl.FP32]],
            peer: pl.Scalar[pl.INT32],
        ):
            acc = pl.matmul(a, w, b_trans=True, out_dtype=pl.FP32)
            out[0:16, 0:256] = acc
            pld.tensor.put(
                dst=win,
                peer=peer,
                src=out,
                dst_offsets=[0, 0],
                src_offsets=[0, 0],
                shape=[16, 256],
            )
            pld.system.notify(target=sig, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.Set)

    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(P)
    members = [f for f in optimized.functions.values() if ir.is_incore_type(f.func_type)]
    kinds = {str(f.func_type) for f in members}
    assert any("AIC" in k for k in kinds) and any("AIV" in k for k in kinds), (
        f"expected the kernel to split into AIC + AIV, got {sorted(kinds)}"
    )

    # One module carrying both kernel_kinds — exactly what ptoas turns into a
    # single per-core translation unit.
    grouped = ir.Program(members, "kernel", optimized.span)
    mlir = codegen.PTOCodegen().generate(grouped)

    funcs = _split_module(mlir)
    assert not any(name.startswith("CommRemoteOffset") for name in funcs), sorted(funcs)
    assert "CommRemoteOffset" not in mlir, mlir
    assert "func.call" not in mlir, mlir
    # The comm ops are still lowered — a vacuous pass would satisfy the above.
    assert "pto.comm.tput(" in mlir, mlir
    assert "pto.comm.tnotify(" in mlir, mlir
    assert "arith.divsi" in mlir, mlir


def test_split_aiv_region_keeps_notify_off_the_cube_lane():
    """A region pins ``pld.system.notify`` to the AIV function of a MIXED kernel.

    ``pld.system.notify`` is core-agnostic by ISA, so it classifies SHARED, and
    ExpandMixedKernel copies SHARED statements onto BOTH functions of a kernel
    it splits. On the cube lane that is a real hazard: the AIC copy can publish
    the signal before the AIV lane's TPUT has landed the data the signal
    releases, so the peer reads stale bytes. Writing the comm phase inside a
    ``pl.split_aiv`` region is what prevents it. LowerAutoVectorSplit retains
    the region, and ExpandMixedKernel consumes its no-duplicate SHARED calls
    into pass-local AIV placement.

    The kernel must be GENUINELY mixed at the InCore level for this to be under
    test at all: the ``pl.at(level=pl.Level.CORE_GROUP)`` block holds both the
    cube matmul and the region, so it outlines into ONE InCore function that
    ExpandMixedKernel really does split into an ``_aic`` / ``_aiv`` pair. (An
    earlier version of this test put the matmul at ``@pl.function`` level, where
    it stays a tensor-level op and only the region is outlined — leaving a
    single AIV function, no cube lane, and nothing for the stamp to do. It
    passed identically with the stamp removed.)

    The discriminating assertion is the pair: notify present in the AIV
    function, ABSENT from the AIC one. With the stamp neutered the notify
    appears in both, and the second assertion fails.

    Property verification AND the print->parse roundtrip instrument both stay
    on. The roundtrip used to be dropped here: the parser re-synthesised an
    InCore wrapper around a region after pass 8 had outlined the scope away, so
    print->parse was not structurally equal for any program carrying a
    ``pl.split_aiv`` region. The parser now emits such a region bare inside an
    InCore function, so this path is back under full roundtrip coverage.
    """

    @pl.program
    class P:
        @pl.function
        def kernel(
            self,
            a: pl.Tensor[[16, 64], pl.BF16],
            w: pl.Tensor[[64, 256], pl.BF16],
            win: pld.DistributedTensor[[16, 256], pl.FP32],
            sig: pld.DistributedTensor[[4, 4], pl.INT32],
            out: pl.Out[pl.Tensor[[16, 256], pl.FP32]],
            peer: pl.Scalar[pl.INT32],
        ):
            with pl.at(level=pl.Level.CORE_GROUP):
                ta = pl.load(a, [0, 0], [16, 64])
                tw = pl.load(w, [0, 0], [64, 256])
                acc = pl.matmul(ta, tw, out_dtype=pl.FP32)
                out = pl.store(acc, [0, 0], out)
                for _aiv in pl.split_aiv(2, mode=pl.SplitMode.NONE):  # noqa: B007
                    pld.tensor.put(
                        dst=win,
                        peer=peer,
                        src=out,
                        dst_offsets=[0, 0],
                        src_offsets=[0, 0],
                        shape=[16, 256],
                    )
                    pld.system.notify(
                        target=sig, peer=peer, offsets=[0, 0], value=1, op=pld.NotifyOp.AtomicAdd
                    )
            return out

    verify_and_roundtrip: list[passes.PassInstrument] = [
        passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER),
        make_roundtrip_instrument(),
    ]
    with passes.PassContext(verify_and_roundtrip):
        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(P)

    lanes = {
        str(f.func_type): ir.python_print(f)
        for f in optimized.functions.values()
        if ir.is_incore_type(f.func_type)
    }
    aic = [txt for kind, txt in lanes.items() if "AIC" in kind]
    aiv = [txt for kind, txt in lanes.items() if "AIV" in kind]
    # The kernel really was split — otherwise the assertions below are vacuous.
    assert len(aic) == 1 and len(aiv) == 1, sorted(lanes)
    assert "tile.matmul" in aic[0], aic[0]

    assert "pld.system.notify" in aiv[0], aiv[0]
    assert "pld.system.notify" not in aic[0], aic[0]

    # The transient placement carrier is consumed by ExpandMixedKernel, so it
    # must not survive into the final IR.
    assert "core_placement" not in ir.python_print(optimized)

    incore = [f for f in optimized.functions.values() if ir.is_incore_type(f.func_type)]
    mlir = codegen.PTOCodegen().generate(ir.Program(incore, "kernel", optimized.span))
    assert mlir.count("pto.comm.tnotify(") == 1, mlir


def test_remote_load_fp16_tail_padding_widens_the_peer_view_not_its_strides():
    """The peer view must declare the reserved tail its own slice reaches into.

    An FP16 ``remote_load`` carrying ``allow_physical_tail_padding`` is the
    allreduce chunk loop rounding its read up to a 32-byte boundary, so the
    partition it takes may reach up to 15 elements past the window's logical
    width — into the block the comm domain reserves for exactly this. The op's
    type deducer already widens the source that way.

    Codegen used to build the peer ``make_tensor_view`` from the logical width
    alone, so the emitted view was narrower than the ``partition_view`` sliced
    out of it. PTOAS >= 0.61 verifies a partition against its source and
    rejects that:

        error: 'pto.partition_view' op size at dim 1 (32) exceeds static
               source dim (17)

    The widening applies to the declared extent only. Strides are the real
    memory layout and must not move.
    """
    ty = ir.DistributedTensorType([1, 17], DataType.FP16)

    ib = IRBuilder()
    with ib.function("tail_pad", type=ir.FunctionType.InCore) as f:
        data = f.param("data", ty)
        f.param("data_ctx", ir.CommCtxType.get())
        peer = f.param("peer", ir.ScalarType(DataType.INT32))
        out = f.param("out", ir.TensorType([1, 32], DataType.FP16))
        tile = ib.let(
            "recv",
            dist_tile_ops._remote_load_with_physical_tail_padding(
                data, peer, [0, 0], [1, 32], [1, 32], span=ir.Span.unknown()
            ),
        )
        ib.let("stored", tile_ops.store(tile, [0, 0], out))
        ib.return_stmt()

    program = ir.Program([f.get_result()], "tail_pad", ir.Span.unknown())
    # Hand-built IR carries no memory space; codegen requires one on every tile.
    program = passes.infer_tile_memory_space()(program)
    mlir = codegen.PTOCodegen().generate(program)

    peer_partition = next(
        line for line in mlir.splitlines() if "pto.partition_view" in line and "_peer" in line
    )
    assert "sizes = [%c1_index, %c32_index]" in peer_partition, peer_partition

    # The peer view itself is an anonymous temp, so find it by the SSA name the
    # partition slices from.
    source_ssa = peer_partition.split("pto.partition_view", 1)[1].split(",", 1)[0].strip()
    peer_view = next(
        line
        for line in mlir.splitlines()
        if "pto.make_tensor_view" in line and line.strip().startswith(f"{source_ssa} =")
    )
    # 17 logical + 15 reserved: the partition above asks for 32, so the source
    # has to be at least that wide or it is out of bounds.
    assert "shape = [%c1_index, %c32_index]" in peer_view, peer_view
    # Row stride stays the logical width — widening the declared extent must
    # not relocate row 1.
    assert "strides = [%c17_index, %c1_index]" in peer_view, peer_view


# ---------------------------------------------------------------------------
# V1 asynchronous URMA transfer: pld.tensor.put_async / get_async
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("checks", [False, True])
def test_put_async_emits_urma_helper_call(checks):
    """PUT lowers to one external helper call, with no staging tile.

    V1 deliberately does not lower the async op through
    ``ConvertTensorToTileOps``: the transfer must not allocate UB or emit a
    native ``pto.comm.tput``. The whole lowering is a private ``func.call``
    whose body the Python backend generates per dtype, carrying the base
    pointers, byte offsets, byte count and peer index.
    """

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16, 64], pl.FP16],
            src: pl.Tensor[[16, 64], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.tensor.put_async(dst, peer, src)

    with passes.PassContext([], urma_debug_checks=checks):
        mlir = _generate_mlir_a5(P)

    # Declared once per module, and called once per op.
    declaration = next(
        line for line in mlir.splitlines() if "func.func private @pypto_urma_put_async_f16" in line
    )
    assert "(!pto.ptr<i64>, !pto.ptr<i64>, !pto.ptr<f16>, !pto.ptr<f16>" in declaration, declaration
    assert "i64, i64, i64, i64, i64, i64)" in declaration, declaration

    call = next(line for line in mlir.splitlines() if "func.call @pypto_urma_put_async_f16" in line)
    args = call.split("(", 1)[1].split(")", 1)[0].split(", ")
    assert len(args) == 10
    assert args[4:7] == ["%c0_i64", "%c0_i64", "%c2048_i64"]
    assert args[8:] == (["%c2048_i64"] if checks else ["%c0_i64"]) * 2
    signature = (
        ") : (!pto.ptr<i64>, !pto.ptr<i64>, !pto.ptr<f16>, !pto.ptr<f16>, i64, i64, i64, i64, i64, i64) -> ()"
    )
    assert signature in call, call

    # The full-slice byte count is rows x cols x element bytes = 16 * 64 * 2.
    assert "arith.constant 2048 : i64" in mlir, mlir

    # Async means no native transfer and no staging: the V1 contract forbids
    # both, and either would silently reintroduce synchronous completion.
    assert "pto.comm.tput" not in mlir, mlir
    assert "pto.alloc_tile" not in mlir, mlir


@pytest.mark.parametrize("checks", [False, True])
def test_get_async_uses_the_get_symbol_and_element_bytes(checks):
    """GET shares the emitter but must select the get helper and its own dtype."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pl.Tensor[[8, 32], pl.FP32],
            src: pld.DistributedTensor[[8, 32], pl.FP32],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.tensor.get_async(dst, peer, src)

    with passes.PassContext([], urma_debug_checks=checks):
        mlir = _generate_mlir_a5(P)

    assert "func.func private @pypto_urma_get_async_f32" in mlir, mlir
    call = next(line for line in mlir.splitlines() if "func.call @pypto_urma_get_async_f32" in line)
    assert "!pto.ptr<f32>" in call, call
    args = call.split("(", 1)[1].split(")", 1)[0].split(", ")
    assert args[6] == "%c1024_i64"
    assert args[8:] == (["%c1024_i64"] if checks else ["%c0_i64"]) * 2
    # 8 * 32 * 4 bytes.
    assert "arith.constant 1024 : i64" in mlir, mlir
    assert "pto.comm.tget" not in mlir, mlir


@pytest.mark.parametrize("checks", [False, True])
def test_get_async_plain_tensor_result_preserves_base_pointer(checks):
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pl.Tensor[[8, 32], pl.FP32],
            src: pld.DistributedTensor[[8, 32], pl.FP32],
        ):
            result = pld.tensor.get_async(dst, 1, src)
            pld.tensor.get_async(result, 1, src)

    with passes.PassContext([], urma_debug_checks=checks):
        mlir = _generate_mlir_a5(P)
    calls = [line.strip() for line in mlir.splitlines() if "func.call @pypto_urma_get_async_f32" in line]
    assert len(calls) == 2, mlir
    # Reusing the result must retain both dst's pointer and src's communication context.
    for call in calls:
        args = call.split("(", 1)[1].split(")", 1)[0].split(", ")
        assert args[:4] == ["%__pypto_deferred_raw_args", "%arg2", "%arg1", "%arg0"], mlir


@pytest.mark.parametrize("checks", [False, True])
def test_put_async_subregion_offsets_are_bytes_not_elements(checks):
    """Subregion coordinates become byte offsets through the logical strides.

    Row offset 2 of a ``[16, 64]`` f16 window is element 128, i.e. 256 bytes —
    the helper divides by ``sizeof(T)`` itself, so codegen must send bytes.
    The transfer itself is 4 rows x 64 columns = 512 bytes.
    """

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16, 64], pl.FP16],
            src: pl.Tensor[[16, 64], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.tensor.put_async(
                dst,
                peer,
                src,
                dst_offsets=[2, 0],
                src_offsets=[6, 0],
                shape=[4, 64],
            )

    with passes.PassContext([], urma_debug_checks=checks):
        mlir = _generate_mlir_a5(P)

    assert "arith.constant 256 : i64" in mlir, mlir  # dst: 2 rows x 64 x 2 B
    assert "arith.constant 768 : i64" in mlir, mlir  # src: 6 rows x 64 x 2 B
    assert "arith.constant 512 : i64" in mlir, mlir  # transfer: 4 * 64 * 2 B

    call = next(line for line in mlir.splitlines() if "func.call @pypto_urma_put_async_f16" in line)
    args = call.split("(", 1)[1].split(")", 1)[0].split(", ")
    assert args[4:6] == ["%c256_i64", "%c768_i64"]
    assert args[8:] == (["%c2048_i64"] if checks else ["%c0_i64"]) * 2
    if checks:
        assert f"{args[6]} = arith.select " in mlir
    else:
        assert args[6] == "%c512_i64"


def _transfer_computations(mlir: str, value: str) -> str:
    """Follow only this argument's SSA dependencies, ignoring separate view guards."""
    definitions = dict(re.findall(r"^\s*(%\w+) = (arith\.[^\n]+)", mlir, re.MULTILINE))
    pending = [value]
    lines = []
    while pending:
        name = pending.pop()
        if name in definitions:
            rhs = strip_loc(definitions.pop(name))
            lines.append(f"{name} = {rhs}")
            pending.extend(re.findall(r"%\w+", rhs))
    return "\n".join(lines)


@pytest.mark.parametrize("checks", [False, True])
def test_tensor_async_dynamic_subregion_guards_each_dimension(checks):
    """A dynamic coordinate must be bounded per dimension, not only flattened.

    A 32-wide row slice at a runtime column can be contiguous in bytes yet
    cross into the next row; the guard collapses such a region to a zero byte
    count so the helper rejects it instead of transferring the wrong elements.
    """

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16, 64], pl.FP32],
            src: pl.Tensor[[16, 64], pl.FP32],
            col: pl.Scalar[pl.INT32],
        ):
            pld.tensor.put_async(
                dst,
                1,
                src,
                dst_offsets=[0, 0],
                src_offsets=[0, col],
                shape=[1, 32],
            )

            pld.tensor.get_async(
                src,
                1,
                dst,
                dst_offsets=[0, col],
                src_offsets=[0, 0],
                shape=[1, 32],
            )

    with passes.PassContext([], urma_debug_checks=checks):
        mlir = _generate_mlir_a5(P)

    for op, local_index in (("put", 5), ("get", 4)):
        (operands,) = re.findall(rf"func.call @pypto_urma_{op}_async_f32\(([^)]+)\)", mlir)
        args = operands.split(", ")
        offset = _transfer_computations(mlir, args[local_index])
        assert "arith.index_cast %arg2 : i32 to index" in offset
        assert "%c4_index" in offset
        assert ("arith.maxsi" in offset) is checks
        assert args[8:] == (["%c4096_i64"] if checks else ["%c0_i64"]) * 2
        if checks:
            count = _transfer_computations(mlir, args[6])
            assert "arith.select" in count and ", %c128_i64, %c0_i64 : i64" in count
            # Validate the original column before subtracting it. Clamping here
            # would turn negative coordinates into valid requests.
            assert "arith.maxsi" not in count
            (column,) = re.findall(r"(%\w+) = arith.index_cast %arg2 : i32 to index", count)
            assert f"arith.cmpi sge, {column}, %c0_index" in count
            assert f"arith.cmpi sle, {column}, %c64_index" in count
            (room,) = re.findall(rf"(%\w+) = arith.subi %c64_index, {column} : index", count)
            assert f"arith.cmpi sle, %c32_index, {room}" in count
        else:
            assert args[6] == "%c128_i64"


@pytest.mark.parametrize("checks", [False, True])
def test_urma_dynamic_length_and_endpoint_spans(checks):
    """A dynamic transfer length is needed even when dynamic span calculations are omitted."""
    rows = pl.dynamic("URMA_ROWS")

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pl.Tensor[[rows, 64], pl.BF16],
            src: pld.DistributedTensor[[16, 64], pl.BF16],
            length: pl.Scalar[pl.INT32],
            peer: pl.Scalar[pl.INT64],
        ):
            pld.tensor.get_async(dst, peer, src, dst_offsets=[0, 0], src_offsets=[0, 0], shape=[length, 64])

    with passes.PassContext([], urma_debug_checks=checks):
        mlir = _generate_mlir_a5(P)
    (operands,) = re.findall(r"func.call @pypto_urma_get_async_bf16\(([^)]+)\)", mlir)
    args = operands.split(", ")
    count = _transfer_computations(mlir, args[6])
    assert "%arg2" in count and "%c64_index" in count and "%c2_i64" in count
    assert ("arith.select" in count) is checks
    assert args[7] == "%arg3"
    if checks:
        assert "arith.muli" in _transfer_computations(mlir, args[8])
        assert args[9] == "%c2048_i64"
    else:
        assert args[8:] == ["%c0_i64", "%c0_i64"]


@pytest.mark.parametrize("checks", [False, True])
def test_tensor_async_rejects_overflowing_static_byte_count(checks):
    # The element count fits i64 but its FP32 byte count does not.
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pl.Tensor[[2147483648, 1073741824], pl.FP32],
            src: pld.DistributedTensor[[2147483648, 1073741824], pl.FP32],
        ):
            pld.tensor.get_async(dst, 1, src)

    with (
        passes.PassContext([], urma_debug_checks=checks),
        pytest.raises(ValueError, match="static byte count overflows int64"),
    ):
        _generate_mlir_a5(P)


@pytest.mark.parametrize("checks", [False, True])
def test_urma_static_offset_overflow_with_dynamic_column(checks):
    # A symbolic row limit prevents the IR verifier from bounding this row.
    # The constant row contribution fits i64 in elements but overflows in bytes.
    rows = pl.dynamic("URMA_OFFSET_ROWS")
    row = 1 << 56

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[rows, 64], pl.FP32],
            src: pl.Tensor[[1, 64], pl.FP32],
            col: pl.Scalar[pl.INT32],
        ):
            pld.tensor.put_async(dst, 1, src, dst_offsets=[row, col], src_offsets=[0, 0], shape=[1, 1])

    with (
        passes.PassContext([], urma_debug_checks=checks),
        pytest.raises(ValueError, match="static byte offset overflows int64"),
    ):
        _generate_mlir_a5(P)


@pytest.mark.parametrize("checks", [False, True])
def test_put_async_above_urma_chunk_limit_emits_one_full_extent_call(checks):
    """A15: PyPTO emits one helper call with the full byte count.

    The URMA runtime chunks transfers above ``kUrmaMaxWqeTransferBytes``
    (256 MiB); PyPTO does not. This pins the boundary: a 256 MiB + 4 KiB
    static transfer still lowers to a single ``func.call`` carrying the full
    extent, not a compile-time chunk loop.
    """

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[65537, 1024], pl.FP32],
            src: pld.DistributedTensor[[65537, 1024], pl.FP32],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.tensor.put_async(dst, peer, src)

    with passes.PassContext([], urma_debug_checks=checks):
        mlir = _generate_mlir_a5(P)
    assert mlir.count("func.call @pypto_urma_put_async_f32") == 1, mlir
    # 65537 x 1024 x 4 = 268,439,552 bytes = 256 MiB + 4 KiB.
    assert "arith.constant 268439552 : i64" in mlir, mlir
    assert "pto.comm.tput" not in mlir, mlir


def test_put_async_rejects_non_a5_backend():
    """The URMA adapter is A5-only; a2a3 must fail here, not in device C++."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16, 64], pl.FP16],
            src: pld.DistributedTensor[[16, 64], pl.FP16],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.tensor.put_async(dst, peer, src)

    with pytest.raises(ValueError, match="requires the A5 backend"):
        _generate_mlir(P)


def test_put_async_rejects_subbyte_element_type_before_byte_offset_codegen():
    """BOOL must fail at the async transfer boundary, before byte arithmetic."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[16, 64], pl.BOOL],
            src: pld.DistributedTensor[[16, 64], pl.BOOL],
            peer: pl.Scalar[pl.INT32],
        ):
            pld.tensor.put_async(dst, peer, src)

    with pytest.raises(ValueError, match="byte-sized element types"):
        _generate_mlir_a5(P)


def _urma_get_program(dtype=pl.FP32):
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pl.Tensor[[32], dtype],
            src: pld.DistributedTensor[[64], dtype],
            peer: pl.Scalar[pl.INT32],
        ):
            ctx = pld.system.get_comm_ctx(src)
            session = pld.system.make_session(ctx)
            view = pl.tensor.view(src, [32], offsets=[16])
            if peer > 0:
                for rank in pl.range(peer):
                    after, first = pld.tensor.get_async_event(dst, rank, view, session)
                    _result, second = pld.tensor.get_async_event(after, 0, view, session)
                    pld.system.defer_wait_event(first, session)
                    pld.system.defer_wait_event(second)

    return P


def test_urma_get_reuses_session_and_destination():
    mlir = _generate_mlir_a5(_urma_get_program())
    assert mlir.count("pto.comm.build_urma_session") == 1
    calls = re.findall(r"func.call @pypto_urma_deferred_get_f32\(([^)]+)\)", mlir)
    assert len(calls) == 2
    first, second = (args.split(", ") for args in calls)
    (session,) = re.findall(r"(%\w+), %\w+ = pto.comm.build_urma_session", mlir)
    for ref in (first[2], second[2]):
        assert (
            f"{ref} = builtin.unrealized_conversion_cast {session} : !pto.async_session<urma> "
            'to !emitc.opaque<"pto::comm::AsyncSession&">' in mlir
        )
    assert first[:2] == second[:2] and first[3:-1] == second[3:-1]
    assert first[-1] != second[-1]
    assert "scf.if" in mlir and "scf.for" in mlir
    assert f"{first[5]} = pto.addptr" in mlir
    assert "defer_wait_event" not in strip_loc(mlir)


@pytest.mark.parametrize("trips", [0, 1, 2])
def test_urma_get_pairs_completion_after_pipeline_lowering(trips):
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, window: pl.InOut[pld.DistributedTensor[[64], pl.FP32]]):
            src = pl.tensor.view(window, [32], offsets=[0])
            dst = pl.tensor.view(window, [32], offsets=[32])
            session = pld.system.make_session(pld.get_comm_ctx(window))
            pair = pld.tensor.get_async_event(dst, 1, src, session)
            for _ in pl.pipeline(0, trips, 1, stage=2):
                pld.system.defer_wait_event(pair[1], session)

    # Lowering the single-trip loop leaves one completion for the one submitted GET.
    if trips == 1:
        assert _generate_mlir_a5(P).count("func.call @pypto_urma_deferred_get_f32") == 1
    else:
        diagnostic = "exactly one" if trips == 0 else "unconsumed"
        with pytest.raises(
            Error, match=f"(?s)'MaterializeCommDomainScopes'.*AsyncHandleProvenance.*{diagnostic}"
        ):
            _generate_mlir_a5(P)


def test_urma_get_tensor_projections_share_the_submitted_window_view():
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, window: pl.InOut[pld.DistributedTensor[[64], pl.FP32]]):
            session = pld.system.make_session(pld.get_comm_ctx(window))
            src = pl.tensor.view(window, [32], offsets=[0])
            dst = pl.tensor.view(window, [32], offsets=[32])
            pair = pld.tensor.get_async_event(dst, 1, src, session)
            pld.system.defer_wait_event(pair[1])
            pair_alias = pair  # A tuple copy still borrows the same offset destination.
            first = pair[0]
            second = pair_alias[0]
            _, e1 = pld.tensor.get_async_event(first, 1, src, session)
            pld.system.defer_wait_event(e1)
            _, e2 = pld.tensor.get_async_event(second, 1, src, session)
            pld.system.defer_wait_event(e2)
            pld.system.defer_wait_event(pld.tensor.get_async_event(pair[0], 1, src, session)[1])

    mlir = _generate_mlir_a5(P)
    calls = re.findall(r"func.call @pypto_urma_deferred_get_f32\(([^)]+)\)", mlir)
    assert len(calls) == 4
    (offset,) = re.findall(r"(%\w+) = arith.constant 32 : index", mlir)
    (dst_ptr,) = re.findall(rf"(%\w+) = pto.addptr %\w+, {offset} :", mlir)
    assert all(args.split(", ")[4] == dst_ptr for args in calls)


@pytest.mark.parametrize("elements", [256 << 20, (256 << 20) + 1])
def test_urma_get_event_byte_limit(elements):
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self, dst: pl.Tensor[[elements], pl.UINT8], src: pld.DistributedTensor[[elements], pl.UINT8]
        ):
            session = pld.system.make_session(pld.get_comm_ctx(src))
            _after, event = pld.tensor.get_async_event(dst, 1, src, session)
            pld.system.defer_wait_event(event)

    if elements == 256 << 20:
        assert f"arith.constant {elements} : i64" in _generate_mlir_a5(P)
    else:
        with pytest.raises(ValueError, match="1 byte through 256 MiB"):
            _generate_mlir_a5(P)


@pytest.mark.parametrize("dtype", [pl.FP32, pl.HF8], ids=["fp32", "hf8"])
def test_urma_get_compiles_with_a5_runtime(tmp_path, dtype):
    if not (os.getenv("ASCEND_HOME_PATH") and os.getenv("PTO_ISA_ROOT") and find_ptoas_binary()):
        pytest.skip("Requires PTOAS, CANN and PTO-ISA for A5 kernel compilation")
    pytest.importorskip("simpler_setup")
    from pypto.runtime.kernel_compiler import KernelCompiler  # noqa: PLC0415

    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    program = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(_urma_get_program(dtype))
    files = generate(program, str(tmp_path))
    source = tmp_path / "urma_get.cpp"
    source.write_text(files["kernels/aiv/kernel.cpp"])
    assert KernelCompiler("a5").compile_incore(
        str(source), runtime_name="tensormap_and_ringbuffer", pto_isa_root=os.environ["PTO_ISA_ROOT"]
    )


def test_urma_ub_scratch_preserves_explicit_submit_output(tmp_path):
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def fetch(
            self, src: pld.DistributedTensor[[1, 32], pl.FP32], dst: pl.Out[pl.Tensor[[1, 32], pl.FP32]]
        ) -> pl.Tensor[[1, 32], pl.FP32]:
            session = pld.system.make_session(pld.get_comm_ctx(src))
            result, event = pld.tensor.get_async_event(dst, 1, src, session)
            pld.system.defer_wait_event(event)
            return result

        @pl.function(type=pl.FunctionType.InCore)
        def consume(
            self, x: pl.Tensor[[1, 32], pl.FP32], out: pl.Out[pl.Tensor[[1, 32], pl.FP32]]
        ) -> pl.Tensor[[1, 32], pl.FP32]:
            tile = pl.load(x, [0, 0], [1, 32])
            return pl.store(tile, [0, 0], out)

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(
            self,
            src: pld.DistributedTensor[[1, 32], pl.FP32],
            dst: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
            out: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
        ):
            with pl.manual_scope():
                result, tid = pl.submit(self.fetch, src, dst)
                _copy, _tid = pl.submit(self.consume, result, out, deps=[tid])

    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    program = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(P)
    # Session-local UB must not change a Submit result or move its task ID.
    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.SignatureContractValid)
    passes.verify_properties(props, program, "URMA scratch injection")
    fetch = program.get_function("fetch")
    assert fetch is not None
    assert len(fetch.params) == 3
    assert isinstance(fetch.params[-1].type, ir.CommCtxType)
    assert len(fetch.return_types) == 1
    files = generate(program, str(tmp_path), skip_ptoas=True)
    orch = files["orchestration/chip.cpp"]
    assert orch.count(".add_output(") == 2, orch
    assert "add_output(ext_dst)" in orch, orch
    assert "add_input(ext_dst)" in orch, orch


def test_urma_get_mix_members_omit_gm_scratch(tmp_path):
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.AIC)
        def cube(
            self,
            dst: pl.Tensor[[32], pl.FP32],
            src: pld.DistributedTensor[[32], pl.FP32],
            peer: pl.Scalar[pl.INT32],
        ):
            return

        @pl.function(type=pl.FunctionType.AIV)
        def vector(
            self,
            dst: pl.Tensor[[32], pl.FP32],
            src: pld.DistributedTensor[[32], pl.FP32],
            peer: pl.Scalar[pl.INT32],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(src))
            _dst, event = pld.tensor.get_async_event(dst, peer, src, session)
            pld.system.defer_wait_event(event)

        @pl.function(type=pl.FunctionType.Group)
        def group(
            self,
            dst: pl.Tensor[[32], pl.FP32],
            src: pld.DistributedTensor[[32], pl.FP32],
            peer: pl.Scalar[pl.INT32],
        ):
            self.cube(dst, src, peer)
            self.vector(dst, src, peer)

    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    program = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(P)
    for name in ("cube", "vector", "group"):
        func = program.get_function(name)
        assert func is not None
        # Only the two endpoints and peer are user data. Contexts are a suffix.
        assert len([p for p in func.params if not isinstance(p.type, ir.CommCtxType)]) == 3
    if not (os.getenv("ASCEND_HOME_PATH") and os.getenv("PTO_ISA_ROOT") and find_ptoas_binary()):
        pytest.skip("Requires PTOAS, CANN and PTO-ISA to compile MIX wrappers")
    pytest.importorskip("simpler_setup")
    from pypto.runtime.kernel_compiler import KernelCompiler  # noqa: PLC0415

    files = generate(program, str(tmp_path))
    compiler = KernelCompiler("a5")
    for core, member in (("aic", "cube"), ("aiv", "vector")):
        wrapper = tmp_path / f"{member}.cpp"
        wrapper.write_text(files[f"kernels/{core}/{member}.cpp"])
        assert compiler.compile_incore(
            str(wrapper),
            core_type=core,
            runtime_name="tensormap_and_ringbuffer",
            pto_isa_root=os.environ["PTO_ISA_ROOT"],
        )


def _controlled_get_program():
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, dst: pl.Tensor[[32], pl.FP32], src: pld.DistributedTensor[[32], pl.FP32]):
            ctx = pld.system.get_comm_ctx(src)
            session = pld.system.make_session(ctx)
            session.set_config(
                cqe_policy=pld.UrmaCqePolicy.NoCqe, submit_mode=pld.AsyncSubmitMode.Defer, batch_size=4
            )
            after, _prefix = pld.tensor.get_async_event(dst, 1, src, session)
            session.set_config(
                cqe_policy=pld.UrmaCqePolicy.Final, submit_mode=pld.AsyncSubmitMode.DeferAndSubmit
            )
            final = pld.tensor.get_async_event(after, 1, src, session)
            pld.system.wait_event(final[1])
            # The default handle must retain task-owned completion on the shared queue.
            default = pld.system.make_session(ctx)
            _, event = pld.tensor.get_async_event(after, 1, src, default)
            pld.system.defer_wait_event(event, default)

    return P


def _urma_session_controls(mlir: str) -> list[tuple[int, ...]]:
    values = {name: int(value) for name, value in re.findall(r"(%\w+) = arith.constant (\d+) : i32", mlir)}
    constants = {
        name: values[source]
        for name, source in re.findall(
            r"(%\w+) = builtin.unrealized_conversion_cast (%\w+) : i32 to ui32", mlir
        )
    }
    controls = re.findall(
        r"func.call @pypto_urma_set_(?:session|view)_config\(%\w+, (%\w+), (%\w+), (%\w+)\)", mlir
    )
    return [tuple(constants[arg] for arg in args) for args in controls]


def test_controlled_get_routes_each_submission_and_wait():
    mlir = _generate_mlir_a5(_controlled_get_program())
    assert mlir.count("pto.comm.build_urma_session") == 1
    assert mlir.count("func.call @pypto_urma_select_policy") == 3
    assert mlir.count("func.call @pypto_urma_native_get_f32") == 2
    assert mlir.count("func.call @pypto_urma_wait_event") == 1
    assert mlir.count("func.call @pypto_urma_deferred_get_f32") == 1
    assert _urma_session_controls(mlir) == [(0, 1, 4), (2, 2, 2**32 - 1)]


def test_configured_get_after_loop_uses_updated_batch_size():
    """The second post reaches the new threshold and publishes both waitable GETs."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, window: pld.DistributedTensor[[32], pl.FP32], local: pl.Tensor[[64], pl.FP32]):
            session = pld.system.make_session(pld.get_comm_ctx(window))
            a = pl.tensor.view(local, [32], offsets=[0])
            b = pl.tensor.view(local, [32], offsets=[32])
            session.set_config(submit_mode=pld.AsyncSubmitMode.Defer, batch_size=8)
            _, first = pld.tensor.get_async_event(a, 1, window, session)
            for i in pl.range(2):
                session.set_config(submit_mode=pld.AsyncSubmitMode.Defer, batch_size=2)
            _, second = pld.tensor.get_async_event(b, 1, window, session)
            pld.system.wait_event(first)
            pld.system.wait_event(second)

    mlir = _generate_mlir_a5(P)
    assert _urma_session_controls(mlir) == [(1, 1, 8), (1, 1, 2)]
    ops = re.findall(r"scf\.for|func.call @pypto_urma_(?:set_session_config|native_get_f32|wait_event)", mlir)
    setter = "func.call @pypto_urma_set_session_config"
    submit = "func.call @pypto_urma_native_get_f32"
    wait = "func.call @pypto_urma_wait_event"
    assert ops == [setter, submit, "scf.for", setter, submit, wait, wait]


def test_configured_put_loop_uses_session_policy():
    """The reference batch has two ordered policy writes and one covering wait."""
    from pypto.backend.pto_backend import _generate_urma_transfer_adapter  # noqa: PLC0415

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, window: pld.DistributedTensor[[4096], pl.FP32], local: pl.Tensor[[4096], pl.FP32]):
            session = pld.system.make_session(pld.get_comm_ctx(window))
            alias = session
            alias.set_config(
                cqe_policy=pld.UrmaCqePolicy.NoCqe, submit_mode=pld.AsyncSubmitMode.Defer, batch_size=16
            )
            for i in pl.range(15):
                dst = pl.tensor.view(window, [256], offsets=[i * 256])
                src = pl.tensor.view(local, [256], offsets=[i * 256])
                pld.tensor.put_async_event(dst, 1, src, session=session)
            pld.system.set_session_config(
                session, cqe_policy=pld.UrmaCqePolicy.Final, submit_mode=pld.AsyncSubmitMode.DeferAndSubmit
            )
            last_dst = pl.tensor.view(window, [256], offsets=[3840])
            last_src = pl.tensor.view(local, [256], offsets=[3840])
            _, event = pld.tensor.put_async_event(last_dst, 1, last_src, session=alias)
            pld.system.wait_event(event)

    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(P)
    mlir = codegen.PTOCodegen().generate(optimized)
    assert mlir.count("pto.comm.build_urma_session") == 1
    ops = re.findall(r"scf\.for|func.call @pypto_urma_(?:set_session_config|native_put_f32|wait_event)", mlir)
    setter = "func.call @pypto_urma_set_session_config"
    submit = "func.call @pypto_urma_native_put_f32"
    assert ops == [setter, "scf.for", submit, setter, submit, "func.call @pypto_urma_wait_event"]
    assert _urma_session_controls(mlir) == [(0, 1, 16), (2, 2, 2**32 - 1)]
    func = optimized.get_function("kernel")
    assert func is not None
    adapter = _generate_urma_transfer_adapter(func)
    assert "return pypto_urma_submit<true, true>(args, comm, session, dst, src, bytes, peer);" in adapter
    native = adapter.split("AsyncEvent pypto_urma_submit(", 1)[1].split("return event;", 1)[0]
    assert "TPUT_ASYNC" in native
    assert "pypto_urma_set_" not in native and "batchSize" not in native


def test_merged_urma_handles_only_keep_settings_observed_by_their_own_posts():
    """A PUT on the second handle does not consume the first handle's pending policy."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, window: pld.DistributedTensor[[32], pl.FP32], local: pl.Tensor[[32], pl.FP32]):
            ctx = pld.get_comm_ctx(window)
            first = pld.system.make_session(ctx)
            second = pld.system.make_session(ctx)
            first.set_config(batch_size=8)
            second.set_config(batch_size=4)
            _remote, posted = pld.tensor.put_async_event(window, 1, local, session=second)
            pld.system.wait_event(posted)
            first.set_config(batch_size=2)
            _, done = pld.tensor.get_async_event(local, 1, window, session=first)
            pld.system.wait_event(done)

    mlir = _generate_mlir_a5(P)
    assert mlir.count("pto.comm.build_urma_session") == 1
    assert _urma_session_controls(mlir) == [(1, 0, 4), (1, 0, 2)]


@pytest.mark.parametrize(
    "body, expected_batches",
    [
        ("if n > 0:\n            s.set_config(batch_size=4)", [2]),
        (
            "for i in pl.range(n):\n"
            "            _, prev = pld.tensor.get_async_event(local, 1, window, s)\n"
            "            pld.system.wait_event(prev)\n"
            "            s.set_config(batch_size=4)",
            [8, 4, 2],
        ),
    ],
    ids=["overwritten-after-branch", "loop-carried-policy"],
)
def test_session_config_coalescing_across_control_flow(body, expected_batches):
    program = pl.parse_program(f"""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, window: pld.DistributedTensor[[32], pl.FP32], local: pl.Tensor[[32], pl.FP32],
               n: pl.Scalar[pl.INT32]):
        s = pld.system.make_session(pld.get_comm_ctx(window))
        s.set_config(batch_size=8)
        {body}
        s.set_config(batch_size=2)
        _, done = pld.tensor.get_async_event(local, 1, window, s)
        pld.system.wait_event(done)
""")
    mlir = _generate_mlir_a5(program)
    assert _urma_session_controls(mlir) == [(1, 0, batch) for batch in expected_batches]


def test_interleaved_urma_handles_select_their_own_policy():
    """Set both policies first, then alternate between the handles on one queue."""

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, window: pld.DistributedTensor[[32], pl.FP32], local: pl.Tensor[[32], pl.FP32]):
            ctx = pld.get_comm_ctx(window)
            first = pld.system.make_session(ctx)
            second = pld.system.make_session(ctx)
            alias = first
            alias.set_config(
                cqe_policy=pld.UrmaCqePolicy.NoCqe, submit_mode=pld.AsyncSubmitMode.Defer, batch_size=8
            )
            second.set_config(
                cqe_policy=pld.UrmaCqePolicy.Final,
                submit_mode=pld.AsyncSubmitMode.DeferAndSubmit,
                batch_size=2,
            )
            for i in pl.range(2):
                pld.tensor.put_async_event(window, 1, local, session=first)
                _, event = pld.tensor.put_async_event(window, 1, local, session=second)
                pld.system.wait_event(event, second)

    mlir = _generate_mlir_a5(P)
    assert mlir.count("pto.comm.build_urma_session") == 1
    assert _urma_session_controls(mlir) == [(0, 1, 8), (2, 2, 2)]
    setters, loop = mlir.split("scf.for", 1)
    assert "func.call @pypto_urma_set_view_config" not in loop
    refs = dict(re.findall(r"(%\w+) = builtin.unrealized_conversion_cast (%\w+) :", mlir))
    writes = re.findall(r"func.call @pypto_urma_set_view_config\((%\w+),", setters)
    selects = re.findall(r"func.call @pypto_urma_select_policy\((%\w+), (%\w+)\)", loop)
    assert len(writes) == len(selects) == 2
    assert refs[writes[0]] != refs[writes[1]]
    assert [refs[policy] for _, policy in selects] == [refs[write] for write in writes]
    assert refs[selects[0][0]] == refs[selects[1][0]]


def test_session_config_aliases_and_reset_keep_independent_policies():
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, window: pld.DistributedTensor[[32], pl.FP32], local: pl.Tensor[[32], pl.FP32]):
            ctx = pld.get_comm_ctx(window)
            first = pld.system.make_session(ctx)
            second = pld.system.make_session(ctx)
            writer = second
            reader = second
            writer.set_config()
            _, a = pld.tensor.get_async_event(local, 1, window, session=reader)
            pld.system.wait_event(a)
            _window, b = pld.tensor.put_async_event(window, 1, local, session=second)
            pld.system.wait_event(b)
            _, c = pld.tensor.get_async_event(local, 1, window, session=first)
            pld.system.defer_wait_event(c)

    mlir = _generate_mlir_a5(P)
    assert mlir.count("pto.comm.build_urma_session") == 1
    assert mlir.count("func.call @pypto_urma_select_policy") == 3
    assert _urma_session_controls(mlir) == [(1, 0, 2**32 - 1)]
    assert mlir.count("func.call @pypto_urma_native_get_f32") == 1
    assert mlir.count("func.call @pypto_urma_native_put_f32") == 1
    assert mlir.count("func.call @pypto_urma_wait_event") == 2
    assert mlir.count("func.call @pypto_urma_deferred_get_f32") == 1


def _controlled_put_program():
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[32], pl.FP32],
            src: pld.DistributedTensor[[32], pl.FP32],
        ):
            ctx = pld.system.get_comm_ctx(dst)
            session = pld.system.make_session(ctx)
            session.set_config(
                cqe_policy=pld.UrmaCqePolicy.NoCqe, submit_mode=pld.AsyncSubmitMode.Defer, batch_size=4
            )
            after, _prefix = pld.tensor.put_async_event(dst, 1, src, session)
            session.set_config(
                cqe_policy=pld.UrmaCqePolicy.Final, submit_mode=pld.AsyncSubmitMode.DeferAndSubmit
            )
            final = pld.tensor.put_async_event(after, 1, src, session)
            pld.system.wait_event(final[1])
            # The default handle must retain task-owned completion on the shared queue.
            default = pld.system.make_session(ctx)
            _, event = pld.tensor.put_async_event(after, 1, src, default)
            pld.system.defer_wait_event(event, default)

    return P


def test_controlled_put_routes_each_submission_and_wait():
    mlir = _generate_mlir_a5(_controlled_put_program())
    assert mlir.count("pto.comm.build_urma_session") == 1
    assert mlir.count("func.call @pypto_urma_select_policy") == 3
    assert mlir.count("func.call @pypto_urma_native_put_f32") == 2
    assert mlir.count("func.call @pypto_urma_wait_event") == 1
    assert mlir.count("func.call @pypto_urma_deferred_put_f32") == 1
    assert _urma_session_controls(mlir) == [(0, 1, 4), (2, 2, 2**32 - 1)]


def test_controlled_put_adapter_maps_controls_without_rodata_tables():
    from pypto.backend.pto_backend import _generate_urma_transfer_adapter  # noqa: PLC0415

    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    try:
        program = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(_controlled_put_program())
        func = program.get_function("kernel")
        assert func is not None
        adapter = _generate_urma_transfer_adapter(func)
    finally:
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend910)
    assert "pypto_urma_native_put_f32" in adapter
    assert "uint32_t policy, uint32_t mode, uint32_t batch_size" in adapter
    assert "pypto_urma_submit<true, true>(args, comm, session, dst, src, bytes, peer)" in adapter
    assert "pypto_urma_submit<true, false>(args, comm, session, dst, src, bytes, peer);" in adapter
    assert "policies[" not in adapter
    assert "modes[" not in adapter


def _urma_native_event_pairs(
    mlir: str, direction: str
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Compare each wait's event slot and session with the submission that populated them."""
    refs = dict(re.findall(r"(%\w+) = builtin.unrealized_conversion_cast (%\w+) : !pto.async_session", mlir))
    slots = dict(re.findall(r"emitc\.assign (%\w+) : \S+ to (%\w+) :", mlir))
    submits = [
        (slots[event], refs[ref])
        for event, ref in re.findall(
            rf"(%\w+) = func.call @pypto_urma_native_{direction}_f32\(%\w+, %\w+, (%\w+),", mlir
        )
    ]
    waits = [
        (slot, refs[ref])
        for slot, ref in re.findall(
            r"func.call @pypto_urma_wait_event\(%__pypto_deferred_raw_args, (%\w+), (%\w+)\)", mlir
        )
    ]
    return submits, waits


def test_default_get_wait_uses_submitting_session():
    # The two sessions take their contexts from *different* remote windows. They were once
    # both built on `src`'s context, which made them interchangeable: MaterializeAsyncSessions
    # keys reuse on (engine, originating window), so two constructions on one window collapse
    # to one and the "distinct submitting sessions" assertion below stopped describing
    # anything. Distinct windows keep the two sessions genuinely distinct, so the
    # wait-to-submitter binding stays observable.
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pl.Tensor[[32], pl.FP32],
            second: pl.Tensor[[32], pl.FP32],
            src: pld.DistributedTensor[[32], pl.FP32],
            second_src: pld.DistributedTensor[[32], pl.FP32],
            out: pl.Out[pl.Tensor[[1], pl.FP32]],
        ):
            ctx = pld.system.get_comm_ctx(src)
            second_ctx = pld.system.get_comm_ctx(second_src)
            first_session = pld.system.make_session(ctx)
            second_session = pld.system.make_session(second_ctx)
            pair = pld.tensor.get_async_event(dst, 1, src, first_session)
            second_event = pld.tensor.get_async_event(second, 1, second_src, second_session)[1]
            pair_alias = pair
            event = pair_alias[1]
            alias = event
            pld.system.wait_event(second_event, second_session)
            pld.system.wait_event(alias)
            pl.write(out, [0], pl.read(dst, [0]) + pl.read(second, [0]))

    mlir = _generate_mlir_a5(P)
    submits, waits = _urma_native_event_pairs(mlir, "get")
    assert len(submits) == 2 and submits[0][1] != submits[1][1]
    assert waits == submits[::-1]
    assert mlir.count("pto.cmo.cacheinvalid all") == 1
    after_wait = mlir.rsplit("func.call @pypto_urma_wait_event", 1)[1]
    before_read = after_wait[: after_wait.index("pto.load ")]
    assert "pto.cmo.cacheinvalid all" in before_read
    assert "pto.fence.barrier_all" not in before_read
    assert "func.call @pypto_urma_deferred_get_" not in mlir


def test_get_no_cqe_without_final_still_submits():
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, dst: pl.Tensor[[32], pl.FP32], src: pld.DistributedTensor[[32], pl.FP32]):
            session = pld.system.make_session(pld.system.get_comm_ctx(src))
            session.set_config(cqe_policy=pld.UrmaCqePolicy.NoCqe)
            pld.tensor.get_async_event(dst, 1, src, session)

    mlir = _generate_mlir_a5(P)
    assert mlir.count("func.call @pypto_urma_native_get_f32") == 1
    assert "func.call @pypto_urma_wait_event" not in mlir


@pytest.mark.parametrize(("direction", "deferred"), [("put", "deferred_put"), ("get", "deferred_get")])
def test_tensor_events_reuse_urma_wrappers(direction, deferred):
    """Reuse wrappers across repeated submissions with explicit and inferred wait sessions."""
    from pypto.backend.pto_backend import _generate_urma_transfer_adapter  # noqa: PLC0415

    name = f"pld.tensor.{direction}_async_event"
    assert pl.capabilities.is_supported(name, backend.get_backend_instance(BackendType.Ascend950))
    assert not pl.capabilities.is_supported(name, BackendType.Ascend910, param="URMA")
    dst, src = ("remote", "local") if direction == "put" else ("local", "remote")
    program = pl.parse_program(f"""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, window: pld.DistributedTensor[[128], pl.FP32], local: pl.Tensor[[32], pl.FP32]):
        ctx = pld.get_comm_ctx(window)
        session = pld.system.make_session(ctx)
        peer = 1 - pld.rank(ctx)
        remote = pl.tensor.view(window, [32], offsets=[32])
        _, a = pld.tensor.{direction}_async_event({dst}, peer, {src}, session=session)
        pld.system.wait_event(a)
        _, b = pld.tensor.{direction}_async_event({dst}, peer, {src}, session)
        pld.system.wait_event(b, session)
        _, c = pld.tensor.{direction}_async_event({dst}, peer, {src}, session=session)
        pld.system.defer_wait_event(c)
        _, d = pld.tensor.{direction}_async_event({dst}, peer, {src}, session)
        pld.system.defer_wait_event(d, session)
""")
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
    mlir = codegen.PTOCodegen().generate(optimized)
    assert mlir.count("pto.comm.build_urma_session") == 1
    submits, waits = _urma_native_event_pairs(mlir, direction)
    assert len(submits) == 2 and submits == waits
    assert mlir.count(f"func.call @pypto_urma_{deferred}_f32") == 2
    func = optimized.get_function("kernel")
    assert func is not None
    adapter = _generate_urma_transfer_adapter(func)
    for symbol in (f"native_{direction}", deferred):
        assert adapter.count(f"pypto_urma_{symbol}_f32(") == 1


def _mixed_put_program():
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self, dst: pld.DistributedTensor[[32], pl.FP32], src: pld.DistributedTensor[[32], pl.FP32]
        ):
            session = pld.system.make_session(pld.system.get_comm_ctx(dst))
            after, first = pld.tensor.put_async_event(dst, 1, src, session)
            pld.system.wait_event(first)
            after, second = pld.tensor.put_async_event(after, 1, src, session)
            pld.system.wait_event(second, session)
            _, last = pld.tensor.put_async_event(after, 1, src, session)
            pld.system.defer_wait_event(last)

    return P


def _urma_wait_before_loop_program():
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            window: pld.DistributedTensor[[64], pl.FP32],
            src: pl.Tensor[[32], pl.FP32],
            dst: pl.InOut[pl.Tensor[[32], pl.FP32]],
            log: pl.InOut[pl.Tensor[[2], pl.INT32]],
            n: pl.Scalar[pl.INT32],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(window))
            send_to = pl.tensor.view(window, [32], offsets=[0])
            fetch_from = pl.tensor.view(window, [32], offsets=[32])
            sent = pld.tensor.put_async_event(send_to, 1, src, session)[1]
            fetched = pld.tensor.get_async_event(dst, 1, fetch_from, session)[1]
            put_ok = pld.system.wait_event(sent)
            get_ok = pld.system.wait_event(fetched, session)
            for i in pl.range(n):
                if put_ok and get_ok:
                    pl.write(log, [i], 99)

    return P


@pytest.mark.ptoas_compile
def test_urma_native_calls_stay_before_success_flag_loop(tmp_path):
    """Only the flag reads may repeat. Even for n=0 both requests must post before either wait."""
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")

    backend.reset_for_testing()
    ir.compile(_urma_wait_before_loop_program(), output_dir=str(tmp_path), backend_type=BackendType.Ascend950)
    # PTOAS #1817 can sink a single-use call into its consumer even when the .pto order is correct.
    body = (tmp_path / "ptoas/kernel.cpp").read_text().split("void kernel(", 1)[1]
    calls = re.findall(r"\b(pypto_urma_native_\w+|pypto_urma_wait_event|for)\s*\(", body)
    assert calls == [
        "pypto_urma_native_put_f32",
        "pypto_urma_native_get_f32",
        "pypto_urma_wait_event",
        "pypto_urma_wait_event",
        "for",
    ]


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    "program_factory",
    [_controlled_get_program, _mixed_put_program, _urma_wait_before_loop_program],
)
@pytest.mark.parametrize("runtime_name", ["tensormap_and_ringbuffer", "host_build_graph"])
def test_urma_native_wait_compiles_with_a5_runtime(tmp_path, program_factory, runtime_name):
    if not (os.getenv("ASCEND_HOME_PATH") and os.getenv("PTO_ISA_ROOT") and find_ptoas_binary()):
        pytest.skip("Requires PTOAS, CANN and PTO-ISA for A5 kernel compilation")
    pytest.importorskip("simpler_setup")
    from pypto.runtime.kernel_compiler import KernelCompiler  # noqa: PLC0415

    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    program = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program_factory())
    source = tmp_path / "native_wait.cpp"
    source.write_text(generate(program, str(tmp_path))["kernels/aiv/kernel.cpp"])
    assert KernelCompiler("a5").compile_incore(
        str(source), runtime_name=runtime_name, pto_isa_root=os.environ["PTO_ISA_ROOT"]
    )


def _urma_put_program():
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[64], pl.FP32],
            src: pld.DistributedTensor[[32], pl.FP32],
            peer: pl.Scalar[pl.INT32],
        ):
            ctx = pld.system.get_comm_ctx(dst)
            session = pld.system.make_session(ctx)
            view = pl.tensor.view(dst, [32], offsets=[16])
            if peer > 0:
                for rank in pl.range(peer):
                    after, first = pld.tensor.put_async_event(view, rank, src, session)
                    _result, second = pld.tensor.put_async_event(after, 0, src, session)
                    pld.system.defer_wait_event(first, session)
                    pld.system.defer_wait_event(second)

    return P


def test_urma_put_emits_its_adapter_and_wrapper():
    """The emitted MLIR names a symbol the generated C++ must actually define.

    The codegen tests below assert on ``func.call @pypto_urma_deferred_put_f32`` in
    MLIR, which comes from the Ascend op registry. The definition comes from a
    different file, so a wrapper routed into the wrong bucket, or a dropped
    ``_URMA_EVENT_ADAPTER``, leaves the call referring to nothing and is caught
    only by the device compiler, which the unit lanes skip.
    """
    from pypto.backend.pto_backend import _generate_urma_transfer_adapter  # noqa: PLC0415

    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(_urma_put_program())
    func = optimized.get_function("kernel")
    assert func is not None
    adapter = _generate_urma_transfer_adapter(func)
    assert "pypto_urma_deferred_put_f32" in adapter
    assert "pypto_urma_submit<true, false>(args, comm, session, dst, src, bytes, peer);" in adapter
    assert "pypto_urma_set_deferred_defaults" not in adapter
    assert "GatherSegment" not in adapter and "DcciCachelines" not in adapter
    assert "UrmaTput(destination, source, session.contextGm, rank)" in adapter
    rebase = adapter.index("simpler::urma::peer_mr_ptr<uint8_t>")
    assert adapter.index("nbytes <= 0 || nbytes > (256LL << 20)") < rebase
    assert adapter.index("static_cast<uint64_t>(nbytes) > comm->winSize - offset") < rebase
    assert "static_cast<uint64_t>(peer) >= comm->rankNum" in adapter
    # InsertCommFence orders payload writes. No descriptor needs publication.
    assert "pipe_barrier(PIPE_ALL);" not in adapter


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("case", ["put", "put_and_get", "native_get_then_put"])
def test_urma_public_compile_shares_wqe_scratch(tmp_path, case):
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")

    with_get = case == "put_and_get"
    with_native_get = case == "native_get_then_put"

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def transfer(
            self, src: pl.Tensor[[32], pl.FP32], window: pl.InOut[pld.DistributedTensor[[96], pl.FP32]]
        ):
            session = pld.system.make_session(pld.get_comm_ctx(window))
            destination = pl.tensor.view(window, [32], offsets=[0])
            if with_native_get:
                remote_src = pl.tensor.view(window, [32], offsets=[32])
                local_dst = pl.tensor.view(window, [32], offsets=[64])
                native = pld.system.make_session(pld.get_comm_ctx(window))
                native.set_config(
                    cqe_policy=pld.UrmaCqePolicy.Final,
                    submit_mode=pld.AsyncSubmitMode.DeferAndSubmit,
                )
                _, event = pld.tensor.get_async_event(local_dst, 1, remote_src, native)
                pld.system.wait_event(event)
            _, sent = pld.tensor.put_async_event(destination, 1, src, session)
            pld.system.defer_wait_event(sent, session)
            if with_get:
                remote = pl.tensor.view(window, [32], offsets=[32])
                local = pl.tensor.view(window, [32], offsets=[64])
                _, fetched = pld.tensor.get_async_event(local, 1, remote, session)
                pld.system.defer_wait_event(fetched, session)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, src: pl.Tensor[[32], pl.FP32], window: pl.InOut[pld.DistributedTensor[[96], pl.FP32]]):
            self.transfer(src, window)

    # Compile through PTOAS. A merged logical handle keeps its own policy
    # while all native and deferred posts borrow the physical queue's UB.
    backend.reset_for_testing()
    compiled = ir.compile(P, output_dir=str(tmp_path), backend_type=BackendType.Ascend950)
    orch = (compiled.output_dir / "orchestration/main.cpp").read_text()
    assert ".add_output(" not in orch, orch
    source = (compiled.output_dir / "kernels/aiv/transfer.cpp").read_text()
    assert "GatherSegment" not in source
    assert "pypto_urma_deferred_put_f32(" in source
    assert ("pypto_urma_deferred_get_f32(" in source) == with_get
    assert ("pypto_urma_native_get_f32(" in source) == with_native_get
    (tile,) = re.findall(r"BuildAsyncSession<pto::comm::DmaEngine::URMA>\(\w+, (\w+), \w+\)", source)
    assert re.search(rf"Tile<TileType::Vec, uint8_t, 1, 2048, [^>]+> {tile}\b", source)
    uses = re.findall(r"pypto_urma_(?:native|deferred)_(?:get|put)_f32\(\w+, \w+, \w+, (\w+),", source)
    assert uses == [tile] * (1 + int(with_get or with_native_get))
    if with_native_get:
        assert "policies[" not in source
        assert "modes[" not in source


def test_urma_put_orders_producer_store_before_submission():
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            inp: pl.Tensor[[1, 32], pl.FP32],
            window: pl.InOut[pld.DistributedTensor[[2, 32], pl.FP32]],
        ):
            session = pld.system.make_session(pld.system.get_comm_ctx(window))
            src = pl.tensor.view(window, [1, 32], offsets=[0, 0])
            dst = pl.tensor.view(window, [1, 32], offsets=[1, 0])
            src = pl.store(pl.load(inp, [0, 0], [1, 32]), [0, 0], src)
            _, event = pld.tensor.put_async_event(dst, 1, src, session)
            pld.system.defer_wait_event(event, session)

    mlir = _generate_mlir_a5(P)
    store = mlir.index("pto.tstore")
    submit = mlir.index("func.call @pypto_urma_deferred_put_f32", store)
    producer_release = mlir[store:submit]
    assert producer_release.index("pto.cmo.cacheinvalid") < producer_release.index(
        "pto.fence.barrier_all #pto.fence_scope<gm>"
    ), mlir


@pytest.mark.parametrize(
    "scenario",
    [
        "readonly",
        "readonly_distributed",
        "store",
        "alias",
        "repeat",
        "rewrite",
        "existing_fence",
        "registered_mscatter",
        "aliasable_param_write",
    ],
)
def test_urma_put_payload_release_placement(scenario):
    @pl.program
    class Probe:
        @pl.function(type=pl.FunctionType.InCore)
        def readonly(
            self,
            inp: pl.Tensor[[1, 32], pl.FP32],
            scratch: pl.Tensor[[1, 32], pl.FP32],
            dst: pl.InOut[pld.DistributedTensor[[2, 32], pl.FP32]],
        ):
            session = pld.system.make_session(pld.system.get_comm_ctx(dst))
            src = scratch
            row = pl.tensor.view(dst, [1, 32], offsets=[0, 0])
            _, first = pld.tensor.put_async_event(row, 1, src, session)
            pld.system.defer_wait_event(first, session)

        @pl.function(type=pl.FunctionType.InCore)
        def readonly_distributed(
            self,
            src: pld.DistributedTensor[[2, 32], pl.FP32],
            dst: pl.InOut[pld.DistributedTensor[[2, 32], pl.FP32]],
        ):
            session = pld.system.make_session(pld.system.get_comm_ctx(dst))
            _, event = pld.tensor.put_async_event(dst, 1, src, session)
            pld.system.defer_wait_event(event, session)

        @pl.function(type=pl.FunctionType.InCore)
        def store(
            self,
            inp: pl.Tensor[[1, 32], pl.FP32],
            scratch: pl.InOut[pl.Tensor[[1, 32], pl.FP32]],
            dst: pl.InOut[pld.DistributedTensor[[2, 32], pl.FP32]],
        ):
            session = pld.system.make_session(pld.system.get_comm_ctx(dst))
            src = pl.store(pl.load(inp, [0, 0], [1, 32]), [0, 0], scratch)
            row = pl.tensor.view(dst, [1, 32], offsets=[0, 0])
            _, first = pld.tensor.put_async_event(row, 1, src, session)
            pld.system.defer_wait_event(first, session)

        @pl.function(type=pl.FunctionType.InCore)
        def aliasable_param_write(
            self,
            inp: pl.Tensor[[1, 32], pl.FP32],
            scratch: pl.InOut[pl.Tensor[[1, 32], pl.FP32]],
            other: pl.InOut[pl.Tensor[[1, 32], pl.FP32]],
            dst: pl.InOut[pld.DistributedTensor[[2, 32], pl.FP32]],
        ):
            session = pld.system.make_session(pld.system.get_comm_ctx(dst))
            # The store lands in `other` and the PUT reads `scratch`. They are
            # distinct parameters, which is NOT evidence of distinct storage:
            # PyPTO has no runtime `noalias` contract, so the caller may bind
            # both to one allocation. Skipping the release here would let the
            # peer read a stale or half-written payload, so the store must
            # still be published before submission.
            pl.store(pl.load(inp, [0, 0], [1, 32]), [0, 0], other)
            row = pl.tensor.view(dst, [1, 32], offsets=[0, 0])
            _, first = pld.tensor.put_async_event(row, 1, scratch, session)
            pld.system.defer_wait_event(first, session)

        @pl.function(type=pl.FunctionType.InCore)
        def alias(
            self,
            inp: pl.Tensor[[1, 32], pl.FP32],
            scratch: pl.InOut[pl.Tensor[[1, 32], pl.FP32]],
            dst: pl.InOut[pld.DistributedTensor[[2, 32], pl.FP32]],
        ):
            session = pld.system.make_session(pld.system.get_comm_ctx(dst))
            src = pl.store(pl.load(inp, [0, 0], [1, 32]), [0, 0], scratch)
            alias_view = pl.tensor.view(src, [1, 32], offsets=[0, 0])
            row = pl.tensor.view(dst, [1, 32], offsets=[0, 0])
            _, first = pld.tensor.put_async_event(row, 1, alias_view, session)
            pld.system.defer_wait_event(first, session)

        @pl.function(type=pl.FunctionType.InCore)
        def repeat(
            self,
            inp: pl.Tensor[[1, 32], pl.FP32],
            scratch: pl.InOut[pl.Tensor[[1, 32], pl.FP32]],
            dst: pl.InOut[pld.DistributedTensor[[2, 32], pl.FP32]],
        ):
            session = pld.system.make_session(pld.system.get_comm_ctx(dst))
            src = pl.store(pl.load(inp, [0, 0], [1, 32]), [0, 0], scratch)
            row = pl.tensor.view(dst, [1, 32], offsets=[0, 0])
            _, first = pld.tensor.put_async_event(row, 1, src, session)
            pld.system.defer_wait_event(first, session)
            next_row = pl.tensor.view(dst, [1, 32], offsets=[1, 0])
            _, second = pld.tensor.put_async_event(next_row, 1, src, session)
            pld.system.defer_wait_event(second, session)

        @pl.function(type=pl.FunctionType.InCore)
        def rewrite(
            self,
            inp: pl.Tensor[[1, 32], pl.FP32],
            scratch: pl.InOut[pl.Tensor[[1, 32], pl.FP32]],
            dst: pl.InOut[pld.DistributedTensor[[2, 32], pl.FP32]],
        ):
            session = pld.system.make_session(pld.system.get_comm_ctx(dst))
            src = pl.store(pl.load(inp, [0, 0], [1, 32]), [0, 0], scratch)
            row = pl.tensor.view(dst, [1, 32], offsets=[0, 0])
            _, first = pld.tensor.put_async_event(row, 1, src, session)
            pld.system.defer_wait_event(first, session)
            src = pl.store(pl.load(inp, [0, 0], [1, 32]), [0, 0], scratch)
            next_row = pl.tensor.view(dst, [1, 32], offsets=[1, 0])
            _, second = pld.tensor.put_async_event(next_row, 1, src, session)
            pld.system.defer_wait_event(second, session)

        @pl.function(type=pl.FunctionType.InCore)
        def existing_fence(
            self,
            inp: pl.Tensor[[1, 32], pl.FP32],
            scratch: pl.InOut[pl.Tensor[[1, 32], pl.FP32]],
            dst: pl.InOut[pld.DistributedTensor[[2, 32], pl.FP32]],
        ):
            session = pld.system.make_session(pld.system.get_comm_ctx(dst))
            src = pl.store(pl.load(inp, [0, 0], [1, 32]), [0, 0], scratch)
            pl.system.fence()
            row = pl.tensor.view(dst, [1, 32], offsets=[0, 0])
            _, event = pld.tensor.put_async_event(row, 1, src, session)
            pld.system.defer_wait_event(event, session)

        @pl.function(type=pl.FunctionType.InCore)
        def registered_mscatter(
            self,
            inp: pl.Tensor[[2, 32], pl.FP32],
            indices: pl.Tensor[[2, 32], pl.INT32],
            scratch: pl.InOut[pld.DistributedTensor[[2, 32], pl.FP32]],
            dst: pl.InOut[pld.DistributedTensor[[2, 32], pl.FP32]],
        ):
            session = pld.system.make_session(pld.system.get_comm_ctx(dst))
            src_tile = pl.load(inp, [0, 0], [2, 32])
            index_tile = pl.load(indices, [0, 0], [2, 32])
            # mscatter writes a window-backed tensor, then PUT reads it as the
            # payload; release the scatter before asynchronous submission.
            src = pl.mscatter(src_tile, index_tile, scratch)
            _, event = pld.tensor.put_async_event(dst, 1, src, session)
            pld.system.defer_wait_event(event, session)

    func = Probe.get_function(scenario)
    assert func is not None
    program = ir.Program([func], func.name, Probe.span)
    readonly = scenario in ("readonly", "readonly_distributed")
    repeated = scenario in ("repeat", "rewrite")
    rewrite = scenario == "rewrite"
    submit = "func.call @pypto_urma_deferred_put_f32"
    cache_op = "pto.cmo.cacheinvalid all #pto.address_space<gm>"
    fence_op = "pto.fence.barrier_all #pto.fence_scope<gm>"
    total = 2 if repeated else 1
    mlir = _generate_mlir_a5(program)
    assert mlir.count(submit) == total, mlir
    assert (cache_op in mlir) == (scenario == "registered_mscatter"), mlir
    for index, interval in enumerate(mlir.split(submit)[:total]):
        needs_fence = not readonly and (index == 0 or rewrite)
        assert interval.count(fence_op) == int(needs_fence), mlir
        if needs_fence:
            write_op = "pto.mscatter" if scenario == "registered_mscatter" else "pto.tstore"
            assert interval.index(write_op) < interval.index(fence_op), mlir
    assert mlir.count("pto.tstore") == (
        0 if readonly or scenario == "registered_mscatter" else 2 if rewrite else 1
    ), mlir
    if scenario == "registered_mscatter":
        scatter = mlir.index("pto.mscatter")
        cache = mlir.index(cache_op, scatter)
        fence = mlir.index(fence_op, scatter)
        submit = mlir.index(submit)
        assert scatter < cache < fence < submit, mlir


@pytest.mark.parametrize("cached_write", [False, True])
def test_urma_put_loop_keeps_read_only_batch_free_of_payload_fences(cached_write):
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            src: pl.InOut[pl.Tensor[[4096], pl.FP32]],
            dst: pl.InOut[pld.DistributedTensor[[4096], pl.FP32]],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(dst))
            session.set_config(
                cqe_policy=pld.UrmaCqePolicy.NoCqe, submit_mode=pld.AsyncSubmitMode.Defer, batch_size=16
            )
            if cached_write:
                pl.write(src, [0], pl.const(1.0, pl.FP32))
            for i in pl.range(15):
                local = pl.tensor.view(src, [256], offsets=[i * 256])
                remote = pl.tensor.view(dst, [256], offsets=[i * 256])
                pld.tensor.put_async_event(remote, 1, local, session)
            session.set_config(
                cqe_policy=pld.UrmaCqePolicy.Final, submit_mode=pld.AsyncSubmitMode.DeferAndSubmit
            )
            tail = pl.tensor.view(src, [256], offsets=[15 * 256])
            target = pl.tensor.view(dst, [256], offsets=[15 * 256])
            _, event = pld.tensor.put_async_event(target, 1, tail, session)
            pld.system.wait_event(event)

    mlir = _generate_mlir_a5(P)
    submit = "func.call @pypto_urma_native_put_f32"
    assert mlir.count(submit) == 2
    assert mlir.index("scf.for") < mlir.index(submit) < mlir.rindex(submit)
    assert mlir.count("func.call @pypto_urma_wait_event") == 1
    assert mlir.count("pto.cmo.cacheinvalid") == int(cached_write)
    assert mlir.count("pto.fence.barrier_all") == int(cached_write)
    if cached_write:
        assert (
            mlir.index("pto.cmo.cacheinvalid") < mlir.index("pto.fence.barrier_all") < mlir.index("scf.for")
        )


def test_urma_put_keeps_cache_maintenance_for_scalar_writes():
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            value: pl.Scalar[pl.FP32],
            src: pl.InOut[pl.Tensor[[1, 32], pl.FP32]],
            dst: pl.InOut[pld.DistributedTensor[[1, 32], pl.FP32]],
        ):
            session = pld.system.make_session(pld.system.get_comm_ctx(dst))
            pl.write(src, [0, 0], value)
            _, event = pld.tensor.put_async_event(dst, 1, src, session)
            pld.system.defer_wait_event(event, session)

    mlir = _generate_mlir_a5(P)
    cache = mlir.index("pto.cmo.cacheinvalid all #pto.address_space<gm>")
    fence = mlir.index("pto.fence.barrier_all #pto.fence_scope<gm>")
    submit = mlir.index("func.call @pypto_urma_deferred_put_f32")
    assert cache < fence < submit, mlir


def test_urma_put_keeps_release_when_fence_is_conditional():
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            cond: pl.Scalar[pl.BOOL],
            inp: pl.Tensor[[1, 32], pl.FP32],
            src: pl.InOut[pl.Tensor[[1, 32], pl.FP32]],
            dst: pl.InOut[pld.DistributedTensor[[1, 32], pl.FP32]],
        ):
            session = pld.system.make_session(pld.system.get_comm_ctx(dst))
            src = pl.store(pl.load(inp, [0, 0], [1, 32]), [0, 0], src)
            if cond:
                pl.system.fence()
            _, event = pld.tensor.put_async_event(dst, 1, src, session)
            pld.system.defer_wait_event(event, session)

    mlir = _generate_mlir_a5(P)
    branch = mlir.index("scf.if")
    inside_fence = mlir.index("pto.fence.barrier_all #pto.fence_scope<gm>", branch)
    outside_fence = mlir.index("pto.fence.barrier_all #pto.fence_scope<gm>", inside_fence + 1)
    submit = mlir.index("func.call @pypto_urma_deferred_put_f32")
    assert inside_fence < outside_fence < submit, mlir


def test_urma_put_reuses_session_and_destination():
    """Two PUTs on one session differ only in peer, and the destination is reused.

    The remote window is the PUT destination (argument 4), so its pointer
    must include the view offset computed by ``pto.addptr``.
    """
    mlir = _generate_mlir_a5(_urma_put_program())
    assert mlir.count("pto.comm.build_urma_session") == 1
    calls = re.findall(r"func.call @pypto_urma_deferred_put_f32\(([^)]+)\)", mlir)
    assert len(calls) == 2
    first, second = (args.split(", ") for args in calls)
    (session,) = re.findall(r"(%\w+), %\w+ = pto.comm.build_urma_session", mlir)
    for ref in (first[2], second[2]):
        assert (
            f"{ref} = builtin.unrealized_conversion_cast {session} : !pto.async_session<urma> "
            'to !emitc.opaque<"pto::comm::AsyncSession&">' in mlir
        )
    assert first[:2] == second[:2] and first[3:-1] == second[3:-1]
    assert first[-1] != second[-1]
    assert "scf.if" in mlir and "scf.for" in mlir
    assert f"{first[4]} = pto.addptr" in mlir
    assert "defer_wait_event" not in strip_loc(mlir)


@pytest.mark.parametrize("elements", [256 << 20, (256 << 20) + 1])
def test_urma_put_event_byte_limit(elements):
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[elements], pl.UINT8],
            src: pld.DistributedTensor[[elements], pl.UINT8],
        ):
            session = pld.system.make_session(pld.get_comm_ctx(dst))
            _after, event = pld.tensor.put_async_event(dst, 1, src, session)
            pld.system.defer_wait_event(event)

    if elements == 256 << 20:
        assert f"arith.constant {elements} : i64" in _generate_mlir_a5(P)
    else:
        with pytest.raises(ValueError, match="1 byte through 256 MiB"):
            _generate_mlir_a5(P)


def test_urma_put_dynamic_size_cannot_wrap_before_validation():
    n = pl.dynamic("URMA_PUT_DYNAMIC_SIZE")

    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            dst: pld.DistributedTensor[[n], pl.FP32],
            src: pl.Tensor[[n], pl.FP32],
        ):
            session = pld.system.make_session(pld.system.get_comm_ctx(dst))
            _, event = pld.tensor.put_async_event(dst, 1, src, session)
            pld.system.defer_wait_event(event)

    mlir = _generate_mlir_a5(P)
    assert "arith.muli" in mlir
    assert f"arith.constant {(256 << 20) + 1} : i64" in mlir
    assert mlir.count("arith.minui") == 2


def test_urma_put_wait_event_uses_submitting_session():
    """Both waits poll on the issuing AIV. Only the last PUT registers a task completion."""
    mlir = _generate_mlir_a5(_mixed_put_program())
    assert mlir.count("pto.comm.build_urma_session") == 1
    submits, waits = _urma_native_event_pairs(mlir, "put")
    assert len(submits) == 2 and submits[0][0] != submits[1][0]
    assert submits == waits
    assert mlir.count("func.call @pypto_urma_deferred_put_f32") == 1
    assert "pypto_urma_native_get_" not in mlir


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
