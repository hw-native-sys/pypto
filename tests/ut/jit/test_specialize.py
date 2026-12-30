# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""``JITFunction.specialize`` and the parameter-direction accessors.

``specialize()`` is the pre-pass half of ``lower()``: it returns the parsed
program before any pass has run, which is what a consumer driving the pass
pipeline itself needs — ``ir.compile(program, output_dir=...)`` runs passes and
code generation together, so handing it ``lower()``'s output would run the
pipeline twice.

The system-test harness is that consumer: it builds every case's IR through
this method, whichever surface authored the kernel.
"""

from typing import Any

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from pypto.ir import DistributedCompiledProgram, DistributedConfig
from pypto.ir import compile as compile_ir
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.jit import _tensor_meta
from pypto.jit.decorator import _discover_dep_bindings, jit
from pypto.language.parser.diagnostics import ParserTypeError
from pypto.pypto_core import DataType, ir, passes
from pypto.pypto_core.ir import MemorySpace
from pypto.runtime import ExecutionMode
from pypto.runtime.runner import RunConfig

M = 16
N = 16


@jit.incore
def _abs_kernel(a: pl.Tensor, out: pl.Out[pl.Tensor]):
    tile_a = pl.load(a, [0, 0], [M, N])
    return pl.store(pl.tile.abs(tile_a), [0, 0], out)


@jit
def _abs_entry(a: pl.Tensor, out: pl.Out[pl.Tensor]):
    out = _abs_kernel(a, out)
    return out


@jit.incore
def _shaped_kernel(a: pl.Tensor[[M, N], pl.FP32], out: pl.Out[pl.Tensor[[M, N], pl.FP32]]):
    tile_a = pl.load(a, [0, 0], [M, N])
    return pl.store(pl.tile.abs(tile_a), [0, 0], out)


@jit
def _shaped_entry(a: pl.Tensor[[M, N], pl.FP32], out: pl.Out[pl.Tensor[[M, N], pl.FP32]]):
    out = _shaped_kernel(a, out)
    return out


@jit
def _mixed_directions(
    x: pl.Tensor, acc: pl.InOut[pl.Tensor], y: pl.Tensor, z: pl.Out[pl.Tensor]
):  # pragma: no cover - never specialized, only its signature is read
    return acc


@pl.program
class _AbsRef:
    """Hand-written equivalent of ``_abs_entry``."""

    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        a: pl.Tensor[[M, N], pl.FP32],
        out: pl.Out[pl.Tensor[[M, N], pl.FP32]],
    ) -> pl.Tensor[[M, N], pl.FP32]:
        tile_a = pl.load(a, [0, 0], [M, N])
        out = pl.store(pl.tile.abs(tile_a), [0, 0], out)
        return out

    @pl.function(type=pl.FunctionType.Orchestration)
    def orchestrator(
        self,
        a: pl.Tensor[[M, N], pl.FP32],
        out: pl.Out[pl.Tensor[[M, N], pl.FP32]],
    ) -> pl.Tensor[[M, N], pl.FP32]:
        out = self.kernel(a, out)
        return out


# ---------------------------------------------------------------------------
# Free names a body inherits from its module or an enclosing function
# ---------------------------------------------------------------------------

_CAST_MODE = "trunc"
_CAST_DTYPE = pl.INT8
_LOAD_MEM = pl.Mem.Vec
_TILE_SHAPE = [1, N]


@jit.incore
def _free_name_kernel(
    a: pl.Tensor[[1, N], pl.FP16], out: pl.Out[pl.Tensor[[1, N], pl.INT8]]
) -> pl.Tensor[[1, N], pl.INT8]:
    tile_a = pl.load(a, [0, 0], _TILE_SHAPE, target_memory=_LOAD_MEM)
    quantized = pl.cast(tile_a, _CAST_DTYPE, mode=_CAST_MODE)
    return pl.store(quantized, [0, 0], out)


@jit
def _free_name_entry(
    a: pl.Tensor[[1, N], pl.FP16], out: pl.Out[pl.Tensor[[1, N], pl.INT8]]
) -> pl.Tensor[[1, N], pl.INT8]:
    return _free_name_kernel(a, out)


# Deliberately typed ``Any``: this stands for any value the renderer cannot write
# as source, and the point of the test is what the *specializer* does with it.
_OPAQUE: Any = object()


@jit.incore
def _opaque_name_kernel(
    a: pl.Tensor[[1, N], pl.FP16], out: pl.Out[pl.Tensor[[1, N], pl.INT8]]
) -> pl.Tensor[[1, N], pl.INT8]:  # pragma: no cover - specialization is expected to fail
    tile_a = pl.load(a, [0, 0], [1, N], target_memory=_OPAQUE)
    quantized = pl.cast(tile_a, pl.INT8, mode="trunc")
    return pl.store(quantized, [0, 0], out)


@jit
def _opaque_name_entry(
    a: pl.Tensor[[1, N], pl.FP16], out: pl.Out[pl.Tensor[[1, N], pl.INT8]]
) -> pl.Tensor[[1, N], pl.INT8]:  # pragma: no cover - specialization is expected to fail
    return _opaque_name_kernel(a, out)


def _make_parameterized_entry(mode: str, dtype):
    """A kernel factory — the shape every parameterized test suite wants to write."""

    @jit.incore
    def kernel(
        a: pl.Tensor[[1, N], pl.FP16], out: pl.Out[pl.Tensor[[1, N], pl.INT8]]
    ) -> pl.Tensor[[1, N], pl.INT8]:
        tile_a = pl.load(a, [0, 0], [1, N])
        quantized = pl.cast(tile_a, dtype, mode=mode)
        return pl.store(quantized, [0, 0], out)

    @jit
    def entry(
        a: pl.Tensor[[1, N], pl.FP16], out: pl.Out[pl.Tensor[[1, N], pl.INT8]]
    ) -> pl.Tensor[[1, N], pl.INT8]:
        return kernel(a, out)

    return entry


def _find_call(program: ir.Program, op_name: str) -> ir.Call:
    """The single call to ``op_name`` in ``program``."""
    found: list[ir.Call] = []
    target = ir.get_op(op_name).name

    class _Collector(ir.IRVisitor):
        def visit_call(self, op: ir.Call) -> None:
            if op.op.name == target:
                found.append(op)
            super().visit_call(op)

    _Collector().visit_program(program)
    assert len(found) == 1, f"expected exactly one {op_name}, got {len(found)}"
    return found[0]


class TestFreeNameResolution:
    """A body may name a value defined in its module or an enclosing function.

    The generated ``@pl.program`` source is parsed in a namespace holding only
    ``pl`` and ``pld``, so each such name has to be replaced by source text that
    evaluates back to the same value. Before that covered strings, dtypes, enums
    and sequences, only ``int``/``float``/``bool`` folded and everything else
    failed with "Cannot resolve expression" / "Undefined variable" — which made a
    parameterized kernel factory impossible to write.
    """

    def test_module_constants_of_every_renderable_kind_resolve(self):
        """One kernel naming a str, a DataType, an enum and a list constant."""
        program = _free_name_entry.specialize()

        cast_call = _find_call(program, "tile.cast")
        assert cast_call.kwargs["mode"] == 5, "the str constant reached the op as trunc"
        assert cast_call.kwargs["target_type"] == DataType.INT8, "the DataType constant survived"

        load_call = _find_call(program, "tile.load")
        assert load_call.kwargs["target_memory"] == MemorySpace.Vec, "the enum constant survived"
        loaded = load_call.type
        assert isinstance(loaded, ir.TileType)
        shape = [dim.value for dim in loaded.shape if isinstance(dim, ir.ConstInt)]
        assert shape == [1, N], "the list constant became the load shape"

    def test_an_unrenderable_constant_still_fails_loudly(self):
        """A value with no source form must keep reporting the name, not fold to something wrong."""
        with pytest.raises(ParserTypeError, match="Cannot resolve expression '_OPAQUE'"):
            _opaque_name_entry.specialize()

    @pytest.mark.parametrize(
        "mode, dtype, expected_mode, expected_dtype",
        [
            ("trunc", pl.INT8, 5, DataType.INT8),
            ("round", pl.INT16, 2, DataType.INT16),
        ],
    )
    def test_a_factory_can_parameterize_its_kernel(self, mode, dtype, expected_mode, expected_dtype):
        """Values captured from the factory's frame resolve like module ones."""
        program = _make_parameterized_entry(mode, dtype).specialize()
        cast_call = _find_call(program, "tile.cast")
        assert cast_call.kwargs["mode"] == expected_mode
        assert cast_call.kwargs["target_type"] == expected_dtype


def test_host_dispatch_worker_does_not_bind_callee_constexpr():
    @jit
    def chip(worker: pl.constexpr):
        return worker

    @jit.host
    def host():
        for rank in pl.range(pld.world_size()):
            chip(7, worker=rank)

    program = host.specialize()
    chip_func = program.get_function("chip")
    host_func = program.get_function("host")
    assert chip_func is not None and "return 7" in chip_func.as_python()
    assert host_func is not None
    loop = host_func.body
    assert isinstance(loop, ir.ForStmt)
    (evaluation,) = loop.body.stmts.stmts
    assert isinstance(evaluation, ir.EvalStmt)
    call = evaluation.expr
    assert isinstance(call, ir.Call)
    assert len(call.args) == 0
    assert call.attrs["worker"] is loop.loop_var


def test_host_dispatch_worker_cannot_supply_missing_callee_argument():
    @jit
    def chip(worker: pl.Scalar[pl.INT32]):
        return worker

    @jit.host
    def host():
        chip(worker=0)

    with pytest.raises(ParserTypeError, match=r"expects 1 argument\(s\), got 0"):
        host.specialize()


def test_worker_keyword_binds_to_an_ordinary_jit_helper():
    @jit.inline
    def helper(worker: pl.constexpr):
        return worker

    @jit
    def entry():
        return helper(worker=7)

    helper_func = entry.specialize().get_function("helper")
    assert helper_func is not None and "return 7" in helper_func.as_python()


_GLOBAL_REDUCE_OP = pld.ReduceOp.Sum


@pl.jit
def _initialize_allreduce(data: pl.InOut[pld.DistributedTensor[[1, 256], pl.FP32]]):
    with pl.at(level=pl.Level.CORE_GROUP):
        data = pl.store(pl.tile.full([1, 256], pl.FP32, 1.0), [0, 0], data)
    return data


def _global_allreduce():
    data_buf = pld.alloc_window_buffer(256 * 4)
    signal_buf = pld.alloc_window_buffer(2 * 4)
    for rank in pl.range(pld.world_size()):
        data = pld.window(data_buf, [1, 256], dtype=pl.FP32)
        _initialize_allreduce(data, device=rank)
    data = pld.window(data_buf, [1, 256], dtype=pl.FP32)
    signal = pld.window(signal_buf, [2], dtype=pl.INT32)
    data = pld.tensor.allreduce(data, signal, op=_GLOBAL_REDUCE_OP)


def _make_allreduce(reduce_op):
    @pl.jit.host
    def host():
        data_buf = pld.alloc_window_buffer(256 * 4)
        signal_buf = pld.alloc_window_buffer(2 * 4)
        for rank in pl.range(pld.world_size()):
            data = pld.window(data_buf, [1, 256], dtype=pl.FP32)
            _initialize_allreduce(data, device=rank)
        data = pld.window(data_buf, [1, 256], dtype=pl.FP32)
        signal = pld.window(signal_buf, [2], dtype=pl.INT32)
        data = pld.tensor.allreduce(data, signal, op=reduce_op)

    def set_op(value):
        nonlocal reduce_op
        reduce_op = value

    return host, set_op


@pl.jit.host
def _literal_allreduce_sum():
    data_buf = pld.alloc_window_buffer(256 * 4)
    signal_buf = pld.alloc_window_buffer(2 * 4)
    for rank in pl.range(pld.world_size()):
        data = pld.window(data_buf, [1, 256], dtype=pl.FP32)
        _initialize_allreduce(data, device=rank)
    data = pld.window(data_buf, [1, 256], dtype=pl.FP32)
    signal = pld.window(signal_buf, [2], dtype=pl.INT32)
    data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)


@pl.jit.host
def _literal_allreduce_max():
    data_buf = pld.alloc_window_buffer(256 * 4)
    signal_buf = pld.alloc_window_buffer(2 * 4)
    for rank in pl.range(pld.world_size()):
        data = pld.window(data_buf, [1, 256], dtype=pl.FP32)
        _initialize_allreduce(data, device=rank)
    data = pld.window(data_buf, [1, 256], dtype=pl.FP32)
    signal = pld.window(signal_buf, [2], dtype=pl.INT32)
    data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Max)


@pl.jit.host
def _literal_allreduce_min():
    data_buf = pld.alloc_window_buffer(256 * 4)
    signal_buf = pld.alloc_window_buffer(2 * 4)
    for rank in pl.range(pld.world_size()):
        data = pld.window(data_buf, [1, 256], dtype=pl.FP32)
        _initialize_allreduce(data, device=rank)
    data = pld.window(data_buf, [1, 256], dtype=pl.FP32)
    signal = pld.window(signal_buf, [2], dtype=pl.INT32)
    data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Min)


@pl.jit.host
def _literal_allreduce_prod():
    data_buf = pld.alloc_window_buffer(256 * 4)
    signal_buf = pld.alloc_window_buffer(2 * 4)
    for rank in pl.range(pld.world_size()):
        data = pld.window(data_buf, [1, 256], dtype=pl.FP32)
        _initialize_allreduce(data, device=rank)
    data = pld.window(data_buf, [1, 256], dtype=pl.FP32)
    signal = pld.window(signal_buf, [2], dtype=pl.INT32)
    data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Prod)


class TestDistributedEnumConstants:
    @pytest.fixture
    def pass_verification_instruments(self):
        # Distributed tensor dumps with absent memref/tensor_view cannot reparse,
        # including the literal controls. Keep full compilation and before/after
        # IR property checks; enum folding is checked independently above.
        return [passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER)]

    @pytest.fixture(params=["closure", "global"])
    def allreduce(self, request, monkeypatch):
        if request.param == "closure":
            return _make_allreduce(pld.ReduceOp.Sum)

        def set_op(value):
            monkeypatch.setitem(_global_allreduce.__globals__, "_GLOBAL_REDUCE_OP", value)

        return pl.jit.host(_global_allreduce), set_op

    @pytest.fixture
    def config(self):
        return RunConfig(platform="a2a3", distributed_config=DistributedConfig(device_ids=[0, 1]))

    @pytest.mark.parametrize(
        "reduce_op, literal",
        [
            (pld.ReduceOp.Sum, _literal_allreduce_sum),
            (pld.ReduceOp.Max, _literal_allreduce_max),
            (pld.ReduceOp.Min, _literal_allreduce_min),
            (pld.ReduceOp.Prod, _literal_allreduce_prod),
        ],
    )
    def test_alias_matches_literal_through_compile(self, allreduce, config, reduce_op, literal):
        kernel, set_op = allreduce
        set_op(reduce_op)
        specialized = kernel.specialize()
        assert _find_call(specialized, "pld.tensor.allreduce").kwargs["op"] == int(reduce_op)
        control = literal.compile(config=config)
        compiled = kernel.compile(config=config)
        assert compiled.program is not None and control.program is not None
        actual_op = _find_call(compiled.program, "builtin.tensor.allreduce").kwargs["op"]
        literal_op = _find_call(control.program, "builtin.tensor.allreduce").kwargs["op"]
        assert actual_op == literal_op == int(reduce_op)

    def test_rebinding_enum_invalidates_cache(self, allreduce, config):
        kernel, set_op = allreduce
        hashes = set()
        compiled_by_op = {}
        for reduce_op in pld.ReduceOp:
            set_op(reduce_op)
            hashes.add(kernel._get_source_hash())
            compiled = kernel.compile(config=config)
            assert compiled.program is not None
            assert _find_call(compiled.program, "builtin.tensor.allreduce").kwargs["op"] == int(reduce_op)
            assert kernel.compile(config=config) is compiled
            compiled_by_op[reduce_op] = compiled
        assert len(hashes) == len(compiled_by_op) == 4
        assert len({id(compiled) for compiled in compiled_by_op.values()}) == 4
        set_op(pld.ReduceOp.Sum)
        assert kernel.compile(config=config) is compiled_by_op[pld.ReduceOp.Sum]


class TestSpecialize:
    """``specialize()`` returns a usable pre-pass program."""

    def test_returns_pre_pass_program(self):
        """The entry and its dep are both present, untransformed."""
        program = _abs_entry.specialize(torch.randn(M, N), torch.zeros(M, N))
        assert isinstance(program, ir.Program)
        assert len(list(program.functions)) == 2, "entry + its @pl.jit.incore dep"

    def test_matches_hand_written_program_after_passes(self):
        """The specialized program lowers to the same IR as the reference.

        Asserted after the pass pipeline, not before: the specializer renames
        SSA-rebound locals (``out`` becomes ``out_v1``), so the two programs are
        only textually different beforehand. Running both through the same
        strategy is the equivalence that matters — it is what the harness
        compiles.

        The JIT functions are declared here, rather than at module level,
        because function names are part of the IR: they must match the
        reference's ``kernel`` / ``orchestrator`` for the comparison to be
        about structure rather than about naming.
        """

        @jit.incore
        def kernel(a: pl.Tensor, out: pl.Out[pl.Tensor]):
            tile_a = pl.load(a, [0, 0], [M, N])
            return pl.store(pl.tile.abs(tile_a), [0, 0], out)

        @jit
        def orchestrator(a: pl.Tensor, out: pl.Out[pl.Tensor]):
            out = kernel(a, out)
            return out

        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        got = pm.run_passes(orchestrator.specialize(torch.randn(M, N), torch.zeros(M, N)))
        ir.assert_structural_equal(got, pm.run_passes(_AbsRef))

    def test_agrees_with_lower(self):
        """Running passes over ``specialize()`` reproduces ``lower()`` exactly."""
        a, out = torch.randn(M, N), torch.zeros(M, N)
        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        ir.assert_structural_equal(pm.run_passes(_abs_entry.specialize(a, out)), _abs_entry.lower(a, out))

    def test_does_not_populate_the_compiled_cache(self):
        """No compilation happens, so the L1 cache stays empty."""
        _abs_entry._cache.clear()
        _abs_entry.specialize(torch.randn(M, N), torch.zeros(M, N))
        assert len(_abs_entry._cache) == 0

    def test_signature_mode_needs_full_shapes(self):
        """A bare ``pl.Tensor`` cannot be specialized without a sample."""
        with pytest.raises(TypeError, match="bare 'pl.Tensor' annotation with no shape"):
            _abs_entry.specialize()

    def test_signature_mode_works_with_shaped_annotations(self):
        """Fully-shaped annotations specialize with no sample tensors at all."""
        program = _shaped_entry.specialize()
        assert isinstance(program, ir.Program)
        assert len(list(program.functions)) == 2

    def test_rejects_config(self):
        """``config=`` is refused rather than silently discarded.

        No pass runs here, so nothing would read a ``RunConfig``. Consuming it
        quietly would let a caller believe a strategy or diagnostics setting
        shaped the returned IR.
        """
        with pytest.raises(TypeError, match="specialize\\(\\) does not accept config="):
            _abs_entry.specialize(torch.randn(M, N), torch.zeros(M, N), config=RunConfig())

    def test_rejects_config_in_signature_mode(self):
        """The same refusal applies with no sample arguments at all."""
        with pytest.raises(TypeError, match="specialize\\(\\) does not accept config="):
            _shaped_entry.specialize(config=RunConfig(strategy=OptimizationStrategy.Default))


class TestParamAccessors:
    """``param_names`` / ``output_param_names`` describe the signature."""

    def test_param_names_in_declaration_order(self):
        assert _abs_entry.param_names == ("a", "out")
        assert _mixed_directions.param_names == ("x", "acc", "y", "z")

    def test_output_param_names_covers_out_and_inout(self):
        """Both directions are outputs, reported in declaration order."""
        assert _mixed_directions.output_param_names == ("acc", "z")

    def test_output_param_names_excludes_pure_inputs(self):
        assert _abs_entry.output_param_names == ("out",)
        assert _abs_kernel.output_param_names == ("out",)


def test_implicit_single_out_is_saved_before_rebinding():
    from pypto.debug import torch_codegen  # noqa: PLC0415

    @jit
    def entry(
        inp: pl.Tensor[[M, N], pl.FP32],
        other: pl.Tensor[[M, N], pl.FP32],
        out: pl.Out[pl.Tensor[[M, N], pl.FP32]],
    ):
        pypto_implicit_out = inp  # noqa: F841
        pypto_implicit_out1 = other  # noqa: F841
        out = other  # noqa: F841

    values = [torch.full((M, N), value) for value in (1.0, 2.0, 3.0)]
    before = entry.specialize(*values)
    specialized = before.get_function("entry")
    assert specialized is not None
    assert "pypto_implicit_out2 = out" in specialized.as_python(concise=True)
    after = passes.normalize_return_order()(passes.convert_to_ssa()(before))
    function = after.get_function("entry")
    assert function is not None
    assert ir.returned_param_indices(function, after) == [2]
    namespace = {}
    exec(torch_codegen(after), namespace)  # noqa: S102
    torch.testing.assert_close(namespace["entry"](*values), values[2])
    assert entry.lower(*values).get_function("entry") is not None


@pytest.mark.parametrize("with_docstring", [False, True])
def test_implicit_single_out_preserves_func_attr_prologue(with_docstring):
    @jit
    def entry(out: pl.Out[pl.Tensor[[M, N], pl.FP32]]):
        """The implicit result capture must follow the complete attribute prologue."""
        pl.func_attr({"split_aic": True})
        pl.func_attr({"split_aiv": True})
        saved = out  # noqa: F841

    # Exercise both legal prologues through the public specialization surface.
    if not with_docstring:
        # A second source function avoids mutating a JIT object's source snapshot.
        @jit
        def entry_without_docstring(out: pl.Out[pl.Tensor[[M, N], pl.FP32]]):
            pl.func_attr({"split_aic": True})
            pl.func_attr({"split_aiv": True})
            saved = out  # noqa: F841

        entry = entry_without_docstring
    program = entry.specialize(torch.zeros((M, N)))
    function = program.get_function(entry.__name__)
    assert function is not None
    assert ir.returned_param_indices(function, program) == [0]


def test_no_return_entry_without_out_does_not_invent_an_inout_result():
    @jit
    def entry(state: pl.InOut[pl.Tensor[[M, N], pl.FP32]]):
        saved = state  # noqa: F841

    program = entry.specialize(torch.ones((M, N)))
    function = program.get_function("entry")
    assert function is not None
    assert not function.return_types
    assert ir.returned_param_indices(function, program) == []


def test_no_return_entry_with_inout_and_out_is_void():
    @jit
    def entry(state: pl.InOut[pl.Tensor[[M, N], pl.FP32]], out: pl.Out[pl.Tensor[[M, N], pl.FP32]]):
        _shaped_kernel(state, out)

    @jit.host
    def host(state: pl.InOut[pl.Tensor[[M, N], pl.FP32]], out: pl.Out[pl.Tensor[[M, N], pl.FP32]]):
        entry(state, out, device=0)

    function = entry.specialize().get_function("entry")
    assert function is not None and function.return_types == []
    assert "pypto_implicit_out" not in function.as_python()
    assert entry.lower().get_function("entry") is not None

    meta = _tensor_meta.TensorMeta((M, N), pl.FP32)
    seed_meta = {"state": meta, "out": meta}
    assert _tensor_meta.specialized_return_metas(entry, seed_meta, {}, _discover_dep_bindings) == ()
    dep_io = _tensor_meta.scan_dep_io(host._func, "host", discover_deps=_discover_dep_bindings)
    assert dep_io["entry"] == (["state", "out"], [])


def test_no_return_entry_with_two_outs_is_void():
    @jit
    def entry(
        inp: pl.Tensor[[M, N], pl.FP32],
        out1: pl.Out[pl.Tensor[[M, N], pl.FP32]],
        out2: pl.Out[pl.Tensor[[M, N], pl.FP32]],
    ):
        _shaped_kernel(inp, out1)
        _shaped_kernel(inp, out2)

    function = entry.specialize().get_function("entry")
    assert function is not None and function.return_types == []
    assert "pypto_implicit_out" not in function.as_python()
    assert entry.lower().get_function("entry") is not None


@pytest.mark.parametrize(
    "decorator", [jit.incore, jit.graph, jit.opaque, jit.inline], ids=["incore", "graph", "opaque", "inline"]
)
def test_non_chip_fallthrough_is_void(decorator):
    def helper(out: pl.Out[pl.Tensor[[M, N], pl.FP32]]):
        pass

    function = decorator(helper).specialize().get_function("helper")
    assert function is not None and function.return_types == []


def test_explicit_chip_return_is_void():
    @jit
    def bare(out: pl.Out[pl.Tensor[[M, N], pl.FP32]]):
        return

    @jit
    def literal(out: pl.Out[pl.Tensor[[M, N], pl.FP32]]):
        return None

    for entry in (bare, literal):
        function = entry.specialize().get_function(entry.__name__)
        assert function is not None and function.return_types == []
        assert "pypto_implicit_out" not in function.as_python()
        assert _tensor_meta.specialized_return_metas(entry, {}, {}, _discover_dep_bindings) == ()


@pytest.mark.parametrize("spmd", [False, True])
def test_host_tensor_array_specialization_preserves_element_rank(tmp_path, spmd):
    @jit
    def chip(state: pl.Tensor, out: pl.Out[pl.Tensor]) -> None:
        with pl.at(level=pl.Level.CORE_GROUP):
            out[:, :] = state[:, :]

    @jit.host
    def host(
        state: pl.Array[2, pl.Tensor[[M, N], pl.FP32]],
        out: pl.Out[pl.Array[2, pl.Tensor[[M, N], pl.FP32]]],
    ):
        for r in pl.range(2):
            x = pl.array.get_element(state, r)
            chip(x, out[r], worker=r)

    @jit.host
    def group(
        state: pl.Array[2, pl.Tensor[[M, N], pl.FP32]],
        out: pl.Out[pl.Array[2, pl.Tensor[[M, N], pl.FP32]]],
    ):
        with pld.spmd([1, 0]):
            r = pld.rank_idx()
            chip(state[r], out[r])

    dispatch = group if spmd else host
    with pytest.raises(TypeError, match="explicit element bindings"):
        dispatch.specialize(torch.zeros(2, M, N), torch.zeros(2, M, N))
    with pytest.raises(ValueError, match="state.*expects 2"):
        dispatch.specialize(state=[object()], out=[object(), object()])
    program = dispatch.specialize()
    entry = program.get_function(dispatch.__name__)
    child = program.get_function("chip")
    assert entry is not None and child is not None
    assert entry.param_directions == [ir.ParamDirection.In, ir.ParamDirection.Out]
    for param in entry.params:
        assert isinstance(param.type, ir.TensorArrayType)
        assert param.type.extent == 2
    for param in child.params:
        assert isinstance(param.type, ir.TensorType)
        assert [dim.value for dim in param.type.shape if isinstance(dim, ir.ConstInt)] == [M, N]

    compiled = compile_ir(
        program,
        output_dir=str(tmp_path),
        execution_mode=ExecutionMode.SIM,
        skip_ptoas=True,
        dump_passes=False,
    )
    reloaded = DistributedCompiledProgram.from_dir(tmp_path)
    parameters = reloaded._get_metadata()[0]
    assert parameters == compiled._get_metadata()[0]
    assert [param.array_extent for param in parameters] == [2, 2]
    assert [param.shape for param in parameters] == [(M, N), (M, N)]
    with pytest.raises(TypeError, match="prepared DistributedWorker"):
        reloaded(torch.zeros(2, M, N), torch.zeros(2, M, N))


def test_host_spmd_scalar_read_and_computation(tmp_path):
    """Run the entire HOST pipeline with a control tensor consumed only by the group."""

    @jit
    def chip(
        x: pl.Tensor[[M, N], pl.FP32], y: pl.Out[pl.Tensor[[M, N], pl.FP32]], offset: pl.Scalar[pl.INT32]
    ):
        with pl.at(level=pl.Level.CORE_GROUP):
            tile = pl.load(x, [0, 0], [M, N])
            pl.store(pl.add(tile, pl.cast(offset, pl.FP32)), [0, 0], y)

    @jit.host
    def host(
        x: pl.Tensor[[2, M, N], pl.FP32],
        offsets: pl.Tensor[[2], pl.INT32],
        y: pl.Out[pl.Tensor[[2, M, N], pl.FP32]],
    ):
        with pld.spmd([1, 0]):
            r = pld.rank_idx()
            n = pl.read(offsets, [r])
            chip(x[r], y[r], n + 1)

    compile_ir(
        host.specialize(),
        output_dir=str(tmp_path),
        execution_mode=ExecutionMode.SIM,
        skip_ptoas=True,
        dump_passes=False,
    )
    source = (tmp_path / "orchestration" / "host_orch.py").read_text()
    compile(source, "<host_orch>", "exec")
    assert source.count("orch.submit_next_level_group(") == 1
    assert source.count(".add_tensor(") == 2
    assert source.count(".add_scalar(") == 1
    assert source.count(".tolist()") == 1


def test_host_specialization_requires_array_for_stacked_tensor():
    from pypto.runtime import DeviceTensor, StackedDeviceTensor  # noqa: PLC0415

    @jit.host
    def host(x: pl.Tensor[[2, M, N], pl.FP32]):
        return

    shards = [DeviceTensor(0x1000 + i * 0x1000, (M, N), torch.float32) for i in (0, 1)]
    with pytest.raises(TypeError, match=r"'x'.*StackedDeviceTensor.*pl\.Array"):
        host.specialize(StackedDeviceTensor(shards, (2, M, N), [0, 1]))


def test_host_tensor_array_nz_element_matches_chip_after_reload(tmp_path):
    """The array extent is independent of the blocked local NZ shape."""

    @jit
    def chip(w: pl.Tensor[[32, 64], pl.BF16, pl.NZ]):
        return

    @jit.host
    def host(w: pl.Array[2, pl.Tensor[[32, 64], pl.BF16, pl.NZ]]):
        with pld.spmd(2):
            chip(w[pld.rank_idx()])

    compiled = compile_ir(
        host.specialize(),
        output_dir=str(tmp_path),
        execution_mode=ExecutionMode.SIM,
        skip_ptoas=True,
        dump_passes=False,
    )
    for artifact in (compiled, DistributedCompiledProgram.from_dir(tmp_path)):
        (info,) = artifact._get_metadata()[0]
        assert info.array_extent == 2
        assert info.layout == "NZ"
        assert info.shape == (1, 4, 2, 16, 16)


def test_host_tensor_array_dynamic_shape_survives_replay(tmp_path):
    # This dimension comes only from array elements and shadows the imported constructor.
    rows = pl.dynamic("GroupTaskArgs")

    @jit
    def chip(state: pl.Tensor, out: pl.Out[pl.Tensor]) -> None:
        with pl.at(level=pl.Level.CORE_GROUP):
            out[0:16, :] = state[0:16, :]

    @jit.host
    def group(
        state: pl.Array[2, pl.Tensor[[rows, N], pl.FP32]],
        out: pl.Out[pl.Array[2, pl.Tensor[[rows, N], pl.FP32]]],
    ):
        with pld.spmd([1, 0]):
            r = pld.rank_idx()
            chip(state[r], out[r])

    compile_ir(
        group.specialize(),
        output_dir=str(tmp_path),
        execution_mode=ExecutionMode.SIM,
        skip_ptoas=True,
        dump_passes=False,
    )
    reloaded = DistributedCompiledProgram.from_dir(tmp_path)
    state, out = reloaded._get_metadata()[0]
    assert state.shape == out.shape == (-1, N)
    assert state.array_extent == out.array_extent == 2
    source = tmp_path / "orchestration" / "host_orch.py"
    code = source.read_text()
    assert any(
        line.startswith("from simpler.task_interface import ") and "GroupTaskArgs as GroupTaskArgs_" in line
        for line in code.splitlines()
    )
    assert " = GroupTaskArgs_()" in code

    # A worker permutation is part of the compiled HOST artifact's identity.
    source.write_text(code.replace("[1, 0]", "[0, 1]"))
    with pytest.raises(ValueError, match="Tensor array metadata"):
        DistributedCompiledProgram.from_dir(tmp_path)


def test_host_dispatches_void_chip_with_out():
    @jit
    def chip(state: pl.InOut[pl.Tensor], out: pl.Out[pl.Tensor]) -> None:
        with pl.at(level=pl.Level.CORE_GROUP):
            out[:, :] = state[:, :]

    @jit.host
    def host(state: pl.InOut[pl.Tensor[[2, M, N], pl.FP32]], out: pl.Out[pl.Tensor[[2, M, N], pl.FP32]]):
        for r in pl.range(pld.world_size()):
            chip(state[r], out[r], device=r)

    assert _tensor_meta.scan_dep_io(host._func, "host", discover_deps=_discover_dep_bindings)["chip"][1] == []
    program = host.specialize()
    for name in ("host", "chip"):
        function = program.get_function(name)
        assert function is not None and function.return_types == []
        assert "pypto_implicit_out" not in function.as_python()
    assert host.lower().get_function("host") is not None


def test_void_extern_keeps_out_writeback_private(tmp_path):
    native = tmp_path / "write.cpp"
    native.write_text('extern "C" void kernel_entry(long long* args) {}\n')

    @jit.extern(core_type="aiv", source=native)
    def write(x: pl.Tensor, out: pl.Out[pl.Tensor]) -> None: ...

    @jit
    def entry(x: pl.Tensor, out: pl.Out[pl.Tensor]):
        return write(x, out)

    assert _tensor_meta.scan_dep_io(entry._func, discover_deps=_discover_dep_bindings)["write"][1] == []
    assert _tensor_meta.specialized_return_metas(write, {}, {}, _discover_dep_bindings) == ()
    program = entry.specialize(torch.empty(M, N), torch.empty(M, N))
    caller = program.get_function("entry")
    callee = program.get_function("write")
    assert caller is not None and caller.return_types == []
    # The normalized extern still carries the writeback for its Out parameter.
    assert callee is not None and ir.returned_param_indices(callee, program) == [1]


@pytest.mark.parametrize(
    "first_result",
    [
        "name",
        "jit_call",
        "builtin_call",
        "tuple_projection",
        "scoped_tuple_projection",
        "assigned_tuple_projection",
        "rebound_tuple_element",
        "tuple_alias",
        "tuple_unpack",
        "branch_tuple_projection",
        "branch_tuple_join",
        "tuple_element_expression",
        "tuple_dep_call",
        "named_tuple_dep_call",
        "inline_tuple_dep_projection",
        "literal_tuple_projection",
        "forwarded_tuple_dep_call",
        "loop_tuple_projection",
    ],
)
def test_host_specializes_downstream_chip_in_explicit_return_order(first_result):
    @pl.jit.incore
    def kernel(out: pl.Out[pl.Tensor]):
        return out

    @pl.jit
    def chip_produce(first: pl.Out[pl.Tensor], second: pl.Out[pl.Tensor]):
        return second, first

    @pl.jit
    def chip_forward(first: pl.Out[pl.Tensor], second: pl.Out[pl.Tensor]):
        return kernel(second), first

    @pl.jit
    def chip_builtin(first: pl.Out[pl.Tensor], second: pl.Out[pl.Tensor]):
        return pl.tensor.assemble(second, second, [0]), first

    @pl.jit
    def chip_projection(first: pl.Out[pl.Tensor], second: pl.Out[pl.Tensor]):
        pair = (second, first)
        return pair[0], first

    @pl.jit(auto_scope=False)
    def chip_scoped_projection(first: pl.Out[pl.Tensor], second: pl.Out[pl.Tensor]):
        with pl.manual_scope():
            pair = (second, first)
            return pair[0], first

    @pl.jit
    def chip_assigned_projection(first: pl.Out[pl.Tensor], second: pl.Out[pl.Tensor]):
        pair = (second, first)
        value = pair[0]
        return value, first

    @pl.jit
    def chip_rebound_tuple_element(first: pl.Out[pl.Tensor], second: pl.Out[pl.Tensor]):
        pair = (second, first)
        second = first  # noqa: F841
        return pair[0], first

    @pl.jit
    def chip_tuple_alias(first: pl.Out[pl.Tensor], second: pl.Out[pl.Tensor]):
        pair = (second, first)
        alias = pair
        pair = (first, second)  # noqa: F841
        return alias[0], first

    @pl.jit
    def chip_tuple_unpack(first: pl.Out[pl.Tensor], second: pl.Out[pl.Tensor]):
        pair = (second, first)
        value, other = pair
        return value, other

    @pl.jit
    def chip_branch_projection(first: pl.Out[pl.Tensor], second: pl.Out[pl.Tensor]):
        pair = (second, first)
        if pl.tensor.dim(first, 0) > 1:
            value = pair[0]
        else:
            value = second
        return value, first

    @pl.jit
    def chip_branch_tuple_join(first: pl.Out[pl.Tensor], second: pl.Out[pl.Tensor]):
        if pl.tensor.dim(first, 0) > 1:
            pair = (second, first)
        else:
            alias = second
            pair = (alias, first)
        return pair[0], first

    @pl.jit
    def chip_tuple_element_expression(first: pl.Out[pl.Tensor], second: pl.Out[pl.Tensor]):
        pair = (second, first)
        forwarded = (pair[0], first)
        return forwarded[0], first

    @pl.jit.graph
    def make_pair(first: pl.Out[pl.Tensor], second: pl.Out[pl.Tensor]):
        return second, first

    @pl.jit
    def chip_tuple_dep_call(first: pl.Out[pl.Tensor], second: pl.Out[pl.Tensor]):
        pair = make_pair(first, second)
        return pair[0], first

    @pl.jit.graph
    def make_named_pair(first: pl.Out[pl.Tensor], second: pl.Out[pl.Tensor]):
        result = (second, first)
        return result

    @pl.jit
    def chip_named_tuple_dep_call(first: pl.Out[pl.Tensor], second: pl.Out[pl.Tensor]):
        pair = make_named_pair(first, second)
        return pair[0], first

    @pl.jit
    def chip_inline_tuple_dep_projection(first: pl.Out[pl.Tensor], second: pl.Out[pl.Tensor]):
        return make_named_pair(first, second)[0], first

    @pl.jit
    def chip_literal_tuple_projection(first: pl.Out[pl.Tensor], second: pl.Out[pl.Tensor]):
        return (second, first)[0], first

    @pl.jit.graph
    def forward_pair(first: pl.Out[pl.Tensor], second: pl.Out[pl.Tensor]):
        return make_named_pair(first, second)

    @pl.jit
    def chip_forwarded_tuple_dep_call(first: pl.Out[pl.Tensor], second: pl.Out[pl.Tensor]):
        pair = forward_pair(first, second)
        return pair[0], first

    @pl.jit
    def chip_loop_tuple_projection(first: pl.Out[pl.Tensor], second: pl.Out[pl.Tensor]):
        pair = (second, first)
        for i in pl.range(3):
            pair = (second, first)
        value = pair[0]
        return value, first

    produce = {
        "name": chip_produce,
        "jit_call": chip_forward,
        "builtin_call": chip_builtin,
        "tuple_projection": chip_projection,
        "scoped_tuple_projection": chip_scoped_projection,
        "assigned_tuple_projection": chip_assigned_projection,
        "rebound_tuple_element": chip_rebound_tuple_element,
        "tuple_alias": chip_tuple_alias,
        "tuple_unpack": chip_tuple_unpack,
        "branch_tuple_projection": chip_branch_projection,
        "branch_tuple_join": chip_branch_tuple_join,
        "tuple_element_expression": chip_tuple_element_expression,
        "tuple_dep_call": chip_tuple_dep_call,
        "named_tuple_dep_call": chip_named_tuple_dep_call,
        "inline_tuple_dep_projection": chip_inline_tuple_dep_projection,
        "literal_tuple_projection": chip_literal_tuple_projection,
        "forwarded_tuple_dep_call": chip_forwarded_tuple_dep_call,
        "loop_tuple_projection": chip_loop_tuple_projection,
    }[first_result]

    @pl.jit
    def chip_consume(x: pl.Tensor):
        return x

    @pl.jit.host
    def entry(first: pl.Out[pl.Tensor], second: pl.Out[pl.Tensor]):
        left, right = produce(first, second, worker=0)
        return chip_consume(left, worker=0)

    program = entry.specialize(torch.empty(64), torch.empty(32))
    consume = program.get_function("chip_consume")
    assert consume is not None
    assert isinstance(consume.params[0].type, ir.TensorType)
    extent = consume.params[0].type.shape[0]
    assert isinstance(extent, ir.ConstInt)
    assert extent.value == 32


def test_host_specializes_consumer_from_saved_chip_tuple():
    @pl.jit
    def produce(first: pl.Out[pl.Tensor], second: pl.Out[pl.Tensor]):
        return second, first

    @pl.jit
    def consume(x: pl.Tensor):
        return x

    @pl.jit.host
    def entry(first: pl.Out[pl.Tensor], second: pl.Out[pl.Tensor]):
        pair = produce(first, second, worker=0)
        left = pair[0]
        return consume(left, worker=0)

    program = entry.specialize(torch.empty(64), torch.empty(32))
    consumer = program.get_function("consume")
    assert consumer is not None
    assert isinstance(consumer.params[0].type, ir.TensorType)
    extent = consumer.params[0].type.shape[0]
    assert isinstance(extent, ir.ConstInt)
    assert extent.value == 32


def test_host_reuses_dependency_return_summary_for_equal_inputs(monkeypatch):
    @pl.jit
    def chip(out: pl.Out[pl.Tensor], width: pl.constexpr):
        return out

    @pl.jit.host
    def entry(a: pl.Out[pl.Tensor], b: pl.Out[pl.Tensor]):
        first = chip(a, 2, worker=0)
        repeat = chip(a, 2, worker=0)
        different_shape = chip(b, 2, worker=0)
        different_constexpr = chip(a, 3, worker=0)
        return first, repeat, different_shape, different_constexpr

    original = _tensor_meta.extract_local_tensor_metas
    descents = 0

    def count(func, *args, **kwargs):
        nonlocal descents
        if func is chip._func:
            descents += 1
        return original(func, *args, **kwargs)

    monkeypatch.setattr(_tensor_meta, "extract_local_tensor_metas", count)
    metas = original(
        entry._func,
        seed_meta={
            "a": _tensor_meta.TensorMeta((64,), DataType.FP32),
            "b": _tensor_meta.TensorMeta((32,), DataType.FP32),
        },
        caller_func_type="host",
        discover_deps=_discover_dep_bindings,
    )
    assert [metas[name].shape for name in ("first", "repeat", "different_shape", "different_constexpr")] == [
        (64,),
        (64,),
        (32,),
        (64,),
    ]
    assert descents == 3


def test_host_shares_return_summary_across_independent_chip_callers(monkeypatch):
    @pl.jit.graph
    def shared(x: pl.Tensor):
        value = x
        return value

    @pl.jit
    def chip_left(out: pl.Out[pl.Tensor]):
        return shared(out)

    @pl.jit
    def chip_right(out: pl.Out[pl.Tensor]):
        return shared(out)

    @pl.jit.host
    def entry(out: pl.Out[pl.Tensor]):
        left = chip_left(out, worker=0)
        right = chip_right(out, worker=0)
        return left, right

    original = _tensor_meta.extract_local_tensor_metas
    descents = 0

    def count(func, *args, **kwargs):
        nonlocal descents
        if func is shared._func:
            descents += 1
        return original(func, *args, **kwargs)

    monkeypatch.setattr(_tensor_meta, "extract_local_tensor_metas", count)
    metas = original(
        entry._func,
        seed_meta={"out": _tensor_meta.TensorMeta((64,), DataType.FP32)},
        caller_func_type="host",
        discover_deps=_discover_dep_bindings,
    )
    assert metas["left"].shape == metas["right"].shape == (64,)
    assert descents == 1


def test_host_infers_out_metadata_for_chip_returning_kernel_call():
    @pl.jit.incore
    def kernel(out: pl.Out[pl.Tensor]):
        return out

    @pl.jit
    def chip_produce(out: pl.Out[pl.Tensor]):
        return kernel(out)

    @pl.jit
    def chip_consume(x: pl.Tensor):
        return x

    @pl.jit.host
    def entry(out: pl.Out[pl.Tensor]):
        result = chip_produce(out, worker=0)
        return chip_consume(result, worker=0)

    program = entry.specialize(torch.empty(32))
    consume = program.get_function("chip_consume")
    assert consume is not None
    assert isinstance(consume.params[0].type, ir.TensorType)
    extent = consume.params[0].type.shape[0]
    assert isinstance(extent, ir.ConstInt)
    assert extent.value == 32


@pytest.mark.parametrize("op", ["assemble", "store", "write"])
def test_host_preserves_metadata_for_qualified_chip_writeback(op):
    @pl.jit
    def chip_store(src: pl.Tensor, out: pl.Out[pl.Tensor]):
        tile = pl.tile.load(src, [0, 0], [1, 32], [1, 32])
        out = pl.tile.store(tile, [0, 0], out)
        return out

    @pl.jit
    def chip_assemble(src: pl.Tensor, out: pl.Out[pl.Tensor]):
        out = pl.tensor.assemble(out, src, [0, 0])
        return out

    @pl.jit
    def chip_write(src: pl.Tensor, out: pl.Out[pl.Tensor]):
        out = pl.tensor.write(out, [0, 0], pl.tensor.read(src, [0, 0]))
        return out

    produce = {"assemble": chip_assemble, "store": chip_store, "write": chip_write}[op]

    @pl.jit
    def chip_consume(x: pl.Tensor):
        return x

    @pl.jit.host
    def entry(src: pl.Tensor, out: pl.Out[pl.Tensor]):
        result = produce(src, out, worker=0)
        return chip_consume(result, worker=0)

    program = entry.specialize(torch.empty((1, 32)), torch.empty((1, 64)))
    consume = program.get_function("chip_consume")
    assert consume is not None
    assert isinstance(consume.params[0].type, ir.TensorType)
    extent = consume.params[0].type.shape[-1]
    assert isinstance(extent, ir.ConstInt)
    assert extent.value == 64


@pytest.mark.parametrize("use_workspace", [False, True])
def test_static_workspace_branch_preserves_live_tensor_metadata(use_workspace):
    @pl.jit.inline
    def consume(y: pl.Tensor):
        return pl.add(y, 1.0)

    @pl.jit
    def entry(workspace: pl.Tensor):
        if use_workspace:
            y = workspace
        else:
            y = pl.create_tensor([16, 16], dtype=pl.FP32)
        return consume(y)

    program = entry.specialize(torch.empty(1, 16))
    callee = next(f for f in program.functions.values() if f.name == "consume")
    assert [d.value for d in callee.params[0].type.shape] == [1 if use_workspace else 16, 16]


@pytest.mark.parametrize("take_outer", [False, True])
def test_dead_only_jit_dependency_retains_its_local_tensor_metadata(take_outer):
    @pl.jit.inline
    def consume(y: pl.Tensor):
        return pl.add(y, 1.0)

    @pl.jit
    def entry(x: pl.Tensor):
        if take_outer:
            if False:
                scratch = pl.create_tensor([16, 32], dtype=pl.FP32)
                consume(scratch)
        return x

    program = entry.specialize(torch.empty(1, 16))
    callee = program.get_function("consume")
    assert [dim.value for dim in callee.params[0].type.shape] == [16, 32]


def test_specialize_program_overrides_annotations_without_mutation():
    @pl.jit.inline
    def kernel(x: pl.Tensor, out: pl.Tensor):
        return pl.store(pl.load(x, [0, 0], [16, 16]), [0, 0], out)

    original_annotations = dict(kernel._func.__annotations__)
    first = kernel.specialize_program(
        {
            "x": pl.Tensor[[16, 32], pl.FP32],
            "out": pl.Tensor[[16, 32], pl.FP32],
        },
        auto_scope=False,
    )
    second = kernel.specialize_program(
        {
            "x": pl.Tensor[[32, 64], pl.FP16],
            "out": pl.Tensor[[32, 64], pl.FP16],
        },
    )

    assert isinstance(first, ir.Program)
    assert isinstance(second, ir.Program)
    assert kernel._func.__annotations__ == original_annotations
    first_fn = first.get_function("kernel")
    second_fn = second.get_function("kernel")
    assert first_fn is not None and second_fn is not None
    first_type = first_fn.params[0].type
    second_type = second_fn.params[0].type
    assert isinstance(first_type, ir.TensorType)
    assert isinstance(second_type, ir.TensorType)
    assert [d.value for d in first_type.shape if isinstance(d, ir.ConstInt)] == [16, 32]
    assert first_type.dtype == DataType.FP32
    assert first_fn.attrs.get("auto_scope") is False
    assert [d.value for d in second_type.shape if isinstance(d, ir.ConstInt)] == [32, 64]
    assert second_type.dtype == DataType.FP16
    assert "auto_scope" not in second_fn.attrs


def test_specialize_program_builds_signature_variants():
    @pl.jit.inline
    def copy_helper(src: pl.Tensor, dst: pl.Tensor):
        return pl.store(pl.load(src, [0, 0], [src.shape[0], src.shape[1]]), [0, 0], dst)

    @pl.jit.inline
    def caller(
        a: pl.Tensor,
        b: pl.Tensor,
        out_a: pl.Tensor,
        out_b: pl.Tensor,
    ):
        out_a = copy_helper(a, out_a)
        out_b = copy_helper(b, out_b)
        return out_a

    program = caller.specialize_program(
        {
            "a": pl.Tensor[[8, 16], pl.FP32],
            "b": pl.Tensor[[16, 8], pl.FP32],
            "out_a": pl.Tensor[[8, 16], pl.FP32],
            "out_b": pl.Tensor[[16, 8], pl.FP32],
        },
        auto_scope=False,
    )
    helpers = [fn for fn in program.functions.values() if fn.name.startswith("copy_helper")]
    assert len(helpers) == 2
    shapes = sorted(tuple(d.value for d in fn.params[0].type.shape) for fn in helpers)
    assert shapes == [(8, 16), (16, 8)]


def test_specialize_program_rejects_invalid_annotations_and_extern(tmp_path):
    @pl.jit.inline
    def valid_inline(x: pl.Tensor[[16, 16], pl.FP32]):
        return x

    with pytest.raises(TypeError, match="annotations must be a Mapping"):
        valid_inline.specialize_program([("x", pl.Tensor[[16, 16], pl.FP32])])  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="annotation keys must be str"):
        valid_inline.specialize_program({123: pl.Tensor[[16, 16], pl.FP32]})  # type: ignore[dict-item]

    cpp = tmp_path / "dummy.cpp"
    cpp.write_text("// stub\n", encoding="utf-8")

    @pl.jit.extern(source=str(cpp), core_type="aiv")
    def extern_stub(x: pl.Tensor[[16, 16], pl.FP32]): ...

    with pytest.raises(ValueError, match="extern"):
        extern_stub.specialize_program()


@pytest.mark.parametrize("auto_scope", [False, True])
def test_specialize_program_rejects_auto_scope_for_unsupported_kinds(auto_scope):
    @pl.jit.incore
    def incore_fn(x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        return pl.store(pl.load(x, [0, 0], [16, 16]), [0, 0], out)

    @pl.jit.opaque
    def opaque_fn(x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        return pl.store(pl.load(x, [0, 0], [16, 16]), [0, 0], out)

    with pytest.raises(TypeError, match="auto_scope"):
        incore_fn.specialize_program(auto_scope=auto_scope)

    with pytest.raises(TypeError, match="auto_scope"):
        opaque_fn.specialize_program(auto_scope=auto_scope)


def test_specialize_program_annotation_overrides_apply_to_classification():
    @pl.jit
    def scaled_copy(
        x: pl.Tensor[[8], pl.FP32],
        out: pl.Tensor[[8], pl.FP32],
        n: pl.Scalar[pl.INT32],
    ):
        return out

    orig_annotations = dict(scaled_copy._func.__annotations__)
    program = scaled_copy.specialize_program(
        {
            "out": pl.Out[pl.Tensor[[16], pl.FP32]],
            "x": pl.Tensor[[16], pl.FP32],
            "n": pl.Scalar[pl.INT64],
        }
    )
    entry = next(fn for fn in program.functions.values() if fn.name == "scaled_copy")
    assert entry.params[0].type.shape[0].value == 16
    assert entry.param_directions == [ir.ParamDirection.In, ir.ParamDirection.Out, ir.ParamDirection.In]
    assert entry.params[2].type.dtype == DataType.INT64
    assert dict(scaled_copy._func.__annotations__) == orig_annotations

    @pl.jit.inline
    def identity(x):
        return x

    id_prog = identity.specialize_program({"x": pl.Tensor[[8], pl.FP32]})
    id_entry = next(fn for fn in id_prog.functions.values() if fn.name == "identity")
    assert tuple(d.value for d in id_entry.params[0].type.shape) == (8,)
    assert id_entry.params[0].type.dtype == DataType.FP32


def test_specialize_program_resolves_string_annotation_overrides(monkeypatch):
    @pl.jit
    def string_copy(
        x: pl.Tensor[[8], pl.FP32],
        out: pl.Tensor[[8], pl.FP32],
        inout: pl.Tensor[[8], pl.FP32],
        n: pl.Scalar[pl.INT32],
    ):
        return out

    monkeypatch.setitem(string_copy._func.__globals__, "_str_override_extent", 16)
    orig_annotations = dict(string_copy._func.__annotations__)
    program = string_copy.specialize_program(
        {
            "x": "pl.Tensor[[_str_override_extent], pl.FP32]",
            "out": "pl.Out[pl.Tensor[[_str_override_extent], pl.FP32]]",
            "inout": "pl.InOut[pl.Tensor[[_str_override_extent], pl.FP32]]",
            "n": "pl.Scalar[pl.INT64]",
        }
    )
    entry = next(fn for fn in program.functions.values() if fn.name == "string_copy")
    assert [tuple(d.value for d in entry.params[i].type.shape) for i in range(3)] == [
        (16,),
        (16,),
        (16,),
    ]
    assert entry.param_directions == [
        ir.ParamDirection.In,
        ir.ParamDirection.Out,
        ir.ParamDirection.InOut,
        ir.ParamDirection.In,
    ]
    assert entry.params[3].type.dtype == DataType.INT64
    assert dict(string_copy._func.__annotations__) == orig_annotations

    @pl.jit.inline
    def identity_unannotated(x):
        return x

    id_prog = identity_unannotated.specialize_program({"x": "pl.Tensor[[8], pl.FP32]"})
    id_entry = next(fn for fn in id_prog.functions.values() if fn.name == "identity_unannotated")
    assert tuple(d.value for d in id_entry.params[0].type.shape) == (8,)
    assert id_entry.params[0].type.dtype == DataType.FP32

    @pl.jit
    def chip_copy(state: pl.Tensor, out: pl.Out[pl.Tensor]) -> None:
        with pl.at(level=pl.Level.CORE_GROUP):
            out[:, :] = state[:, :]

    @pl.jit.host
    def host_array_copy(state, out):
        for r in pl.range(2):
            x = pl.array.get_element(state, r)
            chip_copy(x, out[r], worker=r)

    arr_prog = host_array_copy.specialize_program(
        {
            "state": "pl.Array[2, pl.Tensor[[8, 8], pl.FP32]]",
            "out": "pl.Out[pl.Array[2, pl.Tensor[[8, 8], pl.FP32]]]",
        }
    )
    arr_entry = arr_prog.get_function("host_array_copy")
    assert arr_entry is not None
    assert arr_entry.param_directions == [ir.ParamDirection.In, ir.ParamDirection.Out]
    for param in arr_entry.params:
        assert isinstance(param.type, ir.TensorArrayType)
        assert param.type.extent == 2
        assert [d.value for d in param.type.element_type.shape if isinstance(d, ir.ConstInt)] == [8, 8]
        assert param.type.element_type.dtype == DataType.FP32


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
