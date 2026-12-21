# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A tensor view created inside ``pl.spmd`` is materialized at its dispatch site.

Caller-computable slices move outside the dispatch scope during outlining.
Other descriptors, such as a reshape of that slice, can remain local to the
SPMD wrapper. Both direct kernels and mixed Groups must receive the selected
region and its launch metadata.
"""

import re
from pathlib import Path

import pypto.language as pl
import pytest
from pypto import backend, ir
from pypto.backend import BackendType
from pypto.backend.pto_backend import generate
from pypto.pypto_core import passes
from pypto.runtime import ExecutionMode, RunConfig

_KERNEL_SRC = '#include <cstdint>\nextern "C" void kernel_entry(int64_t* args) { (void)args; }\n'


@pytest.fixture(autouse=True)
def _setup_backend():
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    yield
    backend.reset_for_testing()


@pytest.fixture
def cpp(tmp_path: Path) -> Path:
    path = tmp_path / "noop.cpp"
    path.write_text(_KERNEL_SRC)
    return path


@pytest.fixture(params=["aiv", "mixed"])
def kernel_type(request):
    # A mixed external adds a Group between the SPMD wrapper and the kernel.
    return request.param


@pytest.fixture
def copy_kernel(cpp, kernel_type):
    @pl.jit.extern(core_type=kernel_type, aiv_source=cpp, aic_source=cpp if kernel_type == "mixed" else None)
    def copy(x: pl.Tensor, out: pl.Out[pl.Tensor]) -> pl.Tensor: ...

    return copy


@pytest.fixture
def fill_kernel(cpp, kernel_type):
    @pl.jit.extern(core_type=kernel_type, aiv_source=cpp, aic_source=cpp if kernel_type == "mixed" else None)
    def fill(out: pl.Out[pl.Tensor]) -> pl.Tensor: ...

    return fill


def _orchestration(tmp_path: Path, entry) -> str:
    with passes.PassContext([], runtime=passes.runtime_kind_from_name("host_build_graph")):
        if isinstance(entry, ir.Program):
            lowered = ir.PassManager.get_strategy(ir.OptimizationStrategy.Default).run_passes(entry)
        else:
            lowered = entry.lower(config=RunConfig(execution_mode=ExecutionMode.ONBOARD))
        files = generate(lowered, str(tmp_path / "codegen"), skip_ptoas=True)
    return next(
        source
        for path, source in files.items()
        if path.startswith("orchestration/") and path.endswith(".cpp")
    )


def _slice_name(source: str, parent: str) -> str:
    """Find the slice by its producer regardless of which stage assigned its name."""
    view = re.search(rf"Tensor (\w+) = {parent}\.view\(", source)
    assert view, source
    return view[1]


def test_slice_inside_spmd_is_materialized(tmp_path, copy_kernel, kernel_type):
    @pl.jit
    def entry(x: pl.Tensor[[4, 128], pl.FP32], out: pl.Out[pl.Tensor[[1, 128], pl.FP32]]):
        for i in pl.range(4):
            with pl.spmd(1):
                out = copy_kernel(x[i : i + 1, :], out)
        return out

    source = _orchestration(tmp_path, entry)

    # Forwarding the whole parameter would silently read row zero on every iteration.
    view = _slice_name(source, "ext_x")
    assert f"{view}_offsets[2] = {{static_cast<uint32_t>(i), 0}}" in source, source
    assert re.findall(r"\.add_input\((\w+)\)", source) == [view], source
    assert ".add_inout(ext_out)" in source, source
    if kernel_type == "mixed":
        assert "rt_submit_task(mixed_0, params_t0);" in source, source


def test_mixed_bridge_no_dep_on_materialized_view(tmp_path, cpp):
    """``pl.no_dep`` on a bridged Group actual survives view materialization."""

    @pl.program
    class NoDepBridge:
        @pl.function(type=pl.FunctionType.AIC, external_source=cpp)
        def mix_aic(
            self,
            x: pl.Tensor[[1, 128], pl.FP32],
            out: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
        ) -> pl.Tensor[[1, 128], pl.FP32]: ...

        @pl.function(type=pl.FunctionType.AIV, external_source=cpp)
        def mix_aiv(
            self,
            x: pl.Tensor[[1, 128], pl.FP32],
            out: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
        ) -> pl.Tensor[[1, 128], pl.FP32]: ...

        @pl.function(type=pl.FunctionType.Group)
        def mix(
            self,
            x: pl.Tensor[[1, 128], pl.FP32],
            out: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
        ) -> pl.Tensor[[1, 128], pl.FP32]:
            r = self.mix_aic(x, out)
            self.mix_aiv(x, out)
            return r

        @pl.function(type=pl.FunctionType.Spmd)
        def wrapped(self, x: pl.Tensor[[4, 128], pl.FP32], out: pl.InOut[pl.Tensor[[1, 128], pl.FP32]]):
            pl.func_attr({"core_num": 1})
            row = x[1:2, :]
            self.mix(pl.no_dep(row), out)

        @pl.function(type=pl.FunctionType.Orchestration)
        def entry(self, x: pl.Tensor[[4, 128], pl.FP32], out: pl.InOut[pl.Tensor[[1, 128], pl.FP32]]):
            self.wrapped(x, out)

    source = _orchestration(tmp_path, NoDepBridge)
    view = re.search(r"Tensor (\w+) = ext_x\.view\(", source)
    assert view and f"add_no_dep({view[1]})" in source, source


def test_returned_bridged_mixed_view_is_rejected(tmp_path, cpp):
    """Returning a bridged view from the Spmd wrapper must not alias its parent."""

    @pl.program
    class ReturnedView:
        @pl.function(type=pl.FunctionType.AIC, external_source=cpp)
        def fill_aic(self, out: pl.Out[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]: ...

        @pl.function(type=pl.FunctionType.AIV, external_source=cpp)
        def fill_aiv(self, out: pl.Out[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]: ...

        @pl.function(type=pl.FunctionType.Group)
        def fill(self, out: pl.Out[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
            r = self.fill_aic(out)
            self.fill_aiv(out)
            return r

        @pl.function(type=pl.FunctionType.Spmd)
        def wrapped(self, out: pl.Out[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
            pl.func_attr({"core_num": 1})
            transposed = pl.transpose(out, axis1=0, axis2=1)
            return self.fill(transposed)

        @pl.function(type=pl.FunctionType.Orchestration)
        def entry(self, out: pl.Out[pl.Tensor[[128, 128], pl.FP32]]):
            _part = self.wrapped(out)

    with pytest.raises((ValueError, RuntimeError), match="materialized view"):
        _orchestration(tmp_path, ReturnedView)


def test_dump_tag_follows_materialized_view(tmp_path, copy_kernel):
    @pl.jit
    def entry(x: pl.Tensor[[4, 128], pl.FP32], out: pl.Out[pl.Tensor[[1, 128], pl.FP32]]):
        with pl.spmd(1, dumps=[x]):
            out = copy_kernel(x[1:2, :], out)
        return out

    source = _orchestration(tmp_path, entry)
    view = re.search(r"\.add_input\((\w+)\)", source)
    assert view and f".dump({view[1]})" in source, source


def test_outer_no_dep_on_materialized_input(tmp_path, cpp):
    @pl.program
    class NoDep:
        @pl.function(type=pl.FunctionType.AIV, external_source=cpp)
        def consume(self, x: pl.Tensor[[1, 128], pl.FP32], out: pl.InOut[pl.Tensor[[1, 128], pl.FP32]]): ...

        @pl.function(type=pl.FunctionType.Spmd)
        def wrapped(self, x: pl.Tensor[[4, 128], pl.FP32], out: pl.InOut[pl.Tensor[[1, 128], pl.FP32]]):
            pl.func_attr({"core_num": 1})
            row = x[1:2, :]
            self.consume(row, out)

        @pl.function(type=pl.FunctionType.Orchestration)
        def entry(self, x: pl.Tensor[[4, 128], pl.FP32], out: pl.InOut[pl.Tensor[[1, 128], pl.FP32]]):
            self.wrapped(pl.no_dep(x), out)

    source = _orchestration(tmp_path, NoDep)
    assert ".add_no_dep(view)" in source, source


def test_inner_no_dep_survives_loop_promotion(tmp_path, cpp):
    @pl.program
    class NoDep:
        @pl.function(type=pl.FunctionType.AIV, external_source=cpp)
        def fill(self, out: pl.InOut[pl.Tensor[[1, 128], pl.FP32]]): ...

        @pl.function(type=pl.FunctionType.Spmd)
        def wrapped(self, out: pl.InOut[pl.Tensor[[4, 128], pl.FP32]]) -> pl.Tensor[[4, 128], pl.FP32]:
            pl.func_attr({"core_num": 1})
            row = out[1:2, :]
            self.fill(pl.no_dep(row))
            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def entry(self, out: pl.InOut[pl.Tensor[[4, 128], pl.FP32]]):
            for _ in pl.range(4):
                out = self.wrapped(out)

    source = _orchestration(tmp_path, NoDep)
    assert ".add_no_dep(view)" in source, source
    assert ".add_inout(view)" not in source, source


def test_shared_offset_is_emitted_once(tmp_path, cpp):
    @pl.program
    class TwoRows:
        @pl.function(type=pl.FunctionType.AIV, external_source=cpp)
        def consume(
            self,
            x: pl.Tensor[[1, 128], pl.FP32],
            y: pl.Tensor[[1, 128], pl.FP32],
            again: pl.Tensor[[1, 128], pl.FP32],
            out: pl.InOut[pl.Tensor[[1, 128], pl.FP32]],
        ): ...

        @pl.function(type=pl.FunctionType.Spmd)
        def wrapped(
            self,
            x: pl.Tensor[[6, 128], pl.FP32],
            i: pl.Scalar[pl.INDEX],
            out: pl.InOut[pl.Tensor[[1, 128], pl.FP32]],
        ):
            pl.func_attr({"core_num": 1})
            a = i + 1
            b = a + 1
            first = x[a : a + 1, :]
            second = x[b : b + 1, :]
            self.consume(first, second, first, out)

        @pl.function(type=pl.FunctionType.Orchestration)
        def entry(self, x: pl.Tensor[[6, 128], pl.FP32], out: pl.InOut[pl.Tensor[[1, 128], pl.FP32]]):
            self.wrapped(x, 1, out)

    source = _orchestration(tmp_path, TwoRows)
    names = re.findall(r"Tensor (\w+) = \w+\.view\(", source)
    assert len(names) == 2, source
    assert re.findall(r"\.add_input\((\w+)\)", source) == [names[0], names[1], names[0]], source
    assert "int64_t b = (a + 1);" in source, source
    for name in ("a", "b"):
        assert source.count(f"int64_t {name} = ") == 1, source
        assert f"static_cast<uint32_t>({name})" in source, source


def test_local_scalar_view_offset_is_resolved(tmp_path, copy_kernel):
    """A scalar local in the offset is expanded, not emitted as a bare name."""

    @pl.jit
    def entry(x: pl.Tensor[[17, 128], pl.FP32], out: pl.Out[pl.Tensor[[1, 128], pl.FP32]]):
        for i in pl.range(4):
            with pl.spmd(1):
                j = i + 1
                k = j * j
                out = copy_kernel(x[k : k + 1, :], out)
        return out

    source = _orchestration(tmp_path, entry)

    # Each binding is emitted once, in dependency order, and referenced by name;
    # inlining the chain would duplicate `j * j` inside the descriptor.
    assert len(re.findall(r"(?:auto|int64_t) j = ", source)) == 1
    assert len(re.findall(r"(?:auto|int64_t) k = ", source)) == 1
    assert "static_cast<uint32_t>(k)" in source


@pytest.mark.parametrize("dynamic", [False, True])
def test_multiple_local_views_are_forwarded(tmp_path, cpp, dynamic):
    rows = pl.dynamic("rows") if dynamic else 4

    @pl.program
    class Views:
        @pl.function(type=pl.FunctionType.AIV, external_source=cpp)
        def consume(
            self,
            a: pl.Tensor[[2, 256], pl.FP32],
            b: pl.Tensor[[128, 4], pl.FP32],
            c: pl.Tensor[[8, 64], pl.FP32],
            d: pl.Tensor[[rows, 128], pl.FP4E2M1X2],
            n: pl.Scalar[pl.INDEX],
            out: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
        ) -> pl.Tensor[[1, 128], pl.FP32]: ...

        @pl.function(type=pl.FunctionType.Orchestration)
        def entry(
            self,
            x: pl.Tensor[[4, 128], pl.FP32],
            payload: pl.Tensor[[rows, 128], pl.UINT8],
            out: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
        ) -> pl.Tensor[[1, 128], pl.FP32]:
            n = pl.tensor.dim(payload, 0)
            with pl.spmd(1):
                a = pl.reshape(x, [2, 256])
                b = pl.transpose(x, axis1=0, axis2=1)
                c = pl.tensor.view(x, [8, 64])
                d = pl.reinterpret_view(payload, pl.FP4E2M1X2)
                out = self.consume(a, b, c, d, n, out)
            return out

    source = _orchestration(tmp_path, Views)
    reshapes = re.findall(r"Tensor (\w+) = \w+\.reshape\(", source)
    transposes = re.findall(r"Tensor (\w+) = \w+\.transpose\(", source)
    aliases = re.findall(r"(\w+)\.dtype = DataType::FP4E2M1;", source)
    assert len(reshapes) == 2 and len(transposes) == len(aliases) == 1, source
    for name in reshapes + transposes + aliases:
        assert f"add_input({name})" in source


def test_width_changing_view_is_rejected(tmp_path, cpp):
    @pl.program
    class WidthChange:
        @pl.function(type=pl.FunctionType.AIV, external_source=cpp)
        def consume(
            self, x: pl.Tensor[[4, 256], pl.INT16], out: pl.Out[pl.Tensor[[1, 128], pl.FP32]]
        ) -> pl.Tensor[[1, 128], pl.FP32]: ...

        @pl.function(type=pl.FunctionType.Orchestration)
        def entry(
            self, x: pl.Tensor[[4, 128], pl.FP32], out: pl.Out[pl.Tensor[[1, 128], pl.FP32]]
        ) -> pl.Tensor[[1, 128], pl.FP32]:
            with pl.spmd(1):
                alias = pl.reinterpret_view(x, pl.INT16)
                out = self.consume(alias, out)
            return out

    with pytest.raises((ValueError, RuntimeError), match="only same-shape packed|cannot change"):
        _orchestration(tmp_path, WidthChange)


def test_reshape_of_hoisted_slice_reaches_kernel(tmp_path, copy_kernel):
    """The slice moves into orchestration, but the reshape stays in the Spmd wrapper."""

    @pl.jit
    def entry(x: pl.Tensor[[4, 128], pl.FP32], out: pl.Out[pl.Tensor[[1, 128], pl.FP32]]):
        with pl.spmd(1, dumps=[x]) as _tid:
            rows = x[1:3, :]
            out = copy_kernel(pl.reshape(rows, [1, 256]), out)
        return out

    source = _orchestration(tmp_path, entry)
    rows = _slice_name(source, "ext_x")
    assert f"{rows}_offsets[2] = {{1, 0}}" in source, source
    view = re.search(rf"Tensor (\w+) = {rows}\.reshape\(", source)
    assert view, source
    assert f"{view[1]}_shapes[2] = {{1, 256}}" in source, source
    assert re.findall(r"\.add_input\((\w+)\)", source) == [view[1]], source
    assert f".dump({view[1]})" in source, source


def test_nested_local_view_is_rejected(tmp_path, copy_kernel):
    """Both reshapes stay in the wrapper, so the second has no parameter as its base."""

    @pl.jit
    def entry(x: pl.Tensor[[4, 128], pl.FP32], out: pl.Out[pl.Tensor[[1, 128], pl.FP32]]):
        with pl.spmd(1):
            rows = pl.reshape(x, [2, 256])
            out = copy_kernel(pl.reshape(rows, [1, 512]), out)
        return out

    with pytest.raises((ValueError, RuntimeError), match="another local view"):
        _orchestration(tmp_path, entry)


def test_output_view_uses_outer_inout_direction(tmp_path, fill_kernel):
    """The outer launch's direction is kept for a materialized output view.

    Inside the wrapper there is no enclosing loop or prior writer, so the
    inner call classifies the argument as OutputExisting. The outer launch
    promotes it to InOut; using the inner direction would drop WAW ordering.
    """

    @pl.jit
    def entry(out: pl.Out[pl.Tensor[[1, 128], pl.FP32]]):
        for i in pl.range(4):
            with pl.spmd(1):
                _result = fill_kernel(out[0:1, :])
        return out

    source = _orchestration(tmp_path, entry)

    view = _slice_name(source, "ext_out")
    assert f"add_inout({view})" in source, source
    assert f"add_output({view})" not in source, source


def test_input_view_with_escaping_result_is_allowed(tmp_path, copy_kernel):
    """A read-only view does not affect the returned Out parameter's alias."""

    @pl.jit
    def entry(
        x: pl.Tensor[[2, 128], pl.FP32],
        out: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
    ):
        with pl.spmd(1):
            res = copy_kernel(x[0:1, :], out)
        return res

    source = _orchestration(tmp_path, entry)

    view = _slice_name(source, "ext_x")
    assert f"add_input({view})" in source, source


def test_repeated_dispatch_can_return_parent(tmp_path, cpp):
    """The kernel writes through a view, but the wrapper explicitly returns its parent."""

    @pl.program
    class Parent:
        @pl.function(type=pl.FunctionType.AIV, external_source=cpp)
        def fill(self, row: pl.Out[pl.Tensor[[1, 128], pl.FP32]]) -> pl.Tensor[[1, 128], pl.FP32]: ...

        @pl.function(type=pl.FunctionType.Spmd)
        def wrapped(
            self, x: pl.InOut[pl.Tensor[[4, 128], pl.FP32]], i: pl.Scalar[pl.INDEX]
        ) -> pl.Tensor[[4, 128], pl.FP32]:
            pl.func_attr({"core_num": 1})
            offset = i + 1
            row = x[offset : offset + 1, :]
            _part = self.fill(row)
            return x

        @pl.function(type=pl.FunctionType.Orchestration)
        def entry(self, x: pl.InOut[pl.Tensor[[4, 128], pl.FP32]]) -> pl.Tensor[[4, 128], pl.FP32]:
            x = self.wrapped(x, 0)
            x = self.wrapped(x, 1)
            return x

    source = _orchestration(tmp_path, Parent)
    offsets = re.findall(r"int64_t (offset\w*) = ", source)
    assert len(set(offsets)) == 2, source
    for name in offsets:
        assert f"static_cast<uint32_t>({name})" in source, source


def test_direct_return_of_transposed_output_is_rejected(tmp_path, cpp):
    """A square transpose preserves shape but changes strides. Returning the parent loses them."""

    @pl.program
    class DirectReturn:
        @pl.function(type=pl.FunctionType.AIV, external_source=cpp)
        def fill(self, out: pl.Out[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]: ...

        @pl.function(type=pl.FunctionType.Spmd)
        def wrapped(self, out: pl.Out[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
            pl.func_attr({"core_num": 1})
            transposed = pl.transpose(out, axis1=0, axis2=1)
            return self.fill(transposed)

        @pl.function(type=pl.FunctionType.Orchestration)
        def entry(self, out: pl.Out[pl.Tensor[[128, 128], pl.FP32]]):
            _part = self.wrapped(out)

    with pytest.raises((ValueError, RuntimeError), match="materialized view"):
        _orchestration(tmp_path, DirectReturn)


def test_second_tuple_output_view_is_rejected(tmp_path):
    @pl.program
    class TupleOutput:
        @pl.function(type=pl.FunctionType.AIV)
        def fill(
            self,
            first: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
            second: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
        ) -> pl.Tuple[pl.Tensor[[128, 128], pl.FP32], pl.Tensor[[128, 128], pl.FP32]]:
            return (first, second)

        @pl.function(type=pl.FunctionType.Spmd)
        def wrapped(
            self,
            first: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
            second: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
        ) -> pl.Tuple[pl.Tensor[[128, 128], pl.FP32], pl.Tensor[[128, 128], pl.FP32]]:
            pl.func_attr({"core_num": 1})
            transposed = pl.transpose(second, axis1=0, axis2=1)
            result = self.fill(first, transposed)
            return result

        @pl.function(type=pl.FunctionType.Orchestration)
        def entry(
            self,
            first: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
            second: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
        ):
            _result = self.wrapped(first, second)

    with pytest.raises((ValueError, RuntimeError), match="materialized view"):
        _orchestration(tmp_path, TupleOutput)


def test_packed_view_result_is_rejected(tmp_path, cpp):
    """Packing a view result in a local tuple must preserve its escape path."""

    @pl.program
    class PackedResult:
        @pl.function(type=pl.FunctionType.AIV, external_source=cpp)
        def fill(self, out: pl.Out[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]: ...

        @pl.function(type=pl.FunctionType.Spmd)
        def wrapped(
            self,
            flag: pl.Scalar[pl.INT32],
            first: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
            second: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
        ) -> pl.Tuple[pl.Tensor[[128, 128], pl.FP32], pl.Tensor[[128, 128], pl.FP32]]:
            pl.func_attr({"core_num": 1})
            transposed = pl.transpose(second, axis1=0, axis2=1)
            part = self.fill(transposed)
            if flag == 1:
                packed = (first, part)
            else:
                packed = (first, transposed)
            return packed

        @pl.function(type=pl.FunctionType.Orchestration)
        def entry(
            self,
            flag: pl.Scalar[pl.INT32],
            first: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
            second: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
        ):
            _result = self.wrapped(flag, first, second)

    with pytest.raises((ValueError, RuntimeError), match="materialized view"):
        _orchestration(tmp_path, PackedResult)


def test_returned_view_preserves_offset(tmp_path, fill_kernel, copy_kernel):
    """The consumer must read the same hoisted row that the kernel wrote."""

    @pl.jit
    def entry(out: pl.Out[pl.Tensor[[4, 128], pl.FP32]], result: pl.Out[pl.Tensor[[1, 128], pl.FP32]]):
        with pl.spmd(1):
            part = fill_kernel(out[1:2, :])
        result = copy_kernel(part, result)
        return out, result

    source = _orchestration(tmp_path, entry)
    view = _slice_name(source, "ext_out")
    assert f"{view}_offsets[2] = {{1, 0}}" in source, source
    assert f"params_t0.add_output({view})" in source, source
    assert f"params_t1.add_input({view})" in source, source


def test_readonly_view_of_inout_base_stays_input(tmp_path, copy_kernel):
    """A read-only view keeps Input even when the base is InOut.

    Copying the outer InOut onto the read slice would register a pure read as
    a write and add spurious ordering.
    """

    @pl.jit
    def entry(
        x: pl.InOut[pl.Tensor[[2, 128], pl.FP32]],
        out: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
    ):
        for i in pl.range(4):
            with pl.spmd(1):
                out = copy_kernel(x[0:1, :], out)
        return x, out

    source = _orchestration(tmp_path, entry)

    view = _slice_name(source, "ext_x")
    assert f"add_input({view})" in source, source
    assert f"add_inout({view})" not in source, source


def test_hoisted_view_through_if_yield(tmp_path, fill_kernel):
    """Both branches return the same hoisted slice, so the wrapper has a single writeback."""

    @pl.jit
    def entry(
        out: pl.Out[pl.Tensor[[4, 128], pl.FP32]],
        flag: pl.Scalar[pl.INT32],
    ):
        with pl.spmd(1):
            part = fill_kernel(out[1:2, :])
            if flag == 1:
                selected = part
            else:
                selected = part
        return selected

    source = _orchestration(tmp_path, entry)
    view = _slice_name(source, "ext_out")
    assert f"{view}_offsets[2] = {{1, 0}}" in source, source
    assert f"add_inout({view})" in source, source


def test_control_flow_offset_is_rejected(tmp_path, copy_kernel):
    """A control-flow result is not emitted at the call site, so reject it."""

    @pl.jit
    def entry(
        x: pl.Tensor[[8, 128], pl.FP32],
        a: pl.Scalar[pl.INDEX],
        out: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
    ):
        for i in pl.range(4):
            with pl.spmd(1):
                if a > 0:
                    j = i + 1
                else:
                    j = i + 2
                out = copy_kernel(x[j : j + 1, :], out)
        return out

    with pytest.raises((ValueError, RuntimeError), match="cannot resolve local value"):
        _orchestration(tmp_path, entry)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
