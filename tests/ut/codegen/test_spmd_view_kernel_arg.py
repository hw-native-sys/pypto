# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A tensor view created inside ``pl.spmd`` is materialized at its dispatch site.

Regression for a host-built graph passing ``x[i:i + 1, :]`` directly to an
external kernel: the call normalizer binds the view to a local SSA value inside
the outlined SPMD wrapper, which the dispatcher rejected because only wrapper
parameters could be forwarded. The view is orchestration-level IR, so it is
emitted next to the dispatch, exactly as when the author binds it before the
scope.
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


def _write_kernel(tmp_path: Path) -> Path:
    cpp = tmp_path / "noop.cpp"
    cpp.write_text(_KERNEL_SRC)
    return cpp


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


def test_slice_inside_spmd_is_materialized(tmp_path):
    cpp = _write_kernel(tmp_path)

    @pl.jit.extern(core_type="aiv", aiv_source=cpp)
    def noop(x: pl.Tensor, out: pl.Out[pl.Tensor]) -> pl.Tensor: ...

    @pl.jit
    def entry(x: pl.Tensor[[4, 128], pl.FP32], out: pl.Out[pl.Tensor[[1, 128], pl.FP32]]):
        for i in pl.range(4):
            with pl.spmd(1):
                out = noop(x[i : i + 1, :], out)
        return out

    source = _orchestration(tmp_path, entry)

    views = re.findall(r"Tensor (\w+) = \w+\.view\(", source)
    assert views, source
    forwarded = [name for name in views if re.search(rf"add_\w+\({re.escape(name)}\)", source)]
    assert forwarded, source


def test_dump_tag_follows_materialized_view(tmp_path):
    cpp = _write_kernel(tmp_path)

    @pl.jit.extern(core_type="aiv", aiv_source=cpp)
    def copy(x: pl.Tensor, out: pl.Out[pl.Tensor]) -> pl.Tensor: ...

    @pl.jit
    def entry(x: pl.Tensor[[4, 128], pl.FP32], out: pl.Out[pl.Tensor[[1, 128], pl.FP32]]):
        with pl.spmd(1, dumps=[x]):
            out = copy(x[1:2, :], out)
        return out

    source = _orchestration(tmp_path, entry)
    view = re.search(r"\.add_input\((\w+)\)", source)
    assert view and f".dump({view[1]})" in source, source


def test_outer_no_dep_on_materialized_input(tmp_path):
    cpp = _write_kernel(tmp_path)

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


def test_inner_no_dep_survives_loop_promotion(tmp_path):
    cpp = _write_kernel(tmp_path)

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


def test_two_local_offsets_have_distinct_bindings(tmp_path):
    cpp = _write_kernel(tmp_path)

    @pl.program
    class TwoRows:
        @pl.function(type=pl.FunctionType.AIV, external_source=cpp)
        def consume(
            self,
            x: pl.Tensor[[1, 128], pl.FP32],
            y: pl.Tensor[[1, 128], pl.FP32],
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
            b = i + 2
            first = x[a : a + 1, :]
            second = x[b : b + 1, :]
            self.consume(first, second, out)

        @pl.function(type=pl.FunctionType.Orchestration)
        def entry(self, x: pl.Tensor[[6, 128], pl.FP32], out: pl.InOut[pl.Tensor[[1, 128], pl.FP32]]):
            self.wrapped(x, 1, out)

    source = _orchestration(tmp_path, TwoRows)
    for name in ("a", "b"):
        assert source.count(f"auto {name} = ") == 1, source
        assert f"static_cast<uint32_t>({name})" in source, source


def test_local_scalar_view_offset_is_resolved(tmp_path):
    """A scalar local in the offset is expanded, not emitted as a bare name."""
    cpp = _write_kernel(tmp_path)

    @pl.jit.extern(core_type="aiv", aiv_source=cpp)
    def noop(x: pl.Tensor, out: pl.Out[pl.Tensor]) -> pl.Tensor: ...

    @pl.jit
    def entry(x: pl.Tensor[[17, 128], pl.FP32], out: pl.Out[pl.Tensor[[1, 128], pl.FP32]]):
        for i in pl.range(4):
            with pl.spmd(1):
                j = i + 1
                k = j * j
                out = noop(x[k : k + 1, :], out)
        return out

    source = _orchestration(tmp_path, entry)

    # Each binding is emitted once, in dependency order, and referenced by name;
    # inlining the chain would duplicate `j * j` inside the descriptor.
    assert len(re.findall(r"(?:auto|int64_t) j = ", source)) == 1
    assert len(re.findall(r"(?:auto|int64_t) k = ", source)) == 1
    assert "static_cast<uint32_t>(k)" in source


def test_multiple_local_views_are_forwarded(tmp_path):
    cpp = _write_kernel(tmp_path)

    @pl.program
    class Views:
        @pl.function(type=pl.FunctionType.AIV, external_source=cpp)
        def consume(
            self,
            a: pl.Tensor[[2, 256], pl.FP32],
            b: pl.Tensor[[128, 4], pl.FP32],
            c: pl.Tensor[[8, 64], pl.FP32],
            d: pl.Tensor[[4, 128], pl.FP4E2M1X2],
            out: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
        ) -> pl.Tensor[[1, 128], pl.FP32]: ...

        @pl.function(type=pl.FunctionType.Orchestration)
        def entry(
            self,
            x: pl.Tensor[[4, 128], pl.FP32],
            payload: pl.Tensor[[4, 128], pl.UINT8],
            out: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
        ) -> pl.Tensor[[1, 128], pl.FP32]:
            with pl.spmd(1):
                a = pl.reshape(x, [2, 256])
                b = pl.transpose(x, axis1=0, axis2=1)
                c = pl.tensor.view(x, [8, 64])
                d = pl.reinterpret_view(payload, pl.FP4E2M1X2)
                out = self.consume(a, b, c, d, out)
            return out

    source = _orchestration(tmp_path, Views)
    reshapes = re.findall(r"Tensor (\w+) = \w+\.reshape\(", source)
    transposes = re.findall(r"Tensor (\w+) = \w+\.transpose\(", source)
    aliases = re.findall(r"(\w+)\.dtype = DataType::FP4E2M1;", source)
    assert len(reshapes) == 2 and len(transposes) == len(aliases) == 1, source
    for name in reshapes + transposes + aliases:
        assert f"add_input({name})" in source


def test_width_changing_view_is_rejected(tmp_path):
    cpp = _write_kernel(tmp_path)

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


def test_nested_local_view_is_rejected(tmp_path):
    cpp = _write_kernel(tmp_path)

    @pl.jit.extern(core_type="aiv", aiv_source=cpp)
    def consume(x: pl.Tensor, out: pl.Out[pl.Tensor]) -> pl.Tensor: ...

    @pl.jit
    def entry(x: pl.Tensor[[4, 128], pl.FP32], out: pl.Out[pl.Tensor[[1, 128], pl.FP32]]):
        with pl.spmd(1):
            rows = x[1:3, :]
            out = consume(pl.reshape(rows, [1, 256]), out)
        return out

    with pytest.raises((ValueError, RuntimeError), match="another local view"):
        _orchestration(tmp_path, entry)


def test_output_view_uses_outer_inout_direction(tmp_path):
    """The outer launch's direction is kept for a materialized output view.

    Inside the wrapper there is no enclosing loop or prior writer, so the
    inner call classifies the argument as OutputExisting. The outer launch
    promotes it to InOut; using the inner direction would drop WAW ordering.
    """
    cpp = _write_kernel(tmp_path)

    @pl.jit.extern(core_type="aiv", aiv_source=cpp)
    def fill(out: pl.Out[pl.Tensor]) -> pl.Tensor: ...

    @pl.jit
    def entry(out: pl.Out[pl.Tensor[[1, 128], pl.FP32]]):
        for i in pl.range(4):
            with pl.spmd(1):
                _result = fill(out[0:1, :])
        return out

    source = _orchestration(tmp_path, entry)

    assert re.search(r"add_inout\(view", source), source
    assert not re.search(r"add_output\(view", source), source


def test_input_view_with_escaping_result_is_allowed(tmp_path):
    """A read-only view does not affect the returned Out parameter's alias."""
    cpp = _write_kernel(tmp_path)

    @pl.jit.extern(core_type="aiv", aiv_source=cpp)
    def copy(src: pl.Tensor, out: pl.Out[pl.Tensor]) -> pl.Tensor: ...

    @pl.jit
    def entry(
        x: pl.Tensor[[2, 128], pl.FP32],
        out: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
    ):
        with pl.spmd(1):
            res = copy(x[0:1, :], out)
        return res

    source = _orchestration(tmp_path, entry)

    assert re.search(r"add_input\(view", source), source


def test_direct_return_of_transposed_output_is_rejected(tmp_path):
    """A square transpose preserves shape but changes strides. Returning the parent loses them."""
    cpp = _write_kernel(tmp_path)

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


def test_packed_view_result_is_rejected(tmp_path):
    """Packing a view result in a local tuple must preserve its escape path."""
    cpp = _write_kernel(tmp_path)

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


def test_returned_view_preserves_offset(tmp_path):
    """The outliner rebuilds a returned partial view from the writable parent."""
    cpp = _write_kernel(tmp_path)

    @pl.jit.extern(core_type="aiv", aiv_source=cpp)
    def fill(out: pl.Out[pl.Tensor]) -> pl.Tensor: ...

    @pl.jit
    def entry(out: pl.Out[pl.Tensor[[4, 128], pl.FP32]]):
        with pl.spmd(1):
            part = fill(out[1:2, :])
        return part

    source = _orchestration(tmp_path, entry)
    assert "add_output(view)" in source
    assert re.search(r"offsets\[2\] = \{1, 0\}", source.split("add_output(view)")[-1]), source


def test_readonly_view_of_inout_base_stays_input(tmp_path):
    """A read-only view keeps Input even when the base is InOut.

    Copying the outer InOut onto the read slice would register a pure read as
    a write and add spurious ordering.
    """
    cpp = _write_kernel(tmp_path)

    @pl.jit.extern(core_type="aiv", aiv_source=cpp)
    def copy(src: pl.Tensor, out: pl.Out[pl.Tensor]) -> pl.Tensor: ...

    @pl.jit
    def entry(
        x: pl.InOut[pl.Tensor[[2, 128], pl.FP32]],
        out: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
    ):
        for i in pl.range(4):
            with pl.spmd(1):
                out = copy(x[0:1, :], out)
        return x, out

    source = _orchestration(tmp_path, entry)

    assert re.search(r"add_input\(view", source), source
    assert not re.search(r"add_inout\(view", source), source


def test_escaping_view_through_if_yield_is_rejected(tmp_path):
    """Outlining rejects a conditional result that would need a kernel copy."""
    cpp = _write_kernel(tmp_path)

    @pl.jit.extern(core_type="aiv", aiv_source=cpp)
    def fill(out: pl.Out[pl.Tensor]) -> pl.Tensor: ...

    @pl.jit
    def entry(
        out: pl.Out[pl.Tensor[[4, 128], pl.FP32]],
        flag: pl.Scalar[pl.INT32],
    ):
        with pl.spmd(1):
            part = fill(out[1:2, :])
            if flag == 1:
                selected = part
            else:
                selected = part
        return selected

    with pytest.raises((ValueError, RuntimeError), match="result needs a kernel copy"):
        _orchestration(tmp_path, entry)


def test_control_flow_offset_is_rejected(tmp_path):
    """A control-flow result is not emitted at the call site, so reject it."""
    cpp = _write_kernel(tmp_path)

    @pl.jit.extern(core_type="aiv", aiv_source=cpp)
    def noop(x: pl.Tensor, out: pl.Out[pl.Tensor]) -> pl.Tensor: ...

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
                out = noop(x[j : j + 1, :], out)
        return out

    with pytest.raises((ValueError, RuntimeError), match="cannot resolve local value"):
        _orchestration(tmp_path, entry)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
