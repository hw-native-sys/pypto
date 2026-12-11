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
from pypto import backend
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


def test_local_scalar_view_offset_is_resolved(tmp_path):
    """A scalar local in the offset is expanded, not emitted as a bare name."""
    cpp = _write_kernel(tmp_path)

    @pl.jit.extern(core_type="aiv", aiv_source=cpp)
    def noop(x: pl.Tensor, out: pl.Out[pl.Tensor]) -> pl.Tensor: ...

    @pl.jit
    def entry(x: pl.Tensor[[4, 128], pl.FP32], out: pl.Out[pl.Tensor[[1, 128], pl.FP32]]):
        for i in pl.range(4):
            with pl.spmd(1):
                j = i + 1
                k = j * j
                out = noop(x[k : k + 1, :], out)
        return out

    source = _orchestration(tmp_path, entry)

    # Each binding is emitted once, in dependency order, and referenced by name;
    # inlining the chain would duplicate `j * j` inside the descriptor.
    assert source.count("auto j = ") == 1
    assert source.count("auto k = ") == 1
    assert "static_cast<uint32_t>(k)" in source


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


def test_escaping_view_result_is_rejected(tmp_path):
    """A kernel result written through a partial view cannot be aliased safely.

    Return lineage stops at narrowing views, so the orchestration would alias
    the parent tensor and lose the view offset. Reject instead.
    """
    cpp = _write_kernel(tmp_path)

    @pl.jit.extern(core_type="aiv", aiv_source=cpp)
    def fill(out: pl.Out[pl.Tensor]) -> pl.Tensor: ...

    @pl.jit
    def entry(out: pl.Out[pl.Tensor[[4, 128], pl.FP32]]):
        with pl.spmd(1):
            part = fill(out[1:2, :])
        return part

    with pytest.raises((ValueError, RuntimeError), match="materialized view"):
        _orchestration(tmp_path, entry)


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
        return out

    source = _orchestration(tmp_path, entry)

    assert re.search(r"add_input\(view", source), source
    assert not re.search(r"add_inout\(view", source), source


def test_escaping_view_through_if_yield_is_rejected(tmp_path):
    """A materialized view result routed through an IfStmt yield still escapes.

    Without walking the IfStmt return_vars back to each branch's yielded value,
    the escape probe would miss the alias; codegen would then accept the view
    and the return-lineage fallback would bind the returned name to the parent
    tensor, dropping the view offset.
    """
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

    with pytest.raises((ValueError, RuntimeError), match="materialized view"):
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
