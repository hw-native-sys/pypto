# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Native compilation regressions for JIT control-flow bindings."""

import ast
import textwrap
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pypto.language as pl
import pytest
from pypto.backend import BackendType
from pypto.backend.pto_backend import PartialCodegenError
from pypto.ir import compile as compile_program
from pypto.ir import python_print
from pypto.jit._specialize_body import BodyTransformer
from pypto.jit.specializer import SpecializeContext, TensorMeta, specialize
from pypto.pypto_core import DataType, passes

_TENSOR_ALIAS_WRITES = [
    pytest.param("x = y", id="single"),
    pytest.param("x, _unused = y, y", id="tuple"),
    pytest.param("x = _unused = y", id="chained"),
    pytest.param("x: pl.Tensor[{shape}, pl.FP32] = y", id="annotated"),
]


def _make_ctx(
    func_name: str = "kernel",
    source: str = "",
    func_type: str = "orchestration",
    param_names: list[str] | None = None,
    tensor_meta: dict[str, TensorMeta] | None = None,
    scalar_dtypes: dict | None = None,
    dep_names: list[str] | None = None,
    auto_scope: bool = True,
) -> SpecializeContext:
    # Dynamic dims now live as DynDim entries inside tensor_meta.shape — tests
    # construct them directly when they need dynamic behavior.
    return SpecializeContext(
        func_name=func_name,
        source=source,
        func_type=func_type,
        level=None,
        param_names=param_names or [],
        tensor_meta=tensor_meta or {},
        scalar_dtypes=scalar_dtypes or {},
        dep_names=dep_names or [],
        auto_scope=auto_scope,
    )


def _transform_branch_source(source: str, tensor_meta: dict[str, TensorMeta] | None = None) -> str:
    function = ast.parse(textwrap.dedent(source)).body[0]
    assert isinstance(function, ast.FunctionDef)
    transformer = BodyTransformer(
        tensor_meta=tensor_meta if tensor_meta is not None else {"a": TensorMeta((64, 32), DataType.FP32)},
        dep_names=set(),
        param_names=[arg.arg for arg in function.args.args],
        initial_used_names={
            item.id
            for item in ast.walk(function)
            if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store)
        },
    )
    # This helper only executes the straight-line RHS-order probe. Use the
    # NodeTransformer entry point shared by the baseline and corrected JIT.
    function = transformer.visit(function)
    assert isinstance(function, ast.FunctionDef)
    return ast.unparse(ast.fix_missing_locations(function))


def _run_branch_source(source: str, *args: Any, tensor_meta: dict[str, TensorMeta] | None = None) -> Any:
    namespace: dict[str, Any] = {
        "pl": SimpleNamespace(
            range=range,
            unroll=range,
            scope=nullcontext,
            manual_scope=nullcontext,
            at=lambda *args, **kwargs: nullcontext(),
            Level=SimpleNamespace(CORE_GROUP=0),
            yield_=lambda value: value,
            tensor=SimpleNamespace(dim=lambda tensor, index: tensor.shape[index]),
        ),
        "use": lambda value: value,
    }
    exec(_transform_branch_source(source, tensor_meta), namespace)
    return namespace["f"](*args)


@pytest.mark.parametrize("loop", ["for i in pl.range(2):", "while i < 2:"])
@pytest.mark.parametrize(
    "condition,live_arm",
    [
        ("a.shape[0] == 16", True),
        ("False and flag", False),
        ("True or flag", True),
        ("not (False and flag)", True),
        ("flag and False", False),
        ("flag or True", True),
        ("not (flag and False)", True),
        ("(trips > 0) and False", False),
        ("((trips + 0) > 0) and False", False),
        ("((trips - 1) <= 0) or True", True),
        ("((trips * 2) > 0) and False", False),
        ("((trips & 1) == 0) or True", True),
        ("(-trips > 0) and False", False),
        ("((trips ^ 3) != 0) or True", True),
    ],
)
def test_loop_shape_guard_preserves_unroll_bound(loop, condition, live_arm):
    then_body, else_body = ("pass", "n = 1") if live_arm else ("n = 1", "pass")
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL], trips: pl.Scalar[pl.INDEX]):
            with pl.at(level=pl.Level.CORE_GROUP):
                n, _m = a.shape
                i = 0
                {loop}
                    if {condition}:
                        {then_body}
                    else:
                        {else_body}
                    i = i + 1
                for j in pl.unroll(n):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "out", "flag", "trips"],
        tensor_meta={"a": meta, "out": meta},
        scalar_dtypes={"flag": DataType.BOOL, "trips": DataType.INDEX},
    )
    specialized = specialize("Before", [ctx])
    assert "pl.unroll(16)" in specialized
    program = pl.parse_program(specialized)
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("graph_capture,read_body", [(False, False), (True, False), (True, True)])
def test_capture_overwrite_materializes_only_live_tensor_join(graph_capture, read_body):
    tensor = "x" if read_body else "a"
    work = f"pl.store(pl.load({tensor}, [0, 0], [16, 16]), [0, 0], out)"
    capture = (
        'with pl.graph("recording") as x:\n    with pl.at(level=pl.Level.CORE_GROUP):\n        ' + work
        if graph_capture
        else "with pl.at(level=pl.Level.CORE_GROUP) as x:\n    " + work
    )
    source = textwrap.dedent("""
        def entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL]):
            if flag:
                x, _y = a, a
                x, _y = b, b
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            else:
                x, _y = a, a
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            CAPTURE
            with pl.at(level=pl.Level.CORE_GROUP, deps=[x]):
                pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """).replace("    CAPTURE", textwrap.indent(capture, "    "))
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        source,
        param_names=["a", "b", "out", "flag"],
        tensor_meta={"a": meta, "b": meta if read_body else TensorMeta((16, 16), DataType.BF16), "out": meta},
        scalar_dtypes={"flag": DataType.BOOL},
    )
    program = pl.parse_program(specialize("Before", [ctx]))
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("assignment", _TENSOR_ALIAS_WRITES)
@pytest.mark.parametrize("loop", ["for i in pl.range(2):", "while i < 2:"])
@pytest.mark.parametrize("initialized", [False, True])
def test_loop_tensor_alias_preserves_unroll_bound(assignment, loop, initialized):
    assignment = assignment.format(shape="[16, 16]")
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor]):
            with pl.at(level=pl.Level.CORE_GROUP):
                {"x = a" if initialized else "pass"}
                y = a
                n, _m = a.shape
                i = 0
                {loop}
                    {assignment}
                    if x.shape[0] == 16:
                        pass
                    else:
                        n = 1
                    i = i + 1
                for j in pl.unroll(n):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry", textwrap.dedent(source), param_names=["a", "out"], tensor_meta={"a": meta, "out": meta}
    )
    specialized = specialize("Before", [ctx])
    assert "pl.unroll(16)" in specialized
    assert (
        compile_program(pl.parse_program(specialized), backend_type=BackendType.Ascend910).program is not None
    )


@pytest.mark.parametrize(
    "bindings",
    [
        "[x, y] = [a, b]\n[x, y] = [y, x]",
        "(x, y), z = (a, b), a\n(x, y), z = (y, z), x",
        "[x, [y, z]] = [a, [b, a]]\n[x, [y, z]] = [y, [z, x]]",
        "x, (x, y) = a, (b, a)",
    ],
)
def test_sequence_target_normalization_compiles_and_keeps_rhs_order(bindings):
    source = textwrap.dedent("""
        def entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
            BINDINGS
            with pl.at(level=pl.Level.CORE_GROUP):
                pl.store(pl.load(x, [0, 0], [16, 16]), [0, 0], out)
            return out
    """).replace("    BINDINGS", textwrap.indent(bindings, "    "))
    fp32, bf16 = TensorMeta((16, 16), DataType.FP32), TensorMeta((16, 16), DataType.BF16)
    ctx = _make_ctx(
        "entry", source, param_names=["a", "b", "out"], tensor_meta={"a": fp32, "b": bf16, "out": bf16}
    )
    program = pl.parse_program(specialize("Before", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None
    a, b = object(), object()
    executable = "def f(a, b):\n" + textwrap.indent(bindings, "    ") + "\n    return x\n"
    assert _run_branch_source(executable, a, b) is b


@pytest.mark.parametrize("loop", ["for i in pl.range(2):", "while i < 2:"])
@pytest.mark.parametrize("ending", ["break", "continue"])
@pytest.mark.parametrize("guarded", [False, True])
def test_unreachable_loop_write_preserves_unroll_bound(loop, ending, guarded):
    ending = f"if a.shape[0] == 16:\n    {ending}" if guarded else ending
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor]):
            with pl.at(level=pl.Level.CORE_GROUP):
                n, _m = a.shape
                i = 0
                {loop}
                    i = i + 1
                    ENDING
                    n = 1
                for j in pl.unroll(n):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    source = textwrap.dedent(source).replace("            ENDING", textwrap.indent(ending, "            "))
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry", textwrap.dedent(source), param_names=["a", "out"], tensor_meta={"a": meta, "out": meta}
    )
    program = pl.parse_program(specialize("Before", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("loop", ["for i in pl.range(2):", "while i < 2:"])
@pytest.mark.parametrize("tensor", ["a", "x"])
@pytest.mark.parametrize(
    "assignment",
    [
        "n = {tensor}.shape[0]",
        "n, _m = {tensor}.shape",
        "[n, _m] = {tensor}.shape",
        "n = other = {tensor}.shape[0]",
        "n: pl.INT64 = {tensor}.shape[0]",
        "n: pl.Scalar[pl.INDEX] = {tensor}.shape[0]",
        "n: pl.Scalar[pl.INT64] = {tensor}.shape[0]",
    ],
)
def test_loop_shape_copy_preserves_unroll_bound(loop, tensor, assignment):
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor]):
            with pl.at(level=pl.Level.CORE_GROUP):
                n, _m = a.shape
                i = 0
                {loop}
                    x = a
                    {assignment.replace("{tensor}", tensor)}
                    i = i + 1
                for j in pl.unroll(n):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry", textwrap.dedent(source), param_names=["a", "out"], tensor_meta={"a": meta, "out": meta}
    )
    program = pl.parse_program(specialize("Before", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("loop", ["for i in pl.range(2):", "while i < 2:"])
@pytest.mark.parametrize("guarded", [False, True])
def test_dominating_alias_keeps_facts_before_later_rebind(loop, guarded):
    shape_read = "if x.shape[0] != 16:\n    n = 1" if guarded else "n = x.shape[0]"
    source = f"""
        def entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
            with pl.at(level=pl.Level.CORE_GROUP):
                n, _m = a.shape
                i = 0
                {loop}
                    x = a
                    SHAPE_READ
                    x = b
                    i = i + 1
                for j in pl.unroll(n):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    source = textwrap.dedent(source).replace(
        "            SHAPE_READ", textwrap.indent(shape_read, "            ")
    )
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        source,
        param_names=["a", "b", "out"],
        tensor_meta={"a": meta, "b": TensorMeta((32, 16), DataType.FP32), "out": meta},
    )
    program = pl.parse_program(specialize("Before", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("loop", ["for i in pl.range(2):", "while i < 1:"])
@pytest.mark.parametrize("shape_read", ["n, _m = x.shape", "n = x.shape[0]"])
def test_loop_exit_join_retains_shared_tensor_metadata(loop, shape_read):
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL]):
            with pl.at(level=pl.Level.CORE_GROUP):
                i = 0
                {loop}
                    i = i + 1
                    if flag:
                        x, _y = a, a
                        x, _y = a, a
                        break
                    else:
                        x, _y = a, a
                {shape_read}
                for j in pl.unroll(n):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "out", "flag"],
        tensor_meta={"a": meta, "out": meta},
        scalar_dtypes={"flag": DataType.BOOL},
    )
    program = pl.parse_program(specialize("Before", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("loop", ["for i in pl.range(2):", "while i < 2:"])
def test_returning_loop_arm_does_not_change_surviving_unroll_bound(loop):
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL]):
            with pl.at(level=pl.Level.CORE_GROUP):
                n = a.shape[0]
                i = 0
                {loop}
                    if flag:
                        n = 1
                        return out
                    i = i + 1
                for j in pl.unroll(n):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "out", "flag"],
        tensor_meta={"a": meta, "out": meta},
        scalar_dtypes={"flag": DataType.BOOL},
    )
    program = pl.parse_program(specialize("Before", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("loop", ["for i in pl.range(trips):", "while i < trips:"])
@pytest.mark.parametrize("ending", ["break", "continue", "return out"])
def test_compound_loop_exit_skips_unreachable_shape_write(loop, ending):
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL], trips: pl.Scalar[pl.INDEX]):
            with pl.at(level=pl.Level.CORE_GROUP):
                n = a.shape[0]
                i = 0
                {loop}
                    i = i + 1
                    if flag:
                        {ending}
                    else:
                        {ending}
                    n = 1
                for j in pl.unroll(n):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "out", "flag", "trips"],
        tensor_meta={"a": meta, "out": meta},
        scalar_dtypes={"flag": DataType.BOOL, "trips": DataType.INDEX},
    )
    specialized = specialize("CompoundExit", [ctx])
    assert "pl.unroll(16)" in specialized
    program = pl.parse_program(specialized)
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("loop", ["for i in pl.range(trips):", "while i < trips:"])
@pytest.mark.parametrize(
    "assignment,shape_read", [("n = 1", ""), ("a = pl.reshape(b, [16, 16])", "n = a.shape[0]")]
)
def test_return_only_loop_preserves_zero_trip_shape_facts(loop, assignment, shape_read):
    source = f"""
        def entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor], trips: pl.Scalar[pl.INDEX]):
            with pl.at(level=pl.Level.CORE_GROUP):
                n = a.shape[0]
                i = 0
                {loop}
                    {assignment}
                    return out
                {shape_read}
                for j in pl.unroll(n):
                    pl.store(pl.load(b, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "b", "out", "trips"],
        tensor_meta={"a": meta, "b": meta, "out": meta},
        scalar_dtypes={"trips": DataType.INDEX},
    )
    specialized = specialize("ReturnOnly", [ctx])
    assert "pl.unroll(16)" in specialized
    program = pl.parse_program(specialized)
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("condition", ["flag", "True", "False"])
@pytest.mark.parametrize(
    "target,left,right",
    [("[x, y]", "3.0, 4.0", "7.0, 8.0"), ("[x, [y]]", "3.0, (4.0,)", "7.0, (8.0,)")],
)
def test_sequence_yield_publishes_leaf_outputs(condition, target, left, right):
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL]):
            with pl.at(level=pl.Level.CORE_GROUP):
                if {condition}:
                    {target} = pl.yield_({left})
                else:
                    {target} = pl.yield_({right})
                tile = pl.load(a, [0, 0], [16, 16])
                pl.store(pl.add(pl.add(tile, x), y), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "out", "flag"],
        tensor_meta={"a": meta, "out": meta},
        scalar_dtypes={"flag": DataType.BOOL},
    )
    program = pl.parse_program(specialize("YieldLeaves", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("condition,live_arm", [("True", True), ("False", False), ("flag or True", True)])
def test_return_only_loop_ignores_inactive_capture_arm(condition, live_arm):
    live = "n = 1\nreturn out"
    dead = (
        "with pl.at(level=pl.Level.CORE_GROUP) as done:\n"
        "    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)"
    )
    then, other = (live, dead) if live_arm else (dead, live)
    source = (
        textwrap.dedent(f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor], trips: pl.Scalar[pl.INDEX], flag: pl.Scalar[pl.BOOL]):
            n = a.shape[0]
            for i in pl.range(trips):
                if {condition}:
                    THEN
                else:
                    OTHER
            for j in pl.unroll(n):
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """)
        .replace("            THEN", textwrap.indent(then, "            "))
        .replace("            OTHER", textwrap.indent(other, "            "))
    )
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        source,
        param_names=["a", "out", "trips", "flag"],
        tensor_meta={"a": meta, "out": meta},
        scalar_dtypes={"trips": DataType.INDEX, "flag": DataType.BOOL},
    )
    specialized = specialize("ReturnCapture", [ctx])
    assert "pl.unroll(16)" in specialized
    program = pl.parse_program(specialized)
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("loop", ["for i in pl.range(2):", "while i < 2:"])
@pytest.mark.parametrize("target,value", [("x", "SOURCE"), ("x, _y", "SOURCE, SOURCE")])
def test_loop_pure_overwrite_discards_unused_tensor_join(loop, target, value):
    source = f"""
        def entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL]):
            with pl.at(level=pl.Level.CORE_GROUP):
                i = 0
                {loop}
                    if flag:
                        {target} = {value.replace("SOURCE", "a")}
                        {target} = {value.replace("SOURCE", "b")}
                    else:
                        {target} = {value.replace("SOURCE", "a")}
                    {target} = {value.replace("SOURCE", "a")}
                    pl.store(pl.load(x, [0, 0], [16, 16]), [0, 0], out)
                    i = i + 1
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "b", "out", "flag"],
        tensor_meta={"a": meta, "b": TensorMeta((16, 16), DataType.BF16), "out": meta},
        scalar_dtypes={"flag": DataType.BOOL},
    )
    program = pl.parse_program(specialize("LoopOverwrite", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("scope", ["scope(mode=pl.ScopeMode.MANUAL)", "manual_scope()"])
@pytest.mark.parametrize("loop", ["for j in pl.range(trips):", "while i < trips:"])
def test_jit_transparent_scope_sibling_loop_carry_compiles(scope, loop):
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor], trips: pl.Scalar[pl.INDEX]):
            with pl.at(level=pl.Level.CORE_GROUP):
                for first, (x, y) in pl.range(1, init_values=(0.0, 0.0)):
                    with pl.{scope}:
                        x, y = 1.0, 0.0
                    x, y = pl.yield_(x, y)
                i = 0
                {loop}
                    with pl.{scope}:
                        x, y = x + 1.0, y
                    i = i + 1
                pl.store(pl.add(pl.load(a, [0, 0], [16, 16]), x), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "out", "trips"],
        tensor_meta={"a": meta, "out": meta},
        scalar_dtypes={"trips": DataType.INDEX},
        auto_scope=False,
    )
    program = pl.parse_program(specialize("ScopedCarry", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("loop", ["for j in pl.range(trips):", "while i < trips:"])
@pytest.mark.parametrize("inner_loop", ["for k in pl.range(inner_trips):", "while k < inner_trips:"])
def test_jit_sibling_loop_carry_after_nested_loop_compiles(loop, inner_loop):
    source = f"""
        def entry(
            a: pl.Tensor, out: pl.Out[pl.Tensor],
            trips: pl.Scalar[pl.INDEX], inner_trips: pl.Scalar[pl.INDEX],
        ):
            with pl.at(level=pl.Level.CORE_GROUP):
                for first, (x, y) in pl.range(1, init_values=(0.0, 0.0)):
                    x, y = 0.0, 0.0
                    x, y = 1.0, 0.0
                    x, y = pl.yield_(x, y)
                i = 0
                {loop}
                    k = 0
                    {inner_loop}
                        x, y = 9.0, 0.0
                        k = k + 1
                    x, y = x + 1.0, y
                    i = i + 1
                pl.store(pl.add(pl.load(a, [0, 0], [16, 16]), x), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "out", "trips", "inner_trips"],
        tensor_meta={"a": meta, "out": meta},
        scalar_dtypes={"trips": DataType.INDEX, "inner_trips": DataType.INDEX},
    )
    program = pl.parse_program(specialize("NestedCarry", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("scope", ["scope(mode=pl.ScopeMode.MANUAL)", "manual_scope()"])
@pytest.mark.parametrize("loop", ["for i in pl.range(trips):", "while i < trips:"])
@pytest.mark.parametrize("region", ["if flag:", "for k in pl.range(inner_trips):", "while k < inner_trips:"])
def test_jit_scoped_sibling_carry_through_nested_regions_compiles(scope, loop, region):
    source = f"""
        def entry(
            a: pl.Tensor, out: pl.Out[pl.Tensor], trips: pl.Scalar[pl.INDEX],
            inner_trips: pl.Scalar[pl.INDEX], flag: pl.Scalar[pl.BOOL],
        ):
            with pl.at(level=pl.Level.CORE_GROUP):
                for first, (x, y) in pl.range(1, init_values=(0.0, 0.0)):
                    with pl.{scope}:
                        x, y = 0.0, 0.0
                        x, y = 1.0, 0.0
                    x, y = pl.yield_(x, y)
                i = 0
                {loop}
                    k = 0
                    {region}
                        x, y = x + 1.0, y
                        k = k + 1
                    i = i + 1
                pl.store(pl.add(pl.load(a, [0, 0], [16, 16]), x), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "out", "trips", "inner_trips", "flag"],
        tensor_meta={"a": meta, "out": meta},
        scalar_dtypes={"trips": DataType.INDEX, "inner_trips": DataType.INDEX, "flag": DataType.BOOL},
        auto_scope=False,
    )
    program = pl.parse_program(specialize("NestedRegionCarry", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("loop", ["for i in pl.range(trips):", "while i < trips:"])
@pytest.mark.parametrize("kind", ["constant_dead", "returning_arm", "after_compound_return"])
def test_scoped_sibling_dead_store_keeps_invariant_shape(loop, kind):
    dead = {
        "constant_dead": "if False:\n    n = 1",
        "returning_arm": "if flag:\n    n = 1\n    return out",
        "after_compound_return": (
            "if flag:\n    return out\nelse:\n    return out\nwith pl.manual_scope():\n    n = 1"
        ),
    }[kind]
    source = textwrap.dedent(f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor], trips: pl.Scalar[pl.INDEX], flag: pl.Scalar[pl.BOOL]):
            with pl.at(level=pl.Level.CORE_GROUP):
                for first in pl.range(1):
                    with pl.manual_scope():
                        n = a.shape[0]
                i = 0
                {loop}
                    DEAD
                    i = i + 1
                for row in pl.unroll(n):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """).replace("            DEAD", textwrap.indent(dead, "            "))
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        source,
        param_names=["a", "out", "trips", "flag"],
        tensor_meta={"a": meta, "out": meta},
        scalar_dtypes={"trips": DataType.INDEX, "flag": DataType.BOOL},
        auto_scope=False,
    )
    program = pl.parse_program(specialize("DeadScopedStore", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("loop", ["for i in pl.range(trips):", "while i < trips:"])
def test_jit_scoped_sibling_pure_overwrite_preserves_zero_trip(loop):
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor], trips: pl.Scalar[pl.INDEX], flag: pl.Scalar[pl.BOOL]):
            with pl.at(level=pl.Level.CORE_GROUP):
                for first, (x, y) in pl.range(1, init_values=(0.0, 0.0)):
                    with pl.manual_scope():
                        x, y = 0.0, 0.0
                        x, y = 1.0, 0.0
                    x, y = pl.yield_(x, y)
                i = 0
                {loop}
                    if flag:
                        x, y = 9.0, 0.0
                    else:
                        x, y = 10.0, 0.0
                    i = i + 1
                pl.store(pl.add(pl.load(a, [0, 0], [16, 16]), x), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "out", "trips", "flag"],
        tensor_meta={"a": meta, "out": meta},
        scalar_dtypes={"trips": DataType.INDEX, "flag": DataType.BOOL},
        auto_scope=False,
    )
    program = pl.parse_program(specialize("OverwriteCarry", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("loop", ["for i in pl.range(trips):", "while i < trips:"])
def test_jit_scoped_sibling_dead_predecessor_keeps_tensor_types_separate(loop):
    source = f"""
        def entry(
            a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor],
            trips: pl.Scalar[pl.INDEX], flag: pl.Scalar[pl.BOOL],
        ):
            with pl.at(level=pl.Level.CORE_GROUP):
                for first in pl.range(1):
                    with pl.manual_scope():
                        x = a
                        x = b
                i = 0
                {loop}
                    if flag:
                        x = a
                    else:
                        x = a
                    pl.store(pl.load(x, [0, 0], [16, 16]), [0, 0], out)
                    i = i + 1
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "b", "out", "trips", "flag"],
        tensor_meta={"a": meta, "b": TensorMeta((16, 16), DataType.BF16), "out": meta},
        scalar_dtypes={"trips": DataType.INDEX, "flag": DataType.BOOL},
        auto_scope=False,
    )
    program = pl.parse_program(specialize("DeadPredecessor", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("loop", ["for i in pl.range(trips):", "while i < trips:"])
@pytest.mark.parametrize("repeat", [False, True])
def test_jit_sibling_nested_fresh_locals_compile_without_outer_carries(loop, repeat):
    update = "row = row + 1" if repeat else "pass"
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor], trips: pl.Scalar[pl.INDEX]):
            with pl.at(level=pl.Level.CORE_GROUP):
                for first in pl.range(2):
                    for sb in pl.range(2):
                        row = sb * 8
                        {update}
                        pl.store(pl.load(a, [row, 0], [1, 16]), [row, 0], out)
                i = 0
                {loop}
                    for sb in pl.range(2):
                        row = sb * 8 + 16
                        {update}
                        pl.store(pl.load(a, [row, 0], [1, 16]), [row, 0], out)
                    i = i + 1
            return out
    """
    meta = TensorMeta((32, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "out", "trips"],
        tensor_meta={"a": meta, "out": meta},
        scalar_dtypes={"trips": DataType.INDEX},
    )
    program = pl.parse_program(specialize("FreshNestedLocals", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("bound", [0, 2])
@pytest.mark.parametrize("initializer", ["0.0", "x"])
@pytest.mark.parametrize("output", ["x", "result"])
def test_explicit_range_carry_header_shadows_outer_unpack_alias(bound, initializer, output):
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor]):
            with pl.at(level=pl.Level.CORE_GROUP):
                x, y = 0.0, 0.0
                x, y = 10.0, 0.0
                for i, (x,) in pl.range({bound}, init_values=({initializer},)):
                    {output} = pl.yield_(x + 1.0)
                tile = pl.add(pl.load(a, [0, 0], [16, 16]), {output})
                pl.store(tile, [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "out"],
        tensor_meta={"a": meta, "out": meta},
    )
    specialized = specialize("ExplicitRangeCarry", [ctx])
    program = pl.parse_program(specialized)
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None
    loop = next(node for node in ast.walk(ast.parse(specialized)) if isinstance(node, ast.For))
    assignment = loop.body[0]
    assert isinstance(assignment, ast.Assign) and isinstance(assignment.value, ast.Call)
    increment = assignment.value.args[0]
    assert isinstance(increment, ast.BinOp) and isinstance(increment.left, ast.Name)
    assert increment.left.id == "x"
    if initializer == "x":
        assert isinstance(loop.iter, ast.Call)
        initial = next(keyword.value for keyword in loop.iter.keywords if keyword.arg == "init_values")
        assert isinstance(initial, ast.Tuple) and isinstance(initial.elts[0], ast.Name)
        assert initial.elts[0].id != "x"


def test_explicit_range_tensor_header_uses_initializer_metadata():
    source = """
        def entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
            with pl.at(level=pl.Level.CORE_GROUP):
                x, y = a, a
                x, y = b, b
                for i, (x,) in pl.range(2, init_values=(a,)):
                    for row in pl.unroll(x.shape[0]):
                        pl.store(pl.load(x, [0, 0], [16, 16]), [0, 0], out)
                    x = pl.yield_(x)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "b", "out"],
        tensor_meta={"a": meta, "b": TensorMeta((32, 16), DataType.FP32), "out": meta},
    )
    specialized = specialize("TensorRangeCarry", [ctx])
    program = pl.parse_program(specialized)
    assert "pl.unroll(16)" in python_print(program)
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("loop", ["for i in pl.range(2):", "while i < 2:"])
def test_metadata_dead_read_preserves_fresh_tensor_rebinding(loop):
    source = f"""
        def entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
            with pl.at(level=pl.Level.CORE_GROUP):
                i = 0
                {loop}
                    if a.shape[0] != 16:
                        pl.load(x, [0, 0], [16, 16])
                    x = a
                    x = b
                    pl.store(pl.load(x, [0, 0], [16, 16]), [0, 0], out)
                    i = i + 1
            return out
    """
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "b", "out"],
        tensor_meta={
            "a": TensorMeta((16, 16), DataType.FP32),
            "b": TensorMeta((16, 16), DataType.BF16),
            "out": TensorMeta((16, 16), DataType.BF16),
        },
    )
    program = pl.parse_program(specialize("MetadataDeadRead", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("loop", ["for i in pl.range(trips):", "while i < trips:"])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("replacement", ["a", "b"])
@pytest.mark.parametrize("unpack", [False, True])
def test_loop_definite_overwrite_discards_incompatible_incoming_join(loop, nested, replacement, unpack):
    write = f"x = {replacement}\npl.store(pl.load(x, [0, 0], [16, 16]), [0, 0], out)"
    if nested:
        write = "for inner in pl.range(2):\n" + textwrap.indent(write, "    ")
    then = "x, y = a, a\nx, y = b, b" if unpack else "x = a\nx = b"
    other = "x, y = a, a" if unpack else "x = a"
    source = textwrap.dedent(f"""
        def entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL],
                  trips: pl.Scalar[pl.INDEX]):
            with pl.at(level=pl.Level.CORE_GROUP):
                if flag:
                    THEN
                else:
                    OTHER
                i = 0
                {loop}
                    WRITE
                    i = i + 1
            return out
    """).replace("            WRITE", textwrap.indent(write, "            "))
    source = source.replace("            THEN", textwrap.indent(then, "            "))
    source = source.replace("            OTHER", textwrap.indent(other, "            "))
    meta = TensorMeta((16, 16), DataType.FP32)
    b_meta = TensorMeta((16, 16), DataType.BF16)
    ctx = _make_ctx(
        "entry",
        source,
        param_names=["a", "b", "out", "flag", "trips"],
        tensor_meta={"a": meta, "b": b_meta, "out": meta if replacement == "a" else b_meta},
        scalar_dtypes={"flag": DataType.BOOL, "trips": DataType.INDEX},
    )
    program = pl.parse_program(specialize("LoopOverwrite", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("loop", ["for i in pl.range(2):", "while i < 2:"])
@pytest.mark.parametrize("guard", ["a.shape[0] != 16", "alias.shape[0] != 16", "rows != 16"])
@pytest.mark.parametrize("incoming_join", [False, True])
def test_metadata_dead_read_does_not_carry_overwritten_conditional_join(loop, guard, incoming_join):
    conditional = "if flag:\n    x = a\n    x = b\nelse:\n    x = a"
    source = textwrap.dedent(f"""
        def entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL]):
            with pl.at(level=pl.Level.CORE_GROUP):
                alias = a
                rows = a.shape[0]
                INCOMING
                i = 0
                {loop}
                    if {guard}:
                        pl.load(x, [0, 0], [16, 16])
                    CONDITIONAL
                    x = a
                    pl.store(pl.load(x, [0, 0], [16, 16]), [0, 0], out)
                    i = i + 1
            return out
    """)
    source = source.replace(
        "        INCOMING", textwrap.indent(conditional if incoming_join else "pass", "        ")
    )
    source = source.replace("            CONDITIONAL", textwrap.indent(conditional, "            "))
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        source,
        param_names=["a", "b", "out", "flag"],
        tensor_meta={"a": meta, "b": TensorMeta((16, 16), DataType.BF16), "out": meta},
        scalar_dtypes={"flag": DataType.BOOL},
    )
    program = pl.parse_program(specialize("ConditionalMetadataDeadRead", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("loop", ["for i in pl.range(3):", "while i < 3:"])
@pytest.mark.parametrize("manual", [False, True])
@pytest.mark.parametrize("guard_tensor", ["a", "alias"])
def test_known_shape_guard_sibling_carry_compiles(loop, manual, guard_tensor):
    initial = "y, z = 0.0, 0.0\ny, z = 1.0, 0.0"
    if manual:
        initial = "with pl.manual_scope():\n" + textwrap.indent(initial, "    ")
    source = textwrap.dedent(f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor]):
            alias = a
            alias = a
            with pl.at(level=pl.Level.CORE_GROUP):
                for setup in pl.unroll(1):
                    INITIAL
                i = 0
                {loop}
                    if {guard_tensor}.shape[0] == 16:
                        y, z = y + 1.0, 0.0
                    i = i + 1
                pl.store(pl.add(pl.load(a, [0, 0], [16, 16]), y), [0, 0], out)
            return out
    """).replace("            INITIAL", textwrap.indent(initial, "            "))
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx("entry", source, param_names=["a", "out"], tensor_meta={"a": meta, "out": meta})
    program = pl.parse_program(specialize("KnownShapeGuardCarry", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("loop", ["for i in pl.range(trips):", "while i < trips:"])
def test_break_tensor_write_preserves_continuing_shape_guard(loop):
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL], trips: pl.Scalar[pl.INDEX]):
            with pl.at(level=pl.Level.CORE_GROUP):
                n = a.shape[0]
                x = a
                i = 0
                {loop}
                    i = i + 1
                    if flag:
                        x = pl.tensor.reshape(a, [16, 16])
                        break
                    if x.shape[0] != 16:
                        n = 1
                for j in pl.unroll(n):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "out", "flag", "trips"],
        tensor_meta={"a": meta, "out": meta},
        scalar_dtypes={"flag": DataType.BOOL, "trips": DataType.INDEX},
    )
    specialized = specialize("BreakShapeGuard", [ctx])
    assert "pl.unroll(16)" in specialized
    assert (
        compile_program(pl.parse_program(specialized), backend_type=BackendType.Ascend910).program is not None
    )


@pytest.mark.parametrize(
    "expression,dtype_name",
    [
        ("flag * 2 + 1 > 0", "INDEX"),
        ("(~flag & 3) > 0", "INDEX"),
        ("flag * 2.0 > 0.0", "FP32"),
    ],
)
def test_valid_scalar_operator_prefix_still_folds(expression, dtype_name):
    dtype = getattr(DataType, dtype_name)
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.{dtype_name}]):
            with pl.at(level=pl.Level.CORE_GROUP):
                n = a.shape[0]
                if ({expression}) and False:
                    n = 1
                for j in pl.unroll(n):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "out", "flag"],
        tensor_meta={"a": meta, "out": meta},
        scalar_dtypes={"flag": dtype},
    )
    specialized = specialize("ValidScalarPrefix", [ctx])
    assert "pl.unroll(16)" in specialized
    assert (
        compile_program(pl.parse_program(specialized), backend_type=BackendType.Ascend910).program is not None
    )


@pytest.mark.parametrize("setup", ["alias = a\nalias = b", "a, b = b, a"])
@pytest.mark.parametrize("pattern", ["n, m", "[n, m]"])
@pytest.mark.parametrize("rows", [16, 32])
def test_renamed_tensor_shape_unpack_keeps_static_unroll(setup, pattern, rows):
    tensor = "alias" if setup.startswith("alias") else "a"
    source = textwrap.dedent(f"""
        def entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
            SETUP
            {pattern} = {tensor}.shape
            for i in pl.unroll(n):
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.load({tensor}, [0, 0], [16, 16]), [0, 0], out)
            return out
    """).replace("    SETUP", textwrap.indent(setup, "    "))
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        source,
        param_names=["a", "b", "out"],
        tensor_meta={"a": meta, "b": TensorMeta((rows, 16), DataType.FP32), "out": meta},
    )
    specialized = specialize("RenamedShapeUnpack", [ctx])
    assert f"pl.unroll({rows})" in specialized
    assert (
        compile_program(pl.parse_program(specialized), backend_type=BackendType.Ascend910).program is not None
    )


@pytest.mark.parametrize("loop", ["for i in pl.range(trips):", "while i < trips:"])
@pytest.mark.parametrize("unpack", [False, True])
def test_pending_tensor_merge_retains_loop_guard_metadata(loop, unpack):
    binding = "x, _unused = a, a" if unpack else "x = a"
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL], trips: pl.Scalar[pl.INDEX]):
            with pl.at(level=pl.Level.CORE_GROUP):
                n = a.shape[0]
                if flag:
                    {binding}
                    {binding}
                else:
                    {binding}
                i = 0
                {loop}
                    i = i + 1
                    if x.shape[0] == 16:
                        pass
                    else:
                        n = 1
                for j in pl.unroll(n):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "out", "flag", "trips"],
        tensor_meta={"a": meta, "out": meta},
        scalar_dtypes={"flag": DataType.BOOL, "trips": DataType.INDEX},
    )
    specialized = specialize("PendingMergeMetadata", [ctx])
    assert "pl.unroll(16)" in specialized
    assert (
        compile_program(pl.parse_program(specialized), backend_type=BackendType.Ascend910).program is not None
    )


@pytest.mark.parametrize("loop", ["for i in pl.range(2):", "while i < 2:"])
@pytest.mark.parametrize(
    "condition,later", [("flag and False", "flag = not flag"), ("trips > 0 and False", "trips = trips + 1")]
)
def test_later_scalar_store_preserves_earlier_guard_type(loop, condition, later):
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL], trips: pl.Scalar[pl.INDEX]):
            with pl.at(level=pl.Level.CORE_GROUP):
                n = a.shape[0]
                i = 0
                {loop}
                    if {condition}:
                        n = 1
                    i = i + 1
                for j in pl.unroll(n):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
                {later}
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "out", "flag", "trips"],
        tensor_meta={"a": meta, "out": meta},
        scalar_dtypes={"flag": DataType.BOOL, "trips": DataType.INDEX},
    )
    specialized = specialize("LaterScalarStore", [ctx])
    assert "pl.unroll(16)" in specialized
    assert (
        compile_program(pl.parse_program(specialized), backend_type=BackendType.Ascend910).program is not None
    )


@pytest.mark.parametrize("shape_read", ["n = x.shape[0]", "n, m = x.shape"])
def test_branch_restore_clears_stale_tensor_metadata_marker(shape_read):
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL]):
            with pl.at(level=pl.Level.CORE_GROUP):
                x = a
                if flag:
                    x = pl.tensor.reshape(a, [16, 16])
                if flag:
                    x = a
                else:
                    x = a
                {shape_read}
                for j in pl.unroll(n):
                    pl.store(pl.load(x, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "out", "flag"],
        tensor_meta={"a": meta, "out": meta},
        scalar_dtypes={"flag": DataType.BOOL},
    )
    specialized = specialize("RestoredTensorMetadata", [ctx])
    assert "pl.unroll(16)" in specialized
    assert (
        compile_program(pl.parse_program(specialized), backend_type=BackendType.Ascend910).program is not None
    )


@pytest.mark.parametrize("loop", ["for i in pl.range(0):", "while False:"])
@pytest.mark.parametrize("unpack", [False, True])
def test_inactive_body_read_does_not_publish_incompatible_merge(loop, unpack):
    first = "x, y = a, a" if unpack else "x = a"
    second = "x, y = b, b" if unpack else "x = b"
    source = f"""
        def entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL]):
            with pl.at(level=pl.Level.CORE_GROUP):
                if flag:
                    {first}
                    {second}
                else:
                    {first}
                {loop}
                    unused = pl.load(x, [0, 0], [16, 16])
                pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "b", "out", "flag"],
        tensor_meta={"a": meta, "b": TensorMeta((16, 16), DataType.BF16), "out": meta},
        scalar_dtypes={"flag": DataType.BOOL},
    )
    program = pl.parse_program(specialize("InactiveMergeRead", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("bound", ["0", "stop=0"])
def test_empty_hardware_loop_preserves_static_shape_bound(ascend_backend, bound):
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor]):
            with pl.at(level=pl.Level.CORE_GROUP):
                n = a.shape[0]
                with pl.reg_scope():
                    for i in pl.hardware_loop({bound}):
                        n = 1
                for j in pl.unroll(n):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry", textwrap.dedent(source), param_names=["a", "out"], tensor_meta={"a": meta, "out": meta}
    )
    specialized = specialize("EmptyHardwareLoop", [ctx])
    assert "pl.unroll(16)" in specialized
    assert compile_program(pl.parse_program(specialized), backend_type=ascend_backend).program is not None


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("bound", ["0", "stop=0"])
@pytest.mark.parametrize("output", ["c", "result"])
def test_empty_hardware_loop_retains_specialized_initializer(ascend_backend, bound, output):
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor]):
            with pl.at(level=pl.Level.CORE_GROUP):
                n = a.shape[0]
                with pl.reg_scope():
                    for i, (c,) in pl.hardware_loop({bound}, init_values=(n,)):
                        {output} = pl.yield_(c + 1)
                for j in pl.unroll({output}):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry", textwrap.dedent(source), param_names=["a", "out"], tensor_meta={"a": meta, "out": meta}
    )
    specialized = specialize("EmptyHardwareInitializer", [ctx])
    assert "pl.unroll(16)" in specialized
    assert compile_program(pl.parse_program(specialized), backend_type=ascend_backend).program is not None


def test_device_scope_sibling_loop_tensor_bindings_compile():
    source = """
        def entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor], trips: pl.Scalar[pl.INDEX]):
            for setup in pl.unroll(1):
                with pl.at(level=pl.Level.CORE_GROUP):
                    x, y = a, b
                    x, y = b, a
            for i in pl.range(trips):
                with pl.at(level=pl.Level.CORE_GROUP):
                    x, y = y, y
            with pl.at(level=pl.Level.CORE_GROUP):
                pl.store(pl.load(x, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "b", "out", "trips"],
        tensor_meta={"a": meta, "b": meta, "out": meta},
        scalar_dtypes={"trips": DataType.INDEX},
    )
    program = pl.parse_program(specialize("DeviceScopeCarry", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("axis", [0, 1, -2, -1])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("unpack", [False, True])
@pytest.mark.parametrize("read", ["direct", "assign", "chain", "annotated", "tuple", "list"])
def test_pending_tensor_merge_preserves_each_common_dimension(axis, nested, unpack, read):
    first = "x, unused = b, b" if unpack else "x = b"
    second = "x, unused = a, a" if unpack else "x = a"
    setup = f"if flag:\n    {first}\n    {second}\nelse:\n    {first}"
    if nested:
        setup = "if flag:\n" + textwrap.indent(setup, "    ") + f"\nelse:\n    {first}"
    dimension = f"x.shape[{axis}]"
    targets = "n, m" if axis in {0, -2} else "m, n"
    assignments = {
        "direct": "pass",
        "assign": f"n = {dimension}",
        "chain": f"n = other = {dimension}",
        "annotated": f"n: pl.Scalar[pl.INDEX] = {dimension}",
        "tuple": f"{targets} = x.shape",
        "list": f"[{targets}] = x.shape",
    }
    if read in {"chain", "annotated"}:
        # These forms preserve an already-folded bound; fresh annotated/chain
        # scalar stores retain their normal runtime binding semantics.
        setup = f"n = a.shape[{axis}]\n" + setup
    setup += "\n" + assignments[read]
    bound = dimension if read == "direct" else "n"
    source = (
        textwrap.dedent("""
        def entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL]):
            with pl.at(level=pl.Level.CORE_GROUP):
                SETUP
                for j in pl.unroll(BOUND):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """)
        .replace("        SETUP", textwrap.indent(setup, "        "))
        .replace("BOUND", bound)
    )
    shape_a, shape_b = ((16, 32), (16, 64)) if axis in {0, -2} else ((32, 16), (64, 16))
    ctx = _make_ctx(
        "entry",
        source,
        param_names=["a", "b", "out", "flag"],
        tensor_meta={
            "a": TensorMeta(shape_a, DataType.FP32),
            "b": TensorMeta(shape_b, DataType.FP32),
            "out": TensorMeta(shape_a, DataType.FP32),
        },
        scalar_dtypes={"flag": DataType.BOOL},
    )
    specialized = specialize("CommonBranchDimension", [ctx])
    assert "pl.unroll(16)" in specialized
    assert (
        compile_program(pl.parse_program(specialized), backend_type=BackendType.Ascend910).program is not None
    )


@pytest.mark.parametrize("loop", ["for i in pl.range(2):", "while i < 2:"])
@pytest.mark.parametrize("body", ["n = x.shape[0]", "n, m = x.shape", "if x.shape[0] != 16:\n    n = 1"])
def test_pending_common_dimension_survives_loop_analysis(loop, body):
    source = textwrap.dedent(f"""
        def entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL]):
            with pl.at(level=pl.Level.CORE_GROUP):
                n = a.shape[0]
                if flag:
                    x = b
                    x = a
                else:
                    x = b
                i = 0
                {loop}
                    BODY
                    i = i + 1
                for j in pl.unroll(n):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """).replace("            BODY", textwrap.indent(body, "            "))
    ctx = _make_ctx(
        "entry",
        source,
        param_names=["a", "b", "out", "flag"],
        tensor_meta={
            "a": TensorMeta((16, 32), DataType.FP32),
            "b": TensorMeta((16, 64), DataType.FP32),
            "out": TensorMeta((16, 32), DataType.FP32),
        },
        scalar_dtypes={"flag": DataType.BOOL},
    )
    specialized = specialize("CommonShapeLoop", [ctx])
    assert "pl.unroll(16)" in specialized
    assert (
        compile_program(pl.parse_program(specialized), backend_type=BackendType.Ascend910).program is not None
    )


def test_pending_shape_unpack_runtime_dimension_compiles():
    source = """
        def entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL]):
            with pl.at(level=pl.Level.CORE_GROUP):
                if flag:
                    x = b
                    x = a
                else:
                    x = b
                n, m = x.shape
                for j in pl.range(m):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "b", "out", "flag"],
        tensor_meta={
            "a": TensorMeta((16, 32), DataType.FP32),
            "b": TensorMeta((16, 64), DataType.FP32),
            "out": TensorMeta((16, 32), DataType.FP32),
        },
        scalar_dtypes={"flag": DataType.BOOL},
    )
    program = pl.parse_program(specialize("ProjectedShapeDimension", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


def test_projected_shape_outer_target_update_compiles():
    source = """
        def entry(
            a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor],
            flag: pl.Scalar[pl.BOOL], m: pl.Scalar[pl.INDEX],
        ):
            with pl.at(level=pl.Level.CORE_GROUP):
                if flag:
                    x = b
                    x = a
                else:
                    x = b
                before = m
                n, m = x.shape
                for j in pl.range(m):
                    pl.store(pl.add(pl.load(a, [0, 0], [16, 16]), pl.cast(before, pl.INT32)), [0, 0], out)
            return out
    """
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "b", "out", "flag", "m"],
        tensor_meta={
            "a": TensorMeta((16, 32), DataType.INT32),
            "b": TensorMeta((16, 64), DataType.INT32),
            "out": TensorMeta((16, 16), DataType.INT32),
        },
        scalar_dtypes={"flag": DataType.BOOL, "m": DataType.INDEX},
    )
    program = pl.parse_program(specialize("ProjectedShapeOrder", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("nested", [False, True])
def test_pending_tensor_merge_preserves_common_dtype(nested):
    setup = "if flag:\n    x = b\n    x = a\nelse:\n    x = b"
    if nested:
        setup = "if flag:\n" + textwrap.indent(setup, "    ") + "\nelse:\n    x = b"
    source = textwrap.dedent("""
        def entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL]):
            with pl.at(level=pl.Level.CORE_GROUP):
                SETUP
                t = pl.cast(pl.load(a, [0, 0], [16, 16]), pl.BF16)
                pl.store(pl.cast(t, x.dtype), [0, 0], out)
            return out
    """).replace("        SETUP", textwrap.indent(setup, "        "))
    ctx = _make_ctx(
        "entry",
        source,
        param_names=["a", "b", "out", "flag"],
        tensor_meta={
            "a": TensorMeta((16, 32), DataType.FP32),
            "b": TensorMeta((16, 64), DataType.FP32),
            "out": TensorMeta((16, 16), DataType.FP32),
        },
        scalar_dtypes={"flag": DataType.BOOL},
    )
    program = pl.parse_program(specialize("SharedBranchDtype", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("loop", ["range", "parallel"])
@pytest.mark.parametrize("axis", [0, 1])
def test_dependency_comprehension_target_does_not_write_outer_shape(loop, axis):
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor]):
            n = a.shape[{axis}]
            with pl.manual_scope():
                tasks = pl.array.create(1, pl.TASK_ID)
                with pl.at(level=pl.Level.CORE_GROUP) as seed:
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
                tasks[0] = seed
                for i in pl.{loop}(2):
                    with pl.at(level=pl.Level.CORE_GROUP, deps=[tasks[0] for n in range(1)]):
                        pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            for j in pl.unroll(n):
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 32), DataType.FP32)
    ctx = _make_ctx(
        "entry", textwrap.dedent(source), param_names=["a", "out"], tensor_meta={"a": meta, "out": meta}
    )
    specialized = specialize("ComprehensionLocal", [ctx])
    assert f"pl.unroll({meta.shape[axis]})" in specialized
    assert (
        compile_program(pl.parse_program(specialized), backend_type=BackendType.Ascend910).program is not None
    )


@pytest.mark.parametrize("condition", ["a.shape[0] != 16", "n != 16"])
@pytest.mark.parametrize("unpack", [False, True])
def test_shape_dead_capture_read_does_not_publish_pending_join(condition, unpack):
    first = "x, y = a, a" if unpack else "x = a"
    second = "x, y = b, b" if unpack else "x = b"
    source = f"""
        def entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL]):
            n = a.shape[0]
            if flag:
                {first}
                {second}
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            else:
                {first}
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            with pl.at(level=pl.Level.CORE_GROUP) as x:
                if {condition}:
                    pl.store(pl.load(x, [0, 0], [16, 16]), [0, 0], out)
                pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "b", "out", "flag"],
        tensor_meta={"a": meta, "b": TensorMeta((16, 16), DataType.BF16), "out": meta},
        scalar_dtypes={"flag": DataType.BOOL},
    )
    program = pl.parse_program(specialize("ShapeDeadCaptureRead", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("bounds", ["1", "2, 5", "5, 1, -1"])
@pytest.mark.parametrize("unpack", [False, True])
def test_nonempty_literal_loop_discards_overwritten_pending_join(bounds, unpack):
    first = "x, y = a, a" if unpack else "x = a"
    second = "x, y = b, b" if unpack else "x = b"
    source = f"""
        def entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL]):
            if flag:
                {first}
                {second}
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            else:
                {first}
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            for i in pl.range({bounds}):
                {first}
            with pl.at(level=pl.Level.CORE_GROUP):
                pl.store(pl.load(x, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 32), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "b", "out", "flag"],
        tensor_meta={"a": meta, "b": TensorMeta((16, 32), DataType.BF16), "out": meta},
        scalar_dtypes={"flag": DataType.BOOL},
    )
    program = pl.parse_program(specialize("NonemptyOverwrite", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize(
    "bound,dtype", [("1", DataType.BF16), ("trips", DataType.FP32), ("0", DataType.FP32)]
)
@pytest.mark.parametrize("multiple", [False, True])
@pytest.mark.parametrize("unpack", [False, True])
@pytest.mark.parametrize("scoped", [False, True])
def test_explicit_carry_loop_preserves_overwrite_and_yield_order(bound, dtype, multiple, unpack, scoped):
    first = "x, y = a, a" if unpack else "x = a"
    second = "x, y = b, b" if unpack else "x = b"
    carry = "c, d" if multiple else "c,"
    initial = "initial, initial" if multiple else "initial,"
    update = "c, d = pl.yield_(c + 1.0, d + 1.0)" if multiple else "c = pl.yield_(c + 1.0)"
    if scoped:
        update = "with pl.manual_scope():\n" + textwrap.indent(update, "    ")
    source = f"""
        def entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL],
                  trips: pl.Scalar[pl.INDEX], initial: pl.Scalar[pl.FP32]):
            if flag:
                {first}
                {second}
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            else:
                {first}
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            for i, ({carry}) in pl.range({bound}, init_values=({initial})):
                {first}
                UPDATE
            with pl.at(level=pl.Level.CORE_GROUP):
                pl.store(pl.add(pl.load(x, [0, 0], [16, 16]), c), [0, 0], out)
            return out
    """
    source = textwrap.dedent(source).replace("        UPDATE", textwrap.indent(update, "        "))
    meta = TensorMeta((16, 32), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "b", "out", "flag", "trips", "initial"],
        tensor_meta={"a": meta, "b": TensorMeta((16, 32), dtype), "out": meta},
        scalar_dtypes={"flag": DataType.BOOL, "trips": DataType.INDEX, "initial": DataType.FP32},
    )
    program = pl.parse_program(specialize("ExplicitCarryOverwrite", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("nested", [False, True])
def test_empty_explicit_carry_preserves_unwritten_shape_and_output(nested):
    body = textwrap.dedent("""
        for i, (c,) in pl.range(0, init_values=(initial,)):
            n = 32
            c = pl.yield_(c + 1.0)
        for j in pl.unroll(n):
            with pl.at(level=pl.Level.CORE_GROUP):
                pl.store(pl.add(pl.load(a, [0, 0], [16, 16]), c), [0, 0], out)
    """).strip()
    if nested:
        body = "for outer in pl.range(2):\n" + textwrap.indent(body, "    ")
    source = textwrap.dedent("""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor], initial: pl.Scalar[pl.FP32]):
            n = a.shape[0]
            BODY
            return out
    """).replace("    BODY", textwrap.indent(body, "    "))
    meta = TensorMeta((16, 32), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        source,
        param_names=["a", "out", "initial"],
        tensor_meta={"a": meta, "out": meta},
        scalar_dtypes={"initial": DataType.FP32},
    )
    specialized = specialize("EmptyExplicitCarry", [ctx])
    assert "pl.unroll(16)" in specialized
    assert (
        compile_program(pl.parse_program(specialized), backend_type=BackendType.Ascend910).program is not None
    )


@pytest.mark.parametrize("unpack", [False, True])
@pytest.mark.parametrize("target,bound", [("x", "1"), ("n", "n - 15")])
def test_dependency_comprehension_load_uses_private_target(unpack, target, bound):
    first = "x, y = a, a" if unpack else "x = a"
    second = "x, y = b, b" if unpack else "x = b"
    source = f"""
        def entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL]):
            n = a.shape[0]
            if flag:
                {first}
                {second}
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            else:
                {first}
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            with pl.manual_scope():
                tasks = pl.array.create(1, pl.TASK_ID)
                with pl.at(level=pl.Level.CORE_GROUP) as seed:
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
                tasks[0] = seed
                with pl.at(level=pl.Level.CORE_GROUP, deps=[tasks[{target}] for {target} in range({bound})]):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 32), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "b", "out", "flag"],
        tensor_meta={"a": meta, "b": TensorMeta((16, 32), DataType.BF16), "out": meta},
        scalar_dtypes={"flag": DataType.BOOL},
    )
    program = pl.parse_program(specialize("ComprehensionPrivateLoad", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("unpack", [False, True])
def test_pending_tensor_merge_preserves_whole_common_shape(unpack):
    first = "x, y = a, a" if unpack else "x = a"
    second = "x, y = b, b" if unpack else "x = b"
    source = f"""
        def entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL]):
            if flag:
                {first}
                {second}
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            else:
                {first}
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            tmp = pl.create_tensor(x.shape, dtype=pl.FP32)
            with pl.at(level=pl.Level.CORE_GROUP):
                pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], tmp)
                pl.store(pl.load(tmp, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 32), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "b", "out", "flag"],
        tensor_meta={"a": meta, "b": TensorMeta((16, 32), DataType.BF16), "out": meta},
        scalar_dtypes={"flag": DataType.BOOL},
    )
    program = pl.parse_program(specialize("WholeCommonShape", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize(
    "target,value", [("n,", "a.shape[AXIS],"), ("[n]", "[a.shape[AXIS]]"), ("(n,),", "(a.shape[AXIS],),")]
)
def test_sequence_shape_copy_preserves_invariant_loop_bound(axis, target, value):
    value = value.replace("AXIS", str(axis))
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor]):
            n = a.shape[{axis}]
            for i in pl.range(2):
                {target} = {value}
            for j in pl.unroll(n):
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 32), DataType.FP32)
    ctx = _make_ctx(
        "entry", textwrap.dedent(source), param_names=["a", "out"], tensor_meta={"a": meta, "out": meta}
    )
    specialized = specialize("SequenceShapeInvariant", [ctx])
    assert f"pl.unroll({meta.shape[axis]})" in specialized
    assert (
        compile_program(pl.parse_program(specialized), backend_type=BackendType.Ascend910).program is not None
    )


@pytest.mark.parametrize("construct", ["if", "loop"])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("unpack", [False, True])
def test_explicit_yield_locals_preserve_enclosing_shape(construct, nested, unpack):
    store = "n, scratch = 1, 2" if unpack else "n = 1"
    body = (
        f"if flag:\n    {store}\n    z = pl.yield_(0)\nelse:\n    {store}\n    z = pl.yield_(1)"
        if construct == "if"
        else f"for i, (z,) in pl.range(2, init_values=(0,)):\n    {store}\n    z = pl.yield_(z + 1)"
    )
    body += "\nfor j in pl.unroll(n):\n    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)"
    if nested:
        body = "for outer in pl.range(2):\n" + textwrap.indent(body, "    ")
    source = textwrap.dedent("""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL]):
            with pl.at(level=pl.Level.CORE_GROUP):
                n = a.shape[0]
                BODY
            return out
    """).replace("        BODY", textwrap.indent(body, "        "))
    meta = TensorMeta((16, 32), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        source,
        param_names=["a", "out", "flag"],
        tensor_meta={"a": meta, "out": meta},
        scalar_dtypes={"flag": DataType.BOOL},
    )
    specialized = specialize("ExplicitLocalShape", [ctx])
    assert "pl.unroll(16)" in specialized
    assert (
        compile_program(pl.parse_program(specialized), backend_type=BackendType.Ascend910).program is not None
    )


@pytest.mark.parametrize("unpack", [False, True])
@pytest.mark.parametrize(
    "bound,target,late_continue", [(1, "x", False), (2, "x", False), (2, "x", True), (2, "i", True)]
)
def test_loop_comprehension_read_does_not_expose_overwritten_outer_binding(
    unpack, bound, target, late_continue
):
    first = "x, y = a, a" if unpack else "x = a"
    second = "x, y = b, b" if unpack else "x = b"
    guard = "if i == 1:\n                        continue" if late_continue else "pass"
    source = f"""
        def entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL]):
            if flag:
                {first}
                {second}
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            else:
                {first}
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            with pl.manual_scope():
                tasks = pl.array.create(1, pl.TASK_ID)
                with pl.at(level=pl.Level.CORE_GROUP) as seed:
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
                tasks[0] = seed
                for i in pl.range({bound}):
                    with pl.at(level=pl.Level.CORE_GROUP, deps=[tasks[{target}] for {target} in range(1)]):
                        pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
                    {guard}
                    {first}
            with pl.at(level=pl.Level.CORE_GROUP):
                pl.store(pl.load(x, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 32), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "b", "out", "flag"],
        tensor_meta={"a": meta, "b": TensorMeta((16, 32), DataType.BF16), "out": meta},
        scalar_dtypes={"flag": DataType.BOOL},
    )
    program = pl.parse_program(specialize("LoopComprehensionRead", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("bounds,guard", [("2", "i == 1"), ("2, 0, -1", "i == 1"), ("1, 3", "i >= 2")])
@pytest.mark.parametrize("control", ["break", "continue"])
@pytest.mark.parametrize("unpack", [False, True])
def test_late_loop_exit_discards_incompatible_unread_predecessor(bounds, guard, control, unpack):
    first = "x, y = a, a" if unpack else "x = a"
    second = "x, y = b, b" if unpack else "x = b"
    source = f"""
        def entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL]):
            with pl.manual_scope():
                if flag:
                    {first}
                    {second}
                    with pl.at(level=pl.Level.CORE_GROUP):
                        pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
                else:
                    {first}
                    with pl.at(level=pl.Level.CORE_GROUP):
                        pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            for i in pl.range({bounds}):
                if {guard}:
                    {control}
                {first}
            for j in pl.unroll(x.shape[0]):
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.load(x, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "b", "out", "flag"],
        tensor_meta={"a": meta, "b": TensorMeta((16, 16), DataType.BF16), "out": meta},
        scalar_dtypes={"flag": DataType.BOOL},
    )
    specialized = specialize("LateExitOverwrite", [ctx])
    assert "pl.unroll(16)" in specialized
    assert (
        compile_program(pl.parse_program(specialized), backend_type=BackendType.Ascend910).program is not None
    )


@pytest.mark.parametrize("control", ["break", "continue"])
@pytest.mark.parametrize("unpack", [False, True])
def test_late_loop_exit_preserves_fresh_body_binding_type(control, unpack):
    first = "x, y = a, a" if unpack else "x = a"
    second = "x, y = b, b" if unpack else "x = b"
    source = f"""
        def entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL]):
            with pl.at(level=pl.Level.CORE_GROUP):
                if flag:
                    {first}
                    {second}
                else:
                    {first}
                for i in pl.range(2):
                    if i == 1:
                        {control}
                    {second}
                    pl.store(pl.load(x, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    b_meta = TensorMeta((16, 16), DataType.BF16)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "b", "out", "flag"],
        tensor_meta={"a": meta, "b": b_meta, "out": b_meta},
        scalar_dtypes={"flag": DataType.BOOL},
    )
    program = pl.parse_program(specialize("LateExitFreshType", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


def test_explicit_yield_keeps_existing_runtime_variable_updates():
    source = textwrap.dedent("""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL], seed: pl.Scalar[pl.FP32]):
            with pl.at(level=pl.Level.CORE_GROUP):
                counter = seed
                for i, (z,) in pl.range(2, init_values=(0,)):
                    counter = counter + 1.0
                    z = pl.yield_(z + 1)
                pl.store(pl.add(pl.load(a, [0, 0], [16, 16]), counter), [0, 0], out)
            return out
    """)
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        source,
        param_names=["a", "out", "flag", "seed"],
        tensor_meta={"a": meta, "out": meta},
        scalar_dtypes={"flag": DataType.BOOL, "seed": DataType.FP32},
    )
    program = pl.parse_program(specialize("ExplicitMutableVariable", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("output", ["result", "carry"])
@pytest.mark.parametrize("copy_bound", [False, True])
def test_empty_loop_tensor_result_retains_initializer_shape(output, copy_bound):
    assignment = f"n = {output}.shape[0]" if copy_bound else "pass"
    bound = "n" if copy_bound else f"{output}.shape[0]"
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor]):
            for i, (carry,) in pl.range(0, init_values=(a,)):
                {output} = pl.yield_(carry)
            {assignment}
            for j in pl.unroll({bound}):
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.load({output}, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 32), DataType.FP32)
    ctx = _make_ctx(
        "entry", textwrap.dedent(source), param_names=["a", "out"], tensor_meta={"a": meta, "out": meta}
    )
    specialized = specialize("EmptyTensorOutputShape", [ctx])
    assert "pl.unroll(16)" in specialized
    assert (
        compile_program(pl.parse_program(specialized), backend_type=BackendType.Ascend910).program is not None
    )


@pytest.mark.parametrize("output", ["c", "result"])
@pytest.mark.parametrize("initializer", ["n", "a.shape[0]"])
def test_empty_loop_scalar_result_retains_specialized_initializer(output, initializer):
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor]):
            n = a.shape[0]
            for i, (c,) in pl.range(0, init_values=({initializer},)):
                {output} = pl.yield_(c + 1)
            for j in pl.unroll({output}):
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 32), DataType.FP32)
    ctx = _make_ctx(
        "entry", textwrap.dedent(source), param_names=["a", "out"], tensor_meta={"a": meta, "out": meta}
    )
    specialized = specialize("EmptyScalarOutput", [ctx])
    assert "pl.unroll(16)" in specialized
    assert (
        compile_program(pl.parse_program(specialized), backend_type=BackendType.Ascend910).program is not None
    )


@pytest.mark.parametrize("bound", ["2", "trips"])
@pytest.mark.parametrize("unpack", [False, True])
def test_split_region_yield_keeps_generated_binding_before_terminator(bound, unpack):
    first = "x, y = seed, seed" if unpack else "x = seed"
    second = "x, y = seed + 1.0, seed" if unpack else "x = seed + 1.0"
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL],
                  seed: pl.Scalar[pl.FP32], trips: pl.Scalar[pl.INDEX]):
            with pl.at(level=pl.Level.CORE_GROUP):
                if flag:
                    {first}
                    {second}
                else:
                    {first}
                for i, (c,) in pl.range({bound}, init_values=(seed,)):
                    {first}
                    for lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                        c = pl.yield_(c + 1.0)
                for lane2 in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                    pl.store(pl.add(pl.load(a, [0, 0], [16, 16]), x + c), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "out", "flag", "seed", "trips"],
        tensor_meta={"a": meta, "out": meta},
        scalar_dtypes={"flag": DataType.BOOL, "seed": DataType.FP32, "trips": DataType.INDEX},
    )
    program = pl.parse_program(specialize("SplitYieldBinding", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


def test_numeric_condition_literal_keeps_existing_semantics():
    source = """
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor]):
            with pl.at(level=pl.Level.CORE_GROUP):
                if 2:
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry", textwrap.dedent(source), param_names=["a", "out"], tensor_meta={"a": meta, "out": meta}
    )
    program = pl.parse_program(specialize("NumericConditionLiteral", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


def test_boolean_suffix_preserves_bare_float_operand_error():
    source = """
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.FP32]):
            with pl.at(level=pl.Level.CORE_GROUP):
                if flag or True:
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "out", "flag"],
        tensor_meta={"a": meta, "out": meta},
        scalar_dtypes={"flag": DataType.FP32},
    )
    specialized = specialize("BareFloatCondition", [ctx])
    assert "flag or True" in specialized
    # The normal parser currently accepts this BoolOp; native assembly rejects
    # its FP32 operand where an i1 is required. Specialization must preserve it.
    with pytest.raises(PartialCodegenError, match="different type than prior uses"):
        compile_program(pl.parse_program(specialized), backend_type=BackendType.Ascend910)


@pytest.mark.parametrize(
    "loop",
    [
        "for i in pl.range(0):",
        "for i in pl.range(0, attrs={}):",
        "for i in pl.parallel(0, attrs={}):",
        "for i in pl.unroll(0, attrs={}):",
        "for i in pl.pipeline(0, stage=2):",
        "for i in pl.pipeline(0, stage=2, attrs={}):",
        "for i in pl.pipeline(4, 4, stage=2):",
        "for i in pl.range(4, 4):",
        "for i in pl.range(4, 1):",
        "for i in pl.range(1, 4, -1):",
        "while False:",
    ],
)
@pytest.mark.parametrize("nested", [False, True])
def test_statically_empty_loop_keeps_shape_bound_folded(loop, nested):
    empty = loop + "\n    n = 1"
    if nested:
        empty = "for outer in pl.range(2):\n" + textwrap.indent(empty, "    ")
    source = textwrap.dedent("""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor]):
            with pl.at(level=pl.Level.CORE_GROUP):
                n = a.shape[0]
                EMPTY
                for j in pl.unroll(n):
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """).replace("        EMPTY", textwrap.indent(empty, "        "))
    if "-1" in loop:
        # Descending ranges belong to orchestration; device loops require a
        # positive step. The while fixtures above require kernel placement.
        source = textwrap.dedent("""
            def entry(a: pl.Tensor, out: pl.Out[pl.Tensor]):
                n = a.shape[0]
                EMPTY
                for j in pl.unroll(n):
                    with pl.at(level=pl.Level.CORE_GROUP):
                        pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
                return out
        """).replace("    EMPTY", textwrap.indent(empty, "    "))
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx("entry", source, param_names=["a", "out"], tensor_meta={"a": meta, "out": meta})
    program = pl.parse_program(specialize("EmptyLoop", [ctx]))
    assert "pl.unroll(16)" in python_print(program)
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("loop", ["for i in pl.range(2):", "while i < 2:"])
def test_nested_overwrite_backedge_compiles_through_default_pipeline(loop):
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL]):
            with pl.at(level=pl.Level.CORE_GROUP):
                if flag:
                    x, y = 1.0, 0.0
                    x, y = 3.0, 0.0
                else:
                    x, y = 2.0, 0.0
                inner_trips = 1
                i = 0
                {loop}
                    for inner in pl.range(inner_trips):
                        x = 9.0
                    inner_trips = 0
                    i = i + 1
                pl.store(pl.add(pl.load(a, [0, 0], [16, 16]), x), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "out", "flag"],
        tensor_meta={"a": meta, "out": meta},
        scalar_dtypes={"flag": DataType.BOOL},
    )
    program = pl.parse_program(specialize("NestedBackedge", [ctx]))
    assert compile_program(program, backend_type=BackendType.Ascend910).program is not None


@pytest.mark.parametrize("unpack", [False, True])
@pytest.mark.parametrize("overwrite_after_graph", [False, True])
def test_first_trip_graph_capture_preserves_outer_tensor(unpack, overwrite_after_graph):
    first = "x, y = a, a" if unpack else "x = a"
    second = "x, y = b, b" if unpack else "x = b"
    overwrite = first if overwrite_after_graph else "pass"
    source = f"""
        def entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL]):
            with pl.manual_scope():
                if flag:
                    {first}
                    {second}
                else:
                    {first}
            for i in pl.range(2):
                with pl.graph("recording"):
                    with pl.at(level=pl.Level.CORE_GROUP) as x:
                        pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
                {overwrite}
                if i == 0:
                    continue
                if i == 1:
                    break
                {first}
            with pl.at(level=pl.Level.CORE_GROUP):
                pl.store(pl.load(x, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "b", "out", "flag"],
        tensor_meta={"a": meta, "b": meta, "out": meta},
        scalar_dtypes={"flag": DataType.BOOL},
    )
    specialized = specialize("GraphFirstTripBinding", [ctx])
    # A private TaskId cannot erase the true arm's tensor predecessor.
    assert ("x = x_v1" in specialized) is not overwrite_after_graph
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        compiled = compile_program(pl.parse_program(specialized), backend_type=BackendType.Ascend910)
    assert compiled.program is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
