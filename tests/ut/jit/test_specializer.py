# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tests for python/pypto/jit/specializer.py — AST transformation correctness."""

import ast
import math
import textwrap
import types
import typing
import warnings
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto.backend import BackendType
from pypto.backend.pto_backend import PartialCodegenError
from pypto.ir import compile as compile_program
from pypto.ir import python_print
from pypto.jit._specialize_body import BodyTransformer
from pypto.jit._specialize_values import layout_str, render_free_value
from pypto.jit.specializer import (
    DynDim,
    SpecializeContext,
    Specializer,
    TensorMeta,
    _build_tensor_annotation,
    _classify_params,
    _collect_annotation_dynamic_dims,
    _collect_dynamic_dims,
    _collect_dynvar_names,
    _infer_return_type,
    _unwrap_direction_annotation,
    build_specialize_context,
    specialize,
    tile_annotation_fingerprints,
)
from pypto.language.diagnostics import ParserTypeError
from pypto.language.parser.diagnostics import ParserSyntaxError, UndefinedVariableError
from pypto.pypto_core import DataType, ir, passes
from pypto.runtime.runner import ExecutionMode, RunConfig

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_func(src: str) -> ast.FunctionDef:
    src = textwrap.dedent(src)
    tree = ast.parse(src)
    return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef))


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


# ---------------------------------------------------------------------------
# _collect_dynamic_dims
# ---------------------------------------------------------------------------


class TestCollectDynamicDims:
    def test_single_bind_dynamic(self):
        src = textwrap.dedent("""
            def f(a, b):
                M = pl.dynamic("M")
                a.bind_dynamic(0, M)
        """)
        func_def = _parse_func(src)
        dims = _collect_dynamic_dims(func_def, {"a", "b"})
        assert ("a", 0) in dims

    def test_multiple_bind_dynamic(self):
        src = textwrap.dedent("""
            def f(a, c):
                M = pl.dynamic("M")
                a.bind_dynamic(0, M)
                c.bind_dynamic(0, M)
        """)
        func_def = _parse_func(src)
        dims = _collect_dynamic_dims(func_def, {"a", "c"})
        assert ("a", 0) in dims
        assert ("c", 0) in dims

    def test_no_bind_dynamic(self):
        src = textwrap.dedent("""
            def f(a):
                x = a.shape[0]
        """)
        func_def = _parse_func(src)
        dims = _collect_dynamic_dims(func_def, {"a"})
        assert len(dims) == 0

    def test_non_param_ignored(self):
        src = textwrap.dedent("""
            def f(a):
                tmp.bind_dynamic(0, M)
        """)
        func_def = _parse_func(src)
        dims = _collect_dynamic_dims(func_def, {"a"})
        assert len(dims) == 0


# ---------------------------------------------------------------------------
# _collect_annotation_dynamic_dims
# ---------------------------------------------------------------------------

# Module-level dynvars + functions so inspect.signature sees real annotations.
_M = pl.dynamic("M")
_BATCH = pl.dynamic("USER_BATCH")


def _ann_dyn_kernel(
    a: pl.Tensor[[_M, 128], pl.FP32],
    seq: pl.Tensor[[_M], pl.INT32],
    weight: pl.Tensor[[128, 128], pl.FP32],
    out: pl.Out[pl.Tensor[[_M, 256], pl.FP32]],
):
    return out


def _ann_static_kernel(a: pl.Tensor[[64, 128], pl.FP32], c: pl.Out[pl.Tensor[[64, 128], pl.FP32]]):
    return c


class TestCollectAnnotationDynamicDims:
    def test_dynvar_in_annotation_detected(self):
        """A pl.dynamic() var used directly in the annotation marks the dim dynamic."""
        names = {"a", "seq", "weight", "out"}
        dims, bindings, literals = _collect_annotation_dynamic_dims(_ann_dyn_kernel, names)
        assert dims == {("a", 0), ("seq", 0), ("out", 0)}
        assert bindings == {"a__0": "M", "seq__0": "M", "out__0": "M"}
        assert literals == {"M": "M"}

    def test_static_annotation_has_no_dynamic_dims(self):
        dims, bindings, literals = _collect_annotation_dynamic_dims(_ann_static_kernel, {"a", "c"})
        assert dims == set()
        assert bindings == {}
        assert literals == {}

    def test_out_wrapped_annotation_detected(self):
        """pl.Out[...] annotations unwrap to the inner Tensor and are scanned."""
        dims, _, _ = _collect_annotation_dynamic_dims(_ann_dyn_kernel, {"out"})
        assert ("out", 0) in dims

    def test_literal_matches_dynvar_name(self):
        """The emitted literal is DynVar.name, so generated pl.dynamic() round-trips."""

        def kernel(x: pl.Tensor[[_BATCH, 32], pl.FP32]):
            return x

        _, bindings, literals = _collect_annotation_dynamic_dims(kernel, {"x"})
        assert bindings == {"x__0": "USER_BATCH"}
        assert literals == {"USER_BATCH": "USER_BATCH"}


# ---------------------------------------------------------------------------
# _collect_dynvar_names
# ---------------------------------------------------------------------------


class TestCollectDynvarNames:
    def test_single(self):
        src = textwrap.dedent("""
            def f(a):
                M = pl.dynamic("M")
        """)
        func_def = _parse_func(src)
        names = _collect_dynvar_names(func_def)
        assert "M" in names

    def test_multiple(self):
        src = textwrap.dedent("""
            def f(a):
                M = pl.dynamic("M")
                N = pl.dynamic("N")
        """)
        func_def = _parse_func(src)
        names = _collect_dynvar_names(func_def)
        assert {"M", "N"} <= names.keys()

    def test_no_dynvar(self):
        src = textwrap.dedent("""
            def f(a):
                x = 1
        """)
        func_def = _parse_func(src)
        names = _collect_dynvar_names(func_def)
        assert len(names) == 0

    def test_literal_preserved_when_var_differs(self):
        """rows = pl.dynamic("M") should map rows → "M", not rows → "rows"."""
        src = textwrap.dedent("""
            def f(a):
                rows = pl.dynamic("M")
        """)
        func_def = _parse_func(src)
        names = _collect_dynvar_names(func_def)
        assert names["rows"] == "M"

    def test_literal_fallback_when_no_string_arg(self):
        """pl.dynamic() with no string arg should fall back to variable name."""
        src = textwrap.dedent("""
            def f(a):
                M = pl.dynamic()
        """)
        func_def = _parse_func(src)
        names = _collect_dynvar_names(func_def)
        assert names["M"] == "M"


# ---------------------------------------------------------------------------
# _classify_params
# ---------------------------------------------------------------------------


class TestClassifyParams:
    def test_tensor_params(self):
        src = textwrap.dedent("""
            def f(a: pl.Tensor, b: pl.Tensor):
                pass
        """)
        func_def = _parse_func(src)
        out_params, _, tensor_params, _, distributed_params = _classify_params(func_def)
        assert "a" in tensor_params
        assert "b" in tensor_params
        assert len(out_params) == 0
        assert not distributed_params

    def test_out_param(self):
        src = textwrap.dedent("""
            def f(a: pl.Tensor, c: pl.Out[pl.Tensor]):
                pass
        """)
        func_def = _parse_func(src)
        out_params, _, tensor_params, _, distributed_params = _classify_params(func_def)
        assert "c" in out_params
        assert "c" in tensor_params
        assert "a" not in out_params
        assert not distributed_params

    def test_out_param_subscripted_tensor(self):
        """Out[pl.Tensor[[64], pl.FP32]] should still be recognised as Out+tensor."""
        src = textwrap.dedent("""
            def f(c: pl.Out[pl.Tensor[[64], pl.FP32]]):
                pass
        """)
        func_def = _parse_func(src)
        out_params, _, tensor_params, _, distributed_params = _classify_params(func_def)
        assert "c" in out_params
        assert "c" in tensor_params
        assert not distributed_params

    def test_scalar_bare_dtype(self):
        src = textwrap.dedent("""
            def f(BLOCK_M: pl.INDEX, alpha: pl.FP32):
                pass
        """)
        func_def = _parse_func(src)
        _, _, _, scalar_strs, _ = _classify_params(func_def)
        assert "BLOCK_M" in scalar_strs
        assert "alpha" in scalar_strs

    def test_distributed_tensor_subscripted(self):
        """pld.DistributedTensor[[...], dtype] is classified as tensor + distributed."""
        src = textwrap.dedent("""
            def f(a: pl.Tensor[[64], pl.FP32],
                  b: pld.DistributedTensor[[256], pl.INT8]):
                pass
        """)
        func_def = _parse_func(src)
        _, _, tensor_params, _, distributed_params = _classify_params(func_def)
        assert "a" in tensor_params
        assert "b" in tensor_params
        assert "a" not in distributed_params
        assert "b" in distributed_params

    def test_distributed_tensor_bare(self):
        """Bare pld.DistributedTensor (no subscript) is classified as distributed."""
        src = textwrap.dedent("""
            def f(b: pld.DistributedTensor):
                pass
        """)
        func_def = _parse_func(src)
        _, _, tensor_params, _, distributed_params = _classify_params(func_def)
        assert "b" in tensor_params
        assert "b" in distributed_params

    def test_distributed_tensor_bare_name(self):
        """Bare DistributedTensor name (without pld. prefix) is also recognised."""
        src = textwrap.dedent("""
            def f(b: DistributedTensor):
                pass
        """)
        func_def = _parse_func(src)
        _, _, tensor_params, _, distributed_params = _classify_params(func_def)
        assert "b" in tensor_params
        assert "b" in distributed_params

    def test_out_wrapped_distributed_tensor(self):
        """Out[pld.DistributedTensor[...]] is Out + tensor + distributed."""
        src = textwrap.dedent("""
            def f(c: pl.Out[pld.DistributedTensor[[64], pl.FP32]]):
                pass
        """)
        func_def = _parse_func(src)
        out_params, _, tensor_params, _, distributed_params = _classify_params(func_def)
        assert "c" in out_params
        assert "c" in tensor_params
        assert "c" in distributed_params

    def test_inout_param(self):
        src = textwrap.dedent("""
            def f(a: pl.Tensor, c: pl.InOut[pl.Tensor]):
                pass
        """)
        func_def = _parse_func(src)
        out_params, inout_params, tensor_params, _, distributed_params = _classify_params(func_def)
        assert "c" in inout_params
        assert "c" in tensor_params
        assert "c" not in out_params
        assert not distributed_params

    def test_inout_param_subscripted_tensor(self):
        """InOut[pl.Tensor[[64], pl.FP32]] is recognised as InOut + tensor."""
        src = textwrap.dedent("""
            def f(c: pl.InOut[pl.Tensor[[64], pl.FP32]]):
                pass
        """)
        func_def = _parse_func(src)
        _out, inout_params, tensor_params, _, distributed_params = _classify_params(func_def)
        assert "c" in inout_params
        assert "c" in tensor_params
        assert not distributed_params


# ---------------------------------------------------------------------------
# BodyTransformer
# ---------------------------------------------------------------------------


class TestBodyTransformer:
    def _transform(self, src: str, tensor_meta: dict, dep_names=None):
        src = textwrap.dedent(src)
        tree = ast.parse(src)
        func_def = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef))
        # DynDim info now lives inside tensor_meta.shape — tests inject it there
        # directly when needed (see test_shape_unpack_expanded_dynamic / etc.).
        transformer = BodyTransformer(
            tensor_meta=tensor_meta,
            dep_names=dep_names or set(),
        )
        new_body = []
        for stmt in func_def.body:
            result = transformer.visit(stmt)
            if result is None:
                continue
            if isinstance(result, list):
                new_body.extend(result)
            else:
                new_body.append(result)
        new_func = ast.FunctionDef(
            name="f",
            args=func_def.args,
            body=new_body or [ast.Pass()],
            decorator_list=[],
            returns=None,
            lineno=1,
            col_offset=0,
        )
        ast.fix_missing_locations(new_func)
        return ast.unparse(new_func)

    @pytest.mark.parametrize("capture", [False, True])
    def test_graph_local_task_id_shadow_preserves_folded_shape(self, capture):
        producer = (
            "with pl.at(level=pl.Level.CORE_GROUP) as width:\n"
            "                            pl.store(pl.load(c, [0, 0], [128, 64]), [0, 0], c)"
            if capture
            else "width = pl.system.task_dummy(deps=[])"
        )
        source = textwrap.dedent(f"""
            def f(c: pl.InOut[pl.Tensor]):
                width = c.shape[1]
                with pl.manual_scope():
                    with pl.graph("recording"):
                        {producer}
                        pl.system.task_dummy(deps=[width])
                return pl.create_tensor([128, width], dtype=pl.FP32)
        """)
        ctx = _make_ctx(
            "f", source, param_names=["c"], tensor_meta={"c": TensorMeta((128, 64), DataType.FP32)}
        )
        function = pl.parse_program(specialize("Before", [ctx])).get_function("f")
        assert function is not None
        assert isinstance(function.body, ir.SeqStmts)
        returned = function.body.stmts[-1]
        assert isinstance(returned, ir.ReturnStmt)
        (value,) = returned.value
        result = value.type
        assert isinstance(result, ir.TensorType)
        assert isinstance(result.shape[1], ir.ConstInt) and result.shape[1].value == 64

    def test_graph_rebind_prefers_task_id_alias_over_old_folded_shape(self):
        source = textwrap.dedent("""
            def f(c: pl.Tensor):
                with pl.manual_scope():
                    seed = pl.system.task_dummy(deps=[])
                    for i in pl.range(1):
                        ready = c.shape[1]
                        ready = seed
                    with pl.graph("recording") as done:
                        ready = pl.system.task_dummy(deps=[])
                        pl.system.task_dummy(deps=[ready])
                    pl.system.task_dummy(deps=[ready, done])
        """)
        ctx = _make_ctx(
            "f", source, param_names=["c"], tensor_meta={"c": TensorMeta((128, 64), DataType.FP32)}
        )
        rendered = specialize("Before", [ctx])
        assert "ready_v2 = pl.system.task_dummy(deps=[])" in rendered
        assert pl.parse_program(rendered).get_function("f") is not None

    def test_graph_plain_task_id_does_not_replace_outer_alias(self):
        source = """
            def f():
                with pl.manual_scope():
                    for i in pl.range(1):
                        seed = pl.system.task_dummy(deps=[])
                        latest = pl.system.task_dummy(deps=[])
                        ready = seed
                        ready = latest
                    with pl.graph("recording") as done:
                        ready = pl.system.task_dummy(deps=[])
                    pl.system.task_dummy(deps=[ready, done])
        """
        rendered = specialize("Before", [_make_ctx("f", textwrap.dedent(source))])
        assert "ready_v2 = pl.system.task_dummy(deps=[])" in rendered
        assert pl.parse_program(rendered).get_function("f") is not None

    @pytest.mark.parametrize(
        "rhs",
        ["recorded", "pl.create_tensor([64, 64], dtype=pl.FP32)", "pl.tensor.reshape(recorded, [32, 128])"],
    )
    def test_graph_host_tensor_assignments_can_change_shape(self, rhs):
        source = textwrap.dedent(f"""
            def f(first: pl.Tensor, recorded: pl.InOut[pl.Tensor]):
                for i in pl.range(1):
                    out = first
                with pl.graph("recording"):
                    out = {rhs}
                    with pl.at(level=pl.Level.CORE_GROUP):
                        pl.store(pl.load(recorded, [0, 0], [64, 64]), [0, 0], recorded)
                return recorded
        """)
        ctx = _make_ctx(
            "f",
            source,
            param_names=["first", "recorded"],
            tensor_meta={
                "first": TensorMeta((128, 128), DataType.FP32),
                "recorded": TensorMeta((64, 64), DataType.FP32),
            },
        )
        rendered = specialize("Before", [ctx])
        assert "out_v1 =" in rendered
        assert pl.parse_program(rendered).get_function("f") is not None

    def test_bind_dynamic_removed(self):
        src = """
            def f(a):
                a.bind_dynamic(0, M)
                x = 1
        """
        out = self._transform(src, tensor_meta={"a": TensorMeta((128, 128), DataType.FP32)})
        assert "bind_dynamic" not in out

    def test_pl_dynamic_assignment_removed(self):
        src = """
            def f(a):
                M = pl.dynamic("M")
                x = 1
        """
        out = self._transform(src, tensor_meta={"a": TensorMeta((128, 128), DataType.FP32)})
        assert "pl.dynamic" not in out
        assert "x = 1" in out

    def test_shape_attribute_replaced(self):
        src = """
            def f(a):
                s = a.shape
        """
        out = self._transform(src, tensor_meta={"a": TensorMeta((128, 64), DataType.FP32)})
        assert "(128, 64)" in out

    def test_shape_subscript_replaced(self):
        src = """
            def f(a):
                k = a.shape[1]
        """
        out = self._transform(src, tensor_meta={"a": TensorMeta((256, 128), DataType.FP32)})
        # Static dim: assignment suppressed, k inlined at use sites
        assert "k = 128" not in out
        assert "a.shape" not in out

    def test_shape_unpack_expanded(self):
        src = """
            def f(a):
                M, N = a.shape
        """
        out = self._transform(src, tensor_meta={"a": TensorMeta((128, 64), DataType.FP32)})
        # Static dims are inlined — no M/N assignments, unpacking removed
        assert "M = 128" not in out
        assert "N = 64" not in out
        assert "a.shape" not in out

    def test_dtype_replaced(self):
        src = """
            def f(a):
                d = a.dtype
        """
        out = self._transform(src, tensor_meta={"a": TensorMeta((8, 8), DataType.FP32)})
        assert "pl.FP32" in out
        assert "a.dtype" not in out

    def test_dep_call_rewritten(self):
        src = """
            def f(a):
                c = sub_kernel(a)
        """
        out = self._transform(
            src,
            tensor_meta={"a": TensorMeta((8,), DataType.FP32)},
            dep_names={"sub_kernel"},
        )
        assert "self.sub_kernel" in out

    def test_non_dep_call_not_rewritten(self):
        src = """
            def f(a):
                c = pl.add(a, a)
        """
        out = self._transform(src, tensor_meta={"a": TensorMeta((8,), DataType.FP32)})
        assert "self.pl.add" not in out
        assert "pl.add" in out

    def test_scalar_param_is_not_substituted_in_body(self):
        """A scalar parameter is a runtime value: the body keeps the symbolic name.

        Folding it would bake one call site's value into the artifact and split
        the specialization cache by value (issue #2751).
        """
        src = """
            def f(a: pl.Tensor, block_m: pl.INDEX):
                tile = pl.load(a, [0], [block_m])
        """
        out = self._transform(src, tensor_meta={"a": TensorMeta((256,), DataType.FP32)})
        assert "pl.load(a, [0], [block_m])" in out

    def _transform_with_globals(self, src: str, tensor_meta: dict, py_globals: dict):
        src = textwrap.dedent(src)
        tree = ast.parse(src)
        func_def = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef))
        transformer = BodyTransformer(
            tensor_meta=tensor_meta,
            dep_names=set(),
            py_globals=py_globals,
        )
        new_body = []
        for stmt in func_def.body:
            result = transformer.visit(stmt)
            if result is None:
                continue
            if isinstance(result, list):
                new_body.extend(result)
            else:
                new_body.append(result)
        new_func = ast.FunctionDef(
            name="f",
            args=func_def.args,
            body=new_body or [ast.Pass()],
            decorator_list=[],
            returns=None,
            lineno=1,
            col_offset=0,
        )
        ast.fix_missing_locations(new_func)
        return ast.unparse(new_func)

    def test_local_annotation_shape_constant_inlined(self):
        """A module-level int used in a body-level annotation (``t: pl.Tile[[1,
        W_PAD], pl.FP32]``) must be inlined to its value. Otherwise the un-inlined
        name leaks into the generated source and the parser rejects it with
        "Unknown shape variable: W_PAD"."""
        src = """
            def f(a: pl.Tensor):
                t: pl.Tile[[1, W_PAD], pl.FP32] = pl.load(a, [0, 0], [1, W_PAD])
        """
        out = self._transform_with_globals(
            src,
            tensor_meta={"a": TensorMeta((1, 96), DataType.FP32)},
            py_globals={"W_PAD": 96},
        )
        # The constant is inlined in BOTH the annotation and the value expression.
        assert "W_PAD" not in out
        assert "pl.Tile[[1, 96], pl.FP32]" in out

    def test_string_constant_is_inlined_as_a_literal(self):
        """A free name holding a str must render as a quoted literal.

        Operator kwargs are commonly strings (``mode="trunc"``,
        ``saturation_mode="on"``). Left un-inlined the name reaches the parser as
        an undefined identifier, so a kernel factory could not be parameterized
        by mode at all.
        """
        src = """
            def f(a: pl.Tensor):
                t = pl.load(a, [0, 0], [1, 64])
                q = pl.cast(t, pl.INT8, mode=MODE)
        """
        out = self._transform_with_globals(
            src,
            tensor_meta={"a": TensorMeta((1, 64), DataType.FP16)},
            py_globals={"MODE": "trunc"},
        )
        assert "mode='trunc'" in out
        assert "MODE" not in out

    def test_dtype_and_enum_constants_render_as_pl_paths(self):
        """``DataType`` / enum values render as the ``pl.`` spelling that evaluates back to them."""
        src = """
            def f(a: pl.Tensor):
                t = pl.load(a, [0, 0], [1, 64], target_memory=MEM)
                q = pl.cast(t, DTYPE, mode='trunc')
        """
        out = self._transform_with_globals(
            src,
            tensor_meta={"a": TensorMeta((1, 64), DataType.FP16)},
            py_globals={"DTYPE": pl.INT8, "MEM": pl.Mem.Vec},
        )
        assert "pl.INT8" in out
        assert "pl.Mem.Vec" in out
        assert "DTYPE" not in out and "MEM" not in out

    def test_sequence_constant_renders_elementwise(self):
        """A shape held in a module constant is a list of ints, not a scalar."""
        src = """
            def f(a: pl.Tensor):
                t = pl.load(a, [0, 0], SHAPE)
        """
        out = self._transform_with_globals(
            src,
            tensor_meta={"a": TensorMeta((1, 64), DataType.FP16)},
            py_globals={"SHAPE": [1, 64]},
        )
        assert "pl.load(a, [0, 0], [1, 64])" in out

    def test_unrenderable_value_leaves_the_name_alone(self):
        """A value with no source form must not be folded — the parser's error is the diagnostic."""
        src = """
            def f(a: pl.Tensor):
                t = pl.load(a, [0, 0], [1, 64], target_memory=WIDGET)
        """
        out = self._transform_with_globals(
            src,
            tensor_meta={"a": TensorMeta((1, 64), DataType.FP16)},
            py_globals={"WIDGET": object()},
        )
        assert "WIDGET" in out

    def test_a_local_still_shadows_a_free_name(self):
        """Folding is skipped for a name the body assigns — the local wins, as in Python."""
        src = """
            def f(a: pl.Tensor):
                MODE = pl.load(a, [0, 0], [1, 64])
                q = pl.cast(MODE, pl.INT8, mode='trunc')
        """
        out = self._transform_with_globals(
            src,
            tensor_meta={"a": TensorMeta((1, 64), DataType.FP16)},
            py_globals={"MODE": "trunc"},
        )
        assert "pl.cast(MODE, pl.INT8, mode='trunc')" in out


class TestRenderFreeValue:
    """``render_free_value`` — the single answer to "can this value be written as source?"."""

    @pytest.mark.parametrize(
        "value, expected",
        [
            (7, "7"),
            (1.5, "1.5"),
            (True, "True"),
            (None, "None"),
            ("trunc", "'trunc'"),
            (pl.INT8, "pl.INT8"),
            (pl.FP32, "pl.FP32"),
            (pl.Mem.Vec, "pl.Mem.Vec"),
            (pl.PadValue.zero, "pl.PadValue.zero"),
            (pl.NZ, "pl.TensorLayout.NZ"),
            ([1, 64], "[1, 64]"),
            ((1, 64), "(1, 64)"),
            ([[1, 2], [3, 4]], "[[1, 2], [3, 4]]"),
            ([pl.INT8, pl.FP32], "[pl.INT8, pl.FP32]"),
            # Non-finite floats: ast.unparse writes evaluable expressions, not the
            # bare names inf / nan, so a fill or padding value bound to one folds
            # like any other float.
            (float("inf"), "1e309"),
            (float("-inf"), "-1e309"),
        ],
    )
    def test_renders_to_evaluable_source(self, value, expected):
        rendered = render_free_value(value)
        assert rendered is not None
        assert ast.unparse(rendered) == expected

    @pytest.mark.parametrize(
        "value, expected",
        [
            (pl.INT8, pl.INT8),
            (pl.Mem.Vec, pl.Mem.Vec),
            (pl.NZ, pl.NZ),
            ([1, 64], [1, 64]),
            (float("inf"), float("inf")),
            (float("-inf"), float("-inf")),
        ],
    )
    def test_rendered_source_evaluates_back_to_the_value(self, value, expected):
        """The rendered text is only useful if ``pl`` can evaluate it back."""
        rendered = render_free_value(value)
        assert rendered is not None
        assert eval(ast.unparse(rendered), {"pl": pl}) == expected  # noqa: S307

    @pytest.mark.parametrize(
        "value",
        [object(), pl.Tensor, pl.load, [1, object()], {"a": 1}],
        ids=["opaque", "class", "function", "list-with-opaque", "dict"],
    )
    def test_declines_values_with_no_source_form(self, value):
        """Declining is the safe answer: the name survives and the parser reports it."""
        assert render_free_value(value) is None

    @pytest.mark.parametrize("enum_type", [pld.ReduceOp, pld.NotifyOp, pld.WaitCmp, pld.AtomicType])
    def test_distributed_enum_members_round_trip(self, enum_type):
        # AtomicType is shared with pl; its existing canonical spelling stays stable.
        prefix = "pl" if enum_type is pld.AtomicType else "pld"
        for member in enum_type:
            rendered = render_free_value(member)
            assert rendered is not None
            source = ast.unparse(rendered)
            assert source == f"{prefix}.{enum_type.__name__}.{member.name}"
            assert eval(source, {"pl": pl, "pld": pld}) is member  # noqa: S307

    def test_nan_renders_as_a_nan_producing_expression(self):
        """NaN has no literal, but ast.unparse still writes something evaluable."""
        rendered = render_free_value(float("nan"))
        assert rendered is not None
        assert math.isnan(eval(ast.unparse(rendered), {"__builtins__": {}}))  # noqa: S307


# ---------------------------------------------------------------------------
# Specializer (source generation)
# ---------------------------------------------------------------------------


class TestSpecializer:
    @pytest.mark.parametrize("expression", ["math.nan", "math.inf", "-math.inf", "m.inf"])
    @pytest.mark.parametrize("dtype", [DataType.FP16, DataType.BF16])
    def test_nonfinite_jit_literal_preserves_operand_dtype(self, expression, dtype):
        """A raw math constant must infer the same dtype before and after JIT."""
        ctx = _make_ctx(
            func_name="kernel",
            source=f"def kernel(a: pl.Tensor):\n    result = pl.add(a, {expression})\n    return result\n",
            func_type="opaque",
            param_names=["a"],
            tensor_meta={"a": TensorMeta((1, 16), dtype)},
            auto_scope=False,
        )
        ctx.py_globals = {"math": math, "m": math}
        program = pl.parse(specialize("Nonfinite", [ctx]))
        assert isinstance(program, ir.Program)
        func = program.get_function("kernel")
        assert func is not None and isinstance(func.body, ir.SeqStmts)
        binding = func.body.stmts[0]
        assert isinstance(binding, ir.AssignStmt) and isinstance(binding.value, ir.Call)
        constant = binding.value.args[1]
        assert isinstance(constant, ir.ConstFloat) and constant.dtype == dtype
        assert isinstance(binding.value.type, ir.TensorType) and binding.value.type.dtype == dtype
        ir.assert_structural_equal(program, pl.parse(python_print(program, format=False)))

    @pytest.mark.parametrize("expression", ["math.nan", "math.inf", "-math.inf"])
    @pytest.mark.parametrize("keyword", [False, True])
    def test_nonfinite_jit_full_accepts_python_number(self, expression, keyword):
        """Lossless specialized values must reach full's Python-number slot as numbers."""
        value_arg = f"value={expression}" if keyword else expression
        ctx = _make_ctx(
            func_name="kernel",
            source=f"def kernel():\n    result = pl.full([1, 16], pl.FP32, {value_arg})\n    return result\n",
            func_type="opaque",
            auto_scope=False,
        )
        ctx.py_globals = {"math": math}
        program = pl.parse(specialize("Nonfinite", [ctx]))
        assert isinstance(program, ir.Program)
        func = program.get_function("kernel")
        assert func is not None and isinstance(func.body, ir.SeqStmts)
        binding = func.body.stmts[0]
        assert isinstance(binding, ir.AssignStmt) and isinstance(binding.value, ir.Call)
        constant = binding.value.args[1]
        assert isinstance(constant, ir.ConstFloat)
        if expression == "math.nan":
            assert math.isnan(constant.value)
        else:
            assert constant.value == (-math.inf if expression.startswith("-") else math.inf)
        ir.assert_structural_equal(program, pl.parse(python_print(program, format=False)))

    def test_nonfinite_math_module_is_shadowed_by_runtime_parameter(self):
        ctx = _make_ctx(
            func_name="kernel",
            source="def kernel(math: pl.Tensor):\n    return pl.add(math, math.inf)\n",
            param_names=["math"],
            tensor_meta={"math": TensorMeta((32, 32), DataType.FP32)},
            auto_scope=False,
        )
        ctx.py_globals = {"math": math}
        generated = specialize("Shadowed", [ctx])
        assert "math.inf" in generated

    @pytest.mark.parametrize(
        "expression, expected_bits",
        [
            ("math.nan", "7ff8000000000000"),
            ("math.inf", "7ff0000000000000"),
            ("-math.inf", "fff0000000000000"),
            ("m.inf", "7ff0000000000000"),
        ],
    )
    def test_nonfinite_jit_constants(self, expression, expected_bits):
        ctx = _make_ctx(
            func_name="kernel",
            source=(
                "def kernel(a: pl.Tensor):\n"
                f"    result = pl.add(a, pl.const({expression}, pl.FP32))\n"
                "    return result\n"
            ),
            param_names=["a"],
            tensor_meta={"a": TensorMeta((32, 32), DataType.FP32)},
            auto_scope=False,
        )
        ctx.py_globals = {"math": math, "m": math}
        generated = specialize("Nonfinite", [ctx])
        program = pl.parse(generated)
        assert isinstance(program, ir.Program)
        assert expected_bits in python_print(program, format=False)

    def _specialize_simple(
        self,
        func_source: str,
        param_names: list[str],
        tensor_meta: dict[str, TensorMeta],
        func_type: str = "orchestration",
        dep_names: list[str] | None = None,
        auto_scope: bool = True,
    ) -> str:
        ctx = _make_ctx(
            func_name="kernel",
            source=textwrap.dedent(func_source),
            func_type=func_type,
            param_names=param_names,
            tensor_meta=tensor_meta,
            dep_names=dep_names or [],
            auto_scope=auto_scope,
        )
        return specialize("_TestClass", [ctx])

    def test_folded_distributed_enum_adds_import_without_distributed_params(self):
        ctx = _make_ctx(
            func_name="kernel",
            source="def kernel():\n    pld.tensor.allreduce(data, signal, op=REDUCE_OP)\n",
            func_type="host",
            param_names=[],
            tensor_meta={},
        )
        ctx.py_globals = {"REDUCE_OP": pld.ReduceOp.Max}
        source = specialize("_TestClass", [ctx])
        assert "import pypto.language.distributed as pld" in source
        assert "op=pld.ReduceOp.Max" in source
        assert "REDUCE_OP" not in source

    def test_generated_has_pl_program(self):
        src = """
            def kernel(a: pl.Tensor, c: pl.Out[pl.Tensor]):
                return c
        """
        out = self._specialize_simple(
            src,
            ["a", "c"],
            {
                "a": TensorMeta((128, 128), DataType.FP32),
                "c": TensorMeta((128, 128), DataType.FP32),
            },
        )
        assert "@pl.program" in out
        assert "class _TestClass" in out

    def test_generated_has_pl_function(self):
        src = """
            def kernel(a: pl.Tensor, c: pl.Out[pl.Tensor]):
                return c
        """
        out = self._specialize_simple(
            src,
            ["a", "c"],
            {
                "a": TensorMeta((128, 128), DataType.FP32),
                "c": TensorMeta((128, 128), DataType.FP32),
            },
        )
        assert "@pl.function" in out

    def test_tensor_annotation_filled(self):
        src = """
            def kernel(a: pl.Tensor, c: pl.Out[pl.Tensor]):
                return c
        """
        out = self._specialize_simple(
            src,
            ["a", "c"],
            {
                "a": TensorMeta((64, 32), DataType.FP16),
                "c": TensorMeta((64, 32), DataType.FP16),
            },
        )
        assert "pl.Tensor[[64, 32], pl.FP16]" in out

    def test_out_annotation_filled(self):
        src = """
            def kernel(a: pl.Tensor, c: pl.Out[pl.Tensor]):
                return c
        """
        out = self._specialize_simple(
            src,
            ["a", "c"],
            {
                "a": TensorMeta((64, 32), DataType.FP16),
                "c": TensorMeta((64, 32), DataType.FP16),
            },
        )
        assert "pl.Out[pl.Tensor[[64, 32], pl.FP16]]" in out

    def test_inout_annotation_filled(self):
        """pl.InOut[...] on an orchestration entry round-trips into the
        generated @pl.function source. Regression: the InOut wrapper used to be
        dropped in _classify_params, so the param was emitted bare and downstream
        codegen raised 'Parameter <name> missing type annotation'."""
        src = """
            def kernel(a: pl.Tensor, c: pl.InOut[pl.Tensor]):
                return c
        """
        out = self._specialize_simple(
            src,
            ["a", "c"],
            {
                "a": TensorMeta((64, 32), DataType.FP16),
                "c": TensorMeta((64, 32), DataType.FP16),
            },
        )
        assert "pl.InOut[pl.Tensor[[64, 32], pl.FP16]]" in out

    def test_dynvar_emitted_at_module_level(self):
        src = """
            def kernel(a: pl.Tensor, c: pl.Out[pl.Tensor]):
                M = pl.dynamic("M")
                a.bind_dynamic(0, M)
                c.bind_dynamic(0, M)
                return c
        """
        # DynDim entries inside tensor_meta.shape replace the previous
        # parallel dynamic_dims / dynvar_bindings tables.
        m_dim = DynDim(name="M", literal="M", static_bound=256)
        ctx = _make_ctx(
            func_name="kernel",
            source=textwrap.dedent(src),
            func_type="orchestration",
            param_names=["a", "c"],
            tensor_meta={
                "a": TensorMeta((m_dim, 128), DataType.FP32),
                "c": TensorMeta((m_dim, 128), DataType.FP32),
            },
        )
        out = specialize("_Dyn", [ctx])
        # DynVar declaration should appear before the class
        class_pos = out.index("class _Dyn")
        dv_pos = out.index('pl.dynamic("M")')
        assert dv_pos < class_pos

    def test_bind_dynamic_removed_from_body(self):
        src = """
            def kernel(a: pl.Tensor, c: pl.Out[pl.Tensor]):
                M = pl.dynamic("M")
                a.bind_dynamic(0, M)
                return c
        """
        out = self._specialize_simple(
            src,
            ["a", "c"],
            {
                "a": TensorMeta((128, 128), DataType.FP32),
                "c": TensorMeta((128, 128), DataType.FP32),
            },
        )
        assert "bind_dynamic" not in out

    def test_shape_constants_inlined(self):
        src = """
            def kernel(a: pl.Tensor, c: pl.Out[pl.Tensor]):
                M, N = a.shape
                return c
        """
        out = self._specialize_simple(
            src,
            ["a", "c"],
            {
                "a": TensorMeta((32, 16), DataType.FP32),
                "c": TensorMeta((32, 16), DataType.FP32),
            },
        )
        # Static dims are inlined — M, N assignments suppressed
        assert "M = 32" not in out
        assert "N = 16" not in out
        assert "a.shape" not in out

    def test_import_line_present(self):
        src = """
            def kernel(a: pl.Tensor):
                return a
        """
        out = self._specialize_simple(
            src,
            ["a"],
            {"a": TensorMeta((8,), DataType.FP32)},
        )
        assert "import pypto.language as pl" in out
        # pld import is only emitted when a DistributedTensor param is present.
        assert "import pypto.language.distributed" not in out

    def test_distributed_tensor_annotation_filled(self):
        src = """
            def kernel(a: pld.DistributedTensor):
                return a
        """
        out = self._specialize_simple(
            src,
            ["a"],
            {"a": TensorMeta((256,), DataType.INT8)},
        )
        assert "pld.DistributedTensor[[256], pl.INT8]" in out
        assert "import pypto.language.distributed as pld" in out

    def test_distributed_tensor_subscripted_annotation_specialized(self):
        """Subscripted pld.DistributedTensor annotations round-trip with concrete
        shape/dtype from TensorMeta — same plumbing as pl.Tensor, only the head
        type changes."""
        src = """
            def kernel(recv_x: pld.DistributedTensor[[256], pl.INT8]):
                return recv_x
        """
        out = self._specialize_simple(
            src,
            ["recv_x"],
            {"recv_x": TensorMeta((256,), DataType.INT8)},
        )
        assert "recv_x: pld.DistributedTensor[[256], pl.INT8]" in out
        # The plain Tensor head must not leak through when the annotation is
        # specifically DistributedTensor.
        assert "recv_x: pl.Tensor" not in out

    def test_mixed_tensor_and_distributed_tensor(self):
        """A function mixing pl.Tensor and pld.DistributedTensor params emits
        both head types and triggers the pld import."""
        src = """
            def kernel(indices: pl.Tensor, recv_x: pld.DistributedTensor):
                return indices
        """
        out = self._specialize_simple(
            src,
            ["indices", "recv_x"],
            {
                "indices": TensorMeta((128,), DataType.INT32),
                "recv_x": TensorMeta((256,), DataType.INT8),
            },
        )
        assert "indices: pl.Tensor[[128], pl.INT32]" in out
        assert "recv_x: pld.DistributedTensor[[256], pl.INT8]" in out
        assert "import pypto.language.distributed as pld" in out

    def test_distributed_tensor_return_annotation(self):
        """Return-type inference must preserve the distributed head — a function
        returning a pld.DistributedTensor must annotate the return as
        ``pld.DistributedTensor[...]``, not ``pl.Tensor[...]`` (the two kinds
        have distinct IR ObjectKind, so a leaked head type would be a real
        type-system bug)."""
        src = """
            def kernel(recv_x: pld.DistributedTensor):
                return recv_x
        """
        out = self._specialize_simple(
            src,
            ["recv_x"],
            {"recv_x": TensorMeta((256,), DataType.INT8)},
        )
        assert "-> pld.DistributedTensor[[256], pl.INT8]" in out
        assert "-> pl.Tensor" not in out

    def test_distributed_tensor_tuple_return_annotation(self):
        """Multi-return: the tuple element keeps the distributed head when the
        returned name is a pld.DistributedTensor param."""
        src = """
            def kernel(a: pl.Tensor, recv_x: pld.DistributedTensor):
                return a, recv_x
        """
        out = self._specialize_simple(
            src,
            ["a", "recv_x"],
            {
                "a": TensorMeta((128,), DataType.FP32),
                "recv_x": TensorMeta((256,), DataType.INT8),
            },
        )
        assert "-> tuple[pl.Tensor[[128], pl.FP32], pld.DistributedTensor[[256], pl.INT8]]" in out

    def test_incore_decorator_generated(self):
        src = """
            def kernel(a: pl.Tensor, c: pl.Out[pl.Tensor]):
                return c
        """
        out = self._specialize_simple(
            src,
            ["a", "c"],
            {
                "a": TensorMeta((16, 16), DataType.FP32),
                "c": TensorMeta((16, 16), DataType.FP32),
            },
            func_type="incore",
        )
        assert "pl.FunctionType.InCore" in out

    def test_jit_host_emits_host_orchestrator_decorator(self):
        """@pl.jit.host generates a HOST Orchestrator @pl.function decorator —
        matching the canonical spelling in tests/st/distributed/test_l3_allreduce.py.
        ``type=`` is omitted (defaults to FunctionType.Opaque, which is correct
        for a HOST orchestrator)."""
        # Use ``def kernel(...)`` so _specialize_simple's hard-coded
        # func_name="kernel" matches; the function-body shape is what we're
        # testing, not the name.
        src = """
            def kernel(inputs: pld.DistributedTensor,
                       outputs: pl.Out[pld.DistributedTensor]):
                return outputs
        """
        out = self._specialize_simple(
            src,
            ["inputs", "outputs"],
            {
                "inputs": TensorMeta((2, 1, 256), DataType.FP32),
                "outputs": TensorMeta((2, 1, 256), DataType.FP32),
            },
            func_type="host",
        )
        assert "@pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)" in out
        # A host entry must NOT emit a plain Orchestration decorator — that
        # would lose the HOST level and the role= attribute, leaving the
        # generated source indistinguishable from a chip orchestrator.
        assert "@pl.function(type=pl.FunctionType.Orchestration)" not in out

    def test_jit_host_with_orchestration_dep(self):
        """A host orchestrator calling a chip orchestration dep emits both
        decorators in the generated source. The host body's
        ``chip_orch(args, device=r)`` call is rewritten to
        ``self.chip_orch(args, device=r)``; ``device=`` is preserved as a
        keyword for the parser to recognise as the orchestration-dispatch
        kwarg."""
        host_src = textwrap.dedent("""
            def host_orch(inputs: pl.Tensor, outputs: pl.Out[pl.Tensor]):
                for r in pl.range(2):
                    chip_orch(inputs, outputs, device=r)
                return outputs
        """)
        chip_src = textwrap.dedent("""
            def chip_orch(a: pl.Tensor, c: pl.Out[pl.Tensor]):
                return c
        """)
        chip_ctx = _make_ctx(
            func_name="chip_orch",
            source=chip_src,
            func_type="orchestration",
            param_names=["a", "c"],
            tensor_meta={
                "a": TensorMeta((1, 256), DataType.FP32),
                "c": TensorMeta((1, 256), DataType.FP32),
            },
        )
        host_ctx = _make_ctx(
            func_name="host_orch",
            source=host_src,
            func_type="host",
            param_names=["inputs", "outputs"],
            tensor_meta={
                "inputs": TensorMeta((2, 1, 256), DataType.FP32),
                "outputs": TensorMeta((2, 1, 256), DataType.FP32),
            },
            dep_names=["chip_orch"],
        )
        out = specialize("_HostProgram", [chip_ctx, host_ctx])
        assert "@pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)" in out
        assert "@pl.function(type=pl.FunctionType.Orchestration)" in out
        assert "self.chip_orch(inputs, outputs, device=r)" in out

    def test_orchestration_entry_emits_auto_scope_false(self):
        """auto_scope=False on an Orchestration entry emits
        ``@pl.function(type=..., auto_scope=False)`` so the body can place
        runtime scopes by hand."""
        src = """
            def kernel(a: pl.Tensor, c: pl.Out[pl.Tensor]):
                return c
        """
        out = self._specialize_simple(
            src,
            ["a", "c"],
            {
                "a": TensorMeta((128, 128), DataType.FP32),
                "c": TensorMeta((128, 128), DataType.FP32),
            },
            auto_scope=False,
        )
        assert "@pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)" in out

    def test_orchestration_entry_default_omits_auto_scope(self):
        """The default (auto_scope=True) emits no auto_scope= kwarg."""
        src = """
            def kernel(a: pl.Tensor, c: pl.Out[pl.Tensor]):
                return c
        """
        out = self._specialize_simple(
            src,
            ["a", "c"],
            {
                "a": TensorMeta((128, 128), DataType.FP32),
                "c": TensorMeta((128, 128), DataType.FP32),
            },
        )
        assert "auto_scope" not in out

    def test_host_entry_emits_auto_scope_false(self):
        """auto_scope=False on a HOST orchestrator augments the HOST
        Orchestrator decorator rather than replacing it."""
        src = """
            def kernel(inputs: pld.DistributedTensor,
                       outputs: pl.Out[pld.DistributedTensor]):
                return outputs
        """
        out = self._specialize_simple(
            src,
            ["inputs", "outputs"],
            {
                "inputs": TensorMeta((2, 1, 256), DataType.FP32),
                "outputs": TensorMeta((2, 1, 256), DataType.FP32),
            },
            func_type="host",
            auto_scope=False,
        )
        assert "@pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator, auto_scope=False)" in out

    def test_inline_dep_emits_auto_scope_false(self):
        """auto_scope=False on an inline sub-function emits
        ``@pl.function(type=pl.FunctionType.Inline, auto_scope=False)`` so its
        body can place runtime scopes by hand (#1733)."""
        src = """
            def kernel(a: pl.Tensor, c: pl.Tensor):
                return c
        """
        out = self._specialize_simple(
            src,
            ["a", "c"],
            {
                "a": TensorMeta((128, 128), DataType.FP32),
                "c": TensorMeta((128, 128), DataType.FP32),
            },
            func_type="inline",
            auto_scope=False,
        )
        assert "@pl.function(type=pl.FunctionType.Inline, auto_scope=False)" in out

    def test_inline_dep_default_omits_auto_scope(self):
        """The default (auto_scope=True) inline decorator emits no auto_scope= kwarg."""
        src = """
            def kernel(a: pl.Tensor, c: pl.Tensor):
                return c
        """
        out = self._specialize_simple(
            src,
            ["a", "c"],
            {
                "a": TensorMeta((128, 128), DataType.FP32),
                "c": TensorMeta((128, 128), DataType.FP32),
            },
            func_type="inline",
        )
        assert "auto_scope" not in out


# ---------------------------------------------------------------------------
# Integration: specialize → parseable by pl.parse()
# ---------------------------------------------------------------------------


class TestSpecializerIntegration:
    """Verify that specializer output can be parsed by pl.parse()."""

    def test_single_func_parseable(self):
        src = textwrap.dedent("""
            def add_kernel(a: pl.Tensor, b: pl.Tensor, c: pl.Out[pl.Tensor]):
                with pl.at(level=pl.Level.CORE_GROUP):
                    M, N = a.shape
                    tile_a = pl.load(a, [0, 0], [M, N])
                    tile_b = pl.load(b, [0, 0], [M, N])
                    tile_c = pl.add(tile_a, tile_b)
                    pl.store(tile_c, [0, 0], c)
                return c
        """)

        ctx = _make_ctx(
            func_name="add_kernel",
            source=src,
            func_type="orchestration",
            param_names=["a", "b", "c"],
            tensor_meta={
                "a": TensorMeta((128, 128), DataType.FP32),
                "b": TensorMeta((128, 128), DataType.FP32),
                "c": TensorMeta((128, 128), DataType.FP32),
            },
        )
        generated = specialize("_JitAddKernel", [ctx])
        prog = pl.parse(generated)

        assert isinstance(prog, ir.Program)

    def test_single_func_structural_equal_to_equivalent_program(self):
        """Generated JIT program should be structurally equal to a hand-written @pl.program."""

        # Hand-written equivalent
        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.Orchestration)
            def add_kernel(
                self,
                a: pl.Tensor[[128, 128], pl.FP32],
                b: pl.Tensor[[128, 128], pl.FP32],
                c: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
            ) -> pl.Tensor[[128, 128], pl.FP32]:
                with pl.at(level=pl.Level.CORE_GROUP):
                    tile_a = pl.load(a, [0, 0], [128, 128])
                    tile_b = pl.load(b, [0, 0], [128, 128])
                    tile_c = pl.add(tile_a, tile_b)
                    pl.store(tile_c, [0, 0], c)
                return c

        src = textwrap.dedent("""
            def add_kernel(a: pl.Tensor, b: pl.Tensor, c: pl.Out[pl.Tensor]):
                with pl.at(level=pl.Level.CORE_GROUP):
                    M, N = a.shape
                    tile_a = pl.load(a, [0, 0], [M, N])
                    tile_b = pl.load(b, [0, 0], [M, N])
                    tile_c = pl.add(tile_a, tile_b)
                    pl.store(tile_c, [0, 0], c)
                return c
        """)

        ctx = _make_ctx(
            func_name="add_kernel",
            source=src,
            func_type="orchestration",
            param_names=["a", "b", "c"],
            tensor_meta={
                "a": TensorMeta((128, 128), DataType.FP32),
                "b": TensorMeta((128, 128), DataType.FP32),
                "c": TensorMeta((128, 128), DataType.FP32),
            },
        )
        generated_src = specialize("add_kernel", [ctx])
        got = pl.parse(generated_src)

        ir.assert_structural_equal(got, Expected)

    def test_inline_dep_with_hand_scope_parseable(self):
        """An auto_scope=False entry calling an auto_scope=False inline dep whose
        body hand-places ``with pl.scope()`` specializes to parseable source —
        the parser accepts hand AUTO scopes in both functions (#1733)."""
        entry_src = textwrap.dedent("""
            def entry(a: pl.Tensor, c: pl.Out[pl.Tensor]):
                with pl.scope():
                    c = inline_fn(a, c)
                return c
        """)
        inline_src = textwrap.dedent("""
            def inline_fn(a: pl.Tensor, c: pl.Tensor):
                with pl.scope():
                    c = pl.add(a, c)
                return c
        """)
        meta = {
            "a": TensorMeta((128, 128), DataType.FP32),
            "c": TensorMeta((128, 128), DataType.FP32),
        }
        inline_ctx = _make_ctx(
            func_name="inline_fn",
            source=inline_src,
            func_type="inline",
            param_names=["a", "c"],
            tensor_meta=meta,
            auto_scope=False,
        )
        entry_ctx = _make_ctx(
            func_name="entry",
            source=entry_src,
            func_type="orchestration",
            param_names=["a", "c"],
            tensor_meta=meta,
            dep_names=["inline_fn"],
            auto_scope=False,
        )
        out = specialize("_InlineHandScope", [inline_ctx, entry_ctx])
        assert "@pl.function(type=pl.FunctionType.Inline, auto_scope=False)" in out
        assert "@pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)" in out
        prog = pl.parse(out)
        assert isinstance(prog, ir.Program)


# ---------------------------------------------------------------------------
# TestVariableRebinding
# ---------------------------------------------------------------------------


class TestVariableRebinding:
    """Tests for alpha-renaming of variable rebindings in BodyTransformer."""

    def _transform(self, src: str, tensor_meta: dict | None = None) -> str:
        src = textwrap.dedent(src)
        tree = ast.parse(src)
        func_def = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef))
        param_names = [arg.arg for arg in func_def.args.args]
        all_defined = {
            node.id
            for node in ast.walk(func_def)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
        }
        transformer = BodyTransformer(
            tensor_meta=tensor_meta or {},
            dep_names=set(),
            param_names=param_names,
            initial_used_names=all_defined,
        )
        new_body = []
        for stmt in func_def.body:
            result = transformer.visit(stmt)
            if result is None:
                continue
            if isinstance(result, list):
                new_body.extend(result)
            else:
                new_body.append(result)
        new_func = ast.FunctionDef(
            name="f",
            args=func_def.args,
            body=new_body or [ast.Pass()],
            decorator_list=[],
            returns=None,
            lineno=1,
            col_offset=0,
        )
        ast.fix_missing_locations(new_func)
        return ast.unparse(new_func)

    @pytest.mark.parametrize("cond", [True, False])
    @pytest.mark.parametrize("repeat_then, repeat_else", [(True, False), (False, True), (True, True)])
    def test_tuple_rebinding_runtime_branch_exit(self, cond, repeat_then, repeat_else):
        # A branch's second unpack must reach the post-if use on either path.
        then_rebind = "x, y = b, a" if repeat_then else "pass"
        else_rebind = "x, y = a, b" if repeat_else else "pass"
        source = f"""
            def f(a, b, cond):
                if cond:
                    x, y = a, b
                    {then_rebind}
                else:
                    x, y = b, a
                    {else_rebind}
                return x, y
        """
        namespace: dict[str, Any] = {}
        exec(self._transform(source), namespace)
        expected = ((2, 1) if repeat_then else (1, 2)) if cond else ((1, 2) if repeat_else else (2, 1))
        assert namespace["f"](1, 2, cond) == expected

    def test_conflicting_branch_tensor_metadata_stays_unknown(self):
        source = """
            def f(a, b, cond):
                x, y = [a, b]
                if cond:
                    x, y = [b, a]
                else:
                    x, y = [a, b]
                return x.shape, x.dtype
        """
        transformed = self._transform(
            source,
            {
                "a": TensorMeta((64, 32), DataType.FP32),
                "b": TensorMeta((16, 8), DataType.BF16),
            },
        )
        assert "return (x.shape, x.dtype)" in transformed

    @pytest.mark.parametrize("loop", ["for i in pl.range(trips):", "while i < trips:"])
    @pytest.mark.parametrize("trips", [0, 2])
    @pytest.mark.parametrize("flag", [False, True])
    @pytest.mark.parametrize("early_exit", [False, True])
    def test_loop_exit_keeps_unknown_tensor_metadata(self, loop, trips, flag, early_exit):
        setup = "pass" if early_exit else "if flag:\n    y, z = a, a"
        body = "if flag:\n    y, z = a, a\n    break\n" if early_exit else ""
        source = (
            "def f(a, b, flag, trips):\n"
            "    y, z = b, b\n"
            + textwrap.indent(setup, "    ")
            + "\n    i = 0\n    "
            + loop
            + "\n"
            + textwrap.indent(body + "y, z = b, b\ni = i + 1", "        ")
            + "\n    return y.shape, y.dtype\n"
        )
        transformed = self._transform(
            source,
            {"a": TensorMeta((64, 32), DataType.FP32), "b": TensorMeta((16, 8), DataType.BF16)},
        )
        namespace: dict[str, Any] = {"pl": SimpleNamespace(range=range, FP32="fp32", BF16="bf16")}
        exec(transformed, namespace)
        a = SimpleNamespace(shape=(64, 32), dtype="fp32")
        b = SimpleNamespace(shape=(16, 8), dtype="bf16")
        expected = a if flag and (bool(trips) if early_exit else not trips) else b
        assert namespace["f"](a, b, flag, trips) == (expected.shape, expected.dtype)

    @pytest.mark.parametrize("shape_write", ["n = a.shape[0]", "n, m = a.shape"])
    def test_invariant_shape_loop_retains_unroll_bound(self, shape_write):
        source = f"""
            def f(a):
                n = a.shape[0]
                for i in pl.range(2):
                    {shape_write}
                    for j in pl.unroll(n):
                        use(j)
        """
        transformed = self._transform(source, {"a": TensorMeta((64, 32), DataType.FP32)})
        assert "pl.unroll(64)" in transformed

    @pytest.mark.parametrize("dead_condition", ["False", "True == False", "not True"])
    @pytest.mark.parametrize("wrapper", ["if cond:", "for i in pl.range(2):", "while cond:"])
    def test_dead_shape_write_does_not_materialize_bound(self, dead_condition, wrapper):
        source = f"""
            def f(a, cond):
                n = a.shape[0]
                {wrapper}
                    if {dead_condition}:
                        n, unused = 1, 2
                for j in pl.unroll(n):
                    use(j)
        """
        transformed = self._transform(source, {"a": TensorMeta((64, 32), DataType.FP32)})
        assert "pl.unroll(64)" in transformed

    @pytest.mark.parametrize("cond", [True, False])
    def test_nested_runtime_branch_publishes_latest_tuple(self, cond):
        source = """
            def f(a, b, cond):
                if cond:
                    if cond:
                        x, y = a, b
                        x, y = b, a
                    else:
                        x, y = a, b
                else:
                    x, y = a, b
                return x, y
        """
        namespace: dict[str, Any] = {}
        exec(self._transform(source), namespace)
        assert namespace["f"](1, 2, cond) == ((2, 1) if cond else (1, 2))

    @pytest.mark.parametrize("cond", [True, False])
    def test_shape_and_runtime_branch_values_join(self, cond):
        source = """
            def f(a, cond):
                if cond:
                    n = a.shape[0]
                else:
                    n, unused = 3, 4
                return n
        """
        namespace: dict[str, Any] = {}
        exec(self._transform(source, {"a": TensorMeta((64, 32), DataType.FP32)}), namespace)
        assert namespace["f"](None, cond) == (64 if cond else 3)

    @pytest.mark.parametrize("cond", [True, False])
    def test_pending_branch_value_survives_unrelated_if(self, cond):
        source = """
            def f(cond):
                if cond:
                    x, y = 1, 2
                    x, y = y, x
                else:
                    x, y = 3, 4
                if cond:
                    z = 5
                else:
                    z = 6
                return x, y, z
        """
        namespace: dict[str, Any] = {}
        exec(self._transform(source), namespace)
        assert namespace["f"](cond) == ((2, 1, 5) if cond else (3, 4, 6))

    @pytest.mark.parametrize("shape_write", ["n = a.shape[0]", "n, m = a.shape"])
    def test_shape_write_replaces_pending_branch_value(self, shape_write):
        source = f"""
            def f(a, cond):
                if cond:
                    n, m = 1, 2
                    n, m = m, n
                else:
                    n, m = 3, 4
                {shape_write}
                return n
        """
        namespace: dict[str, Any] = {}
        exec(self._transform(source, {"a": TensorMeta((64, 32), DataType.FP32)}), namespace)
        assert namespace["f"](None, True) == 64
        assert namespace["f"](None, False) == 64

    @pytest.mark.parametrize("read", ["return x.shape[0]", "n = x.shape[0]; return n"])
    def test_branch_shape_subscript_reads_latest_binding(self, read):
        source = f"""
            def f(a, b, cond):
                if cond:
                    x, y = a, b
                    x, y = b, a
                else:
                    x, y = a, b
                {read}
        """
        transformed = self._transform(
            source,
            {"a": TensorMeta((64, 32), DataType.FP32), "b": TensorMeta((16, 8), DataType.FP32)},
        )
        namespace: dict[str, Any] = {
            "pl": SimpleNamespace(tensor=SimpleNamespace(dim=lambda tensor, index: tensor.shape[index]))
        }
        exec(transformed, namespace)
        a, b = SimpleNamespace(shape=(64, 32)), SimpleNamespace(shape=(16, 8))
        assert namespace["f"](a, b, True) == 16
        assert namespace["f"](a, b, False) == 64

    @pytest.mark.parametrize("cond", [False, True])
    @pytest.mark.parametrize("trips", [0, 2])
    def test_branch_join_survives_zero_trip_overwrite(self, cond, trips):
        source = """
            def f(cond, trips):
                if cond:
                    x, y = 1, 2
                    x, y = y, x
                else:
                    x, y = 3, 4
                for i in range(trips):
                    x, y = 5, 6
                return x, y
        """
        namespace: dict[str, Any] = {}
        exec(self._transform(source), namespace)
        assert namespace["f"](cond, trips) == ((5, 6) if trips else ((2, 1) if cond else (3, 4)))

    @pytest.mark.parametrize("cond", [False, True])
    @pytest.mark.parametrize("nested", [False, True])
    def test_single_arm_keeps_latest_binding_after_guard(self, cond, nested):
        assignment = "x, y = b, a"
        if nested:
            assignment = (
                "if cond:\n                        x, y = a, b\n"
                "                    else:\n                        x, y = b, a"
            )
        source = f"""
            def f(a, b, cond):
                if cond:
                    return a, b
                else:
                    x, y = a, b
                    {assignment}
                return x, y
        """
        namespace: dict[str, Any] = {}
        exec(self._transform(source), namespace)
        assert namespace["f"](1, 2, cond) == ((1, 2) if cond else (2, 1))

    def test_single_arm_shape_survives_guard_return(self):
        source = """
            def f(a, cond):
                if cond:
                    return 0
                else:
                    n = a.shape[0]
                return n
        """
        namespace: dict[str, Any] = {}
        exec(self._transform(source, {"a": TensorMeta((64, 32), DataType.FP32)}), namespace)
        assert namespace["f"](None, False) == 64

    @pytest.mark.parametrize("inner", [False, True])
    def test_single_arm_preserves_pending_nested_join(self, inner):
        source = """
            def f(a, b, cond, inner):
                if cond:
                    return a, b
                else:
                    if inner:
                        x, y = a, b
                        x, y = b, a
                    else:
                        x, y = a, b
                return x, y
        """
        namespace: dict[str, Any] = {}
        exec(self._transform(source), namespace)
        assert namespace["f"](1, 2, False, inner) == ((2, 1) if inner else (1, 2))

    @pytest.mark.parametrize("tombstone", [False, True])
    def test_nested_branch_metadata_uses_current_value(self, tombstone):
        source = """
            def f(a, b, cond1, cond2):
                if cond1:
                    if cond2:
                        x, y = a, b
                        x, y = b, a
                    else:
                        x, y = a, b
                else:
                    x = a
                return x.dtype
        """
        if tombstone:
            source = """
                def f(a, b, cond1, cond2):
                    if cond1:
                        x, y = a, b
                        x, y = a, b
                    else:
                        x = a
                        if cond2:
                            x = b
                    return x.dtype
            """
        transformed = self._transform(
            source,
            {"a": TensorMeta((64, 32), DataType.FP32), "b": TensorMeta((64, 32), DataType.BF16)},
        )
        assert "pl.FP32" not in transformed
        namespace: dict[str, Any] = {}
        exec(transformed, namespace)
        a, b = SimpleNamespace(dtype="fp32"), SimpleNamespace(dtype="bf16")
        assert namespace["f"](a, b, not tombstone, True) == "bf16"

    @pytest.mark.parametrize("cond", [False, True])
    def test_shape_condition_scan_respects_prior_live_write(self, cond):
        source = """
            def f(a, cond):
                n = a.shape[0]
                if cond:
                    n, unused = 3, 2
                    if n == 64:
                        n, unused = 1, 2
                return n
        """
        namespace: dict[str, Any] = {}
        exec(self._transform(source, {"a": TensorMeta((64, 32), DataType.FP32)}), namespace)
        assert namespace["f"](None, cond) == (3 if cond else 64)

    @pytest.mark.parametrize("trips", [0, 2])
    def test_shape_condition_scan_does_not_assume_later_loop_iterations(self, trips):
        source = """
            def f(a, trips):
                n, m = a.shape
                for i in range(trips):
                    if n == 64:
                        m, unused = 3, 4
                    else:
                        m, unused = 5, 6
                    n, unused = 3, 4
                return n, m
        """
        namespace: dict[str, Any] = {}
        exec(self._transform(source, {"a": TensorMeta((64, 32), DataType.FP32)}), namespace)
        assert namespace["f"](None, trips) == ((3, 5) if trips else (64, 32))

    @pytest.mark.parametrize("limit, expected", [(0, (2, 0)), (5, (5, 3))])
    def test_natural_while_nested_updates_and_zero_trip(self, limit, expected):
        # The folded starting row must also be available when neither loop runs.
        src = """
            def f(a, limit):
                row = a.shape[0]
                count = 0
                while row < limit:
                    tick()
                    end = row + 1
                    while row < end:
                        tick()
                        row = row + 1
                        count = count + 1
                return row, count
        """
        # Bound execution even if a regression drops either counter update.
        namespace: dict = {"tick": iter(range(10)).__next__}
        exec(self._transform(src, {"a": TensorMeta((2,), DataType.FP32)}), namespace)
        assert namespace["f"](None, limit) == expected

    @pytest.mark.parametrize(
        "flag, trips, expected", [(True, 0, (1, 2)), (True, 1, (3, 1)), (False, 2, (4, 5))]
    )
    def test_natural_while_unpack_updates_both_carried_values(self, flag, trips, expected):
        src = """
            def f(flag, trips):
                if flag:
                    x = 1
                    y = 2
                else:
                    x = 3
                    y = 4
                while trips > 0:
                    tick()
                    x, y = y + 1, x
                    trips = trips - 1
                return x, y
        """
        namespace: dict = {"tick": iter(range(2)).__next__}
        exec(self._transform(src), namespace)
        assert namespace["f"](flag, trips) == expected

    @pytest.mark.parametrize("trips, expected", [(0, 2), (2, 8)])
    def test_natural_while_nested_for_writes_folded_value(self, trips, expected):
        src = """
            def f(a, trips):
                total = a.shape[0]
                while trips > 0:
                    tick()
                    for i in range(2):
                        increment = i + 1
                        total = total + increment
                    trips = trips - 1
                return total
        """
        namespace: dict = {"tick": iter(range(2)).__next__}
        exec(self._transform(src, {"a": TensorMeta((2,), DataType.FP32)}), namespace)
        assert namespace["f"](None, trips) == expected

    def test_single_assignment_unchanged(self):
        src = """
            def f(a):
                x = pl.load(a)
        """
        out = self._transform(src, tensor_meta={"a": TensorMeta((64,), DataType.FP32)})
        assert "x =" in out
        assert "x_v1" not in out

    def test_tuple_rebinding_reads_rhs_before_updating_targets(self):
        src = """
            def f(x):
                one = x
                one = one - x
                power, one = helper(one)
                one, power = power + one, one
                return one, power
        """
        calls = []

        def helper(value):
            calls.append(value)
            return value + 2, value + 1

        namespace = {"helper": helper}
        exec(self._transform(src), namespace)
        assert namespace["f"](8) == (3, 1)
        assert calls == [0]

    def test_tuple_unpack_list_rhs_preserves_and_invalidates_tensor_meta(self):
        src = """
            def f(a, b, flag):
                x, y = [a, b]
                first_shapes = (x.shape, y.shape)
                a, b = [b, a]
                swapped_dtypes = (a.dtype, b.dtype)
                same = a
                if flag:
                    same, other = [a, b]
                same_shape = same.shape
                changed = a
                if flag:
                    changed, other = [b, a]
                return first_shapes, swapped_dtypes, same_shape, changed.shape
        """
        out = self._transform(
            src,
            tensor_meta={
                "a": TensorMeta((64, 32), DataType.FP32),
                "b": TensorMeta((16, 8), DataType.BF16),
            },
        )
        assert "first_shapes = ((64, 32), (16, 8))" in out
        assert "swapped_dtypes = (pl.BF16, pl.FP32)" in out
        assert "same_shape = (16, 8)" in out
        assert "changed.shape" in out

    def test_tuple_unpack_nested_targets_and_rhs(self):
        src = """
            def f(a, b, c):
                (x, y), z = ([a, b], c)
                first = (x.shape, y.shape, z.shape)
                (x, y), z = (z, x), y
                return first, (x.dtype, y.dtype, z.dtype)
        """
        out = self._transform(
            src,
            tensor_meta={
                "a": TensorMeta((64, 32), DataType.FP32),
                "b": TensorMeta((16, 8), DataType.FP16),
                "c": TensorMeta((4,), DataType.BF16),
            },
        )
        assert "first = ((64, 32), (16, 8), (4,))" in out
        assert "return (first, (pl.BF16, pl.FP32, pl.FP16))" in out

    @pytest.mark.parametrize("assignment", ["a, b = b, a", "[a, b] = [b, a]", "(a,), b = (b,), a"])
    @pytest.mark.parametrize("repeats", [128, 256])
    def test_unpack_metadata_work_scales_with_rhs(self, assignment, repeats):
        class CountedRenames(dict):
            lookups = 0

            def get(self, key, default=None):
                self.lookups += 1
                return super().get(key, default)

        # Every swap creates historical tensor aliases. Resolving the next
        # two-name RHS must not revisit all of them. Count metadata-validity
        # lookups rather than asserting a machine-dependent time limit.
        transformer = BodyTransformer(
            tensor_meta={
                "a": TensorMeta((64, 32), DataType.FP32),
                "b": TensorMeta((16, 8), DataType.BF16),
            },
            dep_names=set(),
            param_names=["a", "b"],
        )
        renames = CountedRenames()
        transformer._var_renames = renames
        source = "def f(a, b):\n" + f"    {assignment}\n" * repeats
        source += "    return a, b, a.shape, b.shape, a.dtype, b.dtype\n"
        function = _parse_func(source)
        function.body = transformer.transform_body(function.body)
        namespace = {"pl": pl}
        exec(ast.unparse(ast.fix_missing_locations(function)), namespace)
        assert namespace["f"](1, 3) == (1, 3, (64, 32), (16, 8), pl.FP32, pl.BF16)
        assert renames.lookups < 32 * repeats

    def test_folded_shape_if_else_tuple_yield_preserves_values(self):
        source = textwrap.dedent("""
            def f(a: pl.Tensor, cond: pl.Scalar[pl.BOOL]) -> tuple[pl.Scalar[pl.INDEX], pl.Scalar[pl.INDEX]]:
                M, N = a.shape
                if cond:
                    M, N = pl.yield_(N, M)
                else:
                    M, N = pl.yield_(M, N)
                return M, N
        """)
        ctx = _make_ctx(
            "f",
            source,
            param_names=["a", "cond"],
            tensor_meta={"a": TensorMeta((64, 32), DataType.FP32)},
        )
        specialized = specialize("FoldedYield", [ctx])
        program = passes.convert_to_ssa()(pl.parse_program(specialized))
        rendered = python_print(program)
        assert "FREE_VAR" not in rendered
        assert "pl._dump.yield_(32, 64," in rendered
        assert "pl._dump.yield_(64, 32," in rendered
        assert "return M__rv_v0, N__rv_v0" in rendered

    @pytest.mark.parametrize("cond, expected", [(True, 1), (False, 64)])
    def test_folded_shape_conditional_tuple_write_keeps_skipped_path(self, cond, expected):
        src = """
            def f(a, cond):
                n = a.shape[0]
                if cond:
                    n, tmp = 1, 2
                return n
        """
        namespace: dict[str, Any] = {}
        exec(self._transform(src, {"a": TensorMeta((64, 32), DataType.FP32)}), namespace)
        assert namespace["f"](None, cond) == expected

        source = textwrap.dedent("""
            def f(a: pl.Tensor, cond: pl.Scalar[pl.BOOL]) -> pl.Scalar[pl.INDEX]:
                n = a.shape[0]
                if cond:
                    n, tmp = 1, 2
                return n
        """)
        ctx = _make_ctx(
            "f",
            source,
            param_names=["a", "cond"],
            tensor_meta={"a": TensorMeta((64, 32), DataType.FP32)},
        )
        program = passes.convert_to_ssa()(pl.parse_program(specialize("FoldedIfWrite", [ctx])))
        assert "FREE_VAR" not in python_print(program)

    @pytest.mark.parametrize("trips, expected", [(0, 64), (3, 3)])
    def test_folded_shape_for_loop_tuple_write_keeps_zero_trip_path(self, trips, expected):
        src = """
            def f(a, trips):
                n = a.shape[0]
                for i in range(trips):
                    n, tmp = i + 1, 2
                return n
        """
        namespace: dict[str, Any] = {}
        exec(self._transform(src, {"a": TensorMeta((64, 32), DataType.FP32)}), namespace)
        assert namespace["f"](None, trips) == expected

        source = textwrap.dedent("""
            def f(a: pl.Tensor, trips: pl.Scalar[pl.INDEX]) -> pl.Scalar[pl.INDEX]:
                n = a.shape[0]
                for i in pl.range(0, trips, 1):
                    n, tmp = i + 1, 2
                return n
        """)
        ctx = _make_ctx(
            "f",
            source,
            param_names=["a", "trips"],
            tensor_meta={"a": TensorMeta((64, 32), DataType.FP32)},
        )
        program = passes.convert_to_ssa()(pl.parse_program(specialize("FoldedForWrite", [ctx])))
        assert "FREE_VAR" not in python_print(program)

    @pytest.mark.parametrize("cond, expected", [(True, 96), (False, 3)])
    def test_if_branch_local_folded_shape_does_not_leak_to_else_unpack(self, cond, expected):
        src = """
            def f(a, cond):
                if cond:
                    M, N = a.shape
                    x = M + N
                else:
                    M, N = 1, 2
                    x = M + N
                return x
        """
        namespace: dict[str, Any] = {}
        exec(self._transform(src, {"a": TensorMeta((64, 32), DataType.FP32)}), namespace)
        assert namespace["f"](None, cond) == expected

    def test_for_sibling_loop_folded_shape_does_not_leak_to_fresh_unpack(self):
        src = """
            def f(a):
                total = 0
                for _ in range(1):
                    M, N = a.shape
                    total = total + M + N
                for i in range(2):
                    M, N = i, 2
                    total = total + M + N
                return total
        """
        namespace: dict[str, Any] = {}
        exec(self._transform(src, {"a": TensorMeta((64, 32), DataType.FP32)}), namespace)
        assert namespace["f"](None) == 96 + (0 + 2) + (1 + 2)

    def test_chained_assignment_keeps_rhs_snapshot(self):
        """Chains evaluate once and do not read stale inlined or renamed targets."""
        src = """
            def f(a):
                total = 32
                total = half = total = observe(total // 2)
                saved = total + half
                total = total + 1
                total = half = observe(a.shape[1])
                width = a.shape[1]
                with scope():
                    width = other = observe(width // 2)
                return saved, total, half, width, other
        """
        transformed = self._transform(src, tensor_meta={"a": TensorMeta((1, 128), DataType.FP32)})
        calls = []

        def observe(value):
            calls.append(value)
            return value

        namespace: dict = {"observe": observe, "scope": nullcontext}
        exec(transformed, namespace)
        assert namespace["f"](None) == (32, 128, 128, 64, 64)
        assert calls == [16, 128, 64]
        assert all(
            len(node.targets) == 1
            for node in ast.walk(ast.parse(transformed))
            if isinstance(node, ast.Assign)
        )

    def test_rebind_generates_fresh_name(self):
        src = """
            def f(a):
                x = a
                x = pl.load(x)
        """
        out = self._transform(src, tensor_meta={"a": TensorMeta((64,), DataType.FP32)})
        assert "x =" in out
        assert "x_v1 =" in out

    def test_rebind_rhs_references_prior_alias(self):
        src = """
            def f(a):
                x = a
                x = pl.load(x)
        """
        out = self._transform(src, tensor_meta={"a": TensorMeta((64,), DataType.FP32)})
        # The RHS of x_v1 = ... should reference the original x, not x_v1
        assert "x_v1 = pl.load(x)" in out

    def test_rebind_multiple_times(self):
        src = """
            def f():
                x = a
                x = b
                x = c
        """
        out = self._transform(src)
        assert "x =" in out
        assert "x_v1 =" in out
        assert "x_v2 =" in out

    def test_later_reads_see_latest_alias(self):
        src = """
            def f(a):
                x = a
                x = pl.mul(x, 2.0)
                y = x
        """
        out = self._transform(src, tensor_meta={"a": TensorMeta((64,), DataType.FP32)})
        # y should be assigned the latest alias x_v1
        assert "y = x_v1" in out

    def test_ann_assign_rebind(self):
        """Annotated assignment rebinding is alpha-renamed."""
        src = """
            def f():
                x = a
                x: int = b
        """
        out = self._transform(src)
        assert "x =" in out
        assert "x_v1:" in out

    def test_rebind_supersedes_shape_inline(self):
        """After a shape-inlined variable is rebound, reads see the new alias."""
        src = """
            def f(a):
                M, N = a.shape
                M = some_call(M)
                y = M
        """
        out = self._transform(src, tensor_meta={"a": TensorMeta((64, 32), DataType.FP32)})
        # M is inlined (static), then M = some_call(...) becomes M_v1 = some_call(64)
        # y = M should resolve to y = M_v1
        assert "y = M_v1" in out

    def test_param_rebind_generates_alias(self):
        """Assigning to a function parameter generates a renamed alias."""
        src = """
            def f(x):
                x = some_call(x)
                y = x
        """
        out = self._transform(src)
        # x is a param, so re-assignment generates x_v1; reads of x after rebinding → x_v1
        assert "x_v1 = some_call(x)" in out
        assert "y = x_v1" in out

    def test_rebound_tensor_shape_reads_current_value(self):
        """Dimension arithmetic after a parameter rebind uses its new tensor."""
        src = """
            def f(src, other):
                before = src.shape[1]
                saved = src
                with scope():
                    src = identity(src)
                    src = saved
                    restored = src.shape
                with scope():
                    src = other
                    nested = src.shape[1]
                src = other
                width = src.shape[1]
                half = width // 2
                rows, cols, tail = src.shape
                whole = src.shape
                dtype = src.dtype
                src: object = src
                annotated = src.shape
                total = src.shape[0] * width
                return before, nested, width, half, total, rows, cols, tail, whole, dtype, annotated, restored
        """
        transformed = self._transform(
            src,
            tensor_meta={
                "src": TensorMeta((1, 128), DataType.FP32),
                "other": TensorMeta((4, 64, 2), DataType.FP16),
            },
        )
        namespace = {
            "pl": SimpleNamespace(
                tensor=SimpleNamespace(dim=lambda tensor, axis: tensor[axis]), FP16=DataType.FP16
            ),
            "scope": nullcontext,
            "identity": lambda tensor: tensor,
        }
        exec(transformed, namespace)
        assert namespace["f"]((1, 128), (4, 64, 2)) == (
            128,
            64,
            64,
            32,
            256,
            4,
            64,
            2,
            (4, 64, 2),
            DataType.FP16,
            (4, 64, 2),
            (1, 128),
        )

    def test_alias_skips_collision(self):
        """Generated alias skips names already defined by the user."""
        src = """
            def f():
                x = a
                x_v1 = b
                x = c
        """
        out = self._transform(src)
        # x_v1 is taken by user, so rebinding of x should skip to x_v2
        assert "x_v2 =" in out
        assert "x_v1 = b" in out

    @pytest.mark.parametrize(
        "context",
        [
            'pl.graph("layer", deps=[ready])',
            "pl.at(level=pl.Level.CORE_GROUP, deps=[ready])",
            "pl.spmd(1, deps=[ready])",
        ],
    )
    def test_scope_capture_uses_the_existing_emitted_binding(self, context):
        out = self._transform(f"""
            def f(seed, latest):
                ready = seed
                ready = latest
                with {context} as ready:
                    work()
                consume(deps=[ready])
        """)
        function = ast.parse(out).body[0]
        assert isinstance(function, ast.FunctionDef)
        assigned, scope, consumer = function.body[1:]
        assert isinstance(assigned, ast.Assign) and isinstance(assigned.targets[0], ast.Name)
        assert isinstance(scope, ast.With) and isinstance(scope.items[0].optional_vars, ast.Name)
        expected = assigned.targets[0].id
        assert scope.items[0].optional_vars.id == expected, out
        call = scope.items[0].context_expr
        assert isinstance(call, ast.Call)
        deps = next(kw.value for kw in call.keywords if kw.arg == "deps")
        assert isinstance(deps, ast.List) and isinstance(deps.elts[0], ast.Name)
        assert deps.elts[0].id == expected, out
        assert isinstance(consumer, ast.Expr) and isinstance(consumer.value, ast.Call)
        deps = next(kw.value for kw in consumer.value.keywords if kw.arg == "deps")
        assert isinstance(deps, ast.List) and isinstance(deps.elts[0], ast.Name)
        assert deps.elts[0].id == expected, out

    def test_if_branch_rebind_not_renamed(self):
        """Assignments inside if branches are not alpha-renamed.

        The Parser handles if-branch variables via leak_vars=True (variables
        are visible after the if), so renaming here would produce an alias
        that only conditionally exists, breaking code after the if.
        """
        src = """
            def f():
                t = a
                if cond:
                    t = b
                y = t
        """
        out = self._transform(src)
        # t inside the if must NOT be renamed — it should remain 't = b'
        assert "t_v1" not in out
        assert "y = t" in out

    def test_if_else_branch_rebind_not_renamed(self):
        """Assignments in both if/else branches are not alpha-renamed."""
        src = """
            def f():
                t = a
                if cond:
                    t = b
                else:
                    t = c
                y = t
        """
        out = self._transform(src)
        assert "t_v1" not in out
        assert "y = t" in out

    def test_parallel_for_rebind_with_bridge(self):
        """Two parallel for loops assigning the same variable get a bridge assignment."""
        src = """
            def f():
                for i in range(n):
                    x = a
                for j in range(m):
                    x = some_op(x)
                y = x
        """
        out = self._transform(src)
        # Bridge assignment inserted before the second loop
        assert "x_v1 = x" in out
        # Both LHS and RHS inside the second loop use x_v1
        assert "x_v1 = some_op(x_v1)" in out
        # Final read uses the latest alias
        assert "y = x_v1" in out

    def test_for_induction_shadows_scalar_alias_and_restores_it(self):
        out = self._transform("""
            def f(seed):
                i = seed
                i = i + 1
                for i in range(i):
                    before_inner(i)
                    for i in range(i):
                        inner(i)
                    after_inner(i)
                after_outer(i)
        """)
        assert "for i in range(i_v1):" in out
        assert "for i in range(i):" in out
        assert "before_inner(i)" in out
        assert "inner(i)" in out
        assert "after_inner(i)" in out
        assert "after_outer(i_v1)" in out

    def test_for_induction_shadows_folded_shape_and_restores_it(self):
        out = self._transform(
            """
            def f(src):
                i = src.shape[0]
                for i in range(i):
                    consume(i)
                after(i)
            """,
            tensor_meta={"src": TensorMeta(shape=(8, 32), dtype=DataType.FP32)},
        )
        assert "for i in range(8):" in out
        assert "consume(i)" in out
        assert "after(8)" in out

    def test_natural_while_preserves_shape_shadowed_by_nested_for(self):
        source = """
            def f(src, trips):
                width = src.shape[0]
                total = 0
                while trips > 0:
                    for width in pl.range(width):
                        total = total + width
                    trips = trips - 1
                for i in pl.unroll(width):
                    consume(i, total)
        """
        out = self._transform(source, tensor_meta={"src": TensorMeta((8, 32), DataType.FP32)})
        assert "for width in pl.range(8):" in out
        assert "total = total + width" in out
        assert "for i in pl.unroll(8):" in out

    @pytest.mark.parametrize("setup", ["", "x = 99; x = x + 1", "x = src.shape[0]"])
    def test_explicit_while_publishes_yield_binding(self, setup):
        source = f"""
            def f(src):
                {setup}
                for (x,) in pl.while_(init_values=(0,)):
                    pl.cond(x < 3)
                    x = pl.yield_(x + 1)
                consume(x)
        """
        out = self._transform(source, tensor_meta={"src": TensorMeta((8, 32), DataType.FP32)})
        assert "pl.cond(x < 3)" in out
        assert "x = pl.yield_(x + 1)" in out
        assert "consume(x)" in out

    def test_explicit_while_distinct_yield_restores_folded_outer_binding(self):
        out = self._transform(
            """
            def f(src):
                x = src.shape[0]
                for (x,) in pl.while_(init_values=(0,)):
                    pl.cond(x < 3)
                    result = pl.yield_(x + 1)
                consume(result, x)
            """,
            tensor_meta={"src": TensorMeta((8, 32), DataType.FP32)},
        )
        assert "pl.cond(x < 3)" in out
        assert "result = pl.yield_(x + 1)" in out
        assert "consume(result, 8)" in out

    def test_conditional_yields_do_not_publish_enclosing_while_carry(self):
        out = self._transform("""
            def f():
                x = 99
                x = x + 1
                for (x,) in pl.while_(init_values=(0,)):
                    pl.cond(x < 3)
                    if x < 1:
                        x = pl.yield_(x + 1)
                    else:
                        x = pl.yield_(x + 2)
                    result = pl.yield_(x)
                consume(x, result)
        """)
        # Branch outputs update the carry inside the loop; only result escapes.
        # Restoring the original spelling x here would read 99 instead of 100.
        assert "consume(x_v1, result)" in out

    @pytest.mark.parametrize(
        ("wrapper", "transparent"),
        [
            ("if condition:", False),
            ("for i in pl.range(2):", False),
            ("while condition:", False),
            ("with pl.at(pl.Level.CORE_GROUP):", False),
            ("with pl.scope():", True),
            ("with pl.manual_scope():", True),
            ("for i in pl.split_aiv(2):", True),
        ],
    )
    def test_loop_yield_ownership_boundaries(self, wrapper, transparent):
        source = f"{wrapper}\n    nested = pl.yield_(1)\nresult = pl.yield_(2)"
        names = BodyTransformer._loop_yield_targets(ast.parse(source).body)
        assert names == ({"nested", "result"} if transparent else {"result"})

    def test_nested_loop_yield_does_not_publish_outer_induction(self):
        out = self._transform("""
            def f(seed):
                x = seed
                x = x + 1
                for x in pl.range(2):
                    for (x,) in pl.while_(init_values=(0,)):
                        pl.cond(x < 3)
                        x = pl.yield_(x + 1)
                consume(x)
        """)
        assert "consume(x_v1)" in out

    def test_parallel_for_simple_rebind(self):
        """Two sibling for loops, each a *fresh* (non-loop-carried) local of the
        same name, receive separate identities without an incoming bridge.

        ``x`` is written before it is read in each loop body, so it is a fresh
        per-loop local — not a carried value.  The renamer must NOT bridge it:
        a bridge ``x_v1 = x`` would read loop ``i``'s local outside loop ``i``.
        A later read still observes the first loop's value if the second loop
        executes zero times, so the exit publishes the latest value as ``x``.
        """
        src = """
            def f():
                for i in range(n):
                    x = a
                for j in range(m):
                    x = b
                y = x
        """
        out = self._transform(src)
        assert "x_v1 = b" in out
        assert "x_v1 = x" not in out  # no read of the sibling's local on entry
        assert "y = x" in out  # deferred exit preserves the zero-trip path

    def test_parallel_for_carried_rebind(self):
        """A genuine carry across sibling loops still gets a bridge.

        Loop ``j`` reads ``acc`` (the value loop ``i`` left) before writing it
        — even though the write ``acc = tmp`` is staged through a temporary and
        is not self-referential.  ``acc`` is upward-exposed, so the renamer must
        bridge it (``acc_v1 = acc``) to thread the carried value across the
        loop boundary.
        """
        src = """
            def f():
                for i in range(n):
                    acc = seed
                for j in range(m):
                    tmp = some_op(acc)
                    acc = tmp
                y = acc
        """
        out = self._transform(src)
        assert "acc_v1 = acc" in out  # carried value bridged across the boundary
        assert "y = acc_v1" in out

    def test_sibling_loops_reuse_inner_local_no_bridge(self):
        """Regression: a loop-local reused across sibling loops is not bridged.

        Mirrors the qwen3 decode attention kernel — per-stage SPMD loops each
        declare a fresh inner index of the same name.  Before the fix the
        renamer emitted a bridge ``row_v1 = row`` that read ``row`` outside its
        defining loop, which ``ConvertToSSA`` rejects with "used outside its
        defining scope".
        """
        src = """
            def f(a, out):
                for gi in pl.spmd(4):
                    for sb in pl.range(2):
                        row = sb * 8
                        out = pl.assemble(out, a, [row, 0])
                for gi in pl.spmd(4):
                    for sb in pl.range(2):
                        row = sb * 8 + 16
                        out = pl.assemble(out, a, [row, 0])
                return out
        """
        out = self._transform(src)
        assert "row_v1 = sb * 8 + 16" in out
        assert "row_v1 = row" not in out  # no read outside the defining loop
        assert "pl.assemble(out, a, [row_v1, 0])" in out

    def test_if_else_branch_rebind(self):
        """The same name assigned in both branches of an if/else is left alone.

        then/else are mutually exclusive sibling scopes — the else-branch can
        never read the then-branch's local, so its assignment is a fresh
        binding, not a rebind.  Aliasing the else-branch to ``vlen_v1`` would
        leave ``vlen_v1`` undefined whenever the then-branch runs.
        """
        src = """
            def f(is_last, a, b):
                if is_last:
                    vlen = a
                else:
                    vlen = b
                use(vlen)
        """
        out = self._transform(src)
        assert "vlen_v1" not in out  # no cross-branch alias
        assert "use(vlen)" in out

    def test_if_branch_local_intra_rebind_kept(self):
        """A branch-local rebound *within* one branch still gets versioned.

        ``x`` is assigned twice inside the same then-branch — a genuine
        straight-line rebind — so the second write is aliased to ``x_v1`` and
        the in-branch read follows it.  Only *cross-branch* reuse is exempt.
        The read is kept inside the branch so ``x`` is defined on every path
        that reaches it.
        """
        src = """
            def f(c):
                if c:
                    x = 1
                    x = 2
                    use(x)
        """
        out = self._transform(src)
        assert "x_v1 = 2" in out  # intra-branch rebind still versioned
        assert "use(x_v1)" in out  # in-branch read follows the rename

    def test_single_for_loop_carried_unchanged(self):
        """A single for loop with loop-carried variable is NOT renamed."""
        src = """
            def f():
                x = init_val
                for i in range(n):
                    x = some_op(x)
                y = x
        """
        out = self._transform(src)
        assert "x_v1" not in out
        assert "y = x" in out


class TestInferReturnType:
    """Coverage for `_infer_return_type` — the JIT specializer's annotation inferer."""

    @staticmethod
    def _meta(shape=(32, 32), dtype=DataType.FP32) -> TensorMeta:
        return TensorMeta(shape=shape, dtype=dtype)

    def test_tuple_return_emits_tuple_annotation(self):
        """`return out0, out1` -> `tuple[T_out0, T_out1]` (issue #1304)."""
        func_def = _parse_func(
            """
            def f(a, out0, out1):
                return out0, out1
            """
        )
        meta = {"a": self._meta(), "out0": self._meta(), "out1": self._meta()}
        ann = _infer_return_type(func_def, meta, ["out0", "out1"])
        assert ann == ("tuple[pl.Tensor[[32, 32], pl.FP32], pl.Tensor[[32, 32], pl.FP32]]")

    def test_tuple_return_with_unknown_element_drops_annotation(self):
        """Tuple returns with non-tensor elements bail to no annotation."""
        func_def = _parse_func(
            """
            def f(a, out):
                return out, a_local
            """
        )
        meta = {"a": self._meta(), "out": self._meta()}
        # `a_local` isn't in tensor_meta — can't infer it.
        assert _infer_return_type(func_def, meta, ["out"]) is None

    @pytest.mark.parametrize("tuple_annotation", ["Tuple", "typing.Tuple"])
    def test_tuple_return_with_typing_annotation_preserves_scalar_element(self, tuple_annotation):
        """Explicit Tuple annotations provide metadata for non-tensor elements."""
        func_def = _parse_func(
            f"""
            def f(out) -> {tuple_annotation}[pl.Tensor, pl.Scalar[pl.TASK_ID]]:
                return out, tid
            """
        )
        meta = {"out": self._meta()}
        ann = _infer_return_type(func_def, meta, ["out"])
        assert ann == "tuple[pl.Tensor[[32, 32], pl.FP32], pl.Scalar[pl.TASK_ID]]"

    def test_explicit_tuple_element_folds_module_constants(self):
        """A local return element uses the explicit annotation; module int
        constants in its shape are folded to literals so the emitted source
        carries concrete extents rather than unresolved names (would otherwise
        parse-fail with ``NameError: name 'BATCH' is not defined``)."""
        func_def = _parse_func(
            """
            def f(out) -> tuple[pl.Tensor[[BATCH, VOCAB], pl.FP32], pl.Tensor]:
                return logits, out
            """
        )
        meta = {"out": self._meta()}
        # `logits` (local) -> folded explicit annotation; `out` -> from meta.
        ann = _infer_return_type(func_def, meta, ["out"], py_globals={"BATCH": 16, "VOCAB": 128})
        assert ann == "tuple[pl.Tensor[[16, 128], pl.FP32], pl.Tensor[[32, 32], pl.FP32]]"

    def test_bare_explicit_tuple_element_drops_annotation(self):
        """A bare (shapeless) explicit element for an un-inferrable local drops the
        whole annotation — the pre-#2016 behavior — instead of emitting an
        incomplete ``pl.Tensor`` the parser rejects (``Incomplete type
        annotation``). Regression for the qwen3 decode host wrapper."""
        func_def = _parse_func(
            """
            def f(out) -> tuple[pl.Tensor, pl.Tensor]:
                return logits, out
            """
        )
        meta = {"out": self._meta()}
        # `logits` is un-inferrable and its explicit element is a bare `pl.Tensor`.
        assert _infer_return_type(func_def, meta, ["out"], py_globals={}) is None

    def test_bare_element_alongside_task_id_keeps_annotation(self):
        """A bare tensor element must NOT drop a sibling TASK_ID's annotation.

        The parser cannot re-derive a TASK_ID from a value (that is why #2016
        added the explicit-annotation copy). So when a bare, un-inferrable
        element sits next to a subscripted one that needs the annotation, keep
        the annotation — the bare element then surfaces as a clear
        ``Incomplete type annotation`` instead of silently stripping the TASK_ID."""
        func_def = _parse_func(
            """
            def f(out) -> tuple[pl.Tensor, pl.Scalar[pl.TASK_ID]]:
                return local_tensor, tid
            """
        )
        meta = {"out": self._meta()}
        # `local_tensor` bare + un-inferrable, `tid` needs its Scalar annotation.
        ann = _infer_return_type(func_def, meta, ["out"])
        assert ann == "tuple[pl.Tensor, pl.Scalar[pl.TASK_ID]]"

    def test_explicit_tuple_element_without_globals_stays_symbolic(self):
        """No ``py_globals`` (or an unknown name) leaves the annotation as-is —
        folding only substitutes names bound to module int/float/bool constants."""
        func_def = _parse_func(
            """
            def f(out) -> tuple[pl.Tensor[[BATCH, 128], pl.FP32], pl.Tensor]:
                return logits, out
            """
        )
        meta = {"out": self._meta()}
        ann = _infer_return_type(func_def, meta, ["out"])
        assert ann == "tuple[pl.Tensor[[BATCH, 128], pl.FP32], pl.Tensor[[32, 32], pl.FP32]]"

    @pytest.mark.parametrize("return_expr", ["tid", "0", "tid + 1"])
    def test_scalar_return_annotation_preserved_for_any_expression(self, return_expr):
        """Explicit scalar returns do not require a TensorMeta-backed name."""
        func_def = _parse_func(
            f"""
            def f() -> pl.Scalar[pl.TASK_ID]:
                return {return_expr}
            """
        )
        assert _infer_return_type(func_def, {}, []) == "pl.Scalar[pl.TASK_ID]"

    @pytest.mark.parametrize(
        "signature, body", [("", "return"), ("", "return None"), (" -> None", "..."), (" -> 'None'", "...")]
    )
    def test_void_return_skips_legacy_out_fallback(self, signature, body):
        func_def = _parse_func(f"def f(out){signature}: {body}")
        assert _infer_return_type(func_def, {"out": self._meta()}, ["out"]) is None

    def test_return_call_drops_annotation(self):
        """`return f(...)` can't be inferred — caller may have multi-return."""
        func_def = _parse_func(
            """
            def f(a, out):
                return inline_call(a, out)
            """
        )
        meta = {"a": self._meta(), "out": self._meta()}
        assert _infer_return_type(func_def, meta, ["out"]) is None

    def test_bare_tensor_param_return_inferred(self):
        """Bare `pl.Tensor` returns (no `pl.Out`) — issue #1304 deprecation case."""
        func_def = _parse_func(
            """
            def f(a, out):
                return out
            """
        )
        meta = {"a": self._meta(), "out": self._meta()}
        # No out_params at all (bare pl.Tensor params).
        ann = _infer_return_type(func_def, meta, [])
        assert ann == "pl.Tensor[[32, 32], pl.FP32]"


class TestSpecializerExternReturnTypes:
    """Extern declarations keep complete types without changing ordinary DSL inference."""

    @staticmethod
    def _specialize(
        annotation: str, body: str = "...", func_type: str = "extern", one_output: bool = False
    ) -> str:
        params = "y: pl.Out[pl.Tensor]" if one_output else "y: pl.Out[pl.Tensor], z: pl.Out[pl.Tensor]"
        ctx = _make_ctx(
            source=f"def kernel({params}){annotation}:\n    {body}",
            func_type=func_type,
            param_names=["y"] if one_output else ["y", "z"],
            tensor_meta={
                "y": TensorMeta((16, 16), DataType.INT8),
                "z": TensorMeta((16, 1), DataType.FP32),
            },
        )
        ctx.external_core_type = "aiv"
        ctx.external_aiv_source = "kernel.cpp"
        ctx.py_globals = {"Tuple": vars(typing)["Tuple"], "typing": typing, "pl": pl}
        return Specializer("Generated", [ctx]).specialize()

    @pytest.mark.parametrize("tuple_name", ["tuple", "Tuple", "typing.Tuple"])
    def test_complete_tuple_preserves_output_order(self, tuple_name):
        source = self._specialize(
            f" -> {tuple_name}[pl.Tensor[[16, 16], pl.INT8], pl.Tensor[[16, 1], pl.FP32]]"
        )
        assert "-> tuple[pl.Tensor[[16, 16], pl.INT8], pl.Tensor[[16, 1], pl.FP32]]:" in source

    def test_reordered_outputs_are_rejected(self):
        # A signature-only declaration has no return-to-parameter mapping. The
        # consumer metadata and runtime aliases must agree on parameter order.
        with pytest.raises(ValueError, match="result 0 must match output parameter 'y'"):
            self._specialize(" -> tuple[pl.Tensor[[16, 1], pl.FP32], pl.Tensor[[16, 16], pl.INT8]]")

    def test_partial_output_return_is_rejected(self):
        with pytest.raises(ValueError, match="1 results for 2 Out/InOut"):
            self._specialize(" -> pl.Tensor[[16, 1], pl.FP32]")

    @pytest.mark.parametrize("shape, dtype", [("[32, 16]", "INT8"), ("[16, 16]", "FP32")])
    def test_incompatible_single_output_type_is_rejected(self, shape, dtype):
        with pytest.raises(ValueError, match="result 0 must match output parameter 'y'"):
            self._specialize(f" -> pl.Tensor[{shape}, pl.{dtype}]", one_output=True)

    def test_nested_tuple_value_is_not_flattened(self):
        with pytest.raises(ValueError, match="single tuple-valued result"):
            self._specialize(" -> tuple[pl.Tuple[pl.Tensor[[16, 16], pl.INT8]]]")

    @pytest.mark.parametrize("constructor", [False, True])
    def test_dynamic_inout_and_out_keep_parameter_order(self, constructor):
        ctx = _make_ctx(
            source="""
                def kernel(y: pl.InOut[pl.Tensor], z: pl.Out[pl.Tensor]) -> tuple[
                    pl.Tensor[[ROWS, 16], pl.INT8], pl.Tensor[[ROWS, 1], pl.FP32]
                ]: ...
            """,
            func_type="extern",
            param_names=["y", "z"],
            tensor_meta={
                "y": TensorMeta((DynDim("ROWS", "rows", 16), 16), DataType.INT8),
                "z": TensorMeta((DynDim("ROWS", "rows", 16), 1), DataType.FP32),
            },
        )
        ctx.external_core_type = "aiv"
        ctx.external_aiv_source = "kernel.cpp"
        if constructor:
            ctx.source = ctx.source.replace(
                "pl.Tensor[[ROWS, 16], pl.INT8]", "pl.Tensor([ROWS, 16], pl.INT8)"
            )
            ctx.source = ctx.source.replace("pl.Tensor[[ROWS, 1], pl.FP32]", "pl.Tensor([ROWS, 1], pl.FP32)")
        # The emitted dynamic label must not fold to the unrelated global.
        ctx.py_globals = {"ROWS": pl.dynamic("rows"), "rows": 128}
        source = Specializer("Generated", [ctx]).specialize()
        assert "-> tuple[pl.Tensor[[rows, 16], pl.INT8], pl.Tensor[[rows, 1], pl.FP32]]:" in source

    def test_single_tuple_value_is_not_flattened_into_results(self):
        with pytest.raises(ValueError, match="single tuple-valued result"):
            self._specialize(" -> pl.Tuple[pl.Tensor[[16, 16], pl.INT8], pl.Tensor[[16, 1], pl.FP32]]")

    @pytest.mark.parametrize("elements", ["", "pl.Tensor([16, 16], pl.INT8), pl.Tensor([16, 1], pl.FP32)"])
    def test_legacy_tuple_constructor_is_not_inferred_as_tensor(self, elements):
        with pytest.raises(ValueError, match="single tuple-valued result"):
            self._specialize(f" -> 'pl.Tuple([{elements}])'")

    @pytest.mark.parametrize("annotation", ["", " -> pl.Tensor", " -> typing.Tuple"])
    @pytest.mark.parametrize("one_output", [False, True])
    def test_legacy_output_inference(self, annotation, one_output):
        source = self._specialize(annotation, one_output=one_output)
        if one_output:
            assert "-> pl.Tensor[[16, 16], pl.INT8]:" in source
        else:
            # The public legacy value remains y. The declaration now also
            # returns z internally so callers can materialize its writeback.
            assert "-> tuple[pl.Tensor[[16, 16], pl.INT8], pl.Tensor[[16, 1], pl.FP32]]:" in source
            assert "'external_return_params': [y, z]" in source

    @pytest.mark.parametrize(
        "annotation",
        [
            " -> tuple[pl.Tensor, pl.Tensor]",
            " -> tuple[pl.Tensor[[16, 16], pl.INT8], pl.Tensor]",
        ],
    )
    def test_incomplete_tuple_still_uses_return_statement(self, annotation):
        source = self._specialize(annotation, body="return y, z")
        assert "-> tuple[pl.Tensor[[16, 16], pl.INT8], pl.Tensor[[16, 1], pl.FP32]]:" in source

    def test_ordinary_dsl_return_still_uses_runtime_metadata(self):
        # An ordinary DSL function specializes its body and return from the
        # actual call metadata, even when a static annotation says otherwise.
        source = self._specialize(" -> pl.Tensor[[32, 32], pl.FP32]", body="return y", func_type="incore")
        assert "-> pl.Tensor[[16, 16], pl.INT8]:" in source


class TestSpecializerInlineDeprecation:
    """`@pl.jit.inline` should emit bare `pl.Tensor[...]` and warn on `pl.Out`."""

    def _spec(self, ctx_args: dict) -> str:
        ctx = _make_ctx(**ctx_args)
        return Specializer("Generated", [ctx]).specialize()

    def test_inline_strips_pl_out_and_warns(self):
        """Inline helpers with pl.Out -> bare pl.Tensor + DeprecationWarning."""
        src = """
            def util(a: pl.Tensor, out: pl.Out[pl.Tensor]):
                return out
        """
        meta = {
            "a": TensorMeta(shape=(32, 32), dtype=DataType.FP32),
            "out": TensorMeta(shape=(32, 32), dtype=DataType.FP32),
        }
        with pytest.warns(DeprecationWarning, match="Direction annotations are deprecated"):
            out = self._spec(
                {
                    "func_name": "util",
                    "source": src,
                    "func_type": "inline",
                    "param_names": ["a", "out"],
                    "tensor_meta": meta,
                }
            )
        # Generated source must use bare pl.Tensor[...] for `out`, not pl.Out[...].
        assert "out: pl.Tensor[[32, 32], pl.FP32]" in out
        assert "pl.Out[pl.Tensor[[32, 32], pl.FP32]]" not in out

    def test_inline_with_bare_tensor_no_warning(self):
        """Bare `pl.Tensor` inline params don't trigger the deprecation warning."""
        src = """
            def util(a: pl.Tensor, out: pl.Tensor):
                return out
        """
        meta = {
            "a": TensorMeta(shape=(32, 32), dtype=DataType.FP32),
            "out": TensorMeta(shape=(32, 32), dtype=DataType.FP32),
        }
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self._spec(
                {
                    "func_name": "util",
                    "source": src,
                    "func_type": "inline",
                    "param_names": ["a", "out"],
                    "tensor_meta": meta,
                }
            )
        assert not any(issubclass(w.category, DeprecationWarning) for w in caught)

    def test_orchestration_keeps_pl_out(self):
        """Non-inline functions keep `pl.Out[...]` annotations untouched."""
        src = """
            def util(a: pl.Tensor, out: pl.Out[pl.Tensor]):
                return out
        """
        meta = {
            "a": TensorMeta(shape=(32, 32), dtype=DataType.FP32),
            "out": TensorMeta(shape=(32, 32), dtype=DataType.FP32),
        }
        out = self._spec(
            {
                "func_name": "util",
                "source": src,
                "func_type": "orchestration",
                "param_names": ["a", "out"],
                "tensor_meta": meta,
            }
        )
        assert "pl.Out[pl.Tensor[[32, 32], pl.FP32]]" in out


class TestSpecializerSourceMap:
    """specialize() builds a generated→original line map (issue #1612).

    The map covers each function's signature line plus its body statements. The
    signature entry is what lets an annotation-level parse error (e.g. a
    rejected layout) report against the user's file instead of the generated
    source, so these tests assert on the two kinds separately.
    """

    #: Original file line of the ``def`` in each fixture below: the source
    #: starts at the decorator (``orig_start_line``) with ``def`` one line down.
    _DEF_LINE = 101

    def _meta(self) -> TensorMeta:
        return TensorMeta(shape=(32, 32), dtype=DataType.FP32)

    def test_maps_statements_to_original_file_lines(self):
        # Source as inspect.getsourcelines would return it: first line is the
        # decorator, so body statements sit at dedented lines 3, 4, 5.
        src = textwrap.dedent(
            """
            @pl.jit
            def kernel(a: pl.Tensor, out: pl.Out[pl.Tensor]):
                t = pl.load(a, [0, 0], [32, 32])
                pl.store(t, [0, 0], out)
                return out
            """
        ).strip("\n")
        ctx = _make_ctx(
            func_name="kernel",
            source=src,
            param_names=["a", "out"],
            tensor_meta={"a": self._meta(), "out": self._meta()},
        )
        # Pretend the kernel's first source line lives at line 100 of a real file.
        ctx.orig_file = "/real/kernel.py"
        ctx.orig_start_line = 100

        spec = Specializer("Gen", [ctx])
        spec.specialize()
        source_map = spec.source_map

        # Exact multiset: the signature line at column 0 (so annotation errors
        # land in the user's file) plus dedented body lines 3,4,5 +
        # (orig_start_line - 1), each indented one level inside the function.
        assert sorted(source_map.values()) == [
            ("/real/kernel.py", self._DEF_LINE, 0),
            ("/real/kernel.py", 102, 4),
            ("/real/kernel.py", 103, 4),
            ("/real/kernel.py", 104, 4),
        ]

    def test_no_real_file_yields_empty_map(self):
        """Without on-disk source (orig_file=None), no mapping is produced."""
        src = textwrap.dedent(
            """
            def kernel(a: pl.Tensor, out: pl.Out[pl.Tensor]):
                return out
            """
        ).strip("\n")
        ctx = _make_ctx(
            func_name="kernel",
            source=src,
            param_names=["a", "out"],
            tensor_meta={"a": self._meta(), "out": self._meta()},
        )
        # orig_file defaults to None.
        spec = Specializer("Gen", [ctx])
        spec.specialize()
        assert spec.source_map == {}

    def test_synthesized_statements_are_not_mapped(self):
        """Synthesized statements must be skipped, not mis-mapped to the def line.

        ``ast.fix_missing_locations`` backfills a synthesized statement's missing
        lineno with the function's ``lineno=1``, which (without the pre-fix
        capture) would map it to the kernel's decorator line. Here the whole body
        deletes (``K = a.shape[1]`` is inlined), collapsing to a synthesized
        ``pass`` that must produce no mapping at all. See issue #1612.
        """
        src = textwrap.dedent(
            """
            @pl.jit
            def kernel(a: pl.Tensor, out: pl.Out[pl.Tensor]):
                K = a.shape[1]
            """
        ).strip("\n")
        ctx = _make_ctx(
            func_name="kernel",
            source=src,
            param_names=["a", "out"],
            tensor_meta={"a": self._meta(), "out": self._meta()},
        )
        ctx.orig_file = "/real/kernel.py"
        ctx.orig_start_line = 100

        spec = Specializer("Gen", [ctx])
        spec.specialize()
        # The body collapses to a synthesized `pass`; it must not be mapped, and
        # in particular must not point at the decorator line (100). Only the
        # signature line remains.
        assert list(spec.source_map.values()) == [("/real/kernel.py", self._DEF_LINE, 0)]


# ---------------------------------------------------------------------------
# Array-typed parameter annotations (e.g. pl.Array[N, pl.TASK_ID])
# ---------------------------------------------------------------------------


class TestArrayParamAnnotation:
    """A param that is neither a tensor nor a scalar — a fixed-size on-core
    ``pl.Array[N, dtype]`` (the TaskId-array dependency-threading idiom) — must
    round-trip through specialization with its annotation rendered.

    Before the fix, ``_build_params`` emitted such params *bare* (just the name).
    The generated ``@pl.function`` source then failed PyPTO parsing with
    ``ParserTypeError: Parameter '<name>' missing type annotation``.
    """

    def _specialize_with_globals(
        self,
        func_source: str,
        param_names: list[str],
        tensor_meta: dict[str, TensorMeta],
        py_globals: dict,
        func_type: str = "orchestration",
    ) -> str:
        ctx = SpecializeContext(
            func_name="kernel",
            source=textwrap.dedent(func_source),
            func_type=func_type,
            level=None,
            param_names=param_names,
            tensor_meta=tensor_meta,
            scalar_dtypes={},
            py_globals=py_globals,
        )
        return specialize("_TestClass", [ctx])

    # --- _build_params plumbing (unit) --------------------------------------

    def test_build_params_renders_extra_ann(self):
        """extra_anns entries are emitted as ``name: <annotation>``."""
        ctx = _make_ctx(
            param_names=["a", "tids"],
            tensor_meta={"a": TensorMeta((4, 4), DataType.FP32)},
        )
        spec = Specializer("_T", [ctx])
        params = spec._build_params(
            all_param_names=["a", "tids"],
            out_params=[],
            inout_params=[],
            tensor_params=["a"],
            scalar_dtype_strs={},
            distributed_params=set(),
            ctx=ctx,
            extra_anns={"tids": "pl.Array[4, pl.TASK_ID]"},
        )
        assert "tids: pl.Array[4, pl.TASK_ID]" in params

    def test_build_params_without_extra_ann_stays_bare(self):
        """A non-tensor, non-scalar param with no extra_anns is emitted bare —
        documents the pre-fix behaviour that broke PyPTO parsing."""
        ctx = _make_ctx(
            param_names=["a", "tids"],
            tensor_meta={"a": TensorMeta((4, 4), DataType.FP32)},
        )
        spec = Specializer("_T", [ctx])
        params = spec._build_params(
            all_param_names=["a", "tids"],
            out_params=[],
            inout_params=[],
            tensor_params=["a"],
            scalar_dtype_strs={},
            distributed_params=set(),
            ctx=ctx,
            extra_anns=None,
        )
        assert "tids" in params  # bare, unannotated

    # --- end-to-end rendering through specialize() --------------------------

    def test_task_id_array_param_rendered(self):
        """``tids: pl.Array[N, pl.TASK_ID]`` renders with N folded to its value."""
        N = 4
        src = """
            def kernel(a: pl.Tensor, tids: pl.Array[N, pl.TASK_ID], out: pl.Out[pl.Tensor]):
                return out
        """
        out = self._specialize_with_globals(
            src,
            ["a", "tids", "out"],
            {
                "a": TensorMeta((16, 16), DataType.FP32),
                "out": TensorMeta((16, 16), DataType.FP32),
            },
            py_globals={"pl": pl, "N": N},
        )
        assert "tids: pl.Array[4, pl.TASK_ID]" in out

    def test_array_param_literal_extent(self):
        """A literal extent (no closure constant) renders unchanged."""
        src = """
            def kernel(a: pl.Tensor, tids: pl.Array[3, pl.TASK_ID], out: pl.Out[pl.Tensor]):
                return out
        """
        out = self._specialize_with_globals(
            src,
            ["a", "tids", "out"],
            {
                "a": TensorMeta((8, 8), DataType.FP32),
                "out": TensorMeta((8, 8), DataType.FP32),
            },
            py_globals={"pl": pl},
        )
        assert "tids: pl.Array[3, pl.TASK_ID]" in out

    def test_array_param_non_task_id_dtype(self):
        """The rendering generalises to any Array dtype, not just TASK_ID."""
        src = """
            def kernel(a: pl.Tensor, route: pl.Array[8, pl.INT32], out: pl.Out[pl.Tensor]):
                return out
        """
        out = self._specialize_with_globals(
            src,
            ["a", "route", "out"],
            {
                "a": TensorMeta((8, 8), DataType.FP32),
                "out": TensorMeta((8, 8), DataType.FP32),
            },
            py_globals={"pl": pl},
        )
        assert "route: pl.Array[8, pl.INT32]" in out

    def test_array_param_bf16_dtype_renders_pl_constant(self):
        """Regression: a dtype whose enum ``str`` diverges from its DSL constant
        (``BF16`` → enum str ``bfloat16``) must render as the real ``pl.BF16``,
        not ``pl.BFLOAT16`` (which does not exist on ``pl`` and would make the
        generated source fail at import)."""
        src = """
            def kernel(a: pl.Tensor, buf: pl.Array[4, pl.BF16], out: pl.Out[pl.Tensor]):
                return out
        """
        out = self._specialize_with_globals(
            src,
            ["a", "buf", "out"],
            {
                "a": TensorMeta((8, 8), DataType.FP32),
                "out": TensorMeta((8, 8), DataType.FP32),
            },
            py_globals={"pl": pl},
        )
        assert "buf: pl.Array[4, pl.BF16]" in out
        assert "BFLOAT16" not in out

    @pytest.mark.parametrize("shadowed", [False, True])
    def test_array_with_module_alias_and_dtype_constant(self, shadowed):
        """Original aliases work whether canonical ``pl`` is absent or shadowed."""
        src = """
            def kernel(buf: p.Array[4, DTYPE]):
                return buf
        """
        namespace: dict[str, Any] = {"p": pl, "DTYPE": pl.BF16}
        if shadowed:
            namespace["pl"] = object()
        out = self._specialize_with_globals(src, ["buf"], {}, py_globals=namespace)
        assert "buf: pl.Array[4, pl.BF16]" in out

    def test_annotation_evaluation_respects_original_pl_binding(self):
        """Canonical rendering must not make an invalid original annotation valid."""
        src = """
            def kernel(buf: pl.Array[4, DTYPE]):
                return buf
        """
        out = self._specialize_with_globals(
            src,
            ["buf"],
            {},
            py_globals={"p": pl, "pl": object(), "DTYPE": pl.BF16},
        )
        assert "def kernel(self, buf):" in out

    def test_generated_source_is_parseable(self):
        """The generated source is syntactically valid Python and carries no
        bare (unannotated) parameter — the concrete regression guard."""
        N = 5
        src = """
            def kernel(a: pl.Tensor, tids: pl.Array[N, pl.TASK_ID], out: pl.Out[pl.Tensor]):
                return out
        """
        out = self._specialize_with_globals(
            src,
            ["a", "tids", "out"],
            {
                "a": TensorMeta((16, 16), DataType.FP32),
                "out": TensorMeta((16, 16), DataType.FP32),
            },
            py_globals={"pl": pl, "N": N},
        )
        ast.parse(out)  # must be valid Python
        # The param must be annotated, never emitted bare as ", tids,".
        assert "tids: pl.Array[5, pl.TASK_ID]" in out
        assert ", tids," not in out and ", tids)" not in out

    def test_unevaluable_annotation_stays_bare_without_crash(self):
        """An annotation that cannot be evaluated (unknown name, not in globals)
        is best-effort skipped — the specializer must not raise."""
        src = """
            def kernel(a: pl.Tensor, weird: SomeUndefinedType, out: pl.Out[pl.Tensor]):
                return out
        """
        # No exception expected; `weird` simply stays bare.
        out = self._specialize_with_globals(
            src,
            ["a", "weird", "out"],
            {
                "a": TensorMeta((8, 8), DataType.FP32),
                "out": TensorMeta((8, 8), DataType.FP32),
            },
            py_globals={"pl": pl},
        )
        assert "pl.Array" not in out  # not misclassified as an Array

    def test_annotation_eval_excludes_builtins(self):
        """The annotation-eval namespace strips Python builtins: an annotation
        that depends on one (here ``len``) cannot evaluate, so it is silently
        skipped (stays bare) rather than executed at specialization time."""
        src = """
            def kernel(a: pl.Tensor, x: pl.Array[len([0, 0, 0, 0]), pl.TASK_ID], out: pl.Out[pl.Tensor]):
                return out
        """
        out = self._specialize_with_globals(
            src,
            ["a", "x", "out"],
            {
                "a": TensorMeta((8, 8), DataType.FP32),
                "out": TensorMeta((8, 8), DataType.FP32),
            },
            py_globals={"pl": pl},
        )
        # `len(...)` is unavailable without builtins -> eval fails -> no Array
        # annotation is emitted for `x` (best-effort, no execution, no crash).
        assert "x: pl.Array" not in out


def _annotation_function(
    func: Any, annotations: dict[str, Any], annotation_globals: dict[str, Any] | None = None
) -> types.FunctionType:
    """Clone annotation bindings without mutating the defining module's globals."""
    clone = types.FunctionType(
        func.__code__, {**func.__globals__, **(annotation_globals or {})}, func.__name__
    )
    clone.__annotations__ = annotations
    return clone


def _inline_context(
    func: Any,
    *,
    tensor_meta: dict[str, TensorMeta] | None = None,
    constexpr_values: dict[str, str] | None = None,
) -> SpecializeContext:
    """Build an inline annotation context without unrelated caller metadata."""
    return build_specialize_context(
        func,
        func.__name__,
        "inline",
        None,
        tensor_meta or {},
        {},
        [],
        auto_scope=False,
        constexpr_values=constexpr_values,
    )


def _specialized_function(ctx: SpecializeContext, source: str | None = None) -> ir.Function:
    """Parse generated annotation source and retrieve its typed function."""
    program = pl.parse(source if source is not None else specialize("_TestClass", [ctx]))
    assert isinstance(program, ir.Program)
    func = program.get_function(ctx.func_name)
    assert func is not None
    return func


class TestInlineTileParamAnnotations:
    """Explicit Tile parameters must survive JIT signature specialization."""

    @pytest.mark.parametrize(
        "label",
        [
            "pl",
            "pld",
            "class",
            "for",
            "__debug__",
            "\uff50\uff4c",
            "\U0001d699\U0001d695",
            "\uff50\uff4c\uff44",
            "\uff43\uff4c\uff41\uff53\uff53",
            "\uff2d",
            "\U0001d474",
        ],
    )
    @pytest.mark.parametrize("postponed", [False, True])
    def test_unsafe_dynamic_labels_rejected_before_source_emission(self, label, postponed):
        """Canonical Tile symbols cannot overwrite DSL imports or invalidate Python syntax."""
        dimension = pl.dynamic(label)

        def keep_tile(tile: pl.Tile[[dimension, 64], pl.FP32]):
            return tile

        helper = keep_tile
        if postponed:
            helper = _annotation_function(
                keep_tile, {"tile": "pl.Tile[[dimension, 64], pl.FP32]"}, {"dimension": dimension}
            )
        with pytest.raises(ValueError, match=rf"dynamic symbol.*'{label}'.*different"):
            ctx = _inline_context(helper)
            specialize("_TestClass", [ctx])

    @pytest.mark.parametrize("label", ["class", "for", "__debug__"])
    @pytest.mark.parametrize("metadata", [False, True], ids=["shape", "metadata"])
    def test_parameterized_annotation_fingerprint_rejects_keyword_label(self, label, metadata):
        """Cache rendering diagnoses an invalid free label before parsing canonical source."""
        dimension = pl.dynamic(label)

        def keep_tile(tile, ROWS):
            return tile

        component = (
            "[[ROWS, 64], pl.FP32, pl.TileView(valid_shape=[dimension, 64])]"
            if metadata
            else "[[ROWS, dimension], pl.FP32]"
        )
        helper = _annotation_function(
            keep_tile, {"tile": f"pl.Tile{component}", "ROWS": "pl.constexpr"}, {"dimension": dimension}
        )
        with pytest.raises(ValueError, match=rf"dynamic symbol.*'{label}'.*different"):
            tile_annotation_fingerprints(helper)

    @pytest.mark.parametrize(
        "label",
        ["match", "case", "type", "_pypto_tile_param_0", "__name__", "__builtins__", "\u884c", "\u03b1"],
    )
    def test_safe_dynamic_labels_still_parse(self, label):
        """Soft keywords and internal-looking user symbols remain legal declarations."""
        dimension = pl.dynamic(label)

        def keep_tile(tile: pl.Tile[[dimension, 64], pl.FP32]):
            return tile

        ctx = _inline_context(keep_tile)
        source = specialize("_TestClass", [ctx])
        assert f'{label} = pl.dynamic("{label}")' in source
        helper = _specialized_function(ctx, source)
        tile_type = helper.params[0].type
        assert isinstance(tile_type, ir.TileType)
        assert isinstance(tile_type.shape[0], ir.Var)
        assert tile_type.shape[0].name_hint == label

    @pytest.mark.parametrize(
        "label",
        [
            "pl",
            "pld",
            "class",
            "__debug__",
            "\uff50\uff4c",
            "\uff43\uff4c\uff41\uff53\uff53",
            "match",
            "\u884c",
        ],
    )
    def test_dynamic_label_validation_through_jit_compile(self, label):
        """The public compile path rejects unsafe labels and compiles a legal soft keyword."""
        dimension = pl.dynamic(label)

        def compile_entry():
            @pl.jit.inline(auto_scope=False)
            def keep_tile(tile: pl.Tile[[dimension, 64], pl.FP32]):
                return tile

            @pl.jit.incore
            def copy_incore(src: pl.Tensor[[8, 64], pl.FP32], dst: pl.Out[pl.Tensor[[8, 64], pl.FP32]]):
                tile = pl.load(src, [0, 0], [8, 64])
                kept = keep_tile(tile)
                return pl.store(kept, [0, 0], dst)

            @pl.jit
            def entry(src: pl.Tensor[[8, 64], pl.FP32], dst: pl.Out[pl.Tensor[[8, 64], pl.FP32]]):
                return copy_incore(src, dst)

            return entry.compile(
                config=RunConfig(
                    backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.SIM, codegen_only=True
                )
            )

        if label not in {"match", "\u884c"}:
            with pytest.raises(ValueError, match=rf"dynamic symbol.*'{label}'.*different"):
                compile_entry()
            return
        assert compile_entry() is not None

    @pytest.mark.parametrize("label", ["not-valid", "bad label"])
    def test_invalid_native_annotation_symbol_has_clear_diagnostic(self, label):
        """Prebuilt IR metadata cannot bypass the generated-identifier validation."""
        dimension = pl.Scalar(expr=ir.Var(label, ir.ScalarType(pl.INDEX), ir.Span.unknown()))

        def keep_tile(tile: pl.Tile[[8, 64], pl.FP32, pl.TileView(valid_shape=[dimension, 64])]):
            return tile

        with pytest.raises(ValueError, match=rf"dynamic symbol.*'{label}'.*different"):
            _inline_context(keep_tile)

    @pytest.mark.parametrize("literal", ["pl", "__debug__"])
    def test_tensor_alias_with_reserved_literal_keeps_its_safe_binding(self, literal):
        """A safe emitted Tensor alias is distinct from the DynVar's internal literal."""
        ctx = _make_ctx(
            "entry",
            "def entry(src: pl.Tensor):\n    return src",
            param_names=["src"],
            tensor_meta={"src": TensorMeta((DynDim("ROWS", literal, 8), 64), DataType.FP32)},
            auto_scope=False,
        )
        source = specialize("_TestClass", [ctx])
        assert f'ROWS = pl.dynamic("{literal}")' in source
        program = pl.parse(source)
        assert isinstance(program, ir.Program)

    @pytest.mark.parametrize("postponed", [False, True])
    @pytest.mark.parametrize("symbol_name", ["tile", "anchor"])
    def test_generic_tile_symbol_can_match_nonscalar_parameter(self, postponed, symbol_name):
        """Shape globals remain needed even when an earlier parameter has the same name."""
        ROWS = pl.dynamic(symbol_name)

        def keep_tile(
            anchor: pl.Tensor[[8, 64], pl.FP32],
            tile: pl.Tile[[ROWS, 64], pl.FP32],
            other: pl.Tile[[ROWS, 64], pl.FP32],
        ):
            return tile

        helper = keep_tile
        if postponed:
            helper = _annotation_function(
                keep_tile,
                {
                    "anchor": "pl.Tensor[[8, 64], pl.FP32]",
                    "tile": "pl.Tile[[ROWS, 64], pl.FP32]",
                    "other": "pl.Tile[[ROWS, 64], pl.FP32]",
                },
                {"ROWS": ROWS},
            )
        ctx = _inline_context(helper, tensor_meta={"anchor": TensorMeta((8, 64), DataType.FP32)})
        source = specialize("_TestClass", [ctx])
        assert f'{symbol_name} = pl.dynamic("{symbol_name}")' in source
        func = _specialized_function(ctx, source)
        for param in func.params[1:]:
            tile_type = param.type
            assert isinstance(tile_type, ir.TileType)
            assert isinstance(tile_type.shape[0], ir.Var)
            assert isinstance(tile_type.shape[0].type, ir.ScalarType)
            assert tile_type.shape[0].name_hint == symbol_name

    @pytest.mark.parametrize("postponed", [False, True])
    def test_scalar_dimension_matching_parameter_stays_local(self, postponed):
        """A real Scalar supplies the dimension and must not be shadowed by a new global."""
        tile = pl.dynamic("tile")

        def keep_tile(tile: pl.Scalar[pl.INDEX], value: pl.Tile[[tile, 64], pl.FP32]):
            return value

        helper = keep_tile
        if postponed:
            helper = _annotation_function(
                keep_tile,
                {"tile": "pl.Scalar[pl.INDEX]", "value": "pl.Tile[[tile, 64], pl.FP32]"},
                {"tile": tile},
            )
        ctx = _inline_context(helper)
        source = specialize("_TestClass", [ctx])
        assert 'tile = pl.dynamic("tile")' not in source
        func = _specialized_function(ctx, source)
        tile_type = func.params[1].type
        assert isinstance(tile_type, ir.TileType)
        assert ir.structural_equal(tile_type.shape[0], func.params[0])

    @pytest.mark.parametrize("rows", [8, 16])
    @pytest.mark.parametrize("mixed_axes", [False, True])
    def test_free_dynvar_name_is_not_a_constexpr_reference(self, rows, mixed_axes):
        """Canonical free-symbol spelling must not turn into a helper parameter use."""
        M = pl.dynamic("ROWS")
        ROWS = 99
        if mixed_axes:

            def keep_tile(tile: pl.Tile[[M, ROWS], pl.FP32], ROWS: pl.constexpr):
                return tile

        else:

            def keep_tile(tile: pl.Tile[[M, 64], pl.FP32], ROWS: pl.constexpr):
                return tile

        ctx = _inline_context(keep_tile, constexpr_values={"ROWS": str(rows)})
        func = _specialized_function(ctx)
        tile_type = func.params[0].type
        assert isinstance(tile_type, ir.TileType)
        assert isinstance(tile_type.shape[0], ir.Var)
        assert tile_type.shape[0].name_hint == "ROWS"
        assert isinstance(tile_type.shape[1], ir.ConstInt)
        assert tile_type.shape[1].value == (rows if mixed_axes else 64)

    def test_parameter_marker_avoids_folded_free_symbol_names(self):
        """A free alias may use the marker prefix even when eager math folds it away."""
        M = pl.dynamic("_pypto_tile_param_0")
        ROWS = 0

        def keep_tile(tile: pl.Tile[[ROWS * M, 64], pl.FP32], ROWS: pl.constexpr):
            return tile

        # This hygiene case requires a source-evaluable free operand. A
        # factory-only operand erased inside a product is diagnosed separately.
        helper = _annotation_function(keep_tile, keep_tile.__annotations__, {"M": M})
        ctx = _inline_context(helper, constexpr_values={"ROWS": "8"})
        func = _specialized_function(ctx)
        span = ir.Span.unknown()
        ir.assert_structural_equal(
            func.params[0].type,
            ir.TileType(
                [ir.ConstInt(8, DataType.INDEX, span) * M.unwrap(), ir.ConstInt(64, DataType.INDEX, span)],
                DataType.FP32,
            ),
            enable_auto_mapping=True,
        )

    @pytest.mark.parametrize("postponed", [False, True])
    def test_distinct_free_symbol_matching_scalar_name_is_diagnosed(self, postponed):
        """Separate free and local dimensions cannot silently share one emitted name."""
        M = pl.dynamic("tile")
        tile = 99

        def keep_tile(tile: pl.Scalar[pl.INDEX], value: pl.Tile[[M, tile], pl.FP32]):
            return value

        helper = keep_tile
        if postponed:
            helper = _annotation_function(
                keep_tile, {"tile": "pl.Scalar[pl.INDEX]", "value": "pl.Tile[[M, tile], pl.FP32]"}, {"M": M}
            )
        with pytest.raises(ValueError, match="Free dynamic symbol 'tile'.*Scalar parameter"):
            ctx = _inline_context(helper)
            specialize("_TestClass", [ctx])

    @pytest.mark.parametrize("postponed", [False, True])
    def test_scalar_metadata_override_keeps_true_local_binding(self, postponed):
        """A raw ambient view is replaced before checking the genuine Scalar dimension."""
        count = pl.dynamic("count")

        def keep_tile(
            count: pl.Scalar[pl.INDEX],
            tile: pl.Tile[
                [8, 64], pl.FP32, pl.TileView(valid_shape=[count, 64], start_offset=count.unwrap())
            ],
        ):
            return tile

        helper = keep_tile
        if postponed:
            helper = _annotation_function(
                keep_tile,
                {
                    "count": "pl.Scalar[pl.INDEX]",
                    "tile": "pl.Tile[[8, 64], pl.FP32, "
                    "pl.TileView(valid_shape=[count, 64], start_offset=count.unwrap())]",
                },
            )
        ctx = _inline_context(helper)
        source = specialize("_TestClass", [ctx])
        assert 'count = pl.dynamic("count")' not in source
        func = _specialized_function(ctx, source)
        tile_type = func.params[1].type
        assert isinstance(tile_type, ir.TileType)
        assert tile_type.tile_view is not None
        assert ir.structural_equal(tile_type.tile_view.valid_shape[0], func.params[0])
        assert tile_type.tile_view.start_offset is not None
        assert ir.structural_equal(tile_type.tile_view.start_offset, func.params[0])

    def test_direction_wrapper_unwrap_uses_object_identity(self):
        source = "Direction[pl.Tile[[8, 64], pl.FP32]]"
        for wrapper in (pl.Out, pl.InOut):
            node = _unwrap_direction_annotation(ast.parse(source, mode="eval").body, {"Direction": wrapper})
            assert ast.unparse(node) == "pl.Tile[[8, 64], pl.FP32]"
        # An unrelated object named InOut has no DSL passthrough contract.
        source = "InOut[pl.Tile[[8, 64], pl.FP32]]"
        node = _unwrap_direction_annotation(ast.parse(source, mode="eval").body, {"InOut": object()})
        assert ast.unparse(node) == source

    @pytest.mark.parametrize("dtype", ["FP32", "BF16"])
    @pytest.mark.parametrize("func_type", ["inline", "incore"])
    def test_explicit_tile_annotation_preserved(self, dtype, func_type):
        ctx = _make_ctx(
            "keep_tile",
            f"""
                def keep_tile(tile: pl.Tile[[8, 64], pl.{dtype}, pl.MemorySpace.Vec]) -> pl.Tile:
                    return tile
            """,
            func_type=func_type,
            param_names=["tile"],
            auto_scope=False,
        )
        ctx.py_globals = {"pl": pl}

        func = _specialized_function(ctx)
        assert func.func_type == (ir.FunctionType.Inline if func_type == "inline" else ir.FunctionType.InCore)
        assert len(func.params) == 1
        ir.assert_structural_equal(
            func.params[0].type,
            ir.TileType([8, 64], getattr(DataType, dtype), memory_space=ir.MemorySpace.Vec),
        )

    @pytest.mark.parametrize(
        "tile_name,view_name,memref_name,space_name",
        [
            ("p.Tile", "p.TileView", "p.MemRef", "p.Mem.Vec"),
            ("Tile", "View", "Ref", "MS.Vec"),
        ],
    )
    def test_aliases_render_canonically_without_losing_metadata(
        self, tile_name, view_name, memref_name, space_name
    ):
        """Aliases disappear from generated source while the full Tile contract remains."""
        ctx = _make_ctx(
            "keep_tile",
            f"""
                def keep_tile(tile: {tile_name}[[8, 64], DTYPE,
                              {memref_name}("tile_buffer", 64, 2048), {space_name},
                              {view_name}(valid_shape=[3, 64], stride=[64, 1], start_offset=0,
                                          pad=p.PadValue.zero, compact=p.CompactMode.normal)]):
                    return tile
            """,
            func_type="inline",
            param_names=["tile"],
            auto_scope=False,
        )
        ctx.py_globals = {
            "p": pl,
            "pl": object(),
            "Tile": pl.Tile,
            "View": pl.TileView,
            "Ref": pl.MemRef,
            "MS": pl.Mem,
            "DTYPE": pl.BF16,
        }

        source = specialize("_TestClass", [ctx])
        assert "tile: pl.Tile[[8, 64], pl.BF16," in source
        assert "pl.TileView(" in source and "pl.MemRef(" in source
        func = _specialized_function(ctx, source)
        expected_type = ir.TileType(
            [8, 64],
            DataType.BF16,
            memref=ir.MemRef("tile_buffer", 64, 2048),
            tile_view=ir.TileView(
                valid_shape=[3, 64],
                stride=[64, 1],
                start_offset=ir.ConstInt(0, DataType.INDEX, ir.Span.unknown()),
                pad=ir.PadValue.zero,
                compact=ir.CompactMode.normal,
            ),
            memory_space=ir.MemorySpace.Vec,
        )
        ir.assert_structural_equal(func.params[0].type, expected_type, enable_auto_mapping=True)

    @pytest.mark.parametrize("shadowed", [False, True])
    def test_eager_factory_annotation_keeps_original_local_value(self, monkeypatch, shadowed):
        """An annotation-only local cannot be recovered from globals or closure cells."""

        def factory(tile_rows):
            dtype = pl.BF16
            allocation = pl.MemRef("tile_buffer", 64, 2048)
            view = pl.TileView(valid_shape=[3, 64], stride=[64, 1], start_offset=0, pad=pl.PadValue.zero)

            def keep_tile(tile: pl.Tile[[tile_rows, 64], dtype, allocation, pl.Mem.Vec, view]):
                return tile

            return keep_tile

        helper = factory(8)
        assert not helper.__code__.co_freevars
        if shadowed:
            # A same-named module global must not replace the local value that
            # Python already used when it evaluated the eager annotation.
            monkeypatch.setitem(helper.__globals__, "tile_rows", 99)
        ctx = _inline_context(helper)
        func = _specialized_function(ctx)
        original = helper.__annotations__["tile"]
        expected = ir.TileType(
            original.shape,
            original.dtype,
            memref=original.memref,
            tile_view=original.tile_view,
            memory_space=original.memory_space,
        )
        ir.assert_structural_equal(func.params[0].type, expected, enable_auto_mapping=True)

    def test_eager_generic_tile_normalizes_static_axes(self):
        """An evaluated [M, 64] mixes a DynVar and an int before IR normalization."""
        M = pl.dynamic("M")

        def keep_tile(tile: pl.Tile[[M, 64], pl.FP32, pl.Mem.Vec]):
            return tile

        def entry(src: pl.Tensor[[M, 64], pl.FP32]):
            return src

        helper_ctx = _inline_context(keep_tile)
        entry_ctx = build_specialize_context(
            entry,
            "entry",
            "orchestration",
            None,
            {"src": TensorMeta((DynDim("M", "M", 8), 64), DataType.FP32)},
            {},
            [],
        )
        source = specialize("_TestClass", [helper_ctx, entry_ctx])
        assert 'M = pl.dynamic("M")' in source
        helper = _specialized_function(helper_ctx, source)
        tile_type = helper.params[0].type
        assert isinstance(tile_type, ir.TileType)
        assert isinstance(tile_type.shape[0], ir.Var)
        assert tile_type.shape[0].name_hint == "M"
        assert isinstance(tile_type.shape[1], ir.ConstInt)
        assert tile_type.shape[1].value == 64

    @pytest.mark.parametrize(
        "annotation",
        [
            "pl.Tile[[ROWS, 64], pl.FP32, pl.Mem.Vec]",
            "pl.Tile[[8, 64], pl.FP32, pl.Mem.Vec, "
            "pl.TileView(valid_shape=[ROWS, 64], stride=[ROWS * 64, 1], start_offset=0)]",
        ],
        ids=["physical-shape", "tile-view"],
    )
    def test_source_tile_only_dynvars_use_canonical_names(self, annotation):
        """Tile-only symbols need declarations and may use a different Python alias."""
        ctx = _make_ctx(
            "keep_tile",
            f"""
                def keep_tile(tile: {annotation}):
                    return tile
            """,
            func_type="inline",
            param_names=["tile"],
            auto_scope=False,
        )
        ctx.py_globals = {"pl": pl, "ROWS": pl.dynamic("TILE_ROWS")}

        source = specialize("_TestClass", [ctx])
        assert 'TILE_ROWS = pl.dynamic("TILE_ROWS")' in source
        helper = _specialized_function(ctx, source)
        tile_type = helper.params[0].type
        assert isinstance(tile_type, ir.TileType)
        assert "TILE_ROWS" in ir.python_print_type(tile_type)

    def test_eager_factory_tile_view_declares_its_symbols(self):
        """Dynamic eager metadata retains its factory-only symbol and canonical name."""

        def factory():
            rows = pl.dynamic("TILE_VALID_ROWS")
            view = pl.TileView(valid_shape=[rows, 64], stride=[rows * 64, 1], start_offset=rows.unwrap())

            def keep_tile(tile: pl.Tile[[8, 64], pl.FP32, pl.Mem.Vec, view]):
                return tile

            return keep_tile

        helper = factory()
        assert not helper.__code__.co_freevars
        ctx = _inline_context(helper)
        source = specialize("_TestClass", [ctx])
        assert 'TILE_VALID_ROWS = pl.dynamic("TILE_VALID_ROWS")' in source
        func = _specialized_function(ctx, source)
        assert "TILE_VALID_ROWS" in ir.python_print_type(func.params[0].type)

    @pytest.mark.parametrize("dynamic", [False, True])
    def test_source_tile_aggregate_and_metadata_constants_are_canonical(self, dynamic):
        """Evaluated generic shapes and metadata cannot remain undefined aliases."""
        dimension = pl.dynamic("TILE_ROWS") if dynamic else 8
        allocation = pl.MemRef("tile_buffer", 64, 4096)
        view = pl.TileView(valid_shape=[3, 64], stride=[64, 1], start_offset=0, pad=pl.PadValue.zero)
        ctx = _make_ctx(
            "keep_tile",
            """
                def keep_tile(tile: pl.Tile[SHAPE, DTYPE, ALLOCATION, SPACE, VIEW]):
                    return tile
            """,
            func_type="inline",
            param_names=["tile"],
            auto_scope=False,
        )
        ctx.py_globals = {
            "pl": pl,
            "SHAPE": [dimension, 64],
            "DTYPE": pl.BF16,
            "ALLOCATION": allocation,
            "SPACE": pl.Mem.Vec,
            "VIEW": view,
        }

        source = specialize("_TestClass", [ctx])
        if dynamic:
            assert 'TILE_ROWS = pl.dynamic("TILE_ROWS")' in source
        assert not any(name in source for name in ("SHAPE", "DTYPE", "SPACE", "ALLOCATION", "VIEW"))
        helper = _specialized_function(ctx, source)
        shape = (
            [dimension.unwrap(), ir.ConstInt(64, DataType.INDEX, ir.Span.unknown())]
            if isinstance(dimension, pl.Scalar)
            else [dimension, 64]
        )
        ir.assert_structural_equal(
            helper.params[0].type,
            ir.TileType(
                shape,
                DataType.BF16,
                memref=allocation,
                tile_view=view,
                memory_space=ir.MemorySpace.Vec,
            ),
            enable_auto_mapping=True,
        )

    @pytest.mark.parametrize("ambient", [False, True])
    def test_scalar_tile_dimension_stays_in_function_scope(self, ambient):
        """A runtime Scalar dimension is a formal, not a frozen or module-level symbol."""
        ctx = _make_ctx(
            "keep_tile",
            """
                def keep_tile(ROWS: pl.Scalar[pl.INDEX], tile: pl.Tile[[ROWS, 64], pl.FP32]):
                    return tile
            """,
            func_type="inline",
            param_names=["ROWS", "tile"],
            auto_scope=False,
        )
        ctx.py_globals = {"pl": pl}
        if ambient:
            ctx.py_globals["ROWS"] = 8

        source = specialize("_TestClass", [ctx])
        assert 'ROWS = pl.dynamic("ROWS")' not in source
        assert "tile: pl.Tile[[ROWS, 64], pl.FP32]" in source
        helper = _specialized_function(ctx, source)
        tile_type = helper.params[1].type
        assert isinstance(tile_type, ir.TileType)
        assert ir.structural_equal(tile_type.shape[0], helper.params[0])

    @pytest.mark.parametrize("rows", [8, 16])
    def test_eager_annotation_does_not_freeze_helper_constexpr(self, rows):
        """Eager evaluation happens before calls and cannot select a constexpr variant."""
        ROWS = 99

        def keep_tile(tile: pl.Tile[[ROWS, 64], pl.FP32, pl.Mem.Vec], ROWS: pl.constexpr):
            return tile

        ctx = _inline_context(keep_tile, constexpr_values={"ROWS": str(rows)})
        func = _specialized_function(ctx)
        ir.assert_structural_equal(
            func.params[0].type,
            ir.TileType([rows, 64], DataType.FP32, memory_space=ir.MemorySpace.Vec),
        )

    @pytest.mark.parametrize("rows", [8, 16])
    @pytest.mark.parametrize("valid_rows", [3, 8])
    @pytest.mark.parametrize("direction", ["bare", "Out", "InOut"])
    def test_eager_factory_constants_coexist_with_constexpr_axes(self, rows, valid_rows, direction):
        """An erased factory column and metadata survive a per-call row binding."""
        ROWS = 8

        def factory(cols):
            dtype = pl.BF16
            allocation = pl.MemRef("tile_buffer", 64, 2048)
            # A full ambient view must retain eight valid rows when the
            # per-call physical shape later grows to sixteen.
            view = pl.TileView(valid_shape=[valid_rows, cols], stride=[cols, 1], start_offset=0)

            if direction == "Out":

                def keep_tile(
                    tile: pl.Out[pl.Tile[[ROWS, cols], dtype, allocation, pl.Mem.Vec, view]],
                    ROWS: pl.constexpr,
                ):
                    return tile

            elif direction == "InOut":

                def keep_tile(
                    tile: pl.InOut[pl.Tile[[ROWS, cols], dtype, allocation, pl.Mem.Vec, view]],
                    ROWS: pl.constexpr,
                ):
                    return tile

            else:

                def keep_tile(
                    tile: pl.Tile[[ROWS, cols], dtype, allocation, pl.Mem.Vec, view], ROWS: pl.constexpr
                ):
                    return tile

            return keep_tile

        helper = factory(64)
        assert not helper.__code__.co_freevars
        ctx = _inline_context(helper, constexpr_values={"ROWS": str(rows)})
        func = _specialized_function(ctx)
        original = helper.__annotations__["tile"]
        ir.assert_structural_equal(
            func.params[0].type,
            ir.TileType(
                [rows, 64],
                DataType.BF16,
                memref=original.memref,
                tile_view=original.tile_view,
                memory_space=original.memory_space,
            ),
            enable_auto_mapping=True,
        )

    @pytest.mark.parametrize("space", [pl.Mem.Vec, pl.Mem.Mat])
    @pytest.mark.parametrize("position", ["first", "last"])
    def test_eager_factory_shape_keeps_constexpr_memory_space(self, space, position):
        """Metadata source order cannot lose an erased factory shape or duplicate SPACE."""
        SPACE = pl.Mem.Vec

        def factory(rows):
            allocation = pl.MemRef("buffer", 0, 4096)
            view = pl.TileView(valid_shape=[3, 64])
            if position == "first":

                def keep_tile(
                    tile: pl.Tile[[rows, 64], pl.FP32, SPACE, allocation, view],
                    SPACE: pl.constexpr,
                ):
                    return tile

            else:

                def keep_tile(
                    tile: pl.Tile[[rows, 64], pl.FP32, view, allocation, SPACE],
                    SPACE: pl.constexpr,
                ):
                    return tile

            return keep_tile

        helper = factory(8)
        assert not helper.__code__.co_freevars
        ctx = _inline_context(helper, constexpr_values={"SPACE": f"pl.Mem.{space.name}"})
        func = _specialized_function(ctx)
        original = helper.__annotations__["tile"]
        ir.assert_structural_equal(
            func.params[0].type,
            ir.TileType(
                [8, 64],
                DataType.FP32,
                memref=original.memref,
                tile_view=original.tile_view,
                memory_space=space,
            ),
            enable_auto_mapping=True,
        )

    @pytest.mark.parametrize("symbol_name", ["NEW_VALID_COLS", "tile"])
    def test_metadata_override_declares_rebound_dynvar_alias(self, symbol_name):
        """The active override can contain symbols absent from the original eager value."""
        VALID = 3
        dimension = pl.dynamic("OLD_VALID_COLS")

        def keep_tile(
            tile: pl.Tile[[8, 64], pl.FP32, pl.TileView(valid_shape=[VALID, dimension])], VALID: pl.constexpr
        ):
            return tile

        raw = _annotation_function(keep_tile, keep_tile.__annotations__, {"dimension": dimension})
        raw.__globals__["dimension"] = pl.dynamic(symbol_name)
        ctx = _inline_context(raw, constexpr_values={"VALID": "4"})
        source = specialize("_TestClass", [ctx])
        assert f'{symbol_name} = pl.dynamic("{symbol_name}")' in source
        func = _specialized_function(ctx, source)
        tile_type = func.params[0].type
        assert isinstance(tile_type, ir.TileType)
        assert tile_type.tile_view is not None
        assert isinstance(tile_type.tile_view.valid_shape[0], ir.ConstInt)
        assert tile_type.tile_view.valid_shape[0].value == 4
        assert isinstance(tile_type.tile_view.valid_shape[1], ir.Var)
        assert tile_type.tile_view.valid_shape[1].name_hint == symbol_name

    def test_metadata_override_rejects_kind_change(self):
        """A different kind cannot leave the original eager metadata silently attached."""
        USE_VIEW = False

        def factory(rows):
            def keep_tile(
                tile: pl.Tile[
                    [rows, 64], pl.FP32, pl.TileView(valid_shape=[3, 64]) if USE_VIEW else pl.Mem.Vec
                ],
                USE_VIEW: pl.constexpr,
            ):
                return tile

            return keep_tile

        ctx = _inline_context(factory(8), constexpr_values={"USE_VIEW": "True"})
        with pytest.raises(ValueError, match="must retain its original MemorySpace kind, got TileView"):
            specialize("_TestClass", [ctx])

    @pytest.mark.parametrize("metadata_name_collision", [False, True])
    def test_eager_mixed_axis_rejects_unrecoverable_factory_operand(self, metadata_name_collision):
        """The eager sum cannot reveal a lost operand after ROWS is rebound."""
        ROWS = 99

        def factory(padding):
            # An unrelated metadata DynVar with the erased operand's name
            # cannot stand in for that numeric factory value.
            valid_rows = pl.dynamic("padding") if metadata_name_collision else 3
            view = pl.TileView(valid_shape=[valid_rows, 64])

            def keep_tile(tile: pl.Tile[[ROWS + padding, 64], pl.FP32, view], ROWS: pl.constexpr):
                return tile

            return keep_tile

        helper = factory(3)
        assert not helper.__code__.co_freevars
        with pytest.raises(ValueError, match="Cannot recover.*padding.*ROWS \\+ padding"):
            _inline_context(helper, constexpr_values={"ROWS": "8"})

    def test_eager_factory_axis_keeps_runtime_scalar_in_local_scope(self):
        """Replacing an ambient generic axis must not declare its obsolete symbol."""
        ROWS = pl.dynamic("AMBIENT_ROWS")

        def factory(cols):
            def keep_tile(ROWS: pl.Scalar[pl.INDEX], tile: pl.Tile[[ROWS, cols], pl.FP32]):
                return tile

            return keep_tile

        helper = factory(64)
        assert not helper.__code__.co_freevars
        ctx = _inline_context(helper)
        source = specialize("_TestClass", [ctx])
        assert "AMBIENT_ROWS" not in source
        assert 'ROWS = pl.dynamic("ROWS")' not in source
        func = _specialized_function(ctx, source)
        tile_type = func.params[1].type
        assert isinstance(tile_type, ir.TileType)
        assert ir.structural_equal(tile_type.shape[0], func.params[0])
        assert isinstance(tile_type.shape[1], ir.ConstInt)
        assert tile_type.shape[1].value == 64

    @pytest.mark.parametrize(
        "rows,alias,shadowed",
        [(4, "pl", False), (4, "pl", True), (8, "pl", False), (8, "pl", True), (4, "p", True)],
    )
    def test_constexpr_folded_before_annotation_evaluation(self, rows, alias, shadowed):
        """Call bindings override ambient values and decode separately from original DSL aliases."""
        ctx = _make_ctx(
            "keep_tile",
            f"""
                def keep_tile(tile: {alias}.Tile[[ROWS * 2, 64], DTYPE, SPACE],
                              ROWS: {alias}.constexpr, DTYPE: {alias}.constexpr, SPACE: {alias}.constexpr):
                    return tile
            """,
            func_type="inline",
            param_names=["tile", "ROWS", "DTYPE", "SPACE"],
            auto_scope=False,
        )
        ctx.py_globals = {alias: pl}
        if shadowed:
            ctx.py_globals.update(ROWS=99, DTYPE=pl.FP32, SPACE=pl.Mem.Acc)
        if alias == "p":
            ctx.py_globals["pl"] = object()
        ctx.constexpr_values = {"ROWS": str(rows), "DTYPE": "pl.BF16", "SPACE": "pl.Mem.Vec"}

        source = specialize("_TestClass", [ctx])
        func = _specialized_function(ctx, source)
        assert len(func.params) == 1
        ir.assert_structural_equal(
            func.params[0].type,
            ir.TileType([rows * 2, 64], DataType.BF16, memory_space=ir.MemorySpace.Vec),
        )
        assert "ROWS" not in source and "DTYPE" not in source and "SPACE" not in source


class TestTensorLayoutAnnotation:
    """The annotation's layout slot must survive specialization.

    ``TensorMeta`` used to carry only shape and dtype, so ``pl.Tensor[[...],
    dtype, pl.NZ]`` regenerated as a plain two-slot annotation — the layout was
    dropped without a word and the parameter silently became ND.
    """

    def test_layout_str_renders_dsl_constant(self):
        assert layout_str(ir.TensorLayout.NZ) == "pl.NZ"
        assert layout_str(ir.TensorLayout.MX_A_ZZ) == "pl.MX_A_ZZ"
        assert layout_str(ir.TensorLayout.MX_A_ND) == "pl.MX_A_ND"

    def test_layout_str_omits_nd(self):
        """ND is what an absent slot already means — emitting it is noise."""
        assert layout_str(ir.TensorLayout.ND) is None

    def test_annotation_carries_layout(self):
        meta = TensorMeta((64, 128), DataType.FP16, layout=ir.TensorLayout.NZ)
        assert _build_tensor_annotation(meta, is_out=False) == "pl.Tensor[[64, 128], pl.FP16, pl.NZ]"

    def test_annotation_without_layout_unchanged(self):
        """The two-slot form must stay byte-identical — no trailing slot."""
        meta = TensorMeta((64, 128), DataType.FP16)
        assert _build_tensor_annotation(meta, is_out=False) == "pl.Tensor[[64, 128], pl.FP16]"

    def test_annotation_layout_survives_out_wrapper(self):
        meta = TensorMeta((64, 128), DataType.FP16, layout=ir.TensorLayout.NZ)
        assert _build_tensor_annotation(meta, is_out=True) == "pl.Out[pl.Tensor[[64, 128], pl.FP16, pl.NZ]]"

    def test_annotation_layout_with_dynamic_dim(self):
        """A DynDim shape and a layout coexist — both slots render."""
        meta = TensorMeta(
            (DynDim(name="M", literal="M", static_bound=64), 128),
            DataType.FP16,
            layout=ir.TensorLayout.NZ,
        )
        assert _build_tensor_annotation(meta, is_out=False) == "pl.Tensor[[M, 128], pl.FP16, pl.NZ]"

    def test_specialized_source_keeps_layout(self):
        """End to end: the generated @pl.function source carries the slot."""
        ctx = _make_ctx(
            source=textwrap.dedent(
                """
                def kernel(a: pl.Tensor, c: pl.Out[pl.Tensor]):
                    return c
                """
            ),
            param_names=["a", "c"],
            tensor_meta={
                "a": TensorMeta((64, 128), DataType.FP16, layout=ir.TensorLayout.NZ),
                "c": TensorMeta((64, 128), DataType.FP16),
            },
        )
        out = specialize("_T", [ctx])
        assert "a: pl.Tensor[[64, 128], pl.FP16, pl.NZ]" in out
        # The un-annotated param keeps the plain two-slot form.
        assert "c: pl.Out[pl.Tensor[[64, 128], pl.FP16]]" in out


class TestRenamedGeneratedFunction:
    """``func_name`` names the generated method; ``source_func_name`` the ``def``.

    The two diverge when the JIT layer uniquifies a dep name (two distinct deps
    sharing a ``__name__``). Everything that reads the *original* source must
    still find the ``def`` under the Python name.
    """

    @staticmethod
    def _renamed_ctx():
        ctx = _make_ctx(
            func_name="helper__2",
            func_type="incore",
            source=textwrap.dedent(
                """
                def helper(src: pl.Tensor, dst: pl.Out[pl.Tensor]):
                    return dst
                """
            ),
            param_names=["src", "dst"],
            tensor_meta={
                "src": TensorMeta((64, 64), DataType.FP32),
                "dst": TensorMeta((64, 64), DataType.FP32),
            },
        )
        ctx.source_func_name = "helper"
        return ctx

    def test_source_def_name_falls_back_to_func_name(self):
        """A context that never renamed anything keeps one name for both roles."""
        ctx = _make_ctx(func_name="kernel")
        assert ctx.source_func_name is None
        assert ctx.source_def_name == "kernel"

    def test_generated_method_uses_the_renamed_name(self):
        out = specialize("_T", [self._renamed_ctx()])
        assert "def helper__2(self, src" in out
        assert "def helper(self" not in out

    def test_inline_deprecation_names_the_python_function(self):
        """The user's own name is what they can act on, not the generated one."""
        ctx = self._renamed_ctx()
        ctx.func_type = "inline"
        ctx.source = textwrap.dedent(
            """
            def helper(src: pl.Tensor, dst: pl.Out[pl.Tensor]):
                return dst
            """
        )
        with pytest.warns(DeprecationWarning, match="helper' uses pl.Out"):
            specialize("_T", [ctx])


class TestInlineTupleTileAnnotations:
    def test_tensor_leaf_keeps_explicit_full_view_after_constexpr_shape_changes(self):
        ROWS = 8
        view = pl.TensorView(layout=pl.TensorLayout.ND, valid_shape=[8, 64])

        def keep(
            pair: pl.Tuple[pl.Tensor[[ROWS, 64], pl.FP32, view], pl.Tile[[8, 64], pl.FP32]],
            ROWS: pl.constexpr,
        ):
            return pair[1]

        ctx = _inline_context(keep, constexpr_values={"ROWS": "16"})
        function = _specialized_function(ctx)
        pair = function.params[0].type
        assert isinstance(pair, ir.TupleType)
        tensor = pair.types[0]
        assert isinstance(tensor, ir.TensorType)
        assert isinstance(tensor.shape[0], ir.ConstInt) and tensor.shape[0].value == 16
        assert tensor.tensor_view is not None
        valid = tensor.tensor_view.valid_shape[0]
        assert isinstance(valid, ir.ConstInt) and valid.value == 8

    @pytest.mark.parametrize("spelling", ["dtype", "subscript", "constructor"])
    def test_mixed_scalar_leaf_obeys_its_own_constexpr_dtype(self, spelling):
        DTYPE = pl.FP32

        if spelling == "subscript":

            def keep(pair: pl.Tuple[pl.Tile[[8, 64], pl.FP32], pl.Scalar[DTYPE]], DTYPE: pl.constexpr):
                return pair[0]

        elif spelling == "dtype":

            def keep(
                pair: pl.Tuple[pl.Tile[[8, 64], pl.FP32], DTYPE],  # pyright: ignore[reportInvalidTypeForm]
                DTYPE: pl.constexpr,
            ):
                return pair[0]

        else:

            def keep(
                pair: pl.Tuple[pl.Tile[[8, 64], pl.FP32], pl.Scalar(DTYPE)],  # pyright: ignore[reportInvalidTypeForm]
                DTYPE: pl.constexpr,
            ):
                return pair[0]

        ctx = _inline_context(keep, constexpr_values={"DTYPE": "pl.INDEX"})
        function = _specialized_function(ctx)
        pair = function.params[0].type
        assert isinstance(pair, ir.TupleType)
        scalar = pair.types[1]
        assert isinstance(scalar, ir.ScalarType) and scalar.dtype == pl.INDEX

    def test_parameterized_postponed_tuple_fingerprint_tracks_nested_view(self):
        def keep(pair, ROWS):
            return pair[1]

        helper = _annotation_function(
            keep,
            {
                "pair": "pl.Tuple[pl.Scalar[pl.INDEX], pl.Tile[[ROWS, 64], pl.FP32, VIEW]]",
                "ROWS": "pl.constexpr",
            },
            {"VIEW": pl.TileView(valid_shape=[3, 64])},
        )
        before = tile_annotation_fingerprints(helper)
        helper.__globals__["VIEW"] = pl.TileView(valid_shape=[2, 64])
        assert tile_annotation_fingerprints(helper) != before

    @pytest.mark.parametrize("postponed", [False, True])
    def test_nested_tuple_preserves_mixed_types_and_dynamic_metadata(self, postponed):
        rows = pl.dynamic("TUPLE_TILE_ROWS")
        valid = pl.dynamic("TUPLE_VALID_ROWS")
        view = pl.TileView(valid_shape=[valid, 64], stride=[64, 1], start_offset=valid.unwrap())

        def keep(
            pair: pl.Tuple[
                pl.Scalar[pl.INDEX],
                pl.Tuple[pl.Tensor[[8, 64], pl.FP32], pl.Tile[[rows, 64], pl.FP32, pl.Mem.Vec, view]],
            ],
        ):
            return pair[1][1]

        helper = keep
        if postponed:
            helper = _annotation_function(
                keep,
                {
                    "pair": "TupleAlias[pl.Scalar[pl.INDEX], TupleAlias[pl.Tensor[[8, 64], pl.FP32], "
                    "pl.Tile[[rows, 64], pl.FP32, pl.Mem.Vec, view]]]"
                },
                {"rows": rows, "view": view, "TupleAlias": pl.Tuple},
            )
        ctx = _inline_context(helper)
        source = specialize("_TestClass", [ctx])
        assert 'TUPLE_TILE_ROWS = pl.dynamic("TUPLE_TILE_ROWS")' in source
        assert 'TUPLE_VALID_ROWS = pl.dynamic("TUPLE_VALID_ROWS")' in source
        function = _specialized_function(ctx, source)
        pair = function.params[0].type
        assert isinstance(pair, ir.TupleType)
        assert isinstance(pair.types[0], ir.ScalarType)
        nested = pair.types[1]
        assert isinstance(nested, ir.TupleType)
        assert isinstance(nested.types[0], ir.TensorType)
        tile = nested.types[1]
        assert isinstance(tile, ir.TileType)
        assert tile.tile_view is not None
        assert isinstance(tile.tile_view.valid_shape[0], ir.Var)
        assert tile.tile_view.valid_shape[0].name_hint == "TUPLE_VALID_ROWS"

    def test_eager_tuple_factory_keeps_independent_values_and_distinct_formals(self):
        FIRST, SECOND = 8, 16
        SPACE = pl.Mem.Vec

        def factory(cols):
            view = pl.TileView(valid_shape=[3, cols], stride=[cols, 1], start_offset=0)

            def keep(
                pair: pl.Tuple[
                    pl.Tile[[FIRST, cols], pl.FP32, SPACE, view],
                    pl.Tuple[pl.Tile[[SECOND, cols], pl.FP32, view, SPACE], pl.Scalar[pl.INDEX]],
                ],
                FIRST: pl.constexpr,
                SECOND: pl.constexpr,
                SPACE: pl.constexpr,
            ):
                return pair[1][0]

            return keep

        helper = factory(64)
        ctx = _inline_context(helper, constexpr_values={"FIRST": "16", "SECOND": "8", "SPACE": "pl.Mem.Vec"})
        function = _specialized_function(ctx)
        pair = function.params[0].type
        assert isinstance(pair, ir.TupleType)
        nested = pair.types[1]
        assert isinstance(nested, ir.TupleType)
        for tile, rows in ((pair.types[0], 16), (nested.types[0], 8)):
            assert isinstance(tile, ir.TileType)
            assert isinstance(tile.shape[0], ir.ConstInt) and tile.shape[0].value == rows
            assert isinstance(tile.shape[1], ir.ConstInt) and tile.shape[1].value == 64
            assert tile.tile_view is not None
            valid = tile.tile_view.valid_shape[0]
            assert isinstance(valid, ir.ConstInt) and valid.value == 3
            assert tile.memory_space == ir.MemorySpace.Vec
        assert tile_annotation_fingerprints(helper) != tile_annotation_fingerprints(factory(128))

    def test_postponed_tuple_alias_fingerprint_tracks_nested_contract_rebinding(self):
        def keep(pair):
            return pair[1]

        helper = _annotation_function(
            keep,
            {"pair": "CONTRACT"},
            {"CONTRACT": pl.Tuple[pl.Scalar[pl.INDEX], pl.Tile[[8, 64], pl.FP32]]},
        )
        before = tile_annotation_fingerprints(helper)
        helper.__globals__["CONTRACT"] = pl.Tuple[pl.Scalar[pl.INDEX], pl.Tile[[16, 64], pl.FP32]]
        assert tile_annotation_fingerprints(helper) != before

    def test_incomplete_tuple_tile_leaf_has_clear_error(self):
        def keep(pair: pl.Tuple[pl.Scalar[pl.INDEX], pl.Tile]):
            return pair[1]

        with pytest.raises(ValueError, match="Tuple annotation.*incomplete"):
            _inline_context(keep)

    def test_unsupported_tensor_subclass_in_tuple_is_not_rendered_as_plain_tensor(self):
        def keep(pair: pl.Tuple[pld.DistributedTensor[[8, 64], pl.FP32], pl.Tile[[8, 64], pl.FP32]]):
            return pair[1]

        with pytest.raises(ValueError, match="Tuple annotation.*unsupported type.*path \\(0,\\)"):
            _inline_context(keep)

    def test_tuple_tile_annotation_is_preserved_for_non_inline_function(self):
        ctx = _make_ctx(
            "keep",
            "def keep(pair: pl.Tuple[pl.Tile[[8, 64], pl.FP32]]):\n    return pair[0]",
            func_type="incore",
            param_names=["pair"],
            auto_scope=False,
        )
        ctx.py_globals = {"pl": pl}
        func = _specialized_function(ctx)
        assert func.func_type == ir.FunctionType.InCore
        ir.assert_structural_equal(func.params[0].type, ir.TupleType([ir.TileType([8, 64], DataType.FP32)]))


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_constexpr_branch_discards_incompatible_dead_tile_store(mode):
    """The inactive FP8 publication branch cannot store 512 bytes into FP4 output."""

    width = (256, 1024, 512)[mode]
    ctx = _make_ctx(
        "publish",
        f"""
        def publish(out: pl.Tensor[[8, {width}], pl.UINT8], MODE: pl.constexpr):
            if MODE == 2:
                wide = pl.tile.full([1, 512], dtype=pl.UINT8, value=0)
                pl.store(wide, [0, 0], out)
            elif MODE == 1:
                extra_wide = pl.tile.full([1, 1024], dtype=pl.UINT8, value=0)
                pl.store(extra_wide, [0, 0], out)
            else:
                narrow = pl.tile.full([1, 256], dtype=pl.UINT8, value=0)
                pl.store(narrow, [0, 0], out)
            return out
        """,
        func_type="inline",
        param_names=["out", "MODE"],
        tensor_meta={"out": TensorMeta((8, width), DataType.UINT8)},
        auto_scope=False,
    )
    ctx.py_globals = {"pl": pl}
    ctx.constexpr_values = {"MODE": str(mode)}
    source = specialize("_TestClass", [ctx])
    tree = ast.parse(source)
    # Constants must prune before type deduction, not only in later IR passes.
    assert not any(isinstance(node, ast.If) for node in ast.walk(tree))
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert names & {"wide", "extra_wide", "narrow"} == {("narrow", "extra_wide", "wide")[mode]}
    _specialized_function(ctx, source)


def test_runtime_condition_remains_an_ir_branch():
    tree = ast.parse("if count == 2:\n    x = 1\nelse:\n    x = 3\n")
    transformed = BodyTransformer({}, set(), param_names=["count"]).visit(tree)
    assert any(isinstance(node, ast.If) for node in ast.walk(transformed))


@pytest.mark.parametrize(
    ("mode", "condition", "taken"),
    [
        (False, "MODE", False),
        (True, "MODE", True),
        (-1, "MODE", True),
        (-0.5, "MODE == -0.5", True),
        (-1, "+1 == MODE", False),
    ],
)
@pytest.mark.parametrize("target", ["x", "x: int"])
def test_constexpr_branch_rebinding_survives_specialization(mode, condition, taken, target):
    source = f"def select():\n    x = 1\n    if {condition}:\n        {target} = 2\n    return x\n"
    tree = BodyTransformer({}, set(), constexpr_values={"MODE": str(mode)}).visit(ast.parse(source))
    assert not any(isinstance(node, ast.If) for node in ast.walk(tree))
    namespace: dict[str, Any] = {}
    # Specialization emits source through unparse. Its intermediate rewritten
    # AST can retain child locations beyond newly synthesized parent ranges;
    # Python 3.11 rejects those ranges if compiled directly.
    exec(compile(ast.unparse(tree), "<specialized>", "exec"), namespace)
    assert namespace["select"]() == (2 if taken else 1)


@pytest.mark.parametrize("iterations", [0, 4])
def test_jit_while_graph_capture_becomes_taskid_carry(iterations):
    """Native SSA carries completion; full codegen rejects orchestration while."""

    @pl.jit
    def chain(c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]):
        with pl.manual_scope():
            with pl.at(level=pl.Level.CORE_GROUP) as ready:
                tile = pl.load(c, [0, 0], [128, 128])
                pl.store(pl.add(tile, 1.0), [0, 0], c)
            i = 0
            while i < iterations:
                with pl.graph("layer", deps=[ready]) as ready:
                    with pl.at(level=pl.Level.CORE_GROUP):
                        tile = pl.load(c, [0, 0], [128, 128])
                        pl.store(pl.add(tile, 1.0), [0, 0], c)
                i = i + 1
            with pl.at(level=pl.Level.CORE_GROUP, deps=[ready]):
                tile = pl.load(c, [0, 0], [128, 128])
                pl.store(pl.add(tile, 1.0), [0, 0], c)
        return c

    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        program = passes.outline_incore_scopes()(
            passes.outline_graph_scopes()(passes.convert_to_ssa()(chain.specialize()))
        )
    loops = []
    submits = []

    class Collect(ir.IRVisitor):
        def visit_while_stmt(self, op):
            loops.append(op)
            super().visit_while_stmt(op)

        def visit_submit(self, op):
            submits.append(op)
            super().visit_submit(op)

    main = program.get_function("chain")
    assert main is not None
    Collect().visit_function(main)
    assert len(loops) == 1
    loop = loops[0]
    task_carries = [
        (i, arg)
        for i, arg in enumerate(loop.iter_args)
        if isinstance(arg.type, ir.ScalarType) and arg.type.dtype == DataType.TASK_ID
    ]
    assert len(task_carries) == 1
    index, carry = task_carries[0]
    graph = next(f for f in program.functions.values() if f.func_type == ir.FunctionType.Graph)
    launch = next(s for s in submits if isinstance(s.op, ir.GlobalVar) and s.op.name == graph.name)
    assert launch.deps[0].unique_id == carry.unique_id
    assert submits[-1].deps[0].unique_id == loop.return_vars[index].unique_id
    # Native SSA supports the carry, but the orchestration backend has no
    # while emitter. Full compilation must reject it instead of dropping it.
    with (
        passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH),
        pytest.raises(PartialCodegenError, match="While loops are not supported in orchestration"),
    ):
        chain.compile(config=RunConfig(backend_type=BackendType.Ascend910))


@pytest.mark.parametrize("setup_iterations,graph_iterations", [(0, 4), (1, 0), (1, 4)])
def test_jit_independent_capture_compiles_across_empty_sibling_loops(setup_iterations, graph_iterations):
    """A fresh nonempty capture must not require a previous loop to execute."""

    @pl.jit
    def chain(c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]):
        with pl.manual_scope():
            with pl.at(level=pl.Level.CORE_GROUP) as seed:
                pl.store(pl.load(c, [0, 0], [128, 128]), [0, 0], c)
            with pl.at(level=pl.Level.CORE_GROUP, deps=[seed]) as latest:
                pl.store(pl.load(c, [0, 0], [128, 128]), [0, 0], c)
            for setup in pl.range(setup_iterations):
                ready = seed
                ready = latest
            for invocation in pl.range(graph_iterations):
                # Intentional: an empty loop must preserve the preceding TaskId binding.
                with pl.graph("layer") as ready:  # noqa: F811
                    with pl.at(level=pl.Level.CORE_GROUP):
                        pl.store(pl.load(c, [0, 0], [128, 128]), [0, 0], c)
            with pl.at(level=pl.Level.CORE_GROUP, deps=[ready]):
                pl.store(pl.load(c, [0, 0], [128, 128]), [0, 0], c)
        return c

    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        compiled = chain.compile(config=RunConfig(backend_type=BackendType.Ascend910))
    assert compiled.program is not None


@pytest.mark.parametrize("enabled", [False, True])
def test_jit_conditional_capture_preserves_sibling_loop_carry(enabled):
    """Conditionally captured completions carry across the surrounding loop."""

    @pl.jit
    def chain(c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]):
        with pl.manual_scope():
            with pl.at(level=pl.Level.CORE_GROUP) as seed:
                pl.store(pl.load(c, [0, 0], [128, 128]), [0, 0], c)
            for setup in pl.range(1):
                if enabled:
                    ready = seed
                else:
                    ready = seed
            for invocation in pl.range(4):
                if enabled:
                    with pl.graph("layer", deps=[ready]) as ready:
                        with pl.at(level=pl.Level.CORE_GROUP):
                            pl.store(pl.load(c, [0, 0], [128, 128]), [0, 0], c)
            with pl.at(level=pl.Level.CORE_GROUP, deps=[ready]):
                pl.store(pl.load(c, [0, 0], [128, 128]), [0, 0], c)
        return c

    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        program = passes.outline_incore_scopes()(
            passes.outline_graph_scopes()(passes.convert_to_ssa()(chain.specialize()))
        )
        compiled = chain.compile(config=RunConfig(backend_type=BackendType.Ascend910))
    assert compiled.program is not None
    if enabled:
        loops = []
        launches = []

        class Collect(ir.IRVisitor):
            def visit_for_stmt(self, op):
                loops.append(op)
                super().visit_for_stmt(op)

            def visit_submit(self, op):
                if isinstance(op.op, ir.GlobalVar) and op.op.name == "layer":
                    launches.append(op)
                super().visit_submit(op)

        main = program.get_function("chain")
        assert main is not None
        Collect().visit_function(main)
        assert len(loops) == 2 and len(launches) == 1
        carries = [
            arg
            for arg in loops[1].iter_args
            if isinstance(arg.type, ir.ScalarType) and arg.type.dtype == DataType.TASK_ID
        ]
        assert len(carries) == 1
        assert launches[0].deps[0].unique_id == carries[0].unique_id


@pytest.mark.parametrize("enabled", [False, True])
def test_jit_branch_merge_preserves_last_capture_binding(enabled):
    """A branch-local rebind must export latest, rather than its first capture."""

    @pl.jit
    def chain(c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]):
        with pl.manual_scope():
            with pl.at(level=pl.Level.CORE_GROUP) as seed:
                pl.store(pl.load(c, [0, 0], [128, 128]), [0, 0], c)
            if enabled:
                with pl.at(level=pl.Level.CORE_GROUP, deps=[seed]) as ready:
                    pl.store(pl.load(c, [0, 0], [128, 128]), [0, 0], c)
                with pl.at(level=pl.Level.CORE_GROUP, deps=[ready]) as latest:
                    pl.store(pl.load(c, [0, 0], [128, 128]), [0, 0], c)
                ready = latest
            else:
                ready = seed
            with pl.at(level=pl.Level.CORE_GROUP, deps=[ready]):
                pl.store(pl.load(c, [0, 0], [128, 128]), [0, 0], c)
        return c

    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        program = passes.convert_to_ssa()(chain.specialize())
        compiled = chain.compile(config=RunConfig(backend_type=BackendType.Ascend910))
    assert compiled.program is not None
    branches = []
    scopes = []
    aliases = {}

    class Collect(ir.IRVisitor):
        def visit_if_stmt(self, op):
            branches.append(op)
            super().visit_if_stmt(op)

        def visit_in_core_scope_stmt(self, op):
            if "task_id_var" in op.attrs or "manual_dep_edges" in op.attrs:
                scopes.append(op)
            super().visit_in_core_scope_stmt(op)

        def visit_assign_stmt(self, op):
            if isinstance(op.value, ir.Var):
                aliases[op.var.unique_id] = op.value
            super().visit_assign_stmt(op)

    main = program.get_function("chain")
    assert main is not None
    Collect().visit_function(main)
    assert len(branches) == 1
    branch = branches[0]
    assert scopes, python_print(program)
    consumer_dep = scopes[-1].attrs["manual_dep_edges"][0]
    index = next(i for i, value in enumerate(branch.return_vars) if value.unique_id == consumer_dep.unique_id)
    assert len(scopes) == 4
    expected_origins = (
        (branch.then_body, scopes[2].attrs["task_id_var"]),
        (branch.else_body, scopes[0].attrs["task_id_var"]),
    )
    # Resolve scalar copies at both exits: true exports latest, false exports seed.
    for body, origin in expected_origins:
        value = body.yield_values[index]
        while value.unique_id in aliases:
            value = aliases[value.unique_id]
        assert value.unique_id == origin.unique_id


def test_jit_recorded_local_capture_name_can_be_reused():
    """An independent capture must not read a previous Definition's local ID.

    Its completion orders a consumer within each iteration; it needs no entry
    TaskId from the previous Definition or a value exported from an empty loop.
    """

    @pl.jit
    def chain(
        first: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
        c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
    ):
        with pl.manual_scope():
            with pl.graph("first"):
                with pl.at(level=pl.Level.CORE_GROUP) as ready:
                    pl.store(pl.load(first, [0, 0], [128, 128]), [0, 0], first)
            for invocation in pl.range(4):
                with pl.graph("second") as ready:
                    with pl.at(level=pl.Level.CORE_GROUP):
                        pl.store(pl.load(c, [0, 0], [128, 128]), [0, 0], c)
                with pl.at(level=pl.Level.CORE_GROUP, deps=[ready]):
                    pl.store(pl.load(c, [0, 0], [128, 128]), [0, 0], c)
        return c

    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        compiled = chain.compile(config=RunConfig(backend_type=BackendType.Ascend910))
    assert compiled.program is not None


def test_jit_plain_recorded_local_assignment_preserves_caller_task_id():
    @pl.jit
    def chain(c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]):
        with pl.manual_scope():
            seed = pl.system.task_dummy(deps=[])
            latest = pl.system.task_dummy(deps=[seed])
            for _ in pl.range(1):
                ready = seed
                ready = latest
            with pl.graph("recording") as done:
                inner = pl.system.task_dummy(deps=[])
                ready = inner
                with pl.at(level=pl.Level.CORE_GROUP, deps=[ready]):
                    c = pl.store(pl.load(c, [0, 0], [128, 128]), [0, 0], c)
            with pl.at(level=pl.Level.CORE_GROUP, deps=[ready, done]):
                c = pl.store(pl.load(c, [0, 0], [128, 128]), [0, 0], c)
        return c

    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        compiled = chain.compile(config=RunConfig(backend_type=BackendType.Ascend910))
    assert compiled.program is not None


def test_jit_graph_preserves_independent_kernel_tile_rebinding():
    @pl.jit
    def chain(
        first: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
        recorded: pl.InOut[pl.Tensor[[64, 64], pl.FP32]],
    ):
        for _ in pl.range(1):
            with pl.at(level=pl.Level.CORE_GROUP):
                tile = pl.load(first, [0, 0], [128, 128])
                pl.store(tile, [0, 0], first)
        with pl.graph("recording"):
            with pl.at(level=pl.Level.CORE_GROUP):
                tile = pl.load(recorded, [0, 0], [64, 64])
                pl.store(tile, [0, 0], recorded)
        return recorded

    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        compiled = chain.compile(config=RunConfig(backend_type=BackendType.Ascend910))
    assert compiled.program is not None


def test_jit_graph_host_alias_keeps_independent_kernel_tensor_rebinding():
    @pl.jit
    def chain(
        first: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
        recorded: pl.InOut[pl.Tensor[[64, 64], pl.FP32]],
    ):
        for _ in pl.range(1):
            with pl.at(level=pl.Level.CORE_GROUP):
                out = pl.store(pl.load(first, [0, 0], [128, 128]), [0, 0], first)
        with pl.graph("recording"):
            with pl.at(level=pl.Level.CORE_GROUP):
                out = pl.store(pl.load(recorded, [0, 0], [64, 64]), [0, 0], recorded)
            out = recorded
        return out

    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        compiled = chain.compile(config=RunConfig(backend_type=BackendType.Ascend910))
    assert compiled.program is not None


@pytest.mark.parametrize("write_first", [False, True])
def test_jit_graph_tensor_rebinding_with_same_name_task_capture_is_exported(write_first):
    capture = (
        "with pl.at(level=pl.Level.CORE_GROUP) as selected:\n"
        "    pl.store(pl.load(b, [0, 0], [128, 128]), [0, 0], b)"
    )
    lines = ["selected = b", capture] if write_first else [capture, "selected = b"]
    source = textwrap.dedent("""
        def chain(a: pl.InOut[pl.Tensor], b: pl.InOut[pl.Tensor]):
            with pl.at(level=pl.Level.CORE_GROUP):
                selected = pl.store(pl.load(a, [0, 0], [128, 128]), [0, 0], a)
            with pl.graph("recording"):
                CAPTURE
            return selected
    """).replace("        CAPTURE", textwrap.indent("\n".join(lines), "        "))
    meta = TensorMeta((128, 128), DataType.FP32)
    ctx = _make_ctx("chain", source, param_names=["a", "b"], tensor_meta={"a": meta, "b": meta})

    function = pl.parse_program(specialize("Before", [ctx])).get_function("chain")
    assert function is not None
    assert isinstance(function.body, ir.SeqStmts)
    graph = next(stmt for stmt in function.body.stmts if isinstance(stmt, ir.GraphScopeStmt))
    returned = function.body.stmts[-1]
    assert isinstance(returned, ir.ReturnStmt)
    (value,) = returned.value
    (selected,) = (
        var
        for var in ir.collect_def_vars(graph.body)
        if var.name_hint == "selected_v1" and isinstance(var.type, ir.TensorType)
    )
    assert value.same_as(selected)


@pytest.mark.parametrize("repeat_capture", [False, True])
@pytest.mark.parametrize("overwrite", [False, True])
def test_jit_graph_capture_keeps_tensor_written_in_device_body(repeat_capture, overwrite):
    second_capture = (
        "        with pl.at(level=pl.Level.CORE_GROUP, deps=[selected]) as selected:\n"
        "            pl.store(pl.load(b, [0, 0], [128, 128]), [0, 0], b)"
        if repeat_capture
        else ""
    )
    if overwrite:
        second_capture += "\n        selected = c"
    source = textwrap.dedent("""
        def f(a: pl.InOut[pl.Tensor], b: pl.InOut[pl.Tensor], c: pl.InOut[pl.Tensor]):
            for i in pl.range(1):
                with pl.at(level=pl.Level.CORE_GROUP):
                    selected = pl.store(pl.load(a, [0, 0], [128, 128]), [0, 0], a)
            with pl.graph("recording"):
                with pl.at(level=pl.Level.CORE_GROUP) as selected:
                    selected = pl.store(pl.load(b, [0, 0], [128, 128]), [0, 0], b)
            SECOND_CAPTURE
            return selected
    """).replace("    SECOND_CAPTURE", second_capture)
    meta = TensorMeta((128, 128), DataType.FP32)
    ctx = _make_ctx("f", source, param_names=["a", "b", "c"], tensor_meta={"a": meta, "b": meta, "c": meta})
    function = pl.parse_program(specialize("Before", [ctx])).get_function("f")
    assert function is not None
    assert isinstance(function.body, ir.SeqStmts)
    graph = next(stmt for stmt in function.body.stmts if isinstance(stmt, ir.GraphScopeStmt))
    returned = function.body.stmts[-1]
    assert isinstance(returned, ir.ReturnStmt)
    (value,) = returned.value
    assert isinstance(graph.body, ir.SeqStmts)
    device_scope = next(stmt for stmt in graph.body.stmts if isinstance(stmt, ir.InCoreScopeStmt))
    (selected,) = (
        var
        for var in ir.collect_def_vars(device_scope.body)
        if var.name_hint == "selected_v1" and isinstance(var.type, ir.TensorType)
    )
    assert value.same_as(selected)
    if overwrite:
        assignment = graph.body.stmts[-1]
        assert isinstance(assignment, ir.AssignStmt)
        assert assignment.var.same_as(selected)
        assert assignment.value.same_as(function.params[2])


def test_jit_graph_capture_shape_uses_tensor_written_in_device_body():
    source = textwrap.dedent("""
        def f(a: pl.InOut[pl.Tensor], b: pl.InOut[pl.Tensor]):
            for i in pl.range(1):
                with pl.at(level=pl.Level.CORE_GROUP):
                    selected = a
                    pl.store(pl.load(a, [0, 0], [128, 128]), [0, 0], a)
            with pl.graph("recording"):
                with pl.at(level=pl.Level.CORE_GROUP) as selected:
                    selected = b
                    pl.store(pl.load(b, [0, 0], [64, 128]), [0, 0], b)
            for i in pl.range(selected.shape[0]):
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.load(selected, [i, 0], [1, 128]), [i, 0], selected)
            return selected
    """)
    ctx = _make_ctx(
        "f",
        source,
        param_names=["a", "b"],
        tensor_meta={"a": TensorMeta((128, 128), DataType.FP32), "b": TensorMeta((64, 128), DataType.FP32)},
    )
    function = pl.parse_program(specialize("Before", [ctx])).get_function("f")
    assert function is not None
    assert isinstance(function.body, ir.SeqStmts)
    _, loop = (stmt for stmt in function.body.stmts if isinstance(stmt, ir.ForStmt))
    assert isinstance(loop.stop, ir.ConstInt) and loop.stop.value == 64


def test_jit_graph_capture_matches_restored_tensor_alias():
    source = textwrap.dedent("""
        def f(a: pl.InOut[pl.Tensor], b: pl.InOut[pl.Tensor]):
            with pl.manual_scope():
                with pl.at(level=pl.Level.CORE_GROUP):
                    selected = pl.store(pl.load(a, [0, 0], [128, 128]), [0, 0], a)
                with pl.graph("first"):
                    selected = pl.system.task_dummy(deps=[])
                    with pl.at(level=pl.Level.CORE_GROUP, deps=[selected]):
                        pl.store(pl.load(a, [0, 0], [128, 128]), [0, 0], a)
                with pl.graph("second"):
                    with pl.at(level=pl.Level.CORE_GROUP) as selected:
                        selected = pl.store(pl.load(b, [0, 0], [128, 128]), [0, 0], b)
                    with pl.at(level=pl.Level.CORE_GROUP, deps=[selected]):
                        pl.store(pl.load(b, [0, 0], [128, 128]), [0, 0], b)
            return selected
    """)
    meta = TensorMeta((128, 128), DataType.FP32)
    ctx = _make_ctx("f", source, param_names=["a", "b"], tensor_meta={"a": meta, "b": meta})
    function = pl.parse_program(specialize("Before", [ctx])).get_function("f")
    assert function is not None
    assert isinstance(function.body, ir.SeqStmts)
    runtime = next(stmt for stmt in function.body.stmts if isinstance(stmt, ir.RuntimeScopeStmt))
    assert isinstance(runtime.body, ir.SeqStmts)
    _, graph = (stmt for stmt in runtime.body.stmts if isinstance(stmt, ir.GraphScopeStmt))
    assert isinstance(graph.body, ir.SeqStmts)
    producer, consumer = (stmt for stmt in graph.body.stmts if isinstance(stmt, ir.InCoreScopeStmt))
    (dependency,) = consumer.attrs["manual_dep_edges"]
    assert dependency.same_as(producer.attrs["task_id_var"])
    (selected,) = (var for var in ir.collect_def_vars(producer.body) if isinstance(var.type, ir.TensorType))
    returned = function.body.stmts[-1]
    assert isinstance(returned, ir.ReturnStmt)
    (value,) = returned.value
    assert value.same_as(selected)


@pytest.mark.parametrize("nested", [False, True])
def test_jit_graph_capture_does_not_reuse_incoming_tensor_alias_for_assignment(nested):
    capture = textwrap.dedent("""
        with pl.at(level=pl.Level.CORE_GROUP) as selected:
            pl.store(pl.load(b, [0, 0], [128, 128]), [0, 0], b)
    """).strip("\n")
    if nested:
        capture = "for i in pl.range(1):\n" + textwrap.indent(capture, "    ")
    source = textwrap.dedent("""
        def f(a: pl.InOut[pl.Tensor], b: pl.InOut[pl.Tensor]):
            selected = a
            selected = b
            with pl.graph("recording"):
                CAPTURE
                selected = a
            return selected
    """).replace("        CAPTURE", textwrap.indent(capture, "        "))
    meta = TensorMeta((128, 128), DataType.FP32)
    ctx = _make_ctx("f", source, param_names=["a", "b"], tensor_meta={"a": meta, "b": meta})

    function = pl.parse_program(specialize("Before", [ctx])).get_function("f")
    assert function is not None
    assert isinstance(function.body, ir.SeqStmts)
    graph = next(stmt for stmt in function.body.stmts if isinstance(stmt, ir.GraphScopeStmt))
    returned = function.body.stmts[-1]
    assert isinstance(returned, ir.ReturnStmt)
    (value,) = returned.value
    (selected,) = (var for var in ir.collect_def_vars(graph.body) if isinstance(var.type, ir.TensorType))
    assert value.same_as(selected)


@pytest.mark.parametrize("capture_kind", ["dispatch", "graph"])
@pytest.mark.parametrize("write_scope", ["device", "host", "loop"])
def test_jit_dispatch_capture_then_tensor_assignment(capture_kind, write_scope):
    capture = textwrap.dedent("""
        with pl.at(level=pl.Level.CORE_GROUP) as selected:
            pl.store(pl.load(b, [0, 0], [128, 128]), [0, 0], b)
    """).strip("\n")
    if capture_kind == "graph":
        capture = 'with pl.graph("recording") as selected:\n' + textwrap.indent(
            capture.replace(" as selected", ""), "    "
        )
    second_dispatch = textwrap.dedent("""
        with pl.at(level=pl.Level.CORE_GROUP, deps=[selected]):
            pl.store(pl.load(a, [0, 0], [128, 128]), [0, 0], a)
    """).strip("\n")
    if write_scope == "device":
        second_dispatch = second_dispatch.replace("    pl.store", "    selected = pl.store")
    else:
        write = "selected = a" if write_scope == "host" else "for i in pl.range(1):\n    selected = a"
        second_dispatch += "\n" + write
    source = textwrap.dedent("""
        def f(a: pl.InOut[pl.Tensor], b: pl.InOut[pl.Tensor]):
            selected = a
            selected = b
            with pl.manual_scope():
                CAPTURE
                SECOND_DISPATCH
            return selected
    """)
    source = source.replace("        CAPTURE", textwrap.indent(capture, "        ")).replace(
        "        SECOND_DISPATCH", textwrap.indent(second_dispatch, "        ")
    )
    meta = TensorMeta((128, 128), DataType.FP32)
    ctx = _make_ctx("f", source, param_names=["a", "b"], tensor_meta={"a": meta, "b": meta})

    function = pl.parse_program(specialize("Before", [ctx])).get_function("f")
    assert function is not None
    assert isinstance(function.body, ir.SeqStmts)
    returned = function.body.stmts[-1]
    assert isinstance(returned, ir.ReturnStmt)
    (value,) = returned.value
    (original,) = (
        stmt.var
        for stmt in function.body.stmts
        if isinstance(stmt, ir.AssignStmt) and stmt.var.name_hint == "selected_v1"
    )
    assert value.same_as(original)


@pytest.mark.parametrize("capture_kind", ["dispatch", "graph"])
def test_jit_dispatch_capture_then_scalar_assignment(capture_kind):
    capture = textwrap.dedent("""
        with pl.at(level=pl.Level.CORE_GROUP) as index:
            pl.store(pl.load(c, [0, 0], [128, 128]), [0, 0], c)
    """).strip("\n")
    if capture_kind == "graph":
        capture = 'with pl.graph("recording") as index:\n' + textwrap.indent(
            capture.replace(" as index", ""), "    "
        )
    source = textwrap.dedent("""
        def f(c: pl.InOut[pl.Tensor]):
            index = 1
            index = 2
            with pl.manual_scope():
                CAPTURE
                pl.system.task_dummy(deps=[index])
                index = 3
            return index
    """).replace("        CAPTURE", textwrap.indent(capture, "        "))
    ctx = _make_ctx("f", source, param_names=["c"], tensor_meta={"c": TensorMeta((128, 128), DataType.FP32)})

    function = pl.parse_program(specialize("Before", [ctx])).get_function("f")
    assert function is not None
    assert isinstance(function.body, ir.SeqStmts)
    returned = function.body.stmts[-1]
    assert isinstance(returned, ir.ReturnStmt)
    (value,) = returned.value
    (original,) = (
        stmt.var
        for stmt in function.body.stmts
        if isinstance(stmt, ir.AssignStmt) and stmt.var.name_hint == "index_v1"
    )
    assert value.same_as(original)


@pytest.mark.parametrize("selected", [True, False])
@pytest.mark.parametrize("inactive_capture", [False, True])
@pytest.mark.parametrize("condition", ["enabled", "mode == 0", "not (mode > 0 or mode < 0)"])
def test_jit_constexpr_selected_branch_preserves_folded_shape(selected, inactive_capture, condition):
    fold = "rows = a.shape[0]"
    inactive = (
        "with pl.at(level=pl.Level.CORE_GROUP) as rows:\n"
        "    pl.store(pl.load(a, [0, 0], [64, 128]), [0, 0], a)"
        if inactive_capture
        else "pass"
    )
    body, orelse = (fold, inactive) if selected else (inactive, fold)
    source = (
        textwrap.dedent("""
        def f(a: pl.InOut[pl.Tensor], enabled: pl.constexpr, mode: pl.constexpr):
            if CONDITION:
                BODY
            else:
                ORELSE
            return pl.create_tensor([rows, 128], dtype=pl.FP32)
    """)
        .replace("        BODY", textwrap.indent(body, "        "))
        .replace("        ORELSE", textwrap.indent(orelse, "        "))
    )
    source = source.replace("CONDITION", condition)
    ctx = _make_ctx("f", source, param_names=["a"], tensor_meta={"a": TensorMeta((64, 128), DataType.FP32)})
    ctx.constexpr_values = {"enabled": str(selected), "mode": "0" if selected else "1"}
    function = pl.parse_program(specialize("Before", [ctx])).get_function("f")
    assert function is not None
    body = function.body
    returned = body.stmts[-1] if isinstance(body, ir.SeqStmts) else body
    assert isinstance(returned, ir.ReturnStmt)
    (value,) = returned.value
    assert isinstance(value.type, ir.TensorType)
    assert isinstance(value.type.shape[0], ir.ConstInt) and value.type.shape[0].value == 64


@pytest.mark.parametrize("enabled", [False, True])
def test_jit_graph_capture_preserves_later_shape_fold(enabled):
    source = textwrap.dedent("""
        def f(a: pl.InOut[pl.Tensor], b: pl.InOut[pl.Tensor], enabled: pl.constexpr):
            rows = a.shape[0]
            with pl.graph("recording"):
                if enabled:
                    with pl.at(level=pl.Level.CORE_GROUP) as rows:
                        pl.store(pl.load(a, [0, 0], [128, 128]), [0, 0], a)
                rows = b.shape[0]
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.load(b, [0, 0], [64, 128]), [0, 0], b)
            for i in pl.range(rows):
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.load(b, [i, 0], [1, 128]), [i, 0], b)
            return b
    """)
    ctx = _make_ctx(
        "f",
        source,
        param_names=["a", "b"],
        tensor_meta={"a": TensorMeta((128, 128), DataType.FP32), "b": TensorMeta((64, 128), DataType.FP32)},
    )
    ctx.constexpr_values = {"enabled": str(enabled)}
    function = pl.parse_program(specialize("Before", [ctx])).get_function("f")
    assert function is not None
    assert isinstance(function.body, ir.SeqStmts)
    loop = next(stmt for stmt in function.body.stmts if isinstance(stmt, ir.ForStmt))
    assert isinstance(loop.stop, ir.ConstInt) and loop.stop.value == 64


def test_jit_scalar_after_graph_shape_capture_keeps_loop_carry():
    source = textwrap.dedent("""
        def f(a: pl.InOut[pl.Tensor], b: pl.InOut[pl.Tensor]):
            with pl.graph("recording"):
                row = a.shape[0]
                with pl.at(level=pl.Level.CORE_GROUP) as row:
                    pl.store(pl.load(a, [0, 0], [128, 128]), [0, 0], a)
                row = b.shape[0]
                row = 0
                for i in pl.range(2):
                    row = row + 1
                if row == 2:
                    row = row + 1
            return a
    """)
    ctx = _make_ctx(
        "f",
        source,
        param_names=["a", "b"],
        tensor_meta={"a": TensorMeta((128, 128), DataType.FP32), "b": TensorMeta((64, 128), DataType.FP32)},
    )
    function = pl.parse_program(specialize("Before", [ctx])).get_function("f")
    assert function is not None
    assert isinstance(function.body, ir.SeqStmts)
    graph = next(stmt for stmt in function.body.stmts if isinstance(stmt, ir.GraphScopeStmt))
    assert isinstance(graph.body, ir.SeqStmts)
    initial = next(
        stmt
        for stmt in graph.body.stmts
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.ConstInt)
    )
    loop = next(stmt for stmt in graph.body.stmts if isinstance(stmt, ir.ForStmt))
    (updated,) = ir.collect_def_vars(loop.body.stmts)
    assert updated.same_as(initial.var)


def test_jit_graph_capture_does_not_reuse_sibling_branch_shape():
    source = textwrap.dedent("""
        def f(a: pl.InOut[pl.Tensor], flag: pl.Scalar[pl.BOOL]):
            if flag:
                rows = a.shape[0]
            else:
                with pl.graph("recording"):
                    with pl.at(level=pl.Level.CORE_GROUP) as rows:
                        pl.store(pl.load(a, [0, 0], [128, 128]), [0, 0], a)
            return a
    """)
    ctx = _make_ctx(
        "f", source, param_names=["a", "flag"], tensor_meta={"a": TensorMeta((128, 128), DataType.FP32)}
    )
    assert pl.parse_program(specialize("Before", [ctx])).get_function("f") is not None


@pytest.mark.parametrize("capture_kind", ["dispatch", "graph"])
def test_jit_dispatch_capture_then_folded_scalar_assignment(capture_kind):
    capture = textwrap.dedent("""
        with pl.at(level=pl.Level.CORE_GROUP) as rows:
            pl.store(pl.load(a, [0, 0], [128, 128]), [0, 0], a)
    """).strip("\n")
    if capture_kind == "graph":
        capture = 'with pl.graph("recording") as rows:\n' + textwrap.indent(
            capture.replace(" as rows", ""), "    "
        )
    source = textwrap.dedent("""
        def f(a: pl.InOut[pl.Tensor], b: pl.InOut[pl.Tensor]):
            rows = a.shape[0]
            with pl.manual_scope():
                CAPTURE
                pl.system.task_dummy(deps=[rows])
                rows = b.shape[0]
            return rows
    """).replace("        CAPTURE", textwrap.indent(capture, "        "))
    ctx = _make_ctx(
        "f",
        source,
        param_names=["a", "b"],
        tensor_meta={"a": TensorMeta((128, 128), DataType.FP32), "b": TensorMeta((64, 128), DataType.FP32)},
    )

    function = pl.parse_program(specialize("Before", [ctx])).get_function("f")
    assert function is not None
    assert isinstance(function.body, ir.SeqStmts)
    returned = function.body.stmts[-1]
    assert isinstance(returned, ir.ReturnStmt)
    (value,) = returned.value
    assert isinstance(value.type, ir.ScalarType)
    assert value.type.dtype == DataType.INDEX


def test_jit_dispatch_capture_then_assignment_after_graph_restores_constant():
    source = textwrap.dedent("""
        def f(a: pl.InOut[pl.Tensor], b: pl.InOut[pl.Tensor]):
            rows = a.shape[0]
            with pl.manual_scope():
                with pl.graph("recording"):
                    rows = pl.system.task_dummy(deps=[])
                    with pl.at(level=pl.Level.CORE_GROUP, deps=[rows]):
                        pl.store(pl.load(a, [0, 0], [128, 128]), [0, 0], a)
                with pl.at(level=pl.Level.CORE_GROUP) as rows:
                    pl.store(pl.load(a, [0, 0], [128, 128]), [0, 0], a)
                with pl.at(level=pl.Level.CORE_GROUP, deps=[rows]):
                    pl.store(pl.load(b, [0, 0], [64, 128]), [0, 0], b)
                rows = b.shape[0]
            return rows
    """)
    ctx = _make_ctx(
        "f",
        source,
        param_names=["a", "b"],
        tensor_meta={"a": TensorMeta((128, 128), DataType.FP32), "b": TensorMeta((64, 128), DataType.FP32)},
    )
    function = pl.parse_program(specialize("Before", [ctx])).get_function("f")
    assert function is not None
    assert isinstance(function.body, ir.SeqStmts)
    runtime = next(stmt for stmt in function.body.stmts if isinstance(stmt, ir.RuntimeScopeStmt))
    assert isinstance(runtime.body, ir.SeqStmts)
    assignment = runtime.body.stmts[-1]
    returned = function.body.stmts[-1]
    assert isinstance(assignment, ir.AssignStmt)
    assert isinstance(assignment.value, ir.ConstInt) and assignment.value.value == 64
    assert isinstance(returned, ir.ReturnStmt)
    (value,) = returned.value
    assert value.same_as(assignment.var)


@pytest.mark.parametrize("recorded", [False, True])
def test_jit_dispatch_capture_then_task_id_array_assignment(recorded):
    body = textwrap.dedent("""
        with pl.at(level=pl.Level.CORE_GROUP) as ids:
            pl.store(pl.load(a, [0, 0], [64, 128]), [0, 0], a)
        with pl.at(level=pl.Level.CORE_GROUP, deps=[ids]):
            pl.store(pl.load(a, [0, 0], [64, 128]), [0, 0], a)
        ids = pl.array.create(1, pl.TASK_ID)
        with pl.at(level=pl.Level.CORE_GROUP, deps=[ids]):
            pl.store(pl.load(a, [0, 0], [64, 128]), [0, 0], a)
    """).strip("\n")
    if recorded:
        body = 'with pl.graph("recording") as done:\n' + textwrap.indent(body, "    ")
        body += "\nwith pl.at(level=pl.Level.CORE_GROUP, deps=[ids, done]):\n"
        body += "    pl.store(pl.load(a, [0, 0], [64, 128]), [0, 0], a)"
    source = textwrap.dedent("""
        def f(a: pl.InOut[pl.Tensor]):
            ids = pl.array.create(1, pl.TASK_ID)
            ids = pl.array.create(1, pl.TASK_ID)
            with pl.manual_scope():
                BODY
            return a
    """).replace("        BODY", textwrap.indent(body, "        "))
    ctx = _make_ctx("f", source, param_names=["a"], tensor_meta={"a": TensorMeta((64, 128), DataType.FP32)})
    function = pl.parse_program(specialize("Before", [ctx])).get_function("f")
    assert function is not None
    assert isinstance(function.body, ir.SeqStmts)
    (original,) = (
        stmt.var
        for stmt in function.body.stmts
        if isinstance(stmt, ir.AssignStmt) and stmt.var.name_hint == "ids_v1"
    )
    runtime = next(stmt for stmt in function.body.stmts if isinstance(stmt, ir.RuntimeScopeStmt))
    assert isinstance(runtime.body, ir.SeqStmts)
    scope_body = runtime.body
    if recorded:
        graph = next(stmt for stmt in runtime.body.stmts if isinstance(stmt, ir.GraphScopeStmt))
        assert isinstance(graph.body, ir.SeqStmts)
        scope_body = graph.body
        consumer = runtime.body.stmts[-1]
        assert isinstance(consumer, ir.InCoreScopeStmt)
        outer_ids, done = consumer.attrs["manual_dep_edges"]
        assert outer_ids.same_as(original)
        assert done.same_as(graph.attrs["task_id_var"])
    (recreated,) = (
        stmt.var
        for stmt in scope_body.stmts
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.var.type, ir.ArrayType)
    )
    assert recreated.same_as(original) is not recorded
    consumer = scope_body.stmts[-1]
    assert isinstance(consumer, ir.InCoreScopeStmt)
    (dep,) = consumer.attrs["manual_dep_edges"]
    assert dep.same_as(recreated)


def test_jit_dispatch_capture_then_rebinding_keeps_parameter_dim_immutable():
    source = textwrap.dedent("""
        def f(a: pl.InOut[pl.Tensor]):
            rows = 0
            rows = pl.tensor.dim(a, 0)
            with pl.manual_scope():
                with pl.at(level=pl.Level.CORE_GROUP) as rows:
                    pl.store(pl.load(a, [0, 0], [1, 128]), [0, 0], a)
                rows = 1
            return rows
    """)
    ctx = _make_ctx(
        "f",
        source,
        param_names=["a"],
        tensor_meta={"a": TensorMeta((DynDim("M", "M", 128), 128), DataType.FP32)},
    )

    function = pl.parse_program(specialize("Before", [ctx])).get_function("f")
    assert function is not None
    assert isinstance(function.body, ir.SeqStmts)
    returned = function.body.stmts[-1]
    assert isinstance(returned, ir.ReturnStmt)
    (value,) = returned.value
    (parameter,) = function.params
    assert isinstance(parameter.type, ir.TensorType)
    assert isinstance(value, ir.Var)
    assert value.name_hint == "rows_v1"
    assert not value.same_as(parameter.type.shape[0])


@pytest.mark.parametrize("repeat_capture", [False, True])
def test_jit_graph_capture_preserves_outer_task_id_over_older_scalar(repeat_capture):
    capture = textwrap.dedent("""
        with pl.at(level=pl.Level.CORE_GROUP) as ready:
            pl.store(pl.load(a, [0, 0], [64, 128]), [0, 0], a)
    """).strip("\n")
    captures = [capture, capture] if repeat_capture else [capture]
    source = textwrap.dedent("""
        def f(a: pl.InOut[pl.Tensor]):
            ready = 0
            with pl.manual_scope():
                with pl.at(level=pl.Level.CORE_GROUP) as ready:
                    pl.store(pl.load(a, [0, 0], [64, 128]), [0, 0], a)
                with pl.graph("recording") as done:
                    CAPTURES
                with pl.at(level=pl.Level.CORE_GROUP, deps=[ready, done]):
                    pl.store(pl.load(a, [0, 0], [64, 128]), [0, 0], a)
                ready = 1
            return a
    """).replace("            CAPTURES", textwrap.indent("\n".join(captures), "            "))
    ctx = _make_ctx("f", source, param_names=["a"], tensor_meta={"a": TensorMeta((64, 128), DataType.FP32)})
    function = pl.parse_program(specialize("Before", [ctx])).get_function("f")
    assert function is not None
    assert isinstance(function.body, ir.SeqStmts)
    runtime = next(stmt for stmt in function.body.stmts if isinstance(stmt, ir.RuntimeScopeStmt))
    assert isinstance(runtime.body, ir.SeqStmts)
    producer, consumer = (stmt for stmt in runtime.body.stmts if isinstance(stmt, ir.InCoreScopeStmt))
    graph = next(stmt for stmt in runtime.body.stmts if isinstance(stmt, ir.GraphScopeStmt))
    ready, done = consumer.attrs["manual_dep_edges"]
    assert ready.same_as(producer.attrs["task_id_var"])
    assert done.same_as(graph.attrs["task_id_var"])

    initial = function.body.stmts[0]
    reassignment = runtime.body.stmts[-1]
    assert isinstance(initial, ir.AssignStmt)
    assert isinstance(reassignment, ir.AssignStmt)
    assert reassignment.var.same_as(initial.var)


def test_jit_explicit_recorded_local_dependency_remains_rejected():
    """Fresh capture names must not erase an actual cross-recording TaskId read."""

    @pl.jit
    def chain(
        first: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
        c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
    ):
        with pl.manual_scope():
            with pl.graph("first"):
                with pl.at(level=pl.Level.CORE_GROUP) as ready:
                    pl.store(pl.load(first, [0, 0], [128, 128]), [0, 0], first)
            with pl.graph("second", deps=[ready]) as done:
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.load(c, [0, 0], [128, 128]), [0, 0], c)
            with pl.at(level=pl.Level.CORE_GROUP, deps=[done]):
                pl.store(pl.load(c, [0, 0], [128, 128]), [0, 0], c)
        return c

    with (
        passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH),
        pytest.raises(UndefinedVariableError, match="Undefined variable 'ready'"),
    ):
        chain.compile(config=RunConfig(backend_type=BackendType.Ascend910))


@pytest.mark.parametrize("reverse", [False, True])
def test_jit_repeated_branch_unpack_compiles_and_keeps_latest_value(reverse):
    @pl.jit
    def entry(
        a: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]], flag: pl.Scalar[pl.BOOL]
    ):
        with pl.at(level=pl.Level.CORE_GROUP):
            if flag:
                x, y = 1.0, 2.0
                x, y = y, x
            else:
                x, y = 3.0, 4.0
                if reverse:
                    x, y = y, x
            tile = pl.load(a, [0, 0], [16, 16])
            tile = pl.add(tile, x)
            pl.store(tile, [0, 0], out)
        return out

    # Check the public specialization-to-SSA boundary as well as final codegen.
    rendered = python_print(passes.convert_to_ssa()(entry.specialize()))
    assert "FREE_VAR" not in rendered
    compiled = entry.compile(config=RunConfig(backend_type=BackendType.Ascend910))
    assert compiled.program is not None


@pytest.mark.parametrize("dead", [False, True])
def test_jit_invariant_and_dead_shape_writes_keep_unroll_compilable(dead):
    @pl.jit
    def entry(
        a: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]], flag: pl.Scalar[pl.BOOL]
    ):
        n, m = a.shape
        for i in pl.range(2):
            n, m = a.shape
            if flag:
                if dead and not dead:
                    n, m = 1, 2
            for j in pl.unroll(n):
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.load(a, [0, 0], [16, m]), [0, 0], out)
        return out

    compiled = entry.compile(config=RunConfig(backend_type=BackendType.Ascend910))
    assert compiled.program is not None


@pytest.mark.parametrize("repeat_then", [False, True])
def test_jit_branch_local_unpack_keeps_explicit_yield_names_aligned(repeat_then):
    @pl.jit
    def entry(
        a: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]], flag: pl.Scalar[pl.BOOL]
    ):
        with pl.at(level=pl.Level.CORE_GROUP):
            if flag:
                if repeat_then:
                    x, y = 1.0, 2.0
                x, y = pl.yield_(3.0, 4.0)
            else:
                if not repeat_then:
                    x, y = 5.0, 6.0
                x, y = pl.yield_(7.0, 8.0)
            tile = pl.load(a, [0, 0], [16, 16])
            tile = pl.add(tile, x + y)
            pl.store(tile, [0, 0], out)
        return out

    compiled = entry.compile(config=RunConfig(backend_type=BackendType.Ascend910))
    assert compiled.program is not None


def test_jit_pure_overwrite_does_not_publish_dead_tensor_join():
    @pl.jit
    def entry(
        a: pl.Tensor[[16, 16], pl.FP32],
        b: pl.Tensor[[16, 16], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        flag: pl.Scalar[pl.BOOL],
    ):
        with pl.at(level=pl.Level.CORE_GROUP):
            if flag:
                x, _y = a, a
                x, _y = b, b
            else:
                x, _y = a, a
            x = a
            pl.store(pl.load(x, [0, 0], [16, 16]), [0, 0], out)
        return out

    assert entry.compile(config=RunConfig(backend_type=BackendType.Ascend910)).program is not None


@pytest.mark.parametrize("nested_first,nested_second", [(False, False), (False, True), (True, False)])
@pytest.mark.parametrize("repeat", [False, True])
def test_jit_sibling_guarded_scalar_locals_have_distinct_bindings(nested_first, nested_second, repeat):
    """An INDEX temporary and an INT32 temporary belong to separate kernels.

    Each read follows its own guarded definition. Neither local needs an
    incoming value or a shared type, even when the guards have different depths.
    """

    @pl.jit
    def entry(a: pl.Tensor[[16], pl.INT32], out: pl.InOut[pl.Tensor[[16], pl.INT32]]):
        with pl.spmd(1):
            block = pl.tile.get_block_idx()
            for row in pl.range(16):
                if row < 8:
                    if nested_first:
                        if row < 4:
                            relative = row + block
                            if repeat:
                                relative = relative + 1
                            out = pl.write(out, [row], pl.cast(relative, pl.INT32))
                    else:
                        relative = row + block
                        if repeat:
                            relative = relative + 1
                        out = pl.write(out, [row], pl.cast(relative, pl.INT32))
        with pl.spmd(1):
            block = pl.tile.get_block_idx()
            for row in pl.range(16):
                if row < 8:
                    if nested_second:
                        if row < 4:
                            relative = pl.read(a, [row + block])
                            out = pl.write(out, [row], relative)
                    else:
                        relative = pl.read(a, [row + block])
                        out = pl.write(out, [row], relative)
        return out

    compiled = entry.compile(config=RunConfig(backend_type=BackendType.Ascend910))
    assert compiled.program is not None


def test_jit_overwrite_after_guard_starts_enclosing_binding():
    """Leaving a branch does not turn its local into a mutable outer slot."""

    @pl.jit
    def entry(
        a: pl.Tensor[[16], pl.INT32],
        out: pl.InOut[pl.Tensor[[16], pl.INT32]],
        flag: pl.Scalar[pl.BOOL],
    ):
        with pl.spmd(1):
            block = pl.tile.get_block_idx()
            if flag:
                value = block
                out = pl.write(out, [0], pl.cast(value, pl.INT32))
            value = pl.read(a, [0])
            out = pl.write(out, [1], value)
        return out

    compiled = entry.compile(config=RunConfig(backend_type=BackendType.Ascend910))
    assert compiled.program is not None


def test_jit_guarded_sibling_store_does_not_publish_unused_predecessors():
    """An enclosing guard must not force dead results from earlier kernels."""

    @pl.jit
    def entry(
        a: pl.Tensor[[16], pl.INT32],
        out: pl.InOut[pl.Tensor[[16], pl.INT32]],
        flag: pl.Scalar[pl.BOOL],
    ):
        with pl.spmd(1):
            block = pl.tile.get_block_idx()
            for row in pl.range(16):
                if row < 8:
                    value = row + block
                    out = pl.write(out, [row], pl.cast(value, pl.INT32))
        if flag:
            with pl.spmd(1):
                second_block = pl.tile.get_block_idx()
                for second_row in pl.range(16):
                    if second_row < 8:
                        value = pl.read(a, [second_row + second_block])
                        out = pl.write(out, [second_row], value)
        with pl.spmd(1):
            third_block = pl.tile.get_block_idx()
            for third_row in pl.range(16):
                if third_row < 8:
                    value = pl.cast(pl.read(a, [third_row + third_block]), pl.FP32)
                    out = pl.write(out, [third_row], pl.cast(value, pl.INT32))
        return out

    compiled = entry.compile(config=RunConfig(backend_type=BackendType.Ascend910))
    assert compiled.program is not None


@pytest.mark.parametrize("dead_tensor_write, loop_guard", [(False, False), (True, False), (False, True)])
def test_jit_live_shape_scan_keeps_unroll_constant(dead_tensor_write, loop_guard):
    @pl.jit
    def entry(
        a: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]], flag: pl.Scalar[pl.BOOL]
    ):
        n, _m = a.shape
        if dead_tensor_write:
            for i in pl.range(2):
                if False:
                    a = out
                n, _m = a.shape
        elif flag:
            if loop_guard:
                for i in pl.range(2):
                    if n == 16:
                        pass
                    else:
                        n, _unused = 1, 2
            elif n == 16:
                pass
            else:
                n, _unused = 1, 2
        for j in pl.unroll(n):
            with pl.at(level=pl.Level.CORE_GROUP):
                pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
        return out

    assert entry.compile(config=RunConfig(backend_type=BackendType.Ascend910)).program is not None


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
    function.body = transformer.transform_body(function.body)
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


@pytest.mark.parametrize("trips", [0, 1, 3])
@pytest.mark.parametrize("repeat", [False, True])
@pytest.mark.parametrize("loop", ["for j in pl.range(trips):", "while i < trips:"])
def test_sibling_guarded_overwrite_preserves_skipped_values(loop, trips, repeat):
    source = f"""
        def f(trips, repeat):
            for first in pl.range(1):
                x, y = 1, 2
                if repeat:
                    x, y = 2, 1
            i = 0
            {loop}
                if i == 0:
                    x, y = 3, 4
                i = i + 1
            return x, y
    """
    expected = (3, 4) if trips else (2, 1) if repeat else (1, 2)
    assert _run_branch_source(source, trips, repeat) == expected


@pytest.mark.parametrize("trips", [0, 1, 2])
@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize("loop", ["for i in pl.range(trips):", "while i < trips:"])
def test_branch_yield_keeps_outer_loop_carry(trips, flag, loop):
    source = f"""
        def f(trips, flag):
            x = 1
            i = 0
            {loop}
                if flag:
                    x = pl.yield_(x + 1)
                else:
                    x = pl.yield_(x + 2)
                x = x + 10
                i = i + 1
            return x
    """
    assert _run_branch_source(source, trips, flag) == 1 + trips * (11 if flag else 12)


@pytest.mark.parametrize("trips", [0, 1, 2])
@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize("exit_stmt", ["pass", "continue", "break"])
def test_folded_branch_write_updates_loop_exit(trips, flag, exit_stmt):
    source = f"""
        def f(a, trips, flag):
            x = 0
            for i in pl.range(trips):
                if flag:
                    x = a.shape[0]
                    {exit_stmt}
                else:
                    x = x + 1
            return x
    """
    assert _run_branch_source(source, None, trips, flag) == (64 if trips and flag else trips)


@pytest.mark.parametrize("reverse", [False, True])
def test_returning_branch_keeps_surviving_shape_fact(reverse):
    early, live = "n = 1\nreturn 0", "n = a.shape[0]"
    left, right = (live, early) if reverse else (early, live)
    source = (
        "def f(a, flag):\n"
        "    if flag:\n" + textwrap.indent(left, "        ") + "\n"
        "    else:\n" + textwrap.indent(right, "        ") + "\n"
        "    for j in pl.unroll(n):\n        use(j)\n    return n\n"
    )
    transformed = _transform_branch_source(source)
    assert "pl.unroll(64)" in transformed
    assert _run_branch_source(source, None, reverse) == 64
    assert _run_branch_source(source, None, not reverse) == 0


@pytest.mark.parametrize("condition", ["False", "m != 32"])
def test_dead_tensor_write_preserves_invariant_dimension(condition):
    source = f"""
        def f(a, b):
            n, m = a.shape
            for i in pl.range(2):
                if {condition}:
                    a = b
                n = a.shape[0]
                for j in pl.unroll(n):
                    use(j)
    """
    assert "pl.unroll(64)" in _transform_branch_source(source)


def test_changed_dimension_preserves_independent_guard_fact():
    source = """
        def f(a):
            n, m = a.shape
            for i in pl.range(2):
                n = 3
                if m != 32:
                    m = 1
            for j in pl.unroll(m):
                use(j)
    """
    assert "pl.unroll(32)" in _transform_branch_source(source)


@pytest.mark.parametrize("trips", [0, 1, 2, 3, 4])
def test_loop_shape_invalidation_propagates_transitively(trips):
    source = """
        def f(a, trips):
            n, m = a.shape
            k = a.shape[0]
            for i in pl.range(trips):
                if m != 32:
                    k = 7
                if n != 64:
                    m = 9
                n = 3
            return n, m, k
    """
    expected = (64, 32, 64) if trips == 0 else (3, 32 if trips == 1 else 9, 64 if trips < 3 else 7)
    assert _run_branch_source(source, None, trips) == expected


def test_shape_read_before_conditional_overwrite_remains_constant():
    source = """
        def f(a, flag):
            n = a.shape[0]
            if flag:
                for j in pl.unroll(n):
                    use(j)
                n = 3
            return n
    """
    assert "pl.unroll(64)" in _transform_branch_source(source)
    assert _run_branch_source(source, None, True) == 3
    assert _run_branch_source(source, None, False) == 64


@pytest.mark.parametrize("exit_kind", ["break", "continue", "return"])
def test_jit_terminating_arm_does_not_publish_dead_tensor_join(exit_kind):
    @pl.jit
    def entry(
        a: pl.Tensor[[16, 16], pl.FP32],
        b: pl.Tensor[[16, 16], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        flag: pl.Scalar[pl.BOOL],
    ):
        with pl.at(level=pl.Level.CORE_GROUP):
            for i in pl.range(2):
                if flag:
                    x, _y = a, a
                    x, _y = b, b
                    if exit_kind == "break":
                        break
                    elif exit_kind == "continue":
                        continue
                    else:
                        return out
                else:
                    x, _y = a, a
                pl.store(pl.load(x, [0, 0], [16, 16]), [0, 0], out)
        return out

    assert entry.compile(config=RunConfig(backend_type=BackendType.Ascend910)).program is not None


def test_jit_nested_overwrite_drops_unused_tensor_join():
    @pl.jit
    def entry(
        a: pl.Tensor[[16, 16], pl.FP32],
        b: pl.Tensor[[16, 16], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        first: pl.Scalar[pl.BOOL],
        second: pl.Scalar[pl.BOOL],
    ):
        with pl.at(level=pl.Level.CORE_GROUP):
            if first:
                x, _y = a, a
                x, _y = b, b
            else:
                x, _y = a, a
            if second:
                x = a
            else:
                x = a
            pl.store(pl.load(x, [0, 0], [16, 16]), [0, 0], out)
        return out

    assert entry.compile(config=RunConfig(backend_type=BackendType.Ascend910)).program is not None


@pytest.mark.parametrize("trips", [0, 1, 2])
def test_shape_write_without_if_keeps_zero_trip_predecessor(trips):
    source = """
        def f(a, trips):
            x = 0
            for i in pl.range(trips):
                x = a.shape[0]
            return x
    """
    assert _run_branch_source(source, None, trips) == (64 if trips else 0)


@pytest.mark.parametrize("shape_write", [False, True])
def test_jit_branch_updates_keep_outer_loop_carry(shape_write):
    @pl.jit
    def entry(
        a: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        trips: pl.Scalar[pl.INDEX],
        flag: pl.Scalar[pl.BOOL],
    ):
        with pl.at(level=pl.Level.CORE_GROUP):
            x = 1
            for i in pl.range(trips):
                if shape_write:
                    if flag:
                        x, _unused = a.shape
                    else:
                        x = x + 2
                elif flag:
                    x = pl.yield_(x + 1)
                else:
                    x = pl.yield_(x + 2)
                x = x + 10
            for j in pl.range(x):
                pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
        return out

    assert entry.compile(config=RunConfig(backend_type=BackendType.Ascend910)).program is not None


def test_jit_loop_change_preserves_independent_unroll_bound():
    @pl.jit
    def entry(a: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        _n, m = a.shape
        for i in pl.range(2):
            _n = 3
            if m != 16:
                m = 1
        for j in pl.unroll(m):
            with pl.at(level=pl.Level.CORE_GROUP):
                pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
        return out

    assert entry.compile(config=RunConfig(backend_type=BackendType.Ascend910)).program is not None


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


_TENSOR_ALIAS_WRITES = [
    pytest.param("x = y", id="single"),
    pytest.param("x, _unused = y, y", id="tuple"),
    pytest.param("x = _unused = y", id="chained"),
    pytest.param("x: pl.Tensor[{shape}, pl.FP32] = y", id="annotated"),
]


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


@pytest.mark.parametrize("assignment", _TENSOR_ALIAS_WRITES)
@pytest.mark.parametrize("loop", ["for i in pl.range(trips):", "while i < trips:"])
@pytest.mark.parametrize("trips", [0, 1, 2, 3])
def test_loop_tensor_alias_updates_guard_across_iterations(assignment, loop, trips):
    assignment = assignment.format(shape="[64, 32]")
    source = f"""
        def f(a, b, trips):
            x = a
            y = a
            n = a.shape[0]
            i = 0
            {loop}
                {assignment}
                if x.shape[0] == 64:
                    pass
                else:
                    n = 1
                y = b
                i = i + 1
            return n
    """
    a, b = SimpleNamespace(shape=(64, 32)), SimpleNamespace(shape=(16, 32))
    assert _run_branch_source(source, a, b, trips) == (64 if trips < 2 else 1)


@pytest.mark.parametrize("trips", [0, 1, 2])
def test_while_condition_tracks_tensor_rebinding(trips):
    source = """
        def f(a, b, trips):
            x = a
            i = 0
            while i < trips and x.shape[0] == 64:
                x = b
                i = i + 1
            return i
    """
    a, b = SimpleNamespace(shape=(64, 32)), SimpleNamespace(shape=(16, 32))
    assert _run_branch_source(source, a, b, trips) == min(trips, 1)


@pytest.mark.parametrize("loop", ["for i in pl.range(2):", "while i < 2:"])
@pytest.mark.parametrize("ending", ["break", "continue"])
@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize("initialized", [False, True])
def test_loop_control_preserves_last_binding_at_exit(loop, ending, flag, initialized):
    source = f"""
        def f(flag):
            {"x = 0" if initialized else "pass"}
            i = 0
            {loop}
                i = i + 1
                if flag:
                    x, y = 1, 0
                    x, y = 2, 0
                    {ending}
                else:
                    x, y = 3, 0
                    x, y = 4, 0
            return x
    """
    assert _run_branch_source(source, flag) == (2 if flag else 4)


def test_continue_publishes_binding_needed_only_by_next_iteration():
    source = """
        def f():
            total = 0
            for i in pl.range(3):
                if i == 0:
                    x, y = 1, 0
                    x, y = 2, 0
                    continue
                total = total + x
            return total
    """
    assert _run_branch_source(source) == 4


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


def test_nested_unpack_evaluates_unknown_rhs_once():
    source = """
        def f(a, b):
            [x, (y, x)] = produce(a, b)
            return x, y
    """
    calls = []

    def produce(a, b):
        calls.append((a, b))
        return a, (b, a)

    namespace = {"produce": produce}
    exec(_transform_branch_source(source), namespace)
    a, b = object(), object()
    assert namespace["f"](a, b) == (a, b)
    assert calls == [(a, b)]


@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize("trips", [0, 2])
@pytest.mark.parametrize("loop", ["for i in pl.range(trips):", "while i < trips:"])
def test_fresh_tensor_alias_facts_stay_with_their_branch(flag, trips, loop):
    source = f"""
        def f(a, b, flag, trips):
            n = a.shape[0]
            i = 0
            {loop}
                if flag:
                    x = a
                else:
                    x = b
                if x.shape[0] == 64:
                    pass
                else:
                    n = 1
                i = i + 1
            return n
    """
    a, b = SimpleNamespace(shape=(64, 32)), SimpleNamespace(shape=(16, 32))
    assert _run_branch_source(source, a, b, flag, trips) == (1 if trips and not flag else 64)


@pytest.mark.parametrize("loop", ["for i in pl.range(1):", "while i < 1:"])
def test_inactive_capture_break_does_not_change_loop_exit_metadata(loop):
    source = f"""
        def f(a, b):
            i = 0
            {loop}
                i = i + 1
                if False:
                    with pl.at() as done:
                        pass
                    x, y = b, b
                    x, y = b, b
                    break
                x, y = a, a
            n, m = x.shape
            for j in pl.unroll(n):
                use(j)
            return n
    """
    assert "pl.unroll(64)" in _transform_branch_source(source)
    assert _run_branch_source(source, SimpleNamespace(shape=(64, 32)), None) == 64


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


@pytest.mark.parametrize("loop", ["for i in pl.range(trips):", "while i < trips:"])
@pytest.mark.parametrize("trips", [0, 1, 2])
def test_fresh_shape_copy_observes_source_changes(loop, trips):
    source = f"""
        def f(a, b, trips):
            n = a.shape[0]
            i = 0
            {loop}
                x = a
                n = x.shape[0]
                a = b
                i = i + 1
            return n
    """
    a, b = SimpleNamespace(shape=(64, 32)), SimpleNamespace(shape=(16, 32))
    assert _run_branch_source(source, a, b, trips) == (64 if trips < 2 else 16)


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
@pytest.mark.parametrize("ending", ["break", "continue"])
@pytest.mark.parametrize("flag", [False, True])
def test_public_specializer_publishes_top_level_loop_exits(loop, ending, flag):
    source = f"""
        def f(flag):
            i = 0
            {loop}
                i = i + 1
                if flag:
                    x, y = 1.0, 0.0
                    x, y = 2.0, 0.0
                    {ending}
                else:
                    x, y = 3.0, 0.0
            return x
    """
    ctx = _make_ctx("f", textwrap.dedent(source), param_names=["flag"], scalar_dtypes={"flag": DataType.BOOL})
    generated = ast.parse(specialize("LoopExits", [ctx]))
    function = next(
        node for node in ast.walk(generated) if isinstance(node, ast.FunctionDef) and node.name == "f"
    )
    function.decorator_list = []
    function.returns = None
    function.args.args = [arg for arg in function.args.args if arg.arg != "self"]
    for arg in function.args.args:
        arg.annotation = None
    executable = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    namespace: dict[str, Any] = {"pl": SimpleNamespace(range=range)}
    exec(compile(executable, "<specialized loop>", "exec"), namespace)
    assert namespace["f"](flag) == (2.0 if flag else 3.0)


@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize("operator,ending,expected", [("and", "False", 0), ("or", "True", 1)])
@pytest.mark.parametrize("probe_expr", ["probe()", "(probe() == True)", "(probe() + 0 > 0)"])
def test_boolean_suffix_preserves_effectful_prefix(flag, operator, ending, expected, probe_expr):
    function = _parse_func(f"""
        def f(flag):
            if flag {operator} {probe_expr} {operator} {ending}:
                return 1
            return 0
    """)
    transformer = BodyTransformer(
        tensor_meta={}, dep_names=set(), param_names=["flag"], scalar_params={"flag"}
    )
    function.body = transformer.transform_body(function.body)
    calls = []

    def probe():
        calls.append(True)
        return True

    namespace: dict[str, Any] = {"probe": probe}
    executable = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    exec(compile(executable, "<Boolean prefix>", "exec"), namespace)
    assert namespace["f"](flag) == expected
    assert len(calls) == int(flag if operator == "and" else not flag)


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


@pytest.mark.parametrize("loop", ["for i in pl.range(trips):", "while i < trips:"])
@pytest.mark.parametrize("trips", [1, 2, 3])
@pytest.mark.parametrize("repeat", [False, True])
@pytest.mark.parametrize("ending", ["pass", "continue"])
def test_conditional_loop_local_carries_latest_value(loop, trips, repeat, ending):
    initial = "x, y = 0, 0\nx, y = 1, 2" if repeat else "x, y = 1, 2"
    source = textwrap.dedent(f"""
        def f(trips):
            i = 0
            {loop}
                if i == 0:
                    INITIAL
                x, y = x + 1, y + 1
                i = i + 1
                {ending}
            return x, y
    """).replace("            INITIAL", textwrap.indent(initial, "            "))
    assert _run_branch_source(source, trips) == (1 + trips, 2 + trips)


@pytest.mark.parametrize(
    "ending",
    [
        "return out",
        "if flag:\n    return out\nelse:\n    return out",
        "if flag:\n    return out\n"
        "    pl.store(pl.load(x, [0, 0], [16, 16]), [0, 0], out)\n"
        "else:\n    return out",
    ],
)
def test_dead_capture_body_read_does_not_publish_pending_join(ending):
    source = textwrap.dedent("""
        def entry(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.BOOL]):
            if flag:
                x, y = a, a
                x, y = b, b
            else:
                x, y = a, a
            with pl.at(level=pl.Level.CORE_GROUP) as x:
                ENDING
                pl.store(pl.load(x, [0, 0], [16, 16]), [0, 0], out)
            return out
    """).replace("        ENDING", textwrap.indent(ending, "        "))
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        source,
        param_names=["a", "b", "out", "flag"],
        tensor_meta={"a": meta, "b": TensorMeta((16, 16), DataType.BF16), "out": meta},
        scalar_dtypes={"flag": DataType.BOOL},
    )
    program = pl.parse_program(specialize("DeadCaptureRead", [ctx]))
    assert program.get_function("entry") is not None


def test_boolean_suffix_preserves_trapping_arithmetic():
    function = _parse_func("""
        def f(trips):
            if (12 // trips > 0) and False:
                return 1
            return 0
    """)
    transformer = BodyTransformer(
        tensor_meta={}, dep_names=set(), param_names=["trips"], scalar_params={"trips"}
    )
    function.body = transformer.transform_body(function.body)
    namespace: dict[str, Any] = {}
    executable = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    exec(compile(executable, "<trapping Boolean prefix>", "exec"), namespace)
    assert namespace["f"](2) == 0
    with pytest.raises(ZeroDivisionError):
        namespace["f"](0)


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


@pytest.mark.parametrize("scope", ["scope", "manual_scope"])
@pytest.mark.parametrize("loop", ["for j in pl.range(trips):", "while i < trips:"])
@pytest.mark.parametrize("trips", [0, 1, 3])
@pytest.mark.parametrize("repeat", [False, True])
def test_transparent_scope_sibling_loops_carry_latest_value(scope, loop, trips, repeat):
    initial = "x, y = 0, 0\nx, y = 1, 0" if repeat else "x, y = 1, 0"
    source = textwrap.dedent(f"""
        def f(trips):
            for first in pl.range(1):
                with pl.{scope}():
                    INITIAL
            i = 0
            {loop}
                with pl.{scope}():
                    x, y = x + 1, y
                i = i + 1
            return x, y
    """).replace("            INITIAL", textwrap.indent(initial, "            "))
    assert _run_branch_source(source, trips) == (1 + trips, 0)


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
@pytest.mark.parametrize("trips", [0, 1, 3])
@pytest.mark.parametrize("inner_trips", [0, 1])
def test_sibling_loop_carry_survives_skipped_nested_write(loop, inner_loop, trips, inner_trips):
    source = f"""
        def f(trips, inner_trips):
            for first in pl.range(1):
                x, y = 0, 0
                x, y = 1, 0
            i = 0
            {loop}
                k = 0
                {inner_loop}
                    x, y = 9, 0
                    k = k + 1
                x, y = x + 1, y
                i = i + 1
            return x, y
    """
    expected = 10 if trips and inner_trips else 1 + trips
    assert _run_branch_source(source, trips, inner_trips) == (expected, 0)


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


@pytest.mark.parametrize("scope", ["scope", "manual_scope"])
@pytest.mark.parametrize("loop", ["for i in pl.range(trips):", "while i < trips:"])
@pytest.mark.parametrize("trips", [0, 1, 3])
@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize(
    "case", ["increment", "optional_increment", "overwrite", "optional_overwrite", "overwrite_or_increment"]
)
def test_scoped_sibling_carry_through_conditionals(scope, loop, trips, flag, case):
    then = "x, y = 9, 0" if "overwrite" in case else "x, y = x + 1, y"
    other = (
        "pass"
        if case.startswith("optional")
        else "x, y = 10, 0"
        if case == "overwrite"
        else "x, y = x + 2, y"
    )
    source = f"""
        def f(trips, flag):
            for first in pl.range(1):
                with pl.{scope}():
                    x, y = 0, 0
                    x, y = 1, 0
            i = 0
            {loop}
                if flag:
                    {then}
                else:
                    {other}
                i = i + 1
            return x, y
    """
    expected = 1
    for _ in range(trips):
        if flag:
            expected = 9 if "overwrite" in case else expected + 1
        elif not case.startswith("optional"):
            expected = 10 if case == "overwrite" else expected + 2
    assert _run_branch_source(source, trips, flag) == (expected, 0)


@pytest.mark.parametrize("scope", ["scope", "manual_scope"])
@pytest.mark.parametrize("loop", ["for i in pl.range(trips):", "while i < trips:"])
@pytest.mark.parametrize("inner_loop", ["for k in pl.range(inner_trips):", "while k < inner_trips:"])
@pytest.mark.parametrize("trips", [0, 1, 3])
@pytest.mark.parametrize("inner_trips", [0, 2])
def test_scoped_sibling_carry_only_updated_in_nested_loop(scope, loop, inner_loop, trips, inner_trips):
    source = f"""
        def f(trips, inner_trips):
            for first in pl.range(1):
                with pl.{scope}():
                    x, y = 0, 0
                    x, y = 1, 0
            i = 0
            {loop}
                k = 0
                {inner_loop}
                    x, y = x + 1, y
                    k = k + 1
                i = i + 1
            return x, y
    """
    assert _run_branch_source(source, trips, inner_trips) == (1 + trips * inner_trips, 0)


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
@pytest.mark.parametrize("trips", [0, 2])
def test_nested_loop_shadow_does_not_replace_sibling_alias(loop, trips):
    source = f"""
        def f(trips):
            for first in pl.range(1):
                with pl.manual_scope():
                    x = 0
                    x = 1
            i = 0
            {loop}
                for x in pl.range(2):
                    x = x + 7
                i = i + 1
            return x
    """
    assert _run_branch_source(source, trips) == 1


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
def test_known_shape_guard_preserves_sibling_loop_carry(loop, manual, guard_tensor):
    initial = "y, z = 0.0, 0.0\ny, z = 1.0, 0.0"
    if manual:
        initial = "with pl.manual_scope():\n" + textwrap.indent(initial, "    ")
    source = textwrap.dedent(f"""
        def f(a):
            alias = a
            alias = a
            for setup in pl.unroll(1):
                INITIAL
            i = 0
            {loop}
                if {guard_tensor}.shape[0] == 64:
                    y, z = y + 1.0, 0.0
                i = i + 1
            return y
    """).replace("        INITIAL", textwrap.indent(initial, "        "))
    assert _run_branch_source(source, SimpleNamespace(shape=(64, 32))) == 4.0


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


@pytest.mark.parametrize("loop", ["for i in pl.range(trips):", "while i < trips:"])
@pytest.mark.parametrize("trips", [0, 1, 3])
@pytest.mark.parametrize("flag", [False, True])
def test_break_shape_write_keeps_zero_trip_predecessor(loop, trips, flag):
    source = f"""
        def f(a, trips, flag):
            n = a.shape[0]
            i = 0
            {loop}
                i = i + 1
                if flag:
                    n = 7
                    break
            return n
    """
    assert _run_branch_source(source, SimpleNamespace(shape=(64, 32)), trips, flag) == (
        7 if trips and flag else 64
    )


@pytest.mark.parametrize("loop", ["for i in pl.range(trips):", "while i < trips:"])
@pytest.mark.parametrize("trips", [0, 1, 2])
def test_inner_break_writes_reach_outer_iteration(loop, trips):
    source = f"""
        def f(a, b, trips):
            x = a
            n = a.shape[0]
            i = 0
            {loop}
                i = i + 1
                for inner in pl.range(2):
                    x = b
                    break
                if x.shape[0] != 64:
                    n = 1
            return n
    """
    a, b = SimpleNamespace(shape=(64, 32)), SimpleNamespace(shape=(16, 32))
    assert _run_branch_source(source, a, b, trips) == (1 if trips else 64)


@pytest.mark.parametrize(
    "expression,dtype_name,error",
    [
        ("~flag", "FP32", "requires integer dtype"),
        ("flag & 1", "FP32", "requires integer dtype"),
        ("flag + other", "FP32", "requires same numeric dtype category"),
        ("flag == True", "BOOL", "does not accept bool dtype"),
        ("flag != False", "BOOL", "does not accept bool dtype"),
        ("flag == (flag != False)", "BOOL", "does not accept bool dtype"),
    ],
)
@pytest.mark.parametrize("suffix", ["or True", "and False"])
def test_boolean_suffix_preserves_scalar_type_errors(expression, dtype_name, error, suffix):
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.{dtype_name}],
                  other: pl.Scalar[pl.INDEX]):
            with pl.at(level=pl.Level.CORE_GROUP):
                if ({expression}) {suffix}:
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "out", "flag", "other"],
        tensor_meta={"a": meta, "out": meta},
        scalar_dtypes={"flag": getattr(DataType, dtype_name), "other": DataType.INDEX},
    )
    with pytest.raises(ParserSyntaxError, match=error):
        pl.parse_program(specialize("ScalarTypeError", [ctx]))


def test_boolean_suffix_preserves_rebound_scalar_type_error():
    source = """
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor], flag: pl.Scalar[pl.INDEX], other: pl.Scalar[pl.FP32]):
            flag = other
            with pl.at(level=pl.Level.CORE_GROUP):
                if (~flag) or True:
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry",
        textwrap.dedent(source),
        param_names=["a", "out", "flag", "other"],
        tensor_meta={"a": meta, "out": meta},
        scalar_dtypes={"flag": DataType.INDEX, "other": DataType.FP32},
    )
    with pytest.raises(ParserSyntaxError, match="requires integer dtype"):
        pl.parse_program(specialize("ReboundScalarTypeError", [ctx]))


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


@pytest.mark.parametrize("trips", [0, 1, 2, 3])
@pytest.mark.parametrize("pattern", ["x, y", "[x, y]"])
def test_device_scope_sibling_loop_preserves_incoming_and_carried_values(trips, pattern):
    source = f"""
        def f(a, b, trips):
            for setup in pl.unroll(1):
                with pl.at(level=pl.Level.CORE_GROUP):
                    {pattern} = a, b
                    {pattern} = b, a
            for i in pl.range(trips):
                with pl.at(level=pl.Level.CORE_GROUP):
                    {pattern} = y, y
            return x
    """
    assert _run_branch_source(source, 1, 2, trips) == (1 if trips else 2)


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


@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize("target", ["n", "x"])
def test_pending_shape_unpack_preserves_each_branch_dimension(flag, target):
    source = f"""
        def f(a, b, flag):
            if flag:
                x = b
                x = a
            else:
                x = b
            {target}, m = x.shape
            return {target}, m
    """
    function = ast.parse(textwrap.dedent(source)).body[0]
    assert isinstance(function, ast.FunctionDef)
    transformer = BodyTransformer(
        tensor_meta={"a": TensorMeta((16, 32), DataType.FP32), "b": TensorMeta((16, 64), DataType.FP32)},
        dep_names=set(),
        param_names=["a", "b", "flag"],
        initial_used_names={
            item.id
            for item in ast.walk(function)
            if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store)
        },
    )
    function.body = transformer.transform_body(function.body)
    namespace = {"pl": SimpleNamespace(tensor=SimpleNamespace(dim=lambda tensor, axis: tensor.shape[axis]))}
    exec(ast.unparse(ast.fix_missing_locations(function)), namespace)
    assert namespace["f"](SimpleNamespace(shape=(16, 32)), SimpleNamespace(shape=(16, 64)), flag) == (
        16,
        32 if flag else 64,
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


@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize("pattern", ["n, m", "[n, m]"])
@pytest.mark.parametrize("setup", ["pass", "m = 7\n    m = 1"])
def test_projected_shape_preserves_reads_before_outer_target_update(flag, pattern, setup):
    source = f"""
def f(a, b, m, flag):
    {setup}
    with pl.at(level=pl.Level.CORE_GROUP):
        if flag:
            x = b
            x = a
        else:
            x = b
        before = m
        {pattern} = x.shape
        return before, m
"""
    meta = {"a": TensorMeta((16, 32), DataType.INT32), "b": TensorMeta((16, 64), DataType.INT32)}
    assert _run_branch_source(
        source, SimpleNamespace(shape=(16, 32)), SimpleNamespace(shape=(16, 64)), 1, flag, tensor_meta=meta
    ) == (1, 32 if flag else 64)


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


@pytest.mark.parametrize("control", ["break", "continue"])
@pytest.mark.parametrize("flag", [False, True])
def test_nonempty_loop_control_keeps_path_before_overwrite(control, flag):
    source = f"""
        def f(a, b, flag):
            if flag:
                x = a
                x = b
            else:
                x = a
            for i in pl.range(2):
                if flag:
                    {control}
                x = a
            return x
    """
    assert _run_branch_source(source, 1, 2, flag) == (2 if flag else 1)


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


@pytest.mark.parametrize("trips", [0, 1])
@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize("unpack", [False, True])
def test_nonempty_scoped_loop_late_continue_keeps_latest_overwrite(trips, flag, unpack):
    first = "x, y = a, a" if unpack else "x = a"
    second = "x, y = b, b" if unpack else "x = b"
    source = f"""
        def f(a, b, flag, trips):
            if flag:
                {first}
                {second}
            else:
                {first}
            for prior in pl.range(trips):
                {first}
            with pl.manual_scope():
                for i in pl.range(2):
                    if i == 1:
                        continue
                    {first}
            return x
    """
    assert _run_branch_source(source, 1, 2, flag, trips) == 1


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


@pytest.mark.parametrize(
    "bound,guard,control,trips,incoming",
    [
        ("2", "flag", "continue", 0, True),
        ("2", "flag", "break", 0, True),
        ("1", "i == 0", "continue", 0, True),
        ("2", "i == 0", "break", 0, True),
        ("trips", "i == 1", "continue", 0, True),
        ("trips", "i == 1", "continue", 2, False),
    ],
)
@pytest.mark.parametrize("flag", [False, True])
def test_first_iteration_proof_keeps_observable_predecessor(bound, guard, control, trips, incoming, flag):
    source = f"""
        def f(a, b, flag, trips):
            with pl.manual_scope():
                if flag:
                    x = a
                    x = b
                else:
                    x = a
            for i in pl.range({bound}):
                if {guard}:
                    {control}
                x = a
            return x
    """
    assert _run_branch_source(source, 1, 2, flag, trips) == (2 if flag and incoming else 1)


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


@pytest.mark.parametrize("spmd", [False, True])
def test_repeated_multi_output_submit_preserves_unpack_shape(spmd):
    @pl.jit.incore
    def kernel(
        a: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
        b: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
    ):
        a = pl.store(pl.add(pl.load(a, [0, 0], [16, 16]), 1.0), [0, 0], a)
        b = pl.store(pl.add(pl.load(b, [0, 0], [16, 16]), 2.0), [0, 0], b)
        return b, a

    @pl.jit
    def entry(
        a: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
        b: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
    ):
        x, y = a, b
        if spmd:
            (x, y), done = pl.spmd_submit(kernel, x, y, core_num=1)
            (x, y), done = pl.spmd_submit(kernel, x, y, core_num=1, deps=[done])
        else:
            (x, y), done = pl.submit(kernel, x, y)
            (x, y), done = pl.submit(kernel, x, y, deps=[done])
        return x, y

    assert entry.compile(config=RunConfig(backend_type=BackendType.Ascend910)).program is not None


@pytest.mark.parametrize("condition", ["1 + 1", "1 - 1", "1.0 + 1.0", "-(1 + 1)"])
@pytest.mark.parametrize("statement", ["if", "while"])
def test_numeric_condition_expression_preserves_type_error(condition, statement):
    source = f"""
        def entry(a: pl.Tensor, out: pl.Out[pl.Tensor]):
            with pl.at(level=pl.Level.CORE_GROUP):
                {statement} {condition}:
                    pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], out)
            return out
    """
    meta = TensorMeta((16, 16), DataType.FP32)
    ctx = _make_ctx(
        "entry", textwrap.dedent(source), param_names=["a", "out"], tensor_meta={"a": meta, "out": meta}
    )
    with pytest.raises(ParserTypeError, match="condition must be a Bool-typed scalar"):
        pl.parse_program(specialize("NumericConditionExpression", [ctx]))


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


@pytest.mark.parametrize("loop", ["for i in pl.range(trips):", "while i < trips:"])
@pytest.mark.parametrize("nested, inner_trips", [(False, 1), (True, 0), (True, 1)])
@pytest.mark.parametrize("trips", [0, 2])
@pytest.mark.parametrize("flag", [False, True])
def test_loop_overwrite_keeps_observed_zero_trip_join(loop, nested, inner_trips, trips, flag):
    write = "x = 9\nobserved = x"
    if nested:
        write = "for inner in pl.range(inner_trips):\n" + textwrap.indent(write, "    ")
    source = textwrap.dedent(f"""
        def f(trips, inner_trips, flag):
            if flag:
                x, y = 1, 0
                x, y = 3, 0
            else:
                x, y = 2, 0
            i = 0
            {loop}
                WRITE
                i = i + 1
            return x
    """).replace("        WRITE", textwrap.indent(write, "        "))
    expected = 9 if trips and inner_trips else 3 if flag else 2
    assert _run_branch_source(source, trips, inner_trips, flag) == expected


@pytest.mark.parametrize("bounds, expected", [("3", 3), ("3, 0, -1", 6), ("0, 4, 2", 2)])
def test_empty_loop_detection_preserves_nonempty_ranges(bounds, expected):
    source = f"""
        def f():
            total = 0
            for i in pl.range({bounds}):
                total = total + i
            return total
    """
    assert _run_branch_source(source) == expected


@pytest.mark.parametrize("loop", ["for i in pl.range(2):", "while i < 2:"])
@pytest.mark.parametrize("flag", [False, True])
def test_nested_loop_overwrite_keeps_previous_outer_iteration(loop, flag):
    source = f"""
        def f(flag):
            if flag:
                x, y = 1, 0
                x, y = 3, 0
            else:
                x, y = 2, 0
            inner_trips = 1
            i = 0
            {loop}
                for inner in pl.range(inner_trips):
                    x = 9
                inner_trips = 0
                i = i + 1
            return x
    """
    assert _run_branch_source(source, flag) == 9


def test_empty_loop_detection_preserves_zero_step_error():
    with pytest.raises(ValueError, match="range.*must not be zero"):
        _run_branch_source("""
            def f():
                for i in pl.range(0, 0, 0):
                    pass
        """)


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


def test_empty_loop_detection_preserves_effectful_bound():
    calls = []

    def bound():
        calls.append(True)
        return 0

    source = """
        def f(bound):
            result = 7
            for i in pl.range(bound()):
                result = 9
            return result
    """
    assert _run_branch_source(source, bound) == 7
    assert calls == [True]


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
