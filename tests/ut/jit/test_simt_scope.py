# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compile public SIMT authoring through the complete JIT pipeline."""

import ast
import json
import os
import re
import runpy
import subprocess
import sys
import textwrap
from pathlib import Path

import pypto.language as pl
import pytest
from pypto import CacheConfig, DataType, backend, ir, passes
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.ir.compiled_program import CompiledProgram
from pypto.jit import decorator
from pypto.jit._specialize_body import BodyTransformer
from pypto.jit._specialize_types import TensorMeta
from pypto.jit.specializer import SpecializeContext, specialize
from pypto.runtime import ExecutionMode, RunConfig


@pl.jit.aiv
def scope_copy(
    src: pl.Tensor[[1, 32], pl.FP32],
    dst: pl.InOut[pl.Tensor[[1, 32], pl.FP32]],
    n: pl.Scalar[pl.INT32],
):
    with pl.simt_scope(dims=(32, 1, 1)):
        i = pl.simt.thread_idx(pl.simt.Axis.X)
        if i < n:
            value = pl.simt.load(src, (0, i))
            pl.simt.store(dst, (0, i), value)
    return dst


@pl.jit
def scope_entry(
    src: pl.Tensor[[1, 32], pl.FP32],
    dst: pl.InOut[pl.Tensor[[1, 32], pl.FP32]],
    n: pl.Scalar[pl.INT32],
):
    return scope_copy(src, dst, n)


@pytest.mark.parametrize("use_ptoas", [False, True], ids=["diagnostic", "executable"])
def test_public_jit_scope_full_compile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_ptoas: bool):
    if use_ptoas:
        if find_ptoas_binary() is None:
            pytest.skip("PTOAS is unavailable; use --require-ptoas to make this an error")
    else:
        monkeypatch.setattr(decorator, "_ptoas_available", lambda: False)
    backend.reset_for_testing()
    try:
        compiled = scope_entry.compile(
            config=RunConfig(
                backend_type=backend.BackendType.Ascend950,
                execution_mode=ExecutionMode.ONBOARD,
                cache_config=CacheConfig(enabled=False),
                save_kernels_dir=str(tmp_path),
                dump_passes=True,
            ),
        )
        assert isinstance(compiled, CompiledProgram)
        artifact_dir = "vpto" if use_ptoas else "kernels"
        helpers = list((tmp_path / artifact_dir).rglob("*.pto"))
        assert len(helpers) == 1
        text = helpers[0].read_text()
        assert "pto.simt_entry" in text
        assert "pto.simt_launch" in text
        assert "pto.ldg" in text and "pto.stg" in text
        if use_ptoas:
            manifest = json.loads(helpers[0].with_name("manifest.json").read_text())
            assert manifest["helpers"][0]["kind"] == "simt"
        else:
            assert not (tmp_path / "vpto").exists()
    finally:
        backend.reset_for_testing()


def test_jit_aiv_specialize_preserves_transient_scope():
    lowered = scope_entry.specialize()
    kernel = lowered.get_function("scope_copy")
    assert kernel is not None and kernel.func_type == ir.FunctionType.AIV
    scopes: list[ir.SimtScopeStmt] = []

    class Collector(ir.IRVisitor):
        def visit_simt_scope_stmt(self, op: ir.SimtScopeStmt) -> None:
            scopes.append(op)

    Collector().visit_program(lowered)
    assert len(scopes) == 1


@pl.jit.aiv
def shape_shadow_scope(
    src: pl.Tensor[[1, 32], pl.FP32],
    dst: pl.InOut[pl.Tensor[[1, 32], pl.FP32]],
    n: pl.Scalar[pl.INT32],
):
    with pl.simt_scope(dims=(32, 1, 1)):
        # JIT resolves this fixed Tensor annotation before visiting the body.
        n = src.shape[1]  # pyright: ignore[reportOptionalSubscript]
        pl.simt.store(dst, (0, 0), pl.cast(n, pl.FP32))
    with pl.simt_scope(dims=(32, 1, 1)):
        tid = pl.simt.thread_idx(pl.simt.Axis.X)
        if tid < n:
            value = pl.simt.load(src, (0, tid))
            pl.simt.store(dst, (0, tid), value)
    return dst


@pl.jit.aiv
def loaded_tile_scope(src: pl.Tensor[[1, 32], pl.FP32]):
    local = pl.tile.create([1, 32], pl.FP32)
    for i in pl.range(2):
        local = pl.tile.load(src, [0, 0], [1, 32])
        with pl.simt_scope(dims=(32, 1, 1)):
            pl.simt.store(local, (0, 0), pl.const(1.0, pl.FP32))


def test_jit_shape_shadow_keeps_runtime_guard():
    lowered = shape_shadow_scope.specialize()
    kernel = lowered.get_function("shape_shadow_scope")
    assert kernel is not None
    conditions: list[ir.Expr] = []

    class Collector(ir.IRVisitor):
        def visit_if_stmt(self, op: ir.IfStmt) -> None:
            conditions.append(op.condition)

    Collector().visit_program(lowered)
    assert len(conditions) == 1
    # The first scope folds n to 32 locally. The later guard must still use
    # the caller's runtime parameter, otherwise partial-tail bounds are lost.
    assert isinstance(conditions[0], ir.Lt)
    assert conditions[0].right is kernel.params[2]


def test_jit_loaded_tile_reassignment_can_be_captured():
    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend950)
    try:
        outlined = passes.outline_simt_scopes()(loaded_tile_scope.specialize())
        assert any(fn.func_type == ir.FunctionType.SIMT for fn in outlined.functions.values())
    finally:
        backend.reset_for_testing()


@pytest.mark.parametrize(
    "assignment",
    [
        "n = pl.simt.thread_idx(pl.simt.Axis.X)",
        "n: pl.Scalar[pl.INDEX] = pl.simt.thread_idx(pl.simt.Axis.X)",
        "m = n = pl.simt.thread_idx(pl.simt.Axis.X)",
        "n = n - 1",
    ],
)
def test_private_reassignment_invalidates_shape_fold(assignment):
    tree = ast.parse(f"""
n = src.shape[1]
with pl.simt_scope(dims=(32, 1, 1)):
    {assignment}
    pl.simt.store(dst, (0, n), pl.const(1.0, pl.FP32))
after = n
""")
    transformer = BodyTransformer(
        tensor_meta={"src": TensorMeta(shape=(1, 32), dtype=DataType.FP32)},
        dep_names=set(),
        param_names=["src", "dst"],
    )
    transformed = transformer.visit(tree)
    assert isinstance(transformed, ast.Module)
    scope = transformed.body[0]
    assert isinstance(scope, ast.With)
    store = scope.body[-1]
    assert isinstance(store, ast.Expr) and isinstance(store.value, ast.Call)
    offsets = store.value.args[1]
    assert isinstance(offsets, ast.Tuple)
    assert isinstance(offsets.elts[1], ast.Name) and offsets.elts[1].id == "n"
    after = transformed.body[1]
    assert isinstance(after, ast.Assign)
    assert isinstance(after.value, ast.Constant) and after.value.value == 32
    if assignment == "n = n - 1":
        initial, assigned = scope.body[:2]
        assert isinstance(initial, ast.Assign) and isinstance(initial.value, ast.Constant)
        assert initial.value.value == 32
        assert isinstance(assigned, ast.Assign) and isinstance(assigned.value, ast.BinOp)
        assert isinstance(assigned.value.left, ast.Name) and assigned.value.left.id == "n"


@pl.jit.aiv
def conditional_shape_rebind(src: pl.Tensor[[1, 32], pl.FP32], dst: pl.InOut[pl.Tensor[[1, 32], pl.FP32]]):
    # The fixed Tensor annotation supplies shape before JIT visits this body.
    n = src.shape[1]  # pyright: ignore[reportOptionalSubscript]
    with pl.simt_scope(dims=(32, 1, 1)):
        tid = pl.simt.thread_idx(pl.simt.Axis.X)
        if tid < 16:
            # Shape extents use INDEX; preserve the private binding's type.
            n = pl.cast(tid, pl.INDEX)
        if n < 32:
            pl.simt.store(dst, (0, n), pl.const(1.0, pl.FP32))
    with pl.simt_scope(dims=(32, 1, 1)):
        pl.simt.store(dst, (0, n - 32), pl.const(1.0, pl.FP32))
    return dst


def test_simt_private_assignment_does_not_merge_with_sibling_branch():
    @pl.jit.aiv
    def kernel(dst: pl.InOut[pl.Tensor[[1, 4], pl.FP32]], flag: pl.Scalar[pl.BOOL]):
        if flag:
            x = 1
            with pl.simt_scope(dims=(1, 1, 1)):
                pl.simt.store(dst, (0, x), pl.const(1.0, pl.FP32))
        else:
            with pl.simt_scope(dims=(1, 1, 1)):
                x = 2
                pl.simt.store(dst, (0, x), pl.const(1.0, pl.FP32))
        return dst

    func = kernel.specialize().get_function("kernel")
    assert func is not None and isinstance(func.body, ir.SeqStmts)
    branch = func.body.stmts[0]
    assert isinstance(branch, ir.IfStmt)
    then_x, _ = ir.flatten_to_stmts(branch.then_body.stmts)
    (simt,) = ir.flatten_to_stmts(branch.else_body.stmts)
    assert isinstance(simt, ir.SimtScopeStmt) and isinstance(then_x, ir.AssignStmt)
    private_x, store = ir.flatten_to_stmts(simt.body)
    assert isinstance(private_x, ir.AssignStmt) and isinstance(store, ir.EvalStmt)
    assert isinstance(store.expr, ir.Call) and isinstance(store.expr.args[1], ir.MakeTuple)
    assert store.expr.args[1].elements[1].same_as(private_x.var)
    assert not private_x.var.same_as(then_x.var)


def test_simt_private_type_change_does_not_rebind_loop_input():
    @pl.jit.aiv
    def kernel(dst: pl.InOut[pl.Tensor[[1, 4], pl.FP32]], count: pl.Scalar[pl.INDEX]):
        x = 1
        while x < count:
            with pl.simt_scope(dims=(1, 1, 1)):
                x = pl.const(2, pl.INT32)
                pl.simt.store(dst, (0, x), pl.const(1.0, pl.FP32))
            x = x + 1
        return dst

    func = kernel.specialize().get_function("kernel")
    assert func is not None and isinstance(func.body, ir.SeqStmts)
    initial_x, loop, _ = func.body.stmts
    assert isinstance(initial_x, ir.AssignStmt) and isinstance(loop, ir.WhileStmt)
    simt, update = ir.flatten_to_stmts(loop.body.stmts)
    assert isinstance(simt, ir.SimtScopeStmt) and isinstance(update, ir.AssignStmt)
    private_x, _ = ir.flatten_to_stmts(simt.body)
    assert isinstance(private_x, ir.AssignStmt)
    assert update.var.same_as(initial_x.var)
    assert not private_x.var.same_as(initial_x.var)


def test_simt_store_target_can_shadow_divergent_outer_binding():
    source = textwrap.dedent("""
        def kernel(dst: pl.InOut[pl.Tensor[[1, 4], pl.FP32]], flag: pl.Scalar[pl.BOOL]):
            x = dst
            if flag:
                x = 1
            with pl.simt_scope(dims=(1, 1, 1)):
                x = 2
                pl.simt.store(dst, (0, x), pl.const(1.0, pl.FP32))
            return dst
    """)
    context = SpecializeContext(
        func_name="kernel",
        source=source,
        func_type="aiv",
        level=None,
        param_names=["dst", "flag"],
        tensor_meta={"dst": TensorMeta((1, 4), DataType.FP32)},
        scalar_dtypes={"flag": DataType.BOOL},
    )
    func = pl.parse_program(specialize("Program", [context])).get_function("kernel")
    assert func is not None and isinstance(func.body, ir.SeqStmts)
    scope = func.body.stmts[-2]
    assert isinstance(scope, ir.SimtScopeStmt)
    private, store = ir.flatten_to_stmts(scope.body)
    assert isinstance(private, ir.AssignStmt) and isinstance(store, ir.EvalStmt)
    assert isinstance(store.expr, ir.Call) and isinstance(store.expr.args[1], ir.MakeTuple)
    assert store.expr.args[1].elements[1].same_as(private.var)


@pytest.mark.parametrize("setup", ["x = dst\n        if flag:\n            x = 1", "x = 1"])
def test_simt_launch_overwrites_incompatible_binding(setup):
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.SIMT)
    def helper(self, dst: pl.InOut[pl.Tensor[[32], pl.FP32]]):
        pl.simt.store(dst, (0,), pl.const(1.0, pl.FP32))

    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, dst: pl.Tensor[[32], pl.FP32], flag: pl.Scalar[pl.BOOL]) -> pl.Tensor[[32], pl.FP32]:
        {setup}
        x = pl.simt.launch(self.helper, dst, block_dims=(32, 1, 1), result_param_indices=(0,))
        return x
""")
    func = program.get_function("kernel")
    assert func is not None and isinstance(func.body, ir.SeqStmts)
    launch, returned = func.body.stmts[-2:]
    assert isinstance(launch, ir.SimtLaunchStmt) and isinstance(returned, ir.ReturnStmt)
    assert returned.value[0].same_as(launch.results[0])
    ir.assert_structural_equal(launch.results[0].type, func.params[0].type)
    passes.run_verifier()(passes.convert_to_ssa()(program))


def test_while_keeps_folded_shape_after_simt_private_write():
    @pl.jit.aiv
    def kernel(
        src: pl.Tensor[[1, 32], pl.FP32],
        dst: pl.InOut[pl.Tensor[[1, 32], pl.FP32]],
        trips: pl.Scalar[pl.INDEX],
    ):
        n = src.shape[1]  # pyright: ignore[reportOptionalSubscript]
        while trips > 0:
            with pl.simt_scope(dims=(1, 1, 1)):
                n = n - 1
                pl.simt.store(dst, (0, n), pl.const(1.0, pl.FP32))
            trips = trips - 1
        for i in pl.unroll(n):
            with pl.simt_scope(dims=(1, 1, 1)):
                pl.simt.store(dst, (0, i), pl.const(0.0, pl.FP32))
        return dst

    bounds = []

    class Collector(ir.IRVisitor):
        def visit_for_stmt(self, op: ir.ForStmt) -> None:
            bounds.append(op.stop)

    Collector().visit_program(kernel.specialize())
    (bound,) = bounds
    assert isinstance(bound, ir.ConstInt) and bound.value == 32


def test_conditional_private_reassignment_materializes_live_in_shape():
    lowered = conditional_shape_rebind.specialize()
    conditions: list[ir.Expr] = []

    class Collector(ir.IRVisitor):
        def visit_if_stmt(self, op: ir.IfStmt) -> None:
            conditions.append(op.condition)
            self.visit_control_flow_body(op.then_body)

    Collector().visit_program(lowered)
    assert len(conditions) == 2
    assert isinstance(conditions[1], ir.Lt)
    assert isinstance(conditions[1].left, ir.Var)
    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend950)
    try:
        outlined = passes.outline_simt_scopes()(lowered)
        assert len([fn for fn in outlined.functions.values() if fn.func_type == ir.FunctionType.SIMT]) == 2
    finally:
        backend.reset_for_testing()


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("control", ["if condition:", "for i in pl.range(0):", "while condition:"])
def test_conditional_shape_reassignment_keeps_scalar_assignments(local, control):
    prefix = "" if local else "n = src.shape[1]\n"
    local_init = "n = src.shape[1]\n    " if local else ""
    tree = ast.parse(f"""
{prefix}with pl.simt_scope(dims=(32, 1, 1)):
    {local_init}{control}
        n = pl.cast(pl.simt.thread_idx(pl.simt.Axis.X), pl.INDEX)
    pl.simt.store(dst, (0, n), pl.const(1.0, pl.FP32))
""")
    transformed = BodyTransformer(
        tensor_meta={"src": TensorMeta(shape=(1, 32), dtype=DataType.FP32)},
        dep_names=set(),
        param_names=["src", "dst", "condition"],
    ).visit(tree)
    assert isinstance(transformed, ast.Module)
    scope = transformed.body[0]
    assert isinstance(scope, ast.With)
    initial = scope.body[0]
    assert isinstance(initial, ast.Assign) and isinstance(initial.value, ast.Constant)
    assert initial.value.value == 32
    store = scope.body[-1]
    assert isinstance(store, ast.Expr) and isinstance(store.value, ast.Call)
    offsets = store.value.args[1]
    assert isinstance(offsets, ast.Tuple)
    assert isinstance(offsets.elts[1], ast.Name) and offsets.elts[1].id == "n"


@pl.jit.aiv
def linear_shape_rebind(src: pl.Tensor[[1, 32], pl.FP32], dst: pl.InOut[pl.Tensor[[1, 32], pl.FP32]]):
    # The fixed Tensor annotation supplies shape before JIT visits this body.
    n = src.shape[1]  # pyright: ignore[reportOptionalSubscript]
    with pl.simt_scope(dims=(32, 1, 1)):
        n = pl.simt.thread_idx(pl.simt.Axis.X)
        pl.simt.store(dst, (0, n), pl.const(1.0, pl.FP32))
    return dst


def test_jit_private_reassignment_uses_thread_index():
    lowered = linear_shape_rebind.specialize()
    stores: list[ir.Call] = []

    class Collector(ir.IRVisitor):
        def visit_call(self, op: ir.Call) -> None:
            if op.op.name == ir.get_op("simt.store").name:
                stores.append(op)

    Collector().visit_program(lowered)
    assert len(stores) == 1
    offsets = stores[0].args[1]
    assert isinstance(offsets, ir.MakeTuple)
    assert isinstance(offsets.elements[1], ir.Var)


@pl.jit.aiv
def zero_loop_shape_rebind(src: pl.Tensor[[1, 32], pl.FP32], dst: pl.InOut[pl.Tensor[[1, 32], pl.FP32]]):
    # The fixed Tensor annotation supplies shape before JIT visits this body.
    n = src.shape[1]  # pyright: ignore[reportOptionalSubscript]
    with pl.simt_scope(dims=(32, 1, 1)):
        for i in pl.range(0):
            n = pl.const(0, pl.INDEX)
        if n < 32:
            pl.simt.store(dst, (0, n), pl.const(1.0, pl.FP32))
    return dst


@pl.jit.aiv
def zero_while_shape_rebind(src: pl.Tensor[[1, 32], pl.FP32], dst: pl.InOut[pl.Tensor[[1, 32], pl.FP32]]):
    # The fixed Tensor annotation supplies shape before JIT visits this body.
    n = src.shape[1]  # pyright: ignore[reportOptionalSubscript]
    with pl.simt_scope(dims=(32, 1, 1)):
        while n < 0:
            n = pl.const(0, pl.INDEX)
        if n < 32:
            pl.simt.store(dst, (0, n), pl.const(1.0, pl.FP32))
    return dst


@pytest.mark.parametrize("kernel", [zero_loop_shape_rebind, zero_while_shape_rebind])
def test_zero_iteration_private_loop_keeps_incoming_shape_value(kernel):
    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend950)
    try:
        outlined = passes.outline_simt_scopes()(kernel.specialize())
        ssa = passes.convert_to_ssa()(outlined)
        properties = passes.IRPropertySet()
        properties.insert(passes.IRProperty.UseAfterDef)
        properties.insert(passes.IRProperty.SSAForm)
        assert not passes.PropertyVerifierRegistry.verify(properties, ssa)
    finally:
        backend.reset_for_testing()


@pl.jit.aiv
def unpacked_shape_rebind(src: pl.Tensor[[1, 32], pl.FP32], dst: pl.InOut[pl.Tensor[[1, 32], pl.FP32]]):
    with pl.simt_scope(dims=(32, 1, 1)):
        # JIT resolves the fixed Tensor annotation before unpacking its shape.
        rows, n = src.shape  # pyright: ignore[reportOptionalIterable]
        tid = pl.simt.thread_idx(pl.simt.Axis.X)
        if tid < 16:
            n = pl.cast(tid, pl.INDEX)
        if n < 32:
            pl.simt.store(dst, (rows - 1, n), pl.const(1.0, pl.FP32))
    return dst


@pl.jit
def unpacked_shape_entry(src: pl.Tensor[[1, 32], pl.FP32], dst: pl.InOut[pl.Tensor[[1, 32], pl.FP32]]):
    return unpacked_shape_rebind(src, dst)


def test_conditional_shape_unpacking_compiles_as_scalars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(decorator, "_ptoas_available", lambda: False)
    backend.reset_for_testing()
    try:
        compiled = unpacked_shape_entry.compile(
            config=RunConfig(
                backend_type=backend.BackendType.Ascend950,
                execution_mode=ExecutionMode.ONBOARD,
                cache_config=CacheConfig(enabled=False),
                save_kernels_dir=str(tmp_path),
            )
        )
        assert isinstance(compiled, CompiledProgram)
        kernels = list((tmp_path / "kernels").rglob("*.pto"))
        assert len(kernels) == 1
        assert "pto.simt_entry" in kernels[0].read_text()
    finally:
        backend.reset_for_testing()


@pytest.mark.parametrize("assignment", ["n = src.shape[0]", "n, width = src.shape"])
@pytest.mark.parametrize("rebind", [False, True], ids=["first-binding", "renamed-binding"])
def test_shape_assignment_supersedes_scalar_binding(assignment, rebind):
    prior_write = "n = n + 2" if rebind else ""
    tree = ast.parse(f"""
with pl.simt_scope(dims=(1, 1, 1)):
    n = pl.simt.thread_idx(pl.simt.Axis.X)
    {prior_write}
    {assignment}
    pl.simt.store(dst, (0, n), pl.const(1.0, pl.FP32))
""")
    transformed = BodyTransformer(
        tensor_meta={"src": TensorMeta(shape=(1, 32), dtype=DataType.FP32)},
        dep_names=set(),
        param_names=["src", "dst"],
    ).visit(tree)
    assert isinstance(transformed, ast.Module)
    scope = transformed.body[0]
    assert isinstance(scope, ast.With)
    store = scope.body[-1]
    assert isinstance(store, ast.Expr) and isinstance(store.value, ast.Call)
    offsets = store.value.args[1]
    assert isinstance(offsets, ast.Tuple)
    index = offsets.elts[1]
    # Resolve the actual store operand without relying on generated alias names.
    # The last shape assignment must replace tid + 2, including after unpacking.
    if isinstance(index, ast.Name):
        definitions = {
            target.id: stmt.value
            for stmt in scope.body
            if isinstance(stmt, ast.Assign)
            for target in stmt.targets
            if isinstance(target, ast.Name)
        }
        index = definitions[index.id]
    assert isinstance(index, ast.Constant) and index.value == 1


@pl.jit.aiv
def renamed_shape_index(src: pl.Tensor[[1, 32], pl.FP32], dst: pl.InOut[pl.Tensor[[1, 32], pl.FP32]]):
    with pl.simt_scope(dims=(1, 1, 1)):
        n = pl.simt.thread_idx(pl.simt.Axis.X)
        n = n + 2
        # The fixed annotation supplies a known shape; this replaces the alias.
        n = src.shape[0]  # pyright: ignore[reportOptionalSubscript]
        pl.simt.store(dst, (0, n), pl.const(1.0, pl.FP32))
    return dst


@pl.jit.aiv
def renamed_shape_unpack(src: pl.Tensor[[1, 32], pl.FP32], dst: pl.InOut[pl.Tensor[[1, 32], pl.FP32]]):
    with pl.simt_scope(dims=(1, 1, 1)):
        n = pl.simt.thread_idx(pl.simt.Axis.X)
        n = n + 2
        # Tuple expansion must replace the current scalar alias as well.
        n, _width = src.shape  # pyright: ignore[reportOptionalIterable]
        pl.simt.store(dst, (0, n), pl.const(1.0, pl.FP32))
    return dst


@pl.jit
def renamed_shape_index_entry(src: pl.Tensor[[1, 32], pl.FP32], dst: pl.InOut[pl.Tensor[[1, 32], pl.FP32]]):
    return renamed_shape_index(src, dst)


@pl.jit
def renamed_shape_unpack_entry(src: pl.Tensor[[1, 32], pl.FP32], dst: pl.InOut[pl.Tensor[[1, 32], pl.FP32]]):
    return renamed_shape_unpack(src, dst)


@pytest.mark.parametrize("entry", [renamed_shape_index_entry, renamed_shape_unpack_entry])
def test_rebound_shape_store_index_full_compile(entry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(decorator, "_ptoas_available", lambda: False)
    backend.reset_for_testing()
    try:
        compiled = entry.compile(
            config=RunConfig(
                backend_type=backend.BackendType.Ascend950,
                execution_mode=ExecutionMode.ONBOARD,
                cache_config=CacheConfig(enabled=False),
                save_kernels_dir=str(tmp_path),
            )
        )
        assert isinstance(compiled, CompiledProgram) and compiled.program is not None
        kernels = list((tmp_path / "kernels").rglob("*.pto"))
        assert len(kernels) == 1 and "pto.stg" in kernels[0].read_text()
        simplified = passes.simplify()(
            passes.convert_to_ssa()(passes.outline_simt_scopes()(compiled.program))
        )
        stores: list[ir.Call] = []

        class Collector(ir.IRVisitor):
            def visit_call(self, op: ir.Call) -> None:
                if op.op.name == ir.get_op("simt.store").name:
                    stores.append(op)

        Collector().visit_program(simplified)
        assert len(stores) == 1
        indices = stores[0].args[1]
        assert isinstance(indices, ir.MakeTuple)
        index = indices.elements[1]
        assert isinstance(index, ir.ConstInt) and index.value == 1
    finally:
        backend.reset_for_testing()


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("entry_name", ["collective_entry", "while_collective_entry"])
def test_public_warp_collectives_native_compile(tmp_path, pytestconfig, entry_name):
    binary = find_ptoas_binary()
    if binary is None:
        pytest.skip("PTOAS is unavailable; use --require-ptoas to make this an error")
    source = Path(__file__).resolve().parents[2] / "st/runtime/vpto/test_simt_collectives_onboard.py"
    pytestconfig.addinivalue_line("markers", "platforms(*ids, reason): supported ST platforms")
    fixture = runpy.run_path(str(source))
    backend.reset_for_testing()
    try:
        compiled = fixture["compile_collectives"](tmp_path, entry=fixture[entry_name])
        assert isinstance(compiled, CompiledProgram)
        helpers = list((tmp_path / "vpto").rglob("*.pto"))
        assert len(helpers) == 1
        text = helpers[0].read_text()
        native_ops = (
            "vote_all",
            "vote_any",
            "vote_uni",
            "vote_ballot",
            "shuffle_idx",
            "shuffle_up",
            "shuffle_down",
            "shuffle_bfly",
            "redux_addi",
            "redux_mini",
            "redux_maxi",
            "redux_addf",
            "redux_minf",
            "redux_maxf",
        )
        is_while = entry_name == "while_collective_entry"
        for op in ("vote_any",) if is_while else native_ops:
            assert f"pto.{op} " in text
        if not is_while:
            assert " signed : i32" in text
        # Collectives must remain within the divergent branch after the full
        # PyPTO pass pipeline; their implicit active mask is part of the input.
        helper_body = text[text.index("pto.simt_entry") :]
        if is_while:
            assert (
                helper_body.index("scf.while")
                < helper_body.index("pto.vote_any")
                < helper_body.index("scf.condition")
            )
        else:
            assert helper_body.index("scf.if") < helper_body.index("pto.vote_all")
        output = tmp_path / "collectives.ll"
        result = subprocess.run(
            [
                binary,
                str(helpers[0]),
                "--pto-arch=a5",
                "--pto-backend=vpto",
                "--emit-vpto-llvm-ir",
                "-o",
                str(output),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        llvm = output.read_text()
        intrinsics = (
            "vote.all",
            "vote.any",
            "vote.uni",
            "vote.ballot",
            *(f"shfl.{mode}.{dtype}" for mode in ("idx", "up", "down", "bfly") for dtype in ("i32", "f32")),
            "redux.add.s32",
            "redux.min.s32",
            "redux.max.s32",
            "redux.add.f32",
            "redux.min.f32",
            "redux.max.f32",
        )
        # Match calls in the exported function. Declarations alone do not show
        # that PTOAS preserved the active lanes of each collective.
        function = re.search(r"^define [^\n]*\bsimt_entry\b[^\n]*\{\n(.*?)^}", llvm, re.M | re.S)
        assert function is not None
        body = function[1]
        label = r"[\w.$-]+"
        entry, *labeled_blocks = re.split(rf"^({label}):[^\n]*\n", body, flags=re.M)
        blocks = dict(zip(labeled_blocks[::2], labeled_blocks[1::2], strict=True))
        active_branch = re.search(rf"^  br i1 [^,\n]+, label %({label}), label %{label}$", entry, re.M)
        assert active_branch is not None
        collective_block = blocks[active_branch[1]]

        if is_while:
            # The loop must recalculate the vote and branch on its result on
            # every active iteration. Follow the emitted edges rather than SSA numbers.
            header_edge = re.search(rf"^  br label %({label})$", collective_block, re.M)
            assert header_edge is not None
            collective_block = blocks[header_edge[1]]
            vote = re.search(rf"^  (%{label}) = call i1 @llvm\.hivm\.vote\.any\(", collective_block, re.M)
            assert vote is not None
            loop_branch = re.search(
                rf"^  br i1 {re.escape(vote[1])}, label %({label}), label %{label}$", collective_block, re.M
            )
            assert loop_branch is not None
            assert re.search(rf"^  br label %{re.escape(header_edge[1])}$", blocks[loop_branch[1]], re.M)

        intrinsic_call = r"\bcall\b[^\n]*@llvm\.hivm\.((?:vote|shfl|redux)\.[\w.]+)\("
        guarded_calls = re.findall(intrinsic_call, collective_block)
        assert sorted(guarded_calls) == sorted(("vote.any",) if is_while else intrinsics)
        assert re.findall(intrinsic_call, body) == guarded_calls
        assert "asm " not in llvm
    finally:
        backend.reset_for_testing()


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("entry_name", ["atomic_entry", "barrier_entry", "integer_entry", "floating_entry"])
def test_public_atomics_native_compile(tmp_path, pytestconfig, entry_name):
    binary = find_ptoas_binary()
    if binary is None:
        pytest.skip("PTOAS is unavailable; use --require-ptoas to make this an error")
    edges = entry_name in {"integer_entry", "floating_entry"}
    filename = "test_simt_atomic_edges_onboard.py" if edges else "test_simt_atomics_onboard.py"
    source = Path(__file__).resolve().parents[2] / "st/runtime/vpto" / filename
    pytestconfig.addinivalue_line("markers", "platforms(*ids, reason): supported ST platforms")
    fixture = runpy.run_path(str(source))
    backend.reset_for_testing()
    try:
        fixture["compile_case"](tmp_path, entry=fixture[entry_name])
        helpers = list((tmp_path / "vpto").rglob("*.pto"))
        assert len(helpers) == 1
        text = helpers[0].read_text()
        if entry_name == "atomic_entry":
            for op in ("add", "min", "max", "exch", "cas"):
                assert f"pto.atomic_{op} " in text
            # Four storage targets, each with a consumed and an ignored Add.
            assert text.count("pto.atomic_add ") == 8
            assert " signed :" in text and "!pto.ptr<i32, ub>" in text
        elif not edges:
            assert "pto.syncthreads" in text
        if not edges:
            assert "pto.threadfence" in text and "pto.threadfence_block" in text
        result = subprocess.run(
            [
                binary,
                str(helpers[0]),
                "--pto-arch=a5",
                "--pto-backend=vpto",
                "--emit-vpto-llvm-ir",
                "-o",
                str(tmp_path / "atomics.ll"),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        llvm = (tmp_path / "atomics.ll").read_text()
        if not edges:
            assert "call void @llvm.hivm.fence.workitems()" in llvm
            assert "call void @llvm.hivm.fenceblock.workitems()" in llvm
        if entry_name == "barrier_entry":
            assert "call void @llvm.hivm.sync.workitems()" in llvm
        if entry_name == "atomic_entry":
            for space in ("G", "S"):
                for dtype in ("s32", "fp32"):
                    for op in ("ADD", "MIN", "MAX", "EXCH", "CAS"):
                        assert f"@llvm.hivm.atom.{op}.{space}.{dtype}(" in llvm
    finally:
        backend.reset_for_testing()


@pytest.mark.ptoas_compile
def test_atomic_nd_address_and_nested_calls_native(tmp_path, pytestconfig):
    binary = find_ptoas_binary()
    if binary is None:
        pytest.skip("PTOAS is unavailable; use --require-ptoas to make this an error")
    source = Path(__file__).resolve().parents[2] / "st/runtime/vpto/test_simt_atomic_regressions_onboard.py"
    pytestconfig.addinivalue_line("markers", "platforms(*ids, reason): supported ST platforms")
    fixture = runpy.run_path(str(source))
    backend.reset_for_testing()
    try:
        fixture["compile_case"](tmp_path)
        helpers = list((tmp_path / "vpto").rglob("*.pto"))
        assert len(helpers) == 1
        text = helpers[0].read_text()
        assert text.count("pto.atomic_add ") == 12
        # The while condition must still perform an atomic on each evaluation.
        conditions = re.findall(r"scf\.while.*?scf\.condition", text, re.DOTALL)
        assert [condition.count("pto.atomic_add ") for condition in conditions] == [
            1,
            1,
            1,
            2,
            0,
            0,
            0,
            0,
            0,
            0,
        ]
        # Reusing the prior while counter must bind the copy loop's induction
        # variable, not a stale scalar alias from before the for statement.
        copy_loop = re.search(r"scf\.for (%\w+) =.*?\n(.*?)\n    }", text, re.DOTALL)
        assert copy_loop is not None
        assert f"{copy_loop.group(1)}, %c96_index" in copy_loop.group(2)
        result = subprocess.run(
            [
                binary,
                str(helpers[0]),
                "--pto-arch=a5",
                "--pto-backend=vpto",
                "--emit-vpto-llvm-ir",
                "-o",
                str(tmp_path / "regression.ll"),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        llvm = (tmp_path / "regression.ll").read_text()
        assert "i64 167" in llvm
        assert "i64 34" not in llvm
        assert llvm.count("call i32 @llvm.hivm.atom.ADD.") == 12
        # Include unselected tuple elements and verify order, not just count.
        exchanges = [line for line in llvm.splitlines() if "call i32 @llvm.hivm.atom.EXCH." in line]
        assert len(exchanges) == 7
        values = []
        for line in exchanges:
            match = re.search(r", i32 (\d+)[,)]", line)
            assert match is not None, line
            values.append(int(match.group(1)))
        assert values == [7, 1, 2, 1, 2, 1, 2]
    finally:
        backend.reset_for_testing()


@pytest.mark.ptoas_compile
def test_public_math_native_compile(tmp_path, pytestconfig):
    binary = find_ptoas_binary()
    if binary is None:
        pytest.skip("PTOAS is unavailable; use --require-ptoas to make this an error")
    source = Path(__file__).resolve().parents[2] / "st/runtime/vpto/test_simt_math_onboard.py"
    pytestconfig.addinivalue_line("markers", "platforms(*ids, reason): supported ST platforms")
    fixture = runpy.run_path(str(source))
    backend.reset_for_testing()
    try:
        compiled = fixture["compile_math"](tmp_path)
        assert isinstance(compiled, CompiledProgram)
        helpers = list((tmp_path / "vpto").rglob("*.pto"))
        assert len(helpers) == 1
        text = helpers[0].read_text()
        for op in (
            "absf",
            "minf",
            "maxf",
            "exp",
            "log",
            "sqrt",
            "sin",
            "cos",
            "ceil",
            "floor",
            "rint",
            "round",
            "pow",
            "fma",
            "prmt",
            "mulhi",
            "ftoi",
            "itof",
        ):
            assert f"pto.{op} " in text
        output = tmp_path / "math.ll"
        result = subprocess.run(
            [
                binary,
                str(helpers[0]),
                "--pto-arch=a5",
                "--pto-backend=vpto",
                "--emit-vpto-llvm-ir",
                "-o",
                str(output),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        llvm = output.read_text()
        for intrinsic in (
            "fp32.to.s32",
            "fp32.to.u32",
            "s32.to.fp32",
            "u32.to.fp32",
            "prmt",
            "mulhi.i",
            "mulhi.ui",
        ):
            assert f"@llvm.hivm.{intrinsic}" in llvm
        assert "@llvm.fma.f32" in llvm
    finally:
        backend.reset_for_testing()


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("use_ballot", [True, False], ids=["ballot", "scan"])
def test_public_compaction_native_compile(tmp_path, use_ballot):
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is unavailable; use --require-ptoas to make this an error")
    example = Path(__file__).resolve().parents[3] / "examples/advanced/04_simt_compaction.py"
    compact = runpy.run_path(str(example))["compact"]
    backend.reset_for_testing()
    try:
        compiled = compact.compile(
            USE_BALLOT=use_ballot,
            config=RunConfig(
                backend_type=backend.BackendType.Ascend950,
                execution_mode=ExecutionMode.ONBOARD,
                cache_config=CacheConfig(enabled=False),
                save_kernels_dir=str(tmp_path),
            ),
        )
        assert isinstance(compiled, CompiledProgram)
        helpers = list((tmp_path / "vpto").rglob("*.pto"))
        assert len(helpers) == 1
        text = helpers[0].read_text()
        assert "pto.ldg" in text and "pto.stg" in text
        assert "pto.shuffle_idx" in text
        assert ("pto.vote_ballot" in text) == use_ballot
        assert ("pto.shuffle_up" in text) != use_ballot
    finally:
        backend.reset_for_testing()


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("use_simt", [True, False], ids=["simt", "simd"])
def test_public_row_update_native_compile(tmp_path, use_simt):
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is unavailable; use --require-ptoas to make this an error")
    example = Path(__file__).resolve().parents[3] / "examples/advanced/06_simt_row_update.py"
    entry = runpy.run_path(str(example))["row_update"]
    backend.reset_for_testing()
    try:
        compiled = entry.compile(
            USE_SIMT=use_simt,
            config=RunConfig(
                backend_type=backend.BackendType.Ascend950,
                execution_mode=ExecutionMode.ONBOARD,
                cache_config=CacheConfig(enabled=False),
                save_kernels_dir=str(tmp_path),
            ),
        )
        assert isinstance(compiled, CompiledProgram)
        manifests = list((tmp_path / "vpto").rglob("manifest.json"))
        assert len(manifests) == 1
        helpers = json.loads(manifests[0].read_text())["helpers"]
        assert len(helpers) == 1
        assert (helpers[0]["kind"] == "simt") == use_simt
        source = "\n".join(p.read_text() for p in (tmp_path / "vpto").rglob("*.pto"))
        assert ("pto.simt_launch" in source) == use_simt
        assert ("pto.vmi." in source) != use_simt
    finally:
        backend.reset_for_testing()


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("dims", [(n, 1, 1) for n in (1, 256, 257, 512, 513, 1024, 1025, 2048)] + [(8, 4, 8)])
def test_public_strided_simt_compile(tmp_path, dims):
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is unavailable; use --require-ptoas to make this an error")
    example = Path(__file__).resolve().parents[3] / "examples/advanced/07_simt_strided_copy.py"
    entry = runpy.run_path(str(example))["strided_copy"]
    backend.reset_for_testing()
    try:
        compiled = entry.compile(
            X=dims[0],
            Y=dims[1],
            Z=dims[2],
            config=RunConfig(
                backend_type=backend.BackendType.Ascend950,
                execution_mode=ExecutionMode.ONBOARD,
                cache_config=CacheConfig(enabled=False),
                save_kernels_dir=str(tmp_path),
            ),
        )
        assert isinstance(compiled, CompiledProgram)
        helpers = list((tmp_path / "vpto").rglob("*.pto"))
        assert len(helpers) == 1
        native = helpers[0].read_text()
        threads = dims[0] * dims[1] * dims[2]
        registers = 128 if threads <= 256 else 64 if threads <= 512 else 32 if threads <= 1024 else 16
        assert f"pto.simt_max_threads = {threads}" in native
        assert f"pto.simt_max_regs = {registers}" in native
        # Logical width is 256, but all three captured GM windows have a
        # different physical pitch. Losing any pitch crosses a row boundary.
        for pitch in (288, 320, 352):
            assert f"{pitch} : index" in native
        assert native.count("pto.stg") == 2
        assert "scf.for" in native and "pto.ldg" in native
    finally:
        backend.reset_for_testing()


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    "script",
    [
        "04_simt_compaction.py",
        "06_simt_row_update.py",
        "07_simt_strided_copy.py",
        "08_simt_atomic_histogram.py",
        "09_simt_scalar_conversion.py",
    ],
)
def test_public_simt_examples_compile_without_device(script, monkeypatch, capsys):
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is unavailable; use --require-ptoas to make this an error")
    example = Path(__file__).resolve().parents[3] / "examples/advanced" / script

    def reject_execution(*args, **kwargs):
        raise AssertionError("Bare example invocation must compile without loading or executing on a device")

    # Reproduce the CPU example sweep's bare invocation with real compilation.
    # Forbid runtime loading/execution so this fails before any device access
    # if a future CLI change restores the old ONBOARD default behavior.
    monkeypatch.setattr(sys, "argv", [str(example)])
    monkeypatch.setattr(CompiledProgram, "load", reject_execution)
    monkeypatch.setattr(CompiledProgram, "__call__", reject_execution)
    backend.reset_for_testing()
    try:
        runpy.run_path(str(example), run_name="__main__")
        assert "compiled; pass --device" in capsys.readouterr().out
    finally:
        backend.reset_for_testing()


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    "filename,entry_name",
    [
        ("08_simt_atomic_histogram.py", "histogram"),
        ("09_simt_scalar_conversion.py", "convert_scalars"),
    ],
)
def test_public_simt_interface_examples_device_compile(tmp_path, filename, entry_name):
    """Compile the examples' real SIMT helpers with Bisheng, without an NPU."""
    if os.environ.get("PYPTO_RUN_VPTO_VF_VALIDATION") != "1":
        pytest.skip("Opt in to the A5 compiler with PYPTO_RUN_VPTO_VF_VALIDATION=1")
    example = Path(__file__).resolve().parents[3] / "examples/advanced" / filename
    # Import the real SDK in a child; unit-suite stubs cannot validate device code.
    script = """
import runpy
import sys
import textwrap
from pathlib import Path
from pypto import CacheConfig
from pypto.backend import BackendType
from pypto.jit.specializer import SpecializeContext, specialize
from pypto.runtime import ExecutionMode, RunConfig
from pypto.runtime.kernel_compiler import KernelCompiler

entry = runpy.run_path(sys.argv[1])[sys.argv[3]]
output = Path(sys.argv[2])
entry.compile(config=RunConfig(
    backend_type=BackendType.Ascend950, execution_mode=ExecutionMode.ONBOARD,
    cache_config=CacheConfig(enabled=False), save_kernels_dir=str(output),
))
helpers = tuple(str(path) for path in (output / "vpto").rglob("*.pto"))
assert len(helpers) == 1
objects = KernelCompiler("a5")._compile_vpto_helpers(helpers, output)
assert len(objects) == 1 and objects[0].stat().st_size > 0
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(example), str(tmp_path), entry_name],
        env={**os.environ, "PYPTO_SKIP_RUNTIME_PIN_CHECK": "0", "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("entry_name", ["interface_entry", "subtraction_entry", "extended_entry"])
def test_first_batch_simt_interfaces_native_compile(tmp_path, pytestconfig, entry_name):
    binary = find_ptoas_binary()
    if binary is None:
        pytest.skip("PTOAS is unavailable; use --require-ptoas to make this an error")
    source = Path(__file__).resolve().parents[2] / "st/runtime/vpto/test_simt_interface_gaps_onboard.py"
    pytestconfig.addinivalue_line("markers", "platforms(*ids, reason): supported ST platforms")
    fixture = runpy.run_path(str(source))
    backend.reset_for_testing()
    try:
        fixture["compile_case"](tmp_path, entry=fixture[entry_name])
        helpers = list((tmp_path / "vpto").rglob("*.pto"))
        assert len(helpers) == 1
        text = helpers[0].read_text()
        if entry_name == "interface_entry":
            for name in ("sub", "and", "or", "xor", "min", "max"):
                assert text.count(f"pto.atomic_{name} ") == 2
            for relation in ("eq", "le", "lt", "ge", "gt"):
                assert f"pto.get_lanemask_{relation}" in text
            assert text.count(" unsigned :") == 6
            assert "bound = 3 : i32" in text and "bound = 11 : i32" in text
            assert "pto.bitcast" in text
        elif entry_name == "subtraction_entry":
            assert text.count("pto.atomic_sub ") == 4
            assert "l2cache(nmfv)" in text
        else:
            for operation in (
                "divf",
                "ftof",
                "ftoi",
                "itof",
                "mul_i32toi64",
                "assert",
                "get_veccoreid",
            ):
                assert f"pto.{operation}" in text
            assert "precision_0ulp_ftz_true" in text
        output = tmp_path / "interfaces.ll"
        result = subprocess.run(
            [
                binary,
                str(helpers[0]),
                "--pto-arch=a5",
                "--pto-backend=vpto",
                "--emit-vpto-llvm-ir",
                "-o",
                str(output),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert output.stat().st_size > 0
        assert "asm sideeffect" not in output.read_text()
    finally:
        backend.reset_for_testing()


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("entry_name", ["extended_entry", "remainder_entry"])
def test_simt_interfaces_device_compile(tmp_path, entry_name):
    """LLVM export alone accepted frem, which Bisheng then rejected on A5.

    Use the actual runtime helper compiler and flags, without requiring an NPU.
    Cover both the original failing kernel and a nonconstant divisor so LLVM
    cannot remove exceptional-input paths before device instruction selection.
    """
    if os.environ.get("PYPTO_RUN_VPTO_VF_VALIDATION") != "1":
        pytest.skip("Opt in to the A5 compiler with PYPTO_RUN_VPTO_VF_VALIDATION=1")
    source = Path(__file__).resolve().parents[2] / "st/runtime/vpto/test_simt_interface_gaps_onboard.py"
    # The unit-suite import hooks stub the SDK. A subprocess must import the
    # installed runtime so this exercises real compiler discovery and execution.
    script = """
import runpy
import sys
import textwrap
from pathlib import Path
from pypto.runtime.kernel_compiler import KernelCompiler

fixture = runpy.run_path(sys.argv[1])
output = Path(sys.argv[2])
fixture["compile_case"](output, entry=fixture[sys.argv[3]])
helpers = tuple(str(path) for path in (output / "vpto").rglob("*.pto"))
assert len(helpers) == 1
objects = KernelCompiler("a5")._compile_vpto_helpers(helpers, output)
assert len(objects) == 1 and objects[0].stat().st_size > 0
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(source), str(tmp_path), entry_name],
        env={**os.environ, "PYPTO_SKIP_RUNTIME_PIN_CHECK": "0", "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert not re.search(r"\bfrem\b", (tmp_path / "vpto_0.ll").read_text())


@pytest.mark.parametrize("flush", [False, True])
@pytest.mark.parametrize("corruption", ["none", "subnormal", "signed_zero", "nan"])
def test_remainder_acceptance_ignores_host_fp_mode(flush, corruption):
    """A correct device result must pass even when the host flushes denormals.

    Use double-precision libm with flushing disabled as an independent reference
    for the fixed bit-pattern oracle. Wrong results must still fail it.
    Keep FP control-register changes in a child process to isolate other tests.
    """
    source = Path(__file__).resolve().parents[2] / "st/runtime/vpto/test_simt_interface_gaps_onboard.py"
    script = """
import math
import runpy
import sys
import textwrap
import pytest
import torch

fixture = runpy.run_path(sys.argv[1])
flush = sys.argv[2] == "True"
corruption = sys.argv[3]
if not torch.set_flush_denormal(flush):
    sys.exit(77)

def device_result(lhs, rhs, output):
    torch.set_flush_denormal(False)
    results = []
    for x, y in zip(lhs.reshape(-1).tolist(), rhs.reshape(-1).tolist(), strict=True):
        try:
            results.append(math.fmod(x, y))
        except ValueError:
            results.append(math.nan)
    expected = torch.tensor(results, dtype=torch.float32).reshape_as(output)
    output.view(torch.int32).copy_(expected.view(torch.int32))
    torch.set_flush_denormal(flush)
    bits = output.view(torch.int32).reshape(-1)
    if corruption == "subnormal":
        bits[6] = 0
    elif corruption == "signed_zero":
        bits[16] = 0
    elif corruption == "nan":
        bits[12] = 0x7F800000

if corruption == "none":
    fixture["check_remainders"](device_result)
else:
    with pytest.raises(AssertionError):
        fixture["check_remainders"](device_result)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(source), str(flush), corruption],
        env={**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if result.returncode == 77:
        pytest.skip("Host does not support controlling denormal flushing")
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
