# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for M2 Layers 1 & 2: ``pl.MemRef`` DSL surface and ``.tile(...)`` view sugar."""

from pathlib import Path

import pypto.language as pl
import pytest
from pypto import backend, ir, passes
from pypto.backend import BackendType
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.ir.compile import compile as ir_compile
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.language.parser.diagnostics import ParserTypeError
from pypto.runtime import ExecutionMode

_TILE_ALLOC = ir.get_op("tile.alloc").name
_TILE_CREATE = ir.get_op("tile.create").name


def _const_int(expr: ir.Expr) -> int:
    assert isinstance(expr, ir.ConstInt)
    return expr.value


def _must_func(program: ir.Program, name: str) -> ir.Function:
    func = program.get_function(name)
    assert func is not None, f"missing function {name!r}"
    return func


def _body_stmts(body: ir.Stmt | ir.ControlFlowBody) -> list[ir.Stmt]:
    if isinstance(body, (ir.SeqStmts, ir.ControlFlowBody)):
        return list(body.stmts)
    return [body]


def _find_var_memref(func: ir.Function, var_name: str) -> ir.MemRef:
    found: list[ir.MemRef] = []

    def walk(stmt: ir.Stmt | ir.ControlFlowBody) -> None:
        if isinstance(stmt, (ir.SeqStmts, ir.ControlFlowBody)):
            for child in stmt.stmts:
                walk(child)
        elif isinstance(stmt, ir.ForStmt):
            walk(stmt.body)
        elif isinstance(stmt, ir.IfStmt):
            walk(stmt.then_body)
            walk(stmt.else_body)
        elif isinstance(stmt, ir.AssignStmt) and (
            stmt.var.name_hint == var_name or stmt.var.name_hint.startswith(f"{var_name}__ssa_v")
        ):
            tile_type = stmt.var.type
            assert isinstance(tile_type, ir.TileType) and tile_type.memref is not None
            found.append(tile_type.memref)

    walk(func.body)
    assert len(found) == 1, f"expected unique '{var_name}' in '{func.name}', found {len(found)}"
    return found[0]


def test_group_memref_arguments_match_explicit_named_bindings():
    """Both spellings must produce the same kernel signatures, calls, and slot bindings."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def producer(self, dst: pl.MemRef, i: pl.Scalar[pl.INDEX]):
            _data = dst[i].tile([16, 16], pl.FP32)

        @pl.function(type=pl.FunctionType.AIV)
        def consumer(self, i: pl.Scalar[pl.INDEX], src: pl.MemRef):
            _data = src[i].tile([16, 16], pl.FP32)

        @pl.function(type=pl.FunctionType.Group)
        def group(self, i: pl.Scalar[pl.INDEX]):
            mailbox = pl.MemRef(pl.Mem.Vec, slots=2)
            self.producer(mailbox, i)
            self.consumer(i, src=mailbox)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIC)
        def producer(self, i: pl.Scalar[pl.INDEX]):
            dst = pl.MemRef("mailbox", pl.Mem.Vec, slots=2, scope=pl.MemRefScope.Group)
            _data = dst[i].tile([16, 16], pl.FP32)

        @pl.function(type=pl.FunctionType.AIV)
        def consumer(self, i: pl.Scalar[pl.INDEX]):
            src = pl.MemRef("mailbox", pl.Mem.Vec, slots=2, scope=pl.MemRefScope.Group)
            _data = src[i].tile([16, 16], pl.FP32)

        @pl.function(type=pl.FunctionType.Group)
        def group(self, i: pl.Scalar[pl.INDEX]):
            self.producer(i)
            self.consumer(i)

    ir.assert_structural_equal(Before, Expected)
    owner = _find_var_memref(_must_func(Before, "consumer"), "_data")
    peer = _find_var_memref(_must_func(Before, "producer"), "_data")
    assert owner.base_.same_as(peer.base_)
    assert owner.slot_count_ == peer.slot_count_ == 2


@pytest.mark.parametrize(
    "body",
    [
        "self.producer(buf)\n        buf = pl.MemRef(pl.Mem.Vec)",
        "if i > 0:\n            buf = pl.MemRef(pl.Mem.Vec)\n        self.producer(buf)",
    ],
)
def test_memref_argument_must_be_visible_at_the_call(body):
    with pytest.raises(ParserTypeError, match="not a declared pl.MemRef handle"):
        pl.parse_program(f"""
import pypto.language as pl

@pl.program
class BadScope:
    @pl.function(type=pl.FunctionType.AIC)
    def producer(self, dst: pl.MemRef):
        data = dst.tile([16, 16], pl.FP32)

    @pl.function(type=pl.FunctionType.Group)
    def group(self, i: pl.Scalar[pl.INDEX]):
        {body}
""")


def test_anonymous_macro_storage_is_local_to_each_expansion():
    @pl.inline
    def allocate(x: pl.Tensor[[16, 16], pl.FP32]) -> pl.Tile[[16, 16], pl.FP32]:
        buf = pl.MemRef(pl.Mem.Vec)
        loaded: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
        return loaded

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.Inline)
        def wrapper(self, src: pl.Tensor[[16, 16], pl.FP32]) -> pl.Tile[[16, 16], pl.FP32]:
            return allocate(src)

        @pl.function(type=pl.FunctionType.AIV)
        def add(self, x: pl.Tensor[[16, 16], pl.FP32], y: pl.Tensor[[16, 16], pl.FP32]):
            a = self.wrapper(x)
            b = self.wrapper(y)
            return pl.tile.add(a, b)

    expanded = passes.inline_functions()(Program)
    loaded = [
        stmt.var.type.memref
        for stmt in _body_stmts(_must_func(expanded, "add").body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.var.type, ir.TileType)
        and stmt.var.type.memref is not None
        and stmt.var.name_hint.startswith("loaded")
    ]
    assert len(loaded) == 2
    assert not loaded[0].base_.same_as(loaded[1].base_)


def test_named_bindings_scoped_to_group_and_storage_owner():
    """Each Group has its own mailbox. AIC Mat and AIV Vec scratch are separate even within a Group."""
    program = pl.parse_program("""
import pypto.language as pl

@pl.program
class Scopes:
    @pl.function(type=pl.FunctionType.AIC)
    def producer(self):
        dst = pl.MemRef("box", pl.Mem.Vec).tile([16, 16], pl.FP16)
        lhs = pl.MemRef("scratch", pl.Mem.Mat).tile([16, 16], pl.FP16)

    @pl.function(type=pl.FunctionType.AIV)
    def consumer(self):
        src = pl.MemRef("box", pl.Mem.Vec).tile([16, 16], pl.FP16)
        rhs = pl.MemRef("scratch", pl.Mem.Vec).tile([16, 16], pl.FP16)

    @pl.function(type=pl.FunctionType.AIC)
    def other_producer(self):
        dst = pl.MemRef("box", pl.Mem.Vec).tile([16, 16], pl.FP16)

    @pl.function(type=pl.FunctionType.AIV)
    def other_consumer(self):
        src = pl.MemRef("box", pl.Mem.Vec).tile([16, 16], pl.FP16)

    @pl.function(type=pl.FunctionType.Group)
    def first(self):
        self.producer()
        self.consumer()

    @pl.function(type=pl.FunctionType.Group)
    def second(self):
        self.other_producer()
        self.other_consumer()
""")

    def check_bindings(p: ir.Program) -> None:
        def base(kernel: str, tile: str) -> ir.Var:
            return _find_var_memref(_must_func(p, kernel), tile).base_

        assert base("producer", "dst").same_as(base("consumer", "src"))
        assert base("other_producer", "dst").same_as(base("other_consumer", "src"))
        assert not base("producer", "dst").same_as(base("other_producer", "dst"))
        assert not base("producer", "lhs").same_as(base("consumer", "rhs"))

    check_bindings(program)
    restored = pl.parse_program(ir.python_print(program))
    ir.assert_structural_equal(program, restored)
    check_bindings(restored)


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("declared", [False, True])
def test_member_private_storage_and_group_handle_can_share_a_name(planner, declared):
    """A single kernel can use private Mat and its peer's Vec through separate declarations."""
    source = f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.Inline)
    def in_mat(self, handle: pl.MemRef) -> pl.Tile[[16, 16], pl.FP32, pl.Mem.Mat]:
        data = handle.tile([16, 16], pl.FP32, memory=pl.Mem.Mat)
        return data

    @pl.function(type=pl.FunctionType.AIC)
    def producer(self, dst: pl.MemRef):
        scratch = pl.MemRef("box"{", pl.Mem.Mat" if declared else ""})
        local = self.in_mat(scratch)
        send = dst.tile([16, 16], pl.FP32, memory=pl.Mem.Vec)

    @pl.function(type=pl.FunctionType.AIV)
    def consumer(self, src: pl.MemRef):
        receive = src.tile([16, 16], pl.FP32, memory=pl.Mem.Vec)

    @pl.function(type=pl.FunctionType.Group)
    def group(self):
        buf = pl.MemRef("box"{", pl.Mem.Vec" if declared else ""})
        self.producer(buf)
        self.consumer(buf)
"""
    before = pl.parse_program(source)
    expected = pl.parse_program(source.replace('scratch = pl.MemRef("box"', 'scratch = pl.MemRef("private"'))
    ir.assert_structural_equal(before, expected)
    ir.assert_structural_equal(pl.parse_program(ir.python_print(before)), before)
    after = _run_default_a5(before, planner)
    producer = _must_func(after, "producer")
    local = _find_var_memref(producer, "local")
    send = _find_var_memref(producer, "send")
    receive = _find_var_memref(_must_func(after, "consumer"), "receive")
    assert send.base_.same_as(receive.base_)
    assert not local.base_.same_as(send.base_)

    # Reusing the very same handle in both spaces must still fail through an inline call.
    if not declared:
        invalid = source.replace("self.in_mat(scratch)", "self.in_mat(dst)")
        with pytest.raises(ValueError, match="same memory space"):
            _run_default_a5(pl.parse_program(invalid), planner)


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_shared_member_binds_implicit_storage_in_each_group(planner):
    """A shared owner serves different peers. The peer may declare storage inside an inline helper."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.Inline)
        def send(self):
            _mailbox = pl.MemRef("box", pl.Mem.Vec).tile([16, 16], pl.FP32)

        @pl.function(type=pl.FunctionType.AIC)
        def first_cube(self):
            self.send()

        @pl.function(type=pl.FunctionType.AIC)
        def second_cube(self):
            self.send()

        @pl.function(type=pl.FunctionType.AIV)
        def vector(self):
            _pool = pl.MemRef("box", pl.Mem.Vec).tile([32, 16], pl.FP32)

        @pl.function(type=pl.FunctionType.Group)
        def first(self):
            self.first_cube()
            self.vector()

        @pl.function(type=pl.FunctionType.Inline)
        def dispatch(self):
            self.second_cube()
            self.vector()

        @pl.function(type=pl.FunctionType.Group)
        def second(self):
            self.dispatch()

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIC)
        def first_cube(self):
            _mailbox = pl.MemRef("box", pl.Mem.Vec).tile([16, 16], pl.FP32)

        @pl.function(type=pl.FunctionType.AIC)
        def second_cube(self):
            _mailbox = pl.MemRef("box", pl.Mem.Vec).tile([16, 16], pl.FP32)

        @pl.function(type=pl.FunctionType.AIV)
        def vector(self):
            _pool = pl.MemRef("box", pl.Mem.Vec).tile([32, 16], pl.FP32)

        @pl.function(type=pl.FunctionType.AIV)
        def vector__2(self):
            _pool = pl.MemRef("box", pl.Mem.Vec).tile([32, 16], pl.FP32)

        @pl.function(type=pl.FunctionType.Group)
        def first(self):
            self.first_cube()
            self.vector()

        @pl.function(type=pl.FunctionType.Group)
        def second(self):
            self.second_cube()
            self.vector__2()

    after = _run_default_a5(Before, planner)
    ir.assert_structural_equal(after, _run_default_a5(Expected, planner))
    first = _find_var_memref(_must_func(after, "vector"), "_pool")
    second = _find_var_memref(_must_func(after, "vector__2"), "_pool")
    assert not first.base_.same_as(second.base_)


@pytest.mark.parametrize("group_first", [True, False])
@pytest.mark.parametrize(
    "launch",
    ["result, tid = pl.submit(self.vector, x)", "result = pl.spmd_submit(self.vector, x, core_num=2)"],
)
def test_submit_binds_group_member_per_caller(group_first, launch):
    """A standalone launch needs the kernel signature and a different allocation from the Group."""
    kernels = """
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self):
        pass

    @pl.function(type=pl.FunctionType.AIV)
    def vector(self, x: pl.Tensor[[8, 8], pl.FP32]) -> pl.Tensor[[8, 8], pl.FP32]:
        scratch = pl.MemRef("tmp", pl.Mem.Vec).tile([8, 8], pl.FP32)
        return x
"""
    group = """
    @pl.function(type=pl.FunctionType.Group)
    def group(self, x: pl.Tensor[[8, 8], pl.FP32]) -> pl.Tensor[[8, 8], pl.FP32]:
        self.cube()
        result = self.vector(x)
        return result
"""
    main = f"""
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[8, 8], pl.FP32]) -> pl.Tensor[[8, 8], pl.FP32]:
        {launch}
        return result
"""
    source = kernels + (group + main if group_first else main + group)
    program = pl.parse_program(source)
    binding = _body_stmts(_must_func(program, "main").body)[0]
    assert isinstance(binding, ir.AssignStmt) and isinstance(binding.value, ir.Submit)
    submit = binding.value
    assert isinstance(submit.type, ir.TupleType) and len(submit.type.types) == 2
    assert isinstance(submit.type.types[0], ir.TensorType)
    member = _body_stmts(_must_func(program, "group").body)[1]
    assert isinstance(member, ir.AssignStmt) and isinstance(member.value, ir.Call)
    local = _find_var_memref(_must_func(program, submit.op.name), "scratch")
    shared = _find_var_memref(_must_func(program, member.value.op.name), "scratch")
    assert not local.base_.same_as(shared.base_)

    with pytest.raises(ParserTypeError, match="expects 1 argument"):
        pl.parse_program(source.replace("self.vector, x", "self.vector"))


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_group_submit_binds_implicit_cross_core_memref(planner):
    """Groups launching members via pl.submit must share implicit named storage per Group."""
    program = pl.parse_program("""
import pypto.language as pl

@pl.program
class GroupSubmitImplicit:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self, x: pl.Tensor[[16, 16], pl.FP32]):
        t: pl.Tile[[16, 16], pl.FP32, pl.MemRef("mb", pl.Mem.Mat)] = pl.tile.load(x, [0, 0], [16, 16])
        pl.system.set_intra_block(0, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
        pl.system.wait_intra_block(0, pipe=pl.PipeType.V, core_type=pl.KernelType.AIV)
        v = pl.MemRef("mb", pl.Mem.Mat).tile([16, 16], pl.FP32)
        u = pl.tile.move(v, target_memory=pl.Mem.Vec)
        out = pl.tile.store(u, [0, 0], out)
        return out

    @pl.function(type=pl.FunctionType.Group)
    def first(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        _t1 = pl.submit(self.aic, x)
        _, _t2 = pl.submit(self.aiv, out)

    @pl.function(type=pl.FunctionType.Group)
    def second(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        _t1 = pl.submit(self.aic, x)
        _, _t2 = pl.submit(self.aiv, out)
""")
    assert _find_var_memref(_must_func(program, "aic"), "t").base_.same_as(
        _find_var_memref(_must_func(program, "aiv"), "v").base_
    )
    assert _find_var_memref(_must_func(program, "aic__2"), "t").base_.same_as(
        _find_var_memref(_must_func(program, "aiv__2"), "v").base_
    )
    assert not _find_var_memref(_must_func(program, "aic"), "t").base_.same_as(
        _find_var_memref(_must_func(program, "aic__2"), "t").base_
    )
    _run_default_a5(program, planner)


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_group_inline_launch_wrapper_passes_and_declares_memref(planner):
    """Inline launch wrappers inside a Group can forward and declare Group-scoped MemRefs."""
    forwarded = pl.parse_program("""
import pypto.language as pl

@pl.program
class ForwardedThroughInline:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self, x: pl.Tensor[[16, 16], pl.FP32], mb: pl.MemRef):
        t: pl.Tile[[16, 16], pl.FP32, mb] = pl.tile.load(x, [0, 0], [16, 16])
        pl.system.set_intra_block(0, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32]], mb: pl.MemRef) -> pl.Tensor[[16, 16], pl.FP32]:
        pl.system.wait_intra_block(0, pipe=pl.PipeType.V, core_type=pl.KernelType.AIV)
        v = mb.tile([16, 16], pl.FP32)
        u = pl.tile.move(v, target_memory=pl.Mem.Vec)
        out = pl.tile.store(u, [0, 0], out)
        return out

    @pl.function(type=pl.FunctionType.Inline)
    def launch(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        mb: pl.MemRef,
    ):
        self.aic(x, mb)
        self.aiv(out, mb)

    @pl.function(type=pl.FunctionType.Group)
    def grp(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        mb = pl.MemRef(pl.Mem.Mat)
        self.launch(x, out, mb)
""")
    assert _find_var_memref(_must_func(forwarded, "aic"), "t").base_.same_as(
        _find_var_memref(_must_func(forwarded, "aiv"), "v").base_
    )
    _run_default_a5(forwarded, planner)

    declared_in_wrapper = pl.parse_program("""
import pypto.language as pl

@pl.program
class DeclaredInInlineWrapper:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self, x: pl.Tensor[[16, 16], pl.FP32], mb: pl.MemRef):
        t: pl.Tile[[16, 16], pl.FP32, mb] = pl.tile.load(x, [0, 0], [16, 16])
        pl.system.set_intra_block(0, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32]], mb: pl.MemRef) -> pl.Tensor[[16, 16], pl.FP32]:
        pl.system.wait_intra_block(0, pipe=pl.PipeType.V, core_type=pl.KernelType.AIV)
        v = mb.tile([16, 16], pl.FP32)
        u = pl.tile.move(v, target_memory=pl.Mem.Vec)
        out = pl.tile.store(u, [0, 0], out)
        return out

    @pl.function(type=pl.FunctionType.Inline)
    def launch(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        mb = pl.MemRef(pl.Mem.Mat)
        self.aic(x, mb)
        self.aiv(out, mb)

    @pl.function(type=pl.FunctionType.Group)
    def first(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        self.launch(x, out)

    @pl.function(type=pl.FunctionType.Group)
    def second(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        self.launch(x, out)
""")
    assert _find_var_memref(_must_func(declared_in_wrapper, "aic"), "t").base_.same_as(
        _find_var_memref(_must_func(declared_in_wrapper, "aiv"), "v").base_
    )
    assert _find_var_memref(_must_func(declared_in_wrapper, "aic__2"), "t").base_.same_as(
        _find_var_memref(_must_func(declared_in_wrapper, "aiv__2"), "v").base_
    )
    assert not _find_var_memref(_must_func(declared_in_wrapper, "aic"), "t").base_.same_as(
        _find_var_memref(_must_func(declared_in_wrapper, "aic__2"), "t").base_
    )
    _run_default_a5(declared_in_wrapper, planner)

    # Crossing into AIC clears group_launch, even if the same Inline helper is also called from Group.
    with pytest.raises(ParserTypeError, match="requires a FunctionType.Group caller"):
        pl.parse_program("""
import pypto.language as pl

@pl.program
class KernelInlineCannotLaunchPeer:
    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self, mb: pl.MemRef):
        _v = mb.tile([16, 16], pl.FP32)

    @pl.function(type=pl.FunctionType.Inline)
    def launch_aiv(self, mb: pl.MemRef):
        self.aiv(mb)

    @pl.function(type=pl.FunctionType.AIC)
    def aic(self, mb: pl.MemRef):
        self.launch_aiv(mb)

    @pl.function(type=pl.FunctionType.Group)
    def grp(self):
        mb = pl.MemRef(pl.Mem.Mat)
        self.launch_aiv(mb)
        self.aic(mb)
""")


def test_anonymous_locals_with_same_variable_name_do_not_pair():
    program = pl.parse_program("""
import pypto.language as pl

@pl.program
class Independent:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self):
        buf = pl.MemRef(pl.Mem.Vec)
        dst = buf.tile([16, 16], pl.FP16)

    @pl.function(type=pl.FunctionType.AIV)
    def vector(self):
        buf = pl.MemRef(pl.Mem.Vec)
        msg = buf.tile([16, 16], pl.FP16)

    @pl.function(type=pl.FunctionType.Group)
    def group(self):
        self.cube()
        self.vector()
""")
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    for candidate in (program, pl.parse_program(ir.python_print(program))):
        with pytest.raises(ValueError, match="no matching declaration"):
            passes.init_mem_ref()(candidate)


def test_pl_memref_and_scope_exports():
    assert pl.MemRefScope is ir.MemRefScope
    m1 = pl.MemRef(pl.Mem.Mat, slots=4, slot_bytes=4096)
    assert m1.is_pinned_
    assert m1.slot_count_ == 4
    assert m1.declared_space_ == pl.Mem.Mat
    assert m1.scope_ == pl.MemRefScope.Local
    assert m1.slot_bytes_ == 4096

    m2 = pl.MemRef("act_l1", pl.Mem.Vec, slots=2, scope=pl.MemRefScope.Group, slot_bytes=None)
    assert m2.base_.name_hint == "act_l1"
    assert m2.declared_space_ == pl.Mem.Vec
    assert m2.scope_ == pl.MemRefScope.Group
    assert m2.slot_bytes_ == 0

    m3 = pl.MemRef("named_kw", memory=pl.Mem.Mat, slots=3, scope=pl.MemRefScope.Group, slot_bytes=2048)
    assert m3.declared_space_ == pl.Mem.Mat
    assert m3.slot_count_ == 3
    assert m3.scope_ == pl.MemRefScope.Group
    assert m3.slot_bytes_ == 2048

    with pytest.raises(ValueError, match="either 'memory' or 'declared_space'"):
        pl.MemRef("bad", memory=pl.Mem.Mat, declared_space=pl.Mem.Vec)
    with pytest.raises(ValueError, match="non-negative integer"):
        pl.MemRef(pl.Mem.Vec, slot_bytes=-1)
    with pytest.raises(ValueError, match="both positionally and as a keyword"):
        pl.MemRef(pl.Mem.Mat, memory=pl.Mem.Mat)  # type: ignore[call-overload]


def test_body_local_memref_tile_sugar_and_space_inheritance():
    program = pl.parse_program("""
import pypto.language as pl

@pl.program
class BodyMemRefDsl:
    @pl.function(type=pl.FunctionType.AIV)
    def aiv(
        self,
        x: pl.Tensor[[64, 64], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        slot: pl.Scalar[pl.INDEX],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        scratch = pl.MemRef(pl.Mem.Vec)
        ring = pl.MemRef(pl.Mem.Vec, slots=2)
        s_view = scratch.tile([16, 16], pl.FP32)
        r_const = ring[0].tile([16, 16], pl.FP32)
        r_dyn = ring[slot].tile([16, 16], pl.FP32)
        w: pl.Tile[[16, 16], pl.FP32, ring[1]] = pl.tile.load(x, [0, 0], [16, 16])
        acc = pl.tile.add(pl.tile.add(s_view, r_const), pl.tile.add(r_dyn, w))
        return pl.tile.store(acc, [0, 0], out)
""")
    aiv = program.get_function("aiv")
    assert aiv is not None
    assert _find_var_memref(aiv, "s_view").declared_space_ == pl.Mem.Vec
    assert _find_var_memref(aiv, "r_const").slot_count_ == 2
    r_dyn_mr = _find_var_memref(aiv, "r_dyn")
    assert r_dyn_mr.slot_count_ == 2
    assert r_dyn_mr.slot_index_ is not None and not isinstance(r_dyn_mr.slot_index_, ir.ConstInt)
    assert _find_var_memref(aiv, "w").declared_space_ == pl.Mem.Vec

    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        after = PassManager(OptimizationStrategy.Default).run_passes(program)
    aiv_after = after.get_function("aiv")
    assert aiv_after is not None
    assert _find_var_memref(aiv_after, "w").size_ == 16 * 16 * 4


def test_tile_sugar_sub_offset_slot_bytes_and_pre_init_roundtrip():
    program = pl.parse_program("""
import pypto.language as pl

@pl.program
class SubOffsetDsl:
    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self):
        ring = pl.MemRef(pl.Mem.Vec, slots=2, slot_bytes=2048)
        _lo = ring[0].tile([16, 16], pl.FP32)
        _hi = ring[1].tile([16, 16], pl.FP32, offset=1024)
""")
    printed = ir.python_print(program)
    assert "declared_space=pl.Mem.Vec" in printed
    assert "slot_bytes=2048" in printed
    assert "offset=" in printed
    reparsed = pl.parse_program(printed)
    ir.assert_structural_equal(program, reparsed)

    hi_mr = _find_var_memref(_must_func(reparsed, "aiv"), "_hi")
    assert isinstance(hi_mr.byte_offset_, ir.ConstInt) and hi_mr.byte_offset_.value == 1024
    assert hi_mr.slot_bytes_ == 2048
    assert hi_mr.declared_space_ == pl.Mem.Vec

    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    after = passes.init_mem_ref()(program)
    hi_after = _find_var_memref(_must_func(after, "aiv"), "_hi")
    assert isinstance(hi_after.byte_offset_, ir.ConstInt) and hi_after.byte_offset_.value == 2048 + 1024
    assert hi_after.size_ == 1024


def test_tile_sugar_rejects_offset_exceeding_slot_bytes():
    program = pl.parse_program("""
import pypto.language as pl

@pl.program
class SubOffsetOverflow:
    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self):
        ring = pl.MemRef(pl.Mem.Vec, slots=2, slot_bytes=1536)
        _hi = ring[1].tile([16, 16], pl.FP32, offset=1024)
""")
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    with pytest.raises(ValueError, match="exceeds declared slot_bytes"):
        passes.init_mem_ref()(program)


@pytest.mark.parametrize("space", ["Left", "Acc"])
def test_declared_space_cannot_retarget_a_load_to_an_unreachable_buffer(space):
    program = pl.parse_program(f"""
import pypto.language as pl

@pl.program
class BadLoad:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self, x: pl.Tensor[[16, 16], pl.FP16], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        dst = pl.MemRef(pl.Mem.{space})
        lhs: pl.Tile[[16, 16], pl.FP16, dst] = pl.tile.load(x, [0, 0], [16, 16])
        rhs = pl.tile.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        pl.tile.store(pl.tile.matmul(lhs, rhs), [0, 0], out)
""")
    with pytest.raises(ValueError, match=f"tile.load cannot write directly to {space}.*'dst'"):
        _run_default_a5(program, passes.MemoryPlanner.PYPTO)


def test_tile_sugar_view_and_valid_shape():
    program = pl.parse_program("""
import pypto.language as pl

@pl.program
class TileSugarViews:
    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self, n: pl.Scalar[pl.INDEX]):
        buf = pl.MemRef(pl.Mem.Vec, slots=2)
        _v1 = buf[0].tile([16, 32], pl.FP32, valid_shape=[n, 16])
        _v2 = buf[1].tile(
            [16, 32],
            pl.FP32,
            view=pl.TileView(
                blayout=pl.TileLayout.col_major,
                slayout=pl.TileLayout.row_major,
                fractal=512,
                compact=pl.CompactMode.row_plus_one,
            ),
        )
""")
    aiv = program.get_function("aiv")
    assert aiv is not None
    printed = ir.python_print(program)
    assert "valid_shape=[n, 16]" in printed
    assert "compact=pl.CompactMode.row_plus_one" in printed
    reparsed = pl.parse_program(printed)
    ir.assert_structural_equal(program, reparsed)


@pytest.mark.parametrize(
    ("body", "pattern"),
    [
        (
            "ring = pl.MemRef(pl.Mem.Vec, slots=2)\n        _t = ring.tile([16, 16], pl.FP32)",
            "requires selecting a slot",
        ),
        (
            "one = pl.MemRef(pl.Mem.Vec)\n        _t = one[0].tile([16, 16], pl.FP32)",
            "single slot",
        ),
        (
            "buf = pl.MemRef(pl.Mem.Mat)\n        _t = buf.tile([16, 16], pl.FP32, memory=pl.Mem.Vec)",
            "conflicts with MemRef declared space",
        ),
        (
            "buf = pl.MemRef()\n        _t = buf.tile([16, 16], pl.FP32)",
            "requires a memory space",
        ),
        (
            "buf = pl.MemRef(pl.Mem.Vec)\n        _t = buf.tile([16, 16], pl.FP32, offset=-32)",
            "non-negative integer",
        ),
        (
            "buf = pl.MemRef(pl.Mem.Vec)\n"
            "        _t = buf.tile([16, 16], pl.FP32, offset=pl.const(-32, pl.INT64))",
            "non-negative integer",
        ),
        (
            "buf = pl.MemRef(pl.Mem.Vec)\n"
            "        _t = buf.tile([16, 16], pl.FP32, offset=pl.const(True, pl.BOOL))",
            "non-negative integer",
        ),
        (
            "buf = pl.MemRef(pl.Mem.Vec)\n"
            "        _t = buf.tile([16, 16], pl.FP32, offset=pl.const(1.5, pl.FP32))",
            "non-negative integer",
        ),
        (
            "buf = pl.MemRef(pl.Mem.Vec)\n"
            "        _t = buf.tile(\n"
            "            [16, 16], pl.FP32, view=pl.TileView(valid_shape=[8, 8]), valid_shape=[8, 8]\n"
            "        )",
            "not both",
        ),
        (
            "buf = pl.MemRef(pl.Mem.Mat)\n"
            "        _t: pl.Tile[[16, 16], pl.FP32, buf, pl.Mem.Vec] = (\n"
            "            pl.tile.create([16, 16], pl.FP32, target_memory=pl.Mem.Vec)\n"
            "        )",
            "conflicts with MemRef declared space",
        ),
    ],
)
def test_memref_dsl_negative_cases(body: str, pattern: str):
    source = f"""
import pypto.language as pl

@pl.program
class NegCase:
    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self):
        {body}
"""
    with pytest.raises(ParserTypeError, match=pattern):
        pl.parse_program(source)


def _assert_no_pinned_tile_create_memref(program: ir.Program) -> None:
    def walk(stmt: ir.Stmt | ir.ControlFlowBody) -> None:
        if isinstance(stmt, (ir.SeqStmts, ir.ControlFlowBody)):
            for child in stmt.stmts:
                walk(child)
        elif isinstance(stmt, ir.ForStmt):
            walk(stmt.body)
        elif isinstance(stmt, ir.IfStmt):
            walk(stmt.then_body)
            walk(stmt.else_body)
        elif isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call):
            if stmt.value.op.name == _TILE_CREATE and isinstance(stmt.value.type, ir.TileType):
                mr = stmt.value.type.memref
                assert mr is None or not mr.is_pinned_, (
                    f"stale pinned MemRef survived on tile.create Call::type_: {mr}"
                )

    for func in program.functions.values():
        walk(func.body)


def test_end_to_end_group_with_dsl_declarations_no_patching():
    program = pl.parse_program("""
import pypto.language as pl

big_shared = pl.MemRef("big_shared", pl.Mem.Mat, slots=2, scope=pl.MemRefScope.Group)
act_l1 = pl.MemRef("act_l1", pl.Mem.Mat, slots=2, scope=pl.MemRefScope.Group)

@pl.program
class GroupDslE2E:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(
        self,
        w_in: pl.Tensor[[64, 128], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        big = big_shared[0].tile([64, 128], pl.FP32)
        act = act_l1[0].tile([32, 32], pl.FP32)
        lhs = pl.tile.move(pl.tile.slice(big, [16, 16], [0, 0]), target_memory=pl.Mem.Left)
        rhs = pl.tile.move(pl.tile.slice(act, [16, 16], [0, 0]), target_memory=pl.Mem.Right)
        pl.tile.store(pl.tile.matmul(lhs, rhs), [0, 0], out)

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self, w_bf16: pl.Tensor[[64, 128], pl.BF16], a_in: pl.Tensor[[32, 32], pl.BF16]):
        wp: pl.Tile[
            [64, 128],
            pl.BF16,
            pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
        ] = pl.tile.load(w_bf16, [0, 0], [64, 128], target_memory=pl.Mem.Vec)
        _bw = pl.tile.assemble(big_shared[0].tile([64, 128], pl.BF16), wp, [0, 0])
        patch: pl.Tile[
            [32, 32],
            pl.BF16,
            pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
        ] = pl.tile.load(a_in, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
        _w = pl.tile.assemble(act_l1[0].tile([32, 32], pl.BF16), patch, [0, 0])

    @pl.function(type=pl.FunctionType.Group)
    def grp(
        self,
        w_in: pl.Tensor[[64, 128], pl.FP32],
        w_bf16: pl.Tensor[[64, 128], pl.BF16],
        a_in: pl.Tensor[[32, 32], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        self.aic(w_in, out)
        self.aiv(w_bf16, a_in)
""")
    printed = ir.python_print(program)
    assert "declared_space=pl.Mem.Mat" in printed
    assert "scope=pl.MemRefScope.Group" in printed
    ir.assert_structural_equal(program, pl.parse_program(printed))

    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    verifier = passes.VerificationInstrument(passes.VerificationMode.AFTER)
    with passes.PassContext([verifier], memory_planner=passes.MemoryPlanner.PYPTO):
        after = PassManager(OptimizationStrategy.Default).run_passes(program)

    _assert_no_pinned_tile_create_memref(after)
    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.AllocatedMemoryAddr)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        passes.run_verifier(props)(after)

    # Slot 0 itself lands at a non-zero base (past big_shared: 2 * 64 * 128 * 4 = 65536).
    aic_addr = _find_var_memref(_must_func(after, "aic"), "act").byte_offset_
    aiv_addr = _find_var_memref(_must_func(after, "aiv"), "_w").byte_offset_
    assert isinstance(aic_addr, ir.ConstInt) and isinstance(aiv_addr, ir.ConstInt)
    assert aic_addr.value == aiv_addr.value == 65536


def _alloc_by_shared_id(func: ir.Function, shared_id: str) -> ir.AssignStmt:
    matches: list[ir.AssignStmt] = []

    def walk(stmt: ir.Stmt) -> None:
        if isinstance(stmt, ir.SeqStmts):
            for child in stmt.stmts:
                walk(child)
        elif isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call):
            if stmt.value.op.name == _TILE_ALLOC and stmt.value.kwargs.get("shared_id") == shared_id:
                matches.append(stmt)

    walk(func.body)
    assert len(matches) == 1, f"expected unique alloc '{shared_id}' in '{func.name}', found {len(matches)}"
    return matches[0]


def test_bidirectional_dsl_compact_32b_ub_alignment():
    program = pl.parse_program("""
import pypto.language as pl

act_l1 = pl.MemRef("act_l1", pl.Mem.Mat, slots=2, scope=pl.MemRefScope.Group)
compact_epi = pl.MemRef("compact_epi", pl.Mem.Vec, slots=3, scope=pl.MemRefScope.Group)

@pl.program
class BidirDslT2:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self, rhs_in: pl.Tensor[[64, 32], pl.FP32]):
        a_l1 = act_l1[0].tile([32, 64], pl.FP32)
        b_l1: pl.Tile[[64, 32], pl.FP32, pl.Mem.Mat] = pl.tile.load(
            rhs_in, [0, 0], [64, 32], target_memory=pl.Mem.Mat
        )
        lhs = pl.tile.move(a_l1, target_memory=pl.Mem.Left)
        rhs = pl.tile.move(b_l1, target_memory=pl.Mem.Right)
        acc = pl.tile.matmul(lhs, rhs)
        epi_dst = compact_epi[1].tile([32, 32], pl.BF16)
        pl.tpush_to_aiv(acc, split=0, dst=epi_dst, aiv_subblockid=0)

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(
        self,
        src_bf16: pl.Tensor[[32, 32], pl.BF16],
        out: pl.Out[pl.Tensor[[1, 64], pl.BF16]],
    ):
        patch: pl.Tile[
            [32, 32],
            pl.BF16,
            pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
        ] = pl.tile.load(src_bf16, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
        a_base = act_l1[0].tile([32, 64], pl.BF16)
        _written = pl.tile.assemble(a_base, patch, [0, 0])

        _big_ub = pl.tile.full([29184], dtype=pl.FP32, value=1.0)
        epi_stage1 = compact_epi[0].tile(
            [160, 128],
            pl.BF16,
            view=pl.TileView(
                blayout=pl.TileLayout.col_major,
                slayout=pl.TileLayout.row_major,
                fractal=512,
                compact=pl.CompactMode.row_plus_one,
            ),
        )
        _keep_s1 = epi_stage1
        epi_s0_1d = compact_epi[2].tile([64], pl.BF16)
        epi_peer = compact_epi[1].tile([64], pl.BF16)
        out_tile = pl.tile.create([64], pl.BF16, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            r0 = pl.reg.load(epi_peer, lanes=64)
            r1 = pl.reg.load(epi_s0_1d, lanes=64)
            r_sum = pl.reg.add(r0, r1)
            mask = pl.reg.full_mask(lanes=64)
            out_tile = pl.reg.store(out_tile, 0, r_sum, mask)
        pl.tile.store(pl.tile.reshape(out_tile, [1, 64]), [0, 0], out)

    @pl.function(type=pl.FunctionType.Group)
    def grp(
        self,
        rhs_in: pl.Tensor[[64, 32], pl.FP32],
        src_bf16: pl.Tensor[[32, 32], pl.BF16],
        out: pl.Out[pl.Tensor[[1, 64], pl.BF16]],
    ):
        self.aic(rhs_in)
        self.aiv(src_bf16, out)
""")
    printed = ir.python_print(program)
    ir.assert_structural_equal(program, pl.parse_program(printed))

    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        after = PassManager(OptimizationStrategy.Default).run_passes(program)

    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.AllocatedMemoryAddr)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        passes.run_verifier(props)(after)

    aic = after.get_function("aic")
    aiv = after.get_function("aiv")
    assert aic is not None and aiv is not None

    aic_ub = _alloc_by_shared_id(aic, "grp::compact_epi")
    aiv_ub = _alloc_by_shared_id(aiv, "grp::compact_epi")
    assert isinstance(aic_ub.value, ir.Call) and isinstance(aiv_ub.value, ir.Call)
    assert aic_ub.value.kwargs.get("is_remote") is True
    assert not aiv_ub.value.kwargs.get("is_remote", False)
    total_ub = _const_int(aiv_ub.value.args[1])
    assert total_ub == _const_int(aic_ub.value.args[1])
    assert total_ub // 3 == 41216
    assert (total_ub // 3) % 512 != 0

    aic_epi = _const_int(_find_var_memref(aic, "epi_dst").byte_offset_)
    aiv_epi = _const_int(_find_var_memref(aiv, "epi_peer").byte_offset_)
    assert aic_epi == aiv_epi

    aic_l1 = _const_int(_find_var_memref(aic, "a_l1").byte_offset_)
    aiv_l1 = _const_int(_find_var_memref(aiv, "a_base").byte_offset_)
    assert aic_l1 == aiv_l1


def test_program_memref_passing_multi_group_and_inline():
    program = pl.parse_program("""
import pypto.language as pl

@pl.inline
def assemble_into_ring(x: pl.Tensor[[32, 32], pl.BF16], ring: pl.MemRef) -> pl.Tile[[32, 32], pl.BF16]:
    patch: pl.Tile[
        [32, 32],
        pl.BF16,
        pl.Mem.Vec,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
    ] = pl.tile.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
    return pl.tile.assemble(ring[1].tile([32, 32], pl.BF16), patch, [0, 0])

@pl.program
class MultiGroupProgram:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(
        self,
        w_in: pl.Tensor[[64, 128], pl.FP32],
        act_l1: pl.MemRef,
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        _big_priv = pl.tile.load(w_in, [0, 0], [64, 128], target_memory=pl.Mem.Mat)
        act = act_l1[1].tile([32, 32], pl.FP32)
        lhs = pl.tile.move(pl.tile.slice(_big_priv, [16, 16], [0, 0]), target_memory=pl.Mem.Left)
        rhs = pl.tile.move(pl.tile.slice(act, [16, 16], [0, 0]), target_memory=pl.Mem.Right)
        pl.tile.store(pl.tile.matmul(lhs, rhs), [0, 0], out)

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self, a_in: pl.Tensor[[32, 32], pl.BF16], act_l1: pl.MemRef):
        _w = assemble_into_ring(a_in, act_l1)

    @pl.function(type=pl.FunctionType.Group)
    def grp_two(
        self,
        w_in: pl.Tensor[[64, 128], pl.FP32],
        a_in: pl.Tensor[[32, 32], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        act_l1 = pl.MemRef(pl.Mem.Mat, slots=2)
        self.aic(w_in, act_l1, out)
        self.aiv(a_in, act_l1)

    @pl.function(type=pl.FunctionType.Group)
    def grp_four(
        self,
        w_in: pl.Tensor[[64, 128], pl.FP32],
        a_in: pl.Tensor[[32, 32], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        act_l1 = pl.MemRef(pl.Mem.Mat, slots=4)
        self.aic(w_in, act_l1, out)
        self.aiv(a_in, act_l1)

    @pl.function(type=pl.FunctionType.Group)
    def grp_two_dup(
        self,
        w_in: pl.Tensor[[64, 128], pl.FP32],
        a_in: pl.Tensor[[32, 32], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        act_l1 = pl.MemRef(pl.Mem.Mat, slots=2)
        self.aic(w_in, act_l1, out)
        self.aiv(a_in, act_l1)
""")
    for fn_name in ("aic", "aic__2", "aic__3", "aiv", "aiv__2", "aiv__3"):
        fn = program.get_function(fn_name)
        assert fn is not None, f"missing specialized function {fn_name}"
        assert all(not isinstance(p.type, ir.MemRef) for p in fn.params)
        assert all(p.name_hint != "act_l1" for p in fn.params)

    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        after = PassManager(OptimizationStrategy.Default).run_passes(program)

    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.AllocatedMemoryAddr)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        passes.run_verifier(props)(after)

    group_bases = set()
    for g_name in ("grp_two", "grp_four", "grp_two_dup"):
        grp = after.get_function(g_name)
        assert grp is not None
        callees = [
            s.expr.op.name
            for s in _body_stmts(grp.body)
            if isinstance(s, ir.EvalStmt) and isinstance(s.expr, ir.Call)
        ]
        callee_fns = [_must_func(after, c) for c in callees]
        aic_fn = next(f for f in callee_fns if f.func_type == ir.FunctionType.AIC)
        aiv_fn = next(f for f in callee_fns if f.func_type == ir.FunctionType.AIV)
        owner = _find_var_memref(aic_fn, "act")
        peer = _find_var_memref(aiv_fn, "_w")
        assert owner.base_.same_as(peer.base_)
        group_bases.add(owner.base_.unique_id)
        assert _const_int(owner.byte_offset_) == _const_int(peer.byte_offset_) > 0
    assert len(group_bases) == 3


@pytest.mark.parametrize(
    ("source", "pattern"),
    [
        (
            """
import pypto.language as pl
@pl.program
class NonGroupCaller:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self, mr: pl.MemRef):
        _t = mr.tile([16, 16], pl.FP32)
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self):
        mr = pl.MemRef(pl.Mem.Mat)
        self.aic(mr)
""",
            "FunctionType.Group",
        ),
        (
            """
import pypto.language as pl
@pl.program
class UncalledMemRefCallee:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self, mr: pl.MemRef):
        _t = mr.tile([16, 16], pl.FP32)
""",
            "never called from any FunctionType.Group",
        ),
        (
            """
import pypto.language as pl
@pl.program
class WrongArgType:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self, x: pl.Tensor[[16, 16], pl.FP32], mr: pl.MemRef):
        _t = mr.tile([16, 16], pl.FP32)
    @pl.function(type=pl.FunctionType.Group)
    def grp(self, x: pl.Tensor[[16, 16], pl.FP32]):
        self.aic(x, x)
""",
            "not a declared pl.MemRef handle",
        ),
        (
            """
import pypto.language as pl
@pl.program
class LocalScopeFromGroup:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self, mr: pl.MemRef):
        _t = mr.tile([16, 16], pl.FP32)
    @pl.function(type=pl.FunctionType.Group)
    def grp(self):
        mr = pl.MemRef(pl.Mem.Mat, scope=pl.MemRefScope.Local)
        self.aic(mr)
""",
            "Local-scoped pl.MemRef",
        ),
    ],
)
def test_program_memref_negative_cases(source: str, pattern: str):
    with pytest.raises(ParserTypeError, match=pattern):
        pl.parse_program(source)


def test_inline_core_group_lexical_sharing_and_pto_codegen(tmp_path):
    program = pl.parse_program("""
import pypto.language as pl

@pl.program
class InlineCoreGroupT5:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        a_in: pl.Tensor[[32, 32], pl.BF16],
        b_in: pl.Tensor[[32, 32], pl.BF16],
        out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
    ):
        with pl.at(level=pl.Level.CORE_GROUP):
            act_l1 = pl.MemRef(pl.Mem.Mat, slots=2)
            priv_ub = pl.MemRef(pl.Mem.Vec)
            priv_l0c = pl.MemRef(pl.Mem.Acc)

            patch: pl.Tile[
                [32, 32],
                pl.BF16,
                priv_ub,
                pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
            ] = pl.tile.load(a_in, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
            a_dst = act_l1[0].tile([32, 32], pl.BF16)
            _written = pl.tile.assemble(a_dst, patch, [0, 0])
            pl.system.set_intra_block(0, pipe=pl.PipeType.MTE3, core_type=pl.KernelType.AIV)

            pl.system.wait_intra_block(0, pipe=pl.PipeType.MTE1, core_type=pl.KernelType.AIC)
            a_l1 = act_l1[0].tile([32, 32], pl.BF16)
            b_l1 = pl.tile.load(b_in, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            lhs = pl.tile.move(a_l1, target_memory=pl.Mem.Left)
            rhs = pl.tile.move(b_l1, target_memory=pl.Mem.Right)
            acc: pl.Tile[[32, 32], pl.FP32, priv_l0c, pl.Mem.Acc] = pl.tile.matmul(lhs, rhs)
            pl.tile.store(acc, [0, 0], out)
""")
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        after = PassManager(OptimizationStrategy.Default).run_passes(program)

    printed_after = ir.python_print(after)
    assert "tpush_to_aic" not in printed_after
    assert "tpop_from_aiv" not in printed_after
    assert "reserve_buffer" not in printed_after
    ir.assert_structural_equal(after, pl.parse_program(printed_after))

    aic = next(f for f in after.functions.values() if f.func_type == ir.FunctionType.AIC)
    aiv = next(f for f in after.functions.values() if f.func_type == ir.FunctionType.AIV)
    assert _const_int(_find_var_memref(aic, "a_l1").byte_offset_) == _const_int(
        _find_var_memref(aiv, "a_dst").byte_offset_
    )
    assert _find_var_memref(aic, "acc").scope_ == ir.MemRefScope.Local
    assert _find_var_memref(aiv, "patch").scope_ == ir.MemRefScope.Local

    ir_compile(
        program,
        skip_ptoas=True,
        backend_type=BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        output_dir=str(tmp_path),
        dump_passes=False,
    )
    pto_files = sorted(tmp_path.rglob("*.pto"))
    assert pto_files, f"expected generated .pto files under {tmp_path}"
    combined = "\n".join(p.read_text() for p in pto_files)
    assert "pto.reserve_buffer" not in combined
    assert "pto.import_reserved_buffer" not in combined

    shared_addr = _const_int(_find_var_memref(aic, "a_l1").byte_offset_)
    addr_token = f"addr = %c{shared_addr}_i64"
    aic_marker = "func.func @main_incore_0_aic"
    aiv_marker = "func.func @main_incore_0_aiv"
    assert aic_marker in combined and aiv_marker in combined
    assert combined.count(addr_token) >= 2, (
        f"expected shared L1 {addr_token!r} in both AIC and AIV codegen across {pto_files}"
    )


def test_mixed_group_does_not_promote_same_named_inline_local():
    program = pl.parse_program("""
import pypto.language as pl

@pl.program
class MixedLocal:
    @pl.function(type=pl.FunctionType.Inline)
    def load_weight(self, src: pl.Tensor[[32, 32], pl.BF16]) -> pl.Tile[[32, 32], pl.BF16]:
        buf = pl.MemRef(pl.Mem.Mat)
        weight: pl.Tile[[32, 32], pl.BF16, buf] = pl.tile.load(
            src, [0, 0], [32, 32], target_memory=pl.Mem.Mat
        )
        return weight

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[32, 32], pl.BF16], w: pl.Tensor[[32, 32], pl.BF16],
             out: pl.Out[pl.Tensor[[32, 32], pl.FP32]]):
        with pl.at(level=pl.Level.CORE_GROUP):
            buf = pl.MemRef(pl.Mem.Mat, slots=2)
            patch: pl.Tile[
                [32, 32], pl.BF16, pl.Mem.Vec,
                pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
            ] = pl.tile.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
            dst = buf[0].tile([32, 32], pl.BF16)
            _written = pl.tile.assemble(dst, patch, [0, 0])
            activation = buf[0].tile([32, 32], pl.BF16)
            b = self.load_weight(w)
            lhs = pl.tile.move(activation, target_memory=pl.Mem.Left)
            rhs = pl.tile.move(b, target_memory=pl.Mem.Right)
            pl.tile.store(pl.tile.matmul(lhs, rhs), [0, 0], out)
""")
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        after = PassManager(OptimizationStrategy.Default).run_passes(program)
    aic = next(f for f in after.functions.values() if f.func_type == ir.FunctionType.AIC)
    aiv = next(f for f in after.functions.values() if f.func_type == ir.FunctionType.AIV)
    shared = _find_var_memref(aic, "activation")
    assert shared.scope_ == ir.MemRefScope.Group
    assert _const_int(shared.byte_offset_) == _const_int(_find_var_memref(aiv, "dst").byte_offset_)
    weight = next(
        stmt.var.type.memref
        for stmt in _body_stmts(aic.body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.var.type, ir.TileType)
        and stmt.var.type.memref is not None
        and stmt.var.name_hint.startswith("weight")
    )
    assert weight.scope_ == ir.MemRefScope.Local
    assert _const_int(weight.byte_offset_) != _const_int(shared.byte_offset_)


def test_single_core_inline_core_group_stays_local():
    program = pl.parse_program("""
import pypto.language as pl

@pl.program
class SingleCoreInlineGroup:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        with pl.at(level=pl.Level.CORE_GROUP):
            scratch = pl.MemRef(pl.Mem.Vec)
            t: pl.Tile[[16, 16], pl.FP32, scratch] = pl.tile.load(x, [0, 0], [16, 16])
            pl.tile.store(t, [0, 0], out)
""")
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        after = PassManager(OptimizationStrategy.Default).run_passes(program)
    aiv = next(
        f for f in after.functions.values() if f.func_type in (ir.FunctionType.AIV, ir.FunctionType.InCore)
    )
    assert _find_var_memref(aiv, "t").scope_ == ir.MemRefScope.Local


def _compile_a5(program: ir.Program, output_dir: Path) -> str:
    """Always exercise PTO emission. Also check native compilation when PTOAS is installed."""
    native = find_ptoas_binary() is not None
    ir_compile(
        program,
        skip_ptoas=not native,
        backend_type=BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        output_dir=str(output_dir),
        dump_passes=False,
    )
    pto = "\n".join(path.read_text() for path in sorted(output_dir.rglob("*.pto")))
    assert pto
    if native:
        assert any(output_dir.rglob("*.cpp"))
    return pto


def test_inline_core_group_bidir_loop_codegen(tmp_path):
    program = pl.parse_program("""
import pypto.language as pl

@pl.program
class InlineCoreGroupBidirLoop:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        a_in: pl.Tensor[[32, 32], pl.BF16],
        b_in: pl.Tensor[[64, 128], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.BF16]],
    ):
        with pl.at(level=pl.Level.CORE_GROUP):
            big_priv_mr = pl.MemRef(pl.Mem.Mat)
            big_ub_mr = pl.MemRef(pl.Mem.Vec)
            act_l1 = pl.MemRef(pl.Mem.Mat, slots=2)
            epi_ub = pl.MemRef(pl.Mem.Vec, slots=2)
            big_priv_l1: pl.Tile[[64, 128], pl.FP32, big_priv_mr] = pl.tile.load(b_in, [0, 0], [64, 128])
            for i in pl.range(2):
                s = i % 2
                patch: pl.Tile[
                    [32, 32],
                    pl.BF16,
                    big_ub_mr,
                    pl.TileView(
                        blayout=pl.TileLayout.col_major,
                        slayout=pl.TileLayout.row_major,
                        fractal=512,
                    ),
                ] = pl.tile.load(a_in, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
                a_dst = act_l1[s].tile([32, 32], pl.BF16)
                _written = pl.tile.assemble(a_dst, patch, [0, 0])
                pl.system.set_intra_block(0, pipe=pl.PipeType.MTE3, core_type=pl.KernelType.AIV)

                pl.system.wait_intra_block(0, pipe=pl.PipeType.MTE1, core_type=pl.KernelType.AIC)
                a_l1 = act_l1[s].tile([32, 32], pl.FP32)
                lhs = pl.tile.move(pl.tile.slice(big_priv_l1, [16, 16], [0, 0]), target_memory=pl.Mem.Left)
                rhs = pl.tile.move(pl.tile.slice(a_l1, [16, 16], [0, 0]), target_memory=pl.Mem.Right)
                acc = pl.tile.matmul(lhs, rhs)
                epi_dst = epi_ub[s].tile([16, 16], pl.BF16)
                pl.tpush_to_aiv(acc, split=0, dst=epi_dst, aiv_subblockid=0)
                pl.system.set_intra_block(1, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)

                pl.system.wait_intra_block(1, pipe=pl.PipeType.V, core_type=pl.KernelType.AIV)
                epi_rd = epi_ub[s].tile([16, 16], pl.BF16)
                pl.tile.store(epi_rd, [0, 0], out)
""")
    checks = passes.DiagnosticCheckSet()
    checks.insert(passes.DiagnosticCheck.UnusedVariable)
    diags = passes.DiagnosticCheckRegistry.run_checks(checks, passes.DiagnosticPhase.PRE_PIPELINE, program)
    assert all("'s'" not in d.message for d in diags if d.severity == passes.DiagnosticSeverity.Warning)

    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        after = PassManager(OptimizationStrategy.Default).run_passes(program)

    _assert_no_pinned_tile_create_memref(after)
    aic = next(f for f in after.functions.values() if f.func_type == ir.FunctionType.AIC)
    aiv = next(f for f in after.functions.values() if f.func_type == ir.FunctionType.AIV)
    aic_epi_off = _find_var_memref(aic, "epi_dst").byte_offset_
    aiv_epi_off = _find_var_memref(aiv, "epi_rd").byte_offset_
    assert isinstance(aic_epi_off, ir.Add) and isinstance(aiv_epi_off, ir.Add)
    assert _const_int(aic_epi_off.left) == _const_int(aiv_epi_off.left) == 2048

    combined = _compile_a5(program, tmp_path)
    assert "pto.reserve_buffer" not in combined
    assert "pto.import_reserved_buffer" not in combined


@pytest.mark.parametrize(
    ("func_type", "body"),
    [
        (
            "pl.FunctionType.AIV",
            "ring = pl.MemRef(pl.Mem.Vec, slots=2, slot_bytes=4096)\n"
            "        _hi = ring[0].tile([16, 16], pl.FP32, offset=16)",
        ),
        (
            "pl.FunctionType.AIC",
            "ring = pl.MemRef(pl.Mem.Mat, slots=2, slot_bytes=4096)\n"
            "        _hi = ring[0].tile([16, 16], pl.FP32, offset=64)",
        ),
    ],
)
def test_sub_offset_alignment_rejected_by_init_memref(func_type: str, body: str):
    program = pl.parse_program(f"""
import pypto.language as pl

@pl.program
class UnalignedSubOff:
    @pl.function(type={func_type})
    def kernel(self):
        {body}
""")
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    with pytest.raises(ValueError, match="not aligned to"):
        passes.init_mem_ref()(program)


def test_sub_offset_narrows_resolved_size_and_strips_tile_create_memref():
    program = pl.parse_program("""
import pypto.language as pl

@pl.program
class NarrowSubOff:
    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        ring = pl.MemRef(pl.Mem.Vec, slots=2, slot_bytes=4096)
        lo: pl.Tile[[16, 16], pl.FP32, ring[0]] = pl.tile.load(x, [0, 0], [16, 16])
        hi = ring[0].tile([16, 16], pl.FP32, offset=1024)
        pl.tile.store(pl.tile.add(lo, hi), [0, 0], out)
""")
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    after_init = passes.init_mem_ref()(program)
    assert _find_var_memref(_must_func(after_init, "aiv"), "hi").size_ == 1024
    _assert_no_pinned_tile_create_memref(after_init)

    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        after = PassManager(OptimizationStrategy.Default).run_passes(program)
    assert _find_var_memref(_must_func(after, "aiv"), "hi").size_ == 1024
    _assert_no_pinned_tile_create_memref(after)


def test_program_function_type_inline_with_memref():
    program = pl.parse_program("""
import pypto.language as pl

@pl.program
class InlineHelperProgram:
    @pl.function(type=pl.FunctionType.Inline)
    def write_helper(self, a: pl.Tensor[[32, 32], pl.BF16], ring: pl.MemRef, tmp: pl.MemRef):
        patch: pl.Tile[
            [32, 32],
            pl.BF16,
            tmp,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
        ] = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
        _w = pl.tile.assemble(ring[0].tile([32, 32], pl.BF16), patch, [0, 0])

    @pl.function(type=pl.FunctionType.AIC)
    def aic(
        self,
        w: pl.Tensor[[64, 128], pl.FP32],
        mr: pl.MemRef,
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        big_mr = pl.MemRef(pl.Mem.Mat)
        big: pl.Tile[[64, 128], pl.FP32, big_mr] = pl.tile.load(w, [0, 0], [64, 128])
        act = mr[0].tile([32, 32], pl.FP32)
        lhs = pl.tile.move(pl.tile.slice(big, [16, 16], [0, 0]), target_memory=pl.Mem.Left)
        rhs = pl.tile.move(pl.tile.slice(act, [16, 16], [0, 0]), target_memory=pl.Mem.Right)
        pl.tile.store(pl.tile.matmul(lhs, rhs), [0, 0], out)

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self, a: pl.Tensor[[32, 32], pl.BF16], mr: pl.MemRef):
        scratch = pl.MemRef(pl.Mem.Vec)
        self.write_helper(a, mr, scratch)

    @pl.function(type=pl.FunctionType.Group)
    def grp(
        self,
        w: pl.Tensor[[64, 128], pl.FP32],
        a: pl.Tensor[[32, 32], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        act_l1 = pl.MemRef(pl.Mem.Mat, slots=2)
        self.aic(w, act_l1, out)
        self.aiv(a, act_l1)
""")
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        after = PassManager(OptimizationStrategy.Default).run_passes(program)

    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.AllocatedMemoryAddr)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        passes.run_verifier(props)(after)


def test_program_module_unnamed_group_memref():
    program = pl.parse_program("""
import pypto.language as pl

act_l1 = pl.MemRef(pl.Mem.Mat, slots=2, scope=pl.MemRefScope.Group)

@pl.program
class ModuleUnnamedGroup:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(
        self,
        w: pl.Tensor[[64, 128], pl.FP32],
        mr: pl.MemRef,
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        big_mr = pl.MemRef(pl.Mem.Mat)
        big: pl.Tile[[64, 128], pl.FP32, big_mr] = pl.tile.load(w, [0, 0], [64, 128])
        act = mr[0].tile([32, 32], pl.FP32)
        lhs = pl.tile.move(pl.tile.slice(big, [16, 16], [0, 0]), target_memory=pl.Mem.Left)
        rhs = pl.tile.move(pl.tile.slice(act, [16, 16], [0, 0]), target_memory=pl.Mem.Right)
        pl.tile.store(pl.tile.matmul(lhs, rhs), [0, 0], out)

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self, a: pl.Tensor[[32, 32], pl.BF16], mr: pl.MemRef):
        patch: pl.Tile[
            [32, 32],
            pl.BF16,
            pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
        ] = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
        _w = pl.tile.assemble(mr[0].tile([32, 32], pl.BF16), patch, [0, 0])

    @pl.function(type=pl.FunctionType.Group)
    def grp(
        self,
        w: pl.Tensor[[64, 128], pl.FP32],
        a: pl.Tensor[[32, 32], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        self.aic(w, act_l1, out)
        self.aiv(a, act_l1)
""")
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        after = PassManager(OptimizationStrategy.Default).run_passes(program)

    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.AllocatedMemoryAddr)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        passes.run_verifier(props)(after)


def test_memref_handle_runtime_use_and_dup_kw_rejected():
    with pytest.raises(ParserTypeError, match="compile-time handle"):
        pl.parse_program("""
import pypto.language as pl

@pl.program
class HandleAlias:
    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self):
        a = pl.MemRef(pl.Mem.Vec)
        b = a
        _t = b.tile([16, 16], pl.FP32)
""")

    with pytest.raises(ParserTypeError, match="multiple values"):
        pl.parse_program("""
import pypto.language as pl

@pl.program
class DupKwBinding:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self, mr: pl.MemRef):
        _t = mr.tile([16, 16], pl.FP32)

    @pl.function(type=pl.FunctionType.Group)
    def grp(self):
        act_l1 = pl.MemRef(pl.Mem.Mat)
        self.aic(act_l1, mr=act_l1)
""")


def _collect_tile_allocs(func: ir.Function) -> list[ir.AssignStmt]:
    allocs: list[ir.AssignStmt] = []

    def walk(stmt: ir.Stmt | ir.ControlFlowBody) -> None:
        if isinstance(stmt, (ir.SeqStmts, ir.ControlFlowBody)):
            for child in stmt.stmts:
                walk(child)
        elif isinstance(stmt, ir.ForStmt):
            walk(stmt.body)
        elif isinstance(stmt, ir.IfStmt):
            walk(stmt.then_body)
            walk(stmt.else_body)
        elif (
            isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and getattr(stmt.value.op, "name", None) == _TILE_ALLOC
        ):
            allocs.append(stmt)

    walk(func.body)
    return allocs


def test_program_inline_local_memref_shares_single_alloc():
    program = pl.parse_program("""
import pypto.language as pl

@pl.program
class InlineLocalShare:
    @pl.function(type=pl.FunctionType.Inline)
    def write_buf(self, src: pl.Tensor[[16, 16], pl.FP32], mr: pl.MemRef):
        t_written: pl.Tile[[16, 16], pl.FP32, mr] = pl.tile.load(src, [0, 0], [16, 16])
        return

    @pl.function(type=pl.FunctionType.AIV)
    def main(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        scratch = pl.MemRef(pl.Mem.Vec)
        self.write_buf(x, scratch)
        r = scratch.tile([16, 16], pl.FP32)
        out = pl.tile.store(r, [0, 0], out)
        return out
""")
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        after = PassManager(OptimizationStrategy.Default).run_passes(program)

    main_fn = after.get_function("main")
    assert main_fn is not None
    assert len(_collect_tile_allocs(main_fn)) == 1
    written = [
        stmt.var.type.memref
        for stmt in _body_stmts(main_fn.body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.var.type, ir.TileType)
        and stmt.var.type.memref is not None
        and stmt.var.name_hint.startswith("t_written")
    ]
    assert len(written) == 1
    mr_w = written[0]
    mr_r = _find_var_memref(main_fn, "r")
    assert mr_w.base_.same_as(mr_r.base_)
    assert _const_int(mr_w.byte_offset_) == _const_int(mr_r.byte_offset_) == 0


def test_program_inline_distinct_callers_and_antialias():
    program = pl.parse_program("""
import pypto.language as pl

@pl.program
class InlineDistinctAndAntiAlias:
    @pl.function(type=pl.FunctionType.Inline)
    def write_buf(self, src: pl.Tensor[[16, 16], pl.FP32], mr: pl.MemRef):
        t_written: pl.Tile[[16, 16], pl.FP32, mr] = pl.tile.load(src, [0, 0], [16, 16])
        return

    @pl.function(type=pl.FunctionType.Inline)
    def own_local_same_name(self, src: pl.Tensor[[16, 16], pl.FP32]):
        scratch = pl.MemRef(pl.Mem.Vec)
        t_local: pl.Tile[[16, 16], pl.FP32, scratch] = pl.tile.load(src, [0, 0], [16, 16])
        return

    @pl.function(type=pl.FunctionType.AIV)
    def aiv_a(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        scratch = pl.MemRef(pl.Mem.Vec)
        self.write_buf(x, scratch)
        r = scratch.tile([16, 16], pl.FP32)
        return pl.tile.store(r, [0, 0], out)

    @pl.function(type=pl.FunctionType.AIV)
    def aiv_b(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        scratch = pl.MemRef(pl.Mem.Vec)
        self.write_buf(x, scratch)
        r = scratch.tile([16, 16], pl.FP32)
        return pl.tile.store(r, [0, 0], out)

    @pl.function(type=pl.FunctionType.AIV)
    def aiv_antialias(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        scratch = pl.MemRef(pl.Mem.Vec)
        self.own_local_same_name(x)
        r = scratch.tile([16, 16], pl.FP32)
        return pl.tile.store(r, [0, 0], out)
""")
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        after = PassManager(OptimizationStrategy.Default).run_passes(program)

    for name in ("aiv_a", "aiv_b"):
        fn = after.get_function(name)
        assert fn is not None
        assert len(_collect_tile_allocs(fn)) == 1
        mr_r = _find_var_memref(fn, "r")
        written = [
            stmt.var.type.memref
            for stmt in _body_stmts(fn.body)
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.var.type, ir.TileType)
            and stmt.var.type.memref is not None
            and stmt.var.name_hint.startswith("t_written")
        ]
        assert len(written) == 1
        assert written[0].base_.name_hint == mr_r.base_.name_hint
        assert _const_int(written[0].byte_offset_) == _const_int(mr_r.byte_offset_) == 0

    anti = after.get_function("aiv_antialias")
    assert anti is not None
    assert len(_collect_tile_allocs(anti)) == 2
    mr_r = _find_var_memref(anti, "r")
    local_mrs = [
        stmt.var.type.memref
        for stmt in _body_stmts(anti.body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.var.type, ir.TileType)
        and stmt.var.type.memref is not None
        and stmt.var.name_hint.startswith("t_local")
    ]
    assert len(local_mrs) == 1
    assert _const_int(local_mrs[0].byte_offset_) != _const_int(mr_r.byte_offset_)
    assert "scratch_1" in ir.python_print(anti)


def test_inline_local_allocation_forwarded_to_nested_helper():
    program = pl.parse_program("""
import pypto.language as pl

@pl.program
class NestedLocal:
    @pl.function(type=pl.FunctionType.Inline)
    def write(self, src: pl.Tensor[[16, 16], pl.FP32], buf: pl.MemRef):
        written: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(src, [0, 0], [16, 16])

    @pl.function(type=pl.FunctionType.Inline)
    def get(self, src: pl.Tensor[[16, 16], pl.FP32]) -> pl.Tile[[16, 16], pl.FP32]:
        buf = pl.MemRef(pl.Mem.Vec)
        self.write(src, buf)
        read = buf.tile([16, 16], pl.FP32)
        return read

    @pl.function(type=pl.FunctionType.AIV)
    def main(self, x: pl.Tensor[[16, 16], pl.FP32], y: pl.Tensor[[16, 16], pl.FP32],
             out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        a = self.get(x)
        b = self.get(y)
        pl.tile.store(pl.tile.add(a, b), [0, 0], out)
""")
    # The callee and caller must still share a base after an IR dump round-trip.
    reparsed = pl.parse_program(ir.python_print(program))
    after = passes.inline_functions()(reparsed)
    ir.assert_structural_equal(after, passes.inline_functions()(program))
    main = after.get_function("main")
    assert main is not None
    # Each write shares its parent helper's allocation, never the other call's.
    bases = [
        stmt.var.type.memref.base_
        for stmt in _body_stmts(main.body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.var.type, ir.TileType)
        and stmt.var.type.memref is not None
        and stmt.var.name_hint.startswith(("written", "read"))
    ]
    assert len(bases) == 4
    assert bases[0] is bases[1] and bases[2] is bases[3]
    assert bases[0] is not bases[2]
    ir.assert_structural_equal(after, pl.parse_program(ir.python_print(after)))


def test_outline_captures_scalar_used_only_in_tile_view(tmp_path):
    program = pl.parse_program("""
import pypto.language as pl

@pl.program
class DynamicTileView:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        rows: pl.Scalar[pl.INDEX],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        with pl.at(level=pl.Level.CORE_GROUP):
            b = pl.MemRef(pl.Mem.Vec, slots=2)
            _loaded: pl.Tile[[16, 16], pl.FP32, b[1]] = pl.tile.load(x, [0, 0], [16, 16])
            t = b[1].tile([16, 16], pl.FP32, valid_shape=[rows, 16])
            out = pl.tile.store(t, [0, 0], out)
        return out
""")
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        after = PassManager(OptimizationStrategy.Default).run_passes(program)
        incore = after.get_function("main_incore_0")
        assert incore is not None
        assert sum(p.name_hint.startswith("rows") for p in incore.params) == 1
        _compile_a5(program, tmp_path)


def test_outline_captures_dynamic_slot_index_and_compiles(tmp_path):
    sugar_prog = pl.parse_program("""
import pypto.language as pl

@pl.program
class DynamicSlotSugar:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        idx: pl.Scalar[pl.INDEX],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        with pl.at(level=pl.Level.CORE_GROUP):
            b = pl.MemRef(pl.Mem.Vec, slots=2)
            _t0: pl.Tile[[16, 16], pl.FP32, b[0]] = pl.tile.load(x, [0, 0], [16, 16])
            t1 = b[idx % 2].tile([16, 16], pl.FP32)
            out = pl.tile.store(t1, [0, 0], out)
        return out
""")
    ann_prog = pl.parse_program("""
import pypto.language as pl

@pl.program
class DynamicSlotAnnotation:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        idx: pl.Scalar[pl.INDEX],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        with pl.at(level=pl.Level.CORE_GROUP):
            b = pl.MemRef(pl.Mem.Vec, slots=2)
            t0: pl.Tile[[16, 16], pl.FP32, b[idx % 2]] = pl.tile.load(x, [0, 0], [16, 16])
            out = pl.tile.store(t0, [0, 0], out)
        return out
""")
    for label, prog in (("sugar", sugar_prog), ("ann", ann_prog)):
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)
        with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
            after = PassManager(OptimizationStrategy.Default).run_passes(prog)
        incore = after.get_function("main_incore_0")
        assert incore is not None
        assert any(p.name_hint.startswith("idx") for p in incore.params)

        backend.reset_for_testing()
        with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
            _compile_a5(prog, tmp_path / label)


def test_local_multislot_alignment_and_ptoas(tmp_path):
    vec_prog = pl.parse_program("""
import pypto.language as pl

@pl.program
class LocalVecAlign:
    @pl.function(type=pl.FunctionType.AIV)
    def main(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        ring = pl.MemRef(pl.Mem.Vec, slots=2, slot_bytes=1028)
        t0: pl.Tile[[16, 16], pl.FP32, ring[0]] = pl.tile.load(x, [0, 0], [16, 16])
        t1: pl.Tile[[16, 16], pl.FP32, ring[1]] = pl.tile.add(t0, t0)
        out = pl.tile.store(t1, [0, 0], out)
        return out
""")
    mat_prog = pl.parse_program("""
import pypto.language as pl

@pl.program
class LocalMatAlign:
    @pl.function(type=pl.FunctionType.AIC)
    def main(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        ring = pl.MemRef(pl.Mem.Mat, slots=2, slot_bytes=1028)
        t0: pl.Tile[[16, 16], pl.FP32, ring[0]] = pl.tile.load(x, [0, 0], [16, 16])
        t1: pl.Tile[[16, 16], pl.FP32, ring[1]] = pl.tile.load(x, [0, 0], [16, 16])
        out = pl.tile.store(t1, [0, 0], out)
        return out
""")
    fractal_mat_prog = pl.parse_program("""
import pypto.language as pl

@pl.program
class LocalMatFractalAlign:
    @pl.function(type=pl.FunctionType.AIC)
    def main(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        ring = pl.MemRef(pl.Mem.Mat, slots=2, slot_bytes=1028)
        t0: pl.Tile[
            [16, 16],
            pl.FP32,
            ring[0],
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
        ] = pl.tile.load(x, [0, 0], [16, 16])
        t1: pl.Tile[[16, 16], pl.FP32, ring[1]] = pl.tile.load(x, [0, 0], [16, 16])
        out = pl.tile.store(t1, [0, 0], out)
        return out
""")
    for prog, expected_stride in ((vec_prog, 1056), (mat_prog, 1536), (fractal_mat_prog, 1536)):
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)
        with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
            after = PassManager(OptimizationStrategy.Default).run_passes(prog)
        fn = after.get_function("main")
        assert fn is not None
        mr0 = _find_var_memref(fn, "t0")
        mr1 = _find_var_memref(fn, "t1")
        assert _const_int(mr0.byte_offset_) == 0
        assert mr0.size_ == expected_stride
        assert _const_int(mr1.byte_offset_) == expected_stride

    backend.reset_for_testing()
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        _compile_a5(vec_prog, tmp_path / "vec_ptoas")


def test_use_after_def_catches_dangling_write_only_slot_index():
    from pypto import DataType  # noqa: PLC0415

    span = ir.Span.unknown()
    base = ir.Var("ring", ir.PtrType(), span)
    dangling = ir.Var("dangling_slot", ir.ScalarType(DataType.INDEX), span)
    mr = ir.MemRef(
        base,
        0,
        0,
        span,
        is_pinned=True,
        slots=2,
        slot=dangling,
        declared_space=ir.MemorySpace.Vec,
    )
    dim = ir.ConstInt(16, DataType.INDEX, span)
    plain_tile = ir.TileType([dim, dim], DataType.FP32, memory_space=ir.MemorySpace.Vec)
    bound_tile = ir.TileType([dim, dim], DataType.FP32, memref=mr, memory_space=ir.MemorySpace.Vec)
    lhs = ir.Var("write_only", bound_tile, span)
    rhs = ir.Call(ir.Op("tile.create"), [ir.MakeTuple([dim, dim], span)], {}, None, plain_tile, span)
    func = ir.Function(
        "main",
        [],
        [],
        ir.SeqStmts([ir.AssignStmt(lhs, rhs, span), ir.ReturnStmt(span)], span),
        span,
        type=ir.FunctionType.AIV,
    )
    program = ir.Program([func], "DanglingSlot", span)
    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.UseAfterDef)
    diagnostics = passes.PropertyVerifierRegistry.verify(props, program)
    errors = [d for d in diagnostics if d.rule_name == "UseAfterDefCheck"]
    assert any("dangling_slot" in d.message for d in errors), diagnostics


def test_inline_body_local_memrefs_are_fresh_per_call():
    plain_prog = pl.parse_program("""
import pypto.language as pl

@pl.program
class InlinePlainLocalTwice:
    @pl.function(type=pl.FunctionType.Inline)
    def load_it(self, src: pl.Tensor[[16, 16], pl.FP32]) -> pl.Tile[[16, 16], pl.FP32]:
        tmp = pl.MemRef(pl.Mem.Vec)
        loaded: pl.Tile[[16, 16], pl.FP32, tmp] = pl.tile.load(src, [0, 0], [16, 16])
        return loaded

    @pl.function(type=pl.FunctionType.AIV)
    def main(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        y: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        a = self.load_it(x)
        b = self.load_it(y)
        pl.tile.store(pl.tile.add(a, b), [0, 0], out)
""")
    ann_prog = pl.parse_program("""
import pypto.language as pl

@pl.program
class InlineAnnLocalTwice:
    @pl.function(type=pl.FunctionType.Inline)
    def load_it(self, src: pl.Tensor[[16, 16], pl.FP32]) -> pl.Tile[[16, 16], pl.FP32]:
        tmp: pl.MemRef = pl.MemRef(pl.Mem.Vec)
        loaded: pl.Tile[[16, 16], pl.FP32, tmp] = pl.tile.load(src, [0, 0], [16, 16])
        return loaded

    @pl.function(type=pl.FunctionType.AIV)
    def main(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        y: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        a = self.load_it(x)
        b = self.load_it(y)
        pl.tile.store(pl.tile.add(a, b), [0, 0], out)
""")
    for prog in (plain_prog, ann_prog):
        printed = ir.python_print(prog)
        ir.assert_structural_equal(prog, pl.parse_program(printed))

        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)
        with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
            after = PassManager(OptimizationStrategy.Default).run_passes(prog)
        main_fn = after.get_function("main")
        assert main_fn is not None
        offsets = [
            _const_int(stmt.var.type.memref.byte_offset_)
            for stmt in _body_stmts(main_fn.body)
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.var.type, ir.TileType)
            and stmt.var.type.memref is not None
            and stmt.var.name_hint.startswith("loaded")
        ]
        assert len(offsets) == 2
        assert offsets[0] != offsets[1]


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_inline_explicit_named_memrefs_share_across_call_sites(planner):
    program = pl.parse_program("""
import pypto.language as pl

@pl.program
class InlineNamedShared:
    @pl.function(type=pl.FunctionType.Inline)
    def extract_act(self, slot: pl.Scalar[pl.INDEX]) -> pl.Tile[[32, 32], pl.BF16, pl.Mem.Left]:
        l1: pl.Tile[[32, 32], pl.BF16, pl.MemRef("activation_l1", slots=2)[slot], pl.Mem.Mat] = (
            pl.tile.create([32, 32], pl.BF16, target_memory=pl.Mem.Mat)
        )
        return pl.tile.move(l1, target_memory=pl.Mem.Left)

    @pl.function(type=pl.FunctionType.Inline)
    def acc_slot(self, idx: pl.Scalar[pl.INDEX]) -> pl.Tile[[32, 32], pl.FP32, pl.Mem.Acc]:
        acc: pl.Tile[[32, 32], pl.FP32, pl.MemRef("token_acc", slots=2)[idx], pl.Mem.Acc] = (
            pl.tile.create([32, 32], pl.FP32, target_memory=pl.Mem.Acc)
        )
        return acc

    @pl.function(type=pl.FunctionType.AIC)
    def aic(
        self,
        w_in: pl.Tensor[[32, 32], pl.BF16],
        out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
    ):
        priv: pl.Tile[[64, 256], pl.FP32, pl.Mem.Mat] = pl.tile.create(
            [64, 256], pl.FP32, target_memory=pl.Mem.Mat
        )
        w = pl.tile.load(w_in, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        rhs = pl.tile.move(w, target_memory=pl.Mem.Right)
        lhs0 = self.extract_act(0)
        lhs1 = self.extract_act(1)
        acc0 = self.acc_slot(0)
        acc1 = self.acc_slot(1)
        acc0 = pl.tile.matmul_acc(acc0, lhs0, rhs, init_cond=True)
        acc1 = pl.tile.matmul_acc(acc1, lhs1, rhs, init_cond=True)
        pl.tile.store(acc0, [0, 0], out)
        pl.tile.store(acc1, [0, 0], out)
        _keep = priv

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self, a_in: pl.Tensor[[32, 32], pl.BF16]):
        patch: pl.Tile[
            [32, 32],
            pl.BF16,
            pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
        ] = pl.tile.load(a_in, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
        dst0: pl.Tile[[32, 32], pl.BF16, pl.MemRef("activation_l1", slots=2)[0], pl.Mem.Mat] = (
            pl.tile.create([32, 32], pl.BF16, target_memory=pl.Mem.Mat)
        )
        dst1: pl.Tile[[32, 32], pl.BF16, pl.MemRef("activation_l1", slots=2)[1], pl.Mem.Mat] = (
            pl.tile.create([32, 32], pl.BF16, target_memory=pl.Mem.Mat)
        )
        _w0 = pl.tile.assemble(dst0, patch, [0, 0])
        _w1 = pl.tile.assemble(dst1, patch, [0, 0])

    @pl.function(type=pl.FunctionType.Group)
    def grp(
        self,
        a_in: pl.Tensor[[32, 32], pl.BF16],
        w_in: pl.Tensor[[32, 32], pl.BF16],
        out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
    ):
        self.aic(w_in, out)
        self.aiv(a_in)
""")
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    with passes.PassContext([], memory_planner=planner):
        after = PassManager(OptimizationStrategy.Default).run_passes(program)

    aic = _must_func(after, "aic")
    aiv = _must_func(after, "aiv")

    def collect_prefix(func: ir.Function, prefix: str) -> list[ir.MemRef]:
        return [
            stmt.var.type.memref
            for stmt in _body_stmts(func.body)
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.var.type, ir.TileType)
            and stmt.var.type.memref is not None
            and stmt.var.name_hint.startswith(prefix)
        ]

    l1_mrs = collect_prefix(aic, "l1_inline")
    acc_mrs = collect_prefix(aic, "acc_inline")
    assert len(l1_mrs) == 2
    assert len(acc_mrs) == 2
    assert l1_mrs[0].base_ is l1_mrs[1].base_
    assert acc_mrs[0].base_ is acc_mrs[1].base_
    assert _const_int(l1_mrs[0].byte_offset_) == _const_int(_find_var_memref(aiv, "dst0").byte_offset_)
    assert _const_int(l1_mrs[1].byte_offset_) == _const_int(_find_var_memref(aiv, "dst1").byte_offset_)
    assert _const_int(l1_mrs[0].byte_offset_) != _const_int(l1_mrs[1].byte_offset_)
    assert _const_int(acc_mrs[0].byte_offset_) != _const_int(acc_mrs[1].byte_offset_)


def test_inline_base_avoids_user_param_name_collision():
    prog = pl.parse_program("""
import pypto.language as pl

@pl.program
class NameCollision:
    @pl.function(type=pl.FunctionType.Inline)
    def write(self, src: pl.Tensor[[16, 16], pl.FP32], buf: pl.MemRef):
        _written: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(src, [0, 0], [16, 16])

    @pl.function(type=pl.FunctionType.AIV)
    def main(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        _inline_base: pl.Scalar[pl.INDEX],
        _inline_base_1: pl.Scalar[pl.INDEX],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        buf = pl.MemRef(pl.Mem.Vec)
        self.write(x, buf)
        r = buf.tile([16, 16], pl.FP32)
        pl.tile.store(r, [0, 0], out)
""")
    printed = ir.python_print(prog)
    assert "_inline_base_2" in printed
    ir.assert_structural_equal(prog, pl.parse_program(printed))


def test_mixed_group_disambiguates_repeated_inline_shared_memrefs():
    prog = pl.parse_program("""
import pypto.language as pl

@pl.program
class TwoSharedSameName:
    @pl.function(type=pl.FunctionType.Inline)
    def step(
        self,
        x: pl.Tensor[[32, 32], pl.BF16],
        w: pl.Tensor[[32, 32], pl.BF16],
        out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
    ):
        buf = pl.MemRef(pl.Mem.Mat)
        patch: pl.Tile[
            [32, 32],
            pl.BF16,
            pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
        ] = pl.tile.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
        dst = buf.tile([32, 32], pl.BF16)
        _w = pl.tile.assemble(dst, patch, [0, 0])
        a = buf.tile([32, 32], pl.BF16)
        b = pl.tile.load(w, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        lhs = pl.tile.move(a, target_memory=pl.Mem.Left)
        rhs = pl.tile.move(b, target_memory=pl.Mem.Right)
        pl.tile.store(pl.tile.matmul(lhs, rhs), [0, 0], out)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        x: pl.Tensor[[32, 32], pl.BF16],
        w: pl.Tensor[[32, 32], pl.BF16],
        out1: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
        out2: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
    ):
        with pl.at(level=pl.Level.CORE_GROUP):
            self.step(x, w, out1)
            self.step(x, w, out2)
""")
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        after = PassManager(OptimizationStrategy.Default).run_passes(prog)

    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.AllocatedMemoryAddr)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        passes.run_verifier(props)(after)

    aic = next(f for f in after.functions.values() if f.func_type == ir.FunctionType.AIC)
    aiv = next(f for f in after.functions.values() if f.func_type == ir.FunctionType.AIV)
    aic_shared = [
        _const_int(stmt.var.type.memref.byte_offset_)
        for stmt in _body_stmts(aic.body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.var.type, ir.TileType)
        and stmt.var.type.memref is not None
        and stmt.var.type.memref.scope_ == ir.MemRefScope.Group
    ]
    aiv_shared = [
        _const_int(stmt.var.type.memref.byte_offset_)
        for stmt in _body_stmts(aiv.body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.var.type, ir.TileType)
        and stmt.var.type.memref is not None
        and stmt.var.type.memref.scope_ == ir.MemRefScope.Group
    ]
    assert len(set(aic_shared)) == 2
    assert set(aic_shared) == set(aiv_shared)


def test_unused_var_sees_inline_memref_tile_call_slot_index():
    prog = pl.parse_program("""
import pypto.language as pl

@pl.program
class UnnamedSlotCall:
    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self, a: pl.Tensor[[32, 32], pl.BF16], i: pl.Scalar[pl.INDEX]):
        act_l1 = pl.MemRef(pl.Mem.Mat, slots=2, scope=pl.MemRefScope.Group)
        s = i % 2
        patch: pl.Tile[
            [32, 32],
            pl.BF16,
            pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
        ] = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
        _w = pl.tile.assemble(act_l1[s].tile([32, 32], pl.BF16), patch, [0, 0])
""")
    checks = passes.DiagnosticCheckSet()
    checks.insert(passes.DiagnosticCheck.UnusedVariable)
    diags = passes.DiagnosticCheckRegistry.run_checks(checks, passes.DiagnosticPhase.PRE_PIPELINE, prog)
    assert all("'s'" not in d.message for d in diags if d.severity == passes.DiagnosticSeverity.Warning)


def test_use_after_def_catches_dangling_unnamed_call_slot_index():
    from pypto import DataType  # noqa: PLC0415

    span = ir.Span.unknown()
    base = ir.Var("ring", ir.PtrType(), span)
    dangling = ir.Var("dangling_slot", ir.ScalarType(DataType.INDEX), span)
    mr = ir.MemRef(
        base,
        0,
        0,
        span,
        is_pinned=True,
        slots=2,
        slot=dangling,
        declared_space=ir.MemorySpace.Vec,
    )
    dim = ir.ConstInt(16, DataType.INDEX, span)
    zero = ir.ConstInt(0, DataType.INDEX, span)
    bound_tile = ir.TileType([dim, dim], DataType.FP32, memref=mr, memory_space=ir.MemorySpace.Vec)
    create_call = ir.Call(ir.Op("tile.create"), [ir.MakeTuple([dim, dim], span)], {}, None, bound_tile, span)
    out_t = ir.Var("out", ir.TensorType([dim, dim], DataType.FP32), span)
    store_call = ir.create_op_call(
        "tile.store", [create_call, ir.MakeTuple([zero, zero], span), out_t], {}, span
    )
    func = ir.Function(
        "main",
        [out_t],
        [],
        ir.SeqStmts([ir.EvalStmt(store_call, span), ir.ReturnStmt(span)], span),
        span,
        type=ir.FunctionType.AIV,
    )
    program = ir.Program([func], "DanglingCallSlot", span)
    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.UseAfterDef)
    diagnostics = passes.PropertyVerifierRegistry.verify(props, program)
    errors = [d for d in diagnostics if d.rule_name == "UseAfterDefCheck"]
    assert any("dangling_slot" in d.message for d in errors), diagnostics


def test_inline_memref_roundtrip_avoids_shadowed_inline_base_collision():
    program = pl.parse_program("""
import pypto.language as pl

@pl.program
class ShadowedInlineBase:
    @pl.function(type=pl.FunctionType.Inline)
    def write_buf(self, x: pl.Tensor[[32, 32], pl.BF16], mr: pl.MemRef):
        _dst: pl.Tile[[32, 32], pl.BF16, mr] = pl.tile.load(x, [0, 0], [32, 32])

    @pl.function(type=pl.FunctionType.AIV)
    def caller(
        self,
        x: pl.Tensor[[32, 32], pl.BF16],
        _inline_base: pl.Scalar[pl.INDEX],
        out: pl.Out[pl.Tensor[[32, 32], pl.BF16]],
    ):
        buf = pl.MemRef(pl.Mem.Vec)
        for _inline_base in pl.range(2):
            self.write_buf(x, buf)
            val = buf.tile([32, 32], pl.BF16)
            pl.tile.store(val, [0, 0], out)
""")
    printed = ir.python_print(program)
    assert '_inline_base = pl.MemRef("buf").base_' not in printed
    assert '_inline_base_1 = pl.MemRef("buf").base_' not in printed
    assert '_inline_base_2 = pl.MemRef("buf").base_' in printed
    ir.assert_structural_equal(program, pl.parse_program(printed))


def _run_default_a5(prog: ir.Program, planner: passes.MemoryPlanner) -> ir.Program:
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    with passes.PassContext([], memory_planner=planner):
        return PassManager(OptimizationStrategy.Default).run_passes(prog)


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_roundtrip_preserves_distinct_caller_and_inline_allocations(planner):
    @pl.program
    class Copy:
        @pl.function(type=pl.FunctionType.Inline)
        def copy(self, src: pl.Tensor[[16, 16], pl.FP32], dst: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
            b: pl.Tile[[16, 16], pl.FP32, pl.MemRef("buf", pl.Mem.Vec)] = pl.tile.load(src, [0, 0], [16, 16])
            pl.tile.store(b, [0, 0], dst)

        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            x: pl.Tensor[[16, 16], pl.FP32],
            y: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            z: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ):
            buf = pl.MemRef(pl.Mem.Vec)
            a: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
            self.copy(x, y)
            pl.tile.store(a, [0, 0], z)

    restored = pl.parse_program(ir.python_print(Copy))
    ir.assert_structural_equal(Copy, restored)
    for prog in (Copy, restored):
        fn = _must_func(_run_default_a5(prog, planner), "main")
        assert len(_collect_tile_allocs(fn)) == 2


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_two_inline_helpers_share_module_named_and_mixed_memrefs(planner):
    shared_mod = pl.MemRef(pl.Mem.Vec)

    @pl.program
    class SharedModule:
        @pl.function(type=pl.FunctionType.Inline)
        def write_mod(self, src: pl.Tensor[[16, 16], pl.FP32]):
            tw: pl.Tile[[16, 16], pl.FP32, shared_mod] = pl.tile.load(src, [0, 0], [16, 16])
            return tw

        @pl.function(type=pl.FunctionType.Inline)
        def read_mod(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
            tr = shared_mod.tile([16, 16], pl.FP32)
            pl.tile.store(tr, [0, 0], out)

        @pl.function(type=pl.FunctionType.AIV)
        def main(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
            _w = self.write_mod(x)
            self.read_mod(out)

    @pl.program
    class SharedExplicitInline:
        @pl.function(type=pl.FunctionType.Inline)
        def write_named(self, src: pl.Tensor[[16, 16], pl.FP32]):
            tw: pl.Tile[[16, 16], pl.FP32, pl.MemRef("shared", pl.Mem.Vec, slots=2)[1]] = pl.tile.load(
                src, [0, 0], [16, 16]
            )
            return tw

        @pl.function(type=pl.FunctionType.Inline)
        def read_named(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
            tr = pl.MemRef("shared", pl.Mem.Vec, slots=2)[1].tile([16, 16], pl.FP32)
            pl.tile.store(tr, [0, 0], out)

        @pl.function(type=pl.FunctionType.AIV)
        def main(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
            _w = self.write_named(x)
            self.read_named(out)

    @pl.program
    class SharedExplicitLocalVar:
        @pl.function(type=pl.FunctionType.Inline)
        def write_local_named(self, src: pl.Tensor[[16, 16], pl.FP32]):
            buf = pl.MemRef("shared_var", pl.Mem.Vec)
            tw: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(src, [0, 0], [16, 16])
            return tw

        @pl.function(type=pl.FunctionType.Inline)
        def read_local_named(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
            buf = pl.MemRef("shared_var", pl.Mem.Vec)
            tr = buf.tile([16, 16], pl.FP32)
            pl.tile.store(tr, [0, 0], out)

        @pl.function(type=pl.FunctionType.AIV)
        def main(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
            _w = self.write_local_named(x)
            self.read_local_named(out)

    @pl.program
    class SharedCallerAndInline:
        @pl.function(type=pl.FunctionType.Inline)
        def write_mod(self, src: pl.Tensor[[16, 16], pl.FP32]):
            tw: pl.Tile[[16, 16], pl.FP32, shared_mod] = pl.tile.load(src, [0, 0], [16, 16])
            return tw

        @pl.function(type=pl.FunctionType.AIV)
        def main(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
            _w = self.write_mod(x)
            tr = shared_mod.tile([16, 16], pl.FP32)
            pl.tile.store(tr, [0, 0], out)

    @pl.program
    class SharedMixedParamAndNamed:
        @pl.function(type=pl.FunctionType.Inline)
        def write_param(self, src: pl.Tensor[[16, 16], pl.FP32], mr: pl.MemRef):
            tw: pl.Tile[[16, 16], pl.FP32, mr] = pl.tile.load(src, [0, 0], [16, 16])
            return tw

        @pl.function(type=pl.FunctionType.Inline)
        def read_named(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
            tr = pl.MemRef("shared_mix", pl.Mem.Vec).tile([16, 16], pl.FP32)
            pl.tile.store(tr, [0, 0], out)

        @pl.function(type=pl.FunctionType.AIV)
        def main(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
            buf = pl.MemRef("shared_mix", pl.Mem.Vec)
            _w = self.write_param(x, buf)
            self.read_named(out)

    @pl.program
    class SharedNestedForwardMod:
        @pl.function(type=pl.FunctionType.Inline)
        def child_w(self, src: pl.Tensor[[16, 16], pl.FP32], mr: pl.MemRef):
            tw: pl.Tile[[16, 16], pl.FP32, mr] = pl.tile.load(src, [0, 0], [16, 16])
            return tw

        @pl.function(type=pl.FunctionType.Inline)
        def child_r(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32]], mr: pl.MemRef):
            tr = mr.tile([16, 16], pl.FP32)
            pl.tile.store(tr, [0, 0], out)

        @pl.function(type=pl.FunctionType.Inline)
        def mid_w(self, src: pl.Tensor[[16, 16], pl.FP32]):
            return self.child_w(src, shared_mod)

        @pl.function(type=pl.FunctionType.Inline)
        def mid_r(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
            self.child_r(out, shared_mod)

        @pl.function(type=pl.FunctionType.AIV)
        def main(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
            _w = self.mid_w(x)
            self.mid_r(out)

    for prog in (
        SharedModule,
        SharedExplicitInline,
        SharedExplicitLocalVar,
        SharedCallerAndInline,
        SharedMixedParamAndNamed,
        SharedNestedForwardMod,
    ):
        printed = ir.python_print(prog)
        ir.assert_structural_equal(prog, pl.parse_program(printed))

        after = _run_default_a5(prog, planner)
        main_fn = _must_func(after, "main")
        assert len(_collect_tile_allocs(main_fn)) == 1
        tw_mr = next(
            stmt.var.type.memref
            for stmt in _body_stmts(main_fn.body)
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.var.type, ir.TileType)
            and stmt.var.type.memref is not None
            and stmt.var.name_hint.startswith("tw")
        )
        tr_mr = next(
            stmt.var.type.memref
            for stmt in _body_stmts(main_fn.body)
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.var.type, ir.TileType)
            and stmt.var.type.memref is not None
            and stmt.var.name_hint.startswith("tr")
        )
        assert tw_mr.base_ is tr_mr.base_
        assert _const_int(tw_mr.byte_offset_) == _const_int(tr_mr.byte_offset_)


def test_group_and_core_group_with_two_inlines_share_memref():
    shared_l1 = pl.MemRef(pl.Mem.Mat)

    @pl.program
    class GroupTwoInlines:
        @pl.function(type=pl.FunctionType.Inline)
        def aiv_write(self, x: pl.Tensor[[16, 16], pl.FP32]):
            tw: pl.Tile[[16, 16], pl.FP32, pl.MemRef("shared_g", pl.Mem.Vec)] = pl.tile.load(
                x, [0, 0], [16, 16]
            )
            return tw

        @pl.function(type=pl.FunctionType.Inline)
        def aiv_read(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
            tr = pl.MemRef("shared_g", pl.Mem.Vec).tile([16, 16], pl.FP32)
            pl.tile.store(tr, [0, 0], out)

        @pl.function(type=pl.FunctionType.AIV)
        def aiv(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
            _w = self.aiv_write(x)
            self.aiv_read(out)

        @pl.function(type=pl.FunctionType.AIC)
        def aic(self):
            _peer = pl.MemRef("shared_g", pl.Mem.Vec).tile([16, 16], pl.FP32)

        @pl.function(type=pl.FunctionType.Group)
        def grp(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
            self.aic()
            self.aiv(x, out)

    after_grp = _run_default_a5(GroupTwoInlines, passes.MemoryPlanner.PYPTO)
    aiv_fn = _must_func(after_grp, "aiv")
    aic_fn = _must_func(after_grp, "aic")
    assert len(_collect_tile_allocs(aiv_fn)) == 1
    peer_mr = _find_var_memref(aic_fn, "_peer")
    tw_mr = next(
        stmt.var.type.memref
        for stmt in _body_stmts(aiv_fn.body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.var.type, ir.TileType)
        and stmt.var.type.memref is not None
        and stmt.var.name_hint.startswith("tw")
    )
    assert _const_int(tw_mr.byte_offset_) == _const_int(peer_mr.byte_offset_)

    @pl.program
    class CoreGroupTwoInlines:
        @pl.function(type=pl.FunctionType.Inline)
        def write_l1(self, x: pl.Tensor[[32, 32], pl.BF16]):
            patch: pl.Tile[
                [32, 32],
                pl.BF16,
                pl.Mem.Vec,
                pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
            ] = pl.tile.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
            dst = shared_l1.tile([32, 32], pl.BF16)
            _w = pl.tile.assemble(dst, patch, [0, 0])

        @pl.function(type=pl.FunctionType.Inline)
        def read_l1(self, w: pl.Tensor[[32, 32], pl.BF16], out: pl.Out[pl.Tensor[[32, 32], pl.FP32]]):
            a = shared_l1.tile([32, 32], pl.BF16)
            b = pl.tile.load(w, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            lhs = pl.tile.move(a, target_memory=pl.Mem.Left)
            rhs = pl.tile.move(b, target_memory=pl.Mem.Right)
            pl.tile.store(pl.tile.matmul(lhs, rhs), [0, 0], out)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            x: pl.Tensor[[32, 32], pl.BF16],
            w: pl.Tensor[[32, 32], pl.BF16],
            out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
        ):
            with pl.at(level=pl.Level.CORE_GROUP):
                self.write_l1(x)
                self.read_l1(w, out)

    after_cg = _run_default_a5(CoreGroupTwoInlines, passes.MemoryPlanner.PYPTO)
    aic_cg = next(f for f in after_cg.functions.values() if f.func_type == ir.FunctionType.AIC)
    aiv_cg = next(f for f in after_cg.functions.values() if f.func_type == ir.FunctionType.AIV)
    aic_allocs = [
        a
        for a in _collect_tile_allocs(aic_cg)
        if isinstance(a.value, ir.Call) and dict(a.value.kwargs).get("shared_id")
    ]
    aiv_allocs = [
        a
        for a in _collect_tile_allocs(aiv_cg)
        if isinstance(a.value, ir.Call) and dict(a.value.kwargs).get("shared_id")
    ]
    assert len(aic_allocs) == 1 and len(aiv_allocs) == 1
    assert isinstance(aic_allocs[0].value, ir.Call) and isinstance(aiv_allocs[0].value, ir.Call)
    assert dict(aic_allocs[0].value.kwargs)["shared_id"] == dict(aiv_allocs[0].value.kwargs)["shared_id"]
    assert aic_allocs[0].var is aiv_allocs[0].var


def test_inline_unnamed_local_isolation_and_module_shadowing():
    shadow_buf = pl.MemRef(pl.Mem.Vec)

    @pl.program
    class NestedUnnamedLocals:
        @pl.function(type=pl.FunctionType.Inline)
        def inner(self, src: pl.Tensor[[16, 16], pl.FP32]) -> pl.Tile[[16, 16], pl.FP32]:
            tmp = pl.MemRef(pl.Mem.Vec)
            t_in: pl.Tile[[16, 16], pl.FP32, tmp] = pl.tile.load(src, [0, 0], [16, 16])
            return t_in

        @pl.function(type=pl.FunctionType.Inline)
        def outer(
            self, x: pl.Tensor[[16, 16], pl.FP32], y: pl.Tensor[[16, 16], pl.FP32]
        ) -> pl.Tile[[16, 16], pl.FP32]:
            tmp = pl.MemRef(pl.Mem.Vec)
            t_out: pl.Tile[[16, 16], pl.FP32, tmp] = pl.tile.load(x, [0, 0], [16, 16])
            t_nested = self.inner(y)
            return pl.tile.add(t_out, t_nested)

        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            x: pl.Tensor[[16, 16], pl.FP32],
            y: pl.Tensor[[16, 16], pl.FP32],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ):
            pl.tile.store(self.outer(x, y), [0, 0], out)

    printed_nested = ir.python_print(NestedUnnamedLocals)
    ir.assert_structural_equal(NestedUnnamedLocals, pl.parse_program(printed_nested))
    after_nested = _run_default_a5(NestedUnnamedLocals, passes.MemoryPlanner.PYPTO)
    nested_fn = _must_func(after_nested, "main")
    nested_offsets = [
        _const_int(stmt.var.type.memref.byte_offset_)
        for stmt in _body_stmts(nested_fn.body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.var.type, ir.TileType)
        and stmt.var.type.memref is not None
        and stmt.var.name_hint.startswith(("t_out", "t_in"))
    ]
    assert len(nested_offsets) == 2
    assert nested_offsets[0] != nested_offsets[1]

    @pl.program
    class ShadowModuleBuf:
        @pl.function(type=pl.FunctionType.Inline)
        def write_mod(self, src: pl.Tensor[[16, 16], pl.FP32]):
            tw: pl.Tile[[16, 16], pl.FP32, shadow_buf] = pl.tile.load(src, [0, 0], [16, 16])
            return tw

        @pl.function(type=pl.FunctionType.Inline)
        def read_mod(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
            tr = shadow_buf.tile([16, 16], pl.FP32)
            pl.tile.store(tr, [0, 0], out)

        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            x: pl.Tensor[[16, 16], pl.FP32],
            out1: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            out2: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ):
            shadow_buf = pl.MemRef(pl.Mem.Vec)
            t_local: pl.Tile[[16, 16], pl.FP32, shadow_buf] = pl.tile.load(x, [0, 0], [16, 16])
            _w = self.write_mod(x)
            self.read_mod(out1)
            pl.tile.store(t_local, [0, 0], out2)

    printed_shadow = ir.python_print(ShadowModuleBuf)
    ir.assert_structural_equal(ShadowModuleBuf, pl.parse_program(printed_shadow))
    after_shadow = _run_default_a5(ShadowModuleBuf, passes.MemoryPlanner.PYPTO)
    shadow_fn = _must_func(after_shadow, "main")
    assert len(_collect_tile_allocs(shadow_fn)) == 2
    local_mr = _find_var_memref(shadow_fn, "t_local")
    tw_mr = next(
        stmt.var.type.memref
        for stmt in _body_stmts(shadow_fn.body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.var.type, ir.TileType)
        and stmt.var.type.memref is not None
        and stmt.var.name_hint.startswith("tw")
    )
    tr_mr = next(
        stmt.var.type.memref
        for stmt in _body_stmts(shadow_fn.body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.var.type, ir.TileType)
        and stmt.var.type.memref is not None
        and stmt.var.name_hint.startswith("tr")
    )
    assert tw_mr.base_ is tr_mr.base_
    assert _const_int(tw_mr.byte_offset_) == _const_int(tr_mr.byte_offset_)
    assert local_mr.base_ is not tw_mr.base_
    assert _const_int(local_mr.byte_offset_) != _const_int(tw_mr.byte_offset_)


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_group_distinguishes_anonymous_and_explicit_same_name_memrefs(planner):
    @pl.program
    class Mismatch:
        @pl.function(type=pl.FunctionType.AIC)
        def aic(self):
            buf = pl.MemRef(pl.Mem.Mat, scope=pl.MemRefScope.Group)
            _w = buf.tile([16, 16], pl.FP32)

        @pl.function(type=pl.FunctionType.AIV)
        def aiv(self):
            _r = pl.MemRef("buf", pl.Mem.Mat, scope=pl.MemRefScope.Group).tile([16, 16], pl.FP32)

        @pl.function(type=pl.FunctionType.Group)
        def grp(self):
            self.aic()
            self.aiv()

    with pytest.raises(ValueError, match="no matching declaration"):
        _run_default_a5(Mismatch, planner)

    both_pairs = pl.parse_program("""
import pypto.language as pl

buf = pl.MemRef(pl.Mem.Mat, scope=pl.MemRefScope.Group)

@pl.program
class BothPairs:
    @pl.function(type=pl.FunctionType.AIC)
    def aic(self):
        _w_anon = buf.tile([16, 16], pl.FP32)
        _w_named = pl.MemRef("buf", pl.Mem.Mat, scope=pl.MemRefScope.Group).tile([16, 16], pl.FP32)

    @pl.function(type=pl.FunctionType.AIV)
    def aiv(self):
        _r_anon = buf.tile([16, 16], pl.FP32)
        _r_named = pl.MemRef("buf", pl.Mem.Mat, scope=pl.MemRefScope.Group).tile([16, 16], pl.FP32)

    @pl.function(type=pl.FunctionType.Group)
    def grp(self):
        self.aic()
        self.aiv()
""")
    printed = ir.python_print(both_pairs)
    restored = pl.parse_program(printed)
    ir.assert_structural_equal(both_pairs, restored)

    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.AllocatedMemoryAddr)
    for prog in (both_pairs, restored):
        after = _run_default_a5(prog, planner)
        with passes.PassContext([], memory_planner=planner):
            passes.run_verifier(props)(after)
        aic_fn = _must_func(after, "aic")
        aiv_fn = _must_func(after, "aiv")
        aic_shared = {
            str(dict(a.value.kwargs)["shared_id"]): a.var
            for a in _collect_tile_allocs(aic_fn)
            if isinstance(a.value, ir.Call) and dict(a.value.kwargs).get("shared_id")
        }
        aiv_shared = {
            str(dict(a.value.kwargs)["shared_id"]): a.var
            for a in _collect_tile_allocs(aiv_fn)
            if isinstance(a.value, ir.Call) and dict(a.value.kwargs).get("shared_id")
        }
        assert set(aic_shared) == {"grp::buf", "grp::buf_1"}
        assert set(aiv_shared) == {"grp::buf", "grp::buf_1"}
        for sid in ("grp::buf", "grp::buf_1"):
            assert aic_shared[sid] is aiv_shared[sid]
        assert aic_shared["grp::buf"] is not aic_shared["grp::buf_1"]
        anon_mr = _find_var_memref(aiv_fn, "_r_anon")
        named_mr = _find_var_memref(aiv_fn, "_r_named")
        assert anon_mr.base_ is not named_mr.base_
        assert _const_int(anon_mr.byte_offset_) != _const_int(named_mr.byte_offset_)


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_inline_macro_local_memref_does_not_clobber_caller_scope(planner):
    """Body-local bindings in @pl.inline must never clobber caller MemRef handles or variables."""
    # Case 1: Caller local MemRef vs same-named body-local MemRef inside @pl.inline.
    scope_src = """
import pypto.language as pl

@pl.inline
def helper(src: pl.Tensor[[16, 16], pl.FP32]) -> pl.Tile[[16, 16], pl.FP32]:
    buf = pl.MemRef(pl.Mem.Vec)
    inner: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(src, [0, 0], [16, 16])
    return pl.tile.add(inner, inner)

@pl.program
class Scope:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        y: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        buf = pl.MemRef(pl.Mem.Vec)
        outer: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
        tmp = helper(y)
        reread = buf.tile([16, 16], pl.FP32)
        return pl.tile.store(pl.tile.add(tmp, reread), [0, 0], out)
"""
    scope_prog = pl.parse_program(scope_src)
    kernel = _must_func(scope_prog, "kernel")
    outer_mr = _find_var_memref(kernel, "outer")
    inner_mr = _find_var_memref(kernel, "inner")
    reread_mr = _find_var_memref(kernel, "reread")
    assert reread_mr.base_.same_as(outer_mr.base_)
    assert not reread_mr.base_.same_as(inner_mr.base_)

    after_scope = _run_default_a5(scope_prog, planner)
    kernel_after = _must_func(after_scope, "kernel")
    outer_after = _find_var_memref(kernel_after, "outer")
    inner_after = _find_var_memref(kernel_after, "inner")
    reread_after = _find_var_memref(kernel_after, "reread")
    assert reread_after.base_.same_as(outer_after.base_)
    assert _const_int(reread_after.byte_offset_) == _const_int(outer_after.byte_offset_)
    assert not reread_after.base_.same_as(inner_after.base_)

    # Case 2: Group-passed MemRef parameter vs same-named local MemRef inside @pl.inline.
    group_src = """
import pypto.language as pl

@pl.inline
def helper(src: pl.Tensor[[16, 16], pl.FP32]) -> pl.Tile[[16, 16], pl.FP32]:
    buf = pl.MemRef(pl.Mem.Vec)
    inner: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(src, [0, 0], [16, 16])
    return pl.tile.add(inner, inner)

@pl.program
class GroupScope:
    @pl.function(type=pl.FunctionType.AIC)
    def produce(self, buf: pl.MemRef):
        _w = buf.tile([16, 16], pl.FP32)

    @pl.function(type=pl.FunctionType.AIV)
    def consume(
        self,
        buf: pl.MemRef,
        y: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        tmp = helper(y)
        reread = buf.tile([16, 16], pl.FP32)
        return pl.tile.store(pl.tile.add(tmp, reread), [0, 0], out)

    @pl.function(type=pl.FunctionType.Group)
    def grp(self, y: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        buf = pl.MemRef(pl.Mem.Vec)
        self.produce(buf)
        return self.consume(buf, y, out)
"""
    group_prog = pl.parse_program(group_src)
    w_mr = _find_var_memref(_must_func(group_prog, "produce"), "_w")
    consume_fn = _must_func(group_prog, "consume")
    assert _find_var_memref(consume_fn, "reread").base_.same_as(w_mr.base_)
    assert not _find_var_memref(consume_fn, "inner").base_.same_as(w_mr.base_)

    # Case 3: Caller ordinary variable vs same-named local MemRef inside @pl.inline,
    # and reverse: caller MemRef vs same-named ordinary variable inside @pl.inline.
    ordinary_src = """
import pypto.language as pl

@pl.inline
def helper_memref(src: pl.Tensor[[16, 16], pl.FP32]) -> pl.Tile[[16, 16], pl.FP32]:
    val = pl.MemRef(pl.Mem.Vec)
    inner: pl.Tile[[16, 16], pl.FP32, val] = pl.tile.load(src, [0, 0], [16, 16])
    return inner

@pl.inline
def helper_var(src: pl.Tensor[[16, 16], pl.FP32]) -> pl.Tile[[16, 16], pl.FP32]:
    buf = pl.tile.load(src, [0, 0], [16, 16])
    return buf

@pl.inline
def helper_pass_and_local(
    shared: pl.MemRef, src: pl.Tensor[[16, 16], pl.FP32]
) -> pl.Tile[[16, 16], pl.FP32]:
    priv = pl.MemRef(pl.Mem.Vec)
    p_tile: pl.Tile[[16, 16], pl.FP32, priv] = pl.tile.load(src, [0, 0], [16, 16])
    s_tile = shared.tile([16, 16], pl.FP32)
    return pl.tile.add(p_tile, s_tile)

@pl.program
class MixedNames:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        y: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        val = pl.tile.load(x, [0, 0], [16, 16])
        buf = pl.MemRef(pl.Mem.Vec)
        outer: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
        t1 = helper_memref(y)
        t2 = helper_var(y)
        t3 = helper_pass_and_local(buf, y)
        reread = buf.tile([16, 16], pl.FP32)
        acc = pl.tile.add(pl.tile.add(val, t1), pl.tile.add(t2, pl.tile.add(t3, reread)))
        return pl.tile.store(acc, [0, 0], out)
"""
    mixed_prog = pl.parse_program(ordinary_src)
    mixed_fn = _must_func(mixed_prog, "kernel")
    mixed_outer = _find_var_memref(mixed_fn, "outer")
    assert _find_var_memref(mixed_fn, "reread").base_.same_as(mixed_outer.base_)
    assert _find_var_memref(mixed_fn, "s_tile").base_.same_as(mixed_outer.base_)
    assert not _find_var_memref(mixed_fn, "p_tile").base_.same_as(mixed_outer.base_)


@pytest.mark.parametrize("index", ["i", "(i + 1) % 2"])
def test_runtime_slot_shadows_closure_in_views_and_method_arguments(index):
    """A runtime name stays dynamic in the kernel and cannot specialize a callee."""
    src = f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, i: pl.Scalar[pl.INDEX]):
        ring = pl.MemRef(pl.Mem.Vec, slots=2)
        view = ring[{index}].tile([16, 16], pl.FP32)
"""
    expected = pl.parse_program(src)
    shadowed = "i = 0\n" + src
    after = pl.parse_program(shadowed)
    ir.assert_structural_equal(after, expected)
    slot = _find_var_memref(_must_func(after, "kernel"), "view").slot_index_
    assert slot is not None and not isinstance(slot, ir.ConstInt)

    method = """
    @pl.function(type=pl.FunctionType.Inline)
    def consume(self, src: pl.MemRef):
        view = src.tile([16, 16], pl.FP32)
"""
    with pytest.raises(ParserTypeError, match="constant integer slot index"):
        pl.parse_program(shadowed + f"        self.consume(ring[{index}])\n" + method)

    # A forwarded declaration must also respect the runtime index at its definition.
    with pytest.raises(ParserTypeError, match="offset must be a non-negative integer constant"):
        pl.parse_program(
            shadowed.replace("slots=2", f"slots=2, offset={index}")
            + "        self.consume(ring[0])\n"
            + method
        )


@pytest.mark.parametrize(
    "body",
    [
        """if i > 0:
            SLOT = pl.const(1, pl.INDEX)
            result = pl.yield_(SLOT)
        else:
            result = pl.yield_(i)""",
        """for SLOT, (acc,) in pl.range(2, init_values=(i,)):
            result = pl.yield_(acc + SLOT)""",
        """for j, (acc,) in pl.range(2, init_values=(i,)):
            SLOT = acc + j
            result = pl.yield_(SLOT)""",
    ],
)
def test_method_slot_uses_the_enclosing_binding_after_explicit_yield(body):
    """Only the yield target escapes an explicit SSA scope, including its loop header."""
    source = f"""
import pypto.language as pl
SLOT = 0

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, i: pl.Scalar[pl.INDEX]):
        ring = pl.MemRef(pl.Mem.Vec, slots=2)
        {body}
        direct = ring[SLOT].tile([16, 16], pl.FP32)
        self.consume(ring[SLOT])

    @pl.function(type=pl.FunctionType.Inline)
    def consume(self, src: pl.MemRef):
        view = src.tile([16, 16], pl.FP32)
"""
    expected = pl.parse_program(source.replace("ring[SLOT]", "ring[0]"))
    after = pl.parse_program(source)
    ir.assert_structural_equal(after, expected)


def test_method_slot_sees_statement_level_inline_bindings():
    """An expanded runtime scalar cannot turn back into a Python constant at a method call."""
    source = """
import pypto.language as pl
SLOT = 0

@pl.inline
def select(i: pl.Scalar[pl.INDEX]) -> pl.Scalar[pl.INDEX]:
    SLOT = i + 0
    return SLOT

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.Inline)
    def consume(self, src: pl.MemRef):
        view = src.tile([16, 16], pl.FP32)

    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, i: pl.Scalar[pl.INDEX]):
        ring = pl.MemRef(pl.Mem.Vec, slots=2)
        tmp = select(i)
        direct = ring[SLOT].tile([16, 16], pl.FP32)
        self.consume(ring[SLOT])
"""
    with pytest.raises(ParserTypeError, match="constant integer slot index"):
        pl.parse_program(source)
    # A distinct macro local leaves the captured slot unchanged at both sites.
    renamed = source.replace("SLOT = i", "local = i").replace("return SLOT", "return local")
    expected = pl.parse_program(renamed.replace("ring[SLOT]", "ring[0]"))
    ir.assert_structural_equal(pl.parse_program(renamed), expected)


def test_forwarded_declaration_uses_its_defining_scope():
    """An iterator at the first call cannot change a previously declared offset."""
    src = """
import pypto.language as pl
i = 32

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self):
        buf = pl.MemRef(pl.Mem.Vec, offset=i)
        for i in pl.range(2):
            self.consume(buf)

    @pl.function(type=pl.FunctionType.Inline)
    def consume(self, src: pl.MemRef):
        view = src.tile([8, 16], pl.FP32)
"""
    expected = pl.parse_program(src.replace("offset=i", "offset=32"))
    after = pl.parse_program(src)
    ir.assert_structural_equal(after, expected)
    view = _find_var_memref(_must_func(after, "consume"), "view")
    assert isinstance(view.byte_offset_, ir.ConstInt) and view.byte_offset_.value == 32


@pytest.mark.parametrize("index", ["i", "(i + pl.const(1, pl.INDEX)) % 2"])
def test_loop_slot_uses_the_iterator_even_with_a_same_named_dimension(index):
    """Typed and untyped slot expressions refer to the loop's i, not a free shape symbol."""
    src = f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, x: pl.Tensor[[16, 16], pl.FP32]):
        ring = pl.MemRef(pl.Mem.Vec, slots=2)
        for i in pl.range(2):
            v: pl.Tile[[16, 16], pl.FP32, ring[{index}]] = pl.tile.load(x, [0, 0], [16, 16])
"""
    expected = pl.parse_program(src)
    after = pl.parse_program(src.replace("@pl.program", 'i = pl.dynamic("i")\n@pl.program'))
    ir.assert_structural_equal(after, expected)


def test_inline_local_preserves_captured_memref():
    """Changing an inline temporary's spelling cannot change the caller's captured allocation."""
    src = """
import pypto.language as pl

buf = pl.MemRef(pl.Mem.Vec)

@pl.inline
def helper(x: pl.Tensor[[16, 16], pl.FP32]) -> pl.Tile[[16, 16], pl.FP32]:
    LOCAL = pl.tile.load(x, [0, 0], [16, 16])
    return pl.tile.add(LOCAL, LOCAL)

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, x: pl.Tensor[[16, 16], pl.FP32]):
        a: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
        b = helper(x)
        reread = buf.tile([16, 16], pl.FP32)
"""
    expected = pl.parse_program(src.replace("LOCAL", "tmp"))
    after = pl.parse_program(src.replace("LOCAL", "buf"))
    ir.assert_structural_equal(after, expected)
    fn = _must_func(after, "kernel")
    assert _find_var_memref(fn, "a").base_.same_as(_find_var_memref(fn, "reread").base_)


def test_memref_and_tile_explicit_and_const_none_options():
    """Explicit None and compile-time None constants must normalize identically to omitted options."""
    base_src = """
import pypto.language as pl

@pl.program
class Expected:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self):
        buf = pl.MemRef(pl.Mem.Vec)
        _t = buf.tile([16, 16], pl.FP32)
"""
    expected = pl.parse_program(base_src)

    variant_template = """
import pypto.language as pl
CAPACITY = None
SPACE = None
VIEW = None
VALID_SHAPE = None

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self):
        buf = pl.MemRef(pl.Mem.Vec, slot_bytes=SIZE)
        _t = buf.tile([16, 16], pl.FP32 EXTRA)
"""
    for cap, extra in [
        ("None", ""),
        ("CAPACITY", ""),
        ("None", ", view=None"),
        ("None", ", valid_shape=None"),
        ("None", ", memory=None"),
        ("CAPACITY", ", view=VIEW, valid_shape=VALID_SHAPE, memory=SPACE"),
    ]:
        parsed = pl.parse_program(variant_template.replace("SIZE", cap).replace(" EXTRA", extra))
        ir.assert_structural_equal(parsed, expected)
        mr = _find_var_memref(_must_func(parsed, "kernel"), "_t")
        assert mr.slot_bytes_ == 0
        assert mr.declared_space_ == pl.Mem.Vec

    # Passing view=None alongside a real valid_shape must not trigger the mutual-exclusion error.
    only_vs = pl.parse_program("""
import pypto.language as pl

@pl.program
class OnlyValidShape:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self):
        buf = pl.MemRef(pl.Mem.Vec)
        _t = buf.tile([16, 16], pl.FP32, view=None, valid_shape=[8, 8])
""")
    only_vs_ref = pl.parse_program("""
import pypto.language as pl

@pl.program
class OnlyValidShapeRef:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self):
        buf = pl.MemRef(pl.Mem.Vec)
        _t = buf.tile([16, 16], pl.FP32, valid_shape=[8, 8])
""")
    ir.assert_structural_equal(only_vs, only_vs_ref)

    # Compile-time None for pl.MemRef(..., memory=SPACE) also normalizes to unspecified space.
    untyped_space = pl.parse_program("""
import pypto.language as pl
SPACE = None

@pl.program
class UntypedSpace:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self):
        buf = pl.MemRef(memory=SPACE)
        _t = buf.tile([16, 16], pl.FP32, memory=pl.Mem.Vec)
""")
    assert _find_var_memref(_must_func(untyped_space, "kernel"), "_t").declared_space_ == pl.Mem.Vec

    # Negative checks remain enforced.
    for bad_src, pattern in [
        (
            "NEG = -1\n@pl.program\nclass Bad:\n    @pl.function(type=pl.FunctionType.AIV)\n"
            "    def k(self):\n        buf = pl.MemRef(pl.Mem.Vec, slot_bytes=NEG)\n",
            "non-negative integer or None",
        ),
        (
            "FLAG = True\n@pl.program\nclass Bad:\n    @pl.function(type=pl.FunctionType.AIV)\n"
            "    def k(self):\n        buf = pl.MemRef(pl.Mem.Vec, slot_bytes=FLAG)\n",
            "non-negative integer or None",
        ),
        (
            "@pl.program\nclass Bad:\n    @pl.function(type=pl.FunctionType.AIV)\n"
            "    def k(self):\n        buf = pl.MemRef(pl.Mem.Vec, slot_bytes=UNKNOWN_CAP)\n",
            "non-negative integer or None",
        ),
        (
            "@pl.program\nclass Bad:\n    @pl.function(type=pl.FunctionType.AIV)\n"
            "    def k(self):\n        buf = pl.MemRef()\n"
            "        _t = buf.tile([16, 16], pl.FP32, memory=None)\n",
            "requires a memory space",
        ),
    ]:
        with pytest.raises(ParserTypeError, match=pattern):
            pl.parse_program("import pypto.language as pl\n" + bad_src)


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_constant_slot_selection_passed_to_group_kernels_and_inline_methods(planner):
    """Constant slot selections like ring[0] can be passed as pl.MemRef arguments."""
    program = pl.parse_program("""
import pypto.language as pl

SLOT_ONE = 1

@pl.program
class SelectedSlots:
    @pl.function(type=pl.FunctionType.Inline)
    def touch(self, slot_buf: pl.MemRef):
        _s = slot_buf.tile([16, 16], pl.FP32)

    @pl.function(type=pl.FunctionType.AIC)
    def write(self, dst: pl.MemRef):
        _w = dst.tile([16, 16], pl.FP32)

    @pl.function(type=pl.FunctionType.AIV)
    def read(self, src: pl.MemRef, full: pl.MemRef):
        _r = src.tile([16, 16], pl.FP32)
        self.touch(full[0])
        self.touch(full[0])
        self.touch(full[SLOT_ONE])

    @pl.function(type=pl.FunctionType.Group)
    def group(self):
        ring = pl.MemRef(pl.Mem.Vec, slots=2)
        self.write(ring[0])
        self.read(ring[0], ring)
""")
    write_fn = _must_func(program, "write")
    read_fn = _must_func(program, "read")
    assert len(write_fn.params) == 0
    assert len(read_fn.params) == 0
    w_mr = _find_var_memref(write_fn, "_w")
    r_mr = _find_var_memref(read_fn, "_r")
    assert w_mr.base_.same_as(r_mr.base_)
    assert w_mr.slot_count_ == r_mr.slot_count_ == 2
    assert w_mr.slot_index_ is not None and _const_int(w_mr.slot_index_) == 0
    assert r_mr.slot_index_ is not None and _const_int(r_mr.slot_index_) == 0

    # Identical slot selection reuses one helper specialization; distinct slot gets a second one.
    touch_fns = sorted(fn.name for fn in program.functions.values() if fn.name.startswith("touch"))
    assert len(touch_fns) == 2
    t0_mr = _find_var_memref(_must_func(program, touch_fns[0]), "_s")
    t1_mr = _find_var_memref(_must_func(program, touch_fns[1]), "_s")
    assert t0_mr.base_.same_as(w_mr.base_)
    assert t1_mr.base_.same_as(w_mr.base_)
    assert t0_mr.slot_index_ is not None and t1_mr.slot_index_ is not None
    assert {_const_int(t0_mr.slot_index_), _const_int(t1_mr.slot_index_)} == {0, 1}

    # Lowering preserves base sharing and maps slots 0 and 1 to distinct byte offsets.
    after = _run_default_a5(program, planner)
    write_after = _find_var_memref(_must_func(after, "write"), "_w")
    read_fn_after = _must_func(after, "read")
    read_after = _find_var_memref(read_fn_after, "_r")
    assert write_after.base_.same_as(read_after.base_)
    assert _const_int(write_after.byte_offset_) == _const_int(read_after.byte_offset_)
    touch_offsets = {
        _const_int(stmt.var.type.memref.byte_offset_)
        for stmt in _body_stmts(read_fn_after.body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.var.type, ir.TileType)
        and stmt.var.type.memref is not None
        and stmt.var.name_hint.startswith("_s")
    }
    assert len(touch_offsets) == 2

    # Invalid slot-selection arguments are rejected cleanly.
    for bad_src, pattern in [
        (
            """
import pypto.language as pl
@pl.program
class BadOOB:
    @pl.function(type=pl.FunctionType.AIC)
    def write(self, dst: pl.MemRef):
        _w = dst.tile([16, 16], pl.FP32)
    @pl.function(type=pl.FunctionType.Group)
    def group(self):
        ring = pl.MemRef(pl.Mem.Vec, slots=2)
        self.write(ring[2])
""",
            "out of range",
        ),
        (
            """
import pypto.language as pl
@pl.program
class BadSingle:
    @pl.function(type=pl.FunctionType.AIC)
    def write(self, dst: pl.MemRef):
        _w = dst.tile([16, 16], pl.FP32)
    @pl.function(type=pl.FunctionType.Group)
    def group(self):
        one = pl.MemRef(pl.Mem.Vec)
        self.write(one[0])
""",
            "single slot",
        ),
        (
            """
import pypto.language as pl
@pl.program
class BadDynSlot:
    @pl.function(type=pl.FunctionType.AIC)
    def write(self, dst: pl.MemRef):
        _w = dst.tile([16, 16], pl.FP32)
    @pl.function(type=pl.FunctionType.Group)
    def group(self, i: pl.Scalar[pl.INDEX]):
        ring = pl.MemRef(pl.Mem.Vec, slots=2)
        self.write(ring[i])
""",
            "constant integer slot index",
        ),
        (
            """
import pypto.language as pl
@pl.program
class BadDoubleSubscript:
    @pl.function(type=pl.FunctionType.AIC)
    def write(self, dst: pl.MemRef):
        _w = dst[1].tile([16, 16], pl.FP32)
    @pl.function(type=pl.FunctionType.Group)
    def group(self):
        ring = pl.MemRef(pl.Mem.Vec, slots=2)
        self.write(ring[0])
""",
            "already selects a slot",
        ),
    ]:
        with pytest.raises(ParserTypeError, match=pattern):
            pl.parse_program(bad_src)


def test_legacy_memref_address_constructor_with_keywords():
    """Legacy MemRef(MemorySpace, addr=..., size=..., id=...) must bypass declaration normalization."""
    addr = ir.ConstInt(64, pl.INT64, ir.Span.unknown())
    native = ir.MemRef(ir.MemorySpace.Vec, addr=addr, size=1024, id=3)
    positional = pl.MemRef(pl.Mem.Vec, addr, 1024, 3)
    kw_all = pl.MemRef(pl.Mem.Vec, addr=addr, size=1024, id=3)
    kw_mixed = pl.MemRef(pl.Mem.Vec, addr, size=1024, id=3)

    for candidate in (positional, kw_all, kw_mixed):
        assert not candidate.is_pinned_
        assert candidate.base_.name_hint == native.base_.name_hint == "mem_vec_3"
        assert _const_int(candidate.byte_offset_) == _const_int(native.byte_offset_) == 64
        assert candidate.size_ == native.size_ == 1024


def test_memref_binding_respects_if_with_and_for_scoping():
    """Method arguments must see the same bindings as direct uses in the caller."""
    # `if` and `with` reassignments must shadow outer globals instead of folding to them.
    for src, pattern in [
        (
            """
import pypto.language as pl
SLOT = 0

@pl.program
class IfShadowsSlot:
    @pl.function(type=pl.FunctionType.Inline)
    def helper(
        self, dst: pl.MemRef, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]
    ):
        t: pl.Tile[[16, 16], pl.FP32, dst] = pl.tile.load(x, [0, 0], [16, 16])
        return pl.tile.store(t, [0, 0], out)

    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self,
        cond: pl.Scalar[pl.BOOL],
        x: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        ring = pl.MemRef(pl.Mem.Vec, slots=2)
        if cond:
            SLOT = pl.const(1, pl.INDEX)
        return self.helper(ring[SLOT], x, out)
""",
            "constant integer slot index",
        ),
        (
            """
import pypto.language as pl
OFFSET = 0

@pl.program
class IfShadowsOffset:
    @pl.function(type=pl.FunctionType.Inline)
    def helper(
        self, dst: pl.MemRef, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]
    ):
        t: pl.Tile[[16, 16], pl.FP32, dst] = pl.tile.load(x, [0, 0], [16, 16])
        return pl.tile.store(t, [0, 0], out)

    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self,
        cond: pl.Scalar[pl.BOOL],
        x: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        if cond:
            OFFSET = pl.const(64, pl.INDEX)
        buf = pl.MemRef(pl.Mem.Vec, offset=OFFSET)
        return self.helper(buf, x, out)
""",
            "non-negative integer constant",
        ),
        (
            """
import pypto.language as pl
SLOT = 0

@pl.program
class WithShadowsSlot:
    @pl.function(type=pl.FunctionType.Inline)
    def helper(
        self, dst: pl.MemRef, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]
    ):
        t: pl.Tile[[16, 16], pl.FP32, dst] = pl.tile.load(x, [0, 0], [16, 16])
        return pl.tile.store(t, [0, 0], out)

    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        ring = pl.MemRef(pl.Mem.Vec, slots=2)
        with pl.at(level=pl.Level.CORE_GROUP):
            SLOT = pl.const(1, pl.INDEX)
        return self.helper(ring[SLOT], x, out)
""",
            "constant integer slot index",
        ),
        (
            """
import pypto.language as pl

@pl.program
class ConditionalMemRefDoesNotEscape:
    @pl.function(type=pl.FunctionType.Inline)
    def helper(
        self, dst: pl.MemRef, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]
    ):
        t: pl.Tile[[16, 16], pl.FP32, dst] = pl.tile.load(x, [0, 0], [16, 16])
        return pl.tile.store(t, [0, 0], out)

    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self,
        cond: pl.Scalar[pl.BOOL],
        x: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        if cond:
            buf = pl.MemRef(pl.Mem.Vec)
        return self.helper(buf, x, out)
""",
            "not a declared pl.MemRef handle",
        ),
    ]:
        with pytest.raises(ParserTypeError, match=pattern):
            pl.parse_program(src)

    # A MemRef declared inside a `with` block stays visible after the block (matching ASTParser).
    with_decl = pl.parse_program("""
import pypto.language as pl

@pl.program
class WithDeclVisible:
    @pl.function(type=pl.FunctionType.Inline)
    def helper(
        self, dst: pl.MemRef, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]
    ):
        t: pl.Tile[[16, 16], pl.FP32, dst] = pl.tile.load(x, [0, 0], [16, 16])
        return pl.tile.store(t, [0, 0], out)

    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        with pl.at(level=pl.Level.CORE_GROUP):
            buf = pl.MemRef(pl.Mem.Vec)
        return self.helper(buf, x, out)
""")
    helper_fn = _must_func(with_decl, "helper")
    assert _find_var_memref(helper_fn, "t").is_pinned_


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
