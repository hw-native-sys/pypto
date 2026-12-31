# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Binding an A5 Mat view must preserve the identity of its reservation."""

import pypto.language as pl
import pytest
from pypto import ir, passes
from pypto.ir.op import system_ops, tile_ops
from pypto.language.diagnostics import ParserError


@pytest.mark.parametrize("ns", ["pl", "pl.system"])
@pytest.mark.parametrize(
    ("kind", "call"),
    [
        ("AIC", 'reserve_buffer(name="weights", size=8192)'),
        ("AIV", 'import_peer_buffer(name="weights", peer_func="cube")'),
    ],
)
@pytest.mark.parametrize("annotation", ["", ": pl.Scalar[pl.INT32]", ": pl.Ptr", ": Ptr"])
def test_reservation_dispatch(ns, kind, call, annotation):
    program = pl.parse_program(f"""
@pl.program
class Probe:
    @pl.function(type=pl.FunctionType.{kind})
    def kernel(self):
        buf{annotation} = {ns}.{call}
""")
    function = program.get_function("kernel")
    assert function
    stmt = function.body
    assert isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
    ptr = annotation.endswith("Ptr")
    for ty in (stmt.value.type, stmt.var.type):
        if ptr:
            assert isinstance(ty, ir.PtrType)
        else:
            assert isinstance(ty, ir.ScalarType) and ty.dtype == pl.INT32
    assert ("as_ptr" in stmt.value.kwargs) == ptr
    for concise in (False, True):
        text = ir.python_print(program, concise=concise)
        assert "as_ptr" not in text
        ir.assert_structural_equal(program, pl.parse_program(text))
    ir.assert_structural_equal(program, ir.deserialize(ir.serialize(program)))


def _group(
    *,
    owner: str = 'pl.system.reserve_buffer(name="weights", size=327680)',
    peer: str = 'pl.system.import_peer_buffer(name="weights", peer_func="cube")',
    extra: str = "",
    shape: str = "[128, 1280]",
) -> ir.Program:
    return pl.parse_program(f"""
@pl.program
class Shared:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self):
        base: pl.Ptr = {owner}
        {extra}
        a = pl.tile.from_buffer(base, [128, 2560], pl.FP8E4M3FN)
        alias = base
        b = pl.tile.from_buffer(alias, [128, 320], pl.FP8E4M3FN)

    @pl.function(type=pl.FunctionType.AIV)
    def vector(self):
        address: pl.Ptr = {peer}
        c = pl.tile.from_buffer(address, {shape}, pl.BF16)

    @pl.function(type=pl.FunctionType.Group)
    def pair(self):
        self.cube()
        self.vector()
""")


def _assert_only_reserved_allocs(program: ir.Program, expected_count: int) -> None:
    text = str(program)
    assert "system.reserve_buffer" not in text
    assert "system.import_peer_buffer" not in text
    alloc_lines = [line for line in text.splitlines() if "tile.alloc(" in line]
    assert len(alloc_lines) == expected_count, text
    assert all("pinned=True" in line and "shared_id=" in line for line in alloc_lines), alloc_lines


def test_reserved_mat_views_share_storage_and_roundtrip():
    program = _group()
    expanded = passes.expand_mixed_kernel()(program)
    properties = passes.IRPropertySet()
    properties.insert(passes.IRProperty.MixedKernelExpanded)
    passes.verify_properties(properties, expanded, "test")
    ir.assert_structural_equal(expanded, pl.parse_program(str(expanded)))
    lowered = passes.init_mem_ref()(expanded)
    _assert_only_reserved_allocs(lowered, expected_count=2)
    # Re-reading a window's materialized MemRef must not turn it into another consumer.
    for program in (lowered, pl.parse_program(lowered.as_python())):
        ir.assert_structural_equal(passes.init_mem_ref()(program), lowered)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"owner": 'pl.system.reserve_buffer(name="weights", size=327679)'}, "capacity"),
        ({"owner": 'pl.system.reserve_buffer(name="weights", size=327680, base=1)'}, "align"),
        ({"peer": 'pl.system.import_peer_buffer(name="weights", peer_func="other")'}, "Group"),
        ({"peer": 'pl.system.import_peer_buffer(name="other", peer_func="cube")'}, "reservation"),
        ({"peer": "pl.const(123, pl.INT32)"}, "import_peer_buffer"),
        ({"owner": "pl.const(0, pl.INT32)"}, "reserve_buffer"),
        ({"extra": 'dup = pl.system.reserve_buffer(name="weights", size=512)'}, "duplicate"),
        ({"extra": "base = base + pl.const(512, pl.INT32)"}, "Ptr"),
        ({"shape": "[128, 1296]"}, "capacity"),
        ({"shape": "[64, 2560]"}, "physical rows"),
        (
            {"extra": "pl.system.aic_initialize_pipe(v2c_consumer_buf=base, dir_mask=2, slot_size=512)"},
            "FIFO",
        ),
    ],
)
def test_invalid_reserved_mat_without_optional_verification(kwargs, match):
    with passes.PassContext([], verification_level=passes.VerificationLevel.NONE):
        with pytest.raises((ValueError, ParserError), match=match):
            passes.expand_mixed_kernel()(_group(**kwargs))


def test_reserved_mat_api():
    addr = ir.Var("weights", ir.PtrType(), ir.Span.unknown())
    call = tile_ops.from_buffer(addr, [64, 64], pl.FP16)
    assert call.op.name == ir.get_op("tile.bind_reserved_mat").name
    assert call.args[0].same_as(addr)
    assert isinstance(call.type, ir.TileType)
    assert call.type.memory_space == pl.Mem.Mat
    assert call.type.dtype == pl.FP16
    with pytest.raises(TypeError, match="pl.Ptr"):
        tile_ops.from_buffer(system_ops.reserve_buffer(name="fifo", size=8192), [64, 64], pl.FP16)


@pytest.mark.parametrize("shape", [[0, 64], [64, -16], [63, 64], [64, 63], [16], [16, 16, 16]])
def test_invalid_reserved_mat_shape(shape):
    addr = ir.Var("weights", ir.PtrType(), ir.Span.unknown())
    with pytest.raises(ValueError, match="rank-2|positive|NZ"):
        tile_ops.from_buffer(addr, shape, pl.FP16)


def test_reserved_mat_dynamic_shape():
    cols = ir.Var("cols", ir.ScalarType(pl.INDEX), ir.Span.unknown())
    addr = ir.Var("weights", ir.PtrType(), ir.Span.unknown())
    with pytest.raises(ValueError, match="static"):
        tile_ops.from_buffer(addr, [64, cols], pl.FP16)


@pytest.mark.parametrize("size", [8191, 8192])
def test_inline_view_capacity(size):
    @pl.program
    class Shared:
        @pl.function(type=pl.FunctionType.Inline)
        def as_mat(self, handle: pl.Ptr) -> pl.Tile[[64, 64], pl.FP16, pl.Mem.Mat]:
            return pl.tile.from_buffer(handle, [64, 64], pl.FP16)

        @pl.function(type=pl.FunctionType.AIC)
        def cube(self):
            base: pl.Ptr = pl.system.reserve_buffer(name="shared", size=size)
            _view = self.as_mat(base)

    inlined = passes.inline_functions()(Shared)
    if size < 8192:
        with pytest.raises(ValueError, match="capacity"):
            passes.expand_mixed_kernel()(inlined)
    else:
        expanded = passes.expand_mixed_kernel()(inlined)
        _assert_only_reserved_allocs(passes.init_mem_ref()(expanded), expected_count=1)


def test_miswired_handles_with_matching_counts():
    @pl.program
    class Shared:
        @pl.function(type=pl.FunctionType.AIC)
        def cube(self):
            small: pl.Ptr = pl.system.reserve_buffer(name="first", size=4096, base=0)
            large: pl.Ptr = pl.system.reserve_buffer(name="second", size=8192, base=4096)
            _prefix = pl.tile.from_buffer(large, [64, 32], pl.FP16)
            _whole = pl.tile.from_buffer(small, [64, 64], pl.FP16)

    with pytest.raises(ValueError, match="capacity of reservation 'first'"):
        passes.expand_mixed_kernel()(Shared)


def test_shared_offset_expression():
    span = ir.Span.unknown()
    addr = ir.Var("weights", ir.PtrType(), span)
    offset: ir.Expr = ir.ConstInt(0, pl.INDEX, span)
    # Each node has two edges to the same child. Folding by path would visit
    # over a billion nodes for these 31 distinct expressions.
    for _ in range(30):
        offset = ir.Add(offset, offset, pl.INDEX, span)
    call = tile_ops.from_buffer(addr, [64, 32], pl.FP16, byte_offset=offset)
    assert isinstance(call.args[2], ir.ConstInt) and call.args[2].value == 0


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("base", [524288 - 8192, 524288])
def test_reserved_only_mat_capacity(planner, base):
    @pl.program
    class Shared:
        @pl.function(type=pl.FunctionType.AIC)
        def cube(self):
            addr: pl.Ptr = pl.reserve_buffer(name="weights", size=8192, base=base)
            _tile = pl.tile.from_buffer(addr, [64, 64], pl.FP16)

    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
        lowered = passes.init_mem_ref()(passes.expand_mixed_kernel()(Shared))
        if base == 524288:
            with pytest.raises(ValueError, match="Mat buffer usage .* exceeds platform limit"):
                passes.allocate_memory_addr()(lowered)
        else:
            assert passes.allocate_memory_addr()(lowered)


@pytest.mark.parametrize("column", [0, 32])
def test_reserved_mat_slice_join(column):
    @pl.program
    class Shared:
        @pl.function(type=pl.FunctionType.AIC)
        def cube(self, flag: pl.Scalar[pl.BOOL]):
            base: pl.Ptr = pl.reserve_buffer(name="weights", size=8192)
            mat = pl.tile.from_buffer(base, [64, 64], pl.FP16)
            a = pl.tile.slice(mat, [64, 32], [0, 0])
            b = pl.tile.slice(mat, [64, 32], [0, column])
            if flag:
                _selected = pl.yield_(a)
            else:
                _selected = pl.yield_(b)

    expanded = passes.expand_mixed_kernel()(Shared)
    if column:
        with pytest.raises(ValueError, match="same window"):
            passes.init_mem_ref()(expanded)
    else:
        _assert_only_reserved_allocs(passes.init_mem_ref()(expanded), expected_count=1)


def test_reserved_mat_branch_inside_loop():
    @pl.program
    class Shared:
        @pl.function(type=pl.FunctionType.AIC)
        def cube(self, flag: pl.Scalar[pl.BOOL]):
            base: pl.Ptr = pl.system.reserve_buffer(name="shared", size=8192)
            alias = base
            a = pl.tile.from_buffer(base, [64, 64], pl.FP16)
            b = pl.tile.from_buffer(alias, [64, 64], pl.FP16)
            for _, (carried,) in pl.range(2, init_values=(a,)):
                if flag:
                    selected = pl.yield_(carried)
                else:
                    selected = pl.yield_(b)
                _result = pl.yield_(selected)

    lowered = passes.init_mem_ref()(passes.expand_mixed_kernel()(Shared))
    _assert_only_reserved_allocs(lowered, expected_count=1)
    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.HasMemRefs)
    passes.verify_properties(props, lowered, "test")


@pytest.mark.parametrize("peer", ["cube2", "cube1"])
def test_group_scoped_name(peer):
    program = pl.parse_program(f"""
@pl.program
class Shared:
    @pl.function(type=pl.FunctionType.AIC)
    def cube1(self):
        base: pl.Ptr = pl.system.reserve_buffer(name="shared", size=8192)
        a = pl.tile.from_buffer(base, [64, 64], pl.FP16)
        b = pl.tile.from_buffer(base, [64, 128], pl.FP8E4M3FN)
        c = pl.tile.from_buffer(base, [64, 32], pl.FP16)

    @pl.function(type=pl.FunctionType.AIV)
    def vec1(self):
        addr: pl.Ptr = pl.system.import_peer_buffer(name="shared", peer_func="cube1")
        w = pl.tile.from_buffer(addr, [64, 64], pl.BF16)

    @pl.function(type=pl.FunctionType.Group)
    def pair1(self):
        self.cube1()
        self.vec1()

    @pl.function(type=pl.FunctionType.AIC)
    def cube2(self):
        base: pl.Ptr = pl.system.reserve_buffer(name="shared", size=512)
        w = pl.tile.from_buffer(base, [16, 16], pl.FP16)

    @pl.function(type=pl.FunctionType.AIV)
    def vec2(self):
        addr: pl.Ptr = pl.system.import_peer_buffer(name="shared", peer_func="{peer}")
        w = pl.tile.from_buffer(addr, [16, 16], pl.BF16)

    @pl.function(type=pl.FunctionType.Group)
    def pair2(self):
        self.cube2()
        self.vec2()
""")
    if peer == "cube1":
        with pytest.raises(ValueError, match="same Group"):
            passes.expand_mixed_kernel()(program)
    else:
        lowered = passes.init_mem_ref()(passes.expand_mixed_kernel()(program))
        _assert_only_reserved_allocs(lowered, expected_count=4)


def test_reserved_mat_conditional_peer_owner():
    @pl.program
    class Shared:
        @pl.function(type=pl.FunctionType.AIC)
        def cube(self, flag: pl.Scalar[pl.BOOL]):
            if flag:
                _base: pl.Ptr = pl.system.reserve_buffer(name="shared", size=8192)

        @pl.function(type=pl.FunctionType.AIV)
        def vec(self, flag: pl.Scalar[pl.BOOL]):
            addr: pl.Ptr = pl.system.import_peer_buffer(name="shared", peer_func="cube")
            _w = pl.tile.from_buffer(addr, [64, 64], pl.BF16)

        @pl.function(type=pl.FunctionType.Group)
        def pair(self, flag: pl.Scalar[pl.BOOL]):
            self.cube(flag)
            self.vec(flag)

    with pytest.raises(ValueError, match="unconditional"):
        passes.expand_mixed_kernel()(Shared)


def _windows(offset="4096 - 2048", extra=""):
    return pl.parse_program(f"""
@pl.program
class Windows:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self, flag: pl.Scalar[pl.BOOL], dynamic: pl.Scalar[pl.INDEX]):
        buf: pl.Ptr = pl.system.reserve_buffer(name="weights",size=8192)
        alias: pl.Ptr = buf
        a = pl.tile.from_buffer(buf, [64,64], pl.FP16)
        b = pl.tile.from_buffer(alias, [64,128], pl.FP8E4M3FN)
        c = pl.tile.from_buffer(buf, [64,32], pl.FP16)
        d = pl.tile.from_buffer(buf, [64,32], pl.FP16, byte_offset=4096)
        e = pl.tile.from_buffer(alias, [64,32], pl.FP16, byte_offset={offset})
        {extra}
""")


def test_reserved_mat_windows():
    lowered = passes.init_mem_ref()(passes.expand_mixed_kernel()(_windows()))
    _check_windows(lowered)
    for planner in (passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP):
        with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
            planned = passes.materialize_semantic_aliases()(lowered)
            if planner == passes.MemoryPlanner.PYPTO:
                planned = passes.memory_reuse()(planned)
            _check_windows(passes.allocate_memory_addr()(planned))


def _check_windows(lowered: ir.Program):
    func = lowered.get_function("cube")
    assert func and isinstance(func.body, ir.SeqStmts)
    root, alias, *views = func.body.stmts
    assert isinstance(root, ir.AssignStmt) and isinstance(alias, ir.AssignStmt)
    assert isinstance(root.var.type, ir.PtrType) and isinstance(alias.var.type, ir.PtrType)
    refs = []
    for stmt in views:
        assert isinstance(stmt, ir.AssignStmt) and isinstance(stmt.var.type, ir.TileType)
        assert stmt.var.type.memref is not None
        refs.append(stmt.var.type.memref)
    a, b, c, d, e = refs
    assert a.base_.same_as(root.var)
    assert a.same_as(b)
    cloned, _ = ir.deep_clone(func.body)
    ir.assert_structural_equal(func.body, cloned)
    assert isinstance(cloned, ir.SeqStmts)
    cloned_root, _, cloned_a, cloned_b, *_ = cloned.stmts
    assert isinstance(cloned_root, ir.AssignStmt)
    assert isinstance(cloned_a, ir.AssignStmt) and isinstance(cloned_b, ir.AssignStmt)
    assert isinstance(cloned_a.var.type, ir.TileType) and isinstance(cloned_b.var.type, ir.TileType)
    other = cloned_a.var.type.memref
    assert other and cloned_b.var.type.memref and other.same_as(cloned_b.var.type.memref)
    assert other.base_.same_as(cloned_root.var) and not other.base_.same_as(root.var)
    assert all(ir.MemRef.same_allocation(a, ref) for ref in [b, c, d, e])
    assert [
        (ref.byte_offset_.value, ref.size_) for ref in refs if isinstance(ref.byte_offset_, ir.ConstInt)
    ] == [
        (0, 8192),
        (0, 8192),
        (0, 4096),
        (4096, 4096),
        (2048, 4096),
    ]
    assert not ir.MemRef.may_alias(c, d)
    assert ir.MemRef.may_alias(c, e) and ir.MemRef.may_alias(d, e)
    ir.assert_structural_equal(lowered, ir.deserialize(ir.serialize(lowered)))
    ir.assert_structural_equal(lowered, pl.parse_program(str(lowered)))


@pytest.mark.parametrize(
    ("offset", "message"),
    [
        ("-32", "non-negative"),
        ("1", "align"),
        ("4128", "capacity"),
        ("9223372036854775808", "overflow"),
        ("(9223372036854775807 + 1) - 9223372036854775808", "overflow"),
        ("pl.const(2147483647,pl.INT32) + pl.const(1,pl.INT32) - pl.const(2147483647,pl.INT32)", "overflow"),
        ("dynamic", "static"),
        ("1.5", "integer"),
        ("True", "integer"),
    ],
)
def test_bad_offset(offset, message):
    with passes.PassContext([], verification_level=passes.VerificationLevel.NONE):
        with pytest.raises((ParserError, ValueError), match=message):
            passes.expand_mixed_kernel()(_windows(offset))


@pytest.mark.parametrize(
    "extra",
    [
        """if flag:
            result = pl.yield_(c)
        else:
            result = pl.yield_(d)""",
        """for _, (carry,) in pl.range(2, init_values=(c,)):
            result = pl.yield_(d)""",
    ],
)
def test_ambiguous_mat_window(extra):
    with pytest.raises(ValueError, match="same window"):
        passes.init_mem_ref()(passes.expand_mixed_kernel()(_windows(extra=extra)))


def test_jit_ptr_reservation():
    @pl.jit.incore(level=pl.Level.AIC)
    def cube():
        weights: pl.Ptr = pl.system.reserve_buffer(name="weights", size=8192)
        _tile = pl.tile.from_buffer(weights, [64, 32], pl.FP16, byte_offset=2048)
        _fifo = pl.system.import_peer_buffer(name="result", peer_func="vector")

    @pl.jit.incore(level=pl.Level.AIV)
    def vector():
        peer: pl.Ptr = pl.import_peer_buffer(name="weights", peer_func="cube")
        _tile = pl.tile.from_buffer(peer, [64, 32], pl.BF16, byte_offset=2048)
        _fifo: pl.Scalar[pl.INT32] = pl.reserve_buffer(name="result", size=16384)

    for jit_func in (cube, vector):
        text = str(jit_func.specialize())
        assert ": pl.Ptr = pl.system." in text
        assert ": pl.Scalar[pl.INT32] = pl.system." in text
        assert "bind_reserved_mat" in text and "2048" in text


@pytest.mark.parametrize(
    ("statement", "message"),
    [
        ("alias: pl.Ptr = fifo", "pl.Ptr"),
        ("alias: pl.Ptr = pl.cast(fifo, pl.INT64)", "pl.Ptr"),
        ('alias: pl.Scalar[pl.INT64] = pl.reserve_buffer(name="x",size=8192)', "type|dtype"),
        ('alias = pl.reserve_buffer(name="x",size=8192,as_ptr=True)', "as_ptr"),
        ('alias: pl.Ptr = pl.reserve_buffer(name="x",size=8192,as_ptr=True)', "as_ptr"),
        ('a = pl.tile.from_buffer(pl.reserve_buffer(name="x",size=8192),[64,32],pl.FP16)', "pl.Ptr"),
        ("a = pl.tile.from_buffer(fifo,[64,32],pl.FP16)", "pl.Ptr"),
        ("a = pl.tile.from_buffer(0,[64,32],pl.FP16)", "pl.Ptr"),
        ("pl.system.aic_initialize_pipe(v2c_consumer_buf=buf.base, dir_mask=2,slot_size=512)", "base"),
        ("pl.system.aic_initialize_pipe(None, buf, dir_mask=2, slot_size=512)", "FIFO"),
    ],
)
def test_ptr_dsl_rejections(statement, message):
    with pytest.raises(ParserError, match=message):
        pl.parse_program(f"""
@pl.program
class Invalid:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self):
        fifo = pl.reserve_buffer(name="fifo",size=8192)
        buf: pl.Ptr = pl.reserve_buffer(name="weights",size=8192)
        {statement}
""")


@pytest.mark.parametrize("ptr_owner", [True, False])
def test_mixed_owner_import_types(ptr_owner):
    program = pl.parse_program(f"""
@pl.program
class Mixed:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self):
        buf{": pl.Ptr" if ptr_owner else ""} = pl.reserve_buffer(name="weights",size=8192)
    @pl.function(type=pl.FunctionType.AIV)
    def vector(self):
        buf{"" if ptr_owner else ": pl.Ptr"} = pl.import_peer_buffer(name="weights",peer_func="cube")
    @pl.function(type=pl.FunctionType.Group)
    def pair(self):
        self.cube()
        self.vector()
""")
    with pytest.raises(ValueError, match="kinds must match"):
        passes.expand_mixed_kernel()(program)


def test_sibling_import_cannot_provide_the_canonical_address():
    @pl.program
    class Shared:
        @pl.function(type=pl.FunctionType.AIC)
        def cube(self, flag: pl.Scalar[pl.BOOL]):
            _base: pl.Ptr = pl.reserve_buffer(name="weights", size=8192)

        @pl.function(type=pl.FunctionType.AIV)
        def vector(self, flag: pl.Scalar[pl.BOOL]):
            if flag:
                first: pl.Ptr = pl.import_peer_buffer(name="weights", peer_func="cube")
                _a = pl.tile.from_buffer(first, [64, 32], pl.BF16)
            else:
                other: pl.Ptr = pl.import_peer_buffer(name="weights", peer_func="cube")
                _b = pl.tile.from_buffer(other, [64, 32], pl.BF16)

        @pl.function(type=pl.FunctionType.Group)
        def pair(self, flag: pl.Scalar[pl.BOOL]):
            self.cube(flag)
            self.vector(flag)

    with pytest.raises(ValueError, match="dominating first import"):
        passes.expand_mixed_kernel()(Shared)


def test_ordinary_python_keeps_fifo_result():
    result = pl.system.reserve_buffer(name="ordinary", size=8192)
    assert isinstance(result.unwrap().type, ir.ScalarType)


def test_unrelated_ptr_is_not_a_reservation():
    program = pl.parse_program("""
@pl.program
class Invalid:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self, ptr: pl.Ptr):
        a = pl.tile.from_buffer(ptr,[64,32],pl.FP16)
""")
    with pytest.raises(ValueError, match="dominating"):
        passes.expand_mixed_kernel()(program)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
