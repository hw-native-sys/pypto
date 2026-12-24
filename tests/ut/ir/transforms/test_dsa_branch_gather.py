# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Vec conditional results and gather placement under PYPTO and DSA-RP."""

from textwrap import indent

import pypto.language as pl
import pytest
from pypto import ir, passes
from pypto.ir.pass_manager import OptimizationStrategy, PassManager

from .storage_test_utils import without_call_memrefs

_ADD = ir.get_op("tile.add").name
_LOAD = ir.get_op("tile.load").name
_MGATHER = ir.get_op("tile.mgather").name
_MOVE = ir.get_op("tile.move").name
_STORE = ir.get_op("tile.store").name


def _main_loop(program: ir.Program) -> ir.ForStmt:
    function = next(iter(program.functions.values()))
    return next(stmt for stmt in ir.flatten_to_stmts(function.body) if isinstance(stmt, ir.ForStmt))


def _gather_branch(program: ir.Program) -> tuple[ir.IfStmt, list[str], ir.MemRef]:
    loop = _main_loop(program)
    branch = next(stmt for stmt in loop.body.stmts.stmts if isinstance(stmt, ir.IfStmt))
    assert branch.else_body is not None
    operations = [
        (stmt.var, stmt.value.op.name)
        for stmt in branch.else_body.stmts.stmts
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
    ]
    gather = next(var for var, name in operations if name == _MGATHER)
    return branch, [name for _, name in operations], _memref(gather)


def _memref(var: ir.Expr) -> ir.MemRef:
    assert isinstance(var.type, ir.TileType) and var.type.memref is not None
    return var.type.memref


def _assert_independent_target(program: ir.Program, *, allocated: bool, reuse_gather: bool) -> ir.MemRef:
    branch, else_ops, gather = _gather_branch(program)
    assert else_ops.count(_MOVE) == (0 if reuse_gather else 1)
    assert branch.else_body is not None
    joined = _memref(branch.return_vars[0])
    for arm in (branch.then_body, branch.else_body):
        assert len(arm.yield_values) == 1
        assert ir.MemRef.same_allocation(_memref(arm.yield_values[0]), joined)
    assert ir.MemRef.same_allocation(gather, joined) == reuse_gather

    # The then arm copies the original tile into the join. The store of that
    # original tile after the join must still read the same independent window.
    then_move = branch.then_body.stmts.stmts[-1]
    assert isinstance(then_move, ir.AssignStmt) and isinstance(then_move.value, ir.Call)
    assert then_move.value.op.name == _MOVE
    old = _memref(then_move.value.args[0])
    stores = [
        stmt.value
        for stmt in _main_loop(program).body.stmts.stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _STORE
    ]
    assert len(stores) == 2
    assert ir.MemRef.same_allocation(_memref(stores[0].args[0]), joined)
    assert ir.MemRef.same_allocation(_memref(stores[1].args[0]), old)
    assert not ir.MemRef.same_allocation(old, joined)
    if allocated:
        old_start = old.byte_offset_
        joined_start = joined.byte_offset_
        assert isinstance(old_start, ir.ConstInt) and isinstance(joined_start, ir.ConstInt)
        assert (
            old_start.value + old.size_ <= joined_start.value
            or joined_start.value + joined.size_ <= old_start.value
        )
    return old


def test_gather_writes_into_branch_result(pass_verification_instruments, ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            table: pl.Tensor[[128, 1024], pl.BF16],
            indices: pl.Tensor[[1, 64], pl.INT32],
            flag: pl.Scalar[pl.INDEX],
            out: pl.Out[pl.Tensor[[64, 1024], pl.BF16]],
        ) -> pl.Tensor[[64, 1024], pl.BF16]:
            for i in pl.range(2):
                if flag > i:
                    loaded = pl.load(table, [0, 0], [64, 1024], target_memory=pl.Mem.Vec)
                    if flag > i + 1:
                        selected = pl.yield_(loaded)
                    else:
                        selected = pl.yield_(loaded)
                    result = pl.yield_(selected)
                else:
                    index_tile = pl.load(indices, [0, 0], [1, 64], target_memory=pl.Mem.Vec)
                    gathered = pl.tile.mgather(table, index_tile, coalesce="row", gather_oob="zero")
                    result = pl.yield_(gathered)
                _out = pl.store(result, [0, 0], out)
            return out

    with passes.PassContext(
        pass_verification_instruments, memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False
    ):
        initialized = passes.init_mem_ref()(Before)
        _, _, original = _gather_branch(initialized)
        materialized = passes.materialize_semantic_aliases()(initialized)
        # A move would require two 128 KiB Vec allocations at once. The gather
        # instead writes the nested then arm's window for the post-if store.
        allocated = passes.allocate_memory_addr()(materialized)
        branch, ops, gather = _gather_branch(materialized)
        assert _MOVE not in ops
        assert not ir.MemRef.same_allocation(original, gather)
        assert ir.MemRef.same_allocation(gather, _memref(branch.return_vars[0]))
        branch, _, gather = _gather_branch(allocated)
        assert ir.structural_equal(gather.byte_offset_, _memref(branch.return_vars[0]).byte_offset_)


@pytest.mark.parametrize(
    "case",
    [
        "pinned_source",
        "pinned_target",
        "source_used",
        "independent_target",
        "independent_target_pinned",
        "independent_target_manual_sync",
        "independent_target_and_source_used",
        "independent_target_and_index_target",
        "index_target",
    ],
)
def test_gather_keeps_branch_move(case, pass_verification_instruments, ascend_backend):
    # Using elem coalescing makes the output and index types identical. In
    # index_target the output must still be disjoint from the read index tile.
    lines = [
        "@pl.program",
        "class Before:",
        "    @pl.function(type=pl.FunctionType.InCore)",
        "    def main(self, table: pl.Tensor[[8, 8], pl.INT32],",
        "             flag: pl.Scalar[pl.INDEX], out: pl.Out[pl.Tensor[[3, 8], pl.INT32]])"
        " -> pl.Tensor[[3, 8], pl.INT32]:",
        "        for i in pl.range(2):",
    ]
    independent_target = case.startswith("independent_target")
    target_is_index = case.endswith("index_target")
    target_lhs = (
        'target: pl.Tile[[1, 8], pl.INT32, pl.MemRef("target_scratch"), pl.Mem.Vec]'
        if case in ("pinned_target", "independent_target_pinned")
        else "target"
    )
    if independent_target or target_is_index:
        lines.append(f"            {target_lhs} = pl.load(table, [0, 0], [1, 8], target_memory=pl.Mem.Vec)")
    if case == "independent_target_manual_sync":
        lines.append("            pl.system.barrier(pipe=pl.PipeType.V)")
    lines.append("            if flag > i:")
    if not independent_target and not target_is_index:
        lines.append(
            f"                {target_lhs} = pl.load(table, [1, 0], [1, 8], target_memory=pl.Mem.Vec)"
        )
    lines += ["                result = pl.yield_(target)", "            else:"]
    if not target_is_index:
        lines.append("                index_tile = pl.load(table, [2, 0], [1, 8], target_memory=pl.Mem.Vec)")
    index = "target" if target_is_index else "index_tile"
    lhs = 'gathered: pl.Tile[[1, 8], pl.INT32, pl.MemRef("scratch"), pl.Mem.Vec]'
    lines.append(
        f"                {lhs if case == 'pinned_source' else 'gathered'}"
        f' = pl.tile.mgather(table, {index}, coalesce="elem")'
    )
    if case.endswith("source_used"):
        lines.append("                _observed = pl.store(gathered, [1, 0], out)")
    lines += [
        "                result = pl.yield_(gathered)",
        "            _out = pl.store(result, [0, 0], out)",
    ]
    if independent_target:
        lines.append("            _old = pl.store(target, [2, 0], out)")
    lines.append("        return out")
    before = pl.parse_program("\n".join(lines))

    with passes.PassContext(
        pass_verification_instruments, memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False
    ):
        materialized = passes.materialize_semantic_aliases()(passes.init_mem_ref()(before))
        if independent_target:
            reuse_gather = not case.endswith(("source_used", "manual_sync"))
            incoming = _assert_independent_target(materialized, allocated=False, reuse_gather=reuse_gather)
            if case == "independent_target_pinned":
                assert incoming.base_.name_hint == "target_scratch"
            allocated = passes.allocate_memory_addr()(materialized)
            _assert_independent_target(allocated, allocated=True, reuse_gather=reuse_gather)
            return
    branch, ops, gather = _gather_branch(materialized)
    # The fallback keeps the existing DSA-RP reconciliation. This test checks
    # only the gather fold's eligibility.
    assert ops.count(_MOVE) == 1
    assert not ir.MemRef.same_allocation(gather, _memref(branch.return_vars[0]))
    if case == "pinned_target":
        assert _memref(branch.return_vars[0]).base_.name_hint == "target_scratch"


@pytest.mark.parametrize("trips", [0, 2])
@pytest.mark.parametrize("rename", [False, True], ids=["direct", "renamed"])
@pytest.mark.parametrize("through_if", [False, True], ids=["immediate", "downstream_if"])
def test_forward_gather_result_through_loop(
    trips, rename, through_if, pass_verification_instruments, ascend_backend
):
    join_stmt = (
        "            if flag == i:\n"
        "                selected = pl.yield_(result)\n"
        "            else:\n"
        "                selected = pl.yield_(result)\n"
        if through_if
        else ""
    )
    value = "selected" if through_if else "result"
    seed = "alias" if rename else value
    rename_stmt = f"            alias = {value}\n" if rename else ""
    before = pl.parse_program(f"""@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, table: pl.Tensor[[8, 8], pl.INT32], flag: pl.Scalar[pl.INDEX],
             out: pl.Out[pl.Tensor[[3, 8], pl.INT32]]) -> pl.Tensor[[3, 8], pl.INT32]:
        for i in pl.range(2):
            target = pl.load(table, [0, 0], [1, 8], target_memory=pl.Mem.Vec)
            if flag > i:
                result = pl.yield_(target)
            else:
                index_tile = pl.load(table, [2, 0], [1, 8], target_memory=pl.Mem.Vec)
                gathered = pl.tile.mgather(table, index_tile, coalesce="elem")
                result = pl.yield_(gathered)
{join_stmt}{rename_stmt}            for j, (carry,) in pl.range({trips}, init_values=({seed},)):
                forwarded = pl.yield_(carry)
            _out = pl.store(forwarded, [0, 0], out)
            _old = pl.store(target, [2, 0], out)
        return out
""")
    with passes.PassContext(
        pass_verification_instruments, memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False
    ):
        initialized = passes.init_mem_ref()(before)
        if rename:
            statements = _main_loop(initialized).body.stmts.stmts
            assert any(isinstance(s, ir.AssignStmt) and isinstance(s.value, ir.Var) for s in statements)
        materialized = passes.materialize_semantic_aliases()(initialized)
        allocated = passes.allocate_memory_addr()(materialized)

    for program, placed in ((materialized, False), (allocated, True)):
        _assert_independent_target(program, allocated=placed, reuse_gather=True)
        branch, _, _ = _gather_branch(program)
        joined = _memref(branch.return_vars[0])
        loop = next(s for s in _main_loop(program).body.stmts.stmts if isinstance(s, ir.ForStmt))
        carry = loop.iter_args[0]
        for value in (carry.initValue, carry, loop.body.yield_values[0], loop.return_vars[0]):
            assert ir.MemRef.same_allocation(_memref(value), joined)
            assert ir.structural_equal(_memref(value).byte_offset_, joined.byte_offset_)


@pytest.mark.parametrize("source", ["direct", "nested_if", "nested_write", "forwarding_loop"])
@pytest.mark.parametrize("compute", [False, True], ids=["store", "update_loop"])
def test_gather_preserves_incoming_storage(source, compute, ascend_backend):
    """All writes on either path must preserve the independently stored input."""
    selection = {
        "direct": "result = pl.yield_(target)",
        "nested_if": """if flag > i + 1:
    selected = pl.yield_(target)
else:
    selected = pl.yield_(target)
result = pl.yield_(selected)""",
        "nested_write": """if flag > i + 1:
    selected = pl.yield_(target)
else:
    other = pl.load(table, [1,0], [1,8], target_memory=pl.Mem.Vec)
    selected = pl.yield_(other)
result = pl.yield_(selected)""",
        "forwarding_loop": """for k, (value,) in pl.range(2, init_values=(target,)):
    selected = pl.yield_(value)
result = pl.yield_(selected)""",
    }[source]
    update = """for j, (carry,) in pl.range(2, init_values=(result,)):
    next_val = pl.tile.add(carry, one)
    forwarded = pl.yield_(next_val)"""
    before = pl.parse_program(f"""@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, table: pl.Tensor[[8,8],pl.INT32], flag: pl.Scalar[pl.INDEX],
             out: pl.Out[pl.Tensor[[3,8],pl.INT32]]) -> pl.Tensor[[3,8],pl.INT32]:
        for i in pl.range(2):
            target = pl.load(table, [0,0], [1,8], target_memory=pl.Mem.Vec)
            {"one = pl.tile.full([1,8], dtype=pl.INT32, value=1)" if compute else ""}
            if flag > i:
{indent(selection, " " * 16)}
            else:
                index_tile = pl.load(table, [2,0], [1,8], target_memory=pl.Mem.Vec)
                gathered = pl.tile.mgather(table, index_tile, coalesce="elem")
                result = pl.yield_(gathered)
{indent(update, " " * 12) if compute else ""}
            _out = pl.store({"forwarded" if compute else "result"}, [0,0], out)
            _old = pl.store(target, [2,0], out)
        return out
""")
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        program = PassManager(OptimizationStrategy.Default).run_passes(before)

    statements = _main_loop(program).body.stmts.stmts
    stores = [
        stmt.value
        for stmt in statements
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _STORE
    ]
    assert len(stores) == 2
    old = _memref(stores[1].args[0])
    original = next(
        stmt.var
        for stmt in statements
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call) and stmt.value.op.name == _LOAD
    )
    # The allocator is free to choose offsets. Compare the preserved SSA
    # reference directly and check the physical intervals independently.
    ir.assert_structural_equal(stores[1].args[0], original)
    branch, _, _ = _gather_branch(program)
    assert branch.else_body is not None
    writes = [
        branch.return_vars[0],
        branch.then_body.yield_values[0],
        branch.else_body.yield_values[0],
        stores[0].args[0],
    ]
    if source == "nested_write":
        # At flag=2, i=1 the inner else executes. A copy back to target
        # would silently corrupt the later store, even with a fresh outer join.
        inner = next(stmt for stmt in branch.then_body.stmts.stmts if isinstance(stmt, ir.IfStmt))
        assert inner.else_body is not None
        writes.extend([inner.return_vars[0], inner.else_body.yield_values[0]])
        writes.extend(
            stmt.var
            for arm in (inner.then_body, inner.else_body)
            for stmt in arm.stmts.stmts
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == _MOVE
        )
    if compute:
        loop = next(stmt for stmt in statements if isinstance(stmt, ir.ForStmt))
        producer = next(
            stmt.var
            for stmt in loop.body.stmts.stmts
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == _ADD
        )
        # Checking only the yield would miss an add that overwrites the input
        # before a compensating move into the correct loop result.
        writes.extend([producer, loop.iter_args[0], loop.body.yield_values[0], loop.return_vars[0]])
    for value in writes:
        output = _memref(value)
        assert not ir.MemRef.same_allocation(old, output)
        assert isinstance(old.byte_offset_, ir.ConstInt) and isinstance(output.byte_offset_, ir.ConstInt)
        assert (
            old.byte_offset_.value + old.size_ <= output.byte_offset_.value
            or output.byte_offset_.value + output.size_ <= old.byte_offset_.value
        )


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_vec_join_keeps_live_input_before_packing(planner, pass_verification_instruments, ascend_backend):
    """Both arms write a separate result before either planner assigns addresses."""
    # Loop-local producers stay on the fixed-buffer path instead of dynamic slot selection.

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            x: pl.Tensor[[2, 8], pl.INT32],
            p: pl.Scalar[pl.BOOL],
            out: pl.Out[pl.Tensor[[2, 8], pl.INT32]],
        ) -> pl.Tensor[[2, 8], pl.INT32]:
            for i in pl.range(2):
                a = pl.load(x, [0, 0], [1, 8], target_memory=pl.Mem.Vec)
                if p:
                    result = pl.yield_(a)
                else:
                    b = pl.load(x, [1, 0], [1, 8], target_memory=pl.Mem.Vec)
                    result = pl.yield_(b)
                selected = pl.store(result, [0, 0], out)
                _saved = pl.store(a, [1, 0], selected)
            return out

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            x: pl.Tensor[[2, 8], pl.INT32, pl.MemRef("mem_ddr_0", 0, 64)],
            p: pl.Scalar[pl.BOOL],
            out: pl.Out[pl.Tensor[[2, 8], pl.INT32, pl.MemRef("mem_ddr_1", 0, 64)]],
        ) -> pl.Tensor[[2, 8], pl.INT32]:
            joined: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 32)
            original: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 32)
            other: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 32)
            for i in pl.range(2):
                a: pl.Tile[[1, 8], pl.INT32, pl.MemRef(original, 0, 32), pl.Mem.Vec] = pl.tile.load(
                    x, [0, 0], [1, 8], [1, 8], target_memory=pl.Mem.Vec
                )
                if p:
                    left: pl.Tile[[1, 8], pl.INT32, pl.MemRef(joined, 0, 32), pl.Mem.Vec] = pl.tile.move(
                        a, target_memory=pl.Mem.Vec
                    )
                    result = pl.yield_(left)
                else:
                    b: pl.Tile[[1, 8], pl.INT32, pl.MemRef(other, 0, 32), pl.Mem.Vec] = pl.tile.load(
                        x, [1, 0], [1, 8], [1, 8], target_memory=pl.Mem.Vec
                    )
                    right: pl.Tile[[1, 8], pl.INT32, pl.MemRef(joined, 0, 32), pl.Mem.Vec] = pl.tile.move(
                        b, target_memory=pl.Mem.Vec
                    )
                    result = pl.yield_(right)
                selected: pl.Tensor[[2, 8], pl.INT32, pl.MemRef("mem_ddr_1", 0, 64)] = pl.tile.store(
                    result, [0, 0], out
                )
                _saved: pl.Tensor[[2, 8], pl.INT32, pl.MemRef("mem_ddr_1", 0, 64)] = pl.tile.store(
                    a, [1, 0], selected
                )
            return out

    with passes.PassContext(pass_verification_instruments, memory_planner=planner, enable_buffer_ir=False):
        After = passes.materialize_semantic_aliases()(passes.init_mem_ref()(Before))
    ir.assert_structural_equal(without_call_memrefs(After), without_call_memrefs(Expected))


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("observer", ["direct", "sibling", "view"])
@pytest.mark.parametrize("slot", [0, 1])
def test_vec_join_preserves_declared_slot(ascend_backend, planner, observer, slot):
    # The first store observes the selected tile. The second must still see
    # row zero, either directly or through a sibling forwarded on both arms.
    # A view defined inside the then arm still names the pre-branch slot.
    sibling = observer == "sibling"
    view = observer == "view"
    results = "kept,r" if sibling else "r"
    left = {"direct": "a", "sibling": "a,a", "view": "alias"}[observer]
    before = pl.parse_program(f"""@pl.program
class Observed:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, x: pl.Tensor[[2,8],pl.INT32], p: pl.Scalar[pl.BOOL],
             out: pl.Out[pl.Tensor[[2,8],pl.INT32]]) -> pl.Tensor[[2,8],pl.INT32]:
        a: pl.Tile[[1,8],pl.INT32,pl.MemRef("slots",slots=2)[{slot}],pl.Mem.Vec] = pl.load(
            x,[0,0],[1,8],target_memory=pl.Mem.Vec)
        if p:
            {"alias = pl.tile.slice(a,[1,8],[0,0])" if view else ""}
            {results} = pl.yield_({left})
        else:
            b = pl.load(x,[1,0],[1,8],target_memory=pl.Mem.Vec)
            {results} = pl.yield_({"a,b" if sibling else "b"})
        selected = pl.store(r,[0,0],out)
        return pl.store({"kept" if sibling else "a"},[1,0],selected)
""")
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
        program = PassManager(OptimizationStrategy.Default).run_passes(before)
    body = ir.flatten_to_stmts(next(iter(program.functions.values())).body)
    branch = next(stmt for stmt in body if isinstance(stmt, ir.IfStmt))
    selected, original = [
        _memref(stmt.value.args[0])
        for stmt in body
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _STORE
    ]
    assert original.slot_count_ == 2
    assert isinstance(original.slot_index_, ir.ConstInt) and original.slot_index_.value == slot
    assert selected.slot_count_ == 1 and selected.slot_index_ is None
    assert isinstance(selected.byte_offset_, ir.ConstInt) and isinstance(original.byte_offset_, ir.ConstInt)
    assert abs(selected.byte_offset_.value - original.byte_offset_.value) >= 32
    assert branch.else_body is not None
    for arm in (branch.then_body, branch.else_body):
        assert ir.MemRef.same_allocation(_memref(arm.yield_values[-1]), selected)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("sliced", [False, True])
def test_gather_preserves_observed_vec_windows(nested, sliced, ascend_backend):
    seed = (
        "original = pl.load(table, [0,0], [2,8], target_memory=pl.Mem.Vec)\n"
        "target = pl.tile.slice(original, [1,8], [1,0])"
        if sliced
        else "target = pl.load(table, [0,0], [1,8], target_memory=pl.Mem.Vec)"
    )
    gather = """index_tile = pl.load(table, [2,0], [1,8], target_memory=pl.Mem.Vec)
gathered = pl.tile.mgather(table, index_tile, coalesce="elem")"""
    if nested:
        # The outer arms initially share the same MemRef. Repairing the
        # inner join makes them diverge, so a pre-order check would miss it.
        arm = f"""if flag == i:
    selected = pl.yield_(target)
else:
{indent(gather, "    ")}
    selected = pl.yield_(gathered)
result = pl.yield_(selected)"""
    else:
        arm = gather + "\nresult = pl.yield_(gathered)"
    before = pl.parse_program(f"""@pl.program
class Observed:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, table: pl.Tensor[[8,8],pl.INT32], flag: pl.Scalar[pl.INDEX],
             out: pl.Out[pl.Tensor[[3,8],pl.INT32]]) -> pl.Tensor[[3,8],pl.INT32]:
        for i in pl.range(2):
{indent(seed, " " * 12)}
            if flag > i:
                result = pl.yield_(target)
            else:
{indent(arm, " " * 16)}
            _out = pl.store(result, [0,0], out)
            _old = pl.store(target, [2,0], out)
        return out
""")
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        program = PassManager(OptimizationStrategy.Default).run_passes(before)
    body = _main_loop(program).body.stmts.stmts
    branch = next(stmt for stmt in body if isinstance(stmt, ir.IfStmt))
    stores = [
        stmt.value
        for stmt in body
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _STORE
    ]
    assert len(stores) == 2 and branch.else_body is not None
    old = _memref(stores[1].args[0])
    writes = [branch.return_vars[0], branch.else_body.yield_values[0], stores[0].args[0]]
    if nested:
        inner = next(stmt for stmt in branch.else_body.stmts.stmts if isinstance(stmt, ir.IfStmt))
        assert inner.else_body is not None
        writes.extend([inner.return_vars[0], inner.else_body.yield_values[0]])
    for value in writes:
        output = _memref(value)
        assert not ir.MemRef.same_allocation(old, output)
        assert isinstance(old.byte_offset_, ir.ConstInt) and isinstance(output.byte_offset_, ir.ConstInt)
        assert (
            old.byte_offset_.value + old.size_ <= output.byte_offset_.value
            or output.byte_offset_.value + output.size_ <= old.byte_offset_.value
        )


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize(
    ("then_values", "else_values", "live", "forward"),
    [
        ("a", "c", "a", False),
        ("a", "c", "a", True),
        ("a,b", "c,d", "a", False),
        ("a,b", "c,d", "a", True),
        ("b,a", "c,d", "a", False),
        ("a,b", "b,a", "ab", False),
        ("a,b", "g,g", "ab", False),
        ("a,a", "c,d", "a", False),
        ("a,b,a", "c,b,d", "ab", False),
        # A forwarded result needs its value even without a later read of a.
        ("a,a", "a,c", "r", False),
        ("a,a", "a,c", "a", False),
        ("a,a", "c,a", "", False),
        ("a,a", "c,d", "", False),
        ("a,a", "c,c", "", False),
        ("a,a", "a,g", "", False),
        ("a,b,a", "c,a,d", "", False),
        ("a,a,a", "c,d,a", "", False),
        ("a,a,a", "c,d,d", "a", False),
        ("a,a,a", "c,d,c", "a", True),
        ("a,a,a", "g,c,g", "", False),
        ("a,a,a,a", "c,d,c,d", "a", True),
        ("a,b,a,b", "c,c,c,d", "ab", False),
        ("a,a", "c,a", "", True),
    ],
)
def test_preserve_live_vec_join_results(planner, then_values, else_values, live, forward, ascend_backend):
    # "live" lists extra reads of inputs or results after the join. Even when two
    # results forward the same input on one path, the other path can select different rows.
    names = "rstu"[: len(then_values.split(","))]
    load_b = "b = pl.load(x,[1,0],[1,8],target_memory=pl.Mem.Vec)"
    # Forward r through two joins and a view. An unrelated load must not
    # reuse either the repaired r or the inherited sibling destination b.
    through = """if p:
    w = pl.yield_(r)
else:
    w = pl.yield_(r)
for j, (carry,) in pl.range(2, init_values=(w,)):
    z = pl.yield_(carry)
v = pl.tile.slice(z, [1,8], [0,0])
e = pl.load(x,[4,0],[1,8],target_memory=pl.Mem.Vec)
oe = pl.store(e,[4,0],out)"""
    gather = 'g = pl.tile.mgather(x, c, coalesce="elem")'
    incoming_b = (forward and "b" in then_values) or "b" in live
    reads = names.replace("r", "v") if forward else names
    stores = "\n".join(f"o{i} = pl.store({value}, [{i},0], out)" for i, value in enumerate(reads + live))
    before = pl.parse_program(f"""@pl.program
class Observed:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, x: pl.Tensor[[5,8],pl.INT32], p: pl.Scalar[pl.BOOL],
             out: pl.Out[pl.Tensor[[6,8],pl.INT32]]) -> pl.Tensor[[6,8],pl.INT32]:
        for i in pl.range(2):
            a = pl.load(x,[0,0],[1,8],target_memory=pl.Mem.Vec)
            {load_b if incoming_b else ""}
            if p:
                {load_b if not incoming_b and "b" in then_values else ""}
                {",".join(names)} = pl.yield_({then_values})
            else:
                c = pl.load(x,[2,0],[1,8],target_memory=pl.Mem.Vec)
                d = pl.load(x,[3,0],[1,8],target_memory=pl.Mem.Vec)
                {gather if "g" in else_values else ""}
                {",".join(names)} = pl.yield_({else_values})
{indent(through if forward else "", " " * 12)}
{indent(stores, " " * 12)}
        return out
""")
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
        program = PassManager(OptimizationStrategy.Default).run_passes(before)

    # Replay the allocated one-row tiles by physical address. Checking only
    # distinct SSA handles would miss a destructive move onto a live input.
    def address(tile):
        offset = _memref(tile).byte_offset_
        assert isinstance(offset, ir.ConstInt)
        return offset.value

    for predicate, selected in ((True, then_values), (False, else_values)):
        memory = {}
        outputs = []

        def execute(statements):
            for stmt in statements:
                if isinstance(stmt, ir.IfStmt):
                    arm = stmt.then_body if predicate else stmt.else_body
                    assert arm is not None
                    execute(arm.stmts.stmts)
                elif isinstance(stmt, ir.ForStmt):
                    # Only the identity carry appears in the nested loop.
                    execute(stmt.body.stmts.stmts)
                elif isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call):
                    call = stmt.value
                    if call.op.name == _LOAD:
                        coords = call.args[1]
                        assert isinstance(coords, ir.MakeTuple)
                        row = coords.elements[0]
                        assert isinstance(row, ir.ConstInt)
                        memory[address(stmt.var)] = row.value
                    elif call.op.name == _MGATHER:
                        # Give the gather a unique symbolic payload. Two
                        # sibling uses cannot both borrow its destination.
                        memory[address(stmt.var)] = 6
                    elif call.op.name == _MOVE:
                        memory[address(stmt.var)] = memory[address(call.args[0])]
                    elif call.op.name == _STORE:
                        outputs.append(memory[address(call.args[0])])

        execute(_main_loop(program).body.stmts.stmts)
        values = selected.split(",")
        bindings = dict(zip(names, values, strict=True))
        expected = values + [bindings.get(v, v) for v in live]
        assert outputs == ([4] if forward else []) + ["abcdefg".index(v) for v in expected]

    branch = next(stmt for stmt in _main_loop(program).body.stmts.stmts if isinstance(stmt, ir.IfStmt))
    mappings = list(zip(then_values.split(","), else_values.split(","), strict=True))
    # Equal results share even when displaced from the inherited window.
    assert len({address(var) for var in branch.return_vars}) == len(set(mappings))


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("order", ["rst", "str", "srt"])
@pytest.mark.parametrize("rows", [16, 40])
@pytest.mark.parametrize("carry", ["none", "identity", "initial", "mixed", "view", "update"])
def test_repeated_vec_mapping_fits_in_any_order(ascend_backend, planner, order, rows, carry):
    # Five 40 KiB allocations exceed the A2/A3 Vec limit. Four fit.
    names = ",".join(order)
    values = ",".join("b" if name == "r" else "c" for name in order)
    # Read r first. No later read of a or r forces either carry to be isolated.
    loop = """for j, (one,two) in pl.range(2, init_values=(s,t)):
    doubled = pl.tile.add(one, one)
    cleared = pl.tile.sub(two, two)
    u,v = pl.yield_(doubled,cleared)"""
    forwarded = {"identity": "one,two", "initial": "s,t", "mixed": "one,t", "view": "alias,t"}
    if carry in forwarded:
        loop = f"""for j, (one,two) in pl.range(2, init_values=(s,t)):
    u,v = pl.yield_({forwarded[carry]})"""
        if carry == "view":
            loop = f"alias = pl.tile.slice(s,[{rows},256],[0,0])\n" + loop
    has_loop = carry != "none"
    before = pl.parse_program(f"""@pl.program
class Repeated:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, x: pl.Tensor[[{3 * rows},256],pl.INT32], p: pl.Scalar[pl.BOOL],
             out: pl.Out[pl.Tensor[[{3 * rows},256],pl.INT32]]) -> pl.Tensor[[{3 * rows},256],pl.INT32]:
        for i in pl.range(2):
            a = pl.load(x,[0,0],[{rows},256],target_memory=pl.Mem.Vec)
            if p:
                {names} = pl.yield_(a,a,a)
            else:
                b = pl.load(x,[{rows},0],[{rows},256],target_memory=pl.Mem.Vec)
                c = pl.load(x,[{2 * rows},0],[{rows},256],target_memory=pl.Mem.Vec)
                {names} = pl.yield_({values})
            v0 = pl.store(r,[0,0],out)
{indent(loop if has_loop else "", " " * 12)}
            v1 = pl.store({"u" if has_loop else "s"},[{rows},0],v0)
            v2 = pl.store({"v" if has_loop else "t"},[{2 * rows},0],v1)
        return out
""")
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
        program = PassManager(OptimizationStrategy.Default).run_passes(before)
    branch = next(stmt for stmt in _main_loop(program).body.stmts.stmts if isinstance(stmt, ir.IfStmt))
    outputs = dict(zip(order, branch.return_vars, strict=True))
    assert ir.MemRef.same_allocation(_memref(outputs["s"]), _memref(outputs["t"]))
    if has_loop:
        nested = next(stmt for stmt in _main_loop(program).body.stmts.stmts if isinstance(stmt, ir.ForStmt))
        first, second = (_memref(arg) for arg in nested.iter_args)
        assert isinstance(first.byte_offset_, ir.ConstInt) and isinstance(second.byte_offset_, ir.ConstInt)
        if carry in forwarded:
            assert first.byte_offset_.value == second.byte_offset_.value
            assert not nested.body.stmts.stmts
            return
        assert abs(first.byte_offset_.value - second.byte_offset_.value) >= rows * 256 * 4
        return
    assert branch.else_body is not None
    assignments = [
        stmt
        for arm in (branch.then_body, branch.else_body)
        for stmt in arm.stmts.stmts
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call)
    ]
    # Conditional-overwrite coalescing reuses a's buffer directly for one mapping,
    # leaving 2 moves for the remaining displaced mapping across both arms.
    assert sum(isinstance(stmt.value, ir.Call) and stmt.value.op.name == _MOVE for stmt in assignments) == 2
    for stmt in assignments:
        ref = _memref(stmt.var)
        assert isinstance(ref.byte_offset_, ir.ConstInt)
        assert ref.byte_offset_.value + ref.size_ <= 4 * rows * 256 * 4


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("observer", ["sibling", "suffix", "backedge"])
def test_nested_vec_join_protects_only_reachable_reads(ascend_backend, planner, observer):
    load = "a = pl.load(x, [0, 0], [1, 8], target_memory=pl.Mem.Vec)"
    before = pl.parse_program(f"""@pl.program
class Nested:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, x: pl.Tensor[[2, 8], pl.INT32], p: pl.Scalar[pl.BOOL], flag: pl.Scalar[pl.INDEX],
             out: pl.Out[pl.Tensor[[2, 8], pl.INT32]]) -> pl.Tensor[[2, 8], pl.INT32]:
        {load if observer == "backedge" else ""}
        for i in pl.range(2):
            {load if observer != "backedge" else ""}
            if flag > i:
                if p:
                    r = pl.yield_(a)
                else:
                    b = pl.load(x, [1, 0], [1, 8], target_memory=pl.Mem.Vec)
                    r = pl.yield_(b)
                _selected = pl.store(r, [0, 0], out)
            else:
                _sibling = pl.store(a, [0, 0], out)
            {"_after = pl.store(a, [1, 0], out)" if observer == "suffix" else ""}
        return out
""")
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
        program = PassManager(OptimizationStrategy.Default).run_passes(before)
    outer = next(stmt for stmt in _main_loop(program).body.stmts.stmts if isinstance(stmt, ir.IfStmt))
    inner = next(stmt for stmt in outer.then_body.stmts.stmts if isinstance(stmt, ir.IfStmt))
    assert outer.else_body is not None
    read = next(
        stmt.value
        for stmt in outer.else_body.stmts.stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _STORE
    )
    original, joined = _memref(read.args[0]), _memref(inner.return_vars[0])
    assert isinstance(original.byte_offset_, ir.ConstInt) and isinstance(joined.byte_offset_, ir.ConstInt)
    # Only a read past the outer join or in a later iteration can see the overwrite.
    if observer == "sibling":
        assert ir.MemRef.same_allocation(original, joined)
        assert not inner.then_body.stmts.stmts
    else:
        assert abs(original.byte_offset_.value - joined.byte_offset_.value) >= 32


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("source", ["", "alias = v", "alias = pl.tile.slice(v, [1, 8], [0, 0])"])
def test_vec_join_preserves_isolated_carry(ascend_backend, planner, source):
    before = pl.parse_program(f"""@pl.program
class Isolated:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, x: pl.Tensor[[2, 8], pl.INT32], p: pl.Scalar[pl.BOOL],
             out: pl.Out[pl.Tensor[[4, 8], pl.INT32]]) -> pl.Tensor[[4, 8], pl.INT32]:
        a = pl.load(x, [0, 0], [1, 8], target_memory=pl.Mem.Vec)
        for i, (v,) in pl.range(2, init_values=(a,)):
            {source}
            if p:
                r = pl.yield_({"alias" if source else "v"})
            else:
                b = pl.load(x, [1, 0], [1, 8], target_memory=pl.Mem.Vec)
                r = pl.yield_(b)
            o0 = pl.store(r, [0, 0], out)
            o1 = pl.store(v, [1, 0], o0)
            doubled = pl.tile.add(v, v)
            z = pl.yield_(doubled)
        o2 = pl.store(z, [2, 0], out)
        return pl.store(a, [3, 0], o2)
""")
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
        program = PassManager(OptimizationStrategy.Default).run_passes(before)
    # The final read of a forces a private carry. On the else path r must
    # leave that carry intact for both the second store and the backedge.
    loop = _main_loop(program)
    branch = next(stmt for stmt in loop.body.stmts.stmts if isinstance(stmt, ir.IfStmt))
    stores = [
        stmt.value
        for stmt in loop.body.stmts.stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _STORE
    ]
    assert len(stores) == 2
    joined, carry = (_memref(store.args[0]) for store in stores)
    assert ir.MemRef.same_allocation(joined, _memref(branch.return_vars[0]))
    assert ir.MemRef.same_allocation(carry, _memref(loop.iter_args[0]))
    assert isinstance(joined.byte_offset_, ir.ConstInt) and isinstance(carry.byte_offset_, ir.ConstInt)
    assert abs(joined.byte_offset_.value - carry.byte_offset_.value) >= 32
    final_stores = [
        stmt.value
        for stmt in ir.flatten_to_stmts(next(iter(program.functions.values())).body)
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == _STORE
    ]
    assert len(final_stores) == 2
    seed = _memref(final_stores[-1].args[0])
    assert isinstance(seed.byte_offset_, ir.ConstInt)
    assert abs(seed.byte_offset_.value - carry.byte_offset_.value) >= 32


if __name__ == "__main__":
    pytest.main([__file__])
