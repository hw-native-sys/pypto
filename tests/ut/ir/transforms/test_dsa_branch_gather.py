# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Direct gather placement at a DSA-RP branch join."""

from textwrap import indent

import pypto.language as pl
import pytest
from pypto import ir, passes
from pypto.ir.pass_manager import OptimizationStrategy, PassManager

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


@pytest.mark.parametrize("source", ["direct", "nested_if", "forwarding_loop"])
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


if __name__ == "__main__":
    pytest.main([__file__])
