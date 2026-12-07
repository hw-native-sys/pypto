# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Register stores establish initialized byte intervals, not Tile snapshots."""

import pytest
from pypto import DataType, backend, ir, passes
from pypto.ir.builder import IRBuilder
from pypto.ir.op import tile
from pypto.language.parser import parse_program

SPAN = ir.Span("register_memory.py", 7, 1, 7, 70)


@pytest.fixture(autouse=True)
def a5_backend():
    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend950)
    yield
    backend.reset_for_testing()


def memory_program(
    *,
    writes=(),
    active: int | None = None,
    read_lanes=64,
    read_offset=0,
    loop_stop=None,
    view=False,
    branch_writes=None,
    dynamic_mask=False,
    block_stride=None,
):
    ib = IRBuilder()
    with ib.function("memory", span=SPAN, type=ir.FunctionType.AIV) as f:
        condition = f.param("condition", ir.ScalarType(DataType.BOOL), SPAN)
        count = f.param("count", ir.ScalarType(DataType.INDEX), SPAN) if dynamic_mask else None
        storage = ib.let("storage", tile.create([128], dtype=DataType.FP32, target_memory=ir.MemorySpace.Vec))
        target = ib.let("view", tile.slice(storage, [64], [32])) if view else storage
        with ib.reg_scope(SPAN):
            value = ib.emit_reg(
                "value",
                "reg.broadcast",
                [ir.ConstFloat(1, DataType.FP32, SPAN)],
                {"lanes": 64, "dtype": DataType.FP32},
                SPAN,
            )
            mask = None
            active_count: ir.Expr | None = count
            if active_count is None and active is not None:
                active_count = ir.ConstInt(active, DataType.INDEX, SPAN)
            if active_count is not None:
                mask = ib.emit_reg(
                    "mask",
                    "reg.active_mask",
                    [active_count],
                    {"lanes": 64},
                    SPAN,
                )
            if branch_writes is not None:
                with ib.if_stmt(condition, SPAN) as branch:
                    for offset in branch_writes[0]:
                        ib.emit_reg_store("then_out", target, value, offset=offset, span=SPAN)
                    branch.else_(SPAN)
                    for offset in branch_writes[1]:
                        ib.emit_reg_store("else_out", target, value, offset=offset, span=SPAN)
            elif loop_stop is None:
                for offset in writes:
                    ib.emit_reg_store(
                        "updated",
                        target,
                        value,
                        offset=offset,
                        mask=mask,
                        span=SPAN,
                        block_stride=block_stride,
                    )
            else:
                i = ib.var("i", ir.ScalarType(DataType.INDEX), SPAN)
                with ib.for_loop(i, 0, loop_stop, 1, span=SPAN):
                    ib.emit_reg_store("updated", target, value, mask=mask, span=SPAN)
            ib.emit_reg(
                "read",
                "reg.load",
                [storage, ir.ConstInt(read_offset, DataType.INDEX, SPAN)],
                {"lanes": read_lanes},
                SPAN,
            )
    return ir.Program([f.get_result()], "RegisterMemory", SPAN)


def initialize(program):
    with passes.PassContext([]):
        return passes.init_mem_ref()(program)


@pytest.mark.parametrize("dynamic_write", [False, True])
@pytest.mark.parametrize("unrelated_static_read", [False, True])
def test_dynamic_access_passes_through_without_disabling_other_roots(dynamic_write, unrelated_static_read):
    ib = IRBuilder()
    with ib.function("dynamic_memory", span=SPAN, type=ir.FunctionType.AIV) as f:
        offset = f.param("offset", ir.ScalarType(DataType.INDEX), SPAN)
        storage = ib.let("storage", tile.create([128], dtype=DataType.FP32, target_memory=ir.MemorySpace.Vec))
        other = ib.let("other", tile.create([128], dtype=DataType.FP32, target_memory=ir.MemorySpace.Vec))
        with ib.reg_scope(SPAN):
            if dynamic_write:
                value = ib.emit_reg(
                    "value",
                    "reg.broadcast",
                    [ir.ConstFloat(1, DataType.FP32, SPAN)],
                    {"lanes": 64, "dtype": DataType.FP32},
                    SPAN,
                )
                ib.emit_reg_store("updated", storage, value, offset=offset, span=SPAN)
            # A dynamic write may initialize this static read. This root is
            # outside static analysis; an unrelated static allocation is not.
            target = other if unrelated_static_read else storage
            read_offset = (
                ir.ConstInt(0, DataType.INDEX, SPAN) if dynamic_write or unrelated_static_read else offset
            )
            ib.emit_reg("read", "reg.load", [target, read_offset], {"lanes": 64}, SPAN)
    program = ir.Program([f.get_result()], "RegisterMemory", SPAN)
    if unrelated_static_read:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)
    else:
        initialize(program)


def test_dynamic_mask_allows_read_within_possible_store_footprint():
    initialize(memory_program(writes=(0,), dynamic_mask=True, read_lanes=1))
    with pytest.raises(ValueError, match="uninitialized"):
        initialize(memory_program(writes=(0,), dynamic_mask=True, read_lanes=1, read_offset=64))


@pytest.mark.parametrize("read_view", [False, True])
def test_dynamic_remote_write_is_local_to_its_view(read_view):
    target = "view" if read_view else "storage"
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, valid: pl.Scalar[pl.INDEX]):
        storage = pl.tile.create([128], pl.FP32, pl.Mem.Vec)
        view = pl.tile.slice(storage, [64], [64], valid_shape=[valid])
        pl.tile.mark_remote_written(view)
        with pl.reg_scope():
            loaded = pl.reg.load({target}, lanes=1)
""")
    if read_view:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


def test_mask_lookup_limit_preserves_all_false_mask():
    joins = "\n".join(
        f"""            if condition:
                mask_{index} = pl.yield_(mask_{index - 1})
            else:
                mask_{index} = pl.yield_(mask_0)"""
        for index in range(1, 70)
    )
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, condition: pl.Scalar[pl.BOOL]):
        storage = pl.tile.create([64], pl.FP32, pl.Mem.Vec)
        with pl.reg_scope():
            value = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
            mask_0 = pl.reg.active_mask(0, lanes=64)
{joins}
            written = pl.reg.store(storage, value=value, mask=mask_69)
            loaded = pl.reg.load(written, lanes=64)
""")
    with pytest.raises(ValueError, match="uninitialized"):
        initialize(program)


def test_loop_header_keeps_caller_managed_producer():
    program = parse_program("""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self):
        seed = pl.tile.full([1, 64], pl.FP32, 1.0)
        for i, (carry,) in pl.range(2, init_values=(seed,)):
            flat = pl.reshape(carry, [64])
            with pl.reg_scope():
                loaded = pl.reg.load(flat, lanes=64)
            produced = pl.tile.add(seed, seed)
            result = pl.yield_(produced)
""")
    initialize(program)


@pytest.mark.parametrize("slot", [0, 1])
def test_caller_managed_producer_is_scoped_to_its_slot(slot):
    target = "produced" if slot == 0 else "empty"
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self):
        seed = pl.tile.full([1, 64], pl.FP32, 1.0)
        produced: pl.Tile[[1, 64], pl.FP32, pl.MemRef("pool", slots=2)[0], pl.Mem.Vec] = pl.tile.add(
            seed, seed
        )
        empty: pl.Tile[[1, 64], pl.FP32, pl.MemRef("pool", slots=2)[1], pl.Mem.Vec] = pl.tile.create(
            [1, 64], pl.FP32, pl.Mem.Vec
        )
        flat = pl.reshape({target}, [64])
        with pl.reg_scope():
            loaded = pl.reg.load(flat, lanes=64)
""")
    if slot == 0:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


@pytest.mark.parametrize(
    "mask_setup",
    [
        "pair = (seed, 0)\n            mask = pair[0]",
        "for i, (carry,) in pl.range(0, init_values=(seed,)):\n"
        "                full = pl.reg.active_mask(64, lanes=64)\n"
        "                mask = pl.yield_(full)",
    ],
    ids=["tuple-projection", "zero-trip-loop"],
)
def test_all_false_mask_through_tuple_or_loop(mask_setup):
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self):
        storage = pl.tile.create([64], pl.FP32, pl.Mem.Vec)
        with pl.reg_scope():
            seed = pl.reg.active_mask(0, lanes=64)
            {mask_setup}
            value = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
            written = pl.reg.store(storage, value=value, mask=mask)
            loaded = pl.reg.load(written, lanes=64)
""")
    with pytest.raises(ValueError, match="uninitialized"):
        initialize(program)


@pytest.mark.parametrize("target", ["view", "alias", "slice_view", "original"])
def test_dynamic_remote_write_on_selected_view(target):
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, flag: pl.Scalar[pl.BOOL], valid: pl.Scalar[pl.INDEX]):
        left = pl.tile.create([1, 64], pl.FP32, pl.Mem.Vec)
        right = pl.tile.create([1, 64], pl.FP32, pl.Mem.Vec)
        if flag:
            selected = pl.yield_(left)
        else:
            selected = pl.yield_(right)
        window = pl.tile.set_validshape(selected, 1, valid)
        view = pl.reshape(window, [64])
        original = pl.reshape(left, [64])
        pl.tile.mark_remote_written(view)
        alias = view
        slice_view = pl.tile.slice(view, [32], [0])
        with pl.reg_scope():
            loaded = pl.reg.load({target}, lanes=1)
""")
    if target != "original":
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


def test_loop_backedge_store_in_constant_branch():
    program = parse_program("""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self):
        seed = pl.tile.full([64], pl.FP32, 1.0)
        scratch = pl.tile.create([64], pl.FP32, pl.Mem.Vec)
        for i, (carry,) in pl.range(2, init_values=(seed,)):
            with pl.reg_scope():
                value = pl.reg.load(carry, lanes=64)
                if True:
                    written = pl.reg.store(scratch, value=value)
            result = pl.yield_(scratch)
""")
    initialize(program)


@pytest.mark.parametrize("tail_offset", [0, 64])
def test_loop_backedge_store_through_shifted_destination(tail_offset):
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self):
        seed = pl.tile.full([128], pl.FP32, 1.0)
        scratch = pl.tile.create([128], pl.FP32, pl.Mem.Vec)
        tail = pl.tile.slice(scratch, [64], [{tail_offset}])
        for i, (carry,) in pl.range(2, init_values=(seed,)):
            with pl.reg_scope():
                value = pl.reg.load(carry, 64, lanes=64)
                head_written = pl.reg.store(scratch, value=value)
                tail_written = pl.reg.store(tail, value=value)
            result = pl.yield_(scratch)
""")
    if tail_offset == 64:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


def test_loop_backedge_reuses_initialized_seed_in_nested_move():
    program = parse_program("""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self):
        seed = pl.tile.full([1, 64], pl.FP32, 1.0)
        for i, (carry,) in pl.range(2, init_values=(seed,)):
            flat = pl.reshape(carry, [64])
            with pl.reg_scope():
                loaded = pl.reg.load(flat, lanes=64)
            for j, (inner,) in pl.range(2, init_values=(carry,)):
                moved = pl.tile.move(inner, target_memory=pl.Mem.Vec)
                exit_tile = pl.yield_(moved)
            result = pl.yield_(exit_tile)
""")
    initialize(program)


@pytest.mark.parametrize(("trips", "valid"), [(1, True), (1, False), (2, True)])
def test_nested_loop_resolves_swapped_carries_together(trips, valid):
    second = "seed" if valid else "pl.tile.create([64], pl.FP32, pl.Mem.Vec)"
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self):
        seed = pl.tile.full([64], pl.FP32, 1.0)
        other = {second}
        for i, (carry,) in pl.range(2, init_values=(seed,)):
            with pl.reg_scope():
                loaded = pl.reg.load(carry, lanes=64)
            for j, (left, right) in pl.range({trips}, init_values=(carry, other)):
                first, second = pl.yield_(right, left)
            result = pl.yield_(first)
""")
    if valid:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


@pytest.mark.parametrize("initialized", [False, True])
def test_dense_move_between_slots_uses_source_coverage(initialized):
    producer = "pl.tile.full([1, 64], pl.FP32, 1.0)" if initialized else "pl.tile.create([1, 64], pl.FP32)"
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self):
        source: pl.Tile[[1, 64], pl.FP32, pl.MemRef("pool", slots=2)[0], pl.Mem.Vec] = {producer}
        moved: pl.Tile[[1, 64], pl.FP32, pl.MemRef("pool", slots=2)[1], pl.Mem.Vec] = pl.tile.move(
            source, target_memory=pl.Mem.Vec
        )
        flat = pl.reshape(moved, [64])
        with pl.reg_scope():
            result = pl.reg.load(flat, lanes=64)
""")
    if initialized:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


@pytest.mark.parametrize(
    "write",
    [
        "with pl.reg_scope():\n"
        "                value = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)\n"
        "                _ = pl.reg.store(scratch_flat, offset, value)",
        "pl.tile.mark_remote_written(scratch)",
    ],
    ids=["dynamic-reshape", "remote-write"],
)
def test_loop_backedge_keeps_view_write(write):
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, offset: pl.Scalar[pl.INDEX]):
        seed = pl.tile.full([1, 64], pl.FP32, 1.0)
        scratch = pl.tile.create([1, 64], pl.FP32, pl.Mem.Vec)
        scratch_flat = pl.reshape(scratch, [64])
        for i, (carry,) in pl.range(2, init_values=(seed,)):
            flat = pl.reshape(carry, [64])
            with pl.reg_scope():
                loaded = pl.reg.load(flat, lanes=64)
            {write}
            result = pl.yield_(scratch)
""")
    initialize(program)


@pytest.mark.parametrize("write_both", [False, True])
def test_loop_backedge_meets_writes_to_branch_yields(write_both):
    write_right = "_ = pl.reg.store(right, value=value)" if write_both else "pass"
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, flag: pl.Scalar[pl.BOOL]):
        seed = pl.tile.full([64], pl.FP32, 1.0)
        left = pl.tile.create([64], pl.FP32, pl.Mem.Vec)
        right = pl.tile.create([64], pl.FP32, pl.Mem.Vec)
        for i, (carry,) in pl.range(2, init_values=(seed,)):
            with pl.reg_scope():
                value = pl.reg.load(carry, lanes=64)
                if flag:
                    _ = pl.reg.store(left, value=value)
                    selected = pl.yield_(left)
                else:
                    {write_right}
                    selected = pl.yield_(right)
            result = pl.yield_(selected)
""")
    if write_both:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


def test_dynamic_store_does_not_hide_earlier_read():
    program = parse_program("""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, offset: pl.Scalar[pl.INDEX]):
        buf = pl.tile.create([128], pl.FP32, pl.Mem.Vec)
        with pl.reg_scope():
            loaded = pl.reg.load(buf, lanes=64)
            value = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
            updated = pl.reg.store(buf, offset, value)
""")
    with pytest.raises(ValueError, match="uninitialized"):
        initialize(program)


@pytest.mark.parametrize(
    "source, read_offset, valid",
    [
        ("full", 0, True),
        ("create", 0, False),
        ("partial", 0, False),
        ("partial", 64, True),
        ("dynamic", 0, True),
    ],
)
def test_tile_move_transfers_source_initialization(source, read_offset, valid):
    allocation = (
        "pl.tile.full([1, 128], pl.FP32, 0.0)"
        if source == "full"
        else "pl.tile.create([1, 128], pl.FP32, pl.Mem.Vec)"
    )
    offset = "offset" if source == "dynamic" else "64"
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, offset: pl.Scalar[pl.INDEX]):
        source = {allocation}
        if {source in ("partial", "dynamic")}:
            flat = pl.reshape(source, [128])
            with pl.reg_scope():
                value = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
                _ = pl.reg.store(flat, {offset}, value)
        moved = pl.tile.move(source, target_memory=pl.Mem.Vec)
        result = pl.reshape(moved, [128])
        with pl.reg_scope():
            loaded = pl.reg.load(result, {read_offset}, lanes=64)
""")
    if valid:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


@pytest.mark.parametrize("lanes", [32, 64])
def test_static_mask_through_branch_and_copy(lanes):
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, condition: pl.Scalar[pl.BOOL]):
        buf = pl.tile.create([64], pl.FP32, pl.Mem.Vec)
        with pl.reg_scope():
            value = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
            if condition:
                left = pl.reg.active_mask(32, lanes=64)
                mask = pl.yield_(left)
            else:
                right = pl.reg.active_mask(16, lanes=64)
                mask = pl.yield_(right)
            alias = mask
            written = pl.reg.store(buf, value=value, mask=alias)
            loaded = pl.reg.load(written, lanes={lanes})
""")
    if lanes == 32:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


@pytest.mark.parametrize("offset,lanes,valid", [(0, 64, False), (1, 1, False), (16, 1, True)])
def test_group_mask_preserves_holes_in_store(offset, lanes, valid):
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self):
        buf = pl.tile.create([64], pl.FP32, pl.Mem.Vec)
        with pl.reg_scope():
            value = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
            mask = pl.reg.create_group_mask(1, num_groups=4, group_size=16)
            written = pl.reg.store(buf, value=value, mask=mask)
            loaded = pl.reg.load(written, {offset}, lanes={lanes})
""")
    if valid:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


def test_joined_grouped_and_prefix_masks_preserve_holes():
    program = parse_program("""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, condition: pl.Scalar[pl.BOOL]):
        buf = pl.tile.create([64], pl.FP32, pl.Mem.Vec)
        with pl.reg_scope():
            value = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
            if condition:
                grouped = pl.reg.create_group_mask(1, num_groups=4, group_size=16)
                mask = pl.yield_(grouped)
            else:
                prefix = pl.reg.active_mask(1, lanes=64)
                mask = pl.yield_(prefix)
            written = pl.reg.store(buf, value=value, mask=mask)
            loaded = pl.reg.load(written, 1, lanes=1)
""")
    with pytest.raises(ValueError, match="uninitialized"):
        initialize(program)


@pytest.mark.parametrize("initialized", [False, True])
def test_loop_swapped_carries_meet_both_initial_values(initialized):
    right = "pl.tile.full([64], pl.FP32, 1.0)" if initialized else "pl.tile.create([64], pl.FP32, pl.Mem.Vec)"
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self):
        left = pl.tile.full([64], pl.FP32, 0.0)
        right = {right}
        for i, (a, b) in pl.range(2, init_values=(left, right)):
            with pl.reg_scope():
                loaded = pl.reg.load(a, lanes=64)
            first, second = pl.yield_(b, a)
""")
    if initialized:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


@pytest.mark.parametrize("dynamic_first", [False, True])
@pytest.mark.parametrize("write_static", [False, True])
def test_same_root_join_meets_dynamic_and_static_writes(dynamic_first, write_static):
    dynamic = """            with pl.reg_scope():
                value = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
                _ = pl.reg.store(buf, offset, value)"""
    static = (
        """            with pl.reg_scope():
                static_value = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
                _ = pl.reg.store(buf, value=static_value)"""
        if write_static
        else "            pass"
    )
    then, otherwise = (dynamic, static) if dynamic_first else (static, dynamic)
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, condition: pl.Scalar[pl.BOOL], offset: pl.Scalar[pl.INDEX]):
        buf = pl.tile.create([64], pl.FP32, pl.Mem.Vec)
        if condition:
{then}
        else:
{otherwise}
        with pl.reg_scope():
            loaded = pl.reg.load(buf, lanes=64)
""")
    if write_static:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


@pytest.mark.parametrize("initialized", [False, True])
def test_loop_carry_reads_dense_move_backedge(initialized):
    source = (
        "pl.tile.full([1, 64], pl.FP32, 1.0)"
        if initialized
        else "pl.tile.create([1, 64], pl.FP32, pl.Mem.Vec)"
    )
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self):
        seed = pl.tile.full([1, 64], pl.FP32, 0.0)
        source = {source}
        for i, (carry,) in pl.range(2, init_values=(seed,)):
            flat = pl.reshape(carry, [64])
            with pl.reg_scope():
                loaded = pl.reg.load(flat, lanes=64)
            moved = pl.tile.move(source, target_memory=pl.Mem.Vec)
            result = pl.yield_(moved)
""")
    if initialized:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


@pytest.mark.parametrize("offset", [0, 8])
def test_dense_move_range_limit_keeps_static_gaps(offset):
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self):
        source = pl.tile.create([1, 8192], pl.FP32, pl.Mem.Vec)
        flat = pl.reshape(source, [8192])
        with pl.reg_scope():
            value = pl.reg.broadcast(1.0, lanes=2048, dtype=pl.FP32)
            _ = pl.reg.store(flat, 0, value, block_stride=2)
            _ = pl.reg.store(flat, 4096, value, block_stride=2)
        moved = pl.tile.move(source, target_memory=pl.Mem.Vec)
        result = pl.reshape(moved, [8192])
        with pl.reg_scope():
            loaded = pl.reg.load(result, {offset}, lanes=1)
""")
    if offset == 0:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


@pytest.mark.parametrize("inner_stop, initialized", [("1", True), ("count", False), ("2", True)])
def test_outer_loop_carry_uses_nested_loop_exit(inner_stop, initialized):
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, count: pl.Scalar[pl.INDEX]):
        seed = pl.tile.full([64], pl.FP32, 0.0)
        empty = pl.tile.create([64], pl.FP32, target_memory=pl.Mem.Vec)
        for i, (carry,) in pl.range(2, init_values=(seed,)):
            with pl.reg_scope():
                value = pl.reg.load(carry, lanes=64)
            for j, (inner,) in pl.range({inner_stop}, init_values=(empty,)):
                fresh = pl.tile.full([64], pl.FP32, 1.0)
                replacement = pl.yield_(fresh)
            result = pl.yield_(replacement)
""")
    if initialized:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


@pytest.mark.parametrize("offset", [0, 64])
def test_loop_backedge_checks_shifted_slice_prefix(offset):
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self):
        seed = pl.tile.full([64], pl.FP32, 0.0)
        storage = pl.tile.create([128], pl.FP32, pl.Mem.Vec)
        with pl.reg_scope():
            value = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
            partial = pl.reg.store(storage, 64, value)
        for i, (carry,) in pl.range(2, init_values=(seed,)):
            with pl.reg_scope():
                loaded = pl.reg.load(carry, lanes=64)
            view = pl.tile.slice(partial, [64], [{offset}])
            result = pl.yield_(view)
""")
    if offset == 64:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


@pytest.mark.parametrize("preinitialized, active", [(True, 32), (False, 64), (False, 32)])
@pytest.mark.parametrize("yield_destination", [False, True])
def test_loop_carry_uses_writeback_destination_prefix(preinitialized, active, yield_destination):
    backedge = "scratch" if yield_destination else "updated"
    scratch = (
        "pl.tile.full([64], pl.FP32, 1.0)" if preinitialized else "pl.tile.create([64], pl.FP32, pl.Mem.Vec)"
    )
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, count: pl.Scalar[pl.INDEX]):
        initial = pl.tile.full([64], pl.FP32, 0.0)
        scratch = {scratch}
        for i, (carry,) in pl.range(count, init_values=(initial,)):
            with pl.reg_scope():
                value = pl.reg.load(carry, lanes=64)
                mask = pl.reg.active_mask({active}, lanes=64)
                updated = pl.reg.store(scratch, value=value, mask=mask)
            result = pl.yield_({backedge})
""")
    if preinitialized or active == 64:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


def test_fresh_tile_is_not_initialized_by_valid_shape():
    with pytest.raises(ValueError, match="uninitialized") as error:
        initialize(memory_program())
    assert "register_memory.py" in str(error.value)


@pytest.mark.parametrize("writes,lanes,offset", [((0,), 64, 0), ((0, 64), 128, 0), ((32,), 32, 48)])
def test_store_intervals_initialize_only_written_elements(writes, lanes, offset):
    initialize(memory_program(writes=writes, read_lanes=lanes, read_offset=offset))


def test_partial_store_does_not_initialize_remaining_elements():
    with pytest.raises(ValueError, match="uninitialized"):
        initialize(memory_program(writes=(0,), read_lanes=128))


@pytest.mark.parametrize(
    "active,read_lanes,valid", [(0, 1, False), (32, 32, True), (32, 64, False), (64, 64, True)]
)
def test_mask_false_lanes_are_not_initialized(active, read_lanes, valid):
    program = memory_program(writes=(0,), active=active, read_lanes=read_lanes)
    if valid:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


def test_overlapping_view_updates_root_interval():
    initialize(memory_program(writes=(0,), view=True, read_lanes=64, read_offset=32))
    with pytest.raises(ValueError, match="uninitialized"):
        initialize(memory_program(writes=(0,), view=True, read_lanes=64, read_offset=0))


@pytest.mark.parametrize("stop,valid", [(0, False), (1, True)])
def test_zero_trip_loop_does_not_initialize_tile(stop, valid):
    program = memory_program(writes=(0,), loop_stop=stop)
    if valid:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


@pytest.mark.parametrize(
    "branches,offset,lanes,valid",
    [
        (((0,), (0,)), 0, 64, True),
        (((0,), (32,)), 32, 32, True),
        (((0,), (32,)), 0, 64, False),
        (((0,), ()), 0, 64, False),
        (((0, 64), (0, 64)), 0, 128, True),
    ],
)
def test_exhaustive_branches_preserve_only_common_initialized_bytes(branches, offset, lanes, valid):
    # Reads after a dynamic if are safe exactly where both paths wrote bytes.
    program = memory_program(branch_writes=branches, read_offset=offset, read_lanes=lanes)
    if valid:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    "else_store,offset,valid",
    [(True, 0, True), (True, 32, False), (False, 0, False)],
)
def test_branch_result_preserves_common_written_prefix(nested, else_store, offset, valid):
    ib = IRBuilder()
    with ib.function("conditional_memory", span=SPAN, type=ir.FunctionType.AIV) as f:
        condition = f.param("condition", ir.ScalarType(DataType.BOOL), SPAN)
        inner_condition = f.param("inner_condition", ir.ScalarType(DataType.BOOL), SPAN)
        # Each incoming value has its own allocation. The fallback is only
        # partly written by the store, even though its valid shape is [128].
        fallback = ib.let(
            "fallback", tile.create([128], dtype=DataType.FP32, target_memory=ir.MemorySpace.Vec)
        )
        if else_store:
            with ib.reg_scope(SPAN):
                value = ib.emit_reg(
                    "value",
                    "reg.broadcast",
                    [ir.ConstFloat(1, DataType.FP32, SPAN)],
                    {"lanes": 64, "dtype": DataType.FP32},
                    SPAN,
                )
                ib.emit_reg_store("written", fallback, value, span=SPAN)
        with ib.if_stmt(condition, SPAN) as branch:
            branch.return_var("selected", fallback.type, SPAN)
            full = ib.let("full", tile.full([128], dtype=DataType.FP32, value=1.0))
            if nested:
                with ib.if_stmt(inner_condition, SPAN) as inner:
                    inner.return_var("inner_selected", fallback.type, SPAN)
                    ib.set_yield([full], SPAN)
                    inner.else_(SPAN)
                    second = ib.let("second", tile.full([128], dtype=DataType.FP32, value=2.0))
                    ib.set_yield([second], SPAN)
                full = inner.output(0)
            ib.set_yield([full], SPAN)
            branch.else_(SPAN)
            ib.set_yield([fallback], SPAN)
        view = ib.let("view", tile.slice(branch.output(0), [64], [offset]))
        with ib.reg_scope(SPAN):
            ib.emit_reg("read", "reg.load", [view, ir.ConstInt(0, DataType.INDEX, SPAN)], {"lanes": 64}, SPAN)
    program = ir.Program([f.get_result()], "RegisterMemory", SPAN)
    if valid:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


@pytest.mark.parametrize("read_selected", [False, True])
@pytest.mark.parametrize("write_kind", ["store", "remote", "loop"])
def test_branch_result_does_not_initialize_its_provisional_memref(read_selected, write_kind):
    ib = IRBuilder()
    with ib.function("conditional_alias", span=SPAN, type=ir.FunctionType.AIV) as f:
        condition = f.param("condition", ir.ScalarType(DataType.BOOL), SPAN)
        storage = ib.let("storage", tile.create([64], dtype=DataType.FP32, target_memory=ir.MemorySpace.Vec))
        fallback = ib.let("fallback", tile.full([64], dtype=DataType.FP32, value=2.0))
        with ib.if_stmt(condition, SPAN) as branch:
            branch.return_var("selected", storage.type, SPAN)
            if write_kind != "remote":
                with ib.reg_scope(SPAN):
                    value = ib.emit_reg(
                        "value",
                        "reg.broadcast",
                        [ir.ConstFloat(1, DataType.FP32, SPAN)],
                        {"lanes": 64, "dtype": DataType.FP32},
                        SPAN,
                    )
                    ib.emit_reg_store("updated", storage, value, span=SPAN)
            ib.set_yield([storage], SPAN)
            branch.else_(SPAN)
            ib.set_yield([fallback], SPAN)
        selected = branch.output(0)
        if write_kind == "remote":
            ib.emit(ir.EvalStmt(tile.mark_remote_written(selected, span=SPAN), SPAN))
        if write_kind == "loop":
            stop = ib.let("stop", ir.Cast(condition, DataType.INDEX, SPAN))
            i = ib.var("i", ir.ScalarType(DataType.INDEX), SPAN)
            with ib.for_loop(i, 0, stop, 1, span=SPAN) as loop:
                carried = loop.iter_arg("carried", selected, span=SPAN)
                loop.return_var("loop_result", span=SPAN)
                with ib.reg_scope(SPAN):
                    ib.emit_reg(
                        "inside",
                        "reg.load",
                        [carried, ir.ConstInt(0, DataType.INDEX, SPAN)],
                        {"lanes": 64},
                        SPAN,
                    )
                alias = ib.let("alias", carried)
                ib.set_yield([alias], SPAN)
            selected = loop.output(0)
        # Only the selected value is guaranteed initialized on both paths.
        source = selected if read_selected else storage
        with ib.reg_scope(SPAN):
            ib.emit_reg(
                "read", "reg.load", [source, ir.ConstInt(0, DataType.INDEX, SPAN)], {"lanes": 64}, SPAN
            )
    program = ir.Program([f.get_result()], "RegisterMemory", SPAN)
    if read_selected:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


@pytest.mark.parametrize("writes", ["always", "one_arm", "both_arms"])
def test_dynamic_store_contract_follows_control_flow_after_tile_join(writes):
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, condition: pl.Scalar[pl.BOOL], offset: pl.Scalar[pl.INDEX]):
        first = pl.tile.create([128], pl.FP32, target_memory=pl.Mem.Vec)
        second = pl.tile.create([128], pl.FP32, target_memory=pl.Mem.Vec)
        if condition:
            selected = pl.yield_(first)
        else:
            selected = pl.yield_(second)
        if {writes == "always"}:
            with pl.reg_scope():
                direct_value = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
                direct = pl.reg.store(selected, offset, direct_value)
            output = pl.yield_(direct)
        else:
            if condition:
                with pl.reg_scope():
                    left_value = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
                    left = pl.reg.store(selected, offset, left_value)
            else:
                if {writes == "both_arms"}:
                    with pl.reg_scope():
                        right_value = pl.reg.broadcast(2.0, lanes=64, dtype=pl.FP32)
                        right = pl.reg.store(selected, offset, right_value)
            output = pl.yield_(selected)
        with pl.reg_scope():
            loaded = pl.reg.load(output, lanes=64)
""")
    if writes == "one_arm":
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)
    else:
        initialize(program)


@pytest.mark.parametrize("read_source", [False, True])
def test_dynamic_write_to_selection_does_not_exempt_source(read_source):
    target = "first" if read_source else "selected"
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, condition: pl.Scalar[pl.BOOL], offset: pl.Scalar[pl.INDEX]):
        first = pl.tile.create([128], pl.FP32, pl.Mem.Vec)
        second = pl.tile.create([128], pl.FP32, pl.Mem.Vec)
        if condition:
            selected = pl.yield_(first)
        else:
            selected = pl.yield_(second)
        with pl.reg_scope():
            value = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
            _ = pl.reg.store(selected, offset, value)
            loaded = pl.reg.load({target}, lanes=64)
""")
    if read_source:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)
    else:
        initialize(program)


def test_constant_branch_preserves_dynamic_validity():
    program = parse_program("""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, x: pl.Tensor[[1, 128], pl.FP32], valid: pl.Scalar[pl.INDEX]):
        first = pl.tile.full([1, 128], pl.FP32, 0.0)
        if False:
            selected = pl.yield_(first)
        else:
            second = pl.tile.load(x, [0, 0], [1, 128], valid_shape=[1, valid], target_memory=pl.Mem.Vec)
            selected = pl.yield_(second)
        flat = pl.reshape(selected, [128])
        with pl.reg_scope():
            loaded = pl.reg.load(flat, lanes=64)
""")
    initialize(program)


@pytest.mark.parametrize("both_dynamic", [False, True])
@pytest.mark.parametrize("projected", [False, True])
def test_branch_result_uses_each_arms_dynamic_valid_extent(both_dynamic, projected):
    other = (
        "pl.tile.load(x, [0, 128], [1, 128], valid_shape=[1, valid], target_memory=pl.Mem.Vec)"
        if both_dynamic
        else "pl.tile.create([1, 128], pl.FP32, pl.Mem.Vec)"
    )
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self, x: pl.Tensor[[1, 256], pl.FP32], condition: pl.Scalar[pl.BOOL], valid: pl.Scalar[pl.INDEX]
    ):
        if condition:
            left = pl.tile.load(x, [0, 0], [1, 128], valid_shape=[1, valid], target_memory=pl.Mem.Vec)
            if {projected}:
                left_pair = (left, 0)
                left_field = left_pair[0]
                left_value = pl.yield_(left_field)
            else:
                left_value = pl.yield_(left)
            selected = pl.yield_(left_value)
        else:
            right = {other}
            if {projected}:
                right_pair = (right, 0)
                right_field = right_pair[0]
                right_value = pl.yield_(right_field)
            else:
                right_value = pl.yield_(right)
            selected = pl.yield_(right_value)
        with pl.reg_scope():
            loaded = pl.reg.load(selected, lanes=64)
""")
    if both_dynamic:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


@pytest.mark.parametrize("written", [False, True])
@pytest.mark.parametrize("dynamic_first", [False, True])
def test_branch_result_preserves_dynamic_write_contract(written, dynamic_first):
    full = "pl.tile.full([128], pl.FP32, 0.0)" if written else "pl.tile.create([128], pl.FP32, pl.Mem.Vec)"
    static_arm = f"""            full = {full}
            selected = pl.yield_(full)"""
    dynamic_arm = """            buffer = pl.tile.create([128], pl.FP32, target_memory=pl.Mem.Vec)
            with pl.reg_scope():
                value = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
                written = pl.reg.store(buffer, offset, value)
            selected = pl.yield_(written)"""
    then_arm, else_arm = (dynamic_arm, static_arm) if dynamic_first else (static_arm, dynamic_arm)
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, condition: pl.Scalar[pl.BOOL], offset: pl.Scalar[pl.INDEX]):
        if condition:
{then_arm}
        else:
{else_arm}
        with pl.reg_scope():
            _ = pl.reg.load(selected, 0, lanes=64)
""")
    if written:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


@pytest.mark.parametrize("active", [32, 64])
def test_loop_carry_does_not_inherit_seed_beyond_backedge_store(active):
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self):
        initial = pl.tile.full([64], pl.FP32, 0.0)
        scratch = pl.tile.create([64], pl.FP32, pl.Mem.Vec)
        for i, (carry,) in pl.range(2, init_values=(initial,)):
            with pl.reg_scope():
                value = pl.reg.load(carry, lanes=64)
                mask = pl.reg.active_mask({active}, lanes=64)
                updated = pl.reg.store(scratch, value=value, mask=mask)
            result = pl.yield_(updated)
""")
    if active == 64:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


@pytest.mark.parametrize("stop", ["1", "count", "2"])
@pytest.mark.parametrize("offset", [0, 64])
@pytest.mark.parametrize("selected_seed", [False, True])
def test_rebinding_loop_uses_backedge_written_prefix(stop, offset, selected_seed):
    seed = "initial" if selected_seed else "right"
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, condition: pl.Scalar[pl.BOOL], count: pl.Scalar[pl.INDEX]):
        left = pl.tile.full([128], pl.FP32, 0.0)
        right = pl.tile.full([128], pl.FP32, 1.0)
        if condition:
            initial = pl.yield_(left)
        else:
            initial = pl.yield_(right)
        fallback = pl.tile.create([128], pl.FP32, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            value = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
            written = pl.reg.store(fallback, value=value)
        if condition:
            next_tile = pl.yield_(left)
        else:
            next_tile = pl.yield_(fallback)
        for i, (carry,) in pl.range({stop}, init_values=({seed},)):
            with pl.reg_scope():
                prefix = pl.reg.load(carry, {offset if stop == "2" else 0}, lanes=64)
            if {stop == "2"}:
                if condition:
                    next_value = pl.yield_(left)
                else:
                    next_value = pl.yield_(fallback)
                replacement = pl.yield_(next_value)
            else:
                alias = next_tile
                replacement = pl.yield_(alias)
            result = pl.yield_(replacement)
        with pl.reg_scope():
            _ = pl.reg.load(result, {offset}, lanes=64)
""")
    if offset == 0:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


@pytest.mark.parametrize("join,loop", [(False, 0), (True, 0), (True, 1), (True, 2), (True, 3), (True, 4)])
def test_vf_tuple_projection_preserves_selected_tile_write(join, loop):
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.VF)
    def write(
        self, x: pl.InOut[pl.Tile[[64], pl.FP32, pl.Mem.Vec]], y: pl.Tile[[64], pl.FP32, pl.Mem.Vec]
    ) -> tuple[pl.Tile[[64], pl.FP32, pl.Mem.Vec], pl.Tile[[64], pl.FP32, pl.Mem.Vec]]:
        with pl.reg_scope():
            value = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
            _ = pl.reg.store(x, value=value)
        return y, x

    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, condition: pl.Scalar[pl.BOOL], count: pl.Scalar[pl.INDEX]):
        left = pl.tile.create([64], pl.FP32, target_memory=pl.Mem.Vec)
        right = pl.tile.create([64], pl.FP32, target_memory=pl.Mem.Vec)
        if condition:
            selected = pl.yield_(left)
        else:
            selected = pl.yield_(right)
        other = pl.tile.full([64], pl.FP32, 0.0)
        if {join}:
            if condition:
                then_pair = self.write(selected, other)
                joined = pl.yield_(then_pair)
            else:
                another = pl.tile.full([64], pl.FP32, 1.0)
                else_pair = self.write(selected, another)
                joined = pl.yield_(else_pair)
            pair = pl.yield_(joined)
        else:
            direct_pair = self.write(selected, other)
            pair = pl.yield_(direct_pair)
        if {loop == 1}:
            for i, (carry,) in pl.range(count, init_values=(pair,)):
                alias = carry
                final_pair = pl.yield_(alias)
            copy = pl.yield_(final_pair)
        else:
            if {loop >= 2}:
                for j, (initial_pair,) in pl.range({"count" if loop >= 3 else "1"}, init_values=(pair,)):
                    field = initial_pair[1]
                    with pl.reg_scope():
                        carried = pl.reg.load(field, lanes=64)
                    alias = {"field" if loop == 4 else "selected"}
                    replacement = self.write(alias, other)
                    rebound = pl.yield_(replacement)
                final_copy = pl.yield_(rebound)
            else:
                final_copy = pl.yield_(pair)
            copy = pl.yield_(final_copy)
        written = copy[1]
        with pl.reg_scope():
            _ = pl.reg.load(written, lanes=64)
""")
    initialize(program)


@pytest.mark.parametrize("offset", [0, 64])
def test_projected_tuple_backedge_keeps_written_prefix(offset):
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self):
        full = pl.tile.full([128], pl.FP32, 0.0)
        scratch = pl.tile.create([128], pl.FP32, pl.Mem.Vec)
        with pl.reg_scope():
            value = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
            partial = pl.reg.store(scratch, value=value)
        initial = (full, full)
        for i, (carry,) in pl.range(2, init_values=(initial,)):
            first = carry[0]
            with pl.reg_scope():
                loaded = pl.reg.load(first, {offset}, lanes=64)
            outer = ((partial, full), full)
            inner = outer[0]
            result = pl.yield_(inner)
""")
    if offset == 0:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


def test_join_tracks_both_vf_tuple_sources():
    program = parse_program("""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.VF)
    def pair(
        self, x: pl.Tile[[64], pl.FP32, pl.Mem.Vec], y: pl.Tile[[64], pl.FP32, pl.Mem.Vec]
    ) -> tuple[pl.Tile[[64], pl.FP32, pl.Mem.Vec], pl.Tile[[64], pl.FP32, pl.Mem.Vec]]:
        with pl.reg_scope():
            unused = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        return x, y

    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, condition: pl.Scalar[pl.BOOL]):
        companion = pl.tile.full([64], pl.FP32, 0.0)
        if condition:
            left = pl.tile.full([64], pl.FP32, 1.0)
            pair_left = self.pair(left, companion)
            selected = pl.yield_(pair_left)
        else:
            right = pl.tile.full([64], pl.FP32, 2.0)
            pair_right = self.pair(right, companion)
            selected = pl.yield_(pair_right)
        field = selected[0]
        with pl.reg_scope():
            loaded = pl.reg.load(field, lanes=64)
""")
    initialize(program)


def test_join_allows_received_tile_without_memref():
    program = parse_program("""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, condition: pl.Scalar[pl.BOOL]):
        received = pl.tpop_from_aic(shape=[64], dtype=pl.FP32, split=0)
        if condition:
            selected = pl.yield_(received)
        else:
            selected = pl.yield_(received)
        with pl.reg_scope():
            loaded = pl.reg.load(selected, lanes=64)
""")
    initialize(program)


@pytest.mark.parametrize("read_kind", ["gather", "dynamic_load"])
@pytest.mark.parametrize("unknown_first", [False, True])
@pytest.mark.parametrize("initialized", [False, True])
def test_unknown_read_preserves_static_initialization_checks(read_kind, unknown_first, initialized):
    ib = IRBuilder()
    with ib.function("indexed_memory", span=SPAN, type=ir.FunctionType.AIV) as f:
        offset = f.param("offset", ir.ScalarType(DataType.INDEX), SPAN)
        storage = ib.let("storage", tile.create([128], dtype=DataType.FP32, target_memory=ir.MemorySpace.Vec))
        with ib.reg_scope(SPAN):
            if initialized:
                value = ib.emit_reg(
                    "value",
                    "reg.broadcast",
                    [ir.ConstFloat(1, DataType.FP32, SPAN)],
                    {"lanes": 64, "dtype": DataType.FP32},
                    SPAN,
                )
                ib.emit_reg_store("updated", storage, value, span=SPAN)
            for unknown in [unknown_first, not unknown_first]:
                if unknown and read_kind == "gather":
                    offsets = ib.emit_reg(
                        "offsets",
                        "reg.index_gen",
                        [ir.ConstInt(0, DataType.UINT32, SPAN)],
                        {"lanes": 64, "dtype": DataType.UINT32},
                        SPAN,
                    )
                    mask = ib.emit_reg("mask", "reg.full_mask", [], {"lanes": 64}, SPAN)
                    ib.emit_reg("gathered", "reg.gather", [storage, offsets, mask], {}, SPAN)
                else:
                    read_offset = offset if unknown else ir.ConstInt(0, DataType.INDEX, SPAN)
                    ib.emit_reg("read", "reg.load", [storage, read_offset], {"lanes": 64}, SPAN)
    program = ir.Program([f.get_result()], "RegisterMemory", SPAN)
    # Unknown reads cannot hide a static read, even one preceding the gather,
    # and do not initialize storage. A proven store still permits the read.
    if initialized:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


@pytest.mark.parametrize("write_offset", [0, 1])
@pytest.mark.parametrize(
    "read_offset,active,valid",
    [
        (0, None, True),
        (8, None, False),
        (119, None, True),
        (120, None, False),
        (16, 9, True),
        (17, 9, False),
        (0, 0, False),
    ],
)
def test_strided_store_initializes_blocks_without_gaps(write_offset, read_offset, active, valid):
    program = memory_program(
        writes=(write_offset,),
        block_stride=2,
        active=active,
        read_offset=read_offset + write_offset,
        read_lanes=1,
    )
    if valid:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


@pytest.mark.parametrize("initialized", [False, True])
@pytest.mark.parametrize("read_offset", [0, 8, 4096, 2 * ((1 << 27) - 8)])
def test_huge_strided_store_keeps_analysis_bounded_and_conservative(initialized, read_offset):
    # One IR store has 2**24 blocks. Expanding it would exhaust time/memory;
    # the bounded prefix must also leave gaps and the omitted tail unproved.
    lanes = 1 << 27
    ib = IRBuilder()
    with ib.function("huge_strided", span=SPAN, type=ir.FunctionType.AIV) as f:
        size = lanes * 2
        storage = ib.let(
            "storage",
            tile.full([size], dtype=DataType.FP32, value=0)
            if initialized
            else tile.create([size], dtype=DataType.FP32, target_memory=ir.MemorySpace.Vec),
        )
        with ib.reg_scope(SPAN):
            value = ib.emit_reg(
                "value",
                "reg.broadcast",
                [ir.ConstFloat(1, DataType.FP32, SPAN)],
                {"lanes": lanes, "dtype": DataType.FP32},
                SPAN,
            )
            ib.emit_reg_store("updated", storage, value, span=SPAN, block_stride=2)
            ib.emit_reg(
                "read",
                "reg.load",
                [storage, ir.ConstInt(read_offset, DataType.INDEX, SPAN)],
                {"lanes": 1},
                SPAN,
            )
    program = ir.Program([f.get_result()], "BoundedStridedStore", SPAN)
    if initialized or read_offset == 0:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
