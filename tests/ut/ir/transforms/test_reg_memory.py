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


def test_dynamic_mask_allows_only_possible_store_footprint():
    initialize(memory_program(writes=(0,), dynamic_mask=True, read_lanes=1))
    with pytest.raises(ValueError, match="uninitialized"):
        initialize(memory_program(writes=(0,), dynamic_mask=True, read_lanes=1, read_offset=64))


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


@pytest.mark.parametrize("read_view", [False, True])
def test_dynamic_remote_write_is_local_to_its_view(read_view):
    target = "view" if read_view else "storage"
    offset = 0 if read_view else 64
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
            loaded = pl.reg.load({target}, {offset}, lanes=1)
""")
    if read_view:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


@pytest.mark.parametrize("target,offset", [("view", 0), ("view", 64), ("sibling", 0), ("slice_view", 0)])
def test_selected_view_meets_remote_and_static_writes(target, offset):
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, choose: pl.Scalar[pl.BOOL], remote: pl.Scalar[pl.BOOL], valid: pl.Scalar[pl.INDEX]):
        left = pl.tile.create([1, 128], pl.FP32, pl.Mem.Vec)
        right = pl.tile.create([1, 128], pl.FP32, pl.Mem.Vec)
        if choose:
            selected = pl.yield_(left)
        else:
            selected = pl.yield_(right)
        window = pl.tile.set_validshape(selected, 1, valid)
        view = pl.reshape(window, [128])
        sibling = pl.reshape(selected, [128])
        slice_view = pl.tile.slice(view, [64], [0])
        if remote:
            pl.tile.mark_remote_written(view)
        else:
            with pl.reg_scope():
                value = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
                _ = pl.reg.store(view, value=value)
        with pl.reg_scope():
            loaded = pl.reg.load({target}, {offset}, lanes=64)
""")
    if (target, offset) == ("view", 0):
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


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    "write_offset,offset,valid",
    [(0, 0, True), (0, 32, False), (None, 0, False), (64, 64, True), (64, 0, False)],
)
def test_branch_result_preserves_common_written_bytes(nested, write_offset, offset, valid):
    ib = IRBuilder()
    with ib.function("conditional_memory", span=SPAN, type=ir.FunctionType.AIV) as f:
        condition = f.param("condition", ir.ScalarType(DataType.BOOL), SPAN)
        inner_condition = f.param("inner_condition", ir.ScalarType(DataType.BOOL), SPAN)
        # Each incoming value has its own allocation. The fallback is only
        # partly written by the store, even though its valid shape is [128].
        fallback = ib.let(
            "fallback", tile.create([128], dtype=DataType.FP32, target_memory=ir.MemorySpace.Vec)
        )
        if write_offset is not None:
            with ib.reg_scope(SPAN):
                value = ib.emit_reg(
                    "value",
                    "reg.broadcast",
                    [ir.ConstFloat(1, DataType.FP32, SPAN)],
                    {"lanes": 64, "dtype": DataType.FP32},
                    SPAN,
                )
                ib.emit_reg_store("written", fallback, value, offset=write_offset, span=SPAN)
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


@pytest.mark.parametrize("setup", ["loop-seed", "loop-result", "mask-join", "rebound-mask", "dynamic-mask"])
def test_static_mask_holes_persist_through_control_flow(setup):
    source = """            seed = pl.reg.active_mask(0, lanes=64)
            for i, (mask,) in pl.range(1, init_values=(seed,)):
                _ = pl.reg.store(buffer, value=value, mask=mask)
                result = pl.yield_(mask)"""
    if setup == "mask-join":
        source = """            if choose:
                grouped = pl.reg.create_group_mask(1, num_groups=4, group_size=16)
                mask = pl.yield_(grouped)
            else:
                prefix = pl.reg.active_mask(1, lanes=64)
                mask = pl.yield_(prefix)
            _ = pl.reg.store(buffer, value=value, mask=mask)"""
    elif setup == "loop-result":
        source = """            seed = pl.reg.active_mask(0, lanes=64)
            for i, (carry,) in pl.range(2, init_values=(seed,)):
                mask = pl.yield_(carry)
            _ = pl.reg.store(buffer, value=value, mask=mask)"""
    elif setup in ("rebound-mask", "dynamic-mask"):
        stop = "2" if setup == "rebound-mask" else "count"
        source = f"""            seed = pl.reg.active_mask(0, lanes=64)
            full = pl.reg.full_mask(lanes=64)
            for i, (carry,) in pl.range({stop}, init_values=(seed,)):
                _ = pl.reg.store(buffer, value=value, mask=carry)
                loaded = pl.reg.load(buffer, lanes=64)
                mask = pl.yield_(full)"""
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, choose: pl.Scalar[pl.BOOL], count: pl.Scalar[pl.INDEX]):
        buffer = pl.tile.create([64], pl.FP32, pl.Mem.Vec)
        with pl.reg_scope():
            value = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
{source}
            loaded = pl.reg.load(buffer, 1, lanes=1)
""")
    with pytest.raises(ValueError, match="uninitialized"):
        initialize(program)


@pytest.mark.parametrize("written", [False, True])
def test_branch_yield_tracks_projected_tile_field(written):
    rhs = "pl.tile.full([64], pl.FP32, 1.0)" if written else "pl.tile.create([64], pl.FP32, pl.Mem.Vec)"
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, choose: pl.Scalar[pl.BOOL]):
        if choose:
            left = pl.tile.full([64], pl.FP32, 1.0)
            joined = pl.yield_((left, 0))
        else:
            right = {rhs}
            joined = pl.yield_((right, 0))
        field = joined[0]
        with pl.reg_scope():
            loaded = pl.reg.load(field, lanes=64)
""")
    if written:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


def test_large_branch_coverage_keeps_static_gap_checked():
    program = parse_program("""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, choose: pl.Scalar[pl.BOOL]):
        left = pl.tile.create([8192], pl.FP32, pl.Mem.Vec)
        right = pl.tile.create([8192], pl.FP32, pl.Mem.Vec)
        with pl.reg_scope():
            value = pl.reg.broadcast(1.0, lanes=2048, dtype=pl.FP32)
            for_target_left = pl.reg.store(left, 0, value, block_stride=2)
            for_target_left_again = pl.reg.store(left, 4096, value, block_stride=2)
            for_target_right = pl.reg.store(right, 0, value, block_stride=2)
            for_target_right_again = pl.reg.store(right, 4096, value, block_stride=2)
            if choose:
                joined = pl.yield_(left)
            else:
                joined = pl.yield_(right)
            loaded = pl.reg.load(joined, 8, lanes=1)
""")
    with pytest.raises(ValueError, match="uninitialized"):
        initialize(program)


def test_nested_branch_preserves_tracked_dynamic_selected_view():
    program = parse_program("""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, data: pl.Tensor[[64], pl.FP32], outer: pl.Scalar[pl.BOOL],
               inner: pl.Scalar[pl.BOOL], valid: pl.Scalar[pl.INDEX]):
        if outer:
            if inner:
                loaded = pl.tile.load(data, [0], [64], valid_shape=[valid], target_memory=pl.Mem.Vec)
                selected = pl.yield_(loaded)
            else:
                empty = pl.tile.create([64], pl.FP32, pl.Mem.Vec)
                selected = pl.yield_(empty)
            joined = pl.yield_(selected)
        else:
            full = pl.tile.full([64], pl.FP32, 1.0)
            joined = pl.yield_(full)
        with pl.reg_scope():
            result = pl.reg.load(joined, lanes=64)
""")
    with pytest.raises(ValueError, match="uninitialized"):
        initialize(program)


def test_branch_projection_after_tuple_budget_stays_checked():
    prefix = "0, " * 256
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, choose: pl.Scalar[pl.BOOL]):
        if choose:
            full = pl.tile.full([64], pl.FP32, 1.0)
            joined = pl.yield_(({prefix}full))
        else:
            empty = pl.tile.create([64], pl.FP32, pl.Mem.Vec)
            joined = pl.yield_(({prefix}empty))
        field = joined[256]
        with pl.reg_scope():
            result = pl.reg.load(field, lanes=64)
""")
    with pytest.raises(ValueError, match="uninitialized"):
        initialize(program)


@pytest.mark.parametrize("partial", [False, True])
def test_branch_of_non_dense_views_keeps_unwritten_bytes_checked(partial):
    program = parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, choose: pl.Scalar[pl.BOOL]):
        left = pl.tile.create([8, 8], pl.FP32, pl.Mem.Vec)
        right = pl.tile.create([8, 8], pl.FP32, pl.Mem.Vec)
        if {partial}:
            left_flat = pl.reshape(left, [64])
            right_flat = pl.reshape(right, [64])
            with pl.reg_scope():
                value = pl.reg.broadcast(1.0, lanes=1, dtype=pl.FP32)
                left_written = pl.reg.store(left_flat, value=value)
                right_written = pl.reg.store(right_flat, value=value)
        if choose:
            left_view = pl.tile.transpose_view(left)
            selected = pl.yield_(left_view)
        else:
            right_view = pl.tile.transpose_view(right)
            selected = pl.yield_(right_view)
        flat = pl.reshape(selected, [64])
        with pl.reg_scope():
            result = pl.reg.load(flat, lanes=64)
""")
    with pytest.raises(ValueError, match="uninitialized"):
        initialize(program)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
