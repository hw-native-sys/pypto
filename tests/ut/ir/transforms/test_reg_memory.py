# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Register stores establish initialized byte intervals, not Tile snapshots."""

from contextlib import ExitStack, contextmanager, nullcontext

import pytest
from pypto import DataType, backend, ir, passes
from pypto import language as pl
from pypto.ir.builder import IRBuilder
from pypto.ir.op import tile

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
    load_block_stride=None,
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
                {
                    "lanes": read_lanes,
                    **({} if load_block_stride is None else {"block_stride": load_block_stride}),
                },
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


def test_dynamic_mask_store_does_not_prove_any_initialized_prefix():
    # The runtime count can be zero, so even lane zero remains unproved.
    with pytest.raises(ValueError, match="uninitialized"):
        initialize(memory_program(writes=(0,), dynamic_mask=True, read_lanes=1))


def test_fresh_tile_is_not_initialized_by_valid_shape():
    with pytest.raises(ValueError, match="uninitialized") as error:
        initialize(memory_program())
    assert "register_memory.py" in str(error.value)


@pytest.mark.parametrize("writes,lanes,offset", [((0,), 64, 0), ((0, 64), 128, 0), ((32,), 8, 48)])
def test_store_intervals_initialize_only_written_elements(writes, lanes, offset):
    initialize(memory_program(writes=writes, read_lanes=lanes, read_offset=offset))


@pytest.mark.parametrize("offset", [0, 1])
def test_squeeze_status_initializes_only_its_first_word(offset):
    function = pl.parse(f"""
@pl.function(type=pl.FunctionType.AIV)
def read_status():
    dst = pl.tile.create([64], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    status = pl.tile.create([8], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        state = pl.reg.squeeze_store_init(dst)
        flushed = pl.reg.squeeze_store_flush(state, dst)
        stored = pl.reg.squeeze_store_status(flushed, status)
    with pl.reg_scope():
        word = pl.reg.load(stored, offset={offset}, lanes=1)
""")
    assert isinstance(function, ir.Function)
    program = ir.Program([function], "ReadSqueezeStatus", SPAN)
    if offset == 0:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


def test_partial_store_does_not_initialize_remaining_elements():
    with pytest.raises(ValueError, match="uninitialized"):
        initialize(memory_program(writes=(0,), read_lanes=128))


@pytest.mark.parametrize(
    "active,read_lanes,valid", [(0, 1, False), (8, 8, True), (32, 64, False), (64, 64, True)]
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
        (((0,), (56,)), 56, 8, True),
        (((0,), (56,)), 0, 64, False),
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


def test_strided_load_accepts_uninitialized_gaps():
    initialize(memory_program(writes=(0,), block_stride=2, read_offset=0, read_lanes=64, load_block_stride=2))


@pytest.mark.parametrize("active", [7, 8])
def test_repeat_block_requires_eight_initialized_elements(active):
    # A masked store writes only a prefix. The repeated load needs every
    # element of one 32-byte block, even though it returns 64 lanes.
    @pl.function(type=pl.FunctionType.AIV)
    def kernel():
        storage = pl.tile.create([128], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            value = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
            mask = pl.reg.active_mask(active, lanes=64)
            written = pl.reg.store(storage, 8, value, mask)
            _loaded = pl.reg.load(written, 8, lanes=64, repeat_block=True)

    with pytest.raises(ValueError, match="uninitialized") if active == 7 else nullcontext():
        initialize(ir.Program([kernel], "RepeatBlock", SPAN))


@pytest.mark.parametrize("active, read_gap", [(256, False), (255, False), (256, True)])
def test_fp8_scale_load_checks_only_initialized_blocks(active, read_gap):
    # Fill the scale bytes via their INT8 alias. The FP8 load must check the
    # very last byte and leave the skipped payloads uninitialized.
    ib = IRBuilder()
    with ib.function("scale_blocks", span=SPAN, type=ir.FunctionType.AIV) as f:
        storage = ib.let("storage", tile.create([4608], DataType.INT8, ir.MemorySpace.Vec))
        with ib.reg_scope(SPAN):
            value = ib.emit_reg(
                "value",
                "reg.broadcast",
                [ir.ConstInt(1, DataType.INT8, SPAN)],
                {"lanes": 256, "dtype": DataType.INT8},
            )
            mask = ib.emit_reg(
                "mask", "reg.active_mask", [ir.ConstInt(active, DataType.INDEX, SPAN)], {"lanes": 256}
            )
            ib.emit_reg_store("written", storage, value, offset=2560, mask=mask, block_stride=9)
        scales = ib.let("scales", tile.reinterpret_view(storage, DataType.FP8E4M3FN))
        _read(ib, scales, offset=2560, lanes=256, stride=9)
        if read_gap:
            _read(ib, scales, offset=2592, lanes=1)
    with pytest.raises(ValueError, match="uninitialized") if active < 256 or read_gap else nullcontext():
        initialize(ir.Program([f.get_result()], "ScaleBlocks", SPAN))


@pytest.mark.parametrize("rows, first_row, lanes", [(8, 0, 64), (512, 300, 64)])
def test_strided_load_accepts_all_valid_rows_of_partially_loaded_tile(rows, first_row, lanes):
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(source: pl.Tensor[[rows, 16], pl.FP32]):
        loaded = pl.tile.load(source, [0, 0], [rows, 16], valid_shape=[rows, 8], target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            _value = pl.reg.load(loaded, offset=first_row * 16, lanes=lanes, block_stride=2)

    initialize(ir.Program([kernel], "PartialRows", SPAN))


def test_strided_load_preserves_later_row_proofs_through_slice():
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(source: pl.Tensor[[512, 16], pl.FP32]):
        loaded = pl.tile.load(source, [0, 0], [512, 16], valid_shape=[512, 8], target_memory=pl.Mem.Vec)
        view = pl.tile.slice(loaded, [8, 16], [300, 0])
        with pl.reg_scope():
            _value = pl.reg.load(view, lanes=64, block_stride=2)

    initialize(ir.Program([kernel], "SlicedPartialRows", SPAN))


def test_strided_load_preserves_later_row_proofs_through_if_result():
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(source: pl.Tensor[[512, 16], pl.FP32], condition: pl.Scalar[pl.BOOL]):
        loaded = pl.tile.load(source, [0, 0], [512, 16], valid_shape=[512, 8], target_memory=pl.Mem.Vec)
        view = pl.tile.slice(loaded, [8, 16], [300, 0])
        if condition:
            selected = view
        else:
            selected = view
        with pl.reg_scope():
            _value = pl.reg.load(selected, lanes=64, block_stride=2)

    initialize(ir.Program([kernel], "ConditionalPartialRows", SPAN))


def test_strided_load_rejects_an_uninitialized_last_block():
    program = memory_program(
        writes=(0,), active=56, block_stride=2, read_offset=0, read_lanes=64, load_block_stride=2
    )
    with pytest.raises(ValueError, match="uninitialized"):
        initialize(program)


@pytest.mark.parametrize("initialized", [False, True])
@pytest.mark.parametrize(
    "read_offset,written", [(0, True), (8, False), (4096, False), (31 * 8 * 32767, True)]
)
def test_max_width_strided_store_preserves_sparse_intervals(initialized, read_offset, written):
    # The widest FP32 register writes 32 blocks. Use the largest stride to
    # separate the first and last blocks without initializing the gaps.
    lanes = 256
    stride = 32767
    ib = IRBuilder()
    with ib.function("huge_strided", span=SPAN, type=ir.FunctionType.AIV) as f:
        size = lanes * stride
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
            ib.emit_reg_store("updated", storage, value, span=SPAN, block_stride=stride)
            ib.emit_reg(
                "read",
                "reg.load",
                [storage, ir.ConstInt(read_offset, DataType.INDEX, SPAN)],
                {"lanes": 1},
                SPAN,
            )
    program = ir.Program([f.get_result()], "BoundedStridedStore", SPAN)
    if initialized or written:
        initialize(program)
    else:
        with pytest.raises(ValueError, match="uninitialized"):
            initialize(program)


@contextmanager
def _case(valid, name="RegisterJoin"):
    ib = IRBuilder()
    with ib.function(name, span=SPAN, type=ir.FunctionType.AIV) as f:
        flag = f.param("flag", ir.ScalarType(DataType.BOOL), SPAN)
        yield ib, f, flag
    program = ir.Program([f.get_result()], name, SPAN)
    with nullcontext() if valid else pytest.raises(ValueError, match="uninitialized"):
        initialize(program)


def _tile(ib, name, initialized=False, shape=(128,)):
    if initialized:
        return ib.let(name, tile.full(shape, DataType.FP32, 0.0))
    return ib.let(name, tile.create(shape, DataType.FP32, ir.MemorySpace.Vec))


def _join(ib, condition, lhs, rhs):
    with ib.if_stmt(condition, SPAN) as branch:
        branch.return_var("joined", lhs.type, SPAN)
        ib.set_yield([lhs], SPAN)
        branch.else_(SPAN)
        ib.set_yield([rhs], SPAN)
    return branch.output(0)


def _read(ib, target, offset=0, lanes=64, stride=1):
    attrs = {"lanes": lanes}
    if stride != 1:
        attrs["block_stride"] = stride
    with ib.reg_scope(SPAN):
        ib.emit_reg("read", "reg.load", [target, ir.ConstInt(offset, DataType.INDEX, SPAN)], attrs)


def _store(ib, target, lanes=64, offset: int | ir.Expr = 0):
    with ib.reg_scope(SPAN):
        scalar = ir.ConstFloat(1, DataType.FP32, SPAN)
        value = ib.emit_reg("value", "reg.broadcast", [scalar], {"lanes": lanes, "dtype": DataType.FP32})
        ib.emit_reg_store("written", target, value, offset=offset, span=SPAN)


def _for(ib, stop, name="i", start=0, step=1):
    return ib.for_loop(ib.var(name, ir.ScalarType(DataType.INDEX), SPAN), start, stop, step, span=SPAN)


def _carry(loop, value, name="carry"):
    return loop.iter_arg(name, value, span=SPAN), loop.return_var(f"{name}_out", span=SPAN)


def _flat(ib, value, size):
    return ib.let("flat", tile.reshape(value, [size]))


@pytest.mark.parametrize("kind", ["if", "sliced_if", "loop_body", "loop_exit", "coupled_exit"])
@pytest.mark.parametrize("other", ["partial", "dense", "empty"])
def test_cross_buffer_rectangle_yield(kind, other):
    with _case(other != "empty") as (ib, f, flag):
        source = f.param("source", ir.TensorType([512, 16], DataType.FP32), SPAN)

        def load(name, cols):
            return ib.let(name, tile.load(source, [0, 0], [512, 16], [512, cols], ir.MemorySpace.Vec))

        loaded = load("loaded", 8)
        empty = _tile(ib, "empty", shape=[512, 16])
        rhs = empty if other == "empty" else load("rhs", 8 if other == "partial" else 16)
        if kind == "sliced_if":
            loaded = ib.let("lhs_rows", tile.slice(loaded, [384, 16], [64, 0]))
            rhs = ib.let("rhs_rows", tile.slice(rhs, [384, 16], [128, 0]))
        if kind in ("if", "sliced_if"):
            out = _join(ib, flag, loaded, rhs)
        else:
            copy = load("copy", 8) if kind == "coupled_exit" else None
            with _for(ib, 2) as loop:
                carry, out = _carry(loop, loaded)
                if kind == "loop_body":
                    _read(ib, carry, offset=300 * 16, lanes=64, stride=2)
                if copy is not None:
                    _, out = _carry(loop, copy, "copied")
                ib.set_yield([rhs, carry] if kind == "coupled_exit" else [rhs], SPAN)
        if kind != "loop_body":
            _read(ib, out, offset=300 * 16, lanes=64, stride=2)


def test_conditional_full_load_reshape():
    with _case(True) as (ib, f, flag):
        x = f.param("x", ir.TensorType([32, 256], DataType.BF16), SPAN)
        fallback = ib.let("fallback", tile.full([32, 256], DataType.BF16, 0.0))
        with ib.if_stmt(flag, SPAN) as branch:
            branch.return_var("joined", fallback.type, SPAN)
            loaded = ib.let("loaded", tile.load(x, [0, 0], [32, 256], [32, 256], ir.MemorySpace.Vec))
            ib.set_yield([loaded], SPAN)
            branch.else_(SPAN)
            ib.set_yield([fallback], SPAN)
        _read(ib, _flat(ib, branch.output(0), 8192), lanes=128)


@pytest.mark.parametrize("constant", [False, True])
@pytest.mark.parametrize("initialized", [False, True])
def test_conditional_yield_replaces_destination(constant, initialized):
    with _case(initialized) as (ib, _, flag):
        lhs = _tile(ib, "lhs", not constant or not initialized)
        rhs = _tile(ib, "rhs", initialized)
        _read(ib, _join(ib, ir.ConstBool(False, SPAN) if constant else flag, lhs, rhs))


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("managed_first", [True, False])
def test_dynamic_yield_checks_both_arms(full, managed_first):
    with _case(full) as (ib, f, flag):
        a, b = _tile(ib, "a", full), _tile(ib, "b")
        _store(ib, b, offset=f.param("offset", ir.ScalarType(DataType.INDEX), SPAN))
        lhs, rhs = (b, a) if managed_first else (a, b)
        _read(ib, _join(ib, flag, lhs, rhs))


@pytest.mark.parametrize("early", [False, True])
def test_dynamic_proof_starts_at_taken_yield(early):
    with _case(not early) as (ib, f, _):
        dst, managed = _tile(ib, "dst"), _tile(ib, "managed")
        _store(ib, managed, offset=f.param("offset", ir.ScalarType(DataType.INDEX), SPAN))
        if early:
            _read(ib, dst)
        _read(ib, _join(ib, ir.ConstBool(False, SPAN), dst, managed))


@pytest.mark.parametrize("kind", ["if", "for", "while"])
def test_unreachable_dynamic_store(kind):
    with _case(False) as (ib, f, _):
        offset = f.param("offset", ir.ScalarType(DataType.INDEX), SPAN)
        empty = _tile(ib, "empty")
        never = ir.ConstBool(False, SPAN)
        if kind == "if":
            scope = ib.if_stmt(never, SPAN)
        else:
            scope = _for(ib, 0) if kind == "for" else ib.while_loop(never, SPAN)
        with scope:
            _store(ib, empty, offset=offset)
        _read(ib, empty)


@pytest.mark.parametrize("kind", ["zero", "one", "multi", "dynamic", "while", "false_while"])
@pytest.mark.parametrize("initial,yielded", [(False, True), (True, False), (True, True)])
def test_cross_buffer_carry(kind, initial, yielded):
    valid = {"zero": initial, "false_while": initial, "one": yielded, "multi": yielded}
    with _case(valid.get(kind, initial and yielded)) as (ib, f, flag):
        a, b = _tile(ib, "a", initial), _tile(ib, "b", yielded)
        count = f.param("count", ir.ScalarType(DataType.INDEX), SPAN)
        if kind in ("while", "false_while"):
            scope = ib.while_loop(flag if kind == "while" else ir.ConstBool(False, SPAN), SPAN)
        else:
            scope = _for(ib, {"zero": 0, "one": 1, "multi": 2, "dynamic": count}[kind])
        with scope as loop:
            _, out = _carry(loop, a)
            ib.set_yield([b], SPAN)
        _read(ib, out)


@pytest.mark.parametrize(
    "start,stop,step,valid", [(0, 1, 1, True), (0, 2, 1, False), (2**63 - 1, -(2**63), -(2**63), False)]
)
def test_coupled_carries(start, stop, step, valid):
    with _case(valid) as (ib, _, _flag):
        a, b, c = _tile(ib, "a"), _tile(ib, "b", True), _tile(ib, "c")
        with _for(ib, stop, start=start, step=step) as loop:
            _, out = _carry(loop, a)
            carry, _ = _carry(loop, b, "source")
            ib.set_yield([carry, c], SPAN)
        _read(ib, out)


@pytest.mark.parametrize("inside", [False, True])
@pytest.mark.parametrize("offset", [0, 64])
def test_partial_backedge_loss_keeps_prefix_at_exit(inside, offset):
    with _case(offset == 0) as (ib, _, _flag):
        full, prefix = _tile(ib, "full", True), _tile(ib, "prefix")
        _store(ib, prefix)
        with _for(ib, 2) as loop:
            carry, out = _carry(loop, full)
            if inside:
                _read(ib, carry, offset)
            ib.set_yield([prefix], SPAN)
        if not inside:
            _read(ib, out, offset)


@pytest.mark.parametrize("trips", [2, 3, 1_000_000, None])
@pytest.mark.parametrize("inside", [True, False])
@pytest.mark.parametrize("slot", [0, 1, 2])
def test_finite_carry_chain(trips, inside, slot):
    # The empty tile reaches c, b and a on yields one, two and three.
    valid = trips is not None and trips - int(inside) < 3 - slot
    with _case(valid) as (ib, f, _flag):
        values = [_tile(ib, name, name != "d") for name in "abcd"]
        count = f.param("count", ir.ScalarType(DataType.INDEX), SPAN) if trips is None else trips
        with _for(ib, count) as loop:
            args, outputs = zip(*[_carry(loop, v, name) for name, v in zip("abc", values)])
            if inside:
                _read(ib, args[slot])
            ib.set_yield([args[1], args[2], values[3]], SPAN)
        if not inside:
            _read(ib, outputs[slot])


@pytest.mark.parametrize("restore_c", [False, True])
def test_nested_finite_carry_chain(restore_c):
    with _case(restore_c) as (ib, _, _flag):
        a, b, c, d = (_tile(ib, n, n != "d") for n in "abcd")
        with _for(ib, 2, "outer") as outer:
            outer_a, out = _carry(outer, a)
            with _for(ib, 2) as inner:
                _, inner_out = _carry(inner, outer_a)
                src_b, _ = _carry(inner, b, "b")
                src_c, _ = _carry(inner, c, "c")
                ib.set_yield([src_b, src_c, d], SPAN)
            _store(ib, b, lanes=128)
            if restore_c:
                _store(ib, c, lanes=128)
            ib.set_yield([inner_out], SPAN)
        _read(ib, out)


@pytest.mark.parametrize("offset", [0, 64])
def test_coupled_carry_keeps_prefix(offset):
    with _case(offset == 0) as (ib, _, _flag):
        a, b, c = (_tile(ib, n, n != "c") for n in "abc")
        _store(ib, c)
        with _for(ib, 2) as loop:
            _, out = _carry(loop, a)
            src, _ = _carry(loop, b, "src")
            ib.set_yield([src, c], SPAN)
        _read(ib, out, offset)


@pytest.mark.parametrize("slot", [0, 1])
def test_disjoint_loop_copy_sources(slot):
    with _case(slot == 0) as (ib, _, _flag):
        buf = _tile(ib, "buf", True, [1024])
        left, right = (ib.let(n, tile.slice(buf, [64], [i])) for n, i in [("left", 0), ("right", 64)])
        dst, empty = (_tile(ib, n, shape=[64]) for n in ("dst", "empty"))
        with _for(ib, 2) as loop:
            _, out = _carry(loop, dst)
            src, _ = _carry(loop, right, "right")
            _read(ib, left)
            _read(ib, buf, lanes=64, stride=16)  # The strided blocks skip the lost slice.
            ib.set_yield([left if slot == 0 else src, empty], SPAN)
        _read(ib, out)


@pytest.mark.parametrize("trips,offset,valid", [(2, 61, True), (2, 62, False), (64, 0, False)])
def test_offset_shifting_self_copy(trips, offset, valid):
    with _case(valid) as (ib, _, _flag):
        buf = _tile(ib, "buf")
        _store(ib, buf)
        left, shifted = (ib.let(n, tile.slice(buf, [64], [i])) for n, i in [("left", 0), ("shift", 1)])
        with _for(ib, trips) as loop:
            _, out = _carry(loop, left)
            ib.set_yield([shifted], SPAN)
        _read(ib, out, offset, 1)


@pytest.mark.parametrize("read_at", ["before_store", "same_arm", "after_if", "unaffected_exit"])
def test_lossy_carry_read_dominance(read_at):
    with _case(read_at in ("same_arm", "unaffected_exit")) as (ib, _, flag):
        a, empty, buf = _tile(ib, "a", True), _tile(ib, "empty"), _tile(ib, "buf")
        with _for(ib, 2) as loop:
            carry, _ = _carry(loop, a)
            if read_at == "before_store":
                _read(ib, carry)
            with ib.if_stmt(flag, SPAN):
                _store(ib, carry)
                if read_at == "same_arm":
                    _read(ib, carry)
            if read_at == "after_if":
                _read(ib, carry)
            _store(ib, buf)
            ib.set_yield([empty], SPAN)
        _read(ib, buf)


@pytest.mark.parametrize("geometry", ["borrowed", "strided", "dynamic_valid"])
@pytest.mark.parametrize("offset", [0, 32])
def test_yield_window_geometry(geometry, offset):
    with _case(offset == 0 or geometry == "dynamic_valid") as (ib, f, flag):
        cols = f.param("cols", ir.ScalarType(DataType.INDEX), SPAN)
        shape = [2, 32]
        dst = ib.let("dst", tile.full(shape, DataType.FP32, 0.0))
        valid = [1, 32] if geometry == "borrowed" else [2, cols if geometry == "dynamic_valid" else 32]
        view = ir.TileView(
            valid, [64 if geometry == "strided" else 32, 1], ir.ConstInt(0, DataType.INDEX, SPAN)
        )
        src_type = ir.TileType(shape, DataType.FP32, tile_view=view, memory_space=ir.MemorySpace.Vec)
        if geometry == "borrowed":
            src = ib.let("received", tile.tpop_from_aic(result_type=src_type), type=src_type)
        elif geometry == "strided":
            # Even an initialized physical gap ends the transferable prefix.
            backing = ib.let("backing", tile.full([2, 64], DataType.FP32, 0.0))
            src = ib.let("strided", tile.slice(backing, shape, [0, 0]), type=src_type)
        else:
            src = ib.let("dynamic", tile.create(shape, DataType.FP32, ir.MemorySpace.Vec), type=src_type)
        flat = ib.let("flat", tile.reshape(_join(ib, flag, dst, src), [64]))
        _read(ib, flat, offset=offset, lanes=8)


def test_dense_tile_in_oversized_declared_allocation():
    with _case(True) as (ib, _, _flag):
        allocation = ir.MemRef("shared", SPAN)

        def bound(shape):
            return ir.TileType(shape, DataType.FP32, memref=allocation, memory_space=ir.MemorySpace.Vec)

        ib.let("large", tile.create([2, 64], DataType.FP32, ir.MemorySpace.Vec), type=bound([2, 64]))
        dense = ib.let("dense", tile.full([2, 32], DataType.FP32, 1.0), type=bound([2, 32]))
        _read(ib, ib.let("flat", tile.reshape(dense, [64])), offset=56, lanes=8)


def _full_tile_slots(ib):
    buf = pl.MemRef("buf", slots=2)

    def slot(index):
        bound = ir.TileType([2, 64], DataType.FP32, memref=buf[index], memory_space=ir.MemorySpace.Vec)
        return ib.let(f"slot{index}", tile.full([2, 64], DataType.FP32, 1.0), type=bound)

    return slot(0), slot(1)


@pytest.mark.parametrize("drop_column", [False, True])
@pytest.mark.parametrize("first_row", [False, True])
def test_nested_pitched_slice_preserves_strides_after_rank_reduction(drop_column, first_row):
    with _case(first_row) as (ib, _, flag):
        parent = ib.let("parent", tile.full([2, 1, 64], DataType.FP32, 0.0))
        width = 1 if drop_column else 32
        # Dropping both unit axes restores a leading unit axis, giving [1, 2]
        # with a 64-element step between its two logical elements.
        shape = [1, 2] if drop_column else [2, width]
        narrow = ib.let(
            "narrow", tile.slice(parent, [2, 1, width], [0, 0, 0], drop_dims=[1, 2] if drop_column else [1])
        )
        nested = ib.let("nested", tile.slice(narrow, shape, [0, 0]))
        dense = ib.let("dense", tile.full(shape, DataType.FP32, 0.0))
        flat = ib.let("flat", tile.reshape(_join(ib, flag, dense, nested), [2 * width]))
        _read(ib, flat, offset=0 if first_row else width, lanes=1)


@pytest.mark.parametrize("write_lost,write_stable", [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("written", [64, 128])
@pytest.mark.parametrize("read_inside", [True, False])
def test_conditional_yield_keeps_each_arms_write_stamp(write_lost, write_stable, read_inside, written):
    with _case(write_lost) as (ib, _, flag):
        a, stable = _tile(ib, "a", True), _tile(ib, "stable", True)
        empty, result = _tile(ib, "empty"), _tile(ib, "result")
        with _for(ib, 2) as loop:
            carry, _ = _carry(loop, a)
            _, out = _carry(loop, result, "result")
            if write_lost:
                _store(ib, carry, lanes=written)
            if write_stable:
                _store(ib, stable, lanes=written)
            selected = _join(ib, flag, stable, carry)
            if read_inside:
                _read(ib, selected)
            ib.set_yield([empty, selected], SPAN)
        if not read_inside:
            _read(ib, out)


@pytest.mark.parametrize("read_at", ["before_store", "after_store", "chained_copy"])
def test_transient_copy_loss_survives_intervening_store(read_at):
    with _case(read_at == "after_store") as (ib, _, flag):
        a, b, c = (_tile(ib, name, True) for name in ("a", "b", "c"))
        empty = _tile(ib, "empty")
        with _for(ib, 2) as loop:
            carry, _ = _carry(loop, a)
            copied_b = _join(ib, flag, b, carry)
            copied_c = _join(ib, flag, c, copied_b)
            if read_at == "before_store":
                _read(ib, copied_b)
            _store(ib, copied_b)
            if read_at == "chained_copy":
                _read(ib, copied_c)
            ib.set_yield([empty], SPAN)
        if read_at == "after_store":
            _read(ib, b)


@pytest.mark.parametrize("view", ["slice", "identity", "validshape", "reshape"])
@pytest.mark.parametrize("offset", [0, 64])
@pytest.mark.parametrize("written", [64, 128])
def test_pitched_yield_source(view, offset, written):
    with _case((view == "reshape" and written == 128) or offset == 0, "PitchedReshape2D") as (ib, _, flag):
        parent = _tile(ib, "parent", shape=[2, 128])
        _store(ib, _flat(ib, parent, 256), lanes=written)
        narrow = ib.let("slice", tile.slice(parent, [2, 64], [0, 0]))
        shape = [4, 32] if view == "reshape" else [2, 64]
        if view in ("identity", "reshape"):
            narrow = ib.let("reshape", tile.reshape(narrow, shape))
        elif view == "validshape":
            narrow = ib.let("valid", tile.set_validshape(narrow, 2, 64))
        dense = _tile(ib, "dense", True, shape)
        _read(ib, _flat(ib, _join(ib, flag, dense, narrow), 128), offset, 64)


@pytest.mark.parametrize(
    "view,element,valid",
    [
        ("reshape", 128, True),
        ("reinterpret", 128, True),
        ("transpose", 95, False),
        ("transpose", 96, True),
        ("nested", 64, False),
        ("nested", 80, True),
        ("nested", 128, True),
    ],
)
def test_pitched_yield_destination(view, element, valid):
    with _case(valid, "MultiSlotAliasOverflow") as (ib, _, flag):
        parent, adjacent = _full_tile_slots(ib)
        narrow = ib.let("narrow", tile.slice(parent, [2, 32], [0, 0]))
        empty = _tile(ib, "empty", shape=[2, 32])

        def alias(value):
            if view == "nested":
                return tile.slice(value, [2, 16], [0, 0])
            if view == "transpose":
                return tile.transpose_view(value)
            if view == "reinterpret":
                return tile.reinterpret_view(value, dtype=DataType.FP16, shape=[8, 16])
            return tile.reshape(value, [4, 16])

        _join(ib, flag, ib.let("dst", alias(narrow)), ib.let("src", alias(empty)))
        _read(ib, _flat(ib, adjacent if element == 128 else parent, 128), element % 128, 1)


@pytest.mark.parametrize("scope", ["if", "for"])
def test_nested_losses(scope):
    with _case(False) as (ib, _, flag):
        roots = [_tile(ib, f"root{i}", True) for i in range(24)]
        empty = _tile(ib, "empty")
        with ExitStack() as stack:
            for i, root in enumerate(roots):
                stack.enter_context(ib.if_stmt(flag, SPAN) if scope == "if" else _for(ib, 2, f"i{i}"))
                _join(ib, flag, root, empty)
        _read(ib, roots[-1])


@pytest.mark.parametrize("offset", [510, 511, 512])
def test_fragmented_destination(offset):
    with _case(offset == 510) as (ib, _, flag):
        dense = _tile(ib, "dense", True, [514])
        sparse = _tile(ib, "sparse", shape=[514])
        for i in range(257):
            _store(ib, sparse, lanes=1, offset=2 * i)
        target = _join(ib, flag, dense, sparse)
        _read(ib, _join(ib, flag, target, sparse), offset, 1)


@pytest.mark.parametrize("offset,valid", [(0, False), (32, True), (64, False)])
def test_sliced_join_intersects_relative_offsets(offset, valid):
    with _case(valid) as (ib, _, flag):
        a, b = (_tile(ib, name, shape=[256]) for name in ("a", "b"))
        _store(ib, a, offset=32)
        _store(ib, b, offset=128)
        lhs = ib.let("lhs", tile.slice(a, [128], [32]))
        rhs = ib.let("rhs", tile.slice(b, [128], [96]))
        _read(ib, _join(ib, flag, lhs, rhs), offset, 8)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
