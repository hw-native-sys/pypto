# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Uniform slots retain one allocation and original use-site coordinates."""

import re
import sys
from collections.abc import Iterator
from pathlib import Path

import pypto.language as pl
import pytest
import torch
from pypto import DataType, ir, passes
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend.pto_backend import _run_ptoas
from pypto.debug import torch_codegen
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.pypto_core import codegen
from pypto.pypto_core import ir as core_ir

# Direct execution delegates to pytest, which imports this file in its test package.
if __name__ != "__main__":
    from buffer_pipeline_utils import buffer_recipe_pipeline

    from tests.software_pipeline_cases import lower_placed_software_to_buffer, lower_vec_add_to_software_tile

    from .buffer_test_utils import statements

pytestmark = pytest.mark.usefixtures("ascend_backend")
SPAN = ir.Span.unknown()
RING = pl.MemRef(slots=3)
VIEW_RING = pl.MemRef(slots=2)


@pl.program
class SlottedCopy:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        source: pl.Tensor[[8, 32], pl.FP32],
        output: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
    ) -> pl.Tensor[[8, 32], pl.FP32]:
        for i in pl.range(8):
            tile: pl.Tile[[1, 32], pl.FP32, RING[i % 3], pl.Mem.Vec] = pl.load(source, [i, 0], [1, 32])
            output = pl.store(tile, [i, 0], output)
        return output


def integer(value):
    return ir.ConstInt(value, DataType.INDEX, SPAN)


def internal(name, args, result):
    return core_ir._create_internal_op_call(name, args, {}, result, SPAN)


def _software_kernel(program: ir.Program) -> ir.Function:
    (kernel,) = (f for f in program.functions.values() if f.func_type == ir.FunctionType.AIV)
    return kernel


def _device_statements(program: ir.Program) -> Iterator[ir.Stmt]:
    kernel = _software_kernel(program)
    return statements(ir.Program([kernel], program.name, program.span))


def _call_assignments(program: ir.Program, op_name: str) -> list[ir.AssignStmt]:
    name = ir.get_op(op_name).name
    return [
        stmt
        for stmt in _device_statements(program)
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call) and stmt.value.op.name == name
    ]


def _assigned_call(stmt: ir.AssignStmt) -> ir.Call:
    assert isinstance(stmt.value, ir.Call)
    return stmt.value


def _placed_ref(stmt: ir.AssignStmt) -> ir.MemRef:
    tile = stmt.var.type
    assert isinstance(tile, ir.TileType) and tile.memref is not None
    return tile.memref


def _constant(expr: ir.Expr | None) -> int:
    assert isinstance(expr, ir.ConstInt)
    return expr.value


@pytest.fixture
def placed_software_preload() -> ir.Program:
    return lower_vec_add_to_software_tile(2)


def test_static_software_preload_retains_placed_slot_identity(placed_software_preload):
    placed = placed_software_preload
    assert _software_kernel(placed).ir_stage == ir.FunctionIRStage.Functional
    assert not any(isinstance(stmt, ir.ForStmt) for stmt in _device_statements(placed))
    loads = _call_assignments(placed, "tile.load")
    creates = _call_assignments(placed, "tile.create")
    adds = _call_assignments(placed, "tile.adds")
    assert len(loads) == len(creates) == len(adds) == 2
    (root,) = _call_assignments(placed, "tile.alloc")
    base_address = _constant(_placed_ref(loads[0]).byte_offset_)
    stride = 1024 * 4
    assert _constant(_assigned_call(root).args[1]) == 3 * stride
    for index, (load, create, add) in enumerate(zip(loads, creates, adds, strict=True)):
        assert _assigned_call(load).attrs["software_pipeline_slots"] is True
        assert _assigned_call(create).attrs["software_pipeline_slots"] is True
        for assignment in (load, create, add):
            ref = _placed_ref(assignment)
            assert ref.base_.same_as(root.var)
            assert ref.slot_count_ == 3 and _constant(ref.slot_index_) == index
            assert _constant(ref.byte_offset_) == base_address + index * stride

    lowered = lower_placed_software_to_buffer(placed)
    assert _software_kernel(lowered).ir_stage == ir.FunctionIRStage.Buffer
    (alloc,) = _call_assignments(lowered, "buffer.alloc_multi")
    assert isinstance(alloc.var.type, ir.MultiBufferType) and alloc.var.type.slot_count == 3
    assert _constant(_assigned_call(alloc).args[1]) == base_address
    assert not _call_assignments(lowered, "buffer.alloc")
    first, second = _call_assignments(lowered, "buffer.slot")
    for index, select in enumerate((first, second)):
        call = _assigned_call(select)
        assert call.args[0].same_as(alloc.var)
        assert _constant(call.args[1]) == index

    operations = [
        stmt.expr
        for stmt in _device_statements(lowered)
        if isinstance(stmt, ir.EvalStmt) and isinstance(stmt.expr, ir.Call)
    ]
    assert [op.op.name for op in operations] == [
        ir.get_op(f"buffer.{name}").name for name in ("load", "load", "adds", "store", "adds", "store")
    ]
    load_first, load_second, add_first, store_first, add_second, store_second = operations
    for slot, load, add, store in (
        (first.var, load_first, add_first, store_first),
        (second.var, load_second, add_second, store_second),
    ):
        assert load.args[-1].same_as(slot)
        assert add.args[0].same_as(slot) and add.args[-1].same_as(slot)
        assert store.args[0].same_as(slot)

    namespace = {}
    exec(torch_codegen(lowered), namespace)  # noqa: S102
    source = torch.arange(2048, dtype=torch.float32).reshape(2, 1024)
    output = torch.full_like(source, -1)
    namespace[_software_kernel(lowered).name](source, output)
    torch.testing.assert_close(output, source + 1.0)


def test_software_preload_preserves_nonzero_base():
    # Keep the first 4096-byte tile live across both preloads so the ring cannot start at zero.
    program = pl.parse_program("""
@pl.program
class LiveTileBeforePreload:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, x: pl.Tensor[[3, 1024], pl.FP32],
               y: pl.Out[pl.Tensor[[3, 1024], pl.FP32]]) -> pl.Tensor[[3, 1024], pl.FP32]:
        live = pl.load(x, [2, 0], [1, 1024])
        for i in pl.pipeline(2, stage=3):
            value = pl.load(x, [i, 0], [1, 1024])
            y = pl.store(pl.add(value, 1.0), [i, 0], y)
        y = pl.store(live, [2, 0], y)
        return y
""")
    with passes.PassContext(
        [], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False, enable_software_pipeline=True
    ):
        placed = PassManager(OptimizationStrategy.Default).run_passes(program)
    _, first, second = _call_assignments(placed, "tile.load")
    assert [_constant(_placed_ref(load).byte_offset_) for load in (first, second)] == [4096, 8192]

    lowered = lower_placed_software_to_buffer(placed)
    (alloc,) = _call_assignments(lowered, "buffer.alloc_multi")
    assert _constant(_assigned_call(alloc).args[1]) == 4096
    native = codegen.PTOCodegen().generate(lowered, emit_tile_addr=True, emit_source_loc=False)
    (address,) = re.findall(r"pto\.alloc_multi_tile addr = (\S+)", native)
    assert f"{address} = arith.constant 4096 : i64" in native


def test_software_preload_keeps_public_tile_selection_and_short_fallback(placed_software_preload):
    short = lower_vec_add_to_software_tile(1)
    assert _software_kernel(short).ir_stage == ir.FunctionIRStage.Functional
    (load,) = _call_assignments(short, "tile.load")
    assert not _assigned_call(load).attrs.get("software_pipeline_slots")
    with passes.PassContext([], enable_buffer_ir=True):
        selected = passes.select_buffer_ir_functions()(placed_software_preload)
    assert _software_kernel(selected).attrs["buffer_ir_selected"] is False


def test_explicit_software_slot_lowering_refuses_a_steady_loop():
    with pytest.raises(ValueError, match="without a steady loop"):
        lower_placed_software_to_buffer(lower_vec_add_to_software_tile(3))


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.DSA_RP, passes.MemoryPlanner.PTOAS])
def test_explicit_software_preload_requires_pypto_placement(placed_software_preload, planner):
    # A custom pass pipeline must not reinterpret software slots under another planner.
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=True):
        with pytest.raises(ValueError, match="software pipeline slots require PYPTO placement"):
            passes.lower_tile_to_buffer()(placed_software_preload)


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("missing_load_marker", "forwarded from its drained binding"),
        ("missing_create_marker", "forwarded from its drained binding"),
        ("early_create", "must name a slot preloaded by the same allocation"),
        ("wrong_allocation", "template must match the assigned allocation and slot"),
        ("wrong_slot", "template must match the assigned allocation and slot"),
        ("shifted_slot", "template must match the assigned allocation and slot"),
        ("wrong_operator", "markers must bind a slot through tile.load or tile.create"),
    ],
)
def test_explicit_software_slot_lowering_requires_matching_markers(placed_software_preload, defect, message):
    placed = placed_software_preload
    kernel = _software_kernel(placed)
    op = {
        "missing_load_marker": "tile.load",
        "wrong_operator": "tile.adds",
    }.get(defect, "tile.create")
    target = _call_assignments(placed, op)[0]
    call = _assigned_call(target)
    attrs, result_type = dict(call.attrs), call.type
    if defect.startswith("missing"):
        del attrs["software_pipeline_slots"]
    elif defect == "wrong_operator":
        attrs["software_pipeline_slots"] = True
    elif defect in {"wrong_allocation", "wrong_slot", "shifted_slot"}:
        assert isinstance(result_type, ir.TileType) and result_type.memref is not None
        memref = result_type.memref
        base = ir.Var("other_family", ir.PtrType(), SPAN) if defect == "wrong_allocation" else memref.base_
        index = integer(1) if defect == "wrong_slot" else memref.slot_index_
        offset = 32 if defect == "shifted_slot" else 0
        template = ir.MemRef(base, offset, 0, SPAN, is_pinned=True, slots=3, slot=index)
        result_type = ir.TileType(
            result_type.shape, result_type.dtype, template, result_type.tile_view, result_type.memory_space
        )
    replacement = ir.AssignStmt(
        target.var, ir.Call(call.op, call.args, call.kwargs, attrs, result_type, call.span), target.span
    )
    assert isinstance(kernel.body, ir.SeqStmts)
    body_statements: list[ir.Stmt] = [
        replacement if stmt.same_as(target) else stmt for stmt in kernel.body.stmts
    ]
    if defect == "early_create":
        second_load = _call_assignments(placed, "tile.load")[1]
        body_statements = [stmt for stmt in body_statements if not stmt.same_as(replacement)]
        position = next(i for i, stmt in enumerate(body_statements) if stmt.same_as(second_load))
        body_statements.insert(position, replacement)
    body = ir.SeqStmts(body_statements, kernel.body.span)
    altered = ir.Function(
        kernel.name,
        list(zip(kernel.params, kernel.param_directions, strict=True)),
        kernel.return_types,
        body,
        kernel.span,
        type=kernel.func_type,
        level=kernel.level,
        role=kernel.role,
        attrs=kernel.attrs,
    )
    with pytest.raises(ValueError, match=message):
        lower_placed_software_to_buffer(ir.Program([altered], placed.name, placed.span))


def test_rotating_tile_pipeline_preserves_one_allocation_and_lexical_selection():
    original = ir.serialize(SlottedCopy)
    with passes.PassContext([], enable_buffer_ir=True):
        lowered = buffer_recipe_pipeline().run(SlottedCopy)
    allocations = []
    selections = []
    loops = []
    for stmt in statements(lowered):
        if isinstance(stmt, ir.ForStmt):
            loops.append(stmt)
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call):
            if stmt.value.op.name == ir.get_op("buffer.alloc_multi").name:
                allocations.append(stmt)
            if stmt.value.op.name == ir.get_op("buffer.slot").name:
                selections.append(stmt)
    assert len(allocations) == 1
    group = allocations[0]
    assert isinstance(group.var.type, ir.MultiBufferType)
    assert group.var.type.slot_count == 3
    assert group.var.type.element_type.shape == [1, 32]
    assert len(group.value.args) == 2
    assert isinstance(group.value.args[1], ir.ConstInt)
    assert len(selections) == 2
    assert len(loops) == 1
    for selection in selections:
        assert selection.value.args[0].same_as(group.var)
        index = selection.value.args[1]
        assert isinstance(index, ir.FloorMod)
        assert index.left.same_as(loops[0].loop_var)
        assert isinstance(index.right, ir.ConstInt)
        assert index.right.value == 3
    assert ir.serialize(SlottedCopy) == original
    ir.assert_structural_equal(ir.deserialize(ir.serialize(lowered)), lowered, enable_auto_mapping=True)
    native = codegen.PTOCodegen().generate(lowered, emit_tile_addr=True, emit_source_loc=False)
    assert native.count("pto.alloc_multi_tile") == 1
    assert native.count("pto.multi_tile_get") == 2
    assert "count=3" in native


@pytest.mark.parametrize(
    "start,step,valid",
    # Each loop visits only its start. The first two final increments reach INT64_MAX.
    # The third reaches INT64_MAX + 1. In the first case, checking the skipped index 1
    # would incorrectly reject a safe step.
    [(0, (1 << 63) - 1, True), (1, (1 << 63) - 2, True), (1, (1 << 63) - 1, False)],
)
def test_direct_slot_requires_representable_final_increment(start, step, valid):
    element = ir.BufferType([1, 32], DataType.FP32, ir.MemorySpace.Vec)
    family = ir.MultiBufferType(element, 2)
    group = ir.Var("ring", family, SPAN)
    index = ir.Var("i", ir.ScalarType(DataType.INDEX), SPAN)
    slot = ir.Var("slot", element, SPAN)
    allocate = internal("buffer.alloc_multi", [ir.MakeTuple([], SPAN), integer(0)], family)
    select = ir.AssignStmt(slot, internal("buffer.slot", [group, index], element), SPAN)
    loop = ir.ForStmt(
        index, integer(start), integer(2), integer(step), [], ir.ControlFlowBody([select], [], SPAN), [], SPAN
    )
    kernel = ir.Function(
        "kernel",
        [],
        [],
        ir.SeqStmts([ir.AssignStmt(group, allocate, SPAN), loop], SPAN),
        SPAN,
        type=ir.FunctionType.InCore,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    program = ir.Program([kernel], "DirectSlot", SPAN)
    if valid:
        assert "pto.multi_tile_get" in codegen.PTOCodegen().generate(program, emit_tile_addr=True)
    else:
        with pytest.raises(ValueError, match="bounded constant or a canonical"):
            codegen.PTOCodegen().generate(program, emit_tile_addr=True)


@pytest.mark.parametrize("slots", [1, 2, 17, 1000000])
def test_multibuffer_operation_preserves_numerical_count_without_enumeration(slots):
    element = ir.BufferType([1, 32], DataType.FP32, ir.MemorySpace.Vec)
    multi = ir.MultiBufferType(element, slots)
    call = internal("buffer.alloc_multi", [ir.MakeTuple([], SPAN), integer(512)], multi)
    assert isinstance(call.type, ir.MultiBufferType)
    assert call.type.slot_count == slots
    group = ir.Var("ring", multi, SPAN)
    selected = internal("buffer.slot", [group, integer(slots - 1)], element)
    assert isinstance(selected.args[1], ir.ConstInt)
    assert selected.args[1].value == slots - 1


@pytest.mark.parametrize("index", [-1, 3])
def test_constant_slot_index_must_be_in_range(index):
    element = ir.BufferType([1, 32], DataType.FP32, ir.MemorySpace.Vec)
    group = ir.Var("ring", ir.MultiBufferType(element, 3), SPAN)
    with pytest.raises(ValueError, match="index must lie"):
        internal("buffer.slot", [group, integer(index)], element)


def test_slot_descriptor_and_metadata_cannot_change():
    element = ir.BufferType([1, 32], DataType.FP32, ir.MemorySpace.Vec)
    group = ir.Var("ring", ir.MultiBufferType(element, 3), SPAN)
    smaller = ir.BufferType([1, 16], DataType.FP32, ir.MemorySpace.Vec)
    with pytest.raises(ValueError, match="element descriptor"):
        internal("buffer.slot", [group, integer(0)], smaller)
    dynamic = ir.BufferType([1, 32], DataType.FP32, ir.MemorySpace.Vec, [1, -1])
    with pytest.raises(ValueError, match="static slot valid extents"):
        internal("buffer.alloc_multi", [ir.MakeTuple([integer(16)], SPAN)], ir.MultiBufferType(dynamic, 2))


def _slot_program(index, address=512, slots=3):
    element = ir.BufferType([1, 32], DataType.FP32, ir.MemorySpace.Vec)
    multi = ir.MultiBufferType(element, slots)
    group = ir.Var("ring", multi, SPAN)
    selected = ir.Var("selected", element, SPAN)
    allocation = ir.AssignStmt(
        group, internal("buffer.alloc_multi", [ir.MakeTuple([], SPAN), integer(address)], multi), SPAN
    )
    selection = ir.AssignStmt(selected, internal("buffer.slot", [group, index], element), SPAN)
    function = ir.Function(
        "kernel",
        [],
        [],
        ir.SeqStmts([allocation, selection], SPAN),
        SPAN,
        type=ir.FunctionType.InCore,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    return ir.Program([function], "Slot", SPAN)


def test_native_slot_group_uses_the_exact_placed_base():
    native = codegen.PTOCodegen().generate(_slot_program(integer(2)), emit_tile_addr=True)
    assert "512" in native
    assert "pto.alloc_multi_tile addr =" in native
    assert native.count("pto.multi_tile_get") == 1
    assert "count=3" in native


def test_native_slot_bound_remains_separate_from_ir_validity():
    program = _slot_program(integer(0), slots=17)
    with pytest.raises(ValueError, match="at most 16 slots"):
        codegen.PTOCodegen().generate(program, emit_tile_addr=True)


def test_allocation_rejects_slot_capacity_overflow():
    element = ir.BufferType([1, 32], DataType.FP32, ir.MemorySpace.Vec)
    multi = ir.MultiBufferType(element, 1 << 60)
    with pytest.raises(ValueError, match="representable uniform physical"):
        internal("buffer.alloc_multi", [ir.MakeTuple([], SPAN)], multi)


def test_native_single_slot_family_uses_ordinary_allocation():
    native = codegen.PTOCodegen().generate(_slot_program(integer(0), slots=1), emit_tile_addr=True)
    assert native.count("pto.alloc_tile") == 1
    assert "pto.alloc_multi_tile" not in native
    assert "pto.multi_tile_get" not in native


def test_nested_co_live_slots_preserve_downstream_refusal():
    element = ir.BufferType([1, 32], DataType.FP32, ir.MemorySpace.Vec)
    multi = ir.MultiBufferType(element, 2)
    group = ir.Var("ring", multi, SPAN)
    outer_index = ir.Var("i", ir.ScalarType(DataType.INDEX), SPAN)
    inner_index = ir.Var("j", ir.ScalarType(DataType.INDEX), SPAN)
    first = ir.Var("first", element, SPAN)
    second = ir.Var("second", element, SPAN)
    allocation = ir.AssignStmt(
        group, internal("buffer.alloc_multi", [ir.MakeTuple([], SPAN), integer(0)], multi), SPAN
    )
    # A slot selected in the ancestor body can remain live when the inner body
    # selects another. Checking only the innermost loop misses this case.
    select_first = ir.AssignStmt(first, internal("buffer.slot", [group, integer(0)], element), SPAN)
    select_second = ir.AssignStmt(second, internal("buffer.slot", [group, integer(1)], element), SPAN)
    inner_body = ir.ControlFlowBody([select_second], [], SPAN)
    inner = ir.ForStmt(inner_index, integer(0), integer(2), integer(1), [], inner_body, [], SPAN)
    outer = ir.ForStmt(
        outer_index,
        integer(0),
        integer(2),
        integer(1),
        [],
        ir.ControlFlowBody([select_first, inner], [], SPAN),
        [],
        SPAN,
    )
    function = ir.Function(
        "kernel",
        [],
        [],
        ir.SeqStmts([allocation, outer], SPAN),
        SPAN,
        type=ir.FunctionType.InCore,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    with pytest.raises(ValueError, match="distinct co-live loop slots"):
        codegen.PTOCodegen().generate(ir.Program([function], "NestedSlots", SPAN), emit_tile_addr=True)


def test_native_slot_stride_padding_is_not_silently_changed():
    # Buffer slots are tightly packed in this initial contract. Native Vec slots
    # round 16-byte elements to 32 bytes, so exporting this descriptor would move
    # slot 1 to a different address from the modeled one.
    element = ir.BufferType([1, 4], DataType.FP32, ir.MemorySpace.Vec)
    multi = ir.MultiBufferType(element, 2)
    group = ir.Var("ring", multi, SPAN)
    allocation = ir.AssignStmt(
        group, internal("buffer.alloc_multi", [ir.MakeTuple([], SPAN), integer(0)], multi), SPAN
    )
    function = ir.Function(
        "kernel",
        [],
        [],
        allocation,
        SPAN,
        type=ir.FunctionType.InCore,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    with pytest.raises(ValueError, match="native-aligned physical slot stride"):
        codegen.PTOCodegen().generate(ir.Program([function], "UnalignedSlot", SPAN), emit_tile_addr=True)


def test_native_slot_base_alignment_requires_evidence():
    with pytest.raises(ValueError, match="native-aligned allocation base"):
        codegen.PTOCodegen().generate(_slot_program(integer(0), address=1), emit_tile_addr=True)


@pytest.mark.parametrize(
    "planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP, passes.MemoryPlanner.PTOAS]
)
def test_default_pipeline_emits_and_executes_rotating_slots(tmp_path, planner):
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=True):
        lowered = PassManager(OptimizationStrategy.Default).run_passes(SlottedCopy)
    kernel = lowered.get_function("kernel")
    assert kernel is not None and kernel.ir_stage == ir.FunctionIRStage.Buffer
    namespace = {}
    exec(torch_codegen(lowered), namespace)  # noqa: S102
    source = torch.arange(256, dtype=torch.float32).reshape(8, 32)
    output = torch.full_like(source, -1)
    namespace["kernel"](source, output)
    torch.testing.assert_close(output, source)

    addressed = planner != passes.MemoryPlanner.PTOAS
    native = codegen.PTOCodegen().generate(lowered, emit_tile_addr=addressed, emit_source_loc=False)
    (allocation,) = (line for line in native.splitlines() if " = pto.alloc_multi_tile" in line)
    assert (" addr = " in allocation) == addressed
    assert "count=3" in allocation
    assert "arith.remui" in native
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")
    pto = tmp_path / "rotating-buffer.pto"
    cpp = tmp_path / "rotating-buffer.cpp"
    pto.write_text(native)
    _run_ptoas(
        str(pto),
        str(cpp),
        [
            "--pto-level=level3" if addressed else "--pto-level=level2",
            "--pto-arch=a2",
            "--enable-insert-sync",
        ],
    )
    assert cpp.is_file()


@pytest.mark.parametrize("ordinary_first", [False, True], ids=["ring-first", "ordinary-first"])
@pytest.mark.parametrize(
    "planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP, passes.MemoryPlanner.PTOAS]
)
def test_equal_size_temporary_preserves_slot_allocation(planner, ordinary_first):
    # Each allocation needs 384 bytes. Both orders give the packer disjoint
    # lifetimes and equal sizes, but the declared slot family owns its root.
    ordinary = """        temp = pl.load(source, [0, 0], [3, 32])
        out = pl.store(temp, [6, 0], out)"""
    program = pl.parse(f"""
@pl.program
class EqualSize:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, source: pl.Tensor[[6, 32], pl.FP32],
               out: pl.Out[pl.Tensor[[9, 32], pl.FP32]]) -> pl.Tensor[[9, 32], pl.FP32]:
{ordinary if ordinary_first else ""}
        for i in pl.range(6):
            tile: pl.Tile[[1, 32], pl.FP32, pl.MemRef("ring", slots=3)[i % 3], pl.Mem.Vec] = pl.load(
                source, [i, 0], [1, 32])
            out = pl.store(tile, [i, 0], out)
{ordinary if not ordinary_first else ""}
        return out
""")
    assert isinstance(program, ir.Program)
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=True):
        lowered = PassManager(OptimizationStrategy.Default).run_passes(program)
    kernel = lowered.get_function("kernel")
    assert kernel is not None and kernel.ir_stage == ir.FunctionIRStage.Buffer
    native = codegen.PTOCodegen().generate(lowered, emit_tile_addr=planner != passes.MemoryPlanner.PTOAS)
    assert native.count(" = pto.alloc_multi_tile") == 1
    assert native.count(" = pto.alloc_tile") == 1

    source = torch.arange(192, dtype=torch.float32).reshape(6, 32)
    output = torch.full((9, 32), -1.0)
    namespace = {}
    exec(torch_codegen(lowered), namespace)  # noqa: S102
    namespace["kernel"](source, output)
    torch.testing.assert_close(output, torch.cat([source, source[:3]]))


@pytest.mark.parametrize(
    "planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP, passes.MemoryPlanner.PTOAS]
)
@pytest.mark.parametrize("rows", [13, 16])
def test_ring_placement_after_live_tile(planner, rows):
    # A 416-byte live allocation can leave the ring at address 416. With 512
    # bytes every placement order preserves the native 128-byte alignment.
    program = pl.parse_program(f"""
@pl.program
class LiveTileBeforeRing:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[8, 32], pl.FP32], b: pl.Tensor[[{rows}, 8], pl.FP32],
               out: pl.Out[pl.Tensor[[8, 32], pl.FP32]], out_b: pl.Out[pl.Tensor[[{rows}, 8], pl.FP32]]):
        live = pl.load(b, [0, 0], [{rows}, 8])
        for i in pl.range(8):
            value: pl.Tile[[1, 32], pl.FP32, pl.MemRef("ring", slots=3)[i % 3], pl.Mem.Vec] = (
                pl.load(a, [i, 0], [1, 32]))
            out = pl.store(value, [i, 0], out)
        out_b = pl.store(live, [0, 0], out_b)
""")
    addressed = planner != passes.MemoryPlanner.PTOAS
    tile_native = None
    for enabled in (False, True):
        with passes.PassContext([], memory_planner=planner, enable_buffer_ir=enabled):
            lowered = PassManager(OptimizationStrategy.Default).run_passes(program)
        kernel = lowered.get_function("kernel")
        assert kernel is not None
        expected_buffer = enabled and (rows == 16 or not addressed)
        assert (kernel.ir_stage == ir.FunctionIRStage.Buffer) == expected_buffer
        native = codegen.PTOCodegen().generate(lowered, emit_tile_addr=addressed, emit_source_loc=False)
        if expected_buffer:
            assert native.count(" = pto.alloc_multi_tile") == 1
        elif enabled:
            assert native == tile_native
        else:
            tile_native = native


def test_addressless_accumulator_ring_is_allocated_before_loop():
    program = pl.parse_program("""
@pl.program
class RotatingAccumulator:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[32, 32], pl.FP32], b: pl.Tensor[[32, 96], pl.FP32],
               out: pl.Out[pl.Tensor[[32, 96], pl.FP32]]) -> pl.Tensor[[32, 96], pl.FP32]:
        left = pl.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        for i in pl.range(3):
            right = pl.load(b, [0, i * 32], [32, 32], target_memory=pl.Mem.Mat)
            acc: pl.Tile[[32, 32], pl.FP32, pl.MemRef("acc", slots=2)[i % 2], pl.Mem.Acc] = pl.tile.matmul(
                left, right)
            out = pl.store(acc, [0, i * 32], out)
        return out
""")
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PTOAS, enable_buffer_ir=True):
        lowered = PassManager(OptimizationStrategy.Default).run_passes(program)
    kernel = lowered.get_function("kernel")
    assert kernel is not None and kernel.ir_stage == ir.FunctionIRStage.Buffer
    native = codegen.PTOCodegen().generate(lowered, emit_tile_addr=False, emit_source_loc=False)
    assert native.count(" = pto.alloc_multi_tile") == 1
    assert (
        native.index(" = pto.alloc_multi_tile") < native.index("scf.for") < native.index("pto.multi_tile_get")
    )


@pl.program
class TwoLiveSlots:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self, source: pl.Tensor[[2, 32], pl.FP32], output: pl.Out[pl.Tensor[[1, 32], pl.FP32]]
    ) -> pl.Tensor[[1, 32], pl.FP32]:
        first: pl.Tile[[1, 32], pl.FP32, VIEW_RING[0], pl.Mem.Vec] = pl.load(source, [0, 0], [1, 32])
        second: pl.Tile[[1, 32], pl.FP32, VIEW_RING[1], pl.Mem.Vec] = pl.load(source, [1, 0], [1, 32])
        return pl.store(pl.sub(first, second), [0, 0], output)


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
def test_two_slots_retain_distinct_payloads(planner):
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=True):
        lowered = PassManager(OptimizationStrategy.Default).run_passes(TwoLiveSlots)
    kernel = lowered.get_function("kernel")
    assert kernel is not None and kernel.ir_stage == ir.FunctionIRStage.Buffer
    namespace = {}
    exec(torch_codegen(lowered), namespace)  # noqa: S102
    source = torch.arange(64, dtype=torch.float32).reshape(2, 32)
    output = torch.zeros_like(source[:1])
    namespace["kernel"](source, output)
    torch.testing.assert_close(output, source[:1] - source[1:])


@pl.program
class PartialSlotView:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        source: pl.Tensor[[2, 32], pl.FP32],
        output: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
    ) -> pl.Tensor[[1, 32], pl.FP32]:
        tile: pl.Tile[[2, 32], pl.FP32, VIEW_RING[0], pl.Mem.Vec] = pl.load(source, [0, 0], [2, 32])
        part = pl.slice(tile, [1, 32], [1, 0])
        return pl.store(part, [0, 0], output)


def test_ordinary_selection_retains_tile_when_slot_export_is_unqualified():
    with passes.PassContext([], enable_buffer_ir=True):
        prefix = passes.PassPipeline()
        for transform in PassManager(OptimizationStrategy.Default).passes:
            prefix.add_pass(transform)
            if transform.get_name() == "SelectBufferIRFunctions":
                break
        selected = prefix.run(PartialSlotView)
    functions = [
        function for function in selected.functions.values() if "buffer_ir_selected" in function.attrs
    ]
    assert functions
    assert all(function.attrs["buffer_ir_selected"] is False for function in functions)


@pytest.mark.parametrize("proved_zero", [False, True])
@pytest.mark.parametrize("template_count, template_offset", [(1, 0), (2, 0), (1, 1)])
def test_resolved_singleton_selection_needs_the_same_index_proof_as_emission(
    proved_zero, template_count, template_offset
):
    # The public parser intentionally disallows subscripting a one-slot MemRef.
    # Exercise the resolved IR contract directly: serializers/IR producers can
    # carry explicit singleton selection metadata independently of that syntax.
    tensor = ir.TensorType([1, 32], DataType.FP32)
    source = ir.Var("source", tensor, SPAN)
    output = ir.Var("output", tensor, SPAN)
    parameter = ir.Var("selected", ir.ScalarType(DataType.INDEX), SPAN)
    index = integer(0) if proved_zero else parameter
    base = ir.Var("ring", ir.PtrType(), SPAN)
    offset = integer(0) if proved_zero else ir.Mul(index, integer(128), DataType.INDEX, SPAN)
    memory = ir.MemRef(base, offset, 128, SPAN, slots=1, slot=index)
    descriptor = ir.TileType([1, 32], DataType.FP32, memory, memory_space=ir.MemorySpace.Vec)
    tile = ir.Var("tile", descriptor, SPAN)
    result = ir.Var("result", tensor, SPAN)
    zeros = ir.MakeTuple([integer(0), integer(0)], SPAN)
    shape = ir.MakeTuple([integer(1), integer(32)], SPAN)
    allocation = ir.Call(ir.Op("tile.alloc"), [integer(0), integer(128)], {}, None, ir.PtrType(), SPAN)
    # InitMemRef resolves the assigned TileType while leaving this operation
    # result template unresolved. A mismatched family cannot borrow its proof.
    template_memory = ir.MemRef(
        base, template_offset, 0, SPAN, is_pinned=True, slots=template_count, slot=index
    )
    template = ir.TileType([1, 32], DataType.FP32, template_memory, memory_space=ir.MemorySpace.Vec)
    load = ir.Call(ir.Op("tile.load"), [source, zeros, shape], {}, None, template, SPAN)
    store = ir.Call(ir.Op("tile.store"), [tile, zeros, output], {}, None, tensor, SPAN)
    body = ir.SeqStmts(
        [
            ir.AssignStmt(base, allocation, SPAN),
            ir.AssignStmt(tile, load, SPAN),
            ir.AssignStmt(result, store, SPAN),
            ir.ReturnStmt([result], SPAN),
        ],
        SPAN,
    )
    function = ir.Function(
        "kernel",
        [source, (output, ir.ParamDirection.Out), parameter],
        [tensor],
        body,
        SPAN,
        type=ir.FunctionType.InCore,
    )
    with passes.PassContext([], enable_buffer_ir=True):
        selected = passes.select_buffer_ir_functions()(ir.Program([function], "Singleton", SPAN))
    selected_function = selected.get_function("kernel")
    assert selected_function is not None
    assert selected_function.attrs["buffer_ir_selected"] is (
        proved_zero and template_count == 1 and template_offset == 0
    )


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    raise SystemExit(pytest.main([__file__, "-v"]))
