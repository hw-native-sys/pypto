# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Explicit device-buffer representation and original registered-call contracts."""

import pytest
from pypto import DataType, ir, passes

SPAN = ir.Span.unknown()


def _buffer_type(rows=16):
    return ir.BufferType([rows, 32], DataType.FP32, ir.MemorySpace.Vec)


def _var(name, type_=None):
    return ir.Var(name, type_ if type_ is not None else _buffer_type(), SPAN)


def _int(value):
    return ir.ConstInt(value, DataType.INDEX, SPAN)


def _call(name, args, type_=None, kwargs=None, attrs=None):
    # Construct directly to test stored types and malformed calls that bypass
    # registry creation. The verifier must not repair these by recreating them.
    return ir.Call(
        ir.Op(name), args, kwargs or {}, attrs, type_ if type_ is not None else ir.VoidType(), SPAN
    )


def _program(body=None, params=(), returns=(), func_type=ir.FunctionType.InCore, attrs=None):
    function = ir.Function(
        "kernel",
        list(params),
        list(returns),
        body if body is not None else ir.ReturnStmt(SPAN),
        SPAN,
        type=func_type,
        attrs=attrs,
    )
    return ir.Program([function], "Buffers", SPAN)


def _allocation(type_):
    return _call("buffer.alloc", [ir.MakeTuple([], SPAN)], type_)


def _verify(program):
    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.BufferIR)
    return passes.PropertyVerifierRegistry.verify(props, program)


def _assert_error(program, message, rule="BufferIR"):
    diagnostics = _verify(program)
    assert any(d.rule_name == rule and message in d.message for d in diagnostics), [
        (d.rule_name, d.message) for d in diagnostics
    ]


@pytest.mark.parametrize("func_type", [ir.FunctionType.InCore, ir.FunctionType.AIC, ir.FunctionType.AIV])
def test_incoming_buffers_and_explicit_writes_are_valid(func_type):
    source, destination = _var("source"), _var("destination")
    call = _call("buffer.copy", [source, destination])
    assert _verify(_program(ir.EvalStmt(call, SPAN), [source, destination], func_type=func_type)) == []


def test_explicit_allocation_defines_a_buffer():
    destination = _var("destination")
    allocation = _allocation(destination.type)
    assert _verify(_program(ir.AssignStmt(destination, allocation, SPAN))) == []


def _receive_setup(
    reserve,
    *,
    pipe=1,
    slots=2,
    local_slots: int | None = 2,
    slot_size=2048,
    cube=False,
    mask=None,
    copy_address=False,
) -> list[ir.Stmt]:
    address = _var(f"address_{pipe}", ir.ScalarType(DataType.INT32))
    addr = _call("buffer.peer_reserve_addr", [reserve], address.type)
    zero = ir.ConstInt(0, DataType.INT32, SPAN)
    assignments: list[ir.Stmt] = [ir.AssignStmt(address, addr, SPAN)]
    if copy_address:
        alias = _var("alias", address.type)
        assignments.append(ir.AssignStmt(alias, address, SPAN))
        address = alias
    init = _call(
        "system.aic_initialize_pipe" if cube else "system.aiv_initialize_pipe",
        [zero, address] if cube else [address, zero],
        kwargs={
            "dir_mask": (2 if cube else 1) if mask is None else mask,
            "slot_size": slot_size,
            "slot_num": slots,
            **({"local_slot_num": local_slots} if local_slots is not None else {}),
            "id": pipe,
        },
    )
    return [*assignments, ir.EvalStmt(init, SPAN)]


@pytest.mark.parametrize(
    "case,diagnostic",
    [
        ("balanced", None),
        ("alias_before_release", None),
        ("alias_after_release", "used after release"),
        ("direct_after_release", "used after release"),
        ("release_view", "oldest outstanding pop"),
        ("wrong_pipe", "oldest outstanding pop"),
        ("reverse_release", "oldest outstanding pop"),
        ("double_release", "used after release"),
        ("missing_release", "missing its release"),
        ("foreign_reserve", "declared reserve"),
        ("use_reserve_as_payload", "only supply an initializer address"),
    ],
)
def test_peer_fifo_borrow_lifetime(case, diagnostic):
    reserve_type = ir.BufferType([4096], DataType.UINT8, ir.MemorySpace.Vec, fractal=1)
    reserve = _var("reserve", reserve_type)
    first, second, view = _var("first"), _var("second"), _var("view")
    extents = ir.MakeTuple([_int(16), _int(32)], SPAN)

    def use(value):
        return ir.EvalStmt(_call("buffer.peer_push", [value, extents], kwargs={"id": 2}), SPAN)

    declaration = _call("buffer.peer_reserve", [], reserve_type, {"size": 4096, "base": 0, "name": "rx"})
    statements: list[ir.Stmt] = (
        [ir.AssignStmt(reserve, declaration, SPAN)] if case != "foreign_reserve" else []
    )
    if case != "foreign_reserve":
        statements.extend(_receive_setup(reserve))
    statements.append(_peer_pop(first, reserve))
    if case in {"alias_before_release", "alias_after_release", "release_view"}:
        statements.append(ir.AssignStmt(view, _call("buffer.reshape", [first], view.type), SPAN))
    if case == "use_reserve_as_payload":
        statements.append(ir.EvalStmt(_call("buffer.copy", [reserve, reserve]), SPAN))
    if case in {"balanced", "reverse_release"}:
        statements.append(_peer_pop(second, reserve))
    if case == "alias_before_release":
        statements.append(use(view))
    if case == "reverse_release":
        statements.append(_peer_free(second))
    if case != "missing_release":
        statements.append(
            _peer_free(view if case == "release_view" else first, 0 if case == "wrong_pipe" else 1)
        )
    if case == "balanced":
        statements.append(_peer_free(second))
    if case == "alias_after_release":
        statements.append(use(view))
    if case == "direct_after_release":
        statements.append(use(first))
    if case == "double_release":
        statements.append(_peer_free(first))
    program = _program(ir.SeqStmts(statements, SPAN), [reserve] if case == "foreign_reserve" else [])
    if diagnostic:
        _assert_error(program, diagnostic)
    else:
        assert _verify(program) == []


def _peer_reserve(name="rx", size=4096, base=0, space=ir.MemorySpace.Vec):
    desc = ir.BufferType([size], DataType.UINT8, space, fractal=1)
    var = _var(name, desc)
    call = _call("buffer.peer_reserve", [], desc, {"name": name, "size": size, "base": base})
    return var, ir.AssignStmt(var, call, SPAN)


def _peer_pop(var, reserve, pipe=1):
    extents = ir.MakeTuple([_int(16), _int(32)], SPAN)
    call = _call("buffer.peer_pop", [reserve, extents], var.type, {"id": pipe})
    return ir.AssignStmt(var, call, SPAN)


def _peer_free(var, pipe=1):
    return ir.EvalStmt(_call("buffer.peer_free", [var], kwargs={"id": pipe, "split": 0}), SPAN)


@pytest.mark.parametrize("depth,free_first,valid", [(1, False, False), (1, True, True), (2, False, True)])
def test_peer_fifo_live_slots(depth, free_first, valid):
    reserve, declaration = _peer_reserve(size=2048 * depth)
    first, second = _var("first"), _var("second")
    stmts: list[ir.Stmt] = [
        declaration,
        *_receive_setup(reserve, local_slots=depth),
        _peer_pop(first, reserve),
    ]
    if free_first:
        stmts.extend([_peer_free(first), _peer_pop(second, reserve)])
    else:
        stmts.extend([_peer_pop(second, reserve), _peer_free(first)])
    stmts.append(_peer_free(second))
    program = _program(ir.SeqStmts(stmts, SPAN))
    if valid:
        assert _verify(program) == []
    else:
        _assert_error(program, "overwrite an outstanding borrow")


@pytest.mark.parametrize(
    "size,slot_bytes,diagnostic",
    [
        (2048, 2048, "enough local reserve storage"),
        (4096, 1024, "initialized slot size"),
    ],
)
def test_peer_fifo_geometry_must_fit(size, slot_bytes, diagnostic):
    reserve, declaration = _peer_reserve(size=size)
    payload = _var("payload")
    stmts = ir.SeqStmts(
        [
            declaration,
            *_receive_setup(reserve, slot_size=slot_bytes),
            _peer_pop(payload, reserve),
            _peer_free(payload),
        ],
        SPAN,
    )
    _assert_error(_program(stmts), diagnostic)


@pytest.mark.parametrize("setup_kind", ["missing", "conditional", "wrong_reserve"])
def test_peer_fifo_pop_requires_dominating_reserve_binding(setup_kind):
    reserve, declaration = _peer_reserve()
    other, declare_other = _peer_reserve("other", base=4096)
    payload = _var("payload")
    stmts: list[ir.Stmt] = [declaration, declare_other]
    if setup_kind == "conditional":
        stmts.append(
            ir.IfStmt(
                ir.ConstBool(True, SPAN),
                ir.ControlFlowBody(_receive_setup(reserve), [], SPAN),
                ir.ControlFlowBody(SPAN),
                [],
                SPAN,
            )
        )
    elif setup_kind == "wrong_reserve":
        stmts.extend(_receive_setup(other))
    stmts.extend([_peer_pop(payload, reserve), _peer_free(payload)])
    _assert_error(_program(ir.SeqStmts(stmts, SPAN)), "dominating receive initializer")


@pytest.mark.parametrize(
    "first_base,base,disjoint", [(0, 1024, False), (0, 4096, True), (-1, -1, True), (-1, 4096, False)]
)
def test_peer_fifo_concurrent_pipe_storage(first_base, base, disjoint):
    reserve, declaration = _peer_reserve(base=first_base)
    other, declare_other = _peer_reserve("other", base=base)
    first, second = _var("first"), _var("second")
    stmts = ir.SeqStmts(
        [
            declaration,
            declare_other,
            *_receive_setup(reserve),
            *_receive_setup(other, pipe=2),
            _peer_pop(first, reserve),
            _peer_pop(second, other, 2),
            _peer_free(second, 2),
            _peer_free(first),
        ],
        SPAN,
    )
    if disjoint:
        assert _verify(_program(stmts)) == []
    else:
        _assert_error(_program(stmts), "overlaps another pipe")


@pytest.mark.parametrize("mask,valid", [(1, True), (3, True), (5, False), (2, False)])
def test_peer_fifo_receive_mask_and_address_copy(mask, valid):
    reserve, declaration = _peer_reserve()
    payload = _var("payload")
    stmts = [
        declaration,
        *_receive_setup(reserve, mask=mask, copy_address=True),
        _peer_pop(payload, reserve),
        _peer_free(payload),
    ]
    program = _program(ir.SeqStmts(stmts, SPAN), func_type=ir.FunctionType.AIV)
    if valid:
        assert _verify(program) == []
    else:
        _assert_error(program, "dominating receive initializer")


@pytest.mark.parametrize("cube,mask", [(False, 1), (False, 3), (True, 2), (True, 3)])
@pytest.mark.parametrize("both_operands", [False, True])
def test_peer_fifo_local_reserve_cannot_occupy_peer_operand(cube, mask, both_operands):
    reserve, declaration = _peer_reserve(space=ir.MemorySpace.Mat if cube else ir.MemorySpace.Vec)
    address = _var("address", ir.ScalarType(DataType.INT32))
    bind = ir.AssignStmt(address, _call("buffer.peer_reserve_addr", [reserve], address.type), SPAN)
    receive = address if both_operands else ir.ConstInt(0, DataType.INT32, SPAN)
    init = _call(
        "system.aic_initialize_pipe" if cube else "system.aiv_initialize_pipe",
        [address, receive] if cube else [receive, address],
        kwargs={"dir_mask": mask, "slot_size": 2048, "slot_num": 2},
    )
    body = ir.SeqStmts([declaration, bind, ir.EvalStmt(init, SPAN)], SPAN)
    program = _program(body, func_type=ir.FunctionType.AIC if cube else ir.FunctionType.AIV)
    _assert_error(program, "local reserve address cannot be used in the peer operand")


@pytest.mark.parametrize("cube,func_type", [(True, ir.FunctionType.AIV), (False, ir.FunctionType.AIC)])
def test_peer_fifo_initializer_core_side(cube, func_type):
    reserve, declaration = _peer_reserve(space=ir.MemorySpace.Mat if cube else ir.MemorySpace.Vec)
    body = ir.SeqStmts([declaration, *_receive_setup(reserve, cube=cube)], SPAN)
    _assert_error(_program(body, func_type=func_type), "enclosing core side")


@pytest.mark.parametrize("same_slot", [False, True])
def test_peer_fifo_copy_between_live_borrows(same_slot):
    reserve, declaration = _peer_reserve()
    first, second, view = _var("first"), _var("second"), _var("view")
    stmts = [
        declaration,
        *_receive_setup(reserve),
        _peer_pop(first, reserve),
        _peer_pop(second, reserve),
        ir.AssignStmt(view, _call("buffer.reshape", [first], view.type), SPAN),
        ir.EvalStmt(_call("buffer.copy", [view, first if same_slot else second]), SPAN),
        _peer_free(first),
        _peer_free(second),
    ]
    program = _program(ir.SeqStmts(stmts, SPAN))
    if same_slot:
        _assert_error(program, "rejects partially overlapping")
    else:
        assert _verify(program) == []


def test_peer_fifo_cube_receive_uses_second_operand_and_implicit_local_depth():
    reserve, declaration = _peer_reserve(space=ir.MemorySpace.Mat)
    desc = ir.BufferType([16, 32], DataType.FP32, ir.MemorySpace.Mat)
    first, second = _var("first", desc), _var("second", desc)
    stmts = ir.SeqStmts(
        [
            declaration,
            *_receive_setup(reserve, local_slots=None, cube=True),
            _peer_pop(first, reserve),
            _peer_pop(second, reserve),
            _peer_free(first),
            _peer_free(second),
        ],
        SPAN,
    )
    assert _verify(_program(stmts, func_type=ir.FunctionType.AIC)) == []


def test_peer_fifo_borrow_spans_nested_statement_sequence():
    reserve, declaration = _peer_reserve()
    payload = _var("payload")
    extents = ir.MakeTuple([_int(16), _int(32)], SPAN)
    use = ir.EvalStmt(_call("buffer.peer_push", [payload, extents], kwargs={"id": 2}), SPAN)
    stmts = ir.SeqStmts(
        [
            declaration,
            *_receive_setup(reserve),
            _peer_pop(payload, reserve),
            ir.SeqStmts([use], SPAN),
            _peer_free(payload),
        ],
        SPAN,
    )
    assert _verify(_program(stmts)) == []


def test_peer_fifo_effects_identify_the_borrowed_storage():
    result = ir.get_op_buffer_result_spec("buffer.peer_pop")
    assert result.behavior == ir.BufferResultBehavior.Borrow
    assert result.alias_arg == 0
    for name, data_access in (
        ("buffer.peer_push", ir.BufferAccess.Read),
        ("buffer.peer_pop", ir.BufferAccess.Write),
        ("buffer.peer_free", ir.BufferAccess.None_),
    ):
        effect = ir.get_op_buffer_arg_effect(name, 0)
        assert effect.data == data_access
        assert effect.metadata == ir.BufferAccess.Read


def test_peer_fifo_branches_cannot_release_each_others_borrows():
    reserve_type = ir.BufferType([4096], DataType.UINT8, ir.MemorySpace.Vec, fractal=1)
    reserve = _var("reserve", reserve_type)
    payload = _var("payload")
    declaration = _call("buffer.peer_reserve", [], reserve_type, {"size": 4096, "name": "rx"})
    extents = ir.MakeTuple([_int(16), _int(32)], SPAN)
    receive = ir.AssignStmt(payload, _call("buffer.peer_pop", [reserve, extents], payload.type), SPAN)
    release = ir.EvalStmt(_call("buffer.peer_free", [payload], kwargs={"split": 0}), SPAN)
    branch = ir.IfStmt(
        ir.ConstBool(True, SPAN),
        ir.ControlFlowBody([receive], [], SPAN),
        ir.ControlFlowBody([release], [], SPAN),
        [],
        SPAN,
    )
    _assert_error(
        _program(
            ir.SeqStmts(
                [ir.AssignStmt(reserve, declaration, SPAN), *_receive_setup(reserve, pipe=0), branch], SPAN
            )
        ),
        "borrow escapes the then body",
    )


def test_peer_fifo_reserve_binding_preserves_declared_capacity():
    full = ir.BufferType([4096], DataType.UINT8, ir.MemorySpace.Vec, fractal=1)
    small = ir.BufferType([64], DataType.UINT8, ir.MemorySpace.Vec, fractal=1)
    reserve = _var("reserve", full)
    declaration = _call("buffer.peer_reserve", [], small, {"size": 64, "name": "rx"})
    _assert_error(_program(ir.AssignStmt(reserve, declaration, SPAN)), "retain its byte descriptor")


@pytest.mark.parametrize(
    "selector, destination_address, overlaps",
    [(0, 128, False), (1, 128, True), (None, 256, True), (None, 384, False)],
)
def test_slot_windows_cover_every_possible_placed_address(selector, destination_address, overlaps):
    element = ir.BufferType([1, 32], DataType.FP32, ir.MemorySpace.Vec)
    group = _var("group", ir.MultiBufferType(element, 3))
    source = _var("source", element)
    destination = _var("destination", element)
    index = _var("index", ir.ScalarType(DataType.INDEX)) if selector is None else _int(selector)
    valid = ir.MakeTuple([], SPAN)
    body = ir.SeqStmts(
        [
            ir.AssignStmt(group, _call("buffer.alloc_multi", [valid, _int(0)], group.type), SPAN),
            ir.AssignStmt(source, _call("buffer.slot", [group, index], element), SPAN),
            ir.AssignStmt(
                destination, _call("buffer.alloc", [valid, _int(destination_address)], element), SPAN
            ),
            ir.EvalStmt(_call("buffer.recip", [source, destination]), SPAN),
        ],
        SPAN,
    )
    program = _program(body, [index] if selector is None else [])
    if overlaps:
        _assert_error(program, "requires disjoint")
    else:
        assert _verify(program) == []


@pytest.mark.parametrize("nested", [False, True])
def test_incoming_buffer_parameter_cannot_be_redefined(nested):
    incoming = _var("incoming", ir.TupleType([_buffer_type()]) if nested else _buffer_type())
    params = [incoming]
    if nested:
        outer = _var("outer", ir.TupleType([incoming.type]))
        params.append(outer)
        value = ir.TupleGetItemExpr(outer, 0, SPAN)
    else:
        value = _allocation(incoming.type)
    _assert_error(
        _program(ir.AssignStmt(incoming, value, SPAN), params),
        "Incoming buffer parameter 'incoming' cannot be redefined",
    )


def test_allocation_cannot_be_discarded_as_eval():
    _assert_error(_program(ir.EvalStmt(_allocation(_buffer_type()), SPAN)), "require a direct AssignStmt")


def test_nested_allocation_must_first_define_an_ssa_handle():
    destination = _var("destination")
    call = _call("buffer.copy", [_allocation(destination.type), destination])
    _assert_error(_program(ir.EvalStmt(call, SPAN), [destination]), "require a direct AssignStmt")


def test_nested_buffer_write_must_be_a_direct_eval():
    source = _var("source")
    # Give this malformed stored call a value type so construction accepts it
    # in an attribute. The verifier must use the registered zero-result contract
    # to require a direct EvalStmt, independently of the stored result type.
    write = _call("buffer.copy", [source, source], ir.ScalarType(DataType.INDEX))
    wrapper = _call("scalar_helper", [], ir.ScalarType(DataType.INDEX), attrs={"hidden_write": write})
    _assert_error(_program(ir.EvalStmt(wrapper, SPAN), [source]), "require a direct EvalStmt")


def test_nested_tuple_parameter_projection_is_valid():
    incoming = _var("incoming", ir.TupleType([ir.TupleType([_buffer_type()]), ir.ScalarType(DataType.INDEX)]))
    inner = _var("inner", ir.TupleType([_buffer_type()]))
    buffer = _var("buffer")
    body = ir.SeqStmts(
        [
            ir.AssignStmt(inner, ir.TupleGetItemExpr(incoming, 0, SPAN), SPAN),
            ir.AssignStmt(buffer, ir.TupleGetItemExpr(inner, 0, SPAN), SPAN),
            ir.EvalStmt(_call("buffer.mul", [buffer, buffer, buffer]), SPAN),
        ],
        SPAN,
    )
    assert _verify(_program(body, [incoming])) == []


def test_gm_tensor_memref_metadata_remains_valid():
    memref = ir.MemRef(_var("gm_base", ir.PtrType()), 0, 2048, SPAN)
    tensor = _var("tensor", ir.TensorType([16, 32], DataType.FP32, memref))
    assert _verify(_program(ir.ReturnStmt([tensor], SPAN), [tensor], [tensor.type])) == []


@pytest.mark.parametrize("tensor_type", [ir.TensorType, ir.DistributedTensorType])
@pytest.mark.parametrize("field", ["shape", "valid_shape", "stride"])
def test_tensor_type_metadata_cannot_hide_buffer_references(tensor_type, field):
    hidden = _var("hidden")
    shape = [hidden] if field == "shape" else [_int(16)]
    view = ir.TensorView(
        [hidden] if field == "stride" else [],
        ir.TensorLayout.ND,
        [hidden] if field == "valid_shape" else [],
    )
    tensor = _var("gm", tensor_type(shape, DataType.FP32, None, view))
    # Shared SSA admits scalar type-dynamic signature variables. A storage
    # handle in the same position must not become an implicit definition.
    _assert_error(_program(params=[tensor]), "Type metadata cannot carry buffer handles")


def test_nested_return_type_metadata_cannot_hide_wrapped_buffer_references():
    hidden = _var("hidden")
    wrapped = ir.Add(hidden, _int(1), DataType.INDEX, SPAN)
    view = ir.TensorView([], ir.TensorLayout.ND, [wrapped])
    tensor_type = ir.TensorType([16], DataType.FP32, None, view)
    return_type = ir.TupleType([ir.TupleType([tensor_type, tensor_type])])
    _assert_error(_program(returns=[return_type]), "Type metadata cannot carry buffer handles")


@pytest.mark.parametrize("tensor_type", [ir.TensorType, ir.DistributedTensorType])
@pytest.mark.parametrize("field", ["base", "byte_offset", "wrapped_byte_offset"])
def test_gm_memref_metadata_cannot_hide_buffer_references(tensor_type, field):
    hidden = _var("hidden")
    base = hidden if field == "base" else _var("gm_base", ir.PtrType())
    offset = _int(0) if field == "base" else hidden
    if field == "wrapped_byte_offset":
        offset = ir.Add(hidden, _int(4), DataType.INDEX, SPAN)
    memref = ir.MemRef(base, offset, 2048, SPAN)
    first = _var("first", tensor_type([16], DataType.FP32, memref))
    second = _var("second", tensor_type([32], DataType.FP32, memref))
    # Different tensor descriptors may share the same allocation carrier.
    _assert_error(_program(params=[first, second]), "Type metadata cannot carry buffer handles")


def test_gm_pointer_carrier_exemption_does_not_hide_child_buffer_reference():
    hidden = _var("hidden")
    base = ir.IterArg("gm_base", ir.PtrType(), hidden, SPAN)
    memref = ir.MemRef(base, 0, 2048, SPAN)
    tensor = _var("gm", ir.TensorType([16], DataType.FP32, memref))
    _assert_error(_program(params=[tensor]), "Type metadata cannot carry buffer handles")


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("field", ["base", "size", "wrapped_base", "wrapped_size"])
@pytest.mark.parametrize("use", ["parameter", "nested_return", "eval", "call"])
def test_window_buffer_cannot_hide_buffer_references(multi, field, use):
    """Check window back-references in type metadata and direct operands."""
    hidden_type = ir.MultiBufferType(_buffer_type(), 2) if multi else _buffer_type()
    hidden = _var("hidden", hidden_type)
    base = hidden if field == "base" else _var("window_base", ir.PtrType())
    size = hidden if field == "size" else _int(2048)
    if field == "wrapped_base":
        base = ir.IterArg("window_base", ir.PtrType(), hidden, SPAN)
    elif field == "wrapped_size":
        size = ir.Add(hidden, _int(4), DataType.INDEX, SPAN)
    window = ir.WindowBuffer(base, size, span=SPAN)
    first = ir.DistributedTensorType([_int(16)], DataType.FP32, window)
    second = ir.DistributedTensorType([_int(32)], DataType.FP32, window)
    if use == "nested_return":
        program = _program(returns=[ir.TupleType([ir.TupleType([first, second])])])
    elif use == "parameter":
        program = _program(params=[_var("first", first), _var("second", second)])
    else:
        operand = _call("ordinary", [window]) if use == "call" else window
        program = _program(ir.EvalStmt(operand, SPAN), [hidden])
    _assert_error(program, "WindowBuffer metadata cannot carry buffer handles")


@pytest.mark.parametrize("symbolic_size", [False, True])
@pytest.mark.parametrize("direct", [False, True])
def test_window_buffer_pointer_and_scalar_metadata_remain_valid(symbolic_size, direct):
    """Window pointers and scalar sizes stay legal in views and direct operands."""
    size = _var("bytes", ir.ScalarType(DataType.INDEX)) if symbolic_size else _int(2048)
    window = ir.WindowBuffer(_var("window_base", ir.PtrType()), size, span=SPAN)
    if direct:
        body = ir.SeqStmts([ir.EvalStmt(window, SPAN), ir.EvalStmt(_call("ordinary", [window]), SPAN)], SPAN)
        assert _verify(_program(body, [size] if symbolic_size else [])) == []
        return
    first = _var("first", ir.DistributedTensorType([_int(16)], DataType.FP32, window))
    second = _var("second", ir.DistributedTensorType([_int(32)], DataType.FP32, window))
    params = [size, first, second] if symbolic_size else [first, second]
    assert _verify(_program(ir.ReturnStmt([first], SPAN), params, [first.type])) == []


@pytest.mark.parametrize("metadata_first", [False, True])
def test_shared_window_fields_are_checked_once_across_metadata_and_operands(metadata_first):
    """Both traversal orders report a shared hidden handle exactly once."""
    hidden = _var("hidden")
    window = ir.WindowBuffer(hidden, _int(2048), span=SPAN)
    tensor = _var("gm", ir.DistributedTensorType([_int(16)], DataType.FP32, window))
    operands = [tensor, window] if metadata_first else [window, tensor]
    body = ir.SeqStmts([ir.EvalStmt(operand, SPAN) for operand in operands], SPAN)
    diagnostics = _verify(_program(body, [hidden]))
    errors = [d for d in diagnostics if d.rule_name == "BufferIR"]
    assert len(errors) == 1
    assert "WindowBuffer metadata cannot carry buffer handles" in errors[0].message


@pytest.mark.parametrize("use", ["eval", "call"])
@pytest.mark.parametrize("wrapped", [False, True])
def test_window_size_requires_a_definition(use, wrapped):
    """Direct windows cannot hide undefined scalar sizes inside expressions."""
    size = _var("undefined_size", ir.ScalarType(DataType.INDEX))
    size_expr = ir.Add(size, _int(4), DataType.INDEX, SPAN) if wrapped else size
    window = ir.WindowBuffer(_var("pointer", ir.PtrType()), size_expr, span=SPAN)
    operand = _call("ordinary", [window]) if use == "call" else window
    _assert_error(
        _program(ir.EvalStmt(operand, SPAN)), "'undefined_size' used before definition", "UseAfterDefCheck"
    )


@pytest.mark.parametrize("use", ["eval", "call"])
@pytest.mark.parametrize("escape", ["after_branch", "sibling_branch"])
def test_shared_window_size_is_rechecked_in_each_lexical_scope(use, escape):
    """A valid branch-local use must not cache success for later window uses."""
    size = _var("branch_size", ir.ScalarType(DataType.INDEX))
    window = ir.WindowBuffer(
        _var("pointer", ir.PtrType()), ir.Add(size, _int(4), DataType.INDEX, SPAN), span=SPAN
    )
    operand = _call("ordinary", [window]) if use == "call" else window
    use_stmt = ir.EvalStmt(operand, SPAN)
    then_body = ir.SeqStmts([ir.AssignStmt(size, _int(2048), SPAN), use_stmt], SPAN)
    branch = ir.IfStmt(
        ir.ConstBool(True, SPAN),
        ir.ControlFlowBody(then_body, [], SPAN),
        ir.ControlFlowBody([use_stmt] if escape == "sibling_branch" else [], [], SPAN),
        [],
        SPAN,
    )
    body = ir.SeqStmts([branch, use_stmt], SPAN) if escape == "after_branch" else branch
    diagnostics = _verify(_program(body))
    assert len(diagnostics) == 1
    assert diagnostics[0].rule_name == "UseAfterDefCheck"
    assert "'branch_size' used before definition" in diagnostics[0].message


@pytest.mark.parametrize("use", ["eval", "call"])
@pytest.mark.parametrize("binding", ["parameter", "assignment"])
def test_defined_window_size_preserves_pointer_carrier_exemption(use, binding):
    """A defined scalar size is valid without binding the allocation pointer."""
    size = _var("size", ir.ScalarType(DataType.INDEX))
    window = ir.WindowBuffer(_var("pointer", ir.PtrType()), size, span=SPAN)
    operand = _call("ordinary", [window]) if use == "call" else window
    use_stmt = ir.EvalStmt(operand, SPAN)
    body = (
        ir.SeqStmts([ir.AssignStmt(size, _int(2048), SPAN), use_stmt], SPAN)
        if binding == "assignment"
        else use_stmt
    )
    assert _verify(_program(body, [size] if binding == "parameter" else [])) == []


@pytest.mark.parametrize("tensor_type", [ir.TensorType, ir.DistributedTensorType])
def test_scalar_gm_type_metadata_remains_valid(tensor_type):
    extent = _var("extent", ir.ScalarType(DataType.INDEX))
    stride = _var("stride", ir.ScalarType(DataType.INDEX))
    offset = ir.Add(extent, _int(4), DataType.INDEX, SPAN)
    memref = ir.MemRef(_var("gm_base", ir.PtrType()), offset, 2048, SPAN)
    view = ir.TensorView([stride], ir.TensorLayout.ND, [ir.Add(extent, _int(1), DataType.INDEX, SPAN)])
    tensor = _var("gm", tensor_type([extent], DataType.FP32, memref, view))
    assert _verify(_program(ir.ReturnStmt([tensor], SPAN), [tensor], [tensor.type])) == []


def test_orchestration_is_outside_the_property():
    tile = _var("tile", ir.TileType([16, 32], DataType.FP32))
    # Even an undefined logical tile in orchestration is outside this property;
    # composed structural verifiers must run on device functions only.
    assert _verify(_program(ir.ReturnStmt([tile], SPAN), func_type=ir.FunctionType.Orchestration)) == []


@pytest.mark.parametrize("nested", [False, True])
def test_logical_tile_parameters_are_rejected(nested):
    type_ = ir.TileType([16, 32], DataType.FP32)
    if nested:
        type_ = ir.TupleType([ir.ScalarType(DataType.INDEX), ir.TupleType([type_])])
    _assert_error(_program(params=[_var("tile", type_)]), "Logical TileType")


def test_logical_tile_return_type_is_rejected():
    _assert_error(
        _program(returns=[ir.TupleType([ir.TileType([16, 32], DataType.FP32)])]), "Logical TileType"
    )


@pytest.mark.parametrize(
    "type_", [ir.PtrType(), ir.MemRef("raw_type", SPAN).type, ir.TupleType([ir.PtrType()])]
)
def test_raw_storage_parameters_are_rejected(type_):
    _assert_error(_program(params=[_var("raw", type_)]), "Standalone MemRef/Ptr")


def test_standalone_memref_expression_is_rejected():
    memref = ir.MemRef("raw", SPAN)
    _assert_error(_program(ir.EvalStmt(memref, SPAN)), "Standalone MemRef/Ptr")


@pytest.mark.parametrize("name", ["tile.mul", "tile.unregistered", "pld.tile.unregistered"])
def test_logical_tile_family_is_rejected_even_without_tile_results(name):
    call = _call(name, [], ir.ScalarType(DataType.INDEX))
    _assert_error(_program(ir.EvalStmt(call, SPAN)), "Logical tile operation")


@pytest.mark.parametrize("name", ["buffer.unregistered", "user_function", "system.unknown"])
def test_unregistered_calls_cannot_consume_buffers(name):
    buffer = _var("buffer")
    _assert_error(_program(ir.EvalStmt(_call(name, [buffer]), SPAN), [buffer]), "cannot carry buffer handles")


def test_unregistered_buffer_operation_requires_contract_even_without_handles():
    _assert_error(
        _program(ir.EvalStmt(_call("buffer.unregistered", []), SPAN)), "no registered buffer-stage contract"
    )


def test_functional_registered_operation_cannot_consume_buffer():
    buffer = _var("buffer")
    call = _call("tensor.read", [buffer, _int(0)], ir.ScalarType(DataType.FP32))
    _assert_error(_program(ir.EvalStmt(call, SPAN), [buffer]), "Non-buffer operation")


def test_unregistered_call_cannot_define_buffer():
    destination = _var("destination")
    call = _call("user_function", [], destination.type)
    _assert_error(_program(ir.AssignStmt(destination, call, SPAN)), "cannot produce a buffer handle")


@pytest.mark.parametrize("failure", ["arity", "result", "descriptor", "keyword", "attribute"])
def test_original_buffer_call_is_validated_without_repair(failure):
    source, destination = _var("source"), _var("destination")
    args = [source, destination]
    type_ = ir.VoidType()
    kwargs = None
    attrs = None
    if failure == "arity":
        args = [source]
    elif failure == "result":
        type_ = ir.ScalarType(DataType.INDEX)
    elif failure == "descriptor":
        destination = _var("destination", _buffer_type(8))
        args = [source, destination]
    elif failure == "keyword":
        kwargs = {"transpose": True}
    else:
        attrs = {"hidden_destination": destination}
    call = _call("buffer.copy", args, type_, kwargs, attrs)
    before = ir.serialize(call)
    _assert_error(
        _program(ir.EvalStmt(call, SPAN), [source, destination]),
        "Call attribute" if failure == "attribute" else "Invalid buffer call",
    )
    assert ir.serialize(call) == before


def _hidden_buffer_attr(source, form):
    if form == "var_list":
        return [source]
    if form == "expression":
        return ir.Add(source, _int(1), DataType.INDEX, SPAN)
    return source


@pytest.mark.parametrize("form", ["var", "var_list", "expression"])
def test_function_attributes_cannot_hide_buffer_references(form):
    source = _var("source")
    attrs = {"hidden_buffer": _hidden_buffer_attr(source, form)}
    _assert_error(_program(params=[source], attrs=attrs), "Function attribute 'hidden_buffer'")


@pytest.mark.parametrize("form", ["var", "var_list", "expression"])
@pytest.mark.parametrize("scope_type", [ir.InCoreScopeStmt, ir.RuntimeScopeStmt, ir.ClusterScopeStmt])
def test_scope_attributes_cannot_hide_buffer_references(scope_type, form):
    source = _var("source")
    kind = ir.ScopeKind[scope_type.__name__.removesuffix("ScopeStmt")]
    builder = ir.IRBuilder()
    with builder.function("test"):
        with builder.scope(
            kind,
            manual=False if kind == ir.ScopeKind.Runtime else None,
            attrs=[("hidden_buffer", _hidden_buffer_attr(source, form))],
        ) as scope:
            builder.emit(ir.ReturnStmt(SPAN))
    restored = scope.get_result()
    assert isinstance(restored, scope_type)
    _assert_error(_program(restored), "Scope attribute 'hidden_buffer'")


def test_for_attributes_cannot_hide_buffer_references():
    source = _var("source")
    loop = ir.ForStmt(
        _var("i", ir.ScalarType(DataType.INDEX)),
        _int(0),
        _int(2),
        _int(1),
        [],
        ir.ControlFlowBody(SPAN),
        [],
        SPAN,
        attrs={"hidden_buffer": [source]},
    )
    _assert_error(_program(loop, [source]), "For attribute 'hidden_buffer'")


def test_invalid_explicit_allocation_type_is_rejected():
    call = _allocation(ir.ScalarType(DataType.INDEX))
    _assert_error(_program(ir.EvalStmt(call, SPAN)), "Invalid buffer call")


@pytest.mark.parametrize(
    "failure,message",
    [
        ("missing_extent", "requires 1 runtime valid extent"),
        ("invalid_tuple", "must be a MakeTuple"),
        ("extent_out_of_bounds", "must be between 0 and 16"),
        ("negative_address", "effective address must be nonnegative"),
    ],
)
def test_original_allocation_operands_are_validated(failure, message):
    descriptor = _buffer_type()
    operands: list[ir.Expr] = [ir.MakeTuple([], SPAN)]
    if failure in {"missing_extent", "extent_out_of_bounds"}:
        descriptor = ir.BufferType([16, 32], DataType.FP32, ir.MemorySpace.Vec, valid_shape=[-1, 32])
        if failure == "extent_out_of_bounds":
            operands = [ir.MakeTuple([_int(17)], SPAN)]
    elif failure == "invalid_tuple":
        operands = [_int(0)]
    else:
        operands.append(_int(-1))
    destination = _var("destination", descriptor)
    call = _call("buffer.alloc", operands, descriptor)
    before = ir.serialize(call)
    _assert_error(_program(ir.AssignStmt(destination, call, SPAN)), message)
    assert ir.serialize(call) == before


def test_buffer_assignment_requires_explicit_alias_contract():
    source, alias = _var("source"), _var("alias")
    _assert_error(_program(ir.AssignStmt(alias, source, SPAN), [source]), "implicit alias")


def test_make_tuple_cannot_hide_buffer_aliases():
    source = _var("source")
    value = ir.MakeTuple([source], SPAN)
    _assert_error(_program(ir.EvalStmt(value, SPAN), [source]), "direct results of registered buffer")


@pytest.mark.parametrize("kind", ["if", "for", "while"])
@pytest.mark.parametrize("nested", [False, True])
def test_control_flow_buffer_slots_are_rejected(kind, nested):
    type_ = ir.TupleType([_buffer_type()]) if nested else _buffer_type()
    source, result = _var("source", type_), _var("result", type_)
    condition = ir.ConstBool(True, SPAN)
    if kind == "if":
        stmt = ir.IfStmt(
            condition,
            ir.ControlFlowBody([], [source], SPAN, SPAN),
            ir.ControlFlowBody([], [source], SPAN, SPAN),
            [result],
            SPAN,
        )
    else:
        carry = ir.IterArg("carry", type_, source, SPAN)
        body = ir.ControlFlowBody([], [carry], SPAN, SPAN)
        if kind == "for":
            stmt = ir.ForStmt(
                _var("i", ir.ScalarType(DataType.INDEX)),
                _int(0),
                _int(2),
                _int(1),
                [carry],
                body,
                [result],
                SPAN,
            )
        else:
            stmt = ir.WhileStmt(condition, [carry], body, [result], SPAN)
    _assert_error(_program(stmt, [source]), "return_vars")


def test_buffer_yield_is_rejected_without_return_vars():
    source = _var("source")
    with pytest.raises(ValueError, match="yield"):
        ir.IfStmt(
            ir.ConstBool(True, SPAN),
            ir.ControlFlowBody([], [source], SPAN),
            ir.ControlFlowBody(SPAN),
            [],
            SPAN,
        )


def test_scalar_control_flow_can_write_outer_buffers():
    source, destination = _var("source"), _var("destination")
    carry = ir.IterArg("carry", ir.ScalarType(DataType.INDEX), _int(0), SPAN)
    result = _var("result", carry.type)
    body = ir.ControlFlowBody(
        [ir.EvalStmt(_call("buffer.copy", [source, destination]), SPAN)], [carry], SPAN, SPAN
    )
    loop = ir.ForStmt(_var("i", carry.type), _int(0), _int(2), _int(1), [carry], body, [result], SPAN)
    assert _verify(_program(loop, [source, destination])) == []


def test_buffer_handles_cannot_escape_function():
    source = _var("source")
    _assert_error(_program(ir.ReturnStmt([source], SPAN), [source], [source.type]), "function return")


def test_submit_cannot_consume_device_buffer():
    source = _var("source")
    result_type = ir.TupleType([ir.ScalarType(DataType.TASK_ID)])
    submit = ir.Submit(ir.GlobalVar("callee"), [source], [], result_type, SPAN)
    _assert_error(_program(ir.EvalStmt(submit, SPAN), [source]), "Submit arguments")


def test_spmd_core_count_cannot_consume_device_buffer():
    source = _var("source")
    scope = ir.SpmdScopeStmt(source, False, "", ir.ReturnStmt(SPAN), SPAN)
    _assert_error(_program(scope, [source]), "SPMD core count cannot carry buffer handles")


def test_scalar_expression_cannot_consume_buffer():
    source = _var("source")
    expression = ir.Add(source, source, DataType.INDEX, SPAN)
    _assert_error(_program(ir.EvalStmt(expression, SPAN), [source]), "Scalar expression operand")


def test_use_before_definition_is_checked_by_existing_verifier():
    buffer = _var("missing")
    call = _call("buffer.mul", [buffer, buffer, buffer])
    _assert_error(_program(ir.EvalStmt(call, SPAN)), "missing", rule="UseAfterDefCheck")


def test_branch_local_allocation_cannot_escape_a_region_without_results():
    destination, local = _var("destination"), _var("local")
    branch = ir.IfStmt(
        ir.ConstBool(True, SPAN),
        ir.ControlFlowBody([ir.AssignStmt(local, _allocation(local.type), SPAN)], [], SPAN),
        ir.ControlFlowBody(SPAN),
        [],
        SPAN,
    )
    use = ir.EvalStmt(_call("buffer.copy", [local, destination]), SPAN)
    _assert_error(_program(ir.SeqStmts([branch, use], SPAN), [destination]), "local", rule="UseAfterDefCheck")


def test_assignment_type_symmetry_is_checked_by_existing_verifier():
    buffer = _var("buffer", _buffer_type(8))
    allocation = _allocation(_buffer_type())
    _assert_error(
        _program(ir.AssignStmt(buffer, allocation, SPAN)), "type mismatch", rule="AssignTypeSymmetry"
    )


def test_multiple_buffer_definitions_are_checked_by_existing_verifier():
    buffer = _var("buffer")
    first = ir.AssignStmt(buffer, _allocation(buffer.type), SPAN)
    second = ir.AssignStmt(buffer, _allocation(buffer.type), SPAN)
    diagnostics = _verify(_program(ir.SeqStmts([first, second], SPAN)))
    assert any(d.rule_name == "SSAVerify" for d in diagnostics)


def test_property_is_explicitly_selected():
    assert not passes.get_default_verify_properties().contains(passes.IRProperty.BufferIR)
    assert not passes.get_structural_properties().contains(passes.IRProperty.BufferIR)
    assert "BufferIR" in str(passes.IRProperty.BufferIR)


def _placed_recipe_program(suffix, source_address, destination_address, prefix=(), params=()):
    source, destination = _var("source"), _var("destination")
    statements = list(prefix)
    for value, address in [(source, source_address), (destination, destination_address)]:
        args: list[ir.Expr] = [ir.MakeTuple([], SPAN)]
        if address is not None:
            args.append(_int(address) if isinstance(address, int) else address)
        statements.append(ir.AssignStmt(value, _call("buffer.alloc", args, value.type), SPAN))
    inputs = [source, source] if suffix == "add" else [source]
    statements.append(ir.EvalStmt(_call(f"buffer.{suffix}", [*inputs, destination]), SPAN))
    return _program(ir.SeqStmts(statements, SPAN), params=params)


@pytest.mark.parametrize("suffix", ["add", "exp", "recip"])
@pytest.mark.parametrize("offset", [32, 1024, 2016])
def test_elementwise_recipe_partial_overlap_is_rejected_by_buffer_verification(suffix, offset):
    program = _placed_recipe_program(suffix, 0, offset)
    _assert_error(program, "placed source and destination ranges")


@pytest.mark.parametrize("suffix", ["add", "exp"])
def test_elementwise_recipe_accepts_equal_complete_placed_windows(suffix):
    assert _verify(_placed_recipe_program(suffix, 0, 0)) == []


def test_reciprocal_rejects_equal_addresses_even_with_distinct_handles():
    _assert_error(_placed_recipe_program("recip", 0, 0), "requires disjoint placed")


@pytest.mark.parametrize("suffix", ["add", "exp", "recip"])
@pytest.mark.parametrize("addresses", [(None, None), (0, 2048), (2048, 0)])
def test_elementwise_recipe_accepts_proven_disjoint_allocations(suffix, addresses):
    assert _verify(_placed_recipe_program(suffix, *addresses)) == []


def test_constant_scalar_address_definition_is_proved_without_mutating_ir():
    address = _var("address", ir.ScalarType(DataType.INT32))
    expression = ir.Add(
        ir.ConstInt(2048, DataType.INT32, SPAN), ir.ConstInt(4096, DataType.INT32, SPAN), DataType.INT32, SPAN
    )
    program = _placed_recipe_program("recip", address, 8192, [ir.AssignStmt(address, expression, SPAN)])
    before = ir.serialize(program)
    assert _verify(program) == []
    assert ir.serialize(program) == before


def test_overflowing_narrow_address_arithmetic_is_not_a_disjointness_proof():
    address = _var("address", ir.ScalarType(DataType.INT32))
    expression = ir.Add(
        ir.ConstInt(2**31 - 1, DataType.INT32, SPAN),
        ir.ConstInt(32, DataType.INT32, SPAN),
        DataType.INT32,
        SPAN,
    )
    program = _placed_recipe_program("recip", address, 8192, [ir.AssignStmt(address, expression, SPAN)])
    _assert_error(program, "requires provably disjoint constant addresses")


def test_unknown_address_and_distinct_borrowed_operands_need_a_future_provenance_contract():
    address = _var("address", ir.ScalarType(DataType.INDEX))
    _assert_error(
        _placed_recipe_program("exp", address, 4096, params=[address]),
        "requires provably disjoint constant addresses",
    )
    source, destination = _var("source"), _var("destination")
    program = _program(ir.EvalStmt(_call("buffer.exp", [source, destination]), SPAN), [source, destination])
    _assert_error(program, "requires proven allocation provenance")


def _view_chain(root, suffix, row=0):
    byte_type = ir.BufferType([64, 32], DataType.UINT8, ir.MemorySpace.Vec)
    window = _var(f"window_{suffix}", byte_type)
    value = _var(f"value_{suffix}")
    offsets = ir.MakeTuple([_int(row), _int(0)], SPAN)
    return value, [
        ir.AssignStmt(window, _call("buffer.subview", [root, offsets], byte_type), SPAN),
        ir.AssignStmt(value, _call("buffer.reshape", [window], value.type), SPAN),
    ]


def _byte_root(name, address=None):
    root = _var(name, ir.BufferType([128, 32], DataType.UINT8, ir.MemorySpace.Vec))
    args = [ir.MakeTuple([], SPAN)]
    if address is not None:
        args.append(address)
    return root, ir.AssignStmt(root, _call("buffer.alloc", args, root.type), SPAN)


@pytest.mark.parametrize("name", ["buffer.add", "buffer.copy", "buffer.recip"])
@pytest.mark.parametrize("row", [0, 1, 64], ids=["exact", "overlap", "disjoint"])
def test_view_windows_are_proven_against_their_shared_storage_root(name, row):
    root, allocation = _byte_root("root")
    source, source_views = _view_chain(root, "source")
    destination, destination_views = _view_chain(root, "destination", row)
    args = [source, source, destination] if name == "buffer.add" else [source, destination]
    program = _program(
        ir.SeqStmts(
            [allocation, *source_views, *destination_views, ir.EvalStmt(_call(name, args), SPAN)], SPAN
        )
    )
    if row == 1 or (row == 0 and name == "buffer.recip"):
        _assert_error(program, "overlapping" if name != "buffer.recip" else "disjoint")
    else:
        assert _verify(program) == []


def test_distinct_placed_roots_do_not_prove_disjoint_view_ranges():
    left, left_alloc = _byte_root("left", _int(0))
    right, right_alloc = _byte_root("right", _int(32))
    source, source_views = _view_chain(left, "source")
    destination, destination_views = _view_chain(right, "destination")
    program = _program(
        ir.SeqStmts(
            [
                left_alloc,
                right_alloc,
                *source_views,
                *destination_views,
                ir.EvalStmt(_call("buffer.copy", [source, destination]), SPAN),
            ],
            SPAN,
        )
    )
    _assert_error(program, "partially overlapping")


def test_same_root_disjoint_views_do_not_need_a_constant_placed_address():
    address = _var("address", ir.ScalarType(DataType.INDEX))
    root, allocation = _byte_root("root", address)
    source, source_views = _view_chain(root, "source")
    destination, destination_views = _view_chain(root, "destination", 64)
    program = _program(
        ir.SeqStmts(
            [
                allocation,
                *source_views,
                *destination_views,
                ir.EvalStmt(_call("buffer.recip", [source, destination]), SPAN),
            ],
            SPAN,
        ),
        [address],
    )
    assert _verify(program) == []


def test_view_valid_metadata_cannot_be_mutated():
    root, allocation = _byte_root("root")
    value, views = _view_chain(root, "view")
    update = _call("buffer.set_validshape", [value, ir.MakeTuple([_int(16), _int(32)], SPAN)])
    _assert_error(
        _program(ir.SeqStmts([allocation, *views, ir.EvalStmt(update, SPAN)], SPAN)),
        "cannot mutate static view metadata",
    )


def test_original_view_result_descriptor_is_validated():
    root, allocation = _byte_root("root")
    malformed = _var("malformed")
    call = _call("buffer.reshape", [root], malformed.type)
    _assert_error(
        _program(ir.SeqStmts([allocation, ir.AssignStmt(malformed, call, SPAN)], SPAN)),
        "equal physical byte sizes",
    )


@pytest.mark.parametrize("byte_root", [False, True])
@pytest.mark.parametrize("destination_address", [2048, 8192])
def test_nested_subview_uses_inherited_pitch_after_typed_or_byte_root(byte_root, destination_address):
    root_type = (
        ir.BufferType([128, 32], DataType.UINT8, ir.MemorySpace.Vec)
        if byte_root
        else ir.BufferType([16, 64], DataType.FP32, ir.MemorySpace.Vec)
    )
    root = _var("root", root_type)
    statements: list[ir.Stmt] = [
        ir.AssignStmt(root, _call("buffer.alloc", [ir.MakeTuple([], SPAN), _int(0)], root_type), SPAN)
    ]
    source = root
    if byte_root:
        source = _var("typed", ir.BufferType([16, 64], DataType.FP32, ir.MemorySpace.Vec))
        statements.append(ir.AssignStmt(source, _call("buffer.reshape", [root], source.type), SPAN))
    parent = _var("parent", ir.BufferType([16, 16], DataType.FP32, ir.MemorySpace.Vec))
    child = _var("child", ir.BufferType([8, 16], DataType.FP32, ir.MemorySpace.Vec))
    destination = _var("destination", child.type)
    for result, operand, row in ((parent, source, 0), (child, parent, 8)):
        offsets = ir.MakeTuple([_int(row), _int(0)], SPAN)
        statements.append(
            ir.AssignStmt(result, _call("buffer.subview", [operand, offsets], result.type), SPAN)
        )
    statements.extend(
        [
            ir.AssignStmt(
                destination,
                _call("buffer.alloc", [ir.MakeTuple([], SPAN), _int(destination_address)], destination.type),
                SPAN,
            ),
            ir.EvalStmt(_call("buffer.copy", [child, destination]), SPAN),
        ]
    )
    program = _program(ir.SeqStmts(statements, SPAN))
    # Row 8 is 8 * 64 * 4 = 2048 bytes from the root, even though the parent is only 16 columns wide.
    if destination_address == 2048:
        _assert_error(program, "partially overlapping")
    else:
        assert _verify(program) == []


@pytest.mark.parametrize("reshape", [False, True])
@pytest.mark.parametrize("destination_address", [10240, 16384])
def test_static_child_of_runtime_window_keeps_conservative_bounds(reshape, destination_address):
    root = _var("root", ir.BufferType([64, 64], DataType.FP32, ir.MemorySpace.Vec))
    parent = _var("parent", ir.BufferType([32, 64], DataType.FP32, ir.MemorySpace.Vec))
    child = _var("child", ir.BufferType([16, 64], DataType.FP32, ir.MemorySpace.Vec))
    destination = _var("destination", child.type)
    row = _var("row", ir.ScalarType(DataType.INDEX))
    statements: list[ir.Stmt] = [
        ir.AssignStmt(root, _call("buffer.alloc", [ir.MakeTuple([], SPAN), _int(0)], root.type), SPAN),
        ir.AssignStmt(
            parent, _call("buffer.subview", [root, ir.MakeTuple([row, _int(0)], SPAN)], parent.type), SPAN
        ),
    ]
    if reshape:
        relabel = _var("relabel", parent.type)
        statements.append(ir.AssignStmt(relabel, _call("buffer.reshape", [parent], relabel.type), SPAN))
        parent = relabel
    statements.extend(
        [
            ir.AssignStmt(
                child,
                _call("buffer.subview", [parent, ir.MakeTuple([_int(8), _int(0)], SPAN)], child.type),
                SPAN,
            ),
            ir.AssignStmt(
                destination,
                _call("buffer.alloc", [ir.MakeTuple([], SPAN), _int(destination_address)], destination.type),
                SPAN,
            ),
            ir.EvalStmt(_call("buffer.copy", [child, destination]), SPAN),
        ]
    )
    program = _program(ir.SeqStmts(statements, SPAN), [row])
    # For row=32 the child reads rows 40..55, overlapping the placed destination at row 40.
    if destination_address == 10240:
        _assert_error(program, "partially overlapping")
    else:
        assert _verify(program) == []


def test_equal_conservative_ranges_do_not_prove_exact_aliasing():
    root = _var("root", ir.BufferType([64, 64], DataType.FP32, ir.MemorySpace.Vec))
    row = _var("row", ir.ScalarType(DataType.INDEX))
    source = _var("source", ir.BufferType([16, 64], DataType.FP32, ir.MemorySpace.Vec))
    destination = _var("destination", source.type)
    statements: list[ir.Stmt] = [ir.AssignStmt(root, _allocation(root.type), SPAN)]
    for result, offset in ((source, row), (destination, ir.Add(row, _int(8), DataType.INDEX, SPAN))):
        call = _call("buffer.subview", [root, ir.MakeTuple([offset, _int(0)], SPAN)], result.type)
        statements.append(ir.AssignStmt(result, call, SPAN))
    statements.append(ir.EvalStmt(_call("buffer.copy", [source, destination]), SPAN))
    _assert_error(_program(ir.SeqStmts(statements, SPAN), [row]), "partially overlapping")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
