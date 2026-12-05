# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Region validation must cover manually constructed IR as well as DSL."""

import pypto.language as pl
import pytest
from pypto import DataType, backend, codegen, ir, passes

SPAN = ir.Span("reg_test.py", 3, 1, 3, 10)


def scalar(name):
    return ir.Var(name, ir.ScalarType(DataType.INDEX), SPAN)


def integer(value):
    return ir.ConstInt(value, DataType.INDEX, SPAN)


def region(body):
    return ir.RegScopeStmt("", body, SPAN)


def sequence(*stmts):
    return ir.SeqStmts(list(stmts), SPAN)


def register(name="r"):
    return ir.Var(name, ir.RegType(64, DataType.BOOL, ir.RegKind.MaskReg), SPAN)


def definition(value):
    return ir.AssignStmt(value, ir.create_op_call("reg.full_mask", [], {"lanes": 64}, SPAN), SPAN)


def verify(body, func_type=ir.FunctionType.InCore, final=False, params=()):
    function = ir.Function("kernel", list(params), [], body, SPAN, type=func_type)
    program = ir.Program([function], "RegTest", SPAN)
    properties = passes.IRPropertySet()
    properties.insert(passes.IRProperty.MixedKernelExpanded if final else passes.IRProperty.RegScopeValid)
    return passes.PropertyVerifierRegistry.verify(properties, program)


@pytest.mark.parametrize("masked", [False, True])
def test_reg_scope_rejects_same_dtype_convert_in_raw_call(masked):
    vector_type = ir.RegType(64, DataType.FP32, ir.RegKind.VecReg)
    value = ir.Var("value", vector_type, SPAN)
    broadcast = ir.create_op_call(
        "reg.broadcast",
        [ir.ConstFloat(1.0, DataType.FP32, SPAN)],
        {"lanes": 64, "dtype": DataType.FP32},
        SPAN,
    )
    statements = [ir.AssignStmt(value, broadcast, SPAN)]
    args = [value]
    if masked:
        mask = register("keep")
        statements.append(definition(mask))
        args.append(mask)
    raw = ir.Call(ir.get_op("reg.convert"), args, {"dtype": DataType.FP32}, vector_type, SPAN)
    statements.append(ir.AssignStmt(ir.Var("result", vector_type, SPAN), raw, SPAN))
    assert any(
        "requires different source and destination dtypes" in d.message
        for d in verify(region(sequence(*statements)))
    )


def test_terminal_incore_mask_is_local():
    mask = register("mask")
    scope = ir.InCoreScopeStmt(body=region(definition(mask)), span=SPAN, name_hint="kernel")
    main = ir.Function("main", [], [], scope, SPAN)
    outlined = passes.outline_incore_scopes()(ir.Program([main], "Mask", SPAN))
    kernel = outlined.get_function("kernel")
    assert kernel is not None and kernel.return_types == []


def test_incore_cannot_export_a_live_mask():
    mask = register("mask")
    scope = ir.InCoreScopeStmt(body=region(definition(mask)), span=SPAN, name_hint="kernel")
    main = ir.Function("main", [], [mask.type], sequence(scope, ir.ReturnStmt([mask], SPAN)), SPAN)
    # Exercise the outliner itself, independently of the earlier RegScopeValid check.
    with (
        passes.PassContext([], passes.VerificationLevel.NONE),
        pytest.raises(ValueError, match="Cannot export 'mask'.*outlined scope 'kernel'"),
    ):
        passes.outline_incore_scopes()(ir.Program([main], "Mask", SPAN))


@pytest.mark.parametrize("kind", [ir.FunctionType.InCore, ir.FunctionType.AIV])
def test_legal_region_early(kind):
    r = register()
    assert verify(region(definition(r)), kind) == []


@pytest.mark.parametrize("wrapper", ["direct", "if", "for"])
def test_while_inside_register_scope_is_rejected(wrapper):
    backend.set_backend_type(backend.BackendType.Ascend950)
    body = ir.WhileStmt(ir.ConstBool(False, SPAN), [], ir.ControlFlowBody(sequence(), [], SPAN), [], SPAN)
    if wrapper == "if":
        body = ir.IfStmt(
            ir.ConstBool(True, SPAN), ir.ControlFlowBody([body], [], SPAN), ir.ControlFlowBody(SPAN), [], SPAN
        )
    elif wrapper == "for":
        body = ir.ForStmt(
            scalar("i"),
            integer(0),
            integer(1),
            integer(1),
            [],
            ir.ControlFlowBody([body], [], SPAN),
            [],
            SPAN,
        )
    diagnostics = verify(region(body))
    assert len(diagnostics) == 1
    assert "WhileStmt is not supported inside RegScope" in diagnostics[0].message
    function = ir.Function("kernel", [], [], region(body), SPAN, type=ir.FunctionType.AIV)
    with pytest.raises(ValueError, match="WhileStmt.*RegScope"):
        codegen.PTOCodegen().generate(ir.Program([function], "RegTest", SPAN))


def test_while_outside_register_scope_is_allowed():
    body = ir.WhileStmt(
        ir.ConstBool(False, SPAN),
        [],
        ir.ControlFlowBody([region(definition(register()))], [], SPAN),
        [],
        SPAN,
    )
    assert verify(body) == []


@pytest.mark.parametrize("placement", ["outside", "inside", "after_scope", "contains_scope"])
@pytest.mark.parametrize("stop", [0, 8])
def test_hardware_loop_policy_requires_lexical_reg_scope(placement, stop):
    backend.set_backend_type(backend.BackendType.Ascend950)
    body = region(sequence()) if placement == "contains_scope" else sequence()
    loop = ir.ForStmt(
        scalar("i"),
        integer(0),
        integer(stop),
        integer(1),
        [],
        ir.ControlFlowBody([body], [], SPAN),
        [],
        SPAN,
        hardware_loop_policy=ir.HardwareLoopPolicy.Require,
    )
    stmt = region(loop) if placement == "inside" else loop
    if placement == "after_scope":
        stmt = sequence(region(sequence()), loop)
    diagnostics = verify(stmt)
    if placement == "inside":
        assert diagnostics == []
    else:
        assert len(diagnostics) == 1
        assert "HardwareLoopPolicy.Require requires RegScope" in diagnostics[0].message


@pytest.mark.parametrize("depth", [1, 4, 5])
@pytest.mark.parametrize("stop", [65535, 65536])
@pytest.mark.parametrize("computed", [False, True])
def test_hardware_loop_limits_are_checked_by_ir_verifier(depth, stop, computed):
    # Reject invalid loops during IR verification, without invoking codegen or
    # a target profile. Dynamic integer counts need no compile-time range proof.
    body = sequence()
    for level in range(depth):
        body = ir.ForStmt(
            scalar(f"i{level}"),
            integer(0),
            ir.Add(integer(stop - 1), integer(1), DataType.INDEX, SPAN) if computed else integer(stop),
            integer(1),
            [],
            ir.ControlFlowBody([body], [], SPAN),
            [],
            SPAN,
            hardware_loop_policy=ir.HardwareLoopPolicy.Require,
        )
    diagnostics = verify(region(body))
    messages = [diagnostic.message for diagnostic in diagnostics]
    if depth > 4:
        assert any("HWL_DEPTH" in message for message in messages)
    if stop > 65535:
        assert any("65535" in message for message in messages)
    if depth <= 4 and stop <= 65535:
        assert diagnostics == []


@pytest.mark.parametrize("cast_result", [False, True])
def test_hardware_loop_folds_nested_constant_stop(cast_result: bool):
    subtotal = ir.Add(integer(20000), integer(20000), DataType.INDEX, SPAN)
    stop: ir.Expr = ir.Mul(subtotal, integer(2), DataType.INDEX, SPAN)
    if cast_result:
        stop = ir.Cast(stop, DataType.INT64, SPAN)
    loop = ir.ForStmt(
        scalar("i"),
        integer(0),
        stop,
        integer(1),
        [],
        ir.ControlFlowBody(sequence(), [], SPAN),
        [],
        SPAN,
        hardware_loop_policy=ir.HardwareLoopPolicy.Require,
    )
    assert any("65535" in d.message for d in verify(region(loop)))


def test_auto_loop_outside_reg_scope_remains_legal():
    loop = ir.ForStmt(
        scalar("i"),
        integer(0),
        integer(8),
        integer(1),
        [],
        ir.ControlFlowBody(sequence(), [], SPAN),
        [],
        SPAN,
    )
    assert verify(loop) == []


@pytest.mark.parametrize(
    "kind",
    [
        ir.FunctionType.AIC,
        ir.FunctionType.Group,
        ir.FunctionType.Spmd,
        ir.FunctionType.Orchestration,
        ir.FunctionType.Graph,
        ir.FunctionType.Opaque,
    ],
)
def test_invalid_function_context(kind):
    assert any("context" in d.message for d in verify(region(definition(register())), kind))


def test_inline_register_helper_requires_final_aiv_placement():
    # Inline helpers have no execution placement until expanded into a caller.
    body = region(definition(register()))
    assert verify(body, ir.FunctionType.Inline) == []
    assert any("final placement" in d.message for d in verify(body, ir.FunctionType.Inline, final=True))
    assert any("context" in d.message for d in verify(body, ir.FunctionType.Orchestration))


def test_inline_register_helper_inherits_caller_context():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.Inline)
        def helper(self, src: pl.Tile[[64], pl.FP32, pl.Mem.Vec]) -> pl.Tile[[64], pl.FP32, pl.Mem.Vec]:
            with pl.reg_scope():
                value = pl.reg.load(src, lanes=64)
                out = pl.reg.store(src, value=value)
            return out

        @pl.function(type=pl.FunctionType.InCore)
        def main(self, src: pl.Tile[[64], pl.FP32, pl.Mem.Vec]) -> pl.Tile[[64], pl.FP32, pl.Mem.Vec]:
            return self.helper(src)

    after = passes.inline_functions()(Before)
    assert all(f.func_type != ir.FunctionType.Inline for f in after.functions.values())
    properties = passes.IRPropertySet()
    properties.insert(passes.IRProperty.RegScopeValid)
    assert passes.PropertyVerifierRegistry.verify(properties, after) == []
    caller = next(iter(after.functions.values()))
    # The exact same expanded body is invalid when placed in orchestration.
    assert any(
        "context" in d.message
        for d in verify(caller.body, ir.FunctionType.Orchestration, params=caller.params)
    )


@pytest.mark.parametrize(
    "kind", [ir.FunctionType.Opaque, ir.FunctionType.Orchestration, ir.FunctionType.Graph]
)
@pytest.mark.parametrize("graph_ancestor", [False, True])
@pytest.mark.parametrize("tuple_depth", [0, 1, 2])
def test_explicit_incore_register_region_survives_outlining(kind, graph_ancestor, tuple_depth):
    # The device boundary is already supported by outlining for these owners;
    # RegScope validation must not impose a narrower owner whitelist.
    value = register()
    stmts = [definition(value)]
    for depth in range(tuple_depth):
        packed = ir.Var(f"packed_{depth}", ir.TupleType([value.type]), SPAN)
        stmts.append(ir.AssignStmt(packed, ir.MakeTuple([value], SPAN), SPAN))
        value = packed
    local_body = stmts[0] if len(stmts) == 1 else sequence(*stmts)
    body = ir.InCoreScopeStmt(body=region(local_body), span=SPAN)
    if graph_ancestor:
        body = ir.GraphScopeStmt("graph", body=sequence(body, ir.EvalStmt(integer(0), SPAN)), span=SPAN)
    assert verify(body, kind) == []
    # Keep the scope free of subsequent variable uses while retaining a second
    # statement. Reg locals must not be exported when no external use exists.
    function = ir.Function("kernel", [], [], sequence(body, ir.EvalStmt(integer(0), SPAN)), SPAN, type=kind)
    program = ir.Program([function], "RegTest", SPAN)
    outlined = passes.outline_incore_scopes()(program)
    properties = passes.IRPropertySet()
    properties.insert(passes.IRProperty.RegScopeValid)
    assert passes.PropertyVerifierRegistry.verify(properties, outlined) == []
    kernels = [f for f in outlined.functions.values() if f.func_type == ir.FunctionType.InCore]
    assert len(kernels) == 1
    assert isinstance(kernels[0].body, ir.RegScopeStmt)


@pytest.mark.parametrize("tuple_depth", [1, 2])
@pytest.mark.parametrize("inside_region", [False, True])
def test_terminal_scalar_tuple_is_not_a_fallback_output(tuple_depth, inside_region):
    value = integer(64)
    stmts = []
    for depth in range(tuple_depth):
        packed = ir.Var(f"packed_{depth}", ir.TupleType([value.type]), SPAN)
        stmts.append(ir.AssignStmt(packed, ir.MakeTuple([value], SPAN), SPAN))
        value = packed
    local = stmts[0] if len(stmts) == 1 else sequence(*stmts)
    scope_body = region(local) if inside_region else local
    outer_stmts = [scope_body] if inside_region else stmts
    outer_stmts.append(ir.EvalStmt(integer(0), SPAN))
    function = ir.Function(
        "kernel",
        [],
        [],
        ir.InCoreScopeStmt(body=sequence(*outer_stmts), span=SPAN),
        SPAN,
        type=ir.FunctionType.Orchestration,
    )
    program = ir.Program([function], "RegTest", SPAN)
    properties = passes.IRPropertySet()
    properties.insert(passes.IRProperty.RegScopeValid)
    assert passes.PropertyVerifierRegistry.verify(properties, program) == []
    # Unused tuple temporaries stay local, whether they are defined inside
    # RegScope or directly in the enclosing InCore scope.
    outlined = passes.outline_incore_scopes()(program)
    assert passes.PropertyVerifierRegistry.verify(properties, outlined) == []
    kernel = next(f for f in outlined.functions.values() if f.func_type == ir.FunctionType.InCore)
    assert kernel.return_types == []


def test_terminal_register_region_scalar_tuple_unpacking():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self):
            with pl.at(level=pl.Level.CORE_GROUP):
                with pl.reg_scope():
                    _lo, _hi = (0, 64)

    @pl.program
    class Expected:
        @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
        def main_incore_0(self):
            with pl.reg_scope():
                _lo, _hi = (0, 64)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self):
            self.main_incore_0()

    properties = passes.IRPropertySet()
    properties.insert(passes.IRProperty.RegScopeValid)
    assert passes.PropertyVerifierRegistry.verify(properties, Before) == []
    after = passes.outline_incore_scopes()(Before)
    # Tuple unpacking creates a scalar-containing _tuple_tmp. Outlining must
    # leave it local instead of introducing a return outside RegScope.
    assert passes.PropertyVerifierRegistry.verify(properties, after) == []
    ir.assert_structural_equal(after, Expected)


@pytest.mark.parametrize("used_after", [False, True], ids=["unused-alias", "used-alias"])
def test_register_region_exports_only_live_tile_output(used_after):
    # reg.store mutates the captured Tile even when its result alias is unused.
    # Export that alias only for a real outer use; Reg values stay local in both
    # cases. The old fallback exported the dead alias as well.
    tile_type = ir.TileType([64], DataType.FP32, memory_space=ir.MemorySpace.Vec)
    tile = ir.Var("tile", tile_type, SPAN)
    value = ir.Var("value", ir.RegType(64, DataType.FP32, ir.RegKind.VecReg), SPAN)
    out = ir.Var("out", tile_type, SPAN)
    load = ir.create_op_call("reg.load", [tile, integer(0)], {"lanes": 64}, SPAN)
    store = ir.create_op_call("reg.store", [tile, integer(0), value], {}, SPAN)
    local_body = region(sequence(ir.AssignStmt(value, load, SPAN), ir.AssignStmt(out, store, SPAN)))
    outer_use = out if used_after else integer(0)
    body = sequence(ir.InCoreScopeStmt(body=local_body, span=SPAN), ir.EvalStmt(outer_use, SPAN))
    function = ir.Function("kernel", [tile], [], body, SPAN, type=ir.FunctionType.Orchestration)
    outlined = passes.outline_incore_scopes()(ir.Program([function], "RegTest", SPAN))
    kernel = next(f for f in outlined.functions.values() if f.func_type == ir.FunctionType.InCore)
    if used_after:
        assert len(kernel.return_types) == 1
        assert isinstance(kernel.return_types[0], ir.TileType)
    else:
        assert kernel.return_types == []
    # Dropping a dead return must preserve the write and its captured buffer.
    assert kernel.param_directions == [ir.ParamDirection.InOut]
    kernel_body = kernel.body
    if isinstance(kernel_body, ir.SeqStmts):
        kernel_body = kernel_body.stmts[0]
    assert isinstance(kernel_body, ir.RegScopeStmt)
    assert isinstance(kernel_body.body, ir.SeqStmts)
    stored = kernel_body.body.stmts[1]
    assert isinstance(stored, ir.AssignStmt)
    assert isinstance(stored.value, ir.Call)
    assert stored.value.op.name == ir.get_op("reg.store").name
    assert stored.value.args[0].same_as(kernel.params[0])
    properties = passes.IRPropertySet()
    properties.insert(passes.IRProperty.RegScopeValid)
    assert passes.PropertyVerifierRegistry.verify(properties, outlined) == []


def test_incore_context_is_restored_after_device_boundary():
    device = ir.InCoreScopeStmt(body=region(definition(register("device"))), span=SPAN)
    # A legal device region must not authorize a following orchestration region.
    body = sequence(device, region(definition(register("outside"))))
    diagnostics = verify(body, ir.FunctionType.Orchestration)
    assert len(diagnostics) == 1
    assert "context" in diagnostics[0].message


def test_orchestration_block_is_restored_after_device_boundary():
    device = ir.InCoreScopeStmt(body=region(definition(register("device"))), span=SPAN)
    body = ir.GraphScopeStmt(
        "graph", body=sequence(device, region(definition(register("outside")))), span=SPAN
    )
    diagnostics = verify(body, ir.FunctionType.Opaque)
    assert len(diagnostics) == 1
    assert "context" in diagnostics[0].message


def test_graph_inside_register_region_remains_illegal():
    body = region(ir.GraphScopeStmt("graph", body=sequence(), span=SPAN))
    assert any("Orchestration scopes cannot appear" in d.message for d in verify(body))


def test_final_placement_requires_aiv():
    body = region(definition(register()))
    assert verify(body, ir.FunctionType.AIV, final=True) == []
    for kind in (ir.FunctionType.InCore, ir.FunctionType.AIC):
        assert any("AIV" in d.message for d in verify(body, kind, final=True))


def test_wrong_target():
    backend.set_backend_type(backend.BackendType.Ascend910)
    assert any("A5" in d.message for d in verify(region(definition(register()))))


def test_reg_and_scalar_escape_and_identity_rebinding():
    r = register()
    assert any("escape" in d.message for d in verify(sequence(region(definition(r)), ir.EvalStmt(r, SPAN))))
    s = scalar("local")
    body = sequence(region(ir.AssignStmt(s, integer(1), SPAN)), ir.EvalStmt(s, SPAN))
    assert any("escape" in d.message for d in verify(body))
    # A new outer Scalar with the same spelling does not reuse the local value.
    outer = scalar("local")
    body = sequence(
        region(ir.AssignStmt(s, integer(1), SPAN)),
        ir.AssignStmt(outer, integer(2), SPAN),
        ir.EvalStmt(outer, SPAN),
    )
    assert verify(body) == []


def test_outer_scalar_reassignment_rejected():
    outer = scalar("outer")
    assert any(
        "ownership" in d.message
        for d in verify(region(ir.AssignStmt(outer, integer(1), SPAN)), params=[outer])
    )


def test_nesting_and_unscoped_call():
    assert any("nest" in d.message for d in verify(region(region(definition(register())))))
    assert any("requires RegScope" in d.message for d in verify(definition(register())))


def test_loop_yield_cannot_export_region_value():
    r = register()
    i = scalar("i")
    result = register("result")
    init = register("initial")
    arg = ir.IterArg("carry", r.type, init, SPAN)
    body = region(definition(r))
    loop = ir.ForStmt(
        i, integer(0), integer(4), integer(1), [arg], ir.ControlFlowBody([body], [r], SPAN), [result], SPAN
    )
    assert any("escape" in d.message for d in verify(loop))


def test_builder_constructs_store_as_assignment():
    ib = ir.IRBuilder()
    with ib.function("kernel", type=ir.FunctionType.InCore) as f:
        src = f.param("src", ir.TileType([128], DataType.FP32, memory_space=ir.MemorySpace.Vec))
        with ib.reg_scope():
            value = ib.emit_reg("value", "reg.load", [src, integer(0)], {"lanes": 64})
            out = ib.emit_reg_store("out", src, value)
        ib.emit(ir.EvalStmt(out, SPAN))
    func = f.get_result()
    assert isinstance(func.body, ir.SeqStmts)
    scope = func.body.stmts[0]
    assert isinstance(scope, ir.RegScopeStmt)
    assert isinstance(scope.body, ir.SeqStmts)
    store = scope.body.stmts[1]
    assert isinstance(store, ir.AssignStmt)
    assert isinstance(store.value, ir.Call)
    assert store.value.op.name == ir.get_op("reg.store").name
    ir.assert_structural_equal(store.var.type, src.type)


def test_expand_mixed_kernel_places_register_region_on_aiv():
    backend.set_backend_type(backend.BackendType.Ascend950)
    body = region(definition(register()))
    function = ir.Function("kernel", [], [], body, SPAN, type=ir.FunctionType.InCore)
    program = ir.Program([function], "RegTest", SPAN)
    expanded = passes.expand_mixed_kernel()(program)
    functions = list(expanded.functions.values())
    assert len(functions) == 1
    assert functions[0].func_type == ir.FunctionType.AIV
    assert isinstance(functions[0].body, ir.RegScopeStmt)
    properties = passes.IRPropertySet()
    properties.insert(passes.IRProperty.MixedKernelExpanded)
    assert passes.PropertyVerifierRegistry.verify(properties, expanded) == []


def test_register_only_scope_emits_without_tile_capture():
    backend.set_backend_type(backend.BackendType.Ascend950)
    function = ir.Function("kernel", [], [], region(definition(register())), SPAN, type=ir.FunctionType.AIV)
    program = ir.Program([function], "RegTest", SPAN)
    mlir = codegen.PTOCodegen().generate(program)
    assert "pto.vecscope" in mlir
    assert 'pto.vmi.pset "PAT_ALL" : !pto.vmi.mask<64xpred>' in mlir


def test_local_scalar_if_results_stay_inside_region():
    local, result = scalar("local"), scalar("result")
    branch = ir.IfStmt(
        ir.ConstBool(True, SPAN),
        ir.ControlFlowBody([], [local], SPAN, SPAN),
        ir.ControlFlowBody([], [local], SPAN, SPAN),
        [result],
        SPAN,
    )
    body = region(sequence(ir.AssignStmt(local, integer(1), SPAN), branch, ir.EvalStmt(result, SPAN)))
    assert verify(body) == []


def test_local_scalar_cannot_be_stored_in_external_array():
    local = scalar("local")
    array_type = ir.ArrayType(DataType.INDEX, integer(4))
    external = ir.Var("external", array_type, SPAN)
    result = ir.Var("updated", array_type, SPAN)
    update = ir.create_op_call("array.update_element", [external, integer(0), local], {}, SPAN)
    body = region(sequence(ir.AssignStmt(local, integer(7), SPAN), ir.AssignStmt(result, update, SPAN)))
    assert any("container" in d.message for d in verify(body, params=[external]))


def test_readonly_external_scalar_is_implicitly_captured():
    external = scalar("external")
    local = scalar("local")
    body = region(ir.AssignStmt(local, external, SPAN))
    assert verify(body, params=[external]) == []


@pytest.mark.parametrize("nested", [False, True])
def test_tuple_cannot_hide_register_function_boundary(nested):
    type_ = register().type
    if nested:
        type_ = ir.TupleType([type_])
    param = ir.Var("argument", ir.TupleType([type_]), SPAN)
    assert any("function boundary" in d.message for d in verify(sequence(), params=[param]))


def test_tuple_cannot_hide_local_scalar_escape():
    local = scalar("local")
    packed = ir.Var("packed", ir.TupleType([local.type]), SPAN)
    body = sequence(
        region(
            sequence(
                ir.AssignStmt(local, integer(1), SPAN),
                ir.AssignStmt(packed, ir.MakeTuple([local], SPAN), SPAN),
            )
        ),
        ir.EvalStmt(packed, SPAN),
    )
    assert any("escape" in d.message for d in verify(body))


@pytest.mark.parametrize("control_flow", ["if", "for"])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_register_control_flow_requires_unpacked_values(control_flow, nested, packed):
    r = register()
    initial = r
    statements: list[ir.Stmt] = [definition(r)]
    if packed:
        value = ir.MakeTuple([r], SPAN)
        if nested:
            value = ir.MakeTuple([value], SPAN)
        initial = ir.Var("pair", value.type, SPAN)
        statements.append(ir.AssignStmt(initial, value, SPAN))
    result = ir.Var("result", initial.type, SPAN)
    if control_flow == "if":
        branch = ir.ControlFlowBody([], [initial], SPAN, SPAN)
        flow = ir.IfStmt(ir.ConstBool(True, SPAN), branch, branch, [result], SPAN)
    else:
        carry = ir.IterArg("carry", initial.type, initial, SPAN)
        flow = ir.ForStmt(
            scalar("i"),
            integer(0),
            integer(4),
            integer(1),
            [carry],
            ir.ControlFlowBody([], [carry], SPAN, SPAN),
            [result],
            SPAN,
        )
    statements.extend([flow, ir.EvalStmt(result, SPAN)])
    diagnostics = verify(region(sequence(*statements)))
    # Reject tuples before codegen can lose their components at an SCF join;
    # carrying the unpacked register remains supported.
    if packed:
        assert any("unpack the tuple first" in d.message for d in diagnostics)
    else:
        assert diagnostics == []


@pytest.mark.parametrize(
    "dtype,value", [(DataType.UINT32, -1), (DataType.UINT8, 256), (DataType.UINT32, 65536)]
)
def test_hardware_loop_static_unsigned_stop_is_checked_before_emission(dtype, value):
    loop = ir.ForStmt(
        scalar("i"),
        integer(0),
        ir.ConstInt(value, dtype, SPAN),
        integer(1),
        [],
        ir.ControlFlowBody(sequence(), [], SPAN),
        [],
        SPAN,
        hardware_loop_policy=ir.HardwareLoopPolicy.Require,
    )
    diagnostics = verify(region(loop))
    assert bool(diagnostics) == (value > 65535)


def test_unsigned_wrapping_stop_exceeds_hardware_counter_range():
    dtype = DataType.UINT32
    stop = ir.Sub(ir.ConstInt(0, dtype, SPAN), ir.ConstInt(1, dtype, SPAN), dtype, SPAN)
    loop = ir.ForStmt(
        scalar("i"),
        integer(0),
        stop,
        integer(1),
        [],
        ir.ControlFlowBody(sequence(), [], SPAN),
        [],
        SPAN,
        hardware_loop_policy=ir.HardwareLoopPolicy.Require,
    )
    assert any("65535" in diagnostic.message for diagnostic in verify(region(loop)))


@pytest.mark.parametrize("kind", ["same_width_cast", "widening_cast", "product"])
def test_wrapped_constant_stop_exceeds_hardware_counter_range(kind: str):
    dtype = DataType.UINT32
    if kind == "product":
        stop: ir.Expr = ir.Mul(
            ir.ConstInt(0xFFFFFFFF, dtype, SPAN), ir.ConstInt(0xFFFF0000, dtype, SPAN), dtype, SPAN
        )
    else:
        source_dtype = DataType.INT32 if kind == "same_width_cast" else DataType.INT16
        stop = ir.Cast(ir.ConstInt(-1, source_dtype, SPAN), dtype, SPAN)
    loop = ir.ForStmt(
        scalar("i"),
        integer(0),
        stop,
        integer(1),
        [],
        ir.ControlFlowBody(sequence(), [], SPAN),
        [],
        SPAN,
        hardware_loop_policy=ir.HardwareLoopPolicy.Require,
    )
    assert any("65535" in diagnostic.message for diagnostic in verify(region(loop)))


@pytest.mark.parametrize("narrowed", [0, 65535, 65536])
def test_hardware_loop_checks_stop_after_narrowing_cast(narrowed: int):
    policy = ir.HardwareLoopPolicy.Require
    source = ir.ConstInt((1 << 32) + narrowed, DataType.UINT64, SPAN)
    stop = ir.Cast(source, DataType.UINT32, SPAN)
    body = sequence()
    if narrowed == 0:
        body = ir.ForStmt(
            scalar("inner"),
            integer(0),
            integer(65536),
            integer(1),
            [],
            ir.ControlFlowBody([body], [], SPAN),
            [],
            SPAN,
            hardware_loop_policy=policy,
        )
    loop = ir.ForStmt(
        scalar("outer"),
        integer(0),
        stop,
        integer(1),
        [],
        ir.ControlFlowBody([body], [], SPAN),
        [],
        SPAN,
        hardware_loop_policy=policy,
    )
    diagnostics = verify(region(loop))
    if narrowed > 65535:
        assert any("65535" in diagnostic.message for diagnostic in diagnostics)
    else:
        assert diagnostics == []


@pytest.mark.parametrize("policy", [ir.HardwareLoopPolicy.Auto, ir.HardwareLoopPolicy.Require])
@pytest.mark.parametrize("outer_stop", [0, 1])
@pytest.mark.parametrize("computed", [False, True])
def test_hardware_loop_empty_ancestor_suppresses_only_hardware_limits(outer_stop, policy, computed):
    body = sequence()
    for level in range(5):
        body = ir.ForStmt(
            scalar(f"i{level}"),
            integer(0),
            integer(65536),
            integer(1),
            [],
            ir.ControlFlowBody([body], [], SPAN),
            [],
            SPAN,
            hardware_loop_policy=ir.HardwareLoopPolicy.Require,
        )
    body = ir.ForStmt(
        scalar("outer"),
        ir.Add(integer(0), integer(0), DataType.INDEX, SPAN)
        if computed and policy == ir.HardwareLoopPolicy.Auto
        else integer(0),
        ir.Sub(integer(outer_stop + 1), integer(1), DataType.INDEX, SPAN)
        if computed
        else integer(outer_stop),
        ir.Add(integer(0), integer(1), DataType.INDEX, SPAN)
        if computed and policy == ir.HardwareLoopPolicy.Auto
        else integer(1),
        [],
        ir.ControlFlowBody([body], [], SPAN),
        [],
        SPAN,
        hardware_loop_policy=policy,
    )
    diagnostics = verify(region(body))
    assert bool(diagnostics) == bool(outer_stop)


@pytest.mark.parametrize("value", [-129, 128])
def test_signed_stop_source_width_does_not_restrict_admission(value):
    loop = ir.ForStmt(
        scalar("i"),
        integer(0),
        ir.ConstInt(value, DataType.INT8, SPAN),
        integer(1),
        [],
        ir.ControlFlowBody(sequence(), [], SPAN),
        [],
        SPAN,
        hardware_loop_policy=ir.HardwareLoopPolicy.Require,
    )
    assert verify(region(loop)) == []


def test_return_inside_hardware_loop_is_rejected_by_ir_verifier():
    loop = ir.ForStmt(
        scalar("i"),
        integer(0),
        integer(2),
        integer(1),
        [],
        ir.ControlFlowBody([ir.ReturnStmt([], SPAN)], [], SPAN),
        [],
        SPAN,
        hardware_loop_policy=ir.HardwareLoopPolicy.Require,
    )
    assert any("ReturnStmt" in d.message for d in verify(region(loop)))


@pytest.mark.parametrize("stmt_type", [ir.BreakStmt, ir.ContinueStmt])
@pytest.mark.parametrize("stop", [0, 2])
def test_hardware_loop_rejects_break_continue_even_when_empty(stmt_type, stop):
    loop = ir.ForStmt(
        scalar("i"),
        integer(0),
        integer(stop),
        integer(1),
        [],
        ir.ControlFlowBody([stmt_type(SPAN)], [], SPAN),
        [],
        SPAN,
        hardware_loop_policy=ir.HardwareLoopPolicy.Require,
    )
    diagnostics = verify(region(loop))
    assert any("is not supported inside hardware_loop" in d.message for d in diagnostics)


@pytest.mark.parametrize("dtype", [DataType.INT32, DataType.INT64])
@pytest.mark.parametrize("stop", [0, 2])
def test_hardware_loop_requires_index_induction_variable(dtype, stop):
    # Raw IR can bypass the DSL's INDEX induction-variable construction.
    loop = ir.ForStmt(
        ir.Var("i", ir.ScalarType(dtype), SPAN),
        integer(0),
        integer(stop),
        integer(1),
        [],
        ir.ControlFlowBody(sequence(), [], SPAN),
        [],
        SPAN,
        hardware_loop_policy=ir.HardwareLoopPolicy.Require,
    )
    assert any("induction variable must have INDEX" in d.message for d in verify(region(loop)))


@pytest.mark.parametrize(
    "start,step",
    [(128, 1), (0, -129)],
)
def test_invalid_auto_ancestor_literals_do_not_hide_hardware_limits(start, step):
    # INT8 narrowing changes 128 to -128 and -129 to 127; neither
    # pre-narrowing comparison can certify that the emitted loop is empty.
    inner = ir.ForStmt(
        scalar("inner"),
        integer(0),
        integer(65536),
        integer(1),
        [],
        ir.ControlFlowBody(sequence(), [], SPAN),
        [],
        SPAN,
        hardware_loop_policy=ir.HardwareLoopPolicy.Require,
    )
    outer = ir.ForStmt(
        scalar("outer"),
        ir.ConstInt(start, DataType.INT8, SPAN),
        integer(1 if step < 0 else 0),
        ir.ConstInt(step, DataType.INT8, SPAN),
        [],
        ir.ControlFlowBody([region(inner)], [], SPAN),
        [],
        SPAN,
    )
    assert any("65535" in d.message for d in verify(outer))


def test_mem_bar_only_allowed_as_scope_statement():
    barrier = ir.create_op_call("reg.mem_bar", [], {"kind": "VST_VLD"}, SPAN)
    assert verify(region(ir.EvalStmt(barrier, SPAN))) == []
    assert any("RegScope" in d.message for d in verify(ir.EvalStmt(barrier, SPAN)))
    assigned = ir.AssignStmt(ir.Var("invalid", barrier.type, SPAN), barrier, SPAN)
    assert any("statement-only" in d.message for d in verify(region(assigned)))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
