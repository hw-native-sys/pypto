# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Codegen tests for ArrayType operations.

Verifies that ``array.create`` / ``array.get_element`` / ``array.update_element``
lower to bare C stack arrays (``dtype name[N]``, no STL dependency — the device
CPU codegen does not pull ``<array>``), and that the SSA-functional
update_element correctly aliases the LHS to the input array so in-place
mutations land on the same backing storage.
"""

import re

import pypto.language as pl
import pytest
from _orchestration_codegen_common import _finalize_handbuilt_for_codegen
from _pto_loc_common import strip_loc
from pypto import codegen, passes
from pypto.jit.decorator import jit
from pypto.pypto_core import DataType, ir
from pypto.runtime import RunConfig


def _generate_orch(src: str) -> str:
    """Parse a program, run codegen-entry passes, and codegen the orchestration func."""
    prog = _finalize_handbuilt_for_codegen(pl.parse_program(src))
    for func in prog.functions.values():
        if func.func_type == ir.FunctionType.Orchestration:
            return codegen.generate_orchestration(prog, func).code
    raise AssertionError("no Orchestration function found in program")


def test_array_create_emits_std_array_declaration():
    src = """
@pl.program
class P:
    @pl.function(type=pl.FunctionType.Orchestration)
    def k(self, x: pl.Tensor[[16], pl.INT32]) -> pl.Tensor[[16], pl.INT32]:
        arr = pl.array.create(8, pl.INT32)
        return x
"""
    code = _generate_orch(src)
    # Bare C array, not std::array — device CPU codegen does not pull in STL.
    assert "#include <array>" not in code
    assert "int32_t arr[8] = {0};" in code


def test_array_write_read_with_constant_index():
    src = """
@pl.program
class P:
    @pl.function(type=pl.FunctionType.Orchestration)
    def k(self, x: pl.Tensor[[16], pl.INT32]) -> pl.Tensor[[16], pl.INT32]:
        arr = pl.array.create(8, pl.INT32)
        arr[0] = 7
        arr[3] = 42
        v0 = arr[0]
        v1 = arr[3]
        return x
"""
    code = _generate_orch(src)
    # Update_element + alias -> in-place writes on the same `arr`
    assert "arr[0] = 7;" in code
    assert "arr[3] = 42;" in code
    # get_element -> scalar reads
    assert "int32_t v0 = arr[0];" in code
    assert "int32_t v1 = arr[3];" in code


def test_array_write_with_dynamic_scalar_index():
    """Writes/reads driven by a runtime scalar index must emit ``arr[i]``."""
    src = """
@pl.program
class P:
    @pl.function(type=pl.FunctionType.Orchestration)
    def k(self, x: pl.Tensor[[16], pl.INT32]) -> pl.Tensor[[16], pl.INT32]:
        arr = pl.array.create(4, pl.INT32)
        i: pl.Scalar[pl.INT32] = 1
        arr[i] = 99
        v = arr[i]
        return x
"""
    code = _generate_orch(src)
    assert "int32_t arr[4] = {0};" in code
    # Update_element with dynamic index
    assert "arr[i] = 99;" in code
    # get_element with dynamic index
    assert "int32_t v = arr[i];" in code


def test_array_sequential_writes_share_backing_storage():
    """Multiple update_element calls must all target the same C variable (no copies)."""
    src = """
@pl.program
class P:
    @pl.function(type=pl.FunctionType.Orchestration)
    def k(self, x: pl.Tensor[[16], pl.INT32]) -> pl.Tensor[[16], pl.INT32]:
        arr = pl.array.create(4, pl.INT32)
        arr[0] = 10
        arr[1] = 20
        arr[2] = 30
        arr[3] = 40
        return x
"""
    code = _generate_orch(src)
    # Exactly one array declaration — all writes alias back to it.
    assert code.count("int32_t arr[4]") == 1
    for i, v in [(0, 10), (1, 20), (2, 30), (3, 40)]:
        assert f"arr[{i}] = {v};" in code


def test_array_codegen_in_for_loop():
    """Array reads/writes inside a for-loop. The array dtype is INT64 to match
    ``pl.range``'s INDEX loop variable — like ``tensor.write``, ``array.update_element``
    requires exact dtype match between the value and the array element type.
    """
    src = """
@pl.program
class P:
    @pl.function(type=pl.FunctionType.Orchestration)
    def k(self, x: pl.Tensor[[16], pl.INT32]) -> pl.Tensor[[16], pl.INT32]:
        arr = pl.array.create(4, pl.INT64)
        for i in pl.range(4):
            arr[i] = i
        return x
"""
    code = _generate_orch(src)
    assert "int64_t arr[4] = {0};" in code
    # for-loop body must contain the update_element write to arr[i]
    assert "arr[i] = i;" in code


# ----------------------------------------------------------------------------
# ForStmt with explicit ArrayType iter_arg — phase-fence carry shape.
#
# Phase-fence carries produce ForStmts with explicit ArrayType iter_args
# (the per-slot TaskId carry that fills N slots of the downstream task's
# ``set_dependencies`` array). The DSL parser does NOT currently promote ``arr`` into a
# loop-carried iter_arg when only ``arr[k] = ...`` writes happen inside the
# loop body — those go through the LHS-alias path of update_element, so the
# array stays in scope without crossing an iter_arg boundary. The phase-fence
# pass produces the iter_arg form deliberately. These tests hand-build that
# IR shape to exercise the codegen path the pass will emit.
# ----------------------------------------------------------------------------


def _classify_carries(program: ir.Program) -> tuple[ir.Program, ir.Function]:
    """Run codegen-entry passes on hand-built orchestration IR.

    Hand-built IR skips the pass pipeline, so MaterializeRuntimeScopes and
    ClassifyIterArgCarry must run explicitly before ``generate_orchestration``.
    """
    with passes.PassContext([]):
        program = passes.classify_iter_arg_carry()(passes.materialize_runtime_scopes()(program))
    for func in program.functions.values():
        if func.func_type == ir.FunctionType.Orchestration:
            return program, func
    raise AssertionError("no Orchestration function found in program")


def _build_array_iter_arg_program(dtype: DataType, extent: int) -> tuple[ir.Program, ir.Function]:
    """Build an orchestration function with an ArrayType[dtype, extent] iter_arg.

    Loop body assigns ``arr[k] = <value>`` where ``value`` depends on dtype:

    * Integer dtype: write the loop var ``k`` (INDEX dtype, compatible with int).
    * TASK_ID dtype: write ``system.task_invalid()`` — the only producer of
      a Scalar[TASK_ID] available without going through a kernel Call.
    """
    from pypto.ir.builder import IRBuilder  # noqa: PLC0415
    from pypto.ir.op import array as ir_array  # noqa: PLC0415

    ib = IRBuilder()
    with ib.function("orch", type=ir.FunctionType.Orchestration) as orch_f:
        x = orch_f.param("x", ir.TensorType([16], DataType.INT64))
        orch_f.return_type(ir.TensorType([16], DataType.INT64))

        arr0 = ib.let("arr0", ir_array.create(extent, dtype))
        k = ib.var("k", ir.ScalarType(DataType.INDEX))
        with ib.for_loop(k, 0, extent, 1) as loop:
            arr_iter = loop.iter_arg("arr_iter", arr0)
            loop.return_var("arr_final")
            if dtype == DataType.TASK_ID:
                value = ib.let(
                    "tid",
                    ir.create_op_call("system.task_invalid", [], {}, ir.Span.unknown()),
                )
            else:
                value = k
            updated = ib.let("upd", ir_array.update_element(arr_iter, k, value))
            ib.set_yield([updated], ir.Span.unknown())
        ib.return_stmt(x)
    program = ir.Program([orch_f.get_result()], "test_array_iter_arg", ir.Span.unknown())
    return _classify_carries(program)


def test_for_stmt_with_int_array_iter_arg_codegen():
    """Hand-built IR: ForStmt whose iter_arg is an ArrayType[INT64, 4].

    Each iteration calls ``array.update_element`` and yields the result as
    the next iter's carry value. An ArrayType carry is in-place-update
    semantics, so codegen reuses the ``array.create`` backing array directly:

    * Exactly one C-stack array declaration (the ``array.create`` result) —
      the iter_arg and return_var alias it, no fresh carry array is emitted.
    * No slot-by-slot copy-in / copy-out and no yield self-copy.
    * In-place writes route through the shared array via the body's
      ``array.update_element`` LHS-alias mechanism.
    """
    import re  # noqa: PLC0415

    program, orch_func = _build_array_iter_arg_program(DataType.INT64, 4)
    code = codegen.generate_orchestration(program, orch_func).code

    # Exactly one INT64[4] array is declared — the array.create result.
    decls = re.findall(r"int64_t\s+(\w+)\[4\]", code)
    assert len(decls) == 1, code
    arr = decls[0]

    # The iter_arg/return_var reuse it: no slot-by-slot copy loop is emitted.
    assert "__init_i" not in code, code
    assert "__yield_i" not in code, code

    # Body write lands in-place on the shared array.
    assert f"{arr}[k] = k;" in code, code

    # No "<arr> = <arr>" self-assign from the yield.
    assert f"{arr} = {arr};" not in code, code


def test_for_stmt_with_task_id_array_iter_arg_codegen():
    """ArrayType[TASK_ID, 4] iter_arg — same shape, opaque-handle dtype.

    Phase-fence lowering materialises this exact form. Codegen must emit
    ``TaskId <name>[4]`` (not a numeric C type) and the in-place
    slot-write pattern.
    """
    import re  # noqa: PLC0415

    program, orch_func = _build_array_iter_arg_program(DataType.TASK_ID, 4)
    code = codegen.generate_orchestration(program, orch_func).code
    # ``array.create`` op codegen must special-case TASK_ID so the
    # declaration uses ``TaskId``, not the ``unknown`` fallback that
    # ``DataType::TASK_ID.ToCTypeString`` would otherwise return.
    assert re.search(r"TaskId\s+\w+\[4\]", code), code
    assert "unknown" not in code, code


def test_array_create_task_id_uses_invalid_sentinel():
    """``array.create(N, TASK_ID)`` lowers to a ``TaskId[N]`` declaration
    plus a per-slot fill with ``TaskId::invalid()``.

    Critical correctness: ``TaskId`` is an opaque handle whose
    "invalid" sentinel is NOT bit-zero. Zero-initialising would silently
    mark every slot as a real "task id 0" reference, causing the runtime
    fence to wait on a bogus dep on the first parallel iteration. The
    legacy codegen explicitly broadcast ``TaskId::invalid()`` over the
    array; this regression test pins the same behaviour for the
    pass-emitted path.
    """
    import re  # noqa: PLC0415

    from pypto.ir.builder import IRBuilder  # noqa: PLC0415
    from pypto.ir.op import array as ir_array  # noqa: PLC0415

    ib = IRBuilder()
    with ib.function("orch", type=ir.FunctionType.Orchestration) as orch_f:
        x = orch_f.param("x", ir.TensorType([16], DataType.INT64))
        orch_f.return_type(ir.TensorType([16], DataType.INT64))
        ib.let("arr", ir_array.create(4, DataType.TASK_ID))
        ib.return_stmt(x)
    orch_func = orch_f.get_result()
    program = ir.Program([orch_func], "test_array_create_task_id", ir.Span.unknown())
    program, orch_func = _classify_carries(program)
    code = codegen.generate_orchestration(program, orch_func).code
    assert re.search(r"TaskId\s+\w+\[4\];", code), code
    # Per-slot init with the invalid sentinel — NOT ``= {0};`` (which
    # would zero-byte-init, valid for integer dtypes but wrong here).
    assert re.search(r"\w+\[__init_i\]\s*=\s*TaskId::invalid\(\);", code), code
    assert "unknown" not in code, code


def test_array_create_int_still_uses_zero_init():
    """Non-TASK_ID dtypes keep the compact ``= {0};`` aggregate-init form
    (zero is a valid value for integer / BOOL arrays).
    """
    import re  # noqa: PLC0415

    from pypto.ir.builder import IRBuilder  # noqa: PLC0415
    from pypto.ir.op import array as ir_array  # noqa: PLC0415

    ib = IRBuilder()
    with ib.function("orch", type=ir.FunctionType.Orchestration) as orch_f:
        x = orch_f.param("x", ir.TensorType([16], DataType.INT32))
        orch_f.return_type(ir.TensorType([16], DataType.INT32))
        ib.let("arr", ir_array.create(8, DataType.INT32))
        ib.return_stmt(x)
    orch_func = orch_f.get_result()
    program = ir.Program([orch_func], "test_array_create_int", ir.Span.unknown())
    program, orch_func = _classify_carries(program)
    code = codegen.generate_orchestration(program, orch_func).code
    assert re.search(r"int32_t\s+\w+\[8\]\s*=\s*\{0\};", code), code


def test_array_get_element_task_id_uses_pto2_task_id_type():
    """``array.get_element`` on a TASK_ID array emits a ``TaskId`` local,
    not the ``unknown`` fallback of ``DataType::ToCTypeString``.
    """
    import re  # noqa: PLC0415

    from pypto.ir.builder import IRBuilder  # noqa: PLC0415
    from pypto.ir.op import array as ir_array  # noqa: PLC0415

    ib = IRBuilder()
    with ib.function("orch", type=ir.FunctionType.Orchestration) as orch_f:
        x = orch_f.param("x", ir.TensorType([16], DataType.INT64))
        orch_f.return_type(ir.TensorType([16], DataType.INT64))
        arr = ib.let("arr", ir_array.create(4, DataType.TASK_ID))
        idx = ir.ConstInt(0, DataType.INT32, ir.Span.unknown())
        ib.let("v", ir_array.get_element(arr, idx))
        ib.return_stmt(x)
    orch_func = orch_f.get_result()
    program = ir.Program([orch_func], "test_array_get_element_task_id", ir.Span.unknown())
    program, orch_func = _classify_carries(program)
    code = codegen.generate_orchestration(program, orch_func).code
    # The local for the get_element result must be ``TaskId``, not ``unknown``.
    assert re.search(r"TaskId\s+v\s*=\s*\w+\[", code), code
    assert "unknown" not in code, code


def _build_nested_array_iter_arg_program(
    dtype: DataType, n_outer: int, n_inner: int
) -> tuple[ir.Program, ir.Function]:
    """Build the Phase-B-target shape: outer SEQ x inner PARALLEL, both with ArrayType iter_args.

    The outer iter_arg's init is a freshly allocated array; the *inner* iter_arg's
    init is the outer iter_arg itself. The inner body writes ``task_invalid()`` /
    a loop var into slot ``branch``. The outer yields the inner's rv (an
    ArrayType-typed value).

    Codegen for this shape must:

    * Declare an OUTER carry array distinct from the init (not aliased — each
      ArrayType iter_arg owns fresh storage, so the alias-closure logic that
      treats inner_rv ~= outer_iter_arg for tensor buffers must NOT fire here).
    * Init-copy the outer carry from the init array.
    * At each outer iter, declare the INNER carry and init-copy slot-by-slot
      from the OUTER carry (not from the initial array).
    * At outer yield, slot-by-slot copy the inner carry back into the outer
      carry so state propagates across iterations.
    """
    from pypto.ir.builder import IRBuilder  # noqa: PLC0415
    from pypto.ir.op import array as ir_array  # noqa: PLC0415

    ib = IRBuilder()
    with ib.function("orch", type=ir.FunctionType.Orchestration) as orch_f:
        x = orch_f.param("x", ir.TensorType([16], DataType.INT64))
        orch_f.return_type(ir.TensorType([16], DataType.INT64))
        arr0 = ib.let("arr0", ir_array.create(n_inner, dtype))
        phase = ib.var("phase", ir.ScalarType(DataType.INDEX))
        with ib.for_loop(phase, 0, n_outer, 1, kind=ir.ForKind.Sequential) as outer:
            outer_arr = outer.iter_arg("outer_arr", arr0)
            outer.return_var("outer_arr_final")
            branch = ib.var("branch", ir.ScalarType(DataType.INDEX))
            with ib.for_loop(branch, 0, n_inner, 1, kind=ir.ForKind.Parallel) as inner:
                inner_arr = inner.iter_arg("inner_arr", outer_arr)
                inner.return_var("inner_arr_final")
                if dtype == DataType.TASK_ID:
                    value = ib.let(
                        "tid",
                        ir.create_op_call("system.task_invalid", [], {}, ir.Span.unknown()),
                    )
                else:
                    value = branch
                updated = ib.let("upd", ir_array.update_element(inner_arr, branch, value))
                ib.set_yield([updated], ir.Span.unknown())
            inner_for = inner.get_result()
            inner_rv = inner_for.return_vars[0]
            ib.set_yield([inner_rv], ir.Span.unknown())
        ib.return_stmt(x)
    program = ir.Program([orch_f.get_result()], "test_nested_array_iter_arg", ir.Span.unknown())
    return _classify_carries(program)


def test_nested_seq_parallel_task_id_array_carry_codegen():
    """Nested shape: outer SEQ x inner PARALLEL ArrayType[TASK_ID, N] carry.

    An ArrayType carry is in-place-update semantics, so all SSA renames of
    the logical array (the ``array.create`` result, the outer carry, the
    inner carry) collapse onto one C-stack array. Pins: (1) TaskId, not
    'unknown'; (2) exactly one backing array, declared with the
    ``TaskId::invalid()`` sentinel; (3) no copy-in / copy-out / yield
    self-copy between distinct arrays.
    """
    import re  # noqa: PLC0415

    n_outer = 3
    n_inner = 4
    program, orch_func = _build_nested_array_iter_arg_program(DataType.TASK_ID, n_outer, n_inner)
    code = codegen.generate_orchestration(program, orch_func).code

    # No fallback "unknown" dtype anywhere.
    assert "unknown" not in code, code

    # Exactly one TaskId[N] array — the array.create result, reused by
    # both loop carries.
    decls = re.findall(rf"TaskId\s+(\w+)\[{n_inner}\]", code)
    assert len(decls) == 1, code
    arr = decls[0]
    # ``array.create``'s output must use the invalid sentinel — anything
    # else (notably ``= {0};``) silently produces a "task id 0" reference
    # and breaks the runtime fence.
    assert re.search(rf"{arr}\[__init_i\]\s*=\s*TaskId::invalid\(\);", code), code

    # No slot-by-slot copy-in / copy-out between distinct arrays — the carries
    # alias the single backing array.
    assert not re.search(r"(\w+)\[__init_i\] = (\w+)\[__init_i\];", code), code
    assert "__yield_i" not in code, code

    # Inner body write lands in-place on the shared array.
    assert re.search(rf"{arr}\[branch\]\s*=\s*tid;", code), code

    # No "<arr> = <arr>;" self-assignment.
    assert f"{arr} = {arr};" not in code, code


def test_nested_seq_parallel_int_array_carry_codegen():
    """Same nested shape with INT64 dtype — the non-TASK_ID branch of
    ``array.create``'s codegen, with the same single-backing-array reuse."""
    import re  # noqa: PLC0415

    program, orch_func = _build_nested_array_iter_arg_program(DataType.INT64, 3, 4)
    code = codegen.generate_orchestration(program, orch_func).code
    # Exactly one INT64[4] array — the array.create result, reused by both
    # loop carries; no copy-in / copy-out loops.
    decls = re.findall(r"int64_t\s+(\w+)\[4\]", code)
    assert len(decls) == 1, code
    arr = decls[0]
    assert "__init_i" not in code, code
    assert "__yield_i" not in code, code
    assert f"{arr}[branch] = branch;" in code, code


# ============================================================================
# InCore (.pto) codegen — ArrayType lowers to PTOAS !pto.local_array
# ============================================================================


def _generate_pto(program_cls) -> str:
    """Run the Default pass pipeline + PTOCodegen on the first function.

    Mirrors PTOAS's on-core stack array ops: ``array.create`` ->
    ``pto.declare_local_array``, ``array.get_element`` -> ``pto.local_array_get``,
    ``array.update_element`` -> ``pto.local_array_set``.
    """
    from pypto import backend  # noqa: PLC0415
    from pypto.backend import BackendType  # noqa: PLC0415
    from pypto.ir.pass_manager import OptimizationStrategy, PassManager  # noqa: PLC0415

    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)

    pm = PassManager.get_strategy(OptimizationStrategy.Default)
    optimized = pm.run_passes(program_cls)
    funcs = list(optimized.functions.values())
    assert funcs, "program has no functions"
    single = ir.Program([funcs[0]], funcs[0].name, optimized.span)
    return codegen.PTOCodegen().generate(single)


def test_incore_array_declare_set_get_lower_to_local_array():
    """Constant-index set/get/read-back lower to declare/set/get on the same SSA."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def k(
            self,
            x: pl.Tensor[[16, 16], pl.FP32],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            arr = pl.array.create(8, pl.INT32)
            arr[0] = 5
            arr[1] = arr[0]  # get result flows in as the set value (in-place rebind)
            t: pl.Tile[[16, 16], pl.FP32] = pl.load(x, [0, 0], [16, 16])
            o: pl.Tensor[[16, 16], pl.FP32] = pl.store(t, [0, 0], out)
            return o

    mlir = _generate_pto(Prog)
    # One declaration with the PTOAS local_array type.
    decl = [ln for ln in mlir.splitlines() if "pto.declare_local_array" in ln]
    assert len(decl) == 1, mlir
    assert "-> !pto.local_array<8xi32>" in decl[0], mlir
    array_ssa = decl[0].split("=")[0].strip()

    # set / get / set all reference the SAME array SSA — update_element is lowered
    # to in-place mutation, not a copy.
    set_lines = [ln for ln in mlir.splitlines() if "pto.local_array_set" in ln]
    get_lines = [ln for ln in mlir.splitlines() if "pto.local_array_get" in ln]
    assert len(set_lines) == 2, mlir
    assert len(get_lines) == 1, mlir
    for ln in set_lines + get_lines:
        assert array_ssa in ln, ln
        assert ": !pto.local_array<8xi32>" in ln, ln
    assert strip_loc(get_lines[0]).endswith("-> i32"), get_lines[0]
    # The get rvalue is the value operand of the second set.
    get_result = get_lines[0].split("=")[0].strip()
    assert get_result in set_lines[1], (get_lines[0], set_lines[1])


def test_incore_array_dynamic_index_casts_to_index_and_value_to_elem_dtype():
    """A loop-var (index) subscript and an index-typed value both get arith casts."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def k(
            self,
            x: pl.Tensor[[16, 16], pl.FP32],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            arr = pl.array.create(8, pl.INT32)
            for i in pl.range(8):
                arr[i] = i  # index-typed value into an i32 array
            t: pl.Tile[[16, 16], pl.FP32] = pl.load(x, [0, 0], [16, 16])
            o: pl.Tensor[[16, 16], pl.FP32] = pl.store(t, [0, 0], out)
            return o

    mlir = _generate_pto(Prog)
    set_line = next(ln for ln in mlir.splitlines() if "pto.local_array_set" in ln)
    # Subscript is the raw loop index (already `index`-typed → no extra cast),
    # value is index-cast to i32 to match the element dtype.
    assert "arith.index_cast" in mlir and " to i32" in mlir, mlir
    assert ": !pto.local_array<8xi32>, i32" in set_line, set_line


def test_incore_array_if_else_assignment_shares_one_backing():
    """Writing the array in both if/else branches mutates one backing array.

    The merged value is NOT an scf.if result — both branches `local_array_set`
    the same `declare_local_array` SSA, and the read after the IfStmt resolves
    to it.
    """

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def k(
            self,
            cond_t: pl.Tensor[[1, 8], pl.INT32],
            x: pl.Tensor[[16, 16], pl.FP32],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            cond_tile: pl.Tile[[1, 8], pl.INT32] = pl.load(cond_t, [0, 0], [1, 8])
            c: pl.Scalar[pl.INT32] = pl.tile.read(cond_tile, [0, 0])
            arr = pl.array.create(4, pl.INT32)
            if c > 0:
                arr[0] = c
            else:
                arr[0] = 1
            sel: pl.Scalar[pl.INT32] = arr[0]
            row: pl.Scalar[pl.INDEX] = pl.cast(sel, pl.INDEX)
            t: pl.Tile[[16, 16], pl.FP32] = pl.load(x, [0, 0], [16, 16])
            return pl.store(t, [row, 0], out)

    mlir = _generate_pto(Prog)
    # Exactly one declaration; the array carries no scf.if result.
    decl = [ln for ln in mlir.splitlines() if "pto.declare_local_array" in ln]
    assert len(decl) == 1, mlir
    array_ssa = decl[0].split("=")[0].strip()
    if_line = next(ln for ln in mlir.splitlines() if "scf.if" in ln)
    assert "->" not in if_line, f"array must not become an scf.if result: {if_line}"
    # Both branches write the SAME backing array.
    set_lines = [ln for ln in mlir.splitlines() if "pto.local_array_set" in ln]
    assert len(set_lines) == 2, mlir
    assert all(array_ssa in ln for ln in set_lines), set_lines
    # The post-if read resolves to the same array.
    get_line = next(ln for ln in mlir.splitlines() if "pto.local_array_get" in ln)
    assert array_ssa in get_line, get_line


def test_incore_array_nested_if_in_loop_shares_one_backing():
    """An if-assignment nested in a loop still targets one backing array."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def k(
            self,
            x: pl.Tensor[[16, 16], pl.FP32],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            arr = pl.array.create(8, pl.INT32)
            for i in pl.range(8):
                if i < 4:
                    arr[i] = i
                else:
                    arr[i] = 0
            t: pl.Tile[[16, 16], pl.FP32] = pl.load(x, [0, 0], [16, 16])
            return pl.store(t, [0, 0], out)

    mlir = _generate_pto(Prog)
    decl = [ln for ln in mlir.splitlines() if "pto.declare_local_array" in ln]
    assert len(decl) == 1, mlir
    array_ssa = decl[0].split("=")[0].strip()
    lines = mlir.splitlines()
    # scf.for encloses an scf.if with two array writes on the same backing array.
    assert any("scf.for" in ln for ln in lines), mlir
    assert any("scf.if" in ln for ln in lines), mlir
    set_lines = [ln for ln in lines if "pto.local_array_set" in ln]
    assert len(set_lines) == 2, mlir
    assert all(array_ssa in ln for ln in set_lines), set_lines


def test_incore_array_loop_build_then_dynamic_read():
    """A loop fills the array; a later dynamic read drives the store offset."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def k(
            self,
            idx_t: pl.Tensor[[1, 8], pl.INT32],
            x: pl.Tensor[[16, 16], pl.FP32],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            arr = pl.array.create(8, pl.INT32)
            for i in pl.range(8):
                arr[i] = i
            idx_tile: pl.Tile[[1, 8], pl.INT32] = pl.load(idx_t, [0, 0], [1, 8])
            j: pl.Scalar[pl.INT32] = pl.tile.read(idx_tile, [0, 0])
            sel: pl.Scalar[pl.INT32] = arr[j]
            row: pl.Scalar[pl.INDEX] = pl.cast(sel, pl.INDEX)
            t: pl.Tile[[16, 16], pl.FP32] = pl.load(x, [0, 0], [16, 16])
            return pl.store(t, [row, 0], out)

    mlir = _generate_pto(Prog)
    decl = [ln for ln in mlir.splitlines() if "pto.declare_local_array" in ln]
    assert len(decl) == 1, mlir
    array_ssa = decl[0].split("=")[0].strip()
    # Loop-body write and the post-loop dynamic read both target one array.
    set_line = next(ln for ln in mlir.splitlines() if "pto.local_array_set" in ln)
    get_line = next(ln for ln in mlir.splitlines() if "pto.local_array_get" in ln)
    assert array_ssa in set_line and array_ssa in get_line, (set_line, get_line)
    # The read index used by local_array_get is the dynamic tile.read scalar,
    # cast to index — assert the cast appears right before the get, not anywhere.
    import re  # noqa: PLC0415

    lines = mlir.splitlines()
    get_pos = next(i for i, ln in enumerate(lines) if "pto.local_array_get" in ln)
    get_ctx = "\n".join(lines[max(0, get_pos - 4) : get_pos + 1])
    assert re.search(r"arith\.index_cast .* to index", get_ctx), get_ctx


def _compile_orch(program_cls) -> str:
    """Run the Default pass pipeline + orchestration codegen.

    Unlike ``_generate_orch``, this goes through ConvertToSSA, so an array
    rebound under an ``if`` reaches codegen as a real ``IfStmt`` ArrayType
    return_var (a phi) rather than a single straight-line Var.
    """
    from pypto import backend  # noqa: PLC0415
    from pypto.backend import BackendType  # noqa: PLC0415
    from pypto.ir.pass_manager import OptimizationStrategy, PassManager  # noqa: PLC0415

    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)

    pm = PassManager.get_strategy(OptimizationStrategy.Default)
    optimized = pm.run_passes(program_cls)
    for func in optimized.functions.values():
        if func.func_type == ir.FunctionType.Orchestration:
            return codegen.generate_orchestration(optimized, func).code
    raise AssertionError("no Orchestration function found in program")


@pytest.mark.parametrize("dtype", ["INT32", "TASK_ID"])
def test_orch_ignored_array_create(dtype: str):
    """A standalone array creation must not emit an unnamed array or an initializer."""
    prog = pl.parse_program(f"""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[16], pl.INT32]):
        pl.array.create(4, pl.{dtype})
""")
    code = _compile_orch(prog)
    assert not re.search(r"(?:TaskId|int32_t)\s*\[4\]", code), code
    assert "__init_i" not in code, code


@pytest.mark.parametrize("dtype", ["INT32", "TASK_ID"])
def test_orch_ignored_inline_array_read(dtype: str):
    """Inlining an ignored return keeps the array lookup but has no local to declare."""
    prog = pl.parse_program(f"""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.Inline)
    def stage(self, seed: pl.Scalar[pl.{dtype}]) -> pl.Scalar[pl.{dtype}]:
        carry = pl.array.create(1, pl.{dtype})
        carry[0] = seed
        return carry[0]

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[16], pl.INT32], seed: pl.Scalar[pl.{dtype}]):
        self.stage(seed)
""")
    code = _compile_orch(prog)
    assert re.search(r"\(void\)\w+\[0\];", code), code
    assert not re.search(r"(?:TaskId|int32_t)\s*=", code), code


def test_orch_array_store_under_runtime_predicate_shares_one_backing():
    """A runtime-predicated array store mutates the one backing C-stack array.

    ConvertToSSA gives the ``if`` an ArrayType return_var (the array is rebound
    in one branch only). An ArrayType SSA value names a backing array rather
    than a copyable value, so the phi must be *aliased* onto that array — a raw
    C array is not assignable, and declaring one from its type is impossible.
    Orchestration counterpart of
    ``test_incore_array_if_else_assignment_shares_one_backing``.
    """

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            n_live: pl.Tensor[[1], pl.INT32],
            out: pl.Out[pl.Tensor[[16], pl.INT32]],
        ) -> pl.Tensor[[16], pl.INT32]:
            n: pl.Scalar[pl.INT32] = pl.read(n_live, [0])
            arr = pl.array.create(8, pl.INT32)
            for i in pl.range(8):
                if i < n:
                    arr[i] = i
            v: pl.Scalar[pl.INT32] = arr[0]
            pl.write(out, [0], v)
            return out

    code = _compile_orch(Prog)
    # Exactly one backing declaration — the phi adds none.
    decls = [ln for ln in code.splitlines() if "int32_t arr[8]" in ln]
    assert len(decls) == 1, code
    # The predicated write lands in place on that array...
    assert "arr[i] = i;" in code, code
    # ...and the post-if read resolves to the same array, not to a phi copy.
    assert "arr[0]" in code, code
    # No slot-by-slot copy loop was emitted for the phi (nothing to copy).
    assert "__yield_i" not in code, code


def test_orch_array_store_under_runtime_predicate_without_loop():
    """The predicate alone triggers the phi — the enclosing loop is incidental."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            n_live: pl.Tensor[[1], pl.INT32],
            out: pl.Out[pl.Tensor[[16], pl.INT32]],
        ) -> pl.Tensor[[16], pl.INT32]:
            n: pl.Scalar[pl.INT32] = pl.read(n_live, [0])
            arr = pl.array.create(8, pl.INT32)
            if n > 0:
                arr[0] = 7
            v: pl.Scalar[pl.INT32] = arr[0]
            pl.write(out, [0], v)
            return out

    code = _compile_orch(Prog)
    decls = [ln for ln in code.splitlines() if "int32_t arr[8]" in ln]
    assert len(decls) == 1, code
    assert "arr[0] = 7;" in code, code


def test_orch_array_store_in_both_branches_shares_one_backing():
    """Writing in both branches still targets the single backing array."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            n_live: pl.Tensor[[1], pl.INT32],
            out: pl.Out[pl.Tensor[[16], pl.INT32]],
        ) -> pl.Tensor[[16], pl.INT32]:
            n: pl.Scalar[pl.INT32] = pl.read(n_live, [0])
            arr = pl.array.create(8, pl.INT32)
            if n > 0:
                arr[0] = 7
            else:
                arr[0] = 1
            v: pl.Scalar[pl.INT32] = arr[0]
            pl.write(out, [0], v)
            return out

    code = _compile_orch(Prog)
    decls = [ln for ln in code.splitlines() if "int32_t arr[8]" in ln]
    assert len(decls) == 1, code
    # Both branch writes name the same array.
    assert "arr[0] = 7;" in code, code
    assert "arr[0] = 1;" in code, code


def test_orch_array_store_under_nested_if_shares_one_backing():
    """An array updated under a *nested* runtime `if` still resolves to one array.

    The outer `if`'s phi yields the inner `if`'s phi, not an
    ``array.update_element`` result. Resolution therefore has to run at yield
    time, once the inner statement has bound its own return_var — pre-scanning
    the outer branch for update_element chains would not find one.
    """

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            n_live: pl.Tensor[[1], pl.INT32],
            out: pl.Out[pl.Tensor[[16], pl.INT32]],
        ) -> pl.Tensor[[16], pl.INT32]:
            n: pl.Scalar[pl.INT32] = pl.read(n_live, [0])
            arr = pl.array.create(8, pl.INT32)
            if n > 0:
                if n > 1:
                    arr[0] = 7
            v: pl.Scalar[pl.INT32] = arr[0]
            pl.write(out, [0], v)
            return out

    code = _compile_orch(Prog)
    decls = [ln for ln in code.splitlines() if "int32_t arr[8]" in ln]
    assert len(decls) == 1, code
    assert "arr[0] = 7;" in code, code
    assert "__yield_i" not in code, code


def test_orch_array_store_in_loop_inside_if_shares_one_backing():
    """A loop nested in an `if` branch also resolves back to the one array.

    Here the outer `if`'s phi yields the ForStmt's ArrayType return_var — a
    second nested-control-flow shape the yield-time resolution must cover.
    """

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            n_live: pl.Tensor[[1], pl.INT32],
            out: pl.Out[pl.Tensor[[16], pl.INT32]],
        ) -> pl.Tensor[[16], pl.INT32]:
            n: pl.Scalar[pl.INT32] = pl.read(n_live, [0])
            arr = pl.array.create(8, pl.INT32)
            if n > 0:
                for i in pl.range(4):
                    arr[i] = i
            v: pl.Scalar[pl.INT32] = arr[0]
            pl.write(out, [0], v)
            return out

    code = _compile_orch(Prog)
    decls = [ln for ln in code.splitlines() if "int32_t arr[8]" in ln]
    assert len(decls) == 1, code
    assert "arr[i] = i;" in code, code


def test_orch_array_created_inside_branch_is_rejected_with_user_error():
    """A per-branch array cannot back the phi — reject it with an actionable message.

    Each branch creates its own storage, so the two branches resolve to
    different backing arrays and there is nothing single to bind the phi onto.
    That is a user-expressible construct orchestration cannot lower, so it must
    surface as a ValueError naming the fix, not as an internal assertion about a
    type the author never wrote.
    """

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            n_live: pl.Tensor[[1], pl.INT32],
            out: pl.Out[pl.Tensor[[16], pl.INT32]],
        ) -> pl.Tensor[[16], pl.INT32]:
            n: pl.Scalar[pl.INT32] = pl.read(n_live, [0])
            if n > 0:
                arr = pl.array.create(8, pl.INT32)
                arr[0] = 7
            else:
                arr = pl.array.create(8, pl.INT32)
                arr[0] = 1
            v: pl.Scalar[pl.INT32] = arr[0]
            pl.write(out, [0], v)
            return out

    with pytest.raises(ValueError, match="different array in each branch"):
        _compile_orch(Prog)


def test_orch_task_id_array_store_under_runtime_predicate():
    """A predicated TaskId publish stays readable as a dependency afterwards.

    The shape the DSL documents for handing a TaskId between orchestration
    phases: publish into a ``pl.array`` of TASK_ID under a runtime guard, then
    depend on a slot of it. The phi must alias the backing array or the
    consumer's ``deps=[...]`` would read an array nothing wrote.
    """

    rows, cols, tile_r = 64, 16, 16

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            x: pl.Tensor[[rows, cols], pl.FP32],
            n_live: pl.Tensor[[1], pl.INT32],
            out: pl.Out[pl.Tensor[[rows, cols], pl.FP32]],
        ) -> pl.Tensor[[rows, cols], pl.FP32]:
            n: pl.Scalar[pl.INT32] = pl.read(n_live, [0])
            tids = pl.array.create(4, pl.TASK_ID)
            with pl.manual_scope():
                for g in pl.parallel(4):
                    row: pl.Scalar[pl.INDEX] = g * tile_r
                    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prod") as tid:
                        t: pl.Tile[[tile_r, cols], pl.FP32] = pl.load(x, [row, 0], [tile_r, cols])
                        r: pl.Tile[[tile_r, cols], pl.FP32] = pl.add(t, t)
                        out = pl.store(r, [row, 0], out)
                    if g < n:
                        tids[g] = tid
                for g2 in pl.parallel(4):
                    row2: pl.Scalar[pl.INDEX] = g2 * tile_r
                    with pl.at(level=pl.Level.CORE_GROUP, name_hint="cons", deps=[tids[g2]]):
                        t2: pl.Tile[[tile_r, cols], pl.FP32] = pl.load(x, [row2, 0], [tile_r, cols])
                        r2: pl.Tile[[tile_r, cols], pl.FP32] = pl.add(t2, t2)
                        out = pl.store(r2, [row2, 0], out)
            return out

    code = _compile_orch(Prog)
    decls = [ln for ln in code.splitlines() if "TaskId tids[4]" in ln]
    assert len(decls) == 1, code
    # The guarded publish writes the backing array in place...
    assert "tids[g] = " in code, code
    # ...and the consumer's dependency reads a slot of that same array.
    assert "tids[g2]" in code, code


def _assert_same_cpp_block(code: str, decl_line: str, use_line: str) -> None:
    """Assert ``use_line`` is still inside the C++ block that ``decl_line`` opens in.

    A ``SIMPLER_SCOPE`` expands to a real braced block, so a local declared
    inside one is out of scope after its closing brace. Walk the brace depth
    between the two lines: it must never drop below the declaration's level.
    """
    lines = code.splitlines()
    decl_idx = next((i for i, ln in enumerate(lines) if decl_line in ln), None)
    use_idx = next((i for i, ln in enumerate(lines) if use_line in ln), None)
    assert decl_idx is not None, f"declaration {decl_line!r} not emitted:\n{code}"
    assert use_idx is not None, f"use {use_line!r} not emitted:\n{code}"
    assert decl_idx < use_idx, f"{use_line!r} precedes its declaration:\n{code}"

    depth = 0
    for ln in lines[decl_idx + 1 : use_idx + 1]:
        depth += ln.count("{") - ln.count("}")
        assert depth >= 0, f"{use_line!r} is emitted after the block declaring {decl_line!r} closed:\n{code}"


def test_orch_task_id_array_store_from_nested_scope():
    """A TaskId published from a nested ``pl.scope()`` reaches the outer array.

    The producer sits one runtime scope below the ``pl.array.create`` — the
    shape a kernel gets when it opens a ``pl.scope()`` to bound a scratch
    tensor's lifetime. The slot write is emitted where the TaskId is live, and
    the enclosing loop's array carry must survive the scope's closing brace so
    the yield still recognises it as an array (previously it fell through to
    the scalar-yield path and aborted with "scalar yield to array carry must
    resolve to a TaskId variable registered in manual_task_id_map_").
    """

    rows, cols, tile_r = 64, 16, 16

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
        def main(
            self,
            x: pl.Tensor[[rows, cols], pl.FP32],
            out: pl.Out[pl.Tensor[[rows, cols], pl.FP32]],
        ) -> pl.Tensor[[rows, cols], pl.FP32]:
            with pl.scope():
                tids = pl.array.create(4, pl.TASK_ID)
                for g in pl.parallel(4):
                    row: pl.Scalar[pl.INDEX] = g * tile_r
                    with pl.scope():
                        scratch: pl.Tensor[[tile_r, cols], pl.FP32] = pl.create_tensor(
                            [tile_r, cols], dtype=pl.FP32
                        )
                        with pl.at(level=pl.Level.CORE_GROUP, name_hint="prod") as tid:
                            t: pl.Tile[[tile_r, cols], pl.FP32] = pl.load(x, [row, 0], [tile_r, cols])
                            scratch = pl.store(pl.add(t, t), [0, 0], scratch)
                        tids[g] = tid
                for g2 in pl.parallel(4):
                    row2: pl.Scalar[pl.INDEX] = g2 * tile_r
                    with pl.at(level=pl.Level.CORE_GROUP, name_hint="cons", deps=[tids[g2]]):
                        t2: pl.Tile[[tile_r, cols], pl.FP32] = pl.load(x, [row2, 0], [tile_r, cols])
                        out = pl.store(pl.add(t2, t2), [row2, 0], out)
            return out

    code = _compile_orch(Prog)

    decls = [ln for ln in code.splitlines() if "TaskId tids[4]" in ln]
    assert len(decls) == 1, code
    # The publish is emitted inside the nested scope, where the producer TaskId
    # local is still declared — not after its closing brace.
    producer = re.search(r"TaskId\s+(\w+)\s*=\s*task_\d+_outs\.task_id\(\);", code)
    assert producer, code
    _assert_same_cpp_block(code, f"TaskId {producer.group(1)} =", f"tids[g] = {producer.group(1)};")
    # The consumer still reads a slot of the same backing array.
    assert "tids[g2]" in code, code


def test_orch_task_id_array_store_after_nested_scope_closed_is_rejected():
    """Publishing a TaskId after its ``pl.scope()`` closed is a user error.

    The slot write would name a C++ local that died at the scope's closing
    brace. Codegen used to accept it and emit orchestration the host compiler
    rejects with ``'<tid>' was not declared in this scope`` — a failure
    ``--compile-only`` never reaches. Diagnose it here instead, pointing at the
    fix (see ``test_orch_task_id_array_store_from_nested_scope``).
    """

    rows, cols, tile_r = 64, 16, 16

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
        def main(
            self,
            x: pl.Tensor[[rows, cols], pl.FP32],
            out: pl.Out[pl.Tensor[[rows, cols], pl.FP32]],
        ) -> pl.Tensor[[rows, cols], pl.FP32]:
            with pl.scope():
                tids = pl.array.create(4, pl.TASK_ID)
                for g in pl.parallel(4):
                    row: pl.Scalar[pl.INDEX] = g * tile_r
                    with pl.scope():
                        scratch: pl.Tensor[[tile_r, cols], pl.FP32] = pl.create_tensor(
                            [tile_r, cols], dtype=pl.FP32
                        )
                        with pl.at(level=pl.Level.CORE_GROUP, name_hint="prod") as tid:
                            t: pl.Tile[[tile_r, cols], pl.FP32] = pl.load(x, [row, 0], [tile_r, cols])
                            scratch = pl.store(pl.add(t, t), [0, 0], scratch)
                    tids[g] = tid
                for g2 in pl.parallel(4):
                    row2: pl.Scalar[pl.INDEX] = g2 * tile_r
                    with pl.at(level=pl.Level.CORE_GROUP, name_hint="cons", deps=[tids[g2]]):
                        t2: pl.Tile[[tile_r, cols], pl.FP32] = pl.load(x, [row2, 0], [tile_r, cols])
                        out = pl.store(pl.add(t2, t2), [row2, 0], out)
            return out

    with pytest.raises(ValueError) as excinfo:
        _compile_orch(Prog)

    msg = str(excinfo.value)
    assert "tid" in msg, msg
    assert "after the `pl.scope()` that produced it has closed" in msg, msg
    assert "Move the store inside that `pl.scope()`" in msg, msg


def test_orch_task_id_phi_from_if_is_publishable_to_array():
    """A TaskId merged by an ``if`` stays live after the branches close.

    The phi is declared *outside* the branches and each arm's yield assigns
    into it, so publishing it into a ``pl.array`` afterwards names a live C++
    local — unlike a producer id left behind in a closed scope. Codegen must
    seed the phi with the sentinel and register it, so the publish resolves
    instead of tripping the closed-scope diagnostic.
    """

    rows, cols, tile_r = 128, 16, 16

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def stripe(
            self,
            data: pl.Tensor[[rows, cols], pl.FP32],
            row_offset: pl.Scalar[pl.INDEX],
            out: pl.Out[pl.Tensor[[rows, cols], pl.FP32]],
        ) -> pl.Tensor[[rows, cols], pl.FP32]:
            t: pl.Tile[[tile_r, cols], pl.FP32] = pl.load(data, [row_offset, 0], [tile_r, cols])
            return pl.store(pl.add(t, 1.0), [row_offset, 0], out)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            data: pl.Tensor[[rows, cols], pl.FP32],
            out: pl.Out[pl.Tensor[[rows, cols], pl.FP32]],
        ) -> pl.Tensor[[rows, cols], pl.FP32]:
            with pl.manual_scope():
                tids = pl.array.create(4, pl.TASK_ID)
                for branch in pl.parallel(4):
                    row: pl.Scalar[pl.INDEX] = branch * tile_r
                    if branch >= 2:
                        out, tid = pl.submit(self.stripe, data, row, out)
                    else:
                        out, tid = pl.submit(self.stripe, data, row, out, deps=[tids])
                    tids[branch] = tid
            return out

    code = _compile_orch(Prog)

    # The phi is seeded with the sentinel at the enclosing level, so an arm that
    # leaves it unassigned yields an invalid id rather than reading garbage.
    phi = re.search(r"TaskId\s+(\w*tid\w*)\s*=\s*TaskId::invalid\(\);", code)
    assert phi, code
    # ...and the publish after the branches close resolves to that same local.
    assert f"tids[branch] = {phi.group(1)};" in code or f"tids[branch] = {phi.group(1)}" in code, code


@pytest.mark.parametrize(
    "control_flow",
    ["for i in pl.range(2)", "for i in pl.parallel(2)", "if flag > 0"],
    ids=["sequential", "parallel", "if_phi"],
)
def test_orch_task_id_yield_after_nested_scope_closed_is_rejected(control_flow):
    """A live carry cannot be assigned a producer local from a closed scope."""
    prog = pl.parse_program(f"""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
    def main(
        self, x: pl.Tensor[[64], pl.FP32], flag: pl.Scalar[pl.INT64]
    ):
        tids = pl.array.create(1, pl.TASK_ID)
        dep = pl.system.task_invalid()
        {control_flow}:
            with pl.scope():
                dep = pl.system.task_dummy(deps=[])
            # Keep the implicit yield outside the producer's scope.
            _fence = pl.system.task_dummy(deps=[])
        tids[0] = dep
""")

    with pytest.raises(ValueError, match="is yielded after") as excinfo:
        _compile_orch(prog)

    msg = str(excinfo.value)
    assert "dep" in msg, msg
    assert "after the `pl.scope()` that produced it has closed" in msg, msg
    assert "array declared outside" in msg, msg
    assert "Internal error" not in msg, msg


def test_orch_branch_yield_of_task_id_parameter_is_accepted():
    """A ``pl.Scalar[TASK_ID]`` function parameter stays live across branch yields.

    Parameters are seeded into ``emit_name_map_`` at codegen construction but are
    not producer locals of a nested ``pl.scope()``. Yielding one into an ``if``
    phi must not trip ``FindClosedScopeTaskId`` — the parameter is valid for the
    whole function body.
    """
    prog = pl.parse_program("""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
    def main(
        self,
        x: pl.Tensor[[64], pl.FP32],
        seed: pl.Scalar[pl.TASK_ID],
        flag: pl.Scalar[pl.INT64],
    ):
        dep = seed
        if flag > 0:
            dep = seed
        else:
            dep = seed
        _ = pl.system.task_dummy(deps=[dep])
""")

    code = _compile_orch(prog)
    # Both arms yield the parameter into the phi; the dep edge must name that
    # live id (parameter or phi), never raise the closed-scope diagnostic.
    assert "TaskId::invalid()" in code, code
    assert "task_dummy" in code or "set_dependencies" in code, code


def test_orch_loop_carried_task_id_republished_via_inline_callee():
    """Loop-carried TaskId returned from an inlined callee may re-enter a slot.

    Regression for issue #2677: a TaskId produced inside a nested ``pl.scope()``,
    returned from ``@pl.jit.inline``, and carried across a caller ``pl.range``
    must stay nameable when the next iteration stores it into a ``pl.array`` at
    the callee entry. The closed-scope diagnostic must not false-positive on
    that legal carry — two iterations are the minimum that crosses a closed
    scope.
    """
    torch = pytest.importorskip("torch")

    rows, cols = 16, 128

    @jit.inline(auto_scope=False)
    def stage(out: pl.Tensor[[rows, cols], pl.FP32], incoming: pl.Scalar[pl.TASK_ID]):
        carry = pl.array.create(1, pl.TASK_ID)
        carry[0] = incoming
        with pl.scope():
            with pl.spmd(rows, name_hint="stage_body", deps=[carry[0]]) as body_tid:
                row = pl.tile.get_block_idx()
                out[row : row + 1, 0:cols] = pl.full([1, cols], dtype=pl.FP32, value=1.0)
            carry[0] = body_tid
        return carry[0]

    # Entry must also be auto_scope=False: after InlineFunctions splices the
    # callee, the hand-placed ``pl.scope()`` lives in the orchestration body.
    @jit(auto_scope=False)
    def prog(out: pl.Out[pl.Tensor[[rows, cols], pl.FP32]]):
        dep = pl.system.task_dummy(deps=[])
        for _ in pl.range(2):
            dep = stage(out, dep)
        return out

    # Compile-only: the bug fires in orchestration codegen before any runtime.
    out = torch.empty(rows, cols, dtype=torch.float32)
    prog.compile(out, config=RunConfig(platform="a2a3sim"))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
