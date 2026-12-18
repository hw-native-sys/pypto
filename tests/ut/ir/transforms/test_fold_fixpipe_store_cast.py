# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Legality and placement of the opt-in Ascend950 GM writeback fold."""

import sys
from pathlib import Path

import pypto.language as pl
import pytest
from pypto import backend, ir, passes
from pypto.backend._ptoas_locate import find_ptoas_binary

if __name__ == "__main__":
    # Running the file directly puts only its own directory on the import path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from tests.benchmarks import a5_fixpipe_store_cast as probe
from tests.benchmarks import a5_fixpipe_valid_rows as masked


@pytest.fixture(autouse=True)
def target(request):
    backend.reset_for_testing()
    backend.set_backend_type(getattr(request, "param", backend.BackendType.Ascend950))
    yield
    backend.reset_for_testing()


def _canonical(arm, output_dtype):
    return _before_fold(probe.program(arm, output_dtype))


def _before_fold(program):
    for step in ir.PassManager.get_strategy().passes:
        program = step(program)
        if step.get_name() == "CanonicalizeTileSlice":
            return program
    pytest.fail("Missing slice canonicalization")


def _compile_folded_loop(program, tmp_path, name):
    with passes.PassContext([], enable_fixpipe_store_cast=True):
        ir.compile(
            program,
            output_dir=str(tmp_path),
            backend_type=backend.BackendType.Ascend950,
            skip_ptoas=find_ptoas_binary() is None,
            dump_passes=False,
        )
    (pto,) = tmp_path.rglob(f"{name}.pto")
    text = pto.read_text()
    assert "pto.tcvt " not in text
    assert any("loc=acc, dtype=f32" in line for line in text.splitlines() if "pto.tstore " in line)


def _statements(program: ir.Program, name: str):
    func = program.get_function(name)
    assert func is not None and isinstance(func.body, ir.SeqStmts)
    return func.body.stmts


@pytest.mark.parametrize("output_dtype", ["bf16", "fp16"])
def test_fold_two_windows_and_preserve_properties(output_dtype):
    before = _canonical("vector", output_dtype)
    expected = _canonical("store", output_dtype)
    fold = passes.fold_fixpipe_store_cast()
    assert fold.get_required_properties() == passes.canonicalize_tile_slice().get_produced_properties()
    assert fold.get_required_properties() == fold.get_produced_properties()
    assert fold.get_invalidated_properties().empty()
    after = fold(before)
    ir.assert_structural_equal(after, expected)
    ir.assert_structural_equal(fold(after), after)
    old_body = _statements(before, "windows")
    new_body = _statements(after, "windows")
    for old, new in zip(old_body[-5::3], new_body[-4::2], strict=True):
        assert isinstance(old, ir.AssignStmt) and isinstance(new, ir.AssignStmt)
        assert isinstance(old.value, ir.Call) and isinstance(new.value, ir.Call)
        assert new.var is old.var
        assert new.value.args[1] is old.value.args[1]
        assert new.value.args[2] is old.value.args[2]
        assert new.span is old.span or str(new.span) == str(old.span)


def test_scoped_pipeline():
    baseline = ir.PassManager.get_strategy().pass_names
    assert "FoldFixpipeStoreCast" not in baseline
    with passes.PassContext([], enable_fixpipe_store_cast=True):
        manager = ir.PassManager.get_strategy()
        pos = baseline.index("InferTileMemorySpace")
        assert baseline[pos - 1] == "CanonicalizeTileSlice"
        assert manager.pass_names == baseline[:pos] + ["FoldFixpipeStoreCast"] + baseline[pos:]
        with passes.PassContext([]):
            assert ir.PassManager.get_strategy().pass_names == baseline
    with pytest.raises(RuntimeError, match="enable_fixpipe_store_cast"):
        manager.run_passes(probe.program("vector"))


@pytest.mark.parametrize("target", [backend.BackendType.Ascend910], indirect=True)
@pytest.mark.parametrize("output_dtype", ["bf16", "fp16"])
def test_a2a3_keeps_vector(output_dtype):
    before = _canonical("vector", output_dtype)
    ir.assert_structural_equal(passes.fold_fixpipe_store_cast()(before), before)


def _epilogue(
    *,
    cast=', mode="rint"',
    store="",
    window="",
    col=16,
    extra="",
    row_bounds=(0, 32),
    second="v",
    layout="",
    destination="y",
    dtype="BF16",
):
    row, rows = row_bounds
    # Keep the first site fixed while varying a second store in the same block.
    return pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[32, 64], pl.BF16], b: pl.Tensor[[64, 64], pl.BF16],
               x: pl.Out[pl.Tensor[[32, 16], pl.BF16]],
               y: pl.Out[pl.Tensor[[{rows}, 16], pl.{dtype}{layout}]]):
        lhs = pl.tile.load(a, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        rhs = pl.tile.load(b, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(lhs, rhs)
        first = pl.tile.slice(acc, [32, 16], [0, 0])
        u = pl.tile.cast(first, target_type=pl.BF16, mode="rint")
        out1 = pl.tile.store(u, [0, 0], x)
        last = pl.tile.slice(acc, [32, 16], [0, {col}]{window})
        v = pl.tile.cast(last, target_type=pl.{dtype}{cast})
        {extra}
        out2 = pl.tile.store({second}, [{row}, 0], {destination}{store})
""")


@pytest.mark.parametrize("dtype", ["BF16", "FP16"])
def test_other_geometry(dtype):
    before = _epilogue(dtype=dtype, store=', attrs={"test": 1}')
    after = passes.fold_fixpipe_store_cast()(before)
    assert ir.python_print(after).count("tile.cast(") == 0
    assert ir.python_print(after).count("tile.store(") == 2
    last = _statements(after, "kernel")[-1]
    assert isinstance(last, ir.AssignStmt) and isinstance(last.value, ir.Call)
    assert last.value.attrs["test"] == 1


def test_store_origin_and_unused_rows_do_not_affect_legality():
    before = _epilogue(row_bounds=(1, 47))
    after = passes.fold_fixpipe_store_cast()(before)
    assert "tile.cast(" not in ir.python_print(after)
    old = _statements(before, "kernel")[-1]
    new = _statements(after, "kernel")[-1]
    assert isinstance(old, ir.AssignStmt) and isinstance(new, ir.AssignStmt)
    assert isinstance(old.value, ir.Call) and isinstance(new.value, ir.Call)
    assert old.value.args[1] is new.value.args[1]


@pytest.mark.parametrize(("m", "n"), [(16, 256), (32, 48), (80, 32)])
def test_whole_loop_product_with_dynamic_rows_and_column_offset(tmp_path, m, n):
    rows = pl.dynamic("rows")

    @pl.jit
    def projection(
        a: pl.Tensor[[rows, 256], pl.BF16],
        b: pl.Tensor[[256, 2 * n], pl.BF16],
        y: pl.Out[pl.Tensor[[rows, 2 * n], pl.BF16]],
    ):
        for block in pl.spmd(pl.tensor.dim(a, 0) // m * 2, name_hint="projection_block"):
            row = block // 2 * m
            col = block % 2 * n
            acc = pl.create_tensor([m, n], dtype=pl.FP32)
            for k in pl.pipeline(2, stage=2):
                start = k * 128
                acc = pl.matmul_acc(
                    acc,
                    a[row : row + m, start : start + 128],
                    b[start : start + 128, col : col + n],
                    init_cond=(k == 0),
                )
            y[row : row + m, col : col + n] = pl.cast(acc, pl.BF16, mode="rint")
        return y

    program = projection.specialize()
    _compile_folded_loop(program, tmp_path, "projection_block")
    before = _before_fold(program)
    fold = passes.fold_fixpipe_store_cast()
    after = fold(before)
    assert ir.python_print(before).count("tile.cast(") == 1
    assert "tile.cast(" not in ir.python_print(after)
    ir.assert_structural_equal(fold(after), after)
    ir.verify_structural_bindings(after)
    old = _statements(before, "projection_block")
    new = _statements(after, "projection_block")
    store = next(
        s
        for s in new
        if isinstance(s, ir.AssignStmt)
        and isinstance(s.value, ir.Call)
        and s.value.op.name == ir.get_op("tile.store").name
    )
    previous = next(s for s in old if isinstance(s, ir.AssignStmt) and s.var is store.var)
    assert isinstance(previous.value, ir.Call) and isinstance(store.value, ir.Call)
    assert store.value.args[1] is previous.value.args[1]
    assert store.value.args[2] is previous.value.args[2]
    inferred = passes.infer_tile_memory_space()(after)
    assert "pl.Mem.Vec" not in ir.python_print(inferred)
    ir.verify_structural_bindings(inferred)


@pytest.mark.parametrize(
    ("width", "col", "folded"),
    [(96, 32, True), (65, 0, True), (67, 1, True), (2**31, 0, False)],
)
def test_whole_product_respects_nd_width(width, col, folded):
    before = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[32, 64], pl.BF16], b: pl.Tensor[[64, 64], pl.BF16],
               y: pl.Out[pl.Tensor[[32, {width}], pl.BF16]]):
        lhs = pl.tile.load(a, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        rhs = pl.tile.load(b, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(lhs, rhs)
        v = pl.tile.cast(acc, target_type=pl.BF16, mode="rint")
        out = pl.tile.store(v, [0, {col}], y)
""")
    after = passes.fold_fixpipe_store_cast()(before)
    assert ("tile.cast(" not in ir.python_print(after)) == folded
    if not folded:
        ir.assert_structural_equal(after, before)


@pytest.mark.parametrize("dtype", [pl.BF16, pl.FP16])
@pytest.mark.parametrize(("cols", "stride", "origin"), [(17, 17, 0), (24, 35, 1), (33, 35, 1)])
def test_nd_store_uses_valid_columns_of_padded_product(dtype, cols, stride, origin, tmp_path):
    @pl.jit
    def projection(
        x: pl.Tensor[[16, 16], pl.BF16],
        w: pl.Tensor[[cols, 16], pl.BF16],
        out: pl.InOut[pl.Tensor[[16, stride], dtype]],
    ):
        for block in pl.spmd(1, name_hint="projection_block"):
            product = pl.matmul(x[block : block + 16, :], w, b_trans=True, out_dtype=pl.FP32)
            out[:, origin : origin + cols] = pl.cast(product, target_type=dtype, mode="rint")
        return out

    program = projection.specialize()
    before = _before_fold(program)
    assert "tile.cast(" in ir.python_print(before)
    after = passes.fold_fixpipe_store_cast()(before)
    assert "tile.cast(" not in ir.python_print(after)
    store = next(
        stmt.value
        for stmt in _statements(after, "projection_block")
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == ir.get_op("tile.store").name
    )
    tile = store.args[0].type
    assert isinstance(tile, ir.TileType) and tile.tile_view is not None
    physical, valid = tile.shape[1], tile.tile_view.valid_shape[1]
    assert isinstance(physical, ir.ConstInt) and physical.value > cols
    assert isinstance(valid, ir.ConstInt) and valid.value == cols
    _compile_folded_loop(program, tmp_path, "projection_block")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dtype": "FP8E4M3FN"},
        {"dtype": "INT8"},
        {"dtype": "FP16", "cast": ', mode="round"'},
        {"dtype": "FP16", "cast": ', mode="rint", saturation_mode="on"'},
        {"cast": ""},
        {"cast": ', mode="floor"'},
        {"cast": ', mode="rint", saturation_mode="off"'},
        {"cast": ', mode="rint", saturation_mode="on"'},
        {"window": ", valid_shape=[31, 16]"},
        {"col": 1},
        {"layout": ", pl.NZ"},
        {"layout": ", pl.TensorView(stride=[32, 1])"},
        {"store": ", cache=pl.CachePolicy.NORMAL_FIRST_VICTIM"},
        {"store": ", atomic=pl.AtomicType.Add"},
        {"extra": "other = pl.tile.add(v, v)"},
        {"extra": "alias = pl.tile.set_validshape(acc, 16, 64)"},
        {"extra": "vv = pl.tile.set_validshape(v, 31, 16)", "second": "vv"},
        {"extra": "sent = pl.tile.move(last, target_memory=pl.Mem.Vec)"},
    ],
)
def test_ineligible_store_preserves_order_across_potentially_aliased_outputs(kwargs):
    before = _epilogue(**kwargs)
    after = passes.fold_fixpipe_store_cast()(before)
    ir.assert_structural_equal(after, before)
    ir.verify_structural_bindings(after)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"second": "u"},
        {"destination": "out1", "cast": ', mode="floor"'},
        {"destination": "x", "store": ", cache=pl.CachePolicy.NORMAL_FIRST_VICTIM"},
    ],
)
def test_preserve_shared_values_and_ordered_writes(kwargs):
    before = _epilogue(**kwargs)
    ir.assert_structural_equal(passes.fold_fixpipe_store_cast()(before), before)


def test_metadata_retains_its_operand_and_preserves_store_order():
    before = _epilogue(store=', attrs={"dumps": [u]}')
    after = passes.fold_fixpipe_store_cast()(before)
    ir.assert_structural_equal(after, before)
    body = _statements(after, "kernel")
    first_cast, last_store = body[4], body[-1]
    assert isinstance(first_cast, ir.AssignStmt) and isinstance(last_store, ir.AssignStmt)
    assert isinstance(last_store.value, ir.Call)
    assert last_store.value.attrs["dumps"][0] is first_cast.var
    ir.verify_structural_bindings(after)


@pytest.mark.parametrize(("stop", "update"), [("2", "row"), ("count", "i")])
@pytest.mark.parametrize("limit_rows", [False, True])
def test_vector_dependent_array_carry_keeps_store_on_vector(stop, update, limit_rows):
    valid = "limited = pl.tile.set_validshape(value, index, 64)" if limit_rows else ""
    source, offset = ("limited", "0") if limit_rows else ("value", "index")
    before = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[32, 64], pl.BF16], b: pl.Tensor[[64, 64], pl.BF16],
               idx: pl.Tensor[[1, 16], pl.INT32], y: pl.Out[pl.Tensor[[64, 64], pl.BF16]]):
        lhs = pl.tile.load(a, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        rhs = pl.tile.load(b, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(lhs, rhs)
        indices = pl.tile.load(idx, [0, 0], [1, 16], target_memory=pl.Mem.Vec)
        row = pl.tile.read(indices, [0, 0])
        count = pl.cast(row, pl.INDEX)
        seed = pl.array.create(1, pl.INT32)
        for i, (carry,) in pl.range({stop}, init_values=(seed,)):
            updated = pl.array.update_element(carry, 0, {update})
            result = pl.yield_(updated)
        index = pl.cast(pl.array.get_element(result, 0), pl.INDEX)
        value = pl.tile.cast(acc, target_type=pl.BF16, mode="rint")
        {valid}
        written = pl.tile.store({source}, [{offset}, 0], y)
""")
    ir.assert_structural_equal(passes.fold_fixpipe_store_cast()(before), before)


@pytest.mark.parametrize("dtype", [pl.BF16, pl.FP16])
def test_private_workspace_preserves_vector_stores(tmp_path, dtype):
    @pl.jit(auto_scope=False)
    def product(
        a: pl.Tensor[[64, 64], dtype],
        b: pl.Tensor[[64, 64], dtype],
        y: pl.Out[pl.Tensor[[64, 64], dtype]],
    ):
        workspace = pl.create_tensor([64, 64], dtype=dtype)
        for worker in pl.spmd(2, name_hint="product_block"):
            row = worker * 32
            workspace[row : row + 32, :] = pl.add(a[row : row + 32, :], a[row : row + 32, :])
            lhs = workspace[row : row + 32, :]
            product_tile = pl.matmul(lhs, b, out_dtype=pl.FP32)
            y[row : row + 32, :] = pl.cast(product_tile, dtype, mode="rint")
        return y

    program = product.specialize()
    _compile_folded_loop(program, tmp_path, "product_block")
    (pto,) = tmp_path.rglob("product_block.pto")
    stores = [line for line in pto.read_text().splitlines() if "pto.tstore " in line]
    assert len(stores) == 2
    assert any("loc=vec" in line for line in stores)


def _workspace_program(dispatch):
    # Same dtype and geometry for both writes. Only caller allocation
    # provenance distinguishes a private workspace from overlapping outputs.
    body = dispatch.replace("\n", "\n        ")
    return pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def compute(self, a: pl.Tensor[[32, 64], pl.BF16], b: pl.Tensor[[64, 64], pl.BF16],
                x: pl.InOut[pl.Tensor[[32, 64], pl.BF16]], y: pl.Out[pl.Tensor[[32, 64], pl.BF16]]):
        lhs = pl.tile.load(a, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        rhs = pl.tile.load(b, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        scratch = pl.tile.load(a, [0, 0], [32, 64], target_memory=pl.Mem.Vec)
        written_x = pl.tile.store(scratch, [0, 0], x)
        reloaded = pl.tile.load(written_x, [0, 0], [32, 64], target_memory=pl.Mem.Vec)
        updated_x = pl.tile.store(reloaded, [0, 0], written_x)
        product = pl.tile.matmul(lhs, rhs)
        converted = pl.tile.cast(product, target_type=pl.BF16, mode="rint")
        written_y = pl.tile.store(converted, [0, 0], y)

    @pl.function(type=pl.FunctionType.Spmd)
    def launch(self, a: pl.Tensor[[32, 64], pl.BF16], b: pl.Tensor[[64, 64], pl.BF16],
               x: pl.InOut[pl.Tensor[[32, 64], pl.BF16]], y: pl.Out[pl.Tensor[[32, 64], pl.BF16]]):
        self.compute(a, b, x, y)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, a: pl.Tensor[[32, 64], pl.BF16], b: pl.Tensor[[64, 64], pl.BF16],
             y: pl.Out[pl.Tensor[[32, 64], pl.BF16]], other: pl.Out[pl.Tensor[[32, 64], pl.BF16]]):
        scratch = pl.create_tensor([32, 64], dtype=pl.BF16)
        {body}
""")


@pytest.mark.parametrize(
    "dispatch,folded",
    [
        ("self.launch(a, b, scratch, y)", True),
        ("self.launch(a, b, y, scratch)", True),
        (
            "second = pl.create_tensor([32, 64], dtype=pl.BF16)\n"
            "self.launch(a, b, scratch, y)\nself.launch(a, b, second, other)",
            True,
        ),
        ("self.launch(a, b, y, other)", False),
        ("self.launch(a, b, scratch, scratch)", False),
        ("alias = scratch\nself.launch(a, b, scratch, alias)", False),
        ("view = pl.slice(scratch, [32, 64], [0, 0])\nself.launch(a, b, scratch, view)", False),
        (
            "source = scratch\ntarget = y\nself.launch(a, b, scratch, y)\n"
            "merged = pl.assemble(target, source, [0, 0])",
            False,
        ),
        ("self.launch(a, b, scratch, y)\nself.launch(a, b, other, other)", False),
        ("with pl.manual_scope():\n    (), tid = pl.submit(self.launch, a, b, scratch, y)", True),
        (
            "self.launch(a, b, scratch, y)\nwith pl.manual_scope():\n"
            "    (), tid = pl.submit(self.launch, a, b, other, other)",
            False,
        ),
    ],
)
def test_independence_requires_every_dispatch(dispatch, folded):
    before = _workspace_program(dispatch)
    fold = passes.fold_fixpipe_store_cast()
    after = fold(before)
    ir.verify_structural_bindings(after)
    ir.assert_structural_equal(fold(after), after)
    if not folded:
        ir.assert_structural_equal(after, before)
        return
    compute = after.get_function("compute")
    assert compute is not None
    text = ir.python_print(compute)
    assert "tile.cast(" not in text
    assert "pl.tile.store(product," in text
    assert text.count("pl.tile.store(") == 3


def test_user_function_named_like_a_view_cannot_prove_independence():
    # A GlobalVar can have a dotted name in public IR. Unlike the builtin
    # reshape, this helper returns its second argument, aliasing the output.
    program = _workspace_program("self.launch(a, b, scratch, y)")
    main = program.get_function("main")
    assert main is not None and isinstance(main.body, ir.SeqStmts)
    create, launch = main.body.stmts
    assert isinstance(create, ir.AssignStmt)
    span = main.span
    y = main.params[2]
    fresh = ir.Var("fresh", y.type, span)
    x = ir.Var("x", y.type, span)
    out = ir.Var("out", y.type, span)
    name = "tensor.reshape"
    helper = ir.Function(
        name, [x, out], [y.type], ir.ReturnStmt([out], span), span, type=ir.FunctionType.InCore
    )
    alias = ir.Call(ir.GlobalVar(name), [fresh, y], y.type, span)
    body = ir.SeqStmts(
        [ir.AssignStmt(fresh, create.value, span), ir.AssignStmt(create.var, alias, span), launch], span
    )
    params = list(zip(main.params, main.param_directions, strict=True))
    caller = ir.Function("main", params, [], body, span, type=main.func_type)
    others = [f for f in program.functions.values() if f.name != "main"]
    before = ir.Program([helper, *others, caller], "Program", span)
    ir.verify_structural_bindings(before)
    # Python cannot round-trip a dotted function definition. Keep IR property verification.
    with passes.PassContext([passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER)]):
        ir.assert_structural_equal(passes.fold_fixpipe_store_cast()(before), before)


@pytest.mark.parametrize("operand", ["y", "written"])
def test_simt_output_access_keeps_store_on_vector(operand):
    before = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.SIMT)
    def update(self, dst: pl.InOut[pl.Tensor[[32, 64], pl.BF16]]):
        pl.simt.store(dst, (0, 0), pl.const(1.0, pl.BF16))

    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[32, 64], pl.BF16], b: pl.Tensor[[64, 64], pl.BF16],
               y: pl.Out[pl.Tensor[[32, 64], pl.BF16]]):
        lhs = pl.tile.load(a, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        rhs = pl.tile.load(b, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        product = pl.tile.matmul(lhs, rhs)
        value = pl.tile.cast(product, target_type=pl.BF16, mode="rint")
        written = pl.tile.store(value, [0, 0], y)
        updated = pl.simt.launch(self.update, {operand}, block_dims=(32, 1, 1), result_param_indices=(0,))
        return updated
""")
    ir.assert_structural_equal(passes.fold_fixpipe_store_cast()(before), before)


@pytest.mark.parametrize("rows", [16, 32])
def test_pinned_validity_binding_survives_for_alias_validation(rows):
    before = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[32, 64], pl.BF16], b: pl.Tensor[[64, 64], pl.BF16],
               y: pl.Out[pl.Tensor[[32, 64], pl.BF16]]):
        lhs = pl.tile.load(a, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        rhs = pl.tile.load(b, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        product = pl.tile.matmul(lhs, rhs)
        value = pl.tile.cast(product, target_type=pl.BF16, mode="rint")
        valid: pl.Tile[[32, 64], pl.BF16, pl.MemRef("pinned"), pl.Mem.Vec] = pl.tile.set_validshape(
            value, {rows}, 64
        )
        written = pl.tile.store(valid, [0, 0], y)
""")
    after = passes.fold_fixpipe_store_cast()(before)
    ir.assert_structural_equal(after, before)
    with pytest.raises(ValueError, match="different or unproven address"):
        passes.init_mem_ref()(passes.infer_tile_memory_space()(after))


@pytest.mark.parametrize("other_use", ["", "keep = pl.tile.add(acc, acc)"])
@pytest.mark.parametrize("valid_cols", [64, 23])
def test_only_change_private_validity(other_use, valid_cols):
    before = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[32, 64], pl.BF16], b: pl.Tensor[[64, 64], pl.BF16],
               y: pl.Out[pl.Tensor[[32, 64], pl.BF16]], rows: pl.Scalar[pl.INDEX]):
        lhs = pl.tile.load(a, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        rhs = pl.tile.load(b, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(lhs, rhs)
        {other_use}
        product = acc
        value = pl.tile.cast(product, target_type=pl.BF16, mode="rint")
        alias = value
        count = rows + 1
        valid = pl.tile.set_validshape(alias, count, {valid_cols})
        out = pl.tile.store(valid, [0, 0], y)
""")
    after = passes.fold_fixpipe_store_cast()(before)
    if other_use:
        ir.assert_structural_equal(after, before)
    else:
        assert "tile.cast(" not in ir.python_print(after)
        assert "tile.set_validshape(" in ir.python_print(after)
    ir.verify_structural_bindings(after)


@pytest.mark.parametrize("case", masked.CASES)
@pytest.mark.parametrize("output_dtype", ["bf16", "fp16"])
def test_validity_follows_accumulator_for_all_operand_types(case, output_dtype):
    before = _before_fold(masked.program(case, output_dtype))
    fold = passes.fold_fixpipe_store_cast()
    after = fold(before)
    assert ir.python_print(before).count("tile.cast(") == 1
    assert "tile.cast(" not in ir.python_print(after)
    assert ir.python_print(after).count("tile.set_validshape(") == int(case != "compact")
    ir.verify_structural_bindings(after)
    ir.assert_structural_equal(after, fold(after))
    inferred = passes.infer_tile_memory_space()(after)
    assert "pl.Mem.Vec" not in ir.python_print(inferred)
    ir.verify_structural_bindings(inferred)


def test_changing_compact_pitch_keeps_vector_cast():
    before = pl.parse_program("""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[64, 64], pl.BF16], b: pl.Tensor[[64, 64], pl.BF16],
               y: pl.Out[pl.Tensor[[64, 64], pl.BF16]]):
        lhs = pl.tile.load(a, [0, 0], [64, 64], valid_shape=[33, 64], target_memory=pl.Mem.Mat)
        rhs = pl.tile.load(b, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(lhs, rhs)
        value = pl.tile.cast(acc, target_type=pl.BF16, mode="rint")
        valid = pl.tile.set_validshape(value, 16, 64)
        out = pl.tile.store(valid, [0, 0], y)
""")
    ir.assert_structural_equal(passes.fold_fixpipe_store_cast()(before), before)


@pytest.mark.parametrize("output_dtype", [pl.BF16, pl.FP16])
def test_dynamic_in_place_reduction(tmp_path, output_dtype):
    @pl.jit
    def reduce_blocks(
        a: pl.Tensor[[32, 64], pl.FP16],
        b: pl.Tensor[[64, 64], pl.FP16],
        y: pl.Out[pl.Tensor[[32, 64], output_dtype]],
        steps: pl.Scalar[pl.INDEX],
    ):
        for block in pl.spmd(1, name_hint="dynamic_reduction"):
            acc = pl.create_tensor([32, 64], dtype=pl.FP32)
            for k in pl.range(steps):
                acc = pl.matmul_acc(acc, a[block : block + 32, :], b[:, :], init_cond=(k == 0))
            y[:, :] = pl.cast(acc, output_dtype, mode="rint")
        return y

    program = reduce_blocks.specialize()
    _compile_folded_loop(program, tmp_path, "dynamic_reduction")
    before = _before_fold(program)
    after = passes.fold_fixpipe_store_cast()(before)
    assert ir.python_print(before).count("tile.cast(") == 1
    assert "tile.cast(" not in ir.python_print(after)
    ir.verify_structural_bindings(after)
    ir.verify_structural_bindings(passes.infer_tile_memory_space()(after))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
