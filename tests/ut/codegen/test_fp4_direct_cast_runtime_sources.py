# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Direct FP4 casts retain runtime tile handles."""

import re

import pypto.language as pl
import pytest
from pypto import backend, ir
from pypto.backend import BackendType
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend.pto_backend import _run_ptoas
from pypto.pypto_core import codegen, passes


@pytest.fixture(autouse=True)
def _a5_backend():
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend950)
    yield
    backend.reset_for_testing()


def _casts(mlir: str) -> list[str]:
    return [line for line in mlir.splitlines() if "pto.tcvt " in line]


def _assert_source_handle(mlir: str, expected: str) -> None:
    """Follow only zero-copy descriptor views: neither an allocation nor a copy preserves ownership."""
    casts = _casts(mlir)
    assert len(casts) == 1, mlir
    assert "f4E2M1x2" in casts[0] and "f8E4M3FN" in casts[0], casts[0]
    source = re.search(r"ins\((%[\w.$-]+)", casts[0])
    assert source is not None, casts[0]
    definitions = dict(re.findall(r"^\s*(%[\w.$-]+) = (.+)$", mlir, re.MULTILINE))
    handle = source.group(1)
    visited = set()
    while handle != expected:
        assert handle not in visited, f"Descriptor cycle: {mlir}"
        visited.add(handle)
        definition = definitions.get(handle, "")
        view = re.match(r"pto\.subview (%[\w.$-]+)", definition)
        assert view is not None, f"Cast lost runtime source {expected}: {definition}\n{mlir}"
        handle = view.group(1)


def _runtime_source_program(kind: str, integer_target: bool) -> ir.Program:
    """Build a post-planning AIV boundary without substituting a GM load.

    This isolates handle emission. TPOP deliberately omits the matching pipe
    producer, initialization and release, so this fixture is not assembled.
    MakeTpopCodegenPTO consumes only the split/result metadata at this boundary.
    """
    span = ir.Span.unknown()
    source_memref = None
    if kind == "parameter":
        # Real planned Tile parameters carry an allocation identity, while
        # their actual address still arrives from the caller at runtime.
        source_base = ir.Var("caller_allocation", ir.PtrType(), span)
        source_memref = ir.MemRef(source_base, ir.ConstInt(0, pl.INT64, span), 512, span)
    source_type = ir.TileType(
        [16, 32], pl.FP4E2M1X2, source_memref, ir.TileView(valid_shape=[16, 32]), ir.MemorySpace.Vec
    )
    source = ir.Var("source", source_type, span)
    allocation = ir.Var("output_allocation", ir.PtrType(), span)
    destination = ir.MemRef(allocation, ir.ConstInt(8192, pl.INT64, span), 1024, span)
    result_type = ir.TileType(
        [16, 64], pl.FP8E4M3FN, destination, ir.TileView(valid_shape=[16, 64]), ir.MemorySpace.Vec
    )
    result = ir.Var("result", result_type, span)
    params = [(source, ir.ParamDirection.In)] if kind == "parameter" else []
    statements = []
    if kind == "tpop":
        pop = ir.Call(ir.get_op("tile.tpop_from_aic"), [], {"split": 0}, source_type, span)
        statements.append(ir.AssignStmt(source, pop, span))
    target = pl.FP8E4M3FN.code() if integer_target else pl.FP8E4M3FN
    cast = ir.Call(ir.get_op("tile.cast"), [source], {"target_type": target, "mode": 1}, result_type, span)
    statements.append(ir.AssignStmt(result, cast, span))
    function = ir.Function("consumer", params, [], ir.SeqStmts(statements, span), span, ir.FunctionType.AIV)
    return ir.Program([function], "runtime_source", span)


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("kind", ["parameter", "tpop"])
@pytest.mark.parametrize("integer_target", [False, True])
def test_runtime_owned_packed_source_preserves_its_handle(planner, kind, integer_target, tmp_path):
    """A tile parameter and TPOP have no general-pool address the cast may reconstruct."""
    program = _runtime_source_program(kind, integer_target)
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
        mlir = codegen.PTOCodegen().generate(program, emit_tile_addr=planner != passes.MemoryPlanner.PTOAS)
    if kind == "parameter":
        address = re.search(r"(%[\w.$-]+) = pto\.castptr %arg0", mlir)
        assert address is not None, mlir
        # Exactly one materialized descriptor binds the caller's actual UB
        # pointer. Any further constant-address FP4 descriptor would lose it.
        allocations = [line for line in mlir.splitlines() if "pto.alloc_tile" in line and "f4E2M1x2" in line]
        assert len(allocations) == 1, mlir
        assert f"addr = {address.group(1)} " in allocations[0], allocations[0]
        handle = re.match(r"\s*(%[\w.$-]+) =", allocations[0])
        assert handle is not None, allocations[0]
        expected = handle.group(1)
    else:
        pop = re.search(r"(%[\w.$-]+) = pto\.tpop_from_aic", mlir)
        assert pop is not None, mlir
        expected = pop.group(1)
    _assert_source_handle(mlir, expected)
    if kind == "tpop":
        assert not any("pto.alloc_tile" in line and "f4E2M1x2" in line for line in mlir.splitlines()), mlir
    elif find_ptoas_binary() is not None:
        pto = tmp_path / "caller_owned.pto"
        pto.write_text(mlir)
        _run_ptoas(str(pto), str(pto.with_suffix(".cpp")), ["--pto-level=level3", "--pto-arch=a5"])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
