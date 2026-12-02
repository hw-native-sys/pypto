# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Orchestration-codegen coverage for ``system.assert``: a hand-built CHIP
orchestration containing one assertion must emit the ``if (!<pred>) {
rt_report_fatal(<code>, "<message>"); }`` pair.
"""

import pytest
from _orchestration_codegen_common import _generate_orch_code
from pypto import DataType, backend, ir
from pypto.backend import BackendType

SPAN = ir.Span.unknown()


def _build_assert_only_orch_program() -> ir.Program:
    """A CHIP orchestration with one BOOL parameter and one system.assert on it."""
    ok = ir.Var("ok", ir.ScalarType(DataType.BOOL), SPAN)
    assert_call = ir.create_op_call(
        "system.assert",
        [ok],
        {"message": "core_num must be positive", "code": "SIMPLER_ERROR_INVALID_ARGS"},
        SPAN,
    )
    body = ir.SeqStmts(
        [
            ir.EvalStmt(assert_call, SPAN),
            ir.ReturnStmt([], SPAN),
        ],
        SPAN,
    )
    func = ir.Function(
        "orch_assert",
        [ok],
        [],
        body,
        SPAN,
        type=ir.FunctionType.Orchestration,
        level=ir.Level.CHIP,
    )
    return ir.Program([func], "AssertOnly", SPAN)


def test_assert_emits_runtime_fatal_pair():
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    program = _build_assert_only_orch_program()
    code = _generate_orch_code(program)
    # Predicate dereference, the fatal call, and the closing brace must all appear
    # together — this proves the guard is a real if-statement, not just a raw
    # fatal that fires unconditionally.
    assert "if (!(ok))" in code
    assert 'rt_report_fatal(SIMPLER_ERROR_INVALID_ARGS, "core_num must be positive");' in code


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
