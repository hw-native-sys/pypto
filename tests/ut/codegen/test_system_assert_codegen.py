# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Orchestration-codegen coverage for ``system.assert``: a hand-built CHIP
orchestration containing one assertion must emit the paired ``if (!<pred>) {
rt_report_fatal(<code>, "%s", "<message>"); }``.
"""

import re

import pytest
from _orchestration_codegen_common import _generate_orch_code
from pypto import DataType, backend, ir
from pypto.backend import BackendType

SPAN = ir.Span.unknown()
_SYSTEM_ASSERT = ir.get_op("system.assert").name


def _build_assert_program(message: str, code: str = "SIMPLER_ERROR_INVALID_ARGS") -> ir.Program:
    """A CHIP orchestration with one BOOL parameter and one system.assert on it."""
    ok = ir.Var("ok", ir.ScalarType(DataType.BOOL), SPAN)
    assert_call = ir.create_op_call(_SYSTEM_ASSERT, [ok], {"message": message, "code": code}, SPAN)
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


def _assert_guard_pair(code: str, message: str, error_code: str = "SIMPLER_ERROR_INVALID_ARGS") -> None:
    """The fatal call must sit INSIDE the ``if (!(ok))`` block, not beside it."""
    quoted = message.encode("unicode_escape").decode("ascii").replace('"', r"\"")
    pattern = re.compile(
        r"if\s*\(!\(ok\)\)\s*\{\s*"
        + re.escape(f'rt_report_fatal({error_code}, "%s", "{quoted}");')
        + r"\s*\}",
        re.MULTILINE,
    )
    assert pattern.search(code), f"expected paired guard+fatal for message={message!r}, got:\n{code}"


def test_assert_emits_runtime_fatal_pair():
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    program = _build_assert_program("core_num must be positive")
    _assert_guard_pair(_generate_orch_code(program), "core_num must be positive")


def test_assert_escapes_quote_in_message():
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    program = _build_assert_program('core_num "L" must be positive')
    _assert_guard_pair(_generate_orch_code(program), 'core_num "L" must be positive')


def test_assert_escapes_backslash_in_message():
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    program = _build_assert_program(r"path\\to\\kernel")
    _assert_guard_pair(_generate_orch_code(program), r"path\\to\\kernel")


def test_assert_treats_percent_as_data_not_format():
    """``rt_report_fatal`` is printf-style; a ``%`` in the message is user data,
    not a format directive. The emitted code passes it as a ``"%s"`` payload."""
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    program = _build_assert_program("got %d blocks, expected positive")
    _assert_guard_pair(_generate_orch_code(program), "got %d blocks, expected positive")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
