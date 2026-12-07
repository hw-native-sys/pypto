# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""MLIR source locations in generated .pto.

PTO codegen suffixes every emitted operation with ``loc("file":line:col)`` taken
from the IR ``Span``, so a ptoas verifier rejection names the user's source line
instead of a line in the generated artifact (which, under ``@pl.jit``, the user
never sees).

Two properties matter and are both easy to regress:

1. **Structural lines take no location.** MLIR's trailing ``loc(...)`` is legal
   only at the end of a complete operation, so region braces and block labels
   must not carry one -- otherwise the module stops parsing.
2. **The location names the statement, not the ``def`` line.** Passes that
   synthesize tile ops stamp the enclosing *function*'s span on the ``Call`` they
   build while preserving the ``AssignStmt``'s own span, so codegen must prefer
   the statement span unless the Call's span is genuinely nested inside it.
"""

import importlib.util
import os
import re
import sys

import pypto.language as pl
import pytest
from pypto import backend, codegen, ir
from pypto.backend import BackendType
from pypto.backend.pto_backend import emit_source_loc_default
from pypto.ir.op import tile
from pypto.ir.pass_manager import OptimizationStrategy, PassManager

_THIS_FILE = os.path.abspath(__file__)

with open(_THIS_FILE) as _source:
    _SOURCE_LINES = _source.read().splitlines()

# `loc("<path>":<line>:<col>)` at end of line; the path is greedy-free so an
# escaped quote inside it would fail the match rather than silently pass.
_LOC_RE = re.compile(r' loc\("((?:[^"\\]|\\.)*)":(\d+):(\d+)\)$')


def _generate(program_cls, *, emit_source_loc: bool = True) -> str:
    """Run the Default pipeline and PTO codegen over the first function."""
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program_cls)
    funcs = list(optimized.functions.values())
    assert funcs, "Program has no functions"
    single = ir.Program([funcs[0]], funcs[0].name, optimized.span)
    return codegen.PTOCodegen().generate(single, emit_source_loc=emit_source_loc)


def _is_structural(line: str) -> bool:
    """True for region braces and block labels -- lines that are not operations."""
    stripped = line.strip()
    return stripped.endswith("{") or stripped in ("}", "} else {", "} do {") or stripped.startswith("^bb")


def _is_operation(line: str) -> bool:
    """True for emitted MLIR operations that should carry a location.

    Excludes the constants section: ``arith.constant`` values are deduplicated
    across every use, so no single span is the right one for them.
    """
    stripped = line.strip()
    if not stripped or _is_structural(stripped) or stripped == "return":
        return False
    if "arith.constant" in stripped:
        return False
    return "pto." in stripped or "arith." in stripped


@pl.program
class ElementwiseProg:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel_elementwise(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        b: pl.Tensor[[128, 128], pl.FP32],
        out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        ta: pl.Tile[[128, 128], pl.FP32] = pl.load(a, [0, 0], [128, 128])
        tb: pl.Tile[[128, 128], pl.FP32] = pl.load(b, [0, 0], [128, 128])
        ts: pl.Tile[[128, 128], pl.FP32] = pl.add(ta, tb)
        te: pl.Tile[[128, 128], pl.FP32] = pl.exp(ts)
        updated: pl.Tensor[[128, 128], pl.FP32] = pl.store(te, [0, 0], out)
        return updated


# Source lines of the statements above, resolved once so the assertions stay
# correct if the classes move within this file.
_ADD_LINE = next(i for i, ln in enumerate(_SOURCE_LINES, 1) if "pl.add(ta, tb)" in ln)
_EXP_LINE = next(i for i, ln in enumerate(_SOURCE_LINES, 1) if "pl.exp(ts)" in ln)


@pl.program
class MultiLineProg:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel_multiline(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        b: pl.Tensor[[128, 128], pl.FP32],
        out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        ta: pl.Tile[[128, 128], pl.FP32] = pl.load(a, [0, 0], [128, 128])
        tb: pl.Tile[[128, 128], pl.FP32] = pl.load(b, [0, 0], [128, 128])
        # MULTILINE_ADD_START
        ts: pl.Tile[[128, 128], pl.FP32] = pl.add(
            ta,
            tb,
        )
        # MULTILINE_ADD_END
        return pl.store(ts, [0, 0], out)


# Inclusive source range of the multi-line `pl.add` statement above, resolved
# from the markers so the assertion survives edits elsewhere in this file.
_MULTILINE_ADD_RANGE = (
    next(i for i, ln in enumerate(_SOURCE_LINES, 1) if "# MULTILINE_ADD_START" in ln) + 1,
    next(i for i, ln in enumerate(_SOURCE_LINES, 1) if "# MULTILINE_ADD_END" in ln) - 1,
)


@pl.program
class PrologueProg:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel_prologue(  # PROLOGUE_DEF_LINE
        self,
        a: pl.Tensor[[128, 128], pl.FP32],  # PROLOGUE_PARAM_LINE
        o: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        t: pl.Tile[[128, 128], pl.FP32] = pl.load(a, [0, 0], [128, 128])
        return pl.store(t, [0, 0], o)


# Lines the prologue assertions resolve to: the ``def`` line owns the synthesized
# preamble, and the parameter declaration lines deliberately differ from it.
_PROLOGUE_DEF_LINE = next(i for i, ln in enumerate(_SOURCE_LINES, 1) if "# PROLOGUE_DEF_LINE" in ln)
_PROLOGUE_PARAM_LINE = next(i for i, ln in enumerate(_SOURCE_LINES, 1) if "# PROLOGUE_PARAM_LINE" in ln)


def _build_unpinned_with_function() -> ir.Function:
    builder = ir.IRBuilder()
    tensor_type = ir.TensorType([16, 32], ir.DataType.FP32)
    with builder.function("copy", type=ir.FunctionType.InCore) as function:  # UNPINNED_WITH_LINE
        a = function.param("a", tensor_type)
        out = function.param("out", tensor_type, direction=ir.ParamDirection.Out)
        function.return_type(tensor_type)
        loaded = builder.let("loaded", tile.load(a, [0, 0], [16, 32]))
        stored = builder.let("stored", tile.store(loaded, [0, 0], out))
        builder.return_stmt(stored)
    return function.get_result()


_UNPINNED_WITH_LINE = next(i for i, ln in enumerate(_SOURCE_LINES, 1) if "# UNPINNED_WITH_LINE" in ln)


def _generate_unpinned_with_function() -> str:
    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    function = _build_unpinned_with_function()
    program = ir.Program([function], "P", function.span)
    optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
    return codegen.PTOCodegen().generate(optimized, emit_source_loc=True)


@pl.program
class ControlFlowProg:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel_loop(
        self,
        a: pl.Tensor[[256, 128], pl.FP32],
        out: pl.Out[pl.Tensor[[256, 128], pl.FP32]],
    ) -> pl.Tensor[[256, 128], pl.FP32]:
        acc: pl.Tensor[[256, 128], pl.FP32] = out
        for i in pl.range(2):
            ta: pl.Tile[[128, 128], pl.FP32] = pl.load(a, [i * 128, 0], [128, 128])
            te: pl.Tile[[128, 128], pl.FP32] = pl.exp(ta)
            acc = pl.store(te, [i * 128, 0], acc)
        return acc


class TestSourceLocEmission:
    """Every emitted operation carries a location naming this test file."""

    def test_every_operation_carries_a_loc(self):
        mlir = _generate(ElementwiseProg)
        ops = [ln for ln in mlir.splitlines() if _is_operation(ln)]
        assert ops, f"no operations found in:\n{mlir}"
        missing = [ln.strip() for ln in ops if not _LOC_RE.search(ln)]
        assert not missing, f"operations without loc(): {missing}"

    def test_loc_names_this_source_file(self):
        mlir = _generate(ElementwiseProg)
        for line in mlir.splitlines():
            match = _LOC_RE.search(line)
            if match is None:
                continue
            assert match.group(1) == _THIS_FILE, f"unexpected loc file in: {line.strip()}"
            assert int(match.group(2)) > 0
            assert int(match.group(3)) > 0

    def test_loc_names_the_statement_not_the_def_line(self):
        """Regression guard for the statement-span fallback.

        ``ConvertTensorToTileOps`` rebuilds these tile ops carrying the enclosing
        function's span. Reading ``Call::span_`` alone would report the ``def``
        line for every one of them; codegen must fall back to the statement span.
        """
        mlir = _generate(ElementwiseProg)

        def loc_line_of(op_name: str) -> int:
            line = next(ln for ln in mlir.splitlines() if op_name in ln)
            match = _LOC_RE.search(line)
            assert match is not None, f"{op_name} carries no loc: {line.strip()}"
            return int(match.group(2))

        assert loc_line_of("pto.tadd") == _ADD_LINE
        assert loc_line_of("pto.texp") == _EXP_LINE
        # Distinct statements must not collapse onto one line.
        assert loc_line_of("pto.tadd") != loc_line_of("pto.texp")

    def test_structural_lines_carry_no_loc(self):
        """A brace or block label with a trailing loc(...) is a parse error."""
        mlir = _generate(ControlFlowProg)
        structural = [ln for ln in mlir.splitlines() if _is_structural(ln)]
        assert any("scf.for" in ln for ln in structural), f"no scf.for region in:\n{mlir}"
        offenders = [ln.strip() for ln in structural if "loc(" in ln]
        assert not offenders, f"structural lines must not carry loc(): {offenders}"

    def test_constants_carry_no_loc(self):
        """arith.constant is deduplicated across uses, so no span fits it."""
        mlir = _generate(ElementwiseProg)
        constants = [ln for ln in mlir.splitlines() if "arith.constant" in ln]
        assert constants, f"no constants section in:\n{mlir}"
        assert not [ln.strip() for ln in constants if "loc(" in ln]


class TestPrologueSpan:
    """Tensor parameter views prefer the function location and otherwise use the parameter location."""

    def test_make_tensor_view_carries_the_function_span(self):
        assert _PROLOGUE_DEF_LINE != _PROLOGUE_PARAM_LINE, "markers collapsed onto one line"
        mlir = _generate(PrologueProg)
        views = [ln for ln in mlir.splitlines() if "pto.make_tensor_view" in ln]
        assert views, f"no make_tensor_view in:\n{mlir}"
        for line in views:
            match = _LOC_RE.search(line)
            assert match is not None, f"make_tensor_view carries no loc: {line.strip()}"
            reported = int(match.group(2))
            assert reported == _PROLOGUE_DEF_LINE, (
                f"{line.strip()} reports line {reported}, expected the function def line "
                f"{_PROLOGUE_DEF_LINE} (param line is {_PROLOGUE_PARAM_LINE})"
            )

    def test_views_use_parameter_spans_when_function_span_is_unknown(self):
        builder = ir.IRBuilder()
        builder.begin_function("copy", type=ir.FunctionType.InCore)
        tensor = ir.TensorType([16, 32], ir.DataType.FP32)
        a = builder.func_arg("a", tensor, ir.Span("kernel.py", 10, 5))
        out = builder.func_arg("out", tensor, ir.Span("kernel.py", 11, 5), ir.ParamDirection.Out)
        builder.return_type(tensor)
        loaded = builder.let("loaded", tile.load(a, [0, 0], [16, 32]))
        builder.return_stmt(builder.let("stored", tile.store(loaded, [0, 0], out)))
        func = builder.end_function()
        mlir = _generate(ir.Program([func], "P", func.span))
        views = [line for line in mlir.splitlines() if "pto.make_tensor_view" in line]
        assert len(views) == 2
        for view, row in zip(views, (10, 11), strict=True):
            assert view.endswith(f' loc("kernel.py":{row}:5)')

    def test_unpinned_context_manager_carries_user_span(self):
        mlir = _generate_unpinned_with_function()
        views = [ln for ln in mlir.splitlines() if "pto.make_tensor_view" in ln]
        assert views, f"no make_tensor_view in:\n{mlir}"
        for line in views:
            match = _LOC_RE.search(line)
            assert match is not None, f"make_tensor_view carries no loc: {line.strip()}"
            assert int(match.group(2)) == _UNPINNED_WITH_LINE
            assert "contextlib.py" not in line

    def test_vec_tile_parameter_setup_carries_function_span(self):
        @pl.function(type=pl.FunctionType.AIV)
        def borrowed_tile(src: pl.Tile[[128], pl.FP32, pl.MemorySpace.Vec]):
            with pl.reg_scope():
                value = pl.reg.load(src, lanes=64)
                _stored = pl.reg.store(src, value=value)

        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)
        program = ir.Program([borrowed_tile], "BorrowedTile", borrowed_tile.span)
        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
        mlir = codegen.PTOCodegen().generate(optimized, emit_source_loc=True)
        # These parameter handles are emitted before the user body and must
        # inherit the function location just like synthesized GM views.
        handles = [ln for ln in mlir.splitlines() if "pto.castptr" in ln or "pto.alloc_tile" in ln]
        assert any("pto.castptr" in ln for ln in handles)
        assert any("pto.alloc_tile" in ln for ln in handles)
        for line in handles:
            match = _LOC_RE.search(line)
            assert match is not None, line
            assert match.group(1) == borrowed_tile.span.filename
            assert int(match.group(2)) == borrowed_tile.span.begin_line

    def test_vec_tile_setup_uses_its_own_parameter_location(self):
        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)
        builder = ir.IRBuilder()
        builder.begin_function("borrowed", type=ir.FunctionType.AIV)
        for name, row in (("src", 10), ("dst", 11)):
            tile_type = ir.TileType(
                [1, 128], ir.DataType.FP32, ir.MemRef(name), memory_space=ir.MemorySpace.Vec
            )
            builder.func_arg(name, tile_type, ir.Span("kernel.py", row, 5))
        func = builder.end_function()
        mlir = codegen.PTOCodegen().generate(ir.Program([func], "P", func.span), emit_source_loc=True)
        for op in ("pto.castptr", "pto.alloc_tile"):
            ops = [line for line in mlir.splitlines() if op in line]
            for line, row in zip(ops, (10, 11), strict=True):
                assert line.endswith(f' loc("kernel.py":{row}:5)')


class TestSourceLocDisabled:
    """emit_source_loc=False must reproduce the pre-location output exactly."""

    @pytest.mark.parametrize("program_cls", [ElementwiseProg, ControlFlowProg])
    def test_disabled_output_is_the_loc_stripped_output(self, program_cls):
        with_loc = _generate(program_cls, emit_source_loc=True)
        without_loc = _generate(program_cls, emit_source_loc=False)
        assert "loc(" not in without_loc
        stripped = "\n".join(_LOC_RE.sub("", ln) for ln in with_loc.splitlines())
        assert stripped == without_loc.rstrip("\n")


class TestUnknownSpan:
    """A node with no usable span emits no location rather than a bogus one."""

    def test_unknown_span_emits_no_loc(self):
        span = ir.Span.unknown()
        assert not span.is_valid() or not span.filename

    def test_synthesized_ops_do_not_invent_a_location(self):
        """Ops whose span is unknown are simply left unannotated."""
        mlir = _generate(ElementwiseProg)
        # A location is never emitted with an empty filename or a non-positive line.
        assert 'loc("":' not in mlir
        assert not re.search(r"loc\(\"[^\"]*\":-?0*:", mlir)
        assert ":-1:" not in mlir


class TestMultiLineStatements:
    """A statement spanning several lines still resolves to one location."""

    def test_multi_line_call_reports_the_statement_start_line(self):
        """Locations stay within the statement that produced them.

        A Call span is trusted only when it is nested inside the enclosing
        statement's span — both ends, not just the start. A multi-line statement
        is where those ends genuinely differ, so every operation it lowers to must
        report a line inside the statement's own range.
        """
        mlir = _generate(MultiLineProg)
        add_line = next(ln for ln in mlir.splitlines() if "pto.tadd" in ln)
        match = _LOC_RE.search(add_line)
        assert match is not None, f"pto.tadd carries no loc: {add_line.strip()}"
        reported = int(match.group(2))
        start, end = _MULTILINE_ADD_RANGE
        assert start <= reported <= end, (
            f"pto.tadd reports line {reported}, outside its statement range {start}-{end}"
        )


class TestPathEscaping:
    """A source path is an arbitrary OS string; unescaped bytes break parsing."""

    def test_special_characters_in_source_path_are_escaped(self, tmp_path):
        """A quote, a backslash and a control character must all survive escaping.

        MLIR rejects an unescaped quote or control character inside a string
        literal, so any of them would make the whole module unparseable. POSIX
        allows every byte except `/` and NUL in a path, so all three are reachable.
        """
        try:
            src_dir = tmp_path / 'q"d\\ir\ttab'
            src_dir.mkdir()
        except OSError:  # filesystem rejects these bytes in names (e.g. Windows)
            pytest.skip("filesystem does not allow quotes or control characters in path names")

        module_path = src_dir / "kern.py"
        module_path.write_text(
            "import pypto.language as pl\n"
            "\n"
            "@pl.program\n"
            "class P:\n"
            "    @pl.function(type=pl.FunctionType.InCore)\n"
            "    def k(self, a: pl.Tensor[[128, 128], pl.FP32],\n"
            "          o: pl.Out[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:\n"
            "        t: pl.Tile[[128, 128], pl.FP32] = pl.load(a, [0, 0], [128, 128])\n"
            "        e: pl.Tile[[128, 128], pl.FP32] = pl.exp(t)\n"
            "        u: pl.Tensor[[128, 128], pl.FP32] = pl.store(e, [0, 0], o)\n"
            "        return u\n"
        )

        spec = importlib.util.spec_from_file_location("pypto_loc_escape_case", module_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
            mlir = _generate(module.P)
        finally:
            sys.modules.pop(spec.name, None)

        texp_line = next(ln for ln in mlir.splitlines() if "pto.texp" in ln)
        assert '\\"d' in texp_line, f"quote left unescaped in: {texp_line.strip()!r}"
        assert "\\\\ir" in texp_line, f"backslash left unescaped in: {texp_line.strip()!r}"
        assert "\\t" in texp_line, f"tab left unescaped in: {texp_line.strip()!r}"
        # No raw control character reached the literal — that alone would make the
        # module unparseable regardless of the visible escapes above.
        assert "\t" not in texp_line, f"raw tab emitted in: {texp_line.strip()!r}"
        # The escaped form still parses back out as a single location, and
        # unescaping it recovers the exact path on disk.
        match = _LOC_RE.search(texp_line)
        assert match is not None
        unescaped = match.group(1).replace('\\"', '"').replace("\\t", "\t").replace("\\\\", "\\")
        assert unescaped == str(module_path)


class TestEnvironmentDefault:
    """PYPTO_EMIT_PTO_LOC is the no-rebuild kill switch for an ptoas that chokes."""

    @pytest.mark.parametrize(
        ("env_value", "expected"),
        [
            (None, True),
            ("1", True),
            ("true", True),
            ("0", False),
            ("false", False),
            ("False", False),
            ("off", False),
            ("no", False),
        ],
    )
    def test_env_var_controls_the_default(self, monkeypatch, env_value, expected):
        if env_value is None:
            monkeypatch.delenv("PYPTO_EMIT_PTO_LOC", raising=False)
        else:
            monkeypatch.setenv("PYPTO_EMIT_PTO_LOC", env_value)
        assert emit_source_loc_default() is expected


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
