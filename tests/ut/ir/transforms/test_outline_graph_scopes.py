# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""OutlineGraphScopes — ``with pl.graph("name"):`` becomes a FunctionType.Graph function.

The point of the pass is that the scope form and ``@pl.jit.graph`` converge here:
everything downstream (LegalizeGraphBoundary, the Graph verifier, codegen) sees a
Graph function plus a Call either way, and none of it needs to know which surface
the user wrote. The tests assert that convergence, not just that something was
outlined.
"""
# Traced/DSL test bodies and helpers: the unified facade returns
# `Tensor | Scalar` (and `Tuple` for multi-value returns), which a body cannot
# narrow, and the tracing decorators' attribute forms are untyped. The rules
# below are the resulting test-shape noise, not a bug signal.

import pypto
import pypto.language as pl
import pytest
from pypto import ir, passes
from pypto.backend import BackendType
from pypto.ir.printer import python_print
from pypto.language.parser.diagnostics import ParserSyntaxError, UndefinedVariableError


def _graph_funcs(prog):
    """Graph-typed functions in ``prog``, in program order."""
    return [f for f in prog.functions.values() if f.func_type == ir.FunctionType.Graph]


@pytest.mark.parametrize(
    "view_statements",
    [
        "view = buffer",
        "view = pl.reshape(buffer, [32, 64])",
        "view = pl.slice(buffer, [16, 64], [0, 0])",
        "flat = pl.reshape(buffer, [32, 64])\n            view = pl.slice(flat, [16, 64], [0, 0])",
    ],
)
@pytest.mark.parametrize("read_before_write", [False, True])
def test_graph_view_write_tracks_captured_storage(view_statements, read_before_write):
    """A local view's writer determines the backing parameter's direction."""
    value = "pl.load(view, [0, 0], [8, 64])" if read_before_write else "pl.tile.full([8, 64], pl.FP32, 1.0)"
    before = pl.parse(f"""
import pypto.language as pl
@pl.program
class Before:
    @pl.function
    def main(self, buffer: pl.InOut[pl.Tensor[[16, 128], pl.FP32]]) -> pl.Tensor[[16, 128], pl.FP32]:
        with pl.graph("layer"):
            {view_statements}
            with pl.at(level=pl.Level.CORE_GROUP):
                value = {value}
                view = pl.store(value, [0, 0], view)
        return buffer
""")
    assert isinstance(before, ir.Program)
    after = passes.outline_graph_scopes()(passes.convert_to_ssa()(before))
    graph = _graph_funcs(after)[0]
    expected = ir.ParamDirection.InOut if read_before_write else ir.ParamDirection.Out
    assert list(graph.param_directions) == [expected]


@pytest.mark.parametrize("submit", [False, True])
@pytest.mark.parametrize("direction", ["Out", "InOut"])
def test_graph_callee_view_write_tracks_captured_storage(submit, direction):
    """Both call kinds attribute a view argument's effects to its backing tensor."""
    launch = "_, done = pl.submit(self.update, view)" if submit else "view = self.update(view)"
    before = pl.parse(f"""
import pypto.language as pl
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def update(self, view: pl.{direction}[pl.Tensor[[32, 64], pl.FP32]]) -> pl.Tensor[[32, 64], pl.FP32]:
        value = pl.tile.full([8, 64], pl.FP32, 1.0)
        view = pl.store(value, [0, 0], view)
        return view
    @pl.function
    def main(self, buffer: pl.InOut[pl.Tensor[[16, 128], pl.FP32]]) -> pl.Tensor[[16, 128], pl.FP32]:
        with pl.graph("layer"):
            view = pl.reshape(buffer, [32, 64])
            with pl.manual_scope():
                {launch}
        return buffer
""")
    assert isinstance(before, ir.Program)
    after = passes.outline_graph_scopes()(passes.convert_to_ssa()(before))
    expected = ir.ParamDirection.Out if direction == "Out" else ir.ParamDirection.InOut
    assert list(_graph_funcs(after)[0].param_directions) == [expected]


def test_graph_fresh_result_does_not_alias_input_view():
    """Writing a fresh arithmetic result must leave the captured input read-only."""

    @pl.program
    class Before:
        @pl.function
        def main(self, buffer: pl.Tensor[[16, 128], pl.FP32]):
            with pl.graph("layer"):
                view = pl.reshape(buffer, [32, 64])
                fresh = pl.add(view, view)
                with pl.at(level=pl.Level.CORE_GROUP):
                    value = pl.load(fresh, [0, 0], [8, 64])
                    fresh = pl.store(value, [0, 0], fresh)

    after = passes.outline_graph_scopes()(passes.convert_to_ssa()(Before))
    assert list(_graph_funcs(after)[0].param_directions) == [ir.ParamDirection.In]


@pytest.mark.parametrize("submit", [False, True])
@pytest.mark.parametrize("fresh_result", [False, True])
def test_graph_reads_returned_call_storage(submit, fresh_result):
    """A read after a partial Out write needs the backing input, through either call kind.

    A callee returning a fresh allocation is the negative control: its read
    must not turn the unrelated write-only input into InOut.
    """
    launch = "view, done = pl.submit(self.update, view)" if submit else "view = self.update(view)"
    result = "pl.create_tensor([32, 64], pl.FP32)" if fresh_result else "view"
    before = pl.parse(f"""
import pypto.language as pl
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def update(self, view: pl.Out[pl.Tensor[[32, 64], pl.FP32]]) -> pl.Tensor[[32, 64], pl.FP32]:
        value = pl.tile.full([8, 64], pl.FP32, 1.0)
        view = pl.store(value, [0, 0], view)
        result = {result}
        return result
    @pl.function(type=pl.FunctionType.InCore)
    def consume(
        self, view: pl.Tensor[[32, 64], pl.FP32], dst: pl.Out[pl.Tensor[[8, 64], pl.FP32]]
    ) -> pl.Tensor[[8, 64], pl.FP32]:
        value = pl.load(view, [16, 0], [8, 64])
        dst = pl.store(value, [0, 0], dst)
        return dst
    @pl.function
    def main(
        self, buffer: pl.InOut[pl.Tensor[[16, 128], pl.FP32]], dst: pl.Out[pl.Tensor[[8, 64], pl.FP32]]
    ) -> pl.Tensor[[8, 64], pl.FP32]:
        with pl.graph("layer"):
            view = pl.reshape(buffer, [32, 64])
            with pl.manual_scope():
                {launch}
                dst = self.consume(view, dst)
        return dst
""")
    assert isinstance(before, ir.Program)
    after = passes.outline_graph_scopes()(passes.convert_to_ssa()(before))
    graph = _graph_funcs(after)[0]
    expected = ir.ParamDirection.Out if fresh_result else ir.ParamDirection.InOut
    directions = [
        direction
        for param, direction in zip(graph.params, graph.param_directions)
        if param.name_hint.startswith("buffer")
    ]
    assert directions == [expected]


class TestOutlineGraphScopes:
    """Outlining ``pl.graph`` regions into Graph functions."""

    def test_outline_simple_graph_scope(self):
        """A Graph region becomes a Graph function named after the region."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.graph("layer"):
                    with pl.at(level=pl.Level.CORE_GROUP):
                        y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                return pl.assemble(destination, y, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.Graph)
            def layer(
                self, x: pl.Tensor[[64], pl.FP32], y_out: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.at(level=pl.Level.CORE_GROUP):
                    y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                    _y_stored = pl.assemble(y_out, y, [0])
                return y_out

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                y_out = pl.create_tensor([64], dtype=pl.FP32)
                y: pl.Tensor[[64], pl.FP32] = self.layer(x, y_out)
                return pl.assemble(destination, y, [0])

        Before = passes.convert_to_ssa()(Before)
        Expected = passes.convert_to_ssa()(Expected)
        After = passes.outline_graph_scopes()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_scope_form_matches_decorator_form(self):
        """The outlined program is the one ``@pl.jit.graph`` would have produced.

        This is the pass's whole contract. Asserting it structurally means a
        later change that makes the scope form diverge — a different function
        type, a missing level, an extra wrapper — fails here rather than in some
        distant codegen assertion.

        Full structural equality holds here because the region captures its one
        value in the same position the decorator form declares it. Captures
        within a direction group can still differ in order from an explicit
        signature, so the system test compares boundary arity.
        """

        @pl.program
        class ScopeForm:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.graph("layer"):
                    with pl.at(level=pl.Level.CORE_GROUP):
                        y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                return pl.assemble(destination, y, [0])

        @pl.program
        class DecoratorForm:
            @pl.function(type=pl.FunctionType.Graph)
            def layer(
                self, x: pl.Tensor[[64], pl.FP32], y_out: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.at(level=pl.Level.CORE_GROUP):
                    y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                    _y_stored = pl.assemble(y_out, y, [0])
                return y_out

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                y_out = pl.create_tensor([64], dtype=pl.FP32)
                y: pl.Tensor[[64], pl.FP32] = self.layer(x, y_out)
                return pl.assemble(destination, y, [0])

        outlined = passes.outline_graph_scopes()(passes.convert_to_ssa()(ScopeForm))
        reference = passes.convert_to_ssa()(DecoratorForm)
        ir.assert_structural_equal(outlined, reference)

    def test_outlined_function_carries_orchestration_level_and_role(self):
        """A Graph body is chip-level orchestration, same as the decorator form.

        The pass stamps nothing — ``Function``'s constructor derives both for any
        orchestration-like type. Pinning it here means a change to that
        derivation shows up as a Graph losing its level rather than as a codegen
        surprise much later.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.graph("layer"):
                    with pl.at(level=pl.Level.CORE_GROUP):
                        y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                return pl.assemble(destination, y, [0])

        After = passes.outline_graph_scopes()(passes.convert_to_ssa()(Before))
        graphs = _graph_funcs(After)
        assert len(graphs) == 1
        assert graphs[0].name == "layer"
        assert graphs[0].level == ir.Level.CHIP
        assert graphs[0].role == ir.Role.Orchestrator

    def test_opaque_parent_is_not_promoted(self):
        """Deliberately *not* the ``Opaque -> Orchestration`` promotion InCore does.

        Promoting here would make any Opaque helper that happens to carry a Graph
        region eligible to be picked as the compiled entry (the backend takes the
        first Orchestration function), so which function a program compiles to
        could change with an unrelated edit.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.graph("layer"):
                    with pl.at(level=pl.Level.CORE_GROUP):
                        y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                return pl.assemble(destination, y, [0])

        After = passes.outline_graph_scopes()(passes.convert_to_ssa()(Before))
        main = After.get_function("main")
        assert main is not None
        assert main.func_type == ir.FunctionType.Opaque

    def test_orchestration_parent_stays_orchestration(self):
        """The real entry shape: a @pl.jit_trace body keeps its type across the pass."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.graph("layer"):
                    with pl.at(level=pl.Level.CORE_GROUP):
                        y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                return pl.assemble(destination, y, [0])

        After = passes.outline_graph_scopes()(passes.convert_to_ssa()(Before))
        main = After.get_function("main")
        assert main is not None
        assert main.func_type == ir.FunctionType.Orchestration

    def test_incore_scopes_inside_a_graph_region_outline_afterwards(self):
        """The InCore scope inside the region outlines on the pass-order path.

        OutlineGraphScopes runs immediately before OutlineIncoreScopes, and that
        pass keeps a Graph function Graph. If either half regressed, the region
        would reach codegen either un-outlined or as a plain Orchestration
        function, both of which lose the feature silently.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.graph("layer"):
                    with pl.at(level=pl.Level.CORE_GROUP):
                        y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                return pl.assemble(destination, y, [0])

        ssa = passes.convert_to_ssa()(Before)
        After = passes.outline_incore_scopes()(passes.outline_graph_scopes()(ssa))

        graphs = _graph_funcs(After)
        assert len(graphs) == 1
        assert graphs[0].name == "layer"
        incore = [f for f in After.functions.values() if f.func_type == ir.FunctionType.InCore]
        assert len(incore) == 1

    def test_capture_written_only_by_an_inner_kernel_is_not_left_In(self):
        """A capture handed to a callee's ``InOut`` slot must not come out ``In``.

        The region never touches ``out`` itself — its only use is the argument of
        a kernel *call*. Write evidence for a call is answered from the operator
        registry, which knows nothing about a ``GlobalVar`` callee, so without
        resolving the callee the capture keeps the seeded ``In``.

        That is the silent direction: an ``In`` boundary tensor is not a writer,
        so it loses the RAW edge against whoever reads it next, where an
        over-declared one would only over-order. ``ConvertTensorToTileOps``
        happens to repair this later, but it is a tensor->tile pass, not a
        direction-inference one; this pass must not depend on that.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def writer(
                self,
                src: pl.Tensor[[64], pl.FP32],
                dst: pl.InOut[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(src, [0], [64])
                dst = pl.store(t, [0], dst)
                return dst

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.InOut[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.graph("layer"):
                    out = self.writer(x, out)
                return out

        After = passes.outline_graph_scopes()(passes.convert_to_ssa()(Before))

        graphs = _graph_funcs(After)
        assert len(graphs) == 1
        directions = dict(zip([p.name_hint for p in graphs[0].params], graphs[0].param_directions))
        written = [n for n in directions if n.startswith("out")]
        assert len(written) == 1, f"expected one 'out' capture, got {list(directions)}"
        assert directions[written[0]] == ir.ParamDirection.InOut, (
            f"capture written by the inner kernel came out {directions[written[0]]}, "
            f"not InOut; all directions: {directions}"
        )

    def test_capture_read_by_a_submit_predicate_is_not_left_Out(self):
        """A predicate read counts, even when the same launch overwrites the value.

        ``predicate`` and ``core_num`` are first-class SSA operands on ``Submit``,
        not metadata. The read collector replaces the base walk rather than
        extending it, so anything reachable only through them has to be visited
        explicitly or it is invisible.

        Here ``rc`` goes to ``gate``'s ``Out`` slot — so the argument walk skips
        it as a pure write — and is read by that same launch's predicate, which
        the runtime evaluates on the *incoming* contents before deciding whether
        to launch. The predicate is therefore ``rc``'s only read, and dropping it
        yields ``Out``: a boundary tensor with no input edge feeding the very
        value the predicate tests. The argument skip is what exposes this, so the
        two are only ever wrong together.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def gate(self, g: pl.Out[pl.Tensor[[512, 128], pl.INT32]]) -> pl.Tensor[[512, 128], pl.INT32]:
                t = pl.load(g, [0, 0], [128, 128])
                g = pl.store(t, [0, 0], g)
                return g

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self, rc: pl.InOut[pl.Tensor[[512, 128], pl.INT32]]) -> pl.Tensor[[512, 128], pl.INT32]:
                with pl.graph("layer"):
                    with pl.manual_scope():
                        rc, _ = pl.spmd_submit(self.gate, rc, core_num=1, predicate=(rc[0, 0] > 0))
                return rc

        After = passes.outline_graph_scopes()(passes.convert_to_ssa()(Before))

        graphs = _graph_funcs(After)
        assert len(graphs) == 1
        directions = dict(zip([p.name_hint for p in graphs[0].params], graphs[0].param_directions))
        read = [n for n in directions if n.startswith("rc")]
        assert len(read) == 1, f"expected one 'rc' capture, got {list(directions)}"
        assert directions[read[0]] == ir.ParamDirection.InOut, (
            f"capture read by the submit predicate came out {directions[read[0]]}, "
            f"not InOut; all directions: {directions}"
        )

    def test_two_regions_sharing_a_name_get_distinct_functions(self):
        """Distinct regions must not collapse onto one graph key.

        The emitted symbol comes from the function name, and the runtime caches
        one Definition per symbol — so two regions that both asked to be called
        "layer" must end up with different names, or the second would replay the
        first one's recorded topology.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.graph("layer"):
                    with pl.at(level=pl.Level.CORE_GROUP):
                        y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                with pl.graph("layer"):
                    with pl.at(level=pl.Level.CORE_GROUP):
                        z: pl.Tensor[[64], pl.FP32] = pl.add(y, y)
                return pl.assemble(destination, z, [0])

        After = passes.outline_graph_scopes()(passes.convert_to_ssa()(Before))
        names = [f.name for f in _graph_funcs(After)]
        assert len(names) == 2
        assert len(set(names)) == 2, f"graph regions collapsed onto one name: {names}"

    def test_region_inside_a_loop_is_outlined_once(self):
        """The N-layer case: one recording, N call sites — one function either way."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                for _ in pl.range(4):
                    with pl.graph("layer"):
                        with pl.at(level=pl.Level.CORE_GROUP):
                            x = pl.add(x, x)
                return pl.assemble(destination, x, [0])

        After = passes.outline_graph_scopes()(passes.convert_to_ssa()(Before))
        assert len(_graph_funcs(After)) == 1


class TestOutlineGraphScopesRejections:
    """Cases the pass must reject rather than lower into a silent runtime fallback."""

    def test_nested_graph_regions_are_rejected(self):
        """The runtime cannot record a graph inside a graph, and falls back silently.

        The parser rejects the textually nested form, so this drives the pass's
        own guard by building the IR directly — the guard is the invariant, the
        parser check is the good error message.
        """

        @pl.program
        class Single:
            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                with pl.graph("inner"):
                    with pl.at(level=pl.Level.CORE_GROUP):
                        y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                return y

        class WrapInOuterGraph(ir.IRMutator):
            """Wrap the one Graph region in a second one, which the parser forbids."""

            def visit_graph_scope_stmt(self, op):
                return ir.GraphScopeStmt("outer", body=op, span=op.span)

        nested = ir.Program(
            [
                ir.Function(
                    f.name,
                    list(f.params),
                    list(f.return_types),
                    WrapInOuterGraph().visit_stmt(f.body),
                    f.span,
                    type=f.func_type,
                    level=f.level,
                    role=f.role,
                )
                for f in Single.functions.values()
            ],
            Single.name,
            Single.span,
        )

        with pytest.raises(ValueError, match=r"nested inside pl\.graph"):
            passes.outline_graph_scopes()(nested)

    @staticmethod
    def _inline_function_holding_a_graph_region():
        """An SSA program whose ``Inline`` body still carries a ``pl.graph`` region.

        The parser permits this deliberately: ``InlineFunctions`` splices such a body
        into its orchestration caller before ``OutlineGraphScopes`` runs. Reaching the
        pass with it means the pipeline was ordered wrong.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.Inline)
            def helper(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                with pl.graph("layer"):
                    y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                return y

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                z: pl.Tensor[[64], pl.FP32] = self.helper(x)
                return pl.assemble(destination, z, [0])

        return passes.convert_to_ssa()(Prog)

    def test_inline_graph_region_is_rejected_by_pre_verification(self):
        """With verification on, the declared requirement reports the mis-ordering."""
        prog = self._inline_function_holding_a_graph_region()
        with pytest.raises(pypto.Error, match=r"InlineFunctionsEliminated"):
            passes.outline_graph_scopes()(prog)

    def test_inline_graph_region_is_rejected_without_verification(self):
        """The pass rejects it on its own, with verification disabled.

        This is the case the declared requirement cannot cover: ``required`` is checked
        only by ``VerificationInstrument``, so without one a skipped function would
        otherwise keep its ``GraphScopeStmt`` while the pass still advertises
        ``GraphOutlined`` — a false property reaching codegen unnoticed.
        """
        prog = self._inline_function_holding_a_graph_region()
        with passes.PassContext([]):
            with pytest.raises(ValueError, match=r"survives in function 'helper'"):
                passes.outline_graph_scopes()(prog)

    def test_inline_functions_eliminated_is_declared_required(self):
        """The ordering the rejection enforces is also declared as a pass property.

        With verification enabled this reports the mis-ordered pipeline before the pass
        runs, instead of leaving the rejection above as the only signal.
        """
        required = passes.outline_graph_scopes().get_required_properties()
        assert required.contains(passes.IRProperty.InlineFunctionsEliminated)
        assert required.contains(passes.IRProperty.SSAForm)


class TestOutlineGraphScopesFastPath:
    """A program with no Graph region must not pay for the outliner."""

    def test_graph_free_program_is_returned_unchanged(self):
        """No ``pl.graph`` means the ScopeOutliner never runs.

        ScopeOutliner recomputes the used-after set over the whole statement suffix once
        per statement, so running it costs O(M^2) in a function of M statements. This
        pass runs on every default compilation, so a Graph-free body has to take the
        linear path — and taking it must not perturb the IR.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                with pl.at(level=pl.Level.CORE_GROUP):
                    y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                return y

        Before = passes.convert_to_ssa()(Before)
        After = passes.outline_graph_scopes()(Before)
        ir.assert_structural_equal(After, Before)
        assert _graph_funcs(After) == []


class TestGraphScopeParsing:
    """Frontend surface: what ``pl.graph`` accepts and what it refuses."""

    def test_region_name_is_required(self):
        with pytest.raises(ParserSyntaxError, match=r"exactly one positional argument"):

            @pl.program
            class Bad:
                @pl.function
                def main(
                    self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
                ) -> pl.Tensor[[64], pl.FP32]:
                    with pl.graph():
                        y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                    return pl.assemble(destination, y, [0])

    def test_region_name_must_be_a_string_literal(self):
        with pytest.raises(ParserSyntaxError, match=r"must be a string literal"):

            @pl.program
            class Bad:
                @pl.function
                def main(
                    self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
                ) -> pl.Tensor[[64], pl.FP32]:
                    # A non-string literal is exactly what this test feeds the parser.
                    with pl.graph(4):  # type: ignore[arg-type]
                        y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                    return pl.assemble(destination, y, [0])

    def test_rejected_inside_an_incore_scope(self):
        """A device scope is one task; a Graph region is a topology of them."""
        with pytest.raises(ParserSyntaxError, match=r"cannot be nested inside `pl\.at"):

            @pl.program
            class Bad:
                @pl.function
                def main(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                    with pl.at(level=pl.Level.CORE_GROUP):
                        with pl.graph("layer"):
                            y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                    return y

    def test_rejected_inside_a_hierarchy_scope(self):
        """Graph x distributed is out of scope for now (RFC #2399, open question 4).

        Rejected at the surface rather than left to reach a pass that has never
        seen the combination.
        """
        with pytest.raises(ParserSyntaxError, match=r"cannot be nested inside `pl\.at"):

            @pl.program
            class Bad:
                @pl.function(type=pl.FunctionType.Orchestration)
                def main(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                    with pl.at(level=pl.Level.HOST):
                        with pl.graph("layer"):
                            y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                    return y

    def test_rejected_inside_an_incore_function(self):
        with pytest.raises(ParserSyntaxError, match=r"not valid inside a InCore function"):

            @pl.program
            class Bad:
                @pl.function(type=pl.FunctionType.InCore)
                def kernel(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                    with pl.graph("layer"):
                        y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                    return y

    def test_textually_nested_regions_are_rejected_at_parse_time(self):
        with pytest.raises(ParserSyntaxError, match=r"cannot be nested inside another pl\.graph"):

            @pl.program
            class Bad:
                @pl.function
                def main(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                    with pl.graph("outer"):
                        with pl.graph("inner"):
                            y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                    return y

    def test_as_clause_captures_outer_completion(self):
        """A plain capture is Graph dispatch metadata and survives printing."""

        @pl.program
        class Captured:
            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.graph("layer") as _tid:
                    y: pl.Tensor[[64], pl.FP32] = pl.add(x, x)
                return pl.assemble(destination, y, [0])

        text = python_print(Captured)
        assert 'with pl.graph("layer") as _tid:' in text
        ir.assert_structural_equal(Captured, pl.parse_program(text))


def test_graph_scope_write_only_capture_retains_caller_storage():
    """A write-only captured buffer still exists before Graph replay.

    Keep the write-only signature. Call-site direction inference chooses
    OutputExisting or InOut without changing the Graph's parameter contract.
    """

    @pl.program
    class Scope:
        @pl.function(type=pl.FunctionType.InCore)
        def copy(
            self,
            a: pl.Tensor[[16, 128], pl.FP32],
            out: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
        ) -> pl.Tensor[[16, 128], pl.FP32]:
            x = pl.load(a, [0, 0], [16, 128])
            pl.store(x, [0, 0], out)
            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            a: pl.Tensor[[16, 128], pl.FP32],
            out: pl.InOut[pl.Tensor[[16, 128], pl.FP32]],
        ) -> pl.Tensor[[16, 128], pl.FP32]:
            with pl.graph("layer"):
                result = self.copy(a, out)
            return result

    outlined = passes.outline_graph_scopes()(passes.convert_to_ssa()(Scope))
    graph = _graph_funcs(outlined)[0]
    directions = {p.name_hint: d for p, d in zip(graph.params, graph.param_directions, strict=True)}
    assert [d for name, d in directions.items() if name.startswith("out")] == [ir.ParamDirection.Out]
    assert [d for name, d in directions.items() if name.startswith("a")] == [ir.ParamDirection.In]

    @pl.program
    class Explicit:
        @pl.function(type=pl.FunctionType.InCore)
        def copy(
            self,
            a: pl.Tensor[[16, 128], pl.FP32],
            out: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
        ) -> pl.Tensor[[16, 128], pl.FP32]:
            x = pl.load(a, [0, 0], [16, 128])
            pl.store(x, [0, 0], out)
            return out

        @pl.function(type=pl.FunctionType.Graph)
        def layer(
            self,
            a: pl.Tensor[[16, 128], pl.FP32],
            out: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
        ) -> pl.Tensor[[16, 128], pl.FP32]:
            result = self.copy(a, out)
            return result

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            a: pl.Tensor[[16, 128], pl.FP32],
            out: pl.InOut[pl.Tensor[[16, 128], pl.FP32]],
        ) -> pl.Tensor[[16, 128], pl.FP32]:
            result = self.layer(a, out)
            return result

    # The outliner returns the captured output, while the explicit source names
    # the alias returned by copy. NormalizeReturnOrder canonicalizes that alias
    # before dependency derivation and Graph boundary legalization in production.
    expected = passes.convert_to_ssa()(Explicit)
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        for transform in (
            passes.normalize_return_order(),
            passes.derive_call_directions(),
            passes.auto_derive_task_dependencies(),
            passes.legalize_graph_boundary(),
        ):
            outlined = transform(outlined)
            expected = transform(expected)
    ir.assert_structural_equal(outlined, expected)


def test_graph_scope_captures_caller_allocated_write_only_buffer():
    """Allocation before the Graph must remain owned by the caller.

    Keep the write-only signature. Call-site direction inference chooses
    OutputExisting or InOut without changing the Graph's parameter contract.
    """

    @pl.program
    class Scope:
        @pl.function(type=pl.FunctionType.InCore)
        def copy(
            self,
            a: pl.Tensor[[16, 128], pl.FP32],
            out: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
        ) -> pl.Tensor[[16, 128], pl.FP32]:
            x = pl.load(a, [0, 0], [16, 128])
            pl.store(x, [0, 0], out)
            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            a: pl.Tensor[[16, 128], pl.FP32],
            destination: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
        ) -> pl.Tensor[[16, 128], pl.FP32]:
            out = pl.create_tensor([16, 128], dtype=pl.FP32)
            with pl.graph("layer"):
                result = self.copy(a, out)
            return pl.assemble(destination, result, [0, 0])

    outlined = passes.outline_graph_scopes()(passes.convert_to_ssa()(Scope))
    graph = _graph_funcs(outlined)[0]
    directions = {p.name_hint: d for p, d in zip(graph.params, graph.param_directions, strict=True)}
    assert [d for name, d in directions.items() if name.startswith("out")] == [ir.ParamDirection.Out]
    assert [d for name, d in directions.items() if name.startswith("a")] == [ir.ParamDirection.In]


@pytest.mark.parametrize("capture", ["ready", "done"])
@pytest.mark.parametrize("roundtrip", [False, True])
@pytest.mark.parametrize("iterations", [0, 4])
@pytest.mark.parametrize("loop_kind", ["for", "while"])
def test_repeated_graph_capture_keeps_loop_carried_dependency(capture, roundtrip, iterations, loop_kind):
    """Reusing the capture equals explicitly assigning a fresh completion back."""
    writeback = "                ready = done\n" if capture == "done" else ""
    loop_header = (
        f"for i in pl.range({iterations}):"
        if loop_kind == "for"
        else f"i = 0\n            while i < {iterations}:"
    )
    increment = "                i = i + 1\n" if loop_kind == "while" else ""
    before = pl.parse_program(f"""@pl.program
class Before:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
        with pl.manual_scope():
            with pl.at(level=pl.Level.CORE_GROUP) as ready:
                pl.store(pl.load(c, [0, 0], [128, 128]), [0, 0], c)
            {loop_header}
                with pl.graph("layer", deps=[ready]) as {capture}:
                    with pl.at(level=pl.Level.CORE_GROUP):
                        pl.store(pl.load(c, [0, 0], [128, 128]), [0, 0], c)
{writeback}{increment}            with pl.at(level=pl.Level.CORE_GROUP, deps=[ready]):
                pl.store(pl.load(c, [0, 0], [128, 128]), [0, 0], c)
        return c
""")
    if roundtrip:
        before = pl.parse_program(python_print(before))
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        after = passes.outline_incore_scopes()(passes.outline_graph_scopes()(passes.convert_to_ssa()(before)))
    expected_header = (
        f"for index, (incoming, current) in pl.range({iterations}, init_values=(seed, initial)):"
        if loop_kind == "for"
        else "counter: pl.Scalar[pl.INDEX] = 0\n"
        "            for counter_in, incoming, current in pl.while_(init_values=(counter, seed, initial)):"
    )
    expected_condition = (
        f"                pl.cond(counter_in < {iterations})\n" if loop_kind == "while" else ""
    )
    expected_yield = (
        "                final_id, final_tensor = pl._dump.yield_(\n"
        "                    completed, updated,\n"
        "                    types=[pl.Scalar[pl.TASK_ID], pl.Tensor[[128, 128], pl.FP32]]\n"
        "                )\n"
        if loop_kind == "for"
        else "                next_counter: pl.Scalar[pl.INDEX] = counter_in + 1\n"
        "                counter_out, final_id, final_tensor = pl._dump.yield_(\n"
        "                    next_counter, completed, updated,\n"
        "                    types=[pl.Scalar[pl.INDEX], pl.Scalar[pl.TASK_ID],\n"
        "                           pl.Tensor[[128, 128], pl.FP32]]\n"
        "                )\n"
    )
    # Independent expected IR: the backedge yields the Graph's completion,
    # never the incoming dependency. No pass under test constructs Expected.
    expected = pl.parse_program(f"""@pl.program
class Expected:
    @pl.function(
        type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker
    )
    def layer_incore_0(c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
        stored: pl.Tensor[[128, 128], pl.FP32] = pl.tile.store(
            pl.tile.load(c, [0, 0], [128, 128], [128, 128]), [0, 0], c
        )
        copied: pl.Tensor[[128, 128], pl.FP32] = stored
        return c

    @pl.function(type=pl.FunctionType.Graph, level=pl.Level.CHIP, role=pl.Role.Orchestrator)
    def layer(self, c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
        result: pl.Tensor[[128, 128], pl.FP32] = self.layer_incore_0(c)
        return result

    @pl.function(
        type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker
    )
    def main_incore_0(c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
        stored: pl.Tensor[[128, 128], pl.FP32] = pl.tile.store(
            pl.tile.load(c, [0, 0], [128, 128], [128, 128]), [0, 0], c
        )
        return c

    @pl.function(
        type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker
    )
    def main_incore_1(c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
        stored: pl.Tensor[[128, 128], pl.FP32] = pl.tile.store(
            pl.tile.load(c, [0, 0], [128, 128], [128, 128]), [0, 0], c
        )
        return c

    @pl.function(type=pl.FunctionType.Orchestration, level=pl.Level.CHIP, role=pl.Role.Orchestrator)
    def main(self, c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
        with pl.scope(mode=pl.ScopeMode.MANUAL):
            seed_result: pl.Tuple[pl.Tensor[[128, 128], pl.FP32], pl.Scalar[pl.TASK_ID]] = pl.submit(
                self.main_incore_0, c
            )
            initial: pl.Tensor[[128, 128], pl.FP32] = seed_result[0]
            seed: pl.Scalar[pl.TASK_ID] = seed_result[1]
            {expected_header}
{expected_condition}                graph_result: pl.Tuple[
                    pl.Tensor[[128, 128], pl.FP32], pl.Scalar[pl.TASK_ID]
                ] = pl.submit(self.layer, current, deps=[incoming])
                updated: pl.Tensor[[128, 128], pl.FP32] = graph_result[0]
                captured: pl.Scalar[pl.TASK_ID] = graph_result[1]
                completed: pl.Scalar[pl.TASK_ID] = captured
{expected_yield}            consumer_result: pl.Tuple[
                pl.Tensor[[128, 128], pl.FP32], pl.Scalar[pl.TASK_ID]
            ] = pl.submit(self.main_incore_1, final_tensor, deps=[final_id])
            result: pl.Tensor[[128, 128], pl.FP32] = consumer_result[0]
            consumer: pl.Scalar[pl.TASK_ID] = consumer_result[1]
        return result
""")
    ir.assert_structural_equal(after, expected)


class TestGraphArrayEscapeGuard:
    def test_external_ready_array_still_cannot_escape_a_graph(self):
        """Readiness is passed by explicit outer deps/completion, not an array ABI."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def increment(
                self, c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]
            ) -> pl.Tensor[[128, 128], pl.FP32]:
                t = pl.load(c, [0, 0], [128, 128])
                return pl.store(pl.add(t, 1.0), [0, 0], c)

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self, c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
                with pl.manual_scope():
                    c, seed = pl.submit(self.increment, c)
                    ready = pl.array.create(1, pl.TASK_ID)
                    ready[0] = seed
                    for _ in pl.range(3):
                        with pl.graph("layer"):
                            c, inner = pl.submit(self.increment, c, deps=[ready[0]])
                            ready[0] = inner
                    c, consumer = pl.submit(self.increment, c, deps=[ready[0]])
                return c

        with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
            outlined = passes.outline_graph_scopes()(passes.convert_to_ssa()(Before))
            graphs = _graph_funcs(outlined)
            assert len(graphs) == 1
            lowered = passes.outline_incore_scopes()(outlined)
            with pytest.raises(ValueError, match="writes an external TaskId array"):
                passes.legalize_graph_boundary()(passes.normalize_return_order()(lowered))


def _graph_dispatch_scope_source(incoming, capture, *, consumer_tid="done"):
    seed = (
        """            with pl.at(level=pl.Level.CORE_GROUP) as seed:
                t = pl.load(c, [0, 0], [128, 128])
                pl.store(pl.add(t, 1.0), [0, 0], c)
"""
        if incoming
        else ""
    )
    dep_kw = ", deps=[seed]" if incoming else ""
    target = " as done" if capture else ""
    consumer = (
        f"""            with pl.at(level=pl.Level.CORE_GROUP, deps=[{consumer_tid}]):
                t = pl.load(c, [0, 0], [128, 128])
                pl.store(pl.add(t, 1.0), [0, 0], c)
"""
        if capture
        else ""
    )
    return f'''@pl.program
class P:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
        with pl.manual_scope():
{seed}            with pl.graph("layer"{dep_kw}, dumps=[c]){target}:
                local = pl.array.create(1, pl.TASK_ID)
                with pl.at(level=pl.Level.CORE_GROUP) as first:
                    t = pl.load(c, [0, 0], [128, 128])
                    pl.store(pl.add(t, 1.0), [0, 0], c)
                local[0] = first
                with pl.at(level=pl.Level.CORE_GROUP, deps=[local[0]]):
                    t = pl.load(c, [0, 0], [128, 128])
                    pl.store(pl.add(t, 1.0), [0, 0], c)
{consumer}        return c
'''


class TestGraphScopeDispatch:
    @pytest.mark.parametrize("incoming,capture", [(True, True), (True, False), (False, True)])
    def test_scope_reuses_outer_submit_metadata(self, incoming, capture):
        """Only outer readiness metadata crosses the boundary; local ids stay inside."""
        before = pl.parse_program(_graph_dispatch_scope_source(incoming, capture))
        text = python_print(before)
        ir.assert_structural_equal(before, pl.parse_program(text))
        with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
            after = passes.outline_incore_scopes()(
                passes.outline_graph_scopes()(passes.convert_to_ssa()(before))
            )
            # The literal expected IR keeps the local TaskId array and its two
            # submissions inside layer. Only outer readiness and dumps belong
            # to the Graph submission; completion is a distinct outer TaskId.
            seed_function = (
                """    @pl.function(type=pl.FunctionType.InCore,
                 level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
    def main_incore_0(c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
        tile: pl.Tile[[128, 128], pl.FP32] = pl.tile.load(c, [0, 0], [128, 128], [128, 128])
        stored: pl.Tensor[[128, 128], pl.FP32] = pl.tile.store(pl.tile.adds(tile, 1.0), [0, 0], c)
        return c
"""
                if incoming
                else ""
            )
            consumer_name = "main_incore_1" if incoming else "main_incore_0"
            consumer_function = (
                f"""    @pl.function(type=pl.FunctionType.InCore,
                 level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
    def {consumer_name}(c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
        tile: pl.Tile[[128, 128], pl.FP32] = pl.tile.load(c, [0, 0], [128, 128], [128, 128])
        stored: pl.Tensor[[128, 128], pl.FP32] = pl.tile.store(pl.tile.adds(tile, 1.0), [0, 0], c)
        return c
"""
                if capture
                else ""
            )
            seed_submit = (
                """            seed_result: pl.Tuple[pl.Tensor[[128, 128], pl.FP32],
                                  pl.Scalar[pl.TASK_ID]] = pl.submit(self.main_incore_0, c)
            graph_input: pl.Tensor[[128, 128], pl.FP32] = seed_result[0]
            seed: pl.Scalar[pl.TASK_ID] = seed_result[1]
"""
                if incoming
                else ""
            )
            graph_input = "graph_input" if incoming else "c"
            incoming_deps = ", deps=[seed]" if incoming else ""
            consumer_submit = (
                f"""            consumer_result: pl.Tuple[pl.Tensor[[128, 128], pl.FP32],
                                      pl.Scalar[pl.TASK_ID]] = pl.submit(
                self.{consumer_name}, graph_output, deps=[completion])
            output: pl.Tensor[[128, 128], pl.FP32] = consumer_result[0]
            final_id: pl.Scalar[pl.TASK_ID] = consumer_result[1]
"""
                if capture
                else ""
            )
            returned = "output" if capture else "graph_output"
            expected = pl.parse_program(f"""@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
    def layer_incore_0(c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
        tile: pl.Tile[[128, 128], pl.FP32] = pl.tile.load(c, [0, 0], [128, 128], [128, 128])
        stored: pl.Tensor[[128, 128], pl.FP32] = pl.tile.store(pl.tile.adds(tile, 1.0), [0, 0], c)
        copied: pl.Tensor[[128, 128], pl.FP32] = stored
        return c
    @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
    def layer_incore_1(c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
        tile: pl.Tile[[128, 128], pl.FP32] = pl.tile.load(c, [0, 0], [128, 128], [128, 128])
        stored: pl.Tensor[[128, 128], pl.FP32] = pl.tile.store(pl.tile.adds(tile, 1.0), [0, 0], c)
        copied: pl.Tensor[[128, 128], pl.FP32] = stored
        return c
    @pl.function(type=pl.FunctionType.Graph, level=pl.Level.CHIP, role=pl.Role.Orchestrator)
    def layer(self, c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
        local: pl.Array[1, pl.TASK_ID] = pl.array.create(1, dtype=pl.TASK_ID)
        first_result: pl.Tuple[pl.Tensor[[128, 128], pl.FP32], pl.Scalar[pl.TASK_ID]] = pl.submit(
            self.layer_incore_0, c)
        first_output: pl.Tensor[[128, 128], pl.FP32] = first_result[0]
        first: pl.Scalar[pl.TASK_ID] = first_result[1]
        local_updated: pl.Array[1, pl.TASK_ID] = pl.array.update_element(local, 0, first)
        deps_buffer: pl.Array[1, pl.TASK_ID] = pl.array.create(1, dtype=pl.TASK_ID)
        deps_updated: pl.Array[1, pl.TASK_ID] = pl.array.update_element(
            deps_buffer, 0, pl.array.get_element(local_updated, 0))
        second_result: pl.Tuple[pl.Tensor[[128, 128], pl.FP32], pl.Scalar[pl.TASK_ID]] = pl.submit(
            self.layer_incore_1, first_output, deps=[deps_updated])
        second_output: pl.Tensor[[128, 128], pl.FP32] = second_result[0]
        second: pl.Scalar[pl.TASK_ID] = second_result[1]
        return second_output
{seed_function}{consumer_function}    @pl.function(type=pl.FunctionType.Orchestration,
                 level=pl.Level.CHIP, role=pl.Role.Orchestrator)
    def main(self, c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
        with pl.scope(mode=pl.ScopeMode.MANUAL):
{seed_submit}            graph_result: pl.Tuple[pl.Tensor[[128, 128], pl.FP32],
                                   pl.Scalar[pl.TASK_ID]] = pl.submit(
                self.layer, {graph_input}{incoming_deps}, dumps=[{graph_input}])
            graph_output: pl.Tensor[[128, 128], pl.FP32] = graph_result[0]
            completion: pl.Scalar[pl.TASK_ID] = graph_result[1]
{consumer_submit}        return {returned}
""")
            ir.assert_structural_equal(after, expected)
            assert "system.task_invalid" not in python_print(after)
            props = passes.IRPropertySet()
            for prop in [
                passes.IRProperty.SSAForm,
                passes.IRProperty.UseAfterDef,
                passes.IRProperty.AssignTypeSymmetry,
            ]:
                props.insert(prop)
            diagnostics = passes.PropertyVerifierRegistry.verify(props, after)
            assert not diagnostics, [diag.message for diag in diagnostics]
            passes.legalize_graph_boundary()(passes.normalize_return_order()(after))

    def test_local_task_id_still_cannot_escape(self):
        # Reject at the symbol boundary instead of manufacturing a Graph return.
        with pytest.raises(UndefinedVariableError, match="Undefined variable 'first'"):
            pl.parse_program(_graph_dispatch_scope_source(True, True, consumer_tid="first"))

    def test_capture_target_must_be_one_name(self):
        source = _graph_dispatch_scope_source(False, True).replace(" as done:", " as (left, right):")
        with pytest.raises(ParserSyntaxError, match="plain variable name"):
            pl.parse_program(source)


@pytest.mark.parametrize(
    ("submit_kwarg", "after"),
    [
        (", deps=[seed]", ""),
        (", predicate=(gate[0, 0] > 0)", ""),
        ("", "            pl.system.task_dummy(deps=[done])\n"),
    ],
    ids=["incoming-dependency", "predicate", "completion-consumer"],
)
def test_tmr_reports_unsupported_graph_submit(submit_kwarg, after):
    program = pl.parse_program(f"""@pl.program
class Pipeline:
    @pl.function(type=pl.FunctionType.Graph)
    def layer(self, c: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
        with pl.at(level=pl.Level.CORE_GROUP):
            tile = pl.load(c, [0, 0], [16, 16])
            pl.store(pl.add(tile, 1.0), [0, 0], c)
        return c

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, c: pl.InOut[pl.Tensor[[16, 16], pl.FP32]], gate: pl.Tensor[[1, 1], pl.INT32]):
        with pl.manual_scope():
            seed = pl.system.task_dummy(deps=[])
            c, done = pl.submit(self.layer, c{submit_kwarg})
{after}        return c
""")
    with passes.PassContext([], runtime=passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER):
        with pytest.raises(ValueError, match=r"TMR cannot lower Graph submit.*layer"):
            passes.lower_graph_for_runtime()(program)


@pytest.mark.parametrize(
    ("scope_args", "after"),
    [(", deps=[seed]):", ""), (") as done:", "        pl.system.task_dummy(deps=[done])\n")],
    ids=["incoming-dependency", "completion-consumer"],
)
def test_tmr_reports_unsupported_graph_scope_boundary(scope_args, after):
    program = pl.parse_program(f"""@pl.program
class Pipeline:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, c: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]):
        seed = pl.system.task_dummy(deps=[])
        with pl.graph("layer"{scope_args}
            with pl.at(level=pl.Level.CORE_GROUP):
                tile = pl.load(c, [0, 0], [16, 16])
                pl.store(pl.add(tile, 1.0), [0, 0], c)
{after}        return c
""")
    with passes.PassContext([], runtime=passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER):
        with pytest.raises(ValueError, match=r"TMR cannot lower Graph scope.*layer"):
            passes.lower_graph_for_runtime()(program)


@pytest.mark.parametrize(
    "region",
    [
        "self.layer(c)",
        'with pl.graph("direct"):\n                self.increment(c)',
        "self.helper(c)",
    ],
    ids=["graph-call", "graph-scope", "inline-helper"],
)
def test_tmr_reports_graph_inside_manual_scope(tmp_path, region):
    program = pl.parse_program(f"""@pl.program
class Pipeline:
    @pl.function(type=pl.FunctionType.InCore)
    def increment(self, c: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
        tile = pl.load(c, [0, 0], [16, 16])
        return pl.store(pl.add(tile, 1.0), [0, 0], c)

    @pl.function(type=pl.FunctionType.Graph)
    def layer(self, c: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]):
        self.increment(c)

    @pl.function(type=pl.FunctionType.Inline)
    def helper(self, c: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]):
        self.layer(c)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, c: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]):
        with pl.manual_scope():
            {region}
""")
    with passes.PassContext([], runtime=passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER):
        with pytest.raises(ValueError, match=r"TMR cannot lower.*manual scope"):
            ir.compile(program, output_dir=str(tmp_path), backend_type=BackendType.Ascend950, skip_ptoas=True)


def test_tmr_reports_inline_graph_scope_in_manual_submit_argument():
    program = pl.parse_program("""@pl.program
class Pipeline:
    @pl.function(type=pl.FunctionType.InCore)
    def increment(self, c: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
        tile = pl.load(c, [0, 0], [16, 16])
        return pl.store(pl.add(tile, 1.0), [0, 0], c)

    @pl.function(type=pl.FunctionType.Inline)
    def helper(self, c: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
        with pl.graph("layer"):
            self.increment(c)
        return c

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, c: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]):
        with pl.manual_scope():
            result, done = pl.submit(self.increment, self.helper(c))
        return result
""")
    with passes.PassContext([], runtime=passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER):
        with pytest.raises(ValueError, match=r"TMR cannot lower Graph inside an enclosing manual scope"):
            passes.lower_graph_for_runtime()(program)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
