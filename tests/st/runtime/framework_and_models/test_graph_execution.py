# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""End-to-end Graph coverage for HBG replay and TMR task submission.

The unit tests around ``LegalizeGraphBoundary`` and orchestration codegen cover
the compile side, including one that compiles the emitted
``orchestration/main.cpp`` against the pinned runtime headers. None of them can
show that a *recorded* graph replays correctly, which is the half where this
feature fails quietly:

* **A frozen boundary scalar is a wrong answer.** The runtime tracks a boundary
  scalar by the address of its argument slot. A value the region derives has no
  slot, so it is classified as static data and every replay reuses the first
  call's number, with no diagnostic. ``test_per_layer_accumulate`` is shaped to
  catch it — each call reads its own band of a weight tensor whose bands hold
  distinct values, so a frozen offset re-adds band 0 and misses by a wide margin.
* **A declined recording is silent too.** ``rt_submit_graph`` falls back to
  running the body as ordinary tasks when ``rt_graph_args_cacheable`` refuses the
  boundary — correct numbers, no speedup, no log line. The runtime exposes no
  Python-visible counter for that, so the guard is on the compile side:
  ``TestGraphIsNotSilentlyDroppedAtCompile`` asserts the lowered IR really
  carries a ``FunctionType.Graph`` function.

The runtime ABI comes from the enclosing ``PassContext``, which is what
``@pl.jit`` reads when it lowers. Cases that use ``graph_runtime`` exercise
HBG-specific behavior, and ``graph_execution_runtime`` runs the same Graph
source and numerical checks under both runtimes.

**Run this file with ``--forked``.** A ``ChipWorker`` binds one
``(platform, device_id, runtime)``. Each runtime needs an isolated process, so
CI gives the file its own ``--forked`` step.
"""

import pypto.language as pl
import pytest
import torch
from pypto.ir.printer import python_print
from pypto.pypto_core import passes

from examples.orchestration import moe_graph_predicate as moe

ROWS = 128
COLS = 128
LAYERS = 4


@pytest.fixture
def graph_runtime():
    """Compile cases that exercise HBG recording and replay."""
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        yield


@pytest.fixture(
    params=[passes.RuntimeKind.HOST_BUILD_GRAPH, passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER],
    ids=["hbg", "tmr"],
)
def graph_execution_runtime(request):
    """Run the same Graph program and golden under either runtime ABI."""
    with passes.PassContext([], runtime=request.param):
        yield


def _banded_weights() -> torch.Tensor:
    """Weights whose layer *i* band holds ``i + 1``.

    Distinct per band on purpose: a frozen offset re-reads one band, so the sum
    lands far outside tolerance instead of coincidentally matching.
    """
    w = torch.empty(LAYERS * ROWS, COLS, dtype=torch.float32)
    for i in range(LAYERS):
        w[i * ROWS : (i + 1) * ROWS, :] = float(i + 1)
    return w


def _band_total() -> float:
    return float(sum(i + 1 for i in range(LAYERS)))


# --- Kernels ---


def _graph_boundary_arity(src: str) -> tuple[int, int]:
    """(tensor params, scalar params) of the one Graph function in ``src``.

    Parameter *order* differs between the two surfaces by construction, so the
    comparable quantity is how many of each kind cross the boundary.
    """
    body = src[src.index("type=pl.FunctionType.Graph") :]
    # Anchor on `def` first: the decorator `@pl.function(type=..., level=...)`
    # closes its own paren before the signature opens one, so slicing from the
    # first "(" to the first ")" yields an empty string and a vacuous (0, 0).
    signature = body[body.index("def ") :]
    signature = signature[signature.index("(") : signature.index(") ->")]
    arity = signature.count("pl.Tensor"), signature.count("pl.Scalar")
    # Guard the guard: a slice that stops matching the printer would make every
    # comparison against this helper trivially true.
    assert arity != (0, 0), f"failed to parse a Graph signature out of:\n{signature}"
    return arity


PLANE_ROWS = pl.dynamic("PLANE_ROWS")
PLANE_WIDTH = pl.dynamic("PLANE_WIDTH")


@pl.jit.incore
def read_last_row(x: pl.Tensor[[PLANE_ROWS, PLANE_WIDTH], pl.FP32], out: pl.Out[pl.Tensor[[1, 32], pl.FP32]]):
    tile = pl.load(x, [PLANE_ROWS - 1, 0], [1, 32])
    return pl.store(tile, [0, 0], out)


@pl.jit.graph
def read_last_plane(
    x: pl.Tensor[[2, PLANE_ROWS, PLANE_WIDTH], pl.FP32], out: pl.Out[pl.Tensor[[1, 32], pl.FP32]]
):
    window = x[1]
    return read_last_row(window, out)


@pl.jit
def read_two_planes(a: pl.Tensor, b: pl.Tensor, c: pl.Out[pl.Tensor], d: pl.Out[pl.Tensor]):
    pl.system.set_outer_calendar_hash(0)
    c = read_last_plane(a, c)
    d = read_last_plane(b, d)
    return c, d


@pl.jit.graph
def accumulate_band(w: pl.Tensor, acc: pl.InOut[pl.Tensor], layer_idx: pl.Scalar[pl.INDEX]):
    """``base`` is derived from the boundary scalar, so Step A hoists it out.

    Left in the region it would have no argument slot and every replay would
    re-add layer 0's band.
    """
    base = layer_idx * ROWS
    with pl.at(level=pl.Level.CORE_GROUP):
        band = pl.load(w, [base, 0], [ROWS, COLS])
        cur = pl.load(acc, [0, 0], [ROWS, COLS])
        pl.store(pl.add(cur, band), [0, 0], acc)
    return acc


@pl.jit
def per_layer_accumulate(w: pl.Tensor, acc: pl.InOut[pl.Tensor]):
    pl.system.set_outer_calendar_hash(0)
    for i in pl.range(LAYERS):
        acc = accumulate_band(w, acc, i)
    return acc


@pl.jit
def no_graph_per_layer_accumulate(w: pl.Tensor, acc: pl.InOut[pl.Tensor]):
    """Same arithmetic, no Graph — the body is inlined rather than called.

    An Orchestration entry launches tasks; it does not call another
    Orchestration. Being *callable* is what ``Graph`` adds, so the twin can only
    mirror the maths, not the structure.
    """
    pl.system.set_outer_calendar_hash(0)
    for i in pl.range(LAYERS):
        base = i * ROWS
        with pl.at(level=pl.Level.CORE_GROUP):
            band = pl.load(w, [base, 0], [ROWS, COLS])
            cur = pl.load(acc, [0, 0], [ROWS, COLS])
            pl.store(pl.add(cur, band), [0, 0], acc)
    return acc


@pl.jit.graph
def accumulate_view(w: pl.Tensor, acc: pl.InOut[pl.Tensor], layer_idx: pl.Scalar[pl.INDEX]):
    """Step B: a boundary tensor sliced by a per-layer offset.

    The slice is hoisted to the call site and arrives as its own boundary
    tensor, so each replay addresses its own window.
    """
    wl = pl.tensor.slice(w, [ROWS, COLS], [layer_idx * ROWS, 0])
    with pl.at(level=pl.Level.CORE_GROUP):
        band = pl.load(wl, [0, 0], [ROWS, COLS])
        cur = pl.load(acc, [0, 0], [ROWS, COLS])
        pl.store(pl.add(cur, band), [0, 0], acc)
    return acc


@pl.jit
def boundary_view_accumulate(w: pl.Tensor, acc: pl.InOut[pl.Tensor]):
    pl.system.set_outer_calendar_hash(0)
    for i in pl.range(LAYERS):
        acc = accumulate_view(w, acc, i)
    return acc


@pl.jit.graph
def update_via_scratch(a: pl.Tensor, acc: pl.InOut[pl.Tensor], balance: pl.InOut[pl.Tensor]):
    """Step C: a constant-shaped allocation inside the region.

    Recorded as a kernel-less node, so the region's topology is more than one
    task per call.
    """
    tmp = pl.create_tensor([ROWS, COLS], pl.FP32)
    with pl.at(level=pl.Level.CORE_GROUP) as scratch_ready:
        t = pl.load(a, [0, 0], [ROWS, COLS])
        pl.store(pl.add(t, t), [0, 0], tmp)
    with pl.at(level=pl.Level.CORE_GROUP, deps=[scratch_ready]):
        u = pl.load(tmp, [0, 0], [ROWS, COLS])
        v = pl.load(acc, [0, 0], [ROWS, COLS])
        pl.store(pl.add(u, v), [0, 0], acc)
        b = pl.load(balance, [0, 0], [ROWS, COLS])
        pl.store(pl.sub(b, u), [0, 0], balance)
    return acc, balance


@pl.jit
def region_alloc_accumulate(a: pl.Tensor, acc: pl.InOut[pl.Tensor], balance: pl.InOut[pl.Tensor]):
    pl.system.set_outer_calendar_hash(0)
    for _ in pl.range(LAYERS):
        acc, balance = update_via_scratch(a, acc, balance)
    return acc, balance


@pl.jit.graph
def add_layer(a: pl.Tensor, acc: pl.InOut[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        t = pl.load(a, [0, 0], [ROWS, COLS])
        c = pl.load(acc, [0, 0], [ROWS, COLS])
        pl.store(pl.add(c, t), [0, 0], acc)
    return acc


@pl.jit.graph
def double_layer(acc: pl.InOut[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        c = pl.load(acc, [0, 0], [ROWS, COLS])
        pl.store(pl.add(c, c), [0, 0], acc)
    return acc


@pl.jit
def two_distinct_graphs(a: pl.Tensor, acc: pl.InOut[pl.Tensor]):
    """Two Graph functions interleaved.

    The runtime keys a recording on the emitted function's address, so these
    must stay two recordings — sharing one would apply ``add_layer``'s topology
    to ``double_layer`` and change the result.
    """
    pl.system.set_outer_calendar_hash(0)
    for _ in pl.range(LAYERS):
        acc = add_layer(a, acc)
        acc = double_layer(acc)
    return acc


@pl.jit
def scope_form_accumulate(w: pl.Tensor, acc: pl.InOut[pl.Tensor]):
    """``per_layer_accumulate`` written with the scope form instead.

    Same arithmetic and the same Graph, expressed as `with pl.graph(...)` in
    place rather than as a separate `@pl.jit.graph` function. OutlineGraphScopes
    lifts the region back out, so this must reach the runtime as the same
    program — which is what ``test_scope_form_matches_the_decorator_form``
    checks, and what makes this case a real A/B rather than a second copy.
    """
    pl.system.set_outer_calendar_hash(0)
    for i in pl.range(LAYERS):
        with pl.graph("accumulate_band_scope"):
            base = i * ROWS
            with pl.at(level=pl.Level.CORE_GROUP):
                band = pl.load(w, [base, 0], [ROWS, COLS])
                cur = pl.load(acc, [0, 0], [ROWS, COLS])
                pl.store(pl.add(cur, band), [0, 0], acc)
    return acc


@pl.jit.graph
def scale_once(a: pl.Tensor, out: pl.InOut[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        t = pl.load(a, [0, 0], [ROWS, COLS])
        pl.store(pl.add(t, t), [0, 0], out)
    return out


@pl.jit
def single_launch(a: pl.Tensor, out: pl.InOut[pl.Tensor]):
    pl.system.set_outer_calendar_hash(0)
    out = scale_once(a, out)
    return out


@pytest.mark.platforms("a5sim", reason="Exercise Simpler bind errors without launching device work")
def test_outer_calendar_declarations_follow_runtime_control_flow(test_config, graph_runtime):
    """One compiled entry can omit, set or repeat the declaration on different binds."""
    from pypto.runtime import ChipWorker  # noqa: PLC0415

    @pl.jit
    def conditional(a: pl.Tensor, out: pl.InOut[pl.Tensor], count: pl.Scalar[pl.INDEX]):
        for _ in pl.range(count):
            pl.system.set_outer_calendar_hash(0)
        return scale_once(a, out, calendar_hash=17)

    x = torch.ones((ROWS, COLS))
    out = torch.zeros_like(x)
    compiled = conditional.compile(x, out, 1, config=test_config)
    if test_config.codegen_only:
        return
    with ChipWorker(config=test_config, runtime="host_build_graph") as worker:
        for count in (0, 2):
            with pytest.raises(RuntimeError, match="prepare_native_run failed"):
                worker.run(compiled, x, out, count)
            torch.testing.assert_close(out, torch.zeros_like(out))
        worker.run(compiled, x, out, 1)
        torch.testing.assert_close(out, 2 * x)
        out.zero_()
        uncached = worker.register(compiled, disable_pgo=True)
        uncached(x, out, 0)
        torch.testing.assert_close(out, 2 * x)


@pytest.mark.platforms("a5sim", reason="Simpler rejects outer declarations during Graph recording")
def test_outer_calendar_inside_graph_is_rejected_at_bind(test_config, graph_runtime):
    @pl.jit
    def nested(x: pl.InOut[pl.Tensor]):
        pl.system.set_outer_calendar_hash(0)
        with pl.graph("invalid", calendar_hash=42):
            pl.system.set_outer_calendar_hash(1)
            with pl.at(level=pl.Level.CORE_GROUP):
                t = pl.load(x, [0, 0], [ROWS, COLS])
                pl.store(pl.add(t, 1.0), [0, 0], x)
        return x

    x = torch.zeros((ROWS, COLS))
    compiled = nested.compile(x, config=test_config)
    if test_config.codegen_only:
        return
    with pytest.raises(RuntimeError, match="prepare_native_run failed"):
        compiled(x, config=test_config)
    torch.testing.assert_close(x, torch.zeros_like(x))


# --- Device execution ---


class TestGraphExecution:
    """Numerical results across ordinary task submission and Graph replay."""

    def test_single_launch(self, test_config, graph_runtime):
        single_launch._cache.clear()
        a = torch.full((ROWS, COLS), 3.0, dtype=torch.float32)
        out = torch.zeros((ROWS, COLS), dtype=torch.float32)

        compiled = single_launch.compile(a, out, config=test_config)
        compiled(a, out, config=test_config)

        expected = a * 2
        assert torch.allclose(out, expected, rtol=1e-5, atol=1e-5), (
            f"max diff = {(out - expected).abs().max().item()}"
        )

    def test_graph_plane_reads_last_row(self, test_config, graph_runtime):
        """Read the last row of the second plane at each call’s dimensions."""
        a, b = [torch.arange(2 * r * w, dtype=torch.float32).reshape(2, r, w) for r, w in ((8, 64), (16, 96))]
        c, d = [torch.full((1, 32), -1.0) for _ in range(2)]
        compiled = read_two_planes.compile(a, b, c, d, config=test_config)
        if test_config.codegen_only:
            return
        compiled(a, b, c, d, config=test_config)
        torch.testing.assert_close(c, a[1, -1:, :32], rtol=0, atol=0)
        torch.testing.assert_close(d, b[1, -1:, :32], rtol=0, atol=0)

    def test_per_layer_accumulate(self, test_config, graph_execution_runtime):
        """The one that catches a frozen boundary scalar.

        Every band must be added exactly once. A frozen offset adds band 0 four
        times — 4.0 instead of 10.0 — nowhere near tolerance.
        """
        per_layer_accumulate._cache.clear()
        w = _banded_weights()
        acc = torch.zeros((ROWS, COLS), dtype=torch.float32)

        compiled = per_layer_accumulate.compile(w, acc, config=test_config)
        compiled(w, acc, config=test_config)

        expected = torch.full((ROWS, COLS), _band_total())
        assert torch.allclose(acc, expected, rtol=1e-5, atol=1e-5), (
            f"max diff = {(acc - expected).abs().max().item()}; a frozen per-layer "
            f"offset would give {float(LAYERS)} everywhere"
        )

    def test_no_graph_per_layer_accumulate(self, test_config):
        """Same golden without a Graph, so a failure here is arithmetic.

        Deliberately outside ``graph_runtime``: this one runs on the default
        runtime, which is what makes the pair an A/B on the feature.
        """
        no_graph_per_layer_accumulate._cache.clear()
        w = _banded_weights()
        acc = torch.zeros((ROWS, COLS), dtype=torch.float32)

        compiled = no_graph_per_layer_accumulate.compile(w, acc, config=test_config)
        compiled(w, acc, config=test_config)

        expected = torch.full((ROWS, COLS), _band_total())
        assert torch.allclose(acc, expected, rtol=1e-5, atol=1e-5), (
            f"max diff = {(acc - expected).abs().max().item()}"
        )

    def test_scope_form_accumulate(self, test_config, graph_execution_runtime):
        """The scope form must hit the same golden as the decorator form.

        Shares ``test_per_layer_accumulate``'s shape on purpose: a frozen
        per-layer offset gives 4.0 instead of 10.0, so this catches a Step A
        regression reached through the scope path specifically.
        """
        scope_form_accumulate._cache.clear()
        w = _banded_weights()
        acc = torch.zeros((ROWS, COLS), dtype=torch.float32)

        compiled = scope_form_accumulate.compile(w, acc, config=test_config)
        compiled(w, acc, config=test_config)

        expected = torch.full((ROWS, COLS), _band_total())
        assert torch.allclose(acc, expected, rtol=1e-5, atol=1e-5), (
            f"max diff = {(acc - expected).abs().max().item()}; a frozen per-layer "
            f"offset would give {float(LAYERS)} everywhere"
        )

    def test_boundary_view(self, test_config, graph_execution_runtime):
        boundary_view_accumulate._cache.clear()
        w = _banded_weights()
        acc = torch.zeros((ROWS, COLS), dtype=torch.float32)

        compiled = boundary_view_accumulate.compile(w, acc, config=test_config)
        compiled(w, acc, config=test_config)

        expected = torch.full((ROWS, COLS), _band_total())
        assert torch.allclose(acc, expected, rtol=1e-5, atol=1e-5), (
            f"max diff = {(acc - expected).abs().max().item()}"
        )

    def test_region_alloc(self, test_config, graph_execution_runtime):
        region_alloc_accumulate._cache.clear()
        a = torch.full((ROWS, COLS), 1.5, dtype=torch.float32)
        acc = torch.zeros((ROWS, COLS), dtype=torch.float32)
        balance = torch.full_like(acc, 100.0)

        compiled = region_alloc_accumulate.compile(a, acc, balance, config=test_config)
        compiled(a, acc, balance, config=test_config)

        # Each Graph call produces a scratch tensor and then uses it to update
        # two caller-owned buffers. Distinct values expose a swapped alias.
        delta = a * 2 * LAYERS
        torch.testing.assert_close(acc, delta)
        torch.testing.assert_close(balance, 100.0 - delta)

    def test_two_distinct_graphs(self, test_config, graph_runtime):
        two_distinct_graphs._cache.clear()
        a = torch.full((ROWS, COLS), 1.0, dtype=torch.float32)
        acc = torch.zeros((ROWS, COLS), dtype=torch.float32)

        compiled = two_distinct_graphs.compile(a, acc, config=test_config)
        compiled(a, acc, config=test_config)

        expected = torch.zeros((ROWS, COLS), dtype=torch.float32)
        for _ in range(LAYERS):
            expected = (expected + a) * 2
        assert torch.allclose(acc, expected, rtol=1e-5, atol=1e-5), (
            f"max diff = {(acc - expected).abs().max().item()}"
        )

    def test_replay_serves_a_second_call(self, test_config, graph_runtime):
        """The second invocation replays rather than rebuilds.

        Its *correctness* is the point: replay patches boundary addresses and
        scalars, so fresh inputs must give a fresh answer rather than the
        recorded one.
        """
        per_layer_accumulate._cache.clear()
        w = _banded_weights()

        first = torch.zeros((ROWS, COLS), dtype=torch.float32)
        compiled = per_layer_accumulate.compile(w, first, config=test_config)
        compiled(w, first, config=test_config)

        second = torch.full((ROWS, COLS), 100.0, dtype=torch.float32)
        compiled = per_layer_accumulate.compile(w, second, config=test_config)
        compiled(w, second, config=test_config)

        assert torch.allclose(first, torch.full((ROWS, COLS), _band_total()), rtol=1e-5, atol=1e-5)
        assert torch.allclose(
            second, torch.full((ROWS, COLS), 100.0 + _band_total()), rtol=1e-5, atol=1e-5
        ), "the second call reused the first call's result instead of replaying against its own boundary"


# --- Compile side ---


class TestGraphIsNotSilentlyDroppedAtCompile:
    """A declined recording is numerically correct, so goldens cannot see it.

    ``rt_submit_graph`` runs the body as ordinary tasks when the boundary is not
    cacheable, and the runtime exposes no Python-visible counter for it. What is
    checkable is that the compiler produced a Graph at all: a region that
    silently lowered to ordinary tasks carries no ``FunctionType.Graph``.
    """

    @staticmethod
    def _lower(fn, *args, config):
        with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
            return python_print(fn.lower(*args, config=config))

    def test_graph_survives_lowering(self, test_config):
        src = self._lower(
            per_layer_accumulate,
            torch.zeros(LAYERS * ROWS, COLS),
            torch.zeros(ROWS, COLS),
            config=test_config,
        )
        assert "type=pl.FunctionType.Graph" in src, src
        assert "def accumulate_band" in src, src

    def test_the_derived_offset_moves_to_the_caller(self, test_config):
        """Step A hoisted ``base``, so the entry scales it, not the region.

        Inside the region it would have no argument slot and replay would reuse
        the first call's value — which is what ``test_per_layer_accumulate``
        would then fail on.
        """
        src = self._lower(
            per_layer_accumulate,
            torch.zeros(LAYERS * ROWS, COLS),
            torch.zeros(ROWS, COLS),
            config=test_config,
        )
        entry = src[src.index("def per_layer_accumulate") :]
        assert f"* {ROWS}" in entry, entry

    def test_scope_form_lowers_to_a_graph_function(self, test_config):
        """`with pl.graph(...)` must reach codegen as a Graph, not inlined tasks.

        A region that silently lowered to ordinary tasks is numerically correct,
        so the device test above cannot tell — only the lowered IR can.
        """
        src = self._lower(
            scope_form_accumulate,
            torch.zeros(LAYERS * ROWS, COLS),
            torch.zeros(ROWS, COLS),
            config=test_config,
        )
        assert "type=pl.FunctionType.Graph" in src, src
        assert "def accumulate_band_scope" in src, src

    def test_scope_form_matches_the_decorator_form(self, test_config):
        """Both surfaces lower to the same *shape*, which is the pass's contract.

        Within a direction group, capture order can differ from the explicit
        signature in the decorator form. What must agree
        is what the runtime sees — one Graph function, the same boundary arity,
        and the derived per-layer offset computed at the caller (Step A) rather
        than inside the region, where replay would freeze it.
        """
        args = (torch.zeros(LAYERS * ROWS, COLS), torch.zeros(ROWS, COLS))
        scope_src = self._lower(scope_form_accumulate, *args, config=test_config)
        decorator_src = self._lower(per_layer_accumulate, *args, config=test_config)

        for src in (scope_src, decorator_src):
            assert src.count("type=pl.FunctionType.Graph") == 1, src
            # The hoisted multiply lands in the entry, outside the Graph body.
            entry = src[src.rindex("type=pl.FunctionType.Orchestration") :]
            assert f"* {ROWS}" in entry, entry

        assert _graph_boundary_arity(scope_src) == _graph_boundary_arity(decorator_src), (
            "the scope form and @pl.jit.graph no longer present the same boundary\n"
            f"=== scope ===\n{scope_src}\n=== decorator ===\n{decorator_src}"
        )

    def test_two_graphs_stay_two_functions(self, test_config):
        src = self._lower(
            two_distinct_graphs,
            torch.zeros(ROWS, COLS),
            torch.zeros(ROWS, COLS),
            config=test_config,
        )
        assert src.count("type=pl.FunctionType.Graph") == 2, src

    def test_default_runtime_lowers_graph_to_ordinary_tasks(self, test_config):
        """TMR lowers the Graph helper into the caller and retains its kernel."""
        src = python_print(
            per_layer_accumulate.lower(
                torch.zeros(LAYERS * ROWS, COLS),
                torch.zeros(ROWS, COLS),
                config=test_config,
            )
        )
        assert "type=pl.FunctionType.Graph" not in src, src
        assert "type=pl.FunctionType.AIV" in src, src


# --- MoE routing: a Graph plus per-expert dispatch predicates ---
#
# The program under test is the example itself, imported rather than restated —
# a copy here would let the two drift, and the example is the artifact users
# actually run.


class TestMoeGraphPredicate:
    """Run-time routing inside a recorded graph.

    A recorded topology cannot branch, and under HBG the orchestration cannot
    read a count a task has yet to produce — the graph is built before the device
    runs anything. So every expert is enumerated at build time and each one's
    dispatch is gated by a predicate the scheduler evaluates on device.

    Asserted per expert *band*: an unrouted expert's band keeps its initial
    value, so a failure names the expert that ran when it should not have, or the
    reverse.
    """

    @staticmethod
    def _inputs():
        torch.manual_seed(0)
        return (
            torch.randn(moe.D, moe.D, dtype=torch.float32) * 0.1,
            torch.randn(moe.EXPERTS * moe.D, moe.D, dtype=torch.float32) * 0.1,
            torch.randn(moe.EXPERTS * moe.D, moe.D, dtype=torch.float32) * 0.1,
            torch.randn(moe.EXPERTS * moe.D, moe.D, dtype=torch.float32) * 0.1,
        )

    def _check(self, counts, test_config):
        x, w_gate, w_up, w_down = self._inputs()
        out = torch.zeros((moe.EXPERTS * moe.D, moe.D), dtype=torch.float32)

        compiled = moe.moe_decode.compile(x, w_gate, w_up, w_down, counts, out, config=test_config)
        compiled(x, w_gate, w_up, w_down, counts, out, config=test_config)

        want = moe.expected_bands(x, w_gate, w_up, w_down, counts)
        for e in range(moe.EXPERTS):
            band = slice(e * moe.D, (e + 1) * moe.D)
            routed = int(counts[e, 0]) > 0
            assert torch.allclose(out[band], want[band], rtol=3e-2, atol=3e-2), (
                f"expert {e} (count={int(counts[e, 0])}) "
                f"{'should have run' if routed else 'should have been retired inline'}; "
                f"max diff = {(out[band] - want[band]).abs().max().item()}"
            )

    def test_only_the_routed_experts_contribute(self, test_config, graph_runtime):
        """Experts 1 and 3 receive nothing, so their bands must stay zero."""
        moe.moe_decode._cache.clear()
        self._check(torch.tensor([[1], [0], [1], [0]], dtype=torch.int32), test_config)

    def test_replay_re_reads_the_predicate(self, test_config, graph_runtime):
        """Invert the routing on a *reused* compiled program.

        The second call hits the JIT cache, so it replays the graph recorded by
        the first. A replay that froze the predicate operand — its address or its
        value — would still route experts 0 and 2 and fail here. This is the case
        that distinguishes "the predicate is patched on replay" from "the first
        call's routing happened to be right".
        """
        moe.moe_decode._cache.clear()
        self._check(torch.tensor([[1], [0], [1], [0]], dtype=torch.int32), test_config)
        assert len(moe.moe_decode._cache) == 1

        self._check(torch.tensor([[0], [1], [0], [1]], dtype=torch.int32), test_config)
        assert len(moe.moe_decode._cache) == 1, "second call recompiled instead of replaying"


@pl.jit
def explicit_graph_dependency_chain(
    c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]], enabled: pl.constexpr = True
):
    pl.system.set_outer_calendar_hash(0)
    with pl.manual_scope():
        with pl.at(level=pl.Level.CORE_GROUP) as seed:
            seed_tile = pl.load(c, [0, 0], [128, 128])
            pl.store(pl.add(seed_tile, 1.0), [0, 0], c)
        for seed_iteration in pl.range(1):
            # Both paths establish the binding under a conditional region.
            if enabled:
                ready = seed
            else:
                ready = seed
        for i in pl.range(4):
            if enabled:
                with pl.graph("layer", deps=[ready]) as ready:
                    with pl.at(level=pl.Level.CORE_GROUP) as first:
                        first_tile = pl.load(c, [0, 0], [128, 128])
                        pl.store(pl.add(first_tile, 1.0), [0, 0], c)
                    with pl.at(level=pl.Level.CORE_GROUP, deps=[first]):
                        second_tile = pl.load(c, [0, 0], [128, 128])
                        pl.store(pl.add(second_tile, 1.0), [0, 0], c)
        with pl.at(level=pl.Level.CORE_GROUP, deps=[ready]):
            final_tile = pl.load(c, [0, 0], [128, 128])
            pl.store(pl.add(final_tile, 1.0), [0, 0], c)
    return c


@pytest.mark.parametrize("enabled", [False, True])
def test_explicit_graph_dependency_chain(test_config, graph_runtime, enabled):
    """JIT scope edges order seed -> four reused Graphs -> final consumer.

    Each Graph adds two; the seed and final consumer add one each. Manual
    scope disables automatic hazards, so the expected ten requires the edges.
    With the guard disabled, only the seed and final consumer run (two).
    """
    c = torch.zeros((128, 128), dtype=torch.float32)
    compiled = explicit_graph_dependency_chain.compile(c, enabled, config=test_config)
    compiled(c, config=test_config)
    torch.testing.assert_close(c, torch.full_like(c, 10.0 if enabled else 2.0))


@pl.jit
def zero_trip_graph_capture_chain(c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]):
    pl.system.set_outer_calendar_hash(0)
    with pl.manual_scope():
        with pl.at(level=pl.Level.CORE_GROUP) as seed:
            pl.store(pl.add(pl.load(c, [0, 0], [128, 128]), 1.0), [0, 0], c)
        with pl.at(level=pl.Level.CORE_GROUP, deps=[seed]) as latest:
            pl.store(pl.add(pl.load(c, [0, 0], [128, 128]), 1.0), [0, 0], c)
        for setup in pl.range(1):
            # Deliberately create an active alias before the empty loop.
            ready = seed
            ready = latest
        for unused in pl.range(0):
            # Intentional: an empty loop must preserve the preceding TaskId binding.
            with pl.graph("not_executed") as ready:  # noqa: F811
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.add(pl.load(c, [0, 0], [128, 128]), 1000.0), [0, 0], c)
        with pl.at(level=pl.Level.CORE_GROUP, deps=[ready]):
            pl.store(pl.add(pl.load(c, [0, 0], [128, 128]), 1.0), [0, 0], c)
    return c


def test_zero_trip_graph_capture_keeps_latest_dependency(test_config, graph_runtime):
    """An unexecuted capture preserves the second producer's completion."""
    c = torch.zeros((128, 128), dtype=torch.float32)
    compiled = zero_trip_graph_capture_chain.compile(c, config=test_config)
    compiled(c, config=test_config)
    torch.testing.assert_close(c, torch.full_like(c, 3.0))


@pl.jit
def branch_local_capture_chain(c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]], enabled: pl.constexpr):
    pl.system.set_outer_calendar_hash(0)
    with pl.manual_scope():
        with pl.at(level=pl.Level.CORE_GROUP) as seed:
            pl.store(pl.add(pl.load(c, [0, 0], [128, 128]), 1.0), [0, 0], c)
        if enabled:
            with pl.at(level=pl.Level.CORE_GROUP, deps=[seed]) as ready:
                pl.store(pl.add(pl.load(c, [0, 0], [128, 128]), 10.0), [0, 0], c)
            with pl.at(level=pl.Level.CORE_GROUP, deps=[ready]) as latest:
                pl.store(pl.add(pl.load(c, [0, 0], [128, 128]), 100.0), [0, 0], c)
            ready = latest
        else:
            ready = seed
        with pl.at(level=pl.Level.CORE_GROUP, deps=[ready]):
            pl.store(pl.add(pl.load(c, [0, 0], [128, 128]), 1000.0), [0, 0], c)
    return c


@pytest.mark.parametrize("enabled", [False, True])
def test_branch_local_capture_keeps_last_dependency(test_config, graph_runtime, enabled):
    """The merged TaskId orders the final consumer after the last enabled task."""
    c = torch.zeros((128, 128), dtype=torch.float32)
    compiled = branch_local_capture_chain.compile(c, enabled, config=test_config)
    compiled(c, config=test_config)
    # Manual scope makes the final explicit edge responsible for ordering.
    torch.testing.assert_close(c, torch.full_like(c, 1111.0 if enabled else 1001.0))


@pl.jit
def recording_shadow_capture_chain(c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]):
    pl.system.set_outer_calendar_hash(0)
    with pl.manual_scope():
        with pl.graph("first") as ready:
            # These two inner IDs belong to the Definition; the outer ready
            # must remain the completion of the whole first invocation.
            with pl.at(level=pl.Level.CORE_GROUP) as ready:
                pl.store(pl.add(pl.load(c, [0, 0], [128, 128]), 1.0), [0, 0], c)
            with pl.at(level=pl.Level.CORE_GROUP, deps=[ready]) as latest:
                pl.store(pl.add(pl.load(c, [0, 0], [128, 128]), 1.0), [0, 0], c)
            ready = latest
        for invocation in pl.range(4):
            with pl.graph("second", deps=[ready]) as ready:
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.add(pl.load(c, [0, 0], [128, 128]), 2.0), [0, 0], c)
        with pl.at(level=pl.Level.CORE_GROUP, deps=[ready]):
            pl.store(pl.add(pl.load(c, [0, 0], [128, 128]), 10.0), [0, 0], c)
    return c


def test_recorded_local_shadow_keeps_outer_completion(test_config, graph_runtime):
    """Local shadowing cannot replace the caller's whole-invocation completion."""
    c = torch.zeros((128, 128), dtype=torch.float32)
    compiled = recording_shadow_capture_chain.compile(c, config=test_config)
    compiled(c, config=test_config)
    # Two first-Graph tasks, four second invocations, then the consumer: 2+8+10.
    torch.testing.assert_close(c, torch.full_like(c, 20.0))


@pl.jit
def recording_direct_alias_chain(c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]):
    pl.system.set_outer_calendar_hash(0)
    with pl.manual_scope():
        with pl.at(level=pl.Level.CORE_GROUP) as ready:
            pl.store(pl.add(pl.load(c, [0, 0], [128, 128]), 1.0), [0, 0], c)
        with pl.graph("direct_alias", deps=[ready]) as ready:
            with pl.at(level=pl.Level.CORE_GROUP) as inner:
                pl.store(pl.add(pl.load(c, [0, 0], [128, 128]), 10.0), [0, 0], c)
            ready = inner
            with pl.at(level=pl.Level.CORE_GROUP, deps=[ready]):
                pl.store(pl.add(pl.load(c, [0, 0], [128, 128]), 100.0), [0, 0], c)
        with pl.at(level=pl.Level.CORE_GROUP, deps=[ready]):
            pl.store(pl.add(pl.load(c, [0, 0], [128, 128]), 1000.0), [0, 0], c)
    return c


def test_recorded_direct_alias_keeps_outer_completion(test_config, graph_runtime):
    """The local alias orders an inner task; the outer name orders the whole Graph."""
    c = torch.zeros((128, 128), dtype=torch.float32)
    compiled = recording_direct_alias_chain.compile(c, config=test_config)
    compiled(c, config=test_config)
    torch.testing.assert_close(c, torch.full_like(c, 1111.0))


@pl.jit.graph
def _auto_config_step(
    c: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
    slots: pl.Scalar[pl.INDEX],
    use_double: pl.Scalar[pl.BOOL],
    blocks: pl.Scalar[pl.INDEX],
    bias: pl.Scalar[pl.FP32],
) -> pl.Tensor[[16, 16], pl.FP32]:
    ws = pl.create_tensor([slots, 16], pl.FP32)
    workers = pl.max(pl.min(blocks, pl.cast(pl.system.available_cluster_count(), pl.INDEX)), 1)
    with pl.spmd(workers):
        if pl.tile.get_block_idx() == 0:
            t = pl.load(c, [0, 0], [16, 16])
            t = pl.add(t, bias)
            pl.store(t, [0, 0], ws)
    if use_double:
        with pl.at(level=pl.Level.CORE_GROUP):
            t2 = pl.load(ws, [0, 0], [16, 16])
            pl.store(pl.add(t2, t2), [0, 0], c)
    else:
        with pl.at(level=pl.Level.CORE_GROUP):
            t2 = pl.load(ws, [0, 0], [16, 16])
            pl.store(t2, [0, 0], c)
    return c


@pl.jit
def auto_config_replay_program(
    c: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
    slots: pl.Scalar[pl.INDEX],
    use_double: pl.Scalar[pl.BOOL],
    blocks: pl.Scalar[pl.INDEX],
    bias: pl.Scalar[pl.FP32],
) -> pl.Tensor[[16, 16], pl.FP32]:
    pl.system.set_outer_calendar_hash(0)
    c = _auto_config_step(c, slots, use_double, blocks, bias)
    c = _auto_config_step(c, slots, use_double, blocks, bias)
    return c


def test_graph_auto_config_runtime_alloc_branch_and_core_num(test_config, graph_runtime):
    """Runtime-shaped workspace, IfStmt branch, and core_num auto-key GraphConfig on replay."""
    auto_config_replay_program._cache.clear()
    c = torch.zeros((16, 16), dtype=torch.float32)
    compiled = auto_config_replay_program.compile(c, 16, False, 1, 1.0, config=test_config)

    # Call 1: slots=16, use_double=False, blocks=1, bias=1.0 -> (0+1)+1 = 2.0
    compiled(c, 16, False, 1, 1.0, config=test_config)
    torch.testing.assert_close(c, torch.full_like(c, 2.0))

    # Call 2: same structural Config, different forwarded scalar bias=2.5 -> (0+2.5)+2.5 = 5.0
    c.zero_()
    compiled(c, 16, False, 1, 2.5, config=test_config)
    torch.testing.assert_close(c, torch.full_like(c, 5.0))

    # Call 3: different runtime workspace slots=32 and launch width blocks=2, bias=3.0 -> 6.0
    c.zero_()
    compiled(c, 32, False, 2, 3.0, config=test_config)
    torch.testing.assert_close(c, torch.full_like(c, 6.0))

    # Call 4: flip IfStmt branch use_double=True, slots=32, blocks=2, bias=1.5 -> ((0+1.5)*2 + 1.5)*2 = 9.0
    c.zero_()
    compiled(c, 32, True, 2, 1.5, config=test_config)
    torch.testing.assert_close(c, torch.full_like(c, 9.0))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
