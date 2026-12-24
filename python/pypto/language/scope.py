# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Runtime scope context managers and submit primitive for the PyPTO Language DSL."""

from enum import Enum
from types import TracebackType
from typing import Any


class ScopeMode(Enum):
    """Dependency-tracking mode of a runtime scope (``SIMPLER_SCOPE``).

    - ``AUTO``: OverlapMap auto-dependency tracking is on (``SIMPLER_SCOPE()``).
    - ``MANUAL``: auto tracking is off; the user declares every edge via
      ``pl.submit(..., deps=[...])`` (``SIMPLER_SCOPE(ScopeMode::MANUAL)``).
    """

    AUTO = 0
    MANUAL = 1


class scope:
    """Context manager marking a runtime scope (``SIMPLER_SCOPE``) region.

    A runtime scope is a resource-management + dependency-tracking boundary in
    the simpler runtime: it bounds OverlapMap auto-dependency tracking and gives
    a per-scope HeapRing level (nested scopes reclaim memory independently). The
    simpler runtime provides an implicit top-level scope, so writing scopes is
    a **tuning / control** mechanism, never a correctness requirement.

    By default the compiler inserts AUTO scopes for you (function body + each
    ``for`` / ``if`` body). To place scopes yourself, set
    ``@pl.function(auto_scope=False)`` and use this context manager (and the
    ``pl.range(..., scope=...)`` sugar). See [`ScopeMode`][pypto.language.ScopeMode] for AUTO vs
    MANUAL.

    Usage::

        with pl.scope():                          # AUTO
            out = self.kernel(a, b, out)

        with pl.scope(mode=pl.ScopeMode.MANUAL):  # MANUAL — user owns deps
            out, tid = pl.submit(self.stage1, x, out)

    Rules:
      - Must appear inside an Orchestration function (not InCore).
      - ``mode=AUTO`` is only allowed under ``@pl.function(auto_scope=False)``
        (in the default ``auto_scope=True`` the compiler owns AUTO placement).
      - ``mode=MANUAL`` is allowed in either mode (it is a dependency-semantics
        choice, not ring tuning).
      - AUTO scope may not nest inside a MANUAL scope (runtime forbids).
    """

    def __init__(self, mode: "ScopeMode" = ScopeMode.AUTO, *, name_hint: str = ""):
        """Set the mode and a structural IR label (a string literal in DSL source)."""
        self.mode = mode
        self.name_hint = name_hint

    def __enter__(self):
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        return False


class manual_scope:
    """Alias for ``pl.scope(mode=pl.ScopeMode.MANUAL)``.

    Turns OverlapMap auto dep-tracking off for a region.

    Inside this block, the simpler runtime skips OverlapMap lookup and insert
    for every kernel submit, so the user takes full responsibility for
    declaring task-to-task ordering edges. ``manual_scope`` is the
    coarsest-grained of the runtime's auto-dep-tracking opt-outs; finer
    granularities are available and compose with auto scope:

      - ``with pl.manual_scope():`` — this construct; whole-region opt-out.
      - ``pl.create_tensor(..., manual_dep=True)`` — opt out a single tensor
        for its entire lifetime (any task referencing it skips OverlapMap).
      - ``pl.no_dep(arg)`` at a kernel-call arg position — opt out a single
        tensor for a single task only.

    Manual dependency edges (``pl.submit(..., deps=[...])``) are **orthogonal**
    to all of the above: the runtime adds them on top of whatever auto-tracked
    deps remain (final fanin = auto ∪ explicit), so ``deps=`` works in auto
    scope too. Use ``manual_scope`` only when you want full ownership of the
    dep graph; otherwise stay in auto scope and use ``pl.submit(..., deps=)``
    as a precision tool that patches the edges auto cannot infer.

    Usage::

        # Full-manual region.
        with pl.manual_scope():
            scratch, tid = pl.submit(self.stage1, x, scratch)
            out, _       = pl.submit(self.stage2, scratch, out, deps=[tid])

        # Auto scope with explicit-edge patching (no manual_scope needed).
        a, a_tid = pl.submit(self.k1, x)
        b, _     = pl.submit(self.k2, x, deps=[a_tid])

    Restrictions:
      - Must appear inside an Orchestration function (not InCore).
      - Cannot be nested inside another ``manual_scope`` (runtime forbids).
    """

    def __init__(self, *, name_hint: str = ""):
        """Set a structural IR label, preserved by printing and parsing."""
        self.name_hint = name_hint

    def __enter__(self):
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        return False


def submit(*args: Any, **kwargs: Any) -> Any:
    """Submit a kernel and capture its producer TaskId.

    ``pl.submit`` is a **parser construct**, not a runtime function — the
    DSL parser intercepts ``result, tid = pl.submit(self.kernel, *args,
    deps=[...])`` syntactically and never actually calls this body. It is
    defined only so the name resolves (for imports / linters).

    Surface form (must be unpacked as a 2-tuple)::

        out, tid    = pl.submit(self.stage1, x, scratch, deps=[prev_tid])
        (a, b), tid = pl.submit(self.multi_out_kernel, x)
        out, tid    = pl.submit(self.stage1, x, scratch, deps=[prev_tid], dumps=[x])
        out, tid    = pl.submit(self.stage1, x, scratch, allow_early_resolve=True)

    The kernel-side ``ir.Submit`` natively returns
    ``Tuple[<kernel return>, TASK_ID]``; element 0 is the tensor result(s),
    element 1 is the producer TaskId (``Scalar[TASK_ID]``). The optional
    ``deps=[...]`` kwarg lists TaskId scalars / arrays this submit must
    wait on. The single-LHS form ``res = pl.submit(...)`` is also accepted
    and binds the whole flat tuple to one variable.

    ``pl.submit`` and its ``deps=`` kwarg work in **both auto and manual
    scope**: ``Arg::set_dependencies`` is orthogonal to OverlapMap
    auto-tracking (final fanin = auto ∪ explicit). In auto scope, use
    ``deps=[...]`` as a precision tool to patch edges the runtime cannot
    infer; in ``pl.manual_scope()``, use it to declare every edge.

    On A5 Host Build Graph, ``resource_deps=[...]`` protects earlier tasks
    from being starved of execution resources by this task. It neither
    waits for their completion nor extends their tensor lifetimes.

    In a distributed HOST orchestrator, the returned TaskId is backed by the
    L3 runtime's opaque ``TaskHandle``. Each explicit ``deps=[producer]`` entry
    lowers to ``TaskArgs.add_dep_wait(producer)`` and therefore adds ordering
    without extending the producer's resource lifetime, on top of the
    automatically maintained per-rank communication ordering. This HOST form
    accepts individual TaskIds and requires every callee argument, including
    Out/InOut tensors, because L3 does not allocate output tensors.

    The optional ``dumps=[...]`` kwarg is the submit-side selective tensor
    dump surface (symmetric with ``deps=``): it lists tensor arguments of
    this submit to mark for dump (simpler#844), so the runtime can collect
    those bindings in partial and hybrid modes. Each entry must be a tensor passed
    positionally to the submitted kernel. ``dumps=`` is the explicit dump
    surface on a submit; the declarative ``pl.dump_tag(t)`` statement feeds the
    same ``dump_vars`` set. Partial dump (1/partial) collects marked bindings.
    Hybrid dump (2/hybrid) also records metadata for every task argument. Full dump
    (3/full) collects all task inputs and outputs.

    The optional ``allow_early_resolve=True`` kwarg (default ``False``) opts
    this task in as a speculative early-dispatch producer (simpler#1065): the
    scheduler may pre-stage this task's consumers onto idle cores before it
    completes, releasing them with a doorbell the instant it finishes. It is a
    producer-side hint — a consumer only pre-stages once *all* of its producers
    are flagged (or already complete). It lowers to
    ``Arg::set_allow_early_resolve(true)`` in orchestration codegen and is a
    pure scheduling optimisation (no effect on results). Pays off on critical
    paths built from many short tasks; harmless otherwise.

    The optional ``predicate=(...)`` kwarg attaches a **dispatch predicate** the
    scheduler evaluates at this task's dispatch point — after its dependencies
    are satisfied, so the value is current without an orchestration-time wait.
    When the comparison is false the task is retired inline (never dispatched to
    a core) while its fanin/fanout still settle, so downstream consumers still
    unlock. Use it to skip work whose need is only known at runtime (e.g. an MoE
    expert with an empty row count)::

        out, tid = pl.spmd_submit(self.expert_ffn, tokens, out, core_num=N,
                                  deps=[gather_tid],
                                  predicate=(row_count[e] > 0))

    The comparison is matched **syntactically, never evaluated**: in this
    position ``row_count[e] > 0`` is a declarative spec handed to the scheduler,
    not a ``tensor.read`` plus a compare. Only ``tensor[indices] OP
    int-literal`` is expressible (one comparison; ``==`` ``!=`` ``>`` ``<``
    ``>=`` ``<=``), mirroring the runtime's single-comparison predicate — no
    chained comparisons, arithmetic, or boolean combination. Reduce anything
    richer to a single gate value in a prior kernel and predicate on that.

    **Contract:** the operand tensor's producer must be one of this submit's
    ``deps=`` (the parser enforces this where statically provable), so the
    dispatch-point read observes the current value.

    The optional ``calendar_hash=<int-expr>`` kwarg is valid when submitting a
    ``@pl.jit.graph`` / ``FunctionType.Graph`` callee and passes an explicit
    ``uint64_t`` bucket ID to A5 Graph Calendar online PGO via
    ``simpler::hbg::GraphSubmitOptions``. On A5 HBG, when a HOST submits a CHIP
    orchestrator, ``outer_calendar_hash=<int-expr>`` overrides the HOST's outer
    bucket for that submission only. Both ``worker=`` and ``outer_calendar_hash=``
    are reserved for dispatch. Pass same-named CHIP parameters positionally.

    The return annotation is ``Any`` (not ``NoReturn``) because the parser
    intercepts the call and binds a 2-tuple to the LHS — downstream code
    that does ``out, tid = pl.submit(...)`` would not type-check under
    ``NoReturn``.
    """
    raise RuntimeError(
        "pl.submit is a DSL parser construct and cannot be called directly; "
        "use it as `result, task_id = pl.submit(self.kernel, *args, deps=[...])` "
        "inside a @pl.function body."
    )


def spmd_submit(*args: Any, **kwargs: Any) -> Any:
    """Launch a kernel as an SPMD task and capture its producer TaskId.

    ``pl.spmd_submit`` is a **parser construct**, not a runtime function — the
    DSL parser intercepts ``result, tid = pl.spmd_submit(self.kernel, *args,
    core_num=N, sync_start=..., deps=[...])`` syntactically and never actually
    calls this body. It is defined only so the name resolves (imports / linters).

    It is the SPMD sibling of [`submit`][pypto.language.submit]: a single orchestration task that
    the runtime fans out across ``core_num`` logical blocks (each kernel reads
    its block index via ``pl.tile.get_block_idx()``). Like [`submit`][pypto.language.submit] it
    returns one producer TaskId, so the whole dispatch can be named as a
    dependency of later tasks.

    Surface form (must be unpacked as a 2-tuple)::

        out, tid = pl.spmd_submit(self.incore_kernel, x, y, core_num=8)
        out, tid = pl.spmd_submit(self.kernel, x, core_num=8, sync_start=True,
                                  deps=[prev_tid])

    ``core_num`` is a **required keyword argument** (a positive integer
    expression) — the positional slots are the kernel's own arguments.
    ``sync_start`` (default ``False``) requires all blocks to launch atomically.
    ``deps=[...]``, ``resource_deps=[...]``, ``allow_early_resolve=True``, ``timing_slot=N`` and
    ``predicate=(...)`` work exactly as on [`submit`][pypto.language.submit]
    (note: a ``sync_start`` task cannot itself be
    block-by-block pre-staged, but it can still be flagged to let its consumers
    pre-stage). The callee may be an InCore / AIC / AIV kernel or a co-scheduled
    Group.

    Like [`submit`][pypto.language.submit], it works in both auto and manual scope; its primary use
    is explicit dependency wiring inside ``pl.manual_scope()``.
    """
    raise RuntimeError(
        "pl.spmd_submit is a DSL parser construct and cannot be called directly; "
        "use it as `result, task_id = pl.spmd_submit(self.kernel, *args, core_num=N, deps=[...])` "
        "inside a @pl.function body."
    )


class reg_scope:
    """Implicitly capture inputs for a non-nested A5 register region.

    Register and local scalar values cannot escape; store results can.
    ``auto_sync=False`` disables PTOAS automatic intra-scope memory barriers;
    callers must supply necessary ordering with ``pl.reg.mem_bar``.
    """

    def __init__(self, *, auto_sync: bool = True) -> None:
        if type(auto_sync) is not bool:
            raise TypeError("reg_scope auto_sync must be a compile-time bool")

    def __enter__(self) -> None:
        raise RuntimeError("pl.reg_scope() is only valid inside a parsed PyPTO function")

    def __exit__(self, *args: object) -> None:
        pass


class simt_scope:
    """Run a scalar body on a static three-dimensional SIMT thread block.

    Captured storage remains owned by the enclosing AIV function. Scalar
    bindings created or assigned in this region are private to each thread.
    """

    def __init__(self, *, dims: tuple[int, int, int]) -> None:
        self.dims = dims

    def __enter__(self) -> None:
        raise RuntimeError("pl.simt_scope() is only valid inside a parsed PyPTO function")

    def __exit__(self, *args: object) -> None:
        pass


__all__ = ["ScopeMode", "manual_scope", "reg_scope", "simt_scope", "scope", "submit", "spmd_submit"]
