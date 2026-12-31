# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Behavioral equivalence through the trace driver: the
instrumented kernel returns the same value and the same side effects as
native execution."""

import gc
import importlib.util
import inspect
import sys
import types
import weakref
from collections.abc import Callable

import pytest
from pypto.language.tracing import collector
from pypto.language.tracing.collector.driver import instrument_source
from pypto.language.tracing.collector.interpreter import InterpreterError
from pypto.language.tracing.collector.rewriter import emit_kernel


def test_straight_line_equivalence():
    """params, locals, a host call as an expression statement, and a return — the hello-world
    slice."""
    acc = []

    def kernel(a, b):
        x = a + b
        acc.append(x)
        return x

    assert collector.instrument(kernel)(2, 3) == kernel(2, 3)


def test_augmented_assign_equivalence():
    def kernel(acc):
        acc += 1
        acc *= 2
        acc -= 1
        return acc

    assert collector.instrument(kernel)(5) == kernel(5)


def test_tuple_unpacking_equivalence():
    def kernel(pair):
        a, b = pair
        (c, d), e = ((a, b), a)
        f, *rest = [1, 2, 3, 4]
        return (a, b, c, d, e, f, rest)

    assert collector.instrument(kernel)((7, 8)) == kernel((7, 8))


def test_walrus_equivalence():
    def kernel(a):
        n = (m := a + 1)
        if (k := m * 2) > 0:  # noqa: F841 - walrus side effect is the point
            pass
        return n, k

    assert collector.instrument(kernel)(5) == kernel(5)


def test_exception_handler_type_walrus_preserves_nested_scope():
    def kernel():
        x = 7

        def helper():
            try:
                raise ValueError
            except (x := ValueError):
                return x.__name__
            return "unreachable"

        return helper(), x

    assert collector.instrument(kernel)() == kernel() == ("ValueError", 7)


def test_nested_definition_default_introduces_kernel_local():
    def kernel(value):
        def helper(default=(bound := value + 1)):
            return default

        return bound, helper()

    assert collector.instrument(kernel)(5) == kernel(5) == (6, 6)


@pytest.mark.parametrize(
    "statement",
    [
        "data[(x := 0)] = 1",
        "data[(x := 0)] += 1",
        "data[(x := 0)]: int = 1",
        "data[(x := 0)]: int",
        "for data[(x := 0)] in [1]: pass",
        "with nullcontext(1) as data[(x := 0)]: pass",
        "del data[(x := 0)]",
    ],
)
@pytest.mark.parametrize("nested", [False, True])
def test_target_walrus_preserves_binding_scope(tmp_path, statement, nested):
    # A target's base/index is an expression site. Its walrus belongs to the
    # executing function, even when a nested helper shadows a kernel local.
    prefix = "from contextlib import nullcontext\n\ndef kernel():\n    data = [0]\n"
    if nested:
        source = (
            f"{prefix}    x = 7\n    def helper():\n"
            f"        {statement}\n        return x\n    return helper(), x\n"
        )
        expected = (0, 7)
    else:
        source = f"{prefix}    {statement}\n    return x\n"
        expected = 0
    kernel = _source_kernel(tmp_path, source)
    assert kernel() == expected
    assert collector.instrument(kernel)() == expected


def test_nested_definition_default_shadows_outer_kernel_local():
    def kernel():
        bound = 7

        def outer():
            # The default runs in outer's native scope, so this walrus must
            # not change the same-named binding owned by the kernel.
            def inner(default=(bound := 2)):
                return default

            return bound, inner()

        return outer(), bound

    assert collector.instrument(kernel)() == kernel() == ((2, 2), 7)


def test_host_nested_helper_not_does_not_capture_interpreter():
    def kernel():
        def helper(value):
            return not value

        return helper

    native = kernel()
    traced = collector.instrument(kernel)()
    assert native(False) is True
    assert traced(False) is True


def test_freevar_closure_equivalence():
    scale = 3

    def kernel(x):
        return x * scale

    assert collector.instrument(kernel)(5) == kernel(5)


def test_freevar_closure_live_cell():
    """closure cells stay live — mutations by the enclosing scope after
    instrumentation are visible (freevars pass through natively)."""
    state = {"n": 1}

    def kernel(x):
        return x + state["n"]

    k = collector.instrument(kernel)
    assert k(1) == 2
    state["n"] = 10
    assert k(1) == 11


def test_bare_host_call_side_effect_equivalence():
    def kernel(acc, out):
        out.append(acc)
        acc = acc + 1
        out.append(acc)
        return acc

    side_native, side_instr = [], []
    native = kernel(1, side_native)
    instr = collector.instrument(kernel)(1, side_instr)
    assert native == instr
    assert side_native == side_instr


@pytest.mark.parametrize("hook", ["property", "getattr"])
def test_expression_statement_does_not_probe_host_result(hook):
    effects = []
    probes = []

    class PropertyResult:
        @property
        def annotation_state(self):
            probes.append("annotation_state")
            raise ValueError("discarded result must not be inspected")

    class DynamicResult:
        def __getattr__(self, name):
            probes.append(name)
            raise ValueError("discarded result must not be inspected")

    value = PropertyResult() if hook == "property" else DynamicResult()

    def producer():
        effects.append("producer")
        return value

    def kernel():
        producer()
        return 1

    assert kernel() == 1
    effects.clear()
    assert collector.instrument(kernel)() == 1
    assert effects == ["producer"]
    assert probes == []


def test_compound_expression_statements_reach_frame():
    class Marker:
        pass

    class RecordingFrame(collector.NullFrame):
        def __init__(self):
            self.events = []

        def expression_statement(self, interpreter, value, span=None):
            self.events.append(value)

    class RecordingSema(collector.NullSema):
        def __init__(self):
            self.frames = []

        def begin_frame(self):
            frame = RecordingFrame()
            self.frames.append(frame)
            return frame

    def effect():
        return Marker()

    def conditional(flag, producer):
        producer() if flag else None  # pyright: ignore[reportUnusedExpression]
        return 1

    def logical(flag, producer):
        flag and producer()  # pyright: ignore[reportUnusedExpression]
        return 1

    for kernel in (conditional, logical):
        sema = RecordingSema()
        assert collector.instrument(kernel, sema)(True, effect) == 1
        assert len(sema.frames[-1].events) == 1
        assert isinstance(sema.frames[-1].events[0], Marker)


def test_attribute_access_equivalence():
    class Box:
        def __init__(self, v):
            self.v = v

    def kernel(box, n):
        box.v = n
        return box.v

    b1, b2 = Box(0), Box(0)
    assert collector.instrument(kernel)(b1, 3) == kernel(b2, 3) == 3
    assert b1.v == b2.v == 3


def test_nested_def_lambda_comprehension_equivalence():
    def kernel(x, data):
        def helper(v):
            return v * 2

        f = lambda y: y + 1  # noqa: E731 - the test kernel is the subject
        xs = [f(i) for i in data]
        ys = {v: v * v for v in data}
        return helper(x) + f(x) + sum(xs) + ys[2]

    assert collector.instrument(kernel)(5, [1, 2, 3]) == kernel(5, [1, 2, 3])


def test_nested_native_boolops_keep_scope_and_short_circuit():
    def kernel():
        def helper():
            x = 1
            True and (x := 7)  # pyright: ignore[reportUnusedExpression]
            return x

        def make_lambda():
            return lambda a, b: a and b

        return helper(), make_lambda()

    native_value, native_helper = kernel()
    traced_value, traced_helper = collector.instrument(kernel)()
    assert (traced_value, traced_helper(0, 3)) == (native_value, native_helper(0, 3)) == (7, 0)


def test_nested_def_reads_routed_local():
    """a nested def reading an instrumented (non-param) local resolves through
    rt.vars (the general read row is type-blind)."""

    def kernel(data):
        factor = 2

        def helper(v):
            return v * factor

        return helper(data)

    assert collector.instrument(kernel)(21) == kernel(21)


def test_docstring_preserved():
    def kernel(a):
        """kernel docs"""
        return a

    k = collector.instrument(kernel)
    assert k.__doc__ == kernel.__doc__ == "kernel docs"


def test_signature_preserved():
    """`inspect.signature` follows `__wrapped__` to the kernel: the wrapper
    claims signature preservation, and its own `__call__(*args, **kwargs)`
    must not mask the kernel's parameter list."""

    def kernel(a, b=2, *args, c=3, **kw):
        return a + b + c + len(args) + len(kw)

    k = collector.instrument(kernel)
    assert inspect.signature(k) == inspect.signature(kernel)
    assert k.__wrapped__ is k.fn


def test_param_named_rt_equivalence():
    def kernel(rt):
        x = rt + 1
        return x

    assert collector.instrument(kernel)(1) == kernel(1)


def test_signature_shapes_equivalence():
    """decorator call shapes: positional, keyword, defaults, kwonly,
    *args/**kwargs."""

    def kernel(a, b=2, *args, c=3, **kw):
        return a + b + c + len(args) + len(kw)

    k = collector.instrument(kernel)
    assert k(1) == kernel(1)
    assert k(1, 5) == kernel(1, 5)
    assert k(1, 2, 9, 10, c=7, z=1) == kernel(1, 2, 9, 10, c=7, z=1)


def test_keyword_self_parameter_equivalence():
    """The wrapper receiver must not shadow a kernel keyword named ``self``."""

    def kernel(*, self):
        return self + 1

    k = collector.instrument(kernel)
    assert k(self=7) == kernel(self=7) == 8


def test_repeated_calls_get_fresh_interpreter():
    """each call runs a fresh Interpreter — no cross-call state leaks."""

    def kernel(a):
        x = 0
        x = x + a
        return x

    k = collector.instrument(kernel)
    assert k(1) == 1
    assert k(2) == 2
    assert k(1) == 1


def test_unbound_local_read_raises():
    """the host's UnboundLocalError discipline."""

    def kernel(a):
        return a + late  # noqa: F821 - intentionally unbound at read  # type: ignore[reportUndefinedVariable]
        late = 1  # noqa: F841 - assigned after use: instrumented, unbound at read

    with pytest.raises(UnboundLocalError):
        kernel(1)
    with pytest.raises(UnboundLocalError):
        collector.instrument(kernel)(1)


def test_exception_propagates():
    class Boom(Exception):
        pass

    def kernel(a):
        x = a
        raise Boom(f"boom {x}")

    with pytest.raises(Boom):
        collector.instrument(kernel)(1)


def test_failed_trace_aborts_sema_without_replacing_the_exception():
    """The failure path's abort is exception-safe: a Sema whose abort itself
    raises must not replace the original kernel exception — the module
    contract says the original propagates unchanged."""

    class Boom(Exception):
        pass

    class FailingAbortSema(collector.NullSema):
        def __init__(self):
            self.aborted = 0

        def abort(self):
            self.aborted += 1
            raise RuntimeError("abort itself failed")

    def kernel(a):
        raise Boom(f"boom {a}")

    sema = FailingAbortSema()
    with pytest.raises(Boom, match="boom 1"):
        collector.instrument(kernel, sema)(1)
    assert sema.aborted == 1  # the abort ran (and its failure was swallowed)


def test_abort_raising_base_exception_preserves_the_original():
    """A ``KeyboardInterrupt``-grade escape from ``abort`` must not replace
    the original either: the driver's failure paths catch ``BaseException``,
    so the cleanup must swallow it to keep the original propagating unchanged."""

    class Boom(BaseException):
        pass

    class InterruptingAbortSema(collector.NullSema):
        def __init__(self):
            self.aborted = 0

        def abort(self):
            self.aborted += 1
            raise KeyboardInterrupt

    def kernel(a):
        raise Boom(f"boom {a}")

    sema = InterruptingAbortSema()
    with pytest.raises(Boom, match="boom 1"):
        collector.instrument(kernel, sema)(1)
    assert sema.aborted == 1


def test_finalization_failure_aborts_sema():
    """A failure in the success-path finalization (interpreter close /
    Frame.finish) is an abortable trace too: the Sema's cleanup runs even
    though the kernel body itself succeeded."""

    class FinishFailingFrame(collector.NullFrame):
        def finish(self):
            raise RuntimeError("finish failed")

    class AbortCountingSema(collector.NullSema):
        def __init__(self):
            self.aborted = 0

        def begin_frame(self):
            return FinishFailingFrame()

        def abort(self):
            self.aborted += 1

    def kernel(a):
        return a

    sema = AbortCountingSema()
    with pytest.raises(RuntimeError, match="finish failed"):
        collector.instrument(kernel, sema)(1)
    assert sema.aborted == 1


def test_decorator_form():
    @collector.instrument
    def kernel(a, b):
        return a * b

    assert kernel(3, 4) == 12


def test_wraps_wrapper_uses_code_name_for_source_lookup(tmp_path):
    kernel = _source_kernel(
        tmp_path,
        "from functools import wraps\n"
        "def kernel(x):\n"
        "    return x + 1\n"
        "def decorate(fn):\n"
        "    @wraps(fn)\n"
        "    def wrapper(*args, **kwargs):\n"
        "        return fn(*args, **kwargs)\n"
        "    return wrapper\n"
        "kernel = decorate(kernel)\n",
    )
    assert kernel.__name__ == "kernel"
    assert kernel.__code__.co_name == "wrapper"
    assert collector.instrument(kernel)(4) == kernel(4) == 5


def test_instrumented_kernel_sees_globals_bound_after_decoration(tmp_path):
    kernel = _source_kernel(
        tmp_path,
        "from pypto.language.tracing import collector\n"
        "@collector.instrument\n"
        "def kernel():\n"
        "    return Helper.value\n"
        "class Helper:\n"
        "    value = 7\n",
    )

    assert kernel() == 7


def test_decorated_method_binding_and_signature():
    class Example:
        def __init__(self, offset):
            self.offset = offset

        @collector.instrument
        def kernel(self, x, *, scale=2):
            return (self.offset + x) * scale

    first, second = Example(1), Example(10)
    bound = first.kernel
    assert bound.__self__ is first
    assert bound.__func__ is Example.kernel
    assert first.kernel(3) == 8
    assert second.kernel(3, scale=3) == 39
    # Class access stays unbound, and an earlier bound method keeps its receiver.
    assert Example.kernel(second, 2) == 24
    assert bound(4) == 10
    assert list(inspect.signature(Example.kernel).parameters) == ["self", "x", "scale"]
    assert list(inspect.signature(bound).parameters) == ["x", "scale"]


def test_inherited_instrumented_method_acquires_sema_per_call():
    created = []

    class CountingSema(collector.NullSema):
        def __init__(self):
            created.append(self)

    def instrument_method(fn):
        return collector.instrument(fn, CountingSema)

    class Base:
        offset = 0

        @instrument_method
        def kernel(self, value):
            return self.offset + value

    class Child(Base):
        offset = 7

    instance = Child()
    bound = instance.kernel
    assert created == []  # Attribute lookup must not acquire tracing state.
    assert bound(2) == 9
    assert bound(3) == 10
    assert len(created) == 2
    assert created[0] is not created[1]
    assert Child.kernel is Base.kernel


def test_instrumented_staticmethod_does_not_bind_instance():
    class Example:
        @staticmethod
        @collector.instrument
        def kernel(value):
            return value + 1

    assert Example.kernel(2) == 3
    assert Example().kernel(3) == 4


def test_one_line_body():
    def kernel(a):
        x = a + 1
        return x

    assert collector.instrument(kernel)(1) == kernel(1)


# ------------------------------------------------------------------------


def test_if_else_equivalence():
    def kernel(c, x):
        if c:
            x = x + 1
        else:
            x = x * 2
        return x

    assert collector.instrument(kernel)(True, 1) == kernel(True, 1)
    assert collector.instrument(kernel)(False, 1) == kernel(False, 1)


def test_if_elision_via_side_effects():
    """the non-taken branch must not fire — elision verified via host side
    effects."""

    def kernel(c, out):
        if c:
            out.append("then")
        else:
            out.append("else")
        return out

    then_out = []
    collector.instrument(kernel)(True, then_out)
    assert then_out == ["then"]
    else_out = []
    collector.instrument(kernel)(False, else_out)
    assert else_out == ["else"]


def test_one_branch_if():
    """one-branch ``if``: else-passthrough (the else-guard is not
    emitted)."""

    def kernel(c, x):
        if c:
            x = x + 1
        return x

    assert collector.instrument(kernel)(True, 1) == kernel(True, 1)
    assert collector.instrument(kernel)(False, 1) == kernel(False, 1)


def test_elif_chain_equivalence():
    def kernel(n):
        if n < 0:
            tag = "neg"
        elif n == 0:
            tag = "zero"
        elif n < 10:
            tag = "small"
        else:
            tag = "big"
        return tag

    for n in (-5, 0, 5, 50):
        assert collector.instrument(kernel)(n) == kernel(n)


def test_predicate_call_evaluated_once():
    calls = []

    def kernel(c, x):
        if probe(c):
            x = x + 1
        else:
            x = x * 2
        return x

    def probe(c):
        calls.append(c)
        return c

    assert collector.instrument(kernel)(True, 1) == 2
    assert calls == [True]  # exactly once


def test_nested_ifs_equivalence():
    def kernel(a, b):
        if a:
            if b:
                r = "a&b"
            else:
                r = "a!b"
        else:  # noqa: PLR5501 - nested ifs are the subject under test
            if b:
                r = "!a&b"
            else:
                r = "!a!b"
        return r

    for a in (True, False):
        for b in (True, False):
            assert collector.instrument(kernel)(a, b) == kernel(a, b)


def test_exception_inside_branch_propagates():
    """exceptions inside a branch unwind cleanly — the exception propagates
    like native; the per-call interpreter is discarded (no leaked frames)."""

    class Boom(Exception):
        pass

    def kernel(c, x):
        if c:
            x = x + 1
            raise Boom("in-then")
        else:
            x = x * 2
        return x

    with pytest.raises(Boom):
        kernel(True, 1)
    with pytest.raises(Boom):
        collector.instrument(kernel)(True, 1)
    assert collector.instrument(kernel)(False, 1) == kernel(False, 1)


def test_if_in_return_position():
    def kernel(a, b):
        if a > b:
            return a
        return b

    assert collector.instrument(kernel)(3, 5) == kernel(3, 5)
    assert collector.instrument(kernel)(9, 5) == kernel(9, 5)


# ------------------------------------------------------------------------


def test_for_unrolls_n_times():
    """``for`` over a host iterable unrolls N× — count verified via a
    side-effect counter."""
    counts_instr, counts_native = [], []

    def kernel(it, counts):
        for x in it:
            counts.append(x)
        return counts

    assert collector.instrument(kernel)([1, 2, 3], counts_instr) == kernel([1, 2, 3], counts_native)
    assert counts_instr == counts_native == [1, 2, 3]


def test_for_iterable_evaluated_once():
    evals = []

    def kernel(n):
        total = 0
        for x in probe(n):
            total = total + x
        return total

    def probe(n):
        evals.append(n)
        return range(n)

    assert collector.instrument(kernel)(4) == 6
    assert evals == [4]  # exactly once


def test_for_loop_var_after_loop():
    def kernel(it):
        for x in it:
            y = x * 2
        return x, y

    assert collector.instrument(kernel)([1, 2, 3]) == kernel([1, 2, 3])
    # empty iterable: the loop var is never bound — both raise UnboundLocalError
    with pytest.raises(UnboundLocalError):
        kernel([])
    with pytest.raises(UnboundLocalError):
        collector.instrument(kernel)([])


def test_while_terminates_predicate_per_iteration():
    """``while`` terminates; its predicate is evaluated exactly as host
    (once per iteration, no double-eval)."""
    evals = []

    def kernel(n):
        acc = 0
        while probe(n) > 0:
            n = n - 1
            acc = acc + 1
        return acc

    def probe(n):
        evals.append(n)
        return n

    assert collector.instrument(kernel)(3) == 3
    assert evals == [3, 2, 1, 0]  # one probe per head evaluation, incl. the final False


def test_while_long_loop_stays_balanced():
    """A long ``while`` matches native and keeps the active-construct stack O(1):
    the source rewriter hoists the thunk to a per-site temp
    bound once before the loop, so the interpreter's object-identity dedup
    pushes the sentinel on the first sight of the thunk only."""

    def kernel(n):
        acc = 0
        i = 0
        while i < n:
            acc = acc + i
            i = i + 1
        return acc

    n = 10_000
    assert collector.instrument(kernel)(n) == kernel(n)


def test_while_call_predicate():
    def kernel(n, out):
        while n > 0:
            out.append(n)
            n = n - 1
        return out

    assert collector.instrument(kernel)(3, []) == kernel(3, [])


def test_nested_loops_equivalence():
    def kernel(n, m):
        total = 0
        for i in range(n):
            if i % 2 == 0:
                total = total + i
            for j in range(m):
                total = total + 1
        return total

    assert collector.instrument(kernel)(4, 3) == kernel(4, 3)

    def kernel2(n):
        acc = 0
        i = 0
        while i < n:
            for j in range(3):
                acc = acc + j
            i = i + 1
        return acc

    assert collector.instrument(kernel2)(4) == kernel2(4)


def test_early_return_inside_loop():
    """early ``return`` inside a loop exits via the host keyword."""

    def kernel(it):
        for x in it:
            if x > 2:
                return x * 10
        return -1

    for it in ([1, 2, 3], [1], []):
        assert collector.instrument(kernel)(it) == kernel(it)


def test_break_continue_innermost_targeting():
    """break/continue target the innermost loop — host-driven by
    construction."""

    def kernel(n):
        acc = 0
        for i in range(n):
            for j in range(3):
                if j == 1:
                    continue
                if i == 1:
                    break
                acc = acc + 1
        return acc

    assert collector.instrument(kernel)(4) == kernel(4)


def test_for_else_equivalence():
    def kernel(it):
        for x in it:
            if x == 5:
                break
        else:
            return "no-5"
        return "found"

    assert collector.instrument(kernel)([1, 2]) == kernel([1, 2])
    assert collector.instrument(kernel)([1, 5]) == kernel([1, 5])
    assert collector.instrument(kernel)([]) == kernel([])


def test_while_else_equivalence():
    def kernel(n):
        while n > 0:
            n = n - 1
            if n == 2:
                break
        else:
            return "exhausted"
        return "broke"

    assert collector.instrument(kernel)(5) == kernel(5)
    assert collector.instrument(kernel)(1) == kernel(1)


# ------------------------------------------------------------------------


def test_and_short_circuit_rhs_not_run():
    """``0 and f()`` — the RHS must not run (side-effect probe)."""
    fired = []

    def kernel(a, probe):
        return a and probe()

    def probe():
        fired.append(1)
        return "rhs"

    assert collector.instrument(kernel)(0, probe) == 0
    assert fired == []
    assert collector.instrument(kernel)(1, probe) == "rhs"
    assert fired == [1]
    # native twin on a fresh probe: same behavior
    fired2 = []

    def probe2():
        fired2.append(1)
        return "rhs"

    assert kernel(0, probe2) == 0 and fired2 == []
    assert kernel(1, probe2) == "rhs" and fired2 == [1]


def test_or_short_circuit_rhs_not_run():
    fired = []

    def kernel(a, probe):
        return a or probe()

    def probe():
        fired.append(1)
        return "rhs"

    assert collector.instrument(kernel)(1, probe) == 1
    assert fired == []
    assert collector.instrument(kernel)(0, probe) == "rhs"
    assert fired == [1]
    fired2 = []

    def probe2():
        fired2.append(1)
        return "rhs"

    assert kernel(1, probe2) == 1 and fired2 == []
    assert kernel(0, probe2) == "rhs" and fired2 == [1]


def test_and_or_return_the_operand():
    """host semantics: ``a and b`` returns ``a`` when falsy else ``b``."""

    def kernel(a, b):
        return (a and b, a or b)

    for a, b in [(0, 5), (3, 0), (0, 0), ("", "x"), ("y", "")]:
        assert collector.instrument(kernel)(a, b) == kernel(a, b)


def test_not_of_call():
    def kernel(a):
        return not check(a)

    def check(a):
        return a > 0

    assert collector.instrument(kernel)(1) == kernel(1)
    assert collector.instrument(kernel)(0) == kernel(0)


def test_chained_and_or_equivalence():
    def kernel(a, b, c):
        return (a and b and c, a or b or c, a or (b and not c))

    cases = [(0, 0, 0), (1, 0, 0), (1, 2, 0), (0, 2, 3)]
    for case in cases:
        assert collector.instrument(kernel)(*case) == kernel(*case)


def test_break_continue_equivalence():
    def kernel(n):
        acc = 0
        for i in range(n):
            if i == 2:
                continue
            if i == 4:
                break
            acc = acc + i
        return acc

    for n in (0, 3, 5, 8):
        assert collector.instrument(kernel)(n) == kernel(n)


def test_break_continue_inside_host_if_in_loop():
    """break/continue inside a host if-in-loop."""

    def kernel(n):
        total = 0
        for i in range(n):
            if i % 2 == 0:
                continue
            if i > 5:
                break
            total = total + i
        return total

    for n in (1, 6, 10):
        assert collector.instrument(kernel)(n) == kernel(n)


def test_while_break_continue():
    def kernel(n):
        acc = 0
        i = 0
        while i < n:
            i = i + 1
            if i == 2:
                continue
            if i == 5:
                break
            acc = acc + i
        return acc, i

    for n in (1, 3, 6):
        assert collector.instrument(kernel)(n) == kernel(n)


# ------------------------------------------------------------------------


def _make_cm(log, name):
    class Cm:
        def __enter__(self):
            log.append(f"enter:{name}")
            return name + "-value"

        def __exit__(self, exc_type, exc, tb):
            log.append(f"exit:{name}:{exc_type is not None}")
            return False

    return Cm()


def test_with_enter_exit_order_equivalence():
    """cm ``__enter__``/``__exit__`` order identical to native."""
    log_instr, log_native = [], []

    def kernel(a, b):
        with a as x:
            y = x
            with b as q:
                z = q
        return y, z

    assert collector.instrument(kernel)(_make_cm(log_instr, "a"), _make_cm(log_instr, "b")) == kernel(
        _make_cm(log_native, "a"), _make_cm(log_native, "b")
    )
    assert log_instr == log_native == ["enter:a", "enter:b", "exit:b:False", "exit:a:False"]


def test_with_cleanup_fires_on_exception():
    """cleanup fires on normal exit **and** on exception — host cm
    exception safety preserved."""
    log_instr, log_native = [], []

    class Boom(Exception):
        pass

    def kernel(cm):
        with cm:
            raise Boom("in-body")

    with pytest.raises(Boom):
        kernel(_make_cm(log_native, "cm"))
    with pytest.raises(Boom):
        collector.instrument(kernel)(_make_cm(log_instr, "cm"))
    assert log_instr == log_native == ["enter:cm", "exit:cm:True"]


def test_with_as_target_routing():
    def kernel(cm, n):
        with cm as value:
            acc = len(value) + n
        return acc

    assert collector.instrument(kernel)(_make_cm([], "c"), 1) == kernel(_make_cm([], "c"), 1)


@pytest.mark.parametrize("missing", ["both", "enter", "exit"])
def test_with_requires_type_special_methods(missing):
    events = []

    class Cm:
        def __init__(self):
            self.__enter__ = lambda: events.append("instance enter")
            self.__exit__ = lambda *exc: events.append("instance exit")

    if missing == "exit":
        setattr(Cm, "__enter__", lambda self: events.append("type enter"))
    if missing == "enter":
        setattr(Cm, "__exit__", lambda self, *exc: events.append("type exit"))

    def kernel(cm):
        with cm:
            events.append("body")

    with pytest.raises((AttributeError, TypeError)) as native:
        kernel(Cm())
    assert events == []

    with pytest.raises(type(native.value)) as traced:
        collector.instrument(kernel)(Cm())
    assert type(traced.value) is type(native.value)
    assert traced.value.args == native.value.args
    assert events == []


@pytest.mark.parametrize("mutation", ["instance", "type"])
def test_with_captures_exit_before_enter(mutation):
    def kernel(cm):
        with cm:
            raise ValueError("body error")

    for invoke in (kernel, collector.instrument(kernel)):
        events = []

        class Cm:
            def __enter__(self):
                events.append("enter")
                if mutation == "instance":
                    setattr(self, "__exit__", lambda *exc: True)
                else:
                    setattr(type(self), "__exit__", lambda *exc: True)

            def __exit__(self, *exc):
                events.append(("original exit", exc[0]))
                return False

        with pytest.raises(ValueError, match="body error"):
            invoke(Cm())
        assert events == ["enter", ("original exit", ValueError)]


def test_with_binds_special_descriptors_to_instance():
    def kernel(cm):
        with cm as value:
            return value

    for invoke in (kernel, collector.instrument(kernel)):
        events = []

        class SpecialMethod:
            def __init__(self, name):
                self.name = name

            def __get__(self, instance, owner):
                assert instance is not None
                events.append(("lookup", self.name, type(instance) is owner))

                def call(*args):
                    events.append(("call", self.name, args))
                    return 42 if self.name == "enter" else False

                return call

        class Base:
            __enter__ = SpecialMethod("enter")
            __exit__ = SpecialMethod("exit")

        class Cm(Base):
            def __getattribute__(self, name):
                if name in ("__enter__", "__exit__"):
                    raise AssertionError(f"ordinary instance lookup: {name}")
                return object.__getattribute__(self, name)

        assert invoke(Cm()) == 42
        assert events == [
            ("lookup", "enter", True),
            ("lookup", "exit", True),
            ("call", "enter", ()),
            ("call", "exit", (None, None, None)),
        ]


@pytest.mark.parametrize("method_kind", [staticmethod, classmethod])
def test_with_static_and_class_special_methods(method_kind):
    def kernel(cm):
        with cm as value:
            return value

    for invoke in (kernel, collector.instrument(kernel)):
        events = []

        def enter(*args):
            events.append(("enter", args))
            return 42

        def exit_(*args):
            events.append(("exit", args))
            return False

        class Cm:
            pass

        setattr(Cm, "__enter__", method_kind(enter))
        setattr(Cm, "__exit__", method_kind(exit_))

        assert invoke(Cm()) == 42
        receiver = () if method_kind is staticmethod else (Cm,)
        assert events == [("enter", receiver), ("exit", (*receiver, None, None, None))]


class _WithStopIteration(StopIteration):
    pass


@pytest.mark.parametrize("phase", ["enter", "body", "exit"])
@pytest.mark.parametrize("error_type", [ValueError, StopIteration, _WithStopIteration, KeyboardInterrupt])
def test_with_preserves_exception_identity_and_outer_cleanup(phase, error_type):
    """Even StopIteration must cross the suspended native-with bridge unchanged."""

    def kernel(outer, inner, body_error):
        with outer, inner:
            if body_error is not None:
                raise body_error

    for invoke in (kernel, collector.instrument(kernel)):
        events = []
        error = error_type("original")
        body_error = ValueError("replaced body") if phase == "exit" else error if phase == "body" else None

        class Outer:
            def __enter__(self):
                events.append("outer enter")

            def __exit__(self, kind, exc, tb):
                assert exc is error
                assert kind is error_type
                assert tb is not None
                events.append("outer exit")
                return False

        class Inner:
            def __enter__(self):
                events.append("inner enter")
                if phase == "enter":
                    raise error

            def __exit__(self, kind, exc, tb):
                events.append("inner exit")
                assert exc is body_error
                if phase == "exit":
                    raise error
                return False

        with pytest.raises(error_type) as caught:
            invoke(Outer(), Inner(), body_error)
        assert caught.value is error
        if phase == "exit":
            assert error.__context__ is body_error
        expected = ["outer enter", "inner enter"]
        if phase != "enter":
            expected.append("inner exit")
        assert events == [*expected, "outer exit"]


@pytest.mark.parametrize("suppressed", [False, True])
def test_with_tests_exit_result_once_only_on_exception(suppressed):
    def kernel(cm, fail):
        with cm:
            if fail:
                raise ValueError("body")
        return 42

    for invoke in (kernel, collector.instrument(kernel)):
        events = []

        class Answer:
            def __bool__(self):
                events.append("bool")
                return suppressed

        class Cm:
            def __enter__(self):
                return None

            def __exit__(self, *exc):
                events.append("exit")
                return Answer()

        assert invoke(Cm(), False) == 42
        assert events == ["exit"]
        events.clear()
        if suppressed:
            assert invoke(Cm(), True) == 42
        else:
            with pytest.raises(ValueError, match="body"):
                invoke(Cm(), True)
        assert events == ["exit", "bool"]


@pytest.mark.parametrize("error_type", [ValueError, StopIteration, _WithStopIteration, KeyboardInterrupt])
def test_with_exit_truth_test_exception_replaces_body(error_type):
    def kernel(cm, error):
        with cm:
            raise error

    for invoke in (kernel, collector.instrument(kernel)):
        events = []
        body_error = ValueError("body")
        exit_error = error_type("exit truth test")

        class Answer:
            def __bool__(self):
                events.append("bool")
                raise exit_error

        class Cm:
            def __enter__(self):
                return None

            def __exit__(self, kind, exc, tb):
                assert exc is body_error
                events.append("exit")
                return Answer()

        with pytest.raises(error_type) as caught:
            invoke(Cm(), body_error)
        assert caught.value is exit_error
        assert exit_error.__context__ is body_error
        assert events == ["exit", "bool"]


def test_early_return_inside_nested_blocks():
    """early ``return`` inside nested blocks (if-in-loop-in-with) works via
    the guard."""

    def kernel(cm, it):
        with cm as base:
            for x in it:
                if x > 2:
                    return len(base) + x
        return -1

    for it in ([1, 2, 3], [1], []):
        assert collector.instrument(kernel)(_make_cm([], "c"), it) == kernel(_make_cm([], "c"), it)


def test_variadic_return():
    def kernel(a, b):
        return a, b, a + b

    assert collector.instrument(kernel)(2, 3) == kernel(2, 3)


def test_bare_return_value():
    def kernel(c):
        if c:
            return
        return 42

    assert collector.instrument(kernel)(True) is None
    assert collector.instrument(kernel)(False) == 42


def test_enter_frame_prologue_emitted():
    """the trace driver splices ``rt.enter_frame(a=a, ...)`` after the docstring."""
    out, _ = emit_kernel('def k(a, b=2):\n    """doc"""\n    return a + b\n', "k")
    assert "rt.enter_frame(a=a, b=b)" in out
    assert out.index('"""doc"""') < out.index("rt.enter_frame")


def test_kernel_annotations_surface():
    """the instrumented kernel exposes the kernel's annotations:
    ``types.FunctionType`` drops ``co_annotations``, so they are
    copied explicitly onto the synthesized function."""

    def kernel(x: int, *, y: str = "a") -> float:
        return float(x)

    k = collector.instrument(kernel)
    assert k.__annotations__ == kernel.__annotations__
    assert k.__annotations__["x"] is int
    assert k.__annotations__["return"] is float


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 requires Python 3.12")
@pytest.mark.parametrize("parameters", ["T", "T: int", "T, *Ts, **P"])
def test_kernel_generic_metadata_preserves_parameter_identity(tmp_path, parameters):
    kernel = _source_kernel(
        tmp_path,
        f"def kernel[{parameters}](value: T) -> T:\n    return value\n",
    )
    # Reusing prepared code must still bind this function's original runtime
    # type parameters, including the objects referenced by its annotations.
    for _ in range(2):
        traced = collector.instrument(kernel)
        assert traced.__type_params__ is kernel.__type_params__
        assert traced.__annotations__["value"] is traced.__type_params__[0]
        assert traced.__annotations__["return"] is traced.__type_params__[0]
        assert inspect.signature(traced) == inspect.signature(kernel)
        assert traced(7) == kernel(7) == 7


def test_nongeneric_kernel_keeps_native_type_parameter_metadata():
    def kernel(value):
        return value

    traced = collector.instrument(kernel)
    # Python before 3.12 has no __type_params__ attribute; newer versions use
    # an empty tuple for nongeneric functions. Preserve either native surface.
    assert hasattr(traced, "__type_params__") == hasattr(kernel, "__type_params__")
    assert getattr(traced, "__type_params__", None) == getattr(kernel, "__type_params__", None)
    assert traced(7) == 7


def test_annotation_closure_names_do_not_break_freevar_alignment():
    """a kernel whose annotation references an enclosing name (e.g.
    ``s: pl.Tile[[64], DT] = ...`` with ``DT`` a closure var) instruments
    correctly. The rewriter drops annotation expressions, so the
    instrumented body loses the annotation-only name; the surviving freevars align
    to the original closure cells **by name**, and the dropped name (never
    read by the body) needs no cell. Positional alignment is NOT guaranteed:
    the original's ordering can put annotation names first (compiled before
    the body reads), so the synth is not necessarily a positional prefix."""
    DT = int  # referenced only by annotations, never by the body
    scale = 3  # a real freevar read by the body

    def kernel(x: DT, n: int) -> int:  # pyright: ignore[reportInvalidTypeForm]  # intentional: a *variable* annotation, dropped by the rewriter
        s: DT = x  # pyright: ignore[reportInvalidTypeForm]  # body annotated-assignment — annotation dropped by the rewriter
        return s * n + scale

    k = collector.instrument(kernel)
    # the annotation-only name is dropped from the synthesized freevar set;
    # the original (with its annotation compiled in) may order it first
    assert k.fn.__code__.co_freevars == ("scale",)
    assert "DT" in kernel.__code__.co_freevars and "DT" not in k.fn.__code__.co_freevars
    # the surfaced annotations still come from the original kernel
    assert k.__annotations__ == kernel.__annotations__
    assert k.__annotations__["x"] is int
    # behavior is unaffected — the surviving freevar reads the right cell
    assert k(2, 4) == kernel(2, 4) == 11


def test_annotated_class_equivalence():
    """class-body annotations referencing an instrumented local evaluate eagerly,
    matching native: the synthesized module must not
    inherit CO_FUTURE_ANNOTATIONS from the collector's own future import,
    and the annotation text must route through ``rt.vars``."""

    def kernel(v):
        T = int

        class C:
            x: T = v  # type: ignore[reportInvalidTypeForm] - runtime annotation, not a type
            y: T  # type: ignore[reportInvalidTypeForm]

        return C.x, C.__annotations__

    assert collector.instrument(kernel)(5) == kernel(5)


def test_annotated_nested_def_equivalence():
    """nested-def param/return annotations referencing an instrumented local
    evaluate at def time in the enclosing scope."""

    def kernel(v):
        T = int

        def h(x: T) -> T:  # type: ignore[reportInvalidTypeForm] - runtime annotation, not a type
            return x + 1

        return h(v), h.__annotations__

    assert collector.instrument(kernel)(5) == kernel(5)


def test_future_annotations_module_keeps_strings(tmp_path):
    """a kernel from a ``from __future__ import annotations`` module keeps
    stringified annotations — the trace driver mirrors the kernel's own future
    flags instead of unconditionally evaluating them."""

    mod_file = tmp_path / "futmod.py"
    mod_file.write_text(
        "from __future__ import annotations\n"
        "\n"
        "def k(v):\n"
        "    T = int\n"
        "    class C:\n"
        "        x: T = v\n"
        "    return C.__annotations__\n"
    )
    sys.path.insert(0, str(tmp_path))
    try:
        import importlib  # noqa: PLC0415 - function-local: dynamic module name

        mod = importlib.import_module("futmod")
        assert collector.instrument(mod.k)(5) == mod.k(5) == {"x": "T"}
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("futmod", None)


def test_iife_lambda_equivalence():
    """a directly-invoked lambda keeps its call parens through the rewrite
    — ``(lambda y: y + 1)(x)`` must not become
    ``lambda y: y + 1(x)``."""

    def kernel(x):
        return (lambda y: y + 1)(x), (lambda y=x: y * 2)()  # noqa: PLC3002 - the IIFE is the subject

    assert collector.instrument(kernel)(5) == kernel(5)


def test_closure_escape_raises_clear_error():
    """a kernel returning a nested helper over instrumented locals cannot outlive
    the invocation: reading through the closed interpreter
    fails with a clear error, not an IndexError."""

    def kernel():
        x = 1

        def helper():
            return x

        return helper

    f = collector.instrument(kernel)()
    with pytest.raises(RuntimeError, match="no active frame"):
        f()


def test_repeated_calls_with_break_and_early_return():
    """sentinel leaks from a host ``break``/early ``return`` inside loops are
    benign by construction: the exit_construct-after-loop is
    skipped, but a fresh interpreter per call means no cross-call pollution and
    correct results every time."""

    def kernel(n):
        acc = 0
        for i in range(n):
            if i == 3:
                break
            while i > 0:
                acc = acc + i
                i = i - 1
            if i == 2:
                return -100
        return acc

    for _ in range(5):
        for n in (0, 2, 5, 10):
            assert collector.instrument(kernel)(n) == kernel(n)


# ------------------ defaults / decorators / match review fixes ------------------


def test_lambda_default_equivalence():
    """a lambda default referencing an instrumented-assigned local
    routes through rt.vars — pre-fix this raised
    NameError in the synthesized function."""

    def kernel(x):
        n = x * 2
        f = lambda y=n: y  # noqa: E731 - the test kernel is the subject
        return f()

    assert collector.instrument(kernel)(5) == kernel(5)


def test_nested_def_default_equivalence():
    def kernel(x):
        n = x * 2

        def helper(v=n):
            return v

        return helper()

    assert collector.instrument(kernel)(5) == kernel(5)


def test_nested_def_decorator_equivalence():
    """a decorator referencing an instrumented-assigned local routes
    through rt.vars."""

    def kernel(x):
        def make_deco() -> Callable[[Callable[[], object]], Callable[[], object]]:
            return lambda fn: fn

        deco = make_deco()

        @deco
        def helper():
            return x

        return helper()

    assert collector.instrument(kernel)(7) == kernel(7)


def test_class_decorator_and_base_equivalence():
    def kernel(x):
        def make_base(v):
            class B:
                pass

            return B

        base = make_base(x)

        def deco(cls):
            return cls

        @deco
        class C(base):
            def m(self):
                return x

        return C().m()

    assert collector.instrument(kernel)(9) == kernel(9)


def test_match_equivalence():
    """``match``: subject, pattern value-expressions, guards, and case
    bodies behave like native; pattern binders sync into the instrumented
    locals."""

    class Point:
        def __init__(self, x, y):
            self.x, self.y = x, y

        __match_args__ = ("x", "y")

    def kernel(obj, scale):
        base = scale * 2
        match obj:
            case Point(px, py) if px > 0:
                return px + py + base
            case Point(x=px, y=py):  # class kwd patterns bind too
                return px * py + base
            case [a, *rest]:
                return a + len(rest) + base
            case (u, v) | (v, u):
                return u + v + base
            case {"key": val, **more}:  # mapping rest binds
                return val + len(more) + base
            case [s] as whole:  # as-pattern: the sub-pattern and the alias both bind
                return s + len(whole) + base
            case _:
                return -1

    for args in [
        (Point(1, 2), 3),
        (Point(-1, 2), 3),
        ([4, 5, 6], 3),
        ((1, 2), 3),
        ({"key": 5, "j": 1}, 3),
        ([9], 3),
        ("z", 3),
    ]:
        assert collector.instrument(kernel)(*args) == kernel(*args)


def test_match_binder_leaks_past_statement():
    """pattern binders are kernel-scope names (PEP 634): they leak past the
    match statement, so reads after it route through the sync."""

    def kernel(tag):
        base = 10
        match tag:
            case [a] if a > 0:
                r = a + base
            case _:
                r = -1
        return r, a

    assert collector.instrument(kernel)([3]) == kernel([3])
    assert collector.instrument(kernel)([0]) == kernel([0])


def test_match_inside_nested_def():
    def kernel(tag, scale):
        def helper(t):
            base = scale * 2
            match t:
                case 1:
                    return base
                case [a]:
                    return a + base
                case _:
                    return -1

        return helper(tag)

    assert collector.instrument(kernel)(1, 4) == kernel(1, 4)
    assert collector.instrument(kernel)([7], 4) == kernel([7], 4)


def test_cached_globals_not_mutated():
    """each call runs a one-shot function over a copied globals — the
    cached fn's globals never receive the injected interpreter
    (no cross-call/thread race on the shared dict)."""

    def kernel(a):
        x = 0
        x = x + a
        return x

    k = collector.instrument(kernel)
    assert k(1) == 1
    assert k(2) == 2
    assert k.prefix not in k.fn.__globals__  # the interpreter never lands on the cache


# ----------------- parens / unpacking / globals review fixes -------------------


def test_grouped_expressions_equivalence():
    """explicit ``( ... )`` grouping survives the rewrite: the
    rewriter rebuilds expression nodes with ``with_changes``, preserving
    lpar/rpar — pre-fix ``(a + b) * 2`` re-parsed as ``a + (b * 2)``,
    ``-(a + b)`` as ``(-a) + b``, ``(tern) + 1`` glued ``+ 1`` onto the
    else branch, and ``(a + [9])[0]`` glued the subscript onto ``[9]``."""

    def kernel(a, b):
        return (a + b) * 2, -(a + b), (a if a > b else b) + 1

    assert collector.instrument(kernel)(1, 2) == kernel(1, 2)
    assert collector.instrument(kernel)(5, 3) == kernel(5, 3)

    def k_sub(data):
        return (data + [9])[0]

    assert collector.instrument(k_sub)([1, 2, 3]) == k_sub([1, 2, 3])

    def k_cmp(a, b, c):
        return (a < b) == c  # must not become the chained `a < b == c`

    for args in [(1, 2, 0), (3, 2, 0), (3, 2, 1)]:
        assert collector.instrument(k_cmp)(*args) == k_cmp(*args)

    def k_fstr(a, b):
        return f"{(a + b) * 2}"

    assert collector.instrument(k_fstr)(1, 2) == k_fstr(1, 2)


def test_starred_call_args_equivalence():
    """``f(*args)`` / ``f(**kw)`` keep their unpacking operator —
    pre-fix the fresh Arg dropped ``star`` so ``f(*a)`` became ``f(a)``."""

    def _add(*nums, **kw):
        return sum(nums) + sum(kw.values())

    def k_star(fn, a, b):
        args = (a, b)
        return fn(*args)

    assert collector.instrument(k_star)(_add, 1, 2) == k_star(_add, 1, 2)

    def k_kw(fn, a):
        kw = {"y": a}
        return fn(**kw)

    assert collector.instrument(k_kw)(_add, 5) == k_kw(_add, 5)

    def k_both(fn, a, b):
        args = (a,)
        kw = {"y": b}
        return fn(*args, **kw)

    assert collector.instrument(k_both)(_add, 1, 2) == k_both(_add, 1, 2)


def test_multi_item_with_cross_reference():
    """a later ``with`` item reading an earlier as-target sees the synced
    value — pre-fix all syncs landed in the body after every
    ``__enter__``, so ``b(x)`` read the pre-sync ``x`` and raised
    UnboundLocalError."""

    class A:
        def __enter__(self):
            return "a-val"

        def __exit__(self, *e):
            return False

    class B:
        def __init__(self, pre):
            self.pre = pre

        def __enter__(self):
            return "b-val:" + str(self.pre)

        def __exit__(self, *e):
            return False

    def kernel(a, b):
        with a as x, b(x) as y:
            return (x, y)

    assert collector.instrument(kernel)(A(), B) == kernel(A(), B)


def test_multi_item_with_enter_exit_order():
    """nesting the multi-item ``with`` preserves the host enter (l-to-r) /
    exit (r-to-l) order."""
    log = []

    class Cm:
        def __init__(self, name):
            self.name = name

        def __enter__(self):
            log.append(f"enter:{self.name}")
            return self.name

        def __exit__(self, *e):
            log.append(f"exit:{self.name}")
            return False

    def kernel(a, b):
        with a as x, b as y:
            return (x, y)

    assert collector.instrument(kernel)(Cm("a"), Cm("b")) == ("a", "b")
    assert log == ["enter:a", "enter:b", "exit:b", "exit:a"]


def test_del_attribute_and_subscript_equivalence():
    """``del a.b`` / ``del a[i]`` route through ``rt.vars`` —
    behavioral equivalence with native."""

    class Box:
        def __init__(self):
            self.flag = 1
            self.keep = 2

    def k_attr(o):
        del o.flag
        return o.keep, hasattr(o, "flag")

    assert collector.instrument(k_attr)(Box()) == k_attr(Box())

    def k_sub(a):
        del a[0]
        return list(a)

    assert collector.instrument(k_sub)([1, 2, 3]) == k_sub([1, 2, 3])


def test_attribute_and_subscript_for_targets_equivalence():
    """``for x.a in it:`` / ``for a[i] in it:`` route."""

    class Box:
        def __init__(self):
            self.n = 0

    def k_attr(obj, it):
        for obj.n in it:
            pass
        return obj.n

    assert collector.instrument(k_attr)(Box(), [7, 8, 9]) == k_attr(Box(), [7, 8, 9])

    def k_sub(arr, it):
        for arr[0] in it:
            pass
        return list(arr)

    assert collector.instrument(k_sub)([0, 0], [1, 2, 3]) == k_sub([0, 0], [1, 2, 3])


def test_instrument_injects_custom_sema():
    """The Sema-injection seam: a custom Frame reaches the Interpreter through
    ``instrument`` (no longer hardcoded NullSema). A staged
    Marker value reaches the Frame's ``bind`` (which records it and returns
    the representation to store); the default NullSema path stays a no-op."""

    class Marker:
        """A stand-in staged value, recognized by ``bind``."""

    class RecordingFrame(collector.NullFrame):
        def __init__(self):
            self.bound: list = []

        def bind(self, interpreter, name, value, span=None):
            if isinstance(value, Marker):
                self.bound.append((name, value))
                return collector.StagedBinding(value)
            return collector.HostBinding()

    class RecordingSema(collector.NullSema):
        def __init__(self):
            self.frames: list[RecordingFrame] = []

        def begin_frame(self):
            frame = RecordingFrame()
            self.frames.append(frame)
            return frame

    def kernel(m):
        x = m  # noqa: F841 - staged bind redirected to the Frame, not read
        return 0  # host return; no read of the staged x

    sema = RecordingSema()
    marker = Marker()
    assert collector.instrument(kernel, sema)(marker) == 0
    assert sema.frames[-1].bound == [("x", marker)]

    # the default (NullSema) path is unchanged — no sema arg:
    assert collector.instrument(kernel)(marker) == 0


def test_sema_factory_supplies_fresh_sema_per_call():
    """A factory yields a fresh Sema per invocation, so a
    mutable Sema is never reused across traces."""

    class Marker:
        pass

    class CountingFrame(collector.NullFrame):
        def bind(self, interpreter, name, value, span=None):
            if isinstance(value, Marker):
                return collector.StagedBinding(value)
            return collector.HostBinding()

    created = []

    class CountingSema(collector.NullSema):
        def __init__(self):
            created.append(self)

        def begin_frame(self):
            return CountingFrame()

    def kernel(m):
        x = m  # noqa: F841
        return 1

    wrapped = collector.instrument(kernel, CountingSema)
    assert wrapped(Marker()) == 1
    assert wrapped(Marker()) == 1
    assert len(created) == 2  # a fresh Sema per call


# ------------------------------------------------------------------ unwind ---
# Native transfers unwind through unwind scope guards: logical-scope cleanup
# runs at each construct's exact lexical boundary, so observable order
# (finally bodies, context-manager exits) matches native Python exactly.


class _EventCM:
    """A context manager recording its enter/exit into a shared list."""

    def __init__(self, events, tag):
        self._events = events
        self._tag = tag

    def __enter__(self):
        self._events.append(f"enter:{self._tag}")
        return self

    def __exit__(self, *exc):
        self._events.append(f"exit:{self._tag}:{exc[0].__name__ if exc[0] else 'ok'}")
        return False


def test_native_break_unwind_order_matches_python():
    """``finally`` bodies inside a ``with`` run before the context manager
    exits — the eager pre-close scheme closed the with's construct (and
    ran its ``__exit__``) before the keyword."""

    def make():
        events = []

        def kernel(flag):
            for i in range(3):
                with _EventCM(events, "cm"):
                    try:
                        if flag:
                            break
                    finally:
                        events.append("finally")
                events.append("after")
            events.append("end")
            return flag

        return events, kernel

    events, kernel = make()
    native = kernel(True)
    assert events == ["enter:cm", "finally", "exit:cm:ok", "end"]

    events, kernel = make()
    assert collector.instrument(kernel)(True) == native
    assert events == ["enter:cm", "finally", "exit:cm:ok", "end"]


def test_native_continue_unwind_order_matches_python():
    def make():
        events = []

        def kernel(n):
            for i in range(3):
                with _EventCM(events, "cm"):
                    try:
                        if i == 1:
                            continue
                    finally:
                        events.append(f"finally:{i}")
                events.append("after")
            events.append("end")
            return n

        return events, kernel

    events, kernel = make()
    kernel(0)
    native_events = list(events)

    events, kernel = make()
    collector.instrument(kernel)(0)
    assert events == native_events
    # the continue's unwind: the finally, then the cm exit — per iteration
    assert events == [
        "enter:cm",
        "finally:0",
        "exit:cm:ok",
        "after",
        "enter:cm",
        "finally:1",
        "exit:cm:ok",  # continue skips "after"
        "enter:cm",
        "finally:2",
        "exit:cm:ok",
        "after",
        "end",
    ]


def test_native_break_nested_unwind_order_matches_python():
    """Nested with/if/with: the break's unwind crosses every construct in
    reverse lexical order — inner cm, inner instrumented if (silent), outer cm,
    outer instrumented if, loop."""

    def make():
        events = []

        def kernel(flag):
            for i in range(3):
                with _EventCM(events, "outer"):
                    if i == 1:
                        with _EventCM(events, "inner"):
                            if flag:
                                break
                    events.append("mid")
                events.append("after")
            events.append("end")
            return flag

        return events, kernel

    events, kernel = make()
    kernel(True)
    native_events = list(events)

    events, kernel = make()
    collector.instrument(kernel)(True)
    assert (
        events
        == native_events
        == [
            "enter:outer",
            "mid",
            "exit:outer:ok",
            "after",
            "enter:outer",
            "enter:inner",
            "exit:inner:ok",
            "exit:outer:ok",
            "end",
        ]
    )


def test_finally_raising_replaces_break_unwind():
    """A ``finally`` that raises replaces the break: the exception
    propagates, the context manager receives the real exception triple
    exactly once, and no unwind scope guard finalizes during the unwind."""

    events = []

    class Boom(Exception):
        pass

    def kernel(flag):
        for i in range(3):
            with _EventCM(events, "cm"):
                try:
                    if flag:
                        break
                finally:
                    if flag:
                        raise Boom("replaced")
            events.append("after")
        events.append("end")
        return flag

    with pytest.raises(Boom, match="replaced"):
        collector.instrument(kernel)(True)
    assert events == ["enter:cm", "exit:cm:Boom"]
    # no unwind scope guard closed a construct during the unwind and no statement after
    # the with ran — the exception replaced the break exactly as natively.


def test_host_return_through_unwind_guard_matches_python():
    """A host-mode return unwinds guarded constructs: every context
    manager exits (in reverse order) before the function returns."""

    def make():
        events = []

        def kernel(flag):
            total = 0
            for i in range(5):
                if i == 2:
                    if flag:
                        with _EventCM(events, "cm"):
                            return total + i
                    break  # makes both ifs and the loop transfer-affected
                total += i
            events.append("fell-through")
            return total

        return events, kernel

    events, kernel = make()
    native = kernel(True)
    assert native == 3  # 0 + 1, then i == 2 returns total + i
    assert events == ["enter:cm", "exit:cm:ok"]

    events, kernel = make()
    assert collector.instrument(kernel)(True) == native
    assert events == ["enter:cm", "exit:cm:ok"]

    events, kernel = make()
    assert collector.instrument(kernel)(False) == 1
    assert events == ["fell-through"]


def test_transfer_in_inner_loop_else_binds_to_outer():
    """A transfer in a loop's `else` suite targets the next enclosing
    loop (the suite runs after that loop completes) — the enclosing
    constructs and the outer loop must receive their unwind scope guards
    (the walker previously counted the else suite inside the loop,
    leaving stale constructs that corrupted routing)."""

    def make(kind, keyword):
        events = []

        def kernel(values):
            total = 0
            for outer in values:
                if values:  # a host truth: the enclosing if is host
                    if kind == "for":
                        for inner in values:
                            total += 1
                        else:  # noqa: PLW0120 — the else-suite transfer is the subject
                            events.append("inner-else")
                            if keyword == "break" or outer == 2:
                                break
                            continue
                    else:
                        i = 0
                        while i < 2:
                            total += 1
                            i += 1
                        else:  # noqa: PLW0120 — the else-suite transfer is the subject
                            events.append("while-else")
                            if keyword == "break" or outer == 2:
                                break
                            continue
                    events.append("after-inner")
                events.append(f"after-outer:{outer}")
            events.append("end")
            return total

        return events, kernel

    for kind in ("for", "while"):
        for keyword in ("break", "continue"):
            events, kernel = make(kind, keyword)
            native = kernel([1, 2, 3])
            native_events = list(events)

            events, kernel = make(kind, keyword)
            assert collector.instrument(kernel)([1, 2, 3]) == native, (kind, keyword)
            assert events == native_events, (kind, keyword)


def test_lambda_assignment_expression_keeps_its_local_scope():
    def kernel(a):
        local_values = list(map(lambda _: ((a := 2), a)[1], [None]))
        return a, local_values[0]

    assert collector.instrument(kernel)(7) == kernel(7) == (7, 2)


def test_boolean_chain_checks_each_operand_once():
    class Once:
        def __init__(self):
            self.calls = 0

        def __bool__(self):
            self.calls += 1
            return self.calls > 1

    def kernel(value):
        return value and 2 and 3

    native, traced = Once(), Once()
    assert kernel(native) is native
    assert collector.instrument(kernel)(traced) is traced
    assert native.calls == traced.calls == 1


@pytest.mark.parametrize("first_truth", [False, True])
@pytest.mark.parametrize(
    "body",
    [
        pytest.param("return EXPR", id="value"),
        pytest.param("if EXPR:\n    return 'then'\nreturn 'else'", id="predicate"),
        pytest.param("return not (EXPR)", id="not-value"),
        pytest.param("if not (EXPR):\n    return 'then'\nreturn 'else'", id="not-predicate"),
        pytest.param("return (EXPR) and 7", id="and-value"),
        pytest.param("if EXPR and True:\n    return 'then'\nreturn 'else'", id="and-predicate"),
    ],
)
def test_comparison_chain_preserves_truth_context(tmp_path, first_truth, body):
    # Stateful comparison results expose an extra truth test, even when a
    # simple Boolean comparison would return the same answer either way.
    class Truth:
        def __init__(self, name, initial):
            self.name = name
            self.initial = initial
            self.calls = 0

        def __bool__(self):
            self.calls += 1
            return self.initial if self.calls == 1 else not self.initial

    class Operand:
        def __init__(self, result):
            self.result = result

        def __lt__(self, other):
            return self.result

    expression = "load('a', a) < load('b', b) < load('c', c)"
    statements = body.replace("EXPR", expression).splitlines()
    source = "def kernel(a, b, c, load):\n" + "\n".join(f"    {line}" for line in statements) + "\n"
    kernel = _source_kernel(tmp_path, source)

    def run(fn):
        events = []
        first, last = Truth("first", first_truth), Truth("last", True)

        def load(name, value):
            events.append(name)
            return value

        result = fn(Operand(first), Operand(last), object(), load)
        # Returning the selected comparison object must preserve its identity
        # and must not truth-test the final comparison in a value context.
        if isinstance(result, Truth):
            assert result is first or result is last
            result = result.name
        return result, first.calls, last.calls, events

    assert run(collector.instrument(kernel)) == run(kernel)


@pytest.mark.parametrize("values", [(0, 1, 2, 3), (2, 1, 2, 3), (0, 2, 1, 3)])
def test_comparison_chain_evaluates_middle_once_and_suffix_lazily(values):
    def kernel(load):
        return load(0) < load(1) < load(2) < load(3)

    def run(fn):
        events = []

        def load(index):
            events.append(index)
            return values[index]

        return fn(load), events

    assert run(collector.instrument(kernel)) == run(kernel)


def test_comparison_chain_preserves_operand_exception_order():
    error = ValueError("third operand")

    def kernel(load):
        return load(0) < load(1) < load(2) < load(3)

    for fn in (kernel, collector.instrument(kernel)):
        events = []

        def load(index):
            events.append(index)
            if index == 2:
                raise error
            return index

        with pytest.raises(ValueError) as raised:
            fn(load)
        assert raised.value is error
        assert events == [0, 1, 2]


def test_comparison_chain_capture_names_do_not_shadow_user_bindings():
    def kernel(rt, __pto_cmp0, __pto_cmp1):
        result = rt < __pto_cmp0 < __pto_cmp1
        return result, (rt, __pto_cmp0, __pto_cmp1)

    assert collector.instrument(kernel)(0, 1, 2) == kernel(0, 1, 2) == (True, (0, 1, 2))


@pytest.mark.parametrize("left", [0, 2])
def test_comparison_chain_walrus_binds_the_kernel_namespace(left):
    def kernel(left, load):
        middle = last = 0
        result = left < (middle := load(1)) < (last := load(2))
        return result, middle, last

    def run(fn):
        events = []

        def load(value):
            events.append(value)
            return value

        return fn(left, load), events

    assert run(collector.instrument(kernel)) == run(kernel)


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(
            "def helper():\n    x = 0\n    result = 0 < 1 < (x := 2)\n    return x, result\nreturn helper()",
            id="helper-walrus",
        ),
        pytest.param("fn = lambda x: (0 < 1 < (x := 2), x)\nreturn fn(0)", id="lambda-walrus"),
        pytest.param(
            "class C:\n    low = 0\n    middle = 1\n    high = 2\n"
            "    result = low < middle < high\nreturn C.result",
            id="class-locals",
        ),
        pytest.param("return [0 < x < 3 for x in [1, 2]]", id="comprehension"),
        pytest.param(
            "def helper():\n    yield 0 < (yield 1) < 3\ng = helper()\nreturn next(g), g.send(2)",
            id="generator-helper",
        ),
    ],
)
def test_comparison_chain_preserves_native_nested_scopes(tmp_path, body):
    # Capturing operands in new lambdas must not move native bindings, class
    # lookups, or yield expressions into a different Python lexical scope.
    source = "def kernel():\n" + "\n".join(f"    {line}" for line in body.splitlines()) + "\n"
    kernel = _source_kernel(tmp_path, source)
    assert collector.instrument(kernel)() == kernel()


def test_match_body_rebinding_is_not_overwritten_by_capture():
    def kernel():
        match [1]:
            case [x]:
                x = 2
            case _:
                raise AssertionError("unexpected subject")
        return x

    assert collector.instrument(kernel)() == kernel() == 2


def test_match_false_guard_preserves_captures_for_next_case():
    def kernel():
        x = 0
        match [1]:
            case [x] if False:
                pass
            case _ if x:
                return 7
            case _:
                pass
        return 0

    assert collector.instrument(kernel)() == kernel() == 7


def test_unmatched_capture_does_not_resolve_shadowed_exception_name():
    def kernel(UnboundLocalError):
        match []:
            case [x]:
                return x
            case _:
                pass
        return UnboundLocalError

    assert collector.instrument(kernel)(3) == kernel(3) == 3


def test_async_source_prepares_as_synchronous_collector_body():
    # The collector deliberately de-asyncs the kernel; no await is introduced.
    async def kernel(a):
        return a + 1

    assert collector.instrument(kernel)(7) == 8


def test_class_method_reads_enclosing_function_not_class_attribute():
    def kernel(x):
        x = x + 1

        class C:
            x = 99

            def read(self):
                return x

        return C().read()

    assert collector.instrument(kernel)(7) == kernel(7) == 8


def test_class_comprehension_uses_class_only_for_first_iterable():
    def kernel(x):
        x = x + 1

        class C:
            x = [1, 2]
            values = [x for _ in x]

        return C.values

    assert collector.instrument(kernel)(7) == kernel(7) == [8, 8]


def _source_kernel(tmp_path, source):
    # Source-backed cases exercise intentionally unbound locals or version-gated
    # syntax without asking the test module's type checker to accept them.
    path = tmp_path / "source_kernel.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location("source_kernel", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.kernel


@pytest.mark.parametrize("target", ["obj.value", "obj[index]"])
@pytest.mark.parametrize(
    "expression",
    [
        "[None for TARGET in [5]]",
        "{None for TARGET in [5]}",
        "{0: None for TARGET in [5]}",
        "list(None for TARGET in [5])",
    ],
)
def test_comprehension_target_reads_rebound_kernel_locals(tmp_path, target, expression):
    # Target bases and indices must see the current kernel bindings, not the
    # stale native arguments retained by the synthesized Python function.
    source = (
        "def kernel(obj, replacement, index):\n"
        "    obj = replacement\n"
        "    index = 1\n"
        f"    {expression.replace('TARGET', target)}\n"
    )
    kernel = _source_kernel(tmp_path, source)
    for invoke in (kernel, collector.instrument(kernel)):
        if target == "obj.value":
            original = types.SimpleNamespace(value=0)
            replacement = types.SimpleNamespace(value=0)
            invoke(original, replacement, 0)
            assert (original.value, replacement.value) == (0, 5)
        else:
            original, replacement = [0, 0], [0, 0]
            invoke(original, replacement, 0)
            assert (original, replacement) == ([0, 0], [0, 5])


def test_comprehension_target_preserves_native_binders(tmp_path):
    # Unpacked binders stay native and may feed another target in the same
    # iteration; only the enclosing kernel-owned list must route through rt.
    kernel = _source_kernel(
        tmp_path,
        "def kernel(obj, replacement):\n"
        "    obj = replacement\n"
        "    return [(index, rest) for index, obj[index], *rest in [(1, 5, 7)]]\n",
    )
    for invoke in (kernel, collector.instrument(kernel)):
        original, replacement = [0, 0], [0, 0]
        assert invoke(original, replacement) == [(1, [7])]
        assert (original, replacement) == ([0, 0], [0, 5])


def test_generator_target_cannot_escape_kernel_frame(tmp_path):
    # Routing a lazy target adds a frame dependency. The existing return
    # lifetime check must reject it before callers receive the generator.
    kernel = _source_kernel(
        tmp_path,
        "def kernel(obj):\n    return (None for obj.value in [5])\n",
    )
    obj = types.SimpleNamespace(value=0)
    with pytest.raises(InterpreterError, match="generator escapes the instrumented frame"):
        collector.instrument(kernel)(obj)
    assert obj.value == 0


@pytest.mark.parametrize(
    "target, expected",
    [
        ('events.append("base").missing', ["base"]),
        ('events.append("base")[events.append("index")]', ["base", "index"]),
        (
            'events.append("base")[events.append("lower"):events.append("upper"):events.append("step")]',
            ["base", "lower", "upper", "step"],
        ),
        (
            'events.append("base")[events.append("first"), events.append("second")]',
            ["base", "first", "second"],
        ),
    ],
)
def test_valueless_annotation_evaluates_target_only(tmp_path, target, expected):
    # append returns None: loading or storing the final target would fail.
    # Rebinding also proves target reads use the current instrumented local.
    kernel = _source_kernel(
        tmp_path,
        f"def kernel(events):\n    events = []\n    {target}: events.append('annotation')\n"
        "    return events\n",
    )
    assert collector.instrument(kernel)(None) == kernel(None) == expected


@pytest.mark.parametrize("target", ["fail().missing", 'events.append("base")[fail()]'])
def test_valueless_annotation_preserves_target_exceptions(tmp_path, target):
    kernel = _source_kernel(tmp_path, f"def kernel(events, fail):\n    {target}: int\n")

    def run(fn):
        events = []

        def fail():
            events.append("fail")
            raise ValueError("annotation target failed")

        with pytest.raises(ValueError, match="annotation target failed"):
            fn(events, fail)
        return events

    assert run(collector.instrument(kernel)) == run(kernel)


def test_valueless_local_annotation_remains_unbound(tmp_path):
    kernel = _source_kernel(
        tmp_path, "def kernel(events):\n    local: events.append('annotation')\n    return local\n"
    )
    for fn in (kernel, collector.instrument(kernel)):
        events = []
        with pytest.raises(UnboundLocalError):
            fn(events)
        assert events == []


def test_nonlocal_uses_nearest_native_function_cell():
    def kernel(x):
        def outer():
            x = 1

            def inner():
                nonlocal x
                x += 1
                return x

            return inner(), x

        return outer(), x

    assert kernel(99) == ((2, 2), 99)
    assert collector.instrument(kernel)(99) == kernel(99)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 requires Python 3.12")
def test_nested_generic_body_uses_type_parameter(tmp_path):
    kernel = _source_kernel(
        tmp_path,
        "def kernel(T):\n"
        "    def helper[T]():\n"
        "        return T\n"
        "    return helper() is helper.__type_params__[0]\n",
    )
    assert kernel(99) is True
    assert collector.instrument(kernel)(99) is True


@pytest.mark.parametrize("owner", ["assignment", "parameter", "nonlocal", "class"])
def test_nonlocal_tracks_native_owners_across_nested_scopes(tmp_path, owner):
    scopes = {
        "assignment": (
            "    def outer():\n"
            "        x = 1\n"
            "        def middle():\n"
            "            x = 10\n"
            "            def inner():\n"
            "                nonlocal x\n"
            "                x += 1\n"
            "                return x\n"
            "            return inner(), x\n"
            "        return middle(), x\n"
            "    return outer(), x\n",
            (((11, 11), 1), 99),
        ),
        "parameter": (
            "    def outer(x=1):\n"
            "        def inner():\n"
            "            nonlocal x\n"
            "            x += 1\n"
            "            return x\n"
            "        return inner(), x\n"
            "    return outer(), x\n",
            ((2, 2), 99),
        ),
        "nonlocal": (
            "    def outer():\n"
            "        x = 1\n"
            "        def middle():\n"
            "            nonlocal x\n"
            "            x += 1\n"
            "            def inner():\n"
            "                nonlocal x\n"
            "                x += 1\n"
            "                return x\n"
            "            return inner(), x\n"
            "        return middle(), x\n"
            "    return outer(), x\n",
            (((3, 3), 3), 99),
        ),
        "class": (
            "    def outer():\n"
            "        x = 1\n"
            "        class Middle:\n"
            "            x = 10\n"
            "            def inner(self):\n"
            "                nonlocal x\n"
            "                x += 1\n"
            "                return x\n"
            "        return Middle().inner(), Middle.x, x\n"
            "    return outer(), x\n",
            ((2, 10, 2), 99),
        ),
    }
    body, expected = scopes[owner]
    kernel = _source_kernel(tmp_path, "def kernel(x):\n" + body)
    assert kernel(99) == expected
    assert collector.instrument(kernel)(99) == expected


@pytest.mark.parametrize("scope", ["helper", "class", "class_global", "nonlocal_store"])
def test_nonlocal_kernel_owner_remains_rejected(tmp_path, scope):
    from pypto.language.tracing.collector.rewriter import RewriteError  # noqa: PLC0415

    sources = {
        "helper": (
            "    def outer():\n"
            "        def inner():\n"
            "            nonlocal x\n"
            "            x += 1\n"
            "        inner()\n"
            "    outer()\n"
        ),
        "class": (
            "    class Middle:\n"
            "        x = 1\n"
            "        def inner(self):\n"
            "            nonlocal x\n"
            "            x += 1\n"
            "    Middle().inner()\n"
        ),
        "class_global": (
            "    class Middle:\n"
            "        global x\n"
            "        def inner(self):\n"
            "            nonlocal x\n"
            "            x += 1\n"
            "    Middle().inner()\n"
        ),
        "nonlocal_store": (
            "    def outer():\n"
            "        nonlocal x\n"
            "        x = 1\n"
            "        def inner():\n"
            "            nonlocal x\n"
            "            x += 1\n"
            "        inner()\n"
            "    outer()\n"
        ),
    }
    kernel = _source_kernel(tmp_path, "def kernel(x):\n" + sources[scope] + "    return x\n")
    assert kernel(99) == (2 if scope == "nonlocal_store" else 100)
    with pytest.raises(RewriteError, match="nonlocal naming a kernel local"):
        collector.instrument(kernel)


def test_nonlocal_native_closure_cell_remains_live():
    x = 1

    def kernel():
        def helper():
            nonlocal x
            x += 1
            return x

        return helper()

    traced = collector.instrument(kernel)
    assert traced() == 2
    assert kernel() == 3
    assert traced() == x == 4


def test_returned_native_nonlocal_cell_outlives_kernel():
    def kernel(x):
        def outer():
            x = 1

            def inner():
                nonlocal x
                x += 1
                return x

            return inner

        return outer()

    native = kernel(99)
    traced = collector.instrument(kernel)(99)
    assert traced() == native() == 2
    assert traced() == native() == 3


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 requires Python 3.12")
@pytest.mark.parametrize("entry", ["function", "source"])
@pytest.mark.parametrize(
    "body",
    [
        "    def helper[T](x: T = T, *, y: T = T) -> T:\n"
        "        return T, x, y\n"
        "    param = helper.__type_params__[0]\n"
        "    return (helper() == (param, T, T)\n"
        "            and all(a is param for a in helper.__annotations__.values()))\n",
        "    def decorate(value):\n"
        "        def apply(fn):\n"
        "            fn.marker = value\n"
        "            return fn\n"
        "        return apply\n"
        "    @decorate(T)\n"
        "    def helper[T]():\n"
        "        return T\n"
        "    return helper.marker == T and helper() is helper.__type_params__[0]\n",
        "    def helper[T: U, U]():\n        return T.__bound__ is U\n    return helper()\n",
        "    U = int\n    def helper[T: U]():\n        return T.__bound__ is U\n    return helper()\n",
        "    U = int\n"
        "    def helper[T: (U, str)]():\n"
        "        return T.__constraints__ == (U, str)\n"
        "    return helper()\n",
        "    def helper[*T, **U]():\n        return T, U\n    return helper() == helper.__type_params__\n",
        "    def helper[T]():\n"
        "        def inner():\n"
        "            return (lambda: T)(), [T for _ in range(1)]\n"
        "        return inner()\n"
        "    param = helper.__type_params__[0]\n"
        "    return helper() == (param, [param])\n",
        "    class Helper[T]:\n"
        "        value = T\n"
        "        def read(self):\n"
        "            return T\n"
        "    return Helper.value is Helper.__type_params__[0] and Helper().read() is Helper.value\n",
        "    class Helper[T](list[T]):\n"
        "        value = T\n"
        "    return Helper.__orig_bases__[0].__args__[0] is Helper.value\n",
        "    def decorate(value):\n"
        "        def apply(cls):\n"
        "            cls.marker = value\n"
        "            return cls\n"
        "        return apply\n"
        "    @decorate(T)\n"
        "    class Helper[T]:\n"
        "        value = T\n"
        "    return Helper.marker == T and Helper.value is Helper.__type_params__[0]\n",
        "    class Helper[T]:\n"
        "        T = 12\n"
        "        def read(self):\n"
        "            return T\n"
        "    return Helper.T == 12 and Helper().read() is Helper.__type_params__[0]\n",
        "    class Helper[T]:\n"
        "        class Inner:\n"
        "            value = T\n"
        "    return Helper.Inner.value is Helper.__type_params__[0]\n",
        "    class Helper:\n"
        "        T = 12\n"
        "        def read[U](self, x: T = T) -> U:\n"
        "            return U, T, x\n"
        "    param = Helper.read.__type_params__[0]\n"
        "    return (Helper().read() == (param, T, 12)\n"
        "            and Helper.read.__annotations__ == {'x': 12, 'return': param})\n",
        "    import asyncio\n"
        "    async def helper[T]():\n"
        "        return T\n"
        "    return asyncio.run(helper()) is helper.__type_params__[0]\n",
        "    class Helper[T]:\n"
        "        value: T = T\n"
        "        def read(self, x: T = T) -> T:\n"
        "            return T is x\n"
        "    return (Helper().read() and Helper.__annotations__['value'] is Helper.value\n"
        "            and all(a is Helper.value for a in Helper.read.__annotations__.values()))\n",
    ],
)
def test_generic_lexical_contexts_match_native_python(tmp_path, entry, body):
    kernel = _source_kernel(tmp_path, "def kernel(T, U):\n" + body)
    assert kernel(99, 101) is True
    if entry == "function":
        traced = collector.instrument(kernel)
    else:
        code, prefix = instrument_source(inspect.getsource(kernel), "kernel", kernel.__code__.co_filename)
        traced = collector.InstrumentedFunction(types.FunctionType(code, kernel.__globals__), prefix)
    assert traced(99, 101) is True


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 requires Python 3.12")
def test_generic_future_annotations_and_defaults_keep_native_contexts(tmp_path):
    kernel = _source_kernel(
        tmp_path,
        "from __future__ import annotations\n"
        "def kernel(T):\n"
        "    def helper[T](x: T = T) -> T:\n"
        "        return T, x\n"
        "    return (helper() == (helper.__type_params__[0], T)\n"
        "            and helper.__annotations__ == {'x': 'T', 'return': 'T'})\n",
    )
    assert kernel(99) is True
    assert collector.instrument(kernel)(99) is True


@pytest.mark.parametrize("entry", ["function", "source"])
@pytest.mark.parametrize("indent", ["    ", "\t"])
@pytest.mark.parametrize(
    "literal",
    [
        '"""first\n        second"""',
        '"""first\nsecond\n   \n        last"""',
        'b"""first\n        second"""',
        'r"""first\\n\n        second"""',
        'f"""first {value}\n        second"""',
        'f"""{(\n        value\n        ) = }"""',
        '"first\\\n        second"',
    ],
)
def test_preparation_preserves_multiline_literal_contents(tmp_path, entry, indent, literal):
    source = f"def outer():\n{indent}def kernel(value):\n{indent}{indent}return {literal}\n"
    source += f"{indent}return kernel\nkernel = outer()\n"
    kernel = _source_kernel(tmp_path, source)
    if entry == "function":
        traced = collector.instrument(kernel)
    else:
        excerpt = "".join(inspect.getsourcelines(kernel)[0])
        code, prefix = instrument_source(excerpt, "kernel", kernel.__code__.co_filename)
        traced = collector.InstrumentedFunction(types.FunctionType(code, kernel.__globals__), prefix)
    assert traced(42) == kernel(42)


@pytest.mark.parametrize("definition", ["def", "async def"])
def test_indented_decorated_source_preserves_docstring_and_spans(tmp_path, definition):
    source = (
        "def decorate(fn):\n    return fn\n"
        "def outer():\n"
        "    @decorate\n"
        f"    {definition} kernel():\n"
        '        """first\n        second"""\n'
        "        # attached comment\n"
        "        return 42\n"
        "    return kernel\n"
        "kernel = outer()\n"
    )
    kernel = _source_kernel(tmp_path, source)
    spans = []
    recorded_comments = []

    class Frame(collector.NullFrame):
        def add_leading_comments(self, comments):
            recorded_comments.extend(comments)

    class Sema(collector.NullSema):
        def begin_frame(self):
            return Frame()

        def note_span(self, source_file, lineno, col):
            spans.append((source_file, lineno, col))

    traced = collector.instrument(kernel, Sema())
    assert traced() == 42
    assert traced.__doc__ == kernel.__doc__ == "first\n        second"
    assert (kernel.__code__.co_filename, 9, 8) in spans
    assert "attached comment" in recorded_comments


@pytest.mark.parametrize("padding", [0, 10])
@pytest.mark.parametrize("freevar_count", [0, 1, 3])
@pytest.mark.parametrize("decorated", [False, True])
def test_closure_source_locations_near_file_start(tmp_path, padding, freevar_count, decorated):
    # A line-two closure can precede its generated environment bindings. Keep
    # that scaffold valid without moving the kernel's definition or event spans.
    expression = {0: "7", 1: "a", 3: "a + b + c"}[freevar_count]
    decorator = "    @(lambda fn: fn)\n" if decorated else ""
    source = (
        "\n" * padding
        + "def make(a, b, c):\n"
        + decorator
        + f"    def kernel():\n        return {expression}\n"
        + "    return kernel\nkernel = make(7, 11, 13)\n"
    )
    kernel = _source_kernel(tmp_path, source)
    spans = []

    class Sema(collector.NullSema):
        def note_span(self, source_file, lineno, col):
            spans.append((source_file, lineno, col))

    traced = collector.instrument(kernel, Sema())
    assert traced() == kernel() == (31 if freevar_count == 3 else 7)
    definition_line = padding + 2 + int(decorated)
    assert traced.fn.__code__.co_firstlineno == definition_line
    assert traced.fn.__code__.co_filename == kernel.__code__.co_filename
    assert (kernel.__code__.co_filename, definition_line + 1, 8) in spans
    assert traced.fn.__code__.co_freevars == kernel.__code__.co_freevars
    assert all(
        traced_cell is original_cell
        for traced_cell, original_cell in zip(traced.fn.__closure__ or (), kernel.__closure__ or ())
    )


def test_indented_source_syntax_error_has_original_position():
    source = "\n    def kernel():\n        return (1 + )\n"
    with pytest.raises(SyntaxError) as caught:
        instrument_source(source, "kernel")
    assert caught.value.lineno == caught.value.end_lineno == 3
    assert caught.value.offset == 21
    assert caught.value.text == source.splitlines(keepends=True)[2]


def test_comprehension_filters_see_all_lexical_targets(tmp_path):
    kernel = _source_kernel(
        tmp_path, "def kernel(y):\n    return [y for x in [0, 1] if x == 0 or y for y in [0]]\n"
    )
    assert collector.instrument(kernel)(1) == kernel(1) == [0]


def test_comprehension_later_iterable_reads_its_unbound_local(tmp_path):
    kernel = _source_kernel(tmp_path, "def kernel(xs, y):\n    return [x for x in xs for y in y]\n")
    with pytest.raises(UnboundLocalError):
        kernel([1], [2])
    with pytest.raises(UnboundLocalError):
        collector.instrument(kernel)([1], [2])


@pytest.mark.parametrize("kind", ["nested", "boolean", "loop"])
def test_generator_cannot_escape_via_lazy_value_paths(kind):
    def nested(a, values):
        return (v for v in (x + a for x in values))

    def boolean(a, values):
        return False or (x + a for x in values)

    def loop(a, values):
        g = None
        for done in (False, True):
            if done:
                return g
            g = (x + a for x in values)

    kernel = {"nested": nested, "boolean": boolean, "loop": loop}[kind]
    native = kernel(3, [1, 2])
    assert native is not None
    assert list(native) == [4, 5]
    # Reject at trace return, before a caller can iterate a dead interpreter.
    with pytest.raises(collector.InterpreterError, match="generator.*instrumented frame"):
        collector.instrument(kernel)(3, [1, 2])


def test_read_free_returned_generator_and_consumed_replacement_are_valid():
    def kernel(values):
        return (v for v in values)

    assert list(collector.instrument(kernel)([1, 2])) == [1, 2]


def test_reflection_on_routed_kernel_locals_is_rejected():
    from pypto.language.tracing.collector.rewriter import RewriteError  # noqa: PLC0415

    def read_locals():
        x = 1
        return locals()["x"]

    def read_vars():
        _x = 1
        return vars()["_x"]

    assert read_locals() == read_vars() == 1
    for kernel in (read_locals, read_vars):
        with pytest.raises(RewriteError, match="locals|vars"):
            collector.instrument(kernel)


def test_dir_on_routed_kernel_locals_is_rejected():
    from pypto.language.tracing.collector.rewriter import RewriteError  # noqa: PLC0415

    def kernel():
        _x = 1
        return "_x" in dir()

    assert kernel() is True
    with pytest.raises(RewriteError, match=r"dir\(\) on instrumented locals"):
        collector.instrument(kernel)


def test_dir_with_explicit_object_remains_supported():
    class Box:
        number = 8

    def kernel(value):
        return dir(value)

    box = Box()
    assert "number" in kernel(box)
    assert collector.instrument(kernel)(box) == kernel(box)


def test_dir_in_host_only_nested_helper_remains_supported():
    def kernel():
        def helper():
            _native = 5
            return "_native" in dir()

        return helper()

    assert collector.instrument(kernel)() is kernel() is True


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 requires Python 3.12")
def test_type_parameter_does_not_capture_interpreter_prefix(tmp_path):
    kernel = _source_kernel(tmp_path, "def kernel[rt](x):\n    return x\n")
    assert collector.instrument(kernel)(7) == 7


@pytest.mark.parametrize("kind", ["alias", "container", "chain", "subscript", "cycle"])
def test_generator_return_lifetime_follows_actual_aliases(kind):
    def kernel(a, values, spelling):
        g = (v + a for v in values)
        if spelling == "alias":
            return g
        if spelling == "container":
            return (g,)
        if spelling == "chain":
            first = {"generator": g}
            second = [first]
            return second
        if spelling == "cycle":
            container: list[object] = [g]
            container.append(container)
            return container
        return [g][0]

    with pytest.raises(collector.InterpreterError, match="generator.*instrumented frame"):
        collector.instrument(kernel)(3, [1], kind)


@pytest.mark.parametrize("replacement", ["list", "literal", "closed", "safe_generator"])
def test_safe_generator_replacement_is_not_lexically_tainted(replacement):
    def kernel(a, values, mode):
        g = (v + a for v in values)
        if mode == "list":
            g = list(g)
        elif mode == "literal":
            g = 4
        elif mode == "closed":
            g.close()
        else:
            g = (v for v in values)
        return g

    result = collector.instrument(kernel)(3, [1, 2], replacement)
    if replacement == "list":
        assert result == [4, 5]
    elif replacement == "literal":
        assert result == 4
    elif replacement == "closed":
        assert list(result) == []
    else:
        assert list(result) == [1, 2]


def test_return_lifetime_handles_cycles_without_touching_opaque_objects():
    class Opaque:
        def __getattr__(self, name):
            pytest.fail("lifetime check called a user attribute")

        def __iter__(self):
            pytest.fail("lifetime check called a user iterator")

    class OpaqueList(list):
        def __iter__(self):
            raise AssertionError("lifetime check iterated a list subclass")

    def kernel(value, sequence):
        first = [value, sequence]
        second = {"back": first}
        first.append(second)
        return first

    value, sequence = Opaque(), OpaqueList()
    result = collector.instrument(kernel)(value, sequence)
    assert result[0] is value and result[1] is sequence
    assert result[2]["back"] is result


def test_vars_with_explicit_object_remains_supported():
    class Box:
        number = 0

    def kernel(value):
        return vars(value)

    box = Box()
    box.number = 8
    assert collector.instrument(kernel)(box) == kernel(box) == {"number": 8}


@pytest.mark.parametrize("choice", ["boolean", "conditional", "subscript", "empty_comprehension"])
def test_unselected_generator_does_not_escape(choice):
    def kernel(a, values, spelling):
        if spelling == "boolean":
            return True or (v + a for v in values)
        if spelling == "conditional":
            return 4 if True else (v + a for v in values)
        if spelling == "subscript":
            return [4, (v + a for v in values)][0]
        return [(v + a for v in values) for _ in []]

    assert collector.instrument(kernel)(3, [1], choice) == kernel(3, [1], choice)


def test_class_defaults_and_bodies_use_distinct_lexical_environments():
    def kernel(x):
        x = x + 1

        class C:
            x = 99
            read = lambda self: x  # noqa: E731 - lambda inside a class is the test case

            def method(self, default=x):
                return default, x

            class Inner:
                value = x

        return C().read(), C().method(), C.Inner.value

    assert collector.instrument(kernel)(7) == kernel(7) == (8, (99, 8), 8)


def test_source_preparation_cache_reuses_and_evicts_least_recent_code(tmp_path):
    filename = str(tmp_path / "generated.py")

    def prepare(value):
        return instrument_source(f"def kernel():\n    return {value}\n", "kernel", filename)

    cold, _ = prepare(0)
    cold_ref = weakref.ref(cold)
    del cold
    hot, hot_prefix = prepare(1)
    retained = [cold_ref, weakref.ref(hot)]
    # Fill the documented capacity with distinct real source inputs. Weak
    # references observe retention without becoming additional cache owners.
    for value in range(2, 1024):
        code, _ = prepare(value)
        retained.append(weakref.ref(code))
    assert all(ref() is not None for ref in retained)
    assert prepare(1) == (hot, hot_prefix)
    assert prepare(1)[0] is hot
    newest, _ = prepare(1024)
    retained.append(weakref.ref(newest))
    gc.collect()
    assert cold_ref() is None
    assert sum(ref() is not None for ref in retained) == 1024
    assert prepare(1)[0] is hot

    # An evicted input recompiles successfully; an existing caller can keep
    # using its code even after the cache releases ownership.
    rebuilt, rebuilt_prefix = prepare(0)
    traced = collector.InstrumentedFunction(types.FunctionType(rebuilt, {}), rebuilt_prefix)
    assert traced() == 0
    assert collector.InstrumentedFunction(types.FunctionType(hot, {}), hot_prefix)() == 1


def test_source_and_function_preparation_share_compiled_code(tmp_path):
    source = "def kernel(value):\n    return value + 1\n"
    kernel = _source_kernel(tmp_path, source)
    code, prefix = instrument_source(source, "kernel", kernel.__code__.co_filename)
    traced = collector.instrument(kernel)
    assert traced.fn.__code__ is code
    assert traced.prefix == prefix
    assert traced(4) == 5


def test_preparation_cache_eviction_preserves_runtime_bindings(tmp_path):
    source = (
        "global_value = 10\n"
        "def make_kernel(cell):\n"
        "    def kernel(value=1, *, extra=2):\n"
        "        return global_value + cell + value + extra\n"
        "    return kernel\n"
        "kernel = make_kernel(3)\n"
    )
    # Both caches must relinquish old code: evicting only the function-body
    # cache used to leave every compiled body permanently in the source cache.
    source += "".join(f"def filler_{i}():\n    return {i}\n" for i in range(1024))
    kernel = _source_kernel(tmp_path, source)
    first = collector.instrument(kernel)
    compiled_ref = weakref.ref(first.fn.__code__)
    assert first() == 16

    other = kernel.__globals__["make_kernel"](30)
    other_ref = weakref.ref(other)
    other.__defaults__ = (4,)
    other.__kwdefaults__ = {"extra": 5}
    kernel.__globals__["global_value"] = 100
    second = collector.instrument(other)
    assert second.fn.__code__ is first.fn.__code__
    assert second() == 139
    assert first() == 106  # Calls observe globals added after preparation.
    assert kernel.__closure__ is not None
    kernel.__closure__[0].cell_contents = 7
    assert first() == 110  # Cached code still binds the live closure cell.
    assert first.prefix not in first.fn.__globals__
    assert second.prefix not in second.fn.__globals__
    del first, second, other
    gc.collect()
    assert other_ref() is None  # Code caches must never own function contexts.

    for i in range(1024):
        assert collector.instrument(kernel.__globals__[f"filler_{i}"])() == i
    gc.collect()
    assert compiled_ref() is None
    kernel.__defaults__ = (9,)
    kernel.__kwdefaults__ = {"extra": 11}
    assert collector.instrument(kernel)() == kernel() == 127


def test_prepared_body_cache_preserves_source_identity(tmp_path):
    source = "def kernel(a):\n    return a + 1\n"
    first_path = tmp_path / "first"
    second_path = tmp_path / "second"
    first_path.mkdir()
    second_path.mkdir()
    first = _source_kernel(first_path, source)
    second = _source_kernel(second_path, source)
    # CPython compares these code objects equal despite distinct filenames.
    assert first.__code__ == second.__code__
    first_trace = collector.instrument(first)
    second_trace = collector.instrument(second)
    assert first_trace(5) == second_trace(5) == 6
    assert second_trace.fn.__code__.co_filename == second.__code__.co_filename
    # Repeated preparation of the same code object still reuses the result.
    assert collector.instrument(second).fn.__code__ is second_trace.fn.__code__


@pytest.mark.parametrize(
    "site", ["if", "while", "filter", "ternary", "conditional_predicate", "not", "not_predicate", "match"]
)
@pytest.mark.parametrize("operator", ["and", "or"])
def test_predicate_short_circuit_does_not_retest_selected_operand(site, operator):
    class Flip:
        def __init__(self):
            self.calls = 0

        def __bool__(self):
            self.calls += 1
            return (self.calls == 1) == (operator == "or")

    def if_kernel(x):
        if operator == "and":
            if x and False:
                return True
        elif x or True:
            return True
        return False

    def while_kernel(x):
        if operator == "and":
            while x and False:
                return True
        else:
            while x or True:
                return True
        return False

    def filter_kernel(x):
        if operator == "and":
            return bool([i for i in [1] if x and False])
        return bool([i for i in [1] if x or True])

    def ternary_kernel(x):
        if operator == "and":
            return True if x and False else False
        return True if x or True else False

    def conditional_predicate_kernel(x):
        if (x and False) if operator == "and" else (x or True):
            return True
        return False

    def not_predicate_kernel(x):
        if operator == "and":
            if not (x and False):
                return True
        elif not (x or True):
            return True
        return False

    def not_kernel(x):
        if operator == "and":
            return not (x and False)
        return not (x or True)

    def match_kernel(x):
        match operator:
            case "and" if x and False:
                return True
            case "or" if x or True:
                return True
            case _:
                return False

    kernel = {
        "if": if_kernel,
        "while": while_kernel,
        "filter": filter_kernel,
        "ternary": ternary_kernel,
        "conditional_predicate": conditional_predicate_kernel,
        "not_predicate": not_predicate_kernel,
        "not": not_kernel,
        "match": match_kernel,
    }[site]
    native, traced = Flip(), Flip()
    expected = kernel(native)
    assert collector.instrument(kernel)(traced) == expected
    # Value-producing not has a second truth test in native Python; predicate
    # not is compiled directly as control flow and tests the operand once.
    assert traced.calls == native.calls == (2 if site == "not" else 1)


def test_nested_predicate_and_operand_value_contexts_remain_distinct():
    class FalseOnce:
        def __init__(self):
            self.calls = 0

        def __bool__(self):
            self.calls += 1
            return self.calls != 1

    def kernel(x):
        if (x and 1) or False:
            return "wrong"
        return x

    value = FalseOnce()
    assert collector.instrument(kernel)(value) is value
    assert value.calls == 1

    def value_kernel(x):
        return x and 1

    value = FalseOnce()
    assert collector.instrument(value_kernel)(value) is value
    assert value.calls == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
