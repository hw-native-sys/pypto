# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Portability litmus: the collector package is
PTO-agnostic — zero pypto imports, stdlib + typing only."""

import ast
import importlib
import os
import sys

import pytest

_PACKAGE_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "..",
    "..",
    "..",
    "python",
    "pypto",
    "language",
    "tracing",
    "collector",
)


def _module_sources():
    for name in sorted(os.listdir(_PACKAGE_DIR)):
        if name.endswith(".py"):
            yield name, os.path.join(_PACKAGE_DIR, name)


def test_no_pypto_imports():
    """the no-``pypto``-imports grep test."""
    offenders = []
    for name, path in _module_sources():
        with open(path, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                stripped = line.strip()
                if stripped.startswith("import pypto") or stripped.startswith("from pypto"):
                    offenders.append(f"{name}:{lineno}: {stripped}")
    assert not offenders, "collector must be PTO-agnostic (zero pypto imports):\n" + "\n".join(offenders)


def test_import_graph_is_closed():
    """every import resolves to the stdlib or the collector's own
    modules — nothing else."""
    allowed = set(sys.stdlib_module_names) | {"collector"}
    offenders = []
    for name, path in _module_sources():
        tree = ast.parse(open(path, encoding="utf-8").read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] not in allowed:
                        offenders.append(f"{name}: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                # relative imports (level > 0) are intra-package
                if node.level == 0 and node.module and node.module.split(".")[0] not in allowed:
                    offenders.append(f"{name}: {node.module}")
    assert not offenders, "collector imports must stay inside stdlib + collector:\n" + "\n".join(offenders)


def _relocated_copy(tmp_path, name: str):
    """Import a fresh copy of the collector under ``name``: zero pypto
    imports make the copy importable standalone from its new location."""
    import importlib  # noqa: PLC0415 - function-local: the module name is dynamic
    import shutil  # noqa: PLC0415

    target = tmp_path / name
    shutil.copytree(_PACKAGE_DIR, target)
    sys.path.insert(0, str(tmp_path))
    try:
        return importlib.import_module(name), str(target)
    except BaseException:
        sys.path.remove(str(tmp_path))
        raise


def _drop_path(path: str) -> None:
    if path in sys.path:
        sys.path.remove(path)


def test_relocated_copy_runs_corpus(tmp_path):
    """the portability litmus: the **full** behavioral corpus
    passes from a copied package under a different name — zero pypto
    imports make the copy importable standalone (the litmus drives
    every corpus case, not a single kernel)."""
    from _corpus import CASES  # noqa: PLC0415 - the corpus kernels import nothing from the collector

    mod, path = _relocated_copy(tmp_path, "collector_copy")
    try:
        for name, kernel, argsets in CASES:
            for args in argsets:
                assert mod.instrument(kernel)(*args) == kernel(*args), f"corpus case {name!r} failed"
    finally:
        _drop_path(path)


def test_relocated_copy_interprets_the_same_construct_stream(tmp_path):
    """Relocation preserves the interpreted lifecycle, not just results: a
    recording Sema built from the relocated module's own extension surface
    (NullSema/NullFrame subclassing, Frame-created Constructs) drives the
    corpus control-flow kernel and must observe the exact ordered open /
    branch-switch / close event stream for its if, for, and while — the
    ordered event stream, asserted literally, not merely the return value."""
    from _corpus import k_control_flow  # noqa: PLC0415 - the corpus module is local to the suite

    mod, path = _relocated_copy(tmp_path, "collector_copy_events")
    try:
        import importlib  # noqa: PLC0415 - function-local: the module name is dynamic

        mod_interface = importlib.import_module("collector_copy_events.interface")

        class RecordingIf(mod.IfConstruct):
            def __init__(self, guard, log):
                super().__init__(guard)
                self._log = log

            def enter_else(self):
                self._log.append("if:else")
                super().enter_else()

            def close(self):
                self._log.append("if:close")
                return mod.Closed()

        class RecordingFor(mod.ForConstruct):
            def __init__(self, iterable, log):
                super().__init__(iterable)
                self._log = log

            def close(self):
                self._log.append("for:close")
                return mod.Closed()

        class RecordingWhile(mod.WhileConstruct):
            def __init__(self, log):
                super().__init__()
                self._log = log

            def close(self):
                self._log.append("while:close")
                return mod.Closed()

        class RecordingFrame(mod.NullFrame):
            def __init__(self, log):
                self._log = log

            def create_if_construct(self, interpreter, predicate, span=None):
                self._log.append("if:open")
                return RecordingIf(bool(predicate), self._log)

            def create_for_construct(self, interpreter, iterable, span=None):
                self._log.append("for:open")
                return mod_interface.ForOpen(RecordingFor(iterable, self._log), "target")

            def create_while_construct(self, interpreter, predicate_thunk, span=None):
                self._log.append("while:open")
                return RecordingWhile(self._log)

        class RecordingSema(mod.NullSema):
            def __init__(self, log):
                self._log = log

            def begin_frame(self):
                return RecordingFrame(self._log)

        log = []
        result = mod.instrument(k_control_flow, RecordingSema(log))(3)
        assert result == k_control_flow(3)
        # k_control_flow(3): the for runs once over range(3); per iteration one
        # if (the else-switch row runs on both paths — only the else-active
        # guard is branch-conditional); then one while of three iterations.
        assert log == [
            "for:open",
            "if:open",
            "if:else",
            "if:close",
            "if:open",
            "if:else",
            "if:close",
            "if:open",
            "if:else",
            "if:close",
            "for:close",
            "while:open",
            "while:close",
        ]
    finally:
        _drop_path(path)


@pytest.fixture
def host_carry_runtime(tmp_path):
    """Exercise the language adapter's carry query without importing PTO."""
    module, _ = _relocated_copy(tmp_path, "collector_host_carry")
    interface = importlib.import_module("collector_host_carry.interface")
    interpreter = importlib.import_module("collector_host_carry.interpreter")
    staged_value = object()

    class StagedFor(module.ForConstruct):
        def is_staged(self):
            return True

    class ScopeFor(StagedFor):
        def transfer_target_action(self):
            return interpreter.TransferTargetAction.CROSS

    class StagedWhile(module.WhileConstruct):
        def _activate(self, predicate):
            return predicate is staged_value

    class Frame(module.NullFrame):
        def is_staged(self, value):
            return value is staged_value

        def bind(self, runtime, name, value, span=None):
            if self.is_staged(value):
                return module.StagedBinding(value)
            return module.HostBinding()

        def create_for_construct(self, runtime, iterable, span=None):
            if iterable == "loop":
                return interface.ForOpen(StagedFor((0,)), None)
            if iterable == "scope":
                return interface.ForOpen(ScopeFor((0,)), None)
            return None

        def create_while_construct(self, runtime, predicate_thunk, span=None):
            return StagedWhile()

    class Sema(module.NullSema):
        def begin_frame(self):
            return Frame()

    runtime = module.Interpreter(Sema())
    runtime.enter_frame()
    try:
        yield runtime, staged_value
    finally:
        _drop_path(str(tmp_path))
        for name in tuple(sys.modules):
            if name == "collector_host_carry" or name.startswith("collector_host_carry."):
                del sys.modules[name]


@pytest.mark.parametrize("loop_kind", ["for", "while"])
def test_relocated_host_carry_snapshot_excludes_body_scratch(host_carry_runtime, loop_kind):
    runtime, staged_value = host_carry_runtime
    runtime.vars.prior = 0
    runtime.vars.optional = None
    runtime.vars.staged = staged_value
    assert not runtime.host_carried("prior")

    def predicate():
        return staged_value

    if loop_kind == "for":
        assert tuple(runtime.begin_for("loop")) == (0,)
    else:
        assert runtime.eval_bool(predicate)
    runtime.vars.scratch = 1
    assert runtime.host_carried("prior")
    assert runtime.host_carried("optional")
    assert not runtime.host_carried("staged")
    assert not runtime.host_carried("scratch")
    assert not runtime.host_carried("missing")
    if loop_kind == "while":
        assert not runtime.eval_bool(predicate)
        assert not runtime.host_carried("scratch")
    runtime.exit_construct()
    assert not runtime.host_carried("prior")
    runtime.close()


def test_relocated_host_carry_starts_at_lazy_while_activation(host_carry_runtime):
    runtime, staged_value = host_carry_runtime
    predicates = iter((True, staged_value))

    def predicate():
        return next(predicates)

    runtime.vars.prior = 0
    assert runtime.eval_bool(predicate)
    assert not runtime.host_carried("prior")
    runtime.vars.before_activation = 1
    assert runtime.eval_bool(predicate)
    assert runtime.host_carried("before_activation")
    runtime.vars.after_activation = 2
    assert not runtime.eval_bool(predicate)
    assert not runtime.host_carried("after_activation")
    runtime.exit_construct()
    runtime.close()


def test_relocated_host_carry_uses_real_loop_across_scope_and_host_loop(host_carry_runtime):
    runtime, _ = host_carry_runtime
    runtime.vars.prior = 0
    runtime.begin_for("scope")
    assert not runtime.host_carried("prior")
    runtime.exit_construct()
    runtime.begin_for("loop")
    runtime.vars.outer_scratch = 1
    runtime.begin_for("scope")
    runtime.begin_for([0])
    assert runtime.host_carried("prior")
    assert not runtime.host_carried("outer_scratch")
    runtime.begin_for("loop")
    assert runtime.host_carried("outer_scratch")
    runtime.exit_construct()
    assert not runtime.host_carried("outer_scratch")
    runtime.exit_construct()
    runtime.exit_construct()
    runtime.exit_construct()
    assert not runtime.host_carried("prior")
    runtime.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
