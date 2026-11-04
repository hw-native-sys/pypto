# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Shared fixtures for collector unit tests."""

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


def _relocated_copy(tmp_path, name: str):
    target = tmp_path / name
    import shutil  # noqa: PLC0415 - function-local: the module name is dynamic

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
