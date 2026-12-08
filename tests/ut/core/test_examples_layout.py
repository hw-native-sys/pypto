# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check the topic layout and source conventions for the examples."""

import ast
import keyword
import re
from collections import defaultdict
from pathlib import Path

import pytest

_EXAMPLES = Path(__file__).resolve().parents[3] / "examples"
_TOPICS = ("basics", "kernels", "orchestration", "runtime", "distributed", "a5", "models")
_NUMBERED_SCRIPT = re.compile(r"([0-9]{2})_.*\.py")


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_example_topics_match_documented_layout():
    directories = {path.name for path in _EXAMPLES.iterdir() if path.is_dir() and path.name != "__pycache__"}
    invalid = sorted(name for name in directories if not name.isidentifier() or keyword.iskeyword(name))
    assert not invalid, f"Invalid example package names: {invalid}"
    assert directories == set(_TOPICS)

    docstring = ast.get_docstring(_parse(_EXAMPLES / "__init__.py"))
    assert docstring
    assert tuple(re.findall(r"^\s*(\w+)/", docstring, re.MULTILINE)) == _TOPICS


def test_numbered_example_prefixes_are_unique():
    scripts_by_prefix: dict[tuple[Path, str], list[Path]] = defaultdict(list)
    for path in sorted(_EXAMPLES.rglob("*.py")):
        if match := _NUMBERED_SCRIPT.fullmatch(path.name):
            scripts_by_prefix[path.parent, match[1]].append(path.relative_to(_EXAMPLES))

    duplicates = [", ".join(map(str, paths)) for paths in scripts_by_prefix.values() if len(paths) > 1]
    assert not duplicates, f"Duplicate numeric prefixes: {duplicates}"


def test_example_aliases_cover_numbered_scripts():
    for init in sorted(_EXAMPLES.rglob("__init__.py")):
        for statement in _parse(init).body:
            if isinstance(statement, ast.Assign):
                targets = statement.targets
            elif isinstance(statement, ast.AnnAssign):
                targets = [statement.target]
            else:
                continue

            if not any(isinstance(target, ast.Name) and target.id == "_ALIASES" for target in targets):
                continue

            assert isinstance(statement.value, ast.Dict), f"{init} must define _ALIASES as a mapping"
            aliases = ast.literal_eval(statement.value)
            assert len(aliases) == len(statement.value.keys), f"{init} has duplicate alias names"
            numbered = sorted(
                path.stem for path in init.parent.glob("*.py") if _NUMBERED_SCRIPT.fullmatch(path.name)
            )
            assert sorted(aliases.values()) == numbered, f"{init} aliases must match {numbered} one to one"


def test_example_scripts_have_module_docstrings():
    missing = []
    for path in sorted(_EXAMPLES.rglob("*.py")):
        if path.name != "__init__.py" and not (ast.get_docstring(_parse(path)) or "").strip():
            missing.append(path.relative_to(_EXAMPLES))
    assert not missing, f"Examples missing module docstrings: {missing}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
