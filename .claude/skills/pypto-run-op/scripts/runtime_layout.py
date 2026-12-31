# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check a single Simpler installation before preparing ISA or dispatching a task."""

# Resolve PyPTO and Simpler imports only after selecting the requested runtime layout.
# ruff: noqa: PLC0415

import argparse
import json
import os
import subprocess
import sys
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path


def selected_root(value: Path | None) -> Path | None:
    configured = os.environ.get("RUNTIME_ROOT")
    path = value or (Path(configured) if configured else None)
    if path is None:
        return None
    path = path.expanduser().resolve(strict=True)
    if not path.is_dir():
        raise ValueError(f"Expected a package directory, got {path}")
    return path


def origin(name: str) -> Path:
    spec = find_spec(name)
    if spec is None or not spec.origin:
        raise ImportError(f"Cannot locate {name} with the selected interpreter and PYTHONPATH")
    return Path(spec.origin).resolve(strict=True)


def check_layout(root: Path, selected: Path | None, *, preparing: bool = False) -> dict[str, str]:
    """Check actual import resolution. Do not conceal a shadowed install by changing sys.path."""
    setup = origin("simpler_setup")
    binding = origin("_task_interface")
    package = origin("simpler")
    source = root / "runtime"
    in_tree = setup.parent == source / "simpler_setup"
    base = selected or setup.parent.parent
    if in_tree and (preparing or selected):
        raise RuntimeError("For source builds use --layout source and unset RUNTIME_ROOT")
    if (
        preparing
        and not selected
        and (sys.prefix == sys.base_prefix or not base.is_relative_to(Path(sys.prefix).resolve()))
    ):
        raise RuntimeError(f"Explicitly select the installed package directory {base} with --runtime-root")
    binary_root = source / "python" if in_tree else base
    if (
        setup.parent != base / "simpler_setup"
        or package.parent != binary_root / "simpler"
        or binding.parent != binary_root
    ):
        raise RuntimeError(
            f"Mixed or shadowed runtime. Expected packages in {base}, found {setup}, {package}, {binding}. "
            "Put the selected package directory first on PYTHONPATH and repeat preflight."
        )
    from simpler_setup.environment import PROJECT_ROOT

    assets = PROJECT_ROOT.resolve(strict=True)
    if (in_tree and assets != source) or (not in_tree and not assets.is_relative_to(setup.parent)):
        raise RuntimeError(f"Runtime assets {assets} do not belong to {setup}")
    expected = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD:runtime"], text=True
    ).strip()
    checkout = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    stamp = getattr(import_module("_task_interface"), "__build_commit__", None)
    if not stamp or expected != checkout or stamp != expected:
        raise RuntimeError(
            f"Runtime revision mismatch: gitlink={expected}, source={checkout}, binding={stamp}"
        )
    pin = assets / "simpler.pin"
    if pin.is_file() and f"revision={expected}" not in pin.read_text().splitlines():
        raise RuntimeError(f"Runtime package stamp in {pin} differs from {expected}")
    return dict(
        python=sys.executable,
        setup=str(setup),
        simpler=str(package),
        binding=str(binding),
        assets=str(assets),
        revision=stamp,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pypto", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, help="Expected pip --target directory")
    args = parser.parse_args()
    try:
        print(
            json.dumps(check_layout(args.pypto.resolve(), selected_root(args.runtime_root)), sort_keys=True)
        )
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"Runtime identity check failed: {exc}")
