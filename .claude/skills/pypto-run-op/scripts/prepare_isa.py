# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prepare a missing managed PTO ISA checkout from a local Git source or the official resolver."""

# Resolve PyPTO and Simpler imports only after selecting the requested runtime layout.
# ruff: noqa: PLC0415

import argparse
import os
import subprocess
import sys
from pathlib import Path

from runtime_layout import check_layout, selected_root


def prepare(
    root: Path, layout: str, seed: Path | None, fetch: bool, runtime_root: Path | None = None
) -> None:
    if layout == "source":
        if runtime_root:
            raise ValueError("--runtime-root is for --layout installed only")
        sys.path.insert(0, str(root / "runtime"))
    else:
        selected = selected_root(runtime_root)
        if selected:
            sys.path.insert(0, str(selected))
        check_layout(root, selected, preparing=True)

    from simpler_setup.environment import PROJECT_ROOT
    from simpler_setup.pto_isa import (
        ensure_pto_isa_root,
        get_pto_isa_clone_path,
        prepared_pto_isa_root,
        read_pto_isa_pin,
    )

    if layout == "source" and PROJECT_ROOT.resolve() != root / "runtime":
        raise RuntimeError(f"Wrong source root {PROJECT_ROOT}")
    pin = read_pto_isa_pin(root / "runtime/pto_isa.pin")
    if read_pto_isa_pin() != pin:
        raise RuntimeError(f"{PROJECT_ROOT} does not pin {pin}")
    target = get_pto_isa_clone_path()
    print(f"{layout} target = {target}, pin = {pin}")
    if not target.parent.resolve().is_relative_to(PROJECT_ROOT.resolve()):
        raise RuntimeError(f"Managed ISA parent escapes runtime assets: {target.parent}")
    if not os.path.lexists(target):
        if seed:
            seed = seed.resolve(strict=True)
            head = subprocess.check_output(["git", "-C", str(seed), "rev-parse", "HEAD"], text=True)
            dirty = subprocess.check_output(["git", "-C", str(seed), "status", "--porcelain"])
            if head.strip() != pin or dirty or not (seed / "include").is_dir():
                raise RuntimeError(f"Need a clean PTO ISA source at {pin}, got {seed} at {head.strip()}")
            target.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "clone", "--no-hardlinks", "--no-checkout", str(seed), str(target)], check=True
            )
            subprocess.run(["git", "-C", str(target), "checkout", "--detach", pin], check=True)
        elif fetch:
            ensure_pto_isa_root(verbose=True)
        else:
            raise RuntimeError("Missing checkout. Supply --seed PATH for offline setup or authorize --fetch.")
    print(f"Verified {prepared_pto_isa_root()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pypto", required=True, type=Path)
    parser.add_argument("--layout", required=True, choices=("source", "installed"))
    parser.add_argument(
        "--runtime-root", type=Path, help="Installed package directory (default RUNTIME_ROOT)"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--seed", type=Path, help="Clean local PTO ISA checkout at the pin")
    mode.add_argument("--fetch", action="store_true", help="Allow network preparation of an absent checkout")
    args = parser.parse_args()
    try:
        prepare(args.pypto.resolve(), args.layout, args.seed, args.fetch, args.runtime_root)
    except (ImportError, RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(f"ISA preparation failed: {exc}")
