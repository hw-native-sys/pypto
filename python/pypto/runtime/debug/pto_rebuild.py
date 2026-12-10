# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Re-run ptoas for stale .pto files and splice the new body into kernel cpps.

Invoked from :func:`pypto.runtime.debug.replay.replay` before the
``invalidate_binary_cache`` step, so the freshly-spliced kernel cpp drives
the subsequent cpp -> .so rebuild.

The discriminator between the ``pto -> cpp -> .o`` path and the existing
``cpp -> .o`` path is mtime, evaluated per ``.pto`` independently. When a
metadata sidecar exists, its mtime also invalidates the C++ stamp:

- ``ptoas/<unit>.cpp`` mtime >= ``ptoas/<unit>.pto`` mtime  →  skip ptoas
  rerun for this unit (user only touched the kernel cpp, or nothing).
- otherwise                                                  →  rerun ptoas
  and splice the new body into every matching ``kernels/<core>/<func>.cpp``.

``ptoas/<unit>.cpp`` thus doubles as a per-unit "ptoas build stamp".
The sibling ``<unit>.json`` preserves the synchronization policy and semantic
PTOAS flags for replay. Older artifacts use their Buffer-ID marker or default to event synchronization.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from pypto._environment import env_flag_disabled
from pypto.backend._ptoas_buffer_sync import resolve_buffer_id_flags
from pypto.backend._ptoas_config import PTOAS_BUFFER_ID_SYNC_MARKER, get_ptoas_timeout
from pypto.backend._ptoas_locate import check_ptoas_version as _check_ptoas_version
from pypto.backend._ptoas_locate import find_ptoas_binary as _ptoas_binary
from pypto.backend._ptoas_preprocess import preprocess_ptoas_output as _preprocess_ptoas_body
from pypto.backend._sync_strategy import read_ptoas_metadata, read_sync_metadata

__all__ = ["rebuild_kernel_cpp_from_pto", "PTOAS_BODY_BEGIN", "PTOAS_BODY_END"]

# These literals MUST match the strings written by
# ``pypto.backend.pto_backend._generate_kernel_wrapper`` (the BEGIN sentinel
# is emitted at the header/body join, the END sentinel inside the wrapper
# template). ``tests/ut/backend/test_ptoas_sentinels_match.py`` asserts both
# still appear in that wrapper's source as a drift guard.
PTOAS_BODY_BEGIN = "// --- ptoas-generated code ---"
PTOAS_BODY_END = "// --- Kernel entry point ---"

# Match the ptoas-emitted
# ``AICORE void <name>(...)`` qualifier into ``static __aicore__ void
# <name>(...)``. Capturing the name here lets us discover which kernel cpps
# each .pto feeds without persisting a map at compile time.
_PTOAS_FUNC_DEF_RE = re.compile(r"(?:__global__\s+)?AICORE\s+void\s+(\w+)\s*\(")


def _disabled_via_env() -> bool:
    """Return True when ``PYPTO_REBUILD_FROM_PTO`` opts out of rebuild."""
    return env_flag_disabled(os.environ.get("PYPTO_REBUILD_FROM_PTO"))


# Matches a `pto.alloc_tile` or `pto.alloc_multi_tile` line that carries a physical `addr =` operand.
# Scope the match to allocation lines so an unrelated `addr =` elsewhere in
# the `.pto` cannot select PyPTO-owned allocation / level3.
_ALLOC_TILE_ADDR_RE = re.compile(r"^\s*%\S+\s*=\s*pto\.alloc_(?:multi_)?tile\b.*\baddr\s*=", re.MULTILINE)


def _ptoas_flags(pto_content: str) -> list[str]:
    """Base ptoas flags shared with ``pto_backend._get_ptoas_flags``.

    The ``--pto-level`` is inferred from the ``.pto`` itself: if any
    ``pto.alloc_tile`` / ``pto.alloc_multi_tile`` carries a physical ``addr`` operand, PyPTO owned
    allocation (level3); otherwise the ptoas PlanMemory pass must own it
    (level2). This keeps the rebuild path in sync with whichever
    ``memory_planner`` produced the ``.pto``.

    This fallback serves legacy artifacts without metadata. For new compilations,
    ``_run_ptoas`` restores the saved flags, including the Ascend target flags,
    from the adjacent ``<unit>.json``.
    """
    level = "level3" if _ALLOC_TILE_ADDR_RE.search(pto_content) else "level2"
    buffer_id_sync = PTOAS_BUFFER_ID_SYNC_MARKER in pto_content.splitlines()
    sync = "--enable-bufid_sync" if buffer_id_sync else "--enable-insert-sync"
    return [sync, f"--pto-level={level}"]


def _run_ptoas(ptoas_bin: str, pto_path: Path, out_cpp: Path) -> None:
    """Invoke the ``ptoas`` binary on *pto_path*, writing to *out_cpp*."""
    _check_ptoas_version(ptoas_bin)
    timeout = get_ptoas_timeout()
    pto_content = pto_path.read_text(encoding="utf-8")
    flags = read_sync_metadata(pto_path, _ptoas_flags(pto_content))
    flags = resolve_buffer_id_flags(ptoas_bin, pto_path, flags)
    cmd = [ptoas_bin, str(pto_path), "-o", str(out_cpp), *flags]
    result = subprocess.run(  # noqa: S603 — args are constructed locally, no shell
        cmd,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ptoas rebuild failed for {pto_path.name}: {result.stderr.strip()}")


def _extract_func_names(ptoas_cpp: str) -> list[str]:
    """Return all function names defined in a raw ptoas-emitted cpp."""
    return _PTOAS_FUNC_DEF_RE.findall(ptoas_cpp)


def _find_kernel_cpp(base_dir: Path, func_name: str, unit_dir: str) -> Path | None:
    """Locate the unit's flat or Group-scoped wrapper under *base_dir*.

    *base_dir* is the directory holding the ``kernels/`` tree — the build root
    for a single-chip / L2 build, or a per-rank ``next_levels/{rank}/`` sub-build
    for an L3 program.
    """
    for core in ("aic", "aiv"):
        candidate = base_dir / "kernels" / core / unit_dir / f"{func_name}.cpp"
        if candidate.is_file():
            return candidate
    return None


def _splice_body(target: Path, new_body: str) -> None:
    """Replace the section between BEGIN/END sentinels in *target*.

    Header (above BEGIN) and wrapper (END onwards, including ``kernel_entry``)
    are kept byte-for-byte. Only the ptoas-generated body in the middle is
    swapped out.
    """
    text = target.read_text()
    begin = text.find(PTOAS_BODY_BEGIN)
    end = text.find(PTOAS_BODY_END)
    if begin == -1 or end == -1 or end <= begin:
        raise RuntimeError(
            f"{target}: cannot splice — missing or out-of-order ptoas sentinels. "
            f"This build_output predates the .pto rebuild feature; recompile via "
            f"ir.compile() to refresh."
        )
    head = text[: begin + len(PTOAS_BODY_BEGIN)]
    tail = text[end:]
    target.write_text(f"{head}\n{new_body}\n{tail}")


def _rebuild_one_dir(scan_dir: Path, rel_root: Path, ptoas_bin: str) -> list[str]:
    """Re-run ptoas for stale ``.pto`` under ``scan_dir/ptoas`` and splice cpps.

    Per ``.pto`` in ``scan_dir/ptoas``: if its sibling ``ptoas/<unit>.cpp`` is
    older than the ``.pto`` (or missing), rerun ``ptoas`` and splice the new
    preprocessed body into every matching ``scan_dir/kernels/<core>/<func>.cpp``.

    Paths printed and returned are relative to *rel_root* (the build root), so a
    per-rank sub-build under ``next_levels/{rank}/`` surfaces as
    ``next_levels/{rank}/kernels/...`` rather than a bare ``kernels/...``.
    """
    ptoas_dir = scan_dir / "ptoas"
    if not ptoas_dir.is_dir():
        return []

    touched: list[str] = []
    for pto_path in sorted(ptoas_dir.glob("*.pto")):
        unit_name = pto_path.stem
        out_cpp = ptoas_dir / f"{unit_name}.cpp"

        pto_content = pto_path.read_text(encoding="utf-8")
        # Full VPTO units emit binary objects. Only EmitC units have C++ wrappers to splice.
        if 'pto.backend = "vpto"' in pto_content.partition("\n")[0]:
            continue
        source_mtime = pto_path.stat().st_mtime
        metadata_path = pto_path.with_suffix(".json")
        _, group_scoped = read_ptoas_metadata(pto_path, _ptoas_flags(pto_content))
        if metadata_path.exists():
            # Validate even when the PTO is unchanged: corrupt metadata must
            # never be hidden by a fresh C++ build stamp. Metadata edits also
            # invalidate that stamp.
            source_mtime = max(source_mtime, metadata_path.stat().st_mtime)

        if out_cpp.exists() and out_cpp.stat().st_mtime >= source_mtime:
            continue

        print(f"[pto->cpp] regenerating from {pto_path.relative_to(rel_root)}")
        _run_ptoas(ptoas_bin, pto_path, out_cpp)
        raw_cpp = out_cpp.read_text()
        new_body = _preprocess_ptoas_body(raw_cpp)

        names = _extract_func_names(raw_cpp)
        # A standalone unit can also define imported peers. Only its entry
        # owns a wrapper. A Group's name is distinct from every member name.
        for func_name in [unit_name] if unit_name in names else names:
            target = _find_kernel_cpp(scan_dir, func_name, unit_name if group_scoped else "")
            if target is None:
                continue  # ptoas may emit helpers that are not exported kernels
            _splice_body(target, new_body)
            rel = str(target.relative_to(rel_root))
            print(f"[pto->cpp]   spliced -> {rel}")
            touched.append(rel)

    return touched


def rebuild_kernel_cpp_from_pto(work_dir: Path | str) -> list[str]:
    """Re-run ptoas for any ``.pto`` newer than its derived kernel cpp(s).

    Per ``.pto``: if its sibling ``ptoas/<unit>.cpp`` is older than the
    ``.pto`` (or missing), rerun ``ptoas`` and splice the new preprocessed
    body into every matching ``kernels/<core>/<func>.cpp``. Other .pto
    files in the same directory are untouched.

    Handles both layouts: a single-chip / L2 build keeps ``ptoas/`` and
    ``kernels/`` at the root; an L3 distributed build puts one complete
    sub-build per rank under ``next_levels/{rank}/``. Both the root and every
    ``next_levels/{rank}/`` are scanned.

    Returns the list of touched cpp paths (relative to *work_dir*, so per-rank
    paths read ``next_levels/{rank}/kernels/...``) for logging. No-op (returns
    ``[]``) when no ``ptoas/`` stage exists anywhere, when the ptoas binary
    cannot be found, or when ``PYPTO_REBUILD_FROM_PTO=0``.

    Prints stage status to stdout so users running ``debug/run.py`` see
    which mode is taken (``pto -> cpp`` vs ``cpp -> .o``) without needing
    to enable verbose logging.
    """
    work_dir = Path(work_dir)
    if _disabled_via_env():
        print("[pto->cpp] skipped (PYPTO_REBUILD_FROM_PTO=0)")
        return []

    # Collect every dir that holds a ``ptoas/`` stage: the build root
    # (single-chip / L2) plus each per-rank sub-build under next_levels/ (L3).
    scan_dirs: list[Path] = [work_dir]
    next_levels = work_dir / "next_levels"
    if next_levels.is_dir():
        scan_dirs += [d for d in sorted(next_levels.iterdir()) if d.is_dir()]
    scan_dirs = [d for d in scan_dirs if (d / "ptoas").is_dir()]
    if not scan_dirs:
        return []

    ptoas_bin = _ptoas_binary()
    if ptoas_bin is None:
        print("[pto->cpp] skipped: ptoas binary not found (set PTOAS_ROOT or PATH)")
        return []

    touched: list[str] = []
    for scan_dir in scan_dirs:
        touched += _rebuild_one_dir(scan_dir, work_dir, ptoas_bin)

    if not touched:
        print("[pto->cpp] no .pto changes detected")
    else:
        print(f"[pto->cpp] updated {len(touched)} kernel cpp(s)")
    return touched
