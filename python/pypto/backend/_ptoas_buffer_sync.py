# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Select safe A5 Buffer-ID insertion flags for both compilation and edited PTO replay."""

import re
import subprocess
from pathlib import Path

from ._ptoas_config import format_ptoas_diagnostic, get_ptoas_timeout

_BUFID = "--enable-bufid_sync"
_PRIVATE_ADAPTER = re.compile(r"\s*private\s+@__pypto_(?:vf_[\w.$-]+_tile_adapter|simt_[\w.$-]+_adapter)\(")


def _emit_ir(binary: str, source: str, flags: list[str]) -> str:
    result = subprocess.run(
        [binary, "-", "--emit-pto-ir", "-o", "-", *flags],
        input=source,
        capture_output=True,
        text=True,
        timeout=get_ptoas_timeout(),
        check=False,
    )
    if result.returncode != 0:
        detail = format_ptoas_diagnostic(result.stderr.strip() or result.stdout.strip())
        raise RuntimeError(f"PTOAS could not establish manual Buffer-ID ownership: {detail}")
    return result.stdout


def _manual_owners(canonical_ir: str) -> list[bool]:
    """Collect manual tokens and check FIFO release ordering in each BUFID function."""
    sections = re.split(r"(?m)^[ \t]*func\.func\b([^\n]*)\n", canonical_ir)
    owners: list[bool] = []
    for header, body in zip(sections[1::2], sections[2::2]):
        if not header.rstrip().endswith("{"):
            continue
        manual = re.search(r"(?m)^[ \t]*pto\.(?:get|rls)_buf(?:_dyn)?(?=\[|\s)", body) is not None
        # The VF release adapter needs PTOAS to order outstanding stores before TFREE.
        if manual and re.search(r"(?m)^[ \t]*func\.call @__pypto_c2v_release_\d+\(", body):
            raise ValueError(
                "VF C2V capture with manual buffer tokens requires "
                "sync_strategy=passes.AutoSyncStrategy.EVENT and ptoas_buffer_id_sync=False on both peers "
                "so PTOAS can order the FIFO release"
            )
        # VF and SIMT adapters forward the caller's captures. Their effects
        # belong to the call site, so they have no independent BUFID policy.
        # Keep real private peers and any manual tokens added during replay.
        if not manual and _PRIVATE_ADAPTER.match(header) and 'pto.ptodsl.subkernel_helper = "simd"' in header:
            continue
        owners.append(manual)
    return owners


def resolve_buffer_id_flags(binary: str, path: str | Path, flags: list[str]) -> list[str]:
    """Resolve a module-wide BUFID request against its current function bodies."""
    if _BUFID not in flags:
        return flags
    source = Path(path).read_text(encoding="utf-8")
    # Generic MLIR allows comments after quoted op names and hex escapes
    # inside them. Leave ambiguous text (including source locations) to PTOAS.
    if "pto.get_buf" not in source and "pto.rls_buf" not in source and "\\" not in source:
        return flags

    manual_flags = [flag for flag in flags if flag != _BUFID]
    # Preserve the target and memory-planning level, but keep the preflight
    # out of the user-requested pass dumps.
    inspect_flags = [flag for flag in manual_flags if not flag.startswith("--mlir-print-ir-")]
    canonical = _emit_ir(binary, source, inspect_flags)
    owners = _manual_owners(canonical)
    if not any(owners):
        return flags
    # Removing the flag also removes the assembler's A5 target check. Resolve
    # the effective module target (including the default) before opting out.
    module = next((line for line in canonical.splitlines() if line.startswith("module ")), "")
    if 'pto.target_arch = "a5"' not in module or 'pto.backend = "emitc"' not in module:
        raise ValueError("ptoas_buffer_id_sync requires A5 PTO code generation with the EmitC backend")
    if not all(owners):
        # PTOAS 0.85 rejects the flag for the entire module if any function
        # uses manual tokens. Removing it would leave automatic peers unsynchronized.
        raise ValueError(
            "ptoas_buffer_id_sync cannot mix manual and automatic Buffer-IDs in one module. "
            "Use one policy for all functions, or recompile with sync_strategy=passes.AutoSyncStrategy.EVENT "
            "and ptoas_buffer_id_sync=False on both peers."
        )
    return manual_flags
