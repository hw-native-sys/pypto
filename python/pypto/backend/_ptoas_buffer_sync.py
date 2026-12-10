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

from ._ptoas_config import get_ptoas_timeout

_BUFID = "--enable-bufid_sync"

# A load followed by a store shares one physical UB tile. The affected
# allocator inserts static ID 0 inside each dynamic pair. The control
# dependency matters: a token-only function cannot distinguish the two builds.
_DYNAMIC_PROBE = """!view = !pto.partition_tensor_view<1x64xf32>
module {
  func.func @probe(%src: !view, %dst: !view, %id: index) {
    %tile = pto.alloc_tile : !pto.tile_buf<vec, 1x64xf32>
    pto.get_buf_dyn "TLOAD", %id, 0
    pto.tload ins(%src : !view) outs(%tile : !pto.tile_buf<vec, 1x64xf32>)
    pto.rls_buf_dyn "TLOAD", %id, 0
    pto.get_buf_dyn "TSTORE_VEC", %id, 0
    pto.tstore ins(%tile : !pto.tile_buf<vec, 1x64xf32>) outs(%dst : !view)
    pto.rls_buf_dyn "TSTORE_VEC", %id, 0
    return
  }
}"""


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
        raise RuntimeError(f"PTOAS could not establish manual Buffer-ID ownership: {result.stderr.strip()}")
    return result.stdout


def _function_tokens(canonical_ir: str) -> list[set[str]]:
    """Collect manual tokens and check FIFO release ordering in each BUFID function."""
    sections = re.split(r"(?m)^[ \t]*func\.func\b([^\n]*)\n", canonical_ir)
    owners: list[set[str]] = []
    for header, body in zip(sections[1::2], sections[2::2]):
        if not header.rstrip().endswith("{"):
            continue
        tokens = set(re.findall(r"(?m)^[ \t]*pto\.((?:get|rls)_buf(?:_dyn)?)(?=\[|\s)", body))
        # The VF release adapter needs PTOAS to order outstanding stores before TFREE.
        # A manual caller owns its IDs even if another function still runs the allocator.
        if tokens and re.search(r"(?m)^[ \t]*func\.call @__pypto_c2v_release_\d+\(", body):
            raise ValueError(
                "VF C2V capture with manual buffer tokens requires "
                "sync_strategy=passes.AutoSyncStrategy.EVENT on this compilation unit and "
                "ptoas_buffer_id_sync=False on both peers so PTOAS can order the FIFO release"
            )
        owners.append(tokens)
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
    owners = _function_tokens(canonical)
    if not any(owners):
        return flags
    # Removing the flag also removes the assembler's A5 target check. Resolve
    # the effective module target (including the default) before opting out.
    module = next((line for line in canonical.splitlines() if line.startswith("module ")), "")
    if 'pto.target_arch = "a5"' not in module or 'pto.backend = "emitc"' not in module:
        raise ValueError("ptoas_buffer_id_sync requires A5 PTO code generation with the EmitC backend")
    if all(owners):
        return manual_flags
    # In a mixed module the peer that has no manual tokens still needs the
    # allocator. Even older PTOAS skips a function containing a static token.
    if any(ops and all(op.endswith("_dyn") for op in ops) for ops in owners):
        probe = _emit_ir(binary, _DYNAMIC_PROBE, ["--pto-arch=a5", "--pto-level=level2", _BUFID])
        if _function_tokens(probe) != [{"get_buf_dyn", "rls_buf_dyn"}]:
            raise ValueError(
                "ptoas_buffer_id_sync: this PTOAS cannot skip a function with only dynamic manual "
                "Buffer-IDs while allocating IDs for its peer. Use a PTOAS with dynamic manual-token "
                "detection, or recompile this unit with sync_strategy=passes.AutoSyncStrategy.EVENT and "
                "ptoas_buffer_id_sync=False on both peers."
            )
    return flags
