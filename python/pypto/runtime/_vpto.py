# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build contract for separately compiled A5 VPTO helpers."""

import re
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from . import _device_image

PTOAS_FLAGS = (
    "--pto-arch=a5",
    "--pto-backend=vpto",
    "--vmi-fastmath=false",
)
# Tile operations can leave out-of-line functions before kernel_entry in the
# caller object. Separate their sections so the linker can put the entry first;
# the persistent loader starts at byte zero of the final .text payload.
CALLER_FLAGS = ("-ffunction-sections",)
LINK_SYMBOL_ORDER = ("kernel_entry",)

LLVM_IR_FLAG = "--emit-vpto-llvm-ir"
DEVICE_OBJECT_FLAG = "--emit-vpto-device-object"
# Inline-assembly SIMT entries also require PTOAS's launch-size check and
# deterministic scheduling. Ordinary register helpers use PTOAS's defaults.
SIMT_OBJECT_FLAGS = (
    "--vpto-fix-vfsimt-size=auto",
    "--bisheng-vec-misched=on",
)

# Intrinsic-only SIMT helpers still compile their exported LLVM with Bisheng.
DEVICE_FLAGS = (
    "--cce-aicore-arch=dav-c310-vec",
    "--cce-aicore-only",
    "-O2",
    "--cce-generic-addrspace=off",
    "-cce-bitcode-is-aicore",
    "-Wno-override-module",
    "-dc",
    "--cce-long-scbz=true",
    "-mllvm",
    "-cce-dyn-kernel-stack-size=true",
)
# Generated VF source comments carry compile policy into artifact replay.
# Only marked A5 RegScope helpers receive the zero-VF-stack Bisheng guard.
REG_SPILL_DENY_MARKER = "// pypto.reg_spill: deny"
LLVM_REG_SPILL_DENY_MARKER = "; pypto.reg_spill: deny"
REG_SPILL_GUARD_FLAG = "--cce-disable-vf-stack-reserved-ubuf"

REG_AUTO_SYNC_PREFIX = "// pypto.reg_auto_sync:"


def device_object_aliases(data: bytes) -> tuple[str, ...]:
    """Expose logical names for native AIV functions emitted with a CANN ABI suffix."""
    exports = _device_image.device_object_exports(data)
    variants: dict[str, list[str]] = {}
    for symbol in sorted(exports):
        for suffix in (".vector", "_mix_aiv"):
            if symbol.endswith(suffix):
                variants.setdefault(symbol.removesuffix(suffix), []).append(symbol)
                break
    # An existing logical symbol takes precedence. Leave ambiguous references
    # for the final device link, which also sees the caller and other helpers.
    return tuple(
        f"--defsym={name}={symbols[0]}"
        for name, symbols in variants.items()
        if name and name not in exports and len(symbols) == 1
    )


def snapshot_sources(sources: tuple[str, ...]) -> tuple[str, ...]:
    """Capture helper contents for one cache lookup or compilation."""
    return tuple(Path(source).read_text() for source in sources)


def ptoas_flags_for_source(source_text: str, *, emit_llvm: bool = False) -> tuple[str, ...]:
    """Select the helper's synchronization policy and output mode.

    Reserved markers must be exact standalone comments in the file header.
    Reject misplaced or malformed markers rather than silently compiling a
    manual helper with a different synchronization policy.
    """
    markers: list[str] = []
    in_header = True
    for line in source_text.splitlines():
        if "pypto.reg_auto_sync" in line:
            if not in_header or line not in (REG_AUTO_SYNC_PREFIX + " true", REG_AUTO_SYNC_PREFIX + " false"):
                raise ValueError("Invalid pypto.reg_auto_sync header marker")
            markers.append(line)
        if line.strip() and not line.lstrip().startswith("//"):
            in_header = False
    if len(markers) > 1:
        raise ValueError("Duplicate pypto.reg_auto_sync header markers")
    # Match the actual PTO entry attribute, not user function names, comments
    # or string attributes that happen to mention the same spelling.
    code_tokens = re.sub(
        r'"(?:[^"\\]|\\.)*"|//[^\n]*|/\*.*?\*/',
        lambda token: "pto.simt_entry" if token[0] == '"pto.simt_entry"' else " ",
        source_text,
        flags=re.DOTALL,
    )
    simt = re.search(r"[{,]\s*pto\.simt_entry\s*(?=[},=])", code_tokens)
    if markers and simt:
        raise ValueError("pypto.reg_auto_sync is not valid for SIMT helpers")
    enabled = not markers or markers[0].endswith(" true")
    mode = LLVM_IR_FLAG if simt or emit_llvm else DEVICE_OBJECT_FLAG
    return (*PTOAS_FLAGS, mode, f"--enable-vecscope-mem-bar={str(enabled).lower()}")


def prepare_llvm_for_bisheng(text: str) -> str:
    """Drop newer memory-effect annotations, as PTOAS object emission does.

    LLVM text export retains LLVM 19's memory(...) attribute, which CANN
    Bisheng cannot parse. Removing an optimization annotation is conservative;
    preserve instructions, other attributes and quoted attribute values.
    """

    empty_groups: set[str] = set()

    def clean_group(group: re.Match[str]) -> str:
        body = re.sub(
            r'"(?:[^"\\]|\\.)*"|\bmemory\([^()\n]*\) *',
            lambda token: token[0] if token[0].startswith('"') else "",
            group["body"],
        )
        if not body.strip():
            empty_groups.add(group["number"])
            return ""
        return f"attributes #{group['number']} = {{{body}}}"

    text = re.sub(
        r"^attributes #(?P<number>[0-9]+) = \{(?P<body>[^\n]*)\}$",
        clean_group,
        text,
        flags=re.MULTILINE,
    )
    # LLVM rejects empty groups. Remove references only after collecting every
    # empty group, since declarations and call sites usually precede definitions.
    # Quoted names/strings and comments are not attribute-group references.
    if empty_groups:
        text = re.sub(
            r'"(?:[^"\\]|\\.)*"|;[^\n]*|#(?P<number>[0-9]+)\b',
            lambda token: "" if token["number"] in empty_groups else token[0],
            text,
        )
    return text


def device_callable_llvm(text: str, symbol: str, *, scalar_access: bool = False) -> str:
    """Give the VPTO entry a device-function ABI for the Simpler wrapper.

    A launch entry obtains its arguments from PARA_BASE and terminates the core
    with END. Bisheng emits the regular register-call ABI and RET when these two
    launch annotations are absent. Preserve all other function annotations,
    notably those on vector threads.
    """
    annotations = re.search(r"^!hivm\.annotations = !\{([^}]+)\}$", text, re.MULTILINE)
    tags = dict(
        re.findall(
            rf'^(!\d+) = !\{{ptr @{re.escape(symbol)}, !"(kernel|kernel_with_simd)", i32 1\}}$',
            text,
            re.MULTILINE,
        )
    )
    if not annotations or "kernel" not in tags.values():
        raise ValueError(f"PTOAS LLVM does not contain the launch annotation for {symbol}")
    refs = [ref.strip() for ref in annotations[1].split(",")]
    if not tags.keys() <= set(refs):
        raise ValueError(f"Unreferenced PTOAS launch annotation for {symbol}")
    kept = ", ".join(ref for ref in refs if ref not in tags)
    text = text[: annotations.start(1)] + kept + text[annotations.end(1) :]
    if scalar_access:
        # A leaf containing only LD_DEV or ST_DEV never consumes the launch
        # entry's vector conversion mode. Preserve the caller's live CTRL[60].
        # Removing the void write keeps LLVM's numbered SSA values intact.
        text, writes = re.subn(
            r"^  call void @llvm\.hivm\.SET\.CTRL\(i64 %\d+\)\n", "", text, flags=re.MULTILINE
        )
        if writes != 1:
            raise ValueError(f"Unexpected PTOAS scalar access CTRL prologue for {symbol}")
    return prepare_llvm_for_bisheng(text)


def source_paths(value: object) -> tuple[str, ...]:
    """Validate config metadata without requiring the compiler or native SDK."""
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise ValueError("vpto_sources must be a list of VPTO source paths")
    paths: list[str] = []
    for path in cast(Sequence[object], value):
        if not isinstance(path, (str, Path)) or Path(path).suffix not in (".pto", ".ll"):
            raise ValueError(f"vpto_sources requires .pto or .ll files, got {path!r}")
        paths.append(str(path))
    if len(paths) != len(set(paths)):
        raise ValueError("vpto_sources contains duplicate paths")
    return tuple(paths)


def native_device_flags(core_type: str, source: str) -> tuple[str, ...]:
    arch = "dav-c310-cube" if core_type == "aic" else "dav-c310-vec"
    spill = (REG_SPILL_GUARD_FLAG,) if source.startswith(LLVM_REG_SPILL_DENY_MARKER + "\n") else ()
    return (f"--cce-aicore-arch={arch}", *DEVICE_FLAGS[1:], *spill)


def validate_target(platform: str, core_type: str, sources: tuple[str, ...] = ()) -> None:
    """LLVM device functions can link on either core. VF/SIMT PTO requires AIV."""
    if sources and all(Path(path).suffix == ".ll" for path in sources):
        if platform != "a5" or core_type not in ("aic", "aiv"):
            raise ValueError(f"A native VPTO kernel requires A5 AIC/AIV, got {platform}/{core_type}")
    elif platform != "a5" or core_type != "aiv":
        raise ValueError(
            f"VPTO helpers require platform='a5' and core_type='aiv', got {platform!r}/{core_type!r}. "
            "The a5sim platform is CPU simulation and cannot execute VPTO device objects."
        )


def validate_device_image(data: bytes) -> None:
    """Reject linked images whose dependencies would be lost by .text extraction.

    The persistent loader starts at byte zero and retains no ELF sections or
    relocation metadata. This structural check does not prove arbitrary code
    position-independent; helper authors must still obey the device-call ABI.
    """
    _device_image.validate_device_image(data)
