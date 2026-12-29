# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Internal device-binary records and read-only callable reconstruction."""

import hashlib
import importlib
import json
import shutil
import stat
from collections.abc import Callable
from functools import cache, partial
from glob import escape
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import Any, cast

from pypto.jit._artifact_manifest import (
    ArtifactSpec,
    ArtifactState,
    BuildKind,
    _unique_object,
    encode_manifest,
)

BINARY_MANIFEST = "binary_manifest.json"
# Schema 2 certifies that hardware kernel entries were checked before .text extraction.
# Schema 3 (Simpler #3262) rejects all schema-2 manifests and requires a rebuild.
# The retired A5 HOST_BUILD_GRAPH_EXPERIMENTAL option recorded "host_build_graph"
# for the original scheduler. After #3262, that same name identifies the former
# "percounter" implementation, so the runtime name alone cannot identify the ABI.
# Schema 4 retains hardware ELFs, including .text alignment, in each kernel record.
# Schema 5 requires a rebuild after Simpler #3848 removed the URMA workspace slot.
# Older A2/A3 TMR kernels using BYPASS still read GlobalContext.l2_cache_offset at its previous offset.
_BINARY_SCHEMA = 5
_DIRECTIONS = {"SCALAR", "IN", "OUT", "INOUT"}


def _relative_file(root: Path, value: Any) -> Path:
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ValueError(f"Invalid prebuilt relative file: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or str(path) != value or any(p in (".", "..") for p in path.parts):
        raise ValueError(f"Invalid prebuilt relative file: {value!r}")
    target = root / value
    parents = [root]
    for part in path.parts[:-1]:
        parents.append(parents[-1] / part)
    for parent in parents:
        if not stat.S_ISDIR(parent.lstat().st_mode):
            raise ValueError(f"Prebuilt ancestor must be a real directory: {parent}")
    if not stat.S_ISREG(target.lstat().st_mode):
        raise ValueError(f"Prebuilt payload must be a regular file: {target}")
    return target


def _signature(value: Any) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"Invalid prebuilt signature: {value!r}")
    items = cast("list[Any]", value)
    if any(type(v) is not str or v not in _DIRECTIONS for v in items):
        raise ValueError(f"Invalid prebuilt signature: {value!r}")
    return cast("list[str]", items)


def _encode_signature(value: Any) -> list[str]:
    return _signature([v if isinstance(v, str) else v.name for v in value])


def _save_bytes(root: Path, name: str, data: bytes) -> dict[str, Any]:
    if not data:
        raise ValueError(f"Empty prebuilt binary: {name}")
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"path": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _needs_sdma_layout(runtime_config: dict[str, Any], kernels: list[dict[str, Any]]) -> bool:
    # Generated kernels declare workspace use per chip. The compiler cannot
    # inspect external kernels, which may embed the same offsets.
    # Standalone legacy exports with no provenance must also prove compatibility.
    return bool(runtime_config.get("enable_sdma")) or any(k.get("external", True) for k in kernels)


def _dispatch_header_digest(platform: str, runtime_name: str, needs_sdma: bool = False) -> str | None:
    """Identify dispatch ABIs even for unstamped wheels and off-pin checkouts."""
    headers: tuple[str, ...] = ()
    if runtime_name == "host_build_graph":
        # Simpler #3660 requires framework_check_orch_abi and a matching OrchOps
        # table on every HBG backend. Older manifests have a null digest.
        headers = ("src/common/host_build_graph/host/orch_ops.h",)
    elif platform in ("a2a3", "a2a3sim") and runtime_name == "tensormap_and_ringbuffer":
        # The workspace count sizes an array before l2_cache_offset in
        # GlobalContext, so both headers define the offset.
        headers = (
            "src/common/platform/include/common/dma_workspace.h",
            "src/a2a3/runtime/tensormap_and_ringbuffer/common/intrinsic.h",
        )

    # Simpler #3949 moved A5 SDMA queues to a per-AIV layout. Only kernels
    # that can consume this workspace depend on the compiled PTO-ISA offsets.
    check_pin = (
        needs_sdma and platform == "a5" and runtime_name in ("tensormap_and_ringbuffer", "host_build_graph")
    )
    if not headers and not check_pin:
        return None

    # Locate the same packaged headers as KernelCompiler without importing
    # the compiler on a READY hit.
    from pypto.jit._toolchain import _simpler_roots_from_package  # noqa: PLC0415

    _, root = _simpler_roots_from_package()
    if root is None:
        raise ValueError(f"Cannot locate Simpler dispatch headers for {runtime_name}")
    digest = hashlib.sha256()
    for header in headers:
        digest.update(hashlib.sha256((root / header).read_bytes()).digest())
    if check_pin:
        # Match the SDK's normalized revision even across LF/CRLF checkouts.
        pin = importlib.import_module("simpler_setup.pto_isa").read_pto_isa_pin(root / "pto_isa.pin")
        # Keep digests written from the SDK's canonical one-line pin compatible.
        digest.update(hashlib.sha256((pin + "\n").encode("ascii")).digest())
    return digest.hexdigest()


def write_chip_binaries(
    directory: Path,
    platform: str,
    orchestration: dict[str, Any],
    kernels: list[tuple[dict[str, Any], bytes]],
    orchestration_binary: bytes,
    runtime_name: str,
    runtime_config: dict[str, Any],
    *,
    ccu_modules: list[bytes] | None = None,
) -> None:
    """Record final device bytes in a private build, after successful compilation."""
    # Keep every registration while storing identical immutable bytes once.
    binaries: dict[bytes, dict[str, Any]] = {}
    kernel_records: list[dict[str, Any]] = []
    for kernel, binary in kernels:
        binary_record = binaries.get(binary)
        if binary_record is None:
            binary_record = _save_bytes(directory, f"prebuilt/kernel_{len(binaries)}.bin", binary)
            binaries[binary] = binary_record
        entry = {
            "func_id": kernel["func_id"],
            "name": kernel.get("name", str(kernel["func_id"])),
            "signature": _encode_signature(kernel.get("signature", [])),
            "binary": binary_record,
        }
        if platform == "a5":
            # Standalone binaries may lack the packaged kernel_config.json.
            entry["external"] = bool(kernel.get("external"))
        policy = kernel.get("binary_policy", "ordinary")
        if policy != "ordinary":
            entry["binary_policy"] = policy
        kernel_records.append(entry)
    record = {
        "schema": _BINARY_SCHEMA,
        "platform": platform,
        "runtime_name": runtime_name,
        "dispatch_header_digest": _dispatch_header_digest(
            platform, runtime_name, _needs_sdma_layout(runtime_config, kernel_records)
        ),
        "runtime_config": runtime_config,
        "orchestration": {
            "function_name": orchestration["function_name"],
            "display_name": Path(orchestration["source"]).stem,
            "signature": _encode_signature(orchestration.get("signature", [])),
            "binary": _save_bytes(directory, "prebuilt/orchestration.bin", orchestration_binary),
        },
        "kernels": kernel_records,
    }
    if ccu_modules:
        record["ccu_modules"] = [
            _save_bytes(directory, f"prebuilt/ccu_{index}.so", binary)
            for index, binary in enumerate(ccu_modules)
        ]
    (directory / BINARY_MANIFEST).write_bytes(encode_manifest(record))


def chip_directories(directory: Path, kind: BuildKind) -> dict[str, Path]:
    """Enumerate all supported chip sub-builds without executing configuration."""
    if kind is BuildKind.SINGLE_CHIP:
        if not (directory / "kernel_config.py").is_file():
            raise ValueError(f"Single-chip artifact lacks kernel_config.py: {directory}")
        return {".": directory}
    children = directory / "next_levels"
    result: dict[str, Path] = {}
    for child in sorted(children.iterdir()):
        # Match ordinary distributed replay: auxiliary directories are not chips.
        # The generated spec declares required configurations; the store catches
        # missing declared children before promotion. READY also checks its chip list.
        if not child.is_dir() or not (child / "kernel_config.py").is_file():
            continue
        result[child.name] = child
    if not result:
        raise ValueError(f"Distributed artifact has no chip builds: {children}")
    return result


def prepare_prebuilt(directory: Path, platform: str, kind: BuildKind) -> None:
    """Finish every chip binary without constructing a device or executing kernels."""
    from .device_runner import _compile_and_assemble  # noqa: PLC0415

    chips = chip_directories(directory, kind)
    for chip in chips.values():
        _compile_and_assemble(chip, platform, save_prebuilt=True)
        # The compiler's lock has been released. READY only consumes prebuilt
        # bytes; legacy caches, lock files and intermediate binaries are dead data.
        _prune_build_outputs(chip)
    if kind is BuildKind.DISTRIBUTED:
        record = {"schema": _BINARY_SCHEMA, "platform": platform, "chips": list(chips)}
        (directory / BINARY_MANIFEST).write_bytes(encode_manifest(record))
    # Verify completeness before the caller is allowed to publish READY.
    read_prebuilt(directory, platform, kind)


def _build_outputs(config: ModuleType) -> set[Path]:
    """Identify compiler sidecars, preserving every configured source file."""
    entries = [*config.KERNELS, config.ORCHESTRATION]
    sources = {Path(entry["source"]) for entry in entries}
    sidecars = {
        Path(entry["source"]).with_suffix(suffix)
        for entry in entries
        if not entry.get("external", False)
        for suffix in (".o", ".so")
    }
    # Generated raw outputs include the 24-hex code digest. Match only that
    # compiler-owned naming contract, including stale digests inherited from
    # GENERATED. Configured inputs always win over an output-shaped filename.
    digest_pattern = "[0-9a-f]" * 24
    for kernel in config.KERNELS:
        if kernel.get("external") or kernel.get("builtin"):
            continue
        source = Path(kernel["source"])
        for suffix in (".o", ".so"):
            sidecars.update(source.parent.glob(f"{escape(source.stem)}_{digest_pattern}{suffix}"))
            sidecars.update(source.parent.glob(f"{escape(source.stem)}_options_{digest_pattern}{suffix}"))
            sidecars.update(
                source.parent.glob(f"{escape(source.stem)}_{digest_pattern}_options_{digest_pattern}{suffix}")
            )
    return sidecars - sources


def _prune_build_outputs(chip: Path) -> None:
    """Remove only private compiler outputs, never arbitrary extern inputs."""
    from ._artifact_sources import read_kernel_config  # noqa: PLC0415

    outputs = _build_outputs(read_kernel_config(chip / "kernel_config.py"))
    cache = chip / "cache"
    if cache.exists():
        shutil.rmtree(cache)
    for path in outputs:
        if not path.is_relative_to(chip):
            raise ValueError(f"Compiler output is outside the private artifact: {path}")
        path.unlink(missing_ok=True)


def ready_spec(directory: Path, generated: ArtifactSpec, *, metadata_only: bool = False) -> ArtifactSpec:
    """Declare READY manifests before compilation determines shared binary paths."""
    from ._artifact_sources import read_kernel_config  # noqa: PLC0415

    required = set(generated.required_files) | {BINARY_MANIFEST}
    for chip in chip_directories(directory, generated.build_kind).values():
        prefix = chip.relative_to(directory)
        metadata = chip / "kernel_config.json"
        if metadata.is_file():
            # Metadata may be inspected speculatively before lookup validation.
            # It only selects a slot; the selected READY payload is fully validated.
            record = _read_json_file(chip, "kernel_config.json")
            config = ModuleType("_pypto_ready_config")
            config.__dict__.update(KERNELS=record["kernels"], ORCHESTRATION=record["orchestration"])
            for entry in [*config.KERNELS, config.ORCHESTRATION]:
                entry["source"] = str(chip / entry["source"])
        elif metadata_only:
            raise ValueError(f"Kernel configuration metadata is unavailable: {chip}")
        else:
            config = read_kernel_config(chip / "kernel_config.py")
        # GENERATED may have inherited legacy outputs declared by its caller.
        # They are not part of the READY loading contract.
        sidecars = {str(path.relative_to(directory)) for path in _build_outputs(config)}
        cache = prefix / "cache"
        required = {p for p in required if p not in sidecars and not Path(p).is_relative_to(cache)}
        required.update(str(prefix / path) for path in (BINARY_MANIFEST, "prebuilt/orchestration.bin"))
        # Binary sharing is known only after compilation, whereas this spec is
        # also used to look up READY before compiling. Each child manifest names
        # its actual binary files; prepare_prebuilt validates every reference
        # before publication, and the artifact inventory protects them on load.
    return ArtifactSpec(
        ArtifactState.BINARY_READY,
        generated.build_kind,
        tuple(sorted(required)),
        generated.execution_capabilities,
    )


def _read_json_file(root: Path, name: str) -> dict[str, Any]:
    with _relative_file(root, name).open("rb") as stream:
        raw = stream.read(16 * 1024 * 1024 + 1)
    if len(raw) > 16 * 1024 * 1024:
        raise ValueError(f"Prebuilt metadata is too large: {root / name}")
    record = json.loads(raw, object_pairs_hook=_unique_object)
    if not isinstance(record, dict):
        raise ValueError(f"Expected JSON object: {root / name}")
    return cast("dict[str, Any]", record)


def _read_json(root: Path) -> dict[str, Any]:
    record_map = _read_json_file(root, BINARY_MANIFEST)
    if type(record_map.get("schema")) is not int or record_map["schema"] != _BINARY_SCHEMA:
        raise ValueError(
            f"Unsupported prebuilt manifest schema {record_map.get('schema')!r}: {root}. "
            "Rebuild the artifact from source; an older schema means this format's own entry "
            "validation, or the runtime/revision compatibility it certifies, cannot be trusted."
        )
    return record_map


def _binary(
    root: Path,
    record: Any,
    validated_files: dict[Path, dict[str, Any]] | None,
    cache: dict[Path, tuple[bytes, str]],
) -> bytes:
    if not isinstance(record, dict):
        raise ValueError(f"Invalid prebuilt binary record in {root}")
    record_map = cast("dict[str, Any]", record)
    if set(record_map) != {"path", "size", "sha256"}:
        raise ValueError(f"Invalid prebuilt binary record in {root}")
    if type(record_map["size"]) is not int or record_map["size"] <= 0:
        raise ValueError(f"Invalid prebuilt binary size: {record_map['size']!r}")
    path = _relative_file(root, record_map["path"])
    if path.stat().st_size != record_map["size"]:
        raise ValueError(f"Prebuilt binary size mismatch: {path}")
    cached = cache.get(path)
    data = cached[0] if cached is not None else path.read_bytes()
    if len(data) != record_map["size"]:
        raise ValueError(f"Prebuilt binary size mismatch: {path}")
    # Attachment already hashed the immutable payload. Match the inner record
    # against that verified inventory instead of hashing the same bytes again.
    entry = validated_files.get(path) if validated_files is not None else None
    if validated_files is not None and (entry is None or entry["size"] != len(data)):
        raise ValueError(f"Prebuilt binary is absent from the validated inventory: {path}")
    digest = (
        entry["sha256"]
        if entry is not None
        else (cached[1] if cached is not None else hashlib.sha256(data).hexdigest())
    )
    if digest != record_map["sha256"]:
        raise ValueError(f"Prebuilt binary digest mismatch: {path}")
    cache[path] = (data, digest)
    return data


def _read_ccu_modules(
    root: Path,
    record: dict[str, Any],
    validated_files: dict[Path, dict[str, Any]] | None,
    binary_cache: dict[Path, tuple[bytes, str]],
) -> None:
    """Validate each native module before assembling any callable."""
    modules = record.get("ccu_modules", [])
    if not isinstance(modules, list):
        raise ValueError(f"Invalid prebuilt CCU module list: {root}")
    if modules:
        record["ccu_modules"] = [
            _binary(root, module, validated_files, binary_cache) for module in cast("list[Any]", modules)
        ]


def _spmd_signatures(name: str, config: dict[str, Any], signature: list[str]) -> dict[str, list[str]]:
    """Only promote declared OUT slots. Each HOST invocation must match its CHIP signature."""
    variants = config.get("spmd_inout_slots", [])
    if not isinstance(variants, list):
        raise ValueError("Invalid SPMD output variants")
    result: dict[str, list[str]] = {}
    for slots in cast("list[Any]", variants):
        if not isinstance(slots, list) or not slots:
            raise ValueError("Invalid SPMD output slots")
        promoted = signature.copy()
        variant = name + "$inout"
        for slot in cast("list[Any]", slots):
            if type(slot) is not int or not 0 <= slot < len(promoted) or promoted[slot] != "OUT":
                raise ValueError(f"Invalid SPMD output slot {slot!r} for {name}")
            promoted[slot] = "INOUT"
            variant += f"${slot}"
        result[variant] = promoted
    return result


def _assemble_spmd_variants(
    name: str,
    config: dict[str, Any],
    signature: list[str],
    direction: type[Any],
    build_chip: Callable[..., Any],
) -> dict[str, Any]:
    """Reuse one compiled payload for all HOST dispatch signatures."""
    return {
        key: build_chip(signature=[getattr(direction, d) for d in directions])
        for key, directions in _spmd_signatures(name, config, signature).items()
    }


def _read_chip(
    root: Path, platform: str, validated_files: dict[Path, dict[str, Any]] | None
) -> dict[str, Any]:
    record = _read_json(root)
    binary_cache: dict[Path, tuple[bytes, str]] = {}
    if set(record) - {"ccu_modules"} != {
        "schema",
        "platform",
        "runtime_name",
        "dispatch_header_digest",
        "runtime_config",
        "orchestration",
        "kernels",
    }:
        raise ValueError(f"Invalid prebuilt chip fields: {root}")
    if record["platform"] != platform:
        raise ValueError(f"Prebuilt platform {record['platform']!r} does not match {platform!r}")
    if not isinstance(record["runtime_name"], str) or not record["runtime_name"]:
        raise ValueError(f"Invalid prebuilt runtime name: {root}")
    config: Any = record["runtime_config"]
    if not isinstance(config, dict):
        raise ValueError(f"Invalid prebuilt runtime configuration: {root}")
    config = cast("dict[str, Any]", config)
    if config.get("runtime", record["runtime_name"]) != record["runtime_name"]:
        raise ValueError(f"Invalid prebuilt runtime configuration: {root}")
    orch: Any = record["orchestration"]
    if not isinstance(orch, dict):
        raise ValueError(f"Invalid prebuilt orchestration: {root}")
    orch = cast("dict[str, Any]", orch)
    if set(orch) != {"function_name", "display_name", "signature", "binary"}:
        raise ValueError(f"Invalid prebuilt orchestration: {root}")
    for name in ("function_name", "display_name"):
        if not isinstance(orch[name], str) or not orch[name] or "\x00" in orch[name]:
            raise ValueError(f"Invalid prebuilt orchestration {name}: {root}")
    _spmd_signatures(root.name, config, _signature(orch["signature"]))
    orch["binary"] = _binary(root, orch["binary"], validated_files, binary_cache)
    _read_kernels(root, record["kernels"], validated_files, binary_cache)
    _read_ccu_modules(root, record, validated_files, binary_cache)
    return record


def _read_kernels(
    root: Path,
    kernels_list: Any,
    validated_files: dict[Path, dict[str, Any]] | None,
    binary_cache: dict[Path, tuple[bytes, str]],
) -> None:
    if not isinstance(kernels_list, list):
        raise ValueError(f"Invalid prebuilt kernel list: {root}")
    registrations: dict[int, dict[str, Any]] = {}
    for kernel in cast("list[Any]", kernels_list):
        if not isinstance(kernel, dict):
            raise ValueError(f"Invalid prebuilt kernel record: {root}")
        kernel = cast("dict[str, Any]", kernel)
        if "binary_policy" in kernel and kernel["binary_policy"] != "a5-text-only":
            raise ValueError(f"Invalid prebuilt binary_policy: {root}")
        if "external" in kernel and not isinstance(kernel["external"], bool):
            raise ValueError(f"Invalid prebuilt external flag: {root}")
        if set(kernel) - {"binary_policy", "external"} != {"func_id", "name", "signature", "binary"}:
            raise ValueError(f"Invalid prebuilt kernel record: {root}")
        fid = kernel["func_id"]
        if type(fid) is not int or not 0 <= fid < 2**31 or fid in registrations:
            raise ValueError(f"Invalid or duplicate prebuilt function ID: {fid!r}")
        registrations[fid] = kernel
        if not isinstance(kernel["name"], str) or not kernel["name"]:
            raise ValueError(f"Invalid prebuilt kernel name: {root}")
        _signature(kernel["signature"])
        kernel["binary"] = _binary(root, kernel["binary"], validated_files, binary_cache)
    _check_binary_policies(root, registrations)


def _check_binary_policies(root: Path, registrations: dict[int, dict[str, Any]]) -> None:
    metadata = root / "kernel_config.json"
    if not metadata.exists() and not metadata.is_symlink():
        return
    configured = _read_json_file(root, metadata.name).get("kernels")
    if not isinstance(configured, list):
        raise ValueError(f"Expected kernel list in {metadata}")
    # Match by function ID. Missing, extra and duplicate registrations all fail.
    for entry in cast(list[Any], configured):
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid kernel record in {metadata}")
        kernel = cast(dict[str, Any], entry)
        fid = kernel.get("func_id")
        binary = registrations.pop(fid, None) if type(fid) is int else None
        if binary is None or binary.get("binary_policy", "ordinary") != kernel.get(
            "binary_policy", "ordinary"
        ):
            raise ValueError(f"Prebuilt binary_policy differs from kernel configuration: {root}")
        # Older schema-5 manifests only identify external kernels in the
        # packaged configuration. Retain the guard when replaying those too.
        binary["external"] = bool(binary.get("external") or kernel.get("external"))
    if registrations:
        raise ValueError(f"Missing kernel configuration for prebuilt binary_policy: {root}")


def read_prebuilt(
    directory: Path,
    platform: str,
    kind: BuildKind,
    *,
    _validated_files: dict[Path, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Read and validate every child before any callable can be assembled."""
    chips = chip_directories(directory, kind)
    if kind is BuildKind.DISTRIBUTED:
        parent = _read_json(directory)
        if (
            set(parent) != {"schema", "platform", "chips"}
            or parent["platform"] != platform
            or parent["chips"] != list(chips)
        ):
            raise ValueError(f"Prebuilt distributed manifest does not match all chip builds: {directory}")
    result = {name: _read_chip(path, platform, _validated_files) for name, path in chips.items()}
    if len({record["runtime_name"] for record in result.values()}) != 1:
        raise ValueError(f"Prebuilt chip builds use inconsistent runtimes: {directory}")
    return result


def _native_callable_interface() -> Any:
    """Keep existing ABI guards while avoiding installed runtime worker imports."""
    from .runtime_pin import check_runtime_pin  # noqa: PLC0415

    check_runtime_pin()
    simpler = importlib.import_module("simpler")
    origin = getattr(simpler, "__file__", None)
    if origin and (Path(origin).resolve().parents[2] / ".git").exists():
        # The editable runtime's public module checks its Python checkout
        # against the installed extension. Preserve that guard on this layout.
        return importlib.import_module("simpler.task_interface")
    return importlib.import_module("_task_interface")


def load_prebuilt(
    directory: Path,
    platform: str,
    kind: BuildKind,
    *,
    _validated_files: dict[Path, dict[str, Any]] | None = None,
) -> dict[str, tuple[Any, str, dict[str, Any]]]:
    """Assemble validated bytes without compiler resolution, locks, or filesystem writes.

    The artifact adapter must first validate the enclosing ArtifactHandle and
    expected key. Its verified inventory can be reused for immutable published
    files. Without it, this helper hashes binaries (including private fallback).
    """
    records = read_prebuilt(directory, platform, kind, _validated_files=_validated_files)
    # Standalone exports can bypass the JIT key. All chips share a runtime,
    # but only some may use SDMA. Validate all before building any callable.
    runtime_name = next(iter(records.values()))["runtime_name"]

    @cache
    def digest(needs_sdma: bool) -> str | None:
        return _dispatch_header_digest(platform, runtime_name, needs_sdma)

    for record in records.values():
        needs_sdma = platform == "a5" and _needs_sdma_layout(record["runtime_config"], record["kernels"])
        actual = record["dispatch_header_digest"]
        if actual == digest(needs_sdma):
            continue
        # Older A5 builds included the pin even for non-SDMA kernels. Only
        # accept that stronger check when it matches the current SDK exactly.
        if platform == "a5" and not needs_sdma and actual is not None and actual == digest(True):
            continue
        raise ValueError("Prebuilt dispatch headers differ from installed Simpler. Rebuild from source.")
    # Installed READY loading needs native constructors, not Worker setup.
    native = _native_callable_interface()
    ArgDirection = native.ArgDirection
    ChipCallable = native.ChipCallable
    CoreCallable = native.CoreCallable
    from ._callable_identity import register_callable_identity  # noqa: PLC0415

    if not platform.endswith("sim"):
        from . import _device_image  # noqa: PLC0415

        # Restore all aligned payloads before constructing any callable. Equal
        # text can have different alignment, so share only identical ELFs.
        payloads: dict[bytes, bytes] = {}
        for record in records.values():
            for kernel in record["kernels"]:
                image = kernel["binary"]
                if image not in payloads:
                    _device_image.validate_device_entry(image)
                    payloads[image] = _device_image.extract_device_text(image)
                kernel["binary"] = payloads[image]

    result: dict[str, tuple[Any, str, dict[str, Any]]] = {}
    for name, record in records.items():
        kernels = [
            (
                kernel["func_id"],
                CoreCallable.build(
                    signature=[getattr(ArgDirection, v) for v in kernel["signature"]], binary=kernel["binary"]
                ),
            )
            for kernel in record["kernels"]
        ]
        orch = record["orchestration"]
        build_chip = partial(
            ChipCallable.build,
            func_name=orch["function_name"],
            binary=orch["binary"],
            children=kernels,
            **({"ccu_modules": record["ccu_modules"]} if record.get("ccu_modules") else {}),
        )
        register_callable_identity(orch["binary"], orch["display_name"])
        config = record["runtime_config"]
        chip = build_chip(signature=[getattr(ArgDirection, v) for v in orch["signature"]])
        result[name] = (chip, record["runtime_name"], config)
        variants = _assemble_spmd_variants(name, config, orch["signature"], ArgDirection, build_chip)
        for key, variant in variants.items():
            result[key] = (variant, record["runtime_name"], config)
    return result


def kernel_name_map(directory: Path) -> dict[str, str]:
    """Read diagnostic labels from an already validated binary manifest."""
    return {str(k["func_id"]): k["name"] for k in _read_json(directory)["kernels"]}
