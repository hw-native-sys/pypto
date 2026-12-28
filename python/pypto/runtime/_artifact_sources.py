# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Explicit packaging of generated configurations and supported extern sources."""

import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import Any, cast

from pypto.jit._artifact_manifest import BuildKind, encode_manifest
from pypto.jit._toolchain import (
    SdkRoot,
    classify_include_dir,
    identified_sdk_roots,
    implicit_extern_include_dirs,
)

from . import _vpto
from ._extern_includes import UnsupportedArtifactInput, literal_includes
from ._prebuilt import _encode_signature, _relative_file, chip_directories


def read_kernel_config(path: Path, *, sdk_roots: Mapping[str, SdkRoot] | None = None) -> ModuleType:
    """Execute trusted generated configuration without reading or writing bytecode."""
    module = ModuleType("_pypto_artifact_config")
    module.__file__ = str(path)
    if sdk_roots is not None:
        module.__dict__["_SDK_ROOTS"] = sdk_roots
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    return module


def resolve_sdk_include_dir(
    tag: str, relpath: object, *, sdk_roots: Mapping[str, SdkRoot] | None = None
) -> str:
    """Expand an artifact SDK reference to an existing directory of the selected installation."""
    if tag not in ("cann", "pto_isa") or not isinstance(relpath, str) or "\\" in relpath or "\x00" in relpath:
        raise ValueError(f"Invalid SDK include reference: {tag!r}, {relpath!r}")
    relative = PurePosixPath(relpath)
    if relative.is_absolute() or relative.as_posix() != relpath or ".." in relative.parts:
        raise ValueError(f"Invalid SDK include reference: {tag!r}, {relpath!r}")
    if sdk_roots is None:
        sdk_roots = identified_sdk_roots(
            allow_resolve_pto_isa=tag == "pto_isa", allow_path_lookup=tag == "cann"
        )
    sdk = sdk_roots.get(tag)
    if sdk is None:
        raise ValueError(f"Cannot identify SDK for extern include: {tag!r}")
    try:
        target = (sdk.root / relative).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"Cannot resolve SDK include directory: {tag!r}, {relpath!r}") from exc
    if not target.is_relative_to(sdk.root) or not target.is_dir():
        raise ValueError(f"Invalid SDK include directory: {tag!r}, {relpath!r}")
    return str(target)


def _external_path(path: Path) -> Path:
    """Reject links whose lexical include topology cannot be preserved by copying."""
    # Check before normalizing '..': link/../file can have different semantics
    # from lexical parent traversal. Seed paths already have a canonical root.
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current /= part
        if current.is_symlink():
            raise UnsupportedArtifactInput(
                f"Symbolic links in extern inputs require private compilation: {path}"
            )
    return path.resolve(strict=True)


# CANN and Simpler supply these headers through compiler-injected include paths,
# and the toolchain identity covers their dependencies. Resolved local headers
# are still copied, so keep this allowlist limited to toolchain-owned headers.
_A5_SDK_INCLUDES = frozenset(
    {
        "c_api/asc_simd.h",
        "c_api/scalar_compute/scalar_compute.h",
        "tensormap_and_ringbuffer/tensor.h",
        "host_build_graph/tensor.h",
    }
)


def _external_files(
    source: Path,
    search_dirs: tuple[tuple[Path, Path | None], ...],
    *,
    allowed_sdk_includes: frozenset[str] = frozenset(),
) -> dict[Path, bytes]:
    """Collect local files using compiler include order and SDK roots for containment."""
    files: dict[Path, bytes] = {}

    def visit(path: Path) -> None:
        path = _external_path(path)
        if path in files:
            return
        data = path.read_bytes()
        files[path] = data
        for delimiter, name in literal_includes(data):
            if "\ufffd" in name:
                raise UnsupportedArtifactInput(
                    f"Non-UTF8 extern include name requires private compilation: {path}"
                )
            if Path(name).is_absolute() or "\\" in name:
                raise UnsupportedArtifactInput(f"Artifact extern includes must be relative: {path}: {name}")
            candidates: list[tuple[Path, Path | None]] = []
            if delimiter == '"':
                candidates.append((path.parent / name, None))
            candidates.extend((directory / name, sdk_root) for directory, sdk_root in search_dirs)
            for candidate, sdk_root in candidates:
                if not candidate.is_file():
                    continue
                # The SDK version identifies the entire header, including its dependencies.
                if sdk_root is None:
                    visit(candidate)
                elif not candidate.resolve(strict=True).is_relative_to(sdk_root):
                    raise UnsupportedArtifactInput(
                        f"Extern include escapes the SDK directory: {path}: {name}"
                    )
                break
            else:
                if delimiter == '"' and name not in allowed_sdk_includes:
                    raise UnsupportedArtifactInput(f"Unresolved local extern include: {path}: {name}")
            # Unresolved angle includes belong to the separately identified SDK.

    visit(source)
    return files


def _package_external(
    root: Path,
    kernel: dict[str, Any],
    index: int,
    sdk_roots: Mapping[str, SdkRoot] | None = None,
    *,
    platform: str | None = None,
    runtime_name: str | None = None,
    implicit_include_dirs: Sequence[tuple[Path, Path]] | None = None,
) -> None:
    source = Path(kernel["source"]).absolute()
    includes = tuple(Path(p).absolute() for p in (kernel.get("extra_include_dirs") or ()))
    if sdk_roots is None:
        sdk_roots = identified_sdk_roots()
    if implicit_include_dirs is None:
        implicit_include_dirs = implicit_extern_include_dirs(platform, runtime_name, sdk_roots=sdk_roots)
    entries: dict[Path, str | dict[str, str]] = {}
    search_dirs: dict[Path, tuple[Path, Path | None]] = {}
    for path in includes:
        if sdk_roots and (ref := classify_include_dir(path, sdk_roots)):
            tag, relpath, _ = ref
            sdk_dir = Path(resolve_sdk_include_dir(tag, relpath, sdk_roots=sdk_roots))
            search_dirs[path] = (sdk_dir, sdk_roots[tag].root)
            entries[path] = {"sdk": tag, "relpath": relpath}
    local_dirs = tuple(path for path in includes if path not in search_dirs)
    # Resolve the shared packaging root once: workspace/home/automount aliases
    # above it do not change topology. Links below it still require fallback.
    lexical_root = Path(os.path.commonpath([source.parent, *local_dirs]))
    canonical_root = lexical_root.resolve(strict=True)
    source = _external_path(canonical_root / source.relative_to(lexical_root))
    canonical_dirs = {p: _external_path(canonical_root / p.relative_to(lexical_root)) for p in local_dirs}
    search_dirs.update((original, (path, None)) for original, path in canonical_dirs.items())
    allowed: frozenset[str] = (
        _A5_SDK_INCLUDES if kernel.get("binary_policy") == "a5-text-only" else frozenset()
    )
    ordered_search_dirs: tuple[tuple[Path, Path | None], ...] = (
        *implicit_include_dirs,
        *(search_dirs[path] for path in includes),
    )
    files = _external_files(source, ordered_search_dirs, allowed_sdk_includes=allowed)
    common = Path(os.path.commonpath([p.parent for p in files] + list(canonical_dirs.values())))
    destination = root / "extern" / str(index)
    for path, data in files.items():
        target = destination / path.relative_to(common)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    relocated = destination / source.relative_to(common)
    kernel["source"] = str(relocated.relative_to(root))
    for original, path in canonical_dirs.items():
        target = destination / path.relative_to(common)
        target.mkdir(parents=True, exist_ok=True)
        entries[original] = target.relative_to(root).as_posix()
    kernel["extra_include_dirs"] = [entries[path] for path in includes]


def _local_source(root: Path, source: str) -> str:
    path = Path(source).resolve(strict=True)
    if root not in path.parents:
        raise ValueError(f"Generated source is outside the artifact: {source}")
    relative = str(path.relative_to(root))
    _relative_file(root, relative)
    return relative


def _sdk_include_refs(entries: list[dict[str, Any]]) -> dict[tuple[int, int], tuple[str, str]]:
    """Index SDK declarations by config entry and compiler search position."""
    refs: dict[tuple[int, int], tuple[str, str]] = {}
    for index, entry in enumerate(entries):
        include_dirs: Sequence[object] = entry.get("extra_include_dirs") or ()
        for position, value in enumerate(include_dirs):
            if isinstance(value, dict):
                fields = cast("dict[str, Any]", value)
                if fields.keys() != {"sdk", "relpath"} or fields["sdk"] not in ("cann", "pto_isa"):
                    raise ValueError(f"Invalid SDK include reference: {fields!r}")
                refs[index, position] = (fields["sdk"], fields["relpath"])
    return refs


def package_generated_sources(
    directory: Path,
    kind: BuildKind,
    *,
    sdk_roots: Mapping[str, SdkRoot] | None = None,
    platform: str | None = None,
    runtime_name: str | None = None,
    implicit_include_dirs: Sequence[tuple[Path, Path]] | None = None,
) -> None:
    """Make a private generated tree self-contained before GENERATED publication.

    Literal local extern include graphs are supported. UnsupportedArtifactInput
    identifies packaging limitations for caller-owned private fallback; other
    failures propagate unchanged. Identified SDK include directories are
    recorded relative to the SDK installation. This mutates only the
    caller's private tree, never an ArtifactHandle's published directory.
    """
    directory = directory.resolve()
    if (directory / "artifact_manifest.json").exists():
        raise ValueError("Cannot package sources inside a published artifact")
    resolved_implicit = implicit_include_dirs
    for chip in chip_directories(directory, kind).values():
        config = read_kernel_config(chip / "kernel_config.py")
        kernels = [dict(k) for k in config.KERNELS]
        for index, kernel in enumerate(kernels):
            if kernel.get("external", False):
                if sdk_roots is None:
                    sdk_roots = identified_sdk_roots()
                if resolved_implicit is None:
                    resolved_implicit = implicit_extern_include_dirs(
                        platform, runtime_name, sdk_roots=sdk_roots
                    )
                _package_external(
                    chip,
                    kernel,
                    index,
                    sdk_roots,
                    implicit_include_dirs=resolved_implicit,
                )
            else:
                kernel["source"] = _local_source(chip, kernel["source"])
            kernel["signature"] = _encode_signature(kernel.get("signature", []))
            helpers = _vpto.source_paths(kernel.get("vpto_sources"))
            if helpers:
                packaged: list[str] = []
                for ordinal, source in enumerate(helpers):
                    path = Path(source).resolve(strict=True)
                    target = (
                        path
                        if path.is_relative_to(chip.resolve())
                        else chip / "vpto" / str(index) / str(ordinal) / path.name
                    )
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if path != target:
                        target.write_bytes(path.read_bytes())
                    packaged.append(_local_source(chip, str(target)))
                kernel["vpto_sources"] = packaged
        orchestration = dict(config.ORCHESTRATION)
        orchestration["source"] = _local_source(chip, orchestration["source"])
        orchestration["signature"] = _encode_signature(orchestration.get("signature", []))
        ccu_modules = [dict(module) for module in getattr(config, "CCU_MODULES", [])]
        for module in ccu_modules:
            module["source"] = _local_source(chip, str(chip / module["source"]))
        ccu_options = {
            name: getattr(config, name)
            for name in ("CCU_DOMAIN_ABI_VERSION", "CCU_RUNTIME_SUPPORTED", "CCU_BUILD_IDENTITY")
            if hasattr(config, name)
        }
        runtime_config = getattr(config, "RUNTIME_CONFIG", {})
        # Reject non-serializable build inputs instead of persisting repr(object).
        record: dict[str, Any] = {
            "kernels": kernels,
            "orchestration": orchestration,
            "runtime": runtime_config,
            "ccu_modules": ccu_modules,
            "ccu_options": ccu_options,
        }
        sdk_refs = _sdk_include_refs([orchestration, *kernels])
        sdk_import = ""
        expand_include = "str(_ROOT_DIR / p)"
        if sdk_refs:
            assert sdk_roots is not None
            record["sdk_versions"] = {tag: sdk_roots[tag].version for tag, _ in sdk_refs.values()}
            sdk_import = (
                "from pypto.runtime._artifact_sources import "
                "resolve_sdk_include_dir as _resolve_sdk_include_dir\n"
            )
            expand_include = (
                "_resolve_sdk_include_dir(p['sdk'], p['relpath'], sdk_roots=globals().get('_SDK_ROOTS')) "
                "if isinstance(p, dict) else str(_ROOT_DIR / p)"
            )
        (chip / "kernel_config.json").write_bytes(encode_manifest(record))
        text = (
            "from pathlib import Path\n"
            f"{sdk_import}"
            "from simpler.task_interface import ArgDirection as _D\n"
            "_ROOT_DIR = Path(__file__).parent\n"
            f"KERNELS = {kernels!r}\n"
            f"ORCHESTRATION = {orchestration!r}\n"
            f"RUNTIME_CONFIG = {runtime_config!r}\n"
            f"CCU_MODULES = {ccu_modules!r}\n"
            "for _entry in [*KERNELS, ORCHESTRATION]:\n"
            "    _entry['source'] = str(_ROOT_DIR / _entry['source'])\n"
            "    _entry['signature'] = [getattr(_D, s) for s in _entry['signature']]\n"
            "    if 'extra_include_dirs' in _entry:\n"
            "        _entry['extra_include_dirs'] = [\n"
            f"            {expand_include} for p in _entry['extra_include_dirs']]\n"
            "    if 'vpto_sources' in _entry:\n"
            "        _entry['vpto_sources'] = [\n"
            "            str(_ROOT_DIR / p) for p in (_entry['vpto_sources'] or [])]\n"
        )
        text += "".join(f"{name} = {value!r}\n" for name, value in ccu_options.items())
        (chip / "kernel_config.py").write_text(text, encoding="utf-8")


def validate_generated_sources(
    directory: Path, kind: BuildKind, *, sdk_roots: Mapping[str, SdkRoot] | None = None
) -> None:
    """Reject generated handles that still depend on an external source tree."""
    directory = directory.resolve()
    for chip in chip_directories(directory, kind).values():
        metadata = chip / "kernel_config.json"
        record: dict[str, Any] = (
            json.loads(_relative_file(chip, metadata.name).read_bytes()) if metadata.is_file() else {}
        )
        refs = _sdk_include_refs([record.get("orchestration", {}), *record.get("kernels", [])])
        tags = {tag for tag, _ in refs.values()}
        versions = record.get("sdk_versions", {})
        if not isinstance(versions, dict) or not all(
            isinstance(tag, str) and isinstance(version, str)
            for tag, version in cast("dict[object, object]", versions).items()
        ):
            raise ValueError("sdk_versions must be a dictionary mapping SDK tags to version strings")
        sdk_versions = cast("dict[str, str]", versions)
        if missing := tags - sdk_versions.keys():
            raise ValueError(f"sdk_versions is missing referenced SDK tags: {', '.join(sorted(missing))}")
        roots = sdk_roots
        if tags and roots is None:
            roots = identified_sdk_roots(
                allow_resolve_pto_isa="pto_isa" in tags, allow_path_lookup="cann" in tags
            )
        for tag, version in sdk_versions.items():
            if not roots or tag not in roots or roots[tag].version != version:
                raise ValueError(
                    f"Extern SDK version changed since generation: {tag!r}, expected {version!r}"
                )
        config = read_kernel_config(chip / "kernel_config.py", sdk_roots=roots)
        for module in getattr(config, "CCU_MODULES", []):
            _local_source(chip, str(chip / module["source"]))
        for index, entry in enumerate([config.ORCHESTRATION, *config.KERNELS]):
            _local_source(chip, entry["source"])
            for helper in _vpto.source_paths(entry.get("vpto_sources")):
                _local_source(chip, helper)
            for position, include in enumerate(entry.get("extra_include_dirs") or ()):
                # Empty include directories have no payload and are intentionally
                # omitted by ArtifactStore. A missing -I directory is harmless.
                path = Path(include).resolve()
                if path != chip and chip not in path.parents:
                    ref = refs.get((index, position))
                    if ref and str(path) == resolve_sdk_include_dir(*ref, sdk_roots=roots):
                        continue
                    raise ValueError(f"External include directory is outside the artifact: {path}")
                if path.exists() and not path.is_dir():
                    raise ValueError(f"External include path is not a directory: {path}")


def check_extern_cacheable(
    source: str | Path,
    extra_include_dirs: Sequence[str | Path] = (),
    *,
    platform: str | None = None,
    runtime_name: str | None = None,
    binary_policy: str | None = None,
) -> str | None:
    """Check whether an external kernel source tree can be packaged into a cached artifact.

    Runs the same packaging checks used during persistent artifact publication
    inside an isolated temporary directory without modifying the caller's files.

    Args:
        source: Path to the external kernel source file.
        extra_include_dirs: Extra compiler include directories referenced by the kernel.
        platform: Optional target platform name used to resolve implicit SDK include paths.
        runtime_name: Optional runtime name used to resolve implicit SDK include paths.
        binary_policy: Optional binary policy (for example ``"a5-text-only"``) controlling
            which toolchain-owned quoted SDK includes are allowed.

    Returns:
        ``None`` when the source tree is cacheable, or the diagnostic reason string
        when packaging raises :class:`UnsupportedArtifactInput`.

    Raises:
        TypeError: ``source`` is not ``str | Path`` or ``extra_include_dirs`` is not a
            sequence of ``str | Path`` values.
    """
    raw_source = cast(object, source)
    if not isinstance(raw_source, (str, Path)):
        raise TypeError(f"source must be str or Path, got {type(raw_source).__name__}")
    raw_includes = cast(object, extra_include_dirs)
    if isinstance(raw_includes, (str, bytes, Path)) or not isinstance(raw_includes, Sequence):
        raise TypeError(f"extra_include_dirs must be a sequence of paths, got {type(raw_includes).__name__}")
    normalized_includes: list[str] = []
    for entry in cast(Sequence[object], raw_includes):
        if not isinstance(entry, (str, Path)):
            raise TypeError(f"extra_include_dirs entries must be str or Path, got {type(entry).__name__}")
        normalized_includes.append(str(entry))

    kernel: dict[str, Any] = {
        "source": str(source),
        "extra_include_dirs": normalized_includes,
    }
    if binary_policy is not None:
        kernel["binary_policy"] = binary_policy

    try:
        with tempfile.TemporaryDirectory() as tmp:
            _package_external(
                Path(tmp),
                kernel,
                0,
                platform=platform,
                runtime_name=runtime_name,
            )
    except UnsupportedArtifactInput as exc:
        return str(exc)
    return None
