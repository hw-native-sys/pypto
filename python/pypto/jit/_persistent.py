# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""JIT request identity, immutable publication and compatible object reuse."""

import json
import logging
import os
import re
import tempfile
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, fields, is_dataclass, replace
from enum import Enum
from functools import cache, lru_cache
from pathlib import Path
from time import perf_counter_ns
from typing import Any, cast

from pypto._artifact_contract import ArtifactExecutionMode, ExecutionCapabilities
from pypto._cache_config import CacheConfig, record_bypass, record_miss, record_stats, time_stage
from pypto._environment import default_output_root
from pypto._identity import ContentIdentity, ToolchainIdentity, digest_record, fingerprint_extra_sources
from pypto.pypto_core import DataType

from ._artifact_manifest import ArtifactKey, ArtifactSpec, ArtifactState, BuildKind, check_directory
from ._toolchain import SdkRoot, capture_toolchain, get_build_context_digests
from .artifact_cache import (
    ArtifactBuild,
    ArtifactLookup,
    ArtifactStore,
    BuildDisposition,
    BuildFailure,
    LookupStatus,
)
from .cache import CacheKey

logger = logging.getLogger(__name__)
_MAX_READY_CANDIDATES = 32
_DIAGNOSTICS_DIR = ".diagnostics"
_DIAGNOSTICS_SCHEMA = 1
_MAX_DIAGNOSTICS_BYTES = 64 * 1024
_SHORT_DIGEST_LEN = 12
_SEMANTIC_ENV_NAMES = ("locale", "SOURCE_DATE_EPOCH", "PYTHONHASHSEED", "PYTHONOPTIMIZE")
_TOOLCHAIN_COMPONENTS = ("pypto", "runtime", "pto_isa", "ptoas", "device_toolchain")
_count_initial_lookup: ContextVar[bool] = ContextVar("jit_count_initial_lookup", default=False)


class _PrivateBuild(Exception):
    def __init__(self, compiled: Any, reason: str):
        self.compiled = compiled
        self.reason = reason


def _semantic_environment() -> tuple[str | None, ...]:
    locale = os.environ.get("LC_ALL")
    return (
        locale or os.environ.get("LC_CTYPE") or os.environ.get("LANG"),
        os.environ.get("SOURCE_DATE_EPOCH"),
        os.environ.get("PYTHONHASHSEED"),
        os.environ.get("PYTHONOPTIMIZE"),
    )


def _record(value: Any) -> Any:
    """Normalize known key types explicitly; never fall back to repr/string."""
    if value is None or type(value) in (bool, int, float, str, bytes):
        return value
    if isinstance(value, DataType):
        return ("pypto.DataType", value.code())
    if isinstance(value, Enum):
        return (type(value).__module__, type(value).__qualname__, value.name)
    if is_dataclass(value) and not isinstance(value, type):
        return (type(value).__qualname__, {f.name: _record(getattr(value, f.name)) for f in fields(value)})
    if type(value) in (list, tuple, CacheKey):
        return tuple(_record(item) for item in cast("Sequence[Any]", value))
    # nanobind enum types do not derive from Python's enum.Enum.
    if type(value).__module__.startswith("pypto.pypto_core") and isinstance(
        getattr(value, "name", None), str
    ):
        return (type(value).__module__, type(value).__qualname__, getattr(value, "name"))
    raise TypeError(f"Unsupported specialization identity type: {type(value).__name__}")


@lru_cache(maxsize=1024)
def _specialization_digest(key: CacheKey) -> str:
    """Digest one specialization key, memoized on the key's own equality.

    Every component is a string, enum, or tuple of ints/None, so the memo needs
    no type tag to separate them. It used to: scalar values keyed by value, and
    Python's ``True == 1 == 1.0`` (plus ``-0.0 == 0.0``) let two distinct
    specializations share a memo entry. Scalars are runtime values now and no
    longer appear in the key, so that hazard is gone with them.
    """
    return digest_record(_record(key))


class JITArtifactStore(ArtifactStore):
    """Count actual lazy binary transactions, including ordinary execution."""

    def lookup(self, key: ArtifactKey, spec: ArtifactSpec) -> ArtifactLookup:
        result = super().lookup(key, spec)
        if _count_initial_lookup.get():
            _count_initial_lookup.set(False)
            _event(result.status)
        return result

    def lookup_ready(self, key: ArtifactKey, generated: ArtifactSpec) -> ArtifactLookup:
        """Use a GENERATED hint first, then published READY metadata if needed.

        Hints only select a slot. The selected READY payload is fully validated
        before it can be used; no cached Python is executed.
        """
        from pypto.runtime._prebuilt import ready_spec  # noqa: PLC0415

        first = ArtifactLookup(LookupStatus.MISS)
        try:
            spec = ready_spec(self._slot(key, generated), generated, metadata_only=True)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError, UnicodeError):
            pass
        else:
            first = self.lookup(key, spec)
            if first.handle is not None:
                return first
        fallback = self._lookup_ready_candidates(key, generated)
        return first if fallback.status is LookupStatus.MISS else fallback

    def _lookup_ready_candidates(self, key: ArtifactKey, generated: ArtifactSpec) -> ArtifactLookup:
        """Find an orphan READY stage within one exact artifact key, without writes."""
        from pypto.runtime._prebuilt import ready_spec  # noqa: PLC0415

        parent = self._slot(key, generated).parent.parent
        try:
            check_directory(parent)
            with os.scandir(parent) as entries:
                candidates: list[str] = []
                for entry in entries:
                    if re.fullmatch(r"[0-9a-f]{64}", entry.name) and entry.is_dir(follow_symlinks=False):
                        candidates.append(entry.name)
                        if len(candidates) > _MAX_READY_CANDIDATES:
                            return ArtifactLookup(
                                LookupStatus.INVALID, reason=f"Too many READY candidates under {parent}"
                            )
        except FileNotFoundError:
            return ArtifactLookup(LookupStatus.MISS)
        except ValueError as exc:
            return ArtifactLookup(LookupStatus.INVALID, reason=str(exc))
        except OSError as exc:
            return ArtifactLookup(LookupStatus.STORAGE_ERROR, reason=str(exc))
        hit: ArtifactLookup | None = None
        failure = ArtifactLookup(LookupStatus.MISS)
        for digest in sorted(candidates):
            directory = parent / digest / ArtifactState.BINARY_READY.value
            try:
                check_directory(directory)
                spec = ready_spec(directory, generated, metadata_only=True)
            except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError, UnicodeError):
                continue
            if spec.digest != digest:
                continue
            candidate = self.lookup(key, spec)
            if candidate.handle is not None:
                if hit is not None:
                    return ArtifactLookup(
                        LookupStatus.INVALID, reason=f"Ambiguous READY stages under {parent}"
                    )
                hit = candidate
            elif candidate.status is not LookupStatus.MISS:
                failure = candidate
        return hit if hit is not None else failure

    def get_or_build(self, key: ArtifactKey, spec: ArtifactSpec, builder: Callable[[Path], Any]) -> Any:
        binary = spec.state is ArtifactState.BINARY_READY
        builder_ns = 0

        def measured(directory: Path) -> Any:
            nonlocal builder_ns
            start = perf_counter_ns()
            if binary:
                record_stats(binary_builds=1)
            try:
                return builder(directory)
            finally:
                builder_ns = perf_counter_ns() - start
                if binary:
                    record_stats(build_ns=builder_ns)

        token = _count_initial_lookup.set(binary)
        start = perf_counter_ns()
        try:
            result = super().get_or_build(key, spec, measured)
            if binary and result.failure in (BuildFailure.LOCK, BuildFailure.PUBLICATION):
                record_stats(storage_errors=1)
            return result
        finally:
            _count_initial_lookup.reset(token)
            record_stats(lookup_ns=perf_counter_ns() - start - builder_ns)


def _event(status: LookupStatus) -> None:
    if status is LookupStatus.INVALID:
        record_stats(invalid_entries=1)
    elif status is LookupStatus.STORAGE_ERROR:
        record_stats(storage_errors=1)


def _bypass(reason: str) -> None:
    record_bypass(reason)
    logger.info(f"Persistent JIT cache bypass: {reason}")


def _short_digest(value: Any) -> str:
    return digest_record(value)[:_SHORT_DIGEST_LEN]


def _diagnostic_fields(
    identity: ToolchainIdentity,
    semantic: tuple[str | None, ...],
    artifact_specialization: str,
    kind: BuildKind,
    contract: ArtifactExecutionMode,
) -> dict[str, str]:
    """Build a short-digest breakdown of identity fields without raw env values."""
    fields_map: dict[str, str] = {}
    for name in _TOOLCHAIN_COMPONENTS:
        value = getattr(identity, name)
        fields_map[f"toolchain.{name}"] = (
            value[:_SHORT_DIGEST_LEN] if isinstance(value, str) else _short_digest(value)
        )
    fields_map.update(get_build_context_digests(identity))
    for name, value in zip(_SEMANTIC_ENV_NAMES, semantic, strict=True):
        fields_map[f"semantic_environment.{name}"] = _short_digest(value)
    fields_map["specialization"] = artifact_specialization[:_SHORT_DIGEST_LEN]
    fields_map["kind"] = _short_digest(kind.value)
    fields_map["contract"] = _short_digest(contract.value)
    return fields_map


def _diagnostics_path(cache_root: Path, content_digest: str) -> Path | None:
    if not re.fullmatch(r"[0-9a-f]{64}", content_digest):
        return None
    return cache_root / _DIAGNOSTICS_DIR / f"{content_digest}.json"


def _read_diagnostics(cache_root: Path, content_digest: str) -> dict[str, str] | None:
    target = _diagnostics_path(cache_root, content_digest)
    if target is None:
        return None
    try:
        diag_dir = target.parent
        if diag_dir.is_symlink() or target.is_symlink():
            return None
        with target.open("rb") as stream:
            raw = stream.read(_MAX_DIAGNOSTICS_BYTES + 1)
        if len(raw) > _MAX_DIAGNOSTICS_BYTES:
            return None
        raw_data: Any = json.loads(raw)
        if type(raw_data) is not dict:
            return None
        data = cast("dict[str, Any]", raw_data)
        if data.get("schema") != _DIAGNOSTICS_SCHEMA or type(data.get("fields")) is not dict:
            return None
        stored = cast("dict[Any, Any]", data["fields"])
        if any(type(key) is not str or type(value) is not str for key, value in stored.items()):
            return None
        return cast("dict[str, str]", stored)
    except FileNotFoundError:
        return None
    except Exception:
        logger.debug("Persistent JIT diagnostic sidecar read skipped", exc_info=True)
        return None


def _write_diagnostics(
    cache_root: Path,
    content_digest: str,
    fields_map: dict[str, str],
) -> None:
    """Best-effort atomic write of a non-authoritative miss-diagnostic sidecar."""
    target = _diagnostics_path(cache_root, content_digest)
    if target is None:
        return
    tmp_path: Path | None = None
    try:
        diag_dir = target.parent
        if any(ancestor.is_symlink() for ancestor in (*reversed(cache_root.parents), cache_root)):
            return
        if diag_dir.is_symlink():
            return
        diag_dir.mkdir(parents=True, exist_ok=True)
        if diag_dir.is_symlink() or not diag_dir.is_dir():
            return
        payload = json.dumps(
            {"schema": _DIAGNOSTICS_SCHEMA, "fields": fields_map},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        if len(payload) > _MAX_DIAGNOSTICS_BYTES:
            return
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=".tmp.", suffix=".json", dir=diag_dir, delete=False
        ) as stream:
            tmp_path = Path(stream.name)
            stream.write(payload)
        os.replace(tmp_path, target)
        tmp_path = None
    except Exception:
        logger.debug("Persistent JIT diagnostic sidecar write skipped", exc_info=True)
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _diagnose_miss(
    cache_root: Path,
    content_digest: str,
    current_fields: dict[str, str],
) -> None:
    """Compare current identity digests against a prior entry's sidecar on miss."""
    try:
        stored = _read_diagnostics(cache_root, content_digest)
        if stored is None:
            reason = f"no prior diagnostic sidecar for source {content_digest[:_SHORT_DIGEST_LEN]}"
        else:
            differing = sorted(
                name
                for name in set(current_fields) | set(stored)
                if current_fields.get(name) != stored.get(name)
            )
            if differing:
                reason = f"differing identity fields: {', '.join(differing)}"
            else:
                reason = (
                    f"key mismatch with identical diagnostic fields for source "
                    f"{content_digest[:_SHORT_DIGEST_LEN]}"
                )
        record_miss(reason)
        logger.info(f"Persistent JIT cache miss: {reason}")
    except Exception:
        logger.debug("Persistent JIT miss diagnostics failed", exc_info=True)


@cache
def _fallback_private_root(cache_root: Path, process_id: int) -> Path:
    """Allocate a retained, unpredictable 0700 parent without TMPDIR probes.

    Include the PID in memoization so forked children allocate their own parent.
    The build and runtime objects own these paths; there is no online cleanup.
    """
    for candidate in (Path("/tmp"), Path("/var/tmp")):
        parent = candidate.resolve()
        if parent != cache_root and cache_root not in parent.parents:
            return Path(tempfile.mkdtemp(prefix=f"pypto-jit-{os.getuid()}-", dir=parent))
    raise OSError("No private temporary directory outside the artifact cache root")


@dataclass(frozen=True)
class PersistentTarget:
    """Resolved execution target and pre-captured extern SDK state for one lookup."""

    platform: str
    runtime_name: str
    distributed: bool
    contract: ArtifactExecutionMode = ArtifactExecutionMode.PROGRAM
    lookup_only: bool = False
    sdk_roots: Mapping[str, SdkRoot] | None = None
    source_before: str | None = None
    distributed_config: Any = None


def _persistent_object_key(object_key: Any) -> Any:
    """Exclude launch settings from the on-disk specialization."""
    if isinstance(object_key, CacheKey) and object_key.dist_config is not None:
        return object_key._replace(dist_config=None)
    return object_key


def _effective_distributed_config(target: PersistentTarget) -> Any:
    if not target.distributed:
        return None

    from pypto.ir.distributed_compiled_program import DistributedConfig  # noqa: PLC0415

    base = target.distributed_config if target.distributed_config is not None else DistributedConfig()
    return replace(base, device_ids=list(base.device_ids), runtime=target.runtime_name)


def _private_build_value(compiled: Any, distributed_config: Any, *, built_locally: bool) -> Any:
    """Reuse private build output without changing the leader's runtime settings."""
    if built_locally or distributed_config is None:
        return compiled

    from pypto.ir.distributed_compiled_program import DistributedCompiledProgram  # noqa: PLC0415

    if (
        isinstance(compiled, DistributedCompiledProgram)
        and compiled._distributed_config != distributed_config
    ):
        return DistributedCompiledProgram.from_dir(compiled.output_dir, distributed_config=distributed_config)
    return compiled


def _lookup_or_restore(
    store: JITArtifactStore,
    key: ArtifactKey,
    spec: ArtifactSpec,
    private_root: Path,
    distributed_config: Any,
) -> tuple[LookupStatus, Any]:
    from pypto.runtime._artifact_runtime import restore_artifact  # noqa: PLC0415
    from pypto.runtime._prebuilt import ready_spec  # noqa: PLC0415

    ready = store.lookup_ready(key, spec)
    _event(ready.status)
    if ready.handle is not None:
        record_stats(ready_hits=1)
        return ready.status, restore_artifact(
            store,
            ready.handle,
            private_root / f"run-{uuid.uuid4().hex}",
            _validated_manifest=ready.manifest,
            consumer=key.contract,
            distributed_config=distributed_config,
        )
    initial = store.lookup(key, spec)
    _event(initial.status)
    if initial.handle is None:
        record_stats(misses=1)
        return initial.status, None
    ready = store.lookup(key, ready_spec(initial.handle.directory, spec))
    _event(ready.status)
    record_stats(**{"ready_hits" if ready.handle is not None else "generated_hits": 1})
    return initial.status, restore_artifact(
        store,
        ready.handle or initial.handle,
        private_root / f"run-{uuid.uuid4().hex}",
        _validated_manifest=ready.manifest if ready.handle is not None else initial.manifest,
        consumer=key.contract,
        distributed_config=distributed_config,
    )


def _finish_persistent_build(
    store: JITArtifactStore,
    result: ArtifactBuild[Any],
    initial_status: LookupStatus,
    private_root: Path,
    distributed_config: Any,
    *,
    built_locally: bool,
) -> Any:
    from pypto.runtime._artifact_runtime import bind_artifact, restore_artifact  # noqa: PLC0415

    if result.handle is None:
        if result.failure in (BuildFailure.LOCK, BuildFailure.PUBLICATION) or (
            result.failure is BuildFailure.STORAGE and initial_status is not LookupStatus.STORAGE_ERROR
        ):
            record_stats(storage_errors=1)
            logger.info(f"Persistent JIT publication unavailable: {result.reason}")
        return _private_build_value(result.value, distributed_config, built_locally=built_locally)
    run_directory = private_root / f"run-{uuid.uuid4().hex}"
    if result.value is not None:
        bind_artifact(result.value, store, result.handle, run_directory)
        return result.value
    return restore_artifact(
        store,
        result.handle,
        run_directory,
        consumer=result.handle.key.contract,
        distributed_config=distributed_config,
    )


def _capture_persistent_identity(
    object_key: Any,
    config: CacheConfig,
    source: Callable[[], str],
    target: PersistentTarget,
) -> tuple[ToolchainIdentity, ContentIdentity, str, str] | None:
    with time_stage("lookup_ns"):
        identity = capture_toolchain(target.platform, target.runtime_name)
        extra = fingerprint_extra_sources(config.extra_source_paths, config.extra_fingerprint)
        if not identity.usable or extra.digest is None:
            reason = extra.failure or "; ".join(f"{f.component}: {f.reason}" for f in identity.failures)
        else:
            source_before = target.source_before or source()
            try:
                return identity, extra, source_before, _specialization_digest(object_key)
            except Exception as exc:
                reason = f"Specialization identity unavailable: {exc}"
    if target.lookup_only:
        raise RuntimeError("Kernel capture requires a prepared specialization with usable cache identity")
    _bypass(reason)
    return None


def _default_private_root(cache_root: Path) -> Path:
    """Select private output storage without probing TMPDIR inside a sealed cache."""
    private_root = default_output_root().resolve()
    if private_root.is_relative_to(cache_root):
        return _fallback_private_root(cache_root, os.getpid())
    return private_root


def resolve_persistent(
    owner: Any,
    object_key: Any,
    config: CacheConfig,
    build: Callable[..., Any],
    source: Callable[[], str],
    *,
    target: PersistentTarget,
) -> Any:
    """Capture identity before object lookup; keep policy out of content keys."""
    from pypto.runtime._artifact_sources import package_generated_sources  # noqa: PLC0415
    from pypto.runtime._extern_includes import UnsupportedArtifactInput  # noqa: PLC0415

    captured = _capture_persistent_identity(object_key, config, source, target)
    if captured is None:
        return build()
    identity, extra, source_before, specialization = captured
    kind = BuildKind.DISTRIBUTED if target.distributed else BuildKind.SINGLE_CHIP
    with time_stage("lookup_ns"):
        semantic = _semantic_environment()
        compatible = (
            identity,
            source_before,
            extra.digest,
            specialization,
            kind,
            target.contract,
            semantic,
            config.root,
            config.readonly,
        )
        cached = owner._artifact_objects.get(compatible)
        if cached is not None:
            record_stats(object_hits=1)
            return cached
        if target.lookup_only:
            raise RuntimeError("Kernel specialization is not prepared; call it outside capture first")
        artifact_specialization = (
            _specialization_digest(_persistent_object_key(object_key))
            if target.distributed
            else specialization
        )
        assert extra.digest is not None
        key = ArtifactKey(
            identity,
            digest_record((source_before, extra.digest)),
            digest_record((artifact_specialization, kind.value, semantic)),
            contract=target.contract,
        )
        assert config.root is not None
        # Avoid tempfile's write probes under a readonly TMPDIR. The usual
        # build_output parent is created lazily; the exceptional temporary
        # parent is allocated securely before any runtime output can use it.
        # Placement is not a compilation input. Resolve it only for a new
        # object, after the object hit above, without copying shared artifacts.
        store = JITArtifactStore(config.root, readonly=config.readonly)
        # Resolve here instead of in ArtifactStore so containment sees symlinks
        # without adding a second filesystem traversal for the private root.
        private_root = _default_private_root(store.root)
        store.private_root = private_root
        spec = ArtifactSpec(
            ArtifactState.GENERATED,
            kind,
            ("distributed_meta.json", "orchestration/host_orch.py")
            if target.distributed
            else ("compiled_meta.json", "kernel_config.py"),
            execution_capabilities=ExecutionCapabilities((target.contract,)),
        )
        effective_dc = _effective_distributed_config(target)
        initial_status, compiled = _lookup_or_restore(store, key, spec, private_root, effective_dc)
        if compiled is not None:
            owner._artifact_objects[compatible] = compiled
            return compiled
        if initial_status is LookupStatus.MISS:
            _diagnose_miss(
                store.root,
                key.source_digest,
                _diagnostic_fields(identity, semantic, artifact_specialization, kind, target.contract),
            )

    built_locally = False

    def generate(directory: Path) -> Any:
        nonlocal built_locally
        built_locally = True
        compiled = build(output_dir=str(directory))
        with time_stage("build_ns"):
            try:
                package_generated_sources(
                    directory,
                    kind,
                    sdk_roots=target.sdk_roots,
                    platform=target.platform,
                    runtime_name=target.runtime_name,
                )
            except UnsupportedArtifactInput as exc:
                raise _PrivateBuild(compiled, str(exc)) from exc
            # Mutable sources may change while compilation or a competing
            # process runs. Such a result must remain private.
            current_extra = fingerprint_extra_sources(config.extra_source_paths, config.extra_fingerprint)
            if current_extra != extra or source() != source_before:
                raise _PrivateBuild(compiled, "Application sources changed during compilation")
        return compiled

    try:
        result = store.get_or_build(key, spec, generate)
    except _PrivateBuild as exc:
        _bypass(exc.reason)
        return _private_build_value(exc.compiled, effective_dc, built_locally=built_locally)
    with time_stage("lookup_ns"):
        if not config.readonly and result.disposition is BuildDisposition.PUBLISHED:
            _write_diagnostics(
                store.root,
                key.source_digest,
                _diagnostic_fields(identity, semantic, artifact_specialization, kind, target.contract),
            )
        compiled = _finish_persistent_build(
            store, result, initial_status, private_root, effective_dc, built_locally=built_locally
        )
        owner._artifact_objects[compatible] = compiled
        return compiled
