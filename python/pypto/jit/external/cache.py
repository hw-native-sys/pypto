# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Data-only preparation artifacts for providers with complete input capture."""

import json
import shutil
import stat
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from pypto._cache_config import CacheConfig, capture_cache_config, record_bypass, record_stats
from pypto._identity import ToolchainIdentity, digest_record, fingerprint_extra_sources
from pypto.jit._artifact_manifest import (
    _MAX_MANIFEST_BYTES,
    ArtifactKey,
    ArtifactSpec,
    ArtifactState,
    BuildKind,
    _relative_path,
    _unique_object,
    check_directory,
    encode_manifest,
)
from pypto.jit._persistent import _default_private_root, _event, _semantic_environment
from pypto.jit._toolchain import capture_toolchain
from pypto.jit.artifact_cache import ArtifactHandle, ArtifactStore, BuildFailure, LookupStatus

from .contracts import (
    ABIParameter,
    ABIValue,
    Access,
    AliasPermission,
    Completion,
    Core,
    Coverage,
    ExecutionRequirements,
    KernelContract,
    NativeABI,
    PreparedKernel,
    ReturnBinding,
    SourceArtifact,
    SourceFile,
    TensorEffect,
    Unit,
    WritebackBinding,
)
from .identity import _encode, _normalized_request
from .validation import validate_prepared

if TYPE_CHECKING:
    from .registry import CapturedKernel

_SPEC = ArtifactSpec(ArtifactState.PREPARED, BuildKind.SINGLE_CHIP, ("prepared_kernel.json",))
_DOMAIN = "external-preparation-v1"


def _record(prepared: PreparedKernel) -> dict[str, Any]:
    normalized = replace(prepared, request=_normalized_request(prepared.request))
    return {"schema": 1, **cast(dict[str, Any], _encode(normalized))}


def _save(directory: Path, prepared: PreparedKernel) -> None:
    for file in prepared.artifact.files:
        path = directory / "files" / file.path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(file.content)
    (directory / "prepared_kernel.json").write_bytes(encode_manifest(_record(prepared)))


def _read_file(directory: Path, relative: str, *, limit: int | None = None) -> bytes:
    path = directory / _relative_path(relative)
    check_directory(path.parent)
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"Expected regular preparation file: {path}")
    with path.open("rb") as stream:
        data = stream.read() if limit is None else stream.read(limit + 1)
    if limit is not None and len(data) > limit:
        raise ValueError(f"Preparation metadata exceeds {limit} bytes: {path}")
    return data


def _restore(directory: Path, captured: "CapturedKernel") -> PreparedKernel:
    try:
        metadata = _read_file(directory, "prepared_kernel.json", limit=_MAX_MANIFEST_BYTES)
        record = json.loads(metadata, object_pairs_hook=_unique_object)
        contract = record["contract"]
        artifact = record["artifact"]
        abi = record["native_abi"]
        execution = record["execution"]
        prepared = PreparedKernel(
            # The caller owns these immutable inputs. The canonical comparison below
            # verifies their serialized fields, including the contract parameters.
            captured.request,
            KernelContract(
                captured.request.parameters,
                tuple(
                    TensorEffect(
                        effect["parameter"],
                        Access(effect["access"]["value"]),
                        Coverage(effect["coverage"]["value"]),
                        effect["preserves_unwritten"],
                    )
                    for effect in contract["effects"]
                ),
                tuple(ReturnBinding(**r) for r in contract["public_returns"]),
                tuple(WritebackBinding(**w) for w in contract["writebacks"]),
                tuple(AliasPermission(**a) for a in contract["alias_permissions"]),
                frozenset(contract["required_capabilities"]),
                contract["schema_version"],
            ),
            SourceArtifact(
                tuple(
                    SourceFile(f["path"], f["sha256"], _read_file(directory / "files", f["path"]))
                    for f in artifact["files"]
                ),
                artifact["entry"],
                artifact["symbol"],
                tuple(artifact["include_dirs"]),
            ),
            NativeABI(
                abi["name"],
                abi["version"],
                tuple(
                    ABIParameter(
                        **(p | {"value": ABIValue(p["value"]["value"]), "unit": Unit(p["unit"]["value"])})
                    )
                    for p in abi["parameters"]
                ),
                abi["byte_order"],
            ),
            ExecutionRequirements(
                cores=tuple(Core(core["value"]) for core in execution["cores"]),
                completion=Completion(execution["completion"]["value"]),
                aiv_lanes=execution["aiv_lanes"],
                full_residency=execution["full_residency"],
                sync_start=execution["sync_start"],
                logical_launch_context=execution["logical_launch_context"],
            ),
            captured.inputs.identity,
        )
        validate_prepared(prepared)
        # Compare strict JSON bytes: bool/int equality, missing/unknown fields,
        # duplicate set members and enum tags must never authorize a hit.
        if encode_manifest(record) != encode_manifest(_record(prepared)):
            raise ValueError("Prepared kernel metadata differs from the captured request or schema")
        return prepared
    except (OSError, TypeError, KeyError, IndexError, AttributeError, RecursionError) as exc:
        raise ValueError(f"Invalid prepared kernel in {directory}: {exc}") from exc


class _PrivatePreparation(Exception):
    def __init__(self, prepared: PreparedKernel, reason: str):
        super().__init__(reason)
        self.prepared = prepared


class _ProviderPreparationError(Exception):
    def __init__(self, error: OSError | ValueError):
        super().__init__(str(error))
        self.error = error


def prepare_cached(
    captured: "CapturedKernel",
    *,
    cache_config: CacheConfig | None = None,
    platform: str | None = None,
    runtime_name: str | None = None,
    toolchain: ToolchainIdentity | None = None,
    bridge_identity: str | tuple[str, ...] | None = None,
    force_rebuild: bool = False,
    private_root: Path | None = None,
) -> PreparedKernel:
    """Restore a validated artifact or prepare once from the request-owned inputs."""
    config = capture_cache_config(cache_config)
    record_stats(preparation_requests=1)

    def prepare() -> PreparedKernel:
        record_stats(preparation_builds=1)
        return captured._prepare_uncached()

    def bypass(reason: str) -> PreparedKernel:
        record_bypass(reason)
        record_stats(preparation_bypasses=1)
        return prepare()

    if not config.enabled:
        return prepare()
    if force_rebuild:
        return bypass("Forced preparation rebuild")
    prep_key = captured.preparation_key
    if prep_key is None:
        return bypass("Incomplete preparation identity")
    if toolchain is None and platform is not None and runtime_name is not None:
        toolchain = capture_toolchain(platform, runtime_name)
    if toolchain is None or not toolchain.usable:
        return bypass("Unavailable preparation toolchain identity")
    extra = fingerprint_extra_sources(config.extra_source_paths, config.extra_fingerprint)
    if extra.digest is None:
        return bypass(extra.failure or "Unavailable preparation source fingerprint")
    key = ArtifactKey(
        toolchain,
        digest_record((_DOMAIN, prep_key, extra.digest)),
        digest_record((_DOMAIN, bridge_identity, _semantic_environment())),
    )
    assert config.root is not None

    def restore(handle: ArtifactHandle) -> PreparedKernel:
        try:
            prepared = _restore(handle.directory, captured)
        except ValueError:
            record_stats(invalid_entries=1)
            # A semantically invalid published slot is immutable. Prepare privately.
            return prepare()
        record_stats(preparation_hits=1)
        return prepared

    # Resolve private storage lazily. Even when TMPDIR and the output root
    # point inside a sealed cache, a warm reader needs no writable directory.
    store = ArtifactStore(config.root, readonly=config.readonly)
    initial = store.lookup(key, _SPEC)
    if initial.handle is not None:
        return restore(initial.handle)
    _event(initial.status)
    # Only the leader creates a directory. All consumers receive owned immutable bytes,
    # so it can release this directory even after a failed or private transaction.
    build_directory = None
    started = False
    built: PreparedKernel | None = None

    def builder(directory: Path) -> PreparedKernel:
        nonlocal build_directory, started, built
        build_directory = directory
        started = True
        try:
            prepared = prepare()
        except (OSError, ValueError) as exc:
            # Waiting callers also receive this error, with their own builder unstarted.
            raise _ProviderPreparationError(exc) from exc
        if fingerprint_extra_sources(config.extra_source_paths, config.extra_fingerprint) != extra:
            raise _PrivatePreparation(prepared, "Application sources changed during preparation")
        try:
            _save(directory, prepared)
        except (OSError, ValueError) as exc:
            record_stats(storage_errors=1)
            raise _PrivatePreparation(prepared, str(exc)) from exc
        built = prepared
        return prepared

    def build_or_restore() -> PreparedKernel:
        try:
            store.private_root = (
                private_root.resolve() if private_root is not None else _default_private_root(store.root)
            )
            # The store rechecks under the writer lock before invoking the provider.
            result = store.get_or_build(key, _SPEC, builder)
        except _PrivatePreparation as exc:
            record_bypass(str(exc))
            record_stats(preparation_bypasses=1)
            return replace(exc.prepared, request=captured.request)
        except (OSError, ValueError) as exc:
            if not started:
                record_stats(storage_errors=1)
                return bypass(str(exc))
            if built is not None:
                record_bypass(str(exc))
                record_stats(storage_errors=1, preparation_bypasses=1)
                return replace(built, request=captured.request)
            raise
        finally:
            if build_directory is not None:
                shutil.rmtree(build_directory, ignore_errors=True)
        if result.failure is BuildFailure.INVALID and initial.status is not LookupStatus.INVALID:
            record_stats(invalid_entries=1)
        elif result.failure in (BuildFailure.LOCK, BuildFailure.PUBLICATION) or (
            result.failure is BuildFailure.STORAGE and initial.status is not LookupStatus.STORAGE_ERROR
        ):
            record_stats(storage_errors=1)
        if result.value is not None:
            # Coalesced private results may belong to another caller whose named
            # constants/options have the same canonical values in a different order.
            return replace(result.value, request=captured.request)
        assert result.handle is not None
        return restore(result.handle)

    try:
        return build_or_restore()
    except _ProviderPreparationError as exc:
        error = exc.error
    raise error
