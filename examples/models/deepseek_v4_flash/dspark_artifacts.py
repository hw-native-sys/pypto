# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Prepare and restore binary-ready DSpark kernels without compiling on device."""

import hashlib
import json
from pathlib import Path

from pypto._artifact_contract import ArtifactExecutionMode, ExecutionCapabilities
from pypto._identity import ToolchainIdentity
from pypto.ir.compiled_artifact import CompiledArtifact
from pypto.jit._artifact_manifest import ArtifactKey, ArtifactSpec, ArtifactState, BuildKind
from pypto.jit.artifact_cache import ArtifactStore
from pypto.runtime._artifact_runtime import restore_artifact


def load_dspark_kernel(directory: Path, scratch: Path) -> CompiledArtifact:
    """Validate the selected binary-ready artifact before binding the worker."""
    relative, digest = json.loads((directory / "kernel.json").read_text())
    manifest = (directory / relative).resolve()
    if not manifest.is_relative_to(directory.resolve()):
        raise ValueError("DSpark manifest lies outside its kernel directory")
    data = manifest.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"DSpark artifact manifest changed in {directory}")
    record = json.loads(data)
    components = record["components"]
    key = ArtifactKey(
        ToolchainIdentity(**components["environment"]),
        components["source"],
        components["specialization"],
        ArtifactExecutionMode.KERNEL,
    )
    spec = ArtifactSpec(
        ArtifactState.BINARY_READY,
        BuildKind.SINGLE_CHIP,
        tuple(record["required_files"]),
        ExecutionCapabilities.from_record(record["supported_execution_modes"]),
    )
    store = ArtifactStore(directory, readonly=True)
    hit = store.lookup(key, spec)
    if hit.handle is None:
        raise RuntimeError(f"Invalid DSpark artifact in {directory}: {hit.reason}")
    scratch.mkdir(parents=True, exist_ok=True)
    artifact = restore_artifact(store, hit.handle, scratch, consumer=ArtifactExecutionMode.KERNEL)
    artifact.load()
    return artifact
