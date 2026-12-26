# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Distributed compiled program wrapper for L3+ programs.

Provides a callable API similar to :class:`CompiledProgram` but executes
through simpler's distributed runtime (Worker level=3)::

    compiled = ir.compile(MyDistributedProgram)
    compiled(a, b, c)   # executes via a Simpler L3 Worker
"""

import hashlib
import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, TypeGuard, overload

import torch

from pypto._artifact_contract import ArtifactExecutionMode, ExecutionCapabilities
from pypto._target import (
    ExecutionMode,
    _normalize_device_id,
    _parse_platform,
    _platform_string,
    _resolve_target,
    _warn_deprecated_platform,
)
from pypto.backend import BackendType
from pypto.pypto_core.ir import ParamDirection, Program, Role, level_to_linqu_level
from pypto.runtime.device_tensor import DeviceTensor, StackedDeviceTensor

from ._artifact_metadata import (
    _DISTRIBUTED_META_FILENAME,
    _drop_foreign_build_markers,
    _load_meta,
    _meta_error,
    _remove_meta,
    _write_meta_atomically,
)
from .compiled_program import (
    CallArg,
    SimplerCallable,
    _default_platform,
    _extract_func_param_infos,
    _extract_param_infos,
    _is_int_list,
    _param_info_to_dict,
    _ParamInfo,
    _reload_platform,
    _to_torch_dtype,
    _write_debug_runner,
)
from .param_info import bind_complete_args, collect_output_values

# The sidecar filename itself lives beside its L2 counterpart in
# ``_artifact_metadata`` (both feed the build-kind marker table there) and is
# re-exported here, where the rest of the L3 metadata contract lives. Bump
# ``_META_SCHEMA`` on any incompatible format change.
# Generated HOST code in each format can import Simpler's GroupTaskArgs API.
_META_SCHEMA = 9
_EXTERNAL_META_SCHEMA = 10
_TENSOR_ARRAY_META_SCHEMA = 11

if TYPE_CHECKING:
    from _task_interface import ChipCallable
    from simpler.worker import CallableHandle

    from pypto.runtime._artifact_runtime import ArtifactRuntime
    from pypto.runtime.distributed_runner import DistributedWorker, ReadOnlyHostTensor
    from pypto.runtime.runner import RunConfig


@dataclass(frozen=True)
class SimplerHostCallable:
    """Generated HOST entry and the dependencies needed by a Simpler caller."""

    entry: Callable[..., None]
    alloc_intermediates: Callable[..., None] | None
    parameter_names: tuple[str, ...]
    chip_callables: Mapping[str, "ChipCallable"]
    sub_workers: Mapping[str, Callable[..., None]]
    required_callbacks: frozenset[str]
    runtime_name: str
    enable_sdma: bool
    _params: tuple[_ParamInfo, ...] = field(default=(), repr=False)

    def bind_sub_workers(
        self, callbacks: Mapping[str, Callable[..., None]] | None = None
    ) -> dict[str, Callable[..., None]]:
        """Resolve abstract SubWorkers and optional overrides before registration.

        Each callback receives one Simpler MappedArgs argument. Register the
        returned functions with ``kind="sub"`` and pass their handles to `bind`
        as `sub_ids`. Simpler serializes the callback and copies captured
        tensors. Write results to task arguments or reopen a shared mapping
        in the callback so the parent can observe the writes.
        """
        from pypto.runtime.distributed_runner import _bind_sub_workers  # noqa: PLC0415

        return _bind_sub_workers(dict(self.sub_workers), dict(callbacks or {}), set(self.required_callbacks))

    def bind(
        self,
        *,
        tensors: dict[str, Any],
        callables: Mapping[str, "CallableHandle"],
        sub_ids: Mapping[str, "CallableHandle"],
        keepalive: list[Any],
        world_size: int,
        persistent: bool = True,
        domain_prefix: str = "",
        window_sources: Mapping[str, Sequence[BinaryIO | torch.Tensor]] | None = None,
    ) -> Callable[..., None]:
        """Bind caller-owned arguments to a root orchestration callback.

        Register the result with worker.register(callback, kind="orch") and
        pass that handle to worker.run() or worker.submit().

        Supply Simpler descriptors and the handles returned by the caller's Worker
        registration. For CPU tensors and generated scratch, call
        ``pypto.runtime.distributed_runner.bind_host_tensors(worker, tensors)``
        after Worker initialization and pass its result here. The binding preserves
        the generated tensor transfer contracts and logical dispatch order.
        Keep tensors and temporary arguments live through completion.
        When programs share a Worker, give each program with internal domains
        a distinct domain prefix. Omit it for programs without internal domains.
        By default windows keep their contents across Runs. Pass persistent=False
        to release domains at Run completion.
        Order conflicting accesses to shared windows across all readers and writers.
        """
        from pypto.runtime.distributed_runner import (  # noqa: PLC0415 -- optional runtime
            _make_dispatch_orchestration,
        )

        missing_chips = self.chip_callables.keys() - callables.keys()
        missing_subs = (self.sub_workers.keys() | self.required_callbacks) - sub_ids.keys()
        if missing_chips or missing_subs:
            raise ValueError(
                f"Missing registered CHIP handles {sorted(missing_chips)} or "
                f"SubWorker handles {sorted(missing_subs)}"
            )
        if any(p.array_extent is not None for p in self._params):
            from pypto.runtime.distributed_args import bind_tensor_arrays  # noqa: PLC0415

            # Preserve each bind's ordered descriptor snapshot through completion,
            # even when the caller mutates its dict or input lists after submission.
            tensors = dict(tensors)
            bind_tensor_arrays(self._params, tensors)
            keepalive.append(tensors)
        return _make_dispatch_orchestration(
            self.entry,
            tensors,
            dict(callables),
            dict(sub_ids),
            None,
            world_size,
            keepalive,
            persistent=persistent,
            domain_prefix=domain_prefix,
            window_sources=window_sources,
        )


def _host_entry_digest(entry: Path, params: list[_ParamInfo]) -> str:
    """Bind the generated HOST entry to the ordered public signature used at submission."""
    digest = hashlib.sha256(entry.read_bytes())
    digest.update(json.dumps([_param_info_to_dict(p) for p in params], sort_keys=True).encode())
    return digest.hexdigest()


@dataclass
class DistributedConfig:
    """Configuration for L3 distributed execution.

    Attributes:
        device_ids: List of NPU device indices to use. Defaults to ``[0]``
            (single-card). Pass ``[0, 1, 2, 3]`` for a 4-card ring. Must be
            a non-empty list of distinct ints.
        num_sub_workers: Number of sub-workers to request per chip process.
            ``0`` (default) does not force a specific count — the runtime
            instead uses ``max(num_sub_workers, len(sub_worker_fns))``, i.e.
            exactly as many sub-workers as the program's declared sub-worker
            functions. Set this explicitly only when requesting more
            sub-workers than are declared, e.g. for multi-slice or internal
            pipelining scenarios.
        runtime: Simpler runtime flavour. ``"tensormap_and_ringbuffer"`` (default)
            enables the tensor-map helpers and the ring-buffer DMA driver.
        aicpu_thread_num: Deprecated. Retained for existing configurations and
            saved artifacts. Simpler selects the thread count automatically
            and PyPTO warns on nonzero values at dispatch.
    """

    device_ids: list[int] = field(default_factory=lambda: [0])
    num_sub_workers: int = 0
    runtime: str = "tensormap_and_ringbuffer"
    aicpu_thread_num: int = 0

    def __post_init__(self) -> None:
        """Enforce the value constraints the fields above document.

        Placed on the dataclass rather than on either caller so the live
        construction path and the ``distributed_meta.json`` reload cannot drift:
        a hand-edited sidecar must not be able to smuggle in a config the API
        itself rejects -- a duplicated device id would put two ranks on one card,
        and an empty list would reach worker startup with nothing to run on.

        Raises:
            ValueError: a field violates its documented constraint.
        """
        if not self.device_ids:
            raise ValueError("DistributedConfig.device_ids must not be empty")
        # Normalize before checking uniqueness and forming the JIT key. An
        # IntEnum and its int compare equal, so either can populate the cache.
        self.device_ids = [_normalize_device_id(d, "DistributedConfig.device_ids") for d in self.device_ids]
        if len(set(self.device_ids)) != len(self.device_ids):
            raise ValueError(f"DistributedConfig.device_ids must be distinct, got {self.device_ids}")
        if self.num_sub_workers < 0:
            raise ValueError(
                f"DistributedConfig.num_sub_workers must be non-negative, got {self.num_sub_workers}"
            )
        # 0 selects the architecture default; 1 is below the runtime's floor.
        if self.aicpu_thread_num < 0 or self.aicpu_thread_num == 1:
            raise ValueError(
                "DistributedConfig.aicpu_thread_num must be 0 (architecture default) or at least 2, "
                f"got {self.aicpu_thread_num}"
            )


def _copy_distributed_config(value: object) -> DistributedConfig:
    if not isinstance(value, DistributedConfig):
        raise TypeError(f"distributed_config must be a DistributedConfig, got {type(value).__name__}")
    return replace(value, device_ids=list(value.device_ids))


def _distributed_config_from_dict(meta: dict[str, Any], meta_path: Path) -> DistributedConfig:
    """Rebuild the :class:`DistributedConfig` a sidecar recorded.

    Validated like every other sidecar field (see
    :func:`~pypto.ir._artifact_metadata._load_meta`): the block must be an object
    keyed only by ``DistributedConfig`` fields, each correctly typed. A
    hand-edited ``device_ids`` therefore fails here, naming the file, instead of
    reaching ``DistributedConfig(**raw)`` as a raw ``TypeError`` or surfacing
    much later inside worker startup.
    """

    def _bad(detail: str) -> ValueError:
        return _meta_error(_DISTRIBUTED_META_FILENAME, meta_path, detail)

    # ``bool`` is an ``int`` subclass; a JSON ``true`` is never a count or index.
    def _is_int(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool)

    def _is_any_dict(value: object) -> TypeGuard[dict[str, Any]]:
        # Field-level constraints are DistributedConfig's own job (below).
        return isinstance(value, dict)

    raw_val: object = meta.get("distributed_config", {})
    if not _is_any_dict(raw_val):
        raise _bad(f"'distributed_config' must be an object, got {type(raw_val).__name__}")
    raw = dict(raw_val)
    # Older CCU artifacts already encode the selected mode in their generated Host source.
    if raw.pop("ccu_mode", "sched") not in ("sched", "ms"):
        raise _bad("'distributed_config.ccu_mode' must be 'sched' or 'ms'")
    known = {f.name for f in fields(DistributedConfig)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise _bad(f"'distributed_config' has unknown key(s) {unknown}; known: {sorted(known)}")

    if "device_ids" in raw and not _is_int_list(raw["device_ids"]):
        raise _bad(f"'distributed_config.device_ids' must be a list of ints, got {raw['device_ids']!r}")
    for key in ("num_sub_workers", "aicpu_thread_num"):
        if key in raw and not _is_int(raw[key]):
            raise _bad(f"'distributed_config.{key}' must be an int, got {raw[key]!r}")
    if "runtime" in raw and not isinstance(raw["runtime"], str):
        raise _bad(f"'distributed_config.runtime' must be a string, got {raw['runtime']!r}")
    # Value constraints (non-empty / distinct device ids, thread-count floors)
    # live on the dataclass, so the reload is held to exactly the same bar as a
    # live DistributedConfig; only the JSON *shape* is checked above.
    try:
        return DistributedConfig(**raw)
    except ValueError as exc:
        raise _bad(f"'distributed_config' is invalid ({exc})") from exc


class DistributedCompiledProgram:
    """A compiled L3+ distributed program that executes via a Simpler L3 Worker.

    Returned by :func:`ir.compile` when the program contains HOST-level
    or higher hierarchy functions.

    Calling conventions match :class:`CompiledProgram`:

    **In-place** (output passed as argument)::

        compiled(a, b, c)

    **Return** (program has a return value)::

        c = compiled(a, b)

    **One-shot dispatch**::

        from pypto.runtime import ExecutionMode

        compiled = ir.compile(MyProgram, execution_mode=ExecutionMode.ONBOARD, distributed_config=dc)
        compiled(host_inputs, host_outputs)   # blocks until all ranks finish

    **Persistent dispatch** (repeated launches without re-registering)::

        with compiled.prepare() as rt:
            for step in steps:
                rt(host_x, host_out)
        # rt.close() on exit — releases buffers and shuts down workers
    """

    __test__ = False
    _artifact_runtime: "ArtifactRuntime | None" = None

    def __init__(
        self,
        program: Program | None,
        output_dir: str,
        *,
        backend_type: BackendType = BackendType.Ascend910,
        platform: str | None = None,
        execution_mode: ExecutionMode | None = None,
        distributed_config: DistributedConfig | None = None,
        _param_infos: list[_ParamInfo] | None = None,
        _output_indices: list[int] | None = None,
        _return_types: list[Any] | None = None,
        _execution_capabilities: ExecutionCapabilities = ExecutionCapabilities(),
    ) -> None:
        # ``program`` is the post-pass IR. The runtime needs post-pass IR for
        # orchestrator metadata (post-SSA names that match the generated
        # host_orch.py) and to iterate Orchestration functions synthesized by
        # passes such as OutlineHierarchyScopes.
        #
        # ``program`` is ``None`` on the :meth:`from_dir` reload path: param
        # metadata is supplied pre-derived via the ``_param_infos`` /
        # ``_output_indices`` / ``_return_types`` kwargs (read back from
        # ``distributed_meta.json``), and chip-callable assembly is driven by
        # the on-disk ``next_levels/`` layout — so no live IR is needed.
        _execution_capabilities.require(ArtifactExecutionMode.PROGRAM)
        self._execution_capabilities = _execution_capabilities
        self._program = program
        self._output_dir = Path(output_dir).resolve()
        self._backend_type = backend_type
        self._platform = (
            platform or _default_platform(backend_type)
            if execution_mode is None
            else _platform_string(*_resolve_target(backend_type, execution_mode, platform))
        )
        # Fresh compiles can receive the caller's mutable device list. The
        # reload path already owns its configuration.
        dc = distributed_config if distributed_config is not None else DistributedConfig()
        self._distributed_config = replace(dc, device_ids=list(dc.device_ids)) if program is not None else dc
        self._param_infos = _param_infos
        self._output_indices = _output_indices
        self._return_types = _return_types

        # Only the fresh-compile path (live IR) writes artifacts. The reload
        # path must not clobber a user's hand-edited debug/run.py or the
        # already-present metadata file.
        if program is not None:
            # An L3 build writes no top-level ``kernel_config.py`` (per-rank
            # configs live under ``next_levels/``), so one found here is an L2
            # leftover -- and ``replay()`` keys off exactly that file, which
            # would make this build replay as the previous single-chip one.
            _drop_foreign_build_markers(
                self._output_dir, keep=(_DISTRIBUTED_META_FILENAME, "orchestration/host_orch.py")
            )
            self._persist_metadata()
            if not any(p.is_distributed or p.array_extent is not None for p in self._param_infos or ()):
                _write_debug_runner(self._output_dir, self._platform, self._get_metadata)
            else:
                (self._output_dir / "debug" / "run.py").unlink(missing_ok=True)

    def _persist_metadata(self) -> None:
        """Write ``<output_dir>/distributed_meta.json`` for :meth:`from_dir`.

        Captures exactly what :func:`_execute_distributed` reads from the
        post-pass IR — the HOST-orchestrator param metadata (post-SSA names,
        directions, shapes, dtypes) plus the return-type count — alongside the
        platform / backend / :class:`DistributedConfig` so a later reload can
        reconstruct a fully functional program without re-running the pass
        chain. Chip-callable assembly is rederived from the ``next_levels/``
        layout and needs no persistence.

        Best-effort: a program without a resolvable orchestrator signature
        emits nothing (mirrors :func:`_write_debug_runner`) *and* deletes any
        sidecar a previous compile into this directory left behind, so
        :meth:`from_dir` reports the missing file with a recompile hint instead
        of handing out a signature that no longer describes these artifacts --
        ``ir.compile`` never clears ``output_dir``, and the mismatch is one
        :meth:`from_dir` cannot detect.
        """
        try:
            param_infos, _, return_types = self._get_metadata()
        except (ValueError, TypeError):
            _remove_meta(self._output_dir, _DISTRIBUTED_META_FILENAME)
            return
        dc = self._distributed_config
        meta = {
            "schema": _META_SCHEMA,
            "supported_execution_modes": self.execution_capabilities.record(),
            "params": [_param_info_to_dict(p) for p in param_infos],
            "num_return_types": len(return_types),
            "platform": self._platform,
            "backend_type": self._backend_type.name,
            "distributed_config": {
                "device_ids": list(dc.device_ids),
                "num_sub_workers": dc.num_sub_workers,
                "runtime": dc.runtime,
                "aicpu_thread_num": dc.aicpu_thread_num,
            },
        }
        arrays = any(p.array_extent is not None for p in param_infos)
        if arrays or any(p.is_distributed for p in param_infos):
            meta["schema"] = _TENSOR_ARRAY_META_SCHEMA if arrays else _EXTERNAL_META_SCHEMA
            meta["entry_digest"] = _host_entry_digest(
                self._output_dir / "orchestration" / "host_orch.py", param_infos
            )
        _write_meta_atomically(self._output_dir / _DISTRIBUTED_META_FILENAME, meta)

    @classmethod
    def from_dir(
        cls,
        output_dir: str | os.PathLike[str],
        *,
        platform: str | None = None,
        backend_type: BackendType | None = None,
        execution_mode: ExecutionMode | None = None,
        distributed_config: DistributedConfig | None = None,
    ) -> "DistributedCompiledProgram":
        """Reconstruct a distributed program from an existing ``build_output/`` dir.

        Rebuilds metadata from ``distributed_meta.json`` (written at compile
        time) so the program is callable / dispatchable **without** re-running
        the pypto compile — the basis of the ``runtime_dir`` replay workflow for
        L3 programs. Chip callables are assembled from the on-disk
        ``next_levels/`` layout at dispatch time.

        Args:
            output_dir: A build directory produced by a prior ``ir.compile`` of
                a distributed (L3+) program. Must contain
                ``distributed_meta.json``.
            platform: Deprecated; use backend_type and execution_mode.
                Override the persisted platform (e.g. swap ``a2a3sim`` →
                ``a2a3`` to replay on hardware). ``None`` keeps the persisted
                value.
            execution_mode: Override the execution mode, retaining the persisted
                backend unless backend_type is also supplied.
            backend_type: Override the persisted codegen backend. ``None`` keeps
                the persisted value. An override retains the saved execution mode
                unless execution_mode or a legacy platform is also supplied.
            distributed_config: Override the persisted run config (e.g. to
                replay on a different set of ``device_ids``). ``None`` rebuilds
                the :class:`DistributedConfig` recorded at compile time.

        Returns:
            A :class:`DistributedCompiledProgram` whose ``__call__`` / ``prepare``
            behave exactly like the freshly-compiled object.

        Raises:
            FileNotFoundError: ``distributed_meta.json`` is absent (the directory
                predates this feature or is not a distributed build).
            ValueError: ``distributed_meta.json`` is unreadable, malformed, or
                records a ``schema`` version incompatible with this pypto build.
            TypeError: ``distributed_config`` is not a ``DistributedConfig`` instance.
        """
        if platform is not None:
            _warn_deprecated_platform("DistributedCompiledProgram.from_dir")
        meta_path = Path(output_dir).resolve() / _DISTRIBUTED_META_FILENAME
        if not meta_path.exists():
            raise FileNotFoundError(
                f"{meta_path} not found — cannot reconstruct a distributed program from this "
                f"directory. It predates the L3 replay feature or is not a distributed (L3+) "
                f"build. Recompile via ir.compile() to refresh."
            )
        # Shares the L2 loader, so every malformed field -- unreadable file, bad
        # JSON, bad params, a ``backend_type`` naming a class attribute instead
        # of an enum member -- surfaces as one ValueError naming the file and
        # the recompile fix, rather than whichever internal exception it raised.
        meta = _load_meta(
            meta_path,
            filename=_DISTRIBUTED_META_FILENAME,
            schema=(_META_SCHEMA, _EXTERNAL_META_SCHEMA, _TENSOR_ARRAY_META_SCHEMA),
        )
        platform = _reload_platform(
            meta["backend_type"],
            meta["platform"],
            backend_type=backend_type,
            execution_mode=execution_mode,
            platform=platform,
        )
        param_infos = meta["param_infos"]
        raw = meta["raw"]
        entry = meta_path.parent / "orchestration" / "host_orch.py"
        external = any(p.is_distributed for p in param_infos)
        arrays = any(p.array_extent is not None for p in param_infos)
        if arrays != (raw["schema"] == _TENSOR_ARRAY_META_SCHEMA):
            raise ValueError(f"Tensor arrays require distributed schema {_TENSOR_ARRAY_META_SCHEMA}")
        if arrays:
            if not entry.is_file() or raw.get("entry_digest") != _host_entry_digest(entry, param_infos):
                raise ValueError("Tensor array metadata disagrees with the generated HOST entry")
        elif raw["schema"] == _EXTERNAL_META_SCHEMA:
            if (
                not external
                or not entry.is_file()
                or raw.get("entry_digest") != _host_entry_digest(entry, param_infos)
            ):
                raise ValueError("External window parameter metadata disagrees with the generated HOST entry")
        elif (
            external
            or "entry_digest" in raw
            or (entry.is_file() and "\n_PYPTO_WINDOW_REQUIREMENTS = " in entry.read_text())
        ):
            raise ValueError(f"External windows require distributed schema {_EXTERNAL_META_SCHEMA}")
        output_indices = [i for i, p in enumerate(param_infos) if p.direction == ParamDirection.Out]
        # ``return_types`` contents are never inspected at runtime — only the
        # count matters (has_return = len(...) > 0), so placeholders suffice.
        return_types: list[Any] = [None] * meta["num_return_types"]
        persisted_dc = _distributed_config_from_dict(meta["raw"], meta_path)
        dc = persisted_dc if distributed_config is None else _copy_distributed_config(distributed_config)
        return cls(
            None,
            str(output_dir),
            backend_type=backend_type or meta["backend_type"],
            platform=platform or meta["platform"],
            distributed_config=dc,
            _param_infos=param_infos,
            _output_indices=output_indices,
            _return_types=return_types,
            _execution_capabilities=meta["execution_capabilities"],
        )

    @property
    def execution_capabilities(self) -> ExecutionCapabilities:
        """Artifact consumers declared at compilation, without initializing workers."""
        return self._execution_capabilities

    @overload
    def get_simpler_callable(self, entry: None = None) -> SimplerHostCallable: ...

    @overload
    def get_simpler_callable(self, entry: str) -> SimplerCallable: ...

    def get_simpler_callable(self, entry: str | None = None) -> SimplerHostCallable | SimplerCallable:
        """Export the generated HOST entry or a named CHIP entry for Simpler.

        Omitting the name loads the HOST entry, its optional intermediate
        allocator, the CHIP callables, and the SubWorker dependencies. Passing
        a name exports the CHIP callable and its native signature. The caller
        owns Worker construction, registration, arguments, and execution.
        """
        from pypto.runtime.runtime_base import chip_for_export  # noqa: PLC0415

        if entry is None:
            from pypto.runtime.distributed_runner import (  # noqa: PLC0415 -- optional runtime
                _assemble_chip_callables,
                _load_orch_entry,
                _load_required_callbacks,
                _load_sub_worker_fns,
                _requires_sdma,
            )

            host_entry, alloc_intermediates = _load_orch_entry(self.output_dir)
            chips, runtime_name, chip_sdma = _assemble_chip_callables(self, prefer_prebuilt=True)
            params, _, _ = self._get_metadata()
            required = _load_required_callbacks(self.output_dir)
            sub_workers = _load_sub_worker_fns(self.output_dir)
            # Abstract SubWorker modules contain only a raising guard.
            for name in required:
                sub_workers.pop(name, None)
            return SimplerHostCallable(
                entry=host_entry,
                alloc_intermediates=alloc_intermediates,
                parameter_names=tuple(param.name for param in params),
                chip_callables={
                    name: chip_for_export(
                        chip, self.platform, runtime_name, bool(chips.host_tensor_indices.get(name))
                    )
                    for name, chip in chips.items()
                },
                sub_workers=sub_workers,
                required_callbacks=frozenset(required),
                runtime_name=runtime_name,
                enable_sdma=_requires_sdma(host_entry, chip_sdma),
                _params=tuple(params),
            )

        from pypto.runtime._prebuilt import (  # noqa: PLC0415 -- optional runtime
            BINARY_MANIFEST,
            BuildKind,
            chip_directories,
            load_prebuilt,
        )

        kind = BuildKind.DISTRIBUTED
        chips = chip_directories(self.output_dir, kind)
        if entry not in chips:
            raise KeyError(f"Unknown CHIP entry {entry!r}; available entries: {', '.join(chips)}")

        if self._artifact_runtime is not None:
            chip, runtime, config = self._artifact_runtime.load()[entry]
        elif (self.output_dir / BINARY_MANIFEST).is_file():
            chip, runtime, config = load_prebuilt(self.output_dir, self.platform, kind)[entry]
        else:
            from pypto.runtime.device_runner import _compile_and_assemble  # noqa: PLC0415

            chip, runtime, config = _compile_and_assemble(chips[entry], self.platform)
        chip = chip_for_export(chip, self.platform, runtime, bool(config.get("host_tensor_indices")))
        return SimplerCallable(chip, runtime)

    @property
    def output_dir(self) -> Path:
        return self._output_dir

    @property
    def program(self) -> Program | None:
        """Post-pass IR, or ``None`` for a program reconstructed via :meth:`from_dir`."""
        return self._program

    @property
    def backend_type(self) -> BackendType:
        """Code generation backend stored with this artifact."""
        return self._backend_type

    @property
    def execution_mode(self) -> ExecutionMode:
        """Simulator or onboard execution for this artifact."""
        return _parse_platform(self._platform)[1]

    @property
    def platform(self) -> str:
        return self._platform

    def __str__(self) -> str:
        return str(self._output_dir)

    def __repr__(self) -> str:
        return f"DistributedCompiledProgram({self._output_dir!s})"

    def __fspath__(self) -> str:
        return str(self._output_dir)

    def _get_metadata(self) -> tuple[list[_ParamInfo], list[int], list[Any]]:
        if self._param_infos is None:
            if self._program is None:
                # Reload path with no pre-filled metadata — should not happen
                # (``from_dir`` always supplies it); guard rather than deref None.
                raise RuntimeError(
                    "DistributedCompiledProgram has neither live IR nor persisted param "
                    "metadata; reconstruct via DistributedCompiledProgram.from_dir()."
                )
            # Find the HOST orchestrator function (post-SSA names match the
            # generated Python code).
            host_orch = None
            for func in self._program.functions.values():
                if (
                    func.level is not None
                    and level_to_linqu_level(func.level) >= 3
                    and func.role is not None
                    and func.role == Role.Orchestrator
                ):
                    host_orch = func
                    break

            if host_orch is not None:
                self._param_infos, self._output_indices, self._return_types = _extract_func_param_infos(
                    host_orch, host_entry=True
                )
            else:
                self._param_infos, self._output_indices, self._return_types = _extract_param_infos(
                    self._program
                )
        assert self._output_indices is not None and self._return_types is not None
        return self._param_infos, self._output_indices, self._return_types

    def __call__(
        self,
        *args: CallArg,
        config: "RunConfig | None" = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...] | None:
        """Execute the distributed program via a Simpler L3 Worker.

        The optional ``config`` sets the one-shot worker's ring capacities
        (``ring_task_window``, ``ring_heap``, ``ring_dep_pool``) at startup. Its
        runtime-diagnostic DFX flags (``enable_dump_args`` / ``enable_pmu`` /
        ``enable_dep_gen`` / ``enable_scope_stats`` / ``enable_chip_swimlane``) are
        written per dispatch under ``<output_dir>/dfx_outputs/rank{r}/d{k}/``
        (``d{k}`` is the card's k-th dispatch, so multiple dispatches to one card
        keep separate artifacts). Onboard swimlane runs a dep-gen-only graph
        pass followed by a dep-gen-disabled timing pass and emits
        ``merged_swimlane_*.json`` per dispatch. Both passes execute the program
        and do not restore mutable arguments between them. Other compile-side
        fields are not consumed on the dispatch path.

        One-shot calls accept host ``torch.Tensor`` arguments only. A resident
        ``DeviceTensor`` needs the owner ``Buffer`` and provenance of the same
        live Worker; use :meth:`prepare`, allocate it through the returned
        ``DistributedWorker``, then call ``worker.run(...)``.
        """
        from pypto.runtime.distributed_runner import _execute_distributed  # noqa: PLC0415

        param_infos, output_indices, return_types = self._get_metadata()
        if any(p.array_extent is not None for p in param_infos):
            raise TypeError(
                "Tensor arrays require a prepared DistributedWorker or exported HOST callable. "
                "Bind each array, including Out arrays, to existing Simpler tensors."
            )
        if any(p.is_distributed for p in param_infos):
            raise TypeError(
                "Use a prepared DistributedWorker and pass a DomainTensor for each external window"
            )
        n_params = len(param_infos)
        n_inputs = n_params - len(output_indices)
        has_return = len(return_types) > 0
        return_style = has_return and len(args) == n_inputs

        if any(isinstance(arg, (DeviceTensor, StackedDeviceTensor)) for arg in args):
            raise TypeError(
                "One-shot DistributedCompiledProgram calls cannot accept DeviceTensor or "
                "StackedDeviceTensor: their Buffer/provenance must belong to the same prepared "
                "DistributedWorker. Use `with compiled.prepare() as worker:`, allocate with "
                "`worker.alloc_tensor()` / `worker.alloc_stacked_tensor()`, then call `worker.run(...)`."
            )

        if len(args) == n_params:
            all_args = bind_complete_args(args, param_infos, caller_name="DistributedCompiledProgram")
        elif return_style:
            all_args = self._build_full_args(args, param_infos, output_indices)
        else:
            expected = f"{n_params} (in-place)"
            if has_return:
                expected += f" or {n_inputs} (return)"
            raise TypeError(
                f"DistributedCompiledProgram expects {expected} arguments, got {len(args)}. "
                f"Parameters: {[p.name for p in param_infos]}"
            )

        # Validate and coerce one-shot host tensor args. Resident tensors are a
        # prepared-DistributedWorker-only calling convention (guarded above).
        coerced: list[torch.Tensor] = []
        for info, arg in zip(param_infos, all_args, strict=True):
            if not isinstance(arg, torch.Tensor):
                raise TypeError(
                    f"One-shot distributed programs only support host torch.Tensor parameters. "
                    f"Parameter {info.name!r} got {type(arg).__name__}"
                )
            coerced.append(arg)

        _execute_distributed(self, coerced, config)

        return collect_output_values(coerced, output_indices, return_style=return_style)

    def prepare(  # noqa: PLR0913 - callbacks and its alias represent one option
        self,
        config: "RunConfig | None" = None,
        *,
        extra_compiled: Sequence["DistributedCompiledProgram"] = (),
        persistent: bool = False,
        window_sources: Mapping[str, Sequence[BinaryIO | torch.Tensor]] | None = None,
        enable_sdma: bool = False,
        disable_pgo: bool = False,
        disable_pgo_for: Sequence[str] = (),
        callbacks: dict[str, Callable[..., Any]] | None = None,
        sub_worker_overrides: dict[str, Callable[..., Any]] | None = None,
        inherited_host_tensors: "Sequence[torch.Tensor | ReadOnlyHostTensor] | None" = None,
        startup_timeout_s: float | None = None,
        rdma_config: Any = None,
        l2_transport: str | None = None,
    ) -> "DistributedWorker":
        """Prepare a reusable L3 execution handle (setup once, dispatch many).

        Runs the expensive setup (``_compile_and_assemble``, generated-module
        loading, Simpler L3 Worker construction + registration +
        ``init()``) exactly once and returns a :class:`DistributedWorker` that
        dispatches many times on the held worker. The handle also exposes
        device-memory helpers (``alloc_tensor`` / ``malloc`` / ``copy_to`` /
        ``copy_from`` / ``free``) for building worker-resident
        :class:`DeviceTensor` buffers that survive across dispatches.

        Per-call inputs and outputs are reused-in-place **shared-memory** host
        ``torch.Tensor`` buffers (allocated before ``prepare()``) and/or
        worker-resident ``DeviceTensor`` arguments. Non-shared host tensors are
        rejected as direct dispatch arguments on both transports. Explicit
        ``alloc_tensor(init=...)``, ``copy_to`` and ``copy_from`` operations may
        still use ordinary contiguous CPU tensors: the runtime stages them
        through an owned POSIX shared-memory ``Buffer``.

        Args:
            config: Optional :class:`~pypto.runtime.RunConfig` specifying the ring
                capacities for this worker and every prepared program. Omitted
                sizes use Simpler defaults. Later dispatches may omit those
                settings or repeat matching values. To change capacities, prepare
                a new worker. Pass diagnostics and Calendar PGO mode at dispatch.
            extra_compiled: Additional compatible programs to prepare on the
                same L3 worker (multi-program serving — e.g. ``prefill`` prepares
                the worker and passes ``[decode]`` here so both share the worker
                and its device-resident KV cache). ``self`` is the *primary*
                program dispatched by ``rt(*args)``; the rest are dispatched via
                ``rt.run(other, *args)``. All must agree on platform, runtime,
                and device ids. Defaults to none (single-program).
            persistent: Retain each compiled program's CommDomains across
                dispatches. Simpler records each Run's use and preserves the
                contents of retained windows. The program manages signals,
                counters and data validity. By default domains expire at Run completion.
            window_sources: Runtime init keys mapped to binary files or contiguous CPU tensors,
                in domain rank order.
                Sources are copied only when a Host domain is created; the caller owns their lifetime.
            enable_sdma: Set to True to allow later registration of programs
                requiring SDMA if the initial programs do not require it.
                Request peer access with workspace_engines=("sdma",) on the
                domain and select the transport with l2_transport.
            disable_pgo: Disable Calendar caching and training for every chip function on
                an A5 or A5 simulator ``host_build_graph`` worker for diagnostics.
            disable_pgo_for: Disable Calendar caching and training for selected chip functions
                on the same targets. Each name matches a ``next_levels/<name>``
                directory in one or more prepared programs, including
                ``extra_compiled``. Unknown names raise ``ValueError``.
            callbacks: Bind a callable to a SubWorker by name — e.g. a real
                sampling closure. Abstract SubWorkers (declared with a ``...``
                body) are runtime-bound callback points and MUST be supplied
                here; a missing binding raises ``ValueError``. A callback may
                also replace a concrete SubWorker's generated body. Each name
                must be a sub-worker the program declares; an unknown name
                raises ``ValueError``. In multi-program mode the callbacks apply
                to every prepared program. With mailbox, callbacks supplied
                here inherit tensors placed in shared memory before startup.
                Direct MPI serializes the callback and copies captured tensors.
                Return MPI results through task arguments or reopen a shared
                mapping in the callback.
            sub_worker_overrides: Deprecated alias for ``callbacks``.
            inherited_host_tensors: Host ranges that predate the fork and that
                the caller **guarantees** are visible across processes — a
                ``MAP_SHARED`` mapping, whether torch's own shared memory or an
                external file mapping — and stay valid for the worker's lifetime.
                Listed ranges are named in place by ``copy_to`` / ``copy_from``
                instead of being staged through an owned shm ``Buffer``, which
                removes one full host-side copy of the payload. Passing a
                ``MAP_PRIVATE`` backing is unsupported and may upload stale or
                incorrect data; see :class:`DistributedWorker` for the full
                contract and for the warning emitted when the guarantee cannot
                be confirmed. An entry may be wrapped in
                :class:`~pypto.runtime.ReadOnlyHostTensor` when the backing is
                shared but not writable, which makes ``copy_from`` into it raise
                instead of faulting in the forked child.
            startup_timeout_s: Optional positive finite bound, in seconds, for
                the worker hierarchy to report startup readiness. ``None``
                keeps Simpler's default timeout.
            rdma_config: Optional Simpler ``RdmaConfig`` or its field mapping,
                applied to generated, persistent and external RDMA DEVICE domains.
                External domains may override it in ``create_comm_domain``.
            l2_transport: Use ``"mailbox"`` for local device pointers. Supplying callbacks
                selects mailbox by default to preserve fork-inherited state. Use ``"mpi"``
                to require Direct MPI and pass callback results through explicit outputs.

        Returns:
            A :class:`DistributedWorker`; use it as a context manager or call
            ``close()`` when done.
        """
        from pypto.runtime.distributed_runner import DistributedWorker  # noqa: PLC0415

        return DistributedWorker(
            [self, *extra_compiled],
            config,
            persistent=persistent,
            window_sources=window_sources,
            enable_sdma=enable_sdma,
            disable_pgo=disable_pgo,
            disable_pgo_for=disable_pgo_for,
            callbacks=callbacks,
            sub_worker_overrides=sub_worker_overrides,
            inherited_host_tensors=inherited_host_tensors,
            startup_timeout_s=startup_timeout_s,
            rdma_config=rdma_config,
            l2_transport=l2_transport,
        )

    @staticmethod
    def _build_full_args(
        input_args: tuple[CallArg, ...],
        param_infos: list[_ParamInfo],
        output_indices: list[int],
    ) -> list[CallArg]:
        output_set = set(output_indices)
        all_tensors: list[CallArg] = []
        input_idx = 0

        for i, info in enumerate(param_infos):
            if i in output_set:
                if info.shape is None:
                    raise ValueError(f"Cannot allocate output tensor {info.name!r}: no shape in IR")
                if any(d < 0 for d in info.shape):
                    raise ValueError(
                        f"Cannot allocate output tensor {info.name!r}: shape {info.shape} "
                        f"contains dynamic dimensions."
                    )
                torch_dtype = _to_torch_dtype(info.dtype)
                if torch_dtype is None:
                    raise ValueError(f"Unsupported dtype {info.dtype} for output tensor {info.name!r}")
                all_tensors.append(torch.zeros(info.shape, dtype=torch_dtype))
            else:
                all_tensors.append(input_args[input_idx])
                input_idx += 1

        return all_tensors
