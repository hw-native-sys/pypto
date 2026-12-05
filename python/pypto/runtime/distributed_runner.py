# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Execute L3 distributed programs via simpler Worker(level=3)."""

from __future__ import annotations

import ctypes
import importlib.util
import inspect
import json
import logging
import math
import os
import resource
import shutil
import sys
import threading
import time
import types
import uuid
import warnings
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, cast

import numpy as np
import torch

from . import tensor_arg
from .comm_domain import CommDomain, DomainBufferSpec, DomainState, DomainTensor, allocate_external_domain
from .communication_resources import (
    DEVICE_DOMAIN_CACHE_LIMIT_BYTES,
    DOMAIN_CONTEXT_RESERVE_BYTES,
    FREE_MEMORY_CACHE_DIVISOR,
    HOST_DESCRIPTOR_CACHE_DIVISOR,
    HOST_FRAME_CACHE_LIMIT_BYTES,
    entry_has_control_effects,
    load_domain_plan,
)
from .device_tensor import DeviceTensor, StackedDeviceTensor
from .distributed_args import entry_window_requirements, pack_window_args
from .runtime_base import Worker
from .window_sources import normalize_window_sources

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from simpler.buffer import Tensor as WireTensor
    from simpler.task_interface import TaskArgs

    from pypto.ir.distributed_compiled_program import DistributedCompiledProgram, DistributedConfig

    from .runner import RunConfig
    from .worker import RegistrationHandle


# ---------------------------------------------------------------------------
# simpler Tensor → torch.Tensor conversion
# ---------------------------------------------------------------------------

_DTYPE_MAP: dict[str, tuple[type[ctypes._CData], torch.dtype]] = {
    "FLOAT32": (ctypes.c_float, torch.float32),
    "FLOAT16": (ctypes.c_uint8, torch.float16),
    "BFLOAT16": (ctypes.c_uint8, torch.bfloat16),
    "INT8": (ctypes.c_int8, torch.int8),
    "INT16": (ctypes.c_int16, torch.int16),
    "INT32": (ctypes.c_int32, torch.int32),
    "INT64": (ctypes.c_int64, torch.int64),
    "UINT8": (ctypes.c_uint8, torch.uint8),
    # Simpler's FP4E2M1 element is one packed x2 byte; shapes/strides use carriers.
    "FP4E2M1": (ctypes.c_uint8, torch.uint8),
}


def validate_host_domain_runtime(orch: Any, *, initialized: bool = False) -> None:
    """Check Host APIs once while loading an artifact, before constructing a worker.

    Generated entries carry capability metadata; dispatch only binds sources and
    requests domains. Accepting an instance also supports older generated entries.
    """
    required = {"memory_source", "workspace_engines"}
    if initialized:
        required.add("initializer")
    for method in ("allocate_domain", "get_or_allocate_domain"):
        api = getattr(orch, method, None)
        if api is None or not required.issubset(inspect.signature(api).parameters):
            version = "#2939" if initialized else "#2913"
            raise RuntimeError(
                f"memory_source='host' requires Simpler Host-source communication domains "
                f"(simpler PR {version} or later); {method} must accept {sorted(required)}"
            )


def _resolve_persistent_window_reset(persistent: bool, reset_persistent_windows: bool | None) -> bool:
    """Resolve the retained-window reset policy.

    Args:
        persistent: Whether CommDomains are retained across dispatches.
        reset_persistent_windows: Explicit reset override. ``None`` enables
            reset only when persistent execution is enabled.

    Returns:
        Whether retained windows should be reset before reuse.

    Raises:
        ValueError: If reset is explicitly enabled without persistent execution.
    """
    if reset_persistent_windows is None:
        return persistent
    if reset_persistent_windows and not persistent:
        raise ValueError("DistributedWorker reset_persistent_windows=True requires persistent=True")
    return reset_persistent_windows


@dataclass
class _DispatchFrame:
    """Reusable pre-fork metadata owned until whole-parent retirement."""

    slot_id: int
    external_domains: tuple[CommDomain, ...] = ()
    in_use: bool = False
    tensors: dict[str, Any] = field(default_factory=dict[str, Any])
    keepalive: list[Any] = field(default_factory=list[Any])
    cleanup: list[Callable[[], None]] = field(default_factory=list[Callable[[], None]])
    handle: DistributedRunHandle | None = None
    abandoned: bool = False

    def clear(self) -> None:
        self.external_domains = ()
        self.tensors.clear()
        self.keepalive.clear()
        self.cleanup.clear()
        self.handle = None
        self.in_use = False
        self.abandoned = False


class DistributedRunHandle:
    """Completion handle returned by :meth:`DistributedWorker.submit`.

    The handle keeps its worker, immutable dispatch configuration, argument
    references, generated task arguments, and one bounded metadata frame alive
    until terminal completion. Waiting is idempotent and every waiter observes
    the same cached outcome.
    """

    def __init__(
        self,
        worker: DistributedWorker,
        native_handle: Any | None,
        frame: _DispatchFrame,
        dispatch_id: int,
        postprocess: Callable[[], None] | None = None,
        *,
        capture_directory: Path | None = None,
    ) -> None:
        self._owner_ref = weakref.ref(worker)
        self._worker: DistributedWorker | None = worker
        self._native_handle: Any | None = None
        self._native_run_id: int | None = None
        self._install_native_handle(native_handle)
        self._frame: _DispatchFrame | None = frame
        self._dispatch_id = dispatch_id
        self._postprocess = postprocess
        self._native_finalizes = False
        self._capture_directory = capture_directory
        self._cv = threading.Condition()
        self._wait_in_progress = False
        self._terminal = False
        self._error: BaseException | None = None
        self._error_observed = False

    @staticmethod
    def _deadline(timeout: float | None) -> float | None:
        if timeout is None:
            return None
        value = float(timeout)
        if value < 0 or not math.isfinite(value):
            raise ValueError("DistributedRunHandle timeout must be a non-negative finite number of seconds")
        return time.monotonic() + value

    @classmethod
    def _completed(
        cls,
        worker: DistributedWorker,
        error: BaseException | None = None,
        *,
        capture_directory: Path,
    ) -> DistributedRunHandle:
        handle = cls.__new__(cls)
        handle._owner_ref = weakref.ref(worker)
        handle._worker = worker
        handle._native_handle = None
        handle._native_run_id = None
        handle._frame = None
        handle._dispatch_id = 0
        handle._postprocess = None
        handle._capture_directory = capture_directory
        handle._cv = threading.Condition()
        handle._wait_in_progress = False
        handle._terminal = True
        handle._error = error
        handle._error_observed = False
        return handle

    @property
    def capture_directory(self) -> Path | None:
        """Root of this submission's chip-swimlane capture, or None when disabled.

        Read the artifacts after ``result()``. They survive worker close until a
        new worker starts a profiling session in the same output root.
        """
        return self._capture_directory

    @property
    def native_run_id(self) -> int | None:
        """Native tracing identity, when the runtime exposes one, even after retirement."""
        return self._native_run_id

    def _install_native_handle(self, native: Any) -> None:
        # Snapshot before publishing the live handle to the completion reaper.
        run_id = getattr(native, "_run_id", None)
        if type(run_id) is int:
            self._native_run_id = run_id
        self._native_handle = native

    @property
    def done(self) -> bool:
        """Whether the dispatch and its result publication are terminal."""
        with self._cv:
            if self._terminal:
                return True
            if self._wait_in_progress:
                return False
        try:
            self._result(timeout=0.0, observe_error=False)
        except TimeoutError:
            with self._cv:
                return self._terminal
        except BaseException:  # noqa: BLE001 - a failed dispatch is terminal
            with self._cv:
                if self._terminal:
                    return True
            raise
        return True

    def _mark_error_observed(self, enabled: bool) -> None:
        owner = self._owner_ref()
        if enabled and owner is not None and threading.current_thread() is not owner._completion_thread:
            owner._persistent_error_reported = True
            with owner._dispatch_cv:
                self._error_observed = True
                owner._unobserved_dispatch_errors.pop(self, None)

    def result(self, timeout: float | None = None) -> None:
        """Wait for completion and raise the cached dispatch error, if any.

        Args:
            timeout: Maximum wait in seconds. ``None`` waits without a deadline.

        Raises:
            TimeoutError: The dispatch did not complete before ``timeout``.
            ValueError: ``timeout`` is negative or non-finite.
            BaseException: The cached native or result-publication failure.
        """
        self._result(timeout, observe_error=True)

    def _result(self, timeout: float | None, *, observe_error: bool) -> None:
        """Observe completion without treating a status query as error delivery."""
        deadline = self._deadline(timeout)
        with self._cv:
            while not self._terminal and self._wait_in_progress:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise TimeoutError("DistributedRunHandle.result() timed out")
                self._cv.wait(timeout=remaining)
            if self._terminal:
                if self._error is not None:
                    self._mark_error_observed(observe_error)
                    raise self._error
                return
            self._wait_in_progress = True

        error: BaseException | None = None
        native_handle = self._native_handle
        try:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            if native_handle is None:
                raise RuntimeError("DistributedRunHandle lost its native handle before completion")
            native_handle.result(timeout=remaining)
        except BaseException as exc:  # noqa: BLE001 - terminal outcomes are cached
            finalized = getattr(native_handle, "finalized", None)
            native_terminal = getattr(native_handle, "_terminal", None)
            abandoned = getattr(native_handle, "_finalization_abandoned", False) is True
            if (
                not abandoned
                and finalized is not True
                and (
                    finalized is False
                    or isinstance(exc, TimeoutError)
                    or native_terminal is False
                    or (
                        isinstance(exc, (KeyboardInterrupt, SystemExit))
                        and native_handle is not None
                        and native_terminal is not True
                        and not native_handle.done
                    )
                )
            ):
                # An interrupted wait can leave native finalization and frame ownership pending.
                with self._cv:
                    self._wait_in_progress = False
                    self._cv.notify_all()
                raise
            error = exc

        worker = self._worker
        frame = self._frame
        # Simpler can publish a terminal error without confirming cancellation.
        # Its whole-worker close then owns physical reclamation, including reset buffers.
        abandoned = (frame is not None and frame.abandoned) or (
            getattr(native_handle, "_finalization_abandoned", False) is True
        )
        if worker is not None and frame is not None and not abandoned and not self._native_finalizes:
            try:
                worker._run_dispatch_cleanup(frame.cleanup)
            except BaseException as exc:  # noqa: BLE001 - cleanup is part of terminal publication
                if error is None:
                    error = exc
                elif error.__context__ is None:
                    error.__context__ = exc
        if error is None and self._postprocess is not None and not abandoned and not self._native_finalizes:
            try:
                self._postprocess()
            except BaseException as exc:  # noqa: BLE001 - terminal post-processing outcome
                error = exc

        # A domain-release waiter must see the retired (or abandoned) frame as soon as it sees the error.
        if worker is not None and frame is not None:
            worker._retire_dispatch_handle(self, frame, error, abandoned=abandoned)
        with self._cv:
            self._error = error
            self._terminal = True
            self._wait_in_progress = False
            self._native_handle = None
            self._postprocess = None
            self._frame = None
            self._worker = None
            self._cv.notify_all()
        if error is not None:
            self._mark_error_observed(observe_error)
            raise error

    def wait(self, timeout: float | None = None) -> None:
        """Wait for completion as an alias for :meth:`result`.

        Args:
            timeout: Maximum wait in seconds. ``None`` waits without a deadline.
        """
        self.result(timeout)


class _RetainedDomainLease:
    """Context-manager view that keeps its physical CommDomain alive."""

    def __init__(self, handle: Any) -> None:
        """Wrap a retained CommDomain handle without taking release ownership."""
        self._handle = handle

    def __enter__(self) -> Any:
        """Return the retained CommDomain handle to generated orchestration."""
        return self._handle

    def __exit__(self, *_exc: Any) -> bool:
        """Leave the generated scope without releasing the retained handle."""
        return False


# Reached only through function-scope lazy imports (pyright's unused analysis
# discounts cross-module references to private symbols).
def _tensor_from_continuous(ct: Any) -> torch.Tensor:  # pyright: ignore[reportUnusedFunction]
    """Convert a mapped wire arg (or legacy chip tensor) to torch, zero-copy.

    Current simpler Python SubWorkers receive ``MappedArg`` objects and expose
    the view origin through ``arg.buffer``. The explicit ``data`` pointer path
    is retained narrowly for older/direct chip-tensor callers.

    For dtypes that ``torch.from_numpy`` cannot accept directly (FP16/BF16),
    we view the buffer as raw bytes (uint8) and reinterpret with
    ``torch.Tensor.view(dtype)`` — a zero-copy bit-cast that preserves the
    shared-memory aliasing required for ``Out``/``InOut`` parameters.
    """
    # ``str(ct.dtype)`` yields ``"DataType.FLOAT32"``; strip the enum prefix
    # to match the bare type names used as keys in ``_DTYPE_MAP``.
    dtype_str = str(ct.dtype)
    dtype_key = dtype_str.rsplit(".", 1)[-1]
    if dtype_key.isdecimal():
        from simpler.task_interface import DataType  # noqa: PLC0415

        dtype_key = DataType(int(dtype_key)).name
    try:
        c_type, torch_dtype = _DTYPE_MAP[dtype_key]
    except KeyError as exc:
        raise TypeError(
            f"Unsupported simpler Tensor dtype: {dtype_str!r}. "
            f"Add an explicit mapping in _DTYPE_MAP. "
            f"Known dtypes: {sorted(_DTYPE_MAP)}"
        ) from exc

    n_elements = 1
    for s in ct.shapes:
        n_elements *= s

    # Compute the buffer length in units of c_type, then in elements of torch_dtype.
    element_bytes = ctypes.sizeof(c_type)
    torch_bytes = torch.tensor([], dtype=torch_dtype).element_size()
    n_c_elements = n_elements * torch_bytes // element_bytes

    if hasattr(ct, "buffer"):
        strides = tuple(int(s) for s in ct.strides)
        shapes = tuple(int(s) for s in ct.shapes)
        span = 1 + sum((shape - 1) * stride for shape, stride in zip(shapes, strides, strict=True))
        t = torch.frombuffer(ct.buffer, dtype=torch_dtype, count=span)
        return torch.as_strided(t, size=shapes, stride=strides)
    if not hasattr(ct, "data"):
        raise TypeError(
            "Expected a simpler MappedArg with .buffer or a legacy chip tensor with .data, "
            f"got {type(ct).__name__}"
        )

    arr = np.ctypeslib.as_array(ctypes.cast(ct.data, ctypes.POINTER(c_type)), shape=(n_c_elements,))
    # torch's stubs leave from_numpy's ndarray item-type parameter unresolved.
    t = torch.from_numpy(arr)  # pyright: ignore[reportUnknownMemberType]
    if t.dtype != torch_dtype:
        # view(dtype) reinterprets the bytes without copying — preserves shared memory.
        t = t.view(torch_dtype)
    return t.reshape(ct.shapes)


def _load_generated_module(path: Path) -> Any:
    """Dynamically load a generated Python module from *path*."""
    module_name = f"_pypto_generated.{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load generated module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    # Read source directly: a published artifact must never acquire __pycache__.
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    # Generated modules live only in ``sys.modules`` — there is no
    # ``_pypto_generated`` package on disk to re-import them by name. The
    # runtime cloudpickles every registered callable to derive its hashid
    # descriptor (runtime #891); without this, cloudpickle would serialize
    # functions from this module *by reference* and fail to re-import
    # ``_pypto_generated.<stem>`` (PicklingError). Force by-value pickling so
    # the function code travels inside the payload.
    #
    # Best-effort: cloudpickle is a ``simpler`` (runtime) dependency, absent in
    # lean codegen-only / unit-test environments. When it is missing the
    # callable-registration path that needs by-value pickling cannot run
    # either, so there is nothing to protect — skip the registration. The
    # import is local so plain ``import pypto`` never requires cloudpickle.
    try:
        import cloudpickle  # noqa: PLC0415

        cloudpickle.register_pickle_by_value(module)
    except ImportError:
        pass
    return module


def _run_directory(compiled: Any) -> Path:
    from ._artifact_runtime import runtime_output_directory  # noqa: PLC0415

    return runtime_output_directory(compiled)


def _collect_program_swimlane(compiled: Any, dfx_base: Path) -> None:
    artifact_fields = cast("dict[str, Any]", vars(compiled))
    if artifact_fields.get("_artifact_runtime") is None:
        _collect_l3_swimlane(compiled.output_dir, compiled.platform, dfx_base=dfx_base)
    else:
        _collect_l3_swimlane(
            artifact_fields["_artifact_runtime"].directory,
            compiled.platform,
            run_directory=_run_directory(compiled),
            dfx_base=dfx_base,
        )


# ---------------------------------------------------------------------------
# Setup steps shared by the one-shot ``_execute_distributed`` path and the
# reusable ``DistributedWorker`` handle. Keeping them as free functions lets
# both paths run identical, expensive setup (_compile_and_assemble, module load,
# Worker construction + registration) without duplicating it.
# ---------------------------------------------------------------------------


class _ChipCallables(dict[str, Any]):
    """Chip callables (or registered handles) with their tensor transfer contracts."""

    def __init__(self) -> None:
        super().__init__()
        self.host_tensor_indices: dict[str, frozenset[int]] = {}
        self.rank_columns: dict[str, tuple[Any, ...]] = {}

    @cached_property
    def buffer_module(self) -> Any:
        return importlib.import_module("simpler.buffer")

    def add(self, name: str, value: Any, config: dict[str, Any]) -> None:
        self[name] = value
        self.host_tensor_indices[name] = frozenset(config.get("host_tensor_indices", ()))


def prepare_rank_column(
    callables: dict[str, Any], worker: Any, key: str, source: Any, shape: tuple[int, ...]
) -> tuple[Sequence[Any], Sequence[Any]] | None:
    """Return (rank views, chip arguments), or None to use ordinary slicing.

    The views remain visible to the HOST program. Dispatch can use the same
    objects or prepacked descriptors for registered CPU storage. Each cache
    entry retains the worker, source (keeping its storage alive), registration
    handle, layout, and descriptors. Reuse requires the same worker, source,
    handle object, and layout: a new registration can have the same byte size
    but its descriptors must refer to the new handle.
    """
    if type(source) is StackedDeviceTensor and source.full_shape == shape:
        return source.shards, source.shards
    if (
        type(source) is not torch.Tensor
        or source.device.type != "cpu"
        or source.layout != torch.strided
        or source.requires_grad
        or source.is_quantized
        or source.is_nested
        or source.shape != shape
        or not source.is_contiguous()
        or source.numel() == 0
    ):
        return None

    views = source.unbind(0)
    registry = getattr(worker, "_fork_tensor_handles", None)
    if not isinstance(callables, _ChipCallables) or registry is None:
        return views, views
    storage = source.untyped_storage()
    base = storage.data_ptr()
    handle = registry.get(base)
    if handle is None or handle.nbytes != storage.nbytes():
        # The ordinary first dispatch registers the backing storage.
        return views, views
    layout = (shape, source.stride(), source.storage_offset(), source.dtype)
    old = callables.rank_columns.get(key)
    if old and old[0] is worker and old[1] is source and old[2] is handle and old[3] == layout:
        return views, old[4]
    wires = tuple(tensor_arg.make_tensor_arg(worker, view) for view in views)
    callables.rank_columns[key] = worker, source, handle, layout, wires
    return views, wires


def add_chip_tensor_arg(
    args: Any,
    worker: Any,
    tensor: Any,
    tag: Any,
    callables: dict[str, Any],
    name: str,
    index: int,
) -> None:
    """Pack a chip argument using the callee's emitted host-control contract."""
    if isinstance(callables, _ChipCallables) and index in callables.host_tensor_indices.get(name, ()):
        buffer = callables.buffer_module

        is_host = isinstance(tensor, torch.Tensor) and tensor.device.type == "cpu"
        if not is_host and _is_simpler_tensor(tensor):
            wire_type: type[WireTensor] = buffer.Tensor
            is_host = (
                isinstance(tensor, wire_type) and tensor.buffer.address_space == buffer.AddressSpace.HOST
            )
        if not is_host:
            raise ValueError(
                f"Chip {name!r} host control tensor slot {index} requires a CPU tensor or a HOST Tensor"
            )
        args.add_tensor(tensor_arg.make_tensor_arg(worker, tensor), tag, transfer=buffer.TensorTransfer.NONE)
    else:
        args.add_tensor(tensor_arg.make_tensor_arg(worker, tensor), tag)


def _assemble_chip_callables(
    compiled: DistributedCompiledProgram,
) -> tuple[dict[str, Any], str, bool]:
    """Build a ChipCallable for each chip-level task under ``next_levels/{name}/``.

    Driven entirely by the on-disk layout — each ``next_levels/{name}/`` that
    contains a ``kernel_config.py`` is a complete single-chip sub-build that
    :func:`_compile_and_assemble` consumes directly. This requires no live IR, so
    it works identically for a freshly-compiled program and one reconstructed via
    :meth:`DistributedCompiledProgram.from_dir` (the ``runtime_dir`` replay path).
    """
    artifact_runtime = vars(compiled).get("_artifact_runtime")
    from ._prebuilt import BINARY_MANIFEST, BuildKind, load_prebuilt  # noqa: PLC0415

    ready_entry = (
        any(p.is_distributed for p in (vars(compiled).get("_param_infos") or ()))
        and (compiled.output_dir / BINARY_MANIFEST).is_file()
    )
    if artifact_runtime is not None or ready_entry:
        chips = (
            artifact_runtime.load()
            if artifact_runtime is not None
            else load_prebuilt(compiled.output_dir, compiled.platform, BuildKind.DISTRIBUTED)
        )
        callables = _ChipCallables()
        for name, (chip_callable, _, config) in chips.items():
            callables.add(name, chip_callable, config)
        return (
            callables,
            next(iter(chips.values()))[1],
            any(bool(value[2].get("enable_sdma", False)) for value in chips.values()),
        )
    chip_callables = _ChipCallables()
    runtime_name: str | None = None
    enable_sdma = False
    next_levels_dir = compiled.output_dir / "next_levels"
    if next_levels_dir.is_dir():
        for chip_dir in sorted(next_levels_dir.iterdir()):
            if not (chip_dir / "kernel_config.py").exists():
                continue
            # Imported lazily — and only once there is a real chip to build — so
            # the "no chip-level tasks" error path below stays usable without the
            # heavy device_runner → simpler toolchain import.
            from pypto.runtime.device_runner import _compile_and_assemble  # noqa: PLC0415

            chip_callable, chip_runtime, chip_runtime_config = _compile_and_assemble(
                chip_dir, compiled.platform
            )
            chip_callables.add(chip_dir.name, chip_callable, chip_runtime_config)
            enable_sdma = enable_sdma or bool(chip_runtime_config.get("enable_sdma", False))
            if runtime_name is None:
                runtime_name = chip_runtime
            elif chip_runtime != runtime_name:
                raise RuntimeError(
                    f"Inconsistent runtime across next_levels/ sub-builds in {next_levels_dir}: "
                    f"{runtime_name!r} (earlier chip) vs {chip_runtime!r} (chip {chip_dir.name!r}). "
                    f"All chip-level tasks in one distributed build must share a single runtime."
                )

    if not chip_callables:
        raise RuntimeError(
            f"No chip-level tasks found in {next_levels_dir} (expected one or more "
            f"next_levels/<name>/ sub-builds each containing a kernel_config.py)."
        )
    # Non-empty chip_callables guarantees the loop set runtime_name at least once.
    assert runtime_name is not None
    return chip_callables, runtime_name, enable_sdma


# Sentinel attribute that DistributedCodegen sets on the generated host
# orchestrator function (``<name>._pypto_distributed_entry = True``). The entry
# is resolved by this marker rather than by function name, so renaming the
# ``@pl.jit.host`` orchestrator does not break dispatch (issue #1678). Keep in
# sync with ``EmitEntryMarker`` in src/codegen/distributed/distributed_codegen.cpp.
_ENTRY_MARKER = "_pypto_distributed_entry"


def _load_orch_entry(output_dir: Path) -> tuple[Any, Any]:
    """Load the generated ``host_orch.py`` and return ``(entry_fn, alloc_fn)``.

    The dispatch entry is the unique module-level function carrying the
    ``_pypto_distributed_entry`` marker emitted by codegen — resolution never
    depends on the function's Python name (issue #1678).

    ``alloc_fn`` is the optional ``_alloc_intermediates(tensors)`` that
    pre-allocates HOST-level scratch tensors (``None`` when absent).
    """
    orch_path = output_dir / "orchestration" / "host_orch.py"
    if not orch_path.exists():
        raise FileNotFoundError(
            f"Generated orchestration not found at {orch_path}. Did the codegen produce distributed output?"
        )
    orch_module = _load_generated_module(orch_path)

    entry_candidates = [
        obj
        for name in dir(orch_module)
        if isinstance((obj := getattr(orch_module, name)), types.FunctionType)
        and getattr(obj, "__module__", None) == orch_module.__name__
        and getattr(obj, _ENTRY_MARKER, False)
    ]
    if len(entry_candidates) != 1:
        found = [fn.__name__ for fn in entry_candidates]
        raise RuntimeError(
            f"Expected exactly one entry function marked with `{_ENTRY_MARKER}` in "
            f"{orch_path}, found {len(entry_candidates)}: {found}. The generated "
            f"orchestration module is malformed — regenerate via distributed codegen."
        )
    entry_fn = entry_candidates[0]
    if getattr(entry_fn, "_requires_host_domain", False):
        from simpler.orchestrator import Orchestrator  # noqa: PLC0415

        validate_host_domain_runtime(
            Orchestrator, initialized=bool(getattr(entry_fn, "_window_source_keys", ()))
        )

    alloc_fn = getattr(orch_module, "_alloc_intermediates", None)
    return entry_fn, alloc_fn


def _call_alloc_intermediates(alloc_fn: Any, tensors: dict[str, Any], world_size: int) -> None:
    """Invoke the generated ``_alloc_intermediates``, passing ``world_size`` only if it
    accepts it.

    Codegen emits ``_alloc_intermediates(tensors, world_size=1)`` so it can size the
    per-rank comm ordering tokens, but the one-argument form must keep working: a
    ``build_output/`` directory produced by an older pypto is replayable via
    :meth:`DistributedCompiledProgram.from_dir`, and callers may inject their own
    allocator. Probing the signature (rather than catching :class:`TypeError` around the
    call) keeps a ``TypeError`` raised *inside* the allocator from being mistaken for a
    signature mismatch and silently retried.
    """
    try:
        params = dict(inspect.signature(alloc_fn).parameters)
    except (TypeError, ValueError):  # builtin / C callable with no introspectable signature
        params = {}
    takes_world_size = "world_size" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if takes_world_size:
        alloc_fn(tensors, world_size=world_size)
    else:
        alloc_fn(tensors)


def _load_sub_worker_fns(output_dir: Path) -> dict[str, Any]:
    """Load SubWorker callables from ``sub_workers/*.py`` (keyed by file stem)."""
    sub_worker_fns: dict[str, Any] = {}
    sub_workers_dir = output_dir / "sub_workers"
    if sub_workers_dir.exists():
        for py_file in sorted(sub_workers_dir.glob("*.py")):
            mod = _load_generated_module(py_file)
            fn_name = py_file.stem
            fn = getattr(mod, fn_name, None)
            if fn is not None:
                sub_worker_fns[fn_name] = fn
    return sub_worker_fns


def _load_required_callbacks(output_dir: Path) -> set[str]:
    """Names of abstract SubWorkers that MUST be bound via ``callbacks={...}``.

    Read from the ``sub_workers/__required__.json`` manifest emitted by codegen
    for ``...``-body SubWorkers. Missing manifest ⇒ no required callbacks.
    """
    manifest = output_dir / "sub_workers" / "__required__.json"
    if not manifest.exists():
        return set()
    return set(json.loads(manifest.read_text()))


def _construct_worker(
    dc: DistributedConfig,
    platform: str,
    runtime_name: str,
    num_sub: int,
    enable_sdma: bool = False,
    startup_timeout_s: float | None = None,
) -> Any:
    """Construct a simpler ``Worker(level=3)`` from the distributed config."""
    if startup_timeout_s is not None and (not math.isfinite(startup_timeout_s) or startup_timeout_s <= 0):
        raise ValueError(
            "DistributedWorker startup_timeout_s must be a positive finite number of seconds, "
            f"got {startup_timeout_s!r}"
        )

    from simpler.worker import (  # noqa: PLC0415
        Worker,
    )

    worker_config: dict[str, Any] = {
        "level": 3,
        "device_ids": dc.device_ids,
        "num_sub_workers": num_sub,
        "platform": platform,
        "runtime": runtime_name,
        "enable_sdma": enable_sdma,
    }
    if startup_timeout_s is not None:
        worker_config["startup_timeout_s"] = startup_timeout_s
    return Worker(**worker_config)


def _close_local_worker(w: Any) -> None:
    """Close a locally owned Worker, retrying incomplete Simpler cleanup once.

    Simpler keeps failed cleanup-journal entries for the next ``close()`` call.
    Local workers are not returned to the user, so give transient cleanup one
    bounded retry here while still surfacing a persistent failure.
    """
    try:
        w.close()
    except BaseException as first_error:  # noqa: BLE001 - cleanup can preserve control-flow failures
        try:
            w.close()
        except BaseException:  # noqa: BLE001 - surface the retry outcome
            raise
        if not isinstance(first_error, Exception):
            # Cleanup completed, but KeyboardInterrupt/SystemExit must remain
            # visible when there is no earlier operation failure to preserve.
            raise


def _close_local_worker_after_error(w: Any, operation: str) -> None:
    """Best-effort cleanup without replacing an active operation failure."""
    try:
        _close_local_worker(w)
    except BaseException:  # noqa: BLE001 - preserve the primary failure below
        logger.exception(
            "%s failed; Worker cleanup was interrupted or still failed after one retry",
            operation,
        )


def _register_callables(
    w: Any, sub_worker_fns: dict[str, Any], chip_callables: dict[str, Any]
) -> tuple[dict[str, int], dict[str, int]]:
    """Register SubWorker + Chip callables before ``w.init()``.

    Both must happen before ``w.init()`` so the L3 fork inherits the registry
    via COW (runtime PR #710); the emitted host_orch then dispatches via cids —
    ``orch.submit_sub(sub_ids[name], …)`` / ``orch.submit_next_level(callables[name], …)``.
    """
    # ``w.register`` returns an opaque ``CallableHandle`` (runtime #891); typed
    # ``Any`` here and threaded straight back into ``submit_sub`` /
    # ``submit_next_level``, which accept the handle.
    sub_ids: dict[str, Any] = {name: w.register(fn) for name, fn in sub_worker_fns.items()}
    chip_cids = _ChipCallables()
    for name, cc in chip_callables.items():
        chip_cids[name] = w.register(cc)
    if isinstance(chip_callables, _ChipCallables):
        chip_cids.host_tensor_indices = chip_callables.host_tensor_indices.copy()
    return sub_ids, chip_cids


def _check_callback_arity(name: str, fn: Callable[..., Any]) -> None:
    """Validate that a user callback can be invoked as ``fn(args)``.

    SubWorker callables receive a single ``MappedArgs`` positional argument. A
    callback that cannot accept exactly one positional arg is almost certainly
    the wrong function — reject it with a clear error instead of failing deep
    inside dispatch with an opaque ``TypeError``.
    """
    if not callable(fn):
        raise TypeError(f"callback for SubWorker '{name}' is not callable: {fn!r}")
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return  # builtins / C callables expose no signature — skip the check
    try:
        sig.bind(object())  # one positional arg, like the runtime's fn(args)
    except TypeError as exc:
        raise TypeError(
            f"callback for SubWorker '{name}' must accept a single positional "
            f"argument fn(args: MappedArgs); got signature {sig}."
        ) from exc


def _coalesce_callbacks(
    callbacks: dict[str, Callable[..., Any]] | None,
    sub_worker_overrides: dict[str, Callable[..., Any]] | None,
) -> dict[str, Callable[..., Any]] | None:
    """Merge the deprecated ``sub_worker_overrides`` alias into ``callbacks``.

    ``callbacks`` takes precedence on name collisions. Returns ``None`` when both
    are empty so downstream ``or {}`` handling stays simple.
    """
    if sub_worker_overrides is None:
        return callbacks
    warnings.warn(
        "sub_worker_overrides is deprecated; use callbacks= instead.",
        DeprecationWarning,
        stacklevel=3,
    )
    return {**sub_worker_overrides, **(callbacks or {})}


def _bind_sub_workers(
    loaded: dict[str, Any],
    callbacks: dict[str, Callable[..., Any]] | None,
    required: set[str],
) -> dict[str, Any]:
    """Bind user callbacks onto the codegen-loaded SubWorker set (by name).

    Each callback replaces the generated module for an existing SubWorker.

    - Unknown names are rejected: binding a name the program does not declare
      would register an unused callable while the orchestrator kept calling the
      generated module (a silent no-op, usually a typo).
    - Abstract SubWorkers (``...`` body, listed in *required*) MUST be bound —
      their generated module only raises. A missing binding is reported here, at
      prepare time, rather than at dispatch.
    """
    callbacks = callbacks or {}
    unknown = sorted(set(callbacks) - set(loaded))
    if unknown:
        raise ValueError(
            f"callbacks names {unknown} are not sub-workers of this program. "
            f"Available sub-workers: {sorted(loaded)}."
        )
    missing = sorted(required - set(callbacks))
    if missing:
        raise ValueError(
            f"SubWorkers {missing} are runtime-bound callbacks (declared with a "
            f"`...` body) and must be supplied via callbacks={{...}}."
        )
    for name, fn in callbacks.items():
        _check_callback_arity(name, fn)
    return {**loaded, **callbacks}


def _make_call_config(
    dc: DistributedConfig,
    run_config: RunConfig | None = None,
    *,
    dfx_base: Path | None = None,
    co_enable_swimlane_dep_gen: bool = True,
) -> Any:
    """Build a simpler ``CallConfig`` from the distributed config.

    The ``aicpu_thread_num`` baseline always comes from the
    program's :class:`DistributedConfig`. When *run_config* is given, its
    per-task ring-sizing overrides (``ring_task_window`` / ``ring_heap`` /
    ``ring_dep_pool``, each a scalar or a per-ring list of 4 ints) are overlaid
    on top, so a single L3 dispatch can size the
    runtime's ring buffers without mutating the prepared program's shared
    config. ``None`` (the default) leaves the baseline untouched and the runtime
    applies its own compile-time default.

    DFX diagnostics (``enable_dump_args`` / ``enable_pmu`` / ``enable_dep_gen``
    / ``enable_scope_stats`` / ``enable_chip_swimlane``) are likewise read from
    *run_config* and written to the shared ``config`` the host_orch chip dispatch
    forwards to every ``orch.submit_next_level``; their artifacts land under
    *dfx_base* (``<output_dir>/dfx_outputs``). By default,
    ``enable_chip_swimlane`` co-enables dep_gen so a single dispatch still has the
    task graph needed by the converter. Onboard L3 callers use a two-pass
    graph/timing protocol and set *co_enable_swimlane_dep_gen* false while
    building the clean timing pass.

    Args:
        dc: The program's distributed configuration (baseline).
        run_config: Optional per-dispatch :class:`RunConfig` whose ``ring_*`` and
            DFX overrides are applied. ``None`` means no override.
        dfx_base: Directory under which DFX artifacts are written
            (``<output_dir>/dfx_outputs``). Required whenever *run_config*
            enables a DFX flag; created if missing.
        co_enable_swimlane_dep_gen: Whether swimlane implicitly enables
            dep_gen. The onboard graph pass and simulator single-pass use the
            default; the onboard clean timing pass disables it.

    Returns:
        A fresh simpler ``CallConfig``.

    Raises:
        ValueError: a DFX flag is enabled but *dfx_base* is ``None``.
    """
    from simpler.task_interface import (  # noqa: PLC0415
        CallConfig,
    )

    call_config = CallConfig()
    call_config.aicpu_thread_num = dc.aicpu_thread_num
    if run_config is not None:
        from .runner import _apply_ring_overrides  # noqa: PLC0415

        _apply_ring_overrides(call_config, run_config)

        dfx = run_config.dfx_options()
        if dfx.any():
            if dfx_base is None:
                raise ValueError("_make_call_config: dfx_base is required when a DFX flag is enabled on L3")
            dfx_base.mkdir(parents=True, exist_ok=True)
            call_config.enable_dump_args = dfx.enable_dump_args
            call_config.enable_pmu = dfx.enable_pmu
            # Swimlane needs ``deps.json`` so the converter can resolve task
            # arrows / kernel names. Onboard one-shot and prepared paths run a
            # clean two-pass (pass 1 dep_gen → deps.json, pass 2 swimlane → clean
            # records) and set ``co_enable_swimlane_dep_gen=False`` on the timing
            # pass so dep_gen does not perturb it. Simulator and direct
            # single-pass builders keep the default co-enable behavior.
            # ``enable_chip_swimlane`` is a collection level (0-4), so the
            # ``or``/``and`` chain can yield an int; the
            # ``CallConfig.enable_dep_gen`` pybind setter only accepts ``bool``.
            # Wrap in ``bool(...)`` to avoid a TypeError.
            call_config.enable_dep_gen = bool(
                dfx.enable_dep_gen or (co_enable_swimlane_dep_gen and dfx.enable_chip_swimlane)
            )
            call_config.enable_scope_stats = dfx.enable_scope_stats
            call_config.enable_chip_swimlane = dfx.enable_chip_swimlane
            # Base dir shared by every chip; the runtime namespaces it per
            # dispatch (``<dfx_base>/rank{worker}/d{k}``) so per-dispatch
            # artifacts (pmu.csv, deps.json, chip_swimlane_records.json, ...) don't
            # overwrite each other — even when one card runs multiple dispatches.
            call_config.output_prefix = str(dfx_base)
    return call_config


def _run_l3_swimlane_two_pass(
    dc: DistributedConfig,
    config: RunConfig,
    dfx_base: Path,
    run_pass: Callable[[Any], None],
) -> None:
    """Capture the L3 task graph, then run a dep-gen-free timing pass.

    ``run_pass`` owns the execution lifecycle: the one-shot path creates a
    fresh Worker for each call, while a prepared ``DistributedWorker`` reuses
    its existing Worker and waits on a submitted run handle.

    The two passes are two runs, and the ChipWorker child numbers its capture
    directories per process — so the graph pass's ``deps.json`` and the timing
    pass's records land in *different* ``rank{r}/d{k}`` directories. The DFX
    marker counter mirrors that process-scoped numbering
    (:func:`_reset_dfx_dispatch_state`), so each pass is marked where it lands.
    :func:`_collect_l3_swimlane` still pairs the two captures from the child's
    identity sidecars; without that pairing the converter sees no task graph and
    renders a swimlane with no dependency edges.

    Both calls execute the program. As with the existing one-shot L3 protocol,
    mutable arguments are not snapshotted or restored between passes.
    """
    import dataclasses  # noqa: PLC0415

    from .bench import (  # noqa: PLC0415
        _L3_SWIMLANE_GRAPH_BEGIN,
        _L3_SWIMLANE_GRAPH_END,
        _L3_SWIMLANE_TIMING_BEGIN,
        _L3_SWIMLANE_TIMING_END,
    )

    print(
        "[swimlane] L3 swimlane enabled -> running the dispatch twice "
        "(dep_gen perturbs timing, so the graph and the timing are captured separately):"
    )
    print("[swimlane] run 1/2: capturing the per-dispatch task graph (deps.json); its timing is discarded.")
    deps_cfg = dataclasses.replace(
        config,
        enable_chip_swimlane=0,
        enable_dep_gen=True,
        enable_pmu=0,
        enable_scope_stats=False,
        enable_dump_args=0,
    )
    print(_L3_SWIMLANE_GRAPH_BEGIN, file=sys.stderr, flush=True)
    run_pass(_make_call_config(dc, deps_cfg, dfx_base=dfx_base))
    print(_L3_SWIMLANE_GRAPH_END, file=sys.stderr, flush=True)

    print("[swimlane] run 2/2: measuring clean per-task timing (these are the reported numbers).")
    # ``benchmark`` and pypto-lib's resident benchmark capture fd 2 around the
    # prepared worker. Bracketing the blocking timing run lets their shared
    # parser retain its child-process STRACE records while discarding graph-pass
    # records, even when each pass has a data-dependent dispatch count.
    print(_L3_SWIMLANE_TIMING_BEGIN, file=sys.stderr, flush=True)
    timing_cfg = dataclasses.replace(config, enable_dep_gen=False)
    run_pass(_make_call_config(dc, timing_cfg, dfx_base=dfx_base, co_enable_swimlane_dep_gen=False))
    print(_L3_SWIMLANE_TIMING_END, file=sys.stderr, flush=True)


# A dispatch's DFX artifacts live at ``<dfx_base>/<rank label>/d{k}``. The
# producer (the ChipWorker child) and the consumers (``_clear_dfx_dispatch_dirs``,
# ``_collect_l3_swimlane``) must agree on that scheme, and drift between them is
# *silent* — a glob that no longer matches simply clears/converts nothing rather
# than raising. The globs below are what the two consumers share; the label
# builder names this side's half of the contract in one place.
_RANK_DIR_GLOB = "rank*"
_DISPATCH_DIR_GLOB = "d[0-9]*"

# Written by ``_submit_chip`` into each dispatch dir and read back by
# ``_collect_l3_swimlane``. ``rank{w}/d{k}`` records *where* a dispatch ran but not
# *what* it ran, and a kernel's ``func_id`` only means something within one
# ``next_levels/<program>`` — so naming a dispatch's tasks needs this marker
# (issue #2169).
_DISPATCH_PROGRAM_FILE = "dispatch_program.json"
_CLOSED_SWIMLANE_SESSION = ".pypto-swimlane-closed"

# Written by the ChipWorker child into every capture directory it creates. The
# child numbers captures per *process* (``local_capture_index``), not per run, so
# the swimlane two-pass files its graph capture and its timing capture under
# different ``d{k}`` directories. This sidecar is what pairs them back together
# (:func:`_pair_graph_capture`); it is absent on an older runtime, which numbered
# both passes alike and needs no pairing.
_DISPATCH_IDENTITY_FILE = "dispatch_identity.json"

# The dep_gen pass's task graph. The converter needs it for dependency edges and
# defaults to the one beside the records — which the two-pass split apart.
_DEPS_JSON_FILE = "deps.json"


def _dfx_rank_label(worker: int) -> str:
    """Directory name namespacing one card's DFX artifacts.

    Every dispatch names a concrete chip by the time it reaches here (see
    :func:`_resolve_chip_worker`), so the label is always the chip's own rank
    and matches :data:`_RANK_DIR_GLOB`.
    """
    return f"rank{worker}"


def _resolve_chip_worker(orch: Any, worker: int | None) -> int:
    """Pick the chip a dispatch runs on.

    A ``device=``-pinned dispatch arrives with its rank and is returned as is.
    A comm-less dispatch arrives as ``None``: it expresses no affinity, but the
    runtime requires an exact target — simpler #1436 made ``worker`` a required,
    non-negative NEXT_LEVEL id and removed the "unconstrained" mode where the
    scheduler picked an idle worker itself. Those dispatches are handed out
    round-robin over the program's chips in submit order, so a host_orch with
    one comm-less dispatch per chip still spreads across them (and does so
    deterministically, unlike the old idle-pool pick).

    The chip count is stamped on ``orch`` by ``_dispatch.orch_fn``; without it
    (a caller that bypassed ``orch_fn``) every comm-less dispatch falls back to
    chip 0, which always exists.
    """
    if worker is not None:
        return worker
    chip_count = max(1, int(getattr(orch, "_pypto_chip_count", 1)))
    seq = getattr(orch, "_pypto_commless_seq", None)
    if seq is None:
        seq = 0
    orch._pypto_commless_seq = seq + 1
    return seq % chip_count


def _reset_dfx_dispatch_state(
    orch: Any,
    chip_cids: dict[str, Any],
    *,
    dispatch_idx: dict[str, int] | None = None,
) -> None:
    """Install the dispatch state :func:`_submit_chip` reads off ``orch``.

    ``_dfx_dispatch_idx`` numbers each card's dispatches ``d0, d1, ...`` and must
    mirror the ChipWorker child's ``local_capture_index``, which spans the
    *process*. Callers on a long-lived child (prepared and persistent workers)
    therefore pass the worker-owned dict here so the numbering continues across
    runs; the one-shot path, which forks a fresh child per pass, passes nothing
    and gets a fresh counter. Reset when the child resets.

    ``_dfx_chip_names`` reverses the registered ``callables`` mapping so
    ``_submit_chip`` can name the L2 program behind an otherwise opaque
    ``CallableHandle``. Keyed by ``id()``: the handle is not required to be
    hashable, and ``chip_cids`` holds every one alive for the whole run, so the
    ids are stable and unique.
    """
    orch._dfx_dispatch_idx = {} if dispatch_idx is None else dispatch_idx
    orch._dfx_chip_names = {id(cid): name for name, cid in chip_cids.items()}


def _record_dispatch_program(orch: Any, callable_id: Any, disp_dir: Path) -> None:
    """Record which L2 program a dispatch runs, for the swimlane post-pass.

    A kernel's ``func_id`` is a per-L2-program namespace — every
    ``next_levels/<program>/kernel_config.py`` numbers its kernels from 0 — so
    labelling a dispatch's records requires knowing the program that produced
    them. This wrapper is the only place that sees both the dispatch directory
    and the callable being dispatched, so it stamps the pairing on disk
    (:data:`_DISPATCH_PROGRAM_FILE`) for :func:`_collect_l3_swimlane` to read
    back. Going through the filesystem keeps the two halves independent of where
    the runtime places the L3 orchestrator, and the marker is rewritten
    identically by both swimlane passes.

    Best-effort: a marker that cannot be written costs kernel labels, never the
    run. Silent when the caller bypassed :func:`_reset_dfx_dispatch_state` and
    left no name table on ``orch``.
    """
    name = getattr(orch, "_dfx_chip_names", {}).get(id(callable_id))
    if name is None:
        return
    try:
        disp_dir.mkdir(parents=True, exist_ok=True)
        (disp_dir / _DISPATCH_PROGRAM_FILE).write_text(json.dumps({"program": name}), encoding="utf-8")
    except OSError as e:
        print(
            f"Could not record the dispatch program for {disp_dir} ({type(e).__name__}: {e}); "
            "its swimlane falls back to anonymous task labels unless the build has a single "
            "L2 program"
        )


# Called from generated host_orch.py code (pyright cannot see those references).
def _submit_chip(  # pyright: ignore[reportUnusedFunction]
    orch: Any,
    callable_id: Any,
    task_args: Any,
    config: Any,
    worker: int | None,
    *,
    ccu_bindings: list[Any] | tuple[Any, ...] | None = None,
) -> Any:
    """``orch.submit_next_level`` that stamps each dispatch's DFX directory.

    The runtime path helpers root every diagnostic artifact at a fixed filename
    under ``output_prefix`` (``<prefix>/pmu.csv`` etc.), so any two dispatches
    sharing one prefix clobber each other. Namespacing by card alone is not
    enough: one card may receive several dispatches in a single host_orch run
    (pipeline stages, expert kernels, or genuinely different chip programs all
    pinned to the same ``device``), and each re-init+finalize of the runtime's
    per-run collector rewrites the fixed-name file.

    The ChipWorker child applies that ``rank{worker}/d{k}`` split itself, so
    this wrapper only derives the same directory — for the marker below and the
    offline post-pass — and forwards ``config`` untouched.

    ``k`` comes from a per-card counter on ``orch`` that mirrors the child's own
    ``local_capture_index``. Both are process-scoped: a prepared or persistent
    worker carries the counter across runs, while a one-shot worker — which
    forks a fresh child for each pass — starts it over. The marker
    :func:`_record_dispatch_program` stamps therefore lands in the same
    ``rank{w}/d{k}`` the child files that capture under, on the graph pass of a
    swimlane two-pass; :func:`_collect_l3_swimlane` still resolves it through the
    capture pairing.

    When DFX is off (``output_prefix`` unset) the call is forwarded unchanged.

    The codegen routes every chip dispatch through this wrapper — a rank-pinned
    dispatch passes its rank, a comm-less one passes ``None`` and is resolved by
    :func:`_resolve_chip_worker`. Resolution happens before the DFX namespacing
    so the artifacts land under the chip that actually ran the dispatch.
    """
    if ccu_bindings:
        # Every participating rank must have a prepared CCU registration before submission.
        raise NotImplementedError(
            "CCU domain binding ABI v2 is codegen-only; PyPTO runtime integration is pending"
        )
    worker = _resolve_chip_worker(orch, worker)
    base = config.output_prefix
    if not base:
        return orch.submit_next_level(callable_id, task_args, config, worker=worker)
    idx_map = getattr(orch, "_dfx_dispatch_idx", None)
    if idx_map is None:
        # Defensive: a caller that bypassed ``orch_fn`` (no reset) still gets
        # per-card isolation, just without a guaranteed two-pass match.
        idx_map = orch._dfx_dispatch_idx = cast("dict[str, int]", {})
    rank_label = _dfx_rank_label(worker)
    k = idx_map.get(rank_label, 0)
    _record_dispatch_program(orch, callable_id, Path(f"{base}/{rank_label}/d{k}"))
    handle = orch.submit_next_level(callable_id, task_args, config, worker=worker)
    # Advance only once the submit is accepted. A synchronous rejection creates
    # no capture, so counting it would leave every later marker one directory
    # ahead of the child's own numbering -- self-correcting when the counter was
    # reset per run, permanent now that a prepared worker carries it across
    # runs. The marker already at ``d{k}`` is overwritten by the next submit.
    idx_map[rank_label] = k + 1
    return handle


def _clear_dfx_dispatch_dirs(dfx_base: Path) -> None:
    """Remove stale dispatch directories for DFX calls that reuse a flat output prefix."""
    if not dfx_base.is_dir():
        return
    for rank_dir in dfx_base.glob(_RANK_DIR_GLOB):
        if not rank_dir.is_dir():
            continue
        for disp_dir in rank_dir.glob(_DISPATCH_DIR_GLOB):
            if disp_dir.is_dir():
                shutil.rmtree(disp_dir, ignore_errors=True)


def _read_dispatch_program(disp_dir: Path) -> str | None:
    """Name of the L2 program that ran this dispatch, or ``None`` if unrecorded.

    Reads back the marker :func:`_record_dispatch_program` wrote. A missing or
    malformed marker is not an error — it only means the labels for this dispatch
    cannot be resolved (see :func:`_collect_l3_swimlane`).
    """
    marker = disp_dir / _DISPATCH_PROGRAM_FILE
    if not marker.exists():
        return None
    try:
        program = json.loads(marker.read_text(encoding="utf-8"))["program"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return str(program)


def _read_dispatch_identity(disp_dir: Path) -> dict[str, Any] | None:
    """The child's identity sidecar for this capture, or ``None`` if unusable.

    Absent on a runtime that predates the sidecar, and best-effort like every
    other marker here: an unreadable one costs the graph/timing pairing, never
    the run.
    """
    try:
        identity = json.loads((disp_dir / _DISPATCH_IDENTITY_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return cast("dict[str, Any]", identity) if isinstance(identity, dict) else None


def _pair_rank_captures(rank_dir: Path) -> dict[Path, Path]:
    """Map each of this card's timing captures to the capture holding its task graph.

    The two swimlane passes are two runs, and the child numbers captures per
    process — so the ``deps.json`` the converter needs for dependency edges sits
    in a *different* ``d{k}`` than the records. The identity sidecars say which
    run each capture came from and which callable it ran, which is enough to pair
    them *only* when both passes issued the same dispatches: ``run_id`` differs
    across passes, and ``local_capture_index`` counts captures per process, so
    nothing in a single sidecar identifies a dispatch across runs on its own.

    So pair whole runs, not individual captures. A timing run pairs with a graph
    run when their ordered ``callable_digest`` sequences are identical; the
    dispatches then correspond position by position. When the sequences differ in
    length or order the run pair is rejected outright: the passes do not restore
    mutable arguments between them (see :func:`_run_l3_swimlane_two_pass`), so a
    dispatch count that depends on data can genuinely differ, and a graph pass of
    ``[A, A]`` against a timing pass of ``[A]`` would otherwise hand the
    surviving dispatch the *first* ``A``'s edges — plausible and wrong. The
    nearest earlier graph run wins, since its graph describes the state this
    timing run started from.

    A card whose captures carry no sidecar at all (an older runtime) pairs only
    when exactly one capture holds the graph and exactly one holds records:
    anything else cannot be told apart, and reusing one graph for several timing
    captures would attach the same edges to different dispatches.

    Captures that already hold both files need no pairing and are left out.
    """
    from .runner import _CHIP_SWIMLANE_RECORDS_NAME  # noqa: PLC0415

    captures = {
        d: _read_dispatch_identity(d) for d in sorted(rank_dir.glob(_DISPATCH_DIR_GLOB)) if d.is_dir()
    }
    graph_dirs = [d for d in captures if (d / _DEPS_JSON_FILE).exists()]
    timing_dirs = [
        d
        for d in captures
        if (d / _CHIP_SWIMLANE_RECORDS_NAME).exists() and not (d / _DEPS_JSON_FILE).exists()
    ]
    if not graph_dirs or not timing_dirs:
        return {}

    if all(identity is None for identity in captures.values()):
        # Older runtime: one graph and one set of records on the card is the only
        # shape with a single possible answer.
        if len(graph_dirs) == 1 and len(timing_dirs) == 1:
            return {timing_dirs[0]: graph_dirs[0]}
        return {}

    runs = _captures_by_run(captures)
    graph_runs = {
        run_id: sequence for run_id, sequence in runs.items() if all(d in graph_dirs for d, _ in sequence)
    }
    pairs: dict[Path, Path] = {}
    for run_id, sequence in runs.items():
        if not all(d in timing_dirs for d, _ in sequence):
            continue
        digests = [identity.get("callable_digest") for _, identity in sequence]
        candidates = [
            other_id
            for other_id, other in graph_runs.items()
            if [identity.get("callable_digest") for _, identity in other] == digests
        ]
        earlier = [other_id for other_id in candidates if other_id < run_id]
        graph_run = max(earlier) if earlier else (min(candidates) if candidates else None)
        if graph_run is None:
            continue
        for (timing_dir, _), (graph_dir, _) in zip(sequence, graph_runs[graph_run]):
            pairs[timing_dir] = graph_dir
    return pairs


_CaptureRuns = dict[int, list[tuple[Path, dict[str, Any]]]]


def _captures_by_run(captures: dict[Path, dict[str, Any] | None]) -> _CaptureRuns:
    """Group a card's captures by ``run_id``, each run ordered by capture index.

    A capture missing either field cannot be placed in a pass's sequence, and a
    run holding one is dropped whole: a sequence with a hole cannot be compared
    against another pass's, and comparing it anyway is how the wrong dispatch
    gets paired.
    """
    runs: _CaptureRuns = {}
    incomplete: set[int] = set()
    for capture, identity in captures.items():
        if identity is None:
            continue
        run_id = identity.get("run_id")
        if run_id is None:
            continue
        if identity.get("local_capture_index") is None:
            incomplete.add(run_id)
            continue
        runs.setdefault(run_id, []).append((capture, identity))
    for run_id in incomplete:
        runs.pop(run_id, None)
    return {
        run_id: sorted(sequence, key=lambda entry: entry[1]["local_capture_index"])
        for run_id, sequence in runs.items()
    }


def _consolidate_two_pass_captures(rank_dir: Path, pairs: dict[Path, Path]) -> None:
    """Fold each timing capture into the graph capture of the same dispatch.

    A swimlane capture runs the dispatch twice and the child files each run
    separately, so one dispatch ends up spread over two ``d{k}`` directories: the
    task graph in one, the records in the other. Every consumer of these
    artifacts — the converter, ``simpler_setup.tools.critical_path``, the
    toolkit's viewers, this project's analysis scripts — looks for one dispatch's
    files *together*, so the split does not merely cost dependency edges in the
    merged trace: a tool that selects directories by "has ``deps.json`` and a
    name map" matches neither half.

    Fold forward, into the graph capture. The graph pass runs first, so within a
    dispatch its captures carry the lower indices; the timing pass's follow. The
    counter spans the child process, so the absolute numbers need not start at
    zero — only the graph-before-timing order matters. Keeping the first of each
    pair restores the layout every consumer expects: one directory per dispatch.

    Only paired captures are touched (see :func:`_pair_rank_captures`), only
    after both passes have finished, and only where the pairing is one-to-one.
    The timing capture's own identity sidecar is kept beside the graph pass's
    under a distinct name rather than overwriting it — the two describe different
    runs and both are evidence. Best-effort: a capture that cannot be folded is
    left exactly as it was, and its records are still converted where they lie.
    """
    import collections  # noqa: PLC0415

    # Several timed captures can share one graph pass — a benchmark loop repeats
    # the timing run against the graph it captured once. Folding them all into
    # that one directory would have them overwrite each other, so only a pair
    # that owns its graph capture is folded; the rest keep their own directories
    # and are converted against the shared graph by path.
    fold_counts = collections.Counter(pairs.values())
    for timing_dir, graph_dir in pairs.items():
        if fold_counts[graph_dir] != 1:
            continue
        try:
            for artifact in sorted(timing_dir.iterdir()):
                if artifact.name == _DISPATCH_IDENTITY_FILE:
                    target = graph_dir / "dispatch_identity.timing.json"
                elif artifact.name == _DISPATCH_PROGRAM_FILE:
                    # Both passes are marked now that the counter spans the child
                    # process. Keep the timing pass's marker beside the graph
                    # pass's rather than colliding with it -- unless the graph
                    # pass left none (that write is best-effort), in which case
                    # this is the only program name the capture has and it must
                    # land where :func:`_read_dispatch_program` looks for it.
                    target = (
                        graph_dir / "dispatch_program.timing.json"
                        if (graph_dir / _DISPATCH_PROGRAM_FILE).exists()
                        else graph_dir / _DISPATCH_PROGRAM_FILE
                    )
                else:
                    target = graph_dir / artifact.name
                if target.exists():
                    continue
                shutil.move(str(artifact), str(target))
            timing_dir.rmdir()
        except OSError as e:
            print(
                f"Could not fold {rank_dir.name}/{timing_dir.name} into "
                f"{rank_dir.name}/{graph_dir.name} ({type(e).__name__}: {e}); the dispatch's "
                "artifacts stay split across both directories."
            )


def _resolve_capture_graph(
    rank_dir: Path, disp_dir: Path, pairs: dict[Path, Path]
) -> tuple[Path | None, Path | None]:
    """The ``deps.json`` to convert *disp_dir* with, and the capture it came from.

    Returns ``(None, None)`` when the task graph already sits beside the records —
    the converter's own default, and what :func:`_consolidate_two_pass_captures`
    normally arranges — and when no capture could be paired, which is reported
    here because the resulting swimlane silently loses every dependency edge.
    The graph capture is returned alongside the path: it also carries the
    dispatch's program marker (see :func:`_submit_chip`).
    """
    if (disp_dir / _DEPS_JSON_FILE).exists():
        return None, None
    graph_dir = pairs.get(disp_dir)
    if graph_dir is None:
        print(
            f"No task graph paired with {rank_dir.name}/{disp_dir.name}; its swimlane renders task "
            "timings without dependency edges (the dep_gen pass writes "
            f"{_DEPS_JSON_FILE} into its own capture directory)."
        )
        return None, None
    return graph_dir / _DEPS_JSON_FILE, graph_dir


def _write_dispatch_name_map(
    disp_dir: Path, chip_dir: Path, cache: dict[str, dict[str, str]], *, prebuilt: bool = False
) -> Path | None:
    """Write *disp_dir*'s ``name_map.json`` from *chip_dir*'s ``kernel_config.py``.

    The map is the one the L2 path synthesises (:func:`~pypto.runtime.runner._write_name_map`),
    scoped to a single program: ``func_id`` numbering restarts per
    ``next_levels/<program>``, so merging several programs' tables would silently
    relabel one program's tasks with another's names (issue #2169).

    *cache* memoises the per-program table across the dispatches that share a
    program, so each ``kernel_config.py`` is exec'd once per run.

    Returns the written path, or ``None`` when no table could be resolved (the
    converter then falls back to anonymous ``task(rXtY)`` labels).
    """
    program = chip_dir.name
    if program not in cache:
        kc = chip_dir / "kernel_config.py"
        table: dict[str, str] = {}
        if kc.exists():
            try:
                if prebuilt:
                    from ._prebuilt import kernel_name_map  # noqa: PLC0415

                    table = kernel_name_map(chip_dir)
                else:
                    from simpler_setup.tools.swimlane_converter import (  # noqa: PLC0415
                        load_kernel_config,
                    )

                    table = load_kernel_config(str(kc))
            except Exception as e:  # noqa: BLE001 - best-effort label resolution, never fatal
                print(
                    f"Skipping L3 swimlane name_map for {program} ({type(e).__name__}: {e}); "
                    "its labels fall back to defaults"
                )
        cache[program] = table
    table = cache[program]
    if not table:
        return None
    name_map_path = disp_dir / "name_map.json"
    name_map_path.write_text(
        json.dumps({"level": 2, "orchestrator_name": None, "callable_id_to_name": table}, indent=2),
        encoding="utf-8",
    )
    return name_map_path


def _collect_l3_swimlane(
    output_dir: Path, platform: str, *, dfx_base: Path | None = None, run_directory: Path | None = None
) -> None:
    """Convert each dispatch's swimlane records into a ``merged_swimlane_*.json``.

    The runtime writes ``rank{r}/d{k}/deps.json`` in the graph pass and
    ``rank{r}/d{k}/chip_swimlane_records.json`` in the clean timing pass. The
    directory is namespaced by card *and* by the child's own capture counter,
    which spans the process rather than restarting per run — so those two files
    belong to one dispatch but sit in two directories, and
    :func:`_pair_rank_captures` is what joins them. Globbing ``rank*`` — rather
    than iterating a rank count — picks up
    whichever cards actually ran, so a comm-less / single-card L3 program (which never
    creates ``rank{0..n}``) still has its records converted. This best-effort
    post-pass runs the offline ``swimlane_converter`` once per dispatch dir. Each
    dispatch's records are single-chip, so the L2 converter applies unchanged —
    and a card that ran several (possibly different) programs keeps one swimlane
    per dispatch instead of overwriting down to the last.

    Kernel names are resolved **per dispatch**, from the ``kernel_config.py`` of
    the ``next_levels/<program>`` that :func:`_record_dispatch_program` stamped on
    that dispatch. ``func_id`` numbering restarts in every program, so a table
    merged across programs would relabel one program's tasks with another's names
    — silently and plausibly (issue #2169). A dispatch whose program cannot be
    resolved is therefore converted with anonymous labels rather than guessed
    ones, and says so.

    Onboard-only: the simulator emits records but not the task metadata the
    converter joins against, so conversion is skipped there (mirrors the L2
    ``_collect_dfx_artifacts`` swimlane branch). Any failure is logged, never
    raised — the raw records remain for manual conversion.
    """
    if platform.endswith("sim"):
        print(
            "Skipping L3 swimlane conversion on simulator: merged_swimlane_*.json "
            "is only generated for onboard runs (raw chip_swimlane_records.json kept)."
        )
        return

    from .runner import _CHIP_SWIMLANE_RECORDS_NAME, _generate_swimlane  # noqa: PLC0415

    # ``glob("*/")`` directory filtering is only reliable on 3.11+; filter
    # explicitly so this works on the 3.10 baseline too.
    # A ``next_levels/<name>/`` is an L2 program exactly when it carries a
    # ``kernel_config.py`` — the same test ``_assemble_chip_callables`` applies,
    # so both halves count the same programs and a stray subdir cannot make the
    # single-program fallback below look ambiguous.
    chip_dirs = {
        d.name: d
        for d in sorted((output_dir / "next_levels").glob("*"))
        if d.is_dir() and (d / "kernel_config.py").exists()
    }
    # program name -> its ``func_id`` table; filled on first use by
    # ``_write_dispatch_name_map`` so each config is loaded once per run.
    name_map_cache: dict[str, dict[str, str]] = {}

    if dfx_base is None:
        dfx_base = (output_dir if run_directory is None else run_directory) / "dfx_outputs"
    # See the docstring for why we glob rather than iterate a rank count.
    # 3.10-safe dir filter (``glob`` directory filtering is only reliable on 3.11+).
    rank_dirs = sorted(d for d in dfx_base.glob(_RANK_DIR_GLOB) if d.is_dir())
    for rank_dir in rank_dirs:
        # One card may have run several dispatches: ``<rank>/d0``, ``d1``, ...
        # Match only ``d`` + digits (the names the runtime emits) so an
        # unrelated diagnostic dir under rank_dir is never picked up.
        # One pairing per card: which graph capture belongs to which timing
        # capture is a property of the two passes' dispatch sequences, not of a
        # directory on its own. Fold the pairs back together before listing the
        # directories, so what follows sees one directory per dispatch.
        pairs = _pair_rank_captures(rank_dir)
        _consolidate_two_pass_captures(rank_dir, pairs)
        dispatch_dirs = sorted(d for d in rank_dir.glob(_DISPATCH_DIR_GLOB) if d.is_dir())
        for disp_dir in dispatch_dirs:
            records = disp_dir / _CHIP_SWIMLANE_RECORDS_NAME
            if not records.exists():
                continue
            # Best-effort, as documented: a write/convert failure for one
            # dispatch must not turn a successful run into a post-processing
            # crash. The raw records remain on disk for manual conversion.
            try:
                # A dispatch must be rendered from a map this run wrote, so drop
                # any left by an earlier one before deciding what to write. When
                # no map is passed, the converter falls back to a sibling
                # ``name_map*.json``, and a stale one quietly resurrects the
                # mislabelling below. Doing it here — rather than per branch —
                # makes that hold whatever the converter's own precedence
                # between ``--func-names``, ``-k`` and the sibling turns out to be.
                for stale in disp_dir.glob("name_map*.json"):
                    stale.unlink(missing_ok=True)
                deps_json, graph_dir = _resolve_capture_graph(rank_dir, disp_dir, pairs)
                program = _read_dispatch_program(disp_dir)
                if program is None and graph_dir is not None:
                    program = _read_dispatch_program(graph_dir)
                if program is None and len(chip_dirs) == 1:
                    # One L2 program in the build: no ambiguity to resolve, so an
                    # unmarked dispatch (e.g. artifacts from an older run) can
                    # still be named correctly.
                    program = next(iter(chip_dirs))
                if program is None or program not in chip_dirs:
                    print(
                        f"No L2 program recorded for {rank_dir.name}/{disp_dir.name}; converting with "
                        "anonymous task labels. For real kernel names, re-run: python -m "
                        "simpler_setup.tools.swimlane_converter "
                        f"{records} -k {output_dir / 'next_levels'}/<program>/kernel_config.py"
                    )
                    # No ``kernel_config.py`` here, so ``_generate_swimlane``
                    # omits ``-k`` rather than pointing the converter at another
                    # program's table.
                    work_dir: Path = output_dir
                    name_map_path: Path | None = None
                else:
                    # ``work_dir`` feeds the converter's ``-k`` fallback and the
                    # ``name_map`` passed as ``func_names`` takes precedence —
                    # both must name the program that ran this dispatch.
                    work_dir = chip_dirs[program]
                    if run_directory is None:
                        name_map_path = _write_dispatch_name_map(disp_dir, work_dir, name_map_cache)
                    else:
                        name_map_path = _write_dispatch_name_map(
                            disp_dir, work_dir, name_map_cache, prebuilt=True
                        )
                if run_directory is not None:
                    # Never pass immutable Python sources to the converter's bytecode loader.
                    work_dir = run_directory
                _generate_swimlane(work_dir, disp_dir, records, func_names=name_map_path, deps_json=deps_json)
            except Exception as e:  # noqa: BLE001 - best-effort post-pass, never fatal
                print(
                    f"Skipping L3 swimlane conversion for {disp_dir.name} of {rank_dir.name} "
                    f"({type(e).__name__}: {e}); raw records kept"
                )


def _is_simpler_tensor(arg: Any) -> bool:
    """True if *arg* is a simpler ``Tensor``.

    Returns ``False`` (rather than raising) when simpler is unavailable, so the
    DeviceTensor-only path stays importable without the runtime package.
    """
    try:
        from .task_interface import (  # noqa: PLC0415
            Tensor,
        )
    except ImportError:
        return False
    return isinstance(arg, Tensor)


def _make_dispatch_orchestration(
    entry_fn: Any,
    tensors: dict[str, Any],
    chip_cids: dict[str, Any],
    sub_ids: dict[str, Any],
    call_config: Any,
    device_nums: int,
    keepalive: list[Any],
    *,
    dfx_dispatch_idx: dict[str, int] | None = None,
    window_sources: Mapping[str, Sequence[BinaryIO | torch.Tensor]] | None = None,
) -> Callable[..., None]:
    """Build one orchestration closure over a handle-owned metadata frame."""
    # ``world_size`` is the only worker-level scalar the entry needs; codegen
    # binds ``pld.system.world_size()`` to this kwarg uniformly across comm
    # and comm-less paths.

    def orch_fn(orch: Any, args: Any, _unused_cfg: Any) -> None:
        # Install the per-card DFX dispatch counter. On a prepared or persistent
        # worker the child survives across runs, so ``dfx_dispatch_idx`` is the
        # worker-owned dict and its numbering continues (the child's
        # ``local_capture_index`` does the same); a one-shot call passes nothing
        # and gets a fresh counter, because its child is forked per pass. The
        # same call publishes the callable -> L2 program names ``_submit_chip``
        # stamps into each dispatch dir.
        _reset_dfx_dispatch_state(orch, chip_cids, dispatch_idx=dfx_dispatch_idx)
        # Comm-less dispatches carry no rank, so ``_resolve_chip_worker`` hands
        # them out round-robin over the program's chips; both the count and the
        # sequence live on ``orch`` so the wrapper stays a pure function of the
        # dispatch. Resetting the sequence per run keeps placement identical
        # across the swimlane two-pass, exactly like the DFX counter above.
        orch._pypto_chip_count = device_nums
        orch._pypto_commless_seq = 0
        entry_fn(
            orch,
            args,
            call_config,
            tensors=tensors,
            callables=chip_cids,
            sub_ids=sub_ids,
            _keep=keepalive,
            world_size=device_nums,
            **({"_window_sources": window_sources} if window_sources else {}),
        )

    return orch_fn


def _submit_dispatch(  # noqa: PLR0913 - compatibility wrapper for prepared and one-shot callers
    w: Any,
    entry_fn: Any,
    tensors: dict[str, Any],
    chip_cids: dict[str, Any],
    sub_ids: dict[str, Any],
    call_config: Any,
    device_nums: int,
    keepalive: list[Any],
    *,
    entry_args: TaskArgs | None = None,
    dfx_dispatch_idx: dict[str, int] | None = None,
    window_sources: Mapping[str, Sequence[BinaryIO | torch.Tensor]] | None = None,
) -> Any:
    """Submit one orchestration closure and return Simpler's run handle."""
    orch_fn = _make_dispatch_orchestration(
        entry_fn,
        tensors,
        chip_cids,
        sub_ids,
        call_config,
        device_nums,
        keepalive,
        dfx_dispatch_idx=dfx_dispatch_idx,
        window_sources=window_sources,
    )
    return w.submit(orch_fn, entry_args) if entry_args is not None else w.submit(orch_fn)


def _dispatch(
    w: Any,
    entry_fn: Any,
    tensors: dict[str, Any],
    chip_cids: dict[str, Any],
    sub_ids: dict[str, Any],
    call_config: Any,
    device_nums: int,
) -> None:
    """Blocking compatibility composition of submit plus result."""
    keepalive: list[Any] = []
    native_handle = _submit_dispatch(
        w,
        entry_fn,
        tensors,
        chip_cids,
        sub_ids,
        call_config,
        device_nums,
        keepalive,
    )
    native_handle.result()


# Reached only through function-scope lazy imports (pyright's unused analysis
# discounts cross-module references to private symbols).
def _execute_distributed(  # pyright: ignore[reportUnusedFunction]
    compiled: DistributedCompiledProgram,
    coerced_args: Sequence[torch.Tensor | DeviceTensor | StackedDeviceTensor],
    config: RunConfig | None = None,
) -> None:
    """Execute a distributed compiled program once via simpler Worker(level=3).

    One-shot path: runs the full setup, dispatches once, then tears the Worker
    down. Supports host ``torch.Tensor`` inputs (placed in shared memory before
    the fork). Device-resident arguments require a retained owner ``Buffer``
    from this exact runtime Worker, which a one-shot call cannot expose; use
    :meth:`DistributedCompiledProgram.prepare` → :class:`DistributedWorker`.

    Args:
        compiled: The DistributedCompiledProgram instance.
        coerced_args: Coerced host ``torch.Tensor`` arguments. A
            :class:`~pypto.runtime.DeviceTensor` or
            :class:`~pypto.runtime.StackedDeviceTensor` is rejected on this
            one-shot path.
        config: Optional per-dispatch :class:`RunConfig`. Its per-task
            ring-sizing overrides (``ring_task_window`` / ``ring_heap`` /
            ``ring_dep_pool``, each a scalar or a per-ring list of 4 ints) size
            this dispatch's runtime ring buffers, and its
            runtime-diagnostic DFX flags (``enable_dump_args`` / ``enable_pmu``
            / ``enable_dep_gen`` / ``enable_scope_stats`` / ``enable_chip_swimlane``)
            are written per dispatch under
            ``<output_dir>/dfx_outputs/rank{r}/d{k}/`` (``d{k}`` is the card's
            k-th dispatch, so multiple — even different — chip programs on one
            card keep separate artifacts). Onboard, ``enable_chip_swimlane`` runs a
            clean two-pass dispatch (pass 1 dep_gen → ``deps.json``, pass 2
            swimlane → records with unperturbed timing) and additionally produces
            ``merged_swimlane_*.json`` per dispatch. The remaining compile-side
            fields are not consumed on the dispatch path. ``None`` defers every
            ring field to the runtime and leaves DFX off.

    Returns:
        ``None``. Device results are written back into the host tensors in
        place; per-run timing is read from the runtime's ``[STRACE]`` log
        markers (simpler PR #1177), not returned here.
    """
    host_args: list[torch.Tensor] = []
    for arg in coerced_args:
        if not isinstance(arg, torch.Tensor):
            raise TypeError(
                "One-shot distributed execution cannot accept DeviceTensor or StackedDeviceTensor: "
                "their Buffer/provenance must belong to the same prepared DistributedWorker. "
                "Use `with compiled.prepare() as worker:`, allocate with "
                "`worker.alloc_tensor()` / `worker.alloc_stacked_tensor()`, then call `worker.run(...)`."
            )
        host_args.append(arg)

    from ._execution_mode import claim_program_mode  # noqa: PLC0415

    # Reject a kernel-mode process before setup can change caller storage or
    # remove diagnostics from an earlier run.
    claim_program_mode()

    dc = compiled._distributed_config
    output_dir = compiled.output_dir

    chip_callables, runtime_name, enable_sdma = _assemble_chip_callables(compiled)
    entry_fn, alloc_fn = _load_orch_entry(output_dir)

    # Build tensor mapping from parameter names. One-shot inputs are host
    # torch.Tensor objects and must be in shared memory before the fork.
    param_infos, _, _ = compiled._get_metadata()
    tensors: dict[str, torch.Tensor | DeviceTensor | StackedDeviceTensor] = {}
    for info, arg in zip(param_infos, host_args, strict=True):
        if not arg.is_shared():
            arg.share_memory_()
        tensors[info.name] = arg

    # Pre-fork: allocate HOST-level intermediate tensors so the POSIX
    # shared-memory mappings exist before w.init() forks child processes.
    # ``world_size`` sizes the per-rank comm ordering tokens, which must exist
    # pre-fork like every other host-side intermediate.
    if alloc_fn is not None:
        _call_alloc_intermediates(alloc_fn, tensors, len(dc.device_ids))

    sub_worker_fns = _load_sub_worker_fns(output_dir)
    # The one-shot path cannot supply callbacks; if the program declares any
    # runtime-bound (`...`-body) SubWorker, fail early with a clear message
    # pointing at prepare(callbacks={...}).
    sub_worker_fns = _bind_sub_workers(sub_worker_fns, None, _load_required_callbacks(output_dir))

    num_sub = max(dc.num_sub_workers, len(sub_worker_fns))

    def _run_once(call_config: Any) -> None:
        """One full worker lifecycle (construct → register → init → dispatch → close).

        Each call forks fresh chip workers and closes them, so the per-pass DFX
        collectors — which live in the forked children, not this host process —
        get clean SVM state every pass. That is why the L3 two-pass below does
        not need the subprocess the in-process L2 path uses to dodge the
        ``halHostRegister`` cap (rc 8).

        Construct/register/init run inside the try so a failure in any setup step
        still closes the worker and unlinks the rootinfo temp file.
        """
        w = None
        try:
            w = _construct_worker(
                dc,
                compiled.platform,
                runtime_name,
                num_sub,
                enable_sdma=enable_sdma,
            )
            sub_ids, chip_cids = _register_callables(w, sub_worker_fns, chip_callables)
            # Prewarm with this dispatch's own config so the single run below hits
            # the prebuilt runtime-arena cache instead of paying the ~800ms cold
            # build inside the timed dispatch. No-op without a prebuilt arena.
            w.init(prewarm_config=call_config)
            _dispatch(w, entry_fn, tensors, chip_cids, sub_ids, call_config, len(dc.device_ids))
        except BaseException:  # noqa: BLE001 - cleanup must also run for interruption
            if w is not None:
                _close_local_worker_after_error(w, "one-shot distributed execution")
            raise
        else:
            if w is not None:
                _close_local_worker(w)

    dfx_base = _run_directory(compiled) / "dfx_outputs"
    swimlane = config is not None and config.enable_chip_swimlane > 0

    # Scope DFX artifacts to this run: drop any stale ``rank*/d{k}`` dirs from an
    # earlier (possibly larger) run before the first dispatch writes new ones.
    if config is not None:
        if config.dfx_options().any():
            _clear_dfx_dispatch_dirs(dfx_base)

    if config is not None and config.enable_chip_swimlane > 0 and not compiled.platform.endswith("sim"):
        # Two-pass for clean timing, mirroring the L2 swimlane workflow: dep_gen
        # collection perturbs timing, so the per-dispatch task graph and the kept
        # timing come from separate dispatches.
        _run_l3_swimlane_two_pass(dc, config, dfx_base, _run_once)
    else:
        _run_once(_make_call_config(dc, config, dfx_base=dfx_base))

    # Offline post-pass (reads the per-dispatch deps.json + records on disk).
    if swimlane:
        _collect_program_swimlane(compiled, dfx_base)


_EXECUTE_DISTRIBUTED_COMPILED_DEPRECATION = (
    "pypto.runtime.execute_distributed_compiled is deprecated; reconstruct the "
    "artifact and call it: ir.DistributedCompiledProgram.from_dir(output_dir, "
    "backend_type=..., execution_mode=...)(*args, config=...). The directory-driven function will be "
    "removed in a future release."
)


def execute_distributed_compiled(
    output_dir: str | Path,
    args: Sequence[torch.Tensor | DeviceTensor | StackedDeviceTensor | ctypes._SimpleCData[Any]],
    config: RunConfig | None = None,
    *,
    platform: str | None = None,
    distributed_config: DistributedConfig | None = None,
) -> (
    torch.Tensor
    | DeviceTensor
    | StackedDeviceTensor
    | tuple[torch.Tensor | DeviceTensor | StackedDeviceTensor, ...]
    | None
):
    """Reconstruct a distributed program from ``output_dir`` and run it once.

    Deprecated. It reconstructs a
    :class:`~pypto.ir.DistributedCompiledProgram` from an already-compiled
    build directory (via :meth:`DistributedCompiledProgram.from_dir`) and
    dispatches it once — **without** re-running the pypto compile. Both steps
    are public, so the replacement is the two lines this function wraps::

        # before
        execute_distributed_compiled(work_dir, args, config=cfg, platform="a2a3")

        # after
        from pypto.backend import BackendType
        from pypto.runtime import ExecutionMode

        ir.DistributedCompiledProgram.from_dir(
            work_dir, backend_type=BackendType.Ascend910, execution_mode=ExecutionMode.ONBOARD,
        )(*args, config=cfg)

    Emits a :class:`DeprecationWarning`; behaviour is unchanged.

    Args:
        output_dir: A build directory produced by a prior ``ir.compile`` of a
            distributed (L3+) program (must contain ``distributed_meta.json``).
        args: Host ``torch.Tensor`` arguments matching the orchestrator's
            parameter order (in-place, or input-only for a return-style
            program). Resident tensors require a prepared
            :class:`DistributedWorker` and are rejected here.
        config: Optional per-dispatch :class:`RunConfig`, forwarded to
            ``__call__``. Its per-task ring-sizing overrides size this dispatch's
            runtime ring buffers, and its runtime-diagnostic DFX flags
            (``enable_dump_args`` / ``enable_pmu`` / ``enable_dep_gen`` /
            ``enable_scope_stats`` / ``enable_chip_swimlane``) are written per
            dispatch under ``<output_dir>/dfx_outputs/rank{r}/d{k}/``. Other
            compile-side fields are not consumed on the dispatch path.
        platform: Override the persisted platform (e.g. ``a2a3sim`` → ``a2a3``).
        distributed_config: Override the persisted run config (e.g. a different
            set of ``device_ids``).

    Returns:
        The call result: allocated output tensor(s) for a return-style program,
        otherwise ``None`` (outputs written in place into the passed arguments).
    """
    warnings.warn(_EXECUTE_DISTRIBUTED_COMPILED_DEPRECATION, DeprecationWarning, stacklevel=2)

    from pypto.ir.distributed_compiled_program import DistributedCompiledProgram  # noqa: PLC0415

    compiled = DistributedCompiledProgram.from_dir(
        output_dir, platform=platform, distributed_config=distributed_config
    )
    return compiled(*args, config=config)


# ``eq=False`` keeps identity semantics: a generated ``__eq__`` would compare the tensor
# field with ``==``, which yields a tensor and raises on ``bool()`` for anything but a
# single element. Equality of two markers is not a question worth answering anyway.
@dataclass(frozen=True, eq=False)
class ReadOnlyHostTensor:
    """An ``inherited_host_tensors`` entry a worker may read but never write.

    Wrap a tensor whose backing is ``MAP_SHARED`` from a read-only fd: it is genuinely
    visible across processes — so it is worth naming in place rather than staging — and
    still faults on a write. The allocation's Buffer is then declared ``AccessMode.READ``,
    which makes the ABI refuse a D2H into it instead of leaving the forked child to fault
    on the store.

    Writability cannot be inferred, for the same reason visibility cannot: ``torch`` erases
    it (``torch.from_numpy`` on a read-only array yields a writable tensor), a write probe
    faults rather than raising, and ``/proc/self/maps`` would tie this to Linux. Marking is
    therefore a caller guarantee, exactly like listing the tensor in the first place.

    The marker governs the **named-copy** descriptor only. Dispatch arguments are named by
    the runtime's own path (``Worker.make_tensor_arg``), which this does not reach, so
    marking a dispatch IO buffer read-only does not stop the child from writing it.
    """

    tensor: torch.Tensor


class DistributedWorker(Worker):
    """L3 distributed execution handle: prepare once, dispatch many.

    Holds an initialized simpler ``Worker(level=3)`` plus all setup artifacts
    (chip callables, host_orch entry, sub-worker fns, comm bootstrap) so the
    expensive setup — ``_compile_and_assemble``, generated-module loading, Worker
    construction + registration + ``init()`` (fork) — happens exactly once.

    Mirrors the L2 ``with ChipWorker(...)`` reuse block: it exposes device-memory
    helpers (:meth:`malloc`, :meth:`copy_to`, :meth:`copy_from`, :meth:`free`,
    :meth:`alloc_tensor`) so callers can build worker-resident
    :class:`~pypto.runtime.DeviceTensor` buffers that survive across dispatches,
    then call ``rt(*device_args)`` or ``rt.run(compiled, *device_args)``
    repeatedly.

    Per-call IO buffers (inputs **and** outputs) are shared-memory host
    ``torch.Tensor`` objects allocated **before** :meth:`prepare` and reused in
    place across dispatches — the forked chip worker reads/writes them through
    the inherited shared mapping, and outputs are read straight back from the
    tensor (no ``copy_from``). Explicit :meth:`alloc_tensor` /
    :meth:`alloc_stacked_tensor` uploads and copy-backs stage through
    runtime-owned POSIX-shm Buffers, so their CPU-contiguous host endpoints may
    be ordinary tensors created after ``prepare``.

    ``window_sources`` maps compiled Host-window ``init`` keys to open binary
    files or contiguous CPU tensors in domain rank order. Sources are copied only
    when creating a domain. Host and Device windows both follow ``persistent``
    and ``reset_persistent_windows``. Disable reset explicitly to retain loaded
    table contents across dispatches. The caller owns
    the files and must keep them open until initialization completes.

    ``inherited_host_tensors`` keeps such a host range alive for the worker's
    lifetime *and* is a caller guarantee about it: listing a tensor asserts that
    its backing is visible across processes — a ``MAP_SHARED`` mapping, whether
    torch's own shared memory or an external file mapping — and that the mapping
    stays valid for as long as the worker lives. Listed ranges are then named in
    place instead of staged, which is what removes the per-copy ``memmove``.
    Passing a ``MAP_PRIVATE`` backing is **unsupported**: copy-on-write leaves the
    child reading its pre-fork snapshot, so uploads may carry stale or incorrect
    data. PyPTO cannot verify the guarantee — ``torch.is_shared()`` returns
    ``False`` for valid external ``MAP_SHARED`` mappings — so it warns once at
    prepare time for the tensors it cannot confirm and proceeds. Listing a tensor
    does not make it a valid direct dispatch argument.

    The guarantee is made per *allocation*: a listed tensor names its whole storage,
    so every view of one storage shares one Buffer and reaches its own bytes by
    offset. Wrap an entry in :class:`ReadOnlyHostTensor` when the backing is shared
    but not writable — a ``MAP_SHARED`` mapping of a read-only fd. That allocation's
    Buffer is then declared ``READ``, and :meth:`copy_from` into it is refused
    instead of faulting inside the forked child. Listing the same allocation both
    read-only and writable is a ``ValueError``: one allocation has one access mode.

    ``callbacks`` binds a caller-supplied callable to a SubWorker by name — e.g.
    a real sampling closure. Abstract SubWorkers (declared with a ``...`` body)
    are runtime-bound callback points and MUST be supplied here; a missing
    binding raises ``ValueError`` at prepare time. A callback may also replace a
    concrete SubWorker's generated body. Each name must be a sub-worker the
    program declares; an unknown name raises ``ValueError``.
    (``sub_worker_overrides`` is a deprecated alias for ``callbacks``.)

    **Multi-program dispatch.** Pass a sequence of compatible
    :class:`DistributedCompiledProgram` objects (or use
    ``compiled.prepare(extra_compiled=[...])``) to prepare several HOST programs
    on one L3 worker. Each program's chip callables, sub-worker functions,
    orchestration entry, base tensors, and parameter metadata are registered
    independently and selected at dispatch via ``rt.run(compiled, *args)``. This
    is what serving needs: prefill and decode are separate JIT HOST programs that
    must share one worker lifecycle and one worker-resident
    :class:`DeviceTensor` KV cache. Programs must agree on platform, runtime, and
    device ids; a mismatch raises ``ValueError``. The ``rt(*args)`` shortcut is
    only for single-program workers — in multi-program mode it raises
    ``TypeError`` since the target program is ambiguous.

    Obtain via :meth:`DistributedCompiledProgram.prepare`. Use as a context
    manager (recommended) or call :meth:`close` when done::

        host_x = torch.zeros(seq, 4096, dtype=torch.float16).share_memory_()
        host_out = torch.zeros(seq, 4096, dtype=torch.float16).share_memory_()
        host_w = load_weight().share_memory_()      # before prepare()
        with compiled.prepare() as rt:
            weight = rt.alloc_tensor(host_w.shape, host_w.dtype, init=host_w)
            for step in steps:
                host_x.copy_(next_input(step))      # update in place
                rt(host_x, weight, host_out)        # host shm IO + resident weight
                consume(host_out)                   # read directly
            rt.free_tensor(weight)
    """

    __test__ = False

    def __init__(
        self,
        compiled: DistributedCompiledProgram | Sequence[DistributedCompiledProgram],
        config: RunConfig | None = None,
        *,
        persistent: bool = False,
        reset_persistent_windows: bool | None = None,
        window_sources: Mapping[str, Sequence[BinaryIO | torch.Tensor]] | None = None,
        callbacks: dict[str, Callable[..., Any]] | None = None,
        sub_worker_overrides: dict[str, Callable[..., Any]] | None = None,
        inherited_host_tensors: Sequence[torch.Tensor | ReadOnlyHostTensor] | None = None,
        startup_timeout_s: float | None = None,
    ) -> None:
        super().__init__()  # initialize Worker ABC state (_owned_tensors)
        # Simpler owns allocations as Buffer objects. PyPTO continues exposing
        # raw pointers from its public memory API and resolves them through this
        # table at every control-plane operation. The retained handle is also
        # attached to DeviceTensor for address-free wire TaskArgs.
        self._device_buffers: dict[tuple[int, int], Any] = {}
        callbacks = _coalesce_callbacks(callbacks, sub_worker_overrides)
        window_sources = normalize_window_sources(window_sources)
        reset_persistent_windows = _resolve_persistent_window_reset(persistent, reset_persistent_windows)
        inherited, self._inherited_host_spans = self._resolve_inherited_host_tensors(inherited_host_tensors)
        self._inherited_host_tensors = inherited
        # `is_shared()` is kept as a one-way signal: True confirms a torch-managed shared
        # backing, False is inconclusive. Warn once rather than per tensor, and never
        # reject or silently fall back to staging — falling back would hide the cost this
        # facility exists to remove, and rejecting would refuse the valid external mapping.
        unverifiable = sum(1 for tensor in inherited if not tensor.is_shared())
        if unverifiable:
            warnings.warn(
                f"DistributedWorker: {unverifiable} of {len(inherited)} inherited_host_tensors "
                "cannot be verified as cross-process visible (torch.is_shared() is False, which "
                "is inconclusive for external MAP_SHARED mappings). Naming them relies on the "
                "caller's guarantee; a MAP_PRIVATE backing yields stale or incorrect data.",
                RuntimeWarning,
                stacklevel=3,
            )
        self._buffer_owner_id: bytes | None = None
        self._buffer_id_seq = 0
        # One Buffer object per canonical inherited host span, not per copy. Reusing only its
        # identity is insufficient: each Python Buffer is an owning runtime handle, so creating
        # aliases for one backing violates the one-allocation/one-Buffer invariant.
        self._named_host_buffers: dict[tuple[int, int], Any] = {}
        # Minting and first creation are not atomic while `alloc_stacked_tensor` runs one thread
        # per chip through this path, so the cache, owner, and counter are guarded together.
        self._named_host_buffer_mu = threading.Lock()
        self._persistent = bool(persistent)
        # DFX dispatch counter, scoped to this worker's child process. A prepared
        # worker reuses one child across runs, so the counter must continue like
        # the child's ``local_capture_index``; a new Worker (new child) starts
        # fresh. See ``_reset_dfx_dispatch_state`` / ``_submit_chip``.
        self._dfx_dispatch_idx: dict[str, int] = {}
        # Dispatch IDs restart on a new worker, even if it shares an output directory.
        self._swimlane_session = f"session-{uuid.uuid4().hex}"
        self._swimlane_session_dirs: set[Path] = set()
        self._reset_persistent_windows = reset_persistent_windows
        self._persistent_error: BaseException | None = None
        self._persistent_error_reported = False
        self._persistent_domains_by_program: dict[str, dict[str, tuple[tuple[Any, ...], Any]]] = {}
        self._init_external_domains()
        self._initialize_dispatch_tracking()

        programs = list(compiled) if isinstance(compiled, Sequence) else [compiled]
        if not programs:
            raise ValueError("DistributedWorker requires at least one compiled program")

        primary = programs[0]
        self.dc = primary._distributed_config
        self._compiled = primary  # primary program: dispatched by ``rt(*args)``
        # In multi-program mode ``rt(*args)`` is ambiguous (which program?), so it
        # is disabled — callers must pick explicitly via ``rt.run(compiled, ...)``.
        self._multi_program = len(programs) > 1
        # Per-program dispatch state keyed by the program object (not id(prog)):
        # the dict keeps every prepared program alive for the worker's lifetime,
        # so there is no id()-reuse hazard from a GC'd program. ``run(compiled,
        # ...)`` looks the selected program up here; ``__call__`` uses ``_compiled``.
        self._states: dict[DistributedCompiledProgram, dict[str, Any]] = {}

        # Wrap setup so a failure at any step still releases the worker and the
        # comm rootinfo temp file. ``self.close()`` can't be used here — it reads
        # ``self._closed``, which isn't set until setup completes — so cleanup is
        # inlined and guarded against the partially-constructed state.
        self._w: Any = None
        try:
            # Phase 1 (pre-fork): load + validate every program's artifacts and
            # allocate its HOST-level scratch tensors. All shared-memory mappings
            # must exist before ``init()`` forks so the children inherit them.
            runtime_name: str | None = None
            num_sub = 0
            enable_sdma = False
            # (program, chip_callables, sub_worker_fns) deferred to phase 2 so all
            # registrations happen on one already-constructed worker.
            loaded: list[tuple[DistributedCompiledProgram, dict[str, Any], dict[str, Any]]] = []
            # A callback applies to whichever prepared programs declare that
            # sub-worker (e.g. a shared sampler used by both prefill and decode);
            # programs with different sub-worker sets are fine. We track which
            # callback names were consumed so a typo that matches no program is
            # still reported (see the post-loop check), while each program's own
            # required-callback manifest is enforced per program.
            callbacks = callbacks or {}
            consumed: set[str] = set()
            consumed_sources: set[str] = set()
            for program_index, prog in enumerate(programs):
                self._check_compatible(prog, primary)
                chip_callables, prog_runtime, prog_enable_sdma = _assemble_chip_callables(prog)
                runtime_name = self._unify_runtime(runtime_name, prog_runtime)
                enable_sdma = enable_sdma or prog_enable_sdma
                entry_fn, alloc_fn = _load_orch_entry(prog.output_dir)
                source_keys = set(getattr(entry_fn, "_window_source_keys", ()))
                missing_sources = sorted(source_keys - window_sources.keys())
                if missing_sources:
                    raise ValueError(f"Missing window_sources for Host window init keys: {missing_sources}")
                consumed_sources |= source_keys
                loaded_subs = _load_sub_worker_fns(prog.output_dir)
                prog_callbacks = {name: fn for name, fn in callbacks.items() if name in loaded_subs}
                consumed |= set(prog_callbacks)
                sub_worker_fns = _bind_sub_workers(
                    loaded_subs, prog_callbacks, _load_required_callbacks(prog.output_dir)
                )
                num_sub = max(num_sub, prog._distributed_config.num_sub_workers, len(sub_worker_fns))
                base_tensor_frames: list[dict[str, Any]] = []
                for _frame in self._dispatch_frames:
                    base_tensors: dict[str, Any] = {}
                    if alloc_fn is not None:
                        _call_alloc_intermediates(
                            alloc_fn, base_tensors, len(prog._distributed_config.device_ids)
                        )
                    base_tensor_frames.append(base_tensors)
                infos = prog._get_metadata()[0]
                window_requirements = entry_window_requirements(entry_fn, infos)
                host_entry_path = prog.output_dir / "orchestration" / "host_orch.py"
                plan = (
                    load_domain_plan(entry_fn, host_entry_path, len(prog._distributed_config.device_ids))
                    if self._persistent and not self._reset_persistent_windows and not window_requirements
                    else None
                )
                self._states[prog] = {
                    "window_requirements": window_requirements,
                    "entry_fn": entry_fn,
                    "alloc_fn": alloc_fn,
                    "domain_controls": plan is not None
                    or entry_has_control_effects(entry_fn, host_entry_path),
                    "domain_plan": plan if plan is not None and plan.dispatch_scratch else None,
                    "window_sources": {key: window_sources[key] for key in source_keys},
                    "base_tensor_frames": tuple(base_tensor_frames),
                    "call_config": _make_call_config(prog._distributed_config),
                    "param_infos": tuple(infos),
                    "device_nums": len(prog._distributed_config.device_ids),
                    "persistent_id": f"p{program_index}",
                }
                if self._persistent and "_domain_provider" not in inspect.signature(entry_fn).parameters:
                    raise ValueError(
                        "persistent distributed execution requires regenerated host orchestration "
                        "with the internal _domain_provider hook"
                    )
                loaded.append((prog, chip_callables, sub_worker_fns))

            unused_sources = sorted(window_sources.keys() - consumed_sources)
            if unused_sources:
                raise ValueError(
                    f"window_sources keys are not used by any prepared program: {unused_sources}"
                )
            unconsumed = sorted(set(callbacks) - consumed)
            if unconsumed:
                raise ValueError(f"callbacks names {unconsumed} are not sub-workers of any prepared program.")

            if runtime_name is None:  # unreachable: programs is non-empty
                raise RuntimeError("failed to resolve distributed runtime")

            # Phase 2: one worker for all programs. Register every program's
            # callables before ``init()`` so the L3 fork inherits the whole
            # registry via COW; each program keeps its own cids in its state.
            self._w = _construct_worker(
                self.dc,
                primary.platform,
                runtime_name,
                num_sub,
                enable_sdma=enable_sdma,
                startup_timeout_s=startup_timeout_s,
            )
            from .tensor_arg import bind_tensor_arg_owner  # noqa: PLC0415

            bind_tensor_arg_owner(self._w, self)
            for prog, chip_callables, sub_worker_fns in loaded:
                sub_ids, chip_cids = _register_callables(self._w, sub_worker_fns, chip_callables)
                self._states[prog]["sub_ids"] = sub_ids
                self._states[prog]["chip_cids"] = chip_cids

            self._configure_dispatch_frames()

            # Prewarm the prebuilt runtime-arena cache so the first run() hits it
            # instead of paying the ~800ms cold build. The cache is single-slot per
            # worker: exactly one ring sizing is prewarmed — ``config``'s when given
            # (built exactly as ``run()`` builds it, so the sizing keys match), else
            # the primary program's baseline. No-op without a prebuilt arena.
            prewarm_cc = self._states[primary]["call_config"]
            if config is not None:
                prewarm_cc = _make_call_config(
                    primary._distributed_config, config, dfx_base=_run_directory(primary) / "dfx_outputs"
                )
            from ._execution_mode import claim_program_mode  # noqa: PLC0415

            claim_program_mode()
            self._w.init(prewarm_config=prewarm_cc)
            if self._completion_events:
                self._prewarm_dispatch_domains()
                self._start_completion_reaper()

            # ``Worker.init()`` eagerly starts the chip/sub-worker hierarchy, so
            # the device-memory API is ready before the first dispatch without a
            # separate call into Simpler's private startup implementation.
        except BaseException as init_error:  # noqa: BLE001 - partially built Workers still require cleanup
            self._rollback_initialization(init_error)
            raise

        self._closed = False
        self._close_complete = False
        self._accepting_dispatches = True
        # Live RegistrationHandles so close() can mark them closed. WeakSet
        # so handles that drop out of scope first don't pin DistributedWorker.
        self._handles: weakref.WeakSet[Any] = weakref.WeakSet()

    def _rollback_initialization(self, init_error: BaseException) -> None:
        try:
            if self._completion_thread is not None:
                self._stop_completion_reaper()
        except BaseException as stop_error:  # noqa: BLE001 - native ownership still needs rollback
            init_error.__context__ = stop_error
        finally:
            if self._w is not None:
                _close_local_worker_after_error(self._w, "DistributedWorker construction")

    def _initialize_dispatch_tracking(self) -> None:
        """Initialize frame ownership and event-observer lifecycle before setup."""
        self._dispatch_submit_mu = threading.Lock()
        self._dispatch_cv = threading.Condition()
        self._dispatch_frames = [_DispatchFrame(0)]
        self._completion_events = False
        self._unconfirmed_reclamation: type[BaseException] | None = None
        self._completion_thread: threading.Thread | None = None
        self._completion_stop = False
        self._success_predecessor: Any | None = None
        self._pool_budget: dict[str, int] = {}
        self._active_dispatch_handles: set[DistributedRunHandle] = set()
        # Background reclamation must not turn a dropped handle's failure into
        # success. Keep errors until explicit result observation or close.
        self._unobserved_dispatch_errors: dict[DistributedRunHandle, BaseException] = {}
        self._next_dispatch_id = 1
        self._accepting_dispatches = False
        self._closing = False

    @staticmethod
    def _host_frame_resources(states: Iterable[dict[str, Any]]) -> tuple[int, int]:
        """Account storage pages exactly; Python object overhead is an estimate."""
        page = os.sysconf("SC_PAGE_SIZE")
        seen: set[int] = set()
        storages: set[int] = set()
        shared_storages = 0

        def size(value: Any) -> int:
            nonlocal shared_storages
            if id(value) in seen:
                return 0
            seen.add(id(value))
            if isinstance(value, torch.Tensor):
                storage = value.untyped_storage()
                identity = int(storage._cdata)
                if identity in storages:
                    return sys.getsizeof(value)
                storages.add(identity)
                shared_storages += int(storage.nbytes() > 0 and storage.is_shared())
                return sys.getsizeof(value) + ((storage.nbytes() + page - 1) // page) * page
            if isinstance(value, dict):
                entries = cast("dict[Any, Any]", value)
                return sys.getsizeof(entries) + sum(size(k) + size(v) for k, v in entries.items())
            if isinstance(value, (list, tuple)):
                elements = cast("Sequence[Any]", value)
                return sys.getsizeof(elements) + sum(map(size, elements))
            return sys.getsizeof(value)

        nbytes = sys.getsizeof(_DispatchFrame(0)) + sum(size(s["base_tensor_frames"][0]) for s in states)
        return nbytes, shared_storages

    def _configure_dispatch_frames(self) -> None:
        """Prebuild bounded Host resources before fork; never replicate model inputs."""
        backend_type = cast("type[Any]", type(self._w))
        reclamation = getattr(sys.modules.get("simpler.worker"), "RunReclamationUnconfirmed", None)
        self._unconfirmed_reclamation = (
            reclamation if isinstance(reclamation, type) and issubclass(reclamation, BaseException) else None
        )
        self._completion_events = self._unconfirmed_reclamation is not None and all(
            callable(getattr(backend_type, name, None))
            for name in ("wait_any", "wake_wait_any", "cancel_wait_any")
        )
        if not self._completion_events:
            self._allocate_extra_dispatch_frames(2)
            return
        directory = int(self._w.run_identity_capacity)
        available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        budget = min(HOST_FRAME_CACHE_LIMIT_BYTES, available // FREE_MEMORY_CACHE_DIVISOR)
        estimated_bytes, descriptors = self._host_frame_resources(self._states.values())
        per_frame = max(1, estimated_bytes)
        capacity = min(directory, 1 + budget // per_frame)
        self._pool_budget.update(host_extra_bytes=budget, host_frame_estimated_bytes=per_frame)
        if descriptors:
            soft_limit, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
            if soft_limit != resource.RLIM_INFINITY:
                try:
                    open_descriptors = len(os.listdir("/proc/self/fd"))
                except OSError:
                    # Unknown process occupancy cannot authorize optional copies.
                    open_descriptors = soft_limit
                descriptor_budget = max(0, soft_limit - open_descriptors) // HOST_DESCRIPTOR_CACHE_DIVISOR
                capacity = min(capacity, 1 + descriptor_budget // descriptors)
                self._pool_budget.update(
                    host_extra_descriptors=descriptor_budget, host_frame_shared_storages=descriptors
                )
        # Host intermediates must exist before fork. Apply the declared minimum
        # device cost before duplicating them; actual mappings and free-memory
        # telemetry can reduce this upper bound again after initialization.
        if capacity < 1:
            raise RuntimeError("Simpler exposes no dispatch resource identities")
        # A program's device windows can bound its own pre-fork Host
        # copies. The shared Host frame directory must fit the largest
        # eligible program, even when other programs can only use slot 0.
        for state in self._states.values():
            declared_costs: dict[int, int] = {}
            plan = state.get("domain_plan")
            if plan is not None:
                for domain in plan.declarations:
                    for rank in domain.workers:
                        declared_costs[rank] = (
                            declared_costs.get(rank, 0) + domain.window_size + DOMAIN_CONTEXT_RESERVE_BYTES
                        )
            largest_cost = max(declared_costs.values(), default=0)
            state["host_frame_capacity"] = (
                min(capacity, 1 + DEVICE_DOMAIN_CACHE_LIMIT_BYTES // largest_cost)
                if largest_cost
                else capacity
            )
        self._allocate_extra_dispatch_frames(
            max((s["host_frame_capacity"] for s in self._states.values()), default=capacity)
        )

    def _allocate_extra_dispatch_frames(self, capacity: int) -> None:
        for slot in range(1, capacity):
            self._dispatch_frames.append(_DispatchFrame(slot))
            for state in self._states.values():
                if slot >= state.get("host_frame_capacity", capacity):
                    continue
                tensors: dict[str, Any] = {}
                if state["alloc_fn"] is not None:
                    _call_alloc_intermediates(state["alloc_fn"], tensors, state["device_nums"])
                state["base_tensor_frames"] += (tensors,)

    def _reclaim_completed_dispatches(self) -> None:
        """One event waiter retires any completed run, without FIFO head blocking."""
        while True:
            with self._dispatch_cv:
                if self._completion_stop:
                    return
                owners: dict[Any, DistributedRunHandle] = {}
                for handle in self._active_dispatch_handles:
                    native = handle._native_handle
                    if native is not None:
                        owners[native] = handle
            observing = True
            try:
                native = self._w.wait_any(tuple(owners))
                observing = False
                if native is None:
                    continue
                handle = owners.get(native)
                if handle is not None:
                    handle._result(None, observe_error=False)
            except BaseException as exc:  # noqa: BLE001 - publish failure and wake every blocked submit
                with self._dispatch_cv:
                    if self._completion_stop:
                        return
                    if (observing or self._persistent) and self._persistent_error is None:
                        self._persistent_error = exc
                    self._dispatch_cv.notify_all()
                if observing:
                    return

    def _wake_completion_waiter(self) -> None:
        if self._completion_events:
            self._w.wake_wait_any()

    def _retained_domain_provider(
        self, orch: Any, namespace: str, *, allow_allocate: bool
    ) -> Callable[..., _RetainedDomainLease]:
        """Bind one namespace and refuse allocation after its pool is sealed."""
        domains = self._persistent_domains_by_program.setdefault(namespace, {})

        def provide(**kwargs: Any) -> _RetainedDomainLease:
            name = str(kwargs["name"])
            spec = self._persistent_domain_spec(kwargs)
            previous = domains.get(name)
            if previous is not None and previous[0] != spec:
                raise ValueError(
                    f"persistent CommDomain {name!r} changed specification for program {namespace}"
                )
            if not allow_allocate:
                if previous is None:
                    raise RuntimeError(f"CommDomain {name!r} was not prewarmed for dispatch pool {namespace}")
                handle = orch.get_domain(f"{namespace}:{name}")
                if handle is not previous[1] or not handle.retain_after_run:
                    raise RuntimeError(f"CommDomain {name!r} changed identity in dispatch pool {namespace}")
            else:
                runtime_kwargs = dict(kwargs)
                runtime_kwargs["name"] = f"{namespace}:{name}"
                runtime_kwargs["members"] = runtime_kwargs.pop("workers")
                runtime_kwargs["retain_after_run"] = True
                handle = orch.get_or_allocate_domain(**runtime_kwargs)
                domains[name] = (spec, handle)
            return _RetainedDomainLease(handle)

        return provide

    def _prewarm_domain_frame(self, state: dict[str, Any], slot: int) -> None:
        namespace = f"{state['persistent_id']}:frame{slot}"

        def prewarm(orch: Any, _args: Any, _config: Any) -> None:
            state["domain_plan"].warm(self._retained_domain_provider(orch, namespace, allow_allocate=True))

        self._w.submit(prewarm).result()

    def _prewarm_dispatch_domains(self) -> None:
        """Provision bounded extra domains; one baseline copy is always permitted."""
        if not self._persistent:
            return
        if self._active_dispatch_handles or self._accepting_dispatches:
            raise RuntimeError("Communication domain pools must be prewarmed before dispatch admission")
        states = [s for s in self._states.values() if s.get("domain_plan") is not None]
        if not states:
            return

        def available_device_bytes() -> dict[int, int]:
            return {
                rank: int(self._w.device_memory_info(rank).free_bytes)
                for rank in range(len(self.dc.device_ids))
            }

        try:
            memory_before = available_device_bytes()
        except NotImplementedError:
            # An unmeasured device budget grants only the baseline set.
            memory_before = {}
        costs: list[tuple[dict[str, Any], dict[int, int]]] = []
        for state in states:
            self._prewarm_domain_frame(state, 0)
            state["domain_pool_ids"] = (f"{state['persistent_id']}:frame0",)
            if memory_before:
                memory_after = available_device_bytes()
                costs.append((state, self._domain_frame_costs(state, memory_before, memory_after)))
                memory_before = memory_after

        remaining = {
            rank: min(DEVICE_DOMAIN_CACHE_LIMIT_BYTES, max(0, free) // FREE_MEMORY_CACHE_DIVISOR)
            for rank, free in memory_before.items()
        }
        for rank, budget in remaining.items():
            self._pool_budget[f"device_rank_{rank}_extra_bytes"] = budget
        # Offer one extra slot per program per round. Charge every funded set
        # to a shared per-rank budget without charging it to unrelated programs.
        costs.sort(key=lambda item: max(item[1].values()))
        for slot in range(1, len(self._dispatch_frames)):
            for state, per_rank in costs:
                if slot >= len(state["base_tensor_frames"]) or len(state["domain_pool_ids"]) != slot:
                    continue
                if any(remaining[rank] < cost for rank, cost in per_rank.items()):
                    continue
                self._prewarm_domain_frame(state, slot)
                state["domain_pool_ids"] += (f"{state['persistent_id']}:frame{slot}",)
                for rank, cost in per_rank.items():
                    remaining[rank] -= cost
        for state in states:
            state["base_tensor_frames"] = state["base_tensor_frames"][: len(state["domain_pool_ids"])]

    def _domain_frame_costs(
        self, state: dict[str, Any], memory_before: dict[int, int], memory_after: dict[int, int]
    ) -> dict[int, int]:
        program_id = state["persistent_id"]
        per_rank: dict[int, int] = {}
        for _spec, handle in self._persistent_domains_by_program[f"{program_id}:frame0"].values():
            for rank, context in handle.contexts.items():
                per_rank[rank] = (
                    per_rank.get(rank, 0) + int(context.actual_window_size) + DOMAIN_CONTEXT_RESERVE_BYTES
                )
        if not per_rank:
            raise RuntimeError("Communication domain has no accountable physical mapping")
        for rank, cost in per_rank.items():
            per_rank[rank] = max(cost, memory_before[rank] - memory_after[rank])
            self._pool_budget[f"device_{program_id}_rank_{rank}_frame_bytes"] = per_rank[rank]
        return per_rank

    def _start_completion_reaper(self) -> None:
        self._completion_thread = threading.Thread(
            target=self._reclaim_completed_dispatches, name="pypto-dispatch-retirement", daemon=True
        )
        self._completion_thread.start()

    def _stop_completion_reaper(self) -> None:
        """Wake the event observer before joining it during close."""
        if self._completion_thread is not None:
            with self._dispatch_cv:
                self._completion_stop = True
            self._w.cancel_wait_any()
            if self._completion_thread.ident is not None:
                self._completion_thread.join()
            self._completion_thread = None

    @staticmethod
    def _check_compatible(prog: DistributedCompiledProgram, primary: DistributedCompiledProgram) -> None:
        """Reject programs that cannot share one L3 worker with *primary*."""
        if prog.platform != primary.platform:
            raise ValueError(
                "DistributedWorker multi-program mode requires the same platform: "
                f"{primary.platform!r} != {prog.platform!r}"
            )
        primary_ids = list(primary._distributed_config.device_ids)
        if list(prog._distributed_config.device_ids) != primary_ids:
            raise ValueError(
                "DistributedWorker multi-program mode requires the same device_ids: "
                f"{primary_ids} != {list(prog._distributed_config.device_ids)}"
            )

    @staticmethod
    def _unify_runtime(runtime_name: str | None, prog_runtime: str) -> str:
        """Return the shared runtime name, rejecting a per-program mismatch."""
        if runtime_name is None:
            return prog_runtime
        if runtime_name != prog_runtime:
            raise ValueError(
                "DistributedWorker multi-program mode requires the same runtime: "
                f"{runtime_name!r} != {prog_runtime!r}"
            )
        return runtime_name

    def _acquire_dispatch_frame(self, slot_count: int | None = None) -> tuple[_DispatchFrame, int]:
        """Select an idle frame or wait for retirement before preparing the dispatch."""
        eligible = self._dispatch_frames[:slot_count]
        while True:
            with self._dispatch_cv:
                self._raise_persistent_error()
                if not self._accepting_dispatches:
                    raise RuntimeError("DistributedWorker.submit() called while the worker is closing")
                if any(frame.abandoned for frame in self._dispatch_frames):
                    raise RuntimeError("DistributedWorker has an abandoned native run; close the worker")
                frame = next((candidate for candidate in eligible if not candidate.in_use), None)
                if frame is not None:
                    if frame.cleanup:
                        raise RuntimeError(
                            "DistributedWorker dispatch frame retained stale cleanup callbacks"
                        )
                    dispatch_id = self._next_dispatch_id
                    self._next_dispatch_id += 1
                    return frame, dispatch_id
                if not self._active_dispatch_handles:
                    raise RuntimeError(
                        "DistributedWorker dispatch frames are occupied without owning handles"
                    )
                if self._completion_events:
                    self._dispatch_cv.wait()
                    continue
                oldest = min(self._active_dispatch_handles, key=lambda handle: handle._dispatch_id)
            try:
                oldest._result(None, observe_error=False)
            except BaseException:  # noqa: BLE001 - the handle retains its terminal error
                if not oldest._terminal:
                    raise

    @staticmethod
    def _run_dispatch_cleanup(cleanup: list[Callable[[], None]]) -> None:
        """Run and consume terminal callbacks, preserving the first failure."""
        first_error: BaseException | None = None
        while cleanup:
            callback = cleanup.pop()
            try:
                callback()
            except BaseException as exc:  # noqa: BLE001 - every cleanup must still be attempted
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def _release_unpublished_dispatch_frame(self, frame: _DispatchFrame) -> None:
        """Return a frame whose submission failed before handle publication."""
        try:
            self._run_dispatch_cleanup(frame.cleanup)
        finally:
            with self._dispatch_cv:
                frame.clear()
                self._dispatch_cv.notify_all()

    def _discard_unsubmitted_dispatch_handle(
        self,
        handle: DistributedRunHandle,
        frame: _DispatchFrame,
    ) -> None:
        """Discard a provisional handle after submission failed before acceptance."""
        with self._dispatch_cv:
            self._active_dispatch_handles.discard(handle)
            if frame.handle is handle:
                frame.handle = None
        if not frame.abandoned:
            self._release_unpublished_dispatch_frame(frame)

    def _accepted_native_handles(self) -> set[Any] | None:
        """Snapshot all accepted runs, including those retained for whole-worker teardown."""
        handles: Any = getattr(self._w, "_accepted_run_handles", None)
        lifecycle_cv = getattr(self._w, "_hierarchical_start_cv", None)
        if not isinstance(handles, set) or lifecycle_cv is None:
            return None
        with lifecycle_cv:
            abandoned = getattr(self._w, "_abandoned_run_handles", ())
            return set(cast("set[Any]", handles)).union(abandoned)

    def _recover_accepted_native_handle(self, before: set[Any] | None) -> Any | None:
        """Recover the sole handle accepted while one serialized submit ran."""
        if before is None:
            return None
        after = self._accepted_native_handles()
        if after is None:
            return None
        accepted = after - before
        if len(accepted) != 1:
            return None
        return next(iter(accepted))

    def _retire_dispatch_handle(
        self,
        handle: DistributedRunHandle,
        frame: _DispatchFrame,
        error: BaseException | None,
        *,
        abandoned: bool,
    ) -> None:
        """Retire the handle and retain an unfenced frame until native teardown."""
        with self._dispatch_cv:
            if error is not None and self._persistent and self._persistent_error is None:
                self._persistent_error = error
            if error is not None and not handle._error_observed:
                self._unobserved_dispatch_errors[handle] = error
            self._active_dispatch_handles.discard(handle)
            if frame.handle is handle:
                if error is not None:
                    for domain in frame.external_domains:
                        if domain._state is DomainState.LIVE:
                            domain._state = DomainState.INVALID
                if abandoned:
                    frame.abandoned = True
                else:
                    frame.clear()
            self._dispatch_cv.notify_all()

    @staticmethod
    def _remember_close_error(
        first_error: BaseException | None,
        error: BaseException,
    ) -> BaseException:
        """Retain the first close failure and chain one teardown failure."""
        if first_error is None:
            return error
        if first_error is not error and first_error.__context__ is None:
            first_error.__context__ = error
        return first_error

    @staticmethod
    def _persistent_domain_spec(kwargs: dict[str, Any]) -> tuple[Any, ...]:
        """Build a stable identity tuple for one generated CommDomain request."""
        buffers = tuple(
            (buffer.name, buffer.dtype, int(buffer.count), int(buffer.nbytes))
            for buffer in kwargs.get("buffers", ())
        )
        return (
            tuple(int(worker) for worker in kwargs["workers"]),
            int(kwargs["window_size"]),
            buffers,
            str(
                getattr(kwargs.get("memory_source", "device"), "name", kwargs.get("memory_source", "device"))
            ).lower(),
            tuple(sorted(kwargs.get("workspace_engines", ()))),
            tuple(getattr(kwargs.get("initializer"), "bindings", ())),
        )

    def _reset_persistent_domains(
        self,
        orch: Any,
        domains: dict[str, tuple[tuple[Any, ...], Any]],
        reset_buffers: dict[int, Any],
    ) -> None:
        """Restore all retained communication buffers to zero, regardless of backing.

        Device windows use staged zero buffers; Host windows are zeroed through
        their CPU mappings while Simpler holds its submit lock.
        """
        for domain_name, (spec, handle) in domains.items():
            _workers, window_nbytes, buffer_specs, memory_source, *_resource_spec = spec
            for worker_id in handle.workers:
                actual_window_size = int(handle[worker_id].actual_window_size)
                # Physical mappings can be rounded up to the platform's allocation
                # granularity. Named buffers cover only the requested extent.
                if actual_window_size < int(window_nbytes):
                    raise RuntimeError(
                        f"persistent CommDomain {domain_name!r} window on worker {worker_id} is too small: "
                        f"{actual_window_size} < {window_nbytes}"
                    )
            for buffer_name, _dtype, _count, buffer_nbytes in buffer_specs:
                nbytes = int(buffer_nbytes)
                for worker_id in handle.workers:
                    dst_buffer = handle[worker_id].buffers[buffer_name]
                    if int(dst_buffer.nbytes) != nbytes:
                        raise RuntimeError(
                            f"persistent CommDomain buffer {buffer_name!r} changed size: "
                            f"{dst_buffer.nbytes} != {nbytes}"
                        )
                    if memory_source == "host":
                        # Each named buffer's shm covers the whole rank window.
                        # Apply its offset and leave physical padding untouched.
                        offset, _ = handle.buffer_range(buffer_name)
                        with dst_buffer.shm.buf[offset : offset + nbytes] as target:
                            if len(target) != nbytes:
                                raise RuntimeError(
                                    f"persistent Host buffer {buffer_name!r} mapping is too small: "
                                    f"{len(target)} < {nbytes}"
                                )
                            if nbytes:
                                ctypes.memset(ctypes.addressof(ctypes.c_char.from_buffer(target)), 0, nbytes)
                    else:
                        orch.copy_to(dst_buffer, reset_buffers[nbytes])

    def _prepare_persistent_reset_buffers(
        self,
        domains: dict[str, tuple[tuple[Any, ...], Any]],
        reset_buffers: dict[int, Any],
    ) -> None:
        """Stage zeros for Device windows; Host windows need no staging allocation."""
        for domain_name, (spec, _handle) in domains.items():
            _workers, window_nbytes, buffer_specs, memory_source, *_resource_spec = spec
            named_nbytes = sum(int(buffer_spec[3]) for buffer_spec in buffer_specs)
            if named_nbytes != int(window_nbytes):
                raise RuntimeError(
                    f"persistent CommDomain {domain_name!r} reset requires named buffers "
                    "to cover its window: "
                    f"named bytes {named_nbytes} != window size {window_nbytes}"
                )
            if memory_source == "host":
                continue
            for _name, _dtype, _count, buffer_nbytes in buffer_specs:
                nbytes = int(buffer_nbytes)
                if nbytes in reset_buffers:
                    continue
                zero_buffer = self._w.create_buffer(nbytes)
                reset_buffers[nbytes] = zero_buffer
                ctypes.memset(int(zero_buffer.base), 0, nbytes)

    def _release_persistent_reset_buffers(self, reset_buffers: dict[int, Any]) -> None:
        """Release request-local reset buffers after the run callback unlocks."""
        first_error: BaseException | None = None
        for buffer in reset_buffers.values():
            try:
                self._w.release_buffer(buffer)
            except BaseException as exc:  # noqa: BLE001 - best-effort release of every staging buffer
                if first_error is None:
                    first_error = exc
        reset_buffers.clear()
        if first_error is not None:
            raise first_error

    def _release_persistent_domains(
        self,
        domains_by_program: dict[str, dict[str, tuple[tuple[Any, ...], Any]]],
    ) -> None:
        """Release retained domains after the last request run-fence."""
        handles = [
            handle
            for program_domains in reversed(tuple(domains_by_program.values()))
            for _spec, handle in reversed(tuple(program_domains.values()))
        ]
        for handle in handles:
            handle.release()
        not_freed = [handle for handle in handles if not bool(getattr(handle, "freed", False))]
        if not_freed:
            names = ", ".join(repr(handle.name) for handle in not_freed)
            raise RuntimeError(f"persistent CommDomain release did not free: {names}")

    def _submit_persistent(
        self,
        state: dict[str, Any],
        tensors: dict[str, Any],
        call_config: Any,
        keepalive: list[Any],
        cleanup: list[Callable[[], None]],
        *,
        frame_slot: int | None = None,
        completion_callback: Callable[[BaseException | None], None] | None = None,
    ) -> Any:
        """Submit one persistent request directly through Simpler."""
        self._raise_persistent_error()
        domains_by_program = self._persistent_domains_by_program
        program_id = str(state["persistent_id"])
        pool_ids = state.get("domain_pool_ids")
        if pool_ids is not None:
            if frame_slot is None:
                raise RuntimeError("A pooled communication dispatch requires its owning frame")
            program_id = pool_ids[frame_slot]
        program_domains = domains_by_program.get(program_id)
        predecessor = self._success_predecessor
        if predecessor is not None and (
            (pool_ids is None and state.get("domain_controls", True))
            or (self._reset_persistent_windows and program_domains)
        ):
            # Settle the dependency before dynamic allocation or reset so the
            # graph callback can use the ordinary device control path.
            predecessor.result()
            predecessor = None
        reset_buffers: dict[int, Any] = {}

        def release_reset_buffers() -> None:
            self._release_persistent_reset_buffers(reset_buffers)

        # Buffer creation is direct control and must happen before Simpler
        # enters the serialized graph callback. Its release is registered on
        # the PyPTO dispatch frame and therefore runs only after the async
        # native handle reaches a terminal state (or submission is rejected).
        cleanup.append(release_reset_buffers)
        if program_domains and self._reset_persistent_windows:
            self._prepare_persistent_reset_buffers(program_domains, reset_buffers)

        def run_request(
            orch: Any,
            _args: Any,
            _config: Any,
        ) -> None:
            domain_provider = self._retained_domain_provider(
                orch, program_id, allow_allocate=pool_ids is None
            )
            if pool_ids is not None:
                orch.declare_comm_domains(
                    tuple(handle for _spec, handle in domains_by_program[program_id].values())
                )

            program_domains = domains_by_program.get(program_id)
            if program_domains and self._reset_persistent_windows:
                self._reset_persistent_domains(orch, program_domains, reset_buffers)
            _reset_dfx_dispatch_state(orch, state["chip_cids"], dispatch_idx=self._dfx_dispatch_idx)
            state["entry_fn"](
                orch,
                _args,
                call_config,
                tensors=tensors,
                callables=state["chip_cids"],
                sub_ids=state["sub_ids"],
                _keep=keepalive,
                world_size=state["device_nums"],
                _domain_provider=domain_provider,
                **({"_window_sources": state["window_sources"]} if state["window_sources"] else {}),
            )

        try:
            args = (state["entry_args"],) if "entry_args" in state else ()
            if not self._completion_events:
                return self._w.submit(run_request, *args)
            native = self._w.submit(
                run_request,
                *args,
                success_predecessor=predecessor,
                completion_callback=completion_callback,
            )
            self._success_predecessor = native
            return native
        except Exception as exc:
            self._persistent_error = exc
            self._persistent_error_reported = True
            raise

    def _raise_persistent_error(self) -> None:
        """Raise the terminal persistent failure and mark it as delivered."""
        if self._persistent_error is not None:
            self._persistent_error_reported = True
            raise self._persistent_error

    def _submit_prepared_native(
        self,
        state: dict[str, Any],
        tensors: dict[str, Any],
        call_config: Any,
        keepalive: list[Any],
        cleanup: list[Callable[[], None]],
        *,
        frame_slot: int | None = None,
        completion_callback: Callable[[BaseException | None], None] | None = None,
    ) -> Any:
        """Submit through either the ordinary or persistent prepared path."""
        if self._persistent:
            return self._submit_persistent(
                state,
                tensors,
                call_config,
                keepalive,
                cleanup,
                frame_slot=frame_slot,
                completion_callback=completion_callback,
            )
        # The prepared worker reuses one child across submits, so the DFX
        # dispatch counter must continue across runs like the child's own
        # capture counter does.
        return _submit_dispatch(
            self._w,
            state["entry_fn"],
            tensors,
            state["chip_cids"],
            state["sub_ids"],
            call_config,
            state["device_nums"],
            keepalive,
            dfx_dispatch_idx=self._dfx_dispatch_idx,
            window_sources=state["window_sources"],
            **({"entry_args": state["entry_args"]} if "entry_args" in state else {}),
        )

    def _submit_native_dispatch(
        self,
        handle: DistributedRunHandle,
        frame: _DispatchFrame,
        state: dict[str, Any],
        tensors: dict[str, Any],
        call_config: Any,
    ) -> None:
        """Install or recover the native handle for one published frame."""

        def finalize(error: BaseException | None) -> None:
            if self._unconfirmed_reclamation is not None and isinstance(error, self._unconfirmed_reclamation):
                frame.abandoned = True
                return
            self._run_dispatch_cleanup(frame.cleanup)
            if error is None and handle._postprocess is not None:
                handle._postprocess()

        handle._native_finalizes = self._persistent and self._completion_events
        accepted_before = self._accepted_native_handles()
        try:
            native = self._submit_prepared_native(
                state,
                tensors,
                call_config,
                frame.keepalive,
                frame.cleanup,
                frame_slot=frame.slot_id,
                completion_callback=finalize if handle._native_finalizes else None,
            )
            handle._install_native_handle(native)
        except BaseException as exc:
            if handle._native_handle is None:
                handle._install_native_handle(self._recover_accepted_native_handle(accepted_before))
            if handle._native_handle is None:
                if self._persistent and self._persistent_error is None:
                    self._persistent_error = exc
                    self._persistent_error_reported = True
                self._discard_unsubmitted_dispatch_handle(handle, frame)
            else:
                if handle._native_finalizes:
                    self._success_predecessor = handle._native_handle
                self._wake_completion_waiter()
            raise
        self._wake_completion_waiter()

    # ------------------------------------------------------------------
    # Device memory primitives
    #
    # Simpler's public Worker methods own lifecycle admission and serialize
    # device control against close() and in-flight hierarchical runs. Keep all
    # memory traffic on that public surface instead of bypassing its lease via
    # the private Orchestrator facade.
    # ------------------------------------------------------------------

    def malloc(self, nbytes: int, *, worker_id: int = 0, exportable: bool = False) -> int:
        """Allocate ``nbytes`` on chip *worker_id*; return its owner-local device pointer.

        exportable=True requests onboard VMM storage for a same-host external consumer.
        The returned pointer belongs to the chip owner; consumers import their own VA.
        """
        self._require_open("malloc")
        if type(nbytes) is not int or nbytes <= 0:
            raise ValueError(f"nbytes must be a positive int, got {nbytes!r}")
        from simpler.task_interface import DataType  # noqa: PLC0415

        if exportable:
            handle = self._w.alloc_child_tensor(worker_id, (nbytes,), DataType.UINT8, exportable=True)
        else:
            handle = self._w.alloc_child_tensor(worker_id, (nbytes,), DataType.UINT8)
        try:
            ptr = int(handle.base)
        except (AttributeError, TypeError, ValueError) as e:
            with suppress(Exception):
                self._w.free(handle)
            raise TypeError("simpler Worker.alloc_child_tensor() must return a Buffer") from e
        if ptr <= 0:
            with suppress(Exception):
                self._w.free(handle)
            raise ValueError(f"simpler Worker.alloc_child_tensor() returned invalid Buffer base {ptr!r}")
        self._device_buffers[(worker_id, ptr)] = handle
        return ptr

    def _device_buffer(self, ptr: int, worker_id: int, op: str) -> Any:
        try:
            return self._device_buffers[(worker_id, ptr)]
        except KeyError as e:
            raise ValueError(
                f"DistributedWorker.{op}() requires the allocation base returned by "
                f"this worker's malloc(..., worker_id={worker_id}); got 0x{ptr:x}. "
                "PyPTO cannot safely reconstruct an owner Buffer for an interior pointer."
            ) from e

    def _buffer_for_ptr(self, ptr: int, *, worker_id: int = 0) -> Any:
        return self._device_buffer(ptr, worker_id, "alloc_tensor")

    def free(self, ptr: int, *, worker_id: int = 0) -> None:
        """Release a pointer previously returned by :meth:`malloc`."""
        self._require_open("free")
        handle = self._device_buffer(ptr, worker_id, "free")
        self._w.free(handle)
        del self._device_buffers[(worker_id, ptr)]

    def committed_device_memory(self, worker_id: int = 0) -> int:
        """Total device HBM (bytes) committed by chip *worker_id*'s ``MemoryAllocator``
        (tensors + pooled arenas + runtime buffers). Routes through the underlying
        simpler ``Worker(level=3)`` facade, which forwards a
        ``CTRL_COMMITTED_DEVICE_MEMORY`` query to the forked chip child. Sum across
        ``worker_id``s for a multi-chip total."""
        self._require_open("committed_device_memory")
        if self._w is None:
            return 0
        return int(self._w.committed_device_memory(worker_id))

    def device_memory_info(self, worker_id: int = 0) -> tuple[int, int]:
        """Free and total device HBM (bytes) as the driver sees it, for the device
        chip *worker_id* runs on. Routes through the underlying simpler
        ``Worker(level=3)`` facade, which forwards the query to the forked chip child.

        This is a device-wide snapshot and answers a different question from
        :meth:`committed_device_memory`, which reports only what this worker's own
        ``MemoryAllocator`` has committed. Anything else on the card -- another
        process, another worker, the driver itself -- moves ``free_bytes`` without
        moving that committed total.

        Unlike :meth:`committed_device_memory`, a failed query is never softened
        into a zero here: a caller sizing a KV cache from a fabricated ``(0, 0)``
        would silently under-allocate, so the underlying error propagates instead.
        Simulator backends synthesize no device-wide memory and raise
        ``NotImplementedError``.

        Returns:
            ``(free_bytes, total_bytes)``, both as Python ints.
        """
        self._require_open("device_memory_info")
        info = self._w.device_memory_info(worker_id)
        return int(info.free_bytes), int(info.total_bytes)

    @staticmethod
    def _storage_span(tensor: torch.Tensor) -> tuple[int, int]:
        """``(start, stop)`` of the *allocation* backing *tensor*, not of the view itself.

        Every view of one storage answers with the identical span, which is what makes one
        allocation resolve to one Buffer no matter which views the caller listed.
        """
        storage = tensor.untyped_storage()
        base = int(storage.data_ptr())
        return base, base + int(storage.nbytes())

    @classmethod
    def _resolve_inherited_host_tensors(
        cls,
        entries: Sequence[torch.Tensor | ReadOnlyHostTensor] | None,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[tuple[tuple[int, int], bool], ...]]:
        """Validate the listed entries and reduce them to ``(tensors, spans)``.

        `copy_to` / `copy_from` stage through a simpler-owned shm Buffer so an ordinary
        post-fork tensor is a legal endpoint. That relaxation costs one full copy of the
        payload, which a fork-inherited range visible across processes does not need: parent
        and child see the same pages, so it can be named in place. The extents are recorded
        here, while the tensors are still in hand, since an address alone says nothing about
        its backing.

        Listing a tensor is the caller's guarantee that the backing is cross-process visible
        (see the class docstring). It is not inferred, because no portable check exists:
        ``torch.is_shared()`` answers "is this storage a torch shared-memory allocation",
        which is a different question. A read-only MAP_SHARED file mapping built with ``mmap``
        + ``from_numpy`` is genuinely shared at the OS level and still reports False, so
        inference would reject exactly the case that benefits most, while reading
        ``/proc/self/maps`` would tie this file to Linux and the simulator also runs on macOS.

        A span is one *allocation* (the tensor's storage), not the listed view's extent: the
        allocation is the unit a Buffer names, so every view of one storage collapses to one
        span and reaches its own bytes by offset. Recording view extents instead would make
        the number of Buffers a function of which views the caller happened to list — two
        disjoint slices of one storage would name it twice. Naming the storage widens the
        guarantee from the listed view to the allocation containing it, which holds for free:
        a storage is one mapping, so if any part of it is cross-process visible, all of it is.
        This mirrors how the runtime's own dispatch path names a host tensor
        (``Worker.make_tensor_arg`` memoizes per storage base, then separates views by
        ``byte_offset``).
        """
        listed = tuple(entries) if entries is not None else ()
        tensors: list[torch.Tensor] = []
        span_read_only: dict[tuple[int, int], bool] = {}
        for entry in listed:
            is_marked = isinstance(entry, ReadOnlyHostTensor)
            tensor = entry.tensor if is_marked else entry
            if not isinstance(tensor, torch.Tensor):  # pyright: ignore[reportUnnecessaryIsInstance] -- mistyped-input guard
                raise TypeError(
                    "DistributedWorker inherited_host_tensors entries must be torch.Tensor or "
                    f"ReadOnlyHostTensor objects, got {type(entry).__name__}."
                )
            if tensor.device.type != "cpu" or not tensor.is_contiguous():
                raise ValueError(
                    "DistributedWorker inherited_host_tensors must be contiguous CPU tensors; "
                    f"got device={tensor.device} shape={tuple(tensor.shape)}."
                )
            tensors.append(tensor)
            span = cls._storage_span(tensor)
            previous = span_read_only.get(span)
            # One allocation, one Buffer, so one access mode. Taking the narrower would make a
            # later copy_from fail for a range the caller did list as writable; taking the wider
            # would discard a read-only guarantee. Neither is recoverable, so refuse instead.
            if previous is not None and previous != is_marked:
                raise ValueError(
                    f"DistributedWorker inherited_host_tensors: the allocation at 0x{span[0]:x} is "
                    "listed both read-only and writable; one allocation has one access mode."
                )
            span_read_only[span] = is_marked
        return tuple(tensors), tuple(sorted(span_read_only.items()))

    def _named_buffer_for_span(self, host_ptr: int, nbytes: int, *, read_only: bool) -> Any:
        """Return the unique runtime Buffer object for one inherited allocation.

        The access mode is fixed here and never revisited: one Buffer carries one canonical
        identity, ``ImportRegistry.materialize`` refuses a second descriptor for an identity it
        already handed out, and ``re_export`` copies access through rather than narrowing it. A
        span therefore cannot be READ for uploads and READWRITE for read-backs, so the default is
        the writable one a bidirectional span needs, and only a span the caller explicitly marked
        :class:`ReadOnlyHostTensor` keeps READ — which is what lets the ABI refuse a D2H into a
        mapping that would fault on the store.
        """
        from simpler.buffer import (  # noqa: PLC0415
            AccessMode,
            BackendKind,
            mint_owner_instance_id,
            wrap_fork_inherited,
        )

        key = (int(host_ptr), int(nbytes))
        with self._named_host_buffer_mu:
            cached = self._named_host_buffers.get(key)
            if cached is not None:
                return cached
            owner = self._buffer_owner_id
            if owner is None:
                owner = mint_owner_instance_id()
                self._buffer_owner_id = owner
            self._buffer_id_seq += 1
            buffer = wrap_fork_inherited(
                host_ptr,
                nbytes,
                owner,
                self._buffer_id_seq,
                access=AccessMode.READ if read_only else AccessMode.READWRITE,
                backend_kind=BackendKind.FORK_SHM,
            )
            self._named_host_buffers[key] = buffer
            return buffer

    def _named_host_buffer(self, host_ptr: int, nbytes: int) -> tuple[Any, int, bool] | None:
        """Name a fork-inherited MAP_SHARED host range in place, or ``None`` to stage it.

        Only memory registered through ``inherited_host_tensors`` can be named at all: it
        predates the fork, so every child holds it at the same virtual address and the copy
        needs no staging buffer and no host-side memcpy. A tensor allocated after
        ``prepare`` has no mapping in the child, so the caller stages it.

        **The list is the guarantee.** Listing a tensor in ``inherited_host_tensors``
        asserts that its backing is visible across processes and stays valid for the
        worker's lifetime, so any range inside a listed span is named in place. Nothing is
        inferred and nothing is rejected: ``torch.is_shared()`` is a one-way signal, so
        deciding from it would refuse a read-only ``MAP_SHARED`` file mapping — which
        reports ``False`` while being perfectly safe to name — and reading
        ``/proc/self/maps`` would tie this to Linux while the simulator also runs on macOS.
        A ``MAP_PRIVATE`` backing is unsupported here rather than handled: the child keeps
        reading its pre-fork snapshot, so the caller would upload stale bytes.

        A whole registered allocation is wrapped as one Buffer. A requested sub-range returns
        that same Buffer object plus its offset within the allocation and whether the caller
        marked it read-only, so the runtime copy API reaches the sub-range without a second
        Buffer for the same memory.
        """
        end = host_ptr + nbytes
        for (start, stop), read_only in self._inherited_host_spans:
            if host_ptr < start or end > stop:
                continue
            span_nbytes = stop - start
            buffer = self._named_buffer_for_span(start, span_nbytes, read_only=read_only)
            return buffer, host_ptr - start, read_only
        return None

    def copy_to(
        self,
        dst_dev_ptr: int,
        src_host_ptr: int,
        nbytes: int,
        *,
        dst_offset: int = 0,
        src_offset: int = 0,
        worker_id: int = 0,
    ) -> None:
        """H2D copy: ``nbytes`` from ``src_host_ptr + src_offset`` to ``dst_dev_ptr + dst_offset``."""
        self._require_open("copy_to")
        dst = self._device_buffer(dst_dev_ptr, worker_id, "copy_to")
        if type(dst_offset) is not int or dst_offset < 0:
            raise ValueError(f"dst_offset must be a non-negative int, got {dst_offset!r}")
        if type(src_offset) is not int or src_offset < 0:
            raise ValueError(f"src_offset must be a non-negative int, got {src_offset!r}")
        if type(nbytes) is not int or nbytes <= 0:
            raise ValueError(f"nbytes must be a positive int, got {nbytes!r}")

        allocation_nbytes = int(dst.nbytes)
        if dst_offset + nbytes > allocation_nbytes:
            raise ValueError(
                f"DistributedWorker.copy_to(dst_offset={dst_offset}, nbytes={nbytes}) exceeds "
                f"allocation size {allocation_nbytes}"
            )

        src_ptr = int(src_host_ptr) + src_offset
        named_src = self._named_host_buffer(src_ptr, int(nbytes))
        if named_src is not None:
            src, named_src_offset, _read_only = named_src
            self._w.copy_to(
                dst,
                src,
                dst_offset=dst_offset,
                src_offset=named_src_offset,
                nbytes=nbytes,
            )
            return
        host = self._w.create_buffer(nbytes)
        try:
            ctypes.memmove(int(host.base), src_ptr, nbytes)
            self._w.copy_to(dst, host, dst_offset=dst_offset, nbytes=nbytes)
        finally:
            self._w.release_buffer(host)

    def copy_from(
        self,
        dst_host_ptr: int,
        src_dev_ptr: int,
        nbytes: int,
        *,
        dst_offset: int = 0,
        src_offset: int = 0,
        worker_id: int = 0,
    ) -> None:
        """D2H copy: ``nbytes`` from ``src_dev_ptr + src_offset`` to ``dst_host_ptr + dst_offset``."""
        self._require_open("copy_from")
        src = self._device_buffer(src_dev_ptr, worker_id, "copy_from")
        if type(dst_offset) is not int or dst_offset < 0:
            raise ValueError(f"dst_offset must be a non-negative int, got {dst_offset!r}")
        if type(src_offset) is not int or src_offset < 0:
            raise ValueError(f"src_offset must be a non-negative int, got {src_offset!r}")
        if type(nbytes) is not int or nbytes <= 0:
            raise ValueError(f"nbytes must be a positive int, got {nbytes!r}")

        allocation_nbytes = int(src.nbytes)
        if src_offset + nbytes > allocation_nbytes:
            raise ValueError(
                f"DistributedWorker.copy_from(src_offset={src_offset}, nbytes={nbytes}) exceeds "
                f"allocation size {allocation_nbytes}"
            )

        dst_ptr = int(dst_host_ptr) + dst_offset
        named_dst = self._named_host_buffer(dst_ptr, int(nbytes))
        if named_dst is not None:
            dst, named_dst_offset, read_only = named_dst
            if read_only:
                raise ValueError(
                    f"DistributedWorker.copy_from: 0x{dst_ptr:x} lies in a host allocation listed as "
                    "ReadOnlyHostTensor; a D2H destination must be writable."
                )
            self._w.copy_from(
                dst,
                src,
                dst_offset=named_dst_offset,
                src_offset=src_offset,
                nbytes=nbytes,
            )
            return
        host = self._w.create_buffer(nbytes)
        try:
            self._w.copy_from(host, src, src_offset=src_offset, nbytes=nbytes)
            ctypes.memmove(dst_ptr, int(host.base), nbytes)
        finally:
            self._w.release_buffer(host)

    # ``alloc_tensor`` / ``free_tensor`` are inherited from Worker ABC. The
    # readiness guard differs from L2; explicit upload validation accepts an
    # ordinary CPU-contiguous tensor because copy_to stages through POSIX shm.

    def _require_ready(self, op: str) -> None:
        # Worker ABC hook: device-memory ops are valid until close().
        self._require_open(op)

    @staticmethod
    def _require_copy_host_tensor(tensor: torch.Tensor, api: str) -> None:
        """Require a CPU-contiguous endpoint for an explicit staged copy.

        ``copy_to`` / ``copy_from`` stage through a simpler-owned POSIX-shm
        Buffer, so the user's tensor no longer needs to predate the worker fork
        or use ``share_memory_()``. Dispatch arguments are different: they still
        cross the wire directly and retain their pre-fork shared-memory rule.
        """
        if tensor.device.type != "cpu" or not tensor.is_contiguous():
            raise ValueError(
                f"{api} requires a CPU, contiguous tensor; got "
                f"device={tensor.device}, contiguous={tensor.is_contiguous()}"
            )

    def _prepare_init(self, init: torch.Tensor) -> torch.Tensor:
        # Explicit copies stage through a simpler-owned POSIX-shm Buffer.
        self._require_copy_host_tensor(init, "DistributedWorker.alloc_tensor(init=...)")
        return init

    def alloc_stacked_tensor(
        self,
        host: torch.Tensor,
        *,
        worker_ids: Sequence[int] | None = None,
    ) -> StackedDeviceTensor:
        """Upload each leading-dim shard of *host* to a worker once; reuse it.

        The leading dimension of *host* is the stack/shard dimension: shard ``i``
        (``host[i]``, shape ``host.shape[1:]``) is uploaded to worker
        ``worker_ids[i]`` and stays resident for the worker's lifetime. Pass the
        returned :class:`~pypto.runtime.StackedDeviceTensor` in place of *host*
        for a leading-dim-sharded program parameter (a ``[B, *tail]`` tensor the
        orchestrator slices per rank: ``for r in range(world_size):
        child(x[r], device=...)``). The generated ``host_orch`` indexes ``x[i]``
        to shard ``i``'s :class:`~pypto.runtime.DeviceTensor`, so the runtime
        skips the per-dispatch H2D upload through its retained Buffer — the stack is
        uploaded once here and reused across every ``rt(...)`` dispatch.

        Args:
            host: A CPU, contiguous ``[B, *tail]`` tensor. Explicit upload
                stages through a runtime-owned shared Buffer, so it may be an
                ordinary tensor created after :meth:`prepare`.
            worker_ids: ``worker_ids[i]`` is the worker that holds shard ``i``
                and whose task consumes ``x[i]``; it MUST equal the worker the
                program submits ``x[i]``'s dispatch to (its ``device=``
                expression). Entries must be distinct and within
                ``[0, world_size)``. Defaults to ``range(B)`` — the canonical
                ``for r in range(world_size): child(x[r], device=r)`` program. A
                permuted/subset placement (``device=perm[r]`` / ``device=2*r``)
                needs the matching ``worker_ids``.

        Returns:
            A :class:`~pypto.runtime.StackedDeviceTensor`; its shards are tracked
            by this worker and auto-freed on :meth:`close` if not released earlier
            via :meth:`free_stacked_tensor`.
        """
        self._require_open("alloc_stacked_tensor")
        if not isinstance(host, torch.Tensor):  # pyright: ignore[reportUnnecessaryIsInstance] -- mistyped-input guard
            raise TypeError(
                f"alloc_stacked_tensor(host=...) expects a torch.Tensor, got {type(host).__name__}"
            )
        # Ahead of every upload on purpose: `alloc_tensor` re-checks the host in
        # `_prepare_init`, but only after its own device malloc, so N concurrent shards
        # would each commit device memory before any of them surfaced this ValueError.
        self._require_copy_host_tensor(host, "alloc_stacked_tensor(host=...)")
        if host.ndim < 2:
            raise ValueError(
                f"alloc_stacked_tensor needs a [B, *tail] tensor (rank >= 2), got shape {tuple(host.shape)}"
            )
        b = int(host.shape[0])
        if b < 1:
            raise ValueError(
                f"alloc_stacked_tensor needs at least one shard in the leading dim, "
                f"got shape {tuple(host.shape)}"
            )
        world = len(self.dc.device_ids)
        ids = list(range(b)) if worker_ids is None else [int(w) for w in worker_ids]
        if len(ids) != b:
            raise ValueError(f"worker_ids has {len(ids)} entries; host leading dim is {b}")
        if len(set(ids)) != len(ids):
            raise ValueError(f"worker_ids must be distinct (one shard per worker), got {ids}")
        for w in ids:
            if not 0 <= w < world:
                raise ValueError(f"worker id {w} out of range [0, {world}) (world_size from device_ids)")

        shards: list[DeviceTensor] = []
        try:
            # Upload the shards concurrently: each one targets a different chip
            # worker, so the H2D transfers overlap instead of running back-to-back
            # at single-chip bandwidth (the device-memory bindings release the GIL,
            # and Simpler serializes provenance-guarded device ops per worker).
            def _upload_shard(i: int, w: int) -> DeviceTensor:
                return self.alloc_tensor(
                    tuple(host.shape[1:]),
                    host.dtype,
                    init=host[i].contiguous(),
                    worker_id=w,
                )

            futures: dict[Future[DeviceTensor], int] = {}
            errors: list[BaseException] = []
            with ThreadPoolExecutor(max_workers=len(ids)) as pool:
                for i, w in enumerate(ids):
                    try:
                        futures[pool.submit(_upload_shard, i, w)] = i
                    except BaseException as exc:
                        # Stop submitting, but still drain what is already running.
                        errors.append(exc)
                        break

            # Leaving the pool joined every submitted task, so this only collects
            # results. Every future is drained even once the group has failed —
            # dropping one would strand a live device buffer with no owner.
            uploaded: dict[int, DeviceTensor] = {}
            for future, index in futures.items():
                try:
                    uploaded[index] = future.result()
                except BaseException as exc:
                    errors.append(exc)

            if errors:
                # A concurrent group can fail anywhere, so the successes are not a
                # prefix of `ids`: roll back by index, against the owning worker.
                for index, shard in uploaded.items():
                    self.free_tensor(shard, worker_id=ids[index])
                raise errors[0]
            shards.extend(uploaded[index] for index in range(len(ids)))
        except Exception:
            # Roll back any shards already uploaded so a mid-loop failure
            # never leaks device memory.
            for shard, w in zip(shards, ids, strict=False):
                self.free_tensor(shard, worker_id=w)
            raise
        return StackedDeviceTensor(shards, tuple(host.shape), tuple(ids))

    def free_stacked_tensor(self, stacked: StackedDeviceTensor) -> None:
        """Release every shard of *stacked* against its owning worker. Idempotent."""
        for shard, w in zip(stacked.shards, stacked.worker_ids, strict=True):
            self.free_tensor(shard, worker_id=w)

    def release_inherited_host_tensor_refs(self) -> None:
        """Release compatibility lifetime references supplied at construction.

        Explicit uploads now stage through POSIX shm and remain valid while the
        caller itself retains the source tensor. Resident :class:`DeviceTensor`
        and :class:`StackedDeviceTensor` allocations are unaffected.
        """
        self._require_open("release_inherited_host_tensor_refs")
        self._inherited_host_tensors = ()
        # No later copy may name these ranges: the parent has dropped its references, so a
        # copy after this point stages rather than wrapping memory nobody vouches for.
        self._inherited_host_spans = ()
        with self._named_host_buffer_mu:
            self._named_host_buffers.clear()

    def copy_stacked_from(self, stacked: StackedDeviceTensor, host: torch.Tensor) -> None:
        """Read every shard of *stacked* back to *host* (D2H) — the read-back
        symmetric to :meth:`alloc_stacked_tensor`.

        Because a :class:`~pypto.runtime.StackedDeviceTensor` skips the
        per-dispatch D2H copy, callers that want the shards' current device
        contents (e.g. a resident KV cache at the end of an L3 step) must read
        them back explicitly. Shard ``i`` is copied from its owning worker
        ``stacked.worker_ids[i]`` into ``host[i]``.

        Args:
            stacked: The resident stacked tensor to read back.
            host: A CPU, contiguous ``[B, *tail]`` tensor whose shape and dtype
                match ``stacked.full_shape`` / ``stacked.dtype``. It may be an
                ordinary tensor allocated after :meth:`prepare`; D2H stages
                through a runtime-owned shared Buffer before copying into it.
        """
        self._require_open("copy_stacked_from")
        if type(stacked) is not StackedDeviceTensor:
            raise TypeError(
                f"copy_stacked_from(stacked=...) expects a StackedDeviceTensor, got {type(stacked).__name__}"
            )
        if not isinstance(host, torch.Tensor):  # pyright: ignore[reportUnnecessaryIsInstance] -- mistyped-input guard
            raise TypeError(f"copy_stacked_from(host=...) expects a torch.Tensor, got {type(host).__name__}")
        if tuple(host.shape) != stacked.full_shape:
            raise ValueError(
                f"host shape {tuple(host.shape)} does not match stacked full_shape {stacked.full_shape}"
            )
        if host.dtype != stacked.dtype:
            raise ValueError(f"host dtype {host.dtype} does not match stacked dtype {stacked.dtype}")
        self._require_copy_host_tensor(host, "copy_stacked_from(host=...)")
        for i, (shard, w) in enumerate(zip(stacked.shards, stacked.worker_ids, strict=True)):
            # `_device_buffer` accepts the allocation base only, not an interior
            # view pointer, so pass the base and let copy_from apply the view's
            # byte offset on the device side. copy_from still owns the
            # child-visible POSIX-shm staging internally.
            self.copy_from(
                host[i].data_ptr(),
                shard.data_ptr - shard.byte_offset,
                shard.nbytes,
                src_offset=shard.byte_offset,
                worker_id=w,
            )

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def __call__(self, *args: Any, config: RunConfig | None = None) -> None:
        """Dispatch the primary compiled program, reusing all setup.

        Pass one argument per program parameter (in-place). Each argument is
        either:

        - a **shared-memory** host ``torch.Tensor`` (call ``.share_memory_()``
          and allocate it **before** :meth:`prepare`, then reuse the same buffer
          across dispatches, updating its contents in place). The forked chip
          worker reads/writes it through the inherited shared mapping; read
          outputs back directly from the tensor — no ``copy_from`` needed.
        - a worker-resident :class:`~pypto.runtime.DeviceTensor` (e.g. a static
          weight from :meth:`alloc_tensor`) or a simpler ``Tensor``.

        A non-shared ``torch.Tensor`` is rejected: a buffer allocated after the
        fork is invisible to the chip worker.

        Available only for single-program workers. When several programs were
        prepared together (multi-program), the target is ambiguous, so this
        raises ``TypeError`` — dispatch explicitly via ``rt.run(compiled, ...)``.

        ``config`` is an optional per-dispatch :class:`RunConfig`: its per-task
        ring-sizing overrides (``ring_task_window`` / ``ring_heap`` /
        ``ring_dep_pool``, each a scalar or a per-ring list of 4 ints) size this
        dispatch's runtime ring buffers without
        touching the prepared program's shared config, so consecutive dispatches
        can use different ring sizes. Its runtime DFX fields are also applied per
        dispatch. On onboard L3, ``enable_chip_swimlane`` executes the workload
        twice on the same prepared worker: first with dep-gen only, then with
        swimlane enabled and dep-gen disabled. Mutable host/resident arguments
        are not restored between those profiling passes and can therefore be
        updated twice. ``None`` snapshots the program's baseline for this
        dispatch.
        """
        if self._multi_program:
            raise TypeError(
                "rt(*args) is ambiguous on a multi-program DistributedWorker; "
                "dispatch explicitly with rt.run(compiled, *args)."
            )
        return self._run_compiled(self._compiled, *args, config=config)

    def _validate_prepared_dispatch_arg(self, info: Any, arg: Any) -> None:
        """Validate one non-scalar argument at the public prepared boundary."""
        from pypto.ir.compiled_program import (  # noqa: PLC0415
            _validate_device_tensor,
            _validate_stacked_tensor,
        )

        if isinstance(arg, StackedDeviceTensor):
            for shard_index, (shard, worker_id) in enumerate(zip(arg.shards, arg.worker_ids, strict=True)):
                self._require_owned_resident_tensor(
                    shard,
                    f"Parameter {info.name!r} shard {shard_index}",
                    worker_id=worker_id,
                )
            _validate_stacked_tensor(arg, info)
        elif isinstance(arg, DeviceTensor):
            self._require_owned_resident_tensor(arg, f"Parameter {info.name!r}")
            _validate_device_tensor(arg, info)
        elif isinstance(arg, torch.Tensor):
            if not arg.is_shared():
                raise TypeError(
                    f"Parameter {info.name!r}: a host torch.Tensor passed to a DistributedWorker "
                    "must be shared memory allocated BEFORE prepare() (call .share_memory_() and "
                    "reuse the same buffer across dispatches), so the forked chip worker can see it."
                )
        elif not _is_simpler_tensor(arg):
            raise TypeError(
                f"DistributedWorker parameter {info.name!r} got {type(arg).__name__}; expected a "
                f"shared-memory torch.Tensor, a DeviceTensor allocated by this worker, a "
                f"StackedDeviceTensor, or a simpler Tensor."
            )

    def _submit_compiled(
        self, compiled: DistributedCompiledProgram, *args: Any, config: RunConfig | None = None
    ) -> DistributedRunHandle:
        """Submit *compiled* on the shared Worker via one bounded frame.

        ``config`` is an optional per-dispatch :class:`RunConfig` whose per-task
        ring sizing and runtime DFX fields apply to this dispatch. When given, a
        fresh ``CallConfig`` is built from the program's ``aicpu_thread_num``
        baseline, leaving the prepared shared config untouched. ``None`` also
        builds a fresh baseline snapshot so an in-flight dispatch never shares
        mutable configuration with its successor. Onboard L3 swimlane capture
        runs a dep-gen graph pass followed by a dep-gen-disabled timing pass on
        the same prepared Worker; mutable arguments are not restored between
        the two executions.
        """
        self._require_open("submit")
        state = self._states.get(compiled)
        if state is None:
            raise ValueError(
                "DistributedWorker.submit/run requires a DistributedCompiledProgram "
                "registered when this worker was constructed."
            )

        param_infos = state["param_infos"]
        n_params = len(param_infos)
        if len(args) != n_params:
            raise TypeError(
                f"DistributedWorker expects {n_params} arguments (in-place, one per parameter), "
                f"got {len(args)}. Parameters: {[p.name for p in param_infos]}"
            )

        frame, dispatch_id = self._acquire_dispatch_frame(len(state["base_tensor_frames"]))
        call_config, capture_directory, two_pass_swimlane = self._prepare_dispatch_config(
            compiled, config, dispatch_id
        )

        def submit_pass(
            pass_config: Any, postprocess: Callable[[], None] | None = None
        ) -> DistributedRunHandle:
            # submit() holds the admission lock across both diagnostic passes. Rebind the arguments
            # after the previous pass retires; an interrupted pass keeps this frame and its public handle.
            frame.in_use = True
            try:
                tensors = frame.tensors
                tensors.clear()
                tensors.update(state["base_tensor_frames"][frame.slot_id])
                frame.keepalive.extend((compiled, pass_config, config, *args))
                pass_state = state
                if state["window_requirements"]:
                    entry_args, domains = pack_window_args(
                        param_infos, args, self, state["window_requirements"]
                    )
                    frame.external_domains = domains
                    # Frame-local ordering buffers, distinct from the user-named tensors.
                    tensors[".domain_tokens"] = {domain.ref: domain._tokens for domain in domains}
                    pass_state = {**state, "entry_args": entry_args}
                for info, arg in zip(param_infos, args, strict=True):
                    if isinstance(arg, DomainTensor):
                        if not state["window_requirements"]:
                            raise TypeError(f"Parameter {info.name!r} does not accept a DomainTensor")
                        continue
                    if info.shape is None:
                        # Scalar parameter (e.g. seq_len): forwarded as-is to the entry.
                        tensors[info.name] = arg
                        continue
                    self._validate_prepared_dispatch_arg(info, arg)
                    tensors[info.name] = arg

                handle = DistributedRunHandle(
                    self, None, frame, dispatch_id, postprocess, capture_directory=capture_directory
                )
                try:
                    frame.handle = handle
                    with self._dispatch_cv:
                        self._active_dispatch_handles.add(handle)
                except BaseException:
                    self._discard_unsubmitted_dispatch_handle(handle, frame)
                    raise

                self._submit_native_dispatch(handle, frame, pass_state, tensors, pass_config)
                return handle
            except BaseException:
                if frame.handle is None and frame.in_use and not frame.abandoned:
                    self._release_unpublished_dispatch_frame(frame)
                raise

        if two_pass_swimlane:
            assert config is not None
            assert capture_directory is not None
            _run_l3_swimlane_two_pass(
                compiled._distributed_config,
                config,
                capture_directory,
                lambda pass_config: submit_pass(pass_config).result(),
            )
            _collect_program_swimlane(compiled, capture_directory)
            return DistributedRunHandle._completed(self, capture_directory=capture_directory)

        if capture_directory is None:
            return submit_pass(call_config)
        return submit_pass(call_config, lambda: _collect_program_swimlane(compiled, capture_directory))

    def _swimlane_capture_directory(self, dfx_base: Path, dispatch_id: int) -> Path:
        """Start a session per output root and allocate one prefix for both passes."""
        session_dir = dfx_base.resolve() / self._swimlane_session
        if session_dir not in self._swimlane_session_dirs:
            session_dir.mkdir(parents=True)
            self._swimlane_session_dirs.add(session_dir)
            # Other workers can profile into the same root. Only a worker that
            # finished closing has released its captures for cleanup.
            for marker in session_dir.parent.glob(f"session-*/{_CLOSED_SWIMLANE_SESSION}"):
                if marker.is_file():
                    shutil.rmtree(marker.parent, ignore_errors=True)
        return session_dir / f"run-{dispatch_id:06d}"

    def _close_swimlane_session(self) -> None:
        for session_dir in self._swimlane_session_dirs:
            try:
                (session_dir / _CLOSED_SWIMLANE_SESSION).touch()
            except OSError as exc:
                logger.warning("Could not mark swimlane session %s for cleanup: %s", session_dir, exc)

    def _prepare_dispatch_config(
        self,
        compiled: DistributedCompiledProgram,
        config: RunConfig | None,
        dispatch_id: int,
    ) -> tuple[Any, Path | None, bool]:
        """Snapshot one dispatch's runtime config after capacity admission."""
        if config is None:
            return _make_call_config(compiled._distributed_config), None, False

        dfx_base = _run_directory(compiled) / "dfx_outputs"
        capture_directory = None
        if config.enable_chip_swimlane > 0:
            capture_directory = self._swimlane_capture_directory(dfx_base, dispatch_id)
        two_pass_swimlane = capture_directory is not None and not compiled.platform.endswith("sim")
        call_config = None
        if not two_pass_swimlane:
            call_config = _make_call_config(
                compiled._distributed_config, config, dfx_base=capture_directory or dfx_base
            )

        if config.dfx_options().any():
            self._drain_dispatch_handles()
            if capture_directory is None:
                _clear_dfx_dispatch_dirs(dfx_base)
        return call_config, capture_directory, two_pass_swimlane

    def _run_compiled(
        self, compiled: DistributedCompiledProgram, *args: Any, config: RunConfig | None = None
    ) -> None:
        """Blocking compatibility wrapper around :meth:`_submit_compiled`."""
        self.submit(compiled, *args, config=config).result()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _require_open(self, op: str) -> None:
        if self._closed:
            raise RuntimeError(f"DistributedWorker.{op}() called after close()")

    def _drain_dispatch_handles(self) -> BaseException | None:
        """Finalize every published dispatch in FIFO order."""
        first_error: BaseException | None = None
        while True:
            with self._dispatch_cv:
                if not self._active_dispatch_handles:
                    return first_error
                handle = min(self._active_dispatch_handles, key=lambda item: item._dispatch_id)
            try:
                handle.result()
            except BaseException as exc:  # noqa: BLE001 - close continues bounded cleanup
                if first_error is None:
                    first_error = exc

    def _observe_retired_errors(self, first_error: BaseException | None) -> BaseException | None:
        with self._dispatch_cv:
            unobserved = next(iter(self._unobserved_dispatch_errors.values()), None)
            self._unobserved_dispatch_errors.clear()
        if unobserved is not None:
            return self._remember_close_error(first_error, unobserved)
        return first_error

    def close(self) -> None:
        """Release runtime resources, retrying incomplete Worker cleanup."""
        with self._dispatch_cv:
            if self._close_complete or self._closing:
                return
            was_accepting = self._accepting_dispatches
            self._closing = True
            self._accepting_dispatches = False
            self._dispatch_cv.notify_all()
        try:
            with self._domain_gate, self._dispatch_submit_mu:
                self._w.check_exports_retired()
                first_attempt = not self._closed
        except BaseException:
            with self._dispatch_cv:
                self._closing = False
                self._accepting_dispatches = was_accepting
                self._dispatch_cv.notify_all()
            raise

        try:
            self._stop_completion_reaper()
            first_error: BaseException | None = None
            if first_attempt:
                if self._persistent_error is not None and not self._persistent_error_reported:
                    first_error = self._remember_close_error(first_error, self._persistent_error)
                    self._persistent_error_reported = True

                drain_error = self._drain_dispatch_handles()
                if drain_error is not None:
                    first_error = self._remember_close_error(first_error, drain_error)

                first_error = self._observe_retired_errors(first_error)

                # A failed native run may have abandoned its per-run finalizer. In
                # that case keep retained domains globally reachable for the
                # underlying Worker's whole-tree cleanup.
                if self._persistent and self._persistent_error is None:
                    try:
                        self._release_persistent_domains(self._persistent_domains_by_program)
                    except BaseException as exc:  # noqa: BLE001 - preserve primary error and continue
                        first_error = self._remember_close_error(first_error, exc)

                # DeviceTensor frees use the still-live simpler control path.
                try:
                    if not any(frame.abandoned for frame in self._dispatch_frames):
                        self._close_owned_tensors()
                except BaseException as exc:  # noqa: BLE001 - underlying worker still must close
                    first_error = self._remember_close_error(first_error, exc)

                self._closed = True
                for handle in list(self._handles):
                    handle._mark_closed()
                self._handles.clear()
            with self._domain_gate:
                if not any(frame.abandoned for frame in self._dispatch_frames):
                    first_error = self._free_external_domains(first_error)
            first_error = self._close_native_worker(first_error)
            if first_error is not None:
                raise first_error
        finally:
            with self._dispatch_cv:
                self._closing = False
                self._dispatch_cv.notify_all()

    def _close_native_worker(self, first_error: BaseException | None) -> BaseException | None:
        """Confirm teardown before dropping resources of an unfenced run."""
        has_abandoned = any(frame.abandoned for frame in self._dispatch_frames)
        try:
            worker_type = cast("type[Any]", type(self._w))
            close_with_proof: Callable[[Any], BaseException | None] | None = getattr(
                worker_type, "_close_framework", None
            )
            if has_abandoned and callable(close_with_proof):
                close_error = close_with_proof(self._w)
                if close_error is not None:
                    first_error = self._remember_close_error(first_error, close_error)
            else:
                self._w.close()
        except BaseException as exc:  # noqa: BLE001 - keep the first dispatch or teardown error
            first_error = self._remember_close_error(first_error, exc)
            if has_abandoned:
                return first_error
        else:
            with self._domain_gate:
                # Native teardown reclaimed abandoned run buffers. Drop their Python references
                # without issuing per-run cleanup commands to a closed worker.
                for frame in self._dispatch_frames:
                    if frame.abandoned:
                        frame.clear()
                self._owned_tensors.clear()
                first_error = self._free_external_domains(first_error, worker_closed=True)
                self._close_complete = not (self._external_domains or self._external_cleanup)
            self._close_swimlane_session()
        self._inherited_host_tensors = ()
        self._inherited_host_spans = ()
        with self._named_host_buffer_mu:
            self._named_host_buffers.clear()
        self._persistent_domains_by_program.clear()
        if self._close_complete:
            self._device_buffers.clear()
        return first_error

    def __enter__(self) -> DistributedWorker:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Explicit dispatch — mirror ChipWorker's run / register surface so
    # library code can use one method name across L2 / L3.
    # ------------------------------------------------------------------

    def submit(
        self,
        compiled: DistributedCompiledProgram,
        *args: Any,
        config: RunConfig | None = None,
    ) -> DistributedRunHandle:
        """Submit *compiled* and return before device completion when supported.

        The returned handle owns a metadata frame and its arguments. With
        native completion events, capacity pressure waits for retirement of
        any completed frame. Diagnostic two-pass capture stays synchronous.

        Args:
            compiled: A program registered when this worker was constructed.
            *args: In-place program arguments. Mutable arguments must not be
                reused or modified until the returned handle completes.
            config: Optional per-dispatch runtime configuration.

        Returns:
            A handle that owns the dispatch lifetime and cached outcome.
        """
        with self._domain_gate:
            owners = {value._owner for value in args if isinstance(value, DomainTensor)}
            self._wait_domain_uses(owners)
            with self._dispatch_submit_mu:
                return self._submit_compiled(compiled, *args, config=config)

    def _wait_domain_uses(self, owners: set[CommDomain]) -> None:
        if not owners:
            return
        for handle in self._domain_handles(owners):
            handle.result()

    def _domain_handles(self, owners: set[CommDomain]) -> list[DistributedRunHandle]:
        with self._dispatch_cv:
            return [
                frame.handle
                for frame in self._dispatch_frames
                if frame.handle is not None and owners.intersection(frame.external_domains)
            ]

    def create_comm_domain(
        self,
        *,
        members: Sequence[int],
        buffers: Sequence[DomainBufferSpec],
        memory_source: str = "device",
        workspace_engines: Sequence[str] = (),
        window_sources: Mapping[str, Sequence[BinaryIO | torch.Tensor]] | None = None,
    ) -> CommDomain:
        """Create and synchronously initialize a retained, worker-owned communication domain."""
        with self._domain_gate:
            self._require_open("create_comm_domain")
            if self._closing:
                raise RuntimeError("cannot create a communication domain while worker is closing")
            error = self._drain_dispatch_handles()
            if error is not None:
                raise error
            return allocate_external_domain(
                self, members, buffers, memory_source, workspace_engines, window_sources
            )

    def _init_external_domains(self) -> None:
        # This gate serializes control operations and submission admission. Completion
        # callbacks use only _dispatch_cv and never need the control gate.
        self._domain_gate = threading.RLock()
        self._external_domains: dict[Any, CommDomain] = {}
        self._external_cleanup: set[CommDomain] = set()
        self._next_external_domain = 0

    def _free_external_domains(
        self, first_error: BaseException | None, *, worker_closed: bool = False
    ) -> BaseException | None:
        for domain in set(self._external_domains.values()) | self._external_cleanup:
            try:
                if worker_closed:
                    domain._after_worker_close()
                else:
                    domain._free()
            except BaseException as exc:
                first_error = self._remember_close_error(first_error, exc)
            else:
                if domain._ref is not None:
                    self._external_domains.pop(domain._ref, None)
                self._external_cleanup.discard(domain)
        return first_error

    def _release_external_domain(self, domain: CommDomain) -> None:
        with self._domain_gate:
            if domain._state is DomainState.RELEASED:
                return
            domain._state = DomainState.CLOSING
            try:
                self._wait_domain_uses({domain})
            except BaseException:
                if not self._domain_handles({domain}):
                    domain._free()
                    self._external_domains.pop(domain.ref, None)
                raise
            domain._free()
            self._external_domains.pop(domain.ref, None)

    def run(
        self,
        compiled: DistributedCompiledProgram,
        *args: Any,
        config: RunConfig | None = None,
    ) -> None:
        """Dispatch *compiled* on this DistributedWorker.

        Provided for symmetry with :meth:`ChipWorker.run`, so library code can
        write ``rt.run(compiled, *args)`` and accept either runtime kind. For a
        multi-program worker this selects which prepared program to dispatch.

        *compiled* must be one of the :class:`DistributedCompiledProgram` objects
        this worker was constructed from; passing an unregistered one raises
        ``ValueError``.

        ``config`` is an optional per-dispatch :class:`RunConfig`; its per-task
        ring sizing and runtime DFX fields apply without touching the prepared
        program's shared config. In a multi-program worker each program can
        therefore use its own ring sizes and diagnostics. On onboard L3,
        ``enable_chip_swimlane`` executes a dep-gen graph pass followed by a
        dep-gen-disabled timing pass; mutable arguments are not restored between
        them. ``None`` snapshots the program's baseline for this dispatch.
        """
        return self.submit(compiled, *args, config=config).result()

    def register(self, compiled: DistributedCompiledProgram) -> RegistrationHandle:
        """Pre-register *compiled* on this DistributedWorker.

        Returns a :class:`~pypto.runtime.RegistrationHandle` whose
        ``__call__`` delegates to :meth:`run`. The cid alias-safety rules
        described on :class:`RegistrationHandle` apply.

        Unlike L2, the underlying simpler registration already happened
        during :meth:`__init__` (it must, for COW propagation to forked
        chip children). This method just packages the existing setup as a
        callable handle, exposing ``cid=0`` as a placeholder.

        Raises:
            RuntimeError: This DistributedWorker has been closed.
            ValueError: *compiled* is not one of the programs this worker was
                constructed from.
        """
        self._require_open("register")
        if compiled not in self._states:
            raise ValueError(
                "DistributedWorker.register(compiled) requires a DistributedCompiledProgram "
                "registered when this worker was constructed."
            )
        # Avoid a hard cycle: distributed_runner imports from worker only
        # for RegistrationHandle; worker never imports from distributed_runner.
        from .worker import RegistrationHandle  # noqa: PLC0415

        # L3 doesn't have a per-callable cid; expose 0 as a placeholder.
        # __call__ delegates to self.run() which is the existing dispatch path.
        handle = RegistrationHandle(self, compiled, cid=0)
        self._handles.add(handle)
        return handle
