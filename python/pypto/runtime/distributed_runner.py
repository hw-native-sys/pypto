# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Execute L3 distributed programs via a Simpler L3 Worker."""

from __future__ import annotations

import ctypes
import importlib.util
import inspect
import json
import logging
import math
import shutil
import sys
import threading
import time
import types
import uuid
import warnings
import weakref
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, field
from functools import cached_property, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, NamedTuple, cast

import numpy as np
import torch

from pypto.ir.param_info import ParamInfo

from . import _ring_config, tensor_arg
from .comm_domain import (
    CommDomain,
    DomainBufferSpec,
    DomainState,
    DomainTensor,
    _cleanup_on_exit,
    allocate_external_domain,
)
from .device_tensor import DeviceTensor, StackedDeviceTensor
from .distributed_args import (
    TensorBinding,
    bind_tensor_array,
    entry_window_requirements,
    pack_window_args,
)
from .rdma_config import normalize_rdma_config
from .runner import (
    _CHIP_SWIMLANE_RECORDS_NAME,
    _apply_dispatch_overrides,
    _dfx_executions,
    _dfx_file,
    _warn_ignored_aicpu_thread_num,
)
from .runtime_base import (
    Worker,
    allocate_simpler_buffer,
    release_simpler_buffer,
    validate_disable_pgo,
)
from .window_sources import bind_window_initializers, normalize_window_sources

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from simpler.buffer_export import BufferExport
    from simpler.task_interface import TaskArgs, Tensor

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
    requests domains.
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


@dataclass(frozen=True, slots=True)
class _ValidatedShards:
    """Placement and non-owning descriptors for a validated stack. The dispatch retains the source."""

    param: ParamInfo
    source: weakref.ReferenceType[StackedDeviceTensor]
    allocation_keys: tuple[tuple[int, int], ...]
    bound: tuple[Any, ...]

    def owners_match(self, arg: StackedDeviceTensor, buffers: dict[tuple[int, int], Any]) -> bool:
        # A freed allocation can be replaced at the same address. Never compare
        # handles by value or use a previous lookup as proof of liveness.
        for key, shard in zip(self.allocation_keys, arg.shards, strict=True):
            if buffers.get(key) is not shard.buffer:
                return False
        return True


class _BoundHostView(NamedTuple):
    """Last HOST view for a parameter and slot. Only the dispatch frame retains the storage."""

    param: ParamInfo
    storage: weakref.ReferenceType[torch.UntypedStorage]
    view: tuple[int, int, int, torch.Size, tuple[int, ...], torch.dtype]
    bound: Tensor


@dataclass
class _DispatchFrame:
    """One of two reusable, pre-fork dispatch metadata frames."""

    slot_id: int
    external_domains: tuple[CommDomain, ...] = ()
    creating_domain_prefix: str = ""
    in_use: bool = False
    tensors: dict[str, Any] = field(default_factory=dict[str, Any])
    keepalive: list[Any] = field(default_factory=list[Any])
    handle: DistributedRunHandle | None = None
    abandoned: bool = False

    def clear(self) -> None:
        self.external_domains = ()
        self.creating_domain_prefix = ""
        self.tensors.clear()
        self.keepalive.clear()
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
        self._worker: DistributedWorker | None = worker
        self._native_handle = native_handle
        self._frame: _DispatchFrame | None = frame
        self._dispatch_id = dispatch_id
        self._postprocess = postprocess
        self._capture_directory = capture_directory
        self._cv = threading.Condition()
        self._wait_in_progress = False
        self._terminal = False
        self._error: BaseException | None = None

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
        handle._worker = worker
        handle._native_handle = None
        handle._frame = None
        handle._dispatch_id = 0
        handle._postprocess = None
        handle._capture_directory = capture_directory
        handle._cv = threading.Condition()
        handle._wait_in_progress = False
        handle._terminal = True
        handle._error = error
        return handle

    @property
    def capture_directory(self) -> Path | None:
        """Root of this submission's chip-swimlane capture, or None when disabled.

        Read the artifacts after ``result()``. They survive worker close until a
        new worker starts a profiling session in the same output root.
        """
        return self._capture_directory

    @property
    def done(self) -> bool:
        """Whether the dispatch and its result publication are terminal."""
        with self._cv:
            if self._terminal:
                return True
            if self._wait_in_progress:
                return False
        try:
            self.result(timeout=0.0)
        except TimeoutError:
            return False
        except BaseException:
            with self._cv:
                if self._terminal:
                    return True
            raise
        return True

    def result(self, timeout: float | None = None) -> None:
        """Wait for completion and raise the cached dispatch error, if any.

        Args:
            timeout: Maximum wait in seconds. ``None`` waits without a deadline.

        Raises:
            TimeoutError: The dispatch did not complete before ``timeout``.
            ValueError: ``timeout`` is negative or non-finite.
            BaseException: The cached native or result-publication failure.
        """
        deadline = self._deadline(timeout)
        with self._cv:
            while not self._terminal and self._wait_in_progress:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise TimeoutError("DistributedRunHandle.result() timed out")
                self._cv.wait(timeout=remaining)
            if self._terminal:
                if self._error is not None:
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
        except BaseException as exc:
            # Simpler.done can report device completion before native finalization. An
            # interrupted waiter may still owe finalization even when that flag is true.
            native_terminal = getattr(native_handle, "_terminal", None)
            if (
                isinstance(exc, TimeoutError)
                or native_terminal is False
                or (
                    isinstance(exc, (KeyboardInterrupt, SystemExit))
                    and native_handle is not None
                    and (
                        getattr(native_handle, "_error", exc) is not exc
                        or (native_terminal is not True and not native_handle.done)
                    )
                )
            ):
                # Waiting can be interrupted before the native fence. Retain the frame
                # and its resources for the next waiter, including release or close.
                with self._cv:
                    self._wait_in_progress = False
                    self._cv.notify_all()
                raise
            error = exc

        worker = self._worker
        frame = self._frame
        # Simpler can publish a terminal error without confirming cancellation.
        # Whole-worker close owns physical reclamation in that case.
        abandoned = getattr(native_handle, "_finalization_abandoned", False) is True
        if error is None and self._postprocess is not None:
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
            raise error

    def _drain_result(self, *, unwinding: bool) -> BaseException | None:
        """Collect terminal outcomes only. A fresh interruption must leave the frame live."""
        try:
            self.result()
        except BaseException as exc:
            if not self._terminal or self._error is not exc:
                raise
            if not unwinding:
                return exc
            logger.exception("Secondary dispatch failure while unwinding L3 resources")
        return None

    def wait(self, timeout: float | None = None) -> None:
        """Wait for completion as an alias for :meth:`result`.

        Args:
            timeout: Maximum wait in seconds. ``None`` waits without a deadline.
        """
        self.result(timeout)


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


def _bind_host_tensor(worker: Any, tensor: torch.Tensor) -> Any:
    """Bind the complete CPU view, including padding between dense rows."""
    # The descriptor carries strides and an offset, but no lazy sign bit.
    if tensor.is_neg():
        raise ValueError(
            "HOST binding cannot represent a lazy negative view. Call resolve_neg() before sharing."
        )
    if tensor.is_contiguous():
        return tensor_arg.make_tensor_arg(worker, tensor)

    from simpler_setup.torch_interop import torch_dtype_to_datatype  # noqa: PLC0415

    if tensor.device.type != "cpu" or tensor.layout != torch.strided:
        raise ValueError("HOST binding requires strided CPU storage")
    return worker.make_tensor_arg(
        tensor,
        shapes=tuple(tensor.shape),
        strides=tensor.stride(),
        dtype=torch_dtype_to_datatype(tensor.dtype).value,
    )


def bind_host_tensors(worker: Any, allocations: Mapping[str, Any]) -> dict[str, Any]:
    """Bind pre-fork inputs and scratch for a generated HOST entry.

    Call after initializing the owning Simpler Worker. Scalars and pre-bound
    descriptors pass through.
    """
    # A descriptor does not own its pre-fork storage. Retain the original
    # allocations even when the caller passes a temporary mapping.
    bound: dict[str, Any] = {".keepalive": tuple(allocations.values())} if allocations else {}
    for name, value in allocations.items():
        if isinstance(value, torch.Tensor):
            bound[name] = _bind_host_tensor(worker, value)
        elif isinstance(value, list):
            views = cast(list[torch.Tensor], value)
            bound[name] = tuple(_bind_host_tensor(worker, view) for view in views)
        else:
            bound[name] = value
    return bound


def _assemble_chip_callables(
    compiled: DistributedCompiledProgram,
    *,
    prefer_prebuilt: bool = False,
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

    ready_entry = (compiled.output_dir / BINARY_MANIFEST).is_file() and (
        prefer_prebuilt
        or any(
            p.is_distributed or p.array_extent is not None for p in (vars(compiled).get("_param_infos") or ())
        )
    )
    if artifact_runtime is not None or ready_entry:
        chips = (
            artifact_runtime.load()
            if artifact_runtime is not None
            else load_prebuilt(compiled.output_dir, compiled.platform, BuildKind.DISTRIBUTED)
        )
        runtime_name = next(iter(chips.values()))[1]
        return (
            {name: chip for name, (chip, _, _) in chips.items()},
            runtime_name,
            any(bool(value[2].get("enable_sdma", False)) for value in chips.values()),
        )
    chip_callables: dict[str, Any] = {}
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
                chip_dir, compiled.platform, spmd_variants=chip_callables
            )
            chip_callables[chip_dir.name] = chip_callable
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

    The optional allocator materializes the entry's scratch specifications
    before Worker initialization.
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
    if getattr(entry_fn, "_requires_group_task_args", False) is True:
        from simpler import task_interface  # noqa: PLC0415

        if not hasattr(task_interface, "GroupTaskArgs"):
            raise RuntimeError(
                "This HOST entry requires Simpler GroupTaskArgs support. "
                "Install the matching Simpler runtime before preparing the Worker."
            )
    if getattr(entry_fn, "_requires_host_domain", False):
        from simpler.orchestrator import Orchestrator  # noqa: PLC0415

        validate_host_domain_runtime(
            Orchestrator, initialized=bool(getattr(entry_fn, "_window_source_keys", ()))
        )

    specs = getattr(orch_module, "_intermediate_specs", None)
    return entry_fn, partial(_allocate_host_scratch, specs) if specs else None


def _requires_sdma(entry_fn: Any, chip_sdma: bool) -> bool:
    """Combine L2 prefetch and L3 domain requirements before worker startup."""
    # External windows are bound later and may need an explicit request from the caller.
    return chip_sdma or getattr(entry_fn, "_requires_sdma", False) is True


def _allocate_host_scratch(specs: Any, tensors: dict[str, Any]) -> None:
    """Materialize generated scratch specs before the Worker starts its children."""

    for name, shape, dtype_name in specs():
        dtype = getattr(torch, dtype_name)
        if dtype_name == "float4_e2m1fn_x2":
            tensors[name] = torch.zeros(shape, dtype=torch.uint8).view(dtype).share_memory_()
        else:
            tensors[name] = torch.zeros(shape, dtype=dtype).share_memory_()


_ForkShmSignature = tuple[tuple[str, tuple[int, ...], torch.dtype], ...]


def _fork_shm_signature(tensors: Mapping[str, Any]) -> _ForkShmSignature:
    """Return the canonical sorted ``(name, shape, dtype)`` signature of a FORK_SHM layout."""
    entries: list[tuple[str, tuple[int, ...], torch.dtype]] = []
    for name, value in tensors.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(
                f"FORK_SHM layout entry {name!r} must be a torch.Tensor, got {type(value).__name__}"
            )
        entries.append((name, tuple(int(d) for d in value.shape), value.dtype))
    entries.sort(key=lambda entry: entry[0])
    return tuple(entries)


def _diff_fork_shm_signatures(expected: _ForkShmSignature, actual: _ForkShmSignature) -> list[str]:
    """Return human-readable per-key diffs between *expected* and *actual* FORK_SHM signatures."""
    expected_map = {name: (shape, dtype) for name, shape, dtype in expected}
    actual_map = {name: (shape, dtype) for name, shape, dtype in actual}
    diffs: list[str] = []
    for name in sorted(expected_map.keys() | actual_map.keys()):
        if name not in actual_map:
            exp_shape, exp_dtype = expected_map[name]
            diffs.append(f"removed {name!r}: expected ({exp_shape}, {exp_dtype})")
        elif name not in expected_map:
            act_shape, act_dtype = actual_map[name]
            diffs.append(f"added {name!r}: got ({act_shape}, {act_dtype})")
        elif expected_map[name] != actual_map[name]:
            exp_shape, exp_dtype = expected_map[name]
            act_shape, act_dtype = actual_map[name]
            diffs.append(f"{name!r}: expected ({exp_shape}, {exp_dtype}), got ({act_shape}, {act_dtype})")
    return diffs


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


def _uses_internal_domains(entry_fn: Any) -> bool:
    return getattr(entry_fn, "_has_internal_domains", False) is True


def local_l2_transport() -> str | None:
    """Use Simpler's local default when MPI is installed, otherwise select mailbox."""
    if (
        sys.platform == "linux"
        and importlib.util.find_spec("mpi4py") is not None
        and hasattr(importlib.import_module("_task_interface"), "_MpiDirectProgress")
    ):
        return None
    return "mailbox"


def _construct_worker(
    dc: DistributedConfig,
    platform: str,
    runtime_name: str,
    num_sub: int,
    startup_timeout_s: float | None = None,
    *,
    disable_pgo: bool = False,
    l2_transport: str | None = None,
) -> Any:
    """Construct a Simpler L3 Worker from the distributed config."""
    if startup_timeout_s is not None and (not math.isfinite(startup_timeout_s) or startup_timeout_s <= 0):
        raise ValueError(
            "DistributedWorker startup_timeout_s must be a positive finite number of seconds, "
            f"got {startup_timeout_s!r}"
        )

    from simpler.worker import Worker, WorkerSpec  # noqa: PLC0415

    # Simpler assigns logical ranks in declaration order, independently for
    # chip and subworker children. Keep the configured device order intact.
    children = [WorkerSpec(2, device_id=device) for device in dc.device_ids]
    children.extend(WorkerSpec(kind="sub") for _ in range(num_sub))
    use_direct_mpi = (
        l2_transport != "mailbox"
        and platform in ("a2a3", "a2a3sim")
        and runtime_name in ("tensormap_and_ringbuffer", "host_build_graph")
        and local_l2_transport() is None
    )
    if l2_transport == "mpi" and not use_direct_mpi:
        raise ValueError("l2_transport='mpi' requires Linux A2/A3, MPI-enabled Simpler and mpi4py")
    options = {} if startup_timeout_s is None else {"startup_timeout_s": startup_timeout_s}
    worker = Worker(
        WorkerSpec(3, children=children),
        platform=platform,
        runtime=runtime_name,
        transport="mpi" if use_direct_mpi else "mailbox",
        disable_pgo=disable_pgo,
        **options,
    )
    if use_direct_mpi:
        setattr(worker, "_pypto_uses_direct_mpi", True)
    return worker


def _init_local_worker(worker: Any, runtime_env: Any) -> None:
    """Start the worker and surface an explicit local alternative for MPI failures."""
    try:
        worker.init(runtime_env=runtime_env)
    except Exception as exc:
        if getattr(worker, "_pypto_uses_direct_mpi", False) is not True:
            raise
        raise RuntimeError(
            f"Could not start L3 Direct MPI: {exc}. "
            'For local execution, use compiled.prepare(l2_transport="mailbox").'
        ) from exc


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


def _pgo_chip_names(names: object) -> frozenset[str]:
    if isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
        raise TypeError("disable_pgo_for must be a sequence of chip function names")
    result: set[str] = set()
    for name in cast(Sequence[object], names):
        if not isinstance(name, str):
            raise TypeError("disable_pgo_for entries must be strings")
        result.add(name)
    return frozenset(result)


def _chip_program_name(name: str) -> str:
    """Signature variants reuse the canonical CHIP program and its profiling policy."""
    return name.partition("$inout$")[0]


def _disable_chip_pgo(name: str, disabled: frozenset[str]) -> bool:
    return name in disabled or _chip_program_name(name) in disabled


def _register_callables(
    w: Any,
    sub_worker_fns: dict[str, Any],
    chip_callables: dict[str, Any],
    *,
    disable_pgo_for: frozenset[str] = frozenset(),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Register SubWorker + Chip callables before ``w.init()``.

    Simpler publishes the registered callables to the matching children
    during startup. The generated host orchestration submits their handles via
    ``orch.submit_sub(sub_ids[name], …)`` / ``orch.submit_next_level(callables[name], …)``.
    """
    # ``w.register`` returns an opaque ``CallableHandle`` (runtime #891); typed
    # ``Any`` here and threaded straight back into ``submit_sub`` /
    # ``submit_next_level``, which accept the handle.
    sub_ids: dict[str, Any] = {name: w.register(fn, kind="sub") for name, fn in sub_worker_fns.items()}
    chip_cids = {
        name: w.register(cc, disable_pgo=True) if _disable_chip_pgo(name, disable_pgo_for) else w.register(cc)
        for name, cc in chip_callables.items()
    }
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

    Each callback implements an abstract SubWorker or overrides a concrete one.

    - Unknown names are rejected: binding a name the program does not declare
      would register an unused callable while the orchestrator kept calling the
      generated module (a silent no-op, usually a typo).
    - Abstract SubWorkers (``...`` body, listed in *required*) MUST be bound —
      their generated module only raises. A missing binding is reported here, at
      prepare time, rather than at dispatch.
    """
    callbacks = callbacks or {}
    declared = loaded.keys() | required
    unknown = sorted(callbacks.keys() - declared)
    if unknown:
        raise ValueError(
            f"callbacks names {unknown} are not sub-workers of this program. "
            f"Available sub-workers: {sorted(declared)}."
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

    Simpler chooses the AICPU thread count. The worker receives ring
    capacities separately at initialization.

    DFX diagnostics (``enable_dump_args`` / ``enable_pmu`` / ``enable_dep_gen``
    / ``enable_scope_stats`` / ``enable_chip_swimlane``) are read from
    *run_config* and written to the shared ``config`` the host_orch chip dispatch
    forwards to every ``orch.submit_next_level``; their artifacts land under
    *dfx_base* (``<output_dir>/dfx_outputs``). By default,
    ``enable_chip_swimlane`` co-enables dep_gen so a single dispatch still has the
    task graph needed by the converter. Onboard L3 callers use a two-pass
    graph/timing protocol and set *co_enable_swimlane_dep_gen* false while
    building the clean timing pass.

    Args:
        dc: The program's distributed configuration (baseline).
        run_config: Optional per-dispatch :class:`RunConfig` with Calendar PGO mode and DFX overrides.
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
    _apply_dispatch_overrides(call_config, run_config)
    _warn_ignored_aicpu_thread_num(
        dc.aicpu_thread_num or (run_config.aicpu_thread_num if run_config is not None else None)
    )
    if run_config is not None:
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
    pass's records land in *different* ``rank{r}/d{k}`` directories. The capture post-pass
    matches each program by the callable digest in its identity sidecar.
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
# than raising. Both consumers use the same globs.
_RANK_DIR_GLOB = "rank*"
_DISPATCH_DIR_GLOB = "d[0-9]*"

# Written by the capture post-pass and read back by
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


def _label_dispatches(base: Path, chip_cids: Mapping[str, Any]) -> None:
    """Match Simpler's completed captures to L2 programs without intercepting submissions."""
    programs: dict[str, str | None] = {}
    for name, handle in chip_cids.items():
        hashid = getattr(handle, "hashid", None)
        if isinstance(hashid, str):
            digest = hashid.removeprefix("sha256:")
            # Two aliases for the same executable cannot be distinguished by digest.
            programs[digest] = _chip_program_name(name) if digest not in programs else None
    if not programs:
        return
    for directory in base.glob(f"{_RANK_DIR_GLOB}/{_DISPATCH_DIR_GLOB}"):
        identity = _read_dispatch_identity(directory)
        if identity is None:
            continue
        name = programs.get(str(identity.get("callable_digest", "")))
        if name is not None:
            _write_dispatch_program(directory, name)


def _write_dispatch_program(disp_dir: Path, name: str) -> None:
    try:
        disp_dir.mkdir(parents=True, exist_ok=True)
        (disp_dir / _DISPATCH_PROGRAM_FILE).write_text(json.dumps({"program": name}), encoding="utf-8")
    except OSError as e:
        print(
            f"Could not record the dispatch program for {disp_dir} ({type(e).__name__}: {e}); "
            "its swimlane falls back to anonymous task labels unless the build has a single "
            "L2 program"
        )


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

    Reads back the marker :func:`_label_dispatches` wrote. A missing or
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
    captures = {
        d: _read_dispatch_identity(d) for d in sorted(rank_dir.glob(_DISPATCH_DIR_GLOB)) if d.is_dir()
    }
    graph_dirs = [d for d in captures if _dfx_file(d, _DEPS_JSON_FILE) is not None]
    timing_dirs = [
        d for d in captures if d not in graph_dirs and _dfx_file(d, _CHIP_SWIMLANE_RECORDS_NAME) is not None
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
        # Moving a recording would detach it from its dispatch identity and
        # could collide with the graph's own recording_0. Only fold flat files.
        if _dfx_executions(timing_dir) or _dfx_executions(graph_dir):
            continue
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
    rank_dir: Path, disp_dir: Path, pairs: dict[Path, Path], records: Path
) -> tuple[Path | None, Path | None]:
    """The ``deps.json`` to convert *disp_dir* with, and the capture it came from.

    Returns ``(None, None)`` when the task graph already sits beside the records —
    the converter's own default, and what :func:`_consolidate_two_pass_captures`
    normally arranges — and when no capture could be paired, which is reported
    here because the resulting swimlane silently loses every dependency edge.
    The graph capture is returned alongside the path: it also carries the
    dispatch's program marker (see :func:`_label_dispatches`).
    """
    local = _dfx_file(disp_dir, _DEPS_JSON_FILE)
    if local is not None:
        # HBG keeps the Host graph at the dispatch root even for nested records.
        return (local if local.parent != records.parent else None), None
    graph_dir = pairs.get(disp_dir)
    if graph_dir is None:
        print(
            f"No task graph paired with {rank_dir.name}/{disp_dir.name}; its swimlane renders task "
            "timings without dependency edges (the dep_gen pass writes "
            f"{_DEPS_JSON_FILE} into its own capture directory)."
        )
        return None, None
    return _dfx_file(graph_dir, _DEPS_JSON_FILE), graph_dir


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

    The runtime writes a graph and clean timing records under ``rank{r}/d{k}``.
    Device files are scoped to a recording and execution within that prefix. The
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
    the ``next_levels/<program>`` that :func:`_label_dispatches` stamped on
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

    from .runner import _generate_swimlane  # noqa: PLC0415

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
            records = _dfx_file(disp_dir, _CHIP_SWIMLANE_RECORDS_NAME)
            if records is None:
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
                deps_json, graph_dir = _resolve_capture_graph(rank_dir, disp_dir, pairs, records)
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

    Reuse the lazy module cache to avoid an import per prebound argument.
    Return ``False`` when the optional runtime is unavailable.
    """
    try:
        task_interface, _, _ = tensor_arg._modules()
    except ImportError:
        return False
    return isinstance(arg, task_interface.Tensor)


def _make_dispatch_orchestration(  # noqa: PLR0913 - shared HOST binding and execution options
    entry_fn: Any,
    tensors: dict[str, Any],
    chip_cids: dict[str, Any],
    sub_ids: dict[str, Any],
    call_config: Any,
    device_nums: int,
    keepalive: list[Any],
    *,
    persistent: bool = False,
    domain_prefix: str = "",
    window_sources: Mapping[str, Sequence[BinaryIO | torch.Tensor]] | None = None,
    rdma_config: Any = None,
) -> Callable[[Any, Any, Any], None]:
    """Build one orchestration closure over a handle-owned metadata frame."""
    # ``world_size`` is the only worker-level scalar the entry needs; codegen
    # binds ``pld.system.world_size()`` to this kwarg uniformly across comm
    # and comm-less paths.

    domain_args: dict[str, Any] = {}
    if _uses_internal_domains(entry_fn):
        domain_args.update(persistent=persistent, domain_prefix=domain_prefix)
        if rdma_config is not None:
            domain_args["_rdma_config"] = rdma_config
    elif domain_prefix:
        raise ValueError("domain_prefix requires a HOST entry with internal domains")

    initializers = bind_window_initializers(entry_fn, window_sources)

    def orch_fn(orch: Any, args: Any, cfg: Any) -> None:
        entry_fn(
            orch,
            args,
            cfg if call_config is None else call_config,
            tensors=tensors,
            callables=chip_cids,
            sub_ids=sub_ids,
            _keep=keepalive,
            world_size=device_nums,
            **domain_args,
            **({"_window_sources": initializers} if initializers else {}),
        )

    return orch_fn


class _RootOrchestration:
    """Reuse one local Simpler registration for the lifetime of an L3 worker.

    Simpler builds each DAG synchronously in submit(). Prepared workers serialize
    that part with _dispatch_submit_mu, including external domain creation. Only
    the frame's buffers and the registered entry must outlive graph construction.
    """

    def __init__(self, worker: Any) -> None:
        self._worker = worker
        self._callback: Callable[..., None] | None = None

    @cached_property
    def _handle(self) -> Any:
        # Worker.close() retires this entry after all accepted runs have settled.
        return self._worker.register(self._invoke, kind="orch")

    def _invoke(self, orch: Any, args: Any, config: Any) -> None:
        assert self._callback is not None
        self._callback(orch, args, config)

    def submit(self, callback: Callable[..., None], args: TaskArgs | None = None) -> Any:
        self._callback = callback
        try:
            if args is None:
                return self._worker.submit(self._handle)
            return self._worker.submit(self._handle, args)
        finally:
            # Do not retain a completed or rejected dispatch's tensors on the worker.
            self._callback = None


def _submit_dispatch(  # noqa: PLR0913 - shared by prepared and one-shot callers
    root: _RootOrchestration,
    entry_fn: Any,
    tensors: dict[str, Any],
    chip_cids: dict[str, Any],
    sub_ids: dict[str, Any],
    call_config: Any,
    device_nums: int,
    keepalive: list[Any],
    *,
    entry_args: TaskArgs | None = None,
    persistent: bool = False,
    domain_prefix: str = "",
    window_sources: Mapping[str, Sequence[BinaryIO | torch.Tensor]] | None = None,
    rdma_config: Any = None,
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
        persistent=persistent,
        domain_prefix=domain_prefix,
        window_sources=window_sources,
        rdma_config=rdma_config,
    )
    return root.submit(orch_fn, entry_args)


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
        _RootOrchestration(w),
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
    """Execute a distributed compiled program once via a Simpler L3 Worker.

    One-shot path: runs the full setup, dispatches once, then tears the Worker
    down. Scalar parameters are read from zero-dimensional CPU tensors. Tensor
    parameters are shared before the fork. Device-resident arguments require a
    retained owner ``Buffer`` from this exact runtime Worker, which a one-shot
    call cannot expose. Use
    :meth:`DistributedCompiledProgram.prepare` → :class:`DistributedWorker`.

    Args:
        compiled: The DistributedCompiledProgram instance.
        coerced_args: Coerced host ``torch.Tensor`` arguments. A
            :class:`~pypto.runtime.DeviceTensor` or
            :class:`~pypto.runtime.StackedDeviceTensor` is rejected on this
            one-shot path.
        config: Optional :class:`RunConfig`. Its ring capacities
            (``ring_task_window``, ``ring_heap``, ``ring_dep_pool``) apply at
            initialization of each one-shot worker. Its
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

    runtime_env = _ring_config.build_runtime_env(config)
    dc = compiled._distributed_config
    output_dir = compiled.output_dir

    chip_callables, runtime_name, _ = _assemble_chip_callables(compiled)
    entry_fn, alloc_fn = _load_orch_entry(output_dir)

    # The one-shot API uses torch.Tensor for both kinds of arguments. Unbox
    # scalar slots before prebinding turns tensors into Simpler descriptors.
    param_infos, _, _ = compiled._get_metadata()
    tensors: dict[str, Any] = {}
    for info, arg in zip(param_infos, host_args, strict=True):
        if info.shape is None:
            if arg.device.type != "cpu" or arg.ndim != 0:
                raise ValueError(
                    f"Parameter {info.name!r} expects a zero-dimensional CPU tensor, "
                    f"got shape {tuple(arg.shape)} on {arg.device}"
                )
            tensors[info.name] = arg.item()
            continue
        if not arg.is_shared():
            arg.share_memory_()
        tensors[info.name] = arg

    # Pre-fork: allocate HOST-level intermediate tensors so the POSIX
    # shared-memory mappings exist before w.init() forks child processes.
    if alloc_fn is not None:
        alloc_fn(tensors)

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
                l2_transport=None,
            )
            sub_ids, chip_cids = _register_callables(w, sub_worker_fns, chip_callables)
            _init_local_worker(w, runtime_env)
            # Each pass owns a different Worker and therefore different Buffer identities.
            bound = bind_host_tensors(w, tensors)
            _dispatch(w, entry_fn, bound, chip_cids, sub_ids, call_config, len(dc.device_ids))
            if swimlane:
                _label_dispatches(dfx_base, chip_cids)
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
            ``__call__``. Ring capacities apply when each worker starts. DFX flags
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

    Holds an initialized Simpler L3 Worker plus all setup artifacts
    (chip callables, host_orch entry, sub-worker fns, comm bootstrap) so the
    expensive setup — ``_compile_and_assemble``, generated-module loading, Worker
    construction + registration + ``init()`` — happens exactly once.

    The optional ``config`` fixes ring capacities at worker initialization
    for all programs. Omit ring settings on later dispatches to inherit them.
    Changing capacities requires preparing a new worker.

    Mirrors the L2 ``with ChipWorker(...)`` reuse block: it exposes device-memory
    helpers (:meth:`malloc`, :meth:`copy_to`, :meth:`copy_from`, :meth:`free`,
    :meth:`alloc_tensor`) so callers can build worker-resident
    :class:`~pypto.runtime.DeviceTensor` buffers that survive across dispatches,
    then call ``rt(*device_args)`` or ``rt.run(compiled, *device_args)``
    repeatedly.

    Per-call IO buffers (inputs **and** outputs) are shared-memory host
    ``torch.Tensor`` objects allocated **before** :meth:`prepare` and reused in
    place across dispatches. Read outputs from the tensor after completion
    without an explicit ``copy_from``. Explicit :meth:`alloc_tensor` /
    :meth:`alloc_stacked_tensor` uploads and copy-backs stage through
    runtime-owned POSIX-shm Buffers, so their CPU-contiguous host endpoints may
    be ordinary tensors created after ``prepare``.

    ``window_sources`` maps compiled Host-window ``init`` keys to open binary
    files or contiguous CPU tensors in domain rank order. Sources are copied only
    when creating a domain. With ``persistent=True``, both Host and Device windows
    retain their contents across dispatches. The program manages signal reuse.
    The caller owns the files and must keep them open until initialization completes.

    Simpler initializes the device SDMA workspace on owned program workers.
    For external A2/A3 Host domains that need peer access, set
    ``workspace_engines=("sdma",)`` when creating the domain. Set ``enable_sdma=True``
    to allow dynamic registration of programs requiring SDMA. This does not
    select a transport.

    On A5 ``host_build_graph`` (including simulation), ``disable_pgo=True``
    disables Calendar caching and training across the worker. Use ``disable_pgo_for``
    to select chip functions by name across all prepared programs.

    Linux A2/A3 workers use Direct MPI by default for TMR and HBG when both
    mpi4py and MPI-enabled Simpler are installed. Pass ``l2_transport="mpi"``
    to require it, or ``l2_transport="mailbox"`` for local device pointers.
    Inherited host mappings require mailbox and reject an explicit MPI request.

    ``inherited_host_tensors`` keeps a host range alive for the worker's
    lifetime *and* is a caller guarantee about it: listing a tensor asserts that
    its backing is visible across processes — a ``MAP_SHARED`` mapping, whether
    torch's own shared memory or an external file mapping — and that the mapping
    stays valid for as long as the worker lives. Listed ranges are then named in
    place instead of staged, which is what removes the per-copy ``memmove``.
    Passing a ``MAP_PRIVATE`` backing is **unsupported**: copy-on-write leaves the
    child reading its pre-fork snapshot, so uploads may carry stale or incorrect
    data. PyPTO warns once at prepare time if ``torch.is_shared()`` returns
    ``False``, which can happen even for external ``MAP_SHARED`` mappings.
    A ``True`` result alone cannot guarantee cross-process visibility.
    Listing a tensor does not make it a valid direct dispatch argument.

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
    Simpler serializes callbacks on both transports. Return mutable results
    via explicit OUT or INOUT task arguments or reopen shared storage in the
    child. Captured tensors are copied even after ``share_memory_()``.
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

    def __init__(  # noqa: PLR0913 - callbacks and its alias represent one option
        self,
        compiled: DistributedCompiledProgram | Sequence[DistributedCompiledProgram],
        config: RunConfig | None = None,
        *,
        persistent: bool = False,
        window_sources: Mapping[str, Sequence[BinaryIO | torch.Tensor]] | None = None,
        enable_sdma: bool = False,
        disable_pgo: bool = False,
        disable_pgo_for: Sequence[str] = (),
        callbacks: dict[str, Callable[..., Any]] | None = None,
        sub_worker_overrides: dict[str, Callable[..., Any]] | None = None,
        inherited_host_tensors: Sequence[torch.Tensor | ReadOnlyHostTensor] | None = None,
        startup_timeout_s: float | None = None,
        rdma_config: Any = None,
        l2_transport: str | None = None,
    ) -> None:
        super().__init__()  # initialize Worker ABC state (_owned_tensors)
        self._init_runtime_state(persistent=persistent)
        callbacks = _coalesce_callbacks(callbacks, sub_worker_overrides)
        disabled_names = _pgo_chip_names(disable_pgo_for)
        self._disable_pgo_for = disabled_names
        self._rdma_config = normalize_rdma_config(rdma_config)
        window_sources = normalize_window_sources(window_sources)
        inherited, self._inherited_host_spans = self._resolve_inherited_host_tensors(inherited_host_tensors)
        self._inherited_host_tensors = inherited
        if l2_transport not in (None, "mailbox", "mpi"):
            raise ValueError(f"l2_transport must be None, 'mailbox' or 'mpi', got {l2_transport!r}")
        if inherited and l2_transport == "mpi":
            raise ValueError("l2_transport='mpi' cannot use inherited_host_tensors")
        # is_shared() alone cannot prove cross-process visibility. A false
        # result can also describe an external MAP_SHARED mapping.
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

        programs = list(compiled) if isinstance(compiled, Sequence) else [compiled]
        if not programs:
            raise ValueError("DistributedWorker requires at least one compiled program")

        primary = programs[0]
        self.dc = primary._distributed_config
        self._world_size = len(self.dc.device_ids)
        self._rank_to_worker = tuple(range(self._world_size))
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
                chip_callables, prog_runtime, chip_sdma = _assemble_chip_callables(prog)
                runtime_name = self._unify_runtime(runtime_name, prog_runtime)
                entry_fn, alloc_fn = _load_orch_entry(prog.output_dir)
                enable_sdma = enable_sdma or _requires_sdma(entry_fn, chip_sdma)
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
                        alloc_fn(base_tensors)
                    base_tensor_frames.append(base_tensors)
                infos = prog._get_metadata()[0]
                self._states[prog] = {
                    "window_requirements": entry_window_requirements(entry_fn, infos),
                    "entry_fn": entry_fn,
                    "window_sources": {key: window_sources[key] for key in source_keys},
                    "base_tensor_frames": tuple(base_tensor_frames),
                    "param_infos": tuple(infos),
                    "device_nums": len(prog._distributed_config.device_ids),
                    "domain_prefix": f"p{program_index}:" if _uses_internal_domains(entry_fn) else "",
                }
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
            validate_disable_pgo(disable_pgo, primary.platform, runtime_name, disable_pgo_for=disabled_names)
            if disabled_names:
                unknown = disabled_names.difference(*(chips for _, chips, _ in loaded))
                if unknown:
                    raise ValueError(f"disable_pgo_for contains unknown chip functions: {sorted(unknown)}")

            self._runtime_name = runtime_name
            self._num_sub = num_sub
            self._enable_sdma = enable_sdma
            self._next_persistent_index = len(programs)
            self._w = _construct_worker(
                self.dc,
                primary.platform,
                runtime_name,
                num_sub,
                disable_pgo=disable_pgo,
                startup_timeout_s=startup_timeout_s,
                l2_transport="mailbox" if inherited else l2_transport,
            )
            self._uses_direct_mpi = getattr(self._w, "_pypto_uses_direct_mpi", False) is True
            self._register_and_start_worker(loaded, config, disabled_names)
            self._root = _RootOrchestration(self._w)

            self._bind_intermediates()

            # ``Worker.init()`` eagerly starts the chip/sub-worker hierarchy, so
            # the device-memory API is ready before the first dispatch without a
            # separate call into Simpler's private startup implementation.
        except BaseException:  # noqa: BLE001 - partially built Workers still require cleanup
            if self._w is not None:
                _close_local_worker_after_error(self._w, "DistributedWorker construction")
            raise

        self._closed = False
        self._close_complete = False
        self._accepting_dispatches = True
        # Live RegistrationHandles so close() can mark them closed. WeakSet
        # so handles that drop out of scope first don't pin DistributedWorker.
        self._handles: weakref.WeakSet[Any] = weakref.WeakSet()

    def _init_runtime_state(self, *, persistent: bool) -> None:
        """Initialize worker-lifetime buffer, DFX, domain, and dispatch bookkeeping."""
        # Simpler owns allocations as Buffer objects. PyPTO continues exposing
        # raw pointers from its public memory API and resolves them through this
        # table at every control-plane operation. The retained handle is also
        # attached to DeviceTensor for address-free wire TaskArgs.
        self._device_buffers: dict[tuple[int, int], Any] = {}
        self._mpi_tensor_owner = object()
        self._mpi_tensor_cv = threading.Condition()
        self._mpi_tensors: dict[int, DeviceTensor] = {}
        self._mpi_initializing: set[int] = set()
        self._mpi_exporting = 0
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
        # Dispatch IDs restart on a new worker, even if it shares an output directory.
        self._swimlane_session = f"session-{uuid.uuid4().hex}"
        self._swimlane_session_dirs: set[Path] = set()
        self._persistent_error: BaseException | None = None
        self._ready_domain_prefixes: set[str] = set()
        self._init_external_domains()
        self._dispatch_cv = threading.Condition()
        self._dispatch_frames = [_DispatchFrame(slot_id) for slot_id in range(2)]
        self._active_dispatch_handles: set[DistributedRunHandle] = set()
        self._next_dispatch_id = 1
        self._accepting_dispatches = False
        self._closing = False

    def _register_and_start_worker(
        self,
        loaded: Sequence[tuple[DistributedCompiledProgram, dict[str, Any], dict[str, Any]]],
        config: RunConfig | None,
        disable_pgo_for: frozenset[str],
    ) -> None:
        """Publish all callables before the shared worker starts its children."""
        from ._execution_mode import claim_program_mode  # noqa: PLC0415
        from .tensor_arg import bind_tensor_arg_owner  # noqa: PLC0415

        bind_tensor_arg_owner(self._w, self)
        for prog, chip_callables, sub_worker_fns in loaded:
            sub_ids, chip_cids = _register_callables(
                self._w, sub_worker_fns, chip_callables, disable_pgo_for=disable_pgo_for
            )
            self._states[prog]["sub_ids"] = sub_ids
            self._states[prog]["chip_cids"] = chip_cids

        self._ring_config = _ring_config.snapshot(config)
        runtime_env = _ring_config.build_runtime_env(self._ring_config)
        claim_program_mode()
        _init_local_worker(self._w, runtime_env)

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

    def _next_dispatch_frame(self) -> tuple[_DispatchFrame, int]:
        """Select an idle frame under the caller's submit lock, draining the oldest on pressure."""
        while True:
            with self._dispatch_cv:
                if not self._accepting_dispatches:
                    raise RuntimeError("DistributedWorker.submit() called while the worker is closing")
                if any(frame.abandoned for frame in self._dispatch_frames):
                    raise RuntimeError("DistributedWorker has an abandoned native run; close the worker")
                frame = next((candidate for candidate in self._dispatch_frames if not candidate.in_use), None)
                if frame is not None:
                    dispatch_id = self._next_dispatch_id
                    self._next_dispatch_id += 1
                    return frame, dispatch_id
                if not self._active_dispatch_handles:
                    raise RuntimeError(
                        "DistributedWorker dispatch frames are occupied without owning handles"
                    )
                oldest = min(self._active_dispatch_handles, key=lambda handle: handle._dispatch_id)
            try:
                oldest.result()
            except BaseException:  # noqa: BLE001 - the handle owner still observes its cached outcome
                pass

    def _release_unpublished_dispatch_frame(self, frame: _DispatchFrame) -> None:
        """Return a frame whose submission failed before handle publication."""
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
        if error is not None and self._persistent and self._persistent_error is None:
            self._persistent_error = error
        with self._dispatch_cv:
            self._active_dispatch_handles.discard(handle)
            if frame.handle is handle:
                if frame.creating_domain_prefix and error is None and not abandoned:
                    self._ready_domain_prefixes.add(frame.creating_domain_prefix)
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

    def _check_dispatch_domains(self, frame: _DispatchFrame, domain_prefix: str) -> None:
        """Confirm first allocation once. Callers order accesses to retained contents."""
        if not frame.external_domains and not (self._persistent and domain_prefix):
            return
        with self._dispatch_cv:
            for domain in frame.external_domains:
                domain._require_live()
            if not self._persistent or not domain_prefix or domain_prefix in self._ready_domain_prefixes:
                return
            # A failed creation run can revoke the allocation. Submission is
            # serialized, so at most one other frame can own that run.
            for prior in self._dispatch_frames:
                if prior.creating_domain_prefix == domain_prefix and prior.handle is not None:
                    creator = prior.handle
                    break
            else:
                frame.creating_domain_prefix = domain_prefix
                return
        # Retirement publishes readiness under _dispatch_cv.
        creator.result()

    def _submit_prepared_native(
        self,
        state: dict[str, Any],
        tensors: dict[str, Any],
        call_config: Any,
        keepalive: list[Any],
    ) -> Any:
        """Delegate domain allocation and lifetime to the generated HOST entry and Simpler."""
        if self._persistent_error is not None:
            raise self._persistent_error
        return _submit_dispatch(
            self._root,
            state["entry_fn"],
            tensors,
            state["chip_cids"],
            state["sub_ids"],
            call_config,
            state["device_nums"],
            keepalive,
            persistent=self._persistent,
            domain_prefix=state["domain_prefix"],
            window_sources=state["window_sources"],
            rdma_config=self._rdma_config,
            **({"entry_args": state["entry_args"]} if "entry_args" in state else {}),
        )

    def _recover_interrupted_run(self, native: Any) -> None:
        """A native handle can be published before graph submission closes."""
        run_id = getattr(native, "_run_id", None)
        if run_id is None or native.finalized or native._in_hierarchical_fifo:
            return
        worker = self._w
        try:
            # Only positive acceptance proves closure. Cancel on a missing
            # acknowledgement instead of waiting on a possibly open graph.
            if worker._orch._run_accepted(run_id):
                native._in_hierarchical_fifo = True
                return
            if worker._building_run_resources is native._resources:
                worker._building_run_resources = None
            # Cancellation needs the task to check its fence if native cancellation raises.
            error = worker._cancel_graph_submission(native._completion, "interrupted graph submission")
            if error is not None:
                raise error
        except BaseException as exc:  # Keep unfenced storage alive through native teardown.
            worker._abandon_unsettled_run(native, "Interrupted submission could not be settled", exc)

    def _submit_native_dispatch(
        self,
        handle: DistributedRunHandle,
        frame: _DispatchFrame,
        state: dict[str, Any],
        tensors: dict[str, Any],
        call_config: Any,
    ) -> None:
        """Install or recover the native handle for one published frame."""
        accepted_before = self._accepted_native_handles()
        try:
            handle._native_handle = self._submit_prepared_native(state, tensors, call_config, frame.keepalive)
        except BaseException as exc:
            if handle._native_handle is None:
                handle._native_handle = self._recover_accepted_native_handle(accepted_before)
                if handle._native_handle is not None:
                    self._recover_interrupted_run(handle._native_handle)
            if handle._native_handle is None:
                if self._persistent and self._persistent_error is None:
                    self._persistent_error = exc
                self._discard_unsubmitted_dispatch_handle(handle, frame)
            raise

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

        exportable=True requests onboard VMM storage for Fabric or local IPC sharing.
        The returned pointer belongs to the chip owner; consumers import their own VA.
        """
        self._require_open("malloc")
        if self._uses_direct_mpi:
            raise NotImplementedError("Direct MPI buffers have no device pointer; use alloc_tensor()")
        if type(nbytes) is not int or nbytes <= 0:
            raise ValueError(f"nbytes must be a positive int, got {nbytes!r}")
        handle = allocate_simpler_buffer(self._w, nbytes, worker_id=worker_id, exportable=exportable)
        try:
            ptr = int(handle.base)
        except (AttributeError, TypeError, ValueError) as e:
            with suppress(Exception):
                release_simpler_buffer(self._w, handle, worker_id=worker_id)
            raise TypeError("simpler device allocation must return a Buffer") from e
        if ptr <= 0:
            with suppress(Exception):
                release_simpler_buffer(self._w, handle, worker_id=worker_id)
            raise ValueError(f"simpler device allocation returned invalid Buffer base {ptr!r}")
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

    def alloc_tensor(
        self,
        shape: Sequence[int],
        dtype: torch.dtype,
        *,
        init: torch.Tensor | None = None,
        worker_id: int = 0,
        exportable: bool = False,
    ) -> DeviceTensor:
        """Allocate on a logical chip, with an address-free tensor for MPI.

        Pass ``exportable=True`` to allocate onboard VMM storage suitable for
        :meth:`export_buffer` on either mailbox or Direct MPI transport.
        """
        if not self._uses_direct_mpi:
            return self._alloc_pointer_tensor(
                shape, dtype, init=init, worker_id=worker_id, exportable=exportable
            )
        if type(worker_id) is not int or not 0 <= worker_id < self._world_size:
            raise ValueError(
                f"worker_id must be a logical rank in [0, {self._world_size}), got {worker_id!r}"
            )
        shape = tuple(shape)
        if not shape or any(type(dim) is not int or dim <= 0 for dim in shape):
            raise ValueError(f"shape must be a non-empty sequence of positive integers, got {shape!r}")
        if type(dtype) is not torch.dtype:
            raise TypeError(f"dtype must be a torch.dtype, got {dtype!r}")
        if init is not None:
            self._prepare_init(init)
            init_shape = tuple(init.shape)
            if init_shape != shape or init.dtype != dtype:
                raise ValueError(
                    f"init must have shape={shape} dtype={dtype}, got shape={init_shape} dtype={init.dtype}"
                )
        nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        target = self._rank_to_worker[worker_id]
        with self._mpi_tensor_cv:
            self._require_open("alloc_tensor")
            if self._closing:
                raise RuntimeError("DistributedWorker.alloc_tensor() called while closing")
            handle = (
                allocate_simpler_buffer(self._w, nbytes, worker_id=target, exportable=True)
                if exportable
                else allocate_simpler_buffer(self._w, nbytes, worker_id=target)
            )
            try:
                tensor = DeviceTensor._from_mpi(shape, dtype, handle, worker_id, self._mpi_tensor_owner)
            except BaseException:
                release_simpler_buffer(self._w, handle, worker_id=target)
                raise
            key = id(handle)
            self._mpi_tensors[key] = tensor
            if init is not None:
                self._mpi_initializing.add(key)
        if init is not None:
            self._initialize_mpi_tensor(tensor, init)
        return tensor

    def _initialize_mpi_tensor(self, tensor: DeviceTensor, init: torch.Tensor) -> None:
        # The in-progress entry protects this allocation across staging and
        # the native copy while other ranks can initialize their own buffers.
        uploaded = False
        try:
            self.copy_to(tensor, init)
            uploaded = True
        finally:
            with self._mpi_tensor_cv:
                self._mpi_initializing.remove(id(tensor.buffer))
                self._mpi_tensor_cv.notify_all()
                if not uploaded:
                    try:
                        self.free_tensor(tensor)
                    except Exception:  # noqa: BLE001 - preserve the upload error; close can retry the buffer
                        logger.exception("Failed to release the MPI tensor after initialization failed")

    def _require_mpi_tensor(self, tensor: DeviceTensor, worker_id: int | None = None) -> None:
        with self._mpi_tensor_cv:
            if (
                tensor._owner is not self._mpi_tensor_owner
                or self._mpi_tensors.get(id(tensor.buffer)) is not tensor
            ):
                raise ValueError("MPI device tensor is not a live allocation of this DistributedWorker")
            if worker_id is not None and worker_id != tensor.worker_id:
                raise ValueError(
                    "MPI device tensor belongs to a different rank: "
                    f"owning logical rank {tensor.worker_id}, got worker_id={worker_id!r}"
                )

    def export_buffer(self, tensor: DeviceTensor, *, worker_id: int | None = None) -> BufferExport:
        """Export a live tensor's backing to one trusted consumer.

        Supports both mailbox pointer-backed tensors and Direct MPI tensors
        allocated on this worker with ``exportable=True``.
        """
        if not tensor.is_mpi:
            return super().export_buffer(tensor, worker_id=0 if worker_id is None else worker_id)
        with self._mpi_tensor_cv:
            self._require_open("export_buffer")
            if self._closing:
                raise RuntimeError("DistributedWorker.export_buffer() called while closing")
            if tensor._owner is not self._mpi_tensor_owner:
                raise ValueError("MPI device tensor belongs to a different DistributedWorker")
            if tensor.byte_offset != 0:
                raise ValueError("export_buffer requires the owning allocation, not a view")
            key = id(tensor.buffer)
            registered = self._mpi_tensors.get(key)
            if registered is not None and registered is not tensor:
                raise ValueError("export_buffer requires the owning allocation, not a view")
            if worker_id is not None:
                if type(worker_id) is not int:
                    raise ValueError(f"worker_id must be an int or None, got {worker_id!r}")
                if worker_id != tensor.worker_id:
                    raise ValueError(
                        "MPI device tensor belongs to a different rank: "
                        f"owning logical rank {tensor.worker_id}, got worker_id={worker_id!r}"
                    )
            if registered is None:
                raise ValueError("MPI device tensor is not a live allocation of this DistributedWorker")
            if key in self._mpi_initializing:
                raise RuntimeError("MPI device tensor is still uploading its initial contents")
            buffer = tensor.buffer
            if buffer is None:
                raise RuntimeError("Direct MPI DeviceTensor has no allocation Buffer")
            self._mpi_exporting += 1
        try:
            return self._w.export_buffer(buffer)
        finally:
            with self._mpi_tensor_cv:
                self._mpi_exporting -= 1
                self._mpi_tensor_cv.notify_all()

    def free_tensor(self, t: DeviceTensor, *, worker_id: int | None = None) -> None:
        """Release an owning tensor and leave borrowed views to their owner."""
        if not t.is_mpi:
            super().free_tensor(t, worker_id=0 if worker_id is None else worker_id)
            return
        with self._mpi_tensor_cv:
            if t._owner is not self._mpi_tensor_owner:
                raise ValueError("MPI device tensor belongs to a different DistributedWorker")
            if self._mpi_tensors.get(id(t.buffer), t) is not t:
                raise ValueError("free_tensor requires the owning allocation, not a view")
            if worker_id is not None and worker_id != t.worker_id:
                raise ValueError(
                    "MPI device tensor belongs to a different rank: "
                    f"owning logical rank {t.worker_id}, got worker_id={worker_id!r}"
                )
            key = id(t.buffer)
            if key not in self._mpi_tensors:
                return
            if key in self._mpi_initializing:
                raise RuntimeError("MPI device tensor is still uploading its initial contents")
            self._require_mpi_tensor(t)
            release_simpler_buffer(self._w, t.buffer, worker_id=self._rank_to_worker[t.worker_id])
            del self._mpi_tensors[key]

    def _prepare_mpi_copy(
        self,
        tensor: DeviceTensor,
        host: int | torch.Tensor,
        device_offset: int,
        host_offset: int,
        nbytes: int | None,
        worker_id: int | None,
    ) -> tuple[Any, int, int]:
        if not tensor.is_mpi:
            raise TypeError("Pointer-backed copies require the allocation pointer and byte count")
        self._require_mpi_tensor(tensor, worker_id)
        buffer = tensor.buffer
        if buffer is None:
            raise RuntimeError("Direct MPI DeviceTensor has no allocation Buffer")
        if not isinstance(host, torch.Tensor):
            raise TypeError(
                f"MPI device tensor copies require a host torch.Tensor, got {type(host).__name__}"
            )
        self._require_copy_host_tensor(host, "MPI device tensor copy")
        host_nbytes = host.numel() * host.element_size()
        if type(host_offset) is not int or host_offset < 0:
            raise ValueError(f"MPI copy host_offset must be a non-negative int, got {host_offset!r}")
        if type(device_offset) is not int or device_offset < 0:
            raise ValueError(f"MPI copy device_offset must be a non-negative int, got {device_offset!r}")
        if nbytes is None:
            nbytes = host_nbytes - host_offset
        device_nbytes = tensor.nbytes
        if (
            type(nbytes) is not int
            or nbytes <= 0
            or host_offset + nbytes > host_nbytes
            or device_offset + nbytes > device_nbytes
        ):
            raise ValueError(
                "MPI copy requires a positive integer nbytes and a range within both endpoints, "
                f"got nbytes={nbytes!r}, host_offset={host_offset}, host_nbytes={host_nbytes}, "
                f"device_offset={device_offset}, device_nbytes={device_nbytes}"
            )
        return buffer, host.data_ptr(), nbytes

    def free(self, ptr: int, *, worker_id: int = 0) -> None:
        """Release a pointer previously returned by :meth:`malloc`."""
        self._require_open("free")
        handle = self._device_buffer(ptr, worker_id, "free")
        release_simpler_buffer(self._w, handle, worker_id=worker_id)
        del self._device_buffers[(worker_id, ptr)]

    def committed_device_memory(self, worker_id: int = 0) -> int:
        """Total device HBM (bytes) committed by chip *worker_id*'s ``MemoryAllocator``
        (tensors + pooled arenas + runtime buffers). Routes through the underlying
        Simpler L3 Worker facade, which forwards a
        ``CTRL_COMMITTED_DEVICE_MEMORY`` query to the forked chip child. Sum across
        ``worker_id``s for a multi-chip total."""
        self._require_open("committed_device_memory")
        if self._w is None:
            return 0
        return int(self._w.committed_device_memory(worker_id))

    def device_memory_info(self, worker_id: int = 0) -> tuple[int, int]:
        """Free and total device HBM (bytes) as the driver sees it, for the device
        chip *worker_id* runs on. Routes through the underlying simpler
        L3 Worker facade, which forwards the query to the forked chip child.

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
        inferred and nothing is rejected: ``torch.is_shared()`` is inconclusive, so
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

    def _host_copy_pointer(self, host: int | torch.Tensor, offset: int, nbytes: int, api: str) -> int:
        if isinstance(host, torch.Tensor):
            self._require_copy_host_tensor(host, api)
            host_nbytes = host.numel() * host.element_size()
            if offset + nbytes > host_nbytes:
                raise ValueError(
                    f"{api} range (offset={offset}, nbytes={nbytes}) exceeds host tensor size {host_nbytes}"
                )
            return host.data_ptr() + offset
        return int(host) + offset

    def copy_to(
        self,
        dst_dev_ptr: int | DeviceTensor,
        src_host_ptr: int | torch.Tensor,
        nbytes: int | None = None,
        *,
        dst_offset: int = 0,
        src_offset: int = 0,
        worker_id: int | None = None,
    ) -> None:
        """Upload bytes using local pointers or an MPI tensor and a host tensor."""
        self._require_open("copy_to")
        if isinstance(dst_dev_ptr, DeviceTensor):
            # Keep the source tensor alive until the host staging copy finishes.
            dst, src_address, nbytes = self._prepare_mpi_copy(
                dst_dev_ptr, src_host_ptr, dst_offset, src_offset, nbytes, worker_id
            )
        else:
            dst = self._device_buffer(dst_dev_ptr, 0 if worker_id is None else worker_id, "copy_to")
            src_address = src_host_ptr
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

        src_ptr = self._host_copy_pointer(src_address, src_offset, nbytes, "DistributedWorker.copy_to")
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
        dst_host_ptr: int | torch.Tensor,
        src_dev_ptr: int | DeviceTensor,
        nbytes: int | None = None,
        *,
        dst_offset: int = 0,
        src_offset: int = 0,
        worker_id: int | None = None,
    ) -> None:
        """Read bytes back using local pointers or a host tensor and an MPI tensor."""
        self._require_open("copy_from")
        if isinstance(src_dev_ptr, DeviceTensor):
            # The destination tensor owns the storage for the final host copy.
            src, dst_address, nbytes = self._prepare_mpi_copy(
                src_dev_ptr, dst_host_ptr, src_offset, dst_offset, nbytes, worker_id
            )
        else:
            src = self._device_buffer(src_dev_ptr, 0 if worker_id is None else worker_id, "copy_from")
            dst_address = dst_host_ptr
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

        dst_ptr = self._host_copy_pointer(dst_address, dst_offset, nbytes, "DistributedWorker.copy_from")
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
        returned :class:`~pypto.runtime.StackedDeviceTensor` to a HOST parameter
        declared as ``pl.Array[B, pl.Tensor[...]]``. Both ordinary loops and
        ``pld.spmd`` use the same array signature. The runtime binds each shard
        before submission. The generated HOST entry indexes descriptors in logical
        order and reuses the resident data without an H2D upload.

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
            if shard.is_mpi:
                self.copy_from(host[i], shard, worker_id=w)
                continue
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

        Pass the result of :meth:`bind_tensors` followed by all ordinary scalars
        in declaration order, or pass one argument per program parameter in place.
        The full signature accepts the following arguments:

        - a **shared-memory** host ``torch.Tensor`` (call ``.share_memory_()``
          and allocate it **before** :meth:`prepare`, then reuse the same buffer
          across dispatches, updating its contents in place). After completion, read outputs
          directly from the tensor without an explicit ``copy_from``.
        - a worker-resident :class:`~pypto.runtime.DeviceTensor` (e.g. a static
          weight from :meth:`alloc_tensor`) or a simpler ``Tensor``.
        - for ``pl.Array[N, pl.Tensor[...]]``, a :class:`StackedDeviceTensor`
          or an ordered sequence of N Simpler descriptors.
        - an external :class:`DomainTensor` window or an ordinary scalar.

        A non-shared ``torch.Tensor`` is rejected: a buffer allocated after the
        fork is invisible to the chip worker.

        Available only for single-program workers. When several programs were
        prepared together (multi-program), the target is ambiguous, so this
        raises ``TypeError`` — dispatch explicitly via ``rt.run(compiled, ...)``.

        ``config`` may omit the ring capacities set at preparation or repeat
        matching values. Different capacities raise ``ValueError``. DFX applies per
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

    def _bind_intermediates(self) -> None:
        """Register scratch once per Worker and asynchronous frame."""
        for state in self._states.values():
            state["base_tensor_layout"] = state["base_tensor_frames"][0]
            state["base_tensor_frames"] = tuple(
                bind_host_tensors(self._w, frame) for frame in state["base_tensor_frames"]
            )

    @cached_property
    def _validated_shards(self) -> dict[tuple[int, int], _ValidatedShards]:
        # Prepared programs have a fixed set of parameter objects. Keep at most one
        # stack per parameter and frame, even if the caller rotates inputs every run.
        return {}

    @cached_property
    def _bound_host_views(self) -> dict[tuple[int, int], _BoundHostView]:
        # submit() serializes access. Replacing a slot's entry bounds the cache
        # even if every dispatch supplies a different allocation.
        return {}

    def _bind_prepared_host(self, info: ParamInfo, arg: torch.Tensor, slot_id: int | None) -> Tensor:
        """Reuse a HOST descriptor for the same shared Torch storage and view."""
        # Ordinary CPU tensors can check sharing on the same untyped storage
        # used for the lookup. Preserve Torch overrides and special layouts.
        storage = None
        if (
            type(arg) is torch.Tensor
            and not torch.overrides.has_torch_function((arg,))
            and arg.device.type == "cpu"
            and arg.layout == torch.strided
            and not arg.is_nested
        ):
            storage = arg.untyped_storage()
        if not (storage.is_shared() if storage is not None else arg.is_shared()):
            raise TypeError(
                f"Parameter {info.name!r}: a host torch.Tensor passed to a DistributedWorker "
                "must be shared memory allocated BEFORE prepare() (call .share_memory_() and "
                "reuse the same buffer across dispatches), so the forked chip worker can see it."
            )

        if slot_id is None or storage is None or arg.is_neg():
            return _bind_host_tensor(self._w, arg)

        # The prepared worker owns a stable registration for each live pre-fork
        # allocation. Keep only a weak storage identity to guard against address reuse.
        base = storage.data_ptr()
        # Distinct Tensor objects can describe the same bytes. Snapshot metadata
        # so set_() and in-place view changes invalidate a hit, but copy_() does not.
        view = (base, storage.nbytes(), arg.data_ptr() - base, arg.shape, arg.stride(), arg.dtype)
        key = (slot_id, id(info))
        cached = self._bound_host_views.get(key)
        if (
            cached is not None
            and cached.param is info
            and cached.storage() is storage
            and cached.view == view
        ):
            return cached.bound

        bound = _bind_host_tensor(self._w, arg)
        self._bound_host_views[key] = _BoundHostView(info, weakref.ref(storage), view, bound)
        return bound

    def _local_shard_keys(self, arg: StackedDeviceTensor) -> tuple[tuple[int, int], ...] | None:
        """Batch the explicit-placement owner checks, falling back for diagnostics or MPI."""
        if arg.shards[0].is_mpi:
            return None
        self._require_ready("dispatch DeviceTensor")
        buffers = self._device_buffers
        keys: list[tuple[int, int]] = []
        for worker_id, shard in zip(arg.worker_ids, arg.shards, strict=True):
            if shard.is_mpi or shard.buffer is None or type(worker_id) is not int:
                return None
            # Mirror _require_owned_resident_tensor: borrowed views are registered
            # at the allocation base. Build each lookup key once, even on a miss.
            key = (worker_id, shard.data_ptr - shard.byte_offset)
            if buffers.get(key) is not shard.buffer:
                return None
            keys.append(key)
        return tuple(keys)

    def _validate_shard_owners(self, name: str, arg: StackedDeviceTensor) -> None:
        """Check MPI and nonstandard placements and diagnose local ownership failures."""
        for index, (shard, worker_id) in enumerate(zip(arg.shards, arg.worker_ids, strict=True)):
            if shard.is_mpi:
                self._require_mpi_tensor(shard, worker_id)
            else:
                self._require_owned_resident_tensor(
                    shard, f"Parameter {name!r} shard {index}", worker_id=worker_id
                )

    def _bind_prepared_stack(
        self, info: ParamInfo, arg: StackedDeviceTensor, slot_id: int | None
    ) -> tuple[Any, ...]:
        """Reuse validated descriptors only while the original allocations are live."""
        keys = None
        if slot_id is not None and type(arg) is StackedDeviceTensor and type(info) is ParamInfo:
            cached = self._validated_shards.get((slot_id, id(info)))
            if cached is not None and cached.param is info and cached.source() is arg:
                # Only shape, dtype and placement are immutable. Let the normal
                # validation path report the exact shard on a failed lookup.
                self._require_ready("dispatch DeviceTensor")
                if cached.owners_match(arg, self._device_buffers):
                    return cached.bound
            else:
                keys = self._local_shard_keys(arg)

        from pypto.ir.compiled_program import _validate_stacked_tensor  # noqa: PLC0415

        if keys is None:
            self._validate_shard_owners(info.name, arg)
        _validate_stacked_tensor(arg, info)
        shards = tuple(tensor_arg.make_tensor_arg(self._w, shard) for shard in arg.shards)
        bound = bind_tensor_array(info, shards)
        if keys is not None and slot_id is not None:
            self._validated_shards[slot_id, id(info)] = _ValidatedShards(info, weakref.ref(arg), keys, bound)
        return bound

    def _bind_prepared_dispatch_arg(self, info: Any, arg: Any, slot_id: int | None = 0) -> Any:
        """Validate a tensor. Explicit bindings have no frame and bypass the per-slot caches."""
        if isinstance(arg, StackedDeviceTensor):
            return self._bind_prepared_stack(info, arg, slot_id)
        if info.array_extent is not None:
            return bind_tensor_array(info, arg)
        if isinstance(arg, DeviceTensor):
            from pypto.ir.compiled_program import _validate_device_tensor  # noqa: PLC0415

            if arg.is_mpi:
                self._require_mpi_tensor(arg)
            else:
                self._require_owned_resident_tensor(arg, f"Parameter {info.name!r}")
            _validate_device_tensor(arg, info)
            return tensor_arg.make_tensor_arg(self._w, arg)
        if isinstance(arg, torch.Tensor):
            return self._bind_prepared_host(info, arg, slot_id)
        if not _is_simpler_tensor(arg):
            raise TypeError(
                f"DistributedWorker parameter {info.name!r} got {type(arg).__name__}; expected a "
                f"shared-memory torch.Tensor, a DeviceTensor allocated by this worker, a "
                f"StackedDeviceTensor, or a simpler Tensor."
            )
        return arg

    def _dispatch_state(self, compiled: DistributedCompiledProgram, op: str) -> dict[str, Any]:
        self._require_open(op)
        state = self._states.get(compiled)
        if state is None:
            raise ValueError(
                f"DistributedWorker.{op} requires a DistributedCompiledProgram "
                "registered when this worker was constructed."
            )
        if state.get("_unregistering"):
            raise RuntimeError(
                f"DistributedWorker.{op} cannot use a program whose unregister failed; "
                "retry unregister_program() first."
            )
        return state

    @staticmethod
    def _check_dispatch_signature(param_infos: Sequence[ParamInfo], args: Sequence[Any]) -> None:
        n_params = len(param_infos)
        if len(args) != n_params:
            raise TypeError(
                f"DistributedWorker expects {n_params} arguments (in-place, one per parameter), "
                f"got {len(args)}. Parameters: {[p.name for p in param_infos]}"
            )

        # Check the signature before reserving a frame, regardless of how HOST
        # control flow selects a shard or dispatches it.
        for info, arg in zip(param_infos, args, strict=True):
            if info.array_extent is None and isinstance(arg, StackedDeviceTensor):
                raise TypeError(
                    f"Parameter {info.name!r} received a StackedDeviceTensor. "
                    "Declare it as pl.Array[N, pl.Tensor[...]] with one element per shard."
                )

    def _bind_dispatch_args(
        self,
        state: dict[str, Any],
        args: Sequence[Any],
        tensors: dict[str, Any],
        slot_id: int | None,
    ) -> tuple[TaskArgs | None, tuple[CommDomain, ...]]:
        """Bind one full signature for an ordinary dispatch or a reusable template."""
        param_infos = state["param_infos"]
        entry_args = None
        domains: tuple[CommDomain, ...] = ()
        if state["window_requirements"]:
            entry_args, domains = pack_window_args(param_infos, args, self, state["window_requirements"])
        for info, arg in zip(param_infos, args, strict=True):
            if isinstance(arg, DomainTensor):
                if not state["window_requirements"]:
                    raise TypeError(f"Parameter {info.name!r} does not accept a DomainTensor")
                continue
            if info.shape is None:
                # HOST uses the original Python value. Bind-time zeroes only
                # reserve slots in the entry TaskArgs.
                if slot_id is not None:
                    tensors[info.name] = arg
            else:
                tensors[info.name] = self._bind_prepared_dispatch_arg(info, arg, slot_id)
        return entry_args, domains

    def _submit_compiled(
        self, compiled: DistributedCompiledProgram, *args: Any, config: RunConfig | None = None
    ) -> DistributedRunHandle:
        """Submit *compiled* on the shared Worker via one bounded frame.

        ``config`` may change diagnostics and Calendar PGO mode while
        keeping the worker's ring capacities fixed. Each dispatch
        builds a fresh ``CallConfig`` so an in-flight dispatch never shares
        mutable configuration with its successor. Onboard L3 swimlane capture
        runs a dep-gen graph pass followed by a dep-gen-disabled timing pass on
        the same prepared Worker; mutable arguments are not restored between
        the two executions.
        """
        state = self._dispatch_state(compiled, "submit")
        binding = args[0] if args and isinstance(args[0], TensorBinding) else None
        if binding is None:
            self._check_dispatch_signature(state["param_infos"], args)
        elif len(args) - 1 != len(binding._scalar_slots):
            raise TypeError(
                f"TensorBinding expects {len(binding._scalar_slots)} scalar arguments in declaration order, "
                f"got {len(args) - 1}"
            )

        _ring_config.check_compatible(self._ring_config, config)
        frame, dispatch_id = self._next_dispatch_frame()
        call_config, capture_directory, two_pass_swimlane = self._prepare_dispatch_config(
            compiled, config, dispatch_id
        )

        def collect_swimlane() -> None:
            assert capture_directory is not None
            _label_dispatches(capture_directory, state["chip_cids"])
            _collect_program_swimlane(compiled, capture_directory)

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
                if binding is None:
                    entry_args, frame.external_domains = self._bind_dispatch_args(
                        state, args, tensors, frame.slot_id
                    )
                else:
                    entry_args = binding._apply(tensors, args[1:])
                    frame.external_domains = binding._domains
                pass_state = state if entry_args is None else {**state, "entry_args": entry_args}

                self._check_dispatch_domains(frame, state["domain_prefix"])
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
                if frame.handle is None and frame.in_use:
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
            collect_swimlane()
            return DistributedRunHandle._completed(self, capture_directory=capture_directory)

        if capture_directory is None:
            return submit_pass(call_config)
        return submit_pass(call_config, collect_swimlane)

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

    def _drain_dispatch_handles(self, *, unwinding: bool = False) -> BaseException | None:
        """Finalize every published dispatch in FIFO order."""
        first_error: BaseException | None = None
        while True:
            with self._dispatch_cv:
                if not self._active_dispatch_handles:
                    return first_error
                handle = min(self._active_dispatch_handles, key=lambda item: item._dispatch_id)
            error = handle._drain_result(unwinding=unwinding)
            if first_error is None:
                first_error = error

    def close(self) -> None:
        """Drain registered runs and release all worker-owned resources."""
        self._close_worker(False)

    def _close_worker(self, unwinding: bool) -> None:
        # Serialize the admission transition with submit() and prevent two
        # callers from running teardown concurrently.
        with self._dispatch_submit_mu:
            if self._close_complete or self._closing:
                return
            with self._mpi_tensor_cv:
                self._closing = True
            first_attempt = not self._closed

        try:
            # Stop admitting allocations and exports before waiting. Drop the
            # scheduler locks so in-flight uploads and exports can finish.
            with self._mpi_tensor_cv:
                self._mpi_tensor_cv.wait_for(lambda: not self._mpi_initializing and self._mpi_exporting == 0)
            with self._dispatch_submit_mu:
                self._w.check_exports_retired()
                if first_attempt:
                    with self._dispatch_cv:
                        self._accepting_dispatches = False
                        self._dispatch_cv.notify_all()
            first_error: BaseException | None = None
            if first_attempt:
                drain_error = self._drain_dispatch_handles(unwinding=unwinding)
                if drain_error is not None:
                    first_error = self._remember_close_error(first_error, drain_error)

                # DeviceTensor frees use the still-live simpler control path.
                try:
                    if not any(frame.abandoned for frame in self._dispatch_frames):
                        self._close_owned_tensors()
                except BaseException as exc:  # noqa: BLE001 - underlying worker still must close
                    first_error = self._remember_close_error(first_error, exc)

                if not any(frame.abandoned for frame in self._dispatch_frames):
                    first_error = self._release_mpi_tensors(first_error)

                self._closed = True
                for handle in list(self._handles):
                    handle._mark_closed()
                self._handles.clear()
            with self._dispatch_submit_mu:
                if not any(frame.abandoned for frame in self._dispatch_frames):
                    first_error = self._free_external_domains(first_error)
            first_error = self._close_native_worker(first_error)
            if first_error is not None:
                raise first_error
        finally:
            with self._dispatch_submit_mu, self._mpi_tensor_cv:
                self._closing = False
                self._mpi_tensor_cv.notify_all()

    def _release_mpi_tensors(self, first_error: BaseException | None) -> BaseException | None:
        with self._mpi_tensor_cv:
            for tensor in tuple(self._mpi_tensors.values()):
                try:
                    self.free_tensor(tensor)
                except BaseException as exc:  # noqa: BLE001 - continue draining and close the native worker
                    first_error = self._remember_close_error(first_error, exc)
        return first_error

    def _close_native_worker(self, first_error: BaseException | None) -> BaseException | None:
        """Confirm teardown before dropping resources of an unfenced run."""
        try:
            self._w.close()
        except BaseException as exc:  # noqa: BLE001 - keep the first dispatch or teardown error
            first_error = self._remember_close_error(first_error, exc)
            if any(frame.abandoned for frame in self._dispatch_frames):
                return first_error
        else:
            with self._dispatch_submit_mu:
                # Native teardown reclaimed abandoned run buffers. Drop their Python references
                # without issuing per-run cleanup commands to a closed worker.
                for frame in self._dispatch_frames:
                    if frame.abandoned:
                        frame.clear()
                self._owned_tensors.clear()
                with self._mpi_tensor_cv:
                    self._mpi_tensors.clear()
                first_error = self._free_external_domains(first_error, worker_closed=True)
                self._close_complete = not (self._external_domains or self._external_cleanup)
            self._close_swimlane_session()
        self._inherited_host_tensors = ()
        self._inherited_host_spans = ()
        with self._named_host_buffer_mu:
            self._named_host_buffers.clear()
        if self._close_complete:
            self._device_buffers.clear()
            self._validated_shards.clear()
            self._bound_host_views.clear()
        return first_error

    def __enter__(self) -> DistributedWorker:
        return self

    def __exit__(self, _exc_type: Any, exc: BaseException | None, _tb: Any) -> None:
        _cleanup_on_exit(self._close_worker, exc)

    # ------------------------------------------------------------------
    # Explicit dispatch — mirror ChipWorker's run / register surface so
    # library code can use one method name across L2 / L3.
    # ------------------------------------------------------------------

    def bind_tensors(self, compiled: DistributedCompiledProgram, *tensors: Any) -> TensorBinding:
        """Validate and bind the non-scalar HOST parameters once, in declaration order.

        Include outputs, arrays and external windows. Pass the result to
        ``submit(compiled, binding, *scalars)`` or ``run(compiled, binding, *scalars)``
        with all ordinary scalars in declaration order on every call.

        Use the binding only with this worker and program registration. The
        caller keeps allocations and domains live and rebinds after changing
        storage, view metadata or array membership. Updating contents in place
        is allowed once prior users have finished.
        """
        with self._dispatch_submit_mu:
            state = self._dispatch_state(compiled, "bind_tensors")
            if self._closing:
                raise RuntimeError("DistributedWorker.bind_tensors() called while the worker is closing")
            self._require_no_abandoned_frames()
            params: tuple[ParamInfo, ...] = state["param_infos"]
            self._check_dispatch_signature([p for p in params if p.shape is not None], tensors)

            # Reconstruct the public signature for the ordinary packer. Window
            # indices and scalars share one prefix, followed by all domain refs.
            inputs = iter(tensors)
            args: list[Any] = []
            slots: list[tuple[int, ParamInfo]] = []
            offset = 0
            for info in params:
                if info.shape is None:
                    slots.append((offset, info))
                    offset += 1
                    args.append(0)
                else:
                    args.append(next(inputs))
                    if info.is_distributed:
                        offset += 1

            bound: dict[str, Any] = {}
            entry_args, domains = self._bind_dispatch_args(state, args, bound, slot_id=None)
            template = ()
            if entry_args is not None and slots:
                template = tuple(entry_args.scalar(i) for i in range(entry_args.scalar_count()))
            return TensorBinding(bound, tensors, domains, entry_args, template, tuple(slots))

    def submit(
        self,
        compiled: DistributedCompiledProgram,
        *args: Any,
        config: RunConfig | None = None,
    ) -> DistributedRunHandle:
        """Submit *compiled* and return before device completion when supported.

        The returned handle owns one of two bounded metadata frames plus all
        argument and configuration lifetimes. A third submission waits for the
        oldest handle before reusing a frame. Diagnostic two-pass swimlane
        capture remains a synchronous fallback and returns a completed handle.

        Args:
            compiled: A program registered when this worker was constructed.
            *args: All HOST arguments, or a :class:`TensorBinding` followed by
                every ordinary scalar in declaration order. Bound submissions
                skip tensor validation and repeat HOST orchestration.
                Keep inputs and copyback storage valid through completion.
                Sharing a window adds no cross-rank ordering. Wait for the
                earlier result before reusing storage unless the program
                orders all conflicting accesses, including remote uses.
            config: Optional per-dispatch runtime configuration. Explicit
                ring capacities must match those set at worker initialization.

        Returns:
            A handle that owns the dispatch lifetime and cached outcome.
        """
        # Frame selection and publication must be atomic with respect to other submissions.
        with self._dispatch_submit_mu:
            return self._submit_compiled(compiled, *args, config=config)

    @staticmethod
    def _match_tensor_meta(lhs: Any, rhs: Any) -> bool:
        return (
            isinstance(lhs, torch.Tensor)
            and isinstance(rhs, torch.Tensor)
            and tuple(lhs.shape) == tuple(rhs.shape)
            and lhs.dtype == rhs.dtype
        )

    @staticmethod
    def _match_base_tensors(probe: dict[str, Any], candidate: dict[str, Any]) -> bool:
        return probe.keys() == candidate.keys() and all(
            DistributedWorker._match_tensor_meta(value, candidate[key]) for key, value in probe.items()
        )

    def _sync_dispatch_selection(self) -> None:
        """Keep single/multi-program dispatch mode and primary target aligned with ``_states``."""
        self._multi_program = len(self._states) > 1
        if self._compiled not in self._states and self._states:
            self._compiled = next(iter(self._states))

    def _require_no_abandoned_frames(self) -> None:
        """Reject operations once any dispatch frame has an unconfirmed native run."""
        with self._dispatch_cv:
            if any(frame.abandoned for frame in self._dispatch_frames):
                raise RuntimeError("DistributedWorker has an abandoned native run; close the worker")

    @staticmethod
    def _validate_dynamic_window_sources(
        entry_fn: Any,
        window_sources: Mapping[str, Sequence[BinaryIO | torch.Tensor]] | None,
    ) -> dict[str, tuple[BinaryIO | torch.Tensor, ...]]:
        """Normalize, snapshot, and strictly match *window_sources* against *entry_fn*."""
        window_sources_map = normalize_window_sources(window_sources)
        source_keys: set[str] = set(getattr(entry_fn, "_window_source_keys", ()))
        missing_sources = sorted(source_keys - window_sources_map.keys())
        if missing_sources:
            raise ValueError(f"Missing window_sources for Host window init keys: {missing_sources}")
        unused_sources = sorted(window_sources_map.keys() - source_keys)
        if unused_sources:
            raise ValueError(f"window_sources keys are not used by this program: {unused_sources}")
        return {key: window_sources_map[key] for key in source_keys}

    def _registered_fork_shm_layout_locked(
        self,
        compiled: DistributedCompiledProgram,
    ) -> dict[str, Any] | None:
        """Return *compiled*'s recorded FORK_SHM layout when live (caller holds ``_dispatch_submit_mu``)."""
        state = self._states.get(compiled)
        if state is None or state.get("_unregistering"):
            return None
        return cast(
            "dict[str, Any]",
            state.get("base_tensor_layout", state["base_tensor_frames"][0]),
        )

    def fork_shm_layout_signature(
        self,
        compiled: DistributedCompiledProgram,
    ) -> tuple[tuple[str, tuple[int, ...], torch.dtype], ...]:
        """Return the canonical sorted ``(name, shape, dtype)`` FORK_SHM scratch signature.

        If *compiled* is currently registered on this worker (and not awaiting
        unregister retry), the signature is computed directly from its recorded
        pre-fork layout without re-invoking the generated allocator. Otherwise,
        *compiled*'s orchestration entry is loaded and probed into a temporary dict.

        Args:
            compiled: Compiled distributed program to inspect.

        Returns:
            Sorted tuple of ``(buffer_name, shape, dtype)`` triples describing
            the program's pre-fork ``FORK_SHM`` scratch tensors, or ``()`` when
            it requires none.

        Raises:
            TypeError: A layout entry is not a ``torch.Tensor``.
        """
        with self._dispatch_submit_mu:
            layout = self._registered_fork_shm_layout_locked(compiled)
            if layout is not None:
                return _fork_shm_signature(layout)
        _, alloc_fn = _load_orch_entry(compiled.output_dir)
        if alloc_fn is None:
            return ()
        probe_tensors: dict[str, Any] = {}
        alloc_fn(probe_tensors)
        return _fork_shm_signature(probe_tensors)

    def is_fork_shm_layout_compatible(
        self,
        donor: DistributedCompiledProgram,
        candidate: DistributedCompiledProgram,
    ) -> bool:
        """Return whether *candidate* can reuse *donor*'s pre-fork ``FORK_SHM`` frames.

        A candidate with no ``FORK_SHM`` scratch tensors is always compatible.
        Otherwise *donor* must be registered on this worker (and not awaiting
        unregister retry) with an identical canonical layout signature.

        Args:
            donor: Registered donor program supplying pre-fork ``FORK_SHM`` frames.
            candidate: Program being checked for post-init registration or hot-swap.

        Returns:
            ``True`` when *candidate* can safely reuse *donor*'s frames, else ``False``.
        """
        candidate_sig = self.fork_shm_layout_signature(candidate)
        if not candidate_sig:
            return True
        with self._dispatch_submit_mu:
            donor_layout = self._registered_fork_shm_layout_locked(donor)
            if donor_layout is None:
                return False
            return candidate_sig == _fork_shm_signature(donor_layout)

    def _prepare_dynamic_base_tensors(
        self,
        alloc_fn: Any,
        reuse_base_tensors_from: DistributedCompiledProgram | None,
    ) -> tuple[tuple[dict[str, Any], ...], dict[str, Any]]:
        """Validate pre-fork FORK_SHM intermediate layout and inherit donor dispatch frames."""
        probe_tensors: dict[str, Any] = {}
        if alloc_fn is not None:
            alloc_fn(probe_tensors)
        if not probe_tensors:
            return tuple({} for _ in self._dispatch_frames), {}
        probe_sig = _fork_shm_signature(probe_tensors)
        if reuse_base_tensors_from is None:
            raise RuntimeError(
                "Post-init DistributedWorker.register_program cannot create new pre-fork FORK_SHM "
                f"intermediate tensors {sorted(probe_tensors)} without a compatible "
                "reuse_base_tensors_from program"
            )
        donor = self._states.get(reuse_base_tensors_from)
        if donor is None:
            raise RuntimeError(
                "Post-init DistributedWorker.register_program cannot reuse FORK_SHM layout from "
                "reuse_base_tensors_from because the donor program is not registered on this worker"
            )
        if donor.get("_unregistering"):
            raise RuntimeError(
                "Post-init DistributedWorker.register_program cannot reuse FORK_SHM layout from "
                "reuse_base_tensors_from because the donor program has an incomplete unregister"
            )
        donor_layout = cast(
            "dict[str, Any]",
            donor.get("base_tensor_layout", donor["base_tensor_frames"][0]),
        )
        donor_sig = _fork_shm_signature(donor_layout)
        if probe_sig == donor_sig:
            # Pre-fork FORK_SHM buffers live in the worker's two global _DispatchFrame
            # slots; probe_tensors are post-fork and must never reach dispatch. Aliasing
            # donor frames stays valid across dispatches and after donor unregistration
            # because _dispatch_submit_mu serializes frame reuse and the inherited
            # mappings outlive any single program entry.
            return cast("tuple[dict[str, Any], ...]", donor["base_tensor_frames"]), donor_layout
        diffs = "; ".join(_diff_fork_shm_signatures(donor_sig, probe_sig))
        raise RuntimeError(
            "Post-init DistributedWorker.register_program cannot reuse FORK_SHM layout from "
            f"reuse_base_tensors_from due to intermediate layout mismatch: {diffs}"
        )

    def _rollback_registered_handles(self, handles: Sequence[Any], primary_exc: BaseException) -> None:
        """Best-effort unregister for partially registered handles without dropping errors."""
        rollback_errors: list[BaseException] = []
        for handle in reversed(handles):
            try:
                self._w.unregister(handle)
            except BaseException as exc:  # noqa: BLE001 - preserve primary register failure
                rollback_errors.append(exc)
                logger.warning("Rollback unregister failed after register_program error: %s", exc)
        if rollback_errors:
            add_note: Any = getattr(primary_exc, "add_note", None)
            joined = "; ".join(repr(err) for err in rollback_errors)
            note = f"register_program rollback failed for {len(rollback_errors)} handle(s): {joined}"
            if callable(add_note):
                add_note(note)
            elif primary_exc.__context__ is None:
                primary_exc.__context__ = rollback_errors[0]

    def _register_program_callables(
        self,
        sub_worker_fns: dict[str, Any],
        chip_callables: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Register all sub-worker and chip callables atomically, rolling back on error."""
        registered_handles: list[Any] = []
        try:
            sub_ids: dict[str, Any] = {}
            for name, fn in sub_worker_fns.items():
                handle = self._w.register(fn, kind="sub")
                sub_ids[name] = handle
                registered_handles.append(handle)
            chip_cids: dict[str, Any] = {}
            for name, cc in chip_callables.items():
                if _disable_chip_pgo(name, self._disable_pgo_for):
                    handle = self._w.register(cc, disable_pgo=True)
                else:
                    handle = self._w.register(cc)
                chip_cids[name] = handle
                registered_handles.append(handle)
            return sub_ids, chip_cids
        except BaseException as exc:
            self._rollback_registered_handles(registered_handles, exc)
            raise

    def _register_program_locked(
        self,
        compiled: DistributedCompiledProgram,
        *,
        callbacks: dict[str, Callable[..., Any]] | None = None,
        window_sources: Mapping[str, Sequence[BinaryIO | torch.Tensor]] | None = None,
        reuse_base_tensors_from: DistributedCompiledProgram | None = None,
    ) -> None:
        self._require_open("register_program")
        if self._closing:
            raise RuntimeError("DistributedWorker.register_program() called while worker is closing")
        existing = self._states.get(compiled)
        if existing is not None:
            if existing.get("_unregistering"):
                raise RuntimeError(
                    "DistributedWorker.register_program() cannot re-register a program with an "
                    "incomplete unregister; retry unregister_program() first"
                )
            return

        self._check_compatible(compiled, self._compiled)
        chip_callables, prog_runtime, chip_sdma = _assemble_chip_callables(compiled)
        if prog_runtime != self._runtime_name:
            raise ValueError(
                f"DistributedWorker.register_program requires runtime {self._runtime_name!r}, "
                f"got {prog_runtime!r}"
            )

        entry_fn, alloc_fn = _load_orch_entry(compiled.output_dir)
        if _requires_sdma(entry_fn, chip_sdma) and not self._enable_sdma:
            raise ValueError(
                "DistributedWorker.register_program cannot register a program requiring enable_sdma=True "
                "on a worker initialized without SDMA"
            )

        bound_sources = self._validate_dynamic_window_sources(entry_fn, window_sources)
        loaded_subs = _load_sub_worker_fns(compiled.output_dir)
        sub_worker_fns = _bind_sub_workers(
            loaded_subs, callbacks, _load_required_callbacks(compiled.output_dir)
        )
        needed_sub = max(compiled._distributed_config.num_sub_workers, len(sub_worker_fns))
        if needed_sub > self._num_sub:
            raise ValueError(
                f"Program requires num_sub_workers={needed_sub}, exceeding worker capacity {self._num_sub}"
            )

        infos = compiled._get_metadata()[0]
        window_reqs = entry_window_requirements(entry_fn, infos)

        world_size = len(compiled._distributed_config.device_ids)
        base_tensor_frames, base_tensor_layout = self._prepare_dynamic_base_tensors(
            alloc_fn, reuse_base_tensors_from
        )
        sub_ids, chip_cids = self._register_program_callables(sub_worker_fns, chip_callables)

        program_index = self._next_persistent_index
        self._next_persistent_index += 1
        self._states[compiled] = {
            "window_requirements": window_reqs,
            "entry_fn": entry_fn,
            "window_sources": bound_sources,
            "base_tensor_frames": base_tensor_frames,
            "base_tensor_layout": base_tensor_layout,
            "param_infos": tuple(infos),
            "device_nums": world_size,
            "domain_prefix": f"p{program_index}:" if _uses_internal_domains(entry_fn) else "",
            "sub_ids": sub_ids,
            "chip_cids": chip_cids,
        }
        self._sync_dispatch_selection()

    def register_program(
        self,
        compiled: DistributedCompiledProgram,
        *,
        callbacks: dict[str, Callable[..., Any]] | None = None,
        window_sources: Mapping[str, Sequence[BinaryIO | torch.Tensor]] | None = None,
        reuse_base_tensors_from: DistributedCompiledProgram | None = None,
    ) -> None:
        """Dynamically register *compiled* onto an already-initialized DistributedWorker.

        Preserves all resident worker device allocations (e.g. weights, KV cache,
        state buffers) while broadcasting new chip/sub-worker callables to live child
        workers via ``simpler.Worker.register()``.
        """
        with self._dispatch_submit_mu:
            self._register_program_locked(
                compiled,
                callbacks=callbacks,
                window_sources=window_sources,
                reuse_base_tensors_from=reuse_base_tensors_from,
            )

    def _collect_program_domains(self, state: dict[str, Any], domain_prefix: str) -> list[Any]:
        """Collect retained internal domains scoped to *state* without touching external ones."""
        pending: list[Any] = list(state.get("pending_domain_releases", ()))
        seen_ids = {id(handle) for handle in pending}
        if not domain_prefix:
            return pending
        external_natives = {
            id(domain._native)
            for domain in (*self._external_domains.values(), *self._external_cleanup)
            if domain._native is not None
        }
        for domain_name, handle in self._w.live_domains.items():
            if (
                domain_name.startswith(domain_prefix)
                and not handle.released
                and id(handle) not in external_natives
                and id(handle) not in seen_ids
            ):
                pending.append(handle)
                seen_ids.add(id(handle))
        return pending

    def _unregister_program_locked(self, compiled: DistributedCompiledProgram) -> bool:
        self._require_open("unregister_program")
        if self._closing:
            raise RuntimeError("DistributedWorker.unregister_program() called while worker is closing")
        if compiled not in self._states:
            return False

        self._require_no_abandoned_frames()
        drain_error = self._drain_dispatch_handles()
        if drain_error is not None:
            raise drain_error
        self._require_no_abandoned_frames()

        state = self._states[compiled]
        state["_unregistering"] = True
        first_error: BaseException | None = None

        pending_domains = self._collect_program_domains(state, state.get("domain_prefix", ""))
        remaining_domains: list[Any] = []
        for handle in pending_domains:
            try:
                handle.release()
            except BaseException as exc:  # noqa: BLE001 - continue releasing remaining resources
                remaining_domains.append(handle)
                first_error = self._remember_close_error(first_error, exc)
        state["pending_domain_releases"] = remaining_domains

        for cid_map_key in ("chip_cids", "sub_ids"):
            cid_map = cast("dict[str, Any]", state[cid_map_key])
            for name, handle in list(cid_map.items()):
                try:
                    self._w.unregister(handle)
                except BaseException as exc:  # noqa: BLE001 - continue unregistering remaining handles
                    first_error = self._remember_close_error(first_error, exc)
                else:
                    del cid_map[name]

        if remaining_domains or state["chip_cids"] or state["sub_ids"]:
            if first_error is not None:
                raise first_error
            raise RuntimeError("DistributedWorker.unregister_program() failed to release all resources")

        domain_prefix = cast("str", state.get("domain_prefix", ""))
        self._states.pop(compiled)
        for info in state["param_infos"]:
            for frame in self._dispatch_frames:
                cache_key = (frame.slot_id, id(info))
                self._bound_host_views.pop(cache_key, None)
                self._validated_shards.pop(cache_key, None)
        if domain_prefix:
            self._ready_domain_prefixes.discard(domain_prefix)
        self._sync_dispatch_selection()
        return True

    def unregister_program(self, compiled: DistributedCompiledProgram) -> bool:
        """Unregister *compiled* from this live DistributedWorker and reclaim runtime slots.

        Drains pending dispatches (rejecting concurrent ``close()`` and abandoned
        native frames), releases retained persistent internal ``CommDomain`` handles
        scoped to this program's non-empty ``domain_prefix`` via ``self._w.live_domains``
        (falling back to ``self._w._live_domains`` when ``live_domains`` is absent;
        workers or mocks exposing neither skip prefix lookup here and rely on ``close()``),
        unregisters all chip/sub-worker handles from ``self._w``, and synchronously
        evicts the program's cached ``_bound_host_views`` and ``_validated_shards`` entries.

        On partial failure, unresolved domains and callable handles stay tracked in
        ``self._states[compiled]`` so retrying ``unregister_program(compiled)`` completes
        the remaining cleanup instead of returning ``False``.
        """
        with self._dispatch_submit_mu:
            return self._unregister_program_locked(compiled)

    def replace_program(
        self,
        old_compiled: DistributedCompiledProgram,
        new_compiled: DistributedCompiledProgram,
        *,
        callbacks: dict[str, Callable[..., Any]] | None = None,
        window_sources: Mapping[str, Sequence[BinaryIO | torch.Tensor]] | None = None,
        unregister_old: bool = False,
    ) -> None:
        """Register *new_compiled* reusing compatible pre-fork intermediate frames from *old_compiled*."""
        with self._dispatch_submit_mu:
            self._register_program_locked(
                new_compiled,
                callbacks=callbacks,
                window_sources=window_sources,
                reuse_base_tensors_from=old_compiled,
            )
            if unregister_old and old_compiled is not new_compiled:
                self._unregister_program_locked(old_compiled)

    def _domain_handles(self, domain: CommDomain) -> list[DistributedRunHandle]:
        with self._dispatch_cv:
            handles = [
                frame.handle
                for frame in self._dispatch_frames
                if frame.handle is not None and domain in frame.external_domains
            ]
        # A newer run can reuse an earlier slot.
        return sorted(handles, key=lambda handle: handle._dispatch_id)

    def create_comm_domain(
        self,
        *,
        members: Sequence[int],
        buffers: Sequence[DomainBufferSpec],
        memory_source: str = "device",
        workspace_engines: Sequence[str] = (),
        window_sources: Mapping[str, Sequence[BinaryIO | torch.Tensor]] | None = None,
        rdma_config: Any = None,
    ) -> CommDomain:
        """Create and synchronously initialize a retained, worker-owned communication domain.

        ``rdma_config`` overrides the prepared worker's RDMA resource settings
        for this domain. RDMA requires DEVICE memory and its own engine slot.
        """
        with self._dispatch_submit_mu:
            self._require_open("create_comm_domain")
            if self._closing:
                raise RuntimeError("cannot create a communication domain while worker is closing")
            error = self._drain_dispatch_handles()
            if error is not None:
                raise error
            return allocate_external_domain(
                self,
                members,
                buffers,
                memory_source,
                workspace_engines,
                window_sources,
                self._rdma_config if rdma_config is None else rdma_config,
            )

    def _init_external_domains(self) -> None:
        self._dispatch_submit_mu = threading.Lock()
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

    def _fence_domain_backing(self, native: Any) -> None:
        """Finish an accepted release held by Runs with no explicit window argument."""
        # Admission is serialized by the caller. Both local and MPI L2s can retain
        # windows even for a Host-only task. Stop at the actual free.
        with self._dispatch_cv:
            pending = sorted(self._active_dispatch_handles, key=lambda item: item._dispatch_id)
        for handle in pending:
            if native.freed:
                break
            try:
                handle.result()
            except Exception:
                # Terminal errors remain on the unrelated Run for its owner.
                if not handle.done:
                    raise

    def _release_external_domain(self, domain: CommDomain, *, unwinding: bool = False) -> None:
        with self._dispatch_submit_mu:
            if domain._state is DomainState.RELEASED:
                return
            domain._state = DomainState.CLOSING
            # Snapshot fully published handles while closing admission for this
            # domain. Unrelated submissions can use the other frame while we wait.
            handles = self._domain_handles(domain)

        first_error: BaseException | None = None
        for handle in handles:
            error = handle._drain_result(unwinding=unwinding)
            if error is not None:
                first_error = self._remember_close_error(first_error, error)

        with self._dispatch_submit_mu:
            # A concurrent release or close may have reclaimed the domain.
            # An unsettled frame still holds its windows.
            if self._external_domains.get(domain.ref) is domain and not self._domain_handles(domain):
                try:
                    domain._free()
                except Exception as exc:  # Preserve the first dispatch failure and allow a release retry.
                    first_error = self._remember_close_error(first_error, exc)
                else:
                    self._external_domains.pop(domain.ref)
        if first_error is not None:
            raise first_error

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

        *compiled* must be registered on this worker. As with :meth:`submit`,
        pass the full HOST signature or a :class:`TensorBinding` followed by all
        ordinary scalars in declaration order.

        All programs share the ring capacities set at initialization. Omit
        those fields in ``config`` or repeat the same values. Each dispatch
        can select its own diagnostics and Calendar PGO mode. On onboard L3,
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

        Simpler already registered the program during worker setup or
        :meth:`register_program`. This method wraps that registration in a
        callable handle with ``cid=0`` as a placeholder.

        Raises:
            RuntimeError: This DistributedWorker has been closed.
            ValueError: *compiled* is not one of the programs this worker was
                constructed from.
        """
        self._require_open("register")
        state = self._states.get(compiled)
        if state is None:
            raise ValueError(
                "DistributedWorker.register(compiled) requires a DistributedCompiledProgram "
                "registered when this worker was constructed."
            )
        if state.get("_unregistering"):
            raise RuntimeError(
                "DistributedWorker.register cannot wrap a program whose unregister failed; "
                "retry unregister_program() first."
            )
        # Avoid a hard cycle: distributed_runner imports from worker only
        # for RegistrationHandle; worker never imports from distributed_runner.
        from .worker import RegistrationHandle  # noqa: PLC0415

        # L3 doesn't have a per-callable cid; expose 0 as a placeholder.
        # __call__ delegates to self.run() which is the existing dispatch path.
        handle = RegistrationHandle(self, compiled, cid=0)
        self._handles.add(handle)
        return handle
