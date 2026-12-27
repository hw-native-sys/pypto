# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Borrowed-context sessions using the public Simpler Worker lifecycle.

Configuration and capability checks live beside the session that consumes them.
Process admission, registration caching and pending ownership belong to context.py;
Simpler owns execution, callable slots and native run resources.
"""

import importlib
import inspect
import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from pypto._target import _normalize_device_id
from pypto.runtime.runtime_pin import check_runtime_pin

from .arguments import SourcePool
from .capture import CaptureResources
from .owner import _OwnerThread


@dataclass(frozen=True)
class KernelConfig:
    """Immutable process configuration; no callable or per-call stream is stored."""

    platform: str
    runtime: str
    device_id: int
    aicpu_thread_num: int = 0
    enable_chip_swimlane: int | bool = 0
    enable_dep_gen: bool = False
    output_dir: str | Path | None = None
    # Ring arena sizing is fixed at initialization and reused by later calls.
    ring_task_window: int | Sequence[int] | None = None
    ring_heap: int | Sequence[int] | None = None
    ring_dep_pool: int | Sequence[int] | None = None

    workspace_budget_bytes: int | None = None
    enable_dump_args: int | bool | str = 0
    enable_pmu: int = 0
    enable_scope_stats: bool = False
    calendar_pgo_mode: int | str = 0

    def enabled_dfx_families(self) -> tuple[str, ...]:
        return tuple(
            name
            for name in (
                "enable_chip_swimlane",
                "enable_dump_args",
                "enable_pmu",
                "enable_dep_gen",
                "enable_scope_stats",
            )
            if getattr(self, name)
        )

    def any_dfx_enabled(self) -> bool:
        return bool(self.enabled_dfx_families())

    def _normalize_dfx(self) -> None:
        from pypto.runtime.runner import (  # noqa: PLC0415
            _normalize_dump_args_level,
            _normalize_swimlane_level,
        )

        object.__setattr__(
            self,
            "enable_chip_swimlane",
            _normalize_swimlane_level(self.enable_chip_swimlane, "enable_chip_swimlane"),
        )
        object.__setattr__(self, "enable_dump_args", _normalize_dump_args_level(self.enable_dump_args))
        if not isinstance(self.enable_pmu, int) or isinstance(self.enable_pmu, bool):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"enable_pmu must be an integer event type, got {self.enable_pmu!r}")
        if self.enable_pmu < 0:
            raise ValueError(f"enable_pmu must be nonnegative, got {self.enable_pmu!r}")
        if type(self.enable_scope_stats) is not bool:
            raise TypeError(f"enable_scope_stats must be bool, got {self.enable_scope_stats!r}")
        if type(self.enable_dep_gen) is not bool:
            raise TypeError(f"enable_dep_gen must be bool, got {self.enable_dep_gen!r}")

    def __post_init__(self) -> None:
        from pypto.runtime.runner import _normalize_calendar_pgo_mode  # noqa: PLC0415

        if (self.platform, self.runtime) not in (
            ("a2a3", "tensormap_and_ringbuffer"),
            ("a2a3", "host_build_graph"),
            ("a5", "host_build_graph"),
        ):
            raise ValueError(
                f"Kernel initialization supports a2a3 TMR/HBG and a5 HBG, got {self.platform}/{self.runtime}"
            )
        object.__setattr__(self, "calendar_pgo_mode", _normalize_calendar_pgo_mode(self.calendar_pgo_mode))
        self._normalize_dfx()
        if self.output_dir is not None:
            object.__setattr__(self, "output_dir", Path(self.output_dir).expanduser().resolve())
        if self.any_dfx_enabled() and self.output_dir is None:
            raise ValueError("Kernel DFX requires output_dir when any diagnostic family is enabled")
        object.__setattr__(self, "device_id", _normalize_device_id(self.device_id))
        if type(self.aicpu_thread_num) is not int or self.aicpu_thread_num not in (0, 2, 3, 4, 5):
            raise ValueError(f"Expected auto (0) or 2..5 AICPU threads, got {self.aicpu_thread_num!r}")
        # Legacy thread counts do not affect process Worker identity.
        object.__setattr__(self, "aicpu_thread_num", 0)
        if self.workspace_budget_bytes is not None and (
            type(self.workspace_budget_bytes) is not int or self.workspace_budget_bytes < 1024
        ):
            raise ValueError("workspace_budget_bytes must be an integer of at least 1024 bytes")
        for field in ("ring_task_window", "ring_heap", "ring_dep_pool"):
            value = getattr(self, field)
            if value is None:
                continue
            if type(value) is int:
                value = (value,) * 4
            else:
                value = tuple(value)
                if len(value) != 4:
                    raise ValueError(
                        f"{field} must be a scalar or exactly 4 per-ring values, got {len(value)}"
                    )
            if any(type(v) is not int or v <= 0 for v in value):
                raise ValueError(f"{field} entries must be positive ints, got {value}")
            object.__setattr__(self, field, value)


def _require_method(owner: Any, name: str, label: str) -> None:
    if not callable(getattr(owner, name, None)):
        raise NotImplementedError(f"Torch kernel runtime requires {label}.{name}")


def require_runtime() -> Any:
    """Preserve the shared pin guard, then check the installed framework interface.

    This checks interface availability, not device execution. Native identity is
    checked by check_runtime_pin under its existing missing/skip rules.
    """
    check_runtime_pin()
    simpler = importlib.import_module("simpler")
    interface = importlib.import_module("simpler.task_interface")
    workers = importlib.import_module("simpler.worker")
    worker = getattr(simpler, "Worker", None)
    _require_method(simpler, "WorkerSpec", "simpler")
    for name in (
        "init",
        "register",
        "unregister",
        "prepare_submission",
        "register_device_storage",
        "release_buffer",
        "close",
        "_close_framework",
        "flush_diagnostics",
    ):
        _require_method(worker, name, "Worker")
    for method, keyword in (
        ("init", "borrowed_context_generation"),
        ("init", "runtime_env"),
        ("prepare_submission", "caller_stream"),
        ("prepare_submission", "keepalive"),
    ):
        if keyword not in inspect.signature(getattr(worker, method)).parameters:
            raise NotImplementedError(f"Torch kernel runtime requires Worker.{method}(..., {keyword}=...)")
    if not hasattr(worker, "device_location") or not hasattr(getattr(workers, "RunHandle", None), "done"):
        raise NotImplementedError("Torch kernel runtime requires Worker.device_location and RunHandle.done")
    for name in ("native_handle", "safe_to_release", "done"):
        if not hasattr(getattr(workers, "PreparedSubmission", None), name):
            raise NotImplementedError(f"Torch kernel runtime requires PreparedSubmission.{name}")
    for owner, label, methods in (
        (getattr(workers, "PreparedSubmission", None), "PreparedSubmission", ("wait", "cancel")),
        (getattr(interface, "Buffer", None), "Buffer", ("wrap", "close")),
        (getattr(interface, "TaskArgs", None), "TaskArgs", ("add_tensor", "add_scalar")),
        (getattr(interface, "CallConfig", None), "CallConfig", ("validate",)),
        (getattr(interface, "RuntimeEnv", None), "RuntimeEnv", ("validate",)),
    ):
        for method in methods:
            _require_method(owner, method, label)
    if not callable(getattr(interface, "Tensor", None)):
        raise NotImplementedError("Torch kernel runtime requires Tensor views")
    return SimpleNamespace(
        Worker=worker,
        WorkerSpec=simpler.WorkerSpec,
        CallConfig=interface.CallConfig,
        RuntimeEnv=interface.RuntimeEnv,
        RunPreparationRefused=getattr(interface, "RunPreparationRefused", ()),
    )


def make_runtime_env(config: KernelConfig, factory: Any) -> Any:
    """Validate fixed ring capacities before claiming the process execution mode."""
    env = factory()
    for field in ("ring_task_window", "ring_heap", "ring_dep_pool"):
        value = getattr(config, field)
        if value is not None:
            setattr(env, field, list(value))
    env.validate()
    return env


def make_call_config(
    config: KernelConfig,
    factory: Any,
    *,
    output_prefix: str | Path | None = None,
) -> Any:
    """Build the per-submission diagnostics and Calendar settings."""
    cfg = factory()
    cfg.calendar_pgo_mode = config.calendar_pgo_mode
    cfg.enable_chip_swimlane = config.enable_chip_swimlane
    cfg.enable_dump_args = config.enable_dump_args
    cfg.enable_pmu = config.enable_pmu
    cfg.enable_dep_gen = config.enable_dep_gen
    cfg.enable_scope_stats = config.enable_scope_stats
    if output_prefix is None:
        output_prefix = config.output_dir
    if output_prefix is not None:
        cfg.output_prefix = str(output_prefix)
    cfg.validate()
    return cfg


@dataclass
class DeferredStream:
    """Keep the original Torch stream until its transferred calls are observed."""

    owner: Any
    resolve: Callable[[], int]
    caller_stream: int
    pending: bool = False


class _BorrowedWorkerSession:
    """Bind lifecycle operations to Torch's context on the owner thread.

    The wrapped object is a regular public simpler.Worker. This session only
    coordinates its borrowed context and lifetime with the framework.
    """

    def __init__(self, config: KernelConfig, state: Any) -> None:
        from pypto.torch.shutdown import install_shutdown  # noqa: PLC0415

        self._api = require_runtime()
        self._native = install_shutdown(state)
        self.sources = SourcePool(
            lambda buffer: self.worker.release_buffer(buffer),
            lambda storage, base, size: self._native.StorageLease(storage, base, size, self._device_id),
            self._register_storage if config.platform == "a2a3" else None,
        )
        self._context = self._native.borrow_context(config.device_id)
        self._device_id = config.device_id
        self._generation = state.generation
        # Only A2/A3 registers native storage owners for early retirement.
        # DFX needs per-call finalization, and older adapters cannot retain the original stream.
        self.defer_observation = (
            config.platform == "a2a3"
            and not config.any_dfx_enabled()
            and hasattr(self._native, "retain_stream")
        )
        self._streams: dict[int, DeferredStream] = {}
        self._observation_error: BaseException | None = None
        self.capture_anchors: dict[int, CaptureResources] = {}
        self.worker: Any = None
        self._dfx_run_seq = itertools.count(1)
        self._owner = _OwnerThread()

    def claim_observation(self, submission: Any, stream: Any, caller_stream: int) -> DeferredStream | None:
        # Keep a stable ticket for capture admission, backpressure and checked cleanup.
        # Worker.enqueue_kernel owns its ticket internally and returns no handle.
        if not hasattr(submission, "_claim_framework"):
            return None
        stream_id = stream.stream_id
        binding = self._streams.get(stream_id)
        if binding is None:
            if len(self._streams) >= 16:
                return None  # Extra streams keep per-call observation until the next drain.
            resolve = self._native.retain_stream(stream_id, self._device_id)
            binding = DeferredStream(stream, resolve, caller_stream)
        if binding.caller_stream != caller_stream or binding.resolve() != caller_stream:
            raise RuntimeError("Kernel original stream changed before enqueue")
        try:
            submission._claim_framework()
        except self._api.RunPreparationRefused:
            # STOP_ON_FAILURE is required only for early retirement. An unclaimed
            # ticket can still use Simpler's ordinary checked stream-pair wait.
            if submission._framework_claimed or self._native.check_call(stream_id, self._device_id):
                raise
            self.check_context()
            return None
        self._streams[stream_id] = binding
        return binding

    @property
    def has_pending_streams(self) -> bool:
        return bool(self._streams)

    def observe_streams(self) -> None:
        if not self._streams:
            return

        def observe() -> None:
            self._native.bind_context(self._context)
            # Admission is locked and all eager tickets have retired. A cancelled
            # queue entry alone has no device work to observe.
            for stream_id, binding in tuple(self._streams.items()):
                if binding.pending:
                    if binding.resolve() != binding.caller_stream:
                        raise RuntimeError("Kernel original stream changed before observation")
                    binding.owner.synchronize()
                del self._streams[stream_id]

        try:
            self._owner.call(observe)
        except BaseException as error:
            # Keep failed and unvisited streams for retry. Report the original
            # asynchronous failure even if the retry permits safe teardown.
            if self._observation_error is None:
                self._observation_error = error
            raise self._observation_error
        if self._observation_error is not None:
            raise self._observation_error

    def _register_storage(self, lease: Any, base: int, size: int) -> Any:
        # Only A2/A3 supports adoption. A refusal must not downgrade to an address-only source.
        owner = lease.native_owner(self._generation)
        return self.worker.register_device_storage(owner, address=base, nbytes=size)

    def next_dfx_output_dir(self, config: KernelConfig) -> Path | None:
        """Allocate a retained collector destination while the submission lock is held."""
        if not config.any_dfx_enabled():
            return None
        assert isinstance(config.output_dir, Path)  # Resolved by KernelConfig.
        run_dir = config.output_dir / f"run_{next(self._dfx_run_seq):06d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def check_context(self) -> None:
        if self._native.borrow_context(self._device_id) != self._context:
            raise RuntimeError("Kernel Worker belongs to a different borrowed context; use a fresh process")

    def on_owner_thread(self) -> bool:
        import threading  # noqa: PLC0415

        return threading.current_thread() is self._owner.thread

    def check_eager_admission(self) -> None:
        # A queued wait_event can join a second stream after Python classifies
        # the call. Check retained recording streams before eager finalization
        # can synchronize them. The submission lock protects the stream owners.
        for stream in {anchor.stream for anchor in self.capture_anchors.values()}:
            if self._native.recording_on_stream(stream):
                raise ValueError("Record PyPTO calls for one graph on a single NPU stream")

    def check_drain_stream(self, bound_stream: int) -> None:
        """A binding can close on a different stream, even before a graph has any PyPTO nodes."""
        from pypto.torch.interop import _load_torch_npu  # noqa: PLC0415

        current = _load_torch_npu().npu.current_stream(self._device_id)
        if self._native.check_call(current.stream_id, self._device_id) or self._native.recording_on_stream(
            bound_stream
        ):
            raise RuntimeError(
                "Cannot drain bound eager work during graph capture; retry close after capture"
            )

    def init(self, config: KernelConfig) -> None:
        self._owner.call(lambda: self._init(config))

    def _init(self, config: KernelConfig) -> None:
        self._native.bind_context(self._context)
        runtime_env = make_runtime_env(config, self._api.RuntimeEnv)
        options = {}
        if config.workspace_budget_bytes is not None:
            options["workspace_budget_bytes"] = config.workspace_budget_bytes
        self.worker = self._api.Worker(
            self._api.WorkerSpec(2, device_id=config.device_id),
            platform=config.platform,
            runtime=config.runtime,
            collect_across_runs=config.any_dfx_enabled(),
            **options,
        )
        self.worker.init(runtime_env=runtime_env, borrowed_context_generation=self._generation)

    def prepare(self, callable_: Any) -> Any:
        def register() -> Any:
            self._native.bind_context(self._context)
            return self.worker.register(callable_)

        return self._owner.call(register)

    @property
    def device_location(self) -> Any:
        return self.worker.device_location

    def synchronize_device(self) -> None:
        from pypto.torch.interop import _load_torch_npu  # noqa: PLC0415

        _load_torch_npu().npu.synchronize(self._device_id)

    def wait(self, ticket: Any) -> None:
        def retire() -> None:
            self._native.bind_context(self._context)
            ticket.wait()

        self._owner.call(retire)

    def close(self) -> BaseException | None:
        def finalize() -> BaseException | None:
            self._native.bind_context(self._context)
            self.sources.close()
            if self.worker is not None:
                # The framework-facing close receipt distinguishes a sticky
                # observation error from cleanup that is still unsafe to retire.
                return self.worker._close_framework()
            return None

        close_error = self._owner.call(finalize)
        self._owner.stop()
        return close_error


__all__ = ["_BorrowedWorkerSession"]
