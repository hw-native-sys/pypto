# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Reuse descriptors for explicitly declared static rank orchestration."""

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, TypeVar, cast

import torch

from .device_tensor import DeviceTensor, StackedDeviceTensor

_Entry = TypeVar("_Entry", bound=Callable[..., Any])
_CACHE_SIZE = 4


def static_rank_orchestration(entry: _Entry) -> _Entry:
    """Opt a Host entry into descriptor replay for persistent dispatch.

    The entry must issue one independent PyPTO chip submission per rank, in
    rank order. Its only other effects may be stable domain requests through
    the supplied provider and retaining objects in the dispatch keepalive.
    Task descriptors must depend only on the bound tensor identities and
    metadata. The entry must ignore the task handles returned by submission.
    """
    setattr(entry, "_pypto_static_rank_orchestration", True)
    return entry


def _tensor_key(value: Any) -> tuple[Any, ...]:
    if type(value) in (DeviceTensor, StackedDeviceTensor):
        return (id(value),)
    if type(value) is torch.Tensor and value.layout == torch.strided and value.is_shared():
        return (
            id(value),
            value.data_ptr(),
            value.untyped_storage()._cdata,
            value.shape,
            value.stride(),
            value.dtype,
        )
    raise TypeError("Unsupported static rank binding")


def _capture_binding(value: Any) -> tuple[tuple[Any, ...], Any]:
    if type(value) is list or type(value) is tuple:
        # Generated CommDomain frames bind one ordering tensor per rank. Save
        # a tuple of the original elements so later list edits cannot drop them.
        tensors = tuple(cast(Sequence[Any], value))
        return tuple(map(_tensor_key, tensors)), tensors
    return _tensor_key(value), value


@dataclass
class _Capture:
    orch: Any
    config: Any
    ranks: list[tuple[int, Any, Any]] = field(default_factory=list[tuple[int, Any, Any]])
    domains: dict[str, tuple[dict[str, Any], Any]] = field(
        default_factory=dict[str, tuple[dict[str, Any], Any]]
    )
    eligible: bool = True


@dataclass(frozen=True)
class _PreparedRun:
    ranks: tuple[tuple[int, Any, Any], ...]
    domains: tuple[tuple[dict[str, Any], Any], ...]
    keepalive: tuple[Any, ...]


_capture: ContextVar[_Capture | None] = ContextVar("static_rank_capture", default=None)


def record_chip_task(orch: Any, callable_id: Any, args: Any, config: Any, rank: int) -> None:
    """Record a task accepted by the ordinary Simpler submit path."""
    capture = _capture.get()
    if capture is None or not capture.eligible:
        return
    if capture.orch is not orch or capture.config is not config or rank != len(capture.ranks):
        capture.eligible = False
        return
    # Keep a native copy, independent of the mutable builder's lifetime.
    snapshot = args.snapshot_for_replay()
    if snapshot is None:
        capture.eligible = False
        return
    capture.ranks.append((rank, callable_id, snapshot))


class PreparedDecode:
    """One bounded cache per opted-in program on a persistent Worker."""

    def __init__(self) -> None:
        self._entries: OrderedDict[tuple[Any, ...], _PreparedRun] = OrderedDict()

    def clear(self) -> None:
        self._entries.clear()

    def submit(  # noqa: PLR0913 -- stable binding, descriptor replay and ordinary entry callback.
        self,
        orch: Any,
        config: Any,
        tensors: Mapping[str, Any],
        keepalive: list[Any],
        *,
        world_size: int,
        live_domains: Callable[[], Mapping[str, Any]],
        domain_prefix: str,
        provider: Callable[..., Any],
        entry: Callable[[Callable[..., Any]], None],
    ) -> None:
        try:
            bindings = {name: _capture_binding(value) for name, value in tensors.items()}
        except TypeError:
            entry(provider)
            return

        key = tuple((name, binding[0]) for name, binding in bindings.items())
        cached = self._entries.get(key)
        if cached is not None:
            if self._replay(cached, orch, config, provider, live_domains, domain_prefix):
                self._entries.move_to_end(key)
                keepalive.extend(cached.keepalive)
                return
            del self._entries[key]

        capture = _Capture(orch, config)

        def record_domain(**kwargs: Any) -> Any:
            lease = provider(**kwargs)
            capture.domains[str(kwargs["name"])] = (
                {**kwargs, "workers": tuple(kwargs["workers"]), "buffers": tuple(kwargs.get("buffers", ()))},
                lease.handle,
            )
            return lease

        start = len(keepalive)
        mark = _capture.set(capture)
        try:
            entry(record_domain)
        finally:
            _capture.reset(mark)
        if capture.eligible and len(capture.ranks) == world_size:
            if len(self._entries) == _CACHE_SIZE:
                self._entries.popitem(last=False)
            roots = tuple(root for _, root in bindings.values())
            self._entries[key] = _PreparedRun(
                tuple(capture.ranks), tuple(capture.domains.values()), (*roots, *keepalive[start:])
            )

    @staticmethod
    def _replay(  # noqa: PLR0913 -- current submission context and domain admission.
        cached: _PreparedRun,
        orch: Any,
        config: Any,
        provider: Callable[..., Any],
        live_domains: Callable[[], Mapping[str, Any]],
        domain_prefix: str,
    ) -> bool:
        if cached.domains:
            current = live_domains()
            if any(
                current.get(f"{domain_prefix}:{kwargs['name']}") is not handle
                for kwargs, handle in cached.domains
            ):
                return False
            # Re-enroll the windows in this run's completion fence, even when
            # the physical allocations and the argument descriptors match.
            for kwargs, handle in cached.domains:
                if provider(**kwargs).handle is not handle:
                    return False
        for rank, callable_id, args in cached.ranks:
            orch.submit_next_level(callable_id, args, config, worker=rank)
        return True


def load(entry: Callable[..., Any], param_infos: Sequence[Any]) -> PreparedDecode | None:
    if getattr(entry, "_pypto_static_rank_orchestration", False) is True and all(
        info.shape is not None for info in param_infos
    ):
        from simpler.task_interface import TaskArgs  # noqa: PLC0415

        if callable(getattr(TaskArgs, "snapshot_for_replay", None)):
            return PreparedDecode()
    return None
