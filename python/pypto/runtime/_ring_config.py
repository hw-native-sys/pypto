# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Fixed ring capacities shared by one-shot and reusable workers."""

from dataclasses import replace
from typing import TYPE_CHECKING, overload

from .runtime_pin import check_runtime_pin

if TYPE_CHECKING:
    from simpler.task_interface import RuntimeEnv

    from .runner import RunConfig


# Mirrors RUNTIME_ENV_RING_COUNT in Simpler's task_interface/call_config.h.
RING_DEPTH = 4
RING_FIELDS = ("ring_task_window", "ring_heap", "ring_dep_pool")


@overload
def snapshot(config: None) -> None: ...


@overload
def snapshot(config: "RunConfig") -> "RunConfig": ...


def snapshot(config: "RunConfig | None") -> "RunConfig | None":
    """Detach worker capacities from the caller's mutable RunConfig and lists."""
    # RunConfig.__post_init__ validates and copies each per-ring sequence.
    return replace(config) if config is not None else None


def build_runtime_env(config: "RunConfig | None") -> "RuntimeEnv | None":
    """Construct Simpler's fixed ring capacities only when explicitly configured."""
    if config is None or all(getattr(config, name) is None for name in RING_FIELDS):
        return None
    check_runtime_pin()
    from simpler.task_interface import RuntimeEnv  # noqa: PLC0415

    return RuntimeEnv(
        ring_task_window=config.ring_task_window if config.ring_task_window is not None else 0,
        ring_heap=config.ring_heap if config.ring_heap is not None else 0,
        ring_dep_pool=config.ring_dep_pool if config.ring_dep_pool is not None else 0,
    )


def _ring_values(value: int | list[int] | tuple[int, ...] | None) -> tuple[int, ...]:
    if value is None:
        return (0,) * RING_DEPTH
    return (value,) * RING_DEPTH if isinstance(value, int) else tuple(value)


def check_compatible(initial: "RunConfig | None", requested: "RunConfig | None") -> None:
    """Omitted fields inherit worker settings. Explicit fields must match."""
    if requested is None:
        return
    for name in RING_FIELDS:
        value = getattr(requested, name)
        if value is None:
            continue
        expected = _ring_values(getattr(initial, name, None))
        actual = _ring_values(value)
        if actual != expected:
            raise ValueError(
                f"{name} is fixed at worker initialization. Expected {expected}, got {actual}. "
                "Create a new worker to change its capacity."
            )


def check_l3_compatible(initial: "RunConfig | None", requested: "RunConfig | None") -> None:
    """Check both the CHIP capacities and the L3 Worker's separate HOST heap."""
    check_compatible(initial, requested)
    if requested is None or requested.l3_heap_ring_size is None:
        return
    # Zero explicitly disables the HOST heap. Keep it distinct from an unset size.
    expected = initial.l3_heap_ring_size if initial is not None else None
    if requested.l3_heap_ring_size != expected:
        raise ValueError(
            f"l3_heap_ring_size is fixed at worker initialization. Expected {expected}, "
            f"got {requested.l3_heap_ring_size}. Create a new worker to change its capacity."
        )


def capture_overrides(  # noqa: PLR0913
    *,
    platform: str,
    device_id: int,
    runtime: str,
    require_sdma: bool,
    level: int = 2,
    config: "RunConfig | None" = None,
) -> dict[str, int | list[int] | tuple[int, ...] | None]:
    """Use the timing pass's worker capacities in the separate dependency process."""
    from .worker import ChipWorker  # noqa: PLC0415

    active = ChipWorker.current(
        level=level, platform=platform, device_id=device_id, runtime=runtime, require_sdma=require_sdma
    )
    if active is not None:
        check_compatible(active._config, config)
        config = active._config
    return {name: getattr(config, name, None) for name in RING_FIELDS}
