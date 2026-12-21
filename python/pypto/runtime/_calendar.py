# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Calendar bucket validation and registration policy for A5 HBG."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from simpler.task_interface import ChipCallable


def validate_outer_calendar_hash(value: object) -> int:
    """Validate a caller-selected bucket without importing the optional runtime."""
    if type(value) is not int:
        raise TypeError(f"outer_calendar_hash must be an integer, got {value!r}")
    if not 0 <= value < 1 << 64:
        raise ValueError(f"outer_calendar_hash must fit uint64, got {value!r}")
    return value


def uses_calendar(platform: str, runtime: str) -> bool:
    return platform in ("a5", "a5sim") and runtime == "host_build_graph"


def for_export(chip: "ChipCallable", platform: str, runtime: str, reads_host_tensor: bool) -> "ChipCallable":
    """Apply the same policy as Worker.register(disable_pgo=True) before export.

    The caller registers this artifact on an external Worker. Preserve the
    per-callable flag in its serialized bytes, including for named CHIP exports.
    """
    if reads_host_tensor and uses_calendar(platform, runtime):
        return chip._with_calendar_pgo_disabled()
    return chip
