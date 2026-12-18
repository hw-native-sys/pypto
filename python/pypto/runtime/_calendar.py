# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Select A5 HBG Calendar plans from each invocation's scheduling inputs."""

from collections.abc import Iterable, Sequence
from hashlib import blake2b
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from simpler.task_interface import TaskArgs


def outer_calendar_hash(seed: int, shapes: Iterable[Sequence[int]], scalars: Iterable[int]) -> int:
    """Separate variable schedules while allowing reuse across buffer addresses.

    The same registered callable can change its loop bounds, branches and Graph
    positions. Simpler shares plans across all PGO modes, even with training off.
    Use ordered shapes and scalar wire bits, retaining tensor boundaries.
    """
    signature = (seed, tuple(tuple(shape) for shape in shapes), tuple(scalars))
    digest = blake2b(repr(signature).encode("ascii"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def uses_calendar(platform: str, runtime: str) -> bool:
    return platform in ("a5", "a5sim") and runtime == "host_build_graph"


def tensor_layouts(
    tensors: Iterable[tuple[object, int, Sequence[int], Sequence[int]]],
) -> Iterable[Sequence[int]]:
    """Keep alias groups and relative offsets without keying on an allocation."""
    first: dict[object, tuple[int, int]] = {}
    for index, (identity, offset, shape, strides) in enumerate(tensors):
        slot, origin = first.setdefault(identity, (index, offset))
        yield (slot, offset - origin, len(shape), *shape, *strides)


def task_calendar_hash(seed: int, args: "TaskArgs") -> int:
    """Include the actual chip arguments, not the enclosing HOST arguments."""
    tensors = (args.tensor(i) for i in range(args.tensor_count()))
    return outer_calendar_hash(
        seed,
        tensor_layouts((t.buffer.identity, t.byte_offset, t.shapes, t.strides) for t in tensors),
        (args.scalar(i) for i in range(args.scalar_count())),
    )
