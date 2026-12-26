# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""PyPTO distributed DSL — namespace ``pypto.language.distributed`` (alias ``pld``).

Provides cross-rank concepts that complement the single-device DSL in
``pypto.language``. Communication-domain metadata (``ir.CommDomainScopeStmt`` /
``ir.WindowBuffer``) is **inferred** by the ``MaterializeCommDomainScopes`` pass from
``pld.tensor.alloc_window_buffer`` calls in the host orchestrator and the
``device=`` kwarg on dispatch sites; users do not declare comm-domain scope
manually.

Package layout mirrors :mod:`pypto.language` (3-segment ``pld.<category>.<op>``
plus 2-segment unified-dispatch short form, just like ``pl``):

* :mod:`pypto.language.distributed.op` — parser-sentinel ops. Sub-namespaces:
  ``pld.system.*`` (:func:`world_size`, :func:`get_comm_ctx`, :func:`rank`,
  :func:`nranks`), ``pld.tensor.*`` (:func:`alloc_window_buffer`,
  :func:`window`, :func:`get`, :func:`put`, :func:`get_async`,
  :func:`put_async`), and ``pld.tile.*`` (:func:`remote_load`,
  :func:`remote_store`). Per-file split mirrors the C++ side
  (``src/ir/op/distributed/``).
* :mod:`pypto.language.distributed.typing` — DSL type wrappers
  (:class:`DistributedTensor`, :class:`CommCtx`).
* :class:`NotifyOp` / :class:`WaitCmp` / :class:`AtomicType` /
  :class:`ReduceOp` / :class:`CommEngine`
  — typed enum payloads of ``pld.system.notify`` / ``pld.system.wait`` /
  ``pld.tensor.put`` / ``pld.tensor.allreduce`` / ``pld.tensor.put_async``
  / ``get_async`` / ``pld.tensor.allgather``, re-exported here so users can write
  ``pld.NotifyOp.AtomicAdd`` / ``pld.WaitCmp.Ge`` /
  ``pld.AtomicType.Add`` / ``pld.ReduceOp.Sum`` /
  ``pld.CommEngine.URMA``, ``pld.CommEngine.CCU_SCHED`` and ``pld.CommEngine.CCU_MS``.
"""

from contextlib import AbstractContextManager

from pypto.language.typing import Scalar
from pypto.pypto_core.ir import (
    AsyncSubmitMode,
    AtomicType,
    CommEngine,
    NotifyOp,
    ReduceOp,
    UrmaCqePolicy,
    WaitCmp,
)

from .op import (
    alloc_window_buffer,
    get_comm_ctx,
    nranks,
    num_workers,
    rank,
    rank_idx,
    remote_load,
    remote_store,
    system,
    tensor,
    tile,
    window,
    world_size,
)
from .typing import CommCtx, DistributedTensor


def spmd(workers: int | list[int], *, deps: list[Scalar] | None = None) -> AbstractContextManager[Scalar]:
    """Submit one CHIP call to each worker in order from a HOST orchestrator.

    A positive integer selects workers from zero up to the given count.
    ``rank_idx()`` indexes the ordered list. CHIP scalars can use rank arithmetic
    and ``pl.read`` on read-only CPU inputs. An optional ``as tid`` captures
    completion of the entire group for use in later ``deps=`` arguments.
    """
    raise RuntimeError("pld.spmd() is only valid in a HOST orchestration DSL body")


__all__ = [
    "AsyncSubmitMode",
    "AtomicType",
    "UrmaCqePolicy",
    "CommCtx",
    "CommEngine",
    "DistributedTensor",
    "NotifyOp",
    "ReduceOp",
    "WaitCmp",
    "alloc_window_buffer",
    "get_comm_ctx",
    "nranks",
    "num_workers",
    "rank",
    "rank_idx",
    "remote_load",
    "remote_store",
    "spmd",
    "system",
    "tensor",
    "tile",
    "window",
    "world_size",
]
