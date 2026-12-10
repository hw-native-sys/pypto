# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""``make_tensor_arg`` used by generated distributed orchestration code.

The generated ``orchestration/host_orch.py`` builds simpler ``TaskArgs`` by
calling ``make_tensor_arg(orch._worker, tensors["<name>"])`` for every tensor
parameter. Current simpler deliberately separates this address-free wire
conversion from the direct-chip ``make_chip_tensor_arg`` helper.
This pypto-owned wrapper widens that conversion to also accept worker-resident
:class:`~pypto.runtime.DeviceTensor` handles (and already-built simpler
``Tensor`` values), so distributed programs can be invoked with
pre-uploaded device buffers — mirroring the L2 path in
:func:`pypto.runtime.runner._execute_compiled`.

Host ``torch.Tensor`` arguments are delegated to
``simpler_setup.torch_interop.make_tensor_arg(worker, tensor)``. Never route
this path through :mod:`pypto.runtime.task_interface`: its compatibility
``make_tensor_arg`` alias is chip-only and produces a ``ChipTensor``.

Who validates DeviceTensor liveness
-----------------------------------

**L3 (distributed): the runtime does, and this module must not.** Every
``orch.submit_next_level`` runs simpler's ``_child_prov_check_dispatch_locked``,
which looks each device argument's ``CanonicalIdentity`` up in the owner's
allocation table, requires ``owner_worker_id`` to equal the dispatch target,
requires the wire descriptor to equal the registered one field-for-field, and
holds ``_child_prov_lock`` across the native submit. That check is strictly
stronger than anything reachable from here: identity keying rejects the
pointer-reuse (ABA) case that an address-keyed check cannot see, and holding the
lock through the submit makes authorization and dispatch one transaction. A
check *here* would re-derive a weaker answer and then release its evidence
before the submit it was meant to protect.

**L2 (direct chip): nothing else does, so this module still checks.** simpler's
``_submit_l2_locked`` only records touched identities (which serves
``release_buffer``, not argument liveness) and materializes the args through
``ImportRegistry``, whose map-once cache is not invalidated by ``Worker.free``.
Until the runtime grows an L2 equivalent of the L3 guard, this wrapper is the
only thing standing between a freed ``DeviceTensor`` and a use-after-free, so
the owner check below runs on every L2 conversion.
"""

import weakref
from collections.abc import Sequence
from functools import cache
from typing import Any, cast

_PYPTO_OWNER_REF_ATTR = "_pypto_tensor_owner_ref"

# The address-free wire ``Tensor`` a DeviceTensor maps to is a pure function of
# its (retained Buffer, shape, dtype) — all immutable on the frozen handle — so
# it is memoized on the handle itself and dies with it: no table to grow, no
# eviction policy, and no key. Keying a dict on the DeviceTensor would be wrong:
# ``buffer`` is declared ``compare=False, hash=False``, so a handle freed at some
# address and a fresh one that reuses that address hash and compare equal (the
# ABA case) and would share one cache entry.
#
# Generated ``host_orch`` converts every tensor parameter once per rank per
# dispatch (DP8 decode: ~142 tensors x 8 ranks), so rebuilding an identical
# descriptor each time was pure host-side dispatch latency.
_WIRE_TENSOR_ATTR = "_pypto_wire_tensor"


def bind_tensor_arg_owner(worker: Any, owner: Any) -> None:
    """Bind a raw simpler Worker to its weak PyPTO owner.

    L2 dispatch reaches this module with the raw simpler Worker, while
    DeviceTensor liveness is tracked by the public PyPTO Worker. This weak
    backlink lets the L2 conversion consult the authoritative PyPTO Buffer
    registry without introducing a reference cycle.

    An L3 Worker's own dispatch path validates device arguments, so the binding
    is not consulted there. The distributed runner installs it regardless
    because :func:`_validates_liveness_at_submit` fails closed: a Worker whose
    level cannot be read falls back to checking, and the check must then find a
    binding rather than reject a legitimate dispatch.
    """
    setattr(worker, _PYPTO_OWNER_REF_ATTR, weakref.ref(owner))
    owner._tensor_arg_worker = worker


def _validates_liveness_at_submit(worker: Any) -> bool:
    """Whether *worker*'s own dispatch path re-checks device-argument liveness.

    True for every hierarchical (L3+) Worker: its ``submit_next_level`` runs the
    runtime's identity-keyed provenance guard. False for a direct-chip L2 Worker,
    whose ``_submit_l2_locked`` has no equivalent — see the module docstring.
    An unrecognizable worker is treated as unguarded, so a missing or surprising
    ``level`` fails closed into checking rather than silently skipping.
    """
    level = getattr(worker, "level", None)
    return isinstance(level, int) and level > 2


def _require_device_tensor_owner(worker: Any, arg: Any) -> None:
    """Require *arg* to be a live DeviceTensor owned by *worker*'s PyPTO wrapper."""
    worker_dict: dict[str, Any] | None = getattr(worker, "__dict__", None)
    owner_ref = worker_dict.get(_PYPTO_OWNER_REF_ATTR) if isinstance(worker_dict, dict) else None
    if not isinstance(owner_ref, weakref.ReferenceType):
        raise TypeError(
            "DeviceTensor dispatch requires the owning PyPTO Worker; a one-shot or raw simpler "
            "Worker cannot prove that the retained Buffer is live. Dispatch through the same "
            "PyPTO Worker that allocated the tensor."
        )
    owner = cast(Any, owner_ref())
    if owner is None:
        raise ValueError("DeviceTensor's owning PyPTO Worker no longer exists.")
    if getattr(owner, "_tensor_arg_worker", None) is not worker:
        raise ValueError(
            "DeviceTensor dispatch received a stale simpler Worker backend; use the owning PyPTO "
            "Worker's current initialized backend."
        )
    owner._require_owned_resident_tensor(arg, "Tensor argument")


@cache
def _modules() -> tuple[Any, Any, Any]:
    """Import and cache runtime modules on first ``make_tensor_arg`` call.

    The imports stay inside this function so importing pypto never requires
    simpler (only available in the runtime environment). ``functools.cache``
    runs the body once — instead of on every call — which matters because the
    generated ``host_orch`` calls ``make_tensor_arg`` once per tensor per rank
    (~90 tensors × world_size), where per-call ``from ... import`` was pure
    overhead on the host dispatch loop.

    Only the *module objects* are cached; individual symbols are resolved via
    attribute access on every call. This keeps the helper responsive to test
    monkeypatches while still paying the import cost only once.

    Returns:
        ``(task_interface, device_tensor, torch_interop)`` module objects.
    """
    from simpler_setup import torch_interop  # noqa: PLC0415

    from . import device_tensor, task_interface  # noqa: PLC0415

    return task_interface, device_tensor, torch_interop


def make_tensor_arg(worker: Any, arg: Any) -> Any:
    """Convert an orchestration tensor argument into a simpler ``Tensor``.

    Args:
        worker: The raw simpler Worker performing dispatch. Host tensors use it
            directly for simpler's worker-aware conversion; a DeviceTensor
            dispatched by an L2 Worker additionally requires it to be bound to
            the live PyPTO Worker that allocated the Buffer.
        arg: One of:
            - ``torch.Tensor``: a CPU-contiguous host tensor (delegated to
              simpler's worker-aware wire helper).
            - :class:`~pypto.runtime.DeviceTensor`: a worker-resident buffer
              whose retained ``Buffer`` yields an address-free wire ``Tensor``
              (memory is caller-managed). The descriptor is built once per
              handle and reused.
            - :class:`~pypto.runtime.RemoteDeviceTensor`: a prepared L3 view
              retaining its domain's address-free Device Buffer identity.
            - simpler ``Tensor``: returned as-is, preserving its HOST or DEVICE
              address space. The caller retains its backing through completion.

    Returns:
        A simpler ``Tensor`` ready to add to ``TaskArgs``.
    """
    task_interface, device_tensor, torch_interop = _modules()

    if isinstance(arg, task_interface.Tensor):
        return arg
    if isinstance(arg, (device_tensor.RemoteDeviceTensor, device_tensor.MpiDeviceTensor)):
        if not _validates_liveness_at_submit(worker):
            raise TypeError(f"{type(arg).__name__} requires an L3 DistributedWorker")
        dtype = torch_interop.torch_dtype_to_datatype(arg.dtype)
        return arg.buffer.tensor(
            shapes=arg.shape, dtype=dtype, byte_offset=arg.byte_offset, strides=arg.strides
        )
    if isinstance(arg, device_tensor.DeviceTensor):
        if arg.buffer is None:
            raise TypeError(
                "A raw-pointer DeviceTensor cannot cross the public Worker.run wire ABI; "
                "allocate it with Worker.alloc_tensor() so it retains its simpler Buffer."
            )
        # Ahead of the memo, not inside it: an L2 caller must be re-checked on
        # every dispatch, and a cached descriptor is exactly as stale as the
        # handle it was built from.
        if not _validates_liveness_at_submit(worker):
            _require_device_tensor_owner(worker, arg)
        cached = arg.__dict__.get(_WIRE_TENSOR_ATTR)
        if cached is not None:
            return cached
        try:
            dtype = task_interface.torch_dtype_to_datatype(arg.dtype)
        except KeyError as e:
            raise ValueError(f"Unsupported DeviceTensor dtype: {arg.dtype}") from e
        strided = arg.strides != device_tensor._validate_strides(arg.shape, None)
        wire = (
            arg.buffer.tensor(shapes=arg.shape, dtype=dtype, byte_offset=arg.byte_offset, strides=arg.strides)
            if strided
            else (
                arg.buffer.tensor(shapes=arg.shape, dtype=dtype, byte_offset=arg.byte_offset)
                if arg.byte_offset
                else arg.buffer.tensor(shapes=arg.shape, dtype=dtype)
            )
        )
        object.__setattr__(arg, _WIRE_TENSOR_ATTR, wire)
        return wire
    return torch_interop.make_tensor_arg(worker, arg)


def check_window_capacity(*, name: str, shapes: Sequence[int], element_bytes: int, slot_nbytes: int) -> None:
    """Validate a dense window view when its declaration executes on the host.

    Args:
        name: Backing window slot name for diagnostics.
        shapes: Window dimensions in elements.
        element_bytes: Size of one element in bytes.
        slot_nbytes: Logical allocation size, excluding alignment padding.

    Raises:
        ValueError: A dimension is non-positive or the view exceeds the slot.
    """
    # Python integers cannot overflow when symbolic dimensions become concrete.
    elements = 1
    for dim in shapes:
        if int(dim) <= 0:
            raise ValueError(f"window view '{name}' has a non-positive dimension: {int(dim)}")
        elements *= int(dim)
    nbytes = elements * int(element_bytes)
    slot_bytes = int(slot_nbytes)
    if nbytes > slot_bytes:
        raise ValueError(
            f"window view '{name}' of {nbytes} bytes exceeds its backing window slot of {slot_bytes} bytes"
        )
