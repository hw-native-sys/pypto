# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Encode L3 argument pools and resolve external windows inside the active run."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Any, cast

from pypto.ir.param_info import _DATATYPE_TO_CTYPE, ParamInfo

from .comm_domain import CommDomain, DomainTensor

if TYPE_CHECKING:
    from simpler.comm_domain import CommDomainRef
    from simpler.task_interface import TaskArgs

    from .distributed_runner import DistributedWorker


def _uint64(value: int) -> int:
    if type(value) is not int or not 0 <= value < 1 << 64:
        raise ValueError("expected an unsigned 64-bit domain reference field")
    return value


def encode_domain_ref(ref: "CommDomainRef") -> tuple[int, int, int]:
    if len(ref.owner_instance_id) != 8:
        raise ValueError("expected an eight-byte domain owner")
    return int.from_bytes(ref.owner_instance_id, "little"), _uint64(ref.domain_id), _uint64(ref.generation)


def decode_domain_ref(args: "TaskArgs", offset: int) -> "CommDomainRef":
    from simpler.comm_domain import CommDomainRef  # noqa: PLC0415

    return CommDomainRef(
        args.scalar(offset).to_bytes(8, "little"), args.scalar(offset + 1), args.scalar(offset + 2)
    )


WindowRequirement = tuple[bool, tuple[int, ...], str | None]


def entry_window_requirements(entry: Any, params: Sequence["ParamInfo"]) -> dict[int, WindowRequirement]:
    """Check the generated entry's window indices against its public parameter metadata."""
    requirements: dict[int, WindowRequirement] = cast(dict[str, Any], vars(entry)).get(
        "_window_requirements", {}
    )
    if set(requirements) != {i for i, info in enumerate(params) if info.is_distributed}:
        raise ValueError("External window parameters disagree with the generated HOST entry")
    return requirements


def validate_window_use(
    owner: CommDomain, name: str, members: Sequence[int], requirement: WindowRequirement, world_size: int
) -> None:
    all_workers, workers, engine = requirement
    for rank in range(world_size) if all_workers else workers:
        if rank not in members:
            raise ValueError(f"window {name!r}: target worker {rank} is not a domain member")
    if engine == "mapped":
        if "urma" in owner._engines or "rdma" in owner._engines:
            raise ValueError(f"window {name!r} requires mapped peers")
        if owner._memory_source == "host" and owner._worker._compiled.platform == "a2a3":
            engine = "sdma"
    if engine in ("urma", "sdma", "rdma") and engine not in owner._engines:
        raise ValueError(f"window {name!r} requires {engine} workspace")
    if engine == "rdma" and (owner._memory_source != "device" or owner._engines != ("rdma",)):
        raise ValueError(f"window {name!r} requires an RDMA-only DEVICE domain")


def _typed_scalar(info: ParamInfo, value: Any) -> Any:
    """Preserve the declared width when Simpler encodes a Python number."""
    ctype = _DATATYPE_TO_CTYPE.get(str(info.dtype))
    if ctype is not None and isinstance(value, (int, float)):
        return ctype(value)
    return value


def _window_owner(
    info: ParamInfo,
    value: Any,
    worker: "DistributedWorker | None",
    requirements: dict[int, WindowRequirement] | None,
    index: int,
) -> CommDomain:
    if not isinstance(value, DomainTensor):
        raise TypeError(f"parameter {info.name!r} requires DomainTensor, received {type(value).__name__}")
    owner = value._owner
    owner._require_live()
    if worker is None or owner._worker is not worker or worker._external_domains.get(owner.ref) is not owner:
        raise ValueError(f"parameter {info.name!r} belongs to a different worker")
    if (
        type(value.buffer_index) is not int
        or not 0 <= value.buffer_index < len(owner.buffers)
        or owner._views[owner.buffers[value.buffer_index].name] is not value
    ):
        raise ValueError(f"parameter {info.name!r} has an invalid buffer_index or owner")
    if (value.shape, value.dtype, value.layout) != (info.shape, info.dtype, info.layout):
        raise ValueError(f"parameter {info.name!r} requires {info.shape} {info.dtype} {info.layout}")
    assert requirements is not None
    validate_window_use(owner, info.name, owner.members, requirements[index], len(worker.dc.device_ids))
    return owner


def pack_entry_args(
    params: Sequence[ParamInfo],
    args: Sequence[Any],
    worker: "DistributedWorker | None" = None,
    requirements: dict[int, WindowRequirement] | None = None,
    *,
    bind_tensor: Callable[[ParamInfo, Any], Any] | None = None,
) -> tuple["TaskArgs", tuple[CommDomain, ...]]:
    """Pack the two positional pools consumed by the generated HOST prologue."""
    from simpler.task_interface import TaskArgs, TensorArgType  # noqa: PLC0415

    from pypto.pypto_core.ir import ParamDirection  # noqa: PLC0415

    entry_args = TaskArgs()
    # Simpler requires every tensor before any scalar. Arrays occupy consecutive
    # slots in logical shard order, regardless of the owning device IDs.
    for info, value in zip(params, args, strict=True):
        if info.is_distributed:
            continue
        if isinstance(value, DomainTensor):
            raise TypeError(f"Parameter {info.name!r} does not accept a DomainTensor")
        if info.shape is None:
            continue
        bound = value if bind_tensor is None else bind_tensor(info, value)
        tag = TensorArgType.INPUT
        if info.direction == ParamDirection.Out:
            tag = TensorArgType.OUTPUT_EXISTING
        elif info.direction == ParamDirection.InOut:
            tag = TensorArgType.INOUT
        if info.array_extent is None:
            entry_args.add_tensor(bound, tag)
        else:
            for element in bound:
                entry_args.add_tensor(element, tag)

    contexts: list[int] = []
    owners: dict[CommDomainRef, CommDomain] = {}
    for i, (info, value) in enumerate(zip(params, args, strict=True)):
        if info.is_distributed:
            owner = _window_owner(info, value, worker, requirements, i)
            entry_args.add_scalar(value.buffer_index)
            contexts.extend(encode_domain_ref(owner.ref))
            owners[owner.ref] = owner
        elif info.shape is None:
            entry_args.add_scalar(_typed_scalar(info, value))
    for scalar in contexts:
        entry_args.add_scalar(scalar)
    return entry_args, tuple(owners.values())


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class TensorBinding:
    """Reusable tensor arguments created by ``DistributedWorker.bind_tensors``.

    The caller owns the binding and keeps the worker, program and storage
    valid. Each dispatch retains the binding until its handle retires.
    """

    _keepalive: tuple[Any, ...]
    _domains: tuple[CommDomain, ...]
    _entry_args: "TaskArgs"
    _scalar_template: tuple[int, ...]
    _scalar_slots: tuple[tuple[int, ParamInfo], ...]

    def _apply(self, scalars: tuple[Any, ...]) -> "TaskArgs":
        if not self._scalar_slots:
            return self._entry_args._copy_for_submit()

        from simpler.task_interface import scalar_to_uint64  # noqa: PLC0415

        # Simpler replaces the entire vector, including window indices and
        # the context suffix. Only the ordinary scalars vary between calls.
        values = list(self._scalar_template)
        for (index, info), value in zip(self._scalar_slots, scalars, strict=True):
            values[index] = scalar_to_uint64(_typed_scalar(info, value))
        return self._entry_args._with_scalar_values(values)


@cache
def _nz_carrier_dtypes(bits: int) -> tuple[int, ...]:
    """Unmapped NZ elements use the same storage width as their resident carriers."""
    from simpler.task_interface import DataType as WireType  # noqa: PLC0415
    from simpler.task_interface import get_element_size  # noqa: PLC0415

    return tuple(dtype.value for dtype in WireType if get_element_size(dtype) * 8 == bits)


def _element_dtypes(info: "ParamInfo") -> tuple[int, ...]:
    """Map IR data types to wire enum values, including packed carrier alternatives."""
    from simpler.task_interface import DataType as WireType  # noqa: PLC0415
    from simpler_setup.torch_interop import torch_dtype_to_datatype  # noqa: PLC0415

    from pypto.ir.param_info import _to_torch_dtype  # noqa: PLC0415
    from pypto.pypto_core import DataType  # noqa: PLC0415

    if info.dtype == DataType.FP4E2M1X2:
        return (WireType.FP4E2M1.value, WireType.UINT8.value)
    dtype = _to_torch_dtype(info.dtype)
    if dtype is None and info.layout == "NZ":
        return _nz_carrier_dtypes(info.dtype.get_bit())
    if info.dtype == DataType.UINT64:
        return (WireType.UINT64.value,)
    if dtype is not None:
        try:
            return (torch_dtype_to_datatype(dtype).value,)
        except KeyError:
            pass
    raise TypeError(f"Tensor array {info.name!r} has unsupported Simpler dtype {info.dtype}")


def _validate_element_layout(info: "ParamInfo", name: str, tensor: Any) -> None:
    """Check positive, non-overlapping strides in the declared axis order."""
    strides: tuple[int, ...] = tensor.strides
    shape: tuple[int, ...] = tensor.shapes
    axes = list(reversed(range(len(shape))))
    if info.layout in ("DN", "MX_B_DN") and len(axes) >= 2:
        axes[0], axes[1] = axes[1], axes[0]
    span = 1
    for axis in axes:
        stride = strides[axis]
        if stride <= 0 or (shape[axis] > 1 and stride < span):
            raise TypeError(f"{name} has invalid {info.layout} layout with strides {strides}")
        span += stride * (shape[axis] - 1)


def _nz_element(info: "ParamInfo", name: str, tensor: Any) -> Any:
    """Describe existing NZ bytes in blocked coordinates, preserving the view origin."""
    from pypto.ir.param_info import arg_shape_as_declared  # noqa: PLC0415

    shape = tuple(arg_shape_as_declared(tensor.shapes, info))
    if len(shape) != 5:
        raise TypeError(f"{name} expects a valid NZ shape, got {tensor.shapes}")
    # Changing the descriptor cannot remove padding or convert ND data to NZ.
    pitch = 1
    for size, stride in zip(reversed(tensor.shapes), reversed(tensor.strides), strict=True):
        if size > 1 and stride != pitch:
            raise TypeError(f"{name} requires contiguous NZ storage, got strides {tensor.strides}")
        pitch *= size
    if shape == tensor.shapes:
        return tensor
    return tensor.buffer.tensor(shape, tensor.dtype, byte_offset=tensor.byte_offset)


def bind_tensor_array(info: "ParamInfo", value: Any) -> tuple[Any, ...]:
    """Freeze one descriptor sequence and check each view against its local element type."""
    from simpler.buffer import AccessMode, Tensor  # noqa: PLC0415

    from pypto.pypto_core.ir import ParamDirection  # noqa: PLC0415

    if not isinstance(value, (tuple, list)):
        raise TypeError(f"Tensor array {info.name!r} requires an ordered list or tuple of Simpler tensors")
    elements = tuple(cast(Sequence[Any], value))
    if len(elements) != info.array_extent:
        raise ValueError(
            f"Tensor array {info.name!r} expects {info.array_extent} elements, got {len(elements)}"
        )
    allowed = _element_dtypes(info)
    declared = info.shape or ()
    blocked: list[Any] | None = [] if info.layout == "NZ" else None
    for rank, tensor in enumerate(elements):
        name = f"Tensor array {info.name!r} element {rank}"
        if not isinstance(tensor, Tensor):
            raise TypeError(f"{name} expects a registered Simpler Tensor, got {type(tensor).__name__}")
        if tensor.dtype not in allowed:
            raise TypeError(f"{name} expects dtype {info.dtype}, got wire dtype {tensor.dtype}")
        if blocked is not None:
            tensor = _nz_element(info, name, tensor)
            blocked.append(tensor)
        shape = tensor.shapes
        if len(shape) != len(declared) or any(
            actual <= 0 or (required >= 0 and actual != required)
            for actual, required in zip(shape, declared, strict=True)
        ):
            raise TypeError(f"{name} expects shape {tuple(declared)}, got {shape}")
        first = blocked[0] if blocked is not None else elements[0]
        if rank and (shape != first.shapes or tensor.dtype != first.dtype):
            raise TypeError(f"{name} must match the first element's bound shape and dtype")
        _validate_element_layout(info, name, tensor)
        if tensor.buffer.access == AccessMode.READ and info.direction != ParamDirection.In:
            raise ValueError(f"{name} requires writable storage for {info.direction.name}")
        if tensor.buffer.access == AccessMode.WRITE and info.direction != ParamDirection.Out:
            raise ValueError(f"{name} requires readable storage for {info.direction.name}")
    return tuple(blocked) if blocked is not None else elements


def bind_tensor_arrays(params: Sequence["ParamInfo"], tensors: dict[str, Any]) -> None:
    """Bind HOST array parameters in a per-submission frame, before publishing the callback."""
    for info in params:
        if info.array_extent is not None:
            tensors[info.name] = bind_tensor_array(info, tensors.get(info.name))
