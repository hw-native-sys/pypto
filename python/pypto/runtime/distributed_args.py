# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Encode L3 argument pools and resolve external windows inside the active run."""

from collections.abc import Sequence
from functools import cache
from typing import TYPE_CHECKING, Any, cast

from .comm_domain import CommDomain, DomainTensor

if TYPE_CHECKING:
    from simpler.buffer import BufferDescriptor, CanonicalIdentity, ImportedBuffer
    from simpler.comm_domain import CommDomainRef
    from simpler.task_interface import TaskArgs

    from pypto.ir.param_info import ParamInfo

    from .distributed_runner import DistributedWorker


class _HostImports:
    """One prepared program's CPU imports for a single reusable dispatch slot."""

    def __init__(self) -> None:
        from simpler.buffer import ImportContext, ImportRegistry  # noqa: PLC0415
        from simpler.comm_endpoints import HOST_CPU  # noqa: PLC0415

        self._registry = ImportRegistry(ImportContext(deployment=HOST_CPU))
        self.require = self._registry.require
        self._mapped: set[CanonicalIdentity] = set()
        self._keep: set[CanonicalIdentity] = set()

    def __enter__(self) -> "_HostImports":
        return self

    def materialize(self, descriptor: "BufferDescriptor") -> "ImportedBuffer":
        # Simpler checks the descriptor even on a hit. An inherited address is
        # valid for the life of its storage. Named and fd-backed attachments
        # must be reopened on the next call to observe release by their owner.
        backing = self._registry.materialize(descriptor)
        self._mapped.add(backing.identity)
        if backing.shm is None:
            self._keep.add(backing.identity)
        return backing

    def __exit__(self, exc_type: object, _exc: object, _tb: object) -> None:
        if exc_type is not None:
            self.close()
            return
        # Rotating inputs must not accumulate entries across dispatches.
        for identity in self._mapped - self._keep:
            self._registry.unregister(identity)
        self._mapped, self._keep = self._keep, self._mapped
        self._keep.clear()

    def close(self) -> None:
        self._registry.close()
        self._mapped.clear()
        self._keep.clear()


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


def bind_domain_tokens(domains: Sequence[CommDomain]) -> dict["CommDomainRef", dict[int, Any]]:
    """Bind each ordering token once, preserving sparse logical worker IDs."""
    from simpler.task_interface import DataType  # noqa: PLC0415

    return {
        domain.ref: {rank: token.tensor((1,), DataType.INT32) for rank, token in domain._tokens.items()}
        for domain in domains
    }


def pack_window_args(
    params: Sequence["ParamInfo"],
    args: Sequence[Any],
    worker: "DistributedWorker",
    requirements: dict[int, WindowRequirement],
) -> tuple["TaskArgs", tuple[CommDomain, ...]]:
    """Pack scalar values and the context suffix for the existing HOST callback argument."""
    from simpler.task_interface import TaskArgs  # noqa: PLC0415

    from pypto.ir.param_info import _DATATYPE_TO_CTYPE  # noqa: PLC0415

    entry_args = TaskArgs()
    contexts: list[int] = []
    owners: dict[CommDomainRef, CommDomain] = {}
    for i, (info, value) in enumerate(zip(params, args, strict=True)):
        if info.is_distributed:
            if not isinstance(value, DomainTensor):
                raise TypeError(
                    f"parameter {info.name!r} requires DomainTensor, received {type(value).__name__}"
                )
            owner = value._owner
            owner._require_live()
            if owner._worker is not worker or worker._external_domains.get(owner.ref) is not owner:
                raise ValueError(f"parameter {info.name!r} belongs to a different worker")
            if (
                type(value.buffer_index) is not int
                or not 0 <= value.buffer_index < len(owner.buffers)
                or owner._views[owner.buffers[value.buffer_index].name] is not value
            ):
                raise ValueError(f"parameter {info.name!r} has an invalid buffer_index or owner")
            if (value.shape, value.dtype, value.layout) != (info.shape, info.dtype, info.layout):
                raise ValueError(f"parameter {info.name!r} requires {info.shape} {info.dtype} {info.layout}")
            validate_window_use(owner, info.name, owner.members, requirements[i], len(worker.dc.device_ids))
            entry_args.add_scalar(value.buffer_index)
            contexts.extend(encode_domain_ref(owner.ref))
            owners[owner.ref] = owner
        elif isinstance(value, DomainTensor):
            raise TypeError(f"parameter {info.name!r} does not accept a DomainTensor")
        elif info.shape is None:
            ctype = _DATATYPE_TO_CTYPE.get(str(info.dtype))
            if ctype is not None and isinstance(value, (int, float)):
                value = ctype(value)
            entry_args.add_scalar(value)
    for scalar in contexts:
        entry_args.add_scalar(scalar)
    return entry_args, tuple(owners.values())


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
