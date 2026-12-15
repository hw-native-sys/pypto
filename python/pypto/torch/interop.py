# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Validate borrowed NPU arguments and capture one call's metadata and owners.

This internal adapter does not compile, initialize a Simpler Worker, register
callables or enqueue work. Native ABI encoding and asynchronous allocator
protection belong to the launch adapter, not to these Python frames.
"""

import ctypes
import importlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, cast

import torch
from torch._subclasses.fake_tensor import FakeTensor

from pypto.ir._artifact_metadata import ArtifactMetadata
from pypto.ir.param_info import (
    _DATATYPE_TO_CTYPE,
    ParamInfo,
    _matches_torch_dtype,
    _to_torch_dtype,
    bind_complete_args,
    block_nz_shape,
    validate_parameter_names,
    validate_return_aliases,
)
from pypto.pypto_core import DataType
from pypto.pypto_core.ir import ParamDirection


@dataclass(frozen=True)
class TensorMetadata:
    """Snapshot of one tensor's logical view and its borrowed storage bounds."""

    name: str
    param_index: int
    direction: ParamDirection
    dtype: DataType
    torch_dtype: torch.dtype
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    device_index: int
    format: int
    data_ptr: int
    storage_ptr: int
    storage_offset: int
    storage_nbytes: int
    nbytes: int


@dataclass(frozen=True)
class TensorArgument:
    """Keep the tensor and its storage alive alongside immutable view metadata."""

    metadata: TensorMetadata
    tensor: torch.Tensor = field(repr=False, compare=False)
    storage: torch.UntypedStorage = field(repr=False, compare=False)


@dataclass(frozen=True)
class ScalarArgument:
    """Typed primitive value copied from this call, retaining its signature slot."""

    name: str
    param_index: int
    dtype: DataType
    value: int | float | bool


@dataclass(frozen=True)
class CallFrame:
    """One call's independent values, current stream and strong tensor references.

    Tensor and scalar tuples each preserve signature order; ``param_index``
    retains their original mixed positions. These are not native ABI pools.
    Keeping this frame alive protects Python owners only, not asynchronous
    device uses after the frame is released.
    """

    tensors: tuple[TensorArgument, ...]
    scalars: tuple[ScalarArgument, ...]
    device_index: int
    stream: Any = field(repr=False, compare=False)
    return_tensors: tuple[torch.Tensor, ...] = field(repr=False, compare=False)

    # External mapping handles can outlive their Tensor storage owners.
    owners: tuple[Any, ...] = field(default=(), repr=False, compare=False)

    def alias_result(self) -> torch.Tensor | tuple[torch.Tensor, ...] | None:
        """Return the exact externally supplied objects named by return aliases."""
        if not self.return_tensors:
            return None
        return self.return_tensors[0] if len(self.return_tensors) == 1 else self.return_tensors


def _load_torch_npu() -> Any:
    """Load the optional framework extension only for a real call description."""
    try:
        return importlib.import_module("torch_npu")
    except ImportError as exc:
        raise RuntimeError("Describing NPU calls requires a compatible torch_npu installation") from exc


def _native_storage_shape(tensor: torch.Tensor) -> tuple[int, ...]:
    """Query physical NZ dimensions only when the optional native adapter is needed."""
    native = importlib.import_module("pypto._torch_npu")
    return tuple(native.storage_shape(tensor))


def _scalar_value(
    value: Any, info: ParamInfo, ctype: "type[ctypes._SimpleCData[Any]] | None" = None
) -> int | float | bool:
    """Validate and copy a scalar, reusing the real-call signature's resolved type."""
    # Fake/Meta registration also uses this validator without a CallSignature.
    if ctype is None:
        ctype = _DATATYPE_TO_CTYPE.get(str(info.dtype))
        if ctype is None:
            raise TypeError(f"Parameter {info.name!r} has unsupported scalar dtype {info.dtype}")
    if isinstance(value, ctypes._SimpleCData):
        cdata = cast("ctypes._SimpleCData[Any]", value)
        if type(cdata) is not ctype:
            raise TypeError(f"Parameter {info.name!r} expects {ctype.__name__}, got {type(cdata).__name__}")
        value = cdata.value
    if ctype is ctypes.c_bool:
        if type(value) is not bool:
            raise TypeError(f"Parameter {info.name!r} expects bool, got {type(value).__name__}")
    elif ctype in (ctypes.c_float, ctypes.c_double):
        if type(value) not in (int, float):
            raise TypeError(f"Parameter {info.name!r} expects a numeric scalar, got {type(value).__name__}")
    else:
        if type(value) is not int:
            raise TypeError(f"Parameter {info.name!r} expects an integer scalar, got {type(value).__name__}")
        bits = ctypes.sizeof(ctype) * 8
        signed = ctype(-1).value < 0
        minimum, maximum = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if signed else (0, (1 << bits) - 1)
        if not minimum <= value <= maximum:
            raise ValueError(
                f"Parameter {info.name!r} expects {info.dtype} in [{minimum}, {maximum}], got {value}"
            )
    converted = ctype(value).value
    if ctype in (ctypes.c_float, ctypes.c_double) and math.isfinite(value) and not math.isfinite(converted):
        raise ValueError(f"Parameter {info.name!r} overflows {info.dtype}: {value}")
    return converted


def _validate_tensor(tensor: Any, info: ParamInfo, dtype: torch.dtype) -> None:
    """Reject incompatible inputs before loading torch_npu or reading pointers."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Parameter {info.name!r} requires an NPU torch.Tensor, got {type(tensor).__name__}")
    if isinstance(tensor, FakeTensor) or tensor.is_meta:
        raise TypeError(f"Parameter {info.name!r} requires real NPU storage, got a Fake/Meta tensor")
    if tensor.device.type != "npu":
        raise TypeError(
            f"Parameter {info.name!r} requires an NPU torch.Tensor, got device {tensor.device}; "
            "use explicit compile() and the program execution path for host or Worker-owned tensors"
        )
    if tensor.layout != torch.strided or not tensor.is_contiguous():
        raise ValueError(f"Parameter {info.name!r} requires a contiguous strided tensor; no copy is made")
    if tensor.is_conj() or tensor.is_neg():
        raise ValueError(f"Parameter {info.name!r} has an unresolved conjugate or negative view")
    if tensor.requires_grad and torch.is_grad_enabled():
        raise ValueError(f"Parameter {info.name!r} requires gradients; this adapter has no autograd contract")
    if not _matches_torch_dtype(info.dtype, tensor.dtype):
        raise TypeError(f"Parameter {info.name!r} expects dtype {dtype}, got {tensor.dtype}")
    # Torch uses the logical signature; only assembly sees blocked NZ dimensions.
    shape = tuple(tensor.shape)
    assert info.shape is not None
    if len(shape) != len(info.shape) or any(
        expected not in (-1, actual) for expected, actual in zip(info.shape, shape)
    ):
        raise ValueError(f"Parameter {info.name!r} expects shape {tuple(info.shape)}, got {shape}")


def _describe_tensor(
    tensor: torch.Tensor,
    info: ParamInfo,
    index: int,
    npu: Any,
    platform: str | None,
    *,
    raw_nd: bool = False,
) -> TensorArgument:
    """Borrow a base-format view or explicitly declared native NZ input without conversion."""
    # SHMEM's byte allocation has generic StorageImpl, without NPUStorageDesc.
    # Its validated contiguous views are ND; querying an NPU descriptor is invalid.
    tensor_format = 2 if raw_nd else int(npu.get_npu_format(tensor))
    native_nz = tensor_format == 29 and info.layout == "NZ" and platform in ("a2a3", "a5")
    # torch_npu uses dense NCDHW storage for five-dimensional cache pools.
    if tensor_format not in (0, 2, 30) and not native_nz:
        raise ValueError(
            f"Parameter {info.name!r} requires base format NCHW (0), ND (2), or NCDHW (30), "
            f"got {tensor_format}"
        )
    if info.layout == "NZ" and not native_nz:
        raise ValueError(
            f"Parameter {info.name!r} declares NZ but has format {tensor_format}; "
            "borrowed execution requires native NZ storage and never converts layouts"
        )
    storage = tensor.untyped_storage()
    pointer, base = tensor.data_ptr(), storage.data_ptr()
    offset, itemsize = int(tensor.storage_offset()), tensor.element_size()
    nbytes, capacity = tensor.numel() * itemsize, storage.nbytes()
    if native_nz:
        # A5 has been qualified for borrowing BF16 weights only. Format 29 alone
        # does not establish that the physical layout matches the kernel ABI.
        dtypes = (torch.bfloat16,) if platform == "a5" else (torch.float16, torch.bfloat16, torch.int8)
        if info.direction != ParamDirection.In or tensor.dtype not in dtypes:
            raise ValueError(
                f"Parameter {info.name!r}: native NZ on {platform} requires a read-only input "
                f"with dtype in {dtypes}, got {info.direction} {tensor.dtype}"
            )
        expected = block_nz_shape(tuple(tensor.shape), tensor.dtype)
        physical = _native_storage_shape(tensor)
        normalized = [math.prod(physical[:-4]), *physical[-4:]]
        if len(physical) < 4 or normalized != expected or offset != 0 or capacity != nbytes:
            raise ValueError(
                f"Parameter {info.name!r}: native NZ requires complete unpadded storage; "
                f"physical={physical}, expected={tuple(expected)}, offset={offset}, capacity={capacity}"
            )
    # Empty slices may have offsets beyond capacity because they access no elements.
    if offset < 0 or (nbytes and offset * itemsize + nbytes > capacity):
        raise ValueError(f"Parameter {info.name!r} has a view outside its storage bounds")
    if nbytes and (base <= 0 or pointer != base + offset * itemsize):
        raise ValueError(
            f"Parameter {info.name!r} has an invalid logical data pointer for its storage offset"
        )
    # torch's stubs type device.index as ``int`` and pyright narrows on
    # assignment, but it is None at runtime for an unindexed device ("cpu",
    # "npu"); the cast keeps the guard below meaningful.
    device = cast("int | None", tensor.device.index)
    if device is None or device < 0:
        raise ValueError(f"Parameter {info.name!r} requires an indexed NPU device, got {tensor.device}")
    metadata = TensorMetadata(
        info.name,
        index,
        info.direction,
        info.dtype,
        tensor.dtype,
        tuple(tensor.shape),
        tuple(tensor.stride()),
        device,
        tensor_format,
        pointer,
        base,
        offset,
        capacity,
        nbytes,
    )
    return TensorArgument(metadata, tensor, storage)


def _bind_window_check(window: Any) -> Callable[[], None]:
    from pypto.runtime.shmem_gloo import COMM_CONTEXT_SIZE, COMM_CTX_SLOT  # noqa: PLC0415

    base, handle = window.tensor, window.handle
    address, size = window.local_base, window.window_bytes
    offset = window.offsets.get(COMM_CTX_SLOT)
    context, pointer = window.device_ctx_tensor, window.device_ctx_ptr
    if (
        offset is None
        or not 0 <= offset <= size - COMM_CONTEXT_SIZE
        or pointer != address + offset
        or context is None
        or context.untyped_storage() is not base.untyped_storage()
        or context.nbytes != COMM_CONTEXT_SIZE
    ):
        raise ValueError("Bound eager SHMEM context must occupy the reserved slot in its window")

    def verify() -> None:
        if (
            window.tensor is not base
            or window.handle is not handle
            or window.local_base != address
            or window.window_bytes != size
            or window.offsets.get(COMM_CTX_SLOT) != offset
            or window.device_ctx_tensor is not context
            or window.device_ctx_ptr != pointer
            or context.data_ptr() != pointer
            or base.data_ptr() != address
        ):
            raise ValueError("Bound eager SHMEM allocation or communication context changed")

    return verify


def _check_context_slots(frame: CallFrame, metadata: ArtifactMetadata, windows: tuple[Any, ...]) -> None:
    bindings = metadata.comm_context_bindings
    if not bindings:
        return
    # TaskArgs copies two independent pools in tuple order. A missing ordinary
    # scalar would shift every generated context, even with correct pointers.
    tensor_slots = tuple(i for i, p in enumerate(metadata.parameters) if p.shape is not None)
    scalar_slots = tuple(i for i, p in enumerate(metadata.parameters) if p.shape is None)
    if (
        tuple(arg.metadata.param_index for arg in frame.tensors) != tensor_slots
        or tuple(arg.param_index for arg in frame.scalars) != scalar_slots
    ):
        raise ValueError("Bound eager SHMEM argument order must match the kernel signature")
    by_tensor = dict(zip(tensor_slots, windows, strict=True))
    by_scalar = dict(zip(scalar_slots, frame.scalars, strict=True))
    for slot, index in bindings:
        window = by_tensor[index]
        scalar = by_scalar[slot]
        if window is None or scalar.dtype != DataType.UINT64 or scalar.value != window.device_ctx_ptr:
            raise ValueError(f"Bound eager SHMEM context slot {slot} must match tensor {index}'s window")


def bind_view_check(frame: CallFrame, metadata: ArtifactMetadata) -> Callable[[], None]:
    """Retain the mappings that supplied lowered context pointers and check every fixed view."""
    from pypto.runtime.shmem_gloo import require_shmem_window  # noqa: PLC0415

    npu = _load_torch_npu()
    windows = tuple(getattr(arg.tensor, "_pypto_shmem_window", None) for arg in frame.tensors)
    if {id(w) for w in windows if w is not None} != {id(w) for w in frame.owners}:
        raise ValueError("Bound eager frame requires its original SHMEM owners")
    _check_context_slots(frame, metadata, windows)
    checks = tuple(_bind_window_check(window) for window in frame.owners)

    def verify() -> None:
        for check in checks:
            check()
        for arg, window in zip(frame.tensors, windows, strict=True):
            tensor, meta = arg.tensor, arg.metadata
            if getattr(tensor, "_pypto_shmem_window", None) is not window:
                raise ValueError(f"SHMEM mapping changed for {meta.name!r}")
            if window is not None:
                require_shmem_window(tensor, meta.name, meta.device_index)
            elif npu.get_npu_format(tensor) != meta.format:
                raise ValueError(f"Storage format changed for {meta.name!r}")
            if (
                tensor.device.type != "npu"
                or tensor.device.index != meta.device_index
                or tensor.dtype != meta.torch_dtype
                or tensor.layout != torch.strided
                or not tensor.is_contiguous()
                or tensor.is_conj()
                or tensor.is_neg()
                or (tensor.requires_grad and torch.is_grad_enabled())
                or tuple(tensor.shape) != meta.shape
                or tuple(tensor.stride()) != meta.strides
                or tensor.storage_offset() != meta.storage_offset
                or tensor.data_ptr() != meta.data_ptr
                or tensor.untyped_storage() is not arg.storage
                or arg.storage.data_ptr() != meta.storage_ptr
                or arg.storage.nbytes() != meta.storage_nbytes
            ):
                raise ValueError(f"Bound eager view changed for {meta.name!r}")
            if meta.format == 29:
                physical = _native_storage_shape(tensor)
                expected = block_nz_shape(meta.shape, tensor.dtype)
                if len(physical) < 4 or [math.prod(physical[:-4]), *physical[-4:]] != expected:
                    raise ValueError(f"Native NZ storage shape changed for {meta.name!r}")

    verify()
    return verify


def _validate_aliases(tensors: Sequence[TensorArgument]) -> None:
    """Allow exact views and read-only overlaps, but reject partial writable overlap."""
    views: dict[tuple[Any, ...], tuple[TensorMetadata, bool]] = {}
    for tensor in tensors:
        m = tensor.metadata
        if not m.nbytes:
            continue
        # Exact byte aliases may have different dtype and shape interpretations.
        key = (m.data_ptr, m.nbytes)
        writable = m.direction != ParamDirection.In
        previous = views.get(key)
        views[key] = (m, writable or (previous is not None and previous[1]))
    end = writable_end = 0
    for m, writable in sorted(views.values(), key=lambda entry: entry[0].data_ptr):
        if m.data_ptr < writable_end or (writable and m.data_ptr < end):
            raise ValueError(f"Parameter {m.name!r} partially overlaps another tensor with a writable alias")
        end = max(end, m.data_ptr + m.nbytes)
        if writable:
            writable_end = max(writable_end, m.data_ptr + m.nbytes)


class CallSignature:
    """Pre-parse shared parameter metadata for repeated internal torch calls.

    Shapes use ParamInfo's carrier dimensions, including ``-1`` dynamic axes.
    Return aliases are indices into the full parameter list and must refer to
    tensors. No framework, compiler or Worker state is initialized here.
    """

    def __init__(
        self,
        params: Sequence[ParamInfo],
        *,
        return_aliases: Sequence[int] = (),
        caller_name: str = "torch call",
        platform: str | None = None,
    ) -> None:
        """Retain immutable parameter metadata and validate declared return aliases."""
        self._params = tuple(params)
        self._caller_name = caller_name
        self._platform = platform
        self._return_aliases = tuple(return_aliases)
        validate_parameter_names(self._params)
        validate_return_aliases(self._params, self._return_aliases)
        self._torch_dtypes = tuple(_to_torch_dtype(p.dtype) for p in self._params)
        self._scalar_ctypes = tuple(
            _DATATYPE_TO_CTYPE.get(str(p.dtype)) if p.shape is None else None for p in self._params
        )
        for p, dtype, ctype in zip(self._params, self._torch_dtypes, self._scalar_ctypes, strict=True):
            if p.shape is not None and dtype is None:
                raise TypeError(f"Parameter {p.name!r} has unsupported tensor dtype {p.dtype}")
            if p.shape is None and ctype is None:
                raise TypeError(f"Parameter {p.name!r} has unsupported scalar dtype {p.dtype}")

    def describe_call(
        self, args: Sequence[Any], *, _raw_nd_tensors: Sequence[torch.Tensor] = ()
    ) -> CallFrame:
        """Validate all arguments, then capture this call's device, stream and owners.

        Does not allocate output tensors, convert layouts, initialize a Worker,
        encode native ABI arguments, read a raw stream handle or submit work.
        """
        bound = bind_complete_args(args, self._params, caller_name=self._caller_name)
        scalars: list[ScalarArgument] = []
        device_indices: set[int | None] = set()
        for index, (arg, info, dtype, ctype) in enumerate(
            zip(bound, self._params, self._torch_dtypes, self._scalar_ctypes, strict=True)
        ):
            if info.shape is None:
                assert ctype is not None
                scalars.append(ScalarArgument(info.name, index, info.dtype, _scalar_value(arg, info, ctype)))
            else:
                assert dtype is not None
                _validate_tensor(arg, info, dtype)
                device_indices.add(arg.device.index)
        if len(device_indices) > 1:
            raise ValueError(f"{self._caller_name} requires one NPU device, got {device_indices}")
        npu = _load_torch_npu()
        raw_ids = {id(tensor) for tensor in _raw_nd_tensors}
        tensors = tuple(
            _describe_tensor(
                arg,
                info,
                index,
                npu,
                self._platform,
                raw_nd=id(arg) in raw_ids,
            )
            for index, (arg, info) in enumerate(zip(bound, self._params, strict=True))
            if info.shape is not None
        )
        _validate_aliases(tensors)
        device = npu.npu.current_device()
        if type(device) is not int or device < 0:
            raise ValueError(f"{self._caller_name} requires a valid current NPU device, got {device!r}")
        if device_indices and device_indices != {device}:
            raise ValueError(
                f"{self._caller_name} tensor devices {device_indices} differ from current device {device}"
            )
        stream = npu.npu.current_stream(device)
        if stream.device.type != "npu" or stream.device.index != device:
            raise ValueError(
                f"{self._caller_name} current stream belongs to {stream.device}, expected npu:{device}"
            )
        return CallFrame(
            tensors, tuple(scalars), device, stream, tuple(bound[i] for i in self._return_aliases)
        )


def describe_kernel_call(
    params: Sequence[ParamInfo],
    return_aliases: tuple[int, ...],
    args: Sequence[Any],
    *,
    platform: str,
    device_index: int,
    distributed_indices: Sequence[int] = (),
    append_contexts: bool = False,
) -> CallFrame:
    """Bind window views to logical parameters, with the generated ABI suffix after lowering."""
    signature = CallSignature(params, return_aliases=return_aliases, platform=platform)
    # A window view can also be an argument of an ordinary local kernel. Its
    # storage still needs the same raw ND handling and mapping lifetime.
    indices = dict.fromkeys(distributed_indices)
    indices.update(
        (index, None)
        for index, value in enumerate(args[: len(params)])
        if isinstance(value, torch.Tensor) and "_pypto_shmem_window" in value.__dict__
    )
    if not indices:
        return signature.describe_call(args)

    from pypto.runtime.shmem_gloo import require_shmem_window  # noqa: PLC0415

    logical_count = len(params) - (len(distributed_indices) if append_contexts else 0)
    if len(args) != logical_count:
        raise TypeError(f"Expected {logical_count} kernel arguments, got {len(args)}")
    windows = {
        index: require_shmem_window(args[index], params[index].name, device_index) for index in indices
    }
    lowered_args = (
        (*args, *(windows[index].device_ctx_ptr for index in distributed_indices))
        if append_contexts
        else args
    )
    frame = signature.describe_call(lowered_args, _raw_nd_tensors=tuple(args[index] for index in windows))
    return replace(frame, owners=tuple({id(window): window for window in windows.values()}.values()))
