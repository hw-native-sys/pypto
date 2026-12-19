# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Borrow Torch storage as public Buffer/Tensor/TaskArgs without device copies."""

import importlib
import math
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pypto.ir.param_info import _DATATYPE_TO_CTYPE, block_nz_shape
from pypto.pypto_core.ir import ParamDirection
from pypto.runtime._calendar import outer_calendar_hash, tensor_layouts
from pypto.runtime.runtime_pin import check_runtime_pin

if TYPE_CHECKING:
    import ctypes

    from pypto.ir._artifact_metadata import ArtifactMetadata
    from pypto.torch.interop import CallFrame, ScalarArgument


def _load_api() -> Any:
    check_runtime_pin()
    return importlib.import_module("simpler.task_interface")


def check_tensor_dtype(dtype: Any) -> None:
    """Reject unsupported borrowed tensor types before registration or enqueue."""
    import torch  # noqa: PLC0415

    if dtype == torch.bool:
        raise ValueError("Torch eager kernels do not support torch.bool tensors in the pinned runtime")


def _tensor_dtype(dtype: Any) -> Any:
    check_tensor_dtype(dtype)
    from simpler_setup.torch_interop import torch_dtype_to_datatype  # noqa: PLC0415

    return torch_dtype_to_datatype(dtype)


@dataclass
class _Source:
    buffer: Any
    storage: Any  # Keep the actual allocation owner even if preparation fails.
    lease: Any
    uses: int = 1


class SourcePool:
    """One session's source registrations, shared by all pending calls.

    Simpler rejects overlapping registrations. Views of the same owner reuse a
    source even when Tensor views differ; each call takes one lease per storage.
    A failed close keeps both the registration and allocation owner for retry.
    """

    def __init__(
        self,
        release_buffer: Callable[[Any], None],
        retain: Callable[[Any, int, int], Any],
        register: Callable[[Any, int, int], Any] | None,
    ) -> None:
        self._release_buffer = release_buffer
        self._retain = retain
        self._register = register
        self._location: Any = None
        self._sources: dict[tuple[int, int], _Source] = {}
        self._lock = threading.Lock()

    def acquire(self, argument: Any, location: Any, api: Any) -> tuple[tuple[int, int], _Source]:
        meta = argument.metadata
        key = (meta.storage_ptr, meta.storage_nbytes)
        with self._lock:
            if self._location is None:
                self._location = location
            elif self._location != location:
                raise ValueError("Borrowed sources belong to a different Worker location")
            source = self._sources.get(key)
            if source is None:
                lease = self._retain(argument.storage, *key)
                if self._register is None:
                    buffer = api.Buffer.wrap(address=key[0], nbytes=key[1], location=location)
                else:
                    buffer = self._register(lease, *key)
                source = self._sources[key] = _Source(buffer, argument.storage, lease)
            else:
                if source.storage is not argument.storage:
                    raise ValueError("Distinct Torch storage owners share a borrowed range")
                source.uses += 1
            return key, source

    def release(self, key: tuple[int, int]) -> None:
        with self._lock:
            source = self._sources[key]
            if source.uses == 1:
                self._release_buffer(source.buffer)
                del self._sources[key]
            else:
                source.uses -= 1

    def close(self) -> None:
        """Revoke remaining preparation-only sources after pending runs retire."""
        with self._lock:
            for key in list(self._sources):
                self._release_buffer(self._sources[key].buffer)
                del self._sources[key]


def _typed_scalar(scalar: "ScalarArgument") -> "ctypes._SimpleCData[Any]":
    return _DATATYPE_TO_CTYPE[str(scalar.dtype)](scalar.value)


def frame_calendar_hash(frame: "CallFrame", metadata: "ArtifactMetadata | None") -> int:
    """Key an eager schedule by the views and scalar bits visible to orchestration."""
    # Different dtypes can share storage, so compare their offsets in bytes.
    tensors = (arg.metadata for arg in frame.tensors)
    views = tensor_layouts(
        (meta.storage_ptr, meta.data_ptr - meta.storage_ptr, meta.shape, meta.strides) for meta in tensors
    )
    # Generated SHMEM context pointers are a validated suffix of the signature.
    # Ordinary UINT64 inputs can still control the number of tasks and Graph phases.
    contexts = metadata.comm_context_bindings if metadata else None
    scalars = frame.scalars[: -len(contexts)] if contexts else frame.scalars
    # TaskArgs zero-extends the native-width representation, including float bits.
    return outer_calendar_hash(
        0, views, (int.from_bytes(bytes(_typed_scalar(scalar)), sys.byteorder) for scalar in scalars)
    )


class BorrowedArguments:
    """A call's TaskArgs and retryable leases; release only after run retirement."""

    def __init__(self, frame: Any, pool: SourcePool, location: Any) -> None:
        self._pool = pool
        api = _load_api()
        self.task_args = api.TaskArgs()
        self._sources: dict[tuple[int, int], _Source] = {}
        tags = {
            ParamDirection.In: api.TensorArgType.INPUT,
            ParamDirection.Out: api.TensorArgType.OUTPUT_EXISTING,
            ParamDirection.InOut: api.TensorArgType.INOUT,
        }
        try:
            # TaskArgs has independent tensor/scalar pools. Preserve signature
            # order within each pool, adding all tensors before typed scalars.
            for argument in frame.tensors:
                meta = argument.metadata
                key = (meta.storage_ptr, meta.storage_nbytes)
                if key not in self._sources:
                    key, source = pool.acquire(argument, location, api)
                    self._sources[key] = source
                elif self._sources[key].storage is not argument.storage:
                    raise ValueError("Distinct Torch storage owners share a borrowed range")
                shape, strides = meta.shape, meta.strides
                if meta.format == 29:
                    shape = tuple(block_nz_shape(shape, argument.tensor.dtype))
                    strides = tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))
                view = api.Tensor(
                    self._sources[key].buffer,
                    shapes=shape,
                    strides=strides,
                    dtype=_tensor_dtype(argument.tensor.dtype),
                    byte_offset=meta.storage_offset * argument.tensor.element_size(),
                )
                self.task_args.add_tensor(view, tags[meta.direction], transfer=api.TensorTransfer.NONE)
            for scalar in frame.scalars:
                self.task_args.add_scalar(_typed_scalar(scalar))
        except BaseException:
            # Nothing was enqueued. It is safe to revoke these leases; a failed
            # revocation still retains its storage in the session's source pool.
            self.release()
            raise

    def validate_storage(self, frame: Any) -> None:
        for argument in frame.tensors:
            meta = argument.metadata
            source = self._sources[meta.storage_ptr, meta.storage_nbytes]
            source.lease.validate(argument.tensor, meta.data_ptr)

    def release(self) -> None:
        for key in reversed(tuple(self._sources)):
            self._pool.release(key)
            del self._sources[key]
