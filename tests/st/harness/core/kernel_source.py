# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Where a test case's IR and lazy input descriptors come from.

The compile pipeline needs an ``ir.Program`` that **no pass has run on yet**,
because ``ir.compile()`` runs the pass pipeline *and* code generation itself.
``KernelSource`` unifies the three authoring surfaces:

======================  =========================================
Authoring surface       KernelSource
======================  =========================================
``@pl.jit`` entry       :class:`JitKernel`
``@pl.program`` class   :class:`ProgramKernel`
an ``ir.Program``       :class:`IRKernel`
======================  =========================================

Collection-time declarations use :class:`TensorDescriptor` (via ``st.tensor``,
``st.randn``, ``st.zeros``, ...) or lazy callables so zero ``torch.*`` tensor
allocations or computations run during ``pytest`` collection or
``--codegen-only`` compilation.
"""

import ast
import dataclasses
import enum
import functools
import hashlib
import inspect
import math
import os
import re
import threading
import types
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch
from pypto.jit import JITFunction
from pypto.pypto_core import DataType as _CoreDataType

from harness.core.harness import DataType

# Serialises every program build across the compile pool.
#
# Neither authoring surface is thread-safe: the ``@pl.program`` decorator
# mutates module-level builder state, and ``JITFunction``'s specializer walks
# and memoises a shared dep graph. The compile pool runs ``build_program()``
# under this lock and everything after it -- ``ir.compile()``, golden
# materialisation, the .so build -- concurrently.
program_build_lock = threading.RLock()


@runtime_checkable
class KernelSource(Protocol):
    """Supplies the pre-pass IR for one test case."""

    def build_program(self) -> Any:
        """Return the ``ir.Program`` to compile, before any pass has run.

        Called on a compile-pool worker. Implementations MUST hold
        :data:`program_build_lock` for the duration of the build.
        """
        ...

    def cache_id(self) -> str:
        """Stable identity for the compiled artifact of this kernel."""
        ...


# ---------------------------------------------------------------------------
# Dtype normalization & carrier conversion (zero tensor allocations!)
# ---------------------------------------------------------------------------

_TORCH_TO_DATATYPE: dict[torch.dtype, DataType] = {}
for _member in DataType:
    try:
        _torch_dtype = _member.torch_dtype
    except (ValueError, KeyError):
        continue
    _TORCH_TO_DATATYPE.setdefault(_torch_dtype, _member)
del _member

for _uname, _hm in (("uint16", DataType.UINT16), ("uint32", DataType.UINT32)):
    _utd = getattr(torch, _uname, None)
    if isinstance(_utd, torch.dtype):
        _TORCH_TO_DATATYPE.setdefault(_utd, _hm)
del _uname, _hm, _utd
_UINT64_TORCH = getattr(torch, "uint64", None)
if isinstance(_UINT64_TORCH, torch.dtype):
    _TORCH_TO_DATATYPE.setdefault(_UINT64_TORCH, DataType.INT64)

_FLOAT8_TORCH_DTYPES: frozenset[torch.dtype] = frozenset(
    td
    for name in ("float8_e4m3fn", "float8_e5m2", "float8_e8m0fnu")
    if isinstance(td := getattr(torch, name, None), torch.dtype)
)
_BYTE_REINTERPRET_TORCH_DTYPES: frozenset[torch.dtype] = frozenset(
    td
    for name in ("float8_e8m0fnu", "float4_e2m1fn_x2")
    if isinstance(td := getattr(torch, name, None), torch.dtype)
)

# Canonical str(_CoreDataType) -> (_CoreDataType, DataType, torch.dtype, explicit_tag)
_IR_STR_TO_CORE: dict[str, _CoreDataType] = {}
for _attr in (
    "BOOL",
    "INT8",
    "INT16",
    "INT32",
    "INT64",
    "UINT8",
    "UINT16",
    "UINT32",
    "UINT64",
    "INDEX",
    "FP16",
    "FP32",
    "BF16",
    "FP8E4M3FN",
    "FP8E5M2",
    "FP8E8M0",
    "HF8",
    "FP4E2M1X2",
    "FP4E1M2X2",
):
    _cdt = getattr(_CoreDataType, _attr, None)
    if _cdt is not None:
        _IR_STR_TO_CORE[str(_cdt)] = _cdt
del _attr, _cdt

_HARNESS_TO_IR_STR: dict[DataType, str] = {
    DataType.BF16: "bfloat16",
    DataType.FP32: "fp32",
    DataType.FP16: "fp16",
    DataType.FP8E4M3FN: "fp8e4m3fn",
    DataType.FP8E5M2: "fp8e5m2",
    DataType.FP8E8M0: "fp8e8m0",
    DataType.FP4E2M1X2: "fp4e2m1x2",
    DataType.INT32: "int32",
    DataType.UINT32: "uint32",
    DataType.INT16: "int16",
    DataType.UINT16: "uint16",
    DataType.INT8: "int8",
    DataType.UINT8: "uint8",
    DataType.INT64: "int64",
    DataType.BOOL: "bool",
}


def datatype_from_torch(dtype: torch.dtype) -> DataType:
    """Return the harness :class:`DataType` matching a torch dtype."""
    try:
        return _TORCH_TO_DATATYPE[dtype]
    except KeyError:
        known = ", ".join(sorted(str(d) for d in _TORCH_TO_DATATYPE))
        raise ValueError(f"No harness DataType for torch dtype {dtype}. Known dtypes: {known}") from None


def harness_datatype_for_ir(ir_dtype: _CoreDataType) -> tuple[DataType, torch.dtype]:
    """Return ``(harness_dtype, carrier_torch_dtype)`` for an IR :class:`DataType`.

    Optional low-precision or host-unsupported types (such as ``FP4E2M1X2`` when
    ``torch.float4_e2m1fn_x2`` is absent, ``FP4E1M2X2``, or ``HF8``) fall back cleanly
    to their equal-width byte/integer carrier.
    """
    key = str(ir_dtype)
    direct: dict[str, DataType] = {
        "bfloat16": DataType.BF16,
        "fp32": DataType.FP32,
        "fp16": DataType.FP16,
        "int32": DataType.INT32,
        "uint32": DataType.UINT32,
        "int16": DataType.INT16,
        "uint16": DataType.UINT16,
        "int8": DataType.INT8,
        "uint8": DataType.UINT8,
        "int64": DataType.INT64,
        "uint64": DataType.INT64,
        "index": DataType.INT64,
        "bool": DataType.BOOL,
        "fp4e1m2x2": DataType.UINT8,
        "hf8": DataType.UINT8,
    }
    if key in direct:
        hd = direct[key]
        return hd, hd.torch_dtype
    optional_map: dict[str, tuple[DataType, DataType]] = {
        "fp8e4m3fn": (DataType.FP8E4M3FN, DataType.UINT8),
        "fp8e5m2": (DataType.FP8E5M2, DataType.UINT8),
        "fp8e8m0": (DataType.FP8E8M0, DataType.UINT8),
        "fp4e2m1x2": (DataType.FP4E2M1X2, DataType.UINT8),
    }
    if key in optional_map:
        preferred, fallback = optional_map[key]
        try:
            return preferred, preferred.torch_dtype
        except ValueError:
            return fallback, fallback.torch_dtype
    if key == "fp64":
        raise ValueError("FP64 tensors have no harness DataType equivalent; use FP32 or scalar parameters")
    raise ValueError(f"Unsupported IR DataType {ir_dtype!r}")


def normalize_descriptor_dtype(
    dtype: Any,
) -> tuple[_CoreDataType, DataType, torch.dtype, _CoreDataType | None]:
    """Normalize a PyPTO ``pl.*`` dtype, ``torch.dtype``, or harness ``DataType``.

    Returns ``(ir_dtype, harness_dtype, carrier_torch_dtype, explicit_ir_dtype)``
    with zero tensor allocations.
    """
    if isinstance(dtype, _CoreDataType):
        hd, td = harness_datatype_for_ir(dtype)
        return dtype, hd, td, dtype
    if isinstance(dtype, DataType):
        ir_dt = _IR_STR_TO_CORE[_HARNESS_TO_IR_STR[dtype]]
        try:
            td = dtype.torch_dtype
            hd = dtype
        except ValueError:
            hd = DataType.UINT8
            td = torch.uint8
        return ir_dt, hd, td, ir_dt
    if isinstance(dtype, torch.dtype):
        hd = datatype_from_torch(dtype)
        if _UINT64_TORCH is not None and dtype == _UINT64_TORCH and "uint64" in _IR_STR_TO_CORE:
            ir_dt = _IR_STR_TO_CORE["uint64"]
            return ir_dt, hd, hd.torch_dtype, ir_dt
        ir_dt = _IR_STR_TO_CORE[_HARNESS_TO_IR_STR[hd]]
        explicit = (
            ir_dt if dtype in (getattr(torch, "uint16", None), getattr(torch, "uint32", None)) else None
        )
        return ir_dt, hd, hd.torch_dtype, explicit
    raise TypeError(f"Expected a PyPTO dtype (e.g. pl.FP32), torch.dtype, or harness DataType, got {dtype!r}")


def normalize_shape(shape: Sequence[int] | int) -> tuple[int, ...]:
    """Validate and normalize a tensor shape to ``tuple[int, ...]`` without Torch."""
    if isinstance(shape, int) and not isinstance(shape, bool):
        dims = (shape,)
    elif isinstance(shape, Sequence) and not isinstance(shape, (str, bytes)):
        dims = tuple(shape)
    else:
        raise TypeError(f"Tensor shape must be an int or sequence of ints, got {shape!r}")
    for dim in dims:
        if not isinstance(dim, int) or isinstance(dim, bool) or dim < 0:
            raise ValueError(f"Tensor shape dimensions must be non-negative ints, got {shape!r}")
    return dims


def coerce_carrier_tensor(tensor: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    """Convert or bit-reinterpret *tensor* to *target_dtype*, preserving byte carriers."""
    if tensor.dtype == target_dtype:
        return tensor
    # Unsigned/byte carriers of equal element width reinterpret bits rather than casting numerically.
    if tensor.dtype.itemsize == target_dtype.itemsize and (
        (tensor.dtype == torch.uint8 and target_dtype in _BYTE_REINTERPRET_TORCH_DTYPES)
        or (target_dtype == torch.uint8 and tensor.dtype in _BYTE_REINTERPRET_TORCH_DTYPES)
        or (
            tensor.dtype in (getattr(torch, "uint16", None), getattr(torch, "uint32", None), _UINT64_TORCH)
            and target_dtype in (torch.int16, torch.int32, torch.int64)
        )
    ):
        return tensor.contiguous().view(target_dtype)
    return tensor.to(dtype=target_dtype)


def is_carrier_compatible(ir_dtype: _CoreDataType, actual_torch_dtype: torch.dtype) -> bool:
    """Return True when *actual_torch_dtype* is a valid host representation for *ir_dtype*."""
    _, default_td = harness_datatype_for_ir(ir_dtype)
    if actual_torch_dtype == default_td:
        return True
    ir_bytes = ir_dtype.get_bit() // 8
    if ir_bytes <= 0 or actual_torch_dtype.itemsize != ir_bytes:
        return False
    key = str(ir_dtype)
    if ir_bytes == 1 and key in {
        "fp8e8m0",
        "fp8e4m3fn",
        "fp8e5m2",
        "hf8",
        "fp4e2m1x2",
        "fp4e1m2x2",
        "uint8",
        "int8",
    }:
        return actual_torch_dtype in (torch.uint8, torch.int8)
    if ir_bytes == 2 and key in {"uint16", "int16"}:
        return actual_torch_dtype in (torch.int16, getattr(torch, "uint16", torch.int16))
    if ir_bytes == 4 and key in {"uint32", "int32"}:
        return actual_torch_dtype in (torch.int32, getattr(torch, "uint32", torch.int32))
    if ir_bytes == 8 and key in {"uint64", "int64", "index"}:
        return actual_torch_dtype in (torch.int64, _UINT64_TORCH or torch.int64)
    return False


# ---------------------------------------------------------------------------
# Zero-allocation TensorDescriptor and factory helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TensorDescriptor:
    """Zero-allocation tensor metadata + deferred materializer for ``st.case``."""

    shape: tuple[int, ...]
    dtype: DataType
    ir_dtype: _CoreDataType
    torch_dtype: torch.dtype
    init: int | float | bool | Callable[[], torch.Tensor] | None = None
    explicit_ir_dtype: _CoreDataType | None = None
    init_tag: str | None = None

    @property
    def dtype_tag(self) -> str:
        """Canonical dtype tag for ``JitKernel.cache_id()``."""
        if self.explicit_ir_dtype is not None and str(self.explicit_ir_dtype) in {
            "uint16",
            "uint32",
            "uint64",
            "index",
            "fp8e8m0",
            "fp4e2m1x2",
            "fp4e1m2x2",
            "hf8",
        }:
            return str(self.explicit_ir_dtype)
        return self.dtype.value

    @property
    def meta_torch_dtype(self) -> torch.dtype:
        """Torch dtype safe to pass to ``torch.empty(..., device='meta')`` for JIT specialization."""
        from pypto.jit._arguments import _TORCH_DTYPE_MAP, _get_torch  # noqa: PLC0415

        _get_torch()
        if self.torch_dtype in _TORCH_DTYPE_MAP:
            return self.torch_dtype
        return {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[self.torch_dtype.itemsize]

    def materialize(self) -> torch.Tensor:
        """Allocate and populate the concrete CPU ``torch.Tensor`` (Phase 3 only)."""
        if self.init is None:
            if self.torch_dtype in _BYTE_REINTERPRET_TORCH_DTYPES:
                return torch.zeros(self.shape, dtype=torch.uint8).view(self.torch_dtype)
            return torch.zeros(self.shape, dtype=self.torch_dtype)
        if isinstance(self.init, (int, float, bool)):
            if self.torch_dtype in _BYTE_REINTERPRET_TORCH_DTYPES:
                return torch.full(self.shape, int(self.init), dtype=torch.uint8).view(self.torch_dtype)
            if self.torch_dtype in _FLOAT8_TORCH_DTYPES:
                return torch.full(self.shape, float(self.init), dtype=torch.float32).to(self.torch_dtype)
            return torch.full(self.shape, self.init, dtype=self.torch_dtype)
        if callable(self.init):
            produced = self.init()
            if not isinstance(produced, torch.Tensor):
                raise TypeError(
                    "TensorDescriptor init callable must return a torch.Tensor, "
                    f"got {type(produced).__name__}"
                )
            if tuple(produced.shape) != self.shape:
                raise ValueError(
                    f"TensorDescriptor expected shape {list(self.shape)}, "
                    f"init callable returned {list(produced.shape)}"
                )
            return coerce_carrier_tensor(produced, self.torch_dtype).clone()
        raise TypeError(f"Unsupported TensorDescriptor init: {type(self.init).__name__}")


def make_tensor_descriptor(
    shape: Sequence[int] | int,
    dtype: Any,
    init: int | float | bool | Callable[[], torch.Tensor] | None = None,
) -> TensorDescriptor:
    """Build a :class:`TensorDescriptor` without touching PyTorch tensor creation."""
    if init is not None and not isinstance(init, (int, float, bool)) and not callable(init):
        raise TypeError(
            "st.tensor(..., init=...) expects None, a scalar constant, or a zero-arg callable "
            f"returning a torch.Tensor; got {type(init).__name__}"
        )
    dims = normalize_shape(shape)
    ir_dt, hd, td, explicit_ir = normalize_descriptor_dtype(dtype)
    if init is None:
        tag: str | None = None
    elif isinstance(init, (int, float, bool)):
        tag = f"val_{type(init).__name__}_{_sanitize_id_fragment(init)}"
    else:
        tag = _callable_cache_tag(init)
    return TensorDescriptor(
        shape=dims,
        dtype=hd,
        ir_dtype=ir_dt,
        torch_dtype=td,
        init=init,
        explicit_ir_dtype=explicit_ir,
        init_tag=tag,
    )


def make_randn_descriptor(shape: Sequence[int] | int, dtype: Any, *, seed: int = 0) -> TensorDescriptor:
    dims = normalize_shape(shape)
    ir_dt, hd, td, explicit_ir = normalize_descriptor_dtype(dtype)

    def _init() -> torch.Tensor:
        gen = torch.Generator().manual_seed(seed)
        if td in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
            return torch.randn(dims, dtype=td, generator=gen)
        return torch.randn(dims, dtype=torch.float32, generator=gen).to(td)

    return TensorDescriptor(
        shape=dims,
        dtype=hd,
        ir_dtype=ir_dt,
        torch_dtype=td,
        init=_init,
        explicit_ir_dtype=explicit_ir,
        init_tag=f"randn_s{seed}",
    )


def make_rand_descriptor(shape: Sequence[int] | int, dtype: Any, *, seed: int = 0) -> TensorDescriptor:
    dims = normalize_shape(shape)
    ir_dt, hd, td, explicit_ir = normalize_descriptor_dtype(dtype)

    def _init() -> torch.Tensor:
        gen = torch.Generator().manual_seed(seed)
        if td in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
            return torch.rand(dims, dtype=td, generator=gen)
        return torch.rand(dims, dtype=torch.float32, generator=gen).to(td)

    return TensorDescriptor(
        shape=dims,
        dtype=hd,
        ir_dtype=ir_dt,
        torch_dtype=td,
        init=_init,
        explicit_ir_dtype=explicit_ir,
        init_tag=f"rand_s{seed}",
    )


def make_randint_descriptor(
    low: int, high: int, shape: Sequence[int] | int, dtype: Any, *, seed: int = 0
) -> TensorDescriptor:
    if (
        not isinstance(low, int)
        or isinstance(low, bool)
        or not isinstance(high, int)
        or isinstance(high, bool)
    ):
        raise TypeError(f"st.randint low/high must be ints, got low={low!r}, high={high!r}")
    if low >= high:
        raise ValueError(f"st.randint requires low < high, got low={low}, high={high}")
    dims = normalize_shape(shape)
    ir_dt, hd, td, explicit_ir = normalize_descriptor_dtype(dtype)

    def _init() -> torch.Tensor:
        gen = torch.Generator().manual_seed(seed)
        if str(ir_dt) == "uint32" and high > (1 << 31):
            raw = torch.randint(low, high, dims, dtype=torch.int64, generator=gen)
            u32 = getattr(torch, "uint32", None)
            if isinstance(u32, torch.dtype):
                return (raw & 0xFFFFFFFF).to(u32).view(torch.int32)
        if str(ir_dt) == "uint16" and high > (1 << 15):
            raw = torch.randint(low, high, dims, dtype=torch.int64, generator=gen)
            u16 = getattr(torch, "uint16", None)
            if isinstance(u16, torch.dtype):
                return (raw & 0xFFFF).to(u16).view(torch.int16)
        if td in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
            return torch.randint(low, high, dims, dtype=td, generator=gen)
        return torch.randint(low, high, dims, dtype=torch.int64, generator=gen).to(td)

    return TensorDescriptor(
        shape=dims,
        dtype=hd,
        ir_dtype=ir_dt,
        torch_dtype=td,
        init=_init,
        explicit_ir_dtype=explicit_ir,
        init_tag=f"randint_{low}_{high}_s{seed}",
    )


def make_zeros_descriptor(shape: Sequence[int] | int, dtype: Any) -> TensorDescriptor:
    return make_tensor_descriptor(shape, dtype, init=None)


def make_ones_descriptor(shape: Sequence[int] | int, dtype: Any) -> TensorDescriptor:
    return make_tensor_descriptor(shape, dtype, init=1)


def make_full_descriptor(
    shape: Sequence[int] | int, fill_value: int | float | bool, dtype: Any
) -> TensorDescriptor:
    if not isinstance(fill_value, (int, float, bool)):
        raise TypeError(f"st.full fill_value must be int, float, or bool, got {fill_value!r}")
    return make_tensor_descriptor(shape, dtype, init=fill_value)


def make_empty_descriptor(shape: Sequence[int] | int, dtype: Any) -> TensorDescriptor:
    dims = normalize_shape(shape)
    ir_dt, hd, td, explicit_ir = normalize_descriptor_dtype(dtype)

    def _init() -> torch.Tensor:
        if td in _BYTE_REINTERPRET_TORCH_DTYPES:
            return torch.empty(dims, dtype=torch.uint8).view(td)
        return torch.empty(dims, dtype=td)

    return TensorDescriptor(
        shape=dims,
        dtype=hd,
        ir_dtype=ir_dt,
        torch_dtype=td,
        init=_init,
        explicit_ir_dtype=explicit_ir,
        init_tag="empty",
    )


def make_arange_descriptor(
    *bounds: int | float, dtype: Any, shape: Sequence[int] | int | None = None
) -> TensorDescriptor:
    if len(bounds) == 1:
        start, end, step = 0, bounds[0], 1
    elif len(bounds) == 2:
        start, end, step = bounds[0], bounds[1], 1
    elif len(bounds) == 3:
        start, end, step = bounds[0], bounds[1], bounds[2]
    else:
        raise TypeError(f"st.arange expected 1 to 3 positional bounds, got {len(bounds)}")
    if step == 0:
        raise ValueError("st.arange step must not be zero")

    if all(isinstance(b, int) and not isinstance(b, bool) for b in (start, end, step)):
        length = len(range(int(start), int(end), int(step)))
    else:
        span = (float(end) - float(start)) / float(step)
        length = 0 if span <= 0.0 else math.ceil(span)

    if shape is None:
        dims = (length,)
    else:
        dims = normalize_shape(shape)
        if math.prod(dims) != length:
            raise ValueError(
                f"st.arange with bounds {bounds!r} produces {length} elements, cannot reshape to {list(dims)}"
            )

    ir_dt, hd, td, explicit_ir = normalize_descriptor_dtype(dtype)

    def _init() -> torch.Tensor:
        if td in (
            torch.int8,
            torch.uint8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        ):
            out = torch.arange(start, end, step, dtype=td)
        elif any(isinstance(b, float) for b in (start, end, step)):
            out = torch.arange(start, end, step, dtype=torch.float32).to(td)
        else:
            out = torch.arange(start, end, step, dtype=torch.int64).to(td)
        return out.reshape(dims) if shape is not None else out

    arange_tag = (
        f"arange_{_sanitize_id_fragment(start)}_{_sanitize_id_fragment(end)}_{_sanitize_id_fragment(step)}"
    )
    return TensorDescriptor(
        shape=dims,
        dtype=hd,
        ir_dtype=ir_dt,
        torch_dtype=td,
        init=_init,
        explicit_ir_dtype=explicit_ir,
        init_tag=arange_tag,
    )


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------


_HEX_ADDR_RE = re.compile(r"0x[0-9a-fA-F]+")


def _sanitize_id_fragment(value: Any) -> str:
    return str(value).replace("/", "_").replace(" ", "")


def _feed_tensor_fingerprint(h: Any, tensor: torch.Tensor) -> None:
    with torch._C.DisableTorchFunction():
        shape = tuple(int(d) for d in tensor.shape)
        stride = tuple(int(s) for s in tensor.stride())
        h.update(f"tensor:{shape}:{stride}:{tensor.dtype}:{tensor.device.type}:".encode())
        if tensor.device.type == "cpu" and tensor.numel() > 0:
            flat_bytes = tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            h.update(hashlib.blake2s(flat_bytes, digest_size=8).digest())


def _feed_code_object(h: Any, code: Any, depth: int = 0) -> None:
    pos = tuple(code.co_positions()) if hasattr(code, "co_positions") else ()
    h.update(f"code:{Path(code.co_filename).name}:{code.co_firstlineno}:{pos}:".encode())
    h.update(code.co_code)
    for c in code.co_consts:
        if isinstance(c, (int, float, bool, str, bytes, type(None), tuple)):
            h.update(repr(c).encode())
        elif depth < 4 and hasattr(c, "co_code"):
            _feed_code_object(h, c, depth + 1)


def _feed_callable_code(h: Any, obj: Any, code: Any, feed: Any, depth: int) -> None:
    func_obj = getattr(obj, "__func__", obj)
    qual_name = getattr(func_obj, "__qualname__", getattr(func_obj, "__name__", ""))
    h.update(f"fn:{qual_name}:".encode())
    _feed_code_object(h, code)
    bound_self = getattr(obj, "__self__", None)
    if bound_self is not None and bound_self is not obj:
        h.update(b"self:")
        feed(bound_self, depth + 1)
    defaults = getattr(func_obj, "__defaults__", None)
    if defaults is not None:
        h.update(f"defaults:{len(defaults)}:".encode())
        for d in defaults:
            feed(d, depth + 1)
    kwdefaults = getattr(func_obj, "__kwdefaults__", None)
    if kwdefaults:
        h.update(f"kwdefaults:{len(kwdefaults)}:".encode())
        for k, v in sorted(kwdefaults.items()):
            h.update(f"{k}=".encode())
            feed(v, depth + 1)
    for cell in getattr(func_obj, "__closure__", None) or ():
        try:
            cell_val = cell.cell_contents
        except ValueError:
            h.update(b"<empty_cell>")
        else:
            if cell_val is not obj and cell_val is not func_obj:
                feed(cell_val, depth + 1)


def _instance_state(obj: Any) -> dict[str, Any] | None:
    state: dict[str, Any] = {}
    found = False
    obj_dict = getattr(obj, "__dict__", None)
    if isinstance(obj_dict, dict):
        state.update(obj_dict)
        found = True
    for cls in type(obj).__mro__:
        slots = cls.__dict__.get("__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for slot in slots:
            if slot in ("__dict__", "__weakref__"):
                continue
            found = True
            if hasattr(obj, slot):
                state[slot] = getattr(obj, slot)
    return state if found else None


def _feed_leaf_or_singleton(h: Any, obj: Any) -> bool:
    if isinstance(obj, types.ModuleType):
        h.update(f"module:{obj.__name__}".encode())
        return True
    if isinstance(obj, type):
        h.update(f"type:{obj.__module__}.{obj.__qualname__}".encode())
        return True
    if isinstance(obj, enum.Enum):
        h.update(f"enum:{type(obj).__module__}.{type(obj).__qualname__}.{obj.name}".encode())
        return True
    if isinstance(obj, os.PathLike):
        h.update(f"path:{os.fspath(obj)}".encode())
        return True
    if isinstance(obj, JITFunction):
        h.update(f"jit:{obj._func.__module__}.{obj._func.__qualname__}".encode())
        return True
    if isinstance(obj, torch.Generator):
        h.update(f"torch_gen:{obj.initial_seed()}".encode())
        return True
    if isinstance(obj, (torch.dtype, torch.device, _CoreDataType)):
        h.update(f"meta:{type(obj).__qualname__}:{obj}".encode())
        return True
    return False


def _feed_container(h: Any, obj: Any, feed: Any, depth: int) -> bool:
    if isinstance(obj, functools.partial):
        h.update(b"partial:")
        feed(obj.func, depth + 1)
        for arg in obj.args:
            feed(arg, depth + 1)
        for k, v in sorted((obj.keywords or {}).items()):
            h.update(f"{k}=".encode())
            feed(v, depth + 1)
        return True
    if isinstance(obj, (tuple, list)):
        h.update(f"{type(obj).__name__}:{len(obj)}:".encode())
        for item in obj:
            feed(item, depth + 1)
        return True
    if isinstance(obj, (set, frozenset)):
        h.update(f"{type(obj).__name__}:{len(obj)}:".encode())
        for item in sorted(obj, key=lambda x: (type(x).__qualname__, repr(x))):
            feed(item, depth + 1)
        return True
    if isinstance(obj, dict):
        h.update(f"dict:{len(obj)}:".encode())
        for k, v in sorted(obj.items(), key=lambda kv: (type(kv[0]).__qualname__, repr(kv[0]))):
            feed(k, depth + 1)
            feed(v, depth + 1)
        return True
    return False


def _feed_object_fallback(h: Any, obj: Any, feed: Any, depth: int) -> None:
    bound_self = getattr(obj, "__self__", None)
    if bound_self is not None and bound_self is not obj:
        qual = getattr(obj, "__qualname__", getattr(obj, "__name__", ""))
        h.update(f"builtin_method:{qual}:".encode())
        feed(bound_self, depth + 1)
        return
    if isinstance(obj, types.BuiltinFunctionType):
        h.update(f"builtin_fn:{getattr(obj, '__module__', '')}.{obj.__qualname__}".encode())
        return
    state = _instance_state(obj)
    if state is not None:
        h.update(f"obj:{type(obj).__module__}.{type(obj).__qualname__}:".encode())
        call_code = getattr(getattr(type(obj), "__call__", None), "__code__", None)
        if callable(obj) and call_code is not None:
            _feed_code_object(h, call_code)
        for k, v in sorted(state.items()):
            h.update(f"{k}=".encode())
            feed(v, depth + 1)
        return
    h.update(f"{type(obj).__qualname__}:{_HEX_ADDR_RE.sub('0xADDR', repr(obj))}".encode())


def _callable_cache_tag(fn: Any) -> str:
    """Return a deterministic xdist-safe fingerprint for a lazy callable without invoking it."""
    h = hashlib.blake2s(digest_size=6)
    active_ids: set[int] = set()
    budget = 128

    def _feed(obj: Any, depth: int = 0) -> None:
        nonlocal budget
        if budget <= 0 or depth > 6:
            h.update(type(obj).__qualname__.encode())
            return
        budget -= 1
        if isinstance(obj, (int, float, bool, str, bytes, type(None))):
            h.update(f"{type(obj).__name__}:{obj!r}".encode())
            return
        if isinstance(obj, TensorDescriptor):
            h.update(f"td:{obj.shape}:{obj.dtype_tag}:{obj.init_tag}".encode())
            return
        if isinstance(obj, torch.Tensor):
            _feed_tensor_fingerprint(h, obj)
            return
        if _feed_leaf_or_singleton(h, obj):
            return
        oid = id(obj)
        if oid in active_ids:
            h.update(b"<cycle>")
            return
        active_ids.add(oid)
        try:
            if _feed_container(h, obj, _feed, depth):
                return
            code = getattr(obj, "__code__", None)
            if code is not None:
                _feed_callable_code(h, obj, code, _feed, depth)
                return
            _feed_object_fallback(h, obj, _feed, depth)
        finally:
            active_ids.discard(oid)

    _feed(fn)
    qual = getattr(fn, "__name__", None) or type(fn).__name__
    clean_qual = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in str(qual)).strip("_") or "fn"
    return f"fn_{clean_qual}_{h.hexdigest()}"


def _format_input_value_tag(name: str, value: Any) -> str:
    if isinstance(value, torch.Tensor):
        desc = make_zeros_descriptor(tuple(value.shape), value.dtype)
        shape = "x".join(str(d) for d in desc.shape)
        th = hashlib.blake2s(digest_size=4)
        _feed_tensor_fingerprint(th, value)
        return f"{name}_{shape}_{desc.dtype_tag}_{th.hexdigest()}"
    if isinstance(value, TensorDescriptor):
        shape = "x".join(str(d) for d in value.shape)
        tag = f"{name}_{shape}_{value.dtype_tag}"
        if value.init_tag:
            tag = f"{tag}_{value.init_tag}"
        return tag
    if callable(value) and not isinstance(value, type):
        return f"{name}_{_callable_cache_tag(value)}"
    return f"{name}_{type(value).__name__}_{_sanitize_id_fragment(value)}"


class JitKernel:
    """A ``@pl.jit`` entry specialized from named lazy ``inputs`` or signature annotations."""

    def __init__(self, entry: Any, *, inputs: Any = None):
        if not isinstance(entry, JITFunction):
            raise TypeError(
                f"JitKernel expects a @pl.jit function, got {type(entry).__name__}. "
                "Use ProgramKernel for a @pl.program class or IRKernel for an ir.Program."
            )
        self.entry: JITFunction = entry
        self.inputs = inputs
        self._cached_program: Any | None = None
        self._static_param_map(self.inputs)

    def _static_param_map(self, source_inputs: Any) -> dict[str, Any]:
        """Extract static per-parameter entries without invoking lazy callables."""
        from pypto.jit._arguments import constexpr_params  # noqa: PLC0415

        if source_inputs is None or callable(source_inputs):
            return {}
        names = self.entry.param_names
        if isinstance(source_inputs, (list, tuple)):
            hint = f"inputs={{'{names[0]}': ...}}" if names else "inputs={...}"
            raise TypeError(
                f"JitKernel({self.entry.__name__}): positional sequence inputs=[...] / inputs=(...) are not "
                f"supported; pass a dict keyed by parameter names (e.g. {hint}) or a dict-returning callable"
            )
        if isinstance(source_inputs, dict):
            known = set(names)
            constexpr_set = set(constexpr_params(self.entry._func))
            bound: dict[str, Any] = {}
            for key, val in source_inputs.items():
                if isinstance(key, str):
                    if key not in known:
                        raise ValueError(
                            f"JitKernel({self.entry.__name__}): unknown input parameter {key!r}; "
                            f"expected subset of {list(names)}"
                        )
                    if key in constexpr_set and callable(val) and not isinstance(val, type):
                        raise ValueError(
                            f"JitKernel({self.entry.__name__}): pl.constexpr parameter {key!r} must be "
                            "passed as a static compile-time value in inputs={...}, not a lazy callable"
                        )
                    bound[key] = val
                elif isinstance(key, tuple):
                    if not key or not all(isinstance(k, str) for k in key):
                        raise TypeError(
                            f"JitKernel({self.entry.__name__}): tuple input keys must be non-empty tuples of "
                            f"parameter names, got {key!r}"
                        )
                    unknown = [k for k in key if k not in known]
                    if unknown:
                        raise ValueError(
                            f"JitKernel({self.entry.__name__}): unknown parameter(s) {unknown} "
                            f"in key {key!r}; expected subset of {list(names)}"
                        )
                    if not callable(val):
                        raise TypeError(
                            f"JitKernel({self.entry.__name__}): value for tuple key {key!r} must be a "
                            f"zero-arg callable, got {type(val).__name__}"
                        )
                    constexpr_in_tuple = [k for k in key if k in constexpr_set]
                    if constexpr_in_tuple:
                        raise ValueError(
                            f"JitKernel({self.entry.__name__}): pl.constexpr parameter(s) "
                            f"{constexpr_in_tuple} cannot be deferred inside tuple key {key!r}; "
                            "pass pl.constexpr values as static dict keys"
                        )
                else:
                    raise TypeError(
                        f"JitKernel({self.entry.__name__}): dict input keys must be str or tuple[str, ...], "
                        f"got {type(key).__name__}"
                    )
            return bound
        raise TypeError(
            f"JitKernel({self.entry.__name__}): inputs must be None, dict, or a dict-returning callable; "
            f"got {type(source_inputs).__name__}"
        )

    def _can_specialize_from_signature(self, bound: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        """Check if ``entry.specialize(**constexpr_kwargs)`` can run without meta tensors."""
        from pypto.jit._arguments import constexpr_params, resolve_annotation  # noqa: PLC0415
        from pypto.jit.specializer import func_name_lookup  # noqa: PLC0415
        from pypto.language.typing.array import Array  # noqa: PLC0415
        from pypto.language.typing.constexpr import ConstexprMarker  # noqa: PLC0415
        from pypto.language.typing.dynamic import DynVar  # noqa: PLC0415
        from pypto.language.typing.scalar import Scalar  # noqa: PLC0415
        from pypto.language.typing.tensor import Tensor  # noqa: PLC0415

        sig = inspect.signature(self.entry._func)
        ann_ns = func_name_lookup(self.entry._func)
        constexpr_set = set(constexpr_params(self.entry._func))
        constexpr_kwargs: dict[str, Any] = {}

        for name in self.entry.param_names:
            param = sig.parameters[name]
            ann = resolve_annotation(param.annotation, ann_ns)
            if name in constexpr_set or isinstance(ann, ConstexprMarker):
                if name in bound:
                    constexpr_kwargs[name] = bound[name]
                elif param.default is inspect.Parameter.empty:
                    return False, {}
                continue
            if isinstance(ann, Array) and isinstance(ann.dtype, Tensor):
                # HOST arrays carry their full element specification in the signature.
                continue
            if isinstance(ann, Tensor):
                if ann.shape is None or ann.dtype is None:
                    return False, {}
                # Verify static dims match if a TensorDescriptor was also given.
                val = bound.get(name)
                if isinstance(val, TensorDescriptor):
                    if len(val.shape) != len(ann.shape):
                        return False, {}
                    for d_actual, d_ann in zip(val.shape, ann.shape, strict=True):
                        if not isinstance(d_ann, DynVar) and int(d_ann) != d_actual:
                            return False, {}
                continue
            if isinstance(ann, (Scalar, _CoreDataType)):
                continue
            return False, {}
        if "config" in constexpr_kwargs:
            return False, {}
        return True, constexpr_kwargs

    def build_program(self) -> Any:
        with program_build_lock:
            if self._cached_program is not None:
                return self._cached_program

            bound = self._static_param_map(self.inputs)
            can_sig, constexpr_kwargs = self._can_specialize_from_signature(bound)
            if can_sig:
                self._cached_program = self.entry.specialize(**constexpr_kwargs)
                return self._cached_program

            self._cached_program = self._specialize_with_meta(bound)
            return self._cached_program

    def _meta_tensor_arg(
        self,
        name: str,
        ann: Any,
        bound: dict[str, Any],
        annotated_packed_dtypes: dict[str, Any],
        ir_dtype_overrides: dict[str, _CoreDataType],
    ) -> torch.Tensor:
        from pypto.language.typing.dynamic import DynVar  # noqa: PLC0415
        from pypto.language.typing.tensor import Tensor  # noqa: PLC0415

        val = bound.get(name)
        if isinstance(val, torch.Tensor):
            val = make_zeros_descriptor(tuple(val.shape), val.dtype)
        if isinstance(val, TensorDescriptor):
            if isinstance(ann, Tensor) and ann.dtype is not None:
                if not is_carrier_compatible(ann.dtype, val.torch_dtype):
                    raise ValueError(
                        f"JitKernel({self.entry.__name__}): parameter {name!r} annotated with dtype "
                        f"{ann.dtype}, got incompatible input dtype {val.ir_dtype}"
                    )
                if name not in annotated_packed_dtypes:
                    ir_dtype_overrides[name] = ann.dtype
            elif val.explicit_ir_dtype is not None and name not in annotated_packed_dtypes:
                ir_dtype_overrides[name] = val.explicit_ir_dtype
            return torch.empty(val.shape, dtype=val.meta_torch_dtype, device="meta")
        if isinstance(ann, Tensor) and ann.shape is not None and ann.dtype is not None:
            extents = tuple(1 if isinstance(d, DynVar) else int(d) for d in ann.shape)
            desc = make_zeros_descriptor(extents, ann.dtype)
            if name not in annotated_packed_dtypes:
                ir_dtype_overrides[name] = ann.dtype
            return torch.empty(extents, dtype=desc.meta_torch_dtype, device="meta")
        if callable(val):
            raise ValueError(
                f"JitKernel({self.entry.__name__}): unannotated tensor parameter {name!r} cannot use a bare "
                "callable because compile-time specialization requires static shape and dtype metadata; "
                "wrap it in st.tensor(shape, dtype, init=...) instead"
            )
        if callable(self.inputs):
            raise ValueError(
                f"JitKernel({self.entry.__name__}): unannotated tensor parameter {name!r} cannot use a "
                "top-level lazy inputs=callable because compile-time specialization requires static "
                "shape and dtype metadata; pass inputs={...} with TensorDescriptors (e.g. "
                "st.tensor(shape, dtype, init=...) or sibling descriptor + tuple-key factory)"
            )
        raise ValueError(
            f"JitKernel({self.entry.__name__}): unannotated tensor parameter {name!r} requires a "
            "TensorDescriptor (e.g. st.randn(shape, dtype) / st.zeros(shape, dtype) / "
            "st.tensor(shape, dtype, init=...)) in inputs="
        )

    @staticmethod
    def _meta_scalar_arg(
        name: str,
        param: inspect.Parameter,
        ann: Any,
        bound: dict[str, Any],
        scalar_dtype_strs: dict[str, str],
    ) -> Any:
        from pypto.language.typing.scalar import RUNTIME, Scalar  # noqa: PLC0415

        default_val = param.default if param.default is not inspect.Parameter.empty else None
        val = bound.get(name, default_val)
        if val is not RUNTIME and val is not None and not callable(val):
            return val
        s_dt = ann.dtype if isinstance(ann, Scalar) else (ann if isinstance(ann, _CoreDataType) else None)
        is_float = scalar_dtype_strs.get(name) == "pl.FP32" or (
            s_dt is not None and str(s_dt) in {"fp16", "fp32", "fp64", "bfloat16"}
        )
        return 0.0 if is_float else 0

    def _specialize_with_meta(self, bound: dict[str, Any]) -> Any:
        import pypto.language as pl  # noqa: PLC0415
        from pypto.jit._arguments import (  # noqa: PLC0415
            constexpr_params,
            param_dtypes,
            resolve_annotation,
        )
        from pypto.jit.specializer import _classify_params, func_name_lookup  # noqa: PLC0415
        from pypto.language.typing.tensor import Tensor  # noqa: PLC0415

        sig = inspect.signature(self.entry._func)
        ann_ns = func_name_lookup(self.entry._func)
        _, _, tensor_params, scalar_dtype_strs, _ = _classify_params(
            self.entry._func if isinstance(self.entry._func, ast.AST) else _func_ast(self.entry._func)
        )
        tensor_set = set(tensor_params)
        constexpr_set = set(constexpr_params(self.entry._func))
        annotated_packed_dtypes = param_dtypes(self.entry._func)

        spec_kwargs: dict[str, Any] = {}
        ir_dtype_overrides: dict[str, _CoreDataType] = {}

        for name in self.entry.param_names:
            param = sig.parameters[name]
            ann = resolve_annotation(param.annotation, ann_ns)

            if name in constexpr_set:
                if name in bound:
                    spec_kwargs[name] = bound[name]
                elif param.default is not inspect.Parameter.empty:
                    spec_kwargs[name] = param.default
                else:
                    raise ValueError(
                        f"JitKernel({self.entry.__name__}): missing constexpr parameter {name!r} in inputs="
                    )
            elif name in tensor_set or isinstance(ann, Tensor) or ann is Tensor:
                spec_kwargs[name] = self._meta_tensor_arg(
                    name, ann, bound, annotated_packed_dtypes, ir_dtype_overrides
                )
            else:
                spec_kwargs[name] = self._meta_scalar_arg(name, param, ann, bound, scalar_dtype_strs)

        spec_args = tuple(spec_kwargs[name] for name in self.entry.param_names)
        if not ir_dtype_overrides:
            return self.entry.specialize(*spec_args)

        specialization, _ = self.entry._resolve_specialization(spec_args, {}, allow_signature_mode=False)
        patched_meta = dict(specialization.tensor_meta)
        for name, ir_dt in ir_dtype_overrides.items():
            if name in patched_meta and patched_meta[name].dtype != ir_dt:
                patched_meta[name] = dataclasses.replace(patched_meta[name], dtype=ir_dt)
        return self.entry._compile_to_program(
            patched_meta,
            specialization.scalar_dtypes,
            specialization.constexpr_values,
            specialization.per_func_dyn,
            pl,
        )

    def cache_id(self) -> str:
        """Deterministic collection-time identity without invoking callables or Torch."""
        parts = [self.entry.__name__]
        if callable(self.inputs):
            parts.append(_callable_cache_tag(self.inputs))
            return _bound_cache_id("__".join(parts))
        bound = self._static_param_map(self.inputs)
        for name in self.entry.param_names:
            if name not in bound:
                continue
            parts.append(_format_input_value_tag(name, bound[name]))
        if isinstance(self.inputs, dict):
            for key in sorted(
                (k for k in self.inputs if isinstance(k, tuple)),
                key=lambda tk: ",".join(tk),
            ):
                parts.append(f"{'_'.join(key)}_{_callable_cache_tag(self.inputs[key])}")
        return _bound_cache_id("__".join(parts))

    def __repr__(self) -> str:
        return f"JitKernel({self.entry.__name__})"


_MAX_CACHE_ID_BYTES = 140


def _bound_cache_id(raw: str, *, max_bytes: int = _MAX_CACHE_ID_BYTES) -> str:
    """Keep auto-derived cache IDs well below filesystem ``NAME_MAX`` (255 bytes)."""
    encoded = raw.encode("utf-8")
    if len(encoded) <= max_bytes:
        return raw
    digest = hashlib.blake2s(encoded, digest_size=8).hexdigest()
    prefix_budget = max_bytes - len(digest) - 2
    prefix = encoded[:prefix_budget].decode("utf-8", errors="ignore").rstrip("_")
    return f"{prefix}__{digest}"


class ProgramKernel:
    """A ``@pl.program`` class (or a zero-argument factory returning a program or ``@pl.jit`` entry)."""

    def __init__(self, program: Any, *, name: str | None = None, inputs: Any = None):
        if program is None:
            raise ValueError("ProgramKernel requires a @pl.program class or a factory returning one")
        self.program = program
        self.inputs = inputs
        self._explicit_name = name
        self._name = (
            name
            or getattr(program, "__name__", None)
            or getattr(program, "name", None)
            or type(program).__name__
        )
        self._cached_program: Any | None = None
        self._resolved_jit: JitKernel | None = None

    @property
    def resolved_jit(self) -> JitKernel | None:
        """Return the inner :class:`JitKernel` when a factory produced a ``JITFunction``."""
        return self._resolved_jit

    def build_program(self) -> Any:
        is_factory = callable(self.program) and not isinstance(self.program, (type, JITFunction))
        with program_build_lock:
            if self._cached_program is None:
                built = self.program() if is_factory else self.program
                if built is None:
                    raise ValueError(f"ProgramKernel({self._name}) factory returned None")
                if isinstance(built, JITFunction):
                    self._resolved_jit = JitKernel(built, inputs=self.inputs)
                    built = self._resolved_jit.build_program()
                self._cached_program = built
            return self._cached_program

    def cache_id(self) -> str:
        if self._explicit_name is not None or self.inputs is None:
            return self._name
        parts = [self._name]
        if callable(self.inputs):
            parts.append(_callable_cache_tag(self.inputs))
            return "__".join(parts)
        if isinstance(self.inputs, dict):
            for key in sorted(k for k in self.inputs if isinstance(k, str)):
                parts.append(_format_input_value_tag(key, self.inputs[key]))
            for key in sorted(
                (k for k in self.inputs if isinstance(k, tuple) and all(isinstance(s, str) for s in k)),
                key=lambda tk: ",".join(tk),
            ):
                parts.append(f"{'_'.join(key)}_{_callable_cache_tag(self.inputs[key])}")
        return "__".join(parts)

    def __repr__(self) -> str:
        return f"ProgramKernel({self._name})"


class IRKernel:
    """An already-built ``ir.Program`` -- parser round-trips, hand-built IR."""

    def __init__(self, program: Any, *, name: str):
        if program is None:
            raise ValueError("IRKernel requires an ir.Program")
        self.program = program
        self._name = name

    def build_program(self) -> Any:
        return self.program

    def cache_id(self) -> str:
        return self._name

    def __repr__(self) -> str:
        return f"IRKernel({self._name})"


def _func_ast(func: Any) -> Any:
    from pypto.jit._ast_analysis import get_func_def  # noqa: PLC0415

    return get_func_def(func)


def _unpack_tuple_callable(keys: tuple[str, ...], produced: Any) -> dict[str, Any]:
    if isinstance(produced, dict):
        missing = [k for k in keys if k not in produced]
        if missing:
            raise ValueError(f"Tuple input callable for {keys!r} did not return key(s) {missing}")
        return {k: produced[k] for k in keys}
    if isinstance(produced, (list, tuple)):
        if len(produced) != len(keys):
            raise ValueError(
                f"Tuple input callable for {keys!r} returned {len(produced)} values, expected {len(keys)}"
            )
        return dict(zip(keys, produced, strict=True))
    raise TypeError(
        f"Tuple input callable for {keys!r} must return a sequence or dict, got {type(produced).__name__}"
    )


__all__ = [
    "IRKernel",
    "JitKernel",
    "KernelSource",
    "ProgramKernel",
    "TensorDescriptor",
    "coerce_carrier_tensor",
    "datatype_from_torch",
    "harness_datatype_for_ir",
    "is_carrier_compatible",
    "make_arange_descriptor",
    "make_empty_descriptor",
    "make_full_descriptor",
    "make_ones_descriptor",
    "make_rand_descriptor",
    "make_randint_descriptor",
    "make_randn_descriptor",
    "make_tensor_descriptor",
    "make_zeros_descriptor",
    "normalize_descriptor_dtype",
    "normalize_shape",
    "program_build_lock",
]
