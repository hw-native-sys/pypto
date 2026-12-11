# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Type utilities and wrappers for PyPTO IR."""

from collections.abc import Sequence

from pypto.pypto_core import DataType
from pypto.pypto_core.ir import (
    CompactMode,
    DistributedTensorType,
    Expr,
    MemorySpace,
    MemRef,
    PadValue,
    TensorLayout,
    TensorType,
    TileLayout,
    TileType,
    TupleType,
    Type,
)
from pypto.pypto_core.ir import (
    TensorView as _TensorViewBase,
)
from pypto.pypto_core.ir import (
    TileView as _TileViewBase,
)

from .utils import _normalize_expr


def _merge_annotation_metadata(annotation: Type, inferred: Type) -> Type:
    """Fill omitted metadata from inference without changing annotated value types.

    Callers validate type kinds, shapes, and dtypes separately. Omitted views and
    memory spaces inherit inference. Allocation annotations, including their
    absence, remain exact. Tuple DAGs are merged once per type pair.
    """
    cache: dict[tuple[int, int], tuple[Type, Type, Type]] = {}

    def merge(ann: Type, inf: Type) -> Type:
        key = (id(ann), id(inf))
        if key in cache:
            return cache[key][2]
        result = ann
        if type(ann) is not type(inf):
            return ann
        if isinstance(ann, TupleType) and isinstance(inf, TupleType):
            if len(ann.types) == len(inf.types):
                result = TupleType([merge(a, i) for a, i in zip(ann.types, inf.types)])
        elif isinstance(ann, TileType) and isinstance(inf, TileType):
            result = TileType(
                ann.shape,
                ann.dtype,
                ann.memref,
                ann.tile_view if ann.tile_view is not None else inf.tile_view,
                ann.memory_space if ann.memory_space is not None else inf.memory_space,
            )
        elif isinstance(ann, TensorType) and isinstance(inf, TensorType):
            memref = ann.memref
            view = ann.tensor_view if ann.tensor_view is not None else inf.tensor_view
            if isinstance(ann, DistributedTensorType) and isinstance(inf, DistributedTensorType):
                window = ann.window_buffer
                result = DistributedTensorType(ann.shape, ann.dtype, memref, view, window)
            else:
                result = TensorType(ann.shape, ann.dtype, memref, view)
        cache[key] = (ann, inf, result)
        return result

    return merge(annotation, inferred)


# Store the original native __init__
_native_tensor_type_init = TensorType.__init__
_native_tile_type_init = TileType.__init__

# Longer prefixes first so mem_leftscale_ does not match mem_left_.
# Names come from MemorySpaceToString().lower() (e.g. LeftScale -> leftscale).
_MEMREF_NAME_PREFIX_TO_SPACE = {
    "mem_ddr_": MemorySpace.DDR,
    "mem_vec_": MemorySpace.Vec,
    "mem_mat_": MemorySpace.Mat,
    "mem_leftscale_": MemorySpace.LeftScale,
    "mem_rightscale_": MemorySpace.RightScale,
    "mem_scaling_": MemorySpace.Scaling,
    "mem_left_": MemorySpace.Left,
    "mem_right_": MemorySpace.Right,
    "mem_acc_": MemorySpace.Acc,
    "mem_bias_": MemorySpace.Bias,
}


def _infer_tile_memory_space_from_memref(memref: MemRef | None) -> MemorySpace | None:
    if memref is None:
        return None
    for prefix, memory_space in _MEMREF_NAME_PREFIX_TO_SPACE.items():
        if memref.name_hint.startswith(prefix):
            return memory_space
    return None


def _tensor_type_init_wrapper(
    self: TensorType,
    shape: Sequence[int | Expr],
    dtype: DataType,
    memref: MemRef | None = None,
    tensor_view: _TensorViewBase | None = None,
):
    """Forward raw shape extents to TensorType's native validator.

    Args:
        shape: Shape dimensions as a sequence of integers or Expr nodes.
               The native constructor validates elements and converts integers to INDEX constants.
        dtype: Element data type
        memref: Optional memory reference
        tensor_view: Optional tensor view information
    """
    # Pre-normalization would turn bool/float into Exprs before native validation.
    _native_tensor_type_init(self, shape, dtype, memref, tensor_view)


def _tile_type_init_wrapper(
    self: TileType,
    shape: Sequence[int | Expr],
    dtype: DataType,
    memref: MemRef | None = None,
    tile_view: _TileViewBase | None = None,
    memory_space: MemorySpace | None = None,
):
    """Forward raw shape extents while preserving Tile memory-space inference.

    Args:
        shape: Shape dimensions as a sequence of integers or Expr nodes.
               The native constructor validates elements and converts integers to INDEX constants.
        dtype: Element data type
        memref: Optional memory reference
        tile_view: Optional tile view information
        memory_space: Optional memory space
    """
    if memref is not None and memory_space is None:
        memory_space = _infer_tile_memory_space_from_memref(memref)
    _native_tile_type_init(self, shape, dtype, memref, tile_view, memory_space)


# Python versions differ in whether nanobind construction uses these patched
# initializers. Both paths leave shape validation to the native constructor.
TensorType.__init__ = _tensor_type_init_wrapper

TileType.__init__ = _tile_type_init_wrapper


def _normalize_seq(seq: Sequence[Expr | int] | None) -> list[Expr]:
    """Normalize a sequence of Expr, int, or Scalar/DynVar to a list of Expr."""
    from pypto.language.typing.scalar import Scalar  # noqa: PLC0415  # lazy: circular import

    if not seq:
        return []
    result: list[Expr] = []
    for v in seq:
        if isinstance(v, int):
            result.append(_normalize_expr(v))
        elif isinstance(v, Scalar):
            result.append(v.unwrap())
        else:
            result.append(v)
    return result


class _TensorViewMeta(type):
    """Metaclass for TensorView.

    __instancecheck__ makes isinstance(c++_instance, TensorView) return True
    for instances created by C++ code (which return _TensorViewBase, not our subclass).
    __call__ normalizes mixed int/Expr arguments before construction.
    """

    def __instancecheck__(cls, instance: object) -> bool:
        return isinstance(instance, _TensorViewBase)

    def __call__(
        cls,
        stride: Sequence[Expr | int] | None = None,
        layout: TensorLayout | None = None,
        valid_shape: Sequence[Expr | int] | None = None,
        pad: PadValue = PadValue.null,
        c0: int | None = None,
    ) -> "_TensorViewBase":
        if stride is None and layout is None and valid_shape is None and pad == PadValue.null and c0 is None:
            return _TensorViewBase()
        if layout is None:
            raise ValueError("layout is required when stride, valid_shape, or pad is provided")
        return _TensorViewBase(_normalize_seq(stride), layout, _normalize_seq(valid_shape), pad, c0)


class TensorView(metaclass=_TensorViewMeta):
    """TensorView factory: accepts Expr or int in stride/valid_shape."""


class _AnnotationTileView(_TileViewBase):
    """Native-compatible view retaining which annotation layout fields were supplied.

    Native views are immutable values and cannot store Python attributes. Keep
    constructor provenance on this private Python subclass until annotation
    conversion consumes it; it is not part of IR equality or hashing.
    """

    _explicit_layout_fields: frozenset[str]


class _TileViewMeta(type):
    """Metaclass for TileView.

    __instancecheck__ makes isinstance(c++_instance, TileView) return True
    for instances created by C++ code (which return _TileViewBase, not our subclass).
    __call__ normalizes mixed int/Expr arguments before construction.
    """

    def __instancecheck__(cls, instance: object) -> bool:
        return isinstance(instance, _TileViewBase)

    def __call__(
        cls,
        valid_shape: Sequence[Expr | int] | None = None,
        stride: Sequence[Expr | int] | None = None,
        start_offset: Expr | int | None = None,
        blayout: TileLayout | None = None,
        slayout: TileLayout | None = None,
        fractal: int | None = None,
        pad: PadValue = PadValue.null,
        compact: CompactMode = CompactMode.null,
    ) -> "_TileViewBase":
        if isinstance(start_offset, int):
            start_offset = _normalize_expr(start_offset)
        view = _AnnotationTileView(
            _normalize_seq(valid_shape),
            _normalize_seq(stride),
            start_offset,
            TileLayout.row_major if blayout is None else blayout,
            TileLayout.none_box if slayout is None else slayout,
            512 if fractal is None else fractal,
            pad,
            compact,
        )
        # A value equal to a bare default can still override the enclosing
        # tile's memory-space/shape default, e.g. fractal=512 in Mem.Acc.
        view._explicit_layout_fields = frozenset(
            name
            for name, value in (("blayout", blayout), ("slayout", slayout), ("fractal", fractal))
            if value is not None
        )
        return view


class TileView(metaclass=_TileViewMeta):
    """TileView factory: accepts Expr or int in valid_shape/stride."""


__all__ = ["TensorType", "TileType", "TensorView", "TileView", "_merge_annotation_metadata"]
