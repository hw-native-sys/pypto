# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Type stubs for PyPTO IR (Intermediate Representation) module."""

import enum
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final, overload

from pypto import DataType

if TYPE_CHECKING:
    from pypto.language.typing.scalar import Scalar

class Span:
    """Source location information tracking file, line, and column positions."""

    filename: Final[str]
    """Source filename."""

    begin_line: Final[int]
    """Beginning line (1-indexed)."""

    begin_column: Final[int]
    """Beginning column (1-indexed)."""

    end_line: Final[int]
    """Ending line (1-indexed)."""

    end_column: Final[int]
    """Ending column (1-indexed)."""

    def __init__(
        self,
        filename: str,
        begin_line: int,
        begin_column: int,
        end_line: int = -1,
        end_column: int = -1,
    ) -> None:
        """Create a source span.

        Args:
            filename: Source filename
            begin_line: Beginning line (1-indexed)
            begin_column: Beginning column (1-indexed)
            end_line: Ending line (1-indexed, -1 means unknown)
            end_column: Ending column (1-indexed, -1 means unknown)
        """

    def to_string(self) -> str:
        """Convert span to string representation.

        Returns:
            String in format "filename:begin_line:begin_column"
        """

    def is_valid(self) -> bool:
        """Check if the span has valid coordinates.

        Returns:
            True if all line/column numbers are positive
        """

    @staticmethod
    def unknown() -> Span:
        """Create an unknown/invalid span for cases where source location is unavailable.

        Returns:
            Span with empty filename and invalid coordinates
        """

    def __repr__(self) -> str: ...
    def __str__(self) -> str: ...

class Op:
    """Represents callable operations in the IR."""

    name: Final[str]
    """Operation name."""

    def __init__(self, name: str) -> None:
        """Create an operation with the given name.

        Args:
            name: Operation name
        """

    def get_attr(self, key: str) -> str | int | bool:
        """Get an attribute value (automatically determines type).

        Args:
            key: Attribute key

        Returns:
            The attribute value (str, int, or bool)

        Raises:
            RuntimeError: If attribute doesn't exist or has unsupported type
        """

    def has_attr(self, key: str) -> bool:
        """Check if an attribute exists.

        Args:
            key: Attribute key

        Returns:
            True if the attribute exists
        """

    def get_attr_keys(self) -> list[str]:
        """Get all attribute keys.

        Returns:
            List of all attribute keys
        """

class GlobalVar(Op):
    """Global variable reference for functions in a program.

    Can be used in Call expressions to invoke functions within the same program.
    The name of the GlobalVar should match the name of the function it references.
    """

    def __init__(self, name: str) -> None:
        """Create a global variable reference with the given name.

        Args:
            name: GlobalVar name (should match the function name)
        """

class IRNode:
    """Base class for all IR nodes."""

    span: Final[Span]
    """Source location of this IR node."""

    def same_as(self, other: IRNode) -> bool:
        """Check if this IR node is the same as another IR node."""

    def as_python(self, prefix: str = "pl", concise: bool = False, format: bool = True) -> str:
        """Convert to Python-style string representation.

        Args:
            prefix: Module prefix (default ``pl``). ``pld`` is reserved for
                ``pypto.language.distributed`` when printing a Program.
            concise: If true, omit intermediate type annotations (default false)
            format: If true, apply registered format callback (default true)

        Returns:
            Python-style string representation

        Raises:
            ValueError: If ``prefix="pld"`` is used to print a Program
        """

class Expr(IRNode):
    """Base class for all expressions."""

    type: Final[Type]
    """Type of the expression result."""

    # Binary operators (only work with ScalarType)
    def __add__(self, other: ScalarExprType) -> Expr:
        """Addition operator (self + other). Only works with ScalarType variables."""

    def __sub__(self, other: ScalarExprType) -> Expr:
        """Subtraction operator (self - other). Only works with ScalarType variables."""

    def __mul__(self, other: ScalarExprType) -> Expr:
        """Multiplication operator (self * other). Only works with ScalarType variables."""

    def __truediv__(self, other: ScalarExprType) -> Expr:
        """Division operator (self / other). Only works with ScalarType variables."""

    def __floordiv__(self, other: ScalarExprType) -> Expr:
        """Floor division operator (self // other). Only works with ScalarType variables."""

    def __mod__(self, other: ScalarExprType) -> Expr:
        """Modulo operator (self % other). Only works with ScalarType variables."""

    def __pow__(self, other: ScalarExprType) -> Expr:
        """Power operator (self ** other). Only works with ScalarType variables."""

    # Comparison operators (only work with ScalarType)
    def __eq__(self, other: ScalarExprType) -> Expr:  # type: ignore[override]
        """Equality operator (self == other). Only works with ScalarType variables."""

    def __ne__(self, other: ScalarExprType) -> Expr:  # type: ignore[override]
        """Inequality operator (self != other). Only works with ScalarType variables."""

    def __lt__(self, other: ScalarExprType) -> Expr:
        """Less than operator (self < other). Only works with ScalarType variables."""

    def __le__(self, other: ScalarExprType) -> Expr:
        """Less than or equal operator (self <= other). Only works with ScalarType variables."""

    def __gt__(self, other: ScalarExprType) -> Expr:
        """Greater than operator (self > other). Only works with ScalarType variables."""

    def __ge__(self, other: ScalarExprType) -> Expr:
        """Greater than or equal operator (self >= other). Only works with ScalarType variables."""

    # Bitwise operators (only work with ScalarType)
    def __and__(self, other: ScalarExprType) -> Expr:
        """Bitwise and operator (self & other). Only works with ScalarType variables."""

    def __or__(self, other: ScalarExprType) -> Expr:
        """Bitwise or operator (self | other). Only works with ScalarType variables."""

    def __xor__(self, other: ScalarExprType) -> Expr:
        """Bitwise xor operator (self ^ other). Only works with ScalarType variables."""

    def __lshift__(self, other: ScalarExprType) -> Expr:
        """Bitwise left shift operator (self << other). Only works with ScalarType variables."""

    def __rshift__(self, other: ScalarExprType) -> Expr:
        """Bitwise right shift operator (self >> other). Only works with ScalarType variables."""

    # Unary operators (only work with ScalarType)
    def __neg__(self) -> Expr:
        """Negation operator (-self). Only works with ScalarType variables."""

    def __invert__(self) -> Expr:
        """Bitwise not operator (~self). Only works with ScalarType variables."""

    # Reverse operators (only work with ScalarType)
    def __radd__(self, other: ScalarExprType) -> Expr:
        """Reverse addition operator (other + self). Only works with ScalarType variables."""

    def __rsub__(self, other: ScalarExprType) -> Expr:
        """Reverse subtraction operator (other - self). Only works with ScalarType variables."""

    def __rmul__(self, other: ScalarExprType) -> Expr:
        """Reverse multiplication operator (other * self). Only works with ScalarType variables."""

    def __rtruediv__(self, other: ScalarExprType) -> Expr:
        """Reverse division operator (other / self). Only works with ScalarType variables."""

    def __rfloordiv__(self, other: ScalarExprType) -> Expr:
        """Reverse floor division operator (other // self). Only works with ScalarType variables."""

    def __rmod__(self, other: ScalarExprType) -> Expr:
        """Reverse modulo operator (other % self). Only works with ScalarType variables."""

    def __rpow__(self, other: ScalarExprType) -> Expr:
        """Reverse power operator (other ** self). Only works with ScalarType variables."""

    def __rand__(self, other: ScalarExprType) -> Expr:
        """Reverse bitwise and operator (other & self). Only works with ScalarType variables."""

    def __ror__(self, other: ScalarExprType) -> Expr:
        """Reverse bitwise or operator (other | self). Only works with ScalarType variables."""

    def __rxor__(self, other: ScalarExprType) -> Expr:
        """Reverse bitwise xor operator (other ^ self). Only works with ScalarType variables."""

    def __rlshift__(self, other: ScalarExprType) -> Expr:
        """Reverse bitwise left shift operator (other << self). Only works with ScalarType variables."""

    def __rrshift__(self, other: ScalarExprType) -> Expr:
        """Reverse bitwise right shift operator (other >> self). Only works with ScalarType variables."""

# ========== Type System ==========

class Type:
    """Base class for type representations."""

    def __eq__(self, other: object) -> bool:
        """Structural equality comparison (delegates to structural_equal)."""

    def __hash__(self) -> int:
        """Structural hash (consistent with __eq__)."""

class UnknownType(Type):
    """Unknown or unspecified type representation.

    Used as the default type for expressions when type information is not available.
    """

    def __init__(self) -> None:
        """Create an unknown type."""

    @staticmethod
    def get() -> UnknownType:
        """Get the singleton UnknownType instance.

        Returns:
            The singleton UnknownType instance
        """

class VoidType(Type):
    """Known absence of an SSA result, distinct from UnknownType."""

    def __init__(self) -> None:
        """Create a void type."""

    @staticmethod
    def get() -> VoidType:
        """Get the singleton VoidType instance."""

class ScalarType(Type):
    """Scalar type representation."""

    dtype: Final[DataType]
    """Data type."""

    def __init__(self, dtype: DataType) -> None:
        """Create a scalar type.

        Args:
            dtype: Data type
        """

class RegKind(enum.Enum):
    """Register descriptor kind."""

    VecReg = 0
    """Vector register holding non-BOOL lanes."""

    MaskReg = 1
    """Predicate register holding BOOL lanes."""

    UReg = 2
    """Linear squeeze-store alignment state."""

class RegType(Type):
    """Logical register descriptor, independent of ShapedType storage."""

    shape: Final[int | None]
    """Logical register lane count, or None for UReg."""

    lanes: Final[int | None]
    """Logical lane count (alias of shape)."""

    dtype: Final[DataType | None]
    """Register element data type, or None for UReg."""

    kind: Final[RegKind]
    """Register descriptor kind."""

    def __init__(self, shape: int, dtype: DataType, kind: RegKind) -> None:
        """Create a register descriptor with 1, 2, 4, 8, 64, 128 or 256 lanes.

        Args:
            shape: Logical lane count.
            dtype: Register element data type.
            kind: VecReg or MaskReg.
        """

    @staticmethod
    def ureg() -> RegType:
        """Get the type of the linear squeeze-store state."""
        ...

class ShapedType(Type):
    """Base class for shaped types (tensors and tiles)."""

    dtype: Final[DataType]
    """Element data type."""

    shape: Final[Sequence[Expr]]
    """Shape dimensions."""

    memref: Final[MemRef | None]
    """Optional memory reference."""

    @property
    def memory_space(self) -> MemorySpace | None:
        """Canonical memory space for this shaped type."""
        ...

    def shares_memref_with(self, other: ShapedType) -> bool:
        """Check if this ShapedType shares the same MemRef object with another ShapedType.

        Args:
            other: Another ShapedType to compare with

        Returns:
            True if both have MemRef and they point to the same object, False otherwise
        """
        ...

class TensorLayout(enum.Enum):
    """Tensor layout type enumeration."""

    ND = ...
    """ND layout."""

    DN = ...
    """DN layout."""

    NZ = ...
    """NZ layout."""

    MX_A_ZZ = ...
    """MX Left/A scale GM pack (ZZ)."""

    MX_B_NN = ...
    """MX Right/B scale GM pack (NN)."""

    MX_A_ND = ...
    """Row-major MX Left/A scales; TLOAD converts to L1 ZZ."""
    NCHW = ...
    NHWC = ...
    NCDHW = ...
    NC1HWC0 = ...

    MX_B_DN = ...
    """Column-major GM source for A5 BDN2NN scale loads."""

class TileLayout(enum.Enum):
    """Tile layout enumeration (shared by blayout and slayout)."""

    none_box = ...
    """No layout constraint."""

    row_major = ...
    """Row-major layout."""

    col_major = ...
    """Column-major layout."""

class PadValue(enum.Enum):
    """Tile pad mode enumeration."""

    null = ...
    """No padding."""

    zero = ...
    """Zero padding."""

    max = ...
    """Max value padding."""

    min = ...
    """Min value padding."""

class CachePolicy(enum.IntEnum):
    """GM cache policy. Supported modes depend on target and transfer direction.

    DEFAULT/BYPASS retain IDs 0/1. The six A5 tile modes use semantic IDs,
    not raw ISA encodings. KEEP and DROP are load-only. DCACHE_BYPASS applies
    to A5 scalar GM reads and writes.
    """

    DEFAULT = 0
    BYPASS = 1
    NORMAL_FIRST_VICTIM = 2
    NORMAL_LAST_VICTIM = 3
    NORMAL_PERSISTENT = 4
    NOT_ALLOC_KEEP = 5
    NOT_ALLOC_CLEAN = 6
    NOT_ALLOC_DROP = 7
    DCACHE_BYPASS = 8

class CompactMode(enum.Enum):
    """Partial-tile compact mode enumeration."""

    null = ...
    """Ordinary non-compact layout."""

    normal = ...
    """Compact valid-region layout."""

    row_plus_one = ...
    """Vec NZ with one padded row per panel."""

class TensorView:
    """Tensor view representation with stride, layout, valid shape, and pad mode."""

    stride: Sequence[Expr]
    """Stride for each dimension."""

    layout: TensorLayout
    """Tensor layout type."""

    valid_shape: Sequence[Expr]
    """Valid shape for each dimension (empty means use full shape)."""

    pad: PadValue
    """Pad mode for out-of-valid-shape accesses (default PadValue.null)."""

    c0: int | None
    """Optional NZ column block width."""

    @overload
    def __init__(self) -> None:
        """Create an empty tensor view with default ND layout."""

    @overload
    def __init__(
        self,
        stride: Sequence[Expr | int | Scalar] | None = ...,
        layout: TensorLayout | None = ...,
        valid_shape: Sequence[Expr | int | Scalar] | None = ...,
        pad: PadValue = ...,
        c0: int | None = ...,
    ) -> None:
        """Create a tensor view with stride, layout, optional valid shape, and optional pad.

        Models the ``pypto.ir`` factory surface: every field is optional
        (stride/valid_shape default to empty), but ``layout`` is required
        whenever any other field is given. Scalars/DynVars are unwrapped to
        their expressions and ints to ConstInt by the factory.

        Args:
            stride: Stride for each dimension (Expr, int, or Scalar/DynVar)
            layout: Tensor layout type (ND, DN, or NZ)
            valid_shape: Valid shape for each dimension (optional, defaults to empty)
            pad: Pad mode for out-of-valid-shape accesses (defaults to PadValue.null)
        """

class _TensorViewSemanticsModule:
    """Canonical-form helpers for TensorType.tensor_view_ (RFC #1300)."""

    @staticmethod
    def build_logical_strides_from_layout(shape: Sequence[Expr], layout: TensorLayout) -> list[Expr]:
        """Build packed canonical strides for (shape, layout).

        Raises:
            ValueError: if layout is NZ, or DN with rank < 2.
        """

    @staticmethod
    def derive_layout_from_strides(shape: Sequence[Expr], stride: Sequence[Expr]) -> TensorLayout | None:
        """Statically derive layout from (shape, stride).

        Returns ``None`` for symbolic / non-canonical cases.
        """

    @staticmethod
    def check_canonical_view(
        shape: Sequence[Expr],
        stride: Sequence[Expr],
        layout: TensorLayout,
        relaxed_symbolic: bool = True,
    ) -> tuple[bool, str]:
        """Verify (shape, stride, layout) is canonical. Returns (ok, reason)."""

    @staticmethod
    def is_canonical_view(
        shape: Sequence[Expr],
        stride: Sequence[Expr],
        layout: TensorLayout,
        relaxed_symbolic: bool = True,
    ) -> bool:
        """Convenience wrapper around check_canonical_view returning only the ok flag."""

    @staticmethod
    def canonicalize_view(shape: Sequence[Expr], layout: TensorLayout) -> TensorView:
        """Build a packed canonical TensorView for (shape, layout)."""

    @staticmethod
    def compute_shape_product(shape: Sequence[Expr]) -> int:
        """Static product of shape dimensions; -1 if any dim is dynamic."""

tensor_view_semantics: _TensorViewSemanticsModule
"""Submodule with canonical-form helpers for TensorType.tensor_view_ (RFC #1300)."""

class TensorType(ShapedType):
    """Tensor type representation."""

    tensor_view: Final[TensorView | None]
    """Optional tensor view information."""

    def __init__(
        self,
        shape: Sequence[Expr | int],
        dtype: DataType,
        memref: MemRef | None = ...,
        tensor_view: TensorView | None = ...,
    ) -> None:
        """Create a tensor type with optional memory reference and tensor view.

        Args:
            shape: Shape dimensions as Expr nodes or Python integers.
                The native constructor converts integers to INDEX ConstInt
                values and rejects bool elements.
            dtype: Element data type
            memref: Optional memory reference
            tensor_view: Optional tensor view information
        """

class DistributedTensorType(TensorType):
    """Tensor backed by a per-rank slice of a HCCL window buffer carved by a CommDomainScopeStmt.

    Subclass of :class:`TensorType` distinguished only by ``ObjectKind`` so
    that verifiers for cross-rank ops can reject plain :class:`TensorType`
    arguments. Note ``As<TensorType>`` does NOT match
    ``DistributedTensorType`` (precise ObjectKind match) — use
    ``As<DistributedTensorType>`` to dispatch on the distributed variant.

    Mirrors :class:`TensorType`'s constructor surface — memref / tensor_view
    are equally valid on the distributed flavour. Additionally carries an
    optional ``window_buffer`` back-reference (populated by ``pld.window``)
    so that two same-shape / same-dtype slices of different
    :class:`WindowBuffer` allocations stay structurally distinct.
    """

    window_buffer: Final[WindowBuffer | None]
    """Source :class:`WindowBuffer` for slices materialised via ``pld.window``;
    ``None`` for user-declared parameter annotations such as
    ``pld.DistributedTensor[[N], pl.FP32]``."""

    @overload
    def __init__(
        self,
        shape: Sequence[Expr | int],
        dtype: DataType,
        memref: MemRef | None = ...,
        tensor_view: TensorView | None = ...,
    ) -> None:
        """Create a distributed tensor type with optional memref and tensor_view."""

    @overload
    def __init__(self, shape: Sequence[Expr], dtype: DataType, window_buffer: WindowBuffer) -> None:
        """Create a distributed tensor type bound to a specific WindowBuffer (produced by ``pld.window``)."""

    @overload
    def __init__(
        self,
        shape: Sequence[Expr],
        dtype: DataType,
        memref: MemRef | None,
        tensor_view: TensorView | None,
        window_buffer: WindowBuffer | None,
    ) -> None:
        """Create a distributed tensor type preserving all optional metadata."""

class TileView:
    """Tile view: read-only representation of valid shape, stride, start offset,
    layouts, fractal, pad, and compact mode. Construct with all values; fields cannot be mutated
    after construction (so hash/equality stay stable for use as set/dict keys)."""

    valid_shape: Final[Sequence[Expr]]
    """Valid shape dimensions."""

    stride: Final[Sequence[Expr]]
    """Stride for each dimension."""

    start_offset: Final[Expr | None]
    """Starting offset (None for an empty tile view)."""

    blayout: Final[TileLayout]
    """Block layout."""

    slayout: Final[TileLayout]
    """Scatter layout."""

    fractal: Final[int]
    """Fractal size in bytes (not elements).

    In a boxed (NZ/ZN) layout the inner box is ``M0 = 16`` rows by
    ``fractal / dtype_bytes / M0`` columns, so the same byte value describes a
    different element geometry per dtype. The two matmul-path values are both
    16x16 boxes: ``512`` (Mat/Left/Right operand, 16x16 FP16) and ``1024``
    (Acc accumulator, 16x16 FP32/INT32). MX scale tiles (LeftScale/RightScale)
    instead carry ``32``, the MX block size of one shared exponent per 32
    elements; the scale dtype is 1 byte, so bytes and elements coincide there."""

    pad: Final[PadValue]
    """Pad mode."""

    compact: Final[CompactMode]
    """Partial-tile compact mode."""

    def __init__(
        self,
        valid_shape: Sequence[Expr | int | Scalar] | None = None,
        stride: Sequence[Expr | int | Scalar] | None = None,
        start_offset: Expr | int | Scalar | None = None,
        blayout: TileLayout = ...,
        slayout: TileLayout = ...,
        fractal: int = ...,
        pad: PadValue = ...,
        compact: CompactMode = ...,
    ) -> None:
        """Create a tile view; all fields default to empty/None/row_major/none_box/512/null/null.

        Args:
            valid_shape: Valid shape dimensions (Expr/int/Scalar, ints auto-converted to ConstInt)
            stride: Stride for each dimension (Expr/int/Scalar, ints auto-converted to ConstInt)
            start_offset: Starting offset (Expr/int/Scalar, int auto-converted to ConstInt; None allowed)
            blayout: Block layout (default: row_major)
            slayout: Scatter layout (default: none_box)
            fractal: Fractal size in bytes, not elements (default: 512)
            pad: Pad mode (default: null)
            compact: Partial-tile compact mode (default: null)
        """

    def __eq__(self, other: object) -> bool:
        """Structural equality comparison."""

    def __ne__(self, other: object) -> bool:
        """Structural inequality comparison."""

    def __hash__(self) -> int:
        """Hash consistent with __eq__ (ConstInt fields by value, others by pointer identity)."""

def _get_implicit_tile_layout(
    shape: Sequence[Expr | int], memory_space: MemorySpace | None = None
) -> tuple[TileLayout, TileLayout, int]:
    """Return the implicit (blayout, slayout, fractal) for a physical tile shape and memory space."""

class TileType(ShapedType):
    """Tile type representation (multi-dimensional tensor)."""

    tile_view: Final[TileView | None]
    """Optional tile view information."""

    def __init__(
        self,
        shape: Sequence[Expr | int],
        dtype: DataType,
        memref: MemRef | None = ...,
        tile_view: TileView | None = ...,
        memory_space: MemorySpace | None = ...,
    ) -> None:
        """Create a tile type with optional memory reference, tile view, and memory space.

        Args:
            shape: Shape dimensions as Expr nodes or Python integers.
                The native constructor converts integers to INDEX ConstInt
                values and rejects bool elements.
            dtype: Element data type
            memref: Optional memory reference
            tile_view: Optional tile view information
            memory_space: Optional memory space
        """

    def get_effective_tile_view(self) -> TileView:
        """Return the effective TileView for this tile.

        Returns a copy of an explicit view with an empty ``valid_shape`` expanded
        to ``shape`` while preserving all other metadata. If ``tile_view`` is
        absent, returns the implicit view derived from ``(shape, memory_space)``.
        Callers needing semantic fields should use this method rather than reading
        the canonical sparse ``tile_view`` storage directly.
        """

class TensorArrayType(Type):
    """Fixed-length HOST array of independently bound tensor references."""

    def __init__(self, extent: int, element_type: TensorType) -> None: ...
    @property
    def extent(self) -> int: ...
    @property
    def element_type(self) -> TensorType: ...

class ArrayType(ShapedType):
    """On-core array type (lives on scalar register file / C stack).

    Homogeneous, 1-D, fixed extent, integer dtype. Cannot cross function
    boundaries — see the ArrayNotEscapedVerifier for the rule.
    """

    @overload
    def __init__(self, dtype: DataType, extent: Expr) -> None:
        """Create an ArrayType from a dtype and a ConstInt extent."""

    @overload
    def __init__(self, dtype: DataType, extent: int) -> None:
        """Create an ArrayType from a dtype and an int extent."""

    @property
    def extent(self) -> Expr:
        """Number of elements (always a ConstInt)."""

class BufferType(Type):
    """Physical descriptor for a final device buffer, without a MemRef or address.

    Physical extents are static positive integers. ``valid_shape`` entries are
    static nonnegative extents or -1 for a runtime valid extent carried by an op
    operand. An empty valid shape is normalized to the physical shape.
    """

    shape: Final[Sequence[int]]
    dtype: Final[DataType]
    memory_space: Final[MemorySpace]
    valid_shape: Final[Sequence[int]]
    blayout: Final[TileLayout]
    slayout: Final[TileLayout]
    fractal: Final[int]
    pad: Final[PadValue]
    compact: Final[CompactMode]

    def __init__(
        self,
        shape: Sequence[int],
        dtype: DataType,
        memory_space: MemorySpace,
        valid_shape: Sequence[int] = (),
        blayout: TileLayout = TileLayout.row_major,
        slayout: TileLayout = TileLayout.none_box,
        fractal: int = 512,
        pad: PadValue = PadValue.null,
        compact: CompactMode = CompactMode.null,
    ) -> None:
        """Create a static physical buffer descriptor with explicit memory space."""

class MultiBufferType(Type):
    """Descriptor for an explicit multi-slot allocation of identical buffers."""

    element_type: Final[BufferType]
    slot_count: Final[int]

    def __init__(self, element_type: BufferType, slot_count: int) -> None:
        """Create a multi-buffer descriptor with a positive slot count."""

class TupleType(Type):
    """Tuple type representation (contains multiple types)."""

    types: Final[Sequence[Type]]
    """Types in the tuple."""

    def __init__(self, types: Sequence[Type]) -> None:
        """Create a tuple type from a list of types.

        Args:
            types: List of types in the tuple
        """

class PipeType(enum.IntEnum):
    """Pipeline type enumeration for hardware execution units."""

    MTE1 = ...
    MTE2 = ...
    MTE3 = ...
    M = ...
    V = ...
    S = ...
    FIX = ...
    ALL = ...

class CoreType(enum.IntEnum):
    """Core type enumeration."""

    VECTOR = ...
    CUBE = ...

class FunctionIRStage(enum.Enum):
    """Function body representation, independent of its execution context."""

    Functional = ...
    """Tensor/Tile value semantics (default)."""

    Buffer = ...
    """Explicit storage handles and destination writes."""

class FunctionType(enum.Enum):
    """Function type classification.

    Categorizes functions by their execution context and purpose:
    - Opaque: Unspecified (default)
    - Orchestration: Runs on host/AICPU for control flow and dependency analysis
    - InCore: Sub-graph on specific AICore (unspecialized)
    - AIC: Cube core kernel (specialized InCore)
    - AIV: Vector core kernel (specialized InCore)
    - Group: Co-scheduled group of AIC + AIV kernels
    - Spmd: SPMD data-parallel dispatch
    - Inline: Whole-body substitution at every call site by the
      InlineFunctions pass (eliminated before any other pass runs)
    - Graph: A callable orchestration fragment. Its body is orchestration
      code, but each call site is a single task launch that the
      host_build_graph runtime records once and replays thereafter.
    """

    Opaque = ...
    """Unspecified function type (default)."""

    Orchestration = ...
    """Host/AICPU control and coordination."""

    InCore = ...
    """AICore sub-graph execution (unspecialized)."""

    AIC = ...
    """Cube core kernel (specialized InCore)."""

    AIV = ...
    """Vector core kernel (specialized InCore)."""

    Group = ...
    """Co-scheduled group of AIC + AIV kernels."""

    Spmd = ...
    """SPMD data-parallel dispatch."""

    Inline = ...
    """Whole-body substitution at every call site."""

    Graph = ...
    """Recordable/replayable orchestration fragment."""

    SIMT = ...
    """Per-thread device helper launched inside an AIV task, returning void."""

    VF = ...
    """Synchronous register helper borrowing Tile storage; may return Tile aliases."""

    CCU = ...
    """Domain-registered native communication builtin declaration."""

class SimtParamAccess:
    reads: bool
    writes: bool

class SimtResources:
    max_threads: int
    max_regs: int

def analyze_simt_access(function: Function) -> list[SimtParamAccess]: ...
def infer_simt_resources(launch: SimtLaunchStmt) -> SimtResources: ...

class SimtAxis(enum.Enum):
    """Compile-time axis for SIMT thread, block, and grid queries."""

    X = ...
    Y = ...
    Z = ...

class Level(enum.Enum):
    """Hierarchy level in the Linqu machine model.

    Levels map bottom-up from individual cores (Level 0) to the global
    coordinator. Alias values resolve to the same level as their primary name.
    """

    AIV = ...
    """Single AIV (Vector) core."""

    AIC = ...
    """Single AIC (Cube) core."""

    CORE_GROUP = ...
    """Core-group (e.g. 1 AIC + 2 AIV)."""

    CHIP_DIE = ...
    """Chip die (optional in single-die models)."""

    CHIP = ...
    """Chip (UMA)."""

    HOST = ...
    """Host (single OS instance)."""

    CLUSTER_0 = ...
    """Cluster-level-0 (pod)."""

    CLUSTER_1 = ...
    """Cluster-level-1 (supernode)."""

    CLUSTER_2 = ...
    """Cluster-level-2 (cross-rack)."""

    GLOBAL = ...
    """Global coordinator."""

    # Readability aliases
    L2CACHE = ...
    """Alias for CHIP_DIE."""

    PROCESSOR = ...
    """Alias for CHIP."""

    UMA = ...
    """Alias for CHIP."""

    NODE = ...
    """Alias for HOST."""

    POD = ...
    """Alias for CLUSTER_0."""

    CLOS1 = ...
    """Alias for CLUSTER_1."""

    CLOS2 = ...
    """Alias for CLUSTER_2."""

class Role(enum.Enum):
    """Function role at L3-L7 hierarchy levels.

    Distinguishes orchestrators (which build task DAGs and submit work)
    from sub-workers (which execute concrete compute or data tasks
    dispatched by an orchestrator at the same level).
    """

    Orchestrator = ...
    """Builds DAG, submits tasks, never computes directly."""

    SubWorker = ...
    """Executes compute/data tasks dispatched by the orchestrator at the same level."""

class ParamDirection(enum.Enum):
    """Parameter direction classification.

    Models kernel-style parameter directions:
    - In: Read-only input parameter (default)
    - Out: Write-only output parameter
    - InOut: Read-write parameter
    """

    In = ...
    """Read-only input (default)."""

    Out = ...
    """Write-only output."""

    InOut = ...
    """Read-write input/output."""

class ArgDirection(enum.Enum):
    """Call-site argument direction and task submission behavior.

    Only Input, Output, InOut and OutputExisting map to TensorArgType tags.
    NoDep controls dependency inference. Scalar arguments have no tensor tag.

    Distinct from `ParamDirection` (callee function-signature contract).
    `ArgDirection` describes the call-site task-submission behavior:
    which runtime API to invoke, what dependency edges to establish,
    and whether the buffer is allocated by the runtime.
    """

    Input = ...
    """Read-only input → add_input / TensorArgType::INPUT."""

    Output = ...
    """Runtime-allocated output buffer → add_output(create_info) / TensorArgType::OUTPUT."""

    InOut = ...
    """Read-then-write → add_inout / TensorArgType::INOUT."""

    OutputExisting = ...
    """Write-only into an existing tensor → add_output(tensor) / TensorArgType::OUTPUT_EXISTING."""

    NoDep = ...
    """Skip dependency inference with CoreTaskArgs.add_no_dep or HOST no_dep=True."""

    Scalar = ...
    """Scalar (non-tensor) argument → add_scalar."""

class ForKind(enum.Enum):
    """For loop kind classification.

    Distinguishes sequential, parallel, unroll, and pipeline for loops:
    - Sequential: Standard sequential for loop (default)
    - Parallel: Parallel for loop
    - Unroll: Compile-time unrolled for loop
    - Pipeline: Software-pipelined loop (transient marker; stripped by CanonicalizeIOOrder)
    """

    Sequential = ...
    """Standard sequential for loop (default)."""

    Parallel = ...
    """Parallel for loop."""

    Unroll = ...
    """Compile-time unrolled for loop."""

    Pipeline = ...
    """Software-pipelined loop — lowered by ``LowerPipelineLoops``. The kind
    persists as a marker through ``CanonicalizeIOOrder`` (which demotes it to
    ``Sequential`` on exit) and must not survive past that pass."""

class MemorySpace(enum.Enum):
    """Memory space enumeration."""

    DDR = ...
    """DDR memory (off-chip)."""

    Vec = ...
    """Vector/unified buffer (on-chip)."""

    Mat = ...
    """Matrix/L1 buffer."""

    Left = ...
    """Left matrix operand buffer."""

    Right = ...
    """Right matrix operand buffer."""

    Acc = ...
    """Accumulator buffer."""

    Bias = ...
    """Bias buffer."""
    LeftScale = ...
    """L0A-side MX block-scale buffer (A5)."""
    Scaling = ...
    """Packed 64-bit Fixpipe control buffer (PTO loc=scaling)."""
    RightScale = ...
    """L0B-side MX block-scale buffer (A5)."""

    ScalarLocal = ...
    """On-core scalar register file / C stack (ArrayType)."""

Mem = MemorySpace
"""Short alias for MemorySpace (e.g., Mem.Vec instead of MemorySpace.Vec)."""

class PtrType(Type):
    """Pointer type for allocation identity tokens (returned by tile.alloc/tensor.alloc)."""

    def __init__(self) -> None: ...
    @staticmethod
    def get() -> PtrType:
        """Get the singleton PtrType instance."""
        ...

class WindowBufferType(Type):
    """Singleton marker type for ``pld.alloc_window_buffer`` outputs.

    Mirrors :class:`MemRefType`: the type carries no per-instance fields. All
    allocation metadata (name, size, dtype, host-staging flags) lives on the
    companion :class:`WindowBuffer` Var subclass.
    """

    def __init__(self) -> None: ...
    @staticmethod
    def get() -> WindowBufferType:
        """Get the shared singleton WindowBufferType instance."""
        ...

class CcuRegistrationType(Type):
    """HOST-only local registration owned by one device in a live communication domain."""

    def __init__(self) -> None: ...
    @staticmethod
    def get() -> CcuRegistrationType: ...

class CommCtxType(Type):
    """Singleton marker type for ``pld.system.get_comm_ctx`` outputs.

    Carries no per-instance fields; the back-reference to the originating
    :class:`CommDomainScopeStmt` is recovered from the producing op's
    :class:`DistributedTensorType` argument (via its ``window_buffer_``
    back-reference). Consumed by ``pld.system.rank`` /
    ``pld.system.nranks`` to read scalar fields of the runtime
    ``CommContext`` struct.
    """

    def __init__(self) -> None: ...
    @staticmethod
    def get() -> CommCtxType:
        """Get the shared singleton CommCtxType instance."""
        ...

class PrefetchAsyncContextType(Type):
    """Singleton marker type for ``prefetch.make_context`` outputs.

    Opaque handle to an asynchronous GM->L2 prefetch context backed by the
    runtime-injected SDMA workspace. Consumed by ``prefetch.async_prefetch``
    and ``prefetch.session``; lowers to PTOAS
    ``!pto.prefetch_async_context``.
    """

    def __init__(self) -> None: ...
    @staticmethod
    def get() -> PrefetchAsyncContextType:
        """Get the shared singleton PrefetchAsyncContextType instance."""
        ...

class AsyncEventType(Type):
    """Opaque event type shared by asynchronous prefetch and distributed PUT/GET.

    Opaque handle to an in-flight asynchronous DMA completion event. Paired
    with an :class:`AsyncSessionType` in ``prefetch.wait``; lowers to PTOAS
    ``!pto.async_event``.
    """

    def __init__(self) -> None: ...
    @staticmethod
    def get() -> AsyncEventType:
        """Get the shared singleton AsyncEventType instance."""
        ...

class AsyncSessionType(Type):
    """Opaque session type shared by asynchronous prefetch and distributed PUT/GET.

    Opaque handle to the asynchronous DMA session an event belongs to. Paired
    with an :class:`AsyncEventType` in ``prefetch.wait``; lowers to PTOAS
    ``!pto.async_session``.
    """

    def __init__(self) -> None: ...
    @staticmethod
    def get() -> AsyncSessionType:
        """Get the shared singleton AsyncSessionType instance."""
        ...

class MemRefScope(enum.Enum):
    """Ownership scope of a declared MemRef allocation."""

    Local = 0
    """Private to a single kernel (default)."""

    Group = 1
    """Shared across sibling kernels inside a ``pl.group``."""

class MemRef(Var):
    """Memory reference variable for shaped types (inherits from Var)."""

    base_: Var
    """Base Ptr variable (allocation identity token)."""

    byte_offset_: Expr
    """Byte offset from base (0 for root alloc, computed for views)."""

    size_: int
    """Size in bytes (64-bit unsigned)."""

    is_pinned_: bool
    """True for an author-declared allocation, false for a compiler allocation."""

    slot_count_: int
    """How many equally-sized slots the declared allocation holds (1 when unsubscripted)."""

    slot_index_: Expr | None
    """Which slot of the declared allocation this MemRef denotes, as an index expression
    (None when the declaration is unsubscripted). An expression rather than an int so the
    index may be a runtime value; `InitMemRef` scales it into ``byte_offset_``."""

    declared_space_: MemorySpace | None
    """Optional explicit on-chip MemorySpace declared on ``pl.MemRef`` (None when inferred)."""

    scope_: MemRefScope
    """Ownership scope of this allocation (``MemRefScope.Local`` or ``MemRefScope.Group``)."""

    slot_bytes_: int
    """Optional explicit fixed slot capacity in bytes before alignment rounding (0 means auto-inferred)."""

    def __getitem__(self, slot: int) -> MemRef:
        """Select one slot of a multi-slot declared allocation by constant index.

        Only constant indices go through here. A runtime index (``l0c[i % 2]``) appears
        inside a Tile annotation, which the parser resolves from the AST without
        evaluating the subscript.

        Args:
            slot: Slot index, in ``[0, slot_count_)``

        Returns:
            The same declaration bound to ``slot`` — same base Ptr, so all slots
            share one allocation

        Raises:
            ValueError: If this MemRef is not a declaration, or the index is out of range
        """
        ...

    @overload
    def __init__(
        self,
        span: Span = ...,
        slots: int = ...,
        declared_space: MemorySpace | None = ...,
        scope: MemRefScope = ...,
        slot_bytes: int = ...,
    ) -> None: ...
    @overload
    def __init__(
        self,
        name: str,
        span: Span = ...,
        slots: int = ...,
        declared_space: MemorySpace | None = ...,
        scope: MemRefScope = ...,
        slot_bytes: int = ...,
    ) -> None: ...
    @overload
    def __init__(
        self,
        base: Var,
        byte_offset: int,
        size: int,
        span: Span = ...,
        is_pinned: bool = ...,
        slots: int = ...,
        slot: Expr | None = ...,
        declared_space: MemorySpace | None = ...,
        scope: MemRefScope = ...,
        slot_bytes: int = ...,
    ) -> None: ...
    @overload
    def __init__(
        self,
        base: Var,
        byte_offset: Expr,
        size: int,
        span: Span = ...,
        slots: int = ...,
        slot: Expr | None = ...,
        declared_space: MemorySpace | None = ...,
        scope: MemRefScope = ...,
        slot_bytes: int = ...,
    ) -> None: ...
    @overload
    def __init__(
        self,
        base: str,
        byte_offset: int,
        size: int,
        span: Span = ...,
        slots: int = ...,
        slot: Expr | None = ...,
        declared_space: MemorySpace | None = ...,
        scope: MemRefScope = ...,
        slot_bytes: int = ...,
    ) -> None: ...
    @overload
    def __init__(self, addr: int, size: int, id: int, span: Span = ...) -> None: ...
    @overload
    def __init__(
        self, memory_space: MemorySpace, addr: Expr | int, size: int, id: int, span: Span = ...
    ) -> None: ...
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Create a memory reference.

        New API: MemRef(base, byte_offset, size)
        Legacy API: MemRef(memory_space, addr, size, id) or MemRef(addr, size, id)
        """

    @staticmethod
    def same_allocation(a: MemRef, b: MemRef) -> bool:
        """Check if two MemRefs share the same allocation (same base_ Ptr)."""
        ...

    @staticmethod
    def may_alias(a: MemRef, b: MemRef) -> bool:
        """Check if two MemRefs may alias (same base + overlapping byte ranges)."""
        ...

DYNAMIC_DIM: Final[int]
"""Constant representing a dynamic dimension (value: -1).

Used to indicate dimensions with runtime-determined sizes.
"""

class _CommLayoutModule:
    """Compile-time locked CommContext field offsets consumed by distributed codegen.

    Values mirror `offsetof(::CommContext, ...)` on the runtime header and are
    pinned by `static_assert` in `include/pypto/codegen/distributed/comm_layout.h`.
    Treat any drift between these constants and the literals embedded in emitted
    remote-address calculations as a runtime/codegen ABI break.
    """

    RANK_ID_OFFSET: Final[int]
    RANK_NUM_OFFSET: Final[int]
    WINDOWS_IN_OFFSET: Final[int]
    WINDOWS_OUT_OFFSET: Final[int]
    WINDOW_SLOT_STRIDE: Final[int]
    COMM_CTX_SIZE: Final[int]

comm_layout: _CommLayoutModule
"""Submodule mirroring the runtime CommContext layout pinned in C++."""

ScalarExprType = Expr | int | float

class Var(Expr):
    """Variable reference expression."""

    name_hint: Final[str]
    """Variable name hint (cosmetic label, not an identifier)."""

    unique_id: Final[int]
    """Process-unique identifier for this Var instance.

    Monotonically increasing ID assigned at construction. Stable for the lifetime
    of the process. Use as a dictionary key to deduplicate ``Var`` wrappers that
    refer to the same underlying C++ object (more reliable than ``id(...)`` since
    binding-layer wrappers may differ even when the underlying ``Var`` is shared).
    """

    def __init__(self, name_hint: str, type: Type, span: Span) -> None:
        """Create a variable reference.

        Args:
            name_hint: Variable name hint (cosmetic label, not an identifier)
            type: Type of the variable (ScalarType, TensorType, or TileType)
                  Memory reference information is stored in ShapedType for Tensor/Tile types
            span: Source location
        """

    def __str__(self) -> str:
        """String representation of the variable."""

    def __repr__(self) -> str:
        """Detailed representation of the variable."""

class IterArg(Var):
    """Iteration argument variable."""

    initValue: Final[Expr]
    """Initial value expression (can be any Expr)."""

    def __init__(self, name_hint: str, type: Type, initValue: Expr, span: Span) -> None:
        """Create an iteration argument.

        Args:
            name_hint: Variable name hint (cosmetic label, not an identifier)
            type: Type of the variable (ScalarType, TensorType, or TileType)
                  Memory reference information is stored in ShapedType for Tensor/Tile types
            initValue: Initial value expression (can be any Expr)
            span: Source location
        """

    def __str__(self) -> str:
        """String representation of the iteration argument."""

    def __repr__(self) -> str:
        """Detailed representation of the iteration argument."""

class ConstInt(Expr):
    """Constant integer expression."""

    value: Final[int]
    """Constant integer value."""

    def __init__(self, value: int, dtype: DataType, span: Span) -> None:
        """Create a constant integer expression.

        Args:
            value: Integer value
            dtype: Data type
            span: Source location
        """

    @property
    def dtype(self) -> DataType:
        """Data type of the expression."""

class ConstFloat(Expr):
    """Constant floating-point expression."""

    value: Final[float]
    """Constant floating-point value."""

    def __init__(self, value: float, dtype: DataType, span: Span) -> None:
        """Create a constant floating-point expression.

        Args:
            value: Floating-point value
            dtype: Data type
            span: Source location
        """

    @property
    def dtype(self) -> DataType:
        """Data type of the expression."""

class ConstBool(Expr):
    """Constant boolean expression."""

    value: Final[bool]
    """Constant boolean value."""

    def __init__(self, value: bool, span: Span) -> None:
        """Create a constant boolean expression.

        Args:
            value: Boolean value
            span: Source location

        Note:
            dtype is always DataType.BOOL - no need to specify.
        """

    @property
    def dtype(self) -> DataType:
        """Data type of the expression (always DataType.BOOL)."""

class Call(Expr):
    """Function call expression. Expressions in args, attrs, and kwargs must produce a value."""

    op: Final[Op]
    """Operation/function."""

    args: Final[Sequence[Expr]]
    """Positional arguments."""

    @property
    def arg_directions(self) -> Sequence[ArgDirection]:
        """Resolved per-argument call-site directions.

        Stored under ``attrs['arg_directions']``. Returns an empty list when
        not yet derived (legacy / pre-DeriveCallDirections state). When non-empty
        the length must match ``args`` and is the source of truth for runtime
        task-submission semantics.
        """

    @property
    def attrs(self) -> Mapping[str, Any]:
        """Compiler-internal node metadata.

        Reserved keys:

        - ``"arg_directions"`` -> ``list[ArgDirection]`` (use the
          :attr:`arg_directions` shortcut for typed access).
        - ``"worker"`` -> ``Expr``: logical immediate-child selector.
          Legacy ``"device"`` attrs normalize to ``"worker"`` with the same
          expression identity; supplying both raises ValueError.
        """

    kwargs: Final[Mapping[str, Any]]
    """Keyword arguments (metadata). Pipe init accepts a structured
    ``acc_push_epilogue`` dict with ``layout``, ``quant`` and ``relu`` fields.
    """

    @overload
    def __init__(self, op: Op, args: Sequence[Expr], span: Span) -> None:
        """Create a function call expression.

        Args:
            op: Operation/function to call
            args: List of argument expressions
            kwargs: Keyword arguments (metadata)
            span: Source location
        """
        ...

    @overload
    def __init__(
        self,
        op: Op,
        args: Sequence[Expr],
        type: Type,
        span: Span,
    ) -> None:
        """Create a function call expression with explicit type.

        Args:
            op: Operation/function to call
            args: List of argument expressions
            type: Explicit result type
            span: Source location
        """
        ...

    @overload
    def __init__(
        self,
        op: Op,
        args: Sequence[Expr],
        kwargs: Mapping[str, object],
        span: Span,
    ) -> None:
        """Create a function call expression with kwargs.

        Args:
            op: Operation/function to call
            args: List of argument expressions
            kwargs: Keyword arguments (metadata)
            span: Source location
        """
        ...

    @overload
    def __init__(
        self,
        op: Op,
        args: Sequence[Expr],
        kwargs: Mapping[str, object],
        type: Type,
        span: Span,
    ) -> None:
        """Create a function call expression with explicit type.

        Args:
            op: Operation/function to call
            args: List of argument expressions
            kwargs: Keyword arguments (metadata)
            type: Explicit result type
            span: Source location
        """
        ...

    @overload
    def __init__(
        self,
        op: Op,
        args: Sequence[Expr],
        kwargs: Mapping[str, object],
        attrs: Mapping[str, object] | Sequence[tuple[str, object]] | None,
        type: Type,
        span: Span,
    ) -> None:
        """Create a function call expression with kwargs, explicit attrs and type.

        Args:
            op: Operation/function to call
            args: List of argument expressions
            kwargs: Keyword arguments (metadata)
            attrs: Compiler-internal node metadata. Reserved keys:
                ``"arg_directions"`` -> ``Sequence[ArgDirection]``;
                ``"worker"`` -> ``Expr`` (logical child selector).
                Legacy ``"device"`` attrs normalize to ``"worker"``;
                competing placement attrs raise ValueError.
            type: Explicit result type
            span: Source location
        """
        ...

    def __str__(self) -> str:
        """String representation of the call expression."""

    def __repr__(self) -> str:
        """Detailed representation of the call expression."""

class Submit(Expr):
    """Task-launch expression — ``pl.submit(self.kernel, args, deps=[...])``.

    Produced by ``pl.submit(...)`` inside a ``pl.manual_scope`` body. Distinct
    from :class:`Call`: launches an asynchronous task and produces a TaskId in
    addition to the callee's logical return. The result type is always
    ``Tuple[<callee return>..., Scalar[TASK_ID]]`` (or just
    ``Scalar[TASK_ID]`` when the callee has no value return); callers unpack
    as ``out, tid = pl.submit(...)``.

    Expressions in attrs and kwargs must produce a value.

    ``deps`` is a first-class field carrying the explicit cross-task
    dependencies passed as ``deps=[tid1, tid2, ...]``.
    """

    op: Final[Op]
    """Callee (typically a :class:`GlobalVar`)."""

    args: Final[Sequence[Expr]]
    """Positional arguments."""

    deps: Final[Sequence[Expr]]
    """Cross-task dependencies — each entry is a ``Scalar[TASK_ID]`` or
    ``Array[N, TASK_ID]`` Var."""

    resource_deps: Final[Sequence[Expr]]
    """TaskId dependencies that constrain placement without requiring completion."""

    core_num: Final[Expr | None]
    """SPMD block count (``pl.spmd_submit``). ``None`` for a plain
    ``pl.submit`` (single-block launch)."""

    sync_start: Final[bool]
    """Require all SPMD logical blocks to launch atomically. Only meaningful
    when :attr:`core_num` is set."""

    allow_early_resolve: Final[bool]
    """Speculative early-dispatch opt-in (``allow_early_resolve=True``). Flags
    this task as a producer whose consumers the scheduler may pre-stage before
    it completes. Independent of the SPMD launch spec — valid on a plain
    ``pl.submit`` and on ``pl.spmd_submit``. Lowers to
    ``Arg::set_allow_early_resolve(true)`` in orchestration codegen."""

    predicate: Final[Expr | None]
    """Dispatch predicate (``pl.spmd_submit(..., predicate=(t[i] > 0))``) — an
    ordinary comparison Expr, e.g. ``Gt(Cast(tensor.read(rc, [0, 0])), 0)``. The
    scheduler evaluates it at the dispatch point; a false result retires the task
    inline (never dispatched to a core) while still settling fanin/fanout.
    ``None`` for an unconditional dispatch.

    Stored as a plain Expr rather than a decomposed bundle: the IR already has the
    comparison kinds and ``tensor.read``, so decomposition into the runtime's
    ``operand OP target`` triple is orchestration-codegen's job."""

    @property
    def arg_directions(self) -> Sequence[ArgDirection]:
        """Resolved per-argument call-site directions (see :attr:`Call.arg_directions`)."""

    @property
    def attrs(self) -> Mapping[str, Any]:
        """Compiler-internal node metadata (see :attr:`Call.attrs`)."""

    kwargs: Final[Mapping[str, Any]]
    """Keyword arguments (metadata)."""

    @overload
    def __init__(
        self,
        op: Op,
        args: Sequence[Expr],
        deps: Sequence[Expr],
        type: Type,
        span: Span,
        resource_deps: Sequence[Expr] = ...,
    ) -> None:
        """Create a Submit expression.

        Args:
            op: Callee (typically a :class:`GlobalVar`)
            args: List of argument expressions
            deps: TaskId dependency expressions
            resource_deps: Placement-only TaskId dependency expressions
            type: Explicit result type (Tuple[..., Scalar[TASK_ID]])
            span: Source location
        """
        ...

    @overload
    def __init__(
        self,
        op: Op,
        args: Sequence[Expr],
        deps: Sequence[Expr],
        kwargs: Mapping[str, object],
        attrs: Mapping[str, object] | Sequence[tuple[str, object]] | None,
        type: Type,
        span: Span,
        core_num: Expr | None = None,
        sync_start: bool = False,
        allow_early_resolve: bool = False,
        predicate: Expr | None = None,
        resource_deps: Sequence[Expr] = ...,
    ) -> None:
        """Create a Submit expression with kwargs and explicit attrs and type.

        Args:
            op: Callee
            args: List of argument expressions
            deps: TaskId dependency expressions
            resource_deps: Placement-only TaskId dependency expressions
            kwargs: Keyword arguments (metadata)
            attrs: Compiler-internal node metadata. Reserved keys:
                ``"arg_directions"`` -> ``Sequence[ArgDirection]``;
                ``"worker"`` -> ``Expr`` (logical child selector).
                Legacy ``"device"`` attrs normalize to ``"worker"``;
                competing placement attrs raise ValueError.
            type: Explicit result type
            span: Source location
            core_num: SPMD block count Expr (``pl.spmd_submit``); ``None`` for a
                plain submit (single block).
            sync_start: Require atomic launch of all SPMD blocks. Requires
                ``core_num`` to be set.
            allow_early_resolve: Opt this task in as a speculative early-dispatch
                producer (independent of the SPMD launch spec).
            predicate: Optional dispatch-predicate comparison Expr (e.g.
                ``Gt(tensor.read(t, [i]), 0)``); omit for an unconditional
                dispatch.
        """
        ...

    def __str__(self) -> str:
        """String representation of the submit expression."""

    def __repr__(self) -> str:
        """Detailed representation of the submit expression."""

class MakeTuple(Expr):
    """Tuple construction expression."""

    elements: Final[Sequence[Expr]]
    """Elements of the tuple."""

    def __init__(self, elements: Sequence[Expr], span: Span) -> None:
        """Create a tuple construction expression.

        Args:
            elements: Expressions to be tuple elements
            span: Source location

        The result type is automatically set to TupleType containing
        the types of all input expressions.
        """

    def __str__(self) -> str:
        """String representation of the tuple construction expression."""

    def __repr__(self) -> str:
        """Detailed representation of the tuple construction expression."""

class TupleGetItemExpr(Expr):
    """Tuple element access expression."""

    tuple: Final[Expr]
    """Tuple expression (must have TupleType)."""

    index: Final[int]
    """Index of the element to access (0-based)."""

    def __init__(self, tuple: Expr, index: int, span: Span) -> None:
        """Create a tuple element access expression.

        Args:
            tuple: Tuple expression (must have TupleType type)
            index: Index of the element (0-based, must be within bounds)
            span: Source location

        Raises:
            Exception: If tuple does not have TupleType
            Exception: If index is out of bounds
        """

    def __str__(self) -> str:
        """String representation of the tuple access expression."""

    def __repr__(self) -> str:
        """Detailed representation of the tuple access expression."""

class BinaryExpr(Expr):
    """Base class for binary operations."""

    dtype: Final[DataType]
    """Data type of the expression."""

    left: Final[Expr]
    """Left operand."""

    right: Final[Expr]
    """Right operand."""

class UnaryExpr(Expr):
    """Base class for unary operations."""

    dtype: Final[DataType]
    """Data type of the expression."""

    operand: Final[Expr]
    """Operand."""

class Add(BinaryExpr):
    """Addition expression (left + right)."""

    def __init__(self, left: Expr, right: Expr, dtype: DataType, span: Span) -> None:
        """Create an addition expression.

        Args:
            left: Left operand
            right: Right operand
            dtype: Data type
            span: Source location
        """

class Sub(BinaryExpr):
    """Subtraction expression (left - right)."""

    def __init__(self, left: Expr, right: Expr, dtype: DataType, span: Span) -> None:
        """Create a subtraction expression.

        Args:
            left: Left operand
            right: Right operand
            dtype: Data type
            span: Source location
        """

class Mul(BinaryExpr):
    """Multiplication expression (left * right)."""

    def __init__(self, left: Expr, right: Expr, dtype: DataType, span: Span) -> None:
        """Create a multiplication expression.

        Args:
            left: Left operand
            right: Right operand
            dtype: Data type
            span: Source location
        """

class FloorDiv(BinaryExpr):
    """Floor division expression (left // right)."""

    def __init__(self, left: Expr, right: Expr, dtype: DataType, span: Span) -> None:
        """Create a floor division expression.

        Args:
            left: Left operand
            right: Right operand
            dtype: Data type
            span: Source location
        """

class FloorMod(BinaryExpr):
    """Floor modulo expression (left % right)."""

    def __init__(self, left: Expr, right: Expr, dtype: DataType, span: Span) -> None:
        """Create a floor modulo expression.

        Args:
            left: Left operand
            right: Right operand
            dtype: Data type
            span: Source location
        """

class FloatDiv(BinaryExpr):
    """Float division expression (left / right)."""

    def __init__(self, left: Expr, right: Expr, dtype: DataType, span: Span) -> None:
        """Create a float division expression.

        Args:
            left: Left operand
            right: Right operand
            dtype: Data type
            span: Source location
        """

class Min(BinaryExpr):
    """Minimum expression (min(left, right))."""

    def __init__(self, left: Expr, right: Expr, dtype: DataType, span: Span) -> None:
        """Create a minimum expression.

        Args:
            left: Left operand
            right: Right operand
            dtype: Data type
            span: Source location
        """

class Max(BinaryExpr):
    """Maximum expression (max(left, right))."""

    def __init__(self, left: Expr, right: Expr, dtype: DataType, span: Span) -> None:
        """Create a maximum expression.

        Args:
            left: Left operand
            right: Right operand
            dtype: Data type
            span: Source location
        """

class Pow(BinaryExpr):
    """Power expression (left ** right)."""

    def __init__(self, left: Expr, right: Expr, dtype: DataType, span: Span) -> None:
        """Create a power expression.

        Args:
            left: Left operand
            right: Right operand
            dtype: Data type
            span: Source location
        """

class Eq(BinaryExpr):
    """Equality expression (left == right)."""

    def __init__(self, left: Expr, right: Expr, dtype: DataType, span: Span) -> None:
        """Create an equality expression.

        Args:
            left: Left operand
            right: Right operand
            dtype: Data type
            span: Source location
        """

class Ne(BinaryExpr):
    """Inequality expression (left != right)."""

    def __init__(self, left: Expr, right: Expr, dtype: DataType, span: Span) -> None:
        """Create an inequality expression.

        Args:
            left: Left operand
            right: Right operand
            dtype: Data type
            span: Source location
        """

class Lt(BinaryExpr):
    """Less than expression (left < right)."""

    def __init__(self, left: Expr, right: Expr, dtype: DataType, span: Span) -> None:
        """Create a less than expression.

        Args:
            left: Left operand
            right: Right operand
            dtype: Data type
            span: Source location
        """

class Le(BinaryExpr):
    """Less than or equal to expression (left <= right)."""

    def __init__(self, left: Expr, right: Expr, dtype: DataType, span: Span) -> None:
        """Create a less than or equal to expression.

        Args:
            left: Left operand
            right: Right operand
            dtype: Data type
            span: Source location
        """

class Gt(BinaryExpr):
    """Greater than expression (left > right)."""

    def __init__(self, left: Expr, right: Expr, dtype: DataType, span: Span) -> None:
        """Create a greater than expression.

        Args:
            left: Left operand
            right: Right operand
            dtype: Data type
            span: Source location
        """

class Ge(BinaryExpr):
    """Greater than or equal to expression (left >= right)."""

    def __init__(self, left: Expr, right: Expr, dtype: DataType, span: Span) -> None:
        """Create a greater than or equal to expression.

        Args:
            left: Left operand
            right: Right operand
            dtype: Data type
            span: Source location
        """

class And(BinaryExpr):
    """Logical and expression (left and right)."""

    def __init__(self, left: Expr, right: Expr, dtype: DataType, span: Span) -> None:
        """Create a logical and expression.

        Args:
            left: Left operand
            right: Right operand
            dtype: Data type
            span: Source location
        """

class Or(BinaryExpr):
    """Logical or expression (left or right)."""

    def __init__(self, left: Expr, right: Expr, dtype: DataType, span: Span) -> None:
        """Create a logical or expression.

        Args:
            left: Left operand
            right: Right operand
            dtype: Data type
            span: Source location
        """

class Xor(BinaryExpr):
    """Logical xor expression (left xor right)."""

    def __init__(self, left: Expr, right: Expr, dtype: DataType, span: Span) -> None:
        """Create a logical xor expression.

        Args:
            left: Left operand
            right: Right operand
            dtype: Data type
            span: Source location
        """

class BitAnd(BinaryExpr):
    """Bitwise and expression (left & right)."""

    def __init__(self, left: Expr, right: Expr, dtype: DataType, span: Span) -> None:
        """Create a bitwise and expression.

        Args:
            left: Left operand
            right: Right operand
            dtype: Data type
            span: Source location
        """

class BitOr(BinaryExpr):
    """Bitwise or expression (left | right)."""

    def __init__(self, left: Expr, right: Expr, dtype: DataType, span: Span) -> None:
        """Create a bitwise or expression.

        Args:
            left: Left operand
            right: Right operand
            dtype: Data type
            span: Source location
        """

class BitXor(BinaryExpr):
    """Bitwise xor expression (left ^ right)."""

    def __init__(self, left: Expr, right: Expr, dtype: DataType, span: Span) -> None:
        """Create a bitwise xor expression.

        Args:
            left: Left operand
            right: Right operand
            dtype: Data type
            span: Source location
        """

class BitShiftLeft(BinaryExpr):
    """Bitwise left shift expression (left << right)."""

    def __init__(self, left: Expr, right: Expr, dtype: DataType, span: Span) -> None:
        """Create a bitwise left shift expression.

        Args:
            left: Left operand
            right: Right operand
            dtype: Data type
            span: Source location
        """

class BitShiftRight(BinaryExpr):
    """Bitwise right shift expression (left >> right)."""

    def __init__(self, left: Expr, right: Expr, dtype: DataType, span: Span) -> None:
        """Create a bitwise right shift expression.

        Args:
            left: Left operand
            right: Right operand
            dtype: Data type
            span: Source location
        """

class Abs(UnaryExpr):
    """Absolute value expression (abs(operand))."""

    def __init__(self, operand: Expr, dtype: DataType, span: Span) -> None:
        """Create an absolute value expression.

        Args:
            operand: Operand expression
            dtype: Data type
            span: Source location
        """

class Neg(UnaryExpr):
    """Negation expression (-operand)."""

    def __init__(self, operand: Expr, dtype: DataType, span: Span) -> None:
        """Create a negation expression.

        Args:
            operand: Operand expression
            dtype: Data type
            span: Source location
        """

class Not(UnaryExpr):
    """Logical not expression (not operand)."""

    def __init__(self, operand: Expr, dtype: DataType, span: Span) -> None:
        """Create a logical not expression.

        Args:
            operand: Operand expression
            dtype: Data type
            span: Source location
        """

class BitNot(UnaryExpr):
    """Bitwise not expression (~operand)."""

    def __init__(self, operand: Expr, dtype: DataType, span: Span) -> None:
        """Create a bitwise not expression.

        Args:
            operand: Operand expression
            dtype: Data type
            span: Source location
        """

class Cast(UnaryExpr):
    """Cast expression (cast operand to dtype)."""

    def __init__(self, operand: Expr, dtype: DataType, span: Span) -> None:
        """Create a cast expression.

        Args:
            operand: Operand expression
            dtype: Target data type
            span: Source location
        """

class Stmt(IRNode):
    """Base class for all statements."""

    leading_comments: Final[list[str]]
    """Source-level comments printed above this statement.

    IgnoreField metadata — never participates in structural_equal or hashing.
    Read-only from Python; use :func:`attach_leading_comments` to modify.
    """

    def __init__(self, span: Span) -> None:
        """Create a statement.

        Args:
            span: Source location
        """

class AssignStmt(Stmt):
    """Assignment statement: var = value."""

    var: Final[Var]
    """Variable."""

    value: Final[Expr]
    """Expression."""

    def __init__(self, var: Var, value: Expr, span: Span) -> None:
        """Create an assignment statement.

        Args:
            var: Variable
            value: Expression
            span: Source location
        """

class IfStmt(Stmt):
    """Conditional statement: if condition then then_body else else_body."""

    condition: Final[Expr]
    """Condition expression."""

    then_body: Final[ControlFlowBody]
    """Then branch statement."""

    else_body: Final[ControlFlowBody]
    """Else branch body (empty when omitted)."""

    return_vars: Final[list[Var]]
    """Return variables (can be empty)."""

    def __init__(
        self,
        condition: Expr,
        then_body: ControlFlowBody,
        else_body: ControlFlowBody,
        return_vars: list[Var],
        span: Span,
    ) -> None:
        """Create a conditional statement with then and else branches.

        Args:
            condition: Condition expression
            then_body: Then branch statement
            else_body: Else branch body (empty when omitted)
            return_vars: Return variables (can be empty)
            span: Source location
        """
        ...
    def has_else(self) -> bool:
        """Whether the else branch contains statements or yield operands."""

class ControlFlowBody(IRNode):
    """Statements followed by the result expressions of a branch or loop."""

    stmts: Final[SeqStmts]
    yield_values: Final[list[Expr]]
    yield_span: Final[Span]

    @overload
    def __init__(
        self, stmts: SeqStmts | list[Stmt], yield_values: list[Expr], span: Span, yield_span: Span = ...
    ) -> None: ...
    @overload
    def __init__(self, span: Span) -> None: ...
    def is_empty(self) -> bool:
        """Whether the body has no statements or yield operands."""
    def append_stmt(self, stmt: Stmt) -> ControlFlowBody:
        """Return a body with the statement appended before the yield operands."""
    def prepend_stmt(self, stmt: Stmt) -> ControlFlowBody:
        """Return a body with the statement prepended."""
    def with_stmts(self, stmts: SeqStmts | list[Stmt]) -> ControlFlowBody:
        """Replace the statements, preserving yield operands and their span."""
    def with_yield_values(self, values: list[Expr], span: Span | None = None) -> ControlFlowBody:
        """Replace the yield operands and optionally their source span."""

class ReturnStmt(Stmt):
    """Return statement: return value."""

    value: Final[list[Expr]]
    """List of expressions to return (can be empty)."""

    @overload
    def __init__(self, value: list[Expr], span: Span) -> None:
        """Create a return statement with a list of expressions.

        Args:
            value: List of expressions to return
            span: Source location
        """
        ...

    @overload
    def __init__(self, span: Span) -> None:
        """Create a return statement without values.

        Args:
            span: Source location
        """
        ...

class HardwareLoopPolicy(enum.Enum):
    """Hardware loop intent."""

    Auto = 0
    """Use the default hardware-loop lowering policy."""

    Require = 1
    """Require hardware-loop lowering."""

class ForStmt(Stmt):
    """For loop statement: for loop_var in range(start, stop, step): body."""

    loop_var: Final[Var]
    """Loop variable."""

    start: Final[Expr]
    """Start value expression."""

    stop: Final[Expr]
    """Stop value expression."""

    step: Final[Expr]
    """Step value expression."""

    iter_args: Final[list[IterArg]]
    """Iteration arguments (can be empty)."""

    body: Final[ControlFlowBody]
    """Loop body statement."""

    return_vars: Final[list[Var]]
    """Return variables (can be empty)."""

    kind: Final[ForKind]
    """Loop kind (Sequential, Parallel, or Unroll)."""

    hardware_loop_policy: Final[HardwareLoopPolicy]
    """Persistent hardware-loop intent."""

    attrs: Final[dict[str, object]]
    """Loop-level attributes (key-value metadata)."""

    def __init__(
        self,
        loop_var: Var,
        start: Expr,
        stop: Expr,
        step: Expr,
        iter_args: list[IterArg],
        body: ControlFlowBody,
        return_vars: list[Var],
        span: Span,
        kind: ForKind = ForKind.Sequential,
        attrs: dict[str, object] | list[tuple[str, object]] | None = None,
        hardware_loop_policy: HardwareLoopPolicy = HardwareLoopPolicy.Auto,
    ) -> None:
        """Create a for loop statement.

        Args:
            loop_var: Loop variable
            start: Start value expression
            stop: Stop value expression
            step: Step value expression
            iter_args: Iteration arguments (can be empty)
            body: Loop body statements
            return_vars: Return variables (can be empty)
            span: Source location
            kind: Loop kind (default: Sequential)
            attrs: Loop-level attributes (default: empty)
            hardware_loop_policy: Hardware-loop intent (default: Auto)
        """

class WhileStmt(Stmt):
    """While loop statement: while condition: body."""

    condition: Final[Expr]
    """Condition expression."""

    iter_args: Final[list[IterArg]]
    """Iteration arguments (can be empty)."""

    body: Final[ControlFlowBody]
    """Loop body statement."""

    return_vars: Final[list[Var]]
    """Return variables (can be empty)."""

    def __init__(
        self,
        condition: Expr,
        iter_args: list[IterArg],
        body: ControlFlowBody,
        return_vars: list[Var],
        span: Span,
    ) -> None:
        """Create a while loop statement.

        Args:
            condition: Condition expression
            iter_args: Iteration arguments (can be empty)
            body: Loop body statement
            return_vars: Return variables (can be empty)
            span: Source location
        """

class ScopeKind(enum.Enum):
    """Scope kind classification."""

    InCore = 0
    """InCore scope for AICore sub-graphs."""

    Cluster = 2
    """Cluster scope for co-scheduled AIC + AIV groups."""

    Hierarchy = 3
    """Distributed hierarchy scope (uses level/role on ScopeStmt)."""

    Spmd = 4
    """SPMD dispatch scope (core_num/sync_start on ScopeStmt)."""

    Runtime = 5
    """Runtime orchestration scope (SIMPLER_SCOPE wrapper, manual on/off)."""

    CommDomain = 6
    """Comm-domain scope for HOST window buffers."""

    SplitAiv = 7
    """Explicit AIV-split region (pl.split_aiv, nestable in loops/conditionals)."""

    Graph = 8
    """Recordable orchestration region (pl.graph, outlined into a Graph function)."""

    Reg = 9
    """Register lexical region."""

class SplitMode(enum.Enum):
    """Split mode for cross-core data transfer."""

    NONE = 0
    """No split."""

    UP_DOWN = 1
    """Split vertically (height halved)."""

    LEFT_RIGHT = 2
    """Split horizontally (width halved)."""

class NotifyOp(enum.IntEnum):
    """Cross-rank notify semantics for ``pld.system.notify`` (TNOTIFY).

    Stored as ``int`` in op kwargs; the C++ deducer validates the int falls
    within this enum's range.
    """

    AtomicAdd = 0
    """Atomically add value to peer rank's signal slot."""

    Set = 1
    """Non-atomic store of value to peer rank's signal slot."""

class WaitCmp(enum.IntEnum):
    """Cross-rank wait predicate for ``pld.system.wait`` (TWAIT).

    Stored as ``int`` in op kwargs; the C++ deducer validates the int falls
    within this enum's range.
    """

    Eq = 0
    """Block until ``*signal_slot == expected``."""

    Ge = 1
    """Block until ``*signal_slot >= expected``."""

class AtomicType(enum.IntEnum):
    """Combine mode for global-memory writes — ``pld.tensor.put`` (TPUT) and ``tile.store`` (TSTORE).

    Stored as ``int`` in op kwargs; the C++ deducer validates the int falls
    within this enum's range.
    """

    None_ = 0
    """Plain store — overwrite the destination."""

    Add = 1
    """Atomically add the source data into the destination."""

class UrmaCqePolicy(enum.IntEnum):
    NoCqe = 0
    OneCqe = 1
    Final = 2

class AsyncSubmitMode(enum.IntEnum):
    Immediate = 0
    Defer = 1
    DeferAndSubmit = 2

class CommEngine(enum.IntEnum):
    """Communication engine selected by distributed ops."""

    Default = 0
    """Use the default allgather lowering."""

    URMA = 1
    """A5 URMA remote transfer."""

    CCU_SCHED = 2
    """A5 CCU allgather with direct peer HBM writes."""

    CCU_MS = 3
    """A5 CCU allgather with CCU MS staging."""

    RDMA = 4
    """A3 RDMA single-peer transfer from InCore."""

class AccPhase(enum.IntEnum):
    """Producer-side unit-flag phase for GEMV accumulator operations.

    Stored as ``int`` in op kwargs. The values match PTO-ISA's ``AccPhase`` ABI.
    """

    Unspecified = 0
    """Do not use the unit-flag protocol."""

    Partial = 2
    """Check the unit flag without setting it."""

    Final = 3
    """Check and set the unit flag."""

class STPhase(enum.IntEnum):
    """Consumer-side unit-flag phase for ``tile.store``.

    Stored as ``int`` in op kwargs. Supported values use PTO-ISA's ``STPhase`` ABI.
    """

    Unspecified = 0
    """Do not use the unit-flag protocol."""

    Partial = 2
    """Check the unit flag and leave it set for another writeback."""

    Final = 3
    """Check and clear the unit flag."""

class ReduceOp(enum.IntEnum):
    """Reduction operator for collective reductions — ``pld.tensor.allreduce`` and friends.

    Stored as ``int`` in op kwargs; the C++ deducer validates the int falls
    within this enum's range. Support is per-operation, not uniform across
    the enum:

    .. note::

       **Per-operation support:** ``pld.tensor.allreduce`` (both the InCore
       composite and the HOST builtin) accepts all four values. On the
       InCore rail ``pld.tensor.reduce_scatter`` also accepts all four
       values; the HOST builtin rail lowers ``Sum`` only.
    """

    Sum = 0
    """Element-wise sum across ranks."""

    Max = 1
    """Element-wise maximum across ranks."""

    Min = 2
    """Element-wise minimum across ranks."""

    Prod = 3
    """Element-wise product across ranks."""

class ScopeStmt(Stmt):
    """Scope statement: marks a region with specific execution context (abstract base).

    Abstract — instantiate one of the concrete subclasses below.
    """

    scope_kind: Final[ScopeKind]
    """The kind of scope (discriminator)."""

    name_hint: Final[str]
    """User-provided scope name hint (empty string = auto-generate)."""

    body: Final[Stmt]
    """The nested statements."""

    attrs: Final[Mapping[str, Any]]
    """Scope-level attributes. Reserved keys: ``task_id_var`` (a ``Var`` of dtype
    ``TASK_ID`` populated by ``with pl.at(...) as tid:``) and ``manual_dep_edges``
    (a ``list[Var]`` of TaskId producers populated by ``pl.at(..., deps=[...])``).
    SPMD scopes also support ``resource_deps`` (placement-only TaskIds)."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        """ScopeStmt is abstract — construct an InCoreScopeStmt, ClusterScopeStmt,
        HierarchyScopeStmt, SplitAivScopeStmt, GraphScopeStmt, or SpmdScopeStmt
        instead."""

class InCoreScopeStmt(ScopeStmt):
    """InCore scope: AICore sub-graph region."""

    split: Final[SplitMode]
    """Split mode for cross-core transfer (SplitMode.NONE = no split)."""

    def __init__(
        self,
        split: SplitMode = SplitMode.NONE,
        name_hint: str = "",
        *,
        body: Stmt,
        span: Span,
    ) -> None:
        """Create an InCore scope statement."""

class ClusterScopeStmt(ScopeStmt):
    """Cluster scope: co-scheduled AIC + AIV group."""

    def __init__(self, name_hint: str = "", *, body: Stmt, span: Span) -> None:
        """Create a Cluster scope statement."""

class GraphScopeStmt(ScopeStmt):
    """Graph scope: a recordable orchestration region."""

    def __init__(self, name_hint: str, *, body: Stmt, span: Span) -> None:
        """Create a Graph scope statement (``name_hint`` is the region name)."""

class RegScopeStmt(ScopeStmt):
    """Register lexical region with common ScopeStmt fields only."""

    def __init__(
        self,
        name_hint: str,
        body: Stmt,
        span: Span,
        leading_comments: list[str] = [],
        attrs: dict[str, object] | list[tuple[str, object]] | None = None,
    ) -> None:
        """Create a register lexical scope statement."""

    @property
    def auto_sync(self) -> bool: ...

class HierarchyScopeStmt(ScopeStmt):
    """Hierarchy scope: distributed-hierarchy region."""

    level: Final[Level]
    """Hierarchy level (required)."""

    role: Final[Role | None]
    """Function role (Orchestrator or Worker; None for unspecified)."""

    def __init__(
        self,
        level: Level,
        role: Role | None = None,
        name_hint: str = "",
        *,
        body: Stmt,
        span: Span,
    ) -> None:
        """Create a Hierarchy scope statement."""

class SpmdScopeStmt(ScopeStmt):
    """SPMD dispatch scope."""

    core_num: Final[Expr]
    """SPMD block count expression."""

    sync_start: Final[bool]
    """Require sync-start for SPMD dispatch."""

    def __init__(
        self,
        core_num: int | Expr,
        sync_start: bool = False,
        name_hint: str = "",
        *,
        body: Stmt,
        span: Span,
    ) -> None:
        """Create an SPMD scope statement.

        Accepts either a Python ``int`` (auto-wrapped as ``ConstInt``) or any
        ``Expr`` of integer type.
        """

class SplitAivScopeStmt(ScopeStmt):
    """Explicit AIV-split region: `for aiv_id in pl.split_aiv(2, mode=...)`.

    Dispatches a region across the 2 AIV subblocks. ``mode=SplitMode.NONE`` is
    task-parallel (no halving; both lanes run the full body, dispatched via
    ``aiv_id``); ``UP_DOWN`` / ``LEFT_RIGHT`` are data-parallel (vector compute
    halved on the split axis). Erased by LowerAutoVectorSplit (pass 23); never
    reaches codegen.
    """

    split: Final[SplitMode]
    count: Final[int]
    def __init__(
        self, split: SplitMode, count: int = 2, name_hint: str = "", *, body: Stmt, span: Span
    ) -> None: ...

class RuntimeScopeStmt(ScopeStmt):
    """Runtime orchestration scope: a SIMPLER_SCOPE wrapper at codegen.

    The ``manual`` flag picks between two emission modes:
      - ``manual=False`` → ``SIMPLER_SCOPE() { ... }`` (auto-dep via TensorMap)
      - ``manual=True``  → ``SIMPLER_SCOPE(ScopeMode::MANUAL) { ... }``
        (no auto-dep; compiler emits explicit ``add_dep`` from SSA data flow
        plus user-supplied ``deps=[...]`` on each kernel call)
    """

    manual: Final[bool]
    """True = MANUAL scope; False = AUTO scope (default)."""

    def __init__(
        self,
        manual: bool = False,
        name_hint: str = "",
        *,
        body: Stmt,
        span: Span,
    ) -> None:
        """Create a Runtime scope statement."""

class CommDomainScopeStmt(ScopeStmt):
    """CommDomain scope: wraps host_orch use sites of a comm-domain's WindowBuffers.

    Codegen acquires the domain before emitting ``body``. The generated HOST
    entry reuses the Worker's domain unless the caller supplies a scoped
    allocation policy.

    Synthesized by the ``MaterializeCommDomainScopes`` pass. The Python printer
    preserves it with private ``pl._dump.comm_domain(...)`` syntax, including
    shared window references. Parsing a self-contained printed Program restores
    the scope directly without rerunning materialization.
    """

    engines: Final[list[str]]
    """Required async workspace engines, materialized by the compiler pass."""

    devices: Final[list[int]]
    """Covered worker indices (ascending). Empty list = all devices
    (resolved at codegen to ``*range(world_size)``)."""

    slots: Final[list[WindowBuffer]]
    """WindowBuffer allocations carved out of this scope's window (alloc-order)."""

    def __init__(
        self,
        devices: list[int],
        slots: list[WindowBuffer],
        name_hint: str = "",
        *,
        body: Stmt,
        span: Span,
        engines: list[str] = [],
    ) -> None:
        """Create a CommDomain scope statement.

        Args:
            devices: Covered worker indices (ascending). Empty = all devices.
            slots: WindowBuffer allocations (alloc-order).
            name_hint: Handle name hint (codegen derives ``__comm_d<n>``).
            body: Inner statement block.
            span: Source location.
            engines: Required async workspace engines.
        """

class SeqStmts(Stmt):
    """Sequence of statements: a sequence of statements."""

    stmts: Final[list[Stmt]]
    """List of statements."""

    def __iter__(self) -> Iterator[Stmt]:
        """Iterate the statements in order (the C++ binding exposes iteration)."""

    def __init__(self, stmts: list[Stmt], span: Span) -> None:
        """Create a sequence of statements.

        Args:
            stmts: List of statements
            span: Source location
        """

    def __str__(self) -> str:
        """String representation of the sequence of statements.

        Returns:
            Sequence of statements as a string
        """

    def __repr__(self) -> str:
        """Detailed representation of the sequence of statements.

        Returns:
            Sequence of statements with type information
        """

    def __getitem__(self, index: int) -> Stmt:
        """Get statement by index, supports negative indexing.

        Args:
            index: Statement index (negative indices count from end)

        Returns:
            Statement at the given index

        Raises:
            IndexError: If index is out of range
        """

class SimtScopeStmt(Stmt):
    """Transient per-thread region; outlined before ordinary SSA conversion."""

    block_dims: list[Expr]
    body: Stmt
    private_scalars: list[Var]

    def __init__(
        self, block_dims: list[Expr], body: Stmt, span: Span, private_scalars: Sequence[Var] = ()
    ) -> None: ...

class SimtLaunchStmt(Stmt):
    """Launch a void SIMT helper; results name logical storage updates."""

    callee: GlobalVar
    block_dims: list[Expr]
    args: list[Expr]
    results: list[Var]
    result_param_indices: list[int]

    def __init__(
        self,
        callee: GlobalVar,
        block_dims: list[Expr],
        args: list[Expr],
        results: list[Var],
        result_param_indices: list[int],
        span: Span,
    ) -> None:
        """Create a launch with three block dimensions and explicit result mappings."""
        ...

class EvalStmt(Stmt):
    """Evaluation statement: expr."""

    expr: Final[Expr]
    """Expression."""

    def __init__(self, expr: Expr, span: Span) -> None:
        """Create an evaluation statement.

        Args:
            expr: Expression to execute
            span: Source location
        """

class BreakStmt(Stmt):
    """Break statement: break."""

    def __init__(self, span: Span) -> None:
        """Create a break statement.

        Args:
            span: Source location
        """

class ContinueStmt(Stmt):
    """Continue statement: continue."""

    def __init__(self, span: Span) -> None:
        """Create a continue statement.

        Args:
            span: Source location
        """

class InlineLanguage(enum.Enum):
    """Source language carried by an InlineStmt body."""

    Python = 0
    """Python source."""

class InlineStmt(Stmt):
    """Inline statement: opaque source body in a target language.

    Used to embed verbatim source text (e.g. a SubWorker's Python body) directly
    in the IR. Treated as a leaf by passes — no children to traverse.
    """

    body: Final[str]
    """Verbatim source text."""

    language: Final[InlineLanguage]
    """Language of the body string."""

    def __init__(self, body: str, language: InlineLanguage, span: Span) -> None:
        """Create an inline statement.

        Args:
            body: Verbatim source text
            language: Language of the body
            span: Source location
        """

class Function(IRNode):
    """Function definition with name, parameters, return types, and body."""

    name: Final[str]
    """Function name."""

    func_type: Final[FunctionType]
    """Function type (Opaque, Orchestration, InCore, AIC, AIV, or Group)."""

    level: Final[Level | None]
    """Hierarchy level (None = unspecified)."""

    role: Final[Role | None]
    """Function role (None = unspecified)."""

    attrs: Final[dict[str, Any]]
    """Function-level attributes (key-value metadata)."""

    ir_stage: Final[FunctionIRStage]
    """Function body representation; defaults to Functional."""

    requires_runtime_binding: Final[bool]
    """True for an abstract SubWorker (``...`` body) bound at runtime via callbacks."""

    split: Final[SplitMode | None]
    """Split mode for cross-core transfer (convenience accessor into attrs)."""

    params: Final[list[Var]]
    """Parameter variables."""

    param_directions: Final[list[ParamDirection]]
    """Parameter directions corresponding to each parameter."""

    return_types: Final[list[Type]]
    """Return types."""

    body: Final[Stmt]
    """Function body statement (use SeqStmts for multiple statements)."""

    def __init__(
        self,
        name: str,
        params: Sequence[Var | tuple[Var, ParamDirection]],
        return_types: Sequence[Type],
        body: Stmt,
        span: Span,
        type: FunctionType = FunctionType.Opaque,
        level: Level | None = None,
        role: Role | None = None,
        attrs: dict[str, Any] | None = None,
        requires_runtime_binding: bool = False,
        ir_stage: FunctionIRStage = FunctionIRStage.Functional,
    ) -> None:
        """Create a function definition.

        Args:
            name: Function name
            params: Parameter variables, either Var (defaults to In) or (Var, ParamDirection) tuples
            return_types: Return types
            body: Function body statement (use SeqStmts for multiple statements)
            span: Source location
            type: Function type (default: Opaque)
            level: Hierarchy level (default: None — unspecified)
            role: Function role (default: None — unspecified)
            attrs: Function-level attributes dict (default: None)
            requires_runtime_binding: True for an abstract SubWorker (``...``
                body) whose implementation is bound at runtime (default: False)
            ir_stage: Function body representation (default: Functional)
        """

    def __str__(self) -> str:
        """String representation of the function.

        Returns:
            Function as a string
        """

    def __repr__(self) -> str:
        """Detailed representation of the function.

        Returns:
            Function with type information
        """

class Program(IRNode):
    """Program definition with functions mapped by GlobalVar references.

    Functions are automatically sorted by name for deterministic ordering.
    The GlobalVar name must match the function name and be unique within the program.
    """

    name: Final[str]
    """Program name."""

    functions: Final[dict[GlobalVar, Function]]
    """Map of GlobalVar references to their corresponding functions, sorted by GlobalVar name."""

    def __init__(
        self,
        functions: list[Function],
        name: str,
        span: Span,
    ) -> None:
        """Create a program from a list of functions.

        GlobalVar references are created automatically from function names.

        Args:
            functions: List of functions
            name: Program name (optional)
            span: Source location
        """

    def get_function(self, name: str) -> Function | None:
        """Get a function by name.

        Args:
            name: Function name to look up

        Returns:
            Function if found, None otherwise
        """

    def get_global_var(self, name: str) -> GlobalVar | None:
        """Get a GlobalVar by name.

        Args:
            name: GlobalVar name to look up

        Returns:
            GlobalVar if found, None otherwise
        """

    def __getitem__(self, name: str) -> Function | None:
        """Get function by name, returns None if not found.

        Enables copy-paste navigation of structural equality error paths:
            program['main'].body[1].var

        Args:
            name: Function name to look up

        Returns:
            Function if found, None otherwise
        """

    def __str__(self) -> str:
        """String representation of the program.

        Returns:
            Program as a string
        """

    def __repr__(self) -> str:
        """Detailed representation of the program.

        Returns:
            Program with type information
        """

class WindowBuffer(Var):
    """Per-rank HCCL window-buffer allocation carved by a CommDomainScopeStmt, modelled as a specialised Var.

    Mirrors :class:`MemRef`: its SSA-edge type is the singleton
    :class:`WindowBufferType`; allocation metadata (the underlying Ptr Var,
    per-rank size in bytes, host-staging flags) lives on the Var subclass
    itself. The buffer's runtime-unique identifier flows through the
    inherited :attr:`Var.name_hint` (taken from ``base.name_hint``) — there
    is no separate ``name`` field, because two structurally-identical
    allocations should compare equal regardless of the chosen variable name.

    ``WindowBuffer`` instances are constructed by the comm-collection pass;
    at parse time the :func:`alloc_window_buffer` op's LHS is a plain
    :class:`Var` of type :class:`PtrType`.
    """

    base: Final[Var]
    """The underlying ``Ptr`` Var produced by ``pld.alloc_window_buffer``.
    Same role as :attr:`MemRef.base`."""

    size: Final[Expr]
    """Per-rank allocation size in **bytes** (matches
    :attr:`tile.alloc`'s size argument and the runtime's
    ``CommBufferSpec.nbytes`` field)."""

    init: Final[str]
    """Runtime initialization source key; empty means no initialization."""

    memory_source: Final[str]
    """Physical backing: ``device`` (HBM) or ``host`` (DDR, URMA peer access)."""

    load_from_host: Final[bool]
    """``True`` if this slot participates in pre-fork H2D staging."""

    store_to_host: Final[bool]
    """``True`` if this slot participates in post-task D2H staging."""

    def __init__(
        self,
        base: Var,
        size: Expr,
        load_from_host: bool = False,
        store_to_host: bool = False,
        span: Span = ...,
        memory_source: str = "device",
        init: str = "",
    ) -> None:
        """Create a WindowBuffer wrapping the given Ptr ``base`` Var."""

def _without_type_memref(type: Type) -> Type:
    """Remove allocation annotations from shaped and tuple value types."""
    ...

def verify_structural_bindings(node: IRNode) -> None:
    """Verify local definition uniqueness and lexical visibility; allow open captures."""
    ...

class StructuralComparisonUnsupported(TypeError):
    """Structural comparison cannot safely represent the input; this is not inequality."""

    reason: str
    field_path: str

@overload
def structural_hash(
    node: IRNode,
    enable_auto_mapping: bool = False,
) -> int: ...
@overload
def structural_hash(
    node: Type,
    enable_auto_mapping: bool = False,
) -> int: ...
@overload
def structural_hash(
    *,
    type: Type,
    enable_auto_mapping: bool = False,
) -> int:
    """Compute a process-local structural hash; equal structures have equal hashes.

    Bound variables are alpha-renamed. Free variables preserve identity unless
    enable_auto_mapping is True. Span, function names and bound names are ignored.
    Compares exact dtype, float bits, operator kind and semantic fields;
    Storage is included. Unsupported attribute payloads raise StructuralComparisonUnsupported.
    Always use identical options for hashing and equality.
    """

@overload
def structural_equal(
    lhs: IRNode,
    rhs: IRNode,
    enable_auto_mapping: bool = False,
) -> bool: ...
@overload
def structural_equal(
    lhs: Type,
    rhs: Type,
    enable_auto_mapping: bool = False,
) -> bool: ...
def structural_equal(
    lhs: IRNode | Type,
    rhs: IRNode | Type,
    enable_auto_mapping: bool = False,
) -> bool:
    """Check structural equality under the selected comparison policy.

    Bound variables are alpha-renamed. Free variables preserve identity unless
    enable_auto_mapping is True. Span, function names and bound names are ignored.
    Compares exact dtype, float bits, operator kind and semantic fields;
    Storage is included. Unsupported attribute payloads raise StructuralComparisonUnsupported.
    Always use identical options for hashing and equality.
    """

@overload
def assert_structural_equal(
    lhs: IRNode,
    rhs: IRNode,
    enable_auto_mapping: bool = False,
) -> None: ...
@overload
def assert_structural_equal(
    lhs: Type,
    rhs: Type,
    enable_auto_mapping: bool = False,
) -> None: ...
def assert_structural_equal(
    lhs: IRNode | Type,
    rhs: IRNode | Type,
    enable_auto_mapping: bool = False,
) -> None:
    """Assert structural equality, raising ValueError with the first mismatch path.

    Bound variables are alpha-renamed. Free variables preserve identity unless
    enable_auto_mapping is True. Span, function names and bound names are ignored.
    Compares exact dtype, float bits, operator kind and semantic fields;
    Storage is included. Unsupported attribute payloads raise StructuralComparisonUnsupported.
    Always use identical options for hashing and equality.
    """

def attach_leading_comments(stmt: Stmt, comments: list[str]) -> Stmt:
    """Attach leading comments to an existing statement.

    ``Stmt.leading_comments`` is read-only from Python; this helper is the
    sanctioned mutation channel for IgnoreField metadata (e.g., used by the
    DSL parser to attach extracted source comments). The input statement is
    mutated in place and returned.

    Args:
        stmt: Statement to annotate
        comments: Comment lines (without leading ``#``)

    Returns:
        The same statement, with ``leading_comments`` replaced by ``comments``
    """

@overload
def memref_init(func: Function) -> Function: ...
@overload
def memref_init(program: Program) -> Program: ...
def memref_init(func_or_program: Function | Program) -> Function | Program:
    """Initialize MemRef for all Tile/Tensor variables.

    Creates default MemRef objects for variables with TileType or TensorType
    that don't already have a MemRef attached.

    Default memory space allocation strategy:
    - TileType → MemorySpace.Vec (Vector/unified buffer)
    - TensorType → MemorySpace.DDR (DDR memory)

    Args:
        func_or_program: Function or Program to transform

    Returns:
        Transformed Function or Program with MemRef initialized

    Example:
        >>> func = ... # Create function with Tile/Tensor variables
        >>> func_with_memref = ir.memref_init(func)
    """

def serialize(node: IRNode) -> bytes:
    """Serialize an IR node to MessagePack bytes.

    The serialized data preserves:
    - All node structure and field values
    - Pointer sharing (if a node is referenced multiple times, it's serialized once)
    - Source location (Span) information
    - Type information

    Args:
        node: IR node to serialize

    Returns:
        MessagePack-encoded bytes representing the IR node

    Example:
        >>> x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        >>> data = ir.serialize(x)
        >>> restored = ir.deserialize(data)
        >>> ir.structural_equal(x, restored, enable_auto_mapping=True)
        True
    """

def deserialize(data: bytes) -> IRNode:
    """Deserialize an IR node from MessagePack bytes.

    Reconstructs the IR node from serialized data, preserving:
    - All node structure and field values
    - Pointer sharing (shared references are restored correctly)
    - Source location (Span) information
    - Type information

    Args:
        data: MessagePack-encoded bytes

    Returns:
        The deserialized IR node

    Raises:
        RuntimeError: If the data is corrupt or invalid

    Example:
        >>> x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        >>> data = ir.serialize(x)
        >>> restored = ir.deserialize(data)
        >>> ir.structural_equal(x, restored, enable_auto_mapping=True)
        True
    """

def serialize_to_file(node: IRNode, path: str) -> None:
    """Serialize an IR node to a file.

    Convenience function that serializes the node and writes it to a file.

    Args:
        node: IR node to serialize
        path: Path to the output file

    Raises:
        RuntimeError: If the file cannot be written

    Example:
        >>> x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        >>> ir.serialize_to_file(x, "node.msgpack")
        >>> restored = ir.deserialize_from_file("node.msgpack")
        >>> ir.structural_equal(x, restored, enable_auto_mapping=True)
        True
    """

def deserialize_from_file(path: str) -> IRNode:
    """Deserialize an IR node from a file.

    Convenience function that reads a file and deserializes the IR node.

    Args:
        path: Path to the input file

    Returns:
        The deserialized IR node

    Raises:
        RuntimeError: If the file cannot be read or the data is invalid

    Example:
        >>> x = ir.Var("x", ir.ScalarType(DataType.INT64), ir.Span.unknown())
        >>> ir.serialize_to_file(x, "node.msgpack")
        >>> restored = ir.deserialize_from_file("node.msgpack")
        >>> ir.structural_equal(x, restored, enable_auto_mapping=True)
        True
    """

# ========== Operator Registry ==========

@overload
def create_op_call(op_name: str, args: Sequence[Expr], span: Span) -> Call:
    """Create a Call expression (backward compatibility).

    Args:
        op_name: Name of the registered operator
        args: List of argument expressions
        span: Source location

    Returns:
        Call expression with automatically deduced result type

    Raises:
        Exception: If operator is not registered, is internal-only, or type deduction fails
    """

@overload
def create_op_call(
    op_name: str,
    args: Sequence[Expr],
    kwargs: Mapping[
        str,
        int
        | bool
        | str
        | float
        | DataType
        | MemorySpace
        | TensorLayout
        | TileLayout
        | PadValue
        | SimtAxis
        | dict[str, str],
    ],
    span: Span,
) -> Call:
    """Create a Call expression with args and kwargs.

    Args:
        op_name: Name of the registered operator
        args: Positional Expr arguments
        kwargs: Keyword arguments (metadata)
        span: Source location

    Returns:
        Call expression with automatically deduced result type

    Raises:
        Exception: If operator is not registered, is internal-only, or type deduction fails
    """

@overload
def _create_internal_op_call(
    op_name: str,
    args: Sequence[Expr],
    kwargs: Mapping[
        str,
        int
        | bool
        | str
        | float
        | DataType
        | MemorySpace
        | TensorLayout
        | TileLayout
        | PadValue
        | SimtAxis
        | dict[str, str],
    ],
    span: Span,
) -> Call:
    """Create a Call expression for a compiler-internal operator. **Private.**

    Compiler-internal counterpart of :func:`create_op_call`: it reaches
    operators marked ``internal_only`` (e.g. the ``builtin.tensor.*`` chip
    dispatches that ``LowerHostTensorCollectives`` emits), which the
    user-facing path rejects by design. Reserved for the round-trip parser,
    which must rebuild the printer-emitted ``pl.builtin.<ns>.<op>(...)`` form
    that no DSL wrapper can spell — and which re-checks the invariants the
    printer stamps before calling in, so the guard is enforced at the
    user-facing surface rather than dropped. Op builders and DSL wrappers keep
    using :func:`create_op_call`.

    Args:
        op_name: Name of the registered operator
        args: Positional Expr arguments
        kwargs: Keyword arguments (metadata)
        span: Source location

    Returns:
        Call expression with automatically deduced result type

    Raises:
        Exception: If operator is not registered or type deduction fails
    """

@overload
def _create_internal_op_call(
    op_name: str,
    args: Sequence[Expr],
    kwargs: Mapping[
        str,
        int
        | bool
        | str
        | float
        | DataType
        | MemorySpace
        | TensorLayout
        | TileLayout
        | PadValue
        | SimtAxis
        | dict[str, str],
    ],
    type: Type,
    span: Span,
) -> Call:
    """Create an internal Buffer call with a validated explicit result descriptor.

    Only operators registered with explicit type validation accept this form.
    The descriptor is stored in the result type; runtime values stay in args.
    """

def bind_result_storage(call: Call, destinations: Sequence[MemRef | None]) -> Call:
    """Bind detached producer results to explicit storage without changing inferred value types."""
    ...

def set_call_attrs(call: Call, attrs: Mapping[str, object]) -> Call:
    """Return a copy of ``call`` with compiler-internal ``attrs_`` set.

    Used by the round-trip parser to re-attach generic op-call attrs (e.g.
    ``pipeline_membership``) surfaced by the printer as ``attrs={...}``; op DSL
    wrappers / IR builders take no attrs parameter, so the call is built first
    and attrs are layered on here.

    Args:
        call: The Call to copy
        attrs: Compiler-internal metadata to attach

    Returns:
        A new Call with the given attrs
    """

def is_device_function_type(func_type: FunctionType) -> bool:
    """Whether this function executes device IR, including SIMT and VF helpers."""
    ...

def is_incore_type(func_type: FunctionType) -> bool:
    """Check if a FunctionType is an InCore variant (InCore, AIC, or AIV).

    Args:
        func_type: The function type to check

    Returns:
        True if the type is InCore, AIC, or AIV
    """

def is_orchestration_like(func_type: FunctionType) -> bool:
    """Check if a FunctionType has an orchestration body (Orchestration or Graph).

    Both are host/AICPU task-orchestration code, so a caller that acts on a
    function *because it orchestrates tasks* must accept either. Prefer this
    over ``func_type == FunctionType.Orchestration``, which silently skips
    Graph bodies.

    Args:
        func_type: The function type to check

    Returns:
        True if the type is Orchestration or Graph
    """

def level_to_linqu_level(level: Level) -> int:
    """Map Level enum value to Linqu hierarchy level number (0-7).

    Multiple Level values may map to the same Linqu level
    (e.g. AIV, AIC, CORE_GROUP all map to 0).

    Args:
        level: The hierarchy level

    Returns:
        Integer Linqu level (0-7)
    """

def get_public_op_names() -> list[str]:
    """Return sorted registry names of user-facing IR operators."""

def is_op_registered(op_name: str) -> bool:
    """Check if an operator is registered.

    Args:
        op_name: Name of the operator to check

    Returns:
        True if the operator is registered, False otherwise
    """

def _get_a5_c2v_row_tail_box_stride(type: Type) -> int | None:
    """Return the box lane stride for an A5 compact FP32 C2V row tail, or None."""
    ...

def get_op(op_name: str) -> Op:
    """Get an operator instance by name.

    Args:
        op_name: Name of the operator

    Returns:
        The operator instance

    Raises:
        Exception: If operator is not registered
    """

def get_op_memory_spec(op_name: str) -> dict[str, Any] | None:
    """Get memory space specification for a registered operator.

    Args:
        op_name: Name of the operator

    Returns:
        Dict with 'input_constraints' (list of lists of MemorySpace) and
        'output_memory' keys, or None if the operator has no memory spec or
        is not registered. 'output_memory' is one of:

        * A ``MemorySpace`` — fixed or kwarg-resolved (e.g. `tile.matmul` →
          ``MemorySpace.Acc``).
        * ``'inherit_from_input'`` — the output takes its memory space from
          the first tile-typed input (e.g. `tile.slice`, `tile.reshape`).
        * ``'deferred'`` — a retargetable producer whose ``target_memory``
          kwarg was absent; `InferTileMemorySpace` resolves it later from
          consumer demand (e.g. `tile.load`, `tile.create`).
        * ``None`` — no resolver registered for this op.
    """

class OpIRStage(enum.Enum):
    """Representation consumed and produced by an operator."""

    Functional = ...
    Buffer = ...

class BufferAccess(enum.Enum):
    """Access to buffer data or descriptor metadata; absence is explicit."""

    None_ = ...
    Read = ...
    Write = ...
    ReadWrite = ...

class BufferResultBehavior(enum.Enum):
    """Storage ownership of each actual SSA result."""

    None_ = ...
    Allocate = ...
    Alias = ...
    Borrow = ...
    Value = ...

class BufferArgEffect:
    """Explicit data and metadata effects of one buffer-stage operand."""

    @property
    def data(self) -> BufferAccess:
        """Access to lane data; Write does not imply full coverage."""
    @property
    def metadata(self) -> BufferAccess:
        """Access to descriptor state, including dynamic valid extents."""
    @property
    def non_memory(self) -> bool:
        """Whether the operand contains only non-memory scalar values."""

class BufferResultSpec:
    """Storage ownership and alias source of one actual SSA result."""

    @property
    def behavior(self) -> BufferResultBehavior:
        """The declared ownership behavior."""
    @property
    def alias_arg(self) -> int | None:
        """Source operand for Alias/Borrow, absent for other behaviors."""

def get_op_ir_stage(op_name: str) -> OpIRStage:
    """Get the operator's typed representation stage."""

def get_op_buffer_arg_effect(op_name: str, arg_index: int) -> BufferArgEffect:
    """Get declared buffer data/metadata effects; fail on missing classification."""

def get_op_buffer_result_spec(op_name: str, result_index: int = 0) -> BufferResultSpec:
    """Get one buffer result's ownership; zero-result ops declare None_ at index 0."""

class ArgEffect(enum.Enum):
    """What executing an operator does to the buffer one argument names."""

    Read = ...
    """Read, never written. The default for an argument the operator does not name."""

    Write = ...
    """Overwritten without being read first (a destination operand)."""

    ReadWrite = ...
    """Read and written — accumulate, atomic update, partial in-place rewrite."""

class WriteChannel(enum.Enum):
    """The hardware path an operator's writes travel."""

    Dma = ...
    """MTE3 / DMA store path (tile.store, tensor.assemble, cross-rank put/get)."""

    Scalar = ...
    """Scalar D-cache write path (tensor.write)."""

    Simt = ...
    """SIMT lane stores, separate from controller scalar stores and DMA."""

def get_op_arg_effect(op_name: str, arg_index: int, **kwargs: Any) -> ArgEffect:
    """Effect an operator has on one positional argument.

    Args:
        op_name: Name of the operator
        arg_index: Positional argument index
        **kwargs: The kwargs a call would carry, for operators whose effect
            depends on one (an atomic ``tile.store`` reads the accumulator it
            adds into; ``pld.system.notify`` accumulates unless ``op`` selects
            the set form)

    Returns:
        The declared effect, or ``ArgEffect.Read`` for an argument the operator
        did not name

    Raises:
        Exception: If operator is not registered
    """

def op_has_declared_arg_effects(op_name: str) -> bool:
    """Whether an operator declared its per-argument effects.

    Args:
        op_name: Name of the operator

    Returns:
        False when the operator was never classified — distinct from a
        declared read-only operator, so an analysis can refuse to guess

    Raises:
        Exception: If operator is not registered
    """

def op_has_declared_arg_effect(op_name: str, arg_index: int) -> bool:
    """Whether the registration reached a verdict about one argument.

    Args:
        op_name: Name of the operator
        arg_index: Positional argument index

    Returns:
        True when the operator named this argument, or declared with
        ``no_arg_writes()`` that it writes through none of them. False when it
        classified only *other* arguments — the resulting ``Read`` for this one
        is a default, not a decision.

    Raises:
        Exception: If operator is not registered
    """

def get_op_write_channel(op_name: str) -> WriteChannel | None:
    """The hardware path an operator's writes travel.

    Args:
        op_name: Name of the operator

    Returns:
        The declared channel, or None when the operator declared none (it
        writes nothing, or its writes are not GM stores)

    Raises:
        Exception: If operator is not registered
    """

class LaneInvariantArg(enum.Enum):
    """Why an argument carries no lane-indexed data under automatic AIV splitting.

    Declared only for the arguments an operator's own ``f_deduce_type`` cannot
    speak about; ``LowerAutoVectorSplit`` decides every other operand by
    re-deducing the halved call. See ``docs/en/dev/passes/22-lower_auto_vector_split.md``.
    """

    Scratch = ...
    """Hardware workspace. Full width and halved are both correct."""

    IndexAddressedSource = ...
    """Lookup table read at absolute indices. Only full width is correct."""

    AbsoluteIndexedDestination = ...
    """Destination written at absolute indices. Only full width is correct."""

def get_op_lane_invariant_arg(op_name: str, arg_index: int) -> LaneInvariantArg | None:
    """Why one positional argument carries no lane-indexed data.

    Args:
        op_name: Name of the operator
        arg_index: Positional argument index

    Returns:
        The declared kind, or None when the operator did not declare this
        argument — automatic AIV splitting then treats it as per-lane data
        whenever type deduction cannot decide for itself.

    Raises:
        Exception: If operator is not registered
    """

def get_op_tuple_result_aliases(op_name: str) -> dict[int, int]:
    """Map tuple result indices to the input tensor arguments they alias."""

def get_op_output_arity(op_name: str) -> int:
    """Number of values an operator produces.

    A statement-only operator returning ``VoidType`` has arity 0. Ordinary operators
    have arity 1. A multi-output operator has arity N > 1 and a deduced
    result of ``TupleType`` with exactly N elements. Codegen reads the arity from
    here rather than restating it per emitter.

    Args:
        op_name: Name of the operator

    Returns:
        The declared output arity

    Raises:
        Exception: If operator is not registered
    """

def get_op_mutable_session_arg(op_name: str) -> int | None:
    """Index of the mutable AsyncSession argument, if present."""

def op_arg_is_workspace(op_name: str, arg_index: int) -> bool:
    """Whether an argument is compiler-supplied scratch rather than a result.

    A Functional-stage multi-output operator declares its written arguments as
    workspace or as tensor operands returned through a specified tuple element.

    Args:
        op_name: Name of the operator
        arg_index: Positional argument index

    Returns:
        True when the registration declared this argument a workspace

    Raises:
        Exception: If operator is not registered
    """

def get_op_argument_count(op_name: str) -> int:
    """Number of arguments an operator's registration documents.

    Args:
        op_name: Name of the operator

    Returns:
        The documented argument count (0 for an operator taking no arguments)

    Raises:
        Exception: If operator is not registered
    """

# ========== Op Conversion Registry ==========

def register_op_conversion(from_op: str, to_op: str) -> None:
    """Register a simple tensor-to-tile op name mapping.

    Args:
        from_op: Source op name (e.g., 'tensor.add')
        to_op: Target op name (e.g., 'tile.add')
    """

def register_op_conversion_custom(from_op: str, func: object) -> None:
    """Register a custom conversion function for a tensor op.

    Args:
        from_op: Source op name
        func: Callable(args, kwargs, span) -> Expr | tuple[list[Stmt], Expr]
    """

def has_op_conversion(op_name: str) -> bool:
    """Check if a conversion rule exists for an operator.

    Args:
        op_name: The operator name to check
    """

# ========== IR Builder ==========

class IRBuilder:
    """IR Builder for incremental IR construction with context management.

    The IRBuilder provides a stateful API for building IR incrementally using
    Begin/End patterns. It maintains a context stack to track nested scopes
    and validates proper construction.
    """

    def __init__(self) -> None:
        """Create an IR builder."""

    def begin_simt_scope(self, block_dims: Sequence[Expr], span: Span) -> None:
        """Begin a transient SIMT region with implicit captures."""

    def end_simt_scope(self, span: Span, private_scalars: Sequence[Var] = ()) -> SimtScopeStmt:
        """End the transient SIMT region."""

    def begin_reg_scope(self, span: Span, auto_sync: bool = True) -> None:
        """Begin an implicit-capture register region."""

    def emit_reg_mem_bar(self, kind: str, span: Span) -> None:
        """Emit an explicit UB ordering barrier in the current register scope."""

    def end_reg_scope(self, span: Span) -> Stmt:
        """End a register region and return the built RegScopeStmt."""

    def emit_reg(
        self, name: str, op_name: str, args: Sequence[Expr], kwargs: dict[str, Any], span: Span
    ) -> Var:
        """Infer, validate and assign a register operation inside the open RegScope."""

    def emit_reg_store(
        self,
        name: str,
        tile: Expr,
        offset: Expr,
        value: Expr,
        mask: Expr | None,
        span: Span,
        *,
        block_stride: int | None = None,
    ) -> Var:
        """Assign a register store's Tile alias result."""

    # Function building
    def begin_function(
        self,
        name: str,
        span: Span,
        type: FunctionType = FunctionType.Opaque,
        level: Level | None = None,
        role: Role | None = None,
        attrs: dict[str, Any] | None = None,
        requires_runtime_binding: bool = False,
        ir_stage: FunctionIRStage = FunctionIRStage.Functional,
    ) -> None:
        """Begin building a function.

        Args:
            name: Function name
            span: Source location for function definition
            type: Function type (default: Opaque)
            level: Hierarchy level (default: None)
            role: Function role (default: None)
            attrs: Function-level attributes dict (default: None)
            requires_runtime_binding: True for abstract SubWorkers bound at runtime (default: False)
            ir_stage: Function body representation (default: Functional)
        """

    def func_arg(
        self,
        name: str,
        type: Type,
        span: Span,
        direction: ParamDirection = ParamDirection.In,
    ) -> Var:
        """Add a function parameter.

        Args:
            name: Parameter name
            type: Parameter type
            span: Source location for parameter
            direction: Parameter direction (default: In)

        Returns:
            Variable representing the parameter
        """

    def return_type(self, type: Type) -> None:
        """Add a return type to the current function.

        Args:
            type: Return type
        """

    def add_function_attrs(self, attrs: dict[str, Any]) -> None:
        """Merge attributes into the current function.

        Attributes normally arrive at ``begin_function``. A ``pl.func_attr({...})``
        body prologue is evaluated only after the parameters bind — which is what
        lets an attribute reference a parameter — so it merges here instead.

        Args:
            attrs: Attribute dict to merge

        Raises:
            RuntimeError: If not inside a function context
            ValueError: If a key is already present (attrs are unique-keyed)
        """

    def end_function(self, end_span: Span) -> Function:
        """End building a function.

        Args:
            end_span: Source location for end of function

        Returns:
            The built function
        """

    # For loop building
    def begin_for_loop(
        self,
        loop_var: Var,
        start: Expr,
        stop: Expr,
        step: Expr,
        span: Span,
        kind: ForKind = ForKind.Sequential,
        attrs: dict[str, object] | list[tuple[str, object]] | None = None,
        hardware_loop_policy: HardwareLoopPolicy = HardwareLoopPolicy.Auto,
    ) -> None:
        """Begin building a for loop.

        Args:
            loop_var: Loop variable
            start: Start value expression
            stop: Stop value expression
            step: Step value expression
            span: Source location for loop definition
            kind: Loop kind (default: Sequential)
            attrs: Loop-level attributes (default: empty)
            hardware_loop_policy: Auto (default) or Require. Require needs a Sequential
                loop inside RegScope, INDEX start=0 and step=1, and empty attrs.
        """

    def add_iter_arg(self, iter_arg: IterArg) -> None:
        """Add an iteration argument to the current for loop.

        Args:
            iter_arg: Iteration argument with initial value
        """

    def add_return_var(self, var: Var) -> None:
        """Add a return variable to the current for loop.

        Args:
            var: Return variable
        """

    def end_for_loop(self, end_span: Span) -> ForStmt:
        """End building a for loop.

        Args:
            end_span: Source location for end of loop

        Returns:
            The built for statement
        """

    # While loop building
    def begin_while_loop(self, condition: Expr, span: Span) -> None:
        """Begin building a while loop.

        Creates a new while loop context. Must be closed with end_while_loop().

        Args:
            condition: Condition expression
            span: Source location for loop definition
        """

    def add_while_iter_arg(self, iter_arg: IterArg) -> None:
        """Add an iteration argument to the current while loop.

        Iteration arguments are loop-carried values (SSA-style).

        Args:
            iter_arg: Iteration argument with initial value
        """

    def add_while_return_var(self, var: Var) -> None:
        """Add a return variable to the current while loop.

        Return variables capture the final values of iteration arguments.

        Args:
            var: Return variable
        """

    def set_while_loop_condition(self, condition: Expr) -> None:
        """Set the condition for the current while loop.

        Used to update the loop condition after setting up iter_args. This allows
        the condition to reference iter_arg variables that are defined in the loop.

        Args:
            condition: New condition expression
        """

    def end_while_loop(self, end_span: Span) -> WhileStmt:
        """End building a while loop.

        Finalizes the loop and returns it.

        Args:
            end_span: Source location for end of loop

        Returns:
            The built while statement
        """

    # If statement building
    def begin_if(self, condition: Expr, span: Span) -> None:
        """Begin building an if statement.

        Args:
            condition: Condition expression
            span: Source location for if statement
        """

    def begin_else(self, span: Span) -> None:
        """Begin the else branch of the current if statement.

        Args:
            span: Source location for else keyword
        """

    def add_if_return_var(self, var: Var) -> None:
        """Add a return variable to the current if statement.

        Args:
            var: Return variable
        """

    def end_if(self, end_span: Span) -> IfStmt:
        """End building an if statement.

        Args:
            end_span: Source location for end of if

        Returns:
            The built if statement
        """

    # Scope building
    def begin_scope(
        self,
        scope_kind: ScopeKind,
        span: Span,
        level: Level | None = None,
        role: Role | None = None,
        split: SplitMode | None = None,
        name_hint: str = "",
        core_num: Expr | None = None,
        sync_start: bool | None = None,
        manual: bool | None = None,
        attrs: list[tuple[str, Any]] | None = None,
    ) -> None:
        """Begin building a scope statement.

        Args:
            scope_kind: The kind of scope (e.g., ScopeKind.InCore)
            span: Source location for scope statement
            level: Hierarchy level (default: None)
            role: Hierarchy scope role (default: None)
            split: Split mode for cross-core transfer (default: None)
            name_hint: User-provided scope name hint (default: empty, auto-generated)
            core_num: SPMD block count expression (default: None)
            sync_start: Require sync-start for SPMD dispatch (default: None)
            manual: Required for ``ScopeKind.Runtime`` — selects manual vs.
                auto dependency tracking. Must be None for other scope kinds.
        """

    def end_scope(
        self,
        end_span: Span,
        devices: Sequence[int] = (),
        slots: Sequence[WindowBuffer] = (),
        attrs: dict[str, Any] | list[tuple[str, Any]] | None = None,
        engines: Sequence[str] = (),
    ) -> ScopeStmt:
        """End building a scope statement.

        Args:
            end_span: Source location for end of scope
            devices: Device indices for a communication-domain scope.
            slots: Window allocations for a communication-domain scope.
            engines: Required async workspace engines.
            attrs: Additional metadata resolved after body-local definitions.

        Returns:
            The built scope statement
        """

    # Program building
    def begin_program(self, name: str, span: Span) -> None:
        """Begin building a program.

        Args:
            name: Program name
            span: Source location for program definition
        """

    def declare_function(self, func_name: str) -> GlobalVar:
        """Declare a function and get its GlobalVar for cross-function calls.

        Args:
            func_name: Function name to declare

        Returns:
            GlobalVar that can be used in Call expressions
        """

    def get_global_var(self, func_name: str) -> GlobalVar:
        """Get GlobalVar for a declared function.

        Args:
            func_name: Function name

        Returns:
            GlobalVar for the function
        """

    def add_function(self, func: Function) -> None:
        """Add a completed function to the current program.

        Args:
            func: Function to add
        """

    def end_program(self, end_span: Span) -> Program:
        """End building a program.

        Args:
            end_span: Source location for end of program

        Returns:
            The built program
        """

    def get_function_return_types(self, gvar: GlobalVar) -> list[Type]:
        """Get return types for a function by its GlobalVar.

        Returns the return types for a function if it has been added to the program.
        Returns empty list if not inside a program or function not yet added.

        Args:
            gvar: GlobalVar for the function

        Returns:
            Vector of return types
        """

    # Statement recording
    def set_yield(self, values: list[Expr], span: Span) -> None:
        """Set the current control-flow body results."""

    def emit(self, stmt: Stmt) -> None:
        """Emit a statement in the current context.

        Args:
            stmt: Statement to emit
        """

    def push_pending_leading_comments(self, comments: list[str]) -> None:
        """Push leading comments onto the pending stack.

        The DSL parser calls this before dispatching to a ``parse_*`` helper.
        Pair every push with exactly one ``pop_pending_leading_comments``.

        Args:
            comments: Comment lines (without leading ``#``)
        """

    def pop_pending_leading_comments(self) -> list[str]:
        """Pop the top pending entry, returning whatever stayed unconsumed.

        Returns ``[]`` when the matching emit already consumed the queue.
        """

    def assign(self, var: Var, value: Expr, span: Span) -> AssignStmt:
        """Create an assignment statement and emit it.

        Args:
            var: Variable to assign to
            value: Expression value
            span: Source location for assignment

        Returns:
            The created assignment statement
        """

    def var(self, name: str, type: Type, span: Span) -> Var:
        """Create a variable (does not emit).

        Args:
            name: Variable name
            type: Variable type
            span: Source location

        Returns:
            The created variable
        """

    @overload
    def return_(self, values: list[Expr], span: Span) -> ReturnStmt:
        """Create a return statement and emit it.

        Args:
            values: List of expressions to return
            span: Source location for return statement

        Returns:
            The created return statement
        """

    @overload
    def return_(self, span: Span) -> ReturnStmt:
        """Create an empty return statement and emit it.

        Args:
            span: Source location for return statement

        Returns:
            The created return statement
        """

    # Context state queries
    def in_function(self) -> bool:
        """Check if currently inside a function.

        Returns:
            True if inside a function context
        """

    def in_loop(self) -> bool:
        """Check if currently inside a for loop.

        Returns:
            True if inside a for loop context
        """

    def in_if(self) -> bool:
        """Check if currently inside an if statement.

        Returns:
            True if inside an if statement context
        """

    def in_program(self) -> bool:
        """Check if currently inside a program.

        Returns:
            True if inside a program context
        """

class ProgramBuilder:
    """Helper for building programs within a program context.

    This class is used as a context manager helper for IRBuilder.program().
    It provides methods for declaring functions, managing GlobalVars, and
    constructing the final Program.
    """

    def declare_function(self, name: str) -> GlobalVar:
        """Declare a function and get its GlobalVar for cross-function calls.

        This should be called before building the function to enable other
        functions to reference it via Call expressions.

        Args:
            name: Function name to declare

        Returns:
            GlobalVar that can be used in Call expressions
        """

    def get_global_var(self, name: str) -> GlobalVar:
        """Get GlobalVar for a declared function.

        Args:
            name: Function name

        Returns:
            GlobalVar for the function

        Raises:
            RuntimeError: If function not declared
        """

    def add_function(self, func: Function) -> None:
        """Add a function to the program.

        The function name must match a previously declared function name.

        Args:
            func: Function to add
        """

    def get_result(self) -> Program:
        """Get the built Program.

        Returns:
            The completed program IR node

        Raises:
            AssertionError: If called before program is complete
        """

# ========== Python Printer ==========
def python_print(
    node: IRNode,
    prefix: str = "pl",
    concise: bool = False,
    format: bool = True,
    explicit_layout: bool = False,
) -> str:
    """Print an IR node as a Python string.

    Args:
        node: IR node to print
        prefix: Module prefix (default ``pl``). ``pld`` is reserved for
            ``pypto.language.distributed`` when printing a Program.
        concise: If true, omit intermediate type annotations (default false)
        format: If true, apply registered format callback (default true)
        explicit_layout: If true, print every tile's fully-resolved
            blayout/slayout/fractal (including tiles whose canonical view is
            absent) so the output is self-describing for layouts (default false)

    Returns:
        String representation of the IR node

    Raises:
        ValueError: If ``prefix="pld"`` is used to print a Program
    """

def python_print_type(
    type: Type, prefix: str = "pl", format: bool = True, explicit_layout: bool = False
) -> str:
    """Print a Type object as a Python string.

    Args:
        type: Type object to print
        prefix: Module prefix (default 'pl' for 'import pypto.language as pl')
        format: If true, apply registered format callback (default true)
        explicit_layout: If true, print fully-resolved tile layouts (default false)

    Returns:
        String representation of the Type
    """

def register_format_callback(callback: Callable[[str], str] | None) -> None:
    """Register a Python callable to post-process printed IR output.

    The callback receives a code string and returns the formatted code.
    Pass None to unregister and revert to raw output.
    """

def add(lhs: Expr, rhs: Expr, span: Span = ...) -> Expr:
    """Addition operator (lhs + rhs)."""

def sub(lhs: Expr, rhs: Expr, span: Span = ...) -> Expr:
    """Subtraction operator (lhs - rhs)."""

def mul(lhs: Expr, rhs: Expr, span: Span = ...) -> Expr:
    """Multiplication operator (lhs * rhs)."""

def truediv(lhs: Expr, rhs: Expr, span: Span = ...) -> Expr:
    """True division operator (lhs / rhs)."""

def floordiv(lhs: Expr, rhs: Expr, span: Span = ...) -> Expr:
    """Floor division operator (lhs // rhs)."""

def mod(lhs: Expr, rhs: Expr, span: Span = ...) -> Expr:
    """Modulo operator (lhs % rhs)."""

def pow(lhs: Expr, rhs: Expr, span: Span = ...) -> Expr:
    """Power operator (lhs ** rhs)."""

def eq(lhs: Expr, rhs: Expr, span: Span = ...) -> Expr:
    """Equality operator (lhs == rhs)."""

def ne(lhs: Expr, rhs: Expr, span: Span = ...) -> Expr:
    """Inequality operator (lhs != rhs)."""

def lt(lhs: Expr, rhs: Expr, span: Span = ...) -> Expr:
    """Less than operator (lhs < rhs)."""

def le(lhs: Expr, rhs: Expr, span: Span = ...) -> Expr:
    """Less than or equal operator (lhs <= rhs)."""

def gt(lhs: Expr, rhs: Expr, span: Span = ...) -> Expr:
    """Greater than operator (lhs > rhs)."""

def ge(lhs: Expr, rhs: Expr, span: Span = ...) -> Expr:
    """Greater than or equal operator (lhs >= rhs)."""

def neg(operand: Expr, span: Span = ...) -> Expr:
    """Negation operator (-operand)."""

def cast(operand: Expr, dtype: DataType, span: Span = ...) -> Expr:
    """Cast operator (cast operand to dtype)."""

def bit_and(lhs: Expr, rhs: Expr, span: Span = ...) -> Expr:
    """Bitwise and operator (lhs & rhs)."""

def bit_or(lhs: Expr, rhs: Expr, span: Span = ...) -> Expr:
    """Bitwise or operator (lhs | rhs)."""

def bit_xor(lhs: Expr, rhs: Expr, span: Span = ...) -> Expr:
    """Bitwise xor operator (lhs ^ rhs)."""

def bit_shift_left(lhs: Expr, rhs: Expr, span: Span = ...) -> Expr:
    """Bitwise left shift operator (lhs << rhs)."""

def bit_shift_right(lhs: Expr, rhs: Expr, span: Span = ...) -> Expr:
    """Bitwise right shift operator (lhs >> rhs)."""

def bit_not(operand: Expr, span: Span = ...) -> Expr:
    """Bitwise not operator (~operand)."""

def not_(operand: Expr, span: Span = ...) -> Expr:
    """Logical not operator (not operand)."""

def and_(lhs: Expr, rhs: Expr, span: Span = ...) -> Expr:
    """Logical and operator (lhs and rhs)."""

def or_(lhs: Expr, rhs: Expr, span: Span = ...) -> Expr:
    """Logical or operator (lhs or rhs)."""

def min_(lhs: Expr, rhs: Expr, span: Span = ...) -> Expr:
    """Minimum operator (min(lhs, rhs))."""

def max_(lhs: Expr, rhs: Expr, span: Span = ...) -> Expr:
    """Maximum operator (max(lhs, rhs))."""

class ParentStmtAnalysis:
    """Utility class for analyzing parent-child relationships in statement trees.

    This class builds a mapping from each statement to its parent statement within
    a function's body. It is useful for passes that need to traverse upward in the
    IR tree or understand the context of a statement.

    Example usage:
        analysis = ir.ParentStmtAnalysis()
        analysis.build_map(function)
        parent = analysis.get_parent(some_stmt)
        if parent:
            # Use parent statement

    Note: The analysis becomes invalid after IR transformations. Call build_map again
    if the IR tree is modified.
    """

    def __init__(self) -> None:
        """Create a ParentStmtAnalysis instance."""

    def build_map(self, func: Function) -> None:
        """Build the parent mapping from a function's body.

        Traverses the function's statement tree and records parent-child relationships.
        This method clears any existing mapping before building the new one.

        Args:
            func: The function to analyze

        Parent relationships established:
        - For SeqStmts: Each child statement's parent is the SeqStmts
        - For IfStmt: then_body and else_body (if present) have IfStmt as parent
        - For ForStmt: body has ForStmt as parent
        - Root statement (function.body) has no parent
        """

    def get_parent(self, stmt: Stmt) -> Stmt | None:
        """Get the parent statement of a given statement.

        Args:
            stmt: The statement to query

        Returns:
            Parent statement, or None if:
            - stmt is the root statement (function body)
            - stmt is not found in the analyzed tree
            - stmt is None
        """

    def has_parent(self, stmt: Stmt) -> bool:
        """Check if a statement has a recorded parent.

        Args:
            stmt: The statement to check

        Returns:
            True if stmt has a parent in the map, False otherwise
        """

    def clear(self) -> None:
        """Clear the parent mapping.

        Removes all recorded parent-child relationships. Useful for reusing
        the same ParentStmtAnalysis instance with different functions.
        """

def flatten_to_stmts(stmt: Stmt) -> list[Stmt]:
    """Unwrap a statement into a flat list.

    Returns children of SeqStmts, or a single-element list.
    """

def collect_def_vars(stmt: Stmt) -> list[Var]:
    """Collect all AssignStmt LHS variables (definition sites) from a statement tree."""

def substitute_expr(expr: Expr, var_map: list[tuple[Var, Var]]) -> Expr:
    """Substitute variables in an expression using a list of (original_var, replacement_var) pairs."""

def substitute_stmt(body: Stmt, var_map: list[tuple[Var, Var]]) -> Stmt:
    """Substitute variable references in a statement subtree using (original_var, replacement_var) pairs."""

@overload
def deep_clone(
    body: ControlFlowBody, var_map: list[tuple[Var, Expr]] = ...
) -> tuple[ControlFlowBody, list[tuple[Var, Var]]]:
    """Clone a control-flow body using one variable mapping for statements and yielded values."""

@overload
def deep_clone(
    body: Stmt,
    var_map: list[tuple[Var, Expr]] = ...,
) -> tuple[Stmt, list[tuple[Var, Var]]]:
    """Deep-clone a statement subtree, creating fresh Var objects at definition sites.

    All Var, IterArg, and MemRef objects at definition sites inside the statement
    tree are freshly created to avoid shared identity with the original.

    Args:
        body: The statement subtree to clone
        var_map: Optional seeded substitutions. Each (original_var, replacement_expr)
            pair replaces references to original_var with replacement_expr inside
            the clone (including expressions embedded in type annotations).

    Returns:
        Tuple of (cloned_body, def_var_map) where def_var_map is a list of
        (original_var, cloned_var) pairs for the definition sites freshly
        cloned by the traversal. Seeded entries from var_map are NOT included.
    """

def make_call_result_type(return_types: Sequence[Type], is_submit: bool = False) -> Type:
    """Pack declared results, appending TaskId for Submit without flattening tuples.

    A plain call with no results has UnknownType; one result keeps its type;
    multiple results form a TupleType. Submit always returns a TupleType.
    """
    ...

def deduce_call_return_type(
    callee_params: Sequence[Var],
    args: Sequence[Expr],
    return_types: Sequence[Type],
    is_inline: bool = False,
    callee: Function | None = None,
    worker_dispatch: bool = False,
) -> list[Type]:
    """Deduce return types for a cross-function call.

    Substitutes dynamic shape variables in callee return types
    with concrete values from actual argument types.

    Args:
        callee_params: Callee function parameter variables
        args: Actual call argument expressions
        return_types: Callee's declared return types
        is_inline: Keep conflicting generic Tile physical extents provisional
            until inline expansion recovers each actual result type
        callee: Resolved callee for call-boundary validation
        worker_dispatch: Whether this call dispatches to a child worker

    Returns:
        Substituted return types (unchanged if no dynamic vars found)
    """

class IRVisitor:
    """Read-only IR visitor. Subclass and override visit_* methods.

    Default implementations recursively traverse all children.
    Call super().visit_*() from your override to keep the default recursion.
    """

    def __init__(self) -> None: ...
    def visit_program(self, program: Program) -> None:
        """Visit all functions in a program."""
    def visit_function(self, func: Function) -> None:
        """Visit a function's parameters and body."""
    def visit_expr(self, expr: Expr) -> None:
        """Dispatch to type-specific expression handler."""
    def visit_stmt(self, stmt: Stmt) -> None:
        """Dispatch to type-specific statement handler."""
    def visit_var_like(self, op: Var) -> None:
        """Visit Var/IterArg shared logic (type shape expressions)."""
    def visit_binary_expr(self, op: BinaryExpr) -> None:
        """Visit any binary expression (default: visit left and right)."""
    def visit_unary_expr(self, op: UnaryExpr) -> None:
        """Visit any unary expression (default: visit operand)."""
    def visit_var(self, op: Var) -> None: ...
    def visit_iter_arg(self, op: IterArg) -> None: ...
    def visit_mem_ref(self, op: MemRef) -> None: ...
    def visit_window_buffer(self, op: WindowBuffer) -> None: ...
    def visit_const_int(self, op: ConstInt) -> None: ...
    def visit_const_float(self, op: ConstFloat) -> None: ...
    def visit_const_bool(self, op: ConstBool) -> None: ...
    def visit_call(self, op: Call) -> None: ...
    def visit_submit(self, op: Submit) -> None: ...
    def visit_make_tuple(self, op: MakeTuple) -> None: ...
    def visit_tuple_get_item_expr(self, op: TupleGetItemExpr) -> None: ...
    # Individual binary expression handlers (default: delegates to visit_binary_expr)
    def visit_add(self, op: Add) -> None: ...
    def visit_sub(self, op: Sub) -> None: ...
    def visit_mul(self, op: Mul) -> None: ...
    def visit_floor_div(self, op: FloorDiv) -> None: ...
    def visit_floor_mod(self, op: FloorMod) -> None: ...
    def visit_float_div(self, op: FloatDiv) -> None: ...
    def visit_min(self, op: Min) -> None: ...
    def visit_max(self, op: Max) -> None: ...
    def visit_pow(self, op: Pow) -> None: ...
    def visit_eq(self, op: Eq) -> None: ...
    def visit_ne(self, op: Ne) -> None: ...
    def visit_lt(self, op: Lt) -> None: ...
    def visit_le(self, op: Le) -> None: ...
    def visit_gt(self, op: Gt) -> None: ...
    def visit_ge(self, op: Ge) -> None: ...
    def visit_and(self, op: And) -> None: ...
    def visit_or(self, op: Or) -> None: ...
    def visit_xor(self, op: Xor) -> None: ...
    def visit_bit_and(self, op: BitAnd) -> None: ...
    def visit_bit_or(self, op: BitOr) -> None: ...
    def visit_bit_xor(self, op: BitXor) -> None: ...
    def visit_bit_shift_left(self, op: BitShiftLeft) -> None: ...
    def visit_bit_shift_right(self, op: BitShiftRight) -> None: ...
    # Individual unary expression handlers (default: delegates to visit_unary_expr)
    def visit_abs(self, op: Abs) -> None: ...
    def visit_neg(self, op: Neg) -> None: ...
    def visit_not(self, op: Not) -> None: ...
    def visit_bit_not(self, op: BitNot) -> None: ...
    def visit_cast(self, op: Cast) -> None: ...
    # Statement handlers
    def visit_assign_stmt(self, op: AssignStmt) -> None: ...
    def visit_if_stmt(self, op: IfStmt) -> None: ...
    def visit_for_stmt(self, op: ForStmt) -> None: ...
    def visit_while_stmt(self, op: WhileStmt) -> None: ...
    def visit_in_core_scope_stmt(self, op: InCoreScopeStmt) -> None: ...
    def visit_cluster_scope_stmt(self, op: ClusterScopeStmt) -> None: ...
    def visit_graph_scope_stmt(self, op: GraphScopeStmt) -> None: ...
    def visit_reg_scope_stmt(self, op: RegScopeStmt) -> None: ...
    def visit_hierarchy_scope_stmt(self, op: HierarchyScopeStmt) -> None: ...
    def visit_spmd_scope_stmt(self, op: SpmdScopeStmt) -> None: ...
    def visit_split_aiv_scope_stmt(self, op: SplitAivScopeStmt) -> None: ...
    def visit_runtime_scope_stmt(self, op: RuntimeScopeStmt) -> None: ...
    def visit_comm_domain_scope_stmt(self, op: CommDomainScopeStmt) -> None: ...
    def visit_seq_stmts(self, op: SeqStmts) -> None: ...
    def visit_control_flow_body(self, body: ControlFlowBody) -> None:
        """Visit the statement sequence, then the yield operands."""
    def visit_return_stmt(self, op: ReturnStmt) -> None: ...
    def visit_eval_stmt(self, op: EvalStmt) -> None: ...
    def visit_simt_launch_stmt(self, op: SimtLaunchStmt) -> None: ...
    def visit_simt_scope_stmt(self, op: SimtScopeStmt) -> None: ...
    def visit_break_stmt(self, op: BreakStmt) -> None: ...
    def visit_continue_stmt(self, op: ContinueStmt) -> None: ...
    def visit_inline_stmt(self, op: InlineStmt) -> None: ...

class IRMutator:
    """IR mutator with copy-on-write semantics.

    Subclass and override visit_* methods to transform IR.
    Default implementations recurse into children and reconstruct
    nodes only when children change (copy-on-write).
    """

    def __init__(self) -> None: ...
    def visit_program(self, program: Program) -> Program:
        """Mutate all functions in a program."""
    def visit_function(self, func: Function) -> Function:
        """Mutate a function's body."""
    def visit_expr(self, expr: Expr) -> Expr:
        """Dispatch to type-specific expression mutator."""
    def visit_stmt(self, stmt: Stmt) -> Stmt:
        """Dispatch to type-specific statement mutator."""
    def visit_binary_expr(self, op: BinaryExpr) -> Expr:
        """Mutate any binary expression (default: visit children, reconstruct if changed)."""
    def visit_unary_expr(self, op: UnaryExpr) -> Expr:
        """Mutate any unary expression (default: visit operand, reconstruct if changed)."""
    def visit_var(self, op: Var) -> Expr: ...
    def visit_iter_arg(self, op: IterArg) -> Expr: ...
    def visit_mem_ref(self, op: MemRef) -> Expr: ...
    def visit_window_buffer(self, op: WindowBuffer) -> Expr: ...
    def visit_const_int(self, op: ConstInt) -> Expr: ...
    def visit_const_float(self, op: ConstFloat) -> Expr: ...
    def visit_const_bool(self, op: ConstBool) -> Expr: ...
    def visit_call(self, op: Call) -> Expr: ...
    def visit_submit(self, op: Submit) -> Expr: ...
    def visit_make_tuple(self, op: MakeTuple) -> Expr: ...
    def visit_tuple_get_item_expr(self, op: TupleGetItemExpr) -> Expr: ...
    # Individual binary expression handlers (default: delegates to visit_binary_expr)
    def visit_add(self, op: Add) -> Expr: ...
    def visit_sub(self, op: Sub) -> Expr: ...
    def visit_mul(self, op: Mul) -> Expr: ...
    def visit_floor_div(self, op: FloorDiv) -> Expr: ...
    def visit_floor_mod(self, op: FloorMod) -> Expr: ...
    def visit_float_div(self, op: FloatDiv) -> Expr: ...
    def visit_min(self, op: Min) -> Expr: ...
    def visit_max(self, op: Max) -> Expr: ...
    def visit_pow(self, op: Pow) -> Expr: ...
    def visit_eq(self, op: Eq) -> Expr: ...
    def visit_ne(self, op: Ne) -> Expr: ...
    def visit_lt(self, op: Lt) -> Expr: ...
    def visit_le(self, op: Le) -> Expr: ...
    def visit_gt(self, op: Gt) -> Expr: ...
    def visit_ge(self, op: Ge) -> Expr: ...
    def visit_and(self, op: And) -> Expr: ...
    def visit_or(self, op: Or) -> Expr: ...
    def visit_xor(self, op: Xor) -> Expr: ...
    def visit_bit_and(self, op: BitAnd) -> Expr: ...
    def visit_bit_or(self, op: BitOr) -> Expr: ...
    def visit_bit_xor(self, op: BitXor) -> Expr: ...
    def visit_bit_shift_left(self, op: BitShiftLeft) -> Expr: ...
    def visit_bit_shift_right(self, op: BitShiftRight) -> Expr: ...
    # Individual unary expression handlers (default: delegates to visit_unary_expr)
    def visit_abs(self, op: Abs) -> Expr: ...
    def visit_neg(self, op: Neg) -> Expr: ...
    def visit_not(self, op: Not) -> Expr: ...
    def visit_bit_not(self, op: BitNot) -> Expr: ...
    def visit_cast(self, op: Cast) -> Expr: ...
    # Statement handlers
    def visit_assign_stmt(self, op: AssignStmt) -> Stmt: ...
    def visit_if_stmt(self, op: IfStmt) -> Stmt: ...
    def visit_for_stmt(self, op: ForStmt) -> Stmt: ...
    def visit_while_stmt(self, op: WhileStmt) -> Stmt: ...
    def visit_in_core_scope_stmt(self, op: InCoreScopeStmt) -> Stmt: ...
    def visit_cluster_scope_stmt(self, op: ClusterScopeStmt) -> Stmt: ...
    def visit_graph_scope_stmt(self, op: GraphScopeStmt) -> Stmt: ...
    def visit_reg_scope_stmt(self, op: RegScopeStmt) -> Stmt: ...
    def visit_hierarchy_scope_stmt(self, op: HierarchyScopeStmt) -> Stmt: ...
    def visit_spmd_scope_stmt(self, op: SpmdScopeStmt) -> Stmt: ...
    def visit_split_aiv_scope_stmt(self, op: SplitAivScopeStmt) -> Stmt: ...
    def visit_runtime_scope_stmt(self, op: RuntimeScopeStmt) -> Stmt: ...
    def visit_comm_domain_scope_stmt(self, op: CommDomainScopeStmt) -> Stmt: ...
    def visit_seq_stmts(self, op: SeqStmts) -> Stmt: ...
    def visit_control_flow_body(self, body: ControlFlowBody) -> ControlFlowBody:
        """Visit the statement sequence, then the yield operands."""
    def visit_return_stmt(self, op: ReturnStmt) -> Stmt: ...
    def visit_eval_stmt(self, op: EvalStmt) -> Stmt: ...
    def visit_simt_launch_stmt(self, op: SimtLaunchStmt) -> Stmt: ...
    def visit_simt_scope_stmt(self, op: SimtScopeStmt) -> Stmt: ...
    def visit_break_stmt(self, op: BreakStmt) -> Stmt: ...
    def visit_continue_stmt(self, op: ContinueStmt) -> Stmt: ...
    def visit_inline_stmt(self, op: InlineStmt) -> Stmt: ...

def returned_param_indices(func: Function, program: Program) -> list[int | None]:
    """Trace each return to its external parameter."""
    ...

def delivered_param_indices(func: Function, program: Program) -> list[int | None]:
    """Read-only parameter provenance for values delivered to a caller.

    A single declared TupleType expands to its top-level elements. Otherwise,
    entries follow declared return positions, or the existing inferred map when
    no return types are declared. Nested tuple elements stay whole.
    Each index names a complete parameter with matching type and view; None is
    unknown identity, not proof of fresh storage. Unknown values keep their slots.
    Direct and assigned tensor calls use the same strict analysis. This map must not
    drive expression substitution because removing a call can erase effects.

    Args:
        func: Function whose delivered values are analyzed.
        program: Unchanged program used to resolve callees.

    Returns:
        Parameter index or None for each delivered value, in delivery order.

    Raises:
        ValueError: A reached host helper has non-terminal or competing returns,
            or an external return contract is malformed. Device return paths
            instead require unanimous parameter identity at each position.
    """
    ...

def get_reg_memory_effect(call: Call) -> dict[str, Any]:
    """Get memory effects; strided begin/end bound gaps, indexed endpoints are unknown."""
    ...

def get_reg_op_spec(op_name: str) -> dict[str, Any]:
    """Get register schema scope and emitter requirements."""
    ...

class HardwareLoopState(enum.Enum):
    """Static qualification, independent of final artifact evidence."""

    Eligible = 0
    Ineligible = 1
    Unknown = 2

class HardwareLoopProfile:
    """Target resource and dependency-preservation contract with unsigned counters."""

    supported: bool
    counter_bits: int
    allow_negative_step: bool
    max_trip_count: int
    max_depth: int
    max_body_nodes: int
    allow_scalar_carry: bool
    allow_reg_carry: bool
    allow_tile_carry: bool
    allowed_ops: list[str]
    def __init__(self) -> None: ...

class HardwareLoopQualification:
    state: Final[HardwareLoopState]
    reason: Final[str]
    trip_count: Final[int | None]
    post_iv: Final[int | None]
    loop_id: Final[str]
    lower: Final[int | None]
    upper: Final[int | None]
    step: Final[int | None]

def analyze_hardware_loop(loop: ForStmt, profile: HardwareLoopProfile) -> HardwareLoopQualification:
    """Reanalyze current loop and profile without persistent caches."""
    ...

def analyze_hardware_loops(program: Program, profile: HardwareLoopProfile) -> list[HardwareLoopQualification]:
    """Analyze a program in one bottom-up walk, with deterministic loop IDs."""
    ...

def verify_hardware_loop_requirement(loop: ForStmt, profile: HardwareLoopProfile) -> None:
    """Reject unqualified Require or missing hardware evidence, except static empty loops."""
    ...
