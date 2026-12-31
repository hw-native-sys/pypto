# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Type annotation resolution for IR parsing."""

import ast
from collections.abc import Callable, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, TypeGuard, cast

from pypto.language.scalar_conversion import (
    ArgumentDisposition,
    classify_scalar_conversion,
    integer_constant_fits_dtype,
)
from pypto.language.typing.dynamic import DynVar
from pypto.language.typing.scalar import Scalar
from pypto.language.typing.type_utils import implicit_tile_view_defaults
from pypto.pypto_core import DataType, ir

from .diagnostics import ParserError, ParserTypeError
from .expr_evaluator import ExprEvaluator
from .span_tracker import get_span_or_unknown

if TYPE_CHECKING:
    from pypto.ir import IRBuilder


def is_memref_param_annotation(node: ast.expr | None) -> bool:
    """Return True if ``node`` is a bare ``<mod>.MemRef`` or ``MemRef`` annotation."""
    return (isinstance(node, ast.Attribute) and node.attr == "MemRef") or (
        isinstance(node, ast.Name) and node.id == "MemRef"
    )


class MemRefSymbols:
    """Compile-time declarations visible to a kernel and its inline helpers.

    A Group supplies one namespace to its two members. The same explicit spelling
    can denote separate private Mat and Vec allocations there. The Tile use tells
    us which space to bind, including for untyped pl.MemRef("name") declarations.
    """

    def __init__(self, *, group: bool = False) -> None:
        self._group = group
        self._symbols: dict[object, ir.Var] = {}
        self._untyped: dict[int, str | ir.Var] = {}

    def _base(self, key: object, name: str, span: ir.Span) -> ir.Var:
        if key not in self._symbols:
            self._symbols[key] = ir.Var(name, ir.PtrType(), span)
        return self._symbols[key]

    def intern(
        self, key: str | int, name: str, span: ir.Span, space: ir.MemorySpace | None, namespace: object
    ) -> ir.Var:
        if not self._group or not isinstance(key, str):
            return self._base(key, name, span)
        if space is not None:
            return self._base((key, space), name, span)
        # An untyped name belongs to its declaring scope until a tile selects
        # the storage space. Forwarding the handle preserves this identity.
        base = self._base((key, namespace), name, span)
        self._untyped.setdefault(base.unique_id, key)
        return base

    def tile_base(self, base: ir.Var, space: ir.MemorySpace) -> ir.Var:
        binding = self._untyped.get(base.unique_id, base)
        if isinstance(binding, str):
            binding = self._base((binding, space), binding, base.span)
            self._untyped[base.unique_id] = binding
        return binding


def _is_dump_call(node: object, name: str | None = None) -> TypeGuard[ast.Call]:
    """Match private dump calls under the printer's configurable module prefix."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and (name is None or node.func.attr == name)
        and isinstance(node.func.value, ast.Attribute)
        and node.func.value.attr == "_dump"
        and isinstance(node.func.value.value, ast.Name)
    )


class _LocalDynamicSymbolRemapper(ir.IRMutator):
    """Rebind evaluated closure dimensions without mutating shared expressions."""

    def __init__(self) -> None:
        super().__init__()
        self.bindings: dict[str, ir.Var] = {}
        self.local_ids: set[int] = set()

    def bind(self, name: str, var: ir.Var) -> None:
        self.bindings[name] = var
        self.local_ids.add(var.unique_id)

    def visit_var(self, op: ir.Var) -> ir.Expr:
        # A parameter can have another symbol's name as its Python alias.
        # Already-local Vars must not be rebound through that second name.
        if op.unique_id in self.local_ids or not isinstance(op.type, ir.ScalarType):
            return op
        return self.bindings.get(op.name_hint, op)

    def visit_iter_arg(self, op: ir.IterArg) -> ir.Expr:
        # DynVars create plain Vars; loop carries are already lexical bindings.
        return op

    def remap(self, expr: ir.Expr) -> ir.Expr:
        return self.visit_expr(expr) if self.bindings else expr


if TYPE_CHECKING:
    from .span_tracker import SpanTracker


def _try_get_static_dim(dim: ir.Expr) -> int | None:
    """Return static int value from shape dim, or None if dynamic."""
    if isinstance(dim, ir.ConstInt):
        return dim.value
    return None


def _is_index_expr_type(t: "ir.Type | None") -> bool:
    """Whether ``t`` is admissible for a TileView/TensorView field expression.

    Mirrors the C++ contract: TileView fields are integer/index scalars
    (constants, dyn vars, and arithmetic over them). Excludes tile, tensor,
    tuple, float, and bool types.
    """
    if not isinstance(t, ir.ScalarType):
        return False
    return t.dtype == DataType.INDEX or t.dtype.is_int()


def _is_pl_yield_call(node: ast.expr) -> bool:
    """Detect ``pl.yield_(...)`` / bare ``yield_(...)`` call nodes.

    ``parse_yield_call`` sets control-flow body results as a side
    effect — incompatible with the pure-expression contract type-annotation
    parsing assumes.
    """
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Attribute) and func.attr == "yield_":
        return True
    return isinstance(func, ast.Name) and func.id == "yield_"


# Singleton marker annotations -> IR type getter. These types carry no subscript
# payload, so the annotation is a bare name. User source uses the exported DSL
# wrapper name; raw IR type names remain accepted as legacy aliases for
# previously serialized Python text.
#
# None of the raw names is exported by `pl` / `pld`, so they resolve here but
# cannot be evaluated as attributes. Python does not evaluate local-variable
# annotations, so a raw name still works in an `x: pl.AsyncEventType = ...`
# binding; ordinary Python execution of a parameter annotation needs a wrapper.
# Text parsing defers annotation evaluation, but the printer still uses wrapper
# names so existing scripts can also evaluate their signatures normally.
_MARKER_TYPE_GETTERS: dict[str, Callable[[], ir.Type]] = {
    "PrefetchAsyncContextType": ir.PrefetchAsyncContextType.get,
    "PrefetchAsyncContext": ir.PrefetchAsyncContextType.get,
    "AsyncEventType": ir.AsyncEventType.get,
    "AsyncEvent": ir.AsyncEventType.get,
    "SqueezeStore": ir.RegType.ureg,
    "SqueezeStoreType": ir.RegType.ureg,
    "AsyncSessionType": ir.AsyncSessionType.get,
    "AsyncSession": ir.AsyncSessionType.get,
    "CommCtxType": ir.CommCtxType.get,
    "CommCtx": ir.CommCtxType.get,
    "Ptr": ir.PtrType,
}


_TYPE_KIND_NAMES: dict[type, str] = {
    ir.TensorType: "Tensor",
    ir.TileType: "Tile",
    ir.ScalarType: "Scalar",
    ir.ArrayType: "Array",
    ir.TensorArrayType: "Tensor array",
    ir.RegType: "Reg",
}


def _dtypes_compatible(ann: DataType, inf: DataType) -> bool:
    """Check if annotation dtype is compatible with inferred dtype.

    INDEX is an internal type for loop variables / addressing. Users naturally
    annotate these as INT32/INT64, so INDEX is treated as compatible with any
    integer type.
    """
    if ann == inf:
        return True
    # INDEX is compatible with integer dtypes in both directions
    if ann == DataType.INDEX and inf.is_int():
        return True
    if inf == DataType.INDEX and ann.is_int():
        return True
    return False


class TypeResolver:
    """Resolves Python type annotations to IR types."""

    _DTYPE_MAP: dict[str, DataType] = {
        "FP4E2M1X2": DataType.FP4E2M1X2,
        "FP4E1M2X2": DataType.FP4E1M2X2,
        "fp4e2m1x2": DataType.FP4E2M1X2,
        "fp4e1m2x2": DataType.FP4E1M2X2,
        "FP8E4M3FN": DataType.FP8E4M3FN,
        "FP8E5M2": DataType.FP8E5M2,
        "FP8E8M0": DataType.FP8E8M0,
        "FP16": DataType.FP16,
        "FP32": DataType.FP32,
        "BF16": DataType.BF16,
        "HF4": DataType.HF4,
        "HF8": DataType.HF8,
        "INT4": DataType.INT4,
        "INT8": DataType.INT8,
        "INT16": DataType.INT16,
        "INT32": DataType.INT32,
        "INT64": DataType.INT64,
        "UINT4": DataType.UINT4,
        "UINT8": DataType.UINT8,
        "UINT16": DataType.UINT16,
        "UINT32": DataType.UINT32,
        "UINT64": DataType.UINT64,
        "BOOL": DataType.BOOL,
        "INDEX": DataType.INDEX,
        "TASK_ID": DataType.TASK_ID,
    }

    _DIRECTION_MAP: dict[str, "ir.ParamDirection"] = {
        "InOut": ir.ParamDirection.InOut,
        "Out": ir.ParamDirection.Out,
    }

    _LAYOUT_MAP: dict[str, "ir.TensorLayout"] = {
        "ND": ir.TensorLayout.ND,
        "DN": ir.TensorLayout.DN,
        "NZ": ir.TensorLayout.NZ,
        "MX_A_ZZ": ir.TensorLayout.MX_A_ZZ,
        "MX_B_NN": ir.TensorLayout.MX_B_NN,
        "MX_A_ND": ir.TensorLayout.MX_A_ND,
        "MX_B_DN": ir.TensorLayout.MX_B_DN,
        "NCHW": ir.TensorLayout.NCHW,
        "NHWC": ir.TensorLayout.NHWC,
        "NCDHW": ir.TensorLayout.NCDHW,
        "NC1HWC0": ir.TensorLayout.NC1HWC0,
    }

    _MEMORY_SPACE_MAP: dict[str, "ir.MemorySpace"] = {
        "DDR": ir.MemorySpace.DDR,
        "Vec": ir.MemorySpace.Vec,
        "Mat": ir.MemorySpace.Mat,
        "Left": ir.MemorySpace.Left,
        "Right": ir.MemorySpace.Right,
        "Acc": ir.MemorySpace.Acc,
        "Bias": ir.MemorySpace.Bias,
        "LeftScale": ir.MemorySpace.LeftScale,
        "RightScale": ir.MemorySpace.RightScale,
        "Scaling": ir.MemorySpace.Scaling,
        # Must mirror MemorySpaceToString (src/ir/memref.cpp) exactly: any name the
        # printer can emit has to parse back, or the round trip loses the space.
        "ScalarLocal": ir.MemorySpace.ScalarLocal,
    }

    def __init__(
        self,
        expr_evaluator: ExprEvaluator,
        scope_lookup: Callable[[str], Any | None] | None = None,
        span_tracker: "SpanTracker | None" = None,
        dyn_var_cache: dict[str, ir.Var] | None = None,
        parse_expression: Callable[[ast.expr], "ir.Expr"] | None = None,
        memref_symbols: MemRefSymbols | None = None,
    ):
        """Initialize type resolver.

        Args:
            expr_evaluator: Evaluator for resolving expressions from closure variables
            scope_lookup: Callback to look up variables in the parser scope
                (for Scalar IR vars used in inline annotations)
            span_tracker: Optional span tracker for accurate source locations
            dyn_var_cache: Optional shared cache mapping dynamic var names to ir.Var
                objects. When provided, multiple TypeResolvers share the same cache,
                ensuring the same DynVar produces the same ir.Var across functions
                in a program.
            parse_expression: Optional callback to the enclosing parser's full
                expression parser. Restores recorded calls in shape dimensions
                without repeating type inference. TileView/TensorView fields accept any
                index expression the DSL itself can parse (matching what the C++
                ``ir.TileView`` constructor accepts), not just integer constants
                and bare names.
            memref_symbols: Declarations shared by one kernel or Group and its helpers.
        """
        self.expr_evaluator = expr_evaluator
        self.scope_lookup = scope_lookup
        self.span_tracker = span_tracker
        self._dyn_var_cache: dict[str, ir.Var] = dyn_var_cache if dyn_var_cache is not None else {}
        self._base_ptr_cache: dict[str, ir.Var] = {}
        self._memref_symbols = memref_symbols or MemRefSymbols()
        self._memref_scope = object()
        self._local_dynamic_symbols = _LocalDynamicSymbolRemapper()
        self._parse_expression = parse_expression
        self._window_buffers: dict[str | int, tuple[str, ir.WindowBuffer]] = {}
        self._window_buffer_nodes: dict[str | int, ast.Call] = {}

    @classmethod
    def is_unnamed_memref_decl(cls, node: ast.expr) -> bool:
        """A declaration without a literal name creates fresh storage at each inline expansion."""
        return (
            isinstance(node, ast.Call)
            and cls._is_memref_node(node)
            and (not node.args or (len(node.args) == 1 and cls._is_memory_space_node(node.args[0])))
        )

    @staticmethod
    def is_window_buffer_annotation(node: ast.expr) -> bool:
        """Recognize the private, lossless window descriptor spelling."""
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"window_buffer", "window_ref"}
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "_dump"
            and isinstance(node.func.value.value, ast.Name)
            and node.func.value.value.id == "pl"
        )

    def register_window_definitions(self, root: ast.AST) -> None:
        """Collect definitions before resolving references in a function signature."""
        for node in ast.walk(root):
            if (
                isinstance(node, ast.Call)
                and self.is_window_buffer_annotation(node)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "window_buffer"
            ):
                self.register_window_buffer(node)

    def _window_buffer_key(self, node: ast.expr) -> str | int:
        """Read a named window reference, accepting earlier numeric IDs as well."""
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str) and node.value:
                return node.value
            if type(node.value) is int and node.value >= 0:
                return node.value
        raise ParserTypeError(
            "Window reference requires a non-empty string or a non-negative integer ID",
            span=self._get_span(node),
        )

    def _window_buffer_fields(self, node: ast.expr) -> dict[str, ast.expr]:
        """Read descriptor fields without resolving body-local expressions."""
        if (
            not self.is_window_buffer_annotation(node)
            or not isinstance(node, ast.Call)
            or not isinstance(node.func, ast.Attribute)
            or node.func.attr != "window_buffer"
            or len(node.args) > 3
        ):
            raise ParserTypeError(
                "Expected window_buffer(key, base=..., size=...) descriptor", span=self._get_span(node)
            )
        fields: dict[str, ast.expr] = dict(zip(("key", "base", "size"), node.args))
        for keyword in node.keywords:
            if keyword.arg not in {
                "key",
                "base",
                "size",
                "load_from_host",
                "store_to_host",
                "memory_source",
                "init",
            }:
                raise ParserTypeError("Unknown window_buffer keyword", span=self._get_span(keyword))
            if keyword.arg in fields:
                raise ParserTypeError(
                    f"Duplicate window_buffer field '{keyword.arg}'", span=self._get_span(keyword)
                )
            fields[keyword.arg] = keyword.value
        if not {"key", "base", "size"} <= fields.keys():
            raise ParserTypeError(
                "window_buffer requires a key, a base name, and a size", span=self._get_span(node)
            )
        return fields

    def register_window_buffer(self, node: ast.expr) -> None:
        """Record a descriptor before its body-local allocation has been parsed."""
        fields = self._window_buffer_fields(node)
        identifier = self._window_buffer_key(fields["key"])
        assert isinstance(node, ast.Call)
        previous = self._window_buffer_nodes.get(identifier)
        if previous is not None and ast.dump(previous) != ast.dump(node):
            raise ParserTypeError(
                f"Conflicting window_buffer descriptors for ID {identifier}", span=self._get_span(node)
            )
        self._window_buffer_nodes[identifier] = node

    @staticmethod
    def _resolve_window_source(fields: dict[str, ast.expr], span: ir.Span) -> tuple[str, str]:
        """Validate physical backing and the optional runtime initialization key."""
        source_node = fields.get("memory_source", ast.Constant(value="device"))
        if not isinstance(source_node, ast.Constant) or source_node.value not in ("device", "host"):
            raise ParserTypeError("window_buffer memory_source must be 'device' or 'host'", span=span)
        init_node = fields.get("init", ast.Constant(value=""))
        if not isinstance(init_node, ast.Constant) or not isinstance(init_node.value, str):
            raise ParserTypeError("window_buffer init must be a string", span=span)
        if init_node.value and source_node.value != "host":
            raise ParserTypeError("window_buffer init requires memory_source='host'", span=span)
        return source_node.value, init_node.value

    def resolve_window_buffer(self, node: ast.expr) -> ir.WindowBuffer:
        """Intern a printed window descriptor, preserving shared object identity."""
        span = self._get_span(node)
        if not self.is_window_buffer_annotation(node) or not isinstance(node, ast.Call):
            raise ParserTypeError("Expected pl._dump.window_buffer(...) descriptor", span=span)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "window_ref":
            if len(node.args) != 1 or node.keywords:
                raise ParserTypeError("window_ref requires one window key", span=span)
            identifier = self._window_buffer_key(node.args[0])
            cached = self._window_buffers.get(identifier)
            if cached is not None:
                return cached[1]
            descriptor = self._window_buffer_nodes.get(identifier)
            if descriptor is None:
                raise ParserTypeError(f"Undefined window_buffer ID {identifier!r}", span=span)
            return self.resolve_window_buffer(descriptor)
        fields = self._window_buffer_fields(node)
        identifier = self._window_buffer_key(fields["key"])
        base_node, size_node = fields["base"], fields["size"]
        if not isinstance(base_node, ast.Constant) or not isinstance(base_node.value, str):
            raise ParserTypeError("window_buffer base must be a string", span=span)
        flags = {"load_from_host": False, "store_to_host": False}
        for name in flags:
            value = fields.get(name)
            if value is not None:
                if not isinstance(value, ast.Constant) or type(value.value) is not bool:
                    raise ParserTypeError(f"window_buffer {name} must be a boolean", span=span)
                flags[name] = value.value
        signature = ast.dump(node, include_attributes=False)
        previous = self._window_buffers.get(identifier)
        if previous is not None:
            if previous[0] != signature:
                raise ParserTypeError(
                    f"Conflicting window_buffer descriptors for ID {identifier!r}", span=span
                )
            return previous[1]
        base = self._intern_base_ptr(base_node.value, span)
        if self._parse_expression is None:
            raise ParserTypeError("window_buffer requires an enclosing IR parser", span=span)
        if _is_pl_yield_call(size_node):
            raise ParserTypeError("window_buffer size cannot contain pl.yield_()", span=span)
        size = self._parse_expression(size_node)
        memory_source, init = self._resolve_window_source(fields, span)
        window = ir.WindowBuffer(
            base,
            size,
            flags["load_from_host"],
            flags["store_to_host"],
            span,
            memory_source,
            init,
        )
        self._window_buffers[identifier] = (signature, window)
        return window

    def bind_local_dynamic_symbol(self, name: str, var: ir.Var) -> None:
        """Shadow a dimension for this function without rebinding the shared cache."""
        # Only the shadowed key is local. New unrelated symbols must still enter
        # the shared backing cache so later functions resolve the same identity.
        self._local_dynamic_symbols.bind(name, var)

    def get_dynamic_symbol(self, name: str) -> ir.Var | None:
        """Look up the effective symbol, preferring this function's override."""
        return self._local_dynamic_symbols.bindings.get(name, self._dyn_var_cache.get(name))

    def _resolve_dynamic_symbol(self, value: DynVar, span: ir.Span) -> ir.Var:
        local = self._local_dynamic_symbols.bindings.get(value.name)
        if local is not None:
            return local
        cached = self._dyn_var_cache.get(value.name)
        if cached is None:
            cached = value._ir_var
            if cached is None:
                cached = ir.Var(value.name, ir.ScalarType(DataType.INDEX), span)
            self._dyn_var_cache[value.name] = cached
        # Unshadowed aliases may safely share the program symbol. Keep unwrap()
        # consistent with their annotation, so subsequent arithmetic uses it too.
        # The local-override path above must never write into a shared DynVar.
        value._ir_var = cached
        value.expr = cached
        return cached

    def resolve_param_type(self, type_node: ast.expr) -> "tuple[ir.Type, ir.ParamDirection]":
        """Resolve AST type annotation to (ir.Type, ParamDirection) for function parameters.

        Detects InOut[...] and Out[...] wrappers and extracts the direction.
        Default direction is In.

        Args:
            type_node: AST expression representing the type annotation

        Returns:
            Tuple of (resolved IR type, parameter direction)

        Raises:
            ParserTypeError: If type annotation cannot be resolved or has invalid direction
        """
        direction = ir.ParamDirection.In

        # Check for InOut[...] or Out[...] wrapper
        if isinstance(type_node, ast.Subscript):
            wrapper_name = self._get_direction_wrapper(type_node.value)
            if wrapper_name is not None:
                direction = self._DIRECTION_MAP[wrapper_name]
                type_node = type_node.slice

        if is_memref_param_annotation(type_node):
            raise ParserTypeError(
                "A pl.MemRef parameter needs a compile-time binding from the calling method",
                span=self._get_span(type_node),
                hint="Pass a handle from a Group to its members or from a kernel to an inline helper",
            )

        resolved = self.resolve_type(type_node)
        if isinstance(resolved, list):
            raise ParserTypeError(
                "Parameter type cannot be a tuple",
                span=self._get_span(type_node),
                hint="Tuple types are only supported as return types",
            )

        # Validate: Scalar + InOut is not allowed
        if direction == ir.ParamDirection.InOut and isinstance(resolved, ir.ScalarType):
            raise ParserTypeError(
                "Scalar parameters cannot have InOut direction",
                span=self._get_span(type_node),
                hint="Only Tensor and Tile parameters support InOut direction",
            )

        return resolved, direction

    def _get_direction_wrapper(self, node: ast.expr) -> str | None:
        """Check if an AST node is an InOut or Out wrapper reference.

        Args:
            node: AST expression to check

        Returns:
            "InOut" or "Out" if it's a direction wrapper, None otherwise
        """
        if isinstance(node, ast.Attribute) and node.attr in ("InOut", "Out"):
            return node.attr
        if isinstance(node, ast.Name) and node.id in ("InOut", "Out"):
            return node.id
        return None

    def _get_type_name(self, node: ast.expr) -> str | None:
        """Extract the type name from an AST node referencing Tensor, Tile, Scalar,
        Tuple, or DistributedTensor.

        Handles both ``pl.Tensor`` (ast.Attribute) and bare ``Tensor`` (ast.Name);
        ``pld.DistributedTensor`` is recognized either as ``pld.DistributedTensor``
        or bare ``DistributedTensor``.

        Args:
            node: AST expression to check

        Returns:
            Type name string if recognized, None otherwise
        """
        valid = ("Tensor", "Tile", "Scalar", "Array", "Reg", "Tuple", "DistributedTensor")
        if isinstance(node, ast.Attribute) and node.attr in valid:
            return node.attr
        if isinstance(node, ast.Name) and node.id in valid:
            return node.id
        return None

    def resolve_type(self, type_node: ast.expr) -> "ir.Type | list[ir.Type]":
        """Resolve AST type annotation to ir.Type or list of types.

        Args:
            type_node: AST expression representing the type annotation

        Returns:
            Corresponding IR type, or list of IR types for tuple[T1, T2, ...] annotations

        Raises:
            ValueError: If type annotation cannot be resolved
        """
        # Handle subscript notation: pl.Tensor[...], pl.Tile[...], pl.Scalar[...], tuple[...]
        if isinstance(type_node, ast.Subscript):
            # Check for tuple[T1, T2, ...] return type annotation
            value = type_node.value
            if isinstance(value, ast.Name) and value.id == "tuple":
                return self._resolve_tuple_type(type_node)
            return self._resolve_subscript_type(type_node)

        # Handle pl.Tensor((64, 128), pl.FP16) call notation (legacy)
        if isinstance(type_node, ast.Call):
            return self._resolve_call_type(type_node)

        # Singleton markers with no subscript payload — async-prefetch handles
        # and the communication context. Accept the public wrapper spelling and
        # the raw IR type spelling alike.
        marker_type = self._resolve_marker_type_node(type_node)
        if marker_type is not None:
            return marker_type

        # Handle attribute access like pl.Tensor
        if isinstance(type_node, ast.Attribute):
            raise ParserTypeError(
                f"Incomplete type annotation: {ast.unparse(type_node)}",
                span=self._get_span(type_node),
                hint="Use pl.Tensor[[shape], dtype], pl.Tile[[shape], dtype], or pl.Scalar[dtype]",
            )

        raise ParserTypeError(
            f"Unsupported type annotation: {ast.unparse(type_node)}",
            span=self._get_span(type_node),
            hint="Use pl.Tensor[[shape], dtype], pl.Tile[[shape], dtype], or pl.Scalar[dtype]",
        )

    @staticmethod
    def _resolve_marker_type_node(node: ast.expr) -> ir.Type | None:
        """Resolve a singleton-marker annotation, or None if not one.

        Both spellings resolve to the same singleton: the public DSL wrapper
        name (``AsyncEvent``, ``CommCtx``) and the raw IR type name
        (``AsyncEventType``, ``CommCtxType``). A module prefix is optional so
        any import alias (``pl.AsyncEvent``, ``pld.CommCtx``, ``lang.AsyncEvent``)
        works.
        """
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "_dump"
            and isinstance(node.value.value, ast.Name)
        ):
            getters = {
                "WindowBuffer": ir.WindowBufferType.get,
                "Unknown": ir.UnknownType,
                "UReg": ir.RegType.ureg,
                "SqueezeStore": ir.RegType.ureg,
                "CcuRegistration": ir.CcuRegistrationType.get,
            }
            getter = getters.get(node.attr)
            return getter() if getter is not None else None
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            name = node.attr
        elif isinstance(node, ast.Name):
            name = node.id
        else:
            return None
        getter = _MARKER_TYPE_GETTERS.get(name)
        return getter() if getter is not None else None

    def _resolve_subscript_type(self, subscript_node: ast.Subscript) -> ir.Type:  # noqa: PLR0912
        """Resolve subscript type annotation.

        Supports:
        - pl.Tensor[[64, 128], pl.FP16]
        - pl.Tensor[[64, 128], pl.FP16, pl.NZ]
        - pl.Tensor[[64, 128], pl.FP16, pl.MemRef(...)]
        - pl.Tensor[[64, 128], pl.FP16, pl.NZ, pl.MemRef(...)]
        - pl.Tile[[64, 64], pl.FP32]
        - pl.Tile[[64, 64], pl.FP32, pl.Mem.Vec]
        - pl.Tile[[64, 64], pl.FP32, pl.MemRef(...), pl.Mem.Vec]
        - pl.Tile[[64, 64], pl.FP32, pl.MemRef(...), pl.Mem.Vec, pl.TileView(...)]

        Args:
            subscript_node: AST Subscript node

        Returns:
            IR type

        Raises:
            ParserTypeError: If subscript cannot be resolved to a type
        """
        value = subscript_node.value
        type_name = self._get_type_name(value)

        if type_name is None:
            raise ParserTypeError(
                f"Unknown type in subscript: {ast.unparse(value)}",
                span=self._get_span(value),
                hint="Use pl.Tensor for tensor types, pl.Tile for tile types, or pl.Scalar for scalar types",
            )

        slice_value = subscript_node.slice

        if type_name == "Scalar":
            dtype = self.resolve_dtype(slice_value)
            return ir.ScalarType(dtype)

        if type_name == "Reg":
            if not isinstance(slice_value, ast.Tuple) or len(slice_value.elts) not in (2, 3):
                raise ParserTypeError(
                    "Reg requires [lanes, dtype, optional kind]", span=self._get_span(value)
                )
            shape_node, dtype_node = slice_value.elts[:2]
            success, shape = self.expr_evaluator.try_eval_expr(shape_node)
            if not success or not isinstance(shape, int) or isinstance(shape, bool):
                raise ParserTypeError(
                    "Reg lanes must be a static positive integer", span=self._get_span(shape_node)
                )
            kind = ir.RegKind.VecReg
            if len(slice_value.elts) == 3:
                kind_node = slice_value.elts[2]
                # Canonical printer output resolves without a captured `pl`
                # module, just like builtin dtype spellings. Aliases still use
                # the compile-time evaluator rather than accepting arbitrary ints.
                owner = kind_node.value if isinstance(kind_node, ast.Attribute) else None
                is_reg_kind = (isinstance(owner, ast.Name) and owner.id == "RegKind") or (
                    isinstance(owner, ast.Attribute) and owner.attr == "RegKind"
                )
                if (
                    isinstance(kind_node, ast.Attribute)
                    and is_reg_kind
                    and kind_node.attr in ("VecReg", "MaskReg", "UReg")
                ):
                    kind = getattr(ir.RegKind, kind_node.attr)
                else:
                    success, resolved_kind = self.expr_evaluator.try_eval_expr(kind_node)
                    if not success or not isinstance(resolved_kind, ir.RegKind):
                        raise ParserTypeError("Reg kind must be a RegKind", span=self._get_span(kind_node))
                    kind = resolved_kind
            if kind == ir.RegKind.UReg:
                raise ParserTypeError("UReg has no lanes or dtype", span=self._get_span(value))
            return ir.RegType(shape, self.resolve_dtype(dtype_node), kind)

        if type_name == "Array":
            # Keep the scalar dtype path independent of the Tensor annotation path.
            if not isinstance(slice_value, ast.Tuple) or len(slice_value.elts) != 2:
                raise ParserTypeError(
                    f"Array subscript requires [extent, dtype], got: {ast.unparse(slice_value)}",
                    span=self._get_span(slice_value),
                    hint="Use pl.Array[N, pl.INT32]",
                )
            extent_node, dtype_node = slice_value.elts
            success, extent_value = self.expr_evaluator.try_eval_expr(extent_node)
            if not success or not isinstance(extent_value, int) or isinstance(extent_value, bool):
                raise ParserTypeError(
                    f"Array extent must be an int literal or compile-time constant, "
                    f"got: {ast.unparse(extent_node)}",
                    span=self._get_span(extent_node),
                    hint="Use a positive integer literal for the extent",
                )
            if isinstance(dtype_node, ast.Subscript):
                if self._get_type_name(dtype_node.value) != "Tensor":
                    raise ParserTypeError(
                        "Array elements must be a scalar dtype or a plain Tensor annotation",
                        span=self._get_span(dtype_node),
                    )
                if extent_value <= 0:
                    raise ParserTypeError(
                        "Tensor array extent must be positive", span=self._get_span(extent_node)
                    )
                element = self._resolve_subscript_type(dtype_node)
                assert isinstance(element, ir.TensorType)
                return ir.TensorArrayType(extent_value, element)
            return ir.ArrayType(self.resolve_dtype(dtype_node), extent_value)

        if type_name == "Tuple":
            return self._resolve_tuple_subscript_type(subscript_node)

        # Tensor: [shape, dtype], [shape, dtype, layout_or_memref], [shape, dtype, layout, memref].
        # DistributedTensor: same forms as Tensor — only the IR ObjectKind differs.
        # Tile: [shape, dtype] plus any ordering of TileView/MemRef/MemorySpace,
        # with the constraint that MemRef requires explicit MemorySpace.
        is_distributed = type_name == "DistributedTensor"
        is_tensor_like = type_name == "Tensor" or is_distributed
        tensor_ctor: Callable[..., ir.TensorType] = (
            ir.DistributedTensorType if is_distributed else ir.TensorType
        )

        # Older EXPLICIT dumps used an informational string rather than a real
        # reference. Keep those annotations readable; new dumps use window_ref.
        if is_distributed and isinstance(slice_value, ast.Tuple) and slice_value.elts:
            last = slice_value.elts[-1]
            if (
                isinstance(last, ast.Constant)
                and isinstance(last.value, str)
                and last.value.startswith("window_buffer=")
            ):
                slice_value.elts = slice_value.elts[:-1]

        window = None
        if (
            is_distributed
            and isinstance(slice_value, ast.Tuple)
            and slice_value.elts
            and self.is_window_buffer_annotation(slice_value.elts[-1])
        ):
            window = self.resolve_window_buffer(slice_value.elts[-1])
            tensor_ctor = cast(
                Callable[..., ir.TensorType], partial(ir.DistributedTensorType, window_buffer=window)
            )
            slice_value = ast.copy_location(
                ast.Tuple(elts=slice_value.elts[:-1], ctx=ast.Load()), slice_value
            )

        valid_counts = (2, 3, 4) if is_tensor_like else (2, 3, 4, 5)
        if not isinstance(slice_value, ast.Tuple) or len(slice_value.elts) not in valid_counts:
            if is_tensor_like:
                message = (
                    f"{type_name} subscript requires [shape, dtype], [shape, dtype, layout_or_memref], "
                    f"or [shape, dtype, layout, memref], got: {ast.unparse(slice_value)}"
                )
                hint = (
                    f"Use {type_name}[[shape], dtype], {type_name}[[shape], dtype, layout], "
                    f"or {type_name}[[shape], dtype, pl.MemRef(...)] format"
                )
            else:
                message = (
                    f"{type_name} subscript requires [shape, dtype], "
                    f"[shape, dtype, tileview_or_memory_space], "
                    f"[shape, dtype, memref, memory_space], "
                    f"or [shape, dtype, memref, memory_space, tileview], "
                    f"got: {ast.unparse(slice_value)}"
                )
                hint = (
                    f"Use pl.{type_name}[[shape], dtype], "
                    f"pl.{type_name}[[shape], dtype, pl.Mem.Vec], "
                    f"pl.{type_name}[[shape], dtype, pl.MemRef(...), pl.Mem.Vec], "
                    f"or pl.{type_name}[[shape], dtype, pl.MemRef(...), pl.Mem.Vec, pl.TileView(...)]"
                )
            raise ParserTypeError(message, span=self._get_span(slice_value), hint=hint)

        shape_node = slice_value.elts[0]
        dtype_node = slice_value.elts[1]

        shape = self._to_ir_shape(self._parse_shape(shape_node))
        dtype = self.resolve_dtype(dtype_node)
        if window is not None:
            shape = self._tile_shape_to_expr_list(shape)

        n_elts = len(slice_value.elts)

        # 2 args: [shape, dtype]
        if n_elts == 2:
            if type_name == "Tile":
                return ir.TileType(shape, dtype)
            return tensor_ctor(shape, dtype, None, None)

        if type_name == "Tile":
            return self._resolve_tile_annotation_args(shape, dtype, list(slice_value.elts[2:]))

        # 3 args: [shape, dtype, layout_or_memref_or_tensorview] for Tensor / DistributedTensor
        if n_elts == 3:
            third = slice_value.elts[2]
            memref = self.try_resolve_memref(third)
            if memref is not None:
                return tensor_ctor(shape, dtype, memref, None)
            return tensor_ctor(shape, dtype, None, self._resolve_tensor_view_slot(third, type_name))

        # Tensor / DistributedTensor 4 args: [shape, dtype, layout_or_tensorview, memref]
        tensor_view = self._resolve_tensor_view_slot(slice_value.elts[2], type_name)
        memref_node = slice_value.elts[3]
        memref = self.try_resolve_memref(memref_node)
        if memref is None:
            raise ParserTypeError(
                f"{type_name} 4th argument must be pl.MemRef(...)",
                span=self._get_span(memref_node),
                hint=f"Use {type_name}[[shape], dtype, layout, pl.MemRef(...)]",
            )
        return tensor_ctor(shape, dtype, memref, tensor_view)

    def _resolve_tile_annotation_args(
        self, shape: "list[int] | list[ir.Expr]", dtype: DataType, extra_nodes: list[ast.expr]
    ) -> "ir.TileType":
        """Resolve Tile trailing annotation args.

        Accepted arguments are any ordering of:
        - `pl.TileView(...)`
        - `pl.Mem.<space>` / `pl.MemorySpace.<space>`
        - `pl.MemRef(...)`
        - a previously defined `pl.MemRefType` variable name

        Constraint:
        - If `pl.MemRef(...)` is present, an explicit memory-space argument is required.
        """
        memref: ir.MemRef | None = None
        memref_node: ast.expr | None = None
        tile_view_node: ast.expr | None = None
        memory_space_node: ast.expr | None = None

        for node in extra_nodes:
            candidate = self.try_resolve_memref(node)
            if candidate is not None:
                if memref_node is not None:
                    raise ParserTypeError(
                        "Tile annotation can contain at most one memref argument",
                        span=self._get_span(node),
                        hint="Remove the duplicate pl.MemRef(...) / MemRefType argument",
                    )
                memref_node = node
                memref = candidate
                continue

            if self._is_tileview_node(node):
                if tile_view_node is not None:
                    raise ParserTypeError(
                        "Tile annotation can contain at most one pl.TileView(...)",
                        span=self._get_span(node),
                        hint="Remove the duplicate pl.TileView(...) argument",
                    )
                tile_view_node = node
                continue

            if self._is_memory_space_node(node):
                if memory_space_node is not None:
                    raise ParserTypeError(
                        "Tile annotation can contain at most one memory-space argument",
                        span=self._get_span(node),
                        hint="Remove the duplicate pl.Mem.<space> argument",
                    )
                memory_space_node = node
                continue

            if self._is_layout_node(node):
                raise ParserTypeError(
                    f"Tile does not accept layouts like {ast.unparse(node)}",
                    span=self._get_span(node),
                    hint="Use pl.TileView(...) for tile views, or use pl.Tensor[...] for layout annotations",
                )

            raise ParserTypeError(
                f"Unsupported Tile annotation argument: {ast.unparse(node)}",
                span=self._get_span(node),
                hint="Use pl.TileView(...), pl.Mem.<space>, pl.MemRef(...), and/or a MemRefType variable",
            )

        memory_space = memref.declared_space_ if memref is not None else None
        if memory_space_node is not None:
            explicit_ms = self._resolve_memory_space(memory_space_node)
            if memory_space is not None and explicit_ms != memory_space:
                raise ParserTypeError(
                    f"Tile annotation memory space ({explicit_ms.name}) conflicts with MemRef "
                    f"declared space ({memory_space.name})",
                    span=self._get_span(memory_space_node),
                    hint=f"Omit the redundant pl.Mem.* argument or match pl.Mem.{memory_space.name}",
                )
            memory_space = explicit_ms
        if memref_node is not None and memory_space is None:
            raise ParserTypeError(
                "Tile annotation with a memref argument must also specify explicit memory space",
                span=self._get_span(memref_node),
                hint="Use pl.Tile[[shape], dtype, pl.MemRef(base, offset, size), pl.Mem.Vec], "
                'pl.Tile[[shape], dtype, pl.MemRef("scratch"), pl.Mem.Vec], or '
                "pl.Tile[[shape], dtype, memref_var, pl.Mem.Vec]",
            )
        tile_view = (
            self._resolve_tileview(tile_view_node, shape, memory_space)
            if tile_view_node is not None
            else None
        )
        if memref is not None and memory_space is not None:
            memref = self.bind_tile_memref(memref, memory_space)
        return ir.TileType(shape, dtype, memref, tile_view, memory_space)

    def bind_tile_memref(self, memref: ir.MemRef, space: ir.MemorySpace) -> ir.MemRef:
        if not memref.is_pinned_:
            return memref
        base = self._memref_symbols.tile_base(memref.base_, space)
        if base.same_as(memref.base_):
            return memref
        assert isinstance(memref.byte_offset_, ir.ConstInt)
        return ir.MemRef(
            base,
            int(memref.byte_offset_.value),
            0,
            memref.span,
            is_pinned=True,
            slots=memref.slot_count_,
            slot=memref.slot_index_,
            declared_space=memref.declared_space_,
            scope=memref.scope_,
            slot_bytes=memref.slot_bytes_,
        )

    def try_resolve_memref(self, node: ast.expr) -> ir.MemRef | None:
        """Resolve a handle, a slot selection, or an explicit MemRef expression once."""
        if isinstance(node, ast.Name):
            return self._resolve_memref_var_ref(node)
        if isinstance(node, ast.Subscript):
            return self._resolve_memref_slot_ref(node)
        if self._is_memref_node(node):
            return self.resolve_memref(node)
        return None

    def _resolve_memref_var_ref(self, node: ast.expr) -> "ir.MemRef | None":
        """Resolve a MemRef referenced by name in a Tile annotation.

        Two sources, in order: a MemRef bound earlier in the parsed program (a
        printed dump names its alloc-defined Ptr that way), then an allocation the
        author declared in enclosing Python::

            scratch = pl.MemRef()
            t: pl.Tile[[64, 64], pl.FP32, scratch, pl.Mem.Vec] = ...

        The declared form is the one to prefer: a misspelled reference is a
        ``NameError`` from Python itself, whereas a misspelled string in the
        inline ``pl.MemRef("scartch")`` form quietly declares a second allocation.

        Args:
            node: Candidate AST node from a Tile annotation's trailing arguments

        Returns:
            The MemRef, or None if the node is not a MemRef reference
        """
        if not isinstance(node, ast.Name):
            return None
        if self.scope_lookup is not None:
            var = self.scope_lookup(node.id)
            if var is not None:
                return var if isinstance(var, ir.MemRef) else None
        declared = self.expr_evaluator.closure_vars.get(node.id)
        if not isinstance(declared, ir.MemRef):
            return None
        if not declared.is_pinned_:
            # A fully specified MemRef object: it already carries its own base.
            return declared
        byte_offset = (
            int(declared.byte_offset_.value) if isinstance(declared.byte_offset_, ir.ConstInt) else 0
        )
        return self._make_declared_memref(
            self._declared_alloc_name(declared, node),
            self._get_span(node),
            slots=declared.slot_count_,
            slot=declared.slot_index_,
            declared_space=declared.declared_space_,
            scope=declared.scope_,
            slot_bytes=declared.slot_bytes_,
            byte_offset=byte_offset,
            shared_key=declared.base_.name_hint or declared.base_.unique_id,
            namespace=declared.base_.unique_id,
        )

    def select_memref_slot(self, declared: "ir.MemRef", index: "ir.Expr", span: "ir.Span") -> "ir.MemRef":
        """Bind a slot index to a multi-slot declared MemRef, enforcing slot bounds."""
        decl_name = declared.base_.name_hint
        if declared.slot_index_ is not None:
            raise ParserTypeError(
                f"'{decl_name}' already selects a slot and cannot be subscripted again",
                span=span,
                hint="Pass the multi-slot MemRef unsubscripted if the callee needs to index its slots",
            )
        slot_count = declared.slot_count_
        if slot_count <= 1:
            raise ParserTypeError(
                f"'{decl_name}' was declared with a single slot, so it cannot be subscripted",
                span=span,
                hint=f"Declare it as pl.MemRef(slots=N) to subscript it, or reference "
                f"'{decl_name}' without a subscript",
            )
        const_index = index.value if isinstance(index, ir.ConstInt) else None
        if const_index is not None and not 0 <= const_index < slot_count:
            raise ParserTypeError(
                f"Slot index {const_index} is out of range for '{decl_name}', "
                f"declared with {slot_count} slot(s)",
                span=span,
                hint=f"Subscript within [0, {slot_count}), or declare more slots",
            )
        return ir.MemRef(
            declared.base_,
            int(declared.byte_offset_.value) if isinstance(declared.byte_offset_, ir.ConstInt) else 0,
            0,
            span,
            is_pinned=True,
            slots=slot_count,
            slot=index,
            declared_space=declared.declared_space_,
            scope=declared.scope_,
            slot_bytes=declared.slot_bytes_,
        )

    def _resolve_memref_slot_ref(self, node: ast.expr) -> "ir.MemRef | None":
        """Resolve ``decl[k]`` — one slot of a multi-slot declared allocation.

        The index is an ordinary index expression, so it may be a runtime value::

            l0c = pl.MemRef(slots=2)
            for sub, (acc,) in pl.pipeline(...):
                a: pl.Tile[[M, N], pl.FP32, l0c[sub & 1], pl.Mem.Acc] = pl.tile.matmul(...)

        `InitMemRef` scales it by the derived slot size into the MemRef's byte
        offset. A constant index folds there and takes the ordinary constant-address
        path; a runtime one survives as an expression that codegen lowers into the
        tile's address assignment.

        Args:
            node: Candidate AST node from a Tile annotation's trailing arguments

        Returns:
            The MemRef for the selected slot, or None if the node is not a
            subscript over a declared allocation

        Raises:
            ParserTypeError: If the declaration holds a single slot, already selects
                a slot, or a constant index is out of range
        """
        if not isinstance(node, ast.Subscript):
            return None
        span = self._get_span(node)

        # Resolve the declaration once so indexing preserves the same base as an
        # unsubscripted use, including captured and prebound inline handles.
        if isinstance(node.value, ast.Name):
            declared = self._resolve_memref_var_ref(node.value)
            if declared is None or not declared.is_pinned_:
                return None
        elif self._is_memref_node(node.value):
            declared = self.resolve_memref(node.value)
            if not declared.is_pinned_:
                return self._resolve_slot_of_resolved_memref(declared, node, span)
        else:
            return None

        # Same pure-index-expression contract as a TileView field: constants, vars
        # and arithmetic over them, with no parsing side effects.
        index = self._parse_tileview_expr(node.slice)
        return self.select_memref_slot(declared, index, span)

    def _resolve_slot_of_resolved_memref(
        self, inline: "ir.MemRef", node: ast.Subscript, span: "ir.Span"
    ) -> "ir.MemRef":
        """Read the slot index back off an already-resolved MemRef.

        ``pl.MemRef(base, offset, size, slots=N)[k]`` is the printed form of a slot
        after `InitMemRef` has scaled ``k`` into ``offset``. Reparsing must restore
        ``slot_index_`` — dropping it would leave an ordinary MemRef at the same
        address, and PTO codegen would emit N unrelated allocs instead of one ptoas
        multi-buffer.

        Args:
            inline: The resolved MemRef the subscript applies to
            node: The subscript AST node
            span: Source location

        Returns:
            The same MemRef with ``slot_index_`` set

        Raises:
            ParserTypeError: If the MemRef holds a single slot, or a constant index
                is out of range
        """
        name = inline.base_.name_hint
        if inline.slot_count_ <= 1:
            raise ParserTypeError(
                f"'{name}' holds a single slot, so it cannot be subscripted",
                span=span,
                hint="Print/parse a multi-slot MemRef as pl.MemRef(base, offset, size, slots=N)[k]",
            )
        index = self._parse_tileview_expr(node.slice)
        const_index = index.value if isinstance(index, ir.ConstInt) else None
        if const_index is not None and not 0 <= const_index < inline.slot_count_:
            raise ParserTypeError(
                f"Slot index {const_index} is out of range for '{name}', "
                f"which holds {inline.slot_count_} slot(s)",
                span=span,
                hint=f"Subscript within [0, {inline.slot_count_})",
            )
        return ir.MemRef(
            inline.base_,
            inline.byte_offset_,
            inline.size_,
            span,
            slots=inline.slot_count_,
            slot=index,
            declared_space=inline.declared_space_,
            scope=inline.scope_,
            slot_bytes=inline.slot_bytes_,
        )

    def _declared_alloc_name(self, declared: "ir.MemRef", node: ast.Name) -> str:
        """The name a declared allocation goes by, and the checks that keep it one.

        An unnamed ``pl.MemRef()`` is named after the variable it is bound to, so
        the name is written once. That only holds up while variable and allocation
        correspond one-to-one, which is what the two checks below enforce:

        * one declaration reached through two names (``b = a``) would silently
          become two allocations;
        * two declarations claiming one name would silently become one.

        A declaration with an explicit name is exempt from the first check — the
        name is its own, not the variable's — but still may not collide with
        another declaration.

        Args:
            declared: The declared allocation's MemRef marker
            node: The AST Name node referencing it

        Returns:
            The allocation's name

        Raises:
            ParserTypeError: If the variable-to-allocation correspondence breaks
        """
        explicit = declared.base_.name_hint
        name = explicit or node.id
        span = self._get_span(node)
        # Explicit names belong to the base allocation so derived slot/offset
        # views (sharing ``base_``) remain valid while two distinct same-named
        # declarations still collide. Anonymous declarations key on object id
        # so aliasing one handle under two names is still rejected.
        decl_id = declared.base_.unique_id if explicit else id(declared)

        if not hasattr(self, "_declared_alloc_names"):
            self._declared_alloc_names: dict[int, str] = {}
            self._declared_alloc_owners: dict[str, int] = {}

        seen = self._declared_alloc_names.setdefault(decl_id, name)
        if seen != name:
            raise ParserTypeError(
                f"Declared allocation '{seen}' is also referenced as '{name}'",
                span=span,
                hint=f"An unnamed pl.MemRef() is named after its variable, so aliasing it "
                f"('{name} = {seen}') is ambiguous. Reference it as '{seen}', declare a "
                f'separate pl.MemRef(), or name it explicitly with pl.MemRef("...")',
            )

        owner = self._declared_alloc_owners.setdefault(name, decl_id)
        if owner != decl_id:
            raise ParserTypeError(
                f"Two separate pl.MemRef() declarations both resolve to the name '{name}'",
                span=span,
                hint="Declared allocations are identified by name within a function. Give one of "
                'them an explicit name with pl.MemRef("...")',
            )
        return name

    def _resolve_slots_kwarg(self, value: ast.expr, span: "ir.Span") -> int:
        success, evaluated = self.expr_evaluator.try_eval_expr(value)
        if not success or not isinstance(evaluated, int) or isinstance(evaluated, bool) or evaluated < 1:
            raise ParserTypeError(
                f"slots must be a positive integer literal, got {ast.unparse(value)}",
                span=span,
                hint='Use pl.MemRef("scratch", slots=2)',
            )
        return evaluated

    def _resolve_memref_scope(self, node: ast.expr, span: "ir.Span") -> "ir.MemRefScope":
        """Resolve ``pl.MemRefScope.Local`` / ``pl.MemRefScope.Group``."""
        if isinstance(node, ast.Attribute) and node.attr in ("Local", "Group"):
            base = node.value
            if (isinstance(base, ast.Name) and base.id == "MemRefScope") or (
                isinstance(base, ast.Attribute) and base.attr == "MemRefScope"
            ):
                return ir.MemRefScope.Group if node.attr == "Group" else ir.MemRefScope.Local
        success, evaluated = self.expr_evaluator.try_eval_expr(node)
        if success and isinstance(evaluated, ir.MemRefScope):
            return evaluated
        raise ParserTypeError(
            f"MemRef scope must be pl.MemRefScope.Local or pl.MemRefScope.Group, got {ast.unparse(node)}",
            span=span,
            hint="Use scope=pl.MemRefScope.Group or scope=pl.MemRefScope.Local",
        )

    def _is_compile_time_none(self, node: ast.expr) -> bool:
        """Return True when ``node`` is literal ``None`` or evaluates to ``None``."""
        if isinstance(node, ast.Constant) and node.value is None:
            return True
        success, evaluated = self.expr_evaluator.try_eval_expr(node)
        return success and evaluated is None

    def _resolve_slot_bytes_kwarg(self, value: ast.expr, span: "ir.Span") -> int:
        if isinstance(value, ast.Constant) and value.value is None:
            return 0
        success, evaluated = self.expr_evaluator.try_eval_expr(value)
        if success and evaluated is None:
            return 0
        if not success or not isinstance(evaluated, int) or isinstance(evaluated, bool) or evaluated < 0:
            raise ParserTypeError(
                f"slot_bytes must be a non-negative integer or None, got {ast.unparse(value)}",
                span=span,
            )
        return evaluated

    def resolve_decl_offset(self, value: ast.expr, span: "ir.Span") -> int:
        """Declared offsets are constants, unlike the physical offsets in lowered IR."""
        success, offset = self.expr_evaluator.try_eval_expr(value)
        if success and isinstance(offset, Scalar) and not offset._annotation_only:
            offset = offset.expr
        if (
            success
            and isinstance(offset, ir.ConstInt)
            and isinstance(offset.type, ir.ScalarType)
            and offset.type.dtype.is_int()
        ):
            offset = int(offset.value)
        if not success or not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            raise ParserTypeError(
                f"MemRef offset must be a non-negative integer constant, got {ast.unparse(value)}",
                span=span,
            )
        return offset

    def _resolve_memref_decl_kwargs(
        self,
        node: ast.Call,
        span: "ir.Span",
        *,
        allow_offset: bool = True,
        default_scope: "ir.MemRefScope" = ir.MemRefScope.Local,
        has_pos_space: bool = False,
    ) -> tuple[int, "ir.MemorySpace | None", "ir.MemRefScope", int, int]:
        """Parse optional declaration kwargs: slots, memory/declared_space, scope, slot_bytes, offset."""
        allowed = {"slots", "memory", "declared_space", "scope", "slot_bytes"}
        if allow_offset:
            allowed.add("offset")
        seen: set[str] = set()
        slots = 1
        declared_space: ir.MemorySpace | None = None
        scope = default_scope
        slot_bytes = 0
        byte_offset = 0
        for kw in node.keywords:
            if kw.arg is None or kw.arg not in allowed:
                raise ParserTypeError(
                    f"Unsupported keyword argument '{kw.arg}' in pl.MemRef(...)",
                    span=span,
                    hint="Supported keywords: slots, memory, scope, slot_bytes"
                    + (", offset" if allow_offset else ""),
                )
            if kw.arg in seen:
                raise ParserTypeError(f"Duplicate keyword argument '{kw.arg}' in pl.MemRef(...)", span=span)
            seen.add(kw.arg)
            if kw.arg == "slots":
                slots = self._resolve_slots_kwarg(kw.value, span)
            elif kw.arg in ("memory", "declared_space"):
                if has_pos_space or {"memory", "declared_space"} <= seen:
                    raise ParserTypeError(
                        "Memory space specified more than once in pl.MemRef(...)",
                        span=span,
                        hint="Pass memory space either positionally or via memory=pl.Mem.<space>",
                    )
                declared_space = (
                    None if self._is_compile_time_none(kw.value) else self._resolve_memory_space(kw.value)
                )
            elif kw.arg == "scope":
                scope = self._resolve_memref_scope(kw.value, span)
            elif kw.arg == "slot_bytes":
                slot_bytes = self._resolve_slot_bytes_kwarg(kw.value, span)
            elif kw.arg == "offset":
                byte_offset = self.resolve_decl_offset(kw.value, span)
        return slots, declared_space, scope, slot_bytes, byte_offset

    def _make_declared_memref(
        self,
        name: str,
        span: "ir.Span",
        slots: int = 1,
        slot: "ir.Expr | None" = None,
        *,
        declared_space: "ir.MemorySpace | None" = None,
        scope: "ir.MemRefScope" = ir.MemRefScope.Local,
        slot_bytes: int = 0,
        byte_offset: int = 0,
        shared_key: str | int | None = None,
        namespace: object = None,
    ) -> "ir.MemRef":
        """Build the unresolved MemRef for a declared allocation's name.

        A declared allocation's name is its own namespace, unrelated to Python
        variable names, so this must not reach ``scope_lookup``. That fallback
        exists for ``pl.MemRef(base, offset, size)`` naming an alloc-defined Ptr;
        a declaration never has one (it is resolved before InitMemRef creates
        any). Left in, a name that merely collided with an in-scope variable — a
        tensor parameter ``a`` and ``pl.MemRef("a")`` — would silently take that
        variable, of arbitrary type, as the allocation base.

        Args:
            name: Allocation name, shared by every annotation naming it
            span: Source location
            slots: How many slots the declaration holds
            slot: Index expression selecting the slot, or None when unsubscripted
            declared_space: Optional explicit on-chip MemorySpace
            scope: Ownership scope (Local or Group)
            slot_bytes: Optional explicit fixed slot capacity (0 = auto-inferred)
            byte_offset: Optional constant sub-offset within the slot
            shared_key: Explicit name or captured base identity. None denotes a
                function-local binding.
            namespace: Declaring scope of an untyped name shared with inline methods.

        Returns:
            A MemRef with ``is_pinned_`` set, on the interned base Ptr
        """
        base_var = (
            ir.Var(name, ir.PtrType(), span)
            if shared_key is None
            else self._memref_symbols.intern(shared_key, name, span, declared_space, namespace)
        )
        return ir.MemRef(
            base_var,
            byte_offset,
            0,
            span,
            is_pinned=True,
            slots=slots,
            slot=slot,
            declared_space=declared_space,
            scope=scope,
            slot_bytes=slot_bytes,
        )

    def _resolve_tuple_type(self, subscript_node: ast.Subscript) -> list[ir.Type]:
        """Resolve tuple[T1, T2, ...] return type annotation.

        Args:
            subscript_node: AST Subscript node with tuple base

        Returns:
            List of IR types
        """
        slice_value = subscript_node.slice
        elts = slice_value.elts if isinstance(slice_value, ast.Tuple) else [slice_value]

        types: list[ir.Type] = []
        for elt in elts:
            resolved = self.resolve_type(elt)
            if isinstance(resolved, list):
                raise ParserTypeError(
                    "Nested tuple types are not supported",
                    span=self._get_span(elt),
                    hint="Use a flat tuple like tuple[pl.Tensor[...], pl.Tensor[...]]",
                )
            types.append(resolved)
        return types

    def _resolve_call_type(self, call_node: ast.Call) -> ir.Type:
        """Resolve a function call type annotation.

        Args:
            call_node: AST Call node

        Returns:
            IR type

        Raises:
            ValueError: If call cannot be resolved to a type
        """
        func = call_node.func
        type_name = self._get_type_name(func)

        resolvers = {
            "Tensor": self._resolve_tensor_type,
            "Tile": self._resolve_tile_type,
            "Scalar": self._resolve_scalar_type,
            "Tuple": self._resolve_tuple_call_type,
        }
        resolver = resolvers.get(type_name) if type_name is not None else None
        if resolver is not None:
            return resolver(call_node)

        raise ParserTypeError(
            f"Unknown type constructor: {ast.unparse(func)}",
            span=self._get_span(call_node),
            hint="Use pl.Tensor[[shape], dtype], pl.Tile[[shape], dtype], or pl.Scalar[dtype]",
        )

    def _resolve_tensor_type(self, call_node: ast.Call) -> ir.TensorType:
        """Resolve pl.Tensor((shape), dtype) annotation (legacy)."""
        result = self._resolve_shaped_type(call_node, "Tensor", ir.TensorType)
        assert isinstance(result, ir.TensorType)
        return result

    def _resolve_tile_type(self, call_node: ast.Call) -> ir.TileType:
        """Resolve pl.Tile((shape), dtype) annotation (legacy)."""
        result = self._resolve_shaped_type(call_node, "Tile", ir.TileType)
        assert isinstance(result, ir.TileType)
        return result

    def _resolve_shaped_type(
        self,
        call_node: ast.Call,
        type_name: str,
        type_ctor: type[ir.TensorType] | type[ir.TileType],
    ) -> ir.TensorType | ir.TileType:
        """Resolve a shaped type (Tensor or Tile) from a legacy call annotation.

        Args:
            call_node: AST Call node for the type constructor
            type_name: "Tensor" or "Tile" for error messages
            type_ctor: IR type constructor (ir.TensorType or ir.TileType)

        Returns:
            Constructed IR type

        Raises:
            ParserTypeError: If type annotation is malformed
        """
        if len(call_node.args) < 2:
            raise ParserTypeError(
                f"{type_name} type requires shape and dtype arguments, got {len(call_node.args)}",
                span=self._get_span(call_node),
                hint=f"Use pl.{type_name}[[shape], dtype] format",
            )

        shape = self._to_ir_shape(self._parse_shape(call_node.args[0]))
        dtype = self.resolve_dtype(call_node.args[1])
        return type_ctor(shape, dtype)

    def _resolve_scalar_type(self, call_node: ast.Call) -> ir.ScalarType:
        """Resolve pl.Scalar(dtype) annotation (legacy).

        Args:
            call_node: AST Call node for Scalar constructor

        Returns:
            ScalarType

        Raises:
            ParserTypeError: If scalar type annotation is malformed
        """
        if len(call_node.args) < 1:
            raise ParserTypeError(
                f"Scalar type requires dtype argument, got {len(call_node.args)}",
                span=self._get_span(call_node),
                hint="Use pl.Scalar[dtype] format, e.g., pl.Scalar[pl.FP32]",
            )

        # Parse dtype (first argument)
        dtype_node = call_node.args[0]
        dtype = self.resolve_dtype(dtype_node)

        # Create ScalarType
        return ir.ScalarType(dtype)

    def _resolve_tuple_subscript_type(self, subscript_node: ast.Subscript) -> ir.TupleType:
        """Resolve pl.Tuple[T1, T2, ...] or pl.Tuple[()] annotation to ir.TupleType."""
        slice_value = subscript_node.slice
        # Handle empty tuple: pl.Tuple[()] — in parsed source ``()`` is always an
        # ast.Tuple with zero elements, never an ast.Constant.
        if isinstance(slice_value, ast.Tuple) and len(slice_value.elts) == 0:
            return ir.TupleType([])
        elts = slice_value.elts if isinstance(slice_value, ast.Tuple) else [slice_value]
        return ir.TupleType(self._resolve_tuple_element_types(elts))

    def _resolve_tuple_call_type(self, call_node: ast.Call) -> ir.TupleType:
        """Resolve pl.Tuple([type1, type2, ...]) annotation to ir.TupleType (legacy)."""
        if len(call_node.args) != 1 or not isinstance(call_node.args[0], ast.List):
            raise ParserTypeError(
                f"Tuple type requires a list of types, got: {ast.unparse(call_node)}",
                span=self._get_span(call_node),
                hint="Use pl.Tuple[pl.Tensor[...], pl.Tile[...], ...] format",
            )
        return ir.TupleType(self._resolve_tuple_element_types(call_node.args[0].elts))

    def _resolve_tuple_element_types(self, elts: Sequence[ast.expr]) -> list[ir.Type]:
        """Resolve tuple value elements; built-in tuple return lists are not value types."""
        types: list[ir.Type] = []
        for elt in elts:
            resolved = self.resolve_type(elt)
            if isinstance(resolved, list):
                raise ParserTypeError(
                    "Nested tuple types are not supported",
                    span=self._get_span(elt),
                    hint="Use a flat pl.Tuple[pl.Tensor[...], pl.Tile[...], ...]",
                )
            types.append(resolved)
        return types

    def _parse_shape(self, shape_node: ast.expr) -> list[int | ir.Expr]:
        """Parse shape from AST node.

        Supports integer literals, variable names that resolve to int values
        from the enclosing scope, pl.dynamic() variables, Scalar IR
        variables from the parser scope, and arbitrary expressions that
        evaluate to lists/tuples via ExprEvaluator.

        Args:
            shape_node: AST node representing shape (tuple or list)

        Returns:
            List of shape dimensions (int for static, ir.Expr for dynamic)

        Raises:
            ParserTypeError: If shape cannot be parsed
        """
        if isinstance(shape_node, (ast.Tuple, ast.List)):
            return self._parse_shape_elements(shape_node.elts)

        # Handle variable name or arbitrary expression that resolves to a list/tuple
        if isinstance(shape_node, ast.Name):
            # Try eval first — handles both simple names and expressions
            success, value = self.expr_evaluator.try_eval_expr(shape_node)
            if success:
                return self._validate_shape_value(value, shape_node.id, self._get_span(shape_node))
            raise ParserTypeError(
                f"Unknown shape variable: {shape_node.id}",
                span=self._get_span(shape_node),
                hint="Use a list like [64, 128] or a variable holding a list",
            )

        # Try evaluating arbitrary expressions (e.g., get_shape(), dims[0:2])
        success, value = self.expr_evaluator.try_eval_expr(shape_node)
        if success:
            return self._validate_shape_value(value, ast.unparse(shape_node), self._get_span(shape_node))

        raise ParserTypeError(
            f"Shape must be a list, tuple, or variable: {ast.unparse(shape_node)}",
            span=self._get_span(shape_node),
            hint="Use a list like [64, 128] or a variable holding a list",
        )

    def _validate_shape_value(self, value: Any, source_name: str, span: ir.Span) -> list[int | ir.Expr]:
        """Validate a Python value as a shape (list/tuple of int/DynVar).

        Args:
            value: Python value to validate
            source_name: Description of value source for error messages
            span: Source span for error messages

        Returns:
            List of shape dimensions
        """
        if not isinstance(value, (list, tuple)):
            raise ParserTypeError(
                f"Shape '{source_name}' must be a list or tuple, got {type(value).__name__}",
                span=span,
                hint="Use a list like [64, 128] or a variable holding a list",
            )

        dims: list[int | ir.Expr] = []
        for i, elem in enumerate(cast("Sequence[Any]", value)):
            if isinstance(elem, int):
                dims.append(elem)
            elif isinstance(elem, DynVar):
                dims.append(self._validate_dim_value(elem, source_name, span))
            else:
                raise ParserTypeError(
                    f"Shape '{source_name}' element {i} must be int or pl.dynamic(), "
                    f"got {type(elem).__name__}",
                    span=span,
                )
        return dims

    def _validate_dim_value(self, value: Any, source_name: str, span: ir.Span) -> int | ir.Expr:
        """Validate a Python value as a single shape dimension.

        Args:
            value: Python value to validate
            source_name: Description of value source for error messages
            span: Source span for error messages

        Returns:
            int for static dimension, ir.Expr for dynamic
        """
        if isinstance(value, int):
            return value
        if isinstance(value, DynVar):
            # Closure containers can retain the original DynVar after a scalar
            # parameter shadows it. Resolve that alias through the local cache
            # without rebinding the shared closure object to this function.
            return self._resolve_dynamic_symbol(value, span)
        if isinstance(value, Scalar) and not value._annotation_only and value.expr is not None:
            # Composite shape dim (e.g. `m + 0`, `pl.const(32, pl.INT64) * 2`)
            # evaluated through DSL operator overloading — preserve the IR
            # structure without constant folding, so print->parse round-trips.
            expr_type = value.expr.type
            if not (isinstance(expr_type, ir.ScalarType) and expr_type.dtype.is_int()):
                raise ParserTypeError(
                    f"Shape dimension '{source_name}' must be integer-typed, got {expr_type}",
                    span=span,
                )
            # Arithmetic on a DynVar retained in a closure container bypasses
            # the bare-DynVar path above. Rewrite only this function's shadows
            # inside the evaluated tree; do not fold or mutate the shared tree.
            return self._local_dynamic_symbols.remap(value.expr)
        raise ParserTypeError(
            f"Shape variable '{source_name}' must be int or pl.dynamic(), got {type(value).__name__}",
            span=span,
        )

    def _parse_shape_elements(self, elts: list[ast.expr]) -> list[int | ir.Expr]:
        """Parse individual shape dimension elements.

        Args:
            elts: List of AST expression nodes for each dimension

        Returns:
            List of shape dimensions
        """
        dims: list[int | ir.Expr] = []
        for elt in elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, int):
                dims.append(elt.value)
            elif isinstance(elt, ast.Name):
                dims.append(self._resolve_shape_dim(elt))
            else:
                # Composites carrying pl.const(...) must be rebuilt from the
                # AST: the runtime pl.const stub returns the raw number, so
                # Python eval would constant-fold and drop the dtype.
                if self._contains_pl_const(elt):
                    rebuilt = self._rebuild_composite_dim(elt, self._resolve_shape_dim)
                    if rebuilt is not None:
                        dims.append(rebuilt)
                        continue
                # Try evaluating arbitrary expressions (e.g., x * 2, len(shape))
                success, value = self.expr_evaluator.try_eval_expr(elt)
                if success:
                    dims.append(self._validate_dim_value(value, ast.unparse(elt), self._get_span(elt)))
                    continue
                # Composite over scope-only vars (e.g. `s + 1` for a Scalar
                # param `s`) — not closure-evaluable; rebuild from the AST.
                rebuilt = self._rebuild_composite_dim(elt, self._resolve_shape_dim)
                if rebuilt is not None:
                    dims.append(rebuilt)
                else:
                    raise ParserTypeError(
                        f"Shape dimension must be int literal, variable, or evaluable expression: "
                        f"{ast.unparse(elt)}",
                        span=self._get_span(elt),
                        hint="Use integer literals, variables, or expressions for shape dimensions",
                    )
        return dims

    _SHAPE_BINOPS: dict[type[ast.operator], str] = {
        ast.Add: "add",
        ast.Sub: "sub",
        ast.Mult: "mul",
        ast.FloorDiv: "floordiv",
        ast.Mod: "mod",
        ast.Pow: "pow",
        ast.BitAnd: "bit_and",
        ast.BitOr: "bit_or",
        ast.BitXor: "bit_xor",
        ast.LShift: "bit_shift_left",
        ast.RShift: "bit_shift_right",
    }

    @staticmethod
    def _is_pl_const_call(node: ast.AST) -> bool:
        """Check whether ``node`` is a ``<prefix>.const(...)`` call.

        Any single-name qualifier is accepted (``pl.const``, ``ir.const``, or a
        custom alias) — the printer emits these calls under a configurable
        module prefix.
        """
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "const"
            and isinstance(node.func.value, ast.Name)
        )

    @classmethod
    def _contains_pl_const(cls, node: ast.expr) -> bool:
        """Check whether the subtree contains a ``pl.const(...)`` call."""
        return any(cls._is_pl_const_call(sub) for sub in ast.walk(node))

    def _rebuild_composite_dim(
        self, node: ast.expr, resolve_name: Callable[[ast.Name], int | ir.Expr]
    ) -> ir.Expr | None:
        """Preserve typed constants while using the enclosing expression's name resolution.

        Handles int literals, names (closure/scope), ``pl.const(value, dtype)``,
        ``pl.tensor.dim`` reads, recorded calls, and arithmetic/bitwise integer
        binary operators over those.
        Returns None for any other form.
        """
        span = self._get_span(node)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return ir.ConstInt(node.value, DataType.INDEX, span)
        if (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.Constant)
            and isinstance(node.operand.value, int)
        ):
            return ir.ConstInt(-node.operand.value, DataType.INDEX, span)
        if isinstance(node, ast.Name):
            resolved = resolve_name(node)
            return ir.ConstInt(resolved, DataType.INDEX, span) if isinstance(resolved, int) else resolved
        if self._is_pl_const_call(node):
            call = cast(ast.Call, node)
            if len(call.args) == 2:
                value = self._rebuild_composite_dim(call.args[0], resolve_name)
                if isinstance(value, ir.ConstInt):
                    return ir.ConstInt(value.value, self.resolve_dtype(call.args[1]), span)
        if _is_dump_call(node, "call") and self._parse_expression is not None:
            # Storage operands make even tensor.dim print as a recorded call.
            # Restore its exact result type and metadata through the existing
            # parser; ordinary calls retain the non-folding shape path below.
            result = self._parse_expression(node)
            if not _is_index_expr_type(result.type):
                raise ParserTypeError(
                    f"Shape dimension must be an integer scalar, got {result.type}: {ast.unparse(node)}",
                    span=span,
                )
            return result
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "dim"
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "tensor"
            and isinstance(node.func.value.value, ast.Name)
            and node.func.value.value.id == "pl"
        ):
            return self._rebuild_tensor_dim(node)
        if isinstance(node, ast.BinOp) and type(node.op) in self._SHAPE_BINOPS:
            lhs = self._rebuild_composite_dim(node.left, resolve_name)
            rhs = self._rebuild_composite_dim(node.right, resolve_name)
            if lhs is None or rhs is None:
                return None
            return getattr(ir, self._SHAPE_BINOPS[type(node.op)])(lhs, rhs, span)
        return None

    def _rebuild_tensor_dim(self, call: ast.Call) -> ir.Expr | None:
        """Rebuild a pure dimension read with positional or keyword operands."""
        if len(call.args) > 2 or self.scope_lookup is None:
            return None
        operands: dict[str, ast.expr] = dict(zip(("tensor", "axis"), call.args))
        for keyword in call.keywords:
            if keyword.arg not in {"tensor", "axis"} or keyword.arg in operands:
                return None
            operands[keyword.arg] = keyword.value
        tensor_node = operands.get("tensor")
        axis_node = operands.get("axis")
        if not isinstance(tensor_node, ast.Name) or axis_node is None:
            return None
        # Reconstruct only this pure read, without evaluating arbitrary calls
        # or applying the statement parser's dynamic-symbol fold.
        tensor = self.scope_lookup(tensor_node.id)
        axis = self._rebuild_composite_dim(axis_node, self._parse_tileview_expr)
        if isinstance(tensor, ir.Expr) and isinstance(axis, ir.ConstInt):
            return ir.create_op_call("tensor.dim", [tensor, axis], self._get_span(call))
        return None

    def _get_span(self, node: ast.AST) -> ir.Span:
        """Get span for an AST node, falling back to unknown."""
        return get_span_or_unknown(self.span_tracker, node)

    def _resolve_shape_dim(self, name_node: ast.Name) -> int | ir.Expr:
        """Resolve a variable name used as a shape dimension.

        Resolution order:
        1. ExprEvaluator (compile-time int or pl.dynamic DynVar from closure)
        2. Parser scope variables (Scalar IR vars from function body)

        Args:
            name_node: AST Name node for the variable

        Returns:
            int for compile-time constants, ir.Expr for dynamic dimensions
        """
        name = name_node.id
        span = self._get_span(name_node)

        # Fast path: direct dict lookup avoids compile+eval overhead for simple names
        if name in self.expr_evaluator.closure_vars:
            return self._validate_dim_value(self.expr_evaluator.closure_vars[name], name, span)

        # 2. Check parser scope (Scalar IR vars in function body)
        if self.scope_lookup:
            var = self.scope_lookup(name)
            if var is not None:
                return var

        raise ParserTypeError(
            f"Unknown shape variable: {name}",
            span=span,
            hint="Use an integer, pl.dynamic() variable, or a Scalar variable defined earlier",
        )

    def _to_ir_shape(self, shape: list[int | ir.Expr]) -> list[int] | list[ir.Expr]:
        """Convert shape to format accepted by IR constructors.

        TensorType/TileType accept either list[int] or list[Expr], not mixed.
        When the shape contains any Expr elements, all int elements are
        converted to ConstInt.

        Args:
            shape: Mixed list of int and ir.Expr dimensions

        Returns:
            Pure int list or pure Expr list
        """
        if all(isinstance(d, int) for d in shape):
            return cast(list[int], shape)

        # Convert all to Expr
        return [ir.ConstInt(d, DataType.INDEX, ir.Span.unknown()) if isinstance(d, int) else d for d in shape]

    def resolve_dtype(self, dtype_node: ast.expr) -> DataType:
        """Resolve dtype annotation.

        Args:
            dtype_node: AST node representing dtype

        Returns:
            DataType enum value

        Raises:
            ValueError: If dtype cannot be resolved
        """
        span = self._get_span(dtype_node)

        # Handle pl.FP16, pl.FP32, etc.
        if isinstance(dtype_node, ast.Attribute):
            dtype_name = dtype_node.attr
            if dtype_name in self._DTYPE_MAP:
                return self._DTYPE_MAP[dtype_name]

            if (
                dtype_name == "dtype"
                and isinstance(dtype_node.value, ast.Name)
                and self.scope_lookup is not None
            ):
                tensor = self.scope_lookup(dtype_node.value.id)
                tensor_type = getattr(tensor, "type", None)
                if isinstance(tensor_type, (ir.TensorType, ir.TileType)):
                    return tensor_type.dtype

            # Distinguish DataType.UNKNOWN from pl.UNKNOWN for error message quality
            if isinstance(dtype_node.value, ast.Name) and dtype_node.value.id == "DataType":
                raise ParserTypeError(
                    f"Unknown DataType: {dtype_name}",
                    span=span,
                    hint="Use a valid dtype like pl.FP32, pl.INT32, etc. Available: "
                    f"{', '.join(self._DTYPE_MAP.keys())}",
                )

            raise ParserTypeError(
                f"Unknown dtype: {dtype_name}",
                span=span,
                hint="Use a valid dtype like pl.FP32, pl.INT32, etc. Available: "
                f"{', '.join(self._DTYPE_MAP.keys())}",
            )

        # Handle simple name like FP16 (if imported directly) or variable from closure
        if isinstance(dtype_node, ast.Name):
            dtype_name = dtype_node.id
            if dtype_name in self._DTYPE_MAP:
                return self._DTYPE_MAP[dtype_name]

            # Try evaluating via ExprEvaluator for DataType values from closure
            success, value = self.expr_evaluator.try_eval_expr(dtype_node)
            if success:
                if isinstance(value, DataType):
                    return value
                raise ParserTypeError(
                    f"Dtype variable '{dtype_name}' must be a DataType, got {type(value).__name__}",
                    span=span,
                    hint="Use a valid dtype like pl.FP32, pl.INT32, etc.",
                )

            raise ParserTypeError(
                f"Unknown dtype: {dtype_name}",
                span=span,
                hint="Use a valid dtype like pl.FP32, pl.INT32, etc. Available: "
                f"{', '.join(self._DTYPE_MAP.keys())}",
            )

        raise ParserTypeError(
            f"Cannot resolve dtype: {ast.unparse(dtype_node)}",
            span=span,
            hint="Use pl.FP32, pl.INT32, or other supported dtype constants",
        )

    def _reject_user_facing_dn_layout(
        self, layout: "ir.TensorLayout", type_name: str, node: ast.expr
    ) -> None:
        """Reject the layout-only DN shorthand on a tensor type annotation.

        Writing ``pl.Tensor[..., pl.DN]`` requires the user to mentally hold two
        coordinate systems at once (IR-logical post-view vs. runtime row-major),
        which is exactly the ambiguity RFC #1300 removes — so the shorthand is
        not accepted. The marker may also arrive through a variable
        (``MY = ir.TensorLayout.DN; pl.Tensor[[64, 128], pl.FP32, MY]``), so the
        message quotes the source spelling rather than assuming ``pl.DN``.

        Only the bare layout marker is rejected. ``ir.TensorLayout.ND`` is the
        default no-op marker, and an explicit ``pl.TensorView(stride=...,
        layout=DN)`` carries its own stride, so neither relies on the implicit
        coordinate flip. Tile-side layouts are never seen here — Tile
        annotations route through ``_resolve_tile_annotation_args``.

        Raises:
            ParserTypeError: If ``layout`` is ``ir.TensorLayout.DN``
        """
        if layout != ir.TensorLayout.DN:
            return
        raise ParserTypeError(
            f"pl.{type_name}[..., {ast.unparse(node)}] is not supported: the DN "
            "layout-only shorthand forces two coordinate systems (IR-logical "
            "post-view vs. runtime row-major) onto one annotation",
            span=self._get_span(node),
            hint="Three patterns cover every DN scenario without pl.DN:\n"
            "  * source tensor shape, no layout marker: pl.Tensor[[N, K], pl.FP32]\n"
            "  * derive DN at use site: xt = pl.transpose(x, -2, -1)  # ND -> DN\n"
            "  * inherit DN through slice/reshape from a DN-producing op\n"
            "For a strided-DN view (e.g. canonical pretty-print round-trip), write "
            "pl.TensorView(stride=[...], layout=pl.TensorLayout.DN) — it forces an "
            "explicit stride and avoids the implicit-coord-flip hazard.",
        )

    def _layout_choices_hint(self, dn_allowed: bool) -> str:
        """Build the "valid layouts" hint for a layout slot.

        A hint has to name only layouts the *failing slot* accepts. A bare
        tensor-annotation slot rejects DN (see ``_reject_user_facing_dn_layout``),
        so listing it there would send the user from one error straight into
        another.

        Args:
            dn_allowed: Whether DN is legal in the slot being diagnosed

        Returns:
            Hint text listing the layouts that slot accepts
        """
        names = [name for name in self._LAYOUT_MAP if dn_allowed or name != "DN"]
        return f"Use a valid layout: {', '.join(f'pl.{name}' for name in names)}"

    def resolve_layout(self, layout_node: ast.expr, dn_allowed: bool = True) -> "ir.TensorLayout":
        """Resolve layout annotation to ir.TensorLayout.

        Args:
            layout_node: AST node representing layout (e.g., pl.NZ, NZ, or a variable)
            dn_allowed: Whether the slot being resolved accepts DN. Only shapes the
                "valid layouts" hint — a resolved DN is rejected by the caller that
                forbids it, which can explain the migration in context.

        Returns:
            TensorLayout enum value

        Raises:
            ParserTypeError: If layout cannot be resolved
        """
        span = self._get_span(layout_node)
        choices = self._layout_choices_hint(dn_allowed)

        if isinstance(layout_node, ast.Attribute):
            layout_name = layout_node.attr
            if layout_name in self._LAYOUT_MAP:
                return self._LAYOUT_MAP[layout_name]
            raise ParserTypeError(
                f"Unknown layout: {layout_name}",
                span=span,
                hint=choices,
            )

        if isinstance(layout_node, ast.Name):
            layout_name = layout_node.id
            if layout_name in self._LAYOUT_MAP:
                return self._LAYOUT_MAP[layout_name]

            success, value = self.expr_evaluator.try_eval_expr(layout_node)
            if success:
                if isinstance(value, ir.TensorLayout):
                    return value
                raise ParserTypeError(
                    f"Layout variable '{layout_name}' must be a TensorLayout, got {type(value).__name__}",
                    span=span,
                    hint=choices,
                )

            raise ParserTypeError(
                f"Unknown layout: {layout_name}",
                span=span,
                hint=choices,
            )

        raise ParserTypeError(
            f"Cannot resolve layout: {ast.unparse(layout_node)}",
            span=span,
            hint=choices,
        )

    def validate_annotation_consistency(
        self,
        annotation_type: ir.Type,
        inferred_type: ir.Type,
        var_name: str,
        span: ir.Span | None,
        *,
        _visited: dict[tuple[int, int], tuple[ir.Type, ir.Type]] | None = None,
    ) -> None:
        """Validate that a user-written type annotation is consistent with the inferred type.

        Checks type kind, dtype, rank, and static dimension values. Skips validation
        when the inferred type is UnknownType (not enough info to validate).

        Args:
            annotation_type: Type resolved from the user's annotation
            inferred_type: Type inferred from the RHS expression
            var_name: Variable name for error messages
            span: Source span for error location
            _visited: Internal memo retaining type pairs while traversing tuple DAGs

        Raises:
            ParserTypeError: If the annotation contradicts the inferred type
        """
        if isinstance(inferred_type, ir.UnknownType):
            return

        if _visited is None:
            _visited = {}
        key = (id(annotation_type), id(inferred_type))
        if key in _visited:
            return
        _visited[key] = (annotation_type, inferred_type)

        ann_kind = type(annotation_type)
        inf_kind = type(inferred_type)

        if ann_kind is not inf_kind:
            ann_name = _TYPE_KIND_NAMES.get(ann_kind, ann_kind.__name__)
            inf_name = _TYPE_KIND_NAMES.get(inf_kind, inf_kind.__name__)
            raise ParserTypeError(
                f"Type annotation for '{var_name}' is {ann_name} but expression has type {inf_name}",
                span=span,
                hint=f"Change annotation to: {ir.python_print_type(inferred_type)}",
            )

        if isinstance(annotation_type, ir.TensorArrayType) and isinstance(inferred_type, ir.TensorArrayType):
            if annotation_type.extent != inferred_type.extent:
                raise ParserTypeError(
                    f"Tensor array '{var_name}' has extent {inferred_type.extent}, "
                    f"expected {annotation_type.extent}",
                    span=span,
                )
            self.validate_annotation_consistency(
                annotation_type.element_type, inferred_type.element_type, var_name, span, _visited=_visited
            )
            return

        if isinstance(annotation_type, ir.TupleType) and isinstance(inferred_type, ir.TupleType):
            if len(annotation_type.types) != len(inferred_type.types):
                raise ParserTypeError(
                    f"Type annotation for '{var_name}' has {len(annotation_type.types)} tuple elements "
                    f"but expression has {len(inferred_type.types)}",
                    span=span,
                    hint=f"Change annotation to: {ir.python_print_type(inferred_type)}",
                )
            for index, (ann, inf) in enumerate(zip(annotation_type.types, inferred_type.types)):
                self.validate_annotation_consistency(
                    ann, inf, f"{var_name}[{index}]", span, _visited=_visited
                )
            return

        # Check dtype for types that expose it (ScalarType and ShapedType)
        self._check_dtype_consistency(annotation_type, inferred_type, var_name, span)

        # ShapedType (TensorType / TileType): also check rank and dims
        if not (isinstance(annotation_type, ir.ShapedType) and isinstance(inferred_type, ir.ShapedType)):
            return

        ann_shape = annotation_type.shape
        inf_shape = inferred_type.shape
        if len(ann_shape) != len(inf_shape):
            raise ParserTypeError(
                f"Type annotation for '{var_name}' has rank {len(ann_shape)} "
                f"but expression has rank {len(inf_shape)}",
                span=span,
                hint=f"Change annotation to: {ir.python_print_type(inferred_type)}",
            )

        for i, (ann_dim, inf_dim) in enumerate(zip(ann_shape, inf_shape)):
            ann_val = _try_get_static_dim(ann_dim)
            inf_val = _try_get_static_dim(inf_dim)
            if ann_val is not None and inf_val is not None and ann_val != inf_val:
                raise ParserTypeError(
                    f"Type annotation for '{var_name}' has shape dimension {i} = {ann_val} "
                    f"but expression has shape dimension {i} = {inf_val}",
                    span=span,
                    hint=f"Change annotation to: {ir.python_print_type(inferred_type)}",
                )

    def convert_annotation_scalars(
        self,
        value: ir.Expr,
        annotation: ir.Type,
        name: str,
        builder: "IRBuilder",
        *,
        direction: ir.ParamDirection = ir.ParamDirection.In,
    ) -> ir.Expr:
        """Convert annotated scalars, including scalars nested inside tuples.

        Integer-compatible annotations can request real dtype conversions.
        Plan them from types first, so metadata-only annotations preserve the
        original expression. Retain type objects with the memo keys to prevent
        Python object IDs from being recycled during tuple-DAG traversal.
        """
        plans: dict[tuple[int, int], tuple[ir.Type, ir.Type, bool]] = {}

        def needs_conversion(actual: ir.Type, target: ir.Type) -> bool:
            key = (id(actual), id(target))
            if key in plans:
                return plans[key][2]
            if isinstance(actual, ir.ScalarType) and isinstance(target, ir.ScalarType):
                needed = actual.dtype != target.dtype
            elif isinstance(actual, ir.TupleType) and isinstance(target, ir.TupleType):
                needed = any(needs_conversion(a, t) for a, t in zip(actual.types, target.types))
            else:
                needed = False
            plans[key] = (actual, target, needed)
            return needed

        def convert(expr: ir.Expr, target: ir.Type, hint: str) -> ir.Expr:
            if isinstance(target, ir.ScalarType):
                self.validate_annotation_consistency(target, expr.type, hint, expr.span)
                if isinstance(expr.type, ir.UnknownType):
                    if isinstance(expr, ir.Call) and isinstance(expr.op, ir.GlobalVar):
                        raise ParserTypeError(
                            f"Cannot determine the return type of '{expr.op.name}' for '{hint}'",
                            span=expr.span,
                            hint="Declare the callee's return type before using it as a scalar.",
                        )
                    return expr
                decision = classify_scalar_conversion(target, expr.type)
                if decision.disposition is ArgumentDisposition.ACCEPT:
                    return expr
                # Output parameters write the caller's binding. Substituting a
                # converted temporary would silently redirect that writeback.
                if direction != ir.ParamDirection.In:
                    raise ParserTypeError(
                        f"Output scalar '{hint}' requires dtype {target.dtype}, "
                        f"but the argument has type {ir.python_print_type(expr.type)}",
                        span=expr.span,
                        hint="Use an output variable with the declared dtype.",
                    )
                assert decision.target is not None
                if isinstance(expr, ir.ConstInt):
                    # Keep representable constants in canonical literal form.
                    # A narrowing that changes the value must remain a Cast,
                    # so constant folding applies the target-width semantics.
                    if integer_constant_fits_dtype(expr.value, expr.dtype) and integer_constant_fits_dtype(
                        expr.value, decision.target
                    ):
                        return ir.ConstInt(expr.value, decision.target, expr.span)
                if isinstance(expr, ir.Call):
                    # Preserve the dtype actually emitted by the producer (#2779)
                    # and keep calls at statement level before casting their result.
                    expr = builder.let(f"{hint}_index", expr, span=expr.span)
                return ir.cast(expr, decision.target, expr.span)
            if not needs_conversion(expr.type, target):
                return expr
            assert isinstance(target, ir.TupleType)
            if isinstance(expr, ir.MakeTuple):
                elements = list(expr.elements)
            else:
                # A tuple-producing Call/Submit must run once, with its original
                # result type. Cast the extracted values rather than relabeling
                # the producer's ABI or nesting repeated calls in MakeTuple.
                if not isinstance(expr, ir.Var):
                    expr = builder.let(f"{hint}_source", expr, span=expr.span)
                elements = [ir.TupleGetItemExpr(expr, i, expr.span) for i in range(len(target.types))]
            return ir.MakeTuple(
                [
                    convert(element, t, f"{hint}_{i}")
                    for i, (element, t) in enumerate(zip(elements, target.types))
                ],
                expr.span,
            )

        return convert(value, annotation, name)

    def _check_dtype_consistency(
        self,
        annotation_type: ir.Type,
        inferred_type: ir.Type,
        var_name: str,
        span: ir.Span | None,
    ) -> None:
        """Raise ParserTypeError if annotation and inferred dtypes conflict.

        Works for both ScalarType and ShapedType (which both expose .dtype).
        """
        ann_dtype: DataType | None = getattr(annotation_type, "dtype", None)
        inf_dtype: DataType | None = getattr(inferred_type, "dtype", None)
        if isinstance(annotation_type, ir.ScalarType) and isinstance(inferred_type, ir.ScalarType):
            compatible = (
                classify_scalar_conversion(annotation_type, inferred_type).disposition
                is not ArgumentDisposition.REJECT
            )
        else:
            compatible = ann_dtype is None or inf_dtype is None or _dtypes_compatible(ann_dtype, inf_dtype)
        if not compatible:
            raise ParserTypeError(
                f"Type annotation for '{var_name}' has dtype {ann_dtype} "
                f"but expression has dtype {inf_dtype}",
                span=span,
                hint=f"Change annotation to: {ir.python_print_type(inferred_type)}",
            )

    def _resolve_tile_third_arg(
        self, shape: "list[int] | list[ir.Expr]", dtype: DataType, third: ast.expr
    ) -> "ir.TileType":
        """Resolve legacy helper for a 3-arg Tile annotation."""
        return self._resolve_tile_annotation_args(shape, dtype, [third])

    def _resolve_tile_four_args(
        self,
        shape: "list[int] | list[ir.Expr]",
        dtype: DataType,
        third: ast.expr,
        fourth: ast.expr,
    ) -> "ir.TileType":
        """Resolve legacy helper for a 4-arg Tile annotation."""
        return self._resolve_tile_annotation_args(shape, dtype, [third, fourth])

    def _is_tensorview_node(self, node: ast.expr) -> bool:
        """Check if an AST node is a pl.TensorView(...) call."""
        if not isinstance(node, ast.Call):
            return False
        func = node.func
        return (isinstance(func, ast.Attribute) and func.attr == "TensorView") or (
            isinstance(func, ast.Name) and func.id == "TensorView"
        )

    def _resolve_tensor_view_slot(self, node: ast.expr, type_name: str) -> "ir.TensorView":
        """Resolve slot 3 of a Tensor / DistributedTensor annotation to an ir.TensorView.

        The slot holds either a tensor view or a layout, and either may be
        written inline or held in a variable::

            pl.Tensor[[32, 64], pl.FP32, pl.TensorView(stride=[128, 1], ...)]
            pl.Tensor[[32, 64], pl.FP32, STRIDED]  # STRIDED = pl.TensorView(...)
            pl.Tensor[[32, 64], pl.FP32, pl.NZ]
            pl.Tensor[[32, 64], pl.FP32, my_layout]  # my_layout = ir.TensorLayout.NZ

        A layout is widened to a stride-less view carrying it, so every form
        yields a view. ``pl.DN`` is the one layout the slot does not accept —
        see ``_reject_user_facing_dn_layout``.

        Args:
            node: AST node in slot 3 of the annotation
            type_name: "Tensor" or "DistributedTensor", for diagnostics

        Returns:
            ir.TensorView instance

        Raises:
            ParserTypeError: If the node is neither a tensor view nor a layout,
                or if it is the bare ``pl.DN`` layout marker
        """
        if self._is_tensorview_node(node):
            return self._resolve_tensorview(node)
        from_var = self._resolve_tensorview_var_ref(node)
        if from_var is not None:
            return from_var
        layout = self.resolve_layout(node, dn_allowed=False)
        self._reject_user_facing_dn_layout(layout, type_name, node)
        return ir.TensorView([], layout)

    def _resolve_tensorview_var_ref(self, node: ast.expr) -> "ir.TensorView | None":
        """Resolve a TensorView referenced by name in a tensor annotation.

        A view spelled out in full is long, and one shared by several parameters
        would otherwise have to be repeated verbatim on each. Binding it once in
        enclosing Python and referencing the name is the natural way to share it::

            STRIDED = pl.TensorView(stride=[128, 1], layout=pl.TensorLayout.ND)
            def kernel(self, data: pl.Tensor[[32, 64], pl.FP32, STRIDED], ...)

        This mirrors the closure support ``resolve_layout`` already provides for
        the layout that may occupy the same slot.

        Args:
            node: Candidate AST node from slot 3 of a tensor annotation

        Returns:
            The TensorView, or None if the node is not a TensorView reference
        """
        if not isinstance(node, ast.Name):
            return None
        # A bare layout name resolves as a layout, and did so before views were
        # reachable by name — so keep that precedence and skip the evaluation,
        # which is the expensive half of resolving this slot.
        if node.id in self._LAYOUT_MAP:
            return None
        success, value = self.expr_evaluator.try_eval_expr(node)
        if success and isinstance(value, ir.TensorView):
            return value
        return None

    def _resolve_tensorview(self, node: ast.expr) -> "ir.TensorView":
        """Resolve a pl.TensorView(...) AST call to ir.TensorView.

        Args:
            node: AST Call node for pl.TensorView(...)

        Returns:
            ir.TensorView instance

        Raises:
            ParserTypeError: If the TensorView call is malformed
        """
        if not isinstance(node, ast.Call):
            raise ParserTypeError(
                f"Expected pl.TensorView(...) call, got: {ast.unparse(node)}",
                span=self._get_span(node),
                hint=(
                    "Use pl.TensorView(valid_shape=[...], stride=[...], "
                    "layout=pl.TensorLayout.NZ, pad=pl.PadValue.zero)"
                ),
            )
        if node.args:
            raise ParserTypeError(
                f"pl.TensorView() does not accept positional arguments, got: {ast.unparse(node)}",
                span=self._get_span(node),
                hint="Use keyword arguments: pl.TensorView(stride=[...], layout=pl.TensorLayout.NZ)",
            )
        tv = ir.TensorView()
        for kw in node.keywords:
            if kw.arg == "valid_shape":
                tv.valid_shape = self._parse_tileview_expr_list(kw.value)
            elif kw.arg == "stride":
                tv.stride = self._parse_tileview_expr_list(kw.value)
            elif kw.arg == "layout":
                tv.layout = self.resolve_layout(kw.value)
            elif kw.arg == "pad":
                tv.pad = self._resolve_padvalue(kw.value)
            elif kw.arg == "c0":
                val = self._try_resolve_int(kw.value)
                if val is None:
                    raise ParserTypeError("TensorView c0 must be an integer", span=self._get_span(kw.value))
                tv.c0 = val
            else:
                raise ParserTypeError(
                    f"Unknown TensorView keyword argument: {kw.arg!r}",
                    span=self._get_span(kw),
                    hint="Supported: valid_shape, stride, layout, pad, c0",
                )
        return tv

    def _is_tileview_node(self, node: ast.expr) -> bool:
        """Check if an AST node is a pl.TileView(...) call."""
        if not isinstance(node, ast.Call):
            return False
        func = node.func
        return (isinstance(func, ast.Attribute) and func.attr == "TileView") or (
            isinstance(func, ast.Name) and func.id == "TileView"
        )

    def _resolve_tileview(  # noqa: PLR0912
        self,
        node: ast.expr,
        tile_shape: "Sequence[int | ir.Expr] | None" = None,
        memory_space: "ir.MemorySpace | None" = None,
    ) -> "ir.TileView":
        """Resolve a pl.TileView(...) AST call to ir.TileView.

        Args:
            node: AST Call node for pl.TileView(...)
            tile_shape: Optional tile shape to use as default valid_shape when not explicit.
            memory_space: Optional memory space used to fill implicit blayout/slayout/fractal
                defaults for fields not explicitly specified in the annotation.  This mirrors
                the printer's memory-space-aware omission logic so that a round-tripped
                annotation like ``pl.TileView(fractal=512)`` inside ``pl.Mem.Acc`` recovers
                the correct col_major/row_major layouts rather than the Python constructor
                defaults.

        Returns:
            ir.TileView instance

        Raises:
            ParserTypeError: If the TileView call is malformed
        """
        if not isinstance(node, ast.Call):
            raise ParserTypeError(
                f"Expected pl.TileView(...) call, got: {ast.unparse(node)}",
                span=self._get_span(node),
                hint="Use pl.TileView(valid_shape=[...], stride=[...], ...)",
            )
        if node.args:
            raise ParserTypeError(
                f"pl.TileView() does not accept positional arguments, got: {ast.unparse(node)}",
                span=self._get_span(node),
                hint="Use keyword arguments: pl.TileView(valid_shape=[...], stride=[...], ...)",
            )
        # TileView is immutable from Python — accumulate fields here, then
        # construct once at the end. Track which fields were explicitly given
        # so the implicit-defaults pass below knows what to fill in.
        valid_shape: list[ir.Expr] | None = None
        stride: list[ir.Expr] = []
        start_offset: ir.Expr | None = None
        blayout: ir.TileLayout | None = None
        slayout: ir.TileLayout | None = None
        fractal: int | None = None
        pad: ir.PadValue = ir.PadValue.null
        compact: ir.CompactMode = ir.CompactMode.null
        for kw in node.keywords:
            if kw.arg == "valid_shape":
                valid_shape = self._parse_tileview_expr_list(kw.value)
            elif kw.arg == "stride":
                stride = self._parse_tileview_expr_list(kw.value)
            elif kw.arg == "start_offset":
                start_offset = self._parse_tileview_expr(kw.value)
            elif kw.arg == "blayout":
                blayout = self._resolve_tilelayout(kw.value)
            elif kw.arg == "slayout":
                slayout = self._resolve_tilelayout(kw.value)
            elif kw.arg == "fractal":
                val = self._try_resolve_int(kw.value)
                if val is None:
                    raise ParserTypeError(
                        f"TileView fractal must be an integer, got: {ast.unparse(kw.value)}",
                        span=self._get_span(kw.value),
                    )
                fractal = val
            elif kw.arg == "pad":
                pad = self._resolve_padvalue(kw.value)
            elif kw.arg == "compact":
                compact = self._resolve_compactmode(kw.value)
            else:
                raise ParserTypeError(
                    f"Unknown TileView keyword argument: {kw.arg!r}",
                    span=self._get_span(kw),
                    hint=(
                        "Supported: valid_shape, stride, start_offset, blayout, slayout, "
                        "fractal, pad, compact"
                    ),
                )
        # If valid_shape was not explicitly given, inherit from tile_shape so roundtrip is stable
        if valid_shape is None and tile_shape is not None:
            valid_shape = self._tile_shape_to_expr_list(tile_shape)
        # Apply implicit defaults for any field NOT explicitly set.  The printer omits
        # fields matching the memory-space-aware implicit defaults; the parser must
        # recover them from the same rules — regardless of whether memory_space is
        # present, since shape-derived defaults (e.g. col_major for [N,1]) also apply.
        #
        # The basis MUST be the full tile shape, not valid_shape: the printer elides
        # against ``GetImplicitTileView(tile_type.shape_, ...)`` (the physical tile
        # shape), so the parser has to infer from the same shape. Using valid_shape
        # here desynchronized the two for packed-mask tiles — e.g. a cmp/cmps result
        # with physical shape [16, 8] but valid_shape [16, 1]: the printer omits the
        # (row_major) blayout, while valid_shape's cols==1 made the parser fill
        # col_major, so the print->parse roundtrip failed with "TileView blayout
        # mismatch" (#1498). Prefer tile_shape, falling back to valid_shape only when
        # the physical shape is unavailable.
        impl_blayout, impl_slayout, impl_fractal = implicit_tile_view_defaults(
            tile_shape if tile_shape else (valid_shape or []), memory_space
        )
        return ir.TileView(
            valid_shape=valid_shape if valid_shape is not None else [],
            stride=stride,
            start_offset=start_offset,
            blayout=blayout if blayout is not None else impl_blayout,
            slayout=slayout if slayout is not None else impl_slayout,
            fractal=fractal if fractal is not None else impl_fractal,
            pad=pad,
            compact=compact,
        )

    def _tile_shape_to_expr_list(self, shape: "Sequence[int | ir.Expr]") -> "list[ir.Expr]":
        """Convert a tile shape (list of int or Expr) to a list of Expr for TileView.valid_shape."""
        result: list[ir.Expr] = []
        for dim in shape:
            if isinstance(dim, int):
                result.append(ir.ConstInt(dim, DataType.INDEX, ir.Span.unknown()))
            else:
                result.append(dim)
        return result

    def _parse_tileview_expr_list(self, node: ast.expr) -> list["ir.Expr"]:
        """Parse a list literal of integer expressions for TileView fields."""
        if not isinstance(node, ast.List):
            raise ParserTypeError(
                f"Expected a list, got: {ast.unparse(node)}",
                span=self._get_span(node),
                hint="Use a list like [64, 32]",
            )
        return [self._parse_tileview_expr(elt) for elt in node.elts]

    def _parse_tileview_expr(self, node: ast.expr) -> "ir.Expr":
        """Parse a single expression for a TileView field.

        TileView fields admit arbitrary index expressions, matching what the
        C++ ``ir.TileView`` constructor accepts. Integer constants and bare
        names use fast paths here; richer expressions (calls, arithmetic,
        attribute access, etc.) fall through to the same expression parser
        that the DSL uses everywhere else.
        """
        typed = self._contains_pl_const(node)
        rebuilt = self._rebuild_composite_dim(node, self._parse_tileview_expr) if typed else None
        if rebuilt is not None:
            return rebuilt
        val = None if typed else self._try_resolve_int(node)
        if val is not None:
            return ir.ConstInt(val, DataType.INDEX, self._get_span(node))
        if isinstance(node, ast.Name):
            name = node.id
            # 1. Check parser scope first (IR variables from function body)
            if self.scope_lookup:
                var = self.scope_lookup(name)
                if var is not None:
                    return var
            # 2. Check closure variables (DynVar or int from Python scope)
            if name in self.expr_evaluator.closure_vars:
                value = self.expr_evaluator.closure_vars[name]
                if isinstance(value, DynVar):
                    return self._resolve_dynamic_symbol(value, self._get_span(node))
                if isinstance(value, int):
                    return ir.ConstInt(value, DataType.INDEX, self._get_span(node))
                raise ParserTypeError(
                    f"TileView dimension {name!r} is bound to {type(value).__name__}, expected DynVar or int",
                    span=self._get_span(node),
                    hint="Use pl.dynamic() or an integer for TileView dimension variables",
                )
            # Auto-create a dynamic variable for unknown names to support roundtrip with dynamic shapes.
            # When re-parsing printed IR, dynamic vars like M, N are defined as pl.dynamic() at module
            # scope but may not be captured in closure_vars from the decorator frame.
            cached = self.get_dynamic_symbol(name)
            if cached is None:
                cached = ir.Var(name, ir.ScalarType(DataType.INDEX), self._get_span(node))
                self._dyn_var_cache[name] = cached
            return cached
        if self._parse_expression is not None:
            # Pre-flight: pl.yield_() sets control-flow body results as a side
            # effect during parsing. Type-annotation parsing must stay pure, so reject
            # the call before delegation rather than after — otherwise the spurious
            # yield is already recorded when we throw.
            if _is_pl_yield_call(node):
                raise ParserTypeError(
                    "TileView field cannot contain pl.yield_() — it would emit a "
                    "yield values as a side effect of type annotation parsing.",
                    span=self._get_span(node),
                    hint="Use a pure index expression (constants, vars, arithmetic, pl.max/pl.min, ...).",
                )
            result = self._parse_expression(node)
            # Backstop: the delegated parser may still return non-Expr (e.g. None)
            # or non-index expressions (e.g. pl.tile.create(...) returns a Tile).
            # The C++ TileView contract is index expressions only.
            # The isinstance pair is a deliberate backstop: the delegated parser's
            # declared return type is a lie for a few DSL constructors.
            if not isinstance(result, ir.Expr) or not _is_index_expr_type(result.type):  # pyright: ignore[reportUnnecessaryIsInstance]
                got = type(result).__name__ if not isinstance(result, ir.Expr) else type(result.type).__name__  # pyright: ignore[reportUnnecessaryIsInstance]
                raise ParserTypeError(
                    f"TileView field must be an index expression, got {got}: {ast.unparse(node)}",
                    span=self._get_span(node),
                    hint=(
                        "Use integer literals, dynamic variables, or arithmetic over them "
                        "(pl.max, pl.min, +, -, *, ...)"
                    ),
                )
            return result
        raise ParserTypeError(
            f"TileView expression must be an integer constant or bare variable, got: {ast.unparse(node)}",
            span=self._get_span(node),
            hint="Standalone TypeResolver only handles integer literals and bare names; "
            "richer expressions require the resolver to be wired into an ASTParser.",
        )

    def _resolve_tilelayout(self, node: ast.expr) -> "ir.TileLayout":
        """Resolve pl.TileLayout.xxx to ir.TileLayout."""
        _TILELAYOUT_MAP = {
            "none_box": ir.TileLayout.none_box,
            "row_major": ir.TileLayout.row_major,
            "col_major": ir.TileLayout.col_major,
        }
        if isinstance(node, ast.Attribute):
            if node.attr in _TILELAYOUT_MAP:
                return _TILELAYOUT_MAP[node.attr]
        raise ParserTypeError(
            f"Unknown TileLayout value: {ast.unparse(node)}",
            span=self._get_span(node),
            hint="Use pl.TileLayout.none_box, pl.TileLayout.row_major, or pl.TileLayout.col_major",
        )

    def _resolve_padvalue(self, node: ast.expr) -> "ir.PadValue":
        """Resolve pl.PadValue.xxx to ir.PadValue."""
        _PADVALUE_MAP = {
            "null": ir.PadValue.null,
            "zero": ir.PadValue.zero,
            "max": ir.PadValue.max,
            "min": ir.PadValue.min,
        }
        if isinstance(node, ast.Attribute):
            if node.attr in _PADVALUE_MAP:
                return _PADVALUE_MAP[node.attr]
        raise ParserTypeError(
            f"Unknown PadValue value: {ast.unparse(node)}",
            span=self._get_span(node),
            hint="Use pl.PadValue.null, pl.PadValue.zero, pl.PadValue.max, or pl.PadValue.min",
        )

    def _resolve_compactmode(self, node: ast.expr) -> "ir.CompactMode":
        """Resolve pl.CompactMode.xxx to ir.CompactMode."""
        compact_modes = {
            "null": ir.CompactMode.null,
            "normal": ir.CompactMode.normal,
            "row_plus_one": ir.CompactMode.row_plus_one,
        }
        if isinstance(node, ast.Attribute) and node.attr in compact_modes:
            return compact_modes[node.attr]
        if isinstance(node, ast.Name):
            success, value = self.expr_evaluator.try_eval_expr(node)
            if success and isinstance(value, ir.CompactMode):
                return value
        raise ParserTypeError(
            f"Unknown CompactMode value: {ast.unparse(node)}",
            span=self._get_span(node),
            hint="Use pl.CompactMode.null, pl.CompactMode.normal, or pl.CompactMode.row_plus_one",
        )

    @staticmethod
    def _is_call_to(node: ast.expr, name: str) -> bool:
        """Check if an AST node is a ``pl.<name>(...)`` or bare ``<name>(...)`` call."""
        if not isinstance(node, ast.Call):
            return False
        func = node.func
        return (isinstance(func, ast.Attribute) and func.attr == name) or (
            isinstance(func, ast.Name) and func.id == name
        )

    @staticmethod
    def _is_memref_node(node: ast.expr) -> bool:
        """Check if an AST node is a pl.MemRef(...) call."""
        return TypeResolver._is_call_to(node, "MemRef")

    @classmethod
    def _is_memory_space_node(cls, node: ast.expr) -> bool:
        """Check if an AST node is a pl.Mem.<space> or pl.MemorySpace.<space> reference."""
        if not isinstance(node, ast.Attribute):
            return False
        value = node.value
        is_memory_space_base = (
            isinstance(value, ast.Attribute) and value.attr in ("MemorySpace", "Mem")
        ) or (isinstance(value, ast.Name) and value.id in ("MemorySpace", "Mem"))
        return is_memory_space_base and node.attr in cls._MEMORY_SPACE_MAP

    def _is_layout_node(self, node: ast.expr) -> bool:
        """Check if an AST node resolves to a TensorLayout."""
        try:
            self.resolve_layout(node)
        except ParserTypeError:
            return False
        return True

    def _resolve_declared_memref_call(
        self,
        node: ast.Call,
        span: ir.Span,
        *,
        default_name: str | None,
        default_scope: ir.MemRefScope,
    ) -> ir.MemRef:
        name_node = node.args[0] if node.args else None
        space_node = node.args[1] if len(node.args) == 2 else None
        if space_node is not None and not self._is_memory_space_node(space_node):
            raise ParserTypeError(
                f"Second argument of 2-arg pl.MemRef(name, memory) must be pl.Mem.<space>, "
                f"got {ast.unparse(space_node)}",
                span=span,
            )
        if self.is_unnamed_memref_decl(node):
            space_node, name_node = name_node, None
        slots, space, scope, slot_bytes, offset = self._resolve_memref_decl_kwargs(
            node, span, default_scope=default_scope, has_pos_space=space_node is not None
        )
        if space_node is not None:
            space = self._resolve_memory_space(space_node)

        if isinstance(name_node, ast.Name):
            # A printed program may reference an explicit module-level Ptr.
            base = self.scope_lookup(name_node.id) if self.scope_lookup is not None else None
            if base is None:
                base = self.expr_evaluator.closure_vars.get(name_node.id)
            if isinstance(base, ir.Var) and isinstance(base.type, ir.PtrType):
                return ir.MemRef(
                    base,
                    offset,
                    0,
                    span,
                    is_pinned=True,
                    slots=slots,
                    declared_space=space,
                    scope=scope,
                    slot_bytes=slot_bytes,
                )

        if name_node is None:
            if not default_name:
                raise ParserTypeError(
                    "An unnamed pl.MemRef(...) declaration must be bound to a variable",
                    span=span,
                    hint='Use buf = pl.MemRef(pl.Mem.Mat) or pass a name with pl.MemRef("buf")',
                )
            name = default_name
        elif isinstance(name_node, ast.Constant) and isinstance(name_node.value, str) and name_node.value:
            name = name_node.value
        else:
            raise ParserTypeError(
                "A declared allocation's name must be a non-empty string literal, "
                f"got {ast.unparse(name_node)}",
                span=span,
                hint='Use pl.MemRef("scratch")',
            )
        return self._make_declared_memref(
            name,
            span,
            slots=slots,
            declared_space=space,
            scope=scope,
            slot_bytes=slot_bytes,
            byte_offset=offset,
            shared_key=name if name_node is not None else None,
            namespace=self._memref_scope if scope == ir.MemRefScope.Local else None,
        )

    def resolve_memref(
        self,
        node: ast.expr,
        *,
        default_name: str | None = None,
        default_scope: "ir.MemRefScope" = ir.MemRefScope.Local,
    ) -> "ir.MemRef":
        """Resolve a pl.MemRef(...) AST call to ir.MemRef.

        Supports:
        - Declaration:
          - ``pl.MemRef([memory], *, slots=..., memory=..., scope=..., slot_bytes=..., offset=...)``
            (when ``default_name`` is supplied by a body-local assignment)
          - ``pl.MemRef(name, [memory], *, slots=..., memory=..., scope=..., slot_bytes=..., offset=...)``
        - Resolved: ``pl.MemRef(base_name, byte_offset, size[, slots=N, memory=..., scope=..., slot_bytes])``
        - Legacy formats: ``pl.MemRef(addr, size, id)`` and ``pl.MemRef(memory_space, addr, size, id)``
        """
        if not isinstance(node, ast.Call):
            raise ParserTypeError(
                f"Expected pl.MemRef(...) call, got: {ast.unparse(node)}",
                span=self._get_span(node),
                hint="Use pl.MemRef(base_name, byte_offset, size)",
            )

        span = self._get_span(node)
        if len(node.args) <= 2:
            return self._resolve_declared_memref_call(
                node,
                span,
                default_name=default_name,
                default_scope=default_scope,
            )

        if len(node.args) == 3:
            first_arg = node.args[0]

            # New format: pl.MemRef(base_name, byte_offset, size)
            # base_name is a bare Name or a string literal
            base_name = self._try_resolve_memref_base(first_arg)
            if base_name is not None:
                byte_offset = self._resolve_memref_byte_offset(node.args[1])
                size = self._resolve_int_literal(node.args[2], "size", non_negative=True)
                base_var = self._intern_base_ptr(base_name, span)
                slots, declared_space, scope, slot_bytes, _ = self._resolve_memref_decl_kwargs(
                    node, span, allow_offset=False, default_scope=ir.MemRefScope.Local, has_pos_space=False
                )
                return ir.MemRef(
                    base_var,
                    byte_offset,
                    size,
                    span,
                    slots=slots,
                    declared_space=declared_space,
                    scope=scope,
                    slot_bytes=slot_bytes,
                )

            # Legacy fallback: pl.MemRef(addr_int, size, id)
            addr_val = self._resolve_int_literal(node.args[0], "addr")
            size = self._resolve_int_literal(node.args[1], "size", non_negative=True)
            memref_id = self._resolve_int_literal(node.args[2], "id", non_negative=True)
            return ir.MemRef(addr_val, size, memref_id, span)

        if len(node.args) == 4:
            # Legacy: pl.MemRef(memory_space, addr, size, id)
            memory_space = self._resolve_memory_space(node.args[0])
            addr_expr = self._resolve_memref_addr(node.args[1])
            size = self._resolve_int_literal(node.args[2], "size", non_negative=True)
            memref_id = self._resolve_int_literal(node.args[3], "id", non_negative=True)
            return ir.MemRef(memory_space, addr_expr, size, memref_id, span)

        raise ParserTypeError(
            f"pl.MemRef requires 3 arguments (base, byte_offset, size), got {len(node.args)}",
            span=span,
            hint="Use pl.MemRef(base_name, byte_offset, size)",
        )

    def _intern_base_ptr(self, name: str, span: "ir.Span") -> "ir.Var":
        """Resolve the function-local Ptr used by an allocated MemRef."""
        if self.scope_lookup is not None:
            existing = self.scope_lookup(name)
            if existing is not None:
                return existing
        if name not in self._base_ptr_cache:
            self._base_ptr_cache[name] = ir.Var(name, ir.PtrType(), span)
        return self._base_ptr_cache[name]

    def interned_base_ptr(self, name: str) -> "ir.Var | None":
        """Return the Var already interned for a MemRef base name, if any.

        A signature annotation may name a base Ptr that the body allocates
        further down (``InitMemRef`` does this whenever a Tile parameter lands
        in a compiler-allocated buffer). The signature is parsed first, so it
        interns a Var for the name before the allocation is seen; the body's
        alloc must then bind that *same* Var, or the parameter's MemRef and the
        allocation stop sharing an allocation identity and pointer-based
        aliasing (``MemRef.SameAllocation``) silently breaks.

        Args:
            name: Base Ptr name to look up

        Returns:
            The interned Var, or None if no annotation has referenced this name
        """
        return self._base_ptr_cache.get(name)

    def _try_resolve_memref_base(self, node: ast.expr) -> str | None:
        """Try to resolve the first arg of pl.MemRef as a base name.

        Returns the name string if the node is a bare Name or string literal,
        None if it's an integer (legacy addr format).
        """
        # String literal: pl.MemRef("mem_ddr_0", ...)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        # Bare name: pl.MemRef(mem_vec_0, ...)
        if isinstance(node, ast.Name):
            return node.id
        # Integer → legacy format, not a base name
        return None

    def _resolve_memref_byte_offset(self, node: ast.expr) -> "ir.Expr":
        """Resolve a MemRef byte_offset to an IR expression (int, variable, or arithmetic)."""
        # Runtime pl.const returns a Python number. Rebuild explicitly typed
        # offsets from syntax before constant evaluation loses their dtype.
        if self._contains_pl_const(node):
            return self._parse_tileview_expr(node)
        value = self._try_resolve_int(node)
        if value is not None:
            return ir.ConstInt(value, DataType.INT64, self._get_span(node))

        # Try resolving as a variable reference (for symbolic offsets)
        if isinstance(node, ast.Name) and self.scope_lookup is not None:
            var = self.scope_lookup(node.id)
            if var is not None:
                return var

        # ``pl.const(value, dtype)`` — the printer emits MemRef offsets as
        # typed constants; rebuild with the specified dtype (the reified
        # runtime Scalar is not an int, so plain eval would fail).
        if self._is_pl_const_call(node):
            call = cast(ast.Call, node)
            if (
                len(call.args) == 2
                and isinstance(call.args[0], ast.Constant)
                and isinstance(call.args[0].value, (int, float))
            ):
                value = call.args[0].value
                dtype = self.resolve_dtype(call.args[1])
                span = self._get_span(node)
                if isinstance(value, float):
                    return ir.ConstFloat(value, dtype, span)
                return ir.ConstInt(value, dtype, span)

        # Handle arithmetic expressions (e.g., var * 4, var + 128)
        if isinstance(node, ast.BinOp):
            lhs = self._resolve_memref_byte_offset(node.left)
            rhs = self._resolve_memref_byte_offset(node.right)
            op_map: dict[type, str] = {
                ast.Add: "__add__",
                ast.Sub: "__sub__",
                ast.Mult: "__mul__",
            }
            method = op_map.get(type(node.op))
            if method is not None:
                return getattr(lhs, method)(rhs)

        # A resolved slot index becomes part of the byte offset (`i % 2 * 16384`),
        # so the offset can be any pure index expression — more than the
        # add/sub/mul handled above. Fall back to the same index-expression parser
        # the slot subscript and TileView fields use, so a printed program with a
        # runtime slot round-trips.
        try:
            return self._parse_tileview_expr(node)
        except ParserError:
            raise ParserTypeError(
                f"MemRef byte_offset must be an index expression, got: {ast.unparse(node)}",
                span=self._get_span(node),
                hint="Use an integer, a variable, or arithmetic over them, e.g. 1024 or i % 2 * 512",
            ) from None

    def _resolve_memory_space(self, node: ast.expr) -> "ir.MemorySpace":
        """Resolve a memory space AST node (e.g., pl.Mem.DDR or pl.MemorySpace.DDR)."""
        span = self._get_span(node)

        if isinstance(node, ast.Attribute):
            name = node.attr
            if name in self._MEMORY_SPACE_MAP:
                return self._MEMORY_SPACE_MAP[name]
            raise ParserTypeError(
                f"Unknown memory space: {name}",
                span=span,
                hint=f"Use one of: {', '.join(self._MEMORY_SPACE_MAP.keys())}",
            )

        if isinstance(node, ast.Name):
            name = node.id
            if name in self._MEMORY_SPACE_MAP:
                return self._MEMORY_SPACE_MAP[name]

        raise ParserTypeError(
            f"Cannot resolve memory space: {ast.unparse(node)}",
            span=span,
            hint="Use pl.Mem.DDR (or pl.MemorySpace.DDR), pl.Mem.Vec, etc.",
        )

    def _resolve_memref_addr(self, node: ast.expr) -> "ir.Expr":
        """Resolve a MemRef address to an IR expression."""
        value = self._try_resolve_int(node)
        if value is not None:
            return ir.ConstInt(value, DataType.INT64, self._get_span(node))

        raise ParserTypeError(
            f"MemRef address must be an integer, got: {ast.unparse(node)}",
            span=self._get_span(node),
            hint="Use an integer value for the address, e.g., 0 or 1024",
        )

    def _resolve_int_literal(self, node: ast.expr, name: str, *, non_negative: bool = False) -> int:
        """Resolve an AST node to an integer literal."""
        value = self._try_resolve_int(node)
        if value is not None:
            if non_negative and value < 0:
                raise ParserTypeError(
                    f"MemRef {name} must be >= 0, got: {value}",
                    span=self._get_span(node),
                    hint=f"Use a non-negative integer value for {name}",
                )
            return value

        raise ParserTypeError(
            f"MemRef {name} must be an integer, got: {ast.unparse(node)}",
            span=self._get_span(node),
            hint=f"Use an integer value for {name}",
        )

    def _try_resolve_int(self, node: ast.expr) -> int | None:
        """Try to resolve an AST node to a Python int.

        Handles integer literals, unary negation of integer literals,
        and expressions evaluable via ExprEvaluator.

        Args:
            node: AST expression node

        Returns:
            Integer value, or None if the node cannot be resolved to an int
        """
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value

        if (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.Constant)
            and isinstance(node.operand.value, int)
        ):
            return -node.operand.value

        success, value = self.expr_evaluator.try_eval_expr(node)
        if success and isinstance(value, int):
            return value

        return None


__all__ = ["TypeResolver"]
