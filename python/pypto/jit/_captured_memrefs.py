# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Captured ``pl.MemRef`` normalization shared by specialization and cache keys.

Generated ``@pl.program`` source is parsed in a fresh namespace containing only
``pl`` and ``pld``. Pinned ``pl.MemRef`` handles captured from enclosing scopes
or modules must therefore be hoisted once per unique ``base_`` into the module
preamble, referenced consistently across body expressions and Tile/Tensor
annotations, and fingerprinted using deterministic local ordinals rather than
Python object addresses or process-local C++ ``unique_id`` values.
"""

import ast
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Any, TypeGuard

from pypto.pypto_core import DataType
from pypto.pypto_core import ir as _ir

_DEFAULT_PREFIX = "_captured_memref_"


def is_pinned_memref(value: Any) -> TypeGuard[_ir.MemRef]:
    """Return True when *value* is a declared (pinned) ``ir.MemRef`` handle."""
    return isinstance(value, _ir.MemRef) and bool(value.is_pinned_)


def is_memref_param_type(obj: Any) -> bool:
    """Return True when *obj* is ``pl.MemRef`` or ``ir.MemRef`` (a type, not an instance)."""
    return isinstance(obj, type) and issubclass(obj, _ir.MemRef)


def _print_ir_expr(expr: _ir.Expr) -> str:
    """Render an arbitrary IR index expression via the native type printer."""
    tile_type = _ir.TileType([expr], DataType.FP32)
    printed = _ir.python_print_type(tile_type, format=False)
    node = ast.parse(printed, mode="eval").body
    assert isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Tuple)
    shape = node.slice.elts[0]
    assert isinstance(shape, ast.List)
    return ast.unparse(shape.elts[0])


def _extract_byte_offset(memref: _ir.MemRef) -> int:
    """Read a captured pinned MemRef's constant non-negative byte offset."""
    raw = memref.byte_offset_
    if not isinstance(raw, _ir.ConstInt) or int(raw.value) < 0:
        raise ValueError(
            "Captured pl.MemRef must have a non-negative constant integer byte offset, "
            f"got {_print_ir_expr(raw)!r}"
        )
    return int(raw.value)


def _extract_slot(memref: _ir.MemRef) -> tuple[int | tuple[str, str] | None, str | None]:
    """Return ``(cache_key_slot, source_slot_expr)`` for *memref*'s slot selection."""
    slot = memref.slot_index_
    if slot is None:
        return None, None
    if isinstance(slot, _ir.ConstInt):
        index = int(slot.value)
        return index, str(index)
    rendered = _print_ir_expr(slot)
    return ("expr", rendered), rendered


def _memref_geometry(
    memref: _ir.MemRef,
) -> tuple[int, _ir.MemorySpace | None, _ir.MemRefScope, int]:
    return (
        int(memref.slot_count_),
        memref.declared_space_,
        memref.scope_,
        int(memref.slot_bytes_),
    )


@dataclass(frozen=True)
class _BaseEntry:
    ordinal: int
    var_name: str
    name_hint: str
    slots: int
    declared_space: _ir.MemorySpace | None
    scope: _ir.MemRefScope
    slot_bytes: int

    def geometry(self) -> tuple[int, _ir.MemorySpace | None, _ir.MemRefScope, int]:
        return (self.slots, self.declared_space, self.scope, self.slot_bytes)

    def declaration_line(self) -> str:
        args: list[str] = []
        if self.name_hint:
            args.append(repr(self.name_hint))
        if self.declared_space is not None:
            args.append(f"pl.Mem.{self.declared_space.name}")
        if self.slots > 1:
            args.append(f"slots={self.slots}")
        if self.scope != _ir.MemRefScope.Local:
            args.append(f"scope=pl.MemRefScope.{self.scope.name}")
        if self.slot_bytes != 0:
            args.append(f"slot_bytes={self.slot_bytes}")
        return f"{self.var_name} = pl.MemRef({', '.join(args)})"

    def fingerprint(self) -> tuple[Any, ...]:
        return (
            self.ordinal,
            self.name_hint,
            self.slots,
            None if self.declared_space is None else self.declared_space.name,
            self.scope.name,
            self.slot_bytes,
        )


@dataclass(frozen=True)
class _DerivedViewEntry:
    view_ordinal: int
    var_name: str
    base_var_name: str
    base_ordinal: int
    byte_offset: int
    slots: int
    declared_space: _ir.MemorySpace | None
    scope: _ir.MemRefScope
    slot_bytes: int

    def declaration_line(self) -> str:
        args: list[str] = [f"{self.base_var_name}.base_", str(self.byte_offset), "0", "is_pinned=True"]
        if self.slots > 1:
            args.append(f"slots={self.slots}")
        if self.declared_space is not None:
            args.append(f"declared_space=pl.Mem.{self.declared_space.name}")
        if self.scope != _ir.MemRefScope.Local:
            args.append(f"scope=pl.MemRefScope.{self.scope.name}")
        if self.slot_bytes != 0:
            args.append(f"slot_bytes={self.slot_bytes}")
        return f"{self.var_name} = pl.MemRef({', '.join(args)})"

    def fingerprint(self) -> tuple[Any, ...]:
        return (
            self.view_ordinal,
            self.base_ordinal,
            self.byte_offset,
            self.slots,
            None if self.declared_space is None else self.declared_space.name,
            self.scope.name,
            self.slot_bytes,
        )


@dataclass(frozen=True)
class _RegisteredRef:
    target_var: str
    base_ordinal: int
    slot_source: str | None
    fingerprint: tuple[Any, ...]


class CapturedMemRefRegistry:
    """Assign deterministic local ordinals and module symbols to captured ``pl.MemRef`` bases.

    Within a single specialization or cache-key computation, every pinned
    ``ir.MemRef`` sharing the same ``base_.unique_id`` maps to the same local
    ordinal (0, 1, ...) and module-level base variable. Distinct anonymous
    declarations get distinct ordinals (``[0, 1]`` vs ``[0, 0]``). Neither
    Python object ``id()`` nor process-local C++ ``unique_id`` ever appears in
    generated source or cache fingerprints.
    """

    def __init__(self, reserved_names: AbstractSet[str] = frozenset()) -> None:
        prefix = _DEFAULT_PREFIX
        while any(name.startswith(prefix) for name in reserved_names):
            prefix = f"_{prefix}"
        self._prefix = prefix
        self._bases_by_id: dict[int, _BaseEntry] = {}
        self._bases: list[_BaseEntry] = []
        self._views_by_key: dict[tuple[Any, ...], _DerivedViewEntry] = {}
        self._views: list[_DerivedViewEntry] = []

    def __bool__(self) -> bool:
        return bool(self._bases)

    def _register(self, memref: _ir.MemRef) -> _RegisteredRef:
        if not memref.is_pinned_:
            raise ValueError("CapturedMemRefRegistry only tracks declared (pinned) pl.MemRef handles")
        byte_offset = _extract_byte_offset(memref)
        slot_key, slot_source = _extract_slot(memref)
        slots, declared_space, scope, slot_bytes = _memref_geometry(memref)
        base_id = int(memref.base_.unique_id)
        name_hint = str(memref.base_.name_hint)

        base = self._bases_by_id.get(base_id)
        if base is None:
            ordinal = len(self._bases)
            base = _BaseEntry(
                ordinal=ordinal,
                var_name=f"{self._prefix}{ordinal}",
                name_hint=name_hint,
                slots=slots,
                declared_space=declared_space,
                scope=scope,
                slot_bytes=slot_bytes,
            )
            self._bases_by_id[base_id] = base
            self._bases.append(base)

        target_var = base.var_name
        if byte_offset != 0 or (slots, declared_space, scope, slot_bytes) != base.geometry():
            view_key = (base.ordinal, byte_offset, slots, declared_space, scope, slot_bytes)
            view = self._views_by_key.get(view_key)
            if view is None:
                view_ordinal = len(self._views)
                view = _DerivedViewEntry(
                    view_ordinal=view_ordinal,
                    var_name=f"{base.var_name}_v{view_ordinal}",
                    base_var_name=base.var_name,
                    base_ordinal=base.ordinal,
                    byte_offset=byte_offset,
                    slots=slots,
                    declared_space=declared_space,
                    scope=scope,
                    slot_bytes=slot_bytes,
                )
                self._views_by_key[view_key] = view
                self._views.append(view)
            target_var = view.var_name

        fingerprint = (
            "<memref>",
            base.ordinal,
            name_hint,
            slots,
            slot_key,
            byte_offset,
            None if declared_space is None else declared_space.name,
            scope.name,
            slot_bytes,
        )
        return _RegisteredRef(
            target_var=target_var,
            base_ordinal=base.ordinal,
            slot_source=slot_source,
            fingerprint=fingerprint,
        )

    def reference_source(self, memref: _ir.MemRef) -> str:
        """Register *memref* and return its generated-source reference expression."""
        ref = self._register(memref)
        if ref.slot_source is None:
            return ref.target_var
        return f"{ref.target_var}[{ref.slot_source}]"

    def reference_expr(self, memref: _ir.MemRef, loc_node: ast.AST | None = None) -> ast.expr:
        """Register *memref* and return its generated-source AST expression."""
        expr = ast.parse(self.reference_source(memref), mode="eval").body
        if loc_node is not None:
            expr = ast.fix_missing_locations(ast.copy_location(expr, loc_node))
        return expr

    def fold_name(self, name: str, py_globals: Mapping[str, Any], node: ast.expr) -> ast.expr | None:
        """Fold a free variable bound to a pinned ``pl.MemRef`` into its hoisted reference."""
        if name not in py_globals:
            return None
        value = py_globals[name]
        if not is_pinned_memref(value):
            return None
        return self.reference_expr(value, node)

    def fingerprint_memref(self, memref: _ir.MemRef) -> tuple[Any, ...]:
        """Register *memref* and return a process-independent cache fingerprint tuple."""
        return self._register(memref).fingerprint

    def fingerprint_name(self, name: str, py_globals: Mapping[str, Any]) -> tuple[Any, ...] | None:
        """Return a canonical cache fingerprint when *name* resolves to a pinned ``pl.MemRef``."""
        if name not in py_globals:
            return None
        value = py_globals[name]
        if not is_pinned_memref(value):
            return None
        return self.fingerprint_memref(value)

    def declarations_fingerprint(self) -> tuple[Any, ...]:
        """Canonical process-independent fingerprint of all hoisted declarations and views."""
        return (
            tuple(base.fingerprint() for base in self._bases),
            tuple(view.fingerprint() for view in self._views),
        )

    def declaration_lines(self) -> list[str]:
        """Module-level preamble statements declaring each unique base and derived view once."""
        return [
            *(base.declaration_line() for base in self._bases),
            *(view.declaration_line() for view in self._views),
        ]

    def declared_names(self) -> set[str]:
        """Set of all module-level variable names emitted by :meth:`declaration_lines`."""
        return {base.var_name for base in self._bases} | {view.var_name for view in self._views}
