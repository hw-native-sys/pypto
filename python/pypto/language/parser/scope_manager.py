# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Scope management and SSA verification for IR parsing."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from pypto.ir import Span
from pypto.pypto_core import ir

from .diagnostics import ParserTypeError, ScopeIsolationError, SSAViolationError


@dataclass(frozen=True)
class DivergentBinding:
    """Reaching definitions disagree. Only a subsequent read needs a diagnostic."""

    name: str
    expected_type: ir.Type
    got_type: ir.Type
    span: Span

    def error(self, span: Span | None = None) -> ParserTypeError:
        return ParserTypeError(
            f"Cannot reassign '{self.name}' with a different type: "
            f"was {ir.python_print_type(self.expected_type)}, got {ir.python_print_type(self.got_type)}",
            span=span or self.span,
            hint="Use a different variable name for tensors with different shapes or dtypes",
        )


def is_reg_region_value_type(ir_type: ir.Type) -> bool:
    """Types whose mutable definitions must share one RegScope in VerifyRegScope."""
    return isinstance(ir_type, (ir.RegType, ir.ScalarType)) or (
        isinstance(ir_type, ir.TupleType) and any(is_reg_region_value_type(t) for t in ir_type.types)
    )


class ScopeManager:
    """Manages variable scopes and optionally enforces SSA properties."""

    def __init__(self, strict_ssa: bool = False):
        """Initialize scope manager.

        Args:
            strict_ssa: If True, enforce SSA (single assignment per variable).
                       If False (default), allow variable reassignment.
        """
        self.branch_targets: list[dict[str, ir.Var]] = [{}]
        self.loop_reads: list[set[str]] = [set()]
        self.strict_ssa = strict_ssa
        self.scopes: list[dict[str, Any]] = [{}]  # Stack of scope dictionaries
        self.assignments: dict[str, int] = {}  # Track assignment count per variable
        self.scope_types: list[str] = ["global"]  # Track type of each scope
        self._next_reg_scope_id = 0
        self._reg_scopes: list[int] = []
        self._reg_var_owners: dict[int, int | None] = {}
        self.yielded_vars: dict[int, set[str]] = {}  # Track yielded variables per scope
        self.var_spans: list[dict[str, Span]] = [{}]  # Track span for each variable definition

    def enter_scope(self, scope_type: str, *, branch_targets: dict[str, ir.Var] | None = None) -> None:
        """Enter a new scope.

        Args:
            scope_type: Type of scope ('function', 'for', 'if')
        """
        # These are possible write destinations for the sibling arm, never readable bindings.
        self.branch_targets.append(branch_targets or {})
        self.loop_reads.append(set())
        self.scopes.append({})
        self.var_spans.append({})
        self.scope_types.append(scope_type)
        if scope_type == "reg":
            self._reg_scopes.append(self._next_reg_scope_id)
            self._next_reg_scope_id += 1
        scope_id = len(self.scopes) - 1
        self.yielded_vars[scope_id] = set()

    def exit_scope(
        self,
        leak_vars: bool = False,
        exclude_names: set[str] | None = None,
    ) -> dict[str, Any]:
        """Exit current scope and return defined variables.

        Args:
            leak_vars: If True, copy all variables from exiting scope to parent scope.
                       Used for plain syntax where variables should be visible after for/if.
            exclude_names: Variable names that must remain local when ``leak_vars``
                is True.

        Returns:
            Dictionary of variables defined in the exited scope
        """
        if len(self.scopes) <= 1:
            raise RuntimeError("Cannot exit global scope")

        self.branch_targets.pop()
        self.loop_reads.pop()
        scope_vars = self.scopes.pop()
        self.var_spans.pop()
        if self.scope_types.pop() == "reg":
            self._reg_scopes.pop()
        scope_id = len(self.scopes)

        # Leak variables to parent scope if requested
        if leak_vars and self.scopes:
            parent_scope = self.scopes[-1]
            for name, value in scope_vars.items():
                if exclude_names is not None and name in exclude_names:
                    continue
                parent_scope[name] = value

        # Clean up yielded vars tracking
        if scope_id in self.yielded_vars:
            del self.yielded_vars[scope_id]

        return scope_vars

    def define_var(self, name: str, value: Any, allow_redef: bool = False, span: Any | None = None) -> None:
        """Define a variable in the current scope.

        Args:
            name: Variable name
            value: Variable value/node
            allow_redef: If True, allow redefinition (for iter_args and parameters)
            span: Optional source location span for error reporting

        Raises:
            SSAViolationError: If strict_ssa=True and variable is already defined in current scope
        """
        current_scope = self.scopes[-1]
        current_spans = self.var_spans[-1]

        # Check SSA: variable should not already be defined in current scope
        if name in current_scope and not allow_redef:
            if self.strict_ssa:
                # Get the previous definition span
                previous_span = current_spans.get(name)

                raise SSAViolationError(
                    f"Variable '{name}' is already defined",
                    span=span,
                    previous_span=previous_span,
                    hint="Use a different variable name for each assignment (SSA form requires unique names)",
                    note="Each variable can only be assigned once per scope",
                )
            # In non-SSA mode: just update the variable (no error)

        if isinstance(value, ir.Var):
            self.record_var_owner(value)
        current_scope[name] = value
        if span is not None:
            current_spans[name] = span

        # Track assignment count globally
        if name not in self.assignments:
            self.assignments[name] = 0
        self.assignments[name] += 1

    def record_var_owner(self, var: ir.Var) -> None:
        # Publishing a branch or loop result must preserve its original owner.
        self._reg_var_owners.setdefault(var.unique_id, self._current_reg_scope)

    @property
    def _current_reg_scope(self) -> int | None:
        return self._reg_scopes[-1] if self._reg_scopes else None

    def can_write_var(self, var: ir.Var, value_type: ir.Type) -> bool:
        """Leaked region locals remain readable for the verifier, but need a fresh write identity."""
        if self._reg_var_owners.get(var.unique_id) == self._current_reg_scope:
            return True
        return not (is_reg_region_value_type(var.type) or is_reg_region_value_type(value_type))

    def lookup_binding(
        self, name: str, *, before: int | None = None, stop_at_graph: bool = False
    ) -> Any | None:
        """Inspect a binding, optionally at region entry or within the current graph."""
        end = len(self.scopes) if before is None else before
        for index in range(end - 1, -1, -1):
            if name in self.scopes[index]:
                return self.scopes[index][name]
            if stop_at_graph and self.scope_types[index] == "graph":
                break
        return None

    def lookup_var(self, name: str, span: Span | None = None) -> Any | None:
        """Resolve a read, recording loop inputs before their first local write."""
        for scope, kind, reads in zip(
            reversed(self.scopes), reversed(self.scope_types), reversed(self.loop_reads), strict=True
        ):
            if name in scope:
                binding = scope[name]
                if isinstance(binding, DivergentBinding):
                    raise binding.error(span)
                return binding
            if kind in ("for", "while"):
                reads.add(name)
        return None

    def _assignment_scope_indices(self, *, stop_at_graph: bool) -> Iterator[int]:
        for index in range(len(self.scopes) - 1, -1, -1):
            yield index
            kind = self.scope_types[index]
            if kind in ("simt", "function") or (stop_at_graph and kind == "graph"):
                break

    def lookup_branch_target(self, name: str, *, stop_at_graph: bool = False) -> ir.Var | None:
        """Find a write-only sibling branch target within the assignment's region."""
        for index in self._assignment_scope_indices(stop_at_graph=stop_at_graph):
            if name in self.branch_targets[index]:
                return self.branch_targets[index][name]
        return None

    def loop_reads_outer(self, name: str, *, stop_at_graph: bool = False) -> bool:
        """Check whether a loop in the assignment's region read the incoming binding."""
        for index in self._assignment_scope_indices(stop_at_graph=stop_at_graph):
            if name in self.scopes[index]:
                break
            if name in self.loop_reads[index]:
                return True
        return False

    def is_defined(self, name: str) -> bool:
        """Check if variable is defined in any accessible scope.

        Args:
            name: Variable name

        Returns:
            True if variable is defined, False otherwise
        """
        return self.lookup_binding(name) is not None

    def mark_yielded(self, var_name: str) -> None:
        """Mark a variable as yielded from current scope.

        Args:
            var_name: Variable name that is yielded
        """
        scope_id = len(self.scopes) - 1
        if scope_id not in self.yielded_vars:
            self.yielded_vars[scope_id] = set()
        self.yielded_vars[scope_id].add(var_name)

    def get_yielded_vars(self, scope_id: int | None = None) -> set[str]:
        """Get variables yielded from a specific scope.

        Args:
            scope_id: Scope ID (defaults to current scope)

        Returns:
            Set of yielded variable names
        """
        if scope_id is None:
            scope_id = len(self.scopes) - 1
        return self.yielded_vars.get(scope_id, set())

    def current_scope_type(self) -> str:
        """Get the type of the current scope.

        Returns:
            Scope type string ('global', 'function', 'for', 'if')
        """
        return self.scope_types[-1]

    def in_scope_type(self, scope_type: str) -> bool:
        """Check if currently in a specific scope type.

        Args:
            scope_type: Type to check for

        Returns:
            True if in the specified scope type
        """
        return scope_type in self.scope_types


__all__ = ["ScopeManager", "SSAViolationError", "ScopeIsolationError"]
