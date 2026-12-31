# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Decorator for parsing DSL functions to IR."""

import ast
import dataclasses
import inspect
import linecache
import sys
import textwrap
import types
import warnings
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any, TypeAlias, TypeVar, cast, overload

from pypto._function_attrs import AUTO_SCOPE_ATTR, EXTERNAL_SOURCE_ATTR
from pypto.compile_profiling import CompileProfiler, get_active_profiler
from pypto.pypto_core import ir

from .ast_parser import ASTParser
from .comment_extractor import extract_line_comments
from .diagnostics import (
    BUG_CLASS_EXCEPTIONS,
    ParserError,
    ParserSyntaxError,
    ParserTypeError,
    concise_error_message,
)
from .dispatch_semantics import validate_placement_callee
from .enum_utils import FUNCTION_TYPE_MAP, LEVEL_MAP, ROLE_MAP, SPLIT_MODE_MAP, extract_enum_value
from .memref_binding import MethodBindings, ProgramMemRefs
from .parser_state import JIT_GRAPH_REBINDS_ATTR, JIT_SUBMIT_RETURNS_ATTR
from .source_lookup import DuplicateClassDefinitionError, get_class_source_lines
from .span_tracker import SpanTracker
from .type_semantics import ParameterReturnDims, derive_return_types_from_body


def _is_pl_func_attr_stmt(stmt: ast.stmt) -> bool:
    """True when ``stmt`` is a ``pl.func_attr({...})`` prologue directive."""
    if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
        return False
    func = stmt.value.func
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "func_attr"
        and isinstance(func.value, ast.Name)
        and func.value.id == "pl"
    )


def _is_abstract_subworker_body(func_def: ast.FunctionDef) -> bool:
    """True if the SubWorker body is an abstract ``...`` declaration.

    An abstract SubWorker declares only ``...`` (optionally preceded by a
    docstring and a ``pl.func_attr({...})`` prologue) and carries no
    implementation — it is a runtime-bound callback point that must be supplied
    via ``prepare(callbacks={...})``. A bare ``pass`` is *not* abstract: it is a
    valid no-op SubWorker with a concrete body.

    The prologue is skipped for the same reason the docstring is: it is
    parse-time metadata, not an implementation, so a SubWorker carrying function
    attrs stays abstract and keeps a printable spelling for them.
    """
    non_doc = [
        stmt
        for stmt in func_def.body
        if not (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        )
        and not _is_pl_func_attr_stmt(stmt)
    ]
    return (
        len(non_doc) == 1
        and isinstance(non_doc[0], ast.Expr)
        and isinstance(non_doc[0].value, ast.Constant)
        and non_doc[0].value.value is ...
    )


def _capture_subworker_source(func_def: ast.FunctionDef) -> str:
    """Return the SubWorker function *body* as plain Python source text.

    Body statements are unparsed (no ``def`` header, no decorators) so the IR
    ``Function`` keeps the signature and the attached ``InlineStmt`` carries
    only the body. ``pl.func_attr`` directives belong to the Function attrs,
    not the executable Python body; ``ASTParser`` validates and consumes them.

    Raises:
        ParserSyntaxError: if the SubWorker declares a ``self`` parameter —
            SubWorkers must be self-contained inside ``@pl.program``.
    """
    if func_def.args.args and func_def.args.args[0].arg == "self":
        raise ParserSyntaxError(
            f"SubWorker function '{func_def.name}' must not declare 'self'; "
            "declare it as a self-contained function inside @pl.program.",
            hint="Remove the 'self' parameter from the SubWorker definition.",
        )
    return "\n".join(ast.unparse(stmt) for stmt in func_def.body if not _is_pl_func_attr_stmt(stmt))


@dataclasses.dataclass
class InlineFunction:
    """Stores AST and metadata for a function to be inlined at call sites."""

    name: str
    func_def: ast.FunctionDef
    param_names: list[str]
    source_file: str
    source_lines: list[str]
    line_offset: int
    col_offset: int
    closure_vars: dict[str, Any]

    def closure_for_call(self, caller_closure: dict[str, Any]) -> dict[str, Any]:
        """Resolve a macro's closure with the caller's bindings taking precedence."""
        return {**self.closure_vars, **caller_closure}


def resolve_inline_reference(
    name: str, closure: dict[str, Any], visited: set[tuple[int, frozenset[tuple[str, int]]]]
) -> tuple[ast.FunctionDef, dict[str, Any]] | None:
    """Visit a macro once per effective closure during dependency and MemRef discovery."""
    macro = closure.get(name)
    if not isinstance(macro, InlineFunction):
        return None
    bindings = macro.closure_for_call(closure)
    # A non-macro binding can shadow a macro from the definition closure.
    # Mark before descent so cycles terminate without changing parser diagnostics.
    key = (id(macro), frozenset((name, id(value)) for name, value in bindings.items()))
    if key in visited:
        return None
    visited.add(key)
    return macro.func_def, bindings


def _strip_self_parameter(func_def: ast.FunctionDef) -> ast.FunctionDef:
    """Return a copy of func_def with the leading 'self' parameter removed.

    If the first parameter is not 'self', returns the original node unchanged.

    Args:
        func_def: AST FunctionDef node

    Returns:
        FunctionDef with 'self' stripped, or the original if no 'self' found
    """
    if not func_def.args.args or func_def.args.args[0].arg != "self":
        return func_def

    new_args = ast.arguments(
        posonlyargs=func_def.args.posonlyargs,
        args=func_def.args.args[1:],
        vararg=func_def.args.vararg,
        kwonlyargs=func_def.args.kwonlyargs,
        kw_defaults=func_def.args.kw_defaults,
        kwarg=func_def.args.kwarg,
        defaults=func_def.args.defaults,
    )
    new_func_def = ast.FunctionDef(
        name=func_def.name,
        args=new_args,
        body=func_def.body,
        decorator_list=func_def.decorator_list,
        returns=func_def.returns,
        type_comment=func_def.type_comment,
        lineno=func_def.lineno,
        col_offset=func_def.col_offset,
    )
    if hasattr(func_def, "end_lineno"):
        new_func_def.end_lineno = func_def.end_lineno
    if hasattr(func_def, "end_col_offset"):
        new_func_def.end_col_offset = func_def.end_col_offset
    return new_func_def


def _order_function_defs_by_dependencies(
    func_defs: Sequence[ast.FunctionDef], closure_vars: dict[str, Any]
) -> list[ast.FunctionDef]:
    """Order bodies by method references, including those expanded by inline macros."""
    by_name = {definition.name: definition for definition in func_defs}
    ordered: list[ast.FunctionDef] = []
    visiting: set[str] = set()
    visited: set[str] = set()
    references: dict[ast.FunctionDef, tuple[ast.Attribute | ast.Name, ...]] = {}
    visited_inline: set[tuple[int, frozenset[tuple[str, int]]]] = set()

    def visit_references(definition: ast.FunctionDef, closure: dict[str, Any]) -> None:
        # Cache syntax once, but resolve bare call names in each expansion's
        # effective closure. The same macro can name different nested macros
        # through different callers; its definition closure alone is insufficient.
        if definition not in references:
            found: list[ast.Attribute | ast.Name] = []
            for stmt in definition.body:
                for node in ast.walk(stmt):
                    if (
                        isinstance(node, ast.Attribute)
                        and isinstance(node.value, ast.Name)
                        and node.value.id == "self"
                        and node.attr in by_name
                    ):
                        found.append(node)
                    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                        found.append(node.func)
            references[definition] = tuple(found)
        for ref in references[definition]:
            if isinstance(ref, ast.Attribute):
                visit(ref.attr)
                continue
            macro = resolve_inline_reference(ref.id, closure, visited_inline)
            if macro is not None:
                visit_references(*macro)

    def visit(name: str) -> None:
        if name in visited or name in visiting:
            return
        visiting.add(name)
        visit_references(by_name[name], closure_vars)
        visiting.remove(name)
        visited.add(name)
        ordered.append(by_name[name])

    for definition in func_defs:
        visit(definition.name)
    return ordered


def _calculate_col_offset(source_lines: list[str]) -> int:
    """Calculate the column offset (indentation) of the first non-empty line.

    This is needed because ast.parse() requires code starting at column 0,
    but we need to report errors at the correct column in the original file.

    Args:
        source_lines: List of source code lines

    Returns:
        Column offset (number of leading spaces/tabs in first non-empty line)
    """
    for line in source_lines:
        if line.strip():  # Skip empty lines
            return len(line) - len(line.lstrip())
    return 0


def _parse_ast_tree(source_code: str, entity_type: str) -> ast.AST:
    """Parse source code into an AST tree with proper error handling.

    Args:
        source_code: Python source code to parse
        entity_type: Type of entity being parsed ("function" or "class") for error messages

    Returns:
        Parsed AST tree

    Raises:
        ParserSyntaxError: If the source code has syntax errors
    """
    try:
        return ast.parse(source_code)
    except SyntaxError as e:
        raise ParserSyntaxError(
            f"Failed to parse {entity_type} source: {e.msg}",
            hint=f"Check for Python syntax errors in your {entity_type}",
        )


TypeASTNode = TypeVar("TypeASTNode", bound=ast.FunctionDef | ast.ClassDef)
FunctionDecorator: TypeAlias = Callable[[Callable[..., Any]], ir.Function]
ProgramDecorator: TypeAlias = Callable[[type], ir.Program]


def _find_ast_node(tree: ast.AST, node_type: type[TypeASTNode], name: str, entity_type: str) -> TypeASTNode:
    """Find a specific AST node by type and name.

    Args:
        tree: AST tree to search
        node_type: Type of AST node to find (ast.FunctionDef or ast.ClassDef)
        name: Name of the node to find
        entity_type: Type of entity for error messages ("function" or "class")

    Returns:
        Found AST node

    Raises:
        ParserSyntaxError: If the node cannot be found
    """
    for node in ast.walk(tree):
        if isinstance(node, node_type) and node.name == name:
            return node

    raise ParserSyntaxError(
        f"Could not find {entity_type} definition for {name}",
        hint=f"Ensure the {entity_type} is properly defined",
    )


def _attach_source_lines_to_error(
    error: ParserError,
    source_file: str,
    source_lines_raw: list[str],
    line_offset: int = 0,
) -> None:
    """Attach module-indexed source lines to a ParserError if not already present.

    Span line numbers are module/file coordinates: each entity's local AST line
    is shifted by its ``line_offset`` in ``SpanTracker.get_span``. So
    ``error.source_lines`` must be indexed in the same coordinates, or the
    renderer's caret drifts ``line_offset`` lines past the real span.

    Resolution order:

    1. Real files — read the whole file so line N maps to ``source_lines[N-1]``.
    2. ``<string>`` sources (``pl.parse`` / ``@pl.jit``) — ``open`` fails, but the
       full module text lives in ``linecache`` (``text_parser.parse`` populates
       it before ``exec``); it is already module-indexed.
    3. Last resort — ``source_lines_raw`` is only the entity's block (it starts at
       the decorator/``def`` line), so it is offset from module coordinates by
       ``line_offset``. Pad with blank leading lines to restore module indexing;
       the bare block would push the caret ``line_offset`` lines past the span.

    Args:
        error: ParserError to attach source lines to
        source_file: Path to the source file
        source_lines_raw: Raw source lines for the entity's def/class block
        line_offset: ``starting_line - 1`` for the entity; used to pad
            ``source_lines_raw`` back into module coordinates as a last resort
    """
    if error.source_lines is not None:
        return

    # Use the span's filename if it differs (e.g., error in an inline function)
    target_file = source_file
    if error.span and isinstance(error.span, dict):  # pyright: ignore[reportUnnecessaryIsInstance] -- span may be an ir.Span at runtime
        span_file = error.span.get("filename")
        if span_file and span_file != source_file:
            target_file = span_file

    # All three paths strip line endings (``splitlines`` / ``rstrip("\r\n")``)
    # so source_lines is uniformly newline-free and CRLF-safe.
    try:
        with open(target_file, encoding="utf-8") as f:
            error.source_lines = f.read().splitlines()
            return
    except (OSError, UnicodeError):
        pass

    cached = linecache.getlines(str(target_file))
    if cached:
        error.source_lines = [line.rstrip("\r\n") for line in cached]
        return

    raw = [line.rstrip("\r\n") for line in source_lines_raw]
    if target_file == source_file:
        error.source_lines = [""] * line_offset + raw
    else:
        error.source_lines = raw


def _has_pl_function_decorator(node: ast.FunctionDef) -> bool:
    """Check if a function node has @pl.function decorator.

    Args:
        node: AST FunctionDef node to check

    Returns:
        True if the node has @pl.function decorator
    """
    for decorator in node.decorator_list:
        # Check various decorator patterns
        # ast.Attribute: pl.function
        if isinstance(decorator, ast.Attribute):
            if decorator.attr == "function":
                return True
        # ast.Name: function (if imported directly)
        elif isinstance(decorator, ast.Name):
            if decorator.id == "function":
                return True
        # ast.Call: @pl.function() with parentheses
        elif isinstance(decorator, ast.Call):
            if isinstance(decorator.func, ast.Attribute) and decorator.func.attr == "function":
                return True
            elif isinstance(decorator.func, ast.Name) and decorator.func.id == "function":
                return True
    return False


def _find_function_decorator_call(node: ast.FunctionDef) -> ast.Call | None:
    """Find the @pl.function(...) Call decorator on a FunctionDef, if present.

    Args:
        node: AST FunctionDef node to search

    Returns:
        The ast.Call node for the @pl.function(...) decorator, or None
    """
    for decorator in node.decorator_list:
        if not isinstance(decorator, ast.Call):
            continue
        func = decorator.func
        if (isinstance(func, ast.Attribute) and func.attr == "function") or (
            isinstance(func, ast.Name) and func.id == "function"
        ):
            return decorator
    return None


def _extract_function_type_from_decorator(node: ast.FunctionDef) -> ir.FunctionType:
    """Extract function type from @pl.function(type=...) decorator.

    Args:
        node: AST FunctionDef node to extract function type from

    Returns:
        FunctionType extracted from decorator, or FunctionType.Opaque if not specified
    """
    decorator = _find_function_decorator_call(node)
    if decorator is None:
        return ir.FunctionType.Opaque

    for keyword in decorator.keywords:
        if keyword.arg is None:
            raise ParserSyntaxError(
                "Unsupported `@pl.function(**kwargs)` in `@pl.program`",
                hint="Use a literal type=pl.FunctionType.<name>.",
            )
        if keyword.arg != "type":
            continue

        value = keyword.value
        if not isinstance(value, ast.Attribute):
            raise ParserSyntaxError(
                "Unsupported `@pl.function`(type=...) value",
                hint="Use pl.FunctionType.<name>.",
            )
        is_function_type_attr = (isinstance(value.value, ast.Name) and value.value.id == "FunctionType") or (
            isinstance(value.value, ast.Attribute)
            and isinstance(value.value.value, ast.Name)
            and value.value.value.id == "pl"
            and value.value.attr == "FunctionType"
        )
        if not is_function_type_attr or value.attr not in FUNCTION_TYPE_MAP:
            raise ParserSyntaxError(
                "Unsupported `@pl.function`(type=...) value",
                hint="Use pl.FunctionType.<name>.",
            )
        return FUNCTION_TYPE_MAP[value.attr]

    return ir.FunctionType.Opaque


def _extract_function_level_role_from_decorator(
    node: ast.FunctionDef,
) -> tuple[ir.Level | None, ir.Role | None]:
    """Extract level and role from @pl.function(level=..., role=...) decorator.

    Args:
        node: AST FunctionDef node to extract level/role from

    Returns:
        Tuple of (level, role), either or both may be None
    """
    decorator = _find_function_decorator_call(node)
    if decorator is None:
        return None, None

    level = None
    role = None
    for keyword in decorator.keywords:
        if keyword.arg == "level":
            if isinstance(keyword.value, ast.Constant) and keyword.value.value is None:
                level = None
            else:
                level = extract_enum_value(keyword.value, LEVEL_MAP, "Level", "pl.Level")
        elif keyword.arg == "role":
            if isinstance(keyword.value, ast.Constant) and keyword.value.value is None:
                role = None
            else:
                role = extract_enum_value(keyword.value, ROLE_MAP, "Role", "pl.Role")
    return level, role


def _extract_function_auto_scope_from_decorator(node: ast.FunctionDef) -> bool | None:
    """Extract the ``auto_scope`` flag from a ``@pl.function(auto_scope=...)`` decorator.

    Returns the bool if specified, else None (meaning "use default True"). When
    False, the compiler stops auto-inserting AUTO runtime scopes for this
    function and the user places them with ``with pl.scope()``.
    """
    decorator = _find_function_decorator_call(node)
    if decorator is None:
        return None
    for keyword in decorator.keywords:
        if keyword.arg == "auto_scope":
            if not (isinstance(keyword.value, ast.Constant) and isinstance(keyword.value.value, bool)):
                raise ParserSyntaxError(
                    "`@pl.function(auto_scope=...)` must be a bool literal (True/False)",
                    hint="Use auto_scope=False to place runtime scopes manually.",
                )
            return keyword.value.value
    return None


def _normalize_attrs(attrs: Any) -> dict[str, Any] | None:
    """Normalize function attrs for C++ storage.

    ``SplitMode`` enums become their int value; ``SplitMode.NONE`` is dropped
    (equivalent to no split, and the printer filters it for the same reason).

    DSL wrapper values are unwrapped to the IR ``Expr`` they carry. The printer
    emits that ``Expr`` in DSL spelling (e.g. ``pl.system.available_cluster_count()``),
    so reparsing printed source evaluates the wrapper again — without this the
    attr store rejects it as an unsupported kwarg type.

    Returns None if the result is empty.

    Raises:
        ParserSyntaxError: If ``attrs`` is not a dict, a key is not a string, or
            a value references an SSA binding (see the ``StaticAttrs`` IR
            property — a Function attr has no legal spelling for one).
    """
    if not isinstance(attrs, dict):
        raise ParserSyntaxError(
            f"`@pl.function(attrs=...)` must be a dict, got {type(attrs).__name__}",
            hint='Use a dict, e.g. attrs={"split": pl.SplitMode.UP_DOWN}.',
        )
    result: dict[str, Any] = {}
    for key, value in cast("dict[Any, Any]", attrs).items():
        if not isinstance(key, str):
            raise ParserSyntaxError(
                f"`@pl.function(attrs=...)` keys must be strings, got {key!r}",
                hint='Use string keys, e.g. attrs={"core_num": 8}.',
            )
        if isinstance(value, ir.SplitMode):
            if value != ir.SplitMode.NONE:
                result[key] = value.value
            continue
        if hasattr(value, "unwrap"):
            # Annotation-only wrappers raise on unwrap, but not uniformly:
            # Scalar/Ptr raise RuntimeError while Tensor/Tile/Array raise
            # ValueError. Catch both so the actionable diagnostic is not
            # bypassed by whichever wrapper the caller passed.
            try:
                value = value.unwrap()
            except (RuntimeError, ValueError) as e:
                raise ParserSyntaxError(
                    f"@pl.function attr '{key}' is an annotation-only {type(value).__name__}",
                    hint="Pass a value expression, not a type annotation.",
                ) from e
        _reject_ssa_referencing_attr(key, value)
        result[key] = value
    return result or None


def _reject_ssa_referencing_attr(key: str, value: Any) -> None:
    """Reject a Function attr value that references an SSA binding.

    The DSL-side half of the ``StaticAttrs`` IR property. A ``Var`` in a
    function attr names something the function does not bind: a decorator is
    evaluated before the body binds anything, and a launch-site value belongs
    to the *calling* function. Such an attr is unprintable as a decorator and
    invisible to every pass that walks the use-def chain, so it is rejected at
    the source rather than surfacing later as a structural mismatch.
    """
    if isinstance(value, (list, tuple)):
        offenders = [v for v in cast("Sequence[Any]", value) if isinstance(v, ir.Expr)]
    else:
        offenders = [value] if isinstance(value, ir.Expr) else []
    for expr in offenders:
        if not _expr_references_ssa(expr):
            continue
        raise ParserSyntaxError(
            f"@pl.function attr '{key}' references a variable, which a function attr cannot carry",
            hint=(
                "A decorator is evaluated before the signature binds any name, so it cannot spell a "
                "reference. To reference a parameter, declare the attr in the body prologue instead: "
                "`pl.func_attr({'stationary': w})` as the first statement, where the parameters are "
                "bound. To pass a launch width, use the launch site — `with pl.spmd(n):` rather than "
                "`attrs={'core_num': n}`."
            ),
        )


class _SsaRefFinder(ir.IRVisitor):
    """Detects any Var-like reference inside an attr expression subtree.

    ``Var`` and ``IterArg`` are overridden separately rather than through
    ``visit_var_like`` because each carries its own ``ObjectKind`` and so
    dispatches independently (see ``.claude/rules/ir-kind-traits.md``).
    """

    def __init__(self) -> None:
        super().__init__()
        self.found = False

    def visit_var(self, op: ir.Var) -> None:
        self.found = True

    def visit_iter_arg(self, op: Any) -> None:
        self.found = True

    def visit_mem_ref(self, op: Any) -> None:
        self.found = True


def _expr_references_ssa(expr: ir.Expr) -> bool:
    finder = _SsaRefFinder()
    finder.visit_expr(expr)
    return finder.found


def _resolve_external_source(external_source: str | Path, caller_frame: Any) -> str:
    """Resolve an ``external_source`` argument to an absolute file path string.

    A relative path is resolved against the directory of the Python file that
    defines the decorated function (the ``@pl.program`` / ``@pl.function``
    source file), matching how examples locate their ``kernels/`` sources.

    Args:
        external_source: Path to a hand-written C++ kernel ``.cpp`` (str or PathLike).
        caller_frame: The frame that invoked ``@pl.function`` — its ``__file__``
            global provides the base directory for relative paths.

    Returns:
        Absolute path string to the kernel source.

    Raises:
        ValueError: If the resolved path does not point at an existing file.
    """
    path = Path(external_source)
    if not path.is_absolute():
        base_file = caller_frame.f_globals.get("__file__") if caller_frame is not None else None
        if base_file is not None:
            path = Path(base_file).parent / path
    path = path.resolve()
    if not path.is_file():
        raise ValueError(
            f"@pl.function(external_source=...) file not found: {path}. "
            "Provide an absolute path, or one relative to the file defining the program."
        )
    return str(path)


# ``pl.system.available_*_count()`` used as an SPMD launch width can still appear
# in a decorator's ``attrs["core_num"]`` (a legacy Function-level launch spec —
# the outliner now puts the spec on the dispatch instead). The printer emits it
# as the call itself: it binds no variable, so there is no name to reference and
# recovering it needs no scope, unlike a Var-valued core_num.
_LAUNCH_QUERY_ATTR_OPS = ("available_cluster_count", "available_aiv_count")


def _parse_launch_query_call(node: ast.expr) -> Any | None:
    """Rebuild the IR Call for a ``pl.system.available_*_count()`` attr value.

    Returns ``None`` for any other expression, leaving the caller's existing
    handling in place.
    """
    if not isinstance(node, ast.Call) or node.args or node.keywords:
        return None
    func = node.func
    if not (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Attribute)
        and func.value.attr == "system"
        and isinstance(func.value.value, ast.Name)
        and func.value.value.id == "pl"
        and func.attr in _LAUNCH_QUERY_ATTR_OPS
    ):
        return None
    from pypto.ir.op import system_ops  # noqa: PLC0415  (avoids an import cycle at module load)

    return getattr(system_ops, func.attr)()


def _extract_function_attrs_from_decorator(node: ast.FunctionDef) -> dict[str, Any]:
    """Extract function attrs from decorator AST when runtime metadata is unavailable.

    The normal ``@pl.program`` path reads the evaluated attrs snapshot retained
    by :func:`function`. This fallback supports the small set of expressions
    that can be reconstructed without executing arbitrary source and rejects
    everything else rather than silently dropping an attr.
    """
    decorator = _find_function_decorator_call(node)
    if decorator is None:
        return {}

    for keyword in decorator.keywords:
        if keyword.arg != "attrs":
            continue
        if isinstance(keyword.value, ast.Constant) and keyword.value.value is None:
            return {}
        if not isinstance(keyword.value, ast.Dict):
            raise ParserSyntaxError(
                "Unsupported `@pl.function(attrs=...)` value",
                hint='Use a dict literal, e.g. attrs={"split": pl.SplitMode.UP_DOWN}.',
            )
        attrs: dict[str, Any] = {}
        for k, v in zip(keyword.value.keys, keyword.value.values):
            if k is None:
                raise ParserSyntaxError(
                    "Unsupported `**` unpacking in `@pl.function(attrs={...})`",
                    hint="Use only string literal keys in the attrs dict.",
                )
            if not isinstance(k, ast.Constant) or not isinstance(k.value, str):
                raise ParserSyntaxError(
                    f"Attrs dict key must be a string literal, got {ast.dump(k)}",
                    hint='Use string literal keys, e.g. attrs={"split": ...}.',
                )
            attr_key = k.value
            if attr_key == "split":
                split_mode = extract_enum_value(v, SPLIT_MODE_MAP, "SplitMode", "pl.SplitMode")
                if split_mode != ir.SplitMode.NONE:
                    attrs["split"] = split_mode.value
            elif isinstance(v, ast.Constant):
                attrs[attr_key] = v.value
            elif (launch_query := _parse_launch_query_call(v)) is not None:
                attrs[attr_key] = launch_query
            else:
                raise ParserSyntaxError(
                    f"Unsupported value for @pl.function attr '{attr_key}': {ast.unparse(v)}",
                    hint=("Use a scalar literal, pl.SplitMode value, or pl.system.available_*_count() call."),
                )
        return attrs
    return {}


def _prescan_reserve_buffers(
    func_def: ast.FunctionDef, buffer_name_meta: dict[tuple[str, str], dict[str, Any]]
) -> None:
    """Pre-scan a function body for pl.reserve_buffer calls and register their metadata.

    This enables import_peer_buffer to resolve .base from a peer function's reserve_buffer
    regardless of function definition order within a @pl.program class.
    """
    for node in ast.walk(func_def):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr != "reserve_buffer":
            continue
        meta: dict[str, Any] = {}
        for kw in node.keywords:
            if kw.arg is not None and isinstance(kw.value, ast.Constant):
                meta[kw.arg] = kw.value.value
        buf_name = meta.get("name")
        if buf_name is not None:
            buffer_name_meta[(func_def.name, buf_name)] = meta


def _is_class_method(func: Callable[..., Any]) -> bool:
    """Check if a function is a method inside a class (not a standalone function).

    Recognizes both classic methods (first parameter ``self``) and self-contained
    functions defined inside a class (no ``self`` parameter, e.g. SubWorker
    functions declared inside ``@pl.program``). The check uses ``__qualname__``
    plus indentation so it does not misclassify standalone functions whose first
    parameter happens to be named ``self``.

    Args:
        func: Function to check

    Returns:
        True if the function is defined inside a class
    """
    qualname = getattr(func, "__qualname__", "")
    if "." not in qualname:
        return False

    # Nested-function qualnames look like "outer.<locals>.inner" — those are not
    # class methods.
    parent = qualname.rsplit(".", 1)[0]
    if parent.endswith("<locals>"):
        return False

    # Verify it has indentation (defined inside a class, not at module level)
    try:
        source_lines_raw, _ = inspect.getsourcelines(func)
        col_offset = _calculate_col_offset(source_lines_raw)
        if col_offset > 0:
            return True
    except (OSError, TypeError):
        # If we can't get source lines, trust qualname.
        return True

    return False


def _get_source_file(entity: Callable[..., Any] | type) -> str:
    """Get source filename for an entity, with fallback to code object attributes.

    Args:
        entity: Function or class to get source file for

    Returns:
        Source filename string
    """
    try:
        return inspect.getfile(entity)
    except (OSError, TypeError):
        pass

    # Fallback: extract from code object
    if callable(entity) and hasattr(entity, "__code__"):
        return cast("types.FunctionType", entity).__code__.co_filename

    # For classes, find a method with a code object
    if isinstance(entity, type):
        for attr in entity.__dict__.values():
            if callable(attr) and hasattr(attr, "__code__"):
                return attr.__code__.co_filename

    return "<unknown>"


def _find_entity_in_source(
    all_lines: list[str], name: str, entity_type: str, start_line_hint: int | None = None
) -> tuple[list[str], int] | None:
    """Find an entity definition in source lines using AST parsing.

    Args:
        all_lines: All source lines from the file
        name: Name of the entity to find
        entity_type: "function" or "class"
        start_line_hint: Optional line number to disambiguate entities with the same name

    Returns:
        Tuple of (source_lines, starting_line_1based) or None if not found
    """
    source_text = "".join(all_lines)
    try:
        tree = ast.parse(source_text)
    except SyntaxError:
        return None

    node_type = ast.FunctionDef if entity_type == "function" else ast.ClassDef
    candidates = [node for node in ast.walk(tree) if isinstance(node, node_type) and node.name == name]

    if not candidates:
        return None

    if len(candidates) == 1:
        node = candidates[0]
    elif start_line_hint is not None:
        # Disambiguate using the code object's line number
        node = min(candidates, key=lambda n: abs(n.lineno - start_line_hint))
    else:
        node = candidates[0]

    # Start from the first decorator line if present
    start_line = node.decorator_list[0].lineno if node.decorator_list else node.lineno
    end_line = node.end_lineno or node.lineno
    # Lines are 1-based in AST
    source_lines = all_lines[start_line - 1 : end_line]
    return source_lines, start_line


def _get_source_info(entity: Callable[..., Any] | type, entity_type: str) -> tuple[str, list[str], int]:
    """Get source file, source lines, and starting line for an entity.

    Tries multiple strategies:
    1. Standard inspect.getsourcelines() (classes take a cached fast path first)
    2. linecache fallback (handles IPython, pre-populated cache)
    3. sys.orig_argv for `python -c` invocations
    4. Clear error with actionable hint

    Args:
        entity: Function or class to get source for
        entity_type: "function" or "class"

    Returns:
        Tuple of (source_file, source_lines_raw, starting_line)

    Raises:
        ParserSyntaxError: If source cannot be retrieved by any strategy
    """
    name = entity.__name__ if hasattr(entity, "__name__") else str(entity)

    # Get a line number hint from the code object to disambiguate same-name entities
    start_line_hint: int | None = None
    if callable(entity) and hasattr(entity, "__code__"):
        start_line_hint = cast("types.FunctionType", entity).__code__.co_firstlineno

    # Strategy 1: Standard inspect
    try:
        source_file = inspect.getfile(entity)
        if isinstance(entity, type):
            # inspect.getsourcelines() costs a full-file ast.parse per class on
            # CPython < 3.13; this returns the same answer for one parse per
            # file, and defers to inspect elsewhere. See parser/source_lookup.py.
            source_lines_raw, starting_line = get_class_source_lines(entity)
        else:
            source_lines_raw, starting_line = inspect.getsourcelines(entity)
        return source_file, source_lines_raw, starting_line
    except DuplicateClassDefinitionError as exc:
        # Falling through to the line-number-blind fallbacks would resolve the
        # ambiguity by picking the first definition — which is the silent
        # mis-parse this error exists to report. Surface it instead.
        raise ParserSyntaxError(
            f"Cannot tell which definition of {entity_type} '{name}' to parse: {exc}",
            hint=(
                "Give each definition a distinct name, or define the "
                f"{entity_type} once and read the differing values from closure variables."
            ),
        ) from exc
    except (OSError, TypeError):
        pass

    # Get source file via fallback for strategies 2-3
    source_file = _get_source_file(entity)

    # Strategy 2: linecache fallback
    all_lines = linecache.getlines(source_file)
    if all_lines:
        result = _find_entity_in_source(all_lines, name, entity_type, start_line_hint)
        if result is not None:
            return source_file, result[0], result[1]

    # Strategy 3: sys.orig_argv for `python -c`
    if source_file == "<string>" and hasattr(sys, "orig_argv"):
        orig_argv = sys.orig_argv
        try:
            c_index = orig_argv.index("-c")
            if c_index + 1 < len(orig_argv):
                code_str = orig_argv[c_index + 1]
                code_lines = code_str.splitlines(keepends=True)
                # Temporarily populate linecache for the lookup, preserving any existing entry
                prev_entry = linecache.cache.get("<string>")
                linecache.cache["<string>"] = (
                    len(code_str),
                    None,
                    code_lines,
                    "<string>",
                )
                try:
                    result = _find_entity_in_source(code_lines, name, entity_type, start_line_hint)
                    if result is not None:
                        return source_file, result[0], result[1]
                finally:
                    if prev_entry is not None:
                        linecache.cache["<string>"] = prev_entry
                    else:
                        linecache.cache.pop("<string>", None)
        except ValueError:
            pass

    # Strategy 4: Clear error
    raise ParserSyntaxError(
        f"Cannot retrieve source code for {entity_type} '{name}'",
        hint="Save your code to a .py file, or use pl.parse() / pl.parse_program() to parse from a string",
    )


@overload
def function(
    func: Callable[..., Any],
    *,
    type: ir.FunctionType = ir.FunctionType.Opaque,
    level: ir.Level | None = None,
    role: ir.Role | None = None,
    attrs: dict[str, Any] | None = None,
    auto_scope: bool = True,
    strict_ssa: bool = False,
    external_source: str | Path | None = None,
) -> ir.Function: ...


@overload
def function(
    func: None = None,
    *,
    type: ir.FunctionType = ir.FunctionType.Opaque,
    level: ir.Level | None = None,
    role: ir.Role | None = None,
    attrs: dict[str, Any] | None = None,
    auto_scope: bool = True,
    strict_ssa: bool = False,
    external_source: str | Path | None = None,
) -> FunctionDecorator: ...


def function(
    func: Callable[..., Any] | None = None,
    *,
    type: ir.FunctionType = ir.FunctionType.Opaque,
    level: ir.Level | None = None,
    role: ir.Role | None = None,
    attrs: dict[str, Any] | None = None,
    auto_scope: bool = True,
    strict_ssa: bool = False,
    external_source: str | Path | None = None,
) -> ir.Function | FunctionDecorator:
    """Decorator that parses a DSL function and returns IR Function.

    This decorator analyzes the decorated function's AST, parses the DSL
    constructs (type annotations, pl.range, pl.yield_, etc.), and builds
    an IR Function object.

    Args:
        func: Python function decorated with @pl.function
        type: Function type (Opaque, Orchestration, or InCore)
        level: Hierarchy level (e.g. pl.Level.HOST)
        role: Function role (e.g. pl.Role.SubWorker)
        attrs: Function-level attributes dict (e.g. {"split": pl.SplitMode.UP_DOWN})
        auto_scope: If True (default), the compiler inserts AUTO runtime scopes
                   (SIMPLER_SCOPE) around the function body and each for/if body.
                   Set False to place scopes by hand with ``with pl.scope()``
                   (only meaningful for Orchestration functions).
        strict_ssa: If True, enforce SSA (single assignment per variable).
                   If False (default), allow variable reassignment (non-SSA mode).
        external_source: Path to a hand-written C++ kernel ``.cpp`` that backs
                   this function. Only valid on ``FunctionType.AIC`` /
                   ``FunctionType.AIV`` functions, whose body must be a bare
                   ``...`` (signature only). The orchestration calls the kernel
                   as usual, but the compiler skips PyPTO codegen for it and
                   compiles the referenced source as the InCore kernel instead.
                   Relative paths resolve against the defining file's directory.

    Returns:
        IR Function object (or decorator if used with parameters)

    Example:
        >>> @pl.function
        ... def my_func(x: pl.Tensor[[64, 128], pl.FP16]) -> pl.Tensor[[64, 128], pl.FP32]:
        ...     result = pl.create_tensor([64, 128], dtype=pl.FP32)
        ...     return result
        >>> @pl.function(level=pl.Level.HOST, role=pl.Role.SubWorker)
        ... def sub_worker(x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
        ...     return x
    """

    # Capture the caller's scope for variable resolution in type annotations
    caller_frame = sys._getframe(1)
    closure_vars: dict[str, Any] = {**caller_frame.f_globals, **caller_frame.f_locals}

    if attrs:
        warnings.warn(
            "@pl.function(attrs={...}) is deprecated: a decorator is evaluated before the "
            "signature binds, so it cannot reference parameters. Use pl.func_attr({...}) as "
            "the first statement of the function body instead.",
            DeprecationWarning,
            stacklevel=2,
        )

    resolved_external_source = (
        _resolve_external_source(external_source, caller_frame) if external_source is not None else None
    )

    def _decorator(f: Callable[..., Any]) -> ir.Function | Callable[..., Any]:
        # Check if this is a method inside a class decorated with @pl.program
        # If so, return the original function - it will be parsed by @pl.program decorator
        if _is_class_method(f):
            # Don't parse now - let @pl.program handle it with proper global_vars
            # context. Retain an evaluated snapshot of attrs on the function
            # object: reconstructing the dict from AST loses closure values,
            # DataType values, and every other non-literal expression. The
            # @pl.program walker reads this snapshot before building the IR.
            # Gate on `is not None`, not truthiness: a falsey non-dict such as
            # `attrs=[]` or `attrs=""` must reach the validator rather than be
            # silently treated as absent.
            f._pl_function_attrs = (  # type: ignore[attr-defined]
                _normalize_attrs(attrs) or {} if attrs is not None else {}
            )
            # Stash the resolved external_source for the same reason: the value
            # is a runtime Path expression that cannot be re-read from the AST.
            if resolved_external_source is not None:
                f._pl_external_source = resolved_external_source  # type: ignore[attr-defined]
            return f

        # Get source code and file information
        source_file, source_lines_raw, starting_line = _get_source_info(f, "function")
        source_code = "".join(source_lines_raw)

        # Calculate indentation offset before dedenting
        col_offset = _calculate_col_offset(source_lines_raw)

        # Remove leading indentation so ast.parse() can parse it
        source_code = textwrap.dedent(source_code)

        # Use dedented source lines so column offsets align with AST
        source_lines = source_code.split("\n")

        # Calculate line offset (AST line numbers are 1-based, but we want to map to original file)
        line_offset = starting_line - 1

        try:
            tree = _parse_ast_tree(source_code, "function")
            func_def = _find_ast_node(tree, ast.FunctionDef, f.__name__, "function")

            # Create parser and parse the function
            parser = ASTParser(
                source_file,
                source_lines,
                line_offset,
                col_offset,
                strict_ssa=strict_ssa,
                closure_vars=closure_vars,
                pending_comments=extract_line_comments(source_code),
            )

            # Normalize attrs: convert enum values to ints for storage
            func_attrs = _normalize_attrs(attrs) if attrs is not None else None
            # Fold auto_scope=False into attrs (absent ⇒ default True).
            if auto_scope is False:
                func_attrs = {**(func_attrs or {}), AUTO_SCOPE_ATTR: False}
            # Fold external_source into attrs — marks this as a header-only
            # external kernel (empty ``...`` body, backed by hand-written C++).
            if resolved_external_source is not None:
                func_attrs = {**(func_attrs or {}), EXTERNAL_SOURCE_ATTR: resolved_external_source}

            try:
                ir_func = parser.parse_function(
                    func_def,
                    func_type=type,
                    func_level=level,
                    func_role=role,
                    func_attrs=func_attrs,
                )
            except ParserError:
                # Re-raise ParserError as-is, it already has source lines
                raise
            except BUG_CLASS_EXCEPTIONS:
                # Compiler bug, not a bad kernel - surface it with its type and trace intact.
                raise
            except Exception as e:
                # Wrap unexpected exceptions as ParserError
                raise ParserSyntaxError(
                    f"Failed to parse function '{f.__name__}': {concise_error_message(e)}",
                    hint="Check your function definition for errors",
                ) from e

            return ir_func

        except ParserError as e:
            # Attach source lines if not already present
            _attach_source_lines_to_error(e, source_file, source_lines_raw, line_offset)
            # Always raise the exception - let the excepthook handle uncaught cases
            raise

    # Support both @pl.function and @pl.function(type=...)
    if func is None:
        # Called with parameters: @pl.function(type=...)
        return cast(FunctionDecorator, _decorator)
    else:
        # Called without parameters: @pl.function
        return cast(ir.Function, _decorator(func))


def inline(func: Callable[..., Any]) -> InlineFunction:
    """Decorator that captures a function for inlining at call sites.

    Unlike @pl.function which parses to an ir.Function immediately,
    @pl.inline defers parsing until the function is called within a
    @pl.program. The body is expanded in-place at each call site.

    Args:
        func: Python function to capture for inlining

    Returns:
        InlineFunction object with captured AST and metadata

    Example:
        >>> @pl.inline
        ... def normalize(x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
        ...     result: pl.Tensor[[64], pl.FP32] = pl.mul(x, 2.0)
        ...     return result
    """
    caller_frame = sys._getframe(1)
    closure_vars: dict[str, Any] = {**caller_frame.f_globals, **caller_frame.f_locals}

    source_file, source_lines_raw, starting_line = _get_source_info(func, "function")
    source_code = textwrap.dedent("".join(source_lines_raw))
    col_offset = _calculate_col_offset(source_lines_raw)
    source_lines = source_code.split("\n")
    line_offset = starting_line - 1

    tree = _parse_ast_tree(source_code, "function")
    func_def = _find_ast_node(tree, ast.FunctionDef, func.__name__, "function")

    if _is_class_method(func):
        func_def = _strip_self_parameter(func_def)

    param_names = [arg.arg for arg in func_def.args.args]

    return InlineFunction(
        name=func.__name__,
        func_def=func_def,
        param_names=param_names,
        source_file=source_file,
        source_lines=source_lines,
        line_offset=line_offset,
        col_offset=col_offset,
        closure_vars=closure_vars,
    )


def _bind_jit_submit_returns(ir_func: ir.Function, arity: int | None) -> ir.Function:
    """Publish typed JIT Submit results after the ordinary body parser resolves them."""
    if arity is None:
        return ir_func
    return_types = derive_return_types_from_body(ir_func.body)
    if arity > 1 and len(return_types) == 1 and isinstance(return_types[0], ir.TupleType):
        return_types = list(return_types[0].types)
    if len(return_types) == arity:
        dims = ParameterReturnDims(ir_func)
        return_types = [dims.return_type(typ) for typ in return_types]
        if dims.unresolved:
            raise ParserTypeError(
                f"Cannot express JIT Submit results of '{ir_func.name}' in its parameter dimensions",
                span=ir_func.span,
                hint="Express returned tensor extents using parameter dimensions and scalar arithmetic.",
            )
        return ir.Function(
            ir_func.name,
            list(zip(ir_func.params, ir_func.param_directions, strict=True)),
            return_types,
            ir_func.body,
            ir_func.span,
            ir_func.func_type,
            ir_func.level,
            ir_func.role,
            ir_func.attrs,
            ir_func.requires_runtime_binding,
            ir_func.ir_stage,
        )
    return ir_func


@overload
def program(cls: type) -> ir.Program: ...


@overload
def program(cls: None = None, *, strict_ssa: bool = False) -> ProgramDecorator: ...


def program(cls: type | None = None, *, strict_ssa: bool = False) -> ir.Program | ProgramDecorator:
    """Decorator that parses a class with @pl.function methods into a Program.

    The class should contain one or more methods decorated with @pl.function.
    Each method is parsed as a separate function and added to the program.
    Methods must have 'self' as the first parameter (standard Python syntax),
    which is automatically stripped from the IR.

    Args:
        cls: Class with @pl.function decorated methods
        strict_ssa: If True, enforce SSA (single assignment per variable).
                   If False (default), allow variable reassignment (non-SSA mode).

    Returns:
        IR Program object (or decorator if used with parameters)

    Example:
        >>> @pl.program
        ... class MyProgram:
        ...     @pl.function
        ...     def add(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
        ...         result: pl.Tensor[[64], pl.FP32] = pl.add(x, 1.0)
        ...         return result
        ...
        ...     @pl.function
        ...     def mul(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
        ...         result: pl.Tensor[[64], pl.FP32] = pl.mul(x, 2.0)
        ...         return result
        >>> # MyProgram is now an ir.Program object
    """

    # Capture the caller's scope for variable resolution in type annotations
    caller_frame = sys._getframe(1)
    closure_vars: dict[str, Any] = {**caller_frame.f_globals, **caller_frame.f_locals}

    def _decorator(c: type) -> ir.Program:
        prof = get_active_profiler()
        if prof is not None:
            return _parse_program_with_profiling(c, prof, strict_ssa, closure_vars)
        return _parse_program_body(c, strict_ssa, closure_vars)

    def _parse_program_with_profiling(
        c: type,
        prof: CompileProfiler,
        strict_ssa: bool,
        closure_vars: dict[str, Any],
    ) -> ir.Program:
        with prof.stage("parse"):
            return _parse_program_body(c, strict_ssa, closure_vars)

    def _parse_program_body(  # noqa: PLR0912
        c: type,
        strict_ssa: bool,
        closure_vars: dict[str, Any],
    ) -> ir.Program:
        # Get source code and file information
        source_file, source_lines_raw, starting_line = _get_source_info(c, "class")
        source_code = "".join(source_lines_raw)

        # Calculate indentation offset before dedenting
        col_offset = _calculate_col_offset(source_lines_raw)

        # Remove leading indentation so ast.parse() can parse it
        source_code = textwrap.dedent(source_code)

        # Use dedented source lines so column offsets align with AST
        source_lines = source_code.split("\n")

        # Calculate line offset (AST line numbers are 1-based, but we want to map to original file)
        line_offset = starting_line - 1

        try:
            tree = _parse_ast_tree(source_code, "class")
            class_def = _find_ast_node(tree, ast.ClassDef, c.__name__, "class")
            pending_comments = extract_line_comments(source_code)

            func_defs = [
                node
                for node in class_def.body
                if isinstance(node, ast.FunctionDef) and _has_pl_function_decorator(node)
            ]

            if not func_defs:
                raise ParserSyntaxError(
                    f"Class '{c.__name__}' contains no @pl.function decorated methods",
                    hint="Add at least one method decorated with @pl.function",
                )

            # Declare signatures first, then parse bodies in dependency order.
            # This makes argument conversion independent of declaration order
            # and makes inferred returns available to acyclic callers.
            gvar_to_func: dict[ir.GlobalVar, ir.Function] = {}
            pending_placements: list[tuple[ir.Level | None, ir.GlobalVar, ir.Span, bool]] = []
            external_functions: dict[str, ir.Function] = {}

            # Pre-scan: collect reserve_buffer metadata from all functions so that
            # import_peer_buffer can resolve .base across functions regardless of order.
            buffer_name_meta: dict[tuple[str, str], dict[str, Any]] = {}
            for func_def in func_defs:
                _prescan_reserve_buffers(func_def, buffer_name_meta)

            # Shared dyn_var_cache so all functions in this program share the same
            # ir.Var objects for dynamic dimension variables (issue #618).
            dyn_var_cache: dict[str, ir.Var] = {}

            # Shared set of pld.tensor.alloc_window_buffer names so name-uniqueness
            # checks span every function in the program.
            alloc_window_buffer_names: set[str] = set()

            # Compute per-method line-range boundaries. Each method owns comments from
            # its first-line up to the line just before the next method (or end of
            # class for the last one). This captures tail-of-block comments inside
            # the method body that AST end_lineno excludes, without letting earlier-
            # or later-method comments leak across.
            method_boundaries: dict[int, tuple[int, int]] = {}
            sorted_defs = sorted(func_defs, key=lambda d: d.lineno)
            for idx, fd in enumerate(sorted_defs):
                start = fd.lineno
                if idx + 1 < len(sorted_defs):
                    end = sorted_defs[idx + 1].lineno - 1
                else:
                    end = max((fd.end_lineno or fd.lineno), max(pending_comments, default=fd.lineno))
                method_boundaries[id(fd)] = (start, end)

            bindings = ProgramMemRefs(
                func_defs,
                _extract_function_type_from_decorator,
                closure_vars,
                SpanTracker(source_file, source_lines, line_offset, col_offset),
            )
            global_vars = bindings.global_vars

            submit_return_arities: dict[str, int] = getattr(c, JIT_SUBMIT_RETURNS_ATTR, {})
            jit_graph_rebinds: dict[str, dict[str, str | int]] = getattr(c, JIT_GRAPH_REBINDS_ATTR, {})

            def parse_method(method: MethodBindings, signature_only: bool) -> None:
                func_def = method.runtime_definition()
                # Extract function type, level/role, and attrs from decorator
                func_type = _extract_function_type_from_decorator(func_def)
                func_level, func_role = _extract_function_level_role_from_decorator(func_def)
                method_obj = getattr(c, method.source.name, None)
                evaluated_attrs = getattr(method_obj, "_pl_function_attrs", None)
                func_attrs = (
                    dict(evaluated_attrs)
                    if evaluated_attrs is not None
                    else _extract_function_attrs_from_decorator(func_def)
                )
                # Fold auto_scope=False into attrs (absent ⇒ default True). The pass
                # MaterializeRuntimeScopes and the parser both read attrs["auto_scope"].
                func_auto_scope = _extract_function_auto_scope_from_decorator(func_def)
                if func_auto_scope is False:
                    func_attrs[AUTO_SCOPE_ATTR] = False

                # External C++ kernel: @pl.function(external_source=...) stashed the
                # resolved path on the method object (the value is a runtime Path
                # expression, not an AST literal). Fold it into attrs so the parser
                # emits a header-only function and the backend compiles the .cpp.
                external_source = getattr(method_obj, "_pl_external_source", None)
                if external_source is not None:
                    func_attrs[EXTERNAL_SOURCE_ATTR] = external_source

                # HOST SubWorkers carry their pure-Python body inline in the IR
                # via an InlineStmt — no DSL parsing, no implicit `self` stripping
                # (`_capture_subworker_source` rejects `self` with a clear error).
                is_sub_worker = (
                    func_level is not None
                    and ir.level_to_linqu_level(func_level) >= 3
                    and func_role == ir.Role.SubWorker
                )

                # An abstract SubWorker (`...` body) is a runtime-bound callback:
                # carry an empty InlineStmt body and set requires_runtime_binding
                # so codegen emits a guard stub and the runtime enforces binding.
                requires_runtime_binding = False
                if is_sub_worker:
                    if _is_abstract_subworker_body(func_def):
                        # `_capture_subworker_source` still runs to reject `self`.
                        _capture_subworker_source(func_def)
                        inline_body = ""
                        requires_runtime_binding = True
                    else:
                        inline_body = _capture_subworker_source(func_def)
                    func_def_to_parse = func_def
                else:
                    inline_body = None
                    func_def_to_parse = _strip_self_parameter(func_def)

                method_start, method_end = method_boundaries[id(method.source)]
                method_comments = {
                    k: list(v) for k, v in pending_comments.items() if method_start <= k <= method_end
                }
                parser = ASTParser(
                    source_file,
                    source_lines,
                    line_offset,
                    col_offset,
                    global_vars=global_vars,
                    gvar_to_func=gvar_to_func,
                    strict_ssa=strict_ssa,
                    closure_vars=closure_vars,
                    buffer_name_meta=buffer_name_meta,
                    dyn_var_cache=dyn_var_cache,
                    pending_comments=method_comments,
                    alloc_window_buffer_names=alloc_window_buffer_names,
                    bind_memrefs=partial(bindings.bind_call, method, parse_method),
                    memref_symbols=method.symbols,
                    default_memref_scope=(
                        ir.MemRefScope.Group if method.group_launch else ir.MemRefScope.Local
                    ),
                )
                parser.function.jit_graph_rebinds = jit_graph_rebinds.get(method.source.name)

                try:
                    ir_func = parser.parse_function(
                        func_def_to_parse,
                        func_type=func_type,
                        func_level=func_level,
                        func_role=func_role,
                        func_attrs=func_attrs or None,
                        inline_body=inline_body,
                        requires_runtime_binding=requires_runtime_binding,
                        signature_only=signature_only,
                        prebound_memrefs=method.arguments,
                    )
                except SyntaxError as e:
                    raise ParserSyntaxError(
                        f"Failed to parse function '{func_def_to_parse.name}': {e.msg}",
                        span=parser.span_tracker.get_span(func_def_to_parse),
                        hint="Check for Python syntax errors in your function definition",
                    ) from e
                except ParserError:
                    raise
                except BUG_CLASS_EXCEPTIONS:
                    # Compiler bug, not a bad kernel - surface it with its type and trace intact.
                    raise
                except Exception as e:
                    raise ParserSyntaxError(
                        f"Failed to parse function '{func_def_to_parse.name}': {concise_error_message(e)}",
                        span=parser.span_tracker.get_span(func_def_to_parse),
                        hint="Check your function definition for errors",
                    ) from e

                ir_func = _bind_jit_submit_returns(ir_func, submit_return_arities.get(ir_func.name))
                gvar_to_func[global_vars[ir_func.name]] = ir_func
                if not signature_only:
                    pending_placements.extend(parser.bindings.pending_placements)

                    # Merge external functions discovered by the parser.
                    # The parser already validates against global_vars within each method,
                    # so here we only check for cross-method conflicts (different objects
                    # with the same name used in different methods).
                    for ext_name, ext_func in parser.external_funcs.items():
                        if ext_name in external_functions and external_functions[ext_name] is not ext_func:
                            raise ParserSyntaxError(
                                f"Conflicting external functions with name '{ext_name}'",
                                hint="External functions must have unique names; rename one of the functions",
                            )
                        external_functions[ext_name] = ext_func

            ordered = _order_function_defs_by_dependencies(func_defs, closure_vars)
            method_names = bindings.bind(ordered, parse_method, gvar_to_func)
            for caller_level, target, span, has_worker in pending_placements:
                validate_placement_callee(caller_level, gvar_to_func[target], span, has_worker=has_worker)

            # Combine internal and external functions
            all_functions = [gvar_to_func[global_vars[name]] for name in method_names]
            all_functions.extend(external_functions.values())

            # Create Program with class name and span. ``col_offset`` is the
            # class's indentation as a character count; Span columns are
            # 1-indexed, so a class at the left margin starts at column 1.
            program_span = ir.Span(source_file, starting_line, col_offset + 1)
            return ir.Program(all_functions, c.__name__, program_span)

        except ParserError as e:
            # Attach source lines if not already present
            _attach_source_lines_to_error(e, source_file, source_lines_raw, line_offset)
            raise

    # Support both @pl.program and @pl.program(strict_ssa=...)
    if cls is None:
        # Called with parameters: @pl.program(strict_ssa=...)
        return cast(ProgramDecorator, _decorator)
    else:
        # Called without parameters: @pl.program
        return _decorator(cls)


__all__ = ["function", "inline", "program", "InlineFunction"]
