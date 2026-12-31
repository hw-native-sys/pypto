# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Preparation and invocation of instrumented kernels — the trace driver.

The trace driver rewrites a kernel into a synthesized function with the original
signature. Keeping a real function preserves native ``return``, ``break``,
``continue``, nested definitions, lambdas, comprehensions, and closure lookup.

At call time, a fresh interpreter is injected through a private closure cell on
functions prepared by :func:`instrument`. Legacy code returned by
:func:`instrument_source` continues to receive the interpreter through its
generated global prefix.
Each invocation acquires a fresh Sema from a :data:`SemaFactory` when one is
supplied (a directly supplied mutable Sema is a one-shot low-level input).
The frame-entry prologue runs after the source docstring, and the interpreter is
closed **only on the success path**: an escaping exception skips every
normal finalization (interpreter close, Frame finish, staged construct close,
builder ``end_*``) — the caller drops that one-shot Sema and propagates the
original exception unchanged.
"""

import __future__

import ast
import functools
import inspect
import sys
import types
from typing import Any, Generic, TypeVar, cast

from .interface import NullSema, Sema, SemaFactory
from .interpreter import Interpreter
from .rewriter import RewriteError, _parse_function_source, emit_kernel

V = TypeVar("V")

# The default Sema source, typed at the Any domain so it can default a
# generic parameter (``NullSema`` is stateless and safely shared).
_NULL_SEMA: Sema[Any] = NullSema()


def _abort_preserving(sema: Sema[V]) -> None:
    """Abort the one-shot Sema without disturbing the escaping exception.

    The driver's contract (module docstring) is that the original exception
    propagates unchanged, so a failing ``abort`` is swallowed: the Sema is
    discarded either way, and the escaping exception is the user's diagnosis.
    """
    try:
        sema.abort()
    except BaseException:  # noqa: BLE001 - cleanup must not replace the original exception
        # ``BaseException``, not ``Exception``: the driver's failure paths
        # catch ``BaseException`` and promise the original propagates
        # unchanged, so even a ``KeyboardInterrupt``/``SystemExit`` raised
        # by ``abort`` is swallowed — the Sema is discarded either way.
        pass


def _acquire_sema(source: Sema[V] | SemaFactory[V]) -> Sema[V]:
    """Resolve a Sema source: a factory yields a fresh Sema per call.

    A factory is a plain callable (or class) without an *instance* Sema
    surface; a Sema instance (e.g. the stateless ``NullSema`` or a one-shot
    language Sema driven directly) is used as-is.
    """
    if callable(source) and (isinstance(source, type) or not hasattr(source, "begin_frame")):
        return cast(SemaFactory[V], source)()
    return cast(Sema[V], source)


class InstrumentedFunction(Generic[V]):
    """Callable wrapper around a synthesized instrumented kernel.

    Each call acquires a Sema (fresh per call for a factory), creates a fresh
    :class:`Interpreter` over it, and injects the interpreter into per-call
    globals under the generated event prefix. The wrapper preserves the
    kernel's callable metadata and signature.
    """

    def __init__(
        self,
        fn: types.FunctionType,
        prefix: str,
        sema: Sema[Any] | SemaFactory[Any] = _NULL_SEMA,
        globals_source: dict[str, object] | None = None,
    ):
        self.fn = fn
        self.prefix = prefix
        self._sema_source = sema
        # Keep the defining module mapping live so names installed after
        # decoration remain visible to each invocation. ``instrument`` still
        # stores a detached copy on ``fn`` for metadata and legacy callers.
        self._globals_source = globals_source
        # surface the kernel's metadata (class attributes would shadow
        # __getattr__ delegation)
        self.__doc__ = fn.__doc__
        self.__name__ = fn.__name__
        if fn.__annotations__:
            self.__annotations__ = fn.__annotations__
        # ``inspect.signature``/``unwrap`` follow ``__wrapped__``: without it
        # the class's own ``__call__(*args, **kwargs)`` would mask the
        # kernel's parameter list and falsify the signature-preservation
        # claim above.
        self.__wrapped__ = fn

    def __get__(
        self, instance: object, owner: type | None = None
    ) -> "InstrumentedFunction[V] | types.MethodType":
        """Bind a decorated method while retaining the instrumented call path."""
        if instance is None:
            return self
        # Bind the wrapper, not fn: each method invocation must still acquire
        # its Sema and inject a fresh interpreter through __call__.
        return types.MethodType(self, instance)

    def __call__(self, /, *args: Any, **kwargs: Any) -> Any:
        sema = _acquire_sema(self._sema_source)
        rt = Interpreter(sema, source_file=self.fn.__code__.co_filename)
        if self.prefix in self.fn.__code__.co_freevars:
            # The function path binds the generated prefix as a free variable.
            # Rebuild only the closure tuple so the original module globals are
            # shared for recursion, forward references and global writes.
            cells = dict(zip(self.fn.__code__.co_freevars, self.fn.__closure__ or ()))
            cells[self.prefix] = types.CellType(rt)
            closure = tuple(cells[name] for name in self.fn.__code__.co_freevars)
            # Keep preparation-time bindings stable while filling names that appeared later.
            globals_ = {**self.fn.__globals__, **(self._globals_source or {})}
        else:
            # Preserve the instrument_source compatibility path, whose callers
            # materialize a plain function from a code object and expect the
            # wrapper to provide its generated global prefix.
            # Keep preparation-time bindings stable while filling names that appeared later.
            globals_ = {**self.fn.__globals__, **(self._globals_source or {})}
            globals_[self.prefix] = rt
            closure = self.fn.__closure__
        fn = types.FunctionType(
            self.fn.__code__,
            globals_,
            name=self.fn.__name__,
            argdefs=self.fn.__defaults__,
            closure=closure,
        )
        fn.__kwdefaults__ = self.fn.__kwdefaults__
        try:
            value = fn(*args, **kwargs)
        except BaseException:
            # Finalization is success-path-only (the module docstring owns
            # the contract). Python has already unwound every entered
            # `with` through its own cm protocol; the one-shot Sema dies
            # with this call — but its span pin must not outlive it.
            _abort_preserving(sema)
            raise
        try:
            rt.close()
        except BaseException:
            # The success-path finalization itself failed: the trace is
            # partial, so the same abort discipline applies (an unfinished
            # Frame would otherwise leak its Sema's span pin).
            _abort_preserving(sema)
            raise
        return value

    def __getattr__(self, name: str) -> Any:
        # surface the kernel's metadata (__doc__, __name__, __annotations__)
        return getattr(self.fn, name)


def _function_code(module_code: types.CodeType, name: str) -> types.CodeType:
    """Find a named function code object inside compiled module constants.

    Accepted input: a compiled module containing ``def kernel(...): ...``;
    output: the nested ``kernel`` code object.
    """
    stack = [module_code]
    while stack:
        code = stack.pop()
        for const in code.co_consts:
            if isinstance(const, types.CodeType):
                if const.co_name == name:
                    return const
                stack.append(const)
    raise RewriteError(f"compiled module has no function {name!r}")


# Both preparation caches retain code only, with independent LRU lifetimes.
# Keep the existing function-body budget for source compilation as well, so
# generated kernels cannot retain every source string and code object forever.
_PREPARATION_CACHE_SIZE = 1024


@functools.lru_cache(maxsize=_PREPARATION_CACHE_SIZE)
def _prepared_body(
    _code_identity: int, code: types.CodeType, name: str, runtime_freevar: bool
) -> tuple[types.CodeType, str]:
    """The rewritten code and event prefix for one kernel body, memoized.

    Everything here is a pure function of the kernel's source: the line
    fetch (``inspect.getsourcelines`` re-tokenizes the source block on
    every call — the dominant per-call cost once ``_compile_instrumented``
    hits its cache), and the (itself source-keyed) rewrite
    compilation. The per-call parts of ``instrument`` — the globals
    snapshot, the closure alignment, and the ``FunctionType`` build — stay
    out so each re-trace observes the module state at its own call time.

    The identity component matters: distinct code objects can compare equal
    even when compiled from different files. Retaining the code object in this
    bounded cache prevents identity reuse while its entry exists. Entries never
    cross an exec boundary or retain the kernel, its globals, or its module.
    """
    source_lines, source_start = inspect.getsourcelines(code)
    source = "".join(source_lines)
    source_file = inspect.getsourcefile(code) or f"<collector:{getattr(code, 'co_qualname', code.co_name)}>"
    return _compile_instrumented(
        source,
        name,
        source_file,
        source_start,
        freevars=code.co_freevars,
        future_annotations=bool(code.co_flags & __future__.annotations.compiler_flag),
        runtime_freevar=runtime_freevar,
    )


@functools.lru_cache(maxsize=_PREPARATION_CACHE_SIZE)
def _compile_instrumented(
    source: str,
    name: str,
    source_file: str,
    source_start: int,
    *,
    freevars: tuple[str, ...] = (),
    future_annotations: bool = False,
    runtime_freevar: bool = False,
) -> tuple[types.CodeType, str]:
    """Rewrite and compile one function definition from original source text.

    ``source_start`` anchors the emitted spans: the rewritten definition is
    shifted back to its original file position. Returns the function's code
    object and the generated event prefix. The cache identity includes every
    source, location, closure-layout, and future-annotation input; runtime
    globals, defaults, closure cells, and Sema instances are never retained.
    Eviction here does not invalidate code still held by ``_prepared_body``
    or an already instrumented function.
    """
    emitted, prefix = emit_kernel(
        source,
        name,
        freevars,
        future_annotations,
        source_start - 1,
        runtime_freevar=runtime_freevar,
    )
    emitted_tree = ast.parse(emitted)
    original_tree = _parse_function_source(source)
    original_fn = next(
        node
        for node in ast.walk(original_tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
    )
    emitted_name = f"__collector_body_{prefix}" if runtime_freevar else name
    emitted_fn = next(
        node
        for node in ast.walk(emitted_tree)
        if isinstance(node, ast.FunctionDef) and node.name == emitted_name
    )
    # Only the kernel has an original source anchor. Shifting the synthetic
    # closure environment too can give its earlier bindings negative locations
    # when the kernel appears near the start of the file. The scaffold is never
    # executed; keep its valid generated locations and rebase the kernel subtree.
    ast.increment_lineno(emitted_fn, source_start + original_fn.lineno - emitted_fn.lineno - 1)
    # Compile with the kernel's annotation flag only. Do not inherit this
    # module's future flags, which would change annotation evaluation.
    module_code = compile(
        emitted_tree,
        source_file,
        "exec",
        flags=__future__.annotations.compiler_flag if future_annotations else 0,
        dont_inherit=True,
    )
    return _function_code(module_code, emitted_name), prefix


def instrument(
    kernel: types.FunctionType, sema: Sema[Any] | SemaFactory[Any] = _NULL_SEMA
) -> InstrumentedFunction[Any]:
    """Compile a kernel through the source rewriter and bind its Sema source.

    Instrumentation is performed when this function is called. ``sema`` is
    either a Sema instance (reused across invocations — one-shot for a
    mutable language Sema) or a zero-argument factory yielding a fresh
    Sema per invocation; the default ``NullSema`` provides host
    execution.
    """
    # Source lookup must use the definition name carried by the code object.
    # Decorators such as ``functools.wraps`` copy the wrapped function's public
    # ``__name__`` onto the wrapper while its source definition remains named
    # ``wrapper`` (``co_name``). Keep the public name for metadata below, but
    # compile the actual source definition.
    # Keep the generated runtime name global so the synthesized function keeps
    # the original closure layout.  ``InstrumentedFunction.__call__`` supplies
    # a private globals mapping for each invocation, which isolates the
    # interpreter without adding a synthetic ``rt`` free variable to the
    # public function code object.
    fn_code, prefix = _prepared_body(id(kernel.__code__), kernel.__code__, kernel.__code__.co_name, False)

    # The rewritten body can drop annotation-only free variables. Align the
    # remaining closure cells by name rather than tuple position, and reject
    # any newly referenced name that was not present in the original.
    orig_freevars = kernel.__code__.co_freevars
    if not set(fn_code.co_freevars) <= set(orig_freevars):
        raise RewriteError(
            f"instrumented {kernel.__name__!r} references free variables "
            f"({fn_code.co_freevars}) not present in the original ({orig_freevars})"
        )

    globals_ = dict(kernel.__globals__)
    closure = None
    if fn_code.co_freevars:
        # ``co_freevars`` implies a closure, but the type checker cannot infer
        # that relationship from FunctionType metadata.
        cell_by_name = dict(zip(orig_freevars, kernel.__closure__ or ()))
        closure = tuple(cell_by_name[name] for name in fn_code.co_freevars)
    fn = types.FunctionType(
        fn_code,
        globals_,
        name=kernel.__name__,
        argdefs=kernel.__defaults__,
        closure=closure,
    )
    fn.__qualname__ = kernel.__qualname__
    fn.__module__ = kernel.__module__
    fn.__kwdefaults__ = kernel.__kwdefaults__
    fn.__annotations__ = kernel.__annotations__  # FunctionType does not copy annotations
    # FunctionType also drops PEP 695 metadata. Preserve the original objects
    # referenced by annotations, without retaining them in the code-only caches.
    # Older Python versions do not expose this attribute.
    if sys.version_info >= (3, 12):
        fn.__type_params__ = kernel.__type_params__
    return InstrumentedFunction(fn, prefix, sema, kernel.__globals__)


def instrument_source(
    source: str,
    name: str,
    filename: str = "generated.py",
) -> tuple[types.CodeType, str]:
    """Rewrite and compile a named function definition from source text.

    The string-backed preparation entry: text has no closure, defaults, or
    identity, so the caller owns the execution environment when it
    materializes the compiled code. The definition is compiled without the
    ``annotations`` future flag — generated bodies carry value annotations
    or none, never PEP 563 strings.
    """
    # Use the same explicit defaults as _prepared_body: lru_cache distinguishes
    # omitted keyword arguments from explicitly supplied default values.
    return _compile_instrumented(
        source,
        name,
        filename,
        1,
        freevars=(),
        future_annotations=False,
        runtime_freevar=False,
    )


__all__ = ["InstrumentedFunction", "instrument", "instrument_source"]
