# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tensor operations for PyPTO Language DSL.

This module provides type-safe wrappers around pypto.ir.op.tensor operations
that accept and return Tensor types instead of raw Expr/Call objects.
"""

import warnings
from collections.abc import Sequence
from typing import Any, TypeVar, overload

__all__ = [
    "create",
    "no_dep",
    "dump_tag",
    "set_cache_policy",
    "read",
    "write",
    "dim",
    "slice",
    "fillpad",
    "fillpad_expand",
    "full",
    "ci",
    "arange",
    "random",
    "matmul",
    "dequant",
    "quant",
    "quant_mx",
    "matmul_mx",
    "matmul_acc",
    "mul",
    "muls",
    "add",
    "adds",
    "sub",
    "subs",
    "div",
    "divs",
    "part_add",
    "part_mul",
    "part_max",
    "part_min",
    "fmod",
    "fmods",
    "maximum",
    "minimum",
    "cmp",
    "and_",
    "ands",
    "or_",
    "ors",
    "xor",
    "xors",
    "not_",
    "shl",
    "shls",
    "shr",
    "shrs",
    "row_max",
    "row_sum",
    "row_min",
    "row_prod",
    "col_sum",
    "col_max",
    "col_min",
    "col_prod",
    "row_argmax",
    "row_argmin",
    "col_argmax",
    "col_argmin",
    "row_expand",
    "row_expand_mul",
    "row_expand_div",
    "row_expand_add",
    "row_expand_sub",
    "row_expand_max",
    "row_expand_min",
    "row_expand_expdif",
    "col_expand_mul",
    "col_expand",
    "col_expand_div",
    "col_expand_sub",
    "col_expand_add",
    "col_expand_max",
    "col_expand_min",
    "col_expand_expdif",
    "expands",
    "expand_clone",
    "exp",
    "log",
    "sin",
    "cos",
    "neg",
    "abs",
    "recip",
    "sqrt",
    "rsqrt",
    "cast",
    "assemble",
    "concat",
    "reshape",
    "reinterpret_view",
    "transpose",
    "view",
    "scatter_update",
    "set_validshape",
    "sort32",
    "mrgsort",
    "gather",
    "gather_mask",
    "gather_compare",
    "paged_gather",
    "create_l1",
    "gather_row",
    "scatter",
    "alloc",
    "get_block_idx",
    "get_subblock_idx",
    "get_block_num",
]

from pypto.ir.op import tensor_ops as _ir_ops
from pypto.ir.utils import (
    _get_span_or_capture,
    _normalize_expr,
    _normalize_scalar_operand,
    caller_warning_stacklevel,
    has_partial_valid_region,
)
from pypto.pypto_core import DataType
from pypto.pypto_core import ir as _ir_core
from pypto.pypto_core.ir import AtomicType, CachePolicy, Expr, MemorySpace, PadValue, TensorLayout

from ..typing import BoolLike, IntLike, Ptr, Scalar, Tensor, Tile, predicate_to_expr
from ._utils import _normalize_intlike, _tile_read_cache_policy

# Bound TypeVar lets slice / assemble propagate the caller's concrete tensor
# class (Tensor or its DistributedTensor subclass) through to the return type.
# Runtime polymorphism comes from ``tensor.__class__(expr=call_expr)``; no
# DistributedTensor import is needed here.
_TensorT = TypeVar("_TensorT", bound=Tensor)

# The scalar half of an rhs operand. Bound (not constrained) so ``_unwrap_rhs`` hands
# an integer-only caller back ``int | Expr`` rather than widening it to include float.
_RhsT = TypeVar("_RhsT", bound=int | float | Expr)


def _unwrap_rhs(rhs: "_RhsT | Tensor | Scalar") -> "_RhsT | Expr":
    """Unwrap rhs operands into the IR-layer representation.

    Generic in the scalar half so integer-only callers keep their narrower type:
    the bitwise / shift wrappers pass ``int | Tensor | Scalar`` and get back
    ``int | Expr``, which is what ``pypto.ir.op.tensor_ops`` declares for them, so
    a float mask or shift count is a type error at the call site rather than a
    runtime rejection from type deduction.
    """
    if isinstance(rhs, (Tensor, Scalar)):
        return rhs.unwrap()
    return rhs


def create(
    shape: Sequence[IntLike],
    dtype: DataType,
    layout: TensorLayout = TensorLayout.ND,
    manual_dep: bool = False,
    init_value: int | float | None = None,
) -> Tensor:
    """Create a new tensor with specified shape and dtype.

    Args:
        shape: List of dimension sizes (int or Expr)
        dtype: Data type of tensor elements
        layout: Tensor layout (default: ND)
        init_value: **Removed.** Passing anything but ``None`` raises
            ``ValueError``. The runtime dropped its create-info fill, so a
            runtime-allocated buffer can no longer be pre-filled from
            orchestration. Seed it with a kernel — ``pl.full`` materializes a
            constant tensor, or write the buffer from your own kernel — and
            order every reader after that kernel with an explicit dependency.
        manual_dep: Opt this tensor out of OverlapMap auto-dep tracking for
            its **entire lifetime**. When True, every task that reads or
            writes this tensor skips OverlapMap lookup and insert, so the
            runtime neither makes the task wait on prior writers nor
            registers it as a producer for later readers. Creator retention
            (the original ``tensor.create``'s owner_task_id) still applies.

            This is the **tensor-lifetime** granularity of opting out of
            auto-dep tracking. The other two granularities, both orthogonal
            to this one, are:

              * ``with pl.manual_scope():`` — scope-wide opt-out.
              * ``pl.no_dep(t)`` at a kernel-call arg position — single-task
                opt-out for one arg.

            All three opt-outs compose with the orthogonal **explicit edges**
            mechanism (``pl.submit(..., deps=[...])`` / ``pl.at(..., deps=)``):
            the final task fanin is *auto-tracked deps* ∪ *explicit deps*,
            so you can use ``manual_dep=True`` to silence auto-tracking on
            a scratch buffer while still pinning its ordering with a
            ``deps=[tid]`` on the consumer.

            Internally also used by ``InjectGMPipeBuffer`` to mark the
            ring-buffer slots it synthesises.

    Returns:
        Tensor wrapping the create operation
    """
    call_expr = _ir_ops.create(
        _normalize_intlike(shape), dtype, layout, manual_dep=manual_dep, init_value=init_value
    )
    return Tensor(expr=call_expr)


def no_dep(tensor: Tensor) -> Tensor:
    """Mark a kernel-call argument as no-dependency (caller-site override).

    This is a parser-recognized marker — at runtime it returns the wrapped
    tensor unchanged. The parser detects ``pl.no_dep(t)`` at kernel call
    arg positions and threads the per-arg ``ArgDirection.NoDep`` override
    into the IR Call's attrs. ``DeriveCallDirections`` then overwrites the
    auto-derived direction at that slot to NoDep.

    Effect at runtime: the simpler runtime skips both the OverlapMap
    dependency lookup *and* the producer insert for this argument. The
    marker is legal regardless of whether the callee declares the param
    as ``In`` (read) or ``Out`` / ``InOut`` (write): the caller is
    asserting out-of-band that there is no RaW / WaW / WaR conflict on
    the slot — for example, paged-attention writes whose target offset
    is data-dependent (so the compiler cannot prove disjointness) but
    are guaranteed disjoint by the runtime allocation protocol.

    Only valid as a direct argument to a kernel call::

        # Read-side override: shared_input is read-only at the callee, but
        # auto-dep would otherwise serialise sibling fan-out reads.
        result = self.my_kernel(pl.no_dep(shared_input), output)

        # Write-side override: the callee writes into k_cache via
        # ``pl.assemble`` at a data-dependent offset; the user knows the
        # offsets are disjoint across the parallel fan-out.
        self.rope_kv_cache(q_proj, pl.no_dep(k_cache), pl.no_dep(v_cache))

    Outside a kernel call argument list it is a no-op (returns ``tensor``
    unchanged); the parser only injects the override at recognized call
    sites.

    Args:
        tensor: The tensor to pass through. Must be a ``Tensor`` value.

    Returns:
        The tensor unchanged. The marker is consumed at parse time.
    """
    return tensor


def dump_tag(tensor: Tensor) -> Tensor:
    """Mark a tensor for selective dump within the enclosing orchestration.

    Declarative per-tensor dump marker (simpler#844 selective tensor dump).
    Writing ``pl.dump_tag(q)`` as a standalone statement records ``q`` so that
    every *subsequent* kernel dispatch consuming that exact value gets ``q``
    merged into the dispatch's ``dump_vars`` — whether that dispatch lowers to
    a plain ``ir.Call`` (the typical ``@pl.jit`` / tensor-op path) or an
    ``ir.Submit``. The runtime then marks those ``Arg`` slots via
    ``Arg::dump(...)``.

    This is the declarative counterpart to the explicit ``dumps=[...]`` kwarg
    on ``pl.submit(...)`` / ``pl.at(...)`` — both feed the same ``dump_vars``
    set (mirroring how a scope's auto-inferred and explicit ``deps=`` edges
    both feed ``manual_dep_edges``). Use ``dumps=`` when you want to list the
    targets explicitly at a single task launch; use ``pl.dump_tag`` when one
    declaration should stick across every subsequent consumer.

    Use this to keep tensor dump viable on large workloads (e.g.
    paged-attention 64bat/8192ctx) where full dump (``enable_dump_args=3``)
    saturates the host-side dump collector (~42 MB/s drain rate) by dumping
    every binding, eventually triggering a STARS op-timeout kill on the AICPU
    side. Run partial dump (``enable_dump_args=1``) and tag only the tensors
    of interest, so the runtime filters out large bindings (1 GB kv-cache,
    output buffers, etc.) from the collector queue.

    Semantics:

    * Forward-sticky over the orch scope — one ``pl.dump_tag(q)`` statement
      affects all *subsequent* kernel calls in the same orch that consume the
      tagged value. Tracked by **Var identity**, never by name: reassigning
      ``q`` (e.g. ``q = self.foo(q)``) produces a new value that the prior
      tag does **not** cover — re-tag it if needed.
    * Partial dump (1/partial) captures tagged tensors. Hybrid dump (2/hybrid)
      also records metadata for every task argument. Full dump (3/full) captures all
      task inputs and outputs.
    * Consumed at parse time — recorded into the consuming dispatch's
      ``dump_vars`` and emits no IR statement of its own.

    Valid as a standalone statement inside an Orchestration function or an
    Inline helper (``@pl.jit.inline`` / ``FunctionType.Inline``) that the
    orchestration inlines. The parser rejects ``pl.dump_tag`` written in any
    other function type (AIV / AIC / Mix kernel bodies) with a clear error::

        @pl.function(type=pl.FunctionType.Orchestration)
        def orch(self, q: pl.Tensor[...], k_cache: pl.Tensor[...], out: pl.Out[...]):
            pl.dump_tag(q)           # mark q for selective dump
            pl.dump_tag(out)         # mark out for selective dump
            s = self.qk_matmul(q, k_cache, scratch)  # q is dumped here
            out = self.pv_matmul(s, k_cache, out)    # out is dumped here

    For a single task launch, list the targets explicitly with the
    ``dumps=[...]`` kwarg: ``out, tid = pl.submit(self.qk_matmul, q, k_cache,
    scratch, dumps=[q])`` or ``with pl.at(..., dumps=[q]) as tid:``.

    Inside an Inline helper, the recorded ``dump_vars`` ride on the inline
    body's kernel calls; the ``InlineFunctions`` pass splices those calls into
    the caller and the mutator substitutes the caller's arg for each inline
    parameter, so tags on both inline parameters and inline body-local
    ``pl.create_tensor(...)`` results take effect at the inlined call sites.
    No tag migration is needed; multi-level inlining works at the pass's
    fixpoint.

    Limitations (MVP):

    A tag fires only when the tagged Var reaches a kernel dispatch as a
    **static, whole-tensor Arg**. Values that never reach such an Arg are
    silently not dumped:

    * Dynamic-offset reads — a value read only through a data-dependent
      offset (``q_flat[runtime_row : runtime_row + N, ...]``) lowers to a
      gather / dynamic-address load, not a whole-tensor Arg, so the tag does
      not attach. Stage it through a buffer read with static, compile-time
      tiled offsets and tag that buffer.
    * Orch-level ``pl.assemble`` buffers — ``y = pl.assemble(y, tile, off)``
      lowers to a pure name-alias and emits no kernel dispatch, so there is
      no Arg to mark. Use a static in-place slice store ``y[off_slice] =
      tile`` and tag ``y``, or dump the producer kernels' output Args.
    * Orch-tier scalar reads — a tensor consumed only by orchestration-level
      ``pl.read(...)`` (e.g. block tables read to compute offsets) never
      enters a device kernel as a Tensor Arg; the MVP runtime path covers
      per-task device Args only.
    * Distributed L3+ programs: only chip-level orchestration tasks honour
      the tag; HOST-tier Python SubWorker tensors are not covered by the
      runtime's selective dump path.

    Args:
        tensor: The tensor to mark. Must be a ``Tensor`` value bound in
            the enclosing orchestration's scope.

    Returns:
        The tensor unchanged. The marker is consumed at parse time.
    """
    return tensor


def set_cache_policy(tensor: Tensor, policy: CachePolicy) -> None:
    """Declare the GM cache-access policy for every read of ``tensor`` in this scope.

    The scope-level surface of the cache policy, for tensor programming — where
    the GM reads are implicit and there is no ``pl.load`` call to annotate. The
    per-access counterpart is the ``cache=`` kwarg on
    [`pl.load`][pypto.language.tile.load], which names one read instead of all
    of them. ``pl.slice`` deliberately takes no ``cache=``: a slice computes an
    address descriptor, it moves no data.

    Write it as a **standalone statement directly inside** a ``pl.at(...)`` /
    ``pl.spmd(...)`` scope body. Anywhere else — nested in an ``if`` / ``for``
    inside the scope, or outside a scope altogether — the parser rejects it,
    because the declaration attaches to the scope, and a conditionally-executed
    declaration would be a promise the compiler cannot check.

    Semantics:

    * **A contract, not a hint.** ``CachePolicy.BYPASS`` asserts two things
      about ``tensor``: that the kernel streams it with no reuse worth caching,
      and that **nothing writes those bytes while the kernel runs**. Mixing a
      cached write and a bypassing read of the same bytes is a coherency bug
      the compiler cannot detect, so coherency is the author's contract. This
      is why the policy is never a default and never inferred. All non-allocating
      scope policies (BYPASS and every NOT_ALLOC_* mode) require a read-only
      tensor; declaring one on a tensor the scope writes is rejected at outlining.
    * **Tracked by Var identity, never by name.** The declaration names the
      binding live at the scope and follows compiler-recognized aliases.
      Rebinding the name to different GM storage loses the declaration; handles
      returned by ``pl.store`` or ``pl.assemble`` retain the scope read policy
      when they preserve the declared destination's storage. The declaration
      does not configure stores.
    * **Consumed at parse time.** It emits no IR statement of its own: the
      parser records it on the enclosing scope, the scope outliner resolves it
      to the outlined kernel's parameters, and ``ConvertTensorToTileOps`` turns
      it into a ``cache`` kwarg on each ``tile.load`` that reads a declared
      parameter.
    * **Explicit wins.** An explicit ``pl.load(..., cache=...)`` overrides the
      scope declaration for that one access, in both directions — so
      ``cache=pl.CachePolicy.DEFAULT`` opts a single read back into the cache
      inside a bypassing scope.

    Requires PTOAS >= v0.77. **On A2/A3** a declared read compiles to a
    ``cache_policy`` attribute on ``pto.tload`` plus the device's no-cache alias
    offset, which the assembler adds to that one load's source address; the
    offset comes from the driver through the dispatch payload, and a device that
    reports no alias reports zero, leaving the read ordinary and correct.
    For new A5 code, use ``CachePolicy.NORMAL_*`` or
    ``CachePolicy.NOT_ALLOC_*`` to select an ISA mode, for example
    ``CachePolicy.NOT_ALLOC_KEEP`` for a non-allocating read. Existing
    ``CachePolicy.BYPASS`` reads retain their A5 NotAllocKeep lowering for
    compatibility.
    BYPASS remains load-only. Explicit A5 policies are unsupported in binary
    VPTO compilation units and are rejected before assembly.
    ``CachePolicy.DEFAULT`` emits nothing, so a read that declares no policy
    generates exactly the code it did before.

    Args:
        tensor: The tensor whose reads the policy applies to. Must be a
            ``Tensor`` value bound outside the scope and read inside it.
        policy: ``CachePolicy.DEFAULT/BYPASS`` on A2/A3, or one of the six
            A5-specific ``CachePolicy`` modes on A5. The same enum is used
            on both targets. Scope policies configure reads only.

    Returns:
        Nothing. The marker is consumed at parse time and produces no value.

    Example:
        >>> with pl.at(level=pl.Level.CORE_GROUP, name_hint="mm"):
        ...     pl.set_cache_policy(b, pl.CachePolicy.BYPASS)
        ...     c = pl.matmul(a, b, out_dtype=pl.FP32)
        ...     out = pl.assemble(out, c, [0, 0])
    """


def _scalar_cache_policy(cache: CachePolicy | None) -> int | None:
    if cache is None:
        return None
    if type(cache) is not CachePolicy:
        raise TypeError("Scalar tensor access cache must be a CachePolicy")
    return int(cache)


def read(tensor: Tensor, indices: IntLike | Sequence[IntLike], *, cache: CachePolicy | None = None) -> Scalar:
    """Read a scalar value from a tensor at given indices.

    Args:
        tensor: Input tensor
        indices: A single index expression (for 1-D flat access) or a list of
            index expressions (one per tensor dimension)
        cache: On A5, CachePolicy.DCACHE_BYPASS bypasses the scalar DCache.
            DEFAULT uses the ordinary scalar memory instruction.

    Returns:
        Scalar wrapping the read operation
    """
    tensor_expr = tensor.unwrap()
    # Allow a bare IntLike as a flat 1-D index for backwards compatibility
    indices_seq: Sequence[IntLike] = [indices] if not isinstance(indices, Sequence) else indices
    call_expr = _ir_ops.read(tensor_expr, _normalize_intlike(indices_seq), cache=_scalar_cache_policy(cache))
    return Scalar(expr=call_expr)


def write(
    tensor: Tensor, indices: IntLike | Sequence[IntLike], value: IntLike, *, cache: CachePolicy | None = None
) -> Expr:
    """Write a scalar value into a tensor at given indices.

    Args:
        tensor: Destination tensor
        indices: A single index expression (for 1-D flat access) or a list of
            index expressions (one per tensor dimension)
        cache: On A5, CachePolicy.DCACHE_BYPASS bypasses the scalar DCache.
            DEFAULT uses the ordinary scalar memory instruction.
        value: Scalar value to write (DSL Scalar or raw Expr)

    Returns:
        The underlying ``tensor.write`` call expression. Direct callers
        typically ignore it; the DSL parser surfaces it as an ``EvalStmt``.
    """
    # Allow a bare IntLike as a flat 1-D index for backwards compatibility
    indices_seq: Sequence[IntLike] = [indices] if not isinstance(indices, Sequence) else indices
    value_expr = value.unwrap() if isinstance(value, Scalar) else value
    if isinstance(value_expr, int) or (
        isinstance(value_expr, _ir_core.ConstInt) and value_expr.dtype == DataType.INDEX
    ):
        value_expr = _normalize_scalar_operand(tensor.unwrap(), value_expr, _get_span_or_capture())
    return _ir_ops.write(
        tensor.unwrap(), _normalize_intlike(indices_seq), value_expr, cache=_scalar_cache_policy(cache)
    )


def dim(tensor: Tensor, axis: int | _ir_core.ConstInt) -> Scalar:
    """Extract a shape dimension from a tensor as a scalar value.

    Args:
        tensor: Input tensor
        axis: Dimension index (supports negative indexing). Accepts either
            a Python ``int`` or a ``ConstInt`` (parser-shape).

    Returns:
        Scalar wrapping the dim operation (INT64)
    """
    if isinstance(axis, _ir_core.ConstInt):
        axis = int(axis.value)
    tensor_expr = tensor.unwrap()
    call_expr = _ir_ops.dim(tensor_expr, axis)
    return Scalar(expr=call_expr)


def slice(
    tensor: _TensorT,
    shape: Sequence[IntLike],
    offset: Sequence[IntLike],
    valid_shape: Sequence[IntLike] | None = None,
    drop_dims: Sequence[int | Expr] | None = None,
    pad_value: PadValue | int | float | None = None,
    clamp: bool = False,
) -> _TensorT:
    """Create a slice of a tensor with new shape and optional valid shape.

    The slice is never valid where the source is not: the source's valid region,
    shifted by ``offset`` and cut to the window, bounds the result.

    Args:
        tensor: Input tensor
        shape: New shape dimensions. Always full-rank — a scalar-indexed axis
            contributes a unit dim here and is listed in ``drop_dims``.
        offset: Offset dimensions for the slice
        valid_shape: Valid shape dimensions. When omitted, the source's validity
            under the window is used. Narrows the result; cannot widen it.
        drop_dims: Optional axes to erase from the result type (numpy-style rank
            reduction). Each listed axis must be a static unit dim of ``shape``
            and must still be fully valid after the intersection above.
            ``None`` / ``[]`` drops nothing (fully backward compatible).
        pad_value: Optional padding mode for out-of-valid-shape elements.
            ``None`` means the source's padding mode carries through.
            Accepts ``PadValue.zero`` / ``PadValue.max`` / ``PadValue.min``, or
            the literal sugars ``0``, ``math.inf``, ``-math.inf`` (same
            spelling as [`tensor.fillpad`][pypto.language.tensor.fillpad]). Only meaningful when the
            *effective* valid region is smaller than ``shape`` — which an explicit
            ``valid_shape``, a partially-valid source, or ``clamp=True`` can each
            bring about.
        clamp: Sanction a window that runs off the end of the source. By default
            a slice asserts ``offset + shape`` stays inside the source and is
            rejected when that provably fails; ``clamp=True`` lets the window
            overhang and cuts the valid region back to the source edge. Use it
            for a fixed-width tail read whose overhang is never addressed.

    Returns:
        Tensor wrapping the slice operation
    """
    # pad_value paints whatever falls outside the *effective* valid region, which
    # an explicit valid_shape is only one way to narrow: a partially-valid source
    # narrows it on its own, and clamp=True cuts it back to the source edge. Warn
    # only when none of those can apply, so the guidance does not contradict the
    # very options the caller is using.
    if (
        pad_value is not None
        and pad_value is not PadValue.null
        and valid_shape is None
        and not clamp
        and not has_partial_valid_region(tensor.unwrap())
    ):
        warnings.warn(
            f"tensor.slice received pad_value={pad_value!r} but no valid_shape, "
            f"clamp, or partially-valid source. "
            f"pad_value has no effect unless the valid region is smaller than shape. "
            f"If you intend to narrow the valid region later via "
            f"tensor.set_validshape, you can ignore this warning; otherwise "
            f"pass valid_shape=... to tensor.slice.",
            # Not a literal 2: pl.slice forwards here, and a fixed level would
            # name the dispatcher and collapse every call site's warning.
            stacklevel=caller_warning_stacklevel(),
        )

    tensor_expr = tensor.unwrap()
    normalized_valid_shape = None if valid_shape is None else _normalize_intlike(valid_shape)
    call_expr = _ir_ops.slice(
        tensor_expr,
        _normalize_intlike(shape),
        _normalize_intlike(offset),
        normalized_valid_shape,
        drop_dims,
        pad_value=pad_value,
        clamp=clamp,
    )
    return tensor.__class__(expr=call_expr)


def fillpad(tensor: Tensor, pad_value: PadValue | int | float = PadValue.zero) -> Tensor:
    """Fill invalid tensor view elements with the specified padding value.

    Args:
        tensor: Input tensor
        pad_value: ``PadValue`` enum (``zero`` / ``max`` / ``min``), or one of
            the literal sugars ``0``, ``math.inf``, ``-math.inf``. Default is
            ``PadValue.zero``. Other values raise — the hardware only supports
            the three padding modes.

    Returns:
        Tensor wrapping the fillpad operation
    """
    call_expr = _ir_ops.fillpad(tensor.unwrap(), pad_value=pad_value)
    return Tensor(expr=call_expr)


def fillpad_expand(
    tensor: Tensor, shape: Sequence[IntLike], pad_value: PadValue | int | float = PadValue.zero
) -> Tensor:
    """Copy a smaller source tensor into a larger destination tensor, padding the rest.

    Unlike [`fillpad`][pypto.language.tensor.fillpad] (which keeps the same shape and only fills the invalid
    view region), the destination ``shape`` may be larger than the source in
    either dimension. The source's valid region is copied into the top-left of
    the destination and every other element is filled with ``pad_value``.

    Args:
        tensor: Source tensor
        shape: Destination shape; each dimension must be >= the source dimension
        pad_value: ``PadValue`` enum (``zero`` / ``max`` / ``min``), or one of
            the literal sugars ``0``, ``math.inf``, ``-math.inf``. Default is
            ``PadValue.zero``. Other values raise — the hardware only supports
            the three padding modes.

    Returns:
        Tensor wrapping the fillpad_expand operation (a new, larger tensor).
    """
    call_expr = _ir_ops.fillpad_expand(tensor.unwrap(), _normalize_intlike(shape), pad_value=pad_value)
    return Tensor(expr=call_expr)


def set_validshape(tensor: Tensor, valid_rows: IntLike, valid_cols: IntLike) -> Tensor:
    """Update valid-shape metadata of a tensor without data movement.

    .. note::
        Prefer expressing the extent at its source where possible —
        ``pl.load(..., valid_shape=...)`` or a slice's ``valid_shape=`` — and use
        this to pin an extent the type deducer cannot infer.

    Args:
        tensor: Input tensor (must be 2D)
        valid_rows: Number of valid rows (int or Scalar[INDEX])
        valid_cols: Number of valid columns (int or Scalar[INDEX])

    Returns:
        Tensor with updated valid_shape metadata
    """
    tensor_expr = tensor.unwrap()
    vr = valid_rows.unwrap() if isinstance(valid_rows, Scalar) else valid_rows
    vc = valid_cols.unwrap() if isinstance(valid_cols, Scalar) else valid_cols
    call_expr = _ir_ops.set_validshape(tensor_expr, vr, vc)
    return Tensor(expr=call_expr)


def full(shape: Sequence[IntLike], dtype: DataType, value: int | float | Expr | Scalar) -> Tensor:
    """Create a tensor of specified shape filled with a constant value.

    Args:
        shape: Shape of the tensor
        dtype: Data type of tensor elements
        value: Numeric fill value, or the parser's already-folded scalar constant.
            A non-constant runtime value is not supported.

    Returns:
        Tensor wrapping the full operation
    """
    value_expr = value.unwrap() if isinstance(value, Scalar) else value
    call_expr = _ir_ops.full(_normalize_intlike(shape), dtype, value_expr)
    return Tensor(expr=call_expr)


def ci(
    start: int | Scalar,
    shape: Sequence[IntLike],
    dtype: DataType = DataType.INT32,
    descending: bool = False,
) -> Tensor:
    """Generate a contiguous integer sequence into a tensor.

    Equivalent to ``numpy.arange`` / ``torch.arange``. Lowers to ``tile.ci`` → ``pto.tci``.

    Note:
        ``pto.tci`` only populates the first row. Leading dimensions must be 1 —
        prefer shapes of the form ``[1, N]``.

    Args:
        start: Starting integer (plain int or Scalar). Must match ``dtype``.
        shape: Destination tensor shape (innermost dim != 1).
        dtype: Destination dtype. One of {INT16, INT32}. Defaults to INT32.
        descending: If True, generate a descending sequence.

    Returns:
        Tensor wrapping the ci operation.
    """
    start_expr = start.unwrap() if isinstance(start, Scalar) else start
    call_expr = _ir_ops.ci(start_expr, _normalize_intlike(shape), dtype=dtype, descending=descending)
    return Tensor(expr=call_expr)


arange = ci


def random(
    key0: int | Scalar,
    key1: int | Scalar,
    counter0: int | Scalar,
    counter1: int | Scalar,
    counter2: int | Scalar,
    counter3: int | Scalar,
    shape: Sequence[IntLike],
    dtype: DataType = DataType.UINT32,
    rounds: int = 10,
) -> Tensor:
    """Generate counter-based pseudo-random values into a tensor.

    Implements a counter-based (Philox/ChaCha-style) RNG. Each element is derived
    deterministically from the 64-bit key ``(key0, key1)`` and 128-bit counter
    ``(counter0..counter3)`` plus the element position, so the same seeds always
    reproduce the same tensor. Lowers to ``tile.random`` → ``pto.trandom``.

    Args:
        key0: Low INT32 key word (plain int or Scalar).
        key1: High INT32 key word (plain int or Scalar).
        counter0: First INT32 counter word.
        counter1: Second INT32 counter word.
        counter2: Third INT32 counter word.
        counter3: Fourth INT32 counter word.
        shape: Destination tensor shape (static).
        dtype: Destination dtype. One of {INT32, UINT32}. Defaults to UINT32.
        rounds: Cipher round count, 7 or 10. Defaults to 10.

    Returns:
        Tensor wrapping the random operation.
    """

    def _seed_expr(seed: int | Scalar) -> int | Expr:
        return seed.unwrap() if isinstance(seed, Scalar) else seed

    call_expr = _ir_ops.random(
        _seed_expr(key0),
        _seed_expr(key1),
        _seed_expr(counter0),
        _seed_expr(counter1),
        _seed_expr(counter2),
        _seed_expr(counter3),
        _normalize_intlike(shape),
        dtype=dtype,
        rounds=rounds,
    )
    return Tensor(expr=call_expr)


def matmul(
    lhs: Tensor,
    rhs: Tensor,
    out_dtype: int | DataType | None = None,
    a_trans: bool = False,
    b_trans: bool = False,
    c_matrix_nz: bool = False,
    *,
    tf32_mode: str | None = None,
) -> Tensor:
    """Matrix multiplication with optional transpose.

    A transpose flag swaps its own operand's two trailing axes, so that operand must
    be at least 2D: ``a_trans`` with a 1D ``lhs`` (or ``b_trans`` with a 1D ``rhs``)
    raises rather than being ignored. On the mixed mat-vec / vec-mat forms the flag
    applies to the matrix side, so a ``lhs`` stored ``[K, M]`` with ``a_trans=True``
    against a ``[K]`` ``rhs`` deduces ``[M]``.

    Args:
        lhs: Left-hand side tensor
        rhs: Right-hand side tensor
        out_dtype: Output data type. Optional; inferred from the operands when
            omitted. When given it must be one of the dtypes the Cube writeback
            can produce: FP32/FP16/BF16 for float operands, INT32 for int
            operands (see ``pl.matmul``). INT8 inputs default to INT32.
        a_trans: Whether to transpose lhs (requires a 2D+ lhs)
        b_trans: Whether to transpose rhs (requires a 2D+ rhs)
        c_matrix_nz: C matrix non-zero flag
        tf32_mode: Optional HF32 input rounding: "round_even" or "round_away".
            Requires 2D FP32 operands, Ascend950, and PTOAS 0.77+. None preserves FP32.

    Returns:
        Tensor wrapping the matmul operation
    """
    lhs_expr = lhs.unwrap()
    rhs_expr = rhs.unwrap()
    call_expr = _ir_ops.matmul(
        lhs_expr, rhs_expr, out_dtype, a_trans, b_trans, c_matrix_nz, tf32_mode=tf32_mode
    )
    return Tensor(expr=call_expr)


def quant(src: Tensor, scale: Tensor, offset: Tensor | None = None) -> Tensor:
    """Quantize an FP32 matrix using one FP32 scale per row on Ascend950.

    With no offset, return INT8 with round-to-nearest-even and saturation.
    With a per-row FP32 offset, return UINT8 using the same rounding and
    saturation after adding the offset. The result preserves the source
    shape and valid region. Coefficients have shape ``[rows, 1]`` with positive static row capacity.
    The generated source tile must cover each 64-column vector read."""
    return Tensor(
        expr=_ir_ops.quant(src.unwrap(), scale.unwrap(), offset.unwrap() if offset is not None else None)
    )


def dequant(src: Tensor, scale: Tensor, offset: Tensor) -> Tensor:
    """Dequantize a signed INT8 or INT16 matrix to FP32 on targets supporting TDEQUANT.

    Computes ``(float(src) - offset) * scale`` using FP32 column tensors
    of shape ``[rows, 1]`` with positive static row capacity. The result
    preserves the source shape and valid region.
    The generated source tile must cover each 64-column vector read."""
    return Tensor(expr=_ir_ops.dequant(src.unwrap(), scale.unwrap(), offset.unwrap()))


def quant_mx(
    src: Tensor,
    *,
    group_axis: int,
    dtype: DataType = DataType.FP8E4M3FN,
    quant_scale_alg: str = "ocp",
) -> tuple[Tensor, Tensor]:
    """Quantize a 2D tensor to MXFP8/MXFP4 data and its packed FP8E8M0 scale.

    ``group_axis=1`` produces A-oriented ``[M, K]`` data and an
    ``MX_A_ZZ`` scale tensor ``[M, K/32]``. ``group_axis=0`` accepts B input
    ``[N, K]`` and produces Cube-oriented ``[K, N]`` data plus ``MX_B_NN``
    scale ``[K/32, N]``.

    Args:
        src: Source tensor. Must be a static-rank 2D FP16, BF16, or FP32 tensor.
        group_axis: Quantization group axis. Use ``1`` for A/LHS data and ``0``
            for B/RHS data.
        dtype: Quantized MX data dtype. Defaults to ``FP8E4M3FN``. ``FP8E5M2`` uses OCP scaling.
            ``FP4E2M1X2`` requires FP16/BF16 input and halves the output's last dimension.
        quant_scale_alg: ``"ocp"`` (default) or ``"nv"`` on either axis.
            FP8E5M2 requires ``"ocp"``.

    Returns:
        A pair ``(data, scale)``. ``data`` is the quantized MX tensor and
        ``scale`` is the packed FP8E8M0 MX scale tensor with the orientation
        implied by ``group_axis``.

    Raises:
        ValueError: If ``src`` is not a supported static 2D FP16, BF16, or FP32
            tensor, K is not divisible by 64, M is not divisible by 16 for
            ``group_axis=1``, N is not divisible by 32 for ``group_axis=0``,
            ``group_axis`` is not supported, or ``dtype`` is not a supported MX
            data dtype.
    """
    call_expr = _ir_ops.quant_mx(
        src.unwrap(), group_axis=group_axis, dtype=dtype, quant_scale_alg=quant_scale_alg
    )
    span = call_expr.span
    return (
        Tensor(expr=_ir_core.TupleGetItemExpr(call_expr, 0, span)),
        Tensor(expr=_ir_core.TupleGetItemExpr(call_expr, 1, span)),
    )


def matmul_mx(lhs: Tensor, lhs_scale: Tensor, rhs: Tensor, rhs_scale: Tensor) -> Tensor:
    """MXFP8/MXFP4 matrix multiplication returning an FP32 tensor.

    The two data tensors can be any FP8E4M3FN/FP8E5M2 pair or any packed FP4 pair (E2M1x2,
    E1M2x2, or one of each). FP4 ND carriers have shapes ``[M, K/2]``
    and ``[K, N/2]``; DN carriers have ``[M/2, K]`` and ``[K/2, N]``.
    Each operand may independently use ND or DN. Scale shapes always count
    logical values: ``[M, K/32]`` and ``[K/32, N]``. Valid K must be a
    positive multiple of 64 and match physical K for both operands.
    Packed A and B scale layouts require fully valid M and N respectively.
    Row-major MX_A_ND scales may match a partial logical M. To form complete
    pairs during the Mat load, the valid extent on axis 0 (ND) or axis 1 (DN)
    must be provably even. Native FP4 requires Ascend950 and PTOAS v0.77 or a
    compatible newer build.

    Args:
        lhs: A-side quantized data tensor (logical shape ``[M, K]``).
        lhs_scale: A-side ``MX_A_ZZ`` or row-major ``MX_A_ND`` FP8E8M0 scale tensor with shape
            ``[M, K/32]``.
        rhs: B-side quantized data tensor (logical shape ``[K, N]``).
        rhs_scale: B-side ``MX_B_NN`` FP8E8M0 scale tensor with shape
            ``[K/32, N]``.

    Returns:
        FP32 result tensor with shape ``[M, N]``.

    Raises:
        ValueError: If the operands are not supported static 2D MX tensors, the
            M/N/K dimensions are inconsistent, M is not divisible by 16, N is
            not divisible by 16, K is not divisible by 64, or the scale tensors
            have the wrong dtype, shape, or MX layout.
    """
    return Tensor(expr=_ir_ops.matmul_mx(lhs.unwrap(), lhs_scale.unwrap(), rhs.unwrap(), rhs_scale.unwrap()))


def matmul_acc(
    acc: Tensor,
    lhs: Tensor,
    rhs: Tensor,
    a_trans: bool = False,
    b_trans: bool = False,
    init_cond: BoolLike | None = None,
    *,
    tf32_mode: str | None = None,
) -> Tensor:
    """Matrix multiplication with accumulation: acc += lhs @ rhs.

    ``init_cond`` makes the accumulator's initial value conditional: on the steps
    where it holds, ``acc`` is overwritten with ``lhs @ rhs`` rather than
    accumulated into. This is the split-K idiom, and it removes the need to zero
    the accumulator or to peel the first K step::

        for k0 in pl.pipeline(0, K, K_TILE, stage=2):
            acc[t0 : t0 + R, :] = pl.matmul_acc(
                acc[t0 : t0 + R, :], x_k, w_k, b_trans=True, init_cond=(k0 == 0)
            )

    Only 2D operands support the predicate; loop over the batch dimension
    instead of passing higher-rank operands alongside ``init_cond``.

    Args:
        acc: Accumulator tensor
        lhs: Left-hand side tensor
        rhs: Right-hand side tensor
        a_trans: Whether to transpose lhs
        b_trans: Whether to transpose rhs
        init_cond: Optional predicate selecting overwrite over accumulate
        tf32_mode: Optional HF32 input rounding: "round_even" or "round_away".
            Requires 2D FP32 operands, Ascend950, and PTOAS 0.77+. None preserves FP32.

    Returns:
        Tensor wrapping the matmul_acc operation
    """
    call_expr = _ir_ops.matmul_acc(
        acc.unwrap(),
        lhs.unwrap(),
        rhs.unwrap(),
        a_trans,
        b_trans,
        init_cond=predicate_to_expr(init_cond),
        tf32_mode=tf32_mode,
    )
    return Tensor(expr=call_expr)


def mul(lhs: Tensor, rhs: int | float | Tensor | Scalar | Expr) -> Tensor:
    """Element-wise multiplication of tensor and tensor or scalar.

    Automatically selects between tensor.mul (tensor x tensor) and
    tensor.muls (tensor x scalar) based on the rhs type.

    Args:
        lhs: Left-hand side tensor
        rhs: Right-hand side tensor or scalar (int/float/Tensor/Scalar)

    Returns:
        Tensor wrapping the mul operation
    """
    lhs_expr = lhs.unwrap()
    call_expr = _ir_ops.mul(lhs_expr, _unwrap_rhs(rhs))
    return Tensor(expr=call_expr)


def muls(lhs: Tensor, rhs: int | float | Expr | Scalar) -> Tensor:
    """Element-wise multiplication of tensor and scalar.

    Args:
        lhs: Left-hand side tensor
        rhs: Right-hand side scalar (int/float/Expr with ScalarType)

    Returns:
        Tensor wrapping the muls operation
    """
    lhs_expr = lhs.unwrap()
    call_expr = _ir_ops.muls(lhs_expr, _unwrap_rhs(rhs))
    return Tensor(expr=call_expr)


def add(lhs: Tensor, rhs: int | float | Tensor | Scalar | Expr) -> Tensor:
    """Element-wise addition of tensor and tensor or scalar.

    Automatically selects between tensor.add (tensor + tensor) and
    tensor.adds (tensor + scalar) based on the rhs type.

    Args:
        lhs: Left-hand side tensor
        rhs: Right-hand side tensor or scalar (int/float/Tensor/Scalar)

    Returns:
        Tensor wrapping the add operation
    """
    lhs_expr = lhs.unwrap()
    call_expr = _ir_ops.add(lhs_expr, _unwrap_rhs(rhs))
    return Tensor(expr=call_expr)


def adds(lhs: Tensor, rhs: int | float | Expr | Scalar) -> Tensor:
    """Element-wise addition of tensor and scalar.

    Args:
        lhs: Left-hand side tensor
        rhs: Right-hand side scalar (int/float/Expr with ScalarType)

    Returns:
        Tensor wrapping the adds operation
    """
    lhs_expr = lhs.unwrap()
    call_expr = _ir_ops.adds(lhs_expr, _unwrap_rhs(rhs))
    return Tensor(expr=call_expr)


def sub(lhs: Tensor, rhs: int | float | Tensor | Scalar | Expr) -> Tensor:
    """Element-wise subtraction of tensor and tensor or scalar.

    Automatically selects between tensor.sub (tensor - tensor) and
    tensor.subs (tensor - scalar) based on the rhs type.

    Args:
        lhs: Left-hand side tensor
        rhs: Right-hand side tensor or scalar (int/float/Tensor/Scalar)

    Returns:
        Tensor wrapping the sub operation
    """
    lhs_expr = lhs.unwrap()
    call_expr = _ir_ops.sub(lhs_expr, _unwrap_rhs(rhs))
    return Tensor(expr=call_expr)


def subs(lhs: Tensor, rhs: int | float | Expr | Scalar) -> Tensor:
    """Element-wise subtraction of tensor and scalar.

    Args:
        lhs: Left-hand side tensor
        rhs: Right-hand side scalar (int/float/Expr with ScalarType)

    Returns:
        Tensor wrapping the subs operation
    """
    lhs_expr = lhs.unwrap()
    call_expr = _ir_ops.subs(lhs_expr, _unwrap_rhs(rhs))
    return Tensor(expr=call_expr)


def div(
    lhs: Tensor,
    rhs: int | float | Tensor | Scalar | Expr,
    high_precision: bool = False,
) -> Tensor:
    """Element-wise division of tensor and tensor or scalar.

    Automatically selects between tensor.div (tensor / tensor) and
    tensor.divs (tensor / scalar) based on the rhs type.

    Args:
        lhs: Left-hand side tensor
        rhs: Right-hand side tensor or scalar (int/float/Tensor/Scalar)
        high_precision: Whether to select PTOAS's high-precision division mode.
            Honoured only on A5: A2/A3 PTO-ISA ignores it and returns the default
            result, which compilation warns about.
            Only available when ``rhs`` is a Tensor.

    Returns:
        Tensor wrapping the div operation
    """
    lhs_expr = lhs.unwrap()
    call_expr = _ir_ops.div(lhs_expr, _unwrap_rhs(rhs), high_precision=high_precision)
    return Tensor(expr=call_expr)


def divs(lhs: Tensor, rhs: int | float | Expr | Scalar) -> Tensor:
    """Element-wise division of tensor and scalar.

    Args:
        lhs: Left-hand side tensor
        rhs: Right-hand side scalar (int/float/Expr/Scalar)

    Returns:
        Tensor wrapping the divs operation
    """
    lhs_expr = lhs.unwrap()
    call_expr = _ir_ops.divs(lhs_expr, _unwrap_rhs(rhs))
    return Tensor(expr=call_expr)


def part_add(lhs: Tensor, rhs: Tensor) -> Tensor:
    """Partial element-wise add of two tensors.

    Args:
        lhs: First source tensor
        rhs: Second source tensor

    Returns:
        Tensor wrapping the part_add operation
    """
    call_expr = _ir_ops.part_add(lhs.unwrap(), rhs.unwrap())
    return Tensor(expr=call_expr)


def part_mul(lhs: Tensor, rhs: Tensor) -> Tensor:
    """Partial element-wise multiply of two tensors.

    Args:
        lhs: First source tensor
        rhs: Second source tensor

    Returns:
        Tensor wrapping the part_mul operation
    """
    call_expr = _ir_ops.part_mul(lhs.unwrap(), rhs.unwrap())
    return Tensor(expr=call_expr)


def part_max(lhs: Tensor, rhs: Tensor) -> Tensor:
    """Partial element-wise max of two tensors.

    Args:
        lhs: First source tensor
        rhs: Second source tensor

    Returns:
        Tensor wrapping the part_max operation
    """
    call_expr = _ir_ops.part_max(lhs.unwrap(), rhs.unwrap())
    return Tensor(expr=call_expr)


def part_min(lhs: Tensor, rhs: Tensor) -> Tensor:
    """Partial element-wise min of two tensors.

    Args:
        lhs: First source tensor
        rhs: Second source tensor

    Returns:
        Tensor wrapping the part_min operation
    """
    call_expr = _ir_ops.part_min(lhs.unwrap(), rhs.unwrap())
    return Tensor(expr=call_expr)


def fmod(lhs: Tensor, rhs: int | float | Tensor | Scalar | Expr) -> Tensor:
    """Element-wise truncating remainder of tensor and tensor or scalar.

    Automatically selects between tensor.fmod (tensor, tensor) and
    tensor.fmods (tensor, scalar) based on the rhs type. The result matches
    ``torch.fmod`` (the remainder takes the sign of the dividend).

    Args:
        lhs: Left-hand side tensor
        rhs: Right-hand side tensor or scalar (int/float/Tensor/Scalar)

    Returns:
        Tensor wrapping the fmod operation
    """
    lhs_expr = lhs.unwrap()
    call_expr = _ir_ops.fmod(lhs_expr, _unwrap_rhs(rhs))
    return Tensor(expr=call_expr)


def fmods(lhs: Tensor, rhs: int | float | Expr | Scalar) -> Tensor:
    """Element-wise truncating remainder of tensor and scalar.

    Args:
        lhs: Left-hand side tensor
        rhs: Right-hand side scalar (int/float/Expr/Scalar)

    Returns:
        Tensor wrapping the fmods operation
    """
    lhs_expr = lhs.unwrap()
    call_expr = _ir_ops.fmods(lhs_expr, _unwrap_rhs(rhs))
    return Tensor(expr=call_expr)


def maximum(lhs: Tensor, rhs: int | float | Tensor | Scalar | Expr) -> Tensor:
    """Element-wise maximum of tensor and tensor or scalar.

    The conversion pass handles the tensor-vs-tensor / tensor-vs-scalar
    dispatch internally — there is no separate ``maximums`` front-end op.

    Args:
        lhs: Left-hand side tensor
        rhs: Right-hand side tensor or scalar

    Returns:
        Tensor wrapping the maximum operation
    """
    lhs_expr = lhs.unwrap()
    call_expr = _ir_ops.maximum(lhs_expr, _unwrap_rhs(rhs))
    return Tensor(expr=call_expr)


def minimum(lhs: Tensor, rhs: int | float | Tensor | Scalar | Expr) -> Tensor:
    """Element-wise minimum of tensor and tensor or scalar.

    The conversion pass handles the tensor-vs-tensor / tensor-vs-scalar
    dispatch internally — there is no separate ``minimums`` front-end op.

    Args:
        lhs: Left-hand side tensor
        rhs: Right-hand side tensor or scalar

    Returns:
        Tensor wrapping the minimum operation
    """
    lhs_expr = lhs.unwrap()
    call_expr = _ir_ops.minimum(lhs_expr, _unwrap_rhs(rhs))
    return Tensor(expr=call_expr)


def cmp(lhs: Tensor, rhs: int | float | Tensor | Scalar | Expr, cmp_type: int = 0) -> Tensor:
    """Element-wise comparison of tensor and tensor or scalar (returns 0/1 tensor).

    The conversion pass handles the tensor-vs-tensor / tensor-vs-scalar
    dispatch internally — there is no separate ``cmps`` front-end op.

    Args:
        lhs: Left-hand side tensor
        rhs: Right-hand side tensor or scalar
        cmp_type: Comparison type code (0=eq, 1=ne, 2=lt, 3=le, 4=gt, 5=ge)

    Returns:
        Tensor of 0/1 with the same shape and dtype as ``lhs``
    """
    lhs_expr = lhs.unwrap()
    call_expr = _ir_ops.cmp(lhs_expr, _unwrap_rhs(rhs), cmp_type=cmp_type)
    return Tensor(expr=call_expr)


def and_(lhs: Tensor, rhs: int | Tensor | Scalar | Expr) -> Tensor:
    """Element-wise bitwise AND of tensor and tensor or scalar.

    Automatically selects between tensor.and (tensor & tensor) and
    tensor.ands (tensor & scalar) based on the rhs type.

    Args:
        lhs: Left-hand side tensor (integer dtype)
        rhs: Right-hand side tensor or integer scalar

    Returns:
        Tensor wrapping the and operation
    """
    call_expr = _ir_ops.and_(lhs.unwrap(), _unwrap_rhs(rhs))
    return Tensor(expr=call_expr)


def ands(lhs: Tensor, rhs: int | Expr | Scalar) -> Tensor:
    """Element-wise bitwise AND of tensor and scalar.

    Args:
        lhs: Left-hand side tensor (integer dtype)
        rhs: Right-hand side integer scalar

    Returns:
        Tensor wrapping the ands operation
    """
    call_expr = _ir_ops.ands(lhs.unwrap(), _unwrap_rhs(rhs))
    return Tensor(expr=call_expr)


def or_(lhs: Tensor, rhs: int | Tensor | Scalar | Expr) -> Tensor:
    """Element-wise bitwise OR of tensor and tensor or scalar.

    Automatically selects between tensor.or (tensor | tensor) and
    tensor.ors (tensor | scalar) based on the rhs type.

    Args:
        lhs: Left-hand side tensor (integer dtype)
        rhs: Right-hand side tensor or integer scalar

    Returns:
        Tensor wrapping the or operation
    """
    call_expr = _ir_ops.or_(lhs.unwrap(), _unwrap_rhs(rhs))
    return Tensor(expr=call_expr)


def ors(lhs: Tensor, rhs: int | Expr | Scalar) -> Tensor:
    """Element-wise bitwise OR of tensor and scalar.

    Args:
        lhs: Left-hand side tensor (integer dtype)
        rhs: Right-hand side integer scalar

    Returns:
        Tensor wrapping the ors operation
    """
    call_expr = _ir_ops.ors(lhs.unwrap(), _unwrap_rhs(rhs))
    return Tensor(expr=call_expr)


def xor(lhs: Tensor, rhs: int | Tensor | Scalar | Expr) -> Tensor:
    """Element-wise bitwise XOR of tensor and tensor or scalar.

    Automatically selects between tensor.xor (tensor ^ tensor) and
    tensor.xors (tensor ^ scalar) based on the rhs type.

    Unlike ``pl.tile.xor``, there is no ``tmp`` parameter: the scratch buffer
    that pto.txor needs is allocated during Tensor-to-Tile lowering.

    Args:
        lhs: Left-hand side tensor (integer dtype)
        rhs: Right-hand side tensor or integer scalar

    Returns:
        Tensor wrapping the xor operation
    """
    call_expr = _ir_ops.xor(lhs.unwrap(), _unwrap_rhs(rhs))
    return Tensor(expr=call_expr)


def xors(lhs: Tensor, rhs: int | Expr | Scalar) -> Tensor:
    """Element-wise bitwise XOR of tensor and scalar.

    Args:
        lhs: Left-hand side tensor (integer dtype)
        rhs: Right-hand side integer scalar

    Returns:
        Tensor wrapping the xors operation
    """
    call_expr = _ir_ops.xors(lhs.unwrap(), _unwrap_rhs(rhs))
    return Tensor(expr=call_expr)


def not_(input: Tensor) -> Tensor:
    """Element-wise bitwise NOT of a tensor.

    Args:
        input: Input tensor; int16 or uint16, matching the TNOT instruction

    Returns:
        Tensor wrapping the not operation
    """
    call_expr = _ir_ops.not_(input.unwrap())
    return Tensor(expr=call_expr)


def shl(lhs: Tensor, rhs: int | Tensor | Scalar | Expr) -> Tensor:
    """Element-wise bitwise left shift of tensor by tensor or scalar.

    Automatically selects between tensor.shl (tensor << tensor) and
    tensor.shls (tensor << scalar) based on the rhs type.

    Args:
        lhs: Left-hand side tensor (integer dtype)
        rhs: Shift amount as a tensor or integer scalar

    Returns:
        Tensor wrapping the shl operation
    """
    call_expr = _ir_ops.shl(lhs.unwrap(), _unwrap_rhs(rhs))
    return Tensor(expr=call_expr)


def shls(lhs: Tensor, rhs: int | Expr | Scalar) -> Tensor:
    """Element-wise bitwise left shift of tensor by scalar.

    Note:
        The shift amount must be zero or positive. A negative constant is
        rejected when the op is built; a negative value only known at runtime
        is undefined behaviour on the hardware.

    Args:
        lhs: Left-hand side tensor (integer dtype)
        rhs: Shift amount; must be >= 0

    Returns:
        Tensor wrapping the shls operation
    """
    call_expr = _ir_ops.shls(lhs.unwrap(), _unwrap_rhs(rhs))
    return Tensor(expr=call_expr)


def shr(lhs: Tensor, rhs: int | Tensor | Scalar | Expr) -> Tensor:
    """Element-wise bitwise right shift of tensor by tensor or scalar.

    Automatically selects between tensor.shr (tensor >> tensor) and
    tensor.shrs (tensor >> scalar) based on the rhs type. The shift is
    arithmetic for signed dtypes and logical for unsigned ones, matching the
    tile ops and the underlying ISA.

    Args:
        lhs: Left-hand side tensor (integer dtype)
        rhs: Shift amount as a tensor or integer scalar

    Returns:
        Tensor wrapping the shr operation
    """
    call_expr = _ir_ops.shr(lhs.unwrap(), _unwrap_rhs(rhs))
    return Tensor(expr=call_expr)


def shrs(lhs: Tensor, rhs: int | Expr | Scalar) -> Tensor:
    """Element-wise bitwise right shift of tensor by scalar.

    Note:
        The shift amount must be zero or positive. A negative constant is
        rejected when the op is built; a negative value only known at runtime
        is undefined behaviour on the hardware.

    Args:
        lhs: Left-hand side tensor (integer dtype)
        rhs: Shift amount; must be >= 0

    Returns:
        Tensor wrapping the shrs operation
    """
    call_expr = _ir_ops.shrs(lhs.unwrap(), _unwrap_rhs(rhs))
    return Tensor(expr=call_expr)


def row_max(input: Tensor) -> Tensor:
    """Row-wise max reduction (reduces along last axis, keeps dim).

    Args:
        input: Input tensor

    Returns:
        Tensor wrapping the row_max operation
    """
    input_expr = input.unwrap()
    call_expr = _ir_ops.row_max(input_expr)
    return Tensor(expr=call_expr)


def row_sum(input: Tensor) -> Tensor:
    """Row-wise sum reduction (reduces along last axis, keeps dim).

    Args:
        input: Input tensor

    Returns:
        Tensor wrapping the row_sum operation
    """
    input_expr = input.unwrap()
    call_expr = _ir_ops.row_sum(input_expr)
    return Tensor(expr=call_expr)


def row_min(input: Tensor) -> Tensor:
    """Row-wise min reduction (reduces along last axis, keeps dim).

    Args:
        input: Input tensor

    Returns:
        Tensor wrapping the row_min operation
    """
    input_expr = input.unwrap()
    call_expr = _ir_ops.row_min(input_expr)
    return Tensor(expr=call_expr)


def row_prod(input: Tensor) -> Tensor:
    """Row-wise product reduction (reduces along last axis, keeps dim).

    Args:
        input: Input tensor

    Returns:
        Tensor wrapping the row_prod operation
    """
    input_expr = input.unwrap()
    call_expr = _ir_ops.row_prod(input_expr)
    return Tensor(expr=call_expr)


def col_sum(input: Tensor, *, is_binary: bool = False) -> Tensor:
    """Column-wise sum reduction (reduces along axis=-2, keeps dim).

    Output shape is ``[..., 1, N]`` for an input of shape ``[..., M, N]``.

    Args:
        input: Input tensor
        is_binary: Use binary-tree reduction with compiler-managed scratch.
            Defaults to sequential reduction; True changes floating-point sum order.

    Returns:
        Tensor wrapping the col_sum operation
    """
    input_expr = input.unwrap()
    call_expr = _ir_ops.col_sum(input_expr, is_binary=is_binary)
    return Tensor(expr=call_expr)


def col_max(input: Tensor) -> Tensor:
    """Column-wise max reduction (reduces along axis=-2, keeps dim).

    Output shape is ``[..., 1, N]`` for an input of shape ``[..., M, N]``.

    Args:
        input: Input tensor

    Returns:
        Tensor wrapping the col_max operation
    """
    input_expr = input.unwrap()
    call_expr = _ir_ops.col_max(input_expr)
    return Tensor(expr=call_expr)


def col_min(input: Tensor) -> Tensor:
    """Column-wise min reduction (reduces along axis=-2, keeps dim).

    Output shape is ``[..., 1, N]`` for an input of shape ``[..., M, N]``.

    Args:
        input: Input tensor

    Returns:
        Tensor wrapping the col_min operation
    """
    input_expr = input.unwrap()
    call_expr = _ir_ops.col_min(input_expr)
    return Tensor(expr=call_expr)


def col_prod(input: Tensor) -> Tensor:
    """Column-wise product reduction (reduces along axis=-2, keeps dim).

    Output shape is ``[..., 1, N]`` for an input of shape ``[..., M, N]``.

    Args:
        input: Input tensor

    Returns:
        Tensor wrapping the col_prod operation
    """
    input_expr = input.unwrap()
    call_expr = _ir_ops.col_prod(input_expr)
    return Tensor(expr=call_expr)


def row_argmax(input: Tensor) -> Tensor:
    """Row-wise argmax: index of the per-row maximum (int32, reduces along last axis).

    Output shape is ``[..., M, 1]`` for an input of shape ``[..., M, N]``.

    Args:
        input: Input tensor

    Returns:
        Tensor wrapping the row_argmax operation
    """
    input_expr = input.unwrap()
    call_expr = _ir_ops.row_argmax(input_expr)
    return Tensor(expr=call_expr)


def row_argmin(input: Tensor) -> Tensor:
    """Row-wise argmin: index of the per-row minimum (int32, reduces along last axis).

    Output shape is ``[..., M, 1]`` for an input of shape ``[..., M, N]``.

    Args:
        input: Input tensor

    Returns:
        Tensor wrapping the row_argmin operation
    """
    input_expr = input.unwrap()
    call_expr = _ir_ops.row_argmin(input_expr)
    return Tensor(expr=call_expr)


def col_argmax(input: Tensor) -> Tensor:
    """Column-wise argmax: index of the per-column maximum (int32, reduces along axis=-2).

    Output shape is ``[..., 1, N]`` for an input of shape ``[..., M, N]``.

    Args:
        input: Input tensor

    Returns:
        Tensor wrapping the col_argmax operation
    """
    input_expr = input.unwrap()
    call_expr = _ir_ops.col_argmax(input_expr)
    return Tensor(expr=call_expr)


def col_argmin(input: Tensor) -> Tensor:
    """Column-wise argmin: index of the per-column minimum (int32, reduces along axis=-2).

    Output shape is ``[..., 1, N]`` for an input of shape ``[..., M, N]``.

    Args:
        input: Input tensor

    Returns:
        Tensor wrapping the col_argmin operation
    """
    input_expr = input.unwrap()
    call_expr = _ir_ops.col_argmin(input_expr)
    return Tensor(expr=call_expr)


def row_expand(target: Tensor, row_vec: Tensor) -> Tensor:
    """Row-wise expansion: expand row_vec [M, 1] to target shape [M, N].

    Args:
        target: Target tensor defining output shape (TensorType [M, N])
        row_vec: Row vector to expand (TensorType [M, 1])

    Returns:
        Tensor wrapping the row_expand operation
    """
    target_expr = target.unwrap()
    row_vec_expr = row_vec.unwrap()
    call_expr = _ir_ops.row_expand(target_expr, row_vec_expr)
    return Tensor(expr=call_expr)


def row_expand_mul(tensor: Tensor, row_vec: Tensor) -> Tensor:
    """Row-wise broadcast multiplication: tensor[i,:] * row_vec[i,0].

    Multiplies each row of the tensor by the corresponding row vector value,
    for all ``i``.

    Args:
        tensor: Input tensor (TensorType [M, N])
        row_vec: Row vector (TensorType [M, 1])

    Returns:
        Tensor wrapping the row_expand_mul operation
    """
    tensor_expr = tensor.unwrap()
    row_vec_expr = row_vec.unwrap()
    call_expr = _ir_ops.row_expand_mul(tensor_expr, row_vec_expr)
    return Tensor(expr=call_expr)


def row_expand_div(tensor: Tensor, row_vec: Tensor) -> Tensor:
    """Row-wise broadcast division: tensor[i,:] / row_vec[i,0].

    Divides each row of the tensor by the corresponding row vector value,
    for all ``i``.

    Args:
        tensor: Input tensor (TensorType [M, N])
        row_vec: Row vector (TensorType [M, 1])

    Returns:
        Tensor wrapping the row_expand_div operation
    """
    tensor_expr = tensor.unwrap()
    row_vec_expr = row_vec.unwrap()
    call_expr = _ir_ops.row_expand_div(tensor_expr, row_vec_expr)
    return Tensor(expr=call_expr)


def row_expand_add(tensor: Tensor, row_vec: Tensor) -> Tensor:
    """Row-wise broadcast addition: tensor[i,:] + row_vec[i,0].

    Adds a row vector to each row of the tensor, for all ``i``.

    Args:
        tensor: Input tensor (TensorType [M, N])
        row_vec: Row vector (TensorType [M, 1])

    Returns:
        Tensor wrapping the row_expand_add operation
    """
    tensor_expr = tensor.unwrap()
    row_vec_expr = row_vec.unwrap()
    call_expr = _ir_ops.row_expand_add(tensor_expr, row_vec_expr)
    return Tensor(expr=call_expr)


def row_expand_sub(tensor: Tensor, row_vec: Tensor) -> Tensor:
    """Row-wise broadcast subtraction: tensor[i,:] - row_vec[i,0].

    Subtracts a row vector from each row of the tensor, for all ``i``.

    Args:
        tensor: Input tensor (TensorType [M, N])
        row_vec: Row vector (TensorType [M, 1])

    Returns:
        Tensor wrapping the row_expand_sub operation
    """
    tensor_expr = tensor.unwrap()
    row_vec_expr = row_vec.unwrap()
    call_expr = _ir_ops.row_expand_sub(tensor_expr, row_vec_expr)
    return Tensor(expr=call_expr)


def row_expand_max(tensor: Tensor, row_vec: Tensor) -> Tensor:
    """Row-wise broadcast maximum: max(tensor[i,:], row_vec[i,0]).

    Takes the element-wise maximum of each row and the row vector value,
    for all ``i``.

    Args:
        tensor: Input tensor (TensorType [M, N])
        row_vec: Row vector (TensorType [M, 1])

    Returns:
        Tensor wrapping the row_expand_max operation
    """
    tensor_expr = tensor.unwrap()
    row_vec_expr = row_vec.unwrap()
    call_expr = _ir_ops.row_expand_max(tensor_expr, row_vec_expr)
    return Tensor(expr=call_expr)


def row_expand_min(tensor: Tensor, row_vec: Tensor) -> Tensor:
    """Row-wise broadcast minimum: min(tensor[i,:], row_vec[i,0]).

    Takes the element-wise minimum of each row and the row vector value,
    for all ``i``.

    Args:
        tensor: Input tensor (TensorType [M, N])
        row_vec: Row vector (TensorType [M, 1])

    Returns:
        Tensor wrapping the row_expand_min operation
    """
    tensor_expr = tensor.unwrap()
    row_vec_expr = row_vec.unwrap()
    call_expr = _ir_ops.row_expand_min(tensor_expr, row_vec_expr)
    return Tensor(expr=call_expr)


def row_expand_expdif(tensor: Tensor, row_vec: Tensor) -> Tensor:
    """Row-wise exp-diff: exp(tensor[i,:] - row_vec[i,0]).

    Computes the exponential of the per-row difference, for all ``i``.

    Args:
        tensor: Input tensor (TensorType [M, N])
        row_vec: Row vector providing per-row scalar (TensorType [M, 1])

    Returns:
        Tensor wrapping the row_expand_expdif operation
    """
    tensor_expr = tensor.unwrap()
    row_vec_expr = row_vec.unwrap()
    call_expr = _ir_ops.row_expand_expdif(tensor_expr, row_vec_expr)
    return Tensor(expr=call_expr)


def col_expand_mul(tensor: Tensor, col_vec: Tensor) -> Tensor:
    """Column-wise broadcast multiplication: tensor[:,j] * col_vec[0,j].

    Multiplies each column of the tensor by the corresponding column vector
    value, for all ``j``.

    Args:
        tensor: Input tensor (TensorType [M, N])
        col_vec: Column vector (TensorType [1, N])

    Returns:
        Tensor wrapping the col_expand_mul operation
    """
    tensor_expr = tensor.unwrap()
    col_vec_expr = col_vec.unwrap()
    call_expr = _ir_ops.col_expand_mul(tensor_expr, col_vec_expr)
    return Tensor(expr=call_expr)


def col_expand(tensor: Tensor, col_vec: Tensor) -> Tensor:
    """Column-wise expansion: expand col_vec [1, N] to target shape [M, N].

    Args:
        tensor: Target tensor defining output shape (TensorType [M, N])
        col_vec: Column vector to expand (TensorType [1, N])

    Returns:
        Tensor wrapping the col_expand operation
    """
    tensor_expr = tensor.unwrap()
    col_vec_expr = col_vec.unwrap()
    call_expr = _ir_ops.col_expand(tensor_expr, col_vec_expr)
    return Tensor(expr=call_expr)


def col_expand_sub(tensor: Tensor, col_vec: Tensor) -> Tensor:
    """Column-wise broadcast subtraction: tensor[:,j] - col_vec[0,j].

    Subtracts a column vector from each column of the tensor, for all ``j``.

    Args:
        tensor: Input tensor (TensorType [M, N])
        col_vec: Column vector (TensorType [1, N])

    Returns:
        Tensor wrapping the col_expand_sub operation
    """
    tensor_expr = tensor.unwrap()
    col_vec_expr = col_vec.unwrap()
    call_expr = _ir_ops.col_expand_sub(tensor_expr, col_vec_expr)
    return Tensor(expr=call_expr)


def col_expand_div(tensor: Tensor, col_vec: Tensor) -> Tensor:
    """Column-wise broadcast division: tensor[:,j] / col_vec[0,j].

    Divides each column of the tensor by the corresponding column vector
    value, for all ``j``.

    Args:
        tensor: Input tensor (TensorType [M, N])
        col_vec: Column vector (TensorType [1, N])

    Returns:
        Tensor wrapping the col_expand_div operation
    """
    tensor_expr = tensor.unwrap()
    col_vec_expr = col_vec.unwrap()
    call_expr = _ir_ops.col_expand_div(tensor_expr, col_vec_expr)
    return Tensor(expr=call_expr)


def col_expand_add(tensor: Tensor, col_vec: Tensor) -> Tensor:
    """Column-wise broadcast addition: tensor[:,j] + col_vec[0,j].

    Adds a column vector to each column of the tensor, for all ``j``.

    Args:
        tensor: Input tensor (TensorType [M, N])
        col_vec: Column vector (TensorType [1, N])

    Returns:
        Tensor wrapping the col_expand_add operation
    """
    tensor_expr = tensor.unwrap()
    col_vec_expr = col_vec.unwrap()
    call_expr = _ir_ops.col_expand_add(tensor_expr, col_vec_expr)
    return Tensor(expr=call_expr)


def col_expand_max(tensor: Tensor, col_vec: Tensor) -> Tensor:
    """Column-wise broadcast maximum: max(tensor[:,j], col_vec[0,j]).

    Takes the element-wise maximum of each column and the column vector
    value, for all ``j``.

    Args:
        tensor: Input tensor (TensorType [M, N])
        col_vec: Column vector (TensorType [1, N])

    Returns:
        Tensor wrapping the col_expand_max operation
    """
    tensor_expr = tensor.unwrap()
    col_vec_expr = col_vec.unwrap()
    call_expr = _ir_ops.col_expand_max(tensor_expr, col_vec_expr)
    return Tensor(expr=call_expr)


def col_expand_min(tensor: Tensor, col_vec: Tensor) -> Tensor:
    """Column-wise broadcast minimum: min(tensor[:,j], col_vec[0,j]).

    Takes the element-wise minimum of each column and the column vector
    value, for all ``j``.

    Args:
        tensor: Input tensor (TensorType [M, N])
        col_vec: Column vector (TensorType [1, N])

    Returns:
        Tensor wrapping the col_expand_min operation
    """
    tensor_expr = tensor.unwrap()
    col_vec_expr = col_vec.unwrap()
    call_expr = _ir_ops.col_expand_min(tensor_expr, col_vec_expr)
    return Tensor(expr=call_expr)


def col_expand_expdif(tensor: Tensor, col_vec: Tensor) -> Tensor:
    """Column-wise exp-diff: exp(tensor[:,j] - col_vec[0,j]).

    Computes the exponential of the per-column difference, for all ``j``.

    Args:
        tensor: Input tensor (TensorType [M, N])
        col_vec: Column vector providing per-column scalar (TensorType [1, N])

    Returns:
        Tensor wrapping the col_expand_expdif operation
    """
    tensor_expr = tensor.unwrap()
    col_vec_expr = col_vec.unwrap()
    call_expr = _ir_ops.col_expand_expdif(tensor_expr, col_vec_expr)
    return Tensor(expr=call_expr)


def expands(target: Tensor, scalar: int | float | Scalar) -> Tensor:
    """Expand scalar to target tensor shape.

    Args:
        target: Target tensor defining output shape
        scalar: Scalar value to expand

    Returns:
        Tensor wrapping the expands operation
    """
    target_expr = target.unwrap()
    scalar_expr = scalar.unwrap() if isinstance(scalar, Scalar) else scalar
    call_expr = _ir_ops.expands(target_expr, scalar_expr)
    return Tensor(expr=call_expr)


def expand_clone(src: Tensor, target: Tensor) -> Tensor:
    """Clone and expand input to target shape.

    Args:
        src: Source tensor
        target: Target tensor defining output shape

    Returns:
        Tensor wrapping the expand_clone operation
    """
    src_expr = src.unwrap()
    target_expr = target.unwrap()
    call_expr = _ir_ops.expand_clone(src_expr, target_expr)
    return Tensor(expr=call_expr)


def exp(input: Tensor) -> Tensor:
    """Element-wise exponential operation.

    Args:
        input: Input tensor

    Returns:
        Tensor wrapping the exp operation
    """
    input_expr = input.unwrap()
    call_expr = _ir_ops.exp(input_expr)
    return Tensor(expr=call_expr)


def log(input: Tensor, high_precision: bool = False) -> Tensor:
    """Element-wise natural logarithm operation.

    Args:
        input: Input tensor
        high_precision: Whether to select PTOAS's high-precision logarithm mode.
            Honoured only on A5: A2/A3 PTO-ISA ignores it and returns the default
            result, which compilation warns about.

    Returns:
        Tensor wrapping the log operation
    """
    input_expr = input.unwrap()
    call_expr = _ir_ops.log(input_expr, high_precision=high_precision)
    return Tensor(expr=call_expr)


def sin(input: Tensor) -> Tensor:
    """Element-wise sine operation (input in radians). FP32-only.

    Args:
        input: Input tensor (must be FP32; cast explicitly otherwise)

    Returns:
        Tensor wrapping the sin operation
    """
    input_expr = input.unwrap()
    call_expr = _ir_ops.sin(input_expr)
    return Tensor(expr=call_expr)


def cos(input: Tensor) -> Tensor:
    """Element-wise cosine operation (input in radians). FP32-only.

    Args:
        input: Input tensor (must be FP32; cast explicitly otherwise)

    Returns:
        Tensor wrapping the cos operation
    """
    input_expr = input.unwrap()
    call_expr = _ir_ops.cos(input_expr)
    return Tensor(expr=call_expr)


def neg(input: Tensor) -> Tensor:
    """Element-wise negation operation.

    Args:
        input: Input tensor

    Returns:
        Tensor wrapping the neg operation
    """
    input_expr = input.unwrap()
    call_expr = _ir_ops.neg(input_expr)
    return Tensor(expr=call_expr)


def abs(input: Tensor) -> Tensor:
    """Element-wise absolute value operation.

    Args:
        input: Input tensor

    Returns:
        Tensor wrapping the abs operation
    """
    input_expr = input.unwrap()
    call_expr = _ir_ops.abs(input_expr)
    return Tensor(expr=call_expr)


def recip(input: Tensor, high_precision: bool = False) -> Tensor:
    """Element-wise reciprocal (1/x) operation.

    Args:
        input: Input tensor
        high_precision: Whether to select PTOAS's high-precision reciprocal mode
            (FP16/FP32 only). Honoured only on A5: A2/A3 PTO-ISA ignores it and
            returns the default result, which compilation warns about.

    Returns:
        Tensor wrapping the recip operation
    """
    input_expr = input.unwrap()
    call_expr = _ir_ops.recip(input_expr, high_precision=high_precision)
    return Tensor(expr=call_expr)


def sqrt(input: Tensor) -> Tensor:
    """Element-wise square root operation.

    Args:
        input: Input tensor

    Returns:
        Tensor wrapping the sqrt operation
    """
    input_expr = input.unwrap()
    call_expr = _ir_ops.sqrt(input_expr)
    return Tensor(expr=call_expr)


def rsqrt(input: Tensor, high_precision: bool = False) -> Tensor:
    """Element-wise reciprocal square root operation.

    Args:
        input: Input tensor
        high_precision: If True, lower to the higher-precision PTO path. The
            compiler allocates a scratch buffer during tensor-to-tile conversion.

    Returns:
        Tensor wrapping the rsqrt operation
    """
    input_expr = input.unwrap()
    call_expr = _ir_ops.rsqrt(input_expr, high_precision=high_precision)
    return Tensor(expr=call_expr)


def cast(
    input: Tensor,
    target_type: int | DataType,
    mode: str | int = "round",
    *,
    saturation_mode: str | int | None = None,
) -> Tensor:
    """Type casting operation.

    Args:
        input: Input tensor
        target_type: Target data type
        mode: Rounding mode — string name ("none", "rint", "round", "floor",
              "ceil", "trunc", "odd") or int (0–6)
        saturation_mode: Destination saturation — ``"on"`` (1) clamps a
              rounded value that falls outside the destination range to that
              range; ``"off"`` (0) keeps the target's non-saturating
              conversion, including its overflow and non-finite behavior.
              **Defaults to** ``"on"`` **for an integer destination**:
              nothing standard fixes what an overflowing conversion to an
              integer produces, clamping is the safer of the two to get by
              accident, and it is what the hardware converts natively. A float
              destination keeps the target's own IEEE behavior (an out-of-range
              narrowing yields an infinity) unless you ask otherwise. When the
              cast lowers to a chain of native conversions, the mode applies to
              the final hop.

    Returns:
        Tensor wrapping the cast operation
    """
    input_expr = input.unwrap()
    call_expr = _ir_ops.cast(input_expr, target_type, mode, saturation_mode=saturation_mode)
    return Tensor(expr=call_expr)


def assemble(
    target: _TensorT,
    source: Tensor,
    offset: Sequence[IntLike],
    *,
    atomic: AtomicType = AtomicType.None_,
) -> _TensorT:
    """Write/update tensor values at specified offset.

    Args:
        target: Target tensor to update
        source: Source tensor to write
        offset: Offset dimensions for where to write
        atomic: Combine mode for the write. ``AtomicType.None_`` (default)
            overwrites; ``AtomicType.Add`` atomically adds ``source`` into the
            target at ``offset`` — used for split-K, where several cores
            accumulate partial products into one output. Only valid inside an
            InCore function — typically a ``pl.at(level=pl.Level.CORE_GROUP, ...)``
            scope — where ``source`` lowers to an on-chip tile (a compute result)
            and the write lowers to an atomic-add store into a global-memory
            target (a function output tensor). Every other form is rejected at
            compile time: a tensor-to-tensor assemble has no store to carry the
            combine, an assemble into an on-chip tile has no global-memory
            destination, and at the orchestration level no atomic-combine
            instruction exists at all.

            NOTE: atomic-add accumulation order across cores is not fixed, so
            floating-point results are non-deterministic. The target must be
            zero-initialised before the kernel runs. Supported dtypes:
            fp32 / bf16 / fp16 / int32 / int16 / int8. bf16 atomic-add is
            available on the Ascend910 (A2/A3) profile; it is not supported on
            A5, where an fp32 accumulator + cast is required instead.

    Returns:
        Tensor wrapping the assemble operation
    """
    target_expr = target.unwrap()
    source_expr = source.unwrap()
    call_expr = _ir_ops.assemble(target_expr, source_expr, _normalize_intlike(offset), atomic=int(atomic))
    return target.__class__(expr=call_expr)


def concat(src0: Tensor, src1: Tensor) -> Tensor:
    """Concatenate two tensors along the column dimension.

    Args:
        src0: First source tensor
        src1: Second source tensor

    Returns:
        Tensor with concatenated columns
    """
    src0_expr = src0.unwrap()
    src1_expr = src1.unwrap()
    call_expr = _ir_ops.concat(src0_expr, src1_expr)
    return Tensor(expr=call_expr)


def reshape(tensor: Tensor, shape: Sequence[IntLike]) -> Tensor:
    """Reshape tensor to new shape.

    The valid region is carried through, never widened: the result holds real
    data in exactly the cells the input did. See ``pl.reshape`` for the cases
    that always map.

    Args:
        tensor: Input tensor
        shape: New shape dimensions

    Returns:
        Tensor wrapping the reshape operation

    Raises:
        ValueError: If the element count changes, or if the input holds real
            data in only part of its buffer and no origin-anchored region of
            ``shape`` describes those same cells.
    """
    tensor_expr = tensor.unwrap()
    call_expr = _ir_ops.reshape(tensor_expr, _normalize_intlike(shape))
    return Tensor(expr=call_expr)


def reinterpret_view(
    data: Tensor,
    dtype: DataType,
    *,
    shape: Sequence[IntLike] | None = None,
) -> Tensor:
    """Reinterpret a tensor over the same bytes with a different dtype.

    Args:
        data: Input tensor.
        dtype: Target element dtype, which must differ from the source dtype.
        shape: Optional byte-equivalent target shape. When omitted, the
            physically contiguous dimension is scaled according to the
            source/target dtype byte ratio.

    Returns:
        Tensor wrapping the zero-copy reinterpret-view operation.
    """
    normalized_shape = None if shape is None else _normalize_intlike(shape)
    call_expr = _ir_ops.reinterpret_view(data.unwrap(), dtype, shape=normalized_shape)
    return Tensor(expr=call_expr)


def transpose(tensor: Tensor, axis1: int, axis2: int) -> Tensor:
    """Transpose tensor by swapping two axes.

    Args:
        tensor: Input tensor
        axis1: First axis to swap (supports negative indexing)
        axis2: Second axis to swap (supports negative indexing)

    Returns:
        Tensor wrapping the transpose operation
    """
    tensor_expr = tensor.unwrap()
    call_expr = _ir_ops.transpose(tensor_expr, axis1, axis2)
    return Tensor(expr=call_expr)


def view(
    tensor: _TensorT,
    shape: Sequence[IntLike] | None = None,
    valid_shape: Sequence[IntLike] | None = None,
    *,
    offsets: Sequence[IntLike] | None = None,
    steps: Sequence[IntLike] | None = None,
    layout: TensorLayout | None = None,
) -> _TensorT:
    """Reinterpret a tensor over the same physical memory.

    With ``offsets`` or ``steps``, select a same-rank window in the immediate
    parent GM tensor. Coordinates and sampling steps are in parent elements.
    Each window axis must fit the parent shape, and valid samples must fit the
    parent valid region. Dynamic geometry must obey these bounds at runtime.
    When a shape, offset, step or valid extent comes from a memory read, bind the
    result to a scalar before constructing the window.
    Window creation only describes addresses. A distributed tensor keeps its
    window buffer. Scalar tensor reads and writes address elements using the
    window strides. Tile load/store require a provable unit physical inner
    stride (last axis for ND, penultimate for DN).
    The source layout is preserved. Without window geometry, the following
    shape/layout reinterpretation rules apply.

    At least one of ``shape`` or ``layout`` must be provided: ``shape`` derives
    canonical strides for the requested shape, ``layout`` derives the canonical
    ND/DN layout view. The result is a zero-copy view over the same physical
    memory, and its target shape must have rank at least 1.

    Args:
        tensor: Source tensor.
        shape: Window extents or new shape for a reinterpretation.
            Static reinterpretation preserves the element count. The result must have at least one axis.
        valid_shape: Window valid extents, or explicit valid dimensions for a packed ND
            leading-dimension collapse to 2D or contiguous-prefix linear
            collapse to ``[1, product(shape)]``. Required when either supported
            collapse reinterprets a source with partial validity.
        offsets: Per-axis starting indices for an InCore ND/DN GM window.
            Omitted offsets default to zero when steps are given.
        steps: Positive per-axis sampling steps for the window. Defaults to one.
        layout: Target ``TensorLayout`` (ND or DN); DN requires rank at least 2.
            Orchestration supports ND shape reinterprets and shaped
            ND/MX_A_ZZ/MX_B_NN/MX_A_ND backing and consumer views for dynamic FP8E8M0
            MX scales. Other layout-changing shape views are limited to in-core
            lowering.

    Returns:
        Tensor wrapping the view operation.

    Raises:
        ValueError: If the requested shape/layout is missing, unsupported, or
            inconsistent with the source tensor metadata.
    """
    call_expr = _ir_ops.view(
        tensor.unwrap(),
        None if shape is None else _normalize_intlike(shape),
        None if valid_shape is None else _normalize_intlike(valid_shape),
        offsets=None if offsets is None else _normalize_intlike(offsets),
        steps=None if steps is None else _normalize_intlike(steps),
        layout=layout,
    )
    return tensor.__class__(expr=call_expr)


def scatter_update(input: Tensor, *args: Any, **kwargs: Any) -> Tensor:
    """Update input tensor rows at positions specified by 2D index with values from src.

    Supports two rank variants:

    - 2D: ``input [rows, d]``, ``src [b*s, d]``, ``index [b, s]``
    - 4D: ``input [blockNum, blockSize, 1, d]``, ``src [b, s, 1, d]``, ``index [b, s]``

    For each ``(i, j)``, row ``input[index[i*s + j]]`` receives row ``src[i*s + j]``
    (linear layout).

    Accepts the same flexible call shapes as the IR builder
    ``pypto.ir.op.tensor.scatter_update``:

    - ``scatter_update(input, dim, index, src)``
    - ``scatter_update(input, index, src, dim=-2)``
    - ``scatter_update(input, dim, index=..., src=...)``

    Tensor / Scalar wrappers are unwrapped before forwarding so the IR
    builder receives raw ``Expr`` operands.
    """

    def _unwrap(v: Any) -> Any:
        return v.unwrap() if isinstance(v, (Tensor, Scalar)) else v

    fwd_args = tuple(_unwrap(a) for a in args)
    fwd_kwargs = {k: _unwrap(v) for k, v in kwargs.items()}
    return Tensor(expr=_ir_ops.scatter_update(input.unwrap(), *fwd_args, **fwd_kwargs))


def sort32(src: Tensor, idx: Tensor) -> Tensor:
    """Sort fixed 32-element blocks with explicit index tensor (tensor-level).

    Tensor-level counterpart of ``pl.tile.sort32``. Sorts 32-element blocks in
    src, permuting idx alongside. Returns an 8-byte value-index-pair tensor;
    its last dimension is 2x the input width for FP32 and 4x for FP16.

    For FP16 src: initialize idx with [0, 1, 2, ..., 31] per block.
    For FP32 src: initialize idx with [0, 2, 4, ..., 62] per block.

    Args:
        src: Input value tensor (FP16 or FP32)
        idx: Input index tensor with sequential offsets

    Returns:
        Tensor wrapping the dtype-dependent expanded sort32 output
    """
    call_expr = _ir_ops.sort32(src.unwrap(), idx.unwrap())
    return Tensor(expr=call_expr)


@overload
def mrgsort(src0: Tensor, *, block_len: int | Scalar) -> Tensor: ...


@overload
def mrgsort(src0: Tensor, src1: Tensor, *, exhausted: bool = ...) -> Tensor: ...


@overload
def mrgsort(src0: Tensor, src1: Tensor, src2: Tensor, *, exhausted: bool = ...) -> Tensor: ...


@overload
def mrgsort(src0: Tensor, src1: Tensor, src2: Tensor, src3: Tensor, *, exhausted: bool = ...) -> Tensor: ...


@overload
def mrgsort(
    src0: Tensor,
    src1: Tensor | None = ...,
    src2: Tensor | None = ...,
    src3: Tensor | None = ...,
    *,
    exhausted: bool = ...,
    block_len: int | Scalar | None = ...,
) -> Tensor: ...


def mrgsort(
    src0: Tensor,
    src1: Tensor | None = None,
    src2: Tensor | None = None,
    src3: Tensor | None = None,
    *,
    exhausted: bool = False,
    block_len: int | Scalar | None = None,
) -> Tensor:
    """Merge sort — format1 (single-list) or format2 (2-4 way merge), tensor-level.

    Tensor-level counterpart of ``pl.tile.mrgsort``. The scratch ``tmp`` and
    ``executed`` tiles required by the tile-level op are synthesized
    automatically during conversion as local Vec tiles — users do not pass them.

    Format1 usage (keyword block_len):
        out = mrgsort(src, block_len=64)

    Format2 usage:
        out = mrgsort(src0, src1)                # 2-way
        out = mrgsort(src0, src1, src2)          # 3-way
        out = mrgsort(src0, src1, src2, src3)    # 4-way
        out = mrgsort(src0, src1, exhausted=True)

    Args:
        src0: For format1: input tensor with pre-sorted runs (FP16 or FP32).
              For format2: first sorted input tensor.
        src1: (format2) Second sorted input tensor.
        src2: (format2, optional) Third sorted input tensor (3-way or 4-way).
        src3: (format2, optional) Fourth sorted input tensor (4-way only).
        exhausted: (format2) If True, marks inputs as exhausted (default: False).
        block_len: (format1, keyword-only) Run length, must be multiple of 64.

    Returns:
        Tensor with merged sorted elements
    """
    if block_len is not None:
        if exhausted or any(arg is not None for arg in (src1, src2, src3)):
            raise ValueError(
                "mrgsort() format1 (block_len=...) and format2 (src1, ...) "
                "are mutually exclusive; do not pass format2 arguments or exhausted=True with block_len"
            )
        block_len_expr = block_len.unwrap() if isinstance(block_len, Scalar) else block_len
        call_expr = _ir_ops.mrgsort(src0.unwrap(), block_len=block_len_expr)
        return Tensor(expr=call_expr)
    # format2: 2-4 way merge
    if src1 is None:
        raise ValueError(
            "mrgsort() requires either block_len=<int> for format1, or at least (src0, src1) for format2"
        )
    call_expr = _ir_ops.mrgsort(
        src0.unwrap(),
        src1.unwrap(),
        src2.unwrap() if src2 is not None else None,
        src3.unwrap() if src3 is not None else None,
        exhausted=exhausted,
    )
    return Tensor(expr=call_expr)


@overload
def gather(input: Tensor, dim: int, index: Tensor) -> Tensor: ...


@overload
def gather(input: Tensor | Tile, dim: Tensor | Tile) -> Tensor: ...


@overload
def gather(input: Tensor | Tile, *, index: Tensor | Tile) -> Tensor: ...


@overload
def gather(input: Tensor, *, mask_pattern: int, output_dtype: int | DataType | None = None) -> Tensor: ...


@overload
def gather(
    input: Tensor,
    *,
    kvalue: int | Scalar | Expr,
    cmp_mode: str | int,
    out_cols: int,
    offset: int = 0,
    count_dtype: int | DataType | None = None,
) -> tuple[Tensor, Tensor]: ...


def gather(
    input: Tensor | Tile,
    dim: int | Tensor | Tile | None = None,
    index: Tensor | Tile | None = None,
    *,
    mask_pattern: int | None = None,
    output_dtype: int | DataType | None = None,
    kvalue: int | Scalar | Expr | None = None,
    cmp_mode: str | int | None = None,
    out_cols: int | None = None,
    offset: int = 0,
    count_dtype: int | DataType | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    """Gather elements of ``input`` — flat / axis / mask / compare form.

    Use ``gather`` for flat or axis indexing. For mask selection and threshold
    comparisons, use ``pl.tensor.gather_mask`` and ``pl.tensor.gather_compare``.
    The mask and compare forms of ``gather`` are deprecated and emit
    ``DeprecationWarning`` when used.

    Flat form (``index``, no ``dim``)::

        output = input.reshape(-1)[index]

        Also accepts ``pl.gather(input, index)``. Runtime indices are 2D INT32;
        shape and valid shape follow ``index``, dtype follows ``input``
        (FP16/FP32/INT16/INT32). Indices must address valid source elements;
        negative indexing and bounds checking are unsupported.
        Contiguous ND GM sources use [`pl.tile.mgather`][pypto.language.tile.mgather];
        static 2D unboxed Vec sources use
        [`pl.tile.gather`][pypto.language.tile.gather] with managed packing/scratch.
        On-chip source rows must be 32-byte aligned unless there is only one row.
        GM operands accept local distributed windows. Tile indices must be
        unboxed Vec. The compiler converts DN source and index matrices in Vec
        to ND before gathering. Physical index columns must be positive static
        multiples of 16 for FP16/INT16, or 8 for FP32/INT32, including single-row
        tiles. Pad physical storage and use ``set_validshape`` for narrower
        valid regions, which need not be aligned.

    Axis form (``dim`` + ``index``) → [`pl.tile.gather`][pypto.language.tile.gather],
    for example ``dim=1``::

        output[b, k] = input[b, index[b, k]]

        Lowering supports rank-2/rank-3 inputs and any axis, including negative axes.
        ``index`` must be an INT32 tensor, or INT16 when ``input`` is a 16-bit
        dtype (FP16/INT16; INT16 indices require A5). Its rank matches ``input``;
        non-gather extents cannot exceed the source. Output shape follows ``index``
        and dtype follows ``input``.

    Mask form (``mask_pattern=<int>``) → [`pl.tile.gather_mask`][pypto.language.tile.gather_mask]:
        Selects columns of each row by a fixed hardware mask pattern. Last-dim
        shrinks by 2 (P0101/P1010) or 4 (P0001..P1000), or stays the same for P1111.

    Compare form (``kvalue`` + ``cmp_mode`` + ``out_cols``) →
    [`pl.tile.gather_compare`][pypto.language.tile.gather_compare]:
        Scalar threshold compare (applied to every row). Returns ``(dst, cdst)`` —
        gathered indices ``[rows, out_cols] INT32`` and per-row match counts
        ``[1, rows] count_dtype``.

    Args:
        input: Source tensor (FP16/FP32/INT16/INT32); flat form also accepts a Tile.
        dim: Axis to gather along; omit for flat indexing. A tensor/tile in this
            positional slot is interpreted as the flat index.
        index: Flat form: 2D INT32 tensor/tile. Axis form: tensor with the same
            rank as ``input`` and the index dtype constraints above.
        mask_pattern: (mask form, keyword-only) Mask pattern selector (1-7).
            1=P0101, 2=P1010, 3=P0001, 4=P0010, 5=P0100, 6=P1000, 7=P1111.
        output_dtype: (mask form, keyword-only) Optional output dtype with the same
            bit width as ``input.dtype`` (e.g. FP32 → UINT32 for sort32 index bits).
        kvalue: (compare form, keyword-only) Scalar threshold (dtype must match ``input``).
        cmp_mode: (compare form, keyword-only) ``"eq"``/``"ne"``/``"lt"``/``"le"``/
            ``"gt"``/``"ge"`` or int 0..5.
        out_cols: (compare form, keyword-only) Output column count per row.
        offset: (compare form, keyword-only) Starting index offset (default 0).
        count_dtype: (compare form, keyword-only) Per-row count dtype, INT32 or UINT32
            (defaults to INT32).

    Returns:
        Tensor (index/mask form) or ``(dst, cdst)`` tuple (compare form).

    Examples:
        out = gather(input, index=flat_idx)
        out = gather(input, flat_idx)
        out = gather(input, dim=-1, index=idx)
        out = pl.tensor.gather_mask(input, mask_pattern=1)
        out = pl.tensor.gather_mask(input, mask_pattern=pl.tile.MaskPattern.P1010, output_dtype=pl.UINT32)
        dst, cdst = pl.tensor.gather_compare(input, kv, cmp_mode="eq", out_cols=8)
    """
    kv_expr = None
    if kvalue is not None:
        kv_expr = kvalue.unwrap() if isinstance(kvalue, Scalar) else _normalize_expr(kvalue)
    call_expr = _ir_ops.gather(
        input.unwrap(),
        dim.unwrap() if isinstance(dim, (Tensor, Tile)) else dim,
        index.unwrap() if index is not None else None,
        mask_pattern=mask_pattern,
        output_dtype=output_dtype,
        kvalue=kv_expr,
        cmp_mode=cmp_mode,
        out_cols=out_cols,
        offset=offset,
        count_dtype=count_dtype,
    )
    if isinstance(call_expr.type, _ir_core.TupleType):
        warnings.warn(
            "gather(..., kvalue=..., cmp_mode=..., out_cols=...) is deprecated; "
            "use pl.tensor.gather_compare instead.",
            DeprecationWarning,
            stacklevel=caller_warning_stacklevel(),
        )
        return _gather_compare_results(call_expr)
    if mask_pattern is not None:
        warnings.warn(
            "gather(..., mask_pattern=...) is deprecated; use pl.tensor.gather_mask instead.",
            DeprecationWarning,
            stacklevel=caller_warning_stacklevel(),
        )
    return Tensor(expr=call_expr)


def gather_mask(
    input: Tensor,
    mask_pattern: int | _ir_core.ConstInt,
    output_dtype: int | DataType | _ir_core.ConstInt | None = None,
) -> Tensor:
    """Select columns from each row by mask pattern, optionally reinterpreting their dtype."""
    # Positional integer literals reach DSL wrappers as typed IR constants.
    if isinstance(mask_pattern, _ir_core.ConstInt):
        mask_pattern = mask_pattern.value
    if isinstance(output_dtype, _ir_core.ConstInt):
        output_dtype = output_dtype.value
    return Tensor(expr=_ir_ops.gather_mask(input.unwrap(), mask_pattern, output_dtype))


def gather_compare(
    input: Tensor,
    kvalue: int | Scalar | Expr,
    *,
    cmp_mode: str | int,
    out_cols: int,
    offset: int = 0,
    count_dtype: int | DataType | None = None,
) -> tuple[Tensor, Tensor]:
    """Return matching indices and per-row counts. An integer literal takes the input element dtype."""
    src = input.unwrap()
    if isinstance(kvalue, int):
        threshold = _normalize_scalar_operand(src, kvalue, _get_span_or_capture())
    else:
        threshold = kvalue.unwrap() if isinstance(kvalue, Scalar) else _normalize_expr(kvalue)
    call_expr = _ir_ops.gather_compare(
        src,
        threshold,
        cmp_mode=cmp_mode,
        out_cols=out_cols,
        offset=offset,
        count_dtype=count_dtype,
    )
    return _gather_compare_results(call_expr)


def _gather_compare_results(call_expr: _ir_core.Call) -> tuple[Tensor, Tensor]:
    return (
        Tensor(expr=_ir_core.TupleGetItemExpr(call_expr, 0, call_expr.span)),
        Tensor(expr=_ir_core.TupleGetItemExpr(call_expr, 1, call_expr.span)),
    )


def paged_gather(  # noqa: PLR0913
    src: Tensor,
    indices: Tensor,
    block_table: Tensor,
    block_size: int,
    size: int,
    max_indices: int,
    *,
    space: MemorySpace = MemorySpace.Mat,
    col_off: int = 0,
    is_trans: bool = False,
    is_b_matrix: bool = False,
) -> Tensor:
    """Paged gather directly into an on-chip buffer (L1 by default, or UB).

    Gathers scattered rows of a 2D paged KV pool ``src`` selected by ``indices``,
    translated through a paged ``block_table``, directly into an L1 (``space=Mat``,
    default) or UB (``space=Vec``) tile — so a subsequent matmul reads from L1
    without a GM round-trip. The lowering is a fully-scalar per-row ``GM -> on-chip``
    load loop on the Cube core (the bulk KV never touches UB).

    Physical row per logical index ``idx``::

        phys = block_table[idx // block_size] * block_size + idx % block_size

    Args:
        src: Paged KV pool in GM (2D; FP16/BF16/FP32/INT8).
        indices: Logical row indices (INT32; 1D ``[n]`` or 2D ``[1, n]``).
        block_table: Page table mapping logical block -> physical block (INT32).
        block_size: Number of tokens per page block.
        size: Number of elements gathered per row (<= src columns).
        max_indices: Static upper bound on gathered rows; sizes the on-chip tile.
        space: Destination space — ``MemorySpace.Mat`` (L1, default) or ``MemorySpace.Vec`` (UB).
        col_off: Column start offset within each src row (default 0).
        is_trans: Transpose for matmul B-operand layout (requires ``space=Mat``).
        is_b_matrix: Hint that the result feeds matmul as the B matrix.

    Returns:
        Tensor of shape ``[max_indices, size]`` (or transposed) in the chosen space.

    Examples:
        kv_l1 = pl.paged_gather(kv_pool, topk_idx, block_table, block_size=128,
                                size=head_dim, max_indices=256)
        out = pl.matmul(q, kv_l1)
    """
    call_expr = _ir_ops.paged_gather(
        src.unwrap(),
        indices.unwrap(),
        block_table.unwrap(),
        block_size,
        size,
        max_indices,
        space=space,
        col_off=col_off,
        is_trans=is_trans,
        is_b_matrix=is_b_matrix,
    )
    return Tensor(expr=call_expr)


def create_l1(shape: Sequence[IntLike], dtype: DataType, transpose: bool = False) -> Tensor:
    """Create an on-chip (L1/Mat) accumulator for a kernel-driven paged gather.

    Companion of [`gather_row`][pypto.language.tensor.gather_row]. Returns a tensor-typed value that composes
    with ``pl.matmul`` / softmax but lowers to an L1 (``MemorySpace.Mat``) tile,
    so a kernel can build a matmul operand directly on-chip — no GM round-trip.

    Args:
        shape: Accumulator shape (static dims). For a matmul B-operand use
            ``[rows, size]``; for a ``b_trans`` B-operand filled by transposing
            gathers use the transposed shape ``[size, rows]`` with ``transpose=True``.
        dtype: Element dtype (matches the gathered ``src`` pool).
        transpose: Allocate the transposed Mat (ZN) layout — required when filling
            with ``pl.gather_row(..., transpose=True)`` (a ``DN2ZN`` per-row load)
            and consuming as a ``pl.matmul(..., b_trans=True)`` B-operand.

    Returns:
        Tensor of shape ``shape`` backed by L1.

    Examples:
        kv = pl.create_l1([ATTN_K_TILE, HEAD_DIM], pl.BF16)
        for r in pl.range(ATTN_K_TILE):
            kv = pl.gather_row(kv, kv_pool, [r, 0], [phys, 0], [1, HEAD_DIM])
        oi = pl.matmul(probs, kv)
    """
    call_expr = _ir_ops.create_l1(_normalize_intlike(shape), dtype, transpose)
    return Tensor(expr=call_expr)


def gather_row(  # noqa: PLR0913
    acc: Tensor,
    src: Tensor,
    dst_offset: Sequence[IntLike],
    src_offset: Sequence[IntLike],
    shapes: Sequence[IntLike],
    transpose: bool = False,
    *,
    valid_shape: Sequence[IntLike] | None = None,
    cache: CachePolicy | None = None,
) -> Tensor:
    """Gather one GM row into a sub-region of an on-chip accumulator (DPS).

    Per-row primitive for a kernel-driven paged gather into L1 — the flexible
    counterpart to [`paged_gather`][pypto.language.tensor.paged_gather]: the caller computes the physical
    ``src_offset`` (block-table lookup, multi-source selection, invalid clamping)
    and the ``dst_offset`` slot itself, so arbitrary gather logic stays in the
    kernel. DMAs ``src`` straight into ``acc`` (``GM -> L1``, no ``tmov``); the
    returned tensor feeds ``pl.matmul`` directly.

    Args:
        acc: On-chip accumulator from [`create_l1`][pypto.language.tensor.create_l1] (loop-carried).
        src: Source pool in GM.
        dst_offset: ``[row, col]`` slot within ``acc`` to write.
        src_offset: ``[row, col]`` physical offset within the GM ``src``.
        shapes: GM row window ``[r, c]`` (typically ``[1, size]``).
            Must be compile-time constant.
        valid_shape: How much of that window to actually transfer, defaulting to
            all of it. May hold runtime ``Scalar`` values, so a dynamic row count
            leaves the accumulator's allocation and layout untouched. Not
            supported together with ``transpose=True``.
        cache: Optional per-transfer GM read policy, as for tile loads.
        transpose: Place the GM row ``[r, c]`` as an L1 column ``[c, r]`` — use
            for a matmul B-operand whose consumer would otherwise need ``b_trans``.

    Returns:
        Tensor aliasing ``acc`` (written in place).

    """
    call_expr = _ir_ops.gather_row(
        acc.unwrap(),
        src.unwrap(),
        _normalize_intlike(dst_offset),
        _normalize_intlike(src_offset),
        _normalize_intlike(shapes),
        transpose,
        cache=_tile_read_cache_policy(cache, "gather_row"),
        valid_shape=_normalize_intlike(valid_shape) if valid_shape is not None else None,
    )
    return Tensor(expr=call_expr)


@overload
def scatter(input: Tensor, dim: int, index: Tensor, src: Tensor) -> Tensor: ...


@overload
def scatter(input: Tensor, *, mask_pattern: int, dst: Tensor) -> Tensor: ...


def scatter(
    input: Tensor,
    dim: int | None = None,
    index: Tensor | None = None,
    src: Tensor | None = None,
    *,
    mask_pattern: int | None = None,
    dst: Tensor | None = None,
) -> Tensor:
    """Scatter elements of ``src`` into ``input`` (tensor-level) — index or mask form.

    The tensor layer exposes a single unified ``scatter``. Based on the arguments
    you pass, it lowers to one of two tile-level ops:

    Index form (``dim`` + ``index`` + ``src``) → [`pl.tile.scatter`][pypto.language.tile.scatter] — the
    column-wise inverse of [`gather`][pypto.language.tensor.gather], so ``index`` has the same shape as
    ``src`` (just like gather's index matches its output)::

        output = input
        output[b, index[b, k]] = src[b, k]   # for all b, k

        MVP: rank-2 input with ``dim == -1``. ``src``/``index`` are ``[rows, K]``;
        ``input``/output are ``[rows, S]`` with ``K <= S``. ``index`` element
        width must match ``input``: 4-byte input → INT32, 2-byte → INT16,
        1-byte → INT16.

    Mask form (``mask_pattern=<int>`` + ``dst``) → [`pl.tile.scatter_mask`][pypto.language.tile.scatter_mask]:
        Writes each row of ``input`` into the columns of ``dst`` selected by the
        hardware mask pattern. ``dst.cols`` equals ``input.cols * stride``
        (stride = 2 for P0101/P1010, 4 for P0001..P1000, 1 for P1111).
        Unlike the gather mask form (a real ``pto.tgather`` ISA op on A2/A3 and
        A5), mask-pattern scatter is not a distinct pto-isa instruction — PyPTO
        emits it as a ``pto.tscatter`` mask-form construct for A2/A3 / CPU-sim
        style lowering paths.

    Args:
        input: Base tensor (FP16/FP32/BF16/INT8/INT16/INT32, 2D).
        dim: (index form) Axis along which to scatter. MVP accepts -1.
        index: (index form) Per-element destination column indices, same shape
            as ``src`` (INT16/INT32).
        src: (index form) Source values tensor (same dtype as ``input``).
        mask_pattern: (mask form, keyword-only) Mask pattern selector (1-7).
            1=P0101, 2=P1010, 3=P0001, 4=P0010, 5=P0100, 6=P1000, 7=P1111.
        dst: (mask form, keyword-only) Destination tensor; ``dst.cols ==
            input.cols * stride``.

    Returns:
        Tensor representing the post-scatter result.

    Examples:
        out = scatter(input, dim=-1, index=idx, src=src_vals)
        out = scatter(input, mask_pattern=pl.tile.MaskPattern.P0101, dst=dst)
    """
    is_index = dim is not None or index is not None or src is not None
    is_mask = mask_pattern is not None or dst is not None
    if is_index and is_mask:
        raise ValueError(
            "scatter() index form (dim, index, src) and mask form (mask_pattern, dst) "
            "are mutually exclusive; do not mix kwargs from different forms"
        )
    if is_mask:
        if mask_pattern is None or dst is None:
            raise ValueError("scatter() mask form requires both mask_pattern and dst")
        call_expr = _ir_ops.scatter(input.unwrap(), mask_pattern=mask_pattern, dst=dst.unwrap())
        return Tensor(expr=call_expr)
    if not is_index:
        raise ValueError(
            "scatter() requires (dim, index, src) for index form, or "
            "(mask_pattern=<int>, dst=...) for mask form"
        )
    if dim is None or index is None or src is None:
        raise ValueError("scatter() index form requires dim, index and src")
    call_expr = _ir_ops.scatter(input.unwrap(), dim, index.unwrap(), src.unwrap())
    return Tensor(expr=call_expr)


def alloc(
    memory_space: MemorySpace,
    size: int,
) -> Ptr:
    """Stub for the internal ``tensor.alloc`` IR operation.

    This function is never called in user-written DSL code. It is emitted
    by the C++ python-printer after the InitMemRef pass and must be
    importable so that the printed source is valid Python.

    The result is a base ``Ptr`` (allocation identity token): the printer
    annotates the assignment target as ``pl.Ptr``, matching the IR design
    where ``tensor.alloc`` Calls carry ``PtrType``.

    Args:
        memory_space: Space the allocation lives in, as resolved by InferTileMemorySpace.
        size: Allocation size in bytes.

    Returns:
        A ``Ptr`` standing for the allocation, carrying no address of its own.
    """
    return Ptr()


def get_block_idx() -> Scalar:
    """Get the current block index (tensor-scope alias of ``pl.tile.get_block_idx``).

    Lowers to ``tile.get_block_idx`` in ``ConvertTensorToTileOps``.

    Returns:
        Scalar wrapping the ``tensor.get_block_idx`` operation (INDEX type)

    Example:
        >>> block_idx = pl.tensor.get_block_idx()
    """
    call_expr = _ir_ops.get_block_idx()
    return Scalar(expr=call_expr)


def get_subblock_idx() -> Scalar:
    """Get the current sub-block (vector core) index (tensor-scope alias of ``pl.tile.get_subblock_idx``).

    Lowers to ``tile.get_subblock_idx`` in ``ConvertTensorToTileOps``.

    Returns:
        Scalar wrapping the ``tensor.get_subblock_idx`` operation (INDEX type)
    """
    call_expr = _ir_ops.get_subblock_idx()
    return Scalar(expr=call_expr)


def get_block_num() -> Scalar:
    """Get the total number of blocks in the current SPMD task.

    Tensor-scope alias of ``pl.tile.get_block_num``; lowers to
    ``tile.get_block_num`` in ``ConvertTensorToTileOps``.

    Returns:
        Scalar wrapping the ``tensor.get_block_num`` operation (INDEX type)

    Example:
        >>> block_idx = pl.tensor.get_block_idx()
        >>> block_num = pl.tensor.get_block_num()
    """
    call_expr = _ir_ops.get_block_num()
    return Scalar(expr=call_expr)
