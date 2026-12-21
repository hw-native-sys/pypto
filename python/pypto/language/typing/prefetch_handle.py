# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""DSL wrappers for asynchronous DMA handles.

Three handle classes back the ``pl.prefetch.*`` surface, each serving the two
roles ``pld.CommCtx`` does:

* **Type annotation** — ``ctx: pl.PrefetchAsyncContext = pl.prefetch.make_context()``
  declares an ``ir.PrefetchAsyncContextType``-valued ``Var`` in printed IR.
* **Value wrapper** — the ``pl.prefetch.*`` wrappers return these classes so
  handles flow through the DSL as typed values instead of raw ``ir.Call``
  objects. The parser's ``invoke_dsl`` unwraps via ``unwrap`` at the
  parser boundary.
"""

from pypto.pypto_core.ir import AsyncSubmitMode, Call, Expr, UrmaCqePolicy


class _OpaqueHandle:
    """Shared behaviour for the opaque async-prefetch handle wrappers.

    Construct without arguments for an annotation-only placeholder; construct
    with ``expr=`` to wrap the IR ``Call`` returned by a ``pl.prefetch.*``
    wrapper.
    """

    def __init__(self, *, expr: Expr | None = None) -> None:
        self._expr: Expr | None = expr

    def unwrap(self) -> Expr:
        """Return the wrapped ``ir.Expr``.

        Raises:
            RuntimeError: If the instance was constructed without an ``expr``
                (annotation-only — never returned by a wrapper).
        """
        if self._expr is None:
            raise RuntimeError(
                f"{type(self).__name__} was constructed as an annotation placeholder, not a value wrapper"
            )
        return self._expr

    def __repr__(self) -> str:
        name = type(self).__name__
        return f"{name}(expr={self._expr})" if self._expr is not None else f"{name}()"


class PrefetchAsyncContext(_OpaqueHandle):
    """Handle to an asynchronous GM->L2 prefetch context.

    Produced by [`pl.prefetch.make_context`][pypto.language.prefetch.make_context]; consumed by
    [`pl.prefetch.async_prefetch`][pypto.language.prefetch.async_prefetch] and
    [`pl.prefetch.session`][pypto.language.prefetch.session].
    """


class AsyncEvent(_OpaqueHandle):
    """Handle to an in-flight asynchronous DMA completion event.

    Distributed PUT and GET return events for ``pld.system.wait_event`` or ``pld.system.defer_wait_event``.
    [`pl.prefetch.async_prefetch`][pypto.language.prefetch.async_prefetch] produces an event consumed by
    [`pl.prefetch.wait`][pypto.language.prefetch.wait] together with the matching
    [`AsyncSession`][pypto.language.AsyncSession].
    """


class AsyncSession(_OpaqueHandle):
    """Handle to the asynchronous session an [`AsyncEvent`][pypto.language.AsyncEvent] belongs to.

    Distributed PUT and GET use ``pld.system.make_session`` to create a peer-independent URMA session.
    [`pl.prefetch.session`][pypto.language.prefetch.session] supplies the session to
    [`pl.prefetch.wait`][pypto.language.prefetch.wait].
    """

    def set_config(
        self,
        *,
        cqe_policy: UrmaCqePolicy | None = None,
        submit_mode: AsyncSubmitMode | None = None,
        batch_size: int | None = None,
    ) -> Call:
        """Apply pld.system.set_session_config to this URMA session."""
        from pypto.language.distributed.op.system_ops import set_session_config  # noqa: PLC0415

        return set_session_config(self, cqe_policy=cqe_policy, submit_mode=submit_mode, batch_size=batch_size)


__all__ = ["AsyncEvent", "AsyncSession", "PrefetchAsyncContext"]
