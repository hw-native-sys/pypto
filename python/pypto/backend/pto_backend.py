# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""PTO backend driver.

Orchestrates the full PTO backend output pipeline:

- **Kernel files**: InCore functions go through C++ PTOCodegen (IR → MLIR) → ptoas → kernel wrapper
- **Orchestration**: Shared C++ orchestration codegen (simpler runtime API)
- **Config**: Generates kernel_config.py with runtime/orchestration/kernel metadata

Entry point: ``generate(program, output_dir) -> dict[str, str]``
"""

import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import textwrap
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

from pypto.backend._rdma_adapter import generate_rdma_adapter, uses_rdma

# importlib.resources.abc is new in 3.11; older interpreters expose the same
# protocol from importlib.abc. The version check keeps the import statically
# decidable, so pyright resolves the branch matching the configured
# pythonVersion instead of reporting a missing module under 3.10 environments.
if sys.version_info >= (3, 11):
    from importlib.resources.abc import Traversable
else:  # pragma: no cover - exercised only on Python < 3.11
    from importlib.abc import Traversable
from typing import Any

from pypto._external_source import EXTERNAL_INCLUDE_DIRS_ATTR, decode_external_include_dirs
from pypto._function_attrs import (
    BUILTIN_TEMPLATE_DIR_ATTR,
    EXTERNAL_BINARY_POLICY_ATTR,
    EXTERNAL_PREFLIGHT_SOURCE_ATTR,
    EXTERNAL_RUNTIME_ATTR,
    EXTERNAL_SOURCE_ATTR,
)
from pypto._target import runtime_implementation_name
from pypto.backend import driver
from pypto.backend._host_tensor_args import host_tensor_indices as _host_tensor_indices
from pypto.backend._ptoas_buffer_sync import resolve_buffer_id_flags
from pypto.backend._ptoas_config import PTOAS_BUFFER_ID_SYNC_MARKER
from pypto.backend._ptoas_config import PTOAS_TIMEOUT_ENV as _PTOAS_TIMEOUT_ENV
from pypto.backend._ptoas_config import get_ptoas_timeout as _get_ptoas_timeout
from pypto.backend._ptoas_fp4 import check_native_fp4_mx_support, uses_native_fp4_mx
from pypto.backend._ptoas_locate import PTOAS_RELATIVE_PATHS as _PTOAS_RELATIVE_PATHS
from pypto.backend._ptoas_locate import PTOAS_RELEASES_URL as _PTOAS_RELEASES_URL
from pypto.backend._ptoas_locate import check_ptoas_version as _check_ptoas_version
from pypto.backend._ptoas_locate import find_ptoas_binary as _find_ptoas_binary
from pypto.backend._ptoas_preprocess import preprocess_ptoas_output as _preprocess_ptoas_output
from pypto.compile_profiling import CompileProfiler, StageRecord
from pypto.pypto_core import DataType as _DataType
from pypto.pypto_core import backend as _backend_core
from pypto.pypto_core import codegen as _codegen_core
from pypto.pypto_core import ir as _ir_core
from pypto.pypto_core import passes as _passes

from ._sync_strategy import (
    sync_flag,
    validate_sync_flags,
    validate_sync_strategy,
    write_sync_metadata,
)

PartialCodegenError = driver.PartialCodegenError

logger = logging.getLogger(__name__)

_EMIT_SOURCE_LOC_ENV = "PYPTO_EMIT_PTO_LOC"
_FALSY_ENV_VALUES = frozenset({"0", "false", "no", "off"})


def emit_source_loc_default() -> bool:
    """Whether generated ``.pto`` operations carry a trailing MLIR ``loc(...)``.

    ptoas propagates ``loc()`` verbatim into its diagnostics, so emitting spans
    makes every ptoas rejection name the user's ``.py`` line instead of a line in
    the generated artifact. On by default; ``PYPTO_EMIT_PTO_LOC=0`` turns it off.

    The env var exists because ptoas ships independently of PyPTO: if a ptoas
    build ever rejects a trailing location, users need a switch that does not
    require rebuilding PyPTO. Read per call so tests can monkeypatch the
    environment.

    Returns:
        True unless the environment disables source locations.
    """
    return os.environ.get(_EMIT_SOURCE_LOC_ENV, "1").strip().lower() not in _FALSY_ENV_VALUES


_ERROR_LINE_RE = re.compile(r"(?:^Error:|\berror:)", re.IGNORECASE)


def _strip_function_name_prefix(summary: str, func_name: str) -> str:
    """Remove a leading function-name prefix without corrupting file paths."""
    prefixes = (
        f"Failed to compile function '{func_name}':",
        f'Failed to compile function "{func_name}":',
        f"{func_name}:",
        func_name,
    )
    for prefix in prefixes:
        if summary.startswith(prefix):
            stripped = summary[len(prefix) :].strip()
            if stripped:
                return stripped
    return summary


def _get_error_summary(exc: Exception, func_name: str) -> str:
    """Extract the most useful error line from an exception.

    Strips the C++ Traceback tail, prefers the first line that contains an
    actual error marker, and removes only a leading *func_name* prefix so file
    paths remain intact.
    """
    msg = str(exc)
    traceback_marker = msg.find("\n\nC++ Traceback")
    if traceback_marker != -1:
        msg = msg[:traceback_marker]
    lines = [line.strip() for line in msg.splitlines() if line.strip()]
    if not lines:
        return type(exc).__name__

    first_line = lines[0]
    ptoas_prefix = "ptoas compilation failed:"
    if first_line.startswith(ptoas_prefix):
        first_detail = first_line[len(ptoas_prefix) :].strip()
        detail_lines: list[str] = []
        if first_detail:
            detail_lines.append(first_detail)
        detail_lines.extend(lines[1:])
        for line in detail_lines:
            if _ERROR_LINE_RE.search(line):
                return f"{ptoas_prefix} {line}"

    for line in lines:
        if _ERROR_LINE_RE.search(line):
            return _strip_function_name_prefix(line, func_name)

    return _strip_function_name_prefix(first_line, func_name)


def _format_error_report(
    errors: list[tuple[str, Exception]],
    output_dir: str,
) -> str:
    """Build a concise error summary table and write full details to a log file.

    Each failed function is shown on its own row, with ``Function`` as the
    first column and ``Error`` as the second column. Returns the summary string
    for use in the ``RuntimeError`` message.
    """
    max_error_col = 60

    summaries = OrderedDict((name, _get_error_summary(exc, name)) for name, exc in errors)
    longest_error = max(len(summary) for summary in summaries.values())
    error_col_width = min(longest_error, max_error_col) + 2
    error_col_width = max(error_col_width, len("Error") + 2)
    func_col_width = max(len(n) for n, _ in errors) + 2
    func_col_width = max(func_col_width, len("Function") + 2)

    lines: list[str] = [f"{len(errors)} function(s) failed to compile:\n"]
    lines.append(f"  {'Function':<{func_col_width}}| {'Error'}")
    lines.append(f"  {'-' * func_col_width}+{'-' * error_col_width}")

    sep_line = f"  {'-' * func_col_width}+{'-' * error_col_width}"
    for func_name, summary in summaries.items():
        wrapped = textwrap.wrap(summary, width=max_error_col) or [summary]
        lines.append(f"  {func_name:<{func_col_width}}| {wrapped[0]}")
        for err_part in wrapped[1:]:
            lines.append(f"  {'':<{func_col_width}}| {err_part}")
        lines.append(sep_line)

    summary_text = "\n".join(lines)

    report_dir = os.path.join(output_dir, "report")
    detail_path = os.path.join(report_dir, "codegen_errors.txt")
    separator = "\n" + "=" * 72 + "\n"
    detail_parts = [f"  [{name}]\n{exc}" for name, exc in errors]
    detail_content = summary_text + "\n\n" + separator.join(detail_parts)
    try:
        os.makedirs(report_dir, exist_ok=True)
        with open(detail_path, "w") as f:
            f.write(detail_content)
        lines.append(f"\n  Full details: {detail_path}")
    except OSError:
        pass

    return "\n".join(lines)


def _run_ptoas(
    pto_path: str,
    output_path: str,
    ptoas_flags: list[str] | None = None,
) -> None:
    """Run the ptoas tool to compile a .pto file to C++.

    Locates ptoas via the PTOAS_ROOT env var, probing ``$PTOAS_ROOT/ptoas``
    (pre-v0.51 launcher), ``$PTOAS_ROOT/ptoas.sh`` (v0.55+ bundled-CPython
    launcher) then ``$PTOAS_ROOT/bin/ptoas``, or PATH fallback.
    ``PYPTO_PTOAS_TIMEOUT_SECONDS`` overrides the default 60-second deadline
    for each kernel. It must be a positive integer.

    Args:
        pto_path: Path to the input .pto file
        output_path: Path for the output .cpp file
        ptoas_flags: Additional flags to pass to ptoas (optional)

    Raises:
        FileNotFoundError: If the ptoas binary cannot be found
        ValueError: If PYPTO_PTOAS_TIMEOUT_SECONDS is not a positive integer
        RuntimeError: If ptoas is older than the pinned minimum, or compilation fails
    """
    ptoas_bin = _find_ptoas_binary()
    if ptoas_bin is None:
        ptoas_root = os.environ.get("PTOAS_ROOT")
        if ptoas_root:
            tried = ", ".join(f"'{os.path.join(ptoas_root, rel)}'" for rel in _PTOAS_RELATIVE_PATHS)
            raise FileNotFoundError(
                f"PTOAS_ROOT is set to '{ptoas_root}' but no executable ptoas was found there. "
                f"Tried: {tried}."
            )
        raise FileNotFoundError(
            "ptoas binary not found. Set PTOAS_ROOT to the extracted release directory, "
            f"or add ptoas to your PATH.\nDownload from: {_PTOAS_RELEASES_URL}"
        )
    version = _check_ptoas_version(ptoas_bin)

    timeout = _get_ptoas_timeout()
    cmd = [ptoas_bin, pto_path, "-o", output_path]
    try:
        if ptoas_flags:
            cmd.extend(resolve_buffer_id_flags(ptoas_bin, pto_path, ptoas_flags))
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"ptoas compilation timed out after {exc.timeout}s; "
            f"set {_PTOAS_TIMEOUT_ENV} to adjust the per-kernel deadline"
        ) from exc
    if result.returncode != 0:
        status = f"signal {-result.returncode}" if result.returncode < 0 else f"exit code {result.returncode}"
        detail = result.stderr.strip() or result.stdout.strip() or "no diagnostic output"
        raise RuntimeError(f"ptoas compilation failed: ({status}) {detail}\nAssembler: {version}")


_KERNEL_HEADER = """\
// Kernel Function: {func_name}
// Generated by PyPTO IR Compiler (PTO backend)

#include <cstdint>

#ifndef __gm__
#define __gm__
#endif

#ifndef __aicore__
#if defined(__CPU_SIM)
#define __aicore__
#else
#define __aicore__ [aicore]
#endif
#endif

{subblock_override}#include <pto/pto-inst.hpp>
#include "tensor.h"
{deferred_completion_include}
{urma_transfer_include}
{spmd_override}

using namespace pto;

"""

_DEFERRED_COMPLETION_ADAPTER = """\
// --- Deferred completion adapter ---
// ABI precondition: supported Simpler dispatchers provide kernel_entry with a
// valid LocalContext whose AsyncCtx owns a live deferred-completion slab.
// get_async_ctx intentionally follows that scheduler ABI directly.
//
// Provenance: every construct below except the address arithmetic and the
// `expected` range check is runtime policy owned by
// `runtime/src/{arch}/runtime/{rt}/runtime/async_kernel_api.h` and its
// siblings — AsyncCtx decoding, the slab-validity predicate, the SIMPLER_ERROR_*
// codes, and the flush discipline. That header's public surface is
// get_async_ctx / async_ctx_is_deferred / register_completion_condition /
// send_notification / save_expected_notification_counter; the `pto2::detail`
// calls on the error paths are deliberate, because no public entry point can
// publish an arbitrary error code and the writeback is mandatory for the
// scheduler to observe it.
//
// The __has_include guard on that header only proves it exists, not that it
// still matches. Compile tests cover the helper API; this static_assert also
// anchors kMaxDeferredConditionsPerWaiter in
// include/pypto/ir/transforms/utils/scope_outline_utils.h, which bounds the
// same budget at compile time without access to any runtime header.
static_assert(MAX_COMPLETIONS_PER_TASK == 64,
    "PyPTO's DeferredWaitContractValidator hard-codes 64 conditions per waiter; "
    "update kMaxDeferredConditionsPerWaiter in scope_outline_utils.h to match");

// Match the PTOAS C-linkage prototype while keeping this wrapper helper private.
extern "C" {
static __aicore__ void pypto_register_counter_completion(
    __gm__ int64_t* raw_args,
    __gm__ int32_t* counter_base,
    int64_t element_offset,
    int64_t expected)
{
    AsyncCtx ctx = get_async_ctx(raw_args);
    if (!async_ctx_is_deferred(ctx)) {
        // A supported dispatcher always supplies a live task token and slab.
        // If the token is corrupted but the slab pointers remain coherent,
        // publish a scheduler-visible error instead of returning as an
        // ordinary completed task. The task handle is opaque and remains
        // invalid: flush the two error fields directly instead of minting one.
        if (ctx.completion_count != nullptr && ctx.completion_error_code != nullptr) {
            *ctx.completion_count = 0;
            *ctx.completion_error_code = SIMPLER_ERROR_ASYNC_COMPLETION_INVALID;
            pto2::detail::defer_flush_range(ctx.completion_count, sizeof(*ctx.completion_count));
            pto2::detail::defer_flush_range(ctx.completion_error_code, sizeof(*ctx.completion_error_code));
#if defined(__CCE_KT_TEST__) || defined(__CCE_AICORE__) || defined(__DAV_C220__)
#if defined(__CPU_SIM)
            dsb(0);
#else
            dsb(DSB_DDR);
#endif
            pipe_barrier(PIPE_ALL);
#else
            __asm__ __volatile__("" ::: "memory");
#endif
            return;
        }
#if defined(__CPU_SIM)
        __builtin_trap();
#else
        trap();
#endif
    }

    const bool slab_is_valid =
        ctx.completion_count != nullptr &&
        ctx.completion_error_code != nullptr &&
        ctx.completion_entries != nullptr &&
        ctx.completion_capacity > 0 &&
        ctx.completion_capacity <= static_cast<uint32_t>(MAX_COMPLETIONS_PER_TASK);
    if (!slab_is_valid) {
        // A valid token with malformed slab metadata must never retire as a
        // successful ordinary task. If the count/error cache line is usable,
        // publish INVALID with a zero count; otherwise there is no safe path
        // to notify the scheduler, so fail the kernel immediately.
        if (ctx.completion_count != nullptr && ctx.completion_error_code != nullptr) {
            *ctx.completion_count = 0;
            *ctx.completion_error_code = SIMPLER_ERROR_ASYNC_COMPLETION_INVALID;
            pto2::detail::defer_flush(ctx);
            return;
        }
#if defined(__CPU_SIM)
        __builtin_trap();
#else
        trap();
#endif
    }

    constexpr int64_t kMaxExpected = 0x7fffffffLL;
    if (counter_base == nullptr || element_offset < 0 || expected < 0 || expected > kMaxExpected) {
        pto2::detail::defer_error(ctx, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        pto2::detail::defer_flush(ctx);
        return;
    }

    constexpr uint64_t kElementBytes = sizeof(int32_t);
    constexpr uint64_t kMaxAddress = ~static_cast<uint64_t>(0);
    const uint64_t base = reinterpret_cast<uint64_t>(counter_base);
    const uint64_t offset = static_cast<uint64_t>(element_offset);
    if ((base & (kElementBytes - 1u)) != 0u || offset > (kMaxAddress - base) / kElementBytes) {
        pto2::detail::defer_error(ctx, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        pto2::detail::defer_flush(ctx);
        return;
    }

    // Token construction, registration, and writeback are exactly the runtime's
    // public helper, so call it rather than restating its five token fields.
    // Its only failure is slab overflow, which it records itself as
    // ASYNC_WAIT_OVERFLOW — the accurate code, where REGISTRATION_FAILED
    // belongs to the mailbox drain layer. The other two rejections
    // register_completion_condition can make (invalid token, null slab
    // pointers) are already excluded above.
    save_expected_notification_counter(
        ctx,
        reinterpret_cast<volatile __gm__ void*>(base + offset * kElementBytes),
        static_cast<uint32_t>(expected));
}
} // extern "C"

"""

_DEFERRED_COMPLETION_INCLUDE = """\
#if defined(__has_include)
#if !__has_include("async_kernel_api.h")
#error "pld.system.defer_wait requires a Simpler runtime that provides async_kernel_api.h"
#endif
#endif
#include "async_kernel_api.h"
"""

_URMA_TRANSFER_INCLUDE = """\
#if defined(__has_include)
#if !__has_include("backend/urma/urma_completion_kernel.h")
#error "put_async/get_async require Simpler's urma_completion_kernel.h"
#endif
#if !__has_include("platform_comm/comm_context.h")
#error "put_async/get_async require Simpler's comm_context.h"
#endif
#endif
#include "backend/urma/urma_completion_kernel.h"
#include "platform_comm/comm_context.h"
"""

_URMA_ERROR_HELPER = """\
static __aicore__ void pypto_urma_fail(AsyncCtx& ctx, int32_t code) {
  if (ctx.completion_error_code == nullptr || *ctx.completion_error_code == SIMPLER_ERROR_NONE) {
    pto2::detail::defer_error(ctx, code);
  }
  pto2::detail::defer_flush(ctx);
}
"""

_URMA_SESSION_ADAPTER = """\
#if defined(PTO_URMA_SUPPORTED)
// A5 ships only .text. Map enum values without indexing a .rodata table.
struct PyptoUrmaPolicy {
  using Policy = pto::comm::urma::UrmaCqePolicy;
  using Mode = pto::comm::AsyncSubmitMode;
  Policy cqe = Policy::OneCqe;
  Mode submit = Mode::IMMEDIATE;
  uint32_t batch = static_cast<uint32_t>(-1);
};

extern "C" {
static __aicore__ void pypto_urma_set_view_config(
    PyptoUrmaPolicy& view, uint32_t policy, uint32_t mode, uint32_t batch_size) {
  using Policy = PyptoUrmaPolicy::Policy;
  using Mode = PyptoUrmaPolicy::Mode;
  view.cqe = policy == 0 ? Policy::OneCqe : policy == 1 ? Policy::NoCqe : Policy::Final;
  view.submit = mode == 0 ? Mode::IMMEDIATE : mode == 1 ? Mode::DEFER : Mode::DEFER_AND_SUBMIT;
  view.batch = batch_size;
}

static __aicore__ void pypto_urma_select_policy(
    pto::comm::AsyncSession& session, PyptoUrmaPolicy& view) {
  // Never copy an AsyncSession. The cursor and staged WQEs belong to the physical queue.
  if (session.cfg.urma.cqePolicy == view.cqe && session.submitMode == view.submit &&
      session.batchSize == view.batch) return;
  session.cfg.urma.cqePolicy = view.cqe;
  session.submitMode = view.submit;
  session.batchSize = view.batch;
}

static __aicore__ void pypto_urma_set_session_config(
    pto::comm::AsyncSession& session, uint32_t policy, uint32_t mode, uint32_t batch_size) {
  PyptoUrmaPolicy config;
  pypto_urma_set_view_config(config, policy, mode, batch_size);
  pypto_urma_select_policy(session, config);
}

static __aicore__ bool pypto_urma_wait_event(
    __gm__ int64_t* raw_args, pto::comm::AsyncEvent event, pto::comm::AsyncSession& session) {
  // ExternalPoller queues need Simpler to advance their tails. ISA Wait alone
  // only observes progress. HBG uses the issuing task's context to own the rows.
  AsyncCtx async = get_async_ctx(raw_args);
  return simpler::urma::wait_native_event(async, session, event);
}

static __aicore__ __gm__ int8_t* pypto_urma_workspace(__gm__ int64_t* comm_raw) {
  auto* comm = reinterpret_cast<__gm__ CommContext*>(comm_raw);
  auto& workspace = comm_workspace<CommWorkspaceKind::URMA>(*comm);
  if (!simpler::urma::valid_domain_workspace(workspace)) return nullptr;
  return reinterpret_cast<__gm__ int8_t*>(workspace.addr);
}

static __aicore__ void pypto_urma_check_status(__gm__ int64_t* raw_args, bool ok) {
  if (!ok) {
    AsyncCtx async = get_async_ctx(raw_args);
    pypto_urma_fail(async, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
  }
}
}
#endif
"""

_URMA_SCATTER_ADAPTER = """\
#if defined(PTO_URMA_SUPPORTED)
// Preserve the scratch slot geometry used by the shared async session.
struct alignas(64) PyptoScatterDescriptors {};
static_assert(sizeof(PyptoScatterDescriptors) == 64);

template <bool Native, typename T>
static __aicore__ pto::comm::AsyncEvent pypto_urma_scatter_get(
    __gm__ int64_t* raw_args, __gm__ int64_t* comm_raw, pto::comm::AsyncSession& session,
    __gm__ uint8_t* scratch, __gm__ T* dst, __gm__ T* src, int64_t nbytes, int64_t peer) {
  AsyncCtx async = get_async_ctx(raw_args);
  // The builder already published the error for an invalid session.
  if (!session.valid) return pto::comm::AsyncEvent::Failed(pto::comm::DmaEngine::URMA);
  auto* comm = reinterpret_cast<__gm__ CommContext*>(comm_raw);
  const auto offset = reinterpret_cast<uint64_t>(src) - comm->windowsIn[comm->rankId];
  const auto width = session.cfg.urma.qpCount;
  constexpr auto slots = __PYPTO_SCATTER_BYTES__ / sizeof(PyptoScatterDescriptors);
  if (width == 0 || session.qpIdxBase / width >= slots ||
      peer < 0 || static_cast<uint64_t>(peer) >= comm->rankNum ||
      static_cast<uint64_t>(peer) == static_cast<uint64_t>(comm->rankId) ||
      nbytes <= 0 || nbytes > (256LL << 20) || offset > comm->winSize ||
      static_cast<uint64_t>(nbytes) > comm->winSize - offset) {
    pypto_urma_fail(async, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    return pto::comm::AsyncEvent::Failed(pto::comm::DmaEngine::URMA);
  }
  (void)scratch;
  using FlatShape = pto::Shape<1, 1, 1, 1, pto::DYNAMIC>;
  using FlatStride = pto::Stride<pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, 1>;
  using Flat = pto::GlobalTensor<uint8_t, FlatShape, FlatStride>;
  const auto shape = FlatShape(1, 1, 1, 1, nbytes);
  const auto stride = FlatStride(nbytes, nbytes, nbytes, nbytes, 1);
  Flat destination(reinterpret_cast<__gm__ uint8_t*>(dst), shape, stride);
  Flat source(simpler::urma::peer_mr_ptr<uint8_t>(session.contextGm, peer, offset), shape, stride);
  // The one-segment DSL operation maps to this ISA revision's contiguous GET.
  // Only the deferred path registers completion with the enclosing Simpler task.
  if constexpr (Native) {
    auto event = pto::comm::TGET_ASYNC<pto::comm::DmaEngine::URMA>(
        destination, source, session, static_cast<uint32_t>(peer));
    if (event.postFailed) pypto_urma_fail(async, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    return event;
  }
  send_request_entry(async, UrmaTget(destination, source, session.contextGm,
                                    static_cast<uint32_t>(peer)), session);
  return {};
}
#endif
"""

_URMA_GATHER_ADAPTER = """\
#if defined(PTO_URMA_SUPPORTED)
// One cache line per physical sender in the task's GM scratch tensor. The
// immediate submission consumes the source descriptor before this slot is reused.
struct alignas(64) PyptoGatherDescriptors {
  pto::comm::GatherSegment source;
};
static_assert(sizeof(PyptoGatherDescriptors) == 64);

template <bool Native = false, typename T>
static __aicore__ pto::comm::AsyncEvent pypto_urma_gather_put(
    __gm__ int64_t* raw_args, __gm__ int64_t* comm_raw, pto::comm::AsyncSession& session,
    __gm__ uint8_t* scratch, __gm__ T* dst, __gm__ T* src, int64_t nbytes, int64_t peer) {
  AsyncCtx async = get_async_ctx(raw_args);
  // The builder already published the error for an invalid session.
  if (!session.valid) return pto::comm::AsyncEvent::Failed(pto::comm::DmaEngine::URMA);
  auto* comm = reinterpret_cast<__gm__ CommContext*>(comm_raw);
  // PUT's window-bound endpoint is dst, where GET's is src. The offset is taken
  // from this rank's window and re-based onto the peer's, exactly as V1 does for
  // whichever endpoint is remote.
  const auto offset = reinterpret_cast<uint64_t>(dst) - comm->windowsIn[comm->rankId];
  const auto width = session.cfg.urma.qpCount;
  constexpr auto slots = __PYPTO_SCATTER_BYTES__ / sizeof(PyptoGatherDescriptors);
  if (width == 0 || session.qpIdxBase / width >= slots ||
      peer < 0 || static_cast<uint64_t>(peer) >= comm->rankNum ||
      static_cast<uint64_t>(peer) == static_cast<uint64_t>(comm->rankId) ||
      nbytes <= 0 || nbytes > (256LL << 20) || offset > comm->winSize ||
      static_cast<uint64_t>(nbytes) > comm->winSize - offset) {
    pypto_urma_fail(async, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    return pto::comm::AsyncEvent::Failed(pto::comm::DmaEngine::URMA);
  }
  auto& desc = reinterpret_cast<__gm__ PyptoGatherDescriptors*>(scratch)[session.qpIdxBase / width];
  auto* destination = simpler::urma::peer_mr_ptr<uint8_t>(session.contextGm, peer, offset);
  desc.source.addr = reinterpret_cast<__gm__ const uint8_t*>(src);
  desc.source.length = static_cast<uint32_t>(nbytes);
#if !defined(__CPU_SIM)
  // The caller orders payload writes before submission. Publish the descriptors
  // here after this sender has prepared them.
  pto::comm::urma::DcciCachelines(reinterpret_cast<__gm__ uint8_t*>(&desc), sizeof(desc));
  dsb(DSB_DDR);
#endif
  // The issuing AIV owns native completion. Register only deferred requests with the task.
  if constexpr (Native) {
    auto event = pto::comm::TPUT_ASYNC<pto::comm::DmaEngine::URMA>(
        destination, &desc.source, 1, session, static_cast<uint32_t>(peer));
    if (event.postFailed) pypto_urma_fail(async, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    return event;
  }
  send_request_entry(async, UrmaTput(destination, &desc.source, 1, static_cast<uint32_t>(peer)), session);
  return {};
}
#endif
"""

_URMA_TRANSFER_ADAPTER_TEMPLATE = """\
// --- URMA async transfer adapter ---
// V1 completion is owned by the enclosing task: the helpers below only submit
// the request and register its completion condition. They never poll or wait,
// and returning does not mean the transfer has completed.
//
// ABI: pypto codegen emits
//   func.call @pypto_urma_{put,get}_async_<dtype>(
//       raw_args, comm_ctx, dst_base, src_base,
//       dst_byte_offset, src_byte_offset, nbytes, peer,
//       dst_extent, src_extent)
// The C++ definitions below use the same argument order. The local endpoint may
// be a plain tensor; the remote address is resolved through the peer MR.
// ``dst_extent``/``src_extent`` are each endpoint tensor view's byte span
// (including any stride gaps). The window check alone cannot bound a dynamic
// subregion to the tensor that owns it: the window holds every registered
// buffer, so a runtime offset past one tensor but inside the window would
// otherwise overwrite a neighbour. Static subregions are already bounded by
// the IR verifier; these extents carry the same bound to runtime.
template <typename T, bool kPut>
static __aicore__ void pypto_urma_transfer_impl(
    __gm__ int64_t* raw_args,
    __gm__ int64_t* comm_ctx_raw,
    __gm__ T* dst_base,
    __gm__ T* src_base,
    int64_t dst_off,
    int64_t src_off,
    int64_t nbytes,
    int64_t peer,
    int64_t dst_extent,
    int64_t src_extent)
{
  if (raw_args == nullptr) {
#if defined(__CPU_SIM)
    __builtin_trap();
#else
    trap();
#endif
    return;
  }

  AsyncCtx ctx = get_async_ctx(raw_args);

  if (comm_ctx_raw == nullptr || dst_base == nullptr || src_base == nullptr ||
      dst_off < 0 || src_off < 0 || nbytes <= 0 ||
      dst_extent <= 0 || src_extent <= 0 ||
      nbytes % static_cast<int64_t>(sizeof(T)) != 0) {
    pypto_urma_fail(ctx, static_cast<int32_t>(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID));
    return;
  }

  __gm__ CommContext* comm = reinterpret_cast<__gm__ CommContext*>(comm_ctx_raw);
  const uint64_t workspace_addr =
      comm_workspace<CommWorkspaceKind::URMA>(*comm).addr;
  if (workspace_addr == 0 || peer < 0 ||
      static_cast<uint64_t>(peer) >= static_cast<uint64_t>(comm->rankNum) ||
      static_cast<uint64_t>(peer) == static_cast<uint64_t>(comm->rankId) ||
      comm->windowsIn[comm->rankId] == 0) {
    pypto_urma_fail(ctx, static_cast<int32_t>(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID));
    return;
  }

  auto* workspace = reinterpret_cast<__gm__ uint8_t*>(workspace_addr);
  const int64_t elems = static_cast<int64_t>(nbytes) / static_cast<int64_t>(sizeof(T));
  // Address arithmetic stays in integers until every range is validated: a
  // typed pointer formed past the end of an allocation is already undefined
  // behavior, even if the next line would reject it. Bounds are checked with
  // subtraction, not by adding nbytes, so an offset near the top of the
  // address space cannot wrap the sum. The tensor extent is measured from the
  // endpoint view's base, so the view-relative offset is the one to compare;
  // `remote_off` is measured from the window base and is only for the window
  // check and peer address.
  constexpr uint64_t kMaxAddress = ~static_cast<uint64_t>(0);
  const uint64_t bytes = static_cast<uint64_t>(nbytes);
  const uint64_t local_off = static_cast<uint64_t>(kPut ? src_off : dst_off);
  const uint64_t local_extent = static_cast<uint64_t>(kPut ? src_extent : dst_extent);
  const uint64_t remote_view_off = static_cast<uint64_t>(kPut ? dst_off : src_off);
  const uint64_t remote_extent = static_cast<uint64_t>(kPut ? dst_extent : src_extent);
  const uint64_t local_base_abs =
      reinterpret_cast<uint64_t>(kPut ? src_base : dst_base);
  const uint64_t remote_base_abs =
      reinterpret_cast<uint64_t>(kPut ? dst_base : src_base);
  const uint64_t local_window = comm->windowsIn[comm->rankId];
  // The local endpoint may be outside the remote endpoint's communication window.
  if (local_off > local_extent || bytes > local_extent - local_off ||
      remote_view_off > remote_extent || bytes > remote_extent - remote_view_off ||
      local_off > kMaxAddress - local_base_abs ||
      remote_view_off > kMaxAddress - remote_base_abs) {
    pypto_urma_fail(ctx, static_cast<int32_t>(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID));
    return;
  }
  const uint64_t local_abs = local_base_abs + local_off;
  const uint64_t remote_abs = remote_base_abs + remote_view_off;
  if (remote_abs < local_window) {
    pypto_urma_fail(ctx, static_cast<int32_t>(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID));
    return;
  }
  const uint64_t remote_off = remote_abs - local_window;
  if (remote_off > comm->winSize || bytes > comm->winSize - remote_off) {
    pypto_urma_fail(ctx, static_cast<int32_t>(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID));
    return;
  }
  __gm__ T* local = reinterpret_cast<__gm__ T*>(local_abs);
  __gm__ T* remote = simpler::urma::peer_mr_ptr<T>(
      workspace, static_cast<uint32_t>(peer), remote_off);

  using FlatShape = pto::Shape<1, 1, 1, 1, pto::DYNAMIC>;
  using FlatStride =
      pto::Stride<pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, 1>;
  using Flat = pto::GlobalTensor<T, FlatShape, FlatStride>;
  const auto shape = FlatShape(1, 1, 1, 1, elems);
  const auto stride = FlatStride(elems, elems, elems, elems, 1);
  Flat dst_tensor(kPut ? remote : local, shape, stride);
  Flat src_tensor(kPut ? local : remote, shape, stride);

  // TPUT reads a local source, and a TGET may read a peer source that was
  // populated from a local store before the cross-rank handshake. In both
  // directions the preceding local stores must be visible before submission.
  pipe_barrier(PIPE_ALL);
  const bool submitted =
      kPut ? send_request_entry(
                 ctx, UrmaTput(dst_tensor, src_tensor, workspace,
                               static_cast<uint32_t>(peer)))
           : send_request_entry(
                 ctx, UrmaTget(dst_tensor, src_tensor, workspace,
                               static_cast<uint32_t>(peer)));
  if (!submitted) {
    // The submission path already published the failing chunk's error code;
    // flush the registered conditions so the scheduler observes them.
    pto2::detail::defer_flush(ctx);
  }
}

__PYPTO_URMA_WRAPPERS__
"""


def _const_int_from_shape_expr(expr: object) -> int | None:
    if isinstance(expr, _ir_core.ConstInt):
        return int(expr.value)
    return None


def _invert_var_plus_minus_const(
    dim_expr: _ir_core.BinaryExpr, target_var: _ir_core.Var, shape_expr: str, *, subtract: bool
) -> str | None:
    left, right = dim_expr.left, dim_expr.right
    if isinstance(left, _ir_core.Var) and left.same_as(target_var):
        c = _const_int_from_shape_expr(right)
        if c is None:
            return None
        return f"({shape_expr} + {c})" if subtract else f"({shape_expr} - {c})"
    if isinstance(right, _ir_core.Var) and right.same_as(target_var):
        c = _const_int_from_shape_expr(left)
        if c is None:
            return None
        if subtract:
            return f"({c} - {shape_expr})"
        return f"({shape_expr} - {c})"
    return None


def _invert_var_mul_const(
    dim_expr: _ir_core.BinaryExpr, target_var: _ir_core.Var, shape_expr: str
) -> str | None:
    # ``Mul`` is commutative: both ``(var, c)`` and ``(c, var)`` invert to ``shape / c``.
    left, right = dim_expr.left, dim_expr.right
    if isinstance(left, _ir_core.Var) and left.same_as(target_var):
        c = _const_int_from_shape_expr(right)
        if c is None or c == 0:
            return None
        return f"({shape_expr} / {c})"
    if isinstance(right, _ir_core.Var) and right.same_as(target_var):
        c = _const_int_from_shape_expr(left)
        if c is None or c == 0:
            return None
        return f"({shape_expr} / {c})"
    return None


def _invert_shape_dim_for_var(
    dim_expr: object,
    target_var: _ir_core.Var,
    tensor_name: str,
    dim_idx: int,
) -> str | None:
    """Return a C expression recovering target_var from shapes[dim_idx], or None if non-invertible."""
    shape_expr = f"static_cast<int64_t>({tensor_name}_tensor->shapes[{dim_idx}])"
    if isinstance(dim_expr, _ir_core.Var) and dim_expr.same_as(target_var):
        return shape_expr
    if isinstance(dim_expr, _ir_core.Add):
        return _invert_var_plus_minus_const(dim_expr, target_var, shape_expr, subtract=False)
    if isinstance(dim_expr, _ir_core.Sub):
        return _invert_var_plus_minus_const(dim_expr, target_var, shape_expr, subtract=True)
    if isinstance(dim_expr, _ir_core.Mul):
        return _invert_var_mul_const(dim_expr, target_var, shape_expr)
    # FloorDiv loses the remainder. Without a divisibility proof, shape * c
    # is not the original symbol (e.g. 11 // 5 == 2 but 2 * 5 != 11).
    return None


def _is_invertible_shape_dim_for_var(dim_expr: object, target_var: _ir_core.Var) -> bool:
    """Return True iff ``_invert_shape_dim_for_var`` can recover ``target_var`` from this dim.

    Pure predicate -- does not depend on tensor name / dim index. Use this when
    comparing source candidates (so we don't allocate a throwaway C-string).
    """
    return _invert_shape_dim_for_var(dim_expr, target_var, "", 0) is not None


def _append_dynamic_dim_unpacking(
    func: _ir_core.Function,
    tensor_params: list[_ir_core.Var],
    used_c_names: set[str],
    lines: list[str],
    var_names: list[str],
) -> None:
    """Append C++ lines that recover dynamic shape Vars from runtime tensor shapes.

    The per-expression walk is delegated to ``codegen.collect_vars_from_shape_expr``,
    the same C++ helper that drives the trailing ``%argN: index`` params on the
    emitted ``func.func`` signature -- so the wrapper's forward-call argument
    order is in lockstep with the compiled kernel by construction.

    Dedup across dims/params uses ``Var.unique_id`` (stable C++ identity) because
    Python binding wrappers can differ for the same underlying C++ Var; the
    per-call dedup inside ``collect_vars_from_shape_expr`` uses raw ``Var*``.
    """
    # Use the exact same signature analysis as PTO codegen. A symbol explicitly
    # passed as a scalar must never be reconstructed from a descriptor as well.
    dyn_var_order = _codegen_core.collect_tensor_shape_dyn_vars(func)
    required = {var.unique_id for var in dyn_var_order}
    dyn_var_best: dict[int, tuple[_ir_core.Var, int, object]] = {}
    for param in tensor_params:
        assert isinstance(param.type, _ir_core.TensorType)
        for dim_idx, dim in enumerate(param.type.shape):
            for dyn_var in _codegen_core.collect_vars_from_shape_expr(dim):
                key = dyn_var.unique_id
                if key not in required:
                    continue
                if key not in dyn_var_best:
                    dyn_var_best[key] = (param, dim_idx, dim)
                    continue
                _, _, src_expr = dyn_var_best[key]
                # Upgrade source if the previous one was non-invertible and this one is.
                if not _is_invertible_shape_dim_for_var(
                    src_expr, dyn_var
                ) and _is_invertible_shape_dim_for_var(dim, dyn_var):
                    dyn_var_best[key] = (param, dim_idx, dim)

    for dyn_var in dyn_var_order:
        source_param, source_dim_idx, source_expr = dyn_var_best[dyn_var.unique_id]
        source_tensor = source_param.name_hint
        value_expr = _invert_shape_dim_for_var(
            source_expr,
            dyn_var,
            source_tensor,
            source_dim_idx,
        )
        if value_expr is None:
            raise ValueError(
                f"Cannot recover dynamic dimension '{dyn_var.name_hint}' for kernel wrapper "
                f"codegen: it only appears inside non-invertible shape expressions "
                f"(seen as {source_tensor}.shapes[{source_dim_idx}] = {source_expr}). "
                f"Wrapper extraction supports 'var' and single-var affine forms "
                f"(var +/-/* const_int) shape expressions; pass the variable as an explicit "
                f"scalar parameter, or expose it in at least one tensor parameter in one of these "
                f"forms so the runtime shape can be inverted back into the variable's value."
            )
        var_name = dyn_var.name_hint
        if var_name in used_c_names:
            suffix = 1
            while f"{var_name}_{suffix}" in used_c_names:
                suffix += 1
            var_name = f"{var_name}_{suffix}"
        used_c_names.add(var_name)
        lines.append(f"    // Extract dynamic dim: {var_name}")
        lines.append(f"    int64_t {var_name} = {value_expr};")
        lines.append("")
        var_names.append(var_name)


def _generate_arg_unpacking(func: _ir_core.Function, *, uses_spmd: bool = False) -> tuple[str, list[str]]:
    """Generate C++ code to unpack ``int64_t* args`` into typed locals.

    Args[] are dispatched in tensors-first order (all tensors, then scalars),
    matching the PTOParam dispatch convention and the MLIR func.func signature
    order emitted by PTOCodegen. The returned var_names list is also in
    tensors-first order, matching the compiled ptoas function parameter order.

    Returns:
        A tuple of (C++ unpacking code, list of local variable names in
        tensors-first order).
    """
    lines: list[str] = []
    var_names: list[str] = []

    # Separate params into tensors and scalar-like values for tensors-first dispatch order.
    # CommCtxType is materialized as an explicit scalar payload by
    # MaterializeDistTensorCtx and lowered to a GM int64_t* in the wrapper.
    tensor_params = [p for p in func.params if isinstance(p.type, _ir_core.TensorType)]
    scalar_params = [
        p for p in func.params if isinstance(p.type, (_ir_core.ScalarType, _ir_core.CommCtxType))
    ]
    other_params = [
        p
        for p in func.params
        if not isinstance(p.type, (_ir_core.TensorType, _ir_core.ScalarType, _ir_core.CommCtxType))
    ]
    if other_params:
        raise ValueError(
            f"Unsupported parameter type(s) for wrapper generation in function {func.name}: "
            + ", ".join(f"{p.name_hint}: {type(p.type).__name__}" for p in other_params)
        )

    # CoreTaskArgs has fixed payload capacities (task_interface/arg_direction.h).
    # Shape captures consume scalar slots; descriptor-derived dimensions and
    # runtime-owned hidden arguments do not. Diagnose overflow before dispatch.
    for kind, count, limit in (("tensor", len(tensor_params), 32), ("scalar", len(scalar_params), 16)):
        if count > limit:
            raise ValueError(
                f"Kernel '{func.name}' requires {count} {kind} arguments; "
                f"the runtime payload supports at most {limit}"
            )

    scalar_start_idx = len(tensor_params)

    # Unpack tensors: args[0..N_tensors-1]
    for i, param in enumerate(tensor_params):
        param_name = param.name_hint
        assert isinstance(param.type, _ir_core.TensorType)
        c_type = param.type.dtype.to_c_type_string()
        lines.append(f"    // Unpack tensor: {param_name}")
        lines.append(f"    __gm__ Tensor* {param_name}_tensor = reinterpret_cast<__gm__ Tensor*>(args[{i}]);")
        if param_name == "__gm_pipe_buffer" and uses_spmd:
            lines.append("    // SPMD: shard GM pipe workspace by logical block_idx to avoid overlap.")
            lines.append("    int64_t __pypto_gm_block_num = static_cast<int64_t>(__pypto_spmd_block_num);")
            lines.append("    if (__pypto_gm_block_num <= 0) __pypto_gm_block_num = 1;")
            lines.append(
                f"    int64_t __pypto_gm_total_elems = static_cast<int64_t>({param_name}_tensor->shapes[0]);"
            )
            lines.append(
                "    int64_t __pypto_gm_elems_per_block = __pypto_gm_total_elems / __pypto_gm_block_num;"
            )
            lines.append(
                "    int64_t __pypto_gm_block_offset = static_cast<int64_t>(__pypto_spmd_block_idx) * "
                "__pypto_gm_elems_per_block;"
            )
            lines.append(
                f"    __gm__ {c_type}* {param_name} = "
                f"reinterpret_cast<__gm__ {c_type}*>({param_name}_tensor->buffer.addr) + "
                f"{param_name}_tensor->start_offset + __pypto_gm_block_offset;"
            )
        else:
            lines.append(
                f"    __gm__ {c_type}* {param_name} = "
                f"reinterpret_cast<__gm__ {c_type}*>("
                f"{param_name}_tensor->buffer.addr) + {param_name}_tensor->start_offset;"
            )
        lines.append("")
        var_names.append(param_name)

    # Unpack scalars: args[N_tensors..]
    for j, param in enumerate(scalar_params):
        param_name = param.name_hint
        arg_idx = scalar_start_idx + j
        if isinstance(param.type, _ir_core.CommCtxType):
            lines.append(f"    // Unpack CommContext: {param_name}")
            lines.append(
                f"    __gm__ int64_t* {param_name} = reinterpret_cast<__gm__ int64_t*>(args[{arg_idx}]);"
            )
            lines.append("")
            var_names.append(param_name)
            continue
        assert isinstance(param.type, _ir_core.ScalarType)
        c_type = param.type.dtype.to_c_type_string()
        lines.append(f"    // Unpack scalar: {param_name}")
        lines.append(f"    union {{ uint64_t u64; {c_type} val; }} {param_name}_conv;")
        lines.append(f"    {param_name}_conv.u64 = args[{arg_idx}];")
        lines.append(f"    {c_type} {param_name} = {param_name}_conv.val;")
        lines.append("")
        var_names.append(param_name)

    # Extract dynamic dim values from tensor structs (shapes[] holds current view shape at runtime).
    # Dedup by Var.unique_id (stable C++ identity) -- name_hint is cosmetic, and Python wrapper
    # id() can differ across binding calls for the same underlying C++ Var.
    # Tensor dims may be expressions (e.g. ``batch_padded * 128``); we recover the Var value by
    # inverting the shape. The walk is two-phase: if a Var first appears in a non-invertible
    # expression and only later in an invertible one, emit-on-first-sighting would pin it to
    # the wrong tensor.
    used_c_names: set[str] = set(var_names)
    used_c_names.update(f"{p.name_hint}_tensor" for p in tensor_params)
    used_c_names.update(
        f"{p.name_hint}_conv" for p in scalar_params if isinstance(p.type, _ir_core.ScalarType)
    )
    _append_dynamic_dim_unpacking(func, tensor_params, used_c_names, lines, var_names)

    return "\n".join(lines), var_names


def _get_fixed_subblock_id(
    func: _ir_core.Function, *, abi: _backend_core.AscendKernelAbi | None = None
) -> int | None:
    """Return the fixed lane id for legacy split-specialized AIV wrappers."""
    return (abi if abi is not None else _backend_core.analyze_ascend_kernel_abi(func)).fixed_subblock_id


_REG_SATURATION_OPS = frozenset({_ir_core.get_op("reg.convert").name})
_TILE_CAST_OP = _ir_core.get_op("tile.cast").name
_BUFFER_CAST_OP = _ir_core.get_op("buffer.cast").name
_URMA_PUT_ASYNC_OP = _ir_core.get_op("pld.tensor.put_async").name
_URMA_GET_ASYNC_OP = _ir_core.get_op("pld.tensor.get_async").name
_URMA_SCATTER_OP = _ir_core.get_op("pld.tile.get_async").name
_URMA_GATHER_OP = _ir_core.get_op("pld.tile.put_async").name
_URMA_SESSION_OP = _ir_core.get_op("pld.system.make_session").name
_URMA_EVENT_OPS = frozenset({_URMA_SCATTER_OP, _URMA_GATHER_OP})


def _function_uses_ops(
    func: _ir_core.Function,
    op_names: frozenset[str],
    predicate: Callable[[_ir_core.Call], bool] | None = None,
) -> bool:
    """Return whether the function body invokes any op in ``op_names``.

    A recursive ``IRVisitor`` also detects calls inside expressions, branches, and loops.
    """

    class _OpFinder(_ir_core.IRVisitor):
        def __init__(self) -> None:
            super().__init__()
            self.found = False

        def visit_call(self, op: _ir_core.Call) -> None:
            if self.found:
                return
            ir_op = getattr(op, "op", None)
            if isinstance(ir_op, _ir_core.Op) and ir_op.name in op_names:
                if predicate is None or predicate(op):
                    self.found = True
                    return
            super().visit_call(op)

    finder = _OpFinder()
    finder.visit_stmt(func.body)
    return finder.found


def _function_uses_saturating_reg_convert(func: _ir_core.Function) -> bool:
    return _function_uses_ops(func, _REG_SATURATION_OPS, lambda op: "saturate" in op.kwargs)


def _uses_reg_saturation(func: _ir_core.Function, program: _ir_core.Program | None = None) -> bool:
    """Return whether the entry or a reachable device helper uses a per-instruction saturation flag."""
    funcs = [func] if program is None else _with_device_helpers([func], program)
    return any(_function_uses_saturating_reg_convert(f) for f in funcs)


def _uses_bf16_to_fp16_tile_cast(func: _ir_core.Function, program: _ir_core.Program | None = None) -> bool:
    """Find BF16 -> FP16 casts that rely on A5 USE_GLOBAL mode, including after buffer lowering."""

    def is_bf16_to_fp16(op: _ir_core.Call) -> bool:
        if op.op.name == _TILE_CAST_OP:
            src_type = op.args[0].type if op.args else None
            dst_type = op.type
        else:
            if len(op.args) < 2:
                return False
            src_type, dst_type = op.args[0].type, op.args[1].type
        return (
            getattr(src_type, "dtype", None) == _DataType.BF16
            and getattr(dst_type, "dtype", None) == _DataType.FP16
        )

    funcs = [func] if program is None else _with_device_helpers([func], program)
    cast_ops = frozenset({_TILE_CAST_OP, _BUFFER_CAST_OP})
    return any(_function_uses_ops(f, cast_ops, is_bf16_to_fp16) for f in funcs)


def _uses_dynamic_subblock_id(
    func: _ir_core.Function, *, abi: _backend_core.AscendKernelAbi | None = None
) -> bool:
    """Return whether the function reads subblock id from the runtime payload."""
    return (abi if abi is not None else _backend_core.analyze_ascend_kernel_abi(func)).uses_subblock_param


def _uses_sdma_workspace(func: _ir_core.Function) -> bool:
    """Return whether the function needs the runtime-owned SDMA workspace."""
    return _backend_core.analyze_ascend_kernel_abi(func).uses_sdma_workspace


def _uses_deferred_completion(
    func: _ir_core.Function, *, abi: _backend_core.AscendKernelAbi | None = None
) -> bool:
    """Return whether the wrapper must expose the scheduler AsyncCtx."""
    return (
        abi if abi is not None else _backend_core.analyze_ascend_kernel_abi(func)
    ).uses_deferred_completion


def _uses_urma_transfer(func: _ir_core.Function) -> bool:
    """Return whether the wrapper must expose the URMA async transfer adapter."""
    return _backend_core.analyze_ascend_kernel_abi(func).uses_urma_transfer


def _collect_urma_transfer_dtypes(func: _ir_core.Function) -> set[tuple[str, _DataType, bool]]:
    """Collect the op, element type and native-submission flag for each required wrapper."""

    class _UrmaFinder(_ir_core.IRVisitor):
        def __init__(self) -> None:
            super().__init__()
            self.pairs: set[tuple[str, _DataType, bool]] = set()

        def visit_call(self, op: _ir_core.Call) -> None:
            ir_op = getattr(op, "op", None)
            if isinstance(ir_op, _ir_core.Op) and op.args:
                name = ir_op.name
                if name in {_URMA_PUT_ASYNC_OP, _URMA_GET_ASYNC_OP, *_URMA_EVENT_OPS}:
                    endpoint = op.args[0].type
                    if isinstance(endpoint, _ir_core.TensorType):
                        native = name in _URMA_EVENT_OPS and op.attrs.get("completion_mode") == "wait"
                        self.pairs.add((name, endpoint.dtype, native))
            super().visit_call(op)

    finder = _UrmaFinder()
    finder.visit_stmt(func.body)
    return finder.pairs


def _generate_urma_transfer_adapter(*functions: _ir_core.Function) -> str:
    """Render the C++ adapter for the async transfers in *func*.

    The PTOAS declaration is dtype-suffixed, so only the ``(put, dtype)`` /
    ``(get, dtype)`` pairs actually present get a C++ definition. The generic
    implementation is shared.
    """
    rdma_functions = tuple(func for func in functions if uses_rdma(func))
    functions = tuple(func for func in functions if not uses_rdma(func))
    pairs = {pair for func in functions for pair in _collect_urma_transfer_dtypes(func)}
    parts: list[str] = []
    if rdma_functions:
        parts.append(generate_rdma_adapter(*rdma_functions))
    if any(_function_uses_ops(func, frozenset({_URMA_SESSION_OP})) for func in functions):
        parts.append(_URMA_SESSION_ADAPTER)
    wrappers: list[str] = []
    scatter_wrappers: list[str] = []
    gather_wrappers: list[str] = []
    for name, dtype, native in sorted(pairs, key=lambda item: (item[0], str(item[1]), item[2])):
        suffix = _codegen_core.data_type_to_mlir(dtype)
        if name in _URMA_EVENT_OPS:
            suffix = suffix.removeprefix("!pto.")
        if suffix.startswith("!pto.") or suffix in {"index", "i1"}:
            raise ValueError(f"{name} does not support element type {suffix!r}")
        cpp_type = dtype.to_c_type_string()
        if name in _URMA_EVENT_OPS:
            result = "pto::comm::AsyncEvent" if native else "void"
            args = "args, comm, session, scratch, dst, src, bytes, peer"
            if name == _URMA_GATHER_OP:
                typed_wrappers = gather_wrappers
                symbol = "pypto_urma_native_put" if native else "pypto_urma_gather_put"
                helper = "return pypto_urma_gather_put<true>" if native else "pypto_urma_gather_put"
            else:
                typed_wrappers = scatter_wrappers
                symbol = "pypto_urma_native_get" if native else "pypto_urma_scatter_get"
                helper = "return pypto_urma_scatter_get<true>" if native else "pypto_urma_scatter_get<false>"
            typed_wrappers.append(
                f'extern "C" {{ static __aicore__ {result} {symbol}_{suffix}(\n'
                "    __gm__ int64_t* args, __gm__ int64_t* comm, pto::comm::AsyncSession& session,\n"
                f"    __gm__ uint8_t* scratch, __gm__ {cpp_type}* dst, __gm__ {cpp_type}* src,\n"
                f"    int64_t bytes, int64_t peer) {{\n  {helper}({args});\n}} }}"
            )
            continue
        is_put = name == _URMA_PUT_ASYNC_OP
        op = "put" if is_put else "get"
        k_put = "true" if is_put else "false"
        wrappers.append(
            'extern "C" {\n'
            f"static __aicore__ void pypto_urma_{op}_async_{suffix}(\n"
            "    __gm__ int64_t* raw_args, __gm__ int64_t* comm_ctx_raw,\n"
            f"    __gm__ {cpp_type}* dst_base, __gm__ {cpp_type}* src_base,\n"
            "    int64_t dst_off, int64_t src_off, int64_t nbytes, int64_t peer,\n"
            "    int64_t dst_extent, int64_t src_extent) {\n"
            f"  pypto_urma_transfer_impl<{cpp_type}, {k_put}>(\n"
            "      raw_args, comm_ctx_raw, dst_base, src_base, dst_off, src_off, nbytes, peer,\n"
            "      dst_extent, src_extent);\n"
            "}\n"
            '} // extern "C"'
        )
    if wrappers:
        parts.append(
            _URMA_TRANSFER_ADAPTER_TEMPLATE.replace("__PYPTO_URMA_WRAPPERS__", "\n\n".join(wrappers))
        )
    for template, typed_wrappers in (
        (_URMA_SCATTER_ADAPTER, scatter_wrappers),
        (_URMA_GATHER_ADAPTER, gather_wrappers),
    ):
        if typed_wrappers:
            adapter = template.replace("__PYPTO_SCATTER_BYTES__", str(_get_urma_descriptor_scratch_bytes()))
            parts.extend([adapter, "#if defined(PTO_URMA_SUPPORTED)", *typed_wrappers, "#endif"])
    return "\n".join([_URMA_ERROR_HELPER, *parts]) if parts else ""


def _uses_l2_cache_offset(
    func: _ir_core.Function, *, abi: _backend_core.AscendKernelAbi | None = None
) -> bool:
    """Return whether the wrapper must forward the device L2 no-cache alias offset."""
    return (abi if abi is not None else _backend_core.analyze_ascend_kernel_abi(func)).uses_l2_cache_offset


def _requires_dual_aiv_dispatch(
    func: _ir_core.Function, *, abi: _backend_core.AscendKernelAbi | None = None
) -> bool:
    """Return whether the function must be dispatched on both AIV lanes."""
    return (
        abi if abi is not None else _backend_core.analyze_ascend_kernel_abi(func)
    ).requires_dual_aiv_dispatch


def _uses_spmd_block_ops(func: _ir_core.Function) -> bool:
    """Return whether the function receives logical SPMD block identity from the runtime."""
    return _backend_core.analyze_ascend_kernel_abi(func).uses_spmd_block_ops


def _runtime_split_fifo_endpoint_counts(
    func: _ir_core.Function, *, abi: _backend_core.AscendKernelAbi | None = None
) -> tuple[int, int]:
    """Return split AIV ``(TPUSH, TPOP)`` endpoint counts needing runtime lane identity."""
    if abi is None:
        abi = _backend_core.analyze_ascend_kernel_abi(func)
    if not _requires_dual_aiv_dispatch(func, abi=abi):
        return 0, 0
    return abi.runtime_split_fifo_push_count, abi.runtime_split_fifo_pop_count


def _find_matching_delimiter(
    code: str,
    start: int,
    opening: str,
    closing: str,
) -> int:
    """Return the matching delimiter index in generated PTOAS C++."""

    if start < 0 or start >= len(code) or code[start] != opening:
        return -1
    depth = 0
    for index in range(start, len(code)):
        char = code[index]
        if char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return index
    return -1


def _find_ptoas_function(
    func_name: str,
    ptoas_code: str,
) -> tuple[int, int, int, int]:
    """Locate one named function in preprocessed PTOAS C++."""

    pattern = re.compile(rf"\bstatic\s+__aicore__\s+void\s+{re.escape(func_name)}\s*(\()")
    matches = list(pattern.finditer(ptoas_code))
    if len(matches) != 1:
        raise RuntimeError(f"{func_name}: expected exactly one PTOAS function definition, got {len(matches)}")

    match = matches[0]
    params_start = match.start(1)
    params_end = _find_matching_delimiter(ptoas_code, params_start, "(", ")")
    if params_end < 0:
        raise RuntimeError(f"{func_name}: malformed PTOAS function parameter list")
    body_start = ptoas_code.find("{", params_end)
    if body_start < 0:
        raise RuntimeError(f"{func_name}: malformed PTOAS function body")
    body_end = _find_matching_delimiter(ptoas_code, body_start, "{", "}")
    if body_end < 0:
        raise RuntimeError(f"{func_name}: unterminated PTOAS function body")
    return params_start, params_end, body_start, body_end


def _honor_runtime_aiv_lane_control(
    func: _ir_core.Function, ptoas_code: str, *, abi: _backend_core.AscendKernelAbi | None = None
) -> str:
    """Retain explicit runtime lane control across PTOAS's no-split lowering.

    PTOAS recognizes its native subblock op as explicit control. PyPTO instead
    forwards the runtime lane through a synthetic parameter, so pinned PTOAS
    can add an extra hardware-AIV0 guard around even the shared pipe setup.
    Remove only that generated prologue guard for an explicitly dual-dispatched
    AIV function with a dynamic runtime lane. Its authored IR control remains.
    """
    if abi is None:
        abi = _backend_core.analyze_ascend_kernel_abi(func)
    if not abi.needs_runtime_aiv_lane_prologue_strip:
        return ptoas_code
    guard_pattern = re.compile(r"if\s*\(\s*get_subblockid\(\)\s*==\s*0\s*\)\s*\{")
    if not guard_pattern.search(ptoas_code):
        return ptoas_code
    _, _, body_start, body_end = _find_ptoas_function(func.name, ptoas_code)
    body = ptoas_code[body_start + 1 : body_end]
    prologue = re.search(
        r"#if\s+defined\(__DAV_VEC__\)\s*"
        r"set_mask_norm\(\);\s*set_vector_mask\(-1,\s*-1\);\s*"
        r"(?P<guard>if\s*\(\s*get_subblockid\(\)\s*==\s*0\s*\)\s*\{)",
        body,
    )
    if prologue is None:
        if guard_pattern.search(body):
            raise RuntimeError(f"{func.name}: unrecognized PTOAS single-lane guard with runtime AIV control")
        return ptoas_code
    guard_start = body_start + 1 + prologue.start("guard")
    opening = body_start + prologue.end("guard")
    closing = _find_matching_delimiter(ptoas_code, opening, "{", "}")
    if (
        closing < 0
        or closing >= body_end
        or not re.match(r"\s*#endif\s*//\s*__DAV_VEC__", ptoas_code[closing + 1 : body_end])
    ):
        raise RuntimeError(f"{func.name}: malformed PTOAS no-split vector prologue guard")
    return ptoas_code[:guard_start] + ptoas_code[opening + 1 : closing] + ptoas_code[closing + 1 :]


_SPLIT_FIFO_TEMPLATE_MARKERS = (
    "TileSplitAxis::TILE_UP_DOWN",
    "TileSplitAxis::TILE_LEFT_RIGHT",
    "TileSplitAxis::TILE_UP_DOWN_ODD",
    "TileSplitAxis::TILE_LEFT_RIGHT_ODD",
)

_RUNTIME_SPLIT_FIFO_LANE_ARG = "PYPTO_SPLIT_RUNTIME_LANE_ARG"

_A2A3_SPLIT_FIFO_BRIDGE = """\
#if defined(__CPU_SIM) || defined(__COSTMODEL)
#define PYPTO_SPLIT_RUNTIME_LANE_ARG(subblock_id)
#define pypto_runtime_TALLOC TALLOC
#define pypto_runtime_TPUSH TPUSH
#define pypto_runtime_TPOP TPOP
#else
#define PYPTO_SPLIT_RUNTIME_LANE_ARG(subblock_id) , subblock_id

// A2/A3's native GM acquire/pop read the hardware subblock ID. Acquire the
// slot base once and select this AIV's rows using the runtime dispatch lane.
template <TileSplitAxis Split, typename Entry>
__aicore__ inline void pypto_select_gm_fifo_rows(Entry& entry, int32_t lane) {
    static_assert(Split == TileSplitAxis::TILE_UP_DOWN, "GM FIFO entries require a row split");
    constexpr auto rows = Entry::staticShape[GlobalTensorDim::DIM_3];
    constexpr auto cols = Entry::staticShape[GlobalTensorDim::DIM_4];
    TASSIGN(entry, entry.data() + lane * rows * cols);
}

template <typename Pipe, typename Entry, TileSplitAxis Split>
__aicore__ inline auto pypto_runtime_TALLOC(Pipe& pipe, Entry& entry, int32_t lane) {
    auto event = TALLOC<Pipe, Entry, TileSplitAxis::TILE_NO_SPLIT>(pipe, entry);
    pypto_select_gm_fifo_rows<Split>(entry, lane);
    return event;
}

template <typename Pipe, typename Data, TileSplitAxis Split>
__aicore__ inline auto pypto_runtime_TPUSH(Pipe& pipe, Data& data, int32_t lane) {
    if constexpr (is_global_data_v<Data>) {
        return TPUSH<Pipe, Data, Split>(pipe, data);
    } else {
        return TPUSH<Pipe, Data, Split>(pipe, data, lane);
    }
}

template <typename Pipe, typename Data, TileSplitAxis Split>
__aicore__ inline auto pypto_runtime_TPOP(Pipe& pipe, Data& data, int32_t lane) {
    if constexpr (is_global_data_v<Data>) {
        auto event = TPOP<Pipe, Data, TileSplitAxis::TILE_NO_SPLIT>(pipe, data);
        pypto_select_gm_fifo_rows<Split>(data, lane);
        return event;
    } else {
        return TPOP<Pipe, Data, Split>(pipe, data, lane);
    }
}
#endif

"""


def _uses_explicit_aiv_fifo_lane(func: _ir_core.Function) -> bool:
    """Identify authored logical lanes independently of the runtime bridge backend."""
    arities = {
        _ir_core.get_op("tile.tpush_to_aic").name: 2,
        _ir_core.get_op("tile.tpop_from_aic").name: 1,
    }

    class Finder(_ir_core.IRVisitor):
        found = False

        def visit_call(self, op: _ir_core.Call) -> None:
            if len(op.args) == arities.get(op.op.name):
                self.found = True
            super().visit_call(op)

    finder = Finder()
    finder.visit_stmt(func.body)
    return finder.found


def _second_call_argument_end(code: str, args_start: int, args_end: int, func_name: str) -> int | None:
    """Return the insertion point, or None when the call already has an explicit lane."""

    depths = {"(": 0, "[": 0, "{": 0, "<": 0}
    closing_to_opening = {")": "(", "]": "[", "}": "{", ">": "<"}
    top_level_commas = 0
    for index in range(args_start + 1, args_end):
        char = code[index]
        if char in depths:
            depths[char] += 1
        elif char in closing_to_opening:
            opening = closing_to_opening[char]
            if depths[opening] > 0:
                depths[opening] -= 1
        elif char == "," and all(depth == 0 for depth in depths.values()):
            top_level_commas += 1
    if top_level_commas == 2:
        return None
    if top_level_commas != 1:
        raise RuntimeError(f"{func_name}: expected a split FIFO call with pipe, data and an optional lane")
    return args_end


def _forward_runtime_lane_to_split_fifo_calls(
    func: _ir_core.Function,
    ptoas_code: str,
    *,
    abi: _backend_core.AscendKernelAbi,
) -> tuple[str, bool]:
    """Pass the runtime AIV lane to split FIFO operations that use an implicit lane.

    The A2A3 runtime dispatch payload has the authoritative lane identity, while
    PTO-ISA's zero-argument ``get_subblockid()`` can remain zero on both lanes.
    Tile entries take the explicit lane on push/pop. GM entries use it to
    select their row band on allocation/pop. Publishing only signals readiness.
    """

    if not abi.needs_runtime_split_fifo_bridge:
        return ptoas_code, False
    expected_pushes, expected_pops = _runtime_split_fifo_endpoint_counts(func, abi=abi)

    params_start, params_end, body_start, body_end = _find_ptoas_function(func.name, ptoas_code)
    call_pattern = re.compile(r"\b(TALLOC|TPUSH|TPOP)\s*(<)")
    insertions: list[tuple[int, str]] = []
    lane_positions: list[int] = []
    rewritten_counts = {"TALLOC": 0, "TPUSH": 0, "TPOP": 0}
    position = body_start + 1
    while (match := call_pattern.search(ptoas_code, position, body_end)) is not None:
        template_start = match.start(2)
        template_end = _find_matching_delimiter(ptoas_code, template_start, "<", ">")
        if template_end < 0 or template_end >= body_end:
            raise RuntimeError(f"{func.name}: malformed {match.group(1)} template argument list")
        template_args = ptoas_code[template_start + 1 : template_end]
        position = template_end + 1
        if not any(marker in template_args for marker in _SPLIT_FIFO_TEMPLATE_MARKERS):
            continue

        args_start = template_end + 1
        while args_start < body_end and ptoas_code[args_start].isspace():
            args_start += 1
        if args_start >= body_end or ptoas_code[args_start] != "(":
            raise RuntimeError(f"{func.name}: malformed split {match.group(1)} call")
        args_end = _find_matching_delimiter(ptoas_code, args_start, "(", ")")
        if args_end < 0 or args_end >= body_end:
            raise RuntimeError(f"{func.name}: unterminated split {match.group(1)} call")
        insertion_at = _second_call_argument_end(ptoas_code, args_start, args_end, func.name)
        if insertion_at is not None:
            insertions.append((match.start(1), "pypto_runtime_"))
            lane_positions.append(insertion_at)
        rewritten_counts[match.group(1)] += 1
        position = args_end + 1

    if (expected_pushes > 0) != (rewritten_counts["TPUSH"] > 0) or (expected_pops > 0) != (
        rewritten_counts["TPOP"] > 0
    ):
        raise RuntimeError(
            f"{func.name}: split FIFO endpoints do not match PTOAS calls: "
            f"IR push/pop={expected_pushes}/{expected_pops}, "
            f"PTOAS push/pop={rewritten_counts['TPUSH']}/{rewritten_counts['TPOP']}"
        )

    # Explicit operands already select their logical lanes. Do not append a
    # second lane, or add an unused hidden parameter when every call is explicit.
    # Counts above still include these endpoints to retain the fail-closed check.
    if not lane_positions:
        return ptoas_code, False

    add_runtime_param = not abi.uses_subblock_param
    if add_runtime_param:
        subblock_param = "__pypto_runtime_subblock_idx"
    else:
        trailing_param = re.search(
            r"(?:^|,)\s*int32_t\s+([A-Za-z_]\w*)\s*$",
            ptoas_code[params_start + 1 : params_end],
        )
        if trailing_param is None:
            raise RuntimeError(
                f"{func.name}: PTOAS function is missing its trailing runtime subblock parameter"
            )
        subblock_param = trailing_param.group(1)
    insertions.extend((end, f" {_RUNTIME_SPLIT_FIFO_LANE_ARG}({subblock_param})") for end in lane_positions)
    if add_runtime_param:
        separator = "" if not ptoas_code[params_start + 1 : params_end].strip() else ", "
        insertions.append((params_end, f"{separator}int32_t {subblock_param}"))

    rewritten = ptoas_code
    for insertion_at, text in sorted(insertions, reverse=True):
        rewritten = rewritten[:insertion_at] + text + rewritten[insertion_at:]
    return rewritten, True


def _generate_kernel_header(
    func: _ir_core.Function,
    *,
    abi: _backend_core.AscendKernelAbi | None = None,
    uses_spmd: bool | None = None,
    uses_subblock: bool | None = None,
    uses_sdma: bool | None = None,
    uses_l2_cache_offset: bool | None = None,
    uses_deferred_completion: bool | None = None,
    uses_urma_transfer: bool | None = None,
    uses_rdma_transfer: bool | None = None,
) -> str:
    """Generate the wrapper header, including split lane overrides when needed."""
    if abi is None:
        abi = _backend_core.analyze_ascend_kernel_abi(func)
    fixed_subblock_id = _get_fixed_subblock_id(func, abi=abi)
    subblock_override = ""
    if fixed_subblock_id is not None:
        subblock_override = textwrap.dedent(
            f"""\
            // Keep split-specialized AIV wrappers aligned with PTO-ISA pipe slot offsets.
            #if !defined(__CPU_SIM)
            #define PYPTO_FIXED_SUBBLOCK_ID {fixed_subblock_id}
            #define get_subblockid() PYPTO_FIXED_SUBBLOCK_ID
            #endif

            """
        )

    # Include intrinsic.h when the wrapper needs runtime SPMD or AIV lane
    # identity, or the SDMA workspace. Identity values flow into the kernel as
    # trailing wrapper-passed parameters, so there is no macro shadow or
    # block-local storage.
    if uses_spmd is None:
        uses_spmd = abi.uses_spmd_block_ops
    if uses_subblock is None:
        uses_subblock = _uses_dynamic_subblock_id(func, abi=abi)
    if uses_sdma is None:
        uses_sdma = abi.uses_sdma_workspace
    if uses_l2_cache_offset is None:
        uses_l2_cache_offset = _uses_l2_cache_offset(func, abi=abi)
    if uses_deferred_completion is None:
        uses_deferred_completion = _uses_deferred_completion(func, abi=abi)
    if uses_urma_transfer is None:
        uses_urma_transfer = abi.uses_urma_transfer
    needs_intrinsic = uses_spmd or uses_subblock or uses_sdma or uses_l2_cache_offset
    spmd_override = '#include "intrinsic.h"\n' if needs_intrinsic else ""
    deferred_completion_include = _DEFERRED_COMPLETION_INCLUDE if uses_deferred_completion else ""
    if uses_rdma_transfer is None:
        uses_rdma_transfer = uses_rdma(func)
    urma_transfer_include = (
        '#include "backend/rdma/rdma_completion_kernel.h"\n'
        if uses_rdma_transfer
        else _URMA_TRANSFER_INCLUDE
        if uses_urma_transfer
        else ""
    )

    return _KERNEL_HEADER.format(
        func_name=func.name,
        subblock_override=subblock_override,
        deferred_completion_include=deferred_completion_include,
        urma_transfer_include=urma_transfer_include,
        spmd_override=spmd_override,
    )


_A5_DEVICE_VEC_GUARD = (
    "#if defined(__DAV_VEC__) && defined(PTO_NPU_ARCH_A5) && !defined(__CPU_SIM) && !defined(__COSTMODEL)"
)


def _wrap_vf_adapters_for_reg_saturation(ptoas_body: str, adapter_symbols: tuple[str, ...]) -> str:
    """Use per-instruction saturation for the duration of each mixed-kernel VF call."""
    guard = f"\n{_A5_DEVICE_VEC_GUARD}\n" + textwrap.dedent("""\
          struct __PyptoRegSatCtrlGuard {
            __aicore__ __PyptoRegSatCtrlGuard() {
              pipe_barrier(PIPE_ALL);
              set_ctrl(sbitset0(get_ctrl(), 60));
            }
            __aicore__ ~__PyptoRegSatCtrlGuard() {
              pipe_barrier(PIPE_ALL);
              set_ctrl(sbitset1(get_ctrl(), 60));
            }
          } __pypto_reg_sat_ctrl_guard;
        #endif
        """)
    for symbol in adapter_symbols:
        _, _, body_start, _ = _find_ptoas_function(symbol, ptoas_body)
        insert = body_start + 1
        ptoas_body = ptoas_body[:insert] + guard + ptoas_body[insert:]
    return ptoas_body


def _generate_kernel_wrapper(
    func: _ir_core.Function,
    ptoas_code: str,
    *,
    group_uses_spmd: bool = False,
    module_urma_adapter: str | None = None,
    uses_reg_saturation: bool | None = None,
    reg_saturation_vf_adapters: tuple[str, ...] = (),
) -> str:
    """Generate a complete kernel wrapper file for one InCore function.

    Combines:
    1. Kernel header (includes, macros)
    2. Preprocessed ptoas code (static, no duplicate includes)
    3. ``kernel_entry`` wrapper with arg unpacking and forward call
    """
    abi = _backend_core.analyze_ascend_kernel_abi(func)
    func_uses_reg_saturation = (
        _uses_reg_saturation(func) if uses_reg_saturation is None else uses_reg_saturation
    )
    uses_spmd = group_uses_spmd or abi.uses_spmd_block_ops
    if module_urma_adapter is None:
        module_urma_adapter = _generate_urma_transfer_adapter(func) if abi.uses_urma_transfer else ""
    ptoas_body = _preprocess_ptoas_output(ptoas_code)
    if reg_saturation_vf_adapters:
        ptoas_body = _wrap_vf_adapters_for_reg_saturation(ptoas_body, reg_saturation_vf_adapters)
    ptoas_body = _honor_runtime_aiv_lane_control(func, ptoas_body, abi=abi)
    ptoas_body, fifo_uses_subblock = _forward_runtime_lane_to_split_fifo_calls(func, ptoas_body, abi=abi)
    wrapper_uses_subblock = abi.uses_subblock_param or fifo_uses_subblock
    header = _generate_kernel_header(
        func,
        abi=abi,
        uses_spmd=uses_spmd,
        uses_subblock=wrapper_uses_subblock,
        uses_urma_transfer=bool(module_urma_adapter),
        # Split wrappers compile the whole module adapter, including RDMA
        # helpers needed only by the other AIC/AIV member.
        uses_rdma_transfer="pypto_rdma_make_session" in module_urma_adapter,
    )
    unpacking_code, var_names = _generate_arg_unpacking(func, uses_spmd=uses_spmd)

    fifo_lane_arg_bridge = ""
    fifo_lane_arg_cleanup = ""
    if fifo_uses_subblock:
        fifo_lane_arg_bridge = _A2A3_SPLIT_FIFO_BRIDGE
        fifo_lane_arg_cleanup = (
            f"#undef {_RUNTIME_SPLIT_FIFO_LANE_ARG}\n"
            "#undef pypto_runtime_TALLOC\n#undef pypto_runtime_TPUSH\n#undef pypto_runtime_TPOP\n\n"
        )

    # Resolve SPMD block identity once from intrinsic.h::get_block_idx(args) /
    # get_block_num(args). Locals are declared whenever any function in the
    # group needs them (e.g., __gm_pipe_buffer sharding in _generate_arg_unpacking
    # references them even for non-SPMD members of an SPMD group).
    spmd_args_setup = ""
    if uses_spmd:
        spmd_args_setup = (
            "    // Read logical SPMD block identity from runtime dispatch payload\n"
            "    int32_t __pypto_spmd_block_idx = get_block_idx(args);\n"
            "    int32_t __pypto_spmd_block_num = get_block_num(args);\n\n"
        )

    # subblock_idx (AIV lane) flows through the same synthetic-param channel as
    # block identity. It reads the runtime per-core lane id via
    # get_sub_block_id(args) — NOT the ccec get_subblockid() register, which is
    # stale under the tensormap_and_ringbuffer dispatch (see intrinsic.h). The
    # value is valid under both onboard and __CPU_SIM (the scheduler populates
    # GlobalContext.sub_block_id on every platform), so no __CPU_SIM fork.
    subblock_arg_setup = ""
    if wrapper_uses_subblock:
        subblock_arg_setup = (
            "    // Read SPMD subblock (AIV lane) id from runtime dispatch payload\n"
            "    int32_t __pypto_spmd_subblock_idx = get_sub_block_id(args);\n\n"
        )

    sdma_setup = ""
    if abi.uses_sdma_workspace:
        sdma_setup = (
            "    __gm__ int8_t* __pypto_sdma_workspace = "
            "reinterpret_cast<__gm__ int8_t*>("
            "get_dma_workspace(args, DMA_WORKSPACE_SDMA));\n\n"
        )

    # The A2/A3 driver maps every GM page twice, and a load against the uncached
    # alias does not allocate in L2. The distance between the two mappings is a
    # per-device value the runtime carries in the dispatch payload, so read it
    # once here rather than per load: it cannot change during the dispatch, and
    # a per-load read would go back through GM for a constant. Zero means the
    # device exposes no alias, which leaves every bypassing load ordinary.
    l2_cache_offset_setup = ""
    if abi.uses_l2_cache_offset:
        l2_cache_offset_setup = (
            "    // Read the device L2 no-cache alias offset from runtime dispatch payload\n"
            "    uint64_t __pypto_l2_cache_offset = get_l2_cache_offset(args);\n\n"
        )

    # PTOCodegen appends raw dispatch args for deferred completion after
    # user-derived arguments, then the SDMA workspace, the device L2 no-cache
    # alias offset, and the synthetic i32 identity params in canonical order
    # (block_idx, block_num, subblock_idx). Mirror that exact order here.
    call_args_list = list(var_names)
    if abi.uses_raw_dispatch_args:
        call_args_list.append("args")
    if abi.uses_sdma_workspace:
        call_args_list.append("__pypto_sdma_workspace")
    if abi.uses_l2_cache_offset:
        call_args_list.append("__pypto_l2_cache_offset")
    if abi.uses_spmd_block_ops:
        call_args_list = call_args_list + ["__pypto_spmd_block_idx", "__pypto_spmd_block_num"]
    if wrapper_uses_subblock:
        call_args_list = call_args_list + ["__pypto_spmd_subblock_idx"]
    call_args = ", ".join(call_args_list)

    saturation_restore = ""
    if func_uses_reg_saturation and not reg_saturation_vf_adapters:
        saturation_setup = (
            "    // Start A5 vector tasks that use register-level VCVT in USE_API\n"
            "    // saturation mode (CTRL[60] = 0), so per-instruction #sat flags are\n"
            "    // not overridden by inherited CTRL state.\n"
            "    set_ctrl(sbitset0(get_ctrl(), 60));\n"
        )
        saturation_restore = (
            f"{_A5_DEVICE_VEC_GUARD}\n"
            "    // Restore USE_GLOBAL for subsequent external C++ and builtin-template AIV kernels\n"
            "    // that rely on CTRL[60] = 1 (see hw-native-sys/pto-isa#461).\n"
            "    pipe_barrier(PIPE_ALL);\n"
            "    set_ctrl(sbitset1(get_ctrl(), 60));\n"
            "#endif\n"
        )
    else:
        saturation_setup = (
            "    // Restore A5 USE_GLOBAL saturation mode (CTRL[60] = 1) so a prior\n"
            "    // reg.convert kernel cannot break PTO-ISA BF16->FP16 TCVT saturation\n"
            "    // (see hw-native-sys/pto-isa#461).\n"
            "    set_ctrl(sbitset1(get_ctrl(), 60));\n"
        )

    wrapper_func = (
        "// --- Kernel entry point ---\n"
        'extern "C" __aicore__ __attribute__((always_inline)) '
        "void kernel_entry(__gm__ int64_t* args)\n"
        "{\n"
        "#if !defined(__CPU_SIM) && !defined(__COSTMODEL)\n"
        "    // Reset AI Core atomic mode inherited from a prior kernel.\n"
        "    set_atomic_none();\n"
        "#endif\n\n"
        "#if defined(__DAV_CUBE__) && !defined(__CPU_SIM) && !defined(__COSTMODEL)\n"
        "    // Start cube tasks in FP32 mode, independent of a prior task's HF32 setting.\n"
        "    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));\n"
        "#endif\n\n"
        f"{_A5_DEVICE_VEC_GUARD}\n"
        f"{saturation_setup}"
        "#endif\n\n"
        f"{spmd_args_setup}"
        f"{subblock_arg_setup}"
        f"{unpacking_code}\n"
        f"{sdma_setup}"
        f"{l2_cache_offset_setup}"
        f"    // Forward to ptoas-generated function\n"
        f"    {func.name}({call_args});\n"
        f"{saturation_restore}"
        "}\n"
    )

    deferred_completion_adapter = _DEFERRED_COMPLETION_ADAPTER if abi.uses_deferred_completion else ""
    # The current PTO-ISA CPU implementation has no logical-lane overload.
    # Reject it explicitly instead of stripping the operand and changing data
    # selection. Device builds retain the authored call unchanged.
    explicit_lane_guard = ""
    if _uses_explicit_aiv_fifo_lane(func):
        explicit_lane_guard = (
            "#if defined(__CPU_SIM)\n"
            '#error "Explicit aiv_subblockid requires NPU execution; CPU simulation is unsupported."\n'
            "#endif\n"
        )
    return (
        f"{explicit_lane_guard}{header}\n{deferred_completion_adapter}{module_urma_adapter}{fifo_lane_arg_bridge}"
        f"// --- ptoas-generated code ---\n{ptoas_body}\n{fifo_lane_arg_cleanup}{wrapper_func}"
    )


def _format_signature(directions: list[str]) -> str:
    """Render a runtime ArgDirection name list as a ``[_D.IN, _D.OUT, ...]`` body.

    Used for both the per-kernel ``KERNELS`` signature and the ``ORCHESTRATION``
    signature so the ``_D.{name}`` token format lives in one place.
    """
    return ", ".join(f"_D.{d}" for d in directions)


def _runtime_name_for_codegen(runtime: _passes.RuntimeKind) -> str:
    spec = _backend_core.get_ascend_target_spec() if _backend_core.is_backend_configured() else None
    arch = spec.pto_target_arch if spec is not None else None
    return runtime_implementation_name(runtime, arch)


@dataclass
class _KernelCompileRequirements:
    """Per-member binary requirements retained in the generated runtime config."""

    vpto_sources: dict[str, list[str]] = field(default_factory=dict[str, list[str]])
    binary_policy: dict[str, str] = field(default_factory=dict[str, str])


def _generate_config_file(
    orch_func_name: str,
    kernel_registrations: list[_codegen_core.KernelRegistration],
    orchestration_signature: list[str] | None = None,
    func_name_to_external_source: dict[str, str] | None = None,
    func_name_to_external_include_dirs: dict[str, tuple[str, ...]] | None = None,
    enable_sdma: bool = False,
    runtime: _passes.RuntimeKind = _passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER,
    host_tensor_indices: list[int] | None = None,
    unshared_code_names: set[str] | None = None,
    compile_requirements: _KernelCompileRequirements | None = None,
) -> str:
    """Generate kernel_config.py content.

    Each registration carries a final tensor signature and a code name. Several
    registrations may reference the same generated source with different tensor
    directions. Scalars are excluded from per-core tensor signatures.

    ``orchestration_signature`` is the orchestration entry's per-tensor
    ``ArgDirection`` names ("IN"/"OUT"/"INOUT"), in ``orch_args`` tensor order
    followed by SCALAR slots (including CommContext pointers) for KERNEL entry
    validation. PROGRAM signatures exclude scalars. When present, the
    ``ORCHESTRATION`` dict gains a
    ``"signature"`` field so the runtime builds a non-empty ChipCallable
    signature, indexed by the orch tensor index in
    ``bind_callable_to_runtime_impl``. This lets read-only IN tensors skip the
    wasteful D2H copy-back and pure-OUT tensors take the on-device memset fast
    path. Without it the signature is empty and every tensor is conservatively
    copied back (the pre-existing behavior).

    ``func_name_to_external_include_dirs`` maps external kernel names to their
    ordered CCEC include search paths. Non-external kernels ignore this map.

    ``unshared_code_names`` excludes builtin-template kernels from generated-code
    sharing; their existing compilation/cache contract is preserved.

    ``enable_sdma`` records that at least one emitted kernel consumes the
    runtime-owned SDMA workspace.

    ``runtime`` selects the Simpler runtime ABI. Its wire name is written to
    ``RUNTIME_CONFIG["runtime"]`` — the value ``CompiledProgram.runtime_name``
    reports and the one the ``ChipWorker`` reuse lookup matches against, so a
    program compiled for one runtime never binds to a worker running another.
    """
    compile_requirements = compile_requirements or _KernelCompileRequirements()
    runtime_name = _runtime_name_for_codegen(runtime)
    func_name_to_external_source = func_name_to_external_source or {}
    func_name_to_external_include_dirs = func_name_to_external_include_dirs or {}
    orchestration_signature = orchestration_signature or []
    has_signatures = any(r.signature for r in kernel_registrations) or bool(orchestration_signature)

    runtime_lines = [
        "RUNTIME_CONFIG = {",
        f'\t"runtime": "{runtime_name}",',
    ]
    if host_tensor_indices:
        runtime_lines.append(f'\t"host_tensor_indices": {host_tensor_indices},')
    if enable_sdma:
        runtime_lines.append('\t"enable_sdma": True,')
    runtime_lines.append("}\n")

    header = [
        "# Kernel and Orchestration Configuration\n",
        "from pathlib import Path\n",
    ]
    # ArgDirection is only imported when at least one kernel has a signature,
    # so configs for kernels without directions stay import-free.
    if has_signatures:
        header.append("from simpler.task_interface import ArgDirection as _D\n")
    header.append("_ROOT_DIR = Path(__file__).parent\n")

    lines = [
        *header,
        f"# Runtime configuration for {runtime_name}.",
        *runtime_lines,
        "ORCHESTRATION = {",
        f'\t"source": str(_ROOT_DIR / "orchestration" / "{orch_func_name}.cpp"),',
        '\t"function_name": "aicpu_orchestration_entry",',
    ]
    if orchestration_signature:
        lines.append(f'\t"signature": [{_format_signature(orchestration_signature)}],')
    lines += [
        "}\n",
        "KERNELS = [",
    ]

    for registration in sorted(kernel_registrations, key=lambda r: r.func_id):
        name, func_id = registration.code_name, registration.func_id
        core_type = registration.core_type
        ct_str = "aiv" if core_type == _ir_core.CoreType.VECTOR else "aic"
        # External kernels are referenced in place at their original path so the
        # entry .cpp keeps its sibling files (relative #include "../..." resolve);
        # DSL kernels are generated at kernels/<ct>/<name>.cpp under the artifact.
        ext_source = func_name_to_external_source.get(name)
        if ext_source is not None:
            source_expr = repr(ext_source)
        else:
            source_expr = f'str(_ROOT_DIR / "kernels" / "{ct_str}" / "{name}.cpp")'
        entry = (
            f'\t{{"func_id": {func_id}, "name": "{name}", "source": {source_expr}, "core_type": "{ct_str}"'
        )
        if ext_source is not None:
            entry += ', "external": True'
            policy = compile_requirements.binary_policy.get(name, "ordinary")
            if policy != "ordinary":
                entry += f', "binary_policy": {policy!r}'
            include_dirs = func_name_to_external_include_dirs.get(name)
            if include_dirs:
                entry += f', "extra_include_dirs": {list(include_dirs)!r}'
        if ext_source is None:
            if name in (unshared_code_names or set()):
                entry += ', "builtin": True'
            else:
                entry += f', "code_name": "{name}"'
        helpers = compile_requirements.vpto_sources.get(name, [])
        if helpers:
            paths = ", ".join(f"str(_ROOT_DIR / {path!r})" for path in helpers)
            entry += f', "vpto_sources": [{paths}]'
        signature = registration.signature
        if signature:
            entry += f', "signature": [{_format_signature(signature)}]'
        entry += "},"
        lines.append(entry)

    lines.append("]")
    return "\n".join(lines) + "\n"


class _CallCollector(_ir_core.IRVisitor):
    """Collect all GlobalVar callee names reachable from a function body.

    Both ``Call`` (plain function call) and ``Submit`` (task launch from
    ``pl.submit`` inside a ``pl.manual_scope``) reference a callee through a
    ``GlobalVar`` op. Next-level program extraction must follow both kinds, or
    helper kernels that orchestration only reaches via ``Submit`` get dropped
    from the generated chip program (see ``pass-submit-awareness.md``).
    """

    def __init__(self) -> None:
        super().__init__()
        self.callee_names: list[str] = []

    def visit_call(self, op: _ir_core.Call) -> None:
        if op.op.name == _ir_core.get_op("pld.system.register_ccu").name:
            self.callee_names.append(op.kwargs["callee"])
        if isinstance(op.op, _ir_core.GlobalVar):
            self.callee_names.append(op.op.name)
        super().visit_call(op)

    def visit_simt_launch_stmt(self, op: _ir_core.SimtLaunchStmt) -> None:
        self.callee_names.append(op.callee.name)
        super().visit_simt_launch_stmt(op)

    def visit_expr(self, expr: _ir_core.Expr) -> None:
        # ``Submit`` has no dedicated Python visitor hook, so collect its callee
        # here on the generic expr dispatch before delegating. ``super()`` routes
        # ``Call`` nodes on to ``visit_call`` and recurses into children.
        if isinstance(expr, _ir_core.Submit) and isinstance(expr.op, _ir_core.GlobalVar):
            self.callee_names.append(expr.op.name)
        super().visit_expr(expr)


def _extract_group_member_names(
    group_func: _ir_core.Function,
) -> list[str]:
    """Extract function names called by a Group function from its body."""
    collector = _CallCollector()
    collector.visit_stmt(group_func.body)
    return collector.callee_names


def _extract_peer_function_names(
    func: _ir_core.Function,
) -> list[str]:
    """Extract peer function names referenced by import_peer_buffer ops."""
    peer_names: list[str] = []
    seen_names: set[str] = set()
    stmts = _ir_core.flatten_to_stmts(func.body)
    for stmt in stmts:
        call = None
        if isinstance(stmt, _ir_core.EvalStmt):
            call = stmt.expr
        elif isinstance(stmt, _ir_core.AssignStmt):
            call = stmt.value
        if not isinstance(call, _ir_core.Call):
            continue
        op = getattr(call, "op", None)
        if not isinstance(op, _ir_core.Op) or op.name != _ir_core.get_op("system.import_peer_buffer").name:
            continue
        kwargs = getattr(call, "kwargs", {}) or {}
        peer_func = kwargs.get("peer_func", "")
        if peer_func and peer_func not in seen_names:
            peer_names.append(peer_func)
            seen_names.add(peer_func)
    return peer_names


def _build_group_mapping(
    program: _ir_core.Program,
) -> tuple[dict[str, list[_ir_core.Function]], list[_ir_core.Function]]:
    """Partition InCore functions into groups and ungrouped.

    Returns:
        (groups, ungrouped) where groups maps group_name to list of member
        InCore functions, and ungrouped is a list of InCore functions not
        belonging to any group.
    """
    func_by_name: dict[str, _ir_core.Function] = {f.name: f for f in program.functions.values()}
    grouped_names: set[str] = set()
    groups: dict[str, list[_ir_core.Function]] = {}

    for func in program.functions.values():
        if func.func_type != _ir_core.FunctionType.Group:
            continue
        member_names = _extract_group_member_names(func)
        members = [func_by_name[n] for n in member_names if n in func_by_name]
        if members:
            groups[func.name] = members
            grouped_names.update(n for n in member_names if n in func_by_name)

    ungrouped = [
        f
        for f in program.functions.values()
        if _ir_core.is_incore_type(f.func_type) and f.name not in grouped_names
    ]
    return groups, ungrouped


def _get_extra_ptoas_flags() -> list[str]:
    spec = _backend_core.get_ascend_target_spec()
    if spec is None:
        raise ValueError("PTO assembly requires an Ascend target specification")
    return spec.extra_ptoas_flags


def _get_urma_descriptor_scratch_bytes() -> int:
    spec = _backend_core.get_ascend_urma_spec()
    if spec is None:
        raise ValueError("URMA event transfer adapter requires an Ascend URMA specification")
    return spec.scatter_scratch_bytes


def _get_ptoas_flags(
    memory_planner: _passes.MemoryPlanner = _passes.MemoryPlanner.PYPTO,
    passes_dump_dir: str | None = None,
    *,
    sync_strategy: _passes.AutoSyncStrategy = _passes.AutoSyncStrategy.EVENT,
) -> list[str]:
    """Build the common ptoas flag list for kernel compilation.

    ``MemoryPlanner.PYPTO`` and ``MemoryPlanner.DSA_RP`` bake physical
    addresses in PyPTO and trust them (``--pto-level=level3``);
    ``MemoryPlanner.PTOAS`` emits no addresses and lets the ptoas PlanMemory
    pass allocate (``--pto-level=level2``). When ``passes_dump_dir`` is set,
    request full-module IR snapshots after every ptoas pass.
    """
    level = "level2" if memory_planner == _passes.MemoryPlanner.PTOAS else "level3"
    flags = [
        sync_flag(sync_strategy),
        f"--pto-level={level}",
    ]
    if passes_dump_dir is not None:
        flags.extend(
            [
                "--mlir-print-ir-after-all",
                "--mlir-print-ir-module-scope",
                f"--mlir-print-ir-tree-dir={passes_dump_dir}",
            ]
        )
    flags.extend(_get_extra_ptoas_flags())
    validate_sync_flags(sync_strategy, flags)
    return flags


def _get_kernel_output_path(
    func: _ir_core.Function,
    suffix: str,
) -> str:
    """Return the per-core kernel output path for a function."""
    core_type = _codegen_core.infer_function_core_type(func)
    ct_str = "aiv" if core_type == _ir_core.CoreType.VECTOR else "aic"
    return os.path.join("kernels", ct_str, f"{func.name}.{suffix}")


def _external_source_of(func: _ir_core.Function) -> str | None:
    """Return the ``external_source`` path of a header-only external kernel, else None.

    External kernels (declared via ``@pl.function(type=AIC/AIV,
    external_source=...)``) carry the absolute path to a hand-written C++
    ``.cpp`` in their ``external_source`` attr and have an empty ``...`` DSL
    body. The backend skips PyPTO codegen for them and references the source at
    this original path in the manifest (so its sibling files stay reachable),
    instead of generating a kernel.
    """
    return dict(func.attrs).get(EXTERNAL_SOURCE_ATTR)


def _external_include_dirs_of(func: _ir_core.Function) -> tuple[str, ...]:
    """Return ordered include directories carried by a JIT external kernel."""
    try:
        return decode_external_include_dirs(dict(func.attrs).get(EXTERNAL_INCLUDE_DIRS_ATTR))
    except ValueError as e:
        raise RuntimeError(f"Invalid external include metadata on function '{func.name}': {e}") from e


def _ccu_config(entries: list[_codegen_core.CcuModule]) -> str:
    """Native module handoff; module order is the runtime's callable-local ID order."""
    if not entries:
        return ""
    modules = [
        {
            "ccu_id": entry.ccu_id,
            "source": entry.source,
            "entry_symbol": entry.entry_symbol,
            "parameter_size": entry.parameter_size,
            "parameter_alignment": entry.parameter_alignment,
        }
        for entry in entries
    ]
    return (
        "\n# Native CCU sources compiled and packaged by the runtime builder.\n"
        f"CCU_MODULES = {modules!r}\n"
        "CCU_DOMAIN_ABI_VERSION = 2\n"
        "CCU_RUNTIME_SUPPORTED = True\n"
    )


def _render_builtin_kernel_sources(sources: list[_codegen_core.BuiltinSourceSpec]) -> dict[str, str]:
    """Render the complete artifact list selected by C++ codegen."""
    rendered: dict[str, str] = {}
    for source in sources:
        template = _resolve_builtin_template_dir(source.template_dir) / source.template_file
        if not template.is_file():
            raise FileNotFoundError(
                f"builtin template_dir {source.template_dir!r} has no {source.template_file!r} "
                f"for artifact {source.output_path!r}"
            )
        rendered[source.output_path] = _render_builtin_template(template, source.variables)
    return rendered


def _compile_pto_module(
    pto_code: str,
    unit_name: str,
    output_dir: str,
    memory_planner: _passes.MemoryPlanner = _passes.MemoryPlanner.PYPTO,
    dump_ptoas_passes: bool = False,
    sync_strategy: _passes.AutoSyncStrategy = _passes.AutoSyncStrategy.EVENT,
) -> str:
    """Run PTOAS and return EmitC text; VPTO writes its object beside the PTO."""
    ptoas_dir = os.path.join(output_dir, "ptoas")
    os.makedirs(ptoas_dir, exist_ok=True)

    pto_path = os.path.join(ptoas_dir, f"{unit_name}.pto")
    with open(pto_path, "w") as f:
        f.write(pto_code)

    passes_dump_dir = None
    if dump_ptoas_passes:
        passes_dump_dir = os.path.join(output_dir, "ptoas_passes", unit_name)
        os.makedirs(passes_dump_dir, exist_ok=True)

    # Older MIX producers record the unit-local opt-in in the PTO itself.
    if PTOAS_BUFFER_ID_SYNC_MARKER in pto_code.splitlines():
        sync_strategy = _passes.AutoSyncStrategy.BUFID
    flags = _get_ptoas_flags(memory_planner, sync_strategy=sync_strategy)
    write_sync_metadata(Path(pto_path), sync_strategy, flags)
    # PTOCodegen stamps the top-level module attribute from structured IR.
    # Do not scan operation spellings: comments and source locations can contain
    # vecscope too. VPTO emits a host-linkable fat object, never C++ source.
    is_vpto = 'pto.backend = "vpto"' in pto_code.partition("\n")[0]
    suffix = "o" if is_vpto else "cpp"
    compiled_path = os.path.join(ptoas_dir, f"{unit_name}.{suffix}")
    if passes_dump_dir is not None:
        flags = _get_ptoas_flags(memory_planner, passes_dump_dir, sync_strategy=sync_strategy)
    _run_ptoas(pto_path, compiled_path, ptoas_flags=flags)

    if is_vpto:
        # Binary output is persisted directly; the text-file API returns a marker.
        return ""
    with open(compiled_path) as f:
        return f.read()


def _emit_vpto_object(result_files: dict[str, str], object_rel: str, content: bytes, output_dir: str) -> None:
    """Persist binary objects separately from the existing text-file map.

    The manifest records the artifact kind without changing every text consumer
    to accept bytes. As with the PTOAS intermediates, object bytes are written
    directly under output_dir and travel with the compiled artifact directory.
    """
    object_path = os.path.join(output_dir, object_rel)
    os.makedirs(os.path.dirname(object_path), exist_ok=True)
    with open(object_path, "wb") as output:
        output.write(content)
    result_files[object_rel + ".json"] = json.dumps(
        {"backend": "vpto", "artifact_kind": "fatobj", "object": object_rel, "runtime_supported": False},
        indent=2,
    )


def _emit_single_function_output(
    result_files: dict[str, str],
    func: _ir_core.Function,
    pto_code: str,
    output_dir: str,
    skip_ptoas: bool,
    memory_planner: _passes.MemoryPlanner = _passes.MemoryPlanner.PYPTO,
    dump_ptoas_passes: bool = False,
    *,
    uses_reg_saturation: bool | None = None,
    reg_saturation_vf_adapters: tuple[str, ...] = (),
    sync_strategy: _passes.AutoSyncStrategy = _passes.AutoSyncStrategy.EVENT,
) -> None:
    """Emit output files for one InCore function."""
    suffix = "pto" if skip_ptoas else "cpp"
    kernel_rel = _get_kernel_output_path(func, suffix)
    if skip_ptoas:
        result_files[kernel_rel] = pto_code
        return

    if dump_ptoas_passes:
        ptoas_cpp = _compile_pto_module(
            pto_code,
            func.name,
            output_dir,
            memory_planner,
            dump_ptoas_passes=True,
            sync_strategy=sync_strategy,
        )
    else:
        ptoas_cpp = _compile_pto_module(
            pto_code, func.name, output_dir, memory_planner, sync_strategy=sync_strategy
        )
    if 'pto.backend = "vpto"' in pto_code.partition("\n")[0]:
        object_path = os.path.join(output_dir, "ptoas", f"{func.name}.o")
        with open(object_path, "rb") as object_file:
            object_bytes = object_file.read()
        _emit_vpto_object(result_files, _get_kernel_output_path(func, "o"), object_bytes, output_dir)
    else:
        result_files[kernel_rel] = _generate_kernel_wrapper(
            func,
            ptoas_cpp,
            uses_reg_saturation=uses_reg_saturation,
            reg_saturation_vf_adapters=reg_saturation_vf_adapters,
        )


def _requests_buffer_id_sync(func: _ir_core.Function) -> bool:
    enabled = dict(func.attrs).get("ptoas_buffer_id_sync", False)
    if not isinstance(enabled, bool):
        raise ValueError("ptoas_buffer_id_sync must be a Boolean function attribute")
    return enabled


def _group_buffer_id_sync(members: list[_ir_core.Function]) -> bool:
    requests = [_requests_buffer_id_sync(func) for func in members]
    if any(requests) and not all(requests):
        raise ValueError("Grouped kernels must agree on ptoas_buffer_id_sync")
    return any(requests)


def _group_memory_planner(
    members: list[_ir_core.Function], default: _passes.MemoryPlanner
) -> _passes.MemoryPlanner:
    overrides = [func.attrs.get("ptoas_plan_memory", False) for func in members]
    if any(overrides):
        if not all(overrides):
            raise ValueError("Grouped kernels must agree on ptoas_plan_memory")
        return _passes.MemoryPlanner.PTOAS
    return default


def _check_ctrl_pipe_peers(members: list[_ir_core.Function]) -> None:
    """Require matching control protocols on the two sides of a mixed group."""
    init = frozenset({_ir_core.get_op("system.initialize_ctrl_pipe").name})
    peers: dict[int, dict[_ir_core.FunctionType, dict]] = {}

    def collect(op: _ir_core.Call) -> bool:
        config = dict(op.kwargs)
        pipe_id = config.pop("id", 0)
        sides = peers.setdefault(pipe_id, {})
        if member.func_type in sides:
            raise ValueError(f"Duplicate control pipe id {pipe_id} at {op.span}")
        sides[member.func_type] = config
        return False

    for member in members:
        _function_uses_ops(member, init, collect)
    for pipe_id, sides in peers.items():
        if set(sides) != {_ir_core.FunctionType.AIC, _ir_core.FunctionType.AIV}:
            raise ValueError(f"Control pipe {pipe_id} requires both AIC and AIV endpoints")
        if sides[_ir_core.FunctionType.AIC] != sides[_ir_core.FunctionType.AIV]:
            raise ValueError(f"Control pipe {pipe_id} has mismatched AIC and AIV settings")


def _check_reserved_mat_events(members: list[_ir_core.Function], cpp: str) -> None:
    """Check static intra-block events against the flag bases assigned by PTOAS."""
    if "TPipe<" not in cpp:
        return
    bindings = frozenset(
        _ir_core.get_op(name).name for name in ("tile.bind_reserved_mat", "system.initialize_ctrl_pipe")
    )
    if not any(_function_uses_ops(func, bindings) for func in members):
        return

    # Only EmitC has the final flag_base. Ignore uses in template arguments
    # and ordinary intra-core set_flag/wait_flag, which have a separate namespace.
    flags: dict[int, int] = {}
    for base, direction in re.findall(
        r"^\s*auto \w+ = TPipe<(\d+),\s*Direction::DIR_(C2V|V2C|BOTH|C2V_CTRL|V2C_CTRL),", cpp, re.MULTILINE
    ):
        start = int(base)
        for event in range(start, start + (4 if direction == "BOTH" else 2)):
            flags[event] = flags[event + 16] = start

    def check_event(op: _ir_core.Call) -> bool:
        event = op.kwargs.get("event_id")
        if op.args and isinstance(op.args[0], _ir_core.ConstInt):
            event = op.args[0].value
        if event in flags:
            raise ValueError(
                f"{op.op.name} event {event} conflicts with TPipe flag_base={flags[event]} at {op.span}"
            )
        return False

    events = frozenset(
        _ir_core.get_op(name).name for name in ("system.set_intra_block", "system.wait_intra_block")
    )
    for func in members:
        _function_uses_ops(func, events, check_event)


def _emit_group_output(
    result_files: dict[str, str],
    group_name: str,
    members: list[_ir_core.Function],
    pto_code: str,
    output_dir: str,
    skip_ptoas: bool,
    memory_planner: _passes.MemoryPlanner = _passes.MemoryPlanner.PYPTO,
    dump_ptoas_passes: bool = False,
    *,
    entry_reg_saturation_vf_adapters: dict[str, tuple[str, ...]] | None = None,
    sync_strategy: _passes.AutoSyncStrategy = _passes.AutoSyncStrategy.EVENT,
) -> None:
    """Emit output files for one grouped MLIR module."""
    _check_ctrl_pipe_peers(members)
    memory_planner = _group_memory_planner(members, memory_planner)
    if _group_buffer_id_sync(members):
        sync_strategy = _passes.AutoSyncStrategy.BUFID
        header, newline, body = pto_code.partition("\n")
        if 'pto.target_arch = "a5"' not in header or 'pto.backend = "vpto"' in header:
            raise ValueError("ptoas_buffer_id_sync requires A5 PTO code generation")
        pto_code = f"{header}{newline}{PTOAS_BUFFER_ID_SYNC_MARKER}\n{body}"
    if skip_ptoas:
        result_files[os.path.join("kernels", f"{group_name}.pto")] = pto_code
        return

    if dump_ptoas_passes:
        ptoas_cpp = _compile_pto_module(
            pto_code,
            group_name,
            output_dir,
            memory_planner,
            dump_ptoas_passes=True,
            sync_strategy=sync_strategy,
        )
    else:
        ptoas_cpp = _compile_pto_module(
            pto_code, group_name, output_dir, memory_planner, sync_strategy=sync_strategy
        )
    if 'pto.backend = "vpto"' in pto_code.partition("\n")[0]:
        object_path = os.path.join(output_dir, "ptoas", f"{group_name}.o")
        with open(object_path, "rb") as object_file:
            object_bytes = object_file.read()
        _emit_vpto_object(result_files, os.path.join("kernels", f"{group_name}.o"), object_bytes, output_dir)
        return
    _check_reserved_mat_events(members, ptoas_cpp)
    group_uses_spmd = any(_uses_spmd_block_ops(f) for f in members)
    # Each member compiles the whole PTOAS translation unit, including the
    # sibling declarations that mention Simpler's session type.
    module_urma_adapter = _generate_urma_transfer_adapter(*(f for f in members if _uses_urma_transfer(f)))
    for func in members:
        result_files[_get_kernel_output_path(func, "cpp")] = _generate_kernel_wrapper(
            func,
            ptoas_cpp,
            group_uses_spmd=group_uses_spmd,
            module_urma_adapter=module_urma_adapter,
            uses_reg_saturation=None
            if entry_reg_saturation_vf_adapters is None
            else func.name in entry_reg_saturation_vf_adapters,
            reg_saturation_vf_adapters=(entry_reg_saturation_vf_adapters or {}).get(func.name, ()),
        )


def _profiling_stage(prof: CompileProfiler | None, name: str) -> AbstractContextManager[Any]:
    """Return a profiling stage context if a profiler is active, else a no-op context."""
    if prof is not None:
        return prof.stage(name)
    return nullcontext()


# ---------------------------------------------------------------------------
# Parallel ptoas helpers
# ---------------------------------------------------------------------------

_CODEGEN_MAX_WORKERS_ENV = "PYPTO_CODEGEN_MAX_WORKERS"


def _get_max_workers() -> int | None:
    """Determine max worker threads for parallel ptoas invocations.

    Returns:
        ``None`` to use the ``ThreadPoolExecutor`` default, or an explicit
        thread count.  ``1`` means sequential execution (no thread pool).
    """
    env_val = os.environ.get(_CODEGEN_MAX_WORKERS_ENV, "").strip()
    if not env_val:
        return None  # ThreadPoolExecutor default
    try:
        n = int(env_val)
    except ValueError:
        logger.warning("Invalid %s='%s', using default", _CODEGEN_MAX_WORKERS_ENV, env_val)
        return None
    return max(1, n)


@dataclass
class _CodegenUnit:
    """One kernel codegen unit prepared for ptoas emission."""

    name: str
    pto_code: str  # MLIR from PTOCodegen (Phase 1 output)
    funcs: list[_ir_core.Function]
    is_group: bool
    stage_record: StageRecord  # profiling record (started in Phase 1)
    helpers: tuple[_codegen_core.VFHelper, ...] = ()
    # Keys are emitted function names, not the group/compilation-unit name.
    # The two AIV lanes share one entry and therefore the same helper objects.
    entry_helpers: dict[str, list[str]] = field(default_factory=lambda: dict[str, list[str]]())
    entry_uses_reg_saturation: frozenset[str] = frozenset()
    entry_uses_bf16_to_fp16_cast: frozenset[str] = frozenset()
    allow_reg_spill: bool = False

    def runtime_sources(self) -> dict[str, list[str]]:
        return {
            entry: [f"vpto/{self.name}/{symbol}.pto" for symbol in symbols]
            for entry, symbols in self.entry_helpers.items()
        }


@dataclass
class _EmitResult:
    """Result of emitting one codegen unit (ptoas + wrapper generation)."""

    name: str
    files: dict[str, str]
    ptoas_record: StageRecord
    error: Exception | None = None


def _emit_unit(
    unit: _CodegenUnit,
    output_dir: str,
    skip_ptoas: bool,
    memory_planner: _passes.MemoryPlanner = _passes.MemoryPlanner.PYPTO,
    dump_ptoas_passes: bool = False,
    sync_strategy: _passes.AutoSyncStrategy = _passes.AutoSyncStrategy.EVENT,
) -> _EmitResult:
    """Run ptoas + wrapper generation for one codegen unit.

    This is the Phase 2 worker — called from a thread pool or sequentially.
    PTOCodegen has already run; ``unit.pto_code`` contains the MLIR.
    """
    local_files: dict[str, str] = {}
    # Each helper is self-contained. ABI data is retained beside the sources for
    # review, while source contents participate in the runtime binary cache key.
    helpers = [h for h in unit.helpers if h.kind in ("vf", "simt")]
    for helper in unit.helpers:
        policy = ""
        if helper.kind == "vf":
            policy = f"// pypto.reg_spill: {'allow' if unit.allow_reg_spill else 'deny'}\n"
        elif helper.kind == "scalar":
            level = "level2" if memory_planner == _passes.MemoryPlanner.PTOAS else "level3"
            dump = "dump" if dump_ptoas_passes else "quiet"
            sync = sync_flag(sync_strategy)
            policy = f"// pypto.device_callable: scalar {helper.adapter_symbol} {level} {sync} {dump}\n"
        local_files[f"vpto/{unit.name}/{helper.symbol}.pto"] = policy + helper.source
    if helpers:
        helper_symbols = {h.symbol for h in helpers}
        uses_bufids = sync_strategy == _passes.AutoSyncStrategy.BUFID or (
            unit.is_group and _group_buffer_id_sync(unit.funcs)
        )
        local_files[f"vpto/{unit.name}/manifest.json"] = (
            json.dumps(
                {
                    "schema_version": 5,
                    "entry_helpers": {
                        name: [symbol for symbol in deps if symbol in helper_symbols]
                        for name, deps in unit.entry_helpers.items()
                    },
                    "target": "a5",
                    "core_type": "aiv",
                    "bridge": False,
                    "synchronization": "ptoas-bufid-sync" if uses_bufids else "ptoas-insert-sync",
                    "effect_scope": "whole-storage"
                    if any(h.kind == "simt" for h in helpers)
                    else "whole-tile",
                    "helpers": [
                        {
                            "kind": h.kind,
                            "symbol": h.symbol,
                            "adapter_symbol": h.adapter_symbol,
                            "parameter_types": h.parameter_types,
                            "caller_parameter_types": h.caller_parameter_types,
                            "parameter_effects": h.parameter_effects,
                            "parameter_indices": h.parameter_indices,
                            "capture_base_indices": h.capture_base_indices,
                            "capture_byte_offsets": h.capture_byte_offsets,
                            "source": f"{h.symbol}.pto",
                            "source_sha256": hashlib.sha256(
                                local_files[f"vpto/{unit.name}/{h.symbol}.pto"].encode()
                            ).hexdigest(),
                        }
                        for h in helpers
                    ],
                },
                indent=2,
            )
            + "\n"
        )
    ptoas_record = StageRecord(name="ptoas", start=time.perf_counter())
    try:
        entry_adapters: dict[str, tuple[str, ...]] = dict.fromkeys(unit.entry_uses_reg_saturation, ())
        if not skip_ptoas:
            for entry in unit.entry_uses_reg_saturation & unit.entry_uses_bf16_to_fp16_cast:
                symbols = unit.entry_helpers.get(entry, [])
                adapters = tuple(
                    h.adapter_symbol
                    for h in unit.helpers
                    if h.symbol in symbols and h.kind == "vf" and h.adapter_symbol
                )
                if not adapters:
                    raise RuntimeError(
                        f"{entry}: mixed reg.convert and BF16 -> FP16 cast require a VF adapter"
                    )
                entry_adapters[entry] = adapters
        if helpers and not skip_ptoas:
            ptoas_bin = _find_ptoas_binary()
            if ptoas_bin is None:
                raise RuntimeError("VF/SIMT adapter compilation requires PTOAS; set PTOAS_ROOT.")
            _check_ptoas_version(ptoas_bin)
        if unit.is_group:
            _emit_group_output(
                local_files,
                unit.name,
                unit.funcs,
                unit.pto_code,
                output_dir,
                skip_ptoas,
                memory_planner,
                dump_ptoas_passes,
                entry_reg_saturation_vf_adapters=entry_adapters,
                sync_strategy=sync_strategy,
            )
        else:
            _emit_single_function_output(
                local_files,
                unit.funcs[0],
                unit.pto_code,
                output_dir,
                skip_ptoas,
                memory_planner,
                dump_ptoas_passes,
                uses_reg_saturation=unit.funcs[0].name in unit.entry_uses_reg_saturation,
                reg_saturation_vf_adapters=entry_adapters.get(unit.funcs[0].name, ()),
                sync_strategy=sync_strategy,
            )
        ptoas_record.end = time.perf_counter()
        return _EmitResult(name=unit.name, files=local_files, ptoas_record=ptoas_record)
    except Exception as e:
        ptoas_record.end = time.perf_counter()
        if unit.is_group:
            func_names = ", ".join(m.name for m in unit.funcs)
            logger.error("Failed to compile group '%s' [%s]: %s", unit.name, func_names, e)
        else:
            logger.error("Failed to compile function '%s': %s", unit.name, e)
        return _EmitResult(name=unit.name, files={}, ptoas_record=ptoas_record, error=e)


def _merge_stage_record(prof: CompileProfiler | None, record: StageRecord) -> None:
    """Append a completed stage record into the profiler's current nesting level."""
    if prof is not None:
        prof.add_stage_record(record)


def _collect_emit_result(
    result: _EmitResult,
    unit: _CodegenUnit,
    prof: CompileProfiler | None,
    result_files: dict[str, str],
    errors: list[tuple[str, Exception]],
) -> None:
    """Finalize one emit result: merge profiling, collect files and errors."""
    unit.stage_record.children.append(result.ptoas_record)
    unit.stage_record.end = result.ptoas_record.end
    _merge_stage_record(prof, unit.stage_record)
    result_files.update(result.files)
    if result.error is not None:
        errors.append((result.name, result.error))


def _run_ptoas_phase(
    units: list[_CodegenUnit],
    output_dir: str,
    skip_ptoas: bool,
    prof: CompileProfiler | None,
    result_files: dict[str, str],
    errors: list[tuple[str, Exception]],
    memory_planner: _passes.MemoryPlanner = _passes.MemoryPlanner.PYPTO,
    dump_ptoas_passes: bool = False,
    sync_strategy: _passes.AutoSyncStrategy = _passes.AutoSyncStrategy.EVENT,
) -> None:
    """Phase 2: run ptoas for all codegen units, sequentially or in parallel."""
    max_workers = _get_max_workers()

    if max_workers == 1 or len(units) <= 1:
        for unit in units:
            result = _emit_unit(
                unit,
                output_dir,
                skip_ptoas,
                memory_planner=memory_planner,
                sync_strategy=sync_strategy,
                dump_ptoas_passes=dump_ptoas_passes,
            )
            _collect_emit_result(result, unit, prof, result_files, errors)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    _emit_unit,
                    unit,
                    output_dir,
                    skip_ptoas,
                    memory_planner,
                    dump_ptoas_passes,
                    sync_strategy,
                )
                for unit in units
            ]
            for unit, future in zip(units, futures):
                result = future.result()  # exceptions caught inside _emit_unit
                _collect_emit_result(result, unit, prof, result_files, errors)


def multi_chip_orch_names(transformed_program: _ir_core.Program) -> list[str]:
    """Orchestrations this program emits as ``next_levels/<name>/`` sub-builds.

    Empty when the program compiles to a single top-level build -- i.e. the
    return value doubles as "is this a multi-orch program?".

    Single source of truth for the L2 multi-orch split: :func:`generate`
    dispatches on it, and ``ir.compile`` hands the same list to
    :class:`~pypto.ir.compiled_program.CompiledProgram` so its dispatch surface
    describes the artifacts this codegen just wrote, rather than whatever an
    earlier compile happened to leave in the output directory.

    Only meaningful for L2-only programs: distributed (L3+) programs also lay
    out ``next_levels/``, but :func:`generate` routes them to
    :func:`_generate_with_distributed` before this rule applies.
    """
    orch_names = [
        f.name
        for f in transformed_program.functions.values()
        if f.func_type == _ir_core.FunctionType.Orchestration
    ]
    return orch_names if len(orch_names) > 1 else []


@dataclass(frozen=True)
class _PTOASOptions:
    memory_planner: _passes.MemoryPlanner
    sync_strategy: _passes.AutoSyncStrategy
    dump_passes: bool


def generate(
    transformed_program: _ir_core.Program,
    output_dir: str,
    skip_ptoas: bool = False,
    *,
    memory_planner: _passes.MemoryPlanner | None = None,
    emit_source_loc: bool | None = None,
    dump_ptoas_passes: bool = False,
    runtime: _passes.RuntimeKind | None = None,
    kernel_entry_scalar_count: int = 0,
    allow_reg_spill: bool = False,
    sync_strategy: _passes.AutoSyncStrategy | None = None,
) -> dict[str, str]:
    """Generate all PTO backend output files (kernels + orchestration + config).

    Analogous to the previous codegen pipeline — returns a complete file map for the
    PTO backend. Kernel InCore functions go through the ptoas pipeline by default;
    when ``skip_ptoas=True``, the raw MLIR (.pto) content is returned directly
    without invoking ptoas.

    For programs containing L3+ distributed functions (level=HOST or above),
    the distributed codegen path generates Python orchestration code alongside
    the standard PTO kernel artifacts.

    Args:
        transformed_program: Program after pass pipeline
        output_dir: Base output directory (used for ptoas intermediates when skip_ptoas=False)
        skip_ptoas: When True, skip the ptoas compilation step and return raw MLIR
            content in result_files with .pto extension instead of compiled .cpp wrappers.
        sync_strategy: PTOAS auto synchronization policy. None inherits PassContext,
            otherwise defaults to EVENT. BUFID requires A5.
        memory_planner: Who plans on-chip buffer memory. None uses ``MemoryPlanner.PYPTO``.
        emit_source_loc: When True, suffix each emitted ``.pto`` operation with an
            MLIR ``loc("file":line:col)`` from the IR Span so ptoas diagnostics
            name the user's source. None reads the ``PYPTO_EMIT_PTO_LOC``
            environment default (on).
        dump_ptoas_passes: When True, dump full-module IR after every ptoas pass
            under ``<output_dir>/ptoas_passes/<codegen-unit>/``. Has no effect
            when ``skip_ptoas=True``.
        runtime: Simpler runtime ABI to target; its wire name is written to
            ``RUNTIME_CONFIG["runtime"]`` in the generated ``kernel_config.py``.
            None uses ``RuntimeKind.TENSORMAP_AND_RINGBUFFER``.
        kernel_entry_scalar_count: Runtime scalar slots for a KERNEL entry's
            callable identity. PROGRAM keeps its tensor-only signature.

    Returns:
        Dict mapping relative file paths to their content.
    """
    if sync_strategy is None:
        ctx = _passes.PassContext.current()
        sync_strategy = ctx.get_sync_strategy() if ctx is not None else _passes.AutoSyncStrategy.EVENT
    if sync_strategy != _passes.AutoSyncStrategy.EVENT:
        sync_flag(sync_strategy)
        validate_sync_strategy(sync_strategy, _backend_core.get_backend_type())
    if memory_planner is None:
        memory_planner = _passes.MemoryPlanner.PYPTO
    if emit_source_loc is None:
        emit_source_loc = emit_source_loc_default()
    if runtime is None:
        runtime = _passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER

    ptoas = _PTOASOptions(memory_planner, sync_strategy, dump_ptoas_passes)
    # Check for distributed functions (level >= HOST = Linqu level 3)
    has_distributed = any(
        f.level is not None and _ir_core.level_to_linqu_level(f.level) >= 3
        for f in transformed_program.functions.values()
    )

    if has_distributed:
        return _generate_with_distributed(
            transformed_program,
            output_dir,
            skip_ptoas,
            ptoas=ptoas,
            emit_source_loc=emit_source_loc,
            runtime=runtime,
            allow_reg_spill=allow_reg_spill,
        )

    # L2-only program with multiple Orchestrations: emit each as a
    # self-contained sub-build under ``next_levels/{orch_name}/``.
    # ``_generate_single_chip`` assumes at most one Orchestration; the
    # per-orch split here keeps that invariant.
    if multi_chip_orch_names(transformed_program):
        return _generate_multi_chip(
            transformed_program,
            output_dir,
            skip_ptoas,
            ptoas=ptoas,
            emit_source_loc=emit_source_loc,
            runtime=runtime,
            allow_reg_spill=allow_reg_spill,
        )

    return _generate_single_chip(
        transformed_program,
        output_dir,
        skip_ptoas,
        ptoas=ptoas,
        emit_source_loc=emit_source_loc,
        runtime=runtime,
        kernel_entry_scalar_count=kernel_entry_scalar_count,
        allow_reg_spill=allow_reg_spill,
    )


def _generate_with_distributed(
    transformed_program: _ir_core.Program,
    output_dir: str,
    skip_ptoas: bool,
    *,
    ptoas: _PTOASOptions,
    emit_source_loc: bool = True,
    runtime: _passes.RuntimeKind = _passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER,
    allow_reg_spill: bool = False,
) -> dict[str, str]:
    """Generate artifacts for a distributed (L3+) program.

    Output directory layout mirrors the distributed execution hierarchy::

      orchestration/host_orch.py        — L3 HOST orchestrator (Python)
      next_levels/{chip_task_name}/     — each L2 chip task (complete sub-dir)
          orchestration/{name}.cpp
          kernels/{core_type}/{kernel}.pto
          kernel_config.py
      sub_workers/{name}.py             — each SubWorker callable
    """
    result_files: dict[str, str] = {}

    # CHIP codegen owns callable-local IDs, just as it owns AIV func_ids.
    # Keep its results so HOST generation consumes the exact packaged CCU table.
    chip_results: dict[str, _codegen_core.OrchestrationResult] = {}
    host_slots: dict[str, list[int]] = {}
    for func in transformed_program.functions.values():
        if func.func_type == _ir_core.FunctionType.Orchestration:
            chip_funcs = _collect_chip_task_functions(func, transformed_program)
            chip_program = _ir_core.Program(chip_funcs, func.name, transformed_program.span)
            chip_subdir = os.path.join(output_dir, "next_levels", func.name)
            chip_files = _generate_single_chip(
                chip_program,
                chip_subdir,
                skip_ptoas,
                ptoas=ptoas,
                emit_source_loc=emit_source_loc,
                runtime=runtime,
                allow_reg_spill=allow_reg_spill,
                orchestration_results=chip_results,
                host_slots=host_slots,
            )
            for path, content in chip_files.items():
                result_files[f"next_levels/{func.name}/{path}"] = content

    # Only A5 HBG consumes per-CHIP Calendar overrides. Keep exported HOST
    # modules self-contained by emitting the submission helper in host_orch.py.
    target = _backend_core.get_ascend_target_spec() if _backend_core.is_backend_configured() else None
    use_calendar = (
        _passes.is_host_build_graph(runtime) and target is not None and target.pto_target_arch == "a5"
    )
    cg = _codegen_core.DistributedCodegen()
    result_files["orchestration/host_orch.py"] = cg.generate(
        transformed_program, chip_results, host_slots, use_calendar=use_calendar
    )
    result_files.update(_materialize_builtin_next_levels(cg.get_builtin_next_level_specs(), runtime))

    # 3. HOST SubWorker functions → sub_workers/{name}.py
    # Only HOST-level (Linqu level >= 3) SubWorkers carry an InlineStmt body
    # captured by the decorator. Lower-level role=SubWorker kernels (e.g. CHIP
    # InCore promoted by auto-derive) keep their DSL body and are emitted by
    # chip-level codegen above.
    required_callbacks: list[str] = []
    for func in transformed_program.functions.values():
        if (
            func.role == _ir_core.Role.SubWorker
            and func.level is not None
            and _ir_core.level_to_linqu_level(func.level) >= 3
        ):
            result_files[f"sub_workers/{func.name}.py"] = _emit_sub_worker_module(func)
            if func.requires_runtime_binding:
                required_callbacks.append(func.name)

    # Manifest of abstract SubWorkers that MUST be bound at runtime via
    # ``prepare(callbacks={...})``. The runtime reads this to fail early (at
    # prepare time) when a required callback is missing, rather than at dispatch.
    if required_callbacks:
        result_files["sub_workers/__required__.json"] = json.dumps(sorted(required_callbacks), indent=2)

    return result_files


def _resolve_builtin_template_dir(template_dir: str) -> Traversable:
    """Resolve an OpRegistry ``template_dir`` package-resource handle."""
    if not template_dir.startswith(":"):
        raise ValueError(f"builtin template_dir must be a package-resource handle, got {template_dir!r}")
    package = template_dir[1:]
    return resources.files(package)


def _render_builtin_template(template: Traversable, variables: dict[str, str]) -> str:
    content = template.read_text(encoding="utf-8")
    for key, value in variables.items():
        content = content.replace("{{" + key + "}}", value)
    return content


def _builtin_template_output_path(template_name: str, variables: dict[str, str]) -> str:
    entry = variables["entry"]
    kernel_name = variables["kernel_name"]
    if template_name == "entry.cpp.in":
        return f"orchestration/{entry}.cpp"
    if template_name == "kernel.cpp.in":
        return f"kernels/aiv/{kernel_name}.cpp"
    if template_name == "kernel_config.py.in":
        return "kernel_config.py"
    if template_name.endswith(".in"):
        return template_name[:-3]
    return template_name


def _materialize_builtin_next_levels(
    specs: list[Any], runtime: _passes.RuntimeKind = _passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER
) -> dict[str, str]:
    """Render builtin chip-callable templates into the distributed ``next_levels`` layout.

    ``runtime`` must match the one every other chip sub-build was compiled for:
    ``_assemble_chip_callables`` rejects a ``next_levels/`` tree whose members
    disagree, since all chip-level tasks in one distributed build share a
    single runtime.
    """
    result_files: dict[str, str] = {}
    for spec in specs:
        template_root = _resolve_builtin_template_dir(spec.template_dir)
        templates_dir = template_root / "templates"
        if not templates_dir.is_dir():
            raise FileNotFoundError(f"builtin template_dir {spec.template_dir!r} has no templates/ directory")

        variables = {
            "variant": spec.variant,
            "entry": spec.entry_symbol,
            "kernel_name": spec.entry_symbol + "_kernel",
            "template_package": spec.template_dir[1:],
            "runtime": _runtime_name_for_codegen(runtime),
            # HBG orchestration has a host-only context; TMR uses its runtime
            # context. Templates must select the API of their compiled runtime.
            "orchestration_context_accessor": (
                "current_orch_context" if _passes.is_host_build_graph(runtime) else "current_runtime"
            ),
            # HOST collectives submit directly from templates, bypassing the
            # CHIP code generator that marks peer barriers on HBG launches.
            "phase_anchor": (
                "params.launch_spec.set_phase_anchor(true);" if _passes.is_host_build_graph(runtime) else ""
            ),
        }
        variables.update(spec.template_vars)
        for template in sorted(templates_dir.iterdir(), key=lambda item: item.name):
            if not template.is_file() or not template.name.endswith(".in"):
                continue
            rel_path = _builtin_template_output_path(template.name, variables)
            result_files[f"next_levels/{spec.variant}/{rel_path}"] = _render_builtin_template(
                template, variables
            )
    return result_files


def _emit_sub_worker_module(func: _ir_core.Function) -> str:
    """Emit a self-contained SubWorker module callable as ``fn(args: MappedArgs)``.

    The user's function body lives on ``func.body`` as an :class:`InlineStmt`
    captured by the decorator. The emitted module wraps the body in
    ``def _user_{name}(<params>)`` plus a dispatcher ``{name}(args)`` that
    unpacks tensors from Simpler's mapped receive-side arguments.
    """
    import textwrap  # noqa: PLC0415

    param_names = [p.name_hint for p in func.params]
    params_str = ", ".join(param_names)

    # Abstract SubWorker (`...` body): no implementation to embed. Emit a guard
    # that fails loudly if dispatched without a runtime binding, instead of
    # silently no-op'ing.
    if func.requires_runtime_binding:
        return (
            f'"""SubWorker: {func.name} — runtime-bound callback (no default impl)."""\n'
            f"\n"
            f"\n"
            f"def {func.name}(args):\n"
            f"    raise RuntimeError(\n"
            f"        \"SubWorker '{func.name}' is a runtime-bound callback with no \"\n"
            f'        "default implementation; supply it via "\n'
            f"        \"prepare(callbacks={{'{func.name}': <fn>}}).\"\n"
            f"    )\n"
        )

    body = func.body
    if not isinstance(body, _ir_core.InlineStmt):
        raise RuntimeError(f"SubWorker '{func.name}' must have an InlineStmt body, got {type(body).__name__}")

    indented_body = textwrap.indent(body.body, "    ") if body.body else "    pass"
    unpack_block = (
        "\n".join(f"    {name} = _tensor_from_continuous(args[{i}])" for i, name in enumerate(param_names))
        or "    pass"
    )

    return (
        f'"""SubWorker: {func.name} — auto-generated, callable as fn(args: MappedArgs)."""\n'
        f"\n"
        f"import torch\n"
        f"\n"
        f"from pypto.runtime.distributed_runner import _tensor_from_continuous\n"
        f"\n"
        f"\n"
        f"def _user_{func.name}({params_str}):\n"
        f"{indented_body}\n"
        f"\n"
        f"\n"
        f"def {func.name}(args):\n"
        f"{unpack_block}\n"
        f"    _user_{func.name}({params_str})\n"
    )


def _collect_chip_task_functions(
    orch_func: _ir_core.Function,
    program: _ir_core.Program,
) -> list[_ir_core.Function]:
    """Collect ``orch_func`` and all chip-level callees reachable from its body.

    Walks the call graph starting from ``orch_func`` and returns any
    InCore/AIC/AIV/Group/Spmd function transitively called. This filters out
    chip kernels belonging to *other* orchestrations in multi-orchestration
    programs (e.g., L3 programs with multiple ``with pl.at(level=CHIP)``
    scopes), preventing redundant compilation and cross-orchestration name
    collisions in ``next_levels/{orch}/`` artifacts.
    """
    # A Graph fragment belongs to the chip sub-program like any other callee.
    # Omitting it here does not merely skip the fragment: the walk stops at it,
    # so every kernel reachable *only* through it disappears from the
    # sub-program too, and orchestration codegen then fails looking them up.
    chip_func_types = (
        _ir_core.FunctionType.InCore,
        _ir_core.FunctionType.AIC,
        _ir_core.FunctionType.AIV,
        _ir_core.FunctionType.Group,
        _ir_core.FunctionType.Spmd,
        _ir_core.FunctionType.Graph,
        _ir_core.FunctionType.SIMT,
        _ir_core.FunctionType.VF,
        _ir_core.FunctionType.CCU,
    )

    result: list[_ir_core.Function] = [orch_func]
    visited: set[str] = {orch_func.name}
    work: list[_ir_core.Function] = [orch_func]

    while work:
        func = work.pop()
        collector = _CallCollector()
        collector.visit_stmt(func.body)
        for callee_name in collector.callee_names:
            if callee_name in visited:
                continue
            callee = program.get_function(callee_name)
            if callee is None or callee.func_type not in chip_func_types:
                continue
            visited.add(callee_name)
            result.append(callee)
            work.append(callee)

    return result


def _generate_multi_chip(
    transformed_program: _ir_core.Program,
    output_dir: str,
    skip_ptoas: bool = False,
    *,
    ptoas: _PTOASOptions,
    emit_source_loc: bool = True,
    runtime: _passes.RuntimeKind = _passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER,
    allow_reg_spill: bool = False,
) -> dict[str, str]:
    """Generate artifacts for an L2-only program with multiple Orchestrations.

    Each Orchestration function is emitted as a self-contained sub-build
    under ``next_levels/{orch_name}/``, mirroring the layout that
    :func:`_generate_with_distributed` produces for the chip tier of L3+
    programs. No ``orchestration/host_orch.py`` or ``sub_workers/`` are
    emitted because there is no L3 host driver — the user is expected to
    select an orch at call time (see ``CompiledProgram.__getitem__``).
    """
    result_files: dict[str, str] = {}
    for func in transformed_program.functions.values():
        if func.func_type != _ir_core.FunctionType.Orchestration:
            continue
        chip_funcs = _collect_chip_task_functions(func, transformed_program)
        chip_program = _ir_core.Program(chip_funcs, func.name, transformed_program.span)
        chip_subdir = os.path.join(output_dir, "next_levels", func.name)
        chip_files = _generate_single_chip(
            chip_program,
            chip_subdir,
            skip_ptoas,
            ptoas=ptoas,
            emit_source_loc=emit_source_loc,
            runtime=runtime,
            allow_reg_spill=allow_reg_spill,
        )
        for path, content in chip_files.items():
            result_files[f"next_levels/{func.name}/{path}"] = content
    return result_files


def _generate_pto_bundle(
    program: _ir_core.Program,
    *,
    generator: _codegen_core.PTOCodegen | None = None,
    skip_ptoas: bool,
    memory_planner: _passes.MemoryPlanner,
    emit_source_loc: bool,
    is_group: bool = False,
    buffer_id_sync: bool = False,
) -> tuple[str, tuple[_codegen_core.VFHelper, ...], dict[str, list[str]]]:
    """Retain combined diagnostic output; execution consumes structured artifacts."""
    if generator is None:
        generator = _codegen_core.PTOCodegen()
        generator.set_scalar_offset_program(program)
    emit_tile_addr = memory_planner != _passes.MemoryPlanner.PTOAS
    if not skip_ptoas and uses_native_fp4_mx(program):
        check_native_fp4_mx_support()
    bundle = generator.generate_bundle(
        program,
        emit_tile_addr=emit_tile_addr,
        emit_source_loc=emit_source_loc,
        diagnostic_only=skip_ptoas,
        buffer_id_sync=buffer_id_sync,
    )
    if skip_ptoas:
        return bundle.caller_source, tuple(bundle.helpers), bundle.entry_helpers
    if bundle.helpers:
        entries = [f for f in program.functions.values() if _ir_core.is_incore_type(f.func_type)]
        if is_group and any(h.kind == "simt" for h in bundle.helpers):
            raise ValueError("SIMT execution does not yet support grouped functions")
        if any(h.kind == "vf" for h in bundle.helpers):
            # VFEmitter checks Tile addresses and FIFO borrows, then records the AIV owner.
            # Only the packaging mode depends on the caller's is_group flag.
            if is_group and (
                len(entries) != 2
                or {f.func_type for f in entries}
                != {
                    _ir_core.FunctionType.AIC,
                    _ir_core.FunctionType.AIV,
                }
            ):
                raise ValueError("Grouped VF execution requires exactly one AIC and one AIV function")
            if not is_group and len(entries) != 1:
                raise ValueError("VF execution does not yet support ungrouped peer functions")
    return bundle.caller_source, tuple(bundle.helpers), bundle.entry_helpers


def _with_device_helpers(
    entries: list[_ir_core.Function], program: _ir_core.Program
) -> list[_ir_core.Function]:
    """Keep reachable device helpers in a unit without registering runtime tasks.

    One body walk per entry/helper and a visited set give stable deduplication;
    unused original helpers left behind by specialization need not be emitted.
    """
    functions = list(entries)
    visited = {function.name for function in entries}
    index = 0
    while index < len(functions):
        collector = _CallCollector()
        collector.visit_stmt(functions[index].body)
        index += 1
        for name in collector.callee_names:
            if name in visited:
                continue
            callee = program.get_function(name)
            if callee is not None and callee.func_type in (
                _ir_core.FunctionType.SIMT,
                _ir_core.FunctionType.VF,
            ):
                visited.add(name)
                functions.append(callee)
    return functions


def _validate_external_bridge_runtime(program: _ir_core.Program, runtime: _passes.RuntimeKind) -> None:
    for function in program.functions.values():
        if EXTERNAL_PREFLIGHT_SOURCE_ATTR in function.attrs:
            # Older artifacts and c_pointer checkers use the TMR tensor ABI.
            required = function.attrs.get(EXTERNAL_RUNTIME_ATTR, "tensormap_and_ringbuffer")
            if _runtime_name_for_codegen(runtime) != required:
                raise ValueError(f"External runtime bridge for {function.name} requires {required}")


def _chip_host_tensor_indices(
    orch_func: _ir_core.Function,
    runtime: _passes.RuntimeKind,
    emit_config: bool,
    host_slots: dict[str, list[int]] | None,
) -> list[int]:
    """Share HBG control slots between a CHIP manifest and the L3 dispatcher."""
    # Standalone L2 skips transfer validation when emitting raw PTO. L3 still
    # generates the HOST dispatcher in that case and needs the same slot indices.
    if (not emit_config and host_slots is None) or not _passes.is_host_build_graph(runtime):
        return []
    indices = _host_tensor_indices(orch_func)
    if host_slots is not None and indices:
        host_slots[orch_func.name] = indices
    return indices


def _generate_single_chip(
    transformed_program: _ir_core.Program,
    output_dir: str,
    skip_ptoas: bool = False,
    *,
    ptoas: _PTOASOptions,
    emit_source_loc: bool = True,
    runtime: _passes.RuntimeKind = _passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER,
    kernel_entry_scalar_count: int = 0,
    allow_reg_spill: bool = False,
    orchestration_results: dict[str, _codegen_core.OrchestrationResult] | None = None,
    host_slots: dict[str, list[int]] | None = None,
) -> dict[str, str]:
    """Generate artifacts for a single-chip (L0-L2) program.

    Assumes the program contains at most one Orchestration function.
    Multi-orch programs are pre-split by :func:`_generate_multi_chip`
    (called from the top-level :func:`generate` dispatcher), so each
    sub-program reaching this function has exactly one orch.
    """
    # Distributed builds retain the results for HOST codegen; single-chip
    # callers need only the rendered files and use a local result sink.
    orchestration_results = orchestration_results if orchestration_results is not None else {}
    result_files: dict[str, str] = {}
    errors: list[tuple[str, Exception]] = []
    prof = CompileProfiler.current()

    orch_func = next(
        (
            f
            for f in transformed_program.functions.values()
            if f.func_type == _ir_core.FunctionType.Orchestration
        ),
        None,
    )

    _validate_external_bridge_runtime(transformed_program, runtime)

    groups, ungrouped = _build_group_mapping(transformed_program)

    # Builtin-template kernels are generated from a template rather than by
    # PyPTO codegen, so they are skipped in the same places external kernels are
    # — but their source is written into this artifact, not referenced in place.
    def _skips_pto_codegen(func: _ir_core.Function) -> bool:
        return _external_source_of(func) is not None or BUILTIN_TEMPLATE_DIR_ATTR in func.attrs

    emitted_incore_funcs = [
        func for members in groups.values() for func in members if not _skips_pto_codegen(func)
    ] + [func for func in ungrouped if not _skips_pto_codegen(func)]

    # External kernels are referenced at their original path in the manifest
    # (kept beside their sibling sources so relative #include "../..." resolve),
    # so PyPTO neither codegens nor copies them.
    func_name_to_external_source: dict[str, str] = {
        f.name: src
        for f in transformed_program.functions.values()
        if (src := _external_source_of(f)) is not None
    }
    func_name_to_external_include_dirs: dict[str, tuple[str, ...]] = {
        f.name: include_dirs
        for f in transformed_program.functions.values()
        if _external_source_of(f) is not None
        if (include_dirs := _external_include_dirs_of(f))
    }

    # ── Phase 1: IR → MLIR (sequential, fast) ────────────────────────
    # PTOCodegen converts IR to MLIR strings. This is cheap (pure string
    # generation) and runs sequentially so that we don't contend on the GIL.
    # When ptoas owns memory planning, omit the physical `pto.alloc_tile addr`
    # so ptoas runs at --pto-level=level2 (which rejects any addr operand).
    # Source locations let ptoas name the user's .py line instead of a line in
    # the generated artifact (which, under @pl.jit, the user never sees).
    generator = _codegen_core.PTOCodegen()
    generator.set_scalar_offset_program(transformed_program)
    units: list[_CodegenUnit] = []

    # Grouped functions: one MLIR module per group
    for group_name, members in groups.items():
        try:
            # External kernels are referenced in place (see the manifest map);
            # skip PyPTO codegen for them. A group must be all-external or
            # all-DSL — mixing is rejected (the DSL members would need cross-core
            # protocol wiring the external source can't participate in).
            ext_members = [m for m in members if _external_source_of(m) is not None]
            if ext_members:
                if len(ext_members) != len(members):
                    dsl = ", ".join(m.name for m in members if _external_source_of(m) is None)
                    raise RuntimeError(
                        f"Group '{group_name}' mixes external and DSL kernels "
                        f"(DSL members: {dsl}). A group must be all-external or all-DSL."
                    )
                continue
            grouped_program = _ir_core.Program(
                _with_device_helpers(members, transformed_program), group_name, transformed_program.span
            )
            stage = StageRecord(name=f"kernel_codegen:{group_name}", start=time.perf_counter())
            ir_record = StageRecord(name="ir_to_mlir", start=time.perf_counter())
            pto_code, helpers, entry_helpers = _generate_pto_bundle(
                grouped_program,
                generator=generator,
                skip_ptoas=skip_ptoas,
                memory_planner=_group_memory_planner(members, ptoas.memory_planner),
                emit_source_loc=emit_source_loc,
                is_group=True,
                buffer_id_sync=ptoas.sync_strategy == _passes.AutoSyncStrategy.BUFID
                or _group_buffer_id_sync(members),
            )
            ir_record.end = time.perf_counter()
            stage.children.append(ir_record)
            units.append(
                _CodegenUnit(
                    group_name,
                    pto_code,
                    members,
                    is_group=True,
                    stage_record=stage,
                    helpers=helpers,
                    entry_helpers=entry_helpers,
                    entry_uses_reg_saturation=frozenset(
                        f.name for f in members if _uses_reg_saturation(f, transformed_program)
                    ),
                    entry_uses_bf16_to_fp16_cast=frozenset(
                        f.name for f in members if _uses_bf16_to_fp16_tile_cast(f, transformed_program)
                    ),
                    allow_reg_spill=allow_reg_spill,
                )
            )
        except Exception as e:
            func_names = ", ".join(m.name for m in members)
            logger.error("Failed to compile group '%s' [%s]: %s", group_name, func_names, e)
            errors.append((group_name, e))

    for func in ungrouped:
        try:
            # External kernel: referenced in place (see the manifest map).
            # Builtin-template kernel: already rendered into this artifact.
            # Either way, skip PyPTO codegen.
            if _skips_pto_codegen(func):
                continue
            peer_names = _extract_peer_function_names(func)
            peer_funcs: list[_ir_core.Function] = []
            for name in peer_names:
                peer_func = transformed_program.get_function(name)
                if peer_func is not None:
                    peer_funcs.append(peer_func)
            single_program = _ir_core.Program(
                _with_device_helpers([*peer_funcs, func], transformed_program),
                func.name,
                transformed_program.span,
            )
            stage = StageRecord(name=f"kernel_codegen:{func.name}", start=time.perf_counter())
            ir_record = StageRecord(name="ir_to_mlir", start=time.perf_counter())
            pto_code, helpers, entry_helpers = _generate_pto_bundle(
                single_program,
                generator=generator,
                skip_ptoas=skip_ptoas,
                memory_planner=ptoas.memory_planner,
                emit_source_loc=emit_source_loc,
                buffer_id_sync=ptoas.sync_strategy == _passes.AutoSyncStrategy.BUFID,
            )
            ir_record.end = time.perf_counter()
            stage.children.append(ir_record)
            units.append(
                _CodegenUnit(
                    func.name,
                    pto_code,
                    [func],
                    is_group=False,
                    stage_record=stage,
                    helpers=helpers,
                    entry_helpers=entry_helpers,
                    entry_uses_reg_saturation=frozenset({func.name})
                    if _uses_reg_saturation(func, transformed_program)
                    else frozenset(),
                    entry_uses_bf16_to_fp16_cast=frozenset({func.name})
                    if _uses_bf16_to_fp16_tile_cast(func, transformed_program)
                    else frozenset(),
                    allow_reg_spill=allow_reg_spill,
                )
            )
        except Exception as e:
            logger.error("Failed to compile function '%s': %s", func.name, e)
            errors.append((func.name, e))

    # ── Phase 2: ptoas (parallel, slow) ──────────────────────────────
    # Each _emit_unit call runs the ptoas subprocess and generates the
    # kernel wrapper.  These are data-independent and subprocess-heavy, so
    # a thread pool gives real parallelism (subprocess.run releases the GIL).
    _run_ptoas_phase(
        units,
        output_dir,
        skip_ptoas,
        prof,
        result_files,
        errors,
        memory_planner=ptoas.memory_planner,
        sync_strategy=ptoas.sync_strategy,
        dump_ptoas_passes=ptoas.dump_passes,
    )

    # Orchestration + config
    builtin_sources: list[_codegen_core.BuiltinSourceSpec] = []
    if orch_func is not None:
        try:
            if not skip_ptoas and any(
                'pto.backend = "vpto"' in unit.pto_code.partition("\n")[0] for unit in units
            ):
                raise NotImplementedError(
                    "VPTO object compilation succeeded, but PTOAS does not yet expose the "
                    "device direct-call ABI required by PyPTO runtime wrappers. "
                    "The compiled .o files are retained; runtime execution is unsupported."
                )
            with _profiling_stage(prof, "orchestration_codegen"):
                orch_result = _codegen_core.generate_orchestration(
                    transformed_program, orch_func, runtime=runtime
                )
            orchestration_results[orch_func.name] = orch_result
            builtin_sources = orch_result.builtin_sources
            result_files[f"orchestration/{orch_func.name}.cpp"] = (
                f"// Orchestration Function: {orch_func.name}\n"
                f"// Generated by PyPTO IR Compiler\n\n"
                f"{orch_result.code}"
            )
            # A graph with no PyPTO-generated kernel has no PTOAS phase to skip.
            # It still needs the manifest so the runtime can compile those
            # sources with CCEC and assemble the orchestration.
            codegen_free_kernels = {
                f.name for f in transformed_program.functions.values() if _skips_pto_codegen(f)
            }
            all_kernels_external = all(
                r.code_name in codegen_free_kernels for r in orch_result.kernel_registrations
            )
            emit_config = not skip_ptoas or all_kernels_external
            host_indices = _chip_host_tensor_indices(orch_func, runtime, emit_config, host_slots)
            if emit_config:
                result_files["kernel_config.py"] = _generate_config_file(
                    orch_func.name,
                    orch_result.kernel_registrations,
                    [*orch_result.orchestration_signature, *(["SCALAR"] * kernel_entry_scalar_count)],
                    func_name_to_external_source,
                    func_name_to_external_include_dirs,
                    enable_sdma=any(_uses_sdma_workspace(func) for func in emitted_incore_funcs),
                    runtime=runtime,
                    host_tensor_indices=host_indices,
                    unshared_code_names=codegen_free_kernels,
                    compile_requirements=_KernelCompileRequirements(
                        binary_policy={
                            f.name: f.attrs[EXTERNAL_BINARY_POLICY_ATTR]
                            for f in transformed_program.functions.values()
                            if EXTERNAL_BINARY_POLICY_ATTR in f.attrs
                        },
                        vpto_sources={
                            # Registration lookup uses each member's code_name. A
                            # group name is not a callable entry and would silently
                            # drop AIV dependencies (or attach them to the AIC).
                            name: paths
                            for unit in units
                            if unit.helpers
                            for name, paths in unit.runtime_sources().items()
                        },
                    ),
                )
                result_files["kernel_config.py"] += _ccu_config(orch_result.ccu_modules)
        except Exception as e:
            logger.error("Failed to generate orchestration '%s': %s", orch_func.name, e)
            errors.append((orch_func.name, e))
    # Rendering consumes codegen metadata without changing its identities.
    # Keep template diagnostics outside the orchestration error wrapper.
    result_files.update(_render_builtin_kernel_sources(builtin_sources))

    if errors:
        report = _format_error_report(errors, output_dir)
        if result_files:
            raise PartialCodegenError(report, result_files)
        raise RuntimeError(report)

    return result_files
