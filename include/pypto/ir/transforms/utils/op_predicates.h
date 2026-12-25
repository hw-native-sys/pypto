/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#ifndef PYPTO_IR_TRANSFORMS_UTILS_OP_PREDICATES_H_
#define PYPTO_IR_TRANSFORMS_UTILS_OP_PREDICATES_H_

#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/ir/expr.h"

namespace pypto {
namespace ir {
namespace op_predicates {

/// Scalar GM accesses explicitly requested to bypass the issuing core's DCache.
bool IsDCacheBypassRead(const CallPtr& call);
bool IsDCacheBypassWrite(const CallPtr& call);

/// Whether tile.cast must keep its result disjoint from its source. Widening
/// casts are unsafe in place on every target. A2/A3 narrowing casts process all
/// row heads before the tails, so later output rows can overwrite unread input.
/// BF16 to packed FP4 also requires disjoint buffers on A5.
/// Callers without a resolved target must conservatively pass is_a2a3=true.
bool CastRequiresDisjointSource(const CallPtr& call, bool is_a2a3);

/// Payload/scale argument indices of the MX matrix instruction families.
std::vector<std::pair<size_t, size_t>> GetMxDataScalePairs(const CallPtr& call);

/// Whether a destination-passing load is a dense MX scale transfer.
bool IsMxScaleGather(const CallPtr& call);

/// Index of the argument a builtin *output-side* op binds its result to.
///
/// These ops do not allocate: they bind a fresh SSA var to a buffer an existing
/// value already names, so the result inherits that argument's identity — and
/// with it anything derived from identity, such as which function parameter a
/// value traces back to or which communication context a DistributedTensor
/// belongs to (`tile.store(value, indices, target)` -> `args[2]`,
/// `tensor.assemble(target, source, offset)` -> `args[0]`).
///
/// The op declares this itself via `set_output_reuses_input(idx)`; this is a
/// registry read, not an op list, so a newly added in-place op is picked up
/// without touching every lineage analysis. Note the sibling declaration
/// `set_output_memory_inherit_input()` is a *different* statement — it fixes the
/// output's memory SPACE, not its buffer, and carries no argument index (see
/// `IsBufferAliasingViewOp`).
///
/// @return the aliased argument index, or nullopt when @p op declares no reuse
///         or @p arg_count is too small for the declared index
[[nodiscard]] std::optional<size_t> BuiltinWritebackArgIndex(const OpPtr& op, size_t arg_count);

/// Immediate source of a physical buffer alias: a Var/IterArg, an in-place
/// view's first operand, or the registry-declared writeback operand. Returns
/// nullptr for fresh storage or unknown provenance. This is a storage relation,
/// not host return lineage; inheriting only a memory space does not suffice.
/// Shared by borrowed-storage classification and FIFO lifetime analysis.
[[nodiscard]] ExprPtr GetBufferAliasSource(const ExprPtr& value);

/// True if the Call targets a tpop op (tile.tpop_from_aic / tile.tpop_from_aiv).
/// Decided by the registry's CrossCoreRole, not by op-name string matching.
bool IsTPop(const CallPtr& call);

/// True if the Call targets a tpush op (tile.tpush_to_aic / tile.tpush_to_aiv).
bool IsTPush(const CallPtr& call);

/// True if the Call targets a tfree op (system.tfree_to_aic / system.tfree_to_aiv).
bool IsTFree(const CallPtr& call);

/// A Tensor-entry TALLOC, TPOP, TPUSH or TFREE on a caller-owned GM ring.
bool IsGmFifoEntryOp(const CallPtr& call);

/// True if the Call targets an initialize_pipe op
/// (system.aic_initialize_pipe / system.aiv_initialize_pipe).
bool IsInitializePipe(const CallPtr& call);
/// Tile pipes need compiler-managed scratch. A global-entry initializer binds its own GM storage.
bool IsTilePipeInitializer(const CallPtr& call);

/// True if `op_name` is an inherit-input view op whose output ALIASES its input's
/// buffer in place — a zero-copy reinterpretation (slice / reshape / extract /
/// transpose_view / ...). Decided by the registry:
/// `OutputMemoryInheritsInput() && IsInplaceSafe()`.
/// Excludes `tile.transpose`: it permutes data into a FRESH buffer (pto.ttrans is
/// registered not_inplace_safe()), so its output does NOT alias the input.
///
/// Used wherever a view over a buffer-less tile (e.g. a cross-core tpop result)
/// must be treated as the SAME underlying buffer: InitMemRef's buffer-less
/// propagation and the tpop lifetime / tfree finalizer.
bool IsBufferAliasingViewOp(const std::string& op_name);

/// True when the op's output lands in a source operand's storage rather than a
/// buffer of its own — either a buffer-aliasing view (`IsBufferAliasingViewOp`)
/// or an in-place / accumulate op (`GetOutputReusesInputArg`).
///
/// Broader than `IsBufferAliasingViewOp` by the in-place / accumulate case only.
/// Both exclude `tile.transpose`: it inherits the input's memory *space* but
/// permutes into a fresh buffer, so it does own its storage.
///
/// Use this to answer "does this output get to choose its own buffer" —
/// InitMemRef rejects a declared allocation on such an output, and MemoryReuse
/// excludes those tiles from the co-live check because they occupy storage the
/// source already accounts for.
bool OutputInheritsSourceBuffer(const std::string& op_name);

/// True for builtin ops whose name is namespaced `tile.` / `tensor.` /
/// `system.` / `array.` / `reg.`, or for the distributed context query
/// `pld.system.get_comm_ctx`. Builtin ops are never user Functions, so they
/// carry no callee body and no Out/InOut params to trace.
///
/// This is a deliberate string-prefix *family* check, not a registry lookup:
/// it must classify op names that may not be registered (e.g. during `.pto`
/// deserialization or partway through a lowering pass). It matches an entire
/// namespace, not a single operator, so `IsOp` / `GetOp` do not apply here
/// (see `operator-identity-checks.md`). It is the single canonical home for a
/// predicate that was previously copy-pasted across the IR and codegen layers.
bool IsBuiltinOp(const std::string& op_name);

/// True for a public managed `pld.tensor.*` collective — the seven ops a user
/// writes and a lowering rail later expands (composite in an InCore body,
/// builtin dispatch in a HOST orchestrator, one local AIV task in a CHIP
/// orchestration).
///
/// These are the only `pld.` operators that legitimately *survive* inside an
/// orchestration body: they are written there by the user and live until their
/// rail runs. Every other `pld.` op is either InCore-only (`pld.tile.put`,
/// `pld.system.notify`, ...) or HOST-only (`pld.tensor.alloc_window_buffer`,
/// `pld.tensor.window`), so an orchestration body holding one is an error the
/// reference verifier still reports.
///
/// Matched by name through `IsOp`, so a typo fails loudly at the comparison
/// site (see `operator-identity-checks.md`). Shared rather than duplicated
/// because three sites must agree on the same set: the composite rail's
/// deferral, the CHIP rail's post-condition, and the reference verifier's
/// exemption.
bool IsManagedTensorCollective(const OpPtr& op);

/// True if the Call publishes data that a peer rank may read after a subsequent
/// `pld.system.notify`, so a GM `system.fence` must separate it from that notify:
///   - remote writes: `pld.tile.remote_store` / `pld.tile.put` / `pld.tensor.put`;
///   - a local `tile.store` whose destination tensor (arg 2) is window-bound
///     (`DistributedTensorType`) — a peer can `remote_load` it;
///   - a `pld.tile.get` / `pld.tensor.get` whose local destination (arg 0) is
///     window-bound — same publishing obligation as a local store;
///   - conservatively, a call to an unregistered op name (a user function whose
///     body is not analysed interprocedurally).
bool IsPublishingWrite(const CallPtr& call);

}  // namespace op_predicates
}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_TRANSFORMS_UTILS_OP_PREDICATES_H_
