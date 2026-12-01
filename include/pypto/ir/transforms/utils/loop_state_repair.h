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

#ifndef PYPTO_IR_TRANSFORMS_UTILS_LOOP_STATE_REPAIR_H_
#define PYPTO_IR_TRANSFORMS_UTILS_LOOP_STATE_REPAIR_H_

#include <functional>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/utils/transform_utils.h"

namespace pypto {
namespace ir {
namespace loop_repair {

// --- Statement construction helpers ---

StmtPtr MakeBody(const std::vector<StmtPtr>& stmts, const Span& span);

// --- Compound statement rebuild helpers ---

StmtPtr RebuildForStmt(const std::shared_ptr<const ForStmt>& f, const ControlFlowBodyPtr& new_body);

StmtPtr RebuildForStmt(const std::shared_ptr<const ForStmt>& f, const std::vector<IterArgPtr>& iter_args,
                       const ControlFlowBodyPtr& new_body, const std::vector<VarPtr>& return_vars);

StmtPtr RebuildWhileStmt(const std::shared_ptr<const WhileStmt>& w, const ControlFlowBodyPtr& new_body);

StmtPtr RebuildWhileStmt(const std::shared_ptr<const WhileStmt>& w, const std::vector<IterArgPtr>& iter_args,
                         const ControlFlowBodyPtr& new_body, const std::vector<VarPtr>& return_vars);

StmtPtr RebuildIfStmt(const std::shared_ptr<const IfStmt>& s, const std::vector<StmtPtr>& new_then,
                      const std::optional<std::vector<StmtPtr>>& new_else_stmts);

StmtPtr RebuildLoop(const std::shared_ptr<const ForStmt>& for_stmt,
                    const std::shared_ptr<const WhileStmt>& while_stmt,
                    const std::vector<IterArgPtr>& iter_args, const ControlFlowBodyPtr& new_body,
                    const std::vector<VarPtr>& return_vars);

// --- IfStmt else-branch processing template ---

template <typename Fn>
std::optional<std::vector<StmtPtr>> ProcessElseBranch(const std::shared_ptr<const IfStmt>& if_stmt,
                                                      Fn&& transform_fn);

// --- Tail-statement transformation template ---

template <typename Fn>
StmtPtr TransformLastStmt(const StmtPtr& stmt, Fn&& transform_fn);

// --- Loop state repair functions ---

std::vector<StmtPtr> StripDeadIterArgs(const std::vector<StmtPtr>& stmts,
                                       const std::vector<ExprPtr>& yields = {});

void BuildDefMap(const std::vector<StmtPtr>& stmts, std::unordered_map<const Var*, StmtPtr>& def_map);

/// Restore missing loop initializer definitions without duplicating visible
/// producers. Parameters and pending cross-core remaps are already bound.
/// validate_restore checks any missing definition before it is added to the split body.
std::vector<StmtPtr> FixupIterArgInitValues(const std::vector<StmtPtr>& stmts,
                                            const std::unordered_map<const Var*, StmtPtr>& original_def_map,
                                            const std::vector<VarPtr>& params = {},
                                            const std::unordered_set<const Var*>& extra_defined = {},
                                            const std::function<void(const StmtPtr&)>& validate_restore = {});

/// Rewrite each trailing yield value that names a Var no longer visible at that
/// point to the carry backing its slot, so a producer pruned by an earlier split
/// leaves the incoming value flowing through instead of a dangling reference.
///
/// `params` are the enclosing function's parameters. They are bound by the
/// signature rather than by a body statement, so the walk cannot discover them:
/// pass them or a yield that legitimately forwards a parameter is mistaken for a
/// dangling one and silently replaced by its slot's own carry.
///
/// `extra_defined` carries the same meaning as in `StripDanglingIfReturnVars`:
/// Vars whose defining statement this split replaced and whose references a
/// later remap repoints. They are pending, not dangling — rewriting one here
/// deletes the very reference the remap would have fixed.
std::vector<StmtPtr> FixupDanglingYieldValues(const std::vector<StmtPtr>& stmts,
                                              const std::vector<VarPtr>& params,
                                              const std::unordered_set<const Var*>& extra_defined);

/// Strip IfStmt return_vars whose corresponding yield value (in either
/// branch) references a Var not visible at that branch — i.e. the producer
/// was pruned by an earlier split (e.g. ExpandMixedKernel removing AIC-only
/// statements from the AIV body) but the yield carrying its value survived.
///
/// `extra_defined` lists Var pointers that should also be treated as defined
/// even when no in-branch AssignStmt produces them — for callers that will
/// remap those Vars to valid in-branch definitions in a later step (e.g.
/// ExpandMixedKernel's post-FinalizeSplitCoreBody DeepClone substituting
/// boundary tpop sources via `tpop_var_remap`).
///
/// For each true-orphan return_var index, the index is dropped from
/// `return_vars_` AND from both branches’ yield values.
/// Downstream references to the dropped return_var become dangling and are
/// cleaned up by the rest of the FinalizeSplitCoreBody pipeline
/// (StripDeadIterArgs, FixupDanglingYieldValues, EliminateDeadCode).
std::vector<StmtPtr> StripDanglingIfReturnVars(const std::vector<StmtPtr>& stmts,
                                               const std::unordered_set<const Var*>& extra_defined = {});

/// `params` are the split function's parameters, visible on entry to both
/// dangling-yield repair and IfStmt return-value cleanup. Neither walk can
/// discover these definitions from statements in the body.
std::vector<StmtPtr> FinalizeSplitCoreBody(const std::vector<StmtPtr>& stmts,
                                           const std::unordered_map<const Var*, StmtPtr>& original_def_map,
                                           const std::unordered_set<const Var*>& extra_defined,
                                           const std::vector<VarPtr>& params,
                                           const std::function<void(const StmtPtr&)>& validate_restore = {});

// ============================================================================
// Template implementations (must be in header)
// ============================================================================

template <typename Fn>
std::optional<std::vector<StmtPtr>> ProcessElseBranch(const std::shared_ptr<const IfStmt>& if_stmt,
                                                      Fn&& transform_fn) {
  if (!if_stmt->HasElse()) return std::nullopt;
  return transform_fn(if_stmt->else_body_->stmts_->stmts_);
}

template <typename Fn>
StmtPtr TransformLastStmt(const StmtPtr& stmt, Fn&& transform_fn) {
  auto apply_to_back = [&](std::vector<StmtPtr>& stmts) {
    if (stmts.empty()) return;
    auto result = TransformLastStmt(stmts.back(), transform_fn);
    if (result) {
      stmts.back() = result;
    } else {
      stmts.pop_back();
    }
  };

  if (auto if_stmt = std::dynamic_pointer_cast<const IfStmt>(stmt)) {
    auto then_stmts = if_stmt->then_body_->stmts_->stmts_;
    apply_to_back(then_stmts);
    auto else_stmts = ProcessElseBranch(if_stmt, [&](std::vector<StmtPtr> es) {
      apply_to_back(es);
      return es;
    });
    return RebuildIfStmt(if_stmt, then_stmts, else_stmts);
  }

  if (auto seq = std::dynamic_pointer_cast<const SeqStmts>(stmt)) {
    auto seq_stmts = seq->stmts_;
    apply_to_back(seq_stmts);
    return MakeBody(seq_stmts, seq->span_);
  }

  return transform_fn(stmt);
}

}  // namespace loop_repair
}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_TRANSFORMS_UTILS_LOOP_STATE_REPAIR_H_
