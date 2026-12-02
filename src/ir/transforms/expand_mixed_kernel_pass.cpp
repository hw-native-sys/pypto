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

#include <algorithm>
#include <any>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/core/any_cast.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/core_affinity_kind.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/call_shape_binding.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/core_side_ops.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/dead_code_elimination.h"
#include "pypto/ir/transforms/utils/deep_clone_utils.h"
#include "pypto/ir/transforms/utils/deferred_wait_contract.h"
#include "pypto/ir/transforms/utils/direct_l1_dma.h"
#include "pypto/ir/transforms/utils/loop_state_repair.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/per_kernel_memory_planner.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"
#include "pypto/ir/transforms/utils/split_axis_utils.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/transforms/utils/tpop_tfree_finalizer.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/expand_mixed_kernel/group_abi.h"

namespace pypto {
namespace ir {

namespace {

using core_affinity::ClassifyCallAffinity;
using core_affinity::ClassifyMoveDirection;
using core_affinity::CombineAffinity;
using core_affinity::CoreAffinity;
using core_affinity::CoreSide;
using core_affinity::CVBoundaryMove;
using core_affinity::CVDirection;
using cross_core_pipe::BuildAutomaticPipeSetup;
using cross_core_pipe::PrependPipeSetup;
using loop_repair::BuildDefMap;
using loop_repair::FinalizeSplitCoreBody;
using loop_repair::MakeBody;
using tpop_tfree::FinalizeTpopTfrees;

// ============================================================================
// Flatten body helper
// ============================================================================

// Use the shared utility; local alias preserves call sites.
const auto& FlattenBody = transform_utils::FlattenToStmts;

using AivPlacement = std::unordered_set<const Call*>;

class SplitRegionFinder : public IRVisitor {
 public:
  bool found = false;
  void VisitStmt(const StmtPtr& stmt) override {
    if (!found) IRVisitor::VisitStmt(stmt);
  }
  void VisitStmt_(const SplitAivScopeStmtPtr&) override { found = true; }
};

// Native Vec-to-Mat transfers run on AIV. Automatic expansion binds Mat
// handles on AIC, loses Vec operands of insert/extract, and stages moves via a
// generic NZ-to-NZ copy that uses incorrect FP4 byte strides. BF16 NZ inserts
// also need both handles on AIV; classifying them from the Mat target would
// place MTE3 work on AIC. Explicit AIV kernels retain both handles.
class NativeVecToMatTransferValidator : public IRVisitor {
 protected:
  void VisitExpr_(const CallPtr& call) override {
    const bool insert = IsOp(call, "tile.assemble");
    if ((insert && call->args_.size() >= 2) ||
        ((IsOp(call, "tile.move") || IsOp(call, "tile.extract")) && !call->args_.empty())) {
      auto target = As<TileType>(insert ? call->args_[0]->GetType() : call->GetType());
      auto source = As<TileType>(call->args_[insert ? 1 : 0]->GetType());
      bool bf16_insert = false;
      if (source && insert && source->dtype_ == DataType::BF16 &&
          PassContext::CurrentBackend()
              ->RequireExtension<backend::AscendCrossCoreSpec>()
              .rejects_mixed_bf16_nz_vec_to_mat_assemble) {
        const auto view = tile_view_semantics::GetEffectiveTileView(*source);
        bf16_insert = view.blayout == TileLayout::col_major && view.slayout == TileLayout::row_major &&
                      view.fractal == 512 &&
                      (view.compact == CompactMode::null || view.compact == CompactMode::row_plus_one);
      }
      CHECK_SPAN(!target || !source || (!source->dtype_.IsPackedFp4() && !bf16_insert) ||
                     source->GetMemorySpace() != MemorySpace::Vec ||
                     target->GetMemorySpace() != MemorySpace::Mat,
                 call->span_)
          << (bf16_insert ? "A5 BF16 NZ" : "Packed FP4")
          << " Vec-to-Mat transfer in a generic InCore function is unsupported "
             "by mixed-core expansion; use an explicit FunctionType.AIV function to keep both tile "
             "handles on the vector core";
    }
    IRVisitor::VisitExpr_(call);
  }
};

// Shallow-copy only the statement receiving an erased wrapper's comments.
// Descendants and variable identities stay shared; input metadata stays intact.
class StatementCommentPrepender : public IRMutator {
 public:
  explicit StatementCommentPrepender(std::vector<std::string> comments) : comments_(std::move(comments)) {}

 protected:
#define COPY_COMMENTED_STMT(Type)                                                                            \
  StmtPtr VisitStmt_(const Type##Ptr& op) override {                                                         \
    auto result = MutableCopy(op);                                                                           \
    result->leading_comments_.insert(result->leading_comments_.begin(), comments_.begin(), comments_.end()); \
    return result;                                                                                           \
  }
  COPY_COMMENTED_STMT(AssignStmt)
  COPY_COMMENTED_STMT(IfStmt)
  COPY_COMMENTED_STMT(YieldStmt)
  COPY_COMMENTED_STMT(ReturnStmt)
  COPY_COMMENTED_STMT(ForStmt)
  COPY_COMMENTED_STMT(WhileStmt)
  COPY_COMMENTED_STMT(InCoreScopeStmt)
  COPY_COMMENTED_STMT(ClusterScopeStmt)
  COPY_COMMENTED_STMT(GraphScopeStmt)
  COPY_COMMENTED_STMT(HierarchyScopeStmt)
  COPY_COMMENTED_STMT(SpmdScopeStmt)
  COPY_COMMENTED_STMT(RuntimeScopeStmt)
  COPY_COMMENTED_STMT(CommDomainScopeStmt)
  COPY_COMMENTED_STMT(EvalStmt)
  COPY_COMMENTED_STMT(BreakStmt)
  COPY_COMMENTED_STMT(ContinueStmt)
  COPY_COMMENTED_STMT(InlineStmt)
#undef COPY_COMMENTED_STMT

 private:
  std::vector<std::string> comments_;
};

// Consume the lexical contract once. All later analyses use this same body and
// placement map; neither is serialized or shared between pass invocations.
class SplitRegionConsumer : public IRMutator {
 public:
  AivPlacement aiv_only_calls;
  bool had_regions = false;

 protected:
  StmtPtr VisitStmt_(const SplitAivScopeStmtPtr& op) override {
    std::vector<StmtPtr> body;
    AppendConsumed(op, body);
    return MakeBody(body, op->span_);
  }

  StmtPtr VisitStmt_(const SeqStmtsPtr& op) override {
    std::vector<StmtPtr> body;
    AppendConsumed(op, body);
    auto result = MutableCopy(op);
    result->stmts_ = std::move(body);
    return result;
  }

  ExprPtr VisitExpr_(const CallPtr& op) override {
    auto result = IRMutator::VisitExpr_(op);
    auto call = As<Call>(result);
    if (region_depth_ > 0 && call && !core_affinity::HasStatedLane(call) &&
        core_affinity::ClassifyCallAffinity(call) == CoreAffinity::SHARED &&
        core_affinity::IsNoDuplicateCall(call)) {
      aiv_only_calls.insert(call.get());
    }
    return result;
  }

 private:
  // Append straight-line contents directly into their enclosing statement list.
  // Nested wrappers therefore do not repeatedly copy the same descendants.
  void AppendConsumed(const StmtPtr& stmt, std::vector<StmtPtr>& body) {
    if (auto region = As<SplitAivScopeStmt>(stmt)) {
      had_regions = true;
      // The region's transpose-split hazard is NOT checked here. It is a fact
      // about what the author wrote, so it is reported by the AivSplitValid
      // verifier's check (l) twelve passes earlier, with LowerAutoVectorSplit
      // (pass 23) holding the backstop. Checking it here could only ever produce
      // a worse diagnostic: this walk is the one that CONSUMES the wrapper, so
      // the region it would name is about to stop existing.
      pending_comments_.insert(pending_comments_.end(), region->leading_comments_.begin(),
                               region->leading_comments_.end());
      ++region_depth_;
      AppendConsumed(region->body_, body);
      --region_depth_;
    } else if (auto seq = As<SeqStmts>(stmt)) {
      for (const auto& child : seq->stmts_) AppendConsumed(child, body);
    } else {
      auto comments = std::move(pending_comments_);
      pending_comments_.clear();
      auto visited = VisitStmt(stmt);
      if (!comments.empty()) visited = StatementCommentPrepender(std::move(comments)).VisitStmt(visited);
      body.push_back(visited);
    }
  }

  int region_depth_ = 0;
  std::vector<std::string> pending_comments_;
};

CoreAffinity ClassifyPlacedCall(const CallPtr& call, const AivPlacement& placement) {
  return placement.count(call.get()) ? CoreAffinity::VECTOR : ClassifyCallAffinity(call);
}

/// Validate that a deferred waiter is reached only through the task-level
/// orchestration dispatch shape produced by ScopeOutliner. The marker is
/// printable and therefore cannot be treated as provenance by itself.
class DeferredWaiterCallSiteValidator : public IRVisitor {
 public:
  DeferredWaiterCallSiteValidator(const std::unordered_set<std::string>& waiter_names, FunctionPtr caller)
      : waiter_names_(waiter_names), caller_(std::move(caller)) {}

  [[nodiscard]] const std::unordered_set<std::string>& called_waiters() const { return called_waiters_; }

 protected:
  void VisitExpr_(const CallPtr& call) override {
    if (IsWaiter(call->op_)) {
      RecordCall(call->op_, call->GetAttr<bool>("allow_early_resolve", false), call->HasAttr(kAttrPredicate),
                 call->HasAttr(kAttrCoreNum) || call->GetAttr<bool>(kAttrSyncStart, false), call->span_);
    }
    IRVisitor::VisitExpr_(call);
  }

  void VisitExpr_(const SubmitPtr& submit) override {
    if (IsWaiter(submit->op_)) {
      RecordCall(submit->op_, submit->allow_early_resolve_, submit->predicate_.has_value(),
                 submit->core_num_.has_value() || submit->sync_start_, submit->span_);
    }
    IRVisitor::VisitExpr_(submit);
  }

 private:
  [[nodiscard]] bool IsWaiter(const OpPtr& op) const {
    auto global = As<GlobalVar>(op);
    return global && waiter_names_.count(global->name_) != 0;
  }

  void RecordCall(const OpPtr& op, bool allow_early_resolve, bool predicate, bool has_launch_shape,
                  const Span& span) {
    auto global = As<GlobalVar>(op);
    INTERNAL_CHECK_SPAN(global, span) << "Internal error: deferred waiter call target is not a GlobalVar";
    // Orchestration-like, not strictly Orchestration: this asks "is the caller a
    // task-level orchestration body", which a Graph body is. Only the single
    // compilation entry keeps the strict comparison.
    CHECK_SPAN(IsOrchestrationLike(caller_->func_type_), span)
        << "deferred waiter '" << global->name_
        << "' must be dispatched directly from an Orchestration function via a task-level "
           "pl.at(CORE_GROUP) scope";
    CHECK_SPAN(!allow_early_resolve, span)
        << "deferred waiter '" << global->name_ << "' cannot use allow_early_resolve=True";
    CHECK_SPAN(!predicate, span) << "deferred waiter '" << global->name_
                                 << "' cannot use a dispatch predicate";
    CHECK_SPAN(!has_launch_shape, span)
        << "deferred waiter '" << global->name_
        << "' must be a single-block task and cannot use core_num or sync_start";
    called_waiters_.insert(global->name_);
  }

  const std::unordered_set<std::string>& waiter_names_;
  FunctionPtr caller_;
  std::unordered_set<std::string> called_waiters_;
};

// ============================================================================
// Explicit split-reshape op helpers (tile.aiv_shard / tile.aic_gather)
// ============================================================================
//
// These ops are folded into ExpandMixedKernel's cross-core boundary machinery:
// aiv_shard (cube -> vector, full -> half) becomes a CUBE_TO_VECTOR boundary,
// aic_gather (vector -> cube, half -> full) a VECTOR_TO_CUBE boundary. The
// direction is authoritative by op name: each op's declared memory names only
// its CONSUMING lane (set_output_memory — Vec for the shard, Mat for the
// gather), and the operand's space is deliberately left undeclared, so the
// direction cannot be read off a single type. The operand must still be
// PRODUCED on the pushing lane for the fold to be well-formed —
// CheckOpDrivenBoundaryOperands enforces that below.

const std::string* GetSplitReshapeOpName(const CallPtr& call) {
  if (!call) return nullptr;
  auto op = std::dynamic_pointer_cast<const Op>(call->op_);
  if (!op) return nullptr;
  if (IsOp(op, "tile.aiv_shard") || IsOp(op, "tile.aic_gather")) return &op->name_;
  return nullptr;
}

bool IsSplitReshapeOp(const CallPtr& call) { return GetSplitReshapeOpName(call) != nullptr; }

CVDirection SplitReshapeDirection(const std::string& op_name) {
  // aiv_shard pushes from the cube lane into the vector lane; aic_gather is its
  // inverse (vector lane pushes into the cube lane). Route the literal through the
  // registry getter (GetOp throws on a typo) and match by canonical name, mirroring
  // the IsOp convention for sites that hold only the op name string.
  return (op_name == OpRegistry::GetInstance().GetOp("tile.aiv_shard")->name_) ? CVDirection::CUBE_TO_VECTOR
                                                                               : CVDirection::VECTOR_TO_CUBE;
}

/// Verify no explicit split-reshape op (tile.aiv_shard / tile.aic_gather)
/// survives in a finalized AIC/AIV body — they must all be folded into
/// cross-core tpush/tpop boundaries.
void AssertNoSplitReshapeSurvives(const std::vector<StmtPtr>& stmts, const std::string& func_name) {
  std::function<void(const std::vector<StmtPtr>&)> walk = [&](const std::vector<StmtPtr>& ss) {
    for (const auto& stmt : ss) {
      CallPtr call;
      if (auto assign = std::dynamic_pointer_cast<const AssignStmt>(stmt)) {
        call = std::dynamic_pointer_cast<const Call>(assign->value_);
      } else if (auto eval = std::dynamic_pointer_cast<const EvalStmt>(stmt)) {
        call = std::dynamic_pointer_cast<const Call>(eval->expr_);
      }
      if (call) {
        INTERNAL_CHECK_SPAN(!IsSplitReshapeOp(call), call->span_)
            << "Internal error: explicit split-reshape op survived ExpandMixedKernel in '" << func_name
            << "' — boundary folding failed to recognise it.";
      }
      if (auto for_stmt = std::dynamic_pointer_cast<const ForStmt>(stmt)) {
        walk(FlattenBody(for_stmt->body_));
      } else if (auto if_stmt = std::dynamic_pointer_cast<const IfStmt>(stmt)) {
        walk(FlattenBody(if_stmt->then_body_));
        if (if_stmt->else_body_.has_value()) walk(FlattenBody(if_stmt->else_body_.value()));
      } else if (auto while_stmt = std::dynamic_pointer_cast<const WhileStmt>(stmt)) {
        walk(FlattenBody(while_stmt->body_));
      }
    }
  };
  walk(stmts);
}

// True iff `stmt` binds `var = tile.get_subblock_idx()`. The auto pl.split path
// (LowerAutoVectorSplit) injects this binding at the top of the mixed body BEFORE
// ExpandMixedKernel, so it surfaces as the first AIV-lane statement here. The
// standalone split_aiv path (SplitVectorKernel) injects the identical binding at
// the very top of the AIV body AFTER the pipe setup already exists — i.e. ABOVE
// it. To keep the two paths byte-identical we must hoist this binding above the
// prepended pipe setup here too (see PrependPipeSetupKeepingSubblockIdx).
bool IsGetSubblockIdxBinding(const StmtPtr& stmt) {
  auto assign = std::dynamic_pointer_cast<const AssignStmt>(stmt);
  if (!assign) return false;
  auto call = std::dynamic_pointer_cast<const Call>(assign->value_);
  return IsOp(call, "tile.get_subblock_idx");
}

// Like PrependPipeSetup, but if `body` begins with a get_subblock_idx binding the
// pipe setup is inserted directly AFTER it, so the subblock-index binding stays at
// the absolute top of the lane body. This matches the standalone split_aiv
// (SplitVectorKernel) placement exactly, keeping both paths' .pto byte-identical.
std::vector<StmtPtr> PrependPipeSetupKeepingSubblockIdx(const std::vector<StmtPtr>& prologue,
                                                        const std::vector<StmtPtr>& body) {
  if (prologue.empty() || body.empty() || !IsGetSubblockIdxBinding(body.front())) {
    return PrependPipeSetup(prologue, body);
  }
  std::vector<StmtPtr> result;
  result.reserve(prologue.size() + body.size());
  result.push_back(body.front());
  result.insert(result.end(), prologue.begin(), prologue.end());
  result.insert(result.end(), body.begin() + 1, body.end());
  return result;
}

// ============================================================================
// Recursive Affinity Analysis
// ============================================================================

using TpopDefs = std::unordered_map<const Var*, CallPtr>;

/// Collect tpop (tile.tpop_from_aiv / tile.tpop_from_aic) result Vars and their defining Calls.
/// Used to avoid misclassifying tile.move from a tpop result as a cross-core boundary —
/// the data already crossed via the tpop, so the move is internal to the consuming core.
TpopDefs CollectTpopDefs(const std::vector<StmtPtr>& stmts) {
  TpopDefs result;
  std::function<void(const std::vector<StmtPtr>&)> walk = [&](const std::vector<StmtPtr>& ss) {
    for (const auto& stmt : ss) {
      if (auto assign = std::dynamic_pointer_cast<const AssignStmt>(stmt)) {
        if (auto call = std::dynamic_pointer_cast<const Call>(assign->value_)) {
          // Treat explicit split-reshape results like tpop results: a follow-on
          // tile.move that places an aic_gather result for the cube (Mat -> Left)
          // must NOT be re-detected as a second cross-core boundary — the data
          // already crosses via the gather's own tpush/tpop, so the move is just
          // internal cube placement on the consuming lane.
          if (op_predicates::IsTPop(call) || IsSplitReshapeOp(call)) {
            result[assign->var_.get()] = call;
          }
        }
      }
      if (auto for_stmt = std::dynamic_pointer_cast<const ForStmt>(stmt)) {
        walk(FlattenBody(for_stmt->body_));
      } else if (auto if_stmt = std::dynamic_pointer_cast<const IfStmt>(stmt)) {
        walk(FlattenBody(if_stmt->then_body_));
        if (if_stmt->else_body_.has_value()) {
          walk(FlattenBody(if_stmt->else_body_.value()));
        }
      } else if (auto while_stmt = std::dynamic_pointer_cast<const WhileStmt>(stmt)) {
        walk(FlattenBody(while_stmt->body_));
      }
    }
  };
  walk(stmts);
  return result;
}

// Forward declare
CoreAffinity AnalyzeStmtAffinity(const StmtPtr& stmt, std::unordered_map<const Stmt*, CoreAffinity>& stmt_map,
                                 std::unordered_map<const Var*, CoreAffinity>& var_affinity,
                                 const TpopDefs& tpop_defs, const AivPlacement& placement,
                                 std::unordered_map<const Var*, ExprPtr>* simt_gm_aliases);

CoreAffinity AnalyzeStmtsAffinity(const std::vector<StmtPtr>& stmts,
                                  std::unordered_map<const Stmt*, CoreAffinity>& stmt_map,
                                  std::unordered_map<const Var*, CoreAffinity>& var_affinity,
                                  const TpopDefs& tpop_defs = {}, const AivPlacement& placement = {},
                                  std::unordered_map<const Var*, ExprPtr>* simt_gm_aliases = nullptr) {
  CoreAffinity combined = CoreAffinity::SHARED;
  for (const auto& stmt : stmts) {
    combined = CombineAffinity(
        combined, AnalyzeStmtAffinity(stmt, stmt_map, var_affinity, tpop_defs, placement, simt_gm_aliases));
  }
  return combined;
}

CoreAffinity AnalyzeStmtAffinity(const StmtPtr& stmt, std::unordered_map<const Stmt*, CoreAffinity>& stmt_map,
                                 std::unordered_map<const Var*, CoreAffinity>& var_affinity,
                                 const TpopDefs& tpop_defs, const AivPlacement& placement,
                                 std::unordered_map<const Var*, ExprPtr>* simt_gm_aliases) {
  CoreAffinity result = CoreAffinity::SHARED;

  if (auto assign = std::dynamic_pointer_cast<const AssignStmt>(stmt)) {
    auto call = std::dynamic_pointer_cast<const Call>(assign->value_);
    if (call) {
      result = ClassifyPlacedCall(call, placement);
      // tile.move from a tpop result is not a cross-core boundary: the data already
      // arrived via tpop, so the move is just internal data placement on the consuming
      // core. ClassifyCallAffinity returns MIXED for *any* C/V-crossing tile.move,
      // which for a leaf call can only be a boundary move; downgrade to the consuming
      // core's affinity when the source is a tpop result.
      if (result == CoreAffinity::MIXED && !call->args_.empty()) {
        if (auto src_var = std::dynamic_pointer_cast<const Var>(call->args_[0])) {
          if (tpop_defs.count(src_var.get()) > 0) {
            for (const auto& [key, value] : call->kwargs_) {
              if (key == "target_memory") {
                auto target = AnyCast<MemorySpace>(value, "target_memory");
                result = core_affinity::IsCubeMemorySpace(target) ? CoreAffinity::CUBE : CoreAffinity::VECTOR;
                break;
              }
            }
          }
        }
      }
    }
    var_affinity[assign->var_.get()] = result;
  } else if (auto eval = std::dynamic_pointer_cast<const EvalStmt>(stmt)) {
    auto call = std::dynamic_pointer_cast<const Call>(eval->expr_);
    if (call) result = ClassifyPlacedCall(call, placement);
  } else if (auto launch = As<SimtLaunchStmt>(stmt)) {
    result = CoreAffinity::VECTOR;
    for (size_t i = 0; i < launch->results_.size(); ++i) {
      const auto& output = launch->results_[i];
      var_affinity[output.get()] = CoreAffinity::VECTOR;
      if (simt_gm_aliases && As<TensorType>(output->GetType())) {
        // During an actual split, retain the handle-producing control flow on
        // AIC as well. The launch executes only on AIV; AIC borrows its original
        // GM argument, including any view metadata. The initial mixed-kernel
        // detection omits this map so aliases alone never create cube work.
        simt_gm_aliases->emplace(output.get(), launch->args_[launch->result_param_indices_[i]]);
        result = CoreAffinity::MIXED;
      }
    }
  } else if (auto for_stmt = std::dynamic_pointer_cast<const ForStmt>(stmt)) {
    result = AnalyzeStmtsAffinity(FlattenBody(for_stmt->body_), stmt_map, var_affinity, tpop_defs, placement,
                                  simt_gm_aliases);
  } else if (auto if_stmt = std::dynamic_pointer_cast<const IfStmt>(stmt)) {
    result = AnalyzeStmtsAffinity(FlattenBody(if_stmt->then_body_), stmt_map, var_affinity, tpop_defs,
                                  placement, simt_gm_aliases);
    const auto& else_body = if_stmt->else_body_;
    if (else_body.has_value()) {
      result = CombineAffinity(result, AnalyzeStmtsAffinity(FlattenBody(*else_body), stmt_map, var_affinity,
                                                            tpop_defs, placement, simt_gm_aliases));
    }
  } else if (auto while_stmt = std::dynamic_pointer_cast<const WhileStmt>(stmt)) {
    result = AnalyzeStmtsAffinity(FlattenBody(while_stmt->body_), stmt_map, var_affinity, tpop_defs,
                                  placement, simt_gm_aliases);
  } else if (auto reg = As<RegScopeStmt>(stmt)) {
    // A register boundary is indivisible and always belongs to AIV. Treating
    // an unknown scope as SHARED would replicate its stores onto AIC as well.
    auto body_affinity = AnalyzeStmtsAffinity(FlattenBody(reg->body_), stmt_map, var_affinity, tpop_defs,
                                              placement, simt_gm_aliases);
    CHECK_SPAN(body_affinity != CoreAffinity::CUBE && body_affinity != CoreAffinity::MIXED, reg->span_)
        << "RegScope cannot contain AIC or cross-core operations";
    result = CoreAffinity::VECTOR;
  } else if (auto seq = std::dynamic_pointer_cast<const SeqStmts>(stmt)) {
    result = AnalyzeStmtsAffinity(seq->stmts_, stmt_map, var_affinity, tpop_defs, placement, simt_gm_aliases);
  }

  stmt_map[stmt.get()] = result;
  return result;
}

// ============================================================================
// CV Boundary Move Collection
// ============================================================================

/// Collect all CV boundary tile.move statements recursively.
/// Also looks up whether the source tile is defined by a tpop call, so that kwargs
/// (e.g., split) can be propagated to the replacement tpop.
void CollectCVBoundaryMoves(const std::vector<StmtPtr>& stmts,
                            std::map<const Stmt*, CVBoundaryMove>& boundary_moves,
                            const TpopDefs& tpop_defs) {
  for (const auto& stmt : stmts) {
    if (auto assign = std::dynamic_pointer_cast<const AssignStmt>(stmt)) {
      auto call = std::dynamic_pointer_cast<const Call>(assign->value_);
      // Explicit split-reshape ops are op-driven boundaries. The direction is
      // authoritative by op name (both sides keep the input memory), the
      // half/full shape lives in the op result type, and the split axis is
      // stamped onto the generated tpush/tpop.
      if (const std::string* reshape_name = GetSplitReshapeOpName(call)) {
        INTERNAL_CHECK_SPAN(call->args_.size() == 1, call->span_)
            << "Internal error: " << *reshape_name << " must carry exactly one tile argument, got "
            << call->args_.size();
        boundary_moves[stmt.get()] = CVBoundaryMove{SplitReshapeDirection(*reshape_name),
                                                    assign->var_,
                                                    call->args_[0],
                                                    call->GetType(),
                                                    /*op_driven=*/true,
                                                    call->GetKwarg<int>("split", 0),
                                                    call->GetKwarg<int>("lane_stride", 0)};
      } else if (call) {
        auto dir = ClassifyMoveDirection(call);
        if (dir != CVDirection::NONE) {
          INTERNAL_CHECK_SPAN(!call->args_.empty(), call->span_)
              << "Internal error: tile.move must have at least one argument";
          // tile.move whose source comes from a tpop is not a genuine cross-core
          // boundary — the data already crossed via the tpop; this move is just
          // internal data placement on the consuming core. Skip recording so
          // BuildCoreBody's boundary-membership check treats it as a plain move.
          if (auto source_var = std::dynamic_pointer_cast<const Var>(call->args_[0])) {
            if (tpop_defs.count(source_var.get()) > 0) continue;
          }
          boundary_moves[stmt.get()] = CVBoundaryMove{dir, assign->var_, call->args_[0], call->GetType()};
        }
      }
    }

    // Recurse into compound statements
    if (auto for_stmt = std::dynamic_pointer_cast<const ForStmt>(stmt)) {
      CollectCVBoundaryMoves(FlattenBody(for_stmt->body_), boundary_moves, tpop_defs);
    } else if (auto if_stmt = std::dynamic_pointer_cast<const IfStmt>(stmt)) {
      CollectCVBoundaryMoves(FlattenBody(if_stmt->then_body_), boundary_moves, tpop_defs);
      const auto& else_body = if_stmt->else_body_;
      if (else_body.has_value()) {
        CollectCVBoundaryMoves(FlattenBody(*else_body), boundary_moves, tpop_defs);
      }
    } else if (auto while_stmt = std::dynamic_pointer_cast<const WhileStmt>(stmt)) {
      CollectCVBoundaryMoves(FlattenBody(while_stmt->body_), boundary_moves, tpop_defs);
    }
  }
}

/// The lane a boundary op's RESULT is bound on: its CONSUMING lane, which is
/// where `BuildCoreBody` emits the tpop. The producing lane only ever sees a
/// tpush, and a tpush binds nothing — so a boundary result exists on exactly
/// one lane, not both.
std::optional<CoreAffinity> BoundaryResultLane(const CallPtr& call) {
  if (IsOp(call, "tile.aiv_shard")) return CoreAffinity::VECTOR;
  if (IsOp(call, "tile.aic_gather")) return CoreAffinity::CUBE;
  // A C/V-crossing tile.move lands in its target memory, on that memory's lane.
  switch (ClassifyMoveDirection(call)) {
    case CVDirection::CUBE_TO_VECTOR:
      return CoreAffinity::VECTOR;
    case CVDirection::VECTOR_TO_CUBE:
      return CoreAffinity::CUBE;
    case CVDirection::NONE:
      break;
  }
  return std::nullopt;
}

/// The single lane `operand` is bound on, or nullopt when every lane holds a
/// definition (so no push can dangle) or the lane cannot be resolved.
/// `producer_call` receives the defining call when there is one, for the
/// diagnostic.
std::optional<CoreAffinity> OperandDefiningLane(
    const ExprPtr& operand, const std::unordered_map<const Var*, CoreAffinity>& var_affinity,
    const std::unordered_map<const Var*, StmtPtr>& def_map, const AivPlacement& placement,
    CallPtr* producer_call) {
  // An operand written inline rather than bound to a name — `aiv_shard(full(...))`
  // — has no defining statement to filter out of a lane, so nothing dangles; it is
  // instead EMITTED inside the tpush, asking the pushing lane to run the op itself
  // (a UB write on a core with no UB). Same defect, different shape, so classify
  // the call directly. Only a definite single-lane answer is actionable: MIXED
  // (a nested crossing) and SHARED have no one producing lane here.
  if (auto call = transform_utils::AsCallOrSubmitView(operand)) {
    *producer_call = call;
    const CoreAffinity affinity = ClassifyPlacedCall(call, placement);
    if (affinity == CoreAffinity::CUBE || affinity == CoreAffinity::VECTOR) return affinity;
    return std::nullopt;
  }

  auto var = AsVarLike(operand);
  if (!var) return std::nullopt;
  // No entry means no defining AssignStmt in this body — a parameter, a free
  // variable, or a loop-carried IterArg the ForStmt binds. None of those is
  // filtered out of a lane, so the push has a definition either way.
  auto aff_it = var_affinity.find(var.get());
  if (aff_it == var_affinity.end()) return std::nullopt;
  if (auto def_it = def_map.find(var.get()); def_it != def_map.end()) {
    if (auto assign = As<AssignStmt>(def_it->second)) {
      *producer_call = transform_utils::AsCallOrSubmitView(assign->value_);
    }
  }
  switch (aff_it->second) {
    case CoreAffinity::CUBE:
    case CoreAffinity::VECTOR:
      return aff_it->second;
    case CoreAffinity::MIXED:
      // The producer IS a crossing, so it binds a result on its consuming lane
      // only — chaining another boundary onto it in the SAME direction leaves
      // the second push without a definition. The inverse chain (shard then
      // gather) is fine and resolves to the lane that does hold it.
      return *producer_call ? BoundaryResultLane(*producer_call) : std::nullopt;
    case CoreAffinity::SHARED:
      return std::nullopt;  // duplicated onto both lanes
  }
  return std::nullopt;
}

/// Reject an op-driven boundary whose operand is bound on the lane that
/// consumes it, instead of the lane that pushes it.
///
/// `SplitReshapeDirection` names the pushing lane from the op name alone, while
/// the statement partition keeps every producer on the lane its own affinity
/// names. The two agree for a genuine crossing and disagree exactly when the
/// operand is bound on the far side: `BuildCoreBody` then emits the tpush on a
/// lane whose body never defines the value (the producer is filtered out by the
/// `affinity == skip_affinity` arm), and the dangling reference reaches PTO
/// codegen as `no MLIR mapping for MemRef base` — pointing at an orphan
/// `Mem.Vec` allocation in a cube kernel, nine passes from the source line that
/// caused it.
///
/// Rejected rather than lowered: `pl.aiv_shard` MEANS "cross the AIC/AIV
/// boundary", so a value the consuming lane already holds has no crossing to
/// name. The AivSplitValid verifier's boundary memory contract (check (d))
/// refuses the same authoring error one level up, with the `pl.split_aiv`
/// region still in scope; this is the pass establishing that invariant itself,
/// so a build with verification disabled fails here with the user's span rather
/// than in codegen.
///
/// Walks in program order and reports the first violation, so a body with
/// several mis-routed boundaries names the same op on every run — and the one
/// the author should fix first. Iterating `boundary_moves` instead would visit
/// them in statement-POINTER order; ordering by span does not repair that,
/// because hand-built IR shares one `Span::unknown()` across every statement.
void CheckOpDrivenBoundaryOperands(const std::vector<StmtPtr>& stmts,
                                   const std::map<const Stmt*, CVBoundaryMove>& boundary_moves,
                                   const std::unordered_map<const Var*, CoreAffinity>& var_affinity,
                                   const std::unordered_map<const Var*, StmtPtr>& def_map,
                                   const AivPlacement& placement) {
  for (const auto& stmt : stmts) {
    if (auto bm_it = boundary_moves.find(stmt.get()); bm_it != boundary_moves.end()) {
      const auto& bm = bm_it->second;
      if (bm.op_driven) {
        CallPtr producer_call;
        auto lane = OperandDefiningLane(bm.source_tile, var_affinity, def_map, placement, &producer_call);
        const bool cube_to_vector = (bm.direction == CVDirection::CUBE_TO_VECTOR);
        const CoreAffinity pushing = cube_to_vector ? CoreAffinity::CUBE : CoreAffinity::VECTOR;
        if (lane.has_value() && *lane != pushing) {
          auto source_var = AsVarLike(bm.source_tile);
          const std::string operand_name = source_var ? "'" + source_var->name_hint_ + "'" : "(inline)";
          std::string producer_op;
          if (auto op = As<Op>(producer_call ? producer_call->op_ : nullptr)) {
            producer_op = " by '" + op->name_ + "'";
          }
          const char* op_name = cube_to_vector ? "tile.aiv_shard" : "tile.aic_gather";
          const char* producer_lane = (*lane == CoreAffinity::CUBE) ? "CUBE" : "VECTOR";
          const char* pushing_lane = cube_to_vector ? "CUBE" : "VECTOR";
          // Backstop only. An AUTHORED boundary op on the wrong lane is reported
          // by the AivSplitValid verifier's check (m), twelve passes earlier and
          // with the author's own pl.* spelling. Reaching here means either that
          // verification was disabled, or that THIS compiler produced the bad
          // pairing when it rewrote a tile.move into a boundary op — a pass bug
          // either way, so the message is technical and carries no fix advice.
          INTERNAL_CHECK_SPAN(false, stmt->span_)
              << "Internal error: '" << op_name << "' operand " << operand_name << " is defined on the "
              << producer_lane << " lane" << producer_op << ", but that op pushes from the " << pushing_lane
              << " lane, which never defines it";
        }
      }
    }

    if (auto for_stmt = As<ForStmt>(stmt)) {
      CheckOpDrivenBoundaryOperands(FlattenBody(for_stmt->body_), boundary_moves, var_affinity, def_map,
                                    placement);
    } else if (auto if_stmt = As<IfStmt>(stmt)) {
      CheckOpDrivenBoundaryOperands(FlattenBody(if_stmt->then_body_), boundary_moves, var_affinity, def_map,
                                    placement);
      if (if_stmt->else_body_.has_value()) {
        CheckOpDrivenBoundaryOperands(FlattenBody(*if_stmt->else_body_), boundary_moves, var_affinity,
                                      def_map, placement);
      }
    } else if (auto while_stmt = As<WhileStmt>(stmt)) {
      CheckOpDrivenBoundaryOperands(FlattenBody(while_stmt->body_), boundary_moves, var_affinity, def_map,
                                    placement);
    } else if (auto seq = As<SeqStmts>(stmt)) {
      CheckOpDrivenBoundaryOperands(seq->stmts_, boundary_moves, var_affinity, def_map, placement);
    }
  }
}

// ============================================================================
// TPUSH / TPOP creation helpers
// ============================================================================

std::vector<std::pair<std::string, std::any>> MakeSplitKwargs(int split = 0, int lane_stride = 0) {
  std::vector<std::pair<std::string, std::any>> kwargs{{"split", std::any(split)}};
  // Carry an explicit stride when balancing a ragged boundary or preserving
  // the box partition during A5 codegen. Torch uses it to split the same bands.
  if (lane_stride > 0) {
    kwargs.emplace_back("lane_stride", std::any(lane_stride));
  }
  return kwargs;
}

/// The pto-isa split code for an op-driven boundary's tpush / tpop pair.
///
/// ``CVBoundaryMove::split`` is the authored MODE (see cross_core.cpp); the code
/// additionally encodes how the two lanes' runtime extents relate, which only
/// the FULL-width tile can tell us: the shard's operand (Cube -> Vector) or the
/// gather's result (Vector -> Cube). Both sides of the pipe run this on the same
/// inputs, so the AIC and AIV bodies always agree on the code.
int BoundaryTransportSplitCode(const CVBoundaryMove& bm, const Span& span) {
  const SplitMode mode = SplitModeFromSplitCode(bm.split);
  if (mode == SplitMode::None) return kSplitNone;
  const int split_dim = split_axis::SplitDimension(mode);
  if (bm.direction == CVDirection::CUBE_TO_VECTOR) {
    // `lane_stride` is what LowerAutoVectorSplit actually partitioned by: absent
    // (0) for the default box partition, the balanced stride when it rebalanced
    // a ragged boundary across the lanes.
    ExprPtr lane_stride =
        bm.lane_stride > 0 ? std::make_shared<ConstInt>(bm.lane_stride, DataType::INDEX, span) : nullptr;
    return split_axis::ShardSplitCode(mode, bm.source_tile->GetType(), split_dim, lane_stride,
                                      "tile.aiv_shard", span);
  }
  return split_axis::GatherSplitCode(mode, bm.result_type, split_dim, "tile.aic_gather", span);
}

CallPtr CreateTpush(const std::string& op_name, const ExprPtr& tile, const Span& span, int split = 0,
                    int lane_stride = 0) {
  // The generated TPOP and AIV offsets already use the authored shard's bands.
  if (op_name == "tile.tpush_to_aiv" && split == kSplitUpDown && lane_stride == 0 &&
      PassContext::CurrentBackend()
          ->RequireExtension<backend::AscendCrossCoreSpec>()
          .splits_cube_to_vector_transport_in_hardware) {
    lane_stride = cross_core_pipe::GetA5C2VRowTailBoxStride(tile->GetType()).value_or(0);
  }
  return OpRegistry::GetInstance().Create(op_name, {tile}, MakeSplitKwargs(split, lane_stride), span);
}

CallPtr CreateTpop(const std::string& op_name, const TypePtr& result_type, const Span& span,
                   const std::vector<std::pair<std::string, std::any>>& kwargs = {}) {
  auto op = OpRegistry::GetInstance().GetOp(op_name);
  auto effective_kwargs = kwargs.empty() ? MakeSplitKwargs() : kwargs;
  return std::make_shared<Call>(op, std::vector<ExprPtr>{}, std::move(effective_kwargs), result_type, span);
}

CallPtr CreateMove(const ExprPtr& tile, MemorySpace target_memory, const TypePtr& result_type,
                   const Span& span) {
  auto op = OpRegistry::GetInstance().GetOp("tile.move");

  std::vector<std::pair<std::string, std::any>> kwargs{{"target_memory", std::any(target_memory)}};
  if (auto tt = std::dynamic_pointer_cast<const TileType>(result_type); tt) {
    const TileView eff = tile_view_semantics::GetEffectiveTileView(*tt);
    kwargs.emplace_back("blayout", std::any(eff.blayout));
    kwargs.emplace_back("slayout", std::any(eff.slayout));
  }
  return std::make_shared<Call>(op, std::vector<ExprPtr>{tile}, std::move(kwargs), result_type, span);
}

using tile_view_semantics::IsMxScaleView;

// Route every FP8E8M0 scale-view V2C boundary through the dedicated MX carrier
// planner. It handles both matching layouts and real producer-to-consumer
// layout conversion before constructing the physical row/row carrier.
bool IsMxScaleBoundary(const CVBoundaryMove& boundary) {
  if (boundary.direction != CVDirection::VECTOR_TO_CUBE) return false;
  auto source_type = As<TileType>(boundary.source_tile->GetType());
  auto dest_type = As<TileType>(boundary.dest_var->GetType());
  if (!source_type || !dest_type || !IsMxScaleView(*source_type) || !IsMxScaleView(*dest_type) ||
      (source_type->memory_space_.has_value() && source_type->memory_space_ != MemorySpace::Vec) ||
      dest_type->memory_space_ != MemorySpace::Mat) {
    return false;
  }
  return true;
}

MemorySpace GetBoundaryTpopMemory(CoreSide side) {
  return (side == CoreSide::AIC) ? MemorySpace::Mat : MemorySpace::Vec;
}

// ============================================================================
// Hand-written cross-core pipe: V->C push layout adaptation
// ============================================================================

struct MxV2CContract {
  std::shared_ptr<const TileType> consumer_type;
  int pipe_id = 0;
  int split = 0;
  int slot_size = 0;
};

using MxV2CContracts = std::unordered_map<const Call*, MxV2CContract>;

struct PipeFunctionFacts {
  FunctionPtr function;
  std::unordered_map<const Var*, CallPtr> definitions;
  std::vector<CallPtr> initializes;
  std::vector<CallPtr> v2c_pushes;
  std::vector<std::pair<CallPtr, std::shared_ptr<const TileType>>> v2c_pops;
};

struct PipePopEndpoint {
  CallPtr call;
  std::shared_ptr<const TileType> type;
};

struct PipeFunctionIndex {
  std::unordered_map<int, std::vector<CallPtr>> v2c_initializes;
  std::unordered_map<int, std::vector<CallPtr>> v2c_pushes;
  std::unordered_map<const Call*, size_t> v2c_push_ordinals;
  std::unordered_map<int, std::vector<PipePopEndpoint>> v2c_pops;
};

class PipeFunctionFactsCollector : public IRVisitor {
 public:
  explicit PipeFunctionFactsCollector(FunctionPtr function) { facts_.function = std::move(function); }

  [[nodiscard]] PipeFunctionFacts Take() { return std::move(facts_); }

 protected:
  void VisitStmt_(const AssignStmtPtr& op) override {
    if (auto call = As<Call>(op->value_)) {
      facts_.definitions[op->var_.get()] = call;
      if (IsOp(call, "tile.tpop_from_aiv")) {
        auto type = As<TileType>(op->var_->GetType());
        INTERNAL_CHECK_SPAN(type, op->span_) << "tile.tpop_from_aiv result must be a TileType";
        facts_.v2c_pops.emplace_back(call, type);
      }
    }
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const EvalStmtPtr& op) override {
    if (auto call = As<Call>(op->expr_)) {
      if (IsOp(call, "system.aic_initialize_pipe") || IsOp(call, "system.aiv_initialize_pipe")) {
        facts_.initializes.push_back(call);
      } else if (IsOp(call, "tile.tpush_to_aic")) {
        facts_.v2c_pushes.push_back(call);
      }
    }
    IRVisitor::VisitStmt_(op);
  }

 private:
  PipeFunctionFacts facts_;
};

bool SameMxTypeContract(const TileType& lhs, const TileType& rhs) {
  const TileView lhs_view = tile_view_semantics::GetEffectiveTileView(lhs);
  const TileView rhs_view = tile_view_semantics::GetEffectiveTileView(rhs);
  return lhs.dtype_ == rhs.dtype_ && tile_view_semantics::ShapeExprListsEquivalent(lhs.shape_, rhs.shape_) &&
         tile_view_semantics::ShapeExprListsEquivalent(lhs_view.valid_shape, rhs_view.valid_shape) &&
         lhs_view == rhs_view;
}

PipeFunctionIndex BuildPipeFunctionIndex(const PipeFunctionFacts& facts) {
  PipeFunctionIndex index;
  for (const auto& call : facts.initializes) {
    if ((call->GetKwarg<int>("dir_mask", 0) & core_affinity::kDirMaskV2C) == 0) continue;
    index.v2c_initializes[call->GetKwarg<int>("id", 0)].push_back(call);
  }
  for (const auto& call : facts.v2c_pushes) {
    auto& pushes = index.v2c_pushes[call->GetKwarg<int>("id", 0)];
    index.v2c_push_ordinals.emplace(call.get(), pushes.size());
    pushes.push_back(call);
  }
  for (const auto& [call, type] : facts.v2c_pops) {
    index.v2c_pops[call->GetKwarg<int>("id", 0)].push_back(PipePopEndpoint{call, type});
  }
  return index;
}

const CallPtr& GetUniqueV2CInitialize(const PipeFunctionIndex& index, int pipe_id, const Span& span,
                                      const std::string& side) {
  auto it = index.v2c_initializes.find(pipe_id);
  CHECK_SPAN(it != index.v2c_initializes.end(), span)
      << "MX V2C pipe id " << pipe_id << " has no matching " << side << " initialize_pipe call";
  CHECK_SPAN(it->second.size() == 1, span)
      << "MX V2C pipe id " << pipe_id << " has ambiguous " << side << " initialize_pipe calls";
  const auto& match = it->second.front();
  CHECK_SPAN(match->args_.size() == 2, span)
      << "MX V2C " << side << " initialize_pipe must carry c2v and v2c buffer arguments";
  return match;
}

CallPtr ResolveBufferDefinition(const PipeFunctionFacts& facts, const ExprPtr& buffer, const Span& span,
                                const std::string& expected_op) {
  auto var = AsVarLike(buffer);
  CHECK_SPAN(var, span) << "MX V2C initialize_pipe requires an SSA v2c buffer";
  auto it = facts.definitions.find(var.get());
  CHECK_SPAN(it != facts.definitions.end() && IsOp(it->second, expected_op), span)
      << "MX V2C initialize_pipe v2c buffer must come from " << expected_op;
  return it->second;
}

MxV2CContracts BuildMxV2CContracts(const std::vector<FunctionPtr>& functions) {
  std::vector<PipeFunctionFacts> all_facts;
  std::vector<PipeFunctionIndex> all_indexes;
  std::unordered_map<std::string, size_t> function_index;
  bool has_mx_push = false;
  for (const auto& function : functions) {
    PipeFunctionFactsCollector collector(function);
    collector.VisitStmt(function->body_);
    auto facts = collector.Take();
    for (const auto& push : facts.v2c_pushes) {
      if (!push->args_.empty()) {
        auto source_type = As<TileType>(push->args_[0]->GetType());
        has_mx_push = has_mx_push || (source_type && IsMxScaleView(*source_type));
      }
    }
    CHECK(function_index.emplace(function->name_, all_facts.size()).second)
        << "ExpandMixedKernel found duplicate function name while pairing MX V2C pipes: " << function->name_;
    all_facts.push_back(std::move(facts));
  }
  all_indexes.reserve(all_facts.size());
  for (const auto& facts : all_facts) {
    all_indexes.push_back(BuildPipeFunctionIndex(facts));
  }

  MxV2CContracts contracts;
  if (!has_mx_push || !PassContext::CurrentBackend()
                           ->RequireExtension<backend::AscendCrossCoreSpec>()
                           .requires_vto_c_fractal_adapt) {
    return contracts;
  }

  for (size_t producer_index = 0; producer_index < all_facts.size(); ++producer_index) {
    const auto& producer = all_facts[producer_index];
    const auto& producer_pipe_index = all_indexes[producer_index];
    if (producer.function->func_type_ != FunctionType::AIV) continue;
    for (const auto& push : producer.v2c_pushes) {
      if (push->args_.empty()) continue;
      auto source_type = As<TileType>(push->args_[0]->GetType());
      if (!source_type || !IsMxScaleView(*source_type)) continue;

      const int pipe_id = push->GetKwarg<int>("id", 0);
      const int split = push->GetKwarg<int>("split", 0);
      CHECK_SPAN(IsValidSplitCode(split), push->span_)
          << "MX V2C pipe id " << pipe_id << " has invalid tpush split code " << split;
      const auto& producer_init = GetUniqueV2CInitialize(producer_pipe_index, pipe_id, push->span_, "AIV");
      const int producer_slot_size = producer_init->GetKwarg<int>("slot_size", -1);
      CHECK_SPAN(producer_slot_size > 0, push->span_)
          << "MX V2C pipe id " << pipe_id << " requires a positive AIV slot_size";
      auto import = ResolveBufferDefinition(producer, producer_init->args_[1], push->span_,
                                            "system.import_peer_buffer");
      const std::string buffer_name = import->GetKwarg<std::string>("name");
      const std::string peer_name = import->GetKwarg<std::string>("peer_func");
      auto peer_it = function_index.find(peer_name);
      CHECK_SPAN(peer_it != function_index.end(), push->span_)
          << "MX V2C pipe id " << pipe_id << " imports buffer '" << buffer_name
          << "' from missing peer function '" << peer_name << "'";
      const auto& consumer = all_facts[peer_it->second];
      const auto& consumer_pipe_index = all_indexes[peer_it->second];
      CHECK_SPAN(consumer.function->func_type_ == FunctionType::AIC, push->span_)
          << "MX V2C pipe id " << pipe_id << " peer function '" << peer_name << "' is not AIC";

      const auto& consumer_init = GetUniqueV2CInitialize(consumer_pipe_index, pipe_id, push->span_, "AIC");
      const int consumer_slot_size = consumer_init->GetKwarg<int>("slot_size", -1);
      CHECK_SPAN(consumer_slot_size == producer_slot_size, push->span_)
          << "MX V2C pipe id " << pipe_id << " has mismatched AIV/AIC slot_size values " << producer_slot_size
          << " and " << consumer_slot_size;
      auto reserve =
          ResolveBufferDefinition(consumer, consumer_init->args_[1], push->span_, "system.reserve_buffer");
      CHECK_SPAN(reserve->GetKwarg<std::string>("name") == buffer_name, push->span_)
          << "MX V2C pipe id " << pipe_id << " imports buffer '" << buffer_name
          << "' but the AIC initializer reserves '" << reserve->GetKwarg<std::string>("name") << "'";

      auto pushes_it = producer_pipe_index.v2c_pushes.find(pipe_id);
      INTERNAL_CHECK_SPAN(pushes_it != producer_pipe_index.v2c_pushes.end(), push->span_)
          << "Internal error: indexed MX V2C push is missing from its pipe group";
      auto ordinal_it = producer_pipe_index.v2c_push_ordinals.find(push.get());
      INTERNAL_CHECK_SPAN(ordinal_it != producer_pipe_index.v2c_push_ordinals.end(), push->span_)
          << "Internal error: indexed MX V2C push has no pipe ordinal";
      const size_t push_ordinal = ordinal_it->second;
      const size_t push_count = pushes_it->second.size();
      auto pops_it = consumer_pipe_index.v2c_pops.find(pipe_id);
      const size_t pop_count = (pops_it == consumer_pipe_index.v2c_pops.end()) ? 0 : pops_it->second.size();
      CHECK_SPAN(pop_count == push_count, push->span_)
          << "MX V2C pipe id " << pipe_id << " has " << push_count << " tpush calls but " << pop_count
          << " tpop calls";
      const auto& [pop, consumer_type] = pops_it->second[push_ordinal];
      const int pop_split = pop->GetKwarg<int>("split", 0);
      CHECK_SPAN(pop_split == split, push->span_)
          << "MX V2C pipe id " << pipe_id << " has mismatched tpush/tpop split codes " << split << " and "
          << pop_split;
      CHECK_SPAN(IsMxScaleView(*consumer_type), push->span_)
          << "MX V2C pipe id " << pipe_id << " pairs an MX push with a non-MX tpop";
      contracts.emplace(push.get(), MxV2CContract{consumer_type, pipe_id, split, producer_slot_size});
    }
  }
  return contracts;
}

using TileDefMap = std::unordered_map<const Var*, CallPtr>;

TileDefMap BuildTileDefMap(const StmtPtr& body) {
  class Collector : public IRVisitor {
   public:
    TileDefMap definitions;

   protected:
    void VisitStmt_(const AssignStmtPtr& op) override {
      if (auto call = As<Call>(op->value_)) definitions[op->var_.get()] = call;
      IRVisitor::VisitStmt_(op);
    }
  } collector;
  collector.VisitStmt(body);
  return std::move(collector.definitions);
}

bool IsFullValid(const TileType& type) {
  return tile_view_semantics::ShapeExprListsEquivalent(
      tile_view_semantics::GetEffectiveTileView(type).valid_shape, type.shape_);
}

bool SameMxLogicalTile(const TileType& lhs, const TileType& rhs) {
  const TileView lhs_view = tile_view_semantics::GetEffectiveTileView(lhs);
  const TileView rhs_view = tile_view_semantics::GetEffectiveTileView(rhs);
  return lhs.dtype_ == rhs.dtype_ && lhs.shape_.size() == 2 && rhs.shape_.size() == 2 &&
         tile_view_semantics::ShapeExprListsEquivalent(lhs.shape_, rhs.shape_) &&
         tile_view_semantics::ShapeExprListsEquivalent(lhs_view.valid_shape, rhs_view.valid_shape);
}

std::shared_ptr<const TileType> RequireMxCallType(const CallPtr& call, const TileType& expected,
                                                  const Span& span, const std::string& op_name) {
  auto actual = As<TileType>(call->GetType());
  CHECK_SPAN(actual && actual->dtype_ == expected.dtype_ &&
                 tile_view_semantics::ShapeExprListsEquivalent(actual->shape_, expected.shape_) &&
                 tile_view_semantics::GetEffectiveTileView(*actual) ==
                     tile_view_semantics::GetEffectiveTileView(expected) &&
                 actual->memory_space_ == MemorySpace::Vec,
             span)
      << op_name << " could not construct the required MX V2C carrier type";
  return actual;
}

bool IsCanonicalMxCarrier(const ExprPtr& source, const TileType& consumer, const TileDefMap& definitions) {
  auto source_type = As<TileType>(source->GetType());
  if (!source_type || !IsFullValid(*source_type)) return false;
  const TileView consumer_view = tile_view_semantics::GetEffectiveTileView(consumer);
  const TileView source_view = tile_view_semantics::GetEffectiveTileView(*source_type);
  if (source_view.blayout != TileLayout::row_major || source_view.slayout != TileLayout::row_major ||
      source_view.fractal != tile_view_semantics::kMXScaleFractal) {
    return false;
  }

  auto unwrap_widening = [&](const ExprPtr& expr) -> std::pair<ExprPtr, bool> {
    auto var = AsVarLike(expr);
    if (!var) return {nullptr, false};
    auto definition = definitions.find(var.get());
    if (definition == definitions.end() || !IsOp(definition->second, "tile.set_validshape")) {
      return {expr, false};
    }
    return {definition->second->args_[0], true};
  };

  ExprPtr logical_expr;
  bool widened_valid_shape = false;
  if (consumer_view.blayout == TileLayout::row_major) {
    std::tie(logical_expr, widened_valid_shape) = unwrap_widening(source);
  } else {
    auto carrier_var = AsVarLike(source);
    if (!carrier_var) return false;
    auto carrier_def = definitions.find(carrier_var.get());
    if (carrier_def == definitions.end() || !IsOp(carrier_def->second, "tile.transpose_view") ||
        carrier_def->second->args_.size() != 1) {
      return false;
    }
    std::tie(logical_expr, widened_valid_shape) = unwrap_widening(carrier_def->second->args_[0]);
  }
  if (!logical_expr) return false;
  auto logical_type = As<TileType>(logical_expr->GetType());
  return logical_type && SameMxTypeContract(*logical_type, consumer) &&
         logical_type->memory_space_ == MemorySpace::Vec && (IsFullValid(consumer) || widened_valid_shape);
}

void ValidateMxCarrierSize(const TileType& carrier_type, const MxV2CContract& contract, const Span& span) {
  const auto carrier_bytes =
      cross_core_pipe::TryGetTileSlotSizeBytes(std::make_shared<TileType>(carrier_type));
  CHECK_SPAN(carrier_bytes.has_value(), span)
      << "MX V2C pipe id " << contract.pipe_id << " requires a static carrier shape";
  CHECK_SPAN(*carrier_bytes > 0 && *carrier_bytes % 32 == 0, span)
      << "MX V2C pipe id " << contract.pipe_id << " carrier size " << *carrier_bytes
      << " bytes is not a positive 32-byte multiple";
  const int64_t slot_bytes = *carrier_bytes * (contract.split == kSplitNone ? 1 : 2);
  CHECK_SPAN(slot_bytes <= contract.slot_size, span)
      << "MX V2C pipe id " << contract.pipe_id << " carrier needs " << slot_bytes
      << " bytes but slot_size is " << contract.slot_size;
}

StmtPtr AdaptMxV2CPush(const EvalStmtPtr& stmt, const CallPtr& push, const MxV2CContract& contract,
                       const TileDefMap& definitions) {
  const ExprPtr& source = push->args_[0];
  auto source_type = As<TileType>(source->GetType());
  auto consumer_type = contract.consumer_type;
  INTERNAL_CHECK_SPAN(source_type && consumer_type, stmt->span_) << "MX V2C contract requires tile types";

  CHECK_SPAN(IsMxScaleView(*source_type) && IsMxScaleView(*consumer_type), stmt->span_)
      << "MX V2C pipe id " << contract.pipe_id << " requires FP8E8M0 fractal-32 scale views";
  CHECK_SPAN(source_type->shape_.size() == 2 && consumer_type->shape_.size() == 2, stmt->span_)
      << "MX V2C pipe id " << contract.pipe_id << " requires rank-2 scale views";
  CHECK_SPAN(
      source_type->memory_space_ == MemorySpace::Vec && consumer_type->memory_space_ == MemorySpace::Mat,
      stmt->span_)
      << "MX V2C pipe id " << contract.pipe_id << " requires a Vec producer and Mat consumer";
  if (contract.split != kSplitNone) {
    // The ND insert copies complete scale boxes contiguously. A row/row
    // carrier can join row bands; col/col logical scales first transpose to
    // that carrier, so their logical column bands use the same physical split.
    CHECK_SPAN(contract.split == kSplitUpDown, stmt->span_)
        << "MX V2C scale gather supports row bands for MX_A_ZZ and column bands for MX_B_NN; "
           "splitting the scale-group axis requires a boxed carrier conversion";
    CHECK_SPAN(IsFullValid(*source_type) && IsFullValid(*consumer_type), stmt->span_)
        << "MX V2C split scale gather requires fully valid per-lane scale boxes";
    const auto box = tile_view_semantics::GetBoxedTileAlignment(*source_type);
    const auto rows = As<ConstInt>(source_type->shape_[0]);
    const auto cols = As<ConstInt>(source_type->shape_[1]);
    CHECK_SPAN(box && rows && cols && rows->value_ % box->rows == 0 && cols->value_ % box->cols == 0,
               stmt->span_)
        << "MX V2C split scale gather requires complete 16x2 (MX_A_ZZ) or 2x16 (MX_B_NN) "
           "per-lane boxes with static shapes";
    auto shape = consumer_type->shape_;
    auto view = tile_view_semantics::GetEffectiveTileView(*consumer_type);
    const size_t axis = view.blayout == TileLayout::row_major ? 0 : 1;
    shape[axis] = split_axis::ComputeHalfDimSize(shape[axis]);
    view.valid_shape = shape;
    consumer_type = std::make_shared<TileType>(std::move(shape), consumer_type->dtype_, std::nullopt,
                                               std::move(view), MemorySpace::Mat);
  }
  if (IsCanonicalMxCarrier(source, *consumer_type, definitions)) {
    ValidateMxCarrierSize(*source_type, contract, stmt->span_);
    return stmt;
  }
  CHECK_SPAN(SameMxLogicalTile(*source_type, *consumer_type), stmt->span_)
      << "MX V2C pipe id " << contract.pipe_id
      << " requires producer and consumer to have identical logical shape and valid_shape";

  const TileView consumer_view = tile_view_semantics::GetEffectiveTileView(*consumer_type);
  TileView target_view = consumer_view;
  auto logical_target = std::make_shared<TileType>(source_type->shape_, source_type->dtype_, std::nullopt,
                                                   target_view, MemorySpace::Vec);
  ExprPtr carrier = source;
  std::vector<StmtPtr> output;
  auto current_type = source_type;
  std::string source_name = "scale";
  if (auto source_var = AsVarLike(source)) source_name = source_var->name_hint_;

  const bool needs_private_carrier = !IsFullValid(*current_type);
  if (tile_view_semantics::GetEffectiveTileView(*current_type) != target_view || needs_private_carrier) {
    // set_validshape mutates an alloc-backed PTO tile handle and cannot operate
    // on a slice/reshape view. Materialize a private carrier before widening so
    // partial source views remain legal and the full transport extent cannot
    // leak through an alias into later logical uses of the source tile.
    auto move = OpRegistry::GetInstance().Create("tile.move", {carrier},
                                                 {{"target_memory", std::any(MemorySpace::Vec)},
                                                  {"blayout", std::any(target_view.blayout)},
                                                  {"slayout", std::any(target_view.slayout)}},
                                                 stmt->span_);
    current_type = RequireMxCallType(move, *logical_target, stmt->span_, "tile.move");
    auto moved = std::make_shared<Var>(source_name + "_mx_layout", current_type, stmt->span_);
    output.push_back(std::make_shared<AssignStmt>(moved, move, stmt->span_));
    carrier = moved;
  }

  if (!IsFullValid(*current_type)) {
    auto full = OpRegistry::GetInstance().Create(
        "tile.set_validshape", {carrier, current_type->shape_[0], current_type->shape_[1]}, {}, stmt->span_);
    auto full_type = As<TileType>(full->GetType());
    CHECK_SPAN(full_type && IsFullValid(*full_type), stmt->span_)
        << "tile.set_validshape could not construct a full-box MX V2C carrier";
    auto full_var = std::make_shared<Var>(source_name + "_mx_full", full_type, stmt->span_);
    output.push_back(std::make_shared<AssignStmt>(full_var, full, stmt->span_));
    carrier = full_var;
    current_type = full_type;
  }

  if (consumer_view.blayout == TileLayout::col_major) {
    auto transpose = OpRegistry::GetInstance().Create("tile.transpose_view", {carrier}, {}, stmt->span_);
    auto transpose_type = As<TileType>(transpose->GetType());
    CHECK_SPAN(transpose_type, stmt->span_) << "tile.transpose_view must produce an MX tile";
    const TileView transpose_view = tile_view_semantics::GetEffectiveTileView(*transpose_type);
    CHECK_SPAN(transpose_type->shape_.size() == 2 && transpose_view.blayout == TileLayout::row_major &&
                   transpose_view.slayout == TileLayout::row_major && IsMxScaleView(*transpose_type),
               stmt->span_)
        << "tile.transpose_view could not construct the row/row MX V2C carrier";
    auto transposed = std::make_shared<Var>(source_name + "_mx_nd", transpose_type, stmt->span_);
    output.push_back(std::make_shared<AssignStmt>(transposed, transpose, stmt->span_));
    carrier = transposed;
    current_type = transpose_type;
  }

  ValidateMxCarrierSize(*current_type, contract, stmt->span_);

  auto adapted_args = push->args_;
  adapted_args[0] = carrier;
  auto adapted_push = std::make_shared<Call>(push->op_, adapted_args, push->kwargs_, push->attrs_,
                                             push->GetType(), push->span_);
  output.push_back(std::make_shared<EvalStmt>(adapted_push, stmt->span_));
  return SeqStmts::Flatten(std::move(output), stmt->span_);
}

/// Give a hand-written `pl.tpush_to_aic` the same fractal adapter the compiler
/// inserts for the pipes it builds itself.
///
/// The boundary-move path below adapts every V->C push on a backend whose
/// cross-core boundary carries fractal layout (AscendCrossCoreSpec::requires_vto_c_fractal_adapt).
/// A hand-written pipe -- pl.reserve_buffer + pl.{aic,aiv}_initialize_pipe +
/// pl.tpush_to_aic, authored directly in an AIV
/// function -- never reaches it, because this pass expands InCore functions and
/// passes every other function through untouched. On Ascend950 that shipped a
/// bare ND tile into a FIFO the cube reads as fractal, so every element of the
/// popped tile landed somewhere else: tests/st/runtime/cross_core
/// test_multiple_pipes_nosplit returns 256/256 wrong values on board while
/// passing on a5sim (which does not model the on-chip FIFO layout) and on
/// Ascend910 (which needs no adapter: push/pop goes ub -> gm -> mat and takes
/// ND directly).
///
class AdaptManualVtoCPush : public IRMutator {
 public:
  AdaptManualVtoCPush(const MxV2CContracts& mx_contracts, TileDefMap definitions)
      : mx_contracts_(mx_contracts), definitions_(std::move(definitions)) {}

 protected:
  StmtPtr VisitStmt_(const EvalStmtPtr& op) override {
    auto call = As<Call>(op->expr_);
    if (!call || !IsOp(call, "tile.tpush_to_aic") || call->args_.empty()) {
      return IRMutator::VisitStmt_(op);
    }
    const ExprPtr& source = call->args_[0];
    auto src_type = As<TileType>(source->GetType());
    INTERNAL_CHECK_SPAN(src_type, op->span_) << "Internal error: tile.tpush_to_aic source must be a TileType";

    // Backend gate lives here, not around the caller's loop: a program with no
    // hand-written push must not require a configured backend to walk this phase.
    const auto& cross_core = PassContext::CurrentBackend()->RequireExtension<backend::AscendCrossCoreSpec>();
    if (!cross_core.requires_vto_c_fractal_adapt) {
      CHECK_SPAN(src_type->dtype_ != DataType::FP8E8M0, op->span_)
          << "Hand-written tile.tpush_to_aic does not support FP8E8M0 MX-scale tiles on this backend";
      return IRMutator::VisitStmt_(op);
    }
    CHECK_SPAN(src_type->dtype_ != DataType::FP8E8M0 || IsMxScaleView(*src_type), op->span_)
        << "FP8E8M0 V2C transport requires a rank-2 row/row or col/col fractal-32 MX scale view";
    if (IsMxScaleView(*src_type)) {
      auto contract = mx_contracts_.find(call.get());
      CHECK_SPAN(contract != mx_contracts_.end(), op->span_)
          << "MX V2C tpush has no unique direction/id consumer contract";
      return AdaptMxV2CPush(op, call, contract->second, definitions_);
    }
    const TileView src_view = tile_view_semantics::GetEffectiveTileView(*src_type);
    const TileView fractal_view =
        backend::BuildAscendCrossCoreTransferView(cross_core, GetBoundaryTpopMemory(CoreSide::AIC), src_view);
    // Already in the boundary layout: either a second run of this pass, or an
    // author who staged the move by hand. Either way there is nothing to add.
    if (fractal_view.blayout == src_view.blayout && fractal_view.slayout == src_view.slayout) {
      return IRMutator::VisitStmt_(op);
    }

    auto adapted_type = std::make_shared<TileType>(src_type->shape_, src_type->dtype_, std::nullopt,
                                                   fractal_view, MemorySpace::Vec);
    std::string src_name = "tile";
    if (auto sv = AsVarLike(source)) {
      src_name = sv->name_hint_;
    }
    const bool is_nz = (fractal_view.blayout == TileLayout::col_major);
    auto adapted_var = std::make_shared<Var>(src_name + (is_nz ? "_nz" : "_zn"), adapted_type, op->span_);
    auto adapt_call = CreateMove(source, MemorySpace::Vec, adapted_type, op->span_);

    // Rebuild rather than CreateTpush: a hand-written push carries its own
    // kwargs (`split`, and `id` selecting one of several pipes), and dropping
    // `id` would silently collapse a multi-pipe program onto one FIFO. attrs_
    // rides along for the same reason -- this rewrite replaces the pushed tile
    // and nothing else, so it must not quietly drop compiler metadata a caller
    // or an earlier pass attached to the op.
    auto adapted_args = call->args_;
    adapted_args[0] = adapted_var;
    auto adapted_push = std::make_shared<Call>(call->op_, adapted_args, call->kwargs_, call->attrs_,
                                               call->GetType(), call->span_);
    std::vector<StmtPtr> out{std::make_shared<AssignStmt>(adapted_var, adapt_call, op->span_),
                             std::make_shared<EvalStmt>(adapted_push, op->span_)};
    return SeqStmts::Flatten(std::move(out), op->span_);
  }

 private:
  const MxV2CContracts& mx_contracts_;
  TileDefMap definitions_;
};

// ============================================================================
// Parameterized Core Body Builder (shared by AIC and AIV)
// ============================================================================

TypePtr BuildBoundaryTpopType(CoreSide side, const TypePtr& original_type) {
  auto tt = std::dynamic_pointer_cast<const TileType>(original_type);
  INTERNAL_CHECK(tt) << "Boundary-generated tpop requires TileType result";
  return std::make_shared<TileType>(tt->shape_, tt->dtype_, std::nullopt, std::nullopt,
                                    GetBoundaryTpopMemory(side));
}

bool NeedsPostTpopMove(CoreSide side, const TileType& dest_type) {
  INTERNAL_CHECK(dest_type.memory_space_.has_value())
      << "Boundary move destination must have inferred memory_space before ExpandMixedKernel";
  return dest_type.memory_space_.value() != GetBoundaryTpopMemory(side);
}

std::string BuildBoundaryTpopName(CoreSide side, const std::string& dest_name) {
  return dest_name + ((side == CoreSide::AIC) ? "_mat" : "_vec");
}

// ============================================================================
// Store/Load Cross-Lane Dependencies
// ============================================================================
//
// A tile.store followed by a tile.load on the other lane is not represented by
// an explicit tile.move boundary. A5 promotes supported exchanges to direct
// C2V payloads below. The legacy GM-backed handshake collector is used only by
// backends whose cross-core transport requires GM pipe storage (A2/A3).

// A constant separating axis suffices even if the other offset depends on the
// loop index. Use the transferred (valid) extent, not the backing Acc tile.
bool DisjointStoreRegions(const CallPtr& first, const CallPtr& second) {
  auto bounds = [](const CallPtr& store, size_t axis) -> std::optional<std::pair<int64_t, int64_t>> {
    const auto offsets = As<MakeTuple>(store->args_[1]);
    const auto tile = As<TileType>(store->args_[0]->GetType());
    if (store->args_.size() != 3 || !offsets || offsets->elements_.size() != 2 || !tile ||
        tile->shape_.size() != 2) {
      return std::nullopt;
    }
    const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
    const auto& extent = view.valid_shape.empty() ? tile->shape_ : view.valid_shape;
    if (extent.size() != 2) return std::nullopt;
    const auto start = As<ConstInt>(offsets->elements_[axis]);
    const auto size = As<ConstInt>(extent[axis]);
    if (!start || !size || start->value_ < 0 || size->value_ < 0) return std::nullopt;
    return std::make_pair(start->value_, size->value_);
  };
  for (size_t axis = 0; axis < 2; ++axis) {
    const auto lhs = bounds(first, axis);
    const auto rhs = bounds(second, axis);
    if (!lhs || !rhs) continue;
    // Both starts are nonnegative, so their difference cannot overflow.
    const auto [lhs_start, lhs_size] = *lhs;
    const auto [rhs_start, rhs_size] = *rhs;
    if (lhs_size <= rhs_start - lhs_start || rhs_size <= lhs_start - rhs_start) return true;
  }
  return false;
}

struct GmAccess {
  StmtPtr stmt;
  CallPtr call;
  CoreAffinity affinity;
  size_t order;
  bool top_level;
};

struct GmAccessPhase {
  std::vector<GmAccess> stores;
  std::vector<GmAccess> loads;
};

// A removed Cube store can seed an AIV loop which only writes the same output.
// Its destination handle is sufficient if the writes cannot touch the same elements.
void CollectDisjointOutputSeed(const GmAccessPhase& phase, const Var* origin,
                               const std::unordered_set<const Var*>& vector_store_initializers,
                               bool is_unescaped_parameter, std::unordered_set<const Var*>& seeds) {
  // An unrelated write can precede the producer on either core. Match the SSA
  // result actually carried by a vector loop before checking all other writes.
  const auto& stores = phase.stores;
  auto seed = std::find_if(stores.begin(), stores.end(), [&](const GmAccess& write) {
    const auto assign = As<AssignStmt>(write.stmt);
    return write.affinity == CoreAffinity::CUBE && assign &&
           vector_store_initializers.count(assign->var_.get());
  });
  if (seed == stores.end()) return;
  // Disjoint stores alone do not order a Cube read against a later vector write.
  CHECK_SPAN(phase.loads.empty(), seed->stmt->span_)
      << "Cannot order a Cube read of '" << origin->name_hint_
      << "' against the AIV output loop; use explicit AIC/AIV kernels for ordered accesses";

  const auto producer = As<AssignStmt>(seed->stmt);
  const auto dest = AsVarLike(seed->call->args_[2]);
  const auto tensor = AsTensorTypeLike(origin->GetType());
  bool safe = seed->top_level && dest.get() == origin && is_unescaped_parameter && tensor &&
              tensor->shape_.size() == 2 && structural_equal(producer->var_->GetType(), dest->GetType());
  if (safe && tensor->tensor_view_) {
    const auto& view = *tensor->tensor_view_;
    safe = view.layout == TensorLayout::ND &&
           (view.stride.empty() ||
            tensor_view_semantics::IsCanonicalView(tensor->shape_, view.stride, view.layout, false));
  }
  for (auto it = stores.begin(); safe && it != stores.end(); ++it) {
    if (it != seed) safe = it->affinity == CoreAffinity::VECTOR && DisjointStoreRegions(seed->call, it->call);
  }
  CHECK_SPAN(safe, seed->stmt->span_)
      << "Cannot prove disjoint writes for the AIV output loop seeded by a Cube store to '"
      << origin->name_hint_ << "'; use explicit AIC/AIV kernels for ordered writes";
  seeds.insert(producer->var_.get());
}

// A5's C2V FIFO carries Acc data directly into Vec. Its PIPE_V wait is not
// a GM acquire, so an unused FIFO token cannot order a later MTE2 load.
// Promote a complete, top-level row-partition write phase to a Vec snapshot:
// every producer partition crosses through a real boundary move, is assembled
// into private Vec storage, and releases its FIFO slot before the next pop.
// Keeping the original stores preserves caller-visible tensor side effects.
// Consumer loads become copies of slices, preserving their snapshot semantics
// even when a later vector operation overwrites its input tile in place.
// This analysis is O(N log N): two IR walks, indexed SSA roots, and one sort
// per disjoint tensor's partition list. No element-sized coverage bitmap.
std::vector<StmtPtr> PromoteDirectC2VData(const std::vector<StmtPtr>& stmts,
                                          const std::unordered_map<const Stmt*, CoreAffinity>& stmt_map,
                                          bool has_split_consumers, const std::vector<VarPtr>& params,
                                          std::unordered_set<const Var*>& aiv_store_seeds) {
  std::unordered_map<const Var*, const Var*> roots;
  // Plain tensor copies and loop carries preserve the initializer's SSA source.
  // A store defines a new source even though its allocation root is unchanged.
  struct TensorSource {
    const Var* value;
    const Var* carry;  // Nearest active carry, preserved by plain copies.
  };
  std::unordered_map<const Var*, TensorSource> tensor_sources;
  auto source_of = [&](const Var* var) {
    auto it = tensor_sources.find(var);
    return it == tensor_sources.end() ? TensorSource{var, nullptr} : it->second;
  };
  std::unordered_set<const Var*> vector_store_initializers;
  std::unordered_map<const Var*, GmAccessPhase> phases;
  std::vector<const Var*> origin_order;
  std::unordered_set<const Var*> escaped;
  std::unordered_set<const Var*> carried_origins;
  // A conditional or loop can rebind a tensor to a different allocation. Its
  // subsequent accesses cannot be assigned to either origin uniquely.
  std::unordered_set<const Var*> ambiguous_origins;
  bool authored_sync = false;
  bool authored_pipe = false;
  size_t order = 0;
  auto root = [&](const Var* var) {
    // Definitions are visited before their uses; each alias points directly
    // to its root. Cyclic loop carries intentionally remain separate roots.
    auto it = roots.find(var);
    return it == roots.end() ? var : it->second;
  };
  auto record_tensor_uses = [&](const ExprPtr& expr, std::unordered_set<const Var*>& uses_of_origins) {
    var_collectors::VarDefUseCollector uses;
    uses.VisitExpr(expr);
    for (const Var* var : uses.var_uses) {
      if (AsTensorTypeLike(var->GetType())) uses_of_origins.insert(root(var));
    }
  };
  auto yielded_var = [](const YieldStmtPtr& yield, size_t index) -> VarPtr {
    if (!yield || index >= yield->value_.size()) return nullptr;
    return AsVarLike(yield->value_[index]);
  };
  auto join_tensor_paths = [&](const VarPtr& result, const VarPtr& lhs, const VarPtr& rhs,
                               const Var* loop_carry) {
    if (!AsTensorTypeLike(result->GetType())) return;
    const Var* lhs_root = lhs ? root(lhs.get()) : nullptr;
    const Var* rhs_root = rhs ? root(rhs.get()) : nullptr;
    if (!lhs_root || lhs_root != rhs_root) {
      if (lhs_root) ambiguous_origins.insert(lhs_root);
      if (rhs_root) ambiguous_origins.insert(rhs_root);
      return;
    }
    roots[result.get()] = lhs_root;
    // Two writes can share an allocation while defining different values. A
    // control-flow result preserves a store identity only if both paths agree.
    const auto left = source_of(lhs.get());
    const auto right = source_of(rhs.get());
    // A sibling carry can change on later iterations even if it started at
    // the same value. Only forward this slot, or the same incoming SSA source.
    if (left.value == right.value &&
        (left.carry == right.carry || (loop_carry && right.carry == loop_carry))) {
      tensor_sources.emplace(result.get(), left);
    }
  };
  auto enter_carries = [&](const auto& loop) {
    for (const auto& arg : loop->iter_args_) {
      if (auto init = AsVarLike(arg->initValue_); init && AsTensorTypeLike(init->GetType())) {
        tensor_sources.emplace(arg.get(), TensorSource{source_of(init.get()).value, arg.get()});
        roots[arg.get()] = root(init.get());
        carried_origins.insert(root(init.get()));
      } else {
        record_tensor_uses(arg->initValue_, escaped);
      }
    }
  };
  auto exit_carries = [&](const auto& loop) {
    const auto yield = transform_utils::GetLastYieldStmt(loop->body_);
    for (size_t i = 0; i < loop->return_vars_.size(); ++i) {
      const auto init = AsVarLike(loop->iter_args_[i]->initValue_);
      // Zero iterations return the initializer; otherwise the loop returns its yield.
      join_tensor_paths(loop->return_vars_[i], init, yielded_var(yield, i), loop->iter_args_[i].get());
    }
  };
  std::function<void(const std::vector<StmtPtr>&, bool)> collect;
  collect = [&](const std::vector<StmtPtr>& body, bool top_level) {
    for (const auto& stmt : body) {
      const size_t position = order++;
      auto assign = As<AssignStmt>(stmt);
      auto eval = As<EvalStmt>(stmt);
      auto call = assign ? As<Call>(assign->value_) : eval ? As<Call>(eval->expr_) : nullptr;
      if (IsOp(call, "system.sync_set") || IsOp(call, "system.sync_wait") ||
          IsOp(call, "system.set_intra_block") || IsOp(call, "system.wait_intra_block")) {
        authored_sync = true;
      }
      if (IsOp(call, "system.aic_initialize_pipe") || IsOp(call, "system.aiv_initialize_pipe") ||
          IsOp(call, "tile.tpush_to_aiv") || IsOp(call, "tile.tpop_from_aic") ||
          IsOp(call, "tile.tpush_to_aic") || IsOp(call, "tile.tpop_from_aiv") ||
          GetSplitReshapeOpName(call) || (call && ClassifyMoveDirection(call) != CVDirection::NONE)) {
        // Both directions share automatic FIFO setup. Existing boundary moves
        // also become endpoints later; adding payloads could form a wait cycle
        // or recycle a slot still live through a yield/in-place alias. Without
        // a lifetime proof, leave such protocols to explicit transfers.
        authored_pipe = true;
      }
      if (assign && !call) {
        if (auto source = AsVarLike(assign->value_); source && AsTensorTypeLike(source->GetType())) {
          tensor_sources.emplace(assign->var_.get(), source_of(source.get()));
          roots[assign->var_.get()] = root(source.get());
        } else if (!AsVarLike(assign->value_)) {
          // A tuple can hide an output alias from the per-tensor access table.
          record_tensor_uses(assign->value_, ambiguous_origins);
        }
      }
      if (call && (IsOp(call, "tile.store") || IsOp(call, "tile.load"))) {
        const bool store = IsOp(call, "tile.store");
        const auto tensor = AsVarLike(call->args_[store ? 2 : 0]);
        if (tensor) {
          const Var* origin = root(tensor.get());
          if (!phases.count(origin)) origin_order.push_back(origin);
          auto& phase = phases[origin];
          const auto affinity = stmt_map.at(stmt.get());
          if (store && affinity == CoreAffinity::VECTOR) {
            const auto source = source_of(tensor.get());
            if (source.carry) vector_store_initializers.insert(source.value);
          }
          // An ignored store result does not remove its memory effect. Record
          // Eval accesses before marking them unsupported, so an all-bare
          // producer phase cannot disappear at the empty-side check below.
          (store ? phase.stores : phase.loads).push_back({stmt, call, affinity, position, top_level});
          if (assign) {
            if (store) roots[assign->var_.get()] = origin;
          } else {
            escaped.insert(origin);
          }
        }
      } else if (call || (assign && As<Submit>(assign->value_)) || (eval && As<Submit>(eval->expr_))) {
        // Include nested argument tuples and Submit: an opaque operation can
        // change the tensor through an alias before a later consumer load.
        record_tensor_uses(assign ? assign->value_ : eval->expr_, escaped);
      } else if (auto launch = As<SimtLaunchStmt>(stmt)) {
        for (const auto& arg : launch->args_) record_tensor_uses(arg, escaped);
      }
      if (auto loop = As<ForStmt>(stmt)) {
        // Carrying a tensor escapes this static phase. Still track stable
        // origins so a post-loop load cannot evade the escape diagnostic.
        enter_carries(loop);
        collect(FlattenBody(loop->body_), false);
        exit_carries(loop);
      } else if (auto loop = As<WhileStmt>(stmt)) {
        enter_carries(loop);
        collect(FlattenBody(loop->body_), false);
        exit_carries(loop);
      } else if (auto branch = As<IfStmt>(stmt)) {
        collect(FlattenBody(branch->then_body_), false);
        if (branch->else_body_) collect(FlattenBody(*branch->else_body_), false);
        const auto then_yield = transform_utils::GetLastYieldStmt(branch->then_body_);
        const auto else_yield =
            branch->else_body_ ? transform_utils::GetLastYieldStmt(*branch->else_body_) : nullptr;
        for (size_t i = 0; i < branch->return_vars_.size(); ++i) {
          join_tensor_paths(branch->return_vars_[i], yielded_var(then_yield, i), yielded_var(else_yield, i),
                            nullptr);
        }
      } else if (auto reg = As<RegScopeStmt>(stmt)) {
        var_collectors::VarDefUseCollector uses;
        uses.VisitStmt(reg);
        for (const Var* var : uses.var_uses) {
          if (AsTensorTypeLike(var->GetType())) escaped.insert(root(var));
        }
      }
    }
  };
  collect(stmts, true);
  std::unordered_map<const Stmt*, StmtPtr> replacements;
  auto& registry = OpRegistry::GetInstance();
  auto static_value = [](const ExprPtr& expr) -> int64_t {
    auto value = As<ConstInt>(expr);
    return value ? value->value_ : -1;
  };
  auto normalize_index_tuple = [](const ExprPtr& expr) {
    const auto tuple = As<MakeTuple>(expr);
    INTERNAL_CHECK_SPAN(tuple, expr->span_) << "Expected a tuple of load/store coordinates";
    std::vector<ExprPtr> values;
    values.reserve(tuple->elements_.size());
    for (const auto& value : tuple->elements_) {
      const auto type = As<ScalarType>(value->GetType());
      INTERNAL_CHECK_SPAN(type, value->span_) << "Expected scalar load/store coordinates";
      if (type->dtype_ == DataType::INT64 || type->dtype_ == DataType::UINT64 ||
          type->dtype_ == DataType::INDEX) {
        values.push_back(value);
      } else if (auto constant = As<ConstInt>(value)) {
        values.push_back(MakeIndexConst(constant->value_, value->span_));
      } else {
        // GM load/store accepts narrow integers; on-chip slice/assemble only
        // accepts 64-bit or INDEX coordinates. Widen without truncating them.
        values.push_back(MakeCast(value, DataType::INDEX, value->span_));
      }
    }
    return std::make_shared<MakeTuple>(values, expr->span_);
  };
  std::unordered_set<const Var*> parameters;
  for (const auto& param : params) parameters.insert(param.get());
  for (const Var* origin : origin_order) {
    const auto& phase = phases.at(origin);
    if (phase.stores.empty()) continue;
    const bool vector_reads = std::any_of(phase.loads.begin(), phase.loads.end(), [](const GmAccess& a) {
      return a.affinity == CoreAffinity::VECTOR;
    });
    if (!vector_reads) {
      CollectDisjointOutputSeed(
          phase, origin, vector_store_initializers,
          parameters.count(origin) && !escaped.count(origin) && !ambiguous_origins.count(origin),
          aiv_store_seeds);
      continue;
    }
    const bool cube_writes = std::any_of(phase.stores.begin(), phase.stores.end(),
                                         [](const GmAccess& a) { return a.affinity == CoreAffinity::CUBE; });
    if (!cube_writes) continue;
    const auto tensor = As<TensorType>(origin->GetType());
    bool supported = tensor && tensor->shape_.size() == 2 && !escaped.count(origin) &&
                     !carried_origins.count(origin) && !authored_pipe && !has_split_consumers;
    const int64_t rows = supported ? static_value(tensor->shape_[0]) : -1;
    const int64_t cols = supported ? static_value(tensor->shape_[1]) : -1;
    supported &= rows > 0 && cols > 0;
    if (tensor) {
      supported &= tensor->dtype_ == DataType::FP32 || tensor->dtype_ == DataType::FP16 ||
                   tensor->dtype_ == DataType::BF16;
    }
    if (tensor && tensor->tensor_view_) supported &= tensor->tensor_view_->layout == TensorLayout::ND;
    std::vector<std::pair<int64_t, int64_t>> intervals;
    for (const auto& write : phase.stores) {
      const auto tile = As<TileType>(write.call->args_[0]->GetType());
      const auto offsets = As<MakeTuple>(write.call->args_[1]);
      bool valid = tensor && write.top_level && write.affinity == CoreAffinity::CUBE &&
                   write.call->args_.size() == 3 && tile && tile->shape_.size() == 2 && offsets &&
                   offsets->elements_.size() == 2 && tile->dtype_ == tensor->dtype_;
      // Atomic/quantized/activated stores change the value written to GM;
      // their raw Acc payload is not an equivalent consumer value.
      valid &= write.call->GetKwarg<int>("atomic", 0) == 0 && write.call->GetKwarg<int>("st_phase", 0) == 0 &&
               !write.call->GetKwarg<bool>("pre_relu", false);
      for (const auto& [key, value] : write.call->kwargs_) {
        if (key == "pre_quant") valid = false;
      }
      if (valid) {
        const int64_t start = static_value(offsets->elements_[0]);
        const int64_t count = static_value(tile->shape_[0]);
        valid = start >= 0 && count > 0 && start <= rows && count <= rows - start &&
                static_value(offsets->elements_[1]) == 0 && static_value(tile->shape_[1]) == cols;
        const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
        if (!view.valid_shape.empty()) {
          valid &= view.valid_shape.size() == 2 && static_value(view.valid_shape[0]) == count &&
                   static_value(view.valid_shape[1]) == cols;
        }
        if (valid) intervals.emplace_back(start, start + count);
      }
      supported &= valid;
    }
    std::sort(intervals.begin(), intervals.end());
    int64_t covered = 0;
    for (const auto& interval : intervals) {
      supported &= interval.first == covered;
      covered = interval.second;
    }
    supported &= covered == rows;
    for (const auto& read : phase.loads) {
      const auto type = As<TileType>(read.call->GetType());
      supported &= tensor && read.affinity == CoreAffinity::VECTOR &&
                   read.order > phase.stores.back().order && type && type->shape_.size() == 2 &&
                   type->dtype_ == tensor->dtype_ && read.call->args_.size() == 4 &&
                   !read.call->GetKwarg<bool>("clamp", false);
    }
    // Event presence alone never proves that a GM exchange is ordered. In
    // particular, unrelated events must not exempt an unsupported phase from
    // diagnosis. We do not prove authored event occurrences or add a FIFO
    // alongside them, since the new FIFO could also introduce a wait cycle.
    CHECK_SPAN(!authored_sync, phase.stores.front().stmt->span_)
        << "Direct C2V promotion cannot mix an automatic write phase with authored cross-core events; "
           "use explicit tile moves or explicit AIC/AIV kernels";
    CHECK_SPAN(supported, phase.stores.front().stmt->span_)
        << "Direct C2V promotion requires a complete static 2D row-partition write phase before vector "
           "reads; use explicit tile moves or separate producer/consumer tasks for tensor '"
        << origin->name_hint_ << "'";

    VarPtr snapshot;
    size_t partition = 0;
    for (const auto& write : phase.stores) {
      const auto& span = write.stmt->span_;
      std::vector<StmtPtr> emitted{write.stmt};
      auto bind = [&](const std::string& suffix, const CallPtr& call) {
        auto var = std::make_shared<Var>(origin->name_hint_ + suffix + std::to_string(partition),
                                         call->GetType(), span);
        emitted.push_back(std::make_shared<AssignStmt>(var, call, span));
        return var;
      };
      if (!snapshot) {
        snapshot =
            bind("_c2v_init",
                 registry.Create("tile.create", {std::make_shared<MakeTuple>(tensor->shape_, span)},
                                 {{"dtype", tensor->dtype_}, {"target_memory", MemorySpace::Vec}}, span));
      }
      // Explicit ND Vec layout is required: the Acc tile's NZ layout must not
      // leak into the consumer snapshot. The normal boundary lowering turns
      // this move into TPUSH/TPOP with the backend's transfer representation.
      auto payload = bind("_c2v_payload", registry.Create("tile.move", {write.call->args_[0]},
                                                          {{"target_memory", MemorySpace::Vec},
                                                           {"blayout", TileLayout::row_major},
                                                           {"slayout", TileLayout::none_box}},
                                                          span));
      snapshot =
          bind("_c2v_snapshot",
               registry.Create("tile.assemble",
                               {snapshot, payload, normalize_index_tuple(write.call->args_[1])}, span));
      replacements[write.stmt.get()] = MakeBody(emitted, span);
      ++partition;
    }
    for (const auto& read : phase.loads) {
      const auto& span = read.stmt->span_;
      const auto assign = As<AssignStmt>(read.stmt);
      INTERNAL_CHECK_SPAN(assign, span) << "Promoted consumer must bind its load result";
      const auto type = As<TileType>(read.call->GetType());
      const auto view = tile_view_semantics::GetEffectiveTileView(*type);
      const auto& valid = view.valid_shape.empty() ? type->shape_ : view.valid_shape;
      // A GM load reads only its valid extent, whereas a slice's whole
      // physical window must fit in the snapshot. Use that valid extent as
      // the slice allocation; static dimensions are required by tile.slice.
      // Dynamic/empty valid regions need an explicit transfer instead of an
      // overhanging on-chip view whose bounds cannot be represented here.
      bool padded = false;
      for (size_t dim = 0; dim < valid.size(); ++dim) {
        const int64_t count = static_value(valid[dim]);
        CHECK_SPAN(count > 0, span)
            << "Direct C2V promotion requires positive static consumer valid extents; "
               "use explicit tile moves for dynamic or empty valid regions";
        padded |= count != static_value(type->shape_[dim]);
      }
      auto valid_tuple = normalize_index_tuple(std::make_shared<MakeTuple>(valid, span));
      auto slice = registry.Create(
          "tile.slice", {snapshot, valid_tuple, normalize_index_tuple(read.call->args_[1]), valid_tuple},
          span);
      auto slice_var = std::make_shared<Var>(assign->var_->name_hint_ + "_c2v_slice", slice->GetType(), span);
      std::vector<StmtPtr> emitted{std::make_shared<AssignStmt>(slice_var, slice, span)};
      CallPtr copy;
      if (padded) {
        auto bind = [&](const std::string& suffix, const CallPtr& call) {
          auto var = std::make_shared<Var>(assign->var_->name_hint_ + suffix, call->GetType(), span);
          emitted.push_back(std::make_shared<AssignStmt>(var, call, span));
          return var;
        };
        auto storage =
            bind("_c2v_storage",
                 registry.Create("tile.create", {read.call->args_[2]},
                                 {{"dtype", type->dtype_}, {"target_memory", MemorySpace::Vec}}, span));
        auto zero = std::make_shared<ConstInt>(0, DataType::INDEX, span);
        auto copied = bind(
            "_c2v_copy",
            registry.Create(
                "tile.assemble",
                {storage, slice_var, std::make_shared<MakeTuple>(std::vector<ExprPtr>{zero, zero}, span)},
                span));
        // The fresh allocation keeps the original physical shape and never
        // aliases the shared snapshot. Only the inserted region is valid;
        // padding remains unspecified, just as for the original GM load.
        copy = registry.Create("tile.set_validshape",
                               {copied, valid_tuple->elements_[0], valid_tuple->elements_[1]}, span);
      } else {
        std::vector<std::pair<std::string, std::any>> kwargs{{"target_memory", MemorySpace::Vec}};
        const auto snapshot_view =
            tile_view_semantics::GetEffectiveTileView(*As<TileType>(snapshot->GetType()));
        // A slice inherits the snapshot layout, but a GM load chooses its
        // layout from the requested shape. In particular [N, 1] loads are
        // column-major even when sliced from a wide row-major snapshot.
        // Compare against that source layout: before views are materialized,
        // slice deduction may temporarily infer layout from its own shape.
        if (view.blayout != snapshot_view.blayout || view.slayout != snapshot_view.slayout) {
          kwargs.emplace_back("blayout", view.blayout);
          kwargs.emplace_back("slayout", view.slayout);
        }
        copy = registry.Create("tile.move", {slice_var}, kwargs, span);
      }
      emitted.push_back(std::make_shared<AssignStmt>(
          assign->var_, transform_utils::PreserveCallAttrs(read.call, copy), span));
      replacements[read.stmt.get()] = MakeBody(emitted, span);
    }
  }
  class Rewriter : public IRMutator {
   public:
    explicit Rewriter(const std::unordered_map<const Stmt*, StmtPtr>& replacements)
        : replacements_(replacements) {}

   protected:
    StmtPtr VisitStmt_(const AssignStmtPtr& stmt) override {
      auto it = replacements_.find(stmt.get());
      return it == replacements_.end() ? stmt : it->second;
    }
    StmtPtr VisitStmt_(const SeqStmtsPtr& stmt) override {
      // IRMutator dispatches nested bodies through the typed visitor methods.
      // Flatten the sequences introduced by one-to-many replacements so the
      // existing boundary collector sees every synthesized move.
      std::vector<StmtPtr> result;
      for (const auto& child : stmt->stmts_) {
        auto children = FlattenBody(VisitStmt(child));
        result.insert(result.end(), children.begin(), children.end());
      }
      return MakeBody(result, stmt->span_);
    }

   private:
    const std::unordered_map<const Stmt*, StmtPtr>& replacements_;
  } rewriter(replacements);
  if (replacements.empty()) return stmts;
  return FlattenBody(rewriter.VisitStmt(MakeBody(stmts, stmts.front()->span_)));
}

struct GmSyncPush {
  CoreSide producer_side;
  ExprPtr push_tile;
};

struct GmSyncPop {
  CoreSide consumer_side;
  TypePtr pop_tile_type;
  std::string token_name;
};

/// Resolve a tensor SSA Var to its origin (the parameter / create result it
/// derives from) by following tile.store result -> store destination chains.
/// A tile.store's result is a fresh SSA version of the destination tensor, so
/// the loaded version and the stored version may differ; resolving to a common
/// origin lets us match them.
const Var* ResolveTensorOrigin(const Var* var,
                               const std::unordered_map<const Var*, const Var*>& store_result_to_dest) {
  std::unordered_set<const Var*> seen;
  while (var) {
    auto it = store_result_to_dest.find(var);
    if (it == store_result_to_dest.end()) break;
    if (!seen.insert(var).second) break;  // guard against cycles
    var = it->second;
  }
  return var;
}

/// Detect GM-mediated cross-lane store/load pairs and populate the sync maps.
///
/// Conservative for deadlock-freedom: a handshake is emitted only when, for a
/// given GM tensor origin, there is exactly one producer-lane store and an
/// opposite-lane load that appears after it and either (a) lives in the *same
/// structural body* (identified by a per-body id assigned during the walk), or
/// (b) is nested in a loop/branch under the store's body. In case (a) the tpop
/// is emitted at the load; in case (b) it is hoisted before the store-body-level
/// compound that encloses the load. Either way the tpush and tpop execute the
/// same number of times (the store body's trip count), so the ring buffer cannot
/// deadlock. Pairs split across sibling/disjoint bodies are left untouched.
void CollectGmCrossLaneSyncs(const std::vector<StmtPtr>& stmts,
                             const std::unordered_map<const Stmt*, CoreAffinity>& stmt_map,
                             std::map<const Stmt*, GmSyncPush>& gm_sync_pushes,
                             std::map<const Stmt*, std::vector<GmSyncPop>>& gm_sync_pops) {
  // Pass 1: build tensor origin chains from tile.store results.
  std::unordered_map<const Var*, const Var*> store_result_to_dest;
  std::function<void(const std::vector<StmtPtr>&)> build_origins = [&](const std::vector<StmtPtr>& ss) {
    for (const auto& stmt : ss) {
      if (auto assign = std::dynamic_pointer_cast<const AssignStmt>(stmt)) {
        auto call = std::dynamic_pointer_cast<const Call>(assign->value_);
        if (IsOp(call, "tile.store") && call->args_.size() >= 3) {
          if (auto dest = std::dynamic_pointer_cast<const Var>(call->args_[2])) {
            store_result_to_dest[assign->var_.get()] = dest.get();
          }
        }
      }
      if (auto for_stmt = std::dynamic_pointer_cast<const ForStmt>(stmt)) {
        build_origins(FlattenBody(for_stmt->body_));
      } else if (auto if_stmt = std::dynamic_pointer_cast<const IfStmt>(stmt)) {
        build_origins(FlattenBody(if_stmt->then_body_));
        if (if_stmt->else_body_.has_value()) build_origins(FlattenBody(*if_stmt->else_body_));
      } else if (auto while_stmt = std::dynamic_pointer_cast<const WhileStmt>(stmt)) {
        build_origins(FlattenBody(while_stmt->body_));
      }
    }
  };
  build_origins(stmts);

  // Pass 2: collect cross-lane store/load records, tagged with a structural
  // body id and a program-order index.
  struct AccessRec {
    const Stmt* stmt;
    const Var* origin;
    CoreSide side;
    CallPtr call;
    int body_id;
    size_t order;
  };
  std::vector<AccessRec> stores;
  std::vector<AccessRec> loads;
  size_t order_counter = 0;
  int next_body_id = 1;  // 0 == function top level
  // body_id -> (enclosing compound stmt, parent body_id). Lets a consumer load
  // nested under the producer store's body be fenced by hoisting the tpop to the
  // loop/branch that sits in the store's body (see the C2V pairing below).
  std::unordered_map<int, std::pair<const Stmt*, int>> body_info;
  std::function<void(const std::vector<StmtPtr>&, int)> collect = [&](const std::vector<StmtPtr>& ss,
                                                                      int body_id) {
    for (const auto& stmt : ss) {
      auto aff_it = stmt_map.find(stmt.get());
      CoreAffinity aff = (aff_it != stmt_map.end()) ? aff_it->second : CoreAffinity::SHARED;
      if (auto assign = std::dynamic_pointer_cast<const AssignStmt>(stmt)) {
        auto call = std::dynamic_pointer_cast<const Call>(assign->value_);
        const bool single_lane = (aff == CoreAffinity::CUBE || aff == CoreAffinity::VECTOR);
        if (single_lane && IsOp(call, "tile.store") && call->args_.size() >= 3) {
          if (auto dest = std::dynamic_pointer_cast<const Var>(call->args_[2])) {
            const CoreSide side = (aff == CoreAffinity::CUBE) ? CoreSide::AIC : CoreSide::AIV;
            stores.push_back({stmt.get(), ResolveTensorOrigin(dest.get(), store_result_to_dest), side, call,
                              body_id, order_counter++});
          }
        } else if (single_lane && IsOp(call, "tile.load") && !call->args_.empty()) {
          if (auto src = std::dynamic_pointer_cast<const Var>(call->args_[0])) {
            const CoreSide side = (aff == CoreAffinity::CUBE) ? CoreSide::AIC : CoreSide::AIV;
            loads.push_back({stmt.get(), ResolveTensorOrigin(src.get(), store_result_to_dest), side, call,
                             body_id, order_counter++});
          }
        }
      }
      if (auto for_stmt = std::dynamic_pointer_cast<const ForStmt>(stmt)) {
        int child = next_body_id++;
        body_info[child] = {stmt.get(), body_id};
        collect(FlattenBody(for_stmt->body_), child);
      } else if (auto if_stmt = std::dynamic_pointer_cast<const IfStmt>(stmt)) {
        int then_id = next_body_id++;
        body_info[then_id] = {stmt.get(), body_id};
        collect(FlattenBody(if_stmt->then_body_), then_id);
        if (if_stmt->else_body_.has_value()) {
          int else_id = next_body_id++;
          body_info[else_id] = {stmt.get(), body_id};
          collect(FlattenBody(*if_stmt->else_body_), else_id);
        }
      } else if (auto while_stmt = std::dynamic_pointer_cast<const WhileStmt>(stmt)) {
        int child = next_body_id++;
        body_info[child] = {stmt.get(), body_id};
        collect(FlattenBody(while_stmt->body_), child);
      }
    }
  };
  collect(stmts, 0);

  // Pass 3: pair a unique producer store with the first matching consumer load.
  // Bucket stores and loads by origin first so the matching stays linear in the
  // number of GM accesses (rather than rescanning all stores/loads per store).
  // Track origins in store-traversal insertion order so iteration is
  // deterministic without iterating the pointer-keyed unordered_map (which
  // yields pointer-order traversal and unstable downstream assignments).
  std::unordered_map<const Var*, std::vector<const AccessRec*>> stores_by_origin;
  std::unordered_map<const Var*, std::vector<const AccessRec*>> loads_by_origin;
  std::vector<const Var*> ordered_origins;
  std::unordered_set<const Var*> seen_origins;
  for (const auto& store : stores) {
    if (!store.origin) continue;
    if (seen_origins.insert(store.origin).second) ordered_origins.push_back(store.origin);
    stores_by_origin[store.origin].push_back(&store);
  }
  for (const auto& load : loads) {
    if (load.origin) loads_by_origin[load.origin].push_back(&load);
  }

  // Is `anc` equal to, or an ancestor body of, `desc`?
  auto is_ancestor_body = [&](int anc, int desc) -> bool {
    int cur = desc;
    std::unordered_set<int> guard;
    while (cur != anc) {
      auto it = body_info.find(cur);
      if (it == body_info.end()) return false;  // reached the top without hitting anc
      if (!guard.insert(cur).second) return false;
      cur = it->second.second;  // parent body
    }
    return true;
  };
  // The compound stmt living in body `anc` that encloses body `desc`, so the
  // consumer fence can be hoisted before it. Returns nullptr if `desc` is not
  // nested under `anc`.
  auto enclosing_stmt_in_body = [&](int anc, int desc) -> const Stmt* {
    int cur = desc;
    std::unordered_set<int> guard;
    while (true) {
      auto it = body_info.find(cur);
      if (it == body_info.end()) return nullptr;
      if (!guard.insert(cur).second) return nullptr;
      if (it->second.second == anc) return it->second.first;  // enclosing stmt at anc level
      cur = it->second.second;
    }
  };

  for (const Var* origin : ordered_origins) {
    const auto& origin_stores = stores_by_origin.at(origin);
    if (origin_stores.size() != 1) continue;  // require a unique producer store
    const AccessRec& store = *origin_stores.front();

    // Restrict to the cube-store -> vector-load (C2V) direction. The producer
    // store is on AIC, the consumer load on AIV: the AIC tpush sends the source
    // tile raw, exactly as the normal boundary C2V push does on both backends
    // (no fractal adaptation), and the AIV tpop lands in Vec where the transfer
    // view is "preserve original". The reverse V2C direction would need the V->C
    // fractal adaptation (tile.move to NZ/ZN before tpush_to_aic, fractal-typed
    // tpop_from_aiv) that the boundary path applies; emitting a raw-tile sync
    // there would violate the cross-core transport contract, so we leave V2C
    // GM exchanges unfenced rather than emit unadapted transport.
    if (store.side != CoreSide::AIC) continue;

    const AccessRec* chosen = nullptr;
    auto loads_it = loads_by_origin.find(origin);
    if (loads_it == loads_by_origin.end()) continue;
    for (const AccessRec* load : loads_it->second) {
      if (load->side != CoreSide::AIV) continue;  // C2V only: consumer on the vector lane
      // The consumer load must share the store's body (a 1:1 fence) or be nested
      // in a loop/branch under it. In the nested case the tpop is hoisted to the
      // store-body-level compound below, so tpush and the hoisted tpop still run
      // the same number of times. Loads in a sibling/disjoint body are left
      // unfenced — their trip count vs. the store's is unproven (deadlock risk).
      if (!is_ancestor_body(store.body_id, load->body_id)) continue;
      if (load->order <= store.order) continue;  // load must follow the store
      if (chosen == nullptr || load->order < chosen->order) chosen = load;
    }
    if (chosen == nullptr) continue;

    // Where the consumer fence tpop is emitted: at the load itself when it
    // shares the store's body, otherwise hoisted before the store-body-level
    // compound that encloses it (so it runs once per producer store, not once
    // per loop iteration).
    const Stmt* pop_stmt = chosen->stmt;
    if (chosen->body_id != store.body_id) {
      pop_stmt = enclosing_stmt_in_body(store.body_id, chosen->body_id);
      if (pop_stmt == nullptr) continue;  // defensive: not actually nested under the store
    }

    auto src_tile_type = std::dynamic_pointer_cast<const TileType>(store.call->args_[0]->GetType());
    if (!src_tile_type) continue;  // need a TileType for cross-core slot sizing

    const CoreSide consumer_side = chosen->side;
    const MemorySpace consumer_mem = GetBoundaryTpopMemory(consumer_side);
    auto pop_tile_type = std::make_shared<TileType>(src_tile_type->shape_, src_tile_type->dtype_,
                                                    std::nullopt, std::nullopt, consumer_mem);
    std::string token_name = origin->name_hint_ + "_gm_sync";

    gm_sync_pushes[store.stmt] = GmSyncPush{store.side, store.call->args_[0]};
    // A vector per stmt: several GM dependencies can hoist to the same enclosing
    // stmt (e.g. two scratch loads in one outer loop) — each needs its own fence.
    gm_sync_pops[pop_stmt].push_back(GmSyncPop{consumer_side, pop_tile_type, std::move(token_name)});
  }
}

struct L1DmaBoundary {
  TileTypePtr result_type;
  int split;
};

struct L1DmaPlan {
  std::map<const Stmt*, L1DmaBoundary> boundaries;
  VarPtr producer_buffer;
  VarPtr consumer_buffer;
  bool dual = false;
  int capacity = 0;
};

class L1DmaSignalUsage : public IRVisitor {
 public:
  explicit L1DmaSignalUsage(const Span& span) : span_(span) {}

  [[nodiscard]] std::pair<int, int> Allocate() const {
    std::bitset<16> fixed;
    fixed.set(14).set(15);  // Hard SYNCALL.
    std::vector<int> automatic;
    for (const auto& [id, pipe] : pipes_) {
      if (!pipe.base) {
        automatic.push_back(pipe.width);
        continue;
      }
      CHECK_SPAN(*pipe.base >= 0 && *pipe.base % 2 == 0 && *pipe.base <= 14 - pipe.width, span_)
          << "Pipe " << id << " flag_base must start an even interval below hard SYNCALL events 14/15";
      const auto interval = Interval(*pipe.base, pipe.width);
      CHECK_SPAN((fixed & interval).none(), span_) << "Explicit pipe flag_base intervals overlap";
      fixed |= interval;
    }
    for (int ready = 13; ready >= 1; --ready) {
      if (fixed.test(ready) || named_.test(ready)) continue;
      for (int released = ready - 1; released >= 0; --released) {
        if (fixed.test(released) || named_.test(released)) continue;
        auto used = fixed;
        used.set(ready).set(released);
        // Match PTOAS: explicit ranges first, then auto pipes in ID order at
        // the lowest even base that can hold their whole range.
        bool fits = true;
        for (int width : automatic) {
          int base = 0;
          while (base + width <= 14 && (used & Interval(base, width)).any()) base += 2;
          if (base + width > 14) {
            fits = false;
            break;
          }
          used |= Interval(base, width);
        }
        if (fits) return {ready, released};
      }
    }
    CHECK_SPAN(false, span_)
        << "Automatic L1-to-UB DMA needs two unused intra-block event IDs alongside the FIFO pipes";
    return {-1, -1};
  }

 protected:
  void VisitExpr_(const CallPtr& call) override {
    if (IsOp(call, "system.aic_initialize_pipe") || IsOp(call, "system.aiv_initialize_pipe")) {
      const int id = call->GetKwarg<int>("id", 0);
      const int width = call->GetKwarg<int>("dir_mask", 0) == 3 ? 4 : 2;
      auto [entry, inserted] = pipes_.try_emplace(id, Pipe{width, std::nullopt});
      CHECK_SPAN(inserted || entry->second.width == width, call->span_)
          << "Peer initializers for pipe " << id << " must agree on flag interval width";
      if (call->HasKwarg("flag_base")) {
        const auto base = call->GetKwarg<int>("flag_base");
        CHECK_SPAN(!entry->second.base || *entry->second.base == base, call->span_)
            << "Peer initializers for pipe " << id << " must agree on flag_base";
        entry->second.base = base;
      }
    } else if (IsOp(call, "system.set_intra_block") || IsOp(call, "system.wait_intra_block") ||
               IsOp(call, "system.sync_set") || IsOp(call, "system.sync_wait")) {
      CHECK_SPAN(call->HasKwarg("event_id"), call->span_)
          << "Automatic L1-to-UB DMA cannot share a mixed group with a dynamic cross-core event ID";
      const int id = call->GetKwarg<int>("event_id");
      CHECK_SPAN(id >= 0, call->span_) << "Cross-core event ID must be nonnegative";
      named_.set(id % direct_l1_dma::kLaneOffset);
    }
    IRVisitor::VisitExpr_(call);
  }

 private:
  struct Pipe {
    int width;
    std::optional<int> base;
  };
  static std::bitset<16> Interval(int base, int width) {
    return std::bitset<16>(((1u << width) - 1) << base);
  }
  const Span& span_;
  std::map<int, Pipe> pipes_;
  std::bitset<16> named_;
};

class AssignL1DmaSignals : public IRMutator {
 public:
  AssignL1DmaSignals(int ready, int released) : ready_(ready), released_(released) {}

 protected:
  ExprPtr VisitExpr_(const CallPtr& call) override {
    if (!IsOp(call, "tile.l1_dma_send") && !IsOp(call, "tile.l1_dma_receive")) {
      return IRMutator::VisitExpr_(call);
    }
    auto updated = MutableCopy(call);
    updated->kwargs_.emplace_back("ready", ready_);
    updated->kwargs_.emplace_back("released", released_);
    return updated;
  }

 private:
  int ready_;
  int released_;
};

L1DmaPlan PlanL1Dma(const FunctionPtr& func, const std::map<const Stmt*, CVBoundaryMove>& boundaries,
                    bool dual) {
  L1DmaPlan plan;
  const auto& cross_core = PassContext::CurrentBackend()->RequireExtension<backend::AscendCrossCoreSpec>();
  if (!cross_core.supports_l1_to_ub_dma) return plan;
  plan.dual = dual;
  for (const auto& [stmt, boundary] : boundaries) {
    auto src = As<TileType>(boundary.source_tile->GetType());
    if (boundary.direction != CVDirection::CUBE_TO_VECTOR || !src ||
        src->GetMemorySpace() != MemorySpace::Mat) {
      continue;
    }
    CHECK_SPAN(!dual || boundary.op_driven, stmt->span_)
        << "A5 L1-to-UB tile.move has no defined lane in a dual-AIV mixed kernel. "
           "Use pl.aiv_shard for the transfer or outline the move in a single-AIV mixed kernel.";
    auto dst = As<TileType>(boundary.dest_var->GetType());
    CHECK_SPAN(dst && dst->GetMemorySpace() == MemorySpace::Vec, stmt->span_)
        << "A5 L1-to-UB DMA requires a Vec destination";
    if (boundary.op_driven) {
      auto view = tile_view_semantics::GetImplicitTileView(dst->shape_, MemorySpace::Vec);
      view.valid_shape = tile_view_semantics::GetEffectiveTileView(*dst).valid_shape;
      dst = std::make_shared<TileType>(dst->shape_, dst->dtype_, std::nullopt, view, MemorySpace::Vec);
    }
    const auto src_geometry = direct_l1_dma::Describe(src, stmt->span_);
    const auto dst_geometry = direct_l1_dma::Describe(dst, stmt->span_);
    const int split = boundary.op_driven ? BoundaryTransportSplitCode(boundary, stmt->span_) : kSplitNone;
    CHECK_SPAN(src->dtype_ == dst->dtype_ &&
                   (split == kSplitNone || (dual && (split == kSplitUpDown || split == kSplitLeftRight))),
               stmt->span_)
        << "A5 L1-to-UB DMA requires matching dtypes and an aligned, even AIV partition";
    CHECK_SPAN(src_geometry.rows == dst_geometry.rows * (split == kSplitUpDown ? 2 : 1) &&
                   src_geometry.cols == dst_geometry.cols * (split == kSplitLeftRight ? 2 : 1) &&
                   (boundary.lane_stride == 0 ||
                    boundary.lane_stride == (split == kSplitUpDown ? dst_geometry.rows : dst_geometry.cols)),
               stmt->span_)
        << "A5 L1-to-UB DMA requires matching Tile extents or two equal lane partitions";
    using direct_l1_dma::Layout;
    const auto is_nd_or_nz = [](Layout layout) { return layout == Layout::ND || layout == Layout::NZ; };
    CHECK_SPAN((split == kSplitNone && src_geometry.layout == dst_geometry.layout) ||
                   (is_nd_or_nz(src_geometry.layout) && is_nd_or_nz(dst_geometry.layout)),
               stmt->span_)
        << "A5 L1-to-UB DMA supports same-layout whole Tiles and aligned ND/NZ partitions";
    plan.capacity = std::max(plan.capacity, dst_geometry.Bytes());
    plan.boundaries.emplace(stmt, L1DmaBoundary{dst, split});
  }
  if (plan.boundaries.empty()) return plan;

  const auto type = std::make_shared<ScalarType>(DataType::INT32);
  plan.producer_buffer = std::make_shared<Var>("l1_dma_peer", type, func->span_);
  plan.consumer_buffer = std::make_shared<Var>("l1_dma_scratch", type, func->span_);
  return plan;
}

void EmitL1DmaBoundary(const L1DmaPlan& plan, const L1DmaBoundary& transfer, const CVBoundaryMove& boundary,
                       CoreSide side, const Span& span, std::vector<StmtPtr>& result,
                       std::unordered_map<const Var*, VarPtr>& result_remap) {
  const auto dst = direct_l1_dma::Describe(transfer.result_type, span);
  std::vector<std::pair<std::string, std::any>> args;
  if (side == CoreSide::AIC) {
    args.emplace_back("rows", dst.rows);
    args.emplace_back("cols", dst.cols);
    args.emplace_back("layout", static_cast<int>(dst.layout));
    args.emplace_back("split", transfer.split);
    args.emplace_back("lanes", plan.dual ? 2 : 1);
    auto op = OpRegistry::GetInstance().Create("tile.l1_dma_send",
                                               {boundary.source_tile, plan.producer_buffer}, args, span);
    result.push_back(std::make_shared<EvalStmt>(op, span));
    return;
  }
  // Receive into an owned result Tile. The shared scratch can be reused once
  // the local UB copy completes, even when the result escapes a loop or branch.
  auto output = std::make_shared<Var>(boundary.dest_var->name_hint_, transfer.result_type, span);
  const auto view = tile_view_semantics::GetEffectiveTileView(*transfer.result_type);
  args.emplace_back("dtype", transfer.result_type->dtype_);
  args.emplace_back("blayout", view.blayout);
  args.emplace_back("slayout", view.slayout);
  auto shape = std::make_shared<MakeTuple>(transfer.result_type->shape_, span);
  auto op =
      OpRegistry::GetInstance().Create("tile.l1_dma_receive", {plan.consumer_buffer, shape}, args, span);
  result.push_back(std::make_shared<AssignStmt>(output, op, span));
  result_remap[boundary.dest_var.get()] = output;
  if (!boundary.op_driven) {
    if (auto source = AsVarLike(boundary.source_tile)) result_remap[source.get()] = output;
  }
  result_remap[output.get()] = output;
}

/// Build the body for one core side (AIC or AIV), filtering statements by affinity
/// and replacing CV boundary moves with TPUSH/TPOP ops.
/// tpop_var_remap collects dest_var and (when source_tile is a Var) source_tile pointers
/// -> clean-typed new_var mappings, so downstream references to either the pre-move or
/// post-move variable can be updated via pointer-based substitution.
/// superseded_tpop_vars tracks source Vars whose defining tpop is superseded by a
/// boundary-generated tpop, so the original tpop can be eliminated.
std::vector<StmtPtr> BuildCoreBody(CoreSide side, const std::vector<StmtPtr>& stmts,
                                   const std::unordered_map<const Stmt*, CoreAffinity>& stmt_map,
                                   const std::map<const Stmt*, CVBoundaryMove>& boundary_moves,
                                   std::unordered_map<const Var*, VarPtr>& tpop_var_remap,
                                   std::unordered_set<const Var*>& superseded_tpop_vars,
                                   const std::map<const Stmt*, GmSyncPush>& gm_sync_pushes,
                                   const std::map<const Stmt*, std::vector<GmSyncPop>>& gm_sync_pops,
                                   const L1DmaPlan& l1_dma) {
  const auto& cross_core = PassContext::CurrentBackend()->RequireExtension<backend::AscendCrossCoreSpec>();
  // AIC keeps CUBE, skips VECTOR; AIV keeps VECTOR, skips CUBE
  CoreAffinity keep_affinity = (side == CoreSide::AIC) ? CoreAffinity::CUBE : CoreAffinity::VECTOR;
  CoreAffinity skip_affinity = (side == CoreSide::AIC) ? CoreAffinity::VECTOR : CoreAffinity::CUBE;

  // For boundary moves: the "push" side sends data, the "pop" side receives it.
  // AIC: C→V = push to AIV, V→C = pop from AIV
  // AIV: C→V = pop from AIC, V→C = push to AIC
  std::string push_op = core_side_ops::TPushOp(side);
  std::string pop_op = core_side_ops::TPopOp(side);
  CVDirection push_direction = core_side_ops::PushDirection(side);

  std::vector<StmtPtr> result;

  for (const auto& stmt : stmts) {
    auto it = stmt_map.find(stmt.get());
    CoreAffinity affinity = (it != stmt_map.end()) ? it->second : CoreAffinity::SHARED;

    if (As<SimtLaunchStmt>(stmt)) {
      if (side == CoreSide::AIV) result.push_back(stmt);
      // GM result uses on AIC are substituted before finalization. Retain no
      // launch or Tile result there: neither executes on the cube lane.
      continue;
    }

    // Leaf boundary move — emit tpush/tpop. boundary_moves is the authoritative
    // signal for "this stmt needs cross-core split"; the stmt's CoreAffinity is
    // MIXED here, but we handle it specially before the generic MIXED arm below.
    auto bm_it = boundary_moves.find(stmt.get());
    if (bm_it != boundary_moves.end()) {
      if (auto dma = l1_dma.boundaries.find(stmt.get()); dma != l1_dma.boundaries.end()) {
        EmitL1DmaBoundary(l1_dma, dma->second, bm_it->second, side, stmt->span_, result, tpop_var_remap);
        continue;
      }
      const size_t first_emitted = result.size();
      {
        const auto& bm = bm_it->second;
        // The cross-core transfer memory FOR THIS SIDE: AIC drains into Mat,
        // AIV into Vec. An op-driven boundary (aiv_shard / aic_gather) declares
        // only its CONSUMING lane's space (Vec / Mat respectively, see
        // cross_core.cpp), so each side's fractal view and tpop type must key
        // off this transfer memory rather than the op's result memory — which
        // names the other lane whenever this side is the producer.
        const MemorySpace xfer_ms = GetBoundaryTpopMemory(side);
        // The transport carries the pto-isa split CODE, not the authored mode:
        // when the two AIV lanes' extents differ by one — an odd physical box,
        // or an odd valid extent inside an even one — the pair takes the ODD
        // code, whose lane 1 band sits one cell past its own extent. Derived
        // from the FULL (cube-side) tile: the shard's operand, the gather's
        // result.
        int op_split = bm.op_driven ? BoundaryTransportSplitCode(bm, stmt->span_) : kSplitNone;
        // Only the Cube -> Vector direction is ever rebalanced, so only its
        // transport carries the stride.
        const int op_lane_stride =
            (bm.op_driven && bm.direction == CVDirection::CUBE_TO_VECTOR) ? bm.lane_stride : 0;
        const bool has_mx_scale_boundary = IsMxScaleBoundary(bm);
        CHECK_SPAN(!has_mx_scale_boundary || cross_core.requires_vto_c_fractal_adapt, stmt->span_)
            << "Automatic quant_mx-to-matmul_mx scale transport requires an A5 backend";
        const bool is_mx_scale_boundary = has_mx_scale_boundary && cross_core.requires_vto_c_fractal_adapt;
        if (is_mx_scale_boundary && op_split != kSplitNone) {
          const auto consumer = As<TileType>(bm.dest_var->GetType());
          if (tile_view_semantics::GetEffectiveTileView(*consumer).blayout == TileLayout::col_major) {
            // MX_B uses a transposed row/row carrier. Both pipe endpoints must
            // name its physical axis; the Mat pop retains the logical view.
            op_split = op_split == kSplitLeftRight ? kSplitUpDown : kSplitLeftRight;
          }
        }
        if (bm.direction == push_direction) {
          ExprPtr push_source = bm.source_tile;
          // AIV V->C push: insert tile.move (tmov) to adapt the source into
          // the required fractal layout before tpush.
          // On Ascend950 both cross as NZ: Left -> NZ, and Right -> NZ too, because
          // V2C inserts the Vec tile into the Mat FIFO via TINSERT_IMPL<TInsertMode::NZ>.
          // A Right operand does end up ZN, but only after the cube side's own
          // Mat -> Right tile.move, one step past this boundary.
          // On Ascend910: don't need to adapt layout! push/pop will be ub -> gm -> mat, ub -> gm can
          // directly use nd
          if (side == CoreSide::AIV && cross_core.requires_vto_c_fractal_adapt && !is_mx_scale_boundary) {
            auto src_type = std::dynamic_pointer_cast<const TileType>(bm.source_tile->GetType());
            INTERNAL_CHECK_SPAN(src_type, stmt->span_) << "V->C tpush source must have TileType";
            // For op-driven boundaries the cube-side transfer memory is Mat
            // (aic_gather gathers into Mat); the fractal adapter keys off it and
            // off the half source's own view. For tile.move boundaries the
            // destination is the cube tile itself (Mat/Left/Right), so key off
            // its memory and view as before.
            TileView fractal_view;
            if (bm.op_driven) {
              fractal_view = backend::BuildAscendCrossCoreTransferView(
                  cross_core,
                  GetBoundaryTpopMemory(CoreSide::AIC),  // cube-side transfer memory (Mat)
                  tile_view_semantics::GetEffectiveTileView(*src_type));
            } else {
              auto push_dest_type = std::dynamic_pointer_cast<const TileType>(bm.dest_var->GetType());
              INTERNAL_CHECK_SPAN(push_dest_type && push_dest_type->memory_space_.has_value(), stmt->span_)
                  << "Boundary move destination must have TileType and MemSpace";
              fractal_view = backend::BuildAscendCrossCoreTransferView(
                  cross_core,
                  push_dest_type->memory_space_.value(),  // NOLINT(bugprone-unchecked-optional-access)
                  tile_view_semantics::GetEffectiveTileView(*push_dest_type));
            }

            const auto source_view = tile_view_semantics::GetEffectiveTileView(*src_type);
            // A fused producer can already write the boundary's NZ layout.
            // Keep its handle intact and push it directly into the Mat FIFO,
            // avoiding a redundant Vec layout conversion after decoding.
            const bool already_fractal = source_view.blayout == fractal_view.blayout &&
                                         source_view.slayout == fractal_view.slayout &&
                                         source_view.fractal == fractal_view.fractal;
            if (!already_fractal) {
              auto tmov_type = std::make_shared<TileType>(src_type->shape_, src_type->dtype_, std::nullopt,
                                                          fractal_view, MemorySpace::Vec);
              std::string src_name = "tile";
              if (auto sv = AsVarLike(bm.source_tile)) {
                src_name = sv->name_hint_;
              }
              const bool is_nz = (fractal_view.blayout == TileLayout::col_major);
              auto tmov_var =
                  std::make_shared<Var>(src_name + (is_nz ? "_nz" : "_zn"), tmov_type, stmt->span_);
              auto tmov_call = CreateMove(bm.source_tile, MemorySpace::Vec, tmov_type, stmt->span_);
              result.push_back(std::make_shared<AssignStmt>(tmov_var, tmov_call, stmt->span_));
              push_source = tmov_var;
            }
          }
          result.push_back(std::make_shared<EvalStmt>(
              CreateTpush(push_op, push_source, stmt->span_, op_split, op_lane_stride), stmt->span_));
        } else {
          // Op-driven pop: the half/full shape comes from the op result type and
          // the memory from this side's transfer memory; the explicit follow-on
          // tile.move owns any cube placement, so no synthesized post-tpop move.
          // tile.move boundaries instead carry their destination memory on
          // dest_var and may need a post-tpop move to that memory.
          TypePtr shape_source = bm.op_driven ? bm.result_type : bm.dest_var->GetType();
          auto shape_tt = std::dynamic_pointer_cast<const TileType>(shape_source);
          INTERNAL_CHECK_SPAN(shape_tt, stmt->span_) << "Boundary pop requires a TileType result/destination";
          MemorySpace view_ms;
          bool needs_post_move = false;
          if (bm.op_driven) {
            view_ms = xfer_ms;
          } else {
            INTERNAL_CHECK_SPAN(shape_tt->memory_space_.has_value(), stmt->span_)
                << "Boundary move destination must have TileType and MemSpace";
            view_ms = shape_tt->memory_space_.value();  // NOLINT(bugprone-unchecked-optional-access)
            // The MX scale tpop already uses the consumer's final Mat view.
            needs_post_move = !is_mx_scale_boundary && NeedsPostTpopMove(side, *shape_tt);
          }
          auto tpop_type = BuildBoundaryTpopType(side, shape_source);
          // Consumer-side transfer view. For op-driven boundaries the cross-core
          // data lands in a FRESH transfer tile of this side's memory (Vec on
          // AIV, Mat on AIC) — exactly like a plain move-boundary destination —
          // so the layout must be the implicit view of the transfer memory, NOT
          // the split-reshape op result's input-inherited (cube) layout. This is
          // what SplitVectorKernel's RebuildTpopWithHalvedShape preserves on the
          // OFF path; keying off the op result here would print a divergent
          // col_major/row_major Vec tpop. The op deducer's reshaped valid_shape
          // is kept so per-lane valid extents survive.
          TileView boundary_view;
          if (bm.op_driven) {
            boundary_view = tile_view_semantics::GetImplicitTileView(shape_tt->shape_, view_ms);
            boundary_view.valid_shape = tile_view_semantics::GetEffectiveTileView(*shape_tt).valid_shape;
          } else {
            boundary_view = tile_view_semantics::GetEffectiveTileView(*shape_tt);
          }
          // Preserve the logical MX scale view; ordinary boundaries use the transfer view.
          auto fractal_view = is_mx_scale_boundary ? tile_view_semantics::GetEffectiveTileView(*shape_tt)
                                                   : backend::BuildAscendCrossCoreTransferView(
                                                         cross_core, view_ms, boundary_view);
          std::string tpop_name = needs_post_move ? BuildBoundaryTpopName(side, bm.dest_var->name_hint_)
                                                  : bm.dest_var->name_hint_;
          auto tt = std::dynamic_pointer_cast<const TileType>(tpop_type);
          auto tpop_result_type = std::make_shared<TileType>(tt->shape_, tt->dtype_, std::nullopt,
                                                             fractal_view, tt->memory_space_);
          auto tpop_var = std::make_shared<Var>(tpop_name, tpop_result_type, stmt->span_);
          if (!needs_post_move) {
            tpop_var_remap[bm.dest_var.get()] = tpop_var;
          }
          // Op-driven boundaries reuse the op's source on the producer lane only;
          // do NOT alias the source Var to the tpop result on the consumer lane
          // (the source is the cross-lane half/full, not a renamed copy).
          if (!bm.op_driven) {
            if (auto source_var = std::dynamic_pointer_cast<const Var>(bm.source_tile)) {
              tpop_var_remap[source_var.get()] = tpop_var;
            }
          }
          tpop_var_remap[tpop_var.get()] = tpop_var;
          // tile.move boundary tpops carry no split kwarg here (assigned later by
          // SplitVectorKernel); op-driven tpops stamp the op's split now.
          auto pop_kwargs = bm.op_driven ? MakeSplitKwargs(op_split, op_lane_stride)
                                         : std::vector<std::pair<std::string, std::any>>{};
          result.push_back(std::make_shared<AssignStmt>(
              tpop_var, CreateTpop(pop_op, tpop_result_type, stmt->span_, pop_kwargs), stmt->span_));
          if (needs_post_move) {
            auto target_memory = shape_tt->memory_space_;
            INTERNAL_CHECK_SPAN(target_memory.has_value(), stmt->span_)
                << "Boundary move destination must have memory_space before post-tpop move emission";
            result.push_back(std::make_shared<AssignStmt>(
                bm.dest_var, CreateMove(tpop_var, *target_memory, bm.dest_var->GetType(), stmt->span_),
                stmt->span_));
          }
        }
        if (!stmt->leading_comments_.empty() && result.size() > first_emitted) {
          result[first_emitted] =
              StatementCommentPrepender(stmt->leading_comments_).VisitStmt(result[first_emitted]);
        }
        continue;
      }
    }

    if (affinity == skip_affinity) continue;

    // Skip original tpop statements whose results are superseded by boundary-generated tpops
    if (auto assign = std::dynamic_pointer_cast<const AssignStmt>(stmt)) {
      if (superseded_tpop_vars.count(assign->var_.get()) > 0) continue;
    }

    // GM cross-lane sync (issue #1433): on the consumer lane, emit a fence tpop
    // just before the keyed stmt. That stmt is the load itself when producer and
    // consumer share a body, or the loop/branch enclosing the load (so the fence
    // is hoisted out of the consumer loop and runs once per producer store). The
    // popped tile is unused; FinalizeTpopTfrees frees it right after. Several GM
    // dependencies may key on the same enclosing stmt, so emit every fence in the
    // vector (insertion order is preserved for a deterministic dump).
    if (auto pop_it = gm_sync_pops.find(stmt.get()); pop_it != gm_sync_pops.end()) {
      for (const auto& info : pop_it->second) {
        if (side != info.consumer_side) continue;
        auto pop_var = std::make_shared<Var>(info.token_name, info.pop_tile_type, stmt->span_);
        result.push_back(std::make_shared<AssignStmt>(
            pop_var, CreateTpop(pop_op, info.pop_tile_type, stmt->span_, /*kwargs=*/{}), stmt->span_));
      }
    }

    if (affinity == keep_affinity || affinity == CoreAffinity::SHARED) {
      result.push_back(stmt);
      // GM cross-lane sync: on the producer lane, emit the matching tpush just
      // after the store that writes the shared GM tensor.
      if (auto push_it = gm_sync_pushes.find(stmt.get());
          push_it != gm_sync_pushes.end() && side == push_it->second.producer_side) {
        result.push_back(std::make_shared<EvalStmt>(
            CreateTpush(push_op, push_it->second.push_tile, stmt->span_), stmt->span_));
      }
    } else if (affinity == CoreAffinity::MIXED) {
      // Recurse into compound statements, building pruned copies
      if (auto for_stmt = std::dynamic_pointer_cast<const ForStmt>(stmt)) {
        auto new_body =
            BuildCoreBody(side, FlattenBody(for_stmt->body_), stmt_map, boundary_moves, tpop_var_remap,
                          superseded_tpop_vars, gm_sync_pushes, gm_sync_pops, l1_dma);
        auto new_for = MutableCopy(for_stmt);
        new_for->body_ = MakeBody(new_body, for_stmt->span_);
        result.push_back(new_for);
      } else if (auto if_stmt = std::dynamic_pointer_cast<const IfStmt>(stmt)) {
        auto new_then =
            BuildCoreBody(side, FlattenBody(if_stmt->then_body_), stmt_map, boundary_moves, tpop_var_remap,
                          superseded_tpop_vars, gm_sync_pushes, gm_sync_pops, l1_dma);
        std::optional<StmtPtr> new_else;
        const auto& else_body = if_stmt->else_body_;
        if (else_body.has_value()) {
          auto new_else_stmts =
              BuildCoreBody(side, FlattenBody(*else_body), stmt_map, boundary_moves, tpop_var_remap,
                            superseded_tpop_vars, gm_sync_pushes, gm_sync_pops, l1_dma);
          new_else = MakeBody(new_else_stmts, if_stmt->span_);
        }
        auto new_if = MutableCopy(if_stmt);
        new_if->then_body_ = MakeBody(new_then, if_stmt->span_);
        new_if->else_body_ = new_else;
        result.push_back(new_if);
      } else if (auto while_stmt = std::dynamic_pointer_cast<const WhileStmt>(stmt)) {
        auto new_body =
            BuildCoreBody(side, FlattenBody(while_stmt->body_), stmt_map, boundary_moves, tpop_var_remap,
                          superseded_tpop_vars, gm_sync_pushes, gm_sync_pops, l1_dma);
        auto new_while = MutableCopy(while_stmt);
        new_while->body_ = MakeBody(new_body, while_stmt->span_);
        result.push_back(new_while);
      } else {
        result.push_back(stmt);  // Unknown compound, include as-is
      }
    }
  }

  return result;
}

// ============================================================================
// Cross-half GM tensor reference repair (split_aiv GM produce/consume)
// ============================================================================
//
// A GM tensor written inside one lane (e.g. an AIV vector tile.store) and
// consumed on the other lane (e.g. an AIC cube matmul) of the SAME mixed InCore
// function leaves a fresh SSA *version* of that tensor dangling on the consuming
// lane: straight-line "<t>__tile" (tile.store result), loop "<t>__rv" (ForStmt
// return_var), or conditional "<t>__phi" (IfStmt phi return_var). The version is
// defined only on the producing lane, so after the split the consumer body
// references a Var it neither defines nor receives as a param — printed with the
// "__FREE_VAR" marker and rejected by PTO codegen's GetOrCreateTensorView. We
// repoint each such reference onto the shared base parameter both lanes carry.

/// Build a GM tensor "origin" map over `stmts`: each Var that ultimately derives
/// from a function parameter is mapped to that parameter.
///
/// MUST be built from the ORIGINAL (pre-DeepClone) body. The finalized AIC/AIV
/// bodies still reference the original Var pointers at the call site (DeepClone
/// has not run yet), so a single map serves both lanes. Building it from a
/// finalized per-lane body would silently disable the IfStmt-phi case, whose
/// IfStmt/yields FinalizeSplitCoreBody may already have stripped.
///
/// Propagation rules:
///   * AssignStmt: lhs inherits its value Var's origin; for tile.store the lhs
///     (a fresh tensor version) inherits the origin of the store DESTINATION
///     (args_[2]).
///   * SimtLaunchStmt: each Tensor result inherits its mapped writable argument's
///     origin. Tile results retain value semantics and are not GM aliases.
///   * ForStmt / WhileStmt: iter_arg inherits its init's origin; return_var[i]
///     inherits iter_arg[i]'s origin.
///   * IfStmt phi: return_var[i] inherits the origin that BOTH branches'
///     positional yield value[i] resolve to. If the branches disagree, a branch
///     lacks a positional yield, or a yield value has no known origin, the
///     return_var is left unmapped — conservative, since only an in-place GM
///     tensor version yields a single agreed origin (an if-without-else has
///     already been given a synthesized else yielding the incoming version).
std::unordered_map<const Var*, const Var*> BuildGmOriginMap(
    const std::vector<StmtPtr>& stmts, const std::vector<VarPtr>& params,
    std::unordered_set<const Var*>& simt_written_params) {
  std::unordered_map<const Var*, const Var*> origin_map;
  for (const auto& param : params) {
    origin_map[param.get()] = param.get();
  }

  auto propagate_from_expr = [&](const Var* dest, const ExprPtr& src_expr) {
    if (auto src_var = std::dynamic_pointer_cast<const Var>(src_expr)) {
      auto it = origin_map.find(src_var.get());
      if (it != origin_map.end()) {
        origin_map[dest] = it->second;
      }
    }
  };

  // Origin of the positional yield value `i` at the trailing YieldStmt of
  // `body` (the loop-exit / branch value producer). Returns nullptr when `body`
  // has no positional yield `i` or the yielded value is not an origin-known
  // Var — leaving the consumer unmapped (conservative). Shared by For/While
  // (loop return_var) and If (phi return_var): a return var IS the yielded
  // value, so its origin must follow the yield, not the iter_arg's init.
  auto yield_origin = [&](const StmtPtr& body, size_t i) -> const Var* {
    YieldStmtPtr y = transform_utils::GetLastYieldStmt(body);
    if (!y || i >= y->value_.size()) return nullptr;
    auto v = std::dynamic_pointer_cast<const Var>(y->value_[i]);
    if (!v) return nullptr;
    auto it = origin_map.find(v.get());
    return (it != origin_map.end()) ? it->second : nullptr;
  };

  std::function<void(const std::vector<StmtPtr>&)> walk_origins;
  walk_origins = [&](const std::vector<StmtPtr>& ss) {
    for (const auto& stmt : ss) {
      if (auto assign = std::dynamic_pointer_cast<const AssignStmt>(stmt)) {
        const Var* lhs = assign->var_.get();
        if (auto call = std::dynamic_pointer_cast<const Call>(assign->value_)) {
          if (IsOp(call, "tile.store") && call->args_.size() >= 3) {
            propagate_from_expr(lhs, call->args_[2]);
            continue;
          }
        }
        propagate_from_expr(lhs, assign->value_);
      } else if (auto launch = As<SimtLaunchStmt>(stmt)) {
        for (size_t i = 0; i < launch->results_.size(); ++i) {
          if (As<TensorType>(launch->results_[i]->GetType())) {
            propagate_from_expr(launch->results_[i].get(), launch->args_[launch->result_param_indices_[i]]);
            auto origin = origin_map.find(launch->results_[i].get());
            if (origin != origin_map.end()) simt_written_params.insert(origin->second);
          }
        }
      } else if (auto for_stmt = std::dynamic_pointer_cast<const ForStmt>(stmt)) {
        // iter_args inherit their init origin so in-body uses resolve; the
        // post-loop return_var is the trailing yielded value, so key its origin
        // off the yield (unresolved if the loop rebinds the carried tensor to an
        // unknown / different origin).
        for (const auto& ia : for_stmt->iter_args_) {
          propagate_from_expr(ia.get(), ia->initValue_);
        }
        walk_origins(FlattenBody(for_stmt->body_));
        for (size_t i = 0; i < for_stmt->return_vars_.size(); ++i) {
          if (const Var* o = yield_origin(for_stmt->body_, i)) {
            origin_map[for_stmt->return_vars_[i].get()] = o;
          }
        }
      } else if (auto while_stmt = std::dynamic_pointer_cast<const WhileStmt>(stmt)) {
        for (const auto& ia : while_stmt->iter_args_) {
          propagate_from_expr(ia.get(), ia->initValue_);
        }
        walk_origins(FlattenBody(while_stmt->body_));
        for (size_t i = 0; i < while_stmt->return_vars_.size(); ++i) {
          if (const Var* o = yield_origin(while_stmt->body_, i)) {
            origin_map[while_stmt->return_vars_[i].get()] = o;
          }
        }
      } else if (auto if_stmt = std::dynamic_pointer_cast<const IfStmt>(stmt)) {
        // Recurse FIRST so inner phi / loop / assign origins (incl. phi-of-phi)
        // are resolved before this IfStmt's trailing yields are read.
        walk_origins(FlattenBody(if_stmt->then_body_));
        if (if_stmt->else_body_.has_value()) {
          walk_origins(FlattenBody(if_stmt->else_body_.value()));
        }
        // Phi return_vars inherit the origin both branches' positional yields
        // agree on; disagreement / unknown origin / missing else leaves it
        // unmapped (conservative).
        for (size_t i = 0; i < if_stmt->return_vars_.size(); ++i) {
          const Var* then_origin = yield_origin(if_stmt->then_body_, i);
          const Var* else_origin =
              if_stmt->else_body_.has_value() ? yield_origin(if_stmt->else_body_.value(), i) : nullptr;
          if (then_origin != nullptr && then_origin == else_origin) {
            origin_map[if_stmt->return_vars_[i].get()] = then_origin;
          }
        }
      } else if (auto seq = std::dynamic_pointer_cast<const SeqStmts>(stmt)) {
        walk_origins(seq->stmts_);
      }
    }
  };
  walk_origins(stmts);
  return origin_map;
}

/// Repoint cross-half dangling GM-tensor references in `body_stmt` onto the
/// shared base parameter. For every Var referenced in the body but (a) not
/// defined there, (b) not already in `side_clone_map` (so params and
/// boundary-tpop remaps take precedence), and (c) whose origin per `origin_map`
/// is an Out/InOut or SIMT-written parameter, seed `side_clone_map[ref] = <that side's fresh
/// param>`. The subsequent DeepClone then rewrites the use onto the shared
/// parameter. Symmetric for AIC and AIV. Deterministic: dangling refs are
/// processed in GetSortedVarRefs order.
void RemapDanglingGmRefsToParam(const StmtPtr& body_stmt,
                                std::unordered_map<const Var*, ExprPtr>& side_clone_map,
                                const std::unordered_map<const Var*, const Var*>& origin_map,
                                const std::unordered_set<const Var*>& simt_written_params,
                                const FunctionPtr& func) {
  // VarDefUseCollector gathers both defs and uses in a single pass, so one
  // instance yields var_defs and GetAllVarRefs() — no second traversal.
  var_collectors::VarDefUseCollector collector;
  collector.VisitStmt(body_stmt);

  // Declared Out/InOut params and proven SIMT writes are cross-lane output
  // writebacks. Precompute the set so the per-ref test is a
  // hash lookup, not a scan of func->params_ — keeps the loop O(R) rather than
  // O(R*P).
  std::unordered_set<const Var*> out_or_inout_params;
  // DeriveCallDirections runs later, so a SIMT-written Tensor can still have an
  // In annotation here. Its launch result mapping already proves the writeback.
  out_or_inout_params.insert(simt_written_params.begin(), simt_written_params.end());
  for (size_t idx = 0; idx < func->params_.size() && idx < func->param_directions_.size(); ++idx) {
    if (func->param_directions_[idx] != ParamDirection::In) {
      out_or_inout_params.insert(func->params_[idx].get());
    }
  }

  auto all_refs = var_collectors::GetSortedVarRefs(collector.GetAllVarRefs());
  for (const Var* ref_ptr : all_refs) {
    if (!ref_ptr || collector.var_defs.count(ref_ptr) || side_clone_map.count(ref_ptr)) {
      continue;
    }
    auto origin_it = origin_map.find(ref_ptr);
    if (origin_it == origin_map.end()) continue;
    const Var* origin_param = origin_it->second;
    if (out_or_inout_params.count(origin_param) == 0) continue;
    auto param_it = side_clone_map.find(origin_param);
    if (param_it != side_clone_map.end()) {
      side_clone_map[ref_ptr] = param_it->second;
    }
  }
}

// ============================================================================
// Main Expansion Logic
// ============================================================================

// Resolve a complete old->fresh parameter map before handing it to DeepClone.
// DeepClone substitutes seeded Vars verbatim; it cannot repair a fresh tensor
// parameter whose type still references an original scalar. IRMutator resolves
// those type dependencies transitively, including forward parameter references.
class ParameterTypeRemapper : public IRMutator {
 public:
  explicit ParameterTypeRemapper(const std::unordered_map<const Var*, ExprPtr>& param_map) {
    var_remap_.insert(param_map.begin(), param_map.end());
  }
};

// Validate the complete body before partitioning: a SHARED loop/branch can be
// copied as a whole, so checking only leaf statements while splitting misses
// nested unpinned events. This fixed traversal remains linear in the body size.
class NamedEventPlacementValidator : public IRVisitor {
 protected:
  void VisitExpr_(const CallPtr& call) override {
    if (IsOp(call, "system.set_intra_block") || IsOp(call, "system.wait_intra_block")) {
      CHECK_SPAN(call->HasKwarg("core_type"), call->span_)
          << call->op_->name_ << " in a mixed kernel requires core_type=KernelType.AIC or "
          << "KernelType.AIV; an unpinned named event cannot be duplicated";
    }
    IRVisitor::VisitExpr_(call);
  }
};

class OutlinedPipeBufferRewriter : public IRMutator {
 public:
  OutlinedPipeBufferRewriter(const std::unordered_set<const Var*>& peer_buffers,
                             const var_collectors::VarDefUseCollector& uses, const std::string& peer_name)
      : peer_buffers_(peer_buffers), uses_(uses), peer_name_(peer_name) {}

 protected:
  StmtPtr VisitStmt_(const AssignStmtPtr& assign) override {
    auto call = As<Call>(assign->value_);
    const bool is_import = IsOp(call, "system.import_peer_buffer");
    if (!is_import && !IsOp(call, "system.reserve_buffer")) return assign;
    if (peer_buffers_.count(assign->var_.get()) && !uses_.var_uses.count(assign->var_.get())) {
      return MakeBody({}, assign->span_);
    }
    if (!is_import || !call->GetKwarg<std::string>("peer_func", "").empty()) return assign;

    auto updated = MutableCopy(call);
    auto& kwargs = updated->kwargs_;
    kwargs.erase(std::remove_if(kwargs.begin(), kwargs.end(),
                                [](const auto& entry) { return entry.first == "peer_func"; }),
                 kwargs.end());
    kwargs.emplace_back("peer_func", peer_name_);
    auto rebound = MutableCopy(assign);
    rebound->value_ = updated;
    return rebound;
  }

 private:
  const std::unordered_set<const Var*>& peer_buffers_;
  const var_collectors::VarDefUseCollector& uses_;
  const std::string& peer_name_;
};

// Affinity analysis can copy authored pipe buffers to both peers. Keep each
// declaration where it is used and resolve omitted import peers in the same
// recursive walk, including pipe setup inside control flow.
void RewriteOutlinedPipeBuffers(std::vector<StmtPtr>& body, const std::vector<StmtPtr>& peer,
                                CoreSide peer_side, const std::string& peer_name) {
  if (body.empty()) return;

  std::unordered_set<const Var*> peer_buffers;
  const auto initializer = core_side_ops::InitializePipeOp(peer_side);
  for (const auto& call : cross_core_pipe::CollectPipeInitializers(peer)) {
    if (!IsOp(call, initializer)) continue;
    for (const auto& arg : call->args_) {
      if (auto var = AsVarLike(arg)) peer_buffers.insert(var.get());
    }
  }

  var_collectors::VarDefUseCollector uses;
  if (!peer_buffers.empty()) {
    for (const auto& stmt : body) uses.VisitStmt(stmt);
  }
  OutlinedPipeBufferRewriter rewriter(peer_buffers, uses, peer_name);
  body = FlattenBody(rewriter.VisitStmt(MakeBody(body, body.front()->span_)));
}

struct ExpandedKernel {
  FunctionPtr aic_func;
  FunctionPtr aiv_func;
  std::optional<FunctionPtr> group_func;  // nullopt when existing Group caller will be rewritten
};

ExpandedKernel ExpandMixedFunction(const FunctionPtr& func, bool create_group, const AivPlacement& placement,
                                   bool had_regions, const ProgramPtr& program) {
  NamedEventPlacementValidator().VisitStmt(func->body_);
  // Custom pipelines may call this pass without LowerAutoVectorSplit. Do not
  // let retired mixed AUTO metadata reach the standalone AIV/AIC halving path.
  const auto split_mode = func->GetSplitMode();
  CHECK_SPAN(had_regions || func->GetAttr<bool>(kAttrSplitAiv, false) || !split_mode ||
                 *split_mode == SplitMode::None,
             func->span_)
      << "Implicit AIV splitting is no longer supported in mixed kernel '" << func->name_
      << "'. Use pl.split_aiv with explicit pl.aiv_shard / pl.aic_gather and per-lane offsets.";

  // Whole-function transpose-split hazard: BACKSTOP only.
  //
  // The AUTHORING report moved to LowerAutoVectorSplit (pass 23), which reaches
  // the pure-vector pl.split functions too and can name both fix directions. But
  // this pass is documented as directly invocable after InferTileMemorySpace
  // ("building a custom pass pipeline"), and a bare pass call does not enforce
  // `required` properties — only PassPipeline does. So a caller who skips pass 23
  // lands here with AivSplitLoweredValid unmet, and without this guard the kernel
  // expands silently and SplitVectorKernel mis-shapes it.
  //
  // Internal rather than user-facing: the failure is an unmet pass prerequisite,
  // not something about the kernel the author can read off their source. The
  // message says which step was skipped instead of offering authoring advice.
  //
  // Regions carry their own per-mode check in the AivSplitValid verifier (l), and
  // a multi-mode function has no single GetSplitMode() for this whole-function
  // form to read, so regions are skipped here exactly as before.
  if (!had_regions) {
    if (auto mode = func->GetSplitMode(); mode.has_value() && *mode != SplitMode::None) {
      const int split_dim = split_axis::SplitDimension(*mode);
      auto hazard = split_axis::FindTransposeSplitHazard(func->body_, split_dim);
      if (hazard.call) {
        INTERNAL_CHECK_SPAN(false, hazard.call->span_)
            << "Internal error: kernel '" << func->name_ << "' carries split mode "
            << (split_dim == 0 ? "UP_DOWN" : "LEFT_RIGHT")
            << " and a tile.transpose that swaps the split axis (dim " << split_dim
            << "), which LowerAutoVectorSplit rejects — this IR did not pass that step, so "
               "AivSplitLoweredValid does not hold";
      }
    }
  }

  const bool needs_dual_aiv_dispatch =
      PassContext::CurrentBackend()
          ->RequireExtension<backend::AscendTargetSpec>()
          .kernel_abi.requires_no_split_dual_aiv_dispatch &&
      (!func->GetSplitMode().has_value() || *func->GetSplitMode() == SplitMode::None);

  auto stmts = FlattenBody(func->body_);

  // Pre-scan for tpop result vars and their defining calls. Needed for
  // (1) affinity analysis — avoid misclassifying tile.move from tpop results
  // as cross-core boundaries, and (2) boundary-move kwarg propagation — carry
  // split=1 etc. from the original tpop onto its boundary-generated replacement.
  auto tpop_defs = CollectTpopDefs(stmts);

  // Recursive affinity analysis (descends into ForStmt/IfStmt/WhileStmt)
  std::unordered_map<const Stmt*, CoreAffinity> stmt_map;
  std::unordered_map<const Var*, CoreAffinity> var_affinity;
  std::unordered_map<const Var*, ExprPtr> simt_gm_aliases;
  AnalyzeStmtsAffinity(stmts, stmt_map, var_affinity, tpop_defs, placement, &simt_gm_aliases);

  std::unordered_set<const Var*> aiv_store_seeds;
  const bool gm_pipe =
      PassContext::CurrentBackend()->RequireExtension<backend::AscendCrossCoreSpec>().requires_gm_pipe_buffer;
  if (!gm_pipe) {
    stmts = PromoteDirectC2VData(stmts, stmt_map, had_regions || func->GetAttr<bool>(kAttrSplitAiv, false),
                                 func->params_, aiv_store_seeds);
    tpop_defs = CollectTpopDefs(stmts);
    stmt_map.clear();
    var_affinity.clear();
    simt_gm_aliases.clear();
    AnalyzeStmtsAffinity(stmts, stmt_map, var_affinity, tpop_defs, placement, &simt_gm_aliases);
  }

  std::map<const Stmt*, CVBoundaryMove> boundary_moves;
  CollectCVBoundaryMoves(stmts, boundary_moves, tpop_defs);
  const auto l1_dma =
      PlanL1Dma(func, boundary_moves,
                needs_dual_aiv_dispatch || had_regions || func->GetAttr<bool>(kAttrSplitAiv, false) ||
                    func->GetAttr<bool>(kAttrDualAivDispatch, false));
  const std::string aic_name = func->name_ + "_aic";
  const std::string aiv_name = func->name_ + "_aiv";
  const std::string dma_buffer_name = func->name_ + "_l1_dma_slots";

  // Detect GM-mediated cross-lane store/load dependencies (issue #1433) that
  // CollectCVBoundaryMoves misses, and schedule a tpush/tpop fence for each.
  std::map<const Stmt*, GmSyncPush> gm_sync_pushes;
  std::map<const Stmt*, std::vector<GmSyncPop>> gm_sync_pops;
  if (gm_pipe) {
    CollectGmCrossLaneSyncs(stmts, stmt_map, gm_sync_pushes, gm_sync_pops);
  }

  // Build definition map from original body for init value fixup (#533)
  std::unordered_map<const Var*, StmtPtr> original_def_map;
  BuildDefMap(stmts, original_def_map);

  // The op-name-derived push lane must agree with where the operand is actually
  // produced, or the pushing lane's body would reference a value it never
  // defines. Checked before either body is built, so the failure names the
  // user's boundary op instead of surfacing in codegen.
  CheckOpDrivenBoundaryOperands(stmts, boundary_moves, var_affinity, original_def_map, placement);

  // Boundary-generated tpops never reuse the source-tpop Var (CollectCVBoundaryMoves
  // skips moves whose source comes from a tpop), so no original-tpop statements need
  // to be suppressed. Keep the set empty so BuildCoreBody's tpop-superseded check is
  // a no-op in this code path; the structure is preserved in case future work
  // reintroduces source-tpop reuse.
  std::unordered_set<const Var*> superseded_tpop_vars;

  // Build AIC body (recursive — handles MIXED compound stmts)
  std::unordered_map<const Var*, VarPtr> aic_tpop_remap;
  auto aic_stmts = BuildCoreBody(CoreSide::AIC, stmts, stmt_map, boundary_moves, aic_tpop_remap,
                                 superseded_tpop_vars, gm_sync_pushes, gm_sync_pops, l1_dma);

  // Remove ReturnStmt from AIC (AIC doesn't return values)
  std::vector<StmtPtr> aic_stmts_no_return;
  for (const auto& s : aic_stmts) {
    if (!std::dynamic_pointer_cast<const ReturnStmt>(s)) {
      aic_stmts_no_return.push_back(s);
    }
  }
  // Do this before dead-code and loop/phi cleanup: a view used only by a
  // launch result would otherwise be deleted, and its shape/strides cannot
  // be recovered by replacing the result with the raw base parameter later.
  if (!simt_gm_aliases.empty()) {
    aic_stmts_no_return =
        FlattenBody(transform_utils::Substitute(MakeBody(aic_stmts_no_return, func->span_), simt_gm_aliases));
  }
  // tpop_var_remap keys are originally-defined Vars whose producers got
  // replaced on this side by a boundary tpop. A later DeepClone seeded with
  // `tpop_var_remap` substitutes them with valid in-scope Vars, so they are
  // not truly dangling. Pass the keys to FinalizeSplitCoreBody so its
  // StripDanglingIfReturnVars phase doesn't drop IfStmt return_vars whose
  // yields reference those Vars.
  auto remap_keys = [](const std::unordered_map<const Var*, VarPtr>& m) {
    std::unordered_set<const Var*> keys;
    keys.reserve(m.size());
    for (const auto& kv : m) keys.insert(kv.first);
    return keys;
  };
  // `func->params_`: both split bodies still reference the original function's
  // Var pointers at this point (DeepClone has not run yet), so the source
  // signature is what makes a yield of a parameter resolvable on either lane.
  auto aic_final = FinalizeTpopTfrees(
      FinalizeSplitCoreBody(aic_stmts_no_return, original_def_map, remap_keys(aic_tpop_remap), func->params_),
      CoreSide::AIC, aic_tpop_remap, program);

  // Build AIV body (recursive — handles MIXED compound stmts)
  std::unordered_map<const Var*, VarPtr> aiv_tpop_remap;
  auto aiv_stmts = BuildCoreBody(CoreSide::AIV, stmts, stmt_map, boundary_moves, aiv_tpop_remap,
                                 superseded_tpop_vars, gm_sync_pushes, gm_sync_pops, l1_dma);
  // Repair may restore a plain alias used by a loop. Stop at the proven Cube
  // store result: the AIV clone below binds that result to the output parameter.
  auto aiv_defined = remap_keys(aiv_tpop_remap);
  aiv_defined.insert(aiv_store_seeds.begin(), aiv_store_seeds.end());
  // An initializer can also be an arbitrary tensor expression. If its handle
  // was not proven above, restoring the Cube store would repeat its GM effect.
  auto validate_aiv_restore = [&](const StmtPtr& def) {
    if (gm_pipe || stmt_map.at(def.get()) != CoreAffinity::CUBE) return;
    const auto assign = As<AssignStmt>(def);
    CHECK_SPAN(!assign || !IsOp(As<Call>(assign->value_), "tile.store"), def->span_)
        << "Cannot restore a Cube store for an AIV loop initializer; "
        << "use a directly carried output handle or explicit AIC/AIV kernels";
  };
  auto aiv_final = FinalizeTpopTfrees(
      FinalizeSplitCoreBody(aiv_stmts, original_def_map, aiv_defined, func->params_, validate_aiv_restore),
      CoreSide::AIV, aiv_tpop_remap, program);

  const auto options = cross_core_pipe::CollectMixedPipePtoasOptions(func->body_);
  auto core_attrs = func->attrs_;
  auto apply_ptoas_option = [&](const char* attr, bool aic_requested, bool aiv_requested) {
    CHECK_SPAN(aic_requested == aiv_requested, func->span_)
        << "Mixed kernel initializers must agree on " << attr;
    if (!aic_requested) return;
    auto existing = std::find_if(core_attrs.begin(), core_attrs.end(),
                                 [attr](const auto& entry) { return entry.first == attr; });
    if (existing == core_attrs.end()) {
      core_attrs.emplace_back(attr, true);
    } else {
      existing->second = true;
    }
  };
  apply_ptoas_option(kAttrPtoasPlanMemory, options.aic.plan_memory, options.aiv.plan_memory);
  apply_ptoas_option(cross_core_pipe::kAttrPtoasBufferIdSync, options.aic.buffer_id_sync,
                     options.aiv.buffer_id_sync);

  // Every explicit split-reshape op must have been folded into a cross-core
  // tpush/tpop boundary on both lanes. A survivor means the boundary machinery
  // failed to recognise it — fail loudly here, not later in codegen.
  AssertNoSplitReshapeSurvives(aic_final, func->name_ + "_aic");
  AssertNoSplitReshapeSurvives(aiv_final, func->name_ + "_aiv");

  RewriteOutlinedPipeBuffers(aic_final, aiv_final, CoreSide::AIV, aiv_name);
  RewriteOutlinedPipeBuffers(aiv_final, aic_final, CoreSide::AIC, aic_name);
  // Pipe depths from pl.cross_core_slot, propagated as function attrs by the
  // outliner. Omission preserves the default transport depth and local footprint.
  std::optional<int> slot_num_override =
      func->HasAttr("slot_num") ? std::optional<int>(func->GetAttr<int>("slot_num", 0)) : std::nullopt;
  std::optional<int> local_slot_num_override =
      func->HasAttr("local_slot_num") ? std::optional<int>(func->GetAttr<int>("local_slot_num", 0))
                                      : std::nullopt;
  const bool explicit_c2v_layout =
      std::any_of(boundary_moves.begin(), boundary_moves.end(), [&](const auto& entry) {
        const auto& [stmt, move] = entry;
        if (move.op_driven || move.direction != CVDirection::CUBE_TO_VECTOR) return false;
        if (l1_dma.boundaries.count(stmt) != 0) return false;
        const auto* assign = dynamic_cast<const AssignStmt*>(stmt);
        const auto call = assign ? As<Call>(assign->value_) : nullptr;
        if (!call || (!call->HasKwarg("blayout") && !call->HasKwarg("slayout"))) return false;
        const auto tile = As<TileType>(move.result_type);
        if (!tile) return false;
        const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
        return view.blayout != TileLayout::row_major || view.slayout != TileLayout::none_box;
      });
  auto automatic_pipe_setup =
      BuildAutomaticPipeSetup(func->name_, aic_name, aiv_name, aic_final, aiv_final, slot_num_override,
                              local_slot_num_override, explicit_c2v_layout, func->span_);
  aic_final = PrependPipeSetup(automatic_pipe_setup.aic_stmts, aic_final);
  // Keep a leading get_subblock_idx binding (injected by the auto pl.split
  // LowerAutoVectorSplit path) above the pipe setup, matching the standalone
  // split_aiv SplitVectorKernel placement for byte-identical output.
  aiv_final = PrependPipeSetupKeepingSubblockIdx(automatic_pipe_setup.aiv_stmts, aiv_final);
  if (l1_dma.producer_buffer) {
    L1DmaSignalUsage usage(func->span_);
    for (const auto& stmt : aic_final) usage.VisitStmt(stmt);
    for (const auto& stmt : aiv_final) usage.VisitStmt(stmt);
    const auto [ready, released] = usage.Allocate();
    AssignL1DmaSignals assign(ready, released);
    for (auto& stmt : aic_final) stmt = assign.VisitStmt(stmt);
    for (auto& stmt : aiv_final) stmt = assign.VisitStmt(stmt);
    // Bind the scratch after automatic FIFO setup is planned. It is dedicated
    // to DMA and must not be mistaken for a user-supplied FIFO buffer.
    auto imported = cross_core_pipe::CreateImportPeerBuffer(dma_buffer_name, aiv_name, func->span_);
    auto reserved = cross_core_pipe::CreateReserveBuffer(dma_buffer_name, l1_dma.capacity, func->span_);
    aic_final = PrependPipeSetup(
        {std::make_shared<AssignStmt>(l1_dma.producer_buffer, imported, func->span_)}, aic_final);
    aiv_final = PrependPipeSetupKeepingSubblockIdx(
        {std::make_shared<AssignStmt>(l1_dma.consumer_buffer, reserved, func->span_)}, aiv_final);
  }

  // Seed every parameter first, then publish the final type-remapped identities.
  // Both the signature and DeepClone must use these exact final Var objects.
  auto make_param_map = [&]() {
    std::unordered_map<const Var*, ExprPtr> param_map;
    std::vector<VarPtr> fresh_params;
    for (const auto& var : func->params_) {
      auto fresh = std::make_shared<Var>(var->name_hint_, var->GetType(), func->span_);
      fresh_params.push_back(fresh);
      param_map[var.get()] = fresh;
    }
    ParameterTypeRemapper remapper(param_map);
    for (size_t i = 0; i < func->params_.size(); ++i) {
      auto fresh = As<Var>(remapper.VisitExpr(func->params_[i]));
      INTERNAL_CHECK_SPAN(fresh != nullptr, func->span_)
          << "Internal error: cloned parameter remapped to a non-Var expression";
      fresh_params[i] = fresh;
      param_map[func->params_[i].get()] = std::move(fresh);
    }
    return std::make_pair(fresh_params, param_map);
  };

  auto remap_return_types = [&](const std::unordered_map<const Var*, ExprPtr>& param_map) {
    CallShapeInstantiation remapper(param_map);
    std::vector<TypePtr> types;
    types.reserve(func->return_types_.size());
    for (const auto& type : func->return_types_) types.push_back(remapper.InstantiateType(type));
    return types;
  };

  // Rewrite the vars a boundary tpop replaced (the op result / the move source)
  // onto that tpop's own Var, in the lane body, BEFORE the clone.
  //
  // This used to be seeded into the DeepClone map instead, which additionally
  // needed `clone_map[tpop_var] = tpop_var` so the AssignStmt DefField did not
  // mint a THIRD identity. That self-seed is what made it wrong: DeepClone skips
  // RemapType for an already-mapped Var (deep_clone_utils.cpp `CloneVar`), so a
  // tpop Var whose TileType embeds a body-local Var kept pointing at the
  // PRE-clone one while the definition itself got a fresh clone — a dangling
  // cross-reference that fails UseAfterDef. A `pl.split_aiv` boundary is exactly
  // that shape: LocalizeExplicitBoundaryValid writes the lane's `valid_shape`
  // as an expression over the region's own `aiv_id = tile.get_subblock_idx()`
  // binding, and BuildCoreBody copies it onto the tpop result type.
  //
  // Substituting first leaves the body referencing only `tpop_var`, so DeepClone
  // treats it as an ordinary local: one fresh clone at its definition site, with
  // its type remapped along with everything else.
  auto apply_tpop_remap = [](const StmtPtr& body_stmt,
                             const std::unordered_map<const Var*, VarPtr>& tpop_remap) {
    std::unordered_map<const Var*, VarPtr> subst;
    for (const auto& [orig_ptr, tpop_var] : tpop_remap) {
      // A tpop Var maps to itself in `tpop_remap` (it is registered there so
      // FinalizeTpopTfrees can find it); substituting it onto itself is a no-op
      // that only costs a cycle check.
      if (orig_ptr == tpop_var.get()) continue;
      subst[orig_ptr] = tpop_var;
    }
    return subst.empty() ? body_stmt : transform_utils::Substitute(body_stmt, subst);
  };

  // Shared GM tensor origin map (used by both lanes). Built from the ORIGINAL
  // body: its Var pointers are exactly those the finalized AIC/AIV bodies still
  // reference here, because DeepClone — which mints fresh Vars — has not run
  // yet. One map repoints dangling cross-lane GM references on either side,
  // including the IfStmt phi propagation.
  std::unordered_set<const Var*> simt_written_params;
  auto gm_origin_map = BuildGmOriginMap(stmts, func->params_, simt_written_params);

  // Create AIC function with deep clone (fresh Vars for all params and locals)
  auto [aic_params, aic_map] = make_param_map();
  // Repoint AIC-lane references to GM tensor versions written on the AIV lane
  // (e.g. a vector tile.store feeding a cube matmul consumer) onto the shared
  // base parameter; otherwise the cube consumer references an unbound free Var
  // and PTO codegen cannot resolve its tensor view. Runs AFTER apply_tpop_remap
  // so boundary-tpop results are already bound to their tpop Var (and therefore
  // defined in the body, which this skips) and BEFORE the clone so DeepClone
  // applies the repoint.
  auto aic_body_stmt = apply_tpop_remap(MakeBody(aic_final, func->span_), aic_tpop_remap);
  RemapDanglingGmRefsToParam(aic_body_stmt, aic_map, gm_origin_map, simt_written_params, func);
  auto [aic_cloned_body, aic_clone_map_unused] = DeepClone(aic_body_stmt, aic_map);
  (void)aic_clone_map_unused;
  auto aic_func = std::make_shared<Function>(aic_name, aic_params, func->param_directions_,
                                             std::vector<TypePtr>{}, aic_cloned_body, func->span_,
                                             FunctionType::AIC, std::nullopt, std::nullopt, core_attrs);

  // Create AIV function with deep clone (fresh Vars for all params and locals,
  // ensuring no shared Var pointers with AIC for structural equality)
  auto [aiv_params, aiv_map] = make_param_map();
  auto aiv_body_stmt = apply_tpop_remap(MakeBody(aiv_final, func->span_), aiv_tpop_remap);

  // Map dangling tile.store result vars to the store destination's fresh param.
  // When a tile.store is on the AIC side, its result var is stripped from the AIV body,
  // but the var may still be referenced (e.g., in a ReturnStmt). Remap those dangling
  // references to the fresh parameter corresponding to the store's output tensor.
  {
    // Collect all vars defined in the AIV body
    var_collectors::VarDefUseCollector aiv_def_collector;
    aiv_def_collector.VisitStmt(aiv_body_stmt);

    // Scan original body recursively for tile.store AssignStmts
    std::vector<std::shared_ptr<const AssignStmt>> original_assigns;
    dce::CollectAllAssignStmts(stmts, original_assigns);
    for (const auto& assign : original_assigns) {
      auto call = std::dynamic_pointer_cast<const Call>(assign->value_);
      if (!call || !call->op_) continue;
      auto opnode = std::dynamic_pointer_cast<const Op>(call->op_);
      if (!opnode || !IsOp(opnode, "tile.store")) continue;
      if (call->args_.size() < 3) continue;

      // Check if the result var is NOT defined in the AIV body
      const Var* result_ptr = assign->var_.get();
      if (aiv_def_collector.var_defs.count(result_ptr)) continue;

      // Map the dangling result var to the fresh param for the store destination
      auto dest_var = std::dynamic_pointer_cast<const Var>(call->args_[2]);
      if (!dest_var) continue;

      // Find the fresh param that corresponds to the destination tensor
      auto param_it = aiv_map.find(dest_var.get());
      if (param_it != aiv_map.end()) {
        aiv_map[result_ptr] = param_it->second;
      }
    }

    // Also repoint any undefined SSA versions of output parameters that survive
    // in the AIV body — phi ("__phi"), loop ("__rv"), and store ("__tile")
    // versions of a GM tensor written on the AIC lane and consumed here. Uses
    // the shared GM origin map (with IfStmt-phi propagation) and the symmetric
    // repoint helper also applied to the AIC lane. Refs already in aiv_map (the
    // tile.store-result block above, params) and refs defined in the body (every
    // boundary tpop result, bound by apply_tpop_remap) are skipped, so this is
    // purely additive over prior AIV behavior.
    RemapDanglingGmRefsToParam(aiv_body_stmt, aiv_map, gm_origin_map, simt_written_params, func);
  }

  auto [aiv_cloned_body, aiv_clone_map_unused] = DeepClone(aiv_body_stmt, aiv_map);
  (void)aiv_clone_map_unused;
  auto aiv_attrs = std::move(core_attrs);
  if (needs_dual_aiv_dispatch || (!l1_dma.boundaries.empty() && l1_dma.dual)) {
    aiv_attrs.erase(std::remove_if(aiv_attrs.begin(), aiv_attrs.end(),
                                   [](const auto& kv) { return kv.first == kAttrDualAivDispatch; }),
                    aiv_attrs.end());
    aiv_attrs.emplace_back(kAttrDualAivDispatch, true);
  }
  auto aiv_func = std::make_shared<Function>(aiv_name, aiv_params, func->param_directions_,
                                             remap_return_types(aiv_map), aiv_cloned_body, func->span_,
                                             FunctionType::AIV, std::nullopt, std::nullopt, aiv_attrs);

  if (!create_group) {
    return {aic_func, aiv_func, std::nullopt};
  }

  // Create Group function: calls AIC then AIV, returns AIV result
  std::string group_name = func->name_;  // Group replaces the original

  // Create fresh parameters for the group function
  auto [group_params, group_map] = make_param_map();
  // The call result lives in the Group caller's coordinates, not the AIV's.
  auto group_return_types = remap_return_types(group_map);

  // Build call args from group params
  std::vector<ExprPtr> call_args(group_params.begin(), group_params.end());

  // AIC call (no return value)
  auto aic_gvar = std::make_shared<GlobalVar>(aic_name);
  auto aic_call = std::make_shared<Call>(aic_gvar, call_args, func->span_);
  auto aic_eval = std::make_shared<EvalStmt>(aic_call, func->span_);

  // AIV call (returns result)
  auto aiv_gvar = std::make_shared<GlobalVar>(aiv_name);
  auto aiv_return_type = MakeCallResultType(group_return_types);
  auto aiv_call = std::make_shared<Call>(aiv_gvar, call_args, aiv_return_type, func->span_);

  // Build group body
  std::vector<StmtPtr> group_stmts;
  group_stmts.push_back(aic_eval);

  if (func->return_types_.empty()) {
    group_stmts.push_back(std::make_shared<EvalStmt>(aiv_call, func->span_));
  } else {
    // Return the group params the kernel's returns write through (group_params
    // is positionally 1:1 with func->params_). Explicit param returns keep the
    // return->param mapping a pointer-identity lookup for orchestration
    // codegen (#1702). Fall back to returning the AIV result only when some
    // position is not a param writeback.
    auto returned_idxs = return_lineage::ReturnedParamIndices(func, nullptr);
    bool all_param_returns = returned_idxs.size() == func->return_types_.size();
    for (const auto& idx : returned_idxs) {
      all_param_returns = all_param_returns && idx.has_value() && idx.value() < group_params.size();
    }
    if (all_param_returns) {
      group_stmts.push_back(std::make_shared<EvalStmt>(aiv_call, func->span_));
      std::vector<ExprPtr> return_exprs;
      return_exprs.reserve(returned_idxs.size());
      for (const auto& idx : returned_idxs) {
        // all_param_returns guarantees has_value().
        return_exprs.push_back(group_params[idx.value()]);  // NOLINT(bugprone-unchecked-optional-access)
      }
      group_stmts.push_back(std::make_shared<ReturnStmt>(return_exprs, func->span_));
    } else {
      auto result_var = std::make_shared<Var>("result", aiv_return_type, func->span_);
      group_stmts.push_back(std::make_shared<AssignStmt>(result_var, aiv_call, func->span_));
      std::vector<ExprPtr> return_exprs = {result_var};
      group_stmts.push_back(std::make_shared<ReturnStmt>(return_exprs, func->span_));
    }
  }

  auto group_body = SeqStmts::Flatten(std::move(group_stmts), func->span_);
  auto group_func = std::make_shared<Function>(group_name, group_params, func->param_directions_,
                                               group_return_types, group_body, func->span_,
                                               FunctionType::Group, std::nullopt, std::nullopt, func->attrs_);

  return {aic_func, aiv_func, group_func};
}

// ============================================================================
// Rewrite existing Group callers to replace InCore calls with AIC+AIV
// ============================================================================

/// Rewrite a Group function's body, replacing calls to `incore_name` with
/// an EvalStmt(Call(aic_name)) + AssignStmt/EvalStmt(Call(aiv_name)).
FunctionPtr RewriteGroupCaller(const FunctionPtr& group_func, const std::string& incore_name,
                               const std::string& aic_name, const std::string& aiv_name) {
  auto stmts = FlattenBody(group_func->body_);
  std::vector<StmtPtr> new_stmts;

  for (const auto& stmt : stmts) {
    // Extract the Call targeting incore_name (from AssignStmt or EvalStmt)
    CallPtr call;
    auto assign = std::dynamic_pointer_cast<const AssignStmt>(stmt);
    if (assign) {
      call = std::dynamic_pointer_cast<const Call>(assign->value_);
    } else if (auto eval = std::dynamic_pointer_cast<const EvalStmt>(stmt)) {
      call = std::dynamic_pointer_cast<const Call>(eval->expr_);
    }

    if (call) {
      auto gv = std::dynamic_pointer_cast<const GlobalVar>(call->op_);
      if (gv && gv->name_ == incore_name) {
        // Emit AIC call (always fire-and-forget). Original's leading_comments
        // attach here — AIC is the semantic front of the split pair.
        // Carry kwargs_ + attrs_ (e.g. kAttrDumpVars) onto both lanes: the
        // split reuses call->args_ unchanged, so dump/dep Var references stay
        // valid, and orchestration codegen matches them per-arg by identity.
        auto aic_call = std::make_shared<Call>(std::make_shared<GlobalVar>(aic_name), call->args_,
                                               call->kwargs_, call->attrs_, GetUnknownType(), stmt->span_);
        new_stmts.push_back(std::make_shared<EvalStmt>(aic_call, stmt->span_, stmt->leading_comments_));

        // Emit AIV call: AssignStmt preserves return value, EvalStmt for void.
        // AIV is a continuation of the same logical op, so no comments attach.
        if (assign) {
          auto aiv_call = std::make_shared<Call>(std::make_shared<GlobalVar>(aiv_name), call->args_,
                                                 call->kwargs_, call->attrs_, call->GetType(), stmt->span_);
          new_stmts.push_back(std::make_shared<AssignStmt>(assign->var_, aiv_call, stmt->span_));
        } else {
          auto aiv_call = std::make_shared<Call>(std::make_shared<GlobalVar>(aiv_name), call->args_,
                                                 call->kwargs_, call->attrs_, GetUnknownType(), stmt->span_);
          new_stmts.push_back(std::make_shared<EvalStmt>(aiv_call, stmt->span_));
        }
        continue;
      }
    }

    new_stmts.push_back(stmt);
  }

  auto new_body = SeqStmts::Flatten(std::move(new_stmts), group_func->span_);
  auto result = std::make_shared<Function>(
      group_func->name_, group_func->params_, group_func->param_directions_, group_func->return_types_,
      new_body, group_func->span_, group_func->func_type_, group_func->level_, group_func->role_,
      group_func->attrs_, group_func->requires_runtime_binding_, group_func->ir_stage_);
  return result;
}

/// Check if a function body contains a call to a given function name.
bool FunctionCallsFunction(const FunctionPtr& func, const std::string& callee_name) {
  auto stmts = FlattenBody(func->body_);
  for (const auto& stmt : stmts) {
    if (auto call = transform_utils::GetCallFromStmt(stmt)) {
      auto gv = std::dynamic_pointer_cast<const GlobalVar>(call->op_);
      if (gv && gv->name_ == callee_name) return true;
    }
  }
  return false;
}

}  // namespace

namespace pass {

Pass ExpandMixedKernel() {
  auto pass_func = [](const ProgramPtr& program) -> ProgramPtr {
    // Audit every function before filtering to InCore below. A hand-authored
    // AIV/AIC function, or a user-stamped marker without a validated waiter
    // body and task-level call site, must not bypass the deferred contract.
    std::unordered_set<std::string> deferred_waiter_names;
    for (const auto& [gvar, func] : program->functions_) {
      // Detect the real op independently of the printable compiler marker.
      if (!outline_utils::ContainsDeferredWait(func->body_)) continue;
      CHECK_SPAN(func->GetAttr<bool>(kAttrDeferredCompletionWaiter, false), func->span_)
          << "pld.system.defer_wait in function '" << func->name_
          << "' bypasses the deferred-waiter task contract. Use a task-level "
             "`with pl.at(level=pl.Level.CORE_GROUP)` scope; capture its TaskId and use "
             "`deps=[wait_tid]` only when a later consumer must be gated.";
      CHECK_SPAN(func->func_type_ == FunctionType::InCore || func->func_type_ == FunctionType::AIV,
                 func->span_)
          << "deferred waiter '" << func->name_
          << "' must be an outlined InCore function or its pure-AIV expanded form";
      CHECK_SPAN(
          !func->GetAttr<ExprPtr>(kAttrCoreNum, nullptr) && !func->GetAttr<bool>(kAttrSyncStart, false),
          func->span_)
          << "deferred waiter '" << func->name_
          << "' must be a single-block task and cannot carry core_num or sync_start";
      auto contract = outline_utils::DeferredWaitContractValidator::Validate(func->body_, func->span_);
      INTERNAL_CHECK_SPAN(contract.has_deferred_wait, func->span_)
          << "Internal error: deferred-wait finder/contract-validator disagreement";
      deferred_waiter_names.insert(func->name_);
    }

    if (!deferred_waiter_names.empty()) {
      std::unordered_set<std::string> called_waiters;
      for (const auto& [gvar, func] : program->functions_) {
        DeferredWaiterCallSiteValidator validator(deferred_waiter_names, func);
        validator.VisitStmt(func->body_);
        called_waiters.insert(validator.called_waiters().begin(), validator.called_waiters().end());
      }
      for (const auto& waiter_name : deferred_waiter_names) {
        CHECK_SPAN(called_waiters.count(waiter_name) != 0, program->span_)
            << "deferred waiter '" << waiter_name
            << "' has no task-level Orchestration call site; a printable function attr alone is not a "
               "valid deferred-completion contract";
      }
    }

    // Phase 1: Pre-scan — find InCore functions that have existing callers.
    std::unordered_set<std::string> incore_names;
    for (const auto& [gvar, func] : program->functions_) {
      if (func->func_type_ == FunctionType::InCore) {
        incore_names.insert(func->name_);
      }
    }

    // Map InCore name -> callers that can be rewritten in place.
    std::unordered_set<std::string> incore_with_group_caller;
    // Map InCore name -> callers that still need the original function name to remain callable.
    std::unordered_set<std::string> incore_with_preserved_name_caller;
    for (const auto& [gvar, func] : program->functions_) {
      for (const auto& name : incore_names) {
        if (!FunctionCallsFunction(func, name)) {
          continue;
        }
        if (func->func_type_ == FunctionType::Group) {
          incore_with_group_caller.insert(name);
        } else {
          incore_with_preserved_name_caller.insert(name);
        }
      }
    }

    // Phase 2: Expand InCore functions, collect rewrite info
    struct RewriteInfo {
      std::string aic_name;
      std::string aiv_name;
    };
    std::unordered_map<std::string, RewriteInfo> rewrite_map;
    std::vector<FunctionPtr> new_functions;

    for (const auto& [gvar, original_func] : program->functions_) {
      auto func = original_func;
      if (func->func_type_ != FunctionType::InCore) {
        new_functions.push_back(func);
        continue;
      }

      NativeVecToMatTransferValidator native_transfer_validator;
      native_transfer_validator.VisitStmt(func->body_);

      SplitRegionConsumer consumer;
      SplitRegionFinder finder;
      finder.VisitStmt(func->body_);
      if (finder.found) {
        auto body = consumer.VisitStmt(func->body_);
        auto consumed = MutableCopy(func);
        consumed->body_ = std::move(body);
        func = consumed;
      }
      // Early-outlined register helpers retain the original region's AIV
      // affinity even though a GlobalVar call has no operator registration.
      class VFPlacement : public IRVisitor {
       public:
        VFPlacement(ProgramPtr program, AivPlacement& placement)
            : program_(std::move(program)), placement_(placement) {}

       protected:
        void VisitExpr_(const CallPtr& call) override {
          auto callee = program_->GetFunction(call->op_->name_);
          if (callee && callee->func_type_ == FunctionType::VF) placement_.insert(call.get());
          IRVisitor::VisitExpr_(call);
        }

       private:
        ProgramPtr program_;
        AivPlacement& placement_;
      } vf_placement(program, consumer.aiv_only_calls);
      vf_placement.VisitStmt(func->body_);
      const auto& placement = consumer.aiv_only_calls;

      // Check if function is mixed (recursive analysis detects ops inside loops/conditionals)
      auto stmts = FlattenBody(func->body_);
      auto tpop_defs = CollectTpopDefs(stmts);
      std::unordered_map<const Stmt*, CoreAffinity> stmt_map;
      std::unordered_map<const Var*, CoreAffinity> var_affinity;
      auto combined = AnalyzeStmtsAffinity(stmts, stmt_map, var_affinity, tpop_defs, placement);

      const bool is_deferred_waiter = deferred_waiter_names.count(func->name_) != 0;

      if (is_deferred_waiter) {
        CHECK_SPAN(combined != CoreAffinity::CUBE && combined != CoreAffinity::MIXED, func->span_)
            << "deferred waiter '" << func->name_
            << "' must lower to a pure AIV kernel; AIC and mixed AIC/AIV waiters are not supported";
      }

      // A function is mixed if combined affinity says so. Leaf boundary moves
      // (tile.move across the C/V divide) classify as MIXED via ClassifyCallAffinity,
      // so the roll-up captures them without a separate enum value.
      bool is_mixed = (combined == CoreAffinity::MIXED);

      if (!is_mixed) {
        // Not mixed — convert InCore to the corresponding AIC or AIV type
        FunctionType new_type = (combined == CoreAffinity::CUBE) ? FunctionType::AIC : FunctionType::AIV;
        // Clear split mode — pure AIC/AIV functions don't need vector splitting
        auto attrs = func->attrs_;
        attrs.erase(
            std::remove_if(attrs.begin(), attrs.end(), [](const auto& kv) { return kv.first == "split"; }),
            attrs.end());
        auto converted = MutableCopy(func);
        converted->func_type_ = new_type;
        converted->level_ = FunctionTypeToLevel(new_type);
        converted->role_ = Role::SubWorker;
        converted->attrs_ = attrs;
        new_functions.push_back(converted);
        continue;
      }
      // Expand mixed kernel.
      // Existing Group callers can be rewritten in place, but any non-Group
      // caller (for example a standalone Spmd wrapper) still needs the
      // original function name to resolve to a callable wrapper.
      bool has_group_caller = incore_with_group_caller.count(func->name_) > 0;
      bool needs_preserved_name = incore_with_preserved_name_caller.count(func->name_) > 0;
      auto expanded = ExpandMixedFunction(func, /*create_group=*/needs_preserved_name || !has_group_caller,
                                          placement, consumer.had_regions, program);

      new_functions.push_back(expanded.aic_func);
      new_functions.push_back(expanded.aiv_func);
      if (expanded.group_func.has_value()) {
        new_functions.push_back(expanded.group_func.value());
      }

      if (has_group_caller) {
        rewrite_map[func->name_] = {expanded.aic_func->name_, expanded.aiv_func->name_};
      }
    }

    // Phase 3: Rewrite existing Group callers to call AIC+AIV directly
    for (auto& func : new_functions) {
      if (func->func_type_ != FunctionType::Group) continue;
      for (const auto& [incore_name, info] : rewrite_map) {
        if (FunctionCallsFunction(func, incore_name)) {
          func = RewriteGroupCaller(func, incore_name, info.aic_name, info.aiv_name);
        }
      }
    }

    // Phase 4: normalize hand-written mixed Groups to the runtime's one-shared-
    // payload ABI. Rebuild a lookup program after the Phase 3 rewrites so the
    // callee scan sees the final AIC/AIV functions.
    auto rewritten_program = std::make_shared<Program>(new_functions, program->name_, program->span_);
    new_functions =
        expand_mixed_kernel::NormalizeHandWrittenGroupAbis(rewritten_program, new_functions).functions;

    // Phase 6: pair MX V->C endpoints by direction and pipe id, then give every
    // hand-written V->C push its backend boundary layout. Automatic MX pushes
    // deliberately reach this phase in their logical form so the same paired,
    // byte-safe carrier planner serves both automatic and hand-written pipes.
    //
    // The sweep covers EVERY emitted AIV function rather than only the ones
    // that were already typed AIV on entry. `tile.tpush_to_aic` declares
    // CoreAffinity::VECTOR, so it is legal to author one inside an InCore body:
    // a pure-vector body reaches AIV through the conversion above, and a mixed
    // body carries the statement into its expanded AIV half. Both produce their
    // AIV function after the per-function loop, so a hook there would leave
    // exactly the bare ND push this adapter exists to prevent.
    //
    // Running last also makes the boundary-move path's own adapters harmless:
    // AdaptManualVtoCPush leaves a push whose source already carries the
    // boundary view alone, so the pushes that path staged are not touched twice.
    // The backend is consulted inside the mutator, on the first V->C push it
    // meets, rather than as a guard around this loop: a program with no
    // hand-written push must not require a configured backend just to walk past
    // this phase.
    const MxV2CContracts mx_contracts = BuildMxV2CContracts(new_functions);
    for (auto& func : new_functions) {
      if (func->func_type_ != FunctionType::AIV) continue;
      AdaptManualVtoCPush adapter(mx_contracts, BuildTileDefMap(func->body_));
      auto adapted_body = adapter.VisitStmt(func->body_);
      if (adapted_body == func->body_) continue;
      auto adapted = std::make_shared<Function>(*func);
      adapted->body_ = adapted_body;
      func = adapted;
    }

    return std::make_shared<Program>(new_functions, program->name_, program->span_);
  };

  return CreateProgramPass(pass_func, "ExpandMixedKernel", kExpandMixedKernelProperties);
}

}  // namespace pass

}  // namespace ir
}  // namespace pypto
