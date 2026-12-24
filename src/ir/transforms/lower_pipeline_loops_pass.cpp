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
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/deep_clone_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/per_kernel_memory_planner.h"
#include "pypto/ir/transforms/utils/pipeline_loop_utils.h"
#include "pypto/ir/transforms/utils/pipeline_origin.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {

using Attrs = std::vector<std::pair<std::string, std::any>>;

namespace {

using transform_utils::ComputeStaticTripCount;
using transform_utils::EvalConstInt;

// Body-cloning primitives shared with SkewCrossCorePipeline; see
// `utils/pipeline_loop_utils.h` for why they are not per-pass copies.
using pipeline_loop::CloneLoopVar;
using pipeline_loop::InitValueExprs;
using pipeline_loop::MakeConstIndex;
using pipeline_loop::MakeFreshIterArg;
using pipeline_loop::MakeFreshReturnVars;
using pipeline_loop::MakeFreshVar;
using pipeline_loop::OffsetIndex;
using pipeline_loop::ReturnVarsAsExprs;
using pipeline_loop::SplitBodyYield;

/// Throwing const-int accessor, prefixed with this pass's name.
int64_t GetConstIntValue(const ExprPtr& expr, const std::string& what) {
  return pipeline_loop::GetConstIntValue(expr, "LowerPipelineLoops", what);
}

// Reserve existing group IDs, including diagnostic-only origins, before
// lowering. Skew and software-pipeline origins have separate namespaces.
class PipelineGroupIds : public IRVisitor {
 public:
  void VisitExpr_(const CallPtr& call) override {
    for (const auto& [key, value] : call->attrs_) {
      if (key == kPipelineMembershipAttr) {
        if (const auto* packed = std::any_cast<std::string>(&value)) {
          for (const auto& pair : ParsePipelineMembership(*packed)) imported_.insert(pair.first);
        }
      } else if (key == kPipelineOriginsAttr) {
        if (const auto* packed = std::any_cast<std::string>(&value)) {
          for (const auto& origin : ParsePipelineOrigins(*packed)) imported_.insert(origin.group);
        }
      }
    }
    IRVisitor::VisitExpr_(call);
  }

  int32_t Next() const { return next_; }

  int32_t Allocate(const Span& span, std::optional<int32_t> source = std::nullopt) {
    while (next_ < (1 << 20) && imported_.count(next_)) ++next_;
    CHECK_SPAN(next_ < (1 << 20), span) << "LowerPipelineLoops exhausted the pipeline group namespace";
    const int32_t group = next_++;
    if (source) {
      original_[group] = original_.at(*source);
      has_replicas_ = true;
    } else {
      // Copies must not consume the original scheduling rank of a later
      // sibling. This counter follows the pre-replication allocation order.
      while (imported_.count(next_primary_)) ++next_primary_;
      original_[group] = next_primary_++;
    }
    return group;
  }

  bool Imported(int32_t group) const { return imported_.count(group) != 0; }

  std::unordered_map<int32_t, int32_t> SchedulingOrder() const {
    if (!has_replicas_) return {};
    // CanonicalizeIOOrder sorts the packed strings. The colon matters: "10:"
    // precedes "1:". Assign the available IDs in that order to the original
    // group ranks, keeping all copies of a group adjacent. Only generated IDs
    // participate in this permutation, which also covers enclosing computes.
    std::vector<int32_t> ids;
    ids.reserve(original_.size());
    for (const auto& entry : original_) ids.push_back(entry.first);
    auto key = [](int32_t group) { return std::to_string(group) + ":"; };
    std::sort(ids.begin(), ids.end(), [&](int32_t a, int32_t b) { return key(a) < key(b); });
    auto ordered = ids;
    std::sort(ordered.begin(), ordered.end(), [&](int32_t a, int32_t b) {
      return std::make_pair(key(original_.at(a)), a) < std::make_pair(key(original_.at(b)), b);
    });
    std::unordered_map<int32_t, int32_t> result;
    for (size_t i = 0; i < ids.size(); ++i) {
      if (ordered[i] != ids[i]) result.emplace(ordered[i], ids[i]);
    }
    return result;
  }

 private:
  std::unordered_set<int32_t> imported_;
  std::unordered_map<int32_t, int32_t> original_;
  int32_t next_ = 0;
  int32_t next_primary_ = 0;
  bool has_replicas_ = false;
};

// Each replicated region owns one map for all of its sibling clones. Only
// groups created during the nested body traversal can change identity here.
class NestedGroupMap {
 public:
  NestedGroupMap(PipelineGroupIds& ids, int32_t begin, int32_t end, const Span& span)
      : ids_(ids), begin_(begin), end_(end), span_(span) {}

  bool Empty() const { return begin_ == end_; }

  int32_t Remap(int32_t group) {
    if (group < begin_ || group >= end_ || ids_.Imported(group)) return group;
    auto [it, fresh] = mapping_.try_emplace(group);
    if (fresh) it->second = ids_.Allocate(span_, group);
    return it->second;
  }

 private:
  PipelineGroupIds& ids_;
  int32_t begin_;
  int32_t end_;
  const Span& span_;
  std::unordered_map<int32_t, int32_t> mapping_;
};

template <typename Remap>
std::string RemapMembership(const std::string& packed, Remap remap) {
  std::string result;
  for (const auto& [group, stage] : ParsePipelineMembership(packed)) {
    result = AppendPipelineMembership(result, remap(group), stage);
  }
  return result;
}

template <typename Remap>
std::string RemapOrigins(const std::string& packed, Remap remap) {
  std::string result;
  for (const auto& origin : ParsePipelineOrigins(packed)) {
    result = AppendPipelineOrigin(result, remap(origin.group), origin.requested_stage, origin.span);
  }
  return result;
}

// A single permutation after all regions have been emitted preserves the
// original ordering of sibling groups and direct enclosing computes. This
// information is local to lowering and never becomes a new IR attribute.
class PipelineLabelPermutation : public IRMutator {
 public:
  explicit PipelineLabelPermutation(const std::unordered_map<int32_t, int32_t>& mapping)
      : mapping_(mapping) {}

  ExprPtr VisitExpr_(const CallPtr& op) override {
    auto visited = IRMutator::VisitExpr_(op);
    auto call = std::dynamic_pointer_cast<const Call>(visited);
    if (!call || (!call->HasAttr(kPipelineMembershipAttr) && !call->HasAttr(kPipelineOriginsAttr))) {
      return visited;
    }
    bool changed = false;
    auto remap = [&](int32_t group) {
      const auto it = mapping_.find(group);
      if (it == mapping_.end()) return group;
      changed = true;
      return it->second;
    };
    auto attrs = call->attrs_;
    for (auto& [key, value] : attrs) {
      auto* packed = std::any_cast<std::string>(&value);
      if (!packed) continue;
      if (key == kPipelineMembershipAttr) *packed = RemapMembership(*packed, remap);
      if (key == kPipelineOriginsAttr) *packed = RemapOrigins(*packed, remap);
    }
    if (!changed) return visited;
    return std::make_shared<Call>(call->op_, call->args_, call->kwargs_, std::move(attrs), call->GetType(),
                                  call->span_);
  }

 private:
  const std::unordered_map<int32_t, int32_t>& mapping_;
};

/// Tag every tile-producing ``Call`` in a cloned pipeline-stage body with one
/// ``(group, stage)`` pipeline-membership pair. The pair is *appended* to any
/// membership already present, so a tile inside an already-lowered inner
/// pipeline accumulates both its inner and this (enclosing) membership — which
/// keeps nested same-core pipelines separated at every level. MemoryReuse later
/// uses this with role-aware granularity: it blocks a cross-stage buffer share
/// only when at least one side is a load buffer (compute intermediates of
/// different stages may still coalesce) — see kPipelineMembershipAttr.
///
/// Only the LHS-defining ``Call`` of a TileType ``AssignStmt`` is tagged — that
/// is exactly the set of tile *definitions* MemoryReuse keys its reuse decision
/// on. Non-tile assigns and non-Call tile defs (e.g. a bare Var alias) carry no
/// membership and simply fall through unconstrained.
///
/// Cube accumulators are the one exception: they are *not* tagged. A pipeline
/// loop double-buffers the operands it *loads* — their loads overlap the previous
/// stage's compute, so two stages' operand buffers are genuinely co-live and must
/// stay apart. An accumulator is not loaded; it is written by the single
/// serialized cube (a `tile.matmul*` MAD), which retires one tile's MAD before
/// starting the next regardless of how many stages the scheduler overlaps. So an
/// accumulator nested in a pipeline loop is never co-live with the next stage's
/// accumulator, and tagging it only makes MemoryReuse's capacity-gate request one
/// L0C buffer per stage and then shed it back (a redundant separation that emits a
/// spurious PH-MR-001, and for an accumulator nested N loops deep balloons to 2^N
/// requested buffers). Left untagged, the drain-before-next accumulator coalesces
/// by lifetime alone onto the single buffer it actually needs. The exception keys
/// on the *producer* op, not on `Mem.Acc`: a data-movement op that also targets
/// Acc (e.g. `tile.extract(..., target_memory=Acc)`) is a real per-stage buffer
/// that overlaps across stages, so it stays tagged like any other loaded operand.
///
/// One loop *does* tag its cube accumulator: the moving loop of a dbC=2
/// double-buffered-L0C emit (kPipelineDoubleBufferCAttr), which genuinely co-lives
/// two accumulators. The tag initially records the full source stage so
/// CanonicalizeIOOrder can schedule a deeper operand pipeline in depth-two
/// compute/drain chunks; that pass then rotates each replicated group's Acc
/// membership modulo two before MemoryReuse consumes it. See
/// `loop_double_buffers_c_` in the tagger.
///
/// `SkewCrossCorePipeline::MembershipTagger` stamps the same attr but is NOT a
/// copy of this one: it keeps cube accumulators tagged and skips the cross-core
/// `tpop` instead. Both skip sets are load-bearing — see that tagger's comment
/// before changing either.

class PipelineMembershipTagger : public IRMutator {
 public:
  PipelineMembershipTagger(int32_t group, int32_t stage, bool loop_double_buffers_c, int requested_stage,
                           Span origin_span, bool track_origins, NestedGroupMap& nested)
      : group_(group),
        stage_(stage),
        loop_double_buffers_c_(loop_double_buffers_c),
        requested_stage_(requested_stage),
        origin_span_(std::move(origin_span)),
        track_origins_(track_origins),
        nested_(nested) {}

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    // Recurse first so nested control flow (e.g. an inner lowered pipeline) is
    // visited; AssignStmt itself carries no child statements, but keeping the
    // default traversal makes the tagger robust to future stmt nesting.
    auto visited = IRMutator::VisitStmt_(op);
    auto assign = std::dynamic_pointer_cast<const AssignStmt>(visited);
    if (!assign) return visited;
    auto tile_type = std::dynamic_pointer_cast<const TileType>(assign->var_->GetType());
    if (!tile_type) return visited;
    auto call = std::dynamic_pointer_cast<const Call>(assign->value_);
    if (!call) return visited;

    // Cube accumulators are written by the serialized cube, never co-live across a
    // pipeline stage — skip them so MemoryReuse coalesces them onto the single L0C
    // buffer they need (see the class comment above). Gate on the *producer* being
    // a cube MAD op (`tile.matmul` and its `_acc` / `_bias` / `_mx*` variants), not
    // on `Mem.Acc` alone: a data-movement op that also targets Acc (e.g.
    // `tile.extract(..., target_memory=Acc)`) is a genuine per-stage buffer that
    // overlaps across stages and must keep its membership.
    //
    // The dbC=2 exception (loop_double_buffers_c_): the moving loop that carries
    // kPipelineDoubleBufferCAttr *does* co-live two accumulators — tile i's FIXPIPE
    // drain overlaps tile i+1's MAD — so its accumulator DOES need this loop's
    // (group, stage) while scheduling. CanonicalizeIOOrder later rotates that
    // stage modulo two within each replicated group before allocation. Only this
    // loop tags it; every enclosing
    // pipeline loop still skips it (the outer loop double-buffers operands, but the
    // MADs writing successive outer-stage accumulators still serialize on the one
    // cube). The result is a flat depth-2 membership from the dbC loop alone, so the
    // PyPTO capacity-gate (#1475) allocates exactly the two co-live L0C buffers
    // rather than the per-loop cross-product it would shed back to one.
    const bool is_cube_matmul = call->op_ && call->op_->name_.rfind("tile.matmul", 0) == 0;
    const bool is_cube_accumulator = is_cube_matmul && tile_type->GetMemorySpace() == MemorySpace::Acc;
    const bool tag_stage = !is_cube_accumulator || loop_double_buffers_c_;
    if (!tag_stage && !track_origins_ && nested_.Empty()) return visited;
    auto new_attrs = call->attrs_;
    // Remap inherited memberships before the accumulator skip. In particular,
    // an inner dbC loop may own the only membership on a cube accumulator.
    auto packed = call->GetAttr<std::string>(kPipelineMembershipAttr, std::string());
    if (!nested_.Empty() && !packed.empty()) {
      packed = RemapMembership(packed, [&](int32_t group) { return nested_.Remap(group); });
    }
    if (tag_stage) packed = AppendPipelineMembership(packed, group_, stage_);
    if (!packed.empty()) {
      new_attrs = StripAttr(new_attrs, kPipelineMembershipAttr);
      new_attrs.emplace_back(kPipelineMembershipAttr, std::move(packed));
    }
    // Origins also cover cube accumulators excluded from membership: reporting
    // their pressure must not add a new buffer-separation constraint.
    auto origins = GetPipelineOriginsAttr(call->attrs_);
    if (!nested_.Empty() && !origins.empty()) {
      origins = RemapOrigins(origins, [&](int32_t group) { return nested_.Remap(group); });
    }
    if (track_origins_) origins = AppendPipelineOrigin(origins, group_, requested_stage_, origin_span_);
    if (!origins.empty()) {
      new_attrs = StripAttr(new_attrs, kPipelineOriginsAttr);
      new_attrs.emplace_back(kPipelineOriginsAttr, std::move(origins));
    }
    auto new_call = std::make_shared<Call>(call->op_, call->args_, call->kwargs_, std::move(new_attrs),
                                           call->GetType(), call->span_);
    return std::make_shared<AssignStmt>(assign->var_, new_call, assign->span_);
  }

 private:
  int32_t group_;
  int32_t stage_;
  bool loop_double_buffers_c_;
  int requested_stage_;
  Span origin_span_;
  bool track_origins_;
  NestedGroupMap& nested_;
};

/**
 * @brief Mutator that lowers user-written `pl.pipeline(N, stage=F)` loops
 *        (`ForKind::Pipeline` + `attrs_["pipeline_stages"] == F` with `F > 1`)
 *        into a replicated main loop plus a modulo-dispatch remainder.
 *
 * The produced outer loop **keeps `ForKind::Pipeline` and downgrades
 * `pipeline_stages` to `1`** as the post-lowering marker for the downstream
 * `CanonicalizeIOOrder` pass (which scopes its IO reorder to pipeline bodies
 * and demotes the kind/strips the attr on exit). Keeping the (kind, attr) pair
 * together at every observable state preserves the bidirectional structural
 * invariant `kind == Pipeline ⇔ pipeline_stages attr present` (verified by
 * `PipelineLoopValid`), so the IR survives print/parse round-trip throughout.
 *
 * Idempotency: re-running this pass on its own output sees `factor == 1` and
 * leaves the loop untouched (trigger requires `factor > 1`). User-written
 * `pl.pipeline(stage=1)` is treated identically — no replication happens, the
 * loop is left intact for `CanonicalizeIOOrder`.
 *
 * Static bounds → bare `SeqStmts` tail with exactly rem_iters clones flattened
 *   into the outer scope (plus trailing `AssignStmt`s to bind the outer loop's
 *   `return_vars` when iter_args exist).
 * Dynamic bounds (start and/or stop are runtime Exprs) → a cascaded
 *   `if rem == k` dispatch for k in [1, factor); each branch body is a bare
 *   `SeqStmts` of k cloned bodies (followed by a yield operands when iter_args
 *   exist). Step must always be a compile-time constant.
 *
 * `iter_args` are supported: loop-carried state threads sequentially through the
 * F replicated clones in the main loop (each clone consumes the previous clone's
 * yielded expressions), and through the tail clones starting from the main
 * loop's return_vars. In the dynamic case, each IfStmt in the cascade carries
 * `return_vars` matching the iter_args types; the innermost else yields the
 * main-loop return_vars so the `rem == 0` fall-through is a no-op.
 */
class LowerPipelineMutator : public IRMutator {
 public:
  LowerPipelineMutator(bool track_origins, const StmtPtr& body) : track_origins_(track_origins) {
    ids_.VisitStmt(body);
  }

  StmtPtr Lower(const StmtPtr& body) {
    auto lowered = VisitStmt(body);
    const auto ordering = ids_.SchedulingOrder();
    return ordering.empty() ? lowered : PipelineLabelPermutation(ordering).VisitStmt(lowered);
  }

  StmtPtr VisitStmt_(const ForStmtPtr& op) override {
    if (op->kind_ != ForKind::Pipeline || !op->HasAttr(kPipelineStagesAttr)) {
      return IRMutator::VisitStmt_(op);
    }
    CHECK_SPAN(op->hardware_loop_policy_ == HardwareLoopPolicy::Auto, op->span_)
        << "Pipeline expansion of HardwareLoopPolicy.Require is not supported yet";
    int64_t factor = static_cast<int64_t>(op->GetAttr<int>(kPipelineStagesAttr, 0));
    INTERNAL_CHECK_SPAN(factor >= 1, op->span_)
        << "LowerPipelineLoops: pipeline_stages must be >= 1, got " << factor;

    // factor == 1 is either a user-written `pl.pipeline(stage=1)` or the
    // post-lowering marker emitted by a previous run. Either way nothing needs
    // replicating — leave the (kind, attr) pair intact for CanonicalizeIOOrder
    // to scope on, and just recurse into the body to lower nested pipelines.
    // This also makes re-running the pass a natural no-op (idempotency).
    if (factor == 1) {
      return IRMutator::VisitStmt_(op);
    }

    // Recurse into the body first so nested pipeline-marked loops are lowered too.
    const int32_t first_nested = ids_.Next();
    auto inner_body = VisitControlFlowBody(op->body_);
    // Replication below only visits clones with the tagger. No recursive
    // lowering can replace this range until all regions have been emitted.
    nested_begin_ = first_nested;
    nested_end_ = ids_.Next();
    first_region_ = true;

    // Step must always be static — the main loop's stride and per-clone offsets
    // both depend on `factor * step` being a compile-time integer.
    int64_t step = GetConstIntValue(op->step_, "step");
    INTERNAL_CHECK_SPAN(step != 0, op->span_) << "LowerPipelineLoops: step cannot be zero";

    auto start_const = EvalConstInt(op->start_);
    auto stop_const = EvalConstInt(op->stop_);
    // Cross-core loops are skewed/demoted to Sequential by the earlier
    // SkewCrossCorePipeline pass, so by here only same-core pipeline loops
    // (GM->L1, L1->L0, nested matmul stage loops) remain Pipeline-marked. They
    // are replicated for ping-pong via the uniform unroll path below.
    if (start_const.has_value() && stop_const.has_value()) {
      return LowerStatic(op, inner_body, factor, *start_const, *stop_const, step);
    }
    return LowerDynamic(op, inner_body, factor, step);
  }

 private:
  /// Monotonic id assigned per replicated region (one per ReplicateBody call).
  /// Distinct regions get distinct ids so MemoryReuse only forbids cross-stage
  /// reuse *within* a region, never between unrelated pipelines.
  PipelineGroupIds ids_;
  int32_t nested_begin_ = 0;
  int32_t nested_end_ = 0;
  bool first_region_ = true;
  const bool track_origins_;

  /// Empty static trip-count path — no replication needed and nothing for
  /// CanonicalizeIOOrder to cluster (the loop never executes). Demote kind to
  /// Sequential and strip `pipeline_stages` together so the bidirectional
  /// invariant `kind == Pipeline ⇔ pipeline_stages attr present` stays whole.
  StmtPtr DemoteToSequential(const ForStmtPtr& op, const ControlFlowBodyPtr& inner_body) {
    auto cleaned = MutableCopy(op);
    cleaned->body_ = inner_body;
    cleaned->kind_ = ForKind::Sequential;
    cleaned->attrs_ = StripAttr(op->attrs_, kPipelineStagesAttr);
    return cleaned;
  }

  /**
   * @brief Clone `body` `n` times with loop-var / iter-arg substitutions,
   *        threading loop-carried state through the clones.
   *
   * Each clone k:
   *  - substitutes `loop_var → base + k * step` (via OffsetIndex)
   *  - substitutes original iter_args with `initial_iter_substitutes` (when k == 0)
   *    or with the previous clone's yielded expressions (when k > 0)
   *  - is DeepCloned with `clone_def_vars=true` so nested definitions get fresh SSA vars
   *  - has its trailing yield operands (if any) stripped into the next clone's substitution
   *
   * Returns the concatenated body (a `SeqStmts` of the stripped clones) paired with
   * the last clone's yielded expressions. For loops without iter_args, the yield
   * vector is empty and each cloned body is appended verbatim.
   */
  struct ReplicatedRegion {
    StmtPtr body;                       // SeqStmts of cloned bodies (yields stripped)
    std::vector<ExprPtr> final_yields;  // last clone's yielded expressions
  };

  ReplicatedRegion ReplicateBody(const ForStmtPtr& op, const ControlFlowBodyPtr& body, int64_t n_clones,
                                 int64_t step, const ExprPtr& base,
                                 const std::vector<ExprPtr>& initial_iter_substitutes) {
    Span sp = op->span_;
    INTERNAL_CHECK_SPAN(initial_iter_substitutes.size() == op->iter_args_.size(), sp)
        << "Internal error: iter substitute count mismatch";

    // One replicated region == one pipeline group: its clones run concurrently
    // under the event scheduler, so their tiles must occupy distinct buffers.
    // The main loop and each (static / dynamic-cascade) tail are separate
    // ReplicateBody calls and thus separate groups — main-loop and tail tiles
    // are temporally disjoint and may freely reuse across the group boundary.
    const int32_t group = ids_.Allocate(sp);
    // Keep nested IDs in the first region. Tail regions get their own
    // identities, even when generated in reverse order for a dynamic cascade.
    NestedGroupMap nested(ids_, first_region_ ? nested_end_ : nested_begin_, nested_end_, sp);
    first_region_ = false;
    const int requested_stage = op->GetAttr<int>(kPipelineStagesAttr, 1);

    std::vector<StmtPtr> clones;
    clones.reserve(static_cast<size_t>(n_clones));
    std::vector<ExprPtr> prev_yields;
    // Loop-invariant across clones: a dbC=2 emit's moving loop tags its cube accumulator
    // (co-live drain ping-pong); every other pipeline loop leaves cube accumulators
    // untagged (see the tagger). Read the attr once, not per clone.
    const bool loop_double_buffers_c = op->GetAttr<bool>(kPipelineDoubleBufferCAttr, false);
    for (int64_t k = 0; k < n_clones; ++k) {
      std::unordered_map<const Var*, ExprPtr> sub_map;
      sub_map[op->loop_var_.get()] = OffsetIndex(base, k * step, sp);
      for (size_t j = 0; j < op->iter_args_.size(); ++j) {
        sub_map[op->iter_args_[j].get()] = (k == 0) ? initial_iter_substitutes[j] : prev_yields[j];
      }
      auto cloned = DeepClone(body, sub_map, /*clone_def_vars=*/true);
      auto [cloned_stmts, cloned_yields] = SplitBodyYield(cloned.cloned_body);
      INTERNAL_CHECK_SPAN(cloned_yields.size() == op->iter_args_.size(), sp)
          << "Internal error: loop body must yield " << op->iter_args_.size() << " values for iter_args, got "
          << cloned_yields.size();
      // Tag this clone's tile definitions with (group, stage=k) so MemoryReuse
      // keeps the F clones' buffers apart (explicit ping-pong constraint).
      PipelineMembershipTagger tagger(group, static_cast<int32_t>(k), loop_double_buffers_c, requested_stage,
                                      sp, track_origins_, nested);
      cloned_stmts = tagger.VisitStmt(cloned_stmts);
      clones.push_back(cloned_stmts);
      prev_yields = std::move(cloned_yields);
    }
    return {SeqStmts::Flatten(std::move(clones), sp), std::move(prev_yields)};
  }

  /**
   * @brief Build the replicated main loop.
   *
   * Body is a SeqStmts of `factor` clones threading iter_args sequentially. When
   * the original loop has iter_args, the main loop gets fresh iter_args seeded
   * from the originals' init values; each clone consumes the previous clone's
   * yield, and the body ends with a yield operands of the last clone's yields to feed
   * the next outer iteration. `main_return_vars` controls the ForStmt's
   * return_vars (may be the original return_vars or fresh ones, depending on
   * whether a tail follows).
   */
  StmtPtr BuildMainLoop(const ForStmtPtr& op, const ControlFlowBodyPtr& body, int64_t factor, int64_t step,
                        const ExprPtr& main_start, const ExprPtr& main_stop,
                        const std::vector<VarPtr>& main_return_vars) {
    Span sp = op->span_;
    VarPtr new_loop_var = CloneLoopVar(op->loop_var_);

    // Fresh iter_args mirroring the originals (same init values as the source loop).
    std::vector<IterArgPtr> new_iter_args;
    new_iter_args.reserve(op->iter_args_.size());
    std::vector<ExprPtr> initial_substitutes;
    initial_substitutes.reserve(op->iter_args_.size());
    for (const auto& orig : op->iter_args_) {
      auto fresh = MakeFreshIterArg(orig, orig->initValue_);
      new_iter_args.push_back(fresh);
      initial_substitutes.push_back(fresh);
    }

    auto region = ReplicateBody(op, body, factor, step, new_loop_var, initial_substitutes);

    auto new_body = std::make_shared<ControlFlowBody>(std::vector<StmtPtr>{region.body},
                                                      std::move(region.final_yields), sp);

    ExprPtr new_step = MakeConstIndex(factor * step, sp);
    // Post-lowering marker: kind stays Pipeline, attr is downgraded to 1 (the
    // body is already replicated, so no further stage expansion is needed).
    // Keeping the (kind, attr) pair together preserves PipelineLoopValid and
    // makes the IR print/parse round-trip safe (renders as
    // `pl.pipeline(..., stage=1)`). CanonicalizeIOOrder consumes the marker;
    // re-running LowerPipelineLoops sees factor=1 and skips (idempotent).
    Attrs new_attrs = StripAttr(op->attrs_, kPipelineStagesAttr);
    new_attrs.emplace_back(kPipelineStagesAttr, 1);
    return std::make_shared<ForStmt>(new_loop_var, main_start, main_stop, new_step, new_iter_args, new_body,
                                     main_return_vars, sp, op->kind_, new_attrs, op->leading_comments_);
  }

  /**
   * @brief Build the tail as a bare `SeqStmts` of `k_clones` cloned bodies at
   *        offsets `base_index + j*step` (j in [0, k_clones)).
   *
   * Iter-args of the source loop are substituted directly with `iter_init_values`
   * for the first clone and with the previous clone's yields for subsequent
   * clones. Callers thread loop-carried state explicitly — either by wiring
   * `final_yields` into the enclosing IfStmt's yield operands (dynamic cascade) or
   * by emitting `AssignStmt`s that bind the outer loop's `return_vars` to the
   * final yields (static tail after a main loop).
   */
  ReplicatedRegion BuildTailSeq(const ForStmtPtr& op, const ControlFlowBodyPtr& body, int64_t k_clones,
                                int64_t step, const ExprPtr& base_index,
                                const std::vector<ExprPtr>& iter_init_values) {
    return ReplicateBody(op, body, k_clones, step, base_index, iter_init_values);
  }

  /**
   * @brief Static lowering: compile-time trip count → main loop + (optional)
   *        bare-SeqStmts tail with exactly rem_iters clones, flattened into the
   *        outer scope. No dispatch needed because the remainder count is known.
   *
   * When iter_args are present, the main loop's return_vars forward loop-carried
   * state to the tail clones as their iter_arg substitutes; the tail's final
   * yields bind to the outer loop's `return_vars` via trailing `AssignStmt`s so
   * downstream references to those vars stay valid.
   */
  StmtPtr LowerStatic(const ForStmtPtr& op, const ControlFlowBodyPtr& body, int64_t factor, int64_t start,
                      int64_t stop, int64_t step) {
    int64_t trip = ComputeStaticTripCount(start, stop, step);
    if (trip == 0) {
      return DemoteToSequential(op, body);
    }
    int64_t main_iters = trip / factor;
    int64_t rem_iters = trip % factor;
    bool has_tail = rem_iters > 0;

    // Main loop's return_vars forward to the tail via fresh names when a tail
    // follows; otherwise they terminate at the original names. When there are
    // no return_vars, fresh-rename is a no-op (both empty), so guard that.
    std::vector<VarPtr> main_return_vars = op->return_vars_;
    if (has_tail && !main_return_vars.empty()) {
      main_return_vars = MakeFreshReturnVars(op->return_vars_, "_main");
    }

    std::vector<StmtPtr> result;
    if (main_iters > 0) {
      ExprPtr main_start = op->start_;
      ExprPtr main_stop = MakeConstIndex(start + main_iters * factor * step, op->span_);
      result.push_back(BuildMainLoop(op, body, factor, step, main_start, main_stop, main_return_vars));
    }
    if (has_tail) {
      int64_t tail_base = start + main_iters * factor * step;
      ExprPtr base_index = MakeConstIndex(tail_base, op->span_);
      // Tail iter_args seed from main_return_vars when a main loop precedes
      // the tail; otherwise (trip < factor) they seed from the original loop's
      // init_values.
      std::vector<ExprPtr> tail_init_values =
          (main_iters > 0) ? ReturnVarsAsExprs(main_return_vars) : InitValueExprs(op->iter_args_);
      auto region = BuildTailSeq(op, body, rem_iters, step, base_index, tail_init_values);
      // Push the bare SeqStmts of clones — SeqStmts::Flatten will splice them
      // directly into the outer result sequence.
      result.push_back(region.body);
      // Bind the original loop's return_vars to the tail's final yields so
      // downstream references to op->return_vars_ remain valid.
      for (size_t j = 0; j < op->return_vars_.size(); ++j) {
        result.push_back(
            std::make_shared<AssignStmt>(op->return_vars_[j], region.final_yields[j], op->span_));
      }
    }
    return SeqStmts::Flatten(std::move(result), op->span_);
  }

  /**
   * @brief Dynamic lowering: start and/or stop are runtime Exprs. Emits:
   *
   *   trip_iters    = ceil_div(stop - start, step)
   *   main_iters    = trip_iters / factor                       (compile-time: `/ factor`)
   *   main_end      = start + main_iters * (factor * step)      (SSA-bound to `unroll_main_end`)
   *   for i in range(start, main_end, F*step): <F clones>
   *   rem_iters     = trip_iters - main_iters * factor          (SSA-bound to `unroll_rem`)
   *   if rem_iters == 1: <1 clone>      # outermost
   *   else if rem_iters == 2: <2 clones>
   *   else ...
   *   else if rem_iters == F-1: <F-1 clones>
   *   # rem_iters == 0 matches no branch → tail is skipped.
   *
   * Dynamic bounds require step > 0; negative-step dynamic ranges are not in
   * the first-cut scope (static bounds handle negative step via
   * ComputeStaticTripCount).
   */
  StmtPtr LowerDynamic(const ForStmtPtr& op, const ControlFlowBodyPtr& body, int64_t factor, int64_t step) {
    Span sp = op->span_;
    INTERNAL_CHECK_SPAN(step > 0, sp) << "LowerPipelineLoops: dynamic bounds require a positive step, got "
                                      << step << ". Use static bounds for negative-step loops.";

    // trip_iters = ceil_div(stop - start, step). For step == 1 the ceil_div
    // collapses to (stop - start), so skip the `+ (step-1)` / `// step` wrapping
    // to keep the emitted IR minimal.
    ExprPtr span_expr = MakeSub(op->stop_, op->start_, sp);
    ExprPtr trip_expr;
    if (step == 1) {
      trip_expr = span_expr;
    } else {
      ExprPtr step_expr = MakeConstIndex(step, sp);
      ExprPtr adjusted = MakeAdd(span_expr, MakeConstIndex(step - 1, sp), sp);
      trip_expr = MakeFloorDiv(adjusted, step_expr, sp);
    }

    ExprPtr factor_expr = MakeConstIndex(factor, sp);
    ExprPtr main_iters_expr = MakeFloorDiv(trip_expr, factor_expr, sp);

    ExprPtr chunk = MakeConstIndex(factor * step, sp);
    ExprPtr scaled = MakeMul(main_iters_expr, chunk, sp);
    ExprPtr main_end_value = MakeAdd(op->start_, scaled, sp);

    VarPtr main_end_var =
        std::make_shared<Var>("unroll_main_end", std::make_shared<ScalarType>(DataType::INDEX), sp);
    auto main_end_assign = std::make_shared<AssignStmt>(main_end_var, main_end_value, sp);

    // The cascade always lives after the main loop, so the main loop's
    // return_vars forward state to the IfStmt cascade and need fresh names.
    std::vector<VarPtr> main_return_vars =
        op->return_vars_.empty() ? op->return_vars_ : MakeFreshReturnVars(op->return_vars_, "_main");

    // Main loop — stop is the fresh SSA var `main_end_var`.
    StmtPtr main_loop = BuildMainLoop(op, body, factor, step, /*main_start=*/op->start_,
                                      /*main_stop=*/main_end_var, main_return_vars);

    // rem_iters = trip_iters - main_iters * factor. For step == 1 this equals
    // stop - main_end (since trip == stop - start and main_iters*factor*step ==
    // main_end - start collapse), which keeps the emitted IR simple for the
    // common case.
    VarPtr rem_var = std::make_shared<Var>("unroll_rem", std::make_shared<ScalarType>(DataType::INDEX), sp);
    ExprPtr rem_value = (step == 1) ? MakeSub(op->stop_, main_end_var, sp)
                                    : MakeSub(trip_expr, MakeMul(main_iters_expr, factor_expr, sp), sp);
    auto rem_assign = std::make_shared<AssignStmt>(rem_var, rem_value, sp);

    // Fall-through (rem == 0) state expressions — the main loop's return_vars
    // passed through unchanged. Used as the innermost else's yield operands and as
    // the seed for each branch's tail iter_args.
    std::vector<ExprPtr> main_return_exprs = ReturnVarsAsExprs(main_return_vars);
    bool has_iter_args = !op->iter_args_.empty();

    // Build the cascade from innermost (k = factor-1) outward so each outer
    // IfStmt's else points at the previously-built IfStmt. With iter_args,
    // every IfStmt carries return_vars (fresh at inner levels, the original
    // outer return_vars at the outermost level) and every branch ends with a
    // yield operands — including the innermost else, which yields main_return_exprs
    // for the rem == 0 case. Each branch body is a bare SeqStmts of k cloned
    // bodies (the IfStmt provides the enclosing scope that declares its
    // return_vars; no inner ForStmt wrapper is required).
    std::optional<StmtPtr> inner;
    std::vector<VarPtr> inner_return_vars;
    for (int64_t k = factor - 1; k >= 1; --k) {
      // Each branch's tail clones seed iter-arg uses with the main-loop's
      // return_vars directly: the cascade is a dispatch on `rem`, so every
      // live branch starts from the same post-main state.
      auto region = BuildTailSeq(op, body, k, step, main_end_var, main_return_exprs);

      auto then_body = std::make_shared<ControlFlowBody>(std::vector<StmtPtr>{region.body},
                                                         std::move(region.final_yields), sp);
      std::vector<StmtPtr> else_stmts;
      if (inner) else_stmts.push_back(*inner);
      auto else_body = std::make_shared<ControlFlowBody>(
          std::move(else_stmts), inner ? ReturnVarsAsExprs(inner_return_vars) : main_return_exprs, sp);

      // return_vars: original names at the outermost level (k == 1); fresh at inner levels.
      std::vector<VarPtr> my_return_vars;
      if (has_iter_args) {
        my_return_vars =
            (k == 1) ? op->return_vars_ : MakeFreshReturnVars(op->return_vars_, "_rem" + std::to_string(k));
      }

      ExprPtr cond = MakeEq(rem_var, MakeConstIndex(k, sp), sp);
      auto if_stmt = std::make_shared<IfStmt>(cond, then_body, else_body, my_return_vars, sp);
      inner = StmtPtr(if_stmt);
      inner_return_vars = std::move(my_return_vars);
    }

    std::vector<StmtPtr> result;
    result.push_back(main_end_assign);
    result.push_back(main_loop);
    if (inner.has_value()) {
      result.push_back(rem_assign);
      result.push_back(*inner);
    }
    return SeqStmts::Flatten(std::move(result), sp);
  }
};

FunctionPtr TransformLowerPipelineLoops(const FunctionPtr& func) {
  INTERNAL_CHECK(func) << "LowerPipelineLoops cannot run on null function";
  pipeline_loop::CheckExplicitFlagsOutsidePipeline(func->body_);
  // Other planners do not consume MemoryReuse diagnostics and may skip its cleanup.
  LowerPipelineMutator mutator(GetFunctionMemoryPlanner(func) == MemoryPlanner::PyPTO, func->body_);
  auto new_body = mutator.Lower(func->body_);
  if (new_body.get() == func->body_.get()) return func;
  auto new_func = MutableCopy(func);
  new_func->body_ = new_body;
  return new_func;
}

}  // namespace

namespace pass {

Pass LowerPipelineLoops() {
  return CreateFunctionPass(TransformLowerPipelineLoops, "LowerPipelineLoops", kLowerPipelineLoopsProperties);
}

}  // namespace pass
}  // namespace ir
}  // namespace pypto
