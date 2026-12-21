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

#include "pypto/ir/transforms/utils/software_pipeline.h"

#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_local_software_pipeline_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/arith/analyzer.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/deep_clone_utils.h"
#include "pypto/ir/transforms/utils/io_category.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/pipeline_loop_utils.h"
#include "pypto/ir/transforms/utils/tile_buf_signature.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"

namespace pypto::ir {
namespace {

using pipeline_loop::MakeConstIndex;
using pipeline_loop::OffsetIndex;
using pipeline_loop::SplitBodyYield;

/// A fixed number of linear walks plus indexed lookups: O(N log N). Stage count
/// is bounded to 2..4, so cloning the short prologue / epilogue is constant-factor.
class ExprReads : public IRVisitor {
 public:
  std::set<const Var*> vars;
  bool has_call = false;

  // Walk operands and referenced attributes, excluding the transfer itself.
  // Nested calls and submits may have effects and prohibit motion.
  static bool Independent(const CallPtr& op, const Var* prior = nullptr) {
    ExprReads reads;
    reads.IRVisitor::VisitExpr_(op);
    return !reads.has_call && (!prior || !reads.vars.count(prior));
  }

  void VisitVarLike_(const VarPtr& var) override { vars.insert(var.get()); }
  void VisitExpr_(const CallPtr& call) override {
    has_call = true;
    IRVisitor::VisitExpr_(call);
  }
  void VisitExpr_(const SubmitPtr& submit) override {
    has_call = true;
    IRVisitor::VisitExpr_(submit);
  }
};

bool IsDenseVecTile(const TileTypePtr& type) {
  if (!type || type->memory_space_ != MemorySpace::Vec || type->memref_.has_value() ||
      type->shape_.size() != 2 || type->dtype_.GetBit() < 8) {
    return false;
  }
  for (const auto& dim : type->shape_) {
    const auto value = transform_utils::EvalConstInt(dim);
    if (!value || *value <= 0) return false;
  }
  if (!type->tile_view_) return true;
  const auto& view = *type->tile_view_;
  if (view.slayout != TileLayout::none_box) return false;
  if (view.blayout != TileLayout::row_major &&
      !(view.blayout == TileLayout::col_major && transform_utils::EvalConstInt(type->shape_[1]) == 1)) {
    return false;
  }
  if (view.start_offset && transform_utils::EvalConstInt(view.start_offset) != 0) return false;
  if (!view.valid_shape.empty()) {
    if (view.valid_shape.size() != type->shape_.size()) return false;
    for (size_t i = 0; i < view.valid_shape.size(); ++i) {
      if (transform_utils::EvalConstInt(view.valid_shape[i]) !=
          transform_utils::EvalConstInt(type->shape_[i])) {
        return false;
      }
    }
  }
  return true;
}

struct LoopPlan {
  int64_t slots = 0;
  int64_t trips = 0;
  bool dynamic_trips = false;
  bool needs_overflow_fallback = false;
  int64_t start = 0;
  int64_t step = 0;
  std::set<const Var*> loads;
  std::set<const Var*> scalars;
  std::set<const Var*> store_sources;
  std::map<const Var*, const Var*> aliases;
  std::map<const Var*, VarPtr> bases;
  std::vector<ExprPtr> yields;
};

/// A whole-tile view may change dtype at equal element width or reshape a
/// one-dimensional carrier. Reuse the backend signature's layout proof.
bool CompatibleSlotTypes(const TypePtr& lhs, const TypePtr& rhs) {
  auto a = As<TileType>(lhs);
  auto b = As<TileType>(rhs);
  if (!a || !b || a->dtype_.GetBit() != b->dtype_.GetBit()) return false;
  auto sa = TileBufSignature::FromTileType(*a);
  auto sb = TileBufSignature::FromTileType(*b);
  return sa.IsFullSlotAlias(sb);
}

class TileDefinitions : public IRVisitor {
 public:
  std::map<const Var*, CallPtr> calls;
  void VisitStmt_(const AssignStmtPtr& stmt) override {
    if (As<TileType>(stmt->var_->GetType())) calls.emplace(stmt->var_.get(), As<Call>(stmt->value_));
    IRVisitor::VisitStmt_(stmt);
  }
};

/// Eligibility deliberately requires direct ordinary GM parameters. Tensor views,
/// distributed windows and aliases outside the loop need a broader alias proof;
/// rejecting them keeps prefetch from crossing a hidden read-after-write edge.
class SoftwarePipelineMutator : public IRMutator {
 public:
  explicit SoftwarePipelineMutator(const FunctionPtr& func) : io_(IOCategoryOps::Build()) {
    for (const auto& param : func->params_) {
      if (As<TensorType>(param->GetType())) tensor_params_.insert(param.get());
    }
    definitions_.VisitStmt(func->body_);
  }
  bool changed = false;

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    if (auto scalar = As<ScalarType>(op->var_->GetType());
        scalar && (scalar->dtype_.IsInt() || scalar->dtype_ == DataType::INDEX)) {
      scalar_bounds_.const_int_bound.Update(op->var_, scalar_bounds_.const_int_bound(op->value_));
    }
    return IRMutator::VisitStmt_(op);
  }

  StmtPtr VisitStmt_(const ForStmtPtr& op) override {
    if (op->kind_ == ForKind::Unroll) return op;
    if (op->kind_ != ForKind::Pipeline) return IRMutator::VisitStmt_(op);
    // A declined parent will be replicated. Never synthesize a pinned region
    // below it, which would then acquire several co-live users of the same slot.
    if (inside_pipeline_) return op;
    LoopPlan plan;
    std::string reason;
    if (!Analyze(op, plan, reason)) {
      LOG_DEBUG << "LowerPipelineToSlots: software pipeline declined for '" << op->loop_var_->name_hint_
                << "' at " << op->span_.to_string() << ": " << reason;
      inside_pipeline_ = true;
      auto result = IRMutator::VisitStmt_(op);
      inside_pipeline_ = false;
      return result;
    }
    changed = true;
    return Build(op, plan);
  }

 private:
  static bool Decline(std::string& reason, const char* message) {
    reason = message;
    return false;
  }

  static bool CollectAssignments(const StmtPtr& stmt, std::vector<AssignStmtPtr>& assigns,
                                 std::string& reason) {
    if (auto seq = As<SeqStmts>(stmt)) {
      for (const auto& child : seq->stmts_) {
        if (!CollectAssignments(child, assigns, reason)) return false;
      }
      return true;
    }
    if (auto assign = As<AssignStmt>(stmt)) {
      assigns.push_back(assign);
      return true;
    }
    return Decline(reason, "nested loops, control flow, task launches or side effects are unsupported");
  }

  static bool AnalyzeScalar(const AssignStmtPtr& assign, LoopPlan& plan, std::string& reason) {
    ExprReads reads;
    reads.VisitExpr(assign->value_);
    if (reads.has_call) return Decline(reason, "scalar calls cannot be duplicated into prefetch");
    for (const auto* var : reads.vars) {
      if (!As<ScalarType>(var->GetType()) || var->GetKind() == ObjectKind::IterArg) {
        return Decline(reason, "scalar address computation depends on carried or tile data");
      }
    }
    plan.scalars.insert(assign->var_.get());
    return true;
  }

  bool Analyze(const ForStmtPtr& op, LoopPlan& plan, std::string& reason) {
    plan.slots = op->GetAttr<int>(kPipelineStagesAttr, 0);
    auto start = transform_utils::EvalConstInt(op->start_);
    auto stop = transform_utils::EvalConstInt(op->stop_);
    auto step = transform_utils::EvalConstInt(op->step_);
    if (plan.slots < 2 || plan.slots > 4 || !start || !step || *start < 0 || *step <= 0) {
      return Decline(reason, "requires stage 2..4, static nonnegative start and positive step");
    }
    plan.start = *start;
    plan.step = *step;
    plan.dynamic_trips = !stop.has_value();
    if (plan.dynamic_trips) {
      const auto* backend = PassContext::CurrentBackend();
      const auto* swp = backend->GetExtension<backend::AscendLocalSoftwarePipelineSpec>();
      if (!(swp && swp->supports_runtime_bound)) {
        return Decline(reason, "backend has not enabled runtime-bound local software pipelines");
      }
    }
    const auto max_stop = std::max(plan.start, scalar_bounds_.const_int_bound(op->stop_).max_value);
    const auto max_extent = max_stop - plan.start;
    const auto max_trips = max_extent / plan.step + (max_extent % plan.step != 0);
    plan.needs_overflow_fallback =
        plan.dynamic_trips && max_trips > std::numeric_limits<int64_t>::max() - plan.slots;
    if (stop) plan.trips = transform_utils::ComputeStaticTripCount(*start, *stop, *step);
    ExprReads bound_reads;
    bound_reads.VisitExpr(op->stop_);
    if (bound_reads.has_call) return Decline(reason, "loop bound contains a call or task launch");
    if (!plan.dynamic_trips && plan.trips < plan.slots - 1) {
      return Decline(reason, "trip count is smaller than prefetch distance");
    }
    auto [body, yields] = SplitBodyYield(op->body_);
    plan.yields = std::move(yields);
    auto seq = As<SeqStmts>(body);
    if (!seq || plan.yields.size() != op->iter_args_.size()) {
      return Decline(reason, "requires a straight-line body with matching yields");
    }
    std::vector<AssignStmtPtr> statements;
    if (!CollectAssignments(body, statements, reason)) {
      return false;
    }
    std::map<const Var*, const Var*> tensor_roots;
    for (const auto& iter_arg : op->iter_args_) {
      auto init = AsVarLike(iter_arg->initValue_);
      // Exact TensorType intentionally excludes distributed window carries.
      if (!As<TensorType>(iter_arg->GetType()) || !init || !tensor_params_.count(init.get())) {
        return Decline(reason, "only ordinary output-tensor pass-through carries are supported");
      }
      tensor_roots[iter_arg.get()] = init.get();
    }
    std::set<const Var*> read_tensors;
    std::set<const Var*> written_tensors;
    std::set<const Var*> local_tiles;
    std::map<const Var*, size_t> consumer_counts;
    std::set<const Var*> non_store_consumers;
    std::set<const Var*> scratch_tiles;
    std::set<const Var*> read_tiles;
    for (const auto& assign : statements) {
      ExprReads reads;
      reads.VisitExpr(assign->value_);
      const auto consumer = As<Call>(assign->value_);
      const bool is_store = consumer && io_.IsStoreLike(consumer->op_);
      const bool is_view =
          consumer && op_predicates::IsBufferAliasingViewOp(consumer->op_->name_) &&
          OpRegistry::GetInstance().GetEntry(consumer->op_->name_).GetExecutionMemoryAccessEvidence() ==
              ExecutionMemoryAccessEvidence::NoAccess;
      if (is_view && !consumer->args_.empty()) {
        auto source = AsVarLike(consumer->args_[0]);
        if (!source) return Decline(reason, "view has no source variable");
        if (!CompatibleSlotTypes(assign->var_->GetType(), source->GetType())) {
          return Decline(reason, "view does not preserve a complete slot's physical storage");
        }
        plan.aliases[assign->var_.get()] = AliasRoot(plan, source.get());
      }
      // ExprReads deduplicates operands within one statement: add(x, x) is one
      // consumer, while two separate computations of x are two consumers.
      for (const auto* var : reads.vars) {
        const auto* root = AliasRoot(plan, var);
        if (As<TileType>(var->GetType()) && !is_view) {
          ++consumer_counts[root];
          if (!is_store) non_store_consumers.insert(root);
        }
      }
      if (As<ScalarType>(assign->var_->GetType())) {
        if (!AnalyzeScalar(assign, plan, reason)) return false;
      } else {
        auto call = As<Call>(assign->value_);
        if (!call || !call->op_ || !OpRegistry::GetInstance().IsRegistered(call->op_->name_)) {
          return Decline(reason, "requires registered tile operations; submits and aliases are unsupported");
        }
        for (const auto& arg : call->args_) {
          ExprReads arg_reads;
          arg_reads.VisitExpr(arg);
          if (arg_reads.has_call) return Decline(reason, "nested calls are unsupported");
        }
        if (io_.IsLoadLike(call->op_)) {
          if (!AnalyzeLoad(assign, call, plan, read_tensors, reason)) return false;
          local_tiles.insert(assign->var_.get());
        } else if (io_.IsStoreLike(call->op_)) {
          if (!AnalyzeStore(assign, call, tensor_params_, tensor_roots, written_tensors, reason)) {
            return false;
          }
          const auto& entry = OpRegistry::GetInstance().GetEntry(call->op_->name_);
          for (size_t i = 0; i < call->args_.size(); ++i) {
            if (!As<TileType>(call->args_[i]->GetType()) ||
                !ArgEffectReads(entry.GetArgEffect(i, call->kwargs_))) {
              continue;
            }
            auto source = AsVarLike(call->args_[i]);
            if (!source || !local_tiles.count(source.get())) {
              return Decline(reason, "store source is not a local tile with known storage ownership");
            }
            plan.store_sources.insert(source.get());
          }
        } else {
          if (!AnalyzeCompute(assign, call, local_tiles, plan, scratch_tiles, read_tiles, reason)) {
            return false;
          }
          local_tiles.insert(assign->var_.get());
        }
      }
    }
    if (plan.loads.empty() || written_tensors.empty()) {
      return Decline(reason, "requires both a GM load and store");
    }
    for (const auto* scratch : scratch_tiles) {
      if (read_tiles.count(scratch)) return Decline(reason, "workspace is also read as loop data");
    }
    for (const auto* root : read_tensors) {
      if (written_tensors.count(root)) {
        return Decline(reason, "a prefetched input may alias a written tensor");
      }
    }
    for (size_t i = 0; i < op->iter_args_.size(); ++i) {
      auto value = AsVarLike(plan.yields[i]);
      if (!value || !tensor_roots.count(value.get()) ||
          tensor_roots.at(value.get()) != tensor_roots.at(op->iter_args_[i].get())) {
        return Decline(reason, "yield changes tensor identity or carries computed data");
      }
    }
    for (const auto* load : plan.loads) {
      if (consumer_counts[load] > 1) {
        return Decline(reason, "a prefetched tile has multiple consumer statements");
      }
    }
    for (const auto* source : plan.store_sources) {
      if (non_store_consumers.count(AliasRoot(plan, source))) {
        return Decline(reason, "a stored tile is also consumed by compute");
      }
    }
    // Fixed-address multi_tile buffers require their physical slot stride to
    // satisfy target alignment. This is an encoding check, not a UB budget.
    const auto* handler = PassContext::CurrentBackendHandler();
    for (const auto& [owner, base] : plan.bases) {
      auto bytes =
          utils::StaticPhysicalAllocationBytes(As<TileType>(owner->GetType()), MemorySpace::Vec, handler);
      if (!bytes) return Decline(reason, "slot size is not statically known");
      if (backend::BackendConfig::IsConfigured()) {
        const auto alignment = backend::GetBackend()->GetMemAlignment(MemorySpace::Vec);
        if (alignment > 0 && *bytes % alignment != 0) {
          return Decline(reason, "slot stride is not aligned for a multi-buffer region");
        }
      }
    }
    return true;
  }

  static const Var* AliasRoot(const LoopPlan& plan, const Var* var) {
    auto it = plan.aliases.find(var);
    return it == plan.aliases.end() ? var : it->second;
  }

  bool AnalyzeLoad(const AssignStmtPtr& assign, const CallPtr& call, LoopPlan& plan,
                   std::set<const Var*>& reads, std::string& reason) {
    if (!IsOp(call, "tile.load") || call->args_.empty() ||
        !IsDenseVecTile(As<TileType>(assign->var_->GetType()))) {
      return Decline(reason, "loads require unbound, full, static 2D Vec tiles");
    }
    auto source = AsVarLike(call->args_[0]);
    if (!source || !tensor_params_.count(source.get())) {
      return Decline(reason, "load source is not a direct GM parameter");
    }
    for (size_t i = 1; i < call->args_.size(); ++i) {
      ExprReads arg_reads;
      arg_reads.VisitExpr(call->args_[i]);
      for (const auto* var : arg_reads.vars) {
        if (!As<ScalarType>(var->GetType()) || var->GetKind() == ObjectKind::IterArg) {
          return Decline(reason, "load address depends on non-scalar or carried data");
        }
      }
    }
    reads.insert(source.get());
    plan.loads.insert(assign->var_.get());
    DeclareRegion(plan, assign->var_);
    return true;
  }

  void DeclareRegion(LoopPlan& plan, const VarPtr& owner) {
    plan.bases[owner.get()] = std::make_shared<Var>(
        "pipe_" + owner->name_hint_ + "_" + std::to_string(next_region_++), GetPtrType(), owner->span_);
  }

  static bool AnalyzeStore(const AssignStmtPtr& assign, const CallPtr& call,
                           const std::set<const Var*>& tensor_params, std::map<const Var*, const Var*>& roots,
                           std::set<const Var*>& writes, std::string& reason) {
    auto alias_arg = op_predicates::BuiltinWritebackArgIndex(call->op_, call->args_.size());
    if (!IsOp(call, "tile.store") || !alias_arg || !As<TensorType>(assign->var_->GetType())) {
      return Decline(reason, "only ordinary tile.store writes are supported");
    }
    auto target = AsVarLike(call->args_[*alias_arg]);
    if (!target) return Decline(reason, "store target has unresolved tensor identity");
    const auto known = roots.find(target.get());
    const Var* root = known != roots.end()                ? known->second
                      : tensor_params.count(target.get()) ? target.get()
                                                          : nullptr;
    if (!root) return Decline(reason, "store target has unresolved tensor identity");
    const auto& entry = OpRegistry::GetInstance().GetEntry(call->op_->name_);
    if (entry.GetArgEffect(*alias_arg, call->kwargs_) != ArgEffect::Write) {
      return Decline(reason, "atomic and read-modify-write stores are unsupported");
    }
    roots[assign->var_.get()] = root;
    writes.insert(root);
    return true;
  }

  bool AnalyzeCompute(const AssignStmtPtr& assign, const CallPtr& call,
                      const std::set<const Var*>& local_tiles, LoopPlan& plan,
                      std::set<const Var*>& scratch_tiles, std::set<const Var*>& read_tiles,
                      std::string& reason) const {
    auto definition = [&](const Var* root) -> CallPtr {
      auto original = definitions_.calls.find(root);
      return original == definitions_.calls.end() ? nullptr : original->second;
    };
    const bool view = plan.aliases.count(assign->var_.get()) != 0;
    if (!IsDenseVecTile(As<TileType>(assign->var_->GetType()))) {
      return Decline(reason, "compute result requires an unbound full static Vec tile");
    }
    const auto& entry = OpRegistry::GetInstance().GetEntry(call->op_->name_);
    if ((!view && entry.GetExecutionMemoryAccessEvidence() != ExecutionMemoryAccessEvidence::Functional &&
         !entry.HasDeclaredArgEffects()) ||
        entry.IsNoDuplicate() || entry.GetCrossCoreRole() ||
        (!view && op_predicates::OutputInheritsSourceBuffer(call->op_->name_))) {
      return Decline(reason, "compute lacks a functional execution-memory contract");
    }
    for (size_t i = 0; i < call->args_.size(); ++i) {
      const auto effect = entry.GetArgEffect(i, call->kwargs_);
      // Workspace effects may read and write scratch. Retain the lane contract
      // fallback for legacy reductions whose workspace effects are undeclared.
      const bool scratch =
          (entry.IsWorkspaceArg(i) && ArgEffectWrites(effect)) ||
          (!entry.HasDeclaredArgEffect(i) && entry.GetLaneInvariantArgKind(i) == LaneInvariantArg::Scratch);
      if (effect != ArgEffect::Read && !scratch) {
        return Decline(reason, "compute mutates non-workspace input data");
      }
      ExprReads reads;
      reads.VisitExpr(call->args_[i]);
      for (const auto* var : reads.vars) {
        if (As<TileType>(var->GetType())) {
          const auto* root = AliasRoot(plan, var);
          if (scratch) {
            auto def = definition(root);
            if (!def || !IsOp(def, "tile.create") || !IsDenseVecTile(As<TileType>(root->GetType()))) {
              return Decline(reason, "workspace must own an unbound full tile.create allocation");
            }
            scratch_tiles.insert(root);
          } else if (!view) {
            read_tiles.insert(root);
          }
          if (!local_tiles.count(var)) {
            auto def = definition(root);
            if (!def || op_predicates::OutputInheritsSourceBuffer(def->op_->name_) ||
                !IsDenseVecTile(As<TileType>(var->GetType()))) {
              return Decline(reason, "external tile has unresolved storage ownership");
            }
          }
        } else if (!As<ScalarType>(var->GetType())) {
          return Decline(reason, "compute consumes a non-tile memory object");
        }
      }
    }
    return true;
  }

  static ExprPtr SourceIndex(const LoopPlan& plan, const ExprPtr& logical, const Span& span) {
    if (auto constant = As<ConstInt>(logical)) {
      return MakeConstIndex(plan.start + constant->value_ * plan.step, span);
    }
    ExprPtr index = logical;
    if (plan.step != 1) index = MakeMul(index, MakeConstIndex(plan.step, span), span);
    return plan.start == 0 ? index : MakeAdd(MakeConstIndex(plan.start, span), index, span);
  }

  static TypePtr SlotType(const TypePtr& type, const VarPtr& base, const ExprPtr& logical, int64_t slots,
                          const Span& span, const ExprPtr& explicit_slot = nullptr) {
    ExprPtr index;
    if (explicit_slot) {
      index = explicit_slot;
    } else if (auto constant = As<ConstInt>(logical)) {
      index = MakeConstIndex(constant->value_ % slots, span);
    } else {
      index = MakeFloorMod(logical, MakeConstIndex(slots, span), span);
    }
    auto memref = std::make_shared<MemRef>(base, int64_t{0}, uint64_t{0}, span, true,
                                           static_cast<uint64_t>(slots), std::make_optional(index));
    return CloneTypeWithMemRef(type, std::optional<MemRefPtr>(memref));
  }

  struct Iteration {
    std::vector<StmtPtr> stmts;
    std::vector<ExprPtr> yields;
  };

  static Iteration CloneIteration(const ForStmtPtr& op, const LoopPlan& plan, const ExprPtr& logical,
                                  const std::vector<ExprPtr>& carries, bool producer,
                                  const ExprPtr& explicit_slot = nullptr) {
    std::unordered_map<const Var*, ExprPtr> seeds{
        {op->loop_var_.get(), SourceIndex(plan, logical, op->span_)}};
    for (size_t i = 0; i < op->iter_args_.size(); ++i) seeds[op->iter_args_[i].get()] = carries[i];
    auto clone = DeepClone(op->body_, seeds);
    std::unordered_map<const Var*, ExprPtr> replacements;
    std::map<const Var*, const Var*> originals;
    for (const auto& [original, fresh] : clone.var_map) {
      originals[fresh.get()] = original;
      // Only input loads own slots. InitMemRef derives mandatory views from
      // their source instead of giving each view a new allocation.
      if (plan.loads.count(original)) {
        auto type = SlotType(fresh->GetType(), plan.bases.at(original), logical, plan.slots, fresh->span_,
                             explicit_slot);
        auto replacement = std::make_shared<Var>(fresh->name_hint_, type, fresh->span_);
        replacements[fresh.get()] = replacement;
        originals[replacement.get()] = original;
      }
    }
    // Rewrite the whole clone once. Constructing the substitution mutator for
    // every assignment would copy an O(N) map O(N) times.
    auto rebound = transform_utils::Substitute(clone.cloned_body, replacements);
    auto [body, yields] = SplitBodyYield(rebound);
    auto seq = As<SeqStmts>(body);
    INTERNAL_CHECK_SPAN(seq, op->span_) << "Internal error: cloned software pipeline body must be a sequence";
    Iteration result;
    std::function<StmtPtr(const StmtPtr&)> filter = [&](const StmtPtr& stmt) -> StmtPtr {
      if (auto sequence = As<SeqStmts>(stmt)) {
        std::vector<StmtPtr> kept;
        for (const auto& child : sequence->stmts_) {
          if (auto selected = filter(child)) kept.push_back(selected);
        }
        return SeqStmts::Flatten(std::move(kept), sequence->span_);
      }
      // Nested consumers stay entirely in the current iteration.
      if (As<ForStmt>(stmt)) return producer ? nullptr : stmt;
      auto assign = As<AssignStmt>(stmt);
      INTERNAL_CHECK_SPAN(assign, op->span_)
          << "Internal error: eligible pipeline statement must be an assignment";
      const auto* original = originals.at(assign->var_.get());
      const bool load = plan.loads.count(original) != 0;
      if (producer && !load && !plan.scalars.count(original)) return nullptr;
      if (!producer && load) {
        auto type = As<TileType>(assign->var_->GetType());
        const auto& span = assign->span_;
        auto shape = std::make_shared<MakeTuple>(type->shape_, span);
        // Keep the selected slot on both the variable and the Call, matching
        // an explicit pinned annotation after a print/parse roundtrip.
        auto call = std::make_shared<Call>(OpRegistry::GetInstance().GetOp("tile.create"),
                                           std::vector<ExprPtr>{shape},
                                           std::vector<std::pair<std::string, std::any>>{
                                               {"dtype", type->dtype_},
                                               {"target_memory", type->memory_space_.value_or(MemorySpace::Vec)}},
                                           type, span);
        auto marked = call;
        marked->attrs_.emplace_back(kSoftwarePipelineSlotsAttr, true);
        return std::make_shared<AssignStmt>(assign->var_, marked, span);
      }
      if (load) {
        const auto call = As<Call>(assign->value_);
        // Rebinding a load into a slot changes both its destination and result
        // type. Exact structural comparison now verifies this storage metadata.
        auto attrs = call->attrs_;
        attrs.emplace_back(kSoftwarePipelineSlotsAttr, true);
        auto marked = std::make_shared<Call>(call->op_, call->args_, call->kwargs_, std::move(attrs),
                                             assign->var_->GetType(), call->span_);
        return std::make_shared<AssignStmt>(assign->var_, marked, assign->span_);
      }
      return assign;
    };
    for (const auto& stmt : seq->stmts_) {
      if (auto selected = filter(stmt)) result.stmts.push_back(selected);
    }
    if (!producer) result.yields = std::move(yields);
    return result;
  }

  /// One guarded body for runtime trip counts: no independently allocated tail.
  /// Slot ordinals are materialized outside the guard so backend-inserted waits
  /// dominate both branches. Address computations and loads stay inside it.
  static StmtPtr BuildPositiveDynamic(const ForStmtPtr& op, const LoopPlan& plan) {
    const auto& span = op->span_;
    const auto zero = MakeConstIndex(0, span);
    const auto one = MakeConstIndex(1, span);
    const auto start = MakeConstIndex(plan.start, span);
    const auto step = MakeConstIndex(plan.step, span);
    const auto distance = MakeConstIndex(plan.slots - 1, span);
    auto extent = MakeSub(op->stop_, start, span);
    // ceil(extent / step) without extent + step - 1 overflow.
    auto count =
        MakeAdd(MakeFloorDiv(extent, step, span), MakeMin(MakeFloorMod(extent, step, span), one, span), span);
    auto trips = std::make_shared<Var>(op->loop_var_->name_hint_ + "_trips", op->loop_var_->GetType(), span);
    std::vector<StmtPtr> result;
    auto carries = pipeline_loop::InitValueExprs(op->iter_args_);
    for (int64_t i = 0; i < plan.slots - 1; ++i) {
      auto ordinal = MakeConstIndex(i, span);
      auto preload = CloneIteration(op, plan, ordinal, carries, true);
      result.push_back(std::make_shared<IfStmt>(
          MakeLt(ordinal, trips, span),
          std::make_shared<ControlFlowBody>(std::move(preload.stmts), std::vector<ExprPtr>{}, span),
          std::make_shared<ControlFlowBody>(span), std::vector<VarPtr>{}, span));
    }
    auto iv = std::make_shared<Var>(op->loop_var_->name_hint_ + "_pipe", op->loop_var_->GetType(), span);
    std::vector<IterArgPtr> iter_args;
    carries.clear();
    for (const auto& original : op->iter_args_) {
      auto arg = pipeline_loop::MakeFreshIterArg(original, original->initValue_);
      iter_args.push_back(arg);
      carries.push_back(arg);
    }
    auto current = CloneIteration(op, plan, iv, carries, false);
    // Keep the canonical iv + lead spelling recognized by backend rotation.
    // An explicit bounded fast path proves this addition cannot overflow;
    // larger counts retain the original sequential loop below.
    auto more = MakeLt(iv, MakeSub(trips, distance, span), span);
    auto future = MakeAdd(iv, distance, span);
    auto slot =
        std::make_shared<Var>(op->loop_var_->name_hint_ + "_next_slot", op->loop_var_->GetType(), span);
    auto next = CloneIteration(op, plan, future, carries, true, slot);
    std::vector<StmtPtr> body{
        std::make_shared<AssignStmt>(slot, MakeFloorMod(future, MakeConstIndex(plan.slots, span), span),
                                     span),
        std::make_shared<IfStmt>(
            more, std::make_shared<ControlFlowBody>(std::move(next.stmts), std::vector<ExprPtr>{}, span),
            std::make_shared<ControlFlowBody>(span), std::vector<VarPtr>{}, span)};
    body.insert(body.end(), current.stmts.begin(), current.stmts.end());
    auto limit = MakeConstIndex(std::numeric_limits<int64_t>::max() - plan.slots, span);
    auto fast_returns = plan.needs_overflow_fallback
                            ? pipeline_loop::MakeFreshReturnVars(op->return_vars_, "_pipeline")
                            : op->return_vars_;
    result.push_back(std::make_shared<ForStmt>(
        iv, zero, MakeMin(trips, limit, span), one, iter_args,
        std::make_shared<ControlFlowBody>(std::move(body), std::move(current.yields), span), fast_returns,
        span, ForKind::Sequential,
        std::vector<std::pair<std::string, std::any>>{
            {kSoftwarePipelineSlotsAttr, static_cast<int>(plan.slots)}}));
    if (!plan.needs_overflow_fallback) {
      result.insert(result.begin(), std::make_shared<AssignStmt>(trips, count, span));
      return SeqStmts::Flatten(std::move(result), span);
    }
    auto cloned = DeepClone(op);
    auto slow = MutableCopy(As<ForStmt>(cloned.cloned_body));
    slow->kind_ = ForKind::Sequential;
    slow->attrs_ = StripAttr(slow->attrs_, kPipelineStagesAttr);
    std::vector<StmtPtr> fallback{slow};
    return SeqStmts::Flatten(
        {std::make_shared<AssignStmt>(trips, count, span),
         std::make_shared<IfStmt>(
             MakeLe(trips, limit, span),
             std::make_shared<ControlFlowBody>(std::move(result),
                                               pipeline_loop::ReturnVarsAsExprs(fast_returns), span),
             std::make_shared<ControlFlowBody>(std::move(fallback),
                                               pipeline_loop::ReturnVarsAsExprs(slow->return_vars_), span),
             op->return_vars_, span)},
        span);
  }

  static StmtPtr BuildDynamic(const ForStmtPtr& op, const LoopPlan& plan) {
    const auto& span = op->span_;
    auto positive = MutableCopy(op);
    positive->return_vars_ = pipeline_loop::MakeFreshReturnVars(op->return_vars_, "_nonempty");
    std::vector<StmtPtr> then_stmts{BuildPositiveDynamic(positive, plan)};
    auto else_body = std::make_shared<ControlFlowBody>(std::vector<StmtPtr>{},
                                                       pipeline_loop::InitValueExprs(op->iter_args_), span);
    // Subtract only in the nonempty domain. Computing max(stop-start, 0)
    // outside this guard overflows for stop=INT64_MIN and a positive start.
    return std::make_shared<IfStmt>(
        MakeGt(op->stop_, MakeConstIndex(plan.start, span), span),
        std::make_shared<ControlFlowBody>(std::move(then_stmts),
                                          pipeline_loop::ReturnVarsAsExprs(positive->return_vars_), span),
        else_body, op->return_vars_, span);
  }

  static StmtPtr Build(const ForStmtPtr& op, const LoopPlan& plan) {
    if (plan.dynamic_trips) return BuildDynamic(op, plan);
    const auto& span = op->span_;
    const int64_t prefetch = plan.slots - 1;
    std::vector<StmtPtr> result;
    auto carries = pipeline_loop::InitValueExprs(op->iter_args_);
    for (int64_t i = 0; i < prefetch; ++i) {
      auto preload = CloneIteration(op, plan, MakeConstIndex(i, span), carries, true);
      result.insert(result.end(), preload.stmts.begin(), preload.stmts.end());
    }
    if (plan.trips > prefetch) {
      auto iv = std::make_shared<Var>(op->loop_var_->name_hint_ + "_pipe", op->loop_var_->GetType(), span);
      std::vector<IterArgPtr> iter_args;
      std::vector<ExprPtr> steady_carries;
      for (size_t i = 0; i < op->iter_args_.size(); ++i) {
        auto arg = pipeline_loop::MakeFreshIterArg(op->iter_args_[i], carries[i]);
        iter_args.push_back(arg);
        steady_carries.push_back(arg);
      }
      auto next = CloneIteration(op, plan, OffsetIndex(iv, prefetch, span), steady_carries, true);
      auto current = CloneIteration(op, plan, iv, steady_carries, false);
      next.stmts.insert(next.stmts.end(), current.stmts.begin(), current.stmts.end());
      auto returns = pipeline_loop::MakeFreshReturnVars(op->return_vars_, "_steady");
      result.push_back(std::make_shared<ForStmt>(
          iv, MakeConstIndex(0, span), MakeConstIndex(plan.trips - prefetch, span), MakeConstIndex(1, span),
          iter_args,
          std::make_shared<ControlFlowBody>(std::move(next.stmts), std::move(current.yields), span), returns,
          span, ForKind::Sequential,
          std::vector<std::pair<std::string, std::any>>{
              {kSoftwarePipelineSlotsAttr, static_cast<int>(plan.slots)}}));
      carries = pipeline_loop::ReturnVarsAsExprs(returns);
    }
    for (int64_t i = plan.trips - prefetch; i < plan.trips; ++i) {
      auto drain = CloneIteration(op, plan, MakeConstIndex(i, span), carries, false);
      result.insert(result.end(), drain.stmts.begin(), drain.stmts.end());
      carries = std::move(drain.yields);
    }
    for (size_t i = 0; i < op->return_vars_.size(); ++i) {
      result.push_back(std::make_shared<AssignStmt>(op->return_vars_[i], carries[i], span));
    }
    return SeqStmts::Flatten(std::move(result), span);
  }

  // This path does not speculate on memory aliasing. The entire body must
  // have no GM writes, communication, control-dependent loads or unknown ops.
  static bool ReadOnlyBody(const ControlFlowBodyPtr& body) {
    for (const auto& stmt : transform_utils::FlattenToStmts(body->stmts_)) {
      if (auto loop = As<ForStmt>(stmt)) {
        if (loop->kind_ != ForKind::Sequential || !ReadOnlyBody(loop->body_)) return false;
        continue;
      }
      auto a = As<AssignStmt>(stmt);
      if (!a) return false;
      auto call = As<Call>(a->value_);
      if (!call) {
        ExprReads reads;
        reads.VisitExpr(a->value_);
        if (reads.has_call || (!As<ScalarType>(a->var_->GetType()) && !AsVarLike(a->value_))) return false;
        continue;
      }
      if (!ExprReads::Independent(call)) return false;
      if (!IsOp(call, "tile.create") && !IsOp(call, "tile.load") &&
          !IsOp(call, "tile.move") && !IsOp(call, "tile.extract") &&
          !IsOp(call, "tile.transpose_view") && !IsOp(call, "tile.matmul") &&
          !IsOp(call, "tile.matmul_acc")) return false;
    }
    return true;
  }

 public:
  static StmtPtr Prefetch(const ForStmtPtr& op) {
    LoopPlan plan;
    plan.slots = op->GetAttr<int>(kSoftwarePipelineSlotsAttr, 0);
    if (plan.slots != 2 || !ReadOnlyBody(op->body_)) return op;
    plan.trips = As<ConstInt>(op->stop_)->value_;
    plan.step = 1;
    if (plan.trips < 2) return op;
    std::string reason;
    std::set<const Var*> local;
    const auto body = transform_utils::FlattenToStmts(op->body_->stmts_);
    const bool gm = std::any_of(body.begin(), body.end(), [](const StmtPtr& stmt) {
      auto a = As<AssignStmt>(stmt);
      auto call = a ? As<Call>(a->value_) : nullptr;
      return call && IsOp(call, "tile.load");
    });
    for (const auto& stmt : body) {
      auto a = As<AssignStmt>(stmt);
      if (!a) {
        for (const auto& out : As<ForStmt>(stmt)->return_vars_) local.insert(out.get());
        continue;
      }
      local.insert(a->var_.get());
      auto call = As<Call>(a->value_);
      const bool transfer = !gm && call && (IsOp(call, "tile.extract") || IsOp(call, "tile.move"));
      const bool load = transfer || (call && IsOp(call, "tile.load"));
      if (!load && (call || !As<ScalarType>(a->var_->GetType()))) continue;
      ExprReads reads;
      // ReadOnlyBody already ruled out nested calls. Visit all operands,
      // including attributes, when checking loop-carried dependencies.
      reads.VisitExpr(a->value_);
      for (const Var* input : reads.vars) {
        if (input->GetKind() == ObjectKind::IterArg ||
            (local.count(input) && !plan.scalars.count(input))) return op;
      }
      if (!load) {
        if (!AnalyzeScalar(a, plan, reason)) return op;
        continue;
      }
      auto tile = GetTileTypeWithMemRef(a->var_->GetType());
      if (!tile || (transfer ? (tile->memory_space_ != MemorySpace::Left &&
                               tile->memory_space_ != MemorySpace::Right)
                            : tile->memory_space_ != MemorySpace::Mat) ||
          !call->GetAttr<bool>(kSoftwarePipelineSlotsAttr, false)) return op;
      if (transfer) {
        auto input = As<TileType>(call->args_.front()->GetType());
        if (!input || input->memory_space_ != MemorySpace::Mat) return op;
      }
      plan.loads.insert(a->var_.get());
      plan.bases[a->var_.get()] = GetDefinedMemRef(tile)->base_;
    }
    if (plan.loads.empty()) return op;
    return Build(op, plan);
  }

 private:
  std::set<const Var*> tensor_params_;
  IOCategoryOps io_;
  TileDefinitions definitions_;
  arith::Analyzer scalar_bounds_;
  int next_region_ = 0;
  bool inside_pipeline_ = false;
};

/// A single-buffer operand must wait for its last reader. Keep independent
/// rotating loads ahead of that wait on MTE2 and issue the matching ready
/// operand first on MTE1.
/// Only adjacent, independent transfers are exchanged. This never hoists a
/// read across a store, branch, computation or loop boundary.
ForStmtPtr PrioritizeReadyOperands(const ForStmtPtr& loop) {
  if (loop->GetAttr<int>(kSoftwarePipelineSlotsAttr, 0) != 2) return loop;
  const auto& body = loop->body_->stmts_->stmts_;
  size_t first = 0;
  while (first < body.size()) {
    auto a = As<AssignStmt>(body[first]);
    if (!a || !As<ScalarType>(a->var_->GetType())) break;
    ++first;
  }
  if (first == body.size()) return loop;
  auto load = [](const StmtPtr& stmt) -> AssignStmtPtr {
    auto a = As<AssignStmt>(stmt);
    auto call = a ? As<Call>(a->value_) : nullptr;
    if (!call || !IsOp(call, "tile.load")) return nullptr;
    auto tile = As<TileType>(a->var_->GetType());
    return tile && tile->memory_space_ == MemorySpace::Mat ? a : nullptr;
  };
  auto late = load(body[first]);
  if (!late || As<TileType>(late->var_->GetType())->memref_ ||
      !ExprReads::Independent(As<Call>(late->value_))) return loop;
  std::set<const Var*> ready;
  size_t end = first + 1;
  for (; end < body.size(); ++end) {
    auto a = load(body[end]);
    if (!a) break;
    auto call = As<Call>(a->value_);
    if (!call->GetAttr<bool>(kSoftwarePipelineSlotsAttr, false) ||
        !ExprReads::Independent(call, late->var_.get())) return loop;
    ready.insert(a->var_.get());
  }
  if (ready.empty()) return loop;

  auto source = [](const CallPtr& call) -> VarPtr {
    return call && !call->args_.empty() ? AsVarLike(call->args_.front()) : nullptr;
  };
  auto transfer = [](const AssignStmtPtr& a, bool rotating) -> CallPtr {
    auto op = a ? As<Call>(a->value_) : nullptr;
    if (!op || (!IsOp(op, "tile.extract") && !IsOp(op, "tile.move"))) return nullptr;
    auto t = As<TileType>(a->var_->GetType());
    if (!t || (t->memory_space_ != MemorySpace::Left && t->memory_space_ != MemorySpace::Right))
      return nullptr;
    if (rotating ? !op->GetAttr<bool>(kSoftwarePipelineSlotsAttr, false) : t->memref_.has_value())
      return nullptr;
    return op;
  };

  // Both loads and their independent local transfers must be schedulable.
  // A direct matmul can bypass the wait only if its second operand rotates
  // in both MAT and L0. A shared MAT operand has multiple nested reductions.
  std::vector<size_t> consumers;
  std::optional<size_t> direct;
  for (size_t i = end; i < body.size(); ++i) {
    auto a = As<AssignStmt>(body[i]);
    auto op = a ? As<Call>(a->value_) : nullptr;
    if (op && IsOp(op, "tile.transpose_view") && ready.count(source(op).get())) {
      ready.insert(a->var_.get());
      continue;
    }
    auto inner = As<ForStmt>(body[i]);
    if (inner && inner->kind_ != ForKind::Pipeline) return loop;
    if (!inner && (!consumers.empty() || end != first + 2 || body.size() != i + 3)) return loop;
    const auto& stmts = inner ? inner->body_->stmts_->stmts_ : body;
    const size_t at = inner ? 0 : i;
    if (stmts.size() < at + 3) return loop;
    auto x = As<AssignStmt>(stmts[at]);
    auto y = As<AssignStmt>(stmts[at + 1]);
    auto lhs = transfer(x, false);
    auto rhs = transfer(y, !inner);
    if (source(lhs) != late->var_ || !ready.count(source(rhs).get())) return loop;
    if (As<TileType>(x->var_->GetType())->memory_space_ == As<TileType>(y->var_->GetType())->memory_space_)
      return loop;
    if (!ExprReads::Independent(lhs) || !ExprReads::Independent(rhs, x->var_.get())) return loop;
    auto compute = transform_utils::GetCallFromStmt(stmts[at + 2]);
    if (!compute || (!IsOp(compute, "tile.matmul") && !IsOp(compute, "tile.matmul_acc"))) return loop;
    const auto& args = compute->args_;
    if (std::find(args.begin(), args.end(), x->var_) == args.end() ||
        std::find(args.begin(), args.end(), y->var_) == args.end()) return loop;
    if (!inner) {
      direct = i;
      break;
    }
    consumers.push_back(i);
  }
  if (!direct && consumers.size() < 2) return loop;
  auto scheduled = body;
  std::rotate(scheduled.begin() + first, scheduled.begin() + first + 1, scheduled.begin() + end);
  if (direct) {
    std::swap(scheduled[*direct], scheduled[*direct + 1]);
  } else {
    // Only the first use can be stalled by the current single-buffer refill.
    auto inner = MutableCopy(As<ForStmt>(body[consumers.front()]));
    auto moves = inner->body_->stmts_->stmts_;
    std::swap(moves[0], moves[1]);
    inner->body_ = inner->body_->WithStmts(std::move(moves));
    scheduled[consumers.front()] = inner;
  }
  auto result = MutableCopy(loop);
  result->body_ = loop->body_->WithStmts(std::move(scheduled));
  return result;
}

}  // namespace

StmtPtr PrefetchReadOnlyTiles(const ForStmtPtr& loop) {
  return SoftwarePipelineMutator::Prefetch(PrioritizeReadyOperands(loop));
}

FunctionPtr LowerSoftwarePipeline(const FunctionPtr& func) {
  SoftwarePipelineMutator mutator(func);
  auto body = mutator.VisitStmt(func->body_);
  if (!mutator.changed) return func;
  auto result = MutableCopy(func);
  result->body_ = body;
  return result;
}

}  // namespace pypto::ir
