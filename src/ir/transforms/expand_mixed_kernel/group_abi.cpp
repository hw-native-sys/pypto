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

#include "src/ir/transforms/expand_mixed_kernel/group_abi.h"

#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/call_shape_binding.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/deep_clone_utils.h"
#include "pypto/ir/transforms/utils/loop_state_repair.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/transforms/utils/wrapper_call_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "src/ir/transforms/utils/call_argument_attrs.h"
#include "src/ir/transforms/utils/writeback_rewriter.h"

namespace pypto {
namespace ir {
namespace expand_mixed_kernel {

namespace {

using loop_repair::BuildDefMap;
const auto& FlattenBody = transform_utils::FlattenToStmts;

// ============================================================================
// Hand-written Group ABI normalization
// ============================================================================

/// Runtime MixedKernels subslots share one CoreTaskArgs payload. Auto-expanded
/// Groups already satisfy that contract because both member calls forward the
/// complete Group signature. A hand-written Group may call AIC/AIV functions
/// with different subsets, however, so normalize both members to the Group ABI
/// before orchestration codegen (#2097).

class KernelCallCounter : public IRVisitor {
 public:
  [[nodiscard]] size_t Count(const std::string& name) const {
    auto it = counts_.find(name);
    return it == counts_.end() ? 0 : it->second;
  }

 protected:
  void VisitExpr_(const CallPtr& op) override {
    CountCallee(op->op_);
    IRVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const SubmitPtr& op) override {
    CountCallee(op->op_);
    IRVisitor::VisitExpr_(op);
  }

 private:
  void CountCallee(const OpPtr& op) {
    if (auto gv = std::dynamic_pointer_cast<const GlobalVar>(op)) ++counts_[gv->name_];
  }

  std::unordered_map<std::string, size_t> counts_;
};

/// Ascend910 no-split cross-core pipes need both AIV sub-lanes to execute:
/// lane 0 performs the real work while SplitVectorKernel synthesizes a
/// zero-valid-shape replay on lane 1 so every hardware pipe handshake is
/// balanced. Auto-expanded mixed kernels are stamped in ExpandMixedFunction;
/// hand-written AIC/AIV Groups need the same inference here.
class NoSplitCrossCoreTransportCollector : public IRVisitor {
 public:
  [[nodiscard]] bool UsesNoSplitTransportOnly() const { return uses_transport_ && !uses_split_transport_; }

 protected:
  void VisitExpr_(const CallPtr& op) override {
    if (op_predicates::IsTPush(op) || op_predicates::IsTPop(op) || op_predicates::IsTFree(op)) {
      uses_transport_ = true;
      uses_split_transport_ = uses_split_transport_ || op->GetKwarg<int>("split", 0) != 0;
    }
    IRVisitor::VisitExpr_(op);
  }

 private:
  bool uses_transport_ = false;
  bool uses_split_transport_ = false;
};

bool NeedsInferredNoSplitDualAivDispatch(const FunctionPtr& func) {
  if (!func || func->func_type_ != FunctionType::AIV || !pypto::backend::BackendConfig::IsConfigured()) {
    return false;
  }
  const auto* pass_context = PassContext::Current();
  const auto* backend = pass_context ? pass_context->GetBackend() : backend::BackendConfig::GetBackend();
  const auto& abi = backend->RequireExtension<backend::AscendTargetSpec>().kernel_abi;
  if (!abi.requires_no_split_dual_aiv_dispatch || func->GetAttr<bool>(kAttrDualAivDispatch, false) ||
      func->HasAttr(kAttrExternalSource) || func->requires_runtime_binding_) {
    return false;
  }
  if (auto mode = func->GetSplitMode(); mode.has_value() && *mode != SplitMode::None) {
    return false;
  }

  NoSplitCrossCoreTransportCollector collector;
  collector.VisitStmt(func->body_);
  return collector.UsesNoSplitTransportOnly();
}

/// Detect an unsplit AIV member that carries a hard vector barrier
/// (`MIX`/`AIV`). SplitVectorKernel rewrites such members for dual-AIV lane
/// participation when they belong to a mixed Group; if the same AIV function is
/// also called outside that Group (e.g. from a standalone SPMD launch), we must
/// clone a Group-private adapter here so the standalone caller keeps its
/// original single-AIV function.
class MixedHardBarrierIsolationCollector : public IRVisitor {
 public:
  [[nodiscard]] bool NeedsIsolation() const { return has_hard_vector_barrier_ && !has_split_transport_; }

 protected:
  void VisitExpr_(const CallPtr& op) override {
    if (core_affinity::IsHardVectorBarrier(op)) {
      has_hard_vector_barrier_ = true;
    }
    if (op_predicates::IsGmFifoEntryOp(op)) {
      has_split_transport_ |= op->GetKwarg<int>("split", 0) == 1;
    } else if (op_predicates::IsTPush(op) || op_predicates::IsTPop(op) || op_predicates::IsTFree(op)) {
      has_split_transport_ |= op->GetKwarg<int>("split", 0) != 0;
    }
    IRVisitor::VisitExpr_(op);
  }

 private:
  bool has_hard_vector_barrier_ = false;
  bool has_split_transport_ = false;
};

bool NeedsMixedHardBarrierIsolation(const FunctionPtr& func, const KernelCallCounter& call_counter) {
  if (!func || func->func_type_ != FunctionType::AIV || !func->body_ ||
      call_counter.Count(func->name_) <= 1 || func->HasAttr(kAttrExternalSource) ||
      func->requires_runtime_binding_ || func->HasAttr(kAttrDualAivDispatch) ||
      func->GetAttr<bool>(kAttrSplitAiv, false)) {
    return false;
  }
  if (auto mode = func->GetSplitMode(); mode.has_value() && *mode != SplitMode::None) {
    return false;
  }
  MixedHardBarrierIsolationCollector collector;
  collector.VisitStmt(func->body_);
  return collector.NeedsIsolation();
}

FunctionPtr WithDualAivDispatch(const FunctionPtr& func) {
  auto result = MutableCopy(func);
  auto attrs = result->attrs_;
  attrs.erase(std::remove_if(attrs.begin(), attrs.end(),
                             [](const auto& kv) { return kv.first == kAttrDualAivDispatch; }),
              attrs.end());
  attrs.emplace_back(kAttrDualAivDispatch, true);
  result->attrs_ = std::move(attrs);
  return result;
}

bool IsCanonicalGroupMemberCall(const CallPtr& call, const FunctionPtr& callee, const FunctionPtr& group) {
  if (!call || !callee || !group) return false;
  if (call->args_.size() != group->params_.size() || callee->params_.size() != group->params_.size()) {
    return false;
  }
  for (size_t i = 0; i < group->params_.size(); ++i) {
    auto arg = AsVarLike(call->args_[i]);
    if (!arg || arg.get() != group->params_[i].get()) return false;
  }
  return true;
}

/// Detect AIC/AIV kernels that participate in Tile FIFO or reserved-buffer storage.
/// Reused across multiple Groups, such members need 1:1:1 Group-private copies so
/// each Group owns isolated FIFO ring allocations and peer_func pairings.
bool HasTileFifoOrReservedStorage(const FunctionPtr& func) {
  if (!func || !func->body_ || func->HasAttr(kAttrExternalSource) || func->requires_runtime_binding_) {
    return false;
  }
  class Detector : public IRVisitor {
   public:
    bool found = false;

   protected:
    void VisitExpr_(const CallPtr& op) override {
      if (found) return;
      if (op_predicates::IsTilePipeInitializer(op) || IsOp(op, "system.reserve_buffer") ||
          IsOp(op, "system.import_peer_buffer") || IsOp(op, "tile.bind_reserved_mat") ||
          (IsOp(op, "tile.alloc") && op->HasKwarg("shared_id"))) {
        found = true;
        return;
      }
      IRVisitor::VisitExpr_(op);
    }
  } detector;
  detector.VisitStmt(func->body_);
  return detector.found;
}

/// Rewrite import_peer_buffer / remote tile.alloc peer_func when a reused pair
/// receives Group-private adapter names.
class PeerFuncRewriter : public IRMutator {
 public:
  explicit PeerFuncRewriter(std::unordered_map<std::string, std::string> rename_map)
      : rename_map_(std::move(rename_map)) {}

 protected:
  ExprPtr VisitExpr_(const CallPtr& op) override {
    auto visited = As<Call>(IRMutator::VisitExpr_(op));
    INTERNAL_CHECK_SPAN(visited != nullptr, op->span_) << "Call mutation produced a non-Call expression";

    auto builtin = As<Op>(visited->op_);
    const bool is_peer_op =
        builtin && (IsOp(builtin, "system.import_peer_buffer") ||
                    (IsOp(builtin, "tile.alloc") && visited->GetKwarg<bool>("is_remote", false)));
    if (!is_peer_op) return visited;

    auto kwargs = visited->kwargs_;
    bool changed = false;
    for (auto& [key, value] : kwargs) {
      if (key != "peer_func") continue;
      auto peer = std::any_cast<std::string>(&value);
      if (!peer) continue;
      auto it = rename_map_.find(*peer);
      if (it == rename_map_.end()) continue;
      value = it->second;
      changed = true;
    }
    if (!changed) return visited;
    return std::make_shared<Call>(visited->op_, visited->args_, std::move(kwargs), visited->attrs_,
                                  visited->GetType(), visited->span_);
  }

 private:
  std::unordered_map<std::string, std::string> rename_map_;
};

using GroupAbiArgIndices = std::unordered_map<const Expr*, int32_t>;

using CalleeOutputSummaries =
    std::unordered_map<const Function*, std::vector<return_lineage::ReturnedValueBinding>>;

// Preserve output identity before asking whether its storage aliases a Group
// parameter. An unknown param_index is still a real producer output: it must
// be materialized by tensor-to-tile lowering, not silently captured by a peer.
// Summaries are callee-relative and shared across Groups; producer instances
// and SSA definitions are indexed separately for each Group call site.
class GroupOutputBindings {
 public:
  struct Output {
    FunctionPtr callee;
    size_t position = 0;
    const return_lineage::ReturnedValueBinding* binding;
  };

  GroupOutputBindings(const FunctionPtr& group, ProgramPtr program, CalleeOutputSummaries& summaries)
      : program_(std::move(program)), summaries_(summaries) {
    BuildDefMap(FlattenBody(group->body_), definitions_);
    class CallCollector : public IRVisitor {
     public:
      explicit CallCollector(GroupOutputBindings& owner) : owner_(owner) {}

     protected:
      void VisitExpr_(const CallPtr& call) override {
        owner_.RecordProducer(call, call->op_);
        IRVisitor::VisitExpr_(call);
      }
      void VisitExpr_(const SubmitPtr& submit) override {
        owner_.RecordProducer(submit, submit->op_);
        IRVisitor::VisitExpr_(submit);
      }

     private:
      GroupOutputBindings& owner_;
    } collector(*this);
    collector.VisitStmt(group->body_);
  }

  const Output* Find(const ExprPtr& expr) {
    if (!expr) return nullptr;
    if (auto it = outputs_.find(expr.get()); it != outputs_.end()) {
      return it->second;
    }
    // A provisional miss guards malformed cyclic definitions. Alias prefixes
    // are compressed so repeated arguments do not rescan their SSA chains.
    std::vector<const Expr*> path;
    ExprPtr current = expr;
    const Output* output = nullptr;
    while (current) {
      if (auto it = outputs_.find(current.get()); it != outputs_.end()) {
        output = it->second;
        break;
      }
      outputs_.emplace(current.get(), nullptr);
      path.push_back(current.get());
      if (auto var = AsVarLike(current)) {
        auto it = definitions_.find(var.get());
        auto definition = it != definitions_.end() ? As<AssignStmt>(it->second) : nullptr;
        current = definition ? definition->value_ : nullptr;
      } else if (auto projection = As<TupleGetItemExpr>(current)) {
        auto source = TupleSource(projection->tuple_);
        if (auto tuple = As<MakeTuple>(source)) {
          const auto pos = projection->index_;
          current = pos >= 0 && static_cast<size_t>(pos) < tuple->elements_.size()
                        ? tuple->elements_[static_cast<size_t>(pos)]
                        : nullptr;
        } else {
          output = At(source, projection->index_);
          break;
        }
      } else {
        // A direct single-result call has output position zero. A whole
        // multi-result tuple intentionally has no single output identity.
        auto it = producers_.find(current.get());
        if (it != producers_.end() && it->second.outputs.size() == 1) output = At(current, 0);
        break;
      }
    }
    for (const auto* item : path) outputs_[item] = output;
    return output;
  }

 private:
  struct Producer {
    std::vector<Output> outputs;
  };

  void RecordProducer(const ExprPtr& call, const OpPtr& op) {
    if (producers_.count(call.get())) return;
    auto global = As<GlobalVar>(op);
    auto callee = global ? program_->GetFunction(global->name_) : nullptr;
    if (!callee) return;
    auto it = summaries_.find(callee.get());
    if (it == summaries_.end()) {
      it = summaries_.emplace(callee.get(), return_lineage::AnalyzeReturnedValues(callee, program_)).first;
    }
    std::vector<Output> outputs;
    outputs.reserve(it->second.size());
    for (size_t i = 0; i < it->second.size(); ++i) outputs.push_back({callee, i, &it->second[i]});
    producers_.emplace(call.get(), Producer{std::move(outputs)});
  }

  const Output* At(const ExprPtr& expr, int64_t position) const {
    if (!expr || position < 0) return nullptr;
    auto it = producers_.find(expr.get());
    if (it == producers_.end() || static_cast<size_t>(position) >= it->second.outputs.size()) {
      return nullptr;
    }
    // A plain Call returning one TupleType has one logical output, but its
    // tuple[i] selects an element inside that output. Submit instead wraps
    // each declared output in an outer tuple alongside its TaskId.
    if (As<Call>(expr) && it->second.outputs.size() == 1 &&
        As<TupleType>(it->second.outputs[0].binding->type)) {
      return nullptr;
    }
    size_t pos = static_cast<size_t>(position);
    return &it->second.outputs[pos];
  }

  ExprPtr TupleSource(ExprPtr expr) {
    std::vector<const Expr*> path;
    auto finish = [&](const ExprPtr& source) {
      for (const auto* item : path) tuple_sources_[item] = source;
      return source;
    };
    while (expr) {
      if (auto it = tuple_sources_.find(expr.get()); it != tuple_sources_.end()) {
        return finish(it->second);
      }
      tuple_sources_.emplace(expr.get(), nullptr);
      path.push_back(expr.get());
      if (auto var = AsVarLike(expr)) {
        auto it = definitions_.find(var.get());
        auto definition = it != definitions_.end() ? As<AssignStmt>(it->second) : nullptr;
        expr = definition ? definition->value_ : nullptr;
      } else if (auto projection = As<TupleGetItemExpr>(expr)) {
        auto source = TupleSource(projection->tuple_);
        auto tuple = As<MakeTuple>(source);
        if (!tuple || projection->index_ < 0 ||
            static_cast<size_t>(projection->index_) >= tuple->elements_.size()) {
          return finish(nullptr);
        }
        expr = tuple->elements_[static_cast<size_t>(projection->index_)];
      } else {
        return finish(expr);
      }
    }
    return finish(nullptr);
  }

  ProgramPtr program_;
  CalleeOutputSummaries& summaries_;
  std::unordered_map<const Var*, StmtPtr> definitions_;
  std::unordered_map<const Expr*, Producer> producers_;
  // Producer vectors are immutable after construction, so cached pointers
  // retain the exact call-site/output identity for this Group's lifetime.
  std::unordered_map<const Expr*, const Output*> outputs_;
  std::unordered_map<const Expr*, ExprPtr> tuple_sources_;
};

GroupAbiArgIndices BuildGroupAbiArgIndices(const FunctionPtr& group, const WrapperCallInfo& aic,
                                           const WrapperCallInfo& aiv, const ProgramPtr& program,
                                           GroupOutputBindings& outputs) {
  class ArgExprCollector : public IRVisitor {
   public:
    std::vector<ExprPtr> exprs;

    void VisitExpr(const ExprPtr& expr) override {
      if (!expr || !seen_.insert(expr.get()).second) return;
      if (AsVarLike(expr) || As<TupleGetItemExpr>(expr)) exprs.push_back(expr);
      IRVisitor::VisitExpr(expr);
    }

   protected:
    // The lineage index follows carry initializers; collect only operands here.
    void VisitExpr_(const IterArgPtr& /*var*/) override {}

   private:
    std::unordered_set<const Expr*> seen_;
  } collector;
  for (const auto& call : {aic.inner_call, aiv.inner_call}) {
    for (const auto& arg : call->args_) collector.VisitExpr(arg);
  }

  // Trace whole projections as well as SSA variables. A tuple has no single
  // parameter root, but each selected complete-parameter writeback does.
  // The lineage utility excludes views and fresh buffers from these aliases.
  // Preserve output identities before resolving their storage, including
  // outputs with no parameter lineage. Reuse the expression tracer for the
  // binding itself so full type/view checks and tuple boundaries stay in one
  // place rather than tracing a substituted source with weaker checks.
  for (const auto& expr : collector.exprs) outputs.Find(expr);
  auto indices =
      return_lineage::TraceExprsToParamIndices(collector.exprs, group->body_, group->params_, program);
  GroupAbiArgIndices result;
  result.reserve(group->params_.size() + collector.exprs.size());
  for (size_t i = 0; i < group->params_.size(); ++i) {
    result.emplace(group->params_[i].get(), static_cast<int32_t>(i));
  }
  for (size_t i = 0; i < collector.exprs.size(); ++i) {
    if (auto index = indices[i]) {
      result.emplace(collector.exprs[i].get(), static_cast<int32_t>(index.value()));
    }
  }
  return result;
}

// Replace a complete projection before visiting its tuple: the tuple belongs
// to the Group and must not become a captured free variable in the adapter.
class GroupAbiArgSubstituter : public IRMutator {
 public:
  GroupAbiArgSubstituter(const GroupAbiArgIndices& indices, std::vector<VarPtr>& params) {
    for (const auto& [expr, index] : indices) {
      var_remap_.emplace(expr, params[static_cast<size_t>(index)]);
    }
    // A fresh Tensor[n] still carries the original Group's n until its type
    // is visited. Publish the final type-remapped Var into the signature before
    // substituting arguments, so every use names that exact parameter identity.
    // All initial mappings are seeded first to support forward shape references.
    for (auto& param : params) {
      auto final_param = As<Var>(VisitExpr(param));
      INTERNAL_CHECK_SPAN(final_param != nullptr, param->span_)
          << "Internal error: Group adapter parameter remapped to a non-Var expression";
      param = std::move(final_param);
    }
    for (const auto& [expr, index] : indices) {
      var_remap_[expr] = params[static_cast<size_t>(index)];
    }
  }

 protected:
  ExprPtr VisitExpr_(const TupleGetItemExprPtr& op) override {
    if (auto it = var_remap_.find(op.get()); it != var_remap_.end()) {
      return ResolveVarRemapHit(op.get(), it->second);
    }
    return IRMutator::VisitExpr_(op);
  }
};

// The slot map is local to this rewrite. The resulting kernels and the
// runtime share one physical signature, including peer-only writebacks.
struct MemberAdapter {
  FunctionPtr function;
  std::vector<int> slots;
};

class AdapterReturnRewriter : public IRMutator {
 public:
  explicit AdapterReturnRewriter(std::vector<ExprPtr> writable) : writable_(std::move(writable)) {}

 protected:
  StmtPtr VisitStmt_(const ReturnStmtPtr& op) override {
    // All delivered values have been proven to alias these parameters. Keep
    // inline effects in the original evaluation order, including packed calls.
    std::vector<StmtPtr> stmts;
    stmts.reserve(op->value_.size() + 1);
    for (const auto& value : op->value_) {
      if (!transform_utils::ExprContainsCallLike(value)) continue;
      auto var = std::make_shared<Var>("member_writeback_" + std::to_string(stmts.size()), value->GetType(),
                                       value->span_);
      stmts.push_back(std::make_shared<AssignStmt>(var, value, value->span_));
    }
    auto result = MutableCopy(op);
    result->value_ = writable_;
    if (stmts.empty()) return result;
    stmts.push_back(result);
    return SeqStmts::Flatten(std::move(stmts), op->span_);
  }

 private:
  std::vector<ExprPtr> writable_;
};

std::vector<int> AlignMemberResults(const ProgramPtr& program, const WrapperCallInfo& member,
                                    const GroupAbiArgIndices& indices, const FunctionPtr& group,
                                    const std::vector<VarPtr>& params, std::vector<TypePtr>& types,
                                    StmtPtr& body) {
  if (types.empty()) return {};
  std::vector<ExprPtr> writable;
  writable.reserve(params.size());
  std::vector<int> by_param(params.size(), -1);
  for (size_t i = 0; i < params.size(); ++i) {
    if (group->param_directions_[i] == ParamDirection::In || !AsTensorTypeLike(params[i]->GetType())) {
      continue;
    }
    by_param[i] = static_cast<int>(writable.size());
    writable.push_back(params[i]);
  }

  // Trace the original callee before substitution. Two equal-typed outputs
  // can be reversed, and an actual can itself be a peer's tuple projection.
  auto bindings = return_lineage::DeliveredParamIndices(member.inner_callee, program);
  std::vector<int> slots;
  slots.reserve(bindings.size());
  bool changed =
      bindings.size() != writable.size() || return_lineage::HasSingleTupleReturn(member.inner_callee);
  for (const auto& param : bindings) {
    // Legacy non-writeback returns have no canonical writable slot. Preserve
    // their value and type instead of guessing a carrier from the dtype.
    if (!param) return {};
    auto it = indices.find(member.inner_call->args_.at(*param).get());
    if (it == indices.end() || by_param[it->second] < 0) return {};
    int slot = by_param[it->second];
    changed |= slot != static_cast<int>(slots.size());
    slots.push_back(slot);
  }
  if (!changed || slots.empty()) return {};

  types.clear();
  types.reserve(writable.size());
  for (const auto& param : writable) types.push_back(param->GetType());
  body = AdapterReturnRewriter(std::move(writable)).VisitStmt(body);
  return slots;
}

MemberAdapter BuildGroupAbiAdapter(const ProgramPtr& program, const FunctionPtr& group,
                                   const WrapperCallInfo& member, const std::string& adapter_name,
                                   const std::unordered_map<std::string, std::string>& peer_renames,
                                   const GroupAbiArgIndices& canonical_arg_indices,
                                   GroupOutputBindings& outputs) {
  const auto& callee = member.inner_callee;
  const auto& call = member.inner_call;
  INTERNAL_CHECK(group != nullptr && callee != nullptr && call != nullptr)
      << "Internal error: incomplete Group member while normalizing its shared ABI";
  CHECK_SPAN(call->args_.size() == callee->params_.size(), call->span_)
      << "Group '" << group->name_ << "' calls member '" << callee->name_ << "' with " << call->args_.size()
      << " arguments, but its signature has " << callee->params_.size();

  std::vector<VarPtr> adapter_params;
  adapter_params.reserve(group->params_.size());
  for (const auto& param : group->params_) {
    auto fresh = std::make_shared<Var>(param->name_hint_, param->GetType(), param->span_);
    adapter_params.push_back(fresh);
  }
  GroupAbiArgSubstituter substitute_arg(canonical_arg_indices, adapter_params);
  std::unordered_set<const Var*> parameter_set;
  for (const auto& param : adapter_params) parameter_set.insert(param.get());

  // Resolve all actuals onto the fresh canonical parameters before inferring
  // type bindings, so their dimensions cannot capture the original Group ABI.
  std::vector<ExprPtr> adapter_args;
  adapter_args.reserve(callee->params_.size());
  for (size_t i = 0; i < callee->params_.size(); ++i) {
    auto argument = substitute_arg.VisitExpr(call->args_[i]);
    var_collectors::VarDefUseCollector uses;
    uses.VisitExpr(argument);
    for (const auto* var : uses.var_uses_ordered) {
      if (parameter_set.count(var)) continue;
      if (auto output = outputs.Find(call->args_[i])) {
        CHECK_SPAN(false, call->span_)
            << "Group '" << group->name_ << "' member '" << callee->name_ << "' argument " << i
            << " consumes output " << output->position << " of producer '" << output->callee->name_
            << "' without a caller-visible output binding. Materialize Tensor results with "
               "ConvertTensorToTileOps or declare an explicit Out parameter; device-computed scalar "
               "results require an explicit tensor output.";
      }
      CHECK_SPAN(false, call->span_) << "Cannot bind Group '" << group->name_ << "' member '" << callee->name_
                                     << "' argument " << i << ": Group-local value '" << var->name_hint_
                                     << "' has no output or parameter binding";
    }
    adapter_args.push_back(std::move(argument));
  }
  // Parameter substitution alone leaves member-local dimensions in aliases,
  // loop state, and return types. Seed DeepClone with the same type bindings
  // used by inline expansion, then give explicit parameter values precedence
  // when a scalar parameter also appears in shaped type metadata.
  auto member_to_adapter = DeduceCallTypeBindings(callee->params_, adapter_args);
  for (size_t i = 0; i < callee->params_.size(); ++i) {
    member_to_adapter[callee->params_[i].get()] = adapter_args[i];
  }
  auto cloned = DeepClone(callee->body_, member_to_adapter);
  StmtPtr adapter_body = cloned.cloned_body;
  if (!peer_renames.empty()) {
    adapter_body = PeerFuncRewriter(peer_renames).VisitStmt(adapter_body);
  }
  // Match DeepClone's one-step seed substitution: actual extent expressions
  // belong to the caller, so N -> N + 32 must not expand N a second time.
  CallShapeInstantiation substitute_member(member_to_adapter);
  std::vector<TypePtr> return_types;
  return_types.reserve(callee->return_types_.size());
  for (const auto& type : callee->return_types_) {
    return_types.push_back(substitute_member.InstantiateType(type));
  }

  auto slots = AlignMemberResults(program, member, canonical_arg_indices, group, adapter_params, return_types,
                                  adapter_body);
  auto function = std::make_shared<Function>(
      adapter_name, std::move(adapter_params), group->param_directions_, std::move(return_types),
      std::move(adapter_body), callee->span_, callee->func_type_, callee->level_, callee->role_,
      callee->attrs_, callee->requires_runtime_binding_, callee->ir_stage_);
  return {std::move(function), std::move(slots)};
}

class GroupMemberCallRewriter : public WritebackRewriter {
 public:
  GroupMemberCallRewriter(std::unordered_map<std::string, MemberAdapter> callees, const FunctionPtr& group,
                          GroupAbiArgIndices canonical_arg_indices)
      : callees_(std::move(callees)),
        canonical_args_(group->params_),
        flat_returns_(group->return_types_.size() > 1),
        canonical_arg_indices_(std::move(canonical_arg_indices)) {}

  static void ValidateMemberAttrs(const WrapperCallInfo& member,
                                  const GroupAbiArgIndices& canonical_arg_indices) {
    const auto& call = member.inner_call;
    RemapPositionalAttrs(call->attrs_, call->args_, call->op_, call->span_, canonical_arg_indices);
  }

 protected:
  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    direct_ = op->value_.get();
    auto updated = As<AssignStmt>(IRMutator::VisitStmt_(op));
    direct_ = nullptr;
    if (auto call = As<Call>(op->value_)) {
      updated = BindAssignment(updated, call->op_);
    } else if (auto submit = As<Submit>(op->value_)) {
      updated = BindAssignment(updated, submit->op_);
    }
    if (updated && updated->value_ != op->value_ && As<Var>(updated->var_)) {
      auto type = WithCarriedMemRef(GetAuthoritativeAssignmentType(updated->var_->GetType(), updated->value_),
                                    updated->var_->GetType());
      if (!structural_equal(type, updated->var_->GetType())) {
        // A specialized extent also changes the types of subsequent aliases.
        auto fresh = std::make_shared<Var>(updated->var_->name_hint_, type, updated->var_->span_);
        var_remap_[op->var_.get()] = fresh;
        auto result = MutableCopy(updated);
        result->var_ = std::move(fresh);
        updated = result;
      }
    }
    return WithPrefix(updated, op->span_);
  }

  StmtPtr VisitStmt_(const ReturnStmtPtr& op) override {
    auto stmt = IRMutator::VisitStmt_(op);
    if (flat_returns_ && stmt != op) {
      auto result = MutableCopy(As<ReturnStmt>(stmt));
      FlattenResults(result->value_, op->span_);
      stmt = result;
    }
    return WithPrefix(stmt, op->span_);
  }

  StmtPtr VisitStmt_(const EvalStmtPtr& op) override {
    direct_ = op->expr_.get();
    auto stmt = IRMutator::VisitStmt_(op);
    direct_ = nullptr;
    return WithPrefix(stmt, op->span_);
  }

  ControlFlowBodyPtr VisitControlFlowBody(const ControlFlowBodyPtr& body) override {
    auto saved = std::exchange(prefix_, {});
    auto result = IRMutator::VisitControlFlowBody(body);
    result = transform_utils::AppendInTrailingScope(result, prefix_);
    prefix_ = std::move(saved);
    return result;
  }

  ExprPtr VisitExpr_(const CallPtr& op) override { return Rewrite(op); }
  ExprPtr VisitExpr_(const SubmitPtr& op) override { return Rewrite(op); }

 private:
  template <typename T>
  ExprPtr Rewrite(const std::shared_ptr<const T>& op) {
    auto adapter = Lookup(op->op_);
    // Visit nested launches and Submit operands before replacing the arguments.
    auto visited = IRMutator::VisitExpr_(op);
    if (!adapter) return visited;
    auto submit = As<Submit>(visited);
    auto type = InstantiateResultType(adapter->function, op->GetType(), submit != nullptr);
    auto callee = std::make_shared<GlobalVar>(adapter->function->name_);
    std::vector<ExprPtr> args(canonical_args_.begin(), canonical_args_.end());
    auto attrs = RemapPositionalAttrs(op->attrs_, op->args_, op->op_, op->span_, canonical_arg_indices_);
    ExprPtr launch;
    if (submit) {
      launch =
          std::make_shared<Submit>(callee, std::move(args), submit->deps_, op->kwargs_, std::move(attrs),
                                   type, op->span_, submit->core_num_, submit->sync_start_,
                                   submit->allow_early_resolve_, submit->predicate_, submit->resource_deps_);
    } else {
      launch =
          std::make_shared<Call>(callee, std::move(args), op->kwargs_, std::move(attrs), type, op->span_);
    }
    if (op.get() == direct_) return launch;
    // Bind a direct return or inline projection once, in its own scope.
    if (!adapter->slots.empty()) {
      auto var = std::make_shared<Var>(callee->name_, op->GetType(), op->span_);
      return BindInlineResult(var, launch, adapter->slots, prefix_);
    }
    auto result = std::make_shared<Var>(callee->name_ + "_result", type, op->span_);
    prefix_.push_back(std::make_shared<AssignStmt>(result, launch, op->span_));
    return result;
  }

  const MemberAdapter* Lookup(const OpPtr& op) const {
    auto gv = As<GlobalVar>(op);
    auto it = gv ? callees_.find(gv->name_) : callees_.end();
    return it == callees_.end() ? nullptr : &it->second;
  }

  StmtPtr WithPrefix(const StmtPtr& stmt, const Span& span) {
    if (prefix_.empty()) return stmt;
    if (stmt) prefix_.push_back(stmt);
    return SeqStmts::Flatten(std::exchange(prefix_, {}), span);
  }

  AssignStmtPtr BindAssignment(const AssignStmtPtr& stmt, const OpPtr& op) {
    auto adapter = Lookup(op);
    if (!adapter || adapter->slots.empty()) return stmt;
    auto value = BindResult(stmt->var_, stmt->value_, adapter->slots, prefix_);
    if (!value) return nullptr;
    auto result = MutableCopy(stmt);
    result->value_ = value;
    return result;
  }

  TypePtr InstantiateResultType(const FunctionPtr& callee, const TypePtr& original, bool submit) const {
    // Preserve the existing void/legacy inferred-return contract when there is
    // no declared result. A nonempty result must follow the normalized callee,
    // rather than retain a type inferred from the member's old signature.
    if (callee->return_types_.empty()) return original;
    CallShapeMap bindings;
    for (size_t i = 0; i < canonical_args_.size(); ++i) {
      bindings.emplace(callee->params_[i].get(), canonical_args_[i]);
    }
    CallShapeInstantiation instantiate(std::move(bindings));
    std::vector<TypePtr> types;
    types.reserve(callee->return_types_.size());
    for (const auto& type : callee->return_types_) types.push_back(instantiate.InstantiateType(type));
    return MakeCallResultType(types, submit);
  }

  static call_attrs::Attributes RemapPositionalAttrs(const call_attrs::Attributes& source_attrs,
                                                     const std::vector<ExprPtr>& source_args,
                                                     const OpPtr& source_op, const Span& source_span,
                                                     const GroupAbiArgIndices& canonical_arg_indices) {
    // The widened signature needs fresh directions from DeriveCallDirections.
    // Explicit overrides survive only through their canonical Group argument.
    auto attrs = StripAttr(source_attrs, kAttrArgDirections);
    call_attrs::RemapOverrides(attrs, source_args.size(), source_span, [&](size_t old_index) {
      const auto it = canonical_arg_indices.find(source_args[old_index].get());
      CHECK_SPAN(it != canonical_arg_indices.end(), source_span)
          << "Cannot map pl.no_dep argument " << old_index << " of Group member '" << source_op->name_
          << "' to a canonical Group parameter";
      return it->second;
    });
    return attrs;
  }

  const Expr* direct_ = nullptr;
  std::vector<StmtPtr> prefix_;
  std::unordered_map<std::string, MemberAdapter> callees_;
  std::vector<VarPtr> canonical_args_;
  bool flat_returns_;
  GroupAbiArgIndices canonical_arg_indices_;
};

std::string ReserveAdapterName(const std::string& base, std::unordered_set<std::string>& used_names) {
  if (used_names.insert(base).second) return base;
  for (size_t suffix = 1;; ++suffix) {
    std::string candidate = base + "_" + std::to_string(suffix);
    if (used_names.insert(candidate).second) return candidate;
  }
}

}  // namespace

NormalizedGroups NormalizeHandWrittenGroupAbis(const ProgramPtr& program,
                                               const std::vector<FunctionPtr>& functions) {
  // Every Group queries the same immutable program. Reused members need one
  // callee analysis for this whole normalization, not one per private adapter.
  return_lineage::ScopedTraceCache lineage_cache;
  KernelCallCounter call_counter;
  for (const auto& func : functions) {
    if (func && func->body_) call_counter.VisitStmt(func->body_);
  }

  std::unordered_set<std::string> used_names;
  std::unordered_map<std::string, FunctionPtr> replacements;
  std::unordered_map<std::string, size_t> redirected_calls;
  std::vector<FunctionPtr> adapters;
  CalleeOutputSummaries output_summaries;
  for (const auto& func : functions) used_names.insert(func->name_);

  for (const auto& group : functions) {
    if (!group || group->func_type_ != FunctionType::Group) continue;

    WrapperCallInfo aic;
    WrapperCallInfo aiv;
    for (const auto& member : CollectInnerCalls(group, program)) {
      if (member.inner_callee->func_type_ == FunctionType::AIC && !aic.inner_call) {
        aic = member;
      } else if (member.inner_callee->func_type_ == FunctionType::AIV && !aiv.inner_call) {
        aiv = member;
      }
    }
    // AIV-only Groups and pre-expansion Groups are handled by their existing
    // dispatch paths. A mixed Group needs exactly the shared AIC/AIV ABI here.
    if (!aic.inner_call || !aiv.inner_call) continue;
    const bool needs_abi_normalization =
        !IsCanonicalGroupMemberCall(aic.inner_call, aic.inner_callee, group) ||
        !IsCanonicalGroupMemberCall(aiv.inner_call, aiv.inner_callee, group);
    const bool needs_dual_aiv_dispatch = NeedsInferredNoSplitDualAivDispatch(aiv.inner_callee);
    const bool needs_mixed_barrier_isolation = NeedsMixedHardBarrierIsolation(aiv.inner_callee, call_counter);
    const bool needs_fifo_group_isolation =
        (call_counter.Count(aic.inner_callee->name_) > 1 ||
         call_counter.Count(aiv.inner_callee->name_) > 1) &&
        !aic.inner_callee->HasAttr(kAttrExternalSource) && !aiv.inner_callee->HasAttr(kAttrExternalSource) &&
        !aic.inner_callee->requires_runtime_binding_ && !aiv.inner_callee->requires_runtime_binding_ &&
        (HasTileFifoOrReservedStorage(aic.inner_callee) || HasTileFifoOrReservedStorage(aiv.inner_callee));
    if (!needs_abi_normalization && !needs_dual_aiv_dispatch && !needs_mixed_barrier_isolation &&
        !needs_fifo_group_isolation) {
      continue;
    }

    if (needs_abi_normalization) {
      CHECK_SPAN(!aic.inner_callee->HasAttr(kAttrExternalSource) &&
                     !aiv.inner_callee->HasAttr(kAttrExternalSource) &&
                     !aic.inner_callee->requires_runtime_binding_ &&
                     !aiv.inner_callee->requires_runtime_binding_,
                 group->span_)
          << "Mixed Group '" << group->name_
          << "' has AIC/AIV members with different argument layouts. External or runtime-bound members "
             "cannot be adapted; declare both members with the same signature and forward the Group's full "
             "parameter list.";
    }

    const bool adapt_aic = needs_abi_normalization || (!aic.inner_callee->HasAttr(kAttrExternalSource) &&
                                                       !aic.inner_callee->requires_runtime_binding_);
    const bool exclusive_pair =
        call_counter.Count(aic.inner_callee->name_) == 1 && call_counter.Count(aiv.inner_callee->name_) == 1;
    const std::string aic_name = (!adapt_aic || exclusive_pair)
                                     ? aic.inner_callee->name_
                                     : ReserveAdapterName(group->name_ + "_aic_adapter", used_names);
    const std::string aiv_name = exclusive_pair
                                     ? aiv.inner_callee->name_
                                     : ReserveAdapterName(group->name_ + "_aiv_adapter", used_names);
    std::unordered_map<std::string, std::string> peer_renames = {{aiv.inner_callee->name_, aiv_name}};
    if (adapt_aic) peer_renames.emplace(aic.inner_callee->name_, aic_name);

    // First retain every producer return position, including non-parameter
    // results. Only then resolve each consumer argument to the storage supplied
    // at that call site. Tensor lowering has already made computed results
    // explicit Out parameters; missing carriers are diagnosed before cloning.
    GroupOutputBindings output_bindings(group, program, output_summaries);
    auto canonical_arg_indices = BuildGroupAbiArgIndices(group, aic, aiv, program, output_bindings);
    // Keep call-site metadata diagnostics ahead of body cloning: an invalid
    // no_dep argument must name its canonical-parameter binding failure before
    // a member adapter can report the same value as a missing output carrier.
    if (adapt_aic) GroupMemberCallRewriter::ValidateMemberAttrs(aic, canonical_arg_indices);
    GroupMemberCallRewriter::ValidateMemberAttrs(aiv, canonical_arg_indices);
    auto normalized_aiv = BuildGroupAbiAdapter(program, group, aiv, aiv_name, peer_renames,
                                               canonical_arg_indices, output_bindings);
    // Normalize member signatures before rebuilding their call result types.
    std::unordered_map<std::string, MemberAdapter> callees = {{aiv.inner_callee->name_, normalized_aiv}};
    MemberAdapter normalized_aic;
    if (adapt_aic) {
      normalized_aic = BuildGroupAbiAdapter(program, group, aic, aic_name, peer_renames,
                                            canonical_arg_indices, output_bindings);
      callees.emplace(aic.inner_callee->name_, normalized_aic);
    }
    auto mutable_group = MutableCopy(group);
    mutable_group->body_ =
        GroupMemberCallRewriter(std::move(callees), group, std::move(canonical_arg_indices))
            .VisitStmt(group->body_);
    if (needs_dual_aiv_dispatch) normalized_aiv.function = WithDualAivDispatch(normalized_aiv.function);
    if (exclusive_pair) {
      if (adapt_aic) replacements[aic_name] = normalized_aic.function;
      replacements[aiv_name] = normalized_aiv.function;
    } else {
      if (adapt_aic) {
        adapters.push_back(normalized_aic.function);
        ++redirected_calls[aic.inner_callee->name_];
      }
      adapters.push_back(normalized_aiv.function);
      ++redirected_calls[aiv.inner_callee->name_];
    }

    replacements[group->name_] = mutable_group;
  }

  std::vector<FunctionPtr> result;
  result.reserve(functions.size() + adapters.size());
  result.insert(result.end(), adapters.begin(), adapters.end());
  for (const auto& func : functions) {
    auto it = replacements.find(func->name_);
    if (it == replacements.end()) {
      const size_t total_calls = call_counter.Count(func->name_);
      auto redir = redirected_calls.find(func->name_);
      if (total_calls > 0 && redir != redirected_calls.end() && redir->second == total_calls &&
          HasTileFifoOrReservedStorage(func)) {
        continue;
      }
      result.push_back(func);
    } else {
      result.push_back(it->second);
    }
  }
  return {std::move(result)};
}

}  // namespace expand_mixed_kernel
}  // namespace ir
}  // namespace pypto
