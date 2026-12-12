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
#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/auto_name_utils.h"
#include "pypto/ir/transforms/utils/dist_tensor_alias_utils.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/verifier/verifier.h"
#include "src/ir/transforms/utils/async_completion.h"

namespace pypto {
namespace ir {

namespace {

using dist_tensor_alias::CtxInheritingArgIndex;
using dist_tensor_alias::DistParamAliasCollector;
using dist_tensor_alias::FunctionCtxPlan;
using dist_tensor_alias::ResolveResultCtxs;

[[nodiscard]] bool IsDistTensor(const ExprPtr& expr) {
  return expr && As<DistributedTensorType>(expr->GetType());
}

[[nodiscard]] bool HasDistTensorParam(const FunctionPtr& func) {
  if (!func) return false;
  for (const auto& param : func->params_) {
    if (As<DistributedTensorType>(param->GetType())) return true;
  }
  return false;
}

[[nodiscard]] std::string MakeCtxParamBaseName(const VarPtr& dist_param) {
  return auto_name::GetBaseName(dist_param->name_hint_) + "_ctx";
}

class LocalNameCollector : public IRVisitor {
 public:
  std::unordered_set<std::string> names;

 protected:
  void VisitStmt_(const AssignStmtPtr& op) override {
    if (op && op->var_) {
      names.insert(op->var_->name_hint_);
    }
    IRVisitor::VisitStmt_(op);
  }

  void VisitExpr_(const VarPtr& op) override {
    if (op) {
      names.insert(op->name_hint_);
    }
    IRVisitor::VisitExpr_(op);
  }
};

[[nodiscard]] std::string MakeUniqueName(const std::string& base_name,
                                         std::unordered_set<std::string>* used_names) {
  std::string name = base_name;
  size_t suffix = 1;
  while (used_names->count(name) != 0) {
    name = base_name + "_" + std::to_string(suffix);
    ++suffix;
  }
  used_names->insert(name);
  return name;
}

/// Host orchestration is the one place where get_comm_ctx is a real runtime
/// query: host codegen resolves it from the window's per-rank device context.
/// Chip orchestration and all lower/device functions must have the query
/// eliminated here, after the matching explicit CommCtx parameter is known.
[[nodiscard]] bool IsHostOrch(const FunctionPtr& func) {
  if (!func || !func->level_.has_value() || *func->level_ != Level::HOST) return false;
  return func->func_type_ == FunctionType::Orchestration ||
         (func->role_.has_value() && *func->role_ == Role::Orchestrator);
}

[[nodiscard]] FunctionCtxPlan BuildFunctionCtxPlan(const FunctionPtr& func, const ProgramPtr& program) {
  FunctionCtxPlan plan;
  if (!func) return plan;
  // SIMT helpers borrow only the rank-local GM pointer. Their verified scalar
  // subset cannot query communication contexts or perform distributed ops,
  // and SimtLaunchStmt does not carry the runtime kernel's CommCtx ABI.
  if (func->func_type_ == FunctionType::SIMT) return plan;
  plan.returned_param_indices = return_lineage::ExplicitReturnedParamIndices(func);
  plan.IndexTupleResult(func, program);
  std::unordered_set<std::string> used_names;
  for (const auto& param : func->params_) {
    used_names.insert(param->name_hint_);
  }
  LocalNameCollector collector;
  collector.VisitStmt(func->body_);
  used_names.insert(collector.names.begin(), collector.names.end());
  for (size_t i = 0; i < func->params_.size(); ++i) {
    const auto& param = func->params_[i];
    CHECK_SPAN(!IsHostOrch(func) || !IsA<CommCtxType>(param->GetType()), param->span_)
        << "HOST entry CommCtx parameters are supplied by MaterializeDistTensorCtx";
    if (!As<DistributedTensorType>(param->GetType())) continue;
    auto ctx = std::make_shared<Var>(MakeUniqueName(MakeCtxParamBaseName(param), &used_names),
                                     GetCommCtxType(), param->span_);
    plan.dist_param_indices.push_back(i);
    plan.param_to_ctx[param.get()] = ctx;
  }
  return plan;
}

[[nodiscard]] std::vector<ArgDirection> AppendCtxArgDirections(const std::vector<ArgDirection>& old_dirs,
                                                               size_t ctx_count) {
  auto dirs = old_dirs;
  dirs.reserve(dirs.size() + ctx_count);
  for (size_t i = 0; i < ctx_count; ++i) {
    dirs.push_back(ArgDirection::Scalar);
  }
  return dirs;
}

/// Describe a DistributedTensor value for a user-facing diagnostic.
[[nodiscard]] std::string DescribeDistValue(const ExprPtr& expr) {
  if (auto var = AsVarLike(expr)) return "'" + var->name_hint_ + "'";
  return "a DistributedTensor value";
}

class MaterializeDistTensorCtxMutator : public IRMutator {
 public:
  MaterializeDistTensorCtxMutator(ProgramPtr program,
                                  const std::unordered_map<std::string, FunctionCtxPlan>& plans)
      : program_(std::move(program)), plans_(plans) {}

  FunctionPtr VisitFunction(const FunctionPtr& func) override {
    current_func_ = func;
    definitions_.reset();
    submitting_sessions_.clear();
    handle_contexts_.reset();
    deferred_transfers_.reset();
    current_plan_ = nullptr;
    current_alias_to_ctx_.clear();
    current_tuple_to_ctx_.clear();
    pending_prefix_.clear();
    can_emit_prefix_ = false;
    local_ctx_names_.clear();
    for (const auto& param : func->params_) {
      local_ctx_names_.insert(param->name_hint_);
    }
    LocalNameCollector collector;
    collector.VisitStmt(func->body_);
    local_ctx_names_.insert(collector.names.begin(), collector.names.end());
    auto it = plans_.find(func->name_);
    if (it != plans_.end()) {
      current_plan_ = &it->second;
      DistParamAliasCollector alias_collector(program_, &plans_, current_plan_);
      alias_collector.VisitStmt(func->body_);
      current_alias_to_ctx_ = std::move(alias_collector.alias_to_ctx);
      current_tuple_to_ctx_ = std::move(alias_collector.tuple_to_ctx);
    }
    auto new_body = VisitStmt(func->body_);
    INTERNAL_CHECK_SPAN(pending_prefix_.empty(), func->span_)
        << "MaterializeDistTensorCtx: generated get_comm_ctx prefix was not attached to a statement";
    auto out = func;
    if (new_body.get() != func->body_.get()) {
      out =
          std::make_shared<Function>(func->name_, func->params_, func->param_directions_, func->return_types_,
                                     new_body, func->span_, func->func_type_, func->level_, func->role_,
                                     func->attrs_, func->requires_runtime_binding_, func->ir_stage_);
    }
    current_func_ = nullptr;
    current_plan_ = nullptr;
    current_alias_to_ctx_.clear();
    current_tuple_to_ctx_.clear();
    return out;
  }

 protected:
  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    pending_prefix_.clear();
    // A shared Call node may be evaluated by multiple SSA definitions with different consumers.
    current_lhs_ = op->var_.get();
    auto value = VisitExprWithPrefixSynthesis(op->value_);
    current_lhs_ = nullptr;
    if (pending_prefix_.empty() && value.get() == op->value_.get()) return op;

    auto assign = op;
    if (value.get() != op->value_.get()) {
      assign = std::make_shared<AssignStmt>(op->var_, value, op->span_, op->leading_comments_);
    }
    if (pending_prefix_.empty()) return assign;

    std::vector<StmtPtr> stmts = std::move(pending_prefix_);
    pending_prefix_.clear();
    stmts.push_back(assign);
    return SeqStmts::Flatten(std::move(stmts), op->span_);
  }

  StmtPtr VisitStmt_(const EvalStmtPtr& op) override {
    pending_prefix_.clear();
    auto expr = VisitExprWithPrefixSynthesis(op->expr_);
    if (pending_prefix_.empty() && expr.get() == op->expr_.get()) return op;

    auto eval = op;
    if (expr.get() != op->expr_.get()) {
      eval = std::make_shared<EvalStmt>(expr, op->span_, op->leading_comments_);
    }
    if (pending_prefix_.empty()) return eval;

    std::vector<StmtPtr> stmts = std::move(pending_prefix_);
    pending_prefix_.clear();
    stmts.push_back(eval);
    return SeqStmts::Flatten(std::move(stmts), op->span_);
  }

  StmtPtr VisitStmt_(const ReturnStmtPtr& op) override {
    pending_prefix_.clear();
    bool changed = false;
    std::vector<ExprPtr> values;
    values.reserve(op->value_.size());
    for (const auto& value : op->value_) {
      auto new_value = VisitExprWithPrefixSynthesis(value);
      changed = changed || new_value.get() != value.get();
      values.push_back(std::move(new_value));
    }
    if (pending_prefix_.empty() && !changed) return op;

    auto ret =
        changed ? std::make_shared<ReturnStmt>(std::move(values), op->span_, op->leading_comments_) : op;
    if (pending_prefix_.empty()) return ret;

    std::vector<StmtPtr> stmts = std::move(pending_prefix_);
    pending_prefix_.clear();
    stmts.push_back(ret);
    return SeqStmts::Flatten(std::move(stmts), op->span_);
  }

  ExprPtr VisitExpr_(const CallPtr& op) override {
    auto base = IRMutator::VisitExpr_(op);
    auto call = As<Call>(base);
    if (!call) return base;

    if (IsOp(call, "pld.system.make_session") &&
        call->GetKwarg<int>("engine", 0) == static_cast<int>(CommEngine::kRDMA)) {
      CHECK_SPAN(IsInCoreType(current_func_->func_type_), call->span_)
          << "RDMA sessions require InCore execution";
    }
    if (IsOp(call, "pld.system.wait_event")) {
      const auto producer = As<Call>(GetHandleDefinitions().EventProducer(op->args_[0]).value);
      if ((IsOp(producer, "pld.tile.put_async") || IsOp(producer, "pld.tile.get_async")) &&
          producer->args_.size() >= 4) {
        const auto builder = As<Call>(GetHandleDefinitions().Resolve(producer->args_[3]).value);
        CHECK_SPAN(!builder || builder->GetKwarg<int>("engine", 0) != static_cast<int>(CommEngine::kRDMA),
                   call->span_)
            << "RDMA wait_event is not supported in this phase; use defer_wait_event";
      }
    }

    if (IsOp(call, "pld.system.get_comm_ctx")) {
      INTERNAL_CHECK_SPAN(call->args_.size() == 1, call->span_)
          << "MaterializeDistTensorCtx: pld.system.get_comm_ctx expects exactly one argument";
      auto ctx = LookupExistingCtx(call->args_[0]);
      if (!ctx && IsHostOrch(current_func_)) return call;
      CHECK_SPAN(ctx, call->span_)
          << "Cannot resolve pld.system.get_comm_ctx(" << DescribeDistValue(call->args_[0]) << ") in '"
          << (current_func_ ? current_func_->name_ : std::string("<unknown>"))
          << "'. Outside host orchestration the query has no runtime representation, so the context must "
             "be reachable from a parameter of this function. Take "
          << DescribeDistValue(call->args_[0])
          << " as a parameter (or return it from a callee that does) instead of producing it locally.";
      // get_comm_ctx is an IR-level query, but it has no device-side runtime
      // representation.  Replace it with the explicit context SSA value so
      // PTO/InCore codegen never has to rediscover a tensor-to-context edge.
      return ctx;
    }

    const bool is_put = IsOp(call, "pld.tile.put_async");
    if (IsInCoreType(current_func_->func_type_) && (is_put || IsOp(call, "pld.tile.get_async"))) {
      const auto& window = call->args_[is_put ? 0 : 2];
      auto remote_ctx = LookupExistingCtx(window);
      auto session_ctx = LookupSessionCtx(op->args_[3]);
      const auto builder = As<Call>(GetHandleDefinitions().Resolve(op->args_[3]).value);
      const bool rdma = builder && builder->GetKwarg<int>("engine", 0) == static_cast<int>(CommEngine::kRDMA);
      if (rdma) {
        CHECK_SPAN(call->kwargs_.empty(), call->span_)
            << "RDMA Tile transfers do not support URMA CQE or submission controls";
      }
      CHECK_SPAN(remote_ctx && session_ctx && (rdma || session_ctx == remote_ctx), call->span_)
          << call->op_->name_
          << " requires a session from the same DistributedTensor parameter as its remote "
          << (is_put ? "destination " : "source ") << DescribeDistValue(window);
      // Standalone lowering can see an inline make_session before FlattenCallExpr.
      // Bind it once so a later event-only wait uses the same mutable session.
      if (current_lhs_ && !AsVarLike(call->args_[3])) {
        auto args = call->args_;
        auto session = std::make_shared<Var>(MakeUniqueName("urma_session", &local_ctx_names_),
                                             args[3]->GetType(), args[3]->span_);
        pending_prefix_.push_back(std::make_shared<AssignStmt>(session, args[3], args[3]->span_));
        args[3] = session;
        call = std::make_shared<Call>(call->op_, std::move(args), call->kwargs_, call->attrs_,
                                      call->GetType(), call->span_);
      }
      if (current_lhs_) submitting_sessions_[current_lhs_] = call->args_[3];
      if (!deferred_transfers_) deferred_transfers_ = CollectDeferredTileTransfers(current_func_->body_);
      auto attrs = call->attrs_;
      const std::string mode = deferred_transfers_->count(current_lhs_) ? "defer" : "wait";
      auto entry = std::find_if(attrs.begin(), attrs.end(), [](const auto& attr) {
        return attr.first == kAttrTileTransferCompletionMode;
      });
      if (entry != attrs.end()) {
        entry->second = mode;
      } else {
        attrs.emplace_back(kAttrTileTransferCompletionMode, mode);
      }
      return std::make_shared<Call>(call->op_, call->args_, call->kwargs_, std::move(attrs), call->GetType(),
                                    call->span_);
    }

    if (IsInCoreType(current_func_->func_type_) && IsOp(call, "pld.system.wait_event") &&
        call->args_.size() == 1) {
      const auto producer = GetHandleDefinitions().EventProducer(op->args_[0]);
      auto session = submitting_sessions_.find(AsVarLike(producer.identity).get());
      if (session != submitting_sessions_.end()) {
        return std::make_shared<Call>(call->op_, std::vector<ExprPtr>{call->args_[0], session->second},
                                      call->kwargs_, call->attrs_, call->GetType(), call->span_);
      }
    }

    auto callee = ResolveCallee(call->op_);
    if (!callee) return call;
    auto plan_it = plans_.find(callee->name_);
    if (plan_it == plans_.end()) return call;

    std::vector<ExprPtr> new_args = call->args_;
    AppendCtxArgs(plan_it->second, call->args_, call->span_, &new_args);

    auto attrs = call->attrs_;
    if (call->HasArgDirections()) {
      attrs = WithArgDirectionsAttr(
          std::move(attrs),
          AppendCtxArgDirections(call->GetArgDirections(), plan_it->second.dist_param_indices.size()));
    }
    return std::make_shared<Call>(call->op_, std::move(new_args), call->kwargs_, std::move(attrs),
                                  call->GetType(), call->span_);
  }

  ExprPtr VisitExpr_(const SubmitPtr& op) override {
    auto base = IRMutator::VisitExpr_(op);
    auto submit = As<Submit>(base);
    if (!submit) return base;
    auto callee = ResolveCallee(submit->op_);
    if (!callee) return submit;
    auto plan_it = plans_.find(callee->name_);
    if (plan_it == plans_.end()) return submit;

    std::vector<ExprPtr> new_args = submit->args_;
    AppendCtxArgs(plan_it->second, submit->args_, submit->span_, &new_args);

    auto attrs = submit->attrs_;
    if (submit->HasArgDirections()) {
      attrs = WithArgDirectionsAttr(
          std::move(attrs),
          AppendCtxArgDirections(submit->GetArgDirections(), plan_it->second.dist_param_indices.size()));
    }
    return std::make_shared<Submit>(submit->op_, std::move(new_args), submit->deps_, submit->kwargs_,
                                    std::move(attrs), submit->GetType(), submit->span_, submit->core_num_,
                                    submit->sync_start_, submit->allow_early_resolve_, submit->predicate_);
  }

 private:
  class PrefixSynthesisScope {
   public:
    explicit PrefixSynthesisScope(MaterializeDistTensorCtxMutator* owner)
        : owner_(owner), previous_(owner->can_emit_prefix_) {
      owner_->can_emit_prefix_ = true;
    }
    ~PrefixSynthesisScope() { owner_->can_emit_prefix_ = previous_; }

    PrefixSynthesisScope(const PrefixSynthesisScope&) = delete;
    PrefixSynthesisScope& operator=(const PrefixSynthesisScope&) = delete;

   private:
    MaterializeDistTensorCtxMutator* owner_;
    bool previous_;
  };

  ExprPtr VisitExprWithPrefixSynthesis(const ExprPtr& expr) {
    PrefixSynthesisScope scope(this);
    return VisitExpr(expr);
  }

  FunctionPtr ResolveCallee(const OpPtr& op) const {
    auto gvar = As<GlobalVar>(op);
    if (!gvar || !program_) return nullptr;
    return program_->GetFunction(gvar->name_);
  }

  std::vector<VarPtr> LookupReturnedCtxs(const ExprPtr& call_like) const {
    return ResolveResultCtxs(call_like, program_, plans_,
                             [this](const ExprPtr& arg) { return LookupExistingCtx(arg); });
  }

  VarPtr LookupExistingCtx(const ExprPtr& arg) const {
    if (!IsDistTensor(arg) || !current_plan_) return nullptr;
    if (auto var = AsVarLike(arg)) {
      auto param_it = current_plan_->param_to_ctx.find(var.get());
      if (param_it != current_plan_->param_to_ctx.end()) return param_it->second;
      auto alias_it = current_alias_to_ctx_.find(var.get());
      if (alias_it != current_alias_to_ctx_.end()) return alias_it->second;
      return nullptr;
    }

    if (auto get_item = As<TupleGetItemExpr>(arg); get_item && get_item->index_ >= 0) {
      const auto index = static_cast<size_t>(get_item->index_);
      if (auto tuple_var = AsVarLike(get_item->tuple_)) {
        auto tuple_it = current_tuple_to_ctx_.find(tuple_var.get());
        if (tuple_it == current_tuple_to_ctx_.end()) return nullptr;
        return index < tuple_it->second.size() ? tuple_it->second[index] : nullptr;
      }
      auto returned_ctxs = LookupReturnedCtxs(get_item->tuple_);
      return index < returned_ctxs.size() ? returned_ctxs[index] : nullptr;
    }

    if (auto call = As<Call>(arg)) {
      if (auto inherited = CtxInheritingArgIndex(call)) {
        return LookupExistingCtx(call->args_[*inherited]);
      }
    }

    auto returned_ctxs = LookupReturnedCtxs(arg);
    return returned_ctxs.size() == 1 ? returned_ctxs[0] : nullptr;
  }

  AsyncHandleDefinitions& GetHandleDefinitions() {
    if (!definitions_) return definitions_.emplace(current_func_->body_);
    return *definitions_;
  }

  // Trace the original get_comm_ctx queries to the same parameter identities
  // used to lower them. A session inherits the window identity of its context.
  VarPtr LookupSessionCtx(const ExprPtr& session) {
    auto source = [&](const ExprPtr& expr) -> std::pair<const Var*, VarPtr> {
      auto call = As<Call>(expr);
      const auto& ctx = IsOp(call, "pld.system.make_session") ? call->args_.front() : expr;
      auto query = As<Call>(ctx);
      if (IsOp(query, "pld.system.get_comm_ctx")) return {nullptr, LookupExistingCtx(query->args_.front())};
      return {AsVarLike(ctx).get(), nullptr};
    };
    const auto [var, ctx] = source(session);
    if (!var) return ctx;
    if (!handle_contexts_) {
      handle_contexts_ = GetHandleDefinitions().Values().CommonOrigins<VarPtr>(
          [](const TypePtr& t) { return IsA<AsyncSessionType>(t) || IsA<CommCtxType>(t); }, source);
    }
    auto it = handle_contexts_->find(var);
    return it == handle_contexts_->end() ? nullptr : it->second;
  }

  ExprPtr GetCtxForArg(const ExprPtr& arg, const Span& span) {
    if (!IsDistTensor(arg)) return nullptr;
    if (auto ctx = LookupExistingCtx(arg)) return ctx;
    // Only host orchestration can recover a context through the runtime query.
    // Chip orchestration and device functions must carry an explicit context
    // SSA value; leaving a synthesized get_comm_ctx in those functions would
    // give device codegen an operation with no runtime representation.
    CHECK_SPAN(IsHostOrch(current_func_), span)
        << "Cannot determine the communication context of DistributedTensor " << DescribeDistValue(arg)
        << " passed from '" << (current_func_ ? current_func_->name_ : std::string("<unknown>"))
        << "'. Only host orchestration can query a context at runtime; a chip-orchestration or device "
           "function must reach its DistributedTensor from one of its own parameters. Take "
        << DescribeDistValue(arg)
        << " as a parameter of this function (or return it from a callee that does) instead of producing "
           "it locally.";
    INTERNAL_CHECK_SPAN(can_emit_prefix_, span)
        << "MaterializeDistTensorCtx: cannot synthesize get_comm_ctx prefix in this expression context";
    std::string base_name = "dist";
    if (auto var = AsVarLike(arg)) {
      base_name = auto_name::GetBaseName(var->name_hint_);
    }
    auto ctx =
        std::make_shared<Var>(MakeUniqueName(base_name + "_ctx", &local_ctx_names_), GetCommCtxType(), span);
    auto call = OpRegistry::GetInstance().Create("pld.system.get_comm_ctx", {arg}, {}, span);
    pending_prefix_.push_back(std::make_shared<AssignStmt>(ctx, call, span));
    return ctx;
  }

  void AppendCtxArgs(const FunctionCtxPlan& plan, const std::vector<ExprPtr>& old_args, const Span& span,
                     std::vector<ExprPtr>* new_args) {
    for (auto param_idx : plan.dist_param_indices) {
      INTERNAL_CHECK_SPAN(param_idx < old_args.size(), span)
          << "MaterializeDistTensorCtx: call-like expression does not provide DistributedTensor arg at "
          << "callee param index " << param_idx;
      auto ctx = GetCtxForArg(old_args[param_idx], span);
      INTERNAL_CHECK_SPAN(ctx, span)
          << "MaterializeDistTensorCtx: expected DistributedTensor arg at callee param index " << param_idx;
      new_args->push_back(ctx);
    }
  }

  ProgramPtr program_;
  const std::unordered_map<std::string, FunctionCtxPlan>& plans_;
  FunctionPtr current_func_;
  const FunctionCtxPlan* current_plan_ = nullptr;
  std::unordered_map<const Var*, VarPtr> current_alias_to_ctx_;
  std::unordered_map<const Var*, std::vector<VarPtr>> current_tuple_to_ctx_;
  std::optional<AsyncHandleDefinitions> definitions_;
  std::unordered_map<const Var*, ExprPtr> submitting_sessions_;
  std::optional<std::unordered_map<const Var*, VarPtr>> handle_contexts_;
  const Var* current_lhs_ = nullptr;
  std::optional<std::unordered_set<const Var*>> deferred_transfers_;
  std::vector<StmtPtr> pending_prefix_;
  std::unordered_set<std::string> local_ctx_names_;
  bool can_emit_prefix_ = false;
};

[[nodiscard]] FunctionPtr ExtendFunctionSignature(const FunctionPtr& func, const FunctionCtxPlan& plan) {
  if (plan.dist_param_indices.empty()) return func;

  std::vector<VarPtr> params = func->params_;
  std::vector<ParamDirection> dirs = func->param_directions_;
  params.reserve(params.size() + plan.dist_param_indices.size());
  dirs.reserve(dirs.size() + plan.dist_param_indices.size());
  for (auto param_idx : plan.dist_param_indices) {
    auto it = plan.param_to_ctx.find(func->params_[param_idx].get());
    INTERNAL_CHECK(it != plan.param_to_ctx.end())
        << "MaterializeDistTensorCtx: missing ctx param for " << func->params_[param_idx]->name_hint_;
    params.push_back(it->second);
    dirs.push_back(ParamDirection::In);
  }
  return std::make_shared<Function>(func->name_, std::move(params), std::move(dirs), func->return_types_,
                                    func->body_, func->span_, func->func_type_, func->level_, func->role_,
                                    func->attrs_, func->requires_runtime_binding_, func->ir_stage_);
}

[[nodiscard]] ProgramPtr TransformProgram(const ProgramPtr& program) {
  std::unordered_map<std::string, FunctionCtxPlan> plans;
  for (const auto& [gvar, func] : program->functions_) {
    if (!HasDistTensorParam(func)) continue;
    auto plan = BuildFunctionCtxPlan(func, program);
    if (!plan.dist_param_indices.empty()) plans.emplace(func->name_, std::move(plan));
  }
  if (plans.empty()) return program;

  std::map<GlobalVarPtr, FunctionPtr, GlobalVarPtrLess> extended;
  for (const auto& [gvar, func] : program->functions_) {
    auto it = plans.find(func->name_);
    extended[gvar] = (it == plans.end()) ? func : ExtendFunctionSignature(func, it->second);
  }
  auto with_signatures = std::make_shared<Program>(std::move(extended), program->name_, program->span_);

  MaterializeDistTensorCtxMutator mutator(with_signatures, plans);
  return mutator.VisitProgram(with_signatures);
}

// ============================================================================
// DistTensorCtxMaterialized property verifier
// ============================================================================

/// Flags every `pld.system.get_comm_ctx` left outside host orchestration.
///
/// The pass eliminates the query by construction, but only for functions it
/// visits: a Program in which no function declares a DistributedTensor
/// parameter is returned untouched, and a context that never traces back to a
/// parameter cannot be resolved at all. Either way the query would reach device
/// codegen, which has no runtime representation for it. Checking the invariant
/// independently turns that into a diagnostic instead of unusable generated
/// code.
class GetCommCtxCallChecker : public IRVisitor {
 public:
  GetCommCtxCallChecker(std::vector<Diagnostic>& diagnostics, const FunctionPtr& func)
      : diagnostics_(diagnostics), func_name_(func->name_), host_(IsHostOrch(func)) {}

 protected:
  void VisitStmt_(const AssignStmtPtr& stmt) override {
    if (host_) {
      auto value = As<Call>(stmt->value_);
      if (value && IsOp(value, "pld.tensor.window")) local_views_.insert(stmt->var_.get());
    }
    IRVisitor::VisitStmt_(stmt);
  }

  void VisitExpr_(const CallPtr& op) override {
    IRVisitor::VisitExpr_(op);
    if (!op || !op->op_ || !IsOp(op, "pld.system.get_comm_ctx")) return;
    if (host_ && op->args_.size() == 1) {
      const auto& arg = op->args_.front();
      auto type = As<DistributedTensorType>(arg->GetType());
      if (type && (type->window_buffer_ || local_views_.count(AsVarLike(arg).get()))) return;
    }
    diagnostics_.emplace_back(
        DiagnosticSeverity::Error, "DistTensorCtxMaterialized", 0,
        "Function '" + func_name_ +
            "' still calls pld.system.get_comm_ctx. Only host orchestration may query a communication "
            "context at runtime; everywhere else MaterializeDistTensorCtx must have replaced it with the "
            "explicit CommCtx parameter, and device codegen cannot lower the query.",
        op->span_);
  }

 private:
  std::vector<Diagnostic>& diagnostics_;
  std::string func_name_;
  bool host_;
  std::unordered_set<const Var*> local_views_;
};

class DistTensorCtxMaterializedPropertyVerifierImpl : public PropertyVerifier {
 public:
  [[nodiscard]] std::string GetName() const override { return "DistTensorCtxMaterialized"; }

  void Verify(const ProgramPtr& program, std::vector<Diagnostic>& diagnostics) override {
    if (!program) return;
    for (const auto& [gv, func] : program->functions_) {
      if (!func || !func->body_) continue;
      GetCommCtxCallChecker checker(diagnostics, func);
      checker.VisitStmt(func->body_);
    }
  }
};

}  // namespace

PropertyVerifierPtr CreateDistTensorCtxMaterializedPropertyVerifier() {
  return std::make_shared<DistTensorCtxMaterializedPropertyVerifierImpl>();
}

namespace pass {

Pass MaterializeDistTensorCtx() {
  auto pass_func = [](const ProgramPtr& program) -> ProgramPtr { return TransformProgram(program); };
  return CreateProgramPass(pass_func, "MaterializeDistTensorCtx", kMaterializeDistTensorCtxProperties);
}

}  // namespace pass
}  // namespace ir
}  // namespace pypto
