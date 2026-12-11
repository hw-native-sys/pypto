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

/**
 * @file insert_mx_scale_addr_pass.cpp
 * @brief Insert tile.tget_scale_addr bindings before MX matmul consumers.
 *
 * Runs after InferTileMemorySpace so Left/LeftScale and Right/RightScale pairs
 * are already resolved. Reuse an unchanged binding within a straight-line region:
 * repeating it after a consumer would make PTOAS hoist it across that consumer
 * to the original scale fill. Track only the latest binding on each scale side,
 * since aliases can share mutable physical buffers. Other tile uses and control
 * flow invalidate the corresponding state conservatively.
 */

#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_mx_spec.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto {
namespace ir {
namespace {

bool IsResolvedMxScaleDataPair(const VarPtr& scale, const VarPtr& data) {
  auto scale_type = As<TileType>(scale->GetType());
  auto data_type = As<TileType>(data->GetType());
  if (!scale_type || !data_type) return false;
  auto scale_space = scale_type->GetMemorySpace();
  auto data_space = data_type->GetMemorySpace();
  if (!scale_space.has_value() || !data_space.has_value()) return false;
  const bool is_left = *scale_space == MemorySpace::LeftScale && *data_space == MemorySpace::Left;
  const bool is_right = *scale_space == MemorySpace::RightScale && *data_space == MemorySpace::Right;
  return is_left || is_right;
}

// Follow storage-preserving SSA edges. A move/extract allocates new storage,
// even when its source panel is a formal parameter.
class MxParameterStorage : public IRVisitor {
 public:
  explicit MxParameterStorage(const FunctionPtr& func) {
    for (const auto& param : func->params_) {
      auto tile = As<TileType>(param->GetType());
      if (!tile) continue;
      const auto space = tile->GetMemorySpace();
      if (space == MemorySpace::Left || space == MemorySpace::Right) parameter_payloads_.insert(param.get());
      if (space == MemorySpace::LeftScale || space == MemorySpace::RightScale) {
        scale_parameters_.insert(param.get());
      }
    }
    if (parameter_payloads_.empty()) return;
    VisitStmt(func->body_);
    // Propagate possible caller ownership once, including across loop backedges.
    // A purely local payload then needs no pair-sensitive search for any scale.
    std::map<const Var*, std::vector<const Var*>> users;
    for (const auto& [result, sources] : sources_) {
      for (const auto* source : sources.values) users[source].push_back(result);
    }
    std::vector<const Var*> pending(parameter_payloads_.begin(), parameter_payloads_.end());
    while (!pending.empty()) {
      const auto* value = pending.back();
      pending.pop_back();
      for (const auto* user : users[value]) {
        if (parameter_payloads_.insert(user).second) pending.push_back(user);
      }
    }
  }

  [[nodiscard]] bool ValidPair(const VarPtr& data, const VarPtr& scale) {
    if (!parameter_payloads_.count(data.get())) return true;
    std::vector<Pair> pending{{data.get(), scale.get()}};
    std::set<Pair> visited;
    while (!pending.empty()) {
      auto [d, s] = pending.back();
      pending.pop_back();
      if (!parameter_payloads_.count(d) || scale_parameters_.count(s) || valid_pairs_.count({d, s}) ||
          !visited.emplace(d, s).second) {
        continue;
      }
      const auto di = sources_.find(d);
      const auto si = sources_.find(s);
      const size_t data_order = di == sources_.end() ? 0 : di->second.order;
      const size_t scale_order = si == sources_.end() ? 0 : si->second.order;
      if (data_order == 0 && scale_order == 0) return false;
      // Two results/carries of the same join take the same arm/iteration.
      // Expand the later definition first so an intervening join on one
      // operand cannot destroy this correlation at an earlier common join.
      if (data_order == scale_order) {
        for (size_t i = 0; i < di->second.values.size(); ++i) {
          pending.emplace_back(di->second.values[i], si->second.values[i]);
        }
      } else if (data_order > scale_order) {
        for (auto value : di->second.values) pending.emplace_back(value, s);
      } else {
        for (auto value : si->second.values) pending.emplace_back(d, value);
      }
    }
    // Only a completed walk proves every reachable pair, including cycles.
    valid_pairs_.insert(visited.begin(), visited.end());
    return true;
  }

 private:
  using Pair = std::pair<const Var*, const Var*>;
  struct Sources {
    size_t order;
    std::vector<const Var*> values;
  };
  size_t next_order_ = 1;
  std::set<Pair> valid_pairs_;
  std::set<const Var*> scale_parameters_;
  std::set<const Var*> parameter_payloads_;
  std::map<const Var*, Sources> sources_;

  static const Var* StorageSource(ExprPtr value) {
    while (value) {
      if (auto var = AsVarLike(value)) return var.get();
      value = op_predicates::GetBufferAliasSource(value);
    }
    return nullptr;
  }

  void VisitExpr(const ExprPtr&) override {}

  void VisitStmt_(const AssignStmtPtr& op) override {
    if (!As<TileType>(op->var_->GetType())) return;
    if (const auto* src = StorageSource(op->value_)) {
      sources_[op->var_.get()] = {next_order_++, {src}};
    }
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    IRVisitor::VisitStmt_(op);
    const size_t order = next_order_++;
    for (size_t i = 0; i < op->return_vars_.size(); ++i) {
      if (!As<TileType>(op->return_vars_[i]->GetType())) continue;
      sources_[op->return_vars_[i].get()] = {
          order,
          {StorageSource(op->then_body_->yield_values_[i]), StorageSource(op->else_body_->yield_values_[i])}};
    }
  }

  void VisitLoopStmt_(const LoopStmtPtr& op) override {
    const size_t order = next_order_++;
    for (size_t i = 0; i < op->iter_args_.size(); ++i) {
      const auto& arg = op->iter_args_[i];
      if (!As<TileType>(arg->GetType())) continue;
      sources_[arg.get()] = {order,
                             {StorageSource(arg->initValue_), StorageSource(op->body_->yield_values_[i])}};
    }
    IRVisitor::VisitLoopStmt_(op);
    for (size_t i = 0; i < op->return_vars_.size(); ++i) {
      if (As<TileType>(op->return_vars_[i]->GetType())) {
        sources_[op->return_vars_[i].get()] = {next_order_++, {op->iter_args_[i].get()}};
      }
    }
  }
};

class MxScaleAddrInserter : public IRMutator {
 public:
  explicit MxScaleAddrInserter(const FunctionPtr& func) : parameter_storage_(func) {}

  StmtPtr VisitStmt(const StmtPtr& stmt) override {
    const bool is_scope = As<ScopeStmt>(stmt) != nullptr;
    if (is_scope) ClearBindings();
    auto result = IRMutator::VisitStmt(stmt);
    if (is_scope) ClearBindings();
    return result;
  }

  // Entry / control-flow body helper: NormalizedStmtStructure unwraps single-child
  // SeqStmts, so if/for/while (and even the function body) may be a bare AssignStmt.
  // SeqStmts bodies use VisitStmt_(SeqStmts); bare MX matmul assigns are wrapped
  // into a SeqStmts with the inserted bindings (same pattern as InsertCommFence).
  ControlFlowBodyPtr RewriteBody(const ControlFlowBodyPtr& body) {
    auto stmts = EnsureFlatSeqStmts(RewriteBody(body->stmts_), body->stmts_);
    return stmts == body->stmts_ ? body : body->WithStmts(stmts);
  }

  StmtPtr RewriteBody(const StmtPtr& body) {
    ClearBindings();
    if (As<SeqStmts>(body)) return VisitStmt(body);

    auto visited = VisitStmt(body);
    auto assign = As<AssignStmt>(visited);
    auto call = assign ? As<Call>(assign->value_) : nullptr;
    if (!assign || !call || op_predicates::GetMxDataScalePairs(call).empty()) return visited;

    bool changed = false;
    std::vector<StmtPtr> new_stmts;
    auto rewritten = InsertBindingsForMxMatmul(new_stmts, assign, call, changed);
    new_stmts.push_back(rewritten);
    return SeqStmts::Flatten(std::move(new_stmts), body->span_);
  }

 protected:
  ExprPtr VisitExpr_(const CallPtr& op) override {
    const auto pairs = op_predicates::GetMxDataScalePairs(op);
    for (const auto& [data_index, scale_index] : pairs) {
      if (scale_index >= op->args_.size()) continue;
      const auto data = AsVarLike(op->args_[data_index]);
      const auto scale = AsVarLike(op->args_[scale_index]);
      if (!data || !scale) continue;
      CHECK_SPAN(parameter_storage_.ValidPair(data, scale), op->span_)
          << op->op_->name_ << ": " << (data_index < 2 ? "left" : "right")
          << " MX payload supplied as a tile parameter requires its scale to be supplied as a tile parameter";
    }
    if (pairs.empty()) {
      if (!LookupOpEntry(op->op_)) {
        ClearBindings();
      } else {
        // Include reads and result tiles: this avoids depending on incomplete
        // data/metadata effect contracts or assuming distinct SSA names cannot
        // alias. Mat loads and Acc stores leave L0 data/scale bindings intact.
        InvalidateBinding(op->GetType());
        for (const auto& arg : op->args_) InvalidateBinding(arg->GetType());
      }
    }
    return IRMutator::VisitExpr_(op);
  }

  StmtPtr VisitStmt_(const SeqStmtsPtr& op) override {
    ClearBindings();
    bool changed = false;
    std::vector<StmtPtr> new_stmts;
    new_stmts.reserve(op->stmts_.size());

    for (const auto& stmt : op->stmts_) {
      auto rewritten = VisitStmt(stmt);
      if (rewritten.get() != stmt.get()) changed = true;

      auto assign = As<AssignStmt>(rewritten);
      auto call = assign ? As<Call>(assign->value_) : nullptr;
      if (assign && call) {
        RememberScaleExtract(assign, call, new_stmts.size());
        rewritten = InsertBindingsForMxMatmul(new_stmts, assign, call, changed);
      } else if (assign) {
        InvalidateBinding(assign->var_->GetType());
      }
      new_stmts.push_back(rewritten);
    }

    ClearBindings();
    if (!changed) return op;
    return SeqStmts::Flatten(std::move(new_stmts), op->span_);
  }

  StmtPtr VisitStmt_(const IfStmtPtr& op) override {
    auto new_then = RewriteBody(op->then_body_);
    auto new_else = op->else_body_;
    if (op->HasElse()) new_else = RewriteBody(op->else_body_);
    ClearBindings();
    const bool then_changed = new_then.get() != op->then_body_.get();
    const bool else_changed = op->HasElse() && new_else.get() != op->else_body_.get();
    if (!then_changed && !else_changed) return op;
    auto result = MutableCopy(op);
    result->then_body_ = std::move(new_then);
    result->else_body_ = std::move(new_else);
    return result;
  }

  StmtPtr VisitLoopStmt_(const LoopStmtPtr& op) override {
    auto new_body = RewriteBody(op->body_);
    ClearBindings();
    return new_body == op->body_ ? op : op->WithBody(std::move(new_body));
  }

 private:
  MxParameterStorage parameter_storage_;

  struct Binding {
    VarPtr scale;
    VarPtr data;
    VarPtr bound;
  };

  struct ScaleExtract {
    VarPtr result;
    CallPtr call;
    size_t statement_index;
  };

  std::optional<Binding> left_binding_;
  std::optional<Binding> right_binding_;
  std::optional<ScaleExtract> left_extract_;
  std::optional<ScaleExtract> right_extract_;

  void ClearBindings() {
    left_binding_.reset();
    right_binding_.reset();
    left_extract_.reset();
    right_extract_.reset();
  }

  void InvalidateBinding(const TypePtr& type) {
    auto tile = As<TileType>(type);
    if (!tile) return;
    const auto space = tile->GetMemorySpace();
    if (space == MemorySpace::Left || space == MemorySpace::LeftScale) {
      left_binding_.reset();
      left_extract_.reset();
    }
    if (space == MemorySpace::Right || space == MemorySpace::RightScale) {
      right_binding_.reset();
      right_extract_.reset();
    }
  }

  void RememberScaleExtract(const AssignStmtPtr& assign, const CallPtr& call, size_t statement_index) {
    if (!IsOp(call, "tile.extract")) return;
    const auto dst = As<TileType>(assign->var_->GetType());
    const auto src = As<TileType>(call->args_[0]->GetType());
    if (!dst || !src || src->GetMemorySpace() != MemorySpace::Mat) return;
    const auto space = dst->GetMemorySpace();
    if (space == MemorySpace::LeftScale) left_extract_ = ScaleExtract{assign->var_, call, statement_index};
    if (space == MemorySpace::RightScale) right_extract_ = ScaleExtract{assign->var_, call, statement_index};
  }

  static void BindExtractDestination(std::vector<StmtPtr>& stmts, const ScaleExtract& extract,
                                     const VarPtr& payload) {
    const auto& call = extract.call;
    const auto scale_type = As<TileType>(extract.result->GetType());
    const auto scale_space = scale_type->GetMemorySpace();
    INTERNAL_CHECK_SPAN(scale_space.has_value(), call->span_)
        << "The matched MX scale extract must have a resolved memory space";
    const auto span = call->span_;
    auto& registry = OpRegistry::GetInstance();
    // Keep the copy at its original position. The payload is already in scope:
    // any intervening definition or use on this L0 side invalidates the candidate.
    auto valid_shape = std::make_shared<MakeTuple>(GetValidShape(scale_type), span);
    auto bind = registry.Create("tile.bind_scale_addr", {payload, call->args_[3], valid_shape},
                                {{"target_memory", *scale_space}}, span);
    // The write aliases this handle, so carry any explicit scale slot onto
    // the handle's allocation as well as the original result.
    auto dst = std::make_shared<Var>(extract.result->name_hint_ + "_dst", scale_type, span);
    auto copy =
        registry.Create("tile.extract_into", {dst, call->args_[0], call->args_[1], call->args_[2]}, {}, span);
    auto copy_with_attrs =
        std::make_shared<Call>(copy->op_, copy->args_, copy->kwargs_, call->attrs_, copy->GetType(), span);
    stmts.at(extract.statement_index) =
        SeqStmts::Flatten({std::make_shared<AssignStmt>(dst, bind, span),
                           std::make_shared<AssignStmt>(extract.result, copy_with_attrs, span)},
                          span);
  }

  StmtPtr InsertBindingsForMxMatmul(std::vector<StmtPtr>& new_stmts, const AssignStmtPtr& assign,
                                    const CallPtr& call, bool& changed) {
    const auto pairs = op_predicates::GetMxDataScalePairs(call);
    if (pairs.empty()) return assign;

    if (backend::BackendConfig::IsConfigured()) {
      const auto* pass_context = PassContext::Current();
      const auto* backend = pass_context ? pass_context->GetBackend() : backend::BackendConfig::GetBackend();
      const auto* target = backend->GetExtension<backend::AscendTargetSpec>();
      CHECK_SPAN(backend->GetExtension<backend::AscendMxSpec>() != nullptr, call->span_)
          << call->op_->name_ << " is only supported on the Ascend950 ('a5') backend, but got '"
          << (target ? target->toolchain.pto_target_arch : backend->GetTypeName()) << "'";
    }

    std::vector<ExprPtr> new_args = call->args_;
    auto& registry = OpRegistry::GetInstance();
    bool call_changed = false;

    for (const auto& [data_index, scale_index] : pairs) {
      INTERNAL_CHECK_SPAN(data_index < new_args.size() && scale_index < new_args.size(), call->span_)
          << "Internal error: malformed " << call->op_->name_ << " operand list";
      auto data = AsVarLike(new_args[data_index]);
      auto scale = AsVarLike(new_args[scale_index]);
      INTERNAL_CHECK_SPAN(data && scale, call->span_)
          << "Internal error: " << call->op_->name_
          << " MX data/scale operands must be Var-like (Var or IterArg)";
      INTERNAL_CHECK_SPAN(IsResolvedMxScaleDataPair(scale, data), call->span_)
          << "Internal error: InsertMxScaleAddr requires resolved LeftScale↔Left or "
             "RightScale↔Right pairing before inserting tile.tget_scale_addr (run "
             "InferTileMemorySpace first)";

      const bool is_left = As<TileType>(scale->GetType())->GetMemorySpace() == MemorySpace::LeftScale;
      auto& binding = is_left ? left_binding_ : right_binding_;
      auto& extract = is_left ? left_extract_ : right_extract_;
      if (extract && extract->result.get() == scale.get()) {
        BindExtractDestination(new_stmts, *extract, data);
        binding = Binding{scale, data, scale};
        changed = true;
      }
      // The first MX use consumes the candidate even when it uses another scale.
      extract.reset();
      if (!binding || binding->scale.get() != scale.get() || binding->data.get() != data.get()) {
        auto binding_call = registry.Create("tile.tget_scale_addr", {scale, data}, {}, call->span_);
        auto bound_scale =
            std::make_shared<Var>(scale->name_hint_ + "_bound", binding_call->GetType(), call->span_);
        new_stmts.push_back(std::make_shared<AssignStmt>(bound_scale, binding_call, call->span_));
        binding = Binding{scale, data, bound_scale};
      }
      if (new_args[scale_index] == binding->bound) continue;
      new_args[scale_index] = binding->bound;
      call_changed = true;
      changed = true;
    }

    if (!call_changed) return assign;
    auto deduced = registry.Create(call->op_->name_, new_args, call->kwargs_, call->span_);
    auto rebound_call = std::make_shared<Call>(deduced->op_, deduced->args_, deduced->kwargs_, call->attrs_,
                                               deduced->GetType(), deduced->span_);
    return std::make_shared<AssignStmt>(assign->var_, rebound_call, assign->span_);
  }
};

FunctionPtr TransformInsertMxScaleAddr(const FunctionPtr& func) {
  MxScaleAddrInserter inserter(func);
  auto new_body = inserter.RewriteBody(func->body_);
  if (new_body.get() == func->body_.get()) return func;
  auto updated = MutableCopy(func);
  updated->body_ = new_body;
  return updated;
}

}  // namespace

namespace pass {

Pass InsertMxScaleAddr() {
  auto pass_func = [](const ProgramPtr& program) -> ProgramPtr {
    std::map<GlobalVarPtr, FunctionPtr, GlobalVarPtrLess> new_functions;
    for (const auto& [gvar, func] : program->functions_) {
      if (IsInCoreType(func->func_type_)) {
        new_functions[gvar] = TransformInsertMxScaleAddr(func);
      } else {
        new_functions[gvar] = func;
      }
    }
    return std::make_shared<Program>(std::move(new_functions), program->name_, program->span_);
  };
  return CreateProgramPass(pass_func, "InsertMxScaleAddr", kInsertMxScaleAddrProperties);
}

}  // namespace pass

}  // namespace ir
}  // namespace pypto
