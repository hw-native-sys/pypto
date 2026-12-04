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
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/per_kernel_memory_planner.h"
#include "pypto/ir/transforms/utils/wrapper_call_utils.h"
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

// Mixed-pipe options survive outlining and can otherwise switch both halves
// back to level2 after the MX program selected PyPTO's address planner.
class MxPipePlannerRewriter : public IRMutator {
 protected:
  ExprPtr VisitExpr_(const CallPtr& call) override {
    if (!(IsOp(call, "system.aic_initialize_pipe") || IsOp(call, "system.aiv_initialize_pipe")) ||
        !call->GetKwarg<bool>(kAttrPtoasPlanMemory, false)) {
      return IRMutator::VisitExpr_(call);
    }
    auto updated = MutableCopy(call);
    for (auto& [key, value] : updated->kwargs_) {
      if (key == kAttrPtoasPlanMemory) value = false;
    }
    return updated;
  }
};

class MxScaleAddrInserter : public IRMutator {
 public:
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
    if (!assign || !call || GetDataScalePairs(call).empty()) return visited;

    bool changed = false;
    std::vector<StmtPtr> new_stmts;
    auto rewritten = InsertBindingsForMxMatmul(new_stmts, assign, call, changed);
    new_stmts.push_back(rewritten);
    return SeqStmts::Flatten(std::move(new_stmts), body->span_);
  }

 protected:
  ExprPtr VisitExpr_(const CallPtr& op) override {
    if (GetDataScalePairs(op).empty()) {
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

  StmtPtr VisitStmt_(const ForStmtPtr& op) override { return VisitLoop(op, op->body_); }
  StmtPtr VisitStmt_(const WhileStmtPtr& op) override { return VisitLoop(op, op->body_); }

 private:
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

  static std::vector<std::pair<size_t, size_t>> GetDataScalePairs(const CallPtr& call) {
    if (IsOp(call, "tile.matmul_mx") || IsOp(call, "tile.matmul_mx_bias") || IsOp(call, "tile.gemv_mx") ||
        IsOp(call, "tile.gemv_mx_bias")) {
      return {{0, 1}, {2, 3}};
    }
    if (IsOp(call, "tile.matmul_mx_acc") || IsOp(call, "tile.gemv_mx_acc")) {
      return {{1, 2}, {3, 4}};
    }
    return {};
  }

  template <typename LoopPtr>
  StmtPtr VisitLoop(const LoopPtr& op, const ControlFlowBodyPtr& body) {
    auto new_body = RewriteBody(body);
    ClearBindings();
    if (new_body.get() == body.get()) return op;
    auto result = MutableCopy(op);
    result->body_ = std::move(new_body);
    return result;
  }

  StmtPtr InsertBindingsForMxMatmul(std::vector<StmtPtr>& new_stmts, const AssignStmtPtr& assign,
                                    const CallPtr& call, bool& changed) {
    const auto pairs = GetDataScalePairs(call);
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

FunctionPtr UseMxAddressPlanner(const FunctionPtr& func, const StmtPtr& body) {
  auto new_body = MxPipePlannerRewriter().VisitStmt(body);
  if (new_body == func->body_ && !func->GetAttr<bool>(kAttrPtoasPlanMemory, false)) return func;
  auto updated = MutableCopy(func);
  updated->body_ = std::move(new_body);
  for (auto& [key, value] : updated->attrs_) {
    if (key == kAttrPtoasPlanMemory) value = false;
  }
  return updated;
}

}  // namespace

namespace pass {

Pass InsertMxScaleAddr() {
  auto pass_func = [](const ProgramPtr& program) -> ProgramPtr {
    auto new_functions = program->functions_;
    std::map<std::string, std::vector<std::string>> peers;
    std::set<std::string> addressed;
    std::vector<std::string> pending;
    for (const auto& [gvar, func] : program->functions_) {
      if (IsInCoreType(func->func_type_)) {
        auto body = MxScaleAddrInserter().RewriteBody(func->body_);
        if (body != func->body_) {
          new_functions[gvar] = UseMxAddressPlanner(func, body);
          addressed.insert(func->name_);
          pending.push_back(func->name_);
        }
      } else if (func->func_type_ == FunctionType::Group) {
        std::string first_member;
        for (const auto& call : CollectInnerCalls(func, program)) {
          const auto& member = call.inner_callee;
          if (!IsInCoreType(member->func_type_)) continue;
          if (first_member.empty()) {
            first_member = member->name_;
          } else if (first_member != member->name_) {
            peers[first_member].push_back(member->name_);
            peers[member->name_].push_back(first_member);
          }
        }
      }
    }
    // All members of a grouped PTO module must agree on its memory planner.
    while (!pending.empty()) {
      auto name = pending.back();
      pending.pop_back();
      for (const auto& peer : peers[name]) {
        if (!addressed.insert(peer).second) continue;
        auto& func = new_functions.at(program->GetGlobalVar(peer));
        func = UseMxAddressPlanner(func, func->body_);
        pending.push_back(peer);
      }
    }
    return std::make_shared<Program>(std::move(new_functions), program->name_, program->span_);
  };
  return CreateProgramPass(pass_func, "InsertMxScaleAddr", kInsertMxScaleAddrProperties);
}

}  // namespace pass

}  // namespace ir
}  // namespace pypto
