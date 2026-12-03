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
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/alloc_batching.h"
#include "pypto/ir/transforms/utils/result_alias_utils.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/type.h"
#include "pypto/ir/verifier/verifier.h"

namespace pypto::ir {
namespace {

using ReturnSlots = std::vector<std::optional<size_t>>;
struct CalleeLayout {
  ReturnSlots returns;
  size_t trailing_contexts;
};
using CalleeSlots = std::unordered_map<std::string, CalleeLayout>;
using Owner = const RuntimeScopeStmt*;

ReturnSlots SafeCalleeReturnSlots(const FunctionPtr& func) {
  try {
    return return_lineage::ExplicitReturnedParamIndices(func);
  } catch (const pypto::Error&) {
    // Invalid extern return metadata supplies no usable ownership evidence.
    return {};
  }
}

// Tuple aliases share the same field owners, including nested tuples.
struct Ownership {
  Owner frame = nullptr;
  std::shared_ptr<const std::vector<Ownership>> fields;
};

class LifetimeChecker : public IRVisitor {
 public:
  LifetimeChecker(ProgramPtr program, FunctionPtr func, CalleeSlots& callees,
                  std::vector<Diagnostic>& diagnostics)
      : program_(std::move(program)), func_(std::move(func)), callees_(callees), diagnostics_(diagnostics) {}

 protected:
  void VisitStmt_(const RuntimeScopeStmtPtr& op) override {
    frames_.push_back(op.get());
    IRVisitor::VisitStmt_(op);
    frames_.pop_back();
    closed_.insert(op.get());
  }

  void VisitVarLike_(const VarPtr& var) override {
    auto owner = OwnerOf(var).frame;
    if (owner && closed_.count(owner)) {
      diagnostics_.emplace_back(DiagnosticSeverity::Error, "RuntimeScopeLifetimeValid", 0,
                                "Function '" + func_->name_ + "': variable '" + var->name_hint_ +
                                    "' is used after its " + (owner->manual_ ? "MANUAL" : "AUTO") +
                                    " runtime scope has closed",
                                var->span_);
    }
  }

  // An IterArg use does not re-evaluate its seed. Check it once at loop entry.
  void VisitExpr_(const IterArgPtr& arg) override { VisitVarLike_(arg); }

  template <typename Loop>
  void CheckLoop(const Loop& loop) {
    for (size_t i = 0; i < loop->iter_args_.size(); ++i) {
      const auto& arg = loop->iter_args_[i];
      VisitExpr(arg->initValue_);
      if (AsTensorTypeLike(arg->GetType())) {
        // A mutable carry declaration can move out only as far as its
        // initializer. Its body may yield a new value into that declaration.
        auto owner = OwnerOf(arg->initValue_);
        owners_[arg.get()] = owner;
        if (i < loop->return_vars_.size()) owners_[loop->return_vars_[i].get()] = owner;
      }
    }
    IRVisitor::VisitStmt_(loop);
  }

  void VisitStmt_(const ForStmtPtr& op) override { CheckLoop(op); }
  void VisitStmt_(const WhileStmtPtr& op) override { CheckLoop(op); }

  void VisitStmt_(const AssignStmtPtr& op) override {
    VisitExpr(op->value_);
    Owner frame = frames_.empty() ? nullptr : frames_.back();
    auto value = op->value_;
    auto call = As<Call>(value);
    if (auto dispatch = transform_utils::AsCallOrSubmitView(value);
        dispatch && As<GlobalVar>(dispatch->op_)) {
      BindDispatchOutputs(op->var_, dispatch, frame);
      return;
    }
    if (AsTensorTypeLike(op->var_->GetType())) {
      if (AsVarLike(value) || As<TupleGetItemExpr>(value)) {
        frame = OwnerOf(value, frame).frame;
      } else if (auto aliased = ResultAliasedArgIndex(call)) {
        frame = OwnerOf(call->args_[*aliased]).frame;
      } else if (call && IsOp(call, "tensor.create") && frame && frame->manual_) {
        // Direct, locally independent creates are batched outside the MANUAL
        // block. The sequence visitor identifies exactly those batch candidates.
        if (hoisted_.count(op.get())) frame = frames_.size() > 1 ? frames_[frames_.size() - 2] : nullptr;
      }
    } else if (As<TupleType>(op->var_->GetType())) {
      owners_[op->var_.get()] = OwnerOf(value, frame);
      return;
    } else {
      auto scalar = As<ScalarType>(op->var_->GetType());
      // TaskIds and task arrays have dedicated hoisting and carry machinery.
      if (!scalar || scalar->dtype_ == DataType::TASK_ID) return;
    }
    owners_[op->var_.get()] = {frame, nullptr};
  }

  void VisitStmt_(const SeqStmtsPtr& op) override {
    if (!frames_.empty() && frames_.back()->manual_ && frames_.back()->body_.get() == op.get()) {
      std::unordered_set<const Var*> locals;
      for (size_t i = 0; i < op->stmts_.size(); ++i) {
        const auto& stmt = op->stmts_[i];
        auto assign = As<AssignStmt>(stmt);
        auto call = assign ? As<Call>(assign->value_) : nullptr;
        if (call && IsOp(call, "tensor.create")) {
          auto tensor_ty = AsTensorTypeLike(call->GetType());
          if (!tensor_ty) continue;
          const auto& shape = tensor_ty->shape_;
          const bool local_shape = std::any_of(shape.begin(), shape.end(), [&](const ExprPtr& dim) {
            return alloc_batching::ExprRefsAnyOf(dim, locals);
          });
          if (!local_shape && (!alloc_batching::IsInjectedGMPipeCreateVar(assign->var_) ||
                               alloc_batching::GMPipeCreateJoinsBatch(op->stmts_, i, assign->var_, program_,
                                                                      locals, pipe_consumers_))) {
            hoisted_.insert(assign.get());
          }
        }
        for (auto var : var_collectors::CollectStmtDefinedVars(stmt)) locals.insert(var);
      }
    }
    IRVisitor::VisitStmt_(op);
  }

 private:
  void BindDispatchOutputs(const VarPtr& result, const CallPtr& call, Owner frame) {
    auto found = callees_.find(call->op_->name_);
    if (found == callees_.end()) {
      auto func = program_->GetFunction(call->op_->name_);
      if (!func) return;
      found = callees_
                  .emplace(func->name_, CalleeLayout{SafeCalleeReturnSlots(func),
                                                     transform_utils::TrailingCommCtxParamCount(func)})
                  .first;
    }
    const auto& layout = found->second;
    if (layout.trailing_contexts > call->args_.size()) return;
    const auto supplied = call->args_.size() - layout.trailing_contexts;
    std::vector<Ownership> fields;
    // Caller-supplied tensor outputs retain their buffer's owner. Omitted
    // Out slots are task-local, even when followed by supplied CommCtx args.
    // A pre-normalization return of unknown lineage proves neither lifetime.
    for (auto slot : layout.returns) {
      Ownership owner;
      if (slot) owner = *slot < supplied ? OwnerOf(call->args_[*slot]) : Ownership{frame, nullptr};
      fields.push_back(std::move(owner));
    }
    if (AsTensorTypeLike(result->GetType()) && !fields.empty()) {
      owners_[result.get()] = fields.front();
    } else if (auto tuple_type = As<TupleType>(result->GetType())) {
      // A wrapper can forward a whole tuple through a single return expression.
      if (fields.size() < tuple_type->types_.size()) fields.resize(tuple_type->types_.size());
      owners_[result.get()] = {nullptr, std::make_shared<const std::vector<Ownership>>(std::move(fields))};
    }
  }

  Ownership OwnerOf(const ExprPtr& value, Owner fallback = nullptr) const {
    if (auto var = AsVarLike(value)) {
      auto it = owners_.find(var.get());
      return it == owners_.end() ? Ownership{} : it->second;
    }
    if (auto tuple = As<MakeTuple>(value)) {
      auto fields = std::make_shared<std::vector<Ownership>>();
      fields->reserve(tuple->elements_.size());
      for (const auto& element : tuple->elements_) fields->push_back(OwnerOf(element, fallback));
      return {nullptr, std::move(fields)};
    }
    if (auto field = As<TupleGetItemExpr>(value)) {
      auto tuple = OwnerOf(field->tuple_, fallback);
      if (tuple.fields && field->index_ >= 0 && static_cast<size_t>(field->index_) < tuple.fields->size()) {
        return (*tuple.fields)[field->index_];
      }
      return {tuple.frame, nullptr};
    }
    return {fallback, nullptr};
  }

  // Scope identity, not source name, determines lifetime. Branch and loop
  // return_vars are definitions at the control-flow boundary. Their backing
  // storage across mutable carries is independently checked by codegen.
  ProgramPtr program_;
  FunctionPtr func_;
  CalleeSlots& callees_;
  std::vector<Diagnostic>& diagnostics_;
  std::vector<Owner> frames_;
  std::unordered_set<Owner> closed_;
  std::unordered_map<const Var*, Ownership> owners_;
  std::unordered_set<const AssignStmt*> hoisted_;
  alloc_batching::GMPipeConsumerIndex pipe_consumers_;
};

class RuntimeScopeLifetimeVerifier : public PropertyVerifier {
 public:
  [[nodiscard]] std::string GetName() const override { return "RuntimeScopeLifetimeValid"; }

  void Verify(const ProgramPtr& program, std::vector<Diagnostic>& diagnostics) override {
    if (!program) return;
    CalleeSlots callees;
    for (const auto& [gv, func] : program->functions_) {
      if (func && func->body_ && IsOrchestrationLike(func->func_type_) &&
          !func->GetAttr<bool>(kAttrAutoScope, true)) {
        LifetimeChecker(program, func, callees, diagnostics).VisitStmt(func->body_);
      }
    }
  }
};

}  // namespace

PropertyVerifierPtr CreateRuntimeScopeLifetimeValidPropertyVerifier() {
  return std::make_shared<RuntimeScopeLifetimeVerifier>();
}

}  // namespace pypto::ir
