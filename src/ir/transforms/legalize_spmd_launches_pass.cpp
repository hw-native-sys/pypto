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

#include <any>
#include <cstddef>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/arith/analyzer.h"
#include "pypto/ir/arith/ir_mutator_with_analyzer.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/ir_property.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/alloc_batching.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/normalize_stmt_structure.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"
#include "pypto/ir/transforms/utils/spmd_launch_utils.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/transforms/utils/wrapper_call_utils.h"
#include "pypto/ir/type.h"

namespace pypto::ir {
namespace {

// Only immutable scalar arithmetic may be substituted into the analyzer. A
// tensor.read is a snapshot, not an expression that can be re-evaluated later.
bool IsScalarArithmetic(const ExprPtr& expr) {
  if (AsVarLike(expr) || As<ConstInt>(expr) || As<ConstBool>(expr)) return true;
  if (auto binary = As<BinaryExpr>(expr)) {
    return IsScalarArithmetic(binary->left_) && IsScalarArithmetic(binary->right_);
  }
  if (auto unary = As<UnaryExpr>(expr)) return IsScalarArithmetic(unary->operand_);
  return false;
}

struct CalleeInfo {
  FunctionPtr function;
  std::vector<ParamDirection> directions;
  std::vector<std::optional<size_t>> returned_params;
  size_t required_params = 0;
};

// Tuple projections/aliases introduced by outlining need not escape a launch.
// Index their uses once and propagate liveness with a worklist, rather than
// rescanning the body to a fixed point. Calls and scheduling channels stay live.
class LaunchResultLiveness : public var_collectors::VarDefUseCollector {
 public:
  std::unordered_map<const Var*, std::unordered_set<const Var*>> bindings;

  explicit LaunchResultLiveness(const FunctionPtr& function) {
    VisitFunction(function);
    std::vector<const Var*> worklist(var_uses.begin(), var_uses.end());
    while (!worklist.empty()) {
      const Var* var = worklist.back();
      worklist.pop_back();
      auto it = bindings.find(var);
      if (it == bindings.end()) continue;
      for (const Var* source : it->second) {
        if (var_uses.insert(source).second) worklist.push_back(source);
      }
    }
  }

  void VisitStmt(const StmtPtr& stmt) override {
    // Binder shapes/views are uses even when their values have no readers.
    for (const Var* var : var_collectors::CollectStmtDefinedVars(stmt)) {
      var_collectors::VisitTypeExprFields(*this, var->GetType());
    }
    VarDefUseCollector::VisitStmt(stmt);
  }

 protected:
  void VisitStmt_(const AssignStmtPtr& op) override {
    const bool tensor_or_tuple = AsTensorTypeLike(op->var_->GetType()) || As<TupleType>(op->var_->GetType());
    if (tensor_or_tuple && IsTupleBinding(op->value_)) {
      var_collectors::VarDefUseCollector uses;
      uses.VisitExpr(op->value_);
      bindings.emplace(op->var_.get(), std::move(uses.var_uses));
    } else {
      // A Submit result carries the scheduling handle even without a direct
      // reader. Keep its existing result/TaskId legalization contract.
      if (As<Submit>(op->value_)) var_uses.insert(op->var_.get());
      VarDefUseCollector::VisitStmt_(op);
    }
  }

 private:
  static bool IsTupleBinding(const ExprPtr& expr) {
    if (AsVarLike(expr)) return true;
    if (auto item = As<TupleGetItemExpr>(expr)) return IsTupleBinding(item->tuple_);
    if (auto tuple = As<MakeTuple>(expr)) {
      for (const auto& element : tuple->elements_) {
        if (!IsTupleBinding(element)) return false;
      }
      return true;
    }
    return false;
  }
};

class ScratchUses : public IRVisitor {
 public:
  std::unordered_map<const Var*, AssignStmtPtr> creates;
  std::unordered_map<const Var*, size_t> uses;

  void VisitStmt_(const AssignStmtPtr& op) override {
    if (alloc_batching::IsInjectedGMPipeCreateVar(op->var_) && IsOp(As<Call>(op->value_), "tensor.create")) {
      creates.emplace(op->var_.get(), op);
    }
    VisitExpr(op->value_);
  }
  void VisitExpr_(const VarPtr& op) override { ++uses[op.get()]; }
};

class RemoveMovedScratch : public IRMutator {
 public:
  std::unordered_set<const Stmt*> moved;

 protected:
  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    if (moved.count(op.get())) return std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, op->span_);
    return op;
  }
};

// One traversal per function, with indexed tuple substitutions and a cached
// return-to-param map per callee. Work is linear in IR plus call argument sizes.
class LaunchLegalizer : public arith::IRMutatorWithAnalyzer {
 public:
  LaunchLegalizer(arith::Analyzer* analyzer, const std::unordered_map<std::string, CalleeInfo>& callees,
                  const ScratchUses& scratch, bool verify_only = false,
                  const LaunchResultLiveness* liveness = nullptr)
      : IRMutatorWithAnalyzer(analyzer),
        callees_(callees),
        scratch_(scratch),
        verify_only_(verify_only),
        liveness_(liveness) {}

  RemoveMovedScratch scratch_cleanup;

 protected:
  ExprPtr VisitExpr_(const TupleGetItemExprPtr& op) override {
    if (auto var = AsVarLike(op->tuple_)) {
      auto it = tuple_results_.find(var.get());
      if (it != tuple_results_.end()) return it->second.at(op->index_);
    }
    return IRMutator::VisitExpr_(op);
  }

  ExprPtr VisitExpr_(const VarPtr& op) override {
    auto scalar = scalar_results_.find(op.get());
    if (scalar != scalar_results_.end()) return scalar->second;
    auto it = tuple_results_.find(op.get());
    if (it == tuple_results_.end()) return op;
    return std::make_shared<MakeTuple>(it->second, op->span_);
  }

  StmtPtr VisitStmt_(const IfStmtPtr& op) override {
    auto condition = VisitExpr(op->condition_);
    ControlFlowBodyPtr then_body;
    auto else_body = op->else_body_;
    {
      auto constraint = analyzer_->GetConstraintContext(condition);
      then_body = VisitScoped(op->then_body_);
    }
    if (op->HasElse()) {
      auto constraint = analyzer_->GetConstraintContext(MakeNot(condition, op->span_));
      else_body = VisitScoped(op->else_body_);
    }
    if (condition == op->condition_ && then_body == op->then_body_ && else_body == op->else_body_) return op;
    return std::make_shared<IfStmt>(condition, then_body, else_body, op->return_vars_, op->span_,
                                    op->leading_comments_);
  }

  StmtPtr VisitStmt_(const ForStmtPtr& op) override {
    const auto mark = bindings_.size();
    auto result = IRMutatorWithAnalyzer::VisitStmt_(op);
    UnbindSince(mark);
    return result;
  }

  StmtPtr VisitStmt_(const WhileStmtPtr& op) override {
    const auto mark = bindings_.size();
    auto result = IRMutator::VisitStmt_(op);
    UnbindSince(mark);
    return result;
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    const bool unused = liveness_ && !liveness_->var_uses.count(op->var_.get());
    if (unused && liveness_->bindings.count(op->var_.get())) {
      return std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, op->span_);
    }
    auto value = VisitExpr(op->value_);
    if (auto guarded = Guard(value, unused ? nullptr : op->var_, op->leading_comments_)) return guarded;
    if (auto scalar = As<ScalarType>(op->var_->GetType());
        scalar && scalar->dtype_ != DataType::TASK_ID && IsScalarArithmetic(value)) {
      // Match Simplify's scalar binding policy. Substituting a symbolic RHS
      // would erase facts about its named result: for remaining = total-active,
      // the branch remaining > 0 must still bound ceildiv(remaining, 16).
      auto simplified = analyzer_->Simplify(value);
      if (As<ConstInt>(simplified) || As<ConstBool>(simplified)) {
        analyzer_->Bind(op->var_, simplified);
      } else {
        analyzer_->const_int_bound.Update(op->var_, analyzer_->const_int_bound(simplified));
      }
      bindings_.push_back(op->var_);
    }
    if (value == op->value_) return op;
    return std::make_shared<AssignStmt>(op->var_, value, op->span_, op->leading_comments_);
  }

  StmtPtr VisitStmt_(const EvalStmtPtr& op) override {
    auto expr = VisitExpr(op->expr_);
    if (auto guarded = Guard(expr, nullptr, op->leading_comments_)) return guarded;
    if (expr == op->expr_) return op;
    return std::make_shared<EvalStmt>(expr, op->span_, op->leading_comments_);
  }

 private:
  const std::unordered_map<std::string, CalleeInfo>& callees_;
  const ScratchUses& scratch_;
  bool verify_only_;
  const LaunchResultLiveness* liveness_;
  std::unordered_map<const Var*, std::vector<ExprPtr>> tuple_results_;
  std::unordered_map<const Var*, VarPtr> scalar_results_;
  std::vector<VarPtr> bindings_;

  void UnbindSince(size_t mark) {
    while (bindings_.size() > mark) {
      analyzer_->Unbind(bindings_.back());
      bindings_.pop_back();
    }
  }

  ControlFlowBodyPtr VisitScoped(const ControlFlowBodyPtr& body) {
    const auto mark = bindings_.size();
    auto result = VisitControlFlowBody(body);
    UnbindSince(mark);
    return result;
  }

  /// Guard a potentially non-positive SPMD launch with an If on the core count.
  ///
  /// A count that range analysis proves positive is left alone. Otherwise the
  /// launch is emitted inside `if (count > 0)`, and the empty path must produce
  /// the same SSA values as the non-empty one: tensor results alias the
  /// caller's preallocated Out/InOut buffers, while a TaskId result becomes a
  /// dummy task carrying the launch's dependencies. A launch that is provably
  /// empty is emitted as its empty path only.
  ///
  /// Returns nullptr when the expression is not a launch of a known callee or
  /// carries no core count.
  StmtPtr Guard(const ExprPtr& expr, const VarPtr& lhs, const std::vector<std::string>& comments) {
    auto call = As<Call>(expr);
    auto submit = As<Submit>(expr);
    if (!call && !submit) return nullptr;
    auto op = call ? call->op_ : submit->op_;
    auto it = callees_.find(op->name_);
    if (it == callees_.end()) return nullptr;
    const auto& info = it->second;
    ExprPtr count =
        call ? call->GetAttr<ExprPtr>(kAttrCoreNum, nullptr) : submit->core_num_.value_or(nullptr);
    if (!count) count = info.function->GetAttr<ExprPtr>(kAttrCoreNum, nullptr);
    if (!count) return nullptr;
    auto zero = std::make_shared<ConstInt>(0, As<ScalarType>(count->GetType())->dtype_, expr->span_);
    // Range analysis can lose a constraint on a Var when simplifying its
    // binding to composite arithmetic. CanProve also consults known predicates.
    if (analyzer_->CanProveGreaterEqual(count, 1) || analyzer_->CanProve(MakeGt(count, zero))) return nullptr;
    INTERNAL_CHECK_SPAN(!verify_only_, expr->span_)
        << "Internal error: potentially non-positive SPMD launch '" << op->name_
        << "' reached codegen without a positive guard. Run LegalizeSpmdLaunches before dependency analysis.";
    const bool proven_empty = analyzer_->CanProveLess(count, 1);

    const auto& args = call ? call->args_ : submit->args_;
    const auto& params = info.function->params_;
    INTERNAL_CHECK_SPAN(args.size() <= params.size() && args.size() >= info.required_params, expr->span_)
        << "Internal error: invalid SPMD argument coverage";
    // Match the parser's optional Out/InOut binding: reserve arguments for
    // every remaining required input, including a trailing CommCtx suffix.
    // An omitted output need not be a trailing parameter — but the empty path
    // must still name a preallocated buffer for every output.
    std::vector<ExprPtr> arguments(params.size());
    size_t arg_index = 0;
    size_t remaining_required = info.required_params;
    for (size_t i = 0; i < params.size(); ++i) {
      if (info.function->param_directions_[i] == ParamDirection::In) {
        --remaining_required;
      } else if (args.size() - arg_index <= remaining_required) {
        continue;
      }
      arguments[i] = args[arg_index++];
    }
    auto argument = [&](size_t index) -> ExprPtr { return arguments[index]; };
    std::ostringstream missing;
    for (size_t i = 0; i < params.size(); ++i) {
      if (info.directions[i] == ParamDirection::In || !AsTensorTypeLike(params[i]->GetType())) continue;
      auto arg = argument(i);
      if (!arg || !AsTensorTypeLike(arg->GetType())) {
        missing << " '" << params[i]->name_hint_ << "' (parameter " << i << ")";
      }
    }
    CHECK_SPAN(missing.str().empty(), expr->span_)
        << "LegalizeSpmdLaunches: launch '" << op->name_
        << "' may have a non-positive core_num; output tensors" << missing.str()
        << " are not preallocated. Allocate and pass every Out/InOut tensor before this launch.";

    // Pin a compound count expression so the If condition and the launch read
    // one SSA value.
    std::vector<StmtPtr> prefix;
    if (!AsVarLike(count) && !As<ConstInt>(count)) {
      auto count_var = std::make_shared<Var>("spmd_core_num", count->GetType(), count->span_);
      prefix.push_back(std::make_shared<AssignStmt>(count_var, count, count->span_));
      count = count_var;
    }
    ExprPtr launch = expr;
    if (submit) {
      auto copy = MutableCopy(submit);
      copy->core_num_ = count;
      launch = copy;
    } else {
      auto copy = MutableCopy(call);
      bool replaced = false;
      for (auto& [key, value] : copy->attrs_) {
        if (key == kAttrCoreNum) {
          value = count;
          replaced = true;
        }
      }
      if (!replaced) copy->attrs_.emplace_back(kAttrCoreNum, count);
      launch = copy;
    }

    // Move compiler GM-pipe allocations next to the launch; the empty path
    // must not allocate a zero-sized workspace.
    std::vector<StmtPtr> then_stmts, else_stmts;
    for (const auto& arg : args) {
      auto var = AsVarLike(arg);
      auto create = scratch_.creates.find(var.get());
      if (create == scratch_.creates.end()) continue;
      CHECK_SPAN(scratch_.uses.at(var.get()) == 1, expr->span_)
          << "LegalizeSpmdLaunches: compiler GM pipe buffer '" << var->name_hint_
          << "' has multiple uses; cannot move its allocation into a potentially empty launch.";
      // The placeholder has a constant shape; codegen derives its real size
      // from the following dispatch. Keep the allocation next to that dispatch
      // and avoid a zero-sized workspace allocation on the empty path.
      then_stmts.push_back(MutableCopy(create->second));
      scratch_cleanup.moved.insert(create->second.get());
    }
    // One then/else value per declared return; this is where both paths are
    // forced to agree on SSA types.
    std::vector<ExprPtr> then_values, else_values;
    std::vector<VarPtr> results;
    if (lhs) {
      auto tuple = As<TupleType>(lhs->GetType());
      std::vector<TypePtr> types = tuple ? tuple->types_ : std::vector<TypePtr>{lhs->GetType()};
      std::vector<ExprPtr> preserved(types.size());
      for (size_t i = 0; i < types.size(); ++i) {
        auto scalar = As<ScalarType>(types[i]);
        if (scalar && scalar->dtype_ == DataType::TASK_ID) continue;
        if (AsTensorTypeLike(types[i]) && i < info.returned_params.size()) {
          const auto& parameter = info.returned_params[i];
          if (parameter.has_value()) preserved[i] = argument(parameter.value());
        }
        CHECK_SPAN(preserved[i], expr->span_)
            << "LegalizeSpmdLaunches: launch '" << op->name_ << "' return " << i
            << " cannot be mapped to a caller-provided Tensor parameter. "
            << "Return a preallocated Out/InOut parameter for a potentially empty launch.";
        // A call's tuple type may retain callee-local shape Vars. All new SSA
        // values must instead use the mapped caller buffer's shape and view.
        types[i] = preserved[i]->GetType();
      }
      TypePtr result_type = tuple ? std::make_shared<TupleType>(types) : types.front();
      if (auto launch_submit = As<Submit>(launch)) {
        launch = std::make_shared<Submit>(
            launch_submit->op_, launch_submit->args_, launch_submit->deps_, launch_submit->kwargs_,
            launch_submit->attrs_, result_type, launch_submit->span_, launch_submit->core_num_,
            launch_submit->sync_start_, launch_submit->allow_early_resolve_, launch_submit->predicate_);
      } else {
        auto launch_call = As<Call>(launch);
        launch = std::make_shared<Call>(launch_call->op_, launch_call->args_, launch_call->kwargs_,
                                        launch_call->attrs_, result_type, launch_call->span_);
      }
      auto local = std::make_shared<Var>(lhs->name_hint_ + "_nonempty", result_type, lhs->span_);
      then_stmts.push_back(std::make_shared<AssignStmt>(local, launch, expr->span_));
      // One then/else pair per declared result: the non-empty path defines
      // fresh SSA names from the launch; the empty path reuses the caller's
      // buffer (tensors) or a dependency-carrying dummy task (TaskIds).
      for (size_t i = 0; i < types.size(); ++i) {
        VarPtr true_value = local;
        VarPtr result = lhs;
        if (!tuple && result_type != lhs->GetType()) {
          result = std::make_shared<Var>(lhs->name_hint_, result_type, lhs->span_);
          scalar_results_[lhs.get()] = result;
        }
        if (tuple) {
          true_value =
              std::make_shared<Var>(lhs->name_hint_ + "_nonempty_" + std::to_string(i), types[i], lhs->span_);
          then_stmts.push_back(std::make_shared<AssignStmt>(
              true_value, std::make_shared<TupleGetItemExpr>(local, static_cast<int>(i), lhs->span_),
              lhs->span_));
          result =
              std::make_shared<Var>(lhs->name_hint_ + "_guarded_" + std::to_string(i), types[i], lhs->span_);
        }
        results.push_back(result);
        then_values.push_back(true_value);
        auto scalar = As<ScalarType>(types[i]);
        if (scalar && scalar->dtype_ == DataType::TASK_ID) {
          auto tid = std::make_shared<Var>("spmd_empty_tid", types[i], lhs->span_);
          std::vector<VarPtr> deps;
          if (submit) {
            for (const auto& dep : submit->deps_) {
              auto var = AsVarLike(dep);
              INTERNAL_CHECK_SPAN(var, expr->span_) << "Internal error: flattened Submit dep must be a Var";
              deps.push_back(var);
            }
          } else {
            deps = call->GetAttr<std::vector<VarPtr>>(kAttrManualDepEdges, {});
          }
          std::vector<std::pair<std::string, std::any>> dummy_attrs{{kAttrDummyTask, true}};
          if (!deps.empty()) dummy_attrs = WithManualDepEdgesAttr(std::move(dummy_attrs), std::move(deps));
          auto dummy = std::make_shared<Call>(
              OpRegistry::GetInstance().GetOp("system.task_dummy"), std::vector<ExprPtr>{},
              std::vector<std::pair<std::string, std::any>>{}, std::move(dummy_attrs), types[i], expr->span_);
          else_stmts.push_back(std::make_shared<AssignStmt>(tid, dummy, expr->span_));
          else_values.push_back(tid);
        } else {
          else_values.push_back(preserved[i]);
        }
      }
      if (tuple) tuple_results_[lhs.get()] = std::vector<ExprPtr>(results.begin(), results.end());
    } else {
      then_stmts.push_back(std::make_shared<EvalStmt>(launch, expr->span_));
    }
    if (proven_empty) {
      // Do not leave an unreachable literal zero launch for print/reparse (the
      // source parser correctly rejects that spelling). Keep the empty-path
      // task and bind the same outer SSA definitions as the dynamic If would.
      prefix.insert(prefix.end(), else_stmts.begin(), else_stmts.end());
      for (size_t i = 0; i < results.size(); ++i) {
        prefix.push_back(std::make_shared<AssignStmt>(results[i], else_values[i], expr->span_));
      }
      return SeqStmts::Flatten(prefix, expr->span_);
    }
    // Emit the guard: the non-empty branch runs the launch, the empty branch
    // yields the preallocated outputs.
    auto condition =
        MakeGt(count, std::make_shared<ConstInt>(0, As<ScalarType>(count->GetType())->dtype_, expr->span_),
               expr->span_);
    prefix.push_back(
        std::make_shared<IfStmt>(condition,
                                 std::make_shared<ControlFlowBody>(
                                     std::move(then_stmts), std::move(then_values), expr->span_, expr->span_),
                                 std::make_shared<ControlFlowBody>(
                                     std::move(else_stmts), std::move(else_values), expr->span_, expr->span_),
                                 results, expr->span_, comments));
    return SeqStmts::Flatten(prefix, expr->span_);
  }
};

std::unordered_map<std::string, CalleeInfo> BuildCalleeInfo(const ProgramPtr& program) {
  auto effective = ComputeWrapperEffectiveDirections(program);
  std::unordered_map<std::string, CalleeInfo> callees;
  for (const auto& [_, func] : program->functions_) {
    auto type = func->func_type_;
    if (type != FunctionType::InCore && type != FunctionType::AIC && type != FunctionType::AIV &&
        type != FunctionType::Group && type != FunctionType::Spmd) {
      continue;
    }
    auto dirs = effective.find(func.get());
    CalleeInfo info{func, dirs == effective.end() ? func->param_directions_ : dirs->second,
                    return_lineage::ExplicitReturnedParamIndices(func), 0};
    for (auto direction : func->param_directions_) {
      if (direction == ParamDirection::In) ++info.required_params;
    }
    callees.emplace(func->name_, std::move(info));
  }
  return callees;
}

void VerifyOrchestrationSSA(const FunctionPtr& function) {
  // Arithmetic substitution requires immutable bindings. Check only the
  // function being rewritten: late device IR need not remain in SSA form.
  auto program =
      std::make_shared<Program>(std::vector<FunctionPtr>{function}, function->name_, function->span_);
  pass::VerifyProperties({IRProperty::SSAForm}, program, "LegalizeSpmdLaunches");
}

ProgramPtr TransformProgram(const ProgramPtr& program) {
  auto callees = BuildCalleeInfo(program);
  auto functions = program->functions_;
  bool changed = false;
  for (auto& [_, func] : functions) {
    // Graph launch counts must remain constant; LegalizeGraphBoundary owns its
    // diagnostic. Never hide an invalid Graph launch behind a generated guard.
    if (func->func_type_ != FunctionType::Orchestration) continue;
    VerifyOrchestrationSSA(func);
    auto analyzer = std::make_shared<arith::Analyzer>();
    ScratchUses scratch;
    scratch.VisitStmt(func->body_);
    LaunchResultLiveness liveness(func);
    LaunchLegalizer legalizer(analyzer.get(), callees, scratch, /*verify_only=*/false, &liveness);
    auto result = legalizer.VisitFunction(func);
    result = NormalizeStmtStructure(legalizer.scratch_cleanup.VisitFunction(result));
    VerifyOrchestrationSSA(result);
    changed |= result != func;
    func = std::move(result);
  }
  if (!changed) return program;
  return std::make_shared<Program>(std::move(functions), program->name_, program->span_);
}

}  // namespace

void VerifySpmdLaunchGuards(const ProgramPtr& program, const FunctionPtr& function) {
  if (function->func_type_ != FunctionType::Orchestration) return;
  auto callees = BuildCalleeInfo(program);
  auto analyzer = std::make_shared<arith::Analyzer>();
  ScratchUses scratch;
  LaunchLegalizer verifier(analyzer.get(), callees, scratch, /*verify_only=*/true);
  verifier.VisitFunction(function);
}

namespace pass {
Pass LegalizeSpmdLaunches() {
  return CreateProgramPass(TransformProgram, "LegalizeSpmdLaunches", kLegalizeSpmdLaunchesProperties);
}
}  // namespace pass
}  // namespace pypto::ir
