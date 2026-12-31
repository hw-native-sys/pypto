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
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/auto_name_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/utils/control_pipe.h"

namespace pypto {
namespace ir {

namespace {

class PollLoadFinder : public IRVisitor {
 public:
  bool found = false;

 protected:
  void VisitExpr_(const VarPtr&) override {}
  void VisitExpr_(const IterArgPtr&) override {}
  void VisitExpr_(const CallPtr& call) override {
    // A cached read also observes the loop-carried descriptor on each test.
    // Hoisting it would hide a stale read after a bypass write in the body.
    if (IsOp(call, "tensor.read") || IsControlPop(call)) found = true;
    if (!found) IRVisitor::VisitExpr_(call);
  }
};

/**
 * @brief Mutator that flattens nested call expressions into three-address code
 *
 * This pass ensures that:
 * 1. Call arguments cannot be calls
 * 2. If conditions cannot be calls
 * 3. For loop ranges (start/stop/step) cannot be calls
 * 4. Binary/unary expression operands cannot be calls
 * 5. Return values cannot be calls
 * 6. Yield values cannot be calls
 *
 * Nested calls are extracted into temporary variables and inserted as
 * AssignStmt before the statement containing the nested call.
 *
 * For if/for statements, extracted statements are inserted directly before
 * the if/for as siblings in the enclosing SeqStmts.
 */
class FlattenCallExprMutator : public IRMutator {
 public:
  explicit FlattenCallExprMutator(bool preserve_while_conditions)
      : preserve_while_conditions_(preserve_while_conditions) {}

  // Statement visitors
  StmtPtr VisitStmt_(const SeqStmtsPtr& op) override;
  StmtPtr VisitStmt_(const IfStmtPtr& op) override;
  StmtPtr VisitStmt_(const ForStmtPtr& op) override;
  StmtPtr VisitStmt_(const WhileStmtPtr& op) override;
  StmtPtr VisitStmt_(const ReturnStmtPtr& op) override;
  ControlFlowBodyPtr VisitControlFlowBody(const ControlFlowBodyPtr& body) override;
  StmtPtr VisitStmt_(const InCoreScopeStmtPtr& op) override;
  StmtPtr VisitStmt_(const ClusterScopeStmtPtr& op) override;
  StmtPtr VisitStmt_(const HierarchyScopeStmtPtr& op) override;
  StmtPtr VisitStmt_(const SpmdScopeStmtPtr& op) override;
  StmtPtr VisitStmt_(const SplitAivScopeStmtPtr& op) override;
  StmtPtr VisitStmt_(const RuntimeScopeStmtPtr& op) override;
  StmtPtr VisitStmt_(const GraphScopeStmtPtr& op) override;
  StmtPtr VisitStmt_(const RegScopeStmtPtr& op) override;

  // Expression visitors
  // Types are declarative expressions, not statement evaluation sites. Walking
  // a Var's type with this mutator would extract shape calls into temporaries
  // in the current body, rebuild the Var, and strand loop/header references.
  // Preserve both variable identities and their embedded shape expressions.
  ExprPtr VisitExpr_(const VarPtr& op) override { return op; }
  ExprPtr VisitExpr_(const IterArgPtr& op) override {
    // Backedge values are simultaneous. An incoming IterArg can itself be
    // another carry's yielded value, so substitute exactly once.
    auto it = condition_inputs_.find(op.get());
    return it == condition_inputs_.end() ? ExprPtr(op) : it->second;
  }
  ExprPtr VisitExpr_(const CallPtr& op) override;
  ExprPtr VisitExpr_(const SubmitPtr& op) override;
  ExprPtr VisitExpr_(const MakeTuplePtr& op) override;
  ExprPtr VisitExpr_(const TupleGetItemExprPtr& op) override;
  ExprPtr VisitExpr_(const AddPtr& op) override;
  ExprPtr VisitExpr_(const SubPtr& op) override;
  ExprPtr VisitExpr_(const MulPtr& op) override;
  ExprPtr VisitExpr_(const FloorDivPtr& op) override;
  ExprPtr VisitExpr_(const FloorModPtr& op) override;
  ExprPtr VisitExpr_(const FloatDivPtr& op) override;
  ExprPtr VisitExpr_(const MinPtr& op) override;
  ExprPtr VisitExpr_(const MaxPtr& op) override;
  ExprPtr VisitExpr_(const PowPtr& op) override;
  ExprPtr VisitExpr_(const EqPtr& op) override;
  ExprPtr VisitExpr_(const NePtr& op) override;
  ExprPtr VisitExpr_(const LtPtr& op) override;
  ExprPtr VisitExpr_(const LePtr& op) override;
  ExprPtr VisitExpr_(const GtPtr& op) override;
  ExprPtr VisitExpr_(const GePtr& op) override;
  ExprPtr VisitExpr_(const AndPtr& op) override;
  ExprPtr VisitExpr_(const OrPtr& op) override;
  ExprPtr VisitExpr_(const XorPtr& op) override;
  ExprPtr VisitExpr_(const BitAndPtr& op) override;
  ExprPtr VisitExpr_(const BitOrPtr& op) override;
  ExprPtr VisitExpr_(const BitXorPtr& op) override;
  ExprPtr VisitExpr_(const BitShiftLeftPtr& op) override;
  ExprPtr VisitExpr_(const BitShiftRightPtr& op) override;
  ExprPtr VisitExpr_(const AbsPtr& op) override;
  ExprPtr VisitExpr_(const NegPtr& op) override;
  ExprPtr VisitExpr_(const NotPtr& op) override;
  ExprPtr VisitExpr_(const BitNotPtr& op) override;
  ExprPtr VisitExpr_(const CastPtr& op) override;

  /**
   * @brief Flatten a function body and drain any leftover pending temporaries.
   *
   * Regular `VisitStmt` may leave extracted-temp `AssignStmt`s in
   * `pending_stmts_` when the body root itself is the statement that triggered
   * extraction (e.g. a bare `ReturnStmt` body, with no enclosing `SeqStmts`
   * visitor to splice them in). Returning through this entry point guarantees
   * those temps end up in the IR.
   */
  StmtPtr FlattenFunctionBody(const StmtPtr& body) {
    auto new_body = VisitStmt(body);
    if (pending_stmts_.empty()) {
      return new_body;
    }
    std::vector<StmtPtr> wrapped;
    wrapped.reserve(pending_stmts_.size() + 1);
    for (const auto& p : pending_stmts_) wrapped.push_back(p);
    wrapped.push_back(new_body);
    pending_stmts_.clear();
    return SeqStmts::Flatten(std::move(wrapped), body->span_);
  }

 private:
  bool preserve_while_conditions_;
  bool evaluating_poll_ = false;
  std::unordered_map<int, bool> backward_sync_;

  VarPtr BindPoll(const ExprPtr& condition) {
    evaluating_poll_ = true;
    auto result = BindToTemp(VisitExpr(condition));
    evaluating_poll_ = false;
    return result;
  }

  int temp_var_counter_ = 0;
  std::unordered_map<const IterArg*, ExprPtr> condition_inputs_;
  std::vector<StmtPtr> pending_stmts_;

  /**
   * @brief Generate a unique temporary variable name
   */
  std::string GenerateTempVarName() { return auto_name::BuildName("t", "", "tmp", temp_var_counter_++); }

  /**
   * @brief Flatten a scope/loop/branch body, wrapping hoisted temps when needed.
   *
   * Saves/restores the surrounding `pending_stmts_` so the enclosing statement's
   * own hoisted temporaries are preserved for the parent SeqStmts. When the body
   * is a single (non-SeqStmts) statement, its hoisted temporaries would have no
   * SeqStmts to be spliced into, so they are wrapped together with the body into
   * a SeqStmts here (issue #1708). Returns the new body (which may equal the
   * original pointer if nothing changed).
   */
  StmtPtr FlattenScopeBody(const StmtPtr& original_body) {
    auto outer_pending = std::move(pending_stmts_);
    pending_stmts_.clear();
    auto new_body = VisitStmt(original_body);
    if (!As<SeqStmts>(original_body) && !pending_stmts_.empty()) {
      std::vector<StmtPtr> body_stmts;
      body_stmts.reserve(pending_stmts_.size() + 1);
      for (const auto& p : pending_stmts_) body_stmts.push_back(p);
      body_stmts.push_back(new_body);
      new_body = SeqStmts::Flatten(std::move(body_stmts), original_body->span_);
    }
    pending_stmts_ = std::move(outer_pending);
    return new_body;
  }

  VarPtr BindToTemp(const ExprPtr& expr) {
    auto temp = std::make_shared<Var>(GenerateTempVarName(), expr->GetType(), expr->span_);
    pending_stmts_.push_back(std::make_shared<AssignStmt>(temp, expr, expr->span_));
    // A condition-only pop has no user-visible handle. Return its credit in
    // the same block, including the last test that never enters the body.
    if (auto call = As<Call>(expr); evaluating_poll_ && call && IsControlPop(call)) {
      auto sync = backward_sync_.find(call->GetKwarg<int>("id", 0));
      if (sync != backward_sync_.end() && sync->second) {
        const auto* name =
            IsOp(call, "system.tpop_ctrl_from_aic") ? "system.tfree_ctrl_to_aic" : "system.tfree_ctrl_to_aiv";
        auto release = OpRegistry::GetInstance().Create(name, {}, call->kwargs_, call->span_);
        pending_stmts_.push_back(std::make_shared<EvalStmt>(release, call->span_));
      }
    }
    return temp;
  }

  ExprPtr ExtractCallToTemp(const ExprPtr& expr) {
    if (As<Call>(expr) || As<Submit>(expr)) return BindToTemp(expr);
    return expr;
  }

  ExprPtr FlattenArgument(const ExprPtr& arg) {
    auto value = VisitExpr(arg);
    // GM consumers address tensors through a named view. Bind an inline tuple projection
    // at the point of use so it follows the same storage and context aliases as an unpack.
    if (As<TupleGetItemExpr>(value) && AsTensorTypeLike(value->GetType())) return BindToTemp(value);
    return ExtractCallToTemp(value);
  }

  bool FlattenCalendarHashAttr(const std::vector<std::pair<std::string, std::any>>& attrs,
                               std::vector<std::pair<std::string, std::any>>* out) {
    bool changed = false;
    for (const auto& [k, v] : attrs) {
      if (k == kAttrCalendarHash) {
        if (const auto* expr = std::any_cast<ExprPtr>(&v); expr && *expr) {
          auto flattened = FlattenArgument(*expr);
          if (flattened.get() != expr->get()) {
            if (!changed) {
              *out = attrs;
              changed = true;
            }
            for (auto& kv : *out) {
              if (kv.first == k) {
                kv.second = std::move(flattened);
                break;
              }
            }
          }
        }
        break;
      }
    }
    return changed;
  }

  /**
   * @brief Process binary expression, extracting any call operands
   */
  template <typename BinaryExprType>
  ExprPtr ProcessBinaryExpr(const std::shared_ptr<const BinaryExprType>& op) {
    // Finish evaluating the left operand before descending into the right.
    // Otherwise f() - (g() + 1) queues g before f, reversing atomic effects.
    auto new_left = ExtractCallToTemp(VisitExpr(op->left_));
    auto new_right = ExtractCallToTemp(VisitExpr(op->right_));

    bool changed = (new_left.get() != op->left_.get()) || (new_right.get() != op->right_.get());
    if (changed) {
      // Extract DataType from op's type (which should be ScalarType)
      auto scalar_type = std::dynamic_pointer_cast<const ScalarType>(op->GetType());
      INTERNAL_CHECK_SPAN(scalar_type, op->span_) << "Binary expression type must be ScalarType";
      return std::make_shared<const BinaryExprType>(new_left, new_right, scalar_type->dtype_, op->span_);
    }
    return op;
  }

  /**
   * @brief Process unary expression, extracting any call operand
   */
  template <typename UnaryExprType>
  ExprPtr ProcessUnaryExpr(const std::shared_ptr<const UnaryExprType>& op) {
    auto new_operand = VisitExpr(op->operand_);

    // Extract call from operand
    if (As<Call>(new_operand)) {
      new_operand = ExtractCallToTemp(new_operand);
    }

    if (new_operand.get() != op->operand_.get()) {
      // Extract DataType from op's type (which should be ScalarType)
      auto scalar_type = std::dynamic_pointer_cast<const ScalarType>(op->GetType());
      INTERNAL_CHECK_SPAN(scalar_type, op->span_) << "Unary expression type must be ScalarType";
      return std::make_shared<const UnaryExprType>(new_operand, scalar_type->dtype_, op->span_);
    }
    return op;
  }
};

// Statement visitors implementation

StmtPtr FlattenCallExprMutator::VisitStmt_(const SeqStmtsPtr& op) {
  std::vector<StmtPtr> new_stmts;

  for (const auto& stmt : op->stmts_) {
    pending_stmts_.clear();

    auto new_stmt = VisitStmt(stmt);

    // Add all pending statements directly as siblings before the current stmt
    for (const auto& pending : pending_stmts_) {
      new_stmts.push_back(pending);
    }

    new_stmts.push_back(new_stmt);
  }

  // The last child's extracted temps were already pushed into new_stmts above
  // but the entries also still sit in pending_stmts_. Scope visitors don't
  // notice (they save/restore around their own body), but FlattenFunctionBody
  // would treat them as a real leftover and double-add. Clear to make this
  // path unambiguous.
  pending_stmts_.clear();

  return SeqStmts::Flatten(std::move(new_stmts), op->span_);
}

StmtPtr FlattenCallExprMutator::VisitStmt_(const IfStmtPtr& op) {
  // Note: Don't clear pending_stmts_, preserve previous state

  auto new_condition = VisitExpr(op->condition_);

  // If condition is a call, extract to temporary variable
  if (As<Call>(new_condition)) {
    new_condition = ExtractCallToTemp(new_condition);
  }

  auto new_then = VisitControlFlowBody(op->then_body_);
  auto new_else = VisitControlFlowBody(op->else_body_);

  auto result = MutableCopy(op);
  result->condition_ = new_condition;
  result->then_body_ = new_then;
  result->else_body_ = new_else;
  return result;
}

StmtPtr FlattenCallExprMutator::VisitStmt_(const ForStmtPtr& op) {
  // Note: Don't clear pending_stmts_, preserve previous state

  // Range operands have the same left-to-right evaluation contract as binary
  // operands, including calls nested more deeply in a later bound.
  auto new_start = ExtractCallToTemp(VisitExpr(op->start_));
  auto new_stop = ExtractCallToTemp(VisitExpr(op->stop_));
  auto new_step = ExtractCallToTemp(VisitExpr(op->step_));

  // Flatten the body through FlattenScopeBody. It saves/restores the range's
  // own pending stmts for the parent SeqStmts, and — when the body is a single
  // (non-SeqStmts) statement — wraps the body's hoisted temporaries into a
  // SeqStmts so they are not dropped. A bare-call loop body whose args needed
  // hoisting otherwise lost the materializing AssignStmts (issue #1708:
  // rank-slice temps became undefined free vars by codegen → runtime KeyError).
  auto new_body = VisitControlFlowBody(op->body_);

  auto result = MutableCopy(op);
  result->start_ = new_start;
  result->stop_ = new_stop;
  result->step_ = new_step;
  result->body_ = new_body;
  return result;
}

StmtPtr FlattenCallExprMutator::VisitStmt_(const WhileStmtPtr& op) {
  // Note: Don't clear pending_stmts_, preserve previous state

  // SIMT codegen evaluates the complete condition in scf.while's before
  // region. Extracting any nested call here would evaluate it only once and
  // move loop-carried IterArgs out of scope. Preserve the whole expression,
  // including nested lane operations and scalar expressions around them.
  auto new_condition = op->condition_;
  PollLoadFinder poll;
  if (!preserve_while_conditions_) poll.VisitExpr(new_condition);
  if (poll.found) {
    // Materialize the first test before entry and refresh it on each backedge.
    // Ordinary assignment lowering then handles every operand, including views.
    auto loop = MutableCopy(op);
    auto body = VisitControlFlowBody(op->body_);
    for (const auto& arg : op->iter_args_) condition_inputs_[arg.get()] = arg->initValue_;
    auto first_test = BindPoll(new_condition);
    auto outer_pending = std::exchange(pending_stmts_, {});
    for (size_t i = 0; i < op->iter_args_.size(); ++i) {
      condition_inputs_[op->iter_args_[i].get()] = body->yield_values_[i];
    }
    auto next_test = BindPoll(new_condition);
    condition_inputs_.clear();
    body = transform_utils::AppendInTrailingScope(body, pending_stmts_);
    pending_stmts_ = std::move(outer_pending);
    auto predicate =
        std::make_shared<IterArg>(GenerateTempVarName(), first_test->GetType(), first_test, op->span_);
    loop->condition_ = predicate;
    loop->iter_args_.push_back(predicate);
    loop->return_vars_.push_back(
        std::make_shared<Var>(GenerateTempVarName(), predicate->GetType(), op->span_));
    auto yields = body->yield_values_;
    yields.push_back(next_test);
    loop->body_ = body->WithYieldValues(std::move(yields));
    return loop;
  }
  if (!preserve_while_conditions_) {
    new_condition = VisitExpr(new_condition);
    if (As<Call>(new_condition)) new_condition = ExtractCallToTemp(new_condition);
  }

  // Body temporaries still belong inside the loop, including for a bare
  // single-statement body. Preserve any pending statements from the caller.
  auto new_body = VisitControlFlowBody(op->body_);

  auto result = MutableCopy(op);
  result->condition_ = new_condition;
  result->body_ = new_body;
  return result;
}

StmtPtr FlattenCallExprMutator::VisitStmt_(const ReturnStmtPtr& op) {
  // Note: Don't clear pending_stmts_, preserve previous state so SeqStmts
  // visitor inserts our extracted temporaries before the ReturnStmt.

  std::vector<ExprPtr> new_values;
  new_values.reserve(op->value_.size());
  bool changed = false;

  for (const auto& value : op->value_) {
    auto visited = VisitExpr(value);

    // A direct `return call(...)` would otherwise reach codegen as a
    // ReturnStmt-wrapped Call, which several codegen paths silently drop
    // because they only walk top-level AssignStmt/EvalStmt for side effects.
    // Extract any Call value into a temporary so codegen always sees the
    // dispatch as a real statement.
    if (As<Call>(visited)) {
      visited = ExtractCallToTemp(visited);
      changed = true;
    } else if (visited.get() != value.get()) {
      changed = true;
    }
    new_values.push_back(visited);
  }

  if (!changed) {
    return op;
  }
  auto result = MutableCopy(op);
  result->value_ = std::move(new_values);
  return result;
}

ControlFlowBodyPtr FlattenCallExprMutator::VisitControlFlowBody(const ControlFlowBodyPtr& body) {
  auto outer_pending = std::move(pending_stmts_);
  pending_stmts_.clear();
  auto stmts = EnsureFlatSeqStmts(VisitStmt(body->stmts_), body->stmts_);
  auto values = body->yield_values_;
  for (auto& value : values) {
    value = VisitExpr(value);
    if (As<Call>(value) || As<Submit>(value)) value = ExtractCallToTemp(value);
  }
  auto result = body;
  if (stmts != body->stmts_ || values != body->yield_values_) {
    result = std::make_shared<ControlFlowBody>(stmts, std::move(values), body->span_, body->yield_span_);
  }
  // Yield operands may reference definitions inside the trailing scope.
  result = transform_utils::AppendInTrailingScope(result, pending_stmts_);
  pending_stmts_ = std::move(outer_pending);
  return result;
}

StmtPtr FlattenCallExprMutator::VisitStmt_(const InCoreScopeStmtPtr& op) {
  auto new_body = FlattenScopeBody(op->body_);
  if (new_body.get() == op->body_.get()) return op;
  return std::make_shared<const InCoreScopeStmt>(op->split_, op->name_hint_, std::move(new_body), op->span_,
                                                 op->leading_comments_, op->attrs_);
}

StmtPtr FlattenCallExprMutator::VisitStmt_(const ClusterScopeStmtPtr& op) {
  auto new_body = FlattenScopeBody(op->body_);
  if (new_body.get() == op->body_.get()) return op;
  return std::make_shared<const ClusterScopeStmt>(op->name_hint_, std::move(new_body), op->span_,
                                                  op->leading_comments_, op->attrs_);
}

StmtPtr FlattenCallExprMutator::VisitStmt_(const GraphScopeStmtPtr& op) {
  std::vector<std::pair<std::string, std::any>> new_attrs;
  const bool attrs_changed = FlattenCalendarHashAttr(op->attrs_, &new_attrs);
  auto new_body = FlattenScopeBody(op->body_);
  if (!attrs_changed && new_body.get() == op->body_.get()) return op;
  std::vector<std::pair<std::string, std::any>> attrs_to_use;
  if (attrs_changed) {
    attrs_to_use = std::move(new_attrs);
  } else {
    attrs_to_use = op->attrs_;
  }
  return std::make_shared<const GraphScopeStmt>(op->name_hint_, std::move(new_body), op->span_,
                                                op->leading_comments_, std::move(attrs_to_use));
}

StmtPtr FlattenCallExprMutator::VisitStmt_(const RegScopeStmtPtr& op) {
  auto new_body = FlattenScopeBody(op->body_);
  if (new_body.get() == op->body_.get()) return op;
  auto result = MutableCopy(op);
  result->body_ = std::move(new_body);
  return result;
}

StmtPtr FlattenCallExprMutator::VisitStmt_(const HierarchyScopeStmtPtr& op) {
  auto new_body = FlattenScopeBody(op->body_);
  if (new_body.get() == op->body_.get()) return op;
  return std::make_shared<const HierarchyScopeStmt>(op->level_, op->role_, op->name_hint_,
                                                    std::move(new_body), op->span_, op->leading_comments_,
                                                    op->attrs_);
}

StmtPtr FlattenCallExprMutator::VisitStmt_(const SpmdScopeStmtPtr& op) {
  auto new_core_num = VisitExpr(op->core_num_);
  auto new_body = FlattenScopeBody(op->body_);
  if (new_core_num == op->core_num_ && new_body == op->body_) return op;
  return std::make_shared<const SpmdScopeStmt>(std::move(new_core_num), op->sync_start_, op->name_hint_,
                                               std::move(new_body), op->span_, op->leading_comments_,
                                               op->attrs_);
}

StmtPtr FlattenCallExprMutator::VisitStmt_(const SplitAivScopeStmtPtr& op) {
  auto new_body = FlattenScopeBody(op->body_);
  if (new_body.get() == op->body_.get()) return op;
  return std::make_shared<const SplitAivScopeStmt>(op->split_, op->count_, op->name_hint_,
                                                   std::move(new_body), op->span_, op->leading_comments_,
                                                   op->attrs_);
}

StmtPtr FlattenCallExprMutator::VisitStmt_(const RuntimeScopeStmtPtr& op) {
  auto new_body = FlattenScopeBody(op->body_);
  if (new_body.get() == op->body_.get()) return op;
  return std::make_shared<const RuntimeScopeStmt>(op->manual_, op->name_hint_, std::move(new_body), op->span_,
                                                  op->leading_comments_, op->attrs_);
}

// Expression visitors implementation

ExprPtr FlattenCallExprMutator::VisitExpr_(const MakeTuplePtr& op) {
  std::vector<ExprPtr> elements;
  elements.reserve(op->elements_.size());
  bool changed = false;
  for (const auto& element : op->elements_) {
    // Tuple construction eagerly evaluates every element, even if a later
    // projection selects another slot. Materialize calls before visiting the
    // next element so folding that projection cannot drop or reorder effects.
    auto visited = ExtractCallToTemp(VisitExpr(element));
    changed |= visited.get() != element.get();
    elements.push_back(std::move(visited));
  }
  if (!changed) return op;
  return std::make_shared<MakeTuple>(std::move(elements), op->span_);
}

ExprPtr FlattenCallExprMutator::VisitExpr_(const TupleGetItemExprPtr& op) {
  // A tuple-returning Call/Submit must also be evaluated at this position,
  // rather than remaining nested until a later consumer visits the tuple.
  auto tuple = ExtractCallToTemp(VisitExpr(op->tuple_));
  if (tuple.get() == op->tuple_.get()) return op;
  return std::make_shared<TupleGetItemExpr>(tuple, op->index_, op->span_);
}

ExprPtr FlattenCallExprMutator::VisitExpr_(const CallPtr& op) {
  if (IsControlPipeInit(op->op_)) {
    backward_sync_[op->GetKwarg<int>("id", 0)] = op->GetKwarg<bool>("enable_backward", true);
  }
  std::vector<ExprPtr> new_args;
  bool changed = false;

  for (const auto& arg : op->args_) {
    auto value = FlattenArgument(arg);
    changed |= value != arg;
    new_args.push_back(std::move(value));
  }

  // View result shapes and strides also refer to condition operands. Rebuild
  // the descriptor from the initial or yielded coordinates before binding it.
  if (changed && !condition_inputs_.empty() && IsOp(op, "tensor.view")) {
    return transform_utils::RebuildRegisteredCall(op, new_args,
                                                  [this](const ExprPtr& expr) { return VisitExpr(expr); });
  }

  std::vector<std::pair<std::string, std::any>> new_attrs;
  const bool attrs_changed = FlattenCalendarHashAttr(op->attrs_, &new_attrs);
  if (changed || attrs_changed) {
    std::vector<std::pair<std::string, std::any>> attrs_to_use;
    if (attrs_changed) {
      attrs_to_use = std::move(new_attrs);
    } else {
      attrs_to_use = op->attrs_;
    }
    return std::make_shared<Call>(op->op_, new_args, op->kwargs_, std::move(attrs_to_use), op->GetType(),
                                  op->span_);
  }
  return op;
}

// Submit (pl.submit inside pl.manual_scope) is a sibling ObjectKind of Call;
// VisitExpr_(CallPtr) never sees it, so a nested Call/Submit argument of a
// Submit is left inline, violating the three-address "Call arguments cannot be
// calls" invariant. Mirror the Call handler but rebuild a Submit, preserving
// deps_ / kwargs_ / attrs_ and the TASK_ID-augmented return type.
ExprPtr FlattenCallExprMutator::VisitExpr_(const SubmitPtr& op) {
  std::vector<ExprPtr> new_args;
  bool changed = false;

  for (const auto& arg : op->args_) {
    auto value = FlattenArgument(arg);
    changed |= value != arg;
    new_args.push_back(std::move(value));
  }

  auto core_num = op->core_num_;
  if (core_num && *core_num) core_num = VisitExpr(*core_num);
  std::vector<std::pair<std::string, std::any>> new_attrs;
  const bool attrs_changed = FlattenCalendarHashAttr(op->attrs_, &new_attrs);
  if (changed || core_num != op->core_num_ || attrs_changed) {
    std::vector<std::pair<std::string, std::any>> attrs_to_use;
    if (attrs_changed) {
      attrs_to_use = std::move(new_attrs);
    } else {
      attrs_to_use = op->attrs_;
    }
    // deps_ are TaskId Vars/Arrays, never nested calls — pass through unchanged.
    return std::make_shared<Submit>(op->op_, new_args, op->deps_, op->kwargs_, std::move(attrs_to_use),
                                    op->GetType(), op->span_, std::move(core_num), op->sync_start_,
                                    op->allow_early_resolve_, op->predicate_, op->resource_deps_);
  }
  return op;
}

// Binary expression visitors
ExprPtr FlattenCallExprMutator::VisitExpr_(const AddPtr& op) { return ProcessBinaryExpr(op); }
ExprPtr FlattenCallExprMutator::VisitExpr_(const SubPtr& op) { return ProcessBinaryExpr(op); }
ExprPtr FlattenCallExprMutator::VisitExpr_(const MulPtr& op) { return ProcessBinaryExpr(op); }
ExprPtr FlattenCallExprMutator::VisitExpr_(const FloorDivPtr& op) { return ProcessBinaryExpr(op); }
ExprPtr FlattenCallExprMutator::VisitExpr_(const FloorModPtr& op) { return ProcessBinaryExpr(op); }
ExprPtr FlattenCallExprMutator::VisitExpr_(const FloatDivPtr& op) { return ProcessBinaryExpr(op); }
ExprPtr FlattenCallExprMutator::VisitExpr_(const MinPtr& op) { return ProcessBinaryExpr(op); }
ExprPtr FlattenCallExprMutator::VisitExpr_(const MaxPtr& op) { return ProcessBinaryExpr(op); }
ExprPtr FlattenCallExprMutator::VisitExpr_(const PowPtr& op) { return ProcessBinaryExpr(op); }
ExprPtr FlattenCallExprMutator::VisitExpr_(const EqPtr& op) { return ProcessBinaryExpr(op); }
ExprPtr FlattenCallExprMutator::VisitExpr_(const NePtr& op) { return ProcessBinaryExpr(op); }
ExprPtr FlattenCallExprMutator::VisitExpr_(const LtPtr& op) { return ProcessBinaryExpr(op); }
ExprPtr FlattenCallExprMutator::VisitExpr_(const LePtr& op) { return ProcessBinaryExpr(op); }
ExprPtr FlattenCallExprMutator::VisitExpr_(const GtPtr& op) { return ProcessBinaryExpr(op); }
ExprPtr FlattenCallExprMutator::VisitExpr_(const GePtr& op) { return ProcessBinaryExpr(op); }
ExprPtr FlattenCallExprMutator::VisitExpr_(const AndPtr& op) { return ProcessBinaryExpr(op); }
ExprPtr FlattenCallExprMutator::VisitExpr_(const OrPtr& op) { return ProcessBinaryExpr(op); }
ExprPtr FlattenCallExprMutator::VisitExpr_(const XorPtr& op) { return ProcessBinaryExpr(op); }
ExprPtr FlattenCallExprMutator::VisitExpr_(const BitAndPtr& op) { return ProcessBinaryExpr(op); }
ExprPtr FlattenCallExprMutator::VisitExpr_(const BitOrPtr& op) { return ProcessBinaryExpr(op); }
ExprPtr FlattenCallExprMutator::VisitExpr_(const BitXorPtr& op) { return ProcessBinaryExpr(op); }
ExprPtr FlattenCallExprMutator::VisitExpr_(const BitShiftLeftPtr& op) { return ProcessBinaryExpr(op); }
ExprPtr FlattenCallExprMutator::VisitExpr_(const BitShiftRightPtr& op) { return ProcessBinaryExpr(op); }

// Unary expression visitors
ExprPtr FlattenCallExprMutator::VisitExpr_(const AbsPtr& op) { return ProcessUnaryExpr(op); }
ExprPtr FlattenCallExprMutator::VisitExpr_(const NegPtr& op) { return ProcessUnaryExpr(op); }
ExprPtr FlattenCallExprMutator::VisitExpr_(const NotPtr& op) { return ProcessUnaryExpr(op); }
ExprPtr FlattenCallExprMutator::VisitExpr_(const BitNotPtr& op) { return ProcessUnaryExpr(op); }
ExprPtr FlattenCallExprMutator::VisitExpr_(const CastPtr& op) { return ProcessUnaryExpr(op); }

/**
 * @brief Transform a function by flattening nested call expressions
 */
FunctionPtr TransformFlattenCallExpr(const FunctionPtr& func) {
  INTERNAL_CHECK(func) << "FlattenCallExpr cannot run on null function";

  FlattenCallExprMutator mutator(func->func_type_ == FunctionType::SIMT);
  auto new_body = mutator.FlattenFunctionBody(func->body_);
  auto result = MutableCopy(func);
  result->body_ = new_body;
  return result;
}

}  // namespace

// Factory function
namespace pass {
Pass FlattenCallExpr() {
  return CreateFunctionPass(TransformFlattenCallExpr, "FlattenCallExpr", kFlattenCallExprProperties);
}
}  // namespace pass

}  // namespace ir
}  // namespace pypto
