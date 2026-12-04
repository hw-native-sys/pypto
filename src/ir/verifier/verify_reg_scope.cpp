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
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_reg_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/arith/const_fold.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/hardware_loop_analysis.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/verifier/reg_scope.h"
#include "pypto/ir/verifier/verifier.h"

namespace pypto::ir {
namespace {
struct LoopAccessFacts {
  std::unordered_set<const ForStmt*> loops_with_access;
  std::unordered_set<const Stmt*> may_exit;
  std::unordered_set<const Var*> assigned_scalars;
  std::unordered_set<const Var*> rebound_scalars;
  std::unordered_set<const Var*> call_arguments;
};

// A fixed budget across the whole loop nest bounds visits per IR node. Small
// iteration spaces are checked exactly, including non-monotone offsets. Beyond
// the budget, two walks suffice only for an offset affine in one remaining index.
class RegisterLoopBoundsChecker : public IRVisitor {
 public:
  RegisterLoopBoundsChecker(const LoopAccessFacts& facts, std::vector<Diagnostic>& diagnostics)
      : facts_(facts), diagnostics_(diagnostics) {}

  void Run(const StmtPtr& body) {
    VisitStmt(body);
    if (used_endpoints_ && diagnostics_.empty()) {
      last_ = true;
      Restore(0);
      flow_ = kNext;
      ++binding_generation_;
      VisitStmt(body);
    }
  }

 protected:
  void VisitStmt(const StmtPtr& stmt) override {
    if (!diagnostics_.empty() || !(flow_ & kNext)) return;
    const unsigned previous_exits = flow_ & ~kNext;
    flow_ = kNext;
    IRVisitor::VisitStmt(stmt);
    flow_ |= previous_exits;
  }

  [[nodiscard]] bool ShouldVisitScopeAttr(const std::string& key) const override {
    // Dispatch predicates guard execution of the whole scope. Its body must
    // still be valid whenever the caller chooses to launch it.
    return key != kAttrPredicate;
  }

  void VisitControlFlowBody(const ControlFlowBodyPtr& body) override {
    VisitStmt(body->stmts_);
    if (flow_ & kNext) {
      for (const auto& value : body->yield_values_) VisitExpr(value);
    }
  }

  void VisitStmt_(const ForStmtPtr& loop) override {
    const auto* var = loop->loop_var_.get();
    if (!facts_.loops_with_access.count(loop.get())) {
      ++binding_generation_;
      return;
    }
    if (loop->kind_ == ForKind::Parallel || loop->kind_ == ForKind::Unroll ||
        facts_.call_arguments.count(var) || Lookup(var) ||
        GetScalarDtype(loop->loop_var_) != DataType::INDEX) {
      VisitUnknownLoop(loop->body_, var);
      return;
    }
    const auto start = Evaluate(loop->start_);
    const auto stop = Evaluate(loop->stop_);
    const auto step = Evaluate(loop->step_);
    const auto bounds = {Classify(loop->start_), Classify(loop->stop_), Classify(loop->step_)};
    for (const auto& form : bounds) {
      if (form.kind == Kind::Runtime) {
        VisitUnknownLoop(loop->body_, var);
        return;
      }
    }
    for (const auto& form : bounds) {
      if (!form.IsFixed()) {
        CannotProve("nested loop bounds", loop->span_);
        return;
      }
    }
    if (!start || !stop || !step) {
      CannotProve("loop bounds", loop->span_);
      return;
    }
    if (*step == 0 || (*step > 0 && *start >= *stop) || (*step < 0 && *start <= *stop)) return;
    const int64_t end = *step > 0 ? *stop - 1 : *stop + 1;
    const __int128 trips = (static_cast<__int128>(end) - *start) / *step + 1;
    const auto saved_budget = budget_;
    const bool exact = trips <= budget_;
    const int visits = exact ? static_cast<int>(trips) : 1;
    budget_ /= visits;
    used_endpoints_ |= !exact;
    const auto* enclosing = current_;
    const auto enclosing_index = current_index_;
    const auto previous_iteration = iteration_id_;
    current_ = var;
    const auto mark = bindings_.size();
    std::vector<Binding> carries;
    carries.reserve(loop->iter_args_.size());
    const auto& yields = loop->body_->yield_values_;
    for (size_t i = 0; i < loop->iter_args_.size(); ++i) {
      const auto& arg = loop->iter_args_[i];
      const auto binding = InitialCarry(arg);
      const bool invariant =
          i < yields.size() && yields[i] == arg && !facts_.rebound_scalars.count(arg.get());
      carries.push_back(exact || invariant ? binding : UnprovedCarry(binding));
    }
    const bool outer_guard = uncertain_guard_;
    uncertain_guard_ |= !exact && facts_.may_exit.count(loop.get());
    unsigned exits = 0;
    for (int i = 0; i < visits && diagnostics_.empty(); ++i) {
      iteration_id_ = ++binding_generation_;
      flow_ = kNext;
      const __int128 ordinal = !exact && last_ ? trips - 1 : i;
      const auto iteration = static_cast<int64_t>(*start + ordinal * *step);
      current_index_ = iteration;
      int64_t adjacent = iteration;
      if (!exact) adjacent = last_ ? iteration - *step : iteration + *step;
      Bind(var, {iteration, adjacent, {Kind::Affine, exact ? nullptr : var}});
      for (size_t j = 0; j < carries.size(); ++j) {
        Bind(loop->iter_args_[j].get(), carries[j]);
      }
      VisitControlFlowBody(loop->body_);
      if (!carries.empty() && i + 1 < visits && diagnostics_.empty()) {
        UpdateCarries(yields, carries);
      }
      Restore(mark);
      exits |= flow_ & kReturn;
      if (flow_ & kBreak) exits |= kNext;
      if (!(flow_ & (kNext | kContinue))) break;
    }
    flow_ = exits | ((flow_ & (kNext | kContinue)) ? kNext : 0U);
    uncertain_guard_ = outer_guard;
    current_ = enclosing;
    current_index_ = enclosing_index;
    iteration_id_ = previous_iteration;
    budget_ = saved_budget;
    ++binding_generation_;
  }

  void VisitStmt_(const SeqStmtsPtr& seq) override {
    for (const auto& stmt : seq->stmts_) {
      VisitStmt(stmt);
      if (!(flow_ & kNext) || !diagnostics_.empty()) break;
    }
  }

  void VisitStmt_(const IfStmtPtr& branch) override {
    VisitExpr(branch->condition_);
    const auto form = Classify(branch->condition_);
    const auto condition = Condition(branch->condition_, form);
    BranchAssignments assignments{binding_generation_};
    auto* enclosing_branch = branch_assignments_;
    if (!condition && form.kind != Kind::Runtime && !enclosing_branch && iteration_id_) {
      branch_assignments_ = &assignments;
    }
    const bool outer_guard = uncertain_guard_;
    uncertain_guard_ |= !condition.has_value();
    unsigned paths = 0;
    std::vector<Binding> results;
    auto visit_path = [&](const ControlFlowBodyPtr& body, size_t path) {
      const auto mark = bindings_.size();
      if (!condition) {
        ++binding_generation_;
        if (branch_assignments_ == &assignments) assignments.path = path;
        if (enclosing_branch) ++enclosing_branch->nested;
      }
      flow_ = kNext;
      if (body) VisitControlFlowBody(body);
      if ((flow_ & kNext) && !branch->return_vars_.empty()) {
        const bool has_yield = body && body->yield_values_.size() == branch->return_vars_.size();
        const bool first_path = results.empty();
        for (size_t i = 0; i < branch->return_vars_.size(); ++i) {
          const auto value = has_yield ? ScalarBinding(body->yield_values_[i]) : Binding{};
          if (first_path) {
            results.push_back(value);
          } else {
            results[i] = MergeBranches(results[i], value, form);
          }
        }
      }
      paths |= flow_;
      if (!condition) {
        if (enclosing_branch) --enclosing_branch->nested;
        assignments.reaches_join[path] = (flow_ & kNext) != 0;
      }
      Restore(mark);
    };
    if (!condition || *condition) visit_path(branch->then_body_, 0);
    if (!condition || !*condition) visit_path(branch->else_body_, 1);
    // A selected path supplies the reaching definitions of pre-SSA names.
    // Distinct executions of an unresolved branch must keep those names isolated.
    if (!condition.has_value()) ++binding_generation_;
    if (branch_assignments_ == &assignments) {
      for (const auto& [var, writes] : assignments.values) {
        bool static_value = true;
        for (size_t i = 0; i < writes.paths.size(); ++i) {
          const auto& arm = writes.paths[i];
          if (assignments.reaches_join[i]) {
            static_value &= arm.static_only && (arm.definite || writes.incoming_static);
          }
        }
        if (static_value) {
          discarded_values_[var] = iteration_id_;
        } else {
          discarded_values_.erase(var);
        }
      }
    }
    branch_assignments_ = enclosing_branch;
    uncertain_guard_ = outer_guard;
    flow_ = paths;
    for (size_t i = 0; i < results.size(); ++i) {
      const auto& var = branch->return_vars_[i];
      if (As<ScalarType>(var->GetType()) && !facts_.call_arguments.count(var.get())) {
        Bind(var.get(), results[i]);
      }
    }
  }

  void VisitStmt_(const BreakStmtPtr&) override { flow_ = kBreak; }
  void VisitStmt_(const ContinueStmtPtr&) override { flow_ = kContinue; }
  void VisitStmt_(const ReturnStmtPtr& stmt) override {
    IRVisitor::VisitStmt_(stmt);
    flow_ = kReturn;
  }
  void VisitStmt_(const WhileStmtPtr& loop) override { VisitUnknownLoop(loop->body_); }

  void VisitStmt_(const AssignStmtPtr& stmt) override {
    VisitExpr(stmt->value_);
    if (As<ScalarType>(stmt->var_->GetType()) && !facts_.call_arguments.count(stmt->var_.get())) {
      Bind(stmt->var_.get(), ScalarBinding(stmt->value_));
    }
  }

  void VisitExpr_(const CallPtr& call) override {
    IRVisitor::VisitExpr_(call);
    if (!current_ || !diagnostics_.empty() || !(IsOp(call, "reg.load") || IsOp(call, "reg.store")) ||
        As<ConstInt>(call->args_[1])) {
      return;
    }
    const auto form = Classify(call->args_[1]);
    if (form.kind == Kind::Runtime) return;
    const auto offset = Evaluate(call->args_[1]);
    const auto& name = call->op_->name_;
    if (form.kind != Kind::Affine || !offset) {
      CannotProve(name + " offset bounds", call->span_);
      return;
    }
    auto args = call->args_;
    args[1] = std::make_shared<ConstInt>(*offset, DataType::INDEX, args[1]->span_);
    try {
      (void)OpRegistry::GetInstance().Create(name, args, call->kwargs_, call->span_);
    } catch (const pypto::ValueError& error) {
      if (uncertain_guard_) {
        CannotProve(name + " offset bounds under the loop guard", call->span_);
      } else {
        diagnostics_.emplace_back(DiagnosticSeverity::Error, "RegScopeValid", 0,
                                  name + " at " + current_->name_hint_ + " = " +
                                      std::to_string(current_index_) + ": " + error.what(),
                                  call->span_);
      }
      return;
    }
    if (form.axis) {
      const auto adjacent = Evaluate(call->args_[1], true);
      if (!adjacent || !PreservesLayoutConstraints(call, *offset, *adjacent)) {
        CannotProve(name + " layout constraints", call->span_);
      }
    }
  }

 private:
  // The canonical register operator has already checked a positive,
  // representable static shape and a legal footprint at the sampled offset.
  // An affine offset changes by the same amount at each executed iteration.
  // Keeping its residue modulo a layout period preserves every lane's position
  // within that period, including its alignment and initialized columns.
  static bool PreservesLayoutConstraints(const CallPtr& call, int64_t offset, int64_t adjacent) {
    const auto tile = As<TileType>(call->args_[0]->GetType());
    if (offset == adjacent || !tile->tile_view_) return true;
    const auto& view = *tile->tile_view_;
    if (view.compact == CompactMode::row_plus_one) {
      const auto rows = As<ConstInt>(tile->shape_[0])->value_;
      constexpr int64_t kBf16BlockElements = 16;
      const int64_t period = (rows + 1) * kBf16BlockElements;
      return offset % period == adjacent % period;
    }
    if (!IsOp(call, "reg.load") || view.valid_shape.empty()) return true;
    int64_t period = 1;
    for (size_t i = tile->shape_.size(); i > 1; --i) {
      const auto dim = As<ConstInt>(tile->shape_[i - 1])->value_;
      period *= dim;
      const auto valid = As<ConstInt>(view.valid_shape[i - 1]);
      if (valid && valid->value_ < dim && offset % period != adjacent % period) return false;
    }
    return true;
  }

  enum : unsigned { kNext = 1U, kContinue = 2U, kBreak = 4U, kReturn = 8U };
  enum class Kind { Affine, NonAffine, Runtime };
  struct Form {
    Kind kind;
    const Var* axis = nullptr;  // The only induction variable left unenumerated.
    [[nodiscard]] bool IsFixed() const { return kind == Kind::Affine && !axis; }
  };
  struct Binding {
    std::optional<int64_t> value;
    std::optional<int64_t> adjacent;
    Form form{Kind::Runtime};
  };

  struct BranchWrites {
    struct Path {
      bool static_only = true;
      bool definite = false;
    };
    std::array<Path, 2> paths;
    bool incoming_static = false;
  };

  struct BranchAssignments {
    size_t incoming_generation;
    std::unordered_map<const Var*, BranchWrites> values{};
    std::array<bool, 2> reaches_join{};
    size_t path = 0;
    size_t nested = 0;
  };

  Form Classify(const ExprPtr& expr) const {
    if (As<ConstInt>(expr) || As<ConstBool>(expr)) return {Kind::Affine};
    if (auto var = AsVarLike(expr)) {
      if (const auto* binding = Lookup(var.get())) return binding->form;
      if (IsDiscardedStatic(var.get())) return {Kind::NonAffine};
      return {Kind::Runtime};
    }
    if (auto unary = As<UnaryExpr>(expr)) {
      const auto input = Classify(unary->operand_);
      if (input.kind != Kind::Affine || input.IsFixed()) return input;
      if (As<Neg>(expr) && GetScalarDtype(expr) == DataType::INDEX) return input;
      return {Kind::NonAffine};
    }
    if (auto binary = As<BinaryExpr>(expr)) {
      const auto lhs = Classify(binary->left_);
      const auto rhs = Classify(binary->right_);
      if (lhs.kind == Kind::Runtime || rhs.kind == Kind::Runtime) return {Kind::Runtime};
      if (lhs.IsFixed() && rhs.IsFixed()) return {Kind::Affine};
      if (lhs.kind == Kind::Affine && rhs.kind == Kind::Affine &&
          (!lhs.axis || !rhs.axis || lhs.axis == rhs.axis) && GetScalarDtype(expr) == DataType::INDEX &&
          (As<Add>(expr) || As<Sub>(expr) || (As<Mul>(expr) && (!lhs.axis || !rhs.axis)))) {
        return {Kind::Affine, lhs.axis ? lhs.axis : rhs.axis};
      }
      return {Kind::NonAffine};
    }
    return {Kind::Runtime};
  }

  std::optional<bool> Condition(const ExprPtr& expr, const Form& form) const {
    if (!form.IsFixed()) return std::nullopt;
    if (auto value = As<ConstBool>(expr)) return value->value_;
    if (auto var = AsVarLike(expr)) {
      const auto* binding = Lookup(var.get());
      if (binding && binding->value) return *binding->value != 0;
    }
    if (auto cmp = As<BinaryExpr>(expr)) {
      const auto lhs = Evaluate(cmp->left_);
      const auto rhs = Evaluate(cmp->right_);
      if (lhs && rhs) {
        auto folded = As<ConstBool>(arith::TryConstFoldBinary(
            cmp->GetKind(), arith::MakeConstInt(*lhs, GetScalarDtype(cmp->left_)),
            arith::MakeConstInt(*rhs, GetScalarDtype(cmp->right_)), DataType::BOOL));
        if (folded) return folded->value_;
      }
    }
    return std::nullopt;
  }

  Binding ScalarBinding(const ExprPtr& expr) const {
    const auto type = As<ScalarType>(expr->GetType());
    if (!type) return {};
    const auto form = Classify(expr);
    if (type->dtype_ == DataType::BOOL) {
      const std::optional<int64_t> value = Condition(expr, form);
      return {value, value, form};
    }
    const auto value = Evaluate(expr);
    return {value, form.axis ? Evaluate(expr, true) : value, form};
  }

  static Binding MergeBranches(const Binding& lhs, const Binding& rhs, const Form& condition) {
    // Two affine expressions on the same axis agree everywhere if they agree
    // at consecutive indices. Distinct static alternatives are piecewise.
    if (lhs.form.kind == Kind::Affine && rhs.form.kind == Kind::Affine && lhs.form.axis == rhs.form.axis &&
        lhs.value && lhs.value == rhs.value && lhs.adjacent && lhs.adjacent == rhs.adjacent) {
      return lhs;
    }
    if (condition.kind == Kind::Runtime || lhs.form.kind == Kind::Runtime || rhs.form.kind == Kind::Runtime) {
      return {};
    }
    return {std::nullopt, std::nullopt, {Kind::NonAffine}};
  }

  Binding InitialCarry(const IterArgPtr& arg) const {
    if (!As<ScalarType>(arg->GetType()) || facts_.call_arguments.count(arg.get())) return {};
    return ScalarBinding(arg->initValue_);
  }

  static Binding UnprovedCarry(const Binding& binding) {
    if (binding.form.kind == Kind::Runtime) return {};
    return {std::nullopt, std::nullopt, {Kind::NonAffine}};
  }

  void UpdateCarries(const std::vector<ExprPtr>& yields, std::vector<Binding>& carries) const {
    const bool reaches_yield = (flow_ & kNext) && !(flow_ & kContinue) && yields.size() == carries.size();
    // Evaluate every yield against the same old environment. A continue can
    // bypass the tail, so it cannot establish the next exact scalar value.
    for (size_t i = 0; i < carries.size(); ++i) {
      carries[i] = reaches_yield ? ScalarBinding(yields[i]) : UnprovedCarry(carries[i]);
    }
  }

  std::optional<int64_t> Evaluate(const ExprPtr& expr, bool adjacent = false) const {
    return arith::TryEvaluateIntConstant(expr, [this, adjacent](const VarPtr& var) -> std::optional<int64_t> {
      const auto* binding = Lookup(var.get());
      if (!binding) return std::nullopt;
      return adjacent ? binding->adjacent : binding->value;
    });
  }

  void VisitUnknownLoop(const ControlFlowBodyPtr& body, const Var* var = nullptr) {
    // Use no value for this loop's induction variable. An independent static
    // child still has known indices whenever the outer loop executes.
    const auto mark = bindings_.size();
    const bool masked = var && unknown_indices_.insert(var).second;
    ++binding_generation_;
    if (branch_assignments_) ++branch_assignments_->nested;
    VisitControlFlowBody(body);
    if (branch_assignments_) --branch_assignments_->nested;
    if (masked) unknown_indices_.erase(var);
    ++binding_generation_;
    flow_ = kNext | (flow_ & kReturn);
    Restore(mark);
  }

  const Binding* Lookup(const Var* var) const {
    if (unknown_indices_.count(var)) return nullptr;
    if (auto it = rebound_values_.find(var);
        it != rebound_values_.end() && it->second.generation == binding_generation_) {
      return &it->second.binding;
    }
    auto it = values_.find(var);
    return it == values_.end() ? nullptr : &it->second;
  }

  void Bind(const Var* var, Binding binding) {
    // A pre-SSA name can be reassigned within a straight-line sequence.
    // Its reaching definition cannot be carried across an unanalyzed join.
    if (facts_.rebound_scalars.count(var) || (var == current_ && facts_.assigned_scalars.count(var))) {
      RecordBranchAssignment(var, binding.form.kind);
      rebound_values_[var] = {binding, binding_generation_};
    } else if (values_.emplace(var, binding).second) {
      bindings_.push_back(var);
    }
  }
  [[nodiscard]] bool IsDiscardedStatic(const Var* var) const {
    auto it = discarded_values_.find(var);
    return it != discarded_values_.end() && it->second == iteration_id_;
  }

  void RecordBranchAssignment(const Var* var, Kind kind) {
    if (!branch_assignments_) {
      discarded_values_.erase(var);
      return;
    }
    auto& branch = *branch_assignments_;
    auto [it, inserted] = branch.values.try_emplace(var);
    auto& writes = it->second;
    if (inserted) {
      const auto incoming = rebound_values_.find(var);
      writes.incoming_static =
          IsDiscardedStatic(var) ||
          (incoming != rebound_values_.end() && incoming->second.generation == branch.incoming_generation &&
           incoming->second.binding.form.kind != Kind::Runtime);
    }
    auto& arm = writes.paths[branch.path];
    const bool static_value = kind != Kind::Runtime;
    // A straight-line write replaces the preceding definition for this arm.
    // A nested unresolved path may or may not execute its write.
    if (branch.nested == 0) {
      arm = {static_value, true};
    } else {
      arm.static_only &= static_value;
    }
  }

  void Restore(size_t mark) {
    while (bindings_.size() > mark) {
      values_.erase(bindings_.back());
      bindings_.pop_back();
    }
  }
  void CannotProve(const std::string& subject, const Span& span) {
    diagnostics_.emplace_back(DiagnosticSeverity::Error, "RegScopeValid", 0,
                              "Cannot prove " + subject + " for every iteration of the static loop", span);
  }

  const LoopAccessFacts& facts_;
  std::vector<Diagnostic>& diagnostics_;
  struct ReboundValue {
    Binding binding;
    size_t generation;
  };
  std::unordered_map<const Var*, Binding> values_;
  std::unordered_map<const Var*, ReboundValue> rebound_values_;
  std::unordered_map<const Var*, size_t> discarded_values_;
  std::unordered_set<const Var*> unknown_indices_;
  size_t binding_generation_ = 0;
  size_t iteration_id_ = 0;
  BranchAssignments* branch_assignments_ = nullptr;
  std::vector<const Var*> bindings_;
  const Var* current_ = nullptr;
  int64_t current_index_ = 0;
  unsigned flow_ = kNext;
  int budget_ = 64;
  bool used_endpoints_ = false;
  bool last_ = false;
  bool uncertain_guard_ = false;
};

/// Two linear walks separate ownership from uses, including uses preceding an
/// illegal definition. Maps use Var identity, never spelling: rebinding a name
/// to a Tile result must not accidentally authorize an earlier Reg escape.
class RegionChecker : public IRVisitor {
  const Call* statement_barrier_ = nullptr;

 public:
  RegionChecker(FunctionPtr function, std::vector<Diagnostic>& diagnostics, bool final)
      : function_(std::move(function)), diagnostics_(diagnostics), final_(final) {}

  void Run() {
    for (const auto& p : function_->params_) {
      owners_[p.get()] = nullptr;
      if (ContainsRegionValue(p->GetType(), false)) Error("Reg cannot cross a function boundary", p->span_);
    }
    for (const auto& t : function_->return_types_) {
      if (ContainsRegionValue(t, false)) {
        Error("Reg cannot cross a function return boundary", function_->span_);
      }
    }
    collecting_ = true;
    VisitStmt(function_->body_);
    collecting_ = false;
    VisitStmt(function_->body_);
    if (diagnostics_.empty() && !loop_facts_.loops_with_access.empty()) {
      RegisterLoopBoundsChecker(loop_facts_, diagnostics_).Run(function_->body_);
    }
  }

 protected:
  void VisitStmt(const StmtPtr& stmt) override {
    if (!collecting_) return IRVisitor::VisitStmt(stmt);
    const auto before = exits_;
    if (As<BreakStmt>(stmt) || As<ContinueStmt>(stmt) || As<ReturnStmt>(stmt)) ++exits_;
    IRVisitor::VisitStmt(stmt);
    if (exits_ != before) loop_facts_.may_exit.insert(stmt.get());
  }

  void VisitStmt_(const RegScopeStmtPtr& op) override {
    if (collecting_) {
      if (region_) Error("RegScope cannot nest", op->span_);
      if (!incore_ || blocked_ || function_->func_type_ == FunctionType::AIC) {
        Error("RegScope requires an InCore/AIV context", op->span_);
      }
      if (final_ && function_->func_type_ != FunctionType::AIV && function_->func_type_ != FunctionType::VF) {
        Error("RegScope final placement requires AIV after ExpandMixedKernel", op->span_);
      }
      const auto* context = PassContext::Current();
      const auto* backend =
          context ? context->TryGetBackend()
                  : (backend::BackendConfig::IsConfigured() ? backend::BackendConfig::GetBackend() : nullptr);
      if (backend && backend->GetExtension<backend::AscendRegSpec>() == nullptr) {
        Error("RegScope requires an A5 (Ascend950) target", op->span_);
      }
    }
    auto previous = region_;
    region_ = op.get();
    IRVisitor::VisitStmt_(op);
    region_ = previous;
  }
  void VisitStmt_(const InCoreScopeStmtPtr& op) override {
    bool prev = incore_;
    bool previous_blocked = blocked_;
    // Wrapper Group/Spmd functions cannot contain RegScope directly. An
    // explicit InCore scope still establishes a legal pre-outlining context.
    // Match the existing outliner's orchestration-like owners: this is a
    // device boundary even while its containing function still orchestrates.
    incore_ = IsOrchestrationLike(function_->func_type_) || function_->func_type_ == FunctionType::Opaque ||
              function_->func_type_ == FunctionType::Inline ||
              function_->func_type_ == FunctionType::InCore || function_->func_type_ == FunctionType::AIV;
    // An orchestration ancestor is outside this device region. Scopes opened
    // inside it still set blocked_ through Block(); restore the outer state
    // afterward so sibling orchestration code cannot inherit device access.
    blocked_ = false;
    IRVisitor::VisitStmt_(op);
    blocked_ = previous_blocked;
    incore_ = prev;
  }
  void VisitStmt_(const RuntimeScopeStmtPtr& op) override { Block(op); }
  void VisitStmt_(const GraphScopeStmtPtr& op) override { Block(op); }
  void VisitStmt_(const CommDomainScopeStmtPtr& op) override { Block(op); }
  void VisitStmt_(const AssignStmtPtr& op) override {
    if (auto call = As<Call>(op->value_); call && IsOp(call, "reg.mem_bar")) {
      Error("reg.mem_bar is statement-only", op->span_);
    }
    if (collecting_) {
      auto type = op->var_->GetType();
      if (As<ScalarType>(type) && !loop_facts_.assigned_scalars.insert(op->var_.get()).second) {
        loop_facts_.rebound_scalars.insert(op->var_.get());
      }
      if (ContainsRegionValue(type, true)) {
        auto [it, inserted] = owners_.emplace(op->var_.get(), region_);
        if (!inserted && it->second != region_) {
          Error("Reg/local Scalar assignment escapes RegScope ownership", op->span_);
        }
      }
    }
    if (!collecting_ &&
        (ContainsRegionValue(op->var_->GetType(), false) ||
         ContainsRegionValue(op->value_->GetType(), false)) &&
        !structural_equal(op->var_->GetType(), op->value_->GetType())) {
      Error("Register assignment dtype/kind/lane mismatch", op->span_);
    }
    if (collecting_ && region_ && As<TileType>(op->var_->GetType())) {
      auto call = As<Call>(op->value_);
      if (!IsOp(call, "reg.store") && !IsOp(call, "reg.scatter") && !IsOp(call, "reg.squeeze_store_flush")) {
        Error(
            "RegScope Tile inputs must originate outside the region; only reg.store/reg.scatter return Tile",
            op->span_);
      }
    }
    // LHS is a definition, not a use. Only inspect the RHS here.
    VisitExpr(op->value_);
  }
  void VisitVarLike_(const VarPtr& op) override {
    if (collecting_) return;
    auto found = owners_.find(op.get());
    if (found != owners_.end() && found->second && found->second != region_) {
      Error("Reg/local Scalar cannot escape its RegScope", op->span_);
    }
    if (storing_container_ && found != owners_.end() && found->second && found->second == region_) {
      Error("Reg/local Scalar cannot escape through an external container", op->span_);
    }
    if (ContainsRegionValue(op->GetType(), false) &&
        (found == owners_.end() || !region_ || found->second != region_)) {
      Error("Reg must be defined and used within the same RegScope", op->span_);
    }
  }
  void VisitExpr_(const TupleGetItemExprPtr& op) override {
    // Codegen resolves projections from the SSA results of an assigned pair.
    // A nested call has no assignment to emit or bind those results first.
    const auto& type = op->GetType();
    if (collecting_ && (IsVecRegType(type) || IsMaskRegType(type)) && !AsVarLike(op->tuple_)) {
      Error("Register tuple projections require a bound tuple variable; bind the paired call before indexing",
            op->span_);
    }
    IRVisitor::VisitExpr_(op);
  }
  void VisitExpr_(const CallPtr& op) override {
    if (collecting_) {
      // A non-inlined call can write a scalar Out/InOut argument before SSA.
      if (As<GlobalVar>(op->op_)) {
        for (const auto& arg : op->args_) {
          if (auto var = AsVarLike(arg); var && As<ScalarType>(var->GetType())) {
            loop_facts_.call_arguments.insert(var.get());
          }
        }
      }
      if (region_ && (IsOp(op, "reg.load") || IsOp(op, "reg.store")) && op->args_.size() > 1 &&
          !As<ConstInt>(op->args_[1])) {
        ++dynamic_accesses_;
      }
    }
    if (!collecting_ && IsOp(op, "reg.mem_bar") && op.get() != statement_barrier_) {
      Error("reg.mem_bar is statement-only", op->span_);
    }
    if (!collecting_ && op->op_->name_.rfind("reg.", 0) == 0) {
      if (!region_) Error("reg operation requires RegScope", op->span_);
      // Raw Call construction can bypass type deduction. Revalidate the actual
      // operands and compare the supplied result rather than trusting the type.
      try {
        auto inferred =
            OpRegistry::GetInstance().Create(op->op_->name_, op->args_, op->kwargs_, op->span_)->GetType();
        if (!structural_equal(inferred, op->GetType())) {
          Error("Register call result type mismatch", op->span_);
        }
      } catch (const pypto::Error& error) {
        Error(error.what(), op->span_);
      }
    }
    bool previous = storing_container_;
    if (region_ && IsOp(op, "array.update_element")) storing_container_ = true;
    IRVisitor::VisitExpr_(op);
    storing_container_ = previous;
  }
  void VisitStmt_(const EvalStmtPtr& op) override {
    if (auto call = As<Call>(op->expr_);
        call && call->op_->name_.rfind("reg.", 0) == 0 && !IsOp(call, "reg.mem_bar")) {
      Error("Register calls require AssignStmt; bare store is not allowed", op->span_);
    }
    const auto* previous = statement_barrier_;
    if (auto call = As<Call>(op->expr_); call && IsOp(call, "reg.mem_bar")) {
      statement_barrier_ = call.get();
    }
    IRVisitor::VisitStmt_(op);
    statement_barrier_ = previous;
  }
  void VisitStmt_(const IfStmtPtr& op) override {
    const auto previous = yield_region_;
    yield_region_ = region_;
    if (collecting_) {
      for (const auto& var : op->return_vars_) RecordControlFlowValue(var);
    }
    IRVisitor::VisitStmt_(op);
    yield_region_ = previous;
  }
  void VisitStmt_(const ForStmtPtr& op) override {
    const auto accesses_before = dynamic_accesses_;
    // Require is VF-local intent, including for empty loops. Check containment
    // before visiting the body: a RegScope inside a loop cannot authorize it.
    if (collecting_ && !region_ && op->hardware_loop_policy_ == HardwareLoopPolicy::Require) {
      Error("HardwareLoopPolicy.Require requires RegScope", op->span_);
    }
    if (collecting_ && op->hardware_loop_policy_ == HardwareLoopPolicy::Require &&
        !HasCanonicalHardwareLoopBounds(op)) {
      Error("HardwareLoopPolicy.Require requires constant start=0 and step=1 with INDEX dtype", op->span_);
    }
    if (collecting_ && op->hardware_loop_policy_ == HardwareLoopPolicy::Require && !op->attrs_.empty()) {
      Error("HardwareLoopPolicy.Require does not support loop attrs", op->span_);
    }
    const auto induction_type = As<ScalarType>(op->loop_var_->GetType());
    if (collecting_ && op->hardware_loop_policy_ == HardwareLoopPolicy::Require &&
        (!induction_type || induction_type->dtype_ != DataType::INDEX)) {
      Error("Hardware loop induction variable must have INDEX dtype", op->span_);
    }
    // Enforce target-independent hardware-loop limits during the existing IR
    // walk. No target profile or repeated per-loop body analysis is needed.
    const bool hardware_loop = op->hardware_loop_policy_ == HardwareLoopPolicy::Require;
    if (hardware_loop) ++hardware_loop_depth_;
    const bool previous_empty = empty_hardware_loop_;
    const auto exact_stop =
        collecting_ && !previous_empty ? arith::TryEvaluateIntConstant(op->stop_) : std::nullopt;
    const auto start = exact_stop ? arith::TryEvaluateIntConstant(op->start_) : std::nullopt;
    const auto step = start ? arith::TryEvaluateIntConstant(op->step_) : std::nullopt;
    // Empty sequential ancestors suppress hardware realization requirements
    // even when the ancestor uses Auto policy rather than Require.
    if (exact_stop && start && step &&
        ((*step > 0 && *start >= *exact_stop) || (*step < 0 && *start <= *exact_stop))) {
      empty_hardware_loop_ = true;
    }
    if (collecting_ && hardware_loop && !previous_empty) {
      if (!empty_hardware_loop_) {
        if (hardware_loop_depth_ > 4) {
          Error("HWL_DEPTH: hardware loops can nest at most four levels", op->span_);
        }
        if (exact_stop && *exact_stop > 65535) {
          Error("Hardware loop stop must not exceed 65535", op->span_);
        }
      }
    }
    const auto previous = yield_region_;
    yield_region_ = region_;
    if (collecting_) {
      owners_.emplace(op->loop_var_.get(), region_);
      for (const auto& arg : op->iter_args_) RecordControlFlowValue(arg);
      for (const auto& var : op->return_vars_) RecordControlFlowValue(var);
    }
    IRVisitor::VisitStmt_(op);
    if (collecting_ && dynamic_accesses_ != accesses_before) loop_facts_.loops_with_access.insert(op.get());
    if (hardware_loop) --hardware_loop_depth_;
    empty_hardware_loop_ = previous_empty;
    yield_region_ = previous;
  }
  void VisitStmt_(const WhileStmtPtr& op) override {
    // Check lexical containment, including while nested under if/for. The
    // two ownership walks must report this unsupported statement only once.
    if (collecting_ && region_) Error("WhileStmt is not supported inside RegScope", op->span_);
    const auto previous = yield_region_;
    yield_region_ = region_;
    if (collecting_) {
      for (const auto& arg : op->iter_args_) RecordControlFlowValue(arg);
      for (const auto& var : op->return_vars_) RecordControlFlowValue(var);
    }
    IRVisitor::VisitStmt_(op);
    yield_region_ = previous;
  }
  void VisitControlFlowBody(const ControlFlowBodyPtr& op) override {
    VisitStmt(op->stmts_);
    if (op->yield_values_.empty()) return;
    auto previous = region_;
    region_ = yield_region_;
    for (const auto& value : op->yield_values_) VisitExpr(value);
    region_ = previous;
  }
  void VisitStmt_(const BreakStmtPtr& op) override {
    if (collecting_ && hardware_loop_depth_ > 0) {
      Error("BreakStmt is not supported inside hardware_loop", op->span_);
    }
  }
  void VisitStmt_(const ContinueStmtPtr& op) override {
    if (collecting_ && hardware_loop_depth_ > 0) {
      Error("ContinueStmt is not supported inside hardware_loop", op->span_);
    }
  }
  void VisitStmt_(const ReturnStmtPtr& op) override {
    if (collecting_ && region_) {
      Error("ReturnStmt is not supported inside RegScope", op->span_);
    }
    auto previous = region_;
    region_ = nullptr;
    IRVisitor::VisitStmt_(op);
    region_ = previous;
  }

 private:
  bool ContainsRegionValue(const TypePtr& type, bool include_scalar) {
    const auto key = std::make_pair(type.get(), include_scalar);
    if (auto found = region_types_.find(key); found != region_types_.end()) {
      return found->second;
    }
    bool result = As<RegType>(type) || (include_scalar && As<ScalarType>(type));
    if (auto tuple = As<TupleType>(type); tuple && !result) {
      for (const auto& element : tuple->types_) {
        if (ContainsRegionValue(element, include_scalar)) {
          result = true;
          break;
        }
      }
    }
    // Shared tuple types must not be rescanned at every use in a large body.
    region_types_.emplace(key, result);
    return result;
  }

  void RecordControlFlowValue(const VarPtr& var) {
    if (As<ScalarType>(var->GetType()) && !loop_facts_.assigned_scalars.insert(var.get()).second) {
      loop_facts_.rebound_scalars.insert(var.get());
    }
    // Tuple aliases are only lowered within a straight-line block. SCF results
    // and carries must expose individual registers, including nested tuples.
    if (region_ && As<TupleType>(var->GetType()) && ContainsRegionValue(var->GetType(), false)) {
      Error("Register tuples cannot cross control-flow joins or loop carries; unpack the tuple first",
            var->span_);
    }
    if (ContainsRegionValue(var->GetType(), true)) owners_.emplace(var.get(), region_);
  }
  template <typename T>
  void Block(const std::shared_ptr<const T>& op) {
    bool prev = blocked_;
    if (collecting_ && region_) Error("Orchestration scopes cannot appear inside RegScope", op->span_);
    blocked_ = true;
    IRVisitor::VisitStmt_(op);
    blocked_ = prev;
  }
  void Error(const std::string& message, const Span& span) {
    diagnostics_.emplace_back(DiagnosticSeverity::Error, "RegScopeValid", 0, message, span);
  }
  FunctionPtr function_;
  std::vector<Diagnostic>& diagnostics_;
  bool final_;
  LoopAccessFacts loop_facts_;
  size_t exits_ = 0;
  size_t dynamic_accesses_ = 0;
  int hardware_loop_depth_ = 0;
  bool empty_hardware_loop_ = false;
  // Inline helpers inherit execution placement from their eventual caller.
  // The final verifier still requires AIV after all helpers are expanded.
  bool incore_ = (IsInCoreType(function_->func_type_) && function_->func_type_ != FunctionType::AIC) ||
                 function_->func_type_ == FunctionType::Inline || function_->func_type_ == FunctionType::VF;
  bool collecting_ = true;
  bool blocked_ = false;
  bool storing_container_ = false;
  const RegScopeStmt* region_ = nullptr;
  const RegScopeStmt* yield_region_ = nullptr;
  std::map<const Var*, const RegScopeStmt*> owners_;
  std::map<std::pair<const Type*, bool>, bool> region_types_;
};

// Track equivalent pure register producers without expanding their expression
// DAGs. In particular, independently synthesized full/prefix masks can become
// one operand under PTOAS CSE. Loads stay distinct because they observe memory.
class StreamValueCanonicalizer : public IRMutator {
 public:
  void Clear() {
    var_remap_.clear();
    producers_.clear();
  }

  void Record(const VarPtr& var, const ExprPtr& value) {
    if (!IsVecRegType(var->GetType()) && !IsMaskRegType(var->GetType())) return;
    if (AsVarLike(value)) {
      var_remap_[var.get()] = VisitExpr(value);
      return;
    }
    auto call = As<Call>(value);
    if (!call || IsOp(call, "reg.load") || IsOp(call, "reg.gather")) return;
    auto normalized = VisitExpr(value);
    auto& bucket = producers_[structural_hash(normalized)];
    for (const auto& [producer, representative] : bucket) {
      // Hashes only index candidates; exact equality resolves collisions.
      if (structural_equal(producer, normalized)) {
        var_remap_[var.get()] = representative;
        return;
      }
    }
    bucket.emplace_back(normalized, var);
  }

 private:
  std::map<uint64_t, std::vector<std::pair<ExprPtr, VarPtr>>> producers_;
};

// A stream token is linear state, not a reusable register value. Check its
// structured lifetime before optimizations and again at the codegen boundary.
// This walk follows SSA loop carries without enumerating loop iterations.
class SqueezeStreamChecker : public IRVisitor {
 public:
  explicit SqueezeStreamChecker(std::vector<Diagnostic>& diagnostics) : diagnostics_(diagnostics) {}

 protected:
  void VisitStmt_(const RegScopeStmtPtr& scope) override {
    class StreamFinder : public IRVisitor {
     public:
      bool found = false;
      std::vector<Span> add_spans;
      void VisitExpr_(const CallPtr& call) override {
        found |= IsOp(call, "reg.squeeze_store_init") || IsOp(call, "reg.squeeze_store_step") ||
                 IsOp(call, "reg.squeeze_store_flush");
        if (IsOp(call, "reg.add")) add_spans.push_back(call->span_);
        IRVisitor::VisitExpr_(call);
      }
    } finder;
    finder.VisitStmt(scope->body_);
    if (!finder.found) return;
    // A stream switches the entire RegScope to physical micro lowering.
    // reg.add currently has only VMI lowering, even outside the active chain.
    for (const auto& span : finder.add_spans) {
      Error("reg.add is not supported in a RegScope with squeeze-store", span);
    }
    inside_region_ = true;
    auto outer_loops = std::move(loops_);
    const auto outer_depth = depth_;
    loops_.clear();
    depth_ = 0;
    write_inputs_.clear();
    canonical_values_.Clear();
    IRVisitor::VisitStmt_(scope);
    CheckStepDependencies();
    dependencies_.clear();
    dependents_.clear();
    loop_steps_.clear();
    if (state_) Error("Squeeze-store state must be flushed before leaving RegScope", scope->span_);
    state_.reset();
    destination_.reset();
    loops_ = std::move(outer_loops);
    depth_ = outer_depth;
    inside_region_ = false;
  }
  void VisitStmt_(const AssignStmtPtr& stmt) override {
    if (!inside_region_) return;
    auto call = As<Call>(stmt->value_);
    if (IsOp(call, "reg.squeeze_store_init")) {
      // A stream opened inside a loop has no state to check on loop entry.
      // Its writes still require every enclosing loop to be sequential.
      for (const auto* loop : loops_) {
        if (loop->kind_ != ForKind::Sequential) {
          Error("Squeeze-store writes require sequential loops", stmt->span_);
          break;
        }
      }
      // Hardware has several store-unalign registers, but this lowering keeps
      // one cursor and shared AR count. That is an implementation restriction,
      // not a claim that the hardware has only one UnalignRegForStore.
      if (state_) {
        Error("Squeeze streams cannot nest or overlap in the current AR-based lowering; flush first",
              stmt->span_);
      }
      state_ = stmt->var_;
      destination_ = call->args_[0];
      init_depth_ = depth_;
      return;
    }
    if (IsOp(call, "reg.squeeze_store_step") || IsOp(call, "reg.squeeze_store_flush")) {
      if (!state_ || call->args_[0] != state_) {
        Error("Squeeze-store state must be consumed exactly once, in order", stmt->span_);
      }
      if (!destination_ || call->args_[1] != destination_) {
        Error("Squeeze-store state must use its original destination", stmt->span_);
      }
      if (IsOp(call, "reg.squeeze_store_flush")) {
        if (depth_ != init_depth_) {
          Error("A squeeze stream must close at its opening loop depth", stmt->span_);
        }
        state_.reset();
        destination_.reset();
      } else {
        if (!loops_.empty()) {
          RecordDependencies(stmt->var_.get(), call->args_[2]);
          RecordDependencies(stmt->var_.get(), call->args_[3]);
          loop_steps_.emplace_back(stmt.get(), loops_.back());
        }
        if (!write_inputs_
                 .emplace(canonical_values_.VisitExpr(call->args_[2]),
                          canonical_values_.VisitExpr(call->args_[3]))
                 .second) {
          Error(
              "PTOAS 0.77 may common stored SQZ producers; do not reuse equivalent "
              "value/mask pairs at multiple append sites",
              stmt->span_);
        }
        state_ = stmt->var_;
      }
      return;
    }
    if (IsURegType(stmt->var_->GetType())) {
      // Eliminating a zero/single-trip loop can forward its state result by
      // assignment. This is a linear rename: consume the old SSA name so any
      // subsequent use of it still fails. Public state copies are rejected by
      // the frontend, but canonical IR and its printer must preserve these
      // compiler-generated transfers.
      if (AsVarLike(stmt->value_) && stmt->value_ == state_) {
        state_ = stmt->var_;
        return;
      }
      Error("Squeeze-store state cannot be copied or constructed by another operation", stmt->span_);
    }
    if (state_ && call &&
        (IsOp(call, "reg.load") || IsOp(call, "reg.store") || IsOp(call, "reg.gather") ||
         IsOp(call, "reg.scatter"))) {
      auto target = GetRegMemoryEffect(call).target;
      auto source_type = As<TileType>(target->GetType());
      auto dst_type = As<TileType>(destination_->GetType());
      bool aliases = target == destination_;
      // Views of one allocation share a root even when their variable names
      // differ. Pending partial blocks must not be observed through an alias.
      if (source_type->memref_ && dst_type->memref_) {
        aliases |= (*source_type->memref_)->base_ == (*dst_type->memref_)->base_;
      }
      if (aliases) {
        Error("Flush the squeeze stream before accessing its destination or an alias", stmt->span_);
      }
    }
    RecordDependencies(stmt->var_.get(), stmt->value_);
    canonical_values_.Record(stmt->var_, stmt->value_);
  }
  void VisitStmt_(const ForStmtPtr& loop) override {
    if (!inside_region_) {
      VisitControlFlowBody(loop->body_);
      return;
    }
    if (loops_.size() == 4) {
      Error("Squeeze-store loops can nest at most four levels", loop->span_);
      return;
    }
    auto outer = state_;
    size_t carry = loop->iter_args_.size();
    const auto yield = loop->body_;
    const bool empty = transform_utils::EvalConstTripCount(loop) == 0;
    for (size_t i = 0; i < loop->iter_args_.size(); ++i) {
      const auto& arg = loop->iter_args_[i];
      if (!IsURegType(arg->GetType())) {
        RecordDependencies(arg.get(), arg->initValue_);
        if (i < loop->return_vars_.size()) {
          const auto* result = loop->return_vars_[i].get();
          // A result has the carry's incoming and yielded dependencies. An
          // empty loop forwards only the initializer.
          if (empty) {
            RecordDependencies(result, arg->initValue_);
          } else {
            dependents_[arg.get()].push_back({result, loop.get()});
          }
        }
        continue;
      }
      if (carry != loop->iter_args_.size() || !outer || arg->initValue_ != outer) {
        Error("Squeeze-store loop carry must continue the active stream", loop->span_);
      }
      carry = i;
      state_ = arg;
    }
    if (state_ && loop->kind_ != ForKind::Sequential) {
      Error("Squeeze-store writes require sequential loops", loop->span_);
    }
    loops_.push_back(loop.get());
    dependencies_[loop->loop_var_.get()] = {loop.get()};
    // A carry receives its initializer on entry and its yielded value on the
    // backedge. Record both edges even when the yield refers to a later definition.
    if (yield) {
      for (size_t i = 0; i < loop->iter_args_.size() && i < yield->yield_values_.size(); ++i) {
        const auto& arg = loop->iter_args_[i];
        if (IsURegType(arg->GetType())) continue;
        RecordDependencies(arg.get(), yield->yield_values_[i]);
      }
    }
    ++depth_;
    VisitControlFlowBody(loop->body_);
    --depth_;
    loops_.pop_back();
    if (carry != loop->iter_args_.size()) {
      if (!yield || carry >= yield->yield_values_.size() || yield->yield_values_[carry] != state_) {
        Error("Squeeze-store loop must yield its final state", loop->span_);
      }
      state_ = loop->return_vars_[carry];
    } else if (!outer && state_) {
      Error("Squeeze-store state cannot escape its opening loop", loop->span_);
    }
  }
  void VisitStmt_(const IfStmtPtr& stmt) override {
    if (state_) {
      Error("Use lane masks instead of conditionals while squeeze-store state is active", stmt->span_);
    }
    IRVisitor::VisitStmt_(stmt);
  }
  void VisitStmt_(const WhileStmtPtr& stmt) override {
    if (state_) Error("Squeeze-store state currently supports sequential for loops", stmt->span_);
    IRVisitor::VisitStmt_(stmt);
  }
  void VisitStmt_(const BreakStmtPtr& stmt) override {
    if (state_) {
      Error("Flush squeeze-store state before break; early loop exits are unsupported", stmt->span_);
    }
  }
  void VisitStmt_(const ContinueStmtPtr& stmt) override {
    if (state_) {
      Error("Flush squeeze-store state before continue; early loop exits are unsupported", stmt->span_);
    }
  }
  void VisitVarLike_(const VarPtr& var) override {
    if (dependent_) dependents_[var.get()].push_back({dependent_});
  }
  // The initializer is already recorded where it is evaluated, outside the loop.
  void VisitExpr_(const IterArgPtr& arg) override { VisitVarLike_(arg); }

  void VisitExpr_(const CallPtr& call) override {
    if (!inside_region_) return;
    if (dependent_ && (IsOp(call, "reg.load") || IsOp(call, "reg.gather"))) {
      dependencies_[dependent_].insert(loops_.begin(), loops_.end());
    }
    for (const auto& arg : call->args_) {
      if (IsURegType(arg->GetType())) {
        Error("Squeeze-store state is only valid in its stream lifecycle operations", call->span_);
      }
    }
    IRVisitor::VisitExpr_(call);
  }

 private:
  struct DependencyUse {
    const Var* var;
    // Leaving a loop drops its label and preserves enclosing-loop dependencies.
    const ForStmt* exited_loop = nullptr;
  };

  void RecordDependencies(const Var* dependent, const ExprPtr& expr) {
    dependent_ = dependent;
    VisitExpr(expr);
    dependent_ = nullptr;
  }

  void CheckStepDependencies() {
    if (loop_steps_.empty()) return;
    // Propagate loop-local loads and induction variables through SSA uses and
    // carry backedges. Each (value, loop) enters the worklist once. Every value
    // has at most four enclosing VF loops, keeping the walk O(N log N).
    std::vector<std::pair<const Var*, const ForStmt*>> pending;
    for (const auto& [var, loops] : dependencies_) {
      for (const auto* loop : loops) pending.emplace_back(var, loop);
    }
    while (!pending.empty()) {
      const auto [var, loop] = pending.back();
      pending.pop_back();
      auto users = dependents_.find(var);
      if (users == dependents_.end()) continue;
      for (const auto& user : users->second) {
        if (user.exited_loop == loop) continue;
        if (dependencies_[user.var].insert(loop).second) pending.emplace_back(user.var, loop);
      }
    }
    // PTOAS 0.77 treats stored VSQZ as pure even though it pushes SQZN.
    // Hoisting it can leave VSTUR without one count per iteration.
    for (const auto& [step, loop] : loop_steps_) {
      if (!dependencies_[step->var_.get()].count(loop)) {
        Error(
            "PTOAS 0.77 cannot safely stream loop-invariant value and mask; "
            "load or derive an input inside the current loop",
            step->span_);
      }
    }
  }
  void Error(const std::string& message, const Span& span) {
    diagnostics_.emplace_back(DiagnosticSeverity::Error, "RegScopeValid", 0, message, span);
  }
  std::vector<Diagnostic>& diagnostics_;
  std::vector<const ForStmt*> loops_;
  const Var* dependent_ = nullptr;
  std::map<const Var*, std::set<const ForStmt*>> dependencies_;
  std::map<const Var*, std::vector<DependencyUse>> dependents_;
  std::vector<std::pair<const AssignStmt*, const ForStmt*>> loop_steps_;
  std::set<std::pair<ExprPtr, ExprPtr>> write_inputs_;
  StreamValueCanonicalizer canonical_values_;
  bool inside_region_ = false;
  ExprPtr state_;
  ExprPtr destination_;
  int depth_ = 0;
  int init_depth_ = 0;
};
}  // namespace

void VerifyRegScopes(const FunctionPtr& function, std::vector<Diagnostic>& diagnostics,
                     bool final_placement) {
  if (function && function->body_) {
    RegionChecker(function, diagnostics, final_placement).Run();
    // Type/arity diagnostics above take precedence over lifecycle validation.
    if (diagnostics.empty()) SqueezeStreamChecker(diagnostics).VisitStmt(function->body_);
  }
}
void CheckRegScopes(const FunctionPtr& function) {
  std::vector<Diagnostic> diagnostics;
  VerifyRegScopes(function, diagnostics);
  if (!diagnostics.empty()) {
    CHECK_SPAN(false, diagnostics.front().span) << diagnostics.front().message;
  }
}
class RegScopePropertyVerifier : public PropertyVerifier {
 public:
  [[nodiscard]] std::string GetName() const override { return "RegScopeValid"; }
  void Verify(const ProgramPtr& program, std::vector<Diagnostic>& diagnostics) override {
    if (!program) return;
    for (const auto& [gv, function] : program->functions_) VerifyRegScopes(function, diagnostics);
  }
};
PropertyVerifierPtr CreateRegScopePropertyVerifier() { return std::make_shared<RegScopePropertyVerifier>(); }
}  // namespace pypto::ir
