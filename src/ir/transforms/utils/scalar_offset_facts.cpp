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

#include "pypto/ir/transforms/utils/scalar_offset_facts.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/arith/analyzer.h"
#include "pypto/ir/arith/const_fold.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/spmd_launch_utils.h"
#include "pypto/ir/type.h"

namespace pypto::ir::scalar_offset_facts {

namespace {

bool CanPreserveScalarFacts(const ExprPtr& source, DataType target_dtype) {
  if (!source || !target_dtype.IsInt()) return false;
  auto source_type = As<ScalarType>(source->GetType());
  if (!source_type || !source_type->dtype_.IsInt()) return false;
  const auto src_dtype = source_type->dtype_;
  if (auto c = As<ConstInt>(source)) {
    return arith::detail::ConstIntFitsDtype(c->value_, src_dtype) &&
           arith::detail::ConstIntFitsDtype(c->value_, target_dtype);
  }
  if (src_dtype.IsSignedInt() == target_dtype.IsSignedInt()) {
    return src_dtype.GetBit() <= target_dtype.GetBit();
  }
  return src_dtype.IsUnsignedInt() && src_dtype.GetBit() < target_dtype.GetBit();
}

}  // namespace

class ScalarOffsetFactStore::Collector : public IRVisitor {
 public:
  Collector(ScalarOffsetFactStore& store, const ProgramPtr& program) : store_(store), program_(program) {
    using Seed = std::pair<ConstIntPtr, FunctionPtr>;
    std::vector<Seed> literals;
    std::unordered_map<const Function*, std::vector<FunctionPtr>> callees;
    auto propagate = [&](const FunctionPtr& root, auto accept) {
      std::vector<FunctionPtr> pending{root};
      while (!pending.empty()) {
        auto fn = std::move(pending.back());
        pending.pop_back();
        if (!fn || !accept(fn.get())) continue;
        auto [it, inserted] = callees.try_emplace(fn.get());
        if (inserted) it->second = DirectCallees(fn, program);
        pending.insert(pending.end(), it->second.begin(), it->second.end());
      }
    };

    // Each distinct symbolic endpoint costs at least one proof step. Once a
    // function exceeds the budget, its descendants already have enough
    // endpoints to exhaust any proof too. Keep one extra as the witness.
    std::unordered_map<const Function*, std::unordered_set<const Expr*>> symbolic;
    ForEachSpmdLaunch(program, [&](const SpmdLaunchSite& site) {
      auto literal = As<ConstInt>(site.core_num);
      for (const auto& kernel : site.kernels) {
        if (literal && arith::detail::ConstIntFitsDtype(literal->value_, literal->dtype())) {
          literals.emplace_back(literal, kernel);
          continue;
        }
        propagate(kernel, [&](const Function* fn) {
          auto& seen = symbolic[fn];
          if (seen.size() > kScalarOffsetProofStepBudget || !seen.insert(site.core_num.get()).second) {
            return false;
          }
          launch_counts_[fn].push_back(site.core_num);
          return true;
        });
      }
    });

    // The extrema suffice for both numeric upper bounds and agreement with
    // a symbolic endpoint. Process seeds in priority order so each sweep
    // settles every reachable function and scans its outgoing edges once.
    std::sort(literals.begin(), literals.end(),
              [](const Seed& a, const Seed& b) { return a.first->value_ < b.first->value_; });
    auto record_extreme = [&](auto first, const auto& last) {
      std::unordered_set<const Function*> settled;
      for (; first != last; ++first) {
        const auto& width = first->first;
        propagate(first->second, [&](const Function* fn) {
          if (!settled.insert(fn).second) return false;
          auto& counts = launch_counts_[fn];
          auto previous = counts.empty() ? nullptr : As<ConstInt>(counts.back());
          if (!previous || previous->value_ != width->value_ ||
              !arith::detail::ConstIntFitsDtype(previous->value_, previous->dtype())) {
            counts.push_back(width);
          }
          return true;
        });
      }
    };
    record_extreme(literals.begin(), literals.end());
    record_extreme(literals.rbegin(), literals.rend());
  }

 private:
  // Before SSA, one Var can have several bindings. Discard every fact for it
  // on the second binding and never let a later binding restore a fact.
  bool RecordBinding(const VarPtr& var) {
    if (seen_bindings_.insert(var).second) return true;
    store_.definitions_.erase(var);
    store_.non_negative_vars_.erase(var);
    store_.loop_bindings_.erase(var);
    store_.block_counts_.erase(var);
    store_.unknown_params_.insert(var);
    return false;
  }

  void RecordScalarBindings(const std::vector<VarPtr>& vars) {
    for (const auto& var : vars) {
      if (var && As<ScalarType>(var->GetType())) RecordBinding(var);
    }
  }

  void VisitFunction(const FunctionPtr& func) override {
    current_function_ = func.get();
    RecordScalarBindings(func->params_);
    IRVisitor::VisitFunction(func);
    current_function_ = nullptr;
  }

  void VisitStmt_(const AssignStmtPtr& op) override {
    auto var_type = op->var_ ? As<ScalarType>(op->var_->GetType()) : nullptr;
    if (var_type && RecordBinding(op->var_) && CanPreserveScalarFacts(op->value_, var_type->dtype_)) {
      store_.definitions_[op->var_] = op->value_;
      auto call = As<Call>(op->value_);
      if (call && (IsOp(call, "tile.get_block_idx") || IsOp(call, "tile.get_block_num") ||
                   IsOp(call, "tensor.get_block_idx") || IsOp(call, "tensor.get_block_num"))) {
        store_.non_negative_vars_.insert(op->var_);
        if (IsOp(call, "tile.get_block_idx") || IsOp(call, "tensor.get_block_idx")) {
          auto launch = launch_counts_.find(current_function_);
          if (launch != launch_counts_.end()) store_.block_counts_[op->var_] = launch->second;
        }
      }
    }
    IRVisitor::VisitStmt_(op);
  }

  // Control-flow results bind fresh values even when pre-SSA IR reuses a Var.
  void VisitStmt_(const IfStmtPtr& op) override {
    RecordScalarBindings(op->return_vars_);
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const ForStmtPtr& op) override {
    if (op->loop_var_ && RecordBinding(op->loop_var_) && op->start_ && op->stop_ && op->step_) {
      store_.loop_bindings_[op->loop_var_] = {op->start_, op->stop_, op->step_};
    }
    RecordScalarBindings(op->return_vars_);
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const WhileStmtPtr& op) override {
    RecordScalarBindings(op->return_vars_);
    IRVisitor::VisitStmt_(op);
  }

  void VisitExpr_(const CallPtr& op) override {
    RecordCall(op->op_, op->args_, false);
    IRVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const SubmitPtr& op) override {
    RecordCall(op->op_, op->args_, true);
    IRVisitor::VisitExpr_(op);
  }

  void RecordSource(const VarPtr& param, const ExprPtr& source) {
    auto param_type = param ? As<ScalarType>(param->GetType()) : nullptr;
    if (!param_type) return;
    if (!CanPreserveScalarFacts(source, param_type->dtype_)) {
      store_.unknown_params_.insert(param);
    } else if (seen_sources_[param].insert(source.get()).second) {
      store_.parameter_sources_[param].push_back(source);
    }
  }

  struct CalleeSources {
    FunctionPtr function;
    size_t ctx_count = 0;
    size_t shortest_prefix = 0;
    bool malformed = false;
  };

  void RecordCall(const OpPtr& op, const std::vector<ExprPtr>& args, bool is_submit) {
    auto global = As<GlobalVar>(op);
    if (!global) return;
    auto [it, inserted] = callees_.try_emplace(global->name_);
    auto& callee = it->second;
    if (inserted) {
      callee.function = program_->GetFunction(global->name_);
      if (callee.function) {
        const auto& params = callee.function->params_;
        for (auto p = params.rbegin(); p != params.rend() && *p && IsA<CommCtxType>((*p)->GetType()); ++p) {
          ++callee.ctx_count;
        }
        callee.shortest_prefix = params.size() - callee.ctx_count;
      }
    }
    if (!callee.function || callee.malformed) return;
    const auto& params = callee.function->params_;
    if (args.size() > params.size() || (!is_submit && args.size() != params.size()) ||
        args.size() < callee.ctx_count) {
      for (const auto& param : params) RecordSource(param, nullptr);
      callee.malformed = true;
      return;
    }

    // A Submit may omit runtime-allocated outputs just before its CommCtx suffix.
    // Across all sites, visit each omitted parameter at most once, even for
    // repeated launches with a large output gap. For Call the gap is zero.
    const size_t prefix = args.size() - callee.ctx_count;
    const size_t gap = params.size() - args.size();
    for (size_t i = prefix; i < callee.shortest_prefix; ++i) RecordSource(params[i], nullptr);
    callee.shortest_prefix = std::min(callee.shortest_prefix, prefix);
    for (size_t i = 0; i < prefix; ++i) RecordSource(params[i], args[i]);
    for (size_t i = prefix; i < args.size(); ++i) RecordSource(params[i + gap], args[i]);
  }

  const Function* current_function_ = nullptr;
  std::unordered_map<const Function*, std::vector<ExprPtr>> launch_counts_;
  ScalarOffsetFactStore& store_;
  const ProgramPtr& program_;
  std::unordered_map<std::string, CalleeSources> callees_;
  std::unordered_set<VarPtr> seen_bindings_;
  std::unordered_map<VarPtr, std::unordered_set<const Expr*>> seen_sources_;
};

ScalarOffsetFactStore::ScalarOffsetFactStore(const ProgramPtr& program) {
  if (program) Collector(*this, program).VisitProgram(program);
}

ScalarOffsetFacts ScalarOffsetFactStore::Facts() const {
  ScalarOffsetFacts facts;
  facts.definition = [this](const VarPtr& var) -> ExprPtr {
    auto it = definitions_.find(var);
    return it == definitions_.end() ? nullptr : it->second;
  };
  facts.loop_range = [this](const VarPtr& var) {
    auto it = loop_bindings_.find(var);
    return it == loop_bindings_.end() ? LoopRange{} : it->second;
  };
  facts.block_counts = [this](const VarPtr& var) -> const std::vector<ExprPtr>* {
    auto it = block_counts_.find(var);
    return it == block_counts_.end() ? nullptr : &it->second;
  };
  facts.is_non_negative = [this](const VarPtr& var) { return non_negative_vars_.count(var) != 0; };
  facts.parameter_sources = [this](const VarPtr& var) -> const std::vector<ExprPtr>* {
    auto it = parameter_sources_.find(var);
    return it == parameter_sources_.end() || unknown_params_.count(var) ? nullptr : &it->second;
  };
  return facts;
}

namespace {

bool IsPowerOfTwo(int64_t value) { return value > 0 && (value & (value - 1)) == 0; }

bool IsPositiveDivisor(const ConstIntPtr& divisor, const ExprPtr& expr) {
  return divisor && divisor->value_ > 0 &&
         arith::detail::ConstIntFitsDtype(divisor->value_, divisor->dtype()) &&
         arith::detail::ConstIntFitsDtype(divisor->value_, GetScalarDtype(expr));
}

std::optional<int64_t> LiteralValue(const ExprPtr& expr) {
  auto c = As<ConstInt>(expr);
  if (c && arith::detail::ConstIntFitsDtype(c->value_, c->dtype())) return c->value_;
  return std::nullopt;
}

bool AllowsIndexWidthNoWrapAssumption(DataType dtype) {
  return (dtype.IsSignedInt() && dtype.GetBit() >= 32) || (dtype.IsUnsignedInt() && dtype.GetBit() < 64);
}

// A proof owns its recursion stack and shares one node budget across all
// branches, including diamond-shaped definition chains and multiple callers.
class OffsetProof {
 public:
  OffsetProof(const ScalarOffsetFacts& facts, int* budget) : facts_(facts), budget_(*budget) {}

  bool MultipleOf(const ExprPtr& expr, int64_t divisor) {
    if (!expr || --budget_ < 0) return false;
    if (auto c = As<ConstInt>(expr)) return c->value_ % divisor == 0;
    auto prove = [&](const ExprPtr& e) { return MultipleOf(e, divisor); };
    // Exact Var deliberately excludes loop-carried IterArgs, whose incoming
    // value says nothing about later iterations.
    if (auto var = As<Var>(expr)) return ProveBinding(var, true, prove);
    auto bin = As<BinaryExpr>(expr);
    if (!bin) return false;
    switch (bin->GetKind()) {
      case ObjectKind::Mul: {
        auto aligned_literal = [divisor](const ExprPtr& operand) {
          auto c = As<ConstInt>(operand);
          return c && c->value_ % divisor == 0;
        };
        return aligned_literal(bin->left_) || aligned_literal(bin->right_) || prove(bin->left_) ||
               prove(bin->right_);
      }
      case ObjectKind::Add:
      case ObjectKind::Sub:
      case ObjectKind::Min:
      case ObjectKind::Max:
        return prove(bin->left_) && prove(bin->right_);
      case ObjectKind::FloorDiv: {
        auto denom = As<ConstInt>(bin->right_);
        int64_t combined;
        return IsPositiveDivisor(denom, bin) && IsPowerOfTwo(denom->value_) &&
               !__builtin_mul_overflow(denom->value_, divisor, &combined) && MultipleOf(bin->left_, combined);
      }
      default:
        return false;
    }
  }

  bool NonNegative(const ExprPtr& expr) {
    if (!expr || --budget_ < 0) return false;
    if (auto value = LiteralValue(expr)) return *value >= 0;
    if (auto var = As<Var>(expr)) {
      return (facts_.is_non_negative && facts_.is_non_negative(var)) ||
             ProveBinding(var, AllowsIndexWidthNoWrapAssumption(GetScalarDtype(var)),
                          [this](const ExprPtr& e) { return NonNegative(e); });
    }
    auto bin = As<BinaryExpr>(expr);
    if (!bin) return false;
    switch (bin->GetKind()) {
      case ObjectKind::Add:
      case ObjectKind::Mul: {
        if (!NonNegative(bin->left_) || !NonNegative(bin->right_)) return false;
        // Guarded strides and loop indices assume non-wrapping signed index arithmetic (32 bits or wider).
        if (AllowsIndexWidthNoWrapAssumption(GetScalarDtype(bin))) return true;
        return ArithmeticUpperBound(bin).has_value();
      }
      case ObjectKind::Min:
        return NonNegative(bin->left_) && NonNegative(bin->right_);
      case ObjectKind::Max:
        // An unsigned maximum can select a high-bit operand that becomes a negative index.
        if (GetScalarDtype(bin) == DataType::UINT64) {
          return NonNegative(bin->left_) && NonNegative(bin->right_);
        }
        return LiteralValue(bin->left_).value_or(-1) >= 0 || LiteralValue(bin->right_).value_or(-1) >= 0 ||
               NonNegative(bin->left_) || NonNegative(bin->right_);
      case ObjectKind::FloorDiv:
        return IsPositiveDivisor(As<ConstInt>(bin->right_), bin) && NonNegative(bin->left_);
      case ObjectKind::FloorMod:
        return IsPositiveDivisor(As<ConstInt>(bin->right_), bin) &&
               (facts_.allow_unproven_floor_mod_dividend || NonNegative(bin->left_));
      default:
        // In particular a difference of non-negative operands can be negative.
        return false;
    }
  }

  bool Positive(const ExprPtr& expr) {
    if (!expr || --budget_ < 0) return false;
    if (auto value = LiteralValue(expr)) return *value > 0;
    if (auto var = As<Var>(expr)) {
      return ProveBinding(var, AllowsIndexWidthNoWrapAssumption(GetScalarDtype(var)),
                          [this](const ExprPtr& source) { return Positive(source); });
    }
    auto bin = As<BinaryExpr>(expr);
    if (!bin) return false;
    const auto& lhs = bin->left_;
    const auto& rhs = bin->right_;
    switch (bin->GetKind()) {
      case ObjectKind::Min:
        return Positive(lhs) && Positive(rhs);
      case ObjectKind::Max:
        return (GetScalarDtype(bin) != DataType::UINT64 || NonNegative(bin)) &&
               (Positive(lhs) || Positive(rhs));
      case ObjectKind::Mul:
        return Positive(lhs) && Positive(rhs) && ArithmeticUpperBound(bin).has_value();
      case ObjectKind::Add:
        return NonNegative(lhs) && NonNegative(rhs) && (Positive(lhs) || Positive(rhs)) &&
               ArithmeticUpperBound(bin).has_value();
      default:
        return false;
    }
  }

  bool AtMost(const ExprPtr& expr, int64_t limit) {
    const auto upper = TryUpperBound(expr);
    return upper && *upper <= limit;
  }

  bool WindowWithin(const ExprPtr& offset, const ExprPtr& extent, const ExprPtr& parent) {
    if (!NonNegative(offset) || !NonNegative(extent)) return false;
    if (auto limit = LiteralValue(parent)) {
      auto width = TryUpperBound(extent);
      if (!width || *width < 0 || *width > *limit) return false;
      return AtMost(offset, *limit - *width);
    }
    // A symbolic batch extent can still bound one panel when the loop or
    // launch uses that same extent as its exclusive endpoint.
    return LiteralValue(extent) == 1 && LessThan(offset, parent);
  }

 private:
  bool SameBound(const ExprPtr& expr, const ExprPtr& limit) {
    if (!expr || !limit || --budget_ < 0) return false;
    if (AreExprsEqual(expr, limit)) return true;
    if (auto var = As<Var>(expr); var && facts_.definition) {
      if (auto def = facts_.definition(var)) return SameBound(def, limit);
    }
    arith::Analyzer analyzer;
    return analyzer.CanProveEqual(expr, limit);
  }

  bool LessThan(const ExprPtr& expr, const ExprPtr& limit) {
    if (!expr || !limit || --budget_ < 0) return false;
    if (auto bound = LiteralValue(limit)) {
      return *bound > std::numeric_limits<int64_t>::min() && AtMost(expr, *bound - 1);
    }
    if (auto var = As<Var>(expr)) {
      if (facts_.loop_range) {
        auto range = facts_.loop_range(var);
        if (range.stop && Positive(range.step) && SameBound(range.stop, limit)) return true;
      }
      if (facts_.block_counts) {
        auto counts = facts_.block_counts(var);
        if (counts && !counts->empty() &&
            std::all_of(counts->begin(), counts->end(),
                        [&](const ExprPtr& count) { return SameBound(count, limit); })) {
          return true;
        }
      }
      return ProveBinding(var, false, [&](const ExprPtr& source) { return LessThan(source, limit); });
    }
    return false;
  }

  // For a positive step, stop is exclusive. Tighten constant strided ranges
  // to their final reachable index so a full last tile is still provable.
  std::optional<int64_t> LoopUpperBound(const VarPtr& var) {
    if (!facts_.loop_range) return std::nullopt;
    auto range = facts_.loop_range(var);
    if (!range.stop || !Positive(range.step)) return std::nullopt;
    auto stop = TryUpperBound(range.stop);
    if (!stop || *stop == std::numeric_limits<int64_t>::min()) return std::nullopt;
    int64_t last = *stop - 1;
    auto start = LiteralValue(range.start);
    auto step = LiteralValue(range.step);
    int64_t distance;
    if (start && step && *step > 0 && !__builtin_sub_overflow(last, *start, &distance) && distance >= 0) {
      last -= distance % *step;
    }
    return last;
  }

  std::optional<int64_t> BlockUpperBound(const VarPtr& var) {
    auto counts = facts_.block_counts ? facts_.block_counts(var) : nullptr;
    if (!counts || counts->empty()) return std::nullopt;
    int64_t maximum = 0;
    for (const auto& count : *counts) {
      auto bound = TryUpperBound(count);
      if (!bound || *bound <= 0) return std::nullopt;
      maximum = std::max(maximum, *bound - 1);
    }
    return maximum;
  }

  // The caller has already established that both operands are non-negative.
  std::optional<int64_t> ArithmeticUpperBound(const BinaryExprPtr& bin) {
    auto left = TryUpperBound(bin->left_);
    if (!left || *left < 0) return std::nullopt;
    auto right = TryUpperBound(bin->right_);
    if (!right || *right < 0) return std::nullopt;
    int64_t result;
    if (bin->GetKind() == ObjectKind::Add) {
      if (arith::AddWouldOverflow(*left, *right)) return std::nullopt;
      result = *left + *right;
    } else {
      if (arith::MulWouldOverflow(*left, *right)) return std::nullopt;
      result = *left * *right;
    }
    if (arith::detail::ConstIntFitsDtype(result, GetScalarDtype(bin))) return result;
    return std::nullopt;
  }

  std::optional<int64_t> TryUpperBound(const ExprPtr& expr) {
    if (!expr || --budget_ < 0) return std::nullopt;
    if (auto value = LiteralValue(expr)) return value;
    if (auto var = As<Var>(expr)) {
      if (auto bound = LoopUpperBound(var)) return bound;
      if (auto bound = BlockUpperBound(var)) return bound;
      std::optional<int64_t> maximum;
      const bool bounded = ProveBinding(var, false, [&](const ExprPtr& source) {
        auto bound = TryUpperBound(source);
        if (!bound) return false;
        if (!maximum || *maximum < *bound) maximum = bound;
        return true;
      });
      return bounded ? maximum : std::nullopt;
    }
    auto bin = As<BinaryExpr>(expr);
    if (!bin) return std::nullopt;
    switch (bin->GetKind()) {
      case ObjectKind::Min: {
        auto left = LiteralValue(bin->left_);
        auto right = LiteralValue(bin->right_);
        if (left && right) return std::min(*left, *right);
        if (left || right) {
          // A literal already bounds the minimum. Spend at most half the remaining
          // budget refining it so a costly sibling cannot starve the enclosing proof.
          const int reserve = budget_ - budget_ / 2;
          budget_ -= reserve;
          auto other = TryUpperBound(left ? bin->right_ : bin->left_);
          budget_ = reserve + std::max(0, budget_);
          const int64_t literal = left ? *left : *right;
          return other ? std::min(literal, *other) : literal;
        }
        left = TryUpperBound(bin->left_);
        right = TryUpperBound(bin->right_);
        if (left && right) return std::min(*left, *right);
        return left ? left : right;
      }
      case ObjectKind::Max: {
        auto left = TryUpperBound(bin->left_);
        if (!left) return std::nullopt;
        if (auto right = TryUpperBound(bin->right_)) return std::max(*left, *right);
        return std::nullopt;
      }
      case ObjectKind::FloorMod:
      case ObjectKind::FloorDiv: {
        auto denom = As<ConstInt>(bin->right_);
        if (!IsPositiveDivisor(denom, bin)) return std::nullopt;
        if (bin->GetKind() == ObjectKind::FloorMod) return denom->value_ - 1;
        auto left = TryUpperBound(bin->left_);
        if (left && *left >= 0) return *left / denom->value_;
        return std::nullopt;
      }
      case ObjectKind::Add:
      case ObjectKind::Mul:
        if (NonNegative(bin->left_) && NonNegative(bin->right_)) return ArithmeticUpperBound(bin);
        return std::nullopt;
      default:
        return std::nullopt;
    }
  }

  template <typename Predicate>
  bool ProveBinding(const VarPtr& var, bool allow_loop_range, Predicate prove) {
    if (allow_loop_range && facts_.loop_range) {
      auto range = facts_.loop_range(var);
      if (range.start && range.step && prove(range.start) && prove(range.step)) return true;
    }
    if (facts_.definition) {
      if (auto def = facts_.definition(var)) return prove(def);
    }
    auto sources = facts_.parameter_sources ? facts_.parameter_sources(var) : nullptr;
    if (!sources || sources->empty() || !active_params_.insert(var.get()).second) return false;
    const bool proven = std::all_of(sources->begin(), sources->end(), prove);
    active_params_.erase(var.get());
    return proven;
  }

  const ScalarOffsetFacts& facts_;
  int& budget_;
  std::unordered_set<const Var*> active_params_;
};

}  // namespace

bool IsProvableMultipleOf(const ExprPtr& expr, int64_t divisor, const ScalarOffsetFacts& facts, int* budget) {
  INTERNAL_CHECK(budget != nullptr) << "Internal error: offset alignment proof requires a step budget";
  INTERNAL_CHECK(IsPowerOfTwo(divisor))
      << "Internal error: offset alignment requires a power-of-two divisor, got " << divisor;
  return OffsetProof(facts, budget).MultipleOf(expr, divisor);
}

bool IsProvableAtMost(const ExprPtr& expr, int64_t limit, const ScalarOffsetFacts& facts, int* budget) {
  INTERNAL_CHECK(budget != nullptr) << "Internal error: offset upper bound proof requires a step budget";
  return OffsetProof(facts, budget).AtMost(expr, limit);
}

bool IsProvableWindowWithin(const ExprPtr& offset, const ExprPtr& extent, const ExprPtr& parent,
                            const ScalarOffsetFacts& facts) {
  int budget = kScalarOffsetProofStepBudget;
  return OffsetProof(facts, &budget).WindowWithin(offset, extent, parent);
}

bool IsProvablePositive(const ExprPtr& expr, const ScalarOffsetFacts& facts, int* budget) {
  INTERNAL_CHECK(budget != nullptr) << "Internal error: positive extent proof requires a step budget";
  return OffsetProof(facts, budget).Positive(expr);
}

bool IsProvableNonNegative(const ExprPtr& expr, const ScalarOffsetFacts& facts, int* budget) {
  INTERNAL_CHECK(budget != nullptr) << "Internal error: offset sign proof requires a step budget";
  return OffsetProof(facts, budget).NonNegative(expr);
}

}  // namespace pypto::ir::scalar_offset_facts
