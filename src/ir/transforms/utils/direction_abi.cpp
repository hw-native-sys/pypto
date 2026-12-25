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

#include "src/ir/transforms/utils/direction_abi.h"

#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"
#include "pypto/ir/transforms/utils/wrapper_call_utils.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/utils/writeback_rewriter.h"

namespace pypto {
namespace ir {
namespace {

struct Layout {
  std::vector<size_t> order;  // new parameter -> old argument
  std::vector<size_t> inverse;
  std::vector<size_t> writable;         // new result -> old argument
  std::vector<bool> explicit_elements;  // Proven parameter writebacks in logical order.
  // Logical result -> reordered argument for a returned read-only input.
  std::vector<std::pair<size_t, size_t>> forwarded_inputs;
  std::optional<std::vector<int>> slots;  // old data result -> new result (absent if unchanged)
};
using Layouts = std::unordered_map<std::string, Layout>;

std::vector<size_t> IdentityOrder(const FunctionPtr& func) {
  std::vector<size_t> order(func->params_.size());
  std::iota(order.begin(), order.end(), 0);
  return order;
}

std::vector<size_t> TensorOrder(const FunctionPtr& func, const std::vector<size_t>& initial,
                                bool include_scalars = false) {
  auto order = initial;
  size_t next = 0;
  for (auto direction : {ParamDirection::In, ParamDirection::InOut, ParamDirection::Out}) {
    for (auto i : initial) {
      if (func->param_directions_[i] != direction) continue;
      if (!include_scalars) {
        if (!AsTensorTypeLike(func->params_[i]->GetType())) continue;
        while (!AsTensorTypeLike(func->params_[next]->GetType())) ++next;
      }
      order[next++] = i;
    }
  }
  return order;
}

std::vector<TypePtr> FlatTypes(const TypePtr& type) {
  if (auto tuple = As<TupleType>(type)) return tuple->types_;
  return {type};
}

// Trace against one unmodified snapshot. A promoted parameter can already
// carry a returned value, and identical tensor types cannot disambiguate it.
Layout Plan(const ProgramPtr& program, const FunctionPtr& func, const FunctionPtr& before,
            std::vector<size_t> order, std::optional<size_t> retained_count = std::nullopt,
            bool materialized = false) {
  Layout layout;
  layout.order = std::move(order);
  layout.inverse.resize(layout.order.size());
  std::vector<int> by_param(layout.order.size(), -1);
  for (size_t i = 0; i < layout.order.size(); ++i) {
    const size_t index = layout.order[i];
    layout.inverse[index] = i;
    if (func->param_directions_[index] != ParamDirection::In &&
        AsTensorTypeLike(func->params_[index]->GetType())) {
      by_param[index] = static_cast<int>(layout.writable.size());
      layout.writable.push_back(index);
    }
  }
  if (func->return_types_.empty()) return layout;
  const auto types =
      func->return_types_.size() == 1 ? FlatTypes(func->return_types_.front()) : func->return_types_;
  if (layout.writable.empty()) return layout;
  std::vector<size_t> declared;
  for (size_t i = 0; i < retained_count.value_or(before->params_.size()); ++i) {
    if (before->param_directions_[i] != ParamDirection::In &&
        AsTensorTypeLike(before->params_[i]->GetType())) {
      declared.push_back(i);
    }
  }
  // Tensor lowering can add output buffers or discover writes in an
  // unannotated kernel. Its old logical returns need not enumerate the
  // writable parameters. Only recover them with complete storage proofs.
  if (declared.size() != types.size()) {
    if (!materialized || !(IsInCoreType(func->func_type_) || IsWrapperType(func->func_type_))) {
      return layout;
    }
    auto bindings = return_lineage::DeliveredParamIndices(func, program);
    if (bindings.size() != types.size() || bindings.empty()) return layout;
    std::vector<int> slots;
    slots.reserve(types.size());
    bool changed = types.size() != layout.writable.size();
    for (size_t i = 0; i < types.size(); ++i) {
      const auto binding = bindings[i];
      if (!AsTensorTypeLike(types[i]) || !binding) return layout;
      const size_t param = *binding;
      const int slot = by_param.at(param);
      if (slot < 0) layout.forwarded_inputs.emplace_back(i, layout.inverse.at(param));
      slots.push_back(slot);
      changed |= slot != static_cast<int>(i);
    }
    if (changed) {
      layout.slots = std::move(slots);
      layout.explicit_elements.assign(types.size(), true);
    }
    return layout;
  }
  if (types.size() > layout.writable.size()) return layout;
  const bool packed = return_lineage::HasSingleTupleReturn(func);
  auto bindings = packed ? return_lineage::ReturnedTupleElementParamIndices(func, program)
                         : return_lineage::ReturnedParamIndices(func, program);
  std::vector<bool> occupied(layout.writable.size());
  std::vector<int> slots;
  for (size_t i = 0; i < types.size(); ++i) {
    if (!AsTensorTypeLike(types[i])) return layout;
    // A store through a view or a loop phi may have no full-buffer lineage.
    const auto fallback = before->params_.size() == layout.order.size() ? declared[i] : layout.order.size();
    const auto param = i < bindings.size() ? bindings[i].value_or(fallback) : fallback;
    if (param >= by_param.size() || by_param[param] < 0 || occupied[by_param[param]]) return layout;
    if (packed) layout.explicit_elements.push_back(i < bindings.size() && bindings[i].has_value());
    occupied[by_param[param]] = true;
    slots.push_back(by_param[param]);
  }
  // A packed tuple can already be in physical order. Still expose the
  // proven parameters so flat call-site lineage can follow both slots.
  const bool explicit_tuple = packed && types.size() > 1 &&
                              std::all_of(layout.explicit_elements.begin(), layout.explicit_elements.end(),
                                          [](bool known) { return known; });
  if (explicit_tuple || types.size() != layout.writable.size() ||
      !std::is_sorted(slots.begin(), slots.end())) {
    layout.slots = std::move(slots);
  }
  return layout;
}

template <typename T>
std::vector<T> Reorder(const std::vector<T>& source, const std::vector<size_t>& indices) {
  std::vector<T> result;
  result.reserve(indices.size());
  for (auto index : indices) result.push_back(source.at(index));
  return result;
}

template <typename T>
void PlaceResults(std::vector<T>& physical, const std::vector<T>& logical, const std::vector<int>& slots) {
  for (size_t i = 0; i < slots.size(); ++i) {
    if (slots[i] >= 0) physical[slots[i]] = logical.at(i);
  }
}

class DirectionRewriter : public WritebackRewriter {
 public:
  DirectionRewriter(const Layouts& layouts, const FunctionPtr& func) : layouts_(layouts), func_(func) {
    auto it = layouts.find(func->name_);
    if (it != layouts.end()) layout_ = &it->second;
  }

  FunctionPtr Run() {
    auto body = VisitStmt(func_->body_);
    if (!layout_ && body == func_->body_) return func_;
    auto result = MutableCopy(func_);
    result->body_ = body;
    if (!layout_) return result;
    result->params_ = Reorder(func_->params_, layout_->order);
    result->param_directions_ = Reorder(func_->param_directions_, layout_->order);
    for (auto& [key, value] : result->attrs_) {
      if (key != kAttrCachePolicyParams) continue;
      for (auto& policy : std::any_cast<std::vector<std::pair<int32_t, int>>&>(value)) {
        policy.first = static_cast<int32_t>(layout_->inverse.at(policy.first));
      }
    }
    if (layout_->slots.has_value()) {
      const auto& types = func_->return_types_;
      result->return_types_.clear();
      for (auto i : layout_->writable) result->return_types_.push_back(func_->params_[i]->GetType());
      PlaceResults(result->return_types_, types.size() == 1 ? FlatTypes(types.front()) : types,
                   *layout_->slots);
    }
    return result;
  }

 protected:
  StmtPtr VisitStmt_(const ReturnStmtPtr& op) override {
    // A directly returned call has no SSA binding for BindResult. Introduce
    // one before visiting the return so projections use the logical slots
    // and never duplicate the launch.
    auto ret = op;
    std::vector<StmtPtr> prefix;
    for (size_t i = 0; i < op->value_.size(); ++i) {
      const auto& value = op->value_[i];
      const auto call = As<Call>(value);
      const auto submit = As<Submit>(value);
      if (!call && !submit) continue;
      const auto* callee = Lookup(call ? call->op_ : submit->op_);
      if (!callee || !callee->slots) continue;
      auto var = std::make_shared<Var>("forwarded_" + std::to_string(i), value->GetType(), value->span_);
      prefix.push_back(VisitStmt(std::make_shared<AssignStmt>(var, value, value->span_)));
      auto bound = MutableCopy(ret);
      bound->value_[i] = var;
      ret = std::move(bound);
    }
    auto stmt = IRMutator::VisitStmt_(ret);
    if ((layout_ && layout_->slots) || (stmt != op && func_->return_types_.size() > 1)) {
      auto result = MutableCopy(As<ReturnStmt>(stmt));
      FlattenResults(result->value_, op->span_);
      if (layout_ && layout_->slots) {
        std::vector<ExprPtr> values;
        values.reserve(layout_->writable.size());
        for (auto index : layout_->writable) values.push_back(func_->params_[index]);
        for (size_t i = 0; i < layout_->slots->size(); ++i) {
          const auto& value = result->value_.at(i);
          if (!layout_->explicit_elements.empty() && layout_->explicit_elements[i]) {
            // Keep inline effects in source order. A proven alias needs no
            // extra physical slot or copy, even when returned more than once.
            auto projection = As<TupleGetItemExpr>(value);
            if (!AsVarLike(value) && !(projection && AsVarLike(projection->tuple_))) {
              auto var =
                  std::make_shared<Var>("writeback_" + std::to_string(i), value->GetType(), value->span_);
              prefix.push_back(std::make_shared<AssignStmt>(var, value, value->span_));
            }
            continue;
          }
          values[layout_->slots->at(i)] = value;
        }
        result->value_ = std::move(values);
      }
      stmt = std::move(result);
    }
    if (prefix.empty()) return stmt;
    prefix.push_back(stmt);
    return SeqStmts::Flatten(std::move(prefix), op->span_);
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    auto stmt = IRMutator::VisitStmt_(op);
    auto assign = As<AssignStmt>(stmt);
    const auto call = As<Call>(assign->value_);
    const auto submit = As<Submit>(assign->value_);
    if (!call && !submit) return stmt;
    auto layout = Lookup(call ? call->op_ : submit->op_);
    if (!layout || !layout->slots) return stmt;
    std::vector<StmtPtr> prefix;
    auto launch = assign->value_;
    std::vector<ExprPtr> forwarded;
    if (!layout->forwarded_inputs.empty()) {
      forwarded.resize(layout->slots->size());
      launch = call ? BindInputs(call, *layout, forwarded, prefix)
                    : BindInputs(submit, *layout, forwarded, prefix);
    }
    auto value = BindResult(assign->var_, launch, *layout->slots, prefix, std::move(forwarded));
    if (value) prefix.push_back(std::make_shared<AssignStmt>(assign->var_, value, op->span_));
    return SeqStmts::Flatten(std::move(prefix), op->span_);
  }

  ExprPtr VisitExpr_(const CallPtr& op) override { return Rewrite(As<Call>(IRMutator::VisitExpr_(op))); }
  ExprPtr VisitExpr_(const SubmitPtr& op) override { return Rewrite(As<Submit>(IRMutator::VisitExpr_(op))); }

 private:
  template <typename T>
  static ExprPtr BindInputs(const std::shared_ptr<const T>& op, const Layout& layout,
                            std::vector<ExprPtr>& forwarded, std::vector<StmtPtr>& prefix) {
    auto launch = MutableCopy(op);
    for (const auto& [logical, arg] : layout.forwarded_inputs) {
      auto& actual = launch->args_.at(arg);
      // The launch and its logical result share this evaluation, including
      // when several results forward the same inline argument.
      if (!AsVarLike(actual)) {
        auto var =
            std::make_shared<Var>("forwarded_input_" + std::to_string(arg), actual->GetType(), actual->span_);
        prefix.push_back(std::make_shared<AssignStmt>(var, actual, actual->span_));
        actual = var;
      }
      forwarded[logical] = actual;
    }
    return launch;
  }

  const Layout* Lookup(const OpPtr& op) const {
    if (!As<GlobalVar>(op)) return nullptr;
    auto it = layouts_.find(op->name_);
    return it == layouts_.end() ? nullptr : &it->second;
  }

  template <typename T>
  ExprPtr Rewrite(const std::shared_ptr<const T>& op) {
    // AutoDeriveTaskDependencies runs before Graph legalization. Even an
    // unchanged consumer can depend on a producer with a widened result.
    auto edges = op->template GetAttr<std::vector<VarPtr>>(kAttrCompilerManualDepEdges);
    bool changed = false;
    for (auto& edge : edges) {
      auto binding = LaunchBinding(edge);
      changed |= binding != edge;
      edge = std::move(binding);
    }
    const auto* layout = Lookup(op->op_);
    if (!layout && !changed) return op;
    auto attrs = op->attrs_;
    if (changed) attrs = WithCompilerManualDepEdgesAttr(std::move(attrs), std::move(edges));
    if (!layout) {
      auto updated = MutableCopy(op);
      updated->attrs_ = std::move(attrs);
      return updated;
    }
    INTERNAL_CHECK_SPAN(op->args_.size() == layout->order.size(), op->span_)
        << "Argument count mismatch while rebuilding the signature of " << op->op_->name_;
    auto args = Reorder(op->args_, layout->order);
    for (auto iter = attrs.begin(); iter != attrs.end();) {
      auto& [key, value] = *iter;
      if (key == kAttrArgDirections) {
        auto& dirs = std::any_cast<std::vector<ArgDirection>&>(value);
        if (dirs.empty()) {
          iter = attrs.erase(iter);  // Let DeriveCallDirections infer these slots.
          continue;
        }
        dirs = Reorder(dirs, layout->order);
      } else if (key == kAttrArgDirectionOverrides) {
        for (auto& index : std::any_cast<std::vector<int32_t>&>(value)) {
          index = static_cast<int32_t>(layout->inverse.at(index));
        }
      }
      ++iter;
    }
    auto type = op->GetType();
    const auto submit = As<Submit>(ExprPtr(op));
    if (layout->slots.has_value()) {
      auto types = FlatTypes(type);
      if (submit) {
        INTERNAL_CHECK_SPAN(types.size() >= 2, op->span_) << "Missing Submit writeback or task ID";
        types.pop_back();
        if (types.size() == 1) types = FlatTypes(types.front());
      }
      INTERNAL_CHECK_SPAN(types.size() == layout->slots->size(), op->span_)
          << "Unexpected result count for " << op->op_->name_;
      std::vector<TypePtr> physical;
      physical.reserve(layout->writable.size());
      for (auto index : layout->writable) physical.push_back(op->args_[index]->GetType());
      PlaceResults(physical, types, *layout->slots);
      type = MakeCallResultType(physical, submit != nullptr);
    }
    if (submit) {
      return std::make_shared<Submit>(op->op_, std::move(args), submit->deps_, op->kwargs_, std::move(attrs),
                                      type, op->span_, submit->core_num_, submit->sync_start_,
                                      submit->allow_early_resolve_, submit->predicate_,
                                      submit->resource_deps_);
    }
    return std::make_shared<Call>(op->op_, std::move(args), op->kwargs_, std::move(attrs), type, op->span_);
  }

  const Layouts& layouts_;
  FunctionPtr func_;
  const Layout* layout_ = nullptr;
};

ProgramPtr ApplyLayouts(const ProgramPtr& updated, const Layouts& layouts) {
  auto functions = updated->functions_;
  for (auto& [gv, func] : functions) {
    if (func->body_) func = DirectionRewriter(layouts, func).Run();
  }
  return std::make_shared<Program>(std::move(functions), updated->name_, updated->span_);
}

}  // namespace

ProgramPtr RebuildHoistedGraphABI(const ProgramPtr& program,
                                  const std::unordered_map<std::string, size_t>& retained_counts) {
  return_lineage::ScopedTraceCache cache;
  Layouts layouts;
  for (const auto& [name, retained] : retained_counts) {
    const auto func = program->GetFunction(name);
    // A view's shape or MemRef offset can name a scalar parameter. Keep
    // scalar inputs before the newly exposed views. Grouping them with
    // inputs also covers a view that replaces a writable parent in place.
    auto order = IdentityOrder(func);
    // The appended suffix consists of tensors followed by scalars.
    auto first = order.begin() + static_cast<std::ptrdiff_t>(retained);
    auto scalars = std::find_if(first, order.end(),
                                [&](size_t i) { return !AsTensorTypeLike(func->params_[i]->GetType()); });
    std::rotate(first, scalars, order.end());
    auto layout = Plan(program, func, func, TensorOrder(func, order, /*include_scalars=*/true), retained);
    if (!std::is_sorted(layout.order.begin(), layout.order.end()) || layout.slots) {
      layouts.emplace(name, std::move(layout));
    }
  }
  return layouts.empty() ? program : ApplyLayouts(program, layouts);
}

ProgramPtr RebuildDirectionABI(const ProgramPtr& original, const ProgramPtr& updated,
                               const std::unordered_set<std::string>& fixed_entries, bool materialized) {
  if (original == updated) return updated;
  return_lineage::ScopedTraceCache cache;
  Layouts layouts;
  for (const auto& [gv, func] : updated->functions_) {
    auto before = original->GetFunction(func->name_);
    if (fixed_entries.count(func->name_) || !before) continue;
    // Tensor lowering also materializes previously untyped returns. They
    // may forward inputs even when the writable parameters already match.
    const bool inferred_returns =
        materialized && before->return_types_.empty() && !func->return_types_.empty();
    if (!inferred_returns && before->param_directions_ == func->param_directions_) continue;
    auto layout =
        Plan(updated, func, before, TensorOrder(func, IdentityOrder(func)), std::nullopt, materialized);
    if (!std::is_sorted(layout.order.begin(), layout.order.end()) || layout.slots.has_value()) {
      layouts.emplace(func->name_, std::move(layout));
    }
  }
  if (layouts.empty()) return updated;

  // Mixed dispatch packs one argument buffer using the first inner call.
  // The Group may keep its own order, but both binaries must agree.
  std::unordered_map<std::string, std::vector<size_t>> shared_orders;
  for (const auto& [gv, group] : updated->functions_) {
    if (group->func_type_ != FunctionType::Group) continue;
    const auto members = CollectInnerCalls(group, updated);
    if (members.size() != 2) continue;
    const auto positional = [&params = group->params_](const WrapperCallInfo& info) {
      const auto& [call, member] = info;
      return member->params_.size() == params.size() && call->args_.size() == params.size() &&
             std::equal(call->args_.begin(), call->args_.end(), params.begin());
    };
    if (!positional(members[0]) || !positional(members[1])) continue;
    const auto first = members[0].inner_callee->func_type_;
    const auto second = members[1].inner_callee->func_type_;
    if (!((first == FunctionType::AIC && second == FunctionType::AIV) ||
          (first == FunctionType::AIV && second == FunctionType::AIC))) {
      continue;
    }
    const auto& lhs = members[0].inner_callee;
    const auto& rhs = members[1].inner_callee;
    // Record unchanged pairs too. A member reused by a later Group
    // cannot acquire a different order after this pair has been checked.
    // Stable bucketing by one member breaks ties for the other. If that
    // order is not canonical for both, their direction constraints conflict.
    const auto identity = IdentityOrder(group);
    const auto fixed = [](const FunctionPtr& member) {
      return member->HasAttr(kAttrExternalSource) || member->requires_runtime_binding_;
    };
    const auto order = fixed(lhs) || fixed(rhs) ? identity : TensorOrder(lhs, TensorOrder(rhs, identity));
    for (const auto& member : {lhs, rhs}) {
      const auto [it, inserted] = shared_orders.emplace(member->name_, order);
      CHECK_SPAN((inserted || it->second == order) && TensorOrder(member, order) == order, group->span_)
          << "Mixed Group '" << group->name_ << "' cannot use a shared argument layout for '" << lhs->name_
          << "' and '" << rhs->name_ << "'. Align their tensor directions and fixed ABIs.";
      if (!fixed(member) && order != identity) {
        layouts[member->name_] =
            Plan(updated, member, original->GetFunction(member->name_), order, std::nullopt, materialized);
      }
    }
  }
  return ApplyLayouts(updated, layouts);
}

}  // namespace ir
}  // namespace pypto
