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

#include "pypto/ir/transforms/utils/deep_clone_utils.h"

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/reflection/field_traits.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {

namespace {

/// Clone definition sites (DefFields) and remap their uses within the subtree.
/// In pre-SSA mode, ordinary Vars keep their identity when their type is unchanged.
class DeepCloneMutator : public IRMutator {
 public:
  explicit DeepCloneMutator(const std::unordered_map<const Var*, ExprPtr>& var_map, bool clone_def_vars,
                            const std::function<std::string(const std::string&)>& fresh_name)
      : expr_map_(var_map), clone_def_vars_(clone_def_vars), fresh_name_(fresh_name) {
    seed_keys_.reserve(var_map.size());
    for (const auto& [key, _val] : var_map) {
      seed_keys_.insert(key);
    }
  }

  /// Get the definition-site Var mapping created by the clone traversal —
  /// excludes caller-seeded entries (whether they pointed at Vars or not) so
  /// the result matches the "definition-site clones only" contract.
  [[nodiscard]] std::unordered_map<const Var*, VarPtr> GetVarMap() const {
    std::unordered_map<const Var*, VarPtr> result;
    for (const auto& [key, val] : expr_map_) {
      if (seed_keys_.count(key)) continue;
      auto var = std::dynamic_pointer_cast<const Var>(val);
      if (var) {
        result[key] = var;
      }
    }
    return result;
  }

 protected:
  // Override VisitStmt_ for each statement type with DefField vars.
  // Pre-register fresh copies BEFORE calling base visitor, which handles
  // traversal and reconstruction. This ensures VisitExpr_(VarPtr) finds
  // the fresh copies during its map lookup.

  StmtPtr VisitStmt_(const SimtScopeStmtPtr& op) override {
    std::vector<std::pair<const Var*, ExprPtr>> saved;
    for (const auto& var : op->private_scalars_) {
      auto it = expr_map_.find(var.get());
      saved.emplace_back(var.get(), it == expr_map_.end() ? nullptr : it->second);
      // The scalar belongs to the caller binding. Assignments inside this
      // execution domain update only the helper's eventual private parameter.
      expr_map_[var.get()] = VisitExpr(var);
    }
    auto result = IRMutator::VisitStmt_(op);
    for (const auto& [var, prior] : saved) {
      if (prior) {
        expr_map_[var] = prior;
      } else {
        expr_map_.erase(var);
      }
    }
    return result;
  }

  StmtPtr VisitStmt_(const SimtLaunchStmtPtr& op) override {
    PreRegisterDefFields(*op);
    auto result = std::static_pointer_cast<const SimtLaunchStmt>(IRMutator::VisitStmt_(op));
    // The base visitor may retype a result to match a substituted argument.
    // Publish that final definition in the map used by later uses and GetVarMap.
    for (size_t i = 0; i < op->results_.size(); ++i) {
      if (result->results_[i] != op->results_[i]) {
        expr_map_[op->results_[i].get()] = result->results_[i];
      }
    }
    return result;
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    PreRegisterDefFields(*op);
    return IRMutator::VisitStmt_(op);
  }

  StmtPtr VisitStmt_(const ForStmtPtr& op) override {
    PreRegisterDefFields(*op);
    return IRMutator::VisitStmt_(op);
  }

  StmtPtr VisitStmt_(const IfStmtPtr& op) override {
    PreRegisterDefFields(*op);
    return IRMutator::VisitStmt_(op);
  }

  StmtPtr VisitStmt_(const WhileStmtPtr& op) override {
    PreRegisterDefFields(*op);
    return IRMutator::VisitStmt_(op);
  }

  ExprPtr VisitExpr_(const VarPtr& op) override {
    auto it = expr_map_.find(op.get());
    if (it != expr_map_.end()) {
      return it->second;
    }
    // External variable not in map — return as-is
    return op;
  }

  ExprPtr VisitExpr_(const IterArgPtr& op) override {
    // A use of an enclosing loop's carry is external to this subtree, just
    // like an external Var. Cloning it here would create an unbound identity.
    // Local carries are registered at their loop's DefField before any uses.
    if (!expr_map_.count(op.get()) && pending_iter_args_.count(op.get())) {
      CloneIterArg(op);
    }
    return VisitExpr_(std::static_pointer_cast<const Var>(op));
  }

  ExprPtr VisitExpr_(const MemRefPtr& op) override {
    auto it = expr_map_.find(op.get());
    if (it != expr_map_.end()) {
      return it->second;
    }
    // Remap base_ through the mutator so a substituted Ptr var carries through
    // into the cloned MemRef (preserves allocation identity across a scope
    // substitution). If the remapped expr is not a Var, fall back to the
    // original base_ — the alternative is silently corrupting MemRef invariants.
    VarPtr new_base = op->base_;
    if (op->base_) {
      auto remapped_base = IRMutator::VisitExpr(op->base_);
      if (auto as_var = std::dynamic_pointer_cast<const Var>(remapped_base)) {
        new_base = as_var;
      }
    }
    auto new_offset = op->byte_offset_ ? IRMutator::VisitExpr(op->byte_offset_) : op->byte_offset_;
    // The slot index names SSA values exactly as the offset does — it outlives
    // InitMemRef and becomes the operand of a `pto.multi_tile_get` — so it has to
    // follow the same substitution. Leaving it behind would give a clone whose
    // offset moved but whose slot index still points at the original loop var.
    std::optional<ExprPtr> new_slot_index = op->slot_index_;
    if (new_slot_index.has_value() && *new_slot_index) {
      new_slot_index = IRMutator::VisitExpr(*new_slot_index);
    }
    // An unchanged storage annotation must also leave its pre-SSA Var unchanged.
    if (!clone_def_vars_ && new_base == op->base_ && new_offset == op->byte_offset_ &&
        new_slot_index == op->slot_index_) {
      return op;
    }
    // A clone denotes the same storage as its source, so it keeps
    // is_pinned_, its slot fields, and cross-core declaration metadata: dropping
    // them would silently un-bind every tile in a cloned region — e.g. the
    // per-stage bodies LowerPipelineLoops produces.
    auto fresh = std::make_shared<MemRef>(
        op->name_hint_, std::move(new_base), std::move(new_offset), op->size_, op->span_, op->is_pinned_,
        op->slot_count_, std::move(new_slot_index), op->declared_space_, op->scope_, op->slot_bytes_);
    expr_map_[op.get()] = fresh;
    return fresh;
  }

  ExprPtr VisitExpr_(const WindowBufferPtr& op) override {
    auto it = expr_map_.find(op.get());
    if (it != expr_map_.end()) {
      return it->second;
    }
    if (unchanged_windows_.count(op.get())) return op;
    // Mirror MemRef: remap base_ through the mutator so substitutions on the
    // alloc Ptr Var propagate; remap size_ similarly so symbolic sizes pick up
    // any var substitutions.
    VarPtr new_base = op->base_;
    if (op->base_) {
      auto remapped_base = IRMutator::VisitExpr(op->base_);
      if (auto as_var = std::dynamic_pointer_cast<const Var>(remapped_base)) {
        new_base = as_var;
      }
    }
    auto new_size = op->size_ ? IRMutator::VisitExpr(op->size_) : op->size_;
    // A view may capture a slot owned by an enclosing domain. Preserve that
    // identity unless cloning/substitution actually changes its base or size.
    // Definition and Call/Submit types use RemapTypeViaVisitor, so all links
    // share this cache when the storage itself does need a replacement.
    if (new_base == op->base_ && new_size == op->size_) {
      unchanged_windows_.insert(op.get());
      return op;
    }
    auto fresh = std::make_shared<WindowBuffer>(std::move(new_base), std::move(new_size), op->load_from_host_,
                                                op->store_to_host_, op->span_, op->memory_source_, op->init_);
    expr_map_[op.get()] = fresh;
    return fresh;
  }

 private:
  /// Create a fresh Var with a remapped type, register in expr_map_.
  /// The type is rewritten so shape dims, TileView/TensorView fields, and any
  /// embedded MemRef's byte_offset are substituted via expr_map_ — otherwise
  /// the fresh Var's type would still reference the caller's old Var pointers.
  void CloneVar(const VarPtr& op) {
    if (expr_map_.count(op.get())) return;  // Already mapped (e.g. pre-seeded)
    // Check if the actual runtime type is MemRef / WindowBuffer — don't create a
    // plain Var for those; their dedicated VisitExpr_ overloads handle cloning.
    if (op->GetKind() == ObjectKind::MemRef || op->GetKind() == ObjectKind::WindowBuffer) {
      return;
    }
    auto new_type = RemapTypeViaVisitor(op->GetType());
    // Pre-SSA reassignments share one binding. Only split it when this
    // substitution changes the declared type, e.g. buf[i] becomes buf[0].
    if (!clone_def_vars_ && new_type == op->GetType()) return;
    auto name = fresh_name_ ? fresh_name_(op->name_hint_) : op->name_hint_;
    auto fresh = std::make_shared<Var>(std::move(name), std::move(new_type), op->span_);
    expr_map_[op.get()] = fresh;
  }

  /// Discover all loop-owned carries before cloning any of them. A carry's
  /// type may reference a sibling later in the list; resolve that definition
  /// lazily without mistaking external captures for locally owned variables.
  void CloneIterArgs(const std::vector<IterArgPtr>& iter_args) {
    for (const auto& op : iter_args) {
      if (op && !expr_map_.count(op.get())) pending_iter_args_.insert(op.get());
    }
    for (const auto& op : iter_args) {
      if (op) CloneIterArg(op);
    }
  }

  /// Clone a carry only at its definition, remapping its seed and type in the
  /// enclosing scope. Even pre-SSA cloning (clone_def_vars=false) must remap
  /// local loop seeds when an enclosing unrolled index is substituted.
  void CloneIterArg(const IterArgPtr& op) {
    if (expr_map_.count(op.get())) return;
    INTERNAL_CHECK_SPAN(op->initValue_, op->span_) << "IterArg has null initValue";
    auto new_init = IRMutator::VisitExpr(op->initValue_);
    auto new_type = RemapTypeViaVisitor(op->GetType());
    expr_map_[op.get()] =
        std::make_shared<IterArg>(op->name_hint_, std::move(new_type), std::move(new_init), op->span_);
    pending_iter_args_.erase(op.get());
  }

  /// Use GetFieldDescriptors to find DefField VarPtr, vector<VarPtr>, and
  /// vector<IterArgPtr> entries and pre-register their clones in expr_map_.
  template <typename StmtType>
  void PreRegisterDefFields(const StmtType& stmt) {
    constexpr auto descriptors = StmtType::GetFieldDescriptors();
    std::apply([this, &stmt](const auto&... desc) { (PreRegisterOneField(desc, stmt), ...); }, descriptors);
  }

  template <typename Desc, typename StmtType>
  void PreRegisterOneField(const Desc& desc, const StmtType& stmt) {
    using KindTag = typename Desc::kind_tag;
    using FieldType = typename Desc::field_type;

    if constexpr (!std::is_same_v<KindTag, reflection::DefFieldTag>) {
      return;  // Only process DefField entries
    } else if constexpr (std::is_same_v<FieldType, VarPtr>) {
      const auto& var = desc.Get(stmt);
      if (var) CloneVar(var);
    } else if constexpr (std::is_same_v<FieldType, std::vector<VarPtr>>) {
      for (const auto& var : desc.Get(stmt)) {
        if (var) CloneVar(var);
      }
    } else if constexpr (std::is_same_v<FieldType, std::vector<IterArgPtr>>) {
      CloneIterArgs(desc.Get(stmt));
    }
  }

  std::unordered_map<const Var*, ExprPtr> expr_map_;
  /// Cache external slots separately so GetVarMap excludes unchanged identities.
  std::unordered_set<const WindowBuffer*> unchanged_windows_;
  /// Discovered loop definitions not yet cloned; never includes external uses.
  std::unordered_set<const IterArg*> pending_iter_args_;
  /// Keys present in the caller-supplied seed map; filtered out of GetVarMap()
  /// so only entries created by the clone traversal are returned.
  std::unordered_set<const Var*> seed_keys_;
  bool clone_def_vars_;
  std::function<std::string(const std::string&)> fresh_name_;
};

}  // namespace

DeepCloneResult DeepClone(const StmtPtr& body, const std::unordered_map<const Var*, ExprPtr>& var_map,
                          bool clone_def_vars,
                          const std::function<std::string(const std::string&)>& fresh_name) {
  DeepCloneMutator mutator(var_map, clone_def_vars, fresh_name);
  auto cloned = mutator.VisitStmt(body);
  return {cloned, mutator.GetVarMap()};
}

DeepCloneBodyResult DeepClone(const ControlFlowBodyPtr& body,
                              const std::unordered_map<const Var*, ExprPtr>& var_map, bool clone_def_vars,
                              const std::function<std::string(const std::string&)>& fresh_name) {
  DeepCloneMutator mutator(var_map, clone_def_vars, fresh_name);
  auto cloned = mutator.VisitControlFlowBody(body);
  return {cloned, mutator.GetVarMap()};
}

}  // namespace ir
}  // namespace pypto
