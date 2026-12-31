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

#ifndef PYPTO_IR_TRANSFORMS_UTILS_MEMREF_COLLECTORS_H_
#define PYPTO_IR_TRANSFORMS_UTILS_MEMREF_COLLECTORS_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/cross_core_memref_utils.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto {
namespace ir {
namespace memref_collectors {

// ============================================================================
// Visitor-based collector
// ============================================================================

/// A5 MAD_MX requires 1024-byte payload addresses for FP8. Track the backing
/// allocation so that views and ordinary operands sharing it inherit the alignment.
inline std::set<const Var*> CollectMxFp8Bases(const StmtPtr& body, bool* has_unbound = nullptr) {
  class Collector : public IRVisitor {
   public:
    std::set<const Var*> bases;
    bool unbound = false;

    void VisitExpr_(const CallPtr& op) override {
      for (const auto& [data, scale] : op_predicates::GetMxDataScalePairs(op)) {
        const auto tile = As<TileType>(op->args_[data]->GetType());
        if (!tile || !IsMxFp8DataType(tile->dtype_)) continue;
        const auto ref = tile->memref_.value_or(nullptr);
        if (ref && ref->base_) {
          bases.insert(ref->base_.get());
        } else {
          unbound = true;  // An operand can still be unbound before InitMemRef.
        }
      }
      IRVisitor::VisitExpr_(op);
    }
  } collector;
  collector.VisitStmt(body);
  if (has_unbound) *has_unbound = collector.unbound;
  return collector.bases;
}

/// PTOAS requires `pto.reserve_buffer` bases in `vec` space to be 256-byte aligned.
inline constexpr uint64_t kPeerReserveVecAlignment = 256;

/// Collects unique (MemRefPtr, MemorySpace) pairs from TileType variables.
///
/// Requires that each TileType carries both memref_ and memory_space_.
/// Deduplicates by canonical (MemRef*, MemorySpace) — each MemRef appears at
/// most once; conflicting memory spaces for the same MemRef trigger a CHECK.
///
/// Set skip_ddr=true to exclude DDR MemRefs during collection.
class MemRefWithSpaceCollector : public IRVisitor {
 public:
  explicit MemRefWithSpaceCollector(bool skip_ddr = false) : skip_ddr_(skip_ddr) {}

  std::vector<std::pair<MemRefPtr, MemorySpace>> memrefs;

  void VisitVarLike_(const VarPtr& op) override {
    if (auto tile_type = GetTileTypeWithMemRef(op->GetType())) {
      auto memory_space = tile_type->GetMemorySpace();
      CHECK(memory_space.has_value())
          << "TileType with MemRef must have memory_space before MemRef collection";
      CHECK(tile_type->memref_.has_value()) << "TileType must carry MemRef before MemRef collection";
      const MemorySpace canonical_space = memory_space.value();
      if (skip_ddr_ && canonical_space == MemorySpace::DDR) return;

      const auto& memref = tile_type->memref_.value();
      if (TryRegisterUniqueMemRef(memref, canonical_space, seen_ptrs_)) {
        memrefs.emplace_back(memref, canonical_space);
      }
    }
  }

 private:
  bool skip_ddr_;
  std::map<const MemRef*, MemorySpace> seen_ptrs_;
};

// ============================================================================
// Free-function collectors
// ============================================================================

/// Static allocation capacities after InitMemRef, independent of pinned ownership.
/// Walks nested control flow so conditional pipe `tile.alloc`s are visible too.
inline std::map<const Var*, uint64_t> CollectAllocSizes(const StmtPtr& body) {
  class Collector : public IRVisitor {
   public:
    std::map<const Var*, uint64_t> sizes;
    void VisitStmt_(const AssignStmtPtr& op) override {
      auto call = As<Call>(op->value_);
      if (call && (IsOp(call, "tile.alloc") || IsOp(call, "tensor.alloc")) && call->args_.size() >= 2) {
        if (auto size = As<ConstInt>(call->args_[1]); size && size->value_ > 0) {
          sizes.emplace(op->var_.get(), static_cast<uint64_t>(size->value_));
        }
      }
      IRVisitor::VisitStmt_(op);
    }
  } collector;
  if (body) collector.VisitStmt(body);
  return std::move(collector.sizes);
}

/// All `Ptr` variables already defined by a `tile.alloc` or `tensor.alloc` in `body`.
inline std::set<const Var*> CollectExistingAllocBases(const StmtPtr& body) {
  class Collector : public IRVisitor {
   public:
    std::set<const Var*> bases;
    void VisitStmt_(const AssignStmtPtr& op) override {
      auto call = As<Call>(op->value_);
      if (call && (IsOp(call, "tile.alloc") || IsOp(call, "tensor.alloc"))) {
        bases.insert(op->var_.get());
      }
      IRVisitor::VisitStmt_(op);
    }
  } collector;
  if (body) collector.VisitStmt(body);
  return std::move(collector.bases);
}

/// Unified record of every on-chip `tile.alloc` in a function body, replacing
/// legacy `ResolveReserveBufferBases` across MemoryReuse, AllocateMemoryAddr,
/// DSA-RP, and AllocatedMemoryAddrVerifier.
struct LiveAllocRoot {
  const AssignStmt* stmt = nullptr;
  const Call* call = nullptr;
  VarPtr base_var;
  const Var* base = nullptr;
  MemorySpace space = MemorySpace::DDR;
  uint64_t size = 0;
  bool pinned = false;
  bool is_remote = false;
  std::string shared_id;
  std::string peer_func;
  std::optional<uint64_t> fixed_base;
  std::optional<uint64_t> addr;
  Span span = Span::unknown();
  bool used_by_tile_memref = false;
  bool used_by_pipe = false;
  bool used_by_reserved_mat = false;

  [[nodiscard]] bool NeedsExplicitAddr() const {
    return !is_remote && (used_by_pipe || used_by_reserved_mat || fixed_base.has_value() ||
                          (!used_by_tile_memref && !shared_id.empty()));
  }
};

/// Collect all on-chip `tile.alloc` roots in deterministic program order and
/// classify their consumers (direct Tile MemRef, initialize_pipe, bind_reserved_mat).
inline std::vector<LiveAllocRoot> CollectLiveAllocRoots(const StmtPtr& body) {
  class Collector : public IRVisitor {
   public:
    std::vector<LiveAllocRoot> roots;

    void VisitStmt_(const AssignStmtPtr& op) override {
      if (auto call = As<Call>(op->value_); IsOp(call, "tile.alloc") && call->args_.size() >= 2) {
        auto space_c = As<ConstInt>(call->args_[0]);
        auto size_c = As<ConstInt>(call->args_[1]);
        if (space_c && space_c->value_ >= 0) {
          const auto space = static_cast<MemorySpace>(space_c->value_);
          if (space != MemorySpace::DDR) {
            std::optional<uint64_t> fixed_base;
            if (call->HasKwarg("fixed_base")) {
              const int fb = call->GetKwarg<int>("fixed_base", -1);
              if (fb >= 0) fixed_base = static_cast<uint64_t>(fb);
            }
            std::optional<uint64_t> addr;
            if (call->HasKwarg("addr")) {
              const int a = call->GetKwarg<int>("addr", -1);
              if (a >= 0) addr = static_cast<uint64_t>(a);
            }
            LiveAllocRoot root{
                op.get(),
                call.get(),
                op->var_,
                op->var_.get(),
                space,
                (size_c && size_c->value_ > 0) ? static_cast<uint64_t>(size_c->value_) : 0,
                call->GetKwarg<bool>("pinned", false),
                call->GetKwarg<bool>("is_remote", false),
                call->GetKwarg<std::string>("shared_id", ""),
                call->GetKwarg<std::string>("peer_func", ""),
                fixed_base,
                addr,
                op->span_,
                false,
                false,
                false,
            };
            root_index_[root.base] = roots.size();
            roots.push_back(std::move(root));
          }
        }
      } else if (As<PtrType>(op->var_->GetType())) {
        if (auto src = AsVarLike(op->value_)) {
          auto it = root_index_.find(src.get());
          if (it != root_index_.end()) root_index_[op->var_.get()] = it->second;
        }
      } else if (auto* root = TileRoot(op->var_)) {
        // Classify storage at its definition. A materialized Mat window and
        // its aliases carry the reservation's MemRef on later pass runs.
        const auto source = op_predicates::GetBufferAliasSource(op->value_);
        if (!IsOp(call, "tile.bind_reserved_mat") && TileRoot(source) != root) {
          root->used_by_tile_memref = true;
        }
      }
      IRVisitor::VisitStmt_(op);
    }

    void VisitExpr_(const CallPtr& op) override {
      if (op_predicates::IsTilePipeInitializer(op)) {
        for (const auto& arg : op->args_) {
          if (auto* root = Lookup(arg)) root->used_by_pipe = true;
        }
      } else if (IsOp(op, "tile.bind_reserved_mat") && !op->args_.empty()) {
        if (auto* root = Lookup(op->args_.front())) root->used_by_reserved_mat = true;
      }
      IRVisitor::VisitExpr_(op);
    }

   private:
    LiveAllocRoot* Lookup(const ExprPtr& expr) {
      auto it = root_index_.find(AsVarLike(expr).get());
      return it == root_index_.end() ? nullptr : &roots[it->second];
    }

    LiveAllocRoot* TileRoot(const ExprPtr& expr) {
      auto tile = expr ? GetTileTypeWithMemRef(expr->GetType()) : nullptr;
      return tile ? Lookup(GetDefinedMemRef(tile)->base_) : nullptr;
    }

    std::unordered_map<const Var*, std::size_t> root_index_;
  } collector;
  if (body) collector.VisitStmt(body);
  return std::move(collector.roots);
}

/// Extra alignment beyond the space policy, keyed by physical allocation.
/// MemoryReuse must price the same padding that either planner will apply.
class BaseAlignment {
 public:
  explicit BaseAlignment(const StmtPtr& body) {
    if (!body) return;
    mx_bases_ = CollectMxFp8Bases(body);
    shared_mat_bases_ = CollectSharedMatOwnerBases(body);
    for (const auto& root : CollectLiveAllocRoots(body)) {
      if (!root.NeedsExplicitAddr() || root.fixed_base.has_value()) continue;
      if (root.space == MemorySpace::Vec) {
        peer_reserve_vec_bases_.insert(root.base);
      } else if (root.space == MemorySpace::Mat) {
        shared_mat_bases_.insert(root.base);
      }
    }
  }

  uint64_t operator()(const Var* base) const {
    uint64_t align = mx_bases_.count(base) ? kMxFp8OperandAlignment : 1;
    if (shared_mat_bases_.count(base)) align = std::max(align, CrossCoreBaseAlignment(MemorySpace::Mat));
    if (peer_reserve_vec_bases_.count(base)) align = std::max(align, kPeerReserveVecAlignment);
    return align;
  }

 private:
  std::set<const Var*> mx_bases_;
  std::set<const Var*> shared_mat_bases_;
  std::set<const Var*> peer_reserve_vec_bases_;
};

/// Collect all unique (MemRef, MemorySpace) pairs from TileType variables
/// in a statement subtree.
inline std::vector<std::pair<MemRefPtr, MemorySpace>> CollectMemRefsWithSpace(const StmtPtr& stmt) {
  MemRefWithSpaceCollector collector;
  collector.VisitStmt(stmt);
  return std::move(collector.memrefs);
}

/// Collect non-DDR (MemRef, MemorySpace) pairs from TileType variables
/// in a statement subtree.
inline std::vector<std::pair<MemRefPtr, MemorySpace>> CollectNonDDRMemRefsWithSpace(const StmtPtr& stmt) {
  MemRefWithSpaceCollector collector(/*skip_ddr=*/true);
  collector.VisitStmt(stmt);
  return std::move(collector.memrefs);
}

/// Collect unique MemRefPtrs from any ShapedType variable (TensorType or
/// TileType) in an expression subtree.
///
/// Unlike MemRefWithSpaceCollector, this works on both TensorType and TileType
/// and does not require memory_space_ to be set.
inline std::set<MemRefPtr> CollectShapedTypeMemRefs(const ExprPtr& expr) {
  class Collector : public IRVisitor {
   public:
    std::set<MemRefPtr> memrefs;
    void VisitVarLike_(const VarPtr& var) override {
      if (auto shaped_type = As<ShapedType>(var->GetType())) {
        if (shaped_type->memref_.has_value()) memrefs.insert(*shaped_type->memref_);
      }
    }
  };
  Collector collector;
  collector.VisitExpr(expr);
  return std::move(collector.memrefs);
}

/// Collect raw pointers of base_ Var objects referenced by MemRefs in
/// TileType and TensorType variables, as well as Ptr roots consumed by
/// cross-core pipe initializers, reserved Mat bindings, or explicit fixed/addr allocs.
/// Used to identify unused tile.alloc/tensor.alloc Ptr variables.
inline std::set<const Var*> CollectUsedBasePtrs(const StmtPtr& stmt) {
  class Collector : public IRVisitor {
   public:
    std::set<const Var*> used_bases;
    void VisitStmt_(const AssignStmtPtr& op) override {
      if (auto call = As<Call>(op->value_); IsOp(call, "tile.alloc")) {
        alias_root_[op->var_.get()] = op->var_.get();
        if (call->HasKwarg("fixed_base") || call->HasKwarg("addr") ||
            (call->GetKwarg<bool>("pinned", false) &&
             !call->GetKwarg<std::string>("shared_id", "").empty())) {
          used_bases.insert(op->var_.get());
        }
      } else if (As<PtrType>(op->var_->GetType())) {
        if (auto src = AsVarLike(op->value_)) {
          auto it = alias_root_.find(src.get());
          if (it != alias_root_.end()) alias_root_[op->var_.get()] = it->second;
        }
      }
      IRVisitor::VisitStmt_(op);
    }

    void VisitVarLike_(const VarPtr& op) override {
      if (auto tile_type = GetTileTypeWithMemRef(op->GetType())) {
        used_bases.insert(GetDefinedMemRef(tile_type)->base_.get());
      } else if (auto tensor_type = std::dynamic_pointer_cast<const TensorType>(op->GetType())) {
        if (tensor_type->memref_.has_value()) {
          used_bases.insert(tensor_type->memref_.value()->base_.get());
        }
      }
    }

    void VisitExpr_(const CallPtr& op) override {
      auto mark_ptr = [&](const ExprPtr& expr) {
        auto var = AsVarLike(expr);
        if (!var || !As<PtrType>(var->GetType())) return;
        used_bases.insert(var.get());
        if (auto it = alias_root_.find(var.get()); it != alias_root_.end()) {
          used_bases.insert(it->second);
        }
      };
      if (op_predicates::IsTilePipeInitializer(op)) {
        for (const auto& arg : op->args_) mark_ptr(arg);
      } else if (IsOp(op, "tile.bind_reserved_mat") && !op->args_.empty()) {
        mark_ptr(op->args_.front());
      }
      IRVisitor::VisitExpr_(op);
    }

   private:
    std::unordered_map<const Var*, const Var*> alias_root_;
  };
  Collector collector;
  if (stmt) collector.VisitStmt(stmt);
  return std::move(collector.used_bases);
}

}  // namespace memref_collectors
}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_TRANSFORMS_UTILS_MEMREF_COLLECTORS_H_
