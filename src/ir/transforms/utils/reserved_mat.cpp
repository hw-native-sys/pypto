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

#include "pypto/ir/transforms/utils/reserved_mat.h"

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_allocator_policy.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/storage_size.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/wrapper_call_utils.h"
#include "pypto/ir/type.h"

namespace pypto::ir::cross_core_pipe {
namespace {

// Group ABI normalization has already specialized peer names. A local buffer
// name alone is ambiguous across kernels, and a numeric address can be reused.
using Key = std::pair<std::string, std::string>;

struct Reservation {
  const Function* owner = nullptr;
  CallPtr declaration;
  bool duplicate = false;
  bool conditional = false;
  int64_t rows = 0;
};

struct Binding {
  const Function* function;
  CallPtr address;
  CallPtr view;
};

class ReservedBases : public IRVisitor {
 public:
  std::set<const Var*> bases;

  void VisitStmt_(const AssignStmtPtr& stmt) override {
    if (As<PtrType>(stmt->var_->GetType())) {
      if (auto call = As<Call>(stmt->value_); IsOp(call, "system.reserve_buffer") ||
                                              IsOp(call, "system.import_peer_buffer") ||
                                              IsOp(call, "tile.alloc")) {
        roots_[stmt->var_.get()] = stmt->var_.get();
        if (!IsOp(call, "tile.alloc")) bases.insert(stmt->var_.get());
      } else if (auto src = AsVarLike(stmt->value_)) {
        if (auto it = roots_.find(src.get()); it != roots_.end()) {
          roots_[stmt->var_.get()] = it->second;
        }
      }
    }
    IRVisitor::VisitStmt_(stmt);
  }

  void VisitExpr_(const CallPtr& call) override {
    if (IsOp(call, "tile.bind_reserved_mat") && !call->args_.empty()) {
      if (auto var = AsVarLike(call->args_.front())) {
        if (auto it = roots_.find(var.get()); it != roots_.end()) {
          bases.insert(it->second);
        } else {
          bases.insert(var.get());
        }
      }
    }
    IRVisitor::VisitExpr_(call);
  }

 private:
  std::map<const Var*, const Var*> roots_;
};

struct ReservationView {
  bool is_alloc = false;
  bool is_owner = false;
  bool is_ptr = false;
  std::string name;
  std::string peer_func;
  int size = 0;
  int base = -1;
  MemorySpace space = MemorySpace::Mat;
};

std::optional<ReservationView> ParseReservation(const CallPtr& call) {
  if (!call) return std::nullopt;
  if (IsOp(call, "system.reserve_buffer")) {
    return ReservationView{false,
                           true,
                           call->GetKwarg<bool>("as_ptr", false),
                           call->GetKwarg<std::string>("name", ""),
                           "",
                           call->GetKwarg<int>("size", 0),
                           call->GetKwarg<int>("base", -1),
                           MemorySpace::Mat};
  }
  if (IsOp(call, "system.import_peer_buffer")) {
    return ReservationView{false,
                           false,
                           call->GetKwarg<bool>("as_ptr", false),
                           call->GetKwarg<std::string>("name", ""),
                           call->GetKwarg<std::string>("peer_func", ""),
                           0,
                           -1,
                           MemorySpace::Mat};
  }
  if (IsOp(call, "tile.alloc") && call->HasKwarg("shared_id") && call->args_.size() == 2) {
    auto space_c = As<ConstInt>(call->args_[0]);
    auto size_c = As<ConstInt>(call->args_[1]);
    if (!space_c || !size_c) return std::nullopt;
    const bool is_remote = call->GetKwarg<bool>("is_remote", false);
    return ReservationView{true,
                           !is_remote,
                           true,
                           call->GetKwarg<std::string>("shared_id", ""),
                           call->GetKwarg<std::string>("peer_func", ""),
                           static_cast<int>(size_c->value_),
                           call->GetKwarg<int>("fixed_base", -1),
                           static_cast<MemorySpace>(space_c->value_)};
  }
  return std::nullopt;
}

class MatBindings : public IRVisitor {
 public:
  void Collect(const FunctionPtr& func) {
    definitions_.clear();
    first_imports_.clear();
    function_ = func.get();
    VisitStmt(func->body_);
  }

  ReservedMatUses Validate(const ProgramPtr& program) {
    ReservedMatUses used;
    if (bindings_.empty()) return used;
    for (const auto& [key, address] : imports_) {
      auto it = reservations_.find(key);
      if (it != reservations_.end() && !it->second.duplicate) {
        auto addr_info = ParseReservation(address);
        auto decl_info = ParseReservation(it->second.declaration);
        if (addr_info && decl_info && !addr_info->is_alloc && !decl_info->is_alloc) {
          CHECK_SPAN(addr_info->is_ptr == decl_info->is_ptr, address->span_)
              << "Ptr and FIFO reservation kinds must match for '" << key.second << "'";
        }
      }
    }
    std::map<std::string, std::set<std::string>> owners;
    for (const auto& [_, func] : program->functions_) {
      if (func->func_type_ != FunctionType::Group) continue;
      const auto peers = FindGroupCallees(func, program);
      owners[peers.aiv_name].insert(peers.aic_name);
    }
    for (const auto& [func, address, view] : bindings_) {
      const auto key = StorageKey(func, address);
      if (func->func_type_ == FunctionType::AIV) {
        const auto& group = owners[func->name_];
        CHECK_SPAN(group.size() == 1 && group.count(key.first), address->span_)
            << "tile.from_buffer requires an AIC peer_func in the same Group, got '" << key.first << "'";
      }
      auto it = reservations_.find(key);
      CHECK_SPAN(it != reservations_.end() && it->second.owner->func_type_ == FunctionType::AIC,
                 address->span_)
          << "tile.from_buffer cannot find AIC reservation '" << key.second << "' in '" << key.first << "'";
      auto& reservation = it->second;
      CHECK_SPAN(func == reservation.owner || !reservation.conditional, address->span_)
          << "tile.from_buffer requires an unconditional AIC reservation for a peer import";
      CHECK_SPAN(!reservation.duplicate, address->span_)
          << "tile.from_buffer found duplicate reservation '" << key.second << "' in '" << key.first << "'";
      CHECK_SPAN(!fifo_.count(key), address->span_)
          << "tile.from_buffer cannot share reservation '" << key.second << "' with a FIFO";
      if (!view) continue;
      CheckView(reservation, view);
      used[func].insert(address.get());
      used[reservation.owner].insert(reservation.declaration.get());
    }
    return used;
  }

 private:
  static Key StorageKey(const Function* func, const CallPtr& address) {
    auto info = ParseReservation(address);
    INTERNAL_CHECK_SPAN(info.has_value(), address->span_) << "Expected reservation op";
    const auto owner = info->is_owner ? func->name_ : info->peer_func;
    return {owner, info->name};
  }

  static void CheckView(Reservation& reservation, const CallPtr& view) {
    const auto& decl = reservation.declaration;
    auto info = ParseReservation(decl);
    INTERNAL_CHECK_SPAN(info.has_value(), decl->span_) << "Expected reservation declaration";
    CHECK_SPAN(info->space == MemorySpace::Mat, decl->span_) << "tile.from_buffer requires a Mat reservation";
    const int base = info->base;
    CHECK_SPAN(base == -1 || (base >= 0 && DefaultMemoryAllocatorPolicy().AlignAddress(
                                               base, MemorySpace::Mat) == static_cast<uint64_t>(base)),
               decl->span_)
        << "tile.from_buffer requires an aligned Mat base, got " << base;
    const auto tile = As<TileType>(view->GetType());
    CHECK_SPAN(tile && tile->memory_space_ == MemorySpace::Mat && tile->shape_.size() == 2, view->span_)
        << "tile.from_buffer requires a rank-2 Mat descriptor";
    const auto rows = As<ConstInt>(tile->shape_[0]);
    const auto cols = As<ConstInt>(tile->shape_[1]);
    const auto layout = tile_view_semantics::GetEffectiveTileView(*tile);
    const auto box = tile_view_semantics::GetBoxedTileAlignment(layout, tile->dtype_);
    CHECK_SPAN(rows && cols && rows->value_ > 0 && cols->value_ > 0 && box &&
                   layout.blayout == TileLayout::col_major && layout.slayout == TileLayout::row_major &&
                   layout.fractal == 512 && layout.compact == CompactMode::null &&
                   rows->value_ % box->rows == 0 && cols->value_ % box->cols == 0,
               view->span_)
        << "tile.from_buffer requires whole static NZ fractals";
    // Check by subtraction before adding the relative offset to the base.
    const auto offset = view->args_.size() == 3 ? As<ConstInt>(view->args_[2]) : nullptr;
    CHECK_SPAN(view->args_.size() == 2 || (offset && offset->value_ >= 0 &&
                                           (offset->dtype().IsInt() || offset->dtype() == DataType::INDEX)),
               view->span_)
        << "tile.from_buffer requires a static non-negative integer byte_offset";
    const uint64_t start = offset ? static_cast<uint64_t>(offset->value_) : 0;
    const int capacity = info->size;
    const auto row_bytes = storage_size::StaticStorageBytes(cols->value_, tile->dtype_);
    CHECK_SPAN(capacity > 0 && start <= static_cast<uint64_t>(capacity) && row_bytes &&
                   *row_bytes <= (capacity - start) / rows->value_,
               view->span_)
        << "tile.from_buffer view exceeds capacity of reservation '" << info->name << "' (" << capacity
        << " bytes)";
    CHECK_SPAN(DefaultMemoryAllocatorPolicy().AlignAddress(start, MemorySpace::Mat) == start, view->span_)
        << "tile.from_buffer requires an aligned Mat byte_offset";
    // NZ column blocks are 32 bytes wide for both the BF16 carrier and FP8.
    // The physical row count determines the distance between successive blocks.
    CHECK_SPAN(!reservation.rows || reservation.rows == rows->value_, view->span_)
        << "tile.from_buffer views of the same NZ reservation require matching physical rows";
    reservation.rows = rows->value_;
  }

  [[nodiscard]] CallPtr Origin(const ExprPtr& value) const {
    auto it = definitions_.find(AsVarLike(value).get());
    return it == definitions_.end() ? nullptr : it->second;
  }

  void VisitControlFlowBody(const ControlFlowBodyPtr& body) override {
    const auto mark = locals_.size();
    ++control_depth_;
    IRVisitor::VisitControlFlowBody(body);
    --control_depth_;
    while (locals_.size() > mark) {
      definitions_.erase(locals_.back());
      locals_.pop_back();
    }
  }

  void VisitStmt_(const AssignStmtPtr& stmt) override {
    IRVisitor::VisitStmt_(stmt);
    auto origin = As<Call>(stmt->value_);
    if (IsOp(origin, "tile.bind_reserved_mat")) {
      // Codegen uses the result variable's descriptor. A type annotation
      // must not bypass the checks on the inferred binding.
      const auto declared = As<TileType>(stmt->var_->GetType());
      const auto inferred = As<TileType>(origin->GetType());
      CHECK_SPAN(declared && inferred && (!declared->memref_ || !(*declared->memref_)->is_pinned_) &&
                     declared->memory_space_ == inferred->memory_space_ &&
                     declared->dtype_ == inferred->dtype_ &&
                     tile_view_semantics::ShapeExprListsEquivalent(declared->shape_, inferred->shape_) &&
                     tile_view_semantics::GetEffectiveTileView(*declared) ==
                         tile_view_semantics::GetEffectiveTileView(*inferred),
                 stmt->span_)
          << "tile.from_buffer result must retain its inferred Mat descriptor";
    }
    if (auto info = ParseReservation(origin); info && !info->is_owner && info->is_ptr) {
      // InitMemRef reuses one import per peer/name. A branch-local definition
      // cannot supply an SSA address to its sibling or to the enclosing scope.
      auto [first, inserted] = first_imports_.try_emplace(StorageKey(function_, origin), stmt->var_.get());
      CHECK_SPAN(inserted || definitions_.count(first->second), stmt->span_)
          << "Repeated Mat imports require a dominating first import";
    }
    if (!origin) origin = Origin(stmt->value_);
    if (auto info = ParseReservation(origin)) {
      if (!info->is_alloc) {
        CHECK_SPAN(static_cast<bool>(As<PtrType>(stmt->var_->GetType())) == info->is_ptr, stmt->span_)
            << "Reservation variable and producer must agree on Ptr type";
      }
      definitions_[stmt->var_.get()] = origin;
      if (control_depth_ > 0) locals_.push_back(stmt->var_.get());
    } else {
      // A standalone pass can see a rebinding before SSA conversion.
      definitions_.erase(stmt->var_.get());
    }
  }

  void VisitExpr_(const CallPtr& call) override {
    if (auto info = ParseReservation(call)) {
      if (!info->is_alloc) {
        const auto scalar = As<ScalarType>(call->GetType());
        CHECK_SPAN(info->is_ptr ? static_cast<bool>(As<PtrType>(call->GetType()))
                                : scalar && scalar->dtype_ == DataType::INT32,
                   call->span_)
            << "Reservation type must match as_ptr";
        if (!info->is_owner) imports_.emplace_back(StorageKey(function_, call), call);
        if (info->is_ptr) {
          CHECK_SPAN(function_->func_type_ == (info->is_owner ? FunctionType::AIC : FunctionType::AIV),
                     call->span_)
              << "A Mat Ptr requires an AIC reservation and AIV peer import";
          bindings_.push_back({function_, call, nullptr});
        }
      }
      if (info->is_owner) {
        auto& slot = reservations_[StorageKey(function_, call)];
        slot.duplicate = slot.declaration != nullptr;
        slot.conditional = control_depth_ > 0;
        slot.owner = function_;
        slot.declaration = call;
      }
    } else if (IsOp(call, "tile.bind_reserved_mat")) {
      CHECK_SPAN(call->args_.size() == 2 || call->args_.size() == 3, call->span_)
          << "tile.from_buffer requires a reservation and shape";
      const auto origin = Origin(call->args_.front());
      const bool cube = function_->func_type_ == FunctionType::AIC;
      CHECK_SPAN(cube || function_->func_type_ == FunctionType::AIV, call->span_)
          << "tile.from_buffer requires an AIC or AIV kernel";
      const auto info = ParseReservation(origin);
      CHECK_SPAN(info.has_value() && info->is_owner == cube, call->span_)
          << "tile.from_buffer requires a dominating " << (cube ? "reserve_buffer" : "import_peer_buffer")
          << " handle or a direct SSA alias";
      if (!info->is_alloc) {
        CHECK_SPAN(info->is_ptr == (call->args_.size() == 3), call->span_)
            << "tile.from_buffer requires a Ptr reservation for a byte_offset";
      }
      bindings_.push_back({function_, origin, call});
    } else if (op_predicates::IsTilePipeInitializer(call)) {
      for (const auto& arg : call->args_) {
        auto address = Origin(arg);
        if (!IsOp(address, "tile.alloc")) {
          CHECK_SPAN(!As<PtrType>(arg->GetType()), call->span_) << "FIFO initialization cannot consume a Ptr";
        }
        if (address && ParseReservation(address).has_value()) {
          fifo_.insert(StorageKey(function_, address));
        }
      }
    }
    IRVisitor::VisitExpr_(call);
  }

  const Function* function_ = nullptr;
  int control_depth_ = 0;
  std::map<const Var*, CallPtr> definitions_;
  std::map<Key, const Var*> first_imports_;
  std::vector<const Var*> locals_;
  std::map<Key, Reservation> reservations_;
  std::set<Key> fifo_;
  std::vector<std::pair<Key, CallPtr>> imports_;
  std::vector<Binding> bindings_;
};

}  // namespace

std::set<const Var*> CollectReservedMatBases(const StmtPtr& body) {
  ReservedBases collector;
  if (body) collector.VisitStmt(body);
  return std::move(collector.bases);
}

ReservedMatUses ValidateReservedMatBindings(const ProgramPtr& program) {
  MatBindings bindings;
  for (const auto& [_, func] : program->functions_) {
    if (func->body_ && IsInCoreType(func->func_type_)) bindings.Collect(func);
  }
  return bindings.Validate(program);
}

}  // namespace pypto::ir::cross_core_pipe
