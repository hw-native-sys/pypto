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

#include "src/codegen/pto/pto_tile_storage_plan.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <ios>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "pypto/codegen/pto/pto_type_utils.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/tile_buf_signature.h"
#include "pypto/ir/transforms/utils/tile_slot_schedule.h"
#include "pypto/ir/type.h"

namespace pypto::codegen {

using ir::As;
using ir::TileType;

// Full-MemRef-identity key used by PTOAS memory-planner codegen to decide when
// two tile variables denote the *same* buffer (and must share one tile_buf
// handle so the op writes in place). Same base + byte_offset + size = same
// buffer (loop-carried accumulator, in-place op result). A view shares the
// base but differs in offset and/or size, so it gets a distinct key.
std::string MemRefIdentityKey(const ir::MemRefPtr& memref) {
  std::ostringstream key;
  key << static_cast<const void*>(memref->base_.get()) << '|';
  if (auto off = As<ir::ConstInt>(memref->byte_offset_)) {
    key << "off" << off->value_;
  } else {
    key << "off@" << static_cast<const void*>(memref->byte_offset_.get());
  }
  key << "|sz" << memref->size_;
  return key.str();
}

bool ShareOneMemRefWindow(const std::shared_ptr<const TileType>& lhs,
                          const std::shared_ptr<const TileType>& rhs) {
  auto lhs_memref = ir::GetDefinedMemRef(lhs);
  auto rhs_memref = ir::GetDefinedMemRef(rhs);
  if (!lhs_memref || !rhs_memref) return false;
  if (lhs_memref->base_.get() != rhs_memref->base_.get()) return false;
  // Same base is not enough: two *different* windows of one allocation share it,
  // and aliasing those would silently redirect the write. Require the same byte
  // offset and extent too. The offset is an expression (a slice of a loop-carried
  // tile carries a loop-dependent one), so compare it structurally.
  if (lhs_memref->size_ != rhs_memref->size_) return false;
  const auto& lhs_offset = lhs_memref->byte_offset_;
  const auto& rhs_offset = rhs_memref->byte_offset_;
  if (!lhs_offset || !rhs_offset) return lhs_offset == rhs_offset;
  return ir::structural_equal(lhs_offset, rhs_offset);
}

std::optional<bool> StaticWindowEmptiness(const std::vector<ir::ExprPtr>& extents) {
  if (ir::tile_view_semantics::HasZeroValidExtent(extents)) return true;
  for (const auto& extent : extents) {
    if (!As<ir::ConstInt>(extent)) return std::nullopt;
  }
  return false;
}

namespace {

void CheckTileAllocExtents(const ir::TileType& tile, const TileTypeComponents& components,
                           const ir::Span* span) {
  CheckBoxedTileExtents(tile, components, span);
  CheckFlatTileExtents(tile, components, span);
}

}  // namespace

TileAllocSpec TileAllocSpec::WithTypeString(std::string view_type) const {
  auto view = *this;
  view.type_str = std::move(view_type);
  if (view.type_str.find("v_row=?") == std::string::npos) view.valid_row_expr.reset();
  if (view.type_str.find("v_col=?") == std::string::npos) view.valid_col_expr.reset();
  return view;
}

void TileAllocSpec::CheckDeferredExtents(const ir::Span* span) const {
  if (!extents_validated) CheckTileAllocExtents(*tile_type, ExtractTileTypeInfo(*tile_type), span);
}

TileAllocSpec PlanTileAllocSpec(const ir::TileTypePtr& tile_type, bool emit_tile_addr,
                                bool use_physical_valid_shape, const ir::VarPtr& mx_payload_var,
                                const ir::Span* span, bool validate_extents) {
  const auto memory_space = tile_type ? tile_type->GetMemorySpace() : std::nullopt;
  INTERNAL_CHECK_SPAN(tile_type && memory_space.has_value(), span ? *span : ir::Span::unknown())
      << "Internal error: tile allocation requires a memory space";
  TileAllocSpec spec;
  spec.tile_type = tile_type;
  const auto c = ExtractTileTypeInfo(*tile_type);
  if (validate_extents) {
    CheckTileAllocExtents(*tile_type, c, span);
    spec.extents_validated = true;
  }
  spec.type_str = FormatTileBufTypeString(MemorySpaceToMLIR(*memory_space), c.dtype_str, c.rows, c.cols,
                                          c.blayout, c.slayout, c.fractal, c.pad, c.compact, c.v_row, c.v_col,
                                          c.v_row_dynamic, c.v_col_dynamic);

  const auto& view = tile_type->tile_view_;
  spec.has_dynamic_valid_shape =
      view && std::any_of(view->valid_shape.begin(), view->valid_shape.end(),
                          [](const ir::ExprPtr& dim) { return dim && !As<ir::ConstInt>(dim); });
  const auto& shape =
      !use_physical_valid_shape && view && !view->valid_shape.empty() ? view->valid_shape : tile_type->shape_;
  if (!shape.empty()) {
    auto dims = GetPtoTileCoordinates(*tile_type, shape);
    // PTO represents a vector as one logical row.
    if (dims.size() == 1) {
      const auto loc = span ? *span : ir::Span::unknown();
      spec.valid_row_expr = std::make_shared<ir::ConstInt>(1, DataType::INDEX, loc);
      spec.valid_col_expr = dims[0];
    } else if (dims.size() >= 2) {
      spec.valid_row_expr = dims[0];
      spec.valid_col_expr = dims[1];
    }
    if (!c.v_row_dynamic) spec.valid_row_expr.reset();
    if (!c.v_col_dynamic) spec.valid_col_expr.reset();
  }

  const auto memref = tile_type->memref_.value_or(nullptr);
  if (mx_payload_var) {
    spec.addr_kind = TileAllocSpec::AddrKind::kMxScaleDerived;
    spec.mx_payload_var = mx_payload_var;
  } else if (emit_tile_addr && memref && memref->byte_offset_) {
    spec.addr_kind = TileAllocSpec::AddrKind::kMemRefByteOffset;
    spec.byte_offset_expr = memref->byte_offset_;
  }
  return spec;
}

namespace {

// These lowerings write input 0 in place. A fresh handle would discard the
// untouched part of scatter/assemble/write, or rebind the wrong MX scale.
bool IsInPlaceInput0DpsOp(const ir::OpPtr& op) {
  return ir::IsOp(op, "tile.scatter") || ir::IsOp(op, "tile.scatter_mask") || ir::IsOp(op, "tile.assemble") ||
         ir::IsOp(op, "tile.tget_scale_addr") || ir::IsOp(op, "tile.write");
}

bool ShouldAliasResultToInPlaceInput(const ir::CallPtr& call, const ir::TileTypePtr& result_tile_type) {
  if (!call || !call->op_) return false;
  auto input_tile_type_at = [&](size_t index) -> std::shared_ptr<const TileType> {
    if (index >= call->args_.size()) return nullptr;
    return ir::GetTileTypeWithMemRef(call->args_[index]->GetType());
  };

  // Input-0 DPS lowerings require only the planner's shared base.
  if (IsInPlaceInput0DpsOp(call->op_)) {
    auto input_tile_type = input_tile_type_at(0);
    if (!input_tile_type) return false;
    auto result_memref = ir::GetDefinedMemRef(result_tile_type);
    auto input_memref = ir::GetDefinedMemRef(input_tile_type);
    return result_memref && input_memref && result_memref->base_.get() == input_memref->base_.get();
  }

  // Other writebacks (e.g. matmul_acc into a subview) borrow the operand's
  // descriptor only for an identical byte window and type. fillpad_inplace
  // shares bytes but needs a descriptor carrying the new padding.
  auto declared = ir::op_predicates::BuiltinWritebackArgIndex(call->op_, call->args_.size());
  if (!declared.has_value()) return false;
  auto input_tile_type = input_tile_type_at(*declared);
  if (!input_tile_type) return false;
  return ShareOneMemRefWindow(result_tile_type, input_tile_type) &&
         ir::TileBufSignature::FromTileType(*result_tile_type) ==
             ir::TileBufSignature::FromTileType(*input_tile_type);
}

class TileStoragePlanner : public ir::IRVisitor {
 public:
  TileStoragePlanner(TileStoragePlan& plan, const std::map<const ir::Var*, ir::VarPtr>& mx_payloads,
                     const std::function<void(DataType)>& check_dtype)
      : plan_(plan), mx_payloads_(mx_payloads), check_dtype_(check_dtype) {}

  void VisitStmt_(const ir::AssignStmtPtr& op) override {
    if (auto tile = ir::GetTileTypeWithMemRef(op->var_->GetType())) {
      if (check_dtype_) check_dtype_(tile->dtype_);
      RecordAssignment(op, tile);
    }
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const ir::IfStmtPtr& op) override {
    IRVisitor::VisitStmt_(op);
    for (size_t i = 0; i < op->return_vars_.size(); ++i) {
      const auto& var = op->return_vars_[i];
      const auto tile = ir::GetTileTypeWithMemRef(var->GetType());
      if (!tile) continue;
      if (check_dtype_) check_dtype_(tile->dtype_);
      auto& result = plan_.if_return_tile_allocs[var.get()];
      auto logical = PlanTileAllocSpec(tile, plan_.emit_tile_addr, false, PayloadFor(var), &op->span_,
                                       /*validate_extents=*/false);
      result.has_dynamic_valid_shape = logical.has_dynamic_valid_shape;
      if (logical.has_dynamic_valid_shape) {
        // The head dominates the logical extent's definition and uses the physical shape.
        result.head_alloc_spec = PlanTileAllocSpec(tile, plan_.emit_tile_addr, true, logical.mx_payload_var,
                                                   &op->span_, /*validate_extents=*/false);
      } else {
        result.head_alloc_spec = logical;
      }
      // A join can be the first definition of its own storage. Register it
      // before later uses (including differently typed views and loop writes)
      // can make a different descriptor the representative of that window.
      const auto memref = ir::GetDefinedMemRef(tile);
      if (!plan_.emit_tile_addr && tile->GetMemorySpace() == ir::MemorySpace::Vec &&
          !plan_.IsParameterBackedBase(memref->base_.get()) && memref->slot_count_ == 1) {
        const auto lhs = ir::GetTypeMemRef(op->then_body_->yield_values_[i]->GetType());
        const auto rhs = ir::GetTypeMemRef(op->else_body_->yield_values_[i]->GetType());
        if ((!lhs || (*lhs)->base_ != memref->base_) && (!rhs || (*rhs)->base_ != memref->base_)) {
          const auto key = MemRefIdentityKey(memref);
          if (plan_.identity_to_group.count(key) == 0) {
            result.owned_storage_group = RecordStorageGroup(var, key, result.head_alloc_spec.type_str);
          }
        }
      }
      result.logical_spec = std::move(logical);
    }
  }

  void VisitExpr_(const ir::VarPtr& var) override {
    if (iter_arg_ids_.count(var->UniqueId())) return;
    const auto tile = ir::GetTileTypeWithMemRef(var->GetType());
    if (!tile) return;
    auto [it, first] = plan_.memref_to_tile_type.try_emplace(ir::GetDefinedMemRef(tile)->base_.get(), tile);
    // Retain the original validity (e.g. a load), but inherit fillpad's padding.
    if (!first && tile->tile_view_ && tile->tile_view_->pad != ir::PadValue::null) {
      const auto& original = it->second;
      if (original->tile_view_ && original->tile_view_->pad == tile->tile_view_->pad) return;
      auto view = original->tile_view_.value_or(ir::TileView{});
      view.pad = tile->tile_view_->pad;
      it->second = std::make_shared<TileType>(original->shape_, original->dtype_, original->memref_, view,
                                              original->memory_space_);
    }
  }

  void VisitExpr_(const ir::IterArgPtr& op) override {
    iter_arg_ids_.insert(op->UniqueId());
    IRVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const ir::CallPtr& op) override {
    if (ir::IsOp(op, "tile.set_validshape") && op->args_.size() == 3) {
      if (auto tile = As<TileType>(op->args_[0]->GetType())) {
        RecordWindowEmptiness(plan_.valid_shape_update_emptiness, tile->dtype_.Code(),
                              {op->args_[1], op->args_[2]});
      }
    }
    if (ir::IsOp(op, "system.set_ffts") && op->args_.size() == 1) {
      if (auto workspace = As<ir::Var>(op->args_[0])) plan_.ffts_workspace_vars.insert(workspace.get());
    }
    IRVisitor::VisitExpr_(op);
  }

 private:
  [[nodiscard]] ir::VarPtr PayloadFor(const ir::VarPtr& var) const {
    auto it = mx_payloads_.find(var.get());
    return it == mx_payloads_.end() ? nullptr : it->second;
  }

  size_t RecordStorageGroup(const ir::VarPtr& var, const std::string& key, const std::string& type) {
    auto [it, first] = plan_.identity_to_group.emplace(key, plan_.storage_groups.size());
    if (first) {
      plan_.storage_groups.push_back({key, var, type, false});
    } else {
      auto& group = plan_.storage_groups[it->second];
      group.has_mixed_types |= group.canonical_type_str != type;
    }
    return it->second;
  }

  void RecordAssignment(const ir::AssignStmtPtr& op, const ir::TileTypePtr& tile) {
    const auto memref = ir::GetDefinedMemRef(tile);
    const auto call = As<ir::Call>(op->value_);
    if (memref->slot_count_ > 1) {
      const auto binding = ir::GetSoftwareSlotBinding(call);
      plan_.has_software_pipeline_slots |=
          binding == ir::SoftwareSlotBinding::Load || binding == ir::SoftwareSlotBinding::Create;
    }

    TileVarAllocEntry entry;
    entry.var = op->var_;
    entry.tile_type = tile;
    entry.base_ptr = memref->base_.get();
    entry.identity_key = MemRefIdentityKey(memref);
    entry.is_parameter_backed = plan_.IsParameterBackedBase(entry.base_ptr);
    entry.aliases_in_place_input = ShouldAliasResultToInPlaceInput(call, tile);
    const auto payload = PayloadFor(entry.var);
    entry.alloc_spec = PlanTileAllocSpec(tile, plan_.emit_tile_addr, false, payload, &op->span_,
                                         /*validate_extents=*/false);
    if (!plan_.emit_tile_addr) {
      entry.storage_group_index =
          RecordStorageGroup(entry.var, entry.identity_key, entry.alloc_spec.type_str);
    }
    plan_.var_to_memref[entry.var.get()] = entry.base_ptr;
    plan_.var_to_alloc_index[entry.var.get()] = plan_.tile_var_allocs.size();
    plan_.tile_var_allocs.push_back(std::move(entry));
  }

  TileStoragePlan& plan_;
  const std::map<const ir::Var*, ir::VarPtr>& mx_payloads_;
  const std::function<void(DataType)>& check_dtype_;
  std::set<uint64_t> iter_arg_ids_;
};

}  // namespace

TileStoragePlan PrepareTileStorage(const ir::Function& func, bool emit_tile_addr,
                                   const std::map<const ir::Var*, ir::VarPtr>& mx_scale_payloads,
                                   const std::function<void(DataType)>& check_dtype) {
  TileStoragePlan plan;
  plan.emit_tile_addr = emit_tile_addr;
  for (const auto& param : func.params_) {
    auto tile = As<TileType>(param->GetType());
    if (!tile || tile->memory_space_ != ir::MemorySpace::Vec) continue;
    if (check_dtype) check_dtype(tile->dtype_);
    if (auto memref = tile->memref_.value_or(nullptr)) {
      plan.parameter_backed_tile_bases.insert(memref->base_.get());
    }
    // The entry ABI supplies a pointer; the prologue casts it to the tile address.
    plan.param_tile_allocs.emplace(param.get(), PlanTileAllocSpec(tile, false, false, nullptr, &param->span_,
                                                                  /*validate_extents=*/false));
  }
  if (func.body_) TileStoragePlanner(plan, mx_scale_payloads, check_dtype).VisitStmt(func.body_);
  return plan;
}

const TileVarAllocEntry* TileStoragePlan::FindTileVarAlloc(const ir::Var* var) const {
  const auto it = var_to_alloc_index.find(var);
  return it == var_to_alloc_index.end() ? nullptr : &tile_var_allocs[it->second];
}

const StorageGroup* TileStoragePlan::FindStorageGroup(const std::string& identity_key) const {
  const auto it = identity_to_group.find(identity_key);
  return it == identity_to_group.end() ? nullptr : &storage_groups[it->second];
}

bool TileStoragePlan::IsMixedTypeIdentity(const std::string& identity_key) const {
  const auto* group = FindStorageGroup(identity_key);
  return group && group->has_mixed_types;
}

bool TileStoragePlan::IsParameterBackedBase(const ir::Var* base_ptr) const {
  return parameter_backed_tile_bases.count(base_ptr) != 0;
}

std::string TileStoragePlan::Dump() const {
  // Use discovery indices, never pointer-valued identity keys, in diagnostics.
  std::ostringstream out;
  out << std::boolalpha << "emit_tile_addr=" << emit_tile_addr
      << " software_pipeline_slots=" << has_software_pipeline_slots << '\n';
  for (size_t i = 0; i < storage_groups.size(); ++i) {
    const auto& group = storage_groups[i];
    out << "group " << i << " representative=" << group.representative_var->name_hint_
        << " mixed=" << group.has_mixed_types << " " << group.canonical_type_str << '\n';
  }
  for (const auto& entry : tile_var_allocs) {
    out << "tile " << entry.var->name_hint_ << " base=" << entry.base_ptr->name_hint_;
    if (!emit_tile_addr) out << " group=" << entry.storage_group_index;
    out << " parameter_backed=" << entry.is_parameter_backed << " " << entry.alloc_spec.type_str << '\n';
  }
  return out.str();
}

}  // namespace pypto::codegen
