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

#include "src/codegen/pto/tile_storage_emitter.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_mx_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/codegen/pto/pto_codegen.h"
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
#include "pypto/ir/storage_size.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "src/codegen/pto/cross_core_emitter.h"
#include "src/codegen/pto/multi_buffer_emitter.h"
#include "src/codegen/pto/pto_function_state.h"
#include "src/codegen/pto/pto_tile_storage_plan.h"
#include "src/codegen/pto/tile_shape_verifier.h"
#include "src/codegen/pto/vf_emitter.h"

namespace pypto::codegen {

using ir::As;
using ir::ExprPtr;
using ir::ScalarType;

namespace {

bool IsSameDimExpr(const ExprPtr& lhs, const ExprPtr& rhs) {
  if (lhs == rhs) {
    return true;
  }
  auto lhs_const = As<ir::ConstInt>(lhs);
  auto rhs_const = As<ir::ConstInt>(rhs);
  return lhs_const && rhs_const && lhs_const->value_ == rhs_const->value_;
}

}  // namespace

TileStorageEmitter::TileStorageEmitter(PTOCodegen& cg) : cg_(cg) {}

void TileStorageEmitter::Reset() {
  tile_storage_plan_.reset();
  memref_to_mlir_.clear();
  var_to_memref_.clear();
  tile_aliases_.clear();
  extra_alloc_tiles_.clear();
  ssa_to_tile_buf_type_.clear();
  ssa_to_tile_type_.clear();
  subview_materializations_.clear();
  subview_ssas_.clear();
  tile_view_names_.clear();
  mutable_tile_names_.clear();
  tpop_tile_names_.clear();
  locally_bound_subview_names_.clear();
  emitted_tile_alloc_vars_.clear();
  storage_group_names_.clear();
  emitted_tile_alloc_names_.clear();
  tile_alloc_scope_.clear();
  tile_view_scope_.clear();
  tile_alloc_scope_stack_ = {0};
  active_tile_alloc_scopes_ = {0};
  next_tile_alloc_scope_ = 0;
  ClearCurrentResult();
  mx_scale_subview_data_.clear();
  tuple_element_index_.clear();
  tuple_result_aliases_.clear();
  has_explicit_pipe_flags_ = false;
  has_manual_buffer_tokens_ = false;
}

void TileStorageEmitter::SetPlan(TileStoragePlan plan) {
  tile_storage_plan_ = std::make_shared<const TileStoragePlan>(std::move(plan));
  var_to_memref_ = tile_storage_plan_->var_to_memref;
}

void TileStorageEmitter::BindPlannedTileHandles() {
  const auto& storage = Plan();
  // Allocate SSA names in assignment order, sharing the representative's original
  // handle for every member of an address-less storage group.
  storage_group_names_.resize(storage.storage_groups.size());
  for (const auto& entry : storage.tile_var_allocs) {
    std::string ssa_name;
    if (cg_.emit_tile_addr_) {
      ssa_name = cg_.NewNamedTemp(entry.var->name_hint_);
    } else {
      auto& shared = storage_group_names_[entry.storage_group_index];
      if (shared.empty()) shared = cg_.NewNamedTemp(entry.var->name_hint_);
      ssa_name = shared;
    }
    cg_.BindVarToMlir(entry.var, ssa_name);
    RegisterTileBufType(ssa_name, entry.alloc_spec.type_str, entry.tile_type);
    memref_to_mlir_.try_emplace(entry.base_ptr, ssa_name);
  }
}

void TileStorageEmitter::EmitConstantTileOffsets() {
  // Reserve address constants in IR order, including offsets of shared storage.
  if (cg_.emit_tile_addr_) {
    for (const auto& entry : Plan().tile_var_allocs) {
      if (auto offset = As<ir::ConstInt>(ir::GetDefinedMemRef(entry.tile_type)->byte_offset_)) {
        cg_.GetOrEmitConstant(offset->value_, offset->dtype());
      }
    }
  }
}

void TileStorageEmitter::EnterScope() {
  const size_t scope = ++next_tile_alloc_scope_;
  tile_alloc_scope_stack_.push_back(scope);
  active_tile_alloc_scopes_.insert(scope);
}

void TileStorageEmitter::ExitScope() {
  INTERNAL_CHECK(tile_alloc_scope_stack_.size() > 1) << "Internal error: unbalanced MLIR region exit";
  active_tile_alloc_scopes_.erase(tile_alloc_scope_stack_.back());
  tile_alloc_scope_stack_.pop_back();
}

void TileStorageEmitter::SetCurrentResult(const ir::VarPtr& var, const std::string& buf,
                                          const ir::TileTypePtr& type) {
  current_result_var_ = var;
  current_result_buf_ = buf;
  current_result_tile_type_ = type;
}

void TileStorageEmitter::ClearCurrentResult() {
  current_result_var_.reset();
  current_result_buf_.clear();
  current_result_tile_type_.reset();
}

const std::vector<ir::ExprPtr>* TileStorageEmitter::FindTupleResultAliases(const ir::Var* var) const {
  auto it = tuple_result_aliases_.find(var);
  return it == tuple_result_aliases_.end() ? nullptr : &it->second;
}

ir::TileTypePtr TileStorageEmitter::FindSSATileType(const std::string& name) const {
  auto it = ssa_to_tile_type_.find(name);
  return it == ssa_to_tile_type_.end() ? nullptr : it->second;
}

std::string TileStorageEmitter::StorageOrigin(const std::string& name) const {
  const auto view = tile_view_names_.find(name);
  return view == tile_view_names_.end() ? name : view->second;
}

std::optional<std::string> TileStorageEmitter::LookupVarMemRefHandle(const ir::Var* key) const {
  auto memref_it = var_to_memref_.find(key);
  if (memref_it != var_to_memref_.end()) {
    auto mlir_it = memref_to_mlir_.find(memref_it->second);
    if (mlir_it != memref_to_mlir_.end()) {
      return mlir_it->second;
    }
  }
  return std::nullopt;
}

std::optional<std::string> TileStorageEmitter::LookupTileTypeAnnotation(const ir::VarPtr& var) const {
  auto key = cg_.GetVarKey(var);
  // Primary lookup: SSA name → tile_buf type (covers root allocs AND view results)
  auto mlir_it = cg_.fs_->core.var_to_mlir.find(key);
  if (mlir_it != cg_.fs_->core.var_to_mlir.end()) {
    auto ssa_it = ssa_to_tile_buf_type_.find(mlir_it->second);
    if (ssa_it != ssa_to_tile_buf_type_.end()) {
      return ssa_it->second;
    }
  }
  // Per-variable TileType: derives the type from the variable's own
  // TileType, which is correct for view op results (slice, reshape,
  // fillpad) whose type differs from the root alloc's type.
  if (auto tile_type = ir::GetTileTypeWithMemRef(var->GetType())) {
    return GetTileBufTypeStringFromTileType(tile_type);
  }
  // Fallback: var → memref → root alloc type
  auto memref_it = var_to_memref_.find(key);
  if (memref_it != var_to_memref_.end()) {
    return GetTileBufTypeString(memref_it->second);
  }
  return std::nullopt;
}

void TileStorageEmitter::EmitCallerOwnedTileParams(const ir::FunctionPtr& func) {
  const auto& storage = *tile_storage_plan_;
  // Vec Tile arguments denote caller-owned UB storage. Build the materialized
  // handle PTOAS needs for both tile ops and tile_buf_addr.
  // These addresses must not enter the allocator's pool of owned allocations.
  for (const auto& param : func->params_) {
    if (auto it = storage.param_tile_allocs.find(param.get()); it != storage.param_tile_allocs.end()) {
      const auto& tile_type = it->second.tile_type;
      PTOCodegen::SpanScope param_loc(&cg_, PTOCodegen::ParameterPrologueSpan(*func, *param));
      const auto ptr = cg_.GetVarName(param);
      const auto addr = cg_.NewNamedTemp(param->name_hint_ + "_addr");
      cg_.Emit(addr + " = pto.castptr " + ptr + " : !pto.ptr<" + cg_.GetTypeString(tile_type->dtype_) +
               ", ub> -> i64");
      const auto fields = EmitAllocTileOperands(it->second, &param->span_);
      const auto handle = cg_.NewNamedTemp(param->name_hint_ + "_tile");
      cg_.Emit(handle + " = pto.alloc_tile addr = " + addr + " valid_row = " + fields.valid_row_ssa +
               " valid_col = " + fields.valid_col_ssa + " : " + fields.type_str);
      cg_.BindVarToMlir(param, handle);
      RegisterTileBufType(handle, fields.type_str, tile_type);
      RegisterMutableTileName(handle);
    }
  }
}

void TileStorageEmitter::EmitExtraAllocTiles() {
  // Regions first: every `pto.multi_tile_get` in the body reads one, so the
  // declaration has to dominate them all.
  cg_.multi_buffer_emitter_->EmitRegionAllocs();
  // These allocations are hoisted out of the body (e.g. reshape outputs), so no
  // single statement owns them; the function is the closest true source.
  PTOCodegen::SpanScope func_loc(
      &cg_, cg_.fs_->core.current_function ? &cg_.fs_->core.current_function->span_ : nullptr);
  for (const auto& alloc : extra_alloc_tiles_) {
    std::ostringstream line;
    line << alloc.name << " = pto.alloc_tile";
    if (cg_.emit_tile_addr_ && !alloc.addr_ssa.empty()) {
      line << " addr = " << alloc.addr_ssa;
    }
    if (!alloc.valid_row_ssa.empty()) {
      line << " valid_row = " << alloc.valid_row_ssa;
    }
    if (!alloc.valid_col_ssa.empty()) {
      line << " valid_col = " << alloc.valid_col_ssa;
    }
    line << " : " << alloc.type_string;
    cg_.Emit(line.str());
  }
}

std::string TileStorageEmitter::EmitTileByteAddress(const ir::ExprPtr& offset) {
  auto ssa = cg_.GetExprAsCode(offset);
  const auto scalar = As<ScalarType>(offset->GetType());
  CHECK(scalar && (scalar->dtype_.IsInt() || scalar->dtype_ == DataType::INDEX))
      << "alloc_tile addr operand must be integer or index typed";
  if (scalar->dtype_ == DataType::INT64) return ssa;
  const auto wide = cg_.NewTemp();
  cg_.Emit(wide + " = arith.index_cast " + ssa + " : " + cg_.GetTypeString(scalar->dtype_) + " to i64");
  return wide;
}

TileStorageEmitter::AllocTileOperands TileStorageEmitter::EmitTileValidShapeOperands(
    const TileAllocSpec& spec) {
  AllocTileOperands operands;
  operands.type_str = spec.type_str;
  operands.tile_type = spec.tile_type;
  if (spec.valid_row_expr) operands.valid_row_ssa = cg_.EmitArithOperand(spec.valid_row_expr, "index");
  if (spec.valid_col_expr) operands.valid_col_ssa = cg_.EmitArithOperand(spec.valid_col_expr, "index");
  return operands;
}

TileStorageEmitter::AllocTileOperands TileStorageEmitter::EmitAllocTileOperands(const TileAllocSpec& spec,
                                                                                const ir::Span* span) {
  spec.CheckDeferredExtents(span);
  // A selected software-pipeline slot can have a static view type. Region
  // planning establishes this after storage preparation.
  auto operands = UsesSoftwarePipelineViewType(spec.tile_type)
                      ? EmitTileValidShapeOperands(
                            spec.WithTypeString(GetViewTileBufTypeStringFromTileType(spec.tile_type)))
                      : EmitTileValidShapeOperands(spec);
  switch (spec.addr_kind) {
    case TileAllocSpec::AddrKind::kMemRefByteOffset:
      if (auto offset = As<ir::ConstInt>(spec.byte_offset_expr)) {
        operands.addr_ssa = cg_.GetOrEmitConstant(offset->value_, DataType::INT64);
      } else {
        operands.addr_ssa = EmitTileByteAddress(spec.byte_offset_expr);
      }
      break;
    case TileAllocSpec::AddrKind::kMxScaleDerived:
      INTERNAL_CHECK(span) << "Internal error: MX scale allocation requires its definition span";
      operands.addr_ssa = EmitMxScaleAddress(spec.mx_payload_var, *span);
      break;
    case TileAllocSpec::AddrKind::kNone:
      break;
  }
  return operands;
}

void TileStorageEmitter::EmitAllocTileForVar(const ir::VarPtr& tile_var,
                                             const std::shared_ptr<const ir::TileType>& tile_type) {
  auto var_key = cg_.GetVarKey(tile_var);
  if (!emitted_tile_alloc_vars_.insert(var_key).second) {
    return;
  }

  auto mlir_it = cg_.fs_->core.var_to_mlir.find(var_key);
  INTERNAL_CHECK_SPAN(mlir_it != cg_.fs_->core.var_to_mlir.end(), tile_var->span_)
      << "Tile var " << tile_var->name_hint_ << " not found in fs_->core.var_to_mlir";
  std::string tile_buf = mlir_it->second;

  // Views derived from caller-owned Vec Tiles retain the parameter backing.
  // Their view operation materializes a typed SSA view; allocating here would
  // silently redirect a later reg.load/store to compiler-owned storage.
  if (IsParameterBackedTile(tile_type)) return;

  // In PTOAS mode several vars may share one handle (in-place aliasing); emit
  // the alloc_tile only once per handle so the shared buffer has a single def.
  if (IsTileViewName(tile_buf) || !MarkEmittedAllocName(tile_buf)) {
    return;
  }
  tile_alloc_scope_[tile_buf] = tile_alloc_scope_stack_.back();

  // A slot of a declared multi-slot allocation is taken from its region rather
  // than allocated: one `pto.alloc_multi_tile` backs all N, and this use selects
  // one. Allocations with no eligible region keep ordinary addressed alloc_tile
  // lowering. An unsupported unaddressed declaration has already been rejected
  // by MultiBufferEmitter::PlanRegions.
  INTERNAL_CHECK_SPAN(tile_storage_plan_, tile_var->span_)
      << "Internal error: alloc_tile requires a tile storage plan";
  const auto* entry = tile_storage_plan_->FindTileVarAlloc(tile_var.get());
  const auto& phis = tile_storage_plan_->if_return_tile_allocs;
  const auto phi = phis.find(tile_var.get());
  INTERNAL_CHECK_SPAN(entry || phi != phis.end(), tile_var->span_)
      << "Internal error: missing tile allocation plan for " << tile_var->name_hint_;
  const auto& spec = entry ? entry->alloc_spec : phi->second.logical_spec;
  if (!spec.mx_payload_var &&
      cg_.multi_buffer_emitter_->TryEmitMultiTileGet(tile_type, tile_buf, tile_var->span_)) {
    return;
  }
  const auto fields = EmitAllocTileOperands(spec, &tile_var->span_);

  std::ostringstream line;
  line << tile_buf << " = pto.alloc_tile";
  if (!fields.addr_ssa.empty()) line << " addr = " << fields.addr_ssa;
  if (!fields.valid_row_ssa.empty()) line << " valid_row = " << fields.valid_row_ssa;
  if (!fields.valid_col_ssa.empty()) line << " valid_col = " << fields.valid_col_ssa;
  line << " : " << fields.type_str;
  cg_.Emit(line.str());

  RegisterTileBufType(tile_buf, fields.type_str, tile_type);
  RegisterMutableTileName(tile_buf);
  // A loop-local alloc_tile initializes the descriptor on every iteration.
  // Track all Cube operand allocations so an update inside only one branch
  // cannot obscure the allocation-time definition on other paths.
  const auto space = tile_type->GetMemorySpace();
  if (space == ir::MemorySpace::Left || space == ir::MemorySpace::Right || space == ir::MemorySpace::Acc ||
      space == ir::MemorySpace::Bias) {
    cg_.tile_shape_verifier_->RecordTileShapeDefinition(tile_buf, ir::GetValidShape(tile_type));
  }
}

std::string TileStorageEmitter::EmitMxScaleAddress(const ir::VarPtr& data, const ir::Span& span) {
  const auto tile = As<ir::TileType>(data->GetType());
  const auto ref = tile->memref_.value_or(nullptr);
  const auto* mx = cg_.backend_->GetExtension<backend::AscendMxSpec>();
  CHECK_SPAN(mx, span) << "MX scale addressing requires an MX-capable backend";
  const auto shift = mx->scale_addr_shift;
  const auto name = cg_.LookupVarName(data);
  std::string address;
  if (ref && ref->byte_offset_ && !IsParameterBackedTile(tile) && !mx_scale_subview_data_.count(data.get()) &&
      !FindSubviewAncestor(name)) {
    if (auto offset = As<ir::ConstInt>(ref->byte_offset_)) {
      return cg_.GetOrEmitConstant(offset->value_ >> shift, DataType::INT64);
    }
    address = EmitTileByteAddress(ref->byte_offset_);
  } else {
    // A boxed L0 slice's descriptor holds its physical fractal address.
    CHECK_SPAN(HasDominatingTileDescriptor(name), span)
        << "Define the MX payload view before filling its corresponding scale tile";
    const auto side = tile->GetMemorySpace() == ir::MemorySpace::Left ? "left" : "right";
    const auto ptr_type = "!pto.ptr<" + cg_.GetTypeString(tile->dtype_) + ", " + side + ">";
    const auto ptr = cg_.NewTemp();
    cg_.Emit(ptr + " = pto.tile_buf_addr " + name + " : " + cg_.GetExprTypeAnnotation(data) + " -> " +
             ptr_type);
    address = cg_.NewTemp();
    cg_.Emit(address + " = pto.castptr " + ptr + " : " + ptr_type + " -> i64");
  }
  const auto result = cg_.NewTemp();
  cg_.Emit(result + " = arith.shrui " + address + ", " + cg_.GetOrEmitConstant(shift, DataType::INT64) +
           " : i64");
  return result;
}

std::string TileStorageEmitter::GetTileBufForMemRef(const ir::MemRefPtr& memref) const {
  INTERNAL_CHECK(memref != nullptr) << "Internal error: null MemRef passed to GetTileBufForMemRef";
  auto it = memref_to_mlir_.find(memref->base_.get());
  INTERNAL_CHECK_SPAN(it != memref_to_mlir_.end(), memref->span_)
      << "Internal error: no MLIR mapping for MemRef base '" << memref->base_->name_hint_ << "'";
  return it->second;
}

bool TileStorageEmitter::IsParameterBackedTile(const std::shared_ptr<const ir::TileType>& tile_type) const {
  // Pipe-owned handles can legitimately omit MemRef; they are not Tile
  // parameters and must continue through their existing handle-based path.
  if (!tile_storage_plan_ || !tile_type || !tile_type->memref_) return false;
  auto memref = *tile_type->memref_;
  return memref && tile_storage_plan_->IsParameterBackedBase(memref->base_.get());
}

std::string TileStorageEmitter::AllocNewTileBuf(const std::string& tile_buf_type_string,
                                                const std::string& name_hint, const std::string& addr_ssa,
                                                const std::string& valid_row_ssa,
                                                const std::string& valid_col_ssa) {
  std::string name = cg_.NewNamedTemp(name_hint);
  extra_alloc_tiles_.push_back(
      ExtraAllocTile{name, tile_buf_type_string, addr_ssa, valid_row_ssa, valid_col_ssa});
  ssa_to_tile_buf_type_[name] = tile_buf_type_string;
  // Head declarations are ordinary allocations too; branch producers may
  // reuse this handle without going through EmitAllocTileForVar again.
  RegisterMutableTileName(name);
  tile_alloc_scope_[name] = 0;
  return name;
}

std::string TileStorageEmitter::TryGetSharedTileBufHandle(
    const std::shared_ptr<const ir::TileType>& tile_type, const std::string& expected_type,
    const ir::VarPtr& then_value, const ir::VarPtr& else_value) const {
  if (cg_.emit_tile_addr_ || !tile_storage_plan_ || !tile_type || !tile_type->memref_.has_value()) {
    return "";
  }
  auto memref = ir::GetDefinedMemRef(tile_type);
  const std::string ident = MemRefIdentityKey(memref);
  const auto& groups = tile_storage_plan_->identity_to_group;
  const auto it = groups.find(ident);
  if (it == groups.end()) return "";
  const auto& canonical = storage_group_names_[it->second];
  // A mixed-type identity must never re-type the shared SSA. A view also
  // requires exact common yield identity, rather than just shared storage.
  // Its definition must dominate this if: function-wide emitted-name dedup
  // contains allocations from completed sibling regions, which cannot be reused.
  // Before declaration, the pre-populated type may come from another alias.
  if (tile_storage_plan_->IsMixedTypeIdentity(ident) || HasViewInScope(canonical)) {
    const auto memory_space = tile_type->GetMemorySpace();
    if (!memory_space.has_value()) return "";
    // InitMemRef may inherit only the then arm's storage. That does not prove
    // the else arm aliases it: reusing an independently live outer tile here
    // would let a re-pointed else producer overwrite that outer value.
    // A shared binding also cannot change address spaces across the merge.
    std::string shared_handle;
    for (const auto& value : {then_value, else_value}) {
      if (!value) return "";
      auto value_tile = As<ir::TileType>(value->GetType());
      if (!value_tile || value_tile->GetMemorySpace() != memory_space || !value_tile->memref_.has_value() ||
          MemRefIdentityKey(ir::GetDefinedMemRef(value_tile)) != ident) {
        return "";
      }
      auto source = cg_.fs_->core.var_to_mlir.find(cg_.GetVarKey(value));
      if (source == cg_.fs_->core.var_to_mlir.end()) return "";
      if (shared_handle.empty()) {
        shared_handle = source->second;
      } else if (shared_handle != source->second) {
        return "";
      }
    }
    // A previous merge may have rejected the identity's canonical sibling
    // allocation and bound its result to a new head handle. Follow the actual
    // common yield binding; the identity map can still name that rejected handle.
    if (!HasDominatingTileDescriptor(shared_handle) || GetSSATileBufType(shared_handle) != expected_type) {
      return "";
    }
    return shared_handle;
  }
  return canonical;
}

bool TileStorageEmitter::HasDominatingTileDescriptor(const std::string& name) const {
  const auto alloc_scope = tile_alloc_scope_.find(name);
  const auto view_scope = tile_view_scope_.find(name);
  return (alloc_scope != tile_alloc_scope_.end() && active_tile_alloc_scopes_.count(alloc_scope->second)) ||
         (view_scope != tile_view_scope_.end() && active_tile_alloc_scopes_.count(view_scope->second));
}

void TileStorageEmitter::DeclareTileBufAtHead(const std::string& ssa_name, const TileAllocSpec& spec,
                                              const ir::Span& span) {
  // Both arms may yield the same dominating view. Its SSA is already defined
  // by the view op; reuse it without staging a second alloc_tile or copying it.
  if (HasViewInScope(ssa_name)) {
    INTERNAL_CHECK_SPAN(HasDominatingTileDescriptor(ssa_name), span)
        << "Internal error: shared view must dominate if";
    return;
  }
  if (!MarkEmittedAllocName(ssa_name)) {
    return;  // already declared — in the head, or inline earlier in the body
  }
  const auto fields = EmitAllocTileOperands(spec, &span);
  extra_alloc_tiles_.push_back(
      ExtraAllocTile{ssa_name, fields.type_str, fields.addr_ssa, fields.valid_row_ssa, fields.valid_col_ssa});
  RegisterTileBufType(ssa_name, fields.type_str, fields.tile_type);
  RegisterMutableTileName(ssa_name);
  tile_alloc_scope_[ssa_name] = 0;
}

void TileStorageEmitter::SetCurrentResultBuf(const std::string& buf) { current_result_buf_ = buf; }

void TileStorageEmitter::RegisterTileBufType(const std::string& ssa_name, const std::string& type_string,
                                             const std::shared_ptr<const ir::TileType>& tile_type) {
  ssa_to_tile_buf_type_[ssa_name] = type_string;
  if (tile_type) ssa_to_tile_type_[ssa_name] = tile_type;
}

std::string TileStorageEmitter::GetSSATileBufType(const std::string& ssa_name) const {
  auto it = ssa_to_tile_buf_type_.find(ssa_name);
  return it != ssa_to_tile_buf_type_.end() ? it->second : std::string{};
}

void TileStorageEmitter::RegisterTileViewName(const std::string& ssa_name,
                                              const std::string& reshape_source) {
  if (cg_.cross_core_emitter_->FindC2VView(reshape_source)) {
    const auto target = ssa_to_tile_type_.find(ssa_name);
    if (target != ssa_to_tile_type_.end()) {
      const auto& layout = target->second->tile_view_;
      if (!layout ||
          (layout->blayout == ir::TileLayout::row_major && layout->slayout == ir::TileLayout::none_box &&
           layout->compact == ir::CompactMode::null)) {
        cg_.cross_core_emitter_->PropagateC2VView(ssa_name, reshape_source);
      }
    }
  }
  // Fresh views define SSA descriptors but are not alloc_tile declarations.
  // Keep their dominance separate so allocation hoisting cannot redeclare a
  // view at the function head. Address-backed views keep their alloc scope.
  if (!tile_alloc_scope_.count(ssa_name)) {
    tile_view_scope_.try_emplace(ssa_name, tile_alloc_scope_stack_.back());
  }
  const auto source = tile_view_names_.find(reshape_source);
  tile_view_names_[ssa_name] = source != tile_view_names_.end()
                                   ? source->second
                                   : (reshape_source.empty() ? ssa_name : reshape_source);
}

bool TileStorageEmitter::IsTileViewName(const std::string& ssa_name) const {
  return tile_view_names_.count(ssa_name) > 0;
}

void TileStorageEmitter::RegisterMutableTileName(const std::string& ssa_name) {
  mutable_tile_names_.insert(ssa_name);
}

bool TileStorageEmitter::IsMutableTileName(const std::string& ssa_name) const {
  return mutable_tile_names_.count(ssa_name) > 0;
}

void TileStorageEmitter::RegisterTpopTileName(const std::string& ssa_name, int c2v_pipe) {
  tpop_tile_names_.insert(ssa_name);
  auto type = ssa_to_tile_type_.find(ssa_name);
  if (c2v_pipe >= 0 && cg_.vf_emitter_->IsSeparateVF() && type != ssa_to_tile_type_.end()) {
    const auto layout = ir::tile_view_semantics::GetEffectiveTileView(*type->second);
    if (layout.blayout == ir::TileLayout::row_major && layout.slayout == ir::TileLayout::none_box &&
        layout.compact == ir::CompactMode::null) {
      cg_.cross_core_emitter_->RegisterTpopView(ssa_name, c2v_pipe);
    }
  }
}

bool TileStorageEmitter::IsLocallyBoundTileName(const std::string& ssa_name) const {
  const auto root = StorageOrigin(ssa_name);
  return IsMutableTileName(root) || tpop_tile_names_.count(root) > 0 ||
         locally_bound_subview_names_.count(root) > 0;
}

std::string TileStorageEmitter::EnsureTileView(
    const std::string& source, const std::string& source_type,
    const std::shared_ptr<const ir::TileType>& tile_type, const std::string& name_hint,
    std::optional<std::pair<std::string, std::string>> mutable_valid_shape) {
  const std::string view_type = mutable_valid_shape ? GetTileBufTypeStringFromTileType(tile_type)
                                                    : GetViewTileBufTypeStringFromTileType(tile_type);
  // Equal dynamic types can still have independent live validity. Never reuse
  // the source when initializing a mutable alias (e.g. fillpad's output).
  if (!mutable_valid_shape && source_type == view_type) return source;
  const std::string view = cg_.NewNamedTemp(name_hint);
  RegisterTileBufType(view, view_type, tile_type);
  RegisterTileViewName(view, source);
  cg_.Emit(view + " = pto.treshape " + source +
           (source_type.empty() ? "" : " : " + source_type + " -> " + view_type));
  if (mutable_valid_shape) {
    // TRESHAPE copies the address only; initialize the fresh handle's dynamic
    // valid extents without mutating the source's metadata.
    RegisterMutableTileName(view);
    cg_.Emit("pto.set_validshape " + view + ", " + mutable_valid_shape->first + ", " +
             mutable_valid_shape->second + " : " + view_type);
  }
  return view;
}

PTOCodegen::TupleOutput TileStorageEmitter::PrepareTileDestination(const ir::VarPtr& var,
                                                                   const std::string& storage,
                                                                   const std::string& op_name) {
  const auto tile_type = ir::As<ir::TileType>(var->GetType());
  INTERNAL_CHECK_SPAN(tile_type, var->span_) << "Internal error: tile destination requires a TileType";
  PTOCodegen::TupleOutput output{storage, GetSSATileBufType(storage), var, tile_type};
  if (cg_.emit_tile_addr_) return output;

  const auto actual = ssa_to_tile_type_.find(storage);
  INTERNAL_CHECK_SPAN(actual != ssa_to_tile_type_.end(), var->span_)
      << "Internal error: missing physical type for tile destination " << storage;
  const auto src = ExtractTileTypeInfo(*actual->second, cg_.GetTypeString(actual->second->dtype_));
  const auto dst = ExtractTileTypeInfo(*tile_type, cg_.GetTypeString(tile_type->dtype_));
  const bool same_space = actual->second->GetMemorySpace() == tile_type->GetMemorySpace();
  // An alloc carries runtime valid operands while a view can have static valid
  // dimensions. Padding is produced by fillpad itself. Neither difference means
  // that a correctly shaped destination needs another reinterpretation.
  if (same_space && src.dtype_str == dst.dtype_str && src.rows == dst.rows && src.cols == dst.cols &&
      src.blayout == dst.blayout && src.slayout == dst.slayout && src.fractal == dst.fractal &&
      src.compact == dst.compact) {
    return output;
  }

  // Packed FP4 can reuse an identical descriptor, but PTOAS cannot treshape
  // to or from the packed dtype. Address-backed aliases returned above.
  CHECK_SPAN(!actual->second->dtype_.IsPackedFp4() && !tile_type->dtype_.IsPackedFp4(), var->span_)
      << op_name << ": FP4E2M1X2 tile aliases require PYPTO or DSA_RP addressed memory; "
      << "PTOAS does not support packed-FP4 tile treshape";

  // Mirror the storage constraints of PTOAS treshape.
  const __int128 src_bits = static_cast<__int128>(src.rows) * src.cols * actual->second->dtype_.GetBit();
  const __int128 dst_bits = static_cast<__int128>(dst.rows) * dst.cols * tile_type->dtype_.GetBit();
  const bool src_boxed = src.slayout != ir::TileLayout::none_box;
  const bool dst_boxed = dst.slayout != ir::TileLayout::none_box;
  CHECK_SPAN(same_space && src_bits == dst_bits && src_boxed == dst_boxed, var->span_)
      << op_name << " in PTOAS codegen cannot reinterpret shared destination storage from " << output.type_str
      << " to " << GetTileBufTypeStringFromTileType(tile_type);
  const auto view = ir::tile_view_semantics::GetEffectiveTileView(*tile_type);
  CHECK_SPAN(!view.valid_shape.empty() &&
                 std::all_of(view.valid_shape.begin(), view.valid_shape.end(),
                             [](const ir::ExprPtr& dim) { return ir::As<ir::ConstInt>(dim) != nullptr; }),
             var->span_)
      << op_name
      << " in PTOAS codegen requires compile-time static valid_shape on the destination "
         "when reinterpreting a shared buffer";
  // Emit in the current region and bind only this result at its definition.
  // A global storage->view cache could leak a branch-local SSA into a sibling
  // branch or the continuation. The canonical storage binding stays unchanged.
  output.name = EnsureTileView(storage, output.type_str, tile_type, "dst_view");
  output.type_str = GetSSATileBufType(output.name);
  return output;
}

void TileStorageEmitter::RegisterSubviewMaterialization(const std::string& subview_ssa,
                                                        const PTOCodegen::SubviewMaterializationInfo& info) {
  subview_materializations_[subview_ssa] = info;
  // Definitions precede uses, so cache contiguous ancestry as each subview is
  // emitted. Cropping columns across multiple rows retains the parent's pitch;
  // reshaping that descriptor to the packed window size is illegal in PTOAS.
  // Requiring the parent to be eligible keeps a later full-width child from
  // hiding a strided ancestor, without repeatedly walking the chain or merging
  // distinct offsets in tile_view_names (which would break alias checks).
  const bool contiguous = info.view_rows == 1 || (info.source_cols > 0 && info.view_cols == info.source_cols);
  // A flattened VF address can describe dense windows with a known start.
  // Preserve the receive itself so aliases use the same symbolic VMI pointer.
  if (contiguous && info.source_cols > 0 && cg_.cross_core_emitter_->FindC2VView(info.source_ssa)) {
    const auto row = As<ir::ConstInt>(info.row_offset);
    const auto col = As<ir::ConstInt>(info.col_offset);
    int64_t elements;
    if (row && col && row->value_ >= 0 && col->value_ >= 0 &&
        !__builtin_mul_overflow(row->value_, info.source_cols, &elements) &&
        !__builtin_add_overflow(elements, col->value_, &elements)) {
      const auto& type = ssa_to_tile_type_.at(info.source_ssa);
      auto bytes = ir::storage_size::StaticLogicalOffsetToByte(elements, type->dtype_);
      if (bytes && *bytes <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        cg_.cross_core_emitter_->RecordC2VViewOffset(subview_ssa, info.source_ssa,
                                                     static_cast<int64_t>(*bytes));
      }
    }
  }
  if (contiguous && IsLocallyBoundTileName(info.source_ssa)) {
    locally_bound_subview_names_.insert(subview_ssa);
  } else {
    locally_bound_subview_names_.erase(subview_ssa);
  }
}

PTOCodegen::SubviewMaterializationInfo* TileStorageEmitter::GetSubviewMaterialization(
    const std::string& subview_ssa) {
  auto it = subview_materializations_.find(subview_ssa);
  return it != subview_materializations_.end() ? &it->second : nullptr;
}

const PTOCodegen::SubviewMaterializationInfo* TileStorageEmitter::GetSubviewMaterialization(
    const std::string& subview_ssa) const {
  auto it = subview_materializations_.find(subview_ssa);
  return it != subview_materializations_.end() ? &it->second : nullptr;
}

const PTOCodegen::SubviewMaterializationInfo* TileStorageEmitter::FindSubviewAncestor(
    const std::string& ssa_name) const {
  if (const auto* view = GetSubviewMaterialization(ssa_name)) return view;
  // RegisterTileViewName tracks the original SSA through zero-copy reshape
  // chains, including fixed-address reshapes whose own alloc_tile is emitted.
  // Keep the regular materialization lookup exact; consumers that need the
  // ancestor's pitch must opt in to following this alias.
  const auto origin = tile_view_names_.find(ssa_name);
  return origin == tile_view_names_.end() ? nullptr : GetSubviewMaterialization(origin->second);
}

bool TileStorageEmitter::HasPhysicalSubviewBacking(const std::string& ssa_name) const {
  if (FindSubviewAncestor(ssa_name) || subview_ssas_.count(ssa_name)) return true;
  const auto origin = tile_view_names_.find(ssa_name);
  return origin != tile_view_names_.end() && subview_ssas_.count(origin->second) > 0;
}

std::vector<ir::VarPtr> TileStorageEmitter::ResolveTupleResultElements(const ir::VarPtr& tuple_var,
                                                                       size_t arity) const {
  INTERNAL_CHECK(tuple_var) << "Internal error: ResolveTupleResultElements requires non-null tuple_var";
  std::vector<ir::VarPtr> elements(arity, nullptr);
  const auto it = tuple_element_index_.find(tuple_var.get());
  if (it == tuple_element_index_.end()) return elements;
  const size_t resolved = std::min(arity, it->second.size());
  std::copy_n(it->second.begin(), resolved, elements.begin());
  return elements;
}

std::vector<ir::VarPtr> TileStorageEmitter::ResolveTupleResultElements(const ir::CallPtr& op) const {
  INTERNAL_CHECK(op && op->op_)
      << "Internal error: ResolveTupleResultElements requires a call with an operator";
  const auto& entry = ir::OpRegistry::GetInstance().GetEntry(op->op_->name_);
  const size_t arity = entry.GetOutputArity();
  INTERNAL_CHECK_SPAN(arity > 1, op->span_)
      << "Internal error: '" << op->op_->name_ << "' has output arity " << arity
      << "; only a multi-output operator has tuple elements to resolve";
  return ResolveTupleResultElements(CurrentResultVar(), arity);
}

std::vector<PTOCodegen::TupleOutput> TileStorageEmitter::PrepareTupleOutputs(const ir::CallPtr& op) {
  const auto element_vars = ResolveTupleResultElements(op);
  std::vector<PTOCodegen::TupleOutput> outputs;
  outputs.reserve(element_vars.size());
  for (size_t i = 0; i < element_vars.size(); ++i) {
    // The hardware writes every destination whether or not the program reads it,
    // so a missing binding is not "an output nobody wanted" — it is a buffer the
    // intrinsic is about to scribble into with no allocation behind it.
    INTERNAL_CHECK_SPAN(element_vars[i], op->span_)
        << "Internal error: '" << op->op_->name_ << "' output " << i << " has no `<var> = tuple[" << i
        << "]` binding to name its destination";
    auto tile_type = ir::GetTileTypeWithMemRef(element_vars[i]->GetType());
    INTERNAL_CHECK_SPAN(tile_type, element_vars[i]->span_)
        << "Internal error: '" << op->op_->name_ << "' output " << i
        << " must have TileType with MemRef set by InitMemRef";
    // Eagerly allocate: the destinations are written by this instruction, before
    // the `<var> = tuple[i]` AssignStmts that would otherwise emit them. The
    // emission is idempotent, so those AssignStmts then skip re-emitting.
    EmitAllocTileForVar(element_vars[i], tile_type);
    auto destination =
        PrepareTileDestination(element_vars[i], cg_.GetVarName(element_vars[i]), op->op_->name_);
    cg_.BindVarToMlir(element_vars[i], destination.name);
    outputs.push_back(std::move(destination));
  }
  return outputs;
}

void TileStorageEmitter::BindVarToMemRef(const ir::VarPtr& var, const ir::Var* base_ptr) {
  var_to_memref_[cg_.GetVarKey(var)] = base_ptr;
}

std::string TileStorageEmitter::GetTileBufTypeString(const ir::Var* base_ptr) const {
  INTERNAL_CHECK(base_ptr != nullptr) << "Internal error: null base_ptr passed to GetTileBufTypeString";
  INTERNAL_CHECK_SPAN(tile_storage_plan_, base_ptr->span_)
      << "Internal error: tile type lookup by MemRef requires a tile storage plan";
  const auto& types = tile_storage_plan_->memref_to_tile_type;
  auto tile_it = types.find(base_ptr);
  INTERNAL_CHECK_SPAN(tile_it != types.end(), base_ptr->span_)
      << "Internal error: missing tile type for base Ptr '" << base_ptr->name_hint_ << "'";
  auto memory_space = tile_it->second->GetMemorySpace();
  INTERNAL_CHECK_SPAN(memory_space.has_value(), base_ptr->span_)
      << "Internal error: tile type must have memory_space";

  std::string loc = MemorySpaceToMLIR(*memory_space);
  auto c = ExtractTileTypeInfo(*tile_it->second, cg_.GetTypeString(tile_it->second->dtype_));
  return FormatTileBufTypeString(loc, c.dtype_str, c.rows, c.cols, c.blayout, c.slayout, c.fractal, c.pad,
                                 c.compact, c.v_row, c.v_col, c.v_row_dynamic, c.v_col_dynamic);
}

bool TileStorageEmitter::UsesSoftwarePipelineViewType(const ir::TileTypePtr& tile) const {
  return cg_.emit_tile_addr_ && tile_storage_plan_ && tile_storage_plan_->has_software_pipeline_slots &&
         cg_.multi_buffer_emitter_->GetRegion(tile->memref_.value_or(nullptr));
}

std::string TileStorageEmitter::GetTileBufTypeStringFromTileType(
    const std::shared_ptr<const ir::TileType>& tile_type) const {
  INTERNAL_CHECK(tile_type) << "Internal error: tile_type must not be null";
  // Planned slot views have no valid-shape constructor operands, so their
  // types carry the proven static extent. Unsupported regions fall back to
  // ordinary alloc_tile handles, which need dynamic validity for set_validshape.
  if (UsesSoftwarePipelineViewType(tile_type)) {
    return GetViewTileBufTypeStringFromTileType(tile_type);
  }
  auto memory_space = tile_type->GetMemorySpace();
  INTERNAL_CHECK(memory_space.has_value()) << "Internal error: tile_type must have memory_space";

  std::string loc = MemorySpaceToMLIR(*memory_space);
  auto c = ExtractTileTypeInfo(*tile_type, cg_.GetTypeString(tile_type->dtype_));
  return FormatTileBufTypeString(loc, c.dtype_str, c.rows, c.cols, c.blayout, c.slayout, c.fractal, c.pad,
                                 c.compact, c.v_row, c.v_col, c.v_row_dynamic, c.v_col_dynamic);
}

std::string TileStorageEmitter::GetViewTileBufTypeStringFromTileType(
    const std::shared_ptr<const ir::TileType>& tile_type) const {
  INTERNAL_CHECK(tile_type) << "Internal error: tile_type must not be null";
  auto memory_space = tile_type->GetMemorySpace();
  INTERNAL_CHECK(memory_space.has_value()) << "Internal error: tile_type must have memory_space";

  auto c = SlotTileComponents(tile_type, cg_.GetTypeString(tile_type->dtype_), true);
  return FormatTileBufTypeString(MemorySpaceToMLIR(*memory_space), c.dtype_str, c.rows, c.cols, c.blayout,
                                 c.slayout, c.fractal, c.pad, c.compact, c.v_row, c.v_col, c.v_row_dynamic,
                                 c.v_col_dynamic);
}

std::string TileStorageEmitter::GetCurrentResultTileBufTypeString() const {
  // A planned slot view can have a more specific type than its backing allocation.
  if (!current_result_buf_.empty()) {
    auto ssa_it = ssa_to_tile_buf_type_.find(current_result_buf_);
    if (ssa_it != ssa_to_tile_buf_type_.end()) {
      return ssa_it->second;
    }
  }
  if (current_result_tile_type_) {
    if (const auto& memref = current_result_tile_type_->memref_) {
      // A reserved Mat base is untyped and may back several different views.
      // Before a subview defines its SSA value, use its own descriptor.
      if (tile_storage_plan_ && tile_storage_plan_->IsReservedMat(current_result_tile_type_)) {
        return GetTileBufTypeStringFromTileType(current_result_tile_type_);
      }
      return GetTileBufTypeString((*memref)->base_.get());
    }
  }
  return "";
}

std::string TileStorageEmitter::GetCurrentResultTileBufTypeStringFromTileType() const {
  if (current_result_tile_type_ && current_result_tile_type_->memref_.has_value()) {
    return GetTileBufTypeStringFromTileType(current_result_tile_type_);
  }
  return "";
}

std::shared_ptr<const ir::TileType> TileStorageEmitter::GetCurrentResultTileType() const {
  return CurrentResultTileType();
}

std::pair<std::string, std::string> TileStorageEmitter::GetCurrentResultTpopValidShapeOperands(
    bool include_full_extent) {
  if (!current_result_tile_type_) {
    return {"", ""};
  }

  const auto& tile_view = current_result_tile_type_->tile_view_;
  if (!tile_view && !include_full_extent) {
    return {"", ""};
  }

  ExprPtr valid_row_expr;
  ExprPtr valid_col_expr;
  bool has_dynamic_valid_shape = false;
  if (tile_view && !tile_view->valid_shape.empty() && tile_view->valid_shape[0]) {
    valid_row_expr = tile_view->valid_shape[0];
    has_dynamic_valid_shape = !As<ir::ConstInt>(valid_row_expr);
  }
  if (tile_view && tile_view->valid_shape.size() >= 2 && tile_view->valid_shape[1]) {
    valid_col_expr = tile_view->valid_shape[1];
    has_dynamic_valid_shape = has_dynamic_valid_shape || !As<ir::ConstInt>(valid_col_expr);
  }
  bool valid_shape_matches_shape = !valid_row_expr && !valid_col_expr;
  if (valid_row_expr && valid_col_expr) {
    const auto& shape = current_result_tile_type_->shape_;
    ExprPtr shape_row_expr;
    ExprPtr shape_col_expr;
    if (shape.size() >= 2) {
      shape_row_expr = shape[0];
      shape_col_expr = shape[1];
    } else if (shape.size() == 1) {
      shape_row_expr = std::make_shared<ir::ConstInt>(1, DataType::INDEX, ir::Span::unknown());
      shape_col_expr = shape[0];
    }
    valid_shape_matches_shape =
        IsSameDimExpr(valid_row_expr, shape_row_expr) && IsSameDimExpr(valid_col_expr, shape_col_expr);
  }
  if (!include_full_extent && !has_dynamic_valid_shape && valid_shape_matches_shape) {
    return {"", ""};
  }

  auto cast_scalar_to_index = [&](const std::string& ssa, const ScalarType* scalar_type) -> std::string {
    bool is_integer_or_index = scalar_type->dtype_.IsInt() || scalar_type->dtype_ == DataType::INDEX;
    CHECK(is_integer_or_index && scalar_type->dtype_.GetBit() != 1)
        << "tpop valid_shape operand must be integer or index type, got "
        << cg_.GetTypeString(scalar_type->dtype_);
    if (scalar_type->dtype_ == DataType::INDEX) {
      return ssa;
    }
    std::string idx = cg_.NewTemp();
    std::string src_type = cg_.GetTypeString(scalar_type->dtype_);
    cg_.Emit(idx + " = arith.index_cast " + ssa + " : " + src_type + " to index");
    return idx;
  };

  auto get_index_operand = [&](const ExprPtr& expr, size_t dim_idx) -> std::string {
    if (expr) {
      if (auto const_int = As<ir::ConstInt>(expr)) {
        return cg_.GetOrEmitConstant(const_int->value_, DataType::INDEX);
      }
      std::string ssa = cg_.GetExprAsCode(expr);
      if (auto scalar_type = As<ScalarType>(expr->GetType())) {
        return cast_scalar_to_index(ssa, scalar_type.get());
      }
      return ssa;
    }

    const auto& shape = current_result_tile_type_->shape_;
    ExprPtr shape_dim;
    if (shape.size() >= 2 && dim_idx < shape.size()) {
      shape_dim = shape[dim_idx];
    } else if (shape.size() == 1) {
      if (dim_idx == 0) {
        return cg_.GetOrEmitConstant(static_cast<int64_t>(1), DataType::INDEX);
      }
      shape_dim = shape[0];
    }
    INTERNAL_CHECK(shape_dim) << "Internal error: tpop result tile type is missing shape dim " << dim_idx;
    if (auto const_int = As<ir::ConstInt>(shape_dim)) {
      return cg_.GetOrEmitConstant(const_int->value_, DataType::INDEX);
    }
    std::string ssa = cg_.GetExprAsCode(shape_dim);
    if (auto scalar_type = As<ScalarType>(shape_dim->GetType())) {
      return cast_scalar_to_index(ssa, scalar_type.get());
    }
    return ssa;
  };

  return {get_index_operand(valid_row_expr, 0), get_index_operand(valid_col_expr, 1)};
}

}  // namespace pypto::codegen
