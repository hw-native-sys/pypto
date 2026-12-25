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

#ifndef SRC_CODEGEN_PTO_PTO_TILE_STORAGE_PLAN_H_
#define SRC_CODEGEN_PTO_PTO_TILE_STORAGE_PLAN_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/span.h"
#include "pypto/ir/type.h"

namespace pypto::codegen {

// Equal constant offsets compare by value. Symbolic offsets retain IR identity.
std::string MemRefIdentityKey(const ir::MemRefPtr& memref);
bool ShareOneMemRefWindow(const ir::TileTypePtr& lhs, const ir::TileTypePtr& rhs);

std::optional<bool> StaticWindowEmptiness(const std::vector<ir::ExprPtr>& extents);

template <typename Key>
void RecordWindowEmptiness(std::map<Key, std::optional<bool>>& updates, const Key& key,
                           const std::vector<ir::ExprPtr>& shape) {
  const auto empty = StaticWindowEmptiness(shape);
  auto [it, inserted] = updates.emplace(key, empty);
  if (!inserted && it->second != empty) it->second = std::nullopt;
}

struct TileAllocSpec {
  enum class AddrKind { kNone, kMemRefByteOffset, kMxScaleDerived };
  ir::TileTypePtr tile_type;
  std::string type_str;
  bool has_dynamic_valid_shape = false;
  ir::ExprPtr valid_row_expr;
  ir::ExprPtr valid_col_expr;
  AddrKind addr_kind = AddrKind::kNone;
  ir::ExprPtr byte_offset_expr;
  ir::VarPtr mx_payload_var;
  // PrepareTileStorage defers extent validation until allocation emission to preserve diagnostic order.
  // Standalone PlanTileAllocSpec calls validate extents immediately by default.
  bool extents_validated = false;
  [[nodiscard]] TileAllocSpec WithTypeString(std::string view_type) const;
  void CheckDeferredExtents(const ir::Span* span) const;
};

TileAllocSpec PlanTileAllocSpec(const ir::TileTypePtr& tile_type, bool emit_tile_addr,
                                bool use_physical_valid_shape, const ir::VarPtr& mx_payload_var,
                                const ir::Span* span, bool validate_extents = true);

struct StorageGroup {
  std::string identity_key;
  ir::VarPtr representative_var;
  std::string canonical_type_str;
  bool has_mixed_types = false;
};

struct TileVarAllocEntry {
  ir::VarPtr var;
  ir::TileTypePtr tile_type;
  const ir::Var* base_ptr = nullptr;
  std::string identity_key;
  size_t storage_group_index = 0;  // Only used for address-less handles.
  bool is_parameter_backed = false;
  bool aliases_in_place_input = false;
  TileAllocSpec alloc_spec;
};

struct IfReturnTileAllocPlan {
  bool has_dynamic_valid_shape = false;
  TileAllocSpec logical_spec;
  TileAllocSpec head_alloc_spec;
};

// Owns IR references and storage decisions for one function. SSA names and
// region-local handle bindings are assigned later, in emission order.
struct TileStoragePlan {
  bool emit_tile_addr = false;
  bool has_software_pipeline_slots = false;
  std::set<const ir::Var*> parameter_backed_tile_bases;
  std::set<const ir::Var*> reserved_mat_bases;

  [[nodiscard]] bool IsReservedMat(const ir::TileTypePtr& tile) const {
    return tile && tile->memref_ && reserved_mat_bases.count((*tile->memref_)->base_.get());
  }
  std::map<const ir::Var*, TileAllocSpec> param_tile_allocs;
  std::vector<TileVarAllocEntry> tile_var_allocs;
  std::unordered_map<const ir::Var*, size_t> var_to_alloc_index;
  std::map<const ir::Var*, IfReturnTileAllocPlan> if_return_tile_allocs;
  std::vector<StorageGroup> storage_groups;
  std::unordered_map<std::string, size_t> identity_to_group;
  std::map<const ir::Var*, const ir::Var*> var_to_memref;
  std::map<const ir::Var*, ir::TileTypePtr> memref_to_tile_type;
  std::set<const ir::Var*> ffts_workspace_vars;
  std::map<uint8_t, std::optional<bool>> valid_shape_update_emptiness;

  [[nodiscard]] const TileVarAllocEntry* FindTileVarAlloc(const ir::Var* var) const;
  [[nodiscard]] const StorageGroup* FindStorageGroup(const std::string& identity_key) const;
  [[nodiscard]] bool IsMixedTypeIdentity(const std::string& identity_key) const;
  [[nodiscard]] bool IsParameterBackedBase(const ir::Var* base_ptr) const;
  [[nodiscard]] std::string Dump() const;
};

// Codegen supplies its target dtype check before rendering any descriptor.
// Standalone IR clients can prepare plans without a configured backend.
TileStoragePlan PrepareTileStorage(const ir::Function& func, bool emit_tile_addr,
                                   const std::map<const ir::Var*, ir::VarPtr>& mx_scale_payloads = {},
                                   const std::function<void(DataType)>& check_dtype = {});

}  // namespace pypto::codegen

#endif  // SRC_CODEGEN_PTO_PTO_TILE_STORAGE_PLAN_H_
