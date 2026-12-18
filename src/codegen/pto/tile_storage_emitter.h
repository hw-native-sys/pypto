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

#ifndef SRC_CODEGEN_PTO_TILE_STORAGE_EMITTER_H_
#define SRC_CODEGEN_PTO_TILE_STORAGE_EMITTER_H_

#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/span.h"
#include "pypto/ir/type.h"

namespace pypto::codegen {

struct TileAllocSpec;
struct TileStoragePlan;

// Binds a function's storage plan to emitted descriptors and tracks their lifetimes and aliases.
class TileStorageEmitter {
 public:
  explicit TileStorageEmitter(PTOCodegen& cg);

  void Reset();
  void SetPlan(TileStoragePlan plan);
  [[nodiscard]] bool HasPlan() const { return tile_storage_plan_ != nullptr; }
  [[nodiscard]] const TileStoragePlan& Plan() const { return *tile_storage_plan_; }
  void SetMxScaleSubviewData(std::set<const ir::Var*> data) { mx_scale_subview_data_ = std::move(data); }
  void SetTupleElementIndex(std::map<const ir::Var*, std::vector<ir::VarPtr>> index) {
    tuple_element_index_ = std::move(index);
  }
  void BindPlannedTileHandles();
  void EmitConstantTileOffsets();
  void EmitCallerOwnedTileParams(const ir::FunctionPtr& func);
  void EmitExtraAllocTiles();

  void EnterScope();
  void ExitScope();
  [[nodiscard]] bool HasViewInScope(const std::string& name) const {
    return tile_view_scope_.count(name) != 0;
  }
  bool MarkEmittedAllocName(const std::string& name) { return emitted_tile_alloc_names_.insert(name).second; }

  struct AllocTileOperands {
    std::string type_str;
    std::string addr_ssa;
    std::string valid_row_ssa;
    std::string valid_col_ssa;
    ir::TileTypePtr tile_type;
  };

  AllocTileOperands EmitAllocTileOperands(const TileAllocSpec& spec, const ir::Span* span);
  AllocTileOperands EmitTileValidShapeOperands(const TileAllocSpec& spec);
  void EmitAllocTileForVar(const ir::VarPtr& tile_var, const std::shared_ptr<const ir::TileType>& tile_type);
  [[nodiscard]] std::string AllocNewTileBuf(const std::string& tile_buf_type_string,
                                            const std::string& name_hint = "",
                                            const std::string& addr_ssa = "",
                                            const std::string& valid_row_ssa = "",
                                            const std::string& valid_col_ssa = "");

  /**
   * @brief The tile_buf handle already bound to the buffer `tile_type` denotes.
   *
   * Only meaningful under the PTOAS memory planner (`emit_tile_addr_ == false`),
   * where variables denoting the same buffer must share one handle because
   * there is no baked `addr` to alias through. Returns "" when addresses are
   * baked, when `tile_type` has no MemRef, or when no handle is bound yet. Mixed
   * view types can reuse a declared tile handle only when its declaration
   * dominates the current region, both branch yields already share it in the
   * result's known memory space, and its actual SSA type matches `expected_type`.
   */
  [[nodiscard]] std::string TryGetSharedTileBufHandle(const std::shared_ptr<const ir::TileType>& tile_type,
                                                      const std::string& expected_type,
                                                      const ir::VarPtr& then_value,
                                                      const ir::VarPtr& else_value) const;

  /// Whether the named allocation or view descriptor dominates the current region.
  [[nodiscard]] bool HasDominatingTileDescriptor(const std::string& name) const;

  /**
   * @brief Declare `ssa_name`'s `pto.alloc_tile` in the function head.
   *
   * The head prologue is rendered after the body and prepended, so a handle
   * declared here dominates every use — including uses inside `scf.if` branches
   * and reads after the region. Reuses the existing declaration when the
   * handle already has an `alloc_tile` or is a dominating view descriptor.
   */
  void DeclareTileBufAtHead(const std::string& ssa_name, const TileAllocSpec& spec, const ir::Span& span);

  std::string GetTileBufForMemRef(const ir::MemRefPtr& memref) const;
  [[nodiscard]] bool IsParameterBackedTile(const std::shared_ptr<const ir::TileType>& tile_type) const;
  void RegisterTileBufType(const std::string& ssa_name, const std::string& type_string,
                           const std::shared_ptr<const ir::TileType>& tile_type = nullptr);
  [[nodiscard]] std::string GetSSATileBufType(const std::string& ssa_name) const;

  [[nodiscard]] ir::TileTypePtr FindSSATileType(const std::string& name) const;
  [[nodiscard]] std::optional<std::string> LookupVarMemRefHandle(const ir::Var* key) const;
  [[nodiscard]] std::optional<std::string> LookupTileTypeAnnotation(const ir::VarPtr& var) const;
  void BindVarToMemRef(const ir::VarPtr& var, const ir::Var* base_ptr);
  [[nodiscard]] std::string StorageOrigin(const std::string& name) const;
  void RegisterTileViewName(const std::string& ssa_name, const std::string& reshape_source = "");
  [[nodiscard]] bool IsTileViewName(const std::string& ssa_name) const;
  void RegisterMutableTileName(const std::string& ssa_name);
  [[nodiscard]] bool IsMutableTileName(const std::string& ssa_name) const;
  void RegisterTpopTileName(const std::string& ssa_name, int c2v_pipe = -1);
  [[nodiscard]] bool IsLocallyBoundTileName(const std::string& ssa_name) const;
  [[nodiscard]] std::string GetTileBufTypeString(const ir::Var* base_ptr) const;
  [[nodiscard]] std::string GetTileBufTypeStringFromTileType(
      const std::shared_ptr<const ir::TileType>& tile_type) const;
  [[nodiscard]] std::string GetViewTileBufTypeStringFromTileType(
      const std::shared_ptr<const ir::TileType>& tile_type) const;

  void SetCurrentResult(const ir::VarPtr& var, const std::string& buf, const ir::TileTypePtr& type);
  void ClearCurrentResult();
  [[nodiscard]] const ir::VarPtr& CurrentResultVar() const { return current_result_var_; }
  [[nodiscard]] const std::string& CurrentResultBuf() const { return current_result_buf_; }
  [[nodiscard]] const ir::TileTypePtr& CurrentResultTileType() const { return current_result_tile_type_; }
  void SetCurrentResultBuf(const std::string& buf);
  [[nodiscard]] std::string GetCurrentResultTileBufTypeString() const;
  [[nodiscard]] std::string GetCurrentResultTileBufTypeStringFromTileType() const;
  [[nodiscard]] std::shared_ptr<const ir::TileType> GetCurrentResultTileType() const;
  [[nodiscard]] std::pair<std::string, std::string> GetCurrentResultTpopValidShapeOperands(
      bool include_full_extent = false);

  [[nodiscard]] PTOCodegen::TupleOutput PrepareTileDestination(const ir::VarPtr& var,
                                                               const std::string& storage,
                                                               const std::string& op_name);
  [[nodiscard]] std::string EnsureTileView(
      const std::string& source, const std::string& source_type,
      const std::shared_ptr<const ir::TileType>& tile_type, const std::string& name_hint,
      std::optional<std::pair<std::string, std::string>> mutable_valid_shape = std::nullopt);
  void RegisterSubviewMaterialization(const std::string& subview_ssa,
                                      const PTOCodegen::SubviewMaterializationInfo& info);
  [[nodiscard]] PTOCodegen::SubviewMaterializationInfo* GetSubviewMaterialization(
      const std::string& subview_ssa);
  [[nodiscard]] const PTOCodegen::SubviewMaterializationInfo* GetSubviewMaterialization(
      const std::string& subview_ssa) const;
  [[nodiscard]] const PTOCodegen::SubviewMaterializationInfo* FindSubviewAncestor(
      const std::string& ssa_name) const;
  [[nodiscard]] bool HasPhysicalSubviewBacking(const std::string& ssa_name) const;

  void MarkMultiBufferSubview(const std::string& name) { subview_ssas_.insert(name); }
  void RegisterMultiBufferTileBufType(const std::string& name, const std::string& type) {
    RegisterTileBufType(name, type);
  }

  [[nodiscard]] const std::map<const ir::Var*, ir::VarPtr>& TileAliases() const { return tile_aliases_; }
  void RecordTileAlias(const ir::Var* var, const ir::VarPtr& source) { tile_aliases_[var] = source; }
  void EraseTileAlias(const ir::Var* var) { tile_aliases_.erase(var); }
  void RecordTupleResultAliases(const ir::Var* var, std::vector<ir::ExprPtr> aliases) {
    tuple_result_aliases_[var] = std::move(aliases);
  }
  [[nodiscard]] const std::vector<ir::ExprPtr>* FindTupleResultAliases(const ir::Var* var) const;
  [[nodiscard]] std::vector<ir::VarPtr> ResolveTupleResultElements(const ir::VarPtr& tuple_var,
                                                                   size_t arity) const;
  [[nodiscard]] std::vector<ir::VarPtr> ResolveTupleResultElements(const ir::CallPtr& op) const;
  [[nodiscard]] std::vector<PTOCodegen::TupleOutput> PrepareTupleOutputs(const ir::CallPtr& op);

  void RecordExplicitPipeFlag() { has_explicit_pipe_flags_ = true; }
  void RecordManualBufferToken() { has_manual_buffer_tokens_ = true; }
  [[nodiscard]] bool HasExplicitPipeFlags() const { return has_explicit_pipe_flags_; }
  [[nodiscard]] bool HasManualBufferTokens() const { return has_manual_buffer_tokens_; }

 private:
  [[nodiscard]] bool UsesSoftwarePipelineViewType(const ir::TileTypePtr& tile) const;
  std::string EmitMxScaleAddress(const ir::VarPtr& data, const ir::Span& span);
  std::string EmitTileByteAddress(const ir::ExprPtr& offset);

  PTOCodegen& cg_;
  std::shared_ptr<const TileStoragePlan> tile_storage_plan_;  ///< Prepared only for Tile IR.
  std::map<const ir::Var*, std::string> memref_to_mlir_;      ///< keyed by base_ Ptr
  std::map<const ir::Var*, const ir::Var*> var_to_memref_;    ///< maps tile var → base_ Ptr
  /// Plain Tile assignments recorded while emitting the surrounding function.
  /// RegScope pre-scanning uses this provenance when an external alias is
  /// defined before the scope and therefore is outside its statement tree.
  std::map<const ir::Var*, ir::VarPtr> tile_aliases_;
  struct ExtraAllocTile {
    std::string name;
    std::string type_string;
    std::string addr_ssa;
    std::string valid_row_ssa;
    std::string valid_col_ssa;
  };
  std::vector<ExtraAllocTile> extra_alloc_tiles_;
  std::map<std::string, std::string> ssa_to_tile_buf_type_;
  // Original descriptor of each emitted tile SSA. ExtractTileTypeInfo applies
  // the same effective layout / packed-type rules as its declaration. Only
  // physical configuration is compared here: valid extents and padding have
  // operation-specific semantics and need not equal the logical result's.
  std::map<std::string, std::shared_ptr<const ir::TileType>> ssa_to_tile_type_;
  std::map<std::string, PTOCodegen::SubviewMaterializationInfo> subview_materializations_;
  /// Direct subview handles for multi-buffer slots, which have no slice materialization recipe.
  std::unordered_set<std::string> subview_ssas_;
  /// View SSA -> actual storage origin. Only full-span treshape inherits its
  /// source's origin; subviews stay distinct because their window can differ.
  /// This proves no-op copies without trusting IR MemRefs after phi rebinding.
  std::map<std::string, std::string> tile_view_names_;
  /// Handles whose runtime valid extents can be updated by pto.set_validshape.
  std::set<std::string> mutable_tile_names_;
  /// FIFO storage is borrowed, but a TPOP descriptor can root initialized views.
  std::set<std::string> tpop_tile_names_;
  /// Subview roots eligible for descriptor initialization, not general mutation.
  /// Cached at emission time independently of full-span storage alias identity.
  std::set<std::string> locally_bound_subview_names_;
  std::set<const ir::Var*> emitted_tile_alloc_vars_;
  /// Original SSA handle of each prepared storage group. A later view may rebind its representative.
  std::vector<std::string> storage_group_names_;
  /// alloc_tile SSA handles already emitted — dedups the alloc when several
  /// vars share one handle (PTOAS in-place aliasing).
  std::set<std::string> emitted_tile_alloc_names_;
  /// Declaration region for each emitted/staged alloc_tile. Region 0 is the
  /// function body/head; every SCF region gets a unique ID, including sibling
  /// branches at the same nesting depth. Only active ancestor regions dominate
  /// the current emission point. Keep this separate from function-wide dedup.
  std::map<std::string, size_t> tile_alloc_scope_;
  /// Fresh view descriptors share region IDs, but are not allocation handles.
  std::map<std::string, size_t> tile_view_scope_;
  std::vector<size_t> tile_alloc_scope_stack_{0};
  std::set<size_t> active_tile_alloc_scopes_{0};
  size_t next_tile_alloc_scope_ = 0;
  ir::VarPtr current_result_var_;
  std::string current_result_buf_;
  std::shared_ptr<const ir::TileType> current_result_tile_type_;
  /// Paired L0 data derived from a boxed slice, requiring descriptor-based binding.
  std::set<const ir::Var*> mx_scale_subview_data_;
  /// Every `<var> = <tuple>[i]` binding in the current function body, keyed by
  /// the tuple Var. Built once on function entry so a multi-output emitter
  /// resolves its destinations by lookup rather than by rescanning the body.
  std::map<const ir::Var*, std::vector<ir::VarPtr>> tuple_element_index_;
  /// Borrowed operands by tuple result and field index, from the op or VF return contract.
  /// A null field keeps its ordinary result binding (e.g. a hardware event).
  std::map<const ir::Var*, std::vector<ir::ExprPtr>> tuple_result_aliases_;
  bool has_explicit_pipe_flags_ = false;
  bool has_manual_buffer_tokens_ = false;
};

}  // namespace pypto::codegen

#endif  // SRC_CODEGEN_PTO_TILE_STORAGE_EMITTER_H_
