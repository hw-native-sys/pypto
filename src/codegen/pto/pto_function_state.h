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

#ifndef SRC_CODEGEN_PTO_PTO_FUNCTION_STATE_H_
#define SRC_CODEGEN_PTO_PTO_FUNCTION_STATE_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/core/dtype.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/span.h"
#include "pypto/ir/type.h"

namespace pypto::codegen {

struct TileStoragePlan;

struct PTOCodegen::AllocTileOperands {
  std::string type_str;
  std::string addr_ssa;
  std::string valid_row_ssa;
  std::string valid_col_ssa;
  ir::TileTypePtr tile_type;
};

/// One author-declared multi-slot allocation (`pl.MemRef(slots=N)`), lowered to
/// a ptoas `pto.alloc_multi_tile` region whose slots are selected per use by
/// `pto.multi_tile_get`. Also used with fixed addresses by software pipelines.
struct PTOCodegen::MultiBufferRegion {
  std::string region_ssa;       ///< The `%mb` handle the slots are taken from
  std::string mtb_type_str;     ///< `!pto.multi_tile_buf<<slot>, count=N>`
  std::string slot_type_str;    ///< The single-slot `!pto.tile_buf<...>` type
  std::string parent_type_str;  ///< Optional flat parent for ordinary slot subviews
  std::string flat_slot_type_str;
  int64_t slot_elements = 0;
  std::string addr_ssa;       ///< Constant base address under the PyPTO planner
  std::string valid_row_ssa;  ///< valid_row operand (shared by every slot)
  std::string valid_col_ssa;  ///< valid_col operand (shared by every slot)
  uint64_t count = 1;         ///< Slots per backend region, in [2, 16]
};

/// Per-function mutable state, reset before emitting each Tile or Buffer function.
struct PTOCodegen::FunctionState {
  struct EmitCoreState {
    bool buffer_ir = false;
    std::ostringstream constants_section;
    std::ostringstream body_section;
    std::string constants_indent;  ///< Fixed indent for constants_section (set once per function)
    std::map<const ir::Var*, std::string> var_to_mlir;
    std::map<std::pair<int64_t, uint8_t>, std::string> emitted_numeric_constants;
    int temp_counter = 0;
    std::set<std::string> used_ssa_names;
    ir::FunctionPtr current_function;
    std::string current_expr_value;
    std::vector<std::string> yield_buffer;
    // Prepared before emission. Missing signed operations require floor semantics.
    std::unordered_set<const ir::Expr*> truncating_floor_div_mod;
    /// Slot remainders proven to have nonnegative operands in canonical loops.
    std::set<const ir::Expr*> unsigned_slot_remainders;

    void Reset() {
      buffer_ir = false;
      constants_section.str("");
      constants_section.clear();
      body_section.str("");
      body_section.clear();
      constants_indent.clear();
      var_to_mlir.clear();
      emitted_numeric_constants.clear();
      temp_counter = 0;
      used_ssa_names.clear();
      current_function.reset();
      current_expr_value.clear();
      yield_buffer.clear();
      truncating_floor_div_mod.clear();
      unsigned_slot_remainders.clear();
    }
  };

  struct TensorViewState {
    /// Symbols that appear ONLY in a tensor parameter's valid_shape, mapped to
    /// that parameter's name. Such a symbol is bound at the call site, so a
    /// precompiled kernel never receives it — read on the GetVarName failure
    /// path to name the parameter the unbindable symbol came from.
    std::map<const ir::Var*, std::string> valid_shape_symbol_origin;
    std::map<const ir::Var*, std::string> tensor_to_view;
    std::map<std::string, ir::TensorLayout> parameter_view_layouts;  ///< Emitted layout by view SSA
    std::set<std::string> window_origins;  ///< Adjusted GM pointer SSAs for sampled tensor views
    std::map<const ir::Var*, std::string> tensor_to_base_ptr;  ///< tensor var → base ptr SSA
    std::map<std::string, std::string>
        view_ssa_to_base_ptr;  ///< tensor_view SSA → base ptr SSA (for rebinding IfStmt phi return_vars)

    void Reset() {
      valid_shape_symbol_origin.clear();
      tensor_to_view.clear();
      parameter_view_layouts.clear();
      window_origins.clear();
      tensor_to_base_ptr.clear();
      view_ssa_to_base_ptr.clear();
    }
  };

  struct KernelAbiState {
    /// SSA name of the synthetic runtime-owned SDMA workspace pointer param.
    /// Empty when the current function does not use prefetch.make_context.
    std::string sdma_workspace_arg_ssa;
    /// SSA name of the synthetic device L2 no-cache alias offset param. Empty
    /// when no tile.load in the current function declared CachePolicy.BYPASS,
    /// and on every architecture but a2a3.
    std::string l2_cache_offset_arg;
    /// Raw runtime dispatch-args pointer used by deferred completion adapters.
    std::string deferred_completion_raw_args_ssa;
    /// SSA names of the synthetic SPMD block_idx/block_num params, appended at
    /// the func.func signature tail. Empty when the current function does not
    /// use tile.get_block_idx / tile.get_block_num.
    std::string spmd_block_idx_arg;
    std::string spmd_block_num_arg;
    /// SSA name of the synthetic SPMD subblock_idx (AIV lane) param.
    /// Empty when the current function does not use tile.get_subblock_idx.
    std::string spmd_subblock_idx_arg;
    /// Mapping from DistributedTensor parameter Var → CommContext pointer
    /// arg SSA name. Populated in GenerateFunction when appending the
    /// trailing ``!pto.ptr<i64>`` ctx params. Consumed by
    /// pld.system.get_comm_ctx / pld.tile.remote_load / pld.tensor.put /
    /// pld.system.notify / pld.system.wait codegen
    /// to recover the per-tensor CommContext pointer.
    std::map<const ir::Var*, std::string> dist_tensor_to_ctx;

    void Reset() {
      sdma_workspace_arg_ssa.clear();
      l2_cache_offset_arg.clear();
      deferred_completion_raw_args_ssa.clear();
      spmd_block_idx_arg.clear();
      spmd_block_num_arg.clear();
      spmd_subblock_idx_arg.clear();
      dist_tensor_to_ctx.clear();
    }
  };

  struct TileStorageState {
    std::shared_ptr<const TileStoragePlan> tile_storage_plan;  ///< Prepared only for Tile IR.
    std::map<const ir::Var*, std::string> memref_to_mlir;      ///< keyed by base_ Ptr
    std::map<const ir::Var*, const ir::Var*> var_to_memref;    ///< maps tile var → base_ Ptr
    /// Plain Tile assignments recorded while emitting the surrounding function.
    /// RegScope pre-scanning uses this provenance when an external alias is
    /// defined before the scope and therefore is outside its statement tree.
    std::map<const ir::Var*, ir::VarPtr> tile_aliases;
    struct ExtraAllocTile {
      std::string name;
      std::string type_string;
      std::string addr_ssa;
      std::string valid_row_ssa;
      std::string valid_col_ssa;
    };
    std::vector<ExtraAllocTile> extra_alloc_tiles;
    std::map<std::string, std::string> ssa_to_tile_buf_type;
    // Original descriptor of each emitted tile SSA. ExtractTileTypeInfo applies
    // the same effective layout / packed-type rules as its declaration. Only
    // physical configuration is compared here: valid extents and padding have
    // operation-specific semantics and need not equal the logical result's.
    std::map<std::string, std::shared_ptr<const ir::TileType>> ssa_to_tile_type;
    std::map<std::string, SubviewMaterializationInfo> subview_materializations;
    /// Direct subview handles for multi-buffer slots, which have no slice materialization recipe.
    std::unordered_set<std::string> subview_ssas;
    /// View SSA -> actual storage origin. Only full-span treshape inherits its
    /// source's origin; subviews stay distinct because their window can differ.
    /// This proves no-op copies without trusting IR MemRefs after phi rebinding.
    std::map<std::string, std::string> tile_view_names;
    /// Handles whose runtime valid extents can be updated by pto.set_validshape.
    std::set<std::string> mutable_tile_names;
    /// FIFO storage is borrowed, but a TPOP descriptor can root initialized views.
    std::set<std::string> tpop_tile_names;
    /// Subview roots eligible for descriptor initialization, not general mutation.
    /// Cached at emission time independently of full-span storage alias identity.
    std::set<std::string> locally_bound_subview_names;
    std::set<const ir::Var*> emitted_tile_alloc_vars;
    /// Original SSA handle of each prepared storage group. A later view may rebind its representative.
    std::vector<std::string> storage_group_names;
    /// alloc_tile SSA handles already emitted — dedups the alloc when several
    /// vars share one handle (PTOAS in-place aliasing).
    std::set<std::string> emitted_tile_alloc_names;
    /// Declaration region for each emitted/staged alloc_tile. Region 0 is the
    /// function body/head; every SCF region gets a unique ID, including sibling
    /// branches at the same nesting depth. Only active ancestor regions dominate
    /// the current emission point. Keep this separate from function-wide dedup.
    std::map<std::string, size_t> tile_alloc_scope;
    /// Fresh view descriptors share region IDs, but are not allocation handles.
    std::map<std::string, size_t> tile_view_scope;
    std::vector<size_t> tile_alloc_scope_stack{0};
    std::set<size_t> active_tile_alloc_scopes{0};
    size_t next_tile_alloc_scope = 0;
    ir::VarPtr current_result_var;
    std::string current_result_buf;
    std::shared_ptr<const ir::TileType> current_result_tile_type;
    /// Paired L0 data derived from a boxed slice, requiring descriptor-based binding.
    std::set<const ir::Var*> mx_scale_subview_data;
    /// Every `<var> = <tuple>[i]` binding in the current function body, keyed by
    /// the tuple Var. Built once on function entry so a multi-output emitter
    /// resolves its destinations by lookup rather than by rescanning the body.
    std::map<const ir::Var*, std::vector<ir::VarPtr>> tuple_element_index;
    /// Borrowed operands by tuple result and field index, from the op or VF return contract.
    /// A null field keeps its ordinary result binding (e.g. a hardware event).
    std::map<const ir::Var*, std::vector<ir::ExprPtr>> tuple_result_aliases;
    bool has_explicit_pipe_flags = false;
    bool has_manual_buffer_tokens = false;

    void Reset() {
      tile_storage_plan.reset();
      memref_to_mlir.clear();
      var_to_memref.clear();
      tile_aliases.clear();
      extra_alloc_tiles.clear();
      ssa_to_tile_buf_type.clear();
      ssa_to_tile_type.clear();
      subview_materializations.clear();
      subview_ssas.clear();
      tile_view_names.clear();
      mutable_tile_names.clear();
      tpop_tile_names.clear();
      locally_bound_subview_names.clear();
      emitted_tile_alloc_vars.clear();
      storage_group_names.clear();
      emitted_tile_alloc_names.clear();
      tile_alloc_scope.clear();
      tile_view_scope.clear();
      tile_alloc_scope_stack = {0};
      active_tile_alloc_scopes = {0};
      next_tile_alloc_scope = 0;
      current_result_var.reset();
      current_result_buf.clear();
      current_result_tile_type = nullptr;
      mx_scale_subview_data.clear();
      tuple_element_index.clear();
      tuple_result_aliases.clear();
      has_explicit_pipe_flags = false;
      has_manual_buffer_tokens = false;
    }
  };

  struct TileShapeCheckState {
    /// Seen mutations use emitted descriptor identity, including through aliases.
    std::map<std::string, std::optional<bool>> descriptor_update_emptiness;
    bool inside_repeating_shape_loop = false;
    bool has_unbound_validity_update = false;
    /// Actual descriptor names, not IR Vars/MemRefs: aliases share updates,
    /// whereas independently initialized views of the same storage do not.
    struct NZInsertAlignment {
      int64_t column_block;
      ir::Span span;
    };
    std::map<std::string, NZInsertAlignment> nz_insert_sources;
    // Node zero is function entry. Writes name the emitted descriptor. Empty
    // names are joins with predecessors from both branches or a loop backedge.
    struct ShapeNode {
      std::string descriptor;
      std::vector<ir::ExprPtr> shape;
      std::vector<size_t> predecessors;
    };
    struct WritebackShape {
      std::string descriptor;
      std::vector<ir::ExprPtr> expected;
      ir::Span span;
      size_t position;
    };
    struct ScaledInsertShape {
      std::string descriptor;
      NZInsertShape requirement;
      size_t position;
    };
    std::vector<ShapeNode> shape_nodes{ShapeNode{}};
    size_t shape_position = 0;
    std::set<const ir::Var*> cube_validity_mutated_bases;
    std::set<size_t> cube_shape_open_loop_headers;
    std::vector<WritebackShape> writeback_shapes;
    std::vector<ScaledInsertShape> scaled_insert_shapes;

    void Reset() {
      descriptor_update_emptiness.clear();
      inside_repeating_shape_loop = false;
      has_unbound_validity_update = false;
      nz_insert_sources.clear();
      shape_nodes.assign(1, ShapeNode{});
      shape_position = 0;
      cube_validity_mutated_bases.clear();
      cube_shape_open_loop_headers.clear();
      writeback_shapes.clear();
      scaled_insert_shapes.clear();
    }
  };

  struct MultiBufferState {
    /// Eligible multi-buffer regions, keyed by the allocation's base Ptr.
    std::map<const ir::Var*, MultiBufferRegion> multi_buffer_regions;
    /// The same regions in discovery order — the map is keyed by pointer, which
    /// is not a stable order to emit declarations in.
    std::vector<const ir::Var*> multi_buffer_region_order;
    /// Canonical (induction, offset, count) remainders in one statement region.
    std::map<std::tuple<const ir::Expr*, int64_t, int64_t>, std::string> slot_index_ssa;

    void Reset() {
      multi_buffer_regions.clear();
      multi_buffer_region_order.clear();
      slot_index_ssa.clear();
    }
  };

  struct CrossCoreState {
    struct C2VView {
      std::string received;
      int pipe;
      int64_t byte_offset;
    };
    /// Descriptor -> dominating receive and byte displacement within its slot.
    std::map<std::string, C2VView> c2v_views;
    std::map<std::string, std::pair<int64_t, int64_t>> vec_reservations;
    struct C2VBuffer {
      std::pair<int64_t, int64_t> reservation;
      int slot_size;
    };
    std::map<int, C2VBuffer> c2v_buffers;
    std::set<std::string> vf_received_tiles;
    std::string gm_slot_buffer_ssa;
    DataType gm_slot_buffer_dtype = DataType::FP32;
    std::map<std::pair<int, int>, std::string> gm_slot_buffer_region_by_pipe;
    std::map<int, DataType> c2v_payload_dtypes;
    std::set<int> c2v_byte_quant_pipes;

    void Reset() {
      c2v_views.clear();
      vec_reservations.clear();
      c2v_buffers.clear();
      vf_received_tiles.clear();
      gm_slot_buffer_ssa.clear();
      gm_slot_buffer_dtype = DataType::FP32;
      gm_slot_buffer_region_by_pipe.clear();
      c2v_payload_dtypes.clear();
      c2v_byte_quant_pipes.clear();
    }
  };

  EmitCoreState core;
  TensorViewState views;
  KernelAbiState abi;
  TileStorageState tile;
  TileShapeCheckState shape;
  MultiBufferState multi_buffer;
  CrossCoreState cross_core;

  void Reset() {
    core.Reset();
    views.Reset();
    abi.Reset();
    tile.Reset();
    shape.Reset();
    multi_buffer.Reset();
    cross_core.Reset();
  }
};

}  // namespace pypto::codegen

#endif  // SRC_CODEGEN_PTO_PTO_FUNCTION_STATE_H_
