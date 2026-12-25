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

#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/type.h"

namespace pypto::codegen {

/// Per-function mutable state, reset before emitting each Tile or Buffer function.
struct PTOCodegen::FunctionState {
  struct EmitCoreState {
    std::ostringstream constants_section;
    std::ostringstream body_section;
    std::string constants_indent;  ///< Fixed indent for constants_section (set once per function)
    std::map<const ir::Var*, std::string> var_to_mlir;
    std::map<std::pair<int64_t, uint8_t>, std::string> emitted_numeric_constants;
    int temp_counter = 0;
    std::set<std::string> used_ssa_names;
    ir::FunctionPtr current_function;
    std::shared_ptr<ir::AsyncHandleDefinitions> async_handle_definitions;
    std::string current_expr_value;
    std::vector<std::string> yield_buffer;
    // Prepared before emission. Missing signed operations require floor semantics.
    std::unordered_set<const ir::Expr*> truncating_floor_div_mod;
    // Access calls whose dynamic valid extents are proven strictly positive on
    // every path reaching them. Prepared per function before emission.
    std::unordered_set<const ir::Call*> proven_non_empty_accesses;
    /// Slot remainders proven to have nonnegative operands in canonical loops.
    std::set<const ir::Expr*> unsigned_slot_remainders;

    void Reset() {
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
      async_handle_definitions.reset();
      current_expr_value.clear();
      yield_buffer.clear();
      truncating_floor_div_mod.clear();
      proven_non_empty_accesses.clear();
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

  EmitCoreState core;
  TensorViewState views;
  KernelAbiState abi;

  void Reset() {
    core.Reset();
    views.Reset();
    abi.Reset();
  }
};

}  // namespace pypto::codegen

#endif  // SRC_CODEGEN_PTO_PTO_FUNCTION_STATE_H_
