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

#ifndef SRC_CODEGEN_PTO_REG_EMITTER_H_
#define SRC_CODEGEN_PTO_REG_EMITTER_H_

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/type.h"

namespace pypto::codegen {

class PTOCodegen;

/// A5 BRC_BLK has no VMI equivalent. Select physical registers for the
/// enclosing scope, since a VMI operation cannot consume a physical value.
bool IsBlockBroadcastLoad(const ir::CallPtr& call);

/// Shared alias tracking for inline and separately compiled register scopes.
struct RegTileAliases {
  // Store/control-flow result -> source view. Stores change bytes, not Tile
  // ownership; branch aliases additionally require both sources to agree.
  std::map<const ir::Var*, ir::VarPtr> aliases;
  // Both arms must resolve to the same external view before an if result can
  // use one pointer hoisted outside vecscope. Keep both sources for validation.
  std::vector<std::pair<ir::VarPtr, ir::VarPtr>> branch_sources;
  // Bind these results to the proven external handle before branch emission;
  // a fresh phi buffer would require an unsupported Tile copy inside vecscope.
  std::vector<ir::VarPtr> tile_branch_results;

  void RecordTileBranch(const ir::IfStmtPtr& stmt);
};

class RegScopeEmitter {
 public:
  explicit RegScopeEmitter(PTOCodegen& cg);

  void Reset();
  [[nodiscard]] bool InsideRegScope() const { return inside_reg_scope_; }
  void EnterHelperScope(bool micro);
  void BindAddress(const ir::Var* target, std::string address);
  void EnsureSqueezeCounter();

  void EmitScope(const ir::RegScopeStmtPtr& scope);
  /// Emit a RegOp or a scalar read of a squeeze status result in its owning RegScope.
  bool TryEmitCall(const ir::CallPtr& call, const ir::VarPtr& result);
  /// Validate backend support and spell the register type for the current lowering mode.
  [[nodiscard]] std::string GetRegTypeString(const ir::RegTypePtr& type) const;
  bool TryAliasTuple(const ir::VarPtr& dst, const ir::VarPtr& rhs);
  [[nodiscard]] std::string LookupTupleElement(const ir::VarPtr& tuple, int64_t index,
                                               const ir::Span& span) const;

 private:
  std::string EmitRegPointer(const ir::ExprPtr& target, std::string index);
  void EmitMicroRegCall(const ir::CallPtr& call, const ir::VarPtr& result);
  void EmitRegOp(const ir::CallPtr& call, const ir::VarPtr& result, const std::string& emitter);
  void EmitSqueezeStore(const ir::CallPtr& call, const ir::VarPtr& result);

  bool TryEmitSqueezeStatusRead(const ir::CallPtr& call, const ir::VarPtr& result);

  PTOCodegen& cg_;
  /// Accessed Tile variable -> UB pointer SSA hoisted before pto.vecscope.
  /// Store-result aliases may share one pointer. Cleared after each RegScope.
  std::map<const ir::Var*, std::string> reg_addresses_;
  /// Status result -> exact UB pointer used by SPRSTS, including the TileView origin.
  std::map<const ir::Var*, std::string> squeeze_status_addresses_;
  /// Tuple SSA values have no aggregate MLIR representation. Keep each result
  /// independently addressable, including when only one projection is consumed.
  std::map<const ir::Var*, std::vector<std::string>> reg_tuple_values_;
  /// Lexical emission guard for RegOps and nested scopes.
  bool inside_reg_scope_ = false;
  /// Only BRC_BLK loads require physical registers throughout their scope.
  bool micro_reg_scope_ = false;
  /// One linear UReg carries the next UB pointer for the open append stream.
  ir::ExprPtr squeeze_destination_;
  bool squeeze_counter_initialized_ = false;
};

}  // namespace pypto::codegen

#endif  // SRC_CODEGEN_PTO_REG_EMITTER_H_
