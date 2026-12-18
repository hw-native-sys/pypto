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

#ifndef SRC_CODEGEN_PTO_TILE_SHAPE_VERIFIER_H_
#define SRC_CODEGEN_PTO_TILE_SHAPE_VERIFIER_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/core/dtype.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/span.h"
#include "pypto/ir/type.h"

namespace pypto::codegen {

// Tracks live tile descriptor shapes and checks the instructions that consume them.
class TileShapeVerifier {
 public:
  explicit TileShapeVerifier(PTOCodegen& cg);

  void Reset();
  void PrepareFunction(const ir::FunctionPtr& func);

  struct LoopState {
    size_t entry;
    size_t header;
    size_t first_writeback;
    size_t first_insert;
    bool outer_repeating;
  };
  [[nodiscard]] LoopState EnterLoop(std::optional<int64_t> trip_count);
  void ExitLoop(const LoopState& state, std::optional<int64_t> trip_count);
  [[nodiscard]] size_t EnterBranch() const { return shape_position_; }
  [[nodiscard]] size_t SwitchToElse(size_t entry);
  void JoinBranch(size_t then_exit);

  void RequireNZInsertSourceAlignment(const std::string& ssa_name, const ir::Span& span,
                                      int64_t column_block = 16);
  void RequireNZInsertShape(const std::string& ssa_name, PTOCodegen::NZInsertShape requirement);
  void RecordTileValidShapeUpdate(const std::string& ssa_name, const ir::ExprPtr& rows,
                                  const ir::ExprPtr& cols);
  void RecordTileShapeDefinition(const std::string& descriptor, std::vector<ir::ExprPtr> shape);
  void RequireFixpipeMoveShape(const ir::ExprPtr& acc, const ir::Span& span);
  [[nodiscard]] std::shared_ptr<const ir::TileType> GetStaticCubeOperandType(const ir::ExprPtr& operand);
  [[nodiscard]] std::optional<bool> GetStaticTileWindowEmptiness(
      const std::string& descriptor, DataType dtype, const std::vector<ir::ExprPtr>& valid_shape) const;
  void ValidateAll() const;

  void EmitCubeGuard(const std::string& predicate, const std::string& reason);
  void CheckCubeInstruction(const ir::CallPtr& op, size_t lhs, size_t rhs,
                            PTOCodegen::MxMode mx_mode = PTOCodegen::MxMode::kNone);

 private:
  [[nodiscard]] std::vector<size_t> GetReachingTileShapeDefinitions(const std::string& descriptor,
                                                                    size_t position,
                                                                    bool* has_undefined_path = nullptr) const;
  void ValidateFixpipeWritebackShapes() const;
  void ValidateFixpipeInsertShapes() const;
  void ValidateNZInsertAlignments() const;

  PTOCodegen& cg_;
  /// Seen mutations use emitted descriptor identity, including through aliases.
  std::map<std::string, std::optional<bool>> descriptor_update_emptiness_;
  bool inside_repeating_shape_loop_ = false;
  bool has_unbound_validity_update_ = false;
  /// Actual descriptor names, not IR Vars/MemRefs: aliases share updates,
  /// whereas independently initialized views of the same storage do not.
  struct NZInsertAlignment {
    int64_t column_block;
    ir::Span span;
  };
  std::map<std::string, NZInsertAlignment> nz_insert_sources_;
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
    PTOCodegen::NZInsertShape requirement;
    size_t position;
  };
  std::vector<ShapeNode> shape_nodes_{ShapeNode{}};
  size_t shape_position_ = 0;
  std::set<const ir::Var*> cube_validity_mutated_bases_;
  std::set<size_t> cube_shape_open_loop_headers_;
  std::vector<WritebackShape> writeback_shapes_;
  std::vector<ScaledInsertShape> scaled_insert_shapes_;
};

}  // namespace pypto::codegen

#endif  // SRC_CODEGEN_PTO_TILE_SHAPE_VERIFIER_H_
