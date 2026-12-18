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

#include "src/codegen/pto/tile_shape_verifier.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/codegen/pto/pto_type_utils.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "src/codegen/pto/pto_function_state.h"
#include "src/codegen/pto/pto_tile_storage_plan.h"

namespace pypto::codegen {

using ir::As;

TileShapeVerifier::TileShapeVerifier(PTOCodegen& cg) : cg_(cg) {}

void TileShapeVerifier::Reset() {
  descriptor_update_emptiness_.clear();
  inside_repeating_shape_loop_ = false;
  has_unbound_validity_update_ = false;
  nz_insert_sources_.clear();
  shape_nodes_.assign(1, ShapeNode{});
  shape_position_ = 0;
  cube_validity_mutated_bases_.clear();
  cube_shape_open_loop_headers_.clear();
  writeback_shapes_.clear();
  scaled_insert_shapes_.clear();
}

void TileShapeVerifier::PrepareFunction(const ir::FunctionPtr& func) {
  // Collect storage potentially affected by set_validshape before emission.
  // Loop backedges and phi aliases cannot be resolved from the current
  // emission prefix alone. Over-approximating aliases by base is safe.
  class CubeValidityUpdates : public ir::IRVisitor {
   public:
    std::set<const ir::Var*> bases;
    bool has_unbound = false;

   protected:
    void VisitExpr_(const ir::CallPtr& call) override {
      if (ir::IsOp(call, "tile.set_validshape")) {
        const auto tile = As<ir::TileType>(call->args_[0]->GetType());
        const auto ref = tile ? tile->memref_.value_or(nullptr) : nullptr;
        if (ref && ref->base_) {
          bases.insert(ref->base_.get());
        } else {
          has_unbound = true;
        }
      }
      ir::IRVisitor::VisitExpr_(call);
    }
  } updates;
  updates.VisitStmt(func->body_);
  cube_validity_mutated_bases_ = std::move(updates.bases);
  has_unbound_validity_update_ = updates.has_unbound;
}

TileShapeVerifier::LoopState TileShapeVerifier::EnterLoop(std::optional<int64_t> trip_count) {
  const LoopState state{shape_position_, shape_nodes_.size(), writeback_shapes_.size(),
                        scaled_insert_shapes_.size(), inside_repeating_shape_loop_};
  shape_nodes_.push_back({{}, {}, {state.entry}});
  shape_position_ = state.header;
  inside_repeating_shape_loop_ = state.outer_repeating || !trip_count || *trip_count > 1;
  cube_shape_open_loop_headers_.insert(state.header);
  return state;
}

void TileShapeVerifier::ExitLoop(const LoopState& state, std::optional<int64_t> trip_count) {
  cube_shape_open_loop_headers_.erase(state.header);
  inside_repeating_shape_loop_ = state.outer_repeating;
  if (trip_count == 0) {
    // Ignore the body's reaching definitions and FIXPIPE requirements on this path.
    // The function-wide NZ alignment check still reads the recorded nodes.
    shape_position_ = state.entry;
    while (writeback_shapes_.size() > state.first_writeback) {
      writeback_shapes_.pop_back();
    }
    while (scaled_insert_shapes_.size() > state.first_insert) {
      scaled_insert_shapes_.pop_back();
    }
  } else {
    if ((!trip_count || *trip_count > 1) && shape_position_ != state.header) {
      shape_nodes_[state.header].predecessors.push_back(shape_position_);
    }
    // A dynamic loop can exit without executing the body.
    if (!trip_count) {
      shape_position_ = state.header;
    }
  }
}

size_t TileShapeVerifier::SwitchToElse(size_t entry) {
  const size_t then_exit = shape_position_;
  shape_position_ = entry;
  return then_exit;
}

void TileShapeVerifier::JoinBranch(size_t then_exit) {
  if (shape_position_ != then_exit) {
    shape_nodes_.push_back({{}, {}, {then_exit, shape_position_}});
    shape_position_ = shape_nodes_.size() - 1;
  }
}

void TileShapeVerifier::ValidateAll() const {
  ValidateFixpipeWritebackShapes();
  ValidateFixpipeInsertShapes();
  ValidateNZInsertAlignments();
}

void TileShapeVerifier::ValidateNZInsertAlignments() const {
  // A later textual update may execute before an insertion on a loop backedge.
  // Check every potentially nonempty update to the consumed descriptor. An
  // aligned write in another branch must not erase an unsafe possibility.
  for (const auto& node : shape_nodes_) {
    const auto insert = nz_insert_sources_.find(node.descriptor);
    if (insert == nz_insert_sources_.end()) {
      continue;
    }
    const auto& [column_block, span] = insert->second;
    CHECK_SPAN(backend::IsValidA5NZInsertWindow(node.shape, column_block), span)
        << "tile.assemble: A5 NZ Vec->Mat insertion requires every valid column update for a potentially "
           "nonempty source window (including updates through aliases) to be a compile-time multiple of "
        << column_block << ", spanning at most " << backend::kMaxA5NZInsertPanels << " NZ panels";
  }
}

void TileShapeVerifier::RequireNZInsertSourceAlignment(const std::string& ssa_name, const ir::Span& span,
                                                       int64_t column_block) {
  nz_insert_sources_.emplace(ssa_name, NZInsertAlignment{column_block, span});
}

void TileShapeVerifier::RequireNZInsertShape(const std::string& ssa_name,
                                             PTOCodegen::NZInsertShape requirement) {
  scaled_insert_shapes_.push_back({ssa_name, std::move(requirement), shape_position_});
}

void TileShapeVerifier::RecordTileValidShapeUpdate(const std::string& ssa_name, const ir::ExprPtr& rows,
                                                   const ir::ExprPtr& cols) {
  RecordWindowEmptiness(descriptor_update_emptiness_, ssa_name, {rows, cols});
  RecordTileShapeDefinition(ssa_name, {rows, cols});
}

void TileShapeVerifier::RecordTileShapeDefinition(const std::string& descriptor,
                                                  std::vector<ir::ExprPtr> shape) {
  shape_nodes_.push_back({descriptor, std::move(shape), {shape_position_}});
  shape_position_ = shape_nodes_.size() - 1;
}

void TileShapeVerifier::RequireFixpipeMoveShape(const ir::ExprPtr& acc, const ir::Span& span) {
  writeback_shapes_.push_back(
      {cg_.GetExprAsCode(acc), ir::GetValidShape(As<ir::TileType>(acc->GetType())), span, shape_position_});
}

std::vector<size_t> TileShapeVerifier::GetReachingTileShapeDefinitions(const std::string& descriptor,
                                                                       size_t position,
                                                                       bool* has_undefined_path) const {
  std::vector<size_t> definitions;
  std::vector<size_t> pending{position};
  std::unordered_set<size_t> visited;
  while (!pending.empty()) {
    const size_t current = pending.back();
    pending.pop_back();
    if (!visited.insert(current).second) {
      continue;
    }
    const auto& node = shape_nodes_[current];
    if (node.descriptor == descriptor) {
      // This definition supersedes earlier writes to the same descriptor on this path.
      definitions.push_back(current);
    } else {
      // The codegen-time query must also consider unfinished loop backedges.
      // A dominating update in this iteration stops the walk before the header.
      if (has_undefined_path && (node.predecessors.empty() || cube_shape_open_loop_headers_.count(current))) {
        *has_undefined_path = true;
      }
      pending.insert(pending.end(), node.predecessors.begin(), node.predecessors.end());
    }
  }
  return definitions;
}

std::shared_ptr<const ir::TileType> TileShapeVerifier::GetStaticCubeOperandType(const ir::ExprPtr& operand) {
  auto tile = As<ir::TileType>(operand->GetType());
  if (!tile) {
    return nullptr;
  }
  const auto ref = tile->memref_.value_or(nullptr);
  const bool may_be_mutated =
      has_unbound_validity_update_ || (ref && cube_validity_mutated_bases_.count(ref->base_.get()));
  auto view = ir::tile_view_semantics::GetEffectiveTileView(*tile);
  if (may_be_mutated) {
    bool undefined = false;
    const auto definitions =
        GetReachingTileShapeDefinitions(cg_.GetExprAsCode(operand), shape_position_, &undefined);
    if (undefined || definitions.empty()) {
      return nullptr;
    }
    view.valid_shape = shape_nodes_[definitions.front()].shape;
    for (size_t pos : definitions) {
      if (!ir::tile_view_semantics::ShapeExprListsEquivalent(view.valid_shape, shape_nodes_[pos].shape)) {
        return nullptr;
      }
    }
  }
  if (!std::all_of(view.valid_shape.begin(), view.valid_shape.end(),
                   [](const auto& extent) { return As<ir::ConstInt>(extent) != nullptr; })) {
    return nullptr;
  }
  if (!may_be_mutated) {
    return tile;
  }
  return std::make_shared<ir::TileType>(tile->shape_, tile->dtype_, tile->memref_, view, tile->memory_space_);
}

void TileShapeVerifier::ValidateFixpipeWritebackShapes() const {
  for (const auto& move : writeback_shapes_) {
    for (const size_t pos : GetReachingTileShapeDefinitions(move.descriptor, move.position)) {
      CHECK_SPAN(ir::tile_view_semantics::ShapeExprListsEquivalent(shape_nodes_[pos].shape, move.expected),
                 move.span)
          << "FIXPIPE writeback requires the live Acc valid shape to match the source handle; "
             "pass the handle returned by tile.set_validshape";
    }
  }
}

void TileShapeVerifier::ValidateFixpipeInsertShapes() const {
  for (const auto& insert : scaled_insert_shapes_) {
    const auto& req = insert.requirement;
    for (const size_t pos : GetReachingTileShapeDefinitions(insert.descriptor, insert.position)) {
      const auto& shape = shape_nodes_[pos].shape;
      INTERNAL_CHECK_SPAN(shape.size() == 2, req.span) << "Internal error: expected rank-2 Acc shape";
      const auto width = As<ir::ConstInt>(shape[1]);
      CHECK_SPAN(width && width->value_ % req.column_block == 0, req.span)
          << "tile.assemble: NZ insertion requires the live Acc valid columns to be a compile-time multiple "
             "of "
          << req.column_block;
      CHECK_SPAN(ir::AreExprsEqual(shape[0], req.physical_rows), req.span)
          << "tile.assemble with pre_quant requires the live shape to preserve the physical Acc rows";
      CHECK_SPAN(width->value_ <= req.verified_width, req.span)
          << "tile.assemble with pre_quant requires the live Acc width to fit the verified insertion window";
      CHECK_SPAN(!req.requires_full_width || width->value_ == req.verified_width, req.span)
          << "tile.assemble with pre_quant requires a full-width Acc when the Mat target is not reused";
    }
  }
}

std::optional<bool> TileShapeVerifier::GetStaticTileWindowEmptiness(
    const std::string& descriptor, DataType dtype, const std::vector<ir::ExprPtr>& valid_shape) const {
  const auto empty = StaticWindowEmptiness(valid_shape);
  const auto may_change = [&](const auto& updates, const auto& key) {
    const auto update = updates.find(key);
    return update != updates.end() && update->second != empty;
  };
  if (may_change(descriptor_update_emptiness_, descriptor) ||
      (inside_repeating_shape_loop_ && cg_.fs_->tile.tile_storage_plan &&
       may_change(cg_.fs_->tile.tile_storage_plan->valid_shape_update_emptiness, dtype.Code()))) {
    return std::nullopt;
  }
  return empty;
}

void TileShapeVerifier::EmitCubeGuard(const std::string& predicate, const std::string& reason) {
  // PTOAS lowers pto.assert to PTO-ISA DEBUG_CHECK, which depends on a
  // device printf implementation. The CPU simulator and device compiler
  // provide different trap intrinsics and both must enforce this guard.
  cg_.EmitStructural("emitc.if " + predicate + " {");
  cg_.EmitStructural("} else {");
  cg_.IncreaseIndent();
  cg_.Emit("emitc.verbatim \"// " + reason +
           R"(\0A#if defined(__CPU_SIM)\0A__builtin_trap();\0A#else\0Atrap();\0A#endif")");
  cg_.DecreaseIndent();
  cg_.EmitStructural("}");
}

void TileShapeVerifier::CheckCubeInstruction(const ir::CallPtr& op, size_t lhs, size_t rhs,
                                             PTOCodegen::MxMode mx_mode) {
  const bool mx = mx_mode != PTOCodegen::MxMode::kNone;
  auto require_alignment = [&](const std::string& addr, int64_t alignment) {
    const auto rem = cg_.NewTemp(), ok = cg_.NewTemp();
    cg_.Emit(rem + " = arith.remui " + addr + ", " + cg_.GetOrEmitConstant(alignment, DataType::INT64) +
             " : i64");
    cg_.Emit(ok + " = arith.cmpi eq, " + rem + ", " + cg_.GetOrEmitConstant(int64_t{0}, DataType::INT64) +
             " : i64");
    EmitCubeGuard(ok, "unaligned Cube operand address");
  };
  auto check_address = [&](const ir::TypePtr& type, const std::string& ssa, int64_t alignment) {
    const auto tile = As<ir::TileType>(type);
    const auto buffer = As<ir::BufferType>(type);
    const auto space = tile ? tile->GetMemorySpace() : std::optional<ir::MemorySpace>(buffer->memory_space_);
    if (!space) {
      return;
    }
    const auto* subview = cg_.FindSubviewAncestor(ssa);
    if (tile && !subview) {
      // Cube operands are local: only Vec tiles can be caller-owned and FIFO
      // handles live in Mat or Vec. PTOAS aligns fresh allocations. For addressed
      // tiles, AllocateMemoryAddr has folded the base and declared slot displacement.
      if (!cg_.emit_tile_addr_ || !tile->memref_.value_or(nullptr)) {
        return;
      }
      const auto& offset = ir::GetDefinedMemRef(tile)->byte_offset_;
      if (auto fixed = ir::GetConstantDimension(offset)) {
        CHECK_SPAN(*fixed >= 0 && *fixed % alignment == 0, op->span_)
            << op->op_->name_ << " requires a " << alignment << "-byte aligned "
            << ir::MemorySpaceToString(*space) << " address, got " << *fixed;
      } else {
        require_alignment(cg_.EmitCastToI64(offset, cg_.GetExprAsCode(offset)), alignment);
      }
      return;
    }
    if (*space == ir::MemorySpace::Bias) {
      // Bias is one contiguous row. PTO-ISA exposes its address as an integer,
      // so use the original base and column displacements for a sliced row.
      auto addr = cg_.GetOrEmitConstant(int64_t{0}, DataType::INT64);
      const auto bytes = cg_.GetOrEmitConstant(static_cast<int64_t>(tile->dtype_.GetByte()), DataType::INT64);
      std::string root = ssa;
      while (const auto* view = cg_.FindSubviewAncestor(root)) {
        const auto col = cg_.EmitCastToI64(view->col_offset, cg_.GetExprAsCode(view->col_offset));
        const auto displacement = cg_.NewTemp(), next = cg_.NewTemp();
        cg_.Emit(displacement + " = arith.muli " + col + ", " + bytes + " : i64");
        cg_.Emit(next + " = arith.addi " + addr + ", " + displacement + " : i64");
        addr = next;
        root = view->source_ssa;
      }
      auto it = cg_.fs_->tile.ssa_to_tile_type.find(root);
      if (cg_.emit_tile_addr_ && it != cg_.fs_->tile.ssa_to_tile_type.end() &&
          it->second->memref_.value_or(nullptr)) {
        const auto base = ir::GetDefinedMemRef(it->second)->byte_offset_;
        const auto sum = cg_.NewTemp();
        cg_.Emit(sum + " = arith.addi " + addr + ", " + cg_.EmitCastToI64(base, cg_.GetExprAsCode(base)) +
                 " : i64");
        addr = sum;
      }
      require_alignment(addr, alignment);
      return;
    }
    // A boxed subview's logical MemRef offset is not its physical byte offset.
    // Buffer IR likewise exposes the final descriptor (including slot selection).
    const std::string ptr_type = "!pto.ptr<" + cg_.GetTypeString(tile ? tile->dtype_ : buffer->dtype_) +
                                 ", " + MemorySpaceToMLIR(*space) + ">";
    const auto ptr = cg_.NewTemp(), addr = cg_.NewTemp();
    cg_.Emit(ptr + " = pto.tile_buf_addr " + ssa + " : " + cg_.GetSSATileBufType(ssa) + " -> " + ptr_type);
    cg_.Emit(addr + " = pto.castptr " + ptr + " : " + ptr_type + " -> i64");
    // The simulator backs each L0 region with host storage. Its malloc address
    // need not have the alignment of byte offset zero in the device region.
    const auto offset = cg_.NewTemp();
    cg_.Emit(R"(emitc.verbatim "#if defined(__CPU_SIM)\0A#define PYPTO_CUBE_BYTE_ADDRESS(a) )"
             R"(pto::NPUMemoryModel::Instance().GetNPUAddr(reinterpret_cast<char *>(a))\0A#else)"
             R"(\0A#define PYPTO_CUBE_BYTE_ADDRESS(a) (a)\0A#endif")");
    cg_.Emit(offset + " = emitc.call_opaque \"PYPTO_CUBE_BYTE_ADDRESS\"(" + addr + ") : (i64) -> i64");
    cg_.Emit(R"(emitc.verbatim "#undef PYPTO_CUBE_BYTE_ADDRESS")");
    require_alignment(offset, alignment);
  };
  for (const size_t i : {lhs, rhs}) {
    const auto& arg = op->args_[i];
    const auto tile = As<ir::TileType>(arg->GetType());
    const int64_t alignment = mx && tile && ir::IsMxFp8DataType(tile->dtype_)
                                  ? int64_t{ir::kMxFp8OperandAlignment}
                                  : int64_t{ir::kCubeOperandAlignment};
    check_address(arg->GetType(), cg_.GetExprAsCode(arg), alignment);
  }
  if (auto result = cg_.GetCurrentResultTileType()) {
    check_address(result, cg_.GetCurrentResultTarget(), ir::kCubeAccAlignment);
  }
  const auto& last = op->args_.back();
  if (As<ir::BufferType>(last->GetType())) {
    check_address(last->GetType(), cg_.GetExprAsCode(last), ir::kCubeAccAlignment);
  }
  // Fetch symbolic extents from the live descriptor, in logical elements even for FP4.
  // Buffer IR represents a dynamic dimension by -1; Tile IR carries an expression.
  struct Extent {
    std::optional<int64_t> value;
    std::string ssa;
  };
  std::map<size_t, std::pair<std::string, std::string>> live_shapes;
  auto live_dimension = [&](size_t index, size_t axis) {
    auto [it, fresh] = live_shapes.try_emplace(index);
    if (fresh) {
      const auto& operand = op->args_[index];
      it->second = {cg_.NewTemp(), cg_.NewTemp()};
      cg_.Emit(it->second.first + ", " + it->second.second + " = pto.get_validshape " +
               cg_.GetExprAsCode(operand) + " : " + cg_.GetExprTypeAnnotation(operand));
    }
    return axis == 0 ? it->second.first : it->second.second;
  };
  const auto lhs_type = GetStaticCubeOperandType(op->args_[lhs]);
  const auto rhs_type = GetStaticCubeOperandType(op->args_[rhs]);
  auto extent = [&](size_t index, size_t axis) -> Extent {
    const auto& arg = op->args_[index];
    std::optional<int64_t> value;
    if (ir::IsA<ir::TileType>(arg->GetType())) {
      const auto& tile = index == lhs ? lhs_type : rhs_type;
      if (tile) {
        value = ir::GetConstantDimension(ir::GetMatmulLogicalShape(tile, true)[axis]);
      }
    } else {
      const auto buffer = As<ir::BufferType>(arg->GetType());
      INTERNAL_CHECK(buffer) << "Internal error: matrix instruction operand must be a tile or buffer";
      if (buffer->valid_shape_[axis] >= 0) {
        value = buffer->valid_shape_[axis];
      }
    }
    const auto dim = value ? std::string{} : live_dimension(index, axis);
    const bool mx_k = mx && ((index == lhs && axis == 1) || (index == rhs && axis == 0));
    if (mx_k && mx_mode == PTOCodegen::MxMode::kGemm) {
      // Physical and valid GEMM K are both multiples of 64, so their counts
      // of 32-element scale groups agree exactly when K agrees. GEMV may pad K.
      const auto physical = ir::GetMatmulLogicalShape(As<ir::TileType>(arg->GetType()))[axis];
      const auto fixed = ir::GetConstantDimension(physical);
      if (fixed && value) {
        CHECK_SPAN(*fixed == *value, op->span_)
            << op->op_->name_ << " requires matching physical and valid K for MX scale groups";
      } else {
        const auto physical_k = fixed ? cg_.GetOrEmitConstant(*fixed, DataType::INDEX)
                                      : cg_.EmitCastToIndex(physical, cg_.GetExprAsCode(physical));
        const auto valid_k = value ? cg_.GetOrEmitConstant(*value, DataType::INDEX) : dim;
        const auto ok = cg_.NewTemp();
        cg_.Emit(ok + " = arith.cmpi eq, " + physical_k + ", " + valid_k + " : index");
        EmitCubeGuard(ok, "MAD_MX requires matching physical and valid K for MX scale groups");
        // Once equal, a known physical K also determines the live extent.
        if (fixed) {
          value = fixed;
        }
      }
    }
    if (value) {
      // An extent can become constant after type inference during loop specialization.
      CHECK_SPAN(*value > 0 && *value <= 4095, op->span_)
          << op->op_->name_ << " requires instruction valid M, K and N between 1 and 4095, got " << *value;
      if (mx_k) {
        CHECK_SPAN(*value % 64 == 0, op->span_) << "MAD_MX valid K must be divisible by 64";
      }
      return {value, ""};
    }
    const auto lo = cg_.NewTemp(), hi = cg_.NewTemp(), ok = cg_.NewTemp();
    cg_.Emit(lo + " = arith.cmpi sgt, " + dim + ", " + cg_.GetOrEmitConstant(int64_t{0}, DataType::INDEX) +
             " : index");
    cg_.Emit(hi + " = arith.cmpi sle, " + dim + ", " + cg_.GetOrEmitConstant(int64_t{4095}, DataType::INDEX) +
             " : index");
    cg_.Emit(ok + " = arith.andi " + lo + ", " + hi + " : i1");
    EmitCubeGuard(ok, "MAD valid extent outside [1,4095]");
    return {std::nullopt, dim};
  };
  extent(lhs, 0);
  const auto n = extent(rhs, 1);
  const auto a = extent(lhs, 1), b = extent(rhs, 0);
  auto as_index = [&](const Extent& e) {
    return e.value ? cg_.GetOrEmitConstant(*e.value, DataType::INDEX) : e.ssa;
  };
  if (const auto bias = As<ir::TileType>(last->GetType());
      bias && bias->GetMemorySpace() == ir::MemorySpace::Bias) {
    check_address(bias, cg_.GetExprAsCode(last), ir::kCubeBiasAlignment);
    const auto known_bias = GetStaticCubeOperandType(last);
    const auto width = known_bias ? ir::GetConstantDimension(ir::GetValidShape(known_bias)[1]) : std::nullopt;
    if (n.value && width) {
      CHECK_SPAN(*width >= *n.value, op->span_) << op->op_->name_ << " bias row must cover MAD valid N";
    } else {
      const size_t bias_index = op->args_.size() - 1;
      const auto bias_width =
          width ? cg_.GetOrEmitConstant(*width, DataType::INDEX) : live_dimension(bias_index, 1);
      const auto ok = cg_.NewTemp();
      cg_.Emit(ok + " = arith.cmpi sge, " + bias_width + ", " + as_index(n) + " : index");
      EmitCubeGuard(ok, "bias row must cover MAD valid N");
    }
  }
  if (!a.value || !b.value) {
    auto equal = cg_.NewTemp();
    cg_.Emit(equal + " = arith.cmpi eq, " + as_index(a) + ", " + as_index(b) + " : index");
    EmitCubeGuard(equal, "MAD operands require matching valid K");
  } else {
    CHECK_SPAN(*a.value == *b.value, op->span_) << op->op_->name_ << " requires matching valid K";
  }
  if (mx && (!a.value || !b.value)) {
    auto rem = cg_.NewTemp(), aligned = cg_.NewTemp();
    cg_.Emit(rem + " = arith.remui " + (a.value ? b.ssa : a.ssa) + ", " +
             cg_.GetOrEmitConstant(int64_t{64}, DataType::INDEX) + " : index");
    cg_.Emit(aligned + " = arith.cmpi eq, " + rem + ", " +
             cg_.GetOrEmitConstant(int64_t{0}, DataType::INDEX) + " : index");
    EmitCubeGuard(aligned, "MAD_MX valid K must be divisible by 64");
  }
}

}  // namespace pypto::codegen
