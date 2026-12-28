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

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/layout_contract.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/arith/const_fold.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/auto_name_utils.h"
#include "pypto/ir/transforms/utils/flat_vec_layout.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/normalize_stmt_structure.h"
#include "pypto/ir/transforms/utils/tile_conversion_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "src/ir/transforms/utils/tile_layout.h"

namespace pypto {
namespace ir {

using tile_view_semantics::TileLayoutSpec;

namespace {

StmtPtr MakeSeqOrSingle(std::vector<StmtPtr> stmts, const Span& span) {
  if (stmts.empty()) {
    return std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, span);
  }
  if (stmts.size() == 1) {
    return stmts.front();
  }
  return std::make_shared<SeqStmts>(std::move(stmts), span);
}

bool IsColumnVector(const TileTypePtr& tile) {
  return tile->shape_.size() == 2 && IsConstValue(tile->shape_[1], 1);
}

std::vector<ExprPtr> MakeRowVectorShape(const TileTypePtr& tile) {
  return {std::make_shared<ConstInt>(1, DataType::INDEX, Span::unknown()), tile->shape_[0]};
}

CallPtr Reshape(const ExprPtr& input, const std::vector<ExprPtr>& shape, const Span& span) {
  return OpRegistry::GetInstance().Create(
      "tile.reshape", {input, tile_conversion_utils::MakeShapeTuple(shape, span)}, {}, span);
}

CallPtr MoveWithinSpace(const ExprPtr& input, const TileTypePtr& tile, const TileLayoutSpec& layout,
                        const Span& span) {
  INTERNAL_CHECK_SPAN(tile->memory_space_.has_value(), span)
      << "ResolveBackendOpLayouts expects synthesized tile.move repairs to preserve memory space";
  return tile_layout::CreateMove(input, *tile->memory_space_, span, tile_layout::MoveOrder::From(layout));
}

struct InputRepair {
  size_t index;
  TileTypePtr tile;
  bool can_reshape;
};

struct LayoutRepairs {
  std::vector<InputRepair> inputs;
  bool restore_output = false;

  [[nodiscard]] bool Empty() const { return inputs.empty() && !restore_output; }
};

// Plan each operand once before emitting any moves. Only orders shared
// across all signatures can use the direct ND repair path.
LayoutRepairs PlanRepairs(const backend::Backend* target, const CallPtr& call, const TypePtr& result) {
  const auto contract = target->GetLayoutContract(call, result);
  if (contract.empty()) return {};
  LayoutRepairs repairs;
  const backend::LayoutContext context{call, result};
  for (const auto slot : context.GetSlots(MemorySpace::Vec)) {
    const auto order = backend::RequiredFlatOrder(contract, slot);
    if (order != TileLayout::row_major) continue;
    auto tile = context.GetTile(slot);
    const auto layout = tile_view_semantics::GetEffectiveTileLayout(*tile);
    if (layout.IsND()) continue;
    if (slot.kind == backend::LayoutSlot::Kind::Input) {
      repairs.inputs.push_back({slot.index, tile, layout.IsDN() && IsColumnVector(tile)});
    } else {
      // Tuple projections have independent descriptors. An input repair
      // must not silently change the layout of a projection.
      INTERNAL_CHECK_SPAN(!As<TupleType>(result), call->span_)
          << "Tuple result " << slot.index << " disagrees with the layout contract of " << call->op_->name_;
      repairs.restore_output = result != nullptr;
    }
  }
  return repairs;
}

std::optional<TileLayout> StoreRepair(const backend::Backend* target, const CallPtr& call) {
  if (!IsOp(call, "tile.store") || call->args_.size() < 3) return std::nullopt;
  const auto src = As<TileType>(call->args_[0]->GetType());
  const auto contract = target->GetLayoutContract(call);
  const auto required =
      backend::RequiredFlatOrder(contract, {backend::LayoutSlot::Kind::Input, 0, MemorySpace::Vec});
  if (!src || !required || tile_view_semantics::GetEffectiveTileLayout(*src).blayout == required) {
    return std::nullopt;
  }
  return required;
}

// A layout contract alone cannot establish purity or coordinate preservation.
// Only these unary producers can supply an unbound intermediate for reuse.
bool IsRowMajorUnary(const backend::Backend* target, const CallPtr& call) {
  if (!call || call->args_.size() != 1 ||
      !(IsOp(call, "tile.exp") || IsOp(call, "tile.sqrt") || IsOp(call, "tile.abs"))) {
    return false;
  }
  const auto contract = target->GetLayoutContract(call);
  using Kind = backend::LayoutSlot::Kind;
  return backend::RequiredFlatOrder(contract, {Kind::Input, 0, MemorySpace::Vec}) == TileLayout::row_major &&
         backend::RequiredFlatOrder(contract, {Kind::Output, 0, MemorySpace::Vec}) == TileLayout::row_major;
}

// The ND temporary must represent the same logical tile, including a
// partial tile's valid extents. A reshape or a boxed result cannot substitute.
bool CanForwardND(const TileTypePtr& original, const TileTypePtr& repaired) {
  return original && repaired && IsFlatVecMatrix(*repaired) &&
         tile_view_semantics::GetEffectiveTileLayout(*repaired).IsND() &&
         original->dtype_ == repaired->dtype_ && PhysicalShapesEqual(original->shape_, repaired->shape_) &&
         ValidExtentsEqual(GetValidShape(original), GetValidShape(repaired));
}

// Count all uses before dropping a DN binding. A later alias or yield can
// still require that binding even if the very next operation consumes ND.
class LayoutUses : public IRVisitor {
 public:
  explicit LayoutUses(const backend::Backend* target) : target_(target) {}
  struct Counts {
    size_t total = 0;
    size_t stores = 0;
    size_t nd_stores = 0;
    bool feeds_next_nd = false;
    bool fresh_load = false;
  };

  Counts Get(const VarPtr& var) const {
    auto it = uses_.find(var.get());
    return it == uses_.end() ? Counts{} : it->second;
  }

 private:
  const backend::Backend* target_;
  std::unordered_map<const Var*, Counts> uses_;

  bool CanConsumeND(const VarPtr& src, const CallPtr& call, const TypePtr& result) const {
    if (IsOp(call, "tile.move")) {
      const auto target = As<TileType>(result);
      return call->args_.size() == 1 && call->args_[0] == src && target && !target->memref_ &&
             CanForwardND(As<TileType>(src->GetType()), target);
    }
    const auto* entry = LookupOpEntry(call->op_);
    if (!entry || entry->GetOutputReusesInputArg() || !entry->GetTupleResultAliases().empty()) {
      return false;
    }
    for (const auto& repair : PlanRepairs(target_, call, result).inputs) {
      const auto i = repair.index;
      if (call->args_[i] == src) {
        return !entry->IsWorkspaceArg(i) && entry->GetArgEffect(i, call->kwargs_) == ArgEffect::Read;
      }
    }
    return false;
  }

  void VisitStmt_(const SeqStmtsPtr& op) override {
    // An independent load or scratch setup can separate a producer from its
    // consumer. Keep the candidate local to this sequence and stop at writes,
    // explicit allocations and control flow. A second use always vetoes reuse.
    VarPtr previous;
    for (const auto& stmt : op->stmts_) {
      auto assign = As<AssignStmt>(stmt);
      auto call = assign ? As<Call>(assign->value_) : nullptr;
      if (previous && call) {
        const auto type = As<TileType>(assign->var_->GetType());
        if (type && !type->memref_ &&
            (IsOp(call, "tile.load") || IsOp(call, "tile.create") || IsOp(call, "tile.set_validshape"))) {
          VisitStmt(stmt);
          continue;
        }
        uses_[previous.get()].feeds_next_nd = CanConsumeND(previous, call, assign->var_->GetType());
      }
      previous = IsRowMajorUnary(target_, call) ? assign->var_ : nullptr;
      VisitStmt(stmt);
    }
  }

  void VisitVarLike_(const VarPtr& var) override { ++uses_[var.get()].total; }
  void VisitStmt_(const AssignStmtPtr& op) override {
    if (auto call = As<Call>(op->value_); call && IsOp(call, "tile.load")) {
      uses_[op->var_.get()].fresh_load = true;
    }
    VisitValue(op->value_);
  }
  void VisitStmt_(const EvalStmtPtr& op) override { VisitValue(op->expr_); }
  void VisitValue(const ExprPtr& value) {
    if (auto call = As<Call>(value); call && IsOp(call, "tile.store") && !call->args_.empty()) {
      if (auto arg = AsVarLike(call->args_[0])) {
        auto& uses = uses_[arg.get()];
        ++uses.stores;
        if (StoreRepair(target_, call) == TileLayout::row_major) ++uses.nd_stores;
      }
    }
    VisitExpr(value);
  }
};

class BackendLayoutRepairMutator : public IRMutator {
 public:
  BackendLayoutRepairMutator(const backend::Backend* target, const LayoutUses& uses)
      : target_(target), uses_(uses) {}

  StmtPtr Rewrite(const StmtPtr& body) {
    auto rewritten = VisitStmt(body);
    return windows_.empty() ? rewritten : pass::CanonicalizeLayoutWindows(rewritten, windows_);
  }

  std::string NextTempName(const std::string& base, const std::vector<std::string>& qualifiers) {
    return auto_name::BuildName(auto_name::GetBaseName(base), qualifiers, "tmp",
                                static_cast<int>(temp_var_id_++));
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& original) override {
    auto op = As<AssignStmt>(IRMutator::VisitStmt_(original));
    auto call = As<Call>(op->value_);
    if (!call) {
      if (auto source = AsVarLike(op->value_)) {
        if (transposed_parents_.count(source.get())) transposed_parents_.insert(op->var_.get());
        if (auto it = windows_.find(source.get()); it != windows_.end()) {
          // A plain alias must not become a snapshot before a parent write.
          if (!GetTypeMemRef(op->var_->GetType())) {
            var_remap_[op->var_.get()] = source;
            return MakeSeqOrSingle({}, op->span_);
          }
          windows_.emplace(op->var_.get(), it->second);
        }
      }
      return op;
    }

    std::vector<StmtPtr> rewritten;
    if (IsOp(call, "tile.slice")) {
      auto window = RecordWindow(op->var_, call);
      if (window != call) return std::make_shared<AssignStmt>(op->var_, window, op->span_);
    }
    if (auto access = WindowAccess(call)) {
      if (IsOp(call, "tile.write")) {
        var_remap_[op->var_.get()] = call->args_[0];
        return std::make_shared<EvalStmt>(access, op->span_);
      }
      return std::make_shared<AssignStmt>(op->var_, access, op->span_);
    }
    // Earlier lowering can already have requested the swapped view, for
    // example when implementing an explicit transpose of a DN matrix.
    if (IsOp(call, "tile.transpose_view") || IsOp(call, "tile.transpose")) {
      const auto src = As<TileType>(call->args_[0]->GetType());
      const bool dn = src && IsFlatDnVecMatrix(*src);
      const bool copy = IsOp(call, "tile.transpose");
      if ((!copy || dn) && windows_.count(AsVarLike(call->args_[0]).get())) {
        auto view = TransposeView(call->args_[0], rewritten, call->span_, /*dense=*/false);
        // A load placed in Vec only during memory inference missed the
        // earlier DN transpose lowering. Its explicit copy is the extract.
        auto value =
            copy ? ExtractWindow(view, rewritten, call->span_, GetTypeMemRef(op->var_->GetType())) : view;
        auto binding = BindFlatResult(op, value);
        if (!copy) windows_.emplace(binding->var_.get(), view);
        rewritten.push_back(std::move(binding));
        return MakeSeqOrSingle(std::move(rewritten), op->span_);
      }
      if (!copy && dn) transposed_parents_.insert(op->var_.get());
    }
    if (auto store = RepairStore(call, rewritten)) {
      auto replacement = MutableCopy(op);
      replacement->value_ = store;
      rewritten.push_back(replacement);
      return MakeSeqOrSingle(std::move(rewritten), op->span_);
    }

    auto result_tile_type = As<TileType>(op->var_->GetType());
    // A user-written Vec move with a layout change needs the same permutation
    // as an implicit repair. A copy of a transposed window must read its parent pitch.
    if (IsOp(call, "tile.move") && !call->args_.empty() && result_tile_type &&
        IsFlatVecMatrix(*result_tile_type)) {
      const auto src = As<TileType>(call->args_[0]->GetType());
      const auto target_layout = tile_view_semantics::GetEffectiveTileLayout(*result_tile_type);
      if (src && IsFlatVecMatrix(*src) && !result_tile_type->memref_ &&
          call->GetAttr<bool>(tile_layout::kLayoutRequest, false) &&
          tile_view_semantics::GetEffectiveTileLayout(*src).SameOrder(target_layout)) {
        var_remap_[op->var_.get()] = call->args_[0];
        return MakeSeqOrSingle({}, op->span_);
      }
      if (src && target_layout.IsND() && tile_view_semantics::GetEffectiveTileLayout(*src).IsND()) {
        if (auto it = windows_.find(AsVarLike(call->args_[0]).get()); it != windows_.end()) {
          auto copy = ExtractWindow(it->second, rewritten, call->span_, result_tile_type->memref_);
          rewritten.push_back(BindFlatResult(op, copy));
          return MakeSeqOrSingle(std::move(rewritten), op->span_);
        }
      }
      if (src && IsFlatVecMatrix(*src) &&
          !tile_view_semantics::GetEffectiveTileLayout(*src).SameOrder(target_layout)) {
        auto nd = nd_results_.find(AsVarLike(call->args_[0]).get());
        if (nd != nd_results_.end()) {
          var_remap_[op->var_.get()] = nd->second;
          return MakeSeqOrSingle({}, op->span_);
        }
        auto converted = ConvertFlatVec(call->args_[0], target_layout.blayout, rewritten, call->span_,
                                        result_tile_type->memref_);
        rewritten.push_back(BindFlatResult(op, converted));
        return MakeSeqOrSingle(std::move(rewritten), op->span_);
      }
    }

    const auto repairs = PlanRepairs(target_, call, op->var_->GetType());
    if (repairs.Empty()) return op;

    // Tuple projections, tensor destinations and scalar results keep their
    // own shapes. Reshaping an operand could change their inferred extents.
    if (!result_tile_type) {
      auto replacement = MutableCopy(op);
      replacement->value_ = RepairInputs(call, repairs.inputs, op->var_->name_hint_, false, rewritten);
      rewritten.push_back(replacement);
      return MakeSeqOrSingle(std::move(rewritten), op->span_);
    }

    const bool restoration_reshapes_result = repairs.restore_output && IsColumnVector(result_tile_type);
    const std::vector<ExprPtr> expected_result_shape =
        restoration_reshapes_result ? MakeRowVectorShape(result_tile_type) : result_tile_type->shape_;

    CallPtr repaired_call;
    // Try the cheap column-vector reshape first, then retry without
    // reshaping if the operation changed its result extent.
    for (const bool allow_vector_reshape : {restoration_reshapes_result, false}) {
      rewritten.clear();
      repaired_call =
          RepairInputs(call, repairs.inputs, op->var_->name_hint_, allow_vector_reshape, rewritten);
      auto repaired_result = As<TileType>(repaired_call->GetType());
      if (!repaired_result ||
          tile_view_semantics::ShapeExprListsEquivalent(repaired_result->shape_, expected_result_shape)) {
        break;
      }
      // The second round has no shortcut left to drop, so a mismatch there
      // is the operator disagreeing with its own declared result -- a bug in
      // the layout declaration, not something the pass can repair.
      INTERNAL_CHECK_SPAN(allow_vector_reshape, call->span_)
          << "Internal error: ResolveBackendOpLayouts repaired " << call->op_->name_
          << " into a call whose result shape " << FormatShape(repaired_result->shape_)
          << " does not match the assignment target's " << FormatShape(expected_result_shape)
          << " even with every operand kept at its original extent. The operator's row_major "
             "declaration and its type deduction disagree.";
    }

    if (auto write = RestoreDestination(call, repaired_call, rewritten)) {
      auto replacement = MutableCopy(op);
      replacement->value_ = write;
      rewritten.push_back(replacement);
      return MakeSeqOrSingle(std::move(rewritten), op->span_);
    }

    if (repairs.restore_output) {
      // Type deduction on the rebuilt call may leave its memory unspecified.
      // Memory inference has already run, so keep the resolved Vec space.
      const bool flat = IsFlatVecMatrix(*result_tile_type);
      if (flat) repaired_call = InVec(repaired_call);
      auto row_major_var = std::make_shared<Var>(NextTempName(op->var_->name_hint_, {"row_major"}),
                                                 repaired_call->GetType(), call->span_);
      rewritten.push_back(std::make_shared<AssignStmt>(row_major_var, repaired_call, op->span_));

      CallPtr restore_call;
      if (flat) {
        const auto uses = uses_.Get(op->var_);
        const bool stores_only = uses.stores == uses.total && uses.nd_stores > 0;
        const bool forward_nd = uses.total == 1 && uses.feeds_next_nd &&
                                CanForwardND(result_tile_type, As<TileType>(row_major_var->GetType()));
        if (!result_tile_type->memref_ && (stores_only || forward_nd)) {
          nd_results_.emplace(op->var_.get(), row_major_var);
          if (forward_nd || uses.nd_stores == uses.total) {
            return MakeSeqOrSingle(std::move(rewritten), op->span_);
          }
        }
        restore_call = ConvertFlatVec(row_major_var, TileLayout::col_major, rewritten, call->span_,
                                      result_tile_type->memref_);
      } else if (IsColumnVector(result_tile_type)) {
        restore_call = Reshape(row_major_var, result_tile_type->shape_, call->span_);
      } else {
        const auto target_layout = tile_view_semantics::GetEffectiveTileLayout(*result_tile_type);
        restore_call = MoveWithinSpace(row_major_var, result_tile_type, target_layout, call->span_);
      }
      rewritten.push_back(flat ? BindFlatResult(op, restore_call)
                               : std::make_shared<AssignStmt>(op->var_, restore_call, op->span_));
      return MakeSeqOrSingle(std::move(rewritten), op->span_);
    }

    auto replacement = MutableCopy(op);
    replacement->value_ = repaired_call;
    rewritten.push_back(std::move(replacement));
    return MakeSeqOrSingle(std::move(rewritten), op->span_);
  }

  StmtPtr VisitStmt_(const EvalStmtPtr& original) override {
    auto op = As<EvalStmt>(IRMutator::VisitStmt_(original));
    auto call = As<Call>(op->expr_);
    if (!call) {
      return op;
    }
    if (auto access = WindowAccess(call)) return std::make_shared<EvalStmt>(access, op->span_);

    std::vector<StmtPtr> rewritten;
    if (auto store = RepairStore(call, rewritten)) {
      auto replacement = MutableCopy(op);
      replacement->expr_ = store;
      rewritten.push_back(replacement);
      return MakeSeqOrSingle(std::move(rewritten), op->span_);
    }
    const auto repairs = PlanRepairs(target_, call, nullptr);
    if (repairs.Empty()) return op;

    auto replacement = MutableCopy(op);
    auto repaired = RepairInputs(call, repairs.inputs, "layout_fix", true, rewritten);
    if (auto write = RestoreDestination(call, repaired, rewritten)) {
      Bind(write, NextTempName("layout", {"writeback"}), rewritten);
      return MakeSeqOrSingle(std::move(rewritten), op->span_);
    }
    replacement->expr_ = repaired;
    rewritten.push_back(std::move(replacement));
    return MakeSeqOrSingle(std::move(rewritten), op->span_);
  }

 private:
  static CallPtr InVec(const CallPtr& call, const std::optional<MemRefPtr>& memref = std::nullopt) {
    auto type = CloneTypeWithMemRef(call->GetType(), memref, MemorySpace::Vec);
    return std::make_shared<Call>(call->op_, call->args_, call->kwargs_, call->attrs_, type, call->span_);
  }

  static VarPtr Bind(const CallPtr& call, const std::string& name, std::vector<StmtPtr>& stmts) {
    auto var = std::make_shared<Var>(name, call->GetType(), call->span_);
    stmts.push_back(std::make_shared<AssignStmt>(var, call, call->span_));
    return var;
  }

  // A physical write drops the input's fillpad guarantee. Rebind users to
  // the actual result descriptor while preserving the declared storage.
  AssignStmtPtr BindFlatResult(const AssignStmtPtr& op, const CallPtr& value) {
    auto type = CloneTypeWithMemRef(value->GetType(), GetTypeMemRef(op->var_->GetType()), MemorySpace::Vec);
    auto var = std::make_shared<Var>(op->var_->name_hint_, type, op->var_->span_);
    var_remap_[op->var_.get()] = var;
    if (auto nd = nd_results_.find(op->var_.get()); nd != nd_results_.end()) {
      nd_results_.emplace(var.get(), nd->second);
    }
    return std::make_shared<AssignStmt>(var, value, op->span_);
  }

  static ExprPtr WindowIndices(const CallPtr& window, const ExprPtr& indices, const Span& span) {
    const auto outer = As<MakeTuple>(window->args_[2]);
    const auto inner = As<MakeTuple>(indices);
    INTERNAL_CHECK_SPAN(outer && inner && outer->elements_.size() == 2 && inner->elements_.size() == 2, span)
        << "Expected two offsets for a 2-D Vec slice";
    auto offsets = inner->elements_;
    for (size_t i = 0; i < offsets.size(); ++i) {
      const auto& start = outer->elements_[i];
      auto sum = arith::TryConstFoldBinary(ObjectKind::Add, start, offsets[i]);
      offsets[i] = sum ? sum : MakeAdd(start, offsets[i], span);
    }
    return tile_conversion_utils::MakeShapeTuple(offsets, span);
  }

  // Scalar access uses a linear index. Only the parent has the right
  // pitch, and a write must update that storage even for an unaligned view.
  CallPtr WindowAccess(const CallPtr& call) const {
    if (!IsOp(call, "tile.read") && !IsOp(call, "tile.write")) return nullptr;
    auto it = windows_.find(AsVarLike(call->args_[0]).get());
    if (it == windows_.end()) return nullptr;
    auto args = call->args_;
    args[0] = it->second->args_[0];
    args[1] = WindowIndices(it->second, args[1], call->span_);
    auto access = OpRegistry::GetInstance().Create(call->op_->name_, args, call->kwargs_, call->span_);
    return transform_utils::PreserveCallAttrs(call, access);
  }

  // Compose nested windows once, including a full slice of a subview.
  // The root supplies the pitch, and the leaf supplies the valid extents.
  CallPtr RecordWindow(const VarPtr& result, const CallPtr& slice) {
    const auto tile = As<TileType>(result->GetType());
    const auto base = As<TileType>(slice->args_[0]->GetType());
    if (!tile || !base || tile->GetMemorySpace() != MemorySpace::Vec || tile->shape_.size() != 2 ||
        tile->dtype_.IsPackedFp4()) {
      return slice;
    }
    if (slice->args_.size() == 5) {
      const auto drop_dims = As<MakeTuple>(slice->args_[4]);
      if (!drop_dims || !drop_dims->elements_.empty()) return slice;
    }
    const auto source = AsVarLike(slice->args_[0]).get();
    auto it = windows_.find(source);
    if (it == windows_.end()) {
      // A single column of an ND matrix has the same stride as a row
      // of its DN transpose, even when the first element is aligned.
      if (!IsFlatVecMatrix(*base) ||
          (!IsFlatDnVecMatrix(*base) && !transposed_parents_.count(source) && !IsColumnVector(tile))) {
        return slice;
      }
      if (!PhysicalShapesEqual(tile->shape_, base->shape_)) {
        windows_.emplace(result.get(), slice);
      } else if (transposed_parents_.count(source)) {
        // A full-size slice retains the pitch for any subsequent subview.
        transposed_parents_.insert(result.get());
      }
      return slice;
    }
    auto window = MutableCopy(slice);
    window->args_[0] = it->second->args_[0];
    window->args_[2] = WindowIndices(it->second, slice->args_[2], slice->span_);
    window->args_.resize(4);
    window->args_[3] = tile_conversion_utils::MakeShapeTuple(GetValidShape(tile), slice->span_);
    windows_.emplace(result.get(), window);
    return window;
  }

  // Swap the parent's axes and the window coordinates together. A view
  // remains an alias, while the physical transpose needs a dense source.
  CallPtr TransposeView(const ExprPtr& input, std::vector<StmtPtr>& stmts, const Span& span, bool dense) {
    auto& registry = OpRegistry::GetInstance();
    auto it = windows_.find(AsVarLike(input).get());
    if (it == windows_.end()) return registry.Create("tile.transpose_view", {input}, span);
    const auto& slice = it->second;
    const auto offsets = As<MakeTuple>(slice->args_[2]);
    INTERNAL_CHECK_SPAN(offsets && offsets->elements_.size() == 2, span)
        << "Expected two offsets for a 2-D Vec slice";
    auto parent = Bind(registry.Create("tile.transpose_view", {slice->args_[0]}, span),
                       NextTempName("layout", {"parent"}), stmts);
    const auto tile = As<TileType>(input->GetType());
    auto shape = tile_conversion_utils::MakeShapeTuple({tile->shape_[1], tile->shape_[0]}, span);
    const auto valid = GetValidShape(tile);
    const std::vector<ExprPtr> swapped{valid[1], valid[0]};
    auto origin = tile_conversion_utils::MakeShapeTuple({offsets->elements_[1], offsets->elements_[0]}, span);
    auto view = registry.Create(
        "tile.slice", {parent, shape, origin, tile_conversion_utils::MakeShapeTuple(swapped, span)}, span);
    return dense ? ExtractWindow(view, stmts, span) : view;
  }

  // A Vec TMOV reads a dense source. TEXTRACT can address a smaller window
  // within the original parent and write to the requested destination.
  CallPtr ExtractWindow(const CallPtr& view, std::vector<StmtPtr>& stmts, const Span& span,
                        const std::optional<MemRefPtr>& destination = std::nullopt) {
    auto& registry = OpRegistry::GetInstance();
    const auto& args = view->args_;
    const auto& offsets = As<MakeTuple>(args[2])->elements_;
    auto extract = InVec(registry.Create("tile.extract", {args[0], offsets[0], offsets[1], args[1]},
                                         {{"target_memory", MemorySpace::Vec}}, span),
                         destination);
    auto valid = GetValidShape(As<TileType>(view->GetType()));
    if (ValidExtentsEqual(GetValidShape(As<TileType>(extract->GetType())), valid)) return extract;
    auto window = Bind(extract, NextTempName("layout", {"window"}), stmts);
    return registry.Create("tile.set_validshape", {window, valid[0], valid[1]}, span);
  }

  // A same-shape Vec TMOV copies bytes in linear order. To change their
  // order while preserving logical coordinates, pair a zero-copy swap of
  // axes with a physical transpose. TTRANS requires row-major operands, so
  // the view goes before it for DN -> ND and after it for ND -> DN.
  CallPtr ConvertFlatVec(ExprPtr input, TileLayout target, std::vector<StmtPtr>& stmts, const Span& span,
                         const std::optional<MemRefPtr>& destination = std::nullopt) {
    auto& registry = OpRegistry::GetInstance();
    auto type = As<TileType>(input->GetType());
    CHECK_SPAN(CanTransposeFlatVec(type->dtype_), span)
        << "Vec ND/DN conversion requires unpacked 8-, 16- or 32-bit elements, got "
        << type->dtype_.ToString();
    if (target == TileLayout::row_major) {
      input =
          Bind(TransposeView(input, stmts, span, /*dense=*/true), NextTempName("layout", {"view"}), stmts);
    } else if (auto it = windows_.find(AsVarLike(input).get()); it != windows_.end()) {
      input = Bind(ExtractWindow(it->second, stmts, span), NextTempName("layout", {"window"}), stmts);
    }
    // PTOAS accepts TTRANS on signed bytes, but not on FP8 payloads. Alias
    // the row-major operand and result to preserve every bit, including NaNs.
    const auto dtype = type->dtype_;
    if (IsMxFp8DataType(dtype)) {
      auto bytes = registry.Create("tile.reinterpret_view", {input}, {{"dtype", DataType::INT8}}, span);
      input = Bind(bytes, NextTempName("layout", {"bytes"}), stmts);
    }
    // FlattenTileNdTo2D has already run. Supply the source-shaped scratch
    // operand explicitly so every planner sees its lifetime and storage.
    auto create = tile_conversion_utils::CreateTransposeScratch(*As<TileType>(input->GetType()), span);
    auto tmp = Bind(create, NextTempName("layout", {"scratch"}), stmts);
    // Only TTRANS writes storage. Both trailing views alias its result, so
    // InitMemRef must see the user's binding on the physical write itself.
    auto transposed =
        InVec(registry.Create("tile.transpose",
                              {input, MakeIndexConst(0, span), MakeIndexConst(1, span), tmp}, span),
              destination);
    if (IsMxFp8DataType(dtype)) {
      auto bytes = Bind(transposed, NextTempName("layout", {"transposed_bytes"}), stmts);
      transposed = registry.Create("tile.reinterpret_view", {bytes}, {{"dtype", dtype}}, span);
    }
    if (target == TileLayout::row_major) return transposed;
    auto data = Bind(transposed, NextTempName("layout", {"transposed"}), stmts);
    return registry.Create("tile.transpose_view", {data}, span);
  }

  // A destination-passing operation must both reuse its ND argument at
  // codegen and make the update visible through aliases of the original DN
  // destination. A fresh, single-use load has no other readers to update.
  CallPtr RestoreDestination(const CallPtr& call, const CallPtr& repaired, std::vector<StmtPtr>& stmts) {
    auto& registry = OpRegistry::GetInstance();
    const auto reuse = registry.GetEntry(call->op_->name_).GetOutputReusesInputArg();
    if (!reuse) return nullptr;
    INTERNAL_CHECK_SPAN(*reuse < call->args_.size(), call->span_)
        << "Invalid destination argument for " << call->op_->name_;
    if (call->args_[*reuse] == repaired->args_[*reuse]) return nullptr;
    const auto& dst = call->args_[*reuse];
    const auto type = As<TileType>(dst->GetType());
    if (!type || !IsFlatVecMatrix(*type)) return nullptr;
    const auto uses = uses_.Get(AsVarLike(dst));
    if (uses.fresh_load && uses.total == 1 && !type->memref_) return nullptr;

    auto result = Bind(repaired, NextTempName("layout", {"updated"}), stmts);
    auto dn = ConvertFlatVec(result, TileLayout::col_major, stmts, call->span_);
    auto value = Bind(dn, NextTempName("layout", {"restored"}), stmts);
    return registry.Create("tile.assemble",
                           {dst, value, tile_conversion_utils::MakeZeroOffsets(2, call->span_)}, call->span_);
  }

  CallPtr RepairInputs(const CallPtr& call, const std::vector<InputRepair>& repairs, const std::string& base,
                       bool allow_vector_reshape, std::vector<StmtPtr>& stmts) {
    auto args = call->args_;
    // Repeated operands such as add(x, x) share one conversion. Keep the
    // cache local to this call so writes between statements stay visible.
    std::unordered_map<const Var*, VarPtr> converted;
    for (const auto& [i, type, can_reshape] : repairs) {
      const auto src = AsVarLike(args[i]);
      if (auto it = nd_results_.find(src.get()); it != nd_results_.end()) {
        args[i] = it->second;
        continue;
      }
      if (auto it = converted.find(src.get()); it != converted.end()) {
        args[i] = it->second;
        continue;
      }
      const auto name = NextTempName(base, {auto_name::RowMajorQualifier(), auto_name::ArgQualifier(i)});
      CallPtr repair;
      if (allow_vector_reshape && can_reshape) {
        repair = Reshape(args[i], MakeRowVectorShape(type), call->span_);
      } else if (IsFlatVecMatrix(*type)) {
        repair = ConvertFlatVec(args[i], TileLayout::row_major, stmts, call->span_);
      } else {
        repair = MoveWithinSpace(args[i], type, TileLayoutSpec::ND(), call->span_);
      }
      auto result = Bind(repair, name, stmts);
      if (src) converted.emplace(src.get(), result);
      args[i] = result;
    }
    const auto rebuilt = OpRegistry::GetInstance().Create(call->op_->name_, args, call->kwargs_, call->span_);
    return std::make_shared<Call>(call->op_, std::move(args), call->kwargs_, call->attrs_, rebuilt->GetType(),
                                  call->span_);
  }

  CallPtr RepairStore(const CallPtr& call, std::vector<StmtPtr>& stmts) {
    auto target = StoreRepair(target_, call);
    if (!target) return nullptr;
    auto store = MutableCopy(call);
    const auto& source = call->args_[0];
    auto nd = nd_results_.find(AsVarLike(source).get());
    if (nd != nd_results_.end()) {
      store->args_[0] = nd->second;
    } else {
      auto converted = ConvertFlatVec(source, *target, stmts, call->span_);
      store->args_[0] = Bind(converted, NextTempName("layout", {"store"}), stmts);
    }
    return store;
  }

  const backend::Backend* target_;
  const LayoutUses& uses_;
  std::unordered_map<const Var*, VarPtr> nd_results_;
  // Non-identity DN slices and the corresponding swapped ND views.
  pass::LayoutWindows windows_;
  std::unordered_set<const Var*> transposed_parents_;
  size_t temp_var_id_ = 0;
};

FunctionPtr RewriteFunction(const FunctionPtr& func) {
  if (!IsInCoreType(func->func_type_)) {
    return func;
  }
  const auto* target = tile_layout::TryGetBackend();
  if (!target) return func;

  LayoutUses uses(target);
  uses.VisitStmt(func->body_);
  BackendLayoutRepairMutator mutator(target, uses);
  auto new_body = mutator.Rewrite(func->body_);
  if (new_body.get() == func->body_.get()) {
    return func;
  }

  auto new_func = MutableCopy(func);
  new_func->body_ = new_body;
  // Re-flatten nested SeqStmts emitted by MakeSeqOrSingle so the pass
  // preserves NormalizedStmtStructure.
  return ::pypto::ir::NormalizeStmtStructure(new_func);
}

}  // namespace

namespace pass {

Pass ResolveBackendOpLayouts() {
  return CreateFunctionPass(RewriteFunction, "ResolveBackendOpLayouts", kResolveBackendOpLayoutsProperties);
}

}  // namespace pass

}  // namespace ir
}  // namespace pypto
