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
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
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
#include "pypto/ir/transforms/utils/packed_fp4_cast.h"
#include "pypto/ir/transforms/utils/tile_conversion_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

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

bool IsConstOne(const ExprPtr& expr) { return IsConstValue(expr, 1); }

bool IsColumnVectorColMajor(const TileTypePtr& tile_type) {
  return tile_type && tile_type->shape_.size() == 2 && IsConstOne(tile_type->shape_[1]) &&
         tile_view_semantics::GetEffectiveTileLayout(*tile_type).blayout == TileLayout::col_major;
}

bool IsColumnVector(const TileTypePtr& tile_type) {
  return tile_type && tile_type->shape_.size() == 2 && IsConstOne(tile_type->shape_[1]);
}

bool RequiresRowMajor(const std::optional<TileLayout>& required_layout) {
  return required_layout.has_value() && required_layout.value() == TileLayout::row_major;
}

bool IsRowMajor(const TileTypePtr& tile_type) {
  return !tile_type || tile_view_semantics::GetEffectiveTileLayout(*tile_type).IsRowMajor();
}

CallPtr CreateReshapeCall(const ExprPtr& input, const std::vector<ExprPtr>& shape, const Span& span) {
  return OpRegistry::GetInstance().Create("tile.reshape",
                                          {input, tile_conversion_utils::MakeShapeTuple(shape, span)}, span);
}

std::vector<ExprPtr> MakeRowVectorShape(const TileTypePtr& tile_type) {
  INTERNAL_CHECK(IsColumnVector(tile_type))
      << "ResolveBackendOpLayouts expects a [N,1] tile for vector repair";
  return {std::make_shared<ConstInt>(1, DataType::INDEX, Span::unknown()), tile_type->shape_[0]};
}

MemorySpace GetRepairTargetMemory(const TileTypePtr& tile_type) {
  INTERNAL_CHECK(tile_type)
      << "ResolveBackendOpLayouts expects synthesized tile.move repairs to use tile inputs";
  const auto& memory_space = tile_type->memory_space_;
  INTERNAL_CHECK(memory_space.has_value())
      << "ResolveBackendOpLayouts expects synthesized tile.move repairs to preserve memory space";
  return *memory_space;
}

CallPtr CreateLayoutMoveCall(const ExprPtr& input, MemorySpace target_memory, const TileLayoutSpec& layout,
                             const Span& span) {
  // tile.move accepts order overrides. Its destination determines the box size.
  auto expr = OpRegistry::GetInstance().Create(
      "tile.move", {input},
      {{"target_memory", target_memory}, {"blayout", layout.blayout}, {"slayout", layout.slayout}}, span);
  auto call = As<Call>(expr);
  INTERNAL_CHECK_SPAN(call, span) << "ResolveBackendOpLayouts: tile.move must produce a Call";
  return call;
}

bool NeedsRowMajorInput(const backend::BackendTileLayoutSpec& spec, size_t i, const TileTypePtr& type) {
  if (!type || IsRowMajor(type)) return false;
  if (i == 0 && spec.row_major_matrix && IsFlatVecMatrix(*type)) return true;
  return i < spec.input_layouts.size() && RequiresRowMajor(spec.input_layouts[i]);
}

bool NeedsInputRepair(const CallPtr& call, const backend::BackendTileLayoutSpec& spec) {
  if (IsDensePackedFp4DnCast(call) ||
      (IsDirectFp4E2M1ToFp8Cast(call) &&
       HasDirectFp4ToFp8SourceGeometry(As<TileType>(call->args_[0]->GetType())))) {
    return false;
  }
  for (size_t i = 0; i < call->args_.size(); ++i) {
    if (NeedsRowMajorInput(spec, i, As<TileType>(call->args_[i]->GetType()))) return true;
  }
  return false;
}

bool NeedsOutputRepair(const TileTypePtr& result_tile_type, const backend::BackendTileLayoutSpec& spec) {
  return result_tile_type && !IsRowMajor(result_tile_type) &&
         (RequiresRowMajor(spec.output_layout) ||
          (spec.row_major_matrix && IsFlatVecMatrix(*result_tile_type)));
}

bool NeedsRepair(const CallPtr& call, const TileTypePtr& result_tile_type,
                 const backend::BackendTileLayoutSpec& spec) {
  if (IsDensePackedFp4DnCast(call) ||
      (IsDirectFp4E2M1ToFp8Cast(call) &&
       HasDirectFp4ToFp8SourceGeometry(As<TileType>(call->args_[0]->GetType())))) {
    return false;
  }
  return NeedsInputRepair(call, spec) || NeedsOutputRepair(result_tile_type, spec);
}

/// Shape the repaired call must still produce for the restoration below to be
/// able to hand @p result_tile_type back to the assignment target.
///
/// The `[M, 1]` -> `[1, M]` operand reshape is a shortcut over `tile.move`,
/// and it silently assumes the operator's result shape is *transparent* to it:
/// true for the elementwise families, whose result shape is their operand
/// shape, and false for an operator that derives its result extent from the
/// operand's column count. `tile.cmp` / `tile.cmps` are the latter -- their
/// packed predicate mask is `[M, round_up(ceil(N/8), 32)]`, so reshaping a
/// `[16, 1]` operand to `[1, 16]` turns a `[16, 32]` mask into a `[1, 32]` one,
/// and neither restoration path can put that back: the reshape arm is only
/// reached for a column-vector result, and the `tile.move` arm preserves the
/// shape it is given. The caller compares against this and retries without the
/// shortcut, which keeps every operand at its original extent.
std::vector<ExprPtr> ExpectedRepairedResultShape(const TileTypePtr& result_tile_type,
                                                 bool restoration_reshapes_result) {
  if (restoration_reshapes_result) {
    return MakeRowVectorShape(result_tile_type);
  }
  return result_tile_type->shape_;
}

std::optional<TileLayout> StoreRepair(const CallPtr& call) {
  if (!IsOp(call, "tile.store") || call->args_.size() < 3) return std::nullopt;
  const auto src = As<TileType>(call->args_[0]->GetType());
  const auto dst = AsTensorTypeLike(call->args_[2]->GetType());
  if (!src || !dst) return std::nullopt;
  return FlatVecStoreRepair(*src, *dst);
}

// Layout requirements alone do not imply that an op is pure or preserves
// coordinates. Only forward between these shape-preserving unary operations.
bool IsRowMajorUnary(const CallPtr& call) {
  if (!call || call->args_.size() != 1 ||
      !(IsOp(call, "tile.exp") || IsOp(call, "tile.sqrt") || IsOp(call, "tile.abs"))) {
    return false;
  }
  const auto* spec = backend::GetBackend()->GetTileLayoutSpec(call->op_->name_);
  return spec && !spec->input_layouts.empty() && RequiresRowMajor(spec->input_layouts[0]) &&
         RequiresRowMajor(spec->output_layout);
}

// The ND temporary must represent the same logical tile, including a
// partial tile's valid extents. A reshape or a boxed result cannot substitute.
bool CanForwardND(const TileTypePtr& original, const TileTypePtr& repaired) {
  return original && repaired && IsFlatVecMatrix(*repaired) && IsRowMajor(repaired) &&
         original->dtype_ == repaired->dtype_ && PhysicalShapesEqual(original->shape_, repaired->shape_) &&
         ValidExtentsEqual(GetValidShape(original), GetValidShape(repaired));
}

// Count all uses before dropping a DN binding. A later alias or yield can
// still require that binding even if the very next operation consumes ND.
class LayoutUses : public IRVisitor {
 public:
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
  std::unordered_map<const Var*, Counts> uses_;
  void VisitStmt_(const SeqStmtsPtr& op) override {
    // Adjacency within one sequence rules out intervening writes and crossing
    // control-flow boundaries. Nested sequences track their own predecessor.
    VarPtr previous;
    for (const auto& stmt : op->stmts_) {
      auto assign = As<AssignStmt>(stmt);
      auto call = assign ? As<Call>(assign->value_) : nullptr;
      const bool unary = IsRowMajorUnary(call);
      if (previous && call && call->args_.size() == 1 && call->args_[0] == previous) {
        // A gather bridge may request ND immediately after an ND unary op.
        // Forward only into an unbound, shape-preserving conversion.
        const auto target = As<TileType>(assign->var_->GetType());
        uses_[previous.get()].feeds_next_nd =
            unary || (IsOp(call, "tile.move") && target && !target->memref_ &&
                      CanForwardND(As<TileType>(previous->GetType()), target));
      }
      previous = unary ? assign->var_ : nullptr;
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
        if (StoreRepair(call) == TileLayout::row_major) ++uses.nd_stores;
      }
    }
    VisitExpr(value);
  }
};

class BackendLayoutRepairMutator : public IRMutator {
 public:
  explicit BackendLayoutRepairMutator(const LayoutUses& uses) : uses_(uses) {}

  std::string NextTempName(const std::string& base, const std::vector<std::string>& qualifiers) {
    return auto_name::BuildName(auto_name::GetBaseName(base), qualifiers, "tmp",
                                static_cast<int>(temp_var_id_++));
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& original) override {
    auto op = As<AssignStmt>(IRMutator::VisitStmt_(original));
    auto call = As<Call>(op->value_);
    if (!call) {
      return op;
    }

    std::vector<StmtPtr> rewritten;
    if (auto store = RepairStore(call, rewritten)) {
      auto replacement = MutableCopy(op);
      replacement->value_ = store;
      rewritten.push_back(replacement);
      return MakeSeqOrSingle(std::move(rewritten), op->span_);
    }

    auto result_tile_type = As<TileType>(op->var_->GetType());
    // A user-written Vec move with a layout change needs the same permutation
    // as an implicit repair. Leave copies and cross-memory routes untouched.
    if (IsOp(call, "tile.move") && !call->args_.empty() && result_tile_type &&
        IsFlatVecMatrix(*result_tile_type)) {
      const auto src = As<TileType>(call->args_[0]->GetType());
      const auto target_layout = tile_view_semantics::GetEffectiveTileLayout(*result_tile_type);
      if (src && IsFlatVecMatrix(*src) &&
          !tile_view_semantics::GetEffectiveTileLayout(*src).SameOrder(target_layout)) {
        auto nd = nd_results_.find(AsVarLike(call->args_[0]).get());
        if (nd != nd_results_.end()) {
          var_remap_[op->var_.get()] = nd->second;
          return MakeSeqOrSingle({}, op->span_);
        }
        auto replacement = MutableCopy(op);
        replacement->value_ = ConvertFlatVec(call->args_[0], target_layout.blayout, rewritten, call->span_,
                                             result_tile_type->memref_);
        // TTRANS creates a fresh tile. In particular it does not carry a
        // fillpad descriptor through the physical write. Keep all uses of
        // the binding in sync with the new view and retain any explicit slot.
        auto type =
            CloneTypeWithMemRef(replacement->value_->GetType(), result_tile_type->memref_, MemorySpace::Vec);
        replacement->var_ = std::make_shared<Var>(op->var_->name_hint_, type, op->var_->span_);
        var_remap_[op->var_.get()] = replacement->var_;
        rewritten.push_back(replacement);
        return MakeSeqOrSingle(std::move(rewritten), op->span_);
      }
    }

    auto* layout_spec = backend::GetBackend()->GetTileLayoutSpec(call->op_->name_);
    if (!layout_spec || !NeedsRepair(call, result_tile_type, *layout_spec)) {
      return op;
    }

    // Compare-form gather writes two row-major outputs. Only its source
    // needs repair, and the workspace and tuple projections stay unchanged.
    if (IsOp(call, "tile.gather_compare")) {
      auto replacement = MutableCopy(op);
      replacement->value_ = RepairInputs(call, *layout_spec, op->var_->name_hint_, false, rewritten);
      rewritten.push_back(replacement);
      return MakeSeqOrSingle(std::move(rewritten), op->span_);
    }

    INTERNAL_CHECK_SPAN(result_tile_type, op->span_)
        << "ResolveBackendOpLayouts expects constrained op assignment targets to be TileType";

    const bool restoration_reshapes_result =
        NeedsOutputRepair(result_tile_type, *layout_spec) && IsColumnVector(result_tile_type);
    const std::vector<ExprPtr> expected_result_shape =
        ExpectedRepairedResultShape(result_tile_type, restoration_reshapes_result);

    CallPtr repaired_call;
    // Try the cheap column-vector reshape first, then retry without
    // reshaping if the operation changed its result extent.
    for (const bool allow_vector_reshape : {true, false}) {
      rewritten.clear();
      repaired_call = RepairInputs(call, *layout_spec, op->var_->name_hint_, allow_vector_reshape, rewritten);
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

    if (NeedsOutputRepair(result_tile_type, *layout_spec)) {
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
        restore_call = CreateReshapeCall(row_major_var, result_tile_type->shape_, call->span_);
      } else {
        const auto target_layout = tile_view_semantics::GetEffectiveTileLayout(*result_tile_type);
        restore_call = CreateLayoutMoveCall(row_major_var, GetRepairTargetMemory(result_tile_type),
                                            target_layout, call->span_);
      }
      auto replacement = MutableCopy(op);
      replacement->value_ = restore_call;
      rewritten.push_back(std::move(replacement));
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

    std::vector<StmtPtr> rewritten;
    if (auto store = RepairStore(call, rewritten)) {
      auto replacement = MutableCopy(op);
      replacement->expr_ = store;
      rewritten.push_back(replacement);
      return MakeSeqOrSingle(std::move(rewritten), op->span_);
    }
    auto* layout_spec = backend::GetBackend()->GetTileLayoutSpec(call->op_->name_);
    if (!layout_spec || !NeedsInputRepair(call, *layout_spec)) {
      return op;
    }

    auto replacement = MutableCopy(op);
    auto repaired = RepairInputs(call, *layout_spec, "layout_fix", true, rewritten);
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
      input = Bind(registry.Create("tile.transpose_view", {input}, span), NextTempName("layout", {"view"}),
                   stmts);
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
    if (!reuse || call->args_[*reuse] == repaired->args_[*reuse]) return nullptr;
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

  CallPtr RepairInputs(const CallPtr& call, const backend::BackendTileLayoutSpec& spec,
                       const std::string& base, bool allow_vector_reshape, std::vector<StmtPtr>& stmts) {
    auto args = call->args_;
    // Repeated operands such as add(x, x) share one conversion. Keep the
    // cache local to this call so writes between statements stay visible.
    std::unordered_map<const Var*, VarPtr> converted;
    for (size_t i = 0; i < args.size(); ++i) {
      const auto type = As<TileType>(args[i]->GetType());
      if (!NeedsRowMajorInput(spec, i, type)) continue;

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
      if (allow_vector_reshape && IsColumnVectorColMajor(type)) {
        repair = CreateReshapeCall(args[i], MakeRowVectorShape(type), call->span_);
      } else if (IsFlatVecMatrix(*type)) {
        repair = ConvertFlatVec(args[i], TileLayout::row_major, stmts, call->span_);
      } else {
        repair =
            CreateLayoutMoveCall(args[i], GetRepairTargetMemory(type), TileLayoutSpec::ND(), call->span_);
      }
      auto result = Bind(repair, name, stmts);
      if (src) converted.emplace(src.get(), result);
      args[i] = result;
    }
    return OpRegistry::GetInstance().Create(call->op_->name_, args, call->kwargs_, call->span_);
  }

  CallPtr RepairStore(const CallPtr& call, std::vector<StmtPtr>& stmts) {
    auto target = StoreRepair(call);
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

  const LayoutUses& uses_;
  std::unordered_map<const Var*, VarPtr> nd_results_;
  size_t temp_var_id_ = 0;
};

FunctionPtr RewriteFunction(const FunctionPtr& func) {
  if (!IsInCoreType(func->func_type_)) {
    return func;
  }
  if (!backend::BackendConfig::IsConfigured()) {
    return func;
  }

  LayoutUses uses;
  uses.VisitStmt(func->body_);
  BackendLayoutRepairMutator mutator(uses);
  auto new_body = mutator.VisitStmt(func->body_);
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
