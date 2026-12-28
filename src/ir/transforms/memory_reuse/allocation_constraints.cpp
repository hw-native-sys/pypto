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

#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/backend/common/buffer_axis_recipes.h"
#include "pypto/backend/common/buffer_conversion_recipes.h"
#include "pypto/backend/common/buffer_elementwise_recipes.h"
#include "pypto/backend/common/buffer_indexed_recipes.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/utils/allocation_constraint_analysis.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/buffer_ir_selection.h"
#include "pypto/ir/transforms/utils/buffer_tuple_results.h"
#include "pypto/ir/transforms/utils/buffer_view_analysis.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/lifetime_analysis.h"
#include "pypto/ir/transforms/utils/memref_collectors.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/tile_buf_signature.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/memory_reuse/internal.h"
#include "src/ir/transforms/memory_reuse/storage.h"

namespace pypto {
namespace ir {
namespace {
using memory_reuse::ForbidAliasMap;
using memory_reuse::GetOutputAliasRule;
using memory_reuse::HazardInputs;
using memory_reuse::TileMemRefBase;

// ---------------------------------------------------------------------------
// Ascend910 split-AIV  load + tpop_from_aic  in-place hazard
// ---------------------------------------------------------------------------
//
// On Ascend910 AIV functions with a non-None SplitMode, an op that consumes
// BOTH a tile.load result (or a legal-view descendant of one) AND a
// tile.tpop_from_aic value must not write its output into the same physical
// buffer as the load result it reads.  Letting the writer's output reuse that
// buffer (an in-place touch) yields silently wrong results on this hardware.
//
// MemoryReuse owns every buffer-coalescing decision, so the cleanest fix is to
// never create the hazardous sharing in the first place.  This used to be
// undone after the fact by a dedicated LegalizePTOBufferReuse split pass; the
// guard below folds that responsibility into the reuse decision.
//
// `HazardInputs` is collected by walking the function body (see
// `HazardInputCollector::Run` for why that walk runs twice):
//   - load_derived: vars produced by tile.load or by a legal view op chained
//     from a load (these alias the load's physical buffer).
//   - reads_tpop:   vars whose defining op consumes a tile.tpop_from_aic value.
// Both sets are keyed on Var identity and checked against the reuse-decision
// representatives (a sharing group's earliest-defined member, which for a
// writer is the writer's own output and for a load is the load itself).
//
// Reading an *operand* takes one extra step, because a value can reach the op
// through a loop carry.  An IterArg is never an AssignStmt def, so it is never a
// member of either set; but the carry chain it belongs to (init value, IterArg,
// yield value) has already been fused onto one MemRef base by
// MaterializeSemanticAliases, so an IterArg operand is classified by that base
// instead — see `HazardInputCollector::IsTainted`.  A carry also breaks program
// order, since the producer that taints the base may stand after the use it
// taints; `HazardInputCollector::Run` covers that with a second traversal.

/// Ops through which a `tile.load` result's taint reaches the writer below.
///
/// This is deliberately NOT one of the registry alias predicates, and the
/// distinction is the whole point.  Those answer a *semantic* question — does
/// this operator declare that its result names an argument's buffer.  The taint
/// closure needs a *physical* one — can this result end up occupying the load's
/// buffer — and after opportunistic reuse the two differ.  `tile.fillpad`
/// declares no aliasing at all, yet it is in-place safe, so `RetargetAssign`
/// may coalesce its output straight onto its input's buffer; that is asserted
/// by `test_fillpad_output_can_reuse_input`.  Deriving this set from the
/// registry drops `tile.fillpad` and reopens
/// `load -> fillpad -> writer(result, tpop_from_aic)`.
///
/// The list is therefore kept as-is, and it is an approximation with two known
/// gaps, both pre-existing:
///   * it omits `tile.assemble` / `tile.set_validshape` / `tile.tget_scale_addr`,
///     which do declare aliasing, so a load reaching the writer through one of
///     them is not tainted; and
///   * it omits every other in-place-safe op (`tile.add`, ...) whose output
///     `RetargetAssign` may likewise coalesce onto a load buffer.
/// Closing either needs the taint to follow post-reuse physical bases rather
/// than op names, which is a change to the reuse decision itself.
static bool IsLegalTileViewOp(const OpPtr& op) {
  return IsOp(op, "tile.reshape") || IsOp(op, "tile.extract") || IsOp(op, "tile.slice") ||
         IsOp(op, "tile.fillpad") || IsOp(op, "tile.fillpad_inplace") || IsOp(op, "tile.transpose_view") ||
         IsOp(op, "tile.reinterpret_view") || IsOp(op, "tensor.slice");
}

class HazardInputCollector : public IRVisitor {
 public:
  /// Classify `body` in TWO traversals, then hand the result to `Take()`.
  ///
  /// One forward walk is not enough, because a value can reach a use through a
  /// loop back edge — from a producer that stands *after* that use in program
  /// order:
  ///
  /// ```
  /// for (carry,) in range(..., init=[non_tpop]):
  ///   w = tile.add(l, carry)        // from iteration 1 on, `carry` is a tpop value
  ///   p = tile.tpop_from_aic()      // ... but the producer is only seen here
  ///   yield p                       // p must-aliases carry's base
  /// ```
  ///
  /// A single walk classifies `w` before `p` taints the carry's base, so `w`
  /// escapes `reads_tpop` and its output may be coalesced onto `l`'s buffer.
  ///
  /// Two traversals suffice, and a third could never add anything: the base
  /// sets are complete after the first pass. Direct producer defs are
  /// order-independent; propagated views and aliases share their source's base,
  /// so marking one inserts a base that is already present (or no base for a
  /// buffer-less value). Only the *Var* sets
  /// grow in the second pass, and those propagate in program order within it.
  /// Both traversals are O(N), so the collector stays linear.
  void Run(const StmtPtr& body) {
    VisitStmt(body);
    VisitStmt(body);
  }

  void VisitStmt_(const AssignStmtPtr& op) override {
    // Producer provenance is independent of general-pool ownership. InitMemRef
    // deliberately leaves TPOP results and their zero-copy views without a
    // MemRef: their storage belongs to the cross-core pipe instead.
    if (As<TileType>(op->var_->GetType())) {
      if (auto call = As<Call>(op->value_)) {
        // AsVarLike, not As<Var>: an operand may be an enclosing loop's IterArg
        // — the loop-carry shape of `tile.add(x, c_iter)` / `tile.matmul_acc(
        // c_iter, ...)`.  IterArg has its own ObjectKind, so As<Var> returns
        // null there and would drop the operand, and with it the load / tpop
        // taint the carry brings into the body.
        std::vector<VarPtr> input_vars;
        for (const auto& arg : call->args_) {
          if (auto v = AsVarLike(arg)) input_vars.push_back(v);
        }
        // load_derived closure: within one traversal defs precede uses, so a
        // view's source is already classified by the time we reach the view;
        // a source that only becomes tainted across a loop back edge is picked
        // up by the second traversal (see `Run`).
        if (IsOp(call, "tile.load")) {
          MarkLoadDerived(op->var_);
        } else if (IsLegalTileViewOp(call->op_)) {
          for (const VarPtr& in : input_vars) {
            if (IsLoadDerived(in)) {
              MarkLoadDerived(op->var_);
              break;
            }
          }
        }
        if (IsOp(call, "tile.tpop_from_aic")) {
          MarkTpop(op->var_);
        } else if (call->op_ && op_predicates::IsBufferAliasingViewOp(call->op_->name_) &&
                   !call->args_.empty()) {
          if (const auto source = AsVarLike(call->args_[0]); source && IsTpop(source)) {
            MarkTpop(op->var_);
          }
        }
        for (const VarPtr& in : input_vars) {
          if (IsTpop(in)) {
            inputs_.reads_tpop.insert(op->var_.get());
            break;
          }
        }
      } else if (const auto source = AsVarLike(op->value_)) {
        // A bare SSA rename preserves the same physical value, including when
        // neither side owns a MemRef. Do not confuse this with a data-producing
        // operation which may independently choose a different allocation.
        if (IsLoadDerived(source)) MarkLoadDerived(op->var_);
        if (IsTpop(source)) MarkTpop(op->var_);
      }
    }
    IRVisitor::VisitStmt_(op);
  }

  HazardInputs Take() { return std::move(inputs_); }

 private:
  // Taint a var and the physical buffer it occupies.  The buffer mirror exists
  // for loop carries: an IterArg is never itself an AssignStmt def, so it can
  // never be a member of the Var-keyed sets no matter how it is spelled at the
  // use site.  MaterializeSemanticAliases (which runs immediately before this
  // pass) has already fused each carry — init value, IterArg, yield value —
  // onto ONE MemRef base, so a carry's taint is exactly the taint of the base it
  // must-aliases.
  void MarkLoadDerived(const VarPtr& v) {
    inputs_.load_derived.insert(v.get());
    if (const Var* base = TileMemRefBase(v)) load_derived_bases_.insert(base);
  }

  void MarkTpop(const VarPtr& v) {
    tpop_vars_.insert(v.get());
    if (const Var* base = TileMemRefBase(v)) tpop_bases_.insert(base);
  }

  [[nodiscard]] bool IsLoadDerived(const VarPtr& v) const {
    return IsTainted(inputs_.load_derived, load_derived_bases_, v);
  }

  [[nodiscard]] bool IsTpop(const VarPtr& v) const { return IsTainted(tpop_vars_, tpop_bases_, v); }

  // Var identity stays the exact test for an ordinary operand — two tiles that
  // merely share a base (a view and its source) are still classified by the view
  // allowlist above, not by the buffer.  Only a carry, which identity provably
  // cannot answer for, falls back to its must-aliased base.
  [[nodiscard]] static bool IsTainted(const std::unordered_set<const Var*>& vars,
                                      const std::unordered_set<const Var*>& bases, const VarPtr& v) {
    if (vars.count(v.get()) != 0) return true;
    if (!As<IterArg>(v)) return false;
    const Var* base = TileMemRefBase(v);
    return base != nullptr && bases.count(base) != 0;
  }

  HazardInputs inputs_;
  std::unordered_set<const Var*> tpop_vars_;
  std::unordered_set<const Var*> load_derived_bases_;  ///< MemRef bases holding a load_derived value
  std::unordered_set<const Var*> tpop_bases_;          ///< MemRef bases holding a tpop_from_aic value
};

// ---------------------------------------------------------------------------
// "Output must not alias this input" map
// ---------------------------------------------------------------------------
//
// An op may forbid its output from sharing a buffer with one or more of its
// input operands, because the hardware reads those inputs while writing the
// output (aliasing them corrupts results).  Two registry declarations feed the
// same per-output forbidden-input set, unified here:
//
//   * not_inplace_safe()        -> the op cannot run src == dst at all, so the
//                                  output must not alias ANY of its inputs
//                                  (e.g. tile.recip, tile.mrgsort_format1).
//   * forbid_output_alias(i)    -> the op is in-place-safe w.r.t. its value
//                                  operands but reads a *specific* operand
//                                  while writing dst (e.g. tile.sel's predicate
//                                  mask / tmp scratch), so dst must not alias
//                                  that one operand's buffer.
//
// Because every read input of `op->var_`'s defining call appears in `args_`,
// "forbid all inputs" is exactly "forbid every args_ entry" — so this single
// walk records, per output tile var, the input tile vars its op forbids the
// output from aliasing.  MemoryReuse then refuses to place the output on any of
// those inputs' buffers.  Distinct from the load+tpop hazard (backend-gated) —
// this is op-semantic and always collected.
// Maps each output tile Var to the input operand Vars its defining op forbids
// the output from sharing a buffer with.  Enforcement resolves each operand to
// the *physical buffer* it ends up on (following both reuse-map reassignment and
// VIEW inheritance) and blocks the output from landing there — see the use site.
enum class AliasContract { kPackingOnly, kDisjoint, kExactOrDisjoint };
enum class WindowRelation { kUnknown, kExact, kPartial, kDisjoint, kOverlap };

// A declared MemRef carries the slot stride even for a smaller tile. Recover
// the accessed physical extent from the value, retaining inherited row pitch
// for slices. Dense windows have width == pitch.
struct AccessWindow {
  uint64_t bytes;
  uint64_t width;
  uint64_t pitch;
};

std::optional<AccessWindow> GetAccessWindow(const VarPtr& value, const BufferViewAnalysis& views,
                                            const backend::Backend* target) {
  const auto tile = GetTileTypeWithMemRef(value->GetType());
  if (!tile) return std::nullopt;
  const auto space = tile->GetMemorySpace();
  if (!space) return std::nullopt;
  const auto bytes = utils::StaticPhysicalAllocationBytes(tile, *space, target);
  if (!bytes || *bytes == 0) return std::nullopt;
  const auto view = views.Get(value);
  if (*space != MemorySpace::Vec || tile->shape_.size() != 2) {
    // A direct one-dimensional Vec slice has no gaps between rows. A
    // flattened strided slice has lost its root and lacks that guarantee.
    const bool vector_slice = *space == MemorySpace::Vec && tile->shape_.size() == 1 && view.root;
    if (view.window && !vector_slice) return std::nullopt;
    return AccessWindow{*bytes, *bytes, *bytes};
  }
  const auto rows = As<ConstInt>(tile->shape_[0]);
  if (!rows || rows->value_ <= 0 || !view.row_bytes) return std::nullopt;
  const uint64_t pitch = *view.row_bytes;
  // The pitch belongs to the source, not the result's logical column count.
  const uint64_t width = *bytes / static_cast<uint64_t>(rows->value_);
  if (!view.window) return AccessWindow{*bytes, width, width};
  if (width == 0 || width > pitch || *bytes % rows->value_ != 0) return std::nullopt;
  const __int128 extent = static_cast<__int128>(rows->value_ - 1) * pitch + width;
  if (extent > UINT64_MAX) return std::nullopt;
  return AccessWindow{static_cast<uint64_t>(extent), width, pitch};
}

// Compare offsets in the same allocation. A symbolic slot is already part of
// byte_offset_: strip only constant view displacements, never add the slot again.
struct RelativeOrigin {
  ExprPtr symbolic;
  __int128 displacement = 0;
};

RelativeOrigin SplitOrigin(ExprPtr offset) {
  RelativeOrigin result;
  while (const auto add = As<Add>(offset)) {
    const auto delta = As<ConstInt>(add->right_);
    if (!delta) break;
    result.displacement += delta->value_;
    offset = add->left_;
  }
  if (auto constant = As<ConstInt>(offset)) {
    result.displacement += constant->value_;
  } else {
    result.symbolic = offset;
  }
  return result;
}

// The earlier window starts at zero and the later one at delta. For equal
// pitches the same row phase repeats; for a dense interval only the first
// intersecting row matters. Avoid a traversal proportional to the tile shape.
WindowRelation CompareWindows(const AccessWindow& earlier, const AccessWindow& later, __int128 delta) {
  if (delta >= earlier.bytes) return WindowRelation::kDisjoint;
  if (delta == 0 && earlier.bytes == later.bytes && earlier.pitch == later.pitch &&
      earlier.width == later.width) {
    return WindowRelation::kExact;
  }
  if (earlier.width == earlier.bytes || earlier.width == earlier.pitch) return WindowRelation::kPartial;
  const auto phase = static_cast<uint64_t>(delta % earlier.pitch);
  const bool dense = later.width == later.pitch || later.width == later.bytes;
  if (phase < earlier.width || earlier.pitch - phase < (dense ? later.bytes : later.width)) {
    return WindowRelation::kPartial;
  }
  if (dense || earlier.pitch == later.pitch) return WindowRelation::kDisjoint;
  return WindowRelation::kUnknown;
}

WindowRelation DeclaredRelation(const VarPtr& input, const VarPtr& output, const BufferViewAnalysis& views,
                                const backend::Backend* target) {
  const auto src = GetTileTypeWithMemRef(input->GetType());
  const auto dst = GetTileTypeWithMemRef(output->GetType());
  if (!src || !dst || !memory_reuse::SameKnownTileMemorySpace(src, dst)) return WindowRelation::kUnknown;
  const auto a = GetDefinedMemRef(src);
  const auto b = GetDefinedMemRef(dst);
  if (a->base_ != b->base_) return WindowRelation::kDisjoint;
  if (!a->byte_offset_ || !b->byte_offset_) return WindowRelation::kUnknown;
  const auto first = SplitOrigin(a->byte_offset_);
  const auto second = SplitOrigin(b->byte_offset_);
  if (first.symbolic != second.symbolic &&
      (!first.symbolic || !second.symbolic || !AreExprsEqual(first.symbolic, second.symbolic))) {
    return WindowRelation::kUnknown;
  }
  const auto x = GetAccessWindow(input, views, target);
  const auto y = GetAccessWindow(output, views, target);
  const auto delta = second.displacement - first.displacement;
  if (!x || !y) {
    // Even when a boxed or dynamic view has no rectangular pitch proof, the
    // first byte of a nonempty window is shared at the same origin. A matching
    // size alone cannot prove an exact alias for such windows.
    if (delta == 0 && a->size_ && b->size_ && !tile_view_semantics::HasZeroValidExtent(src->shape_) &&
        !tile_view_semantics::HasZeroValidExtent(dst->shape_)) {
      return WindowRelation::kOverlap;
    }
    return WindowRelation::kUnknown;
  }
  return delta >= 0 ? CompareWindows(*x, *y, delta) : CompareWindows(*y, *x, -delta);
}

class ForbidAliasCollector : public IRVisitor {
  struct Constraint {
    VarPtr input;
    AliasContract contract;
    bool pack;
  };

  struct Constraints {
    CallPtr call;
    std::vector<Constraint> inputs;
  };

 public:
  // `sharing_groups` (from AnalyzeAllocationLifetimes) maps every var that shares a MemRef
  // to its group. IdentifyReuseOpportunities keys lifetimes on each group's
  // *representative* (`sharing_group[0]`), so the forbidden set must be keyed on
  // the representative of the defining op's output too — otherwise a forbidden
  // op whose output is a non-representative group member (e.g. its result is
  // also viewed/reshaped elsewhere) would never be looked up. Forbidden input
  // *values* need no such mapping: enforcement compares physical MemRef bases,
  // which every group member already shares.
  ForbidAliasCollector(const std::map<VarPtr, std::vector<VarPtr>>& sharing_groups,
                       const BufferViewAnalysis* views, const BufferViewAnalysis* declared_views,
                       bool buffer_selected, const StmtPtr& body, const std::set<const Var*>& declared_bases)
      : views_(views),
        declared_views_(declared_views),
        buffer_selected_(buffer_selected),
        tuples_(body),
        declared_bases_(declared_bases) {
    for (const auto& [var, group] : sharing_groups) {
      if (!group.empty()) member_to_rep_[var.get()] = group[0].get();
    }
  }

  void VisitStmt_(const AssignStmtPtr& op) override {
    // Multi-result calls are assigned to a tuple temporary and unpacked by
    // subsequent TupleGetItem assignments. Carry the call's semantic
    // no-alias inputs onto every physical tile result; the tuple temporary
    // itself has no allocation interval to constrain.
    if (const auto get_item = As<TupleGetItemExpr>(op->value_)) {
      if (const VarPtr tuple = AsVarLike(get_item->tuple_)) {
        const auto pending = tuple_forbidden_.find(tuple.get());
        if (pending != tuple_forbidden_.end()) RecordForOutput(op->var_, pending->second);
      }
    }

    if (auto call = As<Call>(op->value_); call && call->op_) {
      const auto& reg = OpRegistry::GetInstance();
      if (reg.IsRegistered(call->op_->name_)) {
        const auto& entry = reg.GetEntry(call->op_->name_);
        Constraints constraints{call, {}};
        auto forbid_arg = [&](size_t i, AliasContract contract = AliasContract::kDisjoint) {
          if (i < call->args_.size()) {
            if (auto v = AsVarLike(call->args_[i])) constraints.inputs.push_back({v, contract, true});
          }
        };
        const auto rule = GetOutputAliasRule(call);
        if (rule && rule->forbidden_output_alias_args) {
          for (size_t i : *rule->forbidden_output_alias_args) forbid_arg(i);
        } else if (!entry.IsInplaceSafe()) {
          for (size_t i = 0; i < call->args_.size(); ++i) forbid_arg(i);
        }
        if (entry.IsInplaceSafe()) {
          for (size_t i : entry.ForbidOutputAliasArgs()) forbid_arg(i);
        }
        // Buffer conversion contracts constrain packing before lowering. This
        // is scoped to selected kernels, preserving legacy Tile allocation.
        if (buffer_selected_) {
          if (const auto* axis = backend::FindLogicalBufferAxisRecipe(call->op_->name_)) {
            const bool supported =
                !declared_bases_.empty() && backend::SupportsLogicalBufferAxis(*axis, call);
            if (axis->reduction) {
              // Preserve reduction packing even when a low-level pipeline
              // supplies operands outside the supported Buffer recipe.
              forbid_arg(0, supported ? AliasContract::kDisjoint : AliasContract::kPackingOnly);
            } else if (supported) {
              if (auto matrix = AsVarLike(call->args_[0])) {
                constraints.inputs.push_back({matrix, AliasContract::kExactOrDisjoint, false});
              }
            }
            if (supported && axis->InputCount() == 2) {
              // The repeated vector or scratch cannot alias the destination.
              if (auto operand = AsVarLike(call->args_[1])) {
                constraints.inputs.push_back({operand, AliasContract::kDisjoint, false});
              }
            }
          }
          if (const auto* indexed = backend::FindLogicalBufferIndexedRecipe(call->op_->name_)) {
            // Gather already forbids every input alias. Scatter's destination
            // aliases input zero, but must not share either indexed read.
            if (indexed->scatter) {
              forbid_arg(1);
              forbid_arg(2);
            }
          }
          if (const auto* conversion = backend::FindLogicalBufferConversionRecipe(call->op_->name_)) {
            // Low-level pipelines can enable Buffer IR without selecting the
            // supported operand types. Keep their conservative packing edges,
            // but only enforce the conversion contract on a realizable recipe.
            const auto contract =
                !declared_bases_.empty() && backend::SupportsLogicalBufferConversion(*conversion, call)
                    ? AliasContract::kDisjoint
                    : AliasContract::kPackingOnly;
            for (const auto& pair : backend::BufferConversionAliasPairs(*conversion)) {
              if (pair.second == conversion->input_count && !pair.exact_allowed) {
                forbid_arg(pair.first, contract);
              }
            }
          }
        }
        // In-place safety permits exact aliases, not a packed output placed
        // inside a strided input window. Constrain the input's whole storage
        // family before either planner chooses addresses.
        if (buffer_selected_ && !op_predicates::OutputInheritsSourceBuffer(call->op_->name_)) {
          for (size_t i = 0; i < call->args_.size(); ++i) {
            if (views_->IsWindow(call->args_[i])) forbid_arg(i, AliasContract::kPackingOnly);
          }
        }
        if (buffer_selected_ && IsOp(call, "tile.assemble")) {
          const auto target = GetTypeMemRef(call->args_[0]->GetType()).value_or(nullptr);
          const auto source = GetTypeMemRef(call->args_[1]->GetType()).value_or(nullptr);
          if (target && source && target->base_ != source->base_) forbid_arg(1, AliasContract::kPackingOnly);
        }
        if (!declared_bases_.empty()) CollectExactContracts(call, constraints);
        RecordForOutput(op->var_, constraints);
        if (const auto tuple = tuples_.Get(op->var_)) {
          for (const auto& output : tuple->outputs) {
            auto forbidden = constraints;
            // Native outputs are simultaneous writes, including unread ones.
            for (const auto& other : tuple->outputs) {
              if (other != output) forbidden.inputs.push_back({other, AliasContract::kDisjoint, true});
            }
            RecordForOutput(output, forbidden);
          }
        }
        // tile.transpose is registered not_inplace_safe(), so its output is
        // already forbidden from aliasing any input above (pto.ttrans writes
        // dst directly from src on the scalar path — dst == src corrupts).
      }
    }
    IRVisitor::VisitStmt_(op);
  }

  ForbidAliasMap Take() { return std::move(forbidden_); }

 private:
  // Exact aliases are legal for these value operands. A shifted or differently
  // pitched overlap is not. These obligations add no packing edges.
  void CollectExactContracts(const CallPtr& call, Constraints& constraints) const {
    auto exact = [&](size_t i) {
      if (i < call->args_.size()) {
        if (auto value = AsVarLike(call->args_[i])) {
          constraints.inputs.push_back({value, AliasContract::kExactOrDisjoint, false});
        }
      }
    };
    if (const auto* recipe = backend::FindLogicalBufferElementwiseRecipe(call->op_->name_);
        recipe && recipe->destination_alias == backend::BufferDestinationAliasPolicy::ExactOrDisjoint) {
      for (const auto& operand : recipe->inputs) exact(operand.logical_index);
    }
    if (const auto* recipe = backend::FindLogicalBufferConversionRecipe(call->op_->name_)) {
      for (const auto& pair : backend::BufferConversionAliasPairs(*recipe)) {
        if (pair.second == recipe->input_count && pair.exact_allowed) exact(pair.first);
      }
    }
  }

  void ValidateDeclaredAlias(const VarPtr& output, const Constraints& constraints) const {
    if (declared_bases_.empty()) return;
    const auto* base = TileMemRefBase(output);
    if (!declared_bases_.count(base)) return;
    const auto* context = PassContext::Current();
    const auto* target = context ? context->TryGetBackend()
                                 : (backend::BackendConfig::IsConfigured() ? backend::GetBackend() : nullptr);
    for (const auto& [input, contract, pack] : constraints.inputs) {
      if (contract == AliasContract::kPackingOnly || TileMemRefBase(input) != base) continue;
      const auto relation = DeclaredRelation(input, output, *declared_views_, target);
      // Unknown rotations remain the author's responsibility. They are never
      // evidence of disjointness for the independent Buffer IR verifier.
      if (relation == WindowRelation::kUnknown || relation == WindowRelation::kDisjoint) continue;
      const bool exact_allowed = contract == AliasContract::kExactOrDisjoint;
      CHECK_SPAN(exact_allowed && relation == WindowRelation::kExact, output->span_)
          << constraints.call->op_->name_ << " requires "
          << (exact_allowed ? "exact or disjoint" : "disjoint") << " storage for input '" << input->name_hint_
          << "' and output '" << output->name_hint_ << "' in declared allocation '" << base->name_hint_
          << "'. Use separate allocations or slots.";
    }
  }

  void RecordForOutput(const VarPtr& output, const Constraints& constraints) {
    if (!output || constraints.inputs.empty()) return;
    if (As<TupleType>(output->GetType())) {
      tuple_forbidden_[output.get()] = constraints;
      return;
    }
    if (!As<TileType>(output->GetType())) return;
    // Validate the actual values before representative lookup collapses a
    // declared input and output onto the same physical allocation.
    ValidateDeclaredAlias(output, constraints);
    const auto rep_it = member_to_rep_.find(output.get());
    const Var* out_key = rep_it != member_to_rep_.end() ? rep_it->second : output.get();
    for (const auto& constraint : constraints.inputs) {
      if (constraint.pack) forbidden_[out_key].push_back(constraint.input);
    }
  }

  ForbidAliasMap forbidden_;
  const BufferViewAnalysis* views_;
  const BufferViewAnalysis* declared_views_;
  bool buffer_selected_;
  BufferTupleResults tuples_;
  const std::set<const Var*>& declared_bases_;
  std::map<const Var*, Constraints> tuple_forbidden_;
  std::map<const Var*, const Var*> member_to_rep_;  ///< sharing-group member -> representative
};

/// Prove the deliberately small storage-only retirement subset in one walk.
/// Facts use original allocation bases, so every alias participates regardless
/// of the lifetime representative. Unknown references and control-flow edges
/// reject the whole family; no general alias or loop-carry proof is attempted.
class ScratchRetirementCollector : public IRVisitor {
 public:
  ScratchRetirementCollector(HazardInputs& inputs, const LifetimeAnalysisResult& lifetimes)
      : inputs_(inputs), lifetimes_(lifetimes) {}

  void Run(const FunctionPtr& func, const std::set<const Var*>& declared_bases) {
    VisitFunction(func);  // Parameters and reference-valued attrs are rejecting uses.
    for (const auto& [member, base] : members_) {
      if (base && (definitions_.count(member) == 0 || lifetimes_.var_liveness.count(member) == 0)) {
        families_[base].eligible = false;
      }
    }
    const auto allocation_sizes = memref_collectors::CollectAllocSizes(func->body_);
    for (const auto& [base, family] : families_) {
      const auto allocation = allocation_sizes.find(base);
      if (!family.eligible || !family.root || declared_bases.count(base) ||
          allocation == allocation_sizes.end() ||
          allocation->second != GetDefinedMemRef(As<TileType>(family.window->GetType()))->size_) {
        inputs_.retirable_pipeline_scratch_bases.erase(base);
        continue;
      }
      inputs_.retired_scratch_peer_bases.insert(base);
      if (!family.create_root || !family.scratch_only) inputs_.retirable_pipeline_scratch_bases.erase(base);
    }
  }

  void VisitStmt_(const AssignStmtPtr& op) override {
    definitions_.insert(op->var_.get());
    VisitUse(op->var_, Use::Definition);
    const auto call = As<Call>(op->value_);
    auto source = AsVarLike(op->value_);
    if (call && IsImmutableAlias(call) && !call->args_.empty()) source = AsVarLike(call->args_[0]);
    const bool full_alias = source && FullWindowAlias(op->var_, source);
    // A missing/different result base must reject the source too: later alias
    // fixup can retarget the result, but cannot repair a retired source family.
    if (source && !full_alias) VisitUse(source, Use::Reject);
    if (const Var* base = TileMemRefBase(op->var_)) {
      auto& family = families_[base];
      if (source) {
        if (!full_alias) family.eligible = false;
      } else if (call && IsFreshProducer(call)) {
        if (family.root && family.root != op->var_.get()) family.eligible = false;
        family.root = op->var_.get();
        family.create_root = IsOp(call, "tile.create");
      } else {
        family.eligible = false;
      }
    }
    if (source && !call) {
      VisitUse(source, Use::Alias);
    } else {
      active_call_ = call.get();
      VisitExpr(op->value_);
      active_call_ = nullptr;
    }
  }

  void VisitStmt_(const EvalStmtPtr& op) override {
    const auto call = As<Call>(op->expr_);
    // Unbound views have no tracked result on which to prove a full window.
    active_call_ = call && !IsImmutableAlias(call) ? call.get() : nullptr;
    IRVisitor::VisitStmt_(op);
    active_call_ = nullptr;
  }

  void VisitExpr_(const CallPtr& op) override {
    const auto* entry = LookupOpEntry(op->op_);
    const bool synchronous = op.get() == active_call_ && entry &&
                             entry->GetIRStage() == OpIRStage::Functional && !entry->GetCrossCoreRole();
    for (size_t index = 0; index < op->args_.size(); ++index) {
      Use use = Use::Reject;
      // An explicit workspace must not become a peer through Functional's
      // ordinary-input fallback, even in a disjoint subrange of the arena.
      const bool written_workspace = entry && entry->IsWorkspaceArg(index) && entry->MayWriteArg(index);
      if (synchronous && !written_workspace) {
        if (entry->GetLaneInvariantArgKind(index) == LaneInvariantArg::Scratch &&
            !entry->IsWorkspaceArg(index)) {
          use = Use::Scratch;
        } else if (index == 0 && IsImmutableAlias(op)) {
          use = Use::Alias;
        } else if (entry->GetExecutionMemoryAccessEvidence() == ExecutionMemoryAccessEvidence::Functional ||
                   (index == 0 && (IsLegacyReduction(op) || IsOp(op, "tile.store")))) {
          use = Use::Payload;
        }
      }
      VisitUse(op->args_[index], use);
    }
    // Attributes and kwargs are real Expr edges but have no tracked payload
    // lifetime contract here, even on an otherwise recognized operation.
    VisitAttributes(op->attrs_);
    VisitAttributes(op->kwargs_);
  }

  void VisitExpr_(const SubmitPtr& op) override {
    IRVisitor::VisitExpr_(op);
    VisitAttributes(op->kwargs_);
  }

  void VisitExpr_(const IterArgPtr& op) override {
    VisitVarLike_(op);
    // A carry can still have a different base from its init before fixup.
    VisitUse(op->initValue_, Use::Reject);
  }

  void VisitControlFlowBody(const ControlFlowBodyPtr& op) override {
    VisitStmt(op->stmts_);
    if (op->yield_values_.empty()) return;
    for (const auto& value : op->yield_values_) VisitUse(value, Use::Reject);
  }

  void VisitStmt_(const ReturnStmtPtr& op) override {
    for (const auto& value : op->value_) VisitUse(value, Use::Reject);
  }

  void VisitLoopStmt_(const LoopStmtPtr& op) override {
    const int previous = EnterLoop();
    if (auto for_stmt = As<ForStmt>(op)) VisitAttributes(for_stmt->attrs_);
    IRVisitor::VisitLoopStmt_(op);
    current_loop_ = previous;
  }

  void VisitVarLike_(const VarPtr& var) override {
    const auto tile = As<TileType>(var->GetType());
    const Var* base = TileMemRefBase(var);
    const bool first = tile && members_.emplace(var.get(), base).second;
    if (base) {
      auto& family = families_[base];
      auto& range = inputs_.allocation_loop_ranges[base];
      if (current_loop_ != 0) {
        range.first = range.first == 0 ? current_loop_ : std::min(range.first, current_loop_);
        range.second = std::max(range.second, current_loop_);
      }
      if (first) {
        if (!IsCompleteStaticTile(tile) || As<IterArg>(var)) family.eligible = false;
        if (family.window && !FullWindowAlias(var, family.window)) family.eligible = false;
        if (!family.window) family.window = var;
      }
      if (use_ == Use::Reject) family.eligible = false;
      if (use_ == Use::Payload) family.scratch_only = false;
    }
    // The base visitor does not walk TileType metadata. These are unknown
    // reference contexts, including metadata on an unallocated/rejected peer.
    if (first) {
      for (const auto& dim : tile->shape_) VisitUse(dim, Use::Reject);
      if (tile->tile_view_) {
        const auto& view = *tile->tile_view_;
        for (const auto& dim : view.valid_shape) VisitUse(dim, Use::Reject);
        for (const auto& stride : view.stride) VisitUse(stride, Use::Reject);
        if (view.start_offset) VisitUse(view.start_offset, Use::Reject);
      }
      if (tile->memref_ && *tile->memref_) {
        const auto& ref = *tile->memref_;
        VisitUse(ref->byte_offset_, Use::Reject);
        if (ref->slot_index_ && *ref->slot_index_) VisitUse(*ref->slot_index_, Use::Reject);
      }
    }
    IRVisitor::VisitVarLike_(var);
  }

 private:
  enum class Use { Reject, Definition, Alias, Scratch, Payload };
  struct Family {
    VarPtr window;
    const Var* root = nullptr;
    bool eligible = true;
    bool create_root = false;
    bool scratch_only = true;
  };

  // Legacy reductions predate Functional access evidence. Their existing
  // registry Scratch contract is sufficient for this narrow synchronous case.
  static bool IsLegacyReduction(const CallPtr& call) {
    return IsOp(call, "tile.row_sum") || IsOp(call, "tile.row_max") || IsOp(call, "tile.row_min") ||
           IsOp(call, "tile.row_prod") || IsOp(call, "tile.col_sum");
  }

  static bool IsFreshProducer(const CallPtr& call) {
    const auto* entry = LookupOpEntry(call->op_);
    return entry && entry->GetIRStage() == OpIRStage::Functional && !entry->GetCrossCoreRole() &&
           !op_predicates::OutputInheritsSourceBuffer(call->op_->name_) &&
           (IsOp(call, "tile.create") || IsLegacyReduction(call) ||
            entry->GetExecutionMemoryAccessEvidence() == ExecutionMemoryAccessEvidence::Functional);
  }

  static bool IsImmutableAlias(const CallPtr& call) {
    const auto* entry = LookupOpEntry(call->op_);
    // NoAccess alone also includes descriptor setters such as set_validshape.
    return entry && entry->GetExecutionMemoryAccessEvidence() == ExecutionMemoryAccessEvidence::NoAccess &&
           (IsOp(call, "tile.reshape") || IsOp(call, "tile.reinterpret_view") || IsOp(call, "tile.slice") ||
            IsOp(call, "tile.extract") || IsOp(call, "tile.transpose_view"));
  }

  static bool IsCompleteStaticTile(const TileTypePtr& tile) {
    if (!tile || !tile->memref_ || !*tile->memref_ || tile->shape_.empty() || tile->shape_.size() > 2) {
      return false;
    }
    const auto& ref = *tile->memref_;
    if (ref->is_pinned_ || ref->slot_count_ != 1 || ref->slot_index_ || ref->size_ == 0 ||
        transform_utils::EvalConstInt(ref->byte_offset_) != 0) {
      return false;
    }
    const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
    if (view.start_offset && transform_utils::EvalConstInt(view.start_offset) != 0) return false;
    if (!view.stride.empty() || view.valid_shape.size() != tile->shape_.size()) return false;
    for (size_t i = 0; i < tile->shape_.size(); ++i) {
      const auto dim = transform_utils::EvalConstInt(tile->shape_[i]);
      if (!dim || *dim <= 0 || transform_utils::EvalConstInt(view.valid_shape[i]) != dim) return false;
    }
    return true;
  }

  static bool FullWindowAlias(const VarPtr& lhs, const VarPtr& rhs) {
    const auto a = As<TileType>(lhs->GetType());
    const auto b = As<TileType>(rhs->GetType());
    return a && b && a->memref_ && b->memref_ && memory_reuse::SamePhysicalWindow(*a->memref_, *b->memref_) &&
           TileBufSignature::FromTileType(*a).IsFullSlotAlias(TileBufSignature::FromTileType(*b));
  }

  void VisitUse(const ExprPtr& expr, Use use) {
    const Use previous = use_;
    // Only a direct operand has the recognized role. A tuple, scalar expression
    // or other wrapper must not smuggle an untracked tile reference through it.
    use_ = AsVarLike(expr) ? use : Use::Reject;
    VisitExpr(expr);
    use_ = previous;
  }

  void VisitAttributes(const std::vector<std::pair<std::string, std::any>>& attrs) {
    for (const auto& [key, value] : attrs) {
      ForEachAttrExpr(value, [this](const ExprPtr& expr) { VisitUse(expr, Use::Reject); });
    }
  }

  int EnterLoop() {
    const int previous = current_loop_;
    if (current_loop_ == 0) current_loop_ = next_loop_++;
    return previous;
  }

  int current_loop_ = 0;
  int next_loop_ = 1;
  Use use_ = Use::Reject;
  const Call* active_call_ = nullptr;
  HazardInputs& inputs_;
  const LifetimeAnalysisResult& lifetimes_;
  std::unordered_map<const Var*, Family> families_;
  std::unordered_map<const Var*, const Var*> members_;
  std::unordered_set<const Var*> definitions_;
};

/// Collect every tile operand an operator declares as a WRITTEN WORKSPACE.
///
/// `set_workspace_arg(i)` means "compiler-supplied scratch: the hardware writes
/// it, but it carries no result the caller reads", and `set_arg_effect(i, ...)`
/// says whether that write happens. Such a buffer is written by the intrinsic
/// itself, on whatever pipe its implementation chooses -- A2/A3's TSELS stages
/// its scalar into `tmp` from the SCALAR pipe while every tile operand is read
/// on the vector pipe. Program order does not order a write against a read
/// still in flight on another pipe, and the write never reaches the generated
/// `.pto` as a write (operands are emitted positionally), so no downstream sync
/// insertion can see the WAR. The buffer therefore must not be inherited from a
/// value that dies before the workspace is defined.
///
/// The registry identifies written workspaces independently of the target.
/// BUFID additionally needs distinct staging buffers for synchronous transfers.
class WrittenWorkspaceCollector : public IRVisitor {
 public:
  explicit WrittenWorkspaceCollector(bool buffer_id_sync) : buffer_id_sync_(buffer_id_sync) {}

  void VisitExpr_(const CallPtr& op) override {
    Record(op->op_, op->args_, true);
    IRVisitor::VisitExpr_(op);
  }

  // The registry keys both call-like kinds the same way; classifying only Call
  // would silently skip an operator launched through pl.submit.
  void VisitExpr_(const SubmitPtr& op) override {
    Record(op->op_, op->args_, false);
    IRVisitor::VisitExpr_(op);
  }

  // Only these two repeat a body once MemoryReuse runs: `pl.pipeline` is
  // lowered to a loop by LowerPipelineToSlots / LowerPipelineLoops (passes
  // 30-31), well before this pass.
  void VisitLoopStmt_(const LoopStmtPtr& op) override {
    const auto for_stmt = As<ForStmt>(op);
    const bool software_pipeline = for_stmt && for_stmt->HasAttr(kSoftwarePipelineSlotsAttr);
    if (software_pipeline) ++software_pipeline_depth_;
    ++loop_depth_;
    IRVisitor::VisitLoopStmt_(op);
    --loop_depth_;
    if (software_pipeline) --software_pipeline_depth_;
  }

  std::unordered_set<const Var*> TakeVars() { return std::move(workspaces_); }
  std::unordered_set<const Var*> TakeBases() { return std::move(bases_); }
  std::unordered_set<const Var*> TakeLoopingVars() { return std::move(looping_workspaces_); }
  std::unordered_set<const Var*> TakeLoopingBases() { return std::move(looping_bases_); }
  std::unordered_set<const Var*> TakePipelineScratchBases() { return std::move(pipeline_scratch_bases_); }

 private:
  void Record(const OpPtr& op, const std::vector<ExprPtr>& args, bool ordinary_call) {
    // LookupOpEntry, not a name lookup: a Submit's callee is a GlobalVar naming
    // a *function*, and resolving that against the operator registry would hand
    // a user function whose name collides with an operator that operator's
    // workspace contract.
    const auto* entry = LookupOpEntry(op);
    if (entry == nullptr) return;
    // Reusing a stage across TPUT/TGET makes PTOAS 0.85 nest acquisitions of
    // the same physical ID. Only staging operands are tiles, including ping/pong.
    const bool transfer = buffer_id_sync_ && (IsOp(op, "pld.tile.put") || IsOp(op, "pld.tile.get"));
    for (size_t index = 0; index < args.size(); ++index) {
      // Legacy reductions expose hidden writes through the scratch-role
      // contract. Recognize them only in an actually transformed pipeline;
      // ordinary loops retain their existing allocation policy.
      const bool pipeline_scratch =
          software_pipeline_depth_ > 0 && entry->GetLaneInvariantArgKind(index) == LaneInvariantArg::Scratch;
      const bool explicit_workspace = (entry->IsWorkspaceArg(index) && entry->MayWriteArg(index)) ||
                                      (transfer && As<TileType>(args[index]->GetType()));
      if (!explicit_workspace && !pipeline_scratch) continue;
      // AsVarLike, not As<Var>: a workspace can reach the op as a loop IterArg
      // when the call sits inside a loop body.
      auto workspace = AsVarLike(args[index]);
      if (!workspace) continue;
      workspaces_.insert(workspace.get());
      // Record the allocation base as well -- see `written_workspace_bases`.
      const Var* base = TileMemRefBase(workspace);
      if (base != nullptr) {
        bases_.insert(base);
        if (pipeline_scratch && !explicit_workspace && ordinary_call) {
          pipeline_scratch_bases_.insert(base);
        }
      }
      if (loop_depth_ > 0) {
        looping_workspaces_.insert(workspace.get());
        if (base != nullptr) looping_bases_.insert(base);
      }
    }
  }

  bool buffer_id_sync_;
  int loop_depth_ = 0;
  int software_pipeline_depth_ = 0;
  std::unordered_set<const Var*> workspaces_;
  std::unordered_set<const Var*> bases_;
  std::unordered_set<const Var*> looping_workspaces_;
  std::unordered_set<const Var*> looping_bases_;
  std::unordered_set<const Var*> pipeline_scratch_bases_;
};

/// True only for Ascend910 AIV split-mode functions, which need the load +
/// tpop_from_aic in-place hazard guard.  All other backends / function kinds
/// reuse buffers freely.  Defensive against unit-test contexts that run
/// MemoryReuse without a configured backend.
bool NeedsLoadTpopHazardGuard(const FunctionPtr& func) {
  if (func->func_type_ != FunctionType::AIV) return false;
  if (!backend::BackendConfig::IsConfigured()) return false;
  const auto* ctx = PassContext::Current();
  // AllocationConstraintAnalysis is also used directly outside a pass scope.
  // PassContext's accessor delegates to this same configured backend; absence
  // of a context must not silently turn off a target correctness constraint.
  const auto* backend = ctx ? ctx->GetBackend() : backend::GetBackend();
  const auto* cc = backend->GetExtension<backend::AscendCrossCoreSpec>();
  if (!(cc && cc->requires_split_load_tpop_workaround)) return false;
  // A split AIV function needs the guard. The split may be signalled either as a
  // function-level mode (single-mode / standalone kernels carry ``split``) or
  // ONLY as the mode-agnostic ``split_aiv`` marker — multi-mode explicit
  // pl.split_aiv regions have their per-region modes lowered + erased by
  // LowerAutoVectorSplit, so no single function-level mode survives. Key on the
  // marker too so the guard still fires for them.
  if (func->HasAttr(kAttrSplitAiv) && func->GetAttr<bool>(kAttrSplitAiv, false)) return true;
  const auto split_mode = func->GetSplitMode();
  return split_mode.has_value() && *split_mode != SplitMode::None;
}

// A write lies on the path from a definition to a use when it falls strictly
// between them in both branch orders. Opposite arms reverse their order.
// Preserve both coordinates for each use: independent maxima can fabricate
// a path through mutually exclusive arms.
struct BoundMember {
  const Var* var;
  int point;
  int reverse;
  __int128 begin;
  __int128 end;
  uint64_t pitch;
  uint64_t width;
};

struct BoundRead {
  BoundMember origin;
  int point;
  int reverse;
};

// All readers and writers in this sweep share a byte of the slot.
void CheckDeclaredUses(const Var* base, std::vector<BoundMember> writers,
                       const std::vector<BoundRead>& reads) {
  if (writers.empty() || reads.empty()) return;
  std::sort(writers.begin(), writers.end(), [](const auto& a, const auto& b) { return a.point < b.point; });
  std::vector<int> coordinates;
  coordinates.reserve(writers.size());
  for (const auto& writer : writers) coordinates.push_back(writer.reverse);
  std::sort(coordinates.begin(), coordinates.end());

  // A Fenwick tree counts writes at each else-first coordinate. The two
  // queries for a use subtract the prefix through its writer from the prefix
  // strictly before the use. This leaves only intervening writes in O(log N).
  std::vector<int> counts(coordinates.size() + 1);
  auto prefix = [&](int bound) {
    int total = 0;
    for (size_t i = std::lower_bound(coordinates.begin(), coordinates.end(), bound) - coordinates.begin();
         i != 0; i &= i - 1) {
      total += counts[i];
    }
    return total;
  };
  struct Query {
    int point;
    size_t writer;
    int reverse_end;
    size_t use;
    bool starts;
  };
  std::vector<Query> queries;
  for (size_t i = 0; i < reads.size(); ++i) {
    const auto& read = reads[i];
    const auto& writer = read.origin;
    if (read.point <= writer.point + 1 || read.reverse <= writer.reverse + 1) continue;
    const size_t use = queries.size() / 2;
    queries.push_back({writer.point + 1, i, read.reverse, use, true});
    queries.push_back({read.point, i, read.reverse, use, false});
  }
  std::sort(queries.begin(), queries.end(), [](const auto& a, const auto& b) { return a.point < b.point; });
  std::vector<int> before(queries.size() / 2);
  size_t next = 0;
  for (const auto& query : queries) {
    while (next < writers.size() && writers[next].point < query.point) {
      const auto pos = std::lower_bound(coordinates.begin(), coordinates.end(), writers[next++].reverse);
      for (size_t i = pos - coordinates.begin() + 1; i < counts.size(); i += i & -i) ++counts[i];
    }
    const auto& writer = reads[query.writer].origin;
    const int count = prefix(query.reverse_end) - prefix(writer.reverse + 1);
    if (query.starts) {
      before[query.use] = count;
      continue;
    }
    if (count == before[query.use]) continue;
    // The first conflict ends the pass. Recover its witness once for the
    // diagnostic without storing an allocation-wide set of overlapping pairs.
    for (const auto& other : writers) {
      if (writer.point < other.point && other.point < query.point && writer.reverse < other.reverse &&
          other.reverse < query.reverse_end) {
        CHECK_SPAN(false, other.var->span_)
            << "Tiles '" << writer.var->name_hint_ << "' at " << writer.var->span_.to_string() << " and '"
            << other.var->name_hint_ << "' are both bound to the same slot of the declared allocation '"
            << base->name_hint_ << "' but are live at the same time. The later write overwrites data still "
            << "needed by the earlier tile. Use separate allocations or slots.";
      }
    }
  }
}

// Most declared slots share an origin. Only mixed windows need a second
// dimension: split the sorted byte endpoints by their highest differing bit, checking a pair
// as soon as either of its windows covers the current interval. Each window
// has at most two partial boundaries per level. There are at most 128
// levels, so even the mixed case costs O(N log N) with fixed-width offsets.
void CheckDeclaredRanges(const Var* base, const std::vector<BoundMember>& writers,
                         const std::vector<BoundRead>& reads, const std::vector<__int128>& endpoints,
                         size_t lo, size_t hi) {
  if (writers.empty() || reads.empty()) return;
  if (hi == lo + 1) return CheckDeclaredUses(base, writers, reads);
  const auto covers = [&](const BoundMember& member) {
    return member.begin <= endpoints[lo] && endpoints[hi] <= member.end;
  };
  std::vector<BoundMember> full_writes, partial_writes;
  std::vector<BoundRead> full_reads, partial_reads;
  for (const auto& write : writers) {
    (covers(write) ? full_writes : partial_writes).push_back(write);
  }
  for (const auto& read : reads) {
    (covers(read.origin) ? full_reads : partial_reads).push_back(read);
  }
  CheckDeclaredUses(base, std::move(full_writes), reads);
  CheckDeclaredUses(base, partial_writes, full_reads);
  if (partial_writes.empty() || partial_reads.empty()) return;
  // The elementary segments have distinct starts in [lo, hi). Bias the
  // sign bit to preserve signed order, then skip the shared prefix.
  const auto key = [](__int128 value) {
    return static_cast<unsigned __int128>(value) ^ (static_cast<unsigned __int128>(1) << 127);
  };
  const auto high = key(endpoints[hi - 1]);
  unsigned __int128 bit = 1;
  for (auto diff = key(endpoints[lo]) ^ high; diff > 1; diff >>= 1) bit <<= 1;
  const auto split = high & ~(bit - 1);
  const auto range_begin = endpoints.begin() + static_cast<std::ptrdiff_t>(lo);
  const auto range_end = endpoints.begin() + static_cast<std::ptrdiff_t>(hi);
  const auto pivot = std::lower_bound(range_begin, range_end, split,
                                      [&](auto value, auto bound) { return key(value) < bound; });
  const size_t mid = static_cast<size_t>(pivot - endpoints.begin());
  for (const auto& [first, last] : {std::pair{lo, mid}, std::pair{mid, hi}}) {
    const auto intersects = [begin = endpoints[first], end = endpoints[last]](const BoundMember& member) {
      return member.begin < end && begin < member.end;
    };
    std::vector<BoundMember> next_writes;
    std::vector<BoundRead> next_reads;
    for (const auto& write : partial_writes) {
      if (intersects(write)) next_writes.push_back(write);
    }
    for (const auto& read : partial_reads) {
      if (intersects(read.origin)) next_reads.push_back(read);
    }
    CheckDeclaredRanges(base, next_writes, next_reads, endpoints, first, last);
  }
}

struct DeclaredSlot {
  std::vector<BoundMember> writers;
  std::vector<BoundRead> reads;

  // Native L0 layouts are boxed. Compare direct slices in their parent's
  // logical rows instead of treating a subview as a flat byte interval.
  // Every range in this slot must use the same coordinate system. An
  // unrelated origin or a whole-parent access can touch any projected row.
  VarPtr row_root;
  ExprPtr row_base;
  bool mixed_row_origins = false;

  void ProjectL0Rows(const VarPtr& var, const CallPtr& assemble, const BufferViewAnalysis& views,
                     BoundMember& member) {
    member.begin = -static_cast<__int128>(UINT64_MAX);
    member.end = static_cast<__int128>(UINT64_MAX) + 1;
    member.pitch = member.width = 0;
    const auto view = views.Get(var);
    const auto op = assemble ? assemble : view.slice;
    if (!view.root || !op || op->args_.size() < 3) return;
    // An assemble result still names its entire destination. Only an
    // unwindowed parent keeps offsets relative to the original root.
    const auto parent = views.Get(op->args_[0]);
    if (parent.window || parent.root != view.root) return;
    const auto tile = As<TileType>((assemble ? op->args_[1] : var)->GetType());
    const auto offsets = As<MakeTuple>(op->args_[2]);
    if (!tile || tile->shape_.size() != 2 || !offsets || offsets->elements_.size() != 2) return;
    const auto rows = As<ConstInt>(tile->shape_[0]);
    if (!rows || rows->value_ <= 0) return;
    const auto origin = SplitOrigin(offsets->elements_[0]);
    if (!row_root) {
      row_root = view.root;
      row_base = origin.symbolic;
    }
    if (row_root != view.root || !AreExprsEqual(row_base, origin.symbolic)) {
      mixed_row_origins = true;
      return;
    }
    member.begin = origin.displacement;
    member.end = member.begin + rows->value_;
  }

  // When windows share a row, their overlap at a common pitch is exactly
  // their overlap in that row. This distinguishes disjoint columns whose
  // enclosing byte ranges overlap, without expanding the rows.
  void ProjectColumns() {
    uint64_t pitch = 0;
    for (const auto& write : writers) {
      if (write.pitch > write.width) pitch = write.pitch;
    }
    for (const auto& read : reads) {
      if (read.origin.pitch > read.origin.width) pitch = read.origin.pitch;
    }
    if (!pitch) return;
    __int128 first = 0;
    __int128 last = writers.front().end / pitch;
    const auto compatible = [&](const BoundMember& member) {
      if (member.begin < 0) return false;
      const auto phase = member.begin % pitch;
      const bool dense = member.pitch == member.width;
      if (dense ? phase != 0 || member.end % pitch != 0
                : member.pitch != pitch || phase + member.width > pitch) {
        return false;
      }
      first = std::max(first, member.begin / pitch);
      last = std::min(last, (member.end - 1) / pitch);
      return first <= last;
    };
    for (const auto& write : writers) {
      if (!compatible(write)) return;
    }
    for (const auto& read : reads) {
      if (!compatible(read.origin)) return;
    }
    const auto project = [&](BoundMember& member) {
      member.begin %= pitch;
      member.end = member.begin + (member.pitch == member.width ? pitch : member.width);
    };
    for (auto& write : writers) project(write);
    for (auto& read : reads) project(read.origin);
  }

  void Check(const Var* base) {
    if (writers.empty() || reads.empty()) return;
    // Avoid choosing a privileged origin based on pointer traversal order.
    if (mixed_row_origins) return CheckDeclaredUses(base, writers, reads);
    ProjectColumns();
    std::vector<__int128> endpoints;
    auto latest = writers.front().begin;
    auto earliest = writers.front().end;
    const auto add = [&](const BoundMember& member) {
      latest = std::max(latest, member.begin);
      earliest = std::min(earliest, member.end);
      endpoints.push_back(member.begin);
      endpoints.push_back(member.end);
    };
    for (const auto& writer : writers) add(writer);
    for (const auto& read : reads) add(read.origin);
    if (latest < earliest) return CheckDeclaredUses(base, writers, reads);
    std::sort(endpoints.begin(), endpoints.end());
    endpoints.erase(std::unique(endpoints.begin(), endpoints.end()), endpoints.end());
    CheckDeclaredRanges(base, writers, reads, endpoints, 0, endpoints.size() - 1);
  }
};

// Narrow only the write. Later reads of the assembled result can still
// observe any byte of the destination. Keep the full window for unknown
// offsets and for layouts where a row pitch cannot describe the transfer.
void RestrictAssembleWrite(const CallPtr& call, BoundMember& write) {
  if (!write.pitch || call->args_.size() != 3) return;
  const auto dst = As<TileType>(call->args_[0]->GetType());
  const auto src = As<TileType>(call->args_[1]->GetType());
  const auto offsets = As<MakeTuple>(call->args_[2]);
  if (!dst || dst->GetMemorySpace() != MemorySpace::Vec || dst->shape_.size() != 2 ||
      !tile_view_semantics::GetEffectiveTileLayout(*dst).IsND() || !src || src->shape_.size() != 2 ||
      !offsets || offsets->elements_.size() != 2) {
    return;
  }
  const auto row = As<ConstInt>(offsets->elements_[0]);
  const auto col = As<ConstInt>(offsets->elements_[1]);
  const auto rows = As<ConstInt>(src->shape_[0]);
  const auto cols = As<ConstInt>(src->shape_[1]);
  const auto bits = dst->dtype_.GetBit();
  if (!row || !col || !rows || !cols || row->value_ < 0 || col->value_ < 0 || rows->value_ <= 0 ||
      cols->value_ <= 0 || bits <= 0 || bits % 8 != 0) {
    return;
  }
  const __int128 bytes = bits / 8;
  const __int128 pitch = write.pitch;
  const auto last_row = static_cast<__int128>(row->value_) + rows->value_ - 1;
  const auto right = (static_cast<__int128>(col->value_) + cols->value_) * bytes;
  if (right > write.width || last_row > (write.end - write.begin - right) / pitch) return;
  write.end = write.begin + last_row * pitch + right;
  write.begin += row->value_ * pitch + col->value_ * bytes;
  write.width = static_cast<uint64_t>(cols->value_ * bytes);
}

void ValidateDeclaredAllocs(const std::set<const Var*>& pinned_bases, const LifetimeAnalysisResult& lifetimes,
                            const BufferViewAnalysis& views) {
  const auto* context = PassContext::Current();
  const auto* target = context ? context->TryGetBackend()
                               : (backend::BackendConfig::IsConfigured() ? backend::GetBackend() : nullptr);
  std::map<std::pair<const Var*, int64_t>, DeclaredSlot> slots;
  for (const auto& entry : lifetimes.declared_uses) {
    const auto* writer = entry.first;
    const auto& value = entry.second;
    const auto ref = GetDefinedMemRef(GetTileTypeWithMemRef(writer->GetType()));
    const auto* base = ref->base_.get();
    if (!pinned_bases.count(base)) continue;
    // A view's offset includes its displacement inside the slot. The
    // declaration's slot index survives that displacement and rebasing.
    int64_t index = 0;
    if (ref->slot_count_ != 1) {
      const auto slot = ref->slot_index_ ? As<ConstInt>(*ref->slot_index_) : nullptr;
      if (!slot) continue;  // A runtime rotation remains the author's responsibility.
      index = slot->value_;
    }
    auto& slot = slots[{base, index}];
    const auto member = [&](const VarPtr& view, const CallPtr& assemble = nullptr) {
      const auto tile = GetTileTypeWithMemRef(view->GetType());
      const auto region = tile ? GetDefinedMemRef(tile) : ref;
      const auto space = tile ? tile->GetMemorySpace() : std::nullopt;
      if (space == MemorySpace::Left || space == MemorySpace::Right) {
        BoundMember result{writer, value.definition.first, value.definition.second, 0, 0, 0, 0};
        slot.ProjectL0Rows(view, assemble, views, result);
        return result;
      }
      const auto offset = As<ConstInt>(region->byte_offset_);
      const auto window = tile ? GetAccessWindow(view, views, target) : std::nullopt;
      const __int128 begin = offset ? offset->value_ : 0;
      const uint64_t bytes = window ? window->bytes : std::max<uint64_t>(1, region->size_);
      const __int128 end = offset ? begin + bytes : static_cast<__int128>(UINT64_MAX) + 1;
      return BoundMember{writer,
                         value.definition.first,
                         value.definition.second,
                         begin,
                         end,
                         window && offset ? window->pitch : 0,
                         window && offset ? window->width : 0};
    };
    if (value.is_write) {
      auto write = member(value.writer, value.assemble);
      if (value.assemble) RestrictAssembleWrite(value.assemble, write);
      slot.writers.push_back(write);
    }
    for (const auto& use : value.uses) {
      slot.reads.push_back({member(use.view), use.point, use.reverse});
    }
  }
  for (auto& [key, slot] : slots) slot.Check(key.first);
}

/// Collect the full byte extent of allocations declared by the author.
///
/// InitMemRef hoists every alloc to the function body's top level. When an
/// allocation exists, prepending it forms a SeqStmts; a function with no
/// allocation may legitimately retain a singleton body such as ReturnStmt.
/// A multi-slot declaration is larger than any one member MemRef, so DSA-RP
/// must take the extent from the alloc statement rather than reconstruct it
/// from members.
std::map<const Var*, uint64_t> CollectPinnedAllocSizes(const StmtPtr& body, const Span& span,
                                                       const std::string& consumer) {
  INTERNAL_CHECK_SPAN(body, span) << consumer << " expected a non-null function body";

  std::map<const Var*, uint64_t> pinned_allocations;
  auto collect = [&](const StmtPtr& stmt) {
    auto base = GetPinnedAllocBase(stmt);
    if (!base && GetSharedAllocId(stmt) && !IsRemoteAllocStmt(stmt)) {
      if (auto [assign, call] = MatchAllocStmt(stmt); assign && assign->var_ && call) {
        base = assign->var_;
      }
    }
    if (!base) return;
    auto assign = As<AssignStmt>(stmt);
    auto call = assign ? As<Call>(assign->value_) : nullptr;
    auto size = call && call->args_.size() >= 2 ? As<ConstInt>(call->args_[1]) : nullptr;
    INTERNAL_CHECK_SPAN(size && size->value_ > 0, stmt->span_)
        << consumer << " expected declared allocation '" << base->name_hint_
        << "' to have a positive constant byte extent after InitMemRef";
    pinned_allocations.emplace(base.get(), static_cast<uint64_t>(size->value_));
  };

  if (auto top_level = As<SeqStmts>(body)) {
    for (const auto& stmt : top_level->stmts_) collect(stmt);
  } else {
    collect(body);
  }
  return pinned_allocations;
}

/// Collect cross-core proxy allocation bases (`is_remote=True`) hoisted to the
/// function body's top level. They mirror a peer core's SRAM allocation, so
/// MemoryReuse excludes them from local packing while ValidateDeclaredAllocs
/// still checks co-live static same-slot bugs on the remote core.
std::set<const Var*> CollectRemoteAllocBases(const StmtPtr& body, const Span& span,
                                             const std::string& consumer) {
  INTERNAL_CHECK_SPAN(body, span) << consumer << " expected a non-null function body";

  std::set<const Var*> remote_bases;
  auto collect = [&](const StmtPtr& stmt) {
    if (auto base = GetRemoteAllocBase(stmt)) remote_bases.insert(base.get());
  };

  if (auto top_level = As<SeqStmts>(body)) {
    for (const auto& stmt : top_level->stmts_) collect(stmt);
  } else {
    collect(body);
  }
  return remote_bases;
}

// Share the registry/backend access facts without requiring the lifetime
// analyzer's per-member copies of complete alias groups. An empty group map
// retains individual output keys, which selection planning folds by base.
void CollectAccessConstraints(const FunctionPtr& func,
                              const std::map<VarPtr, std::vector<VarPtr>>& sharing_groups,
                              AllocationConstraintAnalysis& result,
                              const LifetimeAnalysisResult* lifetimes = nullptr) {
  result.needs_load_tpop_hazard_guard = NeedsLoadTpopHazardGuard(func);
  if (result.needs_load_tpop_hazard_guard) {
    HazardInputCollector collector;
    collector.Run(func->body_);
    result.target_hazard_inputs = collector.Take();
  }

  const auto* context = PassContext::Current();
  WrittenWorkspaceCollector workspace_collector(
      (context && context->GetSyncStrategy() == AutoSyncStrategy::BufId) ||
      func->GetAttr<bool>(cross_core_pipe::kAttrPtoasBufferIdSync, false));
  workspace_collector.VisitStmt(func->body_);
  result.target_hazard_inputs.written_workspaces = workspace_collector.TakeVars();
  result.target_hazard_inputs.written_workspace_bases = workspace_collector.TakeBases();
  result.target_hazard_inputs.looping_written_workspaces = workspace_collector.TakeLoopingVars();
  result.target_hazard_inputs.looping_written_workspace_bases = workspace_collector.TakeLoopingBases();
  result.target_hazard_inputs.retirable_pipeline_scratch_bases =
      workspace_collector.TakePipelineScratchBases();

  std::optional<BufferViewAnalysis> views;
  const bool buffer_selected = context && context->GetEnableBufferIR() && IsBufferIRSelected(func);
  if (buffer_selected) views.emplace(func->body_);
  std::optional<BufferViewAnalysis> declared_views;
  if (!result.declared_allocation_bases.empty()) {
    declared_views.emplace(func->body_, true);
    if (lifetimes) ValidateDeclaredAllocs(result.declared_allocation_bases, *lifetimes, *declared_views);
  }
  ForbidAliasCollector forbid_collector(sharing_groups, views ? &*views : nullptr,
                                        declared_views ? &*declared_views : nullptr, buffer_selected,
                                        func->body_, result.declared_allocation_bases);
  forbid_collector.VisitStmt(func->body_);
  result.forbid_alias = forbid_collector.Take();
}

}  // namespace

AllocationConstraintAnalysis AnalyzeAllocationConstraints(const FunctionPtr& func,
                                                          const LifetimeAnalysisResult& lifetimes,
                                                          const char* consumer) {
  AllocationConstraintAnalysis result;
  result.declared_allocation_sizes = CollectPinnedAllocSizes(func->body_, func->span_, consumer);
  for (const auto& [base, size] : result.declared_allocation_sizes) {
    static_cast<void>(size);
    result.declared_allocation_bases.insert(base);
  }
  result.remote_allocation_bases = CollectRemoteAllocBases(func->body_, func->span_, consumer);
  CollectAccessConstraints(func, lifetimes.var_sharing_groups, result, &lifetimes);
  // Retirement needs tracked lifetimes and declared-allocation exclusions.
  // Keep this proof out of the shared, lifetime-free storage-selection path.
  if (!result.target_hazard_inputs.retirable_pipeline_scratch_bases.empty()) {
    ScratchRetirementCollector retirement(result.target_hazard_inputs, lifetimes);
    retirement.Run(func, result.declared_allocation_bases);
  }
  return result;
}

AllocationConstraintAnalysis memory_reuse::CollectStorageSelectionConstraints(const FunctionPtr& function) {
  AllocationConstraintAnalysis result;
  CollectAccessConstraints(function, {}, result);
  return result;
}

}  // namespace ir
}  // namespace pypto
