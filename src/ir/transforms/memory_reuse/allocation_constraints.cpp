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
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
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
#include "pypto/ir/arith/analyzer.h"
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

// Sort endpoints by allocation identity and byte offset without adding unrelated capacities.
using StoragePoint = std::pair<uint64_t, uint64_t>;

/// Each SSA view observes the bytes of its original producer. An independent
/// write between that producer and a payload read invalidates the observation.
struct StorageWindow {
  VarPtr variable;
  uint64_t begin;
  uint64_t end;
  const Var* owner;  // Preserved by aliases and in-place updates.
  size_t version;
  const Stmt* writer;

  [[nodiscard]] StoragePoint Begin() const { return {TileMemRefBase(variable)->UniqueId(), begin}; }
  [[nodiscard]] StoragePoint End() const { return {TileMemRefBase(variable)->UniqueId(), end}; }
};

void RejectOverlap(const StorageWindow& prev, const StorageWindow& cur) {
  const auto* base = TileMemRefBase(prev.variable);
  const bool same = prev.begin == cur.begin && prev.end == cur.end;
  auto label = [same](const StorageWindow& w) {
    auto name = "'" + w.variable->name_hint_ + "'";
    if (!same) name += " (bytes [" + std::to_string(w.begin) + ", " + std::to_string(w.end) + "))";
    return name;
  };
  CHECK_SPAN(false, cur.writer->span_)
      << "Tiles " << label(prev) << " and " << label(cur)
      << (same ? " are both bound to the same slot" : " are bound to overlapping ranges")
      << " of the declared allocation '" << base->name_hint_ << "' and are live at the same time. "
      << "A write would overwrite data that is still needed. Use disjoint bytes or separate lifetimes.";
}

// Precompute the intervals used by WriteHistory. A patch writes only its
// destination rectangle, but the result still reads the whole destination.
// Project only windows sharing a coordinate system, before merging histories.
class DeclaredWindows {
  struct Range {
    uint64_t begin;
    uint64_t end;
    uint64_t pitch;
    uint64_t width;
    const Stmt* patch = nullptr;
  };
  struct Rows {
    VarPtr root;
    std::optional<ExprPtr> origin;
    bool mixed = false;
  };

 public:
  explicit DeclaredWindows(const BufferViewAnalysis& views) : views_(views) {}

  void Collect(const VarPtr& var, const AssignStmtPtr& definition, const backend::Backend* target,
               uint64_t capacity) {
    const auto tile = GetTileTypeWithMemRef(var->GetType());
    const auto space = tile->GetMemorySpace();
    const auto call = definition ? As<Call>(definition->value_) : nullptr;
    const auto assemble = IsOp(call, "tile.assemble") ? call : nullptr;
    if (space == MemorySpace::Left || space == MemorySpace::Right) {
      CollectRows(var, assemble, definition.get(), capacity);
      return;
    }
    if (space != MemorySpace::Vec) return;
    const auto ref = GetDefinedMemRef(tile);
    const auto start = As<ConstInt>(ref->byte_offset_);
    const auto access = GetAccessWindow(var, views_, target);
    const auto* base = ref->base_.get();
    if (!start || start->value_ < 0 || !access || static_cast<uint64_t>(start->value_) >= capacity ||
        access->bytes > capacity - static_cast<uint64_t>(start->value_)) {
      unknown_.insert(base);
      return;
    }
    const auto begin = static_cast<uint64_t>(start->value_);
    Range range{begin, begin + access->bytes, access->pitch, access->width};
    auto& group = vec_[base];
    group.push_back(&reads_.emplace(var.get(), range).first->second);
    if (assemble) {
      RestrictAssembleWrite(assemble, range);
      range.patch = definition.get();
      group.push_back(&writes_.emplace(var.get(), range).first->second);
    }
  }

  void Finish(std::vector<StoragePoint>& coords) {
    for (auto& [base, ranges] : vec_) {
      if (!unknown_.count(base)) ProjectColumns(ranges);
    }
    for (const auto* table : {&reads_, &writes_}) {
      for (const auto& [var, range] : *table) {
        const auto id = GetDefinedMemRef(GetTileTypeWithMemRef(var->GetType()))->base_->UniqueId();
        coords.emplace_back(id, range.begin);
        coords.emplace_back(id, range.end);
      }
    }
  }

  void Refine(StorageWindow& window, bool write) const {
    const auto* base = TileMemRefBase(window.variable);
    const auto rows = rows_.find(base);
    if (rows != rows_.end() && rows->second.mixed) return;
    const auto* var = window.variable.get();
    if (write) {
      if (auto it = writes_.find(var); it != writes_.end() && it->second.patch == window.writer) {
        window.begin = it->second.begin;
        window.end = it->second.end;
        return;
      }
    }
    if (auto it = reads_.find(var); it != reads_.end()) {
      window.begin = it->second.begin;
      window.end = it->second.end;
    }
  }

 private:
  // With a common row pitch and identical row spans, column overlap
  // is identical in every row. Dense accesses must cover that entire
  // band or miss it. Otherwise retain the enclosing byte intervals.
  static void ProjectColumns(const std::vector<Range*>& ranges) {
    const auto it =
        std::find_if(ranges.begin(), ranges.end(), [](const Range* r) { return r->width < r->pitch; });
    if (it == ranges.end()) return;
    const auto& first = **it;
    const auto pitch = first.pitch;
    const auto start = first.begin - first.begin % pitch;
    const auto stop = first.end - first.width - first.begin % pitch;
    for (const auto* r : ranges) {
      if (r->width == r->pitch) {
        if (r->end <= start || (r->begin >= stop && r->begin - stop >= pitch)) continue;
        if (r->begin > start || r->end < stop || r->end - stop < pitch) return;
      } else if (r->pitch != pitch || r->begin < start || r->begin - start > pitch - r->width ||
                 r->end - r->width != stop + (r->begin - start)) {
        return;
      }
    }
    for (auto* r : ranges) {
      if (r->width < r->pitch) r->end = r->begin + r->width;
    }
  }

  // Boxed L0A/B layouts do not have a flat row pitch. Compare direct
  // slices and inserts in logical rows of one common parent. The parent
  // covers all such rows, including when the common origin is symbolic.
  void CollectRows(const VarPtr& var, const CallPtr& assemble, const Stmt* definition, uint64_t capacity) {
    const auto view = views_.Get(var);
    auto& rows = rows_[TileMemRefBase(var)];
    if (!rows.root) rows.root = view.root;
    if (!view.root || rows.root != view.root) rows.mixed = true;
    const auto op = assemble ? assemble : view.slice;
    if (!op || rows.mixed) return;
    // An unprojectable subview must not mix physical bytes with logical rows.
    rows.mixed = true;
    if (op->args_.size() < 3) return;
    const auto parent = views_.Get(op->args_[0]);
    if (parent.window || parent.root != view.root) return;
    const auto tile = As<TileType>((assemble ? op->args_[1] : var)->GetType());
    const auto offsets = As<MakeTuple>(op->args_[2]);
    if (!tile || tile->shape_.size() != 2 || !offsets || offsets->elements_.size() != 2) return;
    const auto height = As<ConstInt>(tile->shape_[0]);
    const auto ref = GetTypeMemRef(view.root->GetType()).value_or(nullptr);
    const auto start = ref ? As<ConstInt>(ref->byte_offset_) : nullptr;
    if (!height || height->value_ <= 0 || !start || start->value_ < 0) return;
    const auto origin = SplitOrigin(offsets->elements_[0]);
    if (!rows.origin) rows.origin = origin.symbolic;
    const auto begin = start->value_ + origin.displacement;
    const auto end = begin + height->value_;
    if (!AreExprsEqual(*rows.origin, origin.symbolic) || origin.displacement < 0 || end > capacity) {
      return;
    }
    rows.mixed = false;
    auto& table = assemble ? writes_ : reads_;
    table[var.get()] = {static_cast<uint64_t>(begin), static_cast<uint64_t>(end), 0, 0, definition};
  }

  // Narrow only the write. Later reads of the assembled result can still
  // observe any byte of the destination. Keep the full window for unknown
  // offsets and for layouts where a row pitch cannot describe the transfer.
  static void RestrictAssembleWrite(const CallPtr& call, Range& write) {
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
    write.end = static_cast<uint64_t>(write.begin + last_row * pitch + right);
    write.begin += static_cast<uint64_t>(row->value_ * pitch + col->value_ * bytes);
    write.width = static_cast<uint64_t>(cols->value_ * bytes);
  }

  const BufferViewAnalysis& views_;
  std::unordered_map<const Var*, Range> reads_;
  std::unordered_map<const Var*, Range> writes_;
  std::unordered_map<const Var*, Rows> rows_;
  std::unordered_set<const Var*> unknown_;
  std::unordered_map<const Var*, std::vector<Range*>> vec_;
};

/// A region exports the reads that can see its input, the last writes that
/// can reach its output, and whether any path preserves the input (per byte).
/// Sequence checks only the crossing write/read pairs. Choice unions the two
/// alternatives without checking one arm against the other.
class WriteHistory {
  // Only an access from a different owner can invalidate an observation.
  // The two oldest observations / newest writes with distinct owners suffice.
  template <bool Oldest>
  struct Owners {
    const StorageWindow* first = nullptr;
    const StorageWindow* second = nullptr;

    void Include(const Owners& other) {
      for (auto* value : {other.first, other.second}) {
        if (!value) break;
        auto better = [&](const StorageWindow* old) {
          return !old || (Oldest ? value->version < old->version : value->version > old->version);
        };
        if (better(first)) {
          if (first && first->owner != value->owner) second = first;
          first = value;
        } else if (first->owner != value->owner && better(second)) {
          second = value;
        }
      }
    }
  };

  struct Ends {
    Owners<true> reads;
    Owners<false> writes;

    void Include(const Ends& other) {
      reads.Include(other.reads);
      writes.Include(other.writes);
    }
  };

  // Keep the oldest observation a backedge could invalidate. The actual
  // loop entry decides whether its definition predates this iteration.
  struct Conflict {
    const StorageWindow* read = nullptr;
    const StorageWindow* write = nullptr;

    void Include(Conflict other) {
      if (other.read && (!read || other.read->version < read->version)) *this = other;
    }

    static Conflict Between(const Ends& before, const Ends& after) {
      for (auto* r : {after.reads.first, after.reads.second}) {
        if (!r) break;
        const auto* w = before.writes.first;
        if (w && w->owner == r->owner) w = before.writes.second;
        if (w && w->version > r->version) return {r, w};
      }
      return {};
    }

    void Check(size_t entry = std::numeric_limits<size_t>::max()) const {
      if (read && read->version < entry) RejectOverlap(*read, *write);
    }
  };

  // Uniform operations either retain or replace each end, then add a
  // constant set of accesses. This form is closed under composition.
  struct Update {
    Ends add;
    bool keep_reads = true;
    bool keep_writes = true;
    bool through = true;
  };

  // Bytes with and without a write-free path respond differently to a
  // preceding write or following read. Group them by their state before
  // pending updates; pending.through gives their current state.
  struct Group {
    bool present = false;
    Ends ends;
    Conflict loop;
    Update pending;

    void Apply(const Update& op) {
      if (!op.keep_reads) {
        ends.reads = pending.add.reads = {};
        pending.keep_reads = false;
        loop = {};
      }
      if (!op.keep_writes) {
        ends.writes = pending.add.writes = {};
        pending.keep_writes = false;
        loop = {};
      }
      // Only uniform additions touch every byte. Never cross the extrema
      // of disjoint children when pulling their summaries up the tree.
      loop.Include(Conflict::Between(ends, op.add));
      ends.Include(op.add);
      loop.Include(Conflict::Between(op.add, ends));
      pending.add.Include(op.add);
      pending.through = op.through;
    }
  };

 public:
  enum class Merge { Sequence, Choice };

  // All regions use the same compressed interval tree. A leaf summarizes a
  // uniform interval. Only a partial access splits it, O(log N) per access.
  struct Region {
    std::array<Group, 2> groups;
    std::unique_ptr<Region[]> children;

    // A leaf always uses group 1, even after a write closes its input path.
    Region() { groups[1].present = true; }

    void Push() {
      if (!children) {
        children = std::make_unique<Region[]>(2);
        for (int i : {0, 1}) children[i].groups[1] = groups[1];
      } else {
        for (int i : {0, 1}) {
          for (auto& part : children[i].groups) {
            if (part.present) part.Apply(groups[part.pending.through].pending);
          }
        }
      }
    }

    void Pull() {
      groups = {};
      for (int i : {0, 1}) {
        for (const auto& part : children[i].groups) {
          if (!part.present) continue;
          auto& dst = groups[part.pending.through];
          dst.present = true;
          dst.pending.through = part.pending.through;
          dst.ends.Include(part.ends);
          dst.loop.Include(part.loop);
        }
      }
    }

    void CloseLoop(size_t start, bool repeats, bool may_skip) {
      for (auto& part : groups) {
        if (repeats) part.loop.Check(start);
        if (may_skip) part.pending.through = true;
      }
    }

    void Combine(const Ends& uniform, bool through, Merge mode, bool prepend = false) {
      for (auto& part : groups) {
        if (!part.present) continue;
        const bool open = part.pending.through;
        Update op{uniform};
        if (mode == Merge::Choice) {
          op.through = open || through;
        } else {
          // For A followed by B, export B's reads only where A can pass
          // input through. Export A's writes only where B can do the same.
          const auto& a = prepend ? uniform : part.ends;
          const auto& b = prepend ? part.ends : uniform;
          Conflict::Between(a, b).Check();
          op.through = open && through;
          if (prepend) {
            op.keep_reads = through;
            if (!open) op.add.writes = {};
          } else {
            op.keep_writes = through;
            if (!open) op.add.reads = {};
          }
        }
        part.Apply(op);
      }
    }

    // A uniform side costs O(1). Each recursive merge consumes one split
    // permanently. With O(log N) splits per access, all joins cost O(N log N).
    void Join(Region other, Merge mode) {
      if (!other.children) {
        Combine(other.groups[1].ends, other.groups[1].pending.through, mode);
      } else if (!children) {
        other.Combine(groups[1].ends, groups[1].pending.through, mode, true);
        *this = std::move(other);
      } else {
        Push();
        other.Push();
        for (int i : {0, 1}) children[i].Join(std::move(other.children[i]), mode);
        Pull();
      }
    }
  };

  explicit WriteHistory(std::vector<StoragePoint> coords) : coords_(std::move(coords)) {
    std::sort(coords_.begin(), coords_.end());
    coords_.erase(std::unique(coords_.begin(), coords_.end()), coords_.end());
  }

  void Record(Region& region, const StorageWindow& window, bool write, const DeclaredWindows& ranges) const {
    Ends ends;
    auto& access = write ? ends.writes.first : ends.reads.first;
    access = &window;
    auto interval = window;
    ranges.Refine(interval, write);
    Record(region, 0, coords_.size() - 1, Index(interval.Begin()), Index(interval.End()), ends);
  }

 private:
  [[nodiscard]] size_t Index(StoragePoint point) const {
    const auto it = std::lower_bound(coords_.begin(), coords_.end(), point);
    INTERNAL_CHECK(it != coords_.end() && *it == point) << "Missing declared storage endpoint";
    return it - coords_.begin();
  }

  static void Record(Region& region, size_t lo, size_t hi, size_t begin, size_t end, const Ends& ends) {
    if (begin <= lo && hi <= end) {
      region.Combine(ends, !ends.writes.first, Merge::Sequence);
      return;
    }
    region.Push();
    const auto mid = lo + (hi - lo) / 2;
    if (begin < mid) Record(region.children[0], lo, mid, begin, end, ends);
    if (mid < end) Record(region.children[1], mid, hi, begin, end, ends);
    region.Pull();
  }

  std::vector<StoragePoint> coords_;
};

/// Validate the storage chosen by the author before either planner packs it.
/// A read uses the history on its own control-flow path. In particular, a read
/// in one arm never observes a write in the other, even for an outer value.
class DeclaredStorageValidator : public IRVisitor {
 public:
  DeclaredStorageValidator(const std::map<const Var*, uint64_t>& sizes, const StmtPtr& body,
                           const backend::Backend* backend, const BufferViewAnalysis& views)
      : tuple_results_(body),
        backend_(backend),
        sizes_(sizes),
        ranges_(views),
        history_(CollectEndpoints(body)) {}

  void Validate(const StmtPtr& body) {
    VisitStmt(body);

    // TPUSH control reads can outlive their branch. Scaling writes must agree
    // on the owner even across mutually exclusive paths. A sorted sweep needs
    // only the furthest end, since overlapping intervals must share an owner.
    const StorageWindow* active = nullptr;
    for (const auto& [begin, window] : scaling_) {
      if (active && begin < active->End() && active->owner != window->owner) {
        const auto [earlier, later] =
            std::minmax(active, window, [](auto* a, auto* b) { return a->version < b->version; });
        RejectOverlap(*earlier, *later);
      }
      if (!active || active->End() < window->End()) active = window;
    }
  }

 private:
  using UnobservedYields = std::set<std::pair<const ControlFlowBody*, size_t>>;

  class StorageUseCollector : public IRVisitor {
   public:
    explicit StorageUseCollector(DeclaredStorageValidator& validator) : validator_(validator) {}

    void CollectUnobserved(UnobservedYields& unused) {
      // Results are consumed after their definition, so one reverse walk
      // propagates demand through chains of same-window yields.
      for (auto it = forwards_.rbegin(); it != forwards_.rend(); ++it) {
        if (it->may_exit && observed_.count(it->result)) {
          observed_.insert(it->source);
        } else if (!it->may_repeat) {
          unused.emplace(it->body, it->index);
        }
      }
    }

    std::vector<StoragePoint> coords;

   private:
    void RecordVar(const VarPtr& var, const AssignStmtPtr& definition = nullptr) {
      if (!var) return;
      const auto* base = TileMemRefBase(var);
      const auto range = validator_.sizes_.find(base);
      if (range == validator_.sizes_.end() || !recorded_.insert(var.get()).second) return;
      validator_.ranges_.Collect(var, definition, validator_.backend_, range->second);
      const auto tile = GetTileTypeWithMemRef(var->GetType());
      const auto ref = GetDefinedMemRef(tile);
      const auto start = As<ConstInt>(ref->byte_offset_);
      if (!start || start->value_ < 0) return;
      const auto begin = static_cast<uint64_t>(start->value_);
      if (begin >= range->second) return;
      const auto space = tile->GetMemorySpace().value_or(ref->declared_space_.value_or(MemorySpace::DDR));
      const auto remaining = range->second - begin;
      coords.emplace_back(base->UniqueId(), begin);
      if (ref->size_ <= remaining) coords.emplace_back(base->UniqueId(), begin + ref->size_);
      if (auto phys = utils::StaticPhysicalAllocationBytes(tile, space, validator_.backend_);
          phys && *phys <= remaining) {
        coords.emplace_back(base->UniqueId(), begin + *phys);
      }
    }

    // A counted loop can forward a value to its next iteration or to its
    // caller. Prove reachability for each domain without expanding the loop.
    struct LoopPaths {
      arith::Analyzer earlier;
      arith::Analyzer last;
      std::unordered_set<const Var*> local_joins;

      static std::unique_ptr<LoopPaths> Analyze(const LoopStmtPtr& op) {
        auto loop = As<ForStmt>(op);
        if (!loop || loop->iter_args_.empty() || GetScalarDtype(loop->loop_var_) != DataType::INDEX) {
          return nullptr;
        }
        const auto start = transform_utils::EvalConstInt(loop->start_);
        const auto stop = transform_utils::EvalConstInt(loop->stop_);
        const auto step = transform_utils::EvalConstInt(loop->step_);
        if (!start || !stop || !step) return nullptr;
        const auto count = transform_utils::ComputeStaticTripCount(*start, *stop, *step);
        if (count <= 1 || count == std::numeric_limits<int64_t>::max()) return nullptr;
        const auto last = static_cast<int64_t>(*start + static_cast<__int128>(*step) * (count - 1));
        const auto prev = last - *step;
        auto paths = std::make_unique<LoopPaths>();
        paths->earlier.const_int_bound.Update(loop->loop_var_,
                                              {std::min(*start, prev), std::max(*start, prev)});
        paths->last.Bind(loop->loop_var_, std::make_shared<ConstInt>(last, DataType::INDEX, op->span_));
        return paths;
      }

      // Reaching the true arm of a conjunction or the false arm of a
      // disjunction requires both operands to take that value.
      static bool MayTake(arith::Analyzer& facts, const ExprPtr& condition, bool taken) {
        if (auto both = As<And>(condition); both && taken) {
          return MayTake(facts, both->left_, true) && MayTake(facts, both->right_, true);
        }
        if (auto either = As<Or>(condition); either && !taken) {
          return MayTake(facts, either->left_, false) && MayTake(facts, either->right_, false);
        }
        return !facts.CanProve(taken ? MakeNot(condition, condition->span_) : condition);
      }

      void BindIndex(const AssignStmtPtr& op) {
        // Propagate numeric facts through SSA without inlining an expression tree.
        for (auto* facts : {&earlier, &last}) {
          const auto bound = facts->const_int_bound(op->value_);
          facts->const_int_bound.Update(op->var_, bound);
          if (bound.is_const() && bound.min_value > arith::ConstIntBound::kNegInf &&
              bound.max_value < arith::ConstIntBound::kPosInf) {
            facts->rewrite_simplify.Update(
                op->var_, std::make_shared<ConstInt>(bound.min_value, DataType::INDEX, op->span_));
          }
        }
      }
    };

    struct Forward {
      const ControlFlowBody* body;
      size_t index;
      const Var* source;
      const Var* result;
      bool may_repeat;
      bool may_exit;
    };

    void VisitVarLike_(const VarPtr& var) override {
      RecordVar(var);
      if (As<TileType>(var->GetType())) observed_.insert(var.get());
    }
    void VisitExpr_(const IterArgPtr& arg) override { VisitVarLike_(arg); }

    void VisitStmt_(const AssignStmtPtr& op) override {
      RecordVar(op->var_, op);
      if (paths_ && As<ScalarType>(op->var_->GetType()) && GetScalarDtype(op->var_) == DataType::INDEX &&
          !As<Call>(op->value_)) {
        paths_->BindIndex(op);
      }
      IRVisitor::VisitStmt_(op);
    }

    void VisitLoopStmt_(const LoopStmtPtr& op) override {
      for (const auto& arg : op->iter_args_) {
        if (arg->initValue_) VisitExpr(arg->initValue_);
        RecordVar(arg);
      }
      if (auto loop = As<WhileStmt>(op)) VisitExpr(loop->condition_);
      if (auto loop = As<ForStmt>(op)) {
        VisitExpr(loop->start_);
        VisitExpr(loop->stop_);
        VisitExpr(loop->step_);
      }
      auto outer = std::exchange(paths_, LoopPaths::Analyze(op));
      VisitArm(op, op->body_, memory_reuse::LoopMayExecute(op, true), true);
      paths_ = std::move(outer);
      for (const auto& result : op->return_vars_) RecordVar(result);
    }

    void VisitStmt_(const IfStmtPtr& op) override {
      VisitExpr(op->condition_);
      auto visit = [&](const ControlFlowBodyPtr& body, bool taken) {
        if (!body) return;
        const bool can_repeat =
            repeat_ && (!paths_ || LoopPaths::MayTake(paths_->earlier, op->condition_, taken));
        const bool can_exit = exit_ && (!paths_ || LoopPaths::MayTake(paths_->last, op->condition_, taken));
        VisitArm(op, body, can_repeat, can_exit);
      };
      visit(op->then_body_, true);
      visit(op->else_body_, false);
      for (const auto& result : op->return_vars_) {
        RecordVar(result);
        if (paths_ && result) paths_->local_joins.insert(result.get());
      }
    }

    void VisitArm(const ControlFlowStmtPtr& op, const ControlFlowBodyPtr& body, bool repeat, bool exit) {
      if (!body) return;
      const auto saved_repeat = std::exchange(repeat_, repeat);
      const auto saved_exit = std::exchange(exit_, exit);
      VisitStmt(body->stmts_);
      for (size_t i = 0; i < body->yield_values_.size(); ++i) {
        const auto& value = body->yield_values_[i];
        auto source = AsVarLike(value);
        auto result = i < op->return_vars_.size() ? op->return_vars_[i] : nullptr;
        auto from = source ? GetTypeMemRef(source->GetType()).value_or(nullptr) : nullptr;
        auto to = result ? GetTypeMemRef(result->GetType()).value_or(nullptr) : nullptr;
        if (from && to && memory_reuse::SamePhysicalWindow(from, to)) {
          RecordVar(source);
          // The last iteration of an inner loop can still supply an outer
          // backedge. Only joins in this loop share its exit condition.
          if (repeat && (!paths_ || !paths_->local_joins.count(source.get()))) {
            observed_.insert(source.get());
          }
          forwards_.push_back({body.get(), i, source.get(), result.get(), repeat, exit});
        } else {
          VisitExpr(value);
        }
      }
      repeat_ = saved_repeat;
      exit_ = saved_exit;
    }

    bool repeat_ = false;
    bool exit_ = true;
    std::unique_ptr<LoopPaths> paths_;
    std::unordered_set<const Var*> recorded_;
    std::unordered_set<const Var*> observed_;
    std::vector<Forward> forwards_;
    DeclaredStorageValidator& validator_;
  };

  std::vector<StoragePoint> CollectEndpoints(const StmtPtr& body) {
    StorageUseCollector collector(*this);
    collector.VisitStmt(body);
    collector.CollectUnobserved(unobserved_);
    ranges_.Finish(collector.coords);
    return std::move(collector.coords);
  }

  [[nodiscard]] const StorageWindow* Lookup(const ExprPtr& expr) const {
    const auto it = bindings_.find(AsVarLike(expr).get());
    return it == bindings_.end() ? nullptr : it->second;
  }

  // Unrolled stages often test (step // group) % count against distinct
  // constants. Keep the SSA index and both divisors in the selector key.
  using StageSelector = std::tuple<VarPtr, int64_t, int64_t>;
  struct StageGuard {
    StageSelector selector;
    int64_t stage;
  };
  std::map<StageSelector, std::vector<int64_t>> active_stages_;
  std::map<const Var*, StageGuard> guarded_payloads_;
  std::unordered_set<const Var*> handles_;

  static std::optional<StageGuard> GetStageGuard(const ExprPtr& condition) {
    const auto eq = As<Eq>(condition);
    const auto stage = eq ? As<ConstInt>(eq->right_) : nullptr;
    const auto mod = eq ? As<FloorMod>(eq->left_) : nullptr;
    const auto count = mod ? As<ConstInt>(mod->right_) : nullptr;
    if (!stage || !count || count->value_ <= 0 || GetScalarDtype(mod) != DataType::INDEX) {
      return std::nullopt;
    }
    const auto div = As<FloorDiv>(mod->left_);
    const auto group = div ? As<ConstInt>(div->right_) : nullptr;
    if (div && (!group || group->value_ <= 0 || GetScalarDtype(div) != DataType::INDEX)) {
      return std::nullopt;
    }
    const auto index = AsVarLike(div ? div->left_ : mod->left_);
    if (!index || GetScalarDtype(index) != DataType::INDEX) return std::nullopt;
    return StageGuard{{index, group ? group->value_ : 1, count->value_}, stage->value_};
  }

  // Only the then arm wrote a payload. A later, mutually exclusive stage
  // necessarily sees the else arm's handle. Outside that arm the payload
  // remains live through every forwarding use.
  bool ForwardsHandleOnThisPath(const Var* owner) const {
    const auto guard = guarded_payloads_.find(owner);
    if (guard == guarded_payloads_.end()) return false;
    const auto& stages = active_stages_.at(guard->second.selector);
    return !stages.empty() && stages.back() != guard->second.stage;
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    VisitExpr(op->condition_);
    const auto guard = GetStageGuard(op->condition_);
    auto prefix = std::exchange(region_, {});
    if (guard) active_stages_[guard->selector].push_back(guard->stage);
    VisitControlFlowBody(op->then_body_);
    if (guard) active_stages_.at(guard->selector).pop_back();
    auto arms = std::exchange(region_, {});
    if (op->HasElse()) VisitControlFlowBody(op->else_body_);
    arms.Join(std::move(region_), WriteHistory::Merge::Choice);
    prefix.Join(std::move(arms), WriteHistory::Merge::Sequence);
    region_ = std::move(prefix);

    // The arms observe their own yielded values. The result starts at the
    // join, in the result window chosen by InitMemRef and yield repair.
    for (size_t i = 0; i < op->return_vars_.size(); ++i) {
      const auto* result = Bind(op->return_vars_[i], nullptr, nullptr);
      if (!result || !op->HasElse() || i >= op->then_body_->yield_values_.size() ||
          i >= op->else_body_->yield_values_.size()) {
        continue;
      }
      const auto* lhs = Lookup(op->then_body_->yield_values_[i]);
      const auto* rhs = Lookup(op->else_body_->yield_values_[i]);
      const auto forwards = [result](const StorageWindow* source) {
        return source && source->Begin() == result->Begin() && source->End() == result->End();
      };
      if (!forwards(lhs) || !forwards(rhs) || !handles_.count(rhs->owner)) continue;
      if (handles_.count(lhs->owner)) {
        handles_.insert(result->owner);
      } else if (guard) {
        guarded_payloads_.emplace(result->owner, *guard);
      }
    }
  }

  void VisitLoopStmt_(const LoopStmtPtr& op) override {
    // Evaluate loop-entry expressions in the enclosing scope before entering the loop.
    for (const auto& arg : op->iter_args_) {
      if (arg && arg->initValue_) VisitExpr(arg->initValue_);
    }
    if (auto for_stmt = As<ForStmt>(op)) {
      VisitExpr(for_stmt->start_);
      VisitExpr(for_stmt->stop_);
      VisitExpr(for_stmt->step_);
    }

    auto prefix = std::exchange(region_, {});
    const auto start = ++position_;
    std::vector<const StorageWindow*> carry_windows(op->iter_args_.size(), nullptr);
    for (size_t i = 0; i < op->iter_args_.size(); ++i) {
      const auto& arg = op->iter_args_[i];
      if (!arg) continue;
      carry_windows[i] = BindCarry(arg, Lookup(arg->initValue_));
    }
    if (auto while_stmt = As<WhileStmt>(op)) {
      VisitExpr(while_stmt->condition_);
    }
    if (op->body_ && memory_reuse::LoopMayExecute(op, false)) {
      VisitControlFlowBody(op->body_);
      // A yield outside its carry window causes a copy back at the end of each iteration.
      const auto& yields = op->body_->yield_values_;
      for (size_t i = 0; i < carry_windows.size() && i < yields.size(); ++i) {
        const auto* carry = carry_windows[i];
        if (!carry) continue;
        const auto yielded_var = AsVarLike(yields[i]);
        if (yielded_var.get() == op->iter_args_[i].get()) continue;
        const auto* yielded_win = Lookup(yields[i]);
        if (yielded_win && TileMemRefBase(yielded_win->variable) == TileMemRefBase(carry->variable) &&
            yielded_win->begin == carry->begin && yielded_win->end == carry->end &&
            yielded_win->version > start) {
          continue;
        }
        auto backedge = *carry;
        backedge.writer = op.get();
        backedge.version = ++position_;
        Write(windows_.emplace_back(backedge));
      }
    }

    // A byte reaching the next iteration is either unchanged or comes
    // from a last write in this body. No second walk or fixed point is needed.
    const auto loop = As<ForStmt>(op);
    region_.CloseLoop(start, memory_reuse::LoopMayExecute(op, true),
                      !loop || !transform_utils::EvalConstTripCount(loop).value_or(0));
    prefix.Join(std::move(region_), WriteHistory::Merge::Sequence);
    region_ = std::move(prefix);

    // Loop results start at loop exit, matching IfStmt return variables.
    for (size_t i = 0; i < op->return_vars_.size(); ++i) {
      const auto* carry = i < carry_windows.size() ? carry_windows[i] : nullptr;
      BindCarry(op->return_vars_[i], carry);
    }
  }

  void VisitControlFlowBody(const ControlFlowBodyPtr& body) override {
    if (!body) return;
    TagYieldCopies(body);
    VisitStmt(body->stmts_);
    for (size_t i = 0; i < body->yield_values_.size(); ++i) {
      const auto& value = body->yield_values_[i];
      const auto* window = Lookup(value);
      if (window && ForwardsHandleOnThisPath(window->owner)) continue;
      if (!unobserved_.count({body.get(), i})) VisitExpr(value);
    }
  }

  void VisitExpr_(const IterArgPtr& arg) override { VisitVarLike_(arg); }

  void VisitVarLike_(const VarPtr& var) override {
    if (const auto* window = Lookup(var)) history_.Record(region_, *window, false, ranges_);
  }

  void VisitStmt_(const AssignStmtPtr& op) override {
    if (tuple_results_.IsProjection(op)) return;
    Evaluate(op.get(), op->value_, op->var_);
  }

  void VisitStmt_(const EvalStmtPtr& op) override { Evaluate(op.get(), op->expr_, nullptr); }

  void Evaluate(const Stmt* stmt, const ExprPtr& value, const VarPtr& output) {
    const auto call = As<Call>(value);
    const auto* entry = call ? LookupOpEntry(call->op_) : nullptr;
    const auto* parent = Lookup(op_predicates::GetBufferAliasSource(value));
    if (AsVarLike(value) ||
        (entry && entry->GetExecutionMemoryAccessEvidence() == ExecutionMemoryAccessEvidence::NoAccess)) {
      if (output) {
        const auto* bound = Bind(output, parent, nullptr);
        if (bound && IsOp(call, "tile.create")) handles_.insert(bound->owner);
      }
      return;
    }

    // Consume inputs before publishing writes. A writeback may have no SSA
    // result; its operand effect is still a write through the existing window.
    const bool mutates = entry && entry->GetIRStage() == OpIRStage::Functional && entry->WritesAnyArg();
    if (mutates) {
      for (size_t i = 0; i < call->args_.size(); ++i) {
        if (ArgEffectReads(entry->GetArgEffect(i, call->kwargs_)) || !AsVarLike(call->args_[i])) {
          VisitExpr(call->args_[i]);
        }
      }
    } else {
      VisitExpr(value);
    }
    if (output) {
      if (const auto* tuple = tuple_results_.Get(output)) {
        for (const auto& var : tuple->outputs) Bind(var, nullptr, stmt);
      } else {
        const auto* result = Bind(output, parent, stmt, std::nullopt, call);
        // Writes through a descriptor refresh it, but each SSA result
        // observes that particular update, including through later views.
        if (result && parent && (IsOp(call, "tile.extract_into") || IsOp(call, "tile.matmul_acc"))) {
          auto snapshot = *result;
          snapshot.owner = output.get();
          bindings_[output.get()] = &windows_.emplace_back(snapshot);
        }
      }
    }
    if (!mutates) return;
    for (size_t i = 0; i < call->args_.size(); ++i) {
      if (!ArgEffectWrites(entry->GetArgEffect(i, call->kwargs_))) continue;
      const auto* target = Lookup(call->args_[i]);
      if (!target || (target == parent && output && Lookup(output))) continue;
      auto update = *target;
      update.writer = stmt;
      update.version = ++position_;
      Write(windows_.emplace_back(update));
    }
  }

  // Overlapping tail copies from yield repair can carry identical bytes.
  // Group them by (dst_base, dst_slot, src_base, src_slot, space, dst_off - src_off)
  // and verify against the group leader using the same CopiesAgreeOnOverlap proof
  // as YieldFixup, even when copies for distinct slots interleave.
  void TagYieldCopies(const ControlFlowBodyPtr& body) {
    const auto seq = As<SeqStmts>(body->stmts_);
    if (!seq || body->yield_values_.size() < 2) return;
    std::unordered_set<const Var*> yielded;
    for (const auto& value : body->yield_values_) {
      if (auto var = AsVarLike(value)) yielded.insert(var.get());
    }
    auto const_slot = [](const MemRefPtr& ref) -> int64_t {
      const auto slot = ref->slot_index_ ? As<ConstInt>(*ref->slot_index_) : nullptr;
      return slot ? slot->value_ : -1;
    };
    using CopyGroupKey = std::tuple<const Var*, int64_t, const Var*, int64_t, MemorySpace, int64_t>;
    std::map<CopyGroupKey, AssignStmtPtr> leaders;
    for (auto it = seq->stmts_.rbegin(); it != seq->stmts_.rend(); ++it) {
      const auto move = As<AssignStmt>(*it);
      if (!move || !yielded.count(move->var_.get())) break;
      const auto call = As<Call>(move->value_);
      if (!IsOp(call, "tile.move") || call->args_.size() != 1) break;
      const auto dst_tile = GetTileTypeWithMemRef(move->var_->GetType());
      const auto src_tile = GetTileTypeWithMemRef(call->args_[0]->GetType());
      if (!src_tile || !dst_tile) continue;
      const auto space = dst_tile->GetMemorySpace();
      if (!space || space != src_tile->GetMemorySpace()) continue;
      const auto dst_ref = GetDefinedMemRef(dst_tile);
      const auto src_ref = GetDefinedMemRef(src_tile);
      if (!dst_ref || !src_ref || !dst_ref->base_ || !src_ref->base_ || dst_ref->size_ != src_ref->size_ ||
          !sizes_.count(dst_ref->base_.get())) {
        continue;
      }
      const auto dst_off = As<ConstInt>(dst_ref->byte_offset_);
      const auto src_off = As<ConstInt>(src_ref->byte_offset_);
      if (!dst_off || !src_off || dst_off->value_ < 0 || src_off->value_ < 0) continue;
      const CopyGroupKey key{dst_ref->base_.get(),
                             const_slot(dst_ref),
                             src_ref->base_.get(),
                             const_slot(src_ref),
                             *space,
                             dst_off->value_ - src_off->value_};
      auto [entry, inserted] = leaders.emplace(key, move);
      if (!inserted &&
          memory_reuse::CopiesAgreeOnOverlap(
              call->args_[0], move->var_, As<Call>(entry->second->value_)->args_[0], entry->second->var_)) {
        copy_owners_[move->var_.get()] = entry->second->var_.get();
      }
    }
  }

  const StorageWindow* BindCarry(const VarPtr& var, const StorageWindow* seed) {
    if (!var) return nullptr;
    std::optional<uint64_t> seed_bytes;
    if (seed) {
      const auto* base = TileMemRefBase(var);
      const auto tile = GetTileTypeWithMemRef(var->GetType());
      const auto ref = tile ? GetDefinedMemRef(tile) : nullptr;
      const auto start = ref ? As<ConstInt>(ref->byte_offset_) : nullptr;
      if (base && TileMemRefBase(seed->variable) == base && start && start->value_ >= 0 &&
          static_cast<uint64_t>(start->value_) == seed->begin) {
        seed_bytes = seed->end - seed->begin;
      }
    }
    return Bind(var, nullptr, nullptr, seed_bytes);
  }

  const StorageWindow* Bind(const VarPtr& var, const StorageWindow* parent, const Stmt* writer,
                            std::optional<uint64_t> inherited_bytes = std::nullopt,
                            const CallPtr& call = nullptr) {
    if (!var) return nullptr;
    const auto* base = TileMemRefBase(var);
    auto range = sizes_.find(base);
    if (range == sizes_.end()) return nullptr;
    const auto tile = GetTileTypeWithMemRef(var->GetType());
    const auto ref = GetDefinedMemRef(tile);
    if (parent && TileMemRefBase(parent->variable) != base) parent = nullptr;
    const auto space = tile->GetMemorySpace().value_or(ref->declared_space_.value_or(MemorySpace::DDR));
    const auto start = As<ConstInt>(ref->byte_offset_);
    uint64_t begin = 0;
    uint64_t bytes = 0;
    if (!start) {
      // A dynamic slice of a known slot can touch its parent's window. A
      // runtime-selected slot has no static window; the author owns rotation.
      if (!parent) return nullptr;
      begin = parent->begin;
      bytes = parent->end - begin;
    } else {
      if (start->value_ < 0) return nullptr;
      begin = static_cast<uint64_t>(start->value_);
      const auto source = parent ? GetTypeMemRef(parent->variable->GetType()).value_or(nullptr) : nullptr;
      if (inherited_bytes) {
        bytes = *inherited_bytes;
      } else if (source && !memory_reuse::SamePhysicalWindow(source, ref)) {
        // InitMemRef already measured this subview in its parent's layout,
        // including any row pitch. Full-window aliases inherit the payload span.
        bytes = ref->size_;
      } else if (parent) {
        bytes = parent->end - parent->begin;
      } else {
        // A zero-offset MemRef may carry the whole slot's capacity.
        bytes = utils::StaticPhysicalAllocationBytes(tile, space, backend_).value_or(ref->size_);
      }
    }
    if (!bytes) return nullptr;
    const auto capacity = range->second;
    INTERNAL_CHECK_SPAN(begin < capacity && bytes <= capacity - begin, var->span_)
        << "Tile '" << var->name_hint_ << "' exceeds the declared allocation '" << base->name_hint_ << "'";
    const auto* owner = parent ? parent->owner : var.get();
    if (parent && writer) {
      if (IsOp(call, "tile.assemble") ||
          (IsOp(call, "tile.fillpad_inplace") && parent->variable.get() != parent->owner)) {
        owner = var.get();
      }
    }
    if (auto copy = copy_owners_.find(var.get()); copy != copy_owners_.end()) {
      owner = copy->second;
    }
    ++position_;
    const size_t version = parent && !writer ? parent->version : position_;
    auto& window = windows_.emplace_back(StorageWindow{var, begin, begin + bytes, owner, version, writer});
    bindings_[var.get()] = &window;
    if (writer) Write(window);
    return &window;
  }

  void Write(const StorageWindow& window) {
    if (As<TileType>(window.variable->GetType())->memory_space_ == MemorySpace::Scaling) {
      scaling_.emplace(window.Begin(), &window);
    }
    history_.Record(region_, window, true, ranges_);
  }

  BufferTupleResults tuple_results_;
  const backend::Backend* backend_;
  const std::map<const Var*, uint64_t>& sizes_;
  UnobservedYields unobserved_;
  DeclaredWindows ranges_;
  WriteHistory history_;
  WriteHistory::Region region_;
  std::multimap<StoragePoint, const StorageWindow*> scaling_;
  size_t position_ = 0;
  std::deque<StorageWindow> windows_;  // Stable addresses for region summaries.
  std::unordered_map<const Var*, const StorageWindow*> bindings_;
  std::unordered_map<const Var*, const Var*> copy_owners_;
};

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
                              AllocationConstraintAnalysis& result) {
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
  if (context && context->GetEnableBufferIR() && IsBufferIRSelected(func)) views.emplace(func->body_);
  std::optional<BufferViewAnalysis> declared_views;
  if (!result.declared_allocation_bases.empty()) {
    declared_views.emplace(func->body_, true);
    const auto* backend = context
                              ? context->TryGetBackend()
                              : (backend::BackendConfig::IsConfigured() ? backend::GetBackend() : nullptr);
    DeclaredStorageValidator(result.declared_allocation_sizes, func->body_, backend, *declared_views)
        .Validate(func->body_);
  }
  ForbidAliasCollector forbid_collector(sharing_groups, views ? &*views : nullptr,
                                        declared_views ? &*declared_views : nullptr, views.has_value(),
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
  CollectAccessConstraints(func, lifetimes.var_sharing_groups, result);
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
