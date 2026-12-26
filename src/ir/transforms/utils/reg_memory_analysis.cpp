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

#include "pypto/ir/transforms/utils/reg_memory_analysis.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <list>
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

#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/vf_helpers.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "pypto/ir/verifier/reg_scope.h"

namespace pypto::ir {

using tile_view_semantics::TileLayoutSpec;

namespace {
[[nodiscard]] const Var* TileRoot(const ExprPtr& expr) {
  auto tile = As<TileType>(expr->GetType());
  return tile && tile->memref_ ? (*tile->memref_)->base_.get() : nullptr;
}
using Results = std::vector<VarPtr>;
using Body = ControlFlowBodyPtr;
template <typename Callback>
void ForEachTileYield(const Results& results, const Body& body, Callback visit) {
  for (size_t i = 0; i < std::min(results.size(), body->yield_values_.size()); ++i) {
    if (TileRoot(results[i])) visit(results[i], body->yield_values_[i]);
  }
}
[[nodiscard]] bool StaticShape(const TileType& tile) {
  auto fixed = [](const auto& dims) { return std::all_of(dims.begin(), dims.end(), IsA<ConstInt, Expr>); };
  return fixed(tile.shape_) && (!tile.tile_view_ || fixed(tile.tile_view_->valid_shape));
}
[[nodiscard]] bool StaticYieldGeometry(const TileType& tile) {
  const auto& view = tile.tile_view_;
  return StaticShape(tile) && (!tile.memref_ || As<ConstInt>((*tile.memref_)->byte_offset_)) &&
         (!view || !view->start_offset || As<ConstInt>(view->start_offset));
}
struct TileByteWindow {
  const Var* root;             // Null for borrowed FIFO storage.
  int64_t origin;              // Byte offset from root.
  int64_t physical_bytes;      // ApplyYields invalidates [origin, origin + physical_bytes).
  int64_t transferable_bytes;  // Capture can prove a linear copy only up to this byte count.
  int64_t valid_prefix;        // Borrowed sources supply these bytes. Backed sources use the ledger.
};
using Strides = std::vector<ExprPtr>;
[[nodiscard]] Strides DenseStrides(const TileType& tile) {
  Strides strides(tile.shape_.size());
  int64_t stride = 1;
  for (size_t i = strides.size(); i-- > 0;) {
    strides[i] = MakeIndexConst(stride, tile.shape_[i]->span_);
    auto extent = As<ConstInt>(tile.shape_[i]);
    if (stride < 0 || !extent || extent->value_ < 0 ||
        __builtin_mul_overflow(stride, extent->value_, &stride)) {
      stride = -1;
    }
  }
  return strides;
}

[[nodiscard]] bool HasPitch(const TileType& tile, const Strides& strides) {
  int64_t packed = 1;
  for (size_t i = strides.size(); i-- > 0;) {
    auto extent = As<ConstInt>(tile.shape_[i]), stride = As<ConstInt>(strides[i]);
    if (!extent || (extent->value_ > 1 && (!stride || stride->value_ != packed)) ||
        __builtin_mul_overflow(packed, extent->value_, &packed)) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] bool SameWindow(const MemRefPtr& a, const MemRefPtr& b) {
  if (!MemRef::SameAllocation(a, b) || a->size_ != b->size_) return false;
  auto x = As<ConstInt>(a->byte_offset_), y = As<ConstInt>(b->byte_offset_);
  return a->byte_offset_ == b->byte_offset_ || (x && y && x->value_ == y->value_);
}

[[nodiscard]] bool SameLayout(const TileType& a, const TileType& b) {
  const TileView defaults;
  const auto& lhs = a.tile_view_ ? *a.tile_view_ : defaults;
  const auto& rhs = b.tile_view_ ? *b.tile_view_ : defaults;
  return TileLayoutSpec::From(lhs).SameOrder(TileLayoutSpec::From(rhs)) && lhs.compact == rhs.compact;
}

// InitMemRef preserves slice addresses, but tile.slice leaves its element strides implicit.
class SliceGeometry {
 public:
  using StridePtr = std::shared_ptr<const Strides>;

  [[nodiscard]] StridePtr Find(const ExprPtr& expr) const {
    auto tile = As<TileType>(expr->GetType());
    if (tile && tile->tile_view_ && !tile->tile_view_->stride.empty()) {
      return StridePtr(tile, &tile->tile_view_->stride);
    }
    auto it = inferred_.find(AsVarLike(expr).get());
    return it == inferred_.end() ? nullptr : it->second;
  }

  void Alias(const VarPtr& dst, const ExprPtr& src) {
    if (!src) return;
    auto strides = Find(src);
    if (!strides) return;
    auto target = As<TileType>(dst->GetType()), source = As<TileType>(src->GetType());
    if (target && source && target->memref_ && source->memref_ && target->dtype_ == source->dtype_ &&
        strides->size() == target->shape_.size() && SameLayout(*target, *source) &&
        tile_view_semantics::ShapeExprListsEquivalent(target->shape_, source->shape_) &&
        SameWindow(*target->memref_, *source->memref_) && HasPitch(*source, *strides)) {
      inferred_.try_emplace(dst.get(), std::move(strides));
    }
  }

  void Slice(const VarPtr& dst, const CallPtr& call) {
    const auto& src = call->args_[0];
    auto parent = As<TileType>(src->GetType()), tile = As<TileType>(dst->GetType());
    auto requested = As<MakeTuple>(call->args_[1]);
    if (!requested || requested->elements_.size() != parent->shape_.size()) return;
    auto inherited = Find(src);
    if (!inherited && parent->tile_view_ &&
        (!TileLayoutSpec::From(*parent->tile_view_).IsND() ||
         parent->tile_view_->compact != CompactMode::null)) {
      return;
    }
    auto strides = inherited ? *inherited : DenseStrides(*parent);
    if (call->args_.size() == 5) {
      auto dropped = ParseSliceDropDims(call->args_[4], requested->elements_, "tile.slice");
      strides = ApplyDropDims(strides, dropped);
      // Rank reduction can prepend unit axes. Their stride never contributes to a byte address.
      if (strides.size() < tile->shape_.size()) {
        strides.insert(strides.begin(), tile->shape_.size() - strides.size(), MakeIndexConst(1));
      }
    }
    INTERNAL_CHECK_SPAN(strides.size() == tile->shape_.size(), dst->span_) << "Slice stride rank mismatch";
    if (inherited || HasPitch(*tile, strides)) {
      inferred_[dst.get()] = std::make_shared<Strides>(std::move(strides));
    }
  }

 private:
  std::unordered_map<const Var*, StridePtr> inferred_;
};

[[nodiscard]] std::optional<TileByteWindow> GetWindow(const ExprPtr& expr, const SliceGeometry& geometry,
                                                      bool physical_shape = false) {
  const auto& tile = *As<TileType>(expr->GetType());
  auto strides = geometry.Find(expr);
  const auto& view = tile.tile_view_;
  const auto rank = tile.shape_.size();
  const int64_t bytes = static_cast<int64_t>(tile.dtype_.GetByte());
  if (bytes <= 0 || (strides && strides->size() != rank) ||
      (view && !view->valid_shape.empty() && view->valid_shape.size() != rank)) {
    return std::nullopt;
  }
  int64_t origin = 0, start_bytes = 0;
  if (tile.memref_) {
    auto offset = As<ConstInt>((*tile.memref_)->byte_offset_);
    if (!offset || offset->value_ < 0) return std::nullopt;
    origin = offset->value_;
  }
  constexpr auto max = std::numeric_limits<int64_t>::max();
  if (view && view->start_offset) {
    auto start = As<ConstInt>(view->start_offset);
    if (!start || start->value_ < 0 || start->value_ > (max - origin) / bytes) return std::nullopt;
    start_bytes = start->value_ * bytes;
    origin += start_bytes;
  }

  // Grow the valid prefix only while the entire inner suffix is gap-free.
  // Still inspect outer extents: any zero valid dimension empties the prefix.
  const bool column = rank == 2 && As<ConstInt>(tile.shape_[1]) && As<ConstInt>(tile.shape_[1])->value_ == 1;
  bool linear_layout = true;
  if (view) {
    const auto layout = TileLayoutSpec::From(*view);
    linear_layout = (layout.IsND() || (column && layout.IsDN())) && view->compact == CompactMode::null;
  }
  bool dense = linear_layout;
  bool full = true;
  int64_t elements = 1, valid_prefix = (!dense && rank > 0) ? 0 : 1;
  int64_t last_element = 0;
  for (size_t i = rank; i-- > 0;) {
    auto dim = As<ConstInt>(tile.shape_[i]);
    auto valid =
        !physical_shape && view && !view->valid_shape.empty() ? As<ConstInt>(view->valid_shape[i]) : dim;
    if (!dim || !valid || valid->value_ < 0 || dim->value_ < valid->value_ ||
        (dim->value_ && elements > (max - origin) / bytes / dim->value_)) {
      return std::nullopt;
    }
    full &= valid->value_ == dim->value_;
    if (strides && dim->value_ > 1) {
      auto stride = As<ConstInt>((*strides)[i]);
      if (!stride || stride->value_ < 0 || stride->value_ > (max - last_element) / (dim->value_ - 1)) {
        return std::nullopt;
      }
      last_element += (dim->value_ - 1) * stride->value_;
      dense &= stride->value_ == elements;
    }
    if (valid->value_ == 0) {
      valid_prefix = 0;
    } else if (dense && valid_prefix == elements) {
      valid_prefix *= valid->value_;
    }
    elements *= dim->value_;
  }
  if (elements > (max - origin) / bytes) return std::nullopt;
  int64_t physical = elements * bytes;
  // An NZ panel is a dense run of 32-byte rows. Carry physical offsets
  // through yields, but initialize only the payload of each padded panel.
  if (view && full && rank == 2 && !strides && start_bytes == 0 && elements > 0 &&
      TileLayoutSpec::From(*view) == TileLayoutSpec::NZ() &&
      (view->compact == CompactMode::null || view->compact == CompactMode::row_plus_one)) {
    const auto rows = As<ConstInt>(tile.shape_[0])->value_;
    const auto cols = As<ConstInt>(tile.shape_[1])->value_;
    if (rows % 16 == 0 && cols * bytes % 32 == 0) {
      const bool padded = view->compact == CompactMode::row_plus_one;
      if (padded && __builtin_add_overflow(physical, cols * bytes, &physical)) return std::nullopt;
      if (physical > max - origin) return std::nullopt;
      return TileByteWindow{tile.memref_ ? (*tile.memref_)->base_.get() : nullptr, origin, physical, physical,
                            padded ? rows * 32 : physical};
    }
  }
  if (!dense && elements > 0) {
    if (last_element >= (max - origin) / bytes) return std::nullopt;
    physical = std::max(physical, (last_element + 1) * bytes);
  }
  if (tile.memref_ && elements > 0 && !linear_layout) {
    const auto size = (*tile.memref_)->size_;
    if (size > static_cast<uint64_t>(max - origin + start_bytes)) return std::nullopt;
    physical = std::max(physical, static_cast<int64_t>(size) - start_bytes);
  }
  const auto prefix = std::min(valid_prefix * bytes, physical);
  return TileByteWindow{tile.memref_ ? (*tile.memref_)->base_.get() : nullptr, origin, physical,
                        dense ? physical : prefix, prefix};
}

[[nodiscard]] std::optional<uint64_t> TripCount(const LoopStmtPtr& loop) {
  if (auto for_stmt = As<ForStmt>(loop)) {
    auto start = As<ConstInt>(for_stmt->start_), stop = As<ConstInt>(for_stmt->stop_);
    auto step = As<ConstInt>(for_stmt->step_);
    if (!start || !stop || !step || !step->value_) return std::nullopt;
    const bool up = step->value_ > 0;
    if (up ? start->value_ >= stop->value_ : start->value_ <= stop->value_) return 0;
    const auto first = static_cast<uint64_t>(start->value_), last = static_cast<uint64_t>(stop->value_);
    const auto stride = static_cast<uint64_t>(step->value_);
    return 1 + ((up ? last - first : first - last) - 1) / (up ? stride : 0 - stride);
  }
  if (auto while_stmt = As<WhileStmt>(loop)) {
    auto cond = As<ConstBool>(while_stmt->condition_);
    if (cond && !cond->value_) return 0;
  }
  return std::nullopt;
}
[[nodiscard]] std::array<Body, 2> ReachableArms(const IfStmtPtr& stmt) {
  auto other = stmt->HasElse() ? stmt->else_body_ : nullptr;
  auto cond = As<ConstBool>(stmt->condition_);
  if (cond) return {cond->value_ ? stmt->then_body_ : other, nullptr};
  return {stmt->then_body_, other};
}
class RegMemoryVisitor : public IRVisitor {
 protected:
  void VisitInitializers(const std::vector<IterArgPtr>& args) {
    for (const auto& arg : args) VisitExpr(arg->initValue_);  // Evaluate carries only at loop entry.
  }
  void VisitExpr_(const IterArgPtr& arg) override { VisitVarLike_(arg); }
};
template <typename Map, typename Merge>
void MergeRoots(Map& parent, Map& child, Merge collision) {
  const bool swapped = parent.size() < child.size();
  if (swapped) parent.swap(child);
  for (auto& [root, value] : child) {
    auto [it, fresh] = parent.try_emplace(root, std::move(value));
    if (!fresh) collision(root, it->second, value, swapped);
  }
}
class RegisterRoots : public RegMemoryVisitor {
 public:
  SliceGeometry geometry;
  ProgramPtr program;
  std::set<const Var*> roots, dynamic_roots;  // Propagate follows yields backward from the accessed roots.
  std::map<const Call*, RegMemoryEffect> accesses;
  std::map<const Call*, RegScopeStmtPtr> bound_regions;
  std::map<const ControlFlowBody*, size_t> body_sizes;
  void Propagate() {
    std::list<const Var*> work(roots.begin(), roots.end());
    for (const Var* root : work) {
      auto it = sources_.find(root);
      if (it == sources_.end()) continue;
      for (const Var* source : it->second) {
        if (roots.insert(source).second) work.push_back(source);
      }
    }
    for (auto root : dynamic_roots) {
      if (!sources_.count(root)) roots.erase(root);  // A managed phi can still lose its proof.
    }
  }

 private:
  std::map<const Var*, std::vector<const Var*>> sources_;
  size_t nodes_ = 0;
  void RecordYields(const Results& results, const Body& body) {
    ForEachTileYield(results, body, [&](const VarPtr& dst, const ExprPtr& src) {
      ++nodes_;
      geometry.Alias(dst, src);
      auto& inputs = sources_[TileRoot(dst)];
      if (auto root = TileRoot(src)) inputs.push_back(root);
    });
  }
  void VisitStmt_(const AssignStmtPtr& stmt) override {
    IRVisitor::VisitStmt_(stmt);
    auto call = As<Call>(stmt->value_);
    if (call && IsOp(call, "tile.slice")) return geometry.Slice(stmt->var_, call);
    geometry.Alias(stmt->var_, op_predicates::GetBufferAliasSource(stmt->value_));
  }
  void VisitStmt_(const IfStmtPtr& stmt) override {
    VisitExpr(stmt->condition_);
    for (const auto& body : ReachableArms(stmt)) {
      if (!body) continue;
      const auto start = nodes_;
      VisitControlFlowBody(body);
      RecordYields(stmt->return_vars_, body);
      body_sizes[body.get()] = nodes_ - start;
    }
  }
  void VisitLoopStmt_(const LoopStmtPtr& stmt) override {
    VisitInitializers(stmt->iter_args_);
    for (size_t i = 0; i < stmt->iter_args_.size(); ++i) {
      const auto& arg = stmt->iter_args_[i];
      geometry.Alias(arg, arg->initValue_);
      if (i < stmt->return_vars_.size()) geometry.Alias(stmt->return_vars_[i], arg);
    }
    if (TripCount(stmt) == 0) return;
    IRVisitor::VisitLoopStmt_(stmt);
    RecordYields(stmt->return_vars_, stmt->body_);
  }
  void VisitExpr_(const CallPtr& call) override {
    ++nodes_;
    if (auto helper = ResolveVFCall(call, program)) {
      auto& region = bound_regions[call.get()];
      if (!region) {
        region = BindVFRegion(helper, call);
        // Distinct VF parameters can be views of the same caller allocation.
        // Check before traversing memory effects, even for initialized Tiles.
        CheckBoundSqueezeStreams(region);
      }
      return VisitStmt(region);
    }
    if (IsRegMemoryAccess(call)) {
      const auto& effect = accesses.try_emplace(call.get(), GetRegMemoryEffect(call)).first->second;
      if (effect.root) {
        roots.insert(effect.root.get());
        const bool dynamic_write = effect.access != ArgEffect::Read && (!effect.begin || !effect.end);
        const auto tile = As<TileType>(effect.target->GetType());
        // A dynamic NZ store proves no particular row was written. Keep
        // checking static reads even when the panel offset is symbolic.
        const bool nz = tile->tile_view_ && TileLayoutSpec::From(*tile->tile_view_).IsNZ();
        if ((dynamic_write && !nz) || !StaticShape(*tile)) dynamic_roots.insert(effect.root.get());
      }
    }
    IRVisitor::VisitExpr_(call);
  }
};
struct Run {
  int64_t begin, end;
  size_t stamp;  // Copies retain the source stamp. Joins take the older write.
  [[nodiscard]] bool operator==(const Run& rhs) const {
    return begin == rhs.begin && end == rhs.end && stamp == rhs.stamp;
  }
};
using Proof = std::vector<Run>;
constexpr int64_t kByteLimit = std::numeric_limits<int64_t>::max();
void Append(Proof& proof, int64_t begin, int64_t end, size_t stamp, bool coalesce = false) {
  if (begin >= end) return;
  if (!proof.empty() && proof.back().end == begin && (coalesce || proof.back().stamp == stamp)) {
    proof.back().stamp = std::min(proof.back().stamp, stamp);
    proof.back().end = end;
  } else {
    proof.push_back({begin, end, stamp});
  }
}
[[nodiscard]] Proof Intersection(const Proof& lhs, const Proof& rhs, bool keep_left_stamp = false) {
  Proof result;
  size_t i = 0, j = 0;
  while (i < lhs.size() && j < rhs.size()) {
    const auto end = std::min(lhs[i].end, rhs[j].end);
    Append(result, std::max(lhs[i].begin, rhs[j].begin), end,
           keep_left_stamp ? lhs[i].stamp : std::min(lhs[i].stamp, rhs[j].stamp));
    if (lhs[i].end == end) ++i;
    if (rhs[j].end == end) ++j;
  }
  return result;
}
// Remove gaps only from proofs older than the cutoff, preserving later writes.
[[nodiscard]] Proof Subtract(const Proof& state, const Proof& gaps,
                             size_t cutoff = std::numeric_limits<size_t>::max()) {
  Proof result;
  size_t i = 0;
  for (const auto& run : state) {
    int64_t cursor = run.begin;
    if (run.stamp < cutoff) {
      while (i < gaps.size() && gaps[i].end <= cursor) ++i;
      for (size_t j = i; j < gaps.size() && gaps[j].begin < run.end; ++j) {
        Append(result, cursor, std::min(run.end, gaps[j].begin), run.stamp);
        cursor = std::max(cursor, gaps[j].end);
      }
    }
    Append(result, cursor, run.end, run.stamp);
  }
  return result;
}

template <typename Container, typename Predicate>
[[nodiscard]] Container Select(const Container& source, Predicate keep) {
  Container result;
  std::copy_if(source.begin(), source.end(), std::inserter(result, result.end()), keep);
  return result;
}
struct RectKey {
  int64_t origin, pitch, width;  // The first width bytes of each pitched row are initialized.
  [[nodiscard]] auto Fields() const { return std::tie(origin, pitch, width); }
  [[nodiscard]] bool operator<(const RectKey& rhs) const { return Fields() < rhs.Fields(); }
  [[nodiscard]] bool operator==(const RectKey& rhs) const { return Fields() == rhs.Fields(); }
  [[nodiscard]] int64_t End(int64_t rows) const { return origin + (rows - 1) * pitch + width; }
};
struct RowProof {
  int64_t rows;
  size_t stamp;
  [[nodiscard]] bool operator==(const RowProof& rhs) const { return rows == rhs.rows && stamp == rhs.stamp; }
};
using Rectangles = std::map<RectKey, RowProof>;
struct RootState {
  Proof runs;
  Rectangles rects;
  [[nodiscard]] bool operator==(const RootState& rhs) const { return runs == rhs.runs && rects == rhs.rects; }
};
[[nodiscard]] std::optional<std::pair<RectKey, int64_t>> GetRectangle(const TileType& tile,
                                                                      const TileByteWindow& window) {
  auto& view = tile.tile_view_;
  if (tile.shape_.size() != 2 || !view) return std::nullopt;
  if (!window.valid_prefix || window.transferable_bytes != window.physical_bytes) return std::nullopt;
  if (view->compact == CompactMode::row_plus_one) {
    const auto pitch = window.valid_prefix + 32;
    return std::pair{RectKey{window.origin, pitch, window.valid_prefix}, window.physical_bytes / pitch};
  }
  if (view->valid_shape.empty()) return std::nullopt;
  const auto pitch = As<ConstInt>(tile.shape_[1])->value_ * static_cast<int64_t>(tile.dtype_.GetByte());
  if (window.valid_prefix >= pitch) return std::nullopt;
  return std::pair{RectKey{window.origin, pitch, window.valid_prefix},
                   As<ConstInt>(view->valid_shape[0])->value_};
}
void AddRectangle(Rectangles& rects, RectKey key, RowProof proof) {
  constexpr size_t kMaxRectanglesPerRoot = 16;
  if (rects.size() >= kMaxRectanglesPerRoot && !rects.count(key)) return;
  auto& kept = rects[key];
  if (proof.rows > kept.rows || (proof.rows == kept.rows && proof.stamp > kept.stamp)) kept = proof;
}
[[nodiscard]] std::optional<size_t> RectangleStamp(const RootState& state, const RectKey& key, int64_t rows) {
  std::optional<size_t> stamp;
  auto rect = state.rects.find(key);
  if (rect != state.rects.end() && rect->second.rows >= rows) stamp = rect->second.stamp;
  for (const auto& run : state.runs) {
    if (run.begin > key.origin) break;
    if (run.end >= key.End(rows)) stamp = std::max(stamp.value_or(0), run.stamp);
  }
  return stamp;
}

[[nodiscard]] RootState Intersection(const RootState& lhs, const RootState& rhs) {
  RootState joined{Intersection(lhs.runs, rhs.runs), {}};
  // Matching rectangles share their shorter height. A dense arm can prove the full height.
  auto include = [&](const RootState& arm, const RootState& other) {
    for (const auto& [key, proof] : arm.rects) {
      auto rows = proof.rows;
      auto stamp = RectangleStamp(other, key, rows);
      if (!stamp) {
        auto it = other.rects.find(key);
        if (it == other.rects.end()) continue;
        rows = std::min(rows, it->second.rows);
        stamp = it->second.stamp;
      }
      AddRectangle(joined.rects, key, {rows, std::min(proof.stamp, *stamp)});
    }
  };
  include(lhs, rhs);
  include(rhs, lhs);
  return joined;
}
struct LoopCopy {
  const Var* dst;
  int64_t src_begin, src_end, dst_begin;
  size_t stamp, backedge_frame;
  static constexpr unsigned kMaxExactEdgeFires = 4;
  unsigned fires = 0;
  [[nodiscard]] Proof TranslateLoss(const Proof& wave) {
    const Proof source{{src_begin, src_end, 0}};
    auto gaps = ++fires > kMaxExactEdgeFires ? source : Intersection(wave, source);
    for (auto& gap : gaps) {
      gap.begin = dst_begin + (gap.begin - src_begin);
      gap.end = dst_begin + (gap.end - src_begin);
    }
    return gaps;
  }
};
// Reads and copy edges share a fixed-depth byte index. Whole-subtree minima bound read queries
// to two boundary paths. Each overlapping copy gets four exact waves and one widened wave.
struct RangeIndex {
  using Tree = std::unique_ptr<RangeIndex>;
  using Edge = std::shared_ptr<LoopCopy>;
  struct Read {
    size_t stamp = std::numeric_limits<size_t>::max();
    const Span* span = nullptr;
    void Include(Read other) {
      if (other.stamp < stamp) *this = other;
    }
  };
  Read whole, minimum;
  std::list<Edge> edges;
  bool has_edges = false;
  Tree left, right;
  static void Add(Tree& tree, int64_t begin, int64_t end, Read read, const Edge& edge, int64_t lo = 0,
                  int64_t hi = kByteLimit) {
    if (begin >= hi || end <= lo) return;
    if (!tree) tree = std::make_unique<RangeIndex>();
    tree->minimum.Include(read);
    tree->has_edges |= edge != nullptr;
    if (begin <= lo && hi <= end) {
      tree->whole.Include(read);
      if (edge) tree->edges.push_back(edge);
      return;
    }
    const auto mid = lo + (hi - lo) / 2;
    Add(tree->left, begin, end, read, edge, lo, mid);
    Add(tree->right, begin, end, read, edge, mid, hi);
  }
  static void Collect(const Tree& tree, const Run& gap, size_t start, std::set<Edge>& hits, int64_t lo = 0,
                      int64_t hi = kByteLimit) {
    if (!tree || gap.begin >= hi || gap.end <= lo) return;
    if (!tree->has_edges && tree->minimum.stamp >= start) return;
    const auto read = gap.begin <= lo && hi <= gap.end ? tree->minimum : tree->whole;
    CHECK_SPAN(read.stamp >= start, *read.span) << "reg.load reads an uninitialized interval";
    tree->edges.remove_if([&](const Edge& edge) {
      if (edge->fires > LoopCopy::kMaxExactEdgeFires || edge->stamp >= start) return true;
      hits.insert(edge);
      return false;
    });
    const auto mid = lo + (hi - lo) / 2;
    Collect(tree->left, gap, start, hits, lo, mid);
    Collect(tree->right, gap, start, hits, mid, hi);
    tree->has_edges = !tree->edges.empty() || (tree->left && tree->left->has_edges) ||
                      (tree->right && tree->right->has_edges);
  }
  static void Merge(Tree& dst, Tree src) {
    if (!dst) {
      dst = std::move(src);
    } else if (src) {
      dst->whole.Include(src->whole);
      dst->minimum.Include(src->minimum);
      dst->has_edges |= src->has_edges;
      dst->edges.splice(dst->edges.end(), src->edges);
      Merge(dst->left, std::move(src->left));
      Merge(dst->right, std::move(src->right));
    }
  }
};
// Index the union of queued and propagated losses. A new interval visits only
// ranges it absorbs, so disjoint copies never rescan a fragmented destination.
struct RootLoss {
  std::map<int64_t, int64_t> seen;
  Proof pending;

  void Add(int64_t begin, int64_t end) {
    auto it = seen.upper_bound(begin);
    if (it != seen.begin() && std::prev(it)->second >= begin) --it;
    if (it != seen.end() && it->first <= begin && end <= it->second) return;
    auto cursor = begin;
    while (it != seen.end() && it->first <= end) {
      Append(pending, cursor, std::min(end, it->first), 0);
      cursor = std::max(cursor, it->second);
      begin = std::min(begin, it->first);
      it = seen.erase(it);
    }
    Append(pending, cursor, end, 0);
    seen.emplace_hint(it, begin, std::max(end, cursor));
  }

  // Cap each wave so even a wide fan-out does bounded work per firing.
  [[nodiscard]] Proof Take(size_t limit) {
    const auto first = pending.end() - static_cast<std::ptrdiff_t>(std::min(limit, pending.size()));
    Proof wave(first, pending.end());
    pending.erase(first, pending.end());
    std::sort(wave.begin(), wave.end(), [](const Run& a, const Run& b) { return a.begin < b.begin; });
    return wave;
  }
};

class InitializationChecker : public RegMemoryVisitor {
 public:
  explicit InitializationChecker(const RegisterRoots& collector) : collector_(collector) {
    for (auto root : collector_.dynamic_roots) {
      InitializeRoot(root);
    }
  }
  void InitializeRoot(const Var* root) {
    if (collector_.roots.count(root)) initialized_[root].runs = {{0, kByteLimit, 0}};
  }
  void Initialize(const ExprPtr& expr) {
    if (!collector_.roots.count(TileRoot(expr))) return;
    auto window = GetWindow(expr, collector_.geometry);
    if (!window) return;
    Write(window->root, window->origin, window->origin + window->valid_prefix);
    if (auto rect = GetRectangle(*As<TileType>(expr->GetType()), *window)) {
      const auto& [key, rows] = *rect;
      auto next = initialized_[window->root];
      AddRectangle(next.rects, key, {rows, clock_});
      Set(window->root, std::move(next));
      for (int64_t row = 1; row < std::min(rows, kMaxTrackedRegStrideBlocks); ++row) {
        const auto start = key.origin + row * key.pitch;
        Write(window->root, start, start + key.width);
      }
    }
  }

 private:
  void VisitStmt_(const AssignStmtPtr& stmt) override {
    IRVisitor::VisitStmt_(stmt);
    auto call = As<Call>(stmt->value_);
    if (!call || collector_.bound_regions.count(call.get())) return;
    if (IsOp(call, "reg.full_mask")) {
      masks_[stmt->var_.get()] = As<RegType>(stmt->var_->GetType())->GetShape();
    } else if (IsOp(call, "reg.active_mask")) {
      if (auto n = As<ConstInt>(call->args_[0])) masks_[stmt->var_.get()] = n->value_;
    } else if (!collector_.accesses.count(call.get()) && !IsOp(call, "tile.create") &&
               !op_predicates::IsMxScaleGather(call) &&
               !op_predicates::IsBufferAliasingViewOp(call->op_->name_)) {
      Initialize(stmt->var_);
    }
  }
  void VisitExpr_(const CallPtr& call) override {
    if (IsOp(call, "tile.mark_remote_written")) return Initialize(call->args_[0]);
    auto bound = collector_.bound_regions.find(call.get());
    if (bound != collector_.bound_regions.end()) return VisitStmt(bound->second);
    auto access = collector_.accesses.find(call.get());
    if (access != collector_.accesses.end()) CheckAccess(call, access->second);
    IRVisitor::VisitExpr_(call);
  }
  void CheckAccess(const CallPtr& call, const RegMemoryEffect& effect) {
    const auto* root = effect.root.get();
    if (!collector_.roots.count(root)) return;
    const auto tile = As<TileType>(effect.target->GetType());
    const bool read = effect.access == ArgEffect::Read;
    if (!effect.begin || !effect.end ||
        (collector_.dynamic_roots.count(root) && !StaticYieldGeometry(*tile))) {
      if (!read && collector_.dynamic_roots.count(root)) Write(root, 0, kByteLimit);
      return;
    }
    const auto bytes = static_cast<int64_t>(tile->dtype_.GetByte());
    INTERNAL_CHECK_SPAN(bytes > 0, call->span_) << "Register element must occupy at least one byte";
    CHECK_SPAN(*effect.end <= kByteLimit / bytes, call->span_) << "Register byte interval overflows";
    const auto begin = *effect.begin * bytes;
    const int64_t stride = GetKwargOr<int>(call->kwargs_, "block_stride", 1);
    if (read) return CheckRead(root, begin, *effect.end * bytes, stride, call->span_);
    // An unmasked contiguous write initializes exactly its effect, including
    // the single word written by SPRSTS, which has no source vector.
    if (!effect.mask && stride == 1) return Write(root, begin, *effect.end * bytes);
    const auto active = effect.mask ? masks_[AsVarLike(effect.mask).get()]
                                    : As<RegType>(call->args_[2]->GetType())->GetShape();
    if (stride == 1) return Write(root, begin, begin + active * bytes);
    const int64_t block = 32 / bytes, tracked = std::min(active, kMaxTrackedRegStrideBlocks * block);
    for (int64_t lane = 0; lane < tracked; lane += block) {
      const auto start = begin + (lane / block) * stride * 32;
      Write(root, start, start + std::min<int64_t>(block, active - lane) * bytes);
    }
  }
  void VisitStmt_(const IfStmtPtr& stmt) override {
    VisitExpr(stmt->condition_);
    auto [first, second] = ReachableArms(stmt);
    if (!first) return;
    if (As<ConstBool>(stmt->condition_)) {
      VisitControlFlowBody(first);
      return TransferYields(stmt->return_vars_, first);
    }
    const auto& sizes = collector_.body_sizes;  // Each node is in at most log N smaller arms.
    if (second && sizes.at(first.get()) > sizes.at(second.get())) first.swap(second);
    auto parent = std::exchange(delta_, Delta{});
    VisitControlFlowBody(first);
    if (!second) {
      DiscardGains();
    } else {
      auto first_values = YieldCopies(stmt->return_vars_, first);
      auto first_state = std::exchange(delta_, Delta{}).before;
      for (auto& [root, state] : first_state) std::swap(state, initialized_[root]);
      VisitControlFlowBody(second);
      auto second_values = YieldCopies(stmt->return_vars_, second);
      DiscardGains(&first_state);
      for (const auto& [root, state] : first_state) Set(root, Intersection(state, initialized_[root]));
      ApplyYields(first_values, &second_values);
    }
    FinishDelta(std::move(parent));
  }
  static constexpr size_t kMaxTrackedIntervalsPerRoot = 256;
  using States = std::unordered_map<const Var*, RootState>;
  using Roots = std::unordered_set<const Var*>;
  const RegisterRoots& collector_;
  States initialized_;
  std::map<const Var*, int64_t> masks_;
  struct Delta {
    States before;
    Roots gains;  // Only gains need intersecting with an implicit unchanged arm.
  } delta_;
  struct LoopRoot {
    explicit LoopRoot(RootState state) : entry(std::move(state)) {}
    RootState entry;
    RangeIndex::Tree index;
  };
  using Waves = std::vector<std::pair<const Var*, Proof>>;
  struct LoopFrame {
    size_t start;
    std::unordered_map<const Var*, LoopRoot> roots;
    Roots dirty;
    Waves deferred;
  };
  std::vector<LoopFrame> loops_;
  size_t clock_ = 0;
  LoopRoot& Touch(const Var* root) {
    auto& frame = loops_.back();
    frame.dirty.insert(root);
    return frame.roots.try_emplace(root, initialized_[root]).first->second;
  }
  static RootState Bounded(RootState next) {
    if (next.runs.size() <= kMaxTrackedIntervalsPerRoot) return next;
    Proof packed;  // Coalesce adjacent writes at the older stamp before truncating disjoint intervals.
    for (const auto& run : next.runs) Append(packed, run.begin, run.end, run.stamp, true);
    packed.resize(std::min(packed.size(), kMaxTrackedIntervalsPerRoot));
    next.runs.swap(packed);
    return next;
  }
  void Set(const Var* root, RootState next) {
    next = Bounded(std::move(next));
    auto& state = initialized_[root];
    if (next == state) return;
    if (!loops_.empty()) Touch(root);
    delta_.before.try_emplace(root, state);
    if (!(Intersection(state, next) == next)) delta_.gains.insert(root);
    state = std::move(next);
  }
  void DiscardGains(const States* other = nullptr) {
    delta_.gains = Select(delta_.gains, [&](const Var* root) {
      if (other && other->count(root)) return true;
      initialized_[root] = Bounded(Intersection(initialized_[root], delta_.before.at(root)));
      return false;
    });
  }
  void FinishDelta(Delta parent) {
    MergeRoots(delta_.before, parent.before, [](const Var*, RootState& dst, RootState& src, bool swapped) {
      if (!swapped) dst = std::move(src);  // Keep the earliest snapshot.
    });
    if (parent.gains.size() > delta_.gains.size()) parent.gains.swap(delta_.gains);
    delta_.gains.merge(parent.gains);
  }
  void Replace(const Var* root, int64_t begin, int64_t end, const RootState* relative) {
    if (begin >= end) return;
    const auto& state = initialized_[root];
    RootState next;
    for (const auto& r : state.runs) Append(next.runs, r.begin, std::min(begin, r.end), r.stamp);
    if (relative) {
      for (const auto& r : relative->runs) Append(next.runs, begin + r.begin, begin + r.end, r.stamp);
      next.rects = Select(state.rects, [&](const auto& rect) {
        return rect.first.origin >= end || rect.first.End(rect.second.rows) <= begin;
      });
      for (const auto& [key, proof] : relative->rects) {
        AddRectangle(next.rects, {begin + key.origin, key.pitch, key.width}, proof);
      }
    } else {
      Append(next.runs, begin, end, clock_);
      next.rects = state.rects;
    }
    for (const auto& r : state.runs) Append(next.runs, std::max(end, r.begin), r.end, r.stamp);
    Set(root, std::move(next));
  }
  void Write(const Var* root, int64_t begin, int64_t end) { Replace(root, begin, end, nullptr); }
  // Prefer a later direct write for its own bytes. A whole-row stride stays in the same column.
  [[nodiscard]] Run Cover(const RootState& state, int64_t begin, int64_t step) const {
    std::pair<size_t, int64_t> best{0, begin};
    auto include = [&](size_t stamp, int64_t end) {
      best = std::max(best, {loops_.empty() ? 0 : stamp, end});
    };
    for (const auto& [key, proof] : state.rects) {
      if (begin < key.origin || begin >= key.End(proof.rows)) continue;
      const auto width = key.width - (begin - key.origin) % key.pitch;
      if (width <= 0) continue;
      const bool periodic = step && step % key.pitch == 0 && width >= 32;
      include(proof.stamp, periodic ? key.End(proof.rows) : begin + width);
    }
    for (const auto& r : state.runs) {
      if (r.begin <= begin && begin < r.end) include(r.stamp, r.end);
      if (r.begin > begin && !loops_.empty() && r.stamp > best.first) {
        best.second = std::min(best.second, r.begin);
        break;
      }
    }
    return {begin, best.second, best.first};
  }
  void CheckRead(const Var* root, int64_t begin, int64_t end, int64_t stride, const Span& span) {
    const int64_t step = stride == 1 ? 0 : stride * 32;
    const auto limit = step ? kMaxTrackedRegStrideBlocks : 2 * kMaxTrackedRegStrideBlocks;
    for (int64_t i = 0; begin < end && i < limit; ++i) {
      const auto proof = Cover(initialized_[root], begin, step);
      auto right = std::min(end, proof.end);
      if (right == begin) break;
      if (step && right - begin < 32) {
        CheckRead(root, begin, begin + 32, 1, span);  // Adjacent writes can prove parts of one block.
        right = begin + 32;
      } else {
        const auto blocks = step ? 1 + (right - begin - 32) / step : 1;
        if (step) right = begin + (blocks - 1) * step + 32;
        if (!loops_.empty() && proof.stamp < loops_.back().start) {
          auto& index = Touch(root).index;
          if (!step || blocks > kMaxTrackedRegStrideBlocks) {
            RangeIndex::Add(index, begin, right, {proof.stamp, &span}, nullptr);
          } else {
            for (int64_t j = 0; j < blocks; ++j) {
              const auto block = begin + j * step;
              RangeIndex::Add(index, block, block + 32, {proof.stamp, &span}, nullptr);
            }
          }
        }
      }
      begin = right == end || !step ? right : right + (step - 32);
    }
    CHECK_SPAN(begin == end, span) << "reg.load reads an uninitialized interval";
  }
  struct YieldCopy {
    TileByteWindow dst;
    std::optional<TileByteWindow> source;
    bool identity = false;
    RootState state;
  };
  [[nodiscard]] YieldCopy Capture(const VarPtr& result, const ExprPtr& value) {
    const bool dynamic = !StaticYieldGeometry(*As<TileType>(result->GetType()));
    auto dst = GetWindow(result, collector_.geometry, dynamic);
    if (!dst) return {{TileRoot(result), 0, kByteLimit, 0, 0}, std::nullopt, false, {}};
    YieldCopy copy{*dst, std::nullopt, false, {}};
    const auto tile = As<TileType>(value->GetType());
    if (!tile) return copy;
    const auto* base = TileRoot(value);
    const bool trusted = dynamic || !StaticYieldGeometry(*tile) ||
                         (collector_.dynamic_roots.count(base) && !collector_.roots.count(base));
    auto src = GetWindow(value, collector_.geometry);
    if (trusted || !src || !base) {
      const int64_t prefix = src ? std::min(dst->transferable_bytes, src->valid_prefix) : 0;
      Append(copy.state.runs, 0, trusted ? dst->physical_bytes : prefix, clock_);
      return copy;
    }
    const auto extent = std::min(dst->transferable_bytes, src->transferable_bytes);
    copy.identity = base == dst->root && src->origin == dst->origin &&
                    src->physical_bytes == dst->physical_bytes &&
                    src->transferable_bytes == dst->transferable_bytes;
    if (!copy.identity) copy.source = src;
    for (const auto& r : initialized_[base].runs) {
      Append(copy.state.runs, std::max<int64_t>(0, r.begin - src->origin),
             std::min(extent, r.end - src->origin), r.stamp);
    }
    for (const auto& [key, proof] : initialized_[base].rects) {
      const auto offset = key.origin - src->origin;
      const auto first = offset < 0 ? 1 + (-offset - 1) / key.pitch : 0;
      if (first >= proof.rows) continue;
      const auto origin = offset + first * key.pitch;
      if (extent - origin < key.width) continue;
      const auto rows = std::min(proof.rows - first, 1 + (extent - origin - key.width) / key.pitch);
      AddRectangle(copy.state.rects, {origin, key.pitch, key.width}, {rows, proof.stamp});
    }
    return copy;
  }
  using Copies = std::vector<YieldCopy>;
  [[nodiscard]] Copies YieldCopies(const Results& results, const Body& body) {
    Copies copies;
    ForEachTileYield(results, body, [&](const VarPtr& dst, const ExprPtr& src) {
      if (collector_.roots.count(TileRoot(dst))) copies.push_back(Capture(dst, src));
    });
    return copies;
  }
  void RecordCopy(const YieldCopy& copy, const RootState& joined, size_t backedge_frame) {
    if (loops_.empty() || !copy.source) return;
    const auto& src = *copy.source;
    const auto& arm = copy.state;
    auto exposed = Select(Intersection(arm.runs, joined.runs, /*keep_left_stamp=*/true),
                          [&](const Run& run) { return run.stamp < loops_.back().start; });
    constexpr size_t kMaxCopyRuns = 8;
    if (exposed.size() > kMaxCopyRuns) {
      size_t oldest = exposed.front().stamp;
      for (const auto& run : exposed) oldest = std::min(oldest, run.stamp);
      exposed = {{exposed.front().begin, exposed.back().end, oldest}};
    }
    // A symbolic rectangle contributes one edge over its physical envelope.
    for (const auto& [key, rows] : joined.rects) {
      auto stamp = RectangleStamp(arm, key, rows.rows).value_or(0);
      if (stamp < loops_.back().start) exposed.push_back({key.origin, key.End(rows.rows), stamp});
    }
    for (const auto& run : exposed) {
      auto edge =
          std::make_shared<LoopCopy>(LoopCopy{copy.dst.root, src.origin + run.begin, src.origin + run.end,
                                              copy.dst.origin + run.begin, run.stamp, backedge_frame});
      RangeIndex::Add(Touch(src.root).index, edge->src_begin, edge->src_end, {}, edge);
    }
  }
  void ApplyYields(const Copies& first, const Copies* second = nullptr, size_t backedge_frame = 0) {
    for (size_t i = 0; i < first.size(); ++i) {
      const auto& arm = first[i];
      const auto& other = second ? second->at(i) : arm;
      if (arm.identity && other.identity) continue;
      const auto joined = second ? Intersection(arm.state, other.state) : arm.state;
      RecordCopy(arm, joined, backedge_frame);
      if (second) RecordCopy(other, joined, backedge_frame);
      Replace(arm.dst.root, arm.dst.origin, arm.dst.origin + arm.dst.physical_bytes, &joined);
    }
  }
  void TransferYields(const Results& vars, const Body& body, size_t backedge_frame = 0) {
    ApplyYields(YieldCopies(vars, body), nullptr, backedge_frame);
  }
  static void MergeLoop(LoopFrame& parent, LoopFrame child) {
    MergeRoots(parent.roots, child.roots, [&](const Var* root, LoopRoot& dst, LoopRoot& info, bool swapped) {
      parent.dirty.insert(root);  // Recheck shared roots against the earlier snapshot.
      if (swapped) dst.entry = std::move(info.entry);
      RangeIndex::Merge(dst.index, std::move(info.index));
    });
  }
  // A layer represents losses visible at entry to one trip. Body copies propagate immediately.
  // Loop yields always affect the exit, but can expose another read only if another trip executes.
  void CheckBackedge(std::optional<uint64_t> trips) {
    auto& frame = loops_.back();
    std::map<const Var*, RootLoss> losses;
    std::vector<const Var*> work;
    Waves yields;
    auto* parent = loops_.size() > 1 ? &loops_[loops_.size() - 2] : nullptr;
    auto enqueue = [&](const Var* root, const Proof& gaps) {
      auto& loss = losses[root];
      const bool queued = !loss.pending.empty();
      for (const auto& gap : gaps) loss.Add(gap.begin, gap.end);
      if (!queued && !loss.pending.empty()) work.push_back(root);
    };
    for (auto root : frame.dirty) {
      const auto& entry = frame.roots.at(root).entry;
      const auto& exit = initialized_[root];
      enqueue(root, Subtract(entry.runs, exit.runs));
      for (const auto& [key, proof] : entry.rects) {
        if (!RectangleStamp(exit, key, proof.rows)) enqueue(root, {{key.origin, key.End(proof.rows), 0}});
      }
    }
    bool widened = !frame.deferred.empty();
    for (const auto& [dst, gaps] : frame.deferred) enqueue(dst, gaps);
    uint64_t trip = 2;
    while (!work.empty()) {
      const auto* root = work.back();
      auto& loss = losses.at(root);
      const auto wave = loss.Take(kMaxTrackedIntervalsPerRoot);
      if (loss.pending.empty()) work.pop_back();
      std::set<RangeIndex::Edge> hits;
      for (const auto& gap : wave) RangeIndex::Collect(frame.roots.at(root).index, gap, frame.start, hits);
      // An outer iteration can start with this source missing even if it restores the destination.
      if (parent && !hits.empty()) parent->dirty.insert(root);
      for (const auto& edge : hits) {
        auto gaps = edge->TranslateLoss(wave);
        widened |= edge->fires > LoopCopy::kMaxExactEdgeFires;
        auto state = initialized_[edge->dst];
        state.runs = Subtract(state.runs, gaps, frame.start);
        state.rects = Select(state.rects, [&](const auto& rect) {
          return rect.second.stamp >= frame.start ||
                 Intersection(gaps, {{rect.first.origin, rect.first.End(rect.second.rows), 0}}).empty();
        });
        Touch(edge->dst);
        Set(edge->dst, std::move(state));
        if (edge->backedge_frame == frame.start) {
          yields.emplace_back(edge->dst, std::move(gaps));
        } else {
          enqueue(edge->dst, gaps);
        }
      }
      if (!work.empty()) continue;
      for (auto& [dst, gaps] : yields) {
        if (trips != trip) {
          enqueue(dst, gaps);
        } else if (parent) {
          parent->dirty.insert(dst);
          // A retired edge cannot replay a transient loss hidden by a later write.
          if (widened) parent->deferred.emplace_back(dst, std::move(gaps));
        }
      }
      ++trip;
      yields.clear();
    }
  }
  void VisitLoopStmt_(const LoopStmtPtr& stmt) override {
    VisitInitializers(stmt->iter_args_);
    const auto trips = TripCount(stmt);
    if (trips == 0) return;
    auto parent = std::exchange(delta_, {});
    if (trips != 1) loops_.push_back({++clock_, {}, {}, {}});
    IRVisitor::VisitLoopStmt_(stmt);
    TransferYields(stmt->return_vars_, stmt->body_, trips == 1 ? 0 : loops_.back().start);
    if (trips != 1) CheckBackedge(trips);
    if (!trips) DiscardGains();
    FinishDelta(std::move(parent));
    if (trips == 1) return;
    auto frame = std::move(loops_.back());
    loops_.pop_back();
    if (!loops_.empty()) MergeLoop(loops_.back(), std::move(frame));
  }
};
class RemoteSharedWriteCollector : public IRVisitor {
 public:
  explicit RemoteSharedWriteCollector(const std::map<const Var*, std::string>& base_to_shared_id)
      : base_to_shared_id_(base_to_shared_id) {}

  std::set<std::string> written_shared_ids;

 protected:
  void VisitExpr_(const CallPtr& call) override {
    ExprPtr target = nullptr;
    if (IsOp(call, "tile.assemble") && !call->args_.empty()) {
      target = call->args_[0];
    } else if (IsOp(call, "tile.tpush_to_aiv_direct") && call->args_.size() >= 2) {
      target = call->args_[1];
    }
    if (target) {
      if (auto memref = GetTypeMemRef(target->GetType()); memref && (*memref)->base_) {
        auto it = base_to_shared_id_.find((*memref)->base_.get());
        if (it != base_to_shared_id_.end()) {
          written_shared_ids.insert(it->second);
        }
      }
    }
    IRVisitor::VisitExpr_(call);
  }

 private:
  const std::map<const Var*, std::string>& base_to_shared_id_;
};
}  // namespace

void VerifyProgramRegMemoryInitialization(const ProgramPtr& program) {
  // Read the same allocation metadata at InitMemRef and codegen. Only a
  // write through a remote proxy can initialize its sibling's local root.
  std::map<std::string, std::pair<const Function*, const Var*>> owners;
  std::set<std::string> written;
  for (const auto& [_, func] : program->functions_) {
    if (!func || !func->body_ || !IsInCoreType(func->func_type_)) continue;
    std::map<const Var*, std::string> proxies;
    auto collect = [&, kernel = func.get()](const StmtPtr& stmt) {
      auto id = GetSharedAllocId(stmt);
      if (!id) return;
      const auto* root = As<AssignStmt>(stmt)->var_.get();
      if (IsRemoteAllocStmt(stmt)) {
        proxies.emplace(root, *id);
      } else {
        owners.emplace(*id, std::make_pair(kernel, root));
      }
    };
    if (auto seq = As<SeqStmts>(func->body_)) {
      for (const auto& stmt : seq->stmts_) collect(stmt);
    } else {
      collect(func->body_);
    }
    if (proxies.empty()) continue;
    RemoteSharedWriteCollector collector(proxies);
    collector.VisitStmt(func->body_);
    written.merge(collector.written_shared_ids);
  }

  std::map<const Function*, std::set<const Var*>> initialized;
  for (const auto& id : written) {
    if (auto it = owners.find(id); it != owners.end()) {
      const auto& [func, root] = it->second;
      initialized[func].insert(root);
    }
  }
  const std::set<const Var*> empty;
  for (const auto& [_, func] : program->functions_) {
    if (!func || func->func_type_ == FunctionType::SIMT) continue;
    const auto it = initialized.find(func.get());
    VerifyRegMemoryInitialization(func, program, it == initialized.end() ? empty : it->second);
  }
}

void VerifyRegMemoryInitialization(const FunctionPtr& function, const ProgramPtr& program,
                                   const std::set<const Var*>& remote_written_bases) {
  if (!function || !function->body_ || function->func_type_ == FunctionType::VF) return;
  RegisterRoots collector;
  collector.program = program;
  collector.VisitStmt(function->body_);
  collector.Propagate();
  if (collector.roots.empty()) return;
  InitializationChecker checker(collector);
  for (const Var* root : remote_written_bases) {
    checker.InitializeRoot(root);
  }
  for (size_t i = 0; i < function->params_.size(); ++i) {
    if (function->param_directions_[i] != ParamDirection::Out) checker.Initialize(function->params_[i]);
  }
  checker.VisitStmt(function->body_);
}
}  // namespace pypto::ir
