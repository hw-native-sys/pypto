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

#include "src/ir/transforms/expand_mixed_kernel/a5_gm_sync.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/core_affinity_kind.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/utils/loop_state_repair.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/type.h"

namespace pypto::ir::expand_mixed_kernel {
namespace {

using core_affinity::CoreAffinity;

// A constant separating axis suffices even if the other offset depends on the
// loop index. Use the transferred (valid) extent, not the backing Acc tile.
struct StoreRange {
  uint64_t begin;
  uint64_t end;
  [[nodiscard]] bool Disjoint(const StoreRange& other) const {
    return end <= other.begin || other.end <= begin;
  }
};

std::optional<StoreRange> GetStoreRange(const CallPtr& store, size_t axis) {
  if (store->args_.size() != 3) return std::nullopt;
  const auto offsets = As<MakeTuple>(store->args_[1]);
  const auto tile = As<TileType>(store->args_[0]->GetType());
  if (!offsets || offsets->elements_.size() != 2 || !tile || tile->shape_.size() != 2) return std::nullopt;
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  const auto& extent = view.valid_shape.empty() ? tile->shape_ : view.valid_shape;
  if (extent.size() != 2) return std::nullopt;
  const auto start = As<ConstInt>(offsets->elements_[axis]);
  const auto size = As<ConstInt>(extent[axis]);
  if (!start || !size || start->value_ < 0 || size->value_ < 0) return std::nullopt;
  // The sum of two nonnegative signed 64-bit values fits in uint64_t.
  const auto begin = static_cast<uint64_t>(start->value_);
  return StoreRange{begin, begin + static_cast<uint64_t>(size->value_)};
}

bool DisjointStoreRegions(const CallPtr& first, const CallPtr& second) {
  for (size_t axis = 0; axis < 2; ++axis) {
    const auto lhs = GetStoreRange(first, axis);
    const auto rhs = GetStoreRange(second, axis);
    if (lhs && rhs && lhs->Disjoint(*rhs)) return true;
  }
  return false;
}

bool HasDisjointLaneIntervals(const GmAccessPhase& phase, size_t axis) {
  struct Interval {
    StoreRange range;
    bool cube;
  };
  std::vector<Interval> intervals;
  intervals.reserve(phase.stores.size());
  for (const auto& write : phase.stores) {
    const auto bounds = GetStoreRange(write.call, axis);
    if (!bounds) return false;
    if (bounds->begin < bounds->end) intervals.push_back({*bounds, write.affinity == CoreAffinity::CUBE});
  }
  std::sort(intervals.begin(), intervals.end(),
            [](const Interval& a, const Interval& b) { return a.range.begin < b.range.begin; });
  // In start order, an interval overlaps a preceding peer interval exactly
  // when its start precedes the furthest end seen on that peer.
  uint64_t cube_end = 0;
  uint64_t vector_end = 0;
  for (const auto& interval : intervals) {
    if (interval.range.begin < (interval.cube ? vector_end : cube_end)) return false;
    auto& lane_end = interval.cube ? cube_end : vector_end;
    lane_end = std::max(lane_end, interval.range.end);
  }
  return true;
}

// PTOAS allocates the single automatic C2V pipe at local flags 0/1. Mixed
// SYNCALL uses 12/13. Manual protocols have no allocator contract with us.
constexpr int kReadReady = 8;
constexpr int kReadDone = 9;
constexpr int kWriteReady = 10;
constexpr int kWriteDone = 11;
constexpr int kAivBankStride = 16;

void AppendEvent(std::vector<StmtPtr>& body, bool set, int id, PipeType pipe, const char* core,
                 const Span& span) {
  const auto call = OpRegistry::GetInstance().Create(
      set ? "system.set_intra_block" : "system.wait_intra_block", {},
      {{"pipe", static_cast<int>(pipe)}, {"event_id", id}, {"core_type", std::string(core)}}, span);
  body.push_back(std::make_shared<EvalStmt>(call, span));
}

// Keep both endpoints at the same lexical occurrence. A skipped consumer,
// including a zero-trip inner loop, cannot strand the producer or a stale flag.
void AppendHandshake(std::vector<StmtPtr>& body, bool ready, int id, PipeType vec_pipe, int lanes,
                     const Span& span) {
  for (int lane = 0; lane < lanes; ++lane) {
    AppendEvent(body, ready, id + lane * kAivBankStride, PipeType::FIX, "aic", span);
  }
  AppendEvent(body, !ready, id, vec_pipe, "aiv", span);
}

}  // namespace

bool IsUniformScalar(const ExprPtr& expr, const std::unordered_set<const Var*>& uniform) {
  if (auto var = AsVarLike(expr)) return uniform.count(var.get()) != 0;
  if (auto binary = As<BinaryExpr>(expr)) {
    return IsUniformScalar(binary->left_, uniform) && IsUniformScalar(binary->right_, uniform);
  }
  if (auto unary = As<UnaryExpr>(expr)) return IsUniformScalar(unary->operand_, uniform);
  return As<ConstInt>(expr) || As<ConstBool>(expr) || As<ConstFloat>(expr);
}

bool HasDisjointOutputStores(const GmAccessPhase& phase, const Var* origin) {
  const auto tensor = AsTensorTypeLike(origin->GetType());
  if (!tensor || tensor->shape_.size() != 2) return false;
  if (tensor->tensor_view_) {
    const auto& view = *tensor->tensor_view_;
    if (view.layout != TensorLayout::ND ||
        (!view.stride.empty() &&
         !tensor_view_semantics::IsCanonicalView(tensor->shape_, view.stride, view.layout, false))) {
      return false;
    }
  }
  // Preserve the single-producer (or single-consumer) proof without a
  // quadratic scan across two sets of arbitrary rectangles.
  const GmAccess* cube = nullptr;
  const GmAccess* vec = nullptr;
  size_t cubes = 0, vectors = 0;
  for (const auto& write : phase.stores) {
    if (write.affinity == CoreAffinity::CUBE) {
      cube = &write;
      ++cubes;
    } else if (write.affinity == CoreAffinity::VECTOR) {
      vec = &write;
      ++vectors;
    } else {
      return false;
    }
  }
  const auto* single = cubes == 1 ? cube : vectors == 1 ? vec : nullptr;
  if (single) {
    return std::all_of(phase.stores.begin(), phase.stores.end(), [&](const auto& write) {
      return write.affinity == single->affinity || DisjointStoreRegions(single->call, write.call);
    });
  }
  return HasDisjointLaneIntervals(phase, 0) || HasDisjointLaneIntervals(phase, 1);
}

void AmbiguousGmAliases::Connect(const Var* result, const Var* source) {
  if (result && source && result != source) possible_sources_[result].push_back(source);
}

void AmbiguousGmAliases::PropagateEscapes(std::unordered_set<const Var*>& escaped) const {
  // An opaque user of a packed handle can access its sources, including through nested tuples.
  if (possible_sources_.empty()) return;
  std::vector<const Var*> pending(escaped.begin(), escaped.end());
  while (!pending.empty()) {
    const auto it = possible_sources_.find(pending.back());
    pending.pop_back();
    if (it == possible_sources_.end()) continue;
    for (const Var* source : it->second) {
      if (escaped.insert(source).second) pending.push_back(source);
    }
  }
}

void AmbiguousGmAliases::Check(const std::unordered_map<const Var*, GmAccessPhase>& phases,
                               const std::vector<const Var*>& origin_order) const {
  if (possible_sources_.empty()) return;
  struct Accesses {
    const GmAccess* producer = nullptr;
    bool vector_access = false;
  };
  std::unordered_map<const Var*, Accesses> accesses;
  std::vector<const Var*> worklist;
  for (const Var* var : origin_order) {
    const auto& phase = phases.at(var);
    auto& state = accesses[var];
    for (const auto& store : phase.stores) {
      if (store.affinity == CoreAffinity::CUBE) state.producer = &store;
      state.vector_access |= store.affinity == CoreAffinity::VECTOR;
    }
    for (const auto& load : phase.loads) state.vector_access |= load.affinity == CoreAffinity::VECTOR;
    if ((state.producer || state.vector_access) && possible_sources_.count(var)) worklist.push_back(var);
  }
  // An access through a tuple projection can reach any candidate source.
  // Packing independent tensors together alone creates no cross-core access.
  // Each node acquires at most two access kinds, including across loop backedges.
  while (!worklist.empty()) {
    const Var* var = worklist.back();
    worklist.pop_back();
    const auto uses = accesses.at(var);
    for (const Var* source : possible_sources_.at(var)) {
      auto& state = accesses[source];
      const auto* producer = state.producer ? state.producer : uses.producer;
      const bool vector_access = state.vector_access || uses.vector_access;
      if (producer && vector_access) {
        CHECK_SPAN(false, producer->stmt->span_)
            << "Cannot establish a shared GM parameter across an ambiguous tensor binding";
      }
      if (producer == state.producer && vector_access == state.vector_access) continue;
      state = {producer, vector_access};
      if (possible_sources_.count(source)) worklist.push_back(source);
    }
  }
}

void A5GmSyncPlan::Add(const GmAccessPhase& phase, const Var* origin) {
  const GmAccess* first_write = nullptr;
  const GmAccess* first_read = nullptr;
  bool cube_reads = false;
  std::vector<const GmAccess*> producers;
  for (const auto& read : phase.loads) {
    if (read.affinity == CoreAffinity::CUBE) {
      cube_reads = true;
      continue;
    }
    auto tile = As<TileType>(read.call->GetType());
    CHECK_SPAN(read.affinity == CoreAffinity::VECTOR && tile && tile->GetMemorySpace() == MemorySpace::Vec,
               read.stmt->span_)
        << "Cannot identify the AIV GM load pipe for '" << origin->name_hint_ << "'";
    if (!first_read) first_read = &read;
  }
  for (const auto& write : phase.stores) {
    auto tile = As<TileType>(write.call->args_[0]->GetType());
    const bool cube = write.affinity == CoreAffinity::CUBE;
    CHECK_SPAN((cube || write.affinity == CoreAffinity::VECTOR) && tile &&
                   tile->GetMemorySpace() == (cube ? MemorySpace::Acc : MemorySpace::Vec),
               write.stmt->span_)
        << "Cannot identify the GM store pipe for '" << origin->name_hint_ << "'";
    if (cube) {
      CHECK_SPAN(write.uniform_control, write.stmt->span_)
          << "A5 GM synchronization requires the Cube store to execute under common control on AIC and AIV";
      producers.push_back(&write);
    } else if (!first_write) {
      first_write = &write;
    }
  }
  INTERNAL_CHECK(!producers.empty() && (first_read || first_write)) << "Expected a cross-core GM exchange";
  CHECK_SPAN(!cube_reads || !first_write, producers.front()->stmt->span_)
      << "Cannot order a Cube read of '" << origin->name_hint_ << "' against an AIV output write";

  // A whole producer phase (including a zero-trip loop) can publish once
  // at its exit when all vector accesses are in later top-level statements.
  const auto* last = producers.back();
  auto follows_producer = [&](const GmAccess* access) {
    return !access || (access->order > last->order && access->outer != last->outer);
  };
  const bool publish_after_outer = follows_producer(first_read) && follows_producer(first_write);
  if (publish_after_outer) producers = {last};
  for (const auto* p : producers) {
    fences_.push_back({*p, publish_after_outer, first_read != nullptr, first_write != nullptr,
                       first_read && first_read->order < p->order,
                       first_write && first_write->order < p->order});
  }
}

void A5GmSyncPlan::Emit(int aiv_lanes, std::optional<size_t> first_fifo, bool unknown_protocol,
                        std::unordered_map<const Stmt*, StmtPtr>& replacements,
                        std::unordered_map<const Stmt*, std::vector<StmtPtr>>& after_outer) const {
  // A flag can be reused across origins/sites. Before the next FIX write the
  // consumer must have retired the preceding wait and all later accesses on
  // the same MTE pipe. The first iteration grants an initial credit; the last
  // consumes its ready event and leaves no outstanding acknowledgement.
  const auto read_sites =
      std::count_if(fences_.begin(), fences_.end(), [](const Fence& f) { return f.vector_reads; });
  const auto write_sites =
      std::count_if(fences_.begin(), fences_.end(), [](const Fence& f) { return f.vector_writes; });
  for (const auto& f : fences_) {
    const auto& p = f.producer;
    const Span& span = p.stmt->span_;
    CHECK_SPAN(aiv_lanes > 0 && !unknown_protocol && (!first_fifo || p.order < *first_fifo), span)
        << "Cannot pair A5 GM synchronization with this lane dispatch, control flow or existing cross-core "
           "protocol";
    const bool repeated = p.in_loop && !f.publish_after_outer;
    std::vector<StmtPtr> body;
    if (f.vector_reads && (repeated || f.prior_read || read_sites > 1)) {
      AppendHandshake(body, false, kReadDone, PipeType::MTE2, aiv_lanes, span);
    }
    if (f.vector_writes && (repeated || f.prior_write || write_sites > 1)) {
      AppendHandshake(body, false, kWriteDone, PipeType::MTE3, aiv_lanes, span);
    }
    if (!f.publish_after_outer) body.push_back(p.stmt);
    if (f.vector_reads) AppendHandshake(body, true, kReadReady, PipeType::MTE2, aiv_lanes, span);
    if (f.vector_writes) AppendHandshake(body, true, kWriteReady, PipeType::MTE3, aiv_lanes, span);
    if (f.publish_after_outer) {
      auto& tail = after_outer[p.outer];
      tail.insert(tail.end(), body.begin(), body.end());
    } else {
      replacements.emplace(p.stmt.get(), loop_repair::MakeBody(body, span));
    }
  }
}

}  // namespace pypto::ir::expand_mixed_kernel
