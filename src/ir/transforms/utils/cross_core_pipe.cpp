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

#include "pypto/ir/transforms/utils/cross_core_pipe.h"

#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/common/backend.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/acc_push_epilogue.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/core_side_ops.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/per_kernel_memory_planner.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto {
namespace ir {
namespace cross_core_pipe {

namespace {

const auto& FlattenBody = transform_utils::FlattenToStmts;

struct C2VReceiveSite {
  const Stmt* stmt;
  int pipe_id;
  const Stmt* loop;
  bool unconditional;
  bool may_write;
  std::optional<uint64_t> tile_bytes;
  size_t position;
  size_t region_start;
  size_t release = 0;
};

class C2VReceiveSites : public IRVisitor {
 public:
  void VisitStmt(const StmtPtr& stmt) override {
    ++position_;
    // A proof about a completed reader cannot cross a branch or a loop edge.
    const bool boundary = !As<AssignStmt>(stmt) && !As<EvalStmt>(stmt) && !As<SeqStmts>(stmt);
    if (boundary) region_start_ = position_;
    const auto call = transform_utils::GetCallFromStmt(stmt);
    if (IsOp(call, "system.aiv_initialize_pipe")) {
      if (const auto ring = GetReceiveRing(call)) {
        auto [entry, unique] = rings.emplace(ring->pipe_id, *ring);
        if (!unique) entry->second = {};
      }
    } else if (IsOp(call, "tile.tpop_from_aic")) {
      RecordPop(stmt, call);
    } else if (IsOp(call, "system.reserve_buffer")) {
      if (const auto assign = As<AssignStmt>(stmt)) {
        reserve_declarations.emplace(assign->var_.get(), call);
      }
    } else if (IsOp(call, "system.tfree_to_aic") && !call->args_.empty()) {
      auto it = pop_sites_.find(AsVarLike(call->args_[0]).get());
      if (it != pop_sites_.end()) sites[it->second].release = position_;
    } else if ((IsOp(call, "system.set_flag") || IsOp(call, "system.wait_flag")) && call->args_.empty()) {
      has_static_flags = true;
    } else if (loop_ && (As<BreakStmt>(stmt) || As<ContinueStmt>(stmt) || As<ReturnStmt>(stmt))) {
      early_exit_loops.insert(loop_);
    }
    IRVisitor::VisitStmt(stmt);
    if (boundary) region_start_ = ++position_;
  }

  // Only statement cuts affect transport. Skip the scalar expression DAG.
  void VisitExpr(const ExprPtr&) override {}

  std::vector<C2VReceiveSite> sites;
  std::map<int, ReceiveRing> rings;
  // A native initializer can also take a raw scalar address. Only direct
  // reserve_buffer results carry a trusted allocation identity and extent.
  std::map<const Var*, CallPtr> reserve_declarations;
  std::unordered_set<const Stmt*> early_exit_loops;
  bool has_static_flags = false;

 protected:
  void VisitStmt_(const ForStmtPtr& loop) override { VisitLoop(loop, loop->body_); }
  void VisitStmt_(const WhileStmtPtr& loop) override { VisitLoop(loop, loop->body_); }
  void VisitStmt_(const IfStmtPtr& branch) override {
    const bool unconditional = unconditional_;
    unconditional_ = false;
    VisitControlFlowBody(branch->then_body_);
    region_start_ = ++position_;
    VisitControlFlowBody(branch->else_body_);
    unconditional_ = unconditional;
  }

 private:
  void VisitLoop(const StmtPtr& loop, const ControlFlowBodyPtr& body) {
    const auto enclosing = loop_;
    const bool unconditional = unconditional_;
    if (!enclosing) {
      loop_ = loop.get();
    }
    unconditional_ = !enclosing;
    VisitControlFlowBody(body);
    loop_ = enclosing;
    unconditional_ = unconditional;
  }

  void RecordPop(const StmtPtr& stmt, const CallPtr& call) {
    const auto assign = As<AssignStmt>(stmt);
    const auto tile = assign ? As<TileType>(assign->var_->GetType()) : nullptr;
    if (!tile || tile->memory_space_ != MemorySpace::Vec) {
      return;
    }
    const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
    const bool empty = call->GetKwarg<int>("split", kSplitNone) == kSplitNone && !view.valid_shape.empty() &&
                       TryGetNonNegativeConstInt(view.valid_shape.front()) == 0;
    pop_sites_[assign->var_.get()] = sites.size();
    sites.push_back({stmt.get(), call->GetKwarg<int>("id", 0), loop_, unconditional_, !empty,
                     utils::StaticPhysicalAllocationBytes(tile, MemorySpace::Vec, nullptr), position_,
                     region_start_});
  }

  std::unordered_map<const Var*, size_t> pop_sites_;
  size_t position_ = 0;
  size_t region_start_ = 0;
  const Stmt* loop_ = nullptr;
  bool unconditional_ = false;
};

bool MayAliasOtherRings(const C2VReceiveSites& receives, bool emit_tile_addr) {
  std::map<int64_t, int64_t> address_ranges;
  std::unordered_set<const Var*> seen_reserves;
  bool has_unplaced = false;
  for (const auto& site : receives.sites) {
    const auto entry = receives.rings.find(site.pipe_id);
    if (entry == receives.rings.end()) {
      return true;
    }
    const auto& ring = entry->second;
    const auto reserve = receives.reserve_declarations.find(ring.address);
    if (reserve == receives.reserve_declarations.end()) {
      return true;
    }
    const auto size = static_cast<int64_t>(reserve->second->GetKwarg<int>("size", 0));
    const auto base = static_cast<int64_t>(reserve->second->GetKwarg<int>("base", kAutoBufferBase));
    if (ring.slot_bytes <= 0 || size < ring.StorageBytes()) {
      return true;
    }
    if (site.may_write && (!site.tile_bytes || *site.tile_bytes > static_cast<uint64_t>(ring.slot_bytes))) {
      return true;
    }
    if (!seen_reserves.insert(ring.address).second) continue;
    if (!emit_tile_addr || base < 0) {
      has_unplaced = true;
    } else if (!address_ranges.emplace(base, base + size).second) {
      return true;
    }
  }
  // An unplaced reserve still has its declared depth. Its base matters only
  // when proving that multiple independently declared reserves are disjoint.
  if (seen_reserves.size() > 1 && has_unplaced) return true;
  int64_t end = 0;
  for (const auto& [base, next_end] : address_ranges) {
    if (base < end) {
      return true;
    }
    end = next_end;
  }
  return false;
}

struct LocalSlotHistory {
  int distinct_sites = 0;
  std::optional<int> first_pipe;
  bool shared_counters = false;
  int safe_depth = 1;
  int preceding = 0;
  const Stmt* uniform_loop = nullptr;
  size_t period = 0;
  std::deque<const C2VReceiveSite*> recent_pops;

  void Include(const C2VReceiveSite& site, const ReceiveRing& ring) {
    if (!first_pipe) first_pipe = site.pipe_id;
    shared_counters |= *first_pipe != site.pipe_id;
    if (!site.may_write) {
      return;
    }
    if (distinct_sites == 0) {
      safe_depth = ring.local_slots;
      uniform_loop = site.loop;
    }
    if (!site.unconditional || site.loop != uniform_loop) {
      uniform_loop = nullptr;
    }
    // Different pipe counters sharing a reserve can start at the same byte.
    if (shared_counters) {
      safe_depth = 1;
    }
    distinct_sites = std::min(2, distinct_sites + 1);
  }

  void ObservePeriod(const C2VReceiveSite& site) {
    if (uniform_loop && site.loop == uniform_loop) {
      if (site.unconditional) {
        ++period;
      } else {
        uniform_loop = nullptr;
      }
    }
  }

  [[nodiscard]] bool NeedsFence(const C2VReceiveSite& site,
                                const std::unordered_set<const Stmt*>& early_exits) const {
    // In an exact repeated sequence, a slot revisited after local_slots
    // receives belongs to the original static site iff that distance is an
    // integer multiple of the sequence's period.
    const bool stock_covers_period = !shared_counters && uniform_loop && period != 0 &&
                                     !early_exits.count(uniform_loop) &&
                                     static_cast<size_t>(safe_depth) % period == 0;
    return site.may_write && distinct_sites > 1 && !stock_covers_period &&
           (site.loop || preceding >= safe_depth);
  }

  // Within one straight-line region, the occupant is the pop exactly one
  // local depth back. Its last reader is retired if its release preceded
  // a full drain. A still-live borrow may acquire another reader after it.
  [[nodiscard]] bool PreviousReaderDrained(const C2VReceiveSite& site, size_t last_drain) const {
    if (recent_pops.size() < static_cast<size_t>(safe_depth)) return false;
    const auto& occupant = *recent_pops.front();
    return occupant.position >= site.region_start && occupant.release > occupant.position &&
           occupant.release < last_drain;
  }

  void Advance(const C2VReceiveSite& site) {
    if (recent_pops.size() == static_cast<size_t>(safe_depth)) recent_pops.pop_front();
    recent_pops.push_back(&site);
    if (site.loop) {
      preceding = safe_depth;
    } else if (preceding < safe_depth) {
      ++preceding;
    }
  }
};

class PipeInitializerCollector : public IRVisitor {
 public:
  std::vector<CallPtr> calls;

 private:
  void VisitExpr_(const CallPtr& call) override {
    if (IsOp(call, "system.aic_initialize_pipe") || IsOp(call, "system.aiv_initialize_pipe")) {
      calls.push_back(call);
    }
    IRVisitor::VisitExpr_(call);
  }
};

struct ConsumerFifo {
  std::vector<const Var*> pops;
  size_t next_free = 0;
};

// Inspect the finalized FIFO schedule, not merely the number of live values:
// the emitted tfree has no tile operand and releases the oldest slot. Nested
// scopes must preserve their incoming FIFO ownership; otherwise reject the
// unsupported schedule rather than silently releasing an enclosing tile.
// Checkpoint/rewind avoids copying live queues at each nesting level: O(N).
int RequiredConsumerDepth(const std::vector<StmtPtr>& stmts, core_affinity::CoreSide side,
                          ConsumerFifo& fifo) {
  int peak = static_cast<int>(fifo.pops.size() - fifo.next_free);
  auto visit_body = [&](const StmtPtr& body) {
    const size_t entry_tail = fifo.pops.size();
    const size_t entry_head = fifo.next_free;
    const int body_peak = RequiredConsumerDepth(FlattenBody(body), side, fifo);
    const bool unchanged = fifo.next_free == entry_head && fifo.pops.size() == entry_tail;
    const bool empty_on_both_sides = entry_head == entry_tail && fifo.next_free == fifo.pops.size();
    CHECK_SPAN(unchanged || empty_on_both_sides, body->span_)
        << "Automatic cross-core pipe does not support FIFO ownership escaping a control-flow body; "
           "place/consume and release each gathered tile within its scope.";
    fifo.pops.resize(entry_tail);
    fifo.next_free = entry_head;
    peak = std::max(peak, body_peak);
  };
  for (const auto& stmt : stmts) {
    auto assign = std::dynamic_pointer_cast<const AssignStmt>(stmt);
    auto eval = std::dynamic_pointer_cast<const EvalStmt>(stmt);
    auto call = assign ? std::dynamic_pointer_cast<const Call>(assign->value_)
                       : (eval ? std::dynamic_pointer_cast<const Call>(eval->expr_) : nullptr);
    if (call && call->op_) {
      if (call->op_->name_ == core_side_ops::TPopOp(side)) {
        INTERNAL_CHECK_SPAN(assign, stmt->span_) << "Internal error: tpop must bind a tile";
        fifo.pops.push_back(assign->var_.get());
        peak = std::max(peak, static_cast<int>(fifo.pops.size() - fifo.next_free));
      } else if (call->op_->name_ == core_side_ops::TFreeOp(side)) {
        auto tile = call->args_.empty() ? nullptr : AsVarLike(call->args_[0]);
        CHECK_SPAN(tile && fifo.next_free < fifo.pops.size() && fifo.pops[fifo.next_free] == tile.get(),
                   stmt->span_)
            << "Automatic cross-core pipe requires FIFO release order; a retained earlier tile "
               "must be consumed before a later gathered tile is released.";
        ++fifo.next_free;
      }
    }
    if (auto loop = std::dynamic_pointer_cast<const ForStmt>(stmt)) {
      visit_body(loop->body_->stmts_);
    } else if (auto loop = std::dynamic_pointer_cast<const WhileStmt>(stmt)) {
      visit_body(loop->body_->stmts_);
    } else if (auto branch = std::dynamic_pointer_cast<const IfStmt>(stmt)) {
      visit_body(branch->then_body_->stmts_);
      if (branch->HasElse()) {
        visit_body(branch->else_body_->stmts_);
      }
    }
  }
  return peak;
}

}  // namespace

std::vector<CallPtr> CollectPipeInitializers(const std::vector<StmtPtr>& stmts) {
  PipeInitializerCollector collector;
  for (const auto& stmt : stmts) collector.VisitStmt(stmt);
  return std::move(collector.calls);
}

MixedPipePtoasOptions CollectMixedPipePtoasOptions(const StmtPtr& body) {
  MixedPipePtoasOptions options;
  if (!body) return options;
  for (const auto& call : CollectPipeInitializers(FlattenBody(body))) {
    auto& side = IsOp(call, "system.aic_initialize_pipe") ? options.aic : options.aiv;
    side.plan_memory |= call->GetKwarg<bool>(kAttrPtoasPlanMemory, false);
    side.buffer_id_sync |= call->GetKwarg<bool>(kAttrPtoasBufferIdSync, false);
  }
  return options;
}

std::optional<int64_t> TryGetNonNegativeConstInt(const ExprPtr& expr) {
  auto value = transform_utils::EvalConstInt(expr);
  if (!value.has_value() || *value < 0) return std::nullopt;
  return value;
}

std::optional<int> GetA5C2VRowTailBoxStride(const TypePtr& type) {
  const auto tile = As<TileType>(type);
  if (!tile || tile->shape_.size() != 2 || tile->dtype_ != DataType::FP32 ||
      tile->GetMemorySpace() != MemorySpace::Acc) {
    return std::nullopt;
  }
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  if (view.compact != CompactMode::normal || view.valid_shape.size() != 2 ||
      ProveValidExtentEqual(view.valid_shape[1], tile->shape_[1]) != ProofResult::kTrue ||
      ProveValidExtentEqual(view.valid_shape[0], tile->shape_[0]) == ProofResult::kTrue) {
    return std::nullopt;
  }
  const auto box_rows = TryGetNonNegativeConstInt(tile->shape_[0]);
  if (!box_rows || *box_rows == 0 || *box_rows % 2 != 0 || *box_rows / 2 > std::numeric_limits<int>::max()) {
    return std::nullopt;
  }
  const auto rows = transform_utils::EvalConstInt(view.valid_shape[0]);
  if (rows && (*rows <= 0 || *rows % 2 != 0 || *rows > *box_rows)) {
    return std::nullopt;
  }
  // A runtime tail in a single fractal can already use the box pitch, even
  // when its runtime extent is odd. Keep that working partition.
  if (!rows && AccPitchesCoincide(view.valid_shape[0], tile->shape_[0])) {
    return std::nullopt;
  }
  return static_cast<int>(*box_rows / 2);
}

std::optional<int64_t> TryGetTileSlotSizeBytes(const TypePtr& type) {
  auto tile_type = std::dynamic_pointer_cast<const TileType>(type);
  if (!tile_type) return std::nullopt;

  int64_t element_count = 1;
  for (const auto& dim : tile_type->shape_) {
    auto dim_value = TryGetNonNegativeConstInt(dim);
    if (!dim_value.has_value()) return std::nullopt;
    INTERNAL_CHECK(*dim_value == 0 || element_count <= std::numeric_limits<int64_t>::max() / *dim_value)
        << "Tile element count overflow while inferring cross-core slot size";
    element_count *= *dim_value;
  }

  const int64_t bit_width = static_cast<int64_t>(tile_type->dtype_.GetBit());
  INTERNAL_CHECK(bit_width > 0) << "Unsupported dtype for cross-core slot size inference: "
                                << tile_type->dtype_.ToString();
  INTERNAL_CHECK(element_count <= (std::numeric_limits<int64_t>::max() - 7) / bit_width)
      << "Tile byte size overflow while inferring cross-core slot size";
  return (element_count * bit_width + 7) / 8;
}

void RecordObservedSlotSize(PipeDirectionMetadata& metadata, int64_t slot_size) {
  metadata.has_ops = true;
  if (std::find(metadata.observed_slot_sizes.begin(), metadata.observed_slot_sizes.end(), slot_size) ==
      metadata.observed_slot_sizes.end()) {
    metadata.observed_slot_sizes.push_back(slot_size);
  }
  if (!metadata.slot_size_bytes.has_value()) {
    metadata.slot_size_bytes = slot_size;
    return;
  }
  if (metadata.slot_size_bytes.value() != slot_size) {
    metadata.has_inconsistent_slot_size = true;
    metadata.slot_size_bytes = std::max(metadata.slot_size_bytes.value(), slot_size);
  }
}

void RecordTileSlotSize(PipeDirectionMetadata& metadata, const TypePtr& type) {
  metadata.has_ops = true;
  auto slot_size = TryGetTileSlotSizeBytes(type);
  if (slot_size.has_value()) {
    RecordObservedSlotSize(metadata, slot_size.value());
  }
}

void MergeDirectionMetadata(PipeDirectionMetadata& dst, const PipeDirectionMetadata& src) {
  dst.acc_push_layouts.insert(src.acc_push_layouts.begin(), src.acc_push_layouts.end());
  dst.has_acc_push |= src.has_acc_push;
  if (!dst.non_fp32_acc_push) dst.non_fp32_acc_push = src.non_fp32_acc_push;
  dst.has_non_acc_push |= src.has_non_acc_push;
  dst.has_nonzero_split |= src.has_nonzero_split;
  dst.has_ops = dst.has_ops || src.has_ops;
  dst.has_inconsistent_slot_size = dst.has_inconsistent_slot_size || src.has_inconsistent_slot_size;
  for (int64_t slot_size : src.observed_slot_sizes) {
    RecordObservedSlotSize(dst, slot_size);
  }
}

CrossCorePipeMetadata MergeCrossCorePipeMetadata(const CrossCorePipeMetadata& lhs,
                                                 const CrossCorePipeMetadata& rhs) {
  CrossCorePipeMetadata merged;
  MergeDirectionMetadata(merged.c2v, lhs.c2v);
  MergeDirectionMetadata(merged.c2v, rhs.c2v);
  MergeDirectionMetadata(merged.v2c, lhs.v2c);
  MergeDirectionMetadata(merged.v2c, rhs.v2c);
  merged.has_reserve_buffer = lhs.has_reserve_buffer || rhs.has_reserve_buffer;
  merged.has_import_peer_buffer = lhs.has_import_peer_buffer || rhs.has_import_peer_buffer;
  merged.has_aic_initialize_pipe = lhs.has_aic_initialize_pipe || rhs.has_aic_initialize_pipe;
  merged.has_aiv_initialize_pipe = lhs.has_aiv_initialize_pipe || rhs.has_aiv_initialize_pipe;
  return merged;
}

int BuildDirMask(const CrossCorePipeMetadata& metadata) {
  int dir_mask = 0;
  if (metadata.c2v.has_ops) dir_mask |= core_affinity::kDirMaskC2V;
  if (metadata.v2c.has_ops) dir_mask |= core_affinity::kDirMaskV2C;
  return dir_mask;
}

int GetPtoasImplicitSlotNum(int dir_mask) {
  return dir_mask == (core_affinity::kDirMaskC2V | core_affinity::kDirMaskV2C) ? 4 : 8;
}

std::optional<int64_t> GetCommonSlotSizeBytes(const CrossCorePipeMetadata& metadata) {
  std::optional<int64_t> common_slot_size;
  for (const auto* direction : {&metadata.c2v, &metadata.v2c}) {
    if (!direction->has_ops) continue;
    if (!direction->slot_size_bytes.has_value()) {
      return std::nullopt;
    }
    if (!common_slot_size.has_value()) {
      common_slot_size = direction->slot_size_bytes;
      continue;
    }
    common_slot_size = std::max(common_slot_size.value(), direction->slot_size_bytes.value());
  }
  return common_slot_size;
}

std::string BuildPipeBufferName(const std::string& func_name, core_affinity::PipeDirection direction) {
  return func_name +
         ((direction == core_affinity::PipeDirection::C2V) ? "_c2v_slot_buffer" : "_v2c_slot_buffer");
}

CallPtr CreateSystemOpCall(const std::string& op_name,
                           const std::vector<std::pair<std::string, std::any>>& kwargs, const Span& span) {
  return CreateSystemOpCall(op_name, {}, kwargs, span);
}

CallPtr CreateSystemOpCall(const std::string& op_name, const std::vector<ExprPtr>& args,
                           const std::vector<std::pair<std::string, std::any>>& kwargs, const Span& span) {
  return OpRegistry::GetInstance().Create(op_name, args, kwargs, span);
}

CallPtr CreateReserveBuffer(const std::string& buffer_name, int64_t size_bytes, const Span& span) {
  INTERNAL_CHECK_SPAN(size_bytes >= 0 && size_bytes <= std::numeric_limits<int>::max(), span)
      << "Cross-core reserve_buffer size out of range: " << size_bytes;
  return CreateSystemOpCall("system.reserve_buffer",
                            {{"name", std::any(buffer_name)},
                             {"size", std::any(static_cast<int>(size_bytes))},
                             {"base", std::any(kAutoBufferBase)}},
                            span);
}

CallPtr CreateImportPeerBuffer(const std::string& buffer_name, const std::string& peer_func,
                               const Span& span) {
  return CreateSystemOpCall("system.import_peer_buffer",
                            {{"name", std::any(buffer_name)}, {"peer_func", std::any(peer_func)}}, span);
}

CallPtr CreateInitializePipe(core_affinity::CoreSide side, int dir_mask, int slot_size_bytes,
                             const ExprPtr& c2v_consumer_buf, const ExprPtr& v2c_consumer_buf, int slot_num,
                             std::optional<int> local_slot_num, const Span& span,
                             const std::optional<AccPushEpilogue>& epilogue) {
  INTERNAL_CHECK_SPAN(slot_size_bytes >= 0 && slot_size_bytes <= std::numeric_limits<int>::max(), span)
      << "Cross-core slot_size out of range: " << slot_size_bytes;
  INTERNAL_CHECK_SPAN(slot_num > 0, span) << "Cross-core slot_num must be positive: " << slot_num;
  // Always emit the transport depth so GM sizing and peer ring indexing agree.
  // The optional local depth separately describes the on-chip reserve.
  std::vector<std::pair<std::string, std::any>> kwargs = {{"dir_mask", std::any(dir_mask)},
                                                          {"slot_size", std::any(slot_size_bytes)},
                                                          {"slot_num", std::any(slot_num)}};
  if (local_slot_num.has_value()) {
    kwargs.emplace_back("local_slot_num", local_slot_num.value());
  }
  if (epilogue) {
    kwargs.emplace_back("nosplit", true);
    kwargs.emplace_back("acc_push_epilogue", *epilogue);
  }
  const std::string op_name = core_side_ops::InitializePipeOp(side);
  return CreateSystemOpCall(op_name, {c2v_consumer_buf, v2c_consumer_buf}, kwargs, span);
}

void CollectCrossCorePipeMetadata(const std::vector<StmtPtr>& stmts, CrossCorePipeMetadata& metadata) {
  for (const auto& stmt : stmts) {
    auto assign = std::dynamic_pointer_cast<const AssignStmt>(stmt);
    auto eval = std::dynamic_pointer_cast<const EvalStmt>(stmt);
    CallPtr call;
    if (assign) {
      call = std::dynamic_pointer_cast<const Call>(assign->value_);
    } else if (eval) {
      call = std::dynamic_pointer_cast<const Call>(eval->expr_);
    }
    auto op = call ? std::dynamic_pointer_cast<const Op>(call->op_) : nullptr;
    if (op) {
      if (IsOp(op, "system.reserve_buffer")) {
        metadata.has_reserve_buffer = true;
      } else if (IsOp(op, "system.import_peer_buffer")) {
        metadata.has_import_peer_buffer = true;
      } else if (IsOp(op, "system.aic_initialize_pipe")) {
        metadata.has_aic_initialize_pipe = true;
      } else if (IsOp(op, "system.aiv_initialize_pipe")) {
        metadata.has_aiv_initialize_pipe = true;
      } else if (IsOp(op, "tile.tpush_to_aiv") && call->args_.size() == 1) {
        RecordTileSlotSize(metadata.c2v, call->args_[0]->GetType());
        auto tile = As<TileType>(call->args_[0]->GetType());
        const bool acc = tile && tile->memory_space_ == MemorySpace::Acc;
        metadata.c2v.has_acc_push |= acc;
        if (acc && tile->dtype_ != DataType::FP32) metadata.c2v.non_fp32_acc_push = tile->dtype_;
        metadata.c2v.has_non_acc_push |= !acc;
        metadata.c2v.has_nonzero_split |= call->GetKwarg<int>("split", 0) != 0;
      } else if (IsOp(op, "tile.tpush_to_aic") && !call->args_.empty()) {
        RecordTileSlotSize(metadata.v2c, call->args_[0]->GetType());
      } else if (IsOp(op, "tile.tpop_from_aiv") && assign) {
        RecordTileSlotSize(metadata.v2c, assign->var_->GetType());
      } else if (IsOp(op, "tile.tpop_from_aic") && assign) {
        RecordTileSlotSize(metadata.c2v, assign->var_->GetType());
        auto tile = As<TileType>(assign->var_->GetType());
        if (tile) {
          const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
          std::string layout = "unsupported";
          if (view.blayout == TileLayout::row_major && view.slayout == TileLayout::none_box) layout = "nz2nd";
          if (view.blayout == TileLayout::col_major && view.slayout == TileLayout::none_box) layout = "nz2dn";
          if (view.blayout == TileLayout::col_major && view.slayout == TileLayout::row_major) {
            layout = "nz2nz";
          }
          metadata.c2v.acc_push_layouts.insert(layout);
        }
        metadata.c2v.has_nonzero_split |= call->GetKwarg<int>("split", 0) != 0;
      }
    }

    if (auto for_stmt = std::dynamic_pointer_cast<const ForStmt>(stmt)) {
      CollectCrossCorePipeMetadata(for_stmt->body_->stmts_->stmts_, metadata);
    } else if (auto if_stmt = std::dynamic_pointer_cast<const IfStmt>(stmt)) {
      CollectCrossCorePipeMetadata(if_stmt->then_body_->stmts_->stmts_, metadata);
      const auto& else_body = if_stmt->else_body_;
      if (else_body) {
        CollectCrossCorePipeMetadata(else_body->stmts_->stmts_, metadata);
      }
    } else if (auto while_stmt = std::dynamic_pointer_cast<const WhileStmt>(stmt)) {
      CollectCrossCorePipeMetadata(while_stmt->body_->stmts_->stmts_, metadata);
    }
  }
}

CrossCorePipeMetadata CollectDominatingPipeSetupMetadata(const std::vector<StmtPtr>& stmts) {
  CrossCorePipeMetadata metadata;
  for (const auto& stmt : stmts) {
    auto assign = std::dynamic_pointer_cast<const AssignStmt>(stmt);
    auto eval = std::dynamic_pointer_cast<const EvalStmt>(stmt);
    CallPtr call;
    if (assign) {
      call = std::dynamic_pointer_cast<const Call>(assign->value_);
    } else if (eval) {
      call = std::dynamic_pointer_cast<const Call>(eval->expr_);
    }
    auto op = call ? std::dynamic_pointer_cast<const Op>(call->op_) : nullptr;
    CrossCorePipeMetadata stmt_metadata;
    CollectCrossCorePipeMetadata({stmt}, stmt_metadata);
    if (stmt_metadata.HasCrossCoreOps()) {
      break;
    }
    if (op) {
      if (IsOp(op, "system.reserve_buffer")) {
        metadata.has_reserve_buffer = true;
      } else if (IsOp(op, "system.import_peer_buffer")) {
        metadata.has_import_peer_buffer = true;
      } else if (IsOp(op, "system.aic_initialize_pipe")) {
        metadata.has_aic_initialize_pipe = true;
      } else if (IsOp(op, "system.aiv_initialize_pipe")) {
        metadata.has_aiv_initialize_pipe = true;
      }
    }
  }
  return metadata;
}

std::optional<ReceiveRing> GetReceiveRing(const CallPtr& initializer) {
  const bool vector = IsOp(initializer, "system.aiv_initialize_pipe");
  if (!vector && !IsOp(initializer, "system.aic_initialize_pipe")) return std::nullopt;
  const int mask = initializer->GetKwarg<int>("dir_mask", 0);
  const int direction = vector ? core_affinity::kDirMaskC2V : core_affinity::kDirMaskV2C;
  const int supported = core_affinity::kDirMaskC2V | core_affinity::kDirMaskV2C;
  if ((mask & ~supported) != 0 || (mask & direction) == 0 || initializer->args_.size() != 2) {
    return std::nullopt;
  }
  const int slots = initializer->GetKwarg<int>("slot_num", GetPtoasImplicitSlotNum(mask));
  const int depth = initializer->GetKwarg<int>("local_slot_num", slots);
  const int bytes = initializer->GetKwarg<int>("slot_size", 0);
  const int id = initializer->GetKwarg<int>("id", 0);
  if (id < 0 || depth <= 0 || depth > slots || bytes <= 0) return std::nullopt;
  return ReceiveRing{AsVarLike(initializer->args_[vector ? 0 : 1]).get(), id, depth, bytes};
}

std::unordered_set<const Stmt*> FindC2VSlotReuseFences(const StmtPtr& body, bool emit_tile_addr) {
  C2VReceiveSites ir;
  ir.VisitStmt(body);
  // Static flags take over scheduling for the entire function in PTOAS.
  // Dynamic event operands leave automatic scheduling enabled.
  if (ir.has_static_flags) {
    return {};
  }
  const ReceiveRing unknown;
  const auto ring_for = [&](int id) -> const ReceiveRing& {
    const auto it = ir.rings.find(id);
    return it == ir.rings.end() ? unknown : it->second;
  };
  const bool may_alias_all = MayAliasOtherRings(ir, emit_tile_addr);
  const auto reserve_for = [&](const C2VReceiveSite& site) {
    return may_alias_all ? nullptr : ring_for(site.pipe_id).address;
  };
  std::map<const Var*, LocalSlotHistory> histories;
  for (const auto& site : ir.sites) {
    histories[reserve_for(site)].Include(site, may_alias_all ? unknown : ring_for(site.pipe_id));
  }
  for (const auto& site : ir.sites) {
    histories.at(reserve_for(site)).ObservePeriod(site);
  }

  // TFREE does not complete a tile read on A2/A3. The local index is the
  // number of pops modulo depth regardless of the number of outstanding
  // borrow markers. Count all branches as a conservative upper bound, and
  // assume a loop can wrap. Stock PTOAS sees the dependence at a recurrent
  // single static site because its tile descriptor is the same every time.
  std::unordered_set<const Stmt*> fences;
  size_t last_drain = 0;
  for (const auto& site : ir.sites) {
    auto& history = histories.at(reserve_for(site));
    if (history.NeedsFence(site, ir.early_exit_loops) &&
        (may_alias_all || history.shared_counters || !history.PreviousReaderDrained(site, last_drain))) {
      fences.insert(site.stmt);
      last_drain = site.position;
    }
    history.Advance(site);
  }
  return fences;
}

AutomaticPipeSetup BuildAutomaticPipeSetup(const std::string& func_name, const std::string& aic_name,
                                           const std::string& aiv_name, const std::vector<StmtPtr>& aic_stmts,
                                           const std::vector<StmtPtr>& aiv_stmts,
                                           std::optional<int> slot_num_override,
                                           std::optional<int> local_slot_num_override,
                                           bool explicit_c2v_layout, const Span& span) {
  CrossCorePipeMetadata aic_metadata;
  CollectCrossCorePipeMetadata(aic_stmts, aic_metadata);
  CrossCorePipeMetadata aiv_metadata;
  CollectCrossCorePipeMetadata(aiv_stmts, aiv_metadata);
  CrossCorePipeMetadata combined = MergeCrossCorePipeMetadata(aic_metadata, aiv_metadata);

  if (!combined.HasCrossCoreOps() || aic_metadata.HasAnySetup() || aiv_metadata.HasAnySetup()) {
    return {};
  }

  const int dir_mask = BuildDirMask(combined);
  std::optional<AccPushEpilogue> epilogue;
  const auto& layouts = combined.c2v.acc_push_layouts;
  if (explicit_c2v_layout && combined.c2v.has_acc_push &&
      PassContext::CurrentBackend()
          ->RequireExtension<backend::AscendCrossCoreSpec>()
          .supports_c2v_fixpipe_epilogue) {
    CHECK_SPAN(layouts.size() == 1 && !layouts.count("unsupported"), span)
        << "Automatic C2V pipe requires one consistent supported physical consumer layout; "
           "use separate explicit pipe ids for different layouts";
    CHECK_SPAN(dir_mask == 1 && !combined.c2v.has_non_acc_push && !combined.c2v.has_nonzero_split, span)
        << "Explicit C2V column-major/fractal layout requires an Acc-only C2V pipe with split=0; "
           "use explicit separate pipes or row-major move plus a real transpose";
    if (layouts.count("nz2nz") && combined.c2v.non_fp32_acc_push) {
      CHECK_SPAN(false, span) << "Automatic C2V NZ2NZ requires an FP32 accumulator, got "
                              << combined.c2v.non_fp32_acc_push->ToString()
                              << ". Use an unboxed ND or DN move";
    }
    epilogue = AccPushEpilogue{{"layout", *layouts.begin()}, {"quant", "no_convert"}, {"relu", "no_relu"}};
  }
  auto common_slot_size = GetCommonSlotSizeBytes(combined);
  if (dir_mask == 0 || !common_slot_size.has_value()) {
    return {};
  }

  // Always emit the transport depth, avoiding PTOAS's different implicit default.
  // Local storage follows it unless the supporting backend receives an explicit
  // local depth. GM allocation continues to consume only the transport signature.
  if (slot_num_override.has_value()) {
    INTERNAL_CHECK_SPAN(slot_num_override.value() > 0, span)
        << "Cross-core slot_num override must be positive: " << slot_num_override.value();
  }
  const int effective_slot_num = slot_num_override.value_or(kDefaultAutoPipeSlotNum);
  if (local_slot_num_override.has_value()) {
    // Keep allocation and both peer initializers in agreement. Merely shrinking
    // reserve_buffer would leave PTOAS indexing at the full transport depth.
    CHECK_SPAN(PassContext::CurrentBackend()
                   ->RequireExtension<backend::AscendCrossCoreSpec>()
                   .supports_local_pipe_depth,
               span)
        << "pl.cross_core_slot(local_slot_num=...) is only supported on A2/A3; "
           "omit local_slot_num on A5";
    CHECK_SPAN(*local_slot_num_override > 0 && *local_slot_num_override <= effective_slot_num, span)
        << "Cross-core local_slot_num (" << *local_slot_num_override << ") must be positive and <= slot_num ("
        << effective_slot_num << ")";
  }
  const int local_depth = local_slot_num_override.value_or(effective_slot_num);
  ConsumerFifo aic_fifo;
  ConsumerFifo aiv_fifo;
  const int required_slot_num =
      std::max(RequiredConsumerDepth(aic_stmts, core_affinity::CoreSide::AIC, aic_fifo),
               RequiredConsumerDepth(aiv_stmts, core_affinity::CoreSide::AIV, aiv_fifo));
  CHECK_SPAN(effective_slot_num >= required_slot_num, span)
      << "Automatic cross-core pipe slot_num=" << effective_slot_num << " is insufficient for "
      << required_slot_num
      << " simultaneously retained popped tiles; set cross_core_slot(slot_num=" << required_slot_num
      << ") or place/consume each gathered tile before gathering the next.";
  CHECK_SPAN(local_depth >= required_slot_num, span)
      << "Automatic cross-core pipe local_slot_num=" << local_depth << " is insufficient for "
      << required_slot_num
      << " simultaneously retained popped tiles; increase local_slot_num or place/consume "
         "each gathered tile before gathering the next.";
  // Bound-check the slot size before multiplying so an oversized inferred size
  // can't overflow the int64 buffer_size computation.
  const int64_t slot_size_i64 = common_slot_size.value();
  INTERNAL_CHECK_SPAN(slot_size_i64 >= 0 && slot_size_i64 <= std::numeric_limits<int>::max(), span)
      << "Cross-core slot_size out of range: " << slot_size_i64;
  const int slot_size_bytes = static_cast<int>(slot_size_i64);
  const int64_t buffer_size = slot_size_i64 * local_depth;
  AutomaticPipeSetup setup;

  std::shared_ptr<Var> aic_v2c_reserve_var;
  std::shared_ptr<Var> aic_c2v_import_var;
  std::shared_ptr<Var> aiv_c2v_reserve_var;
  std::shared_ptr<Var> aiv_v2c_import_var;

  auto zero_i32 = [&]() { return std::make_shared<ConstInt>(0, DataType::INT32, span); };
  auto var_as_expr = [](const std::shared_ptr<Var>& v) -> ExprPtr {
    return std::static_pointer_cast<const Expr>(v);
  };

  if (dir_mask & core_affinity::kDirMaskV2C) {
    const auto v2c_name = BuildPipeBufferName(func_name, core_affinity::PipeDirection::V2C);
    auto v2c_reserve = CreateReserveBuffer(v2c_name, buffer_size, span);
    aic_v2c_reserve_var = std::make_shared<Var>(v2c_name, v2c_reserve->GetType(), span);
    setup.aic_stmts.push_back(std::make_shared<AssignStmt>(aic_v2c_reserve_var, v2c_reserve, span));
    auto v2c_import = CreateImportPeerBuffer(v2c_name, aic_name, span);
    aiv_v2c_import_var = std::make_shared<Var>(v2c_name + "_import", v2c_import->GetType(), span);
    setup.aiv_stmts.push_back(std::make_shared<AssignStmt>(aiv_v2c_import_var, v2c_import, span));
  }

  if (dir_mask & core_affinity::kDirMaskC2V) {
    const auto c2v_name = BuildPipeBufferName(func_name, core_affinity::PipeDirection::C2V);
    auto c2v_reserve = CreateReserveBuffer(c2v_name, buffer_size, span);
    aiv_c2v_reserve_var = std::make_shared<Var>(c2v_name, c2v_reserve->GetType(), span);
    setup.aiv_stmts.push_back(std::make_shared<AssignStmt>(aiv_c2v_reserve_var, c2v_reserve, span));
    auto c2v_import = CreateImportPeerBuffer(c2v_name, aiv_name, span);
    aic_c2v_import_var = std::make_shared<Var>(c2v_name + "_import", c2v_import->GetType(), span);
    setup.aic_stmts.push_back(std::make_shared<AssignStmt>(aic_c2v_import_var, c2v_import, span));
  }

  // AIC: c2v operand = import on Cube; v2c operand = reserve on Cube (matches PTO codegen order).
  const ExprPtr aic_c2v_arg = aic_c2v_import_var ? var_as_expr(aic_c2v_import_var) : ExprPtr(zero_i32());
  const ExprPtr aic_v2c_arg = aic_v2c_reserve_var ? var_as_expr(aic_v2c_reserve_var) : ExprPtr(zero_i32());
  // AIV: c2v operand = reserve on Vector; v2c operand = import on Vector.
  const ExprPtr aiv_c2v_arg = aiv_c2v_reserve_var ? var_as_expr(aiv_c2v_reserve_var) : ExprPtr(zero_i32());
  const ExprPtr aiv_v2c_arg = aiv_v2c_import_var ? var_as_expr(aiv_v2c_import_var) : ExprPtr(zero_i32());

  setup.aic_stmts.push_back(std::make_shared<EvalStmt>(
      CreateInitializePipe(core_affinity::CoreSide::AIC, dir_mask, slot_size_bytes, aic_c2v_arg, aic_v2c_arg,
                           effective_slot_num, local_slot_num_override, span, epilogue),
      span));
  setup.aiv_stmts.push_back(std::make_shared<EvalStmt>(
      CreateInitializePipe(core_affinity::CoreSide::AIV, dir_mask, slot_size_bytes, aiv_c2v_arg, aiv_v2c_arg,
                           effective_slot_num, local_slot_num_override, span, epilogue),
      span));

  return setup;
}

std::vector<StmtPtr> PrependPipeSetup(const std::vector<StmtPtr>& prologue,
                                      const std::vector<StmtPtr>& body) {
  if (prologue.empty()) return body;
  std::vector<StmtPtr> result;
  result.reserve(prologue.size() + body.size());
  result.insert(result.end(), prologue.begin(), prologue.end());
  result.insert(result.end(), body.begin(), body.end());
  return result;
}

std::string FormatObservedSlotSizes(const std::vector<int64_t>& slot_sizes) {
  std::string result;
  for (size_t i = 0; i < slot_sizes.size(); ++i) {
    if (i > 0) result += ", ";
    result += std::to_string(slot_sizes[i]);
  }
  return result;
}

}  // namespace cross_core_pipe
}  // namespace ir
}  // namespace pypto
