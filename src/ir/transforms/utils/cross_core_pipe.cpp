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
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/common/backend.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/acc_push_epilogue.h"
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
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/core_side_ops.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/per_kernel_memory_planner.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/wrapper_call_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto {
namespace ir {
namespace cross_core_pipe {

namespace {

const auto& FlattenBody = transform_utils::FlattenToStmts;
constexpr int kAutoPipeId = 0;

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
    const auto call = transform_utils::GetCallFromStmt(stmt);
    if (call && !op_predicates::IsGmFifoEntryOp(call)) {
      if (IsOp(call, core_side_ops::TPopOp(side))) {
        auto assign = As<AssignStmt>(stmt);
        INTERNAL_CHECK_SPAN(assign, stmt->span_) << "Internal error: tpop must bind a tile";
        fifo.pops.push_back(assign->var_.get());
        peak = std::max(peak, static_cast<int>(fifo.pops.size() - fifo.next_free));
      } else if (IsOp(call, core_side_ops::TFreeOp(side))) {
        auto tile = call->args_.empty() ? nullptr : AsVarLike(call->args_[0]);
        CHECK_SPAN(tile && fifo.next_free < fifo.pops.size() && fifo.pops[fifo.next_free] == tile.get(),
                   stmt->span_)
            << "Automatic cross-core pipe requires FIFO release order; a retained earlier tile "
               "must be consumed before a later gathered tile is released.";
        ++fifo.next_free;
      }
    }
    if (auto control = As<ControlFlowStmt>(stmt)) {
      control->ForEachBody([&](const ControlFlowBodyPtr& body) { visit_body(body->stmts_); });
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

void RecordTileSlotSize(PipeDirectionMetadata& metadata, const TypePtr& type) {
  metadata.has_ops = true;
  if (auto size = TryGetTileSlotSizeBytes(type)) {
    metadata.slot_size_bytes = std::max(metadata.slot_size_bytes.value_or(0), *size);
  }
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

namespace {

struct GmPipeContract {
  CallPtr init;
  // dtype, full slot rows, columns, split (an AIV describes only its own rows).
  std::optional<std::tuple<DataType, int64_t, int64_t, int>> entry_layout;
};
using GmPipeContracts = std::map<int, GmPipeContract>;

DataType GetGmRingDtype(const CallPtr& init) {
  const auto slots = AsTensorTypeLike(init->args_.front()->GetType());
  INTERNAL_CHECK_SPAN(slots, init->span_) << "GM FIFO initializer requires a tensor";
  return slots->dtype_;
}

void CheckGmRingConfig(const CallPtr& first, const CallPtr& next, int id) {
  const auto first_dtype = GetGmRingDtype(first);
  const auto next_dtype = GetGmRingDtype(next);
  CHECK_SPAN(first_dtype == next_dtype, next->span_)
      << "GM FIFO pipe " << id << " requires matching gm_slot_tensor dtype, got "
      << DataTypeToString(first_dtype) << " and " << DataTypeToString(next_dtype);
  const int direction = first->GetKwarg<int>("dir_mask");
  CHECK_SPAN(next->GetKwarg<int>("dir_mask") == direction, next->span_)
      << "GM FIFO pipe " << id << " requires matching dir_mask";
  CHECK_SPAN(first->GetKwarg<int>("slot_size") == next->GetKwarg<int>("slot_size"), next->span_)
      << "GM FIFO pipe " << id << " requires matching slot_size";
  const int implicit_slots = GetPtoasImplicitSlotNum(direction);
  CHECK_SPAN(
      first->GetKwarg<int>("slot_num", implicit_slots) == next->GetKwarg<int>("slot_num", implicit_slots),
      next->span_)
      << "GM FIFO pipe " << id << " requires matching effective slot_num";
  CHECK_SPAN(first->GetKwarg<bool>("nosplit", false) == next->GetKwarg<bool>("nosplit", false), next->span_)
      << "GM FIFO pipe " << id << " requires matching nosplit";
}

class GmPipeContractCollector : public IRVisitor {
 public:
  explicit GmPipeContractCollector(FunctionType core) : core_(core) {}

  GmPipeContracts Collect(const StmtPtr& body, const ProgramPtr& program) {
    VisitStmt(body);
    if (!entries_.empty() && !transposed_reads_.empty()) {
      std::vector<ExprPtr> sources;
      sources.reserve(transposed_reads_.size());
      for (const auto& read : transposed_reads_) sources.push_back(read->args_[1]);
      const auto origins =
          return_lineage::TraceExprsToParamIndices(sources, body, entries_, program, 0, true);
      for (size_t i = 0; i < origins.size(); ++i) {
        CHECK_SPAN(!origins[i].has_value(), transposed_reads_[i]->span_)
            << "tile.gather_row with transpose=True cannot read a GM FIFO entry; use transpose=False";
      }
    }
    return std::move(pipes_);
  }

 private:
  void VisitStmt_(const AssignStmtPtr& op) override {
    const auto call = As<Call>(op->value_);
    if (op_predicates::IsGmFifoEntryOp(call) && AsTensorTypeLike(call->GetType())) {
      entries_.push_back(op->var_);
    }
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    auto incoming = initialized_;
    VisitExpr(op->condition_);
    VisitControlFlowBody(op->then_body_);
    incoming.swap(initialized_);
    VisitControlFlowBody(op->else_body_);
    std::set<int> on_both_paths;
    std::set_intersection(incoming.begin(), incoming.end(), initialized_.begin(), initialized_.end(),
                          std::inserter(on_both_paths, on_both_paths.end()));
    initialized_.swap(on_both_paths);
  }

  void VisitStmt_(const ForStmtPtr& op) override {
    ++loop_depth_;
    IRVisitor::VisitStmt_(op);
    --loop_depth_;
  }
  void VisitStmt_(const WhileStmtPtr& op) override {
    ++loop_depth_;
    IRVisitor::VisitStmt_(op);
    --loop_depth_;
  }

  void VisitExpr_(const CallPtr& call) override {
    IRVisitor::VisitExpr_(call);
    if (IsOp(call, "tile.gather_row") && call->GetKwarg<bool>("transpose", false)) {
      transposed_reads_.push_back(call);
    }
    if (op_predicates::IsInitializePipe(call) && !op_predicates::IsTilePipeInitializer(call)) {
      const int id = call->GetKwarg<int>("id", 0);
      CHECK_SPAN(loop_depth_ == 0, call->span_)
          << "Initialize GM FIFO pipe " << id << " outside the transfer loop";
      CHECK_SPAN(initialized_.insert(id).second, call->span_)
          << "GM FIFO pipe " << id << " is already initialized";
      auto& pipe = pipes_[id];
      if (pipe.init) CheckGmRingConfig(pipe.init, call, id);
      pipe.init = call;
      return;
    }
    // Operand-only TFREE inherits its id from TPOP later in the pipeline.
    if (!op_predicates::IsGmFifoEntryOp(call) || (op_predicates::IsTFree(call) && !call->HasKwarg("id"))) {
      return;
    }
    const int id = call->GetKwarg<int>("id", 0);
    CHECK_SPAN(initialized_.count(id), call->span_)
        << call->op_->name_ << " requires a dominating gm_slot_tensor initializer for pipe " << id;
    const auto type = AsTensorTypeLike(call->GetType());
    if (!type) return;
    CHECK_SPAN(type->shape_.size() == 2, call->span_) << "GM FIFO entry requires a static 2D shape";
    auto& pipe = pipes_.at(id);
    const auto ring_dtype = GetGmRingDtype(pipe.init);
    CHECK_SPAN(type->dtype_ == ring_dtype, call->span_)
        << "GM FIFO pipe " << id << " entry dtype " << DataTypeToString(type->dtype_)
        << " must match gm_slot_tensor dtype " << DataTypeToString(ring_dtype);
    const auto rows = TryGetNonNegativeConstInt(type->shape_[0]);
    const auto cols = TryGetNonNegativeConstInt(type->shape_[1]);
    const int split = call->GetKwarg<int>("split", 0);
    const int lanes = core_ == FunctionType::AIV && split == 1 ? 2 : 1;
    CHECK_SPAN(rows && cols && *rows > 0 && *cols > 0 && *rows <= std::numeric_limits<int64_t>::max() / lanes,
               call->span_)
        << "GM FIFO entry requires positive static dimensions within the slot extent";
    const auto layout = std::make_tuple(type->dtype_, *rows * lanes, *cols, split);
    auto& saved = pipe.entry_layout;
    CHECK_SPAN(!saved || *saved == layout, call->span_)
        << "GM FIFO pipe " << id << " requires matching entry dtype, shape and split";
    saved = layout;
  }

  FunctionType core_;
  int loop_depth_ = 0;
  std::set<int> initialized_;
  GmPipeContracts pipes_;
  std::vector<VarPtr> entries_;
  std::vector<CallPtr> transposed_reads_;
};

}  // namespace

void ValidateGmFifoContracts(const ProgramPtr& program) {
  std::map<std::string, GmPipeContracts> kernels;
  for (const auto& [name, func] : program->functions_) {
    if (!func->body_ || func->HasAttr(kAttrExternalSource) ||
        (func->func_type_ != FunctionType::AIC && func->func_type_ != FunctionType::AIV)) {
      continue;
    }
    kernels.emplace(name->name_, GmPipeContractCollector(func->func_type_).Collect(func->body_, program));
  }
  for (const auto& [name, func] : program->functions_) {
    if (func->func_type_ != FunctionType::Group) continue;
    const auto peers = FindGroupCallees(func, program);
    const auto aic = kernels.find(peers.aic_name);
    const auto aiv = kernels.find(peers.aiv_name);
    if (aic == kernels.end() || aiv == kernels.end()) continue;
    CHECK_SPAN(aic->second.size() == aiv->second.size(), func->span_)
        << "GM FIFO peers in " << name->name_ << " must initialize the same pipe IDs";
    for (const auto& [id, pipe] : aic->second) {
      const auto peer = aiv->second.find(id);
      CHECK_SPAN(peer != aiv->second.end(), pipe.init->span_) << "GM FIFO peer is missing pipe " << id;
      CheckGmRingConfig(pipe.init, peer->second.init, id);
      CHECK_SPAN(
          !pipe.entry_layout || !peer->second.entry_layout || pipe.entry_layout == peer->second.entry_layout,
          pipe.init->span_)
          << "GM FIFO peers on pipe " << id << " require matching entry dtype, shape and split";
    }
  }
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
  return func_name + ((direction == core_affinity::PipeDirection::C2V) ? "::pipe_0_c2v" : "::pipe_0_v2c");
}

CallPtr CreatePipeAlloc(MemorySpace space, int64_t size_bytes, const std::string& shared_id, bool is_remote,
                        const std::optional<std::string>& peer_func, const std::optional<int>& fixed_base,
                        const Span& span) {
  INTERNAL_CHECK_SPAN(size_bytes >= 0, span)
      << "Cross-core pipe alloc size must be non-negative: " << size_bytes;
  auto space_expr = std::make_shared<ConstInt>(static_cast<int64_t>(space), DataType::INDEX, span);
  auto size_expr = std::make_shared<ConstInt>(size_bytes, DataType::INDEX, span);
  std::vector<std::pair<std::string, std::any>> kwargs = {{"pinned", true}, {"shared_id", shared_id}};
  if (is_remote) kwargs.emplace_back("is_remote", true);
  if (peer_func && !peer_func->empty()) kwargs.emplace_back("peer_func", *peer_func);
  if (fixed_base.has_value()) kwargs.emplace_back("fixed_base", *fixed_base);
  return OpRegistry::GetInstance().Create("tile.alloc", {space_expr, size_expr}, kwargs, span);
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

namespace {

void RecordTileTransfer(const CallPtr& call, const AssignStmtPtr& assign, CrossCorePipeMetadata& metadata) {
  if (IsOp(call, "tile.tpush_to_aiv") && call->args_.size() == 1) {
    RecordTileSlotSize(metadata.c2v, call->args_[0]->GetType());
    auto tile = As<TileType>(call->args_[0]->GetType());
    const bool acc = tile && tile->memory_space_ == MemorySpace::Acc;
    metadata.c2v.has_acc_push |= acc;
    if (acc && tile->dtype_ != DataType::FP32) metadata.c2v.non_fp32_acc_push = tile->dtype_;
    metadata.c2v.has_non_acc_push |= !acc;
    metadata.c2v.has_nonzero_split |= call->GetKwarg<int>("split", 0) != 0;
  } else if (IsOp(call, "tile.tpush_to_aic") && !call->args_.empty()) {
    RecordTileSlotSize(metadata.v2c, call->args_[0]->GetType());
  } else if (IsOp(call, "tile.tpop_from_aiv") && assign) {
    RecordTileSlotSize(metadata.v2c, assign->var_->GetType());
  } else if (IsOp(call, "tile.tpop_from_aic") && assign) {
    RecordTileSlotSize(metadata.c2v, assign->var_->GetType());
    auto tile = As<TileType>(assign->var_->GetType());
    if (tile) {
      const auto order = tile_view_semantics::GetEffectiveTileLayout(*tile);
      std::string layout = "unsupported";
      if (order.IsND()) layout = "nz2nd";
      if (order.IsDN()) layout = "nz2dn";
      if (order.IsNZ()) layout = "nz2nz";
      metadata.c2v.acc_push_layouts.insert(layout);
    }
    metadata.c2v.has_nonzero_split |= call->GetKwarg<int>("split", 0) != 0;
  }
}

struct PipeMetadataCollector {
  CrossCorePipes& pipes;
  bool has_reserve = false;
  bool has_import = false;
  bool has_explicit_setup = false;

  void Visit(const std::vector<StmtPtr>& stmts, bool top_level) {
    for (const auto& stmt : stmts) {
      if (auto control = As<ControlFlowStmt>(stmt)) {
        control->ForEachBody([&](const ControlFlowBodyPtr& body) { Visit(body->stmts_->stmts_, false); });
        continue;
      }
      const auto call = transform_utils::GetCallFromStmt(stmt);
      if (!call) continue;
      if (IsOp(call, "system.reserve_buffer")) {
        has_explicit_setup = true;
        has_reserve |= top_level;
      } else if (IsOp(call, "system.import_peer_buffer")) {
        has_explicit_setup = true;
        has_import |= top_level;
      } else if (IsOp(call, "tile.alloc") && call->HasKwarg("shared_id")) {
        if (call->GetKwarg<bool>("is_remote", false)) {
          has_import |= top_level;
        } else {
          has_reserve |= top_level;
        }
      } else if (op_predicates::IsInitializePipe(call)) {
        has_explicit_setup = true;
        auto& pipe = pipes[call->GetKwarg<int>("id", 0)];
        if (!op_predicates::IsTilePipeInitializer(call)) {
          pipe.has_gm_initializer = true;
          continue;
        }
        pipe.has_tile_initializer = true;
        if (top_level && !pipe.HasCrossCoreOps()) {
          auto& mask = IsOp(call, "system.aic_initialize_pipe") ? pipe.aic_dir_mask : pipe.aiv_dir_mask;
          mask |= call->GetKwarg<int>("dir_mask", 0);
        }
      } else if ((op_predicates::IsTPush(call) || op_predicates::IsTPop(call)) &&
                 !op_predicates::IsGmFifoEntryOp(call)) {
        auto& pipe = pipes[call->GetKwarg<int>("id", 0)];
        // Buffer declarations have no pipe ID. Snapshot visibility at this ID's first use.
        if (!pipe.HasCrossCoreOps()) {
          pipe.first_transfer = call;
          pipe.has_reserve_buffer = has_reserve;
          pipe.has_import_peer_buffer = has_import;
        }
        RecordTileTransfer(call, As<AssignStmt>(stmt), pipe);
      }
    }
  }
};

}  // namespace

void CollectCrossCorePipeMetadata(const std::vector<StmtPtr>& stmts, CrossCorePipes& pipes) {
  PipeMetadataCollector{pipes}.Visit(stmts, true);
}

std::pair<ReturnStmtPtr, ReturnStmtPtr> TerminalPeerLaneReturns(const FunctionPtr& function) {
  if (function->func_type_ != FunctionType::AIV || !function->GetAttr<bool>(kAttrDualAivDispatch)) {
    return {};
  }
  const auto statements = transform_utils::FlattenToStmts(function->body_);
  const auto branch = statements.empty() ? nullptr : As<IfStmt>(statements.back());
  if (!branch || !branch->HasElse() || !branch->return_vars_.empty()) {
    return {};
  }
  const auto tail_return = [](const StmtPtr& arm) -> ReturnStmtPtr {
    const auto body = transform_utils::FlattenToStmts(arm);
    return body.empty() ? nullptr : As<ReturnStmt>(body.back());
  };
  const auto then_return = tail_return(branch->then_body_->stmts_);
  const auto else_return = tail_return(branch->else_body_->stmts_);
  if (!then_return || !else_return || then_return->value_ != else_return->value_) {
    return {};
  }
  return {then_return, else_return};
}

// InjectGMPipeBuffer appends a rank-one FP32 Out formal. Its extent is an
// ABI placeholder; orchestration derives the byte footprint from the pipe initializers.
bool IsGMPipeWorkspaceParameter(const Function& function, std::size_t index) {
  const auto& param = function.params_[index];
  const auto type = As<TensorType>(param->GetType());
  return param->name_hint_ == "__gm_pipe_buffer" &&
         function.param_directions_[index] == ParamDirection::Out && type && type->dtype_ == DataType::FP32 &&
         type->shape_.size() == 1 && transform_utils::EvalConstInt(type->shape_.front()) == 1;
}

std::string SanitizePtoIdentifier(const std::string& raw) {
  constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(raw.size());
  for (size_t i = 0; i < raw.size(); ++i) {
    const auto c = static_cast<unsigned char>(raw[i]);
    // Escape a literal "_x" prefix as well, so e.g. ":" and "_x3a" cannot alias.
    if ((c == '_' && (i + 1 == raw.size() || raw[i + 1] != 'x')) || (c >= 'a' && c <= 'z') ||
        (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) {
      out.push_back(static_cast<char>(c));
    } else {
      out += "_x";
      out.push_back(kHex[c >> 4]);
      out.push_back(kHex[c & 15]);
    }
  }
  return out;
}

bool IsNativePeerSetup(const CallPtr& call) {
  return IsOp(call, "system.reserve_buffer") || IsOp(call, "system.import_peer_buffer") ||
         IsOp(call, "system.aic_initialize_pipe") || IsOp(call, "system.aiv_initialize_pipe");
}

bool IsBufferPeerOperation(const CallPtr& call) {
  return IsOp(call, "buffer.peer_reserve") || IsOp(call, "buffer.peer_reserve_addr") ||
         IsOp(call, "buffer.peer_push") || IsOp(call, "buffer.peer_pop") || IsOp(call, "buffer.peer_free");
}

std::optional<ReceiveRing> GetReceiveRing(const CallPtr& initializer,
                                          core_affinity::PipeDirection direction) {
  if (!op_predicates::IsTilePipeInitializer(initializer) || initializer->args_.size() != 2) {
    return std::nullopt;
  }
  const int mask = initializer->GetKwarg<int>("dir_mask", 0);
  const int supported = core_affinity::kDirMaskC2V | core_affinity::kDirMaskV2C;
  if ((mask & ~supported) != 0 || (mask & static_cast<int>(direction)) == 0) return std::nullopt;
  const int slots = initializer->GetKwarg<int>("slot_num", GetPtoasImplicitSlotNum(mask));
  const int local_slots = initializer->GetKwarg<int>("local_slot_num", slots);
  const int bytes = initializer->GetKwarg<int>("slot_size", 0);
  const int id = initializer->GetKwarg<int>("id", 0);
  if (id < 0 || local_slots <= 0 || local_slots > slots || bytes <= 0) return std::nullopt;

  const bool c2v = direction == core_affinity::PipeDirection::C2V;
  const auto* context = PassContext::Current();
  const auto* backend = context ? context->TryGetBackend() : nullptr;
  const auto* cc = backend ? backend->GetExtension<backend::AscendCrossCoreSpec>() : nullptr;
  int depth = local_slots;
  if (cc && c2v) {
    depth = backend::GetAscendC2VConsumerRingSlotCount(*cc, slots, local_slots);
  } else if (cc && !cc->supports_local_pipe_depth) {
    depth = slots;
  }
  return ReceiveRing{AsVarLike(initializer->args_[c2v ? 0 : 1]).get(), id, depth, bytes};
}

std::optional<ReceiveRing> GetReceiveRing(const CallPtr& initializer) {
  const auto direction = IsOp(initializer, "system.aiv_initialize_pipe") ? core_affinity::PipeDirection::C2V
                                                                         : core_affinity::PipeDirection::V2C;
  return GetReceiveRing(initializer, direction);
}

AutomaticPipeSetup BuildAutomaticPipeSetup(const std::string& func_name, const std::string& aic_name,
                                           const std::string& aiv_name, const std::vector<StmtPtr>& aic_stmts,
                                           const std::vector<StmtPtr>& aiv_stmts,
                                           std::optional<int> slot_num_override,
                                           std::optional<int> local_slot_num_override,
                                           bool explicit_c2v_layout, const Span& span) {
  CrossCorePipes pipes;
  PipeMetadataCollector aic{pipes};
  PipeMetadataCollector aiv{pipes};
  aic.Visit(aic_stmts, true);
  aiv.Visit(aiv_stmts, true);
  // Pipe setup is a kernel-wide choice. Diagnose a missing ring here, before the
  // two split functions report separate missing reserve/import operations.
  const bool manual = aic.has_explicit_setup || aiv.has_explicit_setup;
  for (const auto& [id, pipe] : pipes) {
    if (!pipe.first_transfer) continue;
    CHECK_SPAN(!pipe.has_gm_initializer, pipe.first_transfer->span_)
        << "GM FIFO on pipe id=" << id << " conflicts with Tile transfers. "
        << "Use distinct IDs and explicitly initialize both pipes.";
    if (pipe.has_tile_initializer) continue;
    CHECK_SPAN(!manual, pipe.first_transfer->span_)
        << "Tile pipe id=" << id << " is not initialized in kernel '" << func_name
        << "'. Explicit pipe setup disables automatic initialization for the entire kernel. "
        << (id == kAutoPipeId ? "pl.aiv_shard and pl.aic_gather use id=0. " : "")
        << "Call pl.aic_initialize_pipe and pl.aiv_initialize_pipe with id=" << id
        << " before the first transfer, or move the transfers to a separate kernel.";
    CHECK_SPAN(id == kAutoPipeId, pipe.first_transfer->span_)
        << "Automatic Tile pipe setup only supports id=0. Explicitly initialize pipe id=" << id
        << " on both AIC and AIV, or use the default pipe.";
  }
  if (manual || pipes.empty()) return {};
  const auto& combined = pipes.at(kAutoPipeId);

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
    const auto v2c_shared_id = BuildPipeBufferName(func_name, core_affinity::PipeDirection::V2C);
    const auto v2c_var_name = func_name + "_pipe_0_v2c";
    auto v2c_alloc = CreatePipeAlloc(MemorySpace::Mat, buffer_size, v2c_shared_id, false, std::nullopt,
                                     std::nullopt, span);
    aic_v2c_reserve_var = std::make_shared<Var>(v2c_var_name, v2c_alloc->GetType(), span);
    setup.aic_stmts.push_back(std::make_shared<AssignStmt>(aic_v2c_reserve_var, v2c_alloc, span));
    auto v2c_peer_alloc =
        CreatePipeAlloc(MemorySpace::Mat, buffer_size, v2c_shared_id, true, aic_name, std::nullopt, span);
    aiv_v2c_import_var = std::make_shared<Var>(v2c_var_name + "_peer", v2c_peer_alloc->GetType(), span);
    setup.aiv_stmts.push_back(std::make_shared<AssignStmt>(aiv_v2c_import_var, v2c_peer_alloc, span));
  }

  if (dir_mask & core_affinity::kDirMaskC2V) {
    const auto c2v_shared_id = BuildPipeBufferName(func_name, core_affinity::PipeDirection::C2V);
    const auto c2v_var_name = func_name + "_pipe_0_c2v";
    auto c2v_alloc = CreatePipeAlloc(MemorySpace::Vec, buffer_size, c2v_shared_id, false, std::nullopt,
                                     std::nullopt, span);
    aiv_c2v_reserve_var = std::make_shared<Var>(c2v_var_name, c2v_alloc->GetType(), span);
    setup.aiv_stmts.push_back(std::make_shared<AssignStmt>(aiv_c2v_reserve_var, c2v_alloc, span));
    auto c2v_peer_alloc =
        CreatePipeAlloc(MemorySpace::Vec, buffer_size, c2v_shared_id, true, aiv_name, std::nullopt, span);
    aic_c2v_import_var = std::make_shared<Var>(c2v_var_name + "_peer", c2v_peer_alloc->GetType(), span);
    setup.aic_stmts.push_back(std::make_shared<AssignStmt>(aic_c2v_import_var, c2v_peer_alloc, span));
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

}  // namespace cross_core_pipe
}  // namespace ir
}  // namespace pypto
