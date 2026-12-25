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

#include "src/codegen/pto/cross_core_emitter.h"

#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/common/backend.h"
#include "pypto/codegen/gm_pipe_layout.h"
#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/transform_utils.h"

namespace pypto::codegen {

using ir::As;
using ir::StmtPtr;
namespace transform_utils = ir::transform_utils;

CrossCoreEmitter::CrossCoreEmitter(PTOCodegen& cg) : cg_(cg) {}

void CrossCoreEmitter::Reset() {
  c2v_views_.clear();
  vec_reservations_.clear();
  c2v_buffers_.clear();
  vf_received_tiles_.clear();
  gm_slot_buffer_ssa_.clear();
  gm_slot_buffer_dtype_ = DataType::FP32;
  gm_slot_buffer_region_by_pipe_.clear();
  fifo_entries_.clear();
  global_entry_pipes_.clear();
  ctrl_pipes_.clear();
  c2v_payload_dtypes_.clear();
  c2v_byte_quant_pipes_.clear();
}

void CrossCoreEmitter::ResetModule() { gm_slot_buffer_offsets_.clear(); }

void CrossCoreEmitter::PrepareGMSlotBufferLayout(const ir::ProgramPtr& program) {
  std::map<std::pair<int, int>, int> slot_size_by_pipe;
  std::map<std::pair<int, int>, int> slot_count_by_pipe;

  std::function<void(const std::vector<StmtPtr>&)> scan_stmts;
  scan_stmts = [&](const std::vector<StmtPtr>& stmts) {
    for (const auto& stmt : stmts) {
      auto call = transform_utils::GetCallFromStmt(stmt);
      if (ir::op_predicates::IsTilePipeInitializer(call)) {
        const int pipe_id = call->GetKwarg<int>("id", 0);
        const int dir_mask = call->GetKwarg<int>("dir_mask", 0);
        const int slot_size = call->GetKwarg<int>("slot_size", 0);
        const int slot_num = call->GetKwarg<int>("slot_num", 0);
        if (dir_mask > 0 && slot_size > 0) {
          const auto key = std::make_pair(pipe_id, dir_mask);
          const int slot_count = gm_pipe::EffectiveSlotCount(dir_mask, slot_num);
          auto [nit, ninserted] = slot_count_by_pipe.emplace(key, slot_count);
          CHECK(ninserted || nit->second == slot_count)
              << "initialize_pipe for frontend pipe id " << pipe_id << " and dir_mask " << dir_mask
              << " uses inconsistent slot counts: " << nit->second << " and " << slot_count;
          auto [it, inserted] = slot_size_by_pipe.emplace(key, slot_size);
          CHECK(inserted || it->second == slot_size)
              << "initialize_pipe for frontend pipe id " << pipe_id << " and dir_mask " << dir_mask
              << " uses inconsistent slot_size values: " << it->second << " and " << slot_size;
        }
      }
      if (auto for_stmt = As<ir::ForStmt>(stmt)) {
        scan_stmts(for_stmt->body_->stmts_->stmts_);
      } else if (auto if_stmt = As<ir::IfStmt>(stmt)) {
        scan_stmts(if_stmt->then_body_->stmts_->stmts_);
        if (if_stmt->HasElse()) {
          scan_stmts(if_stmt->else_body_->stmts_->stmts_);
        }
      } else if (auto while_stmt = As<ir::WhileStmt>(stmt)) {
        scan_stmts(while_stmt->body_->stmts_->stmts_);
      }
    }
  };

  for (const auto& [gvar, func] : program->functions_) {
    (void)gvar;
    if (func->body_) {
      scan_stmts(transform_utils::FlattenToStmts(func->body_));
    }
  }

  // Each pipe's region must advance by its FULL footprint — both rings of a bidirectional pipe,
  // and an explicit slot_num where given — or the next pipe's base lands inside this one. This
  // has to stay in step with ComputeGMPipeWorkspaceElements, which sizes the whole workspace;
  // both derive it from gm_pipe_layout.h.
  int64_t byte_offset = 0;
  for (const auto& [key, slot_size] : slot_size_by_pipe) {
    gm_slot_buffer_offsets_[key] = byte_offset;
    const int dir_mask = key.second;
    CHECK(gm_pipe::SlotCountForDirMask(dir_mask) > 0)
        << "initialize_pipe has invalid dir_mask for GM slot buffer: " << dir_mask;
    auto num_it = slot_count_by_pipe.find(key);
    const int slot_count = num_it != slot_count_by_pipe.end() ? num_it->second : 0;
    const int64_t pipe_bytes = gm_pipe::FootprintBytes(dir_mask, slot_count, slot_size);
    CHECK(byte_offset <= std::numeric_limits<int64_t>::max() - pipe_bytes)
        << "GM slot buffer offset overflow while assigning frontend pipe id " << key.first;
    byte_offset += pipe_bytes;
  }
}

void CrossCoreEmitter::RecordGMSlotBufferSSA(const std::string& ssa, const DataType& dtype) {
  CHECK(dtype == DataType::FP32) << "__gm_pipe_buffer must use FP32 elements, got " << dtype.ToString();
  gm_slot_buffer_ssa_ = ssa;
  gm_slot_buffer_dtype_ = dtype;
}

std::string CrossCoreEmitter::GetGMSlotBufferSSA() const { return gm_slot_buffer_ssa_; }

std::string CrossCoreEmitter::GetGMSlotBufferSSAForPipe(int pipe_id, int dir_mask) {
  if (gm_slot_buffer_ssa_.empty()) {
    return "";
  }

  const auto key = std::make_pair(pipe_id, dir_mask);
  auto it = gm_slot_buffer_region_by_pipe_.find(key);
  if (it != gm_slot_buffer_region_by_pipe_.end()) {
    return it->second;
  }

  auto offset_it = gm_slot_buffer_offsets_.find(key);
  INTERNAL_CHECK(offset_it != gm_slot_buffer_offsets_.end())
      << "Internal error: missing GM slot buffer offset for frontend pipe id " << pipe_id << " and dir_mask "
      << dir_mask;
  const int64_t byte_offset = offset_it->second;

  std::string region_ssa = gm_slot_buffer_ssa_;
  if (byte_offset != 0) {
    const auto element_bytes = static_cast<int64_t>((gm_slot_buffer_dtype_.GetBit() + 7) / 8);
    CHECK(element_bytes > 0) << "Unsupported __gm_pipe_buffer dtype: " << gm_slot_buffer_dtype_.ToString();
    CHECK(byte_offset % element_bytes == 0)
        << "GM slot buffer byte offset must be aligned to " << gm_slot_buffer_dtype_.ToString()
        << " elements, got " << byte_offset;
    const int64_t elem_offset = byte_offset / element_bytes;
    std::string offset_ssa = cg_.GetOrEmitConstant(elem_offset, DataType::INDEX);
    region_ssa = cg_.NewTemp();
    const std::string elem_type = cg_.GetTypeString(gm_slot_buffer_dtype_);
    cg_.Emit(region_ssa + " = pto.addptr " + gm_slot_buffer_ssa_ + ", " + offset_ssa + " : <" + elem_type +
             ">, index -> <" + elem_type + ">");
  }

  gm_slot_buffer_region_by_pipe_[key] = region_ssa;
  return region_ssa;
}

void CrossCoreEmitter::RegisterFifoEntry(const ir::VarPtr& var, const std::string& ssa, int id, int split,
                                         bool producer) {
  const auto* spec = cg_.backend_->GetExtension<backend::AscendCrossCoreSpec>();
  const bool v2c = producer ? cg_.IsAIVFunction() : cg_.IsAICFunction();
  // PTO-ISA d5008d76's A5 V2C TALLOC applies a column offset to lane 1 for NOSPLIT.
  CHECK_SPAN(!(v2c && split == 0 && spec && spec->requires_row_split_v2c_gm_entry), var->span_)
      << "A5 V2C GM FIFO requires row split=1: the pinned TALLOC offsets lane 1 for split=0";
  cg_.BindTensorView(var, ssa);
  fifo_entries_.emplace(ssa, FifoEntry{id, split, producer});
}

void CrossCoreEmitter::CheckFifoEntry(const ir::CallPtr& op, const std::string& ssa, bool producer) const {
  const auto entry = fifo_entries_.find(ssa);
  CHECK_SPAN(entry != fifo_entries_.end() && entry->second.producer == producer, op->span_)
      << op->op_->name_ << " requires a GM descriptor from the matching " << (producer ? "TALLOC" : "TPOP");
  CHECK_SPAN(entry->second.pipe_id == op->GetKwarg<int>("id", 0) &&
                 entry->second.split == op->GetKwarg<int>("split", 0),
             op->span_)
      << op->op_->name_ << " must use the same pipe id and split as its GM FIFO entry";
}

bool CrossCoreEmitter::IsFifoEntryView(const std::string& view) const {
  return fifo_entries_.count(view) != 0;
}

bool CrossCoreEmitter::HasFifoEntries() const { return !fifo_entries_.empty(); }

std::string CrossCoreEmitter::ResolveCtrlPipe(const ir::CallPtr& op) {
  const int id = op->GetKwarg<int>("id", 0);
  if (ir::IsOp(op, "system.initialize_ctrl_pipe")) {
    CtrlPipe pipe{cg_.NewNamedTemp("ctrl_pipe"), op->GetKwarg<int>("dir_mask") == 8};
    CHECK_SPAN(ctrl_pipes_.emplace(id, pipe).second, op->span_) << "Duplicate control pipe id " << id;
    return pipe.ssa;
  }
  const auto it = ctrl_pipes_.find(id);
  CHECK_SPAN(it != ctrl_pipes_.end(), op->span_) << "Missing initialize_ctrl_pipe for id " << id;
  const bool requires_cube = ir::IsOp(op, "system.ctrl_push") == it->second.cube_producer;
  CHECK_SPAN(requires_cube ? cg_.IsAICFunction() : cg_.IsAIVFunction(), op->span_)
      << op->op_->name_ << " requires the " << (requires_cube ? "AIC" : "AIV") << " endpoint";
  return it->second.ssa;
}

void CrossCoreEmitter::RegisterGlobalEntryPipe(int id, const ir::CallPtr& init) {
  global_entry_pipes_[id] = init;
}

ir::CallPtr CrossCoreEmitter::GetGlobalEntryPipe(int id) const {
  const auto it = global_entry_pipes_.find(id);
  return it == global_entry_pipes_.end() ? nullptr : it->second;
}

void CrossCoreEmitter::RecordVecReservation(const std::string& handle, int base, int size) {
  vec_reservations_[handle] = {base, static_cast<int64_t>(base) + size};
}

void CrossCoreEmitter::RecordC2VByteQuantPipe(int pipe_id) { c2v_byte_quant_pipes_.insert(pipe_id); }

bool CrossCoreEmitter::IsC2VByteQuantPipe(int pipe_id) const { return c2v_byte_quant_pipes_.count(pipe_id); }

void CrossCoreEmitter::RecordC2VPipeDtype(int pipe_id, DataType dtype) {
  c2v_payload_dtypes_.insert_or_assign(pipe_id, dtype);
}

std::optional<DataType> CrossCoreEmitter::GetC2VPipeDtype(int pipe_id) const {
  auto found = c2v_payload_dtypes_.find(pipe_id);
  if (found == c2v_payload_dtypes_.end()) {
    return std::nullopt;
  }
  return found->second;
}

void CrossCoreEmitter::RecordC2VBuffer(int pipe, const std::string& handle, int slot_size, int slot_count) {
  const auto it = vec_reservations_.find(handle);
  if (it != vec_reservations_.end() && slot_count > 0 &&
      static_cast<int64_t>(slot_size) * slot_count <= it->second.second - it->second.first) {
    c2v_buffers_[pipe] = {it->second, slot_size};
  } else {
    c2v_buffers_.erase(pipe);
  }
}

const CrossCoreEmitter::C2VView* CrossCoreEmitter::FindC2VView(const std::string& handle) const {
  auto it = c2v_views_.find(handle);
  return it == c2v_views_.end() ? nullptr : &it->second;
}

const CrossCoreEmitter::C2VBuffer* CrossCoreEmitter::FindC2VBuffer(int pipe) const {
  auto it = c2v_buffers_.find(pipe);
  return it == c2v_buffers_.end() ? nullptr : &it->second;
}

void CrossCoreEmitter::RegisterTpopView(const std::string& handle, int pipe) {
  c2v_views_[handle] = {handle, pipe, 0};
}

void CrossCoreEmitter::PropagateC2VView(const std::string& view_name, const std::string& source_name) {
  if (const auto* source = FindC2VView(source_name)) c2v_views_[view_name] = *source;
}

void CrossCoreEmitter::RecordC2VViewOffset(const std::string& subview_ssa, const std::string& parent_ssa,
                                           int64_t byte_offset) {
  const auto* parent = FindC2VView(parent_ssa);
  if (!parent || byte_offset > std::numeric_limits<int64_t>::max() - parent->byte_offset) return;
  c2v_views_[subview_ssa] = {parent->received, parent->pipe, parent->byte_offset + byte_offset};
}

void CrossCoreEmitter::MergeBranchC2VView(const std::string& name, const std::string& value,
                                          bool is_then_branch) {
  // Both branches must describe the same receive and physical window for VF address reconstruction.
  const auto* candidate = FindC2VView(value);
  if (is_then_branch && candidate) {
    c2v_views_[name] = *candidate;
  } else if (const auto* prior = FindC2VView(name);
             prior && (!candidate || prior->received != candidate->received ||
                       prior->byte_offset != candidate->byte_offset)) {
    c2v_views_.erase(name);
  }
}

void CrossCoreEmitter::ValidateVFC2VSynchronization(const ir::FunctionPtr& func, bool has_explicit_pipe_flags,
                                                    bool has_manual_buffer_tokens) const {
  if (!HasVFReceivedTiles()) return;
  CHECK_SPAN(!has_explicit_pipe_flags, func->span_)
      << "VF C2V capture requires automatic caller synchronization; explicit pipe flags disable it";
  // EVENT insertion still orders the GM store before TFREE in a caller with manual tokens.
  // The Buffer-ID allocator skips that caller, leaving the FIFO credit unprotected.
  CHECK_SPAN(
      !has_manual_buffer_tokens || !func->GetAttr<bool>(ir::cross_core_pipe::kAttrPtoasBufferIdSync, false),
      func->span_)
      << "VF C2V capture with manual buffer tokens requires sync_strategy=passes.AutoSyncStrategy.EVENT "
         "and ptoas_buffer_id_sync=False on both peers so PTOAS can order the FIFO release";
}

}  // namespace pypto::codegen
