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

#ifndef SRC_CODEGEN_PTO_CROSS_CORE_EMITTER_H_
#define SRC_CODEGEN_PTO_CROSS_CORE_EMITTER_H_

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>

#include "pypto/core/dtype.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/program.h"

namespace pypto::codegen {

class PTOCodegen;

// Tracks the shared GM workspace layout and each function's pipe and receive bindings.
class CrossCoreEmitter {
 public:
  explicit CrossCoreEmitter(PTOCodegen& cg);

  void Reset();
  void ResetModule();
  void PrepareGMSlotBufferLayout(const ir::ProgramPtr& program);
  void RecordGMSlotBufferSSA(const std::string& ssa, const DataType& dtype);
  [[nodiscard]] std::string GetGMSlotBufferSSA() const;
  [[nodiscard]] std::string GetGMSlotBufferSSAForPipe(int pipe_id, int dir_mask);

  void RegisterFifoEntry(const ir::VarPtr& var, const std::string& ssa, int id, int split, bool producer);
  void CheckFifoEntry(const ir::CallPtr& op, const std::string& ssa, bool producer) const;
  [[nodiscard]] bool IsFifoEntryView(const std::string& view) const;
  [[nodiscard]] bool HasFifoEntries() const;
  [[nodiscard]] std::string ResolveCtrlPipe(const ir::CallPtr& op);
  void RegisterGlobalEntryPipe(int id, const ir::CallPtr& init);
  [[nodiscard]] ir::CallPtr GetGlobalEntryPipe(int id) const;

  void RecordVecReservation(const std::string& handle, int base, int size);
  void RecordC2VBuffer(int pipe, const std::string& handle, int slot_size, int slot_count);
  void RecordC2VByteQuantPipe(int pipe_id);
  [[nodiscard]] bool IsC2VByteQuantPipe(int pipe_id) const;
  void RecordC2VPipeDtype(int pipe_id, DataType dtype);
  [[nodiscard]] std::optional<DataType> GetC2VPipeDtype(int pipe_id) const;

  struct C2VView {
    std::string received;
    int pipe;
    int64_t byte_offset;
  };
  struct C2VBuffer {
    std::pair<int64_t, int64_t> reservation;
    int slot_size;
  };

  void RegisterTpopView(const std::string& handle, int pipe);
  void PropagateC2VView(const std::string& view_name, const std::string& source_name);
  void RecordC2VViewOffset(const std::string& subview_ssa, const std::string& parent_ssa,
                           int64_t byte_offset);
  void MergeBranchC2VView(const std::string& name, const std::string& value, bool is_then_branch);
  [[nodiscard]] const C2VView* FindC2VView(const std::string& handle) const;
  [[nodiscard]] const C2VBuffer* FindC2VBuffer(int pipe) const;

  void MarkVFReceivedTile(const std::string& received) { vf_received_tiles_.insert(received); }
  [[nodiscard]] bool HasVFReceivedTiles() const { return !vf_received_tiles_.empty(); }
  [[nodiscard]] bool IsVFReceivedTile(const std::string& received) const {
    return vf_received_tiles_.count(received) != 0;
  }
  void ValidateVFC2VSynchronization(const ir::FunctionPtr& func, bool has_explicit_pipe_flags,
                                    bool has_manual_buffer_tokens) const;

 private:
  PTOCodegen& cg_;
  /// Byte offsets keyed by (pipe ID, direction mask). All functions in the module share this layout.
  std::map<std::pair<int, int>, int64_t> gm_slot_buffer_offsets_;

  /// Descriptor -> dominating receive and byte displacement within its slot.
  std::map<std::string, C2VView> c2v_views_;
  std::map<std::string, std::pair<int64_t, int64_t>> vec_reservations_;
  std::map<int, C2VBuffer> c2v_buffers_;
  std::set<std::string> vf_received_tiles_;
  std::string gm_slot_buffer_ssa_;
  DataType gm_slot_buffer_dtype_ = DataType::FP32;
  std::map<std::pair<int, int>, std::string> gm_slot_buffer_region_by_pipe_;
  struct FifoEntry {
    int pipe_id;
    int split;
    bool producer;
  };
  std::map<std::string, FifoEntry> fifo_entries_;
  struct CtrlPipe {
    std::string ssa;
    bool cube_producer;
  };
  std::map<int, CtrlPipe> ctrl_pipes_;
  std::map<int, ir::CallPtr> global_entry_pipes_;
  std::map<int, DataType> c2v_payload_dtypes_;
  std::set<int> c2v_byte_quant_pipes_;
};

}  // namespace pypto::codegen

#endif  // SRC_CODEGEN_PTO_CROSS_CORE_EMITTER_H_
