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

#ifndef PYPTO_IR_TRANSFORMS_UTILS_CROSS_CORE_PIPE_H_
#define PYPTO_IR_TRANSFORMS_UTILS_CROSS_CORE_PIPE_H_

#include <any>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/ir/acc_push_epilogue.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/program.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {
namespace cross_core_pipe {

/// The consumer address and physical local slot layout from a pipe initializer.
struct ReceiveRing {
  // Non-owning SSA identity of the address operand. A literal has no identity even with known geometry.
  const Var* address = nullptr;
  int pipe_id = 0;
  int local_slots = 1;
  int slot_bytes = 0;

  [[nodiscard]] int64_t StorageBytes() const { return int64_t{local_slots} * slot_bytes; }
};

/// Resolve either endpoint's ring, or the local consumer ring when no direction is specified.
std::optional<ReceiveRing> GetReceiveRing(const CallPtr& initializer, core_affinity::PipeDirection direction);
std::optional<ReceiveRing> GetReceiveRing(const CallPtr& initializer);

std::pair<ReturnStmtPtr, ReturnStmtPtr> TerminalPeerLaneReturns(const FunctionPtr& function);
bool IsGMPipeWorkspaceParameter(const Function& function, std::size_t index);
bool IsNativePeerSetup(const CallPtr& call);
bool IsBufferPeerOperation(const CallPtr& call);

struct PipeDirectionMetadata {
  bool has_ops = false;
  std::optional<int64_t> slot_size_bytes;
  // C2V consumer physical layouts, accumulated across nested scopes and peers.
  std::set<std::string> acc_push_layouts;
  bool has_acc_push = false;
  std::optional<DataType> non_fp32_acc_push;
  bool has_non_acc_push = false;
  bool has_nonzero_split = false;
};

struct CrossCorePipeMetadata {
  PipeDirectionMetadata c2v;
  PipeDirectionMetadata v2c;
  // The first Tile transfer provides the source location for missing setup.
  CallPtr first_transfer;
  bool has_tile_initializer = false;
  bool has_gm_initializer = false;
  // Only top-level Tile setup preceding the first transfer on this ID dominates it.
  int aic_dir_mask = 0;
  int aiv_dir_mask = 0;
  bool has_reserve_buffer = false;
  bool has_import_peer_buffer = false;

  [[nodiscard]] bool HasCrossCoreOps() const { return c2v.has_ops || v2c.has_ops; }
};

using CrossCorePipes = std::map<int, CrossCorePipeMetadata>;

struct AutomaticPipeSetup {
  std::vector<StmtPtr> aic_stmts;
  std::vector<StmtPtr> aiv_stmts;
};

inline constexpr auto kAttrPtoasBufferIdSync = "ptoas_buffer_id_sync";

struct PtoasPipeOptions {
  bool plan_memory = false;
  bool buffer_id_sync = false;
};

struct MixedPipePtoasOptions {
  PtoasPipeOptions aic;
  PtoasPipeOptions aiv;
};

std::vector<CallPtr> CollectPipeInitializers(const std::vector<StmtPtr>& stmts);

// Collect the module-wide requests for each core side before or after outlining.
MixedPipePtoasOptions CollectMixedPipePtoasOptions(const StmtPtr& body);

constexpr int kAutoBufferBase = -1;

/// Ring depth an automatically built cross-core pipe gets when the enclosing scope carries no
/// `pl.cross_core_slot(slot_num=N)`. Deep enough to double-buffer the cube<->vector handoff while
/// keeping the consumer-side ring (L1 for V2C, UB for C2V) affordable — the full-tile slots make a
/// deeper default overflow on-chip memory for most real tile shapes. `BuildAutomaticPipeSetup`
/// always emits this value explicitly on `initialize_pipe`, so it is a pypto policy number and is
/// deliberately independent of PTOAS's own fallback below.
constexpr int kDefaultAutoPipeSlotNum = 2;

/// Compile-time integer value of @p expr, or ``nullopt`` when it is not one
/// **or is negative**. The non-negative half of the contract is what the name
/// carries: callers here read tile shape dimensions and slot sizes, where a
/// negative is nonsense rather than a value to propagate. For the plain
/// signed reading, use ``transform_utils::EvalConstInt``, which this wraps.
std::optional<int64_t> TryGetNonNegativeConstInt(const ExprPtr& expr);
// Return the box half for a compact FP32 Acc row tail that A5 can divide at
// half its effective valid rows. Runtime valid row counts must be positive and even.
std::optional<int> GetA5C2VRowTailBoxStride(const TypePtr& type);
std::optional<int64_t> TryGetTileSlotSizeBytes(const TypePtr& type);
void RecordTileSlotSize(PipeDirectionMetadata& metadata, const TypePtr& type);
int BuildDirMask(const CrossCorePipeMetadata& metadata);
/// Ring depth PTOAS derives itself when `initialize_pipe` carries no `slot_num` clause
/// (`slotNum = dirMask == 3 ? 4 : 8`). This mirrors PTOAS and must not be retuned as a policy knob:
/// only hand-written `pl.system.{aic,aiv}_initialize_pipe` still reaches that path, since automatic
/// pipes always emit an explicit `slot_num`.
int GetPtoasImplicitSlotNum(int dir_mask);

/// Verify setup dominance and the shared layout of caller-owned GM FIFOs in each Group.
void ValidateGmFifoContracts(const ProgramPtr& program);
std::optional<int64_t> GetCommonSlotSizeBytes(const CrossCorePipeMetadata& metadata);
std::string BuildPipeBufferName(const std::string& func_name, core_affinity::PipeDirection direction);
/// Derive a safe PTO identifier (`[A-Za-z0-9_]`) from a `tile.alloc` `shared_id`.
/// Escape punctuation and the escape sequence itself so distinct IDs stay distinct.
std::string SanitizePtoIdentifier(const std::string& raw);

CallPtr CreatePipeAlloc(MemorySpace space, int64_t size_bytes, const std::string& shared_id, bool is_remote,
                        const std::optional<std::string>& peer_func, const std::optional<int>& fixed_base,
                        const Span& span);

/// Normalize all cross-core FIFO receive rings (omitted AUTO, legacy reserve/import)
/// and legacy Mat reservations into canonical `tile.alloc` ops. Idempotent.
ProgramPtr NormalizeCrossCorePipeStorage(const ProgramPtr& program);

CallPtr CreateSystemOpCall(const std::string& op_name,
                           const std::vector<std::pair<std::string, std::any>>& kwargs, const Span& span);
CallPtr CreateSystemOpCall(const std::string& op_name, const std::vector<ExprPtr>& args,
                           const std::vector<std::pair<std::string, std::any>>& kwargs, const Span& span);
CallPtr CreateReserveBuffer(const std::string& buffer_name, int64_t size_bytes, const Span& span);
CallPtr CreateImportPeerBuffer(const std::string& buffer_name, const std::string& peer_func,
                               const Span& span);
// `slot_num` is the ring depth emitted on the initialize_pipe op. It is always emitted, so PTOAS
// never falls back to its own `dir_mask` derivation for a pipe pypto built.
CallPtr CreateInitializePipe(core_affinity::CoreSide side, int dir_mask, int slot_size_bytes,
                             const ExprPtr& c2v_consumer_buf, const ExprPtr& v2c_consumer_buf, int slot_num,
                             std::optional<int> local_slot_num, const Span& span,
                             const std::optional<AccPushEpilogue>& epilogue = std::nullopt);

void CollectCrossCorePipeMetadata(const std::vector<StmtPtr>& stmts, CrossCorePipes& pipes);

// `slot_num_override` (from pl.cross_core_slot(slot_num=N)) overrides the ring depth used to size
// the transport ring and emitted initialize_pipe `slot_num` attribute. nullopt selects
// `kDefaultAutoPipeSlotNum`; either way the attribute is emitted. A local override
// sizes only the on-chip reserve and is emitted on both peers on supporting backends.
AutomaticPipeSetup BuildAutomaticPipeSetup(const std::string& func_name, const std::string& aic_name,
                                           const std::string& aiv_name, const std::vector<StmtPtr>& aic_stmts,
                                           const std::vector<StmtPtr>& aiv_stmts,
                                           std::optional<int> slot_num_override,
                                           std::optional<int> local_slot_num_override,
                                           bool explicit_c2v_layout, const Span& span);

std::vector<StmtPtr> PrependPipeSetup(const std::vector<StmtPtr>& prologue, const std::vector<StmtPtr>& body);

}  // namespace cross_core_pipe
}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_TRANSFORMS_UTILS_CROSS_CORE_PIPE_H_
