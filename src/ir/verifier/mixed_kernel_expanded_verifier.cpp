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
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/ir/acc_push_epilogue.h"
#include "pypto/ir/core_affinity_kind.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/dead_code_elimination.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/reserved_mat.h"
#include "pypto/ir/transforms/utils/tpop_tfree_finalizer.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/wrapper_call_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "pypto/ir/verifier/reg_scope.h"
#include "pypto/ir/verifier/verifier.h"

namespace pypto {
namespace ir {

using tile_view_semantics::TileLayoutSpec;

using core_affinity::ClassifyCallAffinity;
using core_affinity::CoreAffinity;
using core_affinity::kDirMaskC2V;
using core_affinity::kDirMaskV2C;
using cross_core_pipe::CollectCrossCorePipeMetadata;
using cross_core_pipe::CrossCorePipes;
using tpop_tfree::IsExpectedTpopAssignStmt;
using tpop_tfree::IsTfreeStmt;

namespace {

const auto& FlattenBody = transform_utils::FlattenToStmts;

bool IsAutoPlaceholderBufferOperand(const ExprPtr& e) {
  auto c = As<ConstInt>(e);
  return c != nullptr && (c->value_ == 0 || c->value_ == cross_core_pipe::kAutoBufferBase);
}

void VerifySingleInitializePipeCall(const CallPtr& call, const std::string& func_name,
                                    const std::string& op_name, std::vector<Diagnostic>& diagnostics) {
  // GM rings bind a single Tensor. Their capacity and transport attributes
  // are checked by the initializer's type deducer.
  if (call->args_.size() == 1 && AsTensorTypeLike(call->args_.front()->GetType())) return;
  if (call->args_.size() != 2) {
    diagnostics.emplace_back(DiagnosticSeverity::Error, "MixedKernelExpanded", 0,
                             "Function '" + func_name + "': '" + op_name +
                                 "' requires exactly 2 operands (c2v_consumer_buf, v2c_consumer_buf), got " +
                                 std::to_string(call->args_.size()),
                             call->span_);
    return;
  }

  const int dir_mask = call->GetKwarg<int>("dir_mask", -1);
  const int slot_size = call->GetKwarg<int>("slot_size", -1);
  const int valid_dir_mask = kDirMaskC2V | kDirMaskV2C;
  if (dir_mask < 0 || (dir_mask & ~valid_dir_mask) != 0 || (dir_mask & valid_dir_mask) == 0) {
    diagnostics.emplace_back(
        DiagnosticSeverity::Error, "MixedKernelExpanded", 0,
        "Function '" + func_name + "': '" + op_name + "' requires valid 'dir_mask' attribute", call->span_);
  }
  if (slot_size <= 0) {
    diagnostics.emplace_back(
        DiagnosticSeverity::Error, "MixedKernelExpanded", 0,
        "Function '" + func_name + "': '" + op_name + "' requires positive 'slot_size' attribute",
        call->span_);
  }
  if (call->HasKwarg("slot_num") && call->GetKwarg<int>("slot_num", 0) <= 0) {
    diagnostics.emplace_back(
        DiagnosticSeverity::Error, "MixedKernelExpanded", 0,
        "Function '" + func_name + "': '" + op_name + "' 'slot_num' attribute must be positive when set",
        call->span_);
  }
  if (call->HasKwarg("local_slot_num")) {
    const int local_slot_num = call->GetKwarg<int>("local_slot_num", 0);
    if (local_slot_num <= 0) {
      diagnostics.emplace_back(DiagnosticSeverity::Error, "MixedKernelExpanded", 0,
                               "Function '" + func_name + "': '" + op_name +
                                   "' 'local_slot_num' attribute must be positive when set",
                               call->span_);
    } else {
      // When slot_num is omitted PTOAS derives it from dir_mask (8 unidirectional,
      // 4 bidirectional); validate local_slot_num against that effective value.
      const int effective_slot_num = call->HasKwarg("slot_num")
                                         ? call->GetKwarg<int>("slot_num", 0)
                                         : cross_core_pipe::GetPtoasImplicitSlotNum(dir_mask);
      if (local_slot_num > effective_slot_num) {
        diagnostics.emplace_back(DiagnosticSeverity::Error, "MixedKernelExpanded", 0,
                                 "Function '" + func_name + "': '" + op_name + "' 'local_slot_num' (" +
                                     std::to_string(local_slot_num) + ") must be <= effective slot_num (" +
                                     std::to_string(effective_slot_num) + ")",
                                 call->span_);
      }
    }
  }
  if (dir_mask < 0 || (dir_mask & ~valid_dir_mask) != 0 || (dir_mask & valid_dir_mask) == 0 ||
      slot_size <= 0) {
    return;
  }

  const bool c2v_active = (dir_mask & kDirMaskC2V) != 0;
  const bool v2c_active = (dir_mask & kDirMaskV2C) != 0;

  auto check_operand = [&](const ExprPtr& arg, bool active, const char* role) {
    if (active) {
      if (IsAutoPlaceholderBufferOperand(arg)) {
        diagnostics.emplace_back(DiagnosticSeverity::Error, "MixedKernelExpanded", 0,
                                 "Function '" + func_name + "': '" + op_name + "' enables " + role +
                                     " for this dir_mask but operand is ConstInt(0/-1) placeholder; use a "
                                     "concrete tile.alloc or reserve/import SSA handle",
                                 call->span_);
      }
    } else {
      auto c = As<ConstInt>(arg);
      if (c == nullptr || c->value_ != 0) {
        diagnostics.emplace_back(DiagnosticSeverity::Error, "MixedKernelExpanded", 0,
                                 "Function '" + func_name + "': '" + op_name + "' does not use " + role +
                                     " for this dir_mask; operand must be ConstInt(0) placeholder",
                                 call->span_);
      }
    }
  };

  check_operand(call->args_[0], c2v_active, "C2V (c2v_consumer_buf)");
  check_operand(call->args_[1], v2c_active, "V2C (v2c_consumer_buf)");
}

void TryVerifyInitializePipeFromStmt(const StmtPtr& stmt, const std::string& func_name,
                                     std::vector<Diagnostic>& diagnostics) {
  CallPtr call;
  if (auto assign = std::dynamic_pointer_cast<const AssignStmt>(stmt)) {
    call = std::dynamic_pointer_cast<const Call>(assign->value_);
  } else if (auto eval = std::dynamic_pointer_cast<const EvalStmt>(stmt)) {
    call = std::dynamic_pointer_cast<const Call>(eval->expr_);
  }
  if (!call || !call->op_) return;
  auto op = std::dynamic_pointer_cast<const Op>(call->op_);
  if (!op) return;
  if (!IsOp(op, "system.aic_initialize_pipe") && !IsOp(op, "system.aiv_initialize_pipe")) return;
  VerifySingleInitializePipeCall(call, func_name, op->name_, diagnostics);
}

void WalkStmtsVerifyInitializePipe(const std::vector<StmtPtr>& stmts, const std::string& func_name,
                                   std::vector<Diagnostic>& diagnostics) {
  for (const auto& stmt : stmts) {
    TryVerifyInitializePipeFromStmt(stmt, func_name, diagnostics);
    if (auto loop = As<LoopStmt>(stmt)) {
      WalkStmtsVerifyInitializePipe(loop->body_->stmts_->stmts_, func_name, diagnostics);
    } else if (auto branch = As<IfStmt>(stmt)) {
      WalkStmtsVerifyInitializePipe(branch->then_body_->stmts_->stmts_, func_name, diagnostics);
      if (const auto& else_body = branch->else_body_) {
        WalkStmtsVerifyInitializePipe(else_body->stmts_->stmts_, func_name, diagnostics);
      }
    }
  }
}

void VerifyInitializePipeOperands(const FunctionPtr& func, std::vector<Diagnostic>& diagnostics) {
  if (!func->body_) return;
  WalkStmtsVerifyInitializePipe(FlattenBody(func->body_), func->name_, diagnostics);
}

void TryCountReserveImportFromStmt(const StmtPtr& stmt, int& reserve_count, int& import_count) {
  CallPtr call;
  if (auto assign = std::dynamic_pointer_cast<const AssignStmt>(stmt)) {
    call = std::dynamic_pointer_cast<const Call>(assign->value_);
  } else if (auto eval = std::dynamic_pointer_cast<const EvalStmt>(stmt)) {
    call = std::dynamic_pointer_cast<const Call>(eval->expr_);
  }
  if (!call || !call->op_) return;
  auto op = std::dynamic_pointer_cast<const Op>(call->op_);
  if (!op) return;
  if (IsOp(op, "system.reserve_buffer")) {
    ++reserve_count;
  } else if (IsOp(op, "system.import_peer_buffer")) {
    ++import_count;
  }
}

void AccumulateRequiredReserveImport(const CallPtr& call, FunctionType func_type, int& required_reserve_count,
                                     int& required_import_count) {
  if (!call || !call->op_) return;
  if (!op_predicates::IsTilePipeInitializer(call)) return;
  const int dir_mask = call->GetKwarg<int>("dir_mask", 0);
  const bool c2v_active = (dir_mask & kDirMaskC2V) != 0;
  const bool v2c_active = (dir_mask & kDirMaskV2C) != 0;
  if (func_type == FunctionType::AIC) {
    if (c2v_active) ++required_import_count;
    if (v2c_active) ++required_reserve_count;
  } else if (func_type == FunctionType::AIV) {
    if (c2v_active) ++required_reserve_count;
    if (v2c_active) ++required_import_count;
  }
}

void WalkStmtsCountReserveImport(const std::vector<StmtPtr>& stmts, int& reserve_count, int& import_count,
                                 int& required_reserve_count, int& required_import_count,
                                 FunctionType func_type) {
  for (const auto& stmt : stmts) {
    TryCountReserveImportFromStmt(stmt, reserve_count, import_count);
    AccumulateRequiredReserveImport(transform_utils::GetCallFromStmt(stmt), func_type, required_reserve_count,
                                    required_import_count);
    if (auto loop = As<LoopStmt>(stmt)) {
      WalkStmtsCountReserveImport(loop->body_->stmts_->stmts_, reserve_count, import_count,
                                  required_reserve_count, required_import_count, func_type);
    } else if (auto branch = As<IfStmt>(stmt)) {
      WalkStmtsCountReserveImport(branch->then_body_->stmts_->stmts_, reserve_count, import_count,
                                  required_reserve_count, required_import_count, func_type);
      if (const auto& else_body = branch->else_body_) {
        WalkStmtsCountReserveImport(else_body->stmts_->stmts_, reserve_count, import_count,
                                    required_reserve_count, required_import_count, func_type);
      }
    }
  }
}

void VerifyReserveAndImportPeerBufferCoverage(const FunctionPtr& func, int mat_addresses,
                                              std::vector<Diagnostic>& diagnostics) {
  if (!func->body_) return;
  int reserve_count = 0;
  int import_count = 0;
  // Views of an address are counted once, including direct SSA aliases.
  int required_reserve_count = func->func_type_ == FunctionType::AIC ? mat_addresses : 0;
  int required_import_count = func->func_type_ == FunctionType::AIV ? mat_addresses : 0;
  WalkStmtsCountReserveImport(FlattenBody(func->body_), reserve_count, import_count, required_reserve_count,
                              required_import_count, func->func_type_);
  if (reserve_count > 0 || import_count > 0) {
    if (reserve_count < required_reserve_count) {
      diagnostics.emplace_back(DiagnosticSeverity::Error, "MixedKernelExpanded", 0,
                               "Function '" + func->name_ +
                                   "' has fewer 'system.reserve_buffer' calls than initialized pipe "
                                   "directions require",
                               func->span_);
    }
    if (reserve_count > required_reserve_count) {
      diagnostics.emplace_back(DiagnosticSeverity::Error, "MixedKernelExpanded", 0,
                               "Function '" + func->name_ +
                                   "' has more 'system.reserve_buffer' calls than initialized pipe "
                                   "directions require",
                               func->span_);
    }
    if (import_count < required_import_count) {
      diagnostics.emplace_back(DiagnosticSeverity::Error, "MixedKernelExpanded", 0,
                               "Function '" + func->name_ +
                                   "' has fewer 'system.import_peer_buffer' calls than initialized pipe "
                                   "directions require",
                               func->span_);
    }
    if (import_count > required_import_count) {
      diagnostics.emplace_back(DiagnosticSeverity::Error, "MixedKernelExpanded", 0,
                               "Function '" + func->name_ +
                                   "' has more 'system.import_peer_buffer' calls than initialized pipe "
                                   "directions require",
                               func->span_);
    }
    return;
  }

  // Post-normalization IR uses canonical tile.alloc bindings on every active
  // initialize_pipe direction rather than legacy reserve_buffer/import_peer_buffer.
  class PipeAllocChecker : public IRVisitor {
   public:
    PipeAllocChecker(const FunctionPtr& f, std::vector<Diagnostic>& diags) : func_(f), diags_(diags) {}

   protected:
    void VisitStmt_(const AssignStmtPtr& stmt) override {
      if (auto call = As<Call>(stmt->value_)) {
        defs_[stmt->var_.get()] = call;
      } else if (auto var = AsVarLike(stmt->value_)) {
        auto it = defs_.find(var.get());
        if (it != defs_.end()) defs_[stmt->var_.get()] = it->second;
      }
      IRVisitor::VisitStmt_(stmt);
    }

    void VisitExpr_(const CallPtr& call) override {
      // VerifyInitializePipeOperands reports malformed arity separately.
      if (op_predicates::IsTilePipeInitializer(call) && call->args_.size() == 2) {
        const int dir_mask = call->GetKwarg<int>("dir_mask", 0);
        for (int d = 0; d < 2; ++d) {
          const int bit = (d == 0) ? kDirMaskC2V : kDirMaskV2C;
          if ((dir_mask & bit) == 0) continue;
          const bool expect_owner = (func_->func_type_ == FunctionType::AIV && d == 0) ||
                                    (func_->func_type_ == FunctionType::AIC && d == 1);
          const MemorySpace expect_space = (d == 0) ? MemorySpace::Vec : MemorySpace::Mat;
          CallPtr origin;
          if (auto direct = As<Call>(call->args_[d])) {
            origin = direct;
          } else if (auto var = AsVarLike(call->args_[d])) {
            auto it = defs_.find(var.get());
            if (it != defs_.end()) origin = it->second;
          }
          if (!IsOp(origin, "tile.alloc") || origin->args_.size() != 2) {
            diags_.emplace_back(DiagnosticSeverity::Error, "MixedKernelExpanded", 0,
                                "Function '" + func_->name_ +
                                    "' active initialize_pipe operand must trace to a canonical tile.alloc",
                                call->span_);
            continue;
          }
          const bool is_remote = origin->GetKwarg<bool>("is_remote", false);
          if (is_remote == expect_owner) {
            diags_.emplace_back(DiagnosticSeverity::Error, "MixedKernelExpanded", 0,
                                "Function '" + func_->name_ +
                                    "' initialize_pipe tile.alloc has mismatched is_remote ownership",
                                call->span_);
          }
          if (origin->GetKwarg<std::string>("shared_id", "").empty()) {
            diags_.emplace_back(
                DiagnosticSeverity::Error, "MixedKernelExpanded", 0,
                "Function '" + func_->name_ + "' initialize_pipe tile.alloc requires a non-empty shared_id",
                call->span_);
          }
          if (is_remote && origin->GetKwarg<std::string>("peer_func", "").empty()) {
            diags_.emplace_back(
                DiagnosticSeverity::Error, "MixedKernelExpanded", 0,
                "Function '" + func_->name_ + "' remote initialize_pipe tile.alloc requires peer_func",
                call->span_);
          }
          const auto direction =
              d == 0 ? core_affinity::PipeDirection::C2V : core_affinity::PipeDirection::V2C;
          const auto ring = cross_core_pipe::GetReceiveRing(call, direction);
          const auto size = cross_core_pipe::TryGetNonNegativeConstInt(origin->args_[1]);
          if (ring && (!size || *size < ring->StorageBytes())) {
            diags_.emplace_back(DiagnosticSeverity::Error, "MixedKernelExpanded", 0,
                                "Function '" + func_->name_ +
                                    "' initialize_pipe tile.alloc requires at least " +
                                    std::to_string(ring->StorageBytes()) + " bytes for its local ring",
                                call->span_);
          }
          auto space_c = As<ConstInt>(origin->args_[0]);
          if (!space_c || static_cast<MemorySpace>(space_c->value_) != expect_space) {
            diags_.emplace_back(DiagnosticSeverity::Error, "MixedKernelExpanded", 0,
                                "Function '" + func_->name_ +
                                    "' initialize_pipe tile.alloc has wrong MemorySpace for direction",
                                call->span_);
          }
        }
      }
      IRVisitor::VisitExpr_(call);
    }

   private:
    const FunctionPtr& func_;
    std::vector<Diagnostic>& diags_;
    std::map<const Var*, CallPtr> defs_;
  };
  PipeAllocChecker checker(func, diagnostics);
  checker.VisitStmt(func->body_);
}

class MixedKernelExpandedVerifier : public IRVisitor {
 public:
  explicit MixedKernelExpandedVerifier(std::vector<Diagnostic>& diagnostics, std::string func_name)
      : diagnostics_(diagnostics), func_name_(std::move(func_name)) {}

  void VisitExpr_(const CallPtr& op) override {
    if (!op || !op->op_) {
      IRVisitor::VisitExpr_(op);
      return;
    }
    auto affinity = ClassifyCallAffinity(op);
    if (affinity == CoreAffinity::CUBE) {
      has_cube_ = true;
    } else if (affinity == CoreAffinity::VECTOR) {
      has_vector_ = true;
    } else if (affinity == CoreAffinity::MIXED) {
      // A cross-core move or resident Mat update contributes to both sides.
      has_cube_ = true;
      has_vector_ = true;
    }
    IRVisitor::VisitExpr_(op);
  }

  void CheckResult() {
    if (has_cube_ && has_vector_) {
      diagnostics_.emplace_back(DiagnosticSeverity::Error, "MixedKernelExpanded", 0,
                                "InCore function '" + func_name_ +
                                    "' contains both Cube and Vector tile ops (should have been expanded)",
                                Span::unknown());
    }
  }

 private:
  std::vector<Diagnostic>& diagnostics_;
  std::string func_name_;
  bool has_cube_ = false;
  bool has_vector_ = false;
};

class TpopMemoryVerifier : public IRVisitor {
 public:
  TpopMemoryVerifier(std::vector<Diagnostic>& diagnostics, std::string func_name, FunctionType func_type)
      : diagnostics_(diagnostics), func_name_(std::move(func_name)), func_type_(func_type) {}

  void VisitStmt_(const AssignStmtPtr& op) override {
    if (!op) return;
    auto call = std::dynamic_pointer_cast<const Call>(op->value_);
    auto ir_op = call ? std::dynamic_pointer_cast<const Op>(call->op_) : nullptr;
    if (!ir_op) {
      IRVisitor::VisitStmt_(op);
      return;
    }

    std::optional<MemorySpace> expected_memory;
    if (func_type_ == FunctionType::AIC && IsOp(ir_op, "tile.tpop_from_aiv")) {
      expected_memory = MemorySpace::Mat;
    } else if (func_type_ == FunctionType::AIV && IsOp(ir_op, "tile.tpop_from_aic")) {
      expected_memory = MemorySpace::Vec;
    }

    if (expected_memory.has_value() && !AsTensorTypeLike(op->var_->GetType())) {
      auto tile_type = std::dynamic_pointer_cast<const TileType>(op->var_->GetType());
      bool valid =
          tile_type && tile_type->memory_space_.has_value() && tile_type->memory_space_ == expected_memory;
      if (!valid) {
        std::string func_kind = (func_type_ == FunctionType::AIC) ? "AIC" : "AIV";
        std::string actual_memory = "unset";
        if (tile_type) {
          if (const auto& memory_space = tile_type->memory_space_) {
            actual_memory = MemorySpaceToString(*memory_space);
          }
        }
        diagnostics_.emplace_back(DiagnosticSeverity::Error, "MixedKernelExpanded", 0,
                                  func_kind + " function '" + func_name_ + "' requires " + ir_op->name_ +
                                      " result in MemorySpace::" + MemorySpaceToString(*expected_memory) +
                                      ", got MemorySpace::" + actual_memory,
                                  op->span_);
      }
    }

    IRVisitor::VisitStmt_(op);
  }

 private:
  std::vector<Diagnostic>& diagnostics_;
  std::string func_name_;
  FunctionType func_type_;
};

void VerifyCrossCorePipeSetup(const FunctionPtr& func, std::vector<Diagnostic>& diagnostics) {
  CrossCorePipes pipes;
  CollectCrossCorePipeMetadata(FlattenBody(func->body_), pipes);
  const bool aic = func->func_type_ == FunctionType::AIC;
  const std::string prefix = (aic ? "AIC function '" : "AIV function '") + func->name_ + "' ";
  const std::string init = aic ? "system.aic_initialize_pipe" : "system.aiv_initialize_pipe";
  for (const auto& [id, pipe] : pipes) {
    const auto suffix = " for pipe id " + std::to_string(id);
    auto error = [&](const std::string& message) {
      diagnostics.emplace_back(DiagnosticSeverity::Error, "MixedKernelExpanded", 0, prefix + message + suffix,
                               func->span_);
    };
    if (pipe.has_gm_initializer && (pipe.has_tile_initializer || pipe.HasCrossCoreOps())) {
      error("cannot share a GM FIFO with a Tile pipe");
      continue;
    }
    if (!pipe.HasCrossCoreOps()) continue;
    if (!cross_core_pipe::GetCommonSlotSizeBytes(pipe)) {
      error(
          "uses cross-core tile ops with non-static tile size; auto pipe setup requires "
          "statically known tile shapes");
    }
    const int initialized = aic ? pipe.aic_dir_mask : pipe.aiv_dir_mask;
    const int required = cross_core_pipe::BuildDirMask(pipe);
    if (!initialized) {
      error("uses cross-core tile ops but has no '" + init + "' call before the first transfer");
      continue;
    }
    if ((initialized & required) != required) {
      error("'" + init + "' does not enable all required transfer directions");
    }
    if ((aic ? pipe.v2c : pipe.c2v).has_ops && !pipe.has_reserve_buffer) {
      error(std::string("uses ") + (aic ? "V2C" : "C2V") +
            " cross-core ops but has no 'system.reserve_buffer'");
    }
    if ((aic ? pipe.c2v : pipe.v2c).has_ops && !pipe.has_import_peer_buffer) {
      error(std::string("uses ") + (aic ? "C2V" : "V2C") +
            " cross-core ops but has no 'system.import_peer_buffer'");
    }
  }
}

struct OutstandingTpop {
  VarPtr var;
  std::string op_name;
  Span span;
};

void VerifyTpopTfreeMatchingInBlock(const std::vector<StmtPtr>& stmts, const FunctionPtr& func,
                                    std::vector<Diagnostic>& diagnostics);

void VerifyNestedTpopTfreeMatching(const StmtPtr& stmt, const FunctionPtr& func,
                                   std::vector<Diagnostic>& diagnostics) {
  if (auto loop = As<LoopStmt>(stmt)) {
    VerifyTpopTfreeMatchingInBlock(loop->body_->stmts_->stmts_, func, diagnostics);
  } else if (auto branch = As<IfStmt>(stmt)) {
    VerifyTpopTfreeMatchingInBlock(branch->then_body_->stmts_->stmts_, func, diagnostics);
    if (const auto& else_body = branch->else_body_) {
      VerifyTpopTfreeMatchingInBlock(else_body->stmts_->stmts_, func, diagnostics);
    }
  }
}

void VerifyTpopTfreeMatchingInBlock(const std::vector<StmtPtr>& stmts, const FunctionPtr& func,
                                    std::vector<Diagnostic>& diagnostics) {
  const std::string expected_tfree =
      (func->func_type_ == FunctionType::AIC) ? "system.tfree_to_aiv" : "system.tfree_to_aic";
  std::list<OutstandingTpop> outstanding_tpops;

  for (const auto& stmt : stmts) {
    VerifyNestedTpopTfreeMatching(stmt, func, diagnostics);

    VarPtr tpop_var;
    if (IsExpectedTpopAssignStmt(stmt, func->func_type_, &tpop_var)) {
      outstanding_tpops.push_back({tpop_var, dce::GetStmtOpName(stmt), stmt->span_});
      continue;
    }

    VarPtr tfree_var;
    std::string tfree_op_name;
    if (IsTfreeStmt(stmt, &tfree_var, &tfree_op_name)) {
      if (!tfree_var) {
        diagnostics.emplace_back(DiagnosticSeverity::Error, "MixedKernelExpanded", 0,
                                 ((func->func_type_ == FunctionType::AIC) ? "AIC" : "AIV") +
                                     std::string(" function '") + func->name_ + "' has '" + tfree_op_name +
                                     "' without a tile value operand",
                                 stmt->span_);
        continue;
      }
      auto it = std::find_if(
          outstanding_tpops.begin(), outstanding_tpops.end(),
          [&](const OutstandingTpop& outstanding) { return outstanding.var.get() == tfree_var.get(); });
      if (it == outstanding_tpops.end()) {
        diagnostics.emplace_back(DiagnosticSeverity::Error, "MixedKernelExpanded", 0,
                                 ((func->func_type_ == FunctionType::AIC) ? "AIC" : "AIV") +
                                     std::string(" function '") + func->name_ + "' has '" + tfree_op_name +
                                     "' without a matching outstanding tpop on the same tile value",
                                 stmt->span_);
        continue;
      }
      if (tfree_op_name != expected_tfree) {
        diagnostics.emplace_back(DiagnosticSeverity::Error, "MixedKernelExpanded", 0,
                                 ((func->func_type_ == FunctionType::AIC) ? "AIC" : "AIV") +
                                     std::string(" function '") + func->name_ + "' must match " +
                                     it->op_name + " with '" + expected_tfree + "' on the same tile value",
                                 stmt->span_);
      } else {
        outstanding_tpops.erase(it);
      }
    }
  }

  for (const auto& outstanding : outstanding_tpops) {
    diagnostics.emplace_back(DiagnosticSeverity::Error, "MixedKernelExpanded", 0,
                             ((func->func_type_ == FunctionType::AIC) ? "AIC" : "AIV") +
                                 std::string(" function '") + func->name_ + "' uses " + outstanding.op_name +
                                 " but has no matching '" + expected_tfree + "' call",
                             outstanding.span);
  }
}

void VerifyTpopTfreeMatching(const FunctionPtr& func, std::vector<Diagnostic>& diagnostics) {
  VerifyTpopTfreeMatchingInBlock(FlattenBody(func->body_), func, diagnostics);
}

constexpr int kGuardFalse = 1, kGuardTrue = 2, kEitherGuard = kGuardFalse | kGuardTrue;
struct FixpipeEndpointCounts {
  std::size_t seen = 0;
  int64_t unconditional = 0;
  std::map<std::size_t, std::pair<int64_t, int64_t>> guarded;
};

struct FixpipeFunctionInfo : IRVisitor {
  bool has_fixpipe = false;
  std::map<int, FixpipeEndpointCounts> counts;
  std::map<int, CallPtr> inits;
  std::set<int> duplicate_ids;
  std::map<const Var*, CallPtr> definitions;
  std::map<int, std::vector<CallPtr>> pushes;
  std::map<int, std::vector<CallPtr>> pops;
  [[nodiscard]] CallPtr FindOrigin(const ExprPtr& operand) const {
    const auto def = definitions.find(AsVarLike(operand).get());
    return def == definitions.end() ? nullptr : def->second;
  }
  void VisitStmt_(const AssignStmtPtr& stmt) override {
    if (auto call = As<Call>(stmt->value_)) {
      definitions[stmt->var_.get()] = call;
    } else if (auto origin = FindOrigin(stmt->value_)) {
      definitions[stmt->var_.get()] = origin;
    }
    IRVisitor::VisitStmt_(stmt);
  }
  void VisitExpr_(const CallPtr& call) override {
    if (IsOp(call, "system.aic_initialize_pipe") || IsOp(call, "system.aiv_initialize_pipe")) {
      has_fixpipe |= call->HasKwarg("acc_push_epilogue");
      const int id = call->GetKwarg<int>("id", 0);
      auto [it, inserted] = inits.emplace(id, call);
      if (!inserted) {
        duplicate_ids.insert(id);
        if (!it->second->HasKwarg("acc_push_epilogue")) it->second = call;
      }
    } else if (IsOp(call, "tile.tpush_to_aiv")) {
      pushes[call->GetKwarg<int>("id", 0)].push_back(call);
    } else if (IsOp(call, "tile.tpop_from_aic")) {
      pops[call->GetKwarg<int>("id", 0)].push_back(call);
    }
    IRVisitor::VisitExpr_(call);
  }
};

void CountFixpipeEndpoints(const FunctionPtr& func, FixpipeFunctionInfo& local) {
  const std::string op = func->func_type_ == FunctionType::AIC ? "tile.tpush_to_aiv" : "tile.tpop_from_aic";
  std::map<const Var*, std::size_t> bool_params;
  for (std::size_t i = 0; i < func->params_.size(); ++i) {
    const auto param = func->params_[i];
    auto type = As<ScalarType>(param->GetType());
    if (type && type->dtype_ == DataType::BOOL) bool_params.emplace(param.get(), i);
  }
  auto count = [&](const StmtPtr& stmt, std::optional<std::size_t> guard, int mask) {
    auto call = transform_utils::GetCallFromStmt(stmt);
    if (!IsOp(call, op)) return;
    auto& flow = local.counts[call->GetKwarg<int>("id", 0)];
    ++flow.seen;
    if (!guard) {
      flow.unconditional += mask != 0;
    } else {
      auto& [when_false, when_true] = flow.guarded[*guard];
      ++(mask == kGuardTrue ? when_true : when_false);
    }
  };
  for (const auto& stmt : FlattenBody(func->body_)) {
    if (auto branch = As<IfStmt>(stmt)) {
      const auto literal = As<ConstBool>(branch->condition_);
      const auto input = bool_params.find(AsVarLike(branch->condition_).get());
      if (!literal && input == bool_params.end()) continue;
      const auto guard = literal ? std::nullopt : std::optional<std::size_t>(input->second);
      const int then_mask = literal ? (literal->value_ ? kEitherGuard : 0) : kGuardTrue;
      for (const auto& child : branch->then_body_->stmts_->stmts_) count(child, guard, then_mask);
      if (!branch->HasElse()) continue;
      for (const auto& child : branch->else_body_->stmts_->stmts_) {
        count(child, guard, kEitherGuard ^ then_mask);
      }
    } else {
      count(stmt, std::nullopt, kEitherGuard);
    }
  }
}

bool SameGroupArguments(const std::vector<ExprPtr>& lhs, const std::vector<ExprPtr>& rhs) {
  return std::equal(lhs.begin(), lhs.end(), rhs.begin(), rhs.end(), [](const ExprPtr& a, const ExprPtr& b) {
    return a == b ||
           ((IsA<ConstBool>(a) || IsA<ConstInt>(a) || IsA<ConstFloat>(a)) && structural_equal(a, b));
  });
}

void VerifyFixpipeContracts(const ProgramPtr& program, std::vector<Diagnostic>& diagnostics) {
  const auto* context = PassContext::Current();
  const auto* backend =
      context ? context->TryGetBackend()
              : (backend::BackendConfig::IsConfigured() ? backend::BackendConfig::GetBackend() : nullptr);
  const auto* cc = backend ? backend->GetExtension<backend::AscendCrossCoreSpec>() : nullptr;
  std::map<std::string, FixpipeFunctionInfo> info;
  using KernelPair = std::pair<std::string, std::string>;
  using TraceId = std::size_t;
  // IDs 0–2 encode unknown, false and true. Other leaves identify a shared SSA value.
  std::vector<std::vector<TraceId>> traces(3);
  std::map<const Var*, TraceId> symbols;
  auto symbol = [&](const Var* var) -> TraceId {
    if (!var) return 0;
    auto [it, inserted] = symbols.try_emplace(var, traces.size());
    if (inserted) traces.emplace_back();
    return it->second;
  };
  auto record_trace = [&](std::vector<TraceId> launches) {
    traces.push_back(std::move(launches));
    return traces.size() - 1;
  };
  std::vector<std::pair<KernelPair, CallPtr>> groups;
  std::map<std::string, std::set<std::string>> group_peers;
  std::map<const Var*, TraceId> resolved;
  std::map<const Var*, std::vector<std::pair<const Var*, TraceId>>> launch_inputs;
  for (const auto& [gv, func] : program->functions_) {
    if (!func || !func->body_) continue;
    auto& local = info[func->name_];
    local.VisitStmt(func->body_);
    if (!local.pushes.empty() || !local.pops.empty()) CountFixpipeEndpoints(func, local);
    if (!IsWrapperType(func->func_type_) && !IsOrchestrationLike(func->func_type_)) continue;
    const auto members =
        CollectInnerCalls(func, program, /*bind_guards=*/func->func_type_ != FunctionType::Group);
    if (func->func_type_ == FunctionType::Group) {
      const auto peers = FindGroupCallees(func, program);
      if (!peers.aic_name.empty()) group_peers[peers.aic_name].insert(peers.aiv_name);
      if (!peers.aiv_name.empty()) group_peers[peers.aiv_name].insert(peers.aic_name);
    }
    if (func->func_type_ == FunctionType::Group && members.size() == 2 &&
        SameGroupArguments(members[0].inner_call->args_, members[1].inner_call->args_)) {
      groups.emplace_back(std::minmax(members[0].inner_callee->name_, members[1].inner_callee->name_),
                          members[0].inner_call);
    }
    const std::set<VarPtr> parameters(func->params_.begin(), func->params_.end());
    for (const auto& member : members) {
      if (!IsWrapperType(member.inner_callee->func_type_)) continue;
      const auto& args = member.inner_call->args_;
      const auto& params = member.inner_callee->params_;
      for (std::size_t i = 0; i < std::min(args.size(), params.size()); ++i) {
        const auto* target = params[i].get();
        const auto type = As<ScalarType>(target->GetType());
        if (!type || type->dtype_ != DataType::BOOL) continue;
        const auto source = AsVarLike(args[i]);
        const auto literal = As<ConstBool>(args[i]);
        const bool forwarded = IsWrapperType(func->func_type_) && parameters.count(source);
        const auto leaf = literal ? (literal->value_ ? kGuardTrue : kGuardFalse) : symbol(source.get());
        launch_inputs[target].emplace_back(forwarded ? source.get() : nullptr, leaf);
      }
    }
  }
  // A forwarded input references its caller's alternatives without expanding the call tree.
  std::function<TraceId(const Var*)> resolve = [&](const Var* param) -> TraceId {
    auto& trace = resolved[param];
    auto inputs = launch_inputs.extract(param);
    if (inputs.empty()) return trace ? trace : symbol(param);
    std::vector<TraceId> launches;
    for (const auto& [source, bit] : inputs.mapped()) launches.push_back(source ? resolve(source) : bit);
    return trace = record_trace(std::move(launches));
  };
  while (!launch_inputs.empty()) resolve(launch_inputs.begin()->first);
  std::map<KernelPair, std::vector<TraceId>> peer_bindings;
  for (const auto& [peers, member] : groups) {
    const auto& args = member->args_;
    auto& allowed = peer_bindings[peers];
    allowed.resize(std::max(allowed.size(), args.size()));
    for (std::size_t i = 0; i < args.size(); ++i) {
      const auto type = As<ScalarType>(args[i]->GetType());
      if (!type || type->dtype_ != DataType::BOOL) continue;
      const auto value = As<ConstBool>(args[i]);
      const auto launch =
          value ? (value->value_ ? kGuardTrue : kGuardFalse) : resolve(AsVarLike(args[i]).get());
      if (!allowed[i]) allowed[i] = record_trace({});
      traces[allowed[i]].push_back(launch);
    }
  }
  using Term = std::tuple<TraceId, int64_t, int64_t>;
  // Share aligned call-site projections across pipe IDs with the same endpoint counts.
  std::map<std::pair<int64_t, std::vector<Term>>, bool> count_results;
  auto counts_differ = [&](const std::vector<Term>& initial, int64_t base) {
    std::function<bool(const std::vector<Term>&)> check = [&](const std::vector<Term>& terms) {
      auto [entry, inserted] = count_results.try_emplace({base, terms}, false);
      if (!inserted) return entry->second;
      std::size_t branches = 0;
      for (const auto& [id, off, on] : terms) {
        const auto size = traces[id].size();
        if (size && branches && size != branches) return false;
        branches = std::max(branches, size);
      }
      if (branches) {
        for (std::size_t i = 0; i < branches; ++i) {
          auto next = terms;
          for (auto& [id, off, on] : next) {
            if (!traces[id].empty()) id = traces[id][i];
          }
          if (check(next)) return entry->second = true;
        }
        return false;
      }
      int64_t lower = base, upper = base;
      bool opaque = false;
      std::map<TraceId, std::pair<int64_t, int64_t>> values;
      for (const auto& [id, off, on] : terms) {
        if (id == kGuardFalse || id == kGuardTrue) {
          lower += id == kGuardTrue ? on : off;
          upper += id == kGuardTrue ? on : off;
        } else {
          if (!id && off != on) opaque = true;
          auto& [sum_off, sum_on] = values[id ? id : traces.size() + values.size()];
          sum_off += off;
          sum_on += on;
        }
      }
      std::size_t varying = 0;
      int64_t divisor = 0;
      for (const auto& [id, counts] : values) {
        const auto [lo, hi] = std::minmax(counts.first, counts.second);
        lower += lo;
        upper += hi;
        divisor = std::gcd(divisor, hi - lo);
        varying += lo != hi;
      }
      // Unknown relationships may restrict the sums further; only reject provable gaps.
      const bool impossible = lower > 0 || upper < 0 || (!opaque && varying <= 1 && lower != upper) ||
                              (divisor && lower % divisor);
      if (impossible) return entry->second = true;
      // Bound the exact subset-sum window; the range and divisibility checks have no cutoff.
      constexpr int64_t kExactLimit = 256;
      const auto target = std::min(-lower, upper);
      if (!target || target > kExactLimit) return false;
      std::bitset<kExactLimit + 1> reachable(1);
      for (const auto& [id, counts] : values) {
        const auto [lo, hi] = std::minmax(counts.first, counts.second);
        if (hi - lo <= target) reachable |= reachable << (hi - lo);
      }
      return entry->second = !reachable.test(target);
    };
    return check(initial);
  };
  auto group_matches = [&](const std::string& kernel, const std::string& peer) {
    const auto entry = group_peers.find(kernel);
    return entry == group_peers.end() || (entry->second.size() == 1 && entry->second.count(peer));
  };
  struct FixpipeBufSummary {
    bool is_owner = false;
    bool is_peer = false;
    std::string key;
    std::string peer_func;
    int64_t size = 0;
  };
  auto summarize_buf = [](const CallPtr& def) -> std::optional<FixpipeBufSummary> {
    if (!def) return std::nullopt;
    if (IsOp(def, "system.reserve_buffer")) {
      return FixpipeBufSummary{true, false, def->GetKwarg<std::string>("name", ""), "",
                               def->GetKwarg<int>("size", 0)};
    }
    if (IsOp(def, "system.import_peer_buffer")) {
      return FixpipeBufSummary{false, true, def->GetKwarg<std::string>("name", ""),
                               def->GetKwarg<std::string>("peer_func", ""), 0};
    }
    if (IsOp(def, "tile.alloc") && def->args_.size() == 2) {
      const bool remote = def->GetKwarg<bool>("is_remote", false);
      const auto size = cross_core_pipe::TryGetNonNegativeConstInt(def->args_[1]).value_or(0);
      return FixpipeBufSummary{!remote, remote, def->GetKwarg<std::string>("shared_id", ""),
                               def->GetKwarg<std::string>("peer_func", ""), size};
    }
    return std::nullopt;
  };
  std::map<std::tuple<std::string, std::string, int>, int> incoming;
  for (const auto& [name, local] : info) {
    for (const auto& [id, init] : local.inits) {
      if (init->args_.empty()) continue;
      if (auto buf = summarize_buf(local.FindOrigin(init->args_[0])); buf && buf->is_peer) {
        ++incoming[{buf->peer_func, buf->key, id}];
      }
    }
  }
  auto error = [&](const CallPtr& call, const std::string& message) {
    diagnostics.emplace_back(DiagnosticSeverity::Error, "MixedKernelExpanded", 0, message, call->span_);
  };
  for (const auto& [gv, func] : program->functions_) {
    if (!func || !func->body_) continue;
    const auto& local = info.at(func->name_);
    std::map<const Call*, bool> reserve_users;
    for (const auto& [id, init] : local.inits) {
      const bool has_epilogue = init->HasKwarg("acc_push_epilogue");
      const auto e = init->GetKwarg<AccPushEpilogue>("acc_push_epilogue");
      if (has_epilogue) {
        const bool correct_lane =
            (func->func_type_ == FunctionType::AIC && IsOp(init, "system.aic_initialize_pipe")) ||
            (func->func_type_ == FunctionType::AIV && IsOp(init, "system.aiv_initialize_pipe"));
        if (!correct_lane) error(init, "Fixpipe initialize_pipe must match the kernel lane");
        if (init->HasKwarg("c2v_dtype") || init->GetKwarg<bool>("pre_relu", false)) {
          error(init, "acc_push_epilogue cannot be combined with c2v_dtype/pre_relu");
        }
        if (init->HasKwarg("local_slot_num")) {
          error(init, "local_slot_num is only supported on A2/A3; omit it on A5 Fixpipe pipes");
        }
        if (backend && !(cc && cc->supports_c2v_fixpipe_epilogue)) {
          error(init, "Cross-core Fixpipe epilogues currently require Ascend950 (A5); A2/A3 is not enabled");
        }
        const auto schema_error = ValidateAccPushEpilogue(e);
        if (!schema_error.empty()) {
          error(init, schema_error);
          continue;
        }
        if (local.duplicate_ids.count(id)) {
          error(init, "Fixpipe pipe id requires exactly one initialize_pipe");
        }
        if (e.at("layout") == "nz2nz" && e.at("quant") != "no_convert") {
          error(init, "NZ2NZ currently supports no_convert only; use NZ2ND/NZ2DN for quantization");
        }
        if (init->GetKwarg<int>("dir_mask", 0) != 1 || !init->GetKwarg<bool>("nosplit", false)) {
          error(init, "acc_push_epilogue requires C2V-only dir_mask=1 and nosplit=true");
        }
      }
      if (init->args_.empty()) continue;
      const auto def = local.FindOrigin(init->args_[0]);
      const auto buf = summarize_buf(def);
      const bool reserve = buf && buf->is_owner;
      const bool imported = buf && buf->is_peer;
      if (has_epilogue && !(func->func_type_ == FunctionType::AIV ? reserve : imported)) {
        error(init,
              "Fixpipe c2v_consumer_buf must trace to reserve_buffer/import_peer_buffer on AIV/AIC "
              "respectively");
        continue;
      }
      if (reserve && (init->GetKwarg<int>("dir_mask", 0) & kDirMaskC2V) && local.pops.count(id)) {
        auto [usage, inserted] = reserve_users.emplace(def.get(), has_epilogue);
        if (!inserted && (usage->second || has_epilogue)) {
          error(init, "Fixpipe C2V pipe ids require distinct reserve_buffer allocations");
        }
        usage->second |= has_epilogue;
      }
      if (has_epilogue && reserve) {
        if (incoming[{func->name_, buf->key, id}] != 1) {
          error(init, "Fixpipe consumer requires exactly one peer producer importing its buffer and pipe id");
        }
        const auto ring = cross_core_pipe::GetReceiveRing(init, core_affinity::PipeDirection::C2V);
        if (ring && ring->StorageBytes() > buf->size) {
          error(init, "Fixpipe reserve_buffer requires at least " + std::to_string(ring->StorageBytes()) +
                          " bytes for its local ring");
        }
      }
      if (!imported) continue;
      const auto& peer_name = buf->peer_func;
      if (has_epilogue &&
          (!group_matches(func->name_, peer_name) || !group_matches(peer_name, func->name_))) {
        error(def, "Fixpipe peer_func must belong to every Group dispatching either endpoint");
      }
      auto peer = info.find(peer_name);
      if (peer == info.end() || !peer->second.inits.count(id)) {
        if (has_epilogue) {
          error(init, "Fixpipe requires a matching peer initialize_pipe with the same pipe id");
        }
        continue;
      }
      const auto peer_init = peer->second.inits.at(id);
      if (!has_epilogue && !peer_init->HasKwarg("acc_push_epilogue")) continue;
      if (!has_epilogue || !peer_init->HasKwarg("acc_push_epilogue") ||
          peer_init->GetKwarg<AccPushEpilogue>("acc_push_epilogue") != e ||
          peer_init->GetKwarg<bool>("nosplit", false) != init->GetKwarg<bool>("nosplit", false) ||
          peer_init->GetKwarg<int>("slot_size", 0) != init->GetKwarg<int>("slot_size", 0) ||
          peer_init->GetKwarg<int>("slot_num", cross_core_pipe::GetPtoasImplicitSlotNum(1)) !=
              init->GetKwarg<int>("slot_num", cross_core_pipe::GetPtoasImplicitSlotNum(1))) {
        error(init, "Fixpipe peer epilogue/nosplit/slot_size contract mismatch");
        continue;
      }
      const auto peer_def = peer_init->args_.empty() ? nullptr : peer->second.FindOrigin(peer_init->args_[0]);
      const auto peer_buf = summarize_buf(peer_def);
      if (!peer_buf || !peer_buf->is_owner || peer_buf->key != buf->key) {
        error(init, "Fixpipe peer init must use the imported named reserve_buffer");
      }
      auto pushes = local.pushes.find(id);
      auto pops = peer->second.pops.find(id);
      if ((pushes == local.pushes.end()) != (pops == peer->second.pops.end())) {
        error(init, "Fixpipe requires matching TPUSH and TPOP endpoints for the same pipe id");
      }
      if (pushes != local.pushes.end() && pops != peer->second.pops.end()) {
        const auto push_count = local.counts.find(id);
        const auto pop_count = peer->second.counts.find(id);
        if (push_count != local.counts.end() && pop_count != peer->second.counts.end()) {
          const auto& push = push_count->second;
          const auto& pop = pop_count->second;
          const auto pair = peer_bindings.find(std::minmax(func->name_, peer_name));
          std::vector<Term> terms;
          auto base = push.unconditional - pop.unconditional;
          auto collect = [&](const FixpipeEndpointCounts& flow, const FunctionPtr& endpoint, int sign) {
            for (const auto& [index, counts] : flow.guarded) {
              const auto trace = pair != peer_bindings.end() && index < pair->second.size()
                                     ? pair->second[index]
                                     : symbol(endpoint->params_[index].get());
              if (counts.first == counts.second) {
                base += sign * counts.first;
              } else {
                terms.emplace_back(trace, sign * counts.first, sign * counts.second);
              }
            }
          };
          collect(push, func, 1);
          collect(pop, program->GetFunction(peer_name), -1);
          if (push.seen == pushes->second.size() && pop.seen == pops->second.size() &&
              counts_differ(terms, base)) {
            error(init, "Fixpipe TPUSH and TPOP endpoint counts differ across control-flow paths");
          }
        }
        std::set<std::vector<int64_t>> source_signatures;
        auto signature = [](const TileTypePtr& tile, DataType dtype) {
          std::vector<int64_t> result{dtype.Code()};
          for (const auto& dim : tile->shape_) {
            result.push_back(cross_core_pipe::TryGetNonNegativeConstInt(dim).value_or(-1));
          }
          return result;
        };
        const auto& quant = e.at("quant");
        const auto first_pop = As<TileType>(pops->second.front()->GetType());
        for (const auto& push : pushes->second) {
          auto src = push->args_.empty() ? nullptr : As<TileType>(push->args_[0]->GetType());
          if (!src) continue;
          const auto result = first_pop && AccPushAcceptsResult(quant, src->dtype_, first_pop->dtype_)
                                  ? first_pop->dtype_
                                  : AccPushResultDtype(quant, src->dtype_);
          source_signatures.insert(signature(src, result));
        }
        if (source_signatures.size() > 1) {
          error(init,
                "Current PTOAS requires one physical payload shape/converted dtype per Fixpipe pipe id; "
                "use separate explicit pipe ids for different payloads");
        }
        for (const auto& pop : pops->second) {
          auto dst = As<TileType>(pop->GetType());
          if (dst &&
              (source_signatures.size() != 1 || !source_signatures.count(signature(dst, dst->dtype_)))) {
            error(pop, "Fixpipe producer/consumer shape or converted dtype mismatch");
          }
        }
      }
    }
    // After peer checks, validate state before Buffer IR lowering. Each block
    // inherits and restores inits and starts fresh quant state. A nested statement
    // invalidates its parent's setters. Retained slots stay shared across blocks,
    // and block-local TPOP/TFREE matching requires each block to free its own pops.
    using InitMap = std::map<int, CallPtr>;
    std::map<int, std::deque<const Var*>> retained;
    std::function<void(const std::vector<StmtPtr>&, InitMap&)> verify_block;
    verify_block = [&](const std::vector<StmtPtr>& stmts, InitMap& visible) {
      std::vector<std::pair<int, std::optional<CallPtr>>> saved_inits;
      std::optional<int> quant_id;
      int64_t vector_width = 0;  // A scalar configuration has no vector controls.
      for (const auto& stmt : stmts) {
        auto call = transform_utils::GetCallFromStmt(stmt);
        if (!call) {
          if (auto control = As<ControlFlowStmt>(stmt)) {
            control->ForEachBody(
                [&](const ControlFlowBodyPtr& body) { verify_block(body->stmts_->stmts_, visible); });
          } else {
            continue;
          }
          quant_id.reset();
          continue;
        }
        if (GetFixpipeScaleOperand(call) || GetFixpipeScalarOperand(call) ||
            ((IsOp(call, "tile.store") || IsOp(call, "tile.move") || IsOp(call, "tile.assemble") ||
              IsOp(call, "tile.extract") || IsOp(call, "tile.tpush_to_aiv_direct")) &&
             call->HasKwarg("pre_quant"))) {
          quant_id.reset();
        }
        if (auto result = As<TileType>(call->GetType());
            result && result->memory_space_ == MemorySpace::Scaling && vector_width > 0) {
          quant_id.reset();
        }
        const int id = call->GetKwarg<int>("id", 0);
        if (IsOp(call, "system.aic_initialize_pipe") || IsOp(call, "system.aiv_initialize_pipe")) {
          auto previous = visible.find(id);
          saved_inits.emplace_back(
              id, previous == visible.end() ? std::nullopt : std::optional<CallPtr>(previous->second));
          visible[id] = call;
          if (quant_id == id) quant_id.reset();
          continue;
        }
        if (IsOp(call, "system.tfree_to_aic") && !call->args_.empty()) {
          const auto origin = local.FindOrigin(call->args_[0]);
          if (!IsOp(origin, "tile.tpop_from_aic")) continue;
          auto& fifo = retained[origin->GetKwarg<int>("id", 0)];
          if (fifo.empty()) continue;
          if (fifo.front() != AsVarLike(call->args_[0]).get()) {
            error(call, "Fixpipe TFREE must release the oldest outstanding TPOP of its pipe");
          } else {
            fifo.pop_front();
          }
          continue;
        }
        const bool scalar = IsOp(call, "system.set_quant_scalar"),
                   vector = IsOp(call, "system.set_quant_vector");
        const bool push = IsOp(call, "tile.tpush_to_aiv"), pop = IsOp(call, "tile.tpop_from_aic");
        if (!scalar && !vector && !push && !pop) continue;
        const auto found = visible.find(id);
        const auto init = found == visible.end() ? nullptr : found->second;
        if (!init || !init->HasKwarg("acc_push_epilogue")) {
          if (init && (push || pop) && !(init->GetKwarg<int>("dir_mask", 0) & kDirMaskC2V)) {
            error(call, "C2V transfer requires a C2V-enabled initialize_pipe for its pipe id");
          }
          if (scalar || vector || (!init && local.has_fixpipe)) {
            error(call, init ? "set_quant requires an acc_push_epilogue on the matching pipe id"
                             : "Fixpipe operation requires a dominating initialize_pipe for its pipe id");
          }
          continue;
        }
        const auto e = init->GetKwarg<AccPushEpilogue>("acc_push_epilogue");
        if (!ValidateAccPushEpilogue(e).empty()) continue;
        const auto quant = e.at("quant");
        if (scalar || vector) {
          quant_id.reset();
          if ((scalar && !IsScalarAccPushQuant(quant)) || (vector && !IsVectorAccPushQuant(quant))) {
            error(call, "set_quant kind does not match acc_push_epilogue.quant");
            continue;
          }
          try {
            OpRegistry::GetInstance().GetEntry(call->op_->name_).GetDeduceType()(call->args_, call->kwargs_);
            quant_id = id;
            vector_width =
                vector ? As<ConstInt>(As<TileType>(call->args_[0]->GetType())->shape_[1])->value_ : 0;
          } catch (const Error& exception) {
            error(call, exception.what());
          }
          continue;
        }
        if (call->GetKwarg<int>("split", 0) != 0) error(call, "Fixpipe transfers require split=0");
        if (pop && !call->args_.empty()) error(call, "Fixpipe TPOP takes no operands");
        const auto assign = As<AssignStmt>(stmt);
        if (pop && !assign) error(call, "Fixpipe TPOP requires a result target for TFREE");
        if (pop && assign) {
          auto& fifo = retained[id];
          fifo.push_back(assign->var_.get());
          const int slots = init->GetKwarg<int>("slot_num", cross_core_pipe::GetPtoasImplicitSlotNum(1));
          if (fifo.size() > static_cast<std::size_t>(std::max(0, slots))) {
            error(call, "Fixpipe outstanding TPOP count exceeds slot_num");
          }
        }
        if (push && (IsScalarAccPushQuant(quant) || IsVectorAccPushQuant(quant)) && quant_id != id) {
          error(call, "Fixpipe TPUSH requires preceding set_quant with the same pipe id in the same block");
        }
        auto tile = push ? (call->args_.size() == 1 ? As<TileType>(call->args_[0]->GetType()) : nullptr)
                         : As<TileType>(call->GetType());
        if (!tile) {
          if (push) error(call, "Fixpipe TPUSH requires exactly one tile operand");
          continue;
        }
        if (push && IsVectorAccPushQuant(quant) && quant_id == id) {
          auto columns = tile->shape_.size() == 2
                             ? cross_core_pipe::TryGetNonNegativeConstInt(tile->shape_[1])
                             : std::nullopt;
          if (!columns || vector_width < *columns) {
            error(call, "Fixpipe vector controls do not cover the producer columns");
          }
        }
        const auto actual = tile_view_semantics::GetEffectiveTileLayout(*tile);
        if (push) {
          if (tile->memory_space_ != MemorySpace::Acc) {
            error(call, "Fixpipe TPUSH requires an Acc source");
          }
          if (e.at("layout") == "nz2nz" && tile->dtype_ != DataType::FP32) {
            error(call, "NZ2NZ no_convert currently requires an FP32 source");
          }
          if ((quant == "no_convert" && tile->dtype_ != DataType::FP32 && tile->dtype_ != DataType::INT32) ||
              (quant != "no_convert" && tile->dtype_ != AccPushSourceDtype(quant))) {
            error(call, "Fixpipe producer dtype does not match quant mode");
          }
          if (actual != TileLayoutSpec::NZ(tile_view_semantics::kAccFractal)) {
            error(call, "Fixpipe producer requires NZ layout with fractal=1024");
          }
        } else {
          const auto layout = e.at("layout");
          // Only NZ has a prescribed box size. Flat fixpipe consumers
          // are constrained by the element order alone.
          const bool matches = layout == "nz2nz"   ? actual == TileLayoutSpec::NZ()
                               : layout == "nz2nd" ? actual.IsND()
                                                   : actual.IsDN();
          if (!matches) {
            error(call, "Fixpipe consumer layout does not match acc_push_epilogue.layout");
          }
          if (quant != "no_convert" && !AccPushAcceptsResult(quant, DataType::FP32, tile->dtype_)) {
            error(call, "Fixpipe consumer dtype does not match quant mode");
          }
        }
        auto bytes = cross_core_pipe::TryGetTileSlotSizeBytes(tile);
        if (bytes && push && tile->dtype_.GetBit() == 32) {
          const auto result_bytes =
              static_cast<int64_t>(AccPushResultDtype(quant, tile->dtype_).GetBit() / 8);
          *bytes = (*bytes / 4) * result_bytes;
        }
        if (!bytes || *bytes > init->GetKwarg<int>("slot_size", 0)) {
          error(call, "Fixpipe converted tile exceeds slot_size or has a non-static footprint");
        }
      }
      for (auto saved = saved_inits.rbegin(); saved != saved_inits.rend(); ++saved) {
        if (saved->second) {
          visible[saved->first] = *saved->second;
        } else {
          visible.erase(saved->first);
        }
      }
    };
    InitMap visible;
    verify_block(FlattenBody(func->body_), visible);
  }
}

}  // namespace

class MixedKernelExpandedPropertyVerifierImpl : public PropertyVerifier {
 public:
  [[nodiscard]] std::string GetName() const override { return "MixedKernelExpanded"; }

  void Verify(const ProgramPtr& program, std::vector<Diagnostic>& diagnostics) override {
    if (!program) return;
    VerifyFixpipeContracts(program, diagnostics);
    const auto mat_uses = cross_core_pipe::ValidateReservedMatBindings(program);
    for (const auto& [gv, func] : program->functions_) {
      if (!func || !func->body_) continue;
      VerifyRegScopes(func, diagnostics, true);
      if (func->func_type_ == FunctionType::InCore) {
        MixedKernelExpandedVerifier verifier(diagnostics, func->name_);
        verifier.VisitStmt(func->body_);
        verifier.CheckResult();
        continue;
      }
      if (func->func_type_ == FunctionType::AIC || func->func_type_ == FunctionType::AIV) {
        TpopMemoryVerifier verifier(diagnostics, func->name_, func->func_type_);
        verifier.VisitStmt(func->body_);
        const auto mat = mat_uses.find(func.get());
        VerifyReserveAndImportPeerBufferCoverage(
            func, mat == mat_uses.end() ? 0 : static_cast<int>(mat->second.size()), diagnostics);
        VerifyCrossCorePipeSetup(func, diagnostics);
        VerifyInitializePipeOperands(func, diagnostics);
        VerifyTpopTfreeMatching(func, diagnostics);
      }
    }
  }
};

PropertyVerifierPtr CreateMixedKernelExpandedPropertyVerifier() {
  return std::make_shared<MixedKernelExpandedPropertyVerifierImpl>();
}

}  // namespace ir
}  // namespace pypto
