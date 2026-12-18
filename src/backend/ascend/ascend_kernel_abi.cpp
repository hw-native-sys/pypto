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

#include "pypto/backend/ascend/ascend_kernel_abi.h"

#include <algorithm>
#include <any>
#include <cstddef>
#include <map>
#include <string>
#include <utility>

#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/codegen/orchestration/orchestration_codegen.h"
#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"

namespace pypto::backend {
namespace {

bool IsOrdinaryGmTensor(const ir::VarPtr& param, const ir::TensorTypePtr& type) {
  if (param->name_hint_ == "__gm_pipe_buffer" || ir::IsA<ir::DistributedTensorType>(type) ||
      type->tensor_view_) {
    return false;
  }
  // The wrapper must still have a descriptor for every dynamic shape source.
  return std::all_of(type->shape_.begin(), type->shape_.end(),
                     [](const auto& dim) { return ir::IsA<ir::ConstInt>(dim); });
}

// Match the canonicalized form of "if n > 0: for i in range(n)". Index
// promotion is inserted on the comparison but not necessarily on the bound.
bool CanHoistTransfers(const ir::ForStmtPtr& loop, const ir::ExprPtr& guard) {
  // A nonempty loop alone does not guarantee a transfer behind a conditional
  // or an early exit. Restrict preheader placement to straight-line bodies.
  const auto& body = loop->body_->stmts_->stmts_;
  if (!std::all_of(body.begin(), body.end(), [](const auto& stmt) {
        return ir::IsA<ir::AssignStmt>(stmt) || ir::IsA<ir::EvalStmt>(stmt);
      })) {
    return false;
  }
  if (auto trips = ir::transform_utils::EvalConstTripCount(loop)) return *trips > 0;
  if (!guard || ir::transform_utils::EvalConstInt(loop->start_) != 0 ||
      ir::transform_utils::EvalConstInt(loop->step_).value_or(0) <= 0) {
    return false;
  }
  ir::ExprPtr bound;
  if (auto lt = ir::As<ir::Lt>(guard); lt && ir::transform_utils::EvalConstInt(lt->left_) == 0) {
    bound = lt->right_;
  } else if (auto gt = ir::As<ir::Gt>(guard); gt && ir::transform_utils::EvalConstInt(gt->right_) == 0) {
    bound = gt->left_;
  }
  if (!bound) return false;
  if (auto cast = ir::As<ir::Cast>(bound); cast && ir::GetScalarDtype(cast) == DataType::INDEX) {
    bound = cast->operand_;
  }
  return ir::AsVarLike(bound) && bound == loop->stop_;
}

/// Plan a single dominating resolution per slot. Only direct tile transfers
/// consume a pointer here. All other expression uses conservatively stay eager.
class DeferredGmPlanner : public ir::IRVisitor {
 public:
  void Plan(const ir::Function& func, AscendKernelAbi& abi) {
    size_t slot = 0;
    for (const auto& param : func.params_) {
      auto tensor = ir::AsTensorTypeLike(param->GetType());
      if (!tensor) continue;
      if (IsOrdinaryGmTensor(param, tensor)) {
        auto& candidate = candidates_[slot];
        candidate.dtype = tensor->dtype_;
        aliases_[param.get()] = &candidate;
      }
      ++slot;
    }
    Walk(func.body_, {});
    for (const auto& [index, candidate] : candidates_) {
      if (candidate.before && !candidate.eager) {
        abi.deferred_gm_slots.emplace(index,
                                      AscendKernelAbi::DeferredGmAddress{candidate.dtype, candidate.before});
      }
    }
  }

 private:
  struct Candidate {
    DataType dtype;
    ir::StmtPtr before;
    const ir::ControlFlowBody* branch = nullptr;
    bool eager = false;
  };
  struct Region {
    const ir::ControlFlowBody* branch = nullptr;
    ir::ExprPtr guard;
    ir::ForStmtPtr loop;
  };

  Candidate* Lookup(const ir::ExprPtr& expr) const {
    const auto it = aliases_.find(ir::AsVarLike(expr).get());
    return it == aliases_.end() ? nullptr : it->second;
  }

  void VisitVarLike_(const ir::VarPtr& var) override {
    if (auto* candidate = Lookup(var)) candidate->eager = true;
  }

  void Walk(const ir::StmtPtr& stmt, const Region& region) {
    if (auto seq = ir::As<ir::SeqStmts>(stmt)) {
      for (const auto& child : seq->stmts_) Walk(child, region);
    } else if (auto branch = ir::As<ir::IfStmt>(stmt); branch && !region.loop) {
      VisitExpr(branch->condition_);
      WalkBranch(branch->then_body_, branch->condition_);
      if (branch->else_body_) WalkBranch(branch->else_body_, nullptr);
    } else if (auto loop = ir::As<ir::ForStmt>(stmt);
               loop && !region.loop && CanHoistTransfers(loop, region.guard)) {
      WalkLoop(loop, region);
    } else if (auto assign = ir::As<ir::AssignStmt>(stmt)) {
      WalkValue(stmt, assign->value_, assign->var_, region);
    } else if (auto eval = ir::As<ir::EvalStmt>(stmt)) {
      WalkValue(stmt, eval->expr_, nullptr, region);
    } else if (auto ret = ir::As<ir::ReturnStmt>(stmt)) {
      // A returned tensor handle describes an in-place output. It emits no read.
      for (const auto& value : ret->value_) {
        if (!ir::AsVarLike(value)) VisitExpr(value);
      }
    } else {
      // Unknown control flow, including loops that may not run. The base
      // visitor marks every tensor referenced in the subtree as eager.
      VisitStmt(stmt);
    }
  }

  void WalkBranch(const ir::ControlFlowBodyPtr& body, const ir::ExprPtr& guard) {
    Walk(body->stmts_, {body.get(), guard, nullptr});
    // A tensor merging through a phi may escape the defining branch.
    for (const auto& value : body->yield_values_) VisitExpr(value);
  }

  void WalkLoop(const ir::ForStmtPtr& loop, const Region& region) {
    VisitExpr(loop->start_);
    VisitExpr(loop->stop_);
    VisitExpr(loop->step_);
    for (const auto& arg : loop->iter_args_) {
      if (auto* candidate = Lookup(arg->initValue_)) {
        aliases_[arg.get()] = candidate;
      } else {
        VisitExpr(arg->initValue_);
      }
    }
    Walk(loop->body_->stmts_, {region.branch, nullptr, loop});
    // PTO binds in-place tensor carries to the initial view. Require the
    // backedge to refer to that same parameter before reusing its pointer.
    for (size_t i = 0; i < loop->body_->yield_values_.size(); ++i) {
      const auto& value = loop->body_->yield_values_[i];
      auto* initial = Lookup(loop->iter_args_.at(i));
      if (initial && initial == Lookup(value)) {
        aliases_[loop->return_vars_.at(i).get()] = initial;
      } else {
        if (initial) initial->eager = true;
        VisitExpr(value);
      }
    }
  }

  void WalkValue(const ir::StmtPtr& stmt, const ir::ExprPtr& value, const ir::VarPtr& result,
                 const Region& region) {
    if (auto* alias = Lookup(value); alias && result) {
      aliases_[result.get()] = alias;
      return;
    }
    const auto call = ir::As<ir::Call>(value);
    const bool store = call && ir::IsOp(call, "tile.store");
    if (!call || (!store && !ir::IsOp(call, "tile.load")) || call->args_.size() < 3) {
      VisitExpr(value);
      return;
    }
    const size_t operand = store ? 2 : 0;
    auto* candidate = Lookup(call->args_[operand]);
    if (!candidate || !call->attrs_.empty()) {
      VisitExpr(value);
      return;
    }
    for (size_t i = 0; i < call->args_.size(); ++i) {
      if (i != operand) VisitExpr(call->args_[i]);
    }
    if (store && result) aliases_[result.get()] = candidate;
    if (!candidate->before) {
      candidate->before = region.loop ? region.loop : stmt;
      candidate->branch = region.branch;
    } else if (candidate->branch && candidate->branch != region.branch) {
      candidate->eager = true;
    }
  }

  std::map<size_t, Candidate> candidates_;
  std::map<const ir::Var*, Candidate*> aliases_;
};

class KernelAbiVisitor : public ir::IRVisitor {
 public:
  KernelAbiVisitor(AscendKernelAbi& abi, const std::string& function_name, bool count_runtime_fifo)
      : abi_(abi), function_name_(function_name), count_runtime_fifo_(count_runtime_fifo) {}

  void VisitExpr_(const ir::CallPtr& call) override {
    // These are InCore operators. Submit nodes launch tasks and are traversed
    // by the base visitor, which still visits any nested expressions.
    abi_.uses_sdma_workspace |= ir::IsOp(call, "prefetch.make_context");
    abi_.uses_deferred_completion |= ir::IsOp(call, "pld.system.defer_wait");
    abi_.uses_urma_transfer |= ir::IsOp(call, "pld.tensor.put_async") ||
                               ir::IsOp(call, "pld.tensor.get_async") ||
                               ir::IsOp(call, "pld.system.make_session") ||
                               ir::IsOp(call, "pld.tile.get_async") || ir::IsOp(call, "pld.tile.put_async");
    abi_.uses_spmd_block_ops |=
        ir::IsOp(call, "tile.get_block_idx") || ir::IsOp(call, "tile.get_block_num") ||
        ir::IsOp(call, "buffer.get_block_idx") || ir::IsOp(call, "buffer.get_block_num");
    abi_.uses_subblock_param |=
        ir::IsOp(call, "tile.get_subblock_idx") || ir::IsOp(call, "buffer.get_subblock_idx");
    if (!abi_.uses_l2_bypass_load && (ir::IsOp(call, "tile.load") || ir::IsOp(call, "tile.gather_row"))) {
      abi_.uses_l2_bypass_load =
          static_cast<ir::CachePolicy>(call->GetKwarg<int>("cache", 0)) == ir::CachePolicy::kBypass;
    }
    if (count_runtime_fifo_) {
      if (ir::IsOp(call, "tile.tpush_to_aic")) {
        abi_.runtime_split_fifo_push_count += IsSplitEndpoint(call);
      } else if (ir::IsOp(call, "tile.tpop_from_aic")) {
        abi_.runtime_split_fifo_pop_count += IsSplitEndpoint(call);
      } else if (ir::IsOp(call, "system.talloc_to_aic")) {
        abi_.needs_runtime_split_fifo_bridge |= IsSplitEndpoint(call);
      }
    }
    IRVisitor::VisitExpr_(call);
  }

 private:
  [[nodiscard]] bool IsSplitEndpoint(const ir::CallPtr& call) const {
    for (const auto& [key, value] : call->kwargs_) {
      if (key != "split") continue;
      // A bool is stored separately from an integer by the IR bindings.
      const auto* split = std::any_cast<int>(&value);
      if (split == nullptr) throw InvalidRuntimeSplitAttribute(function_name_, call);
      return *split != 0;
    }
    return false;
  }

  AscendKernelAbi& abi_;
  const std::string& function_name_;
  bool count_runtime_fifo_;
};

}  // namespace

InvalidRuntimeSplitAttribute::InvalidRuntimeSplitAttribute(const std::string& function_name, ir::CallPtr call)
    : RuntimeError(function_name + ": cross-core split attribute must be an integer"),
      call_(std::move(call)) {}

AscendKernelAbi AnalyzeAscendKernelAbi(const ir::FunctionPtr& func, const Backend& backend, bool emit_c) {
  CHECK(func != nullptr) << "Cannot analyze the Ascend kernel ABI of a null function";
  const auto& spec = backend.RequireExtension<AscendTargetSpec>().kernel_abi;

  AscendKernelAbi abi;
  const bool is_split = func->GetSplitMode().has_value();
  abi.requires_dual_aiv_dispatch = is_split || func->GetAttr<bool>(ir::kAttrDualAivDispatch, false);

  // Core inference only accepts functions that have been lowered to AIC or AIV.
  const bool is_vector =
      (func->func_type_ == ir::FunctionType::AIC || func->func_type_ == ir::FunctionType::AIV) &&
      codegen::InferFunctionCoreType(func) == ir::CoreType::VECTOR;
  const std::string& name = func->name_;
  constexpr char kSecondLaneSuffix[] = "__aiv1";
  constexpr size_t kSuffixLength = sizeof(kSecondLaneSuffix) - 1;
  if (is_split && is_vector && name.size() >= kSuffixLength &&
      name.compare(name.size() - kSuffixLength, kSuffixLength, kSecondLaneSuffix) == 0) {
    abi.fixed_subblock_id = 1;
  }

  const bool count_runtime_fifo = abi.requires_dual_aiv_dispatch && is_vector &&
                                  !abi.fixed_subblock_id.has_value() && spec.requires_runtime_subblock_bridge;
  if (func->body_) {
    KernelAbiVisitor visitor(abi, name, count_runtime_fifo);
    visitor.VisitStmt(func->body_);
  }
  if (emit_c && spec.supports_deferred_gm_addresses && func->func_type_ == ir::FunctionType::AIV &&
      func->ir_stage_ != ir::FunctionIRStage::Buffer && func->body_ &&
      func->GetAttr<bool>(ir::kAttrDeferGmAddresses, false)) {
    DeferredGmPlanner().Plan(*func, abi);
  }
  abi.uses_raw_dispatch_args =
      abi.uses_deferred_completion || abi.uses_urma_transfer || !abi.deferred_gm_slots.empty();
  // 910's runtime supplies the distance to the uncached GM alias. 950
  // expresses the bypass policy in the load instruction.
  abi.uses_l2_cache_offset = abi.uses_l2_bypass_load && spec.uses_l2_bypass_alias_offset;
  abi.needs_runtime_split_fifo_bridge |=
      abi.runtime_split_fifo_push_count != 0 || abi.runtime_split_fifo_pop_count != 0;
  abi.needs_runtime_aiv_lane_prologue_strip = func->func_type_ == ir::FunctionType::AIV &&
                                              abi.requires_dual_aiv_dispatch && abi.uses_subblock_param &&
                                              spec.strips_no_split_single_lane_prologue_guard;
  return abi;
}

}  // namespace pypto::backend
