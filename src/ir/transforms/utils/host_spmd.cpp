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

#include "pypto/ir/transforms/utils/host_spmd.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_set>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/utils/collective_operand_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"

namespace pypto::ir {

void CheckHostWorkers(const std::vector<int32_t>& workers, const Span& span) {
  CHECK_SPAN(!workers.empty(), span) << "pld.spmd requires a non-empty worker list";
  std::unordered_set<int32_t> seen;
  for (auto worker : workers) {
    CHECK_SPAN(worker >= 0 && seen.insert(worker).second, span)
        << "pld.spmd requires unique nonnegative workers, got " << worker;
  }
}

size_t HostSpmdPlan::Source(const ExprPtr& arg) const {
  auto it = sources.find(AsVarLike(arg).get());
  CHECK_SPAN(it != sources.end(), arg->span_)
      << "pld.spmd expects a captured tensor, tensor array selection or affine slice";
  return it->second;
}

HostSpmdPlan InspectHostSpmd(const FunctionPtr& wrapper, const ProgramPtr& program) {
  HostSpmdPlan plan;
  for (size_t i = 0; i < wrapper->params_.size(); ++i) {
    plan.sources.emplace(wrapper->params_[i].get(), i);
  }
  for (const auto& stmt : transform_utils::FlattenToStmts(wrapper->body_)) {
    auto assign = As<AssignStmt>(stmt);
    auto eval = As<EvalStmt>(stmt);
    if (auto ret = As<ReturnStmt>(stmt)) {
      CHECK_SPAN(ret->value_.empty(), stmt->span_) << "A pld.spmd result cannot escape its scope";
      continue;
    }
    CHECK_SPAN(assign || eval, stmt->span_) << "pld.spmd only supports straight-line argument preparation";
    auto expr = assign ? assign->value_ : eval->expr_;
    CHECK_SPAN(!IsA<Submit>(expr), stmt->span_) << "Nested pl.submit is not supported inside pld.spmd";
    auto call = As<Call>(expr);
    const auto roles =
        call && !IsA<GlobalVar>(call->op_) ? GetCollectiveOperandRoles(call->op_) : std::nullopt;
    if (roles && OpRegistry::GetInstance().GetEntry(call->op_->name_).IsInternalOnly()) {
      // LowerHostTensorCollectives forwards whole windows in ABI order. In
      // particular there are no per-rank expressions for a runtime-sized group.
      CHECK_SPAN(eval && !plan.dispatch && plan.preparation.empty(), stmt->span_)
          << "A HOST collective wrapper must contain exactly one builtin dispatch";
      CHECK_SPAN(!call->HasAttr(kAttrWorker) && !call->HasAttr(kAttrWorkers), stmt->span_)
          << "Collective placement belongs to the enclosing HOST SPMD call";
      plan.dispatch = call;
      plan.collective = roles;
      continue;
    }
    if (call && IsA<GlobalVar>(call->op_)) {
      CHECK_SPAN(!plan.dispatch, stmt->span_) << "pld.spmd requires exactly one CHIP call";
      plan.dispatch = call;
      plan.chip = program->GetFunction(call->op_->name_);
      CHECK_SPAN(plan.chip && plan.chip->level_ == Level::CHIP && plan.chip->role_ == Role::Orchestrator &&
                     plan.chip->func_type_ != FunctionType::Graph,
                 stmt->span_)
          << "pld.spmd must dispatch a CHIP orchestrator";
      CHECK_SPAN(!call->HasAttr(kAttrWorker), stmt->span_)
          << "pld.spmd supplies placement, remove worker= or device= from the CHIP call";
      continue;
    }
    CHECK_SPAN(assign && !plan.dispatch, stmt->span_)
        << "pld.spmd allows only pure argument preparation before its CHIP call";
    auto source = AsVarLike(expr);
    if (call && (IsOp(call, "tensor.slice") || IsOp(call, "tensor_array.get_element"))) {
      CHECK_SPAN(!IsA<DistributedTensorType>(call->args_.front()->GetType()), call->span_)
          << "pld.spmd requires a whole communication window. Slice it inside the CHIP orchestrator";
      source = AsVarLike(call->args_.front());
    } else if (call) {
      CHECK_SPAN(IsOp(call, "tensor.read") || IsOp(call, "dist.rank_idx") ||
                     IsOp(call, "pld.system.num_workers") || IsOp(call, "pld.system.world_size"),
                 stmt->span_)
          << "Unsupported operation in pld.spmd argument preparation: " << call->op_->name_;
    }
    if (source) {
      if (auto it = plan.sources.find(source.get()); it != plan.sources.end()) {
        plan.sources.emplace(assign->var_.get(), it->second);
      }
    }
    plan.preparation.push_back(assign);
  }
  CHECK_SPAN(plan.dispatch, wrapper->span_) << "pld.spmd requires exactly one CHIP call";
  return plan;
}

}  // namespace pypto::ir
