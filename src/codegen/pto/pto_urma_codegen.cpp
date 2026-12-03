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
#include <cstdint>
#include <string>
#include <vector>

#include "pypto/backend/ascend/ascend_urma_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_handler.h"
#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/core/logging.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/scalar_expr.h"

namespace pypto::codegen {
namespace {

constexpr char kSessionRef[] = R"(!emitc.opaque<"pto::comm::AsyncSession&">)";

}  // namespace

void PTOCodegen::EmitUrmaMakeSession(const ir::CallPtr& op) {
  CHECK_SPAN(backend_->GetExtension<backend::AscendUrmaSpec>() != nullptr, op->span_)
      << "pld.system.make_session requires the A5 backend";
  const auto workspace = NewTemp();
  const std::string signature = "(!pto.ptr<i64>) -> !pto.ptr<i8, gm>";
  urma_adapter_signatures_["pypto_urma_workspace"] = signature;
  Emit(workspace + " = func.call @pypto_urma_workspace(" + GetExprAsCode(op->args_[0]) + ") : " + signature);
  const auto session = GetCurrentResultVar() ? GetCurrentResultTarget() : NewTemp();
  const auto ok = NewTemp();
  Emit(session + ", " + ok + " = pto.comm.build_urma_session workspace(" + workspace +
       " : !pto.ptr<i8, gm>) -> !pto.async_session<urma>, i1");
  urma_adapter_signatures_["pypto_urma_check_status"] = "(!pto.ptr<i64>, i1)";
  Emit("func.call @pypto_urma_check_status(" + GetDeferredCompletionRawArgsSSA() + ", " + ok +
       ") : (!pto.ptr<i64>, i1) -> ()");
  SetCurrentExprValue(session);
}

void PTOCodegen::EmitUrmaScatterGet(const ir::CallPtr& op) {
  const auto dst = ir::AsVarLike(op->args_[0]);
  const auto src = ir::AsVarLike(op->args_[2]);
  INTERNAL_CHECK_SPAN(dst && src, op->span_) << "Scatter GET endpoints must be materialized tensor variables";
  // The first tuple element borrows the submitted destination's view and storage.
  if (GetCurrentResultVar()) fs_.urma_get_destinations[GetCurrentResultVar().get()] = dst;
  const auto type = ir::AsTensorTypeLike(dst->GetType());
  const auto bits = type->dtype_.GetBit();
  CHECK_SPAN(bits >= 8 && bits % 8 == 0, op->span_) << "pld.tile.get_async requires byte-sized elements";
  constexpr int64_t kMaxBytes = int64_t{256} << 20;
  int64_t fixed_bytes = static_cast<int64_t>(bits / 8);
  std::vector<ir::ExprPtr> dynamic_dims;
  for (const auto& dim : type->shape_) {
    if (auto extent = ir::As<ir::ConstInt>(dim)) {
      CHECK_SPAN(extent->value_ > 0 && extent->value_ <= kMaxBytes / fixed_bytes, op->span_)
          << "URMA Scatter GET requires 1 byte through 256 MiB per request";
      fixed_bytes *= extent->value_;
    } else {
      dynamic_dims.push_back(dim);
    }
  }
  std::string bytes = GetOrEmitConstant(fixed_bytes, DataType::INT64);
  for (const auto& dim : dynamic_dims) {
    // Saturate each factor before multiplying. An oversized dynamic request
    // must reach the helper's range diagnostic even when the product would wrap.
    auto limit = GetOrEmitConstant(kMaxBytes + 1, DataType::INT64);
    auto extent = EmitCastToI64(dim, GetExprAsCode(dim));
    auto factor = NewTemp(), partial = NewTemp(), product = NewTemp();
    Emit(factor + " = arith.minui " + extent + ", " + limit + " : i64");
    Emit(partial + " = arith.minui " + bytes + ", " + limit + " : i64");
    Emit(product + " = arith.muli " + partial + ", " + factor + " : i64");
    bytes = product;
  }

  const auto peer = EmitCastToI64(op->args_[1], GetExprAsCode(op->args_[1]));
  const auto element = GetTypeString(type->dtype_);
  const std::string ptr = "!pto.ptr<" + element + ">";
  const auto suffix = element.rfind("!pto.", 0) == 0 ? element.substr(5) : element;
  const auto mode = op->GetAttr<std::string>(ir::kAttrGetCompletionMode);
  INTERNAL_CHECK_SPAN(mode == "wait" || mode == "defer", op->span_) << "missing Scatter GET completion mode";
  const bool native = mode == "wait";
  const auto name = (native ? "pypto_urma_prepare_scatter_" : "pypto_urma_scatter_get_") + suffix;
  const auto signature = std::string("(!pto.ptr<i64>, !pto.ptr<i64>, ") + kSessionRef + ", !pto.ptr<ui8>, " +
                         ptr + ", " + ptr + ", i64, i64)";

  const auto& params = fs_.current_function->params_;
  const auto scratch = std::find_if(params.begin(), params.end(), [](const auto& param) {
    return param->name_hint_ == backend::kUrmaScatterScratchParam;
  });
  CHECK_SPAN(scratch != params.end(), op->span_)
      << "URMA Scatter GET requires materialized GM descriptor scratch";
  const auto buffer = ir::AsTensorTypeLike((*scratch)->GetType());
  const auto extent =
      buffer && buffer->shape_.size() == 1 ? ir::As<ir::ConstInt>(buffer->shape_[0]) : nullptr;
  const auto* urma = backend_->GetExtension<backend::AscendUrmaSpec>();
  CHECK_SPAN(
      urma && extent && buffer->dtype_ == DataType::UINT8 && extent->value_ >= urma->scatter_scratch_bytes,
      op->span_)
      << "URMA Scatter descriptor scratch must cover every physical sender";
  const auto session = GetExprAsCode(op->args_[3]);
  // PTOAS lowers a native session in an external function signature by value.
  // Bind a C++ reference so the adapter shares the builder's mutable session.
  const auto session_ref = NewTemp();
  Emit(session_ref + " = builtin.unrealized_conversion_cast " + session + " : !pto.async_session<urma> to " +
       kSessionRef);
  const auto args = GetDeferredCompletionRawArgsSSA() + ", " + GetCommCtxSSAFor(src.get()) + ", " +
                    session_ref + ", " + GetTensorBasePtr(*scratch) + ", " + GetTensorBasePtr(dst) + ", " +
                    GetTensorBasePtr(src) + ", " + bytes + ", " + peer;
  const std::string call = "func.call @" + name + "(" + args + ") : " + signature;
  if (!native) {
    urma_adapter_signatures_[name] = signature;
    Emit(call + " -> ()");
    return;
  }

  const std::string desc_type = "!pto.ptr<i8, gm>";
  const auto segments = NewTemp(), sources = NewTemp();
  urma_adapter_signatures_[name] = signature + " -> " + desc_type;
  Emit(segments + " = " + call + " -> " + desc_type);
  const auto source_sig = "(" + desc_type + ") -> " + desc_type;
  urma_adapter_signatures_["pypto_urma_scatter_source"] = source_sig;
  Emit(sources + " = func.call @pypto_urma_scatter_source(" + segments + ") : " + source_sig);
  const auto one = GetOrEmitConstant(int64_t{1}, DataType::UINT32);
  constexpr const char* policies[] = {"one_cqe", "no_cqe", "final"};
  constexpr const char* modes[] = {"immediate", "defer", "defer_and_submit"};
  std::string attrs =
      std::string("cqe_policy = #pto.urma_cqe_policy<") + policies[op->GetKwarg<int>("cqe_policy", 0)] +
      ">, submit_mode = #pto.async_submit_mode<" + modes[op->GetKwarg<int>("submit_mode", 0)] + ">";
  if (auto batch = op->GetKwarg<ir::ExprPtr>("batch_size")) {
    attrs += ", batch_size = " + std::to_string(GetConstIntValue(batch)) + " : ui32";
  }
  const auto event = NewTemp(), ok = NewTemp();
  const auto count = ", " + one + " : " + desc_type + ", ui32)";
  Emit(event + ", " + ok + " = pto.comm.tget_async_scatter sources(" + sources + count + " segments(" +
       segments + count + " session(" + session + " : !pto.async_session<urma>) {" + attrs +
       "} -> !pto.async_event<urma>, i1");
  Emit("func.call @pypto_urma_check_status(" + GetDeferredCompletionRawArgsSSA() + ", " + ok +
       ") : (!pto.ptr<i64>, i1) -> ()");
  if (GetCurrentResultVar()) {
    fs_.urma_events[GetCurrentResultVar().get()] = event;
    fs_.urma_event_sessions[event] = session;
  }
}

void PTOCodegen::EmitUrmaWaitEvent(const ir::CallPtr& op) {
  const auto event = GetExprAsCode(op->args_[0]);
  const auto session = fs_.urma_event_sessions.find(event);
  CHECK_SPAN(session != fs_.urma_event_sessions.end(), op->span_)
      << "wait_event requires a native Scatter GET";
  const auto done = GetCurrentResultVar() ? GetCurrentResultTarget() : NewTemp();
  Emit(done + " = pto.comm.wait_async_event(" + event + ", " + session->second +
       " : !pto.async_event<urma>, !pto.async_session<urma>) -> i1");
  SetCurrentExprValue(done);
}
}  // namespace pypto::codegen
