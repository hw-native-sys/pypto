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
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_pto_ops.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/backend/common/op_rules.h"
#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "pypto/ir/verifier/verifier.h"

namespace pypto {
namespace ir {

namespace {

/// Flags every `tile.store` that drains an Acc-resident tile into a GM tensor
/// the cube fix-pipe cannot produce. Two independent conditions must hold.
///
/// **The destination must be in the backend's whitelist.** The fix-pipe writes
/// an accumulator to global memory through a fixed destination set
/// (INT32/FP32/FP16/BF16, checked by the registered store rule). An
/// INT8/INT16 destination is not in it, and ptoas rejects the resulting
/// `pto.tstore` -- but only after codegen, pointing at a line in a generated
/// `.pto` the user never wrote. One such program also tends to trip a *second*,
/// unrelated-looking op downstream (an int8 zero-init lowers to a
/// `pto.texpands` with the same illegal dtype), so the late diagnostic names
/// two symptoms and never the cause.
///
/// **The fix-pipe must be able to reach that destination from *this* source.**
/// The whitelist is a set of destinations, not of conversions: it says nothing
/// about which accumulator each one can come from. The unscaled writeback
/// performs exactly one conversion, `f32 -> f16` / `f32 -> bf16`
/// (`CubeWritebackSupportsDataType`), so an INT32 accumulator can only leave as
/// INT32 -- an int8 x int8 matmul stored straight into an FP32 tensor passes the
/// whitelist and is still a dequantization with no scale. (The rejected pairs are
/// not all dequantizations: a float accumulator reaching an integer destination
/// is a quantization, and integer to narrower integer a requantization. All three
/// carry a scale, and `DescribeCubeWritebackScaledConversion` names the right one
/// so the diagnostic does not mislabel two cases out of three.) ptoas accepts it; ccec
/// then fails inside pto-isa's `TStoreAcc` ("the 2nd parameter maybe need a type
/// '__cc__ float *'"), and where the shape lets it compile the kernel returns
/// the raw accumulator bits reinterpreted as the destination type.
///
/// Checking here -- the first point at which memory spaces are resolved -- lets
/// the error carry the original `Span` and name the one decision behind both.
class AccToGmStoreVisitor : public IRVisitor {
 public:
  AccToGmStoreVisitor(std::vector<Diagnostic>& diagnostics, std::string func_name,
                      const backend::Backend* backend)
      : diagnostics_(diagnostics), func_name_(std::move(func_name)), backend_(backend) {}

  void VisitExpr_(const CallPtr& op) override {
    CheckStore(op);
    IRVisitor::VisitExpr_(op);
  }

  // `tile.store` is an operator, and a Submit launches a Function, so a Submit
  // cannot carry one today. Funnelling it through the Call view anyway keeps
  // this verifier correct if that ever changes, and costs one null-safe IsOp.
  void VisitExpr_(const SubmitPtr& op) override {
    if (op) CheckStore(SubmitToCallView(op));
    IRVisitor::VisitExpr_(op);
  }

 private:
  /// `tile.store(tile, offsets, output_tensor, ...)` -- args[0] is the source
  /// tile, args[2] the GM destination.
  static constexpr size_t kSourceTileArg = 0;
  static constexpr size_t kOutputTensorArg = 2;

  void CheckStore(const CallPtr& call) {
    if (!IsOp(call, "tile.store")) return;

    const auto& args = call->args_;
    if (args.size() <= kOutputTensorArg) return;

    auto source_tile = args[kSourceTileArg];
    auto dest_tensor = args[kOutputTensorArg];
    if (!source_tile || !dest_tensor) return;

    auto tile_type = As<TileType>(source_tile->GetType());
    // memory_space_ is nullopt before InferTileMemorySpace resolves it; this
    // verifier only runs after, but a tile with an unresolved space is not
    // something we can classify, so leave it to the downstream check.
    if (!tile_type || !tile_type->memory_space_.has_value()) return;

    // The FIXPIPE epilogue configures the cube's L0C drain, so it is meaningless
    // on a Vec source -- that store is an MTE3 DMA with no fix-pipe in the path.
    // Checked before the Acc filter below: ptoas does reject it ("reluPreMode is
    // only valid with src loc=acc"), but only against a line in a generated
    // `.pto`, and a `pre_quant` on a Vec source it accepts outright and then
    // ignores.
    const auto scale_tile = GetFixpipeScaleOperand(call);
    const bool has_epilogue = scale_tile || GetOptionalDoubleKwarg(call->kwargs_, "pre_quant").has_value() ||
                              call->GetKwarg<bool>("pre_relu", false);
    if (*tile_type->memory_space_ != MemorySpace::Acc) {
      if (has_epilogue) {
        diagnostics_.emplace_back(
            DiagnosticSeverity::Error, "AccToGmStoreValid", /*error_code=*/1,
            "tile.store carries a FIXPIPE epilogue (pre_quant / pre_relu) but its source tile is " +
                MemorySpaceToString(*tile_type->memory_space_) + "-resident, not Acc (function '" +
                func_name_ +
                "'). The epilogue is part of the cube's accumulator writeback, and a store from the "
                "vector unit has no fix-pipe to configure; scale and activate with ordinary vector "
                "ops instead -- pl.maximum(pl.mul(tile, scale), 0.0).",
            call->span_);
      }
      return;
    }

    auto tensor_type = AsTensorTypeLike(dest_tensor->GetType());
    if (!tensor_type) return;

    const auto& dtype = tensor_type->dtype_;
    const auto& src_dtype = tile_type->dtype_;

    if (scale_tile) {
      // The packed vector modes are validated by tile.store type deduction.
      // The scalar scale-bearing table below describes different ISA overloads.
      if (backend_->GetMemSize(MemorySpace::Scaling) == 0) {
        diagnostics_.emplace_back(DiagnosticSeverity::Error, "AccToGmStoreValid", 1,
                                  "tile.store with a FIXPIPE scale tile requires A5 Scaling memory",
                                  call->span_);
      }
      return;
    }

    // This verifier owns the FIXPIPE dtype contract. A combined atomic or NZ
    // store also has independent target rules. Query its ordinary GM writeback
    // in that case so an unrelated failure cannot be reported as a dtype error.
    CallPtr writeback = call;
    if (call->GetKwarg<int>("atomic", 0) != 0 ||
        (tensor_type->tensor_view_ && tensor_type->tensor_view_->layout == TensorLayout::NZ)) {
      auto operands = args;
      operands[kOutputTensorArg] = std::make_shared<Var>(
          "dst", std::make_shared<TensorType>(tensor_type->shape_, dtype, std::nullopt), call->span_);
      auto kwargs = call->kwargs_;
      kwargs.erase(
          std::remove_if(kwargs.begin(), kwargs.end(), [](const auto& kw) { return kw.first == "atomic"; }),
          kwargs.end());
      writeback = std::make_shared<Call>(call->op_, std::move(operands), std::move(kwargs), call->span_);
    }
    const auto support = backend_->CheckOpSupport(writeback);
    if (support.status != backend::OpSupportStatus::Unsupported) return;
    const auto& arch = backend_->RequireExtension<backend::AscendTargetSpec>().toolchain.pto_target_arch;
    std::string context;
    if (GetOptionalDoubleKwarg(call->kwargs_, "pre_quant")) {
      context = "a '" + src_dtype.ToString() + "' cube accumulator cannot be stored into a '" +
                dtype.ToString() + "' global tensor with a pre_quant scale on the '" + arch +
                "' backend (function '" + func_name_ + "'): ";
    } else if (!backend::SupportsAscendAccToGmDtype(dtype)) {
      context = "cube accumulator cannot be stored directly into a '" + dtype.ToString() +
                "' global tensor on the '" + arch + "' backend (function '" + func_name_ + "'). ";
    } else {
      context = "a '" + src_dtype.ToString() + "' cube accumulator cannot be stored into a '" +
                dtype.ToString() + "' global tensor (function '" + func_name_ + "'): ";
    }
    diagnostics_.emplace_back(DiagnosticSeverity::Error, "AccToGmStoreValid", 1, context + support.reason,
                              call->span_);
  }

  std::vector<Diagnostic>& diagnostics_;
  std::string func_name_;
  const backend::Backend* backend_;
};

}  // namespace

class AccToGmStoreValidPropertyVerifierImpl : public PropertyVerifier {
 public:
  [[nodiscard]] std::string GetName() const override { return "AccToGmStoreValid"; }

  void Verify(const ProgramPtr& program, std::vector<Diagnostic>& diagnostics) override {
    if (!program) return;
    // The destination whitelist is a backend fact. Several codegen tests drive
    // passes with no backend configured; there is nothing to verify against
    // then, and guessing a profile would reject programs the real target
    // accepts. Both lookups below CHECK-fail when unconfigured, so probe first.
    if (!backend::BackendConfig::IsConfigured()) return;
    const auto* ctx = PassContext::Current();
    const backend::Backend* backend =
        ctx != nullptr ? ctx->TryGetBackend() : backend::BackendConfig::GetBackend();
    if (backend == nullptr) return;

    for (const auto& [global_var, func] : program->functions_) {
      if (!func) continue;
      AccToGmStoreVisitor visitor(diagnostics, func->name_, backend);
      visitor.VisitFunction(func);
    }
  }
};

PropertyVerifierPtr CreateAccToGmStoreValidPropertyVerifier() {
  return std::make_shared<AccToGmStoreValidPropertyVerifierImpl>();
}

}  // namespace ir
}  // namespace pypto
