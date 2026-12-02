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

/**
 * @file warning_signature_contract.cpp
 * @brief Advisory checks on declared tensor directions, return slots, and task arguments.
 */

#include <algorithm>
#include <cstddef>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "pypto/core/error.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/program.h"
#include "pypto/ir/span.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/printer.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "pypto/ir/verifier/diagnostic_check_registry.h"
#include "pypto/ir/verifier/verifier.h"

namespace pypto {
namespace ir {
namespace {

bool HasContract(const FunctionPtr& func) {
  return func && func->func_type_ != FunctionType::Inline && func->func_type_ != FunctionType::SIMT &&
         func->func_type_ != FunctionType::VF;
}

// The enum's numeric values place Out before InOut.
int DirectionRank(ParamDirection dir) {
  if (dir == ParamDirection::In) {
    return 0;
  }
  return dir == ParamDirection::InOut ? 1 : 2;
}

class ParamDirectionOrderVerifier : public PropertyVerifier {
 public:
  [[nodiscard]] std::string GetName() const override { return "ParamDirectionOrder"; }

  void Verify(const ProgramPtr& program, std::vector<Diagnostic>& diagnostics) override {
    if (!program) {
      return;
    }
    for (const auto& [gv, func] : program->functions_) {
      if (!HasContract(func) || func->param_directions_.size() != func->params_.size()) {
        continue;
      }
      size_t previous = func->params_.size();  // No preceding tensor yet.
      for (size_t i = 0; i < func->params_.size(); ++i) {
        const auto& param = func->params_[i];
        if (!param || !AsTensorTypeLike(param->GetType())) {
          continue;
        }
        const auto dir = func->param_directions_[i];
        if (previous != func->params_.size() &&
            DirectionRank(dir) < DirectionRank(func->param_directions_[previous])) {
          diagnostics.emplace_back(
              DiagnosticSeverity::Warning, GetName(), 1005,
              "In function '" + func->name_ + "', tensor parameter '" + param->name_hint_ + "' (" +
                  ParamDirectionToString(dir) + ") follows '" + func->params_[previous]->name_hint_ + "' (" +
                  ParamDirectionToString(func->param_directions_[previous]) +
                  "). Order tensor parameters In -> InOut -> Out. Scalar parameters may appear anywhere.",
              param->span_.is_valid() ? param->span_ : func->span_);
          break;
        }
        previous = i;
      }
    }
  }
};

bool MatchesWritableTensor(const TypePtr& actual, const TypePtr& expected) {
  const auto ret = AsTensorTypeLike(actual);
  const auto param = AsTensorTypeLike(expected);
  if (!ret || ret->GetKind() != param->GetKind() || ret->dtype_ != param->dtype_ ||
      ret->shape_.size() != param->shape_.size()) {
    return false;
  }
  for (size_t d = 0; d < ret->shape_.size(); ++d) {
    if (!ret->shape_[d] || !param->shape_[d] ||
        ProveValidExtentEqual(ret->shape_[d], param->shape_[d]) != ProofResult::kTrue) {
      return false;
    }
  }
  return true;
}

class ReturnWritableContractVerifier : public PropertyVerifier {
 public:
  [[nodiscard]] std::string GetName() const override { return "ReturnWritableContract"; }

  void Verify(const ProgramPtr& program, std::vector<Diagnostic>& diagnostics) override {
    if (!program) {
      return;
    }
    for (const auto& [gv, func] : program->functions_) {
      if (!HasContract(func) || func->return_types_.empty() ||
          func->param_directions_.size() != func->params_.size()) {
        continue;
      }
      const auto tuple =
          func->return_types_.size() == 1 ? As<TupleType>(func->return_types_.front()) : nullptr;
      const auto& slots = tuple ? tuple->types_ : func->return_types_;

      // Use canonical return order even when the signature itself is out of order.
      std::vector<size_t> writable;
      size_t inouts = 0;
      for (auto dir : {ParamDirection::InOut, ParamDirection::Out}) {
        for (size_t i = 0; i < func->params_.size(); ++i) {
          const auto& param = func->params_[i];
          if (func->param_directions_[i] == dir && param && AsTensorTypeLike(param->GetType())) {
            writable.push_back(i);
          }
        }
        if (dir == ParamDirection::InOut) {
          inouts = writable.size();
        }
      }
      if (slots.size() != writable.size()) {
        std::ostringstream msg;
        msg << "Function '" << func->name_ << "' return slot count " << slots.size()
            << " differs from writable tensor parameter count " << writable.size() << " (" << inouts
            << " InOut, " << writable.size() - inouts
            << " Out). Match [InOut..., Out...] in count and per-slot type, or return None.";
        diagnostics.emplace_back(DiagnosticSeverity::Warning, GetName(), 1006, msg.str(), func->span_);
        continue;
      }
      for (size_t k = 0; k < slots.size(); ++k) {
        const size_t i = writable[k];
        const auto& param = func->params_[i];
        if (!MatchesWritableTensor(slots[k], param->GetType())) {
          std::ostringstream msg;
          msg << "Function '" << func->name_ << "' return slot " << k << " must match "
              << ParamDirectionToString(func->param_directions_[i]) << " parameter '" << param->name_hint_
              << "'. Expected " << PythonPrint(param->GetType()) << ", got " << PythonPrint(slots[k]) << ".";
          diagnostics.emplace_back(DiagnosticSeverity::Warning, GetName(), 1006, msg.str(), func->span_);
        }
      }
    }
  }
};

class SubmitVisitor : public IRVisitor {
 public:
  SubmitVisitor(const ProgramPtr& program, const FunctionPtr& caller, std::vector<Diagnostic>& diagnostics)
      : program_(program), caller_(caller), diagnostics_(diagnostics) {}

  void VisitExpr_(const SubmitPtr& submit) override {
    // The base visitor requires every operand to exist. Still diagnose the
    // argument gap when a malformed submit contains a null argument.
    const auto& args = submit->args_;
    if (std::find(args.begin(), args.end(), nullptr) == args.end()) {
      IRVisitor::VisitExpr_(submit);
    }
    const auto global = As<GlobalVar>(submit->op_);
    if (!global) {
      return;
    }
    const auto it = program_->functions_.find(global);
    if (it == program_->functions_.end() || !HasContract(it->second)) {
      return;
    }
    const auto& callee = it->second;
    const auto& params = callee->params_;
    const size_t supplied = args.size();
    if (supplied >= params.size()) {
      return;
    }

    // Only contexts present on both sides belong to the materialized suffix.
    size_t ctx = 0;
    while (ctx < supplied) {
      const auto& param = params[params.size() - ctx - 1];
      const auto& arg = args[supplied - ctx - 1];
      if (!param || !arg || !IsA<CommCtxType>(param->GetType()) || !IsA<CommCtxType>(arg->GetType())) {
        break;
      }
      ++ctx;
    }
    std::ostringstream msg;
    msg << "Function '" << caller_->name_ << "' submits '" << callee->name_ << "' with " << supplied << " of "
        << params.size() << " arguments, omitting ";
    for (size_t i = supplied - ctx; i < params.size() - ctx; ++i) {
      if (i != supplied - ctx) {
        msg << ", ";
      }
      if (params[i]) {
        msg << "'" << params[i]->name_hint_ << "'";
      } else {
        msg << "parameter at index " << i;
      }
    }
    msg << ". Allocate temporary outputs with pl.create_tensor(...) and pass all parameters to "
           "pl.submit or pl.spmd_submit.";
    diagnostics_.emplace_back(DiagnosticSeverity::Warning, "SubmitOmittedOut", 1007, msg.str(),
                              submit->span_);
  }

 private:
  const ProgramPtr& program_;
  const FunctionPtr& caller_;
  std::vector<Diagnostic>& diagnostics_;
};

class SubmitOmittedOutVerifier : public PropertyVerifier {
 public:
  [[nodiscard]] std::string GetName() const override { return "SubmitOmittedOut"; }

  void Verify(const ProgramPtr& program, std::vector<Diagnostic>& diagnostics) override {
    if (!program) {
      return;
    }
    for (const auto& [gv, caller] : program->functions_) {
      if (caller && caller->body_) {
        SubmitVisitor(program, caller, diagnostics).VisitStmt(caller->body_);
      }
    }
  }
};

}  // namespace

PropertyVerifierPtr CreateParamDirectionOrderWarningVerifier() {
  return std::make_shared<ParamDirectionOrderVerifier>();
}

PropertyVerifierPtr CreateReturnWritableContractWarningVerifier() {
  return std::make_shared<ReturnWritableContractVerifier>();
}

PropertyVerifierPtr CreateSubmitOmittedOutWarningVerifier() {
  return std::make_shared<SubmitOmittedOutVerifier>();
}

}  // namespace ir
}  // namespace pypto
