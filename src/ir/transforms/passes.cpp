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

#include "pypto/ir/transforms/passes.h"

#include <algorithm>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/function.h"
#include "pypto/ir/program.h"
#include "pypto/ir/transforms/ir_property.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/verifier/diagnostic_check_registry.h"
#include "pypto/ir/verifier/property_verifier_registry.h"

namespace pypto {
namespace ir {

namespace {

bool HasVerificationErrors(const std::vector<Diagnostic>& diagnostics) {
  return std::any_of(diagnostics.begin(), diagnostics.end(),
                     [](const Diagnostic& d) { return d.severity == DiagnosticSeverity::Error; });
}

void VerifyPassOutput(const IRPropertySet& properties, const ProgramPtr& program,
                      const std::string& pass_name, const ProgramPtr& baseline = nullptr) {
  auto& registry = PropertyVerifierRegistry::GetInstance();
  auto diagnostics = registry.VerifyProperties(properties, program);
  if (!HasVerificationErrors(diagnostics)) return;

  // Standalone passes can start from partial IR. Only inspect the input on
  // failure. Pipelines have already established the contract at pipeline_input.
  if (baseline && HasVerificationErrors(registry.VerifyProperties(properties, baseline))) return;

  std::string report = "Verification failed after '" + pass_name + "' for properties " +
                       properties.ToString() + ":\n" + PropertyVerifierRegistry::GenerateReport(diagnostics);
  throw VerificationError(report, std::move(diagnostics));
}

}  // namespace

// Pass class implementation using pimpl pattern

Pass::Pass() : impl_(nullptr) {}

Pass::Pass(std::shared_ptr<PassImpl> impl) : impl_(std::move(impl)) {}

Pass::~Pass() = default;

Pass::Pass(const Pass& other) = default;
Pass& Pass::operator=(const Pass& other) = default;
Pass::Pass(Pass&& other) noexcept = default;
Pass& Pass::operator=(Pass&& other) noexcept = default;

ProgramPtr Pass::operator()(const ProgramPtr& program) const {
  INTERNAL_CHECK(impl_) << "Pass has null implementation";
  INTERNAL_CHECK(program) << "Pass cannot run on null program";

  auto* ctx = PassContext::Current();
  if (ctx) {
    ctx->RunBeforePass(*this, program);
  }

  ProgramPtr result = (*impl_)(program);
  INTERNAL_CHECK_SPAN(result, program->span_) << "Pass '" << GetName() << "' returned null program";

  // A pass can change the ABI without declaring a produced property. Check
  // each new immutable program here, including standalone and nested passes.
  const auto level = ctx ? ctx->GetVerificationLevel() : GetDefaultVerificationLevel();
  if (level != VerificationLevel::None && result != program) {
    VerifyPassOutput({IRProperty::SignatureContractValid}, result, GetName(), program);
  }

  if (ctx) {
    ctx->RunAfterPass(*this, result);
  }

  return result;
}

ProgramPtr Pass::run(const ProgramPtr& program) const { return (*this)(program); }

std::string Pass::GetName() const {
  if (!impl_) {
    return "NullPass";
  }
  return impl_->GetName();
}

IRPropertySet Pass::GetRequiredProperties() const {
  if (!impl_) {
    return {};
  }
  return impl_->GetRequiredProperties();
}

IRPropertySet Pass::GetProducedProperties() const {
  if (!impl_) {
    return {};
  }
  return impl_->GetProducedProperties();
}

IRPropertySet Pass::GetInvalidatedProperties() const {
  if (!impl_) {
    return {};
  }
  return impl_->GetInvalidatedProperties();
}

// Utility pass implementations

namespace {

/**
 * @brief Pass implementation that wraps a program transform function
 */
class ProgramPassImpl : public PassImpl {
 public:
  ProgramPassImpl(std::function<ProgramPtr(const ProgramPtr&)> transform, std::string name,
                  PassProperties properties)
      : transform_(std::move(transform)), name_(std::move(name)), properties_(properties) {}

  ProgramPtr operator()(const ProgramPtr& program) override {
    INTERNAL_CHECK(program) << "ProgramPass cannot run on null program";
    return transform_(program);
  }

  [[nodiscard]] std::string GetName() const override { return name_.empty() ? "ProgramPass" : name_; }
  [[nodiscard]] IRPropertySet GetRequiredProperties() const override { return properties_.required; }
  [[nodiscard]] IRPropertySet GetProducedProperties() const override { return properties_.produced; }
  [[nodiscard]] IRPropertySet GetInvalidatedProperties() const override { return properties_.invalidated; }

 private:
  std::function<ProgramPtr(const ProgramPtr&)> transform_;
  std::string name_;
  PassProperties properties_;
};

/**
 * @brief Pass implementation that applies a function transform to each function in program
 */
class FunctionPassImpl : public PassImpl {
 public:
  FunctionPassImpl(std::function<FunctionPtr(const FunctionPtr&)> transform, std::string name,
                   PassProperties properties)
      : transform_(std::move(transform)), name_(std::move(name)), properties_(properties) {}

  ProgramPtr operator()(const ProgramPtr& program) override {
    INTERNAL_CHECK(program) << "FunctionPass cannot run on null program";

    // Apply the function transform to each function in the program
    std::vector<FunctionPtr> transformed_functions;
    transformed_functions.reserve(program->functions_.size());

    for (const auto& [global_var, func] : program->functions_) {
      FunctionPtr transformed_func = transform_(func);
      transformed_functions.push_back(transformed_func);
    }

    return std::make_shared<const Program>(transformed_functions, program->name_, program->span_);
  }

  [[nodiscard]] std::string GetName() const override { return name_.empty() ? "FunctionPass" : name_; }
  [[nodiscard]] IRPropertySet GetRequiredProperties() const override { return properties_.required; }
  [[nodiscard]] IRPropertySet GetProducedProperties() const override { return properties_.produced; }
  [[nodiscard]] IRPropertySet GetInvalidatedProperties() const override { return properties_.invalidated; }

 private:
  std::function<FunctionPtr(const FunctionPtr&)> transform_;
  std::string name_;
  PassProperties properties_;
};

}  // namespace

// Factory functions for utility passes
namespace pass {

Pass CreateProgramPass(std::function<ProgramPtr(const ProgramPtr&)> transform, const std::string& name,
                       const PassProperties& properties) {
  return Pass(std::make_shared<ProgramPassImpl>(std::move(transform), name, properties));
}

Pass CreateFunctionPass(std::function<FunctionPtr(const FunctionPtr&)> transform, const std::string& name,
                        const PassProperties& properties) {
  return Pass(std::make_shared<FunctionPassImpl>(std::move(transform), name, properties));
}

Pass RunVerifier(const IRPropertySet& properties) {
  auto props = std::make_shared<IRPropertySet>(properties);
  return CreateProgramPass(
      [props](const ProgramPtr& program) -> ProgramPtr {
        auto& registry = PropertyVerifierRegistry::GetInstance();
        registry.VerifyOrThrow(*props, program);
        return program;
      },
      "IRVerifier");
}

Pass VerifyTileStorage(bool allocated) {
  const auto property = allocated ? IRProperty::TileStorageAllocated : IRProperty::TileStorageLegalized;
  return CreateProgramPass(
      [property](const ProgramPtr& program) -> ProgramPtr {
        PropertyVerifierRegistry::GetInstance().VerifyOrThrow({property}, program);
        return program;
      },
      allocated ? "VerifyTileStorageAllocated" : "VerifyTileStorage", PassProperties{.produced = {property}});
}

void VerifyProperties(const IRPropertySet& properties, const ProgramPtr& program,
                      const std::string& pass_name) {
  VerifyPassOutput(properties, program, pass_name);
}

}  // namespace pass

// PassPipeline implementation

PassPipeline::PassPipeline() = default;

void PassPipeline::AddPass(Pass pass) { passes_.push_back(std::move(pass)); }

ProgramPtr PassPipeline::Run(const ProgramPtr& program) const {
  INTERNAL_CHECK(program) << "PassPipeline cannot run on null program";

  ProgramPtr current = program;

  // Cache produced properties. Pass::operator() separately checks ABI preservation.
  // Level comes from active PassContext, or env-var default if no context.
  auto* ctx = PassContext::Current();
  VerificationLevel level = ctx ? ctx->GetVerificationLevel() : GetDefaultVerificationLevel();
  const bool should_verify = level != VerificationLevel::None;
  IRPropertySet verified;

  // Diagnostic configuration from PassContext or env-var defaults.
  // The phase gate is global: setting None disables the channel entirely;
  // any other value lets each registered check fire at its own declared
  // phase (per-check registration, not per-context).
  DiagnosticPhase dphase = ctx ? ctx->GetDiagnosticPhase() : GetDefaultDiagnosticPhase();
  // If the user has already added a DiagnosticInstrument to the context,
  // it will fire all phases via PassInstrument hooks — skip the inline calls
  // here to avoid running every check twice.
  bool has_diag_instrument = false;
  if (ctx != nullptr) {
    for (const auto& inst : ctx->GetInstruments()) {
      if (dynamic_cast<DiagnosticInstrument*>(inst.get()) != nullptr) {
        has_diag_instrument = true;
        break;
      }
    }
  }
  const bool should_diagnose = dphase != DiagnosticPhase::None && !has_diag_instrument;
  DiagnosticCheckSet effective_checks;
  if (should_diagnose) {
    DiagnosticCheckSet disabled = ctx ? ctx->GetDisabledDiagnostics() : DiagnosticCheckSet{};
    effective_checks = DiagnosticCheckRegistry::GetAllChecks().Difference(disabled);
  }

  if (should_diagnose) {
    auto diags = DiagnosticCheckRegistry::GetInstance().RunChecks(effective_checks,
                                                                  DiagnosticPhase::PrePipeline, current);
    EmitDiagnostics(diags, "pipeline_input");
  }

  if (should_verify) {
    const auto& automatic = GetVerifiedProperties();
    auto input_properties = GetStructuralProperties().Intersection(automatic);
    // Establish the signature contract even for an empty pipeline.
    if (automatic.Contains(IRProperty::SignatureContractValid)) {
      input_properties.Insert(IRProperty::SignatureContractValid);
    }
    if (!input_properties.Empty()) {
      pass::VerifyProperties(input_properties, current, "pipeline_input");
      verified = input_properties;
    }
  }

  for (const auto& p : passes_) {
    current = p(current);

    if (should_verify) {
      // Remove invalidated properties so they get re-verified if re-produced
      auto invalidated = p.GetInvalidatedProperties().Intersection(GetVerifiedProperties());
      if (!invalidated.Empty()) {
        verified = verified.Difference(invalidated);
      }
      auto to_verify = p.GetProducedProperties().Intersection(GetVerifiedProperties()).Difference(verified);
      if (!to_verify.Empty()) {
        pass::VerifyProperties(to_verify, current, p.GetName());
        verified = verified.Union(to_verify);
      }
    }

    if (should_diagnose) {
      auto diags = DiagnosticCheckRegistry::GetInstance().RunChecks(effective_checks,
                                                                    DiagnosticPhase::PostPass, current);
      EmitDiagnostics(diags, p.GetName());
    }
  }

  // End-of-pipeline diagnostics — performance hints typically run here, after
  // all tile shapes / memory layouts are finalised (issue #1180).
  if (should_diagnose) {
    auto diags = DiagnosticCheckRegistry::GetInstance().RunChecks(effective_checks,
                                                                  DiagnosticPhase::PostPipeline, current);
    EmitDiagnostics(diags, "pipeline_output");
  }
  if (ctx != nullptr) {
    ctx->RunAfterPipeline(current);
  }

  return current;
}

std::vector<std::string> PassPipeline::GetPassNames() const {
  std::vector<std::string> names;
  names.reserve(passes_.size());
  for (const auto& p : passes_) {
    names.push_back(p.GetName());
  }
  return names;
}

std::vector<Pass> PassPipeline::GetPasses() const { return passes_; }

}  // namespace ir
}  // namespace pypto
