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

#include "pypto/ir/verifier/property_verifier_registry.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "pypto/core/error.h"
#include "pypto/ir/program.h"
#include "pypto/ir/transforms/ir_property.h"
#include "pypto/ir/verifier/backend_capabilities.h"
#include "pypto/ir/verifier/verifier.h"

namespace pypto {
namespace ir {

// ============================================================================
// PropertyVerifierRegistry implementation
// ============================================================================

PropertyVerifierRegistry& PropertyVerifierRegistry::GetInstance() {
  static PropertyVerifierRegistry instance;
  return instance;
}

PropertyVerifierRegistry::PropertyVerifierRegistry() {
  // Register all built-in property verifiers
  Register(IRProperty::SSAForm, CreateSSAPropertyVerifier);
  Register(IRProperty::TypeChecked, CreateTypeCheckPropertyVerifier);
  Register(IRProperty::AsyncHandleProvenance, CreateAsyncHandleProvenanceVerifier);
  Register(IRProperty::AsyncSessionsMaterialized, CreateAsyncSessionsMaterializedPropertyVerifier);
  Register(IRProperty::NoNestedCalls, CreateNoNestedCallPropertyVerifier);
  Register(IRProperty::NormalizedStmtStructure, CreateNormalizedStmtPropertyVerifier);
  Register(IRProperty::NoRedundantBlocks, CreateNoRedundantBlocksPropertyVerifier);
  Register(IRProperty::SplitIncoreOrch, CreateSplitIncoreOrchPropertyVerifier);
  Register(IRProperty::ClusterOutlined, CreateClusterOutlinedPropertyVerifier);
  Register(IRProperty::HierarchyOutlined, CreateHierarchyOutlinedPropertyVerifier);
  Register(IRProperty::GraphOutlined, CreateGraphOutlinedPropertyVerifier);
  Register(IRProperty::HasMemRefs, CreateHasMemRefsPropertyVerifier);
  Register(IRProperty::IncoreTileOps, CreateIncoreTileOpsPropertyVerifier);
  Register(IRProperty::MixedKernelExpanded, CreateMixedKernelExpandedPropertyVerifier);
  Register(IRProperty::AivSplitValid, CreateAivSplitValidPropertyVerifier);
  Register(IRProperty::AivSplitLoweredValid, CreateAivSplitLoweredValidPropertyVerifier);
  Register(IRProperty::AllocatedMemoryAddr, CreateAllocatedMemoryAddrPropertyVerifier);
  Register(IRProperty::TileOps2D, CreateTileOps2DPropertyVerifier);
  Register(IRProperty::TileMemoryInferred, CreateTileMemoryInferredPropertyVerifier);
  Register(IRProperty::BreakContinueValid, CreateBreakContinuePropertyVerifier);
  Register(IRProperty::UseAfterDef, CreateUseAfterDefPropertyVerifier);
  Register(IRProperty::StructuredCtrlFlow, CreateStructuredCtrlFlowPropertyVerifier);
  Register(IRProperty::OutParamNotShadowed, CreateOutParamNotShadowedPropertyVerifier);
  Register(IRProperty::ArrayNotEscaped, CreateArrayNotEscapedPropertyVerifier);
  Register(IRProperty::RegScopeValid, CreateRegScopePropertyVerifier);
  Register(IRProperty::HardwareLoopContractValid, CreateHardwareLoopContractPropertyVerifier);
  Register(IRProperty::NoNestedInCore, CreateNoNestedIncorePropertyVerifier);
  Register(IRProperty::InOutUseValid, CreateInOutUseValidPropertyVerifier);
  Register(IRProperty::PipelineLoopValid, CreatePipelineLoopValidPropertyVerifier);
  Register(IRProperty::ManualDepsOnSubmitOnly, CreateManualDepsOnSubmitOnlyPropertyVerifier);
  Register(IRProperty::PipelineResolved, CreatePipelineResolvedPropertyVerifier);
  Register(IRProperty::UnrollResolved, CreateUnrollResolvedPropertyVerifier);
  Register(IRProperty::IterArgCarryClassified, CreateIterArgCarryClassifiedPropertyVerifier);
  Register(IRProperty::CallDirectionsResolved, CreateCallDirectionsResolvedPropertyVerifier);
  Register(IRProperty::TileTypeCoherence, CreateTileTypeCoherencePropertyVerifier);
  Register(IRProperty::BufferIR, CreateBufferIRPropertyVerifier);
  Register(IRProperty::TileStorageLegalized, CreateTileStorageLegalizedPropertyVerifier);
  Register(IRProperty::TileStorageAllocated, CreateTileStorageAllocatedPropertyVerifier);
  Register(IRProperty::AccToGmStoreValid, CreateAccToGmStoreValidPropertyVerifier);
  Register(IRProperty::FixpipeEpilogueValid, CreateFixpipeEpilogueValidPropertyVerifier);
  Register(IRProperty::AccCompactValid, CreateAccCompactValidPropertyVerifier);
  // AtomicAddDtypeValid: native BF16 atomic support depends on the backend and store mode
  // (Backend::CheckOpSupport). Decidable on the user's own IR, so
  // it sits in GetStructuralProperties() and fires at pipeline input rather than
  // after a particular pass.
  Register(IRProperty::BackendCapabilitiesValid, CreateBackendCapabilitiesValidPropertyVerifier);
  Register(IRProperty::AtomicAddDtypeValid, CreateAtomicAddDtypeValidPropertyVerifier);
  // AccStorePhaseValid: the final producer/store unit-flag contract is verified
  // after InlineFunctions, so a final producer returned by an Inline helper is
  // analyzed in the same function and region as its consuming store.
  Register(IRProperty::AccStorePhaseValid, CreateAccStorePhaseValidPropertyVerifier);
  // NoScalarKernelReturn (#631): the runtime has no scalar output channel, so a
  // ScalarType in a device function's return_types_ is unrepresentable. Also in
  // GetStructuralProperties(), so it fires at every pass boundary — rejecting a
  // user-written signature at pipeline input and catching any pass that
  // synthesises one.
  Register(IRProperty::NoScalarKernelReturn, CreateNoScalarKernelReturnPropertyVerifier);
  Register(IRProperty::SignatureContractValid, CreateSignatureContractValidPropertyVerifier);

  Register(IRProperty::SimtValid, CreateSimtValidPropertyVerifier);
  Register(IRProperty::SimtOutputsMaterialized, CreateSimtOutputsMaterializedPropertyVerifier);
  Register(IRProperty::SimtSpecialized, CreateSimtSpecializedPropertyVerifier);

  Register(IRProperty::InlineFunctionsEliminated, CreateInlineFunctionsEliminatedPropertyVerifier);
  Register(IRProperty::OrchestrationReferencesResolved,
           CreateOrchestrationReferencesResolvedPropertyVerifier);
  Register(IRProperty::ClosedTypeSymbols, CreateClosedTypeSymbolsPropertyVerifier);
  Register(IRProperty::RuntimeScopeLifetimeValid, CreateRuntimeScopeLifetimeValidPropertyVerifier);
  Register(IRProperty::RuntimeScopesMaterialized, CreateRuntimeScopesMaterializedPropertyVerifier);
  Register(IRProperty::GraphBoundaryLegalized, CreateGraphBoundaryLegalizedPropertyVerifier);
  // TensorViewCanonical (RFC #1300 §2.4): strict mode — every TensorView
  // reaching the codegen-entry boundary must carry explicit stride. The
  // registry default fires immediately after ``MaterializeTensorStrides``
  // (its produced property), turning the "codegen entry has explicit
  // stride" contract from convention into a verified invariant. Bare
  // TensorTypes (``!view.has_value()``) are still accepted as implicitly
  // ND-packed — the check only flags ``view.has_value() && stride.empty()``,
  // which is the state ``MaterializeTensorStrides`` is responsible for
  // eliminating.
  Register(IRProperty::TensorViewCanonical,
           []() { return CreateTensorViewCanonicalPropertyVerifier(/*require_materialized=*/true); });
  Register(IRProperty::CommDomainScopesMaterialized, CreateCommDomainScopesMaterializedPropertyVerifier);
  Register(IRProperty::DistTensorCtxMaterialized, CreateDistTensorCtxMaterializedPropertyVerifier);
  // AssignTypeSymmetry (#1285): every AssignStmt(var, value) must satisfy
  // structural_equal(var->GetType(), value->GetType()). A structural property,
  // so VerificationInstrument checks it before and after every pass.
  Register(IRProperty::AssignTypeSymmetry, CreateAssignTypeSymmetryPropertyVerifier);
  Register(IRProperty::ReturnParamsExplicit, CreateReturnParamsExplicitPropertyVerifier);
  // HardSyncallOccupancyValid (#1935): a hard (FFTS) system.syncall requires the
  // enclosing pl.spmd to fill all physical cores of the barrier's core_type with
  // all required participants; partial occupancy or a missing lane deadlocks on
  // device. Produced by SplitVectorKernel and in GetVerifiedProperties(), so it
  // fires once right after that pass.
  Register(IRProperty::HardSyncallOccupancyValid, CreateHardSyncallOccupancyPropertyVerifier);
}

void PropertyVerifierRegistry::Register(IRProperty prop, std::function<PropertyVerifierPtr()> factory) {
  factories_[static_cast<uint32_t>(prop)] = std::move(factory);
}

PropertyVerifierPtr PropertyVerifierRegistry::GetVerifier(IRProperty prop) const {
  auto it = factories_.find(static_cast<uint32_t>(prop));
  if (it == factories_.end()) {
    return nullptr;
  }
  return it->second();
}

bool PropertyVerifierRegistry::HasVerifier(IRProperty prop) const {
  return factories_.count(static_cast<uint32_t>(prop)) > 0;
}

std::vector<Diagnostic> PropertyVerifierRegistry::VerifyProperties(const IRPropertySet& properties,
                                                                   const ProgramPtr& program) const {
  std::vector<Diagnostic> all_diagnostics;
  if (!program) {
    return all_diagnostics;
  }

  for (auto prop : properties.ToVector()) {
    auto verifier = GetVerifier(prop);
    if (verifier) {
      verifier->Verify(program, all_diagnostics);
    }
  }
  return all_diagnostics;
}

void PropertyVerifierRegistry::VerifyOrThrow(const IRPropertySet& properties,
                                             const ProgramPtr& program) const {
  auto diagnostics = VerifyProperties(properties, program);
  bool has_errors = std::any_of(diagnostics.begin(), diagnostics.end(),
                                [](const Diagnostic& d) { return d.severity == DiagnosticSeverity::Error; });
  if (has_errors) {
    std::string report = GenerateReport(diagnostics);
    throw VerificationError(report, std::move(diagnostics));
  }
}

std::string PropertyVerifierRegistry::GenerateReport(const std::vector<Diagnostic>& diagnostics) {
  std::ostringstream oss;

  size_t error_count = 0;
  size_t warning_count = 0;
  for (const auto& d : diagnostics) {
    if (d.severity == DiagnosticSeverity::Error) {
      error_count++;
    } else {
      warning_count++;
    }
  }

  oss << "IR Verification Report\n";
  oss << "======================\n";
  oss << "Total diagnostics: " << diagnostics.size() << " (";
  oss << error_count << " errors, " << warning_count << " warnings)\n\n";

  if (diagnostics.empty()) {
    oss << "Status: PASSED\n";
    return oss.str();
  }

  for (size_t i = 0; i < diagnostics.size(); ++i) {
    const auto& d = diagnostics[i];
    std::string severity_str = (d.severity == DiagnosticSeverity::Error) ? "ERROR" : "WARNING";
    oss << "[" << (i + 1) << "] " << severity_str << " - " << d.rule_name << "\n";
    oss << "  Message: " << d.message << "\n";
    oss << "  Location: " << d.span.filename_ << ":" << d.span.begin_line_ << ":" << d.span.begin_column_
        << "\n";
    oss << "  Error Code: " << d.error_code << "\n";
    oss << "\n";
  }

  if (error_count > 0) {
    oss << "Status: FAILED (" << error_count << " error(s) found)\n";
  } else {
    oss << "Status: PASSED with " << warning_count << " warning(s)\n";
  }

  return oss.str();
}

}  // namespace ir
}  // namespace pypto
