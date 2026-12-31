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

#include "pypto/backend/ascend/950/backend_950.h"

#include <optional>
#include <string>
#include <vector>

#include "pypto/backend/ascend/ascend_capabilities.h"
#include "pypto/backend/ascend/ascend_cast_spec.h"
#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/ascend/ascend_fixpipe_spec.h"
#include "pypto/backend/ascend/ascend_flat_gather_spec.h"
#include "pypto/backend/ascend/ascend_l0_spec.h"
#include "pypto/backend/ascend/ascend_lowering_passes.h"
#include "pypto/backend/ascend/ascend_mx_spec.h"
#include "pypto/backend/ascend/ascend_op_cost.h"
#include "pypto/backend/ascend/ascend_pto_ops.h"
#include "pypto/backend/ascend/ascend_reg_spec.h"
#include "pypto/backend/ascend/ascend_simt_spec.h"
#include "pypto/backend/ascend/ascend_sync_resources.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/ascend/ascend_urma_spec.h"
#include "pypto/backend/ascend/ccu_collective_support.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_registry.h"
#include "pypto/backend/common/backend_type.h"
#include "pypto/backend/common/capability.h"
#include "pypto/backend/common/op_rules.h"
#include "pypto/backend/common/soc.h"
#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/ir/program.h"
#include "pypto/ir/type.h"
#include "pypto/sync/isa_macro_resources.h"
#include "pypto/sync/resource_catalog.h"
#include "src/backend/ascend/isa_macro_resources.h"

namespace pypto {
namespace backend {

Backend950::Backend950() : Backend(Create950SoC()) {
  RegisterExtension(&GetAscend950TargetSpec());
  RegisterExtension(&GetAscend950CastSpec());
  RegisterExtension(&GetAscend950FlatGatherSpec());
  static constexpr AscendFixpipeSpec fixpipe{AscendPtoTarget::kA5, /*unboxed_layout=*/true,
                                             /*plain_tmov_cast=*/true, /*same_dtype_relu=*/true};
  RegisterExtension(&fixpipe);
  RegisterExtension(&GetAscend950L0Spec());
  RegisterExtension(&GetAscendOpCostModel());
  RegisterExtension(&GetAscend950CrossCoreSpec());
  RegisterExtension<sync::ResourceCatalog>(&GetAscend950SyncResourceCatalog());
  RegisterExtension(&GetAscend950SimtSpec());
  RegisterExtension(&GetAscend950RegSpec());
  RegisterExtension(&GetAscend950UrmaSpec());
  RegisterExtension(&GetAscend950MxSpec());
  static const CcuCollectiveSupport ccu;
  RegisterExtension(&ccu);
  // Operators are registered via REGISTER_BACKEND_OP macro
  // in backend_950_ops.cpp during static initialization
}

Backend950& Backend950::Instance() {
  static Backend950 instance;
  return instance;
}

namespace {
const bool registered = [] {
  BackendRegistry::Instance().RegisterSingleton(BackendType::Ascend950, "950", "Ascend950",
                                                []() -> const Backend* { return &Backend950::Instance(); });
  return true;
}();
}  // namespace

std::vector<BackendCapability> Backend950::GetCapabilities() const { return GetAscendCapabilities(*this); }

OpSupportResult Backend950::CheckTypeSupport(const ir::TypePtr& type, bool device) const {
  return CheckAscendTypeSupport(*this, type, device);
}

OpSupportResult Backend950::CheckStmtSupport(const ir::StmtPtr& stmt, bool in_reg_scope) const {
  return CheckAscendStmtSupport(*this, stmt, in_reg_scope);
}

OpSupportResult Backend950::CheckFunctionSupport(const ir::FunctionPtr& func) const {
  return CheckAscendFunctionSupport(*this, func);
}

OpSupportResult Backend950::CheckLoweredOpSupport(const std::string& name, const ir::CallPtr& call) const {
  return CheckAscendLoweredOpSupport(*this, name, call);
}

std::string Backend950::GetTargetName() const { return GetAscend950TargetSpec().toolchain.pto_target_arch; }

std::string Backend950::GetDefaultSimPlatform() const {
  return GetAscend950TargetSpec().toolchain.default_sim_platform;
}

std::optional<sync::IsaMacroResources> Backend950::FindIsaMacroResources(const std::string& name) const {
  return FindAscendIsaMacroResources(GetTargetName(), name);
}

std::vector<std::string> Backend950::GetIsaMacroNames() const {
  return GetAscendIsaMacroNames(GetTargetName());
}

void Backend950::PopulateLoweringPasses(ir::PassPipeline& pipeline,
                                        const BackendLoweringOptions& options) const {
  PopulateAscendLoweringPasses(*this, pipeline, options);
}

std::string Backend950::GenerateCode(const ir::ProgramPtr& program) {
  codegen::PTOCodegen codegen(this);
  return codegen.Generate(program);
}

}  // namespace backend
}  // namespace pypto
