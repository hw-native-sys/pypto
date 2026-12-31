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

#include "pypto/backend/ascend/910/backend_910.h"

#include <optional>
#include <string>
#include <vector>

#include "pypto/backend/ascend/ascend_buffer_ir_spec.h"
#include "pypto/backend/ascend/ascend_capabilities.h"
#include "pypto/backend/ascend/ascend_cast_spec.h"
#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/ascend/ascend_fixpipe_spec.h"
#include "pypto/backend/ascend/ascend_l0_spec.h"
#include "pypto/backend/ascend/ascend_local_software_pipeline_spec.h"
#include "pypto/backend/ascend/ascend_lowering_passes.h"
#include "pypto/backend/ascend/ascend_op_cost.h"
#include "pypto/backend/ascend/ascend_pto_ops.h"
#include "pypto/backend/ascend/ascend_sync_resources.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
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

Backend910::Backend910() : Backend(Create910SoC()) {
  RegisterExtension(&GetAscend910TargetSpec());
  RegisterExtension(&GetAscend910CastSpec());
  static constexpr AscendFixpipeSpec fixpipe{AscendPtoTarget::kA2A3, /*unboxed_layout=*/false,
                                             /*plain_tmov_cast=*/false, /*same_dtype_relu=*/false};
  RegisterExtension(&fixpipe);
  RegisterExtension(&GetAscend910L0Spec());
  RegisterExtension(&GetAscendOpCostModel());
  RegisterExtension(&GetAscend910CrossCoreSpec());
  RegisterExtension<sync::ResourceCatalog>(&GetAscend910SyncResourceCatalog());
  RegisterExtension(&GetAscend910BufferIrSpec());
  RegisterExtension(&GetAscend910LocalSoftwarePipelineSpec());
  // Operators are registered via REGISTER_BACKEND_OP macro
  // in backend_910_ops.cpp during static initialization
}

Backend910& Backend910::Instance() {
  static Backend910 instance;
  return instance;
}

namespace {
const bool registered = [] {
  BackendRegistry::Instance().RegisterSingleton(BackendType::Ascend910, "910", "Ascend910",
                                                []() -> const Backend* { return &Backend910::Instance(); });
  return true;
}();
}  // namespace

std::vector<BackendCapability> Backend910::GetCapabilities() const {
  auto capabilities = GetAscendCapabilities(*this);
  capabilities.push_back({std::string(ascend_capabilities::kRdmaAsync),
                          "A3 RDMA Tensor sessions and deferred completion",
                          "Requires the RDMA runtime SDK."});
  return capabilities;
}

OpSupportResult Backend910::CheckTypeSupport(const ir::TypePtr& type, bool device) const {
  return CheckAscendTypeSupport(*this, type, device);
}

OpSupportResult Backend910::CheckStmtSupport(const ir::StmtPtr& stmt, bool in_reg_scope) const {
  return CheckAscendStmtSupport(*this, stmt, in_reg_scope);
}

OpSupportResult Backend910::CheckFunctionSupport(const ir::FunctionPtr& func) const {
  return CheckAscendFunctionSupport(*this, func);
}

OpSupportResult Backend910::CheckLoweredOpSupport(const std::string& name, const ir::CallPtr& call) const {
  return CheckAscendLoweredOpSupport(*this, name, call);
}

std::string Backend910::GetTargetName() const { return GetAscend910TargetSpec().toolchain.pto_target_arch; }

std::string Backend910::GetDefaultSimPlatform() const {
  return GetAscend910TargetSpec().toolchain.default_sim_platform;
}

std::optional<sync::IsaMacroResources> Backend910::FindIsaMacroResources(const std::string& name) const {
  return FindAscendIsaMacroResources(GetTargetName(), name);
}

std::vector<std::string> Backend910::GetIsaMacroNames() const {
  return GetAscendIsaMacroNames(GetTargetName());
}

void Backend910::PopulateLoweringPasses(ir::PassPipeline& pipeline,
                                        const BackendLoweringOptions& options) const {
  PopulateAscendLoweringPasses(*this, pipeline, options);
}

std::string Backend910::GenerateCode(const ir::ProgramPtr& program) {
  codegen::PTOCodegen codegen(this);
  return codegen.Generate(program);
}

}  // namespace backend
}  // namespace pypto
