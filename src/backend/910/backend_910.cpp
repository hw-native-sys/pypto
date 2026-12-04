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

#include "pypto/backend/910/backend_910.h"

#include <string>

#include "pypto/backend/910/backend_910_handler.h"
#include "pypto/backend/ascend/ascend_buffer_ir_spec.h"
#include "pypto/backend/ascend/ascend_cast_spec.h"
#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/ascend/ascend_l0_spec.h"
#include "pypto/backend/ascend/ascend_local_software_pipeline_spec.h"
#include "pypto/backend/ascend/ascend_sync_resources.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_handler.h"
#include "pypto/backend/common/soc.h"
#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/ir/program.h"
#include "pypto/sync/resource_catalog.h"

namespace pypto {
namespace backend {

Backend910::Backend910() : Backend(Create910SoC()) {
  RegisterExtension(&GetAscend910TargetSpec());
  RegisterExtension(&GetAscend910CastSpec());
  static const MatWritebackSupport mat_writeback{/*unboxed_layout=*/false, /*plain_tmov_cast=*/false,
                                                 /*same_dtype_relu=*/false};
  RegisterExtension(&mat_writeback);
  RegisterExtension(&GetAscend910L0Spec());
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

const BackendHandler* Backend910::GetHandler() const { return &Ascend910Handler::Instance(); }

std::string Backend910::GenerateCode(const ir::ProgramPtr& program) {
  codegen::PTOCodegen codegen(this);
  return codegen.Generate(program);
}

}  // namespace backend
}  // namespace pypto
