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

#include "pypto/backend/950/backend_950.h"

#include <string>

#include "pypto/backend/950/backend_950_handler.h"
#include "pypto/backend/ascend/ascend_cast_spec.h"
#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/ascend/ascend_flat_gather_spec.h"
#include "pypto/backend/ascend/ascend_l0_spec.h"
#include "pypto/backend/ascend/ascend_mx_spec.h"
#include "pypto/backend/ascend/ascend_reg_spec.h"
#include "pypto/backend/ascend/ascend_simt_spec.h"
#include "pypto/backend/ascend/ascend_sync_resources.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/ascend/ascend_urma_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_handler.h"
#include "pypto/backend/common/soc.h"
#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/ir/program.h"
#include "pypto/sync/resource_catalog.h"

namespace pypto {
namespace backend {

Backend950::Backend950() : Backend(Create950SoC()) {
  RegisterExtension(&GetAscend950TargetSpec());
  RegisterExtension(&GetAscend950CastSpec());
  RegisterExtension(&GetAscend950FlatGatherSpec());
  static const MatWritebackSupport mat_writeback{/*unboxed_layout=*/true, /*plain_tmov_cast=*/true,
                                                 /*same_dtype_relu=*/true};
  RegisterExtension(&mat_writeback);
  RegisterExtension(&GetAscend950L0Spec());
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

const BackendHandler* Backend950::GetHandler() const { return &Ascend950Handler::Instance(); }

std::string Backend950::GenerateCode(const ir::ProgramPtr& program) {
  codegen::PTOCodegen codegen(this);
  return codegen.Generate(program);
}

}  // namespace backend
}  // namespace pypto
