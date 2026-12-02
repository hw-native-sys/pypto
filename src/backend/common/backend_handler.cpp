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

#include "pypto/backend/common/backend_handler.h"

#include <cstdint>

#include "pypto/backend/common/backend.h"
#include "pypto/ir/memory_space.h"

namespace pypto {
namespace backend {

bool BackendHandler::SupportCcu() const { return backend_.GetExtension<CcuCollectiveSupport>() != nullptr; }

uint64_t BackendHandler::GetCapacityBytes(ir::MemorySpace memory_space) const {
  return backend_.GetMemSize(memory_space);
}

}  // namespace backend
}  // namespace pypto
