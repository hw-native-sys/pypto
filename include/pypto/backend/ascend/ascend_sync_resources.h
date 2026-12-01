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

#ifndef PYPTO_BACKEND_ASCEND_ASCEND_SYNC_RESOURCES_H_
#define PYPTO_BACKEND_ASCEND_ASCEND_SYNC_RESOURCES_H_

#include <cstdint>
#include <string>

#include "pypto/sync/resource_catalog.h"

namespace pypto::backend {

[[nodiscard]] sync::ResourceCatalog MakeAscendSyncResourceCatalog(std::string target,
                                                                  uint32_t buffer_credit_count);
[[nodiscard]] const sync::ResourceCatalog& GetAscend910SyncResourceCatalog();
[[nodiscard]] const sync::ResourceCatalog& GetAscend950SyncResourceCatalog();

}  // namespace pypto::backend

#endif  // PYPTO_BACKEND_ASCEND_ASCEND_SYNC_RESOURCES_H_
