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

#ifndef PYPTO_IR_VERIFIER_BACKEND_CAPABILITIES_H_
#define PYPTO_IR_VERIFIER_BACKEND_CAPABILITIES_H_

#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/core/error.h"
#include "pypto/ir/program.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/verifier/verifier.h"

namespace pypto::ir {

/// Inspect the program against an explicit target without changing compilation state.
std::vector<Diagnostic> VerifyBackendCapabilities(const ProgramPtr& program, const backend::Backend& backend);
PropertyVerifierPtr CreateBackendCapabilitiesValidPropertyVerifier();
/// Create a verifier pass bound to an explicit backend (or active context/global backend if null).
Pass CreateVerifyBackendCapabilitiesPass(const backend::Backend* target = nullptr);

}  // namespace pypto::ir

#endif  // PYPTO_IR_VERIFIER_BACKEND_CAPABILITIES_H_
