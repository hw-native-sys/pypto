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

#ifndef PYPTO_BACKEND_ASCEND_950_BACKEND_950_H_
#define PYPTO_BACKEND_ASCEND_950_BACKEND_950_H_

#include <optional>
#include <string>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/capability.h"
#include "pypto/backend/common/op_rules.h"
#include "pypto/ir/program.h"
#include "pypto/ir/type.h"
#include "pypto/sync/isa_macro_resources.h"

namespace pypto {
namespace backend {

/**
 * @brief Backend implementation for 950 hardware with PTO code generation
 *
 * Provides PTO (MLIR) code generation for 950 architecture.
 * Uses 950 SoC configuration created by Create950SoC().
 * Operators are registered via REGISTER_BACKEND_OP macro in separate
 * compilation units, reusing common PTO ops via RegisterPTOOps().
 */
class Backend950 : public Backend {
 public:
  /**
   * @brief Get registration instance for static operator registration
   *
   * Returns a singleton instance used during static initialization
   * to register operators via REGISTER_BACKEND_OP macro.
   *
   * @return Reference to registration instance
   */
  static Backend950& Instance();

  /**
   * @brief Get backend type name
   *
   * @return "950"
   */
  [[nodiscard]] std::string GetTypeName() const override { return "950"; }
  [[nodiscard]] std::string GetArchFamily() const override { return "ascend"; }

  [[nodiscard]] std::vector<BackendCapability> GetCapabilities() const override;
  [[nodiscard]] OpSupportResult CheckTypeSupport(const ir::TypePtr& type, bool device) const override;
  [[nodiscard]] OpSupportResult CheckStmtSupport(const ir::StmtPtr& stmt, bool in_reg_scope) const override;
  [[nodiscard]] OpSupportResult CheckFunctionSupport(const ir::FunctionPtr& func) const override;
  [[nodiscard]] std::string GetTargetName() const override;
  [[nodiscard]] std::string GetDefaultSimPlatform() const override;
  [[nodiscard]] std::optional<sync::IsaMacroResources> FindIsaMacroResources(
      const std::string& name) const override;
  [[nodiscard]] std::vector<std::string> GetIsaMacroNames() const override;
  void PopulateLoweringPasses(ir::PassPipeline& pipeline,
                              const BackendLoweringOptions& options) const override;

  /**
   * @brief Generate PTO MLIR code for program
   *
   * @param program IR program to generate code for
   * @return Generated MLIR code string
   */
  std::string GenerateCode(const ir::ProgramPtr& program);

 protected:
  [[nodiscard]] OpSupportResult CheckLoweredOpSupport(const std::string& name,
                                                      const ir::CallPtr& call) const override;

 private:
  /**
   * @brief Private constructor (singleton pattern)
   *
   * Constructor is private to enforce singleton pattern.
   * Use Instance() to get the singleton instance.
   */
  Backend950();
};

}  // namespace backend
}  // namespace pypto

#endif  // PYPTO_BACKEND_ASCEND_950_BACKEND_950_H_
