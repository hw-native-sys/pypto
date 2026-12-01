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

#include <cassert>
#include <string>
#include <vector>

#include "pypto/backend/910/backend_910.h"
#include "pypto/backend/950/backend_950.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_handler.h"
#include "pypto/core/error.h"

namespace {

struct TestExtension {
  int value;
};

struct MissingExtension {};

class TestBackend : public pypto::backend::Backend {
 public:
  using Backend::RegisterExtension;

  std::string GetTypeName() const override { return "test-target"; }
  std::string GetArchFamily() const override { return "test-family"; }
  const pypto::backend::BackendHandler* GetHandler() const override { return nullptr; }
};

template <typename Func>
std::string ExpectValueError(Func func) {
  try {
    func();
  } catch (const pypto::ValueError& error) {
    return error.what();
  }
  assert(false && "Expected pypto::ValueError");
  return {};
}

void TestExtensionRegistration() {
  const TestExtension first{17};
  const TestExtension duplicate{42};
  TestBackend backend;

  assert(backend.GetExtension<TestExtension>() == nullptr);
  const auto missing = ExpectValueError([&] { (void)backend.RequireExtension<MissingExtension>(); });
  assert(missing.find("test-target") != std::string::npos);
  assert(missing.find("test-family") != std::string::npos);
  assert(missing.find("MissingExtension") != std::string::npos);

  const auto null_error = ExpectValueError([&] { backend.RegisterExtension<TestExtension>(nullptr); });
  assert(null_error.find("null") != std::string::npos);
  assert(null_error.find("TestExtension") != std::string::npos);
  assert(backend.GetExtension<TestExtension>() == nullptr);

  backend.RegisterExtension(&first);
  assert(backend.GetExtension<TestExtension>() == &first);
  assert(&backend.RequireExtension<TestExtension>() == &first);
  const auto duplicate_error = ExpectValueError([&] { backend.RegisterExtension(&duplicate); });
  assert(duplicate_error.find("already registered") != std::string::npos);
  assert(duplicate_error.find("TestExtension") != std::string::npos);
  assert(backend.RequireExtension<TestExtension>().value == 17);
}

void TestTargetSpec(const pypto::backend::Backend& backend, const pypto::backend::AscendTargetSpec& expected,
                    const std::string& type_name, const std::string& target_arch,
                    const std::string& ptoas_arch, const std::string& sim_platform, bool is_910) {
  using pypto::backend::AscendTargetSpec;
  assert(backend.GetArchFamily() == "ascend");
  assert(backend.GetTypeName() == type_name);
  const auto& spec = backend.RequireExtension<AscendTargetSpec>();
  assert(&spec == &expected);
  const std::vector<std::string> flags{"--pto-arch", ptoas_arch};
  assert(spec.toolchain.pto_target_arch == target_arch);
  assert(spec.toolchain.extra_ptoas_flags == flags);
  assert(spec.toolchain.default_sim_platform == sim_platform);
  assert(spec.toolchain.launch_spec_core_count_method == "set_block_num");
  assert(spec.kernel_abi.uses_l2_bypass_alias_offset == is_910);
  assert(spec.kernel_abi.requires_runtime_subblock_bridge == is_910);
  assert(spec.kernel_abi.requires_no_split_dual_aiv_dispatch == is_910);
  assert(spec.kernel_abi.strips_no_split_single_lane_prologue_guard == !is_910);

  const auto* handler = backend.GetHandler();
  assert(handler->GetPtoTargetArch() == spec.toolchain.pto_target_arch);
  assert(handler->GetExtraPtoasFlags() == spec.toolchain.extra_ptoas_flags);
  assert(handler->GetDefaultSimPlatform() == spec.toolchain.default_sim_platform);
  assert(handler->GetLaunchSpecCoreCountMethod() == spec.toolchain.launch_spec_core_count_method);
  assert(handler->RequiresRuntimeSubblockBridge() == spec.kernel_abi.requires_runtime_subblock_bridge);
  assert(handler->RequiresNoSplitDualAivDispatch() == spec.kernel_abi.requires_no_split_dual_aiv_dispatch);
}

}  // namespace

int main() {
  TestExtensionRegistration();
  using pypto::backend::Backend910;
  using pypto::backend::Backend950;
  using pypto::backend::GetAscend910TargetSpec;
  using pypto::backend::GetAscend950TargetSpec;
  TestTargetSpec(Backend910::Instance(), GetAscend910TargetSpec(), "910", "a2a3", "a3", "a2a3sim", true);
  TestTargetSpec(Backend950::Instance(), GetAscend950TargetSpec(), "950", "a5", "a5", "a5sim", false);
}
