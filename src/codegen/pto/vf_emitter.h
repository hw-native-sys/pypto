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

#ifndef SRC_CODEGEN_PTO_VF_EMITTER_H_
#define SRC_CODEGEN_PTO_VF_EMITTER_H_

#include <cstddef>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"

namespace pypto::codegen {

class VFEmitter {
 public:
  explicit VFEmitter(PTOCodegen& cg);

  void ConfigureBundle(bool bundle_output, bool separate_vf);
  void EnableSeparateVF() { separate_vf_ = true; }
  [[nodiscard]] bool IsBundleOutput() const { return bundle_output_; }
  [[nodiscard]] bool IsSeparateVF() const { return separate_vf_; }
  /// Reset per-program artifacts after the caller has selected a bundle mode.
  void ResetForProgram(const ir::ProgramPtr& program);
  void SetSupportedVFEntries(bool supported) { supported_vf_entries_ = supported; }
  [[nodiscard]] const ir::ProgramPtr& Program() const { return vf_program_; }

  void RegisterEntry(const std::string& name);
  void RecordEntryHelperUse(const std::string& symbol);
  /// Return the new helper's position in bundle emission order.
  size_t AddHelper(VFHelper helper);
  [[nodiscard]] size_t NextHelperIndex() const { return vf_helpers_.size(); }
  [[nodiscard]] const VFHelper& GetHelper(size_t index) const { return vf_helpers_[index]; }
  [[nodiscard]] const std::vector<VFHelper>& Helpers() const { return vf_helpers_; }
  [[nodiscard]] const std::map<std::string, std::vector<std::string>>& EntryHelpers() const {
    return entry_helpers_;
  }

  bool TryEmitCall(const ir::CallPtr& call, const ir::VarPtr& result = nullptr);
  void EmitHelperCall(const ir::RegScopeStmtPtr& scope);
  void EmitC2VRelease(const ir::ExprPtr& tile);
  void EmitC2VReleaseDeclarations();
  void EmitAdapters();

 private:
  void EmitVFAdapter(const VFHelper& helper);

  PTOCodegen& cg_;
  bool bundle_output_ = false;
  bool separate_vf_ = false;
  bool supported_vf_entries_ = false;
  std::vector<VFHelper> vf_helpers_;
  /// Caller-local release marker definitions, deduplicated by Tile descriptor type.
  std::map<std::string, std::string> c2v_release_symbols_;
  std::map<std::string, std::vector<std::string>> entry_helpers_;
  /// Separate membership index preserves first-use order without linear scans.
  std::set<std::pair<std::string, std::string>> entry_helper_uses_;
  /// Owns original Vars used as alias keys throughout generation.
  ir::ProgramPtr vf_program_;
  /// Own cloned Vars referenced by emission state until the next program reset.
  std::vector<ir::RegScopeStmtPtr> bound_vf_regions_;
};

}  // namespace pypto::codegen

#endif  // SRC_CODEGEN_PTO_VF_EMITTER_H_
