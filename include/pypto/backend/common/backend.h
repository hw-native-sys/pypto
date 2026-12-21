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

#ifndef PYPTO_BACKEND_COMMON_BACKEND_H_
#define PYPTO_BACKEND_COMMON_BACKEND_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <typeindex>
#include <typeinfo>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend_type.h"
#include "pypto/backend/common/capability.h"
#include "pypto/backend/common/op_rules.h"
#include "pypto/backend/common/soc.h"
#include "pypto/core/common.h"
#include "pypto/ir/memory_allocator_policy.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/type.h"
#include "pypto/sync/isa_macro_resources.h"

namespace pypto {

// Forward declarations
namespace codegen {
class CodegenBase;
}  // namespace codegen

namespace sync {
class ResourceCatalog;
}

namespace ir {
class PassPipeline;
class Function;
using FunctionPtr = std::shared_ptr<const Function>;
class Stmt;
using StmtPtr = std::shared_ptr<const Stmt>;
class Call;
using CallPtr = std::shared_ptr<const Call>;
}  // namespace ir

namespace backend {

// Forward declarations
class Backend;
struct BackendLoweringOptions;

/**
 * @brief Get the singleton backend instance for the given type
 *
 * @param type Backend type
 * @return Pointer to the backend instance (never null)
 */
const Backend* GetBackendInstance(BackendType type);

/// Built-in targets in ascending backend type order.
[[nodiscard]] const std::vector<const Backend*>& GetBuiltInBackends();

/**
 * @brief Convert BackendType enum to a human-readable string.
 *
 * Uses the display name registered with the singleton.
 *
 * @param type Backend type
 * @return Display name
 */
std::string BackendTypeToString(BackendType type);

// Backend op code generation function type
using BackendCodegenFunc = std::function<std::string(const ir::CallPtr& op, codegen::CodegenBase& codegen)>;

// Backend per-call pipe inference function type
using BackendPipeInferFunc = std::function<ir::PipeType(const ir::CallPtr& call)>;

struct BackendTileLayoutSpec {
  std::vector<std::optional<ir::TileLayout>> input_layouts;
  std::optional<ir::TileLayout> output_layout;
  // Axis operations constrain the primary matrix and any matrix result.
  // Their coefficient, scratch and vector layouts remain op-specific.
  bool row_major_matrix = false;
};

/**
 * @brief Backend op registration entry for fluent interface
 *
 * Provides a fluent interface for registering backend-specific operator
 * information (code generation and optional pipe inference). The entry is
 * automatically finalized in the destructor.
 */
class BackendOpRegistryEntry {
 public:
  /**
   * @brief Construct registration entry
   *
   * @param backend Backend instance to register to
   * @param op_name Operator name
   */
  BackendOpRegistryEntry(Backend* backend, std::string op_name)
      : backend_(backend), op_name_(std::move(op_name)) {}

  /**
   * @brief Set code generation function
   *
   * @param func Code generation function
   * @return Reference to this entry for method chaining
   */
  BackendOpRegistryEntry& f_codegen(BackendCodegenFunc func);

  /**
   * @brief Set per-call pipe inference function
   *
   * @param func Function that determines pipe based on call operands
   * @return Reference to this entry for method chaining
   */
  BackendOpRegistryEntry& f_infer_pipe(BackendPipeInferFunc func);

  /// Register final target validation; omitted callbacks retain legacy checks.
  BackendOpRegistryEntry& f_validate(BackendOpValidateFunc func);

  BackendOpRegistryEntry& f_check_support(BackendOpSupportFunc func);
  BackendOpRegistryEntry& f_alias_rule(BackendOpAliasRuleFunc func);

  /// Register a pure query for compiler-created scratch, independent of codegen.
  BackendOpRegistryEntry& f_plan_scratch(BackendScratchPlanFunc func);

  /**
   * @brief Constrain a specific input tile layout for this backend op
   *
   * @param input_index Positional argument index in the op call
   * @param layout Required tile block layout
   * @return Reference to this entry for method chaining
   */
  BackendOpRegistryEntry& set_input_layout(size_t input_index, ir::TileLayout layout);

  /**
   * @brief Constrain the output tile layout for this backend op
   *
   * @param layout Required output tile block layout
   * @return Reference to this entry for method chaining
   */
  BackendOpRegistryEntry& set_output_layout(ir::TileLayout layout);

  /// Require ND for flat Vec matrices at argument zero and the result only.
  BackendOpRegistryEntry& set_row_major_matrix();

  /**
   * @brief Finalize registration in destructor
   *
   * Automatically registers the operator with the backend if
   * a codegen function is set.
   */
  ~BackendOpRegistryEntry();

  // Disable copy and move to prevent duplicate registration
  BackendOpRegistryEntry(const BackendOpRegistryEntry&) = delete;
  BackendOpRegistryEntry& operator=(const BackendOpRegistryEntry&) = delete;
  BackendOpRegistryEntry(BackendOpRegistryEntry&&) = delete;
  BackendOpRegistryEntry& operator=(BackendOpRegistryEntry&&) = delete;

 private:
  Backend* backend_;
  std::string op_name_;
  std::optional<BackendCodegenFunc> codegen_func_;
  std::optional<BackendPipeInferFunc> infer_pipe_func_;
  std::optional<BackendTileLayoutSpec> tile_layout_spec_;
  std::optional<BackendOpValidateFunc> validate_func_;
  std::optional<BackendScratchPlanFunc> scratch_plan_func_;
  std::optional<BackendOpSupportFunc> check_support_func_;
  std::optional<BackendOpAliasRuleFunc> alias_rule_func_;
};

// Macro for registering backend operators with fluent interface
#define REGISTER_BACKEND_OP(BackendClass, OpName)                                                 \
  static PYPTO_STR_CONCAT(PYPTO_UNUSED ::pypto::backend::BackendOpRegistryEntry& BackendOpEntry_, \
                          __COUNTER__) = BackendClass::Instance().RegisterOp(OpName)

/**
 * @brief Abstract backend base class
 *
 * Represents a hardware backend configuration with SoC structure.
 * Provides serialization/deserialization, operator registration,
 * and abstract methods for backend-specific operations.
 */
class Backend {
 public:
  /**
   * @brief Backend operator information
   *
   * Stores backend-specific operator metadata including code generation
   * function and optional pipe inference, layout, validation, and scratch rules.
   */
  struct BackendOpInfo {
    BackendCodegenFunc codegen_func;
    std::optional<BackendPipeInferFunc> infer_pipe_func;
    std::optional<BackendTileLayoutSpec> tile_layout_spec;
    std::optional<BackendOpValidateFunc> validate_func;
    std::optional<BackendScratchPlanFunc> scratch_plan_func;
    std::optional<BackendOpSupportFunc> check_support_func;
    std::optional<BackendOpAliasRuleFunc> alias_rule_func;
  };

  virtual ~Backend() = default;

  // Disable copy and move to enforce unique ownership
  Backend(const Backend&) = delete;
  Backend& operator=(const Backend&) = delete;
  Backend(Backend&&) = delete;
  Backend& operator=(Backend&&) = delete;

  /**
   * @brief Register an operator with backend-specific information
   *
   * Returns a registration entry for fluent interface configuration.
   *
   * @param op_name Operator name
   * @return Registration entry for method chaining
   */
  BackendOpRegistryEntry RegisterOp(const std::string& op_name);

  /**
   * @brief Finalize operator registration
   *
   * Internal method called by BackendOpRegistryEntry destructor.
   *
   * @param op_name Operator name
   * @param func Code generation function
   * @param infer_pipe_func Optional per-call pipe inference function
   * @param tile_layout_spec Optional input/output layout constraints
   * @param validate_func Optional final target validator
   * @param scratch_plan_func Optional compiler scratch synthesis query
   * @param check_support_func Optional call-specific support query
   * @param alias_rule_func Optional call-specific output alias constraints
   */
  void FinalizeOpRegistration(const std::string& op_name, BackendCodegenFunc func,
                              std::optional<BackendPipeInferFunc> infer_pipe_func = std::nullopt,
                              std::optional<BackendTileLayoutSpec> tile_layout_spec = std::nullopt,
                              std::optional<BackendOpValidateFunc> validate_func = std::nullopt,
                              std::optional<BackendScratchPlanFunc> scratch_plan_func = std::nullopt,
                              std::optional<BackendOpSupportFunc> check_support_func = std::nullopt,
                              std::optional<BackendOpAliasRuleFunc> alias_rule_func = std::nullopt);

  /**
   * @brief Infer pipeline type for a specific call
   *
   * First queries TryInferPipe(), then applies the legacy Vec/scalar fallback
   * for callers that do not require an exact hardware premise.
   *
   * @param call The call expression to infer pipe for
   * @return Inferred pipeline type
   */
  [[nodiscard]] ir::PipeType InferPipe(const ir::CallPtr& call) const;

  /**
   * @brief Infer the exact asynchronous execution pipe when backend metadata proves it.
   *
   * Unlike InferPipe(), this query never applies the legacy scalar/vector
   * fallback. Analyses that use pipe identity as a correctness or performance
   * premise must treat std::nullopt conservatively.
   */
  [[nodiscard]] std::optional<ir::PipeType> TryInferPipe(const ir::CallPtr& call) const;

  /**
   * @brief Get backend-specific operator information
   *
   * @param op_name Operator name
   * @return Pointer to operator info, or nullptr if not registered
   */
  [[nodiscard]] const BackendOpInfo* GetOpInfo(const std::string& op_name) const;

  /// A name queries registration. A call additionally checks the registered operand rule.
  [[nodiscard]] virtual std::vector<BackendCapability> GetCapabilities() const { return {}; }
  [[nodiscard]] bool HasCapability(std::string_view capability_id) const;
  void RegisterOpSupportRule(const std::string& op_name, BackendOpSupportFunc func);
  [[nodiscard]] virtual OpSupportResult CheckTypeSupport(const ir::TypePtr&, bool) const {
    return {OpSupportStatus::Supported, ""};
  }
  [[nodiscard]] virtual OpSupportResult CheckStmtSupport(const ir::StmtPtr&, bool) const {
    return {OpSupportStatus::Supported, ""};
  }
  [[nodiscard]] virtual OpSupportResult CheckFunctionSupport(const ir::FunctionPtr&) const {
    return {OpSupportStatus::Supported, ""};
  }

  [[nodiscard]] OpSupportResult CheckOpSupport(const std::string& op_name) const;
  [[nodiscard]] OpSupportResult CheckOpSupport(const ir::CallPtr& call) const;
  [[nodiscard]] std::optional<OpAliasRule> GetOpAliasRule(const ir::CallPtr& call) const;

  /// Query this backend's registered scratch rule without reading global target
  /// state. An unregistered op is an error; nullopt means a registered op has
  /// not supplied a rule, never "no scratch required" or "all inputs legal".
  [[nodiscard]] std::optional<OpScratchPlan> PlanOpScratch(const std::string& op_name,
                                                           const OpScratchRequest& request) const;

  /// Look up a qualified ISA macro's signal occupancy independently of PyPTO lowering coverage.
  /// The symbolic claims still require invocation binding. Missing names return nullopt, which does
  /// not certify unknown external implementations as signal-free.
  [[nodiscard]] virtual std::optional<sync::IsaMacroResources> FindIsaMacroResources(
      const std::string& name) const;

  /// Sorted snapshot of registered ISA macros with nonempty signal claims for this target.
  [[nodiscard]] virtual std::vector<std::string> GetIsaMacroNames() const;

  /**
   * @brief List the operators actually registered for this backend, sorted by name.
   *
   * The snapshot includes architecture-specific exclusions and overrides. It
   * describes registration, not support for every possible operand descriptor.
   */
  [[nodiscard]] std::vector<std::string> GetRegisteredOpNames() const;

  /**
   * @brief Get backend-specific tile layout constraints for an operator
   *
   * @param op_name Operator name
   * @return Pointer to tile layout spec, or nullptr if none is registered
   */
  [[nodiscard]] const BackendTileLayoutSpec* GetTileLayoutSpec(const std::string& op_name) const;

  /**
   * @brief Export backend to msgpack file
   *
   * @param path File path to export to
   * @throws RuntimeError if file cannot be written
   */
  void ExportToFile(const std::string& path) const;

  /**
   * @brief Import backend from msgpack file
   *
   * @param path File path to import from
   * @return Unique pointer to backend instance
   * @throws RuntimeError if file cannot be read or parsed
   */
  static std::unique_ptr<Backend> ImportFromFile(const std::string& path);

  /**
   * @brief Find memory path from source to destination
   *
   * Uses BFS to find shortest path through memory hierarchy.
   *
   * @param from Source memory space
   * @param to Destination memory space
   * @return Vector of memory spaces in the path (including from and to)
   */
  [[nodiscard]] std::vector<ir::MemorySpace> FindMemPath(ir::MemorySpace from, ir::MemorySpace to) const;

  /**
   * @brief Get memory size for a specific memory type
   *
   * Returns the size of a single memory component of the given type.
   * If the type exists in multiple cores, returns the size from the first occurrence.
   *
   * @param mem_type Memory space type
   * @return Memory size in bytes, or 0 if not found
   */
  [[nodiscard]] uint64_t GetMemSize(ir::MemorySpace mem_type) const;

  /**
   * @brief Total physical core count of a given core type across the whole SoC.
   *
   * Sums the per-cluster core counts of the requested type, weighted by cluster
   * and die multiplicities.
   *
   * @param core_type Core type to count (VECTOR / CUBE)
   * @return Number of physical cores of that type (0 if none)
   */
  [[nodiscard]] int GetCoreCount(ir::CoreType core_type) const;

  /**
   * @brief Get memory alignment for a specific memory type
   *
   * Returns the alignment requirement of a single memory component of the
   * given type. If the type exists in multiple cores, returns the alignment
   * from the first occurrence.
   *
   * @param mem_type Memory space type
   * @return Alignment in bytes, or 0 if not found
   */
  [[nodiscard]] uint64_t GetMemAlignment(ir::MemorySpace mem_type) const;

  /**
   * @brief Create a memory allocator policy for address allocation
   *
   * Returns a policy object that controls how AllocateMemoryAddr assigns
   * addresses (alignment, space filtering, ordering). The default
   * implementation returns a DefaultMemoryAllocatorPolicy. Derived backends
   * can override this to provide custom placement strategies.
   *
   * @return Owning pointer to the policy
   */
  [[nodiscard]] virtual ir::MemoryAllocatorPolicyPtr CreateMemoryAllocatorPolicy() const;

  /**
   * @brief Get backend type name for serialization
   *
   * @return Backend type name
   */
  [[nodiscard]] virtual std::string GetTypeName() const = 0;

  /// Get the architecture family identifier shared by related backends.
  [[nodiscard]] virtual std::string GetArchFamily() const = 0;

  /// Return the registered extension of this type, or nullptr if it is absent.
  template <typename ExtT>
  [[nodiscard]] const ExtT* GetExtension() const {
    return static_cast<const ExtT*>(GetExtensionRaw(std::type_index(typeid(ExtT))));
  }

  /// Return the registered extension of this type, or raise a configuration error.
  template <typename ExtT>
  [[nodiscard]] const ExtT& RequireExtension() const {
    return *static_cast<const ExtT*>(RequireExtensionRaw(std::type_index(typeid(ExtT)), typeid(ExtT).name()));
  }

  [[nodiscard]] virtual std::string GetTargetName() const { return GetTypeName(); }
  [[nodiscard]] virtual std::string GetDefaultSimPlatform() const { return ""; }
  [[nodiscard]] const sync::ResourceCatalog* GetSyncResourceCatalog() const;
  virtual void PopulateLoweringPasses(ir::PassPipeline& pipeline,
                                      const BackendLoweringOptions& options) const;

  /**
   * @brief Get the SoC structure
   *
   * @return Const reference to SoC
   */
  [[nodiscard]] const SoC& GetSoC() const { return *soc_; }

 protected:
  [[nodiscard]] virtual OpSupportResult CheckLoweredOpSupport(const std::string& op_name,
                                                              const ir::CallPtr& call) const;

  /**
   * @brief Construct backend with SoC
   *
   * Protected constructor - only derived classes can instantiate Backend.
   *
   * @param soc Immutable SoC structure (includes memory hierarchy)
   */
  explicit Backend(const SoC& soc) : soc_(&soc) {}

  Backend() = default;

  /// Register during construction. The immutable extension must outlive the backend.
  template <typename ExtT>
  void RegisterExtension(const ExtT* ext) {
    RegisterExtensionRaw(std::type_index(typeid(ExtT)), ext, typeid(ExtT).name());
  }

  void RegisterExtensionRaw(std::type_index key, const void* ext, const char* type_name);
  [[nodiscard]] const void* GetExtensionRaw(std::type_index key) const;
  [[nodiscard]] const void* RequireExtensionRaw(std::type_index key, const char* type_name) const;

  const SoC* soc_{nullptr};
  std::unordered_map<std::string, BackendOpInfo> backend_op_registry_{};

 private:
  OpSupportResult ResolveOpSupport(const std::string& op_name, const ir::CallPtr& call) const;
  std::unordered_map<std::string, BackendOpSupportFunc> frontend_op_support_registry_;
  std::unordered_map<std::type_index, const void*> extensions_{};
};

}  // namespace backend
}  // namespace pypto

#endif  // PYPTO_BACKEND_COMMON_BACKEND_H_
