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

#ifndef PYPTO_IR_TRANSFORMS_PASS_CONTEXT_H_
#define PYPTO_IR_TRANSFORMS_PASS_CONTEXT_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "pypto/core/error.h"
#include "pypto/ir/program.h"
#include "pypto/ir/transforms/ir_property.h"
#include "pypto/ir/transforms/utils/hardware_loop_analysis.h"
#include "pypto/ir/verifier/diagnostic_check_registry.h"

namespace pypto {

namespace backend {
class Backend;
class BackendHandler;
}  // namespace backend

namespace ir {

// Forward declare Pass to avoid circular include (pass_context.h <-> passes.h)
class Pass;

/**
 * @brief Emit a batch of diagnostics from the unified diagnostic channel.
 *
 * Warning severity always prints in full via LOG_WARN. PerfHint severity is
 * appended to `${ReportInstrument.output_dir}/perf_hints.log` when a
 * `ReportInstrument` is in the active context; in that case the console gets a
 * single LOG_INFO summary line (`[perf_hint] N hints across M sites; see
 * <path>`) instead of one line per hint, so build logs stay readable. With no
 * `ReportInstrument` there is no file, so each PerfHint is printed in full via
 * LOG_INFO. Error severity is rejected by INTERNAL_CHECK — errors should be
 * thrown via `VerificationError`, not emitted here.
 *
 * @param diags Diagnostics to emit. May be empty (no-op).
 * @param phase_label Human-readable label for the source phase
 *        (e.g. "pipeline_input", "pipeline_output", a pass name).
 */
void EmitDiagnostics(const std::vector<Diagnostic>& diags, const std::string& phase_label);

/**
 * @brief Controls when property verification runs
 */
enum class VerificationMode {
  None,           ///< No automatic verification
  Before,         ///< Verify required properties before each pass
  After,          ///< Verify produced properties after each pass
  BeforeAndAfter  ///< Verify both before and after each pass
};

/**
 * @brief Abstract base class for pass instrumentation
 *
 * PassInstruments are callbacks that run before/after each pass execution.
 * Subclass this to implement custom instrumentation (verification, logging, profiling, etc.).
 */
class PassInstrument {
 public:
  virtual ~PassInstrument() = default;

  /**
   * @brief Called before a pass is executed
   * @param pass The pass about to run
   * @param program The program before transformation
   */
  virtual void RunBeforePass(const Pass& pass, const ProgramPtr& program) = 0;

  /**
   * @brief Called after a pass is executed
   * @param pass The pass that just ran
   * @param program The program after transformation
   */
  virtual void RunAfterPass(const Pass& pass, const ProgramPtr& program) = 0;

  /**
   * @brief Called once after the final pass in the pipeline.
   *
   * Default no-op. Override to run end-of-pipeline analyses such as
   * performance-hint checks (issue #1180) that need a fully lowered IR.
   */
  virtual void RunAfterPipeline(const ProgramPtr& /*program*/) {}

  /**
   * @brief Get the name of this instrument
   */
  [[nodiscard]] virtual std::string GetName() const = 0;
};

using PassInstrumentPtr = std::shared_ptr<PassInstrument>;

/**
 * @brief Instrument that verifies IR properties before/after passes
 *
 * Uses PropertyVerifierRegistry to check that passes' required properties hold
 * before execution and produced properties hold after execution.
 */
class VerificationInstrument : public PassInstrument {
 public:
  explicit VerificationInstrument(VerificationMode mode);

  void RunBeforePass(const Pass& pass, const ProgramPtr& program) override;
  void RunAfterPass(const Pass& pass, const ProgramPtr& program) override;
  [[nodiscard]] std::string GetName() const override;

 private:
  VerificationMode mode_;
};

/**
 * @brief Instrument that invokes user-provided callbacks before/after each pass
 *
 * Enables lightweight, ad-hoc instrumentation (e.g., IR dumping, logging)
 * without subclassing PassInstrument. Null callbacks are silently skipped.
 */
class CallbackInstrument : public PassInstrument {
 public:
  using Callback = std::function<void(const Pass&, const ProgramPtr&)>;

  explicit CallbackInstrument(Callback before_pass = nullptr, Callback after_pass = nullptr,
                              std::string name = "CallbackInstrument");

  void RunBeforePass(const Pass& pass, const ProgramPtr& program) override;
  void RunAfterPass(const Pass& pass, const ProgramPtr& program) override;
  [[nodiscard]] std::string GetName() const override;

 private:
  Callback before_pass_;
  Callback after_pass_;
  std::string name_;
};

/**
 * @brief Instrument that names the directory pipeline artifacts are written to.
 *
 * It observes no pass itself; its only job is to carry `output_dir` so that
 * `DiagnosticInstrument` knows where to append `perf_hints.log`. Register it in
 * the context whenever a compilation should produce on-disk diagnostics.
 *
 * Usage (Python):
 * @code
 *   instrument = passes.ReportInstrument("/path/to/output")
 *   with passes.PassContext([instrument]):
 *       pipeline.run(program)
 * @endcode
 */
class ReportInstrument : public PassInstrument {
 public:
  explicit ReportInstrument(std::string output_dir);

  void RunBeforePass(const Pass& pass, const ProgramPtr& program) override;
  void RunAfterPass(const Pass& pass, const ProgramPtr& program) override;
  [[nodiscard]] std::string GetName() const override;

  /**
   * @brief Path of the directory that holds report files.
   *
   * Exposed so that `DiagnosticInstrument` can append its perf-hint log
   * (`perf_hints.log`) into the same folder when this instrument is present
   * in the active context.
   */
  [[nodiscard]] const std::string& GetOutputDir() const { return output_dir_; }

 private:
  std::string output_dir_;
};

/**
 * @brief Instrument that runs registered diagnostic checks (warnings + perf hints).
 *
 * Checks declare their phase at registration; this instrument fires each
 * check at every pass boundary and the registry filters by phase. Output is
 * dispatched by `EmitDiagnostics`: Warnings print in full via `LOG_WARN`;
 * PerfHints are appended to `${ReportInstrument.output_dir}/perf_hints.log`
 * when a `ReportInstrument` is in the active context, with the console getting
 * a single `LOG_INFO` summary line in that case (and the full per-hint lines
 * otherwise).
 *
 * For advanced use outside PassPipeline or fine-grained per-instrument
 * control. PassPipeline::Run runs the registered checks directly without
 * needing this instrument; constructing one explicitly is only required when
 * driving passes outside the pipeline.
 */
class DiagnosticInstrument : public PassInstrument {
 public:
  explicit DiagnosticInstrument(DiagnosticCheckSet checks = DiagnosticCheckRegistry::GetAllChecks());

  void RunBeforePass(const Pass& pass, const ProgramPtr& program) override;
  void RunAfterPass(const Pass& pass, const ProgramPtr& program) override;
  void RunAfterPipeline(const ProgramPtr& program) override;
  [[nodiscard]] std::string GetName() const override;

 private:
  DiagnosticCheckSet checks_;
  bool pre_pipeline_done_;
};

/**
 * @brief Context that holds instruments and manages a thread-local stack
 *
 * PassContext provides a `with`-style nesting mechanism. When active, Pass::operator()
 * will run the context's instruments before/after each pass execution.
 *
 * Usage (Python):
 * @code
 *   with PassContext([VerificationInstrument(VerificationMode.AFTER)]):
 *       result = some_pass(program)  # instruments fire automatically
 * @endcode
 */
/**
 * @brief Selects who plans on-chip buffer memory.
 *
 * PyPTO runs its legacy coalescing allocator and bakes physical addresses into
 * `pto.alloc_tile addr = ...`. DsaRP keeps semantic aliases but replaces
 * opportunistic coalescing with capacity-constrained DSA with reuse penalties.
 * PtoAS skips the PyPTO allocation passes, emits no addresses, and lets the
 * ptoas PlanMemory pass allocate at `--pto-level=level2`.
 */
enum class MemoryPlanner {
  PyPTO = 0,  ///< Legacy PyPTO coalescing + address allocation (ptoas level 3).
  PtoAS = 1,  ///< ptoas PlanMemory allocates (ptoas level 2).
  DsaRP = 2,  ///< In-tree DSA with automatically recognized reuse penalties.
};

/// PTOAS automatic synchronization policy. Buffer-ID synchronization requires A5.
enum class AutoSyncStrategy { Event = 0, BufId = 1 };

/**
 * @brief Which Simpler runtime ABI a compilation targets.
 *
 * The runtime families differ in where the task graph is built, which is what
 * decides whether an orchestration fragment can be recorded and replayed at
 * all. Codegen resolves the selected family to a Simpler implementation for
 * the target architecture. Passes use the family to legalize IR.
 */
enum class RuntimeKind : uint8_t {
  /// Task graph built on the AICPU, dependencies auto-derived through the
  /// TensorMap. The production runtime, and the default.
  TensorMapAndRingBuffer = 0,
  /// Host CPU builds the whole task graph up front, which is what makes Graph
  /// Execution (record once, replay) possible.
  HostBuildGraph = 1,
};

inline constexpr bool IsHostBuildGraph(RuntimeKind kind) { return kind == RuntimeKind::HostBuildGraph; }

inline constexpr RuntimeKind kDefaultRuntimeKind = RuntimeKind::TensorMapAndRingBuffer;

/**
 * @brief Wire name for a runtime kind.
 *
 * This spelling identifies the application-facing compile selection. Codegen
 * writes its target-specific Simpler implementation name into kernel_config.py.
 *
 * @param kind The runtime kind
 * @return Wire name, e.g. "host_build_graph"
 */
[[nodiscard]] std::string RuntimeKindToName(RuntimeKind kind);

/**
 * @brief Parse a wire name back into a runtime kind.
 *
 * @param name Application-facing runtime selection
 * @return The matching kind
 * @throws pypto::ValueError if the name is not one PyPTO can compile for
 */
[[nodiscard]] RuntimeKind RuntimeKindFromName(const std::string& name);

class PassContext {
 public:
  /**
   * @brief Create a context with instruments and optional verification/diagnostic settings
   * @param instruments List of pass instruments
   * @param verification_level Verification level (default: Basic)
   * @param diagnostic_phase Default phase gate for the diagnostic channel
   *        (default: PrePipeline). Setting this to None disables warnings AND
   *        performance hints; finer-grained control uses `disabled_diagnostics`.
   * @param disabled_diagnostics Diagnostic checks to skip — keyed by
   *        DiagnosticCheck enum (default: UnusedControlFlowResult).
   *        Performance hints are on by default; disable individual hints by
   *        adding their DiagnosticCheck values here.
   * @param memory_planner Who plans on-chip buffer memory (default: PyPTO).
   *        DsaRP replaces MemoryReuse with in-tree capacity-constrained DSA-RP.
   *        PtoAS skips PyPTO address allocation so ptoas PlanMemory owns it.
   * @param enable_pypto_l0c_double_buffer Legacy compatibility flag (default:
   *        false). This flag does not enable automatic dbC for PyPTO or DsaRP;
   *        PtoAS retains its existing automatic selection independently of it.
   *        Explicit buffering declarations are preserved.
   * @param runtime Which Simpler runtime ABI to target (default:
   *        TensorMapAndRingBuffer). Passes that must legalize IR for a specific
   *        runtime switch on this rather than inspecting codegen options.
   * @param sync_strategy PTOAS auto synchronization (default: Event; BufId requires A5).
   * @param enable_buffer_ir Enable Buffer IR for supported whole kernels (default: true).
   *        Unsupported kernels retain Tile IR; selected-kernel failures propagate.
   * @param enable_software_pipeline Lower eligible pipeline loops to rotating
   *        slots with explicit prefetch (default: false). Requires PyPTO memory
   *        planning and the tile IR pipeline.
   */
  explicit PassContext(std::vector<PassInstrumentPtr> instruments,
                       VerificationLevel verification_level = VerificationLevel::Basic,
                       DiagnosticPhase diagnostic_phase = DiagnosticPhase::PrePipeline,
                       DiagnosticCheckSet disabled_diagnostics = {DiagnosticCheck::UnusedControlFlowResult},
                       MemoryPlanner memory_planner = MemoryPlanner::PyPTO,
                       bool enable_pypto_l0c_double_buffer = false, RuntimeKind runtime = kDefaultRuntimeKind,
                       bool enable_buffer_ir = true, bool enable_software_pipeline = false,
                       bool report_hardware_loops = false,
                       AutoSyncStrategy sync_strategy = AutoSyncStrategy::Event);

  /**
   * @brief Push this context onto the thread-local stack
   */
  void EnterContext();

  /**
   * @brief Pop this context from the thread-local stack
   */
  void ExitContext();

  /**
   * @brief Run all instruments' RunBeforePass
   */
  void RunBeforePass(const Pass& pass, const ProgramPtr& program);

  /**
   * @brief Run all instruments' RunAfterPass
   */
  void RunAfterPass(const Pass& pass, const ProgramPtr& program);

  /**
   * @brief Run all instruments' RunAfterPipeline (called by PassPipeline once
   *        after the final pass has finished).
   */
  void RunAfterPipeline(const ProgramPtr& program);

  /**
   * @brief Get the verification level for this context
   */
  [[nodiscard]] VerificationLevel GetVerificationLevel() const;

  /**
   * @brief Get the diagnostic phase gate for this context.
   *
   * `None` disables warnings and performance hints entirely. Other values
   * are passed through to the instrument; per-check phase still comes from
   * the registry.
   */
  [[nodiscard]] DiagnosticPhase GetDiagnosticPhase() const;

  /**
   * @brief Get the diagnostic checks suppressed by this context (keyed by
   *        `DiagnosticCheck`). Applies to both warnings and performance hints.
   */
  [[nodiscard]] const DiagnosticCheckSet& GetDisabledDiagnostics() const;

  /**
   * @brief Get the instruments registered on this context
   */
  [[nodiscard]] const std::vector<PassInstrumentPtr>& GetInstruments() const;

  /**
   * @brief Get the memory planner selection for this context
   */
  [[nodiscard]] MemoryPlanner GetMemoryPlanner() const;

  /**
   * @brief Return the legacy flag; it does not override the planner's dbC policy.
   */
  [[nodiscard]] bool GetEnablePyptoL0cDoubleBuffer() const;

  /**
   * @brief Get the target Simpler runtime ABI for this context.
   *
   * Passes gate runtime-specific legalization on this value.
   */
  [[nodiscard]] RuntimeKind GetRuntime() const;

  /// PTOAS automatic synchronization policy (Event by default).
  [[nodiscard]] AutoSyncStrategy GetSyncStrategy() const;

  /// Whether supported whole kernels use Buffer IR.
  [[nodiscard]] bool GetEnableBufferIR() const;

  /** @brief Whether eligible pipeline loops use explicit software pipelining. */
  [[nodiscard]] bool GetEnableSoftwarePipeline() const;

  /**
   * @brief Get the currently active context (top of thread-local stack)
   * @return Pointer to current context, or nullptr if none
   */
  static PassContext* Current();

  /// Resolve the backend through the active context, falling back to the configured
  /// backend for standalone passes. Raises ValueError if no backend is configured.
  [[nodiscard]] static const backend::Backend* CurrentBackend();

  /// Resolve the handler through the active context or, for standalone passes,
  /// the configured backend. Raises ValueError if no backend is configured.
  [[nodiscard]] static const backend::BackendHandler* CurrentBackendHandler();

  /// Access registered operator rules through the same target resolution as
  /// GetBackendHandler; this does not introduce per-context target ownership.
  [[nodiscard]] const backend::Backend* GetBackend() const;

  /// Return the configured backend, or nullptr when target selection is optional.
  [[nodiscard]] const backend::Backend* TryGetBackend() const;

  /**
   * @brief Convenience accessor for the currently configured BackendHandler.
   *
   * Equivalent to `BackendConfig::GetBackend()->GetHandler()`. Provided so
   * that passes can dispatch backend-specific behaviour through the
   * PassContext (per the `pass-context-config` rule) without taking a
   * direct dependency on the global BackendConfig from every call site.
   *
   * @return Pointer to the active backend handler (never null).
   * @throws pypto::ValueError if backend type has not been configured.
   */
  [[nodiscard]] const backend::BackendHandler* GetBackendHandler() const;

  /// Host-only codegen may run without a device backend; its profile is unsupported.
  [[nodiscard]] HardwareLoopProfile GetHardwareLoopProfile() const;

  [[nodiscard]] bool GetReportHardwareLoops() const { return report_hardware_loops_; }
  [[nodiscard]] const std::vector<HardwareLoopQualification>& GetHardwareLoopReports() const {
    return hardware_loop_reports_;
  }
  /// Replace, never accumulate, reports at each codegen boundary. No cached proof.
  void SetHardwareLoopReports(std::vector<HardwareLoopQualification> reports) {
    hardware_loop_reports_ = std::move(reports);
  }

 private:
  bool report_hardware_loops_ = false;
  std::vector<HardwareLoopQualification> hardware_loop_reports_;
  std::vector<PassInstrumentPtr> instruments_;
  VerificationLevel verification_level_;
  DiagnosticPhase diagnostic_phase_;
  DiagnosticCheckSet disabled_diagnostics_;
  MemoryPlanner memory_planner_;
  bool enable_pypto_l0c_double_buffer_;
  RuntimeKind runtime_;
  bool enable_buffer_ir_;
  bool enable_software_pipeline_;
  AutoSyncStrategy sync_strategy_;
  PassContext* previous_;

  static thread_local PassContext* current_;
};

}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_TRANSFORMS_PASS_CONTEXT_H_
