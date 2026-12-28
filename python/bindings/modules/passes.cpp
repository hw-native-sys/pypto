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

#include "pypto/ir/transforms/passes.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/function.h>    // NOLINT(misc-include-cleaner) -- registers std::function casters
#include <nanobind/stl/shared_ptr.h>  // NOLINT(misc-include-cleaner) -- registers shared_ptr casters
#include <nanobind/stl/string.h>      // NOLINT(misc-include-cleaner) -- registers std::string casters
#include <nanobind/stl/vector.h>      // NOLINT(misc-include-cleaner) -- registers std::vector casters

#include <string>
#include <vector>

#include "pypto/backend/ascend/ascend_l0_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_type.h"
#include "pypto/core/error.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/ir_property.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/utils/l0_tile_chooser.h"
#include "pypto/ir/transforms/utils/stmt_dependency_analysis.h"
#include "pypto/ir/verifier/backend_capabilities.h"
#include "pypto/ir/verifier/diagnostic_check_registry.h"
#include "pypto/ir/verifier/property_verifier_registry.h"
#include "pypto/ir/verifier/verification_error.h"
#include "pypto/ir/verifier/verifier.h"

namespace nb = nanobind;

namespace pypto {
namespace python {

using namespace pypto::ir;  // NOLINT(build/namespaces)

// Keep the flat Python tuning API backed by the same per-invocation
// calibration used by the C++ chooser.
template <typename T>
static void BindCost(nb::class_<utils::L0TileConfig>& config, const char* name,
                     T backend::AscendL0CostModel::* field) {
  config.def_prop_rw(
      name, [field](const utils::L0TileConfig& cfg) { return cfg.cost_model.*field; },
      [field](utils::L0TileConfig& cfg, T value) { cfg.cost_model.*field = value; });
}

void BindPass(nb::module_& m) {
  // Create a new 'passes' submodule (using 'passes' instead of 'pass' to avoid Python keyword)
  nb::module_ passes = m.def_submodule("passes", "IR transformation passes");

  // Bind IRProperty enum
  nb::enum_<IRProperty>(passes, "IRProperty", "Verifiable IR properties")
      .value("SSAForm", IRProperty::SSAForm, "IR is in SSA form")
      .value("TypeChecked", IRProperty::TypeChecked, "IR has passed type checking")
      .value("NoNestedCalls", IRProperty::NoNestedCalls, "No nested call expressions")
      .value("NormalizedStmtStructure", IRProperty::NormalizedStmtStructure, "Statement structure normalized")
      .value("NoRedundantBlocks", IRProperty::NoRedundantBlocks, "No single-child or nested SeqStmts")
      .value("SplitIncoreOrch", IRProperty::SplitIncoreOrch, "InCore scopes outlined into separate functions")
      .value("HasMemRefs", IRProperty::HasMemRefs, "MemRef objects initialized on variables")
      .value("IncoreTileOps", IRProperty::IncoreTileOps,
             "InCore functions use tile ops (tile types, load/store)")
      .value("AllocatedMemoryAddr", IRProperty::AllocatedMemoryAddr,
             "All MemRefs have valid addresses within buffer limits")
      .value("MixedKernelExpanded", IRProperty::MixedKernelExpanded,
             "Mixed InCore functions split into AIC+AIV")
      .value("ClusterOutlined", IRProperty::ClusterOutlined, "Cluster scopes outlined into Group functions")
      .value("TileOps2D", IRProperty::TileOps2D, "All tile ops use ≤2D tiles")
      .value("TileMemoryInferred", IRProperty::TileMemoryInferred,
             "TileType memory_space populated in InCore functions")
      .value("BreakContinueValid", IRProperty::BreakContinueValid,
             "Break/continue only in sequential/while loops")
      .value("UseAfterDef", IRProperty::UseAfterDef, "All variable uses are dominated by a definition")
      .value("HierarchyOutlined", IRProperty::HierarchyOutlined,
             "Hierarchy scopes outlined into level/role functions")
      .value("GraphOutlined", IRProperty::GraphOutlined,
             "Graph scopes outlined into FunctionType::Graph functions")
      .value("StructuredCtrlFlow", IRProperty::StructuredCtrlFlow,
             "No BreakStmt/ContinueStmt — only structured control flow")
      .value("VectorKernelSplit", IRProperty::VectorKernelSplit,
             "AIV functions with split mode have tpop shapes and store offsets adjusted")
      .value("OutParamNotShadowed", IRProperty::OutParamNotShadowed, "Out/InOut params are not reassigned")
      .value("NoNestedInCore", IRProperty::NoNestedInCore,
             "No nested InCore scopes (ScopeStmt inside ScopeStmt)")
      .value("InOutUseValid", IRProperty::InOutUseValid,
             "No reads of InOut/Out-passed variables after the call (RFC #1026)")
      .value("PipelineLoopValid", IRProperty::PipelineLoopValid,
             "Bidirectional invariant: ForStmt.kind_ == Pipeline ⇔ has pipeline_stages attr")
      .value("PipelineResolved", IRProperty::PipelineResolved,
             "No ForKind::Pipeline survives; produced by CanonicalizeIOOrder")
      .value("CallDirectionsResolved", IRProperty::CallDirectionsResolved,
             "Every non-builtin Call has explicit attrs['arg_directions'] (see Call::GetArgDirections)")
      .value("TileTypeCoherence", IRProperty::TileTypeCoherence,
             "Every TileType has canonical tile_view (implicit views stored as nullopt)")
      .value("InlineFunctionsEliminated", IRProperty::InlineFunctionsEliminated,
             "No FunctionType::Inline functions or Calls to them remain")
      .value("OrchestrationReferencesResolved", IRProperty::OrchestrationReferencesResolved,
             "Every non-builtin Call in an Orchestration function targets a Function in the Program")
      .value("TensorViewCanonical", IRProperty::TensorViewCanonical,
             "Every TensorType.tensor_view_ is canonical per RFC #1300 §2.2")
      .value("ArrayNotEscaped", IRProperty::ArrayNotEscaped,
             "ArrayType never appears as a function parameter or return type")
      .value("CommDomainScopesMaterialized", IRProperty::CommDomainScopesMaterialized,
             "Host_orch bodies are wrapped in CommDomainScopeStmts (one per inferred comm domain) and "
             "pld.tensor.window result types carry DistributedTensorType.window_buffer_ back-references")
      .value("DistTensorCtxMaterialized", IRProperty::DistTensorCtxMaterialized,
             "No pld.system.get_comm_ctx survives outside host orchestration; every chip-orchestration / "
             "device communication context is an explicit CommCtxType SSA value traceable to a parameter")
      .value("RuntimeScopesMaterialized", IRProperty::RuntimeScopesMaterialized,
             "Orchestration functions carry explicit RuntimeScopeStmt nodes for the function body and "
             "for/if bodies; codegen no longer emits implicit SIMPLER_SCOPE() wrappers")
      .value("AssignTypeSymmetry", IRProperty::AssignTypeSymmetry,
             "Every AssignStmt has structural_equal(var->GetType(), value->GetType()) — covers dtype, "
             "shape, tile_view/tensor_view, and TileType memory_space (memref excluded as an allocation "
             "detail; memory_space exists only on TileType, not TensorType)")
      .value("ManualDepsOnSubmitOnly", IRProperty::ManualDepsOnSubmitOnly,
             "No plain cross-function Call (GlobalVar callee) carries attrs['manual_dep_edges'] — manual "
             "dependency edges live in the typed Submit::deps_ field. Op calls (system.task_dummy) are "
             "exempt")
      .value("ReturnParamsExplicit", IRProperty::ReturnParamsExplicit,
             "InCore/Group/Spmd tensor returns reference function params by pointer identity, so the "
             "return->param map is a lookup (#1702)")
      .value("UnrollResolved", IRProperty::UnrollResolved,
             "No ForKind::Unroll survives; produced by UnrollLoops")
      .value("AivSplitValid", IRProperty::AivSplitValid,
             "Split-mode AIV/AIC functions (explicit split_aiv marker + non-None split mode) have no "
             "vector reduce op that collapses the split axis (partial-reduction miscompile)")
      .value("HardSyncallOccupancyValid", IRProperty::HardSyncallOccupancyValid,
             "Every hard (FFTS) system.syncall is launched at full occupancy: the enclosing pl.spmd fills "
             "all physical cores of the barrier's core_type. A partial/over launch deadlocks on device "
             "(507018) -- use mode=\"soft\" for partial occupancy")
      .value("IterArgCarryClassified", IRProperty::IterArgCarryClassified,
             "Every ForStmt with iter_args in an Orchestration function carries an "
             "attrs['iter_arg_rebind_<i>'] classification per slot (plus attrs['iter_arg_array_size_<i>'] "
             "for TaskId array carries), so orchestration codegen reads the carry lowering")
      .value("AccToGmStoreValid", IRProperty::AccToGmStoreValid,
             "Every tile.store draining an Acc-resident tile targets a GM tensor whose dtype the "
             "backend fix-pipe can narrow into (INT32/FP32/FP16[/BF16]); INT8/INT16 must route "
             "through a Vec tile instead. A store carrying a FIXPIPE epilogue (pre_quant / "
             "pre_relu) is judged by the scale-bearing table instead, which does reach INT8, and "
             "an epilogue on a non-Acc source is rejected")
      .value("FixpipeEpilogueValid", IRProperty::FixpipeEpilogueValid,
             "Every tile.assemble carrying a FIXPIPE epilogue (pre_quant / pre_relu) is an Acc->Mat "
             "writeback the fix-pipe can perform: pre_relu alone rides the unscaled narrowing, while "
             "pre_quant is accepted only for backend-supported dtype pairs; the Acc->GM half of the "
             "contract is AccToGmStoreValid")
      .value("AtomicAddDtypeValid", IRProperty::AtomicAddDtypeValid,
             "Every atomic-add write into GM (tile.store / tensor.assemble / pld.tensor.put / "
             "pld.tile.put / pld.tensor.remote_store / pld.tile.remote_store) targets a dtype the "
             "backend store pipe can combine; a bf16 destination requires the Ascend910 (A2/A3) "
             "profile")
      .value("AccCompactValid", IRProperty::AccCompactValid,
             "Every tile.matmul_acc / tile.matmul_mx_acc accumulates into a CompactMode.normal "
             "buffer when mad's pitch (ceil(lhs validRow/16)*16) differs from the accumulator's "
             "physical row count, and no tile outside Left/Right/Acc carries a compact mode")
      .value("GraphBoundaryLegalized", IRProperty::GraphBoundaryLegalized,
             "Every FunctionType::Graph function satisfies the host_build_graph boundary contract: "
             "derived boundary scalars hoisted to the call sites, a signature within the runtime's "
             "tensor/direction/return limits, and no call site the runtime could not cache")
      .value("AccStorePhaseValid", IRProperty::AccStorePhaseValid,
             "Every tile.gemv/tile.gemv_acc/tile.gemv_bias with acc_phase=AccPhase.Final is paired in "
             "the "
             "same straight-line region with exactly one tile.store of that value using "
             "st_phase=STPhase.Final, and every final store has such a live producer")
      .value("NoScalarKernelReturn", IRProperty::NoScalarKernelReturn,
             "No device function (InCore / AIC / AIV / Group / Spmd) returns a Scalar. Those types "
             "mean a dispatchable task, and the runtime passes scalars in by value while returning "
             "only tensors, so such a return has no carrier -- write the value into a [1] tensor "
             "output and read it back with pl.tensor.read. Scalar[TASK_ID] is exempt, and a "
             "device-side scalar helper belongs in an Inline function")
      .value("AivSplitLoweredValid", IRProperty::AivSplitLoweredValid,
             "Lowered AIV split regions and compatible flat bodies have valid cross-core boundaries")
      .value("BufferIR", IRProperty::BufferIR,
             "InCore/AIC/AIV use explicit buffer handles and valid registered buffer calls; "
             "includes SSA, lexical use-after-definition, and assignment symmetry, not lifetime or "
             "initialization proofs")
      .value("TileStorageLegalized", IRProperty::TileStorageLegalized,
             "Device region boundaries use canonical, nonoverlapping allocation windows")
      .value("TileStorageAllocated", IRProperty::TileStorageAllocated,
             "Device region storage and transfers also have nonoverlapping effective address windows")
      .value("RegScopeValid", IRProperty::RegScopeValid, "Register region ownership and schemas")
      .value("HardwareLoopContractValid", IRProperty::HardwareLoopContractValid,
             "Required hardware loops retain Sequential intent")
      .value("SimtValid", IRProperty::SimtValid, "Canonical SIMT helper and launch contracts")
      .value("SimtOutputsMaterialized", IRProperty::SimtOutputsMaterialized,
             "Writable SIMT Tiles have dedicated initialized output storage")
      .value("SimtSpecialized", IRProperty::SimtSpecialized, "SIMT helper resources match their launches")
      .value("AsyncHandleProvenance", IRProperty::AsyncHandleProvenance,
             "Distributed async events and sessions trace to matching SSA definitions")
      .value("ClosedTypeSymbols", IRProperty::ClosedTypeSymbols, "Function signature symbols are bound")
      .value("RuntimeScopeLifetimeValid", IRProperty::RuntimeScopeLifetimeValid,
             "Tensor uses respect materialized runtime scope lifetimes")
      .value("BackendCapabilitiesValid", IRProperty::BackendCapabilitiesValid,
             "IR is supported by the selected backend")
      .value("SignatureContractValid", IRProperty::SignatureContractValid,
             "Tensor parameters, return slots, and submit arguments satisfy the signature contract")
      .value("AsyncSessionsMaterialized", IRProperty::AsyncSessionsMaterialized,
             "Session operands trace to earlier make_session results. Completion modes match "
             "event consumers and waits name the submitting session. The verifier checks URMA "
             "remote endpoint domains and accepts ambiguous external bindings. RDMA checks "
             "endpoint domains at submission.");

  // Bind IRPropertySet
  auto ir_property_set = nb::class_<IRPropertySet>(passes, "IRPropertySet", "A set of IR properties");
  ir_property_set.def(nb::init<>(), "Create an empty property set")
      .def("insert", &IRPropertySet::Insert, nb::arg("prop"), "Insert a property")
      .def("remove", &IRPropertySet::Remove, nb::arg("prop"), "Remove a property")
      .def("contains", &IRPropertySet::Contains, nb::arg("prop"), "Check if property is in set")
      .def("contains_all", &IRPropertySet::ContainsAll, nb::arg("other"),
           "Check if set contains all of other")
      .def("union_with", &IRPropertySet::Union, nb::arg("other"), "Return union of this and other")
      .def("intersection", &IRPropertySet::Intersection, nb::arg("other"), "Return intersection")
      .def("difference", &IRPropertySet::Difference, nb::arg("other"), "Return this minus other")
      .def("empty", &IRPropertySet::Empty, "Check if empty")
      .def("to_list", &IRPropertySet::ToVector, "Convert to list of properties")
      .def("__str__", &IRPropertySet::ToString)
      .def("__repr__", &IRPropertySet::ToString)
      .def("__eq__", &IRPropertySet::operator==)
      .def("__ne__", &IRPropertySet::operator!=);
  // Unhashable: IRPropertySet is mutable via insert()/remove(); a hashable
  // mutable type would silently corrupt set/dict invariants if mutated after
  // insertion. Setting __hash__ = None is the Python convention.
  ir_property_set.attr("__hash__") = nb::none();

  // Bind VerificationMode enum
  nb::enum_<VerificationMode>(passes, "VerificationMode", "Controls when property verification runs")
      .value("NONE", VerificationMode::None, "No automatic verification")
      .value("BEFORE", VerificationMode::Before, "Verify required properties before each pass")
      .value("AFTER", VerificationMode::After, "Verify produced properties after each pass")
      .value("BEFORE_AND_AFTER", VerificationMode::BeforeAndAfter, "Verify both before and after each pass");

  // Bind VerificationLevel enum
  nb::enum_<VerificationLevel>(passes, "VerificationLevel",
                               "Controls automatic pass and pipeline verification")
      .value("NONE", VerificationLevel::None, "No automatic verification (fastest)")
      .value("BASIC", VerificationLevel::Basic,
             "Verify lightweight properties and preserve signatures across passes (default)")
      .value("ROUNDTRIP", VerificationLevel::Roundtrip,
             "BASIC + print→parse structural-equality check after every pass");

  nb::enum_<AutoSyncStrategy>(passes, "AutoSyncStrategy", "PTOAS automatic synchronization policy")
      .value("EVENT", AutoSyncStrategy::Event, "Event synchronization (default)")
      .value("BUFID", AutoSyncStrategy::BufId, "Buffer-ID synchronization (A5 only)");

  // Bind MemoryPlanner enum
  nb::enum_<MemoryPlanner>(passes, "MemoryPlanner", "Selects who plans on-chip buffer memory")
      .value("PYPTO", MemoryPlanner::PyPTO,
             "PyPTO's AllocateMemoryAddr bakes physical addresses (ptoas --pto-level=level3)")
      .value("DSA_RP", MemoryPlanner::DsaRP,
             "PyPTO's in-tree DSA planner minimizes recognized reuse penalties within capacity")
      .value("PTOAS", MemoryPlanner::PtoAS,
             "Skip pypto allocation passes; ptoas PlanMemory allocates (--pto-level=level2)");

  nb::enum_<RuntimeKind>(passes, "RuntimeKind", "Which Simpler runtime ABI a compilation targets")
      .value("TENSORMAP_AND_RINGBUFFER", RuntimeKind::TensorMapAndRingBuffer,
             "Task graph built on the AICPU, dependencies auto-derived through the TensorMap "
             "(default)")
      .value("HOST_BUILD_GRAPH", RuntimeKind::HostBuildGraph,
             "Host CPU builds the whole task graph up front; required for Graph Execution");

  passes.def("is_host_build_graph", &IsHostBuildGraph, nb::arg("kind"));

  passes.def("runtime_kind_to_name", &RuntimeKindToName, nb::arg("kind"),
             R"(Application-facing runtime selection, e.g. "host_build_graph")");
  passes.def("runtime_kind_from_name", &RuntimeKindFromName, nb::arg("name"),
             "Parse an application-facing runtime selection into a RuntimeKind");

  // Bind DiagnosticPhase enum
  nb::enum_<DiagnosticPhase>(passes, "DiagnosticPhase",
                             "Controls when DiagnosticInstrument runs registered checks "
                             "(warnings + performance hints)")
      .value("NONE", DiagnosticPhase::None, "Disable warnings and performance hints entirely")
      .value("PRE_PIPELINE", DiagnosticPhase::PrePipeline,
             "Run pre-pipeline checks once before first pass (default)")
      .value("POST_PASS", DiagnosticPhase::PostPass, "Run post-pass checks after every pass (debugging)")
      .value("POST_PIPELINE", DiagnosticPhase::PostPipeline,
             "Run post-pipeline checks once after the last pass (default for performance hints)");

  passes.def("get_default_diagnostic_phase", &GetDefaultDiagnosticPhase,
             "Get the default diagnostic phase (from PYPTO_WARNING_LEVEL env var, default: PrePipeline)");

  // Bind DiagnosticCheck enum
  nb::enum_<DiagnosticCheck>(passes, "DiagnosticCheck", "Identifies a specific diagnostic check")
      .value("UnusedVariable", DiagnosticCheck::UnusedVariable, "Variable defined but never read")
      .value("UnusedControlFlowResult", DiagnosticCheck::UnusedControlFlowResult,
             "Unused return variable from for/while/if statement")
      .value("TileInnermostDimGranularity", DiagnosticCheck::TileInnermostDimGranularity,
             "Tile innermost dim below recommended HW memory-access granularity (PH001)")
      .value("OutParamWriteDropped", DiagnosticCheck::OutParamWriteDropped,
             "Rebinding an Out/InOut parameter drops the caller's write")
      .value("ScalarWriteLineShared", DiagnosticCheck::ScalarWriteLineShared,
             "pl.write from concurrent task instances may share a 64-byte cache line")
      .value("InParamWritten", DiagnosticCheck::InParamWritten,
             "A parameter declared In that its own function body writes. The write is invisible to "
             "dependency analysis, so nothing is ordered against it");

  // Bind DiagnosticCheckSet
  auto diagnostic_check_set =
      nb::class_<DiagnosticCheckSet>(passes, "DiagnosticCheckSet", "A set of diagnostic checks");
  diagnostic_check_set.def(nb::init<>(), "Create an empty diagnostic check set")
      .def("insert", &DiagnosticCheckSet::Insert, nb::arg("check"), "Insert a diagnostic check")
      .def("remove", &DiagnosticCheckSet::Remove, nb::arg("check"), "Remove a diagnostic check")
      .def("contains", &DiagnosticCheckSet::Contains, nb::arg("check"), "Check if check is in set")
      .def("empty", &DiagnosticCheckSet::Empty, "Check if empty")
      .def("difference", &DiagnosticCheckSet::Difference, nb::arg("other"), "Return this minus other")
      .def("union_with", &DiagnosticCheckSet::Union, nb::arg("other"), "Return union of this and other")
      .def("to_list", &DiagnosticCheckSet::ToVector, "Convert to list of diagnostic checks")
      .def("__str__", &DiagnosticCheckSet::ToString)
      .def("__repr__", &DiagnosticCheckSet::ToString)
      .def("__eq__", &DiagnosticCheckSet::operator==)
      .def("__ne__", &DiagnosticCheckSet::operator!=);
  // Unhashable for the same reason as IRPropertySet — mutable via insert/remove.
  diagnostic_check_set.attr("__hash__") = nb::none();

  // Bind DiagnosticCheckRegistry
  nb::class_<DiagnosticCheckRegistry>(passes, "DiagnosticCheckRegistry",
                                      "Registry of diagnostic checks (warnings + performance hints)")
      .def_static(
          "run_checks",
          [](const DiagnosticCheckSet& checks, DiagnosticPhase phase, const ProgramPtr& program) {
            return DiagnosticCheckRegistry::GetInstance().RunChecks(checks, phase, program);
          },
          nb::arg("checks"), nb::arg("phase"), nb::arg("program"),
          "Run diagnostic checks at the given phase and collect diagnostics")
      .def_static("get_all_checks", &DiagnosticCheckRegistry::GetAllChecks,
                  "Get all registered diagnostic checks")
      .def_static("get_warning_checks", &DiagnosticCheckRegistry::GetWarningChecks,
                  "Get all registered Warning-severity checks")
      .def_static("get_perf_hint_checks", &DiagnosticCheckRegistry::GetPerfHintChecks,
                  "Get all registered PerfHint-severity checks");

  // Verification functions
  passes.def(
      "get_verified_properties", []() { return GetVerifiedProperties(); },
      "Get the set of properties automatically verified during compilation");
  passes.def("get_default_urma_debug_checks", &GetDefaultUrmaDebugChecks,
             "Whether this compiler build enables A5 tensor URMA validation by default");
  passes.def("get_default_verification_level", &GetDefaultVerificationLevel,
             "Get the default verification level (from PYPTO_VERIFY_LEVEL env var, default: Basic)");
  passes.def(
      "check_backend_support",
      [](const ProgramPtr& program, const nb::object& target) {
        const backend::Backend* selected;
        if (target.is_none()) {
          selected = PassContext::CurrentBackend();
        } else if (nb::isinstance<backend::BackendType>(target)) {
          selected = backend::GetBackendInstance(nb::cast<backend::BackendType>(target));
        } else {
          selected = nb::cast<const backend::Backend*>(target);
        }
        return VerifyBackendCapabilities(program, *selected);
      },
      nb::arg("program"), nb::arg("backend") = nb::none(),
      "Check the original IR against an explicit or configured backend.");
  passes.def(
      "verify_backend_capabilities",
      [](const nb::object& target) {
        const backend::Backend* selected = nullptr;
        if (!target.is_none()) {
          if (nb::isinstance<backend::BackendType>(target)) {
            selected = backend::GetBackendInstance(nb::cast<backend::BackendType>(target));
          } else {
            selected = nb::cast<const backend::Backend*>(target);
          }
        }
        return CreateVerifyBackendCapabilitiesPass(selected);
      },
      nb::arg("backend") = nb::none(),
      "Create a backend-capability verifier pass bound to an explicit backend (or active context if None).");

  passes.def("verify_properties", &pass::VerifyProperties, nb::arg("properties"), nb::arg("program"),
             nb::arg("pass_name"), "Verify properties on a program and throw on errors");

  // Pass class - expose call operators and property accessors
  nb::class_<Pass>(passes, "Pass", "Opaque pass object. Do not instantiate directly - use factory functions.")
      .def("__call__", &Pass::operator(), nb::arg("program"), "Execute pass on program")
      .def("get_name", &Pass::GetName, "Get the name of the pass")
      .def("get_required_properties", &Pass::GetRequiredProperties, "Get required properties")
      .def("get_produced_properties", &Pass::GetProducedProperties, "Get produced properties")
      .def("get_invalidated_properties", &Pass::GetInvalidatedProperties, "Get invalidated properties");

  // PassInstrument base class
  nb::class_<PassInstrument>(passes, "PassInstrument", "Abstract base class for pass instrumentation")
      .def("get_name", &PassInstrument::GetName, "Get the name of this instrument");

  // VerificationInstrument
  nb::class_<VerificationInstrument, PassInstrument>(
      passes, "VerificationInstrument", "Instrument that verifies IR properties before/after passes")
      .def(nb::init<VerificationMode>(), nb::arg("mode"),
           "Create a verification instrument with the given mode");

  // CallbackInstrument
  nb::class_<CallbackInstrument, PassInstrument>(passes, "CallbackInstrument",
                                                 "Instrument that invokes callbacks before/after each pass")
      .def(nb::init<CallbackInstrument::Callback, CallbackInstrument::Callback, std::string>(),
           nb::arg("before_pass") = nullptr, nb::arg("after_pass") = nullptr,
           nb::arg("name") = "CallbackInstrument",
           "Create a callback instrument with optional before/after callbacks");

  // ReportInstrument
  nb::class_<ReportInstrument, PassInstrument>(
      passes, "ReportInstrument", "Instrument that names the directory pipeline artifacts are written to")
      .def(nb::init<std::string>(), nb::arg("output_dir"), "Create a report instrument with output directory")
      .def("get_output_dir", &ReportInstrument::GetOutputDir,
           "Path of the directory that holds report files (used by perf hints to "
           "persist `perf_hints.log` alongside other reports)");

  // DiagnosticInstrument — unified warnings + performance hints (issue #1180)
  nb::class_<DiagnosticInstrument, PassInstrument>(
      passes, "DiagnosticInstrument",
      "Instrument that runs registered diagnostic checks (warnings + performance hints)")
      .def(nb::init<DiagnosticCheckSet>(), nb::arg("checks") = DiagnosticCheckRegistry::GetAllChecks(),
           "Create a diagnostic instrument running the given check set");

  // PassContext
  nb::class_<PassContext>(passes, "PassContext",
                          "Context that holds instruments and pass configuration.\n\n"
                          "When active, Pass.__call__ will run the context's instruments\n"
                          "before/after each pass execution. Also controls automatic\n"
                          "verification and the diagnostic channel (warnings + performance\n"
                          "hints) for PassPipeline.")
      .def(nb::init<std::vector<PassInstrumentPtr>, VerificationLevel, DiagnosticPhase, DiagnosticCheckSet,
                    MemoryPlanner, bool, RuntimeKind, bool, bool, bool, AutoSyncStrategy, bool>(),
           nb::arg("instruments"), nb::arg("verification_level") = VerificationLevel::Basic,
           nb::arg("diagnostic_phase") = DiagnosticPhase::PrePipeline,
           nb::arg("disabled_diagnostics") = DiagnosticCheckSet{DiagnosticCheck::UnusedControlFlowResult},
           nb::arg("memory_planner") = MemoryPlanner::PyPTO,
           nb::arg("enable_pypto_l0c_double_buffer") = false, nb::arg("runtime") = kDefaultRuntimeKind,
           nb::arg("enable_buffer_ir") = true, nb::arg("enable_software_pipeline") = false,
           nb::arg("report_hardware_loops") = false, nb::arg("sync_strategy") = AutoSyncStrategy::Event,
           nb::arg("urma_debug_checks") = GetDefaultUrmaDebugChecks(),
           "Create a PassContext with instruments, verification level, diagnostic phase gate, "
           "optional disabled diagnostic checks, memory planner selection, the stored legacy "
           "L0C double-buffer compatibility flag, the target Simpler runtime ABI, and default-on "
           "whole-kernel Buffer IR selection, software pipeline opt-in, and PTOAS synchronization policy. "
           "urma_debug_checks controls device argument checks for A5 tensor PUT/GET. "
           "Automatic dbC remains disabled "
           "for PyPTO and DSA-RP; "
           "PTOAS retains its existing selection regardless of the flag")
      .def(
          "__enter__",
          [](PassContext& self) -> PassContext& {
            self.EnterContext();
            return self;
          },
          nb::rv_policy::reference_internal)
      .def("__exit__", [](PassContext& self, const nb::args&) { self.ExitContext(); })
      .def("get_verification_level", &PassContext::GetVerificationLevel,
           "Get the verification level for this context")
      .def("get_diagnostic_phase", &PassContext::GetDiagnosticPhase,
           "Get the diagnostic phase gate for this context")
      .def("get_disabled_diagnostics", &PassContext::GetDisabledDiagnostics,
           "Get the diagnostic checks suppressed by this context")
      .def("get_instruments", &PassContext::GetInstruments, "Get the instruments registered on this context")
      .def(
          "get_backend", [](const PassContext& ctx) -> const backend::Backend* { return ctx.GetBackend(); },
          nb::rv_policy::reference,
          "Get the configured backend for operator queries; does not bind a new target")
      .def("try_get_backend", &PassContext::TryGetBackend, nb::rv_policy::reference,
           "Get the configured backend, or None if no target has been selected")
      .def("get_sync_strategy", &PassContext::GetSyncStrategy, "Get the PTOAS synchronization policy")
      .def("get_memory_planner", &PassContext::GetMemoryPlanner,
           "Get the memory planner selection for this context")
      .def("get_enable_pypto_l0c_double_buffer", &PassContext::GetEnablePyptoL0cDoubleBuffer,
           "Return the stored legacy flag; it does not override the planner's automatic dbC policy")
      .def("get_runtime", &PassContext::GetRuntime, "Get the target Simpler runtime ABI for this context")
      .def("get_report_hardware_loops", &PassContext::GetReportHardwareLoops,
           "Whether optional hardware-loop reports are enabled")
      .def("get_hardware_loop_profile", &PassContext::GetHardwareLoopProfile,
           "Current backend profile, or unsupported for backend-independent host codegen")
      .def("get_hardware_loop_reports", &PassContext::GetHardwareLoopReports,
           "Latest transient codegen qualification reports; never final hardware evidence")
      .def("get_enable_buffer_ir", &PassContext::GetEnableBufferIR,
           "Whether supported whole kernels use Buffer IR")
      .def("get_enable_software_pipeline", &PassContext::GetEnableSoftwarePipeline,
           "Get whether eligible pipeline loops use explicit software pipelining")
      .def("get_urma_debug_checks", &PassContext::GetUrmaDebugChecks,
           "Whether to emit A5 tensor URMA argument checks")
      .def_static("current_urma_debug_checks", &PassContext::CurrentUrmaDebugChecks,
                  "Get the active URMA check mode or the compiler build default")
      .def_static("current_backend", &PassContext::CurrentBackend, nb::rv_policy::reference,
                  "Return the backend for the active context or the configured backend")
      .def_static("current", &PassContext::Current, nb::rv_policy::reference,
                  "Get the currently active context, or None if no context is active");

  // PassPipeline class
  nb::class_<PassPipeline>(passes, "PassPipeline", "A pipeline of passes executed in sequence")
      .def(nb::init<>(), "Create an empty pipeline")
      .def("add_pass", &PassPipeline::AddPass, nb::arg("pass_obj"), "Add a pass to the pipeline")
      .def("run", &PassPipeline::Run, nb::arg("program"), "Execute all passes in sequence")
      .def("get_pass_names", &PassPipeline::GetPassNames, "Get names of all passes")
      .def("get_passes", &PassPipeline::GetPasses, "Get copies of all passes in execution order");

  // Factory functions with snake_case names
  passes.def("outline_reg_scopes", &pass::OutlineRegScopes,
             "Outline register scopes into synchronous device helpers before SSA conversion");

  passes.def("outline_simt_scopes", &pass::OutlineSimtScopes,
             "Outline per-thread regions before SSA conversion");

  passes.def("specialize_simt_helpers", &pass::SpecializeSimtHelpers,
             "Specialize SIMT helpers by dimensions and storage ABI");

  passes.def("materialize_simt_outputs", &pass::MaterializeSimtOutputs,
             "Initialize writable SIMT Tile outputs while preserving GM reference semantics");

  passes.def("init_mem_ref", &pass::InitMemRef,
             "Create an init memref pass\n\n"
             "Initializes MemRef for all variables in functions.\n"
             "Sets memory space to UB by default, or DDR for tile.load/tile.store operands.");

  passes.def("materialize_semantic_aliases", &pass::MaterializeSemanticAliases,
             "Create the semantic must-alias materialization pass\n\n"
             "Propagates loop-carried iter_arg/initValue MemRefs down the yield/producer chain so\n"
             "accumulator producers write directly into the carried buffer. Split out of MemoryReuse\n"
             "so it can run without legacy opportunistic reuse (memory_planner=DSA_RP or PTOAS).");

  passes.def("verify_tile_storage", &pass::VerifyTileStorage, nb::arg("allocated") = false,
             "Verify canonical device storage; allocated=True also checks effective address overlap");

  passes.def("memory_reuse", &pass::MemoryReuse,
             "Create a memory reuse pass\n\n"
             "Uses lifetime analysis over the full IR to identify memory reuse opportunities.\n"
             "Variables with non-overlapping lifetimes in the same memory space can share MemRef objects.\n"
             "Handles nested control flow (for-loops, if/else branches) for accurate lifetime tracking.");

  passes.def("allocate_memory_addr", &pass::AllocateMemoryAddr,
             "Create an allocate memory address pass\n\n"
             "Allocates real memory addresses for existing alloc operations.\n"
             "Updates MemRef addresses and alloc statement arguments in place.");

  passes.def("fuse_create_assemble_to_slice", &pass::FuseCreateAssembleToSlice,
             "Fuse tensor.create + tensor.assemble into tensor.slice in Orchestration functions\n\n"
             "When a tensor.create result is assembled into a target exactly once,\n"
             "replaces create with tensor.slice(target, shape, offsets) and removes\n"
             "the assemble, enabling orchestration codegen to emit .view() directly.");

  passes.def("fold_no_op_reshape", &pass::FoldNoOpReshape,
             "Fold no-op tile.reshape assignments into Var-to-Var assignments\n\n"
             "Rewrites `lhs = tile.reshape(rhs, shape)` into `lhs = rhs` when both\n"
             "sides share the same MemRef root and produce identical TileBufSignatures,\n"
             "removing the reshape Call so PTO codegen can stay 1:1.");

  passes.def("normalize_return_order", &pass::NormalizeReturnOrder,
             "Create a return order normalization pass\n\n"
             "Reorders return tuple values in InCore functions so that return[i]\n"
             "corresponds to the i-th Out/InOut parameter in declaration order,\n"
             "and updates TupleGetItemExpr indices at call sites accordingly.");

  // Bind SSAErrorType enum
  nb::enum_<ssa::ErrorType>(passes, "SSAErrorType", "SSA verification error types")
      .value("MULTIPLE_ASSIGNMENT", ssa::ErrorType::MULTIPLE_ASSIGNMENT, "Variable assigned more than once")
      .value("NAME_SHADOWING", ssa::ErrorType::NAME_SHADOWING, "Variable name shadows outer scope variable")
      .value("ITER_ARGS_RETURN_VARS_MISMATCH", ssa::ErrorType::ITER_ARGS_RETURN_VARS_MISMATCH,
             "iter_args count != return_vars count in ForStmt/WhileStmt")
      .value("SCOPE_VIOLATION", ssa::ErrorType::SCOPE_VIOLATION, "Variable used outside its defining scope");

  // Bind TypeCheckErrorType enum
  nb::enum_<typecheck::ErrorType>(passes, "TypeCheckErrorType", "Type checking error types")
      .value("TYPE_KIND_MISMATCH", typecheck::ErrorType::TYPE_KIND_MISMATCH, "Type kind mismatch")
      .value("DTYPE_MISMATCH", typecheck::ErrorType::DTYPE_MISMATCH, "Data type mismatch")
      .value("SHAPE_DIMENSION_MISMATCH", typecheck::ErrorType::SHAPE_DIMENSION_MISMATCH,
             "Shape dimension count mismatch")
      .value("SHAPE_VALUE_MISMATCH", typecheck::ErrorType::SHAPE_VALUE_MISMATCH,
             "Shape dimension value mismatch")
      .value("SIZE_MISMATCH", typecheck::ErrorType::SIZE_MISMATCH, "Vector size mismatch in control flow")
      .value("IF_CONDITION_MUST_BE_SCALAR", typecheck::ErrorType::IF_CONDITION_MUST_BE_SCALAR,
             "IfStmt/WhileStmt condition must be ScalarType")
      .value("FOR_RANGE_MUST_BE_SCALAR", typecheck::ErrorType::FOR_RANGE_MUST_BE_SCALAR,
             "ForStmt range must be ScalarType")
      .value("CONDITION_MUST_BE_BOOL", typecheck::ErrorType::CONDITION_MUST_BE_BOOL,
             "IfStmt/WhileStmt condition dtype must be BOOL")
      .value("TENSOR_PADDING_MISMATCH", typecheck::ErrorType::TENSOR_PADDING_MISMATCH,
             "Tensor pad metadata mismatch")
      .value("DISTRIBUTED_WINDOW_IDENTITY_MISMATCH",
             typecheck::ErrorType::DISTRIBUTED_WINDOW_IDENTITY_MISMATCH,
             "Distributed tensors refer to different window buffers")
      .value("TILE_VIEW_MISMATCH", typecheck::ErrorType::TILE_VIEW_MISMATCH,
             "Effective TileView metadata mismatch")
      .value("BUFFER_DESCRIPTOR_MISMATCH", typecheck::ErrorType::BUFFER_DESCRIPTOR_MISMATCH,
             "Buffer descriptor or multi-buffer slot count mismatch")
      .value("TENSOR_LAYOUT_MISMATCH", typecheck::ErrorType::TENSOR_LAYOUT_MISMATCH,
             "Call argument layout differs from the callee parameter's")
      .value("ASYNC_HANDLE_MISMATCH", typecheck::ErrorType::ASYNC_HANDLE_MISMATCH,
             "A communication event or session has the wrong producer");

  // Bind NestedCallErrorType enum
  nb::enum_<nested_call::ErrorType>(passes, "NestedCallErrorType", "Nested call verification error types")
      .value("CALL_IN_CALL_ARGS", nested_call::ErrorType::CALL_IN_CALL_ARGS,
             "Call expression appears in call arguments")
      .value("CALL_IN_IF_CONDITION", nested_call::ErrorType::CALL_IN_IF_CONDITION,
             "Call expression appears in if condition")
      .value("CALL_IN_FOR_RANGE", nested_call::ErrorType::CALL_IN_FOR_RANGE,
             "Call expression appears in for range (start/stop/step)")
      .value("CALL_IN_BINARY_EXPR", nested_call::ErrorType::CALL_IN_BINARY_EXPR,
             "Call expression appears in binary expression operands")
      .value("CALL_IN_UNARY_EXPR", nested_call::ErrorType::CALL_IN_UNARY_EXPR,
             "Call expression appears in unary expression operand");

  // Bind UseAfterDefErrorType enum
  nb::enum_<use_after_def::ErrorType>(passes, "UseAfterDefErrorType",
                                      "Use-after-def verification error types")
      .value("USE_BEFORE_DEF", use_after_def::ErrorType::USE_BEFORE_DEF,
             "Variable used before any definition in scope");

  passes.def("unroll_loops", &pass::UnrollLoops, "Create a loop unrolling pass");
  passes.def("skew_cross_core_pipeline", &pass::SkewCrossCorePipeline,
             "Skew cross-core (cube/vector) ``pl.pipeline`` loops; runs immediately before\n"
             "lower_pipeline_loops. A single-round-trip producer-role loop runs the producer\n"
             "one iteration ahead (prologue + Sequential steady loop + epilogue); a consumer-role\n"
             "or multi-round-trip loop demotes to a plain Sequential loop (order-preserving).\n"
             "Output is Sequential with no pipeline marker, so lower_pipeline_loops and\n"
             "canonicalize_io_order leave it alone. Non-cross-core loops are untouched.");
  passes.def("lower_pipeline_to_slots", &pass::LowerPipelineToSlots,
             "Lower eligible ``pl.pipeline`` loops through declared MemRef slots;\n"
             "runs immediately before lower_pipeline_loops. With PYPTO memory planning\n"
             "and enable_software_pipeline=True, emits preload / main / drain using\n"
             "existing loops and tile ops, with prefetch distance stage - 1.\n"
             "With PTOAS memory planning, preserves the existing same-iteration slot\n"
             "rotation. Accepted loops become Sequential; declined loops remain intact\n"
             "for lower_pipeline_loops to replicate. The default PYPTO path is unchanged.");
  passes.def("lower_pipeline_loops", &pass::LowerPipelineLoops,
             "Lower ``pl.pipeline(N, stage=F)`` loops at the tile level (triggers on F > 1):\n"
             "replicate the body F times per outer iteration with a bare-SeqStmts remainder\n"
             "(or a cascaded IfStmt dispatch for dynamic bounds) covering N % F when needed.\n"
             "The produced outer loop keeps ``ForKind::Pipeline`` and downgrades\n"
             "``pipeline_stages`` to ``1`` as the post-lowering marker for CanonicalizeIOOrder.\n"
             "Keeping the (kind, attr) pair together preserves PipelineLoopValid and round-trip;\n"
             "re-running the pass sees ``factor == 1`` and skips (idempotent).");
  passes.def("canonicalize_io_order", &pass::CanonicalizeIOOrder,
             "Canonicalize statement order inside SeqStmts that live within a\n"
             "``ForKind::Pipeline`` body using a 4-tier schedule: lift scalar-producing\n"
             "assigns (e.g. address arithmetic) as high as possible, then cluster\n"
             "tile.load near the top, then remaining tile compute, and finally sink\n"
             "tile.store to the bottom — all subject to the SSA dependency graph.\n"
             "Enables symmetric ping-pong buffering by making replicated clones' input\n"
             "and output tiles co-live. On exit the pass demotes the outer pipeline\n"
             "loop's kind from ``ForKind::Pipeline`` to ``ForKind::Sequential`` (and\n"
             "strips any stale ``pipeline_stages`` attr). Non-pipeline loops are left\n"
             "untouched.");
  passes.def("ctrl_flow_transform", &pass::CtrlFlowTransform,
             "Create a control flow structuring pass (eliminate break/continue)");
  passes.def("convert_to_ssa", &pass::ConvertToSSA, "Create an SSA conversion pass");
  passes.def("outline_incore_scopes", &pass::OutlineIncoreScopes,
             "Create a pass that outlines InCore scopes into separate functions");
  passes.def("deduplicate_outlined_kernels", &pass::DeduplicateOutlinedKernels,
             "Reuse closed outlined kernel definitions while preserving all dispatches");

  passes.def("outline_cluster_scopes", &pass::OutlineClusterScopes,
             "Create a pass that outlines Cluster scopes into Group functions "
             "and standalone Spmd scopes into Spmd functions");
  passes.def("outline_hierarchy_scopes", &pass::OutlineHierarchyScopes,
             "Create a pass that outlines Hierarchy scopes into separate level/role functions");
  passes.def("outline_graph_scopes", &pass::OutlineGraphScopes,
             "Create a pass that outlines Graph scopes (pl.graph) into FunctionType::Graph functions");
  passes.def("convert_tensor_to_tile_ops", &pass::ConvertTensorToTileOps,
             "Create a pass that converts tensor ops to tile ops in InCore functions");
  passes.def("optimize_orch_tensors", &pass::OptimizeOrchTensors,
             "Create a pass that optimizes tensor buffer usage in orchestration and InCore functions\n\n"
             "Applies three patterns: iter-arg reuse (merge Out->InOut), assemble parent\n"
             "strides (attach TensorView to Out params), and assemble-loop rewrite\n"
             "(convert tile.assemble loops to tile.store loops).");
  passes.def("block_nz_tensor_views", &pass::BlockNzTensorViews,
             "Create a pass that rewrites logical pl.NZ tensors into pto-isa's blocked NZ form\n\n"
             "An NZ TensorType shape [B, R, C] becomes [B, C/c0, R/16, 16, c0] and [R, C]\n"
             "becomes [1, C/c0, R/16, 16, c0] — the leading slot is always present, so a\n"
             "rank-2 tensor gets a batch extent of 1 rather than a shorter shape. c0 is\n"
             "the element count of a 32-byte C0 line (256 / dtype bits), and every\n"
             "consuming tile.load has its offsets / shapes / valid_shape rewritten into\n"
             "blocked coordinates while its logical 2-D destination TileType is preserved.\n"
             "Must run after ConvertTensorToTileOps and after FlattenTileNdTo2D (it\n"
             "requires TileOps2D: the destination tile must already be 2-D).");
  passes.def("legalize_mx_scale_tensor_views", &pass::LegalizeMxScaleTensorViews,
             "Validate MX scale views and aligned offsets, retaining logical rank-2 coordinates.\n"
             "MX_A_ND preserves compact row bases and valid-row tails; scale groups remain paired.\n"
             "PTOAS owns physical packing; run before MaterializeTensorStrides.");
  passes.def("block_mx_scale_tensor_views", &pass::BlockMxScaleTensorViews,
             "Create a pass that rewrites logical MX scale tensors into A5's packed rank-5 form\n\n"
             "MX_A_ZZ [M, G] and MX_B_NN [G, N] become [1, block/16, group/2, 16, 2].\n"
             "MX_A_ND stays row-major rank 2, allowing compact row bases and valid-row tails.\n"
             "The pass rewrites tile.load windows and ND/MX backing aliases while preserving\n"
             "logical tile result types. Symbolic offsets must be provably aligned and\n"
             "non-negative. Must run after FlattenTileNdTo2D and before\n"
             "MaterializeTensorStrides.");
  passes.def("flatten_tile_nd_to_2d", &pass::FlattenTileNdTo2D,
             "Create a pass that flattens ND tile ops to 2D in InCore functions\n\n"
             "Merges all dimensions except the last into a single dimension.\n"
             "E.g., tile [A, B, C] becomes [A*B, C]. Only converts 3D+ tiles.");
  passes.def("legalize_tile_cast", &pass::LegalizeTileCast,
             "Expand hardware-unsupported tile.cast pairs into native cast chains\n\n"
             "Rewrites each non-native tile.cast into the shortest sequence of\n"
             "pto.tcvt-supported casts for the active backend (A5 / A2A3).\n"
             "Prefer same byte-width→float then adjust width (e.g. A5 INT32→FP16\n"
             "becomes INT32→FP32→FP16). Already-native casts are left untouched.");
  passes.def("auto_tile_matmul_l0", &pass::AutoTileMatmulL0,
             "Create a pass that auto-tiles static 2D tile.matmul family calls for L0\n\n"
             "The active backend's roofline chooser selects (m,n,k,stationarity,dbC). K-split\n"
             "reductions use a 2-stage pipelined loop and peel a supported non-divisor aligned\n"
             "tail. Plain tile.matmul may also use an M/N grid with direct-GM placement or an\n"
             "on-chip Mat scratch for chained matmul consumers; compatible f32->bf16/f16 rint\n"
             "casts fold into the FIXPIPE writeback. Full-K grids support output-, A-, and\n"
             "B-stationary schedules. Automatic dbC is excluded before selection for PyPTO and DSA-RP;\n"
             "PTOAS retains its existing selection, independently of the legacy opt-in flag.\n"
             "Existing L0 pipelines are not automatically\n"
             "marked for accumulator double buffering; explicit buffering attributes are preserved.\n"
             "Mat-resident tile.matmul_bias is supported with accumulator-typed bias, bias-once K\n"
             "reduction, and bias-capacity-bounded N-window reloads followed by Mat-to-Bias moves. Other\n"
             "already-L0-sized and unsupported regimes are left untouched;\n"
             "useful deferred cases emit PerfHint diagnostics.");
  passes.def("canonicalize_tile_slice", &pass::CanonicalizeTileSlice,
             "Create a pass that lowers Mat-resident tile.slice into tile.extract\n\n"
             "A tile.slice whose result tile is Mem.Mat (e.g. a batch-page slice emitted by\n"
             "FlattenTileNdTo2D when unrolling tile.batch_matmul) has no standalone hardware\n"
             "lowering. This pass folds each such slice's offset into its consumer: a\n"
             "tile.extract absorbs the offset and reads the slice's source directly, and a\n"
             "tile.matmul operand is replaced by a tile.extract(target_memory=Left|Right).\n"
             "The dead tile.slice is then dropped, unifying Mat->Left/Right on pto.textract.");
  passes.def("infer_tile_memory_space", &pass::InferTileMemorySpace,
             "Create a pass that infers memory_space for TileType variables in InCore functions");
  passes.def("insert_mx_scale_addr", &pass::InsertMxScaleAddr,
             "Create a pass that inserts tile.tget_scale_addr before MX matmul consumers\n\n"
             "Requires InferTileMemorySpace first so Left/LeftScale and Right/RightScale\n"
             "pairs are resolved. Rewrites InCore/AIC/AIV functions; each matmul_mx family\n"
             "call consumes the bound scale SSA. Bindings are never reused across MX\n"
             "consumers because tget_scale_addr mutates a shared physical scale buffer\n"
             "whose aliases are not represented by SSA identity.");
  passes.def("materialize_tensor_strides", &pass::MaterializeTensorStrides,
             "Create the MaterializeTensorStrides pass (RFC #1300 §2.4).\n\n"
             "Walks every TensorType reachable from the program and rewrites any\n"
             "(view.has_value() && view.stride.empty()) slot to its packed canonical\n"
             "stride per BuildLogicalStridesFromLayout. Bare TensorTypes are left\n"
             "untouched. Idempotent. Produces TensorViewCanonical so the registry\n"
             "auto-verifies after the pass runs.");
  passes.def("resolve_backend_op_layouts", &pass::ResolveBackendOpLayouts,
             "Create a pass that repairs backend-required layouts for constrained elementwise tile ops\n\n"
             "Repairs `[N,1]` col-major vector inputs at constrained use-sites by reshaping them\n"
             "into `[1,N]` row-major views before the consumer and reshaping the output back when needed.");
  passes.def("expand_mixed_kernel", &pass::ExpandMixedKernel,
             "Create a pass that expands mixed InCore functions into AIC + AIV + Group");
  passes.def("lower_auto_vector_split", &pass::LowerAutoVectorSplit,
             "Preserve explicit AIV regions and localize boundary valid extents. "
             "Reject mixed function-level AUTO splitting; keep authored shapes and offsets.");
  passes.def("inject_gm_pipe_buffer", &pass::InjectGMPipeBuffer,
             "Inject per-call GM workspace for cross-core pipes. "
             "Orchestration callers allocate the scratch tensor and forward it to the kernel.");
  passes.def("split_vector_kernel", &pass::SplitVectorKernel,
             "Create a pass that splits vector kernels based on SplitMode "
             "(adjusts tpush/tpop split, halves tpop shapes, adjusts store offsets)");
  passes.def(
      "simplify", &pass::Simplify,
      "Create a pass that simplifies expressions and statements using algebraic rules and bound analysis");
  passes.def("lower_composite_ops", &pass::LowerCompositeOps,
             "Decompose composite tile/distributed ops into primitives via the "
             "composite-lowering registry. Today lowers tile.sin/tile.cos, packed "
             "tile.tquant_mx, and explicit-signal InCore pld.tensor.allreduce; host "
             "allreduce is skipped for LowerHostTensorCollectives. FP32-only for trig. Idempotent.");
  passes.def("flatten_call_expr", &pass::FlattenCallExpr,
             "Create a pass that flattens nested call expressions");
  passes.def("lower_graph_for_runtime", &pass::LowerGraphForRuntime,
             "Lower Graph functions and scopes for TMR before outlining and inlining. No-op on HBG.");
  passes.def("inline_functions", &pass::InlineFunctions,
             "Create a pass that eliminates FunctionType::Inline functions by splicing\n"
             "their bodies at every call site.\n"
             "Detects cycles in the Inline → Inline call graph and raises ValueError.\n"
             "Supports multi-return inline (emits MakeTuple at call site) and nested\n"
             "Inline-calls-Inline (iterates to fixpoint).");
  passes.def("synthesize_allreduce_signals", &pass::SynthesizeAllReduceSignals,
             "Synthesize private signal windows for host-level pld.tensor.allreduce calls that omit "
             "the signal argument. Existing explicit-signal calls are preserved.");
  passes.def("materialize_comm_domain_scopes", &pass::MaterializeCommDomainScopes,
             "Trace pld.tensor.alloc_window_buffer → pld.tensor.window → dispatch(device=r) "
             "chains in each\n"
             "host_orch function, materialise WindowBuffer instances back-referenced from\n"
             "DistributedTensorType.window_buffer_ on view Vars, and wrap the host_orch\n"
             "body in nested CommDomainScopeStmts (one per inferred comm domain). Runs\n"
             "after signal synthesis and before MaterializeAsyncSessions and InitMemRef.");
  passes.def("materialize_async_sessions", &pass::MaterializeAsyncSessions,
             "Reuse dominating URMA sessions and bind waits to their submitting sessions.\n\n"
             "L3 reuse is keyed by workspace group and epoch. Distinct windows in a proven\n"
             "group can share a visible make_session result on the same AIV. Without HOST\n"
             "bindings, reuse requires the same originating window. Configured URMA\n"
             "sessions share a queue with a warning and keep their own policies. RDMA sessions\n"
             "stay separate and bind explicit or compiler-allocated Vec scratch. Tile PUTs\n"
             "and GETs reference the scratch of their physical RDMA or URMA session.\n\n"
             "Branches and loops may reuse outer sessions. Sessions created inside stay\n"
             "local. ScopeStmt and SimtScopeStmt boundaries block reuse in both directions.\n"
             "The pass never hoists a constructor. It stamps each submission's completion\n"
             "mode and supplies the submitting session to event-only waits. Runs after\n"
             "MaterializeCommDomainScopes and before InitMemRef.");
  passes.def("lower_host_tensor_collectives", &pass::LowerHostTensorCollectives,
             "Lower each HOST collective to one HOST SPMD group with a template-backed CHIP entry.");
  passes.def("legalize_spmd_launches", &pass::LegalizeSpmdLaunches,
             "Guard SPMD launches unless arith proves core_num positive.\n"
             "Potentially empty launches require caller-provided output tensors.");

  passes.def("lower_l2_tensor_collectives", &pass::LowerL2TensorCollectives,
             "Lower managed pld.tensor.* collectives written in a CHIP/L2 orchestration body\n"
             "into one local builtin AIV task (no per-device fan-out, no nested L2 dispatch).\n"
             "Mesh and ring allreduce require an explicit INT32 signal and take a positive\n"
             "constant or runtime Scalar[INT16] width. The kernel checks the bound domain.\n"
             "Ring supports FP32 Sum only.\n"
             "Fixed-size pld.tensor.all_to_all uses one AIV block for FP32 payloads.\n"
             "Runs before DeriveCallDirections so the emitted call gets its\n"
             "argument directions and TensorMap task edges derived like any kernel call.");
  passes.def("materialize_dist_tensor_ctx", &pass::MaterializeDistTensorCtx,
             "Materialize CommCtx parameters and arguments for DistributedTensor function parameters.");
  passes.def("legalize_graph_boundary", &pass::LegalizeGraphBoundary,
             "Hoist derived boundary scalars out of Graph functions and reject graphs the "
             "host_build_graph runtime could not record");
  passes.def("materialize_valid_shape_symbols", &pass::MaterializeValidShapeSymbols,
             "Materialize a Scalar[INDEX] parameter per unbindable device-kernel valid_shape symbol.\n\n"
             "A pl.dynamic() symbol named only in a parameter's pl.TensorView(valid_shape=...) is\n"
             "neither a physical tensor dimension nor a scalar parameter, so a precompiled kernel\n"
             "never receives it. Adds the symbol as a leading Scalar[INDEX] parameter and passes\n"
             "the caller's actual extent at every call/submit site.");
  passes.def("select_buffer_ir_functions", &pass::SelectBufferIRFunctions,
             "Select whole kernels for Buffer IR before storage legalization.");
  passes.def("lower_tile_to_buffer", &pass::LowerTileToBuffer,
             "Replace planned device Tile storage with explicit Buffer IR.\n\n"
             "Runs last, after storage legalization, address placement and signature materialization.\n"
             "The initial recipe covers dense static rank-2 Vec FP32 allocations, GM transfers,\n"
             "add/mul and copies in straight-line kernels, branches and loops. Unsupported recipes fail "
             "explicitly.\n"
             "Verifies storage closure even when automatic verification is disabled, and verifies\n"
             "BufferIR after conversion.");
  passes.def("stamp_tfree_split", &pass::StampTfreeSplit,
             "Copy each cross-core tpop's split/pipe-id onto its matching tfree op so codegen\n"
             "reads them from the op directly. Covers mixed-kernel and explicit AIC/AIV tfrees.");
  passes.def("materialize_runtime_scopes", &pass::MaterializeRuntimeScopes,
             "Materialize implicit orchestration scopes as explicit RuntimeScopeStmt nodes.\n\n"
             "For every Orchestration function, inserts AUTO RuntimeScopeStmt (manual_=false)\n"
             "wrapping the function body and each ForStmt / IfStmt branch body (suppressed\n"
             "inside a manual scope). Codegen then emits SIMPLER_SCOPE only from RuntimeScopeStmt\n"
             "nodes, 1:1 with the IR. Runs last in the pipeline, after the final Simplify.");
  passes.def("classify_iter_arg_carry", &pass::ClassifyIterArgCarry,
             "Classify ForStmt iter_arg carries and size TaskId array carries.\n\n"
             "For every Orchestration function, stamps attrs['iter_arg_rebind_<i>'] (bool, every\n"
             "slot) and attrs['iter_arg_array_size_<i>'] (int, positive extents only) onto each\n"
             "ForStmt, so orchestration codegen reads the carry lowering instead of re-deriving\n"
             "it from an alias fixpoint. Runs last, after materialize_runtime_scopes.");
  passes.def("insert_comm_fence", &pass::InsertCommFence,
             "Publish window writes with a GM fence and any required cache maintenance.\n"
             "Release pending GM writes before syncall. A5 HOST_BUILD_GRAPH entry, signal waits,\n"
             "GET completions and syncall share one whole-GM invalidate before the next\n"
             "potentially cached payload access. DMA-only paths need no consumer invalidate.\n"
             "Idempotent. Runs after statement reordering.");
  passes.def("normalize_stmt_structure", &pass::NormalizeStmtStructure,
             "Create a pass that normalizes statement structure");
  passes.def("derive_call_directions", &pass::DeriveCallDirections,
             "Derive Call attrs['arg_directions'].\n\n"
             "Writes per-argument runtime ArgDirection (Input / Output / InOut /\n"
             "OutputExisting / Scalar) onto every non-builtin Call. Locally allocated\n"
             "Out arguments are promoted to InOut to model WAW dependencies.\n\n"
             "Manual-scope dependency edges (Call.attrs['manual_dep_edges']) are\n"
             "written directly by the parser from a pl.submit(...) deps= kwarg — this\n"
             "pass does not synthesise or lower them.\n\n"
             "Post-condition: ``IRProperty::CallDirectionsResolved``. The integrity of\n"
             "the produced ``Call.attrs['arg_directions']`` is verified automatically by the\n"
             "``CallDirectionsResolved`` PropertyVerifier (no separate verify pass).");
  passes.def(
      "auto_derive_task_dependencies", &pass::AutoDeriveTaskDependencies,
      nb::arg("analyze_auto_scopes") = false,
      "Derive compiler-owned runtime-scope task dependency edges.\n\n"
      "Runs after derive_call_directions and writes "
      "Call.attrs['compiler_manual_dep_edges'] inside analyzed AUTO runtime scopes. "
      "User-written manual scopes are skipped: they do not get compiler deps or "
      "automatic NoDep/OutputExisting direction rewrites. "
      "Pass analyze_auto_scopes=True to analyze AUTO scopes without changing their runtime scope mode. "
      "Unanalyzable hazards keep AUTO tracking with partial compiler deps stripped. "
      "User-provided Call.attrs['manual_dep_edges'] remain separate; orchestration "
      "codegen merges both attrs before emitting Arg::set_dependencies.");
  passes.def("expand_manual_phase_fence", &pass::ExpandManualPhaseFence,
             "Insert dependency-only dummy TaskId barriers for profitable manual_scope "
             "Array[TASK_ID] phase-fence fanout and rewrite covered consumers to depend "
             "on the barrier TaskId.");
  // Bind DiagnosticSeverity enum
  nb::enum_<DiagnosticSeverity>(passes, "DiagnosticSeverity", "Severity level for diagnostics")
      .value("Error", DiagnosticSeverity::Error, "Error that must be fixed")
      .value("Warning", DiagnosticSeverity::Warning, "Warning that should be reviewed")
      .value("PerfHint", DiagnosticSeverity::PerfHint,
             "Advisory performance hint (best-effort, not 100% accurate)");

  // Bind Diagnostic structure
  nb::class_<Diagnostic>(passes, "Diagnostic", "Single diagnostic message from verification")
      .def_ro("severity", &Diagnostic::severity, "Severity level (Error, Warning, or PerfHint)")
      .def_ro("rule_name", &Diagnostic::rule_name, "Name of the verification rule")
      .def_ro("error_code", &Diagnostic::error_code, "Specific error code")
      .def_ro("hint_code", &Diagnostic::hint_code,
              "Stable hint code for PerfHint diagnostics (e.g. \"PH001\"); empty otherwise")
      .def_ro("message", &Diagnostic::message, "Human-readable error message")
      .def_ro("span", &Diagnostic::span, "Source location of the issue");

  // Bind PropertyVerifierRegistry
  nb::class_<PropertyVerifierRegistry>(passes, "PropertyVerifierRegistry",
                                       "Registry of property verifiers for IR verification")
      .def_static(
          "verify",
          [](const IRPropertySet& props, const ProgramPtr& program) {
            return PropertyVerifierRegistry::GetInstance().VerifyProperties(props, program);
          },
          nb::arg("properties"), nb::arg("program"), "Verify properties and collect diagnostics")
      .def_static(
          "verify_or_throw",
          [](const IRPropertySet& props, const ProgramPtr& program) {
            PropertyVerifierRegistry::GetInstance().VerifyOrThrow(props, program);
          },
          nb::arg("properties"), nb::arg("program"), "Verify properties and throw on errors")
      .def_static("generate_report", &PropertyVerifierRegistry::GenerateReport, nb::arg("diagnostics"),
                  "Generate formatted report");

  passes.def("get_default_verify_properties", &GetDefaultVerifyProperties,
             "Get default property set for explicit verification");
  passes.def("get_structural_properties", &GetStructuralProperties, "Get structural invariant properties");

  // Direct entry point for the TensorViewCanonical verifier (RFC #1300 P2).
  // Lets tests / debugging tools toggle strict (post-MaterializeTensorStrides)
  // mode without depending on the registry's default weak-mode wiring.
  passes.def(
      "verify_tensor_view_canonical",
      [](const ProgramPtr& program, bool require_materialized) {
        std::vector<Diagnostic> diagnostics;
        auto verifier = CreateTensorViewCanonicalPropertyVerifier(require_materialized);
        verifier->Verify(program, diagnostics);
        return diagnostics;
      },
      nb::arg("program"), nb::arg("require_materialized") = false,
      "Run the TensorViewCanonical verifier directly. require_materialized=False (default) "
      "is the weak mode (empty stride accepted as implicitly packed canonical); "
      "require_materialized=True is the strict codegen-entry contract.");

  // Bind RunVerifier factory function
  passes.def(
      "run_verifier",
      [](const IRPropertySet* properties) {
        return pass::RunVerifier(properties ? *properties : GetDefaultVerifyProperties());
      },
      nb::arg("properties").none() = nb::none(),
      "Create a verifier pass. Defaults to get_default_verify_properties() if None.");

  // PassProperties struct for Python-defined passes
  nb::class_<PassProperties>(passes, "PassProperties", "Property declarations for a pass")
      .def(nb::init<>(), "Create empty pass properties")
      .def(nb::init<IRPropertySet, IRPropertySet, IRPropertySet>(), nb::arg("required"), nb::arg("produced"),
           nb::arg("invalidated"), "Create pass properties with required/produced/invalidated sets")
      .def_rw("required", &PassProperties::required, "Required properties")
      .def_rw("produced", &PassProperties::produced, "Produced properties")
      .def_rw("invalidated", &PassProperties::invalidated, "Invalidated properties");

  // Pass factory functions for Python-defined transforms
  passes.def("create_function_pass", &pass::CreateFunctionPass, nb::arg("transform"), nb::arg("name") = "",
             nb::arg("properties") = PassProperties{},
             "Create a pass from a Python function-level transform.\n\n"
             "The transform receives a Function and returns a (possibly new) Function.\n"
             "The pass applies this transform to each function in the program.");

  passes.def("create_program_pass", &pass::CreateProgramPass, nb::arg("transform"), nb::arg("name") = "",
             nb::arg("properties") = PassProperties{},
             "Create a pass from a Python program-level transform.\n\n"
             "The transform receives a Program and returns a (possibly new) Program.");

  // Statement dependency analysis submodule (RFC #1026 Phase 1 — issue #1027).
  nb::module_ dep_analysis = passes.def_submodule(
      "stmt_dependency_analysis", "Statement dependency analysis and InOut-use discipline check");

  nb::class_<stmt_dep::StmtDependencyGraph>(dep_analysis, "StmtDependencyGraph",
                                            "Dataflow dependency graph over a region's top-level statements")
      .def_ro("stmts", &stmt_dep::StmtDependencyGraph::stmts, "Top-level stmts of the region in order")
      .def(
          "get_predecessors",
          [](const stmt_dep::StmtDependencyGraph& self, const StmtPtr& stmt) {
            std::vector<StmtPtr> result;
            if (!stmt) return result;
            auto it = self.predecessors.find(stmt.get());
            if (it == self.predecessors.end()) return result;
            // Preserve region order for determinism.
            for (const auto& s : self.stmts) {
              if (it->second.count(s.get())) result.push_back(s);
            }
            return result;
          },
          nb::arg("stmt"), "Return the predecessor stmts of the given stmt in region order");

  dep_analysis.def(
      "build_stmt_dependency_graph",
      [](const StmtPtr& region, const ProgramPtr& program) {
        // Python callers always get the checked graph. Only the
        // internal reorder driver has already checked discipline.
        return stmt_dep::BuildStmtDependencyGraph(region, program);
      },
      nb::arg("region"), nb::arg("program").none() = nb::none(),
      "Build a dataflow dependency graph over a region's top-level stmts. "
      "When `program` is provided, the InOut-use discipline is checked first "
      "and any violation raises pypto.Error (VerificationError).");

  dep_analysis.def("check_inout_use_discipline", &stmt_dep::CheckInOutUseDiscipline, nb::arg("region"),
                   nb::arg("program"),
                   "Enforce the InOut-use discipline; raises pypto.Error (VerificationError) "
                   "on any violation so compilation halts rather than proceeding with unsound IR.");

  // L0 tile-size chooser submodule (roofline cost model; consumed by the
  // AutoTileMatmulL0 pass and exposed for testing / inspection).
  nb::module_ l0_tile =
      passes.def_submodule("l0_tile_chooser",
                           "Chooser for the L0 matmul design point (m, n, k, stationarity, dbA/dbB/dbC) "
                           "by roofline cost model: min wall over the legal aligned tile grid");

  nb::enum_<utils::Stationarity>(l0_tile, "Stationarity",
                                 "Which GEMM operand is pinned across the L0 tiling loops")
      .value("OutputStationary", utils::Stationarity::kOutputStationary)
      .value("AStationary", utils::Stationarity::kAStationary)
      .value("BStationary", utils::Stationarity::kBStationary);

  nb::class_<utils::L0TileConfig> tile_config(
      l0_tile, "L0TileConfig",
      "Inputs to ChooseL0Tile: problem dims + hardware + schedule knobs. max_n caps the logical chosen "
      "tile-N extent (not the problem N); max_n_pipelined may tighten that bound when N moves through "
      "a full-K output pipeline, and max_n_nested_pipelined handles two nested pipeline levels. Zero "
      "means unbounded.");
  tile_config.def(nb::init<>())
      .def_rw("M", &utils::L0TileConfig::M)
      .def_rw("N", &utils::L0TileConfig::N)
      .def_rw("K", &utils::L0TileConfig::K)
      .def_rw("reduction_iterations", &utils::L0TileConfig::reduction_iterations)
      .def_rw("reduction_pipeline_stages", &utils::L0TileConfig::reduction_pipeline_stages)
      .def_rw("independent_output_tiles", &utils::L0TileConfig::independent_output_tiles)
      .def_rw("l0a_bytes", &utils::L0TileConfig::l0a_bytes)
      .def_rw("l0b_bytes", &utils::L0TileConfig::l0b_bytes)
      .def_rw("l0c_bytes", &utils::L0TileConfig::l0c_bytes)
      .def_rw("bytes_a", &utils::L0TileConfig::bytes_a)
      .def_rw("bytes_b", &utils::L0TileConfig::bytes_b)
      .def_rw("bytes_c", &utils::L0TileConfig::bytes_c)
      .def_rw("min_m", &utils::L0TileConfig::min_m)
      .def_rw("min_n", &utils::L0TileConfig::min_n)
      .def_rw("min_k", &utils::L0TileConfig::min_k)
      .def_rw("align_m", &utils::L0TileConfig::align_m)
      .def_rw("align_n", &utils::L0TileConfig::align_n)
      .def_rw("align_k", &utils::L0TileConfig::align_k)
      .def_rw("n_origin_alignment", &utils::L0TileConfig::n_origin_alignment)
      .def_rw("l0c_align_m", &utils::L0TileConfig::l0c_align_m)
      .def_rw("box_align_m", &utils::L0TileConfig::box_align_m)
      .def_rw("box_align_n", &utils::L0TileConfig::box_align_n)
      .def_rw("max_n", &utils::L0TileConfig::max_n)
      .def_rw("max_n_pipelined", &utils::L0TileConfig::max_n_pipelined)
      .def_rw("max_n_nested_pipelined", &utils::L0TileConfig::max_n_nested_pipelined)
      .def_rw("allow_a_stationary", &utils::L0TileConfig::allow_a_stationary)
      .def_rw("allow_b_stationary", &utils::L0TileConfig::allow_b_stationary)
      .def_rw("allow_double_buffer_c", &utils::L0TileConfig::allow_double_buffer_c)
      .def_rw("c_read", &utils::L0TileConfig::c_read)
      .def_rw("price_direct_store_edges", &utils::L0TileConfig::price_direct_store_edges)
      .def_rw("allow_padding", &utils::L0TileConfig::allow_padding)
      .def_rw("allow_k_boundary", &utils::L0TileConfig::allow_k_boundary);

  BindCost(tile_config, "bw_a", &backend::AscendL0CostModel::bw_l0a);
  BindCost(tile_config, "bw_b", &backend::AscendL0CostModel::bw_l0b);
  BindCost(tile_config, "bw_drain", &backend::AscendL0CostModel::bw_drain);
  BindCost(tile_config, "drain_fixed_cycles", &backend::AscendL0CostModel::drain_fixed_cycles);
  BindCost(tile_config, "drain_row_cycles", &backend::AscendL0CostModel::drain_row_cycles);
  BindCost(tile_config, "drain_penalty_cycles", &backend::AscendL0CostModel::drain_penalty_cycles);
  BindCost(tile_config, "drain_c0_bytes", &backend::AscendL0CostModel::drain_c0_bytes);
  BindCost(tile_config, "mad_head", &backend::AscendL0CostModel::mad_head_cycles);
  BindCost(tile_config, "mad_k_fractal_bytes", &backend::AscendL0CostModel::mad_k_fractal_bytes);
  BindCost(tile_config, "mad_fp32_passes", &backend::AscendL0CostModel::mad_fp32_passes);

  nb::class_<utils::L0TileResult>(l0_tile, "L0TileResult",
                                  "Output of ChooseL0Tile: the chosen (m, n, k) plus diagnostics")
      .def_ro("m", &utils::L0TileResult::m)
      .def_ro("n", &utils::L0TileResult::n)
      .def_ro("k", &utils::L0TileResult::k)
      .def_ro("estimated_traffic_bytes", &utils::L0TileResult::estimated_traffic_bytes)
      .def_ro("estimated_cost_cycles", &utils::L0TileResult::estimated_cost_cycles)
      .def_ro("padded_compute_volume", &utils::L0TileResult::padded_compute_volume)
      .def_ro("stationarity", &utils::L0TileResult::stationarity)
      .def_ro("os_holds_a", &utils::L0TileResult::os_holds_a)
      .def_ro("double_buffer_c", &utils::L0TileResult::double_buffer_c)
      .def_ro("perf_hint", &utils::L0TileResult::perf_hint);

  l0_tile.def("choose_l0_tile", &utils::ChooseL0Tile, nb::arg("config"),
              "Pick the minimum-cost L0 tile shape (m, n, k) under the roofline cost model.");
}

}  // namespace python
}  // namespace pypto
