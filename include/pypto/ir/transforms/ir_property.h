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

#ifndef PYPTO_IR_TRANSFORMS_IR_PROPERTY_H_
#define PYPTO_IR_TRANSFORMS_IR_PROPERTY_H_

#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace pypto {
namespace ir {

/**
 * @brief Enumeration of verifiable IR properties
 *
 * Each value represents a property that the IR may or may not satisfy.
 * Passes can declare which properties they require, produce, and invalidate.
 * Not all passes produce properties — performance optimization passes
 * like MemoryReuse only have requirements but don't produce new
 * verifiable properties. This is by design.
 */
enum class IRProperty : uint64_t {
  SSAForm = 0,              ///< IR is in SSA form
  TypeChecked,              ///< IR has passed type checking
  NoNestedCalls,            ///< No nested call expressions
  NormalizedStmtStructure,  ///< Statement structure normalized
  NoRedundantBlocks,        ///< No single-child or nested SeqStmts
  SplitIncoreOrch,          ///< InCore scopes outlined into separate functions
  HasMemRefs,               ///< MemRef objects initialized on variables
  IncoreTileOps,            ///< InCore functions use tile ops (tile types, load/store)
  AllocatedMemoryAddr,      ///< All MemRefs have valid addresses within buffer limits
  MixedKernelExpanded,      ///< Mixed InCore functions split into AIC+AIV
  ClusterOutlined,          ///< Cluster scopes outlined into Group functions
  TileOps2D,                ///< All tile ops in InCore functions use ≤2D tiles
  TileMemoryInferred,       ///< TileType memory_space_ populated in InCore functions
  BreakContinueValid,       ///< Break/continue only in sequential/while loops
  UseAfterDef,              ///< All variable uses are dominated by a definition
  HierarchyOutlined,        ///< Hierarchy scopes outlined into level/role functions
  GraphOutlined,            ///< Graph scopes outlined into FunctionType::Graph functions
  StructuredCtrlFlow,       ///< No BreakStmt/ContinueStmt — only structured control flow
  VectorKernelSplit,        ///< AIV functions with split mode have tpop shapes and store offsets adjusted
  OutParamNotShadowed,      ///< Out/InOut params are not reassigned with tensor-creating ops
  NoNestedInCore,           ///< No nested InCore scopes (ScopeStmt inside ScopeStmt)
  InOutUseValid,            ///< No reads of InOut/Out-passed variables after the call (RFC #1026)
  PipelineLoopValid,        ///< Bidirectional invariant: ForStmt.kind_ == Pipeline ⇔ has pipeline_stages attr
  PipelineResolved,         ///< No ForKind::Pipeline survives; produced by CanonicalizeIOOrder
  CallDirectionsResolved,   ///< Every non-builtin Call has explicit attrs['arg_directions']
  TileTypeCoherence,        ///< Every TileType has canonical tile_view (implicit views stored as nullopt)
  InlineFunctionsEliminated,        ///< No FunctionType::Inline functions or Calls to them remain
  OrchestrationReferencesResolved,  ///< Every non-builtin Call in an Orchestration function targets a
                                    ///< Function that exists in the Program
  TensorViewCanonical,              ///< TensorView canonicality verified (weak: stride.empty() ok; strict:
                                    ///< requires materialization, RFC #1300 §2.2)
  ArrayNotEscaped,                  ///< ArrayType never appears as a function parameter or return type
  CommDomainScopesMaterialized,     ///< Host_orch bodies are wrapped in CommDomainScopeStmts (one per
                                    ///< inferred comm domain), pld.tensor.window result types carry
                                    ///< DistributedTensorType.window_buffer_ back-references, and every
                                    ///< window-bearing view fits its slot's logical byte size
  DistTensorCtxMaterialized,        ///< No pld.system.get_comm_ctx survives outside host orchestration;
                                    ///< every chip-orchestration / device communication context is an
                                    ///< explicit CommCtxType SSA value traceable to a parameter
  RuntimeScopesMaterialized,        ///< Orchestration functions carry explicit RuntimeScopeStmt nodes for the
                                    ///< function body and for/if bodies; codegen no longer emits implicit
                                    ///< SIMPLER_SCOPE() wrappers
  AssignTypeSymmetry,               ///< Every AssignStmt has structural_equal(var->GetType(),
                                    ///< value->GetType()) — covers dtype, shape, tile_view/tensor_view, and
                                    ///< TileType memory_space (memref excluded as an allocation detail;
                                    ///< memory_space exists only on TileType, not TensorType)
  ManualDepsOnSubmitOnly,           ///< No plain cross-function Call (GlobalVar callee) carries
                                    ///< attrs["manual_dep_edges"] — manual dependency edges live in the
                                    ///< typed Submit::deps_ field. Op calls (system.task_dummy) are exempt
  ReturnParamsExplicit,             ///< Tensor param-writeback returns reference function params
                                    ///< in InCore/Group/Spmd/Graph/Orchestration by pointer identity,
                                    ///< so the return->param map is a lookup (#1702, #2601)
  UnrollResolved,                   ///< No ForKind::Unroll survives; produced by UnrollLoops
  AivSplitValid,                    ///< SplitAivScopeStmt regions are structurally valid: no cube compute
                                    ///< or split-axis reduce inside a region, boundary ops only inside one
  HardSyncallOccupancyValid,        ///< Every hard (FFTS) system.syncall is launched at full occupancy
                                    ///< with all required participants: the enclosing pl.spmd fills all
                                    ///< physical cores of the barrier's core_type (standalone single-AIV
                                    ///< = 1 block/AIV; standalone dual-AIV / AIC / mixed Group = 1
                                    ///< block/cluster) with sync_start=True, and mixed Groups with hard
                                    ///< MIX/AIV barriers dispatch both AIV lanes. A partial/over launch
                                    ///< or missing participant deadlocks on device (507018) — use
                                    ///< mode="soft" for partial occupancy. Verified after
                                    ///< SplitVectorKernel (FunctionType and dual_aiv_dispatch finalized).
  IterArgCarryClassified,           ///< Every ForStmt with iter_args in an Orchestration function carries an
                                    ///< ``iter_arg_rebind_<i>`` attr per slot (plus
                                    ///< ``iter_arg_array_size_<i>`` for TaskId array carries), so
                                    ///< orchestration codegen reads the carry lowering instead of
                                    ///< re-deriving it
  AccToGmStoreValid,                ///< Every tile.store whose source tile is Acc-resident targets a GM
                                    ///< tensor whose dtype the backend's fix-pipe can narrow into
                                    ///< (Backend::CheckOpSupport). A store carrying a
                                    ///< FIXPIPE epilogue is judged by the scale-bearing table instead
                                    ///< (Backend::CheckOpSupport), which reaches
                                    ///< destinations the unscaled one excludes; an epilogue on a
                                    ///< non-Acc source is rejected outright. Verifiable only once
                                    ///< InferTileMemorySpace has resolved memory spaces -- the same DSL
                                    ///< program is legal when its result routes through Vec instead
  FixpipeEpilogueValid,             ///< Every tile.assemble carrying a FIXPIPE epilogue (``pre_quant`` /
                                    ///< ``pre_relu``) is an Acc->Mat writeback the fix-pipe can perform.
                                    ///< ``pre_relu`` alone rides the unscaled narrowing and is allowed;
                                    ///< ``pre_quant`` is accepted only for backend-supported dtype
                                    ///< pairs (currently INT32 Acc -> FP16 Mat on A2/A3 and A5).
                                    ///< The Acc->GM half of the same contract, which does carry a scale,
                                    ///< lives in AccToGmStoreValid. Verifiable only once
                                    ///< InferTileMemorySpace has resolved memory spaces, and an error
                                    ///< rather than a hint because an unsupported pair is answered by
                                    ///< dropping the scale, not by failing
  AtomicAddDtypeValid,              ///< Every atomic-add write into GM (tile.store / tensor.assemble /
                                    ///< pld.tensor.put / pld.tile.put / pld.tensor.remote_store /
                                    ///< pld.tile.remote_store) targets a destination dtype the backend's
                                    ///< store pipe can combine (Backend::CheckOpSupport).
                                    ///< Decidable on the user's own IR, so it is a structural property
                                    ///< verified at pipeline input
  AccCompactValid,                  ///< Every tile.matmul_acc / tile.matmul_mx_acc whose lhs valid rows
                                    ///< make mad's pitch differ from the accumulator's physical row
                                    ///< count accumulates into a CompactMode::normal buffer, and no tile
                                    ///< outside the fractal spaces (Left/Right/Acc) carries a compact
                                    ///< mode at all. `mad` lays L0C out at ceil(validRow/16)*16 taken
                                    ///< from the L0A operand, and only a compact tile makes a reader
                                    ///< recompute that pitch instead of using the physical row count.
                                    ///< Verifiable once InferTileMemorySpace has resolved memory spaces
  GraphBoundaryLegalized,           ///< Every FunctionType::Graph function satisfies the
                                    ///< host_build_graph boundary contract: its derived boundary
                                    ///< scalars have been hoisted to the call sites, its signature
                                    ///< fits the runtime's tensor/direction/return limits, and no
                                    ///< call site launches it in a form the runtime cannot cache
  AccStorePhaseValid,  ///< Every final phased GEMV producer is paired in the same straight-line region with
                       ///< exactly one final tile.store of that value, and every final tile.store has such a
                       ///< live producer. Verified after InlineFunctions so a producer returned by an Inline
                       ///< helper can be paired with its caller's store; a mismatch can leave the A2/A3
                       ///< accumulator unit flag set or wait forever on an unset flag, stalling device
                       ///< execution
  NoScalarKernelReturn,  ///< No device function (InCore / AIC / AIV / Group / Spmd) has a ScalarType
                         ///< anywhere in return_types_ -- including one nested in a pl.Tuple return,
                         ///< which is a single TupleType entry. Those types mean "a dispatchable task",
                         ///< and the runtime has no scalar output channel -- Arg::add_scalar passes a
                         ///< scalar in by value and TaskOutputTensors returns only tensors -- so
                         ///< orchestration codegen has no carrier to bind it to (#631). Scalar[TASK_ID]
                         ///< is exempt: a scheduler handle, not data. A device-side scalar helper is
                         ///< written FunctionType::Inline and spliced away by InlineFunctions. Decidable
                         ///< on the user's own IR, so it is a structural property verified at every pass
                         ///< boundary
  AivSplitLoweredValid,  ///< Lowered split regions or flat split bodies have valid cross-core boundaries
  BufferIR,              ///< InCore/AIC/AIV use explicit buffer handles and valid registered buffer calls;
             ///< composes SSA, lexical use-after-definition, and assignment symmetry, not lifetime or
             ///< initialization checks
  TileStorageLegalized,  ///< Device If/For/While boundaries use canonical, nonoverlapping allocation windows
  TileStorageAllocated,  ///< Canonical device storage also has nonoverlapping effective address windows
  RegScopeValid,         ///< Register schemas, implicit captures and region ownership are valid
  HardwareLoopContractValid,  ///< Require loops are Sequential; final eligibility/evidence checked at codegen
  SimtValid,                  ///< Canonical SIMT helper signatures, domains, and launch result mappings
  SimtOutputsMaterialized,    ///< Writable SIMT Tiles use initialized, dedicated output storage
  SimtSpecialized,            ///< Reachable helpers carry resources matching their launch dimensions
  AsyncHandleProvenance,      ///< Distributed events and sessions trace to matching SSA definitions
  ClosedTypeSymbols,          ///< Function signatures only reference symbols supplied by their parameters
  RuntimeScopeLifetimeValid,  ///< Orchestration operands respect runtime tensor scope lifetimes
  BackendCapabilitiesValid,   ///< All IR entities are supported by the selected backend.
  SignatureContractValid,     ///< Tensor parameter order, writable return slots, and submit argument coverage
  AsyncSessionsMaterialized,  ///< Sessions trace to earlier make_session results. Completion modes
                              ///< match consumers and waits name the submitting session. URMA checks
                              ///< remote endpoint domain compatibility. RDMA checks it at submission.
  kCount                      ///< Sentinel (must be last)
};

static_assert(
    static_cast<uint64_t>(IRProperty::kCount) <= 64,
    "IRProperty count exceeds 64, which is the maximum supported by IRPropertySet's uint64_t bitset");

/**
 * @brief Convert an IRProperty to its string name
 */
std::string IRPropertyToString(IRProperty prop);

/**
 * @brief A set of IR properties backed by a uint64_t bitset
 *
 * Efficient O(1) insert/remove/contains operations. Supports up to 64 properties.
 */
class IRPropertySet {
 public:
  IRPropertySet() : bits_(0) {}

  /**
   * @brief Construct from a list of properties
   */
  IRPropertySet(std::initializer_list<IRProperty> props) : bits_(0) {
    for (auto p : props) {
      Insert(p);
    }
  }

  /**
   * @brief Insert a property into the set
   */
  void Insert(IRProperty prop) { bits_ |= Bit(prop); }

  /**
   * @brief Remove a property from the set
   */
  void Remove(IRProperty prop) { bits_ &= ~Bit(prop); }

  /**
   * @brief Check if the set contains a property
   */
  [[nodiscard]] bool Contains(IRProperty prop) const { return (bits_ & Bit(prop)) != 0; }

  /**
   * @brief Check if this set contains all properties in another set
   */
  [[nodiscard]] bool ContainsAll(const IRPropertySet& other) const {
    return (bits_ & other.bits_) == other.bits_;
  }

  /**
   * @brief Return the union of this set and another
   */
  [[nodiscard]] IRPropertySet Union(const IRPropertySet& other) const {
    IRPropertySet result;
    result.bits_ = bits_ | other.bits_;
    return result;
  }

  /**
   * @brief Return the intersection of this set and another
   */
  [[nodiscard]] IRPropertySet Intersection(const IRPropertySet& other) const {
    IRPropertySet result;
    result.bits_ = bits_ & other.bits_;
    return result;
  }

  /**
   * @brief Return this set minus another (set difference)
   */
  [[nodiscard]] IRPropertySet Difference(const IRPropertySet& other) const {
    IRPropertySet result;
    result.bits_ = bits_ & ~other.bits_;
    return result;
  }

  /**
   * @brief Check if the set is empty
   */
  [[nodiscard]] bool Empty() const { return bits_ == 0; }

  /**
   * @brief Convert to a vector of the contained properties
   */
  [[nodiscard]] std::vector<IRProperty> ToVector() const;

  /**
   * @brief Convert to a human-readable string (e.g., "{SSAForm, TypeChecked}")
   */
  [[nodiscard]] std::string ToString() const;

  bool operator==(const IRPropertySet& other) const { return bits_ == other.bits_; }
  bool operator!=(const IRPropertySet& other) const { return bits_ != other.bits_; }

 private:
  uint64_t bits_;

  static uint64_t Bit(IRProperty prop) { return uint64_t{1} << static_cast<uint64_t>(prop); }
};

/**
 * @brief Property declarations for a pass
 *
 * Used with CreateFunctionPass/CreateProgramPass to declare pass requirements.
 */
struct PassProperties {
  IRPropertySet required;     ///< Preconditions: must hold before the pass runs
  IRPropertySet produced;     ///< New properties guaranteed after running
  IRPropertySet invalidated;  ///< Properties this pass breaks
};

/**
 * @brief Controls automatic pass and pipeline verification
 *
 * When VerificationLevel is Basic, PassPipeline::Run() automatically verifies
 * lightweight properties. Every pass must also preserve a valid signature contract.
 */
enum class VerificationLevel {
  None,       ///< No automatic verification (fastest)
  Basic,      ///< Verify lightweight properties and preserve signatures across passes (default)
  Roundtrip,  ///< Basic + print→parse structural-equality check after every pass
};

/**
 * @brief Get the set of properties automatically verified during compilation
 *
 * Returns {SSAForm, TypeChecked, SimtValid, SimtOutputsMaterialized, SimtSpecialized, RegScopeValid,
 * HardwareLoopContractValid, InlineFunctionsEliminated, MixedKernelExpanded, AllocatedMemoryAddr,
 * BreakContinueValid, NoRedundantBlocks, InOutUseValid, CallDirectionsResolved, ManualDepsOnSubmitOnly,
 * ReturnParamsExplicit, AivSplitValid, AivSplitLoweredValid, TileMemoryInferred, TileOps2D,
 * HardSyncallOccupancyValid, IterArgCarryClassified, RuntimeScopesMaterialized, DistTensorCtxMaterialized,
 * GraphBoundaryLegalized, AccToGmStoreValid, FixpipeEpilogueValid, AccCompactValid, AtomicAddDtypeValid,
 * AccStorePhaseValid, ClosedTypeSymbols, AsyncHandleProvenance, SignatureContractValid,
 * AsyncSessionsMaterialized} — lightweight checks that catch the most common IR errors.
 */
const IRPropertySet& GetVerifiedProperties();

/**
 * @brief Structural invariants that must hold at all pipeline stages
 *
 * Never declared in per-pass PassProperties. VerificationInstrument checks
 * them at pass boundaries. At pipeline input, PassPipeline also verifies the
 * members shared with GetVerifiedProperties(). Returns {TypeChecked, SimtValid, RegScopeValid,
 * HardwareLoopContractValid, BreakContinueValid, NoRedundantBlocks, UseAfterDef, OutParamNotShadowed,
 * NoNestedInCore, InOutUseValid, PipelineLoopValid, ArrayNotEscaped, ManualDepsOnSubmitOnly,
 * AtomicAddDtypeValid, NoScalarKernelReturn, AssignTypeSymmetry}.
 */
const IRPropertySet& GetStructuralProperties();

/**
 * @brief Default property set for explicit verification
 *
 * Returns {SSAForm, TypeChecked, SimtValid, RegScopeValid, HardwareLoopContractValid, NoNestedCalls,
 * BreakContinueValid, NoRedundantBlocks, UseAfterDef, OutParamNotShadowed, NoNestedInCore, TileTypeCoherence,
 * ArrayNotEscaped, AsyncHandleProvenance, RuntimeScopeLifetimeValid} — the properties checked by
 * run_verifier() when no explicit set is given.
 */
const IRPropertySet& GetDefaultVerifyProperties();

/**
 * @brief Get the default verification level from environment
 *
 * Checks the PYPTO_VERIFY_LEVEL environment variable on first call
 * (values: "none", "basic"). Defaults to Basic.
 * Used as the default for PassContext when no explicit level is provided.
 */
VerificationLevel GetDefaultVerificationLevel();

/**
 * @brief Controls when DiagnosticInstrument runs registered checks
 *
 * Checks (warnings + performance hints) declare a phase at registration time;
 * the instrument fires each registered check at its declared phase. The
 * `disabled` parameter on PassContext suppresses individual checks regardless
 * of phase.
 *
 * Phases are independent of severity: a Warning may run at PrePipeline, and a
 * PerfHint may run at PostPipeline — declared per check, not per severity.
 */
enum class DiagnosticPhase {
  None,          ///< Disable the diagnostic channel entirely
  PrePipeline,   ///< Run once before the first pass (default for warnings)
  PostPass,      ///< Run after every pass (debugging)
  PostPipeline,  ///< Run once after the last pass (default for performance hints)
};

/**
 * @brief Get the default diagnostic phase from environment
 *
 * Checks the PYPTO_WARNING_LEVEL environment variable on first call
 * (values: "none", "pre_pipeline", "post_pass", "post_pipeline").
 * Defaults to PrePipeline. The variable name is retained for backward
 * compatibility with shells that have it set.
 */
DiagnosticPhase GetDefaultDiagnosticPhase();

}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_TRANSFORMS_IR_PROPERTY_H_
