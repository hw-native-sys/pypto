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

#ifndef PYPTO_IR_TRANSFORMS_PASS_PROPERTIES_H_
#define PYPTO_IR_TRANSFORMS_PASS_PROPERTIES_H_

#include "pypto/ir/transforms/ir_property.h"

namespace pypto {
namespace ir {
namespace pass {

/// @brief Central registry of PassProperties for all built-in passes.
///
/// Each constant declares the required, produced, and invalidated IRProperties
/// for one pass.  Using `inline const` (not `constexpr`) because
/// IRPropertySet's initializer_list constructor is not constexpr in C++17.

// LowerGraphForRuntime may introduce Inline functions when targeting TMR.
inline const PassProperties kLowerGraphForRuntimeProperties{
    .invalidated = {IRProperty::InlineFunctionsEliminated}};

// -- Inline-function elimination pass -----------------------------------------

// AccStorePhaseValid is first decidable after Inline helpers have been spliced
// into their call sites. A helper may return a final phased accumulator value
// that the caller immediately consumes with a final store; checking each
// function separately before inlining would reject that legal pair.
// Inlining and outlining replace function signatures. Drop any cached proof
// of closure, then verify the new signatures at each of these boundaries.
inline const PassProperties kInlineFunctionsProperties{
    .produced = {IRProperty::InlineFunctionsEliminated, IRProperty::AccStorePhaseValid,
                 IRProperty::ClosedTypeSymbols},
    .invalidated = {IRProperty::ClosedTypeSymbols}};

// -- SynthesizeAllReduceSignals and MaterializeCommDomainScopes passes (run
//    late in the pipeline, after phase-fence expansion and immediately before
//    LowerHostTensorCollectives).
//    Nothing between InlineFunctions and here removes the host_orch
//    alloc/window/dispatch/allreduce chain (host_orch is never tile-lowered), so
//    alloc/view/dispatch/allreduce sites are still discoverable. The synthesizer
//    first normalizes host allreduce calls to explicit-signal IR.
//    Traces pld.tensor.alloc_window_buffer → pld.tensor.window → dispatch(device=r),
//    materialises WindowBuffer back-references on every DistributedTensorType view,
//    and wraps the host_orch body in nested CommDomainScopeStmts (one per
//    inferred comm domain).

// SynthesizeAllReduceSignals assumes SSA-form input: ResolveLineageKey walks
// each data Var's single defining AssignStmt RHS (var_defs is single-assignment,
// def-dominates-use). IRProperty::SSAForm is deliberately NOT declared required
// — kInitMemRefProperties invalidates it and nothing re-produces it before this
// pass runs — so multi-assignment robustness is a tracked follow-up together
// with MaterializeCommDomainScopes (same gap).
inline const PassProperties kSynthesizeAllReduceSignalsProperties{};

// Check the actual per-kernel event stream after software-pipeline lowering and domain grouping.
inline const PassProperties kMaterializeCommDomainScopesProperties{
    .produced = {IRProperty::CommDomainScopesMaterialized, IRProperty::AsyncHandleProvenance}};

inline const PassProperties kLowerHostTensorCollectivesProperties{
    .required = {IRProperty::CommDomainScopesMaterialized},
    .produced = {IRProperty::CommDomainScopesMaterialized}};

// Runs right after MaterializeCommDomainScopes, before LowerHostTensorCollectives: merges
// redundant make_session calls that share an engine and an originating window within the
// anchor-visibility rules documented on the pass itself. Removes calls only, never moves or
// adds one, so merging needs nothing CommDomainScopesMaterialized didn't already establish.
// It then stamps each tile submission's completion mode, which classifies the submission by
// the consumer of its event -- hence AsyncHandleProvenance, produced by the same earlier
// pass, which is what guarantees that consumer is unique and statically traceable.
//
// NoNestedCalls is what lets the pass assume every session operand is already a Var:
// FlattenCallExpr owns argument extraction, so an inline make_session(...) operand is bound
// to a temporary long before this pass runs, instead of this pass re-rolling the binding.
//
// Declaring it required states that dependency; it does not by itself police it. PassPipeline
// verifies produced ∩ GetVerifiedProperties() (passes.cpp), and NoNestedCalls is not in that
// set, so FlattenCallExpr producing it is not automatically checked either. A required property
// is checked at pass entry only when a VerificationInstrument is installed in BEFORE mode.
//
// What the property buys is that a *submission's* session operand is a Var, which is what a
// completion can later name. It is not a guard on the merge: SessionOrigins resolves an inline
// make_session(get_comm_ctx(w)) without any dataflow, so un-flattened constructions do merge,
// and correctly. Run on un-flattened IR the pass's own produced property is what fails --
// CheckSessionOperand reports the operand that is not a Var -- rather than a wrong merge being
// made.
//
// Ordering note: AsyncHandleProvenance's event/session pairing check must run BEFORE this
// pass deduplicates. A GET submitted on s1 followed by wait_event(e, s2) has to be reported
// even when s1 and s2 share a reuse key -- merging first would rewrite s2 to s1 and erase
// the mismatch. MaterializeCommDomainScopes produces (and the pipeline verifies) that
// property one slot earlier, which is what keeps the distinction visible.
inline const PassProperties kMaterializeAsyncSessionsProperties{
    .required = {IRProperty::NoNestedCalls, IRProperty::CommDomainScopesMaterialized,
                 IRProperty::AsyncHandleProvenance},
    .produced = {IRProperty::AsyncSessionsMaterialized}};

// -- LowerL2TensorCollectives pass (runs before DeriveCallDirections)
//    Rewrites a managed collective written in a CHIP/L2 orchestration body into a
//    call to a synthesized AIV kernel backed by the builtin template source. It
//    must run before DeriveCallDirections / AutoDeriveTaskDependencies so the
//    emitted call gets its argument directions and task edges derived like any
//    other kernel call — that is what orders compute -> collective -> consume.
//    That ordering constraint is a pipeline-position fact, not an IRProperty.
//    The rewrite swaps one call for another within the existing vocabulary, and
//    the synthesized function returns its InOut `target` parameter through an
//    explicit ReturnStmt. A runtime width also lifts returned calls into
//    assignments so the launch legalizer can guard them, which makes the return
//    an SSA alias; ``CanonicalizeParamReturns`` re-expresses such a writeback
//    return as its parameter again. Declaring the property produced keeps that
//    restoration verified at the pass boundary instead of surfacing at codegen.
//    FlattenCallExpr lifts nested calls before operands become launch attributes.
//    The contiguity check reads each kernel's writeback map off its ReturnStmt,
//    hence the ReturnParamsExplicit requirement.
inline const PassProperties kLowerL2TensorCollectivesProperties{
    .required = {IRProperty::NoNestedCalls, IRProperty::ReturnParamsExplicit},
    .produced = {IRProperty::ReturnParamsExplicit}};

// Rebuild control flow before direction/dependency/runtime-scope analysis.
// ReturnParamsExplicit supplies the unambiguous return-slot -> parameter map.
// InitMemRef has already invalidated whole-program SSAForm. This pass verifies
// SSA locally for the Orchestration functions it rewrites, without claiming to
// reestablish SSA for untouched device functions.
inline const PassProperties kLegalizeSpmdLaunchesProperties{
    .required = {IRProperty::NoNestedCalls, IRProperty::ReturnParamsExplicit},
    .produced = {IRProperty::NoNestedCalls, IRProperty::NormalizedStmtStructure},
    .invalidated = {IRProperty::CallDirectionsResolved, IRProperty::RuntimeScopesMaterialized,
                    IRProperty::IterArgCarryClassified}};

// Resolves a returned DistributedTensor to the parameter it writes back via
// return_lineage::ExplicitReturnedParamIndices, which is a pointer-identity read
// of the ReturnStmt and only meaningful once NormalizeReturnOrder has
// canonicalized it — hence the ReturnParamsExplicit requirement.
inline const PassProperties kMaterializeDistTensorCtxProperties{
    .required = {IRProperty::CommDomainScopesMaterialized, IRProperty::ReturnParamsExplicit},
    .produced = {IRProperty::CommDomainScopesMaterialized, IRProperty::DistTensorCtxMaterialized}};

// -- MaterializeValidShapeSymbols pass (runs last) ---------------------------
//    Prepends a Scalar[INDEX] parameter per device-kernel valid_shape symbol that
//    the kernel cannot bind, and passes the actual extent at every call site.
//    Signature-and-call rewrite only; touches no structural property.
inline const PassProperties kMaterializeValidShapeSymbolsProperties{};

// Selection only annotates functions; it preserves all structural properties.
inline const PassProperties kSelectBufferIRFunctionsProperties{};

// Final device representation boundary. Addressed planners additionally prove
// TileStorageAllocated inside the pass; PTOAS retains symbolic root identities.
inline const PassProperties kLowerTileToBufferProperties{
    .required = {IRProperty::SplitIncoreOrch, IRProperty::SSAForm, IRProperty::ReturnParamsExplicit,
                 IRProperty::TileStorageLegalized},
    .produced = {IRProperty::BufferIR},
    .invalidated = {IRProperty::HasMemRefs, IRProperty::IncoreTileOps, IRProperty::AllocatedMemoryAddr,
                    IRProperty::TileOps2D, IRProperty::TileMemoryInferred, IRProperty::TileTypeCoherence,
                    IRProperty::TileStorageLegalized, IRProperty::TileStorageAllocated}};

// -- LegalizeGraphBoundary pass (runs after the final Simplify) ---------------
//    Hoists every boundary scalar a Graph body derives out to its call sites and
//    rejects the graphs the host_build_graph runtime could not record. Rewrites
//    call arguments and their directions, so it re-declares CallDirectionsResolved
//    — MaterializeRuntimeScopes, which runs next, requires it.
inline const PassProperties kLegalizeGraphBoundaryProperties{
    .required = {IRProperty::SplitIncoreOrch, IRProperty::CallDirectionsResolved},
    .produced = {IRProperty::GraphBoundaryLegalized, IRProperty::CallDirectionsResolved}};

// -- MaterializeRuntimeScopes pass (runs last, after the final Simplify) ------
//    Inserts explicit AUTO RuntimeScopeStmt nodes for the orchestration function
//    body and for/if bodies so codegen emits SIMPLER_SCOPE 1:1 from the IR.
inline const PassProperties kMaterializeRuntimeScopesProperties{
    .required = {IRProperty::SplitIncoreOrch, IRProperty::CallDirectionsResolved},
    .produced = {IRProperty::RuntimeScopesMaterialized}};

// -- ClassifyIterArgCarry pass (runs last, after MaterializeRuntimeScopes) ----
//    Classifies each Orchestration ForStmt iter_arg as a trivial alias or a
//    materialised rebind carry and sizes manual-scope TaskId array carries,
//    stamping the plan onto ForStmt::attrs_. Runs on the final IR shape so the
//    stamped plan is exactly what the orchestration codegen lowers.
inline const PassProperties kClassifyIterArgCarryProperties{
    .required = {IRProperty::CallDirectionsResolved, IRProperty::RuntimeScopesMaterialized},
    .produced = {IRProperty::IterArgCarryClassified, IRProperty::RuntimeScopesMaterialized}};

// -- Loop unrolling pass (runs before SSA) ------------------------------------

inline const PassProperties kUnrollLoopsProperties{.produced = {IRProperty::UnrollResolved}};

// -- Control flow structuring pass (runs before SSA, after unrolling) ---------

inline const PassProperties kCtrlFlowTransformProperties{.produced = {IRProperty::StructuredCtrlFlow}};

// -- SSA conversion pass ------------------------------------------------------

inline const PassProperties kConvertToSSAProperties{.produced = {IRProperty::SSAForm},
                                                    .invalidated = {IRProperty::NormalizedStmtStructure}};

// -- Expression / statement normalisation passes ------------------------------

inline const PassProperties kFlattenCallExprProperties{
    .required = {IRProperty::SSAForm, IRProperty::NormalizedStmtStructure},
    .produced = {IRProperty::SSAForm, IRProperty::NoNestedCalls, IRProperty::NormalizedStmtStructure}};

inline const PassProperties kNormalizeStmtStructureProperties{
    .produced = {IRProperty::NormalizedStmtStructure}};

// -- Simplification pass ------------------------------------------------------

inline const PassProperties kSimplifyProperties{};

// -- Composite op lowering pass (trig / packed MX quant / InCore collectives -> primitives) ------
//
// LowerCompositeOps decomposes composite tile/distributed ops into primitive
// ops. Today it handles tile.sin / tile.cos (Cody-Waite range reduction +
// degree-9 Horner polynomial), packed tile.tquant_mx, and explicit-signal InCore
// pld.tensor.allreduce; host-level allreduce is skipped and lowered later by
// LowerHostTensorCollectives.
// Future composite ops add a rule to the function-local dispatch table in
// lower_composite/lower_composite_rules.cpp. The pass operates within existing op
// vocabularies, so it neither requires nor produces nor invalidates any
// IRProperty.

inline const PassProperties kLowerCompositeOpsProperties{};

// -- Outlining pass -----------------------------------------------------------

// OutlineIncoreScopes opens the AivSplitValid verification window: it preserves
// the first-class SplitAivScopeStmt regions inside each outlined InCore function,
// so the structural region verifier can run from here until LowerAutoVectorSplit
// erases the node (pass 23).
inline const PassProperties kOutlineIncoreScopesProperties{
    .required = {IRProperty::SSAForm},
    .produced = {IRProperty::SSAForm, IRProperty::SplitIncoreOrch, IRProperty::AivSplitValid,
                 IRProperty::ClosedTypeSymbols},
    .invalidated = {IRProperty::ClosedTypeSymbols}};

// -- Cluster outlining pass ---------------------------------------------------

inline const PassProperties kOutlineClusterScopesProperties{
    .required = {IRProperty::SSAForm},
    .produced = {IRProperty::SSAForm, IRProperty::ClusterOutlined, IRProperty::ClosedTypeSymbols},
    .invalidated = {IRProperty::ClosedTypeSymbols}};

inline const PassProperties kDeduplicateOutlinedKernelsProperties{
    .required = {IRProperty::SSAForm, IRProperty::SplitIncoreOrch, IRProperty::ClusterOutlined,
                 IRProperty::NormalizedStmtStructure},
    .produced = {IRProperty::SSAForm, IRProperty::SplitIncoreOrch, IRProperty::ClusterOutlined,
                 IRProperty::NormalizedStmtStructure}};

// -- Hierarchy outlining pass -------------------------------------------------

inline const PassProperties kOutlineHierarchyScopesProperties{
    .required = {IRProperty::SSAForm},
    .produced = {IRProperty::SSAForm, IRProperty::HierarchyOutlined,
                 IRProperty::OrchestrationReferencesResolved, IRProperty::ClosedTypeSymbols},
    .invalidated = {IRProperty::ClosedTypeSymbols}};

// -- Graph outlining pass -----------------------------------------------------

// InlineFunctionsEliminated is required, not incidental: the parser deliberately
// permits `pl.graph` inside an Inline body (it is spliced into its orchestration
// caller before this pass runs), and OutlineGraphScopes outlines only Opaque and
// orchestration-like functions. Declaring the dependency makes a pipeline that
// ordered the two passes the other way fail up front instead of producing a
// GraphOutlined claim contradicted by a surviving GraphScopeStmt.
inline const PassProperties kOutlineGraphScopesProperties{
    .required = {IRProperty::SSAForm, IRProperty::InlineFunctionsEliminated},
    .produced = {IRProperty::SSAForm, IRProperty::GraphOutlined, IRProperty::ClosedTypeSymbols},
    .invalidated = {IRProperty::ClosedTypeSymbols}};

// -- Tensor-to-tile conversion pass ------------------------------------------

// Re-opens the AivSplitValid window. OutlineIncoreScopes establishes the property
// while the AIV-split boundary is still `tensor.aiv_shard` / `tensor.aic_gather` —
// a TensorType carries no memory space, so the verifier's boundary memory contract
// check (d) is necessarily skipped there. This pass rewrites those ops to their
// tile form and attaches the declared boundary memory, which is exactly what
// check (d) inspects, so it invalidates and re-produces the property to force a
// second verification at a point where the memory sides are observable.
inline const PassProperties kConvertTensorToTileOpsProperties{
    .required = {IRProperty::SSAForm, IRProperty::SplitIncoreOrch, IRProperty::NormalizedStmtStructure},
    .produced = {IRProperty::SSAForm, IRProperty::IncoreTileOps, IRProperty::NormalizedStmtStructure,
                 IRProperty::AivSplitValid},
    .invalidated = {IRProperty::AivSplitValid}};

// -- Orchestration tensor optimization pass -----------------------------------

inline const PassProperties kOptimizeOrchTensorsProperties{
    .required = {IRProperty::SplitIncoreOrch, IRProperty::IncoreTileOps},
    .produced = {IRProperty::SplitIncoreOrch, IRProperty::IncoreTileOps}};

// -- Blocked NZ tensor views ---------------------------------------------------
//
// Rewrites a logical ``pl.NZ`` tensor into pto-isa's blocked rank-5 form
// and retargets its ``tile.load`` coordinates. It changes shapes and load
// coordinates inside the existing tile-op vocabulary without establishing or
// destroying an IRProperty of its own.
//
// It does, however, *require* TileOps2D: the destination tile must already be
// the logical 2D operand when the load's GM window is blocked. Blocking an
// ND-rank tile leaves a ``tile.load`` whose type annotation and argument ranks
// cannot both be printed, which the printer round-trip rejects. Declaring the
// requirement is what makes a hand-assembled pipeline in the wrong order fail
// the property check instead of failing obscurely later.

inline const PassProperties kBlockNzTensorViewsProperties{
    .required = {IRProperty::SSAForm, IRProperty::IncoreTileOps, IRProperty::TileOps2D,
                 IRProperty::NormalizedStmtStructure},
    .produced = {IRProperty::SSAForm, IRProperty::IncoreTileOps, IRProperty::TileOps2D,
                 IRProperty::NormalizedStmtStructure}};

inline const PassProperties kBlockMxScaleTensorViewsProperties{
    .required = {IRProperty::SSAForm, IRProperty::IncoreTileOps, IRProperty::TileOps2D,
                 IRProperty::NormalizedStmtStructure},
    .produced = {IRProperty::SSAForm, IRProperty::IncoreTileOps, IRProperty::TileOps2D,
                 IRProperty::NormalizedStmtStructure}};

// -- Tile ND-to-2D flattening pass --------------------------------------------

inline const PassProperties kFlattenTileNdTo2DProperties{
    .required = {IRProperty::SSAForm, IRProperty::IncoreTileOps, IRProperty::NormalizedStmtStructure},
    .produced = {IRProperty::SSAForm, IRProperty::TileOps2D, IRProperty::NormalizedStmtStructure}};

// -- Legalize unsupported tile.cast pairs into native cast chains -------------
//
// Property-preserving: expands one tile.cast AssignStmt into a SeqStmts of
// native tile.cast hops. Empty props (same rationale as LowerCompositeOps):
// the rewrite stays inside the existing tile.cast vocabulary and does not
// establish or destroy IRProperties. Pipeline position is FlattenTileNdTo2D
// → LegalizeTileCast → AutoTileMatmulL0.
inline const PassProperties kLegalizeTileCastProperties{};

// -- Auto L0 matmul tiling pass -----------------------------------------------
//
// Property-preserving rewrite: replaces ``tile.matmul[_acc]`` over Mat-resident
// operands with a small loop nest of L0-sized matmuls.  Runs between
// FlattenTileNdTo2D and InferTileMemorySpace, so all tile ops are already 2D
// and memory spaces have not yet been inferred.  No properties are produced
// or invalidated beyond what the input IR already guarantees.

inline const PassProperties kAutoTileMatmulL0Properties{
    .required = {IRProperty::SSAForm, IRProperty::SplitIncoreOrch, IRProperty::IncoreTileOps,
                 IRProperty::TileOps2D, IRProperty::NormalizedStmtStructure},
    .produced = {IRProperty::SSAForm, IRProperty::SplitIncoreOrch, IRProperty::IncoreTileOps,
                 IRProperty::TileOps2D, IRProperty::NormalizedStmtStructure}};

// -- Canonicalize Mat-resident tile.slice into tile.extract -------------------
// Runs right after AutoTileMatmulL0, before InferTileMemorySpace.  A
// property-preserving rewrite: it only folds Mat-resident tile.slice ops into
// their tile.extract / tile.matmul consumers, so it requires and produces the
// same property set as AutoTileMatmulL0.

inline const PassProperties kCanonicalizeTileSliceProperties{
    .required = {IRProperty::SSAForm, IRProperty::SplitIncoreOrch, IRProperty::IncoreTileOps,
                 IRProperty::TileOps2D, IRProperty::NormalizedStmtStructure},
    .produced = {IRProperty::SSAForm, IRProperty::SplitIncoreOrch, IRProperty::IncoreTileOps,
                 IRProperty::TileOps2D, IRProperty::NormalizedStmtStructure}};

// -- Tile memory space inference pass -----------------------------------------

// Also re-verifies AivSplitValid (same rationale as ConvertTensorToTileOps): this
// pass is what finally resolves every tile memory space, so an AIV-split boundary
// whose operand space was still unresolved at pass 10 — and therefore skipped by
// check (d) — becomes observable here, the last verification point before
// LowerAutoVectorSplit establishes the lowered-stage contract.
inline const PassProperties kInferTileMemorySpaceProperties{
    .required = {IRProperty::SSAForm, IRProperty::IncoreTileOps, IRProperty::SplitIncoreOrch,
                 IRProperty::NormalizedStmtStructure},
    .produced = {IRProperty::SSAForm, IRProperty::TileMemoryInferred, IRProperty::NormalizedStmtStructure,
                 IRProperty::AivSplitValid, IRProperty::AccToGmStoreValid, IRProperty::FixpipeEpilogueValid,
                 IRProperty::AccCompactValid},
    .invalidated = {IRProperty::AivSplitValid}};

// -- Insert MX scale-address binding pass ------------------------------------
//
// Runs immediately after InferTileMemorySpace.
// Requires concrete Left/LeftScale and Right/RightScale spaces so
// tile.tget_scale_addr can be inserted before each MX matmul consumer.
// Property-preserving (no new IRProperty).

inline const PassProperties kInsertMxScaleAddrProperties{
    .required = {IRProperty::SSAForm, IRProperty::IncoreTileOps, IRProperty::SplitIncoreOrch,
                 IRProperty::NormalizedStmtStructure, IRProperty::TileMemoryInferred},
    .produced = {IRProperty::SSAForm, IRProperty::IncoreTileOps, IRProperty::SplitIncoreOrch,
                 IRProperty::NormalizedStmtStructure, IRProperty::TileMemoryInferred}};

// -- Materialize tensor strides pass (RFC #1300 §2.4) ------------------------

inline const PassProperties kMaterializeTensorStridesProperties{
    .required = {IRProperty::SSAForm, IRProperty::SplitIncoreOrch, IRProperty::IncoreTileOps,
                 IRProperty::TileOps2D, IRProperty::TileMemoryInferred, IRProperty::NormalizedStmtStructure},
    .produced = {IRProperty::SSAForm, IRProperty::SplitIncoreOrch, IRProperty::IncoreTileOps,
                 IRProperty::TileOps2D, IRProperty::TileMemoryInferred, IRProperty::NormalizedStmtStructure,
                 IRProperty::TensorViewCanonical}};

// -- Resolve backend op layouts pass ------------------------------------------

// The pass self-normalizes statement structure before returning, so
// NormalizedStmtStructure is preserved across the pass and the pipeline
// no longer needs a standalone NormalizeStmtStructure call after it.
inline const PassProperties kResolveBackendOpLayoutsProperties{
    .required = {IRProperty::SSAForm, IRProperty::IncoreTileOps, IRProperty::SplitIncoreOrch,
                 IRProperty::TileOps2D},
    .produced = {IRProperty::SSAForm, IRProperty::IncoreTileOps, IRProperty::SplitIncoreOrch,
                 IRProperty::TileOps2D, IRProperty::NormalizedStmtStructure}};

// -- Explicit AIV-region lowering (public compatibility name retained) -------
// Preserves authored computation and region placement, localizes explicit
// boundary valid extents, and rejects retired mixed AUTO splitting. The lowered
// contract also accepts hand-authored flat explicit IR with split metadata.
inline const PassProperties kLowerAutoVectorSplitProperties{
    .required = {IRProperty::SSAForm, IRProperty::IncoreTileOps, IRProperty::SplitIncoreOrch,
                 IRProperty::TileOps2D, IRProperty::TileMemoryInferred, IRProperty::NormalizedStmtStructure,
                 IRProperty::AivSplitValid},
    .produced = {IRProperty::SSAForm, IRProperty::IncoreTileOps, IRProperty::SplitIncoreOrch,
                 IRProperty::TileOps2D, IRProperty::TileMemoryInferred, IRProperty::NormalizedStmtStructure,
                 IRProperty::AivSplitLoweredValid},
    .invalidated = {IRProperty::AivSplitValid}};

// -- Mixed kernel expansion pass ----------------------------------------------

// HardSyncallOccupancyValid is produced here (not by a transformation ExpandMixedKernel
// performs, but because this pass resolves each kernel's FunctionType to AIV/AIC/Group —
// the precondition the hard-syncall occupancy verifier depends on). The verifier fires
// once, right after this pass.
inline const PassProperties kExpandMixedKernelProperties{
    .required = {IRProperty::SSAForm, IRProperty::IncoreTileOps, IRProperty::SplitIncoreOrch,
                 IRProperty::TileOps2D, IRProperty::TileMemoryInferred, IRProperty::NormalizedStmtStructure,
                 IRProperty::AivSplitLoweredValid},
    .produced = {IRProperty::SSAForm, IRProperty::MixedKernelExpanded, IRProperty::NormalizedStmtStructure,
                 IRProperty::HardSyncallOccupancyValid, IRProperty::AccCompactValid},
    // The Cube->Vector boundary `tile.move` is rebuilt here as a tpush/tpop
    // pair with a freshly built consumer type, so the Acc compact contract has
    // to be re-checked on that new IR rather than trusted from pass 20.
    .invalidated = {IRProperty::AccCompactValid, IRProperty::AivSplitLoweredValid}};

// -- GM pipe buffer injection pass (backend-gated; extracted from ExpandMixedKernel) --

inline const PassProperties kInjectGMPipeBufferProperties{
    .required = {IRProperty::SSAForm, IRProperty::MixedKernelExpanded, IRProperty::NormalizedStmtStructure},
    .produced = {IRProperty::SSAForm, IRProperty::MixedKernelExpanded, IRProperty::NormalizedStmtStructure}};

// -- Split vector kernel pass -------------------------------------------------

inline const PassProperties kSplitVectorKernelProperties{
    .required = {IRProperty::SSAForm, IRProperty::MixedKernelExpanded},
    .produced = {IRProperty::SSAForm, IRProperty::VectorKernelSplit, IRProperty::NormalizedStmtStructure}};

// -- Memory / codegen passes --------------------------------------------------

inline const PassProperties kOutlineRegScopesProperties{.invalidated = {IRProperty::SSAForm}};

inline const PassProperties kOutlineSimtScopesProperties{.invalidated = {IRProperty::SSAForm}};

inline const PassProperties kSpecializeSimtHelpersProperties{.required = {IRProperty::SSAForm},
                                                             .produced = {IRProperty::SimtSpecialized}};

inline const PassProperties kMaterializeSimtOutputsProperties{
    .required = {IRProperty::SSAForm, IRProperty::TileMemoryInferred},
    .produced = {IRProperty::SimtOutputsMaterialized},
    .invalidated = {IRProperty::HasMemRefs, IRProperty::AllocatedMemoryAddr}};

inline const PassProperties kInitMemRefProperties{
    .required = {IRProperty::SSAForm, IRProperty::SplitIncoreOrch, IRProperty::IncoreTileOps,
                 IRProperty::TileOps2D, IRProperty::TileMemoryInferred, IRProperty::SimtOutputsMaterialized},
    .produced = {IRProperty::HasMemRefs, IRProperty::NormalizedStmtStructure},
    .invalidated = {IRProperty::SSAForm}};

// Semantic must-alias materialization (Step 0 formerly inside MemoryReuse).
// Same requirements as MemoryReuse; retargets MemRefs in place without adding or
// removing structural IR properties.
inline const PassProperties kMaterializeSemanticAliasesProperties{
    .required = {IRProperty::SplitIncoreOrch, IRProperty::IncoreTileOps, IRProperty::HasMemRefs,
                 IRProperty::TileOps2D, IRProperty::NormalizedStmtStructure},
    .produced = {IRProperty::NormalizedStmtStructure}};

inline const PassProperties kMemoryReuseProperties{
    .required = {IRProperty::SplitIncoreOrch, IRProperty::IncoreTileOps, IRProperty::HasMemRefs,
                 IRProperty::TileOps2D, IRProperty::NormalizedStmtStructure},
    .produced = {IRProperty::NormalizedStmtStructure}};

inline const PassProperties kAllocateMemoryAddrProperties{
    .required = {IRProperty::SplitIncoreOrch, IRProperty::IncoreTileOps, IRProperty::HasMemRefs,
                 IRProperty::TileOps2D},
    .produced = {IRProperty::AllocatedMemoryAddr}};

// -- Return order normalization pass ------------------------------------------

inline const PassProperties kNormalizeReturnOrderProperties{
    .required = {IRProperty::SplitIncoreOrch, IRProperty::IncoreTileOps},
    .produced = {IRProperty::ReturnParamsExplicit}};

// -- Pipeline lowering + IO-order canonicalization passes (tile-level, before InitMemRef) ------

// SkewCrossCorePipeline runs immediately before LowerPipelineLoops and rewrites
// cross-core (cube/vector) pipeline loops into prologue/steady/epilogue skew or a
// Sequential demotion; same tile-level property set as the unroll pass
// (structural rewrite, no property added or removed).
inline const PassProperties kSkewCrossCorePipelineProperties{
    .required = {IRProperty::SSAForm, IRProperty::SplitIncoreOrch, IRProperty::IncoreTileOps,
                 IRProperty::TileOps2D, IRProperty::TileMemoryInferred, IRProperty::NormalizedStmtStructure},
    .produced = {IRProperty::SSAForm, IRProperty::SplitIncoreOrch, IRProperty::IncoreTileOps,
                 IRProperty::TileOps2D, IRProperty::TileMemoryInferred, IRProperty::NormalizedStmtStructure}};

// Rebinds tiles onto slots of a declared allocation and demotes the loop; no
// property is added or removed (same set as the replication pass it precedes).
inline const PassProperties kLowerPipelineToSlotsProperties{
    .required = {IRProperty::SSAForm, IRProperty::SplitIncoreOrch, IRProperty::IncoreTileOps,
                 IRProperty::TileOps2D, IRProperty::TileMemoryInferred, IRProperty::NormalizedStmtStructure},
    .produced = {IRProperty::SSAForm, IRProperty::SplitIncoreOrch, IRProperty::IncoreTileOps,
                 IRProperty::TileOps2D, IRProperty::TileMemoryInferred, IRProperty::NormalizedStmtStructure}};

inline const PassProperties kLowerPipelineLoopsProperties{
    .required = {IRProperty::SSAForm, IRProperty::SplitIncoreOrch, IRProperty::IncoreTileOps,
                 IRProperty::TileOps2D, IRProperty::TileMemoryInferred, IRProperty::NormalizedStmtStructure},
    .produced = {IRProperty::SSAForm, IRProperty::SplitIncoreOrch, IRProperty::IncoreTileOps,
                 IRProperty::TileOps2D, IRProperty::TileMemoryInferred, IRProperty::NormalizedStmtStructure}};

inline const PassProperties kCanonicalizeIOOrderProperties{
    .required = {IRProperty::SSAForm, IRProperty::SplitIncoreOrch, IRProperty::IncoreTileOps,
                 IRProperty::TileOps2D, IRProperty::TileMemoryInferred, IRProperty::NormalizedStmtStructure},
    .produced = {IRProperty::SSAForm, IRProperty::SplitIncoreOrch, IRProperty::IncoreTileOps,
                 IRProperty::TileOps2D, IRProperty::TileMemoryInferred, IRProperty::NormalizedStmtStructure,
                 IRProperty::PipelineResolved}};

// -- Call-site direction pass -----------------------------------------------
//
// The integrity of ``Call::attrs_["arg_directions"]`` is checked by the
// ``CallDirectionsResolved`` PropertyVerifier (registered in
// PropertyVerifierRegistry), so PassPipeline auto-verifies it whenever this
// pass produces the property — no separate verify pass is needed.

// DeriveCallDirections also performs manual-scope lowering as Phase 2 (the
// former DeriveManualScopeDeps pass). Phase 2 reads the arg_directions
// populated by Phase 1; manual dependency edges stay in the typed
// ``Submit::deps_`` field throughout (ManualDepsOnSubmitOnly invariant), so
// no separate IRProperty is needed here.
inline const PassProperties kDeriveCallDirectionsProperties{.required = {IRProperty::SplitIncoreOrch},
                                                            .produced = {IRProperty::CallDirectionsResolved}};

inline const PassProperties kExpandManualPhaseFenceProperties{
    .required = {IRProperty::NoNestedCalls, IRProperty::NormalizedStmtStructure,
                 IRProperty::CallDirectionsResolved},
    .produced = {IRProperty::NoNestedCalls, IRProperty::NormalizedStmtStructure,
                 IRProperty::CallDirectionsResolved}};

// -- Automatic runtime-scope task dependency pass -----------------------------
//
// Reads ``Call.attrs_["arg_directions"]`` and writes
// ``Call.attrs_["compiler_manual_dep_edges"]`` for runtime scopes. User-written
// MANUAL scopes are never analyzed: their explicit ``deps=[...]`` edges remain
// the only task dependencies. AUTO-scope analysis is controlled by the pass
// option and remains off by default at high-level pipeline entry points. The
// pass preserves CallDirectionsResolved because it does not rewrite call args:
// in an analyzed AUTO region it only refines already-resolved directions
// (``Input -> NoDep``, ``InOut -> OutputExisting``), leaving every arg resolved.
inline const PassProperties kAutoDeriveTaskDependenciesProperties{
    .required = {IRProperty::SplitIncoreOrch, IRProperty::CallDirectionsResolved},
    .produced = {IRProperty::CallDirectionsResolved}};

// -- No-op tile.reshape folding pass -----------------------------------------

inline const PassProperties kFoldNoOpReshapeProperties{
    .required = {IRProperty::SplitIncoreOrch, IRProperty::IncoreTileOps, IRProperty::HasMemRefs,
                 IRProperty::TileOps2D}};

// -- Stamp tpop split/id onto tfree ops --------------------------------------

inline const PassProperties kStampTfreeSplitProperties{.required = {IRProperty::SplitIncoreOrch}};

// -- Insert data-before-signal comm markers (runs last, before codegen) -------
//    After each local publishing write, a region system.cacheinvalid + GM
//    system.fence; after each opaque write (Submit / unregistered call), a
//    whole-GM system.cacheinvalid + fence; after each wait, a whole-GM
//    system.cacheinvalid (the notify needs nothing; remote writes are handled by
//    their codegen). Additive
//    statement insertion over already-lowered InCore IR; requires SplitIncoreOrch
//    (held throughout) and touches no other property.
inline const PassProperties kInsertCommFenceProperties{.required = {IRProperty::SplitIncoreOrch}};

}  // namespace pass
}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_TRANSFORMS_PASS_PROPERTIES_H_
