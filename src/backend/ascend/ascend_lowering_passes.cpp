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

#include "pypto/backend/ascend/ascend_lowering_passes.h"

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/lowering_options.h"
#include "pypto/ir/transforms/ir_property.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/passes.h"

namespace pypto::backend {

void PopulateAscendLoweringPasses(const Backend&, ir::PassPipeline& pipeline,
                                  const BackendLoweringOptions& options) {
  pipeline.AddPass(ir::pass::LowerCompositeOps());
  pipeline.AddPass(ir::pass::FlattenTileNdTo2D());
  // Rewrite `pl.NZ` tensors into pto-isa's blocked rank-5 form and
  // retarget their tile.load coordinates. Runs immediately after
  // FlattenTileNdTo2D so the destination tile is already the logical 2D
  // operand: blocking a still-ND-rank tile would leave a tile.load whose
  // annotation and argument ranks cannot both be printed. Flatten skips
  // its ND2NZ window collapse for NZ sources so the logical window is
  // still intact here.
  pipeline.AddPass(ir::pass::BlockNzTensorViews());
  // PTOAS v0.74 packs logical MX views. Keep alignment/offset proofs
  // in IR, but leave tensor shapes and windows in logical rank-2 form.
  pipeline.AddPass(ir::pass::LegalizeMxScaleTensorViews());
  // Expand non-native tile.cast (src,dst) pairs into shortest native
  // cast chains (e.g. A5 INT32→FP16 → INT32→FP32→FP16) before
  // AutoTileMatmulL0 may FIXPIPE-fold already-native f32→bf16/f16.
  pipeline.AddPass(ir::pass::LegalizeTileCast());
  pipeline.AddPass(ir::pass::AutoTileMatmulL0());
  pipeline.AddPass(ir::pass::CanonicalizeTileSlice());
  if (options.enable_fixpipe_store_cast) {
    pipeline.AddPass(ir::pass::FoldFixpipeStoreCast());
  }
  pipeline.AddPass(ir::pass::InferTileMemorySpace());
  pipeline.AddPass(ir::pass::InsertMxScaleAddr());
  pipeline.AddPass(ir::pass::ResolveBackendOpLayouts());
  // Preserve explicit AIV regions and localize boundary valid extents.
  // This compatibility-named pass rejects mixed function-level AUTO
  // splitting; compute shapes and addresses are authored per lane.
  pipeline.AddPass(ir::pass::LowerAutoVectorSplit());
  pipeline.AddPass(ir::pass::ExpandMixedKernel());
  pipeline.AddPass(ir::pass::InjectGMPipeBuffer());
  pipeline.AddPass(ir::pass::SplitVectorKernel());
  // Copy each cross-core tpop's split/pipe-id onto its matching tfree op so
  // codegen reads them from the op (no codegen-side tpop lookup table). Runs
  // right after SplitVectorKernel finalizes split on tpops and before
  // SkewCrossCorePipeline clones tpop/tfree pairs (so clones carry split).
  pipeline.AddPass(ir::pass::StampTfreeSplit());
  pipeline.AddPass(ir::pass::NormalizeReturnOrder());
  pipeline.AddPass(ir::pass::SkewCrossCorePipeline());
  // LowerPipelineToSlots multi-buffers what it can via MemRef slots (one
  // body, one N-slot allocation) and demotes those loops; every loop it
  // declines stays ForKind.Pipeline for LowerPipelineLoops to replicate.
  // Explicit software pipelining is opt-in under PYPTO; PTOAS retains
  // its same-iteration slot rotation. The default PYPTO path is unchanged.
  pipeline.AddPass(ir::pass::LowerPipelineToSlots());
  pipeline.AddPass(ir::pass::LowerPipelineLoops());
  pipeline.AddPass(ir::pass::CanonicalizeIOOrder());
  // MaterializeTensorStrides fills empty stride slots on every
  // TensorView with packed canonical strides (RFC #1300 §2.4).
  pipeline.AddPass(ir::pass::MaterializeTensorStrides());
  pipeline.AddPass(ir::pass::MaterializeSimtOutputs());
  pipeline.AddPass(ir::pass::SpecializeSimtHelpers());
  pipeline.AddPass(ir::pass::InitMemRef());
  // MaterializeSemanticAliases forces loop-carried / in-place buffers to
  // share one MemRef (semantics-required aliasing). It always runs; only
  // legacy opportunistic coalescing is skipped when DSA_RP or PTOAS owns
  // lifetime reuse.
  if (options.enable_buffer_ir) pipeline.AddPass(ir::pass::SelectBufferIRFunctions());
  pipeline.AddPass(ir::pass::MaterializeSemanticAliases());
  pipeline.AddPass(ir::pass::RunVerifier({ir::IRProperty::AccStorePhaseValid}));
  // MemoryReuse coalesces independent tile buffers by lifetime; on
  // Ascend910 split-AIV it also avoids the load + tpop_from_aic in-place
  // hazard so a separate legalisation pass is no longer needed.
  if (options.memory_planner == ir::MemoryPlanner::PyPTO) pipeline.AddPass(ir::pass::MemoryReuse());
  if (options.enable_buffer_ir) pipeline.AddPass(ir::pass::VerifyTileStorage());
  if (options.memory_planner != ir::MemoryPlanner::PtoAS) {
    pipeline.AddPass(ir::pass::AllocateMemoryAddr());
    if (options.enable_buffer_ir) pipeline.AddPass(ir::pass::VerifyTileStorage(true));
  }
  pipeline.AddPass(ir::pass::FoldNoOpReshape());
  pipeline.AddPass(ir::pass::FuseCreateAssembleToSlice());
  // Rewrite a managed collective written in a CHIP/L2 orchestration
  // body into one local builtin AIV task. It runs here,
  // before DeriveCallDirections, because the emitted call must get its
  // argument directions and TensorMap task edges derived like any
  // other kernel call — that is what orders compute -> collective ->
  // consume inside a single per-rank pipeline. HOST orchestrators are
  // untouched; they keep the per-device fan-out rail below.
  pipeline.AddPass(ir::pass::LowerL2TensorCollectives());
  // Guard dynamic launches before deriving directions and dependencies
  // so both branches participate in storage/task lineage analysis.
  pipeline.AddPass(ir::pass::LegalizeSpmdLaunches());
  pipeline.AddPass(ir::pass::DeriveCallDirections());
  pipeline.AddPass(ir::pass::AutoDeriveTaskDependencies(options.analyze_auto_scopes_for_deps));
  pipeline.AddPass(ir::pass::ExpandManualPhaseFence());
  // First normalize host allreduce calls that omit signal into the
  // explicit internal allreduce(data, signal, op=...) form. Then
  // trace pld.tensor.alloc_window_buffer -> pld.tensor.window ->
  // dispatch(device=r) / allreduce in each host_orch, materialize
  // WindowBuffer back-references on every DistributedTensorType view,
  // and wrap the host_orch body in nested CommDomainScopeStmts.
  // This sequence runs late, immediately before
  // LowerHostTensorCollectives, because host_orch is never
  // tile-lowered and the alloc/window/dispatch/allreduce chain is
  // still discoverable.
  pipeline.AddPass(ir::pass::SynthesizeAllReduceSignals());
  pipeline.AddPass(ir::pass::MaterializeCommDomainScopes());
  // Collapse redundant pld.system.make_session calls now that comm
  // domains are materialized, while the host dispatch chain built
  // above is still the layer about to be lowered away.
  pipeline.AddPass(ir::pass::MaterializeAsyncSessions());
  pipeline.AddPass(ir::pass::LowerHostTensorCollectives());
  pipeline.AddPass(ir::pass::MaterializeDistTensorCtx());
  pipeline.AddPass(ir::pass::Simplify());
  // Hoist each boundary scalar a Graph body derives out to its call
  // sites, and reject the graphs the host_build_graph runtime could not
  // record. Runs here because argument directions and cross-task edges
  // are already known, while scopes are not yet materialised around the
  // statements it moves.
  pipeline.AddPass(ir::pass::LegalizeGraphBoundary());
  // Insert explicit AUTO RuntimeScopeStmt nodes (function body + for/if
  // bodies) into Orchestration functions so codegen emits SIMPLER_SCOPE
  // 1:1 from the IR. Runs after the final Simplify and after every
  // rewriting transform, so none of them has to reason about the
  // inserted scope wrappers.
  pipeline.AddPass(ir::pass::MaterializeRuntimeScopes());
  // Classify each Orchestration ForStmt iter_arg as a trivial alias or a
  // materialised rebind carry (and size manual-scope TaskId array
  // carries), stamping the plan onto ForStmt.attrs. Runs after
  // MaterializeRuntimeScopes so the classified IR is exactly the IR
  // orchestration codegen lowers.
  pipeline.AddPass(ir::pass::ClassifyIterArgCarry());
  // Insert a whole-tensor system.cacheinvalid + GM system.fence between
  // each publishing write and the pld.system.notify that releases it
  // (data-before-signal, required by the latest PTOAS). Runs dead last,
  // after every statement-reordering pass, so the inserted ops stay
  // adjacent to their notify through codegen; additive InCore-only
  // insertion that touches no property.
  pipeline.AddPass(ir::pass::InsertCommFence());
  // Give every device-kernel valid_shape symbol that the kernel cannot
  // bind (not a physical tensor dim, not a scalar param) a leading
  // Scalar[INDEX] parameter, fed from the caller's actual valid extent.
  // Runs dead last: it only extends signatures and call arg lists, and
  // by here both are final, so no later pass has to account for the
  // appended parameter.
  pipeline.AddPass(ir::pass::MaterializeValidShapeSymbols());
  // Storage rewrites can retarget MemRef windows even when PTOAS assigns addresses.
  pipeline.AddPass(ir::pass::RunVerifier({ir::IRProperty::AccStorePhaseValid}));
  if (options.enable_buffer_ir) pipeline.AddPass(ir::pass::LowerTileToBuffer());
}

}  // namespace pypto::backend
