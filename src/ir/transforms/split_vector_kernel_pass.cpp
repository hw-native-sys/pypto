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

#include <algorithm>
#include <any>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/deep_clone_utils.h"
#include "pypto/ir/transforms/utils/loop_state_repair.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"
#include "pypto/ir/transforms/utils/split_axis_utils.h"
#include "pypto/ir/transforms/utils/spmd_launch_utils.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/utils/control_pipe.h"

namespace pypto {
namespace ir {

namespace {

using split_axis::InjectSubblockIdx;
using split_axis::ProcessStmts;
using split_axis::SplitDimension;
using split_axis::TileInfo;

bool RequiresNoSplitDualAivSync(const FunctionPtr& func) {
  return func != nullptr && func->func_type_ == FunctionType::AIV &&
         pypto::backend::BackendConfig::IsConfigured() &&
         pypto::ir::PassContext::CurrentBackend()
             ->RequireExtension<backend::AscendTargetSpec>()
             .kernel_abi.requires_no_split_dual_aiv_dispatch &&
         func->HasAttr(kAttrDualAivDispatch) && func->GetAttr<bool>(kAttrDualAivDispatch, false);
}

// ---------------------------------------------------------------------------
// Standalone (non-split_aiv) split lowering.
//
// Explicit regions reach this pass with authored per-lane shapes and a
// ``split_aiv`` marker, so their bodies pass through unchanged. Standalone
// AIV/AIC kernels without that marker still need per-lane halving and AIV
// subblock-index injection when their function attr or pipe ops request a split.
// This dedicated path uses the shared ``split_axis`` halving driver only for
// those standalone functions.
// ---------------------------------------------------------------------------

bool IsCrossCoreSplitOp(const OpPtr& op) {
  return IsOp(op, "tile.tpush_to_aiv") || IsOp(op, "tile.tpush_to_aic") || IsOp(op, "tile.tpop_from_aiv") ||
         IsOp(op, "tile.tpop_from_aic");
}

// The AUTHORED mode behind a cross-core op's split attribute. The odd codes
// (3 / 4) normalize to their even sibling: parity is a property of one tile's
// split-axis extent, not of the function's split mode, so two pipes of
// different parity in one function still agree on the mode.
std::optional<SplitMode> SplitModeFromInt(int split) {
  if (split == kSplitNone) return std::nullopt;
  if (!IsValidSplitCode(split)) {
    throw pypto::ValueError("SplitVectorKernel found invalid cross-core split attribute: " +
                            std::to_string(split));
  }
  return SplitModeFromSplitCode(split);
}

// Infer the split mode from the function body's cross-core pipe ops. All
// split-carrying pipe ops in one function must agree on the mode.
class CrossCoreSplitCollector : public IRVisitor {
 public:
  [[nodiscard]] std::optional<SplitMode> GetInferredMode() const { return inferred_mode_; }
  [[nodiscard]] bool HasFixpipe() const { return has_fixpipe_; }
  [[nodiscard]] bool NeedsControlLaneOne() const { return needs_control_lane_one_; }
  [[nodiscard]] bool HasRowSplitGmEntry() const { return has_row_split_gm_entry_; }
  [[nodiscard]] bool HasUnsplitTileTransfer() const { return has_unsplit_tile_transfer_; }

 protected:
  void VisitStmt_(const AssignStmtPtr& op) override {
    ConsiderCall(As<Call>(op->value_));
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const EvalStmtPtr& op) override {
    ConsiderCall(As<Call>(op->expr_));
    IRVisitor::VisitStmt_(op);
  }

 private:
  std::optional<SplitMode> inferred_mode_;
  bool has_fixpipe_ = false;
  bool has_row_split_gm_entry_ = false;
  bool has_unsplit_tile_transfer_ = false;
  bool needs_control_lane_one_ = false;

  void ConsiderCall(const CallPtr& call) {
    if (call && IsOp(call, "system.aiv_initialize_ctrl_pipe")) {
      needs_control_lane_one_ |= call->GetKwarg<std::string>("aivs") != "aiv0";
      return;
    }
    has_fixpipe_ |= call && call->HasKwarg("acc_push_epilogue");
    if (op_predicates::IsGmFifoEntryOp(call)) {
      has_row_split_gm_entry_ |= call->GetKwarg<int>("split", 0) == 1;
      return;
    }
    if (!call || !call->op_ || !IsCrossCoreSplitOp(call->op_)) return;

    auto mode = SplitModeFromInt(call->GetKwarg<int>("split", 0));
    if (!mode.has_value()) {
      has_unsplit_tile_transfer_ = true;
      return;
    }

    if (!inferred_mode_.has_value()) {
      inferred_mode_ = mode;
      return;
    }

    if (inferred_mode_.value() != mode.value()) {
      throw pypto::ValueError("SplitVectorKernel found conflicting cross-core split modes in function body");
    }
  }
};

// Resolve the split mode for a standalone function: an explicit function
// ``split`` attr takes precedence (and must not conflict with any pipe-op
// inferred mode); otherwise the pipe-op inferred mode is used.
std::optional<SplitMode> ResolveSplitMode(const FunctionPtr& func, const CrossCoreSplitCollector& collector) {
  auto inferred_mode = collector.GetInferredMode();

  auto func_split_mode = func->GetSplitMode();
  if (func_split_mode.has_value() && func_split_mode.value() != SplitMode::None) {
    if (inferred_mode.has_value() && inferred_mode.value() != func_split_mode.value()) {
      throw pypto::ValueError("SplitVectorKernel found conflicting function split and cross-core op split");
    }
    inferred_mode = func_split_mode;
  }

  CHECK_SPAN(!inferred_mode || !collector.HasFixpipe(), func->span_)
      << "Structured Fixpipe requires an unsplit standalone kernel. Use separate kernels for split "
         "transfers.";
  CHECK_SPAN(!inferred_mode || !collector.HasRowSplitGmEntry(), func->span_)
      << "Row-split GM FIFO entries already use lane-local shapes. Use explicit split_aiv for a kernel "
         "that also splits Tile transfers";
  return inferred_mode;
}

std::vector<std::pair<std::string, std::any>> WithSplitAttrs(const FunctionPtr& func, SplitMode mode,
                                                             bool is_aiv) {
  auto attrs = func->attrs_;
  attrs.erase(
      std::remove_if(attrs.begin(), attrs.end(),
                     [](const auto& kv) { return kv.first == "split" || kv.first == kAttrDualAivDispatch; }),
      attrs.end());
  if (mode != SplitMode::None) {
    attrs.emplace_back("split", static_cast<int>(mode));
    // AIV functions with a non-None split mode require dual-AIV dispatch at
    // codegen. Stamp the attribute here so codegen reads it directly instead
    // of re-deriving from SplitMode.
    if (is_aiv) {
      attrs.emplace_back(kAttrDualAivDispatch, true);
    }
  }
  return attrs;
}

TypePtr WithZeroValidShape(const TypePtr& type, const Span& span) {
  auto tt = std::dynamic_pointer_cast<const TileType>(type);
  if (!tt) return type;

  TileView tile_view = tile_view_semantics::GetEffectiveTileView(*tt);
  tile_view.valid_shape.clear();
  tile_view.valid_shape.reserve(tt->shape_.size());
  for (size_t i = 0; i < tt->shape_.size(); ++i) {
    tile_view.valid_shape.push_back(MakeIndexConst(0, span));
  }

  return std::make_shared<TileType>(tt->shape_, tt->dtype_, tt->memref_, std::move(tile_view),
                                    tt->memory_space_);
}

using ExprReplacementMap = std::unordered_map<const Var*, ExprPtr>;

ExprPtr SubstituteExprIfNeeded(const ExprPtr& expr, const ExprReplacementMap& replacements) {
  if (replacements.empty() || !expr) return expr;
  return transform_utils::Substitute(expr, replacements);
}

StmtPtr SubstituteStmtIfNeeded(const StmtPtr& stmt, const ExprReplacementMap& replacements) {
  if (replacements.empty() || !stmt) return stmt;
  return transform_utils::Substitute(stmt, replacements);
}

CallPtr RebuildLane1CallWithZeroValidShape(const CallPtr& call, const ExprReplacementMap& replacements) {
  auto replay_type = SubstituteExprIfNeeded(call, replacements)->GetType();
  std::vector<ExprPtr> new_args;
  new_args.reserve(call->args_.size());
  bool args_changed = false;
  for (const auto& arg : call->args_) {
    auto new_arg = SubstituteExprIfNeeded(arg, replacements);
    args_changed = args_changed || (new_arg != arg);
    new_args.push_back(new_arg);
  }

  if (IsOp(call, "tile.load") && new_args.size() >= 3) {
    auto new_type = WithZeroValidShape(replay_type, call->span_);
    auto tile_type = std::dynamic_pointer_cast<const TileType>(new_type);
    if (!tile_type) return call;

    std::vector<std::pair<std::string, std::any>> kwargs;
    kwargs.emplace_back("dtype", tile_type->dtype_);
    if (const auto& memory_space = tile_type->memory_space_) {
      kwargs.emplace_back("target_memory", *memory_space);
    }

    auto create_op = OpRegistry::GetInstance().GetOp("tile.create");
    return std::make_shared<Call>(create_op, std::vector<ExprPtr>{new_args[2]}, std::move(kwargs), new_type,
                                  call->span_);
  } else if (IsOp(call, "tile.slice") && new_args.size() >= 3) {
    // tile.slice is a pure view with no cross-core sync side effect, so in the
    // replay lane we only need an empty tile of the slice's result shape for the
    // downstream consumer to run as a no-op. Materialize it as tile.create (like
    // the tile.load case above) rather than a zero-valid subview: forcing the
    // slice's explicit valid_shape to a ConstInt 0 yields a *static* v_row=0,
    // v_col=0 subview. PTOAS accepts that, but pto-isa's Tile::GetValidRow /
    // GetValidCol have overloads only for a static mask > 0 or DYNAMIC — never
    // 0 — so ccec cannot compile the static-zero subview (gh#1649). A
    // tile.create renders with dynamic valid (runtime 0) and compiles cleanly,
    // matching how the sibling non-subview replay tiles behave.
    auto new_type = WithZeroValidShape(replay_type, call->span_);
    auto tile_type = std::dynamic_pointer_cast<const TileType>(new_type);
    INTERNAL_CHECK_SPAN(tile_type != nullptr, call->span_)
        << "Internal error: tile.slice must produce a TileType, but got "
        << (new_type ? new_type->TypeName() : "null");

    std::vector<std::pair<std::string, std::any>> kwargs;
    kwargs.emplace_back("dtype", tile_type->dtype_);
    if (const auto& memory_space = tile_type->memory_space_) {
      kwargs.emplace_back("target_memory", *memory_space);
    }

    auto create_op = OpRegistry::GetInstance().GetOp("tile.create");
    return std::make_shared<Call>(create_op, std::vector<ExprPtr>{new_args[1]}, std::move(kwargs), new_type,
                                  call->span_);
  } else if (IsOp(call, "tile.transpose") || IsOp(call, "tile.fmods") || IsOp(call, "tile.rems") ||
             IsOp(call, "tile.row_max") || IsOp(call, "tile.row_min") || IsOp(call, "tile.row_sum") ||
             IsOp(call, "tile.row_prod")) {
    // Metadata-only reshape/reinterpret/transpose views use the generic rebuild
    // below: they must keep aliasing FIFO storage, even when their valid area is
    // empty. Replacing them with tile.create allocates a full discarded payload.
    // tile.transpose lowers to a pto-isa op that hangs the AICore (507018) when
    // every operand is a zero-valid replay tile — the same static/zero-valid
    // hazard gh#1649 hit for subview slices. The replay result is discarded, so
    // emit an empty tile of the result shape instead of running the transpose.
    // Scalar remainder and row reductions also require positive valid extents
    // on A2/A3. Their results are discarded on this lane; materializing an empty
    // result preserves the downstream pipe handshakes without executing an
    // instruction with an invalid input shape.
    auto new_type = WithZeroValidShape(replay_type, call->span_);
    auto tile_type = std::dynamic_pointer_cast<const TileType>(new_type);
    // Fail loud (like the tile.slice branch) rather than silently fall through to
    // the generic rebuild below, which would replay the hang-prone transpose.
    INTERNAL_CHECK_SPAN(tile_type != nullptr, call->span_)
        << "Internal error: " << call->op_->name_ << " must produce a TileType, but got "
        << (new_type ? new_type->TypeName() : "null");
    std::vector<ExprPtr> shape_elems(tile_type->shape_.begin(), tile_type->shape_.end());
    auto shape_tuple = std::make_shared<MakeTuple>(std::move(shape_elems), call->span_);
    std::vector<std::pair<std::string, std::any>> kwargs;
    kwargs.emplace_back("dtype", tile_type->dtype_);
    if (const auto& memory_space = tile_type->memory_space_) {
      kwargs.emplace_back("target_memory", *memory_space);
    }
    auto create_op = OpRegistry::GetInstance().GetOp("tile.create");
    return std::make_shared<Call>(create_op, std::vector<ExprPtr>{shape_tuple}, std::move(kwargs), new_type,
                                  call->span_);
  } else if (IsOp(call, "tile.set_validshape") && new_args.size() == 3) {
    new_args[1] = MakeIndexConst(0, call->span_);
    new_args[2] = MakeIndexConst(0, call->span_);
    args_changed = true;
  }

  auto new_type = WithZeroValidShape(replay_type, call->span_);
  bool type_changed = new_type != call->GetType();
  if (!args_changed && !type_changed) return call;
  return std::make_shared<Call>(call->op_, std::move(new_args), call->kwargs_, new_type, call->span_);
}

bool IsNoSplitSharedPipeSetupCall(const CallPtr& call) {
  if (!call || !call->op_) return false;
  return IsControlPipeInit(call->op_) || IsOp(call, "system.reserve_buffer") ||
         IsOp(call, "system.import_peer_buffer") || IsOp(call, "system.aiv_initialize_pipe") ||
         IsOp(call, "system.aic_initialize_pipe");
}

struct NoSplitSharedPrefix {
  std::vector<StmtPtr> shared_setup_stmts;
  std::vector<StmtPtr> branch_stmts;
};

NoSplitSharedPrefix SplitNoSplitSharedPipeSetupPrefix(const std::vector<StmtPtr>& stmts) {
  NoSplitSharedPrefix result;
  std::unordered_set<const Var*> setup_values;
  size_t prefix_len = 0;
  while (prefix_len < stmts.size()) {
    const auto assign = As<AssignStmt>(stmts[prefix_len]);
    const auto alias = assign ? AsVarLike(assign->value_) : nullptr;
    const auto call = transform_utils::GetCallFromStmt(stmts[prefix_len]);
    if (!IsNoSplitSharedPipeSetupCall(call) && !setup_values.count(alias.get())) break;
    if (assign) setup_values.insert(assign->var_.get());
    result.shared_setup_stmts.push_back(stmts[prefix_len]);
    ++prefix_len;
  }
  result.branch_stmts.insert(result.branch_stmts.end(),
                             stmts.begin() + static_cast<std::ptrdiff_t>(prefix_len), stmts.end());
  return result;
}

TypePtr Lane1LoopVarType(const TypePtr& original_type, const ExprPtr& init_value) {
  if (!std::dynamic_pointer_cast<const TileType>(original_type) || !init_value) {
    return original_type;
  }
  auto init_type = init_value->GetType();
  if (std::dynamic_pointer_cast<const TileType>(init_type)) {
    return init_type;
  }
  return original_type;
}

std::vector<IterArgPtr> RebuildLane1LoopIterArgs(const std::vector<IterArgPtr>& iter_args,
                                                 const ExprReplacementMap& entry_replacements,
                                                 ExprReplacementMap& scoped_replacements) {
  std::vector<IterArgPtr> new_iter_args;
  new_iter_args.reserve(iter_args.size());

  for (const auto& iter_arg : iter_args) {
    auto new_init = SubstituteExprIfNeeded(iter_arg->initValue_, entry_replacements);
    auto new_type = Lane1LoopVarType(iter_arg->GetType(), new_init);
    if (new_init != iter_arg->initValue_ || new_type != iter_arg->GetType()) {
      auto new_iter_arg =
          std::make_shared<IterArg>(iter_arg->name_hint_, new_type, new_init, iter_arg->span_);
      scoped_replacements[iter_arg.get()] = new_iter_arg;
      new_iter_args.push_back(new_iter_arg);
    } else {
      new_iter_args.push_back(iter_arg);
    }
  }

  return new_iter_args;
}

std::vector<VarPtr> RebuildLane1LoopReturnVars(const std::vector<VarPtr>& return_vars,
                                               const std::vector<IterArgPtr>& iter_args,
                                               ExprReplacementMap& replacements) {
  INTERNAL_CHECK(return_vars.size() == iter_args.size())
      << "Internal error: return_vars and iter_args sizes must match";

  std::vector<VarPtr> new_return_vars;
  new_return_vars.reserve(return_vars.size());

  for (size_t i = 0; i < return_vars.size(); ++i) {
    const auto& return_var = return_vars[i];
    auto new_type = return_var->GetType();
    if (i < iter_args.size()) {
      new_type = Lane1LoopVarType(return_var->GetType(), iter_args[i]);
    }
    if (new_type != return_var->GetType()) {
      auto new_return_var = std::make_shared<Var>(return_var->name_hint_, new_type, return_var->span_);
      replacements[return_var.get()] = new_return_var;
      new_return_vars.push_back(new_return_var);
    } else {
      new_return_vars.push_back(return_var);
    }
  }

  return new_return_vars;
}

ControlFlowBodyPtr RebuildReplayBody(const ControlFlowBodyPtr& body, std::vector<StmtPtr> stmts,
                                     const ExprReplacementMap& replacements) {
  auto values = body->yield_values_;
  for (auto& value : values) value = SubstituteExprIfNeeded(value, replacements);
  return body->WithStmts(std::move(stmts))->WithYieldValues(std::move(values));
}

// Store bypass can expose different destination shapes at a conditional join.
// Keep the original tensor contract using metadata-only views of those buffers;
// the empty replay lane never writes through them.
ControlFlowBodyPtr NormalizeLane1TensorYields(const ControlFlowBodyPtr& body,
                                              const std::vector<VarPtr>& return_vars) {
  auto values = body->yield_values_;
  std::vector<StmtPtr> stmts;
  for (size_t i = 0; i < return_vars.size(); ++i) {
    const auto& value = values[i];
    auto target = AsTensorTypeLike(return_vars[i]->GetType());
    if (!target || structural_equal(target, value->GetType())) continue;

    auto view = target->tensor_view_.value_or(TensorView{});
    if (view.stride.empty()) {
      view.stride = tensor_view_semantics::BuildLogicalStridesFromLayout(target->shape_, view.layout);
    }
    TypePtr view_type;
    if (auto distributed = As<DistributedTensorType>(target)) {
      auto new_type = MutableCopy(distributed);
      new_type->tensor_view_ = view;
      view_type = new_type;
    } else {
      auto new_type = MutableCopy(target);
      new_type->tensor_view_ = view;
      view_type = new_type;
    }
    std::vector<ExprPtr> args{value, std::make_shared<MakeTuple>(target->shape_, body->yield_span_)};
    if (!view.valid_shape.empty()) {
      args.push_back(std::make_shared<MakeTuple>(view.valid_shape, body->yield_span_));
    }
    auto call = std::make_shared<Call>(OpRegistry::GetInstance().GetOp("tensor.view"), std::move(args),
                                       std::vector<std::pair<std::string, std::any>>{{"layout", view.layout}},
                                       view_type, body->yield_span_);
    auto alias =
        std::make_shared<Var>(return_vars[i]->name_hint_ + "_replay_view", view_type, body->yield_span_);
    stmts.push_back(std::make_shared<AssignStmt>(alias, call, body->yield_span_));
    values[i] = alias;
  }
  if (stmts.empty()) return body;
  return transform_utils::AppendInTrailingScope(body, stmts)->WithYieldValues(std::move(values));
}

// Lane 1 still needs to replay cross-core handshakes so Ascend910 GM-backed
// pipes stay balanced. Tile-producing replay work is forced to static
// valid_shape=0, letting PTO ops run as empty tiles while preserving the tpush /
// tpop / tfree synchronization protocol. The only visible side effects we
// intentionally suppress are tile.store writes and their SSA results.
std::vector<StmtPtr> BuildNoSplitLane1ReplayStmts(const std::vector<StmtPtr>& stmts,
                                                  ExprReplacementMap& replacements) {
  std::vector<StmtPtr> result;
  result.reserve(stmts.size());

  for (const auto& stmt : stmts) {
    if (auto assign = std::dynamic_pointer_cast<const AssignStmt>(stmt)) {
      auto call = std::dynamic_pointer_cast<const Call>(assign->value_);
      if (!call || !call->op_) {
        // Aliases must inherit the replay value's type, including the empty
        // tile view introduced on lane 1, and propagate it to later uses.
        auto new_value = SubstituteExprIfNeeded(assign->value_, replacements);
        auto new_var =
            std::make_shared<Var>(assign->var_->name_hint_, new_value->GetType(), assign->var_->span_);
        replacements[assign->var_.get()] = new_var;
        result.push_back(std::make_shared<AssignStmt>(new_var, new_value, assign->span_));
        continue;
      }

      if (IsOp(call, "tile.store") && call->args_.size() >= 3) {
        auto passthrough = SubstituteExprIfNeeded(call->args_[2], replacements);
        replacements[assign->var_.get()] = passthrough;
        // The store result may use callee-local shape symbols while the
        // destination uses caller-local symbols. The bypass takes its type
        // from the actual destination, rather than the removed store call.
        auto new_var =
            std::make_shared<Var>(assign->var_->name_hint_, passthrough->GetType(), assign->var_->span_);
        result.push_back(std::make_shared<AssignStmt>(new_var, passthrough, assign->span_));
        continue;
      }

      auto new_value = RebuildLane1CallWithZeroValidShape(call, replacements);
      if (As<TileType>(new_value->GetType()) || new_value->GetType() != assign->var_->GetType()) {
        auto new_var =
            std::make_shared<Var>(assign->var_->name_hint_, new_value->GetType(), assign->var_->span_);
        replacements[assign->var_.get()] = new_var;
        result.push_back(std::make_shared<AssignStmt>(new_var, new_value, assign->span_));
      } else {
        result.push_back(std::make_shared<AssignStmt>(assign->var_, new_value, assign->span_));
      }
      continue;
    }

    if (auto eval = std::dynamic_pointer_cast<const EvalStmt>(stmt)) {
      auto call = std::dynamic_pointer_cast<const Call>(eval->expr_);
      if (!call || !call->op_) {
        result.push_back(SubstituteStmtIfNeeded(stmt, replacements));
        continue;
      }

      if (IsOp(call, "tile.store")) {
        continue;
      }

      auto new_expr = RebuildLane1CallWithZeroValidShape(call, replacements);
      result.push_back(std::make_shared<EvalStmt>(new_expr, eval->span_));
      continue;
    }

    if (auto loop = As<LoopStmt>(stmt)) {
      auto loop_replacements = replacements;
      auto new_iter_args = RebuildLane1LoopIterArgs(loop->iter_args_, replacements, loop_replacements);
      auto new_return_vars = RebuildLane1LoopReturnVars(loop->return_vars_, new_iter_args, replacements);
      auto new_body_stmts = BuildNoSplitLane1ReplayStmts(loop->body_->stmts_->stmts_, loop_replacements);

      std::shared_ptr<LoopStmt> replay;
      if (auto for_stmt = As<ForStmt>(loop)) {
        auto new_for = MutableCopy(for_stmt);
        new_for->start_ = SubstituteExprIfNeeded(for_stmt->start_, replacements);
        new_for->stop_ = SubstituteExprIfNeeded(for_stmt->stop_, replacements);
        new_for->step_ = SubstituteExprIfNeeded(for_stmt->step_, replacements);
        replay = std::move(new_for);
      } else {
        auto new_while = MutableCopy(As<WhileStmt>(loop));
        new_while->condition_ = SubstituteExprIfNeeded(new_while->condition_, loop_replacements);
        replay = std::move(new_while);
      }
      replay->iter_args_ = std::move(new_iter_args);
      replay->body_ = RebuildReplayBody(loop->body_, std::move(new_body_stmts), loop_replacements);
      replay->return_vars_ = std::move(new_return_vars);
      result.push_back(std::move(replay));
      continue;
    }

    if (auto if_stmt = std::dynamic_pointer_cast<const IfStmt>(stmt)) {
      auto then_replacements = replacements;
      auto new_then_stmts =
          BuildNoSplitLane1ReplayStmts(if_stmt->then_body_->stmts_->stmts_, then_replacements);
      auto new_else = if_stmt->else_body_;
      if (const auto& else_body = if_stmt->else_body_) {
        auto else_replacements = replacements;
        auto new_else_stmts = BuildNoSplitLane1ReplayStmts(else_body->stmts_->stmts_, else_replacements);
        new_else = RebuildReplayBody(if_stmt->else_body_, std::move(new_else_stmts), else_replacements);
      }
      auto new_if = MutableCopy(if_stmt);
      new_if->condition_ = SubstituteExprIfNeeded(if_stmt->condition_, replacements);
      new_if->then_body_ =
          RebuildReplayBody(if_stmt->then_body_, std::move(new_then_stmts), then_replacements);
      new_if->else_body_ = new_else;
      if (!if_stmt->return_vars_.empty()) {
        auto then_yield = new_if->then_body_;
        auto else_yield = new_else ? new_else : nullptr;
        INTERNAL_CHECK_SPAN(then_yield && else_yield, if_stmt->span_)
            << "Internal error: replay IfStmt results require yields in both branches";
        INTERNAL_CHECK_SPAN(then_yield->yield_values_.size() == if_stmt->return_vars_.size() &&
                                else_yield->yield_values_.size() == if_stmt->return_vars_.size(),
                            if_stmt->span_)
            << "Internal error: replay IfStmt yield arity must match its results";
        for (size_t i = 0; i < if_stmt->return_vars_.size(); ++i) {
          const auto& original = if_stmt->return_vars_[i];
          // The original result already describes the branch join. Yielded
          // tiles may have distinct padding/layout metadata, so copying one
          // branch or requiring full structural equality is not valid here.
          // Shape/view expressions must use replay-local scalar definitions
          // before zeroing tile validity or normalizing tensor destinations.
          auto type =
              WithZeroValidShape(SubstituteExprIfNeeded(original, replacements)->GetType(), original->span_);
          // Identical tensor yields already have a compatible join. Retain
          // their actual destination type and backing view; materializing a
          // separate view in each branch would break in-place codegen.
          if (AsTensorTypeLike(type) && structural_equal(then_yield->yield_values_[i]->GetType(),
                                                         else_yield->yield_values_[i]->GetType())) {
            type = then_yield->yield_values_[i]->GetType();
          }
          if (type != original->GetType()) {
            auto replacement = std::make_shared<Var>(original->name_hint_, type, original->span_);
            new_if->return_vars_[i] = replacement;
            replacements[original.get()] = replacement;
          }
        }
        new_if->then_body_ = NormalizeLane1TensorYields(new_if->then_body_, new_if->return_vars_);
        if (new_else) {
          new_if->else_body_ = NormalizeLane1TensorYields(new_else, new_if->return_vars_);
        }
      }
      result.push_back(new_if);
      continue;
    }

    result.push_back(SubstituteStmtIfNeeded(stmt, replacements));
  }

  return result;
}

// Halve a standalone (non-split_aiv) AIV/AIC function in place along the split
// axis: inject get_subblock_idx (AIV only), route every leaf statement through
// the shared split_axis halving driver, re-localize offsets via the final
// Substitute, and stamp split (+ dual_aiv_dispatch for AIV). The body already
// carries explicit tpush/tpop boundaries; no shard/gather synthesis is needed.
FunctionPtr ProcessStandaloneSplitFunction(const FunctionPtr& func, SplitMode mode) {
  if (mode == SplitMode::None) return func;
  int split_dim = SplitDimension(mode);
  bool is_aiv = (func->func_type_ == FunctionType::AIV);

  std::unordered_map<const Var*, TileInfo> tile_vars;
  std::unordered_map<const Var*, VarPtr> var_replacements;
  std::vector<VarPtr> new_params;
  new_params.reserve(func->params_.size());
  for (const auto& param : func->params_) {
    auto new_param = std::make_shared<Var>(param->name_hint_, param->GetType(), param->span_);
    new_params.push_back(new_param);
    var_replacements[param.get()] = new_param;
  }

  auto injected = InjectSubblockIdx(func, is_aiv);

  auto new_stmts = ProcessStmts(injected.body_stmts, mode, split_dim, tile_vars, is_aiv,
                                injected.subblock_idx_expr, var_replacements);
  StmtPtr new_body =
      (new_stmts.size() == 1) ? new_stmts[0] : std::make_shared<SeqStmts>(new_stmts, func->span_);
  if (!var_replacements.empty()) {
    new_body = transform_utils::Substitute(new_body, var_replacements);
  }
  auto [cloned_body, clone_map_unused] = DeepClone(new_body);
  (void)clone_map_unused;

  auto new_func = MutableCopy(func);
  new_func->params_ = new_params;
  new_func->body_ = cloned_body;
  new_func->attrs_ = WithSplitAttrs(func, mode, is_aiv);
  return new_func;
}

FunctionPtr ProcessNoSplitDualAivFunction(const FunctionPtr& func) {
  // Plain INTERNAL_CHECK: RequiresNoSplitDualAivSync short-circuits on null
  // func, so func->span_ would dereference null in the failure path.
  INTERNAL_CHECK(RequiresNoSplitDualAivSync(func))
      << "Internal error: ProcessNoSplitDualAivFunction requires dual-dispatch AIV marker";

  // The signature is unchanged. Retain its parameter identities so shapes in
  // parameter and return types keep referring to their scalar definitions.
  auto injected = InjectSubblockIdx(func, /*is_aiv=*/true);
  INTERNAL_CHECK(!injected.body_stmts.empty())
      << "Internal error: dual-dispatch no-split AIV body must contain injected subblock_idx";
  std::vector<StmtPtr> guarded_stmts(injected.body_stmts.begin() + 1, injected.body_stmts.end());
  auto hoisted_prefix = SplitNoSplitSharedPipeSetupPrefix(guarded_stmts);
  auto lane0_body =
      std::make_shared<ControlFlowBody>(hoisted_prefix.branch_stmts, std::vector<ExprPtr>{}, func->span_);

  ExprReplacementMap lane1_replacements;
  auto lane1_stmts = BuildNoSplitLane1ReplayStmts(hoisted_prefix.branch_stmts, lane1_replacements);
  ControlFlowBodyPtr lane1_body =
      std::make_shared<ControlFlowBody>(std::move(lane1_stmts), std::vector<ExprPtr>{}, func->span_);
  auto [lane1_cloned_body, lane1_clone_map_unused] = DeepClone(lane1_body);
  (void)lane1_clone_map_unused;
  lane1_body = lane1_cloned_body;

  auto zero = std::make_shared<ConstInt>(0, DataType::INDEX, func->span_);
  auto lane0_cond = MakeEq(injected.subblock_idx_expr, zero, func->span_);
  auto branch_stmt =
      std::make_shared<IfStmt>(lane0_cond, lane0_body, lane1_body, std::vector<VarPtr>{}, func->span_);

  std::vector<StmtPtr> new_body_stmts{injected.body_stmts.front()};
  new_body_stmts.insert(new_body_stmts.end(), hoisted_prefix.shared_setup_stmts.begin(),
                        hoisted_prefix.shared_setup_stmts.end());
  new_body_stmts.push_back(branch_stmt);
  StmtPtr new_body = loop_repair::MakeBody(new_body_stmts, func->span_);
  auto [cloned_body, clone_map_unused] = DeepClone(new_body);
  (void)clone_map_unused;

  auto new_func = MutableCopy(func);
  new_func->body_ = cloned_body;
  return new_func;
}

// Classify which AIV functions belong to mixed (AIC+AIV) Groups versus
// non-mixed callers (standalone Spmd, Orchestration, Graph, InCore, AIV-only
// Group). A mixed Group launches a cluster so its hard vector barriers require
// both AIV lanes; a function shared with a non-mixed caller must have been
// isolated into a Group-private adapter by ExpandMixedKernel first.
struct VectorMembership {
  std::unordered_set<const Function*> mixed_group_members;
  std::unordered_set<const Function*> non_mixed_callees;
};

VectorMembership ClassifyVectorMembership(const ProgramPtr& program) {
  VectorMembership result;
  for (const auto& [name, fn] : program->functions_) {
    if (!fn || !fn->body_) continue;
    const auto callees = DirectCallees(fn, program);
    const bool is_mixed_group = fn->func_type_ == FunctionType::Group &&
                                std::any_of(callees.begin(), callees.end(), [](const auto& callee) {
                                  return callee->func_type_ == FunctionType::AIC;
                                });
    auto& target = is_mixed_group ? result.mixed_group_members : result.non_mixed_callees;
    for (const auto& callee : callees) {
      if (callee->func_type_ == FunctionType::AIV) target.insert(callee.get());
    }
  }
  return result;
}

// A pure C2V pipe needs both lanes for initialization even without a barrier.
// A V2C transfer on any pipe ID rules out this setup-only dispatch.
bool NeedsNativeC2VSetup(const NoSplitSharedPrefix& prefix, const std::vector<StmtPtr>& stmts) {
  bool has_c2v_init = false;
  for (const auto& stmt : prefix.shared_setup_stmts) {
    const auto call = transform_utils::GetCallFromStmt(stmt);
    if (!IsOp(call, "system.aiv_initialize_pipe")) continue;
    if (call->GetKwarg<int>("dir_mask", 0) != core_affinity::kDirMaskC2V) return false;
    has_c2v_init = true;
  }
  if (!has_c2v_init) return false;
  cross_core_pipe::CrossCorePipes pipes;
  cross_core_pipe::CollectCrossCorePipeMetadata(stmts, pipes);
  const auto has_v2c = [](const auto& pipe) { return pipe.second.v2c.has_ops; };
  return std::none_of(pipes.begin(), pipes.end(), has_v2c);
}

bool IsLaneControlCall(const CallPtr& call) {
  return IsOp(call, "tile.get_subblock_idx") || IsOp(call, "buffer.get_subblock_idx") ||
         IsOp(call, "tensor.get_subblock_idx");
}

bool IsUniformBlockQueryCall(const CallPtr& call) {
  return IsOp(call, "tile.get_block_idx") || IsOp(call, "tile.get_block_num") ||
         IsOp(call, "buffer.get_block_idx") || IsOp(call, "buffer.get_block_num") ||
         IsOp(call, "tensor.get_block_idx") || IsOp(call, "tensor.get_block_num");
}

// Single O(N) pre-scan over an AIV function body collecting:
//  - authored lane-control calls (`get_subblock_idx`),
//  - hard vector barrier count and every enclosing Stmt* whose subtree holds one,
//  - ReturnStmt count (to reject early returns),
//  - loops targeted directly by a BreakStmt or ContinueStmt.
class HardBarrierAnalysis : public IRVisitor {
 public:
  bool lane_control = false;
  size_t barriers = 0;
  size_t returns = 0;
  std::unordered_set<const Stmt*> stmts_with_barriers;
  std::unordered_set<const LoopStmt*> loops_with_early_exit;

  void VisitStmt(const StmtPtr& stmt) override {
    if (!stmt) return;
    const size_t before = barriers;
    IRVisitor::VisitStmt(stmt);
    if (barriers > before) stmts_with_barriers.insert(stmt.get());
  }

 protected:
  void VisitExpr_(const CallPtr& call) override {
    if (IsLaneControlCall(call)) lane_control = true;
    if (core_affinity::IsHardVectorBarrier(call)) ++barriers;
    IRVisitor::VisitExpr_(call);
  }

  void VisitStmt_(const ReturnStmtPtr& stmt) override {
    ++returns;
    IRVisitor::VisitStmt_(stmt);
  }

  void VisitStmt_(const ForStmtPtr& stmt) override {
    active_loops_.push_back(stmt.get());
    IRVisitor::VisitStmt_(stmt);
    active_loops_.pop_back();
  }

  void VisitStmt_(const WhileStmtPtr& stmt) override {
    active_loops_.push_back(stmt.get());
    IRVisitor::VisitStmt_(stmt);
    active_loops_.pop_back();
  }

  void VisitStmt_(const BreakStmtPtr& stmt) override {
    if (!active_loops_.empty()) loops_with_early_exit.insert(active_loops_.back());
    IRVisitor::VisitStmt_(stmt);
  }

  void VisitStmt_(const ContinueStmtPtr& stmt) override {
    if (!active_loops_.empty()) loops_with_early_exit.insert(active_loops_.back());
    IRVisitor::VisitStmt_(stmt);
  }

 private:
  std::vector<const LoopStmt*> active_loops_;
};

// Pure scalar expressions that evaluate identically on AIV0 and AIV1 within
// the same cluster without touching tiles, FIFOs, or GM state.
bool IsPureUniformScalarExpr(const ExprPtr& expr, const std::unordered_set<const Var*>& uniform_vars) {
  if (!expr || !As<ScalarType>(expr->GetType())) return false;
  if (As<ConstInt>(expr) || As<ConstFloat>(expr) || As<ConstBool>(expr)) return true;
  if (auto var = AsVarLike(expr)) return uniform_vars.count(var.get()) != 0;
  if (auto bin = As<BinaryExpr>(expr)) {
    return IsPureUniformScalarExpr(bin->left_, uniform_vars) &&
           IsPureUniformScalarExpr(bin->right_, uniform_vars);
  }
  if (auto un = As<UnaryExpr>(expr)) {
    return IsPureUniformScalarExpr(un->operand_, uniform_vars);
  }
  if (auto call = As<Call>(expr)) {
    return IsUniformBlockQueryCall(call) && call->args_.empty();
  }
  return false;
}

void CollectExprVarUses(const ExprPtr& expr, std::unordered_set<const Var*>& out) {
  if (!expr) return;
  var_collectors::VarDefUseCollector collector;
  collector.VisitExpr(expr);
  out.insert(collector.var_uses.begin(), collector.var_uses.end());
}

struct SkeletonBlockResult {
  std::vector<StmtPtr> stmts;
  std::unordered_set<const Var*> free_vars;
};

constexpr const char* kUnsupportedBarrierControlMessage =
    "Hard syncall in an unsplit mixed kernel requires either top-level barriers or uniform "
    "scalar/block-indexed For/If control flow without early returns, break/continue, while loops, "
    "or lane-dependent control. Move the barrier out of non-uniform control flow, split the payload "
    "with pl.split_aiv (UP_DOWN/LEFT_RIGHT), or author explicit dual-lane control.";

SkeletonBlockResult BuildAiv1BarrierSkeletonBlock(const std::vector<StmtPtr>& stmts,
                                                  const HardBarrierAnalysis& analysis,
                                                  const std::unordered_set<const Var*>& incoming_uniform,
                                                  size_t& kept_barriers) {
  struct Candidate {
    StmtPtr stmt;
    const Var* def_var = nullptr;  // Non-null only for pure uniform scalar AssignStmts.
    bool kept = false;
  };

  auto scope_uniform = incoming_uniform;
  std::vector<Candidate> candidates;
  candidates.reserve(stmts.size());
  std::unordered_set<const Var*> needed_vars;

  for (const auto& stmt : stmts) {
    if (!stmt) continue;
    if (auto seq = As<SeqStmts>(stmt)) {
      auto nested = BuildAiv1BarrierSkeletonBlock(seq->stmts_, analysis, scope_uniform, kept_barriers);
      needed_vars.insert(nested.free_vars.begin(), nested.free_vars.end());
      for (auto& s : nested.stmts) candidates.push_back({std::move(s), nullptr, true});
      continue;
    }

    if (auto eval = As<EvalStmt>(stmt)) {
      if (core_affinity::IsHardVectorBarrier(As<Call>(eval->expr_))) {
        ++kept_barriers;
        candidates.push_back({stmt, nullptr, true});
      }
      continue;
    }

    if (auto assign = As<AssignStmt>(stmt)) {
      CHECK_SPAN(analysis.stmts_with_barriers.count(stmt.get()) == 0, stmt->span_)
          << kUnsupportedBarrierControlMessage;
      if (As<ScalarType>(assign->var_->GetType()) && IsPureUniformScalarExpr(assign->value_, scope_uniform)) {
        scope_uniform.insert(assign->var_.get());
        candidates.push_back({stmt, assign->var_.get(), false});
      }
      continue;
    }

    if (auto for_stmt = As<ForStmt>(stmt)) {
      if (analysis.stmts_with_barriers.count(stmt.get()) == 0) continue;
      CHECK_SPAN(analysis.loops_with_early_exit.count(for_stmt.get()) == 0, for_stmt->span_)
          << "Hard syncall inside a loop with break/continue in an unsplit mixed kernel is unsupported. "
          << kUnsupportedBarrierControlMessage;
      CHECK_SPAN(IsPureUniformScalarExpr(for_stmt->start_, scope_uniform) &&
                     IsPureUniformScalarExpr(for_stmt->stop_, scope_uniform) &&
                     IsPureUniformScalarExpr(for_stmt->step_, scope_uniform),
                 for_stmt->span_)
          << "Hard syncall inside a loop with non-uniform bounds in an unsplit mixed kernel is unsupported. "
          << kUnsupportedBarrierControlMessage;

      auto child_uniform = scope_uniform;
      child_uniform.insert(for_stmt->loop_var_.get());
      auto body_result = BuildAiv1BarrierSkeletonBlock(
          transform_utils::FlattenToStmts(for_stmt->body_->stmts_), analysis, child_uniform, kept_barriers);
      body_result.free_vars.erase(for_stmt->loop_var_.get());
      needed_vars.insert(body_result.free_vars.begin(), body_result.free_vars.end());
      CollectExprVarUses(for_stmt->start_, needed_vars);
      CollectExprVarUses(for_stmt->stop_, needed_vars);
      CollectExprVarUses(for_stmt->step_, needed_vars);

      auto skeleton_body = std::make_shared<ControlFlowBody>(std::move(body_result.stmts),
                                                             std::vector<ExprPtr>{}, for_stmt->body_->span_);
      // Always demote AIV1's barrier-only skeleton loop to Sequential with no
      // pipeline attrs or iter_args so SkewCrossCorePipeline / LowerPipelineLoops
      // never rewrite it independently of AIV0's dataflow loop.
      auto skeleton_for = std::make_shared<ForStmt>(
          for_stmt->loop_var_, for_stmt->start_, for_stmt->stop_, for_stmt->step_, std::vector<IterArgPtr>{},
          std::move(skeleton_body), std::vector<VarPtr>{}, for_stmt->span_, ForKind::Sequential);
      candidates.push_back({std::move(skeleton_for), nullptr, true});
      continue;
    }

    if (auto if_stmt = As<IfStmt>(stmt)) {
      if (analysis.stmts_with_barriers.count(stmt.get()) == 0) continue;
      CHECK_SPAN(IsPureUniformScalarExpr(if_stmt->condition_, scope_uniform), if_stmt->span_)
          << "Hard syncall inside a non-uniform conditional in an unsplit mixed kernel is unsupported. "
          << kUnsupportedBarrierControlMessage;

      const bool then_has = analysis.stmts_with_barriers.count(if_stmt->then_body_->stmts_.get()) != 0;
      const bool else_has =
          if_stmt->HasElse() && analysis.stmts_with_barriers.count(if_stmt->else_body_->stmts_.get()) != 0;
      SkeletonBlockResult then_res;
      SkeletonBlockResult else_res;
      if (then_has) {
        then_res = BuildAiv1BarrierSkeletonBlock(transform_utils::FlattenToStmts(if_stmt->then_body_->stmts_),
                                                 analysis, scope_uniform, kept_barriers);
        needed_vars.insert(then_res.free_vars.begin(), then_res.free_vars.end());
      }
      if (else_has) {
        else_res = BuildAiv1BarrierSkeletonBlock(transform_utils::FlattenToStmts(if_stmt->else_body_->stmts_),
                                                 analysis, scope_uniform, kept_barriers);
        needed_vars.insert(else_res.free_vars.begin(), else_res.free_vars.end());
      }
      CollectExprVarUses(if_stmt->condition_, needed_vars);

      ExprPtr cond = if_stmt->condition_;
      ControlFlowBodyPtr then_body;
      ControlFlowBodyPtr else_body;
      const auto cond_scalar = As<ScalarType>(cond->GetType());
      if (!then_has && else_has && cond_scalar && cond_scalar->dtype_ == DataType::BOOL) {
        cond = MakeNot(cond, if_stmt->span_);
        then_body = std::make_shared<ControlFlowBody>(std::move(else_res.stmts), std::vector<ExprPtr>{},
                                                      if_stmt->else_body_->span_);
        else_body = std::make_shared<ControlFlowBody>(std::vector<StmtPtr>{}, std::vector<ExprPtr>{},
                                                      if_stmt->then_body_->span_);
      } else {
        then_body = std::make_shared<ControlFlowBody>(std::move(then_res.stmts), std::vector<ExprPtr>{},
                                                      if_stmt->then_body_->span_);
        else_body = std::make_shared<ControlFlowBody>(std::move(else_res.stmts), std::vector<ExprPtr>{},
                                                      if_stmt->else_body_->span_);
      }
      auto skeleton_if = std::make_shared<IfStmt>(std::move(cond), std::move(then_body), std::move(else_body),
                                                  std::vector<VarPtr>{}, if_stmt->span_);
      candidates.push_back({std::move(skeleton_if), nullptr, true});
      continue;
    }

    if (As<WhileStmt>(stmt)) {
      CHECK_SPAN(analysis.stmts_with_barriers.count(stmt.get()) == 0, stmt->span_)
          << "Hard syncall inside a while loop in an unsplit mixed kernel is unsupported. "
          << kUnsupportedBarrierControlMessage;
      continue;
    }

    CHECK_SPAN(analysis.stmts_with_barriers.count(stmt.get()) == 0, stmt->span_)
        << kUnsupportedBarrierControlMessage;
  }

  // Backward liveness pass over this block's pure uniform scalar AssignStmts:
  // keep only definitions transitively needed by kept control flow.
  for (auto it = candidates.rbegin(); it != candidates.rend(); ++it) {
    if (!it->def_var) continue;
    if (needed_vars.erase(it->def_var) == 0) continue;
    it->kept = true;
    const auto assign = As<AssignStmt>(it->stmt);
    CollectExprVarUses(assign->value_, needed_vars);
  }

  SkeletonBlockResult out;
  out.free_vars = std::move(needed_vars);
  for (auto& candidate : candidates) {
    if (candidate.kept) out.stmts.push_back(std::move(candidate.stmt));
  }
  return out;
}

// Keep all FIFO transactions and values live across barriers on the primary
// lane (AIV0). The second lane (AIV1) participates only in shared setup and
// matched hard-barrier control-flow skeletons.
FunctionPtr ProcessNativeAivParticipation(const FunctionPtr& func, const ProgramPtr& program, bool mixed,
                                          bool shared_with_non_mixed) {
  if (func->func_type_ != FunctionType::AIV || !func->body_ || func->HasAttr(kAttrDualAivDispatch)) {
    return nullptr;
  }
  const auto stmts = transform_utils::FlattenToStmts(func->body_);
  const auto prefix = SplitNoSplitSharedPipeSetupPrefix(stmts);
  HardBarrierAnalysis analysis;
  analysis.VisitStmt(func->body_);

  const bool needs_barrier_participation = mixed && analysis.barriers != 0;
  const bool is_native_fifo_backend =
      backend::BackendConfig::IsConfigured() && !PassContext::CurrentBackend()
                                                     ->RequireExtension<backend::AscendCrossCoreSpec>()
                                                     .requires_gm_pipe_buffer;
  const bool needs_c2v_setup = !needs_barrier_participation && is_native_fifo_backend &&
                               !analysis.lane_control && NeedsNativeC2VSetup(prefix, stmts);
  if (!needs_barrier_participation && !needs_c2v_setup) {
    return nullptr;
  }

  std::vector<StmtPtr> secondary;
  if (needs_barrier_participation) {
    CHECK_SPAN(!shared_with_non_mixed, func->span_)
        << "AIV kernel '" << func->name_
        << "' with a hard barrier is shared between a mixed Group and a non-mixed caller; "
           "run ExpandMixedKernel first so the mixed Group receives a private AIV adapter.";
    const bool terminal =
        analysis.returns == 0 || (analysis.returns == 1 && !stmts.empty() && As<ReturnStmt>(stmts.back()));
    CHECK_SPAN(!analysis.lane_control && terminal, func->span_) << kUnsupportedBarrierControlMessage;

    std::unordered_set<const Var*> uniform_vars;
    for (const auto& param : func->params_) {
      if (As<ScalarType>(param->GetType())) uniform_vars.insert(param.get());
      const auto type_vars = var_collectors::CollectTypeVars(param->GetType());
      uniform_vars.insert(type_vars.begin(), type_vars.end());
    }
    size_t kept_barriers = 0;
    auto skeleton = BuildAiv1BarrierSkeletonBlock(prefix.branch_stmts, analysis, uniform_vars, kept_barriers);
    INTERNAL_CHECK_SPAN(kept_barriers == analysis.barriers, func->span_)
        << "Internal error: AIV1 barrier skeleton preserved " << kept_barriers << " of " << analysis.barriers
        << " hard barriers in '" << func->name_ << "'";
    secondary = std::move(skeleton.stmts);
  }

  const bool has_terminal_return = !stmts.empty() && As<ReturnStmt>(stmts.back()) != nullptr;
  if (has_terminal_return || !func->return_types_.empty()) {
    auto returned = return_lineage::ReturnedParamIndices(func, program);
    CHECK_SPAN(returned.size() == func->return_types_.size(), func->span_)
        << "Native no-split AIV participation requires returns to alias parameters; "
           "use explicit split_aiv control for data-valued returns";
    std::vector<ExprPtr> inactive_returns;
    for (const auto& index : returned) {
      CHECK_SPAN(index && *index < func->params_.size(), func->span_)
          << "Native no-split AIV participation requires returns to alias parameters; "
             "use explicit split_aiv control for data-valued returns";
      inactive_returns.push_back(func->params_[*index]);
    }
    secondary.push_back(std::make_shared<ReturnStmt>(inactive_returns, func->span_));
  }

  auto injected = InjectSubblockIdx(func, /*is_aiv=*/true);
  auto zero = std::make_shared<ConstInt>(0, DataType::INDEX, func->span_);
  auto primary = std::make_shared<ControlFlowBody>(prefix.branch_stmts, std::vector<ExprPtr>{}, func->span_);
  auto secondary_body =
      std::make_shared<ControlFlowBody>(std::move(secondary), std::vector<ExprPtr>{}, func->span_);
  // Clone secondary_body first so any replicated uniform scalar defs and
  // ForStmt loop_vars in AIV1 have fresh Var identities disjoint from AIV0.
  auto [secondary_cloned, secondary_clone_unused] = DeepClone(secondary_body);
  (void)secondary_clone_unused;
  auto branch = std::make_shared<IfStmt>(MakeEq(injected.subblock_idx_expr, zero, func->span_), primary,
                                         secondary_cloned, std::vector<VarPtr>{}, func->span_);
  std::vector<StmtPtr> body{injected.body_stmts.front()};
  body.insert(body.end(), prefix.shared_setup_stmts.begin(), prefix.shared_setup_stmts.end());
  body.push_back(branch);
  auto [cloned, unused] = DeepClone(loop_repair::MakeBody(body, func->span_));
  (void)unused;
  auto result = MutableCopy(func);
  result->body_ = cloned;
  result->attrs_.emplace_back(kAttrDualAivDispatch, true);
  return result;
}

}  // namespace

namespace pass {

Pass SplitVectorKernel() {
  auto pass_func = [](const ProgramPtr& program) -> ProgramPtr {
    return_lineage::ScopedTraceCache return_cache;
    const auto membership = ClassifyVectorMembership(program);
    std::vector<FunctionPtr> new_functions;
    bool changed = false;

    for (const auto& [gvar, func] : program->functions_) {
      // External kernels are signature-only declarations. Their hand-written
      // source owns sub-lane partitioning, so preserve launch attrs but never
      // synthesize a DSL body (which would violate the external-source contract).
      if (func->HasAttr(kAttrExternalSource)) {
        if (func->func_type_ == FunctionType::AIV) {
          auto explicit_mode = func->GetSplitMode();
          bool split_aiv = func->HasAttr(kAttrSplitAiv) && func->GetAttr<bool>(kAttrSplitAiv, false);
          if (explicit_mode.has_value() && explicit_mode.value() != SplitMode::None) {
            auto external_func = MutableCopy(func);
            external_func->attrs_ = WithSplitAttrs(func, explicit_mode.value(), /*is_aiv=*/true);
            new_functions.push_back(external_func);
            changed = true;
            continue;
          } else if (split_aiv && !func->GetAttr<bool>(kAttrDualAivDispatch, false)) {
            auto external_func = MutableCopy(func);
            auto attrs = external_func->attrs_;
            attrs.erase(std::remove_if(attrs.begin(), attrs.end(),
                                       [](const auto& kv) { return kv.first == kAttrDualAivDispatch; }),
                        attrs.end());
            attrs.emplace_back(kAttrDualAivDispatch, true);
            external_func->attrs_ = std::move(attrs);
            new_functions.push_back(external_func);
            changed = true;
            continue;
          }
        }
        new_functions.push_back(func);
        continue;
      }

      // Explicit regions arrive with authored per-lane computation and lowered
      // shard/gather transport. Only stamp dispatch metadata: halving again
      // would corrupt the explicit shapes and addresses. Standalone kernels
      // without this marker use the separate transformation below.
      if ((func->func_type_ == FunctionType::AIV || func->func_type_ == FunctionType::AIC) &&
          func->HasAttr(kAttrSplitAiv) && func->GetAttr<bool>(kAttrSplitAiv, false)) {
        auto explicit_mode = func->GetSplitMode();
        auto new_func = MutableCopy(func);
        if (explicit_mode.has_value() && explicit_mode.value() != SplitMode::None) {
          // Single-mode split_aiv: a function-level "split" attr survives (a
          // hand-written kernel
          // or a single-mode explicit region). Stamp split + dual_aiv_dispatch.
          new_func->attrs_ =
              WithSplitAttrs(func, explicit_mode.value(), func->func_type_ == FunctionType::AIV);
        } else {
          // Multi-mode explicit split_aiv: the per-region modes were lowered and
          // consumed by ExpandMixedKernel; no single function-level mode
          // survives. The authoritative per-op "split" ints already sit on the
          // tpop/tpush pairs, so only the mode-agnostic dual_aiv_dispatch bool needs
          // stamping here (all RequiresDualAivDispatch consults).
          auto attrs = func->attrs_;
          attrs.erase(std::remove_if(attrs.begin(), attrs.end(),
                                     [](const auto& kv) { return kv.first == kAttrDualAivDispatch; }),
                      attrs.end());
          if (func->func_type_ == FunctionType::AIV) {
            attrs.emplace_back(kAttrDualAivDispatch, true);
          }
          new_func->attrs_ = std::move(attrs);
        }
        new_functions.push_back(new_func);
        changed = true;
        continue;
      }

      // Standalone (non-split_aiv) split kernels: hand-written separate AIV/AIC
      // functions whose cross-core split is signalled by an explicit function
      // "split" attr or by a split=N kwarg on their pipe ops. These never pass
      // through LowerAutoVectorSplit (InCore-only) and arrive un-halved, so they
      // need the per-lane halving here. Explicit split_aiv bodies were handled
      // above and cannot reach this branch.
      if (func->func_type_ == FunctionType::AIV || func->func_type_ == FunctionType::AIC) {
        CrossCoreSplitCollector collector;
        if (func->body_) collector.VisitStmt(func->body_);
        auto standalone_mode = ResolveSplitMode(func, collector);
        if (standalone_mode.has_value() && standalone_mode.value() != SplitMode::None) {
          new_functions.push_back(ProcessStandaloneSplitFunction(func, standalone_mode.value()));
          changed = true;
          continue;
        }
        if (func->func_type_ == FunctionType::AIV &&
            (collector.HasRowSplitGmEntry() || collector.NeedsControlLaneOne())) {
          // The runtime dispatches only AIV0 by default. Enable AIV1 without
          // halving shapes for control messages or lane-local GM entries.
          // This path bypasses both the native C2V lane guard and the GM-backed empty-lane replay.
          CHECK_SPAN(!collector.HasUnsplitTileTransfer(), func->span_)
              << (collector.HasRowSplitGmEntry() ? "Row-split GM FIFO entries" : "AIV1 control pipes")
              << " dispatch both AIV lanes, but only one lane should send or "
                 "consume an unsplit Tile. Use explicit pl.split_aiv regions for the two transfers.";
          auto dual = MutableCopy(func);
          dual->attrs_ = WithSplitAttrs(func, SplitMode::None, false);
          dual->attrs_.emplace_back(kAttrDualAivDispatch, true);
          new_functions.push_back(dual);
          changed = true;
          continue;
        }
      }

      // No-split dual-AIV dispatch: the orthogonal Ascend910 path that replays
      // cross-core handshakes on lane 1 of a non-split AIV function. Run this
      // before mixed hard-barrier participation so 910 FIFO kernels stamped
      // dual_aiv_dispatch=True by ExpandMixedKernel keep their full FIFO replay.
      if (RequiresNoSplitDualAivSync(func)) {
        new_functions.push_back(ProcessNoSplitDualAivFunction(func));
        changed = true;
        continue;
      }

      const bool is_mixed_member = membership.mixed_group_members.count(func.get()) != 0;
      const bool shared_with_non_mixed = membership.non_mixed_callees.count(func.get()) != 0;
      if (auto native =
              ProcessNativeAivParticipation(func, program, is_mixed_member, shared_with_non_mixed)) {
        new_functions.push_back(native);
        changed = true;
      } else {
        new_functions.push_back(func);
      }
    }

    if (!changed) return program;
    return std::make_shared<Program>(new_functions, program->name_, program->span_);
  };

  return CreateProgramPass(pass_func, "SplitVectorKernel", kSplitVectorKernelProperties);
}

}  // namespace pass
}  // namespace ir
}  // namespace pypto
