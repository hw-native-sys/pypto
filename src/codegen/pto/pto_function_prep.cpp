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

#include "src/codegen/pto/pto_function_prep.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/arith/analyzer.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/auto_name_utils.h"
#include "pypto/ir/transforms/utils/lifetime_analysis.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/slot_index_qualification.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/vf_helpers.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto::codegen {

using ir::As;
using ir::AssignStmtPtr;
using ir::CallPtr;
using ir::ControlFlowBodyPtr;
using ir::EvalStmtPtr;
using ir::ExprPtr;
using ir::ForStmtPtr;
using ir::FunctionPtr;
using ir::IfStmtPtr;
using ir::MemRefPtr;
using ir::ScalarType;
using ir::StmtPtr;
using ir::TileType;
using ir::VarPtr;
using ir::WhileStmtPtr;

namespace transform_utils = ir::transform_utils;

namespace {

// Check Tile view provenance before allocation and phi handles erase it.
// Each worklist visits an alias edge at most once (O(N log N) with ordered
// lookups), including loop backedges.
class TileProvenanceChecker : public ir::IRVisitor {
 public:
  void Check(const StmtPtr& body) {
    VisitStmt(body);
    if (!launches_.empty() || !peer_writebacks_.empty()) Propagate(views_);
    for (const auto& launch : launches_) {
      for (const auto& arg : launch->args_) {
        if (!As<TileType>(arg->GetType())) continue;
        const auto var = ir::AsVarLike(arg);
        CHECK_SPAN(var && !views_.count(var.get()), launch->span_)
            << "SIMT cannot borrow a Tile view with unproven physical strides; "
               "materialize the window with tile.extract before launching";
      }
    }
    if (!peer_writebacks_.empty()) Propagate(non_packed_slices_);
    for (const auto& fixpipe_call : peer_writebacks_) {
      const auto mailbox = ir::AsVarLike(fixpipe_call->args_[1]);
      const auto tile = As<TileType>(fixpipe_call->args_[1]->GetType());
      const auto layout = ir::tile_view_semantics::GetEffectiveTileView(*tile);
      // Row-pitch proofs below apply to ND. For other layouts a declared
      // mailbox owns its pitch; an affine slice cannot establish an NZ panel
      // or DN column pitch after reshape/drop_dims has erased the layout.
      CHECK_SPAN(layout.blayout == ir::TileLayout::row_major || (mailbox && !views_.count(mailbox.get())),
                 fixpipe_call->span_)
          << "DN and NZ peer writes require the contiguous mailbox parent";
      CHECK_SPAN(mailbox && !non_packed_slices_.count(mailbox.get()), fixpipe_call->span_)
          << "Single-lane tpush_to_aiv requires a contiguous destination with its full physical row pitch";
    }
  }

 protected:
  // Only statements define edges. Do not recursively revisit IterArg init
  // chains or type expressions at every use of a value.
  void VisitExpr(const ExprPtr&) override {}

  void VisitStmt_(const AssignStmtPtr& op) override {
    const auto call = As<ir::Call>(op->value_);
    // Binding the result of a side-effecting writeback gives it UnknownType.
    RecordPeerWriteback(call);
    const auto tile_type = As<TileType>(op->var_->GetType());
    if (!tile_type) return;
    if (call) {
      // YieldFixup may insert tile.move into the canonical branch storage;
      // it is not proof of an independent dense allocation. The other ops
      // update input 0 and keep that destination's physical pitch.
      if ((ir::IsOp(call, "tile.move") && call->args_.size() == 1) || ir::IsOp(call, "tile.set_validshape") ||
          ir::IsOp(call, "tile.assemble")) {
        AddEdge(call->args_[0], op->var_);
        return;
      }
      if (ir::op_predicates::IsBufferAliasingViewOp(call->op_->name_)) {
        views_.insert(op->var_.get());
      }
      if (ir::IsOp(call, "tile.slice")) {
        const auto src_type = As<TileType>(call->args_[0]->GetType());
        const auto src_cols =
            src_type && src_type->shape_.size() == 2 ? As<ir::ConstInt>(src_type->shape_[1]) : nullptr;
        const auto slice_shape = As<ir::MakeTuple>(call->args_[1]);
        const bool is_matrix_slice = slice_shape && slice_shape->elements_.size() == 2;
        const auto slice_rows = is_matrix_slice ? As<ir::ConstInt>(slice_shape->elements_[0]) : nullptr;
        const auto slice_cols = is_matrix_slice ? As<ir::ConstInt>(slice_shape->elements_[1]) : nullptr;
        // Use the physical window before drop_dims can turn a column into a
        // logical row. Only one physical row can be cropped without a gap.
        const bool contiguous =
            (slice_rows && slice_rows->value_ == 1) ||
            (src_cols && slice_cols && src_cols->value_ > 0 && src_cols->value_ == slice_cols->value_);
        if (!contiguous) {
          non_packed_slices_.insert(op->var_.get());
        }
      }
    }
    if (auto source = ir::op_predicates::GetBufferAliasSource(op->value_)) AddEdge(source, op->var_);
  }

  void VisitStmt_(const EvalStmtPtr& op) override { RecordPeerWriteback(As<ir::Call>(op->expr_)); }

  void VisitStmt_(const IfStmtPtr& op) override {
    yield_targets_.push_back(op->return_vars_);
    IRVisitor::VisitStmt_(op);
    yield_targets_.pop_back();
  }

  void VisitStmt_(const ForStmtPtr& op) override { VisitLoop(op); }
  void VisitStmt_(const WhileStmtPtr& op) override { VisitLoop(op); }

  void VisitControlFlowBody(const ControlFlowBodyPtr& op) override {
    VisitStmt(op->stmts_);
    if (op->yield_values_.empty()) return;
    if (yield_targets_.empty()) return;
    const auto& targets = yield_targets_.back();
    INTERNAL_CHECK_SPAN(op->yield_values_.size() == targets.size(), op->yield_span_)
        << "Internal error: Tile provenance yield arity mismatch";
    for (size_t i = 0; i < targets.size(); ++i) AddEdge(op->yield_values_[i], targets[i]);
  }

  void VisitStmt_(const ir::SimtLaunchStmtPtr& op) override {
    launches_.push_back(op);
    for (size_t i = 0; i < op->results_.size(); ++i) {
      AddEdge(op->args_[op->result_param_indices_[i]], op->results_[i]);
    }
  }

 private:
  void RecordPeerWriteback(const CallPtr& call) {
    if (call && ir::IsOp(call, "tile.tpush_to_aiv_direct")) {
      peer_writebacks_.push_back(call);
    }
  }

  void Propagate(std::set<const ir::Var*>& values) const {
    std::vector<const ir::Var*> worklist(values.begin(), values.end());
    for (size_t i = 0; i < worklist.size(); ++i) {
      const auto users = users_.find(worklist[i]);
      if (users == users_.end()) continue;
      for (const auto* user : users->second) {
        if (values.insert(user).second) worklist.push_back(user);
      }
    }
  }

  void AddEdge(const ExprPtr& source, const VarPtr& target) {
    if (!As<TileType>(target->GetType())) return;
    const auto var = ir::AsVarLike(source);
    INTERNAL_CHECK_SPAN(var, target->span_) << "Internal error: Tile storage source must be a Var";
    users_[var.get()].push_back(target.get());
  }

  template <typename LoopPtr>
  void VisitLoop(const LoopPtr& op) {
    for (size_t i = 0; i < op->iter_args_.size(); ++i) {
      AddEdge(op->iter_args_[i]->initValue_, op->iter_args_[i]);
      AddEdge(op->iter_args_[i], op->return_vars_[i]);
    }
    yield_targets_.emplace_back(op->iter_args_.begin(), op->iter_args_.end());
    IRVisitor::VisitStmt_(op);
    yield_targets_.pop_back();
  }

  std::map<const ir::Var*, std::vector<const ir::Var*>> users_;
  std::set<const ir::Var*> views_;
  std::set<const ir::Var*> non_packed_slices_;
  std::vector<std::vector<VarPtr>> yield_targets_;
  std::vector<ir::SimtLaunchStmtPtr> launches_;
  std::vector<CallPtr> peer_writebacks_;
};

// Power-of-two periods preserve distinct residues across integer wraparound.
bool DisjointRotatingSlots(const MemRefPtr& a, const MemRefPtr& b,
                           const std::unordered_map<const ir::Var*, ExprPtr>& index_defs) {
  if (!a->slot_index_ || !b->slot_index_ || a->base_ != b->base_ || a->size_ != b->size_ ||
      a->slot_count_ != b->slot_count_) {
    return false;
  }
  const auto base = FixedMultiBufferBase(a);
  if (!base || base != FixedMultiBufferBase(b)) return false;
  const auto lhs = As<ir::FloorMod>(transform_utils::Substitute(*a->slot_index_, index_defs));
  const auto rhs = As<ir::FloorMod>(transform_utils::Substitute(*b->slot_index_, index_defs));
  if (!lhs || !rhs) return false;
  const auto period = As<ir::ConstInt>(lhs->right_);
  if (!period || period->value_ <= 1 || (period->value_ & (period->value_ - 1)) != 0 ||
      static_cast<uint64_t>(period->value_) > a->slot_count_ ||
      !ir::AreExprsEqual(lhs->right_, rhs->right_)) {
    return false;
  }
  auto difference = std::make_shared<ir::Sub>(lhs->left_, rhs->left_, DataType::INDEX, a->span_);
  const auto delta = As<ir::ConstInt>(ir::arith::Analyzer().Simplify(difference));
  return delta && delta->value_ % period->value_ != 0;
}

class MxScaleBindingCollector : public ir::IRVisitor {
 public:
  std::map<const ir::Var*, ir::VarPtr> bindings;
  std::set<const ir::Var*> extracts;
  std::map<const ir::Var*, size_t> uses;
  std::map<const ir::Var*, size_t> binding_uses;
  std::vector<std::pair<ir::VarPtr, ir::VarPtr>> all_bindings;
  std::map<const ir::Var*, ir::VarPtr> scale_aliases;
  std::map<const ir::Var*, ir::VarPtr> loop_storage;
  std::set<const ir::Var*> data_subviews;
  // The allocation analyzer tracks the concrete producers, not phi or
  // loop-carried SSA handles. Keep their incoming value graph separately.
  std::map<const ir::Var*, std::vector<ir::VarPtr>> incoming_values;
  std::map<const ir::Var*, size_t> definitions;
  std::unordered_map<const ir::Var*, ExprPtr> index_defs;
  size_t next_definition = 1;

 protected:
  void VisitStmt_(const ir::AssignStmtPtr& stmt) override {
    if (auto type = As<ScalarType>(stmt->var_->GetType());
        type && (type->dtype_.IsInt() || type->dtype_ == DataType::INDEX) &&
        !transform_utils::ExprContainsCallLike(stmt->value_)) {
      index_defs.emplace(stmt->var_.get(), stmt->value_);
    }
    auto call = As<ir::Call>(stmt->value_);
    auto tile = As<ir::TileType>(stmt->var_->GetType());
    if (tile && (tile->GetMemorySpace() == ir::MemorySpace::LeftScale ||
                 tile->GetMemorySpace() == ir::MemorySpace::RightScale)) {
      if (ir::IsOp(call, "tile.extract")) extracts.insert(stmt->var_.get());
      // Follow the registry's storage alias contract, including metadata
      // updates and descriptor views. A late alias is not a new scale write.
      if (auto scale = ir::AsVarLike(ir::op_predicates::GetBufferAliasSource(stmt->value_))) {
        scale_aliases.emplace(stmt->var_.get(), scale);
      }
      if (ir::IsOp(call, "tile.bind_scale_addr")) {
        if (auto data = ir::AsVarLike(call->args_[0])) {
          all_bindings.emplace_back(stmt->var_, data);
        }
      }
    } else if (tile && (tile->GetMemorySpace() == ir::MemorySpace::Left ||
                        tile->GetMemorySpace() == ir::MemorySpace::Right)) {
      if (ir::IsOp(call, "tile.slice")) data_subviews.insert(stmt->var_.get());
      if (auto source = ir::op_predicates::GetBufferAliasSource(stmt->value_)) {
        RecordIncoming(stmt->var_, source);
      }
    }
    // Count only RHS uses; assignment targets are definitions.
    VisitExpr(stmt->value_);
    definitions[stmt->var_.get()] = next_definition++;
  }
  void RecordIncoming(const ir::VarPtr& target, const ir::ExprPtr& value) {
    if (!As<ir::TileType>(target->GetType())) return;
    // Preserve an unknown incoming edge rather than silently ignoring it.
    incoming_values[target.get()].push_back(ir::AsVarLike(value));
  }
  void RecordYields(const std::vector<ir::VarPtr>& targets, const ir::ControlFlowBodyPtr& body) {
    for (size_t i = 0; i < targets.size(); ++i) {
      RecordIncoming(targets[i], body->yield_values_[i]);
    }
  }
  void RecordLoopSources(const std::vector<ir::IterArgPtr>& args, const std::vector<ir::VarPtr>& returns,
                         const ir::ControlFlowBodyPtr& body) {
    for (size_t i = 0; i < args.size(); ++i) {
      RecordIncoming(args[i], args[i]->initValue_);
      RecordIncoming(args[i], body->yield_values_[i]);
      if (i < returns.size()) RecordIncoming(returns[i], args[i]);
      if (auto init = ir::AsVarLike(args[i]->initValue_)) {
        loop_storage.emplace(args[i].get(), init);
        if (i < returns.size()) loop_storage.emplace(returns[i].get(), init);
      }
    }
  }
  void VisitStmt_(const ir::IfStmtPtr& stmt) override {
    ir::IRVisitor::VisitStmt_(stmt);
    RecordYields(stmt->return_vars_, stmt->then_body_);
    RecordYields(stmt->return_vars_, stmt->else_body_);
    for (const auto& var : stmt->return_vars_) definitions[var.get()] = next_definition++;
  }
  void VisitStmt_(const ir::ForStmtPtr& stmt) override {
    for (const auto& arg : stmt->iter_args_) definitions[arg.get()] = next_definition++;
    ir::IRVisitor::VisitStmt_(stmt);
    RecordLoopSources(stmt->iter_args_, stmt->return_vars_, stmt->body_);
    for (const auto& var : stmt->return_vars_) definitions[var.get()] = next_definition++;
  }
  void VisitStmt_(const ir::WhileStmtPtr& stmt) override {
    for (const auto& arg : stmt->iter_args_) definitions[arg.get()] = next_definition++;
    ir::IRVisitor::VisitStmt_(stmt);
    RecordLoopSources(stmt->iter_args_, stmt->return_vars_, stmt->body_);
    for (const auto& var : stmt->return_vars_) definitions[var.get()] = next_definition++;
  }
  void VisitExpr_(const ir::VarPtr& var) override { ++uses[var.get()]; }
  void VisitExpr_(const ir::CallPtr& call) override {
    if (ir::IsOp(call, "tile.tget_scale_addr")) {
      auto scale = ir::AsVarLike(call->args_[0]);
      auto data = ir::AsVarLike(call->args_[1]);
      if (scale && data) {
        ++binding_uses[scale.get()];
        all_bindings.emplace_back(scale, data);
        auto [it, inserted] = bindings.emplace(scale.get(), data);
        if (!inserted && it->second != data) it->second.reset();
      }
    }
    ir::IRVisitor::VisitExpr_(call);
  }
};

// Indexes every `<var> = TupleGetItemExpr(tuple_var, i)` AssignStmt in a body,
// keyed by the tuple Var. One walk builds the whole index, so a multi-output
// emitter resolves its DPS destinations by lookup rather than by rescanning the
// body per call. IRVisitor auto-recurses through all statement kinds
// (Seq/For/If/While/Scope/Inline/...), so this stays correct regardless of where
// the tuple-returning call is nested.
class TupleConsumerCollector : public ir::IRVisitor {
 public:
  explicit TupleConsumerCollector(ir::ProgramPtr program) : program_(std::move(program)) {}
  [[nodiscard]] std::map<const ir::Var*, std::vector<ir::VarPtr>> Take() { return std::move(index_); }

 protected:
  void VisitStmt_(const ir::AssignStmtPtr& op) override {
    auto call = As<ir::Call>(op->value_);
    auto source = ir::AsVarLike(op->value_);
    if (ir::ResolveVFCall(call, program_) || (source && aliases_.count(source.get()))) {
      aliases_.insert(op->var_.get());
    }
    // PrepareTupleOutputs allocates Tile destinations. Tensor projections borrow GM storage.
    if (auto tge = As<ir::TupleGetItemExpr>(op->value_); tge && As<TileType>(op->var_->GetType())) {
      if (auto base = As<ir::Var>(tge->tuple_); base && tge->index_ >= 0) {
        // VF tuple elements are borrowed aliases, not hardware DPS destinations.
        if (aliases_.count(base.get())) return;
        auto& elements = index_[base.get()];
        const auto index = static_cast<size_t>(tge->index_);
        if (elements.size() <= index) elements.resize(index + 1, nullptr);
        // Only one Var can be the hardware destination for an element. A second
        // binding would silently win, and the first one's own allocation would
        // stay unwritten for its consumers to read as uninitialized data.
        INTERNAL_CHECK_SPAN(!elements[index], op->span_)
            << "Internal error: element " << index << " of tuple '" << base->name_hint_
            << "' is bound twice, by '" << elements[index]->name_hint_ << "' and '" << op->var_->name_hint_
            << "'; only one of them can name the destination the "
            << "instruction writes";
        elements[index] = op->var_;
      }
    }
    ir::IRVisitor::VisitStmt_(op);
  }

 private:
  std::map<const ir::Var*, std::vector<ir::VarPtr>> index_;
  ir::ProgramPtr program_;
  std::set<const ir::Var*> aliases_;
};

// Collect Vars referenced by a shape expression in first-seen order (for trailing
// %argN: index in MLIR). Single source of truth: both the in-translation-unit
// caller ``CollectTensorShapeDynVars`` (driving the trailing index params on the
// emitted ``func.func`` signature) and the Python kernel-wrapper codegen
// (recovering a Var from runtime ``tensor->shapes[]`` inside
// ``_generate_arg_unpacking`` in python/pypto/backend/pto_backend.py) go through
// this walker. The Python side reaches it via the public ``CollectVarsFromShapeExpr``
// wrapper exposed through the codegen nanobind binding
// ``collect_vars_from_shape_expr``. There is no Python-side mirror to keep in sync.
//
// Dedup key: raw ``Var*`` is sound here because the IR holds the canonical
// shared_ptr graph (each Var has exactly one address).
//
// Unknown node kinds fail loudly: silently skipping them would recreate the
// very bug this function exists to fix (lost dynamic-dim params in the kernel
// signature) the next time a new Expr subclass is introduced in shapes.
void CollectVarsFromShapeExprImpl(const ExprPtr& expr, std::set<const ir::Var*>& seen,
                                  std::vector<VarPtr>& out) {
  if (!expr) {
    return;
  }
  if (auto var = ir::AsVarLike(expr)) {
    if (seen.insert(var.get()).second) {
      out.push_back(var);
    }
    return;
  }
  if (auto binary = As<ir::BinaryExpr>(expr)) {
    CollectVarsFromShapeExprImpl(binary->left_, seen, out);
    CollectVarsFromShapeExprImpl(binary->right_, seen, out);
    return;
  }
  if (auto unary = As<ir::UnaryExpr>(expr)) {
    CollectVarsFromShapeExprImpl(unary->operand_, seen, out);
    return;
  }
  if (auto call = As<ir::Call>(expr)) {
    if (ir::IsOp(call, "tensor.dim")) {
      INTERNAL_CHECK_SPAN(call->args_.size() == 2, call->span_) << "tensor.dim requires a tensor and an axis";
      auto tensor = ir::AsTensorTypeLike(call->args_[0]->GetType());
      auto axis_expr = As<ir::ConstInt>(call->args_[1]);
      INTERNAL_CHECK_SPAN(tensor && axis_expr, call->span_)
          << "tensor.dim requires a tensor and a constant axis";
      int64_t axis = axis_expr->value_;
      if (axis < 0) axis += static_cast<int64_t>(tensor->shape_.size());
      INTERNAL_CHECK_SPAN(axis >= 0 && static_cast<size_t>(axis) < tensor->shape_.size(), call->span_)
          << "tensor.dim axis is out of range";
      // The tensor operand is not a scalar ABI argument. Only symbols in the
      // selected declared extent must be recovered from runtime tensor shapes.
      CollectVarsFromShapeExprImpl(tensor->shape_[axis], seen, out);
      return;
    }
    for (const auto& arg : call->args_) {
      CollectVarsFromShapeExprImpl(arg, seen, out);
    }
    return;
  }
  if (auto tget = As<ir::TupleGetItemExpr>(expr)) {
    CollectVarsFromShapeExprImpl(tget->tuple_, seen, out);
    return;
  }
  if (As<ir::ConstInt>(expr) || As<ir::ConstFloat>(expr) || As<ir::ConstBool>(expr)) {
    return;
  }
  INTERNAL_UNREACHABLE_SPAN(expr->span_) << "CollectVarsFromShapeExpr: unsupported shape expression node";
}

// Collect tensor-shape dyn Vars across a function's tensor params.
// Used both to reserve %argN names upfront (so NewNamedTemp does not collide)
// and to emit the trailing index params on the MLIR func.func signature.
std::vector<VarPtr> CollectTensorShapeDynVarsImpl(const FunctionPtr& func) {
  std::vector<VarPtr> dyn_vars;
  std::set<const ir::Var*> seen;
  // An explicit scalar payload already binds this identity. Appending another
  // dimension argument would overwrite its MLIR binding and desynchronise the
  // kernel signature from the wrapper's dispatch payload.
  for (const auto& param : func->params_) {
    if (As<ScalarType>(param->GetType())) seen.insert(param.get());
  }
  for (const auto& param : func->params_) {
    if (auto tensor_type = ir::AsTensorTypeLike(param->GetType())) {
      for (const auto& dim : tensor_type->shape_) {
        CollectVarsFromShapeExprImpl(dim, seen, dyn_vars);
      }
    }
  }
  return dyn_vars;
}

}  // namespace

std::vector<VarPtr> CollectVarsFromShapeExpr(const ExprPtr& expr) {
  std::vector<VarPtr> out;
  std::set<const ir::Var*> seen;
  CollectVarsFromShapeExprImpl(expr, seen, out);
  return out;
}

std::vector<VarPtr> CollectTensorShapeDynVars(const FunctionPtr& func) {
  return CollectTensorShapeDynVarsImpl(func);
}

void CheckTileProvenance(const StmtPtr& body) { TileProvenanceChecker().Check(body); }

// CHECK_SPAN includes the predicate spelling in its diagnostic.
MxScaleBindingPlan PrepareMxScaleBindings(const FunctionPtr& func, bool emit_tile_addr_) {
  MxScaleBindingPlan plan;
  MxScaleBindingCollector collector;
  for (const auto& param : func->params_) collector.definitions[param.get()] = 0;
  collector.VisitStmt(func->body_);
  // Direct extraction is supported only for its paired MX operands. Check
  // every extracted scale, including one whose only binding is hidden behind
  // an alias or a control-flow result, before filtering the binding map.
  for (const auto* scale : collector.extracts) {
    CHECK_SPAN(collector.uses[scale] == collector.binding_uses[scale], scale->span_)
        << "MX scale TEXTRACT output must only be used by its paired MX matmul";
  }
  // Only the producer's own destination can be rebound before TEXTRACT.
  for (auto it = collector.bindings.begin(); it != collector.bindings.end();) {
    if (!collector.extracts.count(it->first)) {
      it = collector.bindings.erase(it);
    } else {
      CHECK_SPAN(it->second, it->first->span_)
          << "MX scale TEXTRACT requires a single corresponding data tile";
      const auto def = collector.definitions.find(it->second.get());
      // The scale's live range must be contained in that of its data tile.
      // A scale-first producer could otherwise overlap another scale while
      // the allocator reuses the two non-overlapping L0 data addresses.
      CHECK_SPAN(def != collector.definitions.end() && def->second < collector.definitions.at(it->first),
                 it->first->span_)
          << "Define the MX data tile before extracting its corresponding scale tile";
      ++it;
    }
  }
  // Boxed Left/Right slice MemRefs use logical row-major byte offsets,
  // not the hardware fractal addresses. Follow storage/view and control-flow
  // aliases to the original allocations. Use their whole backing ranges for
  // interference checks: disjoint logical windows need not be disjoint in L0.
  struct DataFootprint {
    bool has_subview = false;
    bool unknown = false;
    std::vector<ir::MemRefPtr> refs;
  };
  std::map<const ir::Var*, DataFootprint> footprints;
  plan.scale_subview_data = collector.data_subviews;
  if (!collector.all_bindings.empty()) {
    for (const auto& [scale, data] : collector.all_bindings) {
      auto [it, inserted] = footprints.try_emplace(data.get());
      if (!inserted) continue;
      auto& footprint = it->second;
      std::vector<const ir::Var*> pending{data.get()};
      std::set<const ir::Var*> visited;
      while (!pending.empty()) {
        const auto* var = pending.back();
        pending.pop_back();
        if (!visited.insert(var).second) continue;
        footprint.has_subview |= collector.data_subviews.count(var) != 0;
        auto incoming = collector.incoming_values.find(var);
        if (incoming != collector.incoming_values.end()) {
          for (const auto& source : incoming->second) {
            if (source) {
              pending.push_back(source.get());
            } else {
              footprint.unknown = true;
            }
          }
        } else if (auto type = ir::GetTileTypeWithMemRef(var->GetType())) {
          footprint.refs.push_back(ir::GetDefinedMemRef(type));
        } else {
          footprint.unknown = true;
        }
      }
      if (footprint.has_subview) {
        plan.scale_subview_data.insert(data.get());
        footprint.unknown |= footprint.refs.empty();
      } else {
        // Preserve the existing precise MemRef comparison for ordinary data
        // descriptors, rather than inflating all aliases to their roots.
        footprint.refs.clear();
        if (auto type = ir::GetTileTypeWithMemRef(data->GetType())) {
          footprint.refs.push_back(ir::GetDefinedMemRef(type));
        }
      }
    }
  }
  if (collector.all_bindings.size() > 1) {
    const auto liveness = ir::AnalyzeAllocationLifetimes(func).var_liveness;
    auto root = [&](const ir::Var* scale) {
      auto it = collector.scale_aliases.find(scale);
      while (it != collector.scale_aliases.end()) {
        scale = it->second.get();
        it = collector.scale_aliases.find(scale);
      }
      return scale;
    };
    // Extend the producer's individual live range through both DPS aliases
    // and later tget_scale_addr results, without conflating reused MemRefs.
    std::map<const ir::Var*, int> last_uses;
    for (const auto& [var, interval] : liveness) {
      const auto* producer = root(var);
      auto [it, inserted] = last_uses.emplace(producer, interval.second);
      if (!inserted) it->second = std::max(it->second, interval.second);
    }
    // Follow untracked phi/loop handles to their possible concrete producers,
    // including the init and backedge of loop carries. Union the intervals and
    // binding-result uses; a cycle or an unknown terminal must never make the
    // check optimistic. If no tracked origin is available, conservatively
    // treat the value as live for the whole function.
    auto scale_lifetime = [&](const ir::Var* producer) {
      const auto unknown = std::make_pair(0, std::numeric_limits<int>::max());
      int first = std::numeric_limits<int>::max();
      int last = 0;
      std::vector<const ir::Var*> pending{producer};
      std::set<const ir::Var*> visited;
      while (!pending.empty()) {
        const auto* var = root(pending.back());
        pending.pop_back();
        if (!visited.insert(var).second) continue;
        if (auto use = last_uses.find(var); use != last_uses.end()) {
          last = std::max(last, use->second);
        }
        if (auto interval = liveness.find(var); interval != liveness.end()) {
          first = std::min(first, interval->second.first);
          last = std::max(last, interval->second.second);
        } else {
          auto incoming = collector.incoming_values.find(var);
          if (incoming == collector.incoming_values.end() || incoming->second.empty()) return unknown;
          for (const auto& source : incoming->second) {
            if (!source) return unknown;
            pending.push_back(source.get());
          }
        }
      }
      return first == std::numeric_limits<int>::max() ? unknown : std::make_pair(first, last);
    };
    struct ScaleLifetime {
      const ir::Var* storage;
      ir::VarPtr data;
      int first;
      int last;
    };
    std::vector<ScaleLifetime> scales;
    std::set<std::pair<const ir::Var*, const ir::Var*>> seen;
    for (const auto& [scale, data] : collector.all_bindings) {
      const auto* producer = root(scale.get());
      if (!seen.emplace(producer, data.get()).second) continue;
      const auto [first, last] = scale_lifetime(producer);
      const auto* storage = producer;
      for (auto it = collector.loop_storage.find(storage); it != collector.loop_storage.end();
           it = collector.loop_storage.find(storage)) {
        storage = root(it->second.get());
      }
      scales.push_back({storage, data, first, last});
    }
    // Sweep in definition order, comparing only simultaneously live scales.
    std::sort(scales.begin(), scales.end(),
              [](const ScaleLifetime& a, const ScaleLifetime& b) { return a.first < b.first; });
    for (size_t i = 0; i < scales.size(); ++i) {
      const auto& a = scales[i];
      auto a_type = As<ir::TileType>(a.data->GetType());
      for (size_t j = i + 1; j < scales.size(); ++j) {
        const auto& b = scales[j];
        if (a.last < b.first) break;
        if (a.storage == b.storage) continue;
        auto b_type = As<ir::TileType>(b.data->GetType());
        if (a_type && b_type && a_type->GetMemorySpace() != b_type->GetMemorySpace()) continue;
        bool overlaps = a.data == b.data;
        const auto& a_footprint = footprints.at(a.data.get());
        const auto& b_footprint = footprints.at(b.data.get());
        if ((a_footprint.has_subview && a_footprint.unknown) ||
            (b_footprint.has_subview && b_footprint.unknown)) {
          overlaps = true;
        }
        for (const auto& a_ref : a_footprint.refs) {
          for (const auto& b_ref : b_footprint.refs) {
            auto a_off = As<ir::ConstInt>(a_ref->byte_offset_);
            auto b_off = As<ir::ConstInt>(b_ref->byte_offset_);
            if (a_off && b_off) {
              overlaps |= a_off->value_ <= b_off->value_
                              ? static_cast<uint64_t>(b_off->value_ - a_off->value_) < a_ref->size_
                              : static_cast<uint64_t>(a_off->value_ - b_off->value_) < b_ref->size_;
            } else if (a_ref->base_ == b_ref->base_) {
              overlaps |= !DisjointRotatingSlots(a_ref, b_ref, collector.index_defs);
            }
          }
        }
        CHECK_SPAN(!overlaps, b.storage->span_)
            << "Overlapping MX scale extractions cannot share a data allocation; "
               "consume the first scale before extracting the next one";
      }
    }
  }
  if (!collector.all_bindings.empty()) {
    CHECK_SPAN(emit_tile_addr_, func->span_) << "MX Cube scale addresses require PyPTO memory planning";
    // A physical subview has its own address and terminates the alias walk.
    std::map<const ir::Var*, ir::VarPtr> origins;
    auto payload_origin = [&](const ir::VarPtr& data) {
      if (auto it = origins.find(data.get()); it != origins.end()) {
        return it->second;
      }
      std::vector<ir::VarPtr> pending{data};
      std::set<const ir::Var*> visited;
      ir::VarPtr origin;
      while (!pending.empty()) {
        auto var = pending.back();
        pending.pop_back();
        if (!var) return data;
        if (!visited.insert(var.get()).second) continue;
        auto incoming = collector.incoming_values.find(var.get());
        if (!collector.data_subviews.count(var.get()) && incoming != collector.incoming_values.end()) {
          pending.insert(pending.end(), incoming->second.begin(), incoming->second.end());
        } else {
          if (origin && origin != var) return data;
          origin = var;
        }
      }
      return origins.emplace(data.get(), origin ? origin : data).first->second;
    };
    for (const auto& [scale, data] : collector.all_bindings) {
      const auto payload = payload_origin(data);
      std::vector<ir::VarPtr> pending{scale};
      std::set<const ir::Var*> visited;
      while (!pending.empty()) {
        auto var = pending.back();
        pending.pop_back();
        if (!var || !visited.insert(var.get()).second) continue;
        auto [it, inserted] = plan.scale_payloads.emplace(var.get(), payload);
        if (!inserted && it->second != payload) {
          auto left = ir::GetTileTypeWithMemRef(it->second->GetType());
          auto right = ir::GetTileTypeWithMemRef(payload->GetType());
          CHECK_SPAN(left && right && !collector.data_subviews.count(it->second.get()) &&
                         !collector.data_subviews.count(payload.get()) &&
                         ir::CompareBaseAddress(ir::GetDefinedMemRef(left), ir::GetDefinedMemRef(right)) ==
                             ir::AddressRelation::kSame,
                     var->span_)
              << "MX scale allocation must correspond to a single payload address";
        }
        if (auto alias = collector.scale_aliases.find(var.get()); alias != collector.scale_aliases.end()) {
          pending.push_back(alias->second);
        } else if (auto incoming = collector.incoming_values.find(var.get());
                   incoming != collector.incoming_values.end()) {
          pending.insert(pending.end(), incoming->second.begin(), incoming->second.end());
        }
      }
    }
  }
  return plan;
}

std::map<const ir::Var*, std::vector<VarPtr>> CollectTupleConsumers(const StmtPtr& body,
                                                                    const ir::ProgramPtr& program) {
  TupleConsumerCollector collector(program);
  collector.VisitStmt(body);
  return collector.Take();
}

std::map<const ir::Var*, std::string> CollectUnboundValidShapeSymbols(const FunctionPtr& func,
                                                                      const std::vector<VarPtr>& dyn_vars) {
  std::map<const ir::Var*, std::string> origins;
  // Attribute every symbol that appears in a parameter's valid_shape but NOT in
  // any physical shape to the parameter that declares it. Such a symbol gets no
  // trailing %argN slot (CollectTensorShapeDynVars walks shape_ only) and is
  // bound at the call site, so the kernel cannot materialize it. Recording the
  // origin here lets GetVarName name the parameter if the symbol ever reaches
  // an emitted expression.
  std::set<const ir::Var*> shape_bound;
  for (const auto& dyn_var : dyn_vars) shape_bound.insert(dyn_var.get());
  for (const auto& param : func->params_) {
    auto tensor_type = ir::AsTensorTypeLike(param->GetType());
    if (!tensor_type) continue;
    std::vector<VarPtr> valid_vars;
    std::set<const ir::Var*> seen;
    for (const auto& dim : ir::GetEffectiveTensorValidShape(*tensor_type)) {
      CollectVarsFromShapeExprImpl(dim, seen, valid_vars);
    }
    // Report the author's parameter name, not its SSA-renamed form: the
    // diagnostic points at DSL source the user can actually edit.
    std::string param_name = ir::auto_name::GetCompatibleBaseName(param->name_hint_);
    if (param_name.empty()) param_name = param->name_hint_;
    for (const auto& valid_var : valid_vars) {
      if (shape_bound.count(valid_var.get()) == 0) {
        origins.emplace(valid_var.get(), param_name);
      }
    }
  }
  return origins;
}

}  // namespace pypto::codegen
