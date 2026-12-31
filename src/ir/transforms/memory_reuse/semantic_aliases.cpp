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
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/core/any_cast.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/buffer_ir_selection.h"
#include "pypto/ir/transforms/utils/buffer_view_analysis.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/memref_collectors.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/per_kernel_memory_planner.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/memory_reuse/internal.h"
#include "src/ir/transforms/memory_reuse/storage.h"
#include "src/ir/transforms/utils/allocation_cleanup.h"
#include "src/ir/transforms/utils/simt_utils.h"

namespace pypto {
namespace ir {
namespace memory_reuse {

bool LoopMayExecute(const StmtPtr& statement, bool after_first) {
  if (auto loop = As<ForStmt>(statement)) {
    const auto start = As<ConstInt>(loop->start_);
    const auto stop = As<ConstInt>(loop->stop_);
    const auto step = As<ConstInt>(loop->step_);
    if (!start || !stop || !step || step->value_ == 0) return true;
    const __int128 current =
        static_cast<__int128>(start->value_) + (after_first ? static_cast<__int128>(step->value_) : 0);
    return step->value_ > 0 ? current < stop->value_ : current > stop->value_;
  }
  if (auto loop = As<WhileStmt>(statement)) {
    if (auto condition = As<ConstBool>(loop->condition_)) return condition->value_;
  }
  return true;
}

namespace {

// ============================================================================
// Top-down target retargeting
//
// Walks nested control flow (ForStmt -> IfStmt -> branches) and, for each
// ForStmt's iter_arg / return_var chain, pushes the canonical target MemRef
// (= initValue's MemRef, established by InitMemRef) down through the yield
// graph. Producers along the chain are rewritten to land on the target:
//
//   - Unconstrained producers (plain matmul, move, etc.): retyped to write
//     directly to the target MemRef.
//   - Pinned producers (set_output_reuses_input, e.g. matmul_acc): we cannot
//     change their output MemRef, so we recurse onto the pinned-input var
//     and try to place that upstream.
//   - IfStmt return_vars: recurse into both branches' yield values with the
//     same target, and retype the return_var itself.
//
// Liveness check: one analysis walk numbers statements twice, once with each
// IfStmt's then arm first and once with its else arm first. A statement can
// execute after a definition iff it is later in both orderings; sibling arms
// are later in exactly one and are therefore excluded. Read/write events are
// indexed by overlapping physical-window component, so each query is O(log N)
// and the complete retargeting analysis remains O(N log N).
// ============================================================================

// Preserve an assemble source before its destination can overwrite the same
// storage family. The copy is explicit before planning, so every planner sees
// its lifetime, capacity and no-alias constraints. Exact self-writes stay views.
class SnapshotAssembleSources : public IRMutator {
 public:
  explicit SnapshotAssembleSources(const FunctionPtr& function) : views_(function->body_) {
    names_.Collect(function->body_, function->params_);
  }

  std::vector<StmtPtr> allocations;

 protected:
  ExprPtr VisitExpr_(const IterArgPtr& argument) override { return argument; }

  StmtPtr VisitStmt_(const AssignStmtPtr& assign) override {
    const auto call = As<Call>(assign->value_);
    if (call && IsOp(call, "tile.slice")) return IndexWindowOffsets(assign, call);
    if (!call || !IsOp(call, "tile.assemble")) return assign;
    const auto target = GetTileTypeWithMemRef(call->args_[0]->GetType());
    const auto source = AsVarLike(call->args_[1]);
    const auto source_type = source ? GetTileTypeWithMemRef(source->GetType()) : nullptr;
    if (!target || !source_type || source_type->GetMemorySpace() != MemorySpace::Vec ||
        target->GetMemorySpace() != MemorySpace::Vec ||
        GetDefinedMemRef(target)->base_ != GetDefinedMemRef(source_type)->base_) {
      return assign;
    }
    const auto slice = views_.Get(source).slice;
    if (slice && slice->args_[0] == call->args_[0] && structural_equal(slice->args_[2], call->args_[2])) {
      return assign;
    }
    const auto view = views_.Get(source);
    if (HasDisjointWindows(call, source_type, view)) return assign;
    const auto copied_source = view.window ? view.root : source;
    CHECK_SPAN(copied_source && (!view.window || view.slice), call->span_)
        << "Buffer IR overlapping assemble requires a window of a typed allocation";
    const auto copied_type = GetTileTypeWithMemRef(copied_source->GetType());
    const auto size = utils::StaticPhysicalAllocationBytes(copied_type, MemorySpace::Vec, nullptr);
    CHECK_SPAN(size, call->span_) << "Buffer IR assemble snapshots require a static source allocation";
    auto base = std::make_shared<Var>(names_.Fresh("mem_assemble_source_"), GetPtrType(), call->span_);
    auto memory = std::make_shared<MemRef>(base, int64_t{0}, *size, call->span_);
    allocations.push_back(CreateAllocStatement(memory, MemorySpace::Vec));
    auto [snapshot, copy] = CreateStorageMove(
        copied_source, memory, MemorySpace::Vec, [](const ExprPtr& value) { return value; },
        names_.Fresh("assemble_source_"));
    std::vector<StmtPtr> statements{copy};
    if (view.window) {
      const auto offsets = RootOffsets(view, call->span_);
      const auto valid = tile_view_semantics::GetEffectiveTileView(*source_type).valid_shape;
      auto window_call = OpRegistry::GetInstance().Create(
          "tile.slice",
          {snapshot, std::make_shared<MakeTuple>(source_type->shape_, call->span_),
           std::make_shared<MakeTuple>(offsets, call->span_),
           std::make_shared<MakeTuple>(valid, call->span_)},
          {}, call->span_);
      const auto old_memory = GetDefinedMemRef(source_type);
      // Rebase element coordinates onto the new allocation, never carry an
      // addressed parent's absolute byte origin into its snapshot.
      INTERNAL_CHECK_SPAN(view.row_bytes, call->span_) << "Internal error: missing window pitch";
      const auto pitch = std::make_shared<ConstInt>(*view.row_bytes, DataType::INDEX, call->span_);
      const auto element =
          std::make_shared<ConstInt>(source_type->dtype_.GetBit() / 8, DataType::INDEX, call->span_);
      const auto relative =
          AddByteOffsets(MulByteOffsets(offsets[0], pitch), MulByteOffsets(offsets[1], element));
      auto window_memory = std::make_shared<MemRef>(base, relative, old_memory->size_, call->span_);
      auto window = std::make_shared<Var>(names_.Fresh("assemble_window_"),
                                          CloneTypeWithMemRef(source_type, window_memory), call->span_);
      statements.push_back(std::make_shared<AssignStmt>(window, window_call, call->span_));
      snapshot = window;
    }
    auto args = call->args_;
    args[1] = snapshot;
    auto rewritten = std::make_shared<Call>(*call);
    rewritten->args_ = std::move(args);
    statements.push_back(std::make_shared<AssignStmt>(assign->var_, rewritten, assign->span_));
    return std::make_shared<SeqStmts>(statements, assign->span_);
  }

 private:
  std::vector<ExprPtr> RootOffsets(const BufferViewAnalysis::View& view, const Span& span) const {
    if (view.offsets) {
      return {std::make_shared<ConstInt>((*view.offsets)[0], DataType::INDEX, span),
              std::make_shared<ConstInt>((*view.offsets)[1], DataType::INDEX, span)};
    }
    const auto found = root_offsets_.find(view.slice.get());
    INTERNAL_CHECK_SPAN(found != root_offsets_.end(), span)
        << "Internal error: runtime window offsets must dominate their snapshot";
    return found->second;
  }

  StmtPtr IndexWindowOffsets(const AssignStmtPtr& assign, const CallPtr& call) {
    const auto view = views_.Get(assign->var_);
    if (view.offsets || !view.root) return assign;
    const auto parent = RootOffsets(views_.Get(call->args_[0]), call->span_);
    const auto offsets = As<MakeTuple>(call->args_[2]);
    INTERNAL_CHECK_SPAN(offsets && offsets->elements_.size() == 2, call->span_)
        << "Internal error: rank-2 slice offsets required";
    std::vector<StmtPtr> statements;
    std::vector<ExprPtr> cumulative;
    for (size_t axis = 0; axis < 2; ++axis) {
      auto offset = offsets->elements_[axis];
      if (GetScalarDtype(offset) != DataType::INDEX) offset = MakeCast(offset, DataType::INDEX);
      auto sum = AddByteOffsets(parent[axis], offset);
      if (!As<ConstInt>(sum) && !AsVarLike(sum)) {
        // Bind once at the slice's lexical definition. Descendants refer to
        // this SSA scalar instead of repeatedly expanding their ancestor tree.
        auto var = std::make_shared<Var>(names_.Fresh("window_offset_"), sum->GetType(), call->span_);
        statements.push_back(std::make_shared<AssignStmt>(var, sum, call->span_));
        sum = var;
      }
      cumulative.push_back(sum);
    }
    root_offsets_.emplace(call.get(), std::move(cumulative));
    statements.push_back(assign);
    return std::make_shared<SeqStmts>(statements, assign->span_);
  }

  bool HasDisjointWindows(const CallPtr& call, const TileTypePtr& source_type,
                          const BufferViewAnalysis::View& source) const {
    const auto target = views_.Get(call->args_[0]);
    if (!source.window || !source.root || target.window || !source.offsets || !source.row_bytes ||
        source.row_bytes != target.row_bytes || source_type->shape_.size() != 2) {
      return false;
    }
    // Assemble results retain the destination allocation under a new SSA name.
    // Compare physical origins without changing the logical root used by snapshots.
    const auto root_type = GetTileTypeWithMemRef(source.root->GetType());
    const auto target_type = GetTileTypeWithMemRef(call->args_[0]->GetType());
    if (!root_type || !target_type) return false;
    const auto root_memory = GetDefinedMemRef(root_type);
    const auto target_memory = GetDefinedMemRef(target_type);
    if (root_memory->base_ != target_memory->base_) return false;
    const auto root_origin = As<ConstInt>(root_memory->byte_offset_);
    const auto target_origin = As<ConstInt>(target_memory->byte_offset_);
    if (!root_origin || !target_origin || root_origin->value_ < 0 || target_origin->value_ < 0) return false;
    const auto offsets = As<MakeTuple>(call->args_[2]);
    if (!offsets || offsets->elements_.size() != 2) return false;
    const auto row = As<ConstInt>(offsets->elements_[0]);
    const auto col = As<ConstInt>(offsets->elements_[1]);
    const auto rows = As<ConstInt>(source_type->shape_[0]);
    const auto cols = As<ConstInt>(source_type->shape_[1]);
    if (!row || !col || !rows || !cols || row->value_ < 0 || col->value_ < 0 || rows->value_ <= 0 ||
        cols->value_ <= 0) {
      return false;
    }
    // Match the verifier's conservative first-to-last-byte envelope. Separate
    // columns across multiple rows may still require a snapshot under this
    // contract; do not replace it with a weaker rectangle-overlap check.
    const __int128 pitch = *source.row_bytes;
    const __int128 element = source_type->dtype_.GetBit() / 8;
    const __int128 source_start =
        root_origin->value_ + (*source.offsets)[0] * pitch + (*source.offsets)[1] * element;
    const __int128 target_start = target_origin->value_ + row->value_ * pitch + col->value_ * element;
    const __int128 bytes = (rows->value_ - 1) * pitch + cols->value_ * element;
    return source_start <= target_start ? target_start - source_start >= bytes
                                        : source_start - target_start >= bytes;
  }

  BufferViewAnalysis views_;
  StorageNameSupply names_;
  std::unordered_map<const Call*, std::vector<ExprPtr>> root_offsets_;
};

/// Describes where a TileType Var is defined.
struct VarDef {
  enum Kind { kAssign, kIfReturn, kForReturn, kWhileReturn, kIterArg, kUnknown };
  Kind kind = kUnknown;
  StmtPtr assign_stmt;   // AssignStmt (for kAssign)
  StmtPtr control_stmt;  // IfStmt/ForStmt/WhileStmt defining a control-flow result
  StmtPtr definition_stmt;
  StmtPtr nearest_loop;
  size_t return_idx = 0;  // index into control-flow return_vars_ or iter_args_
  IterArgPtr iter_arg;    // for kIterArg
  size_t order = 0;       // lexical statement order of the definition
};

// Known bounds exclude dead bodies and loops without a backedge. Unknown
// conditions remain conservative; widen arithmetic before advancing a For.

/// Walks the IR once to build definitions, lexical statement intervals and
/// per-statement VarLike accesses. Definitions keep only their nearest loop;
/// no per-definition ancestor-chain copies are required.
class DefMapVisitor : public IRVisitor {
 public:
  std::map<VarPtr, VarDef> defs;
  std::map<const IRNode*, size_t> stmt_order;
  std::map<const IRNode*, size_t> stmt_end_order;
  std::map<const IRNode*, std::set<VarPtr>> reads;
  std::map<const IRNode*, std::set<VarPtr>> writes;
  std::map<const IRNode*, std::set<VarPtr>> condition_reads;
  std::map<const IRNode*, std::set<VarPtr>> observation_reads;
  using BindingReads = std::map<VarPtr, std::vector<std::pair<const IRNode*, VarPtr>>>;
  BindingReads binding_reads;
  std::vector<LoopStmtPtr> loops;  // Lexical preorder
  std::set<const Var*> explicit_alloc_bases;
  std::set<const Var*> cross_core_alloc_bases;
  StmtPtr root;

  void Run(const StmtPtr& body) {
    root = body;
    VisitStmt(body);
    for (auto& [var, def] : defs) {
      (void)var;
      if (def.kind == VarDef::kIfReturn || def.kind == VarDef::kForReturn ||
          def.kind == VarDef::kWhileReturn) {
        def.order = stmt_end_order.at(def.control_stmt.get());
      }
    }
  }

 protected:
  void VisitStmt(const StmtPtr& stmt) override {
    if (!stmt) return;
    auto previous = current_stmt_;
    current_stmt_ = stmt;
    stmt_order.emplace(stmt.get(), next_order_++);
    IRVisitor::VisitStmt(stmt);
    stmt_end_order.emplace(stmt.get(), next_order_ - 1);
    current_stmt_ = previous;
  }

  void VisitStmt_(const SeqStmtsPtr& op) override {
    for (const auto& s : op->stmts_) VisitStmt(s);
  }

  void VisitStmt_(const AssignStmtPtr& op) override {
    if (auto base = GetExplicitAllocBase(op)) explicit_alloc_bases.insert(base.get());
    if (auto base = GetCrossCoreAllocBase(op)) cross_core_alloc_bases.insert(base.get());
    if (As<TileType>(op->var_->GetType())) {
      VarDef d;
      d.kind = VarDef::kAssign;
      d.assign_stmt = op;
      d.definition_stmt = op;
      d.nearest_loop = loop_stack_.empty() ? nullptr : loop_stack_.back();
      d.order = stmt_order.at(op.get());
      defs[op->var_] = d;
      writes[op.get()].insert(op->var_);
    }
    // Renames and zero-copy views bind storage without reading its payload.
    // Keep shape/offset operands as ordinary reads; defer only the source.
    if (As<TileType>(op->var_->GetType())) {
      if (auto source = AsVarLike(op->value_)) {
        if (payload_reachable_) binding_reads[op->var_].emplace_back(op.get(), source);
        reading_initializer_ = true;
        VisitExpr(op->value_);
        reading_initializer_ = false;
        return;
      }
      if (auto call = As<Call>(op->value_);
          call && call->op_ && op_predicates::IsBufferAliasingViewOp(call->op_->name_) &&
          OpRegistry::GetInstance().GetEntry(call->op_->name_).GetExecutionMemoryAccessEvidence() ==
              ExecutionMemoryAccessEvidence::NoAccess &&
          !call->args_.empty()) {
        if (auto source = AsVarLike(call->args_[0])) {
          if (payload_reachable_) binding_reads[op->var_].emplace_back(op.get(), source);
          reading_initializer_ = true;
          VisitExpr(call->args_[0]);
          reading_initializer_ = false;
          for (size_t i = 1; i < call->args_.size(); ++i) VisitExpr(call->args_[i]);
          // Debug/dependency attributes can independently consume payloads.
          for (const auto& [key, value] : call->attrs_) {
            (void)key;
            ForEachAttrExpr(value, [this](const ExprPtr& expr) { VisitExpr(expr); });
          }
          return;
        }
      }
    }
    if (op->value_) VisitExpr(op->value_);
  }

  void VisitStmt_(const SimtLaunchStmtPtr& op) override {
    for (const auto& dim : op->block_dims_) VisitExpr(dim);
    for (const auto& arg : op->args_) VisitExpr(arg);
    for (size_t i = 0; i < op->results_.size(); ++i) {
      if (!As<TileType>(op->results_[i]->GetType())) continue;
      // A launch is a storage definition, but not an assignment producer that
      // the retargeter may rewrite independently of its writable operand.
      // Unknown producer kinds take the existing conservative copy path.
      VarDef definition;
      definition.definition_stmt = op;
      definition.nearest_loop = loop_stack_.empty() ? nullptr : loop_stack_.back();
      definition.order = stmt_order.at(op.get());
      defs[op->results_[i]] = definition;
      writes[op.get()].insert(op->results_[i]);
      if (auto source = AsVarLike(op->args_[op->result_param_indices_[i]])) {
        writes[op.get()].insert(source);
      }
    }
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    VisitExpr(op->condition_);
    for (size_t i = 0; i < op->return_vars_.size(); ++i) {
      const auto& rv = op->return_vars_[i];
      if (!As<TileType>(rv->GetType())) continue;
      VarDef d;
      d.kind = VarDef::kIfReturn;
      d.control_stmt = op;
      d.definition_stmt = op;
      d.nearest_loop = loop_stack_.empty() ? nullptr : loop_stack_.back();
      d.return_idx = i;
      d.order = stmt_order.at(op.get());
      defs[rv] = d;
    }
    binding_stack_.push_back(op);
    VisitControlFlowBody(op->then_body_);
    if (op->HasElse()) VisitControlFlowBody(op->else_body_);
    binding_stack_.pop_back();
  }

  void VisitLoopStmt_(const LoopStmtPtr& loop) override {
    loops.push_back(loop);
    auto for_stmt = As<ForStmt>(loop);
    if (for_stmt) {
      VisitExpr(for_stmt->loop_var_);
      VisitExpr(for_stmt->start_);
      VisitExpr(for_stmt->stop_);
      VisitExpr(for_stmt->step_);
    }
    VisitLoopInitializers(loop);
    RegisterLoopBindings(loop, for_stmt ? VarDef::kForReturn : VarDef::kWhileReturn);
    loop_stack_.push_back(loop);
    if (auto while_stmt = As<WhileStmt>(loop)) {
      reading_condition_ = true;
      VisitExpr(while_stmt->condition_);
      reading_condition_ = false;
    }
    binding_stack_.push_back(loop);
    const bool saved_reachable = payload_reachable_;
    payload_reachable_ = payload_reachable_ && LoopMayExecute(loop, false);
    VisitControlFlowBody(loop->body_);
    payload_reachable_ = saved_reachable;
    binding_stack_.pop_back();
    loop_stack_.pop_back();
  }

  void VisitExpr_(const CallPtr& call) override {
    auto& registry = OpRegistry::GetInstance();
    const auto* entry =
        call->op_ && registry.IsRegistered(call->op_->name_) ? &registry.GetEntry(call->op_->name_) : nullptr;
    for (size_t i = 0; i < call->args_.size(); ++i) {
      const bool saved_binding = reading_initializer_;
      // A write-only destination does not consume its previous payload. Still
      // traverse computed operands: evaluating their subexpressions can read.
      if (entry && entry->GetIRStage() == OpIRStage::Functional &&
          !ArgEffectReads(entry->GetArgEffect(i, call->kwargs_)) && AsVarLike(call->args_[i])) {
        reading_initializer_ = true;
      }
      VisitExpr(call->args_[i]);
      reading_initializer_ = saved_binding;
    }
    for (const auto& [key, value] : call->attrs_) {
      (void)key;
      ForEachAttrExpr(value, [this](const ExprPtr& expr) { VisitExpr(expr); });
    }
  }

  void VisitExpr_(const IterArgPtr& argument) override {
    // The initializer is read at loop entry. A bound carry reads the current
    // iteration's value, not its initializer's old logical version again.
    VisitVarLike_(argument);
  }

  void VisitControlFlowBody(const ControlFlowBodyPtr& op) override {
    VisitStmt(op->stmts_);
    if (op->yield_values_.empty()) return;
    // Attribute boundary reads to the end of this region, after all local producers.
    const auto saved = current_stmt_;
    current_stmt_ = op;
    stmt_order[op.get()] = next_order_;
    stmt_end_order[op.get()] = next_order_++;
    for (size_t i = 0; i < op->yield_values_.size(); ++i) {
      auto source = AsVarLike(op->yield_values_[i]);
      // Forwarding a handle only observes its payload when the bound result
      // or next iteration's carry is consumed. Computed yields still read it.
      reading_initializer_ = source != nullptr && !binding_stack_.empty();
      VisitExpr(op->yield_values_[i]);
      reading_initializer_ = false;
      // Body reachability was established on entry; only a possible backedge
      // needs a separate check when registering the next carry binding.
      if (!payload_reachable_ || !source || binding_stack_.empty()) continue;
      const auto& owner = binding_stack_.back();
      if (i < owner->return_vars_.size()) {
        binding_reads[owner->return_vars_[i]].emplace_back(op.get(), source);
      }
      if (auto loop = As<LoopStmt>(owner);
          loop && LoopMayExecute(loop, true) && i < loop->iter_args_.size()) {
        binding_reads[loop->iter_args_[i]].emplace_back(op.get(), source);
      }
    }
    current_stmt_ = saved;
  }

  void VisitStmt_(const InCoreScopeStmtPtr& op) override { VisitStmt(op->body_); }
  void VisitStmt_(const ClusterScopeStmtPtr& op) override { VisitStmt(op->body_); }
  void VisitStmt_(const HierarchyScopeStmtPtr& op) override { VisitStmt(op->body_); }
  void VisitStmt_(const SpmdScopeStmtPtr& op) override { VisitStmt(op->body_); }

  void VisitVarLike_(const VarPtr& op) override {
    if (current_stmt_) reads[current_stmt_.get()].insert(op);
    if (payload_reachable_ && reading_condition_ && !reading_initializer_) {
      condition_reads[current_stmt_.get()].insert(op);
    }
    if (payload_reachable_ && !reading_initializer_ && current_stmt_) {
      observation_reads[current_stmt_.get()].insert(op);
    }
    IRVisitor::VisitVarLike_(op);
  }

 private:
  void VisitLoopInitializers(const LoopStmtPtr& loop) {
    for (const auto& argument : loop->iter_args_) {
      reading_initializer_ = AsVarLike(argument->initValue_) != nullptr;
      VisitExpr(argument->initValue_);
    }
    reading_initializer_ = false;
  }

  void RegisterLoopBindings(const LoopStmtPtr& loop, VarDef::Kind return_kind) {
    for (size_t i = 0; i < loop->iter_args_.size(); ++i) {
      const auto& argument = loop->iter_args_[i];
      if (!As<TileType>(argument->GetType())) continue;
      VarDef def;
      def.kind = VarDef::kIterArg;
      def.control_stmt = loop;
      def.definition_stmt = loop;
      def.nearest_loop = loop;
      def.return_idx = i;
      def.iter_arg = argument;
      def.order = stmt_order.at(loop.get());
      defs[argument] = def;
    }
    for (size_t i = 0; i < loop->return_vars_.size(); ++i) {
      const auto& result = loop->return_vars_[i];
      if (!As<TileType>(result->GetType())) continue;
      VarDef def;
      def.kind = return_kind;
      def.control_stmt = loop;
      def.definition_stmt = loop;
      def.nearest_loop = loop;
      def.return_idx = i;
      def.order = stmt_order.at(loop.get());
      defs[result] = def;
    }
  }

  IRNodePtr current_stmt_;
  bool payload_reachable_ = true;
  bool reading_condition_ = false;
  bool reading_initializer_ = false;
  std::vector<LoopStmtPtr> loop_stack_;
  std::vector<ControlFlowStmtPtr> binding_stack_;
  size_t next_order_ = 0;
};

struct VecJoin {
  IfStmtPtr branch;
  size_t position;
  VarPtr then_value;
  VarPtr else_value;
};

// Legacy yield repair writes the else result into the then window. Find
// divergent joins before any inner copy can clobber an observed input.
std::optional<VecJoin> FindVecJoin(const VarDef& definition) {
  if (definition.kind != VarDef::kIfReturn) return std::nullopt;
  const auto branch = As<IfStmt>(definition.control_stmt);
  if (!branch->HasElse()) return std::nullopt;
  const size_t position = definition.return_idx;
  const auto& then_values = branch->then_body_->yield_values_;
  const auto& else_values = branch->else_body_->yield_values_;
  if (position >= then_values.size() || position >= else_values.size()) return std::nullopt;
  const auto then_value = AsVarLike(then_values[position]);
  const auto else_value = AsVarLike(else_values[position]);
  if (!then_value || !else_value) return std::nullopt;
  const auto a = GetTileTypeWithMemRef(then_value->GetType());
  const auto b = GetTileTypeWithMemRef(else_value->GetType());
  // An inner repair can separate arms which still share a provisional
  // window here. Compare their final windows during bottom-up yield fixup.
  if (!SameKnownTileMemorySpace(a, b) || a->GetMemorySpace() != MemorySpace::Vec) return std::nullopt;
  return VecJoin{branch, position, then_value, else_value};
}

class BranchGatherStorageIndex : public DefMapVisitor {
 public:
  void Build(const StmtPtr& body, const std::vector<VarPtr>& parameters) {
    Run(body);
    IndexStorage(body, parameters);
  }

  void IndexStorage(const StmtPtr& body, const std::vector<VarPtr>& parameters) {
    alloc_sizes = memref_collectors::CollectAllocSizes(body);
    std::set<VarPtr> handles;
    for (const auto& parameter : parameters) handles.insert(parameter);
    for (const auto& [var, def] : defs) handles.insert(var);
    for (const auto& [stmt, vars] : reads) {
      for (const auto& var : vars) {
        handles.insert(var);
      }
    }
    for (const auto& var : handles) {
      const auto memory = GetTypeMemRef(var->GetType()).value_or(nullptr);
      if (!memory) continue;
      const auto def = defs.find(var);
      // Parameters and handles with unknown definitions have no branch locality.
      const auto order = def == defs.end() ? std::numeric_limits<size_t>::max() : def->second.order;
      definitions_by_base[memory->base_.get()].push_back(order);
    }
    for (auto& [base, definitions] : definitions_by_base) {
      std::sort(definitions.begin(), definitions.end());
    }
  }

  bool uses_manual_sync = false;
  std::map<const Var*, std::vector<size_t>> definitions_by_base;
  std::map<const Var*, size_t> use_counts;
  std::map<const Var*, uint64_t> alloc_sizes;
  std::set<const Var*> explicit_bases;

 protected:
  // Count occurrences, not statements. A yield of (g, g) has two readers
  // even though the def-use index records one set of reads per arm.
  void VisitVarLike_(const VarPtr& value) override {
    ++use_counts[value.get()];
    DefMapVisitor::VisitVarLike_(value);
  }

  void VisitStmt_(const AssignStmtPtr& assign) override {
    if (auto explicit_base = GetExplicitAllocBase(assign)) explicit_bases.insert(explicit_base.get());
    if (const auto call = As<Call>(assign->value_); call && call->HasAttr(kPipelineMembershipAttr)) {
      if (const auto memory = GetTypeMemRef(assign->var_->GetType()).value_or(nullptr)) {
        explicit_bases.insert(memory->base_.get());
      }
    }
    DefMapVisitor::VisitStmt_(assign);
  }

  void VisitExpr_(const MemRefPtr& memory) override { explicit_bases.insert(memory->base_.get()); }

  void VisitExpr_(const CallPtr& call) override {
    // Direct placement changes the pipe that writes the branch destination.
    // Leave functions with authored pipe ordering to their existing copy path.
    uses_manual_sync |= core_affinity::IsPipeBarrier(call) || IsOp(call, "system.set_flag") ||
                        IsOp(call, "system.wait_flag") || IsOp(call, "system.get_buf") ||
                        IsOp(call, "system.rls_buf");
    DefMapVisitor::VisitExpr_(call);
  }
};

bool IsWholeStaticVecTile(const TileTypePtr& tile) {
  if (!tile || tile->GetMemorySpace() != MemorySpace::Vec || tile->shape_.size() != 2) return false;
  const auto memory = GetDefinedMemRef(tile);
  if (memory->slot_count_ != 1 || memory->slot_index_ ||
      transform_utils::EvalConstInt(memory->byte_offset_) != 0 ||
      utils::StaticPhysicalAllocationBytes(tile, MemorySpace::Vec, nullptr) != memory->size_) {
    return false;
  }
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  if (!view.stride.empty() || (view.start_offset && transform_utils::EvalConstInt(view.start_offset) != 0) ||
      view.valid_shape.size() != tile->shape_.size()) {
    return false;
  }
  for (size_t i = 0; i < tile->shape_.size(); ++i) {
    const auto dim = As<ConstInt>(tile->shape_[i]);
    const auto valid = As<ConstInt>(view.valid_shape[i]);
    if (!dim || dim->value_ <= 0 || !valid || valid->value_ != dim->value_) return false;
  }
  return true;
}

bool HaveSameTileDescriptor(const TileTypePtr& a, const TileTypePtr& b) {
  return a->dtype_ == b->dtype_ &&
         tile_view_semantics::GetEffectiveTileView(*a) == tile_view_semantics::GetEffectiveTileView(*b);
}

class FoldBranchGatherMoves : public IRMutator {
 public:
  FoldBranchGatherMoves(const std::set<StmtPtr>& moves, const BranchGatherStorageIndex& index)
      : moves_(moves), index_(index) {}

  StmtPtr VisitStmt_(const IfStmtPtr& branch) override {
    const auto result = As<IfStmt>(IRMutator::VisitStmt_(branch));
    if (result->return_vars_.size() != 1 || !result->HasElse()) return result;
    const auto& body = result->else_body_;
    const auto& stmts = body->stmts_->stmts_;
    if (stmts.size() < 2 || !moves_.count(stmts.back())) return result;
    const auto move = As<AssignStmt>(stmts.back());
    const auto gather = As<AssignStmt>(stmts[stmts.size() - 2]);
    const auto call = gather ? As<Call>(gather->value_) : nullptr;
    if (!IsOp(call, "tile.mgather") || !move || body->yield_values_.size() != 1 ||
        body->yield_values_.front() != move->var_ || !CanFold(branch, gather, call, move)) {
      return result;
    }

    // Keep the branch result and the generated move's destination binding.
    // The gather retains its operands, attributes and scheduling position.
    auto statements = stmts;
    statements.pop_back();
    statements.back() = std::make_shared<AssignStmt>(move->var_, call, gather->span_);
    auto rewritten = MutableCopy(result);
    rewritten->else_body_ = body->WithStmts(std::move(statements));
    return rewritten;
  }

 private:
  bool IsFullStaticVecTile(const TileTypePtr& tile) const {
    if (!IsWholeStaticVecTile(tile)) return false;
    const auto memory = GetDefinedMemRef(tile);
    const auto* base = memory->base_.get();
    if (memory->is_pinned_ || index_.explicit_bases.count(base) || index_.use_counts.count(base)) {
      return false;
    }
    const auto size = index_.alloc_sizes.find(base);
    return size != index_.alloc_sizes.end() && size->second == memory->size_;
  }

  bool CanFold(const IfStmtPtr& branch, const AssignStmtPtr& gather, const CallPtr& call,
               const AssignStmtPtr& move) const {
    const auto copy = As<Call>(move->value_);
    if (!copy || copy->args_.size() != 1 || copy->args_.front() != gather->var_ || call->args_.size() != 2 ||
        !AsVarLike(call->args_[0]) || !AsVarLike(call->args_[1]) ||
        call->GetKwarg<MemorySpace>("target_memory", MemorySpace::Vec) != MemorySpace::Vec) {
      return false;
    }
    const auto uses = index_.use_counts.find(gather->var_.get());
    if (uses == index_.use_counts.end() || uses->second != 1) return false;
    const auto source = GetTileTypeWithMemRef(gather->var_->GetType());
    const auto result = GetTileTypeWithMemRef(branch->return_vars_.front()->GetType());
    const auto destination = GetTileTypeWithMemRef(move->var_->GetType());
    const auto& then_values = branch->then_body_->yield_values_;
    const auto other =
        then_values.size() == 1 ? GetTileTypeWithMemRef(then_values.front()->GetType()) : nullptr;
    if (!IsFullStaticVecTile(source) || !IsFullStaticVecTile(result) || !IsFullStaticVecTile(destination) ||
        !IsFullStaticVecTile(other)) {
      return false;
    }
    const auto source_ref = GetDefinedMemRef(source);
    const auto target = GetDefinedMemRef(destination);
    if (source_ref->size_ != target->size_ || MemRef::MayAlias(source_ref, target) ||
        !SamePhysicalWindow(target, GetDefinedMemRef(result)) ||
        !SamePhysicalWindow(target, GetDefinedMemRef(other))) {
      return false;
    }
    if (!HaveSameTileDescriptor(source, other) || !HaveSameTileDescriptor(source, result) ||
        !HaveSameTileDescriptor(source, destination)) {
      return false;
    }

    // The op requires a destination disjoint from its index storage. Count
    // references in its attributes as well so hidden dependencies stay intact.
    const auto& operands = index_.reads.at(gather.get());
    for (const auto& operand : operands) {
      const auto memory = GetTypeMemRef(operand->GetType()).value_or(nullptr);
      if (memory && MemRef::MayAlias(memory, target)) return false;
    }
    const auto& source_definitions = index_.definitions_by_base.at(source_ref->base_.get());
    if (source_definitions.size() != 1) return false;

    // Apart from the move and the resulting phi, each target handle must bind
    // inside the opposite arm. No independent handle can observe the new pipe
    // writing the target on the gather path, including on a loop backedge.
    const auto& definitions = index_.definitions_by_base.at(target->base_.get());
    const auto* then_statements = branch->then_body_->stmts_.get();
    const auto first =
        std::lower_bound(definitions.begin(), definitions.end(), index_.stmt_order.at(then_statements));
    const auto last = std::upper_bound(first, definitions.end(), index_.stmt_end_order.at(then_statements));
    return static_cast<size_t>(last - first) + 2 == definitions.size();
  }

  const std::set<StmtPtr>& moves_;
  const BranchGatherStorageIndex& index_;
};

using SelectionComponents = std::map<const Var*, std::vector<VarPtr>>;

std::set<const Var*> FindSingleSlotSelections(const FunctionPtr& function, const DefMapVisitor& index,
                                              const SelectionComponents& components,
                                              const std::set<const Var*>& protected_bases);

// Plan uniform compiler-owned storage selections before YieldFixup. The plan
// separates slot ownership/lifetime decisions from the structured-SSA rewrite.
// Definitions and binding edges are indexed once; union/find and cached slot
// resolution keep the analysis O(N log N). Loop storage retains its existing
// path; this repair only selects between two existing producer windows.
StorageSelectionPlan BuildStorageSelectionPlan(const FunctionPtr& function) {
  const auto& body = function->body_;
  const auto& parameters = function->params_;
  DefMapVisitor index;
  index.Run(body);
  StorageNameSupply names;
  names.Collect(body, parameters);
  struct StorageContracts : IRVisitor {
    std::set<const Var*> bases;
    std::set<const Var*> pipeline_bases;
    std::set<const Var*> written_values;
    void VisitExpr_(const IterArgPtr&) override {}
    // Protect every window touched by a loop. Do not recurse again here:
    // collecting each outermost loop subtree once keeps the scan linear.
    void VisitLoopStmt_(const LoopStmtPtr& loop) override {
      struct LoopWindows : memref_collectors::MemRefWithSpaceCollector {
        std::set<const IterArg*> seen;
        void VisitExpr_(const IterArgPtr& argument) override {
          if (seen.insert(argument.get()).second) IRVisitor::VisitExpr_(argument);
        }
      } windows;
      windows.VisitStmt(loop);
      for (const auto& entry : windows.memrefs) bases.insert(entry.first->base_.get());
    }
    void VisitExpr_(const CallPtr& call) override {
      if (const auto target = op_predicates::BuiltinWritebackArgIndex(call->op_, call->args_.size())) {
        if (const auto value = AsVarLike(call->args_[*target])) written_values.insert(value.get());
      }
      IRVisitor::VisitExpr_(call);
    }
    void VisitStmt_(const AssignStmtPtr& assign) override {
      if (const auto call = As<Call>(assign->value_);
          call && !call->GetAttr<std::string>(kPipelineMembershipAttr, std::string()).empty()) {
        if (const auto memory = GetTypeMemRef(assign->var_->GetType())) {
          pipeline_bases.insert((*memory)->base_.get());
        }
      }
      if (auto base = GetExplicitAllocBase(assign)) bases.insert(base.get());
      IRVisitor::VisitStmt_(assign);
    }
  } contracts;
  for (const auto& parameter : parameters) {
    if (const auto memory = GetTypeMemRef(parameter->GetType())) {
      contracts.bases.insert((*memory)->base_.get());
    }
  }
  contracts.VisitStmt(body);

  std::map<const Var*, const Var*> parents;
  std::map<const Var*, size_t> ranks;
  std::function<const Var*(const Var*)> find = [&](const Var* value) -> const Var* {
    auto [position, fresh] = parents.emplace(value, value);
    if (!fresh && position->second != value) position->second = find(position->second);
    return position->second;
  };
  auto join = [&](const Var* a, const Var* b) {
    a = find(a);
    b = find(b);
    if (a == b) return;
    if (ranks[a] < ranks[b]) std::swap(a, b);
    parents[b] = a;
    if (ranks[a] == ranks[b]) ++ranks[a];
  };
  for (const auto& [value, bindings] : index.binding_reads) {
    for (const auto& [statement, source] : bindings) {
      (void)statement;
      join(value.get(), source.get());
    }
  }
  SelectionComponents components;
  std::map<const Var*, const Var*> storage_owners;
  for (const auto& [value, definition] : index.defs) {
    (void)definition;
    const auto owner = find(value.get());
    components[owner].push_back(value);
    if (const auto memory = GetTypeMemRef(value->GetType())) {
      const auto* base = (*memory)->base_.get();
      const auto [position, fresh] = storage_owners.emplace(base, owner);
      // Resolved aliases can share a window without an SSA binding edge. Do
      // not migrate one family while leaving such another owner behind.
      if (!fresh && position->second != owner) contracts.bases.insert(base);
    }
  }

  auto reuse_protected_bases = contracts.bases;
  reuse_protected_bases.insert(contracts.pipeline_bases.begin(), contracts.pipeline_bases.end());
  const auto single_slot = FindSingleSlotSelections(function, index, components, reuse_protected_bases);
  StorageSelectionPlan plan;
  const auto integer = [](uint64_t value, const Span& span) -> ExprPtr {
    return std::make_shared<ConstInt>(static_cast<int64_t>(value), DataType::INDEX, span);
  };
  // A branch-local SSA rename can still select an incoming value, as in
  // `else: selected = b`. Cache the origin order across rename chains.
  std::map<const Var*, size_t> origin_orders;
  std::function<size_t(const VarPtr&)> origin_order = [&](const VarPtr& value) -> size_t {
    const auto [position, fresh] = origin_orders.emplace(value.get(), std::numeric_limits<size_t>::max());
    if (!fresh) return position->second;
    const auto found = index.defs.find(value);
    if (found == index.defs.end()) return position->second;
    const auto& definition = found->second;
    position->second = definition.order;
    if (definition.kind == VarDef::kAssign) {
      if (const auto source = AsVarLike(As<AssignStmt>(definition.assign_stmt)->value_)) {
        position->second = origin_order(source);
      }
    }
    return position->second;
  };
  for (const auto& [root, members] : components) {
    bool valid = true;
    bool selection = false;
    bool divergent = false;
    MemRefPtr first;
    TypePtr signature;
    std::vector<VarPtr> producers;
    for (const auto& value : members) {
      const auto& definition = index.defs.at(value);
      if (definition.kind != VarDef::kAssign && definition.kind != VarDef::kIfReturn) {
        valid = false;
        break;
      }
      const auto tile = GetTileTypeWithMemRef(value->GetType());
      if (!tile || !tile->GetMemorySpace() || tile->shape_.empty()) {
        valid = false;
        break;
      }
      const auto static_extent = [](const ExprPtr& extent) {
        const auto constant = As<ConstInt>(extent);
        return constant && constant->value_ > 0;
      };
      const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
      // Only full implicit descriptors can be reconstructed by tile.create.
      // Keep other descriptor adaptations outside this control-flow repair.
      if (view != tile_view_semantics::GetImplicitTileView(tile->shape_, tile->GetMemorySpace()) ||
          (*tile->GetMemorySpace() != MemorySpace::Vec && *tile->GetMemorySpace() != MemorySpace::Mat &&
           *tile->GetMemorySpace() != MemorySpace::Acc)) {
        valid = false;
        break;
      }
      // This lowering selects storage, not geometry. Dynamic validity and
      // strided views need an explicit descriptor contract beyond slot choice.
      const auto memory = GetDefinedMemRef(tile);
      if (!std::all_of(tile->shape_.begin(), tile->shape_.end(), static_extent) || memory->slot_count_ != 1 ||
          contracts.bases.count(memory->base_.get()) || contracts.written_values.count(value.get()) ||
          !As<ConstInt>(memory->byte_offset_) || As<ConstInt>(memory->byte_offset_)->value_ != 0) {
        valid = false;
        break;
      }
      const auto stripped = CloneTypeWithoutMemRef(tile);
      if (signature && (!structural_equal(signature, stripped) || first->size_ != memory->size_)) {
        valid = false;
        break;
      }
      signature = stripped;
      if (!first) first = memory;
      divergent |= !SamePhysicalWindow(first, memory);
      if (definition.kind == VarDef::kAssign) {
        const auto assign = As<AssignStmt>(definition.assign_stmt);
        if (const auto source = AsVarLike(assign->value_)) {
          valid &= index.defs.count(source) != 0;
        } else {
          const auto call = As<Call>(assign->value_);
          auto& registry = OpRegistry::GetInstance();
          // Only a registered fresh output may choose another allocation.
          // In-place/writeback results and NoAccess views retain their source
          // storage; an ordinary SSA rename was handled above.
          if (!call || !call->op_ || !registry.IsRegistered(call->op_->name_) ||
              op_predicates::OutputInheritsSourceBuffer(call->op_->name_)) {
            valid = false;
            break;
          }
          producers.push_back(value);
        }
      } else {
        if (definition.kind == VarDef::kIfReturn) {
          // Fresh branch-local results retain the existing packing/retargeting
          // path. A pool is needed when an arm selects an already existing value.
          if (const auto found = index.binding_reads.find(value); found != index.binding_reads.end()) {
            for (const auto& [statement, source] : found->second) {
              (void)statement;
              selection |= origin_order(source) < index.stmt_order.at(definition.control_stmt.get());
            }
          }
        }
      }
    }
    for (const auto& value : members) {
      if (const auto found = index.binding_reads.find(value); found != index.binding_reads.end()) {
        for (const auto& [statement, source] : found->second) {
          (void)statement;
          if (!index.defs.count(source)) valid = false;  // Borrowed source.
        }
      }
    }
    if (!valid || !selection || !divergent || producers.size() != 2) continue;
    std::sort(producers.begin(), producers.end(), [&](const VarPtr& a, const VarPtr& b) {
      return index.defs.at(a).order < index.defs.at(b).order;
    });
    const bool share = single_slot.count(root) != 0;
    const uint64_t count = share ? 1 : 2;
    if (first->size_ > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / count) continue;
    std::map<const Var*, uint64_t> producer_slots;
    for (size_t i = 0; i < producers.size(); ++i) producer_slots[producers[i].get()] = share ? 0 : i;
    const auto bytes = first->size_;
    const auto base =
        std::make_shared<Var>(names.Fresh("mem_storage_selection_"), GetPtrType(), first->span_);
    const auto allocation = std::make_shared<MemRef>(base, int64_t{0}, bytes * count, first->span_);
    plan.allocations.push_back(
        CreateAllocStatement(allocation, *As<TileType>(members.front()->GetType())->GetMemorySpace()));
    std::function<ExprPtr(const VarPtr&)> slot = [&](const VarPtr& value) -> ExprPtr {
      if (const auto found = plan.indices.find(value.get()); found != plan.indices.end()) {
        return found->second;
      }
      const auto& definition = index.defs.at(value);
      ExprPtr result;
      if (definition.kind == VarDef::kAssign) {
        if (const auto source = AsVarLike(As<AssignStmt>(definition.assign_stmt)->value_)) {
          result = slot(source);
        } else {
          result = integer(producer_slots.at(value.get()), value->span_);
        }
      } else {
        result = std::make_shared<Var>(names.Fresh(value->name_hint_ + "_slot_"),
                                       std::make_shared<ScalarType>(DataType::INDEX), value->span_);
      }
      plan.indices[value.get()] = result;
      return result;
    };
    for (const auto& value : members) {
      const auto selected = slot(value);
      // A coalesced selection has one ordinary static window. Keep the scalar
      // yields for the existing SSA rewrite, but never use their result as an
      // address or as multi-slot metadata for this single-slot allocation.
      // PTOAS inserts synchronization for accesses to the shared window.
      auto memory =
          share ? std::make_shared<MemRef>(base, int64_t{0}, bytes, value->span_)
                : std::make_shared<MemRef>(base, MulByteOffsets(selected, integer(bytes, value->span_)),
                                           bytes, value->span_, false, count, selected);
      auto tile = std::make_shared<Var>(value->name_hint_, CloneTypeWithMemRef(value->GetType(), memory),
                                        value->span_);
      plan.indices[tile.get()] = selected;
      plan.tiles[value.get()] = std::move(tile);
    }
  }
  return plan;
}

// Share payload demand with both legacy coalescing and Buffer IR loop-input
// isolation. Forwarding bindings must not become reads in either storage path.
std::map<const IRNode*, std::set<VarPtr>> BuildPayloadObservations(
    const std::map<VarPtr, VarDef>& defs, const std::map<const IRNode*, std::set<VarPtr>>& observation_reads,
    const DefMapVisitor::BindingReads& binding_reads) {
  auto effective_observations = observation_reads;
  std::set<VarPtr> observed_loop_values;
  std::vector<VarPtr> pending_loop_values;
  auto observe_loop_value = [&](const VarPtr& var) {
    const auto def = defs.find(var);
    if (def != defs.end() &&
        (def->second.kind == VarDef::kIterArg || def->second.kind == VarDef::kForReturn ||
         def->second.kind == VarDef::kWhileReturn || def->second.kind == VarDef::kIfReturn ||
         binding_reads.count(var) != 0) &&
        observed_loop_values.insert(var).second) {
      pending_loop_values.push_back(var);
    }
  };
  for (const auto& [stmt, vars] : observation_reads) {
    (void)stmt;
    for (const auto& var : vars) observe_loop_value(var);
  }
  while (!pending_loop_values.empty()) {
    const auto value = pending_loop_values.back();
    pending_loop_values.pop_back();
    // Activate forwarding edges only on demand; an unused yield is not a
    // physical read. Each binding and edge is processed at most once.
    if (auto bindings = binding_reads.find(value); bindings != binding_reads.end()) {
      for (const auto& [stmt, source] : bindings->second) {
        effective_observations[stmt].insert(source);
        observe_loop_value(source);
      }
    }
    const auto& def = defs.at(value);
    IterArgPtr argument = def.iter_arg;
    if (def.kind == VarDef::kForReturn) {
      auto loop = As<ForStmt>(def.control_stmt);
      if (!loop || def.return_idx >= loop->iter_args_.size()) continue;
      auto start = As<ConstInt>(loop->start_);
      auto stop = As<ConstInt>(loop->stop_);
      auto step = As<ConstInt>(loop->step_);
      // Compare bounds directly: computing stop-start or a trip count could
      // overflow. Unknown bounds conservatively retain the zero-trip path.
      if (start && stop && step &&
          ((step->value_ > 0 && start->value_ < stop->value_) ||
           (step->value_ < 0 && start->value_ > stop->value_))) {
        continue;
      }
      argument = loop->iter_args_[def.return_idx];
    } else if (def.kind == VarDef::kWhileReturn) {
      auto loop = As<WhileStmt>(def.control_stmt);
      if (!loop || def.return_idx >= loop->iter_args_.size()) continue;
      argument = loop->iter_args_[def.return_idx];
    }
    if (!argument) continue;
    if (auto initial = AsVarLike(argument->initValue_)) {
      effective_observations[def.definition_stmt.get()].insert(initial);
      observe_loop_value(initial);
    }
  }
  return effective_observations;
}

/// A second lexical numbering with every IfStmt's arms visited in reverse.
/// In structured control flow, statement A can execute before statement B iff
/// A precedes B in both this ordering and DefMapVisitor's then-first ordering.
class ReverseBranchOrderVisitor : public IRVisitor {
 public:
  std::map<const IRNode*, size_t> stmt_order;
  std::map<const IRNode*, size_t> stmt_end_order;

  void Run(const StmtPtr& body) { VisitStmt(body); }

 protected:
  // Expressions contain no lexical statements; in particular, do not expand
  // an IterArg's initializer tree while computing statement-only numbering.
  void VisitExpr(const ExprPtr&) override {}

  void VisitStmt(const StmtPtr& stmt) override {
    if (!stmt) return;
    stmt_order.emplace(stmt.get(), next_order_++);
    IRVisitor::VisitStmt(stmt);
    stmt_end_order.emplace(stmt.get(), next_order_ - 1);
  }

  void VisitControlFlowBody(const ControlFlowBodyPtr& body) override {
    VisitStmt(body->stmts_);
    stmt_order.emplace(body.get(), next_order_);
    stmt_end_order.emplace(body.get(), next_order_++);
    for (const auto& value : body->yield_values_) VisitExpr(value);
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    VisitExpr(op->condition_);
    if (op->HasElse()) VisitControlFlowBody(op->else_body_);
    VisitControlFlowBody(op->then_body_);
    for (const auto& return_var : op->return_vars_) VisitExpr(return_var);
  }

 private:
  size_t next_order_ = 0;
};

/// Visits a stmt subtree and collects the MemRef base Ptrs of every *read*
/// of a TileType Var.  Writes (the LHS of an AssignStmt) are intentionally
/// excluded; every other stmt/expression kind dispatches through the default
/// IRVisitor traversal, so new stmt types are covered automatically.
class ExprReadBaseCollector : public IRVisitor {
 public:
  explicit ExprReadBaseCollector(const std::map<VarPtr, TypePtr>* rewrites = nullptr) : rewrites_(rewrites) {}

  std::set<const Var*> bases;

  void VisitVarLike_(const VarPtr& var) override {
    // The access indexes still name the original allocation, but a pending
    // retype can make this operand alias the proposed destination as well.
    RecordBase(var->GetType());
    if (rewrites_) {
      if (auto it = rewrites_->find(var); it != rewrites_->end()) {
        RecordBase(it->second);
      }
    }
    IRVisitor::VisitVarLike_(var);
  }

  void VisitExpr_(const IterArgPtr& argument) override {
    const auto* context = PassContext::Current();
    if (context && context->GetEnableBufferIR()) {
      VisitVarLike_(argument);
    } else {
      IRVisitor::VisitExpr_(argument);
    }
  }

  void VisitStmt_(const AssignStmtPtr& op) override {
    // Skip op->var_ — the LHS is a definition, not a read.
    if (op->value_) VisitExpr(op->value_);
  }

 private:
  void RecordBase(const TypePtr& type) {
    if (auto tile = GetTileTypeWithMemRef(type)) bases.insert(GetDefinedMemRef(tile)->base_.get());
  }

  const std::map<VarPtr, TypePtr>* rewrites_;
};

/// Range-maximum index over events (primary lexical order, reverse-branch
/// lexical order). A query succeeds when an event lies in the primary interval
/// and is also after the lower bound in the reverse ordering.
class ReachableEventIndex {
 public:
  void Build(std::vector<std::pair<size_t, size_t>> events, bool active = true) {
    if (events.empty()) return;
    std::sort(events.begin(), events.end());
    events.erase(std::unique(events.begin(), events.end()), events.end());
    size_ = 1;
    while (size_ < events.size()) size_ *= 2;
    primary_.reserve(events.size());
    max_reverse_.assign(size_ * 2, 0);
    for (size_t i = 0; i < events.size(); ++i) {
      primary_.push_back(events[i].first);
      max_reverse_[size_ + i] = active ? events[i].second + 1 : 0;
    }
    for (size_t i = size_; i-- > 1;) {
      max_reverse_[i] = std::max(max_reverse_[i * 2], max_reverse_[i * 2 + 1]);
    }
  }

  // Activate observations in logical-definition order for loop-entry queries.
  void Activate(size_t primary, size_t reverse) {
    size_t node = size_ + static_cast<size_t>(std::lower_bound(primary_.begin(), primary_.end(), primary) -
                                              primary_.begin());
    max_reverse_[node] = std::max(max_reverse_[node], reverse + 1);
    while (node > 1) {
      node /= 2;
      max_reverse_[node] = std::max(max_reverse_[node * 2], max_reverse_[node * 2 + 1]);
    }
  }

  [[nodiscard]] bool HasAfter(size_t primary_begin, size_t primary_end, size_t reverse_lower) const {
    if (primary_.empty() || primary_begin > primary_end) return false;
    size_t left = static_cast<size_t>(std::lower_bound(primary_.begin(), primary_.end(), primary_begin) -
                                      primary_.begin());
    size_t right = static_cast<size_t>(std::upper_bound(primary_.begin(), primary_.end(), primary_end) -
                                       primary_.begin());
    left += size_;
    right += size_;
    size_t maximum = 0;
    while (left < right) {
      if (left & 1U) maximum = std::max(maximum, max_reverse_[left++]);
      if (right & 1U) maximum = std::max(maximum, max_reverse_[--right]);
      left /= 2;
      right /= 2;
    }
    return maximum > reverse_lower + 1;
  }

 private:
  std::vector<size_t> primary_;
  std::vector<size_t> max_reverse_;
  size_t size_ = 0;
};

// Both selection paths query the allocator's constraints by original base.
// Build this index lazily, once per analysis, after proving a candidate dead.
struct SelectionConstraints {
  std::set<const Var*> blocked_bases;
  std::set<const Var*> load_bases;
  std::set<const Var*> tpop_bases;
  std::map<const Var*, std::set<const Var*>> forbidden;

  static const Var* BaseOf(const Var* value) {
    const auto memory = GetTypeMemRef(value->GetType());
    return memory ? (*memory)->base_.get() : nullptr;
  }

  explicit SelectionConstraints(const FunctionPtr& function) {
    const auto constraints = CollectStorageSelectionConstraints(function);
    const auto& hazards = constraints.target_hazard_inputs;
    blocked_bases.insert(hazards.written_workspace_bases.begin(), hazards.written_workspace_bases.end());
    for (const auto* value : hazards.load_derived) load_bases.insert(BaseOf(value));
    for (const auto* value : hazards.reads_tpop) tpop_bases.insert(BaseOf(value));
    for (const auto& [writer, operands] : constraints.forbid_alias) {
      for (const auto& operand : operands) forbidden[BaseOf(writer)].insert(BaseOf(operand.get()));
    }
  }

  bool Forbids(const Var* writer, const Var* input) const {
    const auto found = forbidden.find(writer);
    return found != forbidden.end() && found->second.count(input);
  }

  bool CanOverwrite(const Var* writer, const Var* target, const Var* original) const {
    bool load = false;
    bool tpop = false;
    for (const auto* base : {writer, target, original}) {
      if (blocked_bases.count(base)) return false;
      load |= load_bases.count(base) != 0;
      tpop |= tpop_bases.count(base) != 0;
    }
    // Preserve split-AIV load/tpop separation and both directions of no-alias.
    if (load && tpop) return false;
    for (const auto* base : {target, original}) {
      if (Forbids(writer, base) || Forbids(base, writer)) return false;
    }
    return true;
  }
};

// Prove an optional overwrite before fixing the pool's capacity. This deliberately
// handles one Tile-valued If and two fresh producers per component. Loop-touched
// storage, views and other existing selection exclusions stay conservative.
// A renamed old value retains its origin even when the rename is after the If;
// the selected result is a distinct logical value, whose post-If reads are safe.
// Fixed traversals, cached origins and indexed queries keep the work O(N log N).
std::set<const Var*> FindSingleSlotSelections(const FunctionPtr& function, const DefMapVisitor& index,
                                              const SelectionComponents& components,
                                              const std::set<const Var*>& protected_bases) {
  ReverseBranchOrderVisitor reverse;
  reverse.Run(function->body_);
  std::map<const Var*, const Var*> origins;
  std::function<const Var*(const VarPtr&)> origin = [&](const VarPtr& value) -> const Var* {
    const auto [position, fresh] = origins.emplace(value.get(), value.get());
    if (!fresh) return position->second;
    const auto definition = index.defs.find(value);
    if (definition != index.defs.end() && definition->second.kind == VarDef::kAssign) {
      if (auto source = AsVarLike(As<AssignStmt>(definition->second.assign_stmt)->value_)) {
        position->second = origin(source);
      }
    }
    return position->second;
  };
  std::map<const Var*, std::vector<std::pair<size_t, size_t>>> events;
  for (const auto& [statement, values] : index.observation_reads) {
    for (const auto& value : values) {
      if (!As<TileType>(value->GetType())) continue;
      // One-based event coordinates also let the query include reads in the
      // overwriting producer itself, which still requires the old payload.
      events[origin(value)].emplace_back(index.stmt_order.at(statement) + 1,
                                         reverse.stmt_order.at(statement) + 1);
    }
  }
  std::map<const Var*, ReachableEventIndex> reads;
  for (auto& [value, observations] : events) reads[value].Build(std::move(observations));

  std::optional<SelectionConstraints> constraints;
  std::set<const Var*> result;
  for (const auto& [root, members] : components) {
    VarPtr selected;
    std::vector<VarPtr> producers;
    std::set<const Var*> bases;
    bool eligible = true;
    for (const auto& value : members) {
      const auto& definition = index.defs.at(value);
      const auto tile = GetTileTypeWithMemRef(value->GetType());
      if (!tile || tile->GetMemorySpace() != MemorySpace::Vec ||
          protected_bases.count(SelectionConstraints::BaseOf(value.get()))) {
        eligible = false;
        break;
      }
      bases.insert(SelectionConstraints::BaseOf(value.get()));
      if (definition.kind == VarDef::kIfReturn) {
        if (selected) {
          eligible = false;
          break;
        }
        selected = value;
      } else if (definition.kind == VarDef::kAssign) {
        if (!AsVarLike(As<AssignStmt>(definition.assign_stmt)->value_)) producers.push_back(value);
      } else {
        eligible = false;
        break;
      }
    }
    if (!eligible || !selected || producers.size() != 2) continue;
    if (index.defs.at(producers[0]).order > index.defs.at(producers[1]).order) {
      std::swap(producers[0], producers[1]);
    }
    const auto& previous = index.defs.at(producers[0]);
    const auto& overwrite = index.defs.at(producers[1]);
    const auto* branch = index.defs.at(selected).control_stmt.get();
    const auto branch_begin = index.stmt_order.at(branch);
    // The old producer must precede the If in BOTH traversals. The replacement
    // must be inside it. Merely appearing earlier in a sibling arm is not enough.
    if (previous.order >= branch_begin || overwrite.order <= branch_begin ||
        overwrite.order > index.stmt_end_order.at(branch) ||
        reverse.stmt_order.at(previous.definition_stmt.get()) >= reverse.stmt_order.at(branch)) {
      continue;
    }
    const auto observations = reads.find(producers[0].get());
    if (observations != reads.end() &&
        observations->second.HasAfter(overwrite.order + 1, index.stmt_end_order.at(index.root.get()) + 1,
                                      reverse.stmt_order.at(overwrite.definition_stmt.get()))) {
      continue;
    }
    if (!constraints) constraints.emplace(function);
    bool has_load = false;
    bool has_tpop = false;
    for (const auto* base : bases) {
      if (constraints->blocked_bases.count(base)) eligible = false;
      has_load |= constraints->load_bases.count(base) != 0;
      has_tpop |= constraints->tpop_bases.count(base) != 0;
      if (const auto found = constraints->forbidden.find(base); found != constraints->forbidden.end()) {
        for (const auto* operand : found->second) {
          if (bases.count(operand)) eligible = false;
        }
      }
    }
    // This optional optimization never relaxes a target separation based on
    // a different lifetime interpretation from the ordinary allocator.
    if (eligible && !(has_load && has_tpop)) result.insert(root);
  }
  return result;
}

/// A read observes an old handle only if it is defined before the If and
/// the read follows the whole If in BOTH branch orders. A sibling arm of an
/// enclosing If can follow in just one order. Sweep queries by If entry and
/// activate older handles in the same dual-order index used for loop entries.
/// Each read and each yield costs O(log N), with O(N) total space.
class VersionedReachableEventIndex {
 public:
  struct Event {
    size_t primary;
    size_t reverse;
    size_t definition;
  };

  void AddQuery(size_t begin, size_t end, size_t reverse_end) {
    queries_.try_emplace(begin, Query{end, reverse_end});
  }

  void Build(std::vector<Event> events) {
    if (queries_.empty()) return;
    std::vector<std::pair<size_t, size_t>> positions;
    positions.reserve(events.size());
    for (const auto& event : events) positions.emplace_back(event.primary, event.reverse);
    ReachableEventIndex reads;
    reads.Build(std::move(positions), false);
    std::sort(events.begin(), events.end(),
              [](const auto& lhs, const auto& rhs) { return lhs.definition < rhs.definition; });
    size_t next = 0;
    for (auto& [begin, query] : queries_) {
      while (next < events.size() && events[next].definition < begin) {
        const auto& event = events[next++];
        reads.Activate(event.primary, event.reverse);
      }
      query.observed = reads.HasAfter(query.end + 1, std::numeric_limits<size_t>::max(), query.reverse_end);
    }
  }

  [[nodiscard]] bool ObservedAfter(size_t begin) const {
    const auto query = queries_.find(begin);
    // An unindexed producer must never authorize destructive reuse.
    return query == queries_.end() || query->second.observed;
  }

 private:
  struct Query {
    size_t end;
    size_t reverse_end;
    bool observed = false;
  };
  std::map<size_t, Query> queries_;
};

/// Index old-value observations before selecting private loop-entry storage.
/// An observation through a handle defined before the loop requires isolation.
/// An observation can recur only in an enclosing loop entered after its
/// logical definition. Index those loop intervals without walking ancestors.
/// The fixed walk and indexed version queries cost O(N log N), including fanout.
class LoopInputIsolation : public IRVisitor {
 public:
  std::map<VarPtr, TypePtr> rewrites;
  std::map<const IterArg*, VarPtr> initializers;
  std::map<const Stmt*, std::vector<StmtPtr>> entries;
  std::vector<StmtPtr> allocations;

  void Plan(const StmtPtr& body, const std::vector<VarPtr>& parameters, bool recurrence_only,
            bool protect_vec_joins) {
    recurrence_only_ = recurrence_only;
    names_.Collect(body, parameters);
    DefMapVisitor demand;
    demand.Run(body);
    cross_core_bases_ = std::move(demand.cross_core_alloc_bases);
    if (protect_vec_joins && recurrence_only) {
      // A divergent Vec join still names its then input until yield repair. Index
      // provisional bases once so renames and forwarding carries are covered.
      for (const auto& [value, def] : demand.defs) {
        if (!FindVecJoin(def)) continue;
        const auto tile = GetTileTypeWithMemRef(value->GetType());
        if (tile && tile->GetMemorySpace() == MemorySpace::Vec) {
          join_result_bases_.insert(GetDefinedMemRef(tile)->base_.get());
        }
      }
    }
    payload_observations_ =
        BuildPayloadObservations(demand.defs, demand.observation_reads, demand.binding_reads);
    ReverseBranchOrderVisitor reverse;
    reverse.Run(body);
    reverse_order_ = std::move(reverse.stmt_order);
    for (const auto& parameter : parameters) {
      if (auto tile = GetTileTypeWithMemRef(parameter->GetType())) {
        incoming_bases_.insert(GetDefinedMemRef(tile)->base_.get());
      }
    }
    VisitStmt(body);
    struct Observation {
      const Var* base;
      size_t position;
      size_t reverse;
      size_t definition;
    };
    std::vector<Observation> observations;
    std::map<const Var*, std::vector<std::pair<size_t, size_t>>> reachable_events;
    std::map<const Var*, std::vector<std::pair<size_t, size_t>>> recurring_events;
    for (const auto& [var, loop] : recurring_reads_) {
      const auto* base = GetDefinedMemRef(GetTileTypeWithMemRef(var->GetType()))->base_.get();
      recurring_events[base].emplace_back(positions_.at(loop), loop_ends_.at(loop));
    }
    for (const auto& [position, var] : reads_) {
      const auto tile = GetTileTypeWithMemRef(var->GetType());
      auto definition = definitions_.find(var.get());
      const auto* base = GetDefinedMemRef(tile)->base_.get();
      const size_t version = definition == definitions_.end() ? 0 : definition->second;
      const size_t reverse = read_reverse_.at(position);
      reachable_events[base].emplace_back(position, reverse);
      observations.push_back({base, position, reverse, version});
    }
    for (auto& [base, values] : recurring_events) recurring_indexes_[base].Build(std::move(values));
    for (auto& [base, values] : reachable_events) reachable_indexes_[base].Build(std::move(values), false);
    std::sort(observations.begin(), observations.end(),
              [](const auto& a, const auto& b) { return a.definition < b.definition; });
    size_t next = 0;
    for (const auto& loop : loops_) {
      // The preorder loop sweep activates only handles naming older values.
      // A range maximum then tests both branch orderings in O(log N).
      while (next < observations.size() && observations[next].definition < positions_.at(loop.get())) {
        const auto& event = observations[next++];
        reachable_indexes_[event.base].Activate(event.position, event.reverse);
      }
      PlanLoop(loop);
    }
  }

 protected:
  void VisitStmt(const StmtPtr& statement) override {
    const auto* saved_statement = current_statement_;
    current_statement_ = statement.get();
    auto saved = current_;
    const auto saved_reverse = current_reverse_;
    current_reverse_ = reverse_order_.at(statement.get()) + 1;
    current_ = ++order_;
    positions_[statement.get()] = current_;
    IRVisitor::VisitStmt(statement);
    current_ = saved;
    current_reverse_ = saved_reverse;
    current_statement_ = saved_statement;
  }
  void VisitControlFlowBody(const ControlFlowBodyPtr& body) override {
    VisitStmt(body->stmts_);
    const auto* saved_statement = current_statement_;
    const auto saved = current_;
    const auto saved_reverse = current_reverse_;
    current_statement_ = body.get();
    current_ = ++order_;
    current_reverse_ = reverse_order_.at(body.get()) + 1;
    for (const auto& value : body->yield_values_) VisitExpr(value);
    current_statement_ = saved_statement;
    current_ = saved;
    current_reverse_ = saved_reverse;
  }

  void VisitStmt_(const AssignStmtPtr& statement) override {
    auto source = AsVarLike(statement->value_);
    bool identity = source != nullptr;
    if (auto call = As<Call>(statement->value_); call && call->op_ && !call->args_.empty() &&
                                                 op_predicates::IsBufferAliasingViewOp(call->op_->name_)) {
      source = AsVarLike(call->args_[0]);
      const auto input = source ? GetTileTypeWithMemRef(source->GetType()) : nullptr;
      const auto output = GetTileTypeWithMemRef(statement->var_->GetType());
      identity = input && output && SameKnownTileMemorySpace(input, output) &&
                 SamePhysicalWindow(GetDefinedMemRef(input), GetDefinedMemRef(output)) &&
                 OpRegistry::GetInstance().GetEntry(call->op_->name_).GetExecutionMemoryAccessEvidence() ==
                     ExecutionMemoryAccessEvidence::NoAccess;
    }
    if (source && GetTileTypeWithMemRef(source->GetType())) {
      // Metadata views do not read data. Their later readers observe the same
      // logical version, including a view created inside a loop from old input.
      auto origin = definitions_.find(source.get());
      definitions_[statement->var_.get()] = origin == definitions_.end() ? 0 : origin->second;
      // Flatten immutable renames/full-window views once in definition order.
      // Mutating aliases and partial windows do not establish value identity.
      if (identity) identity_roots_[statement->var_.get()] = IdentityRoot(source);
      if (provisional_.count(source.get())) provisional_.insert(statement->var_.get());
      // Visit the expression through the demand filter: non-source operands
      // and reference attributes can be real observations even for a view.
      VisitExpr(statement->value_);
      return;
    }
    definitions_[statement->var_.get()] = current_;
    VisitExpr(statement->value_);
  }
  void VisitStmt_(const IfStmtPtr& branch) override {
    VisitExpr(branch->condition_);
    VisitControlFlowBody(branch->then_body_);
    RecordSharedYields(branch, branch->then_body_);
    if (branch->HasElse()) {
      VisitControlFlowBody(branch->else_body_);
      RecordSharedYields(branch, branch->else_body_);
    }
    for (const auto& result : branch->return_vars_) definitions_[result.get()] = ++order_;
  }
  void VisitStmt_(const SimtLaunchStmtPtr& launch) override {
    for (const auto& dim : launch->block_dims_) VisitExpr(dim);
    for (const auto& arg : launch->args_) VisitExpr(arg);
    for (const auto& result : launch->results_) definitions_[result.get()] = current_;
  }
  void VisitLoopStmt_(const LoopStmtPtr& loop) override {
    if (auto for_stmt = As<ForStmt>(loop)) {
      VisitExpr(for_stmt->start_);
      VisitExpr(for_stmt->stop_);
      VisitExpr(for_stmt->step_);
    }
    loops_.push_back(loop);
    for (const auto& argument : loop->iter_args_) {
      VisitExpr(argument->initValue_);
      definitions_[argument.get()] = current_;
      if (auto initial = AsVarLike(argument->initValue_); initial && provisional_.count(initial.get())) {
        provisional_.insert(argument.get());
      }
    }
    // Initializers execute once at entry, outside this loop's recurrence.
    const bool repeats = LoopMayExecute(loop, true);
    if (repeats) loop_stack_.emplace_back(positions_.at(loop.get()), loop.get());
    if (auto while_stmt = As<WhileStmt>(loop)) {
      // Separate condition reads from initializer reads at the loop header.
      current_ = ++order_;
      VisitExpr(while_stmt->condition_);
    }
    VisitControlFlowBody(loop->body_);
    if (repeats) loop_stack_.pop_back();
    loop_ends_[loop.get()] = order_;
    if (!cross_core_bases_.empty() && LoopMayExecute(loop, false)) RecordSharedYields(loop, loop->body_);
    for (const auto& result : loop->return_vars_) definitions_[result.get()] = ++order_;
  }

  void VisitExpr_(const IterArgPtr& value) override { VisitVarLike_(value); }
  void VisitVarLike_(const VarPtr& value) override {
    const auto observation = payload_observations_.find(current_statement_);
    if (observation == payload_observations_.end() || observation->second.count(value) == 0) return;
    if (GetTileTypeWithMemRef(value->GetType())) {
      reads_.emplace_back(current_, value);
      read_reverse_[current_] = current_reverse_;
      const auto definition = definitions_.find(value.get());
      const size_t version = definition == definitions_.end() ? 0 : definition->second;
      // The stack is ordered by header position. The first header after the
      // definition is the outermost loop that can repeat this same value's read.
      const auto loop =
          std::upper_bound(loop_stack_.begin(), loop_stack_.end(), version,
                           [](size_t position, const auto& entry) { return position < entry.first; });
      if (loop != loop_stack_.end()) recurring_reads_.emplace_back(value, loop->second);
    }
  }

 private:
  bool recurrence_only_ = false;
  std::set<const Var*> join_result_bases_;
  std::set<const Var*> cross_core_bases_;
  const IRNode* current_statement_ = nullptr;
  std::map<const IRNode*, std::set<VarPtr>> payload_observations_;
  std::map<const Var*, VarPtr> identity_roots_;
  std::set<const Var*> provisional_;

  [[nodiscard]] bool HasStableWindow(const VarPtr& source, const MemRefPtr& window) const {
    if (!source || provisional_.count(source.get())) return false;
    const auto tile = GetTileTypeWithMemRef(source->GetType());
    return tile && SamePhysicalWindow(GetDefinedMemRef(tile), window);
  }

  // InitMemRef borrows the then arm's or initializer's window until yield
  // repair. A shared result is stable only if every incoming value agrees.
  void RecordSharedYields(const ControlFlowStmtPtr& owner, const ControlFlowBodyPtr& body) {
    if (cross_core_bases_.empty()) return;
    const auto count = std::min(owner->return_vars_.size(), body->yield_values_.size());
    for (size_t i = 0; i < count; ++i) {
      const auto& result = owner->return_vars_[i];
      const auto tile = GetTileTypeWithMemRef(result->GetType());
      if (!tile) continue;
      const auto window = GetDefinedMemRef(tile);
      if (cross_core_bases_.count(window->base_.get()) &&
          !HasStableWindow(AsVarLike(body->yield_values_[i]), window)) {
        provisional_.insert(result.get());
      }
    }
  }

  [[nodiscard]] VarPtr IdentityRoot(const VarPtr& value) const {
    auto root = identity_roots_.find(value.get());
    return root == identity_roots_.end() ? value : root->second;
  }

  void PlanLoop(const LoopStmtPtr& loop) {
    // A loop that cannot enter returns its initializer without modifying it.
    // Even independently observed inputs need no private copy on that path.
    if (!LoopMayExecute(loop, false)) return;
    // Forwarding needs no private buffer (and no unsupported Acc-to-Acc copy).
    const auto identity_root = [this](const VarPtr& value) { return IdentityRoot(value); };
    if (IsEmptyForwardingLoop(loop, identity_root)) return;
    const auto position = positions_.at(loop.get());
    std::set<size_t> isolate;
    std::map<const Var*, std::vector<std::pair<int64_t, size_t>>> windows;
    std::set<const Var*> unknown_bases;
    for (size_t i = 0; i < loop->iter_args_.size(); ++i) {
      const auto& initial = loop->iter_args_[i]->initValue_;
      auto tile = GetTileTypeWithMemRef(initial->GetType());
      if (!tile) continue;
      const auto memref = GetDefinedMemRef(tile);
      const auto* base = memref->base_.get();
      const auto reachable = reachable_indexes_.find(base);
      const auto recurring = recurring_indexes_.find(base);
      // Recurrence intervals use (loop begin, loop end) in the range-maximum
      // index: some begin <= position must have end >= position. A read outside
      // all such loops cannot observe this carry on a later iteration.
      const bool nested_observation =
          recurring != recurring_indexes_.end() && recurring->second.HasAfter(0, position, position - 1);
      const auto observed_after = [&] {
        return reachable != reachable_indexes_.end() &&
               reachable->second.HasAfter(position + 1, order_, reverse_order_.at(loop.get()));
      };
      // A peer may observe this slot even without a local read of the seed.
      // Only an in-place yield can keep the carry on the shared allocation.
      bool protect_cross_core = false;
      if (cross_core_bases_.count(base)) {
        const auto& values = loop->body_->yield_values_;
        const auto value = i < values.size() ? AsVarLike(values[i]) : nullptr;
        protect_cross_core = value != loop->iter_args_[i] && !HasStableWindow(value, memref);
      }
      if (recurrence_only_) {
        // A later join repair cannot undo an inner producer already retargeted
        // to the old tile. Isolate the carry before propagating its destination.
        const bool protect_join = join_result_bases_.count(base) && observed_after();
        // Legacy fixup copies yields back into the carry. Preserve independently
        // read seed payloads with a private carry when a legal entry copy exists;
        // unsupported spaces retain the retarget guard and explicit copy error.
        const auto memory = tile->GetMemorySpace();
        if ((nested_observation || protect_join || protect_cross_core) && memory &&
            IsTileMoveEverSupported(*memory, *memory)) {
          isolate.insert(i);
        }
        // Equivalent conditional results can share storage until two loop
        // carries need to update them independently. Include their provisional
        // windows in the overlap sweep before retargeting any loop producer.
        if (!join_result_bases_.count(base) || isolate.count(i)) continue;
      } else if (incoming_bases_.count(base) != 0 || nested_observation || observed_after() ||
                 protect_cross_core) {
        isolate.insert(i);
      }
      auto offset = As<ConstInt>(memref->byte_offset_);
      windows[base].emplace_back(offset ? offset->value_ : 0, i);
      if (!offset) unknown_bases.insert(base);
    }
    for (auto& [base, ranges] : windows) {
      if (ranges.size() < 2) continue;
      if (unknown_bases.count(base) != 0) {
        for (const auto& [offset, index] : ranges) {
          (void)offset;
          isolate.insert(index);
        }
        continue;
      }
      std::sort(ranges.begin(), ranges.end());
      __int128 end = 0;
      size_t owner = ranges.front().second;
      bool first = true;
      for (const auto& [offset, index] : ranges) {
        auto tile = GetTileTypeWithMemRef(loop->iter_args_[index]->initValue_->GetType());
        if (!first && offset < end) {
          // On the functional path the first unobserved initializer can
          // remain in place. Give subsequent overlapping carries a copy.
          if (!recurrence_only_) isolate.insert(owner);
          isolate.insert(index);
        }
        const auto next_end = static_cast<__int128>(offset) + GetDefinedMemRef(tile)->size_;
        if (first || next_end > end) {
          end = next_end;
          owner = index;
        }
        first = false;
      }
    }
    for (const auto index : isolate) {
      const auto& argument = loop->iter_args_[index];
      auto source = AsVarLike(argument->initValue_);
      CHECK_SPAN(source, loop->span_) << "Buffer IR loop initializers must be storage variables";
      const auto tile = GetTileTypeWithMemRef(source->GetType());
      const auto memory = tile->GetMemorySpace();
      CHECK_SPAN(memory && IsTileMoveEverSupported(*memory, *memory), loop->span_)
          << "Buffer IR cannot preserve an independently live loop input without a same-space copy; "
             "produce an independent initial tile for this carry";
      auto base = std::make_shared<Var>(names_.Fresh("mem_carry_input_"), GetPtrType(), source->span_);
      auto memref = std::make_shared<MemRef>(base, int64_t{0}, GetDefinedMemRef(tile)->size_, source->span_);
      auto [initial, transfer] = CreateStorageMove(
          source, memref, memory, [](const ExprPtr& e) { return e; }, names_.Fresh("carry_input_"));
      allocations.push_back(CreateAllocStatement(memref, *memory));
      entries[loop.get()].push_back(transfer);
      initializers[argument.get()] = initial;
      rewrites[argument] = CloneTypeWithMemRef(argument->GetType(), memref, memory);
      if (index < loop->return_vars_.size()) {
        const auto& result = loop->return_vars_[index];
        rewrites[result] = CloneTypeWithMemRef(result->GetType(), memref, memory);
      }
    }
  }

  size_t order_ = 0;
  size_t current_ = 0;
  size_t current_reverse_ = 0;
  std::map<const IRNode*, size_t> reverse_order_;
  std::map<size_t, size_t> read_reverse_;
  std::map<const Var*, ReachableEventIndex> reachable_indexes_;
  std::vector<std::pair<size_t, const Stmt*>> loop_stack_;
  std::map<const IRNode*, size_t> loop_ends_;
  std::vector<std::pair<VarPtr, const Stmt*>> recurring_reads_;
  std::map<const Var*, ReachableEventIndex> recurring_indexes_;
  StorageNameSupply names_;
  std::map<const IRNode*, size_t> positions_;
  std::map<const Var*, size_t> definitions_;
  std::vector<std::pair<size_t, VarPtr>> reads_;
  std::vector<LoopStmtPtr> loops_;
  std::set<const Var*> incoming_bases_;
};

/// Plans top-down retypes. Produces (old Var -> new Type) map.
class TopDownRetargeter {
 public:
  /// Runs the analysis. Returns map: old VarPtr -> new Type (with target MemRef).
  std::map<VarPtr, TypePtr> Compute(const StmtPtr& func_body) {
    BuildAnalysis(func_body);
    VisitLoops(func_body);
    return std::move(rewrites_);
  }

  /// Coalesce peeled loop-carried accumulator if-phis.
  ///
  /// DIRECTION OF TRAVEL (long horizon — do not act on this without a migration).
  /// The shape this repairs is the *hand-peeled* split-K idiom:
  ///
  ///     if k == 0: acc = tile.matmul(a, b)          // fresh Acc buffer
  ///     else:      acc = tile.matmul_acc(acc, a, b) // in-place, another buffer
  ///
  /// It gives one logical value two producers on two L0C buffers, which the
  /// machine cannot represent — there is no Acc->Acc copy, so this repair exists
  /// only to rewrite buffer identity after the fact.  The predicated spelling
  /// says the same thing on one buffer and needs no repair:
  ///
  ///     acc = tile.matmul_acc(acc, a, b, init_cond=(k == 0))
  ///
  /// `AutoTileMatmulL0` already *generates* the predicated form (and head-peels
  /// the bias K-loop, which has no `init_cond` operand), so no compiler-generated
  /// IR reaches this function any more — every remaining caller is a peel in the
  /// author's own source.  We keep repairing those: existing kernels written with
  /// the peel must keep compiling, and pypto-lib alone has 95 such sites.
  ///
  /// Retiring this repair is therefore a *long-horizon* intent, not a near-term
  /// plan. It would need the source-level migration to land first. Until then,
  /// prefer `init_cond` in new code and leave existing peels alone.
  ///
  /// LowerPipelineLoops peels a stage=2 K-loop into an epilogue IfStmt whose live
  /// branch is an in-place accumulator (matmul_acc, output aliasing input on the
  /// accumulator buffer) and whose dead `if k==0` branch is a fresh matmul seed on a
  /// *different* buffer.  Left alone, YieldFixupMutator reconciles the two by copying
  /// the accumulator onto the seed's buffer via an Acc->Acc tile.move — both a second
  /// co-live L0C buffer (overflow) and an op TMovOp::verify rejects on every target
  /// (there is no legal Acc->Acc tmov pair).  We instead retarget the seed producer
  /// onto the accumulator buffer so both branches share it and no move is emitted,
  /// matching mad_acc's shared-%dst in-place semantics.
  ///
  /// The seed retype bypasses the *global* dead-at-assign check (the accumulator
  /// buffer is legitimately live at the post-if phi consumer, which the global
  /// check would treat as a conflict), but only after `TryCoalesceAccIfPhi`
  /// verifies the two preconditions branch exclusivity actually needs: (a) the
  /// seed producer is lexically inside the branch, and (b) a branch-scoped
  /// liveness scan (`IsTargetDeadAtAssign(..., stop_at=if)`) finds no same-branch
  /// tail read of the accumulator buffer. For both a direct `matmul_acc` and a
  /// branch-local loop seeded outside the IfStmt, an alias-aware post-if scan
  /// proves that no external handle to the reused input remains observable
  /// independently of the phi. When any condition fails, that phi is left to
  /// YieldFixup instead of being coalesced.
  /// Returns the rewrite map (apply via RetypeApplier).  A needed-but-declined
  /// retarget (after the preconditions hold) is a hard error — no legal Acc->Acc
  /// move exists to fall back to.
  std::map<VarPtr, TypePtr> CoalesceAccumulatorIfPhis(const StmtPtr& func_body, bool* has_vec_join) {
    BuildAnalysis(func_body);
    if (has_vec_join) {
      *has_vec_join = std::any_of(defs_.begin(), defs_.end(),
                                  [&](const auto& entry) { return FindVecJoin(entry.second).has_value(); });
    }
    VisitIfPhisForAccumulator(func_body);
    return std::move(rewrites_);
  }

  // Collect storage contracts first. Index once against the unchanged body,
  // then consult CurrentTileType for earlier decisions in a chain.
  std::map<VarPtr, TypePtr> CoalesceConditionalOverwriteIfPhis(const FunctionPtr& func, const StmtPtr& body) {
    struct Candidates : IRVisitor {
      bool has_vec_join = false;
      std::set<const Var*> protected_bases;

      void VisitExpr(const ExprPtr&) override {}
      void VisitStmt_(const AssignStmtPtr& assign) override {
        if (auto base = GetExplicitAllocBase(assign)) protected_bases.insert(base.get());
        if (auto call = As<Call>(assign->value_);
            call && !call->GetAttr<std::string>(kPipelineMembershipAttr, std::string()).empty()) {
          protected_bases.insert(SelectionConstraints::BaseOf(assign->var_.get()));
        }
      }
      void VisitStmt_(const IfStmtPtr& branch) override {
        IRVisitor::VisitStmt_(branch);
        if (has_vec_join || !branch->HasElse()) return;
        for (const auto& result : branch->return_vars_) {
          const auto tile = GetTileTypeWithMemRef(result->GetType());
          if (tile && tile->GetMemorySpace() == MemorySpace::Vec) {
            has_vec_join = true;
            break;
          }
        }
      }
    } candidates;
    candidates.VisitStmt(body);
    if (!candidates.has_vec_join) return {};
    protected_branch_bases_ = std::move(candidates.protected_bases);
    for (const auto& param : func->params_) {
      if (const auto* base = SelectionConstraints::BaseOf(param.get())) protected_branch_bases_.insert(base);
    }
    BuildAnalysis(body, /*index_branch_storage=*/true);
    std::optional<SelectionConstraints> constraints;
    VisitConditionalOverwrites(func, body, constraints);
    return std::move(rewrites_);
  }

  /// Give divergent branch results independent destinations before planning.
  /// Direct, unaliased branch-local producers may write these fresh destinations;
  /// the shared YieldFixup materializes the remaining arm transfers afterwards.
  std::map<VarPtr, TypePtr> CanonicalizeBranchStorage(const StmtPtr& func_body,
                                                      std::vector<StmtPtr>* allocations) {
    BuildAnalysis(func_body, /*index_branch_storage=*/true);
    // InitMemRef clears MemRef::is_pinned_; the hoisted alloc then carries the
    // authoritative declaration contract. Preserve those output bindings.
    if (auto body = As<SeqStmts>(func_body)) {
      for (const auto& stmt : body->stmts_) {
        if (auto base = GetExplicitAllocBase(stmt)) protected_branch_bases_.insert(base.get());
      }
    }
    VisitBranchStorage(func_body, allocations);
    return std::move(rewrites_);
  }

  std::map<const IfStmt*, BranchPlan::Positions> ProtectObservedVecTargets(
      const StmtPtr& body, const std::vector<VarPtr>& parameters, bool repeated_then_only = false) {
    BranchGatherStorageIndex index;
    index.Run(body);
    std::vector<VecJoin> joins;
    for (const auto& [result, def] : index.defs) {
      if (auto join = FindVecJoin(def)) joins.push_back(std::move(*join));
    }
    if (repeated_then_only) {
      // InitMemRef gives both results of (x, x) the same provisional window.
      // Limit PTOAS repair to that fanout and let codegen handle ordinary joins.
      std::map<std::pair<const IfStmt*, const Var*>, size_t> counts;
      for (const auto& join : joins) ++counts[{join.branch.get(), join.then_value.get()}];
      joins.erase(std::remove_if(joins.begin(), joins.end(),
                                 [&](const VecJoin& join) {
                                   return counts.at({join.branch.get(), join.then_value.get()}) == 1;
                                 }),
                  joins.end());
    }
    if (joins.empty()) return {};
    index.IndexStorage(body, parameters);
    BuildAnalysis(index, /*index_branch_storage=*/true);
    std::map<const IfStmt*, BranchPlan::Positions> protected_joins;
    for (const auto& [branch, position, then_value, other] : joins) {
      const auto& result = branch->return_vars_[position];
      const auto then_tile = GetTileTypeWithMemRef(then_value->GetType());
      const auto other_tile = GetTileTypeWithMemRef(other->GetType());
      const auto result_tile = GetTileTypeWithMemRef(result->GetType());
      if (!result_tile || result_tile->GetMemorySpace() != MemorySpace::Vec) continue;
      const auto then_ref = GetDefinedMemRef(then_tile);
      const auto other_ref = GetDefinedMemRef(other_tile);
      const auto result_ref = GetDefinedMemRef(result_tile);
      const auto* result_base = result_ref->base_.get();
      const auto result_allocation = index.alloc_sizes.find(result_base);
      // Only replace the provisional window inherited from the then arm.
      // InitMemRef shares the actual then MemRef with the result, including
      // when the incoming tile is pinned. Leave its producer bound, and
      // preserve any independently supplied explicit result descriptor.
      if (!SamePhysicalWindow(result_ref, then_ref)) continue;
      const bool declared = result_ref->is_pinned_ || index.explicit_bases.count(result_base);
      if (declared && result_ref != then_ref) continue;
      // A declared window can be read through another descriptor even when
      // the incoming SSA value is dead. A peer can observe it outside this body.
      const bool observed =
          IsCrossCoreAllocation(then_ref) || (declared && WindowObservedAfterIf(branch, then_ref));
      const bool slotted = result_ref->slot_count_ != 1 || result_ref->slot_index_;
      if (slotted && !observed) {
        // A slot supplied by a producer inside the arm is a fixed branch
        // destination. Leave conflicting sibling slices to yield validation.
        // Follow views first: an arm-local slice may still name an incoming tile.
        const auto root = defs_.find(ResolveAliasRoot(then_value));
        if (root != defs_.end() && IsInside(root->second.definition_stmt, branch->then_body_->stmts_)) {
          continue;
        }
      }
      const bool preserve = observed || HasIndependentExternalUseAfterIf(branch, result, then_value);
      if (!preserve && branch->return_vars_.size() == 1) continue;
      // A sibling may need the inherited bytes even without an external
      // read. A unique use and sole definition of the gather allocation
      // exclude sibling reads and writes even for a multi-result branch.
      const auto* base = other_ref->base_.get();
      const auto alloc = index.alloc_sizes.find(base);
      const auto producer = defs_.find(other);
      // A declared slot can still need protection. Only the optimization
      // that borrows a gather destination requires a private whole allocation.
      const bool reuse =
          !slotted && !index.use_counts.count(result_base) && result_allocation != index.alloc_sizes.end() &&
          result_allocation->second == result_ref->size_ && producer != defs_.end() &&
          producer->second.kind == VarDef::kAssign &&
          IsOp(transform_utils::GetCallFromStmt(producer->second.assign_stmt), "tile.mgather") &&
          IsInside(producer->second.definition_stmt, branch->else_body_->stmts_) && !index.uses_manual_sync &&
          IsWholeStaticVecTile(other_tile) && IsWholeStaticVecTile(then_tile) &&
          IsWholeStaticVecTile(result_tile) && HaveSameTileDescriptor(other_tile, then_tile) &&
          HaveSameTileDescriptor(other_tile, result_tile) && !other_ref->is_pinned_ &&
          !index.explicit_bases.count(base) && !index.use_counts.count(base) &&
          index.use_counts.at(other.get()) == 1 && alloc != index.alloc_sizes.end() &&
          alloc->second == other_ref->size_ && index.definitions_by_base.at(base).size() == 1;
      protected_joins[branch.get()].emplace(position, BranchPlan::Position{preserve, reuse});
    }
    return protected_joins;
  }

 private:
  struct RewriteJournalEntry {
    VarPtr var;
    std::optional<TypePtr> previous;
  };

  class RewriteTransaction {
   public:
    explicit RewriteTransaction(TopDownRetargeter& owner)
        : owner_(owner), checkpoint_(owner.rewrite_journal_.size()) {}
    RewriteTransaction(const RewriteTransaction&) = delete;
    RewriteTransaction& operator=(const RewriteTransaction&) = delete;
    ~RewriteTransaction() {
      if (!committed_) owner_.RollbackRewrites(checkpoint_);
    }

    void Commit() { committed_ = true; }

   private:
    TopDownRetargeter& owner_;
    size_t checkpoint_;
    bool committed_ = false;
  };

  std::map<VarPtr, VarDef> defs_;
  std::map<const IRNode*, size_t> stmt_order_;
  std::map<const IRNode*, size_t> stmt_end_order_;
  std::map<const IRNode*, size_t> reverse_stmt_order_;
  std::map<const IRNode*, size_t> reverse_stmt_end_order_;
  StmtPtr analysis_root_;
  std::map<VarPtr, VarPtr> alias_source_;
  std::map<VarPtr, VarPtr> alias_root_cache_;
  std::map<VarPtr, VarPtr> inplace_source_;
  std::map<VarPtr, VarPtr> inplace_root_cache_;
  std::map<VarPtr, VarPtr> accumulator_input_cache_;
  std::set<VarPtr> non_accumulator_producers_;
  std::map<const MemRef*, size_t> memref_component_;
  std::map<size_t, ReachableEventIndex> physical_access_index_;
  std::map<const Var*, VersionedReachableEventIndex> alias_read_index_;
  std::map<size_t, VersionedReachableEventIndex> physical_read_index_;
  std::map<const Var*, ReachableEventIndex> recurring_alias_read_index_;
  std::map<size_t, ReachableEventIndex> recurring_physical_read_index_;
  std::map<VarPtr, TypePtr> rewrites_;
  std::vector<RewriteJournalEntry> rewrite_journal_;
  std::set<VarPtr> visiting_;  // cycle guard
  std::map<const Var*, size_t> storage_handle_counts_;
  std::map<const Var*, const Var*> branch_storage_handle_bases_;
  std::set<const Var*> protected_branch_bases_;
  std::set<const Var*> explicit_alloc_bases_;
  std::set<const Var*> cross_core_alloc_bases_;
  uint64_t branch_storage_counter_ = 0;

  void BuildAnalysis(const StmtPtr& func_body, bool index_branch_storage = false) {
    DefMapVisitor def_v;
    def_v.Run(func_body);
    BuildAnalysis(def_v, index_branch_storage);
  }

  void BuildAnalysis(DefMapVisitor& def_v, bool index_branch_storage = false) {
    storage_handle_counts_.clear();
    branch_storage_handle_bases_.clear();
    defs_ = std::move(def_v.defs);
    stmt_order_ = std::move(def_v.stmt_order);
    stmt_end_order_ = std::move(def_v.stmt_end_order);
    explicit_alloc_bases_ = def_v.explicit_alloc_bases;
    cross_core_alloc_bases_ = def_v.cross_core_alloc_bases;
    analysis_root_ = def_v.root;

    ReverseBranchOrderVisitor reverse_v;
    reverse_v.Run(analysis_root_);
    reverse_stmt_order_ = std::move(reverse_v.stmt_order);
    reverse_stmt_end_order_ = std::move(reverse_v.stmt_end_order);
    BuildAliasFamilies();
    BuildAccessIndexes(def_v.reads, def_v.writes, index_branch_storage);
    BuildRecurringReadIndexes(def_v.condition_reads, def_v.observation_reads, def_v.binding_reads,
                              def_v.loops, index_branch_storage);
    if (!index_branch_storage) return;

    // Count distinct storage handles once, including incoming handles with no
    // local definition. If-phi handles are consumers of branch storage rather
    // than independently observable aliases. Other aliases conservatively block
    // producer retargeting. This fixed walk avoids per-phi subtree/use scans.
    std::set<VarPtr> counted;
    auto count_storage = [&](const VarPtr& var) {
      if (!counted.insert(var).second) return;
      auto def = defs_.find(var);
      if (def != defs_.end() && def->second.kind == VarDef::kIfReturn) return;
      auto tile = GetTileTypeWithMemRef(var->GetType());
      if (tile) {
        const auto* base = GetDefinedMemRef(tile)->base_.get();
        ++storage_handle_counts_[base];
        branch_storage_handle_bases_[var.get()] = base;
      }
    };
    for (const auto& [var, def] : defs_) {
      (void)def;
      count_storage(var);
    }
    for (const auto& [stmt, vars] : def_v.reads) {
      (void)stmt;
      for (const auto& var : vars) count_storage(var);
    }
  }

  const VarDef* FreshBranchProducer(const VarPtr& var, const StmtPtr& branch) {
    auto def = defs_.find(var);
    if (def == defs_.end() || def->second.kind != VarDef::kAssign ||
        !IsInside(def->second.definition_stmt, branch) || rewrites_.count(var)) {
      return nullptr;
    }
    const auto* base = CurrentBase(var);
    if (!base || protected_branch_bases_.count(base) || storage_handle_counts_[base] != 1) return nullptr;
    // Only synchronous, registered producers own independently movable output
    // storage. Never recurse through an input alias or a writeback contract.
    const auto call = As<Call>(As<AssignStmt>(def->second.assign_stmt)->value_);
    if (!call || !call->op_ || !OpRegistry::GetInstance().IsRegistered(call->op_->name_) ||
        op_predicates::OutputInheritsSourceBuffer(call->op_->name_) ||
        op_predicates::BuiltinWritebackArgIndex(call->op_, call->args_.size()).has_value()) {
      return nullptr;
    }
    return &def->second;
  }

  void RetargetBranchProducer(const VarPtr& var, const StmtPtr& branch, const MemRefPtr& target,
                              std::optional<MemorySpace> memory) {
    // The target is freshly allocated and the producer is branch-local, so it
    // has no pre-existing live contents. Retain every operation-legality check.
    if (const auto* def = FreshBranchProducer(var, branch)) {
      RetargetAssign(var, *def, target, memory, /*check_liveness=*/false);
    }
  }

  MemRefPtr SingleVecWindow(const VarPtr& var) {
    const auto tile = var ? CurrentTileType(var) : nullptr;
    if (!tile || tile->GetMemorySpace() != MemorySpace::Vec) return nullptr;
    auto memory = GetDefinedMemRef(tile);
    const auto offset = As<ConstInt>(memory->byte_offset_);
    if (memory->slot_count_ != 1 || memory->slot_index_ || !offset || offset->value_ != 0) return nullptr;
    return memory;
  }

  [[nodiscard]] bool IsLocalBeforeIf(const VarPtr& keep, const VarPtr& result,
                                     const IfStmtPtr& branch) const {
    const auto input = defs_.find(keep);
    const auto output = defs_.find(result);
    if (input == defs_.end() || output == defs_.end()) return false;
    const auto& def = input->second;
    // A loop-invariant value or carry can be needed again on a backedge.
    if (def.kind == VarDef::kIterArg || def.nearest_loop != output->second.nearest_loop ||
        def.order >= stmt_order_.at(branch.get())) {
      return false;
    }
    // Control-flow results become available only at the end of their body.
    const auto& reverse = def.control_stmt ? reverse_stmt_end_order_ : reverse_stmt_order_;
    return reverse.at(def.definition_stmt.get()) < reverse_stmt_order_.at(branch.get());
  }

  [[nodiscard]] bool WindowObservedAfterIf(const IfStmtPtr& branch, const MemRefPtr& memory) const {
    const auto component = memref_component_.find(memory.get());
    if (component == memref_component_.end()) return true;
    const auto begin = stmt_order_.at(branch.get());
    const auto recurring = recurring_physical_read_index_.find(component->second);
    if (recurring != recurring_physical_read_index_.end() && recurring->second.HasAfter(0, begin, begin)) {
      return true;
    }
    const auto reads = physical_read_index_.find(component->second);
    return reads == physical_read_index_.end() || reads->second.ObservedAfter(begin);
  }

  bool CanOverwriteWindow(const IfStmtPtr& branch, const VarDef& producer, const MemRefPtr& memory,
                          bool check_post_if_reads) {
    return IsTargetDeadAfterDefinition(producer, memory, branch.get()) &&
           (!check_post_if_reads || !WindowObservedAfterIf(branch, memory));
  }

  using RewrittenBases = std::unordered_set<const Var*>;

  static void MergeRewrittenBases(RewrittenBases& bases, RewrittenBases child) {
    // Move only the smaller set so deeply nested joins never copy their entire subtree.
    if (bases.size() < child.size()) bases.swap(child);
    bases.merge(child);
  }

  // Each subtree reports its targets only to its ancestors. Sibling statements
  // can chain through rewrites_, but must never inherit one another's exclusions.
  RewrittenBases VisitConditionalOverwrites(const FunctionPtr& func, const StmtPtr& stmt,
                                            std::optional<SelectionConstraints>& constraints) {
    RewrittenBases bases;
    if (auto seq = As<SeqStmts>(stmt)) {
      for (const auto& child : seq->stmts_) {
        MergeRewrittenBases(bases, VisitConditionalOverwrites(func, child, constraints));
      }
    } else if (auto loop = As<LoopStmt>(stmt)) {
      return VisitConditionalOverwrites(func, loop->body_->stmts_, constraints);
    } else if (auto scope = As<ScopeStmt>(stmt)) {
      return VisitConditionalOverwrites(func, scope->body_, constraints);
    } else if (auto branch = As<IfStmt>(stmt)) {
      bases = VisitConditionalOverwrites(func, branch->then_body_->stmts_, constraints);
      if (branch->HasElse()) {
        MergeRewrittenBases(bases, VisitConditionalOverwrites(func, branch->else_body_->stmts_, constraints));
        CoalesceOverwriteSlots(func, branch, constraints, bases);
      }
    }
    return bases;
  }

  void CoalesceOverwriteSlots(const FunctionPtr& func, const IfStmtPtr& branch,
                              std::optional<SelectionConstraints>& constraints,
                              RewrittenBases& nested_rewritten_bases) {
    struct Slot {
      VarPtr result;
      VarPtr then_var;
      VarPtr else_var;
      MemRefPtr then_ref;
      MemRefPtr else_ref;
    };
    std::vector<Slot> candidates;
    std::unordered_set<const Var*> claimed;
    RewrittenBases rewritten;
    std::unordered_map<const Var*, size_t> then_counts;
    std::unordered_map<const Var*, size_t> else_counts;
    const auto& then_body = branch->then_body_;
    const auto& else_body = branch->else_body_;
    // Count every yield, even if the corresponding result cannot be retargeted.
    for (const auto& value : then_body->yield_values_) {
      if (auto var = AsVarLike(value)) ++then_counts[var.get()];
    }
    for (const auto& value : else_body->yield_values_) {
      if (auto var = AsVarLike(value)) ++else_counts[var.get()];
    }

    // Reserve all forwarded windows before considering any writes. Otherwise
    // (replacement, forwarded) can clobber the second result in the first slot.
    const auto slots = std::min(
        {branch->return_vars_.size(), then_body->yield_values_.size(), else_body->yield_values_.size()});
    for (size_t i = 0; i < slots; ++i) {
      const auto& result = branch->return_vars_[i];
      const auto then_var = AsVarLike(then_body->yield_values_[i]);
      const auto else_var = AsVarLike(else_body->yield_values_[i]);
      const auto then_ref = SingleVecWindow(then_var);
      const auto else_ref = SingleVecWindow(else_var);
      const auto result_ref = SingleVecWindow(result);
      if (!then_ref || !else_ref || !result_ref || then_ref->size_ != else_ref->size_ ||
          result_ref->size_ != then_ref->size_) {
        continue;
      }
      if (!SamePhysicalWindow(then_ref, else_ref)) {
        candidates.push_back({result, then_var, else_var, then_ref, else_ref});
        continue;
      }
      const auto* base = then_ref->base_.get();
      claimed.insert(base);
      // Forwarding introduces no write, even if a nested join changed the base.
      if ((rewrites_.count(then_var) || rewrites_.count(else_var)) &&
          !SamePhysicalWindow(result_ref, then_ref)) {
        PlanRewrite(result, then_ref, MemorySpace::Vec);
        rewritten.insert(base);
      }
    }

    for (const auto& [result, then_var, else_var, then_ref, else_ref] : candidates) {
      const auto* then_def = FreshBranchProducer(then_var, then_body->stmts_);
      const auto* else_def = FreshBranchProducer(else_var, else_body->stmts_);
      if ((then_def != nullptr) == (else_def != nullptr)) continue;
      const auto& producer = then_def ? *then_def : *else_def;
      const auto& overwrite = then_def ? then_var : else_var;
      const auto& keep = then_def ? else_var : then_var;
      // One producer cannot independently satisfy multiple destinations.
      const auto& counts = then_def ? then_counts : else_counts;
      if (counts.at(overwrite.get()) > 1 || !IsLocalBeforeIf(keep, result, branch)) continue;

      // Access and no-alias indexes describe the original IR. A preceding
      // coalesced phi may already have moved the kept value to another base,
      // having already proved that base unread after the earlier join. Check
      // post-If reads on the kept value's original component and branch-local
      // liveness on both identities before committing either rewrite.
      const auto& target = then_def ? else_ref : then_ref;
      const auto original = GetDefinedMemRef(GetTileTypeWithMemRef(keep->GetType()));
      const auto* base = target->base_.get();
      const auto* old_base = original->base_.get();
      const bool chained = !SamePhysicalWindow(original, target);
      // Tail reads of nested results are indexed under their pre-rewrite
      // windows. Neither identity is sufficient to prove a new write safe.
      if (nested_rewritten_bases.count(base) || nested_rewritten_bases.count(old_base)) continue;
      if (claimed.count(base) || protected_branch_bases_.count(base) ||
          protected_branch_bases_.count(old_base) || HasIndependentExternalUseAfterIf(branch, result, keep) ||
          !CanOverwriteWindow(branch, producer, original, /*check_post_if_reads=*/true) ||
          (chained && !CanOverwriteWindow(branch, producer, target, /*check_post_if_reads=*/false))) {
        continue;
      }
      if (!constraints) constraints.emplace(func);
      const auto* writer = CurrentBase(overwrite);
      if (!constraints->CanOverwrite(writer, base, old_base)) continue;
      RewriteTransaction transaction(*this);
      if (!RetargetAssign(overwrite, producer, target, MemorySpace::Vec, /*check_liveness=*/false,
                          old_base)) {
        continue;
      }
      PlanRewrite(result, target, MemorySpace::Vec);
      claimed.insert(base);
      rewritten.insert(base);
      // Carry target hazards forward even across a chain of more than two joins.
      if (constraints->load_bases.count(writer) || constraints->load_bases.count(old_base)) {
        constraints->load_bases.insert(base);
      }
      if (constraints->tpop_bases.count(writer) || constraints->tpop_bases.count(old_base)) {
        constraints->tpop_bases.insert(base);
      }
      transaction.Commit();
    }
    MergeRewrittenBases(nested_rewritten_bases, std::move(rewritten));
  }

  /// Keep required aliases current between successive phi decisions. Waiting
  /// until RetypeApplier would let a later phi choose an abandoned view window.
  void FollowBranchStorageAlias(const VarPtr& result, const VarPtr& source, const CallPtr& call = nullptr) {
    auto output = CurrentTileType(result);
    auto input = source ? CurrentTileType(source) : nullptr;
    if (!output || !input) return;
    auto target = GetDefinedMemRef(input);
    if (call && !op_predicates::BuiltinWritebackArgIndex(call->op_, call->args_.size())) {
      target = MakeAliasingMemRef(target, ComputeViewByteOffset(call, input), GetDefinedMemRef(output)->size_,
                                  result->span_);
    }
    if (!SamePhysicalWindow(GetDefinedMemRef(output), target) ||
        output->GetMemorySpace() != input->GetMemorySpace()) {
      PlanRewrite(result, target, input->GetMemorySpace());
    }
  }

  void VisitBranchStorageLoop(const LoopStmtPtr& loop, std::vector<StmtPtr>* allocations) {
    for (const auto& argument : loop->iter_args_) {
      FollowBranchStorageAlias(argument, AsVarLike(argument->initValue_));
    }
    VisitBranchStorage(loop->body_->stmts_, allocations);
    for (size_t i = 0; i < loop->return_vars_.size() && i < loop->iter_args_.size(); ++i) {
      // A zero-trip loop returns its initializer, not its body's yield storage.
      FollowBranchStorageAlias(loop->return_vars_[i], loop->iter_args_[i]);
    }
  }

  void VisitBranchStorage(const StmtPtr& stmt, std::vector<StmtPtr>* allocations) {
    if (auto seq = As<SeqStmts>(stmt)) {
      for (const auto& child : seq->stmts_) VisitBranchStorage(child, allocations);
    } else if (auto assign = As<AssignStmt>(stmt)) {
      auto source = alias_source_.find(assign->var_);
      if (source != alias_source_.end()) {
        FollowBranchStorageAlias(assign->var_, source->second, As<Call>(assign->value_));
      }
    } else if (auto loop = As<LoopStmt>(stmt)) {
      VisitBranchStorageLoop(loop, allocations);
    } else if (auto scope = As<ScopeStmt>(stmt)) {
      VisitBranchStorage(scope->body_, allocations);
    } else if (auto branch = As<IfStmt>(stmt)) {
      const auto& then_body = branch->then_body_;
      const auto& else_body = branch->else_body_;
      VisitBranchStorage(then_body->stmts_, allocations);
      if (else_body) VisitBranchStorage(else_body->stmts_, allocations);
      for (size_t i = 0; i < branch->return_vars_.size(); ++i) {
        auto result = branch->return_vars_[i];
        auto result_tile = CurrentTileType(result);
        if (!result_tile) continue;
        CHECK_SPAN(branch->HasElse() && then_body && else_body && i < then_body->yield_values_.size() &&
                       i < else_body->yield_values_.size(),
                   branch->span_)
            << "Buffer IR storage legalization requires both arms to yield every tile result";
        auto then_var = AsVarLike(then_body->yield_values_[i]);
        auto else_var = AsVarLike(else_body->yield_values_[i]);
        auto then_tile = then_var ? CurrentTileType(then_var) : nullptr;
        auto else_tile = else_var ? CurrentTileType(else_var) : nullptr;
        CHECK_SPAN(then_tile && else_tile, branch->span_)
            << "Buffer IR storage legalization requires tile branch yields to be storage variables";
        auto then_memref = GetDefinedMemRef(then_tile);
        auto else_memref = GetDefinedMemRef(else_tile);
        if (SamePhysicalWindow(then_memref, else_memref)) {
          PlanRewrite(result, then_memref, then_tile->GetMemorySpace());
          continue;
        }
        auto memory = result_tile->GetMemorySpace();
        CHECK_SPAN(memory.has_value() && *memory != MemorySpace::Acc, branch->span_)
            << "Buffer IR storage legalization requires divergent Acc branch results to be "
               "coalesced; Acc-to-Acc transfers are unsupported";
        auto base = std::make_shared<Var>("mem_branch_result_" + std::to_string(branch_storage_counter_++),
                                          GetPtrType(), result->span_);
        const auto size =
            std::max({GetDefinedMemRef(result_tile)->size_, then_memref->size_, else_memref->size_});
        auto target = std::make_shared<MemRef>(base, static_cast<int64_t>(0), size, result->span_);
        allocations->push_back(CreateAllocStatement(target, *memory));
        PlanRewrite(result, target, memory);
        RetargetBranchProducer(then_var, then_body->stmts_, target, memory);
        RetargetBranchProducer(else_var, else_body->stmts_, target, memory);
      }
    }
  }

  static size_t FindSet(std::vector<size_t>& parent, size_t value) {
    while (parent[value] != value) {
      parent[value] = parent[parent[value]];
      value = parent[value];
    }
    return value;
  }

  static void UnionSets(std::vector<size_t>& parent, size_t lhs, size_t rhs) {
    lhs = FindSet(parent, lhs);
    rhs = FindSet(parent, rhs);
    if (lhs != rhs) parent[rhs] = lhs;
  }

  // A descriptor has a lexical definition, but opening it does not write its
  // bytes. Only a proposed change of branch storage must account for reads
  // through descriptors opened later. Loop and accumulator bindings advance
  // at their own definitions, even when backed by a declared allocation.
  [[nodiscard]] bool OpensDeclaredStorage(const VarPtr& var) const {
    const auto def = defs_.find(var);
    if (def == defs_.end() || def->second.kind != VarDef::kAssign ||
        !IsExplicitAllocation(GetTypeMemRef(var->GetType()).value_or(nullptr))) {
      return false;
    }
    const auto call = transform_utils::GetCallFromStmt(def->second.assign_stmt);
    const auto* entry = call ? LookupOpEntry(call->op_) : nullptr;
    return entry && entry->GetExecutionMemoryAccessEvidence() == ExecutionMemoryAccessEvidence::NoAccess &&
           !op_predicates::GetBufferAliasSource(call);
  }

  void BuildAccessIndexes(const std::map<const IRNode*, std::set<VarPtr>>& reads,
                          const std::map<const IRNode*, std::set<VarPtr>>& writes,
                          bool index_branch_storage) {
    memref_component_.clear();
    physical_access_index_.clear();
    alias_read_index_.clear();
    physical_read_index_.clear();

    std::map<const MemRef*, MemRefPtr> unique_memrefs;
    auto register_var = [&](const VarPtr& var) {
      if (auto tile = GetTileTypeWithMemRef(var->GetType())) {
        auto memref = GetDefinedMemRef(tile);
        unique_memrefs.emplace(memref.get(), memref);
      }
    };
    for (const auto& [var, def] : defs_) {
      (void)def;
      register_var(var);
    }
    for (const auto& [stmt, vars] : reads) {
      (void)stmt;
      for (const auto& var : vars) register_var(var);
    }
    for (const auto& [stmt, vars] : writes) {
      (void)stmt;
      for (const auto& var : vars) register_var(var);
    }

    std::vector<MemRefPtr> memrefs;
    memrefs.reserve(unique_memrefs.size());
    for (const auto& [ptr, memref] : unique_memrefs) {
      (void)ptr;
      memrefs.push_back(memref);
    }
    std::vector<size_t> parent(memrefs.size());
    for (size_t i = 0; i < parent.size(); ++i) parent[i] = i;

    std::map<const Var*, std::vector<size_t>> by_base;
    for (size_t i = 0; i < memrefs.size(); ++i) by_base[memrefs[i]->base_.get()].push_back(i);
    for (const auto& [base, members] : by_base) {
      (void)base;
      struct StaticInterval {
        int64_t begin;
        __int128 end;
        size_t index;
      };
      std::vector<StaticInterval> intervals;
      std::vector<size_t> dynamic;
      for (size_t index : members) {
        if (auto offset = As<ConstInt>(memrefs[index]->byte_offset_)) {
          intervals.push_back(StaticInterval{
              offset->value_, static_cast<__int128>(offset->value_) + memrefs[index]->size_, index});
        } else {
          dynamic.push_back(index);
        }
      }
      std::sort(intervals.begin(), intervals.end(), [](const auto& lhs, const auto& rhs) {
        return std::tie(lhs.begin, lhs.end) < std::tie(rhs.begin, rhs.end);
      });
      if (!intervals.empty()) {
        size_t representative = intervals.front().index;
        __int128 component_end = intervals.front().end;
        for (size_t i = 1; i < intervals.size(); ++i) {
          if (static_cast<__int128>(intervals[i].begin) < component_end) {
            UnionSets(parent, representative, intervals[i].index);
            component_end = std::max(component_end, intervals[i].end);
          } else {
            representative = intervals[i].index;
            component_end = intervals[i].end;
          }
        }
      }
      // Symbolic offsets may overlap every window in their allocation.
      if (!dynamic.empty() && !members.empty()) {
        for (size_t index : members) UnionSets(parent, dynamic.front(), index);
      }
    }

    std::map<size_t, size_t> dense_component;
    for (size_t i = 0; i < memrefs.size(); ++i) {
      const size_t root = FindSet(parent, i);
      auto [it, inserted] = dense_component.emplace(root, dense_component.size());
      (void)inserted;
      memref_component_[memrefs[i].get()] = it->second;
    }

    std::map<size_t, std::vector<std::pair<size_t, size_t>>> physical_events;
    using ReadEvents = std::vector<VersionedReachableEventIndex::Event>;
    std::map<const Var*, ReadEvents> alias_events;
    std::map<size_t, ReadEvents> physical_read_events;
    auto record = [&](const IRNode* stmt, const VarPtr& var, bool is_read) {
      auto primary = stmt_order_.find(stmt);
      auto reverse = reverse_stmt_order_.find(stmt);
      if (primary == stmt_order_.end() || reverse == reverse_stmt_order_.end()) return;
      VersionedReachableEventIndex::Event event{primary->second, reverse->second, 0};
      if (is_read) {
        if (auto def = defs_.find(var); def != defs_.end()) {
          event.definition = def->second.order;
        }
        alias_events[ResolveAliasRoot(var).get()].push_back(event);
      }
      if (auto tile = GetTileTypeWithMemRef(var->GetType())) {
        auto component = memref_component_.find(GetDefinedMemRef(tile).get());
        if (component != memref_component_.end()) {
          physical_events[component->second].emplace_back(primary->second, reverse->second);
          if (is_read && index_branch_storage) {
            if (OpensDeclaredStorage(var)) event.definition = 0;
            physical_read_events[component->second].push_back(event);
          }
        }
      }
    };
    for (const auto& [stmt, vars] : reads) {
      for (const auto& var : vars) record(stmt, var, true);
    }
    for (const auto& [stmt, vars] : writes) {
      for (const auto& var : vars) record(stmt, var, false);
    }
    for (auto& [component, events] : physical_events) {
      physical_access_index_[component].Build(std::move(events));
    }
    // Index both possible yield roots. The accumulator path can reuse either
    // arm's input, while Vec yield repair inherits the then arm's storage.
    for (const auto& [result, def] : defs_) {
      if (def.kind != VarDef::kIfReturn) continue;
      const auto branch = As<IfStmt>(def.control_stmt);
      const size_t begin = stmt_order_.at(branch.get());
      const size_t reverse_end = reverse_stmt_end_order_.at(branch.get());
      for (const auto& arm : {branch->then_body_, branch->else_body_}) {
        if (!arm || def.return_idx >= arm->yield_values_.size()) continue;
        const auto input = AsVarLike(arm->yield_values_[def.return_idx]);
        if (!input) continue;
        const auto* root = ResolveAliasRoot(input).get();
        alias_read_index_[root].AddQuery(begin, def.order, reverse_end);
        if (index_branch_storage) {
          if (const auto tile = GetTileTypeWithMemRef(input->GetType())) {
            if (const auto comp = memref_component_.find(GetDefinedMemRef(tile).get());
                comp != memref_component_.end()) {
              physical_read_index_[comp->second].AddQuery(begin, def.order, reverse_end);
            }
          }
        }
      }
    }
    for (auto& [root, index] : alias_read_index_) index.Build(std::move(alias_events[root]));
    for (auto& [component, index] : physical_read_index_) {
      index.Build(std::move(physical_read_events[component]));
    }
  }

  /// A read of an older handle can repeat after an IfStmt through an enclosing
  /// loop's backedge, even when that read lexically precedes the IfStmt. Sweep
  /// the read sites and preorder loop intervals once, then binary-search the
  /// active loop stack for the outermost loop entered after each handle's
  /// definition. Each loop is pushed/popped once; event indexing and queries
  /// remain O(N log N), with no per-phi subtree or ancestor scans.
  void BuildRecurringReadIndexes(const std::map<const IRNode*, std::set<VarPtr>>& condition_reads,
                                 const std::map<const IRNode*, std::set<VarPtr>>& observation_reads,
                                 const DefMapVisitor::BindingReads& binding_reads,
                                 const std::vector<LoopStmtPtr>& loops, bool index_branch_storage) {
    recurring_alias_read_index_.clear();
    recurring_physical_read_index_.clear();
    // A carry's value advances on its own backedge, but re-entering its
    // binding from an outer loop consumes the initializer again. Attribute an
    // observed carry's entry read to that binding header, not to every use in
    // its body. Propagate observed bindings once along initializer chains so
    // intermediate carry versions survive intervening loops as well.
    // A consumed loop result also observes the initializer on a zero-trip
    // path. Definitely nonempty For results need no such entry observation.
    // Unused bindings remain non-observing; this worklist stays O(N log N).
    auto effective_observations = BuildPayloadObservations(defs_, observation_reads, binding_reads);
    std::vector<std::pair<size_t, const std::set<VarPtr>*>> ordered_reads;
    ordered_reads.reserve(effective_observations.size());
    for (const auto& [stmt, vars] : effective_observations) {
      ordered_reads.emplace_back(stmt_order_.at(stmt), &vars);
    }
    std::sort(ordered_reads.begin(), ordered_reads.end(),
              [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });

    // Half-open lexical intervals [begin, end) of the currently enclosing loops.
    std::vector<std::pair<size_t, size_t>> loop_stack;
    std::map<const Var*, std::vector<std::pair<size_t, size_t>>> recurring_events;
    std::map<size_t, std::vector<std::pair<size_t, size_t>>> physical_events;
    auto record_physical = [&](const VarPtr& var, const std::pair<size_t, size_t>& interval) {
      // Semantic aliases may still carry stale physical metadata before the
      // first normalization. Protect their canonical allocation as well.
      for (const auto& handle : {var, ResolveAliasRoot(var)}) {
        if (auto tile = GetTileTypeWithMemRef(handle->GetType())) {
          auto component = memref_component_.find(GetDefinedMemRef(tile).get());
          if (component != memref_component_.end()) physical_events[component->second].push_back(interval);
        }
      }
    };
    size_t next_loop = 0;
    for (const auto& [position, vars] : ordered_reads) {
      // A loop's own initializer is evaluated outside its recurrence. Its
      // header reads therefore see only loops with strictly earlier headers.
      while (next_loop < loops.size() && stmt_order_.at(loops[next_loop].get()) < position) {
        const auto& current_loop = loops[next_loop++];
        if (!LoopMayExecute(current_loop, true)) continue;
        const auto* loop = current_loop.get();
        const size_t begin = stmt_order_.at(loop);
        while (!loop_stack.empty() && loop_stack.back().second <= begin) loop_stack.pop_back();
        loop_stack.emplace_back(begin, stmt_end_order_.at(loop) + 1);
      }
      while (!loop_stack.empty() && loop_stack.back().second <= position) loop_stack.pop_back();
      for (const auto& var : *vars) {
        const auto def = defs_.find(var);
        const auto recurring =
            def == defs_.end()
                ? loop_stack.begin()  // Incoming handles predate even a root loop at order zero.
                : std::upper_bound(
                      loop_stack.begin(), loop_stack.end(), def->second.order,
                      [](size_t definition, const auto& interval) { return definition < interval.first; });
        if (recurring != loop_stack.end()) {
          recurring_events[ResolveAliasRoot(var).get()].push_back(*recurring);
        }
        // A later descriptor can observe a branch write even across an enclosing backedge.
        const auto physical =
            index_branch_storage && OpensDeclaredStorage(var) ? loop_stack.begin() : recurring;
        if (physical != loop_stack.end()) record_physical(var, *physical);
      }
    }
    // While conditions, unlike initializers, are evaluated again at the same
    // header. Preserve observations of older handles on that loop's backedge.
    for (const auto& [loop, vars] : condition_reads) {
      const size_t begin = stmt_order_.at(loop);
      for (const auto& var : vars) {
        const auto def = defs_.find(var);
        if (def == defs_.end() || def->second.order < begin) {
          const auto interval = std::make_pair(begin, stmt_end_order_.at(loop) + 1);
          recurring_events[ResolveAliasRoot(var).get()].push_back(interval);
          record_physical(var, interval);
        }
      }
    }
    for (auto& [root, events] : recurring_events) {
      recurring_alias_read_index_[root].Build(std::move(events));
    }
    for (auto& [component, events] : physical_events) {
      recurring_physical_read_index_[component].Build(std::move(events));
    }
  }

  [[nodiscard]] bool IsInside(const StmtPtr& inner, const StmtPtr& outer) const {
    if (!inner || !outer) return false;
    auto inner_order = stmt_order_.find(inner.get());
    auto outer_begin = stmt_order_.find(outer.get());
    auto outer_end = stmt_end_order_.find(outer.get());
    return inner_order != stmt_order_.end() && outer_begin != stmt_order_.end() &&
           outer_end != stmt_end_order_.end() && outer_begin->second <= inner_order->second &&
           inner_order->second <= outer_end->second;
  }

  void BuildAliasFamilies() {
    alias_source_.clear();
    alias_root_cache_.clear();
    inplace_source_.clear();
    inplace_root_cache_.clear();
    accumulator_input_cache_.clear();
    non_accumulator_producers_.clear();

    const auto& registry = OpRegistry::GetInstance();
    for (const auto& [var, def] : defs_) {
      if (def.kind == VarDef::kIterArg) {
        if (def.iter_arg) {
          if (auto init = AsVarLike(def.iter_arg->initValue_)) alias_source_[var] = init;
        }
        continue;
      }
      if (def.kind == VarDef::kForReturn || def.kind == VarDef::kWhileReturn) {
        auto loop = As<LoopStmt>(def.control_stmt);
        if (loop && def.return_idx < loop->iter_args_.size()) {
          alias_source_[var] = std::static_pointer_cast<const Var>(loop->iter_args_[def.return_idx]);
        }
        continue;
      }
      if (def.kind == VarDef::kIfReturn) {
        // Yield fixup uses the then window as the destination. Follow that
        // storage through nested joins while retaining each read's own SSA
        // definition order in the observation index.
        const auto branch = As<IfStmt>(def.control_stmt);
        const auto& values = branch->then_body_->yield_values_;
        if (def.return_idx >= values.size()) continue;
        const auto source = AsVarLike(values[def.return_idx]);
        const auto input = source ? GetTileTypeWithMemRef(source->GetType()) : nullptr;
        const auto result = GetTileTypeWithMemRef(var->GetType());
        if (SameKnownTileMemorySpace(input, result) && result->GetMemorySpace() == MemorySpace::Vec &&
            SamePhysicalWindow(GetDefinedMemRef(input), GetDefinedMemRef(result))) {
          alias_source_[var] = source;
        }
        continue;
      }
      if (def.kind != VarDef::kAssign) continue;
      auto assign = As<AssignStmt>(def.assign_stmt);
      if (!assign) continue;

      if (auto source = AsVarLike(assign->value_)) {
        // A bare SSA assignment is semantic identity even when lowering has
        // temporarily left stale MemRef metadata on one side.
        alias_source_[var] = source;
        inplace_source_[var] = source;
        continue;
      }

      auto call = As<Call>(assign->value_);
      if (!call || !call->op_ || !registry.IsRegistered(call->op_->name_)) continue;
      if (!op_predicates::OutputInheritsSourceBuffer(call->op_->name_)) continue;
      if (auto reuse_idx = op_predicates::BuiltinWritebackArgIndex(call->op_, call->args_.size())) {
        if (auto source = AsVarLike(call->args_[*reuse_idx])) {
          alias_source_[var] = source;
          inplace_source_[var] = source;
        }
        continue;
      }
      if (!call->args_.empty()) {
        if (auto source = AsVarLike(call->args_[0])) alias_source_[var] = source;
      }
    }
  }

  VarPtr ResolveAliasRoot(const VarPtr& var) {
    auto cached = alias_root_cache_.find(var);
    if (cached != alias_root_cache_.end()) return cached->second;

    std::vector<VarPtr> path;
    std::set<const Var*> seen;
    VarPtr current = var;
    while (seen.insert(current.get()).second) {
      auto source = alias_source_.find(current);
      if (source == alias_source_.end()) break;
      path.push_back(current);
      current = source->second;
      auto root_cached = alias_root_cache_.find(current);
      if (root_cached != alias_root_cache_.end()) {
        current = root_cached->second;
        break;
      }
    }
    for (const auto& member : path) alias_root_cache_[member] = current;
    alias_root_cache_[var] = current;
    return current;
  }

  VarPtr ResolveInplaceRoot(const VarPtr& var) {
    auto cached = inplace_root_cache_.find(var);
    if (cached != inplace_root_cache_.end()) return cached->second;

    std::vector<VarPtr> path;
    std::set<const Var*> seen;
    VarPtr current = var;
    while (seen.insert(current.get()).second) {
      auto source = inplace_source_.find(current);
      if (source == inplace_source_.end()) break;
      path.push_back(current);
      current = source->second;
      auto root_cached = inplace_root_cache_.find(current);
      if (root_cached != inplace_root_cache_.end()) {
        current = root_cached->second;
        break;
      }
    }
    for (const auto& member : path) inplace_root_cache_[member] = current;
    inplace_root_cache_[var] = current;
    return current;
  }

  // Visit outer carries first so nested loops see their canonical storage.
  void VisitLoops(const StmtPtr& stmt) {
    if (!stmt) return;
    if (auto seq = As<SeqStmts>(stmt)) {
      for (const auto& s : seq->stmts_) VisitLoops(s);
    } else if (auto control = As<ControlFlowStmt>(stmt)) {
      if (auto loop = As<LoopStmt>(control)) PropagateLoopCarries(loop);
      control->ForEachBody([&](const ControlFlowBodyPtr& body) { VisitLoops(body->stmts_); });
    } else if (auto scope = As<ScopeStmt>(stmt)) {
      VisitLoops(scope->body_);
    }
  }

  void PropagateLoopCarries(const LoopStmtPtr& loop) {
    if (loop->iter_args_.empty()) return;
    const auto& yield = loop->body_;
    if (!yield) return;

    for (size_t i = 0; i < loop->iter_args_.size() && i < yield->yield_values_.size(); ++i) {
      auto ia = loop->iter_args_[i];
      // An enclosing loop can retype this iter_arg. Propagate its current storage.
      auto ia_var_key = std::static_pointer_cast<const Var>(ia);
      auto rit = rewrites_.find(ia_var_key);
      TypePtr ia_type = (rit != rewrites_.end()) ? rit->second : ia->GetType();
      auto ia_tile = GetTileTypeWithMemRef(ia_type);
      if (!ia_tile) continue;
      auto target_memref = GetDefinedMemRef(ia_tile);
      auto target_memory = ia_tile->GetMemorySpace();

      auto yield_var = AsVarLike(yield->yield_values_[i]);
      if (!yield_var) continue;

      TryRetargetVar(yield_var, target_memref, target_memory);
    }
  }

  // Walk the IR; coalesce every accumulator if-phi we encounter.
  void VisitIfPhisForAccumulator(const StmtPtr& stmt) {
    if (!stmt) return;
    if (auto seq = As<SeqStmts>(stmt)) {
      for (const auto& s : seq->stmts_) VisitIfPhisForAccumulator(s);
    } else if (auto control = As<ControlFlowStmt>(stmt)) {
      // Coalesce nested accumulator phis before their enclosing K-window phi.
      // A later child rewrite could overwrite the outer target.
      control->ForEachBody([&](const ControlFlowBodyPtr& body) { VisitIfPhisForAccumulator(body->stmts_); });
      if (auto branch = As<IfStmt>(control)) TryCoalesceAccIfPhi(branch);
    } else if (auto scope = As<ScopeStmt>(stmt)) {
      VisitIfPhisForAccumulator(scope->body_);
    }
  }

  struct AccumulatorTarget {
    MemRefPtr memref;
    std::optional<MemorySpace> memory_space;
    // Canonical reused input whose pre-existing aliases must remain observable.
    // This is populated for both direct in-place accumulator producers and
    // branch-local accumulator loops.
    VarPtr reused_input;
  };

  // Resolve the canonical allocation of an in-place accumulator producer. A
  // bare SSA alias may still carry a stale type after a nested child rewrite,
  // so return the underlying producer's target rather than a boolean that would
  // make the caller accidentally select the alias's stale MemRef.
  std::optional<AccumulatorTarget> FindInplaceAccumulatorProducer(const VarPtr& var) {
    auto in_var = FindAccumulatorInput(var);
    if (!in_var) return std::nullopt;
    auto in_tile = CurrentTileType(in_var);
    if (!in_tile) return std::nullopt;
    // The registered reuse input is authoritative. Lowering may have left the
    // Call result typed on an older allocation; TryRetargetVar below repairs the
    // result onto this canonical input allocation before the phi is rewritten.
    return AccumulatorTarget{GetDefinedMemRef(in_tile), in_tile->GetMemorySpace(), in_var};
  }

  VarPtr FindAccumulatorInput(const VarPtr& var) {
    auto cached = accumulator_input_cache_.find(var);
    if (cached != accumulator_input_cache_.end()) return cached->second;
    if (non_accumulator_producers_.count(var) != 0) return nullptr;

    std::vector<VarPtr> path;
    std::set<const Var*> seen;
    VarPtr current = var;
    VarPtr result;
    while (seen.insert(current.get()).second) {
      auto known = accumulator_input_cache_.find(current);
      if (known != accumulator_input_cache_.end()) {
        result = known->second;
        break;
      }
      if (non_accumulator_producers_.count(current) != 0) break;
      path.push_back(current);

      auto def = defs_.find(current);
      if (def == defs_.end() || def->second.kind != VarDef::kAssign) break;
      auto assign = As<AssignStmt>(def->second.assign_stmt);
      if (!assign) break;
      if (auto alias = AsVarLike(assign->value_)) {
        current = alias;
        continue;
      }
      auto call = As<Call>(assign->value_);
      if (!call || !call->op_) break;
      auto reuse_idx = op_predicates::BuiltinWritebackArgIndex(call->op_, call->args_.size());
      if (!reuse_idx.has_value()) break;
      result = AsVarLike(call->args_[*reuse_idx]);
      break;
    }
    for (const auto& member : path) {
      if (result) {
        accumulator_input_cache_[member] = result;
      } else {
        non_accumulator_producers_.insert(member);
      }
    }
    return result;
  }

  /// True when ``var`` is an alias/in-place producer chain whose reused input
  /// ultimately reaches ``root``. This proves accumulator semantics without
  /// relying on the MemRefs already being coalesced: MemoryReuse may have just
  /// packed one member of the family onto another physical window, which is the
  /// mismatch this analysis exists to repair.
  bool IsInplaceChainRootedAt(const VarPtr& var, const VarPtr& root) {
    return ResolveInplaceRoot(var).get() == root.get();
  }

  /// Resolve a branch-local accumulator loop seeded by a value defined outside
  /// ``branch_scope``. Both locality halves are required: the loop itself must
  /// be inside the branch and its seed must be outside it.
  std::optional<AccumulatorTarget> FindExternallySeededAccumulatorLoop(const VarPtr& var,
                                                                       const IfStmtPtr& branch_scope) {
    auto it = defs_.find(var);
    if (it == defs_.end() || it->second.kind != VarDef::kForReturn) return std::nullopt;
    auto loop = As<ForStmt>(it->second.control_stmt);
    if (!loop || it->second.return_idx >= loop->iter_args_.size()) return std::nullopt;

    if (!IsInside(loop, branch_scope)) return std::nullopt;

    auto init = AsVarLike(loop->iter_args_[it->second.return_idx]->initValue_);
    auto init_tile = init ? CurrentTileType(init) : nullptr;
    if (!init || !CurrentTileType(var) || !init_tile) return std::nullopt;

    auto init_def = defs_.find(init);
    if (init_def != defs_.end() && IsInside(init_def->second.definition_stmt, branch_scope)) {
      return std::nullopt;
    }

    auto body_yield = loop->body_;
    if (!body_yield || it->second.return_idx >= body_yield->yield_values_.size()) return std::nullopt;
    auto yielded = AsVarLike(body_yield->yield_values_[it->second.return_idx]);
    auto iter_arg = std::static_pointer_cast<const Var>(loop->iter_args_[it->second.return_idx]);
    if (!yielded || !IsInplaceChainRootedAt(yielded, iter_arg)) return std::nullopt;
    return AccumulatorTarget{GetDefinedMemRef(init_tile), init_tile->GetMemorySpace(), init};
  }

  // For an IfStmt whose branches yield an in-place accumulator on one side and a
  // fresh seed on the other (a different L0C buffer), retarget the seed onto the
  // accumulator buffer.  Scoped to Acc — the ISA case with no legal reconciling
  // move.  A declined retarget is a hard error (see CoalesceAccumulatorIfPhis).
  void TryCoalesceAccIfPhi(const IfStmtPtr& if_stmt) {
    if (!if_stmt->HasElse() || if_stmt->return_vars_.empty()) return;
    auto then_yield = if_stmt->then_body_;
    auto else_yield = if_stmt->else_body_;
    if (!then_yield || !else_yield) return;

    for (size_t i = 0; i < if_stmt->return_vars_.size(); ++i) {
      if (i >= then_yield->yield_values_.size() || i >= else_yield->yield_values_.size()) continue;
      auto then_var = AsVarLike(then_yield->yield_values_[i]);
      auto else_var = AsVarLike(else_yield->yield_values_[i]);
      if (!then_var || !else_var) continue;

      auto then_target = FindInplaceAccumulatorProducer(then_var);
      if (!then_target) then_target = FindExternallySeededAccumulatorLoop(then_var, if_stmt);
      auto else_target = FindInplaceAccumulatorProducer(else_var);
      if (!else_target) else_target = FindExternallySeededAccumulatorLoop(else_var, if_stmt);
      if (then_target.has_value() == else_target.has_value()) continue;  // need exactly one accumulator

      const bool then_acc = then_target.has_value();
      const VarPtr& acc_var = then_acc ? then_var : else_var;
      const VarPtr& seed_var = then_acc ? else_var : then_var;
      const AccumulatorTarget& target = then_acc ? *then_target : *else_target;

      auto seed_tile = CurrentTileType(seed_var);
      if (!seed_tile) continue;
      if (target.memory_space != MemorySpace::Acc) continue;  // Acc-only (no legal move)

      const bool seed_already_shared = SamePhysicalWindow(target.memref, GetDefinedMemRef(seed_tile));

      auto seed_def = defs_.find(seed_var);
      if (!seed_already_shared && seed_def == defs_.end()) continue;

      // The `check_liveness=false` bypass below is only sound when branch
      // exclusivity actually applies, which requires BOTH:
      //  (a) the seed producer is lexically *inside* this IfStmt's branch — a
      //      pre-if value yielded through the branch runs unconditionally and
      //      would clobber the accumulator the sibling in-place branch reads; and
      //  (b) the accumulator buffer is dead *within the branch* after the seed
      //      (exclusivity covers only cross-branch and post-if reads, not a
      //      same-branch tail read between the seed producer and the yield).
      // When either fails, leave the phi untouched here. YieldFixup will fail
      // loudly rather than emit an unsupported Acc->Acc move.
      if (!seed_already_shared) {
        if (!IsInside(seed_def->second.definition_stmt, if_stmt)) continue;
        if (!IsTargetDeadAfterDefinition(seed_def->second, target.memref,
                                         /*stop_at=*/if_stmt.get())) {
          continue;
        }
      }

      // A branch-local loop can reuse a seed defined outside the IfStmt only
      // when that external value is not observed independently after the phi.
      // Otherwise retargeting the sibling seed would clobber the external value
      // on the path where the loop does not execute.
      if (target.reused_input &&
          HasIndependentExternalUseAfterIf(if_stmt, if_stmt->return_vars_[i], target.reused_input)) {
        continue;
      }

      // Coalescing one phi is atomic. Retargeting the accumulator side may
      // recursively plan several rewrites before the seed side is inspected;
      // a later decline must not leak that partial family into the pass-wide
      // rewrite map.
      RewriteTransaction transaction(*this);

      // Align any alias/ForReturn wrapper on the accumulator side with the
      // canonical producer target before using it as the phi's allocation.
      INTERNAL_CHECK_SPAN(TryRetargetVar(acc_var, target.memref, target.memory_space), acc_var->span_)
          << "Internal error: cannot align the accumulator branch with its canonical L0C allocation";

      // Now safe: (a)+(b) plus exclusivity cover every read of the target allocation, so we
      // bypass the global liveness (which would false-decline on the legitimate
      // post-if phi consumer). A remaining decline is a genuine "cannot coalesce
      // this Acc phi" — fail loud, since no legal Acc->Acc move exists.
      bool ok = seed_already_shared;
      if (!seed_already_shared) {
        if (seed_def->second.kind == VarDef::kAssign) {
          auto seed_assign = As<AssignStmt>(seed_def->second.assign_stmt);
          if (!seed_assign) continue;
          if (As<Call>(seed_assign->value_)) {
            ok = RetargetAssign(seed_var, seed_def->second, target.memref, target.memory_space,
                                /*check_liveness=*/false);
          } else if (AsVarLike(seed_assign->value_)) {
            ok = TryRetargetVar(seed_var, target.memref, target.memory_space);
          } else {
            continue;
          }
        } else if (seed_def->second.kind == VarDef::kForReturn) {
          ok = TryRetargetVar(seed_var, target.memref, target.memory_space);
        } else {
          continue;
        }
      }
      INTERNAL_CHECK_SPAN(ok, seed_var->span_)
          << "Internal error: cannot coalesce L0C accumulator across a peeled if-phi — seed producer '"
          << seed_var->name_hint_
          << "' refused retarget onto the accumulator buffer, which would force an illegal "
             "Acc->Acc tile.move.";

      // The phi itself is part of the semantic accumulator family. Pinning it
      // here is required by the PTOAS planner, which skips legacy MemoryReuse
      // and otherwise declares a separate head handle for the merged value.
      PlanRewrite(if_stmt->return_vars_[i], target.memref, target.memory_space);
      transaction.Commit();
    }
  }

  TileTypePtr CurrentTileType(const VarPtr& var) {
    auto it = rewrites_.find(var);
    auto type = (it != rewrites_.end()) ? it->second : var->GetType();
    return GetTileTypeWithMemRef(type);
  }

  MemRefPtr CurrentMemRef(const VarPtr& var) {
    auto tile = CurrentTileType(var);
    return tile ? GetDefinedMemRef(tile) : nullptr;
  }

  /// Current (possibly-rewritten) MemRef base of `var`.
  const Var* CurrentBase(const VarPtr& var) {
    auto tile = CurrentTileType(var);
    if (!tile) return nullptr;
    return GetDefinedMemRef(tile)->base_.get();
  }

  [[nodiscard]] bool IsExplicitAllocation(const MemRefPtr& memref) const {
    return memref &&
           (memref->is_pinned_ || (memref->base_ && explicit_alloc_bases_.count(memref->base_.get()) != 0));
  }

  [[nodiscard]] bool IsCrossCoreAllocation(const MemRefPtr& memref) const {
    return memref && memref->base_ && cross_core_alloc_bases_.count(memref->base_.get()) != 0;
  }

  /// Whether storage currently bound to `current` may be retargeted onto `target`.
  ///
  /// Same physical window (same root, slot count/index, offset, and size) is
  /// always allowed. Across distinct windows, never move an author-declared
  /// (`pinned`), cross-core (`shared_id`), or remote (`is_remote`) binding onto
  /// another root/slot/window, and never redirect an unannotated write into a
  /// cross-core shared or remote proxy allocation.
  [[nodiscard]] bool CanRetargetStorage(const MemRefPtr& current, const MemRefPtr& target) const {
    if (SamePhysicalWindow(current, target)) return true;
    if (IsExplicitAllocation(current)) return false;
    if (IsCrossCoreAllocation(target)) return false;
    return true;
  }

  /// Attempts to rewrite `var`'s MemRef to `target` by walking its producer chain.
  /// Returns true if var already has target MemRef or a rewrite was planned.
  bool TryRetargetVar(const VarPtr& var, const MemRefPtr& target, std::optional<MemorySpace> target_memory) {
    const auto current = CurrentMemRef(var);
    if (SamePhysicalWindow(current, target)) return true;  // already aligned
    if (!CanRetargetStorage(current, target)) return false;
    if (!visiting_.insert(var).second) return false;  // cycle
    struct Guard {
      std::set<VarPtr>* s;
      VarPtr v;
      ~Guard() { s->erase(v); }
    } g{&visiting_, var};

    RewriteTransaction transaction(*this);

    auto it = defs_.find(var);
    if (it == defs_.end()) return false;
    const auto& def = it->second;

    bool retargeted = false;
    if (def.kind == VarDef::kAssign) {
      retargeted = RetargetAssign(var, def, target, target_memory);
    } else if (def.kind == VarDef::kIfReturn) {
      retargeted = RetargetIfReturn(var, def, target, target_memory);
    } else if (def.kind == VarDef::kForReturn) {
      retargeted = RetargetForReturn(var, def, target, target_memory);
    } else if (def.kind == VarDef::kIterArg) {
      retargeted = RetargetIterArg(var, def, target, target_memory);
    }
    if (retargeted) transaction.Commit();
    return retargeted;
  }

  /// Retype a Var defined by an AssignStmt.
  ///
  /// `check_liveness` gates the general dead-at-assign check (IsTargetDeadAtAssign).
  /// Branch rewrites can supply a fresh target or a narrower liveness proof.
  /// A chained overwrite also checks operands against the pre-rewrite base.
  bool RetargetAssign(const VarPtr& var, const VarDef& def, const MemRefPtr& target,
                      std::optional<MemorySpace> target_memory, bool check_liveness = true,
                      const Var* original_base = nullptr) {
    if (!CanRetargetStorage(CurrentMemRef(var), target)) return false;
    auto assign = As<AssignStmt>(def.assign_stmt);
    INTERNAL_CHECK_SPAN(assign, var->span_) << "Internal error: kAssign VarDef must carry an AssignStmt";
    auto call = As<Call>(assign->value_);
    if (!call) {
      auto alias = AsVarLike(assign->value_);
      if (!alias) return false;
      auto alias_tile = GetTileTypeWithMemRef(alias->GetType());
      auto var_tile = GetTileTypeWithMemRef(var->GetType());
      if (!alias_tile || !var_tile ||
          !SamePhysicalWindow(GetDefinedMemRef(alias_tile), GetDefinedMemRef(var_tile))) {
        return false;
      }
      if (!TryRetargetVar(alias, target, target_memory)) return false;
      PlanRewrite(var, target, target_memory);
      return true;
    }
    const auto& reg = OpRegistry::GetInstance();
    if (!reg.IsRegistered(call->op_->name_)) return false;
    const auto& entry = reg.GetEntry(call->op_->name_);

    auto reuse_idx = op_predicates::BuiltinWritebackArgIndex(call->op_, call->args_.size());
    if (reuse_idx.has_value()) {
      // Pinned output: can't change this stmt's LHS MemRef; recurse onto pinned input.
      auto input_var = AsVarLike(call->args_[*reuse_idx]);
      if (!input_var) return false;
      if (!TryRetargetVar(input_var, target, target_memory)) return false;
      // Also record that `var`'s MemRef should follow the pinned input to target.
      PlanRewrite(var, target, target_memory);
      return true;
    }

    // Decline retargeting for ops whose output memory is not fully captured
    // by the LHS type alone:
    //   1. Buffer-aliasing view ops — output MemRef inherits the input's view
    //      byte_offset_ / size_, which rewriting with target's full MemRef
    //      would silently drop.  `tile.transpose` is declined here too, even
    //      though it permutes into a fresh buffer and so has no inherited view
    //      offset to lose: `set_output_memory_inherit_input()` also pins its
    //      output's memory SPACE to its input's, and nothing below enforces
    //      that — case 4 reads a null `deduce_output_memory` for an
    //      inherit-input op and never fires, and case 3 compares MemRef bases,
    //      not spaces.  Retyping its LHS onto a different-space target would
    //      contradict the relation InferTileMemorySpace established.  Making
    //      transpose retargetable needs that space guard first.
    //   2. Ops that encode output memory in a `target_memory` kwarg (e.g.
    //      tile.create / tile.move / tile.load) — retyping the LHS to a
    //      different memory_space would require rewriting the kwarg too.
    //      Same-memory_space retypes are safe: only the MemRef base changes,
    //      while the op's declared output memory stays consistent.
    //   3. Ops registered `not_inplace_safe()` (e.g. tile.mrgsort_format1)
    //      whose implementation requires src buffer != dst buffer.  If any
    //      input of the call already lives on `target_base`, retyping the
    //      output onto the same buffer creates an in-place execution that
    //      the op cannot handle and fails at runtime.
    //   4. Ops with a registered *fixed* output memory space (e.g. every
    //      `tile.add`-style elementwise op is `set_output_memory(Vec)`) when
    //      the target sits in a different space.  The op physically cannot
    //      write there, so retyping the LHS would only mint IR that claims a
    //      Vec-only op produces DDR.  Declining leaves the carry yielding a
    //      different buffer than its init, which YieldFixupMutator reconciles
    //      with a real move (see AlignLoopCarriesToInitMutator's contract).
    //      Same-space targets are unaffected: only the MemRef base moves.
    if (entry.OutputMemoryInheritsInput()) {
      // Most view ops can carry a sub-region offset, so retargeting their LHS
      // directly would lose view-relative addressing. tile.set_validshape is
      // the narrow exception: it is a zero-offset, shape-preserving alias of
      // its first argument. Retarget that storage producer first, then record
      // the view result on the same target. This lets padded loop-carried Acc
      // initializers coalesce with their accumulator instead of leaving a
      // divergent Acc carry for YieldFixup to reject.
      if (!IsOp(call, "tile.set_validshape") || call->args_.empty()) return false;
      auto input_var = AsVarLike(call->args_[0]);
      if (!input_var) return false;
      auto input_tile = GetTileTypeWithMemRef(input_var->GetType());
      auto output_tile = GetTileTypeWithMemRef(var->GetType());
      if (!input_tile || !output_tile ||
          !SamePhysicalWindow(GetDefinedMemRef(input_tile), GetDefinedMemRef(output_tile))) {
        return false;
      }
      if (!TryRetargetVar(input_var, target, target_memory)) return false;
      PlanRewrite(var, target, target_memory);
      return true;
    }
    if (HasKwarg(*call, "target_memory") && !TargetMemoryKwargMatches(*call, target_memory)) {
      return false;
    }
    if (FixedOutputMemoryConflicts(entry, *call, target_memory)) return false;
    const auto rule = GetOutputAliasRule(call);
    ExprReadBaseCollector reads(&rewrites_);
    if (rule && rule->forbidden_output_alias_args) {
      for (size_t index : *rule->forbidden_output_alias_args) {
        if (index < call->args_.size()) reads.VisitExpr(call->args_[index]);
      }
    } else if (!entry.IsInplaceSafe()) {
      for (const auto& arg : call->args_) reads.VisitExpr(arg);
    }
    if (reads.bases.count(target->base_.get()) || (original_base && reads.bases.count(original_base))) {
      return false;
    }

    // Unconstrained: check liveness, then plan retype.  (Skipped for if-phi
    // branch coalescing, where branch exclusivity is a stronger guarantee.)
    if (check_liveness && !IsTargetDeadAtAssign(def, target)) return false;
    PlanRewrite(var, target, target_memory);
    return true;
  }

  static bool HasKwarg(const Call& call, const std::string& key) {
    for (const auto& [k, _] : call.kwargs_) {
      if (k == key) return true;
    }
    return false;
  }

  /// True when the call has a `target_memory` kwarg whose MemorySpace value
  /// equals `target_memory`. Used to allow retypes that change the MemRef
  /// base but keep the memory space the same — the kwarg stays consistent
  /// with the new LHS type without rewriting.  Caller must have verified
  /// `HasKwarg(call, "target_memory")` first; AnyCast errors propagate as
  /// pypto exceptions if the kwarg holds an unexpected type (which would be
  /// an internal IR consistency bug rather than a retype-decline signal).
  static bool TargetMemoryKwargMatches(const Call& call, std::optional<MemorySpace> target_memory) {
    if (!target_memory.has_value()) return false;
    for (const auto& [k, v] : call.kwargs_) {
      if (k != "target_memory") continue;
      return AnyCast<MemorySpace>(v, "kwarg key: target_memory") == *target_memory;
    }
    return false;
  }

  /// True when the op resolves to a concrete output memory space that differs
  /// from `target_memory` — i.e. retyping the LHS would claim the op writes
  /// somewhere it physically cannot.  Ops that defer the choice (the resolver
  /// returns nullopt: inherit-input and the retargetable `target_memory`-kwarg
  /// ops) are not constrained here and are handled by their own guards above.
  static bool FixedOutputMemoryConflicts(const OpRegistryEntry& entry, const Call& call,
                                         std::optional<MemorySpace> target_memory) {
    if (!target_memory.has_value()) return false;
    const auto& spec = entry.GetMemorySpec();
    if (!spec.has_value() || !spec->deduce_output_memory) return false;
    // Resolve against the call's own kwargs so a kwarg-driven op reports the
    // space it actually produces rather than its registered default.
    auto fixed = spec->deduce_output_memory(call.kwargs_);
    return fixed.has_value() && *fixed != *target_memory;
  }

  /// Retype an IfStmt return_var: recurse into both branches' yield values.
  bool RetargetIfReturn(const VarPtr& var, const VarDef& def, const MemRefPtr& target,
                        std::optional<MemorySpace> target_memory) {
    auto if_stmt = As<IfStmt>(def.control_stmt);
    if (!if_stmt) return false;
    size_t idx = def.return_idx;

    auto visit_branch = [&](const ControlFlowBodyPtr& body) -> bool {
      const auto& y = body;
      if (!y || idx >= y->yield_values_.size()) return false;
      auto yv = AsVarLike(y->yield_values_[idx]);
      if (!yv) return false;
      return TryRetargetVar(yv, target, target_memory);
    };

    bool then_ok = visit_branch(if_stmt->then_body_);
    bool else_ok = if_stmt->HasElse() ? visit_branch(if_stmt->else_body_) : true;
    if (!then_ok || !else_ok) return false;

    PlanRewrite(var, target, target_memory);
    return true;
  }

  /// Retype a ForStmt return_var: recurse into the loop's body-yield value.
  /// Pushing the target onto the body-yield-value also pushes it transitively
  /// onto the iter_arg (via the matmul_acc-style pinned chain) and onto the
  /// init.  After all recursive PlanRewrites, the iter_arg's MemRef will
  /// match the target, and YieldFixupMutator's PatchIterArgsAndReturnVars
  /// finalises iter_arg/return_var TileType updates.
  bool RetargetForReturn(const VarPtr& var, const VarDef& def, const MemRefPtr& target,
                         std::optional<MemorySpace> target_memory) {
    auto for_stmt = As<ForStmt>(def.control_stmt);
    if (!for_stmt) return false;
    size_t idx = def.return_idx;

    auto y = for_stmt->body_;
    if (!y || idx >= y->yield_values_.size()) return false;
    auto yv = AsVarLike(y->yield_values_[idx]);
    if (!yv) return false;
    if (!TryRetargetVar(yv, target, target_memory)) return false;

    // Also retype the corresponding iter_arg's init so the next iteration's
    // loop-carried value reads from the same buffer the body just wrote.
    if (idx < for_stmt->iter_args_.size()) {
      auto ia = for_stmt->iter_args_[idx];
      auto init_var = AsVarLike(ia->initValue_);
      if (init_var && !TryRetargetVar(init_var, target, target_memory)) return false;
      // Plan rewrite for the IterArg itself (its TileType will be updated).
      PlanRewrite(std::static_pointer_cast<const Var>(ia), target, target_memory);
    }

    PlanRewrite(var, target, target_memory);
    return true;
  }

  /// Retype an IterArg: push the target onto its initValue. The iter_arg
  /// itself records a rewrite so RetypeApplier substitutes its TileType in
  /// body references.
  bool RetargetIterArg(const VarPtr& var, const VarDef& def, const MemRefPtr& target,
                       std::optional<MemorySpace> target_memory) {
    auto iter_arg = def.iter_arg;
    if (!iter_arg) return false;
    auto init_var = AsVarLike(iter_arg->initValue_);
    if (!init_var) return false;
    if (!TryRetargetVar(init_var, target, target_memory)) return false;
    PlanRewrite(var, target, target_memory);
    return true;
  }

  /// Keep optional branch-producer eligibility conservative as aliases move.
  /// Each handle contributes once, even when its original descriptor was stale.
  void UpdateBranchStorageHandle(const VarPtr& var, const TypePtr& type) {
    auto tracked = branch_storage_handle_bases_.find(var.get());
    if (tracked == branch_storage_handle_bases_.end()) return;
    auto tile = GetTileTypeWithMemRef(type);
    if (!tile) return;
    const auto* base = GetDefinedMemRef(tile)->base_.get();
    if (base == tracked->second) return;
    auto& previous_count = storage_handle_counts_[tracked->second];
    INTERNAL_CHECK_SPAN(previous_count > 0, var->span_)
        << "Internal error: branch storage handle count must remain positive";
    --previous_count;
    ++storage_handle_counts_[base];
    tracked->second = base;
  }

  /// IterArg keys are stored under their `Var` base via static_pointer_cast;
  /// `rewrites_` keying compares shared_ptr control blocks, not static types,
  /// so `RetypeApplier`'s ForStmt handler can find the IterArg's planned
  /// retype using the same VarPtr-keyed lookup as ordinary AssignStmt LHS
  /// rewrites. Every recursive retarget attempt is transactional: if any arm
  /// declines, RollbackRewrites restores all entries written since that
  /// attempt's checkpoint, including successful nested attempts.
  void PlanRewrite(const VarPtr& var, const MemRefPtr& target, std::optional<MemorySpace> target_memory) {
    auto new_type = CloneTypeWithMemRef(var->GetType(), target, target_memory);
    UpdateBranchStorageHandle(var, new_type);
    auto previous = rewrites_.find(var);
    rewrite_journal_.push_back(RewriteJournalEntry{
        var, previous == rewrites_.end() ? std::nullopt : std::optional<TypePtr>(previous->second)});
    rewrites_[var] = new_type;
  }

  void RollbackRewrites(size_t checkpoint) {
    INTERNAL_CHECK(checkpoint <= rewrite_journal_.size()) << "Invalid rewrite transaction checkpoint";
    while (rewrite_journal_.size() > checkpoint) {
      auto entry = std::move(rewrite_journal_.back());
      rewrite_journal_.pop_back();
      UpdateBranchStorageHandle(entry.var, entry.previous.value_or(entry.var->GetType()));
      if (entry.previous.has_value()) {
        rewrites_[entry.var] = *entry.previous;
      } else {
        rewrites_.erase(entry.var);
      }
    }
  }

  /// True when the reused input is independently observed after the IfStmt,
  /// either in its lexical suffix or on a later enclosing-loop iteration.
  /// Retargeting the fresh branch must not add a write visible to that observer.
  bool HasIndependentExternalUseAfterIf(const IfStmtPtr& if_stmt, const VarPtr& if_return,
                                        const VarPtr& observed_input) {
    if (!observed_input) return false;
    auto return_def = defs_.find(if_return);
    if (return_def == defs_.end() || return_def->second.kind != VarDef::kIfReturn) return true;
    const auto* alias_root = ResolveAliasRoot(observed_input).get();
    auto if_begin = stmt_order_.find(if_stmt.get());
    if (if_begin == stmt_order_.end()) return true;
    auto recurring = recurring_alias_read_index_.find(alias_root);
    if (recurring != recurring_alias_read_index_.end() &&
        recurring->second.HasAfter(0, if_begin->second, if_begin->second)) {
      return true;
    }
    auto reads = alias_read_index_.find(alias_root);
    return reads == alias_read_index_.end() || reads->second.ObservedAfter(if_begin->second);
  }

  /// Is target's physical window untouched after the definition, including
  /// observations reached through an enclosing-loop backedge? Check recurrence
  /// before the nearest-loop/branch suffix so loop-carry retargeting cannot
  /// overwrite old values before the accumulator-phi coalescer runs. The dual
  /// lexical ordering excludes mutually exclusive sibling arms.
  bool IsTargetDeadAfterDefinition(const VarDef& def, const MemRefPtr& target,
                                   const Stmt* stop_at = nullptr) {
    if (!target || !def.definition_stmt) return false;
    auto component = memref_component_.find(target.get());
    if (component == memref_component_.end()) return false;
    // Include every recurrence interval spanning this producer, including its
    // own loop: a handle defined before that loop can observe the old seed on
    // the next iteration. Reads of the advancing carry itself already exclude
    // its own loop when the recurrence index compares logical definitions.
    auto recurring = recurring_physical_read_index_.find(component->second);
    if (recurring != recurring_physical_read_index_.end() &&
        recurring->second.HasAfter(0, def.order, def.order)) {
      return false;
    }
    auto accesses = physical_access_index_.find(component->second);
    if (accesses == physical_access_index_.end()) return true;

    const Stmt* boundary = stop_at;
    if (!boundary && def.nearest_loop) boundary = def.nearest_loop.get();
    if (!boundary && analysis_root_) boundary = analysis_root_.get();
    auto boundary_end = stmt_end_order_.find(boundary);
    auto reverse_definition = reverse_stmt_order_.find(def.definition_stmt.get());
    if (boundary_end == stmt_end_order_.end() || reverse_definition == reverse_stmt_order_.end()) {
      return false;
    }
    if (def.kind == VarDef::kIfReturn || def.kind == VarDef::kForReturn || def.kind == VarDef::kWhileReturn) {
      auto reverse_end = reverse_stmt_end_order_.find(def.definition_stmt.get());
      if (reverse_end == reverse_stmt_end_order_.end()) return false;
      return !accesses->second.HasAfter(def.order + 1, boundary_end->second, reverse_end->second);
    }
    return !accesses->second.HasAfter(def.order + 1, boundary_end->second, reverse_definition->second);
  }

  bool IsTargetDeadAtAssign(const VarDef& def, const MemRefPtr& target, const Stmt* stop_at = nullptr) {
    INTERNAL_CHECK(def.kind == VarDef::kAssign)
        << "Internal error: IsTargetDeadAtAssign requires an assignment definition";
    return IsTargetDeadAfterDefinition(def, target, stop_at);
  }
};

/// Applies planned retypes to the IR.
class RetypeApplier : public IRMutator {
 public:
  static StmtPtr RefreshAfterReuse(const StmtPtr& body) {
    RetypeApplier applier({});
    applier.after_reuse_ = true;
    return applier.VisitStmt(body);
  }

  explicit RetypeApplier(std::map<VarPtr, TypePtr> rewrites,
                         std::map<const IterArg*, VarPtr> initializers = {},
                         std::map<const Stmt*, std::vector<StmtPtr>> entries = {},
                         bool refresh_vec_joins = false)
      : refresh_vec_joins_(refresh_vec_joins),
        rewrites_(std::move(rewrites)),
        initializers_(std::move(initializers)),
        entries_(std::move(entries)) {}

  ExprPtr VisitExpr_(const VarPtr& op) override {
    auto it = var_substitution_.find(op);
    if (it != var_substitution_.end()) return it->second;
    return op;
  }

  StmtPtr VisitStmt_(const SimtLaunchStmtPtr& op) override {
    auto result = As<SimtLaunchStmt>(IRMutator::VisitStmt_(op));
    // The base visitor retypes launch results when an operand is reanchored.
    // Keep this mutator's active map aligned with those final definitions.
    for (size_t i = 0; i < op->results_.size(); ++i) {
      var_substitution_[op->results_[i]] = result->results_[i];
    }
    return result;
  }

  ExprPtr VisitExpr_(const IterArgPtr& op) override {
    // Check var_remap_ first.  IRMutator::VisitStmt_(ForStmtPtr) registers
    // OLD → NEW for each iter_arg whose pointer changed when we visited the
    // For's iter_args_ list, then visits the body.  Without this lookup, every
    // body reference to OLD would build its own fresh IterArg (each
    // make_shared returns a distinct pointer), leaving the For's iter_args_
    // and body referencing two different IterArg objects with the same name —
    // a malformed-IR pattern that downstream substitution passes (e.g.,
    // Simplify's Fold B) cannot rewrite consistently.
    auto remap_it = var_remap_.find(op.get());
    if (remap_it != var_remap_.end()) {
      return remap_it->second;
    }

    INTERNAL_CHECK_SPAN(op->initValue_, op->span_) << "IterArg has null initValue";
    // Always recurse into initValue_ first so prior substitutions applied to
    // the AssignStmt that defines initValue (e.g., a tile.create whose LHS
    // we retyped) propagate into the IterArg's initValue field.
    auto new_init_value = VisitExpr(op->initValue_);
    INTERNAL_CHECK_SPAN(new_init_value, op->span_) << "IterArg initValue mutated to null";

    // Look up whether the IterArg itself is being retyped (its TileType
    // changed by a planned PlanRewrite). If so, return a new IterArg with the
    // retyped TileType and the (possibly substituted) initValue.
    auto var_key = std::static_pointer_cast<const Var>(op);
    auto it = var_substitution_.find(var_key);
    if (it != var_substitution_.end()) {
      auto sub_iter_arg = std::dynamic_pointer_cast<const IterArg>(it->second);
      if (sub_iter_arg) {
        return std::make_shared<IterArg>(sub_iter_arg->name_hint_, sub_iter_arg->GetType(), new_init_value,
                                         sub_iter_arg->span_);
      }
      return it->second;
    }
    if (new_init_value.get() != op->initValue_.get()) {
      return std::make_shared<IterArg>(op->name_hint_, op->GetType(), new_init_value, op->span_);
    }
    return op;
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    auto rit = rewrites_.find(op->var_);
    if (rit != rewrites_.end()) {
      auto new_var = std::make_shared<Var>(op->var_->name_hint_, rit->second, op->var_->span_);
      var_substitution_[op->var_] = new_var;
      return IRMutator::VisitStmt_(op);
    }
    // A bare rename can itself be the then value. Follow its moved source
    // before visiting the join, just as for an aliasing view.
    if (refresh_vec_joins_) {
      auto sub = var_substitution_.find(AsVarLike(op->value_));
      if (sub != var_substitution_.end()) {
        auto tile = GetTileTypeWithMemRef(sub->second->GetType());
        if (tile && tile->GetMemorySpace() == MemorySpace::Vec) {
          auto alias = std::make_shared<Var>(op->var_->name_hint_, tile, op->var_->span_);
          var_substitution_[op->var_] = alias;
          return std::make_shared<AssignStmt>(alias, sub->second, op->span_);
        }
      }
    }
    if (auto followed = FollowRetargetedViewInput(op)) return followed;
    return IRMutator::VisitStmt_(op);
  }

  /// Re-anchor an inherit-input view (tile.transpose_view / reshape / slice /
  /// set_validshape / tensor.view, ...) onto its input's reused buffer when
  /// the input was retargeted.  The planner never retargets a view's output
  /// directly (RetargetAssign declines OutputMemoryInheritsInput ops), so when its
  /// input (e.g. a tile.load) is retargeted onto a reused buffer, the view's
  /// declared MemRef is left pointing at the now-orphaned original buffer.  Codegen
  /// then emits the view's alloc_tile at the stale address while the load writes the
  /// reused one — the consumer reads an uninitialised buffer (qwen3 b_trans
  /// regression, issue #1776; the sub-region tile.slice case has the same shape).
  /// Re-derive the view's MemRef from its (retargeted) input, mirroring InitMemRef's
  /// ShareMemRefFrom.
  ///
  /// Returns the rewritten AssignStmt, or nullptr when `op` is not an inherit-input
  /// view whose input was retargeted (caller then falls back to the default visit).
  StmtPtr FollowRetargetedViewInput(const AssignStmtPtr& op) {
    auto orig_call = As<Call>(op->value_);
    if (!orig_call || !orig_call->op_ || orig_call->args_.empty()) return nullptr;
    if (!op_predicates::IsBufferAliasingViewOp(orig_call->op_->name_)) return nullptr;
    auto in_var = AsVarLike(orig_call->args_[0]);
    if (!in_var) return nullptr;
    auto sub = var_substitution_.find(in_var);
    if (sub == var_substitution_.end()) return nullptr;  // input not retargeted
    auto out_mr_opt = GetTypeMemRef(op->var_->GetType());
    auto in_new_opt = GetTypeMemRef(sub->second->GetType());
    if (!out_mr_opt || !in_new_opt) return nullptr;
    const auto& out_mr = *out_mr_opt;
    const auto& in_new = *in_new_opt;
    // The registered alias contract also holds when only the source's offset,
    // extent or slot changed, or the output already carried a stale descriptor.
    auto additional = ComputeViewByteOffset(orig_call, sub->second->GetType());
    auto new_mr = MakeAliasingMemRef(in_new, additional, out_mr->size_, out_mr->span_);
    // OutputMemoryInheritsInput also requires the view's memory space to follow its
    // input: if the retarget moved across memory spaces, carry the new space too.
    std::optional<MemorySpace> new_memory;
    if (auto in_new_tile = GetTileTypeWithMemRef(sub->second->GetType())) {
      new_memory = in_new_tile->GetMemorySpace();
    }
    auto output_tile = As<TileType>(op->var_->GetType());
    if (SamePhysicalWindow(out_mr, new_mr) && (!output_tile || output_tile->GetMemorySpace() == new_memory)) {
      return nullptr;
    }
    auto new_type = CloneTypeWithMemRef(op->var_->GetType(), new_mr, new_memory);
    auto follow_var = std::make_shared<Var>(op->var_->name_hint_, new_type, op->var_->span_);
    var_substitution_[op->var_] = follow_var;
    auto recursed = As<AssignStmt>(IRMutator::VisitStmt_(op));
    INTERNAL_CHECK_SPAN(recursed, op->span_) << "Internal error: AssignStmt visit must yield an AssignStmt";
    return std::make_shared<AssignStmt>(follow_var, recursed->value_, recursed->span_);
  }

  StmtPtr VisitStmt_(const IfStmtPtr& op) override {
    // Pre-register substitutions for any retargeted return_var; the default
    // IRMutator IfStmt handler will then pick them up through VisitExpr_(Var).
    for (const auto& rv : op->return_vars_) {
      auto rit = rewrites_.find(rv);
      if (rit != rewrites_.end()) {
        var_substitution_[rv] = std::make_shared<Var>(rv->name_hint_, rit->second, rv->span_);
      }
    }
    auto visited = IRMutator::VisitStmt_(op);
    if (refresh_vec_joins_ && visited != op) {
      return RefreshInheritedVecResults(op, As<IfStmt>(visited));
    }
    if (!after_reuse_) return visited;
    return RefreshAccumulatorIfResults(As<IfStmt>(visited), [&](size_t i, const VarPtr& result) {
      var_substitution_[op->return_vars_[i]] = result;
    });
  }

  StmtPtr VisitLoopStmt_(const LoopStmtPtr& op) override {
    const auto* context = PassContext::Current();
    if ((context == nullptr || !context->GetEnableBufferIR()) && entries_.empty() && initializers_.empty()) {
      // An isolation application normalizes every dependent loop binding,
      // including nested loops without an entry copy of their own. Ordinary
      // legacy retypes without isolation retain their old behavior.
      // Pre-register the IterArg's TileType retype so body references to the
      // IterArg are substituted via VisitExpr_(IterArgPtr). The init value
      // recursion is handled inside VisitExpr_(IterArgPtr).
      for (const auto& ia : op->iter_args_) {
        auto var_key = std::static_pointer_cast<const Var>(ia);
        auto rit = rewrites_.find(var_key);
        if (rit != rewrites_.end()) {
          auto new_iter_arg =
              std::make_shared<IterArg>(ia->name_hint_, rit->second, ia->initValue_, ia->span_);
          var_substitution_[var_key] = new_iter_arg;
        }
      }
      for (const auto& rv : op->return_vars_) {
        auto rit = rewrites_.find(rv);
        if (rit != rewrites_.end()) {
          var_substitution_[rv] = std::make_shared<Var>(rv->name_hint_, rit->second, rv->span_);
        }
      }
      return IRMutator::VisitLoopStmt_(op);
    }
    std::vector<StmtPtr> prefix;
    if (auto entry = entries_.find(op.get()); entry != entries_.end()) {
      for (const auto& transfer : entry->second) prefix.push_back(VisitStmt(transfer));
    }
    for (size_t i = 0; i < op->iter_args_.size(); ++i) {
      const auto& argument = op->iter_args_[i];
      auto replacement = initializers_.find(argument.get());
      auto initial =
          VisitExpr(replacement == initializers_.end() ? argument->initValue_ : replacement->second);
      auto argument_type = argument->GetType();
      if (auto found = rewrites_.find(argument); found != rewrites_.end()) {
        argument_type = found->second;
      }
      auto initial_shaped = As<ShapedType>(initial->GetType());
      auto argument_shaped = As<ShapedType>(argument_type);
      if (initial_shaped && argument_shaped && initial_shaped->memref_ && argument_shaped->memref_ &&
          (!SamePhysicalWindow(*initial_shaped->memref_, *argument_shaped->memref_) ||
           initial_shaped->GetMemorySpace() != argument_shaped->GetMemorySpace())) {
        argument_type =
            CloneTypeWithMemRef(argument_type, initial_shaped->memref_, initial_shaped->GetMemorySpace());
      }
      if (argument_type != argument->GetType() || initial != argument->initValue_) {
        auto updated =
            std::make_shared<IterArg>(argument->name_hint_, argument_type, initial, argument->span_);
        var_substitution_[argument] = updated;
        var_remap_[argument.get()] = updated;
      } else {
        // Cache unchanged bindings too: body uses must not recursively expand
        // the initializer chain of every enclosing loop. The base loop visitor
        // removes these entries when leaving the scope.
        var_remap_[argument.get()] = argument;
      }
      if (i >= op->return_vars_.size()) continue;
      const auto& result = op->return_vars_[i];
      auto result_type = result->GetType();
      if (auto found = rewrites_.find(result); found != rewrites_.end()) {
        result_type = found->second;
      }
      auto result_shaped = As<ShapedType>(result_type);
      if (initial_shaped && result_shaped && initial_shaped->memref_ && result_shaped->memref_ &&
          (!SamePhysicalWindow(*initial_shaped->memref_, *result_shaped->memref_) ||
           initial_shaped->GetMemorySpace() != result_shaped->GetMemorySpace())) {
        result_type =
            CloneTypeWithMemRef(result_type, initial_shaped->memref_, initial_shaped->GetMemorySpace());
      }
      if (result_type != result->GetType()) {
        var_substitution_[result] = std::make_shared<Var>(result->name_hint_, result_type, result->span_);
      }
    }
    auto result = IRMutator::VisitLoopStmt_(op);
    if (prefix.empty()) return result;
    prefix.push_back(result);
    return std::make_shared<SeqStmts>(std::move(prefix), op->span_);
  }

 private:
  // InitMemRef gives a provisional result the then value's MemRef. If loop
  // isolation moves that value, keep the result attached to it until the
  // observation check selects the final destination. Independently bound
  // results must retain their own descriptors.
  StmtPtr RefreshInheritedVecResults(const IfStmtPtr& original, const IfStmtPtr& branch) {
    std::shared_ptr<IfStmt> updated;
    const auto& before = original->then_body_->yield_values_;
    const auto& after = branch->then_body_->yield_values_;
    for (size_t i = 0; i < original->return_vars_.size() && i < before.size(); ++i) {
      const auto& result = original->return_vars_[i];
      if (before[i] == after[i] || result != branch->return_vars_[i]) continue;
      auto tile = GetTileTypeWithMemRef(result->GetType());
      auto source = GetTileTypeWithMemRef(before[i]->GetType());
      auto moved = GetTileTypeWithMemRef(after[i]->GetType());
      if (!SameKnownTileMemorySpace(tile, source) || tile->GetMemorySpace() != MemorySpace::Vec ||
          !SameKnownTileMemorySpace(tile, moved) || GetDefinedMemRef(tile) != GetDefinedMemRef(source) ||
          SamePhysicalWindow(GetDefinedMemRef(tile), GetDefinedMemRef(moved))) {
        continue;
      }
      auto type = CloneTypeWithMemRef(tile, GetDefinedMemRef(moved));
      auto replacement = std::make_shared<Var>(result->name_hint_, type, result->span_);
      if (!updated) updated = MutableCopy(branch);
      updated->return_vars_[i] = replacement;
      var_substitution_[result] = replacement;
    }
    return updated ? updated : branch;
  }

  bool after_reuse_ = false;
  bool refresh_vec_joins_;
  std::map<VarPtr, TypePtr> rewrites_;
  std::map<VarPtr, VarPtr> var_substitution_;
  std::map<const IterArg*, VarPtr> initializers_;
  std::map<const Stmt*, std::vector<StmtPtr>> entries_;
};

}  // namespace

// Retyping also propagates a retargeted input through its aliasing views.
StmtPtr RefreshStorageTypes(const StmtPtr& body) { return RetypeApplier::RefreshAfterReuse(body); }

StmtPtr CoalesceAccumulatorIfPhis(const StmtPtr& body, bool* has_vec_join) {
  TopDownRetargeter coalescer;
  auto rewrites = coalescer.CoalesceAccumulatorIfPhis(body, has_vec_join);
  if (rewrites.empty()) return body;
  return RetypeApplier(std::move(rewrites)).VisitStmt(body);
}

static StmtPtr CoalesceConditionalOverwriteIfPhis(const FunctionPtr& func, const StmtPtr& body) {
  auto current = MutableCopy(func);
  current->body_ = body;
  auto rewrites = TopDownRetargeter().CoalesceConditionalOverwriteIfPhis(current, body);
  if (rewrites.empty()) return body;
  // Refresh inherited Vec if-results so enclosing divergent joins that repeat a
  // nested coalesced value keep their provisional window aligned for protection.
  auto rewritten = RetypeApplier(std::move(rewrites), {}, {}, /*refresh_vec_joins=*/true).VisitStmt(body);
  rewritten = NormalizeIdentityCopyBuffersBeforeYieldFixup(rewritten);
  // The alternative planners skip MemoryReuse and its allocation cleanup.
  return allocation_cleanup::RemoveUnusedAllocStatements(rewritten,
                                                         memref_collectors::CollectUsedBasePtrs(rewritten));
}

// Semantic must-alias materialization — the "Step 0" formerly at the head of
// MemoryReuse. Propagates each loop iter_arg/initValue's canonical MemRef
// down the yield/producer chain so accumulator producers (and other loop-carry
// / in-place chains) write directly into the carried buffer. This is a
// *semantics-required* aliasing (the loop accumulator must live in one buffer),
// as opposed to the opportunistic lifetime coalescing in MemoryReuse.
//
// Split into its own pass so it can run without the (skippable) lifetime-reuse
// phase: when ptoas owns lifetime reuse (memory_planner=PTOAS), this still runs
// while MemoryReuse is skipped, so codegen can emit a shared tile_buf handle for
// the must-alias buffers and ptoas PlanMemory does the reuse.
FunctionPtr TransformMaterializeSemanticAliases(const FunctionPtr& func) {
  INTERNAL_CHECK(func) << "MaterializeSemanticAliases cannot run on null function";
  BufferIRFunctionScope buffer_scope(func);

  // Orchestration bodies submit tasks and never hold TileType variables; a
  // Graph body is orchestration too, so it is skipped for the same reason.
  // Outlined VF bodies borrow their captured Tiles. NormalizeHelper converts
  // them to SSA and requires every returned Tile path to resolve to the same
  // captured storage, so they introduce no independent Tile allocation or
  // value-semantic Tile carry requiring this allocation-alias repair.
  if (IsOrchestrationLike(func->func_type_) || func->func_type_ == FunctionType::SIMT ||
      func->func_type_ == FunctionType::VF) {
    return func;
  }

  StmtPtr new_body = func->body_;
  const auto* ctx = PassContext::Current();
  if (ctx != nullptr && ctx->GetEnableBufferIR()) {
    SnapshotAssembleSources snapshots(func);
    new_body = snapshots.VisitStmt(new_body);
    new_body = InsertAllocsIntoBody(new_body, snapshots.allocations);
    // Resolve identity/view lineage before indexing old-value observations.
    // Branch storage is still provisional here: every dependent alias must
    // remain unsettled until CanonicalizeBranchStorage/YieldFixup selects it.
    new_body = NormalizeIdentityCopyBuffersBeforeYieldFixup(new_body);
    new_body = RetypeApplier({}).VisitStmt(new_body);
  }
  const auto planner = GetFunctionMemoryPlanner(func);
  const bool buffer_ir = ctx != nullptr && ctx->GetEnableBufferIR();
  const bool protect_vec_joins = !buffer_ir && planner != MemoryPlanner::PtoAS;
  {
    LoopInputIsolation isolation;
    // SIMT output seeds preserve partial updates, but yield fixup can still
    // copy them back into a loop's initializer. Isolate live old initializers
    // on the Functional path too, before choosing the carry's storage.
    isolation.Plan(new_body, func->params_,
                   /*recurrence_only=*/!buffer_ir && !simt_detail::ContainsLaunch(new_body),
                   protect_vec_joins);
    if (!isolation.initializers.empty()) {
      RetypeApplier applier(std::move(isolation.rewrites), std::move(isolation.initializers),
                            std::move(isolation.entries), protect_vec_joins);
      new_body = applier.VisitStmt(new_body);
      new_body = InsertAllocsIntoBody(new_body, isolation.allocations);
      new_body = NormalizeIdentityCopyBuffersBeforeYieldFixup(new_body);
    }
    if (buffer_ir) new_body = RetypeApplier({}).VisitStmt(new_body);
  }
  TopDownRetargeter retargeter;
  auto rewrites = retargeter.Compute(new_body);
  if (!rewrites.empty()) {
    RetypeApplier applier(std::move(rewrites));
    new_body = applier.VisitStmt(new_body);
  }

  // Peeled accumulator phis are semantic must-alias boundaries. Coalesce them
  // before lifetime analysis so nested K-loop branches enter every memory
  // planner as one allocation family. The legacy planner repeats this repair
  // after packing because packing may introduce new carry mismatches.
  bool has_vec_join = false;
  // Detect candidates from the existing accumulator analysis. Only their
  // functions need a fresh observation index after storage selection.
  new_body = CoalesceAccumulatorIfPhis(new_body, buffer_ir ? nullptr : &has_vec_join);
  // Accumulator-phi retargeting can expose bare SSA aliases or in-place outputs
  // whose types still name the pre-retarget allocation. Those are semantic
  // aliases too, so normalize them before any planner observes lifetimes or
  // emits handles. Planner-specific repetitions remain below because later
  // YieldFixup/reuse steps can create fresh mismatches.
  //
  // This is the earliest normalization on every path, so no IfStmt YieldFixup has
  // run yet under any planner: use the pre-fixup form, or an in-place producer
  // re-anchored onto a phi's not-yet-chosen buffer here survives into the planner
  // (the guarded runs below only decline to *add* such an anchor, they do not undo
  // one) and is read as the canonical branch target when the fixup finally runs.
  new_body = NormalizeIdentityCopyBuffersBeforeYieldFixup(new_body);

  // Under memory_planner=PtoAS or DsaRP the whole MemoryReuse pass is skipped.
  // DsaRP must therefore run the remaining correctness normalizations from
  // MemoryReuse Steps 4 through 4.5 in the same order. They are not optimizations: when a
  // peeled accumulator if-phi or
  // loop yields a value living in a different buffer than its iter_arg/return_var,
  // it inserts the `tile.move` that writes the result back into the carry. Without
  // it the carry is never updated and the loop silently becomes a no-op — the
  // `[N, 1]` col-vector carry of an online softmax is the shape that hits this,
  // because its branch producer runs on a `[1, N]` view in its own buffer.
  //
  // Run it here so both alternative planners reconcile carries. Under the
  // legacy PyPTO planner it stays where it is: Step 4 must run *after* reuse
  // decisions, which can themselves create fresh mismatches.
  //
  // PTOAS reconciles ForStmt carries and preserves existing same-window Mat
  // if aliases. Addr-less codegen still handles distinct branch buffers by
  // re-pointing a branch-local producer at the if-phi handle. DSA-RP instead
  // materializes both IfStmt and ForStmt fixups and repairs bare-Var identity
  // copies before lifetime analysis and placement.
  // Resolve storage choices before fixed-buffer yield repair. Functions already
  // selected for Buffer IR retain their existing storage legalization path.
  if (ctx == nullptr || !ctx->GetEnableBufferIR()) {
    auto selection_function = MutableCopy(func);
    selection_function->body_ = new_body;
    auto plan = BuildStorageSelectionPlan(selection_function);
    new_body = MaterializeStorageSelections(new_body, func->params_, std::move(plan));
  }
  // Loop-local selections and Buffer IR still have tile-valued joins here.
  // Retarget before canonicalization or yield repair introduces transfers.
  new_body = CoalesceConditionalOverwriteIfPhis(func, new_body);
  if (ctx != nullptr && ctx->GetEnableBufferIR()) {
    // The Buffer path cannot rely on codegen to repair branch producers or
    // invent copies. Establish independent phi destinations while storage can
    // still be allocated, before any of the three planners sees the program.
    std::vector<StmtPtr> allocations;
    TopDownRetargeter branch_storage;
    auto branch_rewrites = branch_storage.CanonicalizeBranchStorage(new_body, &allocations);
    if (!branch_rewrites.empty()) {
      RetypeApplier applier(std::move(branch_rewrites));
      new_body = applier.VisitStmt(new_body);
    }
    new_body = InsertAllocsIntoBody(new_body, allocations);
    new_body = RetypeApplier({}).VisitStmt(new_body);
    new_body =
        FixupYields(new_body, func->params_, /*fixup_if_stmts=*/true, /*canonical_branch_storage=*/true);
    new_body = NormalizeIdentityCopyBuffers(new_body);
    // Retargeted producers no longer use their original allocations. Removing
    // those now is also necessary for PTOAS, which skips MemoryReuse entirely.
    new_body = allocation_cleanup::RemoveUnusedAllocStatements(
        new_body, memref_collectors::CollectUsedBasePtrs(new_body));
  } else if (planner == MemoryPlanner::PtoAS) {
    // A single producer cannot be re-pointed to two independent outputs.
    // Separate conflicting siblings while leaving ordinary If copies to PTOAS.
    BranchPlan branch_plan;
    if (has_vec_join) {
      branch_plan.protected_joins =
          TopDownRetargeter().ProtectObservedVecTargets(new_body, func->params_, /*repeated_then_only=*/true);
    }
    new_body = FixupYields(new_body, func->params_, /*fixup_if_stmts=*/false,
                           /*canonical_branch_storage=*/false, &branch_plan);
  } else if (planner == MemoryPlanner::DsaRP || has_vec_join) {
    // Identity-copy normalization brackets YieldFixup on both sides; see the
    // matching step in TransformMemoryReuse for why each side is needed.
    new_body = NormalizeIdentityCopyBuffersBeforeYieldFixup(new_body);

    // Separate observed inputs before either planner computes lifetimes.
    // PYPTO defers ordinary carry and branch reconciliation until after packing.
    BranchPlan branch_plan;
    branch_plan.protect_only = planner != MemoryPlanner::DsaRP;
    if (has_vec_join) {
      branch_plan.protected_joins = TopDownRetargeter().ProtectObservedVecTargets(new_body, func->params_);
    }
    if (!branch_plan.protect_only || !branch_plan.protected_joins.empty()) {
      new_body = FixupYields(new_body, func->params_, /*fixup_if_stmts=*/true,
                             /*canonical_branch_storage=*/false, &branch_plan);
      if (!branch_plan.protect_only) new_body = NormalizeIdentityCopyBuffers(new_body);
    }
    if (!branch_plan.branch_moves.empty()) {
      // Index final storage bindings after nested fixes and alias reanchoring.
      BranchGatherStorageIndex index;
      index.Build(new_body, func->params_);
      if (!index.uses_manual_sync) {
        new_body = FoldBranchGatherMoves(branch_plan.branch_moves, index).VisitStmt(new_body);
      }
    }
  }

  if (new_body == func->body_) return func;

  return std::make_shared<const Function>(func->name_, func->params_, func->param_directions_,
                                          func->return_types_, new_body, func->span_, func->func_type_,
                                          func->level_, func->role_, func->attrs_,
                                          func->requires_runtime_binding_, func->ir_stage_);
}

}  // namespace memory_reuse
}  // namespace ir
}  // namespace pypto
