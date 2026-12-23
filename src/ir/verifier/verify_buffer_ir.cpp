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

#include <any>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/common/buffer_axis_recipes.h"
#include "pypto/backend/common/buffer_conversion_recipes.h"
#include "pypto/backend/common/buffer_elementwise_recipes.h"
#include "pypto/backend/common/buffer_indexed_recipes.h"
#include "pypto/backend/common/buffer_view_semantics.h"
#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/ir/arith/const_fold.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/buffer_ir_selection.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/type.h"
#include "pypto/ir/verifier/verifier.h"

namespace pypto {
namespace ir {

namespace {

// Representation validation is a single walk, with memoized summaries for
// shared tuple types. The three composed structural checks each add one fixed
// walk; no storage handle triggers a rescan of the function.
class BufferIRVisitor : public IRVisitor {
 public:
  BufferIRVisitor(std::vector<Diagnostic>& diagnostics, const Function& function)
      : diagnostics_(diagnostics), function_(function) {}

  [[nodiscard]] bool HasMalformedStructure() const { return malformed_structure_; }

  void VisitFunction(const FunctionPtr& function) override {
    for (const auto& type : function->return_types_) {
      CheckType(type, function->span_);
      if (ContainsBuffer(type)) {
        Error("Buffer handles cannot escape through function return types", function->span_);
      }
    }
    // Legacy SSA counts assignments without counting parameter bindings. The
    // final buffer boundary additionally preserves each incoming handle's
    // identity, including parameters containing handles inside tuples.
    for (const auto& param : function->params_) {
      if (param && ContainsBuffer(param->GetType())) buffer_parameters_.insert(param.get());
      if (param && As<BufferType>(param->GetType())) RegisterWindow(param, param.get(), 0);
    }
    VisitValues(function->params_);
    CheckAttrs(function->attrs_, "Function attribute");
    if (function->body_) VisitStmt(function->body_);
    if (!pending_.empty()) Error("Peer FIFO borrow is missing its release", function->span_);
  }

  void VisitStmt(const StmtPtr& stmt) override {
    if (auto scope = As<ScopeStmt>(stmt)) CheckAttrs(scope->attrs_, "Scope attribute");
    if (auto spmd = As<SpmdScopeStmt>(stmt)) CheckNoBufferValue(spmd->core_num_, "SPMD core count");
    // The first Buffer FIFO form closes each borrow in one straight-line body.
    // A conditional release cannot establish the lifetime on the untaken path.
    const bool boundary = !As<AssignStmt>(stmt) && !As<EvalStmt>(stmt) && !As<SeqStmts>(stmt);
    if (boundary && !pending_.empty()) {
      Error("Peer FIFO borrow crosses a control-flow boundary", stmt->span_);
    }
    const size_t saved = ring_ids_.size();
    IRVisitor::VisitStmt(stmt);
    if (boundary) ForgetLocalRings(saved);
    if (boundary && !pending_.empty()) Error("Peer FIFO borrow escapes a control-flow body", stmt->span_);
  }

  void VisitExpr(const ExprPtr& expr) override {
    if (!expr) return;
    CheckType(expr->GetType(), expr->span_);
    if (const auto var = AsVarLike(expr)) {
      const auto window = windows_.find(var.get());
      if (window != windows_.end() && released_.count(window->second.borrow)) {
        Error("Peer FIFO borrow is used after release", expr->span_);
      }
    }
    if (const auto tuple = As<MakeTuple>(expr)) {
      for (const auto& field : tuple->elements_) {
        const auto var = AsVarLike(field);
        const auto window = windows_.find(var.get());
        if (reserves_.count(var.get()) || (window != windows_.end() && window->second.borrow)) {
          Error("Peer FIFO storage cannot escape through a tuple", tuple->span_);
        }
      }
    }
    if (!attribute_context_.empty()) CheckNoBufferValue(expr, attribute_context_);
    if (ContainsBuffer(expr->GetType()) && !AsVarLike(expr) && !As<Call>(expr) &&
        !As<TupleGetItemExpr>(expr)) {
      Error("Buffer handles must be parameters or direct results of registered buffer operations",
            expr->span_);
    }
    IRVisitor::VisitExpr(expr);
  }

 protected:
  // CheckType visits all expression-valued metadata once per shared type,
  // including distributed tensor views. Avoid repeating the base shape walk.
  void VisitVarLike_(const VarPtr&) override {}

  void VisitExpr_(const WindowBufferPtr& op) override { CheckWindowBuffer(op); }

  // CheckAttrs already visits every scope attribute, including scope kinds
  // whose default visitor omits attrs. Do not traverse those references twice.
  [[nodiscard]] bool ShouldVisitScopeAttr(const std::string&) const override { return false; }

  void VisitStmt_(const AssignStmtPtr& op) override {
    if (!op->var_ || !op->value_) {
      Error("AssignStmt requires a variable and a value", op->span_);
      malformed_structure_ = true;
      if (op->value_) VisitExpr(op->value_);
      return;
    }
    if (buffer_parameters_.count(op->var_.get())) {
      Error("Incoming buffer parameter '" + op->var_->name_hint_ + "' cannot be redefined", op->span_);
    }
    if (ContainsBuffer(op->var_->GetType()) && !As<Call>(op->value_) && !As<TupleGetItemExpr>(op->value_)) {
      Error(
          "A buffer definition requires an explicit allocation, alias, or borrow operation; "
          "assigning an existing handle creates an implicit alias",
          op->span_);
    }
    statement_call_ = As<Call>(op->value_).get();
    statement_assigns_result_ = true;
    IRVisitor::VisitStmt_(op);
    statement_call_ = nullptr;
    if (auto call = As<Call>(op->value_);
        (IsOp(call, "buffer.alloc") || IsOp(call, "buffer.alloc_multi")) && valid_calls_.count(call.get())) {
      allocations_[op->var_.get()] = Allocation{
          call->args_.size() == 1, call->args_.size() == 2 ? ConstantAddress(call->args_[1]) : nullptr};
      if (As<BufferType>(op->var_->GetType())) RegisterWindow(op->var_, op->var_.get(), 0);
    } else if (IsOp(call, "buffer.slot") && valid_calls_.count(call.get())) {
      const auto group = AsVarLike(call->args_[0]);
      const auto multi = As<MultiBufferType>(call->args_[0]->GetType());
      const auto bytes = PhysicalBytes(multi->element_type_);
      if (!structural_equal(op->var_->GetType(), multi->element_type_)) {
        Error("Buffer slot destination must retain its element descriptor", op->span_);
      } else if (!group || !allocations_.count(group.get()) || !bytes) {
        Error("Buffer slot requires proven multi-buffer allocation provenance", call->span_);
      } else {
        const auto index = As<ConstInt>(call->args_[1]);
        RegisterWindow(op->var_, group.get(), index ? static_cast<uint64_t>(index->value_) * *bytes : 0);
        if (!index) {
          auto& window = windows_.at(op->var_.get());
          window.known_offset = false;
          window.bytes = *bytes * static_cast<uint64_t>(multi->slot_count_);
        }
      }
    } else if (IsOp(call, "buffer.peer_reserve") && valid_calls_.count(call.get())) {
      if (!structural_equal(op->var_->GetType(), call->GetType())) {
        Error("Peer FIFO reserve destination must retain its byte descriptor", op->span_);
        return;
      }
      reserves_.insert(op->var_.get());
      const int base = call->GetKwarg<int>("base", -1);
      allocations_[op->var_.get()] = Allocation{
          base < 0, base < 0 ? nullptr : std::make_shared<ConstInt>(base, DataType::INDEX, op->span_)};
    } else if (IsOp(call, "buffer.peer_reserve_addr") && valid_calls_.count(call.get())) {
      if (structural_equal(op->var_->GetType(), call->GetType())) {
        reserve_addresses_[op->var_.get()] = AsVarLike(call->args_[0]).get();
      } else {
        Error("Peer FIFO reserve address destination must retain its scalar type", op->span_);
      }
    } else if (IsOp(call, "buffer.peer_pop") && valid_calls_.count(call.get())) {
      RegisterPeerPop(op, call);
    } else if (call && valid_calls_.count(call.get()) &&
               (IsOp(call, "buffer.subview") || IsOp(call, "buffer.reshape"))) {
      const auto source = AsVarLike(call->args_[0]);
      const auto window = windows_.find(source.get());
      view_handles_.insert(op->var_.get());
      if (window == windows_.end()) {
        Error("Buffer view requires proven source-window provenance", call->span_);
      } else if (IsOp(call, "buffer.subview")) {
        RegisterSubviewWindow(op->var_, call, window->second);
      } else {
        RegisterWindow(op->var_, window->second.root, window->second.offset, &window->second);
      }
    }
    if (As<ScalarType>(op->var_->GetType())) {
      constants_[op->var_.get()] = ConstantAddress(op->value_);
      const auto source = reserve_addresses_.find(AsVarLike(op->value_).get());
      if (source != reserve_addresses_.end() &&
          structural_equal(op->var_->GetType(), op->value_->GetType())) {
        reserve_addresses_[op->var_.get()] = source->second;
      }
    }
  }

  void VisitStmt_(const EvalStmtPtr& op) override {
    statement_call_ = As<Call>(op->expr_).get();
    statement_assigns_result_ = false;
    IRVisitor::VisitStmt_(op);
    statement_call_ = nullptr;
    const auto call = As<Call>(op->expr_);
    if (IsOp(call, "system.aiv_initialize_pipe") || IsOp(call, "system.aic_initialize_pipe")) {
      try {
        BindReceiveRing(call);
      } catch (const pypto::Error& error) {
        Error("Invalid peer FIFO initializer: " + std::string(error.what()), call->span_);
      }
    } else if (IsOp(call, "buffer.peer_free") && valid_calls_.count(call.get())) {
      const auto it = pending_.find(call->GetKwarg<int>("id", 0));
      const auto borrow = AsVarLike(call->args_[0]);
      if (it == pending_.end() || it->second.front() != borrow.get()) {
        Error("Peer FIFO release requires the oldest outstanding pop result on this pipe", op->span_);
      } else {
        released_.insert(borrow.get());
        it->second.pop_front();
        if (it->second.empty()) {
          const auto* reserve = windows_.at(borrow.get()).root;
          auto& storage = active_storage_.at(As<BufferType>(reserve->GetType())->memory_space_);
          storage.Release(reserve, allocations_.at(reserve).address);
          pending_.erase(it);
        }
      }
    }
  }

  void VisitExpr_(const CallPtr& op) override {
    if (!op->op_) {
      Error("Call has no callee", op->span_);
      malformed_structure_ = true;
      VisitCallOperands(op);
      return;
    }
    const auto& name = op->op_->name_;
    auto& registry = OpRegistry::GetInstance();
    const bool registered = !As<GlobalVar>(op->op_) && registry.IsRegistered(name);
    const bool buffer_stage = registered && registry.GetEntry(name).GetIRStage() == OpIRStage::Buffer;
    // These are family checks, including unregistered/deserialized tile ops.
    if (name.rfind("tile.", 0) == 0 || name.rfind("pld.tile.", 0) == 0) {
      Error("Logical tile operation '" + name + "' remains in buffer IR", op->span_);
    } else if (buffer_stage) {
      const bool produces_result = registry.GetEntry(name).GetOutputArity() != 0;
      if (statement_call_ != op.get() || statement_assigns_result_ != produces_result) {
        Error(
            "Buffer operations with SSA results require a direct AssignStmt; "
            "zero-result buffer operations require a direct EvalStmt",
            op->span_);
      }
      try {
        // Validate the original result and operands, not a newly deduced Call:
        // recreating it would hide malformed result types from the verifier.
        registry.ValidateBufferCall(op);
        valid_calls_.insert(op.get());
        for (size_t i = 0; i < op->args_.size(); ++i) {
          const bool needs_reserve =
              i == 0 && (IsOp(op, "buffer.peer_pop") || IsOp(op, "buffer.peer_reserve_addr"));
          if (needs_reserve != (reserves_.count(AsVarLike(op->args_[i]).get()) != 0)) {
            Error("Peer FIFO reserve may only supply an initializer address or a receive borrow", op->span_);
          }
        }
        if (const auto* recipe = backend::FindBufferElementwiseRecipe(name)) CheckRecipeWindows(op, *recipe);
        if (const auto* indexed = backend::FindBufferIndexedRecipe(name)) {
          // Flattened indexing requires dense physical rows. A subview may
          // inherit a wider parent pitch despite its own dense descriptor.
          for (const auto& arg : op->args_) {
            const auto window = windows_.find(AsVarLike(arg).get());
            const auto type = As<BufferType>(arg->GetType());
            if (!type) continue;  // Compare gather has one non-memory scalar operand.
            const auto pitch = static_cast<uint64_t>(type->shape_[1]) * (type->dtype_.GetBit() / 8);
            if (window == windows_.end() || window->second.row_pitch != pitch) {
              Error("Indexed Buffer operations require dense physical row pitch", op->span_);
            }
          }
          if (indexed->compare) {
            const auto mask = windows_.find(AsVarLike(op->args_[2]).get());
            const auto backing = windows_.find(AsVarLike(op->args_[3]).get());
            if (mask == windows_.end() || backing == windows_.end() || !mask->second.known_offset ||
                !backing->second.known_offset || mask->second.root != backing->second.root ||
                mask->second.offset != backing->second.offset) {
              Error("Compare gather mask must start at its explicit workspace backing", op->span_);
            }
          }
          for (const auto& [first, second] : backend::BufferIndexedDisjointPairs(*indexed)) {
            CheckWindowPair(op, op->args_[first], op->args_[second], false);
          }
        }
        if (const auto* conversion = backend::FindBufferConversionRecipe(name)) {
          for (const auto& pair : backend::BufferConversionAliasPairs(*conversion)) {
            CheckWindowPair(op, op->args_[pair.first], op->args_[pair.second], pair.exact_allowed);
          }
        }
        if (const auto* axis_recipe = backend::FindBufferAxisRecipe(name)) {
          // Reduction destinations are disjoint from their inputs. Broadcasts
          // may reuse their matrix exactly, never their repeated vector.
          if (axis_recipe->axis == 0) {
            // A subview descriptor can hide its parent's wider row pitch.
            // Native column recipes here consume dense allocation geometry.
            CheckDensePhysicalPitch(op);
          }
          const auto& destination = op->args_[axis_recipe->InputCount()];
          CheckWindowPair(op, op->args_[0], destination, !axis_recipe->reduction);
          if (axis_recipe->InputCount() == 2) CheckWindowPair(op, op->args_[1], destination, false);
          if (axis_recipe->HasScratch()) CheckWindowPair(op, op->args_[0], op->args_[1], false);
        }
        if (IsOp(op, "buffer.transpose")) {
          // Equal shapes do not prove equal pitch: reject strided windows as
          // well as every overlapping pair, including scratch versus source.
          CheckDensePhysicalPitch(op);
          CheckWindowPair(op, op->args_[0], op->args_[1], false);
          CheckWindowPair(op, op->args_[0], op->args_[2], false);
          CheckWindowPair(op, op->args_[1], op->args_[2], false);
        }
        if (IsOp(op, "buffer.copy") && (view_handles_.count(AsVarLike(op->args_[0]).get()) ||
                                        view_handles_.count(AsVarLike(op->args_[1]).get()))) {
          CheckWindowPair(op, op->args_[0], op->args_[1], true);
        }
        if (IsOp(op, "buffer.extract")) CheckWindowPair(op, op->args_[0], op->args_[3], false);
        if (IsOp(op, "buffer.set_validshape") && view_handles_.count(AsVarLike(op->args_[0]).get())) {
          Error("buffer.set_validshape cannot mutate static view metadata", op->span_);
        }
      } catch (const pypto::Error& error) {
        Error("Invalid buffer call '" + name + "': " + error.what(), op->span_);
      }
    } else {
      if (name.rfind("buffer.", 0) == 0) {
        Error("Operation '" + name + "' has no registered buffer-stage contract", op->span_);
      }
      if (ContainsBuffer(op->GetType())) {
        Error("Non-buffer operation '" + name + "' cannot produce a buffer handle", op->span_);
      }
      CheckNoBufferValues(op->args_, "Non-buffer operation '" + name + "' arguments");
    }
    VisitCallOperands(op);
  }

  void VisitExpr_(const SubmitPtr& op) override {
    // Submit launches a runtime task; it is never an internal buffer operation.
    if (ContainsBuffer(op->GetType())) {
      Error("Submit cannot produce a buffer handle", op->span_);
    }
    CheckNoBufferValues(op->args_, "Submit arguments");
    CheckNoBufferValues(op->deps_, "Submit dependencies");
    CheckNoBufferValues(op->resource_deps_, "Submit resource dependencies");
    if (op->core_num_) CheckNoBufferValue(*op->core_num_, "Submit core count");
    if (op->predicate_) CheckNoBufferValue(*op->predicate_, "Submit predicate");
    VisitValues(op->args_);
    VisitValues(op->deps_);
    VisitValues(op->resource_deps_);
    if (op->core_num_) VisitExpr(*op->core_num_);
    if (op->predicate_) VisitExpr(*op->predicate_);
    CheckAttrs(op->attrs_, "Submit attribute");
    CheckAttrs(op->kwargs_, "Submit keyword");
  }

  void VisitBinaryExpr_(const BinaryExprPtr& op) override {
    CheckNoBufferValue(op->left_, "Scalar expression operand");
    CheckNoBufferValue(op->right_, "Scalar expression operand");
    IRVisitor::VisitBinaryExpr_(op);
  }

  void VisitUnaryExpr_(const UnaryExprPtr& op) override {
    CheckNoBufferValue(op->operand_, "Scalar expression operand");
    IRVisitor::VisitUnaryExpr_(op);
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    CheckNoBufferValues(op->return_vars_, "If return_vars");
    CheckNoBufferValue(op->condition_, "If condition");
    VisitExpr(op->condition_);
    const size_t saved = ring_ids_.size();
    VisitControlFlowBody(op->then_body_);
    ForgetLocalRings(saved);
    if (!pending_.empty()) Error("Peer FIFO borrow escapes the then body", op->span_);
    VisitControlFlowBody(op->else_body_);
    VisitValues(op->return_vars_);
  }

  void VisitLoopStmt_(const LoopStmtPtr& op) override {
    auto for_stmt = As<ForStmt>(op);
    CheckNoBufferValues(op->iter_args_, for_stmt ? "For iter_args" : "While iter_args");
    CheckNoBufferValues(op->return_vars_, for_stmt ? "For return_vars" : "While return_vars");
    if (for_stmt) {
      CheckNoBufferValue(for_stmt->loop_var_, "For loop variable");
      CheckNoBufferValue(for_stmt->start_, "For start");
      CheckNoBufferValue(for_stmt->stop_, "For stop");
      CheckNoBufferValue(for_stmt->step_, "For step");
      CheckAttrs(for_stmt->attrs_, "For attribute");
    } else if (auto while_stmt = As<WhileStmt>(op)) {
      CheckNoBufferValue(while_stmt->condition_, "While condition");
    }
    IRVisitor::VisitLoopStmt_(op);
  }

  void VisitControlFlowBody(const ControlFlowBodyPtr& op) override {
    VisitStmt(op->stmts_);
    if (op->yield_values_.empty()) return;
    CheckNoBufferValues(op->yield_values_, "Yield values");
    for (const auto& value : op->yield_values_) VisitExpr(value);
  }

  void VisitStmt_(const ReturnStmtPtr& op) override {
    CheckNoBufferValues(op->value_, "Function return values");
    IRVisitor::VisitStmt_(op);
  }

 private:
  struct Allocation {
    bool symbolic;
    ConstIntPtr address;  // Null with !symbolic means placement is unproven.
  };

  // Follow scalar SSA definitions once, without expanding IterArg initializers.
  // Existing checked arithmetic folds Add/Sub/Mul; a result outside the actual
  // integer width is deliberately unproven rather than treated as an address.
  ConstIntPtr ConstantAddress(const ExprPtr& expr) {
    if (!expr) return nullptr;
    if (auto cached = constants_.find(expr.get()); cached != constants_.end()) {
      return cached->second;
    }
    constants_[expr.get()] = nullptr;
    const auto scalar = As<ScalarType>(expr->GetType());
    if (!scalar) return nullptr;
    const auto dtype = scalar->dtype_;
    if (dtype != DataType::INDEX && !dtype.IsInt()) return nullptr;
    auto result = As<ConstInt>(expr);
    if (auto binary = As<BinaryExpr>(expr); binary && (As<Add>(expr) || As<Sub>(expr) || As<Mul>(expr))) {
      auto lhs = ConstantAddress(binary->left_);
      auto rhs = ConstantAddress(binary->right_);
      if (lhs && rhs) result = As<ConstInt>(arith::TryConstFoldBinary(expr->GetKind(), lhs, rhs));
    } else if (auto cast = As<Cast>(expr)) {
      result = ConstantAddress(cast->operand_);
    }
    if (result) {
      const auto bits = dtype.GetBit();
      if (bits == 0 || (dtype.IsUnsignedInt() && result->value_ < 0) ||
          (bits < 64 && (result->value_ < (dtype.IsUnsignedInt() ? 0 : -(int64_t{1} << (bits - 1))) ||
                         result->value_ > ((int64_t{1} << (bits - (dtype.IsUnsignedInt() ? 0 : 1))) - 1)))) {
        result = nullptr;
      }
    }
    constants_[expr.get()] = result;
    return result;
  }

  void ForgetLocalRings(size_t saved) {
    while (ring_ids_.size() > saved) {
      receive_rings_.erase(ring_ids_.back());
      ring_ids_.pop_back();
    }
  }

  void BindReceiveRing(const CallPtr& call) {
    const bool vector = IsOp(call, "system.aiv_initialize_pipe");
    if ((vector && function_.func_type_ == FunctionType::AIC) ||
        (!vector && function_.func_type_ == FunctionType::AIV)) {
      Error("Peer FIFO initializer does not match the enclosing core side", call->span_);
      return;
    }
    if (receive_rings_.count(call->GetKwarg<int>("id", 0))) {
      Error("Peer FIFO pipe already has a dominating receive initializer", call->span_);
      return;
    }
    const auto ring = cross_core_pipe::GetReceiveRing(call);
    if (!ring) {
      for (const auto& operand : call->args_) {
        if (reserve_addresses_.count(AsVarLike(operand).get())) {
          Error("Peer FIFO reserve address requires a valid receive initializer", call->span_);
          break;
        }
      }
      return;
    }
    // A valid receive ring always has two operands. The opposite endpoint
    // may supply an imported address, but never a local reserve.
    if (reserve_addresses_.count(AsVarLike(call->args_[vector ? 1 : 0]).get())) {
      Error("Peer FIFO local reserve address cannot be used in the peer operand", call->span_);
      return;
    }
    const auto addr = reserve_addresses_.find(ring->address);
    if (addr == reserve_addresses_.end() || !reserves_.count(addr->second)) return;
    const auto type = As<BufferType>(addr->second->GetType());
    const auto space = vector ? MemorySpace::Vec : MemorySpace::Mat;
    if (type->memory_space_ != space || ring->StorageBytes() > type->shape_[0]) {
      Error("Peer FIFO initializer needs enough local reserve storage in its consumer memory space",
            call->span_);
      return;
    }
    receive_rings_.emplace(ring->pipe_id, *ring);
    ring_ids_.push_back(ring->pipe_id);
  }

  // Per memory space, distinct addressless roots are fresh, and placed
  // roots need disjoint intervals. Mixed placement does not prove disjointness.
  struct ActiveRingStorage {
    std::unordered_set<const Var*> unplaced;
    std::map<int64_t, int64_t> placed;

    bool Acquire(const Var* reserve, const ConstIntPtr& base, int64_t bytes) {
      if (!base) return placed.empty() && unplaced.insert(reserve).second;
      if (!unplaced.empty()) return false;
      const int64_t start = base->value_;
      const int64_t end = start + bytes;
      auto next = placed.lower_bound(start);
      if (next != placed.end() && next->first < end) return false;
      if (next != placed.begin() && std::prev(next)->second > start) return false;
      placed.emplace_hint(next, start, end);
      return true;
    }

    void Release(const Var* reserve, const ConstIntPtr& base) {
      if (base) {
        placed.erase(base->value_);
      } else {
        unplaced.erase(reserve);
      }
    }
  };

  void RegisterPeerPop(const AssignStmtPtr& assign, const CallPtr& call) {
    const auto reserve = AsVarLike(call->args_[0]);
    if (!reserves_.count(reserve.get()) || !structural_equal(assign->var_->GetType(), call->GetType())) {
      Error("Peer FIFO pop requires its declared reserve and original result descriptor", assign->span_);
      return;
    }
    const int id = call->GetKwarg<int>("id", 0);
    const auto it = receive_rings_.find(id);
    if (it == receive_rings_.end() || reserve_addresses_.at(it->second.address) != reserve.get()) {
      Error("Peer FIFO pop must use the reserve bound by its dominating receive initializer", assign->span_);
      return;
    }
    const auto& ring = it->second;
    const auto bytes = PhysicalBytes(As<BufferType>(call->GetType()));
    if (!bytes || *bytes > static_cast<uint64_t>(ring.slot_bytes)) {
      Error("Peer FIFO payload exceeds the initialized slot size", assign->span_);
      return;
    }
    const auto outstanding = pending_.find(id);
    if (outstanding != pending_.end() &&
        outstanding->second.size() >= static_cast<size_t>(ring.local_slots)) {
      Error("Peer FIFO pop would overwrite an outstanding borrow", assign->span_);
      return;
    }
    auto& storage = active_storage_[As<BufferType>(reserve->GetType())->memory_space_];
    if (outstanding == pending_.end() &&
        !storage.Acquire(reserve.get(), allocations_.at(reserve.get()).address, ring.StorageBytes())) {
      Error("Peer FIFO pop overlaps another pipe's outstanding borrow", assign->span_);
      return;
    }
    RegisterWindow(assign->var_, reserve.get(), 0);
    auto& window = windows_.at(assign->var_.get());
    window.known_offset = false;
    window.bytes = static_cast<uint64_t>(ring.StorageBytes());
    window.borrow = assign->var_.get();
    pending_[id].push_back(assign->var_.get());
  }

  struct Window {
    const Var* root;
    uint64_t offset;
    uint64_t bytes;
    uint64_t row_pitch;
    bool known_offset;
    const Var* borrow = nullptr;
  };

  std::optional<uint64_t> PhysicalBytes(const BufferTypePtr& type) {
    const auto [entry, inserted] = byte_sizes_.try_emplace(type.get(), std::nullopt);
    if (inserted) entry->second = backend::PhysicalBufferBytes(type);
    return entry->second;
  }

  // A static window spans from its first element to the end of its last row
  // at the source's pitch. A runtime offset is only known to stay within the
  // source window, which is therefore its conservative range.
  void RegisterSubviewWindow(const VarPtr& variable, const CallPtr& call, const Window& source_window) {
    const auto source = As<BufferType>(call->args_[0]->GetType());
    const auto view = As<BufferType>(variable->GetType());
    const auto offsets = As<MakeTuple>(call->args_[1]);
    const auto row = As<ConstInt>(offsets->elements_[0]);
    const auto col = As<ConstInt>(offsets->elements_[1]);
    if (!row || !col || !source_window.known_offset) {
      windows_[variable.get()] = source_window;
      windows_[variable.get()].known_offset = false;
      return;
    }
    const uint64_t element = source->dtype_.GetBit() / 8;
    const uint64_t pitch = source_window.row_pitch;
    windows_[variable.get()] = Window{
        source_window.root,
        source_window.offset + static_cast<uint64_t>(row->value_) * pitch +
            static_cast<uint64_t>(col->value_) * element,
        static_cast<uint64_t>(view->shape_[0] - 1) * pitch + static_cast<uint64_t>(view->shape_[1]) * element,
        pitch,
        true,
        source_window.borrow};
  }

  void RegisterWindow(const VarPtr& variable, const Var* root, uint64_t offset,
                      const Window* source_window = nullptr) {
    const auto type = As<BufferType>(variable->GetType());
    if (const auto bytes = PhysicalBytes(type)) {
      const auto pitch = type->shape_.size() == 2
                             ? static_cast<uint64_t>(type->shape_[1]) * (type->dtype_.GetBit() / 8)
                             : *bytes;
      // Reshape establishes a new layout, but cannot recover the origin of a
      // runtime-offset view. Keep its conservative bounds through relabels.
      const bool known_offset = !source_window || source_window->known_offset;
      const auto extent = known_offset ? *bytes : source_window->bytes;
      windows_[variable.get()] =
          Window{root, offset, extent, pitch, known_offset, source_window ? source_window->borrow : nullptr};
    }
  }

  void CheckDensePhysicalPitch(const CallPtr& call) {
    for (const auto& arg : call->args_) {
      const auto window = windows_.find(AsVarLike(arg).get());
      const auto type = As<BufferType>(arg->GetType());
      const auto pitch = static_cast<uint64_t>(type->shape_[1]) * type->dtype_.GetByte();
      if (window == windows_.end() || window->second.row_pitch != pitch) {
        Error(call->op_->name_ + " requires dense physical row pitch", call->span_);
      }
    }
  }

  // This pairwise proof accepts different extents. Same-root views use relative
  // windows; separately placed roots require effective addresses, not distinct
  // SSA pointers. Later instruction recipes can reuse this storage proof.
  void CheckWindowPair(const CallPtr& call, const ExprPtr& source_expr, const ExprPtr& destination_expr,
                       bool exact_allowed) {
    const auto source = AsVarLike(source_expr);
    const auto destination = AsVarLike(destination_expr);
    if (source && source == destination && exact_allowed) return;
    // Placed addresses are per memory space: distinct spaces never overlap.
    const auto source_type = source ? As<BufferType>(source->GetType()) : nullptr;
    const auto destination_type = destination ? As<BufferType>(destination->GetType()) : nullptr;
    if (source_type && destination_type && source_type->memory_space_ != destination_type->memory_space_) {
      return;
    }
    const auto src = windows_.find(source.get());
    const auto dst = windows_.find(destination.get());
    const std::string name = call->op_->name_;
    if (src == windows_.end() || dst == windows_.end()) {
      Error(name + " requires proven allocation provenance for distinct operands", call->span_);
      return;
    }
    // Capacity and FIFO release order keep distinct live pops on one reserve in different slots.
    if (src->second.root == dst->second.root && src->second.borrow && dst->second.borrow &&
        src->second.borrow != dst->second.borrow && !released_.count(src->second.borrow) &&
        !released_.count(dst->second.borrow)) {
      return;
    }
    __int128 source_start = src->second.offset;
    __int128 destination_start = dst->second.offset;
    if (src->second.root != dst->second.root) {
      const auto src_root = allocations_.find(src->second.root);
      const auto dst_root = allocations_.find(dst->second.root);
      if (src_root == allocations_.end() || dst_root == allocations_.end()) {
        Error(name + " requires proven allocation provenance for distinct operands", call->span_);
        return;
      }
      if (src_root->second.symbolic && dst_root->second.symbolic) return;
      const auto& src_address = src_root->second.address;
      const auto& dst_address = dst_root->second.address;
      if (!src_address || !dst_address) {
        Error(name + " requires provably disjoint constant addresses or addressless allocations",
              call->span_);
        return;
      }
      if (src_address->value_ < 0 || dst_address->value_ < 0) {
        Error(name + " requires nonnegative placed addresses", call->span_);
        return;
      }
      source_start += src_address->value_;
      destination_start += dst_address->value_;
    }
    if (src->second.known_offset && dst->second.known_offset && source_start == destination_start &&
        src->second.bytes == dst->second.bytes && src->second.row_pitch == dst->second.row_pitch &&
        exact_allowed) {
      return;
    }
    if (source_start + src->second.bytes > destination_start &&
        destination_start + dst->second.bytes > source_start) {
      Error(name + (exact_allowed ? " rejects partially overlapping placed source and destination ranges"
                                  : " requires disjoint placed source and destination ranges"),
            call->span_);
    }
  }

  void CheckRecipeWindows(const CallPtr& call, const backend::BufferElementwiseRecipe& recipe) {
    const bool exact_allowed =
        recipe.destination_alias == backend::BufferDestinationAliasPolicy::ExactOrDisjoint;
    for (size_t i = 0; i < recipe.inputs.size(); ++i) {
      if (recipe.inputs[i].kind == backend::BufferElementwiseOperandKind::Buffer) {
        CheckWindowPair(call, call->args_[i], call->args_.back(), exact_allowed);
      }
    }
  }

  enum TypeFlags : uint8_t { kNone = 0, kTile = 1, kRawStorage = 2, kBuffer = 4 };

  template <typename T>
  void VisitValues(const std::vector<T>& values) {
    for (const auto& value : values) VisitExpr(value);
  }

  void VisitCallOperands(const CallPtr& op) {
    VisitValues(op->args_);
    CheckAttrs(op->attrs_, "Call attribute");
    CheckAttrs(op->kwargs_, "Call keyword");
  }

  // Storage references in attributes have no ordinary-operand effect contract.
  // Keep the context across nested expressions, not just their result type, so
  // a scalar wrapper cannot hide a buffer dependency. Each attr edge is walked
  // once, even when an attribute expression contains another Call with attrs.
  void CheckAttrs(const std::vector<std::pair<std::string, std::any>>& attrs, const std::string& owner) {
    for (const auto& [key, value] : attrs) {
      auto previous_context = std::exchange(attribute_context_, owner + " '" + key + "'");
      ForEachAttrExpr(value, [this](const ExprPtr& expr) { VisitExpr(expr); });
      attribute_context_ = std::move(previous_context);
    }
  }

  uint8_t SummarizeType(const TypePtr& type) {
    if (!type) return kNone;
    auto found = type_flags_.find(type.get());
    if (found != type_flags_.end()) return found->second;
    uint8_t flags = kNone;
    if (As<TileType>(type)) {
      flags = kTile;
    } else if (As<MemRefType>(type) || As<PtrType>(type)) {
      flags = kRawStorage;
    } else if (As<BufferType>(type) || As<MultiBufferType>(type)) {
      flags = kBuffer;
    } else if (auto tuple = As<TupleType>(type)) {
      for (const auto& element : tuple->types_) flags |= SummarizeType(element);
    }
    // TensorType's GM MemRef is an allocation detail, not a device buffer SSA
    // operand. Deliberately do not descend into its storage metadata.
    type_flags_.emplace(type.get(), flags);
    return flags;
  }

  bool ContainsBuffer(const TypePtr& type) { return (SummarizeType(type) & kBuffer) != 0; }

  // Exempt only the allocation's own Ptr carrier. Child expressions still
  // undergo representation checks and cannot hide buffer references.
  void VisitStorageBase(const ExprPtr& base) {
    if (base && As<PtrType>(base->GetType())) {
      IRVisitor::VisitExpr(base);
    } else {
      VisitExpr(base);
    }
  }

  void CheckWindowBuffer(const WindowBufferPtr& window) {
    if (!window || !checked_window_buffers_.insert(window.get()).second) return;
    // The base visitor treats windows as leaves. Check shared back-references
    // once, whether reached through tensor metadata or as ordinary expressions.
    auto previous_context = std::exchange(attribute_context_, "WindowBuffer metadata");
    VisitStorageBase(window->base_);
    VisitExpr(window->size_);
    attribute_context_ = std::move(previous_context);
  }

  void CheckTypeMetadata(const TypePtr& type) {
    if (!type || !checked_metadata_types_.insert(type.get()).second) return;
    // Traverse tuple elements through this memoized entry point: a shared
    // nested tuple must not repeatedly expand all of its metadata fields.
    if (auto tuple = As<TupleType>(type)) {
      for (const auto& element : tuple->types_) CheckTypeMetadata(element);
      return;
    }
    auto previous_context = std::exchange(attribute_context_, "Type metadata");
    // The utility visits shape/view and MemRef slot expressions, not the GM
    // MemRef carrier itself. Scalar metadata remains legal; handles must be
    // ordinary buffer operands, never implicit type-dynamic definitions.
    var_collectors::VisitTypeExprFields(*this, type);
    if (auto tensor = AsTensorTypeLike(type); tensor && tensor->memref_ && *tensor->memref_) {
      const auto& memref = *tensor->memref_;
      if (checked_gm_memrefs_.insert(memref.get()).second) {
        VisitStorageBase(memref->base_);
        VisitExpr(memref->byte_offset_);
      }
    }
    if (auto tensor = As<DistributedTensorType>(type);
        tensor && tensor->window_buffer_ && *tensor->window_buffer_) {
      CheckWindowBuffer(*tensor->window_buffer_);
    }
    attribute_context_ = std::move(previous_context);
  }

  void CheckType(const TypePtr& type, const Span& span) {
    const auto flags = SummarizeType(type);
    if ((flags & kTile) != 0) Error("Logical TileType remains in buffer IR", span);
    if ((flags & kRawStorage) != 0) {
      Error("Standalone MemRef/Ptr values are not allowed in buffer IR", span);
    }
    CheckTypeMetadata(type);
  }

  void CheckNoBufferValue(const ExprPtr& expr, const std::string& context) {
    if (expr && ContainsBuffer(expr->GetType())) {
      Error(context + " cannot carry buffer handles; use explicit buffer operands and writes", expr->span_);
    }
  }

  template <typename T>
  void CheckNoBufferValues(const std::vector<T>& values, const std::string& context) {
    for (const auto& value : values) CheckNoBufferValue(value, context);
  }

  void Error(const std::string& message, const Span& span) {
    diagnostics_.emplace_back(DiagnosticSeverity::Error, "BufferIR", /*error_code=*/1,
                              message + " in function '" + function_.name_ + "'", span);
  }

  std::vector<Diagnostic>& diagnostics_;
  const Function& function_;
  std::unordered_map<const Type*, uint8_t> type_flags_;
  std::unordered_set<const Type*> checked_metadata_types_;
  std::unordered_set<const MemRef*> checked_gm_memrefs_;
  std::unordered_set<const WindowBuffer*> checked_window_buffers_;
  std::unordered_set<const Var*> buffer_parameters_;
  std::unordered_map<const Var*, Allocation> allocations_;
  std::unordered_map<const Var*, Window> windows_;
  std::unordered_set<const Var*> view_handles_;
  std::unordered_set<const Var*> reserves_;
  std::unordered_map<const Var*, const Var*> reserve_addresses_;
  std::unordered_map<int, cross_core_pipe::ReceiveRing> receive_rings_;
  std::vector<int> ring_ids_;
  std::map<MemorySpace, ActiveRingStorage> active_storage_;
  std::unordered_set<const Var*> released_;
  std::unordered_map<int, std::deque<const Var*>> pending_;
  std::unordered_map<const Expr*, ConstIntPtr> constants_;
  std::unordered_map<const BufferType*, std::optional<uint64_t>> byte_sizes_;
  std::unordered_set<const Call*> valid_calls_;
  const Call* statement_call_ = nullptr;
  bool statement_assigns_result_ = false;
  std::string attribute_context_;
  bool malformed_structure_ = false;
};

class BufferIRPropertyVerifierImpl : public PropertyVerifier {
 public:
  [[nodiscard]] std::string GetName() const override { return "BufferIR"; }

  void Verify(const ProgramPtr& program, std::vector<Diagnostic>& diagnostics) override {
    if (!program) return;
    std::vector<FunctionPtr> functions;
    bool selected_pipeline = false;
    bool malformed = false;
    for (const auto& [global_var, function] : program->functions_) {
      if (!function) continue;
      selected_pipeline |= function->HasAttr(kAttrBufferIrSelected);
      if (!IsInCoreType(function->func_type_) ||
          (!IsBufferIRSelected(function) && function->ir_stage_ != FunctionIRStage::Buffer)) {
        continue;
      }
      BufferIRVisitor visitor(diagnostics, *function);
      visitor.VisitFunction(function);
      // Other verifiers assume intact structural nodes. The diagnostics above
      // already reject missing callees or assignment fields; do not send those
      // malformed functions into verifiers with stronger input assumptions.
      malformed |= visitor.HasMalformedStructure();
      if (!visitor.HasMalformedStructure()) functions.push_back(function);
    }
    if (functions.empty()) return;
    // Low-level representation checks remain scoped to device functions. In a
    // selected pipeline, unchanged Tile kernels and orchestration still share
    // SSA, lexical scope, call signatures and Submit dependencies with Buffer.
    auto device_program = selected_pipeline && !malformed
                              ? program
                              : std::make_shared<Program>(functions, program->name_, program->span_);
    CreateSSAPropertyVerifier()->Verify(device_program, diagnostics);
    CreateLexicalUseAfterDefPropertyVerifier()->Verify(device_program, diagnostics);
    CreateAssignTypeSymmetryPropertyVerifier()->Verify(device_program, diagnostics);
    if (selected_pipeline && !malformed) {
      CreateTypeCheckPropertyVerifier()->Verify(program, diagnostics);
      CreateManualDepsOnSubmitOnlyPropertyVerifier()->Verify(program, diagnostics);
    }
  }
};

}  // namespace

PropertyVerifierPtr CreateBufferIRPropertyVerifier() {
  return std::make_shared<BufferIRPropertyVerifierImpl>();
}

}  // namespace ir
}  // namespace pypto
