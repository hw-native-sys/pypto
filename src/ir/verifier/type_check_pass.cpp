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
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/call_tensor_shape.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/printer.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "pypto/ir/verifier/verification_error.h"
#include "pypto/ir/verifier/verifier.h"
#include "src/ir/op/distributed/async_transfer.h"
#include "src/ir/transforms/utils/async_completion.h"
#include "src/ir/transforms/utils/var_value_collector.h"

namespace pypto {
namespace ir {

// Implement type check error type to string conversion
namespace typecheck {
std::string ErrorTypeToString(ErrorType type) {
  switch (type) {
    case ErrorType::TYPE_KIND_MISMATCH:
      return "TYPE_KIND_MISMATCH";
    case ErrorType::DTYPE_MISMATCH:
      return "DTYPE_MISMATCH";
    case ErrorType::SHAPE_DIMENSION_MISMATCH:
      return "SHAPE_DIMENSION_MISMATCH";
    case ErrorType::SHAPE_VALUE_MISMATCH:
      return "SHAPE_VALUE_MISMATCH";
    case ErrorType::SIZE_MISMATCH:
      return "SIZE_MISMATCH";
    case ErrorType::IF_CONDITION_MUST_BE_SCALAR:
      return "IF_CONDITION_MUST_BE_SCALAR";
    case ErrorType::FOR_RANGE_MUST_BE_SCALAR:
      return "FOR_RANGE_MUST_BE_SCALAR";
    case ErrorType::CONDITION_MUST_BE_BOOL:
      return "CONDITION_MUST_BE_BOOL";
    case ErrorType::TENSOR_PADDING_MISMATCH:
      return "TENSOR_PADDING_MISMATCH";
    case ErrorType::DISTRIBUTED_WINDOW_IDENTITY_MISMATCH:
      return "DISTRIBUTED_WINDOW_IDENTITY_MISMATCH";
    case ErrorType::TILE_VIEW_MISMATCH:
      return "TILE_VIEW_MISMATCH";
    case ErrorType::BUFFER_DESCRIPTOR_MISMATCH:
      return "BUFFER_DESCRIPTOR_MISMATCH";
    case ErrorType::ASYNC_HANDLE_MISMATCH:
      return "ASYNC_HANDLE_MISMATCH";
    case ErrorType::TENSOR_LAYOUT_MISMATCH:
      return "TENSOR_LAYOUT_MISMATCH";
    default:
      return "UNKNOWN";
  }
}
}  // namespace typecheck

namespace {

bool ContainsCcuRegistration(const TypePtr& type) {
  if (auto tuple = As<TupleType>(type)) {
    return std::any_of(tuple->types_.begin(), tuple->types_.end(), ContainsCcuRegistration);
  }
  return IsA<CcuRegistrationType>(type);
}

/// What an ND argument of a ``worker=`` dispatch hands an NZ parameter, from
/// best to worst so the worst of several possible values wins.
enum class NzDispatchArg {
  kWholeMatrices,  ///< A host parameter, or slices of one keeping its last two axes whole
  kUntraced,       ///< Produced by something the check does not follow
  kWindow,         ///< A slice cutting inside the last two axes
};

// Input verification precedes scalar simplification. Normalize scalar aliases
// for shape proofs without rewriting the caller or selecting a path at a join.
class CallerShapeScalars : public IRMutator {
 public:
  void Bind(const Var* var, const ExprPtr& value) { var_remap_[var] = value; }

 protected:
  ExprPtr VisitExpr_(const CallPtr& call) override {
    if (IsOp(call, "tensor.dim") && call->args_.size() == 2) {
      const auto tensor = AsTensorTypeLike(call->args_[0]->GetType());
      const auto axis = GetConstantDimension(call->args_[1]);
      if (tensor && axis) {
        const auto rank = static_cast<int64_t>(tensor->shape_.size());
        const auto index = *axis < 0 ? *axis + rank : *axis;
        if (index >= 0 && index < rank) return VisitExpr(tensor->shape_[static_cast<size_t>(index)]);
      }
    }
    return call;
  }
};

/**
 * @brief Helper visitor class for type checking
 *
 * Traverses the IR tree and checks type consistency in control flow constructs
 */
class TypeChecker : public IRVisitor {
 public:
  explicit TypeChecker(std::vector<Diagnostic>& diagnostics, ProgramPtr program = nullptr)
      : diagnostics_(diagnostics), program_(std::move(program)) {}

  void VisitFunction(const FunctionPtr& func) override;
  void VisitExpr(const ExprPtr& expr) override;
  void VisitExpr_(const CallPtr& op) override;
  void VisitExpr_(const SubmitPtr& op) override;
  void VisitStmt_(const SpmdScopeStmtPtr& op) override {
    const bool enclosing = host_spmd_;
    if (op->HasAttr(kAttrWorkers)) {
      if (host_spmd_ || !func_ || func_->level_ != Level::HOST || func_->role_ != Role::Orchestrator) {
        RecordError(typecheck::ErrorType::TYPE_KIND_MISMATCH,
                    "pld.spmd requires a HOST orchestrator outside any launch", op->span_);
      }
      host_spmd_ = true;
    }
    IRVisitor::VisitStmt_(op);
    host_spmd_ = enclosing;
  }
  void VisitStmt_(const ReturnStmtPtr& op) override;
  void VisitLoopStmt_(const LoopStmtPtr& op) override;
  void VisitStmt_(const IfStmtPtr& op) override;

  [[nodiscard]] const std::vector<Diagnostic>& GetDiagnostics() const { return diagnostics_; }

 private:
  std::vector<Diagnostic>& diagnostics_;
  /// Owning program, when available: lets a call resolve its callee's signature.
  ProgramPtr program_;
  /// The function being checked; its body is where a dispatch argument is traced.
  FunctionPtr func_;
  bool host_spmd_ = false;
  /// Every value each Var can hold in ``func_``, and ``func_``'s parameters,
  /// built on first use for layout checks.
  std::unordered_map<const Var*, std::vector<ExprPtr>> var_values_;
  std::unordered_set<const Var*> func_params_;
  bool var_values_built_ = false;
  std::unique_ptr<CallerShapeScalars> caller_extents_;
  /// Memoized ``ClassifyNzDispatchArg`` result per Var.
  std::unordered_map<const Var*, NzDispatchArg> nz_dispatch_args_;

  /**
   * @brief Check that each argument's tensor layout matches the callee parameter's
   */
  void CheckCallArgLayouts(const OpPtr& callee_op, const std::vector<ExprPtr>& args, const Span& span,
                           bool is_device_dispatch);

  void CheckCcuArguments(const std::vector<ExprPtr>& args, const Span& span);

  /// Check tensor shapes and packed numerical formats on each bound operand.
  void CheckCallArgTypes(const OpPtr& callee_op, const std::vector<ExprPtr>& args, const Span& span,
                         bool worker_dispatch);

  /**
   * @brief Trace an ND argument of a ``worker=`` dispatch back to what it hands
   * an NZ parameter
   */
  NzDispatchArg ClassifyNzDispatchArg(const ExprPtr& arg);
  void CollectVarValues();
  /**
   * @brief Record an error
   */
  void RecordError(typecheck::ErrorType type, const std::string& message, const Span& span);

  /**
   * @brief Check strict type equality at a call/control-flow boundary
   */
  void CheckTypeEquality(const TypePtr& type1, const TypePtr& type2, const std::string& context,
                         const std::string& desc1, const std::string& desc2, const Span& span);

  /**
   * @brief Check if expression type is ScalarType
   */
  void CheckIsScalarType(const ExprPtr& expr, const std::string& context, const Span& span);

  /**
   * @brief Check if expression is a ScalarType with BOOL dtype (for if/while conditions)
   */
  void CheckIsBoolCondition(const ExprPtr& expr, const std::string& context, const Span& span);

  /**
   * @brief Recursively validate explicit valid shapes carried by a type
   */
  void ValidateTypeValidShape(const TypePtr& type, const std::string& context, const Span& span);
};

// TypeChecker implementation

void TypeChecker::RecordError(typecheck::ErrorType type, const std::string& message, const Span& span) {
  diagnostics_.emplace_back(DiagnosticSeverity::Error, "TypeCheck", static_cast<int>(type), message, span);
}

void TypeChecker::VisitFunction(const FunctionPtr& func) {
  if (!func) return;
  func_ = func;
  host_spmd_ = IsHostSpmd(func);
  var_values_.clear();
  func_params_.clear();
  var_values_built_ = false;
  caller_extents_.reset();
  nz_dispatch_args_.clear();

  for (size_t i = 0; i < func->params_.size(); ++i) {
    const auto& param = func->params_[i];
    if (!param) continue;
    if (ContainsCcuRegistration(param->GetType())) {
      RecordError(typecheck::ErrorType::TYPE_KIND_MISMATCH,
                  "CCU registration handles cannot be function parameters", param->span_);
    }
    ValidateTypeValidShape(
        param->GetType(),
        "Function '" + func->name_ + "' parameter[" + std::to_string(i) + "] '" + param->name_hint_ + "'",
        param->span_);
  }
  for (size_t i = 0; i < func->return_types_.size(); ++i) {
    if (ContainsCcuRegistration(func->return_types_[i])) {
      RecordError(typecheck::ErrorType::TYPE_KIND_MISMATCH,
                  "CCU registration handles cannot be function returns", func->span_);
    }
    ValidateTypeValidShape(func->return_types_[i],
                           "Function '" + func->name_ + "' return type[" + std::to_string(i) + "]",
                           func->span_);
  }
  if (func->body_) {
    VisitStmt(func->body_);
  }
}

void TypeChecker::VisitStmt_(const ReturnStmtPtr& op) {
  IRVisitor::VisitStmt_(op);
  for (size_t i = 0; i < op->value_.size(); ++i) {
    // A function may omit its return annotation. Declared handle types were
    // already diagnosed in VisitFunction.
    if (ContainsCcuRegistration(op->value_[i]->GetType()) &&
        (!func_ || i >= func_->return_types_.size() || !ContainsCcuRegistration(func_->return_types_[i]))) {
      RecordError(typecheck::ErrorType::TYPE_KIND_MISMATCH,
                  "CCU registration handles cannot be function returns", op->span_);
    }
  }
}

void TypeChecker::VisitExpr(const ExprPtr& expr) {
  if (!expr) return;

  std::string context = expr->TypeName() + " expression";
  if (auto var = AsVarLike(expr)) {
    context = var->TypeName() + " '" + var->name_hint_ + "'";
  } else if (As<Call>(expr)) {
    context = "Call result";
  } else if (As<Submit>(expr)) {
    context = "Submit result";
  }
  ValidateTypeValidShape(expr->GetType(), context, expr->span_);
  IRVisitor::VisitExpr(expr);
}

namespace {

/// The layout a tensor-like type carries. An absent ``tensor_view_`` means ND —
/// the ``TensorType`` constructor drops a view that adds nothing to the default,
/// so "no view" and "an ND view" are the same layout claim.
std::optional<TensorLayout> TensorLayoutOf(const TypePtr& type) {
  auto tensor_type = AsTensorTypeLike(type);
  if (!tensor_type) return std::nullopt;
  if (!tensor_type->tensor_view_) return TensorLayout::ND;
  return tensor_type->tensor_view_->layout;
}

/// Whether a ``tensor.slice`` takes the last two axes of its source whole: full
/// extent at offset 0, and neither one dropped. Only such a slice selects whole
/// matrices, whose bytes are the same run under ND and NZ order.
bool SliceKeepsMatrixWhole(const CallPtr& slice) {
  if (slice->args_.size() < 3) return false;
  auto source = AsTensorTypeLike(slice->args_[0]->GetType());
  auto shapes = As<MakeTuple>(slice->args_[1]);
  auto offsets = As<MakeTuple>(slice->args_[2]);
  if (!source || !shapes || !offsets) return false;
  const size_t rank = source->shape_.size();
  if (rank < 2 || shapes->elements_.size() != rank || offsets->elements_.size() != rank) return false;
  for (size_t axis = rank - 2; axis < rank; ++axis) {
    if (!AreExprsEqual(shapes->elements_[axis], source->shape_[axis]) ||
        !IsConstValue(offsets->elements_[axis], 0)) {
      return false;
    }
  }
  if (slice->args_.size() >= 5) {
    auto drop_dims = As<MakeTuple>(slice->args_[4]);
    if (!drop_dims) return false;
    for (const auto& dim_expr : drop_dims->elements_) {
      auto dim = As<ConstInt>(dim_expr);
      if (!dim || dim->value_ < 0 || static_cast<size_t>(dim->value_) + 2 >= rank) return false;
    }
  }
  return true;
}

}  // namespace

void TypeChecker::CollectVarValues() {
  if (var_values_built_) return;
  VarValueCollector collector;
  if (func_ && func_->body_) collector.VisitStmt(func_->body_);
  var_values_ = std::move(collector.values);
  if (func_) {
    for (const auto& param : func_->params_) func_params_.insert(param.get());
  }
  caller_extents_ = std::make_unique<CallerShapeScalars>();
  for (const auto& [var, values] : var_values_) {
    if (values.size() == 1 && As<ScalarType>(var->GetType()) && !func_params_.count(var)) {
      caller_extents_->Bind(var, values.front());
    }
  }
  var_values_built_ = true;
}

// A setter replaces all three fields. An unset session and an explicit reset
// have identical field values but only the former admits deferred ownership.
struct SubmissionPolicy {
  int cqe = 0;
  int mode = 0;
  int batch = -1;  // Omitted (UINT32_MAX), outside the range of explicit thresholds.
  bool controlled = false;
  bool known = true;

  static SubmissionPolicy Explicit(const CallPtr& op) {
    return {op->GetKwarg<int>("cqe_policy", 0), op->GetKwarg<int>("submit_mode", 0),
            op->GetKwarg<int>("batch_size", -1), true, true};
  }

  [[nodiscard]] bool Agrees(const SubmissionPolicy& other) const {
    return known && other.known && std::tie(cqe, mode, batch) == std::tie(other.cqe, other.mode, other.batch);
  }
};

// Project control flow onto accesses of each session. Joining every changed
// session at every ancestor would be quadratic for deeply nested programs.
//
// In source order, the innermost region shared by adjacent accesses is the
// last active region entered before the earlier access. These regions contain
// every fork between accesses. On a chain with a single active child, joining
// against the unchanged input once suffices (join is idempotent). Keep the
// immediate parent for that join and the enclosing loop for its backedge.
// This records a bounded number of keys per access with one binary search.
class SessionPolicyRegions : public IRVisitor {
 public:
  explicit SessionPolicyRegions(AsyncHandleDefinitions& definitions) : definitions_(definitions) {}
  std::unordered_map<const Stmt*, std::unordered_set<const Expr*>> keys;

  void VisitStmt(const StmtPtr& stmt) override {
    if (!IsA<IfStmt>(stmt) && !IsA<LoopStmt>(stmt)) return IRVisitor::VisitStmt(stmt);
    const Stmt* loop = active_.empty() ? nullptr : active_.back().loop;
    active_.push_back({++position_, stmt.get(), IsA<LoopStmt>(stmt) ? stmt.get() : loop});
    IRVisitor::VisitStmt(stmt);
    active_.pop_back();
  }

 protected:
  void VisitExpr_(const CallPtr& op) override {
    const bool setter = IsOp(op, "pld.system.set_session_config");
    if ((setter && !op->args_.empty()) || (IsAsyncEventTransfer(op) && op->args_.size() >= 4)) {
      auto key = definitions_.Resolve(op->args_[setter ? 0 : 3]).identity.get();
      auto& previous = previous_[key];
      const auto shared = std::upper_bound(active_.begin(), active_.end(), previous,
                                           [](size_t pos, const Frame& frame) { return pos < frame.start; });
      Mark(active_.size(), key);
      const auto depth = static_cast<size_t>(shared - active_.begin());
      if (depth) {
        Mark(depth, key);
        Mark(depth - 1, key);
      }
      previous = ++position_;
    }
    IRVisitor::VisitExpr_(op);
  }

 private:
  struct Frame {
    size_t start;
    const Stmt* stmt;
    const Stmt* loop;
  };
  void Mark(size_t depth, const Expr* key) {
    if (!depth) return;
    const auto& frame = active_[depth - 1];
    keys[frame.stmt].insert(key);
    if (frame.loop) keys[frame.loop].insert(key);
  }

  AsyncHandleDefinitions& definitions_;
  std::vector<Frame> active_;
  std::unordered_map<const Expr*, size_t> previous_;
  size_t position_ = 0;
};

// Each read stamps its reaching definition. This identifies loop-carried
// reads even through nested branches and aliases.
class SessionPolicies {
 public:
  using Key = const Expr*;
  struct State {
    SubmissionPolicy policy;
    size_t origin;
  };
  using Snapshot = std::unordered_map<Key, State>;

  void Write(Key key, SubmissionPolicy policy) {
    current_[key] = {policy, NewOrigin()};
    last_write_[key] = ++clock_;
  }

  SubmissionPolicy Read(Key key, const Var* event) {
    const auto state = Current(key);
    uses_[state.origin].read = ++clock_;
    if (event && !state.policy.controlled) implicit_events_[event] = state.origin;
    return state.policy;
  }

  void Defer(const Var* event) {
    auto it = implicit_events_.find(event);
    if (it != implicit_events_.end()) uses_[it->second].defer = ++clock_;
  }

  size_t Clock() const { return clock_; }

  Snapshot Save(const StmtPtr& stmt, const StmtPtr& body, AsyncHandleDefinitions& definitions) {
    Snapshot before;
    // A session created entirely inside this region cannot escape it.
    if (current_.empty()) return before;
    if (!regions_) regions_.emplace(definitions).VisitStmt(body);
    auto found = regions_->keys.find(stmt.get());
    if (found != regions_->keys.end()) {
      for (auto key : found->second) before.emplace(key, Current(key));
    }
    return before;
  }

  Snapshot Restore(const Snapshot& before) {
    Snapshot left;
    for (const auto& [key, initial] : before) {
      left.emplace(key, std::exchange(current_.at(key), initial));
    }
    return left;
  }

  void Join(const Snapshot& before, const Snapshot& left) {
    for (const auto& [key, a] : left) {
      auto& b = current_.at(key);
      const auto entry = before.at(key).origin;
      b.policy.known = a.policy.Agrees(b.policy);
      b.policy.controlled |= a.policy.controlled;
      if (a.origin == entry) b.origin = entry;
    }
  }

  // The loop can run zero times. A break or continue can also bypass
  // a later write, so conservatively require a fresh setter in that case.
  bool JoinLoop(const Snapshot& initial, size_t entry, bool early_exit) {
    bool stable = true;
    for (const auto& [key, before] : initial) {
      auto& after = current_.at(key);
      // A conditional reset on the normal path can hide an earlier write
      // that reaches a break or continue. Check all writes in the loop.
      if (early_exit && last_write_[key] > entry) after.policy.known = false;
      // An explicit reset agrees with the default values for native waits,
      // but disallows deferring an event on the next iteration.
      const auto& use = uses_[before.origin];
      if ((use.read > entry && !before.policy.Agrees(after.policy)) ||
          (use.defer > entry && after.policy.controlled)) {
        stable = false;
      }
    }
    Join(initial, initial);
    return stable;
  }

 private:
  size_t NewOrigin() {
    uses_.push_back({});
    return uses_.size() - 1;
  }

  State Current(Key key) {
    auto it = current_.find(key);
    if (it != current_.end()) return it->second;
    return current_.emplace(key, State{{}, NewOrigin()}).first->second;
  }

  std::optional<SessionPolicyRegions> regions_;
  Snapshot current_;
  std::unordered_map<Key, size_t> last_write_;
  struct Use {
    size_t read = 0;
    size_t defer = 0;
  };
  std::vector<Use> uses_;
  std::unordered_map<const Var*, size_t> implicit_events_;
  size_t clock_ = 0;
};

// A source-level variable can be rebound. Only ConvertToSSA's output gives each
// use a unique defining Var pointer. Keep the provenance walk local to its function.
class AsyncHandleChecker : public IRVisitor {
 public:
  AsyncHandleChecker(StmtPtr body, std::vector<Diagnostic>& diagnostics)
      : body_(std::move(body)), definitions_(body_), diagnostics_(diagnostics) {}

  std::unordered_set<const Var*> deferred_transfers;
  void VisitStmt(const StmtPtr& stmt) override;
  void VisitExpr_(const CallPtr& op) override;

 private:
  // An event-returning transfer and its completion must execute in the same branch and loop
  // iteration. Both directions carry the event at tuple index 1, so one pending set covers
  // Tensor and Tile operations alike.
  struct Region {
    // Ancestor sets stay unchanged while visiting a child: completion consumes only a local
    // transfer.
    bool outer_pending_on_return;
    bool outer_pending_on_loop_exit;
    std::unordered_set<const Var*> pending_transfers;
    [[nodiscard]] bool PendingOnReturn() const {
      return outer_pending_on_return || !pending_transfers.empty();
    }
    [[nodiscard]] bool PendingOnLoopExit() const {
      return outer_pending_on_loop_exit || !pending_transfers.empty();
    }
  };
  Region region_{};
  StmtPtr statement_;
  void Report(const Span& span, const std::string& message);
  void VisitControlFlowBody(const ControlFlowBodyPtr& body) override;
  void CheckPending(const Span& span);
  void CheckExit(const StmtPtr& stmt);
  void VisitStmt_(const ReturnStmtPtr& stmt) override {
    IRVisitor::VisitStmt_(stmt);
    CheckExit(stmt);
  }
  void VisitStmt_(const BreakStmtPtr& stmt) override { CheckExit(stmt); }
  void VisitStmt_(const ContinueStmtPtr& stmt) override { CheckExit(stmt); }
  void VisitStmt_(const IfStmtPtr& stmt) override {
    VisitExpr(stmt->condition_);
    const auto before = policies_.Save(stmt, body_, definitions_);
    VisitControlFlowBody(stmt->then_body_);
    const auto left = policies_.Restore(before);
    VisitControlFlowBody(stmt->else_body_);
    policies_.Join(before, left);
  }

  void VisitLoopStmt_(const LoopStmtPtr& stmt) override {
    const auto before = policies_.Save(stmt, body_, definitions_);
    const auto entry = policies_.Clock();
    const bool outer = std::exchange(early_loop_exit_, false);
    IRVisitor::VisitLoopStmt_(stmt);
    if (!policies_.JoinLoop(before, entry, early_loop_exit_)) {
      Report(stmt->span_,
             "URMA session policy can change across loop iterations, set_config before submission");
    }
    early_loop_exit_ = outer;
  }

  SessionPolicies policies_;
  bool early_loop_exit_ = false;
  std::unordered_set<const Var*> no_cqe_;
  std::unordered_set<const Var*> controlled_;
  StmtPtr body_;
  AsyncHandleDefinitions definitions_;
  std::vector<Diagnostic>& diagnostics_;
  std::optional<std::unordered_map<const Var*, bool>> prefetch_handles_;

  bool IsPrefetchHandle(const ExprPtr& expr);
  void CheckAsyncOperands(const CallPtr& op);
};

void AsyncHandleChecker::Report(const Span& span, const std::string& message) {
  diagnostics_.emplace_back(DiagnosticSeverity::Error, "AsyncHandleProvenance",
                            static_cast<int>(typecheck::ErrorType::ASYNC_HANDLE_MISMATCH), message, span);
}

void AsyncHandleChecker::VisitStmt(const StmtPtr& stmt) {
  auto parent = std::exchange(statement_, stmt);
  IRVisitor::VisitStmt(stmt);
  statement_ = std::move(parent);
  if (!statement_) CheckPending(stmt->span_);  // End of the function body.
}

void AsyncHandleChecker::VisitControlFlowBody(const ControlFlowBodyPtr& body) {
  // A yield executes in its arm or iteration. Before FlattenCallExpr, the yield
  // itself may contain wait_event, so keep the child's pending set through it.
  // A return exits all ancestors. Break and continue stop at the innermost loop.
  Region child{region_.PendingOnReturn(), !IsA<LoopStmt>(statement_) && region_.PendingOnLoopExit(), {}};
  auto outer = std::exchange(region_, std::move(child));
  IRVisitor::VisitControlFlowBody(body);
  CheckPending(body->span_);
  region_ = std::move(outer);
}

void AsyncHandleChecker::CheckPending(const Span& span) {
  if (!region_.pending_transfers.empty()) {
    Report(span,
           "an async transfer event requires exactly one wait_event or defer_wait_event "
           "in the same branch and loop iteration");
  }
}

void AsyncHandleChecker::CheckExit(const StmtPtr& stmt) {
  if (!IsA<ReturnStmt>(stmt)) early_loop_exit_ = true;
  if (IsA<ReturnStmt>(stmt) ? region_.PendingOnReturn() : region_.PendingOnLoopExit()) {
    Report(stmt->span_,
           "control flow can exit before the wait_event or defer_wait_event for an async "
           "transfer");
  }
}

bool AsyncHandleChecker::IsPrefetchHandle(const ExprPtr& expr) {
  auto is_prefetch = [](const ExprPtr& value) {
    auto call = As<Call>(value);
    return IsOp(call, "prefetch.async_prefetch") || IsOp(call, "prefetch.session");
  };
  auto var = AsVarLike(expr);
  if (!var) return is_prefetch(expr);
  if (!prefetch_handles_) {
    prefetch_handles_ = definitions_.Values().CommonOrigins<bool>(
        [](const TypePtr& type) { return IsA<AsyncEventType>(type) || IsA<AsyncSessionType>(type); },
        [&](const ExprPtr& value) { return std::make_pair(AsVarLike(value).get(), is_prefetch(value)); });
  }
  auto it = prefetch_handles_->find(var.get());
  return it != prefetch_handles_->end() && it->second;
}

void AsyncHandleChecker::CheckAsyncOperands(const CallPtr& op) {
  const auto mismatch = [&](const std::string& message) {
    Report(op->span_, op->op_->name_ + " " + message);
  };
  const bool setter = IsOp(op, "pld.system.set_session_config");
  if (setter || IsAsyncEventTransfer(op)) {
    auto assign = As<AssignStmt>(statement_);
    const Var* event = assign && assign->value_ == op ? assign->var_.get() : nullptr;
    SubmissionPolicy policy;
    if (setter || op->args_.size() >= 4) {
      if (op->args_.empty()) return;
      const auto session = definitions_.Resolve(op->args_[setter ? 0 : 3]);
      const auto builder = As<Call>(session.value);
      if (!IsOp(builder, "pld.system.make_session")) {
        mismatch("requires a session from pld.system.make_session in this function");
        return;
      }
      // RDMA shares the handle type, but only URMA has a mutable CQE policy.
      // Resolve the constructor through aliases before recording any mutation.
      if (builder->GetKwarg<int>("engine", 0) == static_cast<int>(CommEngine::kRDMA)) {
        if (setter) {
          mismatch("requires an URMA session");
          return;
        }
        if (IsTensorEventTransfer(op)) {
          mismatch("Tensor events require an URMA session");
        } else if (!op->kwargs_.empty()) {
          mismatch("RDMA Tile transfers do not support URMA CQE or submission controls");
        }
      }
      if (setter) {
        auto eval = As<EvalStmt>(statement_);
        if (!eval || eval->expr_ != op) mismatch("must be a standalone statement");
        policies_.Write(session.identity.get(), SubmissionPolicy::Explicit(op));
        return;
      }
      if (op->kwargs_.empty()) policy = policies_.Read(session.identity.get(), event);
    }
    if (!op->kwargs_.empty()) policy = SubmissionPolicy::Explicit(op);
    if (!policy.known) {
      mismatch("has ambiguous URMA session policy, set_config before submission");
      return;
    }
    const bool no_cqe = policy.cqe == static_cast<int>(UrmaCqePolicy::NoCqe);
    if (event) {
      if (policy.controlled) controlled_.insert(event);
      if (no_cqe) {
        no_cqe_.insert(event);
      } else {
        region_.pending_transfers.insert(event);
      }
    } else if (!no_cqe) {
      mismatch("requires a bound event for wait_event or defer_wait_event");
    }
    return;
  }
  if (!IsOp(op, "pld.system.wait_event") && !IsOp(op, "pld.system.defer_wait_event") &&
      !IsOp(op, "prefetch.wait")) {
    return;
  }
  if (op->args_.empty()) return;
  if (IsOp(op, "prefetch.wait")) {
    if (!IsPrefetchHandle(op->args_[0])) {
      mismatch("requires an event traceable to prefetch.async_prefetch");
    }
    if (op->args_.size() == 2 && !IsPrefetchHandle(op->args_[1])) {
      mismatch("requires a prefetch session traceable to prefetch.session on every path");
    }
    return;
  }
  const auto producer = definitions_.EventProducer(op->args_[0]);
  auto submit = As<Call>(producer.value);
  if (!IsAsyncEventTransfer(submit)) {
    mismatch("requires a statically traceable distributed transfer event from this function");
    return;
  }
  if (submit->args_.size() >= 4 && IsOp(op, "pld.system.wait_event")) {
    const auto builder = As<Call>(definitions_.Resolve(submit->args_[3]).value);
    if (builder && builder->GetKwarg<int>("engine", 0) == static_cast<int>(CommEngine::kRDMA)) {
      mismatch("RDMA wait_event is not supported in this phase; use defer_wait_event");
    }
  }
  const auto* event = AsVarLike(producer.identity).get();
  if (no_cqe_.count(event)) {
    mismatch("cannot consume a NoCqe event");
    return;
  }
  if (!region_.pending_transfers.erase(event)) {
    mismatch("requires a preceding, unconsumed async transfer event in the same branch and loop iteration");
  }
  if (IsOp(op, "pld.system.defer_wait_event")) {
    if (controlled_.count(event)) {
      mismatch("requires wait_event when submission controls are specified");
    }
    policies_.Defer(event);
    deferred_transfers.insert(event);
  }
  if (op->args_.size() == 2) {
    const auto session = definitions_.Resolve(op->args_[1]);
    if (!IsOp(As<Call>(session.value), "pld.system.make_session")) {
      mismatch("requires an explicit session from pld.system.make_session");
    } else if (submit->args_.size() >= 4 &&
               definitions_.Resolve(submit->args_[3]).identity != session.identity) {
      mismatch("requires the same session that submitted the transfer (submitted on " +
               definitions_.DescribeSession(submit->args_[3]) + ", got " +
               definitions_.DescribeSession(op->args_[1]) + ")");
    }
  }
}

void AsyncHandleChecker::VisitExpr_(const CallPtr& op) {
  if (IsOp(op, "pld.system.make_session")) {
    // Each iteration constructs a fresh session, even at the same static site.
    auto assign = As<AssignStmt>(statement_);
    if (assign && assign->value_ == op) policies_.Write(assign->var_.get(), {});
  }
  if (IsAsyncEventTransfer(op) || IsOp(op, "pld.system.set_session_config") ||
      (!op->args_.empty() && op->args_.front() && As<AsyncEventType>(op->args_.front()->GetType()))) {
    CheckAsyncOperands(op);
  }
  IRVisitor::VisitExpr_(op);
}

class AsyncHandleProvenanceVerifier : public PropertyVerifier {
 public:
  [[nodiscard]] std::string GetName() const override { return "AsyncHandleProvenance"; }

  void Verify(const ProgramPtr& program, std::vector<Diagnostic>& diagnostics) override {
    if (!program) return;
    for (const auto& [gvar, func] : program->functions_) {
      if (func && func->body_) {
        AsyncHandleChecker checker(func->body_, diagnostics);
        checker.VisitStmt(func->body_);
      }
    }
  }
};

NzDispatchArg TypeChecker::ClassifyNzDispatchArg(const ExprPtr& arg) {
  if (auto var = AsVarLike(arg)) {
    CollectVarValues();
    // Only a parameter is the buffer as the host holds it. The trace stays in
    // this function, so a window passed into a helper arrives there as a
    // parameter and is not followed back to the caller.
    const bool is_param = func_params_.count(var.get()) > 0;
    auto values = var_values_.find(var.get());
    if (values == var_values_.end()) {
      return is_param ? NzDispatchArg::kWholeMatrices : NzDispatchArg::kUntraced;
    }
    // Provisionally whole, so a pre-SSA self-reassignment terminates; each
    // value the Var can hold still has to pass on its own.
    auto [cached, inserted] = nz_dispatch_args_.emplace(var.get(), NzDispatchArg::kWholeMatrices);
    if (!inserted) return cached->second;
    NzDispatchArg worst = NzDispatchArg::kWholeMatrices;
    for (const auto& value : values->second) {
      worst = std::max(worst, ClassifyNzDispatchArg(value));
      if (worst == NzDispatchArg::kWindow) break;
    }
    nz_dispatch_args_[var.get()] = worst;
    return worst;
  }
  // Any producer other than a slice (a reshape, a fresh tensor) re-associates
  // the axes in ways this check does not follow, so it is not trusted.
  auto call = As<Call>(arg);
  if (IsOp(call, "tensor_array.get_element")) return ClassifyNzDispatchArg(call->args_[0]);
  if (!call || !IsOp(call, "tensor.slice")) return NzDispatchArg::kUntraced;
  if (!SliceKeepsMatrixWhole(call)) return NzDispatchArg::kWindow;
  return ClassifyNzDispatchArg(call->args_[0]);
}

void TypeChecker::CheckCallArgLayouts(const OpPtr& callee_op, const std::vector<ExprPtr>& args,
                                      const Span& span, bool is_device_dispatch) {
  // Only a call to another function in this program has a signature to check
  // against; a registered operator validates its own operands via f_deduce_type.
  if (!program_ || !As<GlobalVar>(callee_op)) return;
  auto callee = program_->GetFunction(callee_op->name_);
  if (!callee) return;  // Opaque / external — no signature to compare.

  if (args.size() != callee->params_.size()) {
    RecordError(typecheck::ErrorType::SIZE_MISMATCH,
                "Call to '" + callee->name_ + "' expects " + std::to_string(callee->params_.size()) +
                    " argument(s), got " + std::to_string(args.size()),
                span);
    return;
  }
  for (size_t i = 0; i < args.size(); ++i) {
    const auto& param = callee->params_[i];
    if (!param || !args[i]) continue;
    auto want = TensorLayoutOf(param->GetType());
    auto got = TensorLayoutOf(args[i]->GetType());
    if (!want || !got) continue;
    if (*want == *got) {
      if (*want == TensorLayout::NZ) {
        const auto expected_type = AsTensorTypeLike(param->GetType());
        const auto actual_type = AsTensorTypeLike(args[i]->GetType());
        const auto expected_c0 =
            expected_type->tensor_view_ ? expected_type->tensor_view_->c0.value_or(8) : 8;
        const auto actual_c0 = actual_type->tensor_view_ ? actual_type->tensor_view_->c0.value_or(8) : 8;
        if (expected_c0 != actual_c0) {
          RecordError(
              typecheck::ErrorType::TENSOR_LAYOUT_MISMATCH,
              "NZ C0 width mismatch at argument " + std::to_string(i) + " of call to '" + callee->name_ + "'",
              span);
        }
      }
      continue;
    }
    // DN is the one layout a parameter cannot declare: ``pl.Tensor[..., pl.DN]``
    // is rejected by the parser, and a DN value is *derived* at the use site
    // (``pl.transpose(x, -2, -1)``, or a slice of such a view) rather than
    // annotated. An ND parameter is therefore not making a competing claim
    // about those bytes -- it is the only thing the author is able to write --
    // so a DN argument binding it is the documented workflow, not a mismatch.
    // ``OptimizeOrchTensors`` also rewrites such a parameter's view with
    // explicit strides, which is what makes the pattern lower correctly.
    if (*want == TensorLayout::DN || *got == TensorLayout::DN) continue;
    // A ``worker=`` dispatch crosses from a host driver into a device program,
    // and what crosses it is a buffer: the driver never reads these bytes, it
    // only says which card they are on. The callee's parameter is therefore the
    // only claim about their order, and an ND argument is the absence of a
    // competing one -- the shape a host allocates a weight in, whatever the
    // kernel makes of it. The reverse stays an error: an NZ argument bound to an
    // ND parameter means the callee reads fractals as row-major, which nothing
    // downstream would notice.
    //
    // NZ only: it is the one layout whose logical-to-blocked boundary the
    // orchestration entry restates. An MX parameter is blocked the same way but
    // has no such restatement, so an ND buffer bound to one would reach the
    // kernel as ordinary bytes read as packed MX data.
    //
    // And only for whole matrices. A host slice *does* read the bytes -- it
    // addresses them row-major -- and a window inside the last two axes of
    // NZ-packed bytes selects runs from several fractal column blocks, which the
    // device then reads as one NZ matrix. ``w[r * R : (r + 1) * R]`` of a packed
    // ``[N * R, C]`` weight is contiguous, so nothing downstream notices.
    if (is_device_dispatch && *want == TensorLayout::NZ && *got == TensorLayout::ND) {
      const NzDispatchArg handed_over = ClassifyNzDispatchArg(args[i]);
      if (handed_over == NzDispatchArg::kWholeMatrices) continue;
      std::ostringstream msg;
      msg << "Layout mismatch at argument " << i << " of dispatch to '" << callee->name_ << "': parameter '"
          << param->name_hint_
          << "' is declared NZ, so the ND argument must be a host parameter, or a slice of one that keeps "
             "its last two axes whole, such as the leading-axis shard w[r]. ";
      if (handed_over == NzDispatchArg::kWindow) {
        msg << "This argument is a window inside the matrix: NZ-packed bytes cut that way are not "
               "themselves NZ-packed, so the device would read the wrong elements. Pack each shard "
               "separately, stack the shards as [N, R, C], and pass w[r].";
      } else {
        msg << "This argument is produced some other way (for example a reshape or a newly created "
               "tensor), so nothing shows its bytes are whole NZ-packed matrices. Pass the host "
               "parameter, or a leading-axis slice of it.";
      }
      RecordError(typecheck::ErrorType::TENSOR_LAYOUT_MISMATCH, msg.str(), span);
      continue;
    }
    std::ostringstream msg;
    msg << "Layout mismatch at argument " << i << " of call to '" << callee->name_ << "': parameter '"
        << param->name_hint_ << "' is declared " << TensorLayoutToString(*want) << " but the argument is "
        << TensorLayoutToString(*got)
        << ". A layout annotation is a claim about byte order in memory, so the two ends must agree"
        << " -- annotate the argument " << TensorLayoutToString(*want) << " as well, or drop "
        << TensorLayoutToString(*want) << " from the parameter.";
    RecordError(typecheck::ErrorType::TENSOR_LAYOUT_MISMATCH, msg.str(), span);
  }
}

void TypeChecker::CheckCallArgTypes(const OpPtr& callee_op, const std::vector<ExprPtr>& args,
                                    const Span& span, bool worker_dispatch) {
  if (!program_ || !As<GlobalVar>(callee_op)) return;
  auto callee = program_->GetFunction(callee_op->name_);
  if (!callee) return;

  if (args.size() != callee->params_.size()) return;
  for (size_t i = 0; i < args.size(); ++i) {
    const auto& param = callee->params_[i];
    if (!param || !args[i]) continue;
    auto expected = std::dynamic_pointer_cast<const ShapedType>(param->GetType());
    auto actual = std::dynamic_pointer_cast<const ShapedType>(args[i]->GetType());
    // UINT8/INT8 storage still needs an explicit alias at a typed call boundary.
    if (!expected || !actual || (!expected->dtype_.IsPackedFp4() && !actual->dtype_.IsPackedFp4()) ||
        expected->dtype_ == actual->dtype_) {
      continue;
    }
    std::ostringstream msg;
    msg << "Dtype mismatch at argument " << i << " of call to '" << callee->name_ << "': parameter '"
        << param->name_hint_ << "' expects " << expected->dtype_.ToString() << " but the argument is "
        << actual->dtype_.ToString()
        << "; packed FP4 formats must match; use an explicit numerical cast, "
           "or reinterpret_view for supported byte aliases";
    RecordError(typecheck::ErrorType::DTYPE_MISMATCH, msg.str(), span);
  }
  CollectVarValues();
  if (auto error =
          FindCallTensorShapeError(callee->params_, args, *callee, worker_dispatch, caller_extents_.get())) {
    RecordError(error->kind, "Call to '" + callee->name_ + "': " + error->message, span);
  }
}

void TypeChecker::CheckCcuArguments(const std::vector<ExprPtr>& args, const Span& span) {
  for (const auto& arg : args) {
    if (arg && ContainsCcuRegistration(arg->GetType())) {
      RecordError(typecheck::ErrorType::TYPE_KIND_MISMATCH,
                  "CCU registration is only valid in HOST dispatch bindings", span);
    }
  }
}

void TypeChecker::VisitExpr_(const CallPtr& op) {
  if (op) {
    if (IsOp(op, "pld.system.register_ccu")) {
      auto callee = program_ ? program_->GetFunction(op->GetKwarg<std::string>("callee")) : nullptr;
      auto chip = program_ ? program_->GetFunction(op->GetKwarg<std::string>("chip_callee")) : nullptr;
      if (!func_ || func_->level_ != Level::HOST || !callee || callee->func_type_ != FunctionType::CCU ||
          !chip || chip->level_ != Level::CHIP || !IsOrchestrationLike(chip->func_type_) ||
          !IsA<CcuRegistrationType>(op->GetType()) || !op->HasAttr(kAttrWorker)) {
        RecordError(typecheck::ErrorType::TYPE_KIND_MISMATCH,
                    "register_ccu requires a HOST resource result, explicit device, valid CCU callee and "
                    "CHIP callable symbols",
                    op->span_);
      }
    }
    if (IsOp(op, "dist.rank_idx") && !host_spmd_) {
      RecordError(typecheck::ErrorType::TYPE_KIND_MISMATCH, "pld.rank_idx requires a pld.spmd scope",
                  op->span_);
    }
    CheckCcuArguments(op->args_, op->span_);
    // The wrapper owns placement for the CHIP call, including the same
    // whole-matrix ND-to-NZ boundary as an explicit worker dispatch.
    const bool dispatch = op->HasAttr(kAttrWorker) || host_spmd_;
    CheckCallArgLayouts(op->op_, op->args_, op->span_, dispatch);
    CheckCallArgTypes(op->op_, op->args_, op->span_, dispatch);
  }
  IRVisitor::VisitExpr_(op);
}

void TypeChecker::VisitExpr_(const SubmitPtr& op) {
  if (op) {
    CheckCcuArguments(op->args_, op->span_);
    CheckCallArgLayouts(op->op_, op->args_, op->span_, op->HasAttr(kAttrWorker));
    CheckCallArgTypes(op->op_, op->args_, op->span_, op->HasAttr(kAttrWorker));
  }
  IRVisitor::VisitExpr_(op);
}

void TypeChecker::ValidateTypeValidShape(const TypePtr& type, const std::string& context, const Span& span) {
  if (!type) return;
  if (auto array = As<TensorArrayType>(type)) {
    ValidateTypeValidShape(array->element_type_, context, span);
    return;
  }

  if (auto tuple_type = As<TupleType>(type)) {
    for (size_t i = 0; i < tuple_type->types_.size(); ++i) {
      ValidateTypeValidShape(tuple_type->types_[i], context + " TupleType element[" + std::to_string(i) + "]",
                             span);
    }
    return;
  }

  const std::vector<ExprPtr>* valid_shape = nullptr;
  const std::vector<ExprPtr>* physical_shape = nullptr;
  if (auto distributed_type = As<DistributedTensorType>(type)) {
    if (distributed_type->tensor_view_) {
      valid_shape = &distributed_type->tensor_view_->valid_shape;
    }
    physical_shape = &distributed_type->shape_;
  } else if (auto tensor_type = As<TensorType>(type)) {
    if (tensor_type->tensor_view_) {
      valid_shape = &tensor_type->tensor_view_->valid_shape;
    }
    physical_shape = &tensor_type->shape_;
  } else if (auto tile_type = As<TileType>(type)) {
    if (tile_type->tile_view_) {
      valid_shape = &tile_type->tile_view_->valid_shape;
    }
    physical_shape = &tile_type->shape_;
  }

  if (!valid_shape || !physical_shape || valid_shape->empty()) return;
  for (const auto& error : ValidateValidShapeBounds(*valid_shape, *physical_shape, type->TypeName())) {
    auto error_type = error.violation == ValidShapeBoundsViolation::kRankMismatch
                          ? typecheck::ErrorType::SHAPE_DIMENSION_MISMATCH
                          : typecheck::ErrorType::SHAPE_VALUE_MISMATCH;
    RecordError(error_type, context + " has invalid " + error.message, span);
  }
}

void TypeChecker::CheckTypeEquality(const TypePtr& type1, const TypePtr& type2, const std::string& context,
                                    const std::string& desc1, const std::string& desc2, const Span& span) {
  if (!type1 || !type2) return;

  if (type1->GetKind() != type2->GetKind()) {
    std::ostringstream msg;
    msg << "Type kind mismatch in " << context << ": " << desc1 << " type '" << type1->TypeName()
        << "' != " << desc2 << " type '" << type2->TypeName() << "'";
    RecordError(typecheck::ErrorType::TYPE_KIND_MISMATCH, msg.str(), span);
    return;
  }

  if (auto tuple1 = As<TupleType>(type1)) {
    auto tuple2 = As<TupleType>(type2);
    if (tuple1->types_.size() != tuple2->types_.size()) {
      std::ostringstream msg;
      msg << "Tuple size mismatch in " << context << ": " << desc1 << " has " << tuple1->types_.size()
          << " elements, but " << desc2 << " has " << tuple2->types_.size() << " elements";
      RecordError(typecheck::ErrorType::SIZE_MISMATCH, msg.str(), span);
      return;
    }
    for (size_t i = 0; i < tuple1->types_.size(); ++i) {
      CheckTypeEquality(tuple1->types_[i], tuple2->types_[i], context,
                        desc1 + " tuple element[" + std::to_string(i) + "]",
                        desc2 + " tuple element[" + std::to_string(i) + "]", span);
    }
    return;
  }

  if (IsA<BufferType>(type1) || IsA<MultiBufferType>(type1)) {
    if (!structural_equal(type1, type2)) {
      std::ostringstream msg;
      msg << "Buffer descriptor mismatch in " << context << ": " << desc1 << " type " << PythonPrint(type1)
          << " != " << desc2 << " type " << PythonPrint(type2);
      RecordError(typecheck::ErrorType::BUFFER_DESCRIPTOR_MISMATCH, msg.str(), span);
    }
    return;
  }

  auto scalar1 = As<ScalarType>(type1);
  if (scalar1) {
    auto scalar2 = As<ScalarType>(type2);
    if (scalar1->dtype_ != scalar2->dtype_) {
      std::ostringstream msg;
      msg << "Dtype mismatch in " << context << ": " << desc1 << " dtype != " << desc2 << " dtype";
      RecordError(typecheck::ErrorType::DTYPE_MISMATCH, msg.str(), span);
    }
    return;
  }

  auto shaped1 = std::dynamic_pointer_cast<const ShapedType>(type1);
  auto shaped2 = std::dynamic_pointer_cast<const ShapedType>(type2);
  if (!shaped1 || !shaped2) return;

  if (shaped1->dtype_ != shaped2->dtype_) {
    std::ostringstream msg;
    msg << "Dtype mismatch in " << context << ": " << desc1 << " dtype != " << desc2 << " dtype";
    RecordError(typecheck::ErrorType::DTYPE_MISMATCH, msg.str(), span);
  }

  auto check_shape = [&](const std::vector<ExprPtr>& shape1, const std::vector<ExprPtr>& shape2,
                         const std::string& shape_name) {
    if (shape1.size() != shape2.size()) {
      std::ostringstream msg;
      msg << shape_name << " dimension count mismatch in " << context << ": " << desc1 << " has "
          << shape1.size() << " dimensions, but " << desc2 << " has " << shape2.size() << " dimensions";
      RecordError(typecheck::ErrorType::SHAPE_DIMENSION_MISMATCH, msg.str(), span);
      return false;
    }
    for (size_t i = 0; i < shape1.size(); ++i) {
      const auto& dim1 = shape1[i];
      const auto& dim2 = shape2[i];
      if (!dim1 || !dim2) continue;
      auto proof = ProveValidExtentEqual(dim1, dim2);
      if (proof != ProofResult::kTrue) {
        std::ostringstream msg;
        msg << shape_name << " dimension mismatch in " << context << ": " << desc1 << " dimension[" << i
            << "] = " << PythonPrint(dim1) << ", but " << desc2 << " dimension[" << i
            << "] = " << PythonPrint(dim2);
        if (proof == ProofResult::kUnknown) {
          msg << "; equality is not provable and this boundary has no runtime guard";
        }
        RecordError(typecheck::ErrorType::SHAPE_VALUE_MISMATCH, msg.str(), span);
      }
    }
    return true;
  };

  if (!check_shape(shaped1->shape_, shaped2->shape_, "Shape")) return;

  if (auto tensor1 = AsTensorTypeLike(type1)) {
    auto tensor2 = AsTensorTypeLike(type2);
    const auto& valid1 = tensor1->tensor_view_ && !tensor1->tensor_view_->valid_shape.empty()
                             ? tensor1->tensor_view_->valid_shape
                             : tensor1->shape_;
    const auto& valid2 = tensor2->tensor_view_ && !tensor2->tensor_view_->valid_shape.empty()
                             ? tensor2->tensor_view_->valid_shape
                             : tensor2->shape_;
    check_shape(valid1, valid2, "Valid shape");

    if (tensor1->tensor_view_ && tensor2->tensor_view_ && tensor1->tensor_view_->layout == TensorLayout::NZ &&
        tensor2->tensor_view_->layout == TensorLayout::NZ &&
        tensor1->tensor_view_->c0.value_or(8) != tensor2->tensor_view_->c0.value_or(8)) {
      RecordError(typecheck::ErrorType::TENSOR_LAYOUT_MISMATCH, "Tensor NZ C0 width mismatch in " + context,
                  span);
    }
    const auto pad1 = tensor1->tensor_view_ ? tensor1->tensor_view_->pad : PadValue::null;
    const auto pad2 = tensor2->tensor_view_ ? tensor2->tensor_view_->pad : PadValue::null;
    if (pad1 != pad2) {
      std::ostringstream msg;
      msg << "Tensor padding mismatch in " << context << ": " << desc1 << " pad != " << desc2 << " pad";
      RecordError(typecheck::ErrorType::TENSOR_PADDING_MISMATCH, msg.str(), span);
    }

    if (auto dist1 = As<DistributedTensorType>(type1)) {
      auto dist2 = As<DistributedTensorType>(type2);
      const bool same_window = dist1->window_buffer_ == dist2->window_buffer_;
      if (!same_window) {
        std::ostringstream msg;
        msg << "Distributed window-buffer identity mismatch in " << context << ": " << desc1 << " and "
            << desc2 << " refer to different window buffers";
        RecordError(typecheck::ErrorType::DISTRIBUTED_WINDOW_IDENTITY_MISMATCH, msg.str(), span);
      }
    }
    return;
  }

  auto tile1 = As<TileType>(type1);
  auto tile2 = As<TileType>(type2);
  if (!tile1 || !tile2) return;
  const auto view1 = tile_view_semantics::GetEffectiveTileView(*tile1);
  const auto view2 = tile_view_semantics::GetEffectiveTileView(*tile2);
  const auto& valid1 = view1.valid_shape.empty() ? tile1->shape_ : view1.valid_shape;
  const auto& valid2 = view2.valid_shape.empty() ? tile2->shape_ : view2.valid_shape;
  check_shape(valid1, valid2, "Valid shape");

  // Explicit views carry authoritative layout/access metadata. An omitted view
  // is still provisional for operations whose memory space is inferred by a
  // later pass, so only compare the remaining fields when both sides explicitly
  // declare them. GetEffectiveTileView above canonicalizes sparse explicit
  // views before the comparison.
  if (!tile1->tile_view_ || !tile2->tile_view_) return;

  auto metadata1 = view1;
  auto metadata2 = view2;
  metadata1.valid_shape.clear();
  metadata2.valid_shape.clear();
  if (metadata1 != metadata2) {
    std::ostringstream msg;
    msg << "Tile view metadata mismatch in " << context << ": " << desc1 << " and " << desc2
        << " have different effective layout, stride, start offset, fractal, or padding metadata";
    RecordError(typecheck::ErrorType::TILE_VIEW_MISMATCH, msg.str(), span);
  }
}

void TypeChecker::CheckIsScalarType(const ExprPtr& expr, const std::string& context, const Span& span) {
  if (!expr || !expr->GetType()) return;

  if (!As<ScalarType>(expr->GetType())) {
    std::ostringstream msg;
    msg << context << " must be ScalarType, but got " << expr->GetType()->TypeName();

    // Determine error type based on context
    auto error_type = (context.find("condition") != std::string::npos)
                          ? typecheck::ErrorType::IF_CONDITION_MUST_BE_SCALAR
                          : typecheck::ErrorType::FOR_RANGE_MUST_BE_SCALAR;

    RecordError(error_type, msg.str(), span);
  }
}

void TypeChecker::CheckIsBoolCondition(const ExprPtr& expr, const std::string& context, const Span& span) {
  if (!expr || !expr->GetType()) return;

  auto scalar = As<ScalarType>(expr->GetType());
  if (!scalar) return;  // Already reported by CheckIsScalarType

  if (scalar->dtype_ != DataType::BOOL) {
    std::ostringstream msg;
    msg << context << " dtype must be BOOL, but got " << scalar->dtype_.ToString();
    RecordError(typecheck::ErrorType::CONDITION_MUST_BE_BOOL, msg.str(), span);
  }
}

void TypeChecker::VisitLoopStmt_(const LoopStmtPtr& op) {
  if (!op) return;

  if (auto for_stmt = As<ForStmt>(op)) {
    if (for_stmt->start_ && for_stmt->start_->GetType()) {
      CheckIsScalarType(for_stmt->start_, "ForStmt start", op->span_);
    }
    if (for_stmt->stop_ && for_stmt->stop_->GetType()) {
      CheckIsScalarType(for_stmt->stop_, "ForStmt stop", op->span_);
    }
    if (for_stmt->step_ && for_stmt->step_->GetType()) {
      CheckIsScalarType(for_stmt->step_, "ForStmt step", op->span_);
    }
  } else if (auto while_stmt = As<WhileStmt>(op);
             while_stmt && while_stmt->condition_ && while_stmt->condition_->GetType()) {
    CheckIsScalarType(while_stmt->condition_, "WhileStmt condition", op->span_);
    CheckIsBoolCondition(while_stmt->condition_, "WhileStmt condition", op->span_);
  }

  const auto loop_name = op->TypeName();
  // Check type consistency between iter_args initValue, yield values, and return_vars
  if (!op->iter_args_.empty()) {
    const auto& body = op->body_;

    if (body) {
      // Check that all three vectors have the same size
      size_t num_iter_args = op->iter_args_.size();
      size_t num_yield_values = body->yield_values_.size();
      size_t num_return_vars = op->return_vars_.size();

      if (num_iter_args != num_yield_values || num_iter_args != num_return_vars) {
        std::ostringstream msg;
        msg << loop_name << " size mismatch: iter_args=" << num_iter_args
            << ", yield values=" << num_yield_values << ", return_vars=" << num_return_vars;
        RecordError(typecheck::ErrorType::SIZE_MISMATCH, msg.str(), op->span_);
      } else {
        // Check type consistency for each index
        for (size_t i = 0; i < num_iter_args; ++i) {
          const auto& iter_arg = op->iter_args_[i];
          const auto& yield_value = body->yield_values_[i];
          const auto& return_var = op->return_vars_[i];

          if (!iter_arg || !iter_arg->initValue_ || !yield_value || !return_var) continue;

          auto init_type = iter_arg->initValue_->GetType();
          auto declared_type = iter_arg->GetType();
          auto yield_type = yield_value->GetType();
          auto return_type = return_var->GetType();

          if (!init_type || !declared_type || !yield_type || !return_type) continue;

          // Check every edge of the loop-carried type contract.
          CheckTypeEquality(init_type, declared_type, loop_name,
                            "iter_arg[" + std::to_string(i) + "] initValue",
                            "declared iter_arg[" + std::to_string(i) + "]", op->span_);

          CheckTypeEquality(declared_type, yield_type, loop_name,
                            "declared iter_arg[" + std::to_string(i) + "]",
                            "yield value[" + std::to_string(i) + "]", op->span_);

          CheckTypeEquality(yield_type, return_type, loop_name, "yield value[" + std::to_string(i) + "]",
                            "return_var[" + std::to_string(i) + "]", op->span_);
        }
      }
    }
  }

  // Continue with default traversal
  IRVisitor::VisitLoopStmt_(op);
}

void TypeChecker::VisitStmt_(const IfStmtPtr& op) {
  if (!op) return;

  // Check condition must be ScalarType with BOOL dtype
  if (op->condition_ && op->condition_->GetType()) {
    CheckIsScalarType(op->condition_, "IfStmt condition", op->span_);
    CheckIsBoolCondition(op->condition_, "IfStmt condition", op->span_);
  }

  // Check type consistency only if return_vars is not empty
  if (!op->return_vars_.empty() && op->HasElse()) {
    const auto& then_yield = op->then_body_;
    const auto& else_yield = op->else_body_;
    if (then_yield && else_yield) {
      // Check type consistency between then yield and else yield
      size_t num_then_values = then_yield->yield_values_.size();
      size_t num_else_values = else_yield->yield_values_.size();
      size_t num_return_vars = op->return_vars_.size();

      if (num_then_values != num_else_values || num_then_values != num_return_vars) {
        std::ostringstream msg;
        msg << "IfStmt size mismatch: then yield=" << num_then_values << ", else yield=" << num_else_values
            << ", return_vars=" << num_return_vars;
        RecordError(typecheck::ErrorType::SIZE_MISMATCH, msg.str(), op->span_);
      } else {
        // Check type consistency for each index
        for (size_t i = 0; i < num_then_values; ++i) {
          const auto& then_value = then_yield->yield_values_[i];
          const auto& else_value = else_yield->yield_values_[i];
          const auto& return_var = op->return_vars_[i];

          if (!then_value || !else_value || !return_var) continue;

          auto then_type = then_value->GetType();
          auto else_type = else_value->GetType();
          auto return_type = return_var->GetType();

          if (!then_type || !else_type || !return_type) continue;

          CheckTypeEquality(then_type, else_type, "IfStmt", "then yield value[" + std::to_string(i) + "]",
                            "else yield value[" + std::to_string(i) + "]", op->span_);
          CheckTypeEquality(then_type, return_type, "IfStmt", "then yield value[" + std::to_string(i) + "]",
                            "return_var[" + std::to_string(i) + "]", op->span_);
        }
      }
    }
  }

  // Continue with default traversal
  IRVisitor::VisitStmt_(op);
}

}  // namespace

/**
 * @brief Type check property verifier for use with PropertyVerifierRegistry
 */
class TypeCheckPropertyVerifierImpl : public PropertyVerifier {
 public:
  [[nodiscard]] std::string GetName() const override { return "TypeCheck"; }

  void Verify(const ProgramPtr& program, std::vector<Diagnostic>& diagnostics) override {
    if (!program) {
      return;
    }

    for (const auto& [global_var, func] : program->functions_) {
      if (!func) {
        continue;
      }

      // Create type checker and run checking
      TypeChecker checker(diagnostics, program);
      checker.VisitFunction(func);
    }
  }
};

namespace {
/// One run of the handle walk, shared by both entry points so they cannot classify differently.
std::pair<std::unordered_set<const Var*>, std::vector<Diagnostic>> RunAsyncHandleChecker(
    const StmtPtr& body) {
  std::vector<Diagnostic> diagnostics;
  AsyncHandleChecker checker(body, diagnostics);
  checker.VisitStmt(body);
  return {std::move(checker.deferred_transfers), std::move(diagnostics)};
}
}  // namespace

EventTransferClassification ClassifyEventTransfers(const StmtPtr& body) {
  auto [deferred, diagnostics] = RunAsyncHandleChecker(body);
  return {std::move(deferred), diagnostics.empty()};
}

std::unordered_set<const Var*> CollectDeferredEventTransfers(const StmtPtr& body) {
  auto [deferred, diagnostics] = RunAsyncHandleChecker(body);
  if (!diagnostics.empty()) {
    const auto& diag = diagnostics.front();
    // Automatic property verification is optional. A standalone pass or a
    // pipeline with verification disabled can still see an invalid user pair.
    CHECK_SPAN(false, diag.span) << diag.message;
  }
  return std::move(deferred);
}

PropertyVerifierPtr CreateAsyncHandleProvenanceVerifier() {
  return std::make_shared<AsyncHandleProvenanceVerifier>();
}

// Factory function for creating TypeCheck property verifier
PropertyVerifierPtr CreateTypeCheckPropertyVerifier() {
  return std::make_shared<TypeCheckPropertyVerifierImpl>();
}

}  // namespace ir
}  // namespace pypto
