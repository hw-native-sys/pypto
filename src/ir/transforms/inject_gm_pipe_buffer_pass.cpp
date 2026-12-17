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

/**
 * @file inject_gm_pipe_buffer_pass.cpp
 * @brief Inject the __gm_pipe_buffer workspace parameter for cross-core pipes on backends
 *        that route slot data through GM, and per-dispatch A5 URMA Scatter descriptor scratch.
 *
 * On 910, cross-core tpush/tpop rides through a shared GM buffer instead of a
 * direct inter-core fabric. This pass runs after ExpandMixedKernel has split
 * mixed InCore functions into AIC/AIV pairs, and:
 *
 *   1. Finds every function that issues initialize_pipe ops.
 *   2. Adds a fresh __gm_pipe_buffer Out-tensor parameter to each, propagating
 *      the parameter upward through callers except Graph and Orchestration,
 *      which instead get a per-call-site placeholder tensor.create. Codegen
 *      owns the real hardware workspace size and per-pipe offsets.
 *
 * For A5 URMA transfers, the backend supplies the exact size of the sender slots.
 * Orchestration allocates that tensor before each dispatch. MIX members share
 * the same argument layout and select their slot by physical sender ID.
 */

#include <any>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/ascend/ascend_urma_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "src/ir/op/distributed/async_transfer.h"
#include "src/ir/transforms/utils/async_completion.h"
#include "src/ir/transforms/utils/writeback_rewriter.h"

namespace pypto {
namespace ir {

namespace {

const auto& FlattenBody = transform_utils::FlattenToStmts;

/// Well-known parameter name for the GM slot buffer.
constexpr const char* kGMPipeBufferName = "__gm_pipe_buffer";

struct ScratchSpec {
  const char* param;
  const char* prefix;
  int64_t elements;
  DataType dtype;
  std::function<bool(const CallPtr&)> matches;
};
const ScratchSpec kPipeScratch{kGMPipeBufferName, "gm_pipe_buffer_", 1, DataType::FP32,
                               op_predicates::IsTilePipeInitializer};

// Bind the user's existing UB allocation to every RDMA submit before memory
// planning. No allocation or session is synthesized. Resolve once per function
// so session aliases and repeated submissions retain linear analysis cost.
class SessionScratchBinder : public IRMutator {
 public:
  explicit SessionScratchBinder(const FunctionPtr& func)
      : definitions_(func->body_), incore_(IsInCoreType(func->func_type_)) {}

 private:
  ExprPtr VisitExpr_(const CallPtr& op) override {
    auto call = As<Call>(IRMutator::VisitExpr_(op));
    if (IsOp(call, "pld.system.make_session") &&
        call->GetKwarg<int>("engine", 0) == static_cast<int>(CommEngine::kRDMA)) {
      CHECK_SPAN(incore_, call->span_) << "RDMA sessions require InCore execution";
      const auto scratch = As<TileType>(call->args_[1]->GetType());
      CHECK_SPAN(scratch && scratch->GetMemorySpace() == MemorySpace::Vec, call->span_)
          << "RDMA make_session scratch must be a UINT8 Vec tile [1, 512]";
    }
    if (!IsOp(call, "pld.tile.put_async") && !IsOp(call, "pld.tile.get_async")) return call;
    const auto builder = As<Call>(definitions_.Resolve(op->args_[3]).value);
    if (!builder || builder->GetKwarg<int>("engine", 0) != static_cast<int>(CommEngine::kRDMA)) return call;
    INTERNAL_CHECK_SPAN(builder->args_.size() == 2, call->span_)
        << "RDMA make_session requires explicit scratch";
    auto args = call->args_;
    if (args.size() == 4) {
      args.push_back(builder->args_[1]);
    } else {
      args[4] = builder->args_[1];
    }
    return std::make_shared<Call>(call->op_, std::move(args), call->kwargs_, call->attrs_, call->GetType(),
                                  call->span_);
  }
  AsyncHandleDefinitions definitions_;
  bool incore_;
};

class UrmaTransferFinder : public IRVisitor {
 public:
  UrmaTransferFinder(const FunctionPtr& func, std::unordered_set<const Call*>& calls)
      : definitions_(func->body_), calls_(calls) {}

 private:
  void VisitExpr_(const CallPtr& op) override {
    if (IsAsyncEventTransfer(op)) {
      const auto builder = As<Call>(definitions_.Resolve(op->args_[3]).value);
      if (builder && builder->GetKwarg<int>("engine", 0) == static_cast<int>(CommEngine::kURMA)) {
        calls_.insert(op.get());
      }
    }
    IRVisitor::VisitExpr_(op);
  }
  AsyncHandleDefinitions definitions_;
  std::unordered_set<const Call*>& calls_;
};

class ScratchUseFinder : public IRVisitor {
 public:
  explicit ScratchUseFinder(const ScratchSpec& scratch) : scratch_(scratch) {}
  bool found = false;

 private:
  void VisitExpr_(const CallPtr& call) override {
    found |= scratch_.matches(call);
    if (!found) IRVisitor::VisitExpr_(call);
  }
  const ScratchSpec& scratch_;
};

bool HasScratchParam(const FunctionPtr& func, const ScratchSpec& scratch) {
  for (const auto& param : func->params_) {
    if (param->name_hint_ == scratch.param) return true;
  }
  return false;
}

OpPtr GetCallLikeOpFromStmt(const StmtPtr& stmt) {
  ExprPtr expr;
  if (auto assign = std::dynamic_pointer_cast<const AssignStmt>(stmt)) {
    expr = assign->value_;
  } else if (auto eval = std::dynamic_pointer_cast<const EvalStmt>(stmt)) {
    expr = eval->expr_;
  }
  if (auto call = As<Call>(expr)) return call->op_;
  if (auto submit = As<Submit>(expr)) return submit->op_;
  return nullptr;
}

void BuildCallGraphFromFunctions(const std::vector<FunctionPtr>& functions,
                                 std::unordered_map<std::string, std::unordered_set<std::string>>& callers,
                                 std::unordered_map<std::string, std::unordered_set<std::string>>& callees) {
  std::unordered_set<std::string> func_names;
  for (const auto& func : functions) func_names.insert(func->name_);
  for (const auto& func : functions) {
    std::function<void(const std::vector<StmtPtr>&)> walk = [&](const std::vector<StmtPtr>& stmts) {
      for (const auto& stmt : stmts) {
        if (auto op = GetCallLikeOpFromStmt(stmt)) {
          auto gv = std::dynamic_pointer_cast<const GlobalVar>(op);
          if (gv && func_names.count(gv->name_)) {
            callees[func->name_].insert(gv->name_);
            callers[gv->name_].insert(func->name_);
          }
        }
        if (auto control = As<ControlFlowStmt>(stmt)) {
          control->ForEachBody([&](const ControlFlowBodyPtr& body) { walk(body->stmts_->stmts_); });
        } else if (auto scope = std::dynamic_pointer_cast<const ScopeStmt>(stmt)) {
          walk(FlattenBody(scope->body_));
        }
      }
    };
    if (func->body_) walk(FlattenBody(func->body_));
  }
}

// Keep all old writable indices stable, including for URMA. CommCtx arguments
// are a separately materialized suffix and must stay at the end.
struct ScratchBinding {
  VarPtr param;
  std::ptrdiff_t position;
  bool writeback;
};
using ScratchBindings = std::unordered_map<std::string, ScratchBinding>;

ScratchBinding AddScratchParam(FunctionPtr& func, const ScratchSpec& scratch) {
  auto type = std::make_shared<TensorType>(std::vector<int64_t>{scratch.elements}, scratch.dtype,
                                           std::nullopt, std::nullopt);
  auto param = std::make_shared<Var>(scratch.param, type, func->span_);
  const auto position =
      static_cast<std::ptrdiff_t>(func->params_.size() - transform_utils::TrailingCommCtxParamCount(func));
  auto result = MutableCopy(func);
  result->params_.insert(result->params_.begin() + position, param);
  result->param_directions_.insert(result->param_directions_.begin() + position, ParamDirection::Out);
  const bool writeback = !func->return_types_.empty();
  // A single pl.Tuple declaration and N flat results both describe N
  // writeback slots. Make the extended signature explicit in both cases.
  if (func->return_types_.size() == 1) {
    if (auto tuple = As<TupleType>(func->return_types_.front())) result->return_types_ = tuple->types_;
  }
  if (writeback) result->return_types_.push_back(type);
  func = result;
  return {param, position, writeback};
}

CallPtr CreateScratchTensor(const ScratchSpec& scratch, const Span& span) {
  auto shape_elem = std::make_shared<ConstInt>(scratch.elements, DataType::INDEX, span);
  auto shape_tuple = std::make_shared<MakeTuple>(std::vector<ExprPtr>{shape_elem}, span);
  return OpRegistry::GetInstance().Create("tensor.create", {shape_tuple},
                                          {{"dtype", std::any(scratch.dtype)},
                                           {"layout", std::any(TensorLayout::ND)},
                                           {"manual_dep", std::any(true)}},
                                          span);
}

// The same rewrite handles forwarding inside a Group and per-launch allocation
// in Graph/Orchestration. The input is SSA with normalized statement bodies.
class ScratchRewriter : public WritebackRewriter {
 public:
  ScratchRewriter(const ScratchSpec& scratch, const ScratchBindings& bindings, const FunctionPtr& func)
      : scratch_(scratch), bindings_(bindings), flat_returns_(func->return_types_.size() > 1) {
    auto it = bindings.find(func->name_);
    if (it != bindings.end()) {
      param_ = it->second.param;
      writeback_ = it->second.writeback;
    }
  }

 protected:
  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    auto stmt = IRMutator::VisitStmt_(op);
    auto assign = As<AssignStmt>(stmt);
    std::vector<StmtPtr> prefix;
    auto value = RewriteLaunch(assign->value_, prefix);
    if (value == assign->value_) return stmt;

    auto var = assign->var_;
    if (value->GetType() != assign->value_->GetType()) {
      auto types = As<TupleType>(value->GetType());
      std::vector<int> slots(types ? types->types_.size() - (As<Submit>(value) ? 2 : 1) : 0);
      std::iota(slots.begin(), slots.end(), 0);
      value = BindResult(var, value, std::move(slots), prefix);
      if (!value) return SeqStmts::Flatten(std::move(prefix), op->span_);
    }
    auto updated = MutableCopy(assign);
    updated->value_ = value;
    prefix.push_back(updated);
    return SeqStmts::Flatten(std::move(prefix), op->span_);
  }

  StmtPtr VisitStmt_(const EvalStmtPtr& op) override {
    auto stmt = IRMutator::VisitStmt_(op);
    auto eval = As<EvalStmt>(stmt);
    std::vector<StmtPtr> prefix;
    auto value = RewriteLaunch(eval->expr_, prefix);
    if (value == eval->expr_) return stmt;
    auto updated = MutableCopy(eval);
    updated->expr_ = value;
    prefix.push_back(updated);
    return SeqStmts::Flatten(std::move(prefix), op->span_);
  }

  StmtPtr VisitStmt_(const ReturnStmtPtr& op) override {
    auto stmt = IRMutator::VisitStmt_(op);
    if (!writeback_ && stmt == op) return stmt;
    auto updated = MutableCopy(As<ReturnStmt>(stmt));
    auto& values = updated->value_;
    if (writeback_ || flat_returns_) FlattenResults(values, op->span_);
    if (writeback_) values.push_back(param_);
    return updated;
  }

 private:
  ExprPtr RewriteLaunch(const ExprPtr& value, std::vector<StmtPtr>& prefix) {
    auto call = As<Call>(value);
    auto submit = As<Submit>(value);
    if (!call && !submit) return value;
    auto gv = As<GlobalVar>(call ? call->op_ : submit->op_);
    auto it = gv ? bindings_.find(gv->name_) : bindings_.end();
    if (it == bindings_.end()) return value;
    const auto& binding = it->second;
    const auto& span = value->span_;
    VarPtr workspace = param_;
    if (!workspace) {
      workspace =
          std::make_shared<Var>(scratch_.prefix + std::to_string(counter_++), binding.param->GetType(), span);
      prefix.push_back(std::make_shared<AssignStmt>(workspace, CreateScratchTensor(scratch_, span), span));
    }
    auto args = call ? call->args_ : submit->args_;
    auto attrs = call ? call->attrs_ : submit->attrs_;
    INTERNAL_CHECK_SPAN(binding.position <= static_cast<std::ptrdiff_t>(args.size()), span)
        << "Missing arguments for workspace injection into " << gv->name_;
    args.insert(args.begin() + binding.position, workspace);
    for (auto iter = attrs.begin(); iter != attrs.end();) {
      auto& [key, attr] = *iter;
      if (key == kAttrArgDirections) {
        auto& dirs = std::any_cast<std::vector<ArgDirection>&>(attr);
        // An explicit empty list requests inference. DeriveCallDirections
        // only infers directions when the attribute is absent.
        if (dirs.empty()) {
          iter = attrs.erase(iter);
          continue;
        }
        dirs.insert(dirs.begin() + binding.position, ArgDirection::OutputExisting);
      } else if (key == kAttrArgDirectionOverrides) {
        for (auto& index : std::any_cast<std::vector<int32_t>&>(attr)) {
          if (index >= binding.position) ++index;
        }
      }
      ++iter;
    }

    auto type = value->GetType();
    if (binding.writeback) {
      // Preserve caller-local shape symbols and the trailing completion handle.
      auto tuple = As<TupleType>(type);
      auto types = tuple ? tuple->types_ : std::vector<TypePtr>{type};
      INTERNAL_CHECK_SPAN(!submit || types.size() >= 2, span) << "Missing Submit writeback or task ID";
      if (submit) {
        types.pop_back();  // MakeCallResultType appends the task ID after all writebacks.
        if (types.size() == 1) {
          if (auto packed = As<TupleType>(types.front())) types = packed->types_;
        }
      }
      types.push_back(workspace->GetType());
      type = MakeCallResultType(types, submit != nullptr);
    }
    if (submit) {
      return std::make_shared<Submit>(submit->op_, std::move(args), submit->deps_, submit->kwargs_,
                                      std::move(attrs), type, span, submit->core_num_, submit->sync_start_,
                                      submit->allow_early_resolve_, submit->predicate_);
    }
    return std::make_shared<Call>(call->op_, std::move(args), call->kwargs_, std::move(attrs), type, span);
  }

  const ScratchSpec& scratch_;
  const ScratchBindings& bindings_;
  bool flat_returns_;
  bool writeback_ = false;
  VarPtr param_;
  int counter_ = 0;
};

bool InjectScratchInPlace(std::vector<FunctionPtr>& functions, const ScratchSpec& scratch) {
  std::unordered_map<std::string, FunctionPtr*> func_by_name;
  for (auto& func : functions) func_by_name[func->name_] = &func;

  std::unordered_map<std::string, std::unordered_set<std::string>> callers, callees;

  std::unordered_set<std::string> scratch_funcs;
  for (const auto& func : functions) {
    ScratchUseFinder finder(scratch);
    if (func->body_ && !HasScratchParam(func, scratch)) finder.VisitStmt(func->body_);
    if (finder.found) {
      scratch_funcs.insert(func->name_);
    }
  }
  if (scratch_funcs.empty()) return false;
  BuildCallGraphFromFunctions(functions, callers, callees);

  // Propagate upward, stopping at Orchestration boundaries (they materialize
  // the buffer locally instead of taking it as a parameter).
  std::unordered_set<std::string> needs_gm_param = scratch_funcs;
  std::unordered_set<std::string> orch_needs_tensor_create;
  std::vector<std::string> worklist(scratch_funcs.begin(), scratch_funcs.end());
  while (!worklist.empty()) {
    std::string name = worklist.back();
    worklist.pop_back();
    // MIX members unpack one shared tensor/scalar payload. Adding a tensor to
    // just the submitting AIV would shift the scalar slots seen by its siblings.
    if ((*func_by_name.at(name))->func_type_ == FunctionType::Group) {
      for (const auto& member : callees[name]) {
        if (needs_gm_param.insert(member).second) worklist.push_back(member);
      }
    }
    auto it = callers.find(name);
    if (it == callers.end()) continue;
    for (const auto& caller_name : it->second) {
      auto fit = func_by_name.find(caller_name);
      if (fit == func_by_name.end()) continue;
      if (IsOrchestrationLike((*fit->second)->func_type_)) {
        orch_needs_tensor_create.insert(caller_name);
      } else {
        if (needs_gm_param.insert(caller_name).second) worklist.push_back(caller_name);
      }
    }
  }

  ScratchBindings bindings;
  for (auto& func : functions) {
    if (needs_gm_param.count(func->name_) && !HasScratchParam(func, scratch)) {
      auto binding = AddScratchParam(func, scratch);
      bindings.emplace(func->name_, std::move(binding));
    }
  }
  for (auto& func : functions) {
    if (!func->body_ ||
        (!needs_gm_param.count(func->name_) && !orch_needs_tensor_create.count(func->name_))) {
      continue;
    }
    ScratchRewriter rewriter(scratch, bindings, func);
    auto updated = MutableCopy(func);
    updated->body_ = rewriter.VisitStmt(func->body_);
    func = updated;
  }
  return true;
}

}  // namespace

namespace pass {

Pass InjectGMPipeBuffer() {
  auto pass_func = [](const ProgramPtr& program) -> ProgramPtr {
    if (!backend::BackendConfig::IsConfigured()) {
      return program;
    }
    std::vector<FunctionPtr> functions;
    functions.reserve(program->functions_.size());
    for (const auto& [gvar, func] : program->functions_) {
      functions.push_back(func);
    }
    const auto* backend = PassContext::CurrentBackend();
    const auto* cc = backend->GetExtension<backend::AscendCrossCoreSpec>();
    const auto* urma = backend->GetExtension<backend::AscendUrmaSpec>();
    bool changed = false;
    for (auto& func : functions) {
      if (!func->body_) continue;
      auto body = SessionScratchBinder(func).VisitStmt(func->body_);
      if (body != func->body_) {
        auto updated = MutableCopy(func);
        updated->body_ = std::move(body);
        func = std::move(updated);
        changed = true;
      }
    }
    changed |= cc && cc->requires_gm_pipe_buffer && InjectScratchInPlace(functions, kPipeScratch);
    const auto bytes = urma ? urma->scatter_scratch_bytes : 0;
    if (bytes > 0) {
      std::unordered_set<const Call*> urma_calls;
      for (const auto& func : functions) {
        if (func->body_) UrmaTransferFinder(func, urma_calls).VisitStmt(func->body_);
      }
      changed |= InjectScratchInPlace(functions, {backend::kUrmaScatterScratchParam, "urma_scatter_scratch_",
                                                  bytes, DataType::UINT8, [&urma_calls](const CallPtr& op) {
                                                    // One shared scratch serves both directions: the slot is
                                                    // per physical AIV and a Gather pair fits the same
                                                    // 64-byte line.
                                                    return urma_calls.count(op.get()) != 0;
                                                  }});
    }
    if (!changed) return program;
    return std::make_shared<Program>(functions, program->name_, program->span_);
  };

  return CreateProgramPass(pass_func, "InjectGMPipeBuffer", kInjectGMPipeBufferProperties);
}

}  // namespace pass

}  // namespace ir
}  // namespace pypto
