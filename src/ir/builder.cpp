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

#include "pypto/ir/builder.h"

#include <algorithm>
#include <any>
#include <cstdint>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/utils/unroll_loops.h"
#include "pypto/ir/type.h"
#include "pypto/ir/verifier/reg_scope.h"

namespace pypto {
namespace ir {

// ========== IRBuilder Implementation ==========

IRBuilder::IRBuilder() = default;

// ========== Function Building ==========

void IRBuilder::BeginFunction(const std::string& name, const Span& span, FunctionType type,
                              std::optional<Level> level, std::optional<Role> role,
                              std::vector<std::pair<std::string, std::any>> attrs,
                              bool requires_runtime_binding, FunctionIRStage ir_stage) {
  if (InFunction()) {
    throw pypto::RuntimeError("Cannot begin function '" + name + "': already inside function '" +
                              static_cast<FunctionContext*>(CurrentContext())->GetName() + "' at " +
                              CurrentContext()->GetBeginSpan().to_string());
  }

  context_stack_.push_back(std::make_unique<FunctionContext>(name, span, type, level, role, std::move(attrs),
                                                             requires_runtime_binding, ir_stage));
}

VarPtr IRBuilder::FuncArg(const std::string& name, const TypePtr& type, const Span& span,
                          ParamDirection direction) {
  ValidateInFunction("FuncArg");

  auto var = std::make_shared<ir::Var>(name, type, span);
  static_cast<FunctionContext*>(CurrentContext())->AddParam(var, direction);
  return var;
}

void IRBuilder::ReturnType(const TypePtr& type) {
  ValidateInFunction("ReturnType");
  static_cast<FunctionContext*>(CurrentContext())->AddReturnType(type);
}

void IRBuilder::AddFunctionAttrs(const std::vector<std::pair<std::string, std::any>>& attrs) {
  ValidateInFunction("AddFunctionAttrs");
  auto* func_ctx = static_cast<FunctionContext*>(CurrentContext());
  // Bind the key to a named local rather than destructuring in the loop: a
  // structured binding cannot be captured by a lambda before C++20.
  for (const auto& entry : attrs) {
    const std::string& key = entry.first;
    const auto& existing = func_ctx->GetAttrs();
    // A duplicate key is a user error: the same attribute declared twice (two
    // pl.func_attr calls, or pl.func_attr plus a decorator attrs=). Attrs are
    // unique-keyed, so silently keeping one of the two would make which value
    // wins an artifact of parse order.
    CHECK(std::none_of(existing.begin(), existing.end(), [&key](const auto& kv) { return kv.first == key; }))
        << "Duplicate function attribute '" << key << "' in function '" << func_ctx->GetName()
        << "'. Each attribute may be declared only once.";
    func_ctx->AddAttr(key, entry.second);
  }
}

FunctionPtr IRBuilder::EndFunction(const Span& end_span) {
  ValidateInFunction("EndFunction");

  auto* func_ctx = static_cast<FunctionContext*>(CurrentContext());

  // Build body from accumulated statements
  const auto& stmts = func_ctx->GetStmts();
  StmtPtr body = (stmts.size() == 1) ? stmts[0] : std::make_shared<SeqStmts>(stmts, end_span);

  body = transform_utils::PrepareUnrolledBranchBindings(body);

  // Combine begin and end spans
  const Span& begin_span = func_ctx->GetBeginSpan();
  Span combined_span(begin_span.filename_, begin_span.begin_line_, begin_span.begin_column_,
                     end_span.begin_line_, end_span.begin_column_);

  // Create function
  auto func = std::make_shared<Function>(
      func_ctx->GetName(), func_ctx->GetParams(), func_ctx->GetParamDirections(), func_ctx->GetReturnTypes(),
      body, combined_span, func_ctx->GetFuncType(), func_ctx->GetLevel(), func_ctx->GetRole(),
      func_ctx->GetAttrs(), func_ctx->GetRequiresRuntimeBinding(), func_ctx->GetIRStage());

  CheckRegScopes(func);

  // Pop context
  context_stack_.pop_back();

  return func;
}

// ========== For Loop Building ==========

void IRBuilder::BeginForLoop(const VarPtr& loop_var, const ExprPtr& start, const ExprPtr& stop,
                             const ExprPtr& step, const Span& span, ForKind kind,
                             std::vector<std::pair<std::string, std::any>> attrs, HardwareLoopPolicy policy) {
  CheckBeforeStatement(span);
  CHECK_SPAN(policy == HardwareLoopPolicy::Auto || kind == ForKind::Sequential, span)
      << "HardwareLoopPolicy.Require requires Sequential ForKind";
  if (context_stack_.empty()) {
    throw pypto::RuntimeError("Cannot begin for loop: not inside a function or another valid context at " +
                              span.to_string());
  }
  CHECK_SPAN(CurrentContext()->GetType() != BuildContext::Type::PROGRAM, span)
      << "Cannot begin for loop directly in a program context";

  context_stack_.push_back(
      std::make_unique<ForLoopContext>(loop_var, start, stop, step, span, kind, std::move(attrs), policy));
}

void IRBuilder::AddIterArg(const IterArgPtr& iter_arg) {
  ValidateInLoop("AddIterArg");
  static_cast<ForLoopContext*>(CurrentContext())->AddIterArg(iter_arg);
}

void IRBuilder::AddReturnVar(const VarPtr& var) {
  ValidateInLoop("AddReturnVar");
  static_cast<ForLoopContext*>(CurrentContext())->AddReturnVar(var);
}

StmtPtr IRBuilder::EndForLoop(const Span& end_span) {
  ValidateInLoop("EndForLoop");

  auto context = std::move(context_stack_.back());
  context_stack_.pop_back();
  auto* loop_ctx = static_cast<ForLoopContext*>(context.get());

  auto body = loop_ctx->yield_.Build(loop_ctx->GetStmts(), end_span);

  // Combine begin and end spans
  const Span& begin_span = loop_ctx->GetBeginSpan();
  Span combined_span(begin_span.filename_, begin_span.begin_line_, begin_span.begin_column_,
                     end_span.begin_line_, end_span.begin_column_);

  // Create for statement
  auto for_stmt = std::make_shared<ForStmt>(
      loop_ctx->GetLoopVar(), loop_ctx->GetStart(), loop_ctx->GetStop(), loop_ctx->GetStep(),
      loop_ctx->GetIterArgs(), body, loop_ctx->GetReturnVars(), combined_span, loop_ctx->GetKind(),
      loop_ctx->GetAttrs(), std::vector<std::string>{}, loop_ctx->GetPolicy());

  // Emit to parent context if it exists
  if (!context_stack_.empty()) {
    ApplyPendingLeadingComments(for_stmt);
    CurrentContext()->AddStmt(for_stmt);
  }

  return for_stmt;
}

// ========== While Loop Building ==========

void IRBuilder::BeginWhileLoop(const ExprPtr& condition, const Span& span) {
  CheckBeforeStatement(span);
  if (context_stack_.empty()) {
    throw pypto::RuntimeError("Cannot begin while loop: not inside a function or another valid context at " +
                              span.to_string());
  }
  CHECK_SPAN(CurrentContext()->GetType() != BuildContext::Type::PROGRAM, span)
      << "Cannot begin while loop directly in a program context";

  context_stack_.push_back(std::make_unique<WhileLoopContext>(condition, span));
}

void IRBuilder::AddWhileIterArg(const IterArgPtr& iter_arg) {
  ValidateInWhileLoop("AddWhileIterArg");
  static_cast<WhileLoopContext*>(CurrentContext())->AddIterArg(iter_arg);
}

void IRBuilder::AddWhileReturnVar(const VarPtr& var) {
  ValidateInWhileLoop("AddWhileReturnVar");
  static_cast<WhileLoopContext*>(CurrentContext())->AddReturnVar(var);
}

void IRBuilder::SetWhileLoopCondition(const ExprPtr& condition) {
  ValidateInWhileLoop("SetWhileLoopCondition");
  static_cast<WhileLoopContext*>(CurrentContext())->SetCondition(condition);
}

StmtPtr IRBuilder::EndWhileLoop(const Span& end_span) {
  ValidateInWhileLoop("EndWhileLoop");

  auto context = std::move(context_stack_.back());
  context_stack_.pop_back();
  auto* loop_ctx = static_cast<WhileLoopContext*>(context.get());

  auto body = loop_ctx->yield_.Build(loop_ctx->GetStmts(), end_span);

  // Combine begin and end spans
  const Span& begin_span = loop_ctx->GetBeginSpan();
  Span combined_span(begin_span.filename_, begin_span.begin_line_, begin_span.begin_column_,
                     end_span.begin_line_, end_span.begin_column_);

  // Create while statement
  auto while_stmt = std::make_shared<WhileStmt>(loop_ctx->GetCondition(), loop_ctx->GetIterArgs(), body,
                                                loop_ctx->GetReturnVars(), combined_span);

  // Emit to parent context if it exists
  if (!context_stack_.empty()) {
    ApplyPendingLeadingComments(while_stmt);
    CurrentContext()->AddStmt(while_stmt);
  }

  return while_stmt;
}

// ========== If Statement Building ==========

void IRBuilder::BeginIf(const ExprPtr& condition, const Span& span) {
  CheckBeforeStatement(span);
  CHECK(!context_stack_.empty())
      << "Cannot begin if statement: not inside a function or another valid context at " << span.to_string();
  CHECK_SPAN(CurrentContext()->GetType() != BuildContext::Type::PROGRAM, span)
      << "Cannot begin if statement directly in a program context";
  context_stack_.push_back(std::make_unique<IfStmtContext>(condition, span));
}

void IRBuilder::BeginElse(const Span& span) {
  ValidateInIf("BeginElse");

  auto* if_ctx = static_cast<IfStmtContext*>(CurrentContext());
  CHECK(!if_ctx->InElseBranch()) << "Cannot begin else branch: already in else branch at "
                                 << span.to_string();

  if_ctx->BeginElseBranch();
}

void IRBuilder::AddIfReturnVar(const VarPtr& var) {
  ValidateInIf("AddIfReturnVar");
  static_cast<IfStmtContext*>(CurrentContext())->AddReturnVar(var);
}

StmtPtr IRBuilder::EndIf(const Span& end_span) {
  ValidateInIf("EndIf");

  auto context = std::move(context_stack_.back());
  context_stack_.pop_back();
  auto* if_ctx = static_cast<IfStmtContext*>(context.get());

  auto then_body = if_ctx->then_yield_.Build(if_ctx->GetStmts(), end_span);
  auto else_body = if_ctx->else_yield_.Build(if_ctx->GetElseStmts(), end_span);

  // Combine begin and end spans
  const Span& begin_span = if_ctx->GetBeginSpan();
  Span combined_span(begin_span.filename_, begin_span.begin_line_, begin_span.begin_column_,
                     end_span.begin_line_, end_span.begin_column_);

  // Create if statement
  auto if_stmt = std::make_shared<IfStmt>(if_ctx->GetCondition(), then_body, else_body,
                                          if_ctx->GetReturnVars(), combined_span);

  // Emit to parent context if it exists
  if (!context_stack_.empty()) {
    ApplyPendingLeadingComments(if_stmt);
    CurrentContext()->AddStmt(if_stmt);
  }

  return if_stmt;
}

void IRBuilder::BeginSimtScope(const std::vector<ExprPtr>& block_dims, const Span& span) {
  CheckBeforeStatement(span);
  CHECK(!context_stack_.empty()) << "SIMT scope requires an enclosing function";
  context_stack_.push_back(std::make_unique<SimtScopeContext>(block_dims, span));
}

StmtPtr IRBuilder::EndSimtScope(const Span& end_span, const std::vector<VarPtr>& private_scalars) {
  CHECK(!context_stack_.empty() && CurrentContext()->GetType() == BuildContext::Type::SIMT_SCOPE)
      << "EndSimtScope requires an open SIMT scope";
  const auto* context = static_cast<SimtScopeContext*>(CurrentContext());
  const auto& stmts = context->GetStmts();
  StmtPtr body = stmts.size() == 1 ? stmts[0] : std::make_shared<SeqStmts>(stmts, end_span);
  const auto& begin = context->GetBeginSpan();
  Span span(begin.filename_, begin.begin_line_, begin.begin_column_, end_span.begin_line_,
            end_span.begin_column_);
  auto scope = std::make_shared<SimtScopeStmt>(context->GetBlockDims(), body, span, private_scalars);
  context_stack_.pop_back();
  ApplyPendingLeadingComments(scope);
  if (!context_stack_.empty()) CurrentContext()->AddStmt(scope);
  return scope;
}

void IRBuilder::BeginRegScope(const Span& span, bool auto_sync) {
  BeginScope(ScopeKind::Reg, span, std::nullopt, std::nullopt, std::nullopt, "", nullptr, std::nullopt,
             std::nullopt, {{"auto_sync", auto_sync}});
}

void IRBuilder::EmitRegMemBar(const std::string& kind, const Span& span) {
  bool inside = false;
  for (const auto& context : context_stack_) {
    if (context->GetType() == BuildContext::Type::SCOPE &&
        static_cast<ScopeContext*>(context.get())->GetScopeKind() == ScopeKind::Reg) {
      inside = true;
      break;
    }
  }
  CHECK_SPAN(inside, span) << "EmitRegMemBar requires RegScope";
  auto call = OpRegistry::GetInstance().Create("reg.mem_bar", {}, {{"kind", kind}}, span);
  Emit(std::make_shared<EvalStmt>(call, span));
}

StmtPtr IRBuilder::EndRegScope(const Span& span) {
  CHECK(!context_stack_.empty() && CurrentContext()->GetType() == BuildContext::Type::SCOPE &&
        static_cast<ScopeContext*>(CurrentContext())->GetScopeKind() == ScopeKind::Reg)
      << "EndRegScope requires an open RegScope";
  return EndScope(span);
}

VarPtr IRBuilder::EmitReg(const std::string& name, const std::string& op_name,
                          const std::vector<ExprPtr>& args,
                          const std::vector<std::pair<std::string, std::any>>& kwargs, const Span& span) {
  CHECK(op_name.rfind("reg.", 0) == 0) << "EmitReg expects a reg operation";
  CHECK(!IsOp(OpRegistry::GetInstance().GetOp(op_name), "reg.mem_bar"))
      << "reg.mem_bar is statement-only; use EmitRegMemBar";
  bool inside = false;
  for (const auto& context : context_stack_) {
    if (context->GetType() == BuildContext::Type::SCOPE &&
        static_cast<ScopeContext*>(context.get())->GetScopeKind() == ScopeKind::Reg) {
      inside = true;
    }
  }
  CHECK_SPAN(inside, span) << "EmitReg requires RegScope";
  // The registry normalizes defaults for both Builder and raw IR calls.
  const auto op = OpRegistry::GetInstance().GetOp(op_name);
  auto has_kwarg = [&kwargs](const std::string& key) {
    return std::any_of(kwargs.begin(), kwargs.end(), [&key](const auto& item) { return item.first == key; });
  };
  auto call = OpRegistry::GetInstance().Create(op_name, args, kwargs, span);
  auto var = Var(name, call->GetType(), span);
  // The DSL treats a same-dtype conversion without modifiers as a no-op and
  // returns its operand. Preserve that canonical form for raw builder users.
  bool no_op_convert = false;
  if (IsOp(op, "reg.convert") && args.size() == 1 && !has_kwarg("rounding") && !has_kwarg("saturate")) {
    auto source = std::dynamic_pointer_cast<const RegType>(args[0]->GetType());
    const DataType* dtype = nullptr;
    for (const auto& [key, value] : kwargs) {
      if (key == "dtype") dtype = std::any_cast<DataType>(&value);
    }
    no_op_convert =
        source && source->GetRegKind() == RegKind::VecReg && dtype && source->GetDType() == *dtype;
  }
  Emit(std::make_shared<AssignStmt>(var, no_op_convert ? args[0] : ExprPtr(call), span));
  return var;
}

VarPtr IRBuilder::EmitRegStore(const std::string& name, const ExprPtr& tile, const ExprPtr& offset,
                               const ExprPtr& value, const ExprPtr& mask, const Span& span,
                               std::optional<int> block_stride) {
  std::vector<ExprPtr> args{tile, offset, value};
  if (mask) args.push_back(mask);
  std::vector<std::pair<std::string, std::any>> kwargs;
  if (block_stride) kwargs.emplace_back("block_stride", *block_stride);
  return EmitReg(name, "reg.store", args, kwargs, span);
}

// ========== Scope Building ==========

void IRBuilder::BeginScope(ScopeKind scope_kind, const Span& span, std::optional<Level> level,
                           std::optional<Role> role, std::optional<SplitMode> split, std::string name_hint,
                           ExprPtr core_num, std::optional<bool> sync_start, std::optional<bool> manual,
                           std::vector<std::pair<std::string, std::any>> attrs) {
  CheckBeforeStatement(span);
  CHECK(!context_stack_.empty()) << "Cannot begin scope: not inside a function or another valid context at "
                                 << span.to_string();
  CHECK_SPAN(CurrentContext()->GetType() != BuildContext::Type::PROGRAM, span)
      << "Cannot begin scope directly in a program context";
  CHECK(scope_kind != ScopeKind::Hierarchy || level.has_value())
      << "Hierarchy scope requires a level at " << span.to_string();
  CHECK(scope_kind != ScopeKind::Runtime || manual.has_value())
      << "Runtime scope requires manual flag at " << span.to_string();
  CHECK(scope_kind != ScopeKind::SplitAiv || split.has_value())
      << "SplitAiv scope requires a split mode at " << span.to_string();
  CHECK(scope_kind != ScopeKind::Graph || !name_hint.empty())
      << "Graph scope requires a name (pl.graph(\"<name>\")) at " << span.to_string();
  context_stack_.push_back(std::make_unique<ScopeContext>(scope_kind, span, level, role, split,
                                                          std::move(name_hint), std::move(core_num),
                                                          sync_start, manual, std::move(attrs)));
}

StmtPtr IRBuilder::EndScope(const Span& end_span, std::vector<int64_t> devices,
                            std::vector<WindowBufferPtr> slots,
                            std::vector<std::pair<std::string, std::any>> extra_attrs,
                            std::vector<std::string> engines) {
  CHECK(!context_stack_.empty() && CurrentContext()->GetType() == BuildContext::Type::SCOPE)
      << "Cannot end scope: not inside a scope context at " << end_span.to_string();

  auto* scope_ctx = static_cast<ScopeContext*>(CurrentContext());

  // Build body
  const auto& stmts = scope_ctx->GetStmts();
  StmtPtr body = (stmts.size() == 1) ? stmts[0] : std::make_shared<SeqStmts>(stmts, end_span);

  // Combine spans
  const Span& begin_span = scope_ctx->GetBeginSpan();
  Span combined_span(begin_span.filename_, begin_span.begin_line_, begin_span.begin_column_,
                     end_span.begin_line_, end_span.begin_column_);

  auto scope_kind = scope_ctx->GetScopeKind();
  auto level = scope_ctx->GetLevel();
  auto role = scope_ctx->GetRole();
  auto split = scope_ctx->GetSplit();
  auto name_hint = scope_ctx->GetNameHint();
  auto core_num = scope_ctx->GetCoreNum();
  auto sync_start = scope_ctx->GetSyncStart();
  auto manual = scope_ctx->GetManual();
  auto attrs = scope_ctx->TakeAttrs();
  for (auto& attr : extra_attrs) attrs.push_back(std::move(attr));

  // Create scope statement before popping context so that if construction throws
  // (e.g. validation CHECK fails) the builder state stays consistent.
  // Dispatch on scope_kind to the matching derived class (issue #1047).
  ScopeStmtPtr scope_stmt;
  switch (scope_kind) {
    case ScopeKind::InCore:
      // The builder's ``split`` is optional only in the "caller did not pass one"
      // sense; the node itself has a single encoding of "no split" (issue #2205).
      scope_stmt = std::make_shared<const InCoreScopeStmt>(split.value_or(SplitMode::None),
                                                           std::move(name_hint), body, combined_span,
                                                           std::vector<std::string>{}, std::move(attrs));
      break;
    case ScopeKind::Cluster:
      scope_stmt = std::make_shared<const ClusterScopeStmt>(std::move(name_hint), body, combined_span,
                                                            std::vector<std::string>{}, std::move(attrs));
      break;
    case ScopeKind::Hierarchy:
      CHECK(level.has_value()) << "Hierarchy scope requires a level";
      scope_stmt =
          std::make_shared<const HierarchyScopeStmt>(*level, role, std::move(name_hint), body, combined_span,
                                                     std::vector<std::string>{}, std::move(attrs));
      break;
    case ScopeKind::Spmd:
      CHECK(core_num != nullptr) << "Spmd scope requires core_num";
      scope_stmt = std::make_shared<const SpmdScopeStmt>(core_num, sync_start.value_or(false),
                                                         std::move(name_hint), body, combined_span,
                                                         std::vector<std::string>{}, std::move(attrs));
      break;
    case ScopeKind::SplitAiv:
      CHECK(split.has_value()) << "SplitAiv scope requires a split mode (pl.split_aiv(..., mode=...)) at "
                               << combined_span.to_string();
      scope_stmt = std::make_shared<const SplitAivScopeStmt>(*split, /*count=*/2, std::move(name_hint), body,
                                                             combined_span, std::vector<std::string>{},
                                                             std::move(attrs));
      break;
    case ScopeKind::Runtime:
      CHECK(manual.has_value()) << "Runtime scope requires manual flag";
      scope_stmt = std::make_shared<const RuntimeScopeStmt>(
          *manual, std::move(name_hint), body, combined_span, std::vector<std::string>{}, std::move(attrs));
      break;
    case ScopeKind::Reg:
      scope_stmt = std::make_shared<const RegScopeStmt>(std::move(name_hint), body, combined_span,
                                                        std::vector<std::string>{}, std::move(attrs));
      break;
    case ScopeKind::Graph:
      // The region name becomes the outlined Graph function's name, which
      // codegen turns into the emitted symbol and hence the runtime's graph
      // key — so unlike the other scope kinds it cannot be auto-generated.
      CHECK(!name_hint.empty()) << "Graph scope requires a name (pl.graph(\"<name>\")) at "
                                << combined_span.to_string();
      scope_stmt = std::make_shared<const GraphScopeStmt>(std::move(name_hint), body, combined_span,
                                                          std::vector<std::string>{}, std::move(attrs));
      break;
    case ScopeKind::CommDomain:
      scope_stmt = std::make_shared<const CommDomainScopeStmt>(
          std::move(devices), std::move(slots), std::move(name_hint), body, combined_span,
          std::vector<std::string>{}, std::move(attrs), std::move(engines));
      break;
  }
  // Safety net: every ScopeKind value above must populate scope_stmt. The switch has
  // no default so adding a new ScopeKind without a case here will trip -Wswitch-enum;
  // this assertion guards the runtime path in case someone bypasses that warning.
  INTERNAL_CHECK(scope_stmt != nullptr) << "Unhandled ScopeKind in EndScope";
  context_stack_.pop_back();

  // Emit to parent context if it exists
  if (!context_stack_.empty()) {
    ApplyPendingLeadingComments(scope_stmt);
    CurrentContext()->AddStmt(scope_stmt);
  }

  return scope_stmt;
}

// ========== Program Building ==========
void IRBuilder::BeginProgram(const std::string& name, const Span& span) {
  // A program owns the outermost context. Reject invalid nesting before
  // changing the stack so callers can still close the existing context.
  CHECK_SPAN(context_stack_.empty(), span) << "BeginProgram requires an empty builder context";

  context_stack_.push_back(std::make_unique<ProgramContext>(name, span));
}

GlobalVarPtr IRBuilder::DeclareFunction(const std::string& func_name) {
  ValidateInProgram("DeclareFunction");
  return static_cast<ProgramContext*>(CurrentContext())->DeclareFunction(func_name);
}

GlobalVarPtr IRBuilder::GetGlobalVar(const std::string& func_name) {
  ValidateInProgram("GetGlobalVar");
  auto gvar = static_cast<ProgramContext*>(CurrentContext())->GetGlobalVar(func_name);
  if (!gvar) {
    throw pypto::RuntimeError("Function '" + func_name + "' not declared in current program");
  }
  return gvar;
}

void IRBuilder::AddFunction(const FunctionPtr& func) {
  ValidateInProgram("AddFunction");
  static_cast<ProgramContext*>(CurrentContext())->AddFunction(func);
}

ProgramPtr IRBuilder::EndProgram(const Span& end_span) {
  ValidateInProgram("EndProgram");

  auto* prog_ctx = static_cast<ProgramContext*>(CurrentContext());

  // Combine begin and end spans
  const Span& begin_span = prog_ctx->GetBeginSpan();
  Span combined_span(begin_span.filename_, begin_span.begin_line_, begin_span.begin_column_,
                     end_span.begin_line_, end_span.begin_column_);

  // Create program from functions vector
  auto program = std::make_shared<Program>(prog_ctx->GetFunctions(), prog_ctx->GetName(), combined_span);

  // Pop context
  context_stack_.pop_back();

  return program;
}

bool IRBuilder::InProgram() const {
  for (const auto& ctx : context_stack_) {
    if (ctx->GetType() == BuildContext::Type::PROGRAM) {
      return true;
    }
  }
  return false;
}

std::vector<TypePtr> IRBuilder::GetFunctionReturnTypes(const GlobalVarPtr& gvar) const {
  // Find the program context in the stack
  for (const auto& ctx : context_stack_) {
    if (ctx->GetType() == BuildContext::Type::PROGRAM) {
      auto* prog_ctx = static_cast<const ProgramContext*>(ctx.get());
      return prog_ctx->GetReturnTypes(gvar);
    }
  }
  return {};
}

// ========== Statement Recording ==========

BodyYield* IRBuilder::EnclosingYield() const {
  for (auto it = context_stack_.rbegin(); it != context_stack_.rend(); ++it) {
    auto* context = it->get();
    switch (context->GetType()) {
      case BuildContext::Type::IF_STMT: {
        auto* branch = static_cast<IfStmtContext*>(context);
        return branch->InElseBranch() ? &branch->else_yield_ : &branch->then_yield_;
      }
      case BuildContext::Type::FOR_LOOP:
        return &static_cast<ForLoopContext*>(context)->yield_;
      case BuildContext::Type::WHILE_LOOP:
        return &static_cast<WhileLoopContext*>(context)->yield_;
      case BuildContext::Type::SCOPE: {
        auto scope = static_cast<ScopeContext*>(context)->GetScopeKind();
        if (scope == ScopeKind::Runtime || scope == ScopeKind::SplitAiv) continue;
        return nullptr;
      }
      default:
        return nullptr;
    }
  }
  return nullptr;
}

void IRBuilder::CheckBeforeStatement(const Span& span) const {
  auto* yield = EnclosingYield();
  CHECK_SPAN(!yield || !yield->has_yield_, span)
      << "A control-flow body cannot contain statements after pl.yield_()";
}

void IRBuilder::SetYield(std::vector<ExprPtr> values, const Span& span) {
  auto* yield = EnclosingYield();
  CHECK_SPAN(yield, span) << "pl.yield_() requires an enclosing if, for or while body";
  CHECK_SPAN(!yield->has_yield_, span) << "Duplicate pl.yield_() in control-flow body";
  yield->yield_values_ = std::move(values);
  yield->yield_span_.emplace(span);
  yield->has_yield_ = true;
  // The parser balances its comment push/pop even for a yield. Keep its frame,
  // discarding the contents so they cannot be attached to the next statement.
  if (!pending_leading_stack_.empty() && pending_leading_stack_.back().target == CurrentContext()) {
    (void)PopPendingLeadingComments();
    PushPendingLeadingComments({});
  }
}

void IRBuilder::Emit(const StmtPtr& stmt) {
  if (context_stack_.empty()) {
    throw pypto::RuntimeError("Cannot emit statement: not inside any context");
  }
  CheckBeforeStatement(stmt->span_);
  ApplyPendingLeadingComments(stmt);
  CurrentContext()->AddStmt(stmt);
}

void IRBuilder::ApplyPendingLeadingComments(const StmtPtr& stmt) {
  if (pending_leading_stack_.empty() || context_stack_.empty()) return;
  auto& top = pending_leading_stack_.back();
  if (top.comments.empty() || top.target != CurrentContext()) return;
  AttachLeadingComments(stmt, std::move(top.comments));
  top.comments.clear();  // entry stays on the stack; Pop clears it
}

void IRBuilder::PushPendingLeadingComments(std::vector<std::string> comments) {
  BuildContext* target = context_stack_.empty() ? nullptr : context_stack_.back().get();
  pending_leading_stack_.push_back({std::move(comments), target});
}

std::vector<std::string> IRBuilder::PopPendingLeadingComments() {
  INTERNAL_CHECK(!pending_leading_stack_.empty())
      << "PopPendingLeadingComments called without a matching Push";
  auto comments = std::move(pending_leading_stack_.back().comments);
  pending_leading_stack_.pop_back();
  return comments;
}

AssignStmtPtr IRBuilder::Assign(const VarPtr& var, const ExprPtr& value, const Span& span) {
  auto assign = std::make_shared<AssignStmt>(var, value, span);
  Emit(assign);
  return assign;
}

VarPtr IRBuilder::Var(const std::string& name, const TypePtr& type, const Span& span) {
  return std::make_shared<ir::Var>(name, type, span);
}

ReturnStmtPtr IRBuilder::Return(const std::vector<ExprPtr>& values, const Span& span) {
  auto return_stmt = std::make_shared<ReturnStmt>(values, span);
  Emit(return_stmt);
  return return_stmt;
}

ReturnStmtPtr IRBuilder::Return(const Span& span) {
  auto return_stmt = std::make_shared<ReturnStmt>(span);
  Emit(return_stmt);
  return return_stmt;
}

// ========== Context State Queries ==========

BuildContext* IRBuilder::CurrentContext() {
  if (context_stack_.empty()) {
    return nullptr;
  }
  return context_stack_.back().get();
}

bool IRBuilder::InFunction() const {
  for (const auto& ctx : context_stack_) {
    if (ctx->GetType() == BuildContext::Type::FUNCTION) {
      return true;
    }
  }
  return false;
}

bool IRBuilder::InLoop() const {
  if (context_stack_.empty()) {
    return false;
  }
  return context_stack_.back()->GetType() == BuildContext::Type::FOR_LOOP;
}

bool IRBuilder::InIf() const {
  if (context_stack_.empty()) {
    return false;
  }
  return context_stack_.back()->GetType() == BuildContext::Type::IF_STMT;
}

bool IRBuilder::InWhileLoop() const {
  if (context_stack_.empty()) {
    return false;
  }
  return context_stack_.back()->GetType() == BuildContext::Type::WHILE_LOOP;
}

// ========== Private Helpers ==========

template <typename T>
T* IRBuilder::GetCurrentContextAs() {
  auto* ctx = CurrentContext();
  if (!ctx) {
    return nullptr;
  }
  return dynamic_cast<T*>(ctx);
}

void IRBuilder::ValidateInFunction(const std::string& operation) {
  CHECK(InFunction()) << operation << " can only be called inside a function context";
  CHECK(CurrentContext()->GetType() == BuildContext::Type::FUNCTION)
      << operation << " must be called directly in function context, not nested";
}

void IRBuilder::ValidateInLoop(const std::string& operation) {
  CHECK(InLoop()) << operation << " can only be called inside a for loop context";
}

void IRBuilder::ValidateInIf(const std::string& operation) {
  CHECK(InIf()) << operation << " can only be called inside an if statement context";
}

void IRBuilder::ValidateInWhileLoop(const std::string& operation) {
  CHECK(InWhileLoop()) << operation << " can only be called inside a while loop context";
}

void IRBuilder::ValidateInProgram(const std::string& operation) {
  CHECK(InProgram()) << operation << " can only be called inside a program context";
  // Program operations downcast the current context, not the enclosing one.
  // Validate the stack top before accessing it or consuming a pending region.
  CHECK(CurrentContext()->GetType() == BuildContext::Type::PROGRAM)
      << operation << " must be called directly in program context, not nested";
}

// ========== ProgramContext Implementation ==========

GlobalVarPtr ProgramContext::DeclareFunction(const std::string& func_name) {
  // Check if already declared
  auto it = global_vars_.find(func_name);
  if (it != global_vars_.end()) {
    return it->second;
  }

  // Create new GlobalVar
  auto gvar = std::make_shared<GlobalVar>(func_name);
  global_vars_[func_name] = gvar;
  return gvar;
}

GlobalVarPtr ProgramContext::GetGlobalVar(const std::string& func_name) const {
  auto it = global_vars_.find(func_name);
  if (it != global_vars_.end()) {
    return it->second;
  }
  return nullptr;
}

void ProgramContext::AddFunction(const FunctionPtr& func) {
  INTERNAL_CHECK(func) << "Cannot add null function to program";

  // Verify function was declared (if not, declare it automatically)
  auto it = global_vars_.find(func->name_);
  if (it == global_vars_.end()) {
    // Function wasn't declared, declare it now for convenience
    DeclareFunction(func->name_);
  }

  // Store return types for this function
  return_types_[func->name_] = func->return_types_;

  functions_.push_back(func);
}

std::vector<TypePtr> ProgramContext::GetReturnTypes(const GlobalVarPtr& gvar) const {
  auto it = return_types_.find(gvar->name_);
  if (it != return_types_.end()) {
    return it->second;
  }
  return {};
}

}  // namespace ir
}  // namespace pypto
