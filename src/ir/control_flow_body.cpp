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
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"

namespace pypto::ir {

namespace {

void AppendFlatChildren(const SeqStmtsPtr& seq, std::vector<StmtPtr>& flat) {
  for (const auto& child : seq->stmts_) {
    CHECK_SPAN(child, seq->span_) << "ControlFlowBody requires non-null statements";
    if (auto nested = As<SeqStmts>(child)) {
      AppendFlatChildren(nested, flat);
    } else {
      flat.push_back(child);
    }
  }
}

}  // namespace

SeqStmtsPtr EnsureFlatSeqStmts(const StmtPtr& stmt, const SeqStmtsPtr& original) {
  CHECK(stmt) << "ControlFlowBody requires non-null statements";
  auto seq = As<SeqStmts>(stmt);
  if (!seq) {
    // Normalizers may unwrap an unchanged singleton. Reuse its original container.
    if (original && original->stmts_.size() == 1 && original->stmts_[0] == stmt) return original;
    return std::make_shared<SeqStmts>(std::vector<StmtPtr>{stmt}, stmt->span_);
  }
  if (std::all_of(seq->stmts_.begin(), seq->stmts_.end(),
                  [](const StmtPtr& child) { return child && !IsA<SeqStmts>(child); })) {
    if (original && seq->stmts_.size() == 1 && original->stmts_ == seq->stmts_) return original;
    return seq;
  }
  std::vector<StmtPtr> flat;
  AppendFlatChildren(seq, flat);
  if (original && flat.size() == 1 && original->stmts_ == flat) return original;
  return std::make_shared<SeqStmts>(std::move(flat), seq->span_);
}

ControlFlowBody::ControlFlowBody(const SeqStmtsPtr& stmts, std::vector<ExprPtr> values, Span span,
                                 Span yield_span)
    : IRNode(std::move(span)),
      stmts_(EnsureFlatSeqStmts(stmts)),
      yield_values_(std::move(values)),
      yield_span_(std::move(yield_span)) {
  detail::CheckValueOperands(yield_values_, span_, "ControlFlowBody yield value");
}

ControlFlowBody::ControlFlowBody(std::vector<StmtPtr> stmts, std::vector<ExprPtr> values, const Span& span,
                                 Span yield_span)
    : ControlFlowBody(std::make_shared<SeqStmts>(std::move(stmts), span), std::move(values), span,
                      std::move(yield_span)) {}

ControlFlowBody::ControlFlowBody(const Span& span) : ControlFlowBody(std::vector<StmtPtr>{}, {}, span) {}

ControlFlowBodyPtr ControlFlowBody::WithStmts(const SeqStmtsPtr& stmts) const {
  return std::make_shared<ControlFlowBody>(stmts, yield_values_, span_, yield_span_);
}

ControlFlowBodyPtr ControlFlowBody::WithStmts(std::vector<StmtPtr> stmts) const {
  return WithStmts(std::make_shared<SeqStmts>(std::move(stmts), stmts_->span_));
}

ControlFlowBodyPtr ControlFlowBody::WithYieldValues(std::vector<ExprPtr> values,
                                                    const std::optional<Span>& span) const {
  return std::make_shared<ControlFlowBody>(stmts_, std::move(values), span_, span.value_or(yield_span_));
}

ControlFlowBodyPtr ControlFlowBody::AppendStmt(StmtPtr stmt) const {
  auto stmts = stmts_->stmts_;
  stmts.push_back(std::move(stmt));
  return WithStmts(std::move(stmts));
}

ControlFlowBodyPtr ControlFlowBody::PrependStmt(StmtPtr stmt) const {
  auto stmts = stmts_->stmts_;
  stmts.insert(stmts.begin(), std::move(stmt));
  return WithStmts(std::move(stmts));
}

LoopStmt::LoopStmt(std::vector<IterArgPtr> iter_args, ControlFlowBodyPtr body,
                   std::vector<VarPtr> return_vars, Span span, std::vector<std::string> leading_comments)
    : ControlFlowStmt(std::move(return_vars), std::move(span), std::move(leading_comments)),
      iter_args_(std::move(iter_args)),
      body_(std::move(body)) {
  CHECK_SPAN(body_, span_) << "LoopStmt requires a loop body";
  CHECK_SPAN(iter_args_.size() == return_vars_.size() && body_->yield_values_.size() == return_vars_.size(),
             span_)
      << "LoopStmt iter_args, return variables and yield values must have equal lengths";
}

void IfStmt::ForEachBody(const std::function<void(const ControlFlowBodyPtr&)>& fn) const {
  fn(then_body_);
  if (HasElse()) fn(else_body_);
}

StmtPtr IfStmt::MapBodies(const std::function<ControlFlowBodyPtr(const ControlFlowBodyPtr&)>& fn) const {
  auto then_body = fn(then_body_);
  auto else_body = HasElse() ? fn(else_body_) : else_body_;
  return std::make_shared<IfStmt>(condition_, std::move(then_body), std::move(else_body), return_vars_, span_,
                                  leading_comments_);
}

StmtPtr ForStmt::WithBody(ControlFlowBodyPtr new_body) const {
  return WithLoopState(iter_args_, std::move(new_body), return_vars_);
}

StmtPtr ForStmt::WithLoopState(std::vector<IterArgPtr> iter_args, ControlFlowBodyPtr body,
                               std::vector<VarPtr> return_vars) const {
  return std::make_shared<ForStmt>(loop_var_, start_, stop_, step_, std::move(iter_args), std::move(body),
                                   std::move(return_vars), span_, kind_, attrs_, leading_comments_,
                                   hardware_loop_policy_);
}

StmtPtr WhileStmt::WithBody(ControlFlowBodyPtr new_body) const {
  return WithLoopState(iter_args_, std::move(new_body), return_vars_);
}

StmtPtr WhileStmt::WithLoopState(std::vector<IterArgPtr> iter_args, ControlFlowBodyPtr body,
                                 std::vector<VarPtr> return_vars) const {
  return std::make_shared<WhileStmt>(condition_, std::move(iter_args), std::move(body),
                                     std::move(return_vars), span_, leading_comments_);
}

}  // namespace pypto::ir
