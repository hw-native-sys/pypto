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

#include "pypto/ir/transforms/utils/normalize_stmt_structure.h"

#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"

namespace pypto::ir {

/**
 * @brief Mutator that normalizes statement structure
 *
 * This mutator ensures:
 * 1. Nested SeqStmts are flattened
 * 2. Single-child SeqStmts are unwrapped
 */
class NormalizeStmtStructureMutator : public IRMutator {
 public:
  NormalizeStmtStructureMutator() = default;

  // Override statement visitors
  StmtPtr VisitStmt_(const SeqStmtsPtr& op) override;
};

StmtPtr NormalizeStmtStructureMutator::VisitStmt_(const SeqStmtsPtr& op) {
  std::vector<StmtPtr> new_stmts;
  bool changed = false;

  for (const auto& stmt : op->stmts_) {
    auto new_stmt = VisitStmt(stmt);
    if (new_stmt.get() != stmt.get()) {
      changed = true;
    }

    // Flatten nested SeqStmts by absorbing children
    if (auto nested_seq = As<SeqStmts>(new_stmt)) {
      changed = true;
      for (const auto& inner : nested_seq->stmts_) {
        new_stmts.push_back(inner);
      }
    } else {
      new_stmts.push_back(new_stmt);
    }
  }

  // Unwrap single-child even if content didn't change
  if (new_stmts.size() == 1) {
    return new_stmts[0];
  }
  // Copy-on-write: only create new node if changed
  if (!changed) {
    return op;
  }
  return SeqStmts::Flatten(std::move(new_stmts), op->span_);
}

// Public API
FunctionPtr NormalizeStmtStructure(const FunctionPtr& func) {
  INTERNAL_CHECK(func) << "NormalizeStmtStructure cannot run on null function";

  NormalizeStmtStructureMutator mutator;
  auto new_body = mutator.VisitStmt(func->body_);

  auto new_func = MutableCopy(func);
  new_func->body_ = std::move(new_body);
  return new_func;
}

}  // namespace pypto::ir
