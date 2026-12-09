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

#ifndef PYPTO_IR_TRANSFORMS_BASE_VISITOR_H_
#define PYPTO_IR_TRANSFORMS_BASE_VISITOR_H_

#include <string>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/functor.h"

namespace pypto {
namespace ir {

/**
 * @brief Read-only IR visitor for both expressions and statements
 *
 * Provides default implementations that recursively traverse the IR tree.
 * Subclasses can override specific VisitExpr_ or VisitStmt_ methods to implement custom behavior.
 * All methods don't modify the visited IR nodes.
 */
class IRVisitor : public IRFunctor<void> {
 public:
  ~IRVisitor() override = default;

  /// Top-level entry points for visiting a full program or function.
  virtual void VisitProgram(const ProgramPtr& program);
  virtual void VisitFunction(const FunctionPtr& func);

  void VisitExpr(const ExprPtr& expr) override;
  virtual void VisitControlFlowBody(const ControlFlowBodyPtr& body);
  void VisitStmt(const StmtPtr& stmt) override;

 protected:
  /// Override to handle both Var and IterArg with a single method.
  /// Called by default VisitExpr_(VarPtr) and VisitExpr_(IterArgPtr).
  /// For IterArg, initValue_ is visited automatically after VisitVarLike_.
  /// Note: MemRef and WindowBuffer have their own VisitExpr_ handlers (their
  /// SSA-edge types are not TensorType).
  virtual void VisitVarLike_(const VarPtr& op);

  // Leaf nodes - no children to visit
  void VisitExpr_(const VarPtr& op) override;
  void VisitExpr_(const IterArgPtr& op) override;
  void VisitExpr_(const MemRefPtr& op) override;
  void VisitExpr_(const WindowBufferPtr& op) override;
  void VisitExpr_(const ConstIntPtr& op) override;
  void VisitExpr_(const ConstFloatPtr& op) override;
  void VisitExpr_(const ConstBoolPtr& op) override;
  void VisitExpr_(const CallPtr& op) override;
  void VisitExpr_(const SubmitPtr& op) override;
  void VisitExpr_(const MakeTuplePtr& op) override;
  void VisitExpr_(const TupleGetItemExprPtr& op) override;

  // Binary operations - visit left and right children
  void VisitExpr_(const AddPtr& op) override;
  void VisitExpr_(const SubPtr& op) override;
  void VisitExpr_(const MulPtr& op) override;
  void VisitExpr_(const FloorDivPtr& op) override;
  void VisitExpr_(const FloorModPtr& op) override;
  void VisitExpr_(const FloatDivPtr& op) override;
  void VisitExpr_(const MinPtr& op) override;
  void VisitExpr_(const MaxPtr& op) override;
  void VisitExpr_(const PowPtr& op) override;
  void VisitExpr_(const EqPtr& op) override;
  void VisitExpr_(const NePtr& op) override;
  void VisitExpr_(const LtPtr& op) override;
  void VisitExpr_(const LePtr& op) override;
  void VisitExpr_(const GtPtr& op) override;
  void VisitExpr_(const GePtr& op) override;
  void VisitExpr_(const AndPtr& op) override;
  void VisitExpr_(const OrPtr& op) override;
  void VisitExpr_(const XorPtr& op) override;
  void VisitExpr_(const BitAndPtr& op) override;
  void VisitExpr_(const BitOrPtr& op) override;
  void VisitExpr_(const BitXorPtr& op) override;
  void VisitExpr_(const BitShiftLeftPtr& op) override;
  void VisitExpr_(const BitShiftRightPtr& op) override;

  // Unary operations - visit operand
  void VisitExpr_(const AbsPtr& op) override;
  void VisitExpr_(const NegPtr& op) override;
  void VisitExpr_(const NotPtr& op) override;
  void VisitExpr_(const BitNotPtr& op) override;
  void VisitExpr_(const CastPtr& op) override;

  // Statement types
  void VisitStmt_(const AssignStmtPtr& op) override;
  void VisitStmt_(const IfStmtPtr& op) override;
  void VisitStmt_(const ReturnStmtPtr& op) override;
  void VisitStmt_(const ForStmtPtr& op) override;
  void VisitStmt_(const WhileStmtPtr& op) override;
  virtual void VisitLoopStmt_(const LoopStmtPtr& op);
  void VisitStmt_(const InCoreScopeStmtPtr& op) override;
  void VisitStmt_(const ClusterScopeStmtPtr& op) override;
  void VisitStmt_(const HierarchyScopeStmtPtr& op) override;

  /// Visit Var-typed entries in a ScopeStmt's ``attrs_``
  /// (``manual_dep_edges`` / ``task_id_var`` / ``arg_direction_overrides_vars``),
  /// plus the Expr-valued ``predicate`` attr. Called from the per-subclass
  /// visitors so analyses (unused-var detection, SSA Var liveness) see Var refs
  /// stashed on the scope.
  void VisitScopeAttrs(const ScopeStmtPtr& op);

  /// Per-attr opt-out consulted by ``VisitScopeAttrs``. Returning false skips
  /// that key only; the rest of the walk is unchanged, so a subclass never
  /// needs to restate the base's key handling (and cannot silently miss a key
  /// added to it later).
  ///
  /// ``NoNestedCall`` returns false for ``kAttrPredicate``: that value is a
  /// declarative comparison spec the scheduler evaluates at the dispatch
  /// point, not an expression this program evaluates, so the three-address-code
  /// invariant does not apply to it.
  [[nodiscard]] virtual bool ShouldVisitScopeAttr(const std::string& /*key*/) const { return true; }
  void VisitStmt_(const SpmdScopeStmtPtr& op) override;
  void VisitStmt_(const SplitAivScopeStmtPtr& op) override;
  void VisitStmt_(const RuntimeScopeStmtPtr& op) override;
  void VisitStmt_(const CommDomainScopeStmtPtr& op) override;
  void VisitStmt_(const GraphScopeStmtPtr& op) override;
  void VisitStmt_(const RegScopeStmtPtr& op) override;
  void VisitStmt_(const SeqStmtsPtr& op) override;
  void VisitStmt_(const EvalStmtPtr& op) override;
  void VisitStmt_(const SimtLaunchStmtPtr& op) override;
  void VisitStmt_(const SimtScopeStmtPtr& op) override;
  void VisitStmt_(const BreakStmtPtr& op) override;
  void VisitStmt_(const ContinueStmtPtr& op) override;
  void VisitStmt_(const InlineStmtPtr& op) override;
  void VisitStmt_(const StmtPtr& op) override;

  /// Override to handle ALL binary expressions (Add, Sub, Mul, ...) in one method.
  /// Default: visits left and right children.
  virtual void VisitBinaryExpr_(const BinaryExprPtr& op);

  /// Override to handle ALL unary expressions (Abs, Neg, Not, ...) in one method.
  /// Default: visits operand.
  virtual void VisitUnaryExpr_(const UnaryExprPtr& op);
};

}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_TRANSFORMS_BASE_VISITOR_H_
