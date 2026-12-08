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

#ifndef PYPTO_IR_TRANSFORMS_BASE_MUTATOR_H_
#define PYPTO_IR_TRANSFORMS_BASE_MUTATOR_H_

#include <any>
#include <cstddef>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/functor.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {

/**
 * @brief IR mutator for immutable transformations
 *
 * Provides default implementations that recursively transform the IR tree.
 * Returns new ExprPtr or StmtPtr for transformed IR nodes, respecting immutability.
 * Uses copy-on-write: if children are unchanged, returns the original shared_ptr.
 */
class IRMutator : public ExprFunctor<ExprPtr>, public StmtFunctor<StmtPtr> {
 public:
  ~IRMutator() override = default;

  /// Top-level entry points for mutating a full program or function.
  virtual ProgramPtr VisitProgram(const ProgramPtr& program);
  virtual FunctionPtr VisitFunction(const FunctionPtr& func);

  // Override base class methods
  ExprPtr VisitExpr(const ExprPtr& expr) override;
  virtual ControlFlowBodyPtr VisitControlFlowBody(const ControlFlowBodyPtr& body);
  StmtPtr VisitStmt(const StmtPtr& stmt) override;

 protected:
  /// Visit a variable where its binding is introduced. By default this uses expression dispatch.
  virtual ExprPtr VisitVarDefinition(const VarPtr& var);

  // Leaf nodes - return as-is by default
  ExprPtr VisitExpr_(const VarPtr& op) override;
  ExprPtr VisitExpr_(const IterArgPtr& op) override;
  ExprPtr VisitExpr_(const MemRefPtr& op) override;
  ExprPtr VisitExpr_(const WindowBufferPtr& op) override;
  ExprPtr VisitExpr_(const ConstIntPtr& op) override;
  ExprPtr VisitExpr_(const ConstFloatPtr& op) override;
  ExprPtr VisitExpr_(const ConstBoolPtr& op) override;
  ExprPtr VisitExpr_(const CallPtr& op) override;
  ExprPtr VisitExpr_(const SubmitPtr& op) override;
  ExprPtr VisitExpr_(const MakeTuplePtr& op) override;
  ExprPtr VisitExpr_(const TupleGetItemExprPtr& op) override;

  // Binary operations - reconstruct with mutated children
  ExprPtr VisitExpr_(const AddPtr& op) override;
  ExprPtr VisitExpr_(const SubPtr& op) override;
  ExprPtr VisitExpr_(const MulPtr& op) override;
  ExprPtr VisitExpr_(const FloorDivPtr& op) override;
  ExprPtr VisitExpr_(const FloorModPtr& op) override;
  ExprPtr VisitExpr_(const FloatDivPtr& op) override;
  ExprPtr VisitExpr_(const MinPtr& op) override;
  ExprPtr VisitExpr_(const MaxPtr& op) override;
  ExprPtr VisitExpr_(const PowPtr& op) override;
  ExprPtr VisitExpr_(const EqPtr& op) override;
  ExprPtr VisitExpr_(const NePtr& op) override;
  ExprPtr VisitExpr_(const LtPtr& op) override;
  ExprPtr VisitExpr_(const LePtr& op) override;
  ExprPtr VisitExpr_(const GtPtr& op) override;
  ExprPtr VisitExpr_(const GePtr& op) override;
  ExprPtr VisitExpr_(const AndPtr& op) override;
  ExprPtr VisitExpr_(const OrPtr& op) override;
  ExprPtr VisitExpr_(const XorPtr& op) override;
  ExprPtr VisitExpr_(const BitAndPtr& op) override;
  ExprPtr VisitExpr_(const BitOrPtr& op) override;
  ExprPtr VisitExpr_(const BitXorPtr& op) override;
  ExprPtr VisitExpr_(const BitShiftLeftPtr& op) override;
  ExprPtr VisitExpr_(const BitShiftRightPtr& op) override;

  // Unary operations - reconstruct with mutated operand
  ExprPtr VisitExpr_(const AbsPtr& op) override;
  ExprPtr VisitExpr_(const NegPtr& op) override;
  ExprPtr VisitExpr_(const NotPtr& op) override;
  ExprPtr VisitExpr_(const BitNotPtr& op) override;
  ExprPtr VisitExpr_(const CastPtr& op) override;

  // Statement types
  StmtPtr VisitStmt_(const AssignStmtPtr& op) override;
  StmtPtr VisitStmt_(const IfStmtPtr& op) override;
  StmtPtr VisitStmt_(const ReturnStmtPtr& op) override;
  StmtPtr VisitStmt_(const ForStmtPtr& op) override;
  StmtPtr VisitStmt_(const WhileStmtPtr& op) override;
  virtual StmtPtr VisitLoopStmt_(const LoopStmtPtr& op);
  StmtPtr VisitStmt_(const InCoreScopeStmtPtr& op) override;
  StmtPtr VisitStmt_(const ClusterScopeStmtPtr& op) override;
  StmtPtr VisitStmt_(const HierarchyScopeStmtPtr& op) override;

  /// Rewrite Var-typed entries in a ScopeStmt's ``attrs_`` (``manual_dep_edges``
  /// / ``task_id_var`` / ``arg_direction_overrides_vars``). Returns the
  /// rewritten attrs along with a flag indicating whether any entry actually
  /// changed. Called from the per-subclass mutators so SSA renaming / type
  /// remapping propagates into scope attrs the way it already does for
  /// ``Call.attrs``.
  std::pair<std::vector<std::pair<std::string, std::any>>, bool> MutateScopeAttrs(
      const std::vector<std::pair<std::string, std::any>>& attrs);
  StmtPtr VisitStmt_(const SpmdScopeStmtPtr& op) override;
  StmtPtr VisitStmt_(const SplitAivScopeStmtPtr& op) override;
  StmtPtr VisitStmt_(const RuntimeScopeStmtPtr& op) override;
  StmtPtr VisitStmt_(const CommDomainScopeStmtPtr& op) override;
  StmtPtr VisitStmt_(const GraphScopeStmtPtr& op) override;
  StmtPtr VisitStmt_(const RegScopeStmtPtr& op) override;
  StmtPtr VisitStmt_(const SeqStmtsPtr& op) override;
  StmtPtr VisitStmt_(const EvalStmtPtr& op) override;
  StmtPtr VisitStmt_(const SimtLaunchStmtPtr& op) override;
  StmtPtr VisitStmt_(const SimtScopeStmtPtr& op) override;
  StmtPtr VisitStmt_(const BreakStmtPtr& op) override;
  StmtPtr VisitStmt_(const ContinueStmtPtr& op) override;
  StmtPtr VisitStmt_(const InlineStmtPtr& op) override;
  StmtPtr VisitStmt_(const StmtPtr& op) override;

  /// Override to handle ALL binary expressions (Add, Sub, Mul, ...) in one method.
  /// Default: visits children, reconstructs if changed (copy-on-write).
  virtual ExprPtr VisitBinaryExpr_(const BinaryExprPtr& op);

  /// Override to handle ALL unary expressions (Abs, Neg, Not, ...) in one method.
  /// Default: visits operand, reconstructs if changed (copy-on-write).
  virtual ExprPtr VisitUnaryExpr_(const UnaryExprPtr& op);

  /// Walk the embedded expressions inside a TypePtr — shape dims,
  /// TileView/TensorView fields, and any embedded MemRef's base/offset —
  /// dispatching each through ExprFunctor::VisitExpr so the active substitution
  /// (var_remap_ or subclass overrides) reaches Var refs that live inside types.
  /// Copy-on-write inside CloneTypeWithMemRefAndRemapExprs returns the original
  /// TypePtr when nothing inside changes.
  TypePtr RemapTypeViaVisitor(const TypePtr& type);

  /// Resolve a var_remap_ hit transitively — the seeded value may itself need
  /// further substitution (its type embeds a Var that's also in var_remap_).
  /// Memoizes the resolved value back into var_remap_ so subsequent lookups
  /// skip the chain. Direct self-references and indirect cycles (A→B, B→A) are
  /// detected via remap_resolving_ and short-circuit by returning the unresolved
  /// value rather than recursing.
  ExprPtr ResolveVarRemapHit(const Expr* key, ExprPtr remapped);

  /// Pointer remapping for Vars whose definitions changed during mutation.
  /// Two sources populate this map: (1) subclass-seeded substitutions (e.g.
  /// SubstituteMutator copies the user's var_map at construction); (2) fresh
  /// Vars minted by VisitExpr_(VarPtr/IterArgPtr/MemRefPtr/WindowBufferPtr) when an old Var's
  /// type embeds a substituted Var and gets remapped. Both forms preserve
  /// def-use closure: every visit of the old Var resolves to the same
  /// replacement.
  std::unordered_map<const Expr*, ExprPtr> var_remap_;

  /// Keys currently being resolved by ResolveVarRemapHit, mapped to their
  /// 1-based depth in `active_lowlink_`. Detects cycles in caller-supplied
  /// substitution maps (e.g. {A→B, B→A}) and stops recursion before stack overflow.
  std::unordered_map<const Expr*, std::size_t> remap_resolving_;

  /// Active visits on a remap miss (Var/IterArg/MemRef/WindowBuffer), mapped
  /// to their 1-based depth in `active_lowlink_`.
  std::unordered_map<const Expr*, std::size_t> vars_rebuilding_;

  /// Per-frame Tarjan lowlink stack shared across `remap_resolving_` and
  /// `vars_rebuilding_`. A frame at depth `d` participates in a cycle iff its
  /// lowlink is `<= d`, so a closed alias swap (a->b, b->a) nested inside a
  /// variable rebuild does not invalidate the enclosing rebuild while any cycle
  /// crossing `vars_rebuilding_` is diagnosed regardless of entry order.
  std::vector<std::size_t> active_lowlink_;

  /// Count of back edges observed in `remap_resolving_` or `vars_rebuilding_`,
  /// used to skip path-compression writes in `ResolveVarRemapHit` when an
  /// alias swap occurred below it.
  std::size_t remap_cycles_ = 0;

  /// Fresh variables minted by this mutator during remap-miss rebuilds. They
  /// are terminal post-substitution results and must not be re-walked through
  /// `ResolveVarRemapHit` (which would re-apply alias swaps on repeated uses).
  std::unordered_set<const Expr*> rebuilt_vars_;

 private:
  std::vector<IterArgPtr> MutateIterArgs(const LoopStmtPtr& op);
  std::vector<VarPtr> MutateReturnVars(const ControlFlowStmtPtr& op);
};

}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_TRANSFORMS_BASE_MUTATOR_H_
