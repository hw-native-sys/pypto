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

#ifndef PYPTO_IR_STMT_H_
#define PYPTO_IR_STMT_H_

#include <algorithm>
#include <any>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/ir/type.h"

// Forward-declare Level and Role from function.h to avoid circular include.
// ScopeStmt uses these as optional fields; the full definitions are in function.h.
namespace pypto {
namespace ir {
enum class Level : uint8_t;
enum class Role : uint8_t;
}  // namespace ir
}  // namespace pypto

#include "pypto/core/any_cast.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/reflection/field_traits.h"
#include "pypto/ir/span.h"

namespace pypto {
namespace ir {

// Forward declarations for friend classes
class IRVisitor;
class IRMutator;

/**
 * @brief Distinguishes sequential, parallel, unroll, and pipeline for loops
 */
enum class ForKind : uint8_t {
  Sequential = 0,  ///< Standard sequential for loop (default)
  Parallel = 1,    ///< Parallel for loop
  Unroll = 2,      ///< Compile-time unrolled for loop
  Pipeline = 3     ///< Software-pipelined loop (lowered by LowerPipelineLoops; transient marker kept through
                   ///< CanonicalizeIOOrder)
};

/**
 * @brief Hardware-loop intent, independent of scheduling kind
 */
enum class HardwareLoopPolicy : uint8_t { Auto = 0, Require = 1 };

enum class ScopeKind : uint8_t {  // Lexical/execution scope classification.
  InCore = 0,                     ///< InCore scope for AICore sub-graphs
  Cluster = 2,                    ///< Cluster scope for co-scheduled AIC + AIV groups
  Hierarchy = 3,                  ///< Distributed hierarchy scope (uses level_/role_ on ScopeStmt)
  Spmd = 4,                       ///< SPMD dispatch scope (core_num/sync_start on ScopeStmt)
  Runtime = 5,                    ///< Runtime orchestration scope (SIMPLER_SCOPE wrapper, manual on/off)
  CommDomain = 6,                 ///< CommDomain scope (with orch.allocate_domain(...) wrapper)
  SplitAiv = 7,  ///< Explicit AIV-split region (pl.split_aiv, nestable in loops/conditionals)
  Graph = 8,     ///< Recordable orchestration region (pl.graph, outlined into a Graph function)
  Reg = 9        ///< Lexical region for register values; no captures/results fields.
};

/**
 * @brief Split mode for cross-core data transfer
 *
 * Controls how tile data is split when transferred between AIC and AIV cores:
 * - None: No splitting, full tile transferred
 * - UpDown: Split vertically (height halved, width unchanged)
 * - LeftRight: Split horizontally (height unchanged, width halved)
 */
enum class SplitMode : uint8_t {
  None = 0,       ///< No split
  UpDown = 1,     ///< Split vertically (height halved)
  LeftRight = 2,  ///< Split horizontally (width halved)
};

/**
 * @brief Convert SplitMode to string
 * @param mode The split mode
 * @return String representation ("None", "UpDown", or "LeftRight")
 */
inline std::string SplitModeToString(SplitMode mode) {
  switch (mode) {
    case SplitMode::None:
      return "None";
    case SplitMode::UpDown:
      return "UpDown";
    case SplitMode::LeftRight:
      return "LeftRight";
  }
  throw pypto::TypeError("Unknown SplitMode");
}

/**
 * @brief Convert string to SplitMode
 * @param str String representation
 * @return SplitMode enum value
 * @throws pypto::TypeError if string is not recognized
 */
inline SplitMode StringToSplitMode(const std::string& str) {
  if (str == "None") {
    return SplitMode::None;
  } else if (str == "UpDown") {
    return SplitMode::UpDown;
  } else if (str == "LeftRight") {
    return SplitMode::LeftRight;
  } else {
    throw pypto::TypeError("Unknown SplitMode: " + str);
  }
}

/**
 * @brief ISA split codes carried by the ``split`` attr of the cross-core ops.
 *
 * The attr on the TRANSPORT ops — ``tile.tpush_*`` / ``tile.tpop_*`` /
 * ``system.tfree_*`` — mirrors pto-isa's ``TileSplitAxis`` 1:1, because PTO
 * codegen prints it verbatim as ``{split = N}``. (The boundary ops
 * ``tile.aiv_shard`` / ``tile.aic_gather`` carry the authored ``SplitMode``
 * instead — 0/1/2 only; ExpandMixedKernel derives the code from it.)
 *
 * | Code | pto-isa                 | Lane 0            | Lane 1            |
 * | ---- | ----------------------- | ----------------- | ----------------- |
 * | 0    | ``TILE_NO_SPLIT``       | whole tile        | (single reader)   |
 * | 1    | ``TILE_UP_DOWN``        | rows ``[0, N/2)`` | rows ``[N/2, N)`` |
 * | 2    | ``TILE_LEFT_RIGHT``     | cols ``[0, N/2)`` | cols ``[N/2, N)`` |
 * | 3    | ``TILE_UP_DOWN_ODD``    | ``N/2 + 1`` rows  | ``N/2`` rows      |
 * | 4    | ``TILE_LEFT_RIGHT_ODD`` | ``N/2 + 1`` cols  | ``N/2`` cols      |
 *
 * ``SplitMode`` names the axis the author picked; the ODD codes additionally
 * encode that the two lanes' extents differ by one, so they have no
 * ``SplitMode`` spelling. Codes 3/4 are legal only on the C2V (Cube -> Vector)
 * shard direction: pto-isa's V2C producer (``pushVec2GMFiFo``) offsets lane 1
 * by lane 1's own extent and so has no odd form. See
 * ``split_axis::ShardSplitCode`` for how a boundary's code is chosen.
 */
constexpr int kSplitNone = 0;
constexpr int kSplitUpDown = 1;
constexpr int kSplitLeftRight = 2;
constexpr int kSplitUpDownOdd = 3;
constexpr int kSplitLeftRightOdd = 4;
constexpr int kSplitCodeMax = kSplitLeftRightOdd;

/// @brief Whether @p code is one of the two odd (ragged-lane) split codes.
[[nodiscard]] inline bool IsOddSplitCode(int code) {
  return code == kSplitUpDownOdd || code == kSplitLeftRightOdd;
}

/// @brief Whether @p code is a split code the IR (and pto-isa) understands.
[[nodiscard]] inline bool IsValidSplitCode(int code) { return code >= kSplitNone && code <= kSplitCodeMax; }

/**
 * @brief The split code for @p mode over a split axis of the given parity.
 * @param mode The authored split mode (``None`` always yields ``kSplitNone``).
 * @param odd_extent Whether the PRE-split split-axis extent is statically odd.
 */
[[nodiscard]] inline int SplitCodeFor(SplitMode mode, bool odd_extent) {
  switch (mode) {
    case SplitMode::None:
      return kSplitNone;
    case SplitMode::UpDown:
      return odd_extent ? kSplitUpDownOdd : kSplitUpDown;
    case SplitMode::LeftRight:
      return odd_extent ? kSplitLeftRightOdd : kSplitLeftRight;
  }
  throw pypto::TypeError("Unknown SplitMode");
}

/**
 * @brief The authored mode behind a split code (both odd codes normalize to
 *        their even sibling — parity is not part of the authored mode).
 */
[[nodiscard]] inline SplitMode SplitModeFromSplitCode(int code) {
  switch (code) {
    case kSplitNone:
      return SplitMode::None;
    case kSplitUpDown:
    case kSplitUpDownOdd:
      return SplitMode::UpDown;
    case kSplitLeftRight:
    case kSplitLeftRightOdd:
      return SplitMode::LeftRight;
    default:
      throw pypto::ValueError("Unknown cross-core split code: " + std::to_string(code));
  }
}

/// @brief The tile dimension a split code partitions (0 = rows, 1 = columns).
[[nodiscard]] inline int SplitAxisFromSplitCode(int code) {
  return (code == kSplitUpDown || code == kSplitUpDownOdd) ? 0 : 1;
}

/**
 * @brief Convert ForKind to string
 * @param kind The for loop kind
 * @return String representation ("Sequential", "Parallel", "Unroll", or "Pipeline")
 */
inline std::string ForKindToString(ForKind kind) {
  switch (kind) {
    case ForKind::Sequential:
      return "Sequential";
    case ForKind::Parallel:
      return "Parallel";
    case ForKind::Unroll:
      return "Unroll";
    case ForKind::Pipeline:
      return "Pipeline";
  }
  throw pypto::TypeError("Unknown ForKind");
}

/**
 * @brief Convert string to ForKind
 * @param str String representation
 * @return ForKind enum value
 * @throws pypto::TypeError if string is not recognized
 */
inline ForKind StringToForKind(const std::string& str) {
  if (str == "Sequential") {
    return ForKind::Sequential;
  } else if (str == "Parallel") {
    return ForKind::Parallel;
  } else if (str == "Unroll") {
    return ForKind::Unroll;
  } else if (str == "Pipeline") {
    return ForKind::Pipeline;
  } else {
    throw pypto::TypeError("Unknown ForKind: " + str);
  }
}

/**
 * @brief Convert ScopeKind to string
 * @param kind The scope kind
 * @return String representation ("InCore", "Cluster", "Hierarchy", "Spmd", "Runtime",
 *         "CommDomain", "SplitAiv", or "Graph")
 */
inline std::string ScopeKindToString(ScopeKind kind) {
  switch (kind) {
    case ScopeKind::InCore:
      return "InCore";
    case ScopeKind::Cluster:
      return "Cluster";
    case ScopeKind::Hierarchy:
      return "Hierarchy";
    case ScopeKind::Spmd:
      return "Spmd";
    case ScopeKind::Runtime:
      return "Runtime";
    case ScopeKind::CommDomain:
      return "CommDomain";
    case ScopeKind::SplitAiv:
      return "SplitAiv";
    case ScopeKind::Graph:
      return "Graph";
    case ScopeKind::Reg:
      return "Reg";
  }
  throw pypto::TypeError("Unknown ScopeKind");
}

/**
 * @brief Base class for all statements in the IR
 *
 * Statements represent operations that perform side effects or control flow.
 * All statements are immutable.
 */
class Stmt : public IRNode {
 public:
  /**
   * @brief Create a statement
   *
   * @param span Source location
   * @param leading_comments Source-level comments to print above this statement (defaults to empty)
   */
  explicit Stmt(Span s, std::vector<std::string> leading_comments = {})
      : IRNode(std::move(s)), leading_comments_(std::move(leading_comments)) {}
  ~Stmt() override = default;

  /**
   * @brief Get the type name of this statement
   *
   * @return Human-readable type name (e.g., "Stmt", "Assign", "Return")
   */
  [[nodiscard]] std::string TypeName() const override { return "Stmt"; }

  // Source-level comments printed above this statement.
  //
  // Registered as IgnoreField so it does NOT participate in structural equality
  // or hashing (purely DSL-level annotation metadata). It IS serialized/deserialized
  // so comments survive `serialize_to_file` round-trips. Passed through the Stmt
  // constructor (symmetric with span_). Exposed to Python as read-only; the
  // late-binding mutation channel is AttachLeadingComments (used by the parser
  // builder and comment-merging passes).
  std::vector<std::string> leading_comments_;

  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(IRNode::GetFieldDescriptors(), std::make_tuple(reflection::IgnoreField(
                                                             &Stmt::leading_comments_, "leading_comments")));
  }
};

using StmtPtr = std::shared_ptr<const Stmt>;

/**
 * @brief Assignment statement
 *
 * Represents an assignment operation: var = value
 * where var is a variable and value is an expression.
 */
class AssignStmt : public Stmt {
 public:
  VarPtr var_;     // Variable
  ExprPtr value_;  // Expression

  /**
   * @brief Create an assignment statement
   *
   * @param var Variable
   * @param value Expression
   * @param span Source location
   */
  AssignStmt(VarPtr var, ExprPtr value, Span span, std::vector<std::string> leading_comments = {})
      : Stmt(std::move(span), std::move(leading_comments)), var_(std::move(var)), value_(std::move(value)) {
    detail::CheckValueOperand(value_, span_, "AssignStmt value");
  }

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::AssignStmt; }
  [[nodiscard]] std::string TypeName() const override { return "AssignStmt"; }

  /**
   * @brief Get field descriptors for reflection-based visitation
   *
   * @return Tuple of field descriptors (var and value as DEF and USUAL fields)
   */
  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(Stmt::GetFieldDescriptors(),
                          std::make_tuple(reflection::DefField(&AssignStmt::var_, "var"),
                                          reflection::UsualField(&AssignStmt::value_, "value")));
  }
};

using AssignStmtPtr = std::shared_ptr<const AssignStmt>;

/**
 * @brief Launch a void SIMT helper and define its logical storage updates.
 *
 * Dimensions and arguments are uses; results are definitions, in writable
 * parameter order. The mapping does not require physical aliasing: a live old
 * Tile version must be preserved before the helper updates selected storage.
 * Tensor results retain reference semantics. Signature and execution-context
 * checks require a Program and are performed by SIMT verification.
 */
class SimtLaunchStmt : public Stmt {
 public:
  GlobalVarPtr callee_;
  std::vector<ExprPtr> block_dims_;
  std::vector<ExprPtr> args_;
  std::vector<VarPtr> results_;
  std::vector<int> result_param_indices_;

  SimtLaunchStmt(GlobalVarPtr callee, std::vector<ExprPtr> block_dims, std::vector<ExprPtr> args,
                 std::vector<VarPtr> results, std::vector<int> result_param_indices, Span span,
                 std::vector<std::string> leading_comments = {});

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::SimtLaunchStmt; }
  [[nodiscard]] std::string TypeName() const override { return "SimtLaunchStmt"; }

  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(Stmt::GetFieldDescriptors(),
                          std::make_tuple(reflection::UsualField(&SimtLaunchStmt::callee_, "callee"),
                                          reflection::UsualField(&SimtLaunchStmt::block_dims_, "block_dims"),
                                          reflection::UsualField(&SimtLaunchStmt::args_, "args"),
                                          reflection::DefField(&SimtLaunchStmt::results_, "results"),
                                          reflection::UsualField(&SimtLaunchStmt::result_param_indices_,
                                                                 "result_param_indices")));
  }
};

using SimtLaunchStmtPtr = std::shared_ptr<const SimtLaunchStmt>;

/// A transient per-thread region, eliminated by OutlineSimtScopes before SSA.
/// This is deliberately not a ScopeStmt: flattening an execute-once scope must
/// never move these thread-private computations into the enclosing AIV body.
/// Captures are free binding identities in body_; stores implicitly redefine
/// their captured storage in the caller once outlining creates launch results.
class SimtScopeStmt : public Stmt {
 public:
  std::vector<ExprPtr> block_dims_;
  StmtPtr body_;
  // Outer scalar bindings reassigned privately by this execution domain. The
  // metadata preserves capture identity through pre-SSA cloning and round trips.
  std::vector<VarPtr> private_scalars_;

  SimtScopeStmt(std::vector<ExprPtr> block_dims, StmtPtr body, Span span,
                std::vector<VarPtr> private_scalars = {}, std::vector<std::string> leading_comments = {});

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::SimtScopeStmt; }
  [[nodiscard]] std::string TypeName() const override { return "SimtScopeStmt"; }

  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(
        Stmt::GetFieldDescriptors(),
        std::make_tuple(reflection::UsualField(&SimtScopeStmt::block_dims_, "block_dims"),
                        reflection::UsualField(&SimtScopeStmt::body_, "body"),
                        reflection::UsualField(&SimtScopeStmt::private_scalars_, "private_scalars")));
  }
};

using SimtScopeStmtPtr = std::shared_ptr<const SimtScopeStmt>;

/**
 * @brief Sequence of statements
 *
 * Represents a sequence of statements: stmt1; stmt2; ... stmtN
 * where stmts is a list of statements.
 */
class SeqStmts : public Stmt {
 public:
  /**
   * @brief Create a sequence of statements
   *
   * @param stmts List of statements
   * @param span Source location
   */
  SeqStmts(std::vector<StmtPtr> stmts, Span span, std::vector<std::string> leading_comments = {})
      : Stmt(std::move(span), std::move(leading_comments)), stmts_(std::move(stmts)) {
    INTERNAL_CHECK(leading_comments_.empty())
        << "SeqStmts is a transparent container and must not carry leading comments; "
           "attach to an inner (non-Seq) stmt instead";
  }

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::SeqStmts; }
  [[nodiscard]] std::string TypeName() const override { return "SeqStmts"; }

  /**
   * @brief Get field descriptors for reflection-based visitation
   *
   * @return Tuple of field descriptors (stmts as USUAL field)
   */
  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(Stmt::GetFieldDescriptors(),
                          std::make_tuple(reflection::UsualField(&SeqStmts::stmts_, "stmts")));
  }

  /**
   * @brief Create a normalized statement from a list of statements
   *
   * Flattens nested SeqStmts and unwraps single-child sequences:
   * - Flatten({a, SeqStmts({b, c}), d}, span) → SeqStmts({a, b, c, d})
   * - Flatten({a}, span) → a
   * - Flatten({}, span) → SeqStmts({})
   */
  static StmtPtr Flatten(std::vector<StmtPtr> stmts, Span span) {
    std::vector<StmtPtr> flat;
    for (auto& s : stmts) {
      if (auto seq = std::dynamic_pointer_cast<const SeqStmts>(s)) {
        // Recursively flatten nested SeqStmts
        for (const auto& inner : seq->stmts_) {
          if (auto inner_seq = std::dynamic_pointer_cast<const SeqStmts>(inner)) {
            flat.insert(flat.end(), inner_seq->stmts_.begin(), inner_seq->stmts_.end());
          } else {
            flat.push_back(inner);
          }
        }
      } else {
        flat.push_back(std::move(s));
      }
    }
    if (flat.size() == 1) {
      return flat[0];
    }
    return std::make_shared<SeqStmts>(std::move(flat), std::move(span));
  }

 public:
  std::vector<StmtPtr> stmts_;  // List of statements
};

using SeqStmtsPtr = std::shared_ptr<const SeqStmts>;

/// Normalize statement nesting without unwrapping singleton control-flow bodies.
SeqStmtsPtr EnsureFlatSeqStmts(const StmtPtr& stmt, const SeqStmtsPtr& original = nullptr);

class ControlFlowBody;
using ControlFlowBodyPtr = std::shared_ptr<const ControlFlowBody>;

/// Branch or loop region. Its result operands are evaluated after all statements.
class ControlFlowBody : public IRNode {
 public:
  SeqStmtsPtr stmts_;
  std::vector<ExprPtr> yield_values_;
  Span yield_span_;

  ControlFlowBody(const SeqStmtsPtr& stmts, std::vector<ExprPtr> values, Span span,
                  Span yield_span = Span::unknown());
  ControlFlowBody(std::vector<StmtPtr> stmts, std::vector<ExprPtr> values, const Span& span,
                  Span yield_span = Span::unknown());
  explicit ControlFlowBody(const Span& span);

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::ControlFlowBody; }
  [[nodiscard]] std::string TypeName() const override { return "ControlFlowBody"; }
  [[nodiscard]] bool IsEmpty() const { return stmts_->stmts_.empty() && yield_values_.empty(); }
  [[nodiscard]] ControlFlowBodyPtr AppendStmt(StmtPtr stmt) const;
  [[nodiscard]] ControlFlowBodyPtr PrependStmt(StmtPtr stmt) const;
  [[nodiscard]] ControlFlowBodyPtr WithStmts(const SeqStmtsPtr& stmts) const;
  [[nodiscard]] ControlFlowBodyPtr WithStmts(std::vector<StmtPtr> stmts) const;
  [[nodiscard]] ControlFlowBodyPtr WithYieldValues(std::vector<ExprPtr> values,
                                                   const std::optional<Span>& span = std::nullopt) const;

  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(
        IRNode::GetFieldDescriptors(),
        std::make_tuple(reflection::UsualField(&ControlFlowBody::stmts_, "stmts"),
                        reflection::UsualField(&ControlFlowBody::yield_values_, "yield_values"),
                        reflection::IgnoreField(&ControlFlowBody::yield_span_, "yield_span")));
  }
};

/// C++ base for statements that bind results from one or more control-flow bodies.
class ControlFlowStmt : public Stmt {
 public:
  ControlFlowStmt(std::vector<VarPtr> return_vars, Span span, std::vector<std::string> leading_comments = {})
      : Stmt(std::move(span), std::move(leading_comments)), return_vars_(std::move(return_vars)) {}

  [[nodiscard]] std::string TypeName() const override { return "ControlFlowStmt"; }

  /// Visit bodies in source order, skipping an omitted else branch.
  virtual void ForEachBody(const std::function<void(const ControlFlowBodyPtr&)>& fn) const = 0;

  /// Copy the statement with mapped bodies, preserving the concrete kind and its other fields.
  [[nodiscard]] virtual StmtPtr MapBodies(
      const std::function<ControlFlowBodyPtr(const ControlFlowBodyPtr&)>& fn) const = 0;

  std::vector<VarPtr> return_vars_;
};

using ControlFlowStmtPtr = std::shared_ptr<const ControlFlowStmt>;

/// C++ base for loops with one body and corresponding carry, yield and result slots.
class LoopStmt : public ControlFlowStmt {
 public:
  LoopStmt(std::vector<IterArgPtr> iter_args, ControlFlowBodyPtr body, std::vector<VarPtr> return_vars,
           Span span, std::vector<std::string> leading_comments = {});

  [[nodiscard]] std::string TypeName() const override { return "LoopStmt"; }

  void ForEachBody(const std::function<void(const ControlFlowBodyPtr&)>& fn) const override { fn(body_); }
  [[nodiscard]] StmtPtr MapBodies(
      const std::function<ControlFlowBodyPtr(const ControlFlowBodyPtr&)>& fn) const override {
    return WithBody(fn(body_));
  }

  [[nodiscard]] virtual StmtPtr WithBody(ControlFlowBodyPtr new_body) const = 0;
  [[nodiscard]] virtual StmtPtr WithLoopState(std::vector<IterArgPtr> iter_args, ControlFlowBodyPtr body,
                                              std::vector<VarPtr> return_vars) const = 0;

  std::vector<IterArgPtr> iter_args_;
  ControlFlowBodyPtr body_;
};

using LoopStmtPtr = std::shared_ptr<const LoopStmt>;

/**
 * @brief Conditional statement
 *
 * Represents an if-else statement: if condition then then_body else else_body
 * where condition is an expression and then_body/else_body is statement.
 */
class IfStmt : public ControlFlowStmt {
 public:
  /**
   * @brief Create a conditional statement with then and else branches
   *
   * @param condition Condition expression
   * @param then_body Then branch statement
   * @param else_body Else branch (empty for an omitted else)
   * @param return_vars Return variables (can be empty)
   * @param span Source location
   */
  IfStmt(ExprPtr condition, ControlFlowBodyPtr then_body, ControlFlowBodyPtr else_body,
         std::vector<VarPtr> return_vars, Span span, std::vector<std::string> leading_comments = {})
      : ControlFlowStmt(std::move(return_vars), std::move(span), std::move(leading_comments)),
        condition_(std::move(condition)),
        then_body_(std::move(then_body)),
        else_body_(std::move(else_body)) {
    CHECK_SPAN(then_body_ && else_body_, span_) << "IfStmt requires both branch bodies";
    CHECK_SPAN(then_body_->yield_values_.size() == return_vars_.size() &&
                   else_body_->yield_values_.size() == return_vars_.size(),
               span_)
        << "IfStmt branch yield counts must match return variables";
    detail::CheckValueOperand(condition_, span_, "IfStmt condition");
  }

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::IfStmt; }
  [[nodiscard]] std::string TypeName() const override { return "IfStmt"; }

  /**
   * @brief Get field descriptors for reflection-based visitation
   *
   * @return Tuple of field descriptors (condition, then_body, else_body as USUAL fields)
   */
  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(Stmt::GetFieldDescriptors(),
                          std::make_tuple(reflection::UsualField(&IfStmt::condition_, "condition"),
                                          reflection::UsualField(&IfStmt::then_body_, "then_body"),
                                          reflection::UsualField(&IfStmt::else_body_, "else_body"),
                                          reflection::DefField(&IfStmt::return_vars_, "return_vars")));
  }

 public:
  [[nodiscard]] bool HasElse() const { return !else_body_->IsEmpty(); }
  void ForEachBody(const std::function<void(const ControlFlowBodyPtr&)>& fn) const override;
  [[nodiscard]] StmtPtr MapBodies(
      const std::function<ControlFlowBodyPtr(const ControlFlowBodyPtr&)>& fn) const override;

  ExprPtr condition_;             // Condition expression
  ControlFlowBodyPtr then_body_;  // Then branch statement
  ControlFlowBodyPtr else_body_;  // Empty for an omitted else
};

using IfStmtPtr = std::shared_ptr<const IfStmt>;

/**
 * @brief Return statement
 *
 * Represents a return operation: return value
 * where value is a list of expressions to return.
 */
class ReturnStmt : public Stmt {
 public:
  /**
   * @brief Create a return statement
   *
   * @param value List of expressions to return (can be empty)
   * @param span Source location
   */
  ReturnStmt(std::vector<ExprPtr> value, Span span, std::vector<std::string> leading_comments = {})
      : Stmt(std::move(span), std::move(leading_comments)), value_(std::move(value)) {
    detail::CheckValueOperands(value_, span_, "ReturnStmt value");
  }

  /**
   * @brief Create a return statement without values
   *
   * @param span Source location
   */
  explicit ReturnStmt(Span span, std::vector<std::string> leading_comments = {})
      : Stmt(std::move(span), std::move(leading_comments)), value_() {}

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::ReturnStmt; }
  [[nodiscard]] std::string TypeName() const override { return "ReturnStmt"; }

  /**
   * @brief Get field descriptors for reflection-based visitation
   *
   * @return Tuple of field descriptors (value as USUAL field)
   */
  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(Stmt::GetFieldDescriptors(),
                          std::make_tuple(reflection::UsualField(&ReturnStmt::value_, "value")));
  }

 public:
  std::vector<ExprPtr> value_;  // List of expressions to return
};

using ReturnStmtPtr = std::shared_ptr<const ReturnStmt>;

/**
 * @brief For loop statement
 *
 * Represents a for loop with optional loop-carried values (SSA-style iteration).
 *
 * **Basic loop:** for loop_var in range(start, stop, step): body
 *
 * **Loop with iteration arguments:**
 * for loop_var, (iter_arg1, iter_arg2) in pl.range(start, stop, step, init_values=(...)):
 *     iter_arg1, iter_arg2 = pl.yield_(new_val1, new_val2)
 * return_var1 = iter_arg1
 * return_var2 = iter_arg2
 *
 * **Key Relationships:**
 * - iter_args: IterArg variables scoped to loop body, carry values between iterations
 * - return_vars: Var variables that capture final iteration values, accessible after loop
 * - Number of iter_args must equal number of return_vars
 * - Number of yielded values must equal number of iter_args
 * - IterArgs cannot be directly accessed outside the loop; use return_vars instead
 */
class ForStmt : public LoopStmt {
 public:
  /**
   * @brief Create a for loop statement
   *
   * @param loop_var Loop variable
   * @param start Start value expression
   * @param stop Stop value expression
   * @param step Step value expression
   * @param iter_args Iteration arguments (loop-carried values, scoped to loop body)
   * @param body Loop body statement (must yield values matching iter_args if non-empty)
   * @param return_vars Return variables (capture final values, accessible after loop)
   * @param span Source location
   * @param kind Loop kind (Sequential, Parallel, or Unroll; default: Sequential)
   * @param attrs Loop-level attributes (key-value metadata, default: empty)
   */
  ForStmt(VarPtr loop_var, ExprPtr start, ExprPtr stop, ExprPtr step, std::vector<IterArgPtr> iter_args,
          ControlFlowBodyPtr body, std::vector<VarPtr> return_vars, Span span,
          ForKind kind = ForKind::Sequential, std::vector<std::pair<std::string, std::any>> attrs = {},
          std::vector<std::string> leading_comments = {},
          HardwareLoopPolicy hardware_loop_policy = HardwareLoopPolicy::Auto)
      : LoopStmt(std::move(iter_args), std::move(body), std::move(return_vars), std::move(span),
                 std::move(leading_comments)),
        loop_var_(std::move(loop_var)),
        start_(std::move(start)),
        stop_(std::move(stop)),
        step_(std::move(step)),
        kind_(kind),
        attrs_(std::move(attrs)),
        hardware_loop_policy_(hardware_loop_policy) {
    CHECK_SPAN(hardware_loop_policy == HardwareLoopPolicy::Auto ||
                   hardware_loop_policy == HardwareLoopPolicy::Require,
               span_)
        << "Unknown hardware_loop_policy";
    CHECK_SPAN(hardware_loop_policy == HardwareLoopPolicy::Auto || kind == ForKind::Sequential, span_)
        << "HardwareLoopPolicy.Require requires Sequential ForKind";
    detail::CheckValueOperand(start_, span_, "ForStmt start");
    detail::CheckValueOperand(stop_, span_, "ForStmt stop");
    detail::CheckValueOperand(step_, span_, "ForStmt step");
  }

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::ForStmt; }
  [[nodiscard]] std::string TypeName() const override { return "ForStmt"; }

  [[nodiscard]] StmtPtr WithBody(ControlFlowBodyPtr new_body) const override;
  [[nodiscard]] StmtPtr WithLoopState(std::vector<IterArgPtr> iter_args, ControlFlowBodyPtr body,
                                      std::vector<VarPtr> return_vars) const override;

  /**
   * @brief Get field descriptors for reflection-based visitation
   *
   * @return Tuple of field descriptors (loop_var as DEF field, others as USUAL fields)
   */
  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(
        Stmt::GetFieldDescriptors(),
        std::make_tuple(reflection::DefField(&ForStmt::loop_var_, "loop_var"),
                        reflection::UsualField(&ForStmt::start_, "start"),
                        reflection::UsualField(&ForStmt::stop_, "stop"),
                        reflection::UsualField(&ForStmt::step_, "step"),
                        reflection::DefField(&ForStmt::iter_args_, "iter_args"),
                        reflection::UsualField(&ForStmt::body_, "body"),
                        reflection::DefField(&ForStmt::return_vars_, "return_vars"),
                        reflection::UsualField(&ForStmt::kind_, "kind"),
                        reflection::UsualField(&ForStmt::attrs_, "attrs"),
                        reflection::UsualField(&ForStmt::hardware_loop_policy_, "hardware_loop_policy")));
  }

 public:
  VarPtr loop_var_;                                      // Loop variable (e.g., i in "for i in range(...)")
  ExprPtr start_;                                        // Start value expression
  ExprPtr stop_;                                         // Stop value expression
  ExprPtr step_;                                         // Step value expression
  ForKind kind_;                                         // Loop kind (Sequential, Parallel, or Unroll)
  std::vector<std::pair<std::string, std::any>> attrs_;  // Loop-level attributes (key-value metadata)

  HardwareLoopPolicy hardware_loop_policy_;  ///< Persistent hardware-loop intent, separate from ForKind.

  [[nodiscard]] HardwareLoopPolicy GetHardwareLoopPolicy() const { return hardware_loop_policy_; }

  /// Get a typed attribute value (returns default_value if key not found)
  template <typename T>
  [[nodiscard]] T GetAttr(const std::string& key, const T& default_value = T{}) const {
    for (const auto& [k, v] : attrs_) {
      if (k == key) return AnyCast<T>(v, "for_stmt attr key: " + key);
    }
    return default_value;
  }

  /// Check if an attribute exists
  [[nodiscard]] bool HasAttr(const std::string& key) const {
    return std::any_of(attrs_.begin(), attrs_.end(), [&key](const auto& pair) { return pair.first == key; });
  }

  /// Get all attributes
  [[nodiscard]] const std::vector<std::pair<std::string, std::any>>& GetAttrs() const { return attrs_; }
};

using ForStmtPtr = std::shared_ptr<const ForStmt>;

/**
 * @brief While loop statement
 *
 * Represents a while loop with optional loop-carried state (iter_args) and return variables.
 *
 * **Syntax:**
 * Natural form (non-SSA, parsed from user code):
 *   while condition:
 *       body
 *
 * SSA form (after ConvertToSSA or explicit Python DSL):
 *   for iter_args in pl.while_(init_values=(...)):
 *       with pl.cond(condition):
 *           body
 *           iter_args = pl.yield_(new_values)
 *   return_vars = iter_args
 *
 * Note: The Python surface syntax for pl.while_ does not accept a positional
 * condition argument; conditions must be expressed via pl.cond(...) inside
 * the loop body as shown above.
 *
 * **Semantics:**
 * - Each iteration: evaluate condition using current iter_arg values (via pl.cond)
 * - If condition is true, execute body
 * - Body yield values feed the next iteration
 * - When condition is false, return_vars get final iter_arg values
 *
 * **Key Relationships:**
 * - condition: Boolean expression evaluated each iteration using current iter_args
 * - iter_args: IterArg variables scoped to loop body, carry values between iterations
 * - return_vars: Var variables that capture final iteration values, accessible after loop
 * - Number of iter_args must equal number of return_vars
 * - Number of yielded values must equal number of iter_args
 */
class WhileStmt : public LoopStmt {
 public:
  /**
   * @brief Create a while loop statement
   *
   * @param condition Boolean condition expression
   * @param iter_args Iteration arguments (loop-carried values, scoped to loop body)
   * @param body Loop body statement (must yield values matching iter_args if non-empty)
   * @param return_vars Return variables (capture final values, accessible after loop)
   * @param span Source location
   */
  WhileStmt(ExprPtr condition, std::vector<IterArgPtr> iter_args, ControlFlowBodyPtr body,
            std::vector<VarPtr> return_vars, Span span, std::vector<std::string> leading_comments = {})
      : LoopStmt(std::move(iter_args), std::move(body), std::move(return_vars), std::move(span),
                 std::move(leading_comments)),
        condition_(std::move(condition)) {
    detail::CheckValueOperand(condition_, span_, "WhileStmt condition");
  }

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::WhileStmt; }
  [[nodiscard]] std::string TypeName() const override { return "WhileStmt"; }

  [[nodiscard]] StmtPtr WithBody(ControlFlowBodyPtr new_body) const override;
  [[nodiscard]] StmtPtr WithLoopState(std::vector<IterArgPtr> iter_args, ControlFlowBodyPtr body,
                                      std::vector<VarPtr> return_vars) const override;

  /**
   * @brief Get field descriptors for reflection-based visitation
   *
   * @return Tuple of field descriptors (condition as USUAL, iter_args as DEF, body as USUAL, return_vars as
   * DEF)
   */
  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(Stmt::GetFieldDescriptors(),
                          std::make_tuple(reflection::DefField(&WhileStmt::iter_args_, "iter_args"),
                                          reflection::UsualField(&WhileStmt::condition_, "condition"),
                                          reflection::UsualField(&WhileStmt::body_, "body"),
                                          reflection::DefField(&WhileStmt::return_vars_, "return_vars")));
  }

 public:
  ExprPtr condition_;  // Condition expression (evaluated each iteration)
};

using WhileStmtPtr = std::shared_ptr<const WhileStmt>;

/**
 * @brief Scope statement (abstract base — see derived classes below)
 *
 * Represents a scoped region of code with a specific execution context.
 * This is NOT a control flow node — it executes its body exactly once, linearly.
 *
 * **Class hierarchy** (issue #1047):
 * - `ScopeStmt` (abstract): common fields `name_hint_`, `body_`
 *   - `InCoreScopeStmt`: required `split_` (`SplitMode::None` = no split)
 *   - `ClusterScopeStmt`: no extra fields
 *   - `HierarchyScopeStmt`: required `level_`, optional `role_`
 *   - `SpmdScopeStmt`: required `core_num_`, `sync_start_` (default false)
 *   - `GraphScopeStmt`: no extra fields; `name_hint_` is the region name
 *
 * **Syntax:**
 * with pl.at(level=pl.Level.CORE_GROUP):    # InCore scope -> InCoreScopeStmt
 *     body
 * with pl.cluster():   # Cluster scope -> ClusterScopeStmt
 *     body
 * with pl.graph("layer"):  # Graph scope -> GraphScopeStmt
 *     body
 * with pl.at(level=pl.Level.HOST, role=pl.Role.SubWorker):  # -> HierarchyScopeStmt
 *     body
 * with pl.spmd(8):           # -> SpmdScopeStmt
 *     body
 * for i in pl.spmd(8):       # -> SpmdScopeStmt(body=InCoreScopeStmt(...))
 *     body
 *
 * **Semantics:**
 * - Marks a region of code as belonging to a specific scope (e.g., InCore, Cluster)
 * - Executes body exactly once (no iteration, no branching)
 * - Variables defined *before* the scope flow IN transparently (no iter_args /
 *   return_vars needed). For every subclass except ``RuntimeScopeStmt``,
 *   ``ConvertToSSA`` blocks scope-local newly-defined variables from
 *   driving escaping-variable promotion in *nested loops* inside the body
 *   (those promotions would emit unusable ``foo__FREE_VAR`` placeholders
 *   for an outer use site that the inner loop cannot reach). ``cur_``
 *   itself stays transparent in both directions, so sequential uses of a
 *   scope-local variable outside the scope still substitute to its
 *   in-scope SSA version. ``RuntimeScopeStmt`` is a thin ``pl.scope()``
 *   codegen wrapper and is fully transparent in both directions.
 * - OutlineIncoreScopes extracts InCore scopes into InCore functions
 * - OutlineClusterScopes extracts Cluster scopes into Group functions
 * - Hierarchy scopes are outlined into level-/role-annotated functions
 * - OutlineGraphScopes extracts Graph scopes into Graph functions
 */
class ScopeStmt : public Stmt {
 public:
  ScopeStmt(std::string name_hint, StmtPtr body, Span span, std::vector<std::string> leading_comments = {},
            std::vector<std::pair<std::string, std::any>> attrs = {})
      : Stmt(std::move(span), std::move(leading_comments)),
        name_hint_(std::move(name_hint)),
        body_(std::move(body)),
        attrs_(std::move(attrs)) {}

  /// Each derived class returns its ScopeKind. Used for switch-style dispatch.
  [[nodiscard]] virtual ScopeKind GetScopeKind() const = 0;

  [[nodiscard]] std::string TypeName() const override { return "ScopeStmt"; }

  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(Stmt::GetFieldDescriptors(),
                          std::make_tuple(reflection::UsualField(&ScopeStmt::name_hint_, "name_hint"),
                                          reflection::UsualField(&ScopeStmt::body_, "body"),
                                          reflection::UsualField(&ScopeStmt::attrs_, "attrs")));
  }

  /// Get a typed attribute value (returns default_value if key not found).
  template <typename T>
  [[nodiscard]] T GetAttr(const std::string& key, const T& default_value = T{}) const {
    for (const auto& [k, v] : attrs_) {
      if (k == key) return AnyCast<T>(v, "scope_stmt attr key: " + key);
    }
    return default_value;
  }

  /// Check if an attribute exists.
  [[nodiscard]] bool HasAttr(const std::string& key) const {
    return std::any_of(attrs_.begin(), attrs_.end(), [&key](const auto& pair) { return pair.first == key; });
  }

  /// Get all attributes.
  [[nodiscard]] const std::vector<std::pair<std::string, std::any>>& GetAttrs() const { return attrs_; }

 public:
  std::string name_hint_;  // User-provided scope name hint (empty = auto-generate)
  StmtPtr body_;           // The nested statements
  std::vector<std::pair<std::string, std::any>> attrs_;  // Scope-level metadata (key-value)
};

using ScopeStmtPtr = std::shared_ptr<const ScopeStmt>;

/**
 * @brief InCore scope: AICore sub-graph region.
 *
 * Carries the cross-core transfer `split` mode. `SplitMode::None` — the default —
 * is the single encoding of "no split"; there is no second, `nullopt` spelling
 * (issue #2205). Two encodings of one semantic state broke print -> parse:
 * the printer collapsed them (both emit no `optimizations=` entry) while
 * structural equality kept them apart.
 *
 * Whether the user *literally wrote* `optimizations=[pl.split(pl.SplitMode.NONE)]`
 * is a property of the source text, not of the IR, so it is checked where it is
 * visible — the parser, which rejects it on a scope that also holds
 * `pl.split_aiv` region(s). `OutlineIncoreScopes` keeps the same rejection for
 * the modes that survive into the IR (`split_ != SplitMode::None`).
 */
class InCoreScopeStmt : public ScopeStmt {
 public:
  InCoreScopeStmt(SplitMode split, std::string name_hint, StmtPtr body, Span span,
                  std::vector<std::string> leading_comments = {},
                  std::vector<std::pair<std::string, std::any>> attrs = {})
      : ScopeStmt(std::move(name_hint), std::move(body), std::move(span), std::move(leading_comments),
                  std::move(attrs)),
        split_(split) {}

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::InCoreScopeStmt; }
  [[nodiscard]] ScopeKind GetScopeKind() const override { return ScopeKind::InCore; }
  [[nodiscard]] std::string TypeName() const override { return "InCoreScopeStmt"; }

  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(ScopeStmt::GetFieldDescriptors(),
                          std::make_tuple(reflection::UsualField(&InCoreScopeStmt::split_, "split")));
  }

 public:
  SplitMode split_;  ///< Cross-core transfer split mode; None = no split
};

using InCoreScopeStmtPtr = std::shared_ptr<const InCoreScopeStmt>;

/**
 * @brief Cluster scope: co-scheduled AIC + AIV group.
 *
 * No kind-specific fields; only inherits `name_hint_` and `body_` from base.
 */
class ClusterScopeStmt : public ScopeStmt {
 public:
  ClusterScopeStmt(std::string name_hint, StmtPtr body, Span span,
                   std::vector<std::string> leading_comments = {},
                   std::vector<std::pair<std::string, std::any>> attrs = {})
      : ScopeStmt(std::move(name_hint), std::move(body), std::move(span), std::move(leading_comments),
                  std::move(attrs)) {}

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::ClusterScopeStmt; }
  [[nodiscard]] ScopeKind GetScopeKind() const override { return ScopeKind::Cluster; }
  [[nodiscard]] std::string TypeName() const override { return "ClusterScopeStmt"; }

  static constexpr auto GetFieldDescriptors() { return ScopeStmt::GetFieldDescriptors(); }
};

using ClusterScopeStmtPtr = std::shared_ptr<const ClusterScopeStmt>;

/// Register lexical scope; all metadata and body fields belong to ScopeStmt.
class RegScopeStmt : public ScopeStmt {
 public:
  RegScopeStmt(std::string name_hint, StmtPtr body, Span span, std::vector<std::string> leading_comments = {},
               std::vector<std::pair<std::string, std::any>> attrs = {})
      : ScopeStmt(std::move(name_hint), std::move(body), std::move(span), std::move(leading_comments),
                  NormalizeAttrs(std::move(attrs))) {}

  // Absent policy is the canonical default, including legacy serialized IR.
  [[nodiscard]] bool AutoSync() const {
    for (const auto& [key, value] : attrs_) {
      if (key == "auto_sync") return std::any_cast<bool>(value);
    }
    return true;
  }

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::RegScopeStmt; }
  [[nodiscard]] ScopeKind GetScopeKind() const override { return ScopeKind::Reg; }
  [[nodiscard]] std::string TypeName() const override { return "RegScopeStmt"; }

  static constexpr auto GetFieldDescriptors() { return ScopeStmt::GetFieldDescriptors(); }

 private:
  static std::vector<std::pair<std::string, std::any>> NormalizeAttrs(
      std::vector<std::pair<std::string, std::any>> attrs) {
    bool seen = false;
    attrs.erase(std::remove_if(attrs.begin(), attrs.end(),
                               [&seen](const auto& attr) {
                                 if (attr.first != "auto_sync") return false;
                                 CHECK(!seen) << "Duplicate auto_sync attribute";
                                 seen = true;
                                 const auto* value = std::any_cast<bool>(&attr.second);
                                 CHECK(value) << "RegScope auto_sync must be a bool";
                                 return *value;
                               }),
                attrs.end());
    return attrs;
  }
};

using RegScopeStmtPtr = std::shared_ptr<const RegScopeStmt>;

/**
 * @brief Graph scope: a recordable orchestration region.
 *
 * Marks a region whose task topology the `host_build_graph` runtime records on
 * its first execution and replays afterwards. `OutlineGraphScopes` extracts the
 * region into a `FunctionType::Graph` function and leaves a `Call` behind, so
 * the scope form is pure sugar over the function form: after that pass every
 * downstream consumer — `LegalizeGraphBoundary`, the Graph verifier, codegen —
 * sees exactly what `@pl.jit.graph` produces.
 *
 * `name_hint_` is the user-supplied region name and becomes the outlined
 * function's name, which codegen turns into the emitted symbol and hence the
 * runtime's graph key. It is therefore not optional the way it is on the other
 * scope kinds: the parser requires it.
 *
 * No kind-specific fields; only inherits `name_hint_` and `body_` from base.
 */
class GraphScopeStmt : public ScopeStmt {
 public:
  GraphScopeStmt(std::string name_hint, StmtPtr body, Span span,
                 std::vector<std::string> leading_comments = {},
                 std::vector<std::pair<std::string, std::any>> attrs = {})
      : ScopeStmt(std::move(name_hint), std::move(body), std::move(span), std::move(leading_comments),
                  std::move(attrs)) {}

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::GraphScopeStmt; }
  [[nodiscard]] ScopeKind GetScopeKind() const override { return ScopeKind::Graph; }
  [[nodiscard]] std::string TypeName() const override { return "GraphScopeStmt"; }

  static constexpr auto GetFieldDescriptors() { return ScopeStmt::GetFieldDescriptors(); }
};

using GraphScopeStmtPtr = std::shared_ptr<const GraphScopeStmt>;

/**
 * @brief Hierarchy scope: distributed-hierarchy region.
 *
 * Required `level`, optional `role`. Outlined into level-/role-annotated functions.
 */
class HierarchyScopeStmt : public ScopeStmt {
 public:
  HierarchyScopeStmt(Level level, std::optional<Role> role, std::string name_hint, StmtPtr body, Span span,
                     std::vector<std::string> leading_comments = {},
                     std::vector<std::pair<std::string, std::any>> attrs = {})
      : ScopeStmt(std::move(name_hint), std::move(body), std::move(span), std::move(leading_comments),
                  std::move(attrs)),
        level_(level),
        role_(role) {}

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::HierarchyScopeStmt; }
  [[nodiscard]] ScopeKind GetScopeKind() const override { return ScopeKind::Hierarchy; }
  [[nodiscard]] std::string TypeName() const override { return "HierarchyScopeStmt"; }

  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(ScopeStmt::GetFieldDescriptors(),
                          std::make_tuple(reflection::UsualField(&HierarchyScopeStmt::level_, "level"),
                                          reflection::UsualField(&HierarchyScopeStmt::role_, "role")));
  }

 public:
  Level level_;               ///< Hierarchy level (required)
  std::optional<Role> role_;  ///< Function role (Orchestrator or Worker)
};

using HierarchyScopeStmtPtr = std::shared_ptr<const HierarchyScopeStmt>;

/**
 * @brief SPMD dispatch scope.
 *
 * Required `core_num` expression; `sync_start` defaults to false.
 *
 * `core_num_` is a generic `ExprPtr` so compile-time-known integer
 * expressions (closure variables, closure arithmetic, etc.) flow through
 * the parser unchanged. Codegen emits it as a scalar C++ expression —
 * constants produce a literal, scalar Vars resolve to the enclosing scope's
 * parameter. `Simplify` folds closure-derived arithmetic to `ConstInt`
 * whenever possible.
 */
class SpmdScopeStmt : public ScopeStmt {
 public:
  SpmdScopeStmt(ExprPtr core_num, bool sync_start, std::string name_hint, StmtPtr body, Span span,
                std::vector<std::string> leading_comments = {},
                std::vector<std::pair<std::string, std::any>> attrs = {})
      : ScopeStmt(std::move(name_hint), std::move(body), std::move(span), std::move(leading_comments),
                  std::move(attrs)),
        core_num_(std::move(core_num)),
        sync_start_(sync_start) {
    INTERNAL_CHECK(core_num_ != nullptr) << "SpmdScopeStmt core_num must not be null";
    detail::CheckValueOperand(core_num_, span_, "SpmdScopeStmt core_num");
  }

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::SpmdScopeStmt; }
  [[nodiscard]] ScopeKind GetScopeKind() const override { return ScopeKind::Spmd; }
  [[nodiscard]] std::string TypeName() const override { return "SpmdScopeStmt"; }

  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(ScopeStmt::GetFieldDescriptors(),
                          std::make_tuple(reflection::UsualField(&SpmdScopeStmt::core_num_, "core_num"),
                                          reflection::UsualField(&SpmdScopeStmt::sync_start_, "sync_start")));
  }

 public:
  ExprPtr core_num_;  ///< SPMD block count expression
  bool sync_start_;   ///< Require sync-start for SPMD dispatch
};

using SpmdScopeStmtPtr = std::shared_ptr<const SpmdScopeStmt>;

/**
 * @brief Explicit AIV-split region: `for aiv_id in pl.split_aiv(2, mode=...)`.
 *
 * Marks a region dispatched across the 2 AIV subblocks. The mode selects how:
 *   - `UpDown` / `LeftRight` — *data-parallel*: the region's vector compute is
 *     halved on the split axis (rows / cols), so each lane processes one half.
 *   - `None` — *task-parallel*: NO halving. Both lanes run the full body for
 *     disjoint work the author selects via the `aiv_id` lane index (e.g. an
 *     `aiv_id`-strided loop). Useful when the region's tiles cannot be halved
 *     (unit dims) or when a reduction must stay full-width.
 *
 * Unlike the legacy whole-InCore-scope split, this is a structural region that
 * may appear anywhere in an InCore body — inside a pl.range/pl.pipeline loop or
 * an if. The region body begins with `aiv_id = tile.get_subblock_idx()`. The
 * node is lowered by LowerAutoVectorSplit and erased by ExpandMixedKernel; never reaches
 * codegen.
 *
 * A function holding at least one region is in MANUAL MODE: the regions are
 * authoritative for vector placement, so the AivSplitValid verifier rejects
 * vector compute outside every region (and cube compute inside one). Write one
 * region per vector phase — a phase that must stay full width goes in its own
 * `None` region.
 */
class SplitAivScopeStmt : public ScopeStmt {
 public:
  SplitAivScopeStmt(SplitMode split, int count, std::string name_hint, StmtPtr body, Span span,
                    std::vector<std::string> leading_comments = {},
                    std::vector<std::pair<std::string, std::any>> attrs = {})
      : ScopeStmt(std::move(name_hint), std::move(body), std::move(span), std::move(leading_comments),
                  std::move(attrs)),
        split_(split),
        count_(count) {
    // split_ == None is VALID: it marks a task-parallel dual-AIV region (no
    // halving; both lanes run the full body, dispatched via aiv_id). UpDown /
    // LeftRight are the data-parallel forms (vector compute halved on the split
    // axis). count_ is hardware-fixed at 2 (the two AIV lanes of one AICore).
    INTERNAL_CHECK(count_ == 2) << "SplitAivScopeStmt count must be 2 (AIV sub-core count), got " << count_;
  }

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::SplitAivScopeStmt; }
  [[nodiscard]] ScopeKind GetScopeKind() const override { return ScopeKind::SplitAiv; }
  [[nodiscard]] std::string TypeName() const override { return "SplitAivScopeStmt"; }

  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(ScopeStmt::GetFieldDescriptors(),
                          std::make_tuple(reflection::UsualField(&SplitAivScopeStmt::split_, "split"),
                                          reflection::UsualField(&SplitAivScopeStmt::count_, "count")));
  }

 public:
  SplitMode split_;  ///< None=task-parallel (no halving); UpDown/LeftRight=data-parallel halving
  int count_;        ///< AIV sub-core count (hardware-fixed at 2)
};

using SplitAivScopeStmtPtr = std::shared_ptr<const SplitAivScopeStmt>;

/**
 * @brief Runtime orchestration scope: a SIMPLER_SCOPE wrapper at codegen.
 *
 * Marks a region wrapped by the simpler runtime's SIMPLER_SCOPE block. The
 * ``manual_`` flag picks between two modes:
 *   - manual_ = false → SIMPLER_SCOPE()                       (auto-dep via TensorMap)
 *   - manual_ = true  → SIMPLER_SCOPE(ScopeMode::MANUAL)  (no auto-dep, explicit deps)
 *
 * Inside a manual=true region, the parser writes the ``deps=[tid1, tid2]``
 * list of a ``pl.submit(...)`` call into the typed ``Submit::deps_`` field
 * (each entry a ``Scalar[TASK_ID]`` Var — a prior submit's producer TaskId or
 * the ``None`` sentinel — or an ``Array[N, TASK_ID]`` from
 * ``pl.array.create(N, pl.TASK_ID)``); plain Calls never carry dep edges
 * (ManualDepsOnSubmitOnly invariant). Codegen packs those edges into a stack
 * ``TaskId[]`` array and emits a single
 * ``params.set_dependencies(arr, count)`` call before the kernel submit
 * (array entries contribute one slot each).
 *
 * The runtime forbids:
 *   - Manual scope nested inside another manual scope
 *   - Auto scope nested inside a manual scope (codegen suppresses the
 *     implicit ``SIMPLER_SCOPE()`` wrap on ForStmt/IfStmt bodies inside manual)
 */
class RuntimeScopeStmt : public ScopeStmt {
 public:
  RuntimeScopeStmt(bool manual, std::string name_hint, StmtPtr body, Span span,
                   std::vector<std::string> leading_comments = {},
                   std::vector<std::pair<std::string, std::any>> attrs = {})
      : ScopeStmt(std::move(name_hint), std::move(body), std::move(span), std::move(leading_comments),
                  std::move(attrs)),
        manual_(manual) {}

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::RuntimeScopeStmt; }
  [[nodiscard]] ScopeKind GetScopeKind() const override { return ScopeKind::Runtime; }
  [[nodiscard]] std::string TypeName() const override { return "RuntimeScopeStmt"; }

  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(ScopeStmt::GetFieldDescriptors(),
                          std::make_tuple(reflection::UsualField(&RuntimeScopeStmt::manual_, "manual")));
  }

 public:
  bool manual_;  ///< true = MANUAL scope; false = AUTO scope (default SIMPLER_SCOPE())
};

using RuntimeScopeStmtPtr = std::shared_ptr<const RuntimeScopeStmt>;

/**
 * @brief CommDomain scope: an HCCL window-buffer allocation region.
 *
 * Wraps the use sites of a set of ``pld.alloc_window_buffer`` slots that share
 * a dispatch device-coverage descriptor. Codegen lowers each instance to a
 * ``with orch.allocate_domain(name=..., workers=..., window_size=...,
 * buffers=[CommBufferSpec(...)]) as __comm_d<n>:`` block at the top of the
 * host orchestration function, then emits ``body_`` inside that block.
 *
 * ``devices_`` is the ascending-sorted set of worker indices into
 * ``DistributedConfig.device_ids`` covered by the scope. An empty vector
 * means "all devices" (resolved at runtime to ``*range(world_size)``).
 *
 * ``slots_`` is the ordered list of ``WindowBuffer`` allocations the scope
 * carves out of its window. WindowBuffer identity is preserved end-to-end:
 * the same ``shared_ptr<const WindowBuffer>`` stays threaded through every
 * ``DistributedTensorType::window_buffer_`` so that codegen can resolve a
 * dispatch's distributed tensor argument back to the enclosing scope.
 *
 * Synthesized by the ``MaterializeCommDomainScopes`` pass (formerly
 * ``CollectCommGroups``). The Python printer preserves it with the private
 * ``with pl._dump.comm_domain(...)`` syntax. The parser resolves slot
 * descriptors against the complete body without rerunning materialization.
 */
class CommDomainScopeStmt : public ScopeStmt {
 public:
  std::vector<int64_t> devices_;        ///< Covered worker indices (ascending); empty = all devices
  std::vector<WindowBufferPtr> slots_;  ///< Allocation slots in this scope (alloc-order)

  std::vector<std::string> engines_;  ///< Required async workspace engines

  CommDomainScopeStmt(std::vector<int64_t> devices, std::vector<WindowBufferPtr> slots, std::string name_hint,
                      StmtPtr body, Span span, std::vector<std::string> leading_comments = {},
                      std::vector<std::pair<std::string, std::any>> attrs = {},
                      std::vector<std::string> engines = {})
      : ScopeStmt(std::move(name_hint), std::move(body), std::move(span), std::move(leading_comments),
                  std::move(attrs)),
        devices_(std::move(devices)),
        slots_(std::move(slots)),
        engines_(std::move(engines)) {}

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::CommDomainScopeStmt; }
  [[nodiscard]] ScopeKind GetScopeKind() const override { return ScopeKind::CommDomain; }
  [[nodiscard]] std::string TypeName() const override { return "CommDomainScopeStmt"; }

  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(ScopeStmt::GetFieldDescriptors(),
                          std::make_tuple(reflection::UsualField(&CommDomainScopeStmt::devices_, "devices"),
                                          reflection::UsualField(&CommDomainScopeStmt::slots_, "slots"),
                                          reflection::UsualField(&CommDomainScopeStmt::engines_, "engines")));
  }
};

using CommDomainScopeStmtPtr = std::shared_ptr<const CommDomainScopeStmt>;

/**
 * @brief Evaluation statement
 *
 * Represents an expression executed as a statement: expr
 * where expr is an expression (typically a Call).
 * This is used for expressions that have side effects but no return value
 * (or return value is ignored).
 */
class EvalStmt : public Stmt {
 public:
  /**
   * @brief Create an evaluation statement
   *
   * @param expr Expression to execute
   * @param span Source location
   */
  EvalStmt(ExprPtr expr, Span span, std::vector<std::string> leading_comments = {})
      : Stmt(std::move(span), std::move(leading_comments)), expr_(std::move(expr)) {}

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::EvalStmt; }
  [[nodiscard]] std::string TypeName() const override { return "EvalStmt"; }

  /**
   * @brief Get field descriptors for reflection-based visitation
   *
   * @return Tuple of field descriptors (expr as USUAL field)
   */
  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(Stmt::GetFieldDescriptors(),
                          std::make_tuple(reflection::UsualField(&EvalStmt::expr_, "expr")));
  }

 public:
  ExprPtr expr_;  // Expression
};

using EvalStmtPtr = std::shared_ptr<const EvalStmt>;

/**
 * @brief Break statement
 *
 * Represents a break statement used to exit a loop: break
 */
class BreakStmt : public Stmt {
 public:
  explicit BreakStmt(Span span, std::vector<std::string> leading_comments = {})
      : Stmt(std::move(span), std::move(leading_comments)) {}

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::BreakStmt; }
  [[nodiscard]] std::string TypeName() const override { return "BreakStmt"; }

  static constexpr auto GetFieldDescriptors() { return Stmt::GetFieldDescriptors(); }
};

using BreakStmtPtr = std::shared_ptr<const BreakStmt>;

/**
 * @brief Continue statement
 *
 * Represents a continue statement used to skip to the next loop iteration: continue
 */
class ContinueStmt : public Stmt {
 public:
  explicit ContinueStmt(Span span, std::vector<std::string> leading_comments = {})
      : Stmt(std::move(span), std::move(leading_comments)) {}

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::ContinueStmt; }
  [[nodiscard]] std::string TypeName() const override { return "ContinueStmt"; }

  static constexpr auto GetFieldDescriptors() { return Stmt::GetFieldDescriptors(); }
};

using ContinueStmtPtr = std::shared_ptr<const ContinueStmt>;

/**
 * @brief Language carried by an InlineStmt body.
 */
enum class InlineLanguage : uint8_t {
  Python = 0,
};

/**
 * @brief Inline statement carrying a verbatim source body in a target language.
 *
 * Used to embed a block of source text (e.g. a SubWorker's Python body) directly
 * into the IR. Passes treat it as an opaque leaf — no children to traverse.
 */
class InlineStmt : public Stmt {
 public:
  InlineStmt(std::string body, InlineLanguage language, Span span,
             std::vector<std::string> leading_comments = {})
      : Stmt(std::move(span), std::move(leading_comments)), body_(std::move(body)), language_(language) {}

  [[nodiscard]] ObjectKind GetKind() const override { return ObjectKind::InlineStmt; }
  [[nodiscard]] std::string TypeName() const override { return "InlineStmt"; }

  static constexpr auto GetFieldDescriptors() {
    return std::tuple_cat(Stmt::GetFieldDescriptors(),
                          std::make_tuple(reflection::UsualField(&InlineStmt::body_, "body"),
                                          reflection::UsualField(&InlineStmt::language_, "language")));
  }

 public:
  std::string body_;
  InlineLanguage language_;
};

using InlineStmtPtr = std::shared_ptr<const InlineStmt>;

/**
 * @brief Attach leading comments to an existing statement
 *
 * Stmts are handed around as `shared_ptr<const Stmt>` to discourage mutation of
 * semantic fields, but `leading_comments_` is IgnoreField metadata that has no
 * effect on structural equality or hashing. This helper is the single sanctioned
 * mutation channel (e.g., for the Python parser attaching extracted comments
 * after building a stmt). The `const_cast` is safe because the helper requires
 * the caller already holds a StmtPtr referencing a concrete, owned stmt.
 *
 * Rejects `SeqStmts` targets: it is a transparent container and the printer
 * enforces that its leading_comments_ is always empty. Attach comments to an
 * inner stmt instead.
 *
 * Not thread-safe: concurrent callers must coordinate since the mutation is
 * performed through `const_cast` on the shared target.
 *
 * @param stmt Statement to annotate (must be non-null, not a SeqStmts)
 * @param comments Comment lines (without leading '#')
 * @return The same StmtPtr, with `leading_comments_` replaced by `comments`
 */
inline StmtPtr AttachLeadingComments(StmtPtr stmt, std::vector<std::string> comments) {
  CHECK(stmt) << "AttachLeadingComments: stmt must not be null";
  CHECK(stmt->GetKind() != ObjectKind::SeqStmts)
      << "AttachLeadingComments: cannot attach to SeqStmts; attach to an inner stmt instead";
  const_cast<Stmt&>(*stmt).leading_comments_ = std::move(comments);
  return stmt;
}

}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_STMT_H_
