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

#include "pypto/ir/transforms/utils/return_lineage_utils.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/gm_origin_analysis.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/result_alias_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/wrapper_call_utils.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {
namespace return_lineage {

using ParamIndex = size_t;

// A formal slot names an actual argument; a fresh slot owns the allocation it
// describes. Distinct calls instantiate that allocation at different sites.
struct FormalParamSlot {
  ParamIndex index;

  bool operator==(const FormalParamSlot& other) const { return index == other.index; }
  bool operator!=(const FormalParamSlot& other) const { return index != other.index; }
};

struct FreshAllocSlot {
  VarPtr allocation;

  bool operator==(const FreshAllocSlot& other) const { return allocation == other.allocation; }
  bool operator!=(const FreshAllocSlot& other) const { return allocation != other.allocation; }
};

using StorageReturnSlot = std::variant<FormalParamSlot, FreshAllocSlot>;
template <typename Slot>
using ReturnMap = std::vector<std::optional<Slot>>;
template <typename Slot>
using ReturnMapCache = std::unordered_map<const Function*, ReturnMap<Slot>>;

struct StorageTraceState {
  explicit StorageTraceState(std::unordered_set<const Function*> acyclic)
      : acyclic_callees(std::move(acyclic)) {}

  const std::unordered_set<const Function*> acyclic_callees;
  ReturnMapCache<StorageReturnSlot> return_maps;
  ReturnMapCache<StorageReturnSlot> tuple_maps;

  void RecordAllocation(const VarPtr& var) { allocations.emplace(var.get(), var); }

  std::optional<StorageReturnSlot> FindAllocation(const Var* root) const {
    auto it = allocations.find(root);
    if (it == allocations.end()) return std::nullopt;
    return FreshAllocSlot{it->second};
  }

  // An inline create has no defining Var. Cache its analysis-only root so
  // separate return queries for the same expression agree on its allocation.
  const Var* InlineAllocationRoot(const CallPtr& create) {
    auto& root = inline_allocations[create];
    if (!root) {
      root = std::make_shared<Var>("gm_allocation", create->GetType(), create->span_);
      RecordAllocation(root);
    }
    return root.get();
  }

  bool IsCallResult(const Var* var) const { return call_results.count(var) != 0; }

  // Returning two views of a local allocation retains one caller identity. A
  // loop revisiting the same call site conservatively retains that identity.
  VarPtr Instantiate(const ExprPtr& site, const VarPtr& local) {
    auto& instance = instances[{site, local}];
    if (!instance) {
      instance = std::make_shared<Var>(local->name_hint_, local->GetType(), site->span_);
      call_results.insert(instance.get());
      RecordAllocation(instance);
    }
    return instance;
  }

 private:
  std::unordered_map<const Var*, VarPtr> allocations;
  std::unordered_map<CallPtr, VarPtr> inline_allocations;
  std::unordered_set<const Var*> call_results;
  std::map<std::pair<ExprPtr, VarPtr>, VarPtr> instances;
};

StorageTraceSession::StorageTraceSession(std::unordered_set<const Function*> acyclic_callees)
    : state_(std::make_unique<StorageTraceState>(std::move(acyclic_callees))) {}
StorageTraceSession::~StorageTraceSession() = default;

namespace {

using op_predicates::IsBuiltinOp;

// Borrow the original operands without allocating a Call view for each tuple
// projection. Submit keeps its original compact argument list and result type.
struct CallLikeView {
  OpPtr op;
  const std::vector<ExprPtr>* args = nullptr;
  ExprPtr site;
};

CallLikeView AsCallLike(const ExprPtr& expr) {
  if (auto call = As<Call>(expr)) return {call->op_, &call->args_, expr};
  if (auto submit = As<Submit>(expr)) return {submit->op_, &submit->args_, expr};
  return {};
}

using ParamIndexMap = std::unordered_map<const Var*, ParamIndex>;

template <typename Slot>
Slot MakeFormalSlot(ParamIndex index) {
  if constexpr (std::is_same_v<Slot, StorageReturnSlot>) {
    return FormalParamSlot{index};
  } else {
    return index;
  }
}

ParamIndexMap IndexParams(const std::vector<VarPtr>& params) {
  ParamIndexMap result;
  result.reserve(params.size());
  for (size_t i = 0; i < params.size(); ++i) result.emplace(params[i].get(), i);
  return result;
}

// External functions have no executable IR body. Their result identities are
// a declaration contract, not an inference from the set of writable arguments.
// A missing contract is unambiguous only for a complete, ordered set of writable
// parameters; subsets and reordered results require explicit references.
template <typename Slot = ParamIndex>
ReturnMap<Slot> ExternalReturnedParamIndices(const FunctionPtr& func) {
  std::vector<VarPtr> returned;
  if (func->HasAttr(kAttrExternalReturnParams)) {
    returned = func->GetAttr<std::vector<VarPtr>>(kAttrExternalReturnParams);
  } else {
    if (func->return_types_.empty()) return {};
    for (size_t i = 0; i < func->params_.size(); ++i) {
      const auto direction = func->param_directions_[i];
      if (direction == ParamDirection::Out || direction == ParamDirection::InOut) {
        returned.push_back(func->params_[i]);
      }
    }
  }
  CHECK_SPAN(returned.size() == func->return_types_.size(), func->span_)
      << "External kernel '" << func->name_ << "' declares " << func->return_types_.size()
      << " results but its returned parameter contract has " << returned.size()
      << " entries. Declare the returned tensor parameters explicitly with " << kAttrExternalReturnParams;

  const auto param_indices = IndexParams(func->params_);
  ReturnMap<Slot> result;
  result.reserve(returned.size());
  for (size_t i = 0; i < returned.size(); ++i) {
    auto it = param_indices.find(returned[i].get());
    CHECK_SPAN(it != param_indices.end(), func->span_)
        << "External kernel '" << func->name_ << "' return " << i << " must reference its own parameter";
    const auto param_type = AsTensorTypeLike(returned[i]->GetType());
    const auto return_type = AsTensorTypeLike(func->return_types_[i]);
    CHECK_SPAN(param_type && return_type && param_type->dtype_ == return_type->dtype_ &&
                   param_type->shape_.size() == return_type->shape_.size(),
               func->span_)
        << "External kernel '" << func->name_ << "' return " << i
        << " must have the same tensor dtype and shape as its returned parameter";
    // MemRefs and lowering-specific views may differ after memory assignment;
    // the declaration promises the logical tensor shape, not storage metadata.
    for (size_t axis = 0; axis < param_type->shape_.size(); ++axis) {
      CHECK_SPAN(structural_equal(param_type->shape_[axis], return_type->shape_[axis]), func->span_)
          << "External kernel '" << func->name_ << "' return " << i
          << " has a different shape from its returned parameter at axis " << axis;
    }
    result.emplace_back(MakeFormalSlot<Slot>(it->second));
  }
  return result;
}

// Per-body index: topmost ReturnStmt, per-var defining AssignStmt, loop-carry
// edges (iter_arg / tensor return_var -> init value var), and optionally tensor
// IfStmt merge edges. Return queries and scope outlining share branch consensus.
class BodyIndexCollector : public IRVisitor {
 public:
  explicit BodyIndexCollector(bool collect_if_merges = false) : collect_if_merges_(collect_if_merges) {}

  ReturnStmtPtr first_return;
  std::vector<ReturnStmtPtr> returns;
  std::unordered_map<const Var*, AssignStmtPtr> var_def;
  std::unordered_map<const Var*, const Var*> carry_src;
  std::unordered_map<const Var*, ExprPtr> carry_yields;
  std::vector<const Var*> outer_tensor_carries;
  std::unordered_map<const Var*, std::vector<const Var*>> merge_srcs;
  std::unordered_map<const Var*, std::vector<ExprPtr>> tuple_merge_srcs;
  std::unordered_map<const Var*, std::pair<ExprPtr, ExprPtr>> tuple_carries;
  std::unordered_map<const Var*, IterArgPtr> tuple_carry_results;

 protected:
  void VisitStmt_(const ReturnStmtPtr& ret) override {
    if (!first_return) first_return = ret;
    returns.push_back(ret);
  }
  void VisitStmt_(const AssignStmtPtr& assign) override {
    if (assign->var_) {
      auto [it, inserted] = var_def.emplace(assign->var_.get(), assign);
      // A pre-SSA binding may have different definitions across control flow.
      // Null entries retain that ambiguity even after further assignments.
      if (!inserted) it->second = nullptr;
    }
    IRVisitor::VisitStmt_(assign);
  }
  void VisitStmt_(const SimtLaunchStmtPtr& launch) override {
    for (size_t i = 0; i < launch->results_.size(); ++i) {
      const auto& result = launch->results_[i];
      if (!AsTensorTypeLike(result->GetType())) continue;
      if (auto source = AsVarLike(launch->args_[launch->result_param_indices_[i]])) {
        carry_src[result.get()] = source.get();
      }
    }
    IRVisitor::VisitStmt_(launch);
  }
  void VisitStmt_(const ForStmtPtr& for_stmt) override {
    RecordCarries(for_stmt->iter_args_, for_stmt->return_vars_, for_stmt->body_);
    IRVisitor::VisitStmt_(for_stmt);
  }
  void VisitStmt_(const WhileStmtPtr& while_stmt) override {
    RecordCarries(while_stmt->iter_args_, while_stmt->return_vars_, while_stmt->body_);
    IRVisitor::VisitStmt_(while_stmt);
  }
  void VisitStmt_(const IfStmtPtr& if_stmt) override {
    if (collect_if_merges_) RecordMergeSources(if_stmt);
    IRVisitor::VisitStmt_(if_stmt);
  }

 private:
  void RecordCarries(const std::vector<IterArgPtr>& iter_args, const std::vector<VarPtr>& return_vars,
                     const ControlFlowBodyPtr& body) {
    const auto& yield = body;
    for (size_t i = 0; i < iter_args.size(); ++i) {
      if (!yield || i >= yield->yield_values_.size()) continue;
      const auto& carry = iter_args[i];
      if (As<TupleType>(carry->GetType())) {
        tuple_carries.emplace(carry.get(), std::make_pair(carry->initValue_, yield->yield_values_[i]));
        if (i < return_vars.size() && As<TupleType>(return_vars[i]->GetType())) {
          tuple_carry_results.emplace(return_vars[i].get(), carry);
        }
        continue;
      }
      auto init_var = AsVarLike(carry->initValue_);
      if (!init_var) continue;
      if (AsTensorTypeLike(carry->GetType()) && carry_yields.count(init_var.get())) {
        outer_tensor_carries.push_back(init_var.get());
      }
      carry_src[iter_args[i].get()] = init_var.get();
      carry_yields[iter_args[i].get()] = yield->yield_values_[i];
      // A loop result must pass the carry's identity proof, not bypass it by
      // pointing straight at the initializer. Scalar carries remain value-typed.
      if (i < return_vars.size() && AsTensorTypeLike(return_vars[i]->GetType())) {
        carry_src[return_vars[i].get()] = iter_args[i].get();
      }
    }
  }

  void RecordMergeSources(const IfStmtPtr& if_stmt) {
    if (!if_stmt->HasElse()) return;
    auto then_yield = if_stmt->then_body_;
    auto else_yield = if_stmt->else_body_;
    if (!then_yield || !else_yield) return;

    size_t count = std::min(
        {if_stmt->return_vars_.size(), then_yield->yield_values_.size(), else_yield->yield_values_.size()});
    for (size_t i = 0; i < count; ++i) {
      const auto& return_var = if_stmt->return_vars_[i];
      if (!return_var) continue;
      if (As<TupleType>(return_var->GetType())) {
        tuple_merge_srcs.emplace(return_var.get(), std::vector<ExprPtr>{then_yield->yield_values_[i],
                                                                        else_yield->yield_values_[i]});
        continue;
      }
      if (!AsTensorTypeLike(return_var->GetType())) continue;
      auto then_var = AsVarLike(then_yield->yield_values_[i]);
      auto else_var = AsVarLike(else_yield->yield_values_[i]);
      if (!then_var || !else_var) continue;
      merge_srcs.emplace(return_var.get(), std::vector<const Var*>{then_var.get(), else_var.get()});
    }
  }

  bool collect_if_merges_;
};

struct StorageQuery {
  StorageTraceState& session;
  const Function* caller;
};

// Share value return maps and recursion guards across nested SSA queries.
// Storage summaries instead belong to the session installed for one query.
struct TraceContext {
  std::vector<const Function*> call_stack;
  std::unordered_set<const Function*> active_functions;
  ReturnMapCache<ParamIndex> memo;
  std::unordered_map<const Function*, size_t> trailing_ctx_counts;
  std::optional<structural_comparison_detail::TypeComparisonCache> type_comparisons;
  size_t query_depth = 0;
  bool require_terminal_returns = false;
  // Strict queries must not reuse maps computed without recursive validation.
  ReturnMapCache<ParamIndex> strict_memo;

  ReturnMapCache<ParamIndex> strict_tuple_memo;

  const StorageQuery* storage = nullptr;

  bool CanSummarize(const Function* function) const {
    return !active_functions.count(function) &&
           (!storage || storage->session.acyclic_callees.count(function));
  }

  bool CanTraceInlineValues() const { return require_terminal_returns || storage; }

  const Function* StorageOwner() const {
    if (!storage) return nullptr;
    return call_stack.empty() ? storage->caller : call_stack.back();
  }

  template <typename Slot>
  ReturnMapCache<Slot>& ReturnMaps(bool project_tuple) {
    if constexpr (std::is_same_v<Slot, StorageReturnSlot>) {
      return project_tuple ? storage->session.tuple_maps : storage->session.return_maps;
    } else {
      if (project_tuple) return strict_tuple_memo;
      return require_terminal_returns ? strict_memo : memo;
    }
  }

  void ClearCache() {
    memo.clear();
    strict_memo.clear();
    strict_tuple_memo.clear();
    trailing_ctx_counts.clear();
    type_comparisons.reset();
  }
};

TraceContext& Ctx() {
  thread_local TraceContext ctx;
  return ctx;
}

// Keep callee maps alive while a batch traces several independent Vars. A
// nested function query must not clear maps still needed by the outer batch.
using TraceQueryGuard = ScopedTraceCache;

// Map a callee parameter back to its actual argument using Submit::args_'s
// prefix / omitted-Out gap / CommCtx suffix contract. Call's full coverage is
// the gap==0 case; wrapper Call views use this same compact-list mapping.
ExprPtr ParamArgument(const CallLikeView& call, const FunctionPtr& callee, ParamIndex param_index) {
  if (!call.args || param_index >= callee->params_.size()) return nullptr;
  const auto& args = *call.args;
  auto& counts = Ctx().trailing_ctx_counts;
  auto [it, inserted] = counts.try_emplace(callee.get(), 0);
  if (inserted) it->second = transform_utils::TrailingCommCtxParamCount(callee);
  const size_t ctx_count = it->second;
  if (args.size() < ctx_count || args.size() > callee->params_.size()) return nullptr;
  const size_t prefix = args.size() - ctx_count;
  if (param_index < prefix) return args[param_index];
  if (param_index < callee->params_.size() - ctx_count) return nullptr;
  return args[param_index - (callee->params_.size() - args.size())];
}

ExprPtr ResolveReturnSlot(const CallLikeView& call, const FunctionPtr& callee, ParamIndex formal) {
  return ParamArgument(call, callee, formal);
}

ExprPtr ResolveReturnSlot(const CallLikeView& call, const FunctionPtr& callee,
                          const StorageReturnSlot& slot) {
  if (const auto* formal = std::get_if<FormalParamSlot>(&slot)) {
    return ParamArgument(call, callee, formal->index);
  }
  return Ctx().storage->session.Instantiate(call.site, std::get<FreshAllocSlot>(slot).allocation);
}

template <typename Slot = ParamIndex>
ReturnMap<Slot> ReturnedSlotsImpl(const FunctionPtr& func, const ProgramPtr& program,
                                  bool project_tuple = false);

// Avoid copying an entire tuple return map for each TupleGetItem in a batch.
template <typename Slot = ParamIndex>
const ReturnMap<Slot>& CachedReturnedSlots(const FunctionPtr& func, const ProgramPtr& program,
                                           bool project_tuple = false) {
  static const ReturnMap<Slot> empty;
  auto& ctx = Ctx();
  if (!func || !func->body_ || !ctx.CanSummarize(func.get())) return empty;
  auto& maps = ctx.ReturnMaps<Slot>(project_tuple);
  if (auto it = maps.find(func.get()); it != maps.end()) {
    return it->second;
  }
  auto result = ReturnedSlotsImpl<Slot>(func, program, project_tuple);
  return maps.emplace(func.get(), std::move(result)).first->second;
}

ReturnMap<ParamIndex> ReturnedParamIndicesImpl(const FunctionPtr& func, const ProgramPtr& program,
                                               bool project_tuple = false) {
  return ReturnedSlotsImpl<ParamIndex>(func, program, project_tuple);
}

const ReturnMap<ParamIndex>& CachedReturnedParamIndices(const FunctionPtr& func, const ProgramPtr& program,
                                                        bool project_tuple = false) {
  return CachedReturnedSlots<ParamIndex>(func, program, project_tuple);
}

// A single tuple-valued return occupies one flat slot. For an element query,
// project it separately, including for inferred tuple signatures. A scalar
// query may follow a call only when its flat map has exactly one result.
template <typename Slot>
ExprPtr ResolveCallResultImpl(const CallLikeView& call, const FunctionPtr& callee, const ProgramPtr& program,
                              std::optional<size_t> position) {
  bool project_tuple = false;
  if (position) {
    const bool can_project = Ctx().CanTraceInlineValues() && As<Call>(call.site);
    if (HasSingleTupleReturn(callee) && !can_project) return nullptr;
    project_tuple = HasSingleTupleReturn(callee) ||
                    (can_project && callee->return_types_.empty() && As<TupleType>(call.site->GetType()) &&
                     CachedReturnedSlots<Slot>(callee, program).size() == 1);
  }
  const auto& map = CachedReturnedSlots<Slot>(callee, program, project_tuple);
  const size_t pos = position.value_or(0);
  if ((!position && map.size() != 1) || pos >= map.size()) return nullptr;
  const auto& slot = map[pos];
  return slot ? ResolveReturnSlot(call, callee, *slot) : nullptr;
}

ExprPtr ResolveCallResult(const CallLikeView& call, const FunctionPtr& callee, const ProgramPtr& program,
                          std::optional<size_t> position = std::nullopt) {
  if (Ctx().storage) return ResolveCallResultImpl<StorageReturnSlot>(call, callee, program, position);
  return ResolveCallResultImpl<ParamIndex>(call, callee, program, position);
}

struct VarLineage {
  const Var* root = nullptr;
  TypePtr returned_type;
  size_t proof = 0;
};
using VarRootMap = std::unordered_map<const Var*, VarLineage>;
using TupleSourceMap = std::unordered_map<const Expr*, ExprPtr>;

struct LineageMemo {
  // Only the leading roots are formals; trailing designated local definitions
  // are valid storage origins and must not be rejected as rebound parameters.
  std::optional<size_t> formal_param_count;
  const StorageAliases* storage_aliases = nullptr;
  VarRootMap var_roots;
  std::unordered_map<const Expr*, VarLineage> expr_roots;
  TupleSourceMap tuple_sources;
  std::unordered_map<const Var*, std::unordered_map<int64_t, VarLineage>> tuple_control_roots;

  // Value rewrites must also preserve descriptor metadata; storage-only users
  // can accept any descriptor of the same proven root at an induction step.
  bool PreservesCarry(const VarLineage& initial, const VarLineage& yielded) const {
    return initial.root == yielded.root &&
           (storage_aliases || (initial.returned_type && yielded.returned_type &&
                                structural_equal(initial.returned_type, yielded.returned_type)));
  }

  // Cached roots name the assumption they actually depend on. Successful
  // proofs discharge their own induction and retain only observed ancestor
  // assumptions; lexical nesting alone must not invalidate independent work.
  // Union/find keeps cache invalidation lazy. Dependency heaps are melded on
  // discharge, so each observed edge costs O(log N), without copying sets.
  struct Proof {
    size_t parent;
    size_t depth;
    bool rejected = false;
    size_t dependencies = 0;
  };
  std::vector<Proof> proofs{{0, 0}};
  size_t active_proof = 0;

  size_t ResolveProof(size_t proof) {
    size_t root = proof;
    while (proofs[root].parent != root) root = proofs[root].parent;
    while (proof != root) {
      const size_t next = proofs[proof].parent;
      proofs[proof].parent = root;
      proof = next;
    }
    return root;
  }

  bool IsUsable(VarLineage& lineage) {
    lineage.proof = ResolveProof(lineage.proof);
    return !proofs[lineage.proof].rejected;
  }

  // A leftist max-heap retains all actual dependencies while selecting the
  // deepest active ancestor. Nodes have one heap owner; melding moves ownership
  // in O(log N). Rank zero denotes an empty heap. Duplicate edges are allowed
  // and removed once when their assumption is selected for discharge.
  struct Dependency {
    size_t proof;
    size_t left;
    size_t right;
    size_t rank;
  };
  std::vector<Dependency> dependencies{{0, 0, 0, 0}};

  size_t MeldDependencies(size_t lhs, size_t rhs) {
    if (lhs == 0) return rhs;
    if (rhs == 0) return lhs;
    if (proofs[dependencies[lhs].proof].depth < proofs[dependencies[rhs].proof].depth) {
      std::swap(lhs, rhs);
    }
    dependencies[lhs].right = MeldDependencies(dependencies[lhs].right, rhs);
    if (dependencies[dependencies[lhs].left].rank < dependencies[dependencies[lhs].right].rank) {
      std::swap(dependencies[lhs].left, dependencies[lhs].right);
    }
    dependencies[lhs].rank = dependencies[dependencies[lhs].right].rank + 1;
    return lhs;
  }

  void RecordDependency(size_t proof) {
    proof = ResolveProof(proof);
    if (active_proof == 0 || proof == 0 || proof == active_proof) return;
    dependencies.push_back({proof, 0, 0, 1});
    proofs[active_proof].dependencies =
        MeldDependencies(proofs[active_proof].dependencies, dependencies.size() - 1);
  }

  void AcceptProof(size_t proof) {
    size_t pending = proofs[proof].dependencies;
    proofs[proof].dependencies = 0;
    if (pending == 0) {
      proofs[proof].parent = 0;
      return;
    }
    // Dependencies refer only to active ancestors, so their depths remain
    // stable until this proof closes. Retain the deepest one as the cache
    // token and move every other requirement into it before it can close.
    const size_t parent = dependencies[pending].proof;
    do {
      pending = MeldDependencies(dependencies[pending].left, dependencies[pending].right);
    } while (pending != 0 && dependencies[pending].proof == parent);
    proofs[proof].parent = parent;
    proofs[parent].dependencies = MeldDependencies(proofs[parent].dependencies, pending);
  }

  size_t MergeProofs(size_t lhs, size_t rhs) {
    lhs = ResolveProof(lhs);
    rhs = ResolveProof(rhs);
    return proofs[lhs].depth >= proofs[rhs].depth ? lhs : rhs;
  }
};

ExprPtr ResolveTupleSource(ExprPtr expr, const BodyIndexCollector& index, const ProgramPtr& program,
                           TupleSourceMap& memo);

// Select an original expression, rather than inventing an SSA binding. This
// lets direct projections and assigned projections share the same lineage.
ExprPtr ResolveTupleElement(const ExprPtr& tuple, int64_t position, const BodyIndexCollector& index,
                            const ProgramPtr& program, TupleSourceMap& memo) {
  if (position < 0) return nullptr;
  auto source = ResolveTupleSource(tuple, index, program, memo);
  if (!source) return nullptr;
  size_t pos = static_cast<size_t>(position);
  if (auto make_tuple = As<MakeTuple>(source)) {
    return pos < make_tuple->elements_.size() ? make_tuple->elements_[pos] : nullptr;
  }

  auto call = AsCallLike(source);
  if (!call.args) return nullptr;
  if (const auto* entry = LookupOpEntry(call.op)) {
    // A functional tuple may return an existing GM destination alongside a
    // fresh event. Only the declared element inherits the operand's lineage.
    const auto& aliases = entry->GetTupleResultAliases();
    auto alias = aliases.find(pos);
    return alias != aliases.end() && alias->second < call.args->size() ? (*call.args)[alias->second]
                                                                       : nullptr;
  }
  if (IsBuiltinOp(call.op->name_)) return nullptr;
  auto callee = program ? program->GetFunction(call.op->name_) : nullptr;
  if (!callee) return nullptr;
  return ResolveCallResult(call, callee, program, pos);
}

// Tuple aliases and nested projections can share arbitrarily long prefixes.
// Compress each source chain once, including failures and provisional cycle
// entries, so querying many projections never rescans their common prefix.
ExprPtr ResolveTupleSource(ExprPtr expr, const BodyIndexCollector& index, const ProgramPtr& program,
                           TupleSourceMap& memo) {
  std::vector<const Expr*> path;
  auto finish = [&](const ExprPtr& source) {
    for (const auto* item : path) memo[item] = source;
    return source;
  };
  while (expr) {
    if (auto it = memo.find(expr.get()); it != memo.end()) {
      return finish(it->second);
    }
    memo.emplace(expr.get(), nullptr);
    path.push_back(expr.get());
    if (auto var = AsVarLike(expr)) {
      if (index.tuple_merge_srcs.count(var.get()) || index.tuple_carries.count(var.get())) {
        return finish(expr);
      }
      if (auto carry = index.tuple_carry_results.find(var.get()); carry != index.tuple_carry_results.end()) {
        expr = carry->second;
        continue;
      }
      auto def = index.var_def.find(var.get());
      if (def == index.var_def.end() || !def->second) return finish(nullptr);
      expr = def->second->value_;
    } else if (auto projection = As<TupleGetItemExpr>(expr)) {
      expr = ResolveTupleElement(projection->tuple_, projection->index_, index, program, memo);
    } else {
      return finish(expr);
    }
  }
  return finish(nullptr);
}

VarLineage TraceExpr(const ExprPtr& expr, const BodyIndexCollector& index, const ParamIndexMap& param_indices,
                     const ProgramPtr& program, LineageMemo& memo);

// A pre-SSA formal may be assigned the result of a write through that same
// argument. Accept only a unique definition with an exact same-typed, direct
// destination identity; do not make arbitrary rebinding or multi-defs precise.
bool IsUniqueFormalSelfWriteback(const Var* var, const BodyIndexCollector& index, const ProgramPtr& program,
                                 TupleSourceMap& memo) {
  auto def = index.var_def.find(var);
  if (def == index.var_def.end() || !def->second) return false;
  auto value = def->second->value_;
  if (!structural_equal(value->GetType(), var->GetType())) return false;
  if (auto projection = As<TupleGetItemExpr>(value)) {
    value = ResolveTupleElement(projection->tuple_, projection->index_, index, program, memo);
  }
  if (value.get() == var) return true;
  auto call = AsCallLike(value);
  if (!call.args) return false;
  if (auto source = As<Call>(value)) {
    if (auto aliased = ResultAliasedArgIndex(source)) {
      return source->args_[*aliased].get() == var;
    }
  }
  if (IsBuiltinOp(call.op->name_)) return false;
  auto callee = program ? program->GetFunction(call.op->name_) : nullptr;
  if (!callee || callee->return_types_.size() != 1) return false;
  return ResolveCallResult(call, callee, program).get() == var;
}

std::optional<size_t> WritebackArgument(const CallPtr& call) {
  if (!call) return std::nullopt;
  if (auto index = op_predicates::BuiltinWritebackArgIndex(call->op_, call->args_.size())) return index;
  // Composite collectives also declare their logical destination window.
  return ResultAliasedArgIndex(call);
}

template <typename Source, typename Trace>
VarLineage TraceBranchConsensus(const std::vector<Source>& sources, Trace trace, LineageMemo& memo) {
  VarLineage merged;
  for (const auto& source : sources) {
    auto branch = trace(source);
    merged.proof = memo.MergeProofs(merged.proof, branch.proof);
    if (!branch.root || (merged.root && branch.root != merged.root)) return {nullptr, nullptr, merged.proof};
    if (!merged.root) {
      merged.returned_type = branch.returned_type;
    } else if (!merged.returned_type || !branch.returned_type ||
               !structural_equal(merged.returned_type, branch.returned_type)) {
      merged.returned_type = nullptr;
    }
    merged.root = branch.root;
  }
  return merged;
}

std::optional<VarLineage> TraceTupleControlElement(const ExprPtr& tuple, int64_t position,
                                                   const BodyIndexCollector& index,
                                                   const ParamIndexMap& param_indices,
                                                   const ProgramPtr& program, LineageMemo& memo) {
  if ((!Ctx().require_terminal_returns && !memo.storage_aliases) || position < 0) return std::nullopt;
  const auto source = AsVarLike(ResolveTupleSource(tuple, index, program, memo.tuple_sources));
  if (!source) return std::nullopt;
  auto merge = index.tuple_merge_srcs.find(source.get());
  auto carry = index.tuple_carries.find(source.get());
  if (merge == index.tuple_merge_srcs.end() && carry == index.tuple_carries.end()) return std::nullopt;

  auto& slots = memo.tuple_control_roots[source.get()];
  if (auto it = slots.find(position); it != slots.end()) {
    if (memo.IsUsable(it->second)) {
      memo.RecordDependency(it->second.proof);
      return it->second;
    }
    slots.erase(it);
  }
  slots.emplace(position, VarLineage{nullptr, nullptr, memo.active_proof});
  auto trace_element = [&](const ExprPtr& value) {
    if (auto nested = TraceTupleControlElement(value, position, index, param_indices, program, memo)) {
      return *nested;
    }
    auto selected = ResolveTupleElement(value, position, index, program, memo.tuple_sources);
    return TraceExpr(selected, index, param_indices, program, memo);
  };
  VarLineage result;
  if (merge != index.tuple_merge_srcs.end()) {
    result = TraceBranchConsensus(merge->second, trace_element, memo);
  } else if (auto initial = trace_element(carry->second.first); initial.root) {
    // Validate the induction for this element. The provisional lineage is
    // visible to projections of the iter arg while tracing its yield.
    const size_t enclosing_proof = memo.active_proof;
    const size_t proof = memo.proofs.size();
    memo.proofs.push_back({proof, memo.proofs[enclosing_proof].depth + 1});
    memo.active_proof = proof;
    memo.RecordDependency(initial.proof);
    slots[position] = {initial.root, initial.returned_type, proof};
    const auto yielded = trace_element(carry->second.second);
    memo.active_proof = enclosing_proof;
    if (memo.PreservesCarry(initial, yielded)) {
      memo.AcceptProof(proof);
      result = {initial.root, initial.returned_type, proof};
    } else {
      memo.proofs[proof].rejected = true;
    }
  }
  slots[position] = result;
  memo.RecordDependency(result.proof);
  return result;
}

// Trace each body var once, caching both roots and failures across branch arms
// and return values. A provisional empty lineage stops cycles without copying
// the active path at every merge. Alias chains remain iterative.
VarLineage TraceVar(const Var* var, const BodyIndexCollector& index, const ParamIndexMap& param_indices,
                    const ProgramPtr& program, LineageMemo& memo) {
  // Aliases and validated user calls forward their source type. Builtin
  // writebacks retain their own final type, allowing intermediate narrowing
  // followed by restoration without poisoning the cached storage lineage.
  auto& roots = memo.var_roots;
  std::vector<std::pair<const Var*, bool>> path;
  auto finish = [&](const Var* root, TypePtr returned_type = nullptr, size_t proof = 0) {
    VarLineage lineage{root, std::move(returned_type), proof};
    for (auto it = path.rbegin(); it != path.rend(); ++it) {
      if (!it->second) lineage.returned_type = it->first->GetType();
      roots[it->first] = lineage;
    }
    memo.RecordDependency(lineage.proof);
    return lineage;
  };
  while (var) {
    if (auto it = roots.find(var); it != roots.end()) {
      if (memo.IsUsable(it->second)) {
        return finish(it->second.root, it->second.returned_type, it->second.proof);
      }
      roots.erase(it);
    }
    roots.emplace(var, VarLineage{nullptr, nullptr, memo.active_proof});
    path.emplace_back(var, false);
    if (param_indices.count(var)) {
      // A reassigned formal no longer denotes its original argument at every
      // use. SSA conversion gives those definitions distinct identities.
      if (param_indices.at(var) < memo.formal_param_count.value_or(param_indices.size()) &&
          index.var_def.count(var) && !IsUniqueFormalSelfWriteback(var, index, program, memo.tuple_sources)) {
        return finish(nullptr);
      }
      if (memo.storage_aliases) {
        const auto rep = memo.storage_aliases->find(var);
        if (rep != memo.storage_aliases->end()) return finish(rep->second);
      }
      return finish(var);
    }

    if (auto merge_it = index.merge_srcs.find(var); merge_it != index.merge_srcs.end()) {
      auto merged = TraceBranchConsensus(
          merge_it->second,
          [&](const Var* source) { return TraceVar(source, index, param_indices, program, memo); }, memo);
      // Storage consensus may survive narrowed views; an outer writeback
      // can still restore the final type when branch metadata differs.
      path.back().second = merged.root != nullptr;
      return finish(merged.root, std::move(merged.returned_type), merged.proof);
    }

    if (auto carry_it = index.carry_src.find(var); carry_it != index.carry_src.end()) {
      if (auto yield_it = index.carry_yields.find(var); yield_it != index.carry_yields.end()) {
        auto initial = TraceVar(carry_it->second, index, param_indices, program, memo);
        if (!initial.root) return finish(nullptr);
        const size_t enclosing_proof = memo.active_proof;
        const size_t proof = memo.proofs.size();
        memo.proofs.push_back({proof, memo.proofs[enclosing_proof].depth + 1});
        memo.active_proof = proof;
        memo.RecordDependency(initial.proof);
        const auto provisional = roots.at(var);
        // The query may enter through a writeback inside this carry (e.g.
        // the first of several unrolled stores). Seed that proven alias prefix
        // too; leaving its provisional failure cached would reject the valid
        // induction when the yield traces back through the same prefix.
        finish(initial.root, initial.returned_type, proof);
        auto yielded = TraceExpr(yield_it->second, index, param_indices, program, memo);
        const bool preserved = memo.PreservesCarry(initial, yielded);
        roots[var] = provisional;
        memo.active_proof = enclosing_proof;
        if (!preserved) {
          memo.proofs[proof].rejected = true;
          // Unknown is conservative in every proof context. Keep rejected
          // carries as stable negative entries, so other return positions do
          // not repeatedly retrace a rejected cycle's remaining suffix.
          return finish(nullptr);
        }
        memo.AcceptProof(proof);
        path.back().second = true;
        // AcceptProof preserves observed outer dependencies, including ones
        // reached through a nested successful proof. Independent chains now
        // resolve to proof zero and survive unrelated outer rejection.
        return finish(initial.root, initial.returned_type, proof);
      }
      var = carry_it->second;
      continue;
    }

    if (memo.storage_aliases && Ctx().storage->session.IsCallResult(var)) return finish(var);
    auto def_it = index.var_def.find(var);
    if (def_it == index.var_def.end() || !def_it->second) return finish(nullptr);
    const auto& value = def_it->second->value_;

    if (memo.storage_aliases) {
      const auto call = As<Call>(value);
      if (call && !As<GlobalVar>(call->op_) && IsOp(call, "tensor.create")) {
        Ctx().storage->session.RecordAllocation(def_it->second->var_);
        return finish(var);
      }
      const auto view = memo.storage_aliases->find(var);
      if (view != memo.storage_aliases->end()) {
        path.back().second = true;
        var = view->second;
        continue;
      }
      if (auto source = GetGmViewStorageSource(call, HasOrchestrationBody(Ctx().StorageOwner()));
          source && AsTensorTypeLike(var->GetType())) {
        path.back().second = true;
        if (auto source_var = AsVarLike(source)) {
          var = source_var.get();
          continue;
        }
        auto lineage = TraceExpr(source, index, param_indices, program, memo);
        return finish(lineage.root, lineage.returned_type, lineage.proof);
      }
    }
    if (auto rhs_var = AsVarLike(value)) {
      path.back().second = true;
      var = rhs_var.get();
      continue;
    }

    if (auto projection = As<TupleGetItemExpr>(value)) {
      path.back().second = true;
      if (auto merged = TraceTupleControlElement(projection->tuple_, projection->index_, index, param_indices,
                                                 program, memo)) {
        return finish(merged->root, merged->returned_type, merged->proof);
      }
      auto selected =
          ResolveTupleElement(projection->tuple_, projection->index_, index, program, memo.tuple_sources);
      if (auto source_var = AsVarLike(selected)) {
        var = source_var.get();
        continue;
      }
      auto lineage = TraceExpr(selected, index, param_indices, program, memo);
      return finish(lineage.root, lineage.returned_type, lineage.proof);
    }

    // A Submit value is the whole (results..., TaskId) tuple. Only an
    // explicit projection can alias a tensor parameter, never the container.
    if (As<Submit>(value)) return finish(nullptr);
    if (auto call = AsCallLike(value); call.args) {
      const auto& args = *call.args;
      const std::string& op_name = call.op->name_;
      // Builtin output-side ops bind a fresh SSA var to an existing buffer, so
      // the result inherits that argument's param lineage.
      const auto aliased = WritebackArgument(As<Call>(value));
      if (aliased) {
        auto arg_var = AsVarLike(args[*aliased]);
        if (!arg_var) {
          auto lineage = TraceExpr(args[*aliased], index, param_indices, program, memo);
          return finish(lineage.root, lineage.returned_type, lineage.proof);
        }
        var = arg_var.get();
        continue;
      }
      // Any other builtin stops the walk — including buffer-aliasing views
      // (`tensor.view`, `tile.slice`, ...). A view lands in its source's buffer
      // but carries a different shape / tensor_view, so `NormalizeReturnOrder`
      // cannot use it: rewriting `return view(p, [1, 17])` to `return p` would
      // return the wrong shape.
      //
      // Consumers must not read that stop as "this value is unrelated to any
      // param". Two of them care about different things than the rewrite does,
      // and views are imprecise for both:
      //   - `ReturnParamsExplicit` treats a nullopt position as a fresh
      //     kernel-allocated tensor. A view-shaped writeback is not fresh — it
      //     already lives in the param's buffer.
      //   - identity lineage (which comm domain a DistributedTensor belongs to)
      //     *does* follow views, because the view propagates `window_buffer_`
      //     verbatim; `MaterializeDistTensorCtx` layers that on top of this walk.
      // Splitting writeback lineage from identity lineage would fix both; until
      // then, downstream buffer identity is recovered by the MemRef layer.
      if (!IsBuiltinOp(op_name)) {
        // Single-result user call: continue from the arg the callee returns.
        auto callee = program ? program->GetFunction(op_name) : nullptr;
        if (!callee) return finish(nullptr);
        auto source = ResolveCallResult(call, callee, program);
        auto arg_var = AsVarLike(source);
        path.back().second = true;
        if (!arg_var) {
          auto lineage = TraceExpr(source, index, param_indices, program, memo);
          return finish(lineage.root, lineage.returned_type, lineage.proof);
        }
        var = arg_var.get();
        continue;
      }
      return finish(nullptr);
    }
    return finish(nullptr);
  }
  return finish(nullptr);
}

VarLineage TraceExpr(const ExprPtr& expr, const BodyIndexCollector& index, const ParamIndexMap& param_indices,
                     const ProgramPtr& program, LineageMemo& memo) {
  if (!expr) return {};
  if (auto var = AsVarLike(expr)) return TraceVar(var.get(), index, param_indices, program, memo);
  if (auto it = memo.expr_roots.find(expr.get()); it != memo.expr_roots.end()) {
    if (memo.IsUsable(it->second)) {
      memo.RecordDependency(it->second.proof);
      return it->second;
    }
    memo.expr_roots.erase(it);
  }
  memo.expr_roots.emplace(expr.get(), VarLineage{nullptr, nullptr, memo.active_proof});
  VarLineage lineage;
  if (auto projection = As<TupleGetItemExpr>(expr)) {
    // Non-strict lineage is consumed by rewrites and their verifiers. An
    // inline producer must first be flattened so replacing its projection
    // cannot erase the call and its side effects.
    if (auto merged = TraceTupleControlElement(projection->tuple_, projection->index_, index, param_indices,
                                               program, memo)) {
      lineage = *merged;
    } else if (Ctx().CanTraceInlineValues() || !transform_utils::ExprContainsCallLike(expr)) {
      auto selected =
          ResolveTupleElement(projection->tuple_, projection->index_, index, program, memo.tuple_sources);
      lineage = TraceExpr(selected, index, param_indices, program, memo);
    }
  } else if (Ctx().CanTraceInlineValues()) {
    // Read-only queries can inspect an inline producer without erasing it.
    // Its writeback or storage view has the same source as an assigned call.
    if (const auto call = As<Call>(expr); call && AsTensorTypeLike(call->GetType())) {
      const auto* owner = Ctx().StorageOwner();
      const auto source = owner ? GetGmViewStorageSource(call, HasOrchestrationBody(owner)) : nullptr;
      if (owner && !As<GlobalVar>(call->op_) && IsOp(call, "tensor.create")) {
        lineage = {Ctx().storage->session.InlineAllocationRoot(call), call->GetType()};
      } else if (source) {
        lineage = TraceExpr(source, index, param_indices, program, memo);
      } else if (const auto aliased = WritebackArgument(call)) {
        lineage = TraceExpr(call->args_[*aliased], index, param_indices, program, memo);
        lineage.returned_type = call->GetType();
      } else if (!IsBuiltinOp(call->op_->name_)) {
        auto result = ResolveTupleElement(expr, 0, index, program, memo.tuple_sources);
        lineage = TraceExpr(result, index, param_indices, program, memo);
      }
    }
  }
  memo.expr_roots[expr.get()] = lineage;
  memo.RecordDependency(lineage.proof);
  return lineage;
}

template <typename Slot>
std::optional<Slot> ClassifyRoot(const Var* root, const ParamIndexMap& param_indices) {
  if (auto it = param_indices.find(root); it != param_indices.end()) {
    return MakeFormalSlot<Slot>(it->second);
  }
  if constexpr (std::is_same_v<Slot, StorageReturnSlot>) return Ctx().storage->session.FindAllocation(root);
  return std::nullopt;
}

template <typename Slot = ParamIndex>
ReturnMap<Slot> TraceIndexedExprsToSlots(const std::vector<ExprPtr>& exprs, const BodyIndexCollector& index,
                                         const ParamIndexMap& param_indices, const ProgramPtr& program,
                                         std::optional<size_t> formal_param_count = std::nullopt,
                                         const StorageAliases* storage_aliases = nullptr) {
  TraceQueryGuard query_guard;
  ReturnMap<Slot> result;
  result.reserve(exprs.size());
  LineageMemo memo;
  memo.formal_param_count = formal_param_count;
  // A recursive storage query uses the callee's formals as distinct symbolic
  // roots. A top-level query supplies its caller-specific alias map instead.
  const StorageAliases no_aliases;
  if constexpr (std::is_same_v<Slot, StorageReturnSlot>) {
    if (!storage_aliases) storage_aliases = &no_aliases;
  }
  memo.storage_aliases = storage_aliases;
  // Callees and return sites share the same exact type projections within
  // the enclosing trace scope.
  auto& type_comparisons = Ctx().type_comparisons;
  if (!type_comparisons) type_comparisons.emplace();
  if constexpr (std::is_same_v<Slot, StorageReturnSlot>) {
    // A call can first query an inner carry whose result is the outer yield.
    // Starting there caches an unknown inner root while proving its initializer,
    // so the outer backedge sees that unknown. Start these inductions in lexical
    // order instead. TraceVar still checks both yields and rejects dependent
    // proofs if the enclosing loop changes storage.
    for (const auto* outer : index.outer_tensor_carries) {
      TraceVar(outer, index, param_indices, program, memo);
    }
  }
  for (const auto& expr : exprs) {
    std::optional<Slot> slot;
    if (expr) {
      auto lineage = TraceExpr(expr, index, param_indices, program, memo);
      if (lineage.root && (storage_aliases || !AsTensorTypeLike(expr->GetType()) ||
                           (lineage.returned_type &&
                            type_comparisons->Equal(lineage.returned_type, lineage.root->GetType())))) {
        slot = ClassifyRoot<Slot>(lineage.root, param_indices);
      }
    }
    result.push_back(std::move(slot));
  }
  return result;
}

// Expand a return that forwards a multi-result call's *whole tuple*:
//
//     result = self.inner(...)   # TupleType, N results
//     return result              # ONE return expr, but N return positions
//
// This is the shape a Group/Spmd wrapper takes when the inner kernel has more
// than one result (the outliner emits the call, binds its tuple to one SSA var,
// and returns that var). ``TraceVar`` cannot describe it: it resolves a var to a
// *single* param root, and its user-call branch deliberately bails on a
// multi-result callee (``ret_map.size() != 1``). Without this expansion the
// wrapper's map comes back as a bogus ``[nullopt]``, every caller that
// destructures the wrapper sees an imprecise map, and they all fall back to the
// legacy tail-alignment heuristic -- which shifts each returned element onto the
// wrong Out/InOut param whenever the callee writes an Out/InOut param it does
// not return (accumulators, ``__gm_pipe_buffer``, an in-place-written KV cache).
// That is issue #1573 resurfacing on exactly the Group/Spmd wrappers its fix
// left on the heuristic.
//
// So resolve the tuple var's defining call, take the callee's own returned-param
// map, and re-map each position through the call's args back onto ``params``.
// Returns {} when the shape is not a recognisable forward; callers then keep
// their previous behaviour.
template <typename Slot>
ReturnMap<Slot> ExpandForwardedTupleVar(const Var* tuple_var, const BodyIndexCollector& index,
                                        const ParamIndexMap& param_indices, const ProgramPtr& program) {
  // Walk SSA var-to-var aliases down to the statement that defines the tuple.
  const Var* var = tuple_var;
  std::unordered_set<const Var*> seen;
  CallLikeView call;
  while (var) {
    if (!seen.insert(var).second) return {};
    auto def_it = index.var_def.find(var);
    if (def_it == index.var_def.end() || !def_it->second) return {};
    const auto& value = def_it->second->value_;
    if (auto rhs_var = AsVarLike(value)) {
      var = rhs_var.get();
      continue;
    }
    // A literal tuple construction: each element traces on its own.
    if (auto make_tuple = As<MakeTuple>(value)) {
      return TraceIndexedExprsToSlots<Slot>(make_tuple->elements_, index, param_indices, program);
    }
    call = AsCallLike(value);
    break;
  }
  if (!call.args || IsBuiltinOp(call.op->name_)) return {};

  auto callee = program ? program->GetFunction(call.op->name_) : nullptr;
  if (!callee) return {};
  const auto& inner_map = CachedReturnedSlots<Slot>(callee, program);
  if (inner_map.empty()) return {};

  std::vector<ExprPtr> forwarded_args(inner_map.size());
  for (size_t pos = 0; pos < inner_map.size(); ++pos) {
    const auto& slot = inner_map[pos];
    if (slot) forwarded_args[pos] = ResolveReturnSlot(call, callee, *slot);
  }
  // Args may themselves be assemble / loop-carry chains, so trace them through
  // the same batch path as ordinary returns.
  return TraceIndexedExprsToSlots<Slot>(forwarded_args, index, param_indices, program);
}

// Group/Spmd wrappers may end in the inner kernel call with no top-level
// ReturnStmt; their return values are the inner call's by construction. Map
// each inner return position to the wrapper param passed as the matching arg.
template <typename Slot>
ReturnMap<Slot> MapWrapperReturnSlots(const FunctionPtr& wrapper, const ProgramPtr& program) {
  if (!program || wrapper->return_types_.empty()) return {};
  CallPtr returning_call;
  FunctionPtr returning_callee;
  for (const auto& info : CollectInnerCalls(wrapper, program)) {
    if (info.inner_callee->return_types_.size() != wrapper->return_types_.size()) continue;
    if (returning_call) return {};  // ambiguous
    returning_call = info.inner_call;
    returning_callee = info.inner_callee;
  }
  if (!returning_call) return {};

  const auto& inner_map = CachedReturnedSlots<Slot>(returning_callee, program);
  if (inner_map.size() != wrapper->return_types_.size()) return {};

  const auto param_indices = IndexParams(wrapper->params_);
  ReturnMap<Slot> result(inner_map.size());
  const auto call = AsCallLike(returning_call);
  for (size_t pos = 0; pos < inner_map.size(); ++pos) {
    const auto& slot = inner_map[pos];
    if (!slot) continue;
    if (auto arg = AsVarLike(ResolveReturnSlot(call, returning_callee, *slot))) {
      result[pos] = ClassifyRoot<Slot>(arg.get(), param_indices);
    }
  }
  return result;
}

template <typename Slot>
ReturnMap<Slot> ReturnedSlotsImpl(const FunctionPtr& func, const ProgramPtr& program, bool project_tuple) {
  if (!func || !func->body_) return {};

  auto& ctx = Ctx();
  if (!ctx.CanSummarize(func.get())) {
    return {};
  }
  auto& maps = ctx.ReturnMaps<Slot>(project_tuple);
  if (auto it = maps.find(func.get()); it != maps.end()) {
    return it->second;
  }

  ctx.call_stack.push_back(func.get());
  ctx.active_functions.insert(func.get());
  bool is_top_level = ctx.call_stack.size() == 1;
  struct Guard {
    TraceContext& ctx;
    const Function* function;
    bool top_level;
    ~Guard() {
      ctx.active_functions.erase(function);
      ctx.call_stack.pop_back();
      if (top_level && ctx.query_depth == 0) ctx.ClearCache();
    }
  } guard{ctx, func.get(), is_top_level};

  auto record = [&](ReturnMap<Slot> result) {
    if (!is_top_level || ctx.query_depth != 0) maps.emplace(func.get(), result);
    return result;
  };

  if (func->HasAttr(kAttrExternalSource)) {
    if (project_tuple) return record({});
    return record(ExternalReturnedParamIndices<Slot>(func));
  }

  // Graph value rewrites cannot return a computed descriptor on cache replay;
  // storage summaries only describe an alias and can join both branches.
  BodyIndexCollector index(/*collect_if_merges=*/ctx.storage || func->func_type_ != FunctionType::Graph);
  index.VisitStmt(func->body_);
  if (index.returns.size() != 0) {
    auto tail = func->body_;
    while (tail) {
      if (auto seq = As<SeqStmts>(tail); seq && !seq->stmts_.empty()) {
        tail = seq->stmts_.back();
      } else if (auto scope = As<RuntimeScopeStmt>(tail)) {
        // AUTO and MANUAL scopes are both unconditional containers.
        tail = scope->body_;
      } else {
        break;
      }
    }
    // Device returns identify writeback storage. Mixed-core splitting can
    // produce mutually exclusive returns, whose identities must agree below.
    // Host-callable helpers still require normalized return control flow.
    const bool kernel_writeback = IsInCoreType(func->func_type_) || IsWrapperType(func->func_type_);
    const bool terminal_return = kernel_writeback || (index.returns.size() == 1 && As<ReturnStmt>(tail));
    CHECK_SPAN(!ctx.require_terminal_returns || ctx.storage || terminal_return, func->span_)
        << "Distributed HOST tensor result binding requires a single terminal return in '" << func->name_
        << "'; normalize return control flow before code generation";
    // Before control-flow normalization, a preorder return is not a fixed
    // result identity. Keep it unknown even for non-strict pass queries:
    // canonicalizing a caller here would erase the helper before HOST's
    // later recursive validation can inspect its competing return paths.
    if (!terminal_return) {
      return record(ReturnMap<Slot>(func->return_types_.size()));
    }
  }
  if (!index.first_return || index.first_return->value_.empty()) {
    if (IsWrapperType(func->func_type_)) {
      return record(MapWrapperReturnSlots<Slot>(func, program));
    }
    return record({});
  }
  // A wrapper whose single return value is the forwarded tuple of a multi-result
  // inner call carries N return positions in ONE return expr. Expand it so the
  // map stays precise; fall through to the per-expr tracer when it is not that
  // shape, so this can only ever *add* precision.
  //
  // The expansion is only well-formed when the function really does declare N
  // flat return positions (``return_types_.size() == N``). A function that
  // declares a single ``pl.Tuple[T1, ..., TN]`` return has ONE return type -- a
  // TupleType -- and returns the tuple as one value. Expanding that would hand
  // every consumer an N-entry map for a 1-arity return, and CanonicalizeReturnValues
  // would rewrite ``return t`` into N param returns that the one-entry
  // ``return_types_`` cannot describe.
  const auto& rets = index.first_return->value_;
  const size_t declared_arity = func->return_types_.size();
  auto param_indices = IndexParams(func->params_);
  const auto tuple_type = rets.size() == 1 ? As<TupleType>(rets.front()->GetType()) : nullptr;
  // The strict HOST query binds the same elements when a single tuple value
  // implements a flat return signature. Other consumers keep the existing
  // flat expansion, which may rewrite returns and must preserve effects.
  const bool strict_flat_tuple = ctx.CanTraceInlineValues() && declared_arity > 1 && tuple_type &&
                                 tuple_type->types_.size() == declared_arity;
  if (project_tuple || strict_flat_tuple) {
    if (index.returns.size() != 1 || !tuple_type) return record({});
    std::vector<ExprPtr> projections;
    projections.reserve(tuple_type->types_.size());
    for (size_t i = 0; i < tuple_type->types_.size(); ++i) {
      projections.push_back(
          std::make_shared<TupleGetItemExpr>(rets[0], static_cast<int>(i), index.first_return->span_));
    }
    return record(TraceIndexedExprsToSlots<Slot>(projections, index, param_indices, program));
  }
  if (index.returns.size() > 1) {
    // Trace all branch returns in one batch, sharing the indexed body and
    // variable memo. Only unanimous per-position storage identities may be
    // canonicalized; taking the first core branch would silently guess.
    const size_t arity = rets.size();
    if (declared_arity != 0 && arity != declared_arity) {
      return record(ReturnMap<Slot>(declared_arity));
    }
    std::vector<ExprPtr> values;
    values.reserve(index.returns.size() * arity);
    for (const auto& ret : index.returns) {
      if (ret->value_.size() != arity) return record(ReturnMap<Slot>(arity));
      values.insert(values.end(), ret->value_.begin(), ret->value_.end());
    }
    const auto maps = TraceIndexedExprsToSlots<Slot>(values, index, param_indices, program);
    ReturnMap<Slot> result(arity);
    std::copy_n(maps.begin(), arity, result.begin());
    for (size_t offset = arity; offset < maps.size(); offset += arity) {
      for (size_t pos = 0; pos < arity; ++pos) {
        if (result[pos] != maps[offset + pos]) result[pos] = std::nullopt;
      }
    }
    return record(result);
  }
  if (rets.size() == 1 && declared_arity > 1) {
    if (auto tuple_var = AsVarLike(rets[0])) {
      if (auto tuple_ty = As<TupleType>(tuple_var->GetType());
          tuple_ty && tuple_ty->types_.size() == declared_arity) {
        auto expanded = ExpandForwardedTupleVar<Slot>(tuple_var.get(), index, param_indices, program);
        if (expanded.size() == declared_arity) return record(expanded);
      }
    }
  }
  return record(TraceIndexedExprsToSlots<Slot>(rets, index, param_indices, program));
}

std::vector<std::optional<size_t>> TraceBodyExprsToParamIndices(
    const std::vector<ExprPtr>& exprs, const StmtPtr& body, const std::vector<VarPtr>& params,
    const ProgramPtr& program, bool trace_if_merges,
    std::optional<size_t> formal_param_count = std::nullopt) {
  if (!body) return std::vector<std::optional<size_t>>(exprs.size());

  BodyIndexCollector index(trace_if_merges);
  index.VisitStmt(body);
  return TraceIndexedExprsToSlots<ParamIndex>(exprs, index, IndexParams(params), program, formal_param_count);
}

}  // namespace

ScopedTraceCache::ScopedTraceCache(bool require_terminal_returns)
    : previous_require_terminal_returns_(Ctx().require_terminal_returns) {
  ++Ctx().query_depth;
  Ctx().require_terminal_returns |= require_terminal_returns;
}

ScopedTraceCache::~ScopedTraceCache() {
  auto& ctx = Ctx();
  --ctx.query_depth;
  ctx.require_terminal_returns = previous_require_terminal_returns_;
  if (ctx.query_depth == 0 && ctx.call_stack.empty()) ctx.ClearCache();
}

std::vector<std::optional<size_t>> ReturnedTupleElementParamIndices(const FunctionPtr& func,
                                                                    const ProgramPtr& program) {
  ScopedTraceCache guard(/*require_terminal_returns=*/true);
  return CachedReturnedParamIndices(func, program, /*project_tuple=*/true);
}

// Locate the topmost ReturnStmt. Fast path: a function body is normally a
// SeqStmts whose last statement is the return. Split AIV kernels keep theirs
// nested inside the split body, so fall back to a walk.
ReturnStmtPtr FindFirstReturn(const StmtPtr& body) {
  if (auto seq = As<SeqStmts>(body); seq && !seq->stmts_.empty()) {
    if (auto ret = As<ReturnStmt>(seq->stmts_.back())) return ret;
  }
  class FirstReturnFinder : public IRVisitor {
   public:
    ReturnStmtPtr first_return;

   protected:
    void VisitStmt_(const ReturnStmtPtr& ret) override {
      if (!first_return) first_return = ret;
    }
  };
  FirstReturnFinder finder;
  finder.VisitStmt(body);
  return finder.first_return;
}

std::vector<ReturnStmtPtr> CollectReturns(const StmtPtr& body) {
  class ReturnCollector : public IRVisitor {
   public:
    std::vector<ReturnStmtPtr> returns;

   protected:
    void VisitStmt_(const ReturnStmtPtr& ret) override { returns.push_back(ret); }
  };
  ReturnCollector collector;
  collector.VisitStmt(body);
  return std::move(collector.returns);
}

std::vector<std::optional<size_t>> ExplicitReturnedParamIndices(const FunctionPtr& func) {
  if (!func || !func->body_) return {};
  if (func->HasAttr(kAttrExternalSource)) return ExternalReturnedParamIndices(func);
  auto ret = FindFirstReturn(func->body_);
  if (!ret || ret->value_.empty()) return {};

  std::unordered_map<const Var*, size_t> param_to_index;
  for (size_t i = 0; i < func->params_.size(); ++i) param_to_index.emplace(func->params_[i].get(), i);

  std::vector<std::optional<size_t>> result;
  result.reserve(ret->value_.size());
  for (const auto& value : ret->value_) {
    std::optional<size_t> idx;
    if (auto var = AsVarLike(value)) {
      auto it = param_to_index.find(var.get());
      if (it != param_to_index.end()) idx = it->second;
    }
    result.push_back(idx);
  }
  return result;
}

std::optional<size_t> ExplicitReturnedParamIndex(const FunctionPtr& func) {
  auto indices = ExplicitReturnedParamIndices(func);
  return indices.empty() ? std::nullopt : indices[0];
}

std::optional<size_t> ReturnedParamIndex(const FunctionPtr& func, const ProgramPtr& program) {
  return ReturnedParamIndexAt(func, program, 0);
}

std::optional<size_t> ReturnedParamIndexAt(const FunctionPtr& func, const ProgramPtr& program,
                                           size_t position) {
  TraceQueryGuard guard;
  const auto& indices = CachedReturnedParamIndices(func, program);
  return position < indices.size() ? indices[position] : std::nullopt;
}

std::vector<std::optional<size_t>> ReturnedParamIndices(const FunctionPtr& func, const ProgramPtr& program) {
  return ReturnedParamIndicesImpl(func, program);
}

std::vector<ReturnedValueBinding> AnalyzeReturnedValues(const FunctionPtr& func, const ProgramPtr& program) {
  if (!func) return {};
  std::vector<ReturnedValueBinding> result;
  result.reserve(func->return_types_.size());
  for (const auto& type : func->return_types_) result.push_back({nullptr, type, std::nullopt});
  if (result.empty()) return result;

  TraceQueryGuard query_guard;
  auto ret = func->body_ ? FindFirstReturn(func->body_) : nullptr;
  if (ret && !ret->value_.empty()) {
    const auto& values = ret->value_;
    auto tuple_type = values.size() == 1 ? As<TupleType>(values[0]->GetType()) : nullptr;
    if (result.size() > 1 && tuple_type && tuple_type->types_.size() == result.size()) {
      // A forwarded tuple describes several flat return positions, but its
      // original expression remains the source of every analysis projection.
      for (size_t i = 0; i < result.size(); ++i) {
        result[i].value =
            std::make_shared<TupleGetItemExpr>(values[0], static_cast<int>(i), values[0]->span_);
      }
    } else {
      for (size_t i = 0; i < std::min(values.size(), result.size()); ++i) result[i].value = values[i];
    }
  } else if (func->body_ && program && IsWrapperType(func->func_type_)) {
    CallPtr returning_call;
    FunctionPtr returning_callee;
    bool ambiguous = false;
    for (const auto& info : CollectInnerCalls(func, program)) {
      if (info.inner_callee->return_types_.size() != result.size()) continue;
      if (returning_call) {
        ambiguous = true;
        break;
      }
      returning_call = info.inner_call;
      returning_callee = info.inner_callee;
    }
    if (returning_call && !ambiguous) {
      // A Submit's transient Call view also includes the trailing TaskId.
      // Keep only the callee's declared return positions, without fabricating
      // an SSA variable or treating that launch handle as a kernel output.
      auto tuple_type = As<TupleType>(returning_call->GetType());
      if (result.size() == 1 &&
          structural_equal(returning_call->GetType(), returning_callee->return_types_[0])) {
        result[0].value = returning_call;
      } else if (result.size() > 1 && tuple_type && tuple_type->types_.size() >= result.size()) {
        for (size_t i = 0; i < result.size(); ++i) {
          result[i].value =
              std::make_shared<TupleGetItemExpr>(returning_call, static_cast<int>(i), returning_call->span_);
        }
      } else if (result.size() == 1 && tuple_type && tuple_type->types_.size() == 2) {
        auto task_id_type = As<ScalarType>(tuple_type->types_[1]);
        if (task_id_type && task_id_type->dtype_ == DataType::TASK_ID &&
            structural_equal(tuple_type->types_[0], returning_callee->return_types_[0])) {
          result[0].value = std::make_shared<TupleGetItemExpr>(returning_call, 0, returning_call->span_);
        }
      }
    }
  }

  // Unknown lineage is storage information, not a missing return position.
  // Preserve the callee-local value and type even for fresh or partial buffers.
  auto param_indices = ReturnedParamIndicesImpl(func, program);
  for (size_t i = 0; i < std::min(param_indices.size(), result.size()); ++i) {
    result[i].param_index = param_indices[i];
  }
  return result;
}

std::vector<std::optional<size_t>> TraceToParamIndices(const std::vector<VarPtr>& vars, const StmtPtr& body,
                                                       const std::vector<VarPtr>& params,
                                                       const ProgramPtr& program) {
  return TraceBodyExprsToParamIndices(std::vector<ExprPtr>(vars.begin(), vars.end()), body, params, program,
                                      /*trace_if_merges=*/false);
}

std::vector<std::optional<size_t>> TraceExprsToParamIndices(
    const std::vector<ExprPtr>& exprs, const StmtPtr& body, const std::vector<VarPtr>& params,
    const ProgramPtr& program, std::optional<size_t> formal_param_count, bool trace_if_merges) {
  return TraceBodyExprsToParamIndices(exprs, body, params, program, trace_if_merges, formal_param_count);
}

std::vector<VarPtr> TraceExprsToStorageRoots(const std::vector<ExprPtr>& exprs, const Function* caller,
                                             const std::vector<VarPtr>& params, const ProgramPtr& program,
                                             size_t formal_param_count, const StorageAliases& storage_aliases,
                                             StorageTraceSession& session) {
  if (!caller->body_) return std::vector<VarPtr>(exprs.size());

  const StorageQuery query{*session.state_, caller};
  struct RestoreQuery {
    const StorageQuery* previous;
    ~RestoreQuery() { Ctx().storage = previous; }
  } scope{std::exchange(Ctx().storage, &query)};
  BodyIndexCollector index(/*collect_if_merges=*/true);
  index.VisitStmt(caller->body_);
  const auto slots = TraceIndexedExprsToSlots<StorageReturnSlot>(exprs, index, IndexParams(params), program,
                                                                 formal_param_count, &storage_aliases);
  std::vector<VarPtr> roots;
  roots.reserve(slots.size());
  for (const auto& slot : slots) {
    if (!slot) {
      roots.push_back(nullptr);
    } else if (const auto* formal = std::get_if<FormalParamSlot>(&*slot)) {
      roots.push_back(params[formal->index]);
    } else {
      roots.push_back(std::get<FreshAllocSlot>(*slot).allocation);
    }
  }
  return roots;
}

std::vector<std::optional<size_t>> TraceToParamIndicesForOutlining(const std::vector<VarPtr>& vars,
                                                                   const StmtPtr& body,
                                                                   const std::vector<VarPtr>& params,
                                                                   const ProgramPtr& program,
                                                                   bool trace_if_merges) {
  return TraceBodyExprsToParamIndices(std::vector<ExprPtr>(vars.begin(), vars.end()), body, params, program,
                                      trace_if_merges);
}

VarPtr TraceToParam(const VarPtr& var, const StmtPtr& body, const std::vector<VarPtr>& params,
                    const ProgramPtr& program) {
  if (!var || !body) return nullptr;
  TraceQueryGuard query_guard;
  BodyIndexCollector index;
  index.VisitStmt(body);
  auto param_indices = IndexParams(params);
  LineageMemo memo;
  const Var* root = TraceVar(var.get(), index, param_indices, program, memo).root;
  if (!root) return nullptr;
  auto param_it = param_indices.find(root);
  return param_it == param_indices.end() ? nullptr : params[param_it->second];
}

}  // namespace return_lineage
}  // namespace ir
}  // namespace pypto
