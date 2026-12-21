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

#include "pypto/ir/transforms/utils/buffer_root_collector.h"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/core/hash.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/vf_helpers.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {
namespace buffer_root {
namespace {

using op_predicates::IsBuiltinOp;

}  // namespace

BufferRootCollector::BufferRootCollector(ProgramPtr program, AmbiguousRootPolicy ambiguous_policy,
                                         bool follow_reshape)
    : program_(std::move(program)), ambiguous_policy_(ambiguous_policy), follow_reshape_(follow_reshape) {}

void BufferRootCollector::Initialize(const std::vector<VarPtr>& params) {
  for (const auto& param : params) {
    RecordOwningRoot(param);
  }
}

void BufferRootCollector::VisitStmt(const StmtPtr& stmt) {
  // Nested visits share the cache; the outermost visit clears it before a
  // caller can mutate the Program or reuse this analysis for another one.
  return_lineage::ScopedTraceCache lineage_cache;
  IRVisitor::VisitStmt(stmt);
}

void BufferRootCollector::VisitStmt_(const IfStmtPtr& if_stmt) {
  IRVisitor::VisitStmt_(if_stmt);
  if (if_stmt->return_vars_.empty() || !if_stmt->HasElse()) return;

  auto then_yield = if_stmt->then_body_;
  auto else_yield = if_stmt->else_body_;
  if (!then_yield || !else_yield) return;

  for (size_t i = 0; i < if_stmt->return_vars_.size() && i < then_yield->yield_values_.size() &&
                     i < else_yield->yield_values_.size();
       ++i) {
    const auto& then_value = then_yield->yield_values_[i];
    const auto& else_value = else_yield->yield_values_[i];
    const auto& then_roots = ResolveRootCandidates(then_value);
    const auto& else_roots = ResolveRootCandidates(else_value);
    const bool then_ambiguous = IsAmbiguous(then_value);
    const bool else_ambiguous = IsAmbiguous(else_value);
    const bool unresolved = then_roots.set == 0 || else_roots.set == 0 || then_ambiguous || else_ambiguous;
    MergeRootCandidates(if_stmt->return_vars_[i], {then_roots, else_roots}, unresolved);
  }
}

void BufferRootCollector::VisitLoopStmt_(const LoopStmtPtr& loop) {
  auto for_stmt = As<ForStmt>(loop);
  // A while loop can run zero or multiple times, like a for with unknown bounds.
  const auto trip_count = for_stmt ? transform_utils::EvalConstTripCount(for_stmt) : std::nullopt;
  InitializeLoopCarryRoots(loop->iter_args_, loop->body_, trip_count.value_or(2) > 1);
  IRVisitor::VisitLoopStmt_(loop);
  RecordLoopReturnRoots(loop->body_, loop->return_vars_, loop->iter_args_, trip_count.value_or(0) > 0);
}

void BufferRootCollector::InitializeLoopCarryRoots(const std::vector<IterArgPtr>& iter_args,
                                                   const ControlFlowBodyPtr& body, bool may_repeat) {
  const auto yield = follow_reshape_ && may_repeat && !iter_args.empty() ? body : nullptr;
  std::unordered_map<const Var*, VarPtr> backedge_sources;
  if (yield) {
    // Index the straight-line aliases once. Their sources can have known
    // storage even when the yielded SSA definitions have not been visited.
    for (const auto& stmt : body->stmts_->stmts_) {
      const auto assign = As<AssignStmt>(stmt);
      if (!assign) continue;
      auto value = assign->value_;
      if (auto call = As<Call>(value); call && IsOp(call, "tensor.reshape") && !call->args_.empty()) {
        value = call->args_.front();
      }
      const auto source = AsVarLike(value);
      if (!source) continue;
      const auto prior = backedge_sources.find(source.get());
      backedge_sources.emplace(assign->var_.get(), prior == backedge_sources.end() ? source : prior->second);
    }
  }
  for (size_t i = 0; i < iter_args.size(); ++i) {
    const auto& iter_arg = iter_args[i];
    const auto& init = iter_arg->initValue_;
    ExprPtr next = yield && i < yield->yield_values_.size() ? yield->yield_values_[i] : nullptr;
    if (const auto source = backedge_sources.find(AsVarLike(next).get()); source != backedge_sources.end()) {
      next = source->second;
    }
    if (!next || next.get() == iter_arg.get()) {
      ShareRootCandidates(iter_arg, init);
      continue;
    }

    // The initializer alone does not prove the storage of an unknown backedge.
    const auto& initial_roots = ResolveRootCandidates(init);
    const auto& next_roots = ResolveRootCandidates(next);
    const bool unresolved =
        initial_roots.set == 0 || next_roots.set == 0 || IsAmbiguous(init) || IsAmbiguous(next);
    MergeRootCandidates(iter_arg, {initial_roots, next_roots}, unresolved);
  }
}

void BufferRootCollector::RecordLoopReturnRoots(const ControlFlowBodyPtr& body,
                                                const std::vector<VarPtr>& return_vars,
                                                const std::vector<IterArgPtr>& iter_args,
                                                bool guaranteed_to_run) {
  // Resolve after visiting the body so fresh-rebind assignments already have
  // roots. An in-place yield of the IterArg still resolves to its init root.
  const auto& yield = body;
  if (!yield) return;

  for (size_t i = 0; i < return_vars.size() && i < yield->yield_values_.size(); ++i) {
    const auto& value = yield->yield_values_[i];
    const auto& yielded_roots = ResolveRootCandidates(value);
    bool unresolved = yielded_roots.set == 0 || IsAmbiguous(value);
    if (!guaranteed_to_run && i < iter_args.size()) {
      const auto& init_roots = ResolveRootCandidates(iter_args[i]);
      unresolved = unresolved || init_roots.set == 0 || (follow_reshape_ && IsAmbiguous(iter_args[i]));
      MergeRootCandidates(return_vars[i], {yielded_roots, init_roots}, unresolved);
    } else {
      BindRootCandidates(return_vars[i], yielded_roots, unresolved);
    }
  }
}

void BufferRootCollector::VisitStmt_(const AssignStmtPtr& assign) {
  // Submit (pl.submit inside a pl.manual_scope) is a sibling call-like kind;
  // route it through the Call-shaped view so a task launch's Out/InOut roots are
  // tracked identically to a plain Call (results keyed on the stable binding
  // Var). The view preserves args_ and the TASK_ID-augmented return type, so the
  // tuple path maps tensor projections and leaves the trailing TASK_ID
  // element unmapped
  // (see .claude/rules/pass-submit-awareness.md).
  if (auto call = transform_utils::AsCallOrSubmitView(assign->value_)) {
    const std::string& op_name = call->op_->name_;
    if (auto helper = ResolveVFCall(call, program_)) {
      auto aliases = VFReturnedArguments(helper, call);
      if (As<TupleType>(call->GetType())) {
        std::vector<OutputRoot> roots;
        roots.reserve(aliases.size());
        for (const auto& alias : aliases) {
          roots.push_back({alias, ResolveRootCandidates(alias), IsAmbiguous(alias)});
        }
        tuple_output_roots_[assign->var_.get()] =
            std::make_shared<const TupleOutputRoots>(TupleOutputRoots{nullptr, std::move(roots), {}});
      } else if (!aliases.empty()) {
        ShareRootCandidates(assign->var_, aliases[0]);
      }
    } else if (IsOp(call, "tensor_array.get_element")) {
      // Any two dynamic indices can select the same binding.
      ShareRootCandidates(assign->var_, call->args_[0]);
    } else if (follow_reshape_ && IsOp(call, "tensor.reshape") && !call->args_.empty()) {
      ShareRootCandidates(assign->var_, call->args_[0]);
    } else if (IsOp(call, "tensor.slice") && !call->args_.empty()) {
      // Slicing a selected element still aliases a possibly shared array slot.
      auto root = buffer_roots.find(AsVarLike(call->args_[0]).get());
      if (root != buffer_roots.end() && IsA<TensorArrayType>(root->second->GetType())) {
        ShareRootCandidates(assign->var_, call->args_[0]);
      } else {
        RecordOwningRoot(assign->var_, /*region_only=*/true);
      }
    } else if (IsOp(call, "tensor.create")) {
      RecordOwningRoot(assign->var_);
    } else if (IsOp(call, "tensor.assemble") || IsOp(call, "tensor.write")) {
      if (call->args_.size() == 3) {
        ShareRootCandidates(assign->var_, call->args_[0]);
      }
    } else if (!IsBuiltinOp(op_name)) {
      if (As<TupleType>(call->GetType())) {
        TupleOutputRoots tuple;
        // Lowering can add writable scratch without a return slot (#3824).
        // Keep the call so each projection uses its actual returned parameter.
        tuple.call = call;
        if (follow_reshape_) {
          // Collect a single fallback for all projections. The return type's
          // arity does not affect the cost of recording a call.
          for (const auto& output : CollectCallOutputRoots(call)) {
            tuple.writable_roots = UnionCandidates(tuple.writable_roots, output.roots);
          }
        }
        tuple_output_roots_[assign->var_.get()] = std::make_shared<const TupleOutputRoots>(std::move(tuple));
      } else {
        RecordCallReturnRoots(assign->var_, CollectCallOutputRoots(call), call);
      }
    }
  } else if (auto tuple_get = As<TupleGetItemExpr>(assign->value_)) {
    if (auto tuple_var = AsVarLike(tuple_get->tuple_)) {
      auto it = tuple_output_roots_.find(tuple_var.get());
      if (it != tuple_output_roots_.end() && tuple_get->index_ >= 0) {
        const auto info = ResolveTupleOutputRoot(*it->second, static_cast<size_t>(tuple_get->index_));
        BindRootCandidates(assign->var_, info.roots, info.ambiguous);
      }
    }
  } else if (auto source = AsVarLike(assign->value_)) {
    if (auto it = tuple_output_roots_.find(source.get()); it != tuple_output_roots_.end()) {
      tuple_output_roots_[assign->var_.get()] = it->second;
    }
    ShareRootCandidates(assign->var_, source);
  }
  IRVisitor::VisitStmt_(assign);
}

void BufferRootCollector::VisitStmt_(const SimtLaunchStmtPtr& launch) {
  // GM results are new dependency versions of the exact same reference. Tile
  // results have value semantics and are materialized separately before planning.
  for (size_t i = 0; i < launch->results_.size(); ++i) {
    if (!AsTensorTypeLike(launch->results_[i]->GetType())) continue;
    const auto& argument = launch->args_[launch->result_param_indices_[i]];
    ShareRootCandidates(launch->results_[i], argument);
  }
  IRVisitor::VisitStmt_(launch);
}

const BufferRootCollector::RootCandidates& BufferRootCollector::ResolveRootCandidates(
    const ExprPtr& expr) const {
  static const RootCandidates kNone;
  const auto root = root_candidates_.find(AsVarLike(expr).get());
  return root == root_candidates_.end() ? kNone : root->second;
}

void BufferRootCollector::ShareRootCandidates(const VarPtr& var, const ExprPtr& source) {
  BindRootCandidates(var, ResolveRootCandidates(source), IsAmbiguous(source));
}

bool BufferRootCollector::IsAmbiguous(const ExprPtr& expr) const {
  auto var = AsVarLike(expr);
  return var && ambiguous_buffer_vars.count(var.get()) != 0;
}

bool BufferRootCollector::HasStorageProof(const ExprPtr& expr) const {
  const auto set = ResolveRootCandidates(expr).set;
  // A slice root describes a dependency region, not its owning allocation.
  return set != 0 && !IsAmbiguous(expr) && !root_sets_[set].region_only;
}

void BufferRootCollector::RecordOwningRoot(const VarPtr& var, bool region_only) {
  if (!var) return;
  const auto [entry, inserted] = owning_sets_.try_emplace(var.get(), root_sets_.size());
  if (inserted) root_sets_.push_back({var.get(), 0, 0, region_only});
  BindRootCandidates(var, {entry->second, var.get()}, false);
}

void BufferRootCollector::BindRootCandidates(const VarPtr& var, const RootCandidates& roots,
                                             bool unresolved) {
  if (!var || roots.set == 0) return;
  root_candidates_[var.get()] = roots;
  if (unresolved || root_sets_[roots.set].root == nullptr) {
    ambiguous_buffer_vars.insert(var.get());
    if (ambiguous_policy_ == AmbiguousRootPolicy::kFirstOutput) {
      buffer_roots[var.get()] = roots.first;
    } else {
      buffer_roots.erase(var.get());
    }
  } else {
    ambiguous_buffer_vars.erase(var.get());
    buffer_roots[var.get()] = roots.first;
  }
}

void BufferRootCollector::MergeRootCandidates(const VarPtr& var, const std::vector<RootCandidates>& inputs,
                                              bool unresolved) {
  RootCandidates merged;
  for (const auto& input : inputs) merged = UnionCandidates(merged, input);
  BindRootCandidates(var, merged, unresolved);
}

BufferRootCollector::RootCandidates BufferRootCollector::UnionCandidates(RootCandidates left,
                                                                         const RootCandidates& right) {
  if (left.set == 0) return right;
  left.set = UnionRootSets(left.set, right.set);
  return left;
}

BufferRootCollector::RootSetId BufferRootCollector::RootSetOf(const Var* var) const {
  const auto it = root_candidates_.find(var);
  return it == root_candidates_.end() ? 0 : it->second.set;
}

size_t BufferRootCollector::RootSetPairHash::operator()(const RootSetPair& pair) const {
  return hash_combine(pair.first, pair.second);
}

BufferRootCollector::RootSetId BufferRootCollector::UnionRootSets(RootSetId left, RootSetId right) {
  if (left == 0 || left == right) return right;
  if (right == 0) return left;
  if (left > right) std::swap(left, right);
  const auto [entry, inserted] = interned_sets_.try_emplace(RootSetPair{left, right}, root_sets_.size());
  if (inserted) root_sets_.push_back({nullptr, left, right});
  return entry->second;
}

std::vector<BufferRootCollector::OutputRoot> BufferRootCollector::CollectCallOutputRoots(
    const CallPtr& call) const {
  auto callee = program_->GetFunction(call->op_->name_);
  if (!callee) return {};

  std::vector<OutputRoot> roots;
  for (size_t i = 0; i < callee->param_directions_.size() && i < call->args_.size(); ++i) {
    if (callee->param_directions_[i] != ParamDirection::Out &&
        callee->param_directions_[i] != ParamDirection::InOut) {
      continue;
    }
    const auto& arg = call->args_[i];
    roots.push_back({arg, ResolveRootCandidates(arg), IsAmbiguous(arg)});
  }
  return roots;
}

BufferRootCollector::OutputRoot BufferRootCollector::ResolveTupleOutputRoot(const TupleOutputRoots& tuple,
                                                                            size_t index) {
  if (!tuple.call) return index < tuple.outputs.size() ? tuple.outputs[index] : OutputRoot{};

  // Wide return types can be shared by many calls. Keep only their actual
  // arguments and resolve a position when a projection is seen.
  const auto type = As<TupleType>(tuple.call->GetType());
  if (!type || index >= type->types_.size() || !AsTensorTypeLike(type->types_[index])) return {};
  const auto callee = program_->GetFunction(tuple.call->op_->name_);
  if (callee) {
    const auto arg_count = tuple.call->args_.size();
    const auto param = return_lineage::ReturnedParamIndexAt(callee, program_, index).value_or(arg_count);
    if (param < arg_count) {
      const auto& arg = tuple.call->args_[param];
      const auto& roots = ResolveRootCandidates(arg);
      if (!follow_reshape_) {
        // Only writable arguments can supply an output buffer for fusion.
        // A forwarded input is not a writeback, even if its type matches.
        if (param >= callee->param_directions_.size() ||
            callee->param_directions_[param] == ParamDirection::In) {
          return {};
        }
        return {arg, roots, IsAmbiguous(arg)};
      }
      if (HasStorageProof(arg)) return {arg, roots, false};
      return {arg, UnionCandidates(roots, tuple.writable_roots), true};
    }
  }
  return {nullptr, tuple.writable_roots, true};
}

void BufferRootCollector::RecordCallReturnRoots(const VarPtr& result,
                                                const std::vector<OutputRoot>& out_roots,
                                                const CallPtr& call) {
  if (out_roots.empty()) return;
  if (follow_reshape_ && AsTensorTypeLike(call->GetType())) {
    const auto callee = program_->GetFunction(call->op_->name_);
    RootCandidates candidates;
    if (callee && callee->return_types_.size() == 1) {
      const auto arg_count = call->args_.size();
      const auto param = return_lineage::ReturnedParamIndex(callee, program_).value_or(arg_count);
      if (param < arg_count) {
        const auto& argument = call->args_[param];
        if (HasStorageProof(argument)) {
          ShareRootCandidates(result, argument);
          return;
        }
        candidates = ResolveRootCandidates(argument);
      }
    }
    // A reshape can change dimensions without moving the data. Only lineage
    // proves the returned buffer. With incomplete lineage, retain the known
    // writable candidates and keep their identity unresolved.
    for (const auto& output : out_roots) {
      candidates = UnionCandidates(candidates, output.roots);
    }
    BindRootCandidates(result, candidates, /*unresolved=*/true);
    return;
  }

  if (out_roots.size() == 1) {
    const auto& output = out_roots.front();
    BindRootCandidates(result, output.roots, output.ambiguous);
    return;
  }

  const OutputRoot* match = nullptr;
  bool ambiguous = false;
  for (const auto& candidate : out_roots) {
    if (candidate.roots.set == 0 || !TypesMatchShapeDtype(candidate.argument->GetType(), call->GetType())) {
      continue;
    }
    if (!match) {
      match = &candidate;
    } else if (match->roots.set != candidate.roots.set || match->roots.first != candidate.roots.first ||
               match->ambiguous != candidate.ambiguous) {
      ambiguous = true;
    }
  }
  if (match && !ambiguous) {
    BindRootCandidates(result, match->roots, match->ambiguous);
    return;
  }

  // No provable unambiguous type match (0 matches, or >1 distinct candidates).
  // The fallback depends on what the consumer needs when the owning buffer
  // can't be pinned down:
  //   kSkip        — record no root. Fusion / aliasing is an optimization, so
  //                  skipping it (no root -> no aliasing) is always safe,
  //                  whereas guessing could re-alias a scratch onto the output.
  //   kFirstOutput — fall back to the first Out/InOut root, matching the naive
  //                  pre-dedup behavior. DeriveCallDirections needs *some* root
  //                  so a later write to the returned var still promotes to
  //                  InOut; a null root would silently drop the WAW/InOut dep.
  if (ambiguous_policy_ == AmbiguousRootPolicy::kFirstOutput) {
    const auto& output = out_roots.front();
    BindRootCandidates(result, output.roots, output.ambiguous);
  }
}

bool BufferRootCollector::TypesMatchShapeDtype(const TypePtr& a, const TypePtr& b) {
  const auto ta = AsTensorTypeLike(a);
  const auto tb = AsTensorTypeLike(b);
  if (!ta || !tb || ta->GetKind() != tb->GetKind()) return false;
  if (ta->dtype_ != tb->dtype_) return false;
  if (ta->shape_.size() != tb->shape_.size()) return false;
  for (size_t i = 0; i < ta->shape_.size(); ++i) {
    if (!AreExprsEqual(ta->shape_[i], tb->shape_[i])) return false;
  }
  return true;
}

}  // namespace buffer_root
}  // namespace ir
}  // namespace pypto
