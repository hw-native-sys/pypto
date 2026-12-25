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

#include <any>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/core/any_cast.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/host_spmd.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/scalar_output_hoist.h"
#include "pypto/ir/transforms/utils/scope_outline_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/verifier/verifier.h"

namespace pypto {
namespace ir {

namespace pass {

namespace {

/// Dispatch wrappers forward arguments without executing their definitions.
/// Visit nested wrappers inside-out so scalar conversions and input slices
/// under Cluster -> Spmd reach the enclosing orchestration.
class DispatchArgumentHoister : public IRMutator {
 protected:
  StmtPtr VisitStmt_(const ClusterScopeStmtPtr& op) override { return Hoist(op); }
  StmtPtr VisitStmt_(const SpmdScopeStmtPtr& op) override {
    if (!op->HasAttr(kAttrWorkers)) return Hoist(op);
    CheckHostWorkers(op->GetAttr<std::vector<int32_t>>(kAttrWorkers), op->span_);
    // The domain pass must see each window next to its HOST allocation.
    // Keep rank-dependent slices and selections in the template even if
    // their source is also referenced by a window descriptor.
    std::vector<StmtPtr> windows;
    std::vector<StmtPtr> members;
    var_collectors::VarDefUseCollector local;
    local.VisitStmt(op->body_);
    for (const auto& stmt : transform_utils::FlattenToStmts(op->body_)) {
      auto assignment = As<AssignStmt>(stmt);
      auto call = assignment ? As<Call>(assignment->value_) : nullptr;
      if (!IsOp(call, "pld.tensor.window")) {
        members.push_back(stmt);
        continue;
      }
      var_collectors::VarDefUseCollector inputs;
      inputs.VisitExpr(call);
      for (auto* var : inputs.var_uses) {
        CHECK_SPAN(!local.var_defs.count(var), call->span_)
            << "pld.spmd window arguments must be defined in the enclosing HOST function";
      }
      windows.push_back(stmt);
    }
    if (windows.empty()) return op;
    auto launch = MutableCopy(op);
    launch->body_ = SeqStmts::Flatten(std::move(members), op->span_);
    windows.push_back(launch);
    return SeqStmts::Flatten(std::move(windows), op->span_);
  }

 private:
  template <typename ScopeT>
  StmtPtr Hoist(const std::shared_ptr<const ScopeT>& op) {
    auto body = VisitStmt(op->body_);
    // This pass requires SSA, so external uses are exactly uses minus defs.
    var_collectors::VarDefUseCollector refs;
    refs.VisitStmt(body);
    std::vector<const Var*> live_in;
    for (const Var* var : refs.var_uses_ordered) {
      if (!refs.var_defs.count(var)) live_in.push_back(var);
    }
    auto plan = outline_utils::PlanScalarOutputHoist(body, live_in, {}, /*hoist_dispatch_args=*/true);
    if (plan.hoisted.empty() && body == op->body_) return op;
    auto scope = MutableCopy(op);
    scope->body_ = plan.new_body;
    // Outlining matches dump tags by Var identity. After hoisting, a slice
    // can replace its parent in the capture list. Keep both tags in case
    // the kernel consumes both, following chains in definition order.
    auto dumps = op->template GetAttr<std::vector<VarPtr>>(kAttrDumpVars);
    if (!dumps.empty()) {
      std::unordered_set<const Var*> tagged;
      for (const auto& var : dumps) tagged.insert(var.get());
      for (const auto& stmt : plan.hoisted) {
        auto def = As<AssignStmt>(stmt);
        if (!def) continue;
        auto slice = As<Call>(def->value_);
        if (!IsOp(slice, "tensor.slice")) continue;
        auto base = AsVarLike(slice->args_.front());
        if (base && tagged.count(base.get()) && tagged.insert(def->var_.get()).second) {
          dumps.push_back(def->var_);
        }
      }
      scope->attrs_ = WithDumpVarsAttr(std::move(scope->attrs_), std::move(dumps));
    }
    plan.hoisted.push_back(scope);
    return SeqStmts::Flatten(std::move(plan.hoisted), op->span_);
  }
};

/// SPMD launch spec lifted out of a Group function's nested ``pl.spmd`` scope,
/// together with the Group it came from (needed to translate the spec back into
/// caller scope). ``core_num`` is null when the Group had no nested Spmd scope.
struct SpmdLaunchSpec {
  ExprPtr core_num;
  bool sync_start = false;
  /// The nested scope's ``kAttrDumpVars`` (``pl.spmd(..., dumps=[...])`` or a
  /// merged ``pl.dump_tag``), in callee scope. Selective dump is dispatch
  /// metadata like the launch spec, so it moves onto the Group's dispatch too.
  std::vector<VarPtr> dump_vars;
  FunctionPtr group;
  /// Every Var the Group binds (params + body definitions). ``core_num`` must
  /// reference none of them once translated into caller scope — see
  /// ``LaunchSpecStamper::ToCallerScope``.
  std::unordered_set<const Var*> callee_bound;
};

/// Unwrap a nested Spmd scope in a Group function body: replace the
/// ScopeStmt(Spmd) with its body and hand the launch spec back to the caller,
/// which attaches it to the Group's DISPATCH.
///
/// The spec must not stay on the Group (see ``kAttrCoreNum``); what does stay is
/// the self-contained ``kAttrSpmdUnwrapped`` marker. core_num is propagated as
/// an ExprPtr — codegen is responsible for evaluating it. The scope's
/// ``kAttrDumpVars`` travels with the spec: unwrapping deletes the scope, and
/// with it the only carrier of an explicit ``pl.spmd(..., dumps=[...])``.
FunctionPtr UnwrapNestedSpmd(const FunctionPtr& group_func, SpmdLaunchSpec* spec_out) {
  class SpmdUnwrapper : public IRMutator {
   public:
    ExprPtr core_num;
    std::optional<bool> sync_start;
    std::vector<VarPtr> dump_vars;

   protected:
    StmtPtr VisitStmt_(const SpmdScopeStmtPtr& op) override {
      INTERNAL_CHECK_SPAN(core_num == nullptr, op->span_)  // NOLINT(misc-include-cleaner)
          << "Only one pl.spmd() block is allowed per cluster scope";
      // A cluster-nested pl.spmd is unwrapped into the Group function and never
      // outlined to a Submit, so a captured producer TaskId (kAttrTaskIdVar), an
      // explicit dependency fence (kAttrManualDepEdges), a speculative
      // early-dispatch hint (allow_early_resolve), OR a dispatch predicate
      // (kAttrPredicate) would be silently dropped. The parser rejects
      // `with pl.spmd(...) as tid:` / `deps=` / `allow_early_resolve=True` /
      // `predicate=` inside pl.cluster() (see
      // ASTParser._parse_spmd_scope_with_tid and
      // ASTParser._reject_spmd_submit_only_kwargs_in_cluster); guard here for
      // hand-built / deserialized IR so the invalid case fails loudly instead of
      // miscompiling.
      INTERNAL_CHECK_SPAN(op->GetAttr<VarPtr>(kAttrTaskIdVar) == nullptr &&
                              !op->HasAttr(kAttrManualDepEdges) && !op->HasAttr(kAttrResourceDeps) &&
                              !op->GetAttr<bool>("allow_early_resolve", false) &&
                              !op->HasAttr(kAttrPredicate),
                          op->span_)
          << "Internal error: a pl.spmd() nested inside pl.cluster() cannot carry a producer "
             "TASK_ID (kAttrTaskIdVar), completion or resource dependencies, an "
             "allow_early_resolve hint, or a dispatch predicate (kAttrPredicate); it is unwrapped "
             "into the Group function and never outlined to a Submit. The parser must reject this "
             "at parse time.";
      core_num = op->core_num_;
      sync_start = op->sync_start_;
      dump_vars = op->GetAttr<std::vector<VarPtr>>(kAttrDumpVars);
      return VisitStmt(op->body_);
    }
  };

  SpmdUnwrapper unwrapper;
  auto new_body = unwrapper.VisitStmt(group_func->body_);
  if (unwrapper.core_num == nullptr) {
    return group_func;
  }

  auto mutable_func = MutableCopy(group_func);
  mutable_func->body_ = new_body;
  // Mark the Group as a launch wrapper: dispatching it launches the kernels its
  // body calls, not the Group itself as a mixed kernel. Self-contained bool —
  // unlike core_num it references nothing outside this function.
  mutable_func->attrs_.emplace_back(kAttrSpmdUnwrapped, true);
  spec_out->core_num = unwrapper.core_num;
  spec_out->sync_start = unwrapper.sync_start.value_or(false);
  spec_out->dump_vars = std::move(unwrapper.dump_vars);
  return mutable_func;
}

/// Attach each unwrapped Group's launch spec to the dispatch that calls it.
///
/// The spec is lifted from *inside* the Group, so its Vars are the Group's
/// params — the cluster outliner already captured the caller's scalars as
/// params. Translating them back through the dispatch's args (identity mapping,
/// ``params_[i] <-> args_[i]``) is what makes the attr reference Vars that are
/// actually live at the call site; without it the printer would emit a
/// ``__FREE_VAR``-marked name that no scope binds.
///
/// Handles ``Submit`` as well as ``Call`` (a ``with pl.cluster() as tid`` scope
/// outlines to a Submit) — the Submit carries the spec in its first-class
/// fields, per pass-submit-awareness.
class LaunchSpecStamper : public IRMutator {
 public:
  explicit LaunchSpecStamper(const std::unordered_map<std::string, SpmdLaunchSpec>& specs) : specs_(specs) {}

 protected:
  ExprPtr VisitExpr_(const CallPtr& op) override {
    auto visited = IRMutator::VisitExpr_(op);
    auto call = As<Call>(visited);
    auto resolved = Resolve(call);
    if (!resolved) return visited;
    auto attrs = WithLiftedDumpVars(call->attrs_, call->op_->name_, call->args_);
    attrs.emplace_back(kAttrCoreNum, resolved->first);
    if (resolved->second) attrs.emplace_back(kAttrSyncStart, true);
    return std::make_shared<const Call>(call->op_, call->args_, call->kwargs_, std::move(attrs),
                                        call->GetType(), call->span_);
  }

  ExprPtr VisitExpr_(const SubmitPtr& op) override {
    auto visited = IRMutator::VisitExpr_(op);
    auto submit = As<Submit>(visited);
    auto resolved = Resolve(submit);
    if (!resolved) return visited;
    auto attrs = WithLiftedDumpVars(submit->attrs_, submit->op_->name_, submit->args_);
    return std::make_shared<const Submit>(
        submit->op_, submit->args_, submit->deps_, submit->kwargs_, std::move(attrs), submit->GetType(),
        submit->span_, std::optional<ExprPtr>(resolved->first), resolved->second,
        submit->allow_early_resolve_, submit->predicate_, submit->resource_deps_);
  }

 private:
  /// Shared Call/Submit prologue: does this dispatch target an unwrapped Group,
  /// and if so what is its launch spec in THIS caller's Var space?
  template <typename NodePtr>
  [[nodiscard]] std::optional<std::pair<ExprPtr, bool>> Resolve(const NodePtr& node) const {
    if (!node || !node->op_) return std::nullopt;
    auto it = specs_.find(node->op_->name_);
    if (it == specs_.end()) return std::nullopt;
    return std::make_pair(ToCallerScope(it->second, node->args_), it->second.sync_start);
  }

  /// Merge the unwrapped scope's dump Vars into ``attrs``' ``kAttrDumpVars``,
  /// translated into the caller's Var space through the dispatch's positional
  /// args (``params_[i] <-> args_[i]``). An
  /// entry the Group does not take as a param was bound inside the cluster and
  /// has no dispatch arg to mark, so it is skipped — the same rule the scope
  /// outliner applies to a dump Var the scope never captured.
  [[nodiscard]] std::vector<std::pair<std::string, std::any>> WithLiftedDumpVars(
      std::vector<std::pair<std::string, std::any>> attrs, const std::string& callee,
      const std::vector<ExprPtr>& args) const {
    const auto& spec = specs_.at(callee);
    if (spec.dump_vars.empty()) return attrs;
    INTERNAL_CHECK(spec.group) << "Internal error: launch spec for an unwrapped Group has no Group "
                                  "attached; its dump Vars cannot be translated into caller scope";
    std::unordered_map<const Var*, size_t> param_index;
    const auto& params = spec.group->params_;
    for (size_t i = 0; i < params.size(); ++i) {
      if (params[i]) param_index.emplace(params[i].get(), i);
    }
    std::vector<VarPtr> merged;
    for (const auto& [k, v] : attrs) {
      if (k == kAttrDumpVars) merged = AnyCast<std::vector<VarPtr>>(v, "dispatch attr key: dump_vars");
    }
    std::unordered_set<const Var*> seen;
    for (const auto& var : merged) {
      if (var) seen.insert(var.get());
    }
    const size_t before = merged.size();
    for (const auto& dump_var : spec.dump_vars) {
      if (!dump_var) continue;
      auto it = param_index.find(dump_var.get());
      if (it == param_index.end()) continue;
      auto arg_var = AsVarLike(args[it->second]);
      if (arg_var && seen.insert(arg_var.get()).second) merged.push_back(arg_var);
    }
    if (merged.size() == before) return attrs;
    return WithDumpVarsAttr(std::move(attrs), std::move(merged));
  }

  /// Rewrite the callee-scoped ``core_num`` into the caller's Var space via the
  /// dispatch's positional args.
  [[nodiscard]] static ExprPtr ToCallerScope(const SpmdLaunchSpec& spec, const std::vector<ExprPtr>& args) {
    // Every entry in specs_ is built with its Group attached. Falling back to
    // the un-translated expression here would silently re-introduce the very
    // defect this carrier move fixes — a dispatch attr naming a Var bound only
    // in the callee — so treat a missing Group as the compiler bug it is.
    INTERNAL_CHECK(spec.group) << "Internal error: launch spec for an unwrapped Group has no Group "
                                  "attached; core_num cannot be translated into caller scope";
    const auto& params = spec.group->params_;
    std::unordered_map<const Var*, ExprPtr> param_to_arg;
    INTERNAL_CHECK(params.size() == args.size()) << "Group launch must supply every parameter";
    for (size_t i = 0; i < params.size(); ++i) {
      if (params[i] && args[i]) param_to_arg.emplace(params[i].get(), args[i]);
    }
    // No mapping to apply — a param-less Group, or a constant core_num that
    // references nothing. Substitution would be a no-op either way.
    auto translated =
        param_to_arg.empty() ? spec.core_num : transform_utils::Substitute(spec.core_num, param_to_arg);
    RejectCalleeBoundCoreNum(spec, translated);
    return translated;
  }

  /// The dispatch's args can only recover a count the cluster *captured* from
  /// the caller. A count bound by a statement INSIDE ``pl.cluster()`` has no
  /// corresponding arg, so it would be stamped onto the dispatch still naming a
  /// Var only the callee binds — the closed-scope violation this carrier move
  /// exists to remove, reappearing at the call site. Reject it with an
  /// actionable message instead of emitting an unbound name.
  static void RejectCalleeBoundCoreNum(const SpmdLaunchSpec& spec, const ExprPtr& translated) {
    if (spec.callee_bound.empty() || !translated) return;
    var_collectors::VarDefUseCollector uses;
    uses.VisitExpr(translated);
    for (const auto* used : uses.var_uses) {
      CHECK_SPAN(spec.callee_bound.count(used) == 0, spec.group->span_)
          << "pl.spmd() block count references '" << used->name_hint_
          << "', which is defined inside the enclosing pl.cluster(). The block count is evaluated at "
             "the cluster's launch site, so it must be computed before `with pl.cluster():` and "
             "captured, e.g.\n"
             "    n = pl.system.available_cluster_count()\n"
             "    with pl.cluster():\n"
             "        with pl.spmd(n):";
    }
  }

  const std::unordered_map<std::string, SpmdLaunchSpec>& specs_;
};

/// Assert no ``Submit`` inside a Group / Spmd wrapper body carries a dispatch
/// predicate or resource dependencies. Applied to every wrapper in the resulting program — freshly
/// outlined here, or already declared by the input program.
///
/// A ``with pl.at(level=pl.Level.CORE_GROUP, predicate=...):`` nested inside
/// ``pl.cluster()`` / ``pl.spmd()`` is outlined into a ``Submit`` by
/// ``OutlineIncoreScopes`` (pass 9) and then swept into the wrapper function
/// here. Orchestration codegen builds the task from the *outer* wrapper call
/// (``BuildSpmdCallDispatchPlan`` / ``BuildAivOnlyGroupDispatchPlan`` /
/// ``BuildMixedGroupDispatchPlan``), so the inner predicate has no runtime
/// carrier and would be silently dropped.
///
/// ``ASTParser._parse_at_predicate`` rejects the nesting where it can see it. It
/// cannot see through an ``@pl.function(type=Inline)`` helper: the helper body
/// parses on its own, and only ``InlineFunctions`` (pass 1) reveals which call
/// site it lands in. So this fires on user input as readily as on hand-built or
/// deserialized IR, and reports as ``CHECK`` rather than ``INTERNAL_CHECK``.
void CheckInnerDispatchMetadata(const FunctionPtr& wrapper_func) {
  class DispatchMetadataChecker : public IRVisitor {
   public:
    explicit DispatchMetadataChecker(std::string func_name) : func_name_(std::move(func_name)) {}

   protected:
    void VisitExpr_(const SubmitPtr& op) override {
      CHECK_SPAN(op->resource_deps_.empty(), op->span_)
          << "resource_deps on a Submit inside wrapper '" << func_name_
          << "' would be ignored. Declare it on the outer dispatch.";
      CHECK_SPAN(!op->predicate_.has_value(), op->span_)
          << "pl.at(..., predicate=(...)) is not supported inside pl.cluster() / pl.spmd(). It "
             "ended up in the wrapper function '"
          << func_name_
          << "', which is dispatched as one task, so the predicate has no runtime carrier and "
             "would be silently dropped. Move the predicate to the enclosing dispatch, or write "
             "the predicated pl.at at orchestration top level. Written directly this is rejected "
             "at parse time; it reaches here through an @pl.function(type=Inline) helper, whose "
             "call site the parser cannot see.";
      IRVisitor::VisitExpr_(op);
    }

   private:
    std::string func_name_;
  };

  DispatchMetadataChecker finder(wrapper_func->name_);
  finder.VisitStmt(wrapper_func->body_);
}

}  // namespace

/**
 * @brief Pass to outline Cluster and standalone Spmd scopes into separate functions
 *
 * This pass transforms ScopeStmt(Cluster) and ScopeStmt(Spmd) nodes into separate
 * Function(Group/Spmd) definitions and replaces the scope with a Call to the
 * outlined function.
 *
 * Requirements:
 * - Input IR must be in SSA form (run ConvertToSSA first)
 * - Processes both Opaque and Orchestration functions
 *
 * Transformation:
 * 1. Outline ScopeStmt(Cluster) into Function(Group) (first pass)
 * 2. Outline standalone ScopeStmt(Spmd) into Function(Spmd) (second pass)
 * 3. For nested Spmd inside Cluster: unwrap the Spmd scope and propagate
 *    core_num/sync_start onto the Group's dispatch (only the self-contained
 *    spmd_unwrapped marker stays on the Group)
 * 4. Parent function type is preserved (not promoted)
 */
Pass OutlineClusterScopes() {
  auto pass_func = [](const ProgramPtr& program) -> ProgramPtr {
    std::vector<FunctionPtr> new_functions;
    std::vector<FunctionPtr> all_outlined_functions;

    // Program-wide set of outlined function names, seeded with the existing
    // function names and shared across every ScopeOutliner (both the Cluster and
    // Spmd passes, across all functions) so duplicate `name_hint` values produced
    // from reused helpers auto-disambiguate instead of colliding at Program
    // construction (#1711).
    auto reserved_func_names = std::make_shared<std::unordered_set<std::string>>();
    for (const auto& [gvar, func] : program->functions_) {
      reserved_func_names->insert(func->name_);
    }

    for (const auto& [gvar, func] : program->functions_) {
      // Only process Opaque and orchestration-like (Orchestration / Graph)
      // bodies; Group functions are already outlined. A Cluster or Spmd scope
      // left un-outlined inside a Graph body makes the verifier below fail.
      if (func->func_type_ != FunctionType::Opaque && !IsOrchestrationLike(func->func_type_)) {
        new_functions.push_back(func);
        continue;
      }

      DispatchArgumentHoister hoister;
      auto dispatch_body = hoister.VisitStmt(func->body_);

      // First pass: outline Cluster scopes
      outline_utils::VarCollector type_collector;
      for (const auto& var : func->params_) {
        type_collector.CollectParameter(var);
      }
      type_collector.VisitStmt(dispatch_body);

      outline_utils::ScopeOutliner cluster_outliner(
          func->name_, type_collector.var_types, type_collector.var_objects, type_collector.known_names,
          type_collector.runtime_bindings, ScopeKind::Cluster, FunctionType::Group, "_cluster_", program,
          reserved_func_names);
      auto body_after_cluster = cluster_outliner.OutlineBody(dispatch_body);

      // Unwrap a ``pl.spmd`` nested inside each freshly outlined Group and move
      // its launch spec onto the dispatch the outliner just synthesised in THIS
      // body. Done here rather than in a trailing program-wide sweep because
      // that is the only point where the dispatch is still reachable.
      auto cluster_outlined = cluster_outliner.GetOutlinedFunctions();
      std::unordered_map<std::string, SpmdLaunchSpec> group_launch_specs;
      for (auto& outlined : cluster_outlined) {
        if (!outlined || outlined->func_type_ != FunctionType::Group) continue;
        SpmdLaunchSpec spec;
        outlined = UnwrapNestedSpmd(outlined, &spec);
        if (!spec.core_num) continue;
        spec.group = outlined;
        // Snapshot what the Group binds once, so the per-dispatch scope check
        // below is a hash lookup rather than a re-walk of the body.
        for (const auto& param : outlined->params_) {
          if (param) spec.callee_bound.insert(param.get());
        }
        var_collectors::VarDefUseCollector group_defs;
        if (outlined->body_) group_defs.VisitStmt(outlined->body_);
        spec.callee_bound.insert(group_defs.var_defs.begin(), group_defs.var_defs.end());
        group_launch_specs.emplace(outlined->name_, std::move(spec));
      }
      if (!group_launch_specs.empty()) {
        LaunchSpecStamper stamper(group_launch_specs);
        body_after_cluster = stamper.VisitStmt(body_after_cluster);
      }

      all_outlined_functions.insert(all_outlined_functions.end(), cluster_outlined.begin(),
                                    cluster_outlined.end());

      // Second pass: outline standalone Spmd scopes (those not inside a Cluster)
      outline_utils::VarCollector refreshed_collector;
      for (const auto& var : func->params_) {
        refreshed_collector.CollectParameter(var);
      }
      refreshed_collector.VisitStmt(body_after_cluster);

      // Build a lookup program that includes both the original functions and the
      // newly outlined cluster (Group) functions, so that spmd_outliner can resolve
      // callees created during the cluster pass and infer correct param directions.
      std::vector<FunctionPtr> lookup_functions;
      lookup_functions.reserve(program->functions_.size() + cluster_outlined.size());
      for (const auto& [_, existing] : program->functions_) {
        lookup_functions.push_back(existing);
      }
      lookup_functions.insert(lookup_functions.end(), cluster_outlined.begin(), cluster_outlined.end());
      auto lookup_program = std::make_shared<Program>(lookup_functions, program->name_, program->span_);

      outline_utils::ScopeOutliner spmd_outliner(
          func->name_, refreshed_collector.var_types, refreshed_collector.var_objects,
          refreshed_collector.known_names, refreshed_collector.runtime_bindings, ScopeKind::Spmd,
          FunctionType::Spmd, "_spmd_", lookup_program, reserved_func_names);
      auto body_after_spmd = spmd_outliner.OutlineBody(body_after_cluster);

      const auto& spmd_outlined = spmd_outliner.GetOutlinedFunctions();
      all_outlined_functions.insert(all_outlined_functions.end(), spmd_outlined.begin(), spmd_outlined.end());

      auto new_func = MutableCopy(func);
      new_func->body_ = body_after_spmd;
      new_functions.push_back(new_func);
    }

    // Add all outlined functions before the originals
    all_outlined_functions.insert(all_outlined_functions.end(), new_functions.begin(), new_functions.end());

    // A Group / Spmd wrapper is dispatched as a single task, so a dispatch
    // predicate on a ``Submit`` *inside* it has no runtime carrier and would be
    // silently dropped. The parser rejects the nesting; this is the backstop for
    // hand-built / deserialized IR. Swept over the final function list rather
    // than over the freshly outlined wrappers alone: a wrapper the input program
    // already declared skips the outlining loop above and reaches the program
    // only through ``new_functions``.
    for (const auto& wrapper : all_outlined_functions) {
      if (wrapper && wrapper->body_ &&
          (wrapper->func_type_ == FunctionType::Group || wrapper->func_type_ == FunctionType::Spmd)) {
        CheckInnerDispatchMetadata(wrapper);
        if (IsHostSpmd(wrapper)) (void)InspectHostSpmd(wrapper, program);
      }
    }

    return std::make_shared<Program>(all_outlined_functions, program->name_, program->span_);
  };

  return CreateProgramPass(pass_func, "OutlineClusterScopes", kOutlineClusterScopesProperties);
}

}  // namespace pass

// ============================================================================
// ClusterOutlined property verifier
// ============================================================================

namespace {

using ClusterOutlinedVerifier = outline_utils::ScopeKindAbsenceVerifier<ScopeKind::Cluster>;
using SpmdOutlinedVerifier = outline_utils::ScopeKindAbsenceVerifier<ScopeKind::Spmd>;

}  // namespace

class ClusterOutlinedPropertyVerifierImpl : public PropertyVerifier {
 public:
  [[nodiscard]] std::string GetName() const override { return "ClusterOutlined"; }

  void Verify(const ProgramPtr& program, std::vector<Diagnostic>& diagnostics) override {
    if (!program) return;
    for (const auto& [gv, func] : program->functions_) {
      if (!func || !func->body_) continue;
      // Group and Spmd functions are expected to contain cluster/spmd content
      if (IsWrapperType(func->func_type_)) continue;
      ClusterOutlinedVerifier cluster_verifier(
          diagnostics, "ClusterOutlined",
          "Cluster ScopeStmt found in non-Group function (should have been outlined)");
      cluster_verifier.VisitStmt(func->body_);
      SpmdOutlinedVerifier spmd_verifier(
          diagnostics, "ClusterOutlined",
          "Spmd ScopeStmt found in non-Group function (should have been outlined)");
      spmd_verifier.VisitStmt(func->body_);
    }
  }
};

PropertyVerifierPtr CreateClusterOutlinedPropertyVerifier() {
  return std::make_shared<ClusterOutlinedPropertyVerifierImpl>();
}

}  // namespace ir
}  // namespace pypto
