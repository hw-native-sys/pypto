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

// HardSyncallOccupancyValid verifier (issue #1935).
//
// The hard (FFTS) form of `system.syncall` waits for *every* physical core of
// its `core_type` to arrive at the barrier. Completing it needs two independent
// guarantees from the enclosing SPMD launch:
//   1. Full occupancy — one block per physical core. If the launch does not
//      fill all those cores, the unlaunched cores never reach the barrier.
//   2. sync_start — all blocks co-resident at once. Even at full occupancy, a
//      non-sync_start launch may dispatch blocks in waves; an early wave hits
//      the FFTS barrier and waits for a later wave that cannot dispatch until
//      the early one retires, so the barrier deadlocks.
// Either gap leaves the FFTS wait unable to complete, the AICore times out on
// device (507018), and the core needs a reset. The soft (GM-polling) form
// exists for partial occupancy. This verifier turns both runtime footguns into
// compile-time errors.
//
// It runs after SplitVectorKernel, once each launched kernel's FunctionType
// (AIV / AIC / Group) and final dual_aiv_dispatch geometry are settled, which
// lets us match the exact dispatch shape orchestration codegen emits:
//   - a `Call` dispatch carrying the launch spec (scope-based `with/for pl.spmd`
//     and `pl.cluster()`-nested `pl.spmd`, both outlined by
//     OutlineClusterScopes)                                                    [core_num Call attr]
//   - a `Submit` node with a core_num (`pl.spmd_submit(..., core_num=N)`,
//     or an `as tid` scope)                                                    [Submit::core_num_]
//   - a Function still spelling the spec in its own attrs — no pass produces
//     this, but hand-written / deserialized IR may                             [core_num Function attr]
//
// A launch width is one of:
//   - a compile-time literal N, checked against the target SoC's physical counts;
//   - a *launch-shape query* — `pl.system.available_cluster_count()` /
//     `pl.system.available_aiv_count()`, directly or through the Var it binds.
//     These resolve on device to the run's own geometry, so they fill their
//     core type by construction and need no count comparison. They are the
//     portable spelling: a literal matching this SoC's static counts is wrong
//     on any run whose device reports a different usable count — too few blocks
//     when more cores are available, too many when fewer are (which the runtime
//     rejects outright);
//   - a closed resource expression — full occupancy must be proven for a hard barrier;
//   - anything else (for example, an opaque host scalar) — occupancy/sync_start is
//     not checked, though width-independent impossibilities (mismatched single-core
//     barrier or missing mixed-Group lane participation) are still rejected.
//
// Given a launch site's width and its direct callee kernel K:
//   - K standalone single-AIV + aiv_only -> #VECTOR cores, queried by available_aiv_count
//   - K standalone dual-AIV   + aiv_only -> #CUBE clusters (2 AIVs/block), queried by available_cluster_count
//   - K standalone AIC        + aic_only -> #CUBE cores,   queried by available_cluster_count
//   - K standalone AIV/AIC + a *different* core_type (incl. the default `mix`) ->
//     unsatisfiable: the other core type has zero participants in a single-core
//     launch (even for a dual-AIV MixedKernels{INVALID, id, id} launch), so the
//     barrier can never complete regardless of the width.
//   - K Group (AIV-only / AIC-only) -> delegated to its lone sub-kernel.
//   - K Group (mixed AIC+AIV kernel) -> #CUBE core-groups (1 AIC each), queried by
//     available_cluster_count, for any barrier core_type; additionally, hard `mix`
//     barriers require both AIC and AIV sub-kernels to participate (when non-external)
//     and hard `mix`/`aiv_only` barriers require `dual_aiv_dispatch=True` on AIV so
//     AIV1 is actually launched.
// A literal N != required is an error (partial *and* over-occupancy), as is a
// query for the other core type. Independently, a launch that is exactly full
// but lacks sync_start is also an error.
//
// A bare hard-syncall kernel with no SPMD launch is not checked: occupancy is a
// launch-time property.

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/arith/const_fold.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/graph_replay_invariant.h"
#include "pypto/ir/transforms/utils/spmd_launch_utils.h"
#include "pypto/ir/verifier/verifier.h"

namespace pypto {
namespace ir {

namespace {

struct HardSyncall {
  std::string core_type;
  Span span;
};

// How a launch site spells its block count. `Const` carries a compile-time
// literal; the two query kinds name a `pl.system.available_*_count()` call,
// which resolves on device to that core type's own count and therefore fills
// it by construction; `Unknown` is anything else and is left unchecked.
enum class LaunchWidthKind { Const, ClusterCount, AivCount, ResourceExpression, Unknown };

struct LaunchWidth {
  LaunchWidthKind kind = LaunchWidthKind::Unknown;
  int64_t value = 0;                                  ///< Block count; only meaningful when kind == Const.
  std::optional<int64_t> upper_bound = std::nullopt;  ///< For a computed width.
};

// The query op that resolves to a core type's own count, as DSL spelling.
std::string QueryName(LaunchWidthKind kind) {
  INTERNAL_CHECK(kind == LaunchWidthKind::AivCount || kind == LaunchWidthKind::ClusterCount)
      << "Internal error: QueryName expects a launch-shape query kind";
  return kind == LaunchWidthKind::AivCount ? "pl.system.available_aiv_count()"
                                           : "pl.system.available_cluster_count()";
}

// Classify a Call used as a launch width. Only the two launch-shape queries
// are recognised; every other op is an opaque scalar producer.
LaunchWidthKind QueryKindOf(const CallPtr& call) {
  if (!call || !call->op_) return LaunchWidthKind::Unknown;
  if (IsOp(call, "system.available_cluster_count")) return LaunchWidthKind::ClusterCount;
  if (IsOp(call, "system.available_aiv_count")) return LaunchWidthKind::AivCount;
  return LaunchWidthKind::Unknown;
}

// Program-wide map from an SSA Var to the launch-shape query that defines it.
// A launch site's core_num typically references a Var bound in the *caller*
// (`n = pl.system.available_cluster_count()` in the orchestration body, then
// `with pl.spmd(n)`), so resolution cannot be function-local. Built once per
// Verify() run — one pass over every function body, O(N log N) overall.
class LaunchQueryDefCollector : public IRVisitor {
 public:
  std::unordered_map<const Var*, LaunchWidthKind> var_to_query;

  void VisitStmt_(const AssignStmtPtr& op) override {
    if (op && op->var_) {
      const LaunchWidthKind kind = QueryKindOf(As<Call>(op->value_));
      if (kind != LaunchWidthKind::Unknown) var_to_query.emplace(op->var_.get(), kind);
    }
    IRVisitor::VisitStmt_(op);
  }
};

// Collect the hard-form `system.syncall` calls in a kernel body. The hard form
// carries no `mode` kwarg (defaults to "hard"); the soft form sets mode="soft".
std::vector<HardSyncall> CollectHardSyncalls(const FunctionPtr& fn) {
  CallSubmitCollector collector;
  if (fn->body_) collector.VisitStmt(fn->body_);
  std::vector<HardSyncall> out;
  for (const auto& call : collector.calls) {
    if (!call->op_ || !IsOp(call, "system.syncall")) continue;
    if (call->GetKwarg<std::string>("mode", "hard") == "soft") continue;
    out.push_back({call->GetKwarg<std::string>("core_type", "mix"), call->span_});
  }
  return out;
}

std::string OccupancyMessage(const std::string& detail, int64_t launched, const std::string& requirement) {
  return "hard pl.system.syncall" + detail + " requires the SPMD launch to " + requirement +
         ", but the launch has " + std::to_string(launched) +
         " blocks. Use mode=\"soft\" (GM-polling) for partial occupancy.";
}

// Full occupancy fills every physical core, but the FFTS barrier also needs all
// those blocks *co-resident* — every core must be running this kernel at the
// same time. Only a sync_start launch guarantees that; without it the runtime
// may dispatch blocks in waves, so an early wave hits the barrier and waits for
// a later wave that cannot dispatch until the early one retires -> deadlock
// (507018). Occupancy is necessary but not sufficient; sync_start is the
// co-residency guarantee.
std::string SyncStartMessage(const std::string& detail) {
  return "hard pl.system.syncall" + detail +
         " requires the SPMD launch to set sync_start=True so all blocks are co-resident at the "
         "FFTS barrier; without it the runtime may dispatch blocks in waves and the barrier "
         "deadlocks on device (507018). Add sync_start=True to the launch, or use mode=\"soft\" "
         "(GM-polling).";
}

// A launch sized by the *other* core type's query fills that type, not the one
// the barrier waits on — full occupancy for the wrong set of cores.
std::string WrongQueryMessage(const std::string& detail, LaunchWidthKind used, LaunchWidthKind expected,
                              const std::string& requirement) {
  return "hard pl.system.syncall" + detail + " requires the SPMD launch to " + requirement +
         ", but the launch sizes itself on " + QueryName(used) + ". Use " + QueryName(expected) +
         " instead, or mode=\"soft\" (GM-polling) for partial occupancy.";
}

// Ordered launch-level gate for a hard syncall: full occupancy first, then
// co-residency (sync_start). Returns the diagnostic for the first unmet
// requirement, or nullopt when the launch satisfies both. Keeps the "occupancy
// before sync_start" policy in one place for the AIV / AIC / Group cases.
// `required` is the physical unit count of the barrier's core type and
// `matching_query` the launch-shape query that resolves to it; `requirement`
// names the occupancy target (e.g. "fill all 48 AIV cores ...").
std::optional<std::string> OccupancyGateMessage(const LaunchWidth& width, LaunchWidthKind matching_query,
                                                int64_t required, bool sync_start, const std::string& detail,
                                                const std::string& requirement) {
  if (width.kind == LaunchWidthKind::Unknown) return std::nullopt;
  if (width.kind == LaunchWidthKind::ResourceExpression) {
    const std::string units = matching_query == LaunchWidthKind::AivCount ? "AIV cores" : "clusters";
    std::string message = "hard pl.system.syncall" + detail + " requires all available " + units + ". ";
    if (width.upper_bound && *width.upper_bound < required) {
      message += "The launch is capped at " + std::to_string(*width.upper_bound) + ", but the target";
    } else {
      message += "The target";
    }
    return message + " supports up to " + std::to_string(required) + " " + units +
           "; this computed launch width does not guarantee full occupancy. Use " +
           QueryName(matching_query) + " or a soft barrier.";
  }
  if (width.kind == LaunchWidthKind::Const) {
    if (width.value != required) return OccupancyMessage(detail, width.value, requirement);
  } else if (width.kind != matching_query) {
    return WrongQueryMessage(detail, width.kind, matching_query, requirement);
  }
  if (!sync_start) return SyncStartMessage(detail);
  return std::nullopt;
}

std::string UnsatisfiableMessage(const std::string& core_type, const std::string& launch_kind,
                                 const std::string& missing_cores) {
  return "hard pl.system.syncall(core_type=\"" + core_type + "\") can never complete in a " + launch_kind +
         " launch: it waits for all " + missing_cores +
         " cores, but a single-core-type SPMD launch provides none of them. Use a barrier core_type that "
         "matches the launch, or launch this barrier from a mixed (cube+vector) kernel.";
}

}  // namespace

class HardSyncallOccupancyVerifierImpl : public PropertyVerifier {
 public:
  [[nodiscard]] std::string GetName() const override { return "HardSyncallOccupancy"; }

  // Per-Verify() cache for the hard-syncall walk. Like DirectCallees, this is a
  // pure function of the kernel, and a kernel dispatched from S launch sites
  // would otherwise be re-walked S times — the same nested-scan shape the
  // callee cache closes (pass-complexity.md).
  using SyncallCache = std::unordered_map<const Function*, std::vector<HardSyncall>>;

  static const std::vector<HardSyncall>& HardSyncallsCached(const FunctionPtr& fn, SyncallCache* cache) {
    auto [it, inserted] = cache->try_emplace(fn.get());
    if (inserted) it->second = CollectHardSyncalls(fn);
    return it->second;
  }

  void Verify(const ProgramPtr& program, std::vector<Diagnostic>& diagnostics) override {
    if (!program) return;
    // Occupancy depends on the target SoC's physical core counts; without a
    // configured backend (e.g. pure-IR unit tests) there is nothing to check.
    if (!backend::BackendConfig::IsConfigured()) return;
    const auto* be = backend::GetBackend();
    const int total_vector = be->GetCoreCount(ir::CoreType::VECTOR);
    const int total_cube = be->GetCoreCount(ir::CoreType::CUBE);

    // A launch width spelled as a query usually reaches the launch site through
    // a Var bound in the caller, so resolve those bindings program-wide first.
    LaunchQueryDefCollector query_defs;
    for (const auto& [gv, fn] : program->functions_) {
      if (fn && fn->body_) query_defs.VisitStmt(fn->body_);
    }

    graph_replay::ResourceCountResolver widths;
    SyncallCache syncall_cache;
    ForEachSpmdLaunch(program, [&](const SpmdLaunchSite& site) {
      auto width = ClassifyWidth(site.core_num, query_defs);
      // Replay invariance alone does not prove that a hard barrier has all
      // participants. Apply the same occupancy proof to ordinary launches.
      if (width.kind == LaunchWidthKind::Unknown) {
        bool too_large = false;
        auto closed = widths.Resolve(site.core_num, site.caller, site.launch_wrapper, &too_large);
        if (closed || too_large) {
          const auto range = graph_replay::GetSafeWidthRange(closed);
          if (range && range->full_count) {
            width.kind = *range->full_count == CoreType::VECTOR ? LaunchWidthKind::AivCount
                                                                : LaunchWidthKind::ClusterCount;
          } else if (const auto constant = closed ? arith::TryEvaluateIntConstant(closed) : std::nullopt) {
            width = {LaunchWidthKind::Const, *constant};
          } else {
            width.kind = LaunchWidthKind::ResourceExpression;
            if (range) width.upper_bound = range->max;
          }
        }
      }
      for (const auto& callee : site.kernels) {
        CheckLaunchedKernel(callee, width, site.sync_start, total_vector, total_cube, program, &syncall_cache,
                            diagnostics);
      }
    });
  }

 private:
  // Classify a launch site's core_num: a literal, one of the launch-shape
  // queries (used directly or through the Var it binds), or unclassifiable.
  static LaunchWidth ClassifyWidth(const ExprPtr& core_num_expr, const LaunchQueryDefCollector& query_defs) {
    if (auto core_num_const = As<ConstInt>(core_num_expr)) {
      return {LaunchWidthKind::Const, core_num_const->value_};
    }
    if (const LaunchWidthKind kind = QueryKindOf(As<Call>(core_num_expr)); kind != LaunchWidthKind::Unknown) {
      return {kind, 0};
    }
    if (auto var = AsVarLike(core_num_expr)) {
      auto it = query_defs.var_to_query.find(var.get());
      if (it != query_defs.var_to_query.end()) return {it->second, 0};
    }
    return {LaunchWidthKind::Unknown, 0};
  }

  static void CheckLaunchedKernel(const FunctionPtr& kernel, const LaunchWidth& width, bool sync_start,
                                  int total_vector, int total_cube, const ProgramPtr& program,
                                  SyncallCache* syncalls, std::vector<Diagnostic>& diagnostics) {
    if (!kernel) return;

    // Standalone AIV kernel:
    //  - plain (!dual_aiv_dispatch): rt_submit_aiv_task, 1 block = 1 AIV core.
    //  - dual-AIV (dual_aiv_dispatch=True, e.g. standalone pl.split_aiv):
    //    MixedKernels{INVALID, id, id}, 1 block = 1 cluster (2 AIV lanes, 0 AIC).
    // Neither shape provides any AIC cores, so mix / aic_only barriers can never
    // complete; aiv_only requires filling all VECTOR cores (via AivCount or
    // ClusterCount depending on single vs dual dispatch).
    if (kernel->func_type_ == FunctionType::AIV) {
      const bool dual = kernel->GetAttr<bool>(kAttrDualAivDispatch, false);
      const auto expected_query = dual ? LaunchWidthKind::ClusterCount : LaunchWidthKind::AivCount;
      const int64_t required = dual ? total_cube : total_vector;
      const std::string detail = dual ? "(core_type=\"aiv_only\") in dual-AIV kernel '" + kernel->name_ + "'"
                                      : "(core_type=\"aiv_only\")";
      const std::string requirement =
          dual ? "fill all " + std::to_string(total_cube) +
                     " clusters (one dual-AIV block per cluster, i.e. all " + std::to_string(total_vector) +
                     " AIV cores)"
               : "fill all " + std::to_string(total_vector) + " AIV cores (one block per physical core)";
      for (const auto& hs : HardSyncallsCached(kernel, syncalls)) {
        if (hs.core_type != "aiv_only") {
          diagnostics.emplace_back(DiagnosticSeverity::Error, "HardSyncallOccupancy", 0,
                                   UnsatisfiableMessage(hs.core_type, "vector-only (AIV)", "CUBE"), hs.span);
        } else if (auto msg = OccupancyGateMessage(width, expected_query, required, sync_start, detail,
                                                   requirement)) {
          diagnostics.emplace_back(DiagnosticSeverity::Error, "HardSyncallOccupancy", 0, *msg, hs.span);
        }
      }
      return;
    }

    // Standalone AIC kernel: 1 block = 1 AIC core. Symmetric to the AIV case.
    if (kernel->func_type_ == FunctionType::AIC) {
      for (const auto& hs : HardSyncallsCached(kernel, syncalls)) {
        if (hs.core_type != "aic_only") {
          diagnostics.emplace_back(DiagnosticSeverity::Error, "HardSyncallOccupancy", 0,
                                   UnsatisfiableMessage(hs.core_type, "cube-only (AIC)", "VECTOR"), hs.span);
        } else if (auto msg = OccupancyGateMessage(width, LaunchWidthKind::ClusterCount, total_cube,
                                                   sync_start, "(core_type=\"aic_only\")",
                                                   "fill all " + std::to_string(total_cube) +
                                                       " AIC cores (one block per physical core)")) {
          diagnostics.emplace_back(DiagnosticSeverity::Error, "HardSyncallOccupancy", 0, *msg, hs.span);
        }
      }
      return;
    }

    // Group kernel: delegate AIV-only / AIC-only Groups to their single member
    // (orchestration emits BuildSingleKernelSubmit for them). Mixed Groups
    // launch one cluster per block (#CUBE core-groups), and additionally require
    // symmetric AIC/AIV participation on hard `mix` barriers and dual-AIV
    // dispatch (`dual_aiv_dispatch=True`) on AIV for any hard `mix`/`aiv_only`
    // barrier so AIV1 actually launches and arrives.
    if (kernel->func_type_ == FunctionType::Group) {
      FunctionPtr aic;
      FunctionPtr aiv;
      for (const auto& sub : DirectCallees(kernel, program)) {
        if (!sub) continue;
        if (sub->func_type_ == FunctionType::AIC && !aic) aic = sub;
        if (sub->func_type_ == FunctionType::AIV && !aiv) aiv = sub;
      }
      if (!aic && aiv) {
        CheckLaunchedKernel(aiv, width, sync_start, total_vector, total_cube, program, syncalls, diagnostics);
        return;
      }
      if (aic && !aiv) {
        CheckLaunchedKernel(aic, width, sync_start, total_vector, total_cube, program, syncalls, diagnostics);
        return;
      }
      if (!aic || !aiv) return;

      const auto& aic_syncalls = HardSyncallsCached(aic, syncalls);
      const auto& aiv_syncalls = HardSyncallsCached(aiv, syncalls);
      if (aic_syncalls.empty() && aiv_syncalls.empty()) return;

      const auto find_first = [](const std::vector<HardSyncall>& list,
                                 const std::string& core_type) -> const HardSyncall* {
        for (const auto& hs : list) {
          if (hs.core_type == core_type) return &hs;
        }
        return nullptr;
      };
      const HardSyncall* aic_mix = find_first(aic_syncalls, "mix");
      const HardSyncall* aiv_mix = find_first(aiv_syncalls, "mix");
      const HardSyncall* aiv_only = find_first(aiv_syncalls, "aiv_only");

      bool missing_peer_mix = false;
      if (aic_mix && !aiv_mix && !aiv->HasAttr(kAttrExternalSource)) {
        diagnostics.emplace_back(DiagnosticSeverity::Error, "HardSyncallOccupancy", 0,
                                 "hard pl.system.syncall(core_type=\"mix\") in mixed kernel '" +
                                     kernel->name_ + "' requires both AIC ('" + aic->name_ + "') and AIV ('" +
                                     aiv->name_ + "') sub-kernels to participate, but AIV sub-kernel '" +
                                     aiv->name_ + "' has no hard mix syncall.",
                                 aic_mix->span);
        missing_peer_mix = true;
      }
      if (aiv_mix && !aic_mix && !aic->HasAttr(kAttrExternalSource)) {
        diagnostics.emplace_back(DiagnosticSeverity::Error, "HardSyncallOccupancy", 0,
                                 "hard pl.system.syncall(core_type=\"mix\") in mixed kernel '" +
                                     kernel->name_ + "' requires both AIC ('" + aic->name_ + "') and AIV ('" +
                                     aiv->name_ + "') sub-kernels to participate, but AIC sub-kernel '" +
                                     aic->name_ + "' has no hard mix syncall.",
                                 aiv_mix->span);
        missing_peer_mix = true;
      }

      const HardSyncall* vec_barrier = aiv_mix ? aiv_mix : (aiv_only ? aiv_only : aic_mix);
      if (!missing_peer_mix && vec_barrier && !aiv->GetAttr<bool>(kAttrDualAivDispatch, false)) {
        diagnostics.emplace_back(
            DiagnosticSeverity::Error, "HardSyncallOccupancy", 0,
            "hard pl.system.syncall(core_type=\"" + vec_barrier->core_type + "\") in mixed kernel '" +
                kernel->name_ + "' requires both AIV sub-lanes to participate, but AIV sub-kernel '" +
                aiv->name_ +
                "' is not dual-AIV dispatched (AIV1 is never launched, so the FFTS barrier deadlocks on "
                "device). Remove dual_aiv_dispatch=False, enable dual_aiv_dispatch=True on external AIV "
                "kernels, or use mode=\"soft\".",
            vec_barrier->span);
      }

      auto msg = OccupancyGateMessage(width, LaunchWidthKind::ClusterCount, total_cube, sync_start,
                                      " in mixed kernel '" + kernel->name_ + "'",
                                      "fill all " + std::to_string(total_cube) +
                                          " core-groups (one block per core-group, i.e. all " +
                                          std::to_string(total_cube) + " AIC cores)");
      if (msg) {
        const Span span = !aic_syncalls.empty() ? aic_syncalls.front().span : aiv_syncalls.front().span;
        diagnostics.emplace_back(DiagnosticSeverity::Error, "HardSyncallOccupancy", 0, *msg, span);
      }
    }
  }
};

PropertyVerifierPtr CreateHardSyncallOccupancyPropertyVerifier() {
  return std::make_shared<HardSyncallOccupancyVerifierImpl>();
}

}  // namespace ir
}  // namespace pypto
