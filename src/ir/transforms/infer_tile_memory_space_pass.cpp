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
#include <any>
#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/core/any_cast.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/auto_name_utils.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/packed_fp4_cast.h"
#include "pypto/ir/transforms/utils/tile_conversion_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/vf_helpers.h"
#include "pypto/ir/type.h"
#include "pypto/ir/verifier/verifier.h"
#include "src/ir/transforms/loop_invariant_mat_residency.h"
#include "src/ir/transforms/utils/var_value_collector.h"

namespace pypto {
namespace ir {

namespace {

// Look up input constraints for an op. Returns nullptr if none.
const std::vector<std::vector<MemorySpace>>* GetInputConstraints(const std::string& op_name) {
  auto& registry = OpRegistry::GetInstance();
  if (!registry.IsRegistered(op_name)) return nullptr;
  const auto& spec_opt = registry.GetEntry(op_name).GetMemorySpec();
  if (!spec_opt.has_value()) return nullptr;
  return &spec_opt->input_constraints;
}

// Prefer the non-Vec space when two demands collide on the same var. Vec acts as
// the permissive default, so a specialized demand (Mat, Left, Right, Acc) wins.
bool ShouldOverrideDemand(MemorySpace existing, MemorySpace incoming) {
  return existing == MemorySpace::Vec && incoming != MemorySpace::Vec;
}

// ============================================================================
// Phase 0: Backward demand collection
//
// For each op with `input_constraints`, record "this input var is demanded to
// live in this space". Then propagate demands backward through ops registered
// with `set_output_memory_inherit_input()` to a fixed point so that chains like
//   slice(tensor) -> fillpad -> matmul
// push the matmul's Mat demand back through fillpad onto the slice's output,
// enabling the downstream Phase 1 analyzer to resolve the slice-produced tile
// directly to Mat instead of routing through Vec.
// ============================================================================

class DemandCollector : public IRVisitor {
 public:
  [[nodiscard]] const std::map<VarPtr, MemorySpace>& GetDemands() const { return demands_; }

  // Left and Right are terminal buffers. A phi may be placed there only when
  // every use accepts the same operand space. Ordinary load-placement
  // preferences (which pick a winner among competing consumers) are weaker.
  [[nodiscard]] std::optional<MemorySpace> MatrixOperandJoin(const VarPtr& var) const {
    auto it = phi_uses_.find(var);
    if (it == phi_uses_.end() || it->second.total != it->second.matching) return std::nullopt;
    return it->second.target;
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    IRVisitor::VisitStmt_(op);
    for (size_t i = 0; i < op->return_vars_.size(); ++i) {
      const auto& var = op->return_vars_[i];
      if (!As<TileType>(var->GetType())) continue;
      phi_uses_.try_emplace(var);
      for (const auto& body : {op->then_body_, op->else_body_}) {
        if (!body || i >= body->yield_values_.size()) continue;
        auto source = AsVarLike(body->yield_values_[i]);
        if (phi_uses_.count(source)) phi_edges_.emplace_back(var, source);
      }
    }
  }

  // Nested results are visited before their enclosing yields. Walk the edges
  // backwards so a forwarding use counts only after all outer uses agree.
  void PropagateThroughPhiYields() {
    for (auto it = phi_edges_.rbegin(); it != phi_edges_.rend(); ++it) {
      if (auto target = MatrixOperandJoin(it->first)) {
        RecordMatrixUse(phi_uses_.at(it->second), *target);
      }
    }
  }

  void VisitExpr_(const VarPtr& op) override {
    if (auto it = phi_uses_.find(op); it != phi_uses_.end()) {
      ++it->second.total;
    }
    IRVisitor::VisitExpr_(op);
  }

  void VisitStmt_(const AssignStmtPtr& op) override {
    if (auto call = As<Call>(op->value_)) {
      RecordDirectDemands(call);
      RecordInheritInputEdge(op->var_, call);
    }
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const EvalStmtPtr& op) override {
    if (auto call = As<Call>(op->expr_)) {
      RecordDirectDemands(call);
    }
    IRVisitor::VisitStmt_(op);
  }

  /// A `pl.while_` carry is the same construct as a `pl.range` carry -- same
  /// iter_args_ / return_vars_ / body_ shape -- so it needs the same edge.
  void VisitLoopStmt_(const LoopStmtPtr& op) override {
    RecordCarryEdges(op->iter_args_);
    IRVisitor::VisitLoopStmt_(op);
  }

  /// Propagate demand backward through OutputMemoryInheritsInput() ops.
  /// Edges `dst -> src` are captured in program order during the forward visit;
  /// since the inherit-input relation flows strictly backward (dst defined
  /// after src), a single reverse-order sweep reaches the fixed point in O(N).
  void PropagateThroughInheritInputOps() {
    for (auto it = edges_.rbegin(); it != edges_.rend(); ++it) {
      const auto& [dst, src] = *it;
      auto out_it = demands_.find(dst);
      if (out_it == demands_.end()) continue;
      auto [ins_it, inserted] = demands_.try_emplace(src, out_it->second);
      if (!inserted && ShouldOverrideDemand(ins_it->second, out_it->second)) {
        ins_it->second = out_it->second;
      }
    }
  }

 private:
  struct PhiUses {
    std::optional<MemorySpace> target;
    size_t total = 0;
    size_t matching = 0;
  };
  static void RecordMatrixUse(PhiUses& uses, MemorySpace target) {
    if (!uses.target) uses.target = target;
    if (uses.target == target) ++uses.matching;
  }

  std::vector<std::pair<VarPtr, VarPtr>> phi_edges_;
  std::map<VarPtr, PhiUses> phi_uses_;
  std::map<VarPtr, MemorySpace> demands_;
  // `dst -> src` demand edges -- ops with OutputMemoryInheritsInput(), plus each
  // loop carry's `iter_arg -> init` -- captured in program order. Walked in
  // reverse in PropagateThroughInheritInputOps.
  std::vector<std::pair<VarPtr, VarPtr>> edges_;
  void RecordDirectDemands(const CallPtr& call) {
    auto& reg = OpRegistry::GetInstance();
    if (!reg.IsRegistered(call->op_->name_)) return;
    const auto& spec = reg.GetEntry(call->op_->name_).GetMemorySpec();
    if (!spec.has_value()) return;
    for (size_t i = 0; i < spec->input_constraints.size() && i < call->args_.size(); ++i) {
      const auto& allowed = spec->input_constraints[i];
      if (allowed.empty()) continue;
      // AsVarLike (not As<Var>) so a loop-carried operand is matched — an
      // IterArg has its own ObjectKind, so As<Var> returns null for it and the
      // operand's demand goes unrecorded (kind_traits).
      auto var = AsVarLike(call->args_[i]);
      if (!var) continue;
      // Preferred space: the first allowed entry. Backends are expected to list
      // the canonical choice first (e.g. tile.store uses {Vec, Acc} — a Vec
      // producer needs no move, and Acc-origin tiles keep their space).
      MemorySpace demand = allowed[0];
      if (auto phi = phi_uses_.find(var);
          phi != phi_uses_.end() && (demand == MemorySpace::Left || demand == MemorySpace::Right)) {
        RecordMatrixUse(phi->second, demand);
      }
      auto [it, inserted] = demands_.try_emplace(var, demand);
      if (!inserted && ShouldOverrideDemand(it->second, demand)) {
        it->second = demand;
      }
    }
  }

  /// Record one `iter_arg -> init` demand edge per loop carry.
  ///
  /// A loop carry is a demand edge like any other view chain: Phase 1 seeds each
  /// iter-arg's space *from its init*, so whatever space the body demands of the
  /// iter-arg is the space the init producer has to be placed in. This lets a
  /// demand raised inside the body reach the producer outside the loop -- e.g. a
  /// `tile.create` accumulator carried into `tile.matmul_acc` is then born in Acc
  /// instead of defaulting to Vec.
  ///
  /// Emplaced before descending into the body so the reverse sweep still sees
  /// strictly backward edges: the body's edges are appended after these and are
  /// therefore swept first, by which time each iter-arg's own demand is known.
  void RecordCarryEdges(const std::vector<IterArgPtr>& iter_args) {
    for (const auto& iter_arg : iter_args) {
      if (!iter_arg) continue;
      if (auto init_var = AsVarLike(iter_arg->initValue_)) {
        edges_.emplace_back(iter_arg, init_var);
      }
    }
  }

  void RecordInheritInputEdge(const VarPtr& dst, const CallPtr& call) {
    if (!dst) return;
    // Deliberately the raw `OutputMemoryInheritsInput()` flag, NOT
    // `op_predicates::IsBufferAliasingViewOp`. This pass propagates the memory
    // *space*, which is exactly what the flag declares; aliasing the input's
    // *buffer* is the stricter `inherit && IsInplaceSafe()`. `tile.transpose` is
    // the case that separates them: it lands in its input's space (so it needs
    // this edge) while permuting into a fresh buffer (so it is not a view).
    auto& reg = OpRegistry::GetInstance();
    if (!reg.IsRegistered(call->op_->name_)) return;
    if (!reg.GetEntry(call->op_->name_).OutputMemoryInheritsInput()) return;
    for (const auto& arg : call->args_) {
      auto var = AsVarLike(arg);
      if (!var) continue;
      if (!As<TileType>(var->GetType()) && !As<TensorType>(var->GetType())) continue;
      edges_.emplace_back(dst, var);
      break;  // first tile-typed input only (matches inherit-input semantics)
    }
  }
};

// ============================================================================
// Phase 1: Analyze - infer memory_space for each tile variable
// ============================================================================

class TileMemorySpaceAnalyzer : public IRVisitor {
 public:
  TileMemorySpaceAnalyzer(const std::vector<VarPtr>& params, const DemandCollector& demands,
                          FunctionType func_type, ProgramPtr program)
      : demands_(demands), program_(std::move(program)) {
    for (const auto& var : params) {
      auto tile_type = As<TileType>(var->GetType());
      if (!tile_type) continue;

      // An InCore kernel is entered from orchestration, which speaks tensors:
      // a tile parameter there means an earlier pass produced a malformed
      // signature.
      INTERNAL_CHECK(func_type != FunctionType::InCore)
          << "InCore function parameter '" << var->name_hint_
          << "' has TileType, but InCore parameters must be TensorType";

      // AIC and AIV are different: they are sub-workers entered from a mixed
      // kernel, so a tile parameter is the ordinary cross-core handoff (the
      // c2v operand ExpandMixedKernel threads through, or a hand-authored
      // equivalent). Its space is fixed by the caller, not by this pass -- so
      // seed from it rather than infer it, and every downstream inherit-input
      // op resolves against the real space.
      CHECK_SPAN(tile_type->memory_space_.has_value(), var->span_)
          << "The tile parameter '" << var->name_hint_ << "' of this " << FunctionTypeToString(func_type)
          << " function has no memory space. A parameter's space is part of the signature -- the "
             "caller decides where the tile lives, so the compiler cannot infer it here. Name it "
             "in the annotation, e.g. pl.Tile[[...], dtype, pl.Mem.Vec].";
      var_memory_[var] = *tile_type->memory_space_;
    }
  }

  [[nodiscard]] const std::map<VarPtr, MemorySpace>& GetVarMemory() const { return var_memory_; }
  [[nodiscard]] const std::map<VarPtr, MemorySpace>& GetOperandJoins() const { return operand_joins_; }

  void VisitStmt_(const AssignStmtPtr& op) override {
    std::vector<ExprPtr> aliases;
    if (auto call = As<Call>(op->value_); auto helper = ResolveVFCall(call, program_)) {
      aliases = VFReturnedArguments(helper, call);
      if (As<TupleType>(op->var_->GetType())) vf_returns_[op->var_.get()] = aliases;
    } else if (auto source = AsVarLike(op->value_)) {
      if (auto it = vf_returns_.find(source.get()); it != vf_returns_.end()) {
        vf_returns_[op->var_.get()] = it->second;
      }
    } else if (auto item = As<TupleGetItemExpr>(op->value_)) {
      auto tuple = AsVarLike(item->tuple_);
      if (tuple && vf_returns_.count(tuple.get())) {
        const auto& values = vf_returns_.at(tuple.get());
        INTERNAL_CHECK_SPAN(item->index_ >= 0 && static_cast<size_t>(item->index_) < values.size(), op->span_)
            << "Internal error: VF tuple projection out of bounds";
        aliases = {values[item->index_]};
      }
    }
    if (As<TileType>(op->var_->GetType()) && aliases.size() == 1) {
      auto source = AsVarLike(aliases[0]);
      INTERNAL_CHECK_SPAN(source && var_memory_.count(source), op->span_)
          << "Internal error: VF result source has no inferred memory space";
      var_memory_[op->var_] = var_memory_.at(source);
      IRVisitor::VisitStmt_(op);
      return;
    }
    if (!op->var_ || !As<TileType>(op->var_->GetType())) {
      IRVisitor::VisitStmt_(op);
      return;
    }

    if (auto call = As<Call>(op->value_)) {
      const std::string& op_name = call->op_->name_;
      if (op_name.rfind("tile.", 0) == 0) {
        var_memory_[op->var_] = InferFromOp(op_name, call, op->var_);
      } else {
        // Non-tile ops producing TileType: default to Vec
        var_memory_[op->var_] = MemorySpace::Vec;
      }
    } else if (auto src_var = AsVarLike(op->value_)) {
      // Plain SSA alias `y = x`. Inherit x's memory space onto y so later
      // phases (MoveCollector, Phase 3) see a consistent memory_space on the
      // alias. The Python frontend emits these when eliding no-op
      // tensor.fillpad(pad=zero) calls whose input already has a matching
      // valid_shape — the alias is value-identical to its source.
      CheckResolved(src_var);
      auto src_it = var_memory_.find(src_var);
      if (src_it != var_memory_.end()) {
        var_memory_[op->var_] = src_it->second;
      }
    }

    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const SimtLaunchStmtPtr& op) override {
    for (size_t i = 0; i < op->results_.size(); ++i) {
      if (!As<TileType>(op->results_[i]->GetType())) continue;
      auto source = AsVarLike(op->args_[op->result_param_indices_[i]]);
      if (!source) continue;
      if (auto found = var_memory_.find(source); found != var_memory_.end()) {
        var_memory_[op->results_[i]] = found->second;
      } else if (auto tile = As<TileType>(source->GetType()); tile && tile->memory_space_) {
        var_memory_[op->results_[i]] = *tile->memory_space_;
      }
    }
    // Register definitions during analysis, before loop/branch yields feed
    // their result placements back to the corresponding control-flow results.
    IRVisitor::VisitStmt_(op);
  }

  /// A `pl.while_` carry is the same construct as a `pl.range` carry -- same
  /// iter_args_ / return_vars_ / body_ shape -- so it needs the same seeding and
  /// back-propagation. Without them a while-carried tile reaches Phase 2 absent
  /// from var_memory_, so its constraint check is skipped, no tile.move is
  /// queued, and the operand keeps whatever space (or none) it arrived with.
  void VisitLoopStmt_(const LoopStmtPtr& op) override {
    SeedIterArgsFromInit(op->iter_args_);
    IRVisitor::VisitLoopStmt_(op);
    BackPropagateCarries(op->iter_args_, op->return_vars_, op->body_);
  }

  /// Seed each TileType iter-arg's memory space from its init value before
  /// analysing the body, so an inherit-input op in the body inherits the
  /// carried-in space instead of InheritFromInput falling through to a
  /// co-argument. Notably tile.assemble(target, source, offset) is
  /// output_inherits_input on its *target* (arg0); for a full-K Mat-scratch the
  /// target is the Mat scratch iter-arg, which is still unresolved when the body
  /// is analysed — without this seed InheritFromInput skips it and returns the
  /// Acc *source* (arg1), forcing the whole [M, N] scratch chain into Acc and
  /// overflowing L0c. BackPropagateCarries still promotes a conservatively-Vec
  /// init that the body writes as Acc (matmul_acc accumulator).
  /// AsVarLike (not As<Var>) so an inner loop whose init is the outer iter-arg is
  /// also seeded. When the init carrier was never visited by the AssignStmt path
  /// (e.g. an IfStmt return var), it is absent from var_memory_ but still carries a
  /// memory_space_ in its TileType — fall back to that so the seed resolves
  /// regardless of the init's statement shape (mirrors the yield_memory lookup).
  void SeedIterArgsFromInit(const std::vector<IterArgPtr>& iter_args) {
    for (const auto& iter_arg : iter_args) {
      if (!As<TileType>(iter_arg->GetType())) continue;
      if (auto init_var = AsVarLike(iter_arg->initValue_)) {
        if (auto space = ControlFlowSpace(init_var)) var_memory_[iter_arg] = *space;
      }
    }
  }

  /// Copy each yielded value's space onto the matching return_var, and force it
  /// back onto the iter-arg and its init carrier. Shared by ForStmt and WhileStmt.
  void BackPropagateCarries(const std::vector<IterArgPtr>& iter_args, const std::vector<VarPtr>& return_vars,
                            const ControlFlowBodyPtr& body) {
    if (return_vars.empty()) return;

    for (size_t i = 0; i < return_vars.size(); ++i) {
      if (!As<TileType>(return_vars[i]->GetType())) continue;
      // AsVarLike (not As<Var>) so a yielded IterArg is matched — the mirror of
      // the init seeding above. A carry held across the loop yields the IterArg
      // itself (the pass-through slot of `pl.yield_(a, b_next)`), and a nested
      // loop may yield the enclosing loop's IterArg. IterArg has its own
      // ObjectKind, so As<Var> returns null for both and the whole slot — the
      // return_var and the iter_arg back-propagation below — is skipped.
      auto yield_var = AsVarLike(body->yield_values_[i]);
      if (!yield_var) continue;

      auto yield_memory = ControlFlowSpace(yield_var);
      if (!yield_memory.has_value()) continue;

      var_memory_[return_vars[i]] = *yield_memory;

      // Back-propagation handles the accumulator pattern: a tile.create
      // conservatively defaults to Mem.Vec but the loop body writes a
      // different space (e.g. Acc from matmul_acc). Without this override the
      // final tile.store reads a Vec tile and ExpandMixedKernel misclassifies
      // the kernel as mixed, producing broken AIC/AIV IR.
      if (i < iter_args.size()) {
        var_memory_[iter_args[i]] = *yield_memory;
        // Any TileType init carrier needs to agree with the promoted iter_arg,
        // whether or not the analyzer has already recorded it — e.g. an IfStmt
        // return_var used as the loop init is never visited by the AssignStmt
        // path, so it would otherwise keep its old memory space.
        // AsVarLike (not As<Var>) for the same reason the seeding loop above uses
        // it: an inner loop's init is the enclosing loop's IterArg, and the two
        // share a buffer, so the promotion has to reach the outer carrier too.
        if (auto init_var = AsVarLike(iter_args[i]->initValue_);
            init_var && As<TileType>(init_var->GetType())) {
          var_memory_[init_var] = *yield_memory;
        }
      }
    }
  }

  // Record each TileType phi (IfStmt return_var) in var_memory_ from its branch
  // yields, the sibling of the ForStmt carry propagation above.
  //
  // Without this the analyzer only ever populates var_memory_ from AssignStmts
  // and ForStmt carries, so a phi is absent from the map and *every* consumer
  // that looks it up degrades silently on the miss: InheritFromInput falls
  // through to a co-argument, CheckInputConstraints skips the operand entirely
  // (queueing no tile.move, so an op's declared input space is left violated —
  // e.g. `tile.cast`, which requires Vec, keeps an Acc phi operand and the
  // cube→vector cut then has no boundary tile.move for ExpandMixedKernel to
  // turn into tpush/tpop), and the Phase-3 mutator skips the retype.
  //
  // Derive from the yields rather than reading the return_var's own annotation:
  // a branch may have been re-inferred during this same run (the accumulator
  // pattern the ForStmt override documents — a conservatively-Vec tile.create
  // that the body writes as Acc), which leaves the annotation stale. The
  // annotation is still the fallback, mirroring the yield_memory lookup above.
  void VisitStmt_(const IfStmtPtr& op) override {
    IRVisitor::VisitStmt_(op);

    if (op->return_vars_.empty()) return;

    auto then_yield = op->then_body_;
    auto else_yield = op->else_body_;
    if (!then_yield && !else_yield) return;

    for (size_t i = 0; i < op->return_vars_.size(); ++i) {
      const auto& rv = op->return_vars_[i];
      auto rv_tile = As<TileType>(rv->GetType());
      if (!rv_tile) continue;

      auto then_memory = YieldMemoryAt(then_yield, i);
      auto else_memory = YieldMemoryAt(else_yield, i);
      if (then_memory && else_memory) {
        const auto target = demands_.MatrixOperandJoin(rv);
        if (target) {
          const auto reaches_operand = [&](MemorySpace source) {
            return source == *target || source == MemorySpace::Mat || source == MemorySpace::Vec;
          };
          // When both arms already produce L0, rebuild the result from their
          // rewritten views as well: nested joins may have dropped padding.
          if ((*then_memory != *else_memory || *then_memory == *target) && reaches_operand(*then_memory) &&
              reaches_operand(*else_memory)) {
            operand_joins_[rv] = *target;
            var_memory_[rv] = *target;
            continue;
          }
        }
        if (*then_memory != *else_memory) {
          divergent_results_.insert(rv);
          continue;
        }
      }

      std::optional<MemorySpace> memory = then_memory.has_value() ? then_memory : else_memory;
      if (!memory.has_value()) memory = rv_tile->memory_space_;
      if (memory.has_value()) var_memory_[rv] = *memory;
    }
  }

 private:
  std::set<VarPtr> divergent_results_;
  std::map<VarPtr, MemorySpace> operand_joins_;
  const DemandCollector& demands_;
  ProgramPtr program_;
  std::map<const Var*, std::vector<ExprPtr>> vf_returns_;
  std::map<VarPtr, MemorySpace> var_memory_;

  /// Memory space of `yield`'s value at position `i`: the analyzed space when the
  /// value was visited, else its TileType annotation.
  std::optional<MemorySpace> YieldMemoryAt(const ControlFlowBodyPtr& yield, size_t i) {
    if (!yield || i >= yield->yield_values_.size()) return std::nullopt;
    return ControlFlowSpace(AsVarLike(yield->yield_values_[i]));
  }

  void CheckResolved(const VarPtr& var) const {
    CHECK_SPAN(!divergent_results_.count(var), var->span_)
        << "Control-flow tile " << var->name_hint_ << " has unresolved branch memory spaces";
  }

  [[nodiscard]] std::optional<MemorySpace> ControlFlowSpace(const VarPtr& var) const {
    if (!var) return std::nullopt;
    CheckResolved(var);
    auto it = var_memory_.find(var);
    if (it != var_memory_.end()) return it->second;
    auto tile = As<TileType>(var->GetType());
    if (tile) return tile->memory_space_;
    return std::nullopt;
  }

  MemorySpace InferFromOp(const std::string& op_name, const CallPtr& call, const VarPtr& out_var) {
    auto& registry = OpRegistry::GetInstance();

    // Handle unregistered ops (backward compat)
    if (!registry.IsRegistered(op_name)) {
      return MemorySpace::Vec;
    }

    const auto& entry = registry.GetEntry(op_name);
    const auto& spec_opt = entry.GetMemorySpec();
    if (!spec_opt.has_value() || !spec_opt->deduce_output_memory) {
      // no_memory_spec ops (e.g. tile.tpop_*): read memory_space from Call return type
      if (auto tile_type = As<TileType>(call->GetType())) {
        if (tile_type->memory_space_.has_value() && *tile_type->memory_space_ != MemorySpace::DDR) {
          return *tile_type->memory_space_;
        }
      }
      return MemorySpace::Vec;
    }

    auto result = spec_opt->deduce_output_memory(call->kwargs_);
    if (result.has_value()) {
      return *result;
    }

    // Resolver returned nullopt — kwarg absent. Two cases:
    // (1) Inherit-input op (fillpad/slice/...): output = first tile input's
    //     space. Demand back-prop ensures input is or will be resolved to
    //     match consumer demand.
    // (2) Retargetable producer whose kwarg is absent (e.g. a converter chose
    //     to let the pass decide): consult backward demand, then fall back.
    // We never override a present kwarg — a Left/Right/Acc demand from a
    // compute op (matmul) cannot be satisfied by a DDR load directly and must
    // still route through Mat with a subsequent tile.move.
    if (spec_opt->output_inherits_input) {
      return InheritFromInput(call).value_or(MemorySpace::Vec);
    }
    if (entry.HasRetargetableMemoryKwarg()) {
      auto demand_it = demands_.GetDemands().find(out_var);
      if (demand_it != demands_.GetDemands().end()) {
        MemorySpace demand = demand_it->second;
        // Retargetable DDR-facing producers (tile.load) can only directly
        // produce {Vec, Mat}; specialized demands (Left/Right/Acc/Bias) from
        // downstream compute ops (matmul etc.) must be reached via a
        // tile.move inserted by Phase 2 MoveCollector. Clamping here keeps
        // the producer's output hardware-valid and preserves the move chain.
        //
        // `StagingSpaceForLoad` holds that clamp, and holds it for the whole
        // compiler: the `input_reqs` bridge in ConvertTensorToTileOps creates
        // its loads through the same function, so a bridged load and a load
        // this pass retargets place the same operand in the same buffer.
        if (auto staged = StagingSpaceForLoad(demand)) return *staged;
        // A demand for a space with no inbound move edge -- today only Acc,
        // since nothing writes L0C except the MAD unit -- cannot be staged
        // through anywhere. The value has to be *created* where it is needed.
        //
        // An allocation producer can do exactly that: `tile.create` declares
        // `no_execution_memory_access()`, so it moves no data and is free to
        // name any buffer the hardware can hold a tile in. Honour the demand
        // directly and the accumulator is born in L0C, which is what
        // `tile.matmul_acc` requires.
        //
        // A DDR-facing producer cannot: `tile.load` drives MTE2, which fills
        // {Vec, Mat} and never L0C. Falling through to the Vec fallback here
        // would leave Phase 2 to "repair" the mismatch with a move into Acc
        // that no target implements -- an invalid `tile.move` that survives to
        // the backend and aborts there, naming neither the tile nor the line
        // that created it. Report it here instead, where the span is exact.
        if (!IsTileMoveEverPossibleInto(demand)) {
          if (entry.GetExecutionMemoryAccessEvidence() == ExecutionMemoryAccessEvidence::NoAccess) {
            return demand;
          }
          CHECK_SPAN(false, call->span_)
              << "The operator " << op_name << " produces a value that " << MemorySpaceToString(demand)
              << " memory is required for, but it cannot write that memory: no target has any data "
                 "path into "
              << MemorySpaceToString(demand)
              << " memory -- only the matrix unit writes it -- so the compiler can neither produce "
                 "the value there nor copy it there afterwards. An accumulator has to come from a "
                 "matmul, or from an allocation (pl.tile.create) that the compiler is free to place "
                 "in "
              << MemorySpaceToString(demand) << " memory.";
        }
      }
    }
    return InheritFromInput(call).value_or(MemorySpace::Vec);
  }

  std::optional<MemorySpace> InheritFromInput(const CallPtr& call) {
    // AsVarLike (not As<Var>) so an IterArg argument is matched — e.g.
    // tile.assemble's Mat scratch target (arg0) inside a full-K pipeline loop.
    // With As<Var> the IterArg is skipped and the inherit falls through to a
    // co-argument (the Acc source, arg1), forcing the scratch into Acc.
    for (const auto& arg : call->args_) {
      if (auto var = AsVarLike(arg)) {
        CheckResolved(var);
        auto it = var_memory_.find(var);
        if (it != var_memory_.end()) {
          return it->second;
        }
      }
    }
    return std::nullopt;
  }
};

// ============================================================================
// Phase 2: Collect needed tile.move insertions for input constraint mismatches
// ============================================================================

// Key: (producer variable, target memory space)
using MoveKey = std::pair<VarPtr, MemorySpace>;
struct MoveKeyLess {
  bool operator()(const MoveKey& a, const MoveKey& b) const {
    if (a.first != b.first) return a.first < b.first;
    return static_cast<int>(a.second) < static_cast<int>(b.second);
  }
};

std::set<const Var*> CollectStorageViewAliases(const StmtPtr& body) {
  VarValueCollector definitions;
  definitions.VisitStmt(body);
  std::unordered_map<const Var*, std::vector<const Var*>> users;
  std::set<const Var*> aliases;
  std::vector<const Var*> pending;
  for (const auto& [var, inputs] : definitions.values) {
    if (!As<TileType>(var->GetType())) continue;
    for (const auto& input : inputs) {
      if (IsOp(As<Call>(input), "tile.storage_view") && aliases.insert(var).second) {
        pending.push_back(var);
      }
      if (auto source = AsVarLike(op_predicates::GetBufferAliasSource(input))) {
        users[source.get()].push_back(var);
      }
    }
  }
  // One incoming view suffices: copying a writable join or carry could
  // discard a write on that path. Follow each alias edge once.
  while (!pending.empty()) {
    const auto* var = pending.back();
    pending.pop_back();
    if (const auto it = users.find(var); it != users.end()) {
      for (const auto* user : it->second) {
        if (aliases.insert(user).second) pending.push_back(user);
      }
    }
  }
  return aliases;
}

class MoveCollector : public IRVisitor {
 public:
  MoveCollector(const std::map<VarPtr, MemorySpace>& var_memory, const StmtPtr& body)
      : var_memory_(var_memory), body_(body) {}

  [[nodiscard]] const std::set<MoveKey, MoveKeyLess>& GetNeededMoves() const { return needed_moves_; }

  void VisitStmt_(const AssignStmtPtr& op) override {
    if (auto call = As<Call>(op->value_)) {
      CheckInputConstraints(call);
    }
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const EvalStmtPtr& op) override {
    if (auto call = As<Call>(op->expr_)) {
      CheckInputConstraints(call);
    }
    IRVisitor::VisitStmt_(op);
  }

 private:
  const std::map<VarPtr, MemorySpace>& var_memory_;
  const StmtPtr& body_;
  std::optional<std::set<const Var*>> storage_view_aliases_;
  std::set<MoveKey, MoveKeyLess> needed_moves_;

  bool IsWritableStorageView(const CallPtr& call, size_t index, const VarPtr& var) {
    const auto* entry = LookupOpEntry(call->op_);
    if (!entry || entry->GetIRStage() != OpIRStage::Functional ||
        !ArgEffectWrites(entry->GetArgEffect(index, call->kwargs_))) {
      return false;
    }
    if (!storage_view_aliases_) storage_view_aliases_ = CollectStorageViewAliases(body_);
    return storage_view_aliases_->count(var.get()) != 0;
  }

  void CheckInputConstraints(const CallPtr& call) {
    const auto* constraints = GetInputConstraints(call->op_->name_);
    if (!constraints) return;

    for (size_t i = 0; i < constraints->size() && i < call->args_.size(); ++i) {
      const auto& allowed_spaces = (*constraints)[i];
      if (allowed_spaces.empty()) continue;

      // AsVarLike: a loop-carried operand is an IterArg, which As<Var> skips.
      // Skipping it queues no tile.move, so the op keeps an operand in a space
      // its input_constraints forbid -- e.g. a Vec tile carried into
      // tile.matmul's Right slot, which no target can execute.
      auto var = AsVarLike(call->args_[i]);
      if (!var) continue;
      auto it = var_memory_.find(var);
      if (it == var_memory_.end()) continue;

      bool allowed =
          std::find(allowed_spaces.begin(), allowed_spaces.end(), it->second) != allowed_spaces.end();
      if (!allowed) {
        // A write through a storage view must reach its caller's allocation.
        CHECK_SPAN(!IsWritableStorageView(call, i, var), call->span_)
            << call->op_->name_ << " memory space mismatch for writable Tile argument " << i << ": got "
            << MemorySpaceToString(it->second) << ", expected " << MemorySpaceToString(allowed_spaces[0]);
        // Guard only the destination, not the specific src -> dst pair. A space
        // with no inbound edge anywhere (Acc) can never be reached by a move,
        // so requesting one is a Phase 1 placement bug. Which *pairs* a given
        // target implements is PTOAS's `TMovOp::verify`, and PyPTO has no
        // faithful copy of it: `SoC::GetMemoryGraph()` models the memory
        // hierarchy for `FindMemPath`, not tmov legality, and omits edges this
        // pipeline emits and PTOAS accepts (`Acc -> Vec` on Ascend910). A
        // per-pair check here would reject working kernels.
        INTERNAL_CHECK_SPAN(IsTileMoveEverPossibleInto(allowed_spaces[0]), call->span_)
            << "Internal error: InferTileMemorySpace wants a tile.move into "
            << MemorySpaceToString(allowed_spaces[0]) << " memory for argument " << i << " of "
            << call->op_->name_
            << ", but no target implements any move into it. Phase 1 should "
               "have placed the producer there directly.";
        needed_moves_.insert({var, allowed_spaces[0]});
      }
    }
  }
};

// ============================================================================
// Phase 3: Mutate - set memory_space_, insert tile.move, substitute args
// ============================================================================

class TileMemorySpaceMutator : public IRMutator {
 public:
  TileMemorySpaceMutator(const std::map<VarPtr, MemorySpace>& var_memory,
                         const std::set<MoveKey, MoveKeyLess>& needed_moves,
                         const std::map<VarPtr, MemorySpace>& operand_joins, std::set<VarPtr> params)
      : var_memory_(var_memory),
        needed_moves_(needed_moves),
        operand_joins_(operand_joins),
        params_(std::move(params)) {}

 protected:
  // When promoting to a new memory_space, refresh the layout pieces (blayout/
  // slayout/fractal) to the target's implicit view — the source's layout
  // (e.g. Vec defaults from tile.create) becomes a mismatch once the space
  // changes (Acc expects col_major/row_major). Other metadata (valid_shape,
  // stride, start_offset, pad, compact) reflects the actual data and is preserved.
  std::optional<TypePtr> ComputeRewrittenType(const VarPtr& op) const {
    auto tile_type = As<TileType>(op->GetType());
    auto mem_it = var_memory_.find(op);
    if (!tile_type || mem_it == var_memory_.end()) return std::nullopt;

    std::optional<TileView> new_view = tile_type->tile_view_;
    if (tile_type->memory_space_ != mem_it->second) {
      TileView source = tile_view_semantics::GetEffectiveTileView(*tile_type);
      TileView target_layout = tile_view_semantics::GetImplicitTileView(tile_type->shape_, mem_it->second);
      // Vec FP4 layouts identify the carrier packing axis. Preserve an
      // explicit ND/DN producer view when resolving the memory space.
      if (!tile_type->dtype_.IsPackedFp4() || mem_it->second != MemorySpace::Vec) {
        source.blayout = target_layout.blayout;
      }
      source.slayout = target_layout.slayout;
      source.fractal = target_layout.fractal;
      new_view = std::move(source);
    }
    return std::make_shared<TileType>(tile_type->shape_, tile_type->dtype_, tile_type->memref_,
                                      std::move(new_view), mem_it->second);
  }

  ExprPtr VisitExpr_(const VarPtr& op) override {
    auto it = var_cache_.find(op);
    if (it != var_cache_.end()) {
      return it->second;
    }

    // A parameter's type is fixed by the signature -- an AIC/AIV tile param
    // arrives already placed and Phase 1 only seeds from it. Re-minting it here
    // would hand the body a fresh Var while `params_` kept the original, so the
    // body would reference a var nothing defines. Locals are all reachable
    // through the body, so only params need this.
    if (params_.count(op) > 0) {
      var_cache_[op] = op;
      return op;
    }

    if (auto new_type = ComputeRewrittenType(op)) {
      auto new_var = std::make_shared<Var>(op->name_hint_, *new_type, op->span_);
      var_cache_[op] = new_var;
      return new_var;
    }

    var_cache_[op] = op;
    return op;
  }

  // IterArg dispatches through its own visitor (per kind_traits — As<Var> does
  // not match IterArg). Without this override the base IRMutator preserves the
  // IterArg's old type, leaving iter_arg.type.memory_space stale while
  // init_value and yield are promoted — breaking AssignStmt symmetry and
  // print/parse round-trip.
  ExprPtr VisitExpr_(const IterArgPtr& op) override {
    auto it = var_cache_.find(op);
    if (it != var_cache_.end()) {
      return it->second;
    }

    auto new_init_value = VisitExpr(op->initValue_);
    auto new_type =
        InheritTileLayout(ComputeRewrittenType(op).value_or(op->GetType()), new_init_value->GetType());

    bool type_changed = new_type.get() != op->GetType().get();
    bool init_changed = new_init_value.get() != op->initValue_.get();
    if (!type_changed && !init_changed) {
      var_cache_[op] = op;
      return op;
    }

    auto new_iter_arg = std::make_shared<const IterArg>(op->name_hint_, std::move(new_type),
                                                        std::move(new_init_value), op->span_);
    var_cache_[op] = new_iter_arg;
    return new_iter_arg;
  }

  StmtPtr VisitStmt_(const SimtLaunchStmtPtr& op) override {
    auto result = As<SimtLaunchStmt>(IRMutator::VisitStmt_(op));
    // Launch definitions inherit their rewritten operand's placement. The
    // base mutator records that in var_remap_, while this pass consults its
    // own cache; both must name the same definition for later consumers.
    for (size_t i = 0; i < op->results_.size(); ++i) {
      var_cache_[op->results_[i]] = result->results_[i];
    }
    return result;
  }

  using CallArgReplacements = std::unordered_map<const Expr*, std::vector<VarPtr>>;

  std::pair<std::vector<std::pair<std::string, std::any>>, bool> RemapCallAttrs(
      const CallPtr& op, const CallArgReplacements& arg_replacements) {
    std::vector<std::pair<std::string, std::any>> new_attrs;
    bool changed = false;
    new_attrs.reserve(op->attrs_.size());

    auto remap_var = [&](const VarPtr& var) -> VarPtr {
      if (!var) return var;
      auto remapped = AsVarLike(IRMutator::VisitExpr(var));
      return remapped ? remapped : var;
    };

    for (const auto& [key, value] : op->attrs_) {
      if (key == kAttrDumpVars) {
        if (const auto* vars = std::any_cast<std::vector<VarPtr>>(&value)) {
          std::vector<VarPtr> remapped_vars;
          bool attr_changed = false;
          remapped_vars.reserve(vars->size());
          for (const auto& var : *vars) {
            if (var) {
              auto replacements = arg_replacements.find(var.get());
              if (replacements != arg_replacements.end() &&
                  (replacements->second.size() != 1 || replacements->second.front().get() != var.get())) {
                remapped_vars.insert(remapped_vars.end(), replacements->second.begin(),
                                     replacements->second.end());
                attr_changed = true;
                continue;
              }
            }
            auto remapped = remap_var(var);
            attr_changed = attr_changed || remapped.get() != var.get();
            remapped_vars.push_back(std::move(remapped));
          }
          if (attr_changed) {
            changed = true;
            new_attrs.emplace_back(key, std::any(std::move(remapped_vars)));
            continue;
          }
        }
      }
      // Attributes contain live IR references regardless of their name. Keep
      // dump_vars' operand-move expansion above, then remap every supported
      // expression-valued attribute using the same rules as IRMutator.
      auto remapped = MapAttrExprs(value, [&](const ExprPtr& expr) { return IRMutator::VisitExpr(expr); });
      if (remapped) {
        changed = true;
        new_attrs.emplace_back(key, std::move(*remapped));
        continue;
      }
      new_attrs.emplace_back(key, value);
    }
    return {std::move(new_attrs), changed};
  }

  ExprPtr VisitExpr_(const CallPtr& op) override {
    const auto* constraints = GetInputConstraints(op->op_->name_);

    std::vector<ExprPtr> new_args;
    CallArgReplacements arg_replacements;
    bool changed = false;
    new_args.reserve(op->args_.size());

    for (size_t i = 0; i < op->args_.size(); ++i) {
      bool substituted = false;
      if (constraints && i < constraints->size() && !(*constraints)[i].empty()) {
        // AsVarLike so the substitution keys match the ones Phase 2 recorded and
        // InsertMovesForConsumer created, IterArg operands included.
        if (auto var = AsVarLike(op->args_[i])) {
          MoveKey key = {var, (*constraints)[i][0]};
          auto move_it = created_moves_.find(key);
          if (move_it != created_moves_.end()) {
            new_args.push_back(move_it->second);
            changed = true;
            substituted = true;
          }
        }
      }
      if (!substituted) {
        auto new_arg = IRMutator::VisitExpr(op->args_[i]);
        new_args.push_back(new_arg);
        if (new_arg.get() != op->args_[i].get()) changed = true;
      }
      auto old_var = AsVarLike(op->args_[i]);
      auto new_var = AsVarLike(new_args.back());
      if (old_var && new_var) {
        auto& replacements = arg_replacements[old_var.get()];
        if (std::none_of(replacements.begin(), replacements.end(),
                         [&](const VarPtr& replacement) { return replacement.get() == new_var.get(); })) {
          replacements.push_back(std::move(new_var));
        }
      }
    }

    auto [new_attrs, attrs_changed] = RemapCallAttrs(op, arg_replacements);
    if (!changed && !attrs_changed) return op;
    // GlobalVar calls and unregistered ops bypass OpRegistry — reconstruct directly.
    auto& registry = OpRegistry::GetInstance();
    if (As<GlobalVar>(op->op_) || !registry.IsRegistered(op->op_->name_)) {
      return std::make_shared<Call>(op->op_, std::move(new_args), op->kwargs_, std::move(new_attrs),
                                    op->GetType(), op->span_);
    }
    auto deduced = registry.Create(op->op_->name_, new_args, op->kwargs_, op->span_);
    return std::make_shared<Call>(deduced->op_, deduced->args_, deduced->kwargs_, std::move(new_attrs),
                                  deduced->GetType(), deduced->span_);
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    auto new_var_expr = IRMutator::VisitExpr(op->var_);
    auto new_value = IRMutator::VisitExpr(op->value_);
    auto new_var = As<Var>(new_var_expr);
    if (!new_var) {
      if (new_var_expr.get() == op->var_.get() && new_value.get() == op->value_.get()) return op;
      return std::make_shared<AssignStmt>(As<Var>(new_var_expr), new_value, op->span_);
    }

    // Rewrite retargetable producers' target_memory kwarg so it matches the
    // resolved memory space. Covers tile.create / tile.load / any op registered
    // with HasRetargetableMemoryKwarg(): if Phase 1 resolved the output to a
    // different space than the kwarg says (or the kwarg is absent because the
    // converter let the pass decide), we rewrite the call so codegen reads a
    // consistent value and the result type gets a fresh implicit TileView.
    if (auto call = As<Call>(new_value); call) {
      auto& registry = OpRegistry::GetInstance();
      const std::string& call_op_name = call->op_->name_;
      if (registry.IsRegistered(call_op_name) &&
          registry.GetEntry(call_op_name).HasRetargetableMemoryKwarg()) {
        auto mem_it = var_memory_.find(op->var_);
        auto old_call_type = As<TileType>(call->GetType());
        if (mem_it != var_memory_.end() && old_call_type) {
          MemorySpace promoted = mem_it->second;
          std::optional<MemorySpace> kwarg_target;
          for (const auto& [key, value] : call->kwargs_) {
            if (key == "target_memory") {
              kwarg_target = AnyCast<MemorySpace>(value, "target_memory");
              break;
            }
          }
          if (!kwarg_target.has_value() || *kwarg_target != promoted) {
            std::vector<std::pair<std::string, std::any>> new_kwargs;
            new_kwargs.reserve(call->kwargs_.size() + 1);
            bool saw_target_memory = false;
            for (const auto& [key, value] : call->kwargs_) {
              if (key == "target_memory") {
                saw_target_memory = true;
                new_kwargs.emplace_back(key, std::any(promoted));
              } else {
                new_kwargs.emplace_back(key, value);
              }
            }
            if (!saw_target_memory) {
              new_kwargs.emplace_back("target_memory", std::any(promoted));
            }
            // Refresh the layout for the new space, keeping every field that
            // describes the *data* (valid_shape, stride, start_offset, pad,
            // compact). Rebuilding the view from scratch would drop a dynamic
            // valid extent silently and leave the tile looking fully valid.
            TileView promoted_view = tile_view_semantics::GetEffectiveTileView(*old_call_type);

            // Where the layout comes from matters. The space->layout table is not
            // the whole story: a single-row 2-D Mat operand is the ND row-vector
            // form (row_major / none_box), not canonical NZ, and which shape entry
            // is the row dim depends on the source layout. Only the op's own
            // deducer knows that, so ask it -- and then take just the layout.
            //
            // It can only be asked when the deduction still describes this call.
            // After FlattenTileNdTo2D a `tile.load` keeps its ND region arguments
            // while its result has been rewritten to 2D, so re-deducing would
            // report the pre-flattening ND shape. Detect that by comparing shapes
            // and fall back to the table, which at least sees the real 2-D shape.
            auto probe = registry.Create(call_op_name, call->args_, new_kwargs, call->span_);
            auto probe_type = As<TileType>(probe->GetType());
            const bool probe_describes_this_call =
                probe_type &&
                tile_view_semantics::ShapeExprListsEquivalent(probe_type->shape_, old_call_type->shape_);
            // Packed FP4 changes carrier geometry when Mat promotion changes
            // its packing axis. That shape difference is intentional, not an
            // ND-to-2D flattening mismatch. Re-deduce the original load first
            // to establish that its region arguments still describe this tile.
            bool packed_load_geometry_changed = false;
            if (!probe_describes_this_call && probe_type && IsOp(call, "tile.load") &&
                old_call_type->dtype_.IsPackedFp4()) {
              auto original_probe = registry.Create(call_op_name, call->args_, call->kwargs_, call->span_);
              auto original_type = As<TileType>(original_probe->GetType());
              packed_load_geometry_changed =
                  original_type &&
                  tile_view_semantics::ShapeExprListsEquivalent(original_type->shape_, old_call_type->shape_);
            }
            auto promoted_shape = old_call_type->shape_;
            if (packed_load_geometry_changed) {
              promoted_shape = probe_type->shape_;
              promoted_view = tile_view_semantics::GetEffectiveTileView(*probe_type);
            } else if (probe_describes_this_call) {
              TileView probe_view = tile_view_semantics::GetEffectiveTileView(*probe_type);
              promoted_view.blayout = probe_view.blayout;
              promoted_view.slayout = probe_view.slayout;
              promoted_view.fractal = probe_view.fractal;
            } else {
              tile_view_semantics::SetTileLayout(
                  promoted_view, tile_view_semantics::GetImplicitTileLayout(old_call_type->shape_, promoted));
            }

            auto promoted_type = std::make_shared<TileType>(promoted_shape, old_call_type->dtype_,
                                                            old_call_type->memref_, promoted_view, promoted);
            new_value = std::make_shared<Call>(call->op_, call->args_, std::move(new_kwargs), call->attrs_,
                                               std::move(promoted_type), call->span_);
          }
        }
      }
    }

    // Sync LHS Var type with the rewritten RHS type, including Var/IterArg aliases.
    // When VisitExpr_(CallPtr) rebuilds the Call via OpRegistry after substituting moved arguments, the
    // deduced result type may differ from the LHS Var's original type (e.g. tile_view changes because the
    // inputs now have different layouts).  Without this sync, the Var annotation and the Call result type
    // disagree, which breaks roundtrip equality.
    auto new_call = As<Call>(new_value);
    auto old_tile_type = As<TileType>(new_var->GetType());
    if ((new_call || AsVarLike(new_value)) && old_tile_type) {
      auto new_tile_type = As<TileType>(new_value->GetType());
      if (new_tile_type && new_tile_type.get() != old_tile_type.get()) {
        // Preserve the resolved space and this definition's declared storage.
        // Re-deduction can inherit the input's MemRef (gather_row); letting it
        // override an explicit result constraint would hide a conflicting
        // binding before InitMemRef can compare the actual addresses.
        auto synced_memref = GetTypeMemRef(
            WithCarriedMemRef(new_tile_type, old_tile_type, /*preserve_declared_binding=*/true));
        auto synced_type =
            std::make_shared<TileType>(new_tile_type->shape_, new_tile_type->dtype_, synced_memref,
                                       new_tile_type->tile_view_, old_tile_type->memory_space_);
        // When the producing Call's result type still lacks the resolved memory
        // space, rebuild it so the RHS Call and the LHS Var agree. Retargetable
        // producers (tile.load / tile.create) are already promoted above via
        // their target_memory kwarg; this covers tile producers with no such
        // kwarg (e.g. pld.tile.remote_load), whose deduced TileType keeps
        // memory_space unset. Without it the Var carries the inferred space but
        // the Call does not, so a print->parse roundtrip — which re-derives the
        // Call type from the LHS annotation — sees a memory_space presence
        // mismatch on body[*].value.type.
        // Keep the constraint on the Call as well, so later re-inference does
        // not mistake the operand's binding for the result's declaration.
        if (new_call && (new_tile_type->memory_space_ != old_tile_type->memory_space_ ||
                         new_tile_type->memref_ != synced_memref)) {
          new_value = std::make_shared<Call>(new_call->op_, new_call->args_, new_call->kwargs_,
                                             new_call->attrs_, synced_type, new_call->span_);
        }
        auto synced_var = std::make_shared<Var>(new_var->name_hint_, synced_type, new_var->span_);
        var_cache_[op->var_] = synced_var;
        new_var = synced_var;
      }
    }

    if (new_var.get() == op->var_.get() && new_value.get() == op->value_.get()) return op;
    return std::make_shared<AssignStmt>(new_var, new_value, op->span_);
  }

  StmtPtr VisitStmt_(const SeqStmtsPtr& op) override {
    bool changed = false;
    auto new_stmts = VisitAndInsertMoves(op->stmts_, changed);
    if (!changed) return op;
    return SeqStmts::Flatten(std::move(new_stmts), op->span_);
  }

  StmtPtr VisitStmt_(const IfStmtPtr& op) override {
    auto rewritten = As<IfStmt>(IRMutator::VisitStmt_(op));
    if (operand_joins_.empty() || !rewritten->HasElse() || rewritten->return_vars_.empty()) return rewritten;
    auto then_values = rewritten->then_body_->yield_values_;
    auto else_values = rewritten->else_body_->yield_values_;
    auto vars = rewritten->return_vars_;
    std::vector<StmtPtr> then_moves, else_moves;
    for (size_t i = 0; i < vars.size(); ++i) {
      auto placement = operand_joins_.find(op->return_vars_[i]);
      if (placement == operand_joins_.end()) continue;
      auto lhs = As<TileType>(then_values[i]->GetType());
      auto rhs = As<TileType>(else_values[i]->GetType());
      const auto target = placement->second;

      const bool different_pad = tile_view_semantics::GetEffectiveTileView(*lhs).pad !=
                                 tile_view_semantics::GetEffectiveTileView(*rhs).pad;
      then_values[i] =
          PlaceYield(then_values[i], target, different_pad, then_moves, rewritten->then_body_->yield_span_);
      else_values[i] =
          PlaceYield(else_values[i], target, different_pad, else_moves, rewritten->else_body_->yield_span_);
      lhs = As<TileType>(then_values[i]->GetType());
      rhs = As<TileType>(else_values[i]->GetType());
      CHECK_SPAN(lhs->dtype_ == rhs->dtype_ &&
                     tile_view_semantics::ShapeExprListsEquivalent(lhs->shape_, rhs->shape_) &&
                     tile_view_semantics::GetEffectiveTileView(*lhs) ==
                         tile_view_semantics::GetEffectiveTileView(*rhs),
                 op->span_)
          << "IfStmt matrix operand " << vars[i]->name_hint_
          << " requires matching physical shape, valid region and layout on both branches";
      auto type = std::make_shared<TileType>(
          lhs->shape_, lhs->dtype_, As<TileType>(vars[i]->GetType())->memref_, lhs->tile_view_, target);
      vars[i] = std::make_shared<Var>(vars[i]->name_hint_, std::move(type), vars[i]->span_);
      var_cache_[op->return_vars_[i]] = vars[i];
    }
    if (vars == rewritten->return_vars_) return rewritten;
    auto result = MutableCopy(rewritten);
    result->then_body_ = transform_utils::AppendInTrailingScope(
        rewritten->then_body_->WithYieldValues(std::move(then_values)), then_moves);
    result->else_body_ = transform_utils::AppendInTrailingScope(
        rewritten->else_body_->WithYieldValues(std::move(else_values)), else_moves);
    result->return_vars_ = std::move(vars);
    return result;
  }

 private:
  static ExprPtr PlaceYield(ExprPtr value, MemorySpace target, bool different_pad,
                            std::vector<StmtPtr>& stmts, const Span& span) {
    auto tile = As<TileType>(value->GetType());
    auto view = tile_view_semantics::GetEffectiveTileView(*tile);
    auto& registry = OpRegistry::GetInstance();
    auto producer = AsVarLike(value);
    const std::string name = producer ? producer->name_hint_ : "yielded_tile";
    if (different_pad && view.pad != PadValue::null) {
      // Only the valid rectangle is shared by the two alternatives. Drop the
      // branch-private padding guarantee with a full-window view.
      auto window = registry.Create("tile.slice",
                                    {value, tile_conversion_utils::MakeShapeTuple(tile->shape_, span),
                                     tile_conversion_utils::MakeZeroOffsets(tile->shape_.size(), span),
                                     tile_conversion_utils::MakeShapeTuple(view.valid_shape, span)},
                                    {{"pad_value", PadValue::null}}, span);
      auto deduced = As<TileType>(window->GetType());
      auto type = std::make_shared<TileType>(deduced->shape_, deduced->dtype_, std::nullopt,
                                             deduced->tile_view_, tile->memory_space_);
      auto placed =
          std::make_shared<Call>(window->op_, window->args_, window->kwargs_, window->attrs_, type, span);
      auto var = std::make_shared<Var>(auto_name::AddQualifier(name, "window"), type, span);
      stmts.push_back(std::make_shared<AssignStmt>(var, placed, span));
      value = std::move(var);
    }
    if (tile->memory_space_ == target) return value;
    auto move = registry.Create("tile.move", {value}, {{"target_memory", target}}, span);
    auto var = std::make_shared<Var>(auto_name::AddQualifier(name, MemorySpaceToString(target)),
                                     move->GetType(), span);
    stmts.push_back(std::make_shared<AssignStmt>(var, move, span));
    return var;
  }

  // A carry has its own data metadata (in particular valid_shape expressions),
  // but must use the physical layout of its rewritten initializer. Do not reset
  // it to the space's default: explicitly boxed Vec tiles are legal too.
  static TypePtr InheritTileLayout(const TypePtr& type, const TypePtr& source_type) {
    auto tile = As<TileType>(type);
    auto source = As<TileType>(source_type);
    if (!tile || !source || tile->memory_space_ != source->memory_space_) return type;

    auto view = tile_view_semantics::GetEffectiveTileView(*tile);
    auto source_view = tile_view_semantics::GetEffectiveTileView(*source);
    if (view.blayout == source_view.blayout && view.slayout == source_view.slayout &&
        view.fractal == source_view.fractal) {
      return type;
    }
    view.blayout = source_view.blayout;
    view.slayout = source_view.slayout;
    view.fractal = source_view.fractal;
    return std::make_shared<TileType>(tile->shape_, tile->dtype_, tile->memref_, std::move(view),
                                      tile->memory_space_);
  }

  StmtPtr VisitLoopStmt_(const LoopStmtPtr& op) override {
    auto rewritten = IRMutator::VisitLoopStmt_(op);
    auto loop = rewritten && rewritten->GetKind() == op->GetKind() ? As<LoopStmt>(rewritten) : nullptr;
    INTERNAL_CHECK_SPAN(loop, op->span_) << "Loop rewrite changed the statement kind";
    INTERNAL_CHECK_SPAN(loop->return_vars_.size() <= loop->iter_args_.size(), op->span_)
        << "Loop has more results than iter_args";
    auto return_vars = loop->return_vars_;
    bool changed = false;
    // Use the carry, not just the final yield: a zero-trip loop returns its init.
    // The base visitor has already rewritten each carry before visiting the body.
    for (size_t i = 0; i < return_vars.size(); ++i) {
      const auto& var = return_vars[i];
      auto type = InheritTileLayout(var->GetType(), loop->iter_args_[i]->GetType());
      if (type.get() == var->GetType().get()) continue;
      auto new_var = std::make_shared<Var>(var->name_hint_, std::move(type), var->span_);
      var_cache_[op->return_vars_[i]] = new_var;
      return_vars[i] = std::move(new_var);
      changed = true;
    }
    return changed ? loop->WithLoopState(loop->iter_args_, loop->body_, std::move(return_vars)) : rewritten;
  }

  const std::map<VarPtr, MemorySpace>& var_memory_;
  const std::set<MoveKey, MoveKeyLess>& needed_moves_;
  const std::map<VarPtr, MemorySpace>& operand_joins_;
  std::set<VarPtr> params_;
  std::map<VarPtr, ExprPtr> var_cache_;
  std::map<MoveKey, ExprPtr, MoveKeyLess> created_moves_;
  // One entry per active SeqStmts scope holding the keys inserted into
  // created_moves_ within that scope. Popping a scope erases only those keys,
  // avoiding a full-map copy on every SeqStmts visit (O(N^2) on nested IR).
  std::vector<std::vector<MoveKey>> scope_inserted_stack_;

  std::vector<StmtPtr> VisitAndInsertMoves(const std::vector<StmtPtr>& stmts, bool& changed) {
    // Scope created_moves_ to this SeqStmts so moves emitted in one branch
    // of an IfStmt (or other sibling scope) are not treated as available in
    // later sibling blocks. Otherwise the cache would skip re-emitting a
    // required tile.move in the else branch while the target var is defined
    // only in the then branch, leaving a dangling SSA reference.
    scope_inserted_stack_.emplace_back();
    std::vector<StmtPtr> new_stmts;
    for (const auto& stmt : stmts) {
      InsertMovesForConsumer(new_stmts, stmt, changed);
      auto new_stmt = IRMutator::VisitStmt(stmt);
      if (new_stmt.get() != stmt.get()) changed = true;
      new_stmts.push_back(new_stmt);
    }
    for (const auto& key : scope_inserted_stack_.back()) {
      created_moves_.erase(key);
    }
    scope_inserted_stack_.pop_back();
    return new_stmts;
  }

  void InsertMovesForConsumer(std::vector<StmtPtr>& stmts, const StmtPtr& stmt, bool& changed) {
    CallPtr call;
    Span span = stmt ? stmt->span_ : Span::unknown();
    if (auto assign = As<AssignStmt>(stmt)) {
      call = As<Call>(assign->value_);
    } else if (auto eval = As<EvalStmt>(stmt)) {
      call = As<Call>(eval->expr_);
    }
    if (!call) return;

    const auto* constraints = GetInputConstraints(call->op_->name_);
    if (!constraints) return;

    // Look up backend layout spec so tile.move carries the correct layout for the consumer.
    // This avoids a later ResolveBackendOpLayouts repair pass needing to insert tile.reshape.
    const backend::BackendTileLayoutSpec* layout_spec = nullptr;
    if (backend::BackendConfig::IsConfigured() && !IsDensePackedFp4DnCast(call)) {
      layout_spec = backend::GetBackend()->GetTileLayoutSpec(call->op_->name_);
    }

    for (size_t i = 0; i < constraints->size() && i < call->args_.size(); ++i) {
      if ((*constraints)[i].empty()) continue;
      // AsVarLike: must match the key Phase 2 recorded for an IterArg operand,
      // otherwise the needed move is never emitted.
      auto var = AsVarLike(call->args_[i]);
      if (!var) continue;

      MoveKey key = {var, (*constraints)[i][0]};
      if (needed_moves_.count(key) == 0 || created_moves_.count(key) > 0) {
        continue;
      }

      // Get required layout for this input from backend spec.
      // blayout comes from the spec; slayout is set to none_box only for Vec targets
      // because Vec/scalar-processing spaces use ND format (no scatter layout).
      // For other memory spaces (Mat, Left, Right), the scatter layout is preserved.
      std::optional<TileLayout> required_blayout;
      std::optional<TileLayout> required_slayout;
      if (layout_spec && i < layout_spec->input_layouts.size() && layout_spec->input_layouts[i].has_value()) {
        required_blayout = layout_spec->input_layouts[i];
        if (key.second == MemorySpace::Vec) {
          required_slayout = TileLayout::none_box;
        }
      }

      // ISA constraint on the Acc→Vec data path: the destination tile is ND
      // (row_major, none_box). The hardware cube→vec pipe (tpush_to_aiv /
      // tpop_from_aic) un-fractalizes the data during transfer, so the tile
      // arriving in Vec is physically ND regardless of the source's NZ form
      // in Acc. Label the move's dst accordingly so downstream consumers see
      // the correct layout without a redundant repair tmov.
      auto producer_mem_it = var_memory_.find(var);
      if (producer_mem_it != var_memory_.end() && producer_mem_it->second == MemorySpace::Acc &&
          key.second == MemorySpace::Vec) {
        required_blayout = TileLayout::row_major;
        required_slayout = TileLayout::none_box;
      }

      const bool needs_mx_scale_staging =
          producer_mem_it != var_memory_.end() && producer_mem_it->second == MemorySpace::Vec &&
          (key.second == MemorySpace::LeftScale || key.second == MemorySpace::RightScale);
      if (needs_mx_scale_staging) {
        InsertScaleMxMoveStmt(stmts, var, key.second, span, required_blayout, required_slayout);
      } else {
        InsertMoveStmt(stmts, var, key.second, span, required_blayout, required_slayout);
      }
      changed = true;
    }
  }

  void InsertScaleMxMoveStmt(std::vector<StmtPtr>& stmts, const VarPtr& original_var,
                             MemorySpace scale_target, const Span& span,
                             std::optional<TileLayout> required_blayout = std::nullopt,
                             std::optional<TileLayout> required_slayout = std::nullopt) {
    auto producer_type = As<TileType>(original_var->GetType());
    INTERNAL_CHECK_SPAN(producer_type, span)
        << "Internal error: MX scale staging requires a TileType producer";

    MoveKey mat_key = {original_var, MemorySpace::Mat};
    auto mat_it = created_moves_.find(mat_key);
    if (mat_it == created_moves_.end()) {
      const TileView scale_view =
          tile_view_semantics::GetImplicitTileView(producer_type->shape_, scale_target);
      InsertMoveStmt(stmts, original_var, MemorySpace::Mat, span, scale_view.blayout, scale_view.slayout);
      mat_it = created_moves_.find(mat_key);
    }
    INTERNAL_CHECK_SPAN(mat_it != created_moves_.end(), span)
        << "Internal error: failed to create the Mat staging move for an MX scale";
    auto staged = AsVarLike(mat_it->second);
    INTERNAL_CHECK_SPAN(staged, span) << "Internal error: the Mat-staged MX scale is not a Var expression";

    MoveKey staged_scale_key = {staged, scale_target};
    auto scale_it = created_moves_.find(staged_scale_key);
    if (scale_it == created_moves_.end()) {
      InsertMoveStmt(stmts, staged, scale_target, span, required_blayout, required_slayout);
      scale_it = created_moves_.find(staged_scale_key);
    }
    INTERNAL_CHECK_SPAN(scale_it != created_moves_.end(), span)
        << "Internal error: failed to create the final MX scale move";

    MoveKey original_scale_key = {original_var, scale_target};
    created_moves_[original_scale_key] = scale_it->second;
    if (!scope_inserted_stack_.empty()) {
      scope_inserted_stack_.back().push_back(original_scale_key);
    }
  }

  void InsertMoveStmt(std::vector<StmtPtr>& stmts, const VarPtr& original_var, MemorySpace target,
                      const Span& span, std::optional<TileLayout> required_blayout = std::nullopt,
                      std::optional<TileLayout> required_slayout = std::nullopt) {
    auto mutated_producer = IRMutator::VisitExpr(original_var);
    // AsVarLike: an IterArg producer stays an IterArg through the mutator, and
    // As<Var> would trip the check below on a perfectly valid loop carry.
    auto mutated_producer_var = AsVarLike(mutated_producer);
    INTERNAL_CHECK_SPAN(mutated_producer_var, span)
        << "Internal error: inferred tile-memory producer is not a Var expression";

    // Create tile.move call via OpRegistry
    auto& op_reg = OpRegistry::GetInstance();
    std::vector<std::pair<std::string, std::any>> kwargs = {{"target_memory", std::any(target)}};
    if (required_blayout.has_value()) {
      kwargs.emplace_back("blayout", std::any(*required_blayout));
    }
    if (required_slayout.has_value()) {
      kwargs.emplace_back("slayout", std::any(*required_slayout));
    }
    auto move_call = op_reg.Create("tile.move", {mutated_producer}, kwargs, span);

    // Create moved var with memory_space_ set
    auto move_type = As<TileType>(move_call->GetType());
    INTERNAL_CHECK_SPAN(move_type, span) << "Internal error: tile.move return type is not TileType";
    auto moved_type = std::make_shared<TileType>(move_type->shape_, move_type->dtype_, move_type->memref_,
                                                 move_type->tile_view_, target);
    auto moved_var = std::make_shared<Var>(
        mutated_producer_var->name_hint_ + "_" + MemorySpaceToString(target), std::move(moved_type), span);

    // Register for substitution and in var_cache_ so VisitExpr_(VarPtr) returns it as-is.
    // Record the key in the current scope so it is erased when the SeqStmts exits.
    MoveKey key = {original_var, target};
    created_moves_[key] = moved_var;
    if (!scope_inserted_stack_.empty()) {
      scope_inserted_stack_.back().push_back(key);
    }
    var_cache_[moved_var] = moved_var;

    stmts.push_back(std::make_shared<AssignStmt>(moved_var, move_call, span));
  }
};

// ============================================================================
// Transform: combine analysis, move collection, and mutation
// ============================================================================

FunctionPtr TransformInferTileMemorySpace(const FunctionPtr& func, const ProgramPtr& program) {
  // Phase 0: Collect backward demand from op input_constraints; propagate
  // through OutputMemoryInheritsInput() ops so demand reaches retargetable
  // producers (tile.load/tile.create) even through view chains (slice/fillpad).
  DemandCollector demand_collector;
  demand_collector.VisitStmt(func->body_);
  demand_collector.PropagateThroughInheritInputOps();
  demand_collector.PropagateThroughPhiYields();

  // Phase 1: Analyze — infer memory space for each tile variable, using Phase-0
  // demand as fallback for retargetable producers whose target_memory is absent.
  TileMemorySpaceAnalyzer analyzer(func->params_, demand_collector, func->func_type_, program);
  analyzer.VisitStmt(func->body_);

  const auto& var_memory = analyzer.GetVarMemory();
  if (var_memory.empty()) {
    return func;
  }

  // Phase 2: Collect needed tile.move insertions for residual input-constraint
  // mismatches (producer and demand both resolved to different fixed spaces).
  MoveCollector collector(var_memory, func->body_);
  collector.VisitStmt(func->body_);

  // Phase 3: Mutate — set memory_space_ on types, insert moves, substitute args,
  // rewrite target_memory kwargs on retargetable producers to stay consistent.
  // MX scale-address binding (tile.tget_scale_addr) is inserted afterwards by
  // InsertMxScaleAddr, once every operand memory space is concrete.
  TileMemorySpaceMutator mutator(var_memory, collector.GetNeededMoves(), analyzer.GetOperandJoins(),
                                 std::set<VarPtr>(func->params_.begin(), func->params_.end()));
  auto new_body = mutator.VisitStmt(func->body_);

  auto inferred_func = MutableCopy(func);
  inferred_func->body_ = new_body;
  return inferred_func;
}

}  // namespace

// ============================================================================
// Pass factory function
// ============================================================================

namespace pass {

Pass InferTileMemorySpace() {
  auto pass_func = [](const ProgramPtr& program) -> ProgramPtr {
    std::map<GlobalVarPtr, FunctionPtr, GlobalVarPtrLess> new_functions;
    for (const auto& [gvar, func] : program->functions_) {
      // Every InCore *variant*, not just InCore. AIC and AIV are user-writable
      // function types, not only pass-generated ones (ExpandMixedKernel creates
      // them at pass 24, well after this pass), so a hand-authored AIV kernel
      // must have its tiles placed here too. Gating on InCore alone left those
      // tiles unset, and InitMemRef then defaulted them to DDR -- yielding a
      // vector op reading a DDR operand, which no hardware does.
      if (IsInCoreType(func->func_type_) || func->func_type_ == FunctionType::VF) {
        new_functions[gvar] = TransformInferTileMemorySpace(func, program);
      } else {
        new_functions[gvar] = func;
      }
    }
    auto inferred = std::make_shared<Program>(std::move(new_functions), program->name_, program->span_);
    return loop_invariant_mat_residency::Apply(inferred);
  };
  return CreateProgramPass(pass_func, "InferTileMemorySpace", kInferTileMemorySpaceProperties);
}

}  // namespace pass

// ============================================================================
// TileMemoryInferred property verifier
// ============================================================================

namespace {

class TileMemoryInferredVerifier : public IRVisitor {
 public:
  explicit TileMemoryInferredVerifier(std::vector<Diagnostic>& diagnostics, std::string func_name)
      : diagnostics_(diagnostics), func_name_(std::move(func_name)) {}

  void VisitStmt_(const AssignStmtPtr& op) override {
    if (op && op->var_) {
      auto tile_type = As<TileType>(op->var_->GetType());
      if (tile_type && !tile_type->memory_space_.has_value()) {
        diagnostics_.emplace_back(DiagnosticSeverity::Error, "TileMemoryInferred", 0,
                                  "Device function '" + func_name_ + "': TileType variable '" +
                                      op->var_->name_hint_ + "' has no memory_space set",
                                  op->var_->span_);
      }
    }

    // Verify input memory space constraints
    if (auto call = As<Call>(op->value_)) {
      VerifyInputConstraints(call);
    }

    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const EvalStmtPtr& op) override {
    if (auto call = As<Call>(op->expr_)) {
      VerifyInputConstraints(call);
    }
    IRVisitor::VisitStmt_(op);
  }

 private:
  std::vector<Diagnostic>& diagnostics_;
  std::string func_name_;

  void VerifyInputConstraints(const CallPtr& call) {
    const auto* constraints = GetInputConstraints(call->op_->name_);
    if (!constraints) return;

    for (size_t i = 0; i < constraints->size() && i < call->args_.size(); ++i) {
      const auto& allowed_spaces = (*constraints)[i];
      if (allowed_spaces.empty()) continue;

      // AsVarLike for the same reason the pass itself uses it: verifying a
      // narrower set of operands than the pass places is how a violated
      // constraint on a loop-carried operand stayed invisible.
      auto var = AsVarLike(call->args_[i]);
      if (!var) continue;
      auto tile_type = As<TileType>(var->GetType());
      if (!tile_type || !tile_type->memory_space_.has_value()) continue;

      MemorySpace actual = *tile_type->memory_space_;
      bool allowed = std::find(allowed_spaces.begin(), allowed_spaces.end(), actual) != allowed_spaces.end();
      if (!allowed) {
        std::string allowed_str;
        for (size_t j = 0; j < allowed_spaces.size(); ++j) {
          if (j > 0) allowed_str += "/";
          allowed_str += MemorySpaceToString(allowed_spaces[j]);
        }
        diagnostics_.emplace_back(DiagnosticSeverity::Error, "TileMemoryInferred", 0,
                                  "Device function '" + func_name_ + "': Op '" + call->op_->name_ +
                                      "' input " + std::to_string(i) + " ('" + var->name_hint_ +
                                      "') requires " + allowed_str + " but is in " +
                                      MemorySpaceToString(actual),
                                  var->span_);
      }
    }
  }
};

}  // namespace

class TileMemoryInferredPropertyVerifierImpl : public PropertyVerifier {
 public:
  [[nodiscard]] std::string GetName() const override { return "TileMemoryInferred"; }

  void Verify(const ProgramPtr& program, std::vector<Diagnostic>& diagnostics) override {
    if (!program) return;
    for (const auto& [gv, func] : program->functions_) {
      if (!func || !func->body_) continue;
      // Must mirror the pass's own gate above: verifying a narrower set than
      // the pass transforms is how the AIC/AIV miss stayed invisible.
      if (!IsInCoreType(func->func_type_) && func->func_type_ != FunctionType::VF) continue;
      TileMemoryInferredVerifier verifier(diagnostics, func->name_);
      verifier.VisitStmt(func->body_);
    }
  }
};

PropertyVerifierPtr CreateTileMemoryInferredPropertyVerifier() {
  return std::make_shared<TileMemoryInferredPropertyVerifierImpl>();
}

}  // namespace ir
}  // namespace pypto
