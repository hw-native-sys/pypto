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

#include "src/ir/transforms/expand_mixed_kernel/resident_mat.h"

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/core_affinity_kind.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"

namespace pypto::ir::resident_mat {
namespace {

using core_affinity::CoreSide;
using Bindings = std::unordered_map<const Var*, const Var*>;

// Only a plain full ND load can become the owner's initial GM-to-L1 copy.
bool IsResidentLoad(const CallPtr& call, const TileTypePtr& tile) {
  if (!IsOp(call, "tile.load") || call->args_.size() != 4 || tile->memref_ ||
      (!call->kwargs_.empty() && (call->kwargs_.size() != 1 || !call->HasKwarg("target_memory") ||
                                  call->GetKwarg<MemorySpace>("target_memory") != MemorySpace::Mat))) {
    return false;
  }
  const auto tensor = As<TensorType>(call->args_[0]->GetType());
  const auto offset = As<MakeTuple>(call->args_[1]);
  const auto shape = As<MakeTuple>(call->args_[2]);
  const auto valid = As<MakeTuple>(call->args_[3]);
  return tensor && tensor->shape_.size() == 2 &&
         (!tensor->tensor_view_ || tensor->tensor_view_->layout == TensorLayout::ND) && offset &&
         offset->elements_.size() == 2 && shape && valid &&
         AreExprVectorsEqual(shape->elements_, tile->shape_) &&
         AreExprVectorsEqual(valid->elements_, tile->shape_) &&
         AreExprVectorsEqual(tile_view_semantics::GetEffectiveTileView(*tile).valid_shape, tile->shape_);
}

// A local load and a chain of in-place updates form one resident matrix only
// when a cube operation actually consumes the value leaving the AIV region.
class FindUpdates : public IRVisitor {
 public:
  explicit FindUpdates(const backend::AscendCrossCoreSpec& spec) : spec_(spec) {}

  Bindings roots;
  std::unordered_map<const Var*, size_t> cube_reads;
  std::unordered_map<const Var*, size_t> uses;
  std::unordered_map<const Var*, VarPtr> predecessors;
  std::unordered_map<const Var*, const Var*> loop_results;

 protected:
  void VisitStmt_(const ForStmtPtr& op) override {
    // Count actual value uses. IterArg visits ordinarily revisit their seed,
    // and the default visitor also visits result definitions as if they were uses.
    VisitExpr(op->start_);
    VisitExpr(op->stop_);
    VisitExpr(op->step_);
    for (const auto& carry : op->iter_args_) {
      VisitExpr(carry->initValue_);
      auto seed = AsVarLike(carry->initValue_);
      auto root = roots.find(seed.get());
      if (!region_ && op->kind_ == ForKind::Sequential && root != roots.end()) {
        roots.emplace(carry.get(), root->second);
        predecessors.emplace(carry.get(), seed);
      }
    }
    VisitControlFlowBody(op->body_);
    for (size_t i = 0; i < op->iter_args_.size(); ++i) {
      auto yielded = AsVarLike(op->body_->yield_values_[i]);
      auto root = roots.find(op->iter_args_[i].get());
      if (root == roots.end() || !updated_.count(yielded.get()) || roots.at(yielded.get()) != root->second) {
        continue;
      }
      const auto* result = op->return_vars_[i].get();
      roots.emplace(result, root->second);
      predecessors.emplace(result, yielded);
      updated_.insert(result);
      loop_results.emplace(yielded.get(), result);
    }
  }

  void VisitStmt_(const WhileStmtPtr& op) override {
    for (const auto& carry : op->iter_args_) VisitExpr(carry->initValue_);
    VisitExpr(op->condition_);
    VisitControlFlowBody(op->body_);
  }

  void VisitExpr_(const IterArgPtr& op) override { VisitVarLike_(op); }

  void VisitStmt_(const SplitAivScopeStmtPtr& op) override {
    const auto* previous = region_;
    region_ = op.get();
    // An AIV-local branch or loop may execute a different number of times on
    // each subblock. A two-bank handoff requires both writers at every update.
    if (op->split_ == SplitMode::None) {
      for (const auto& stmt : transform_utils::FlattenToStmts(op->body_)) {
        if (auto assign = As<AssignStmt>(stmt)) direct_updates_.insert(assign.get());
      }
    }
    IRVisitor::VisitStmt_(op);
    region_ = previous;
  }

  void VisitVarLike_(const VarPtr& var) override { ++uses[var.get()]; }

  void VisitStmt_(const AssignStmtPtr& op) override {
    auto call = As<Call>(op->value_);
    auto tile = As<TileType>(op->var_->GetType());
    if (call && tile && spec_.SupportsAIVNZMatInsert(tile->dtype_) && tile->shape_.size() == 2 &&
        !call->HasAttr(kReservation)) {
      if (!region_ && IsResidentLoad(call, tile)) {
        roots.emplace(op->var_.get(), op->var_.get());
      } else if (direct_updates_.count(op.get()) && IsOp(call, "tile.assemble") && call->args_.size() == 3 &&
                 call->kwargs_.empty()) {
        auto target = AsVarLike(call->args_[0]);
        auto source = As<TileType>(call->args_[1]->GetType());
        auto root = roots.find(target.get());
        if (root != roots.end() && source && source->dtype_ == tile->dtype_ &&
            source->GetMemorySpace() == MemorySpace::Vec) {
          roots.emplace(op->var_.get(), root->second);
          predecessors.emplace(op->var_.get(), target);
          updated_.insert(op->var_.get());
        }
      }
    }
    VisitExpr(op->value_);
  }

  void VisitExpr_(const CallPtr& call) override {
    if (!region_ && core_affinity::ClassifyCallAffinity(call) == core_affinity::CoreAffinity::CUBE) {
      for (const auto& arg : call->args_) {
        auto var = AsVarLike(arg);
        if (var && updated_.count(var.get())) ++cube_reads[var.get()];
      }
    }
    IRVisitor::VisitExpr_(call);
  }

 private:
  const backend::AscendCrossCoreSpec& spec_;
  std::unordered_set<const Var*> updated_;
  std::unordered_set<const AssignStmt*> direct_updates_;
  const SplitAivScopeStmt* region_ = nullptr;
};

class PlaceUpdates : public IRMutator {
 public:
  PlaceUpdates(Bindings bindings, std::string kernel)
      : bindings_(std::move(bindings)), kernel_(std::move(kernel)) {}

 protected:
  ExprPtr VisitVarDefinition(const VarPtr& var) override {
    auto binding = bindings_.find(var.get());
    if (binding == bindings_.end()) return IRMutator::VisitVarDefinition(var);
    auto placed_root = var_remap_.find(binding->second);
    if (placed_root == var_remap_.end()) return IRMutator::VisitVarDefinition(var);
    auto type = placed_root->second->GetType();
    if (auto carry = As<IterArg>(var)) {
      return std::make_shared<IterArg>(carry->name_hint_, type, VisitExpr(carry->initValue_), carry->span_);
    }
    auto result = std::make_shared<Var>(var->name_hint_, type, var->span_);
    var_remap_[var.get()] = result;
    return result;
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    auto it = bindings_.find(op->var_.get());
    if (it == bindings_.end()) return IRMutator::VisitStmt_(op);
    auto call = As<Call>(VisitExpr(op->value_));
    auto kwargs = call->kwargs_;
    if (it->second == op->var_.get()) {
      names_.emplace(it->second, kernel_ + "_resident_mat_" + std::to_string(names_.size()));
      kwargs = {{"target_memory", MemorySpace::Mat}};
    }
    auto result =
        MutableCopy(OpRegistry::GetInstance().Create(call->op_->name_, call->args_, kwargs, call->span_));
    result->attrs_ = call->attrs_;
    result->attrs_.emplace_back(kReservation, names_.at(it->second));
    auto var = std::make_shared<Var>(op->var_->name_hint_, result->GetType(), op->var_->span_);
    var_remap_[op->var_.get()] = var;
    return std::make_shared<AssignStmt>(var, result, op->span_, op->leading_comments_);
  }

 private:
  Bindings bindings_;
  std::string kernel_;
  std::unordered_map<const Var*, std::string> names_;
};

CallPtr OnCore(const CallPtr& call, CoreSide side) {
  auto placed = MutableCopy(call);
  placed->attrs_.emplace_back(side == CoreSide::AIV ? kVectorPeer : kCubeOwner, true);
  return placed;
}

VarPtr Bind(std::vector<StmtPtr>& stmts, const std::string& name, const CallPtr& call) {
  auto var = std::make_shared<Var>(name, call->GetType(), call->span_);
  stmts.push_back(std::make_shared<AssignStmt>(var, call, call->span_));
  return var;
}

class SharedMatUsage : public IRVisitor {
 public:
  bool has_updates = false;
  bool unknown_events = false;
  // A5 uses the second AIV's event bank at +16. SYNCALL owns local IDs
  // 12/13 and FFTS reserves 14/15, leaving 0 through 11 for this handoff.
  std::array<bool, 12> used{};
  std::unordered_set<const IterArg*> resident_carries;

 protected:
  void VisitStmt_(const AssignStmtPtr& op) override {
    auto call = As<Call>(op->value_);
    if (call && call->HasAttr(kReservation)) {
      reservations_[op->var_.get()] = call->GetAttr<std::string>(kReservation);
    }
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const ForStmtPtr& op) override {
    for (const auto& carry : op->iter_args_) {
      auto seed = reservations_.find(AsVarLike(carry->initValue_).get());
      if (seed != reservations_.end()) reservations_.emplace(carry.get(), seed->second);
    }
    IRVisitor::VisitStmt_(op);
    for (size_t i = 0; i < op->iter_args_.size(); ++i) {
      const auto* carry = op->iter_args_[i].get();
      auto seed = reservations_.find(carry);
      auto yielded = reservations_.find(AsVarLike(op->body_->yield_values_[i]).get());
      if (seed != reservations_.end() && yielded != reservations_.end() && seed->second == yielded->second) {
        resident_carries.insert(carry);
        reservations_.emplace(op->return_vars_[i].get(), seed->second);
      }
    }
  }

  void VisitExpr_(const CallPtr& op) override {
    has_updates |= IsOp(op, "tile.assemble") && op->HasAttr(kReservation);
    if (IsOp(op, "system.set_intra_block") || IsOp(op, "system.wait_intra_block") ||
        IsOp(op, "system.sync_set") || IsOp(op, "system.sync_wait")) {
      const int event = op->GetKwarg<int>("event_id", -1);
      if (event < 0) {
        unknown_events = true;
      } else if (event % 16 < static_cast<int>(used.size())) {
        used[event % 16] = true;
      }
    }
    // PTOAS assigns FIFO event intervals after this pass. This includes
    // explicit pushes/pops whose initialize_pipe is synthesized during splitting.
    const auto& registry = OpRegistry::GetInstance();
    const bool uses_fifo = op->op_ && registry.IsRegistered(op->op_->name_) &&
                           registry.GetEntry(op->op_->name_).GetCrossCoreRole().has_value();
    if (uses_fifo || IsOp(op, "tile.aiv_shard") || IsOp(op, "tile.aic_gather") ||
        core_affinity::ClassifyMoveDirection(op) != core_affinity::CVDirection::NONE) {
      unknown_events = true;
    }
    IRVisitor::VisitExpr_(op);
  }

 private:
  std::unordered_map<const Var*, std::string> reservations_;
};

class LowerUpdates : public IRMutator {
 public:
  LowerUpdates(std::string kernel, int ready, int done, const std::unordered_set<const IterArg*>& carries)
      : kernel_(std::move(kernel)), ready_(ready), done_(done), carries_(carries) {}

 protected:
  StmtPtr VisitStmt_(const ForStmtPtr& op) override {
    if (carries_.empty()) return IRMutator::VisitStmt_(op);
    std::vector<IterArgPtr> iter_args;
    std::vector<VarPtr> results;
    std::vector<ExprPtr> yields;
    for (size_t i = 0; i < op->iter_args_.size(); ++i) {
      if (!carries_.count(op->iter_args_[i].get())) {
        iter_args.push_back(op->iter_args_[i]);
        results.push_back(op->return_vars_[i]);
        yields.push_back(op->body_->yield_values_[i]);
      } else {
        // The payload lives in the outer reservation. Drop only this SSA
        // carry; both peers execute the loop and each iteration's handshake.
        auto seed = VisitExpr(op->iter_args_[i]->initValue_);
        var_remap_[op->iter_args_[i].get()] = seed;
        var_remap_[op->return_vars_[i].get()] = seed;
      }
    }
    if (iter_args.size() == op->iter_args_.size()) return IRMutator::VisitStmt_(op);
    auto loop = MutableCopy(op);
    loop->iter_args_ = std::move(iter_args);
    loop->return_vars_ = std::move(results);
    loop->body_ = op->body_->WithYieldValues(std::move(yields));
    return IRMutator::VisitStmt_(ForStmtPtr(loop));
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    auto original = As<Call>(op->value_);
    if (!original || !original->HasAttr(kReservation)) return IRMutator::VisitStmt_(op);
    const auto name = original->GetAttr<std::string>(kReservation);
    auto call = As<Call>(VisitExpr(original));
    const auto& sp = call->span_;
    auto& reg = OpRegistry::GetInstance();
    std::vector<StmtPtr> stmts;
    if (IsOp(call, "tile.load")) {
      auto tile = As<TileType>(op->var_->GetType());
      auto size = cross_core_pipe::TryGetTileSlotSizeBytes(tile);
      auto shape = std::make_shared<MakeTuple>(tile->shape_, sp);
      auto alignment = tile_view_semantics::GetBoxedTileAlignment(*tile);
      auto m = As<ConstInt>(tile->shape_[0]);
      auto n = As<ConstInt>(tile->shape_[1]);
      CHECK_SPAN(size && alignment && m && n && m->value_ > 0 && n->value_ > 0 &&
                     m->value_ % alignment->rows == 0 && n->value_ % alignment->cols == 0,
                 sp)
          << "A shared resident Mat requires a static, fully boxed NZ destination";
      auto as_ptr = [&](const CallPtr& call) {
        auto kwargs = call->kwargs_;
        kwargs.emplace_back("as_ptr", true);
        return reg.Create(call->op_->name_, {}, kwargs, sp);
      };
      auto addr = Bind(stmts, name,
                       OnCore(as_ptr(cross_core_pipe::CreateReserveBuffer(name, *size, sp)), CoreSide::AIC));
      auto peer = Bind(
          stmts, name + "_import",
          OnCore(as_ptr(cross_core_pipe::CreateImportPeerBuffer(name, kernel_ + "_aic", sp)), CoreSide::AIV));
      auto zero = std::make_shared<ConstInt>(0, DataType::INDEX, sp);
      auto descriptor = [&](const VarPtr& address, CoreSide side) {
        return OnCore(
            reg.Create("tile.bind_reserved_mat", {address, shape, zero}, {{"dtype", tile->dtype_}}, sp),
            side);
      };
      auto local = Bind(stmts, name + "_cube", descriptor(addr, CoreSide::AIC));
      peers_[name] = Bind(stmts, name + "_vector", descriptor(peer, CoreSide::AIV));
      auto origin = std::make_shared<MakeTuple>(std::vector<ExprPtr>{zero, zero}, sp);
      auto load =
          reg.Create("tile.gather_row",
                     {local, call->args_[0], origin, call->args_[1], call->args_[2], call->args_[3]}, {}, sp);
      var_remap_[op->var_.get()] = Bind(stmts, op->var_->name_hint_, load);
    } else {
      INTERNAL_CHECK_SPAN(IsOp(call, "tile.assemble") && peers_.count(name), sp)
          << "Unbound shared Mat insertion";
      // Serialize the two unpartitioned writers. Each runs its own source and
      // offset; even an overlapping window has no concurrent MTE3 writes.
      auto event = [&](const char* operation, CoreSide side, int id) {
        const bool vector = side == CoreSide::AIV;
        const auto pipe = vector ? PipeType::MTE3 : PipeType::MTE1;
        auto sync = reg.Create(operation, {},
                               {{"event_id", id},
                                {"pipe", static_cast<int>(pipe)},
                                {"core_type", std::string(vector ? "aiv" : "aic")}},
                               sp);
        stmts.push_back(std::make_shared<EvalStmt>(sync, sp));
      };
      auto cube_fence = [&]() {
        auto barrier = reg.Create("system.bar_all", {}, {{"core_type", std::string("aic")}}, sp);
        stmts.push_back(std::make_shared<EvalStmt>(barrier, sp));
      };
      // The first fence retires the owner's prior reads/initialization. The
      // later fences retire the remote acknowledgement before reusing its bank
      // or allowing an AIC consumer on another pipe to issue.
      cube_fence();
      for (const int bank : {0, 16}) {
        event("system.set_intra_block", CoreSide::AIC, ready_ + bank);
        event("system.wait_intra_block", CoreSide::AIC, done_ + bank);
        cube_fence();
      }
      auto source = call->args_[1];
      auto source_type = As<TileType>(source->GetType());
      auto view = tile_view_semantics::GetEffectiveTileView(*source_type);
      const auto& spec = PassContext::CurrentBackend()->RequireExtension<backend::AscendCrossCoreSpec>();
      if (!spec.RequiresAIVNZMatInsert(source_type->dtype_, view)) {
        CHECK_SPAN(view.blayout == TileLayout::row_major && view.slayout == TileLayout::none_box &&
                       view.compact == CompactMode::null,
                   sp)
            << "A shared Mat insert requires a row-major ND or supported NZ Vec source";
        source = Bind(stmts, "insert_nz",
                      reg.Create("tile.move", {source},
                                 {{"target_memory", MemorySpace::Vec},
                                  {"blayout", TileLayout::col_major},
                                  {"slayout", TileLayout::row_major}},
                                 sp));
      }
      event("system.wait_intra_block", CoreSide::AIV, ready_);
      Bind(stmts, "insert_result",
           OnCore(reg.Create("tile.assemble", {peers_.at(name), source, call->args_[2]}, {}, sp),
                  CoreSide::AIV));
      event("system.set_intra_block", CoreSide::AIV, done_);
      var_remap_[op->var_.get()] = call->args_[0];
    }
    return SeqStmts::Flatten(std::move(stmts), sp);
  }

 private:
  std::string kernel_;
  int ready_;
  int done_;
  const std::unordered_set<const IterArg*>& carries_;
  std::unordered_map<std::string, VarPtr> peers_;
};

}  // namespace

const backend::AscendCrossCoreSpec* GetPlacementSpec(const FunctionPtr& func) {
  if (!func || func->func_type_ != FunctionType::InCore || !func->HasAttr(kAttrSplitAiv) ||
      !backend::BackendConfig::IsConfigured()) {
    return nullptr;
  }
  return PassContext::CurrentBackend()->GetExtension<backend::AscendCrossCoreSpec>();
}

FunctionPtr Place(const FunctionPtr& func) {
  const auto* spec = GetPlacementSpec(func);
  if (!spec) return func;
  FindUpdates scan(*spec);
  scan.VisitStmt(func->body_);
  // A cube read of the body's yielded value finishes before the next
  // iteration releases its AIV writers. The loop result must itself have
  // only cube uses (or be dead) so the handle cannot escape elsewhere.
  std::unordered_set<const Var*> cube_read_yields;
  for (const auto& [yielded, result] : scan.loop_results) {
    auto reads = scan.cube_reads.find(result);
    const size_t cube_uses = reads == scan.cube_reads.end() ? 0 : reads->second;
    if (scan.cube_reads.count(yielded) && scan.uses[result] == cube_uses) cube_read_yields.insert(yielded);
  }
  Bindings bindings;
  for (const auto& [consumer_input, reads] : scan.cube_reads) {
    CHECK_SPAN(scan.uses.at(consumer_input) == reads + cube_read_yields.count(consumer_input),
               consumer_input->span_)
        << "The result of a shared Mat update must be consumed on the cube outside the split region";
    const auto* result = consumer_input;
    const auto* root = scan.roots.at(result);
    while (result != root && !bindings.count(result)) {
      bindings.emplace(result, root);
      result = scan.predecessors.at(result).get();
      const size_t cube_uses = cube_read_yields.count(result) ? scan.cube_reads.at(result) : 0;
      CHECK_SPAN(scan.uses[result] == 1 + cube_uses, result->span_)
          << "A shared Mat update needs exclusive use of the overwritten SSA value";
    }
    bindings.emplace(root, root);
  }
  if (bindings.empty()) return func;
  auto placed = MutableCopy(func);
  placed->body_ = PlaceUpdates(std::move(bindings), func->name_).VisitStmt(func->body_);
  return placed;
}

FunctionPtr Lower(const FunctionPtr& func) {
  if (!func->HasAttr(kAttrSplitAiv)) return func;
  SharedMatUsage usage;
  usage.VisitStmt(func->body_);
  if (!usage.has_updates) return func;
  CHECK_SPAN(!usage.unknown_events, func->span_)
      << "Cannot reserve resident Mat synchronization events alongside a dynamic event or cross-core pipe";
  std::vector<int> available_events;
  for (size_t i = 0; i < usage.used.size(); ++i) {
    if (!usage.used[i]) available_events.push_back(static_cast<int>(i));
  }
  CHECK_SPAN(available_events.size() >= 2, func->span_)
      << "A resident Mat update requires two free intra-block events";
  auto result = MutableCopy(func);
  result->body_ = LowerUpdates(func->name_, available_events[0], available_events[1], usage.resident_carries)
                      .VisitStmt(func->body_);
  return result;
}

}  // namespace pypto::ir::resident_mat
