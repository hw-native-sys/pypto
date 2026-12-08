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
  Bindings roots;
  std::unordered_map<const Var*, size_t> cube_reads;
  std::unordered_map<const Var*, size_t> uses;
  std::unordered_map<const Var*, VarPtr> predecessors;

 protected:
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
    if (call && tile && tile->dtype_ == DataType::FP32 && tile->shape_.size() == 2 &&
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
        }
      }
    }
    VisitExpr(op->value_);
  }

  void VisitExpr_(const CallPtr& call) override {
    if (!region_ && core_affinity::ClassifyCallAffinity(call) == core_affinity::CoreAffinity::CUBE) {
      for (const auto& arg : call->args_) {
        auto var = AsVarLike(arg);
        if (var && predecessors.count(var.get())) ++cube_reads[var.get()];
      }
    }
    IRVisitor::VisitExpr_(call);
  }

 private:
  std::unordered_set<const AssignStmt*> direct_updates_;
  const SplitAivScopeStmt* region_ = nullptr;
};

class PlaceUpdates : public IRMutator {
 public:
  PlaceUpdates(Bindings bindings, std::string kernel)
      : bindings_(std::move(bindings)), kernel_(std::move(kernel)) {}

 protected:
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

// An A5 AIV uses a local event in [0,15]. The cube addresses its second
// subblock's bank at +16. SYNCALL owns 12/13 and FFTS reserves 14/15.
class EventUsage : public IRVisitor {
 public:
  bool has_updates = false;
  bool unknown_events = false;
  std::array<bool, 12> used{};

 protected:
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
};

class LowerUpdates : public IRMutator {
 public:
  LowerUpdates(std::string kernel, int ready, int done)
      : kernel_(std::move(kernel)), ready_(ready), done_(done) {}

 protected:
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
      auto addr =
          Bind(stmts, name, OnCore(cross_core_pipe::CreateReserveBuffer(name, *size, sp), CoreSide::AIC));
      auto peer =
          Bind(stmts, name + "_import",
               OnCore(cross_core_pipe::CreateImportPeerBuffer(name, kernel_ + "_aic", sp), CoreSide::AIV));
      auto descriptor = [&](const VarPtr& address, CoreSide side) {
        return OnCore(reg.Create("tile.bind_reserved_mat", {address, shape}, {{"dtype", tile->dtype_}}, sp),
                      side);
      };
      auto local = Bind(stmts, name + "_cube", descriptor(addr, CoreSide::AIC));
      peers_[name] = Bind(stmts, name + "_vector", descriptor(peer, CoreSide::AIV));
      auto zero = std::make_shared<ConstInt>(0, DataType::INDEX, sp);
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
  std::unordered_map<std::string, VarPtr> peers_;
};

}  // namespace

bool CanPlace(const FunctionPtr& func) {
  if (!func || func->func_type_ != FunctionType::InCore || !func->HasAttr(kAttrSplitAiv) ||
      !backend::BackendConfig::IsConfigured()) {
    return false;
  }
  auto spec = PassContext::CurrentBackend()->GetExtension<backend::AscendCrossCoreSpec>();
  return spec && spec->supports_fp32_nz_vec_to_mat_insert;
}

FunctionPtr Place(const FunctionPtr& func) {
  if (!CanPlace(func)) return func;
  FindUpdates scan;
  scan.VisitStmt(func->body_);
  Bindings bindings;
  for (const auto& [consumer_input, reads] : scan.cube_reads) {
    CHECK_SPAN(scan.uses.at(consumer_input) == reads, consumer_input->span_)
        << "The result of a shared Mat update must be consumed on the cube outside the split region";
    const auto* result = consumer_input;
    const auto* root = scan.roots.at(result);
    while (result != root && !bindings.count(result)) {
      bindings.emplace(result, root);
      result = scan.predecessors.at(result).get();
      CHECK_SPAN(scan.uses[result] == 1, result->span_)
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
  EventUsage usage;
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
  result->body_ = LowerUpdates(func->name_, available_events[0], available_events[1]).VisitStmt(func->body_);
  return result;
}

}  // namespace pypto::ir::resident_mat
