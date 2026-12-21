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
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_local_software_pipeline_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/per_kernel_memory_planner.h"
#include "pypto/ir/transforms/utils/pipeline_loop_utils.h"
#include "pypto/ir/transforms/utils/software_pipeline.h"
#include "pypto/ir/transforms/utils/tile_buf_signature.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {

namespace {

/// ptoas' slot-count bounds for a `!pto.multi_tile_buf`, mirrored from
/// `include/pypto/codegen/pto/pto_type_utils.h` (`kMinMultiTileBufSlots` /
/// `kMaxMultiTileBufSlots`). Duplicated rather than included because `ir/` must
/// not depend on `codegen/`; a region outside these bounds is a hard codegen
/// error, so this pass must never synthesize one.
constexpr int64_t kMinSlots = 2;
constexpr int64_t kMaxSlots = 16;

/// Memory spaces ptoas accepts for a multi-buffer slot. Mirrors
/// `IsMultiBufferMemorySpace` in `src/codegen/pto/pto_codegen.cpp`.
bool IsMultiBufferSpace(const std::optional<MemorySpace>& space) {
  return space.has_value() &&
         (*space == MemorySpace::Vec || *space == MemorySpace::Mat || *space == MemorySpace::Acc);
}

/// Does the tile state a compile-time valid extent?
///
/// Same source of truth as `StaticValidExtents` in `src/codegen/pto/pto_codegen.cpp`:
/// the author's `valid_shape` when there is one, the physical shape otherwise, and
/// only the leading two dimensions matter. A region declares ONE static extent for
/// all its slots, so a runtime extent is a codegen blocker — only the *existence* of
/// the extent is needed here, never its value.
bool HasStaticValidExtents(const std::shared_ptr<const TileType>& tile_type) {
  const std::vector<ExprPtr>* dims = nullptr;
  if (const auto& tile_view = tile_type->tile_view_;
      tile_view.has_value() && !tile_view->valid_shape.empty()) {
    dims = &tile_view->valid_shape;
  } else if (!tile_type->shape_.empty()) {
    dims = &tile_type->shape_;
  }
  if (dims == nullptr || dims->empty()) return false;
  for (size_t i = 0; i < dims->size() && i < 2; ++i) {
    if (!As<ConstInt>((*dims)[i])) return false;
  }
  return true;
}

/// Every Var an expression reads.
class VarReadCollector : public IRVisitor {
 public:
  std::set<const Var*> vars;

  void VisitVarLike_(const VarPtr& op) override {
    if (op) vars.insert(op.get());
    IRVisitor::VisitVarLike_(op);
  }
};

/// The two ways a tile inside a loop body disqualifies itself from becoming a
/// multi-buffer slot, collected in one walk over that body.
///
/// Both mirror a `PlanMultiBufferRegions` blocker rather than a rule of this pass:
///   - `phi_carried`: a tile carried out of an `if` / loop makes the enclosing
///     statement's return var share its MemRef, which codegen rejects as "one of
///     its slots is carried out of an if or a loop as a phi".
///   - `inherit_consumed`: a view / in-place op's result physically IS its source's
///     buffer, so `InitMemRef` hands it the same MemRef — with a different tile_buf
///     type, which codegen rejects as "its slots hold differently shaped tiles".
class DisqualifyingUseCollector : public IRVisitor {
 public:
  explicit DisqualifyingUseCollector(bool fixed) : fixed_(fixed) {}
  std::set<const Var*> phi_carried;
  std::set<const Var*> inherit_consumed;

  void VisitControlFlowBody(const ControlFlowBodyPtr& op) override {
    VisitStmt(op->stmts_);
    if (op->yield_values_.empty()) return;
    for (const auto& value : op->yield_values_) {
      RecordPhiCarry(value);
    }
    for (const auto& value : op->yield_values_) VisitExpr(value);
  }

  /// A nested loop's `init_values` reach the phi through `IterArg::initValue_`
  /// rather than through a yield operand, but bind the same way: the IterArg is a
  /// phi that shares its initializer's MemRef. Without this, a slotted tile used
  /// as an inner loop's init survives into the phi and codegen rejects the region.
  void VisitExpr_(const IterArgPtr& op) override {
    RecordPhiCarry(op->initValue_);
    IRVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const CallPtr& op) override {
    // A whole NZ/ZN transpose is a descriptor of the very same slot.
    // RecordAlias still follows it for escape / phi checking.
    if (!fixed_ || !IsOp(op, "tile.transpose_view")) RecordCallLike(op->op_, op->args_);
    IRVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const SubmitPtr& op) override {
    RecordCallLike(op->op_, op->args_);
    IRVisitor::VisitExpr_(op);
  }

  /// SSA guarantees a definition precedes its uses, so recording the alias edge
  /// here — in the same pre-order walk — always beats the yield that reads it.
  void VisitStmt_(const AssignStmtPtr& op) override {
    RecordAlias(op);
    IRVisitor::VisitStmt_(op);
  }

 private:
  /// `InitMemRef` shares one MemRef along two alias edges, and neither is visible
  /// as a use of the tile that owns the buffer:
  ///   - a bare `a = b` tile copy (`init_memref.cpp`'s "Tile alias" case);
  ///   - a view / in-place result, which physically *is* its source's buffer.
  /// Without the edge, `alias = t; yield alias` records only `alias`, the candidate
  /// `t` looks unyielded, and its slot still reaches the phi that codegen rejects.
  /// Resolving every recorded use to its alias root attributes the carry to `t`.
  void RecordAlias(const AssignStmtPtr& op) {
    if (!op->var_ || !op->value_) return;
    if (!As<TileType>(op->var_->GetType())) return;
    if (auto src = AsVarLike(op->value_)) {
      alias_root_[op->var_.get()] = Root(src.get());
      return;
    }
    auto call = As<Call>(op->value_);
    if (!call || !call->op_ || call->args_.empty()) return;
    if (!op_predicates::OutputInheritsSourceBuffer(call->op_->name_)) return;
    auto source = fixed_ ? op_predicates::GetBufferAliasSource(op->value_) : call->args_[0];
    if (auto src = AsVarLike(source)) alias_root_[op->var_.get()] = Root(src.get());
  }

  /// The tile that owns the buffer `var` resolves to. SSA rules out a cycle; the
  /// self-edge guard keeps a malformed chain from spinning anyway.
  [[nodiscard]] const Var* Root(const Var* var) const {
    for (auto it = alias_root_.find(var); it != alias_root_.end(); it = alias_root_.find(var)) {
      if (it->second == var) break;
      var = it->second;
    }
    return var;
  }

  void RecordPhiCarry(const ExprPtr& value) {
    if (!value) return;
    VarReadCollector collector;
    collector.VisitExpr(value);
    for (const Var* var : collector.vars) phi_carried.insert(Root(var));
  }

  void RecordCallLike(const OpPtr& op_node, const std::vector<ExprPtr>& args) {
    if (!op_node || !op_predicates::OutputInheritsSourceBuffer(op_node->name_)) return;
    // An accumulator writeback aliases only the declared output operand.
    // Independent Left/Right inputs remain eligible for slot rotation.
    auto alias = op_predicates::BuiltinWritebackArgIndex(op_node, args.size()).value_or(0);
    for (size_t i = 0; i < args.size(); ++i) {
      if (fixed_ && i != alias) continue;
      const auto& arg = args[i];
      VarReadCollector collector;
      collector.VisitExpr(arg);
      for (const Var* var : collector.vars) inherit_consumed.insert(Root(var));
    }
  }

  /// Alias target -> the tile whose buffer it shares.
  bool fixed_;
  std::map<const Var*, const Var*> alias_root_;
};

/// Every allocation the author already declared, keyed by its base Ptr.
///
/// A declared allocation is `is_pinned_`, so ptoas may not reuse a byte of it — the
/// same property that makes this pass' own regions count against the budget. Ignoring
/// them lets the gate admit a synthesized region that fits *on its own* while the pair
/// overflows, which ptoas answers with a hard error instead of the degradable
/// replication path. Grouping by base Ptr matches `InitMemRef`, which sizes one
/// allocation from the largest tile bound to any of its slots.
class PinnedAllocCollector : public IRVisitor {
 public:
  PinnedAllocCollector(const backend::BackendHandler* handler, bool fixed) : handler_(handler), fixed_(fixed) {}

  void VisitStmt_(const AssignStmtPtr& op) override {
    if (fixed_ && !op_predicates::GetBufferAliasSource(op->value_)) {
      auto tile = As<TileType>(op->var_->GetType());
      if (tile && !tile->memref_ && tile->memory_space_) {
        const auto space = *tile->memory_space_;
        auto bytes = utils::StaticPhysicalAllocationBytes(tile, space, handler_);
        if (bytes) {
          scratch[space][op->var_.get()] = *bytes;
        } else if (space == MemorySpace::Left || space == MemorySpace::Right) {
          known_l0 = false;
        }
      }
    }
    IRVisitor::VisitStmt_(op);
  }

  bool known_l0 = true;

  // Pinned regions cannot share storage with later unpinned transfers.
  // Keep the size of each potential scratch tile to reserve at least the
  // largest non-rotating transfer in the same bank.
  std::map<MemorySpace, std::map<const Var*, uint64_t>> scratch;

  /// Pinned bytes already spoken for, per memory space.
  [[nodiscard]] std::map<MemorySpace, uint64_t> BytesPerSpace() const {
    std::map<MemorySpace, uint64_t> bytes;
    for (const auto& [base, alloc] : allocs_) {
      (void)base;
      if (alloc.slot_size == 0 || alloc.slot_count == 0) continue;
      if (alloc.slot_size > std::numeric_limits<uint64_t>::max() / alloc.slot_count) continue;
      uint64_t& total = bytes[alloc.space];
      const uint64_t region = alloc.slot_size * alloc.slot_count;
      if (total > std::numeric_limits<uint64_t>::max() - region) continue;
      total += region;
    }
    return bytes;
  }

  void VisitVarLike_(const VarPtr& op) override {
    Record(op);
    IRVisitor::VisitVarLike_(op);
  }

 private:
  struct Alloc {
    uint64_t slot_size = 0;
    uint64_t slot_count = 0;
    MemorySpace space = MemorySpace::DDR;
  };

  void Record(const VarPtr& var) {
    if (!var) return;
    auto tile_type = As<TileType>(var->GetType());
    if (!tile_type || !tile_type->memref_) return;
    const auto& memref = *tile_type->memref_;
    if (!memref || !memref->base_ || !memref->is_pinned_) return;
    const auto& space_opt = tile_type->memory_space_;
    if (!space_opt.has_value()) return;
    auto size = utils::StaticPhysicalAllocationBytes(tile_type, *space_opt, handler_);
    if (!size.has_value()) {
      if (*space_opt == MemorySpace::Left || *space_opt == MemorySpace::Right) known_l0 = false;
      return;
    }

    auto& alloc = allocs_[memref->base_.get()];
    alloc.space = *space_opt;
    // The slots are uniform, so one slot must hold the largest tile bound to any.
    alloc.slot_size = std::max(alloc.slot_size, *size);
    alloc.slot_count = std::max(alloc.slot_count, static_cast<uint64_t>(memref->slot_count_));
  }

  const backend::BackendHandler* handler_;
  bool fixed_;
  std::map<const Var*, Alloc> allocs_;
};

/// One tile that will be rebound onto a freshly declared N-slot allocation.
struct Candidate {
  VarPtr var;
  std::shared_ptr<const TileType> tile_type;
  VarPtr base = nullptr;
};

/// Rewrites eligible `pl.pipeline` loops to rotate through the slots of one
/// declared allocation instead of being replicated by `LowerPipelineLoops`.
class SlotBindingMutator : public IRMutator {
 public:
  SlotBindingMutator(bool fixed, bool share_l0) : fixed_(fixed), share_l0_(share_l0) {}

  // A full-bank ring can replace scratch transfers only if every competing
  // transfer actually bound to a retired, signature-compatible allocation.
  bool NeedsConservativePlan() const {
    if (incomplete_pair_) return true;
    for (auto space : deferred_) {
      if (!scratch.at(space).empty()) return true;
    }
    return false;
  }

  bool changed = false;
  std::map<MemorySpace, std::map<const Var*, uint64_t>> scratch;

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    auto visited = IRMutator::VisitStmt_(op);
    if (!fixed_ || !var_map_.count(op->var_)) return visited;
    // Preserve the ownership proof on the producer, not on every enclosing
    // allocation. The emitter can then distinguish explicit user MemRefs.
    auto assign = As<AssignStmt>(visited);
    auto call = As<Call>(assign->value_);
    auto attrs = call->attrs_;
    attrs.emplace_back(kSoftwarePipelineSlotsAttr, true);
    auto bound = std::make_shared<Call>(call->op_, call->args_, call->kwargs_, std::move(attrs),
                                       assign->var_->GetType(), call->span_);
    return std::make_shared<AssignStmt>(assign->var_, bound, assign->span_);
  }

  /// Charge the budget for allocations the author pinned before this pass ran.
  void SeedCommittedBytes(std::map<MemorySpace, uint64_t> bytes) { committed_slot_bytes_ = std::move(bytes); }

  StmtPtr VisitStmt_(const ForStmtPtr& op) override {
    // Cross-core skewing turns the original pipeline into a counted loop
    // with explicit lane membership. Rotate the marked GM loads in place
    // without changing the placement of any send, receive or release.
    const bool skew = fixed_ && op->kind_ == ForKind::Sequential &&
                      !op->HasAttr(kSoftwarePipelineSlotsAttr) &&
                      std::any_of(op->body_->stmts_->stmts_.begin(), op->body_->stmts_->stmts_.end(),
                                  [](const StmtPtr& stmt) {
                                    auto call = transform_utils::GetCallFromStmt(stmt);
                                    return call && IsOp(call, "tile.load") &&
                                           call->HasAttr(kPipelineMembershipAttr);
                                  });
    if (!skew && (op->kind_ != ForKind::Pipeline || !op->HasAttr(kPipelineStagesAttr)))
      return IRMutator::VisitStmt_(op);
    const auto factor = skew ? int64_t{2} : static_cast<int64_t>(op->GetAttr<int>(kPipelineStagesAttr, 0));
    INTERNAL_CHECK_SPAN(factor >= 1, op->span_)
        << "Internal error: pipeline_stages must be >= 1, got " << factor;

    // `factor == 1` is a user-written `pl.pipeline(stage=1)` or the marker a
    // previous `LowerPipelineLoops` run left behind. Nothing to multi-buffer:
    // leave the (kind, attr) pair whole for `CanonicalizeIOOrder` to scope on.
    std::vector<Candidate> candidates;
    // Demoting a dbC loop here would bypass
    // the compute/drain ordering and Acc membership supplied by the replication
    // path, silently turning explicit accumulator buffering into single-C.
    const bool double_buffer_c = op->GetAttr<bool>(kPipelineDoubleBufferCAttr, false);
    if (factor > 1 && !double_buffer_c && !unslotted_pipeline_ancestor_ && LoopShapeAllowsSlots(op, factor)) {
      // `nullopt` means a load this pass would have slotted hit a codegen blocker,
      // so the whole loop goes back to `LowerPipelineLoops`.
      if (auto collected = CollectCandidates(op, factor)) candidates = std::move(*collected);
    }

    if (candidates.empty()) {
      // Left intact for `LowerPipelineLoops` to replicate. Everything nested
      // below is then replicated with it, so no descendant may take a slot —
      // its `factor` clones would each select one slot of the same allocation
      // inside one loop body, which codegen rejects as co-live.
      return VisitBodyWithAncestorFlag(op, !skew && factor > 1);
    }

    // Make the logical iteration counter explicit for stepped loops. This
    // keeps the ring selector a plain modulo and the tile offsets in source units.
    auto loop = op;
    if (fixed_ && (As<ConstInt>(op->step_)->value_ != 1 || As<ConstInt>(op->start_)->value_ != 0)) {
      auto normalized = MutableCopy(op);
      auto iv = std::make_shared<Var>(op->loop_var_->name_hint_ + "_ordinal", op->loop_var_->GetType(),
                                      op->loop_var_->span_);
      auto step = As<ConstInt>(op->step_)->value_;
      auto start = As<ConstInt>(op->start_)->value_;
      auto extent = As<ConstInt>(op->stop_)->value_ - start;
      normalized->start_ = pipeline_loop::MakeConstIndex(0, op->span_);
      normalized->loop_var_ = iv;
      normalized->stop_ = pipeline_loop::MakeConstIndex(extent / step + (extent % step != 0), op->span_);
      normalized->step_ = pipeline_loop::MakeConstIndex(1, op->span_);
      ExprPtr source_iv = step == 1 ? ExprPtr(iv) : MakeMul(iv, op->step_, op->span_);
      if (start) source_iv = MakeAdd(op->start_, source_iv, op->span_);
      std::unordered_map<const Var*, ExprPtr> values{{op->loop_var_.get(), source_iv}};
      normalized->body_ = transform_utils::Substitute(op->body_, values);
      loop = normalized;
    }
    for (auto& candidate : candidates) BindSlot(loop, candidate, factor);
    changed = true;

    auto visited = VisitBodyWithAncestorFlag(loop, false);
    // Non-escaping slots are dead only after visiting the entire body.
    // A later sibling may start at slot zero of this very same allocation
    // if the previous invocation ended on the last slot of a full cycle.
    if (fixed_ && As<ConstInt>(loop->stop_)->value_ % factor == 0) {
      for (const auto& c : candidates) {
        if (*c.tile_type->memory_space_ != MemorySpace::Vec)
          available_[factor].push_back({TileBufSignature::FromTileType(*c.tile_type), c.base});
      }
    }
    auto for_stmt = As<ForStmt>(visited);
    INTERNAL_CHECK_SPAN(for_stmt, op->span_) << "Internal error: pipeline loop did not survive as a ForStmt";

    // Rotation uses an ordinary sequential
    // one. Kind and attr are dropped together — `PipelineLoopValid` verifies the
    // bidirectional invariant `kind == Pipeline <=> pipeline_stages attr present`.
    auto cleaned = MutableCopy(for_stmt);
    cleaned->kind_ = ForKind::Sequential;
    cleaned->attrs_ = StripAttr(for_stmt->attrs_, kPipelineStagesAttr);
    if (fixed_) cleaned->attrs_.emplace_back(kSoftwarePipelineSlotsAttr, static_cast<int>(factor));
    auto result = fixed_ && !skew ? PrefetchReadOnlyTiles(cleaned) : StmtPtr(cleaned);
    // Check the actual bindings, including each reuse of a retired bank.
    // Prefetch returns the original loop when it cannot schedule both moves.
    if (!deferred_.empty()) {
      std::set<MemorySpace> bound;
      for (const auto& c : candidates) bound.insert(*c.tile_type->memory_space_);
      for (auto space : deferred_) {
        if (bound.count(space) &&
            (result == cleaned || factor != 2 || As<ConstInt>(loop->stop_)->value_ % factor != 0 ||
             candidates.size() != 2 || !bound.count(MemorySpace::Left) || !bound.count(MemorySpace::Right))) {
          incomplete_pair_ = true;
        }
      }
    }
    return result;
  }

  ExprPtr VisitExpr_(const VarPtr& op) override { return Substitute(op); }

  /// An IterArg not being rebound still has to be *visited*, not returned as-is:
  /// `IterArg::initValue_` is a child expression that may read a rebound tile, and
  /// only `IRMutator`'s implementation rewrites it. Returning `op` unchanged on a
  /// miss leaves a nested loop's `init_values` pointing at the pre-substitution
  /// Var, which fails SSA verification the moment this pass rebinds anything an
  /// inner loop carries.
  ExprPtr VisitExpr_(const IterArgPtr& op) override {
    auto it = var_map_.find(std::static_pointer_cast<const Var>(op));
    if (it != var_map_.end()) return std::static_pointer_cast<const Expr>(it->second);
    return IRMutator::VisitExpr_(op);
  }

 private:
  ExprPtr Substitute(const VarPtr& op) {
    auto it = var_map_.find(op);
    if (it == var_map_.end()) return op;
    return std::static_pointer_cast<const Expr>(it->second);
  }

  StmtPtr VisitBodyWithAncestorFlag(const ForStmtPtr& op, bool ancestor) {
    const bool saved = unslotted_pipeline_ancestor_;
    unslotted_pipeline_ancestor_ = ancestor || saved;
    auto result = IRMutator::VisitStmt_(op);
    unslotted_pipeline_ancestor_ = saved;
    return result;
  }

  /// Can the loop's induction variable index the slots?
  ///
  /// Three accepted shapes, all `((iv - start) / step) % factor` with the
  /// identity parts dropped, and they exist for the same reason: the slot operand
  /// has to stay an expression ptoas can reason about, never a byte offset.
  ///
  /// * `step == 1` with an aligned `start` means the induction variable **is**
  ///   the rotation counter, so the slot is literally `iv % factor`. That is the
  ///   form the affine analysis matches by construction, and it is still emitted
  ///   for exactly these loops, unchanged.
  /// * `step == 1` with an unaligned `start` counts from `start`, so the slot is
  ///   `(iv - start) % factor`: the division by one is dropped, and ptoas sees
  ///   `(symbol + constant) mod N`, the affine form its slot matcher peels.
  /// * A constant `step > 1` counts iterations, not induction values, so the
  ///   rotation counter is `(iv - start) / step` and the slot is
  ///   `((iv - start) / step) % factor`. The division is exact by construction
  ///   (`iv` only ever takes `start + j*step`), so this is still a remainder over
  ///   a single SSA value — not a folded byte offset — and ptoas' slot accounting
  ///   keys on that value rather than on its shape.
  ///
  /// The stepped shape is what admits a compiler-generated K-loop
  /// (`pl.pipeline(0, 512, k, stage=2)`, `step == k`), which is the dominant
  /// kernel shape in the stack and previously fell through to replication.
  ///
  /// A runtime `step` or `start` is still declined: the slot would then depend on
  /// a value the analysis cannot bound. A stepped loop (`step > 1`) additionally
  /// needs a constant `stop` that leaves room for the final `iv + step` update.
  ///
  /// **`start` must also be non-negative**, and that is not a formality — every
  /// emitted shape needs the induction variable to be non-negative for the slot
  /// to land in `[0, factor)`:
  ///
  /// * `iv % factor` is a *signed* remainder, so a negative `iv` yields a
  ///   negative slot (`(-1) % 2 == -1`) and addresses before the region.
  /// * both counter forms subtract `start`, and `iv - start` is not representable
  ///   for a sufficiently negative `start`. `pl.pipeline(INT64_MIN, 1, 1 << 61,
  ///   stage=3)` runs five iterations and reaches `iv = 0`, where
  ///   `0 - INT64_MIN` overflows; the wrapped quotient then makes `remsi` select
  ///   slot `-1` of a three-slot allocation.
  ///
  /// The first bullet is pre-existing — `start = -2, step = 1, factor = 2`
  /// satisfies `start % factor == 0` and emits a negative slot today — so this
  /// requirement closes both. A loop that starts negative is better served by
  /// replication, which handles arbitrary bounds.
  static bool LoopShapeAllowsSlots(const ForStmtPtr& op, int64_t factor) {
    if (factor < kMinSlots || factor > kMaxSlots) return false;
    auto step = As<ConstInt>(op->step_);
    if (!step || step->value_ <= 0) return false;
    auto start = As<ConstInt>(op->start_);
    if (!start || start->value_ < 0) return false;
    // `step == 1` cannot overshoot `stop` (`iv + 1 <= stop`), and `iv - start` is
    // non-negative and bounded by the loop's span, so every constant start >= 0
    // is eligible. Whether the start is aligned only decides which form is
    // emitted (see BuildSlotIndex), not whether the loop can take slots.
    if (step->value_ == 1) return true;
    // `((iv - start) / step) % factor` is well-formed: `iv >= start >= 0` keeps
    // the subtraction non-negative and bounded by the loop's own span.
    //
    // The retained `scf.for` also computes `iv + step` after the last iteration,
    // and with `step > 1` that can overshoot `stop` by up to `step - 1`. So `stop`
    // must be a constant no larger than `INT64_MAX - (step - 1)`; otherwise the
    // final update overflows the signed index. A runtime `stop` cannot be bounded,
    // so it declines too, like a runtime `step` or `start`. (`step == 1` cannot
    // overshoot: `iv + 1 <= stop`.)
    auto stop = As<ConstInt>(op->stop_);
    if (!stop) return false;
    return stop->value_ <= std::numeric_limits<int64_t>::max() - (step->value_ - 1);
  }

  /// The loop body's top-level loads that each want a private per-stage buffer,
  /// or `nullopt` when one of them cannot become a slot.
  ///
  /// Loads only: `MemoryReuse` already treats a load buffer as the thing that must
  /// stay private for ping-pong (iteration i+1's prefetch overlaps iteration i's
  /// compute) while letting compute intermediates coalesce, and giving every tile
  /// its own `factor` copies overflows the on-chip budget on real kernels.
  ///
  /// **Every** unbound top-level load is a candidate — there is no loop-invariance
  /// filter. Deciding invariance from "does an argument read the loop variable"
  /// is unsound: a load addressed through a loop-carried `IterArg` reads different
  /// data each iteration without ever naming the induction variable, and skipping
  /// it would strand it with neither a slot nor a replicated copy. Slotting an
  /// actually-invariant load costs nothing over the fallback either, since
  /// `LowerPipelineLoops` replicates its buffer `factor` times all the same.
  ///
  /// With the PTOAS planner the decline is all-or-nothing per loop. A load that *wants* a per-stage buffer
  /// but trips a codegen blocker cannot simply be dropped from the candidate list:
  /// any surviving candidate would still demote the loop to `Sequential`, and the
  /// blocked load would then reach neither this pass' slots nor `LowerPipelineLoops`'
  /// replication. The fixed-address path can leave a transfer single-buffered:
  /// it preserves the access order and only rotates explicitly allocated slots.
  std::optional<std::vector<Candidate>> CollectCandidates(const ForStmtPtr& op, int64_t factor) {
    std::vector<Candidate> candidates;
    auto seq = op->body_->stmts_;
    if (!seq) return candidates;

    // For fixed storage rotate only canonical, statically bounded loops.
    // No transfer is moved across a guard, a communication op or a GM store.
    if (fixed_) {
      auto step = As<ConstInt>(op->step_);
      auto start = As<ConstInt>(op->start_);
      auto stop = As<ConstInt>(op->stop_);
      if (!start || !stop || !step || start->dtype() != DataType::INDEX || stop->value_ <= start->value_ ||
          step->dtype() != DataType::INDEX || stop->dtype() != DataType::INDEX ||
          (stop->value_ - start->value_ - 1) / step->value_ < factor - 1 || factor > 4) return std::nullopt;
    }
    // Deeper read/write pipelines require the explicit prefetch planner to
    // prove lifetime and event capacity for outstanding stores.
    if (fixed_ && factor > 2) {
      for (const auto& stmt : seq->stmts_) {
        auto call = transform_utils::GetCallFromStmt(stmt);
        if (call && IsOp(call, "tile.store")) return std::nullopt;
      }
    }
    std::set<const Var*> stored;
    if (fixed_ && factor == 2) {
      for (const auto& stmt : seq->stmts_) {
        auto call = transform_utils::GetCallFromStmt(stmt);
        if (call && IsOp(call, "tile.store") && !call->args_.empty()) {
          if (auto src = AsVarLike(call->args_[0])) stored.insert(src.get());
        }
      }
    }
    DisqualifyingUseCollector uses(fixed_);
    uses.VisitControlFlowBody(op->body_);

    for (const auto& stmt : seq->stmts_) {
      auto assign = As<AssignStmt>(stmt);
      if (!assign || !assign->var_) continue;
      auto call = As<Call>(assign->value_);
      if (!call || !call->op_) continue;
      // `tile.read` is deliberately absent: it returns a ScalarType element, not a
      // tile, so it allocates no buffer to rotate.
      const bool transfer = fixed_ && (IsOp(call, "tile.move") || IsOp(call, "tile.extract"));
      const bool output = stored.count(assign->var_.get()) && IsOp(call, "tile.full");
      if (!transfer && !output && !IsOp(call, "tile.load")) continue;
      if (op->kind_ == ForKind::Sequential &&
          (!IsOp(call, "tile.load") || !call->HasAttr(kPipelineMembershipAttr))) continue;

      auto tile_type = As<TileType>(assign->var_->GetType());
      if (!tile_type) continue;
      // An allocation the author declared stays the author's — and declining the
      // loop over it would push that declaration onto the replication path, which
      // rejects an author-declared slot inside a `pl.pipeline(stage=F)` body.
      if (tile_type->memref_.has_value()) continue;

      // Past here the load wants a slot, so every remaining gate is a blocker.
      const Var* raw = assign->var_.get();
      if (fixed_) {
        if (!tile_type->memory_space_ ||
            (tile_type->shape_.size() != 2 &&
             !(tile_type->shape_.size() == 1 && *tile_type->memory_space_ == MemorySpace::Vec)) ||
            !HasStaticValidExtents(tile_type) || uses.phi_carried.count(raw) ||
            uses.inherit_consumed.count(raw) || tile_type->dtype_.GetBit() < 8) continue;
        const auto space = *tile_type->memory_space_;
        if (op->kind_ == ForKind::Sequential && space != MemorySpace::Mat) continue;
        if (output && space != MemorySpace::Vec) continue;
        if (transfer ? (space != MemorySpace::Left && space != MemorySpace::Right)
                     : (space != MemorySpace::Mat && space != MemorySpace::Vec)) continue;
        const auto* backend = PassContext::CurrentBackend();
        const auto bytes = utils::StaticPhysicalAllocationBytes(tile_type, space, *backend);
        const auto alignment = backend->GetMemAlignment(space);
        if (!bytes || !*bytes || (alignment && *bytes % alignment)) continue;
        candidates.push_back({assign->var_, tile_type});
        continue;
      }
      if (!IsMultiBufferSpace(tile_type->memory_space_) || !HasStaticValidExtents(tile_type) ||
          uses.phi_carried.count(raw) != 0 || uses.inherit_consumed.count(raw) != 0) {
        LOG_DEBUG << "LowerPipelineToSlots: declining the loop; '" << assign->var_->name_hint_
                  << "' cannot become a slot, so the body must stay replicable";
        return std::nullopt;
      }

      candidates.push_back({assign->var_, tile_type});
    }
    if (fixed_) {
      // Capacity belongs to each memory space separately. Avoid pinning
      // a partial set of competing transfers in the same space.
      std::map<MemorySpace, std::vector<Candidate>> banks;
      for (const auto& c : candidates) banks[*c.tile_type->memory_space_].push_back(c);
      candidates.clear();
      const bool paired =
          banks.size() == 2 && banks.count(MemorySpace::Left) && banks.count(MemorySpace::Right);
      for (auto& [space, group] : banks) {
        if (!SlotsFitOnChip(group, factor, paired)) {
          if (space == MemorySpace::Vec) continue;
          auto pool = available_[factor];
          bool matched = true;
          for (auto& c : group) {
            auto sig = TileBufSignature::FromTileType(*c.tile_type);
            auto it = std::find_if(pool.begin(), pool.end(),
                                   [&](const auto& item) { return item.first == sig; });
            if (it == pool.end()) {
              matched = false;
              break;
            }
            c.base = it->second;
            pool.erase(it);
          }
          if (!matched) continue;
          available_[factor] = std::move(pool);
        }
        candidates.insert(candidates.end(), group.begin(), group.end());
      }
    } else if (!candidates.empty() && !SlotsFitOnChip(candidates, factor)) {
      return std::nullopt;
    }
    return candidates;
  }

  /// Would binding `candidates` push a memory space past its on-chip capacity?
  ///
  /// The slots this pass declares are **pinned**: `InitMemRef` sizes the allocation
  /// at `factor * slot_size` and ptoas may not reuse any of it, so the pass is
  /// directly accountable for those bytes. Without this gate a loop with many
  /// eligible loads silently multiplies its footprint by `factor` and ptoas fails
  /// the whole compile with a hard `mat overflow` rather than degrading — unlike the
  /// replication path, where `MemoryReuse`'s capacity gate lowers the effective
  /// double-buffering depth until it fits. Declining sends the loop back to that
  /// gracefully-degrading path.
  ///
  /// The budget is per space and accumulated across the whole function
  /// (`committed_slot_bytes_`), because a slotted inner loop's region is co-live
  /// with its slotted ancestor's.
  ///
  /// Scope: this bounds only what *this pass* pins. Tiles it does not slot are still
  /// planned by ptoas with lifetime reuse, which the pass cannot model, so a space
  /// can still overflow on their account — that is ptoas' budget to enforce, not a
  /// footprint this pass introduced.
  bool SlotsFitOnChip(const std::vector<Candidate>& candidates, int64_t factor, bool paired = false) {
    const auto* handler = PassContext::CurrentBackendHandler();
    std::map<MemorySpace, uint64_t> added;
    for (const auto& candidate : candidates) {
      const auto& space_opt = candidate.tile_type->memory_space_;
      // `IsMultiBufferSpace` already required a resolved space for every candidate;
      // re-checking keeps the access sound on its own terms rather than on that
      // caller-side invariant.
      if (!space_opt.has_value()) return false;
      const MemorySpace space = *space_opt;
      auto slot_bytes = utils::StaticPhysicalAllocationBytes(candidate.tile_type, space, handler);
      if (!slot_bytes.has_value()) {
        // No compile-time size means no way to prove the region fits.
        LOG_DEBUG << "LowerPipelineToSlots: declining the loop; '" << candidate.var->name_hint_
                  << "' has no static allocation size to budget";
        return false;
      }
      const auto factor_u = static_cast<uint64_t>(factor);
      if (*slot_bytes != 0 && factor_u > std::numeric_limits<uint64_t>::max() / *slot_bytes) return false;
      uint64_t& total = added[space];
      const uint64_t region = *slot_bytes * factor_u;
      if (total > std::numeric_limits<uint64_t>::max() - region) return false;
      total += region;
    }

    // An unconfigured backend has no capacity to check against. Mirrors MemoryReuse,
    // which leaves a space whose capacity is unknown ungated rather than guessing.
    const backend::Backend* be = backend::BackendConfig::IsConfigured() ? backend::GetBackend() : nullptr;
    if (be == nullptr) return true;

    for (const auto& [space, bytes] : added) {
      const uint64_t capacity = be->GetMemSize(space);
      if (capacity == 0) continue;  // unknown capacity for this space -> ungated
      const uint64_t committed = committed_slot_bytes_[space];
      uint64_t reserve = 0;
      if (fixed_) {
        for (const auto& [var, size] : scratch[space]) {
          if (std::none_of(candidates.begin(), candidates.end(),
                           [ptr = var](const Candidate& c) { return ptr == c.var.get(); })) {
            reserve = std::max(reserve, size);
          }
        }
      }
      // Consecutive K loops may share a full L0 bank. Defer only the
      // scratch reservation. The ring itself is still charged in full,
      // so later transfers must use the existing retired-region pool.
      if (share_l0_ && paired && factor == 2 && candidates.size() == 1 &&
          (space == MemorySpace::Left || space == MemorySpace::Right) &&
          committed == 0 && bytes == capacity && reserve != 0) {
        deferred_.insert(space);
        reserve = 0;
      }
      if (committed >= capacity || reserve > capacity - committed ||
          bytes > capacity - committed - reserve) {
        LOG_DEBUG << "LowerPipelineToSlots: declining the loop; " << bytes << " bytes of " << factor
                  << "-slot regions plus " << committed << " already committed exceed the " << capacity
                  << "-byte capacity of memory space " << static_cast<int>(space);
        return false;
      }
    }
    for (const auto& [space, bytes] : added) committed_slot_bytes_[space] += bytes;
    return true;
  }

  /// Rebind one tile onto slot `iv % factor` of a freshly declared allocation.
  ///
  /// The MemRef is built exactly as the parser builds `pl.MemRef(name, slots=N)[k]`
  /// — an interned base Ptr, `is_pinned_` set, zero offset and size — so `InitMemRef`
  /// resolves it through the same path as an author's declaration: one slot sized to
  /// the tile, the allocation sized to `factor` slots, the index folded into the byte
  /// offset with the slot geometry kept for codegen.
  void BindSlot(const ForStmtPtr& op, Candidate& candidate, int64_t factor) {
    const Span& span = candidate.var->span_;
    // Only an explicitly matched, retired region can supply an existing base.
    if (fixed_) scratch[*candidate.tile_type->memory_space_].erase(candidate.var.get());
    if (!candidate.base)
      candidate.base = std::make_shared<Var>("pipe_" + candidate.var->name_hint_, GetPtrType(), span);
    ExprPtr slot_index = BuildSlotIndex(op, factor, span);
    auto memref = std::make_shared<MemRef>(candidate.base, int64_t{0}, uint64_t{0},
                                           span, /*is_pinned=*/true, static_cast<uint64_t>(factor),
                                           std::make_optional(slot_index));

    TypePtr new_type = CloneTypeWithMemRef(candidate.var->GetType(), std::optional<MemRefPtr>(memref));
    var_map_[candidate.var] = std::make_shared<Var>(candidate.var->name_hint_, new_type, span);

    LOG_DEBUG << "LowerPipelineToSlots: '" << candidate.var->name_hint_ << "' -> rotating slot of a "
              << factor << "-slot allocation, indexed by the iteration counter of loop '"
              << op->loop_var_->name_hint_ << "'";
  }

  /// The slot operand for `op`: `iv % factor` when the induction variable is
  /// already the rotation counter, `(iv - start) % factor` for a unit step from
  /// an unaligned start, else `((iv - start) / step) % factor`.
  ///
  /// All three are a remainder over one SSA value, which is the property the ptoas
  /// slot accounting keys on: `findMultiTileSlotExpr` returns whatever
  /// `pto.multi_tile_get` carries, and only the identity of that value — not its
  /// arithmetic shape — decides whether two accesses are provably the same slot.
  ///
  /// Aligned `step == 1` loops keep the literal `iv % factor` they have always
  /// had, so their emitted IR is untouched; the subtraction appears only when
  /// `start` is not a multiple of `factor`.
  static ExprPtr BuildSlotIndex(const ForStmtPtr& op, int64_t factor, const Span& span) {
    auto factor_expr = std::make_shared<ConstInt>(factor, DataType::INDEX, span);
    auto step = As<ConstInt>(op->step_);
    INTERNAL_CHECK(step) << "LowerPipelineToSlots: slot index requested for a loop with a non-constant step";
    auto start = As<ConstInt>(op->start_);
    INTERNAL_CHECK(start)
        << "LowerPipelineToSlots: slot index requested for a loop with a non-constant start";
    if (step->value_ == 1 && start->value_ % factor == 0) {
      return MakeFloorMod(op->loop_var_, factor_expr, span);
    }
    auto offset =
        MakeSub(op->loop_var_, std::make_shared<ConstInt>(start->value_, DataType::INDEX, span), span);
    if (step->value_ == 1) {
      return MakeFloorMod(offset, factor_expr, span);
    }
    auto counter =
        MakeFloorDiv(offset, std::make_shared<ConstInt>(step->value_, DataType::INDEX, span), span);
    return MakeFloorMod(counter, factor_expr, span);
  }

  /// Old tile Var -> the same tile bound to a slot. Registered before the body is
  /// visited, so the definition and every use are rewritten in one walk (the IR is
  /// in SSA form, so no use precedes its definition).
  std::map<VarPtr, VarPtr> var_map_;

  /// Pinned slot bytes this pass has already committed, per memory space. A slotted
  /// inner loop's region is co-live with its slotted ancestor's, so the capacity gate
  /// budgets against the running function-wide total rather than one loop at a time.
  std::map<MemorySpace, uint64_t> committed_slot_bytes_;

  /// Set while visiting a subtree under a pipeline loop this pass declined — that
  /// loop will be replicated, and a slot taken below it would be replicated with it.
  bool unslotted_pipeline_ancestor_ = false;
  std::map<int64_t, std::vector<std::pair<TileBufSignature, VarPtr>>> available_;
  bool fixed_ = false;
  bool share_l0_;
  bool incomplete_pair_ = false;
  std::set<MemorySpace> deferred_;
};

FunctionPtr TransformLowerPipelineToSlots(const FunctionPtr& func) {
  INTERNAL_CHECK(func) << "LowerPipelineToSlots cannot run on null function";
  if (!func->body_) return func;
  pipeline_loop::CheckExplicitFlagsOutsidePipeline(func->body_);

  auto* ctx = PassContext::Current();
  if (ctx == nullptr) return func;
  const auto planner = GetFunctionMemoryPlanner(func);
  const bool fixed = planner == MemoryPlanner::PyPTO && ctx->GetEnableSoftwarePipeline();
  if (!fixed && planner != MemoryPlanner::PtoAS) return func;
  auto scheduled = fixed ? LowerSoftwarePipeline(func) : func;
  if (fixed) {
    const auto* spec = PassContext::CurrentBackend()->GetExtension<backend::AscendLocalSoftwarePipelineSpec>();
    if (!spec || !spec->supports_continuous_ring) return scheduled;
  }

  // Keep existing explicit prefetch schedules. A pipeline declined by that
  // planner may still rotate local transfers without moving a single GM access.
  PinnedAllocCollector pinned(ctx->GetBackendHandler(), fixed);
  pinned.VisitStmt(scheduled->body_);
  auto bind = [&](bool share_l0) -> FunctionPtr {
    SlotBindingMutator mutator(fixed, share_l0);
    mutator.SeedCommittedBytes(pinned.BytesPerSpace());
    if (fixed) mutator.scratch = pinned.scratch;
    auto new_body = mutator.VisitStmt(scheduled->body_);
    if (mutator.NeedsConservativePlan()) return nullptr;
    if (!mutator.changed) return scheduled;
    auto new_func = MutableCopy(scheduled);
    new_func->body_ = new_body;
    return new_func;
  };
  // A partial cycle, mismatched signature or non-slotted user prevents
  // sharing. Retry once from the original IR with all reservations intact.
  if (auto planned = bind(fixed && pinned.known_l0)) return planned;
  return bind(false);
}

}  // namespace

namespace pass {

Pass LowerPipelineToSlots() {
  return CreateFunctionPass(TransformLowerPipelineToSlots, "LowerPipelineToSlots",
                            kLowerPipelineToSlotsProperties);
}

}  // namespace pass
}  // namespace ir
}  // namespace pypto
