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

#include "src/ir/transforms/scalar_stale_read.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/result_alias_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/utils/var_value_collector.h"

namespace pypto::ir::pass {
namespace {

struct Address {
  const Var* root;
  ExprPtr offset;  // Interned byte displacement from the root descriptor.
  bool operator==(const Address& other) const { return root == other.root && offset == other.offset; }
};

struct AddressHash {
  size_t operator()(const Address& address) const {
    return std::hash<const Var*>{}(address.root) ^ std::hash<const Expr*>{}(address.offset.get());
  }
};

// A write returns the destination descriptor. Propagate this identity through
// both branch yields and loop back edges, but never guess between different
// incoming descriptors. Windows retain their displacement from the parent.
class KernelFacts : public VarValueCollector {
 public:
  void Collect(const StmtPtr& body) {
    VisitStmt(body);
    roots_ = CommonOrigins<const Var*>([](const TypePtr& type) { return AsTensorTypeLike(type); },
                                       [&](const ExprPtr& expr) -> std::pair<const Var*, const Var*> {
                                         auto* var = AsVarLike(expr).get();
                                         if (values.count(var)) return {var, nullptr};
                                         return {nullptr, var};
                                       });
    // A join may have no common origin. Its own descriptor still names
    // the same bytes as a subsequent write result, regardless of the path.
    for (const auto& [var, source] : aliases_) {
      if (!roots_[var]) roots_[var] = Root(source);
    }
    // Compare the actual origins of independently constructed windows at
    // joins. Process definitions in order so nested windows see prior joins.
    for (const auto& [var, view] : descriptors_) {
      if (view) {
        if (auto parent = AsVarLike(view->args_[0])) {
          origins_[var] = At(parent.get(), ComputeViewByteOffset(view, parent->GetType()));
        }
      } else if (!roots_[var]) {
        const auto& incoming = values.at(var);
        auto left = AsVarLike(incoming[0]);
        auto right = AsVarLike(incoming[1]);
        if (!left || !right) continue;
        auto origin = At(left.get(), MakeZeroByteOffset());
        if (origin == At(right.get(), MakeZeroByteOffset())) origins_[var] = origin;
      }
    }
  }

  [[nodiscard]] std::optional<Address> Location(const CallPtr& call, size_t index_arg) {
    if (call->args_.size() <= index_arg) return std::nullopt;
    auto base = AsVarLike(call->args_[0]);
    auto indices = As<MakeTuple>(call->args_[index_arg]);
    auto type = AsTensorTypeLike(call->args_[0]->GetType());
    if (!base || !indices || !type || type->dtype_.GetBit() % 8 ||
        indices->elements_.size() != type->shape_.size()) {
      return std::nullopt;
    }
    return At(base.get(),
              SliceElementOffsetToBytes(TensorElementOffset(type, indices), type->dtype_, call->span_));
  }

  [[nodiscard]] size_t VaryingDepth(const Address& key) const {
    return std::max(Depth(key.root), Depth(key.offset.get()));
  }

  std::unordered_set<const Var*> lanes;

  // CtrlFlowTransform carries the break flag as a boolean. If every arm
  // yields the terminating value, the condition cannot be entered again.
  [[nodiscard]] bool ExitsAfterOneIteration(const WhileStmtPtr& loop) const {
    auto negated = As<Not>(loop->condition_);
    auto flag = As<IterArg>(negated ? negated->operand_ : loop->condition_);
    if (!flag ||
        std::find(loop->iter_args_.begin(), loop->iter_args_.end(), flag) == loop->iter_args_.end()) {
      return false;
    }
    auto terminates = [&](const ExprPtr& expr) {
      auto value = As<ConstBool>(expr);
      return value && value->value_ == static_cast<bool>(negated);
    };
    const auto& next = values.at(flag.get()).back();
    if (terminates(next)) return true;
    auto it = values.find(AsVarLike(next).get());
    return it != values.end() && std::all_of(it->second.begin(), it->second.end(), terminates);
  }

 private:
  const Var* Root(const Var* base) const {
    auto it = roots_.find(base);
    return it != roots_.end() && it->second ? it->second : base;
  }

  size_t Depth(const Expr* expr) const {
    auto it = depths_.find(expr);
    return it == depths_.end() ? 0 : it->second;
  }

  // Each typed arithmetic node is keyed by its canonical children. Caching
  // by owning pointer also keeps temporary byte offsets alive. Thus adding
  // a window never rehashes or compares its entire chain of parents.
  ExprPtr Intern(const ExprPtr& expr) {
    auto known = canonical_.find(expr);
    if (known != canonical_.end()) return known->second;
    ExprPtr lhs;
    ExprPtr rhs;
    int64_t value = 0;
    if (auto binary = As<BinaryExpr>(expr)) {
      lhs = Intern(binary->left_);
      rhs = Intern(binary->right_);
    } else if (auto unary = As<UnaryExpr>(expr)) {
      lhs = Intern(unary->operand_);
    } else if (auto integer = As<ConstInt>(expr)) {
      value = integer->value_;
    } else {
      // Variables keep their SSA identity. A load or opaque call may
      // produce a different index on every iteration.
      if (!AsVarLike(expr)) depths_[expr.get()] = depth_;
      canonical_.emplace(expr, expr);
      return expr;
    }
    auto key = std::make_tuple(expr->GetKind(), GetScalarDtype(expr).Code(), value, lhs, rhs);
    auto [it, inserted] = offsets_.try_emplace(std::move(key), expr);
    if (inserted) depths_[expr.get()] = std::max(Depth(lhs.get()), Depth(rhs.get()));
    canonical_.emplace(expr, it->second);
    return it->second;
  }

  Address At(const Var* base, const ExprPtr& offset) {
    auto* root = Root(base);
    auto window = origins_.find(root);
    if (window == origins_.end()) return {root, Intern(offset)};
    return {window->second.root, Intern(AddByteOffsets(window->second.offset, offset))};
  }

  void VisitStmt(const StmtPtr& stmt) override {
    for (auto* var : var_collectors::CollectStmtDefinedVars(stmt)) depths_[var] = depth_;
    IRVisitor::VisitStmt(stmt);
  }

  void VisitLoopStmt_(const LoopStmtPtr& loop) override {
    ++depth_;
    if (auto counted = As<ForStmt>(loop)) depths_[counted->loop_var_.get()] = depth_;
    for (const auto& arg : loop->iter_args_) depths_[arg.get()] = depth_;
    VarValueCollector::VisitLoopStmt_(loop);
    --depth_;
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    VarValueCollector::VisitStmt_(op);
    for (const auto& var : op->return_vars_) {
      if (var && AsTensorTypeLike(var->GetType())) descriptors_.emplace_back(var.get(), nullptr);
    }
  }

  void VisitStmt_(const AssignStmtPtr& op) override {
    // Pure arithmetic varies only with its operands, even when the index
    // expression itself is bound inside the loop.
    if (As<ScalarType>(op->var_->GetType())) {
      if (IsOp(As<Call>(op->value_), "tile.get_subblock_idx")) {
        lanes.insert(op->var_.get());
        depths_[op->var_.get()] = 0;
      } else {
        depths_[op->var_.get()] = Depth(Intern(op->value_).get());
      }
      return;
    }
    if (!AsTensorTypeLike(op->var_->GetType())) return;
    auto source = op->value_;
    if (auto call = As<Call>(source)) {
      if (IsWindowTensorView(call)) {
        descriptors_.emplace_back(op->var_.get(), call);
        return;
      }
      if (IsOp(call, "tensor.reshape") || IsOp(call, "tensor.view")) {
        source = call->args_[0];
      } else if (auto index = ResultAliasedArgIndex(call)) {
        source = call->args_[*index];
      }
    }
    // A fresh descriptor (including a window) seeds its own alias chain.
    if (auto var = AsVarLike(source)) {
      values[op->var_.get()].push_back(source);
      aliases_.emplace_back(op->var_.get(), var.get());
    }
  }
  void VisitExpr_(const IterArgPtr&) override {}
  void VisitStmt_(const SimtScopeStmtPtr&) override {}

  std::vector<std::pair<const Var*, const Var*>> aliases_;
  // A null view denotes a join of two descriptors.
  std::vector<std::pair<const Var*, CallPtr>> descriptors_;
  std::unordered_map<const Var*, const Var*> roots_;
  std::unordered_map<const Var*, Address> origins_;
  size_t depth_ = 0;
  std::unordered_map<const Expr*, size_t> depths_;
  std::unordered_map<ExprPtr, ExprPtr> canonical_;
  std::map<std::tuple<ObjectKind, uint8_t, int64_t, ExprPtr, ExprPtr>, ExprPtr> offsets_;
};

// Each region summarizes its effect on a single element. A path with a null
// source inherits that source from the incoming cache state. Keeping one
// witness per transition bounds the summary independently of the kernel size.
enum class Stage {
  Empty,
  Cached,
  Dirty,
  Stale,
  FencedStale,
  AcquireFencedStale,
  InvalidatingCached,
  InvalidatingDirty,
  InvalidatingStale,
  InvalidatingFencedStale,
  InvalidatingAcquireFencedStale,
  Count,
};
constexpr int kNumStages = static_cast<int>(Stage::Count);
enum class Exit { Next, Return, StaleRead, DirtyBypassRead, DirtyBypassWrite };
struct Path {
  Stage from;
  Stage to;
  Exit exit = Exit::Next;
  const Call* read = nullptr;
  const Call* write = nullptr;
  const Call* dirty = nullptr;
  const Call* hazard = nullptr;

  // Source locations witness a transition but do not change its behavior.
  bool operator==(const Path& other) const {
    return from == other.from && to == other.to && exit == other.exit;
  }
};
using Effect = std::vector<Path>;
const Effect kIdentity{{Stage::Empty, Stage::Empty},
                       {Stage::Cached, Stage::Cached},
                       {Stage::Dirty, Stage::Dirty},
                       {Stage::Stale, Stage::Stale},
                       {Stage::FencedStale, Stage::FencedStale},
                       {Stage::AcquireFencedStale, Stage::AcquireFencedStale},
                       {Stage::InvalidatingCached, Stage::InvalidatingCached},
                       {Stage::InvalidatingDirty, Stage::InvalidatingDirty},
                       {Stage::InvalidatingStale, Stage::InvalidatingStale},
                       {Stage::InvalidatingFencedStale, Stage::InvalidatingFencedStale},
                       {Stage::InvalidatingAcquireFencedStale, Stage::InvalidatingAcquireFencedStale}};

void Add(Effect& effect, const Path& incoming) {
  if (std::find(effect.begin(), effect.end(), incoming) == effect.end()) {
    effect.push_back(incoming);
  }
}
Effect Either(const Effect& left, const Effect& right) {
  auto paths = left;
  for (const auto& p : right) Add(paths, p);
  return paths;
}
Effect Then(const Effect& left, const Effect& right) {
  Effect paths;
  for (const auto& p : left) {
    if (p.exit != Exit::Next) {
      Add(paths, p);
      continue;
    }
    for (auto q : right) {
      if (q.from != p.to) continue;
      q.from = p.from;
      if (!q.read) q.read = p.read;
      if (!q.write) q.write = p.write;
      if (!q.dirty) q.dirty = p.dirty;
      Add(paths, q);
    }
  }
  return paths;
}

enum class Action {
  Read,
  BypassRead,
  BypassWrite,
  CachedStore,
  Reset,
  Invalidate,
  WholeInvalidate,
  AcquireBarrier,
  Fence
};
Effect Access(Action op, const Call* site = nullptr) {
  auto paths = kIdentity;
  for (auto& p : paths) {
    const bool acquire_fenced_stale =
        p.from == Stage::AcquireFencedStale || p.from == Stage::InvalidatingAcquireFencedStale;
    const bool invalidating_fenced_stale =
        p.from == Stage::InvalidatingFencedStale || p.from == Stage::InvalidatingAcquireFencedStale;
    const bool fenced_stale =
        p.from == Stage::FencedStale || acquire_fenced_stale || invalidating_fenced_stale;
    const bool stale = p.from == Stage::Stale || p.from == Stage::InvalidatingStale || fenced_stale;
    const bool dirty = p.from == Stage::Dirty || p.from == Stage::InvalidatingDirty;
    switch (op) {
      case Action::Read:
        if (stale) {
          p.to = Stage::Empty;
          p.exit = Exit::StaleRead;
          p.hazard = site;
        } else if (dirty) {
          // Reading a dirty element hits the dirty DCache copy without cleaning it.
          // Mirrors InvalidatingCached -> Cached: a cached access between cacheinvalid
          // and fence breaks the atomic clean+fence completion pair.
          p.to = Stage::Dirty;
        } else {
          p.to = Stage::Cached;
          p.read = site;
        }
        break;
      case Action::BypassRead:
        if (dirty) {
          p.to = Stage::Empty;
          p.exit = Exit::DirtyBypassRead;
          p.hazard = site;
        }
        break;
      case Action::BypassWrite:
        if (dirty) {
          p.to = Stage::Empty;
          p.exit = Exit::DirtyBypassWrite;
          p.hazard = site;
        } else if (p.from != Stage::Empty) {
          p.to = p.from == Stage::InvalidatingCached || p.from == Stage::InvalidatingStale ||
                         invalidating_fenced_stale
                     ? Stage::InvalidatingStale
                     : Stage::Stale;
          p.write = site;
        }
        break;
      case Action::CachedStore:
        // A cached store leaves the element dirty in DCache, refreshing any stale copy.
        p.to = Stage::Dirty;
        p.dirty = site;
        break;
      case Action::Reset:
        p.to = Stage::Empty;
        break;
      case Action::Invalidate:
      case Action::WholeInvalidate:
        if (p.from == Stage::Cached || p.from == Stage::InvalidatingCached) {
          p.to = Stage::InvalidatingCached;
        } else if (dirty) {
          p.to = Stage::InvalidatingDirty;
        } else if (op == Action::WholeInvalidate && acquire_fenced_stale) {
          // A DCACHE_BYPASS store already drained by `system.fence()` before an
          // acquire barrier (`syncall`, `wait`, or GET `wait_event`) is visible in GM;
          // the barrier's untagged whole-GM acquire invalidate drops any stale clean
          // copy before a subsequent cached load.
          p.to = Stage::Empty;
        } else if (acquire_fenced_stale) {
          // Preserve the acquire-barrier fact across a region invalidate so a later
          // whole-GM acquire or fence can still complete monotonically.
          p.to = Stage::InvalidatingAcquireFencedStale;
        } else if (fenced_stale) {
          p.to = Stage::InvalidatingFencedStale;
        } else if (stale) {
          p.to = Stage::InvalidatingStale;
        }
        break;
      case Action::AcquireBarrier:
        if (p.from == Stage::FencedStale) {
          p.to = Stage::AcquireFencedStale;
        } else if (p.from == Stage::InvalidatingFencedStale) {
          p.to = Stage::InvalidatingAcquireFencedStale;
        }
        break;
      case Action::Fence:
        if (p.from == Stage::InvalidatingCached || p.from == Stage::InvalidatingDirty ||
            p.from == Stage::InvalidatingStale || invalidating_fenced_stale) {
          p.to = Stage::Empty;
        } else if (p.from == Stage::Stale) {
          p.to = Stage::FencedStale;
        }
        break;
    }
  }
  return paths;
}

Effect Loop(const Effect& body, std::optional<int64_t> trips) {
  auto repeat = body;
  Effect result = body;  // The caller has already excluded zero-trip counted loops.
  if (trips) {
    for (auto remaining = *trips - 1; remaining > 0; remaining /= 2) {
      if (remaining % 2) result = Then(result, repeat);
      if (remaining > 1) repeat = Then(repeat, repeat);
    }
  } else {
    // Reflexive transitive closure over all cache states. Every reachable
    // outcome has a simple path of at most kNumStages edges (including an exit).
    repeat = Either(kIdentity, repeat);
    for (int reach = 1; reach < kNumStages; reach *= 2) repeat = Then(repeat, repeat);
    result = Either(kIdentity, Then(result, repeat));
  }
  return result;
}

// Addresses with the same transition relation share a group. Its size can
// grow with the kernel, but the number of relations depends only on Stage
// and Exit. Fences, whole-cache operations and loops act once per group.
// Merge enumerates only the smaller region, and coalesces equal groups
// small-to-large. This bounds total hash-set work by O(N log N).
struct Region {
  using Ids = std::unordered_set<size_t>;
  struct Group {
    Effect effect;
    Ids ids;
  };

  Effect other = kIdentity;
  std::vector<Group> groups;

  void Insert(Effect effect, Ids ids) {
    if (ids.empty()) return;
    for (auto& group : groups) {
      if (!std::is_permutation(effect.begin(), effect.end(), group.effect.begin(), group.effect.end())) {
        continue;
      }
      if (group.ids.size() < ids.size()) group.ids.swap(ids);
      group.ids.insert(ids.begin(), ids.end());
      return;
    }
    groups.push_back({std::move(effect), std::move(ids)});
  }

  Effect Take(size_t id) {
    for (auto it = groups.begin(); it != groups.end(); ++it) {
      if (!it->ids.erase(id)) continue;
      auto effect = it->effect;
      if (it->ids.empty()) groups.erase(it);
      return effect;
    }
    return other;
  }

  void Apply(size_t id, const Effect& effect) { Insert(Then(Take(id), effect), {id}); }

  template <typename Transform>
  void Map(Transform transform) {
    auto old = std::exchange(groups, {});
    for (auto& group : old) Insert(transform(group.effect), std::move(group.ids));
    other = transform(other);
  }

  void Append(const Effect& effect) {
    Map([&](const Effect& before) { return Then(before, effect); });
  }

  [[nodiscard]] size_t Size() const {
    size_t size = 0;
    for (const auto& group : groups) size += group.ids.size();
    return size;
  }

  void Merge(Region rhs, bool branch = false) {
    const bool swapped = Size() < rhs.Size();
    if (swapped) std::swap(*this, rhs);
    auto combine = [&](const Effect& a, const Effect& b) {
      if (branch) return Either(a, b);
      return swapped ? Then(b, a) : Then(a, b);
    };
    Region result;
    for (const auto& group : rhs.groups) {
      for (size_t id : group.ids) result.Insert(combine(Take(id), group.effect), {id});
    }
    // Remaining addresses see the smaller region's default on every path.
    for (auto& group : groups) result.Insert(combine(group.effect, rhs.other), std::move(group.ids));
    result.other = combine(other, rhs.other);
    *this = std::move(result);
  }
};

class Checker : public IRVisitor {
 public:
  Checker(KernelFacts& facts, int lane, const AcquireBarrierPredicate& is_acquire_barrier)
      : facts_(facts), lane_(lane), is_acquire_barrier_(is_acquire_barrier) {}

  void Run(const StmtPtr& body, const Address* focus = nullptr) {
    focus_ = focus;
    VisitStmt(body);
    Report();
    // Groups share transitions, not source spans. Replay just one failing
    // address to recover the sites on a single path.
    if (failed_) Checker(facts_, lane_, is_acquire_barrier_).Run(body, keys_[*failed_]);
  }

 private:
  void Report() {
    for (const auto& group : region_.groups) {
      for (const auto& p : group.effect) {
        if (p.from != Stage::Empty || p.exit == Exit::Next || p.exit == Exit::Return) continue;
        if (keys_.size() > 1) {
          size_t id = *std::min_element(group.ids.begin(), group.ids.end());
          failed_ = std::min(failed_.value_or(id), id);
          break;
        }
        INTERNAL_CHECK(p.hazard != nullptr) << "Hazard transition missing triggering access";
        const std::string& name = keys_.front()->root->name_hint_;
        std::string message;
        std::string rule = "ScalarStaleRead";
        int code = 1;
        switch (p.exit) {
          case Exit::StaleRead:
            INTERNAL_CHECK(p.read != nullptr && p.write != nullptr) << "StaleRead missing witnesses";
            message =
                "Cached scalar read of '" + name + "' may read a stale value. The cached read at " +
                p.read->span_.to_string() + " may retain a DCache copy after the DCACHE_BYPASS write at " +
                p.write->span_.to_string() +
                ". Remove bypass for private data, or use DCACHE_BYPASS consistently for a shared flag and "
                "fence dependent accesses. If mixing policies, invalidate at the same address and fence "
                "before "
                "the next cached read. "
                "A fence alone cannot invalidate it.";
            break;
          case Exit::DirtyBypassRead:
            INTERNAL_CHECK(p.dirty != nullptr) << "DirtyBypassRead missing dirty write witness";
            code = 2;
            message =
                "DCACHE_BYPASS scalar read of '" + name +
                "' may read a stale GM value. The cached write at " + p.dirty->span_.to_string() +
                " may still be dirty in DCache. Remove bypass for private data, or use DCACHE_BYPASS "
                "consistently for a shared flag and fence dependent accesses. If mixing policies, clean "
                "and invalidate at the same address and fence before the DCACHE_BYPASS read. "
                "A fence alone cannot clean DCache.";
            break;
          case Exit::DirtyBypassWrite:
            INTERNAL_CHECK(p.dirty != nullptr) << "DirtyBypassWrite missing dirty write witness";
            rule = "ScalarDirtyBypassWrite";
            message =
                "DCACHE_BYPASS scalar write to '" + name +
                "' may be overwritten by a dirty DCache writeback. The cached write at " +
                p.dirty->span_.to_string() +
                " may remain dirty in DCache and flush to GM later. Remove bypass for private data, or "
                "use DCACHE_BYPASS consistently for a shared flag and fence dependent accesses. If mixing "
                "policies, clean and invalidate at the same address and fence before the DCACHE_BYPASS "
                "write. A fence alone cannot clean DCache.";
            break;
          case Exit::Next:
          case Exit::Return:
            INTERNAL_CHECK(false) << "Unreachable non-hazard exit in Report()";
            break;
        }
        throw VerificationError(
            p.hazard->span_.to_string() + ": " + message,
            {{DiagnosticSeverity::Error, std::move(rule), code, message, p.hazard->span_}});
      }
    }
  }

  Region Block(const ControlFlowBodyPtr& body) {
    auto outer = std::exchange(region_, Region{});
    VisitControlFlowBody(body);
    return std::exchange(region_, std::move(outer));
  }

  void VisitExpr_(const CallPtr& call) override {
    IRVisitor::VisitExpr_(call);
    if (As<GlobalVar>(call->op_)) {
      region_.Append(Access(Action::Reset));
      return;
    }
    if (IsOp(call, "system.fence")) {
      region_.Append(Access(Action::Fence));
      return;
    }
    if (IsOp(call, "system.syncall") || (is_acquire_barrier_ && is_acquire_barrier_(call))) {
      region_.Append(Access(Action::AcquireBarrier));
      return;
    }
    const bool invalidate = IsOp(call, "system.cacheinvalid");
    if (invalidate && call->GetKwarg<bool>("comm_acquire", false)) return;
    if (invalidate && call->args_.empty()) {
      region_.Append(Access(Action::WholeInvalidate));
      return;
    }
    if (!invalidate && !IsOp(call, "tensor.read") && !IsOp(call, "tensor.write")) {
      return;
    }
    // Region maintenance covers only the line containing its base. GM
    // descriptors need not be line-aligned, so proximity cannot prove coverage.
    auto key = facts_.Location(call, invalidate ? 2 : 1);
    if (!key || (focus_ && !(*key == *focus_))) return;
    auto [it, inserted] = targets_.try_emplace(*key, targets_.size());
    auto id = it->second;
    if (inserted) {
      keys_.push_back(&it->first);
      // Only reset at the back edge of the loop that varies the address.
      auto depth = facts_.VaryingDepth(*key);
      if (depth) loops_.at(depth - 1).Apply(id, Access(Action::Reset));
    }
    const auto action = invalidate                                 ? Action::Invalidate
                        : op_predicates::IsDCacheBypassRead(call)  ? Action::BypassRead
                        : IsOp(call, "tensor.read")                ? Action::Read
                        : op_predicates::IsDCacheBypassWrite(call) ? Action::BypassWrite
                                                                   : Action::CachedStore;
    region_.Apply(id, Access(action, call.get()));
  }

  void VisitExpr_(const IterArgPtr&) override {}
  void VisitStmt_(const SimtScopeStmtPtr&) override {}
  void VisitStmt_(const InlineStmtPtr&) override { region_.Append(Access(Action::Reset)); }
  void VisitStmt_(const ReturnStmtPtr& op) override {
    IRVisitor::VisitStmt_(op);
    auto effect = kIdentity;
    for (auto& path : effect) {
      path.to = Stage::Empty;
      path.exit = Exit::Return;
    }
    region_.Append(effect);
  }

  // Different split_aiv regions bind different SSA names to the same
  // hardware lane. Resolve their guards consistently within this kernel.
  std::optional<bool> LaneGuard(const ExprPtr& expr) const {
    if (!As<Eq>(expr) && !As<Ne>(expr)) return std::nullopt;
    auto cmp = As<BinaryExpr>(expr);
    auto lhs = cmp->left_;
    auto rhs = cmp->right_;
    if (As<ConstInt>(lhs)) std::swap(lhs, rhs);
    auto value = As<ConstInt>(rhs);
    if (!value || !facts_.lanes.count(AsVarLike(lhs).get())) return std::nullopt;
    return (lane_ == value->value_) == static_cast<bool>(As<Eq>(expr));
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    VisitExpr(op->condition_);
    if (auto known = LaneGuard(op->condition_)) {
      VisitControlFlowBody(*known ? op->then_body_ : op->else_body_);
      return;
    }
    auto branch = Block(op->then_body_);
    branch.Merge(Block(op->else_body_), true);
    region_.Merge(std::move(branch));
  }

  void VisitStmt_(const SeqStmtsPtr& seq) override {
    // Keep the two arms separate while the same SSA predicate is tested.
    // Only straight-line statements can be shared between tests, so nested
    // control flow is still analyzed once.
    const Var* guard = nullptr;
    Region yes, no;
    auto join = [&] {
      if (!guard) return;
      yes.Merge(std::exchange(no, Region{}), true);
      region_.Merge(std::exchange(yes, Region{}));
      guard = nullptr;
    };
    for (const auto& stmt : seq->stmts_) {
      if (guard && (As<AssignStmt>(stmt) || As<EvalStmt>(stmt))) {
        auto outer = std::exchange(region_, Region{});
        VisitStmt(stmt);
        yes.Merge(region_);
        no.Merge(std::exchange(region_, std::move(outer)));
        continue;
      }
      auto branch = As<IfStmt>(stmt);
      auto negated = branch ? As<Not>(branch->condition_) : nullptr;
      auto* key = branch ? AsVarLike(negated ? negated->operand_ : branch->condition_).get() : nullptr;
      if (guard != key) join();
      if (!key) {
        VisitStmt(stmt);
        continue;
      }
      guard = key;
      yes.Merge(Block(negated ? branch->else_body_ : branch->then_body_));
      no.Merge(Block(negated ? branch->then_body_ : branch->else_body_));
    }
    join();
  }

  void VisitLoopStmt_(const LoopStmtPtr& loop) override {
    auto counted = As<ForStmt>(loop);
    auto trips = counted ? transform_utils::EvalConstTripCount(counted) : std::nullopt;
    if (trips && *trips == 0) return;
    if (auto cond = As<WhileStmt>(loop); cond && facts_.ExitsAfterOneIteration(cond)) {
      trips = 1;
    }
    // Scalar loads in loop conditions are already flattened into explicit
    // statements before the loop and on its back edge.
    loops_.emplace_back();
    auto body = Block(loop->body_);
    auto iteration = std::move(loops_.back());
    loops_.pop_back();
    iteration.Merge(std::move(body));
    iteration.Map([&](const Effect& effect) { return Loop(effect, trips); });
    region_.Merge(std::move(iteration));
  }

  KernelFacts& facts_;
  int lane_;
  const AcquireBarrierPredicate& is_acquire_barrier_;
  const Address* focus_ = nullptr;
  std::unordered_map<Address, size_t, AddressHash> targets_;
  std::vector<const Address*> keys_;
  std::optional<size_t> failed_;
  std::vector<Region> loops_;
  Region region_;
};
}  // namespace

void VerifyScalarStaleReads(const StmtPtr& body, const AcquireBarrierPredicate& is_acquire_barrier) {
  KernelFacts facts;
  facts.Collect(body);
  Checker(facts, 0, is_acquire_barrier).Run(body);
  if (!facts.lanes.empty()) Checker(facts, 1, is_acquire_barrier).Run(body);
}
}  // namespace pypto::ir::pass
