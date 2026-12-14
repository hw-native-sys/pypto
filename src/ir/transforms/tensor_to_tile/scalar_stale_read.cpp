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
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/core/error.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/result_alias_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/tensor_to_tile/internal.h"
#include "src/ir/transforms/utils/var_value_collector.h"

namespace pypto::ir::tensor_to_tile {
namespace {

struct Address {
  const Var* root;
  ExprPtr offset;  // Bytes from the GM descriptor's origin.
  bool operator==(const Address& other) const {
    return root == other.root && structural_equal(offset, other.offset);
  }
};

struct AddressHash {
  size_t operator()(const Address& address) const {
    return std::hash<const Var*>{}(address.root) ^ structural_hash(address.offset);
  }
};

class AccessSites : public IRVisitor {
 public:
  std::vector<CallPtr> writes;
  bool has_cached_read = false;
  bool has_dcci = false;

 private:
  void VisitExpr_(const CallPtr& call) override {
    if (op_predicates::IsDCacheBypassWrite(call)) writes.push_back(call);
    has_dcci |= IsOp(call, "system.cacheinvalid");
    if (IsOp(call, "tensor.read") && !op_predicates::IsDCacheBypassRead(call)) has_cached_read = true;
    IRVisitor::VisitExpr_(call);
  }
  void VisitExpr_(const IterArgPtr&) override {}
  void VisitStmt_(const SimtScopeStmtPtr&) override {}
};

// A write returns the destination descriptor. Propagate this identity through
// both branch yields and loop back edges, but never guess between different
// incoming descriptors. Windows retain their displacement from the parent.
class Addresses : public VarValueCollector {
 public:
  explicit Addresses(const FunctionPtr& func) {
    VisitStmt(func->body_);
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
    for (const auto& [var, view] : windows_) {
      auto parent = AsVarLike(view->args_[0]);
      if (parent) {
        origins_[var] = At(parent.get(), ComputeViewByteOffset(view, parent->GetType()));
      }
    }
  }

  [[nodiscard]] std::optional<Address> Location(const CallPtr& call, size_t index_arg = 1) const {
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

 private:
  const Var* Root(const Var* base) const {
    auto it = roots_.find(base);
    return it != roots_.end() && it->second ? it->second : base;
  }

  Address At(const Var* base, ExprPtr offset) const {
    auto* root = Root(base);
    auto window = origins_.find(root);
    if (window == origins_.end()) return {root, std::move(offset)};
    return {window->second.root, AddByteOffsets(window->second.offset, offset)};
  }

  void VisitStmt_(const AssignStmtPtr& op) override {
    if (!AsTensorTypeLike(op->var_->GetType())) return;
    auto source = op->value_;
    if (auto call = As<Call>(source)) {
      if (IsWindowTensorView(call)) {
        windows_.emplace_back(op->var_.get(), call);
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
  std::vector<std::pair<const Var*, CallPtr>> windows_;
  std::unordered_map<const Var*, const Var*> roots_;
  std::unordered_map<const Var*, Address> origins_;
};

// Each region summarizes its effect on a single element. A path with a null
// source inherits that source from the incoming cache state. Keeping one
// witness per transition bounds the summary independently of the kernel size.
enum class Stage { Empty, Cached, Stale, InvalidatingCached, InvalidatingStale };
enum class Exit { Next, Break, Continue, Return, Hazard };
struct Path {
  Stage from;
  Stage to;
  Exit exit = Exit::Next;
  const Call* read = nullptr;
  const Call* write = nullptr;
  const Call* hazard = nullptr;

  // Source locations witness a transition but do not change its behavior.
  bool operator==(const Path& other) const {
    return from == other.from && to == other.to && exit == other.exit;
  }
};
using Effect = std::vector<Path>;
const Effect kIdentity{{Stage::Empty, Stage::Empty},
                       {Stage::Cached, Stage::Cached},
                       {Stage::Stale, Stage::Stale},
                       {Stage::InvalidatingCached, Stage::InvalidatingCached},
                       {Stage::InvalidatingStale, Stage::InvalidatingStale}};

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
      Add(paths, q);
    }
  }
  return paths;
}

enum class Action { Read, Write, CachedStore, Reset, Invalidate, Fence };
Effect Access(Action op, const Call* site = nullptr) {
  auto paths = kIdentity;
  for (auto& p : paths) {
    const bool stale = p.from == Stage::Stale || p.from == Stage::InvalidatingStale;
    switch (op) {
      case Action::Read:
        if (stale) {
          p.exit = Exit::Hazard;
          p.hazard = site;
        } else {
          p.to = Stage::Cached;
          p.read = site;
        }
        break;
      case Action::Write:
        if (p.from != Stage::Empty) {
          p.to = p.from == Stage::InvalidatingCached || p.from == Stage::InvalidatingStale
                     ? Stage::InvalidatingStale
                     : Stage::Stale;
          p.write = site;
        }
        break;
      case Action::CachedStore:
        // It refreshes a previously cached element, including a stale one.
        if (p.from != Stage::Empty) p.to = Stage::Cached;
        break;
      case Action::Reset:
        p.to = Stage::Empty;
        break;
      case Action::Invalidate:
        if (p.from != Stage::Empty) p.to = stale ? Stage::InvalidatingStale : Stage::InvalidatingCached;
        break;
      case Action::Fence:
        if (p.from == Stage::InvalidatingCached || p.from == Stage::InvalidatingStale) p.to = Stage::Empty;
        break;
    }
  }
  return paths;
}

void Consume(Effect& effect, Exit exit) {
  for (auto& p : effect) {
    if (p.exit == exit) p.exit = Exit::Next;
  }
}

Effect Loop(const Effect& body, std::optional<int64_t> trips) {
  // Break/return/hazard outcomes absorb subsequent compositions automatically.
  auto repeat = body;
  Effect result = body;  // The caller has already excluded zero-trip counted loops.
  if (trips) {
    for (auto remaining = *trips - 1; remaining > 0; remaining /= 2) {
      if (remaining % 2) result = Then(result, repeat);
      if (remaining > 1) repeat = Then(repeat, repeat);
    }
  } else {
    // Reflexive transitive closure over five cache states. Every reachable
    // outcome has a simple path of at most five edges (including an exit).
    repeat = Either(kIdentity, repeat);
    for (int reach = 1; reach < 5; reach *= 2) repeat = Then(repeat, repeat);
    result = Either(kIdentity, Then(result, repeat));
  }
  Consume(result, Exit::Break);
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
  Checker(const Addresses& addresses, bool has_dcci) : addresses_(addresses), has_dcci_(has_dcci) {}

  void Run(const FunctionPtr& func, const std::vector<CallPtr>& writes) {
    for (const auto& write : writes) {
      if (auto key = addresses_.Location(write)) targets_.try_emplace(*key, targets_.size());
    }
    Check(func);
    // Grouping ignores source spans. Replay one failing address to recover
    // all three locations from the same path, even after a group split.
    if (failed_) {
      Checker focused(addresses_, has_dcci_);
      focused.targets_.emplace(*keys_[*failed_], 0);
      focused.Check(func);
    }
  }

 private:
  void Check(const FunctionPtr& func) {
    keys_.resize(targets_.size());
    seen_.resize(targets_.size());
    for (const auto& [key, id] : targets_) keys_[id] = &key;
    VisitStmt(func->body_);
    Report(region_);
  }

  void Report(const Region& region) {
    for (const auto& group : region.groups) {
      for (const auto& p : group.effect) {
        if (p.from != Stage::Empty || p.exit != Exit::Hazard) continue;
        if (keys_.size() > 1) {
          size_t id = *std::min_element(group.ids.begin(), group.ids.end());
          failed_ = std::min(failed_.value_or(id), id);
          break;
        }
        const std::string message =
            "Cached scalar read of '" + keys_.front()->root->name_hint_ +
            "' may read a stale value. The cached read at " + p.read->span_.to_string() +
            " may retain a DCache copy after the DCACHE_BYPASS write at " + p.write->span_.to_string() +
            ". Remove bypass for private data, or use DCACHE_BYPASS consistently for a shared flag and "
            "fence dependent accesses. If mixing policies, invalidate at the same address and fence before "
            "the next cached read. "
            "A fence alone cannot invalidate it.";
        throw VerificationError(
            p.hazard->span_.to_string() + ": " + message,
            {{DiagnosticSeverity::Error, "ScalarStaleRead", 1, message, p.hazard->span_}});
      }
    }
  }

  Region Block(const ControlFlowBodyPtr& body) {
    auto outer = std::exchange(region_, Region{});
    VisitControlFlowBody(body);
    return std::exchange(region_, std::move(outer));
  }

  void VisitStmt(const StmtPtr& stmt) override {
    for (const auto* var : var_collectors::CollectStmtDefinedVars(stmt)) definitions_[var] = loops_.size();
    IRVisitor::VisitStmt(stmt);
  }

  void VisitExpr_(const CallPtr& call) override {
    IRVisitor::VisitExpr_(call);
    if (As<GlobalVar>(call->op_)) {
      region_.Append(Access(Action::Reset));
      return;
    }
    if (IsOp(call, "system.fence")) {
      if (has_dcci_) region_.Append(Access(Action::Fence));
      return;
    }
    const bool invalidate = IsOp(call, "system.cacheinvalid");
    if (invalidate && call->args_.empty()) {
      region_.Append(Access(Action::Invalidate));
      return;
    }
    if (!invalidate && ((!IsOp(call, "tensor.read") && !IsOp(call, "tensor.write")) ||
                        op_predicates::IsDCacheBypassRead(call))) {
      return;
    }
    // Region maintenance covers only the line containing its base. GM
    // descriptors need not be line-aligned, so proximity cannot prove coverage.
    auto key = addresses_.Location(call, invalidate ? 2 : 1);
    if (!key) return;
    auto it = targets_.find(*key);
    if (it == targets_.end()) return;
    auto id = it->second;
    if (!seen_[id]) {
      seen_[id] = true;
      // The innermost loop defining any address operand can change the
      // location on its back edge. Reset this id there once, leaving inner
      // loops free to detect a repeated access to the same element.
      var_collectors::VarDefUseCollector uses;
      uses.VisitExpr(key->offset);
      auto depth = definitions_[key->root];
      for (auto* var : uses.var_uses) depth = std::max(depth, definitions_[var]);
      if (depth) loops_[depth - 1].Apply(id, Access(Action::Reset));
    }
    const auto action = invalidate                                 ? Action::Invalidate
                        : IsOp(call, "tensor.read")                ? Action::Read
                        : op_predicates::IsDCacheBypassWrite(call) ? Action::Write
                                                                   : Action::CachedStore;
    region_.Apply(id, Access(action, call.get()));
  }

  void VisitExpr_(const IterArgPtr&) override {}
  void VisitStmt_(const SimtScopeStmtPtr&) override {}
  void VisitStmt_(const SplitAivScopeStmtPtr& op) override {
    auto outside = std::exchange(region_, Region{});
    VisitStmt(op->body_);
    Report(region_);
    region_ = std::move(outside);
  }
  void VisitStmt_(const InlineStmtPtr&) override { region_.Append(Access(Action::Reset)); }
  void Terminate(Exit exit) {
    auto effect = kIdentity;
    for (auto& path : effect) path.exit = exit;
    region_.Append(effect);
  }
  void VisitStmt_(const ReturnStmtPtr& op) override {
    IRVisitor::VisitStmt_(op);
    Terminate(Exit::Return);
  }
  void VisitStmt_(const BreakStmtPtr&) override { Terminate(Exit::Break); }
  void VisitStmt_(const ContinueStmtPtr&) override { Terminate(Exit::Continue); }
  void VisitStmt_(const IfStmtPtr& op) override {
    VisitExpr(op->condition_);
    auto branch = Block(op->then_body_);
    branch.Merge(op->HasElse() ? Block(op->else_body_) : Region{}, true);
    region_.Merge(std::move(branch));
  }

  void VisitLoopStmt_(const LoopStmtPtr& loop) override {
    auto counted = As<ForStmt>(loop);
    auto conditional = As<WhileStmt>(loop);
    auto trips = counted ? transform_utils::EvalConstTripCount(counted) : std::nullopt;
    if (counted) {
      VisitExpr(counted->start_);
      VisitExpr(counted->stop_);
      VisitExpr(counted->step_);
    }
    for (const auto& arg : loop->iter_args_) VisitExpr(arg->initValue_);
    if (trips && *trips == 0) return;
    loops_.emplace_back();
    if (counted) definitions_[counted->loop_var_.get()] = loops_.size();
    for (const auto& arg : loop->iter_args_) definitions_[arg.get()] = loops_.size();
    Region condition;
    if (conditional) {
      std::swap(region_, condition);
      VisitExpr(conditional->condition_);
      std::swap(region_, condition);
    }
    auto body = Block(loop->body_);
    auto entry = std::move(loops_.back());
    loops_.pop_back();
    body.Map([](Effect effect) {
      Consume(effect, Exit::Continue);
      return effect;
    });
    if (conditional) {
      entry.Merge(std::move(condition));
      region_.Merge(entry);
      body.Merge(std::move(entry));
    } else {
      entry.Merge(std::move(body));
      body = std::move(entry);
    }
    body.Map([&](const Effect& effect) { return Loop(effect, trips); });
    region_.Merge(std::move(body));
  }

  const Addresses& addresses_;
  bool has_dcci_;
  std::unordered_map<Address, size_t, AddressHash> targets_;
  std::vector<const Address*> keys_;
  std::optional<size_t> failed_;
  std::vector<bool> seen_;
  std::vector<Region> loops_;
  std::unordered_map<const Var*, size_t> definitions_;
  Region region_;
};
}  // namespace

void VerifyScalarStaleReads(const FunctionPtr& func) {
  AccessSites sites;
  sites.VisitStmt(func->body_);
  if (sites.writes.empty() || !sites.has_cached_read) return;
  const Addresses addresses(func);
  Checker(addresses, sites.has_dcci).Run(func, sites.writes);
}
}  // namespace pypto::ir::tensor_to_tile
