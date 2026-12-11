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

// Summarize control flow once per region to keep nested loops independent of their trip count.
// Each element has a fixed-size set of cache transitions. With N IR nodes and K distinct
// bypass-written elements, a broad cache operation or control-flow join can affect all K
// summaries, giving O(N*K) worst-case transfer work. Ordinary accesses update one summary.
// This keeps diagnostics precise across branches and loops without building a general memory SSA.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/core/error.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/buffer_root_collector.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "src/ir/transforms/tensor_to_tile/internal.h"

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
};
using Effect = std::vector<Path>;
const Effect kIdentity{{Stage::Empty, Stage::Empty},
                       {Stage::Cached, Stage::Cached},
                       {Stage::Stale, Stage::Stale},
                       {Stage::InvalidatingCached, Stage::InvalidatingCached},
                       {Stage::InvalidatingStale, Stage::InvalidatingStale}};

void Add(Effect& effect, const Path& incoming) {
  if (std::none_of(effect.begin(), effect.end(), [&](const Path& p) {
        return p.from == incoming.from && p.exit == incoming.exit && p.to == incoming.to;
      })) {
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

Effect Loop(const Effect& body, std::optional<int64_t> trips, bool varies) {
  // A loop-local subscript may denote a new address on the back edge.
  // Break/return/hazard outcomes absorb subsequent compositions automatically.
  auto repeat = varies ? Then(Access(Action::Reset), body) : body;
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

// Only elements written with bypass need an individual summary. Straight-line
// scalar operations update one entry. Branches operate on their own summaries,
// so a branch touching one flag never copies every incoming cache history.
struct Region {
  std::unordered_map<size_t, Effect> elements;
  Effect other = kIdentity;
  bool identity_default = true;

  const Effect& Get(size_t id) const {
    const auto it = elements.find(id);
    return it == elements.end() ? other : it->second;
  }

  void Merge(Region rhs, bool branch = false) {
    if (!branch && identity_default && elements.empty()) {
      *this = std::move(rhs);
      return;
    }
    if (!branch && rhs.identity_default && rhs.elements.empty()) return;
    auto combine = branch ? Either : Then;
    if (branch || !rhs.identity_default) {
      for (auto& [id, left] : elements) {
        left = combine(left, rhs.Get(id));
      }
    }
    for (auto& [id, right] : rhs.elements) {
      auto [it, added] = elements.try_emplace(id);
      if (added) {
        it->second = combine(other, right);
      } else if (!branch && rhs.identity_default) {
        it->second = Then(it->second, right);
      }
    }
    other = combine(other, rhs.other);
    identity_default &= rhs.identity_default;
  }
};
Region Universal(Effect effect) { return {{}, std::move(effect), false}; }

class Checker : public IRVisitor {
 public:
  Checker(const buffer_root::BufferRootCollector& roots, bool has_dcci)
      : roots_(roots), has_dcci_(has_dcci) {}

  void Run(const FunctionPtr& func, const std::vector<CallPtr>& writes) {
    for (const auto& write : writes) {
      if (auto key = Location(write)) targets_.try_emplace(*key, targets_.size());
    }
    keys_.resize(targets_.size());
    last_definition_.resize(targets_.size());
    for (const auto& [key, id] : targets_) keys_[id] = &key;
    VisitStmt(func->body_);
    Report(region_);
  }

 private:
  std::optional<Address> Location(const CallPtr& call, size_t index_arg = 1) const {
    const auto base = AsVarLike(call->args_[0]);
    const auto indices = As<MakeTuple>(call->args_[index_arg]);
    const auto type = AsTensorTypeLike(call->args_[0]->GetType());
    if (!base || !indices || !type || type->dtype_.GetBit() % 8 ||
        indices->elements_.size() != type->shape_.size()) {
      return std::nullopt;
    }
    auto it = roots_.buffer_roots.find(base.get());
    const auto root = it != roots_.buffer_roots.end() && !roots_.ambiguous_buffer_vars.count(base.get())
                          ? it->second
                          : base.get();
    return Address{root,
                   SliceElementOffsetToBytes(TensorElementOffset(type, indices), type->dtype_, call->span_)};
  }

  void Report(const Region& region) const {
    for (size_t id = 0; id < keys_.size(); ++id) {
      for (const auto& p : region.Get(id)) {
        if (p.from != Stage::Empty || p.exit != Exit::Hazard) continue;
        const std::string message =
            "Cached scalar read of '" + keys_[id]->root->name_hint_ +
            "' may read a stale value. The cached read at " + p.read->span_.to_string() +
            " may retain a DCache copy after the DCACHE_BYPASS write at " + p.write->span_.to_string() +
            ". Remove bypass for private data, or use DCACHE_BYPASS consistently for a shared flag and "
            "fence dependent accesses. When mixing policies, maintain the affected cache line explicitly. "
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
    ++position_;
    for (const auto* var : var_collectors::CollectStmtDefinedVars(stmt)) definitions_[var] = position_;
    if (const auto loop = As<LoopStmt>(stmt)) {
      for (const auto& arg : loop->iter_args_) definitions_[arg.get()] = position_;
      if (const auto counted = As<ForStmt>(loop)) definitions_[counted->loop_var_.get()] = position_;
    }
    IRVisitor::VisitStmt(stmt);
  }

  void VisitExpr_(const CallPtr& call) override {
    IRVisitor::VisitExpr_(call);
    if (As<GlobalVar>(call->op_)) {
      region_.Merge(Universal(Access(Action::Reset)));
      return;
    }
    if (IsOp(call, "system.fence")) {
      if (has_dcci_) region_.Merge(Universal(Access(Action::Fence)));
      return;
    }
    if (IsOp(call, "system.cacheinvalid")) {
      auto maintenance = Universal(Access(Action::Invalidate));
      if (!call->args_.empty()) {
        auto region = Location(call, 2);
        auto offset = region ? As<ConstInt>(region->offset) : nullptr;
        if (region && offset && offset->value_ >= 0) {
          for (const auto& [key, id] : targets_) {
            auto element = As<ConstInt>(key.offset);
            // Unknown descriptors may alias. Only a known separation from the
            // same base proves that two addresses cannot share a 64-byte line.
            if (region->root == key.root && element && element->value_ >= 0 &&
                std::max(offset->value_, element->value_) - std::min(offset->value_, element->value_) >= 64) {
              maintenance.elements.emplace(id, kIdentity);
            }
          }
        }
      }
      region_.Merge(std::move(maintenance));
      return;
    }
    if ((!IsOp(call, "tensor.read") && !IsOp(call, "tensor.write")) ||
        op_predicates::IsDCacheBypassRead(call)) {
      return;
    }
    auto key = Location(call);
    if (!key) return;
    auto it = targets_.find(*key);
    if (it == targets_.end()) return;
    auto& last = last_definition_[it->second];
    if (!last) {
      // An SSA use is dominated by its definitions. Record the latest one
      // once so enclosing loops can test address invariance in constant time.
      var_collectors::VarDefUseCollector uses;
      uses.VisitExpr(key->offset);
      last = definitions_[key->root];
      for (const auto* var : uses.var_uses) *last = std::max(*last, definitions_[var]);
    }
    const auto action = IsOp(call, "tensor.read")                  ? Action::Read
                        : op_predicates::IsDCacheBypassWrite(call) ? Action::Write
                                                                   : Action::CachedStore;
    auto& effect = region_.elements.try_emplace(it->second, region_.other).first->second;
    effect = Then(effect, Access(action, call.get()));
  }

  void VisitExpr_(const IterArgPtr&) override {}
  void VisitStmt_(const SimtScopeStmtPtr&) override {}
  void VisitStmt_(const SplitAivScopeStmtPtr& op) override {
    auto outside = std::exchange(region_, Region{});
    VisitStmt(op->body_);
    Report(region_);
    region_ = std::move(outside);
  }
  void VisitStmt_(const InlineStmtPtr&) override { region_.Merge(Universal(Access(Action::Reset))); }
  void Terminate(Exit exit) {
    auto effect = kIdentity;
    for (auto& path : effect) path.exit = exit;
    region_.Merge(Universal(std::move(effect)));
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
    const size_t entry = position_;
    auto counted = As<ForStmt>(loop);
    auto conditional = As<WhileStmt>(loop);
    auto trips = counted ? transform_utils::EvalConstTripCount(counted) : std::nullopt;
    if (trips && *trips == 0) return;
    for (const auto& arg : loop->iter_args_) VisitExpr(arg->initValue_);
    Region condition;
    if (conditional) {
      std::swap(region_, condition);
      VisitExpr(conditional->condition_);
      std::swap(region_, condition);
      region_.Merge(condition);
    }
    auto body = Block(loop->body_);
    Consume(body.other, Exit::Continue);
    for (auto& entry : body.elements) Consume(entry.second, Exit::Continue);
    body.Merge(std::move(condition));
    for (auto& [id, effect] : body.elements) {
      effect = Loop(effect, trips, last_definition_[id].value_or(0) >= entry);
    }
    body.other = Loop(body.other, trips, false);
    region_.Merge(std::move(body));
  }

  const buffer_root::BufferRootCollector& roots_;
  bool has_dcci_;
  std::unordered_map<Address, size_t, AddressHash> targets_;
  std::vector<const Address*> keys_;
  std::vector<std::optional<size_t>> last_definition_;
  std::unordered_map<const Var*, size_t> definitions_;
  size_t position_ = 0;
  Region region_;
};
}  // namespace

void VerifyScalarStaleReads(const FunctionPtr& func, const ProgramPtr& program) {
  AccessSites sites;
  sites.VisitStmt(func->body_);
  if (sites.writes.empty() || !sites.has_cached_read) return;
  buffer_root::BufferRootCollector roots(program, buffer_root::AmbiguousRootPolicy::kSkip,
                                         /*follow_reshape=*/true);
  roots.Initialize(func->params_);
  roots.VisitStmt(func->body_);
  Checker(roots, sites.has_dcci).Run(func, sites.writes);
}
}  // namespace pypto::ir::tensor_to_tile
