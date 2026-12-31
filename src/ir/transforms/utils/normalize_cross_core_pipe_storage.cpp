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
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/acc_push_epilogue.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/reserved_mat.h"
#include "pypto/ir/transforms/utils/wrapper_call_utils.h"
#include "pypto/ir/type.h"

namespace pypto::ir::cross_core_pipe {
namespace {

using core_affinity::PipeDirection;

struct AllocSpec {
  MemorySpace space = MemorySpace::Vec;
  int64_t size_bytes = 0;
  std::string shared_id;
  bool is_remote = false;
  std::optional<std::string> peer_func;
  std::optional<int> fixed_base;
  std::string var_hint;
};

struct GroupPeer {
  std::string group_name;
  std::string peer_name;
};

struct LegacyReserveInfo {
  const AssignStmt* stmt = nullptr;
  const EvalStmt* eval_stmt = nullptr;
  CallPtr call;
  std::string name;
  int size = 0;
  int base = kAutoBufferBase;
  bool as_ptr = false;
  bool conditional = false;
  bool duplicate = false;
};

struct LegacyImportInfo {
  const AssignStmt* stmt = nullptr;
  const EvalStmt* eval_stmt = nullptr;
  CallPtr call;
  std::string name;
  std::string peer_func;
  bool as_ptr = false;
};

struct InitDirection {
  CallPtr call;
  CallPtr origin;
  ReceiveRing ring;
};

std::string SanitizeVarHint(const std::string& raw) {
  std::string out;
  out.reserve(raw.size() + 1);
  for (unsigned char ch : raw) {
    out.push_back((std::isalnum(ch) || ch == '_') ? static_cast<char>(ch) : '_');
  }
  if (out.empty() || std::isdigit(static_cast<unsigned char>(out.front()))) {
    out.insert(out.begin(), '_');
  }
  return out;
}

const char* DirectionLabel(int dir_idx) { return dir_idx == 0 ? "C2V" : "V2C"; }
const char* DirectionSuffix(int dir_idx) { return dir_idx == 0 ? "c2v" : "v2c"; }
PipeDirection DirectionEnum(int dir_idx) { return dir_idx == 0 ? PipeDirection::C2V : PipeDirection::V2C; }
MemorySpace DirectionSpace(int dir_idx) { return dir_idx == 0 ? MemorySpace::Vec : MemorySpace::Mat; }

bool IsOwnerCoreForDirection(FunctionType core, int dir_idx) {
  return (core == FunctionType::AIV && dir_idx == 0) || (core == FunctionType::AIC && dir_idx == 1);
}

bool IsAutoSentinel(const ExprPtr& expr) {
  auto c = As<ConstInt>(expr);
  return c && c->value_ == kAutoBufferBase;
}

void CheckRingCapacity(const InitDirection& init, int d, int64_t size, const std::string& storage) {
  const auto& ring = init.ring;
  CHECK_SPAN(size >= ring.StorageBytes(), init.call->span_)
      << storage << " size (" << size << " bytes) is smaller than required FIFO ring capacity ("
      << ring.StorageBytes() << " bytes = slot_size " << ring.slot_bytes << " * depth " << ring.local_slots
      << ") for " << DirectionLabel(d) << " pipe id=" << ring.pipe_id;
}

struct FuncPipeScan : public IRVisitor {
  FunctionType role;
  std::vector<LegacyReserveInfo> reserves;
  std::vector<LegacyImportInfo> imports;
  std::unordered_map<const Call*, size_t> reserve_index_by_call;
  std::unordered_map<const Call*, size_t> import_index_by_call;
  std::map<std::string, size_t> reserve_index_by_name;
  std::set<std::string> duplicate_reserve_names;
  // Index by (pipe id, direction). Keep duplicates for the pairing diagnostics.
  std::multimap<std::pair<int, int>, InitDirection> inits;
  std::unordered_set<const Var*> legacy_alias_vars;
  bool has_legacy_mat = false;
  bool needs_work = false;

  explicit FuncPipeScan(const FunctionPtr& func) : role(func->func_type_) {
    VisitStmt(func->body_);
    if (role == FunctionType::InCore && has_aic_ != has_aiv_) {
      role = has_aic_ ? FunctionType::AIC : FunctionType::AIV;
    }
  }

  [[nodiscard]] const InitDirection* UniqueInit(int id, int d) const {
    const auto [begin, end] = inits.equal_range({id, d});
    return begin != end && std::next(begin) == end ? &begin->second : nullptr;
  }

 private:
  bool has_aic_ = false;
  bool has_aiv_ = false;

  [[nodiscard]] CallPtr Origin(const ExprPtr& expr) const {
    if (auto call = As<Call>(expr)) return call;
    auto var = AsVarLike(expr);
    if (!var) return nullptr;
    auto it = defs_.find(var.get());
    return it == defs_.end() ? nullptr : it->second;
  }

  void VisitControlFlowBody(const ControlFlowBodyPtr& body) override {
    const size_t mark = scoped_vars_.size();
    ++control_depth_;
    IRVisitor::VisitControlFlowBody(body);
    --control_depth_;
    while (scoped_vars_.size() > mark) {
      defs_.erase(scoped_vars_.back());
      scoped_vars_.pop_back();
    }
  }

  void RecordReserve(const AssignStmt* assign, const EvalStmt* eval, const CallPtr& call) {
    LegacyReserveInfo info;
    info.stmt = assign;
    info.eval_stmt = eval;
    info.call = call;
    info.name = call->GetKwarg<std::string>("name", "");
    info.size = call->GetKwarg<int>("size", 0);
    info.base = call->GetKwarg<int>("base", kAutoBufferBase);
    info.as_ptr = call->GetKwarg<bool>("as_ptr", false);
    info.conditional = control_depth_ > 0;
    const size_t idx = reserves.size();
    auto [it, inserted] = reserve_index_by_name.emplace(info.name, idx);
    if (!inserted) {
      info.duplicate = true;
      reserves[it->second].duplicate = true;
      duplicate_reserve_names.insert(info.name);
    }
    reserve_index_by_call[call.get()] = idx;
    if (info.as_ptr) has_legacy_mat = true;
    needs_work = true;
    reserves.push_back(std::move(info));
  }

  void RecordImport(const AssignStmt* assign, const EvalStmt* eval, const CallPtr& call) {
    LegacyImportInfo info;
    info.stmt = assign;
    info.eval_stmt = eval;
    info.call = call;
    info.name = call->GetKwarg<std::string>("name", "");
    info.peer_func = call->GetKwarg<std::string>("peer_func", "");
    info.as_ptr = call->GetKwarg<bool>("as_ptr", false);
    const size_t idx = imports.size();
    import_index_by_call[call.get()] = idx;
    if (info.as_ptr) has_legacy_mat = true;
    needs_work = true;
    imports.push_back(std::move(info));
  }

  void VisitStmt_(const AssignStmtPtr& stmt) override {
    IRVisitor::VisitStmt_(stmt);
    auto call = As<Call>(stmt->value_);
    if (IsOp(call, "system.reserve_buffer")) {
      RecordReserve(stmt.get(), nullptr, call);
      defs_[stmt->var_.get()] = call;
      if (control_depth_ > 0) scoped_vars_.push_back(stmt->var_.get());
      return;
    }
    if (IsOp(call, "system.import_peer_buffer")) {
      RecordImport(stmt.get(), nullptr, call);
      defs_[stmt->var_.get()] = call;
      if (control_depth_ > 0) scoped_vars_.push_back(stmt->var_.get());
      return;
    }
    if (IsOp(call, "tile.alloc")) {
      defs_[stmt->var_.get()] = call;
      if (control_depth_ > 0) scoped_vars_.push_back(stmt->var_.get());
      return;
    }
    if (!call) {
      if (auto origin = Origin(stmt->value_)) {
        defs_[stmt->var_.get()] = origin;
        if (control_depth_ > 0) scoped_vars_.push_back(stmt->var_.get());
        if (IsOp(origin, "system.reserve_buffer") || IsOp(origin, "system.import_peer_buffer")) {
          legacy_alias_vars.insert(stmt->var_.get());
        }
        return;
      }
    }
    defs_.erase(stmt->var_.get());
  }

  void VisitStmt_(const EvalStmtPtr& stmt) override {
    IRVisitor::VisitStmt_(stmt);
    auto call = As<Call>(stmt->expr_);
    if (IsOp(call, "system.reserve_buffer")) {
      RecordReserve(nullptr, stmt.get(), call);
    } else if (IsOp(call, "system.import_peer_buffer")) {
      RecordImport(nullptr, stmt.get(), call);
    }
  }

  void VisitExpr_(const CallPtr& call) override {
    if (IsOp(call, "tile.bind_reserved_mat") && !call->args_.empty()) {
      auto origin = Origin(call->args_.front());
      if (IsOp(origin, "system.reserve_buffer") || IsOp(origin, "system.import_peer_buffer")) {
        has_legacy_mat = true;
        needs_work = true;
      }
    } else if (op_predicates::IsTilePipeInitializer(call)) {
      CHECK_SPAN(call->args_.size() == 2, call->span_)
          << "Tile initialize_pipe requires exactly 2 operands, got " << call->args_.size();
      has_aic_ |= IsOp(call, "system.aic_initialize_pipe");
      has_aiv_ |= IsOp(call, "system.aiv_initialize_pipe");
      const int id = call->GetKwarg<int>("id", 0);
      const int mask = call->GetKwarg<int>("dir_mask", 0);
      for (int d = 0; d < 2; ++d) {
        const auto direction = DirectionEnum(d);
        if ((mask & static_cast<int>(direction)) == 0) continue;
        const auto ring = GetReceiveRing(call, direction);
        CHECK_SPAN(ring.has_value(), call->span_)
            << "Invalid Tile FIFO configuration for pipe id=" << id << " (" << DirectionLabel(d)
            << "): slot_size and local depth must be positive and local depth must not exceed slot_num";
        const auto origin = Origin(call->args_[d]);
        const auto& info = inits.emplace(std::make_pair(id, d), InitDirection{call, origin, *ring})->second;
        // Even a fully normalized program must prove capacity before the no-rewrite return.
        if (IsOp(origin, "tile.alloc")) {
          CHECK_SPAN(origin->args_.size() == 2, origin->span_) << "tile.alloc requires (memory_space, size)";
          const auto size = TryGetNonNegativeConstInt(origin->args_[1]);
          CheckRingCapacity(info, d, size.value_or(0), "tile.alloc");
        } else if (IsAutoSentinel(call->args_[d])) {
          needs_work = true;
        }
      }
    }
    IRVisitor::VisitExpr_(call);
  }

  int control_depth_ = 0;
  std::unordered_map<const Var*, CallPtr> defs_;
  std::vector<const Var*> scoped_vars_;
};

void CheckPeerAgreement(const CallPtr& lhs, const CallPtr& rhs, const std::string& lhs_func,
                        const std::string& rhs_func, int pipe_id, int dir_idx) {
  const std::string ctx = "FIFO contract mismatch for pipe id=" + std::to_string(pipe_id) + " (" +
                          DirectionLabel(dir_idx) + ") between '" + lhs_func + "' and '" + rhs_func + "'";
  const int lhs_mask = lhs->GetKwarg<int>("dir_mask", 0);
  const int rhs_mask = rhs->GetKwarg<int>("dir_mask", 0);
  const int lhs_slot_size = lhs->GetKwarg<int>("slot_size", 0);
  const int rhs_slot_size = rhs->GetKwarg<int>("slot_size", 0);
  CHECK_SPAN(lhs_slot_size == rhs_slot_size, lhs->span_)
      << ctx << " requires matching slot_size, got " << lhs_slot_size << " and " << rhs_slot_size;
  const int lhs_slots = lhs->GetKwarg<int>("slot_num", GetPtoasImplicitSlotNum(lhs_mask));
  const int rhs_slots = rhs->GetKwarg<int>("slot_num", GetPtoasImplicitSlotNum(rhs_mask));
  CHECK_SPAN(lhs_slots == rhs_slots, lhs->span_)
      << ctx << " requires matching effective slot_num, got " << lhs_slots << " and " << rhs_slots;
  const bool lhs_has_local = lhs->HasKwarg("local_slot_num");
  const bool rhs_has_local = rhs->HasKwarg("local_slot_num");
  CHECK_SPAN(lhs_has_local == rhs_has_local &&
                 (!lhs_has_local ||
                  lhs->GetKwarg<int>("local_slot_num", 0) == rhs->GetKwarg<int>("local_slot_num", 0)),
             lhs->span_)
      << ctx << " requires matching local_slot_num";
  CHECK_SPAN(lhs->GetKwarg<bool>("nosplit", false) == rhs->GetKwarg<bool>("nosplit", false), lhs->span_)
      << ctx << " requires matching nosplit";
  CHECK_SPAN(lhs->HasKwarg("c2v_dtype") == rhs->HasKwarg("c2v_dtype") &&
                 (!lhs->HasKwarg("c2v_dtype") ||
                  lhs->GetKwarg<DataType>("c2v_dtype") == rhs->GetKwarg<DataType>("c2v_dtype")),
             lhs->span_)
      << ctx << " requires matching c2v_dtype";
  CHECK_SPAN(lhs->GetKwarg<bool>("pre_relu", false) == rhs->GetKwarg<bool>("pre_relu", false), lhs->span_)
      << ctx << " requires matching pre_relu";
  CHECK_SPAN(
      lhs->GetKwarg<bool>("ptoas_plan_memory", false) == rhs->GetKwarg<bool>("ptoas_plan_memory", false),
      lhs->span_)
      << ctx << " requires matching ptoas_plan_memory";
  CHECK_SPAN(lhs->GetKwarg<bool>(kAttrPtoasBufferIdSync, false) ==
                 rhs->GetKwarg<bool>(kAttrPtoasBufferIdSync, false),
             lhs->span_)
      << ctx << " requires matching ptoas_buffer_id_sync";
  const bool lhs_has_ep = lhs->HasKwarg("acc_push_epilogue");
  const bool rhs_has_ep = rhs->HasKwarg("acc_push_epilogue");
  CHECK_SPAN(
      lhs_has_ep == rhs_has_ep && (!lhs_has_ep || lhs->GetKwarg<AccPushEpilogue>("acc_push_epilogue") ==
                                                      rhs->GetKwarg<AccPushEpilogue>("acc_push_epilogue")),
      lhs->span_)
      << ctx << " requires matching acc_push_epilogue";
}

struct FunctionRewritePlan {
  std::unordered_map<const AssignStmt*, AllocSpec> assign_allocs;
  std::unordered_map<const EvalStmt*, AllocSpec> eval_allocs;
  std::unordered_map<const AssignStmt*, const AssignStmt*> dedup_imports;
  std::unordered_map<const Call*, std::array<std::optional<AllocSpec>, 2>> auto_inits;
  std::unordered_set<const Var*> legacy_alias_vars;

  [[nodiscard]] bool Empty() const {
    return assign_allocs.empty() && eval_allocs.empty() && dedup_imports.empty() && auto_inits.empty();
  }
};

class PipeStorageRewriter : public IRMutator {
 public:
  explicit PipeStorageRewriter(const FunctionRewritePlan& plan) : plan_(plan) {}

 protected:
  StmtPtr VisitStmt_(const AssignStmtPtr& stmt) override {
    if (auto dedup_it = plan_.dedup_imports.find(stmt.get()); dedup_it != plan_.dedup_imports.end()) {
      auto created_it = created_vars_.find(dedup_it->second);
      INTERNAL_CHECK_SPAN(created_it != created_vars_.end(), stmt->span_)
          << "Internal error: duplicate Mat import reached before its dominating first import";
      var_remap_[stmt->var_.get()] = created_it->second;
      return SeqStmts::Flatten({}, stmt->span_);
    }
    if (auto alloc_it = plan_.assign_allocs.find(stmt.get()); alloc_it != plan_.assign_allocs.end()) {
      auto old_call = As<Call>(stmt->value_);
      const std::vector<std::pair<std::string, std::any>> empty_attrs;
      auto alloc_call = BuildAllocCall(alloc_it->second, old_call ? old_call->attrs_ : empty_attrs,
                                       old_call ? old_call->span_ : stmt->span_);
      auto fresh_var =
          std::make_shared<Var>(stmt->var_->name_hint_, alloc_call->GetType(), stmt->var_->span_);
      var_remap_[stmt->var_.get()] = fresh_var;
      created_vars_[stmt.get()] = fresh_var;
      return std::make_shared<AssignStmt>(fresh_var, alloc_call, stmt->span_, stmt->leading_comments_);
    }
    if (auto call = As<Call>(stmt->value_)) {
      if (auto init_it = plan_.auto_inits.find(call.get()); init_it != plan_.auto_inits.end()) {
        std::vector<StmtPtr> stmts;
        auto rewritten_call = RewriteAutoInit(call, init_it->second, stmts);
        auto updated = MutableCopy(stmt);
        updated->value_ = rewritten_call;
        stmts.push_back(updated);
        return SeqStmts::Flatten(std::move(stmts), stmt->span_);
      }
    }
    if (plan_.legacy_alias_vars.count(stmt->var_.get())) {
      auto new_value = VisitExpr(stmt->value_);
      auto fresh_var =
          std::make_shared<Var>(stmt->var_->name_hint_, std::make_shared<PtrType>(), stmt->var_->span_);
      var_remap_[stmt->var_.get()] = fresh_var;
      return std::make_shared<AssignStmt>(fresh_var, new_value, stmt->span_, stmt->leading_comments_);
    }
    return IRMutator::VisitStmt_(stmt);
  }

  StmtPtr VisitStmt_(const EvalStmtPtr& stmt) override {
    if (auto alloc_it = plan_.eval_allocs.find(stmt.get()); alloc_it != plan_.eval_allocs.end()) {
      auto old_call = As<Call>(stmt->expr_);
      const std::vector<std::pair<std::string, std::any>> empty_attrs;
      auto alloc_call = BuildAllocCall(alloc_it->second, old_call ? old_call->attrs_ : empty_attrs,
                                       old_call ? old_call->span_ : stmt->span_);
      auto fresh_var = std::make_shared<Var>(SanitizeVarHint(alloc_it->second.var_hint),
                                             alloc_call->GetType(), stmt->span_);
      return std::make_shared<AssignStmt>(fresh_var, alloc_call, stmt->span_, stmt->leading_comments_);
    }
    if (auto call = As<Call>(stmt->expr_)) {
      if (auto init_it = plan_.auto_inits.find(call.get()); init_it != plan_.auto_inits.end()) {
        std::vector<StmtPtr> stmts;
        auto rewritten_call = RewriteAutoInit(call, init_it->second, stmts);
        auto updated = MutableCopy(stmt);
        updated->expr_ = rewritten_call;
        stmts.push_back(updated);
        return SeqStmts::Flatten(std::move(stmts), stmt->span_);
      }
    }
    return IRMutator::VisitStmt_(stmt);
  }

 private:
  static CallPtr BuildAllocCall(const AllocSpec& spec,
                                const std::vector<std::pair<std::string, std::any>>& attrs,
                                const Span& span) {
    auto alloc = CreatePipeAlloc(spec.space, spec.size_bytes, spec.shared_id, spec.is_remote, spec.peer_func,
                                 spec.fixed_base, span);
    if (attrs.empty()) return alloc;
    auto with_attrs = MutableCopy(alloc);
    with_attrs->attrs_ = attrs;
    return with_attrs;
  }

  CallPtr RewriteAutoInit(const CallPtr& call, const std::array<std::optional<AllocSpec>, 2>& specs,
                          std::vector<StmtPtr>& prefix_stmts) {
    auto visited = As<Call>(IRMutator::VisitExpr_(call));
    INTERNAL_CHECK_SPAN(visited != nullptr, call->span_) << "Internal error: init call rewrite failed";
    auto new_args = visited->args_;
    for (int d = 0; d < 2; ++d) {
      const auto& maybe_spec = specs[d];
      if (!maybe_spec.has_value()) continue;
      const auto& spec = *maybe_spec;
      auto alloc_call = BuildAllocCall(spec, {}, call->span_);
      auto ring_var =
          std::make_shared<Var>(SanitizeVarHint(spec.var_hint), alloc_call->GetType(), call->span_);
      prefix_stmts.push_back(std::make_shared<AssignStmt>(ring_var, alloc_call, call->span_));
      new_args[d] = ring_var;
    }
    return std::make_shared<Call>(visited->op_, std::move(new_args), visited->kwargs_, visited->attrs_,
                                  visited->GetType(), visited->span_);
  }

  const FunctionRewritePlan& plan_;
  std::unordered_map<const AssignStmt*, VarPtr> created_vars_;
};

}  // namespace

ProgramPtr NormalizeCrossCorePipeStorage(const ProgramPtr& program) {
  if (!program) return program;

  // Step 1: Collect Group pairings and scan all AIC/AIV functions in one pass.
  std::map<std::string, std::vector<GroupPeer>> group_peers;
  std::map<std::string, std::unique_ptr<FuncPipeScan>> scans;
  bool any_work = false;
  bool any_legacy_mat = false;

  for (const auto& [gv, func] : program->functions_) {
    if (!func || !func->body_) continue;
    if (func->func_type_ == FunctionType::Group) {
      const auto peers = FindGroupCallees(func, program);
      if (!peers.aic_name.empty() && !peers.aiv_name.empty()) {
        group_peers[peers.aic_name].push_back({func->name_, peers.aiv_name});
        group_peers[peers.aiv_name].push_back({func->name_, peers.aic_name});
      }
      continue;
    }
    if (func->HasAttr(kAttrExternalSource) || !IsInCoreType(func->func_type_)) {
      continue;
    }
    auto scan = std::make_unique<FuncPipeScan>(func);
    any_work |= scan->needs_work;
    any_legacy_mat |= scan->has_legacy_mat;
    scans.emplace(func->name_, std::move(scan));
  }

  if (!any_work) return program;

  // Step 2: Validate all legacy Mat reservations before normalizing them.
  if (any_legacy_mat) {
    ValidateReservedMatBindings(program);
  }

  // Step 3: Disambiguate legacy buffer names across distinct owner functions.
  // Single-owner names stay unchanged so single-owner PTO identifiers remain stable.
  std::map<std::string, std::set<std::string>> owners_by_name;
  for (const auto& [func_name, scan] : scans) {
    for (const auto& res : scan->reserves) {
      owners_by_name[res.name].insert(func_name);
    }
  }
  auto legacy_shared_id = [&](const std::string& owner_func, const std::string& buf_name) {
    auto it = owners_by_name.find(buf_name);
    if (it != owners_by_name.end() && it->second.size() > 1) {
      return owner_func + "::" + buf_name;
    }
    return buf_name;
  };

  std::map<std::string, FunctionRewritePlan> plans;
  for (const auto& [func_name, scan] : scans) {
    if (!scan->legacy_alias_vars.empty()) {
      plans[func_name].legacy_alias_vars = scan->legacy_alias_vars;
    }
  }

  auto record_reserve_spec = [&](const std::string& func_name, const LegacyReserveInfo& res,
                                 const AllocSpec& spec) {
    auto& plan = plans[func_name];
    if (res.stmt) {
      auto [it, inserted] = plan.assign_allocs.emplace(res.stmt, spec);
      if (!inserted) {
        CHECK_SPAN(it->second.space == spec.space, res.call->span_)
            << "reserve_buffer '" << res.name << "' cannot be used in conflicting memory spaces";
        it->second.size_bytes = std::max(it->second.size_bytes, spec.size_bytes);
      }
    } else if (res.eval_stmt) {
      auto [it, inserted] = plan.eval_allocs.emplace(res.eval_stmt, spec);
      if (!inserted) {
        it->second.size_bytes = std::max(it->second.size_bytes, spec.size_bytes);
      }
    }
  };

  auto record_import_spec = [&](const std::string& func_name, const LegacyImportInfo& imp,
                                const AllocSpec& spec) {
    auto& plan = plans[func_name];
    if (imp.stmt) {
      auto [it, inserted] = plan.assign_allocs.emplace(imp.stmt, spec);
      if (!inserted) {
        CHECK_SPAN(it->second.space == spec.space, imp.call->span_)
            << "import_peer_buffer '" << imp.name << "' cannot be used in conflicting memory spaces";
        it->second.size_bytes = std::max(it->second.size_bytes, spec.size_bytes);
      }
    } else if (imp.eval_stmt) {
      plan.eval_allocs.emplace(imp.eval_stmt, spec);
    }
  };

  // Step 4: Resolve every active Tile initialize_pipe direction (omitted AUTO or legacy).
  for (const auto& [func_name, scan] : scans) {
    const FunctionType func_role = scan->role;
    for (const auto& [key, init] : scan->inits) {
      const auto [pipe_id, d] = key;
      const FunctionType core =
          (func_role == FunctionType::InCore)
              ? (IsOp(init.call, "system.aic_initialize_pipe") ? FunctionType::AIC : FunctionType::AIV)
              : func_role;
      const bool is_owner = IsOwnerCoreForDirection(core, d);
      const MemorySpace space = DirectionSpace(d);
      const int64_t required_bytes = init.ring.StorageBytes();

      const ExprPtr& arg = init.call->args_[d];
      const CallPtr& origin = init.origin;

      // Already normalized to tile.alloc: leave as-is (idempotent).
      if (IsOp(origin, "tile.alloc")) continue;

      // Case A: New omitted-buffer FIFO (ConstInt(AUTO = -1)).
      if (IsAutoSentinel(arg)) {
        auto gp_it = group_peers.find(func_name);
        CHECK_SPAN(gp_it != group_peers.end() && gp_it->second.size() == 1, init.call->span_)
            << "Omitted-buffer FIFO initialization for pipe id=" << pipe_id << " (" << DirectionLabel(d)
            << ") in '" << func_name << "' requires a unique paired AIC/AIV Group";
        const auto& gp = gp_it->second.front();
        auto peer_scan_it = scans.find(gp.peer_name);
        CHECK_SPAN(peer_scan_it != scans.end(), init.call->span_)
            << "Omitted-buffer FIFO pipe id=" << pipe_id << " (" << DirectionLabel(d) << ") in '" << func_name
            << "' is missing peer function '" << gp.peer_name << "'";
        CHECK_SPAN(scan->UniqueInit(pipe_id, d), init.call->span_)
            << "Duplicate omitted-buffer FIFO initialization for pipe id=" << pipe_id << " ("
            << DirectionLabel(d) << ") in '" << func_name << "'";
        const auto* peer_init = peer_scan_it->second->UniqueInit(pipe_id, d);
        CHECK_SPAN(peer_init, init.call->span_)
            << "Omitted-buffer FIFO pipe id=" << pipe_id << " (" << DirectionLabel(d) << ") in '" << func_name
            << "' requires exactly one matching peer initializer in '" << gp.peer_name << "'";
        CheckPeerAgreement(init.call, peer_init->call, func_name, gp.peer_name, pipe_id, d);
        CHECK_SPAN(IsAutoSentinel(peer_init->call->args_[d]), init.call->span_)
            << "FIFO pipe id=" << pipe_id << " (" << DirectionLabel(d) << ") cannot mix omitted "
            << "buffer on '" << func_name << "' with explicit buffer on '" << gp.peer_name << "'";

        const std::string sid =
            gp.group_name + "::pipe_" + std::to_string(pipe_id) + "_" + DirectionSuffix(d);
        const std::string hint =
            "pipe_" + std::to_string(pipe_id) + "_" + DirectionSuffix(d) + (is_owner ? "_ring" : "_peer");
        AllocSpec spec{space,
                       required_bytes,
                       sid,
                       /*is_remote=*/!is_owner,
                       is_owner ? std::nullopt : std::optional<std::string>(gp.peer_name),
                       std::nullopt,
                       hint};
        plans[func_name].auto_inits[init.call.get()][d] = std::move(spec);
        continue;
      }

      // Reject literal ConstInt(0) or arbitrary non-origin expressions on active directions.
      CHECK_SPAN(origin != nullptr &&
                     (IsOp(origin, "system.reserve_buffer") || IsOp(origin, "system.import_peer_buffer")),
                 init.call->span_)
          << "FIFO " << DirectionLabel(d) << " pipe id=" << pipe_id << " in '" << func_name
          << "' consumer buffer must trace to reserve_buffer/import_peer_buffer or tile.alloc";

      if (is_owner) {
        CHECK_SPAN(IsOp(origin, "system.reserve_buffer"), init.call->span_)
            << "Owner core '" << func_name << "' for " << DirectionLabel(d) << " pipe id=" << pipe_id
            << " must use reserve_buffer, not import_peer_buffer";
        const auto& res = scan->reserves[scan->reserve_index_by_call.at(origin.get())];
        CHECK_SPAN(!res.as_ptr, init.call->span_)
            << "FIFO initialization cannot consume a pl.Ptr reservation '" << res.name << "'";
        CHECK_SPAN(res.base == kAutoBufferBase || res.base >= 0, res.call->span_)
            << "reserve_buffer '" << res.name << "' base must be AUTO (-1) or non-negative, got " << res.base;
        CheckRingCapacity(init, d, res.size, "reserve_buffer '" + res.name + "'");
        const std::optional<int> fixed_base = res.base >= 0 ? std::optional<int>(res.base) : std::nullopt;
        AllocSpec spec{space,
                       res.size,
                       legacy_shared_id(func_name, res.name),
                       /*is_remote=*/false,
                       std::nullopt,
                       fixed_base,
                       res.name};
        record_reserve_spec(func_name, res, spec);
      } else {
        CHECK_SPAN(IsOp(origin, "system.import_peer_buffer"), init.call->span_)
            << "Peer core '" << func_name << "' for " << DirectionLabel(d) << " pipe id=" << pipe_id
            << " must use import_peer_buffer, not reserve_buffer";
        const auto& imp = scan->imports[scan->import_index_by_call.at(origin.get())];
        CHECK_SPAN(!imp.as_ptr, init.call->span_)
            << "FIFO initialization cannot consume a pl.Ptr import '" << imp.name << "'";
        CHECK_SPAN(!imp.peer_func.empty(), imp.call->span_)
            << "import_peer_buffer '" << imp.name << "' for " << DirectionLabel(d) << " pipe id=" << pipe_id
            << " is missing peer_func";
        if (auto gp_it = group_peers.find(func_name);
            gp_it != group_peers.end() && gp_it->second.size() == 1) {
          CHECK_SPAN(imp.peer_func == gp_it->second.front().peer_name, imp.call->span_)
              << "import_peer_buffer '" << imp.name << "' in '" << func_name << "' names peer_func '"
              << imp.peer_func << "', but its Group pairs it with '" << gp_it->second.front().peer_name
              << "'";
        }
        auto peer_scan_it = scans.find(imp.peer_func);
        CHECK_SPAN(peer_scan_it != scans.end(), imp.call->span_)
            << "import_peer_buffer '" << imp.name << "' references missing peer_func '" << imp.peer_func
            << "'";
        const auto& peer_scan = *peer_scan_it->second;
        const FunctionType expected_owner = (d == 0) ? FunctionType::AIV : FunctionType::AIC;
        CHECK_SPAN(peer_scan.role == expected_owner, imp.call->span_)
            << "import_peer_buffer '" << imp.name << "' for " << DirectionLabel(d)
            << " expects owner peer_func '" << imp.peer_func << "' to be "
            << (expected_owner == FunctionType::AIV ? "AIV" : "AIC");
        auto owner_res_it = peer_scan.reserve_index_by_name.find(imp.name);
        CHECK_SPAN(owner_res_it != peer_scan.reserve_index_by_name.end(), imp.call->span_)
            << "import_peer_buffer '" << imp.name << "' cannot find reserve_buffer '" << imp.name
            << "' in peer_func '" << imp.peer_func << "'";
        CHECK_SPAN(!peer_scan.duplicate_reserve_names.count(imp.name), imp.call->span_)
            << "import_peer_buffer '" << imp.name << "' found duplicate reserve_buffer '" << imp.name
            << "' in peer_func '" << imp.peer_func << "'";
        const auto& owner_res = peer_scan.reserves[owner_res_it->second];
        CHECK_SPAN(!owner_res.as_ptr, imp.call->span_)
            << "import_peer_buffer '" << imp.name << "' cannot import pl.Ptr reservation from '"
            << imp.peer_func << "' for FIFO";
        // Ensure peer's matching initializer (when present) binds the same named reservation.
        CheckRingCapacity(init, d, owner_res.size, "reserve_buffer '" + imp.name + "'");
        if (const auto* peer_init = peer_scan.UniqueInit(pipe_id, d)) {
          const auto& peer_origin = peer_init->origin;
          if (IsOp(peer_origin, "system.reserve_buffer")) {
            CheckPeerAgreement(init.call, peer_init->call, func_name, imp.peer_func, pipe_id, d);
            const auto peer_buf_name = peer_origin->GetKwarg<std::string>("name", "");
            CHECK_SPAN(peer_buf_name == imp.name, imp.call->span_)
                << "FIFO pipe id=" << pipe_id << " (" << DirectionLabel(d) << ") in '" << func_name
                << "' imports '" << imp.name << "' from '" << imp.peer_func << "', which reserves '"
                << peer_buf_name << "'";
          }
        }
        AllocSpec spec{space,
                       owner_res.size,
                       legacy_shared_id(imp.peer_func, imp.name),
                       /*is_remote=*/true,
                       imp.peer_func,
                       std::nullopt,
                       imp.name + "_peer"};
        record_import_spec(func_name, imp, spec);
      }
    }
  }

  // Step 5: Normalize legacy Mat reservations (pl.Ptr & 2-arg tile.bind_reserved_mat)
  // and any standalone legacy reserve_buffer / import_peer_buffer in single-kernel UTs.
  for (const auto& [func_name, scan] : scans) {
    auto& plan = plans[func_name];
    const FunctionType role = scan->role;
    const MemorySpace owner_space = (role == FunctionType::AIC) ? MemorySpace::Mat : MemorySpace::Vec;
    const MemorySpace import_space = (role == FunctionType::AIC) ? MemorySpace::Vec : MemorySpace::Mat;

    for (const auto& res : scan->reserves) {
      if ((res.stmt && plan.assign_allocs.count(res.stmt)) ||
          (res.eval_stmt && plan.eval_allocs.count(res.eval_stmt))) {
        continue;
      }
      CHECK_SPAN(res.base == kAutoBufferBase || res.base >= 0, res.call->span_)
          << "reserve_buffer '" << res.name << "' base must be AUTO (-1) or non-negative, got " << res.base;
      CHECK_SPAN(res.size >= 0, res.call->span_)
          << "reserve_buffer '" << res.name << "' size must be non-negative, got " << res.size;
      const std::optional<int> fixed_base = res.base >= 0 ? std::optional<int>(res.base) : std::nullopt;
      AllocSpec spec{owner_space,
                     static_cast<int64_t>(res.size),
                     legacy_shared_id(func_name, res.name),
                     /*is_remote=*/false,
                     std::nullopt,
                     fixed_base,
                     res.name};
      record_reserve_spec(func_name, res, spec);
    }

    // Deduplicate repeated Mat imports of the same (peer_func, name) within one function.
    std::map<std::pair<std::string, std::string>, const AssignStmt*> first_mat_import;
    for (const auto& imp : scan->imports) {
      if ((imp.stmt && plan.assign_allocs.count(imp.stmt)) ||
          (imp.eval_stmt && plan.eval_allocs.count(imp.eval_stmt))) {
        continue;
      }
      CHECK_SPAN(!imp.peer_func.empty(), imp.call->span_)
          << "import_peer_buffer '" << imp.name << "' is missing peer_func";
      if (imp.as_ptr && imp.stmt) {
        auto [it, inserted] = first_mat_import.emplace(std::make_pair(imp.peer_func, imp.name), imp.stmt);
        if (!inserted) {
          plan.dedup_imports[imp.stmt] = it->second;
          continue;
        }
      }
      auto peer_scan_it = scans.find(imp.peer_func);
      CHECK_SPAN(peer_scan_it != scans.end(), imp.call->span_)
          << "import_peer_buffer '" << imp.name << "' references missing peer_func '" << imp.peer_func << "'";
      const auto& peer_scan = *peer_scan_it->second;
      auto owner_res_it = peer_scan.reserve_index_by_name.find(imp.name);
      CHECK_SPAN(owner_res_it != peer_scan.reserve_index_by_name.end(), imp.call->span_)
          << "import_peer_buffer '" << imp.name << "' cannot find reserve_buffer '" << imp.name
          << "' in peer_func '" << imp.peer_func << "'";
      const auto& owner_res = peer_scan.reserves[owner_res_it->second];
      AllocSpec spec{import_space,
                     static_cast<int64_t>(owner_res.size),
                     legacy_shared_id(imp.peer_func, imp.name),
                     /*is_remote=*/true,
                     imp.peer_func,
                     std::nullopt,
                     imp.name + "_peer"};
      record_import_spec(func_name, imp, spec);
    }
  }

  // Step 6: Rewrite functions with non-empty plans.
  bool any_changed = false;
  std::map<GlobalVarPtr, FunctionPtr, GlobalVarPtrLess> new_functions;
  for (const auto& [gv, func] : program->functions_) {
    auto plan_it = plans.find(func->name_);
    if (plan_it == plans.end() || plan_it->second.Empty()) {
      new_functions.emplace(gv, func);
      continue;
    }
    PipeStorageRewriter rewriter(plan_it->second);
    auto new_body = rewriter.VisitStmt(func->body_);
    if (new_body == func->body_) {
      new_functions.emplace(gv, func);
      continue;
    }
    auto updated = MutableCopy(func);
    updated->body_ = std::move(new_body);
    new_functions.emplace(gv, std::move(updated));
    any_changed = true;
  }

  if (!any_changed) return program;
  return std::make_shared<Program>(std::move(new_functions), program->name_, program->span_);
}

}  // namespace pypto::ir::cross_core_pipe
