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
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/op_rules.h"
#include "pypto/ir/cast_saturation.h"
#include "pypto/ir/core_affinity_kind.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/buffer_root_collector.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"
#include "pypto/ir/transforms/utils/spmd_launch_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto::ir::pass {
namespace {

int64_t Constant(const ExprPtr& expr) {
  const auto value = As<ConstInt>(expr);
  return value ? value->value_ : -1;
}

// A fixed Acc result is a hardware accumulator, regardless of operand type
// or tiling. A load, scratch allocation or move targeting Acc is insufficient.
bool ProducesAccumulator(const CallPtr& call) {
  if (!call) return false;
  const auto type = As<TileType>(call->GetType());
  if (!type || type->dtype_ != DataType::FP32 || type->GetMemorySpace() != MemorySpace::Acc) return false;
  const auto* entry = LookupOpEntry(call->op_);
  if (!entry || call->GetKwarg<int>("acc_phase", 0) != 0) return false;
  const auto& spec = entry->GetMemorySpec();
  return spec && spec->deduce_output_memory && !spec->output_inherits_input &&
         spec->deduce_output_memory({}) == MemorySpace::Acc;
}

bool SameShape(const TileTypePtr& a, const TileTypePtr& b) {
  return a && b && tile_view_semantics::ShapeExprListsEquivalent(a->shape_, b->shape_);
}

bool SameTile(const VarPtr& source, const VarPtr& alias) {
  const auto from = As<TileType>(source->GetType());
  const auto to = As<TileType>(alias->GetType());
  return SameShape(from, to) && from->dtype_ == to->dtype_ && !from->memref_ && !to->memref_ &&
         from->GetMemorySpace() == to->GetMemorySpace() &&
         tile_view_semantics::GetEffectiveTileView(*from) == tile_view_semantics::GetEffectiveTileView(*to);
}

// A parameter is independent if it cannot alias any other tensor argument
// at any dispatch. Unseen parameters and cycles have no proof. Each forwarding
// edge is processed once, regardless of wrapper depth or call graph fan-out.
struct ParameterProof {
  bool seen = false;
  size_t pending = 0;
  std::vector<ParameterProof*> forwarded;

  [[nodiscard]] bool Independent() const { return seen && pending == 0; }
};

using ParameterProofs = std::unordered_map<const Var*, ParameterProof>;
using ProgramProofs = std::unordered_map<const Function*, ParameterProofs>;

class CallerFacts final : public CallSubmitCollector {
 public:
  std::unordered_set<const Var*> fresh;

  // FuseCreateAssembleToSlice can replace a create with a view of the
  // assemble destination. Exclude its source roots using that pass's policy.
  void ExcludeAssembled(const ProgramPtr& program, const FunctionPtr& func) {
    if (fresh.empty()) return;
    buffer_root::BufferRootCollector fusion(program);
    bool initialized = false;
    for (const auto& call : calls) {
      if (!IsOp(call, "tensor.assemble") || call->args_.size() != 3) continue;
      if (!initialized) {
        fusion.Initialize(func->params_);
        fusion.VisitStmt(func->body_);
        initialized = true;
      }
      auto it = fusion.buffer_roots.find(AsVarLike(call->args_[1]).get());
      if (it != fusion.buffer_roots.end()) fresh.erase(it->second);
    }
  }

 private:
  void VisitStmt_(const AssignStmtPtr& stmt) override {
    // Distributed windows and pinned tensors can share existing storage.
    const auto type = As<TensorType>(stmt->var_->GetType());
    const auto call = As<Call>(stmt->value_);
    if (type && !type->memref_ && !type->tensor_view_ && IsOp(call, "tensor.create") &&
        LookupOpEntry(call->op_)) {
      fresh.insert(stmt->var_.get());
    }
    IRVisitor::VisitStmt_(stmt);
  }
};

ProgramProofs AnalyzeParameters(const ProgramPtr& program) {
  return_lineage::ScopedTraceCache cache;
  ProgramProofs proofs;
  for (const auto& [gv, caller] : program->functions_) {
    auto& inputs = proofs[caller.get()];
    for (const auto& param : caller->params_) inputs.try_emplace(param.get());
    CallerFacts facts;
    facts.VisitFunction(caller);
    const auto global = [](const auto& call) { return As<GlobalVar>(call->op_) != nullptr; };
    if (facts.submits.empty() && std::none_of(facts.calls.begin(), facts.calls.end(), global)) continue;
    // The shared root collector recognizes some builtins by name. Do not
    // infer storage through a user function shadowing one of those names.
    const auto shadow = [&](const auto& call) {
      return global(call) && OpRegistry::GetInstance().IsRegistered(call->op_->name_);
    };
    const bool shadowed = std::any_of(facts.calls.begin(), facts.calls.end(), shadow) ||
                          std::any_of(facts.submits.begin(), facts.submits.end(), shadow);
    facts.ExcludeAssembled(program, caller);
    // Strict lineage follows reshape, tuple returns and loop backedges.
    // A slice root denotes a region and is never itself a fresh allocation.
    buffer_root::BufferRootCollector roots(program, buffer_root::AmbiguousRootPolicy::kSkip,
                                           /*follow_reshape=*/true);
    roots.Initialize(caller->params_);
    roots.VisitStmt(caller->body_);
    auto observe = [&](const auto& call) {
      if (!global(call)) return;
      const auto callee = program->GetFunction(call->op_->name_);
      if (!callee || (!IsWrapperType(callee->func_type_) && callee->func_type_ != FunctionType::InCore)) {
        return;
      }
      auto& formals = proofs[callee.get()];
      std::unordered_map<const Var*, size_t> counts;
      std::vector<const Var*> actuals;
      actuals.reserve(call->args_.size());
      bool known = !shadowed && call->args_.size() == callee->params_.size();
      // Examine all tensor arguments. Wrapper directions may be refined later.
      for (const auto& arg : call->args_) {
        const auto it = roots.buffer_roots.find(AsVarLike(arg).get());
        const auto* root = it == roots.buffer_roots.end() ? nullptr : it->second;
        actuals.push_back(root);
        if (As<ScalarType>(arg->GetType())) continue;
        if (!root || (!facts.fresh.count(root) && !inputs.count(root))) known = false;
        ++counts[root];
      }
      for (size_t i = 0; i < callee->params_.size(); ++i) {
        const auto& param = callee->params_[i];
        if (!AsTensorTypeLike(param->GetType())) continue;
        auto& proof = formals[param.get()];
        proof.seen = true;
        if (!known || !actuals[i] || counts[actuals[i]] != 1) {
          ++proof.pending;  // Unknown or repeated actual can never discharge this site.
        } else if (!facts.fresh.count(actuals[i])) {
          ++proof.pending;
          inputs.at(actuals[i]).forwarded.push_back(&proof);
        }
      }
    };
    for (const auto& call : facts.calls) observe(call);
    for (const auto& submit : facts.submits) observe(submit);
  }

  std::vector<ParameterProof*> ready;
  for (auto& [func, params] : proofs) {
    for (auto& [param, proof] : params) {
      if (proof.Independent()) ready.push_back(&proof);
    }
  }
  while (!ready.empty()) {
    auto* proof = ready.back();
    ready.pop_back();
    for (auto* next : proof->forwarded) {
      if (--next->pending == 0) ready.push_back(next);
    }
  }
  return proofs;
}

// Record facts once on the original SSA tree, before removing any uses.
class StoreFacts final : public IRVisitor {
 public:
  std::unordered_map<const Var*, ExprPtr> definitions;
  std::unordered_map<const Var*, VarPtr> products;
  std::unordered_map<const Var*, const Var*> aliases;
  std::unordered_map<const Var*, const Var*> outputs;
  std::unordered_map<const Var*, size_t> output_operands;
  bool unknown_access = false;
  std::vector<SeqStmtsPtr> blocks;

  bool CubeAvailable(const ExprPtr& expr) const { return !unavailable_.count(expr.get()); }

  // A bare binding, yield or return forwards the buffer. An occurrence
  // inside an expression consumes it, including nested tuples and submits.
  void VisitExpr(const ExprPtr& expr) override {
    const auto* parent = parent_;
    if (const auto* root = Output(expr); parent && root) {
      ++output_operands[root];
    }
    parent_ = expr.get();
    IRVisitor::VisitExpr(expr);
    parent_ = parent;
    if (parent && !CubeAvailable(expr)) unavailable_.insert(parent);
  }

  bool SingleUse(const Var* var) const {
    const auto count = uses.find(var);
    return count != uses.end() && count->second == 1;
  }

  // A validity update can change the descriptor shared by an entire
  // in-place reduction. Walk only single-use links. Distinct candidates
  // stop at their first shared link, keeping the total work linear.
  bool PrivateProduct(const VarPtr& source) const {
    auto current = source.get();
    while (current) {
      if (!SingleUse(current)) return false;
      const auto link = aliases.find(current);
      if (link == aliases.end()) {
        const auto def = definitions.find(current);
        return products.count(current) ||
               (def != definitions.end() && IsOp(As<Call>(def->second), "tile.create"));
      }
      current = link->second;
    }
    return false;
  }

  const Var* Output(const ExprPtr& value) const {
    const auto it = outputs.find(AsVarLike(value).get());
    return it == outputs.end() ? nullptr : it->second;
  }

 private:
  std::unordered_map<const Var*, size_t> uses;
  const Expr* parent_ = nullptr;
  std::unordered_set<const Expr*> unavailable_;

  // A merge of different buffers loses the unique writeback root.
  void MergeOutputs(const VarPtr& result, const ExprPtr& a, const ExprPtr& b) {
    const auto left = Output(a);
    const auto right = Output(b);
    if (left == right) {
      if (left) outputs.emplace(result.get(), left);
    } else {
      unknown_access = true;
    }
  }

  void VisitVarLike_(const VarPtr& var) override {
    ++uses[var.get()];
    IRVisitor::VisitVarLike_(var);
  }

  void VisitExpr_(const IterArgPtr& var) override { VisitVarLike_(var); }

  // Even for a dynamic trip count, an in-place accumulation ties the seed,
  // iteration argument and result to the same Acc storage. Require the
  // seed to be private scratch or an already proven accumulator.
  bool CarriesAccumulator(const IterArgPtr& arg, const VarPtr& yielded) const {
    const auto def = definitions.find(yielded.get());
    if (def == definitions.end()) return false;
    const auto call = As<Call>(def->second);
    const auto* entry = call ? LookupOpEntry(call->op_) : nullptr;
    if (!entry) return false;
    const auto reuse = entry->GetOutputReusesInputArg();
    if (!reuse || *reuse >= call->args_.size() || call->args_[*reuse] != arg) return false;
    const auto seed = AsVarLike(arg->initValue_);
    if (!seed) return false;
    if (products.count(seed.get())) return true;
    const auto init = definitions.find(seed.get());
    const auto type = As<TileType>(seed->GetType());
    return init != definitions.end() && IsOp(As<Call>(init->second), "tile.create") && type &&
           (!type->GetMemorySpace() || type->GetMemorySpace() == MemorySpace::Acc) && !type->memref_;
  }

  void VisitStmt_(const ForStmtPtr& loop) override {
    const auto first_block = blocks.size();
    for (const auto& arg : loop->iter_args_) {
      VisitExpr(arg->initValue_);
      // Scalar, array and tuple carries can all hide Vector updates on
      // the back edge. Only buffer carries have separate provenance checks.
      const auto type = arg->GetType();
      if ((!As<TileType>(type) && !As<TensorType>(type)) || !CubeAvailable(arg->initValue_)) {
        unavailable_.insert(arg.get());
      }
      RememberAlias(arg, arg->initValue_);
    }
    for (const auto& [key, value] : loop->attrs_) {
      ForEachAttrExpr(value, [this](const ExprPtr& expr) { VisitExpr(expr); });
    }
    IRVisitor::VisitStmt_(loop);
    const bool cube_bounds =
        CubeAvailable(loop->start_) && CubeAvailable(loop->stop_) && CubeAvailable(loop->step_);
    if (!cube_bounds) blocks.resize(first_block);
    const auto start = As<ConstInt>(loop->start_);
    const auto stop = As<ConstInt>(loop->stop_);
    for (size_t i = 0; i < loop->return_vars_.size(); ++i) {
      const auto& result = loop->return_vars_[i];
      // The base visitor also visits both definitions.
      --uses[result.get()];
      --uses[loop->iter_args_[i].get()];
      const auto& value = loop->body_->yield_values_[i];
      MergeOutputs(result, loop->iter_args_[i], value);
      if (!cube_bounds || !CubeAvailable(loop->iter_args_[i]) || !CubeAvailable(value)) {
        unavailable_.insert(result.get());
      }
      const auto yielded = AsVarLike(value);
      if (!yielded) continue;
      aliases.emplace(result.get(), yielded.get());
      const auto product = products.find(yielded.get());
      const bool nonempty = start && stop && start->value_ < stop->value_ && Constant(loop->step_) > 0;
      if (product != products.end() && (nonempty || CarriesAccumulator(loop->iter_args_[i], yielded))) {
        products.emplace(result.get(), product->second);
      }
    }
  }

  void VisitStmt_(const WhileStmtPtr& loop) override {
    for (const auto& arg : loop->iter_args_) {
      VisitExpr(arg->initValue_);
      if (const auto* root = Output(arg->initValue_)) ++output_operands[root];
    }
    IRVisitor::VisitStmt_(loop);
    for (const auto& result : loop->return_vars_) unavailable_.insert(result.get());
  }

  void RememberAlias(const VarPtr& var, const ExprPtr& value) {
    if (const auto source = AsVarLike(value)) {
      aliases.emplace(var.get(), source.get());
      if (auto out = Output(source)) outputs.emplace(var.get(), out);
    }
  }

  void VisitStmt_(const IfStmtPtr& branch) override {
    const auto first_block = blocks.size();
    IRVisitor::VisitStmt_(branch);
    if (!CubeAvailable(branch->condition_)) blocks.resize(first_block);
    for (size_t i = 0; i < branch->return_vars_.size(); ++i) {
      const auto& result = branch->return_vars_[i];
      const auto& left = branch->then_body_->yield_values_[i];
      const auto& right = branch->else_body_->yield_values_[i];
      MergeOutputs(result, left, right);
      if (!CubeAvailable(branch->condition_) || !CubeAvailable(left) || !CubeAvailable(right)) {
        unavailable_.insert(result.get());
      }
    }
  }

  void VisitStmt_(const SimtLaunchStmtPtr& launch) override {
    // Launch operands have no parent Call. A SIMT helper can read or
    // overwrite GM on Vector, including through a post-store SSA name.
    for (const auto& arg : launch->args_) {
      if (AsTensorTypeLike(arg->GetType())) unknown_access = true;
    }
    IRVisitor::VisitStmt_(launch);
    for (const auto& result : launch->results_) unavailable_.insert(result.get());
  }

  void VisitStmt_(const AssignStmtPtr& stmt) override {
    definitions.emplace(stmt->var_.get(), stmt->value_);
    VisitExpr(stmt->value_);
    if (!CubeAvailable(stmt->value_)) unavailable_.insert(stmt->var_.get());
    const auto call = As<Call>(stmt->value_);
    if (call && !LookupOpEntry(call->op_)) return;
    RememberAlias(stmt->var_, op_predicates::GetBufferAliasSource(stmt->value_));
    if (ProducesAccumulator(call)) {
      products.emplace(stmt->var_.get(), stmt->var_);
    } else if (const auto alias = AsVarLike(stmt->value_)) {
      const auto product = products.find(alias.get());
      if (product != products.end() && SameTile(alias, stmt->var_)) {
        products.emplace(stmt->var_.get(), product->second);
      }
    }
  }

  void VisitExpr_(const CallPtr& call) override {
    // A write without a proven root could affect any ordering group.
    if (IsOp(call, "tile.store") && call->args_.size() >= 3 && !Output(call->args_[2])) {
      unknown_access = true;
    }
    // Scalar computation must survive the Cube/Vector split. Before memory
    // inference a tile input can still move to Vec, even from Acc, so the
    // producer's current placement cannot prove a tile read runs on Cube.
    if (As<ScalarType>(call->GetType())) {
      using core_affinity::CoreAffinity;
      const auto side = core_affinity::ClassifyCallAffinity(call);
      if (side == CoreAffinity::VECTOR || side == CoreAffinity::MIXED || inside_scope_ ||
          !LookupOpEntry(call->op_)) {
        unavailable_.insert(call.get());
      }
      for (const auto& arg : call->args_) {
        if (As<TileType>(arg->GetType())) unavailable_.insert(call.get());
      }
    }
    for (const auto& [key, value] : call->kwargs_) {
      ForEachAttrExpr(value, [this](const ExprPtr& expr) { VisitExpr(expr); });
    }
    IRVisitor::VisitExpr_(call);
  }

  void VisitStmt_(const SeqStmtsPtr& block) override {
    if (!inside_scope_) blocks.push_back(block);
    IRVisitor::VisitStmt_(block);
  }

  // Count captures even inside explicitly placed scopes, without changing
  // execution ownership there. Nested ordinary loops and branches are local
  // straight-line regions in their own right.
  bool inside_scope_ = false;

 public:
  void VisitStmt(const StmtPtr& stmt) override {
    const bool saved = inside_scope_;
    if (!As<SeqStmts>(stmt) && !As<ForStmt>(stmt) && !As<IfStmt>(stmt) && !As<AssignStmt>(stmt)) {
      inside_scope_ = true;
    }
    IRVisitor::VisitStmt(stmt);
    inside_scope_ = saved;
  }
};

bool DenseAcc(const TileTypePtr& tile) {
  if (!tile || tile->dtype_ != DataType::FP32 || tile->memref_ || tile->shape_.size() != 2 ||
      (tile->GetMemorySpace() && tile->GetMemorySpace() != MemorySpace::Acc)) {
    return false;
  }
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  auto expected = tile_view_semantics::GetImplicitTileView(tile->shape_, tile->GetMemorySpace());
  if (view.valid_shape.size() != 2 || Constant(view.valid_shape[1]) != Constant(tile->shape_[1])) {
    return false;
  }
  expected.valid_shape = view.valid_shape;
  // The store reads the producer's pitch. Normal compact derives it from
  // the original valid rows, which must survive the entire path unchanged.
  if (view.compact == CompactMode::normal) expected.compact = view.compact;
  return view == expected;
}

// Return a value with the proven Acc type for CheckOpSupport. The actual
// replacement must still use the in-scope SSA value, never a loop-local var.
VarPtr AccSource(const VarPtr& source, const StoreFacts& facts) {
  if (!source) return nullptr;
  const auto tile = As<TileType>(source->GetType());
  if (!DenseAcc(tile)) return nullptr;
  // PTO-ISA A5 CheckStaticAcc for ND stores. The physical box geometry
  // below is independent of these bounds on the instruction's valid extent.
  const auto rows = Constant(tile->shape_[0]);
  const auto cols = Constant(tile->shape_[1]);
  if (rows <= 0 || rows > 8192 || cols <= 0 || cols > 4095) return nullptr;

  const auto product = facts.products.find(source.get());
  if (product != facts.products.end()) {
    const auto acc = As<TileType>(product->second->GetType());
    if (!DenseAcc(acc) || !SameShape(tile, acc)) return nullptr;
    const auto src_view = tile_view_semantics::GetEffectiveTileView(*tile);
    const auto acc_view = tile_view_semantics::GetEffectiveTileView(*acc);
    if (src_view.compact != acc_view.compact ||
        !tile_view_semantics::ShapeExprListsEquivalent(src_view.valid_shape, acc_view.valid_shape)) {
      return nullptr;
    }
    return product->second;
  }

  const auto def = facts.definitions.find(source.get());
  if (def == facts.definitions.end() || tile->tile_view_ || tile->GetMemorySpace() != MemorySpace::Acc) {
    return nullptr;
  }
  const auto slice = As<Call>(def->second);
  if (!IsOp(slice, "tile.slice") || slice->args_.size() != 3 || !slice->kwargs_.empty()) return nullptr;
  const auto base = AsVarLike(slice->args_[0]);
  if (!base || !facts.products.count(base.get())) return nullptr;
  const auto parent = As<TileType>(base->GetType());
  const auto offsets = As<MakeTuple>(slice->args_[2]);
  const auto shape = As<MakeTuple>(slice->args_[1]);
  if (!DenseAcc(parent) || parent->tile_view_ || !offsets || offsets->elements_.size() != 2 || !shape ||
      !tile_view_semantics::ShapeExprListsEquivalent(shape->elements_, tile->shape_)) {
    return nullptr;
  }
  // A zero-copy L0C subview must preserve the physical column pitch and
  // start at a box boundary. A whole product has no subview restriction.
  const auto window = tile_view_semantics::GetAccumulatorTileGeometry(*tile);
  const auto full = tile_view_semantics::GetAccumulatorTileGeometry(*parent);
  const auto col = Constant(offsets->elements_[1]);
  if (!window || !full || window->col_stride != full->col_stride || Constant(offsets->elements_[0]) != 0 ||
      col < 0 || col % full->box.cols != 0 || col > Constant(parent->shape_[1]) - cols) {
    return nullptr;
  }
  return source;
}

bool PlainDestination(const CallPtr& store, const TileTypePtr& window, DataType output_dtype,
                      const StoreFacts& facts) {
  const auto dst = AsVarLike(store->args_[2]);
  if (!dst || !facts.outputs.count(dst.get())) return false;
  // Exact kind excludes distributed windows, whose storage belongs to another ABI.
  const auto type = As<TensorType>(dst->GetType());
  const auto offsets = As<MakeTuple>(store->args_[1]);
  if (!type || type->dtype_ != output_dtype || type->memref_ || type->tensor_view_ ||
      type->shape_.size() != 2 || !offsets || offsets->elements_.size() != 2) {
    return false;
  }
  // ND writeback takes the dense GM row stride as an int. Preserve both
  // offsets verbatim. Dynamic origins have the same in-bounds precondition
  // as the original full store, independent of the launch index expression.
  const auto pitch = Constant(type->shape_[1]);
  // A5 TSTORE requires ND row widths in whole 32-byte blocks.
  const auto bytes = static_cast<int64_t>(output_dtype.GetByte());
  if (pitch <= 0 || pitch > std::numeric_limits<int32_t>::max() || (pitch * bytes) % 32 != 0 ||
      (Constant(window->shape_[1]) * bytes) % 32 != 0) {
    return false;
  }
  for (size_t axis = 0; axis < 2; ++axis) {
    const auto extent = As<ConstInt>(type->shape_[axis]);
    const auto origin = As<ConstInt>(offsets->elements_[axis]);
    const auto size = Constant(window->shape_[axis]);
    if (origin && origin->value_ < 0) return false;
    if (extent && (extent->value_ < size || (origin && origin->value_ > extent->value_ - size))) return false;
  }
  return true;
}

// Commit the whole group in source order or keep all writes on their
// original cores. Moving only some writes could reorder overlapping stores.
struct Plan {
  std::vector<const AssignStmt*> remove;
  std::vector<std::pair<const AssignStmt*, AssignStmtPtr>> replace;
  size_t stores = 0;
  size_t operands = 0;
};

struct CastPath {
  AssignStmtPtr validity;
  std::vector<const AssignStmt*> remove;
};

AssignStmtPtr FindCast(const std::vector<StmtPtr>& stmts, size_t index, VarPtr current,
                       const StoreFacts& facts, CastPath& path) {
  // Walk the single-use path within this block. Only scalar arithmetic can
  // intervene. In particular do not move a read across another tile op,
  // submit, call, synchronization, scope or control-flow boundary.
  while (index && current) {
    auto stmt = As<AssignStmt>(stmts[--index]);
    if (!stmt) return nullptr;
    if (stmt->var_ != current) {
      if (!As<ScalarType>(stmt->var_->GetType()) || As<Call>(stmt->value_) || As<Submit>(stmt->value_)) {
        return nullptr;
      }
      continue;
    }
    if (!facts.SingleUse(current.get())) return nullptr;
    if (const auto alias = AsVarLike(stmt->value_)) {
      if (!SameTile(alias, current)) return nullptr;
      path.remove.push_back(stmt.get());
      current = alias;
      continue;
    }
    const auto call = As<Call>(stmt->value_);
    if (!call || !LookupOpEntry(call->op_) || !call->attrs_.empty()) return nullptr;
    if (!path.validity && IsOp(call, "tile.set_validshape") && call->args_.size() == 3 &&
        call->kwargs_.empty()) {
      // InitMemRef must still validate a user-pinned alias against its
      // source, even when the validity update itself would be redundant.
      const auto type = As<TileType>(stmt->var_->GetType());
      if (!type || type->memref_) return nullptr;
      path.validity = stmt;
      current = AsVarLike(call->args_[0]);
      continue;
    }
    if (!IsOp(call, "tile.cast") || call->args_.size() != 1 || call->kwargs_.size() != 2 ||
        !IsImplicitSaturationRintCast(call)) {
      return nullptr;
    }
    return stmt;
  }
  return nullptr;
}

void PlanStore(const std::vector<StmtPtr>& stmts, size_t index, const StoreFacts& facts,
               const backend::Backend& target, Plan& plan) {
  const auto write = As<AssignStmt>(stmts[index]);
  const auto store = As<Call>(write->value_);
  if (!store->kwargs_.empty() || !facts.CubeAvailable(store)) return;
  CastPath path;
  const auto cast = FindCast(stmts, index, AsVarLike(store->args_[0]), facts, path);
  if (!cast) return;
  const auto call = As<Call>(cast->value_);
  const auto source = AsVarLike(call->args_[0]);
  const auto acc = AccSource(source, facts);
  if (!acc) return;
  const auto tile = As<TileType>(source->GetType());
  const auto converted = As<TileType>(cast->var_->GetType());
  const auto output_dtype = call->GetKwarg<DataType>("target_type");
  if (output_dtype == tile->dtype_ || !CubeWritebackSupportsDataType(tile->dtype_, output_dtype) ||
      !SameShape(converted, tile) || converted->dtype_ != output_dtype || converted->memref_ ||
      converted->GetMemorySpace() != MemorySpace::Vec ||
      !PlainDestination(store, tile, output_dtype, facts)) {
    return;
  }
  auto expected = tile_view_semantics::GetEffectiveTileView(*tile);
  expected.fractal = TileView{}.fractal;
  if (tile_view_semantics::GetEffectiveTileView(*converted) != expected) return;

  auto replacement = MutableCopy(store);
  replacement->args_[0] = acc;
  if (target.CheckOpSupport(replacement).status != backend::OpSupportStatus::Supported) return;
  replacement->args_[0] = source;
  if (const auto& validity = path.validity) {
    if (!facts.CubeAvailable(validity->value_)) return;
    const auto valid = As<Call>(validity->value_);
    if (Constant(valid->args_[2]) != Constant(tile->shape_[1])) return;
    const std::vector<ExprPtr> shape{valid->args_[1], valid->args_[2]};
    if (tile_view_semantics::ShapeExprListsEquivalent(expected.valid_shape, shape)) {
      path.remove.push_back(validity.get());
    } else {
      // Changing an Acc descriptor is observable by aliases. Only narrow
      // a full, private, non-compact product. A compact producer's physical
      // column pitch already depends on its original valid row count.
      if (expected.compact != CompactMode::null || !facts.products.count(source.get()) ||
          !facts.PrivateProduct(source) ||
          !tile_view_semantics::ShapeExprListsEquivalent(expected.valid_shape, tile->shape_)) {
        return;
      }
      auto args = valid->args_;
      args[0] = source;
      auto narrowed = OpRegistry::GetInstance().Create(valid->op_->name_, args, valid->kwargs_, valid->span_);
      const auto& old = validity->var_;
      auto var = std::make_shared<Var>(old->name_hint_, narrowed->GetType(), old->span_);
      auto binding = MutableCopy(validity);
      binding->var_ = var;
      binding->value_ = narrowed;
      plan.replace.emplace_back(validity.get(), binding);
      replacement->args_[0] = var;
    }
  }
  auto result = MutableCopy(write);
  result->value_ = replacement;
  plan.replace.emplace_back(write.get(), result);
  plan.remove.insert(plan.remove.end(), path.remove.begin(), path.remove.end());
  plan.remove.push_back(cast.get());
  ++plan.stores;
}

class ApplyPlans final : public IRMutator {
 public:
  std::unordered_map<const AssignStmt*, AssignStmtPtr> edits;

 private:
  StmtPtr VisitStmt_(const AssignStmtPtr& stmt) override {
    const auto it = edits.find(stmt.get());
    if (it == edits.end()) return stmt;
    if (it->second) return it->second;
    return std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, stmt->span_);
  }
};

FunctionPtr FoldEpilogue(const FunctionPtr& func, const backend::Backend& target,
                         const ParameterProofs& proofs) {
  StoreFacts facts;
  // All parameters without a proof share one ordering group. InOut operands
  // participate in ordering, but only write-only Out stores may be replaced.
  std::vector<Plan> plans(1);
  std::unordered_map<const Var*, size_t> groups;
  std::unordered_set<const Var*> destinations;
  for (size_t i = 0; i < func->params_.size(); ++i) {
    const auto* param = func->params_[i].get();
    if (func->param_directions_[i] == ParamDirection::In) continue;
    facts.outputs.emplace(param, param);
    // Group zero preserves order among all possibly overlapping writes.
    const auto index = proofs.at(param).Independent() ? plans.size() : 0;
    if (index) plans.emplace_back();
    groups.emplace(param, index);
    if (func->param_directions_[i] == ParamDirection::Out) destinations.insert(param);
  }
  facts.VisitFunction(func);
  if (facts.unknown_access) return func;

  for (const auto& [root, count] : facts.output_operands) plans[groups.at(root)].operands += count;
  for (const auto& block : facts.blocks) {
    const auto& stmts = block->stmts_;
    for (size_t i = 0; i < stmts.size(); ++i) {
      const auto stmt = As<AssignStmt>(stmts[i]);
      const auto store = stmt ? As<Call>(stmt->value_) : nullptr;
      if (!IsOp(store, "tile.store") || !LookupOpEntry(store->op_) || store->args_.size() != 3) continue;
      const auto* root = facts.Output(store->args_[2]);
      if (destinations.count(root)) PlanStore(stmts, i, facts, target, plans[groups.at(root)]);
    }
  }
  ApplyPlans apply;
  for (const auto& plan : plans) {
    if (plan.stores == 0 || plan.stores != plan.operands) continue;
    for (auto stmt : plan.remove) apply.edits.emplace(stmt, nullptr);
    apply.edits.insert(plan.replace.begin(), plan.replace.end());
  }
  return apply.edits.empty() ? func : apply.VisitFunction(func);
}

ProgramPtr FoldProgram(const ProgramPtr& program) {
  if (std::none_of(program->functions_.begin(), program->functions_.end(),
                   [](const auto& entry) { return entry.second->func_type_ == FunctionType::InCore; })) {
    return program;
  }
  const auto* target = PassContext::CurrentBackend();
  if (target->GetExtension<backend::AscendTargetSpec>() != &backend::GetAscend950TargetSpec()) return program;
  const auto proofs = AnalyzeParameters(program);
  auto result = MutableCopy(program);
  for (auto& [gv, func] : result->functions_) {
    if (func->func_type_ == FunctionType::InCore) func = FoldEpilogue(func, *target, proofs.at(func.get()));
  }
  return result;
}

}  // namespace

Pass FoldFixpipeStoreCast() {
  // Same property-preserving contract as the immediately preceding slice pass.
  return CreateProgramPass(FoldProgram, "FoldFixpipeStoreCast", kCanonicalizeTileSliceProperties);
}

}  // namespace pypto::ir::pass
