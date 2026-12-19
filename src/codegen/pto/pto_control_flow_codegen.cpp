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

#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "src/codegen/pto/pto_function_state.h"
#include "src/codegen/pto/pto_tile_storage_plan.h"
#include "src/codegen/pto/reg_emitter.h"
#include "src/codegen/pto/tile_shape_verifier.h"

namespace pypto {
namespace codegen {

using ir::As;
using ir::ControlFlowBodyPtr;
using ir::EvalStmtPtr;
using ir::ForStmtPtr;
using ir::IfStmtPtr;
using ir::ScalarType;
using ir::StmtPtr;
using ir::TensorType;
using ir::TileType;
using ir::WhileStmtPtr;

/// Join a vector of strings with ", " separator
static std::string JoinCommaSep(const std::vector<std::string>& items) {
  std::ostringstream oss;
  for (size_t i = 0; i < items.size(); ++i) {
    if (i > 0) oss << ", ";
    oss << items[i];
  }
  return oss.str();
}

/// Join pairs of strings as "a sep b" with ", " between pairs
static std::string JoinPairs(const std::vector<std::string>& lhs, const std::string& sep,
                             const std::vector<std::string>& rhs) {
  INTERNAL_CHECK(lhs.size() == rhs.size()) << "Internal error: JoinPairs size mismatch";
  std::ostringstream oss;
  for (size_t i = 0; i < lhs.size(); ++i) {
    if (i > 0) oss << ", ";
    oss << lhs[i] << sep << rhs[i];
  }
  return oss.str();
}

// ========================================================================
// Statement visitors - Control flow
// ========================================================================

void PTOCodegen::VisitStmt_(const EvalStmtPtr& op) {
  INTERNAL_CHECK(op != nullptr) << "Internal error: null EvalStmt";
  INTERNAL_CHECK_SPAN(op->expr_ != nullptr, op->span_) << "Internal error: EvalStmt has null expression";
  if (auto call = As<ir::Call>(op->expr_); call && ir::IsOp(call, "reg.mem_bar")) {
    INTERNAL_CHECK_SPAN(reg_emitter_->InsideRegScope(), op->span_) << "reg.mem_bar requires RegScope";
    // Validate raw/deserialized calls too; barriers have no SSA result.
    const auto validated =
        ir::OpRegistry::GetInstance().Create(call->op_->name_, call->args_, call->kwargs_, call->span_);
    Emit("pto.mem_bar \"" + validated->GetKwarg<std::string>("kind") + "\"");
    return;
  }
  VisitExpr(op->expr_);
}

void PTOCodegen::VisitControlFlowBody(const ControlFlowBodyPtr& op) {
  VisitStmt(op->stmts_);

  if (op->yield_values_.empty()) {
    return;
  }

  std::vector<std::string> yielded_values;
  for (const auto& expr : op->yield_values_) {
    // Tensors are mutable references: a branch may yield either a freshly
    // stored-into tensor (bound to its tensor_view) or the unchanged input (a
    // param bound only to its base ptr). Normalize tensor yields to the
    // canonical tensor_view so consumers — notably the IfStmt in-place
    // return_var binding — see a consistent SSA across branches that aliases
    // the same concrete make_tensor_view (issue #1533). For/While loops keep
    // only scalar yields, so this does not affect their lowering.
    if (ir::AsTensorTypeLike(expr->GetType())) {
      if (auto tensor_var = ir::AsVarLike(expr)) {
        // Only normalize when a tensor_view is actually registered. Some
        // tensors (e.g. return-value / loop phis without a make_tensor_view)
        // have no view at yield time; for those fall through to the default
        // expr lowering rather than hard-failing in GetOrCreateTensorView.
        if (std::string view = TryGetTensorView(tensor_var); !view.empty()) {
          // Cache view → base ptr so an IfStmt rebinding its phi return_var to
          // this shared view can also restore the base ptr (else
          // GetTensorBasePtr would fall back to the view SSA). Both branches
          // yield the same backing, so the recorded base ptr is consistent.
          if (!fs_->cross_core.fifo_entries.count(view)) {
            fs_->views.view_ssa_to_base_ptr[view] = GetTensorBasePtr(tensor_var);
          }
          if (As<ir::DistributedTensorType>(expr->GetType())) {
            INTERNAL_CHECK_SPAN(!GetCommCtxSSAFor(tensor_var.get()).empty(), op->span_)
                << "Internal error: yielded DistributedTensor '" << tensor_var->name_hint_
                << "' has no CommContext binding";
          }
          yielded_values.push_back(view);
          continue;
        }
      }
    }
    VisitExpr(expr);
    yielded_values.push_back(fs_->core.current_expr_value);
    fs_->core.current_expr_value = "";
  }
  fs_->core.yield_buffer = yielded_values;
}

// Tensor loop carries are lowered as in-place references bound to the loop
// initializer. Reject a rebind to a different GM window before discarding
// tensor yields; otherwise the next iteration would silently use the old origin.
void PTOCodegen::CheckLoopTensorYields(const std::vector<ir::IterArgPtr>& iter_args,
                                       const ir::Span& span) const {
  if (fs_->views.window_origins.empty() && fs_->cross_core.fifo_entries.empty()) return;
  for (size_t i = 0; i < iter_args.size() && i < fs_->core.yield_buffer.size(); ++i) {
    if (!ir::AsTensorTypeLike(iter_args[i]->GetType())) continue;
    const auto init_view = TryGetTensorView(iter_args[i]);
    if (fs_->cross_core.fifo_entries.count(init_view) ||
        fs_->cross_core.fifo_entries.count(fs_->core.yield_buffer[i])) {
      CHECK_SPAN(init_view == fs_->core.yield_buffer[i], span)
          << "An InCore loop-carried GM FIFO entry must keep its acquired descriptor";
      continue;
    }
    const auto yielded = fs_->views.view_ssa_to_base_ptr.find(fs_->core.yield_buffer[i]);
    if (yielded != fs_->views.view_ssa_to_base_ptr.end()) {
      const auto init = GetTensorBasePtr(iter_args[i]);
      if (!fs_->views.window_origins.count(init) && !fs_->views.window_origins.count(yielded->second)) {
        continue;
      }
      CHECK_SPAN(yielded->second == init, span)
          << "An InCore loop-carried tensor must keep its GM origin; construct the window inside each "
             "iteration";
    }
  }
}

std::string PTOCodegen::GetScalarIterArgTypeString(
    const std::shared_ptr<const ScalarType>& scalar_type) const {
  CHECK(scalar_type) << "PTOCodegen requires a valid ScalarType for iter_arg/result emission";
  return GetTypeString(scalar_type->dtype_);
}

namespace {
// A ScopeStmt subtype (InCoreScopeStmt, SpmdScopeStmt, ...) has its own
// ObjectKind, so As<ScopeStmt> misses it; match the whole family by base type.
std::shared_ptr<const ir::ScopeStmt> AsScope(const StmtPtr& s) {
  return std::dynamic_pointer_cast<const ir::ScopeStmt>(s);
}

// True when `var` is defined lexically inside `body` — an AssignStmt result, a
// loop iter-arg/return-var, or a nested control-flow return-var — i.e. a
// branch-local value whose handle can be safely re-pointed at the phi buffer. A
// yield source that is NOT branch-local (a function param / outer-scope tile
// threaded through the branch unchanged) must not be re-bound: its handle is read
// elsewhere, so re-pointing it would corrupt those reads.
bool IsDefinedInBranch(const ir::Var* var, const StmtPtr& body) {
  if (!body || !var) return false;
  if (auto assign = As<ir::AssignStmt>(body)) {
    // Only a real op producer (Call value) writes a fresh buffer we may re-point.
    // A bare-var alias (`r = a`) or a view writes nothing at its own handle, so
    // re-pointing it would leave the phi buffer unwritten — the tmov fallback in
    // emit_branch copies those into the phi handle instead.
    if (assign->var_.get() != var) return false;
    auto call = As<ir::Call>(assign->value_);
    if (!call || !call->op_) return false;
    // A zero-copy view (inherit-input: tile.reshape, tile.slice, ...) IS the
    // "view" the comment above excludes. Its codegen emits nothing when the target
    // handle already carries the result type, so re-pointing it at the phi handle
    // leaves the phi buffer unwritten. `[N, 1]` col-vector carries always hit this:
    // their elementwise ops run on a `[1, N]` row-major view and the branch yields
    // the reshape back, not the op result.
    auto& registry = ir::OpRegistry::GetInstance();
    if (registry.IsRegistered(call->op_->name_) &&
        registry.GetEntry(call->op_->name_).OutputMemoryInheritsInput()) {
      return false;
    }
    return true;
  }
  if (auto seq = As<ir::SeqStmts>(body)) {
    for (const auto& s : seq->stmts_) {
      if (IsDefinedInBranch(var, s)) return true;
    }
    return false;
  }
  if (auto for_stmt = As<ir::ForStmt>(body)) {
    for (const auto& ia : for_stmt->iter_args_) {
      if (ia.get() == var) return true;
    }
    for (const auto& rv : for_stmt->return_vars_) {
      if (rv.get() == var) return true;
    }
    return IsDefinedInBranch(var, for_stmt->body_->stmts_);
  }
  if (auto while_stmt = As<ir::WhileStmt>(body)) {
    for (const auto& ia : while_stmt->iter_args_) {
      if (ia.get() == var) return true;
    }
    for (const auto& rv : while_stmt->return_vars_) {
      if (rv.get() == var) return true;
    }
    return IsDefinedInBranch(var, while_stmt->body_->stmts_);
  }
  if (auto if_stmt = As<ir::IfStmt>(body)) {
    for (const auto& rv : if_stmt->return_vars_) {
      if (rv.get() == var) return true;
    }
    if (IsDefinedInBranch(var, if_stmt->then_body_->stmts_)) return true;
    return if_stmt->HasElse() && IsDefinedInBranch(var, if_stmt->else_body_->stmts_);
  }
  if (auto scope = AsScope(body)) return IsDefinedInBranch(var, scope->body_);
  return false;
}
}  // namespace

std::string PTOCodegen::GetValueCarryTypeString(const ir::TypePtr& type) const {
  if (auto reg = As<ir::RegType>(type)) {
    return reg_emitter_->GetRegTypeString(reg);
  }
  return GetScalarIterArgTypeString(As<ScalarType>(type));
}

void PTOCodegen::VisitStmt_(const IfStmtPtr& op) {
  INTERNAL_CHECK(op != nullptr) << "Internal error: null IfStmt";
  INTERNAL_CHECK_SPAN(op->condition_ != nullptr, op->span_) << "Internal error: IfStmt has null condition";
  INTERNAL_CHECK_SPAN(op->then_body_ != nullptr, op->span_) << "Internal error: IfStmt has null then_body";

  auto emit_else = [&](size_t entry, const auto& emit_body) {
    // With no else body, the entry is also the exit of the untaken path.
    const size_t then_exit = tile_shape_verifier_->SwitchToElse(entry);
    emit_body();
    tile_shape_verifier_->JoinBranch(then_exit);
  };

  // Evaluate condition
  VisitExpr(op->condition_);
  std::string condition = fs_->core.current_expr_value;
  fs_->core.current_expr_value = "";

  if (op->return_vars_.empty()) {
    // Simple scf.if (no return values)
    EmitStructural("scf.if " + condition + " {");
    IncreaseIndent();
    const size_t shape_entry = tile_shape_verifier_->EnterBranch();
    VisitControlFlowBody(op->then_body_);
    DecreaseIndent();

    emit_else(shape_entry, [&] {
      if (op->HasElse()) {
        EmitStructural("} else {");
        IncreaseIndent();
        VisitControlFlowBody(op->else_body_);
        DecreaseIndent();
      }
    });
    EmitStructural("}");
  } else {
    // Like loops, keep allocated tile return values out of scf.if results. Pre-declare
    // tile buffers for return_vars using the canonical MemRef address (assigned
    // by MemoryReuse). Scalars, registers and borrowed tile handles use SSA
    // results instead of allocating a destination.
    // MemoryReuse's YieldFixupMutator ensures all branch yields already share
    // the return_var's canonical MemRef, so no codegen-level tmov is needed.
    std::vector<bool> returns_via_scf(op->return_vars_.size(), false);
    std::vector<std::string> scf_return_names;
    std::vector<std::string> scf_return_types;
    std::vector<std::pair<std::string, AllocTileOperands>> deferred_tile_valid_shapes;
    const auto then_yield = op->then_body_;
    const auto else_yield = op->else_body_;

    for (size_t i = 0; i < op->return_vars_.size(); ++i) {
      const auto& return_var = op->return_vars_[i];
      if (As<ScalarType>(return_var->GetType()) || As<ir::RegType>(return_var->GetType())) {
        std::string ret_name = NewNamedTemp(return_var->name_hint_);
        BindVarToMlir(return_var, ret_name);
        scf_return_names.push_back(ret_name);
        scf_return_types.push_back(GetValueCarryTypeString(return_var->GetType()));
        returns_via_scf[i] = true;
      } else if (auto tile_type = As<TileType>(return_var->GetType())) {
        if (reg_emitter_->InsideRegScope()) {
          // The RegScope pre-scan proved both arms alias one external view and
          // bound this result to its dominating handle. Keep that alias rather
          // than creating a phi buffer and copying Tiles inside vecscope.
          INTERNAL_CHECK_SPAN(fs_->core.var_to_mlir.count(GetVarKey(return_var)), op->span_)
              << "Register Tile branch result lacks a prepared external handle";
          continue;
        }
        const auto then_value = then_yield && i < then_yield->yield_values_.size()
                                    ? ir::AsVarLike(then_yield->yield_values_[i])
                                    : nullptr;
        const auto else_value = else_yield && i < else_yield->yield_values_.size()
                                    ? ir::AsVarLike(else_yield->yield_values_[i])
                                    : nullptr;
        // An L0 operand may be a branch-local producer, a padding-only view,
        // or another if result. PTOAS must carry the selected descriptor;
        // copying into a common allocation would require an illegal L0 move.
        const bool matrix_handle = !emit_tile_addr_ && (tile_type->memory_space_ == ir::MemorySpace::Left ||
                                                        tile_type->memory_space_ == ir::MemorySpace::Right);
        if (!tile_type->memref_ || matrix_handle) {
          // If both arms yield the same already-bound descriptor, it dominates
          // the join. Keep its TPOP provenance and runtime valid shape so a
          // subsequent dynamic view can replay directly from that descriptor.
          if (!tile_type->memref_ && then_value && else_value) {
            const auto then_it = fs_->core.var_to_mlir.find(GetVarKey(then_value));
            const auto else_it = fs_->core.var_to_mlir.find(GetVarKey(else_value));
            if (then_it != fs_->core.var_to_mlir.end() && else_it != fs_->core.var_to_mlir.end() &&
                then_it->second == else_it->second && IsLocallyBoundTileName(then_it->second)) {
              BindVarToMlir(return_var, then_it->second);
              continue;
            }
          }
          // Carry the chosen handle through scf.if. Normalize the view at each
          // yield, since allocation and view handles may encode validity differently.
          const auto ret_name = NewNamedTemp(return_var->name_hint_);
          const auto ret_type = GetViewTileBufTypeStringFromTileType(tile_type);
          BindVarToMlir(return_var, ret_name);
          RegisterTileBufType(ret_name, ret_type, tile_type);
          scf_return_names.push_back(ret_name);
          scf_return_types.push_back(ret_type);
          returns_via_scf[i] = true;
          continue;
        }
        INTERNAL_CHECK_SPAN(fs_->tile.tile_storage_plan, op->span_)
            << "Internal error: tile phi allocation requires a tile storage plan";
        const auto& phis = fs_->tile.tile_storage_plan->if_return_tile_allocs;
        const auto it = phis.find(return_var.get());
        INTERNAL_CHECK_SPAN(it != phis.end(), op->span_)
            << "Internal error: missing tile phi allocation plan";
        const auto& phi = it->second;
        if (phi.logical_spec.mx_payload_var) {
          // A runtime slot address can depend on values defined around this branch.
          BindVarToMlir(return_var, NewNamedTemp(return_var->name_hint_));
          EmitAllocTileForVar(return_var, tile_type);
          continue;
        }
        // A tile phi handle is declared in the function head so it dominates
        // both branches and every post-if read. A dynamic valid_shape may be
        // computed only in the surrounding loop/body, however, and therefore
        // cannot be an operand of that head declaration. Declare such a handle
        // with its physical box and restore the logical valid shape here,
        // immediately before the if uses it.
        // Under PTOAS no `addr` is baked, so variables denoting the same buffer
        // must share ONE tile_buf handle — two addr-less allocs are two
        // independent buffers to ptoas PlanMemory. When the phi's MemRef is
        // already bound to a handle (a loop-carried accumulator: the `pl.range`
        // init, the iter_arg and the loop result all share the phi's MemRef),
        // reuse it. Minting a second handle here would strand that buffer: the
        // branch producers write the phi handle (they are re-bound to it below,
        // fix #1956) while the loop result and every post-if read still resolve
        // to the shared one, which no branch ever wrote.
        std::string ret_name =
            phi.owned_storage_group
                ? fs_->tile.storage_group_names[*phi.owned_storage_group]
                : TryGetSharedTileBufHandle(tile_type, phi.head_alloc_spec.type_str, then_value, else_value);
        const bool reuses_view = !ret_name.empty() && fs_->tile.tile_view_scope.count(ret_name) != 0;
        if (!ret_name.empty()) {
          // The shared handle must dominate both branches and the post-if read.
          // Hoist its declaration to the function head unless the body already
          // emitted it before this region.
          DeclareTileBufAtHead(ret_name, phi.head_alloc_spec, op->span_);
        } else {
          const auto alloc_fields = EmitAllocTileOperands(phi.head_alloc_spec, &op->span_);
          ret_name = AllocNewTileBuf(alloc_fields.type_str, return_var->name_hint_, alloc_fields.addr_ssa,
                                     alloc_fields.valid_row_ssa, alloc_fields.valid_col_ssa);
          RegisterTileBufType(ret_name, alloc_fields.type_str, tile_type);
          // This head-declared handle is the phi buffer. Under PTOAS the branch
          // producers are re-bound to it (see emit_branch, fix #1956); mark it
          // emitted so their EmitAllocTileForVar dedups instead of re-declaring it.
          if (!emit_tile_addr_) fs_->tile.emitted_tile_alloc_names.insert(ret_name);
        }
        // Prepare before entering either branch: a phi destination view must
        // dominate branch writes as well as reads after this scf.if. Branch
        // producers and the synthetic tmov below share this exact target.
        ret_name = PrepareTileDestination(return_var, ret_name, "if result").name;
        BindVarToMlir(return_var, ret_name);
        // Both arms yield the same dominating view with its validity already
        // established at creation. Resetting a subview's valid shape is illegal
        // in PTOAS and would also mutate a descriptor shared by other users.
        if (phi.has_dynamic_valid_shape && !reuses_view) {
          // The PTOAS planner can reuse an existing allocation for this phi.
          // Its validity reset must participate in NZ insertion alignment too.
          const auto valid_shape = ir::tile_view_semantics::GetEffectiveTileView(*tile_type).valid_shape;
          RecordTileValidShapeUpdate(ret_name, valid_shape.front(), valid_shape.back());
          deferred_tile_valid_shapes.emplace_back(ret_name, EmitTileValidShapeOperands(phi.logical_spec));
        }
      } else if (ir::AsTensorTypeLike(return_var->GetType()) || As<ir::ArrayType>(return_var->GetType())) {
        // Tensors and on-core arrays are mutable references mutated in place
        // (pl.assemble lowers to a tile store into the backing memref; arrays
        // write the same backing `pto.declare_local_array`). Both branches yield
        // the SAME underlying SSA, so the merged value is NOT an scf.if result.
        // Routing a tensor through scf.if would retype it to a fully-dynamic
        // !pto.tensor_view<?x?> and drop the concrete memref dims that
        // pto.partition_view requires (issue #1533). returns_via_scf stays
        // false; the return var is bound to the shared branch-yield SSA after
        // both branches emit (see below).
      } else {
        INTERNAL_CHECK_SPAN(false, op->span_)
            << "Internal error: unsupported IfStmt return_var type for " << return_var->name_hint_;
      }
    }

    CHECK(op->HasElse()) << "IfStmt with return_vars requires else_body";

    for (const auto& [tile_buf, fields] : deferred_tile_valid_shapes) {
      INTERNAL_CHECK_SPAN(!fields.valid_row_ssa.empty() && !fields.valid_col_ssa.empty(), op->span_)
          << "Internal error: dynamic IfStmt tile return_var requires both valid_shape operands";
      Emit("pto.set_validshape " + tile_buf + ", " + fields.valid_row_ssa + ", " + fields.valid_col_ssa +
           " : " + fields.type_str);
    }

    if (!scf_return_names.empty()) {
      EmitStructural(JoinCommaSep(scf_return_names) + " = scf.if " + condition + " -> (" +
                     JoinCommaSep(scf_return_types) + ") {");
    } else {
      EmitStructural("scf.if " + condition + " {");
    }
    IncreaseIndent();

    // For in-place return vars (ArrayType and TensorType, both kept out of
    // scf.if results), capture the backing SSA that the branches yield so it can
    // be bound to the merged return var after both branches emit. Both branches
    // yield the same SSA because every array.update_element / pl.assemble
    // aliases the one backing array / tensor.
    std::vector<std::string> inplace_return_ssa(op->return_vars_.size());
    std::vector<std::string> inplace_return_comm_ctx(op->return_vars_.size());

    struct PendingTileCopy {
      std::string src, dst, src_type, dst_type;
      ir::TileTypePtr tile;
      const ir::Var* dst_base;
    };
    auto base_of = [](const ir::TileTypePtr& tile) {
      return tile && tile->memref_ ? (*tile->memref_)->base_.get() : nullptr;
    };
    auto emit_move = [&](const std::string& src, const std::string& src_type, const std::string& dst,
                         const std::string& dst_type) {
      Emit("pto.tmov ins(" + src + (src_type.empty() ? "" : " : " + src_type) + ") outs(" + dst +
           (dst_type.empty() ? "" : " : " + dst_type) + ")");
    };

    auto emit_branch = [&](const ControlFlowBodyPtr& body, const char* branch_name) {
      const auto& yield = body;
      // Fix #1956: under memory_planner=PTOAS, MemoryReuse (which would alias the
      // branch yields onto the phi return_var's canonical MemRef via
      // YieldFixupMutator) is skipped. Without it, each branch's tile producer
      // writes its own handle and the post-if read of the phi handle reads a
      // buffer no branch wrote. Re-bind each tile yield-source var to the phi
      // return_var's (head-declared) handle so this branch's producer writes it.
      // Under PYPTO (emit_tile_addr_) the IR-level aliasing already holds, so
      // leave the bindings untouched.
      if (!emit_tile_addr_ && yield) {
        // An outer operand may still need the old contents of a shared phi
        // handle (including through a view) when parallel yields are copied.
        std::set<std::string> yielded_handles;
        std::map<const ir::Var*, size_t> yielded_bases;
        for (size_t j = 0; j < yield->yield_values_.size(); ++j) {
          auto var = ir::AsVarLike(yield->yield_values_[j]);
          if (!var || !As<TileType>(var->GetType())) continue;
          auto bound = fs_->core.var_to_mlir.find(GetVarKey(var));
          if (bound != fs_->core.var_to_mlir.end()) yielded_handles.insert(bound->second);
          if (auto base = base_of(As<TileType>(var->GetType()))) {
            auto [it, first] = yielded_bases.emplace(base, j);
            if (!first) it->second = yield->yield_values_.size();
          }
        }
        for (size_t i = 0; i < op->return_vars_.size(); ++i) {
          if (i >= yield->yield_values_.size()) continue;
          if (returns_via_scf[i]) continue;
          if (!As<TileType>(op->return_vars_[i]->GetType())) continue;
          auto src = ir::AsVarLike(yield->yield_values_[i]);
          if (!src) continue;
          auto src_tile = As<TileType>(src->GetType());
          if (src_tile && !src_tile->memref_) continue;
          // Only re-point a branch-local producer; an outer var yielded through
          // the branch is read elsewhere and must keep its own handle.
          if (!IsDefinedInBranch(src.get(), body->stmts_)) continue;
          auto phi_it = fs_->core.var_to_mlir.find(GetVarKey(op->return_vars_[i]));
          auto alias = yielded_bases.find(base_of(As<TileType>(op->return_vars_[i]->GetType())));
          if (phi_it != fs_->core.var_to_mlir.end() && !yielded_handles.count(phi_it->second) &&
              (alias == yielded_bases.end() || alias->second == i)) {
            BindVarToMlir(src, phi_it->second);
          }
        }
      }
      fs_->core.yield_buffer.clear();
      VisitControlFlowBody(body);
      auto branch_yields = fs_->core.yield_buffer;
      CHECK(branch_yields.size() == op->return_vars_.size())
          << "IfStmt " << branch_name << "-branch yield count (" << branch_yields.size()
          << ") must match return_vars (" << op->return_vars_.size() << ")";

      std::vector<PendingTileCopy> pending;
      std::vector<std::string> ssa_yields;
      ssa_yields.reserve(scf_return_types.size());
      for (size_t i = 0; i < op->return_vars_.size(); ++i) {
        auto yielded_tile = yield && i < yield->yield_values_.size()
                                ? As<TileType>(yield->yield_values_[i]->GetType())
                                : nullptr;
        if (returns_via_scf[i]) {
          auto value = branch_yields[i];
          if (auto tile_type = As<TileType>(op->return_vars_[i]->GetType())) {
            const auto source_type = GetSSATileBufType(value);
            const auto result_type = GetSSATileBufType(GetVarName(op->return_vars_[i]));
            std::optional<std::pair<std::string, std::string>> extents;
            // A fresh dynamic treshape descriptor inherits the address only.
            // Restore its valid rectangle before passing it out of this arm.
            if (tile_type->memref_ && source_type != result_type &&
                result_type.find("v_row=?") != std::string::npos) {
              INTERNAL_CHECK_SPAN(fs_->tile.tile_storage_plan, op->span_)
                  << "Internal error: matrix tile phi requires a tile storage plan";
              const auto& phis = fs_->tile.tile_storage_plan->if_return_tile_allocs;
              const auto phi_it = phis.find(op->return_vars_[i].get());
              INTERNAL_CHECK_SPAN(phi_it != phis.end(), op->span_)
                  << "Internal error: missing matrix tile phi allocation plan";
              phi_it->second.logical_spec.CheckDeferredExtents(&op->span_);
              const auto fields = EmitTileValidShapeOperands(phi_it->second.logical_spec);
              extents.emplace(fields.valid_row_ssa, fields.valid_col_ssa);
            }
            value = EnsureTileView(value, source_type, tile_type,
                                   tile_type->memref_ ? "if_matrix_view" : "if_borrow_view", extents);
          }
          if (As<TileType>(op->return_vars_[i]->GetType())) {
            // Both branch values must describe the same dominating receive and
            // physical window before a later VF can reconstruct its address.
            const auto name = GetVarName(op->return_vars_[i]);
            const auto candidate = fs_->cross_core.c2v_views.find(value);
            if (body == op->then_body_ && candidate != fs_->cross_core.c2v_views.end()) {
              fs_->cross_core.c2v_views[name] = candidate->second;
            } else if (auto prior = fs_->cross_core.c2v_views.find(name);
                       prior != fs_->cross_core.c2v_views.end() &&
                       (candidate == fs_->cross_core.c2v_views.end() ||
                        prior->second.received != candidate->second.received ||
                        prior->second.byte_offset != candidate->second.byte_offset)) {
              fs_->cross_core.c2v_views.erase(prior);
            }
          }
          ssa_yields.push_back(std::move(value));
        } else if (As<ir::ArrayType>(op->return_vars_[i]->GetType()) ||
                   ir::AsTensorTypeLike(op->return_vars_[i]->GetType())) {
          if (As<ir::DistributedTensorType>(op->return_vars_[i]->GetType())) {
            // Resolve the context from the yielded Var, as For/While do for their
            // init values. A yield whose tensor has no registered tensor_view falls
            // back to the plain expr lowering above, so keying off the yielded SSA
            // would miss it.
            std::string comm_ctx;
            if (yield && i < yield->yield_values_.size()) {
              if (auto src = ir::AsVarLike(yield->yield_values_[i])) comm_ctx = GetCommCtxSSAFor(src.get());
            }
            INTERNAL_CHECK_SPAN(!comm_ctx.empty(), op->span_)
                << "Internal error: IfStmt " << branch_name << "-branch DistributedTensor return_var '"
                << op->return_vars_[i]->name_hint_ << "' has no CommContext binding";
            if (inplace_return_comm_ctx[i].empty()) {
              inplace_return_comm_ctx[i] = std::move(comm_ctx);
            } else {
              // This tensor result stays outside scf.if and aliases one backing
              // SSA. Choosing either branch's context here could pair the other
              // branch's data pointer with the wrong remote-window table.
              // Supporting that selection requires merging the base pointer and
              // CommContext together, then rebuilding the static tensor view;
              // tracked by GitHub issue #2027.
              CHECK_SPAN(inplace_return_comm_ctx[i] == comm_ctx, op->span_)
                  << "Assigning a different DistributedTensor in each branch of an `if` is not supported: '"
                  << op->return_vars_[i]->name_hint_
                  << "' would take its data pointer from one allocation and its communication context from "
                     "another. Assign a single DistributedTensor before the `if`, and branch on the data "
                     "read from it instead (see GitHub issue #2027).";
            }
          }
          // In-place backing SSA (array or tensor); bound to the return var
          // after the branches. Both branches must agree on the same storage SSA
          // (every array.update_element / pl.assemble aliases the one backing
          // array / tensor) — assert it so a future divergence can't silently
          // bind to the last-emitted branch.
          if (inplace_return_ssa[i].empty()) {
            inplace_return_ssa[i] = branch_yields[i];
          } else {
            INTERNAL_CHECK_SPAN(inplace_return_ssa[i] == branch_yields[i], op->span_)
                << "Internal error: IfStmt in-place return_var '" << op->return_vars_[i]->name_hint_
                << "' yields different backing SSAs across branches: " << inplace_return_ssa[i] << " vs "
                << branch_yields[i];
          }
        } else if (As<TileType>(op->return_vars_[i]->GetType()) &&
                   (!emit_tile_addr_ || (yielded_tile && !yielded_tile->memref_))) {
          // Tile phi under PTOAS (fix #1956). A branch-local producer was already
          // re-pointed at the phi handle above, so its yield resolves to the phi
          // handle and needs nothing. Any other yield — an outer tile threaded
          // through the branch, or one the re-point conservatively skipped — has
          // NOT written the phi buffer, so copy it in: without MemoryReuse's
          // YieldFixupMutator (skipped under PTOAS) the post-if read would
          // otherwise see an uninitialised phi buffer. Borrowed sources need
          // the same copy under PYPTO: YieldFixup cannot compare their absent
          // MemRefs with the allocated phi's address.
          auto phi_it = fs_->core.var_to_mlir.find(GetVarKey(op->return_vars_[i]));
          if (phi_it != fs_->core.var_to_mlir.end() && !branch_yields[i].empty() &&
              branch_yields[i] != phi_it->second) {
            if (yielded_tile && !yielded_tile->memref_) {
              // Receives defined outside the branch bypass the finalizer's
              // branch-local yield check. Copying them into a phi buffer is
              // supported only in Vec: Mat-to-Mat tmov is not legal. Check at
              // the copy site so same-slot borrowed handle yields remain valid.
              CHECK_SPAN(yielded_tile->memory_space_ == ir::MemorySpace::Vec, op->span_)
                  << "Merging a FIFO-backed Tile into an allocated if-result is only supported in Vec "
                     "memory; consume each Mat receive inside its branch instead of yielding it";
            }
            const std::string& phi = phi_it->second;
            // Annotate each operand with the type its own SSA value was defined
            // with. They can differ: a `pto.treshape` view carries static valid
            // dims (the op takes no valid operands) while an `alloc_tile` handle
            // is always dynamic-valid.
            auto src_ty = GetSSATileBufType(branch_yields[i]);
            auto dst_ty = GetSSATileBufType(phi);
            if (src_ty.empty()) src_ty = dst_ty;
            if (dst_ty.empty()) dst_ty = src_ty;
            pending.push_back({branch_yields[i], phi, std::move(src_ty), std::move(dst_ty), yielded_tile,
                               base_of(As<TileType>(op->return_vars_[i]->GetType()))});
          }
        }
        // Allocated Tile yields under PYPTO: MemoryReuse ensures they share the
        // return_var's canonical MemRef (same physical address), so no codegen-level
        // tmov is needed — the IR-level tile.move (from YieldFixupMutator) handles it.
      }

      // Snapshot each endangered operand before the first destination write.
      // The common disjoint case uses the original handles and no scratch.
      std::set<std::string> written;
      std::set<const ir::Var*> written_bases;
      for (auto& copy : pending) {
        if (written.count(copy.src) || written_bases.count(base_of(copy.tile))) {
          auto physical = EmitTileValidShapeOperands(
              PlanTileAllocSpec(copy.tile, /*emit_tile_addr=*/false, /*use_physical_valid_shape=*/true,
                                nullptr, &op->span_, /*validate_extents=*/true));
          auto tmp = AllocNewTileBuf(physical.type_str, "yield_tmp", "", physical.valid_row_ssa,
                                     physical.valid_col_ssa);
          const auto logical = EmitTileValidShapeOperands(
              PlanTileAllocSpec(copy.tile, /*emit_tile_addr=*/false, /*use_physical_valid_shape=*/false,
                                nullptr, &op->span_, /*validate_extents=*/false));
          if (logical.valid_row_ssa != physical.valid_row_ssa ||
              logical.valid_col_ssa != physical.valid_col_ssa) {
            Emit("pto.set_validshape " + tmp + ", " + logical.valid_row_ssa + ", " + logical.valid_col_ssa +
                 " : " + physical.type_str);
          }
          emit_move(copy.src, copy.src_type, tmp, physical.type_str);
          copy.src = std::move(tmp);
          copy.src_type = std::move(physical.type_str);
        }
        written.insert(copy.dst);
        if (copy.dst_base) written_bases.insert(copy.dst_base);
      }
      for (const auto& copy : pending) emit_move(copy.src, copy.src_type, copy.dst, copy.dst_type);

      if (!scf_return_types.empty()) {
        Emit("scf.yield " + JoinCommaSep(ssa_yields) + " : " + JoinCommaSep(scf_return_types));
      }
      CHECK(ssa_yields.size() == scf_return_types.size())
          << "IfStmt " << branch_name << "-branch SSA yield count (" << ssa_yields.size()
          << ") must match SSA return_vars (" << scf_return_types.size() << ")";
      fs_->core.yield_buffer.clear();
    };

    const size_t shape_entry = tile_shape_verifier_->EnterBranch();
    emit_branch(op->then_body_, "then");
    DecreaseIndent();

    EmitStructural("} else {");
    IncreaseIndent();
    const auto& else_body = op->else_body_;
    INTERNAL_CHECK_SPAN(op->HasElse(), op->span_)
        << "Internal error: IfStmt with return_vars has no else_body";
    emit_else(shape_entry, [&] { emit_branch(else_body, "else"); });
    DecreaseIndent();
    EmitStructural("}");

    // Bind in-place return vars (array / tensor) to the shared backing SSA both
    // branches mutated in place. Reads after the IfStmt then resolve to that
    // backing array / tensor_view (the concrete make_tensor_view), so a later
    // pto.partition_view keeps its static dims instead of an scf.if-retyped
    // !pto.tensor_view<?x?> (issue #1533).
    for (size_t i = 0; i < op->return_vars_.size(); ++i) {
      const auto& return_var = op->return_vars_[i];
      const bool is_array = As<ir::ArrayType>(return_var->GetType()) != nullptr;
      const bool is_tensor = ir::AsTensorTypeLike(return_var->GetType()) != nullptr;
      const bool is_distributed = As<ir::DistributedTensorType>(return_var->GetType()) != nullptr;
      if (!is_array && !is_tensor) continue;
      INTERNAL_CHECK_SPAN(!inplace_return_ssa[i].empty(), op->span_)
          << "Internal error: in-place IfStmt return_var '" << return_var->name_hint_
          << "' has no branch-yield SSA";
      BindVarToMlir(return_var, inplace_return_ssa[i]);
      if (is_tensor) {
        BindTensorView(return_var, inplace_return_ssa[i]);
        // Restore the base ptr too, so element-wise pl.read / pl.write on the
        // merged tensor resolve to the backing pointer rather than the view SSA.
        auto base_it = fs_->views.view_ssa_to_base_ptr.find(inplace_return_ssa[i]);
        if (base_it != fs_->views.view_ssa_to_base_ptr.end()) {
          RegisterBasePtr(return_var, base_it->second);
        }
        if (is_distributed) {
          INTERNAL_CHECK_SPAN(!inplace_return_comm_ctx[i].empty(), op->span_)
              << "Internal error: IfStmt DistributedTensor return_var '" << return_var->name_hint_
              << "' has no merged CommContext binding";
          RegisterCommCtxFor(return_var, inplace_return_comm_ctx[i]);
        }
      }
    }
  }
}

void PTOCodegen::VisitStmt_(const ForStmtPtr& op) {
  INTERNAL_CHECK(op != nullptr) << "Internal error: null ForStmt";
  INTERNAL_CHECK_SPAN(op->loop_var_ != nullptr, op->span_) << "Internal error: ForStmt has null loop_var";
  INTERNAL_CHECK_SPAN(op->body_ != nullptr, op->span_) << "Internal error: ForStmt has null body";

  INTERNAL_CHECK_SPAN(op->iter_args_.size() == op->return_vars_.size(), op->span_)
      << "ForStmt iter_args size (" << op->iter_args_.size() << ") must equal return_vars size ("
      << op->return_vars_.size() << ")";

  INTERNAL_CHECK_SPAN(op->kind_ != ir::ForKind::Unroll, op->span_)
      << "Internal error: ForKind::Unroll reached codegen — UnrollLoops "
      << "should have resolved it. The pipeline is incomplete.";
  INTERNAL_CHECK_SPAN(op->kind_ != ir::ForKind::Pipeline, op->span_)
      << "Internal error: ForKind::Pipeline reached codegen — LowerPipelineLoops "
      << "and CanonicalizeIOOrder should have demoted it to Sequential. "
      << "The pipeline is incomplete.";

  // Device loops lower to MLIR ``scf.for``, which iterates lower -> upper bound
  // and is defined for a positive step only. A descending ``ForStmt`` has no
  // faithful lowering: emitting it verbatim yields a zero-trip ``scf.for`` that
  // the assembler folds away, silently discarding the loop body. Surface it as
  // a user-facing limitation instead of miscompiling.
  //
  // This check is permanent, not a workaround pending an assembler fix. The
  // PTOAS team has confirmed they will not support a non-positive ``scf.for``
  // step in the foreseeable future; hw-native-sys/PTOAS#1288 will be closed by
  // adding the missing assertion only (today ptoas silently accepts such a
  // step — a negative one drops the body, a zero one emits ``i += 0``). So a
  // descending device loop stays unrepresentable, and this check is the only
  // thing standing between the user and a silently empty kernel.
  //
  // Keep it even once that assertion ships: it fires earlier, names the user's
  // loop through the ``Span``, and says how to rewrite it, whereas the
  // assembler can only report against generated ``.pto`` the user never wrote.
  //
  // Only a compile-time step is checked. A runtime step that turns out negative
  // still lowers to the same ill-defined ``scf.for``; proving its sign needs the
  // arith analyzer. Closing that gap would mean normalizing descending loops to
  // ascending form here (deriving the induction variable from an ascending
  // counter), which is the only route to supporting them at all now that the
  // assembler will not. Orchestration functions emit C++ directly and are
  // unaffected — they support descending loops natively.
  if (auto const_step = ir::transform_utils::EvalConstInt(op->step_)) {
    CHECK_SPAN(*const_step > 0, op->span_)
        << "loops in device functions must have a positive step, but this loop steps by " << *const_step
        << ". Device code lowers to MLIR 'scf.for', which only counts upward. "
           "Rewrite the loop in ascending form and invert the index in the body — "
           "replace 'for i in pl.range(64, 0, -1)' with 'for t in pl.range(0, 64)' plus "
           "'i = 64 - t'. Orchestration functions support descending loops directly.";
  }

  // Evaluate loop bounds and ensure they are index-typed for scf.for.
  // EmitCastToIndex is a no-op when the bound is already DataType::INDEX
  // (e.g. ConstInt literals from pl.range(8)); for i32 runtime values such as
  // pld.nranks(ctx) or pld.rank(ctx) it emits arith.index_cast, consistent
  // with how every other integer-at-MLIR-boundary site (tensor views, array
  // offsets) is handled in this codegen.
  VisitExpr(op->start_);
  std::string start = EmitCastToIndex(op->start_, fs_->core.current_expr_value);
  fs_->core.current_expr_value = "";

  VisitExpr(op->stop_);
  std::string stop = EmitCastToIndex(op->stop_, fs_->core.current_expr_value);
  fs_->core.current_expr_value = "";

  VisitExpr(op->step_);
  std::string step = EmitCastToIndex(op->step_, fs_->core.current_expr_value);
  fs_->core.current_expr_value = "";

  // Register loop variable
  std::string loop_var_name = NewNamedTemp(op->loop_var_->name_hint_);
  BindVarToMlir(op->loop_var_, loop_var_name);

  // Scalars and registers (including masks) are immutable SSA values and need
  // iter_args/yield to carry each iteration's result. TileType and TensorType
  // are mutable references written in-place via outs(), so they are mapped
  // directly to their init values and excluded from iter_args/yield.
  std::vector<bool> is_ssa(op->iter_args_.size(), false);
  bool has_ssa_iter_args = false;
  for (size_t i = 0; i < op->iter_args_.size(); ++i) {
    if (As<ScalarType>(op->iter_args_[i]->GetType()) || As<ir::RegType>(op->iter_args_[i]->GetType())) {
      is_ssa[i] = true;
      has_ssa_iter_args = true;
    }
  }

  // Map non-scalar iter_args/return_vars directly to their init values
  for (size_t i = 0; i < op->iter_args_.size(); ++i) {
    if (is_ssa[i]) continue;

    const auto& iter_arg = op->iter_args_[i];
    const auto& return_var = op->return_vars_[i];

    std::string init_mlir_name;
    auto tensor_type = ir::AsTensorTypeLike(iter_arg->GetType());
    auto init_var = AsVarLike(iter_arg->initValue_);
    if (tensor_type) {
      INTERNAL_CHECK_SPAN(init_var, op->span_) << "Tensor-like iter_arg init value must be a Var or IterArg";
      init_mlir_name = GetOrCreateTensorView(init_var);
    } else {
      VisitExpr(iter_arg->initValue_);
      init_mlir_name = fs_->core.current_expr_value;
      fs_->core.current_expr_value = "";
    }

    BindVarToMlir(iter_arg, init_mlir_name);
    BindVarToMlir(return_var, init_mlir_name);

    if (tensor_type) {
      BindTensorView(iter_arg, init_mlir_name);
      BindTensorView(return_var, init_mlir_name);
      InheritTensorBasePtr(iter_arg, init_var);
      InheritTensorBasePtr(return_var, init_var);
      const auto comm_ctx = GetCommCtxSSAFor(init_var.get());
      if (As<ir::DistributedTensorType>(iter_arg->GetType())) {
        INTERNAL_CHECK_SPAN(!comm_ctx.empty(), op->span_)
            << "Internal error: ForStmt DistributedTensor iter_arg '" << iter_arg->name_hint_
            << "' initialization '" << init_var->name_hint_ << "' has no CommContext binding";
      }
      RegisterCommCtxFor(iter_arg, comm_ctx);
      RegisterCommCtxFor(return_var, comm_ctx);
    } else if (auto tile_type = ir::GetTileTypeWithMemRef(iter_arg->GetType())) {
      const auto memref = ir::GetDefinedMemRef(tile_type);
      BindVarToMemRef(iter_arg, memref->base_.get());
      BindVarToMemRef(return_var, memref->base_.get());
    }
  }

  if (!has_ssa_iter_args) {
    // Simple scf.for (no iter_args, or all iter_args are non-scalar)
    EmitStructural("scf.for " + loop_var_name + " = " + start + " to " + stop + " step " + step + " {");
    IncreaseIndent();

    fs_->core.yield_buffer.clear();
    VisitControlFlowBody(op->body_);
    CheckLoopTensorYields(op->iter_args_, op->span_);
    fs_->core.yield_buffer.clear();

    DecreaseIndent();
    EmitStructural("}");
  } else {
    // scf.for with SSA value iter_args only
    std::vector<std::string> init_values;
    std::vector<std::string> iter_arg_names;
    std::vector<std::string> iter_arg_types;

    for (size_t i = 0; i < op->iter_args_.size(); ++i) {
      if (!is_ssa[i]) continue;

      const auto& iter_arg = op->iter_args_[i];

      VisitExpr(iter_arg->initValue_);
      init_values.push_back(fs_->core.current_expr_value);
      fs_->core.current_expr_value = "";

      std::string iter_name = NewNamedTemp(iter_arg->name_hint_);
      BindVarToMlir(iter_arg, iter_name);
      iter_arg_names.push_back(iter_name);

      iter_arg_types.push_back(GetValueCarryTypeString(iter_arg->GetType()));
    }

    // Register return_vars SSA names (SSA values only)
    std::vector<std::string> return_var_names;
    for (size_t i = 0; i < op->return_vars_.size(); ++i) {
      if (!is_ssa[i]) continue;
      std::string ret_name = NewNamedTemp(op->return_vars_[i]->name_hint_);
      BindVarToMlir(op->return_vars_[i], ret_name);
      return_var_names.push_back(ret_name);
    }

    // Emit: %ret0 = scf.for %i = %start to %stop step %step
    //           iter_args(%acc = %init) -> (type) {
    EmitStructural(JoinCommaSep(return_var_names) + " = scf.for " + loop_var_name + " = " + start + " to " +
                   stop + " step " + step + " iter_args(" + JoinPairs(iter_arg_names, " = ", init_values) +
                   ") -> (" + JoinCommaSep(iter_arg_types) + ") {");
    IncreaseIndent();

    fs_->core.yield_buffer.clear();
    VisitControlFlowBody(op->body_);
    CheckLoopTensorYields(op->iter_args_, op->span_);

    // Filter yield_buffer to keep only SSA value iter_arg entries
    std::vector<std::string> ssa_yields;
    for (size_t i = 0; i < op->iter_args_.size(); ++i) {
      if (is_ssa[i] && i < fs_->core.yield_buffer.size()) {
        ssa_yields.push_back(fs_->core.yield_buffer[i]);
      }
    }

    // Emit scf.yield from filtered yield values
    if (!ssa_yields.empty()) {
      std::ostringstream yield_oss;
      yield_oss << "scf.yield ";
      for (size_t i = 0; i < ssa_yields.size(); ++i) {
        if (i > 0) yield_oss << ", ";
        yield_oss << ssa_yields[i];
      }
      yield_oss << " : ";
      for (size_t i = 0; i < iter_arg_types.size(); ++i) {
        if (i > 0) yield_oss << ", ";
        yield_oss << iter_arg_types[i];
      }
      Emit(yield_oss.str());
    }
    CHECK(ssa_yields.size() == iter_arg_types.size())
        << "ForStmt scalar yield count (" << ssa_yields.size() << ") must match scalar iter_args ("
        << iter_arg_types.size() << ")";
    fs_->core.yield_buffer.clear();

    DecreaseIndent();
    EmitStructural("}");
  }
}

void PTOCodegen::VisitStmt_(const WhileStmtPtr& op) {
  INTERNAL_CHECK(op != nullptr) << "Internal error: null WhileStmt";
  INTERNAL_CHECK_SPAN(op->condition_ != nullptr, op->span_) << "Internal error: WhileStmt has null condition";
  INTERNAL_CHECK_SPAN(op->body_ != nullptr, op->span_) << "Internal error: WhileStmt has null body";

  INTERNAL_CHECK_SPAN(op->iter_args_.size() == op->return_vars_.size(), op->span_)
      << "WhileStmt iter_args size (" << op->iter_args_.size() << ") must equal return_vars size ("
      << op->return_vars_.size() << ")";

  // Scalars and registers (including masks) are immutable SSA values and need
  // iter_args/yield to carry each iteration's result. TileType and TensorType
  // are mutable references written in-place via outs(), so they are mapped
  // directly to their init values and excluded from iter_args/yield.
  std::vector<bool> is_ssa(op->iter_args_.size(), false);
  bool has_ssa_iter_args = false;
  for (size_t i = 0; i < op->iter_args_.size(); ++i) {
    if (As<ScalarType>(op->iter_args_[i]->GetType()) || As<ir::RegType>(op->iter_args_[i]->GetType())) {
      is_ssa[i] = true;
      has_ssa_iter_args = true;
    }
  }

  // Map non-scalar iter_args/return_vars directly to their init values
  for (size_t i = 0; i < op->iter_args_.size(); ++i) {
    if (is_ssa[i]) continue;

    const auto& iter_arg = op->iter_args_[i];
    const auto& return_var = op->return_vars_[i];

    std::string init_mlir_name;
    auto tensor_type = ir::AsTensorTypeLike(iter_arg->GetType());
    auto init_var = AsVarLike(iter_arg->initValue_);
    if (tensor_type) {
      INTERNAL_CHECK_SPAN(init_var, op->span_) << "Tensor-like iter_arg init value must be a Var or IterArg";
      init_mlir_name = GetOrCreateTensorView(init_var);
    } else {
      VisitExpr(iter_arg->initValue_);
      init_mlir_name = fs_->core.current_expr_value;
      fs_->core.current_expr_value = "";
    }

    BindVarToMlir(iter_arg, init_mlir_name);
    BindVarToMlir(return_var, init_mlir_name);

    if (tensor_type) {
      BindTensorView(iter_arg, init_mlir_name);
      BindTensorView(return_var, init_mlir_name);
      InheritTensorBasePtr(iter_arg, init_var);
      InheritTensorBasePtr(return_var, init_var);
      const auto comm_ctx = GetCommCtxSSAFor(init_var.get());
      if (As<ir::DistributedTensorType>(iter_arg->GetType())) {
        INTERNAL_CHECK_SPAN(!comm_ctx.empty(), op->span_)
            << "Internal error: WhileStmt DistributedTensor iter_arg '" << iter_arg->name_hint_
            << "' initialization '" << init_var->name_hint_ << "' has no CommContext binding";
      }
      RegisterCommCtxFor(iter_arg, comm_ctx);
      RegisterCommCtxFor(return_var, comm_ctx);
    } else if (auto tile_type = ir::GetTileTypeWithMemRef(iter_arg->GetType())) {
      const auto memref = ir::GetDefinedMemRef(tile_type);
      BindVarToMemRef(iter_arg, memref->base_.get());
      BindVarToMemRef(return_var, memref->base_.get());
    }
  }

  if (!has_ssa_iter_args) {
    // Simple scf.while (no iter_args, or all iter_args are non-scalar)
    EmitStructural("scf.while : () -> () {");
    IncreaseIndent();

    VisitExpr(op->condition_);
    std::string cond = fs_->core.current_expr_value;
    fs_->core.current_expr_value = "";
    Emit("scf.condition(" + cond + ")");

    DecreaseIndent();
    EmitStructural("} do {");
    IncreaseIndent();

    fs_->core.yield_buffer.clear();
    VisitControlFlowBody(op->body_);
    CheckLoopTensorYields(op->iter_args_, op->span_);

    Emit("scf.yield");
    fs_->core.yield_buffer.clear();

    DecreaseIndent();
    EmitStructural("}");
  } else {
    // scf.while with SSA value iter_args only
    std::vector<std::string> init_values;
    std::vector<std::string> before_arg_names;
    std::vector<std::string> after_arg_names;
    std::vector<std::string> iter_arg_types;

    for (size_t i = 0; i < op->iter_args_.size(); ++i) {
      if (!is_ssa[i]) continue;

      const auto& iter_arg = op->iter_args_[i];

      VisitExpr(iter_arg->initValue_);
      init_values.push_back(fs_->core.current_expr_value);
      fs_->core.current_expr_value = "";

      before_arg_names.push_back(NewTemp());
      after_arg_names.push_back(NewTemp());

      iter_arg_types.push_back(GetValueCarryTypeString(iter_arg->GetType()));
    }

    // Register return_vars SSA names (SSA values only)
    std::vector<std::string> return_var_names;
    for (size_t i = 0; i < op->return_vars_.size(); ++i) {
      if (!is_ssa[i]) continue;

      std::string ret_name = NewTemp();
      BindVarToMlir(op->return_vars_[i], ret_name);
      return_var_names.push_back(ret_name);
    }

    // Lambda to register SSA value iter_args in fs_->core.var_to_mlir
    auto register_ssa_iter_args = [&](const std::vector<std::string>& ssa_names) {
      size_t ssa_idx = 0;
      for (size_t i = 0; i < op->iter_args_.size(); ++i) {
        if (!is_ssa[i]) continue;
        BindVarToMlir(op->iter_args_[i], ssa_names[ssa_idx]);
        ssa_idx++;
      }
    };

    std::string types_str = "(" + JoinCommaSep(iter_arg_types) + ")";

    // Emit: %ret0, %ret1 = scf.while (%before0 = %init0, ...) : (types) -> (types) {
    EmitStructural(JoinCommaSep(return_var_names) + " = scf.while (" +
                   JoinPairs(before_arg_names, " = ", init_values) + ") : " + types_str + " -> " + types_str +
                   " {");
    IncreaseIndent();

    // Before region: register before-region args, evaluate condition
    register_ssa_iter_args(before_arg_names);

    VisitExpr(op->condition_);
    std::string cond = fs_->core.current_expr_value;
    fs_->core.current_expr_value = "";

    // Emit: scf.condition(%cond) %before0, %before1 : type0, type1
    Emit("scf.condition(" + cond + ") " + JoinCommaSep(before_arg_names) + " : " +
         JoinCommaSep(iter_arg_types));

    DecreaseIndent();
    EmitStructural("} do {");

    // After region: emit ^bb0 block header with typed arguments
    EmitStructural("^bb0(" + JoinPairs(after_arg_names, " : ", iter_arg_types) + "):");
    IncreaseIndent();

    // Re-register iter_args with after-region SSA names
    register_ssa_iter_args(after_arg_names);

    // Visit body
    fs_->core.yield_buffer.clear();
    VisitControlFlowBody(op->body_);
    CheckLoopTensorYields(op->iter_args_, op->span_);

    // Filter yield_buffer to keep only SSA value iter_arg entries
    std::vector<std::string> ssa_yields;
    for (size_t i = 0; i < op->iter_args_.size(); ++i) {
      if (is_ssa[i] && i < fs_->core.yield_buffer.size()) {
        ssa_yields.push_back(fs_->core.yield_buffer[i]);
      }
    }

    // Emit scf.yield from filtered yield values
    if (!ssa_yields.empty()) {
      Emit("scf.yield " + JoinCommaSep(ssa_yields) + " : " + JoinCommaSep(iter_arg_types));
    }
    CHECK(ssa_yields.size() == iter_arg_types.size())
        << "WhileStmt scalar yield count (" << ssa_yields.size() << ") must match scalar iter_args ("
        << iter_arg_types.size() << ")";
    fs_->core.yield_buffer.clear();

    DecreaseIndent();
    EmitStructural("}");
  }
}

}  // namespace codegen
}  // namespace pypto
