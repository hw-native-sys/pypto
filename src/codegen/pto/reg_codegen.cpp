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

#include <any>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_reg_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/type.h"
#include "src/codegen/pto/pto_function_state.h"
#include "src/codegen/pto/reg_emitter.h"
#include "src/codegen/pto/tile_storage_emitter.h"
#include "src/codegen/pto/vf_emitter.h"

namespace pypto::codegen {

bool IsBlockBroadcastLoad(const ir::CallPtr& call) {
  return ir::IsOp(call, "reg.load") && call->GetKwarg<bool>("repeat_block", false);
}

void RegTileAliases::RecordTileBranch(const ir::IfStmtPtr& stmt) {
  const auto& then_body = stmt->then_body_;
  const auto& else_body = stmt->else_body_;
  for (size_t i = 0; i < stmt->return_vars_.size(); ++i) {
    if (!ir::As<ir::TileType>(stmt->return_vars_[i]->GetType())) continue;
    INTERNAL_CHECK_SPAN(
        then_body && else_body && i < then_body->yield_values_.size() && i < else_body->yield_values_.size(),
        stmt->span_)
        << "Internal error: register Tile branch result requires yields from both arms";
    auto then_value = ir::AsVarLike(then_body->yield_values_[i]);
    auto else_value = ir::AsVarLike(else_body->yield_values_[i]);
    INTERNAL_CHECK_SPAN(then_value && else_value, stmt->span_)
        << "Internal error: register Tile branch yields require variables";
    aliases.emplace(stmt->return_vars_[i].get(), then_value);
    branch_sources.emplace_back(then_value, else_value);
    tile_branch_results.push_back(stmt->return_vars_[i]);
  }
}

namespace {
using namespace ir;  // NOLINT(build/namespaces)

bool IsMergingXor(const CallPtr& call) {
  return IsOp(call, "reg.bitwise_xor") && GetStringKwarg(call->kwargs_, "pmode", "zero") == "merge";
}

bool BreaksSqueezeFusion(const CallPtr& call) {
  if (IsOp(call, "reg.squeeze")) return true;
  if (!IsOp(call, "reg.load") && !IsOp(call, "reg.store")) return false;
  const auto access = GetRegMemoryEffect(call);
  const auto tile = As<TileType>(access.target->GetType());
  const auto block = static_cast<int64_t>(32 / tile->dtype_.GetByte());
  return !access.begin || *access.begin % block != 0;
}

// Tile storage keeps its ordinary signless element type. Register arithmetic
// needs explicit signedness: VMI interprets a signless integer as unsigned.
std::string RegisterElement(DataType dtype) {
  if (dtype.IsSignedInt()) return "si" + std::to_string(dtype.GetBit());
  if (dtype.IsUnsignedInt()) return "ui" + std::to_string(dtype.GetBit());
  if (dtype == DataType::FP16) return "f16";
  if (dtype == DataType::BF16) return "bf16";
  if (dtype == DataType::FP8E4M3FN) return "f8E4M3FN";
  if (dtype == DataType::FP8E5M2) return "f8E5M2";
  // PTOAS cannot lower native E8M0 VMI transfers. Keep the scale bits in byte lanes.
  if (dtype == DataType::FP8E8M0) return "ui8";
  if (dtype == DataType::HF8) return "!pto.hif8";
  if (dtype == DataType::FP4E2M1X2) return "!pto.f4E2M1x2";
  if (dtype == DataType::FP4E1M2X2) return "!pto.f4E1M2x2";
  return "f32";
}

// PTOAS 0.85 has only unpredicated layouts for these conversion paths.
// They all map a zero input to zero. Preserve the active bits and apply the
// source predicate once, before any change in lane width or FP4 packing.
bool MaskBeforeConversion(DataType src, DataType dst, bool saturate) {
  if (src.IsInt() && dst.IsInt()) return src.GetBit() < dst.GetBit() || !saturate;
  if (src == DataType::INT8) return dst == DataType::FP16;
  if (src == DataType::BF16) return dst.IsPackedFp4() || dst == DataType::FP16;
  if (src == DataType::FP16) return dst == DataType::BF16 || dst == DataType::HF8;
  return src == DataType::FP32 && (dst == DataType::BF16 || dst == DataType::HF8 ||
                                   dst == DataType::FP8E4M3FN || dst == DataType::FP8E5M2);
}

// Pre-scan one RegScope before emitting it: pointer extraction must dominate
// vecscope, while SSA bindings for values defined inside must not escape it.
class ScopeOperands : public IRVisitor, public RegTileAliases {
 public:
  // Access sites whose Tile operands need an external UB pointer.
  std::vector<CallPtr> memory;
  bool block_broadcast = false;
  // Assignment-defined scalar/register bindings to discard on scope exit.
  std::vector<VarPtr> locals;

 protected:
  void VisitStmt_(const AssignStmtPtr& stmt) override {
    if (As<RegType>(stmt->var_->GetType()) || As<ScalarType>(stmt->var_->GetType())) {
      locals.push_back(stmt->var_);
    }
    if (auto call = As<Call>(stmt->value_); call && As<TileType>(call->GetType())) {
      if (auto index = RegStoreTargetIndex(call)) {
        aliases.emplace(stmt->var_.get(), AsVarLike(call->args_[*index]));
      }
    }
    IRVisitor::VisitStmt_(stmt);
  }
  void VisitExpr_(const CallPtr& call) override {
    block_broadcast |= IsBlockBroadcastLoad(call);
    if (IsRegMemoryAccess(call)) {
      memory.push_back(call);
    }
    IRVisitor::VisitExpr_(call);
  }
  void VisitStmt_(const ForStmtPtr& stmt) override {
    RecordLoopResults(stmt->iter_args_, stmt->return_vars_);
    IRVisitor::VisitStmt_(stmt);
  }
  void VisitStmt_(const WhileStmtPtr& stmt) override {
    RecordLoopResults(stmt->iter_args_, stmt->return_vars_);
    IRVisitor::VisitStmt_(stmt);
  }
  void VisitStmt_(const IfStmtPtr& stmt) override {
    RecordTileBranch(stmt);
    IRVisitor::VisitStmt_(stmt);
  }

 private:
  // Tile loop carries preserve the initial backing view, including zero-trip
  // loops. Results have no emitted SSA handle during this pre-scan, so resolve
  // them through the corresponding initial value before address extraction.
  void RecordLoopResults(const std::vector<IterArgPtr>& args, const std::vector<VarPtr>& results) {
    for (size_t i = 0; i < args.size() && i < results.size(); ++i) {
      if (As<TileType>(results[i]->GetType())) aliases.emplace(results[i].get(), args[i]);
    }
  }
};
}  // namespace

RegScopeEmitter::RegScopeEmitter(PTOCodegen& cg) : cg_(cg) {}

void RegScopeEmitter::Reset() {
  reg_addresses_.clear();
  squeeze_status_addresses_.clear();
  reg_tuple_values_.clear();
  inside_reg_scope_ = false;
  micro_reg_scope_ = false;
  squeeze_destination_.reset();
  squeeze_counter_initialized_ = false;
}

void RegScopeEmitter::EnterHelperScope(bool micro) {
  inside_reg_scope_ = true;
  micro_reg_scope_ = micro;
}

void RegScopeEmitter::BindAddress(const ir::Var* target, std::string address) {
  reg_addresses_[target] = std::move(address);
}

bool RegScopeEmitter::TryAliasTuple(const ir::VarPtr& dst, const ir::VarPtr& rhs) {
  auto it = reg_tuple_values_.find(rhs.get());
  if (it == reg_tuple_values_.end()) {
    return false;
  }
  reg_tuple_values_[dst.get()] = it->second;
  return true;
}

std::string RegScopeEmitter::LookupTupleElement(const ir::VarPtr& tuple, int64_t index,
                                                const ir::Span& span) const {
  auto it = reg_tuple_values_.find(tuple.get());
  CHECK_SPAN(inside_reg_scope_ && it != reg_tuple_values_.end() && index >= 0 &&
                 static_cast<size_t>(index) < it->second.size(),
             span)
      << "Register tuple projection requires a bound result inside RegScope";
  return it->second[index];
}

std::string RegScopeEmitter::GetRegTypeString(const ir::RegTypePtr& type) const {
  const auto* reg = cg_.backend_->GetExtension<backend::AscendRegSpec>();
  CHECK(type && reg && reg->SupportsRegType(*type)) << "Unsupported A5 register type";
  if (type->GetRegKind() == ir::RegKind::UReg) {
    // UReg is opaque in PyPTO. Its loop carry is the next UB position,
    // typed by the one destination live across this loop.
    CHECK(squeeze_destination_) << "UReg requires an active squeeze stream";
    auto tile = ir::As<ir::TileType>(squeeze_destination_->GetType());
    return "!pto.ptr<" + RegisterElement(tile->dtype_) + ", ub>";
  }
  if (micro_reg_scope_) {
    if (type->GetRegKind() == ir::RegKind::MaskReg) {
      CHECK(type->GetShape() == 64 || type->GetShape() == 128 || type->GetShape() == 256)
          << "Register micro lowering requires 64-, 128- or 256-lane masks";
      return "!pto.mask<b" + std::to_string(2048 / type->GetShape()) + ">";
    }
    CHECK(type->GetShape() == static_cast<int64_t>(256 / type->GetDType().GetByte()))
        << "Register micro lowering requires full 256-byte registers";
    return "!pto.vreg<" + std::to_string(type->GetShape()) + "x" + RegisterElement(type->GetDType()) + ">";
  }
  if (type->GetRegKind() == ir::RegKind::MaskReg) {
    return "!pto.vmi.mask<" + std::to_string(type->GetShape()) + "xpred>";
  }
  return "!pto.vmi.vreg<" + std::to_string(type->GetShape()) + "x" + RegisterElement(type->GetDType()) + ">";
}

void RegScopeEmitter::EmitScope(const ir::RegScopeStmtPtr& scope) {
  CHECK_SPAN(!inside_reg_scope_, scope->span_) << "RegScope cannot nest";
  if (cg_.vf_emitter_->IsSeparateVF()) {
    cg_.vf_emitter_->EmitHelperCall(scope);
    return;
  }
  CHECK_SPAN(scope->AutoSync(), scope->span_)
      << "Manual RegScope synchronization requires generate_bundle(); combined diagnostic output "
         "and skip_ptoas=True cannot encode per-helper compilation policy";
  ScopeOperands operands;
  // A plain Tile alias may have been defined before this RegScope. Preserve
  // that handle provenance so equivalent external names compare identically.
  const auto& aliases = cg_.tile_storage_emitter_->TileAliases();
  operands.aliases.insert(aliases.begin(), aliases.end());
  operands.VisitStmt(scope->body_);
  std::map<const ir::Var*, std::string> external_addresses;
  // Path-compressed provenance avoids retracing every prefix of N chained
  // stores. Each alias is resolved once with ordered-map/set lookup cost.
  std::map<const ir::Var*, ir::VarPtr> external_roots;
  // Resolve all control-flow/store aliases after the complete pre-scan, so a
  // branch yield may itself refer to a nested branch or loop result.
  auto resolve_external = [&](const ir::VarPtr& target) {
    auto external = target;
    std::set<const ir::Var*> seen;
    std::vector<ir::VarPtr> path;
    while (true) {
      if (auto cached = external_roots.find(external.get()); cached != external_roots.end()) {
        external = cached->second;
        break;
      }
      CHECK_SPAN(seen.insert(external.get()).second, scope->span_) << "Cyclic register Tile alias";
      path.push_back(external);
      auto alias = operands.aliases.find(external.get());
      if (alias != operands.aliases.end()) {
        external = alias->second;
        continue;
      }
      if (auto iter = ir::As<ir::IterArg>(external)) {
        // The supported Tile carry preserves backing storage. Follow the
        // initial handle to obtain an address available before the loop/scope;
        // this does not construct or rewrite the loop's SSA carries.
        external = ir::AsVarLike(iter->initValue_);
        CHECK_SPAN(external, scope->span_) << "Cannot prove register loop address";
        continue;
      }
      break;
    }
    for (const auto& var : path) external_roots.emplace(var.get(), external);
    return external;
  };
  for (const auto& [then_value, else_value] : operands.branch_sources) {
    // Choosing only one arm without checking the other could silently access
    // the wrong buffer. A branch-selected backing view needs a dynamic pointer
    // carry, which this external-address ABI does not yet represent.
    // TODO(chenyiyuan): carry a selected pointer when branch yields use different views.
    CHECK_SPAN(resolve_external(then_value) == resolve_external(else_value), scope->span_)
        << "Register Tile branch results require a shared external view";
  }
  for (const auto& result : operands.tile_branch_results) {
    cg_.BindVarToMlir(result, cg_.GetExprAsCode(resolve_external(result)));
  }
  // Hoist addresses, including the addresses used by chained store versions.
  // A store version is an alias, never a new allocation or region result.
  for (const auto& call : operands.memory) {
    auto target = ir::AsVarLike(ir::GetRegMemoryEffect(call).target);
    CHECK_SPAN(target, call->span_) << "Register address requires a Tile variable";
    auto external = resolve_external(target);
    auto tile = ir::As<ir::TileType>(external->GetType());
    CHECK_SPAN(tile, call->span_) << "Register address requires a Vec Tile";
    auto [it, inserted] = external_addresses.emplace(external.get(), "");
    if (inserted) {
      it->second = cg_.NewNamedTemp(external->name_hint_ + "_reg_ptr");
      cg_.Emit(it->second + " = pto.tile_buf_addr " + cg_.GetExprAsCode(external) + " : " +
               cg_.GetExprTypeAnnotation(external) + " -> !pto.ptr<" + cg_.GetTypeString(tile->dtype_) +
               ", ub>");
    }
    // Tile storage uses signless integers, while VMI requires pointer and
    // register element types to agree, including explicit signedness.
    if (inserted && (tile->dtype_.IsSignedInt() || tile->dtype_ == DataType::FP8E8M0)) {
      auto typed = cg_.NewNamedTemp(external->name_hint_ + "_typed_ptr");
      cg_.Emit(typed + " = pto.castptr " + it->second + " : !pto.ptr<" + cg_.GetTypeString(tile->dtype_) +
               ", ub> -> !pto.ptr<" + RegisterElement(tile->dtype_) + ", ub>");
      it->second = typed;
    }
    BindAddress(target.get(), it->second);
  }
  EnterHelperScope(operands.block_broadcast);
  cg_.EmitStructural("pto.vecscope {");
  cg_.IncreaseIndent();
  cg_.VisitStmt(scope->body_);
  cg_.DecreaseIndent();
  cg_.EmitStructural("}");
  CHECK_SPAN(!squeeze_destination_, scope->span_) << "Unflushed squeeze-store state";
  inside_reg_scope_ = false;
  micro_reg_scope_ = false;
  reg_addresses_.clear();
  squeeze_status_addresses_.clear();
  reg_tuple_values_.clear();
  for (const auto& local : operands.locals) cg_.fs_->core.var_to_mlir.erase(local.get());
}

void PTOCodegen::VisitStmt_(const ir::SeqStmtsPtr& op) {
  if (!reg_emitter_->InsideRegScope()) return ir::IRVisitor::VisitStmt_(op);

  // Unaligned loads/stores and standalone squeezes break PTOAS 0.85 stream
  // fusion. Delay appends until the last such operation before another step.
  const ir::Stmt* last_interference = nullptr;
  bool has_step = false;
  for (auto it = op->stmts_.rbegin(); it != op->stmts_.rend(); ++it) {
    auto assign = ir::As<ir::AssignStmt>(*it);
    auto call = assign ? ir::As<ir::Call>(assign->value_) : nullptr;
    if (!call) continue;
    if (ir::IsOp(call, "reg.squeeze_store_step")) has_step = true;
    if (has_step &&
        (ir::IsOp(call, "reg.squeeze") || ir::IsOp(call, "reg.load") || ir::IsOp(call, "reg.store"))) {
      last_interference = it->get();
      break;
    }
  }
  if (!last_interference) return ir::IRVisitor::VisitStmt_(op);

  std::vector<ir::StmtPtr> pending;
  bool barrier_after_step = false;
  bool interrupted = false;
  auto emit_pending = [&]() {
    for (const auto& step : pending) VisitStmt(step);
    pending.clear();
  };
  for (const auto& stmt : op->stmts_) {
    auto assign = ir::As<ir::AssignStmt>(stmt);
    auto call = assign ? ir::As<ir::Call>(assign->value_) : nullptr;
    if (ir::IsOp(call, "reg.squeeze_store_step")) {
      CHECK_SPAN(!interrupted, stmt->span_)
          << "Move reg.squeeze or unaligned accesses before the first squeeze-store step: "
             "reg.mem_bar prevents reordering and breaks the cumulative byte count";
      if (last_interference) {
        pending.push_back(stmt);
        continue;
      }
    } else if (ir::IsOp(call, "reg.squeeze_store_flush")) {
      barrier_after_step = false;
      interrupted = false;
    } else if (auto eval = ir::As<ir::EvalStmt>(stmt);
               eval && !pending.empty() && ir::IsOp(ir::As<ir::Call>(eval->expr_), "reg.mem_bar")) {
      barrier_after_step = true;
    } else if (barrier_after_step && BreaksSqueezeFusion(call)) {
      interrupted = true;
    }
    // The verifier excludes aliases of the open destination. Preserve the
    // order of other memory accesses and never cross barriers or UReg uses.
    auto type = assign ? assign->var_->GetType() : nullptr;
    if (!assign || ir::IsURegType(type) || (ir::As<ir::TileType>(type) && !ir::IsOp(call, "reg.store"))) {
      emit_pending();
    }
    VisitStmt(stmt);
    if (stmt.get() == last_interference) {
      emit_pending();
      last_interference = nullptr;
    }
  }
}

// Physical block loads and VMI streams use the same element-indexed UB address.
// The TileView origin belongs to that address, never to a later stream step.
std::string RegScopeEmitter::EmitRegPointer(const ir::ExprPtr& target, std::string index) {
  auto var = ir::AsVarLike(target);
  auto address = reg_addresses_.find(var.get());
  INTERNAL_CHECK_SPAN(address != reg_addresses_.end(), target->span_)
      << "Internal error: missing register memory capture";
  auto tile = ir::As<ir::TileType>(target->GetType());
  const auto element = RegisterElement(tile->dtype_);
  if (tile->tile_view_ && tile->tile_view_->start_offset) {
    const auto origin = cg_.EmitArithOperand(tile->tile_view_->start_offset, "index");
    const auto adjusted = cg_.NewNamedTemp("squeeze_view_offset");
    cg_.Emit(adjusted + " = arith.addi " + index + ", " + origin + " : index");
    index = adjusted;
  }
  const auto base = cg_.NewNamedTemp("squeeze_base");
  cg_.Emit(base + " = pto.addptr " + address->second + ", " + index + " : <" + element + ", ub>, index -> <" +
           element + ", ub>");
  return base;
}

void RegScopeEmitter::EmitMicroRegCall(const ir::CallPtr& call, const ir::VarPtr& result) {
  using namespace ir;  // NOLINT(build/namespaces)
  const auto& args = call->args_;
  auto type = [this](const ExprPtr& expr) {
    if (auto reg = As<RegType>(expr->GetType())) return GetRegTypeString(reg);
    return cg_.GetTypeString(As<ScalarType>(expr->GetType())->dtype_);
  };
  auto value = [this](const ExprPtr& expr) { return cg_.GetExprAsCode(expr); };
  const auto name = cg_.NewNamedTemp(result->name_hint_);
  auto bind = [&] { cg_.BindVarToMlir(result, name); };
  auto governing_mask = [&](int64_t lanes, size_t position) {
    if (position < args.size()) return std::pair{value(args[position]), type(args[position])};
    const auto mask_type =
        GetRegTypeString(std::make_shared<RegType>(lanes, DataType::BOOL, RegKind::MaskReg));
    auto mask = cg_.NewNamedTemp("squeeze_all");
    cg_.Emit(mask + " = pto.pset_b" + std::to_string(2048 / lanes) + " \"PAT_ALL\" : " + mask_type);
    return std::pair{mask, mask_type};
  };
  if (IsOp(call, "reg.load") || IsOp(call, "reg.store")) {
    CHECK_SPAN(GetKwargOr<int>(call->kwargs_, "block_stride", 0) == 0, call->span_)
        << "Register micro lowering does not support block_stride";
    const auto base = EmitRegPointer(args[0], value(args[1]));
    auto tile = As<TileType>(args[0]->GetType());
    auto ptr_type = "!pto.ptr<" + RegisterElement(tile->dtype_) + ", ub>";
    auto zero = cg_.GetOrEmitConstant(int64_t{0}, DataType::INDEX);
    if (IsOp(call, "reg.load")) {
      const auto dist = IsBlockBroadcastLoad(call) ? " {dist = \"BRC_BLK\"}" : "";
      cg_.Emit(name + " = pto.vlds " + base + "[" + zero + "]" + dist + " : " + ptr_type + ", index -> " +
               GetRegTypeString(As<RegType>(call->GetType())));
      bind();
    } else {
      auto lanes = As<RegType>(args[2]->GetType())->GetShape();
      auto [mask, mask_type] = governing_mask(lanes, 3);
      cg_.Emit("pto.vsts " + value(args[2]) + ", " + base + "[" + zero + "], " + mask + " : " +
               type(args[2]) + ", " + ptr_type + ", index, " + mask_type);
      cg_.BindVarToMlir(result, value(args[0]));
    }
    return;
  }
  auto result_reg = As<RegType>(call->GetType());
  CHECK_SPAN(result_reg, call->span_) << "Unsupported result in register micro lowering";
  auto result_type = GetRegTypeString(result_reg);
  if (IsOp(call, "reg.full_mask")) {
    cg_.Emit(name + " = pto.pset_b" + std::to_string(2048 / result_reg->GetShape()) +
             " \"PAT_ALL\" : " + result_type);
  } else if (IsOp(call, "reg.active_mask")) {
    auto count = cg_.NewNamedTemp("squeeze_count");
    auto unused = cg_.NewNamedTemp("squeeze_unused_count");
    cg_.Emit(count + " = arith.index_cast " + value(args[0]) + " : index to i32");
    cg_.Emit(name + ", " + unused + " = pto.plt_b" + std::to_string(2048 / result_reg->GetShape()) + " " +
             count + " : i32 -> " + result_type + ", i32");
  } else if (IsOp(call, "reg.compare") || IsOp(call, "reg.compares")) {
    auto opcode = IsOp(call, "reg.compare") ? "pto.vcmp" : "pto.vcmps";
    cg_.Emit(name + " = " + opcode + " " + value(args[0]) + ", " + value(args[1]) + ", " + value(args[2]) +
             ", \"" + GetStringKwarg(call->kwargs_, "predicate", "") + "\" : " + type(args[0]) + ", " +
             type(args[1]) + ", " + type(args[2]) + " -> " + result_type);
  } else if (IsOp(call, "reg.add") || IsOp(call, "reg.adds") || IsOp(call, "reg.bitwise_xor") ||
             IsOp(call, "reg.neg") || IsOp(call, "reg.mul") || IsOp(call, "reg.mula")) {
    // Keep RoPE factors in physical registers from BRC_BLK through the fused
    // update. VMULA takes the accumulator first, matching reg.mula.
    const auto opcode = IsOp(call, "reg.bitwise_xor")
                            ? "pto.vxor"
                            : "pto.v" + call->op_->name_.substr(std::string("reg.").size());
    const size_t inputs = IsOp(call, "reg.neg") ? 1 : IsOp(call, "reg.mula") ? 3 : 2;
    auto [mask, mask_type] = governing_mask(result_reg->GetShape(), inputs);
    const auto lhs = value(args[0]);
    std::string operands = lhs;
    std::string types = type(args[0]);
    for (size_t i = 1; i < inputs; ++i) {
      operands += ", " + value(args[i]);
      types += ", " + type(args[i]);
    }
    const bool merging = IsMergingXor(call);
    const auto computed = merging ? cg_.NewNamedTemp("xor_active") : name;
    cg_.Emit(computed + " = " + opcode + " " + operands + ", " + mask + " : " + types + ", " + mask_type +
             " -> " + result_type);
    if (merging) {
      cg_.Emit(name + " = pto.vsel " + computed + ", " + lhs + ", " + mask + " : " + result_type + ", " +
               result_type + ", " + mask_type + " -> " + result_type);
    }
  } else if (IsOp(call, "reg.duplicate_highest")) {
    auto [mask, mask_type] = governing_mask(result_reg->GetShape(), 1);
    cg_.Emit(name + " = pto.vdup " + value(args[0]) + ", " + mask +
             " {position = \"HIGHEST\"} : " + result_type + ", " + mask_type + " -> " + result_type);
  } else if (IsOp(call, "reg.gather")) {
    // Element offsets stay unsigned. Shift the view base once, keeping even
    // large scalar offsets out of the narrow lane indices.
    const auto offset =
        args.size() == 4 ? value(args[3]) : cg_.GetOrEmitConstant(int64_t{0}, DataType::INDEX);
    const auto base = EmitRegPointer(args[0], offset);
    const auto element = RegisterElement(As<TileType>(args[0]->GetType())->dtype_);
    cg_.Emit(name + " = pto.vgather2 " + base + ", " + value(args[1]) + ", " + value(args[2]) +
             " : !pto.ptr<" + element + ", ub>, " + type(args[1]) + ", " + type(args[2]) + " -> " +
             result_type);
  } else if (IsOp(call, "reg.mask_prefix_sum")) {
    // Physical VUSQZ has a tied vector operand. Match VMI lowering's zero seed.
    auto zero = cg_.GetOrEmitConstant(int64_t{0}, DataType::INT32);
    auto seed = cg_.NewNamedTemp("prefix_seed");
    cg_.Emit(seed + " = pto.vbr " + zero + " : i32 -> " + result_type);
    cg_.Emit(name + " = \"pto.vusqz\"(" + seed + ", " + value(args[0]) + ") : (" + result_type + ", " +
             type(args[0]) + ") -> " + result_type);
  } else if (IsOp(call, "reg.squeeze")) {
    cg_.Emit(name + " = pto.vsqz " + value(args[0]) + ", " + value(args[1]) + " : " + type(args[0]) + ", " +
             type(args[1]) + " -> " + result_type);
  } else if (IsOp(call, "reg.select") || IsOp(call, "reg.copy")) {
    const bool copy = IsOp(call, "reg.copy");
    const auto& inactive = args[copy ? 0 : 2];
    const auto& mask = args[copy ? 2 : 0];
    cg_.Emit(name + " = pto.vsel " + value(args[1]) + ", " + value(inactive) + ", " + value(mask) + " : " +
             type(args[1]) + ", " + type(inactive) + ", " + type(mask) + " -> " + result_type);
  } else if (IsOp(call, "reg.bitwise_not")) {
    const auto lanes = result_reg->GetShape();
    auto [mask, mask_type] = governing_mask(lanes, 1);
    auto input = value(args[0]);
    auto output = name;
    auto bits_type = result_type;
    if (result_reg->GetDType().IsFloat()) {
      auto bits = result_reg->GetDType() == DataType::FP32 ? DataType::UINT32 : DataType::UINT16;
      bits_type = GetRegTypeString(std::make_shared<RegType>(lanes, bits, RegKind::VecReg));
      input = cg_.NewNamedTemp("squeeze_input_bits");
      output = cg_.NewNamedTemp("squeeze_result_bits");
      cg_.Emit(input + " = pto.vbitcast " + value(args[0]) + " : " + result_type + " -> " + bits_type);
    }
    cg_.Emit(output + " = pto.vnot " + input + ", " + mask + " : " + bits_type + ", " + mask_type + " -> " +
             bits_type);
    if (output != name) {
      cg_.Emit(name + " = pto.vbitcast " + output + " : " + bits_type + " -> " + result_type);
    }
  } else if (IsOp(call, "reg.interpret_cast")) {
    cg_.Emit(name + " = pto.vbitcast " + value(args[0]) + " : " + type(args[0]) + " -> " + result_type);
  } else if (IsOp(call, "reg.broadcast")) {
    CHECK_SPAN(As<ScalarType>(args[0]->GetType()), call->span_)
        << "Register micro broadcast requires a scalar";
    if (args.size() == 2) {
      cg_.Emit(name + " = pto.vdup " + value(args[0]) + ", " + value(args[1]) + " : " + type(args[0]) + ", " +
               type(args[1]) + " -> " + result_type);
    } else {
      cg_.Emit(name + " = pto.vbr " + value(args[0]) + " : " + type(args[0]) + " -> " + result_type);
    }
  } else if (IsOp(call, "reg.index_gen")) {
    auto input = value(args[0]);
    auto scalar_type = type(args[0]);
    auto generated_type = result_type;
    // VCI uses a signless integer ABI. Preserve all unsigned index bits by
    // reinterpreting the result, rather than converting through floating point.
    if (result_reg->GetDType().IsUnsignedInt()) {
      scalar_type = "i" + std::to_string(result_reg->GetDType().GetBit());
      auto cast = cg_.NewNamedTemp("squeeze_index_base");
      cg_.Emit(cast + " = builtin.unrealized_conversion_cast " + input + " : " + type(args[0]) + " to " +
               scalar_type);
      input = cast;
      generated_type = "!pto.vreg<" + std::to_string(result_reg->GetShape()) + "x" + scalar_type + ">";
    }
    auto generated = generated_type == result_type ? name : cg_.NewNamedTemp("squeeze_indices");
    if (GetStringKwarg(call->kwargs_, "order", "ascending") == "descending") {
      // A bare physical DESC ramp ends at base. Subtract an ascending
      // zero-based ramp to match the logical VMI contract.
      const auto dtype = result_reg->GetDType();
      auto zero =
          dtype.IsFloat() ? cg_.GetOrEmitConstant(0.0, dtype) : cg_.GetOrEmitConstant(int64_t{0}, dtype);
      if (dtype.IsUnsignedInt()) {
        auto cast = cg_.NewNamedTemp("squeeze_index_zero");
        cg_.Emit(cast + " = builtin.unrealized_conversion_cast " + zero + " : " + type(args[0]) + " to " +
                 scalar_type);
        zero = cast;
      }
      auto ramp = cg_.NewNamedTemp("squeeze_ascending");
      auto bases = cg_.NewNamedTemp("squeeze_index_base");
      auto lanes = result_reg->GetShape();
      auto [mask, mask_type] = governing_mask(lanes, args.size());
      cg_.Emit(ramp + " = pto.vci " + zero + " {order = \"ASC\"} : " + scalar_type + " -> " + generated_type);
      cg_.Emit(bases + " = pto.vbr " + input + " : " + scalar_type + " -> " + generated_type);
      cg_.Emit(generated + " = pto.vsub " + bases + ", " + ramp + ", " + mask + " : " + generated_type +
               ", " + generated_type + ", " + mask_type + " -> " + generated_type);
    } else {
      cg_.Emit(generated + " = pto.vci " + input + " {order = \"ASC\"} : " + scalar_type + " -> " +
               generated_type);
    }
    if (generated != name) {
      cg_.Emit(name + " = pto.vbitcast " + generated + " : " + generated_type + " -> " + result_type);
    }
  } else if (IsOp(call, "reg.mask_and") || IsOp(call, "reg.mask_or") || IsOp(call, "reg.mask_xor") ||
             IsOp(call, "reg.mask_not") || IsOp(call, "reg.copy_mask")) {
    const size_t inputs = IsOp(call, "reg.mask_not") ? 1 : 2;
    auto [control, control_type] = governing_mask(result_reg->GetShape(), inputs);
    auto opcode = IsOp(call, "reg.copy_mask")
                      ? "pto.pand"
                      : "pto.p" + call->op_->name_.substr(std::string("reg.mask_").size());
    std::string operands = value(args[0]);
    std::string types = type(args[0]);
    if (inputs == 2) {
      operands += ", " + value(args[1]);
      types += ", " + type(args[1]);
    }
    cg_.Emit(name + " = " + opcode + " " + operands + ", " + control + " : " + types + ", " + control_type +
             " -> " + result_type);
  } else {
    CHECK_SPAN(false, call->span_) << call->op_->name_ << " is not supported in register micro lowering";
  }
  bind();
}

void RegScopeEmitter::EnsureSqueezeCounter() {
  if (squeeze_counter_initialized_) return;
  cg_.Emit("pto.sprclr \"AR\"");
  squeeze_counter_initialized_ = true;
}

void RegScopeEmitter::EmitSqueezeStore(const ir::CallPtr& call, const ir::VarPtr& result) {
  const auto& args = call->args_;
  if (ir::IsOp(call, "reg.squeeze_store_status")) {
    const auto base = EmitRegPointer(args[1], cg_.GetOrEmitConstant(int64_t{0}, DataType::INDEX));
    squeeze_status_addresses_[result.get()] = base;
    const auto zero = cg_.GetOrEmitConstant(int64_t{0}, DataType::INT32);
    cg_.Emit("pto.sprsts \"AR\", " + base + "[" + zero + "] : !pto.ptr<ui32, ub>, i32");
    cg_.BindVarToMlir(result, cg_.GetExprAsCode(args[1]));
    return;
  }
  if (ir::IsOp(call, "reg.squeeze_store_init")) {
    CHECK_SPAN(!squeeze_destination_, call->span_) << "Squeeze streams cannot nest";
    squeeze_destination_ = args[0];
    squeeze_counter_initialized_ = false;
    cg_.BindVarToMlir(result, EmitRegPointer(args[0], cg_.GetExprAsCode(args[1])));
    return;
  }

  CHECK_SPAN(squeeze_destination_ && squeeze_destination_ == args[1], call->span_)
      << "Squeeze-store state must use its original destination";
  if (ir::IsOp(call, "reg.squeeze_store_flush")) {
    // The final pointer must stay unused for PTOAS to fuse dynamic appends.
    // If simplification removed every append, no store remains to reset AR.
    EnsureSqueezeCounter();
    cg_.BindVarToMlir(result, cg_.GetExprAsCode(args[1]));
    squeeze_destination_.reset();
    return;
  }

  // Apply the view origin and initial offset only at init. Each continuation
  // uses zero offset so PTOAS can share alignment state and flush once.
  const auto position = GetRegTypeString(ir::As<ir::RegType>(args[0]->GetType()));
  const auto data = GetRegTypeString(ir::As<ir::RegType>(args[2]->GetType()));
  const auto mask = GetRegTypeString(ir::As<ir::RegType>(args[3]->GetType()));
  const auto zero = cg_.GetOrEmitConstant(int64_t{0}, DataType::INDEX);
  const auto next = cg_.NewNamedTemp(result->name_hint_);
  cg_.Emit(next + " = pto.vmi.compress_store " + cg_.GetExprAsCode(args[2]) + ", " +
           cg_.GetExprAsCode(args[0]) + "[" + zero + "], " + cg_.GetExprAsCode(args[3]) + " : " + data +
           ", " + position + ", index, " + mask + ", " + position);
  cg_.BindVarToMlir(result, next);
  squeeze_counter_initialized_ = true;
}

bool RegScopeEmitter::TryEmitSqueezeStatusRead(const ir::CallPtr& call, const ir::VarPtr& result) {
  INTERNAL_CHECK_SPAN(call->args_.size() == 2, call->span_) << "tile.read requires a Tile and indices";
  auto tile = ir::AsVarLike(call->args_[0]);
  auto address = squeeze_status_addresses_.find(tile.get());
  if (address == squeeze_status_addresses_.end()) return false;

  // SPRSTS initializes just the first UINT32 at the view origin. Load from
  // that address at the read site so intervening barriers stay before the load.
  auto indices = ir::As<ir::MakeTuple>(call->args_[1]);
  auto type = ir::As<ir::TileType>(tile->GetType());
  INTERNAL_CHECK_SPAN(indices && type && indices->elements_.size() == type->shape_.size(), call->span_)
      << "tile.read requires one index per Tile dimension";
  for (const auto& expr : indices->elements_) {
    auto index = ir::As<ir::ConstInt>(expr);
    CHECK_SPAN(index && index->value_ == 0, call->span_)
        << "Reading squeeze_store_status in the same RegScope requires constant indices for the first word";
  }
  const auto zero = cg_.GetOrEmitConstant(int64_t{0}, DataType::INDEX);
  const auto name = cg_.NewNamedTemp(result ? result->name_hint_ : "status_bytes");
  cg_.Emit(name + " = pto.load " + address->second + "[" + zero + "] : !pto.ptr<ui32, ub>, index -> ui32");
  if (result) {
    cg_.BindVarToMlir(result, name);
  } else {
    cg_.SetCurrentExprValue(name);
  }
  return true;
}

bool RegScopeEmitter::TryEmitCall(const ir::CallPtr& call, const ir::VarPtr& result) {
  // Assignment RHS expressions also include scalar arithmetic and plain aliases.
  // Let the normal emitter handle these instead of dereferencing a failed cast.
  if (!call) return false;
  if (inside_reg_scope_ && ir::IsOp(call, "tile.read")) return TryEmitSqueezeStatusRead(call, result);
  auto& registry = ir::OpRegistry::GetInstance();
  if (!registry.IsRegistered(call->op_->name_)) return false;
  const auto& entry = registry.GetEntry(call->op_->name_);
  const auto& spec = entry.GetRegSpec();
  if (!spec) return false;
  CHECK_SPAN(inside_reg_scope_ && result, call->span_)
      << "Register operations require a named assignment inside RegScope";
  // Revalidate forged/deserialized calls as well as normal Builder output.
  auto validated = registry.Create(call->op_->name_, call->args_, call->kwargs_, call->span_);
  EmitRegOp(validated, result, spec->emitter);
  return true;
}

void RegScopeEmitter::EmitRegOp(const ir::CallPtr& call, const ir::VarPtr& result,
                                const std::string& emitter) {
  const auto& args = call->args_;
  if (ir::IsOp(call, "reg.squeeze_store_init") || ir::IsOp(call, "reg.squeeze_store_step") ||
      ir::IsOp(call, "reg.squeeze_store_flush") || ir::IsOp(call, "reg.squeeze_store_status")) {
    CHECK_SPAN(!micro_reg_scope_, call->span_)
        << "Use separate RegScopes for repeat_block loads and VMI squeeze stores";
    EmitSqueezeStore(call, result);
    return;
  }
  if (micro_reg_scope_) {
    EmitMicroRegCall(call, result);
    return;
  }
  auto operand_type = [this](const ir::ExprPtr& expr) {
    if (auto reg = ir::As<ir::RegType>(expr->GetType())) return GetRegTypeString(reg);
    return cg_.GetTypeString(ir::As<ir::ScalarType>(expr->GetType())->dtype_);
  };
  if (ir::IsOp(call, "reg.duplicate_highest")) {
    // VMI has no position selector. Repeat the last index in a register
    // matching the data width, then predicate the output of the permutation.
    auto reg = ir::As<ir::RegType>(call->GetType());
    const auto lanes = reg->GetShape();
    const auto index_dtype = lanes == 64    ? DataType::UINT32
                             : lanes == 128 ? DataType::UINT16
                                            : DataType::UINT8;
    const auto index_type =
        GetRegTypeString(std::make_shared<ir::RegType>(lanes, index_dtype, ir::RegKind::VecReg));
    auto broadcast_index = [&](int64_t lane) {
      auto index = cg_.NewNamedTemp("dup_index");
      cg_.Emit(index + " = pto.vmi.vbrc " + cg_.GetOrEmitConstant(lane, index_dtype) + " : " +
               RegisterElement(index_dtype) + " -> " + index_type);
      return index;
    };
    const auto indices = broadcast_index(lanes - 1);
    const auto type = GetRegTypeString(reg);
    auto last = cg_.NewNamedTemp(result->name_hint_);
    cg_.Emit(last + " = " + emitter + " " + cg_.GetExprAsCode(args[0]) + ", " + indices + " : " + type +
             ", " + index_type + " -> " + type);
    if (args.size() == 2) {
      auto zero = broadcast_index(0);
      if (index_dtype != reg->GetDType()) {
        auto typed = cg_.NewNamedTemp("dup_zero");
        cg_.Emit(typed + " = pto.vmi.vinterpret_cast " + zero + " : " + index_type + " -> " + type);
        zero = typed;
      }
      auto masked = cg_.NewNamedTemp("dup_masked");
      cg_.Emit(masked + " = pto.vmi.vsel " + cg_.GetExprAsCode(args[1]) + ", " + last + ", " + zero + " : " +
               operand_type(args[1]) + ", " + type + ", " + type + " -> " + type);
      last = masked;
    }
    cg_.BindVarToMlir(result, last);
    return;
  }
  // Some VMI operations have no predicate operand. A zeroing OR of equal
  // operands preserves every active bit, including float NaN payloads and -0.
  auto zero_inactive = [&](std::string input, const ir::RegTypePtr& source, const ir::ExprPtr& mask,
                           const std::string& hint) {
    const auto source_type = GetRegTypeString(source);
    auto carrier_type = source_type;
    if (source->GetDType().IsFloat()) {
      const auto bits = source->GetDType() == DataType::FP32 ? DataType::UINT32 : DataType::UINT16;
      carrier_type =
          GetRegTypeString(std::make_shared<ir::RegType>(source->GetShape(), bits, ir::RegKind::VecReg));
      auto carrier = cg_.NewNamedTemp(hint + "_carrier");
      cg_.Emit(carrier + " = pto.vmi.vinterpret_cast " + input + " : " + source_type + " -> " + carrier_type);
      input = carrier;
    }
    auto masked = cg_.NewNamedTemp(hint + "_masked_carrier");
    cg_.Emit(masked + " = pto.vmi.vor " + input + ", " + input + ", " + cg_.GetExprAsCode(mask) +
             " {pmode = \"zero\"} : " + carrier_type + ", " + carrier_type + ", " + operand_type(mask) +
             " -> " + carrier_type);
    if (carrier_type == source_type) return masked;
    auto restored = cg_.NewNamedTemp(hint + "_masked_input");
    cg_.Emit(restored + " = pto.vmi.vinterpret_cast " + masked + " : " + carrier_type + " -> " + source_type);
    return restored;
  };
  const bool convert = ir::IsOp(call, "reg.convert");
  bool packed_encode = false;
  std::string masked_convert_input;
  if (convert) {
    auto source = ir::As<ir::RegType>(args[0]->GetType());
    const auto src = source->GetDType();
    const auto dst = ir::As<ir::RegType>(call->GetType())->GetDType();
    packed_encode = src == DataType::BF16 && dst.IsPackedFp4();
    if (args.size() == 2 &&
        MaskBeforeConversion(src, dst, ir::GetKwargOr<bool>(call->kwargs_, "saturate", true))) {
      masked_convert_input = zero_inactive(cg_.GetExprAsCode(args[0]), source, args[1], "convert");
    }
  }
  auto emit_full_mask = [this](const ir::ExprPtr& vector, const std::string& name_hint) {
    auto lanes = ir::As<ir::RegType>(vector->GetType())->GetShape();
    auto type = GetRegTypeString(std::make_shared<ir::RegType>(lanes, DataType::BOOL, ir::RegKind::MaskReg));
    auto mask = cg_.NewNamedTemp(name_hint);
    cg_.Emit(mask + " = pto.vmi.pset \"PAT_ALL\" : " + type);
    return std::pair{mask, type};
  };
  const bool indexed_read = ir::IsOp(call, "reg.gather");
  if (indexed_read || ir::IsOp(call, "reg.scatter")) {
    auto target = ir::AsVarLike(args[0]);
    auto addr = reg_addresses_.find(target.get());
    INTERNAL_CHECK_SPAN(addr != reg_addresses_.end(), call->span_)
        << "Internal error: unprepared indexed register address";
    auto tile = ir::As<ir::TileType>(args[0]->GetType());
    const std::string element = RegisterElement(tile->dtype_);
    const std::string ptr_type = "!pto.ptr<" + element + ", ub>";
    auto pointer = addr->second;
    // Index vectors are element offsets from the view, whereas tile_buf_addr
    // denotes the allocation. Shift the base exactly once, without rewriting
    // the user's index vector (which may have a narrower integer width).
    if (tile->tile_view_ && tile->tile_view_->start_offset) {
      auto origin = cg_.EmitArithOperand(tile->tile_view_->start_offset, "index");
      auto adjusted = cg_.NewNamedTemp("reg_indexed_base");
      cg_.Emit(adjusted + " = pto.addptr " + pointer + ", " + origin + " : <" + element +
               ", ub>, index -> <" + element + ", ub>");
      pointer = adjusted;
    }
    const size_t base_index = indexed_read ? 3 : 4;
    if (args.size() > base_index) {
      // A scalar base shift is independent of the index element width. Keep
      // the original index register and predicate unchanged for gather/scatter.
      auto offset = cg_.GetExprAsCode(args[base_index]);
      auto adjusted = cg_.NewNamedTemp("reg_indexed_offset_base");
      cg_.Emit(adjusted + " = pto.addptr " + pointer + ", " + offset + " : <" + element +
               ", ub>, index -> <" + element + ", ub>");
      pointer = adjusted;
    }
    // PTOAS >= 0.72 conservatively synchronizes unknown indexed footprints,
    // including aliased views and surrounding contiguous UB accesses.
    if (indexed_read) {
      auto name = cg_.NewNamedTemp(result->name_hint_);
      cg_.Emit(name + " = " + emitter + " " + pointer + ", " + cg_.GetExprAsCode(args[1]) + ", " +
               cg_.GetExprAsCode(args[2]) + " {pmode = \"zero\"} : " + ptr_type + ", " +
               operand_type(args[1]) + ", " + operand_type(args[2]) + " -> " +
               GetRegTypeString(ir::As<ir::RegType>(call->GetType())));
      cg_.BindVarToMlir(result, name);
    } else {
      // Scatter is intrinsically mask-governed: inactive addresses retain their
      // contents. Its PTOAS schema uses zero pmode, not vstore's merge attribute.
      cg_.Emit(emitter + " " + cg_.GetExprAsCode(args[2]) + ", " + pointer + ", " +
               cg_.GetExprAsCode(args[1]) + ", " + cg_.GetExprAsCode(args[3]) + " : " +
               operand_type(args[2]) + ", " + ptr_type + ", " + operand_type(args[1]) + ", " +
               operand_type(args[3]));
      cg_.BindVarToMlir(result, cg_.GetExprAsCode(args[0]));
      auto ctx = cg_.GetCommCtxSSAFor(target.get());
      if (!ctx.empty()) cg_.RegisterCommCtxFor(result, ctx);
    }
    return;
  }
  const bool store = ir::IsOp(call, "reg.store");
  if (store || ir::IsOp(call, "reg.load")) {
    // Dynamic offsets pass directly to VMI; initialization analysis is an
    // optional static check, not a precondition for emitting an address.
    auto target = ir::AsVarLike(args[0]);
    auto addr = reg_addresses_.find(target.get());
    CHECK_SPAN(addr != reg_addresses_.end(), call->span_) << "Unprepared external register address";
    auto tile = ir::As<ir::TileType>(args[0]->GetType());
    std::string ptr_type = "!pto.ptr<" + RegisterElement(tile->dtype_) + ", ub>";
    auto offset = cg_.GetExprAsCode(args[1]);
    // Reg memory analysis includes a TileView origin in the proven interval.
    // Add that same element origin to the emitted VMI access; tile_buf_addr
    // points at the MemRef base and does not encode TileView.start_offset.
    if (tile->tile_view_ && tile->tile_view_->start_offset) {
      auto origin = cg_.EmitArithOperand(tile->tile_view_->start_offset, "index");
      auto adjusted = cg_.NewNamedTemp("reg_view_offset");
      cg_.Emit(adjusted + " = arith.addi " + offset + ", " + origin + " : index");
      offset = adjusted;
    }
    const auto stride = ir::GetKwargOr<int>(call->kwargs_, "block_stride", 0);
    std::string access = addr->second + "[" + offset + "]";
    if (stride) {
      auto scalar = cg_.NewNamedTemp("reg_block_stride");
      cg_.Emit(scalar + " = arith.constant " + std::to_string(stride) + " : i16");
      access += ", " + scalar;
    }
    if (store) {
      std::string line = emitter + " " + cg_.GetExprAsCode(args[2]) + ", " + access;
      // VMI prints the offset type after the pointer. A block stride is an
      // implicit i16 and its predicate is explicit, even for an all-lane store.
      auto types = operand_type(args[2]) + ", " + ptr_type + ", index";
      if (args.size() == 4 || stride) {
        auto [mask, mask_type] = args.size() == 4
                                     ? std::pair{cg_.GetExprAsCode(args[3]), operand_type(args[3])}
                                     : emit_full_mask(args[2], "store_all");
        line += ", " + mask;
        if (!stride) line += " {pmode = \"merge\"}";
        types += ", " + mask_type;
      }
      cg_.Emit(line + " : " + types);
      // VMI stores have no SSA result. The IR's updated Tile version denotes
      // the same mutable handle, so bind it to the destination's existing SSA.
      cg_.BindVarToMlir(result, cg_.GetExprAsCode(args[0]));
      auto ctx = cg_.GetCommCtxSSAFor(target.get());
      if (!ctx.empty()) cg_.RegisterCommCtxFor(result, ctx);
      return;
    }
    auto name = cg_.NewNamedTemp(result->name_hint_);
    cg_.Emit(name + " = " + emitter + " " + access + " : " + ptr_type + ", index -> " +
             GetRegTypeString(ir::As<ir::RegType>(call->GetType())));
    cg_.BindVarToMlir(result, name);
    return;
  }
  if (ir::IsOp(call, "reg.convert") && ir::As<ir::RegType>(args[0]->GetType())->GetDType().IsPackedFp4() &&
      ir::As<ir::RegType>(call->GetType())->GetDType() == DataType::BF16) {
    // VMI vcvt preserves its element count. The native conversion row takes
    // packed FP4 carriers to bf16x2; reinterpret the pair to ordinary BF16 lanes.
    auto src = ir::As<ir::RegType>(args[0]->GetType());
    auto pair_type = "!pto.vmi.vreg<" + std::to_string(src->GetShape()) + "x!pto.bf16x2>";
    auto pair = cg_.NewNamedTemp("reg_fp4_pair");
    auto name = cg_.NewNamedTemp(result->name_hint_);
    const bool masked = args.size() == 2;
    const auto pred = masked ? ", " + cg_.GetExprAsCode(args[1]) : "";
    const auto pred_type = masked ? ", " + operand_type(args[1]) : "";
    cg_.Emit(pair + " = pto.vmi.vcvt " + cg_.GetExprAsCode(args[0]) + pred + " : " + operand_type(args[0]) +
             pred_type + " -> " + pair_type);
    cg_.Emit(name + " = pto.vmi.vinterpret_cast " + pair + " : " + pair_type + " -> " +
             GetRegTypeString(ir::As<ir::RegType>(call->GetType())));
    cg_.BindVarToMlir(result, name);
    return;
  }
  // PTOAS VMULL uniquely spells the signed form as signless i32 (and rejects
  // si32). Bitwise reinterpretation bridges that ABI without changing PyPTO's
  // signed register type or numerically converting either product half.
  const bool signed_mull =
      ir::IsOp(call, "reg.mull") && ir::As<ir::RegType>(args[0]->GetType())->GetDType() == DataType::INT32;
  auto mull_type = [](const ir::RegTypePtr& type) {
    return "!pto.vmi.vreg<" + std::to_string(type->GetShape()) + "xi32>";
  };
  const bool copy = ir::IsOp(call, "reg.copy");
  auto result_reg = ir::As<ir::RegType>(call->GetType());
  // Keep BF16 copy bit-preserving by selecting through the 16-bit integer VMI form.
  ir::RegTypePtr bitwise_reg;
  if (result_reg && ((copy && result_reg->GetDType() == DataType::BF16) ||
                     (ir::IsOp(call, "reg.bitwise_not") && result_reg->GetDType().IsFloat()))) {
    auto bits = result_reg->GetDType() == DataType::FP32 ? DataType::UINT32 : DataType::UINT16;
    bitwise_reg = std::make_shared<ir::RegType>(result_reg->GetShape(), bits, ir::RegKind::VecReg);
  }
  const bool unmasked_interleave =
      (ir::IsOp(call, "reg.intlv") || ir::IsOp(call, "reg.dintlv")) && args.size() == 2;
  std::string operands, types, attrs;
  if (packed_encode) {
    auto input = masked_convert_input.empty() ? cg_.GetExprAsCode(args[0]) : masked_convert_input;
    auto target = ir::As<ir::RegType>(call->GetType());
    types = "!pto.vmi.vreg<" + std::to_string(target->GetShape()) + "x!pto.bf16x2>";
    operands = cg_.NewNamedTemp("convert_bf16_pair");
    cg_.Emit(operands + " = pto.vmi.vinterpret_cast " + input + " : " + operand_type(args[0]) + " -> " +
             types);
  }
  // VMI broadcast and predicate logic take no governing mask. Apply it to
  // their result below, after the ordinary unpredicated operation.
  const bool masked_broadcast = ir::IsOp(call, "reg.broadcast") && args.size() == 2;
  const bool controlled_logic = (ir::IsOp(call, "reg.mask_not") && args.size() == 2) ||
                                (ir::IsOp(call, "reg.mask_or") && args.size() == 3);
  size_t operand_count = masked_convert_input.empty() ? args.size() : 1;
  if (masked_broadcast || controlled_logic) --operand_count;
  for (size_t i = 0; !packed_encode && i < operand_count; ++i) {
    const auto& arg = args[copy ? 2 - i : i];
    if (!operands.empty()) {
      operands += ", ";
      types += ", ";
    }
    auto value = masked_convert_input.empty() ? cg_.GetExprAsCode(arg) : masked_convert_input;
    auto type = operand_type(arg);
    if (bitwise_reg) {
      if (auto reg = ir::As<ir::RegType>(arg->GetType()); reg && reg->GetRegKind() == ir::RegKind::VecReg) {
        auto bits = cg_.NewNamedTemp("reg_input_bits");
        auto bits_type = GetRegTypeString(bitwise_reg);
        cg_.Emit(bits + " = pto.vmi.vinterpret_cast " + value + " : " + type + " -> " + bits_type);
        value = bits;
        type = bits_type;
      }
    }
    if (signed_mull) {
      if (auto reg = ir::As<ir::RegType>(arg->GetType()); reg && reg->GetRegKind() == ir::RegKind::VecReg) {
        auto typed = cg_.NewNamedTemp("mull_signed_input");
        auto signless = mull_type(reg);
        cg_.Emit(typed + " = pto.vmi.vinterpret_cast " + value + " : " + type + " -> " + signless);
        value = typed;
        type = signless;
      }
    }
    if (ir::IsOp(call, "reg.broadcast") || ir::IsOp(call, "reg.adds") || ir::IsOp(call, "reg.muls") ||
        ir::IsOp(call, "reg.maximums") || ir::IsOp(call, "reg.minimums") || ir::IsOp(call, "reg.compares")) {
      auto scalar = ir::As<ir::ScalarType>(arg->GetType());
      if (scalar && scalar->dtype_.IsSignedInt()) {
        const auto signed_type = RegisterElement(scalar->dtype_);
        auto typed = cg_.NewNamedTemp("broadcast_scalar");
        cg_.Emit(typed + " = builtin.unrealized_conversion_cast " + value + " : " + type + " to " +
                 signed_type);
        value = typed;
        type = signed_type;
      }
    }
    operands += value;
    types += type;
  }
  if (unmasked_interleave) {
    // VMI requires a predicate even for an all-active public call. Generate it
    // locally so PTOAS can recognize the all-active load/rearrangement chain
    // and preserve its fusion opportunities.
    auto [mask, mask_type] = emit_full_mask(args[0], "interleave_all");
    operands += ", " + mask;
    types += ", " + mask_type;
  }
  if (ir::IsOp(call, "reg.full_mask")) operands = "\"PAT_ALL\"";
  if (ir::IsOp(call, "reg.create_group_mask")) {
    const auto groups = ir::GetRequiredKwarg<int>(call->kwargs_, "num_groups", "reg.create_group_mask");
    const auto size = ir::GetRequiredKwarg<int>(call->kwargs_, "group_size", "reg.create_group_mask");
    // The native grouped mask stops at eight groups. For more groups VCI
    // provides i % group_size directly. At most 256 lanes means the in-range
    // count and every group position fit in one byte.
    if (groups > 8) {
      auto zero = cg_.GetOrEmitConstant(int64_t{0}, DataType::INT8);
      auto positions = cg_.NewNamedTemp("group_positions");
      auto count = cg_.NewNamedTemp("group_count");
      auto [all, mask_type] = emit_full_mask(result, "group_all");
      auto vector_type = "!pto.vmi.vreg<" + std::to_string(result_reg->GetShape()) + "xi8>";
      cg_.Emit(positions + " = pto.vmi.vci " + zero + " {group = " + std::to_string(groups) +
               " : i64} : i8 -> " + vector_type);
      cg_.Emit(count + " = arith.index_cast " + operands + " : index to i8");
      auto name = cg_.NewNamedTemp(result->name_hint_);
      cg_.Emit(name + " = pto.vmi.vcmps " + positions + ", " + count + ", " + all +
               " {cmp = \"lt\"} : " + vector_type + ", i8, " + mask_type + " -> " + mask_type);
      cg_.BindVarToMlir(result, name);
      return;
    }
    attrs = " {num_groups = " + std::to_string(groups) + ", group_size = " + std::to_string(size) + "}";
  }
  if (ir::IsOp(call, "reg.index_gen")) {
    auto order = ir::GetStringKwarg(call->kwargs_, "order", "ascending");
    attrs = order == "descending" ? " {order = \"DESC\"}" : " {order = \"ASC\"}";
  }
  if (ir::IsOp(call, "reg.compare") || ir::IsOp(call, "reg.compares")) {
    attrs = " {cmp = \"" + ir::GetStringKwarg(call->kwargs_, "predicate", "") + "\"}";
  }
  if (ir::IsOp(call, "reg.convert")) {
    // The schema validates pair-specific attributes. Absence matters: widening
    // conversions prohibit rounding/saturate, and integer narrowing prohibits
    // rounding. Do not invent floating conversion defaults here.
    std::vector<std::string> attributes;
    for (const auto& [key, value] : call->kwargs_) {
      if (key == "rounding") {
        attributes.push_back("rounding = \"" + std::any_cast<std::string>(value) + "\"");
      } else if (key == "saturate") {
        attributes.push_back(std::string("saturate = \"") + (std::any_cast<bool>(value) ? "SAT" : "NOSAT") +
                             "\"");
      }
    }
    for (const auto& attr : attributes) {
      attrs += attrs.empty() ? " {" : ", ";
      attrs += attr;
    }
    if (!attrs.empty()) attrs += "}";
  }

  // A grouped reduction keeps the same VMI opcode as a full one and selects the
  // grouped form with `group`, which PTOAS reads as the group COUNT, not the
  // group width. `reassoc` can accompany it on reduce_sum, so build both here
  // instead of letting the generic attribute loop below overwrite one.
  if (ir::IsOp(call, "reg.reduce_sum") || ir::IsOp(call, "reg.reduce_max") ||
      ir::IsOp(call, "reg.reduce_min")) {
    std::vector<std::string> attributes;
    const auto group_size = call->GetKwarg<int>("group_size", 0);
    if (group_size > 0) {
      auto source = ir::As<ir::RegType>(args[0]->GetType());
      INTERNAL_CHECK_SPAN(source, call->span_) << "Internal error: reduction source must be a register";
      attributes.push_back("group = " + std::to_string(source->GetShape() / group_size));
    }
    if (call->GetKwarg<bool>("reassoc", false)) attributes.emplace_back("reassoc");
    for (const auto& attr : attributes) {
      attrs += attrs.empty() ? " {" : ", ";
      attrs += attr;
    }
    if (!attrs.empty()) attrs += "}";
  }
  if (ir::IsOp(call, "reg.group_broadcast")) {
    // num_groups is the source lane count; the schema derives it there too.
    auto source = ir::As<ir::RegType>(args[0]->GetType());
    INTERNAL_CHECK_SPAN(source, call->span_) << "Internal error: group_broadcast source must be a register";
    attrs = " {num_groups = " + std::to_string(source->GetShape()) + "}";
  }

  // Only schemas with a pmode attribute may emit it. Carry operations have
  // a mandatory governing mask but no pmode, unlike ordinary arithmetic.
  // PTOAS accepts only zero here, so merging XOR selects its lhs below.
  for (const auto& kwarg : call->kwargs_) {
    if (kwarg.first == "pmode") attrs = " {pmode = \"zero\"}";
  }
  if (auto tuple = ir::As<ir::TupleType>(call->GetType())) {
    std::vector<std::string> names;
    std::string results, result_types;
    for (size_t i = 0; i < tuple->types_.size(); ++i) {
      auto type = ir::As<ir::RegType>(tuple->types_[i]);
      INTERNAL_CHECK_SPAN(type, call->span_) << "Internal error: RegOp tuple must contain registers";
      auto name = cg_.NewNamedTemp(result->name_hint_ + "_" + std::to_string(i));
      if (i) {
        results += ", ";
        result_types += ", ";
      }
      results += name;
      result_types += signed_mull ? mull_type(type) : GetRegTypeString(type);
      names.push_back(name);
    }
    cg_.Emit(results + " = " + emitter + " " + operands + attrs + " : " + types + " -> " + result_types);
    if (signed_mull) {
      for (size_t i = 0; i < names.size(); ++i) {
        auto type = ir::As<ir::RegType>(tuple->types_[i]);
        auto typed = cg_.NewNamedTemp("mull_signed_result");
        cg_.Emit(typed + " = pto.vmi.vinterpret_cast " + names[i] + " : " + mull_type(type) + " -> " +
                 GetRegTypeString(type));
        names[i] = typed;
      }
    }
    // Masked reg.intlv/reg.dintlv keep their predicate: PTOAS >= 0.74 owns
    // inactive-lane zeroing for both outputs without converting active BF16
    // payloads. Bind native results directly, without PyPTO vsel/bitcast
    // compensation. The independent small-VL placement issue is PTOAS #1659.
    reg_tuple_values_[result.get()] = std::move(names);
    return;
  }
  auto name = cg_.NewNamedTemp(result->name_hint_);
  auto type = GetRegTypeString(bitwise_reg ? bitwise_reg : result_reg);
  if (ir::IsOp(call, "reg.mask_prefix_sum")) {
    // PTOAS requires a signless result for active_prefix_index. Reinterpret
    // it so PyPTO INT32 consumers receive their usual signed register type.
    const std::string signless_type = "!pto.vmi.vreg<64xi32>";
    auto signless = cg_.NewNamedTemp("prefix_signless");
    cg_.Emit(signless + " = \"" + emitter + "\"(" + operands + ") : (" + types + ") -> " + signless_type);
    cg_.Emit(name + " = pto.vmi.vinterpret_cast " + signless + " : " + signless_type + " -> " + type);
  } else if (ir::IsOp(call, "reg.axpy") || ir::IsOp(call, "reg.lrelu")) {
    // These scalar-float VMI schemas provide only MLIR's generic assembly form.
    cg_.Emit(name + " = \"" + emitter + "\"(" + operands + ")" + attrs + " : (" + types + ") -> " + type);
  } else {
    cg_.Emit(name + " = " + emitter + " " + operands + attrs + " : " +
             (types.empty() ? type : types + " -> " + type));
  }
  if (masked_broadcast) {
    name = zero_inactive(name, result_reg, args.back(), "broadcast");
  } else if (controlled_logic) {
    auto controlled = cg_.NewNamedTemp("controlled_mask");
    cg_.Emit(controlled + " = pto.vmi.vand " + name + ", " + cg_.GetExprAsCode(args.back()) + " : " + type +
             ", " + type + " -> " + type);
    name = controlled;
  } else if (IsMergingXor(call)) {
    auto merged = cg_.NewNamedTemp("xor_merged");
    cg_.Emit(merged + " = pto.vmi.vsel " + cg_.GetExprAsCode(args[2]) + ", " + name + ", " +
             cg_.GetExprAsCode(args[0]) + " : " + operand_type(args[2]) + ", " + type + ", " + type + " -> " +
             type);
    name = merged;
  }
  if (bitwise_reg) {
    auto restored = cg_.NewNamedTemp("reg_result_bits");
    cg_.Emit(restored + " = pto.vmi.vinterpret_cast " + name + " : " + type + " -> " +
             GetRegTypeString(result_reg));
    name = restored;
  }
  cg_.BindVarToMlir(result, name);
}
}  // namespace pypto::codegen
