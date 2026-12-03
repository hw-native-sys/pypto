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
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/type.h"

namespace pypto::codegen {
namespace {
using namespace ir;  // NOLINT(build/namespaces)

// Tile storage keeps its ordinary signless element type. Register arithmetic
// needs explicit signedness: VMI interprets a signless integer as unsigned.
std::string RegisterElement(DataType dtype) {
  if (dtype.IsSignedInt()) return "si" + std::to_string(dtype.GetBit());
  if (dtype.IsUnsignedInt()) return "ui" + std::to_string(dtype.GetBit());
  if (dtype == DataType::FP16) return "f16";
  if (dtype == DataType::BF16) return "bf16";
  if (dtype == DataType::FP8E4M3FN) return "f8E4M3FN";
  if (dtype == DataType::FP8E5M2) return "f8E5M2";
  if (dtype == DataType::HF8) return "!pto.hif8";
  if (dtype == DataType::FP4E2M1X2) return "!pto.f4E2M1x2";
  if (dtype == DataType::FP4E1M2X2) return "!pto.f4E1M2x2";
  return "f32";
}

// Pre-scan one RegScope before emitting it: pointer extraction must dominate
// vecscope, while SSA bindings for values defined inside must not escape it.
class ScopeOperands : public IRVisitor {
 public:
  // Access sites whose Tile operands need an external UB pointer.
  std::vector<CallPtr> memory;
  bool micro = false;
  // Store/control-flow result -> source view. Stores change bytes, not Tile
  // ownership; branch aliases additionally require both sources to agree.
  std::map<const Var*, VarPtr> aliases;
  // Both arms must resolve to the same external view before an if result can
  // use one pointer hoisted outside vecscope. Keep both sources for validation.
  std::vector<std::pair<VarPtr, VarPtr>> branch_sources;
  // Bind these results to the proven external handle before branch emission;
  // a fresh phi buffer would require an unsupported Tile copy inside vecscope.
  std::vector<VarPtr> tile_branch_results;
  // Assignment-defined scalar/register bindings to discard on scope exit.
  std::vector<VarPtr> locals;

 protected:
  void VisitStmt_(const AssignStmtPtr& stmt) override {
    if (As<RegType>(stmt->var_->GetType()) || As<ScalarType>(stmt->var_->GetType())) {
      locals.push_back(stmt->var_);
    }
    if (auto call = As<Call>(stmt->value_); call && (IsOp(call, "reg.store") || IsOp(call, "reg.scatter"))) {
      aliases.emplace(stmt->var_.get(), AsVarLike(call->args_[0]));
    }
    if (auto call = As<Call>(stmt->value_); call && IsOp(call, "reg.squeeze_store_flush")) {
      aliases.emplace(stmt->var_.get(), AsVarLike(call->args_[1]));
    }
    IRVisitor::VisitStmt_(stmt);
  }
  void VisitExpr_(const CallPtr& call) override {
    micro |= IsOp(call, "reg.squeeze_store_init");
    if (IsOp(call, "reg.load") || IsOp(call, "reg.store") || IsOp(call, "reg.gather") ||
        IsOp(call, "reg.scatter") || IsOp(call, "reg.squeeze_store_step") ||
        IsOp(call, "reg.squeeze_store_flush")) {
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
    auto then_yield = stmt->then_body_;
    auto else_yield = stmt->else_body_ ? stmt->else_body_ : nullptr;
    for (size_t i = 0; i < stmt->return_vars_.size(); ++i) {
      if (!As<TileType>(stmt->return_vars_[i]->GetType())) continue;
      INTERNAL_CHECK_SPAN(then_yield && else_yield && i < then_yield->yield_values_.size() &&
                              i < else_yield->yield_values_.size(),
                          stmt->span_)
          << "Internal error: register Tile branch result requires yields from both arms";
      auto then_value = AsVarLike(then_yield->yield_values_[i]);
      auto else_value = AsVarLike(else_yield->yield_values_[i]);
      INTERNAL_CHECK_SPAN(then_value && else_value, stmt->span_)
          << "Internal error: register Tile branch yields require variables";
      aliases.emplace(stmt->return_vars_[i].get(), then_value);
      branch_sources.emplace_back(then_value, else_value);
      tile_branch_results.push_back(stmt->return_vars_[i]);
    }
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

std::string PTOCodegen::GetRegTypeString(const ir::RegTypePtr& type) const {
  const auto* reg = backend_->GetExtension<backend::AscendRegSpec>();
  CHECK(type && reg && reg->SupportsRegType(*type)) << "Unsupported A5 register type";
  if (type->GetRegKind() == ir::RegKind::UReg) {
    CHECK(micro_reg_scope_) << "UReg requires squeeze-store micro lowering";
    return "!pto.align";
  }
  if (micro_reg_scope_) {
    if (type->GetRegKind() == ir::RegKind::MaskReg) {
      CHECK(type->GetShape() == 64 || type->GetShape() == 128)
          << "Squeeze-store micro lowering requires 64- or 128-lane masks";
      return "!pto.mask<b" + std::to_string(2048 / type->GetShape()) + ">";
    }
    CHECK(type->GetShape() * type->GetDType().GetByte() == 256)
        << "Squeeze-store micro lowering requires full 256-byte registers";
    return "!pto.vreg<" + std::to_string(type->GetShape()) + "x" + RegisterElement(type->GetDType()) + ">";
  }
  if (type->GetRegKind() == ir::RegKind::MaskReg) {
    return "!pto.vmi.mask<" + std::to_string(type->GetShape()) + "xpred>";
  }
  return "!pto.vmi.vreg<" + std::to_string(type->GetShape()) + "x" + RegisterElement(type->GetDType()) + ">";
}

void PTOCodegen::VisitStmt_(const ir::RegScopeStmtPtr& scope) {
  CHECK_SPAN(!inside_reg_scope_, scope->span_) << "RegScope cannot nest";
  if (separate_vf_) {
    EmitVFHelperCall(scope);
    return;
  }
  CHECK_SPAN(scope->AutoSync(), scope->span_)
      << "Manual RegScope synchronization requires generate_bundle(); combined diagnostic output "
         "and skip_ptoas=True cannot encode per-helper compilation policy";
  ScopeOperands operands;
  // A plain Tile alias may have been defined before this RegScope. Preserve
  // that handle provenance so equivalent external names compare identically.
  operands.aliases.insert(fs_.tile_aliases.begin(), fs_.tile_aliases.end());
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
    BindVarToMlir(result, GetExprAsCode(resolve_external(result)));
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
      it->second = NewNamedTemp(external->name_hint_ + "_reg_ptr");
      Emit(it->second + " = pto.tile_buf_addr " + GetExprAsCode(external) + " : " +
           GetExprTypeAnnotation(external) + " -> !pto.ptr<" + GetTypeString(tile->dtype_) + ", ub>");
    }
    // Tile storage uses signless integers, while VMI requires pointer and
    // register element types to agree, including explicit signedness.
    if (inserted && tile->dtype_.IsSignedInt()) {
      auto typed = NewNamedTemp(external->name_hint_ + "_signed_ptr");
      Emit(typed + " = pto.castptr " + it->second + " : !pto.ptr<" + GetTypeString(tile->dtype_) +
           ", ub> -> !pto.ptr<" + RegisterElement(tile->dtype_) + ", ub>");
      it->second = typed;
    }
    reg_addresses_[target.get()] = it->second;
  }
  inside_reg_scope_ = true;
  micro_reg_scope_ = operands.micro;
  EmitStructural("pto.vecscope {");
  IncreaseIndent();
  VisitStmt(scope->body_);
  DecreaseIndent();
  EmitStructural("}");
  CHECK_SPAN(!squeeze_destination_, scope->span_) << "Unflushed squeeze-store state";
  inside_reg_scope_ = false;
  micro_reg_scope_ = false;
  reg_addresses_.clear();
  reg_tuple_values_.clear();
  for (const auto& local : operands.locals) fs_.var_to_mlir.erase(local.get());
}

bool PTOCodegen::TryEmitMicroRegCall(const ir::CallPtr& call, const ir::VarPtr& result) {
  using namespace ir;  // NOLINT(build/namespaces)
  const auto& args = call->args_;
  auto type = [this](const ExprPtr& expr) {
    if (auto reg = As<RegType>(expr->GetType())) return GetRegTypeString(reg);
    return GetTypeString(As<ScalarType>(expr->GetType())->dtype_);
  };
  auto value = [this](const ExprPtr& expr) { return GetExprAsCode(expr); };
  const auto name = NewNamedTemp(result->name_hint_);
  auto bind = [&] { BindVarToMlir(result, name); };
  auto full_mask = [&](int64_t lanes) {
    const auto mask_type =
        GetRegTypeString(std::make_shared<RegType>(lanes, DataType::BOOL, RegKind::MaskReg));
    auto mask = NewNamedTemp("squeeze_all");
    Emit(mask + " = pto.pset_b" + std::to_string(2048 / lanes) + " \"PAT_ALL\" : " + mask_type);
    return mask;
  };
  auto pointer = [&](const ExprPtr& target, const ExprPtr& offset) {
    auto var = AsVarLike(target);
    auto address = reg_addresses_.find(var.get());
    INTERNAL_CHECK_SPAN(address != reg_addresses_.end(), call->span_)
        << "Internal error: missing squeeze-store memory capture";
    auto tile = As<TileType>(target->GetType());
    const auto element = RegisterElement(tile->dtype_);
    auto index = value(offset);
    if (tile->tile_view_ && tile->tile_view_->start_offset) {
      const auto origin = EmitArithOperand(tile->tile_view_->start_offset, "index");
      const auto adjusted = NewNamedTemp("squeeze_view_offset");
      Emit(adjusted + " = arith.addi " + index + ", " + origin + " : index");
      index = adjusted;
    }
    const auto base = NewNamedTemp("squeeze_base");
    Emit(base + " = pto.addptr " + address->second + ", " + index + " : <" + element + ", ub>, index -> <" +
         element + ", ub>");
    return base;
  };

  if (IsOp(call, "reg.squeeze_store_init")) {
    CHECK_SPAN(!squeeze_destination_, call->span_) << "Squeeze streams cannot nest";
    squeeze_cursor_ = pointer(args[0], args[1]);
    auto tile = As<TileType>(args[0]->GetType());
    squeeze_pointer_type_ = "!pto.ptr<" + RegisterElement(tile->dtype_) + ", ub>";
    squeeze_destination_ = args[0];
    Emit("pto.sprclr \"AR\"");
    Emit(name + " = pto.init_align : !pto.align");
    bind();
    return true;
  }
  if (IsOp(call, "reg.squeeze_store_step") || IsOp(call, "reg.squeeze_store_flush")) {
    CHECK_SPAN(squeeze_destination_ && squeeze_destination_ == args[1], call->span_)
        << "Squeeze-store state must use its original destination";
    if (IsOp(call, "reg.squeeze_store_step")) {
      // Keep vsqz directly connected to vstur: PTOAS chooses SQZ MODE_STORED
      // from this use, and pushes the SQZN count needed by the corresponding store.
      auto packed = NewNamedTemp("squeeze_packed");
      Emit(packed + " = pto.vsqz " + value(args[2]) + ", " + value(args[3]) + " : " + type(args[2]) + ", " +
           type(args[3]) + " -> " + type(args[2]));
      Emit(name + " = pto.vstur " + value(args[0]) + ", " + packed + ", " + squeeze_cursor_ +
           ", \"POST_UPDATE\" : !pto.align, " + type(args[2]) + ", " + squeeze_pointer_type_ +
           " -> !pto.align");
      bind();
    } else {
      Emit("pto.vstar " + value(args[0]) + ", " + squeeze_cursor_ + " : !pto.align, " +
           squeeze_pointer_type_);
      BindVarToMlir(result, value(args[1]));
      squeeze_destination_.reset();
      squeeze_cursor_.clear();
      squeeze_pointer_type_.clear();
    }
    return true;
  }
  if (IsOp(call, "reg.load") || IsOp(call, "reg.store")) {
    CHECK_SPAN(GetKwargOr<int>(call->kwargs_, "block_stride", 0) == 0, call->span_)
        << "Squeeze-store micro lowering requires contiguous register loads and stores";
    const auto base = pointer(args[0], args[1]);
    auto tile = As<TileType>(args[0]->GetType());
    auto ptr_type = "!pto.ptr<" + RegisterElement(tile->dtype_) + ", ub>";
    auto zero = GetOrEmitConstant(int64_t{0}, DataType::INDEX);
    if (IsOp(call, "reg.load")) {
      Emit(name + " = pto.vlds " + base + "[" + zero + "] : " + ptr_type + ", index -> " +
           GetRegTypeString(As<RegType>(call->GetType())));
      bind();
    } else {
      auto lanes = As<RegType>(args[2]->GetType())->GetShape();
      auto mask = args.size() == 4 ? value(args[3]) : full_mask(lanes);
      auto mask_type = GetRegTypeString(std::make_shared<RegType>(lanes, DataType::BOOL, RegKind::MaskReg));
      Emit("pto.vsts " + value(args[2]) + ", " + base + "[" + zero + "], " + mask + " : " + type(args[2]) +
           ", " + ptr_type + ", index, " + mask_type);
      BindVarToMlir(result, value(args[0]));
    }
    return true;
  }
  auto result_reg = As<RegType>(call->GetType());
  CHECK_SPAN(result_reg, call->span_) << "Unsupported result in squeeze-store micro lowering";
  auto result_type = GetRegTypeString(result_reg);
  if (IsOp(call, "reg.full_mask")) {
    Emit(name + " = pto.pset_b" + std::to_string(2048 / result_reg->GetShape()) +
         " \"PAT_ALL\" : " + result_type);
  } else if (IsOp(call, "reg.active_mask")) {
    auto count = NewNamedTemp("squeeze_count");
    auto unused = NewNamedTemp("squeeze_unused_count");
    Emit(count + " = arith.index_cast " + value(args[0]) + " : index to i32");
    Emit(name + ", " + unused + " = pto.plt_b" + std::to_string(2048 / result_reg->GetShape()) + " " + count +
         " : i32 -> " + result_type + ", i32");
  } else if (IsOp(call, "reg.compare") || IsOp(call, "reg.compares")) {
    auto opcode = IsOp(call, "reg.compare") ? "pto.vcmp" : "pto.vcmps";
    Emit(name + " = " + opcode + " " + value(args[0]) + ", " + value(args[1]) + ", " + value(args[2]) +
         ", \"" + GetStringKwarg(call->kwargs_, "predicate", "") + "\" : " + type(args[0]) + ", " +
         type(args[1]) + ", " + type(args[2]) + " -> " + result_type);
  } else if (IsOp(call, "reg.squeeze")) {
    Emit(name + " = pto.vsqz " + value(args[0]) + ", " + value(args[1]) + " : " + type(args[0]) + ", " +
         type(args[1]) + " -> " + result_type);
  } else if (IsOp(call, "reg.select")) {
    Emit(name + " = pto.vsel " + value(args[1]) + ", " + value(args[2]) + ", " + value(args[0]) + " : " +
         type(args[1]) + ", " + type(args[2]) + ", " + type(args[0]) + " -> " + result_type);
  } else if (IsOp(call, "reg.interpret_cast")) {
    Emit(name + " = pto.vbitcast " + value(args[0]) + " : " + type(args[0]) + " -> " + result_type);
  } else if (IsOp(call, "reg.broadcast")) {
    CHECK_SPAN(As<ScalarType>(args[0]->GetType()), call->span_)
        << "Squeeze-store micro broadcast requires a scalar";
    Emit(name + " = pto.vbr " + value(args[0]) + " : " + type(args[0]) + " -> " + result_type);
  } else if (IsOp(call, "reg.index_gen")) {
    auto input = value(args[0]);
    auto scalar_type = type(args[0]);
    auto generated_type = result_type;
    // VCI uses a signless integer ABI. Preserve all unsigned index bits by
    // reinterpreting the result, rather than converting through floating point.
    if (result_reg->GetDType().IsUnsignedInt()) {
      scalar_type = "i" + std::to_string(result_reg->GetDType().GetBit());
      auto cast = NewNamedTemp("squeeze_index_base");
      Emit(cast + " = builtin.unrealized_conversion_cast " + input + " : " + type(args[0]) + " to " +
           scalar_type);
      input = cast;
      generated_type = "!pto.vreg<" + std::to_string(result_reg->GetShape()) + "x" + scalar_type + ">";
    }
    auto generated = generated_type == result_type ? name : NewNamedTemp("squeeze_indices");
    Emit(generated + " = pto.vci " + input + " {order = \"ASC\"} : " + scalar_type + " -> " + generated_type);
    if (generated != name) {
      Emit(name + " = pto.vbitcast " + generated + " : " + generated_type + " -> " + result_type);
    }
  } else if (IsOp(call, "reg.mask_and") || IsOp(call, "reg.mask_or") || IsOp(call, "reg.mask_xor") ||
             IsOp(call, "reg.mask_not")) {
    auto all = full_mask(result_reg->GetShape());
    auto opcode = "pto.p" + call->op_->name_.substr(std::string("reg.mask_").size());
    std::string operands = value(args[0]);
    std::string types = type(args[0]);
    if (args.size() == 2) {
      operands += ", " + value(args[1]);
      types += ", " + type(args[1]);
    }
    Emit(name + " = " + opcode + " " + operands + ", " + all + " : " + types + ", " + result_type + " -> " +
         result_type);
  } else {
    CHECK_SPAN(false, call->span_) << call->op_->name_ << " is not supported in squeeze-store micro lowering";
  }
  bind();
  return true;
}

bool PTOCodegen::TryEmitRegCall(const ir::CallPtr& call, const ir::VarPtr& result) {
  // Assignment RHS expressions also include scalar arithmetic and plain aliases.
  // Let the normal emitter handle these instead of dereferencing a failed cast.
  if (!call) return false;
  auto& registry = ir::OpRegistry::GetInstance();
  if (!registry.IsRegistered(call->op_->name_)) return false;
  const auto& entry = registry.GetEntry(call->op_->name_);
  const auto& spec = entry.GetRegSpec();
  if (!spec) return false;
  CHECK_SPAN(inside_reg_scope_ && result, call->span_)
      << "Register operations require a named assignment inside RegScope";
  // Revalidate forged/deserialized calls as well as normal Builder output.
  auto validated = registry.Create(call->op_->name_, call->args_, call->kwargs_, call->span_);
  const auto& args = call->args_;
  const bool convert = ir::IsOp(call, "reg.convert");
  const bool identity_convert = convert && ir::As<ir::RegType>(args[0]->GetType())->GetDType() ==
                                               ir::As<ir::RegType>(validated->GetType())->GetDType();
  const bool packed_encode = convert &&
                             ir::As<ir::RegType>(args[0]->GetType())->GetDType() == DataType::BF16 &&
                             ir::As<ir::RegType>(validated->GetType())->GetDType().IsPackedFp4();
  // DSL and Builder elide identity conversions, but a typed deserialized Call
  // can still reach this emitter. Keep the logical lanes and physical bits
  // unchanged rather than treating a packed FP4 identity as a native decode.
  if (identity_convert && args.size() == 1) {
    BindVarToMlir(result, GetExprAsCode(args[0]));
    return true;
  }
  if (micro_reg_scope_) return TryEmitMicroRegCall(validated, result);
  auto operand_type = [this](const ir::ExprPtr& expr) {
    if (auto reg = ir::As<ir::RegType>(expr->GetType())) return GetRegTypeString(reg);
    return GetTypeString(ir::As<ir::ScalarType>(expr->GetType())->dtype_);
  };
  std::string masked_convert_input;
  if (convert && args.size() == 2) {
    auto source = ir::As<ir::RegType>(args[0]->GetType());
    auto target = ir::As<ir::RegType>(validated->GetType());
    const auto dtype = source->GetDType();
    const auto bits = dtype.GetBit();
    // Integer extension can lower to an unpack, and NOSAT truncation can
    // lower to a carrier bitcast. Neither path consumes a predicate.
    const bool integer_packing =
        dtype.IsInt() && target->GetDType().IsInt() &&
        (bits < target->GetDType().GetBit() ||
         (bits > target->GetDType().GetBit() && !ir::GetKwargOr<bool>(call->kwargs_, "saturate", false)));
    // Packed FP4 encoding takes a bf16x2 predicate natively. Clear the
    // original BF16 lanes before pairing so either half can be disabled.
    if (identity_convert || integer_packing || packed_encode) {
      const auto source_type = operand_type(args[0]);
      const auto mask_type = operand_type(args[1]);
      const auto carrier = "ui" + std::to_string(dtype.GetByte() * 8);
      const auto carrier_type = "!pto.vmi.vreg<" + std::to_string(source->GetShape()) + "x" + carrier + ">";
      auto input = GetExprAsCode(args[0]);
      // Select on integer carriers to preserve active lane bits, including
      // encoded floats and the sign of floating-point zero.
      if (source_type != carrier_type) {
        auto cast = NewNamedTemp("convert_carrier");
        Emit(cast + " = pto.vmi.vinterpret_cast " + input + " : " + source_type + " -> " + carrier_type);
        input = cast;
      }
      const auto zero = NewNamedTemp("convert_zero");
      const auto typed_zero = NewNamedTemp("convert_typed_zero");
      const auto zeros = NewNamedTemp("convert_zeros");
      const auto selected = NewNamedTemp("convert_selected");
      const auto scalar_type = "i" + std::to_string(dtype.GetByte() * 8);
      Emit(zero + " = arith.constant 0 : " + scalar_type);
      Emit(typed_zero + " = builtin.unrealized_conversion_cast " + zero + " : " + scalar_type + " to " +
           carrier);
      Emit(zeros + " = pto.vmi.vbrc " + typed_zero + " : " + carrier + " -> " + carrier_type);
      Emit(selected + " = pto.vmi.vsel " + GetExprAsCode(args[1]) + ", " + input + ", " + zeros + " : " +
           mask_type + ", " + carrier_type + ", " + carrier_type + " -> " + carrier_type);
      masked_convert_input = selected;
      if (source_type != carrier_type) {
        masked_convert_input = NewNamedTemp("convert_masked_input");
        Emit(masked_convert_input + " = pto.vmi.vinterpret_cast " + selected + " : " + carrier_type + " -> " +
             source_type);
      }
      if (identity_convert) {
        BindVarToMlir(result, masked_convert_input);
        return true;
      }
    }
  }
  auto emit_full_mask = [this](const ir::ExprPtr& vector, const std::string& name_hint) {
    auto lanes = ir::As<ir::RegType>(vector->GetType())->GetShape();
    auto type = GetRegTypeString(std::make_shared<ir::RegType>(lanes, DataType::BOOL, ir::RegKind::MaskReg));
    auto mask = NewNamedTemp(name_hint);
    Emit(mask + " = pto.vmi.pset \"PAT_ALL\" : " + type);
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
      auto origin = EmitArithOperand(tile->tile_view_->start_offset, "index");
      auto adjusted = NewNamedTemp("reg_indexed_base");
      Emit(adjusted + " = pto.addptr " + pointer + ", " + origin + " : <" + element + ", ub>, index -> <" +
           element + ", ub>");
      pointer = adjusted;
    }
    const size_t base_index = indexed_read ? 3 : 4;
    if (args.size() > base_index) {
      // A scalar base shift is independent of the index element width. Keep
      // the original index register and predicate unchanged for gather/scatter.
      auto offset = GetExprAsCode(args[base_index]);
      auto adjusted = NewNamedTemp("reg_indexed_offset_base");
      Emit(adjusted + " = pto.addptr " + pointer + ", " + offset + " : <" + element + ", ub>, index -> <" +
           element + ", ub>");
      pointer = adjusted;
    }
    // PTOAS >= 0.72 conservatively synchronizes unknown indexed footprints,
    // including aliased views and surrounding contiguous UB accesses.
    if (indexed_read) {
      auto name = NewNamedTemp(result->name_hint_);
      Emit(name + " = " + spec->emitter + " " + pointer + ", " + GetExprAsCode(args[1]) + ", " +
           GetExprAsCode(args[2]) + " {pmode = \"zero\"} : " + ptr_type + ", " + operand_type(args[1]) +
           ", " + operand_type(args[2]) + " -> " +
           GetRegTypeString(ir::As<ir::RegType>(validated->GetType())));
      BindVarToMlir(result, name);
    } else {
      // Scatter is intrinsically mask-governed: inactive addresses retain their
      // contents. Its PTOAS schema uses zero pmode, not vstore's merge attribute.
      Emit(spec->emitter + " " + GetExprAsCode(args[2]) + ", " + pointer + ", " + GetExprAsCode(args[1]) +
           ", " + GetExprAsCode(args[3]) + " : " + operand_type(args[2]) + ", " + ptr_type + ", " +
           operand_type(args[1]) + ", " + operand_type(args[3]));
      BindVarToMlir(result, GetExprAsCode(args[0]));
      auto ctx = GetCommCtxSSAFor(target.get());
      if (!ctx.empty()) RegisterCommCtxFor(result, ctx);
    }
    return true;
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
    auto offset = GetExprAsCode(args[1]);
    // Reg memory analysis includes a TileView origin in the proven interval.
    // Add that same element origin to the emitted VMI access; tile_buf_addr
    // points at the MemRef base and does not encode TileView.start_offset.
    if (tile->tile_view_ && tile->tile_view_->start_offset) {
      auto origin = EmitArithOperand(tile->tile_view_->start_offset, "index");
      auto adjusted = NewNamedTemp("reg_view_offset");
      Emit(adjusted + " = arith.addi " + offset + ", " + origin + " : index");
      offset = adjusted;
    }
    const auto stride = ir::GetKwargOr<int>(call->kwargs_, "block_stride", 0);
    std::string access = addr->second + "[" + offset + "]";
    if (stride) {
      auto scalar = NewNamedTemp("reg_block_stride");
      Emit(scalar + " = arith.constant " + std::to_string(stride) + " : i16");
      access += ", " + scalar;
    }
    if (store) {
      std::string line = spec->emitter + " " + GetExprAsCode(args[2]) + ", " + access;
      // VMI prints the offset type after the pointer. A block stride is an
      // implicit i16 and its predicate is explicit, even for an all-lane store.
      auto types = operand_type(args[2]) + ", " + ptr_type + ", index";
      if (args.size() == 4 || stride) {
        auto [mask, mask_type] = args.size() == 4 ? std::pair{GetExprAsCode(args[3]), operand_type(args[3])}
                                                  : emit_full_mask(args[2], "store_all");
        line += ", " + mask;
        if (!stride) line += " {pmode = \"merge\"}";
        types += ", " + mask_type;
      }
      Emit(line + " : " + types);
      // VMI stores have no SSA result. The IR's updated Tile version denotes
      // the same mutable handle, so bind it to the destination's existing SSA.
      BindVarToMlir(result, GetExprAsCode(args[0]));
      auto ctx = GetCommCtxSSAFor(target.get());
      if (!ctx.empty()) RegisterCommCtxFor(result, ctx);
      return true;
    }
    auto name = NewNamedTemp(result->name_hint_);
    Emit(name + " = " + spec->emitter + " " + access + " : " + ptr_type + ", index -> " +
         GetRegTypeString(ir::As<ir::RegType>(validated->GetType())));
    BindVarToMlir(result, name);
    return true;
  }
  if (ir::IsOp(call, "reg.convert") && ir::As<ir::RegType>(args[0]->GetType())->GetDType().IsPackedFp4() &&
      ir::As<ir::RegType>(validated->GetType())->GetDType() == DataType::BF16) {
    // VMI vcvt preserves its element count. The native conversion row takes
    // packed FP4 carriers to bf16x2; reinterpret the pair to ordinary BF16 lanes.
    auto src = ir::As<ir::RegType>(args[0]->GetType());
    auto pair_type = "!pto.vmi.vreg<" + std::to_string(src->GetShape()) + "x!pto.bf16x2>";
    auto pair = NewNamedTemp("reg_fp4_pair");
    auto name = NewNamedTemp(result->name_hint_);
    const bool masked = args.size() == 2;
    const auto pred = masked ? ", " + GetExprAsCode(args[1]) : "";
    const auto pred_type = masked ? ", " + operand_type(args[1]) : "";
    Emit(pair + " = pto.vmi.vcvt " + GetExprAsCode(args[0]) + pred + " : " + operand_type(args[0]) +
         pred_type + " -> " + pair_type);
    Emit(name + " = pto.vmi.vinterpret_cast " + pair + " : " + pair_type + " -> " +
         GetRegTypeString(ir::As<ir::RegType>(validated->GetType())));
    BindVarToMlir(result, name);
    return true;
  }
  // PTOAS VMULL uniquely spells the signed form as signless i32 (and rejects
  // si32). Bitwise reinterpretation bridges that ABI without changing PyPTO's
  // signed register type or numerically converting either product half.
  const bool signed_mull =
      ir::IsOp(call, "reg.mull") && ir::As<ir::RegType>(args[0]->GetType())->GetDType() == DataType::INT32;
  auto mull_type = [](const ir::RegTypePtr& type) {
    return "!pto.vmi.vreg<" + std::to_string(type->GetShape()) + "xi32>";
  };
  const bool unmasked_interleave =
      (ir::IsOp(call, "reg.intlv") || ir::IsOp(call, "reg.dintlv")) && args.size() == 2;
  std::string operands, types, attrs;
  if (packed_encode) {
    auto input = masked_convert_input.empty() ? GetExprAsCode(args[0]) : masked_convert_input;
    auto target = ir::As<ir::RegType>(validated->GetType());
    types = "!pto.vmi.vreg<" + std::to_string(target->GetShape()) + "x!pto.bf16x2>";
    operands = NewNamedTemp("convert_bf16_pair");
    Emit(operands + " = pto.vmi.vinterpret_cast " + input + " : " + operand_type(args[0]) + " -> " + types);
  }
  const size_t operand_count = !masked_convert_input.empty() ? 1 : args.size();
  for (size_t i = packed_encode ? operand_count : 0; i < operand_count; ++i) {
    const auto& arg = args[i];
    if (!operands.empty()) {
      operands += ", ";
      types += ", ";
    }
    auto value = masked_convert_input.empty() ? GetExprAsCode(arg) : masked_convert_input;
    auto type = operand_type(arg);
    if (signed_mull) {
      if (auto reg = ir::As<ir::RegType>(arg->GetType()); reg && reg->GetRegKind() == ir::RegKind::VecReg) {
        auto typed = NewNamedTemp("mull_signed_input");
        auto signless = mull_type(reg);
        Emit(typed + " = pto.vmi.vinterpret_cast " + value + " : " + type + " -> " + signless);
        value = typed;
        type = signless;
      }
    }
    if (ir::IsOp(call, "reg.broadcast") || ir::IsOp(call, "reg.adds") || ir::IsOp(call, "reg.muls") ||
        ir::IsOp(call, "reg.maximums") || ir::IsOp(call, "reg.minimums") || ir::IsOp(call, "reg.compares")) {
      auto scalar = ir::As<ir::ScalarType>(arg->GetType());
      if (scalar && scalar->dtype_.IsSignedInt()) {
        const auto signed_type = RegisterElement(scalar->dtype_);
        auto typed = NewNamedTemp("broadcast_scalar");
        Emit(typed + " = builtin.unrealized_conversion_cast " + value + " : " + type + " to " + signed_type);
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
    attrs = " {num_groups = " +
            std::to_string(ir::GetRequiredKwarg<int>(call->kwargs_, "num_groups", "reg.create_group_mask")) +
            ", group_size = " +
            std::to_string(ir::GetRequiredKwarg<int>(call->kwargs_, "group_size", "reg.create_group_mask")) +
            "}";
  }
  if (ir::IsOp(call, "reg.index_gen")) {
    attrs = " {order = \"ASC\"}";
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
  for (const auto& kwarg : call->kwargs_) {
    if (kwarg.first == "pmode") attrs = " {pmode = \"zero\"}";
  }
  if (auto tuple = ir::As<ir::TupleType>(validated->GetType())) {
    std::vector<std::string> names;
    std::string results, result_types;
    for (size_t i = 0; i < tuple->types_.size(); ++i) {
      auto type = ir::As<ir::RegType>(tuple->types_[i]);
      INTERNAL_CHECK_SPAN(type, call->span_) << "Internal error: RegOp tuple must contain registers";
      auto name = NewNamedTemp(result->name_hint_ + "_" + std::to_string(i));
      if (i) {
        results += ", ";
        result_types += ", ";
      }
      results += name;
      result_types += signed_mull ? mull_type(type) : GetRegTypeString(type);
      names.push_back(name);
    }
    Emit(results + " = " + spec->emitter + " " + operands + attrs + " : " + types + " -> " + result_types);
    if (signed_mull) {
      for (size_t i = 0; i < names.size(); ++i) {
        auto type = ir::As<ir::RegType>(tuple->types_[i]);
        auto typed = NewNamedTemp("mull_signed_result");
        Emit(typed + " = pto.vmi.vinterpret_cast " + names[i] + " : " + mull_type(type) + " -> " +
             GetRegTypeString(type));
        names[i] = typed;
      }
    }
    // Masked reg.intlv/reg.dintlv keep their predicate: PTOAS >= 0.74 owns
    // inactive-lane zeroing for both outputs without converting active BF16
    // payloads. Bind native results directly, without PyPTO vsel/bitcast
    // compensation. The independent small-VL placement issue is PTOAS #1659.
    reg_tuple_values_[result.get()] = std::move(names);
    return true;
  }
  auto name = NewNamedTemp(result->name_hint_);
  auto type = GetRegTypeString(ir::As<ir::RegType>(validated->GetType()));
  if (ir::IsOp(call, "reg.axpy") || ir::IsOp(call, "reg.lrelu")) {
    // These scalar-float VMI schemas provide only MLIR's generic assembly form.
    Emit(name + " = \"" + spec->emitter + "\"(" + operands + ")" + attrs + " : (" + types + ") -> " + type);
  } else {
    Emit(name + " = " + spec->emitter + " " + operands + attrs + " : " +
         (types.empty() ? type : types + " -> " + type));
  }
  BindVarToMlir(result, name);
  return true;
}
}  // namespace pypto::codegen
