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
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_reg_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/hardware_loop_analysis.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/transforms/utils/vf_helpers.h"
#include "pypto/ir/type.h"
#include "src/codegen/pto/buffer_emitter.h"
#include "src/codegen/pto/cross_core_emitter.h"
#include "src/codegen/pto/pto_function_state.h"
#include "src/codegen/pto/pto_scalar_floor_div_mod_plan.h"
#include "src/codegen/pto/reg_emitter.h"
#include "src/codegen/pto/tile_storage_emitter.h"
#include "src/codegen/pto/vf_emitter.h"

namespace pypto::codegen {
namespace {
using namespace ir;  // NOLINT(build/namespaces)

class VFOperands : public var_collectors::VarDefUseCollector, public RegTileAliases {
 public:
  std::vector<CallPtr> memory;
  std::map<const Var*, VarPtr> references;
  bool has_loop = false;
  bool has_branch = false;
  bool squeeze = false;
  bool block_broadcast = false;
  // A register-only range may belong to a squeeze stream later in the scope.
  ForStmtPtr needs_squeeze;

 private:
  bool in_hardware_loop_ = false;

 protected:
  void VisitStmt_(const ForStmtPtr& loop) override {
    has_loop = true;
    const bool required = loop->hardware_loop_policy_ == HardwareLoopPolicy::Require;
    const auto stop = As<ScalarType>(loop->stop_->GetType());
    const auto iv = As<ScalarType>(loop->loop_var_->GetType());
    CHECK_SPAN(HasCanonicalHardwareLoopBounds(loop) && stop &&
                   (stop->dtype_.IsInt() || stop->dtype_ == DataType::INDEX) && iv &&
                   iv->dtype_ == DataType::INDEX && loop->kind_ == ForKind::Sequential &&
                   loop->attrs_.empty(),
               loop->span_)
        << "VF loops require a sequential integer range with start=0, step=1 and an INDEX induction variable";

    // Keep a signed remainder in its own SCF iter_arg. Using the induction
    // variable's index type would lose the signed comparison on short tails.
    bool signed_state = false;
    for (size_t i = 0; i < loop->iter_args_.size(); ++i) {
      const auto& arg = loop->iter_args_[i];
      if (As<RegType>(arg->GetType())) continue;
      CHECK_SPAN(!required && !in_hardware_loop_, loop->span_)
          << "VF hardware loops support register or mask loop-carried values only";
      const auto scalar = As<ScalarType>(arg->GetType());
      CHECK_SPAN(scalar && (scalar->dtype_ == DataType::INT32 || scalar->dtype_ == DataType::INT64),
                 loop->span_)
          << "VF range carries must be signed INT32/INT64 scalars, vector registers or masks";
      // Direct bundle generation can bypass the general type checker. SCF
      // cannot yield an index expression into an i32 or i64 carry.
      const auto same_dtype = [&](const ExprPtr& value) {
        auto type = As<ScalarType>(value->GetType());
        return type && type->dtype_ == scalar->dtype_;
      };
      CHECK_SPAN(i < loop->body_->yield_values_.size() && i < loop->return_vars_.size() &&
                     same_dtype(arg->initValue_) && same_dtype(loop->body_->yield_values_[i]) &&
                     same_dtype(loop->return_vars_[i]),
                 loop->span_)
          << "VF range initializer, yield and result must match the signed carry dtype";
      signed_state = true;
    }
    if (!required && !signed_state && !needs_squeeze) needs_squeeze = loop;
    const bool previous = in_hardware_loop_;
    in_hardware_loop_ |= required;
    var_collectors::VarDefUseCollector::VisitStmt_(loop);
    in_hardware_loop_ = previous;
  }
  void VisitStmt_(const IfStmtPtr& branch) override {
    CHECK_SPAN(!in_hardware_loop_, branch->span_)
        << "Runtime branches inside pl.hardware_loop are unsupported; use a scalar-carrying pl.range";
    const auto condition = As<ScalarType>(branch->condition_->GetType());
    CHECK_SPAN(condition && condition->dtype_ == DataType::BOOL, branch->span_)
        << "VF branch condition must be a BOOL scalar";
    // Both arms may access existing captures, but selecting a different
    // storage alias at a join would require a different helper ABI.
    for (const auto& result : branch->return_vars_) {
      const auto& type = result->GetType();
      CHECK_SPAN(As<ScalarType>(type) || IsVecRegType(type) || IsMaskRegType(type) || As<TileType>(type),
                 result->span_)
          << "VF branch results must be scalars, vector registers, masks or aliases of a captured Tile";
      // Caller alias binding needs results even when the VF has no later use.
      references.emplace(result.get(), result);
    }
    RecordTileBranch(branch);
    has_branch = true;
    var_collectors::VarDefUseCollector::VisitStmt_(branch);
  }
  void VisitExpr_(const VarPtr& var) override {
    references.emplace(var.get(), var);
    var_collectors::VarDefUseCollector::VisitExpr_(var);
  }
  void VisitExpr_(const IterArgPtr& var) override {
    references.emplace(var.get(), var);
    var_collectors::VarDefUseCollector::VisitExpr_(var);
  }
  void VisitStmt_(const AssignStmtPtr& stmt) override {
    if (auto call = As<Call>(stmt->value_); call && As<TileType>(call->GetType())) {
      if (auto index = RegStoreTargetIndex(call)) {
        aliases.emplace(stmt->var_.get(), AsVarLike(call->args_[*index]));
      }
    }
    references.emplace(stmt->var_.get(), stmt->var_);
    var_collectors::VarDefUseCollector::VisitStmt_(stmt);
  }
  void VisitExpr_(const CallPtr& call) override {
    squeeze |= IsOp(call, "reg.squeeze_store_init");
    block_broadcast |= IsBlockBroadcastLoad(call);
    if (IsRegMemoryAccess(call)) {
      memory.push_back(call);
      // VMI adds the view origin when materializing an address. Its scalar
      // dependencies live in the Tile type, so ordinary operand traversal
      // would otherwise omit them from the helper's scalar captures.
      const auto tile = As<TileType>(GetRegMemoryEffect(call).target->GetType());
      if (tile) {
        if (const auto& view = tile->tile_view_; view.has_value() && view->start_offset) {
          VisitExpr(view->start_offset);
        }
      }
    }
    IRVisitor::VisitExpr_(call);
  }
};

}  // namespace

VFEmitter::VFEmitter(PTOCodegen& cg) : cg_(cg) {}

void VFEmitter::ConfigureBundle(bool bundle_output, bool separate_vf) {
  bundle_output_ = bundle_output;
  separate_vf_ = separate_vf;
}

void VFEmitter::ResetForProgram(const ir::ProgramPtr& program) {
  vf_helpers_.clear();
  c2v_release_symbols_.clear();
  vf_program_ = program;
  bound_vf_regions_.clear();
  entry_helpers_.clear();
  entry_helper_uses_.clear();
}

void VFEmitter::RegisterEntry(const std::string& name) {
  // Keep entries with no helper dependencies in the ownership map.
  entry_helpers_.try_emplace(name);
}

void VFEmitter::RecordEntryHelperUse(const std::string& symbol) {
  INTERNAL_CHECK(cg_.fs_->core.current_function) << "Internal error: helper use requires a current entry";
  const auto& function = cg_.fs_->core.current_function;
  const auto entry = entry_helpers_.find(function->name_);
  INTERNAL_CHECK_SPAN(entry != entry_helpers_.end(), function->span_)
      << "Internal error: helper use requires an emitted InCore entry: " << function->name_;
  if (entry_helper_uses_.emplace(function->name_, symbol).second) {
    entry->second.push_back(symbol);
  }
}

size_t VFEmitter::AddHelper(VFHelper helper) {
  const auto index = NextHelperIndex();
  vf_helpers_.push_back(std::move(helper));
  return index;
}

bool VFEmitter::TryEmitCall(const ir::CallPtr& call, const ir::VarPtr& result) {
  auto function = ir::ResolveVFCall(call, vf_program_);
  if (!function) return false;
  std::vector<std::pair<ir::VarPtr, ir::ExprPtr>> borrowed_args;
  auto scope = ir::BindVFRegion(function, call, &borrowed_args);
  bound_vf_regions_.push_back(scope);
  for (const auto& [borrowed, actual] : borrowed_args) {
    cg_.BindVarToMlir(borrowed, cg_.GetExprAsCode(actual));
    if (auto var = ir::AsVarLike(actual)) cg_.tile_storage_emitter_->RecordTileAlias(borrowed.get(), var);
  }
  // Logical capture discovery belongs to OutlineRegScopes. The existing VMI
  // emitter now sees declaration arguments bound to the final caller storage.
  cg_.VisitStmt_(scope);
  // Unused Tile captures may have no owner in the retained region. Erase their
  // raw-pointer keys before borrowed_args dies and an allocator can reuse them.
  for (const auto& [borrowed, actual] : borrowed_args) {
    cg_.tile_storage_emitter_->EraseTileAlias(borrowed.get());
    cg_.fs_->core.var_to_mlir.erase(borrowed.get());
  }
  auto aliases = ir::VFReturnedArguments(function, call);
  if (result && aliases.size() == 1) {
    cg_.BindVarToMlir(result, cg_.GetExprAsCode(aliases[0]));
    if (auto source = ir::AsVarLike(aliases[0])) {
      cg_.tile_storage_emitter_->RecordTileAlias(result.get(), source);
    }
  } else if (result) {
    cg_.tile_storage_emitter_->RecordTupleResultAliases(result.get(), std::move(aliases));
  }
  return true;
}

void VFEmitter::EmitHelperCall(const ir::RegScopeStmtPtr& scope) {
  CHECK_SPAN(cg_.backend_->GetExtension<backend::AscendRegSpec>() != nullptr &&
                 cg_.fs_->core.current_function->func_type_ == ir::FunctionType::AIV,
             scope->span_)
      << "VF execution requires an A5 AIV function";
  CHECK_SPAN(supported_vf_entries_, scope->span_)
      << "VF execution does not support grouped/peer functions other than one AIC/AIV pair";
  CHECK_SPAN(cg_.emit_tile_addr_ && !cg_.buffer_emitter_->IsActive(), scope->span_)
      << "VF execution requires Tile storage with physical addresses";
  VFOperands operands;
  operands.VisitStmt(scope->body_);
  if (operands.needs_squeeze) {
    CHECK_SPAN(operands.squeeze, operands.needs_squeeze->span_)
        << "VF pl.range requires a signed scalar carry or a squeeze-store stream; use pl.hardware_loop "
           "for register-only loops";
  }
  CHECK_SPAN(!operands.has_branch || !operands.squeeze, scope->span_)
      << "Runtime branches are unsupported in squeeze-store scopes";

  // Collapse SSA store versions to their existing caller view. Memoization
  // bounds chained stores to O(N log N); identity, never names, identifies views.
  std::map<const ir::Var*, ir::VarPtr> roots;
  const auto& tile_aliases = cg_.tile_storage_emitter_->TileAliases();
  auto resolve = [&](ir::VarPtr var) {
    std::vector<ir::VarPtr> path;
    std::set<const ir::Var*> seen;
    while (operands.aliases.count(var.get()) || tile_aliases.count(var.get())) {
      if (auto it = roots.find(var.get()); it != roots.end()) {
        var = it->second;
        break;
      }
      CHECK_SPAN(seen.insert(var.get()).second, scope->span_) << "Cyclic register Tile alias";
      path.push_back(var);
      var = operands.aliases.count(var.get()) ? operands.aliases.at(var.get()) : tile_aliases.at(var.get());
    }
    for (const auto& item : path) roots[item.get()] = var;
    return var;
  };

  for (const auto& [then_value, else_value] : operands.branch_sources) {
    CHECK_SPAN(resolve(then_value) == resolve(else_value), scope->span_)
        << "Register Tile branch results require a shared external view";
  }

  PTOCodegen helper(cg_.backend_);
  helper.emit_source_loc_ = cg_.emit_source_loc_;
  helper.reg_emitter_->EnterHelperScope(operands.block_broadcast);
  helper.fs_->core.current_function = cg_.fs_->core.current_function;
  helper.fs_->core.truncating_floor_div_mod = PrepareScalarFloorDivMod(scope->body_);
  helper.fs_->core.constants_indent = "    ";
  helper.indent_level_ = 2;
  VFHelper artifact;
  artifact.symbol =
      "__pypto_vf_" + cg_.fs_->core.current_function->name_ + "_" + std::to_string(NextHelperIndex());
  artifact.adapter_symbol = artifact.symbol + "_tile_adapter";
  std::vector<std::string> arguments;
  std::map<const ir::Var*, size_t> captures;
  constexpr int64_t kBlockBytes = 32;
  struct Capture {
    ir::TileTypePtr tile;
    DataType base_dtype;
    // Empty for the planner's common base, otherwise the defining TPOP descriptor.
    std::string received;
    int64_t offset;
    uint64_t planned_bytes = 0;
    bool aligned_fifo = false;
  };
  std::vector<Capture> memory;
  std::map<int, std::pair<int64_t, int64_t>> reservations;
  std::map<std::string, size_t> base_operands;
  // Memory captures precede scalar captures, both in deterministic first-use
  // order. Keep Tile operands at the call site so PTOAS can relate the helper's
  // effects to surrounding transfers and aliases. Only the adapter extracts UB
  // pointers, after sync analysis has modeled its annotated Tile call.
  for (const auto& call : operands.memory) {
    auto target = ir::AsVarLike(ir::GetRegMemoryEffect(call).target);
    CHECK_SPAN(target, call->span_) << "VF memory capture requires an external Tile variable";
    auto root = resolve(target);
    auto tile = ir::As<ir::TileType>(root->GetType());
    INTERNAL_CHECK_SPAN(tile, call->span_) << "VF memory capture must have Tile type";
    // Incoming Tile pointers have independent runtime addresses. Their MemRef
    // offsets (including those of derived views) are not planned UB addresses.
    CHECK_SPAN(!cg_.IsParameterBackedTile(tile), call->span_)
        << "VF shared-base captures do not support parameter-backed Tiles or their views";
    CHECK_SPAN(!operands.var_defs.count(root.get()), call->span_)
        << "VF Tile storage must be defined outside RegScope";
    const auto handle = cg_.GetExprAsCode(root);
    const auto* fifo = cg_.cross_core_emitter_->FindC2VView(handle);
    const bool borrowed = fifo != nullptr;
    const auto allocation = tile->memref_.value_or(nullptr);
    CHECK_SPAN(borrowed || allocation, call->span_)
        << "VF capture requires planned local UB or a contiguous view of a known AIV C2V receive";
    auto effect = ir::GetRegMemoryEffect(call);
    CHECK_SPAN((borrowed || effect.root) &&
                   (effect.begin || operands.has_loop || IsOp(call, "reg.gather") ||
                    IsOp(call, "reg.scatter") || IsOp(call, "reg.squeeze_store_step") ||
                    IsOp(call, "reg.squeeze_store_flush") || IsOp(call, "reg.squeeze_store_status")),
               call->span_)
        << "Cannot prove register offset bounds or static VF capture address";
    const auto* pipe = fifo ? cg_.cross_core_emitter_->FindC2VBuffer(fifo->pipe) : nullptr;
    const auto received_type = fifo ? cg_.tile_storage_emitter_->FindSSATileType(fifo->received) : nullptr;
    if (borrowed) {
      const auto& view = *fifo;
      CHECK_SPAN(pipe, call->span_)
          << "VF C2V capture requires an initialized pipe with a reserved local Vec buffer covering its ring";
      const auto storage_bytes = ir::cross_core_pipe::TryGetTileSlotSizeBytes(received_type);
      const auto access = ir::As<ir::TileType>(target->GetType());
      const auto view_bytes = ir::cross_core_pipe::TryGetTileSlotSizeBytes(access);
      const auto element_bytes = static_cast<int64_t>(access->dtype_.GetByte());
      const auto& tile_view = access->tile_view_;
      const auto start = tile_view.has_value() ? tile_view->start_offset : nullptr;
      const auto start_const = ir::As<ir::ConstInt>(start);
      // The pointer is runtime, but its maximum physical window is fixed by
      // this receive. Include any additional element origin used by VMI.
      CHECK_SPAN(storage_bytes && *storage_bytes <= pipe->slot_size && view_bytes && element_bytes > 0 &&
                     *storage_bytes >= view.byte_offset && *view_bytes <= *storage_bytes - view.byte_offset &&
                     (!start || (start_const && start_const->value_ >= 0 &&
                                 start_const->value_ <=
                                     (*storage_bytes - view.byte_offset - *view_bytes) / element_bytes)),
                 call->span_)
          << "VF C2V view must fit within the received tile";
      const bool fp8_strided =
          access->dtype_ == DataType::FP8E4M3FN && IsOp(call, "reg.load") && call->HasKwarg("block_stride");
      if (fp8_strided || IsBlockBroadcastLoad(call)) {
        // The FIFO slice displacement is recorded on the emitted handle,
        // outside the TileView and MemRef seen by register type deduction.
        // Check the first address and every subsequent slot in the ring.
        const auto offset = ir::As<ir::ConstInt>(call->args_[1]);
        const auto origin = pipe->reservation.first % 32 + view.byte_offset % 32 +
                            (start_const ? (start_const->value_ % 32) * element_bytes : 0);
        CHECK_SPAN(
            offset && (origin + (offset->value_ % 32) * element_bytes) % 32 == 0 && pipe->slot_size % 32 == 0,
            call->span_)
            << "Block reg.load requires a 32-byte aligned C2V address in every slot";
      }
    }
    auto [it, inserted] = captures.emplace(root.get(), arguments.size());
    if (inserted) {
      Capture capture{tile, tile->dtype_, {}, 0};
      if (borrowed) {
        const auto& view = *fifo;
        reservations.emplace(view.pipe, pipe->reservation);
        // TPOP selects base + (index % slot_count) * slot_size on each AIV.
        // Prove the canonical receive address before applying any slice offset.
        capture.aligned_fifo =
            pipe->reservation.first % kBlockBytes == 0 && pipe->slot_size % kBlockBytes == 0;
        capture.received = view.received;
        cg_.cross_core_emitter_->MarkVFReceivedTile(view.received);
        capture.offset = view.byte_offset;
        capture.base_dtype = received_type->dtype_;
        arguments.push_back(view.received);
        artifact.caller_parameter_types.push_back(cg_.GetSSATileBufType(view.received));
      } else {
        const auto origin = ir::As<ir::ConstInt>(allocation->byte_offset_);
        CHECK_SPAN(origin && origin->value_ >= 0, call->span_)
            << "Cannot prove register offset bounds or static VF capture address";
        capture.offset = origin->value_;
        capture.planned_bytes = allocation->size_;
        arguments.push_back(handle);
        artifact.caller_parameter_types.push_back(cg_.GetExprTypeAnnotation(root));
      }
      const size_t index = memory.size();
      auto [base, fresh] = base_operands.emplace(capture.received, index);
      if (!fresh && !borrowed && capture.offset < memory[base->second].offset) base->second = index;
      memory.push_back(std::move(capture));
      artifact.parameter_effects.emplace_back("read");
    }
    // A masked or partial store must not be treated as overwriting the whole
    // Tile. Readwrite preserves dependencies on the untouched contents without
    // claiming that masked-off lanes physically read memory. Store-version
    // aliases share this capture and accumulate its conservative effect.
    if (effect.access == ir::ArgEffect::Write) {
      artifact.parameter_effects[it->second] = "readwrite";
    }
  }
  // AllocateMemoryAddr places local Tiles outside reserved FIFO storage. Check
  // the actual ranges as generate_bundle also accepts already-addressed IR.
  for (auto it = reservations.begin(); it != reservations.end(); ++it) {
    const auto [begin, end] = it->second;
    for (auto other = reservations.begin(); other != it; ++other) {
      CHECK_SPAN(other->second.second <= begin || end <= other->second.first, scope->span_)
          << "VF captures from different C2V pipes require disjoint reservations";
    }
    for (const auto& capture : memory) {
      if (!capture.received.empty()) continue;
      CHECK_SPAN(
          capture.offset >= end || (capture.offset <= begin &&
                                    capture.planned_bytes <= static_cast<uint64_t>(begin - capture.offset)),
          scope->span_)
          << "VF planned UB capture overlaps a reserved C2V buffer";
    }
  }

  auto element_type = [&](DataType dtype) {
    return dtype.IsSignedInt() ? "si" + std::to_string(dtype.GetBit()) : cg_.GetTypeString(dtype);
  };
  // Keep the Tile ABI typed and reinterpret E8M0 only inside the VF.
  auto capture_dtype = [](const Capture& capture) {
    const auto dtype = capture.tile->dtype_;
    return dtype == DataType::FP8E8M0 ? DataType::UINT8 : dtype;
  };
  auto derive_pointer = [&](std::string address, DataType from, const Capture& to, int64_t displacement,
                            size_t index) {
    const auto dtype = capture_dtype(to);
    const auto target = element_type(dtype);
    const auto bytes = static_cast<int64_t>(dtype.GetByte());
    CHECK_SPAN(bytes > 0 && displacement >= 0 && displacement % bytes == 0, scope->span_)
        << "VF capture displacement must align to its element size";
    if (target != element_type(from)) {
      auto cast = helper.NewNamedTemp("capture_typed" + std::to_string(index));
      helper.Emit(cast + " = pto.castptr " + address + " : !pto.ptr<" + element_type(from) +
                  ", ub> -> !pto.ptr<" + target + ", ub>");
      address = cast;
    }
    if (displacement != 0) {
      const auto offset = helper.GetOrEmitConstant(displacement / bytes, DataType::INDEX);
      auto adjusted = helper.NewNamedTemp("capture" + std::to_string(index));
      helper.Emit(adjusted + " = pto.addptr " + address + ", " + offset + " : <" + target +
                  ", ub>, index -> <" + target + ", ub>");
      address = adjusted;
    }
    return address;
  };
  // All planned Tiles share one local UB parameter. Normally it is aligned.
  // Explicitly addressed IR may start earlier, e.g. a load at byte 4 and a
  // masked store at byte 288. Only the latter can establish a 32-byte proof.
  const Capture* aligned_local = nullptr;
  for (const auto& capture : memory) {
    if (capture.received.empty() && capture.offset % kBlockBytes == 0 &&
        (!aligned_local || capture.offset < aligned_local->offset)) {
      aligned_local = &capture;
    }
  }
  auto assume_aligned = [&](const std::string& pointer, DataType dtype) {
    const auto aligned = helper.NewNamedTemp("aligned_capture");
    helper.Emit(aligned + " = pto.assume_divisible " + pointer + ", " + std::to_string(kBlockBytes) +
                " : !pto.ptr<" + element_type(dtype) + ", ub>");
    return aligned;
  };
  struct BaseParameter {
    size_t index = 0;
    std::string address;
  };
  std::string aligned_address;
  std::map<std::string, BaseParameter> base_parameters;
  std::vector<std::string> addresses;
  for (size_t i = 0; i < memory.size(); ++i) {
    const auto& capture = memory[i];
    const size_t caller = base_operands.at(capture.received);
    const auto& base = memory[caller];
    auto [param, fresh] = base_parameters.try_emplace(capture.received);
    auto& parameter = param->second;
    if (fresh) {
      parameter.index = artifact.parameter_types.size();
      const auto argument = "arg" + std::to_string(parameter.index);
      parameter.address = "%" + argument;
      artifact.parameter_types.push_back("!pto.ptr<" + element_type(base.base_dtype) + ", ub>");
      artifact.parameter_indices.push_back(caller);
      helper.fs_->core.used_ssa_names.insert(argument);
      if (base.aligned_fifo) parameter.address = assume_aligned(parameter.address, base.base_dtype);
    }
    // A FIFO parameter is always the canonical receive handle, even when the
    // first use is a slice. The VMI emitter separately adds TileView.start_offset.
    const int64_t relative = capture.offset - (capture.received.empty() ? base.offset : 0);
    artifact.capture_base_indices.push_back(static_cast<int64_t>(parameter.index));
    artifact.capture_byte_offsets.push_back(relative);
    if (!capture.received.empty() || !aligned_local || capture.offset < aligned_local->offset) {
      addresses.push_back(derive_pointer(parameter.address, base.base_dtype, capture, relative, i));
      continue;
    }
    // Preserve the caller-relative manifest above. PTOAS propagates the
    // shared proof through casts and checks each final access offset.
    if (aligned_address.empty()) {
      const auto pointer = derive_pointer(parameter.address, base.base_dtype, *aligned_local,
                                          aligned_local->offset - base.offset, i);
      aligned_address = assume_aligned(pointer, capture_dtype(*aligned_local));
    }
    addresses.push_back(derive_pointer(aligned_address, capture_dtype(*aligned_local), capture,
                                       capture.offset - aligned_local->offset, i));
  }
  for (const auto& call : operands.memory) {
    const auto target = ir::AsVarLike(ir::GetRegMemoryEffect(call).target);
    const auto& address = addresses[captures.at(resolve(target).get())];
    helper.reg_emitter_->BindAddress(target.get(), address);
    helper.BindVarToMlir(target, address);
  }
  // A folded store can leave a borrowed Tile only in a branch yield.
  // Both arms were proven to resolve to the same captured view above.
  for (const auto& [then_value, else_value] : operands.branch_sources) {
    const auto capture = captures.find(resolve(then_value).get());
    if (capture == captures.end()) continue;
    const auto& address = addresses[capture->second];
    helper.BindVarToMlir(then_value, address);
    helper.BindVarToMlir(else_value, address);
  }
  for (const auto& result : operands.tile_branch_results) {
    const auto capture = captures.find(resolve(result).get());
    CHECK_SPAN(capture != captures.end(), result->span_)
        << "VF branch results of Tile type require a captured external view";
    helper.BindVarToMlir(result, addresses[capture->second]);
  }
  for (const auto* raw : operands.var_uses_ordered) {
    if (operands.var_defs.count(raw) || ir::As<ir::TileType>(raw->GetType())) continue;
    auto var = operands.references.at(raw);
    auto scalar = ir::As<ir::ScalarType>(var->GetType());
    CHECK_SPAN(scalar, var->span_) << "VF captures must be UB views or supported scalars";
    const auto dtype = scalar->dtype_;
    CHECK_SPAN(
        dtype.IsInt() || dtype == DataType::BOOL || dtype == DataType::FP32 || dtype == DataType::INDEX,
        var->span_)
        << "VF scalar capture supports bool, integers, f32 and index only";
    // Reserve manually spelled parameters before body emission, just as the
    // normal function emitter does. Local DSL names may also be argN/captureN.
    const auto argument_name = "arg" + std::to_string(artifact.parameter_types.size());
    helper.fs_->core.used_ssa_names.insert(argument_name);
    helper.BindVarToMlir(var, "%" + argument_name);
    artifact.parameter_indices.push_back(arguments.size());
    artifact.capture_base_indices.push_back(-1);
    artifact.capture_byte_offsets.push_back(0);
    arguments.push_back(cg_.GetExprAsCode(var));
    artifact.parameter_types.push_back(cg_.GetTypeString(dtype));
    artifact.caller_parameter_types.push_back(cg_.GetTypeString(dtype));
    artifact.parameter_effects.emplace_back("none");
  }

  helper.EmitStructural("pto.vecscope {");
  helper.IncreaseIndent();
  helper.VisitStmt(scope->body_);
  helper.DecreaseIndent();
  helper.EmitStructural("}");
  helper.Emit("return");
  std::string signature, types, values;
  for (size_t i = 0; i < artifact.parameter_types.size(); ++i) {
    if (i) signature += ", ";
    signature += "%arg" + std::to_string(i) + ": " + artifact.parameter_types[i];
  }
  for (size_t i = 0; i < arguments.size(); ++i) {
    if (i) {
      types += ", ";
      values += ", ";
    }
    types += artifact.caller_parameter_types[i];
    values += arguments[i];
  }
  // Runtime reads this header to select PTOAS flags during artifact replay.
  artifact.source = std::string("// pypto.reg_auto_sync: ") + (scope->AutoSync() ? "true\n" : "false\n") +
                    "module attributes {pto.target_arch = \"a5\", pto.backend = \"vpto\"} {\n"
                    "  func.func @" +
                    artifact.symbol + "(" + signature + ") attributes {pto.aiv} {\n" +
                    helper.fs_->core.constants_section.str() + helper.stream_.str() + "  }\n}\n";
  // The adapter's PIPE_V/effect contract lets PTOAS place dependencies here.
  // The A5 VF exits after its register instructions complete; this models the
  // caller boundary, not VF-internal UB hazards. Kernel-tail sync stays enabled.
  cg_.Emit("func.call @" + artifact.adapter_symbol + "(" + values + ") : (" + types + ") -> ()");
  for (const auto& [raw, source] : operands.aliases) {
    const auto root = resolve(source);
    const auto& result = operands.references.at(raw);
    cg_.BindVarToMlir(result, cg_.GetExprAsCode(root));
    const auto ctx = cg_.GetCommCtxSSAFor(root.get());
    if (!ctx.empty()) cg_.RegisterCommCtxFor(result, ctx);
  }
  RecordEntryHelperUse(artifact.symbol);
  AddHelper(std::move(artifact));
}

void VFEmitter::EmitC2VRelease(const ir::ExprPtr& tile) {
  if (!cg_.cross_core_emitter_->HasVFReceivedTiles()) return;
  const auto* view = cg_.cross_core_emitter_->FindC2VView(cg_.GetExprAsCode(tile));
  if (!view || !cg_.cross_core_emitter_->IsVFReceivedTile(view->received)) return;
  const auto& received = view->received;
  const auto type = cg_.GetSSATileBufType(received);
  auto [symbol, inserted] = c2v_release_symbols_.try_emplace(type);
  if (inserted) symbol->second = "__pypto_c2v_release_" + std::to_string(c2v_release_symbols_.size() - 1);
  // TFREE returns UB credit on PIPE_V, but its operandless PTO form does not
  // expose the clobber of the slot to InsertSync. This Tile effect lets PTOAS
  // order outstanding readers (including MTE3) before that credit is issued.
  cg_.Emit("func.call @" + symbol->second + "(" + received + ") : (" + type + ") -> ()");
}

void VFEmitter::EmitC2VReleaseDeclarations() {
  for (const auto& [type, symbol] : c2v_release_symbols_) {
    for (const auto& [gvar, func] : vf_program_->functions_) {
      CHECK_SPAN(func->name_ != symbol, func->span_) << "Reserved C2V release symbol: " << symbol;
    }
    cg_.stream_ << "  func.func private @" << symbol << "(%tile: " << type << ") attributes "
                << "{pto.ptodsl.subkernel_helper = \"simd\", pto.tileop.effects = [\"readwrite\"]} {\n"
                   "    return\n  }\n";
  }
}

void VFEmitter::EmitAdapters() {
  for (const auto& helper : vf_helpers_) {
    for (const auto& [gvar, func] : vf_program_->functions_) {
      CHECK_SPAN(func->name_ != helper.symbol && func->name_ != helper.adapter_symbol, func->span_)
          << "Reserved VF helper/adapter symbol: " << func->name_;
    }
    if (helper.kind != "scalar") EmitVFAdapter(helper);
  }
}

void VFEmitter::EmitVFAdapter(const VFHelper& helper) {
  const auto count = helper.parameter_types.size();
  const auto caller_count = helper.caller_parameter_types.size();
  INTERNAL_CHECK(helper.parameter_indices.size() == count &&
                 helper.parameter_effects.size() == caller_count &&
                 helper.capture_base_indices.size() == caller_count &&
                 helper.capture_byte_offsets.size() == caller_count)
      << "VF adapter signatures and effects must have matching arity";
  cg_.stream_ << "  func.func private @" << helper.symbol << "(";
  for (size_t i = 0; i < count; ++i) {
    if (i) cg_.stream_ << ", ";
    cg_.stream_ << helper.parameter_types[i];
  }
  cg_.stream_ << ")\n  func.func private @" << helper.adapter_symbol << "(";
  for (size_t i = 0; i < caller_count; ++i) {
    if (i) cg_.stream_ << ", ";
    cg_.stream_ << "%arg" << i << ": " << helper.caller_parameter_types[i];
  }
  cg_.stream_ << ") attributes {pto.ptodsl.subkernel_helper = \"simd\", pto.tileop.effects = [";
  for (size_t i = 0; i < caller_count; ++i) {
    if (i) cg_.stream_ << ", ";
    cg_.stream_ << '"' << helper.parameter_effects[i] << '"';
  }
  cg_.stream_ << "]} {\n";
  // Emit a real PTO adapter definition, not a postprocessed C++ declaration.
  // PTOAS analyzes the annotated call before lowering Tile.data() in EmitC.
  for (size_t i = 0; i < count; ++i) {
    const auto caller = helper.parameter_indices[i];
    INTERNAL_CHECK(caller < caller_count) << "Invalid VF adapter argument mapping";
    if (helper.caller_parameter_types[caller] != helper.parameter_types[i]) {
      if (helper.caller_parameter_types[caller].rfind("!pto.ptr<", 0) == 0) {
        // The EmitC caller's default GM space and the native SIMT ABI's
        // explicit GM space denote the same address, including its view origin.
        cg_.stream_ << "    %ptr" << caller << " = pto.castptr %arg" << caller << " : "
                    << helper.caller_parameter_types[caller] << " -> " << helper.parameter_types[i] << "\n";
        continue;
      }
      // Tile storage spells signed integers as signless iN. Extract that
      // storage pointer first, then bridge the explicitly signed VMI ABI.
      const auto& parameter_type = helper.parameter_types[i];
      auto storage_type = parameter_type;
      const bool signed_pointer = parameter_type.rfind("!pto.ptr<si", 0) == 0;
      if (signed_pointer) storage_type.erase(std::string("!pto.ptr<").size(), 1);
      cg_.stream_ << "    %" << (signed_pointer ? "storage" : "ptr") << caller << " = pto.tile_buf_addr %arg"
                  << caller << " : " << helper.caller_parameter_types[caller] << " -> " << storage_type
                  << "\n";
      if (signed_pointer) {
        cg_.stream_ << "    %ptr" << caller << " = pto.castptr %storage" << caller << " : " << storage_type
                    << " -> " << parameter_type << "\n";
      }
    }
  }
  cg_.stream_ << "    func.call @" << helper.symbol << "(";
  for (size_t i = 0; i < count; ++i) {
    if (i) cg_.stream_ << ", ";
    const auto caller = helper.parameter_indices[i];
    cg_.stream_ << (helper.caller_parameter_types[caller] == helper.parameter_types[i] ? "%arg" : "%ptr")
                << caller;
  }
  cg_.stream_ << ") : (";
  for (size_t i = 0; i < count; ++i) {
    if (i) cg_.stream_ << ", ";
    cg_.stream_ << helper.parameter_types[i];
  }
  cg_.stream_ << ") -> ()\n    return\n  }\n";
}

}  // namespace pypto::codegen
