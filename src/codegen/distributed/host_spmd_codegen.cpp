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
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/codegen/distributed/distributed_codegen.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/core/python_string.h"
#include "pypto/ir/arith/analyzer.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/utils/host_spmd.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/type.h"

namespace pypto::codegen {
namespace {

std::string WorkerList(const std::vector<int32_t>& workers) {
  std::string result = "[";
  for (auto worker : workers) {
    if (result.size() > 1) result += ", ";
    result += std::to_string(worker);
  }
  return result + "]";
}

// Logical ranks follow submission order, even for a non-contiguous worker list.
// Emit a constant tuple so repeated HOST calls reuse the same scalar sequence.
std::string RankTuple(size_t count) {
  std::string result = "(";
  for (size_t i = 0; i < count; ++i) {
    if (i != 0) result += ", ";
    result += std::to_string(i);
  }
  return result + (count == 1 ? ",)" : ")");
}

// Resolve *wrapper-local* SSA identities before rendering expressions in
// the caller. All rank reads in this wrapper denote the same integer.
class ScalarBindings : public ir::IRMutator {
 public:
  ScalarBindings(const ir::HostSpmdPlan& plan, const ir::FunctionPtr& wrapper, const ir::CallPtr& call)
      : plan_(plan),
        rank_(std::make_shared<ir::Var>("rank", std::make_shared<ir::ScalarType>(DataType::INDEX),
                                        call->span_)) {
    for (size_t i = 0; i < wrapper->params_.size(); ++i) {
      values_[wrapper->params_[i].get()] = call->args_[i];
    }
  }

  ir::ExprPtr Simplify(const ir::ExprPtr& value) {
    auto result = VisitExpr(value);
    const auto type = ir::As<ir::ScalarType>(result->GetType());
    return type && type->dtype_.IsInt() ? analyzer_.Simplify(result) : result;
  }

  ir::ExprPtr CalendarBucket() {
    const auto& dispatch = plan_.dispatch;
    if (!dispatch->HasAttr(ir::kAttrOuterCalendarHash)) return nullptr;
    auto bucket = dispatch->GetAttr<ir::ExprPtr>(ir::kAttrOuterCalendarHash, nullptr);
    CHECK_SPAN(ir::IsValidCalendarHashExpr(bucket), dispatch->span_)
        << "outer_calendar_hash requires an integer scalar expression on a HOST-to-CHIP dispatch";
    // One CallConfig covers every member. Resolve wrapper-local aliases before
    // checking for rank reads, including those hidden in non-affine expressions.
    bucket = Simplify(bucket);
    ir::var_collectors::VarDefUseCollector refs;
    refs.VisitExpr(bucket);
    CHECK_SPAN(!refs.var_uses.count(rank_.get()), dispatch->span_)
        << "pld.spmd requires a rank-independent outer_calendar_hash";
    return bucket;
  }

  bool IsRank(const ir::ExprPtr& value) const {
    if (value == rank_) return true;
    if (auto cast = ir::As<ir::Cast>(value); cast && cast->operand_ == rank_) {
      // The parser coerces INDEX to a declared CHIP integer parameter.
      auto type = ir::As<ir::ScalarType>(cast->GetType());
      return type && type->dtype_.IsInt() && type->dtype_.GetBit() >= 32;
    }
    return false;
  }

  // Prove affinity syntactically after simplification. Division, modulo,
  // narrowing casts and products of two varying terms need a general loop.
  bool Varies(const ir::ExprPtr& expr) const {
    if (expr == rank_) return true;
    if (auto bin = ir::As<ir::BinaryExpr>(expr)) {
      bool lhs = Varies(bin->left_);
      bool rhs = Varies(bin->right_);
      if (!lhs && !rhs) return false;
      if (ir::As<ir::Add>(expr) || ir::As<ir::Sub>(expr) || (ir::As<ir::Mul>(expr) && lhs != rhs)) {
        return true;
      }
    } else if (auto unary = ir::As<ir::UnaryExpr>(expr)) {
      if (!Varies(unary->operand_)) return false;
      if (ir::As<ir::Neg>(expr)) return true;
    } else {
      return false;
    }
    CHECK_SPAN(false, expr->span_)
        << "pld.spmd requires affine rank offsets. Reorder array bindings or use a HOST loop";
    return false;
  }

  std::pair<ir::ExprPtr, ir::ExprPtr> Offset(const ir::ExprPtr& value) {
    auto expr = Simplify(value);
    auto zero = std::make_shared<ir::ConstInt>(0, DataType::INDEX, value->span_);
    if (!Varies(expr)) return {expr, zero};
    // Only after the degree proof may we extract coefficients by substitution.
    auto at = [&](int r) {
      std::unordered_map<const ir::Var*, ir::ExprPtr> bindings = {
          {rank_.get(), std::make_shared<ir::ConstInt>(r, DataType::INDEX, value->span_)}};
      return analyzer_.Simplify(ir::transform_utils::Substitute(expr, bindings));
    };
    auto base = at(0);
    auto step = analyzer_.Simplify(std::make_shared<ir::Sub>(at(1), base, DataType::INDEX, value->span_));
    return {base, step};
  }

 protected:
  ir::ExprPtr VisitExpr_(const ir::VarPtr& var) override {
    if (auto it = values_.find(var.get()); it != values_.end()) {
      return it->second;
    }
    auto it = plan_.definitions.find(var.get());
    if (it == plan_.definitions.end()) return var;  // dynamic dimension
    auto value = VisitExpr(it->second);
    values_.emplace(var.get(), value);
    return value;
  }

  ir::ExprPtr VisitExpr_(const ir::CallPtr& call) override {
    if (ir::IsOp(call, "dist.rank_idx")) return rank_;
    CHECK_SPAN(ir::IsOp(call, "pld.system.num_workers") || ir::IsOp(call, "pld.system.world_size"),
               call->span_)
        << "Unsupported scalar in pld.spmd: " << call->op_->name_;
    return call;
  }

 private:
  const ir::HostSpmdPlan& plan_;
  ir::VarPtr rank_;
  std::unordered_map<const ir::Var*, ir::ExprPtr> values_;
  ir::arith::Analyzer analyzer_;
};

// One entry per source dimension retains the pre-drop coordinate system.
// Bounds and byte offsets use the invocation's strides, including any parent view.
std::string SlicePlan(DistributedCodegen& cg, ScalarBindings& scalars, const ir::CallPtr& slice) {
  auto tuple = [&](size_t i) {
    auto values = ir::As<ir::MakeTuple>(slice->args_.at(i));
    INTERNAL_CHECK_SPAN(values, slice->span_) << "Expected tensor.slice tuple operand";
    return values;
  };
  const bool has_valid_shape = slice->args_.size() > 3 && !tuple(3)->elements_.empty();
  CHECK_SPAN(!slice->GetKwarg<bool>("clamp", false) && !has_valid_shape, slice->span_)
      << "pld.spmd requires a full slice without clamping or padding";
  std::vector<ir::ExprPtr> shape, bases, steps, drops;
  for (const auto& dim : tuple(1)->elements_) {
    auto size = scalars.Simplify(dim);
    CHECK_SPAN(!scalars.Varies(size), dim->span_) << "pld.spmd requires rank-independent slice shapes";
    shape.push_back(size);
  }
  for (const auto& offset : tuple(2)->elements_) {
    auto [base, step] = scalars.Offset(offset);
    bases.push_back(base);
    steps.push_back(step);
  }
  if (slice->args_.size() > 4) drops = tuple(4)->elements_;
  return "(" + cg.FormatShapeTuple(shape) + ", " + cg.FormatShapeTuple(bases) + ", " +
         cg.FormatShapeTuple(steps) + ", " + cg.FormatShapeTuple(drops) + ")";
}

// A full leading rank selection uses the dense tensor's physical row pitch.
// The general affine plan also covers partial rows and reversed ranks.
bool IsRankRow(const ir::CallPtr& slice, ScalarBindings& scalars) {
  if (slice->args_.size() != 5) return false;
  auto drops = ir::As<ir::MakeTuple>(slice->args_[4]);
  if (!drops || drops->elements_.size() != 1) return false;
  auto axis = ir::As<ir::ConstInt>(drops->elements_[0]);
  if (!axis || axis->value_ != 0) return false;
  auto shape = ir::As<ir::MakeTuple>(slice->args_[1]);
  auto offsets = ir::As<ir::MakeTuple>(slice->args_[2]);
  auto type = ir::AsTensorTypeLike(slice->args_[0]->GetType());
  if (!shape || !offsets || !type || type->shape_.size() < 2 ||
      shape->elements_.size() != type->shape_.size() || offsets->elements_.size() != type->shape_.size()) {
    return false;
  }
  auto size = ir::As<ir::ConstInt>(shape->elements_[0]);
  if (!size || size->value_ != 1 || !scalars.IsRank(scalars.Simplify(offsets->elements_[0]))) return false;
  for (size_t i = 1; i < type->shape_.size(); ++i) {
    auto offset = ir::As<ir::ConstInt>(offsets->elements_[i]);
    if (!offset || offset->value_ != 0 || !ir::AreExprsEqual(shape->elements_[i], type->shape_[i])) {
      return false;
    }
  }
  return true;
}

struct TensorBinding {
  std::string expression;
  std::vector<std::string> views;
  bool sequence = false;
  bool rank_row = false;
};

TensorBinding ResolveTensor(DistributedCodegen& cg, const ir::HostSpmdPlan& plan, ScalarBindings& scalars,
                            ir::ExprPtr arg, const std::string& name, size_t count) {
  TensorBinding binding{"tensors[" + name + "]", {}, false};
  while (auto var = ir::AsVarLike(arg)) {
    auto it = plan.definitions.find(var.get());
    if (it == plan.definitions.end()) break;
    arg = it->second;
    auto call = ir::As<ir::Call>(arg);
    if (!call) continue;
    if (ir::IsOp(call, "tensor.slice")) {
      // Slice the complete HOST descriptor. Only the selected view crosses the CHIP boundary.
      binding.views.push_back(SlicePlan(cg, scalars, call));
      binding.rank_row = binding.views.size() == 1 && IsRankRow(call, scalars);
    } else {
      CHECK_SPAN(ir::IsOp(call, "tensor_array.get_element"), call->span_)
          << "Unsupported tensor operation inside pld.spmd";
      auto array = ir::As<ir::TensorArrayType>(call->args_[0]->GetType());
      INTERNAL_CHECK_SPAN(array, call->span_) << "Expected tensor array source";
      auto index = scalars.Simplify(call->args_[1]);
      if (scalars.IsRank(index)) {
        CHECK_SPAN(array->extent_ == static_cast<int64_t>(count), call->span_)
            << "pld.spmd array " << name << " has extent " << array->extent_ << ", expected " << count;
        binding.sequence = true;
      } else {
        CHECK_SPAN(!scalars.Varies(index), call->span_)
            << "pld.spmd tensor arrays require the logical rank directly or a shared index";
        binding.expression =
            "array_element(" + binding.expression + ", " + cg.GetExprAsCode(index) + ", " + name + ")";
      }
    }
    arg = call->args_[0];
  }
  std::reverse(binding.views.begin(), binding.views.end());
  return binding;
}
}  // namespace

void DistributedCodegen::EmitHostSpmd(const ir::CallPtr& call, const ir::FunctionPtr& wrapper,
                                      const ir::SubmitPtr& submit) {
  CHECK_SPAN(current_func_->level_ == ir::Level::HOST && current_func_->role_ == ir::Role::Orchestrator,
             call->span_)
      << "pld.spmd requires a HOST orchestrator";
  CHECK_SPAN(!call->HasAttr(ir::kAttrWorker) && !call->HasAttr(ir::kAttrCoreNum) &&
                 (!submit || (!submit->predicate_ && !submit->allow_early_resolve_ && !submit->sync_start_)),
             call->span_)
      << "pld.spmd supports group placement and explicit dependencies only";
  INTERNAL_CHECK_SPAN(wrapper->params_.size() == call->args_.size(), call->span_)
      << "Invalid HOST wrapper arity";
  const auto ids = call->GetAttr<std::vector<int32_t>>(ir::kAttrWorkers);
  ir::CheckHostWorkers(ids, call->span_);
  const auto plan = ir::InspectHostSpmd(wrapper, program_);
  ScalarBindings scalars(plan, wrapper, call);
  const auto args = NextTaskArgsVar();
  const auto workers = args + "_workers";
  const auto chip_name = QuotePythonString(plan.chip->name_);
  emitter_.EmitLine(workers + " = " + WorkerList(ids));
  emitter_.EmitLine(args + " = SpmdTaskArgs()");
  const auto outer_dirs = call->GetArgDirections();
  const auto inner_dirs = plan.dispatch->GetArgDirections();
  std::vector<std::string> scalar_lines, contexts;
  std::set<std::string> seen;
  std::string tokens;
  size_t tensor_index = 0;
  size_t ctx_index = 0;
  for (size_t i = 0; i < plan.dispatch->args_.size(); ++i) {
    auto arg = plan.dispatch->args_[i];
    if (ir::IsA<ir::CommCtxType>(arg->GetType())) {
      // MaterializeDistTensorCtx appends one slot per window in CHIP formal
      // order, even when multiple formals forward the same captured value.
      CHECK_SPAN(ctx_index < contexts.size(), arg->span_) << "Unpaired pld.spmd domain context";
      scalar_lines.push_back(args + ".add_domain_context(" + contexts[ctx_index++] + ")");
      continue;
    }
    if (ir::IsA<ir::ScalarType>(arg->GetType())) {
      auto value = scalars.Simplify(arg);
      if (scalars.IsRank(value)) {
        scalar_lines.push_back(args + ".add_scalar(" + RankTuple(ids.size()) + ")");
      } else {
        CHECK_SPAN(!scalars.Varies(value), arg->span_) << "Pass pld.rank_idx() directly as the rank scalar";
        scalar_lines.push_back(args + ".add_scalar(" + GetExprAsCode(value) + ")");
      }
      continue;
    }
    const auto source = plan.Source(arg);
    const auto actual = call->args_[source];
    const auto name = QuotePythonString(GetExprAsCode(actual));
    auto dir = plan.chip->param_directions_.at(i);
    std::string tag = ParamDirectionToTensorArgType(dir);
    if (dir == ir::ParamDirection::Out &&
        ((source < outer_dirs.size() && outer_dirs[source] == ir::ArgDirection::InOut) ||
         (i < inner_dirs.size() && inner_dirs[i] == ir::ArgDirection::InOut))) {
      tag = "TensorArgType.INOUT";
    }
    if (i < inner_dirs.size() && inner_dirs[i] == ir::ArgDirection::NoDep) tag = "TensorArgType.NO_DEP";
    const auto index = tensor_index++;
    if (auto dist = ir::As<ir::DistributedTensorType>(actual->GetType())) {
      std::string domain, slot, order;
      const auto external = external_windows_.find(ir::AsVarLike(actual).get());
      if (external != external_windows_.end()) {
        auto suffix = std::to_string(external->second);
        domain = "__domain_" + suffix;
        slot = "__slot_" + suffix;
        order = "tensors['.domain_tokens'][__ref_" + suffix + "]";
      } else {
        CHECK_SPAN(dist->window_buffer_, arg->span_) << "pld.spmd requires a live window";
        auto buffer = *dist->window_buffer_;
        domain = GetCommDomainHandleVar(buffer);
        slot = QuotePythonString(SanitizeName(buffer->name_hint_));
        order = "tensors[" + QuotePythonString(domain + "_ord") + "]";
      }
      contexts.push_back(domain);
      if (seen.insert(domain).second) tokens += "(" + domain + ", " + order + "),";
      // SPMD order can differ from domain order. MPI members have no local chip context.
      const auto worker = LocalImportName("_worker");
      const auto ranks = LocalImportName(domain + "_ranks");
      emitter_.EmitLine(args + ".add_tensor(" + LocalImportName("builtins") + ".tuple(" + domain +
                        ".member(" + ranks + "[" + worker + "]).buffers[" + slot +
                        "].tensor(shapes=" + FormatShapeTuple(dist->shape_) + ", dtype=DataType." +
                        DataTypeToSimplerEnum(dist->dtype_) + ") for " + worker + " in " + workers + "), " +
                        tag + ", name=" + name + ")");
      continue;
    }
    auto binding = ResolveTensor(*this, plan, scalars, arg, name, ids.size());
    const auto tensor = args + "_t" + std::to_string(index);
    const auto slots = host_tensor_indices_.find(plan.chip->name_);
    const bool host = slots != host_tensor_indices_.end() &&
                      std::find(slots->second.begin(), slots->second.end(), index) != slots->second.end();
    const std::string transfer = host ? ", transfer=TensorTransfer.NONE" : "";
    emitter_.EmitLine(tensor + " = " + binding.expression);
    if (host) {
      emitter_.EmitLine("require_host(" + tensor + ", " + chip_name + ", " + std::to_string(index) + ")");
    }
    std::string fields;
    if (!binding.views.empty()) {
      auto type = ir::AsTensorTypeLike(arg->GetType());
      INTERNAL_CHECK_SPAN(type, arg->span_) << "Expected a tensor argument";
      if (binding.rank_row && !binding.sequence) {
        const auto rows = std::to_string(ids.size());
        emitter_.EmitLine("if len(" + tensor + ".shapes) < 2 or " + tensor + ".shapes[0] < " + rows + ":");
        emitter_.EmitLine("    raise ValueError(" +
                          QuotePythonString("SPMD slice of " + name + " requires " + rows + " rows") + ")");
        fields = ", shape=" + tensor + ".shapes[1:], strides=" + tensor +
                 ".strides[1:], rank_stride_bytes=" + tensor + ".strides[0] * " +
                 std::to_string(type->dtype_.GetByte());
      } else {
        std::string views;
        for (const auto& view : binding.views) views += view + ",";
        // BOOL occupies one byte on the wire. Keep genuine sub-byte types subject
        // to view_fields' whole-byte storage check.
        const auto bits = type->dtype_ == DataType::BOOL ? 8 : type->dtype_.GetBit();
        fields = ", **view_fields(" + tensor + ", " + workers + ", " + name + ", " + std::to_string(bits) +
                 ", (" + views + "), " + (binding.sequence ? "True" : "False") + ")";
      }
    }
    emitter_.EmitLine(args + ".add_tensor(" + tensor + ", " + tag + ", name=" + name + transfer + fields +
                      ")");
  }
  if (!tokens.empty()) {
    RecordOrderingTokens(plan.chip->name_, seen.size());
    emitter_.EmitLine("add_order_tokens(" + args + ", " + workers + ", (" + tokens + "))");
  }
  for (const auto& line : scalar_lines) emitter_.EmitLine(line);
  if (submit) {
    for (const auto& dep : submit->deps_) {
      auto type = ir::As<ir::ScalarType>(dep->GetType());
      CHECK_SPAN(type && type->dtype_ == DataType::TASK_ID, dep->span_)
          << "pld.spmd dependencies must be individual TaskIds";
      emitter_.EmitLine(args + ".add_dep_wait(" + GetExprAsCode(dep) + ")");
    }
  }
  std::string options;
  if (call->HasAttr(ir::kAttrCcuBindingsByWorker)) {
    auto regs = call->GetAttr<std::vector<ir::VarPtr>>(ir::kAttrCcuBindingsByWorker);
    options = ", ccu_bindings=" + ccu_binding_tables_.at(regs);
  } else if (auto regs = call->GetAttr<std::vector<ir::VarPtr>>(ir::kAttrCcuBindings); !regs.empty()) {
    options = ", ccu_bindings=" + FormatCcuBindings(regs);
  }
  if (auto bucket = scalars.CalendarBucket(); bucket && !calendar_submit_var_.empty()) {
    options += ", outer_calendar_hash=" + GetExprAsCode(bucket);
  }
  emitter_.EmitLine("_keep.append(" + args + ")");
  const auto handle = args + "_handle";
  const auto submit_group =
      calendar_submit_var_.empty() ? "orch.submit_next_level_group(" : calendar_submit_var_ + "(orch, ";
  emitter_.EmitLine(handle + " = " + submit_group + "callables[" + chip_name + "], " + args +
                    ", config, workers=" + workers + options + ")");
  if (submit) tuple_element_task_handles_[{current_target_var_, 0}] = handle;
}

}  // namespace pypto::codegen
