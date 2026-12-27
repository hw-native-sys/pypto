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
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/codegen/code_emitter.h"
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
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/utils/host_spmd.h"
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

// In a group a scalar is either shared, base + step * logical rank, or a
// general per-rank value. Only tensor views need a proof of affinity.
struct ScalarInfo {
  ir::ExprPtr base;  // Null for general per-rank values.
  ir::ExprPtr step;  // Null for shared values and general per-rank values.

  [[nodiscard]] bool Shared() const { return base && !step; }
  [[nodiscard]] bool IsRank() const {
    auto b = ir::As<ir::ConstInt>(base);
    auto s = ir::As<ir::ConstInt>(step);
    return b && b->value_ == 0 && s && s->value_ == 1;
  }
};

ir::ExprPtr Index(int64_t value, const ir::ExprPtr& at) {
  return std::make_shared<ir::ConstInt>(value, DataType::INDEX, at->span_);
}

// Process wrapper definitions once in statement order. Shared computations
// retain their Python variable names. Coefficients refer to those names, so
// a dynamic stride is still an affine coefficient, even across SSA aliases.
class SpmdScalars {
 public:
  SpmdScalars(DistributedCodegen& cg, CodeEmitter& body, std::string prefix, size_t count)
      : cg_(cg), body_(body), prefix_(std::move(prefix)), count_(count) {}

  ScalarInfo Analyze(const ir::ExprPtr& expr) {
    // A cancelled rank term is shared only after the whole operand has
    // been resolved. Its original syntax can still mention rank locals.
    auto info = AnalyzeOperand(expr);
    if (auto step = ir::As<ir::ConstInt>(info.step); step && step->value_ == 0) {
      info.step.reset();
    }
    return info;
  }

  void Define(const ir::AssignStmtPtr& stmt, const std::string& read_view) {
    const auto& value = stmt->value_;
    auto info = Analyze(value);
    const auto name = cg_.GetVarName(stmt->var_);
    const auto call = ir::As<ir::Call>(value);
    std::string rhs;
    if (ir::IsOp(call, "dist.rank_idx")) {
      rhs = Rank();
    } else if (ir::IsOp(call, "tensor.read")) {
      const auto& indices = ir::As<ir::MakeTuple>(call->args_[1])->elements_;
      auto type = ir::As<ir::TensorType>(call->args_[0]->GetType());
      if (type && type->shape_.size() == 1 && indices.size() == 1 && Analyze(indices.front()).IsRank()) {
        // Take one snapshot for this read, including when several scalar slots use it.
        const auto seq = prefix_ + "_read" + std::to_string(sequences_.size());
        body_.EmitLine(seq + " = " + read_view + "[:" + std::to_string(count_) + "].tolist()");
        sequences_.emplace(stmt->var_.get(), seq);
        rhs = seq + "[" + Rank() + "]";
      } else {
        auto coordinates = indices;
        for (auto& index : coordinates) {
          if (auto offset = Analyze(index); offset.Shared()) {
            index = offset.base;
          }
        }
        rhs = read_view + "[" + cg_.FormatShapeTuple(coordinates) + "].item()";
      }
    } else {
      rhs = cg_.GetExprAsCode(info.Shared() ? info.base : value);
    }
    if (info.Shared()) {
      body_.EmitLine(name + " = " + rhs);
      if (!ir::IsA<ir::ConstInt>(info.base)) info.base = stmt->var_;
    } else {
      rank_lines_.push_back(name + " = " + rhs);
    }
    info_.emplace(stmt->var_.get(), std::move(info));
  }

  std::string Argument(const ir::ExprPtr& arg) {
    auto info = Analyze(arg);
    if (info.Shared()) return cg_.GetExprAsCode(info.base);
    if (info.IsRank()) return RankTuple(count_);
    if (ir::IsA<ir::ConstInt>(info.base) && ir::IsA<ir::ConstInt>(info.step)) {
      // Constant tuples are folded by Python once, including negative steps.
      const auto base = cg_.GetExprAsCode(info.base);
      const auto step = cg_.GetExprAsCode(info.step);
      std::string tuple = "(";
      for (size_t rank = 0; rank < count_; ++rank) {
        tuple += base + " + " + step + " * " + std::to_string(rank) + ",";
      }
      return tuple + ")";
    }
    if (auto var = ir::AsVarLike(arg)) {
      auto it = sequences_.find(var.get());
      if (it != sequences_.end()) return it->second;
    }
    auto seq = prefix_ + "_values" + std::to_string(outputs_.size());
    outputs_.emplace_back(seq, cg_.GetExprAsCode(arg));
    if (auto var = ir::AsVarLike(arg)) sequences_.emplace(var.get(), seq);
    return seq;
  }

  // The only loop in the helper evaluates dynamic scalars. Descriptor binding
  // and submission each occur once, regardless of how many ranks participate.
  void EmitRankValues() const {
    if (outputs_.empty()) return;
    for (const auto& output : outputs_) body_.EmitLine(output.first + " = []");
    body_.EmitLine("for " + Rank() + " in " + RankTuple(count_) + ":");
    body_.IncreaseIndent();
    for (const auto& line : rank_lines_) body_.EmitLine(line);
    for (const auto& [seq, value] : outputs_) body_.EmitLine(seq + ".append(" + value + ")");
    body_.DecreaseIndent();
  }

 private:
  ScalarInfo AnalyzeOperand(const ir::ExprPtr& expr) {
    if (const auto var = ir::AsVarLike(expr)) {
      auto it = info_.find(var.get());
      return it == info_.end() ? ScalarInfo{var, nullptr} : it->second;
    }
    if (auto call = ir::As<ir::Call>(expr)) {
      if (ir::IsOp(call, "dist.rank_idx")) return {Index(0, expr), Index(1, expr)};
      if (ir::IsOp(call, "tensor.read")) {
        auto indices = ir::As<ir::MakeTuple>(call->args_.at(1));
        INTERNAL_CHECK_SPAN(indices, expr->span_) << "Expected tensor.read indices";
        for (const auto& index : indices->elements_) {
          if (!Analyze(index).Shared()) return {};
        }
      } else {
        CHECK_SPAN(ir::IsOp(call, "pld.system.num_workers") || ir::IsOp(call, "pld.system.world_size"),
                   call->span_)
            << "Unsupported scalar in pld.spmd: " << call->op_->name_;
      }
      return {expr, nullptr};
    }
    if (auto binary = ir::As<ir::BinaryExpr>(expr)) {
      auto lhs = AnalyzeOperand(binary->left_);
      auto rhs = AnalyzeOperand(binary->right_);
      if (lhs.Shared() && rhs.Shared()) return {expr, nullptr};
      if (!lhs.base || !rhs.base || !ir::As<ir::ScalarType>(expr->GetType())->dtype_.IsInt()) return {};
      if (ir::IsA<ir::Mul>(expr)) {
        if (lhs.step && rhs.step) return {};
        if (!lhs.step) std::swap(lhs, rhs);
        return Affine<ir::Mul>(lhs, rhs, expr);
      }
      if (ir::IsA<ir::Add>(expr)) return Affine<ir::Add>(lhs, rhs, expr);
      if (ir::IsA<ir::Sub>(expr)) return Affine<ir::Sub>(lhs, rhs, expr);
      return {};
    }
    if (auto unary = ir::As<ir::UnaryExpr>(expr)) {
      auto arg = AnalyzeOperand(unary->operand_);
      if (arg.Shared()) return {expr, nullptr};
      if (arg.base && ir::IsA<ir::Neg>(expr)) {
        return Affine<ir::Sub>({Index(0, expr), nullptr}, arg, expr);
      }
      if (ir::IsA<ir::Cast>(expr) && arg.IsRank()) {
        // The parser may widen a logical rank to the CHIP scalar type.
        auto type = ir::As<ir::ScalarType>(unary->GetType());
        if (type && type->dtype_.IsInt() && type->dtype_.GetBit() >= 32) return arg;
      }
      return {};
    }
    CHECK_SPAN(ir::IsA<ir::ConstInt>(expr) || ir::IsA<ir::ConstFloat>(expr) || ir::IsA<ir::ConstBool>(expr),
               expr->span_)
        << "Unsupported pld.spmd scalar expression: " << expr->TypeName();
    return {expr, nullptr};
  }

  std::string Rank() const { return prefix_ + "_rank"; }

  template <typename Op>
  ScalarInfo Affine(const ScalarInfo& lhs, const ScalarInfo& rhs, const ir::ExprPtr& expr) {
    auto combine = [&](const ir::ExprPtr& a, const ir::ExprPtr& b) {
      return analyzer_.Simplify(std::make_shared<Op>(a, b, DataType::INDEX, expr->span_));
    };
    const auto zero = Index(0, expr);
    const auto base = combine(lhs.base, rhs.base);
    const auto step =
        combine(lhs.step ? lhs.step : zero, ir::IsA<ir::Mul>(expr) ? rhs.base : (rhs.step ? rhs.step : zero));
    return {base, step};
  }

  DistributedCodegen& cg_;
  CodeEmitter& body_;
  std::string prefix_;
  size_t count_;
  ir::arith::Analyzer analyzer_;
  std::unordered_map<const ir::Var*, ScalarInfo> info_;
  std::unordered_map<const ir::Var*, std::string> sequences_;
  std::vector<std::string> rank_lines_;
  std::vector<std::pair<std::string, std::string>> outputs_;
};

// One entry per source dimension retains the pre-drop coordinate system.
// Bounds and byte offsets use the invocation's strides, including any parent view.
std::string SlicePlan(DistributedCodegen& cg, SpmdScalars& scalars, const ir::CallPtr& slice) {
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
    auto size = scalars.Analyze(dim);
    CHECK_SPAN(size.Shared(), dim->span_) << "pld.spmd requires rank-independent slice shapes";
    shape.push_back(size.base);
  }
  for (const auto& offset : tuple(2)->elements_) {
    auto info = scalars.Analyze(offset);
    CHECK_SPAN(info.base, offset->span_)
        << "pld.spmd requires affine rank offsets. Reorder array bindings or use a HOST loop";
    bases.push_back(info.base);
    steps.push_back(info.step ? info.step : Index(0, offset));
  }
  if (slice->args_.size() > 4) drops = tuple(4)->elements_;
  return "(" + cg.FormatShapeTuple(shape) + ", " + cg.FormatShapeTuple(bases) + ", " +
         cg.FormatShapeTuple(steps) + ", " + cg.FormatShapeTuple(drops) + ")";
}

// A full leading rank selection uses the dense tensor's physical row pitch.
// The general affine plan also covers partial rows and reversed ranks.
bool IsRankRow(const ir::CallPtr& slice, SpmdScalars& scalars) {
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
  if (!size || size->value_ != 1 || !scalars.Analyze(offsets->elements_[0]).IsRank()) return false;
  for (size_t i = 1; i < type->shape_.size(); ++i) {
    auto offset = ir::As<ir::ConstInt>(offsets->elements_[i]);
    if (!offset || offset->value_ != 0 || !ir::AreExprsEqual(shape->elements_[i], type->shape_[i])) {
      return false;
    }
  }
  return true;
}

struct TensorBinding {
  std::string name;
  std::string expression;
  std::vector<std::string> views;
  bool sequence = false;
  bool rank_row = false;
};

// Tensor aliases share their source descriptor. Each slice appends a view
// in source-to-consumer order, including when an array element is sliced.
class SpmdTensors {
 public:
  SpmdTensors(DistributedCodegen& cg, SpmdScalars& scalars, size_t count)
      : cg_(cg), scalars_(scalars), count_(count) {}

  void Capture(const ir::VarPtr& param, const std::string& local, const std::string& name) {
    bindings_.emplace(param.get(), TensorBinding{name, local, {}, false, false});
  }

  const TensorBinding& Get(const ir::ExprPtr& arg) const {
    auto it = bindings_.find(ir::AsVarLike(arg).get());
    CHECK_SPAN(it != bindings_.end(), arg->span_) << "Expected a captured pld.spmd tensor";
    return it->second;
  }

  void Define(const ir::AssignStmtPtr& stmt) {
    const auto call = ir::As<ir::Call>(stmt->value_);
    auto input = call ? call->args_.at(0) : stmt->value_;
    auto binding = Get(input);
    const auto& name = binding.name;
    if (ir::IsOp(call, "tensor.slice")) {
      binding.views.push_back(SlicePlan(cg_, scalars_, call));
      binding.rank_row = binding.views.size() == 1 && IsRankRow(call, scalars_);
    } else if (call) {
      CHECK_SPAN(ir::IsOp(call, "tensor_array.get_element"), call->span_)
          << "Unsupported tensor operation inside pld.spmd";
      auto array = ir::As<ir::TensorArrayType>(input->GetType());
      INTERNAL_CHECK_SPAN(array, call->span_) << "Expected tensor array source";
      auto index = scalars_.Analyze(call->args_[1]);
      if (index.IsRank()) {
        CHECK_SPAN(array->extent_ == static_cast<int64_t>(count_), call->span_)
            << "pld.spmd array " << name << " has extent " << array->extent_ << ", expected " << count_;
        binding.sequence = true;
      } else {
        CHECK_SPAN(index.Shared(), call->span_)
            << "pld.spmd tensor arrays require the logical rank directly or a shared index";
        binding.expression =
            "array_element(" + binding.expression + ", " + cg_.GetExprAsCode(index.base) + ", " + name + ")";
      }
    }
    bindings_.emplace(stmt->var_.get(), std::move(binding));
  }

 private:
  DistributedCodegen& cg_;
  SpmdScalars& scalars_;
  size_t count_;
  std::unordered_map<const ir::Var*, TensorBinding> bindings_;
};
}  // namespace

void DistributedCodegen::EmitHostSpmd(const ir::CallPtr& call, const ir::FunctionPtr& wrapper,
                                      const ir::SubmitPtr& submit) {
  CHECK_SPAN(current_func_->level_ == ir::Level::HOST && current_func_->role_ == ir::Role::Orchestrator,
             call->span_)
      << "pld.spmd requires a HOST orchestrator";
  CHECK_SPAN(call->HasAttr(ir::kAttrWorkers) && !call->HasAttr(ir::kAttrWorker) &&
                 !call->HasAttr(ir::kAttrCoreNum) &&
                 (!submit || (!submit->predicate_ && !submit->allow_early_resolve_ && !submit->sync_start_)),
             call->span_)
      << "pld.spmd supports group placement and explicit dependencies only";
  INTERNAL_CHECK_SPAN(wrapper->params_.size() == call->args_.size(), call->span_)
      << "Invalid HOST wrapper arity";
  const auto plan = ir::InspectHostSpmd(wrapper, program_);
  const auto ids = call->GetAttr<std::vector<int32_t>>(ir::kAttrWorkers);
  // Only compiler-generated collectives may use the all-workers sentinel.
  // Their arguments need no rank-dependent slicing or scalar expansion.
  if (!plan.collective || !ids.empty()) ir::CheckHostWorkers(ids, call->span_);
  const auto args = NextTaskArgsVar();
  const auto workers = args + "_workers";
  const auto chip_name =
      QuotePythonString(plan.collective ? ResolveBuiltinCollective(plan.dispatch) : plan.chip->name_);
  emitter_.EmitLine(workers + " = " + (ids.empty() ? "[*range(" + world_size_var_ + ")]" : WorkerList(ids)));
  const auto helper = args + "_spmd";
  auto& body = spmd_helpers_;
  std::string parameters = workers;
  std::string actuals = workers;
  SpmdScalars scalars(*this, body, args, ids.size());
  SpmdTensors tensors(*this, scalars, ids.size());
  auto parameter = [&](const std::string& formal, const std::string& actual) {
    parameters += ", " + formal;
    actuals += ", " + actual;
  };
  // HOST descriptors live in the caller's tensor dictionary. The wrapper
  // receives the actual objects, including loop carries and branch results.
  for (size_t i = 0; i < wrapper->params_.size(); ++i) {
    const auto& formal = wrapper->params_[i];
    const auto& actual = call->args_[i];
    const auto type = formal->GetType();
    if (ir::IsA<ir::TensorType>(type) || ir::IsA<ir::TensorArrayType>(type)) {
      const auto local = args + "_p" + std::to_string(i);
      const auto name = QuotePythonString(GetExprAsCode(actual));
      parameter(local, "tensors[" + name + "]");
      tensors.Capture(formal, local, name);
    } else if (ir::IsA<ir::ScalarType>(type)) {
      parameter(GetVarName(formal), GetExprAsCode(actual));
    }
  }
  std::unordered_map<size_t, std::string> read_views;
  body.EmitLine("def " + helper + "(" + parameters + "):");
  body.IncreaseIndent();
  body.EmitLine(args + " = " + LocalImportName("GroupTaskArgs") + "()");
  for (const auto& stmt : plan.preparation) {
    auto type = stmt->var_->GetType();
    if (ir::IsA<ir::ScalarType>(type)) {
      std::string view;
      if (auto read = ir::As<ir::Call>(stmt->value_); ir::IsOp(read, "tensor.read")) {
        // A local alias retains its source. A slice would need its own mapping
        // and must never silently read the full entry descriptor.
        const auto source = plan.Source(read->args_[0]);
        const auto& binding = tensors.Get(read->args_[0]);
        CHECK_SPAN(binding.views.empty() && !binding.sequence, read->span_)
            << "pld.spmd tensor.read requires a read-only entry tensor";
        auto [it, inserted] = read_views.try_emplace(source, args + "_view" + std::to_string(source));
        view = it->second;
        if (inserted) body.EmitLine(view + " = " + ReadOnlyHostView(call->args_[source], binding.expression));
      }
      scalars.Define(stmt, view);
    } else if (ir::IsA<ir::TensorType>(type) || ir::IsA<ir::TensorArrayType>(type)) {
      tensors.Define(stmt);
    }
  }
  bool may_snapshot = false;
  std::vector<size_t> promoted;
  const auto outer_dirs = call->GetArgDirections();
  const auto inner_dirs = plan.dispatch->GetArgDirections();
  std::vector<std::string> scalar_lines, contexts;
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
      scalar_lines.push_back(args + ".add_scalar(" + scalars.Argument(arg) + ")");
      continue;
    }
    const auto source = plan.Source(arg);
    const auto actual = call->args_[source];
    const auto name = QuotePythonString(GetExprAsCode(actual));
    auto dir = plan.collective ? wrapper->param_directions_.at(source) : plan.chip->param_directions_.at(i);
    std::string tag = ParamDirectionToTensorArgType(dir);
    // NoDep suppresses inference without changing what the CHIP reads or writes.
    if ((source < outer_dirs.size() && outer_dirs[source] == ir::ArgDirection::NoDep) ||
        (i < inner_dirs.size() && inner_dirs[i] == ir::ArgDirection::NoDep)) {
      tag += ", no_dep=True";
    } else if (plan.chip && dir == ir::ParamDirection::Out &&
               ((source < outer_dirs.size() && outer_dirs[source] == ir::ArgDirection::InOut) ||
                (i < inner_dirs.size() && inner_dirs[i] == ir::ArgDirection::InOut))) {
      tag = ParamDirectionToTensorArgType(ir::ParamDirection::InOut);
      promoted.push_back(tensor_index);
    }
    const auto index = tensor_index++;
    if (auto dist = ir::As<ir::DistributedTensorType>(actual->GetType())) {
      std::string domain, slot;
      const auto external = external_windows_.find(ir::AsVarLike(actual).get());
      if (external != external_windows_.end()) {
        auto suffix = std::to_string(external->second);
        domain = "__domain_" + suffix;
        slot = "__slot_" + suffix;
      } else {
        CHECK_SPAN(dist->window_buffer_, arg->span_) << "pld.spmd requires a live window";
        auto buffer = *dist->window_buffer_;
        domain = GetCommDomainHandleVar(buffer);
        slot = QuotePythonString(SanitizeName(buffer->name_hint_));
      }
      contexts.push_back(domain);
      body.EmitLine(args + ".add_tensor(" + LocalImportName("window_members") + "(" + domain + ", " +
                    workers + ", " + slot + ", " + FormatShapeTuple(dist->shape_) + ", DataType." +
                    DataTypeToSimplerEnum(dist->dtype_) + "), " + tag + ", name=" + name + ")");
      continue;
    }
    CHECK_SPAN(plan.chip, arg->span_) << "HOST collective arguments must be whole communication windows";
    may_snapshot |= dir == ir::ParamDirection::In;
    const auto& binding = tensors.Get(arg);
    const auto tensor = args + "_t" + std::to_string(index);
    const auto slots = host_tensor_indices_.find(plan.chip->name_);
    const bool host = slots != host_tensor_indices_.end() &&
                      std::find(slots->second.begin(), slots->second.end(), index) != slots->second.end();
    const std::string transfer = host ? ", transfer=TensorTransfer.NONE" : "";
    body.EmitLine(tensor + " = " + binding.expression);
    if (host) {
      body.EmitLine("require_host(" + tensor + ", " + chip_name + ", " + std::to_string(index) + ")");
    }
    std::string fields;
    if (!binding.views.empty()) {
      auto type = ir::AsTensorTypeLike(arg->GetType());
      INTERNAL_CHECK_SPAN(type, arg->span_) << "Expected a tensor argument";
      if (binding.rank_row && !binding.sequence) {
        const auto rows = std::to_string(ids.size());
        body.EmitLine("if len(" + tensor + ".shapes) < 2 or " + tensor + ".shapes[0] < " + rows + ":");
        body.EmitLine("    raise ValueError(" +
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
    body.EmitLine(args + ".add_tensor(" + tensor + ", " + tag + ", name=" + name + transfer + fields + ")");
  }
  scalars.EmitRankValues();
  if (plan.collective) {
    // Template entries take contexts for remote operands only, in kernel ABI
    // order. AllToAll reads the rank count directly from its target context.
    const auto& remote = plan.collective->context_args;
    if (!ir::IsOp(plan.dispatch, "builtin.tensor.all_to_all")) {
      // The scalar counts the full domain, even if this parent has no mapped L2 contexts.
      body.EmitLine(args + ".add_scalar(" + LocalImportName("builtins") + ".len(" +
                    contexts.at(remote.front()) + ".members))");
    }
    for (auto index : remote) body.EmitLine(args + ".add_domain_context(" + contexts.at(index) + ")");
    // AllToAllV forwards its scalar limit through scalar_lines. The other
    // multicore builtins carry a static block count as a call attribute.
    if (plan.dispatch->HasAttr(ir::kAttrCoreNum)) {
      scalar_lines.push_back(args + ".add_scalar(" +
                             std::to_string(plan.dispatch->GetAttr<int>(ir::kAttrCoreNum)) + ")");
    }
  }
  for (const auto& line : scalar_lines) body.EmitLine(line);
  body.EmitLine("return " + args);
  body.DecreaseIndent();
  emitter_.EmitLine(args + " = " + helper + "(" + actuals + ")");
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
  emitter_.EmitLine("_keep.append(" + args + ")");
  // Simpler validates each group against its callable. Keep the original
  // signature for other calls and let TensorMap order promoted overwrites.
  auto target = chip_name;
  if (!promoted.empty()) {
    auto variant = plan.chip->name_ + "$inout";
    for (auto index : promoted) variant += "$" + std::to_string(index);
    chip_inout_variants_.try_emplace(variant, std::move(promoted));
    target = QuotePythonString(variant);
  }
  // Bound the lifetime of snapshots for each group, as for a single CHIP.
  if (may_snapshot) {
    emitter_.EmitLine("with orch.scope():");
    emitter_.IncreaseIndent();
  }
  const auto handle = args + "_handle";
  emitter_.EmitLine(handle + " = orch.submit_next_level_group(callables[" + target + "], " + args +
                    ", config, workers=" + workers + options + ")");
  if (may_snapshot) emitter_.DecreaseIndent();
  if (submit) tuple_element_task_handles_[{current_target_var_, 0}] = handle;
}

}  // namespace pypto::codegen
