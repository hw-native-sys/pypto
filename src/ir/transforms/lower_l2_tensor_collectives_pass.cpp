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

/**
 * @file lower_l2_tensor_collectives_pass.cpp
 * @brief Lower managed ``pld.tensor.*`` collectives written in a CHIP/L2
 *        orchestration body into one local builtin AIV task.
 *
 * The HOST/L3 rail (``LowerHostTensorCollectives``) fans a collective out into
 * one ``builtin.tensor.*`` chip dispatch per device; each dispatch is a whole
 * extra L2 orchestration task whose only job is to submit one AIV kernel. When
 * the collective sits between two compute steps, the sequence costs three
 * separate L3 -> L2 round trips.
 *
 * AllReduce launches exactly core_num blocks. Its in-place target and
 * signal occupy args[0..1], followed by their CommContext pointers. The
 * operation and element type select the same kernel variant as on HOST.
 *
 * Fixed-size all_to_all launches one AIV block. Its local input, target
 * and signal occupy args[0..2], followed by the target and signal contexts.
 * The kernel writes both windows and the public call yields the target.
 *
 * For variable-size exchange, this pass rewrites
 *
 *     target = pld.tensor.all_to_all_v(input, target, signal,
 *                                      send_counts, recv_counts, core_num=L)
 *
 * into a call to a synthesized AIV kernel function backed by the *same*
 * hand-written builtin kernel source the HOST rail uses:
 *
 *     results = __builtin_all_to_all_v__fp32(input, send_counts, target, signal, recv_counts)
 *     target = results[0]
 *
 * The launch spec carries B = CalAllToAllVBlocks(signal.shape[0], L).
 * Literal limits fold during lowering. Dynamic limits are evaluated before submit.
 *
 * The result is one ``rt_submit_aiv_task`` inside the caller's own pipeline —
 * no nested L2 -> L2 dispatch — and the collective participates in the normal
 * TensorMap task DAG through its parameter directions, so
 * ``compute -> collective -> consume`` is ordered by real data dependencies.
 *
 * The synthesized function carries no DSL body. Its source is named indirectly
 * by ``kAttrBuiltinTemplateDir`` / ``kAttrBuiltinTemplateVars``; the backend
 * renders the template into the chip sub-build and lists it in the generated
 * ``kernel_config.py``, the same way it handles an ``external_source`` kernel.
 *
 * ABI of the all-to-all-v kernel — identical to the HOST builtin ABI up to the
 * arguments the kernel reads, which is what lets both rails share one source:
 *
 *     args[0..4]  input, send_counts, target, signal, recv_counts (Tensor*)
 *     args[5]     send-count CommContext*
 *     args[6..7]  target and signal CommContext pointers, respectively.
 *                 Each remote operand keeps its own communication domain.
 *
 * The rank count comes from ``CommContext::rankNum``, not from a scalar
 * argument: the context is derived per comm domain,
 * so its ``rankNum`` is exactly the ``domain_size`` the HOST dispatch used to
 * pass. The HOST rail therefore drops that scalar too, and the two argument
 * layouts coincide.
 *
 * Runs before domain grouping so the generated wrappers expose their engine
 * requirements. DeriveCallDirections later handles the emitted kernel calls.
 */

#include <any>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/ccu_collective_utils.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/result_alias_utils.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/type.h"
#include "src/ir/op/distributed/comm_op_utils.h"
#include "src/ir/transforms/lower_l2/ccu_collectives.h"
#include "src/ir/transforms/lower_l2/collective_lowerer.h"
#include "src/ir/transforms/utils/collective_launch.h"

namespace pypto {
namespace ir {

namespace {

using op_predicates::IsManagedTensorCollective;

constexpr const char* kAllReduce = "pld.tensor.allreduce";
constexpr const char* kAllToAll = "pld.tensor.all_to_all";
constexpr const char* kAllToAllV = "pld.tensor.all_to_all_v";

/// A CHIP/L2 orchestration body. HOST orchestrators are excluded by level —
/// they keep their own fan-out rail.
///
/// `Graph` is orchestration-like and also derives `Level::CHIP`, so a
/// collective written in a Graph body reaches this rail as well. Matching only
/// `FunctionType::Orchestration` would leave it unlowered — LowerCompositeOps
/// already defers it, because a Graph body derives `Role::Orchestrator` — and
/// the post-condition check below would then reject a legal program.
[[nodiscard]] bool IsChipOrch(const FunctionPtr& func) {
  return func && IsOrchestrationLike(func->func_type_) && func->level_.has_value() &&
         *func->level_ == Level::CHIP;
}

/// Variant suffix and C++ element type the builtin kernel template is
/// instantiated with.
///
/// Both rails use DataType's string conversions to render the same template.
/// FP32 and INT8 are the current pair; INT8 is the RFC #2521 A1 canonical payload.
struct BuiltinDType {
  std::string suffix;
  std::string cpp;
};

[[nodiscard]] BuiltinDType ResolveBuiltinDType(const DataType& dtype, const Span& span) {
  CHECK_SPAN(dtype == DataType::FP32 || dtype == DataType::INT8, span)
      << "managed pld.tensor.all_to_all_v currently supports only dtype=FP32 or INT8, got "
      << dtype.ToString();
  return {dtype.ToString(), dtype.ToCTypeString()};
}

/// Encode the template substitutions as a ``k=v`` list for the Function attr.
///
/// A flat string keeps the attr payload to a type the printer, serializer and
/// nanobind attr binding already handle; the backend splits it back apart.
[[nodiscard]] std::string EncodeTemplateVars(const std::vector<std::pair<std::string, std::string>>& vars) {
  std::string encoded;
  for (const auto& [key, value] : vars) {
    if (!encoded.empty()) encoded += ",";
    encoded += key + "=" + value;
  }
  return encoded;
}

// Construct parameters and call operands together in the template's physical order.
// The local operands stay plain tensors even when a caller passes a window view.
struct KernelOperand {
  const char* name;
  ExprPtr value;
  ParamDirection direction;
  bool distributed;
};

struct BuiltinKernelSpec {
  std::string function_name;
  std::string template_dir;
  std::string template_vars;
  std::vector<KernelOperand> operands;
};

[[nodiscard]] BuiltinKernelSpec MakeAllToAllVKernelSpec(const CallPtr& call, const DataType& dtype,
                                                        bool indexed) {
  const auto& span = call->span_;
  const auto element = ResolveBuiltinDType(dtype, span);
  // The only substitution either rail makes: both reach the same argument
  // layout, so the rendered kernel source is byte-identical between them.
  auto template_vars = EncodeTemplateVars({{"dtype_cpp", element.cpp}});
  // Read the template package off the builtin op rather than repeating the
  // string, so both rails render the same source by construction.
  const auto op = indexed ? "pld.tensor.indexed_all_to_all_v" : "builtin.tensor.all_to_all_v";
  const auto& template_dir = OpRegistry::GetInstance().GetEntry(op).GetTemplateDir();
  INTERNAL_CHECK_SPAN(template_dir, span) << op << " declares no template_dir";
  const auto& args = call->args_;
  std::vector<KernelOperand> operands{{"input", args[0], ParamDirection::In, false},
                                      {"send_counts", args[3], ParamDirection::In, true}};
  if (indexed) operands.push_back({"index", args[5], ParamDirection::In, false});
  operands.push_back({"target", args[1], ParamDirection::InOut, true});
  operands.push_back({"signal", args[2], ParamDirection::InOut, true});
  operands.push_back({"recv_counts", args[4], ParamDirection::InOut, false});
  auto prefix = indexed ? "__builtin_indexed_all_to_all_v__" : "__builtin_all_to_all_v__";
  return {prefix + element.suffix, *template_dir, std::move(template_vars), std::move(operands)};
}

/// The parameter type the synthesized signature declares, which is deliberately
/// *not* whatever the call site passed.
///
/// Local input and receive counts have no context. Canonical types keep the
/// suffix stable when different calls pass plain tensors or window views for
/// those operands; remote target, signal and send counts each keep their ctx.
[[nodiscard]] TypePtr CanonicalParamType(bool distributed, const ExprPtr& arg, const Span& span) {
  auto arg_type = AsTensorTypeLike(arg->GetType());
  INTERNAL_CHECK_SPAN(arg_type, span) << "LowerL2TensorCollectives: collective operand must be Tensor-like";
  if (distributed) {
    auto dist = As<DistributedTensorType>(arg->GetType());
    INTERNAL_CHECK_SPAN(dist, span)
        << "LowerL2TensorCollectives: operand must be a DistributedTensor (deducer-enforced)";
    return dist;
  }
  return std::make_shared<TensorType>(arg_type->shape_, arg_type->dtype_);
}

/// Build the header-only AIV function that stands in for the builtin kernel.
///
/// Only tensor operands precede the CommCtx suffix. Launch width is a call
/// attribute, never a kernel argument.
[[nodiscard]] FunctionPtr MakeBuiltinKernelFunction(const BuiltinKernelSpec& spec, const CallPtr& call) {
  std::vector<VarPtr> params;
  std::vector<ParamDirection> directions;
  std::vector<ExprPtr> writebacks;
  std::vector<TypePtr> return_types;
  for (const auto& operand : spec.operands) {
    auto type = CanonicalParamType(operand.distributed, operand.value, call->span_);
    params.push_back(std::make_shared<Var>(operand.name, type, call->span_));
    directions.push_back(operand.direction);
    if (operand.direction != ParamDirection::In) {
      writebacks.push_back(params.back());
      return_types.push_back(type);
    }
  }
  // The builtin kernel addresses every operand as dense row-major from its view
  // origin. LowerCollective proves that at compile time; this attr asks
  // orchestration codegen for a runtime backstop.
  std::vector<std::pair<std::string, std::any>> attrs = {
      {kAttrBuiltinTemplateDir, spec.template_dir},
      {kAttrBuiltinTemplateVars, spec.template_vars},
      {kAttrRequireContiguousOperands, true},
  };
  // The template writes in place. The IR body records each returned parameter
  // so context propagation and alias analysis can trace every tuple slot.
  StmtPtr body = std::make_shared<ReturnStmt>(std::move(writebacks), call->span_);
  return std::make_shared<Function>(spec.function_name, std::move(params), std::move(directions),
                                    std::move(return_types), body, call->span_, FunctionType::AIV,
                                    std::nullopt, std::nullopt, std::move(attrs));
}

/// Every value that can flow into each Var of an orchestration body: AssignStmt
/// values, a loop-carried value's initial and yielded values, the yielded values
/// bound to If return vars, and a loop return var's carry. Lets an operand be
/// traced back to the definitions that fix its runtime layout. One walk; lookups
/// are hash-map hits.
class ValueSourceIndex : public IRVisitor {
 public:
  std::unordered_map<const Var*, std::vector<ExprPtr>> sources;

  void VisitStmt_(const AssignStmtPtr& op) override {
    sources[op->var_.get()].push_back(op->value_);
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    AddYields(op->return_vars_, op->then_body_);
    if (op->HasElse()) AddYields(op->return_vars_, op->else_body_);
    IRVisitor::VisitStmt_(op);
  }

  void VisitLoopStmt_(const LoopStmtPtr& op) override {
    AddLoop(op->iter_args_, op->return_vars_, op->body_, op->span_);
    IRVisitor::VisitLoopStmt_(op);
  }

 private:
  template <typename VarPtrT>
  void AddYields(const std::vector<VarPtrT>& vars, const ControlFlowBodyPtr& body) {
    if (vars.empty()) return;
    const auto& yield = body;
    INTERNAL_CHECK(yield && yield->yield_values_.size() == vars.size())
        << "Internal error: a control-flow body binding " << vars.size()
        << " values must end in a matching yield";
    for (size_t i = 0; i < vars.size(); ++i) sources[vars[i].get()].push_back(yield->yield_values_[i]);
  }

  void AddLoop(const std::vector<IterArgPtr>& iter_args, const std::vector<VarPtr>& return_vars,
               const ControlFlowBodyPtr& body, const Span& span) {
    for (const auto& iter_arg : iter_args) sources[iter_arg.get()].push_back(iter_arg->initValue_);
    AddYields(iter_args, body);
    // A loop that runs zero times returns its initializer, and the trip count
    // can differ per rank, so a result takes both of its carry's sources.
    INTERNAL_CHECK_SPAN(return_vars.size() == iter_args.size(), span)
        << "Internal error: a loop has " << return_vars.size() << " return vars for " << iter_args.size()
        << " iter_args";
    for (size_t i = 0; i < return_vars.size(); ++i) sources[return_vars[i].get()].push_back(iter_args[i]);
  }
};

/// True when `slice` keeps a row-major parent row-major: static shapes, and every
/// dimension after the first taken whole from offset 0. Only the leading
/// dimension may be narrowed, which moves the view origin but keeps the packed
/// strides. A `drop_dims` slice is not proven.
[[nodiscard]] bool SliceKeepsRowMajor(const CallPtr& slice) {
  if (slice->args_.size() < 3 || slice->args_.size() > 4) return false;
  auto parent = AsTensorTypeLike(slice->args_[0]->GetType());
  auto shape = As<MakeTuple>(slice->args_[1]);
  auto offset = As<MakeTuple>(slice->args_[2]);
  if (!parent || !shape || !offset || shape->elements_.size() != parent->shape_.size() ||
      offset->elements_.size() != parent->shape_.size()) {
    return false;
  }
  for (size_t i = 1; i < parent->shape_.size(); ++i) {
    auto parent_dim = As<ConstInt>(parent->shape_[i]);
    auto dim = As<ConstInt>(shape->elements_[i]);
    auto off = As<ConstInt>(offset->elements_[i]);
    if (!parent_dim || !dim || !off || dim->value_ != parent_dim->value_ || off->value_ != 0) return false;
  }
  return true;
}

/// Empty when `type` is provably packed row-major; otherwise an article and
/// adjective naming why not, for the error message. A view without explicit
/// strides is packed for its layout. An explicit stride must match
/// BuildRowMajorStrides entry by entry, which is how MaterializeTensorStrides
/// fills an ND view; a stride that is packed but spelled differently is not
/// proven.
[[nodiscard]] std::string UnpackedViewDescription(const TensorTypePtr& type) {
  if (!type || !type->tensor_view_.has_value()) return "";
  const auto& view = *type->tensor_view_;
  if (view.layout != TensorLayout::ND) return "a " + TensorLayoutToString(view.layout) + "-layout ";
  if (view.stride.empty()) return "";
  auto packed = tensor_view_semantics::BuildRowMajorStrides(type->shape_);
  bool is_packed = view.stride.size() == packed.size();
  for (size_t i = 0; is_packed && i < packed.size(); ++i) {
    auto actual = As<ConstInt>(view.stride[i]);
    auto expected = As<ConstInt>(packed[i]);
    is_packed =
        actual && expected ? actual->value_ == expected->value_ : structural_equal(view.stride[i], packed[i]);
  }
  return is_packed ? "" : "a non-packed-stride ";
}

class LowerL2TensorCollectivesMutator : public lower_l2::CollectiveLowerer {
 public:
  LowerL2TensorCollectivesMutator(lower_l2::CollectiveContext& context,
                                  std::map<std::string, FunctionPtr>* kernels, StmtPtr body,
                                  ProgramPtr program)
      : CollectiveLowerer(context), kernels_(kernels), body_(std::move(body)), program_(std::move(program)) {}

 private:
  [[nodiscard]] static bool IsManagedCollective(const CallPtr& call) {
    return IsOp(call, kAllReduce) || IsOp(call, kAllToAll) || IsOp(call, kAllToAllV) ||
           IsOp(call, "pld.tensor.indexed_all_to_all_v");
  }

  CallPtr LowerKernel(const CallPtr& call) override {
    if (!IsManagedCollective(call)) return nullptr;
    if (IsOp(call, kAllReduce)) return LowerAllReduce(call);
    if (IsOp(call, kAllToAll)) return LowerFixedAllToAll(call);
    return LowerExchange(call);
  }

  [[nodiscard]] CallPtr LowerAllReduce(const CallPtr& call) {
    const bool ring = ShouldLowerAllReduceAsRing(call);
    CHECK_SPAN(call->args_.size() >= 2, call->span_)
        << "CHIP pld.tensor.allreduce requires an explicit signal window";
    // A runtime width participates in SSA until this point. Preserve it as
    // the launch expression, never as a scalar ahead of the two contexts.
    const ExprPtr width =
        call->args_.size() == 3
            ? call->args_[2]
            : std::make_shared<ConstInt>(call->GetKwarg<int>("core_num"), DataType::INDEX, call->span_);
    const auto constant = As<ConstInt>(width);
    const int64_t required = constant ? constant->value_ : 1;
    CHECK_SPAN(required > 0, call->span_) << "CHIP allreduce core_num must be positive, got " << required;
    if (constant) CheckCollectiveCoreCapacity(call, required, kAllReduce);
    for (size_t i = 0; i < 2; ++i) {
      auto type = As<DistributedTensorType>(call->args_[i]->GetType());
      INTERNAL_CHECK_SPAN(type, call->span_) << "AllReduce requires distributed operands";
      CHECK_SPAN(!type->tensor_view_ || type->tensor_view_->valid_shape.empty(), call->span_)
          << "CHIP pld.tensor.allreduce requires full views. A partial valid_shape is unsupported";
    }

    const auto reduce_op = call->GetKwarg<int>("op");
    const auto element = As<DistributedTensorType>(call->args_[0]->GetType())->dtype_;
    if (ring) {
      CHECK_SPAN(element == DataType::FP32 && reduce_op == static_cast<int>(ReduceOp::kSum), call->span_)
          << "CHIP ring allreduce supports only FP32 ReduceOp.Sum";
      auto signal = As<DistributedTensorType>(call->args_[1]->GetType());
      comm_op::CheckRingAllReduceSignal(signal, required, call->span_);
      CHECK_SPAN(IsA<ConstInt>(signal->shape_[0]) && IsA<ConstInt>(signal->shape_[1]), call->span_)
          << "CHIP ring allreduce requires a static signal shape";
    } else {
      // The AIV kernel checks the row count against the bound data context.
      CheckStaticSignalCapacity(call, call->args_[1], /*required_slots=*/1, required,
                                /*allow_wider_lanes=*/true);
    }
    const auto op = GetAllReduceOpVariant(reduce_op);
    const auto builtin = ring ? "builtin.tensor.allreduce_ring" : "builtin.tensor.allreduce";
    const auto& package = OpRegistry::GetInstance().GetEntry(builtin).GetTemplateDir();
    INTERNAL_CHECK_SPAN(package.has_value(), call->span_) << builtin << " declares no template_dir";
    std::vector<std::pair<std::string, std::string>> vars{{"dtype_cpp", element.ToCTypeString()}};
    if (!ring) {
      vars.emplace_back("reduce_inst", op.instruction);
      vars.emplace_back("tile_elements", std::to_string(kDefaultCollectiveTileElements));
    }
    BuiltinKernelSpec spec{
        std::string(ring ? "__builtin_allreduce_ring__" : "__builtin_allreduce__") + op.suffix + "__" +
            element.ToString(),
        *package,
        EncodeTemplateVars(vars),
        {{"target", call->args_[0], ParamDirection::InOut, true},
         {"signal", call->args_[1], ParamDirection::InOut, true}},
    };
    return EmitKernelCall(call, spec, width);
  }

  [[nodiscard]] CallPtr LowerFixedAllToAll(const CallPtr& call) {
    const auto& args = call->args_;
    INTERNAL_CHECK_SPAN(args.size() == 3, call->span_) << kAllToAll << " expects input, target and signal";
    const auto target = As<DistributedTensorType>(args[1]->GetType());
    INTERNAL_CHECK_SPAN(target && target->shape_.size() == 2, call->span_) << "Expected a 2D target window";
    CHECK_SPAN(target->dtype_ == DataType::FP32, call->span_)
        << "CHIP " << kAllToAll << " supports only FP32, got " << target->dtype_.ToString();
    const auto& package = OpRegistry::GetInstance().GetEntry("builtin.tensor.all_to_all").GetTemplateDir();
    INTERNAL_CHECK_SPAN(package, call->span_) << "builtin.tensor.all_to_all declares no template_dir";
    // Even a window source is read locally. Only target and signal contribute
    // contexts, matching the HOST entry and the two writable tuple slots.
    BuiltinKernelSpec spec{
        "__builtin_all_to_all__fp32",
        *package,
        EncodeTemplateVars({{"dtype_cpp", target->dtype_.ToCTypeString()}}),
        {{"input", args[0], ParamDirection::In, false},
         {"target", args[1], ParamDirection::InOut, true},
         {"signal", args[2], ParamDirection::InOut, true}},
    };
    // Matches kMaxSupportedRanks in all_to_all/templates/kernel.cpp.in.
    constexpr int64_t kMaxSupportedRanks = 16;
    std::optional<int64_t> known_ranks;
    for (const auto& operand : spec.operands) {
      auto type = AsTensorTypeLike(operand.value->GetType());
      INTERNAL_CHECK_SPAN(type && !type->shape_.empty(), call->span_) << "Expected a ranked tensor operand";
      if (auto nr = As<ConstInt>(type->shape_[0])) {
        CHECK_SPAN(nr->value_ >= 1 && nr->value_ <= kMaxSupportedRanks, call->span_)
            << "CHIP " << kAllToAll << " " << operand.name << " rank count must be in [1, "
            << kMaxSupportedRanks << "], got " << nr->value_;
        // The public deducer compares each window to input. When input has
        // dynamic NR, the two windows may still have conflicting static sizes.
        CHECK_SPAN(!known_ranks || *known_ranks == nr->value_, call->span_)
            << "CHIP " << kAllToAll << " rank count mismatch for " << operand.name << ": expected "
            << *known_ranks << ", got " << nr->value_;
        known_ranks = nr->value_;
      }
      // Tensor types canonicalize a full valid_shape to an empty vector.
      CHECK_SPAN(!type->tensor_view_ || type->tensor_view_->valid_shape.empty(), call->span_)
          << "CHIP " << kAllToAll << " " << operand.name << " requires a full valid_shape";
    }
    if (auto width = As<ConstInt>(target->shape_[1])) {
      CHECK_SPAN(width->value_ > 0, call->span_)
          << "CHIP " << kAllToAll << " row width must be positive, got " << width->value_;
    }
    return EmitKernelCall(call, spec, std::make_shared<ConstInt>(1, DataType::INDEX, call->span_));
  }

  [[nodiscard]] CallPtr LowerExchange(const CallPtr& call) {
    const bool indexed = IsOp(call, "pld.tensor.indexed_all_to_all_v");
    INTERNAL_CHECK_SPAN(call->args_.size() == (indexed ? 7 : 6), call->span_)
        << "LowerL2TensorCollectives: " << call->op_->name_
        << " has an unexpected operand count: " << call->args_.size();

    // The trailing argument (``args_[5]``, or ``args_[6]`` for the indexed
    // variant) is the requested block limit ``L`` as Scalar[INDEX]. It becomes
    // the launch spec and is dropped from the kernel call, so the kernel ABI
    // stays identical to the HOST rail's.
    const ExprPtr& core_num_expr = call->args_.back();
    auto core_num_scalar = As<ScalarType>(core_num_expr->GetType());
    INTERNAL_CHECK_SPAN(core_num_scalar != nullptr, call->span_)
        << "Internal error: pld.tensor.all_to_all_v core_num must have a ScalarType, got "
        << core_num_expr->GetType()->TypeName();
    const DataType core_num_dtype = core_num_scalar->dtype_;
    auto core_num_const = As<ConstInt>(core_num_expr);
    // Only meaningful on the literal path; the runtime path never reads it.
    const int64_t requested_blocks = core_num_const ? core_num_const->value_ : 0;
    // The launch width is a 32-bit count, and the HOST entry bounds `core_num` to
    // the same [1, INT32_MAX] at runtime; a static request outside it can never
    // be honoured, so say so here instead of folding it into an overflowing B.
    // A runtime request is not diagnosed here; its validity is the caller's.
    if (core_num_const) {
      CHECK_SPAN(requested_blocks >= 1 && requested_blocks <= std::numeric_limits<int32_t>::max(),
                 call->span_)
          << "CHIP pld.tensor.all_to_all_v: core_num must be in [1, " << std::numeric_limits<int32_t>::max()
          << "], got " << requested_blocks;
    }

    auto target_type = As<DistributedTensorType>(call->args_[1]->GetType());
    INTERNAL_CHECK_SPAN(target_type, call->span_)
        << "LowerL2TensorCollectives: pld.tensor.all_to_all_v target must be DistributedTensorType";

    // The signal view has one row per rank in the target communicator.
    const auto signal = As<DistributedTensorType>(call->args_[2]->GetType());
    INTERNAL_CHECK_SPAN(signal && signal->shape_.size() == 2, call->span_) << "Expected a 2D signal";
    const auto ranks = As<ConstInt>(signal->shape_[0]);
    const auto stride = As<ConstInt>(signal->shape_[1]);
    INTERNAL_CHECK_SPAN(ranks && ranks->value_ > 0 && stride, call->span_) << "Expected static signal [P, S]";
    const int64_t nranks = ranks->value_;
    const int64_t launched_blocks =
        indexed || requested_blocks < nranks ? requested_blocks : (requested_blocks / nranks) * nranks;
    if (core_num_const) {
      CHECK_SPAN(stride->value_ >= launched_blocks, call->span_)
          << "CHIP pld.tensor.all_to_all_v: signal stride (" << stride->value_
          << ") is smaller than the admitted block count (" << launched_blocks
          << ") for core_num=" << requested_blocks << ", nranks=" << nranks;
    }

    // send_counts is read REMOTELY by every peer (the hand-written kernel
    // resolves each peer's copy through CommRemotePtr for the counts pull), so
    // it must be a DistributedTensor on this rail: a distributed operand is
    // what the managed rail materializes as a window at runtime. The public
    // op's deducer accepts a plain Tensor for the InCore composite path, where
    // counts are consumed locally; reaching this rail with one is user error.
    auto counts_type = As<DistributedTensorType>(call->args_[3]->GetType());
    CHECK_SPAN(counts_type != nullptr, call->span_)
        << "CHIP pld.tensor.all_to_all_v send_counts must be a DistributedTensor: peers read this "
           "rank's send vector through CommRemotePtr, so a plain Tensor (accepted only on the InCore "
           "composite path) is not supported on this rail";

    auto spec = MakeAllToAllVKernelSpec(call, target_type->dtype_, indexed);
    const ExprPtr width = core_num_const
                              ? std::make_shared<ConstInt>(launched_blocks, core_num_dtype, call->span_)
                              : EmitRuntimeLaunchWidth(call, indexed, core_num_expr, nranks);
    return EmitKernelCall(call, spec, width);
  }

  [[nodiscard]] CallPtr EmitKernelCall(const CallPtr& call, const BuiltinKernelSpec& spec,
                                       const ExprPtr& width) {
    // Writebacks alias the caller's descriptors. A receive-count window keeps
    // its distributed identity even though the kernel only needs its local data.
    std::vector<ExprPtr> kernel_args;
    std::vector<TypePtr> result_types;
    for (const auto& operand : spec.operands) {
      CheckOperandIsRowMajor(operand.value, call->op_->name_, operand.name, call->span_);
      kernel_args.push_back(operand.value);
      if (operand.direction != ParamDirection::In) {
        result_types.push_back(operand.value->GetType());
      }
    }
    auto result_type = MakeCallResultType(result_types);
    if (kernels_->find(spec.function_name) == kernels_->end()) {
      kernels_->emplace(spec.function_name, MakeBuiltinKernelFunction(spec, call));
    }
    auto kernel_callee = std::make_shared<GlobalVar>(spec.function_name);
    auto count = As<ConstInt>(width);
    if (count && count->value_ == 1) {
      // One block needs no gang launch; leave the call exactly as it was.
      return std::make_shared<Call>(kernel_callee, std::move(kernel_args), result_type, call->span_);
    }
    // The launch spec rides the call's attrs, which are not kernel parameters, so
    // the context suffix is untouched. `require_sync_start` is not
    // optional: the block-aware barrier needs every admitted block resident
    // together, and the runtime rejects an over-capacity sync-start launch
    // rather than part-starting it.
    std::vector<std::pair<std::string, std::any>> launch_attrs;
    launch_attrs.emplace_back(kAttrCoreNum, width);
    launch_attrs.emplace_back(kAttrSyncStart, true);
    return std::make_shared<Call>(kernel_callee, std::move(kernel_args),
                                  std::vector<std::pair<std::string, std::any>>{}, std::move(launch_attrs),
                                  result_type, call->span_);
  }

  /// Round max(L, P) down to a whole group of P. Below P this gives P,
  /// so taking the minimum with L preserves small and non-positive limits.
  /// These integer operations can also be evaluated for a recorded Graph.
  [[nodiscard]] ExprPtr EmitRuntimeLaunchWidth(const CallPtr& call, bool indexed, ExprPtr width,
                                               int64_t nranks) {
    const auto& span = call->span_;
    if (!AsVarLike(width) && !As<ConstInt>(width)) width = BindPrefix("a2av_width_", width, span);
    if (indexed) return width;

    // Keep the rank count representable even for a narrow integer request.
    if (As<ScalarType>(width->GetType())->dtype_ != DataType::INDEX) {
      width = BindPrefix("a2av_width_", MakeCast(width, DataType::INDEX, span), span);
    }
    auto p = std::make_shared<ConstInt>(nranks, DataType::INDEX, span);
    auto groups = BindPrefix("a2av_groups_", MakeFloorDiv(MakeMax(width, p, span), p, span), span);
    return BindPrefix("a2av_blocks_", MakeMin(width, MakeMul(groups, p, span), span), span);
  }

  /// Require an operand to be row-major by construction, decided at compile time.
  ///
  /// The kernel reads every operand as dense row-major from its view origin, and
  /// a runtime verdict would be per rank: a rank that rejects skips only its own
  /// launch while its peers block in ExchangeBarrier. A view built in this body
  /// can differ per rank (a `[R, C]` slice of a `[R, width]` tensor with a
  /// per-rank runtime `width`), so the decision is made here, where it is the
  /// same on every rank.
  ///
  /// The trace is an allow-list (see ProvenLayoutSource): every value that can
  /// reach the operand must be a row-major root or a proven layout-preserving
  /// alias of one; anything else is rejected.
  void CheckOperandIsRowMajor(const ExprPtr& operand, const std::string& op_name, const std::string& role,
                              const Span& span) {
    std::vector<ExprPtr> pending{operand};
    while (!pending.empty()) {
      ExprPtr value = pending.back();
      pending.pop_back();
      if (!traced_.insert(value.get()).second) continue;
      auto var = AsVarLike(value);
      if (var) {
        const auto& sources = Sources().sources;
        auto it = sources.find(var.get());
        if (it != sources.end()) {
          pending.insert(pending.end(), it->second.begin(), it->second.end());
          continue;
        }
      }
      // Each value on the chain must itself be packed row-major, because the steps
      // below assume a packed source and drop its strides: a slice narrowing the
      // leading dimension of a DN or padded-stride tensor is not contiguous, and
      // an ND view of a DN tensor lowers to a runtime Tensor::transpose that the
      // runtime guard rejects. A defined Var is covered by its sources, so this is
      // tested on producers and parameters, where the error can name them.
      std::string unpacked = UnpackedViewDescription(AsTensorTypeLike(value->GetType()));
      std::string producer;
      std::optional<ExprPtr> source;
      if (var) {
        // A Var with no source in this body is a parameter: a window, or a tensor
        // the caller passes in, whose runtime layout the guard checks (see
        // kAttrRequireContiguousOperands). A Graph parameter would come from
        // a CHIP caller instead, but a Graph holding this collective cannot be
        // compiled: its window operands gain CommCtx params, which
        // LegalizeGraphBoundary rejects. If that changes, trace the callers' args.
        if (unpacked.empty()) continue;
        producer = unpacked + "parameter '" + var->name_hint_ + "'";
      } else if (!unpacked.empty()) {
        auto call = As<Call>(value);
        producer = unpacked + (call ? call->op_->name_ : value->TypeName());
      } else {
        source = ProvenLayoutSource(value, &producer);
      }
      CHECK_SPAN(source.has_value(), span)
          << "CHIP " << op_name << ": " << role << " is derived from " << producer
          << ", which is not provably row-major. The kernel reads every operand as dense row-major, and a "
             "runtime check would decide per rank (see the LowerL2TensorCollectives pass docs). Pass a "
             "parameter or a freshly created tensor, or a slice that narrows only the leading dimension of a "
             "statically shaped tensor";
      if (*source) pending.push_back(*source);
    }
  }

  /// Allow-list step of CheckOperandIsRowMajor for a non-Var value. Returns
  /// nullopt (and names the producer) when the layout is not proven; nullptr for
  /// a fresh row-major allocation; otherwise the value whose layout this one
  /// shares (a view, writeback, or returned argument of it).
  [[nodiscard]] std::optional<ExprPtr> ProvenLayoutSource(const ExprPtr& value, std::string* producer) {
    // A tuple element of a kernel or submit result (`x, n = self.kernel(...)`,
    // `x, tid = pl.submit(...)`) is that result at the element's position.
    size_t result_index = 0;
    ExprPtr produced = value;
    if (auto item = As<TupleGetItemExpr>(value)) {
      result_index = static_cast<size_t>(item->index_);
      produced = item->tuple_;
      if (auto var = AsVarLike(produced)) {
        const auto& sources = Sources().sources;
        auto it = sources.find(var.get());
        produced = it != sources.end() && it->second.size() == 1 ? it->second[0] : nullptr;
      }
    }
    if (auto submit = As<Submit>(produced)) {
      *producer = "a submit of " + submit->op_->name_;
      return ReturnedArgument(submit->op_, submit->args_, result_index);
    }
    auto call = As<Call>(produced);
    *producer = call ? call->op_->name_ : value->TypeName();
    if (!call) return std::nullopt;
    if (IsOp(call->op_, "tensor.create")) return ExprPtr(nullptr);
    if (IsOp(call->op_, "tensor.reshape") || IsOp(call->op_, "tensor.view") ||
        IsOp(call->op_, "tensor.set_validshape") || IsOp(call->op_, "tensor.assemble")) {
      return call->args_[0];  // assemble writes back into, and returns, its target
    }
    if (IsOp(call->op_, "tensor.slice")) {
      return SliceKeepsRowMajor(call) ? std::optional<ExprPtr>(call->args_[0]) : std::nullopt;
    }
    if (IsCcuAllGather(call) || IsManagedCollective(call)) {
      auto target = ResultAliasedArgIndex(call);
      INTERNAL_CHECK_SPAN(target, call->span_) << "Managed collective must alias its target";
      return call->args_[*target];
    }
    return ReturnedArgument(call->op_, call->args_, result_index);
  }

  /// A kernel's result at @p result_index is the argument bound to the parameter
  /// the kernel writes back there. A TaskId or an unproven result has no source.
  [[nodiscard]] std::optional<ExprPtr> ReturnedArgument(const OpPtr& op, const std::vector<ExprPtr>& args,
                                                        size_t result_index) {
    auto gvar = As<GlobalVar>(op);
    auto callee = gvar ? program_->GetFunction(gvar->name_) : nullptr;
    if (!callee) return std::nullopt;
    // This pass runs after NormalizeReturnOrder, so the writeback map is read
    // straight off the callee's ReturnStmt.
    auto [it, inserted] = returned_params_.try_emplace(callee.get());
    if (inserted) it->second = return_lineage::ExplicitReturnedParamIndices(callee);
    const auto& returned = it->second;
    if (result_index >= returned.size()) return std::nullopt;
    const auto& param = returned[result_index];
    if (!param || *param >= args.size()) return std::nullopt;
    return args[*param];
  }

  /// The source index of the body as written, built on the first collective so
  /// a body without one never pays for it.
  const ValueSourceIndex& Sources() {
    if (!sources_) {
      sources_.emplace();
      sources_->VisitStmt(body_);
    }
    return *sources_;
  }

  std::map<std::string, FunctionPtr>* kernels_;
  StmtPtr body_;
  std::optional<ValueSourceIndex> sources_;
  ProgramPtr program_;
  /// Writeback map per callee, read once however many results trace into it.
  std::unordered_map<const Function*, std::vector<std::optional<size_t>>> returned_params_;
  /// Values already traced by CheckOperandIsRowMajor in this function. A trace
  /// that fails throws and aborts the pass, so every value left here is proven,
  /// and sharing the set across collectives makes the tracing O(N) per function
  /// (each value is walked once) rather than once per collective. It also stops
  /// the walk on loop-carried cycles.
  std::unordered_set<const Expr*> traced_;
};

/// Guard the pass' own postcondition: no managed collective survives in an
/// orchestration body this rail owns. A HOST orchestrator is exempt (it keeps
/// its own rail, LowerHostTensorCollectives, five passes later); an InCore body
/// is not checked at all, because the composite rail owns those and already ran
/// 26 passes earlier — re-reporting them here would blame the wrong pass.
///
/// This is the only check that answers "may this collective appear in this
/// body". The orchestration-reference verifier exempts this operator family —
/// a managed collective is an operator, not a function reference, so the
/// Program is not expected to define it — and deliberately answers nothing
/// beyond that. Without this check an unsupported collective would ride that
/// exemption all the way to codegen and surface as an unknown operator.
class ResidualCollectiveChecker : public IRVisitor {
 public:
  explicit ResidualCollectiveChecker(std::string func_name) : func_name_(std::move(func_name)) {}

 protected:
  void VisitExpr_(const CallPtr& op) override {
    if (op && IsManagedTensorCollective(op->op_)) {
      CHECK_SPAN(false, op->span_)
          << op->op_->name_ << " in function '" << func_name_
          << "' was not lowered. CHIP/L2 supports allreduce, all_to_all, all_to_all_v, indexed_all_to_all_v "
             "and CCU allgather. Write other collectives in a HOST orchestrator or InCore function";
    }
    IRVisitor::VisitExpr_(op);
  }

 private:
  std::string func_name_;
};

/// Orchestration bodies this rail is responsible for: every orchestration-like
/// function except a HOST orchestrator, which defers to
/// LowerHostTensorCollectives and so still holds unlowered collectives here by
/// design.
[[nodiscard]] bool OwnsResidualCheck(const FunctionPtr& func) {
  if (!func || !func->role_.has_value() || *func->role_ != Role::Orchestrator) return false;
  return !func->level_.has_value() || *func->level_ != Level::HOST;
}

void CheckNoResidualCollective(const ProgramPtr& program) {
  for (const auto& [gvar, func] : program->functions_) {
    (void)gvar;
    if (!OwnsResidualCheck(func)) continue;
    ResidualCollectiveChecker checker(func->name_);
    checker.VisitStmt(func->body_);
  }
}

ProgramPtr TransformProgram(const ProgramPtr& program) {
  std::map<std::string, FunctionPtr> kernels;
  std::map<GlobalVarPtr, FunctionPtr, GlobalVarPtrLess> new_functions;
  bool modified = false;
  lower_l2::CollectiveContext context;
  context.VisitProgram(program);
  for (const auto& [gvar, func] : program->functions_) {
    if (!IsChipOrch(func)) {
      new_functions[gvar] = func;
      continue;
    }
    LowerL2TensorCollectivesMutator mutator(context, &kernels, func->body_, program);
    auto new_func = mutator.VisitFunction(func);
    new_functions[gvar] = new_func;
    if (new_func.get() != func.get()) modified = true;
  }
  if (!modified) {
    auto result = LowerCcuCollectives(program);
    CheckNoResidualCollective(result);
    return result;
  }

  for (auto& [name, kernel] : kernels) {
    auto gvar = std::make_shared<GlobalVar>(name);
    CHECK(new_functions.find(gvar) == new_functions.end())
        << "LowerL2TensorCollectives: synthesized builtin kernel name '" << name
        << "' collides with an existing function";
    new_functions[gvar] = kernel;
  }

  auto result = LowerCcuCollectives(
      std::make_shared<Program>(std::move(new_functions), program->name_, program->span_));
  CheckNoResidualCollective(result);
  return result;
}

}  // namespace

namespace pass {

Pass LowerL2TensorCollectives() {
  return CreateProgramPass(TransformProgram, "LowerL2TensorCollectives", kLowerL2TensorCollectivesProperties);
}

}  // namespace pass

}  // namespace ir
}  // namespace pypto
