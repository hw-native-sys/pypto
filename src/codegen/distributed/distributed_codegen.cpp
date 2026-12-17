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

#include "pypto/codegen/distributed/distributed_codegen.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/codegen/codegen_preconditions.h"
#include "pypto/codegen/distributed/comm_layout.h"
#include "pypto/codegen/distributed/distributed_op_registry.h"
#include "pypto/codegen/orchestration/orchestration_codegen.h"
#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/core/python_string.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/ccu_collective_utils.h"
#include "pypto/ir/transforms/utils/external_window.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/transforms/utils/window_view_utils.h"
#include "pypto/ir/type.h"
#include "task_interface/data_type.h"

namespace pypto {
namespace codegen {

// Handle naming for generated communication domains. The
// MaterializeCommDomainScopes pass sets each scope's name_hint_ to
// "comm_d<n>" (n = declaration order); codegen prepends "__" to derive the
// Python handle var (`__comm_d<n>`). The handle var and the simpler-side
// ``name=`` argument differ by the leading "__" so the Python identifier
// is name-mangling-friendly while ``name=`` stays a stable runtime tag.
namespace {
constexpr const char kCommDomainHandlePrefix[] = "__";

std::string HandleVarForScope(const ir::CommDomainScopeStmtPtr& scope) {
  return std::string(kCommDomainHandlePrefix) + scope->name_hint_;
}

std::string BuiltinEntrySymbol(const std::string& variant) {
  std::string result = variant;
  for (auto& c : result) {
    if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_') {
      c = '_';
    }
  }
  return result;
}

bool IsCommunicationType(const ir::TypePtr& type) {
  return ir::IsA<ir::DistributedTensorType>(type) || ir::IsA<ir::CommCtxType>(type) ||
         ir::IsA<ir::AsyncSessionType>(type) || ir::IsA<ir::AsyncEventType>(type);
}

// Count all dispatch sites in the HOST callback, and inspect each reachable
// device body at most once for peer effects. Group completion merges outgoing
// edges as well as incoming ones. In addition, a ready group reserves every
// target lane, so even a compute group can strand a notifier in a mixed run.
// In a callback with potential peer effects, allow only the sole dispatch
// site in a rank loop that cannot be revisited by an enclosing loop.
class RankDispatchAnalysis final : public ir::IRVisitor {
 public:
  explicit RankDispatchAnalysis(const ir::ProgramPtr& program) : program_(program) {}

  [[nodiscard]] bool RequiresIsolation() const { return has_peer_work_; }
  [[nodiscard]] bool MayMixRankDispatches() const { return has_loop_dispatch_ && !has_peer_work_; }
  [[nodiscard]] const ir::ForStmt* IsolatedRankLoop() const { return isolated_rank_loop_; }

 protected:
  void VisitLoopStmt_(const ir::LoopStmtPtr& op) override {
    if (!in_host_) {
      IRVisitor::VisitLoopStmt_(op);
      return;
    }
    if (++loop_depth_ == 1) rank_loop_ = ir::As<ir::ForStmt>(op).get();
    IRVisitor::VisitLoopStmt_(op);
    if (--loop_depth_ == 0) rank_loop_ = nullptr;
  }

  void VisitExpr_(const ir::CallPtr& op) override {
    AnalyzeCall(op);
    IRVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const ir::SubmitPtr& op) override {
    AnalyzeCall(op);
    IRVisitor::VisitExpr_(op);
  }

  void VisitStmt_(const ir::InlineStmtPtr&) override {
    // Opaque code gives no proof that it can complete independently.
    if (in_host_) RecordDispatch();
    has_peer_work_ = true;
  }

 private:
  void RecordDispatch() {
    has_loop_dispatch_ = has_loop_dispatch_ || loop_depth_ > 0;
    isolated_rank_loop_ = ++dispatch_count_ == 1 && loop_depth_ == 1 ? rank_loop_ : nullptr;
  }

  template <typename CallLike>
  void AnalyzeCall(const std::shared_ptr<const CallLike>& call) {
    const auto global = std::dynamic_pointer_cast<const ir::GlobalVar>(call->op_);
    const auto& name = call->op_->name_;
    const bool builtin_dispatch = name.rfind("builtin.tensor.", 0) == 0 || name.rfind("dist.", 0) == 0;
    if (in_host_) {
      if (!global && !builtin_dispatch) return;
      RecordDispatch();
    }
    if (has_peer_work_) return;
    if (builtin_dispatch || name.rfind("pld.", 0) == 0 || call->HasAttr(ir::kAttrCcuBindings) ||
        call->HasAttr(ir::kAttrCcuBindingsByWorker) ||
        std::any_of(call->args_.begin(), call->args_.end(),
                    [](const auto& arg) { return IsCommunicationType(arg->GetType()); })) {
      has_peer_work_ = true;
    } else if (global) {
      VisitCallee(program_->GetFunction(global->name_));
    }
  }

  void VisitCallee(const ir::FunctionPtr& callee) {
    if (!callee || !callee->body_ || (in_host_ && callee->level_ != ir::Level::CHIP) ||
        callee->func_type_ == ir::FunctionType::CCU || callee->HasAttr(ir::kAttrExternalSource) ||
        callee->HasAttr(ir::kAttrBuiltinTemplateDir) ||
        std::any_of(callee->params_.begin(), callee->params_.end(),
                    [](const auto& param) { return IsCommunicationType(param->GetType()); })) {
      has_peer_work_ = true;
    } else if (visited_callees_.insert(callee.get()).second) {
      const bool was_host = std::exchange(in_host_, false);
      VisitStmt(callee->body_);
      in_host_ = was_host;
    }
  }

  const ir::ProgramPtr& program_;
  std::unordered_set<const ir::Function*> visited_callees_;
  const ir::ForStmt* rank_loop_{nullptr};
  const ir::ForStmt* isolated_rank_loop_{nullptr};
  size_t loop_depth_{0};
  size_t dispatch_count_{0};
  bool in_host_{true};
  bool has_peer_work_{false};
  bool has_loop_dispatch_{false};
};

void ValidateWindowParam(const ir::DistributedTensorType& type, const ir::VarPtr& param) {
  auto offset = type.memref_ ? ir::As<ir::ConstInt>(type.memref_.value()->byte_offset_) : nullptr;
  const auto& view = type.tensor_view_;
  const auto rank = type.shape_.size();
  CHECK_SPAN(rank > 0 && rank <= MAX_TENSOR_DIMS && type.dtype_.GetBit() >= 8 &&
                 (!type.memref_ || (offset && offset->value_ == 0)) &&
                 (!view || (view->layout == ir::TensorLayout::ND && view->pad == ir::PadValue::null &&
                            (view->stride.empty() || view->stride.size() == rank) &&
                            (view->valid_shape.empty() || view->valid_shape.size() == rank))),
             param->span_)
      << "External DistributedTensor requires a contiguous ND view from the buffer start";
  (void)DistributedCodegen::DataTypeToSimplerEnum(type.dtype_);
  int64_t stride = 1;
  for (size_t i = rank; i-- > 0;) {
    const auto dim = ir::As<ir::ConstInt>(type.shape_[i]);
    CHECK_SPAN(dim && dim->value_ > 0, param->span_)
        << "External DistributedTensor requires a positive static shape";
    CHECK_SPAN(
        dim->value_ <= std::numeric_limits<uint32_t>::max() && stride <= std::numeric_limits<uint32_t>::max(),
        param->span_)
        << "External window shape and strides must fit uint32";
    if (view && !view->stride.empty()) {
      auto actual = ir::As<ir::ConstInt>(view->stride[i]);
      CHECK_SPAN(actual && actual->value_ == stride, param->span_)
          << "External DistributedTensor must be contiguous";
    }
    if (view && !view->valid_shape.empty()) {
      auto valid = ir::As<ir::ConstInt>(view->valid_shape[i]);
      CHECK_SPAN(valid && valid->value_ == dim->value_, param->span_)
          << "External window requires the full valid shape";
    }
    CHECK_SPAN(dim->value_ <= std::numeric_limits<int64_t>::max() / stride, param->span_)
        << "External window shape exceeds the descriptor size limit";
    stride *= dim->value_;
  }
}

}  // namespace

// ========================================================================
// Public API
// ========================================================================

std::string DistributedCodegen::Generate(const ir::ProgramPtr& program,
                                         const std::map<std::string, OrchestrationResult>& chip_results) {
  CHECK(program != nullptr) << "Cannot generate code for null program";
  VerifyDistributedCodegenPreconditions(program);
  // Share recursive HOST return maps across all CHIP entries in this immutable
  // program. RAII clears the cache on normal return and exception unwinding.
  ir::return_lineage::ScopedTraceCache return_cache(/*require_terminal_returns=*/true);

  program_ = program;
  emitter_.Clear();
  workers_.clear();
  orchestrators_.clear();
  entry_func_ = nullptr;
  all_funcs_.clear();
  used_levels_.clear();
  hoisted_allocs_.clear();
  host_orch_body_after_hoist_ = false;
  host_orch_var_defs_.clear();
  unwrap_hoisted_var_refs_ = false;
  tuple_element_tensors_.clear();
  returned_param_indices_.clear();
  rank_wire_args_.clear();
  chip_group_args_.clear();
  tuple_element_task_handles_.clear();
  emitted_builtin_variants_.clear();
  builtin_next_level_specs_.clear();

  comm_domain_stack_.clear();

  ccu_definitions_.clear();
  ccu_binding_tables_.clear();
  ccu_tables_after_registration_.clear();
  allocation_domains_.clear();
  // Consume the actual CHIP codegen table. Reconstructing IDs from another IR
  // scan can disagree with dispatch order or include kernels not packaged.
  for (const auto& [callable, result] : chip_results) {
    for (const auto& module : result.ccu_modules) {
      for (const auto& wrapper : module.wrappers) {
        auto call = ir::CcuWrapperCall(program->GetFunction(wrapper), program);
        INTERNAL_CHECK(call) << "CCU module must name an AIV submission wrapper";
        ccu_definitions_.emplace(std::make_pair(callable, call->op_->name_), module.ccu_id);
      }
    }
  }
  ClassifyFunctions();
  CHECK(!workers_.empty() || !orchestrators_.empty())
      << "Program has no distributed functions (no functions with level/role metadata)";

  EmitImports();
  emitter_.EmitLine("");

  // Emit the highest-level orchestrator as the entry function.
  // In an L3 program, this is the HOST Orchestrator.
  if (!orchestrators_.empty()) {
    // Use the orchestrator with the highest level as the entry
    ir::FunctionPtr best_orch = orchestrators_.begin()->second;
    int best_level = 0;
    for (const auto& [name, func] : orchestrators_) {
      if (func->level_.has_value()) {
        int level = ir::LevelToLinquLevel(*func->level_);
        if (level > best_level) {
          best_level = level;
          best_orch = func;
        }
      }
    }
    // HOST-or-above orchestrator (Linqu level >= 3): split tensor.create
    // allocations into a pre-init `_alloc_intermediates(tensors)` function so
    // the simpler runtime can establish POSIX shared memory before fork.
    const bool is_host_orch =
        best_orch->level_.has_value() &&
        ir::LevelToLinquLevel(*best_orch->level_) >= 3;  // NOLINT(bugprone-unchecked-optional-access)
    if (is_host_orch) {
      CollectHostOrchHoistableAllocs(best_orch);
      EmitAllocIntermediatesFunction(best_orch);
      host_orch_body_after_hoist_ = true;
      EmitFunction(best_orch);
      host_orch_body_after_hoist_ = false;
      hoisted_allocs_.clear();
    } else {
      EmitFunction(best_orch);
    }
    EmitEntryMarker(best_orch->name_);
  } else if (entry_func_) {
    EmitEntryFunction();
    EmitEntryMarker("entry");
  }

  return emitter_.GetCode();
}

ir::CommDomainScopeStmtPtr DistributedCodegen::ScopeForWindowBuffer(const ir::WindowBufferPtr& wb) const {
  // Inner-to-outer scan: a WindowBuffer is always carved out of exactly one
  // scope's window, but if (future work) the same WindowBuffer were ever
  // shared across nested scopes the innermost wins (which matches the
  // codegen handle the dispatch is lexically inside).
  for (auto it = comm_domain_stack_.rbegin(); it != comm_domain_stack_.rend(); ++it) {
    for (const auto& slot : (*it)->slots_) {
      if (slot.get() == wb.get()) return *it;
    }
  }
  INTERNAL_CHECK(false) << "WindowBuffer '" << wb->name_hint_
                        << "' is not a slot of any open CommDomainScopeStmt "
                           "(MaterializeCommDomainScopes pass must run before DistributedCodegen, and the "
                           "dispatch must lexically sit inside its enclosing comm-domain scope)";
  return nullptr;  // unreachable
}

bool DistributedCodegen::MarkBuiltinEmitted(const std::string& variant) {
  return emitted_builtin_variants_.insert(variant).second;
}

std::string DistributedCodegen::NextTaskArgsVar() { return "_ta_" + std::to_string(task_args_counter_++); }

void DistributedCodegen::RecordBuiltinNextLevel(const ir::CallPtr& call, const std::string& variant,
                                                std::map<std::string, std::string> template_vars) {
  INTERNAL_CHECK(call && call->op_) << "Internal error: builtin next-level record needs a valid Call";
  const auto& op_name = call->op_->name_;
  const auto& entry = ir::OpRegistry::GetInstance().GetEntry(op_name);
  const auto& template_dir = entry.GetTemplateDir();
  INTERNAL_CHECK_SPAN(template_dir.has_value(), call->span_)
      << "Internal error: builtin op '" << op_name << "' must declare template_dir";

  BuiltinNextLevelSpec spec;
  spec.op_name = op_name;
  spec.variant = variant;
  spec.entry_symbol = BuiltinEntrySymbol(variant);
  spec.template_dir = template_dir.value();  // NOLINT(bugprone-unchecked-optional-access)
  spec.template_vars = std::move(template_vars);
  builtin_next_level_specs_.push_back(std::move(spec));
}

std::string DistributedCodegen::GetCommDomainHandleVar(const ir::WindowBufferPtr& wb) const {
  return HandleVarForScope(ScopeForWindowBuffer(wb));
}

// ========================================================================
// Function classification
// ========================================================================

void DistributedCodegen::ClassifyFunctions() {
  for (const auto& [gvar, func] : program_->functions_) {
    all_funcs_[func->name_] = func;

    if (!func->level_.has_value() && !func->role_.has_value()) {
      // Functions without level/role: chip-level functions (Orchestration, InCore, etc.)
      // or a true entry function (Opaque with no level/role).
      // Only treat Opaque functions as entry; chip functions are ignored by distributed codegen.
      if (func->func_type_ == ir::FunctionType::Opaque) {
        entry_func_ = func;
      }
      continue;
    }

    if (func->role_.has_value() && *func->role_ == ir::Role::Orchestrator) {
      orchestrators_[func->name_] = func;
    } else {
      // Explicit Worker role or level-only (no role) — treat as worker
      workers_[func->name_] = func;
    }

    if (func->level_.has_value()) {
      used_levels_.insert(ir::LevelToLinquLevel(*func->level_));
    }
  }
}

// ========================================================================
// Topological sort: callees before callers
// ========================================================================

std::vector<ir::FunctionPtr> DistributedCodegen::SortFunctionsByRoleAndLevel() const {
  std::vector<ir::FunctionPtr> funcs;
  for (const auto& [name, func] : all_funcs_) {
    if (func != entry_func_) {
      funcs.push_back(func);
    }
  }

  std::sort(funcs.begin(), funcs.end(), [](const ir::FunctionPtr& a, const ir::FunctionPtr& b) {
    bool a_sub_worker = a->role_.has_value() && *a->role_ == ir::Role::SubWorker;
    bool b_sub_worker = b->role_.has_value() && *b->role_ == ir::Role::SubWorker;
    if (a_sub_worker != b_sub_worker) return a_sub_worker;

    int a_level = a->level_.has_value() ? ir::LevelToLinquLevel(*a->level_) : 0;
    int b_level = b->level_.has_value() ? ir::LevelToLinquLevel(*b->level_) : 0;
    if (a_level != b_level) return a_level < b_level;

    return a->name_ < b->name_;
  });

  return funcs;
}

// ========================================================================
// Code structure emission
// ========================================================================

void DistributedCodegen::EmitImports() {
  emitter_.EmitLine("import torch");
  emitter_.EmitLine("from pypto.runtime.distributed_args import read_host_scalar");
  // ``DataType`` is used when a comm-domain Buffer constructs its address-free
  // wire Tensor view.
  // ``CommBufferSpec`` is the spec list passed to ``orch.get_or_allocate_domain``
  // inside host_orch when the program declares at least one comm domain;
  // harmless to import for comm-less L3 programs.
  emitter_.EmitLine(
      "from simpler.task_interface import "
      "CallConfig, CommBufferSpec, DataType, TaskArgs, TensorArgType");
  emitter_.EmitLine("from pypto.runtime.tensor_arg import make_tensor_arg, check_window_capacity");
  // ``_submit_chip`` resolves a comm-less dispatch's chip and namespaces the
  // per-dispatch DFX ``output_prefix`` (``<base>/rank{worker}/d{k}``); the
  // namespacing half is a no-op when DFX is off.
  emitter_.EmitLine("from pypto.runtime.distributed_runner import add_chip_tensor_arg, _submit_chip");
  emitter_.EmitLine(
      "from pypto.runtime.distributed_runner import _can_group_chip_dispatch, _submit_chip_group");
  emitter_.EmitLine("from pypto.runtime.distributed_runner import prepare_rank_column");
}

void DistributedCodegen::EmitExternalWindowArgs(const ir::FunctionPtr& func) {
  emitter_.EmitLine("from pypto.runtime.distributed_args import decode_domain_ref");
  emitter_.EmitLine("__run_domains = {}");
  size_t scalar_offset = 0;
  std::vector<size_t> windows;
  for (size_t i = 0; i < func->params_.size(); ++i) {
    const auto& param = func->params_[i];
    const auto type = param->GetType();
    if (ir::IsA<ir::CommCtxType>(type)) break;
    const auto name = SanitizeName(param->name_hint_);
    if (ir::IsA<ir::DistributedTensorType>(type)) {
      windows.push_back(i);
      emitter_.EmitLine("__index_" + std::to_string(i) + " = _args.scalar(" +
                        std::to_string(scalar_offset++) + ")");
    } else if (ir::IsA<ir::ScalarType>(type)) {
      // Preserve the typed host value for Python control flow. TaskArgs.scalar() exposes raw uint64 bits.
      ++scalar_offset;
      emitter_.EmitLine(name + " = tensors[" + QuotePythonString(param->name_hint_) + "]");
    } else {
      CHECK_SPAN(ir::IsA<ir::TensorType>(type), param->span_) << "Unsupported HOST entry parameter";
      if (name != param->name_hint_) {
        emitter_.EmitLine("tensors[" + QuotePythonString(name) + "] = tensors[" +
                          QuotePythonString(param->name_hint_) + "]");
      }
    }
  }

  // The CommCtx suffix has one three-scalar domain reference for each window, in declaration order.
  for (const auto i : windows) {
    const auto id = std::to_string(i);
    const auto ref = "__ref_" + id;
    const auto domain = "__domain_" + id;
    const auto index = "__index_" + id;
    const auto slot = "__slot_" + id;
    emitter_.EmitLine(ref + " = decode_domain_ref(_args, " + std::to_string(scalar_offset) + ")");
    scalar_offset += 3;
    emitter_.EmitLine("if " + ref + " not in __run_domains:");
    emitter_.EmitLine("    __run_domains[" + ref + "] = orch.get_domain(" + ref + ")");
    emitter_.EmitLine(domain + " = __run_domains[" + ref + "]");
    emitter_.EmitLine(slot + " = " + domain + ".buffers[" + index + "].name");
  }
}

void DistributedCodegen::EmitExternalWindowCapacityCheck(size_t i, const ir::DistributedTensorTypePtr& type) {
  const auto id = std::to_string(i);
  emitter_.EmitLine("check_window_capacity(name=__slot_" + id + ", shapes=" + FormatShapeTuple(type->shape_) +
                    ", element_bytes=" + std::to_string(type->dtype_.GetByte()) + ", slot_nbytes=__domain_" +
                    id + ".buffers[__index_" + id + "].count)");
}

void DistributedCodegen::EmitFunction(const ir::FunctionPtr& func) {
  window_source_keys_.clear();
  requires_host_domain_ = false;
  requires_sdma_ = false;
  has_internal_domains_ = false;
  task_args_counter_ = 0;
  current_func_ = func;
  bool track_chip_singles = false;
  if (func->level_ == ir::Level::HOST && func->body_) {
    RankDispatchAnalysis analysis(program_);
    analysis.VisitStmt(func->body_);
    rank_groups_require_isolation_ = analysis.RequiresIsolation();
    isolated_rank_loop_ = analysis.IsolatedRankLoop();
    track_chip_singles = analysis.MayMixRankDispatches();
  }

  bool is_sub_worker = func->role_.has_value() && *func->role_ == ir::Role::SubWorker;
  is_worker_context_ = is_sub_worker;

  external_windows_.clear();
  const bool external =
      std::any_of(func->params_.begin(), func->params_.end(),
                  [](const auto& param) { return ir::IsA<ir::DistributedTensorType>(param->GetType()); }) &&
      func->level_ == ir::Level::HOST;
  if (external) {
    auto analysis = ir::AnalyzeExternalWindows(program_, func);
    external_windows_ = std::move(analysis.parameter_indices);
    std::ostringstream requirements;
    requirements << "{";
    for (size_t i = 0; i < func->params_.size(); ++i) {
      const auto& param = func->params_[i];
      auto dist = ir::As<ir::DistributedTensorType>(param->GetType());
      if (!dist) continue;
      ValidateWindowParam(*dist, param);
      const auto& use = analysis.uses.at(i);
      requirements << i << ":(" << (use.all_workers ? "True" : "False") << ",(";
      for (auto worker : use.workers) requirements << worker << ",";
      requirements << ")," << (use.uses_urma ? "'urma'" : use.uses_mapped_peer ? "'mapped'" : "None") << "),";
    }
    emitter_.EmitLine("_PYPTO_WINDOW_REQUIREMENTS = " + requirements.str() + "}");
  }

  // Build function signature
  // Orchestrators: def func(orch, _args, config, *, tensors, callables, sub_ids, _keep, world_size):
  // HOST entries pass the program namespace and retention policy to Simpler.
  // SubWorkers are not emitted as Python functions (they run on device or as registered callables)
  if (is_sub_worker) {
    is_worker_context_ = false;
    return;
  }

  // ``world_size`` is always present in the signature; the runner fills it
  // with ``len(DistributedConfig.device_ids)``. ``pld.system.world_size()``
  // lowers to a bare reference to this kwarg.
  std::ostringstream sig;
  sig << "def " << func->name_ << "(orch, _args, config, *, tensors, callables, sub_ids, _keep, world_size";
  const bool is_host = ir::LevelToLinquLevel(func->level_.value_or(ir::Level::AIV)) >= 3;
  if (is_host) {
    sig << ", _window_sources=None, domain_prefix='', persistent=True";
  }
  sig << "):";
  emitter_.EmitLine(sig.str());
  emitter_.IncreaseIndent();

  // Register parameter names and emit local bindings for scalar-like params.
  // All orchestrator parameters live in the tensors dict; tensor params are
  // referenced via tensors["name"] at call sites, but scalar params (e.g.
  // pl.Scalar[pl.BOOL]) may appear in bare-name contexts such as ``if``
  // conditions.  Emitting ``name = tensors["name"]`` at the top of the
  // function body ensures the bare name resolves correctly.
  ReserveLocalNames(func);
  if (is_host) {
    // Scalar and shape bindings may shadow the caller's domain options.
    auto preserve_option = [this](const std::string& name) {
      auto local = name;
      while (!local_names_.insert(local).second) local += "_";
      if (local != name) emitter_.EmitLine(local + " = " + name);
      return local;
    };
    domain_prefix_var_ = preserve_option("domain_prefix");
    persistent_var_ = preserve_option("persistent");
  }
  if (external) {
    EmitExternalWindowArgs(func);
  } else {
    EmitScalarBindings(func);
  }

  // For HOST orchestrators, pre-collect AssignStmt defs so the upcoming
  // ``VisitStmt_(CommDomainScopeStmtPtr)`` can unwrap CSE / SSA-hoisted
  // scalar temps (e.g. ``t = pld.system.world_size()``) when lowering each
  // slot's ``size_`` expression — the domain specification
  // line is emitted before the rest of the body, so those temps are not
  // yet bound in the emitted Python at that point. Chip-level orchestrators
  // don't own comm allocations and skip this step.
  if (is_host) {
    CollectHostOrchVarDefs(func);
    // Recover pl.dynamic() shape dims into local bindings before the body walk
    // so per-rank host slices that reference a dynamic dim resolve at runtime
    // instead of raising NameError (#1873). Bindings are emitted at the top of
    // the function body (ahead of the comm-domain ``with`` / for-loop), so they
    // are visible everywhere below — Python ``with`` / ``for`` do not open a
    // new scope.
    EmitHostOrchDynamicDimBindings(func);
    // Earlier individual CHIP writes can be overtaken by a group on the
    // same worker. Start fresh even when an external caller runs this entry.
    emitter_.EmitLine(std::string("orch._pypto_chip_singles = ") + (track_chip_singles ? "{}" : "None"));
  }

  // Emit body. The host_orch body is wrapped by MaterializeCommDomainScopes
  // in a chain of CommDomainScopeStmts (one per comm domain); the override
  // of VisitStmt_(CommDomainScopeStmtPtr) below emits the
  // domain acquisition and pushes the scope onto
  // ``comm_domain_stack_`` so EmitCallToWorker can route each
  // DistributedTensor arg to the matching ``__comm_d<n>`` handle.
  if (func->body_) {
    VisitStmt(func->body_);
  }

  emitter_.DecreaseIndent();
  if (external) {
    emitter_.EmitLine(func->name_ + "._window_requirements = _PYPTO_WINDOW_REQUIREMENTS");
  }
  if (requires_host_domain_) emitter_.EmitLine(func->name_ + "._requires_host_domain = True");
  if (requires_sdma_) emitter_.EmitLine(func->name_ + "._requires_sdma = True");
  if (has_internal_domains_) emitter_.EmitLine(func->name_ + "._has_internal_domains = True");
  // Validate runtime bindings before Worker initialization without opening files
  // during compilation or serializing process-local handles into the artifact.
  if (!window_source_keys_.empty()) {
    std::ostringstream keys;
    keys << func->name_ << "._window_source_keys = (";
    for (const auto& key : window_source_keys_) keys << QuotePythonString(key) << ",";
    keys << ")";
    emitter_.EmitLine(keys.str());
  }
  emitter_.EmitLine("");
  is_worker_context_ = false;
}

namespace {

class HostOrchVarDefCollector : public ir::IRVisitor {
 public:
  explicit HostOrchVarDefCollector(std::unordered_map<const ir::Var*, ir::ExprPtr>& defs) : defs_(defs) {}

  void VisitStmt_(const ir::AssignStmtPtr& op) override {
    if (auto var = ir::As<ir::Var>(op->var_)) {
      defs_[var.get()] = op->value_;
      if (auto call = ir::As<ir::Call>(op->value_); ir::IsOp(call, "pld.system.register_ccu")) {
        if (auto worker = ir::As<ir::ConstInt>(call->GetAttr<ir::ExprPtr>(ir::kAttrWorker))) {
          registrations.emplace(var.get(), Registration{worker->value_, registrations.size()});
        }
      }
    }
    IRVisitor::VisitStmt_(op);
  }

  void VisitExpr_(const ir::CallPtr& op) override {
    CollectBindingTable(op);
    IRVisitor::VisitExpr_(op);
  }
  void VisitExpr_(const ir::SubmitPtr& op) override {
    CollectBindingTable(op);
    IRVisitor::VisitExpr_(op);
  }

  struct Registration {
    int64_t worker;
    size_t order;
  };
  std::unordered_map<const ir::Var*, Registration> registrations;
  std::vector<std::vector<ir::VarPtr>> binding_tables;

 private:
  template <typename T>
  void CollectBindingTable(const T& op) {
    if (op->HasAttr(ir::kAttrCcuBindingsByWorker)) {
      binding_tables.push_back(op->template GetAttr<std::vector<ir::VarPtr>>(ir::kAttrCcuBindingsByWorker));
    }
  }

  std::unordered_map<const ir::Var*, ir::ExprPtr>& defs_;
};

}  // namespace

void DistributedCodegen::CollectHostOrchVarDefs(const ir::FunctionPtr& func) {
  host_orch_var_defs_.clear();
  if (!func->body_) return;
  HostOrchVarDefCollector collector(host_orch_var_defs_);
  collector.VisitStmt(func->body_);

  // Place each table immediately after its last registration. All handles are then live
  // in the owning domains, and repeated dispatches can share it across rank loops.
  for (const auto& bindings : collector.binding_tables) {
    if (ccu_binding_tables_.count(bindings)) continue;
    INTERNAL_CHECK(!bindings.empty()) << "Empty worker-indexed CCU binding table";
    std::map<int64_t, std::vector<ir::VarPtr>> rows;
    const ir::Var* last = nullptr;
    size_t last_order = 0;
    for (const auto& reg : bindings) {
      const auto it = collector.registrations.find(reg.get());
      INTERNAL_CHECK_SPAN(it != collector.registrations.end(), reg->span_)
          << "CCU binding table requires a direct registration with a constant worker";
      rows[it->second.worker].push_back(reg);
      if (it->second.order >= last_order) {
        last = reg.get();
        last_order = it->second.order;
      }
    }
    std::string name = "__ccu_bindings_" + std::to_string(ccu_binding_tables_.size());
    while (!local_names_.insert(name).second) name += "_";
    ccu_binding_tables_.emplace(bindings, name);
    auto& lines = ccu_tables_after_registration_[last];
    lines.push_back(name + " = {");
    for (const auto& [worker, regs] : rows) {
      lines.push_back("    " + std::to_string(worker) + ": " + FormatCcuBindings(regs) + ",");
    }
    lines.emplace_back("}");
  }
}

std::string DistributedCodegen::FormatCcuBindings(const std::vector<ir::VarPtr>& regs) const {
  std::string row = "[";
  for (const auto& reg : regs) {
    INTERNAL_CHECK_SPAN(ir::IsA<ir::CcuRegistrationType>(reg->GetType()), reg->span_)
        << "CCU binding must reference a HOST registration";
    if (row.size() > 1) row += ", ";
    row += GetVarName(reg);
  }
  return row + "]";
}

namespace {

// Extract a constant int from a tensor-shape sub-expression, or nullopt.
std::optional<int64_t> ConstIntFromShapeExpr(const ir::ExprPtr& expr) {
  if (auto ci = ir::As<ir::ConstInt>(expr)) return ci->value_;
  return std::nullopt;
}

// True iff ``v`` is the Var ``target``. Raw pointer identity is sound: the IR
// holds the canonical shared_ptr graph, so each Var has exactly one address
// (matching ``CollectVarsFromShapeExpr``'s own ``Var*`` dedup).
bool IsTargetVar(const ir::ExprPtr& v, const ir::VarPtr& target) {
  auto var = ir::As<ir::Var>(v);
  return var && var.get() == target.get();
}

}  // namespace

std::string DistributedCodegen::InvertShapeDimForVar(const ir::ExprPtr& dim_expr,
                                                     const ir::VarPtr& target_var,
                                                     const std::string& shape_access) const {
  // Bare var: shape == var  ->  var = shape_access.
  if (IsTargetVar(dim_expr, target_var)) return shape_access;

  // Add: shape == var + c (either operand order)  ->  var = (shape - c).
  if (auto add = ir::As<ir::Add>(dim_expr)) {
    if (IsTargetVar(add->left_, target_var)) {
      if (auto c = ConstIntFromShapeExpr(add->right_)) {
        return "(" + shape_access + " - " + std::to_string(*c) + ")";
      }
    }
    if (IsTargetVar(add->right_, target_var)) {
      if (auto c = ConstIntFromShapeExpr(add->left_)) {
        return "(" + shape_access + " - " + std::to_string(*c) + ")";
      }
    }
    return "";
  }

  // Sub: shape == var - c  ->  var = (shape + c);
  //      shape == c - var  ->  var = (c - shape).
  if (auto sub = ir::As<ir::Sub>(dim_expr)) {
    if (IsTargetVar(sub->left_, target_var)) {
      if (auto c = ConstIntFromShapeExpr(sub->right_)) {
        return "(" + shape_access + " + " + std::to_string(*c) + ")";
      }
    }
    if (IsTargetVar(sub->right_, target_var)) {
      if (auto c = ConstIntFromShapeExpr(sub->left_)) {
        return "(" + std::to_string(*c) + " - " + shape_access + ")";
      }
    }
    return "";
  }

  // Mul is commutative: shape == var * c (either order)  ->  var = (shape // c).
  // Integer ``//`` (not ``/``) keeps the recovered dim int-typed for slice
  // bounds. ``c == 0`` is rejected (non-invertible).
  if (auto mul = ir::As<ir::Mul>(dim_expr)) {
    if (IsTargetVar(mul->left_, target_var)) {
      if (auto c = ConstIntFromShapeExpr(mul->right_); c && *c != 0) {
        return "(" + shape_access + " // " + std::to_string(*c) + ")";
      }
    }
    if (IsTargetVar(mul->right_, target_var)) {
      if (auto c = ConstIntFromShapeExpr(mul->left_); c && *c != 0) {
        return "(" + shape_access + " // " + std::to_string(*c) + ")";
      }
    }
    return "";
  }

  // FloorDiv is non-commutative: only shape == var // c inverts (to
  // var = shape * c). ``c // var`` is not uniquely invertible against a runtime
  // shape, so ``(c, var)`` is rejected.
  if (auto fdiv = ir::As<ir::FloorDiv>(dim_expr)) {
    if (IsTargetVar(fdiv->left_, target_var)) {
      if (auto c = ConstIntFromShapeExpr(fdiv->right_); c && *c != 0) {
        return "(" + shape_access + " * " + std::to_string(*c) + ")";
      }
    }
    return "";
  }

  return "";
}

void DistributedCodegen::EmitHostOrchDynamicDimBindings(const ir::FunctionPtr& func) {
  // Per-param/dim walk delegates to ``CollectVarsFromShapeExpr`` -- the same C++
  // helper that drives the trailing ``%argN: index`` params on the device
  // ``func.func`` signature -- so host-side dim recovery stays in lockstep with
  // the compiled kernel by construction.
  struct DimSource {
    ir::VarPtr var;
    std::string param_name;  // already SanitizeName-d
    int dim_idx;
    ir::ExprPtr expr;
  };

  // First-seen order + best (invertible-preferred) source per canonical Var*.
  std::vector<const ir::Var*> dyn_var_order;
  std::unordered_map<const ir::Var*, DimSource> dyn_var_best;

  for (const auto& param : func->params_) {
    auto tensor_type = ir::AsTensorTypeLike(param->GetType());
    if (!tensor_type) continue;
    const std::string param_name = SanitizeName(param->name_hint_);
    for (size_t dim_idx = 0; dim_idx < tensor_type->shape_.size(); ++dim_idx) {
      const auto& dim = tensor_type->shape_[dim_idx];
      for (const auto& dyn_var : CollectVarsFromShapeExpr(dim)) {
        const ir::Var* key = dyn_var.get();
        auto it = dyn_var_best.find(key);
        if (it == dyn_var_best.end()) {
          dyn_var_order.push_back(key);
          dyn_var_best.emplace(key, DimSource{dyn_var, param_name, static_cast<int>(dim_idx), dim});
          continue;
        }
        // Upgrade source if the previously-seen dim is non-invertible and this
        // one is, so a symbol first seen in a non-invertible form still gets
        // pinned to a recoverable shape.
        const bool prev_invertible = !InvertShapeDimForVar(it->second.expr, it->second.var, "S").empty();
        const bool cur_invertible = !InvertShapeDimForVar(dim, dyn_var, "S").empty();
        if (!prev_invertible && cur_invertible) {
          it->second = DimSource{dyn_var, param_name, static_cast<int>(dim_idx), dim};
        }
      }
    }
  }

  for (const ir::Var* key : dyn_var_order) {
    const DimSource& src = dyn_var_best.at(key);
    const std::string shape_access =
        "tensors[\"" + src.param_name + "\"].shape[" + std::to_string(src.dim_idx) + "]";
    const std::string value_expr = InvertShapeDimForVar(src.expr, src.var, shape_access);
    // Surface a non-invertible dynamic dim as a documented user-facing
    // limitation (mirrors the device-side ValueError), rather than silently
    // leaving the symbol unbound. ``src.var`` is guaranteed non-null here.
    CHECK_SPAN(!value_expr.empty(), src.var->span_)
        << "Cannot recover dynamic dimension '" << src.var->name_hint_
        << "' for host-orchestration codegen: it only appears inside non-invertible tensor-shape "
        << "expressions. Host-slice dynamic dims must be recoverable from a runtime tensor shape via "
        << "'var' or a single-var affine form (var +/-/*// const_int); at least one tensor parameter "
        << "must expose the variable in one of these forms.";
    const auto name = SanitizeName(src.var->name_hint_);
    emitter_.EmitLine(name + " = " + value_expr);
  }
}

std::string DistributedCodegen::GetCommSlotSizeAsCode(const ir::ExprPtr& size_expr) {
  unwrap_hoisted_var_refs_ = true;
  std::string result = GetExprAsCode(size_expr);
  unwrap_hoisted_var_refs_ = false;
  return result;
}

void DistributedCodegen::VisitStmt_(const ir::CommDomainScopeStmtPtr& op) {
  // Pass invariant: MaterializeCommDomainScopes only wraps a body when at
  // least one alloc with at least one window-materialisation and at least
  // one consuming dispatch survives clustering — so every emitted scope
  // carries >= 1 slot. An empty `slots_` would also produce
  // `window_size=0`, which the simpler runtime would reject anyway.
  INTERNAL_CHECK_SPAN(!op->slots_.empty(), op->span_)
      << "CommDomainScopeStmt '" << op->name_hint_
      << "' has no slots — MaterializeCommDomainScopes must not emit empty scopes";

  const std::string handle_var = HandleVarForScope(op);
  const std::string& domain_name = op->name_hint_;

  // workers: literal list of worker indices into DistributedConfig.device_ids.
  // Empty devices_ in the IR means "all" — resolved at runtime via world_size.
  std::ostringstream workers;
  workers << "[";
  if (op->devices_.empty()) {
    workers << "*range(world_size)";
  } else {
    for (size_t i = 0; i < op->devices_.size(); ++i) {
      if (i > 0) workers << ", ";
      workers << op->devices_[i];
    }
  }
  workers << "]";

  // Lower each slot's size_ expression to a Python string. Constant sizes
  // become int literals; dynamic sizes (e.g. `pld.world_size() * 4`) lower
  // to the Python equivalent (e.g. `(world_size * 4)`) — `world_size` is
  // bound at the host_orch signature. ``GetCommSlotSizeAsCode`` enables
  // ``unwrap_hoisted_var_refs_`` so any CSE/SSA temp (e.g.
  // ``t = pld.system.world_size(); ... alloc_window_buffer(t * 4, ...)``)
  // unwraps to ``world_size * 4`` — the temp isn't yet bound in the
  // emitted Python at the point we write ``window_size=`` (it comes
  // ahead of the rest of the body).
  std::vector<std::string> slot_nbytes;
  std::vector<std::string> slot_alloc_nbytes;
  slot_nbytes.reserve(op->slots_.size());
  slot_alloc_nbytes.reserve(op->slots_.size());
  for (const auto& slot : op->slots_) {
    const std::string logical_nbytes = GetCommSlotSizeAsCode(slot->size_);
    slot_nbytes.push_back(logical_nbytes);
    slot_alloc_nbytes.push_back("(((" + logical_nbytes + " + " +
                                std::to_string(distributed::comm_layout::kCommBufferAlignmentBytes - 1) +
                                ") // " +
                                std::to_string(distributed::comm_layout::kCommBufferAlignmentBytes) + ") * " +
                                std::to_string(distributed::comm_layout::kCommBufferAlignmentBytes) + ")");
  }

  // Simpler places CommBufferSpecs consecutively. Round every physical
  // allocation up to a D-cache line so scalar writeback in one slot cannot
  // overwrite peer signal credits in a neighbouring slot. ``count`` below
  // retains the logical byte count, so the padding is not exposed through a
  // DistributedTensor view. This also keeps odd-sized FP16 buffers CCU-safe
  // and provides tail storage for remote TLOADs rounded to 32 bytes.
  // Parenthesise each summand to keep operator precedence safe under any
  // sub-expression shape.
  std::ostringstream window_size_expr;
  for (size_t i = 0; i < slot_alloc_nbytes.size(); ++i) {
    if (i > 0) window_size_expr << " + ";
    window_size_expr << "(" << slot_alloc_nbytes[i] << ")";
  }

  if (op->slots_.front()->memory_source_ == "host") {
    requires_host_domain_ = true;
    emitter_.EmitLine("from simpler.task_interface import AddressSpace");
  }
  // One Simpler callback initializes all named slots after every rank is mapped.
  // Keep logical extents separate from the aligned physical buffer sizes below.
  std::ostringstream initializers;
  for (size_t i = 0; i < op->slots_.size(); ++i) {
    const auto& slot = op->slots_[i];
    if (slot->init_.empty()) continue;
    window_source_keys_.insert(slot->init_);
    initializers << "(" << QuotePythonString(SanitizeName(slot->name_hint_)) << ", "
                 << QuotePythonString(slot->init_) << ", " << slot_nbytes[i] << "),";
  }
  if (!initializers.str().empty()) {
    emitter_.EmitLine("from pypto.runtime.window_sources import make_window_initializer");
  }
  const bool has_ccu = std::find(op->engines_.begin(), op->engines_.end(), "ccu") != op->engines_.end();
  if (has_ccu) {
    emitter_.EmitLine("from simpler.workspace_config import CcuConfig, normalize_workspace_configs");
  }
  has_internal_domains_ = true;
  // Acquire on every Run so Simpler records the completion fence even on reuse.
  emitter_.EmitLine(handle_var + " = orch.get_or_allocate_domain(");
  emitter_.IncreaseIndent();
  emitter_.EmitLine("name=" + domain_prefix_var_ + " + " + QuotePythonString(domain_name) + ",");
  emitter_.EmitLine("members=" + workers.str() + ",");
  const auto& memory_source = op->slots_.front()->memory_source_;
  for (const auto& slot : op->slots_) {
    CHECK_SPAN(slot->memory_source_ == memory_source, op->span_)
        << "CommDomain slots must have the same memory_source";
  }
  if (memory_source == "host") {
    emitter_.EmitLine("memory_source=AddressSpace.HOST,");
  }
  if (!initializers.str().empty()) {
    emitter_.EmitLine("initializer=make_window_initializer(_window_sources, (" + initializers.str() +
                      "), len(" + workers.str() + ")),");
  }
  emitter_.EmitLine("window_size=" + window_size_expr.str() + ",");
  if (!op->engines_.empty()) {
    std::ostringstream engines;
    engines << "workspace_engines=";
    if (has_ccu) engines << "dict(normalize_workspace_configs(";
    engines << "(";
    for (const auto& engine : op->engines_) {
      // The worker starts before this entry can allocate its Host domains.
      if (memory_source == "host" && engine == "sdma") requires_sdma_ = true;
      engines << std::quoted(engine) << ",";
    }
    engines << ")";
    if (has_ccu) {
      engines << "), ccu=CcuConfig(mode=" << std::quoted(ir::CcuModeName(ir::GetDomainCcuEngine(*op)))
              << "))";
    }
    engines << ",";
    emitter_.EmitLine(engines.str());
  }
  emitter_.EmitLine("buffers=[");
  emitter_.IncreaseIndent();
  for (size_t i = 0; i < op->slots_.size(); ++i) {
    const auto& slot = op->slots_[i];
    const std::string& logical_nbytes = slot_nbytes[i];
    const std::string& alloc_nbytes = slot_alloc_nbytes[i];
    // dtype="opaque" mirrors the manifest-era placeholder: WindowBuffer is
    // intentionally dtype-agnostic (the field is unused by simpler). count is
    // the exact logical byte length; nbytes is the aligned physical allocation.
    emitter_.EmitLine(std::string("CommBufferSpec(name=\"") + SanitizeName(slot->name_hint_) +
                      R"(", dtype="opaque", count=)" + logical_nbytes + ", nbytes=" + alloc_nbytes + "),");
  }
  emitter_.DecreaseIndent();
  emitter_.EmitLine("],");
  emitter_.EmitLine("retain_after_run=" + persistent_var_ + ",");
  emitter_.DecreaseIndent();
  emitter_.EmitLine(")");

  // The per-rank comm ordering token for this scope is allocated in
  // ``_alloc_intermediates`` (see EmitAllocIntermediates), NOT here: it must
  // exist as a POSIX shared mapping BEFORE ``w.init()`` forks the chip
  // children, or the children cannot see it and staging the arg fails with
  // "Failed to stage tensor N to device".

  // Push this scope so EmitCallToWorker can resolve DistributedTensor args
  // inside the body to the correct handle var. Pop on exit so a sibling
  // scope's body never sees this one.
  for (const auto& slot : op->slots_) allocation_domains_[ir::AsVarLike(slot->base_).get()] = op;
  comm_domain_stack_.push_back(op);
  if (op->body_) {
    VisitStmt(op->body_);
  }
  comm_domain_stack_.pop_back();
  for (const auto& slot : op->slots_) allocation_domains_.erase(ir::AsVarLike(slot->base_).get());
}

void DistributedCodegen::EmitEntryFunction() {
  if (!entry_func_) return;

  task_args_counter_ = 0;
  current_func_ = entry_func_;

  // Entry function signature
  emitter_.EmitLine("def entry(orch, _args, config, *, tensors, callables, sub_ids, _keep, world_size):");
  emitter_.IncreaseIndent();

  // Register parameter names and emit local bindings for scalar-like params.
  ReserveLocalNames(entry_func_);
  EmitScalarBindings(entry_func_);

  // Emit body
  if (entry_func_->body_) {
    VisitStmt(entry_func_->body_);
  }

  emitter_.DecreaseIndent();
  emitter_.EmitLine("");
}

void DistributedCodegen::EmitEntryMarker(const std::string& func_name) {
  // The runtime (distributed_runner._load_orch_entry) selects the unique
  // module-level function carrying this sentinel attribute as the dispatch
  // entry. This decouples entry resolution from the user's Python function
  // name, so renaming the @pl.jit.host orchestrator no longer breaks dispatch
  // (issue #1678). Keep the attribute name in sync with `_ENTRY_MARKER` in
  // python/pypto/runtime/distributed_runner.py.
  emitter_.EmitLine(func_name + "._pypto_distributed_entry = True");
  emitter_.EmitLine("");
}

void DistributedCodegen::ReserveLocalNames(const ir::FunctionPtr& func) {
  local_names_.clear();
  if (func->body_) {
    ir::var_collectors::VarDefUseCollector collector;
    collector.VisitStmt(func->body_);
    for (const auto* var : collector.GetAllVarRefs()) {
      local_names_.insert(SanitizeName(var->name_hint_));
    }
  }
  for (const auto& param : func->params_) {
    local_names_.insert(SanitizeName(param->name_hint_));
    if (auto type = ir::AsTensorTypeLike(param->GetType())) {
      for (const auto& dim : type->shape_) {
        for (const auto& var : CollectVarsFromShapeExpr(dim)) {
          local_names_.insert(SanitizeName(var->name_hint_));
        }
      }
    }
  }
}

void DistributedCodegen::EmitScalarBindings(const ir::FunctionPtr& func) {
  for (const auto& param : func->params_) {
    const auto name = SanitizeName(param->name_hint_);
    if (ir::As<ir::ScalarType>(param->GetType()) || ir::IsA<ir::CommCtxType>(param->GetType())) {
      emitter_.EmitLine(name + " = tensors[\"" + name + "\"]");
    }
  }
}

// ========================================================================
// Statement visitors
// ========================================================================

bool DistributedCodegen::TryEmitHierarchyCall(const ir::ExprPtr& expr) {
  const auto submit = ir::As<ir::Submit>(expr);
  const auto call = submit ? ir::SubmitToCallView(submit) : ir::As<ir::Call>(expr);
  if (!call) return false;
  auto gv = std::dynamic_pointer_cast<const ir::GlobalVar>(call->op_);
  if (!gv) return false;
  auto callee = program_->GetFunction(gv->name_);
  if (!callee) return false;

  INTERNAL_CHECK(callee->level_.has_value() && callee->role_.has_value() &&
                 current_func_->level_.has_value() && current_func_->role_.has_value());

  // INTERNAL_CHECK above guarantees the optionals hold values; clang-tidy
  // cannot see through the macro, so suppress its false positives here.
  const ir::Level callee_level = callee->level_.value();  // NOLINT(bugprone-unchecked-optional-access)
  const ir::Role callee_role = callee->role_.value();     // NOLINT(bugprone-unchecked-optional-access)
  const ir::Level current_level =
      current_func_->level_.value();  // NOLINT(bugprone-unchecked-optional-access)

  const bool same_level_sub_worker = callee_role == ir::Role::SubWorker && callee_level == current_level;
  const bool next_level_orch = callee_role == ir::Role::Orchestrator &&
                               static_cast<int>(callee_level) == static_cast<int>(current_level) - 1;

  if (same_level_sub_worker || next_level_orch) {
    EmitCallToWorker(call, callee, submit);
    return true;
  }

  UNREACHABLE << ir::LevelToString(current_level) << "Level Orch func '" << current_func_->name_
              << "' can only call same level sub-worker or next level Orch, but call to func '" << gv->name_
              << "' has level = '" << ir::LevelToString(callee_level) << "', role = '"
              << ir::RoleToString(callee_role) << "'.";
  return false;  // unreachable
}

void DistributedCodegen::VisitStmt_(const ir::AssignStmtPtr& op) {
  INTERNAL_CHECK(op != nullptr) << "Internal error: null AssignStmt";

  std::string var_name = SanitizeName(op->var_->name_hint_);

  // If this AssignStmt was hoisted to _alloc_intermediates(tensors), the
  // value has already been emitted in the alloc function. Register the SSA
  // name for downstream tensors[...] references but emit nothing here.
  if (host_orch_body_after_hoist_ && hoisted_allocs_.count(op.get())) {
    return;
  }

  // Handle TupleGetItemExpr: `out_rms = tuple_tmp[i]` produced by multi-return
  // function call unpacking.  Resolve each element to its actual Out/InOut
  // parameter tensor recorded in tuple_element_tensors_ during EmitCallToWorker.
  if (auto tge = std::dynamic_pointer_cast<const ir::TupleGetItemExpr>(op->value_)) {
    INTERNAL_CHECK_SPAN(ir::AsVarLike(tge->tuple_) != nullptr, op->span_)
        << "Internal error: TupleGetItemExpr tuple_ must be a Var-like expression "
        << "for distributed codegen tuple-return unpacking";
    // A DistributedTensor element aliases a comm window, which resolves through
    // the type's window_buffer_ and never lives in the tensors dict — emitting
    // a tensors[...] alias here would KeyError at run time.
    if (ir::As<ir::DistributedTensorType>(op->var_->GetType())) {
      current_target_var_ = "";
      return;
    }
    VisitExpr(tge->tuple_);
    std::string tuple_var = current_expr_value_;
    current_expr_value_ = "";
    const auto scalar_type = ir::As<ir::ScalarType>(op->var_->GetType());
    if (scalar_type && scalar_type->dtype_ == DataType::TASK_ID) {
      auto it = tuple_element_task_handles_.find(std::make_pair(tuple_var, tge->index_));
      INTERNAL_CHECK_SPAN(it != tuple_element_task_handles_.end(), op->span_)
          << "Internal error: distributed Submit TaskId unpacking found no TaskHandle "
          << "for tuple var '" << tuple_var << "' index " << tge->index_;
      emitter_.EmitLine(var_name + " = " + it->second);
    } else {
      CHECK_SPAN(!scalar_type, op->span_)
          << "Distributed HOST cannot consume a scalar returned by a CHIP dispatch; "
             "use an explicit output tensor";
      auto it = tuple_element_tensors_.find(std::make_pair(tuple_var, tge->index_));
      INTERNAL_CHECK_SPAN(it != tuple_element_tensors_.end(), op->span_)
          << "Internal error: TupleGetItemExpr unpacking found no Out parameter "
          << "for tuple var '" << tuple_var << "' index " << tge->index_;
      emitter_.EmitLine("tensors[\"" + var_name + "\"] = tensors[\"" + it->second + "\"]");
    }
    current_target_var_ = "";
    return;
  }

  const auto value_call = ir::As<ir::Call>(op->value_);
  const bool distributed_tensor_alias = ir::As<ir::DistributedTensorType>(op->var_->GetType()) &&
                                        ir::As<ir::DistributedTensorType>(op->value_->GetType()) &&
                                        !value_call;
  if (distributed_tensor_alias) {
    // A shape-changing alias of a window view bypasses the window handler, so
    // guard its capacity here as well.
    EmitWindowCapacityCheck(op->var_->GetType(), op->span_);
    current_target_var_ = "";
    current_expr_value_ = "";
    return;
  }
  if ((value_call && ir::IsOp(value_call, "pld.system.get_comm_ctx")) ||
      (ir::IsA<ir::CommCtxType>(op->var_->GetType()) && ir::AsVarLike(op->value_))) {
    current_target_var_ = "";
    current_expr_value_ = "";
    return;
  }

  current_target_var_ = var_name;
  current_expr_value_ = "";

  // Check if the value is a Call to a hierarchy function or chip function
  if (TryEmitHierarchyCall(op->value_)) {
    current_target_var_ = "";
    return;
  }

  // Tensor→tensor alias: ``t = kernel_param`` — emit as a tensors-dict
  // reference so both names resolve via ``tensors[...]`` in the generated
  // Python.  Bare Python names for tensors are invisible to the prepared
  // runtime's tensor registry (issue #2180).
  // Only plain TensorType (not DistributedTensorType) goes through the
  // tensors dict; distributed tensors use window_buffer_ references.
  if (ir::As<ir::TensorType>(op->var_->GetType()) && ir::AsVarLike(op->value_)) {
    VisitExpr(op->value_);
    if (!current_expr_value_.empty()) {
      emitter_.EmitLine("tensors[\"" + var_name + "\"] = tensors[\"" + current_expr_value_ + "\"]");
      current_expr_value_ = "";
    }
    current_target_var_ = "";
    return;
  }

  // Standard expression
  VisitExpr(op->value_);

  if (!current_expr_value_.empty()) {
    emitter_.EmitLine(var_name + " = " + current_expr_value_);
    current_expr_value_ = "";
    const auto tables = ccu_tables_after_registration_.find(op->var_.get());
    if (tables != ccu_tables_after_registration_.end()) {
      for (const auto& line : tables->second) emitter_.EmitLine(line);
    }
  }

  current_target_var_ = "";
}

void DistributedCodegen::VisitStmt_(const ir::EvalStmtPtr& op) {
  INTERNAL_CHECK(op != nullptr) << "Internal error: null EvalStmt";

  current_target_var_ = "";
  current_expr_value_ = "";

  // Check if the value is a Call to a hierarchy function or chip function
  if (TryEmitHierarchyCall(op->expr_)) {
    return;
  }

  // Standard expression
  VisitExpr(op->expr_);

  if (!current_expr_value_.empty()) {
    emitter_.EmitLine(current_expr_value_);
    current_expr_value_ = "";
  }
}

void DistributedCodegen::VisitStmt_(const ir::ReturnStmtPtr& /* op */) {
  // L3 orchestrator functions return via output tensor side effects.
  // No Python return statement is generated.
}

namespace {
ir::ExprPtr RankLoopTailExpr(const ir::StmtPtr& stmt) {
  if (auto eval = ir::As<ir::EvalStmt>(stmt)) return eval->expr_;
  if (auto assign = ir::As<ir::AssignStmt>(stmt)) return assign->value_;
  return nullptr;
}

// A column is safe to prepare once when the only operation after the slices
// is a chip dispatch, and each slice reads an invariant function parameter.
ir::CallPtr RankLoopDispatch(const ir::SeqStmtsPtr& seq) {
  if (!seq || seq->stmts_.size() < 2) return nullptr;
  for (size_t i = 0; i + 1 < seq->stmts_.size(); ++i) {
    auto assign = ir::As<ir::AssignStmt>(seq->stmts_[i]);
    if (!assign || !ir::IsOp(ir::As<ir::Call>(assign->value_), "tensor.slice")) return nullptr;
  }
  return ir::transform_utils::AsCallOrSubmitView(RankLoopTailExpr(seq->stmts_.back()));
}

bool IsRankLoopScalar(const ir::ExprPtr& expr, const std::unordered_set<const ir::Var*>& excluded_vars = {}) {
  if (auto var = ir::AsVarLike(expr)) return !excluded_vars.count(var.get());
  if (ir::As<ir::ConstInt>(expr) || ir::As<ir::ConstFloat>(expr) || ir::As<ir::ConstBool>(expr)) {
    return true;
  }
  if (auto binary = std::dynamic_pointer_cast<const ir::BinaryExpr>(expr)) {
    return IsRankLoopScalar(binary->left_, excluded_vars) && IsRankLoopScalar(binary->right_, excluded_vars);
  }
  if (auto unary = std::dynamic_pointer_cast<const ir::UnaryExpr>(expr)) {
    return IsRankLoopScalar(unary->operand_, excluded_vars);
  }
  return false;
}

bool IsRankSlice(const ir::CallPtr& slice, const ir::VarPtr& rank,
                 const std::unordered_set<const ir::Var*>& loop_locals) {
  if (slice->args_.size() != 5) return false;
  const auto dims = ir::As<ir::MakeTuple>(slice->args_[1]);
  const auto offsets = ir::As<ir::MakeTuple>(slice->args_[2]);
  const auto drop = ir::As<ir::MakeTuple>(slice->args_[4]);
  if (!dims || !offsets || !drop || dims->elements_.empty() ||
      dims->elements_.size() != offsets->elements_.size() || offsets->elements_.front() != rank) {
    return false;
  }
  // Slice operands retain the full window shape. Type inference permits dropping
  // only a unit axis. Check it explicitly, because the runtime alias guard
  // assumes each iteration stays within exactly one row in the source.
  const auto rows = ir::As<ir::ConstInt>(dims->elements_.front());
  const auto axis = drop->elements_.size() == 1 ? ir::As<ir::ConstInt>(drop->elements_[0]) : nullptr;
  const auto invariant = [&loop_locals](const ir::ExprPtr& expr) {
    return IsRankLoopScalar(expr, loop_locals);
  };
  return rows && rows->value_ == 1 && axis && axis->value_ == 0 &&
         std::all_of(dims->elements_.begin() + 1, dims->elements_.end(), invariant) &&
         std::all_of(offsets->elements_.begin() + 1, offsets->elements_.end(), invariant);
}

// Analyze only the flat, carry-free form. A plain eval discards the call result,
// and an exact device=loop_var proves distinct worker IDs. Limit the remaining
// statements to view/metadata construction. Any other HOST operation might
// observe a previous dispatch or have effects that must stay between submits.
// A group is one DAG node, so even implicit buffer dependencies between its
// members must be ruled out. The runtime checks actual HOST storage aliasing
// using the sources described here. Communication windows and ordering tokens
// are already resolved per worker by the existing argument packer.
struct RankTensorSource {
  ir::VarPtr var;
  bool sliced;
  bool writes;
};

std::optional<std::vector<RankTensorSource>> RankGroupSources(const ir::ForStmtPtr& loop,
                                                              const ir::CallPtr& call,
                                                              const ir::FunctionPtr& callee,
                                                              const ir::FunctionPtr& host) {
  if (call->GetAttr<ir::ExprPtr>(ir::kAttrDevice, nullptr) != loop->loop_var_ ||
      !loop->return_vars_.empty() || call->args_.size() != callee->params_.size()) {
    return std::nullopt;
  }
  const auto& stmts = loop->body_->stmts_->stmts_;
  std::unordered_set<ir::VarPtr> params(host->params_.begin(), host->params_.end());
  // Flattening can hide a rank-dependent offset or extent in a scalar binding.
  // In this flat body all such definitions precede their uses.
  std::unordered_set<const ir::Var*> loop_locals{loop->loop_var_.get()};
  std::unordered_map<ir::VarPtr, ir::VarPtr> slices;
  for (size_t i = 0; i + 1 < stmts.size(); ++i) {
    const auto assign = ir::As<ir::AssignStmt>(stmts[i]);
    if (!assign || params.count(assign->var_)) return std::nullopt;
    const auto op = ir::As<ir::Call>(assign->value_);
    if (ir::IsOp(op, "tensor.slice") && IsRankSlice(op, loop->loop_var_, loop_locals)) {
      const auto source = ir::AsVarLike(op->args_[0]);
      if (!params.count(source)) return std::nullopt;
      slices.emplace(assign->var_, source);
    } else if (!ir::IsOp(op, "pld.tensor.window") && !ir::IsOp(op, "pld.system.get_comm_ctx") &&
               !(ir::As<ir::ScalarType>(assign->value_->GetType()) && IsRankLoopScalar(assign->value_))) {
      return std::nullopt;
    }
    loop_locals.insert(assign->var_.get());
  }
  std::vector<RankTensorSource> sources;
  for (size_t i = 0; i < call->args_.size(); ++i) {
    const auto& arg = call->args_[i];
    const auto type = arg->GetType();
    if (ir::As<ir::TensorType>(type)) {
      const auto var = ir::AsVarLike(arg);
      const auto slice = slices.find(var);
      const bool writes = callee->param_directions_[i] != ir::ParamDirection::In;
      if (slice != slices.end()) {
        sources.push_back({slice->second, true, writes});
      } else if (!writes && params.count(var)) {
        sources.push_back({var, false, false});
      } else {
        return std::nullopt;
      }
    } else if (ir::As<ir::ScalarType>(type)) {
      if (!IsRankLoopScalar(arg)) return std::nullopt;
    } else if (!ir::AsVarLike(arg) ||
               (!ir::As<ir::DistributedTensorType>(type) && !ir::IsA<ir::CommCtxType>(type))) {
      return std::nullopt;
    }
  }
  return sources;
}

std::optional<std::string> RankColumnShape(const ir::CallPtr& slice, const ir::VarPtr& rank,
                                           const std::string& count) {
  if (slice->args_.size() != 5) return std::nullopt;
  const auto dims = ir::As<ir::MakeTuple>(slice->args_[1]);
  const auto offsets = ir::As<ir::MakeTuple>(slice->args_[2]);
  const auto drop = ir::As<ir::MakeTuple>(slice->args_[4]);
  if (!dims || !offsets || !drop || drop->elements_.size() != 1 || offsets->elements_.empty() ||
      offsets->elements_.size() != dims->elements_.size() || offsets->elements_[0] != rank) {
    return std::nullopt;
  }
  auto axis = ir::As<ir::ConstInt>(drop->elements_[0]);
  if (!axis || axis->value_ != 0) return std::nullopt;
  std::string shape = "(" + count + ",";
  for (size_t i = 1; i < dims->elements_.size(); ++i) {
    auto offset = ir::As<ir::ConstInt>(offsets->elements_[i]);
    auto dim = ir::As<ir::ConstInt>(dims->elements_[i]);
    if (!offset || offset->value_ != 0 || !dim) return std::nullopt;
    shape += " " + std::to_string(dim->value_) + ",";
  }
  return shape + ")";
}
}  // namespace

void DistributedCodegen::VisitStmt_(const ir::ForStmtPtr& op) {
  INTERNAL_CHECK(op != nullptr) << "Internal error: null ForStmt";

  std::string loop_var = SanitizeName(op->loop_var_->name_hint_);

  VisitExpr(op->start_);
  std::string start = current_expr_value_;
  current_expr_value_ = "";

  VisitExpr(op->stop_);
  std::string stop = current_expr_value_;
  current_expr_value_ = "";

  VisitExpr(op->step_);
  std::string step = current_expr_value_;
  current_expr_value_ = "";

  const auto seq = op->body_->stmts_;
  const bool simple_range =
      seq && !seq->stmts_.empty() && op->iter_args_.empty() && start == "0" && step == "1";
  const auto tail_eval = simple_range ? ir::As<ir::EvalStmt>(seq->stmts_.back()) : nullptr;
  const auto tail_call = tail_eval ? ir::As<ir::Call>(tail_eval->expr_) : nullptr;
  const auto dispatch =
      op->iter_args_.empty() && start == "0" && step == "1" ? RankLoopDispatch(seq) : nullptr;
  const auto candidate = tail_call ? tail_call : dispatch;
  auto gv = candidate ? std::dynamic_pointer_cast<const ir::GlobalVar>(candidate->op_) : nullptr;
  auto callee = gv ? program_->GetFunction(gv->name_) : nullptr;
  const bool chip_call =
      callee && callee->level_ == ir::Level::CHIP && callee->role_ == ir::Role::Orchestrator;
  const bool can_group = !rank_groups_require_isolation_ || op.get() == isolated_rank_loop_;
  const auto sources = chip_call && tail_call && current_func_->level_ == ir::Level::HOST && can_group
                           ? RankGroupSources(op, tail_call, callee, current_func_)
                           : std::nullopt;
  std::map<size_t, std::string> columns;
  if (chip_call && dispatch) {
    std::unordered_set<ir::ExprPtr> inputs(current_func_->params_.begin(), current_func_->params_.end());
    std::unordered_set<ir::ExprPtr> args(dispatch->args_.begin(), dispatch->args_.end());
    for (size_t i = 0; i + 1 < seq->stmts_.size(); ++i) {
      auto assign = ir::As<ir::AssignStmt>(seq->stmts_[i]);
      auto slice = ir::As<ir::Call>(assign->value_);
      auto shape = RankColumnShape(slice, op->loop_var_, stop);
      if (!shape || !inputs.count(slice->args_[0]) || !args.count(assign->var_)) continue;
      auto name = SanitizeName(assign->var_->name_hint_);
      auto source = GetExprAsCode(slice->args_[0]);
      auto column = "__rank_column_" + name;
      while (!local_names_.insert(column).second) column += "_";
      emitter_.EmitLine(column + " = prepare_rank_column(callables, orch._worker, \"" +
                        SanitizeName(current_func_->name_) + "." + name + "\", tensors[\"" + source +
                        "\"], " + *shape + ") if " + stop + " > 0 else None");
      columns.emplace(i, column);
    }
  }
  const std::string header = "for " + loop_var + " in range(" + start + ", " + stop + ", " + step + "):";
  if (columns.empty() && !sources) {
    EmitLoop(header, op->iter_args_, op->body_, op->return_vars_);
    return;
  }
  std::string group_args, workers;
  if (sources) {
    group_args = "__group_args_" + loop_var;
    while (!local_names_.insert(group_args).second) group_args += "_";
    workers = "__group_workers_" + loop_var;
    while (!local_names_.insert(workers).second) workers += "_";
    emitter_.EmitLine(workers + " = range(" + stop + ")");
    emitter_.EmitLine(group_args + " = [] if _can_group_chip_dispatch(orch, " + workers + ", tensors, (");
    emitter_.IncreaseIndent();
    for (const auto& [var, sliced, writes] : *sources) {
      emitter_.EmitLine("(\"" + SanitizeName(var->name_hint_) + "\", " + (sliced ? "True" : "False") + ", " +
                        (writes ? "True" : "False") + "),");
    }
    emitter_.DecreaseIndent();
    emitter_.EmitLine(")) else None");
  }
  emitter_.EmitLine(sources ? "for " + loop_var + " in " + workers + ":" : header);
  emitter_.IncreaseIndent();

  for (size_t i = 0; i + 1 < seq->stmts_.size(); ++i) {
    auto it = columns.find(i);
    if (it == columns.end()) {
      VisitStmt(seq->stmts_[i]);
      continue;
    }
    const auto& col = it->second;
    auto name = SanitizeName(ir::As<ir::AssignStmt>(seq->stmts_[i])->var_->name_hint_);
    auto target = "tensors[\"" + name + "\"]";
    emitter_.EmitLine("if " + col + " is None:");
    emitter_.IncreaseIndent();
    VisitStmt(seq->stmts_[i]);
    emitter_.DecreaseIndent();
    emitter_.EmitLine("else:");
    emitter_.EmitLine("    " + target + " = " + col + "[0][" + loop_var + "]");
    rank_wire_args_[name] = col + "[1][" + loop_var + "] if " + col + " is not None else " + target;
  }
  chip_group_args_ = group_args;
  VisitStmt(seq->stmts_.back());
  chip_group_args_.clear();
  rank_wire_args_.clear();
  emitter_.DecreaseIndent();
  if (sources) {
    emitter_.EmitLine("if " + group_args + " is not None:");
    emitter_.EmitLine("    _submit_chip_group(orch, callables[\"" + callee->name_ + "\"], " + group_args +
                      ", config, workers=list(" + workers + "))");
  }
}

void DistributedCodegen::VisitStmt_(const ir::WhileStmtPtr& op) {
  VisitExpr(op->condition_);
  const auto condition = std::exchange(current_expr_value_, "");
  EmitLoop("while " + condition + ":", op->iter_args_, op->body_, op->return_vars_);
}

void DistributedCodegen::EmitLoop(const std::string& header, const std::vector<ir::IterArgPtr>& args,
                                  const ir::ControlFlowBodyPtr& body,
                                  const std::vector<ir::VarPtr>& results) {
  std::vector<ir::VarPtr> carries(args.begin(), args.end());
  std::vector<ir::ExprPtr> seeds;
  seeds.reserve(args.size());
  for (const auto& arg : args) seeds.push_back(arg->initValue_);
  EmitBindings(carries, seeds);
  emitter_.EmitLine(header);
  emitter_.IncreaseIndent();
  EmitRegion(body, carries);
  emitter_.DecreaseIndent();
  EmitBindings(results, std::vector<ir::ExprPtr>(args.begin(), args.end()));
}

bool DistributedCodegen::EmitBindings(const std::vector<ir::VarPtr>& targets,
                                      const std::vector<ir::ExprPtr>& values) {
  std::ostringstream lhs, rhs;
  for (size_t i = 0; i < targets.size(); ++i) {
    if (external_windows_.count(targets[i].get())) continue;
    if (lhs.tellp() > 0) {
      lhs << ", ";
      rhs << ", ";
    }
    const auto name = SanitizeName(targets[i]->name_hint_);
    VisitExpr(values[i]);
    const auto value = std::exchange(current_expr_value_, "");
    if (ir::AsTensorTypeLike(targets[i]->GetType())) {
      lhs << "tensors[\"" << name << "\"]";
      rhs << "tensors[\"" << value << "\"]";
    } else {
      lhs << name;
      rhs << value;
    }
  }
  // Evaluate all sources before updating carries (a loop may swap two values).
  if (lhs.tellp() == 0) return false;
  emitter_.EmitLine(lhs.str() + " = " + rhs.str());
  return true;
}

void DistributedCodegen::EmitRegion(const ir::ControlFlowBodyPtr& body,
                                    const std::vector<ir::VarPtr>& targets) {
  VisitStmt(body->stmts_);
  const bool bound = EmitBindings(targets, body->yield_values_);
  if (!bound && body->stmts_->stmts_.empty()) emitter_.EmitLine("pass");
}

void DistributedCodegen::VisitStmt_(const ir::IfStmtPtr& op) {
  VisitExpr(op->condition_);
  const auto condition = std::exchange(current_expr_value_, "");
  emitter_.EmitLine("if " + condition + ":");
  emitter_.IncreaseIndent();
  EmitRegion(op->then_body_, op->return_vars_);
  emitter_.DecreaseIndent();

  if (op->HasElse()) {
    emitter_.EmitLine("else:");
    emitter_.IncreaseIndent();
    EmitRegion(op->else_body_, op->return_vars_);
    emitter_.DecreaseIndent();
  }
}

void DistributedCodegen::VisitStmt_(const ir::SeqStmtsPtr& op) {
  INTERNAL_CHECK(op != nullptr) << "Internal error: null SeqStmts";
  for (const auto& stmt : op->stmts_) {
    VisitStmt(stmt);
  }
}

// ========================================================================
// Expression visitors
// ========================================================================

void DistributedCodegen::VisitExpr_(const ir::CallPtr& op) {
  INTERNAL_CHECK(op != nullptr) << "Internal error: null Call";

  // Check if callee is a GlobalVar (program function reference)
  if (auto gv = std::dynamic_pointer_cast<const ir::GlobalVar>(op->op_)) {
    auto callee = program_->GetFunction(gv->name_);
    if (callee) {
      if (callee->role_.has_value() && *callee->role_ == ir::Role::SubWorker) {
        EmitCallToWorker(op, callee);
        return;
      }
      if (callee->role_.has_value() && *callee->role_ == ir::Role::Orchestrator) {
        // Orchestrator-to-orchestrator calls: emit as direct function call
        current_expr_value_ = callee->name_ +
                              "(orch, _args, config, "
                              "tensors=tensors, callables=callables, sub_ids=sub_ids, _keep=_keep, "
                              "world_size=world_size";
        const bool caller_is_host =
            ir::LevelToLinquLevel(current_func_->level_.value_or(ir::Level::AIV)) >= 3;
        const bool callee_is_host = ir::LevelToLinquLevel(callee->level_.value_or(ir::Level::AIV)) >= 3;
        if (caller_is_host && callee_is_host) {
          current_expr_value_ += ", persistent=" + persistent_var_ + ", domain_prefix=" + domain_prefix_var_ +
                                 ", _window_sources=_window_sources";
        }
        current_expr_value_ += ")";
        return;
      }
      // Chip-level function (Orchestration/InCore with no role) called from HOST orchestrator
      // → treat as submit_next_level (chip dispatch)
      if (callee->func_type_ == ir::FunctionType::Orchestration ||
          callee->func_type_ == ir::FunctionType::InCore) {
        EmitCallToWorker(op, callee);
        return;
      }
    }
    // Regular function call
    current_expr_value_ = gv->name_ + "(" + FormatArgs(op->args_) + ")";
    return;
  }

  // dist.* intrinsic ops
  if (op->op_->name_.rfind("dist.", 0) == 0) {
    EmitDistIntrinsic(op);
    return;
  }

  // HOST control flow may inspect caller-owned CPU input metadata before dispatch.
  // Reading a worker result here would require an explicit completion fence.
  if (ir::IsOp(op, "tensor.read")) {
    const auto& params = current_func_->params_;
    const auto it = std::find(params.begin(), params.end(), op->args_.at(0));
    CHECK_SPAN(it != params.end() &&
                   current_func_->param_directions_.at(it - params.begin()) == ir::ParamDirection::In,
               op->span_)
        << "HOST tensor.read requires a read-only entry tensor";
    const auto indices = ir::As<ir::MakeTuple>(op->args_.at(1));
    INTERNAL_CHECK_SPAN(indices, op->span_) << "tensor.read expects a tuple of indices";
    std::string index_args;
    for (const auto& index : indices->elements_) {
      index_args += ", " + GetExprAsCode(index);
    }
    current_expr_value_ =
        "read_host_scalar(tensors[" + QuotePythonString((*it)->name_hint_) + "]" + index_args + ")";
    return;
  }

  // tensor.create → orch.alloc() for HOST-level orchestrators
  if (ir::IsOp(op, "tensor.create")) {
    EmitTensorCreate(op);
    return;
  }

  // ``pld.system.world_size()`` lowers to the ``world_size`` kwarg bound in
  // every emitted orchestrator's signature (see EmitFunction / EmitEntryFunction).
  // The runner fills it with len(DistributedConfig.device_ids) — present for
  // comm-less programs too, so this lowering is uniform.
  if (ir::IsOp(op, "pld.system.world_size") || ir::IsOp(op, "pld.system.num_workers")) {
    current_expr_value_ = "world_size";
    return;
  }

  // Per-op host_orch codegen registry (mirror of OrchestrationOpRegistry /
  // PTO backend codegen). Handlers that need to emit ``tensors["lhs"] = ...``
  // or skip emission entirely (window-buffer markers) register here and
  // return either the RHS Python expression or the empty string to signal
  // "already emitted, drop the wrapping AssignStmt line".
  auto registered = DistributedOpRegistry::GetInstance().Get(op->op_->name_);
  if (registered) {
    current_expr_value_ = (*registered)(op, *this);
    return;
  }

  const std::string& op_name = op->op_->name_;
  const bool is_unhandled_tensor_or_tile_op =
      op_name.rfind("tensor.", 0) == 0 || op_name.rfind("tile.", 0) == 0;
  CHECK_SPAN(!is_unhandled_tensor_or_tile_op, op->span_)
      << "DistributedCodegen does not support op '" << op_name << "' in function '" << current_func_->name_
      << "'. Move this operation into a lower-level function or add a registered HOST-orchestrator lowering.";

  // Regular op call
  current_expr_value_ = op_name + "(" + FormatArgs(op->args_) + ")";
}

void DistributedCodegen::VisitExpr_(const ir::SubmitPtr& op) {
  INTERNAL_CHECK(op != nullptr) << "Internal error: null Submit";
  // Evaluated outside the check macro: TryEmitHierarchyCall *emits* the
  // dispatch, so it must not read as a check condition.
  const bool emitted = TryEmitHierarchyCall(op);
  CHECK_SPAN(emitted, op->span_)
      << "pl.submit(...) in a distributed HOST orchestrator only supports next-level dispatch of "
         "an Orchestration function; declare the callee with "
         "@pl.function(type=pl.FunctionType.Orchestration)";
}

void DistributedCodegen::VisitExpr_(const ir::VarPtr& op) {
  INTERNAL_CHECK(op != nullptr) << "Internal error: null Var";
  if (unwrap_hoisted_var_refs_) {
    const ir::Var* cur = op.get();
    std::unordered_set<const ir::Var*> visited;
    while (true) {
      auto it = host_orch_var_defs_.find(cur);
      if (it == host_orch_var_defs_.end() || !it->second) {
        break;
      }
      if (!visited.insert(cur).second) {
        break;
      }
      if (auto next_var = ir::As<ir::Var>(it->second)) {
        cur = next_var.get();
        continue;
      }
      VisitExpr(it->second);
      return;
    }
  }
  current_expr_value_ = SanitizeName(op->name_hint_);
}

void DistributedCodegen::VisitExpr_(const ir::IterArgPtr& op) {
  current_expr_value_ = SanitizeName(op->name_hint_);
}

void DistributedCodegen::VisitExpr_(const ir::ConstIntPtr& op) {
  INTERNAL_CHECK(op != nullptr) << "Internal error: null ConstInt";
  current_expr_value_ = std::to_string(op->value_);
}

void DistributedCodegen::VisitExpr_(const ir::ConstFloatPtr& op) {
  INTERNAL_CHECK(op != nullptr) << "Internal error: null ConstFloat";
  current_expr_value_ = std::to_string(op->value_);
}

void DistributedCodegen::VisitExpr_(const ir::ConstBoolPtr& op) {
  INTERNAL_CHECK(op != nullptr) << "Internal error: null ConstBool";
  current_expr_value_ = op->value_ ? "True" : "False";
}

// ========================================================================
// Call-site lowering
// ========================================================================

void DistributedCodegen::EmitCallToWorker(const ir::CallPtr& call, const ir::FunctionPtr& callee,
                                          const ir::SubmitPtr& submit) {
  bool is_sub = IsSubWorker(callee);
  std::string ta_var = "_ta_" + std::to_string(task_args_counter_++);

  CHECK_SPAN(!submit || !is_sub, call->span_)
      << "pl.submit(...) in distributed HOST orchestration only supports next-level CHIP dispatches; "
         "submit same-level SubWorker calls directly instead";
  CHECK_SPAN(!submit || (!submit->core_num_.has_value() && !submit->sync_start_ &&
                         !submit->allow_early_resolve_ && !submit->predicate_.has_value()),
             call->span_)
      << "Distributed HOST pl.submit(...) supports explicit deps only; core_num, sync_start, "
         "allow_early_resolve, and predicate are not available for L3 TaskHandle submissions";
  // Stays INTERNAL: an argument-count check in an emitter is internal by
  // convention (`error-checking.md`, enforced by
  // tests/lint/check_emitter_check_classification.py rule B). The user-facing
  // form of this rule — "a distributed HOST submit must pass every callee
  // argument, including Out/InOut tensors" — is reported by the N3 parser at
  // the call site, so reaching codegen with a gap is a compiler-side failure.
  INTERNAL_CHECK_SPAN(!submit || call->args_.size() == callee->params_.size(), call->span_)
      << "Internal error: distributed HOST Submit must cover every callee parameter; got "
      << call->args_.size() << " arguments for " << callee->params_.size() << " parameters in '"
      << callee->name_ << "'";
  // A ``-> pl.Tuple[T1, T2]`` callee declares ONE return type (a TupleType), so
  // the Submit's return tuple is [TupleType(T1, T2), TaskId] — element 0 is the
  // whole inner tuple, which the Out-param-ordinal aliasing below cannot model
  // (it would alias element 0 to just the first Out param). Orchestration
  // codegen does not model this shape either and no pass flattens it, so reject
  // it here with an actionable message instead of mis-aliasing.
  CHECK_SPAN(!submit || callee->return_types_.size() != 1 ||
                 !std::dynamic_pointer_cast<const ir::TupleType>(callee->return_types_.front()),
             call->span_)
      << "Distributed HOST pl.submit(...) does not support a callee declaring a nested "
         "`-> pl.Tuple[...]` return; declare it as `-> tuple[...]` so each result is its own "
         "return value";

  // ``device=`` attr (set by N3 parser) is the single source of truth for
  // both the per-rank ``__comm_d0[<r>]`` subscript (used by DistributedTensor
  // arg emit) and the trailing ``worker=<r>`` kwarg on ``submit_next_level``.
  // Empty string means no ``device=`` was set — comm-less L3 dispatch path.
  std::string rank_expr = ResolveRankExpr(call);

  // Every comm domain whose window buffers this dispatch references, in first-reference
  // order and deduplicated. One ordering token is appended per domain below.
  //
  // Keyed on each buffer's OWNING scope (``ScopeForWindowBuffer``), not on the innermost
  // lexical scope: a dispatch nested inside an inner domain may consume an outer domain's
  // buffer. Both user kernels and builtin collectives may consume several domains.
  // Attaching the WAW edge to the lexically-innermost scope would chain the dispatch into a domain it
  // does not actually touch while leaving the domain it *does* touch unordered.
  std::vector<ir::CommDomainScopeStmtPtr> comm_arg_scopes;
  std::vector<size_t> external_args;

  // Build TaskArgs from callee's parameter directions
  emitter_.EmitLine(ta_var + " = TaskArgs()");

  // ``TaskArgs`` requires every tensor to precede every scalar ("cannot add
  // tensor after scalar"), so scalar emission is buffered and flushed once the
  // tensor list is complete — otherwise the trailing comm ordering token below
  // would be rejected at run time. Order within the scalar list is preserved,
  // so the layout still matches the callee parameter list.
  std::vector<std::string> scalar_lines;
  size_t tensor_index = 0;

  for (size_t i = 0; i < call->args_.size(); ++i) {
    if (ir::IsA<ir::CommCtxType>(call->args_[i]->GetType())) {
      scalar_lines.push_back(ta_var + ".add_scalar(" +
                             ResolveCommCtxArg(call->args_[i], rank_expr, call->span_, external_args) + ")");
      continue;
    }

    VisitExpr(call->args_[i]);
    std::string arg_str = current_expr_value_;
    current_expr_value_ = "";

    // DistributedTensorType formals derive an address-free wire Tensor from
    // the owning comm-domain Buffer. ``As<DistributedTensorType>`` is strict
    // ObjectKind match, so plain TensorType falls through to the worker-aware
    // make_tensor_arg path.
    if (auto dist_type = ir::As<ir::DistributedTensorType>(call->args_[i]->GetType())) {
      ++tensor_index;
      INTERNAL_CHECK_SPAN(!rank_expr.empty(), call->span_)
          << "Call passing DistributedTensor args must carry device= attr "
             "(N3 parser writes attrs[\"device\"] on chip-orch dispatch sites)";
      std::string tag = "TensorArgType.INOUT";
      if (i < callee->param_directions_.size()) {
        tag = ParamDirectionToTensorArgType(callee->param_directions_[i]);
      }
      const auto arg = ir::AsVarLike(call->args_[i]);
      const auto external = external_windows_.find(arg.get());
      std::string domain, slot;
      if (external != external_windows_.end()) {
        CHECK_SPAN(!is_sub, call->span_) << "External windows require a CHIP dispatch";
        const auto index = external->second;
        external_args.push_back(index);
        domain = "__domain_" + std::to_string(index);
        slot = "__slot_" + std::to_string(index);
        if (arg != current_func_->params_[index]) EmitExternalWindowCapacityCheck(index, dist_type);
      } else {
        CHECK_SPAN(dist_type->window_buffer_.has_value(), call->span_)
            << "DistributedTensor must originate from an external parameter or a local window";
        const auto& window = dist_type->window_buffer_.value();
        const auto scope = ScopeForWindowBuffer(window);
        if (std::find(comm_arg_scopes.begin(), comm_arg_scopes.end(), scope) == comm_arg_scopes.end()) {
          comm_arg_scopes.push_back(scope);
        }
        domain = HandleVarForScope(scope);
        slot = "\"" + SanitizeName(window->name_hint_) + "\"";
      }
      emitter_.EmitLine(ta_var + ".add_tensor(" + domain + "[" + rank_expr + "].buffers[" + slot +
                        "].tensor(shapes=" + FormatShapeTuple(dist_type->shape_) + ", dtype=DataType." +
                        DataTypeToSimplerEnum(dist_type->dtype_) + "), " + tag + ")");
      continue;
    }

    // Plain TensorType formal — existing path.
    if (std::dynamic_pointer_cast<const ir::TensorType>(call->args_[i]->GetType())) {
      std::string tag = "TensorArgType.INPUT";
      if (i < callee->param_directions_.size()) {
        tag = ParamDirectionToTensorArgType(callee->param_directions_[i]);
      }
      if (is_sub) {
        emitter_.EmitLine(ta_var + ".add_tensor(make_tensor_arg(orch._worker, tensors[\"" + arg_str +
                          "\"]), " + tag + ")");
      } else {
        auto wire = rank_wire_args_.find(arg_str);
        auto arg = wire == rank_wire_args_.end() ? "tensors[\"" + arg_str + "\"]" : wire->second;
        emitter_.EmitLine("add_chip_tensor_arg(" + ta_var + ", orch._worker, " + arg + ", " + tag +
                          ", callables, \"" + callee->name_ + "\", " + std::to_string(tensor_index) + ")");
      }
      ++tensor_index;
      continue;
    }

    // ScalarType formal: pass through via ``add_scalar`` in IR-argument order
    // so the runtime TaskArgs layout matches the callee parameter list.
    if (ir::As<ir::ScalarType>(call->args_[i]->GetType())) {
      scalar_lines.push_back(ta_var + ".add_scalar(" + arg_str + ")");
      continue;
    }

    INTERNAL_CHECK_SPAN(false, call->span_) << "EmitCallToWorker: unsupported call arg type at index " << i
                                            << ": " << call->args_[i]->GetType()->TypeName();
  }

  // If this call has an assignment target (return value) but the callee already
  // has Out/InOut parameters, the output is already covered by those params.
  // Only add the target as OUTPUT_EXISTING if the callee has no explicit Out
  // params. In the no-Out-param branch ``tensors[target]`` may not yet exist
  // (it's only seeded from input parameter names in the runtime), so allocate
  // a fresh shared-memory tensor for it before emitting ``add_tensor``.
  std::string target = current_target_var_;
  // Parameter direction describes write effects, not which values are returned.
  // A stateful CHIP entry may mutate KV/cache arguments without returning them,
  // and its declared results may be reordered or repeat the same parameter.
  // HOST codegen accepts both normalized and raw typed callees. Trace their
  // return lineage conservatively rather than inferring normalization from type.
  // Memoize per callee so repeated HOST calls do not rescan a large CHIP body.
  std::vector<std::pair<size_t, size_t>> mapped_tensor_params;
  CHECK_SPAN(target.empty() || is_sub || submit || !ir::As<ir::ScalarType>(call->GetType()), call->span_)
      << "Distributed HOST cannot consume a scalar returned by a CHIP dispatch; use an explicit output "
         "tensor";
  const auto& declared_results = callee->return_types_;
  // Plain Call already carries the parser's effective type when the callee
  // has no annotation. Use it to bind the result instead of dropping it.
  const auto inferred_result = declared_results.empty() && !submit ? call->GetType() : nullptr;
  const auto nested_tuple =
      ir::As<ir::TupleType>(declared_results.size() == 1 ? declared_results.front() : inferred_result);
  const size_t result_count = nested_tuple
                                  ? nested_tuple->types_.size()
                                  : (ir::AsTensorTypeLike(inferred_result) ? 1 : declared_results.size());
  const bool has_writable_param =
      std::any_of(callee->param_directions_.begin(), callee->param_directions_.end(), [](auto direction) {
        return direction == ir::ParamDirection::Out || direction == ir::ParamDirection::InOut;
      });
  if (!target.empty() && result_count != 0) {
    auto [mapping_it, inserted] = returned_param_indices_.try_emplace(callee.get());
    if (inserted) {
      // HOST codegen also accepts raw typed callees. FunctionType alone is
      // not evidence of SSA/ReturnParamsExplicit: guard formal rebinding in
      // the shared analysis, then cache its result for repeated HOST calls.
      const auto ret = nested_tuple ? ir::return_lineage::FindFirstReturn(callee->body_) : nullptr;
      const bool project_tuple =
          ret && ret->value_.size() == 1 && ir::As<ir::TupleType>(ret->value_[0]->GetType());
      mapping_it->second = project_tuple
                               ? ir::return_lineage::ReturnedTupleElementParamIndices(callee, program_)
                               : ir::return_lineage::ReturnedParamIndices(callee, program_);
    }
    const auto& returned_params = mapping_it->second;
    bool has_unknown_tensor_result = false;
    for (size_t result = 0; result < result_count; ++result) {
      const auto& type = nested_tuple ? nested_tuple->types_[result]
                                      : (inferred_result ? inferred_result : declared_results[result]);
      if (!ir::AsTensorTypeLike(type)) continue;
      if (result >= returned_params.size()) {
        has_unknown_tensor_result = true;
        continue;
      }
      const auto& parameter = returned_params[result];
      if (!parameter.has_value()) {
        has_unknown_tensor_result = true;
        continue;
      }
      const size_t index = *parameter;
      INTERNAL_CHECK_SPAN(index < callee->params_.size(), call->span_)
          << "Distributed HOST returned parameter index is out of range";
      mapped_tensor_params.emplace_back(result, index);
    }
    if (has_unknown_tensor_result) {
      CHECK_SPAN(mapped_tensor_params.empty(), call->span_)
          << "Distributed HOST mixed known and unresolved tensor returns require explicit output parameters "
             "in '"
          << callee->name_ << "'";
      // SubWorkers retain their task-argument ABI. A CHIP return with an
      // explicit but unknown source cannot use the implicit output slot:
      // the generated CHIP entry would never write to that extra argument.
      CHECK_SPAN(is_sub || (returned_params.empty() && has_writable_param), call->span_)
          << "Distributed HOST cannot bind unresolved explicit tensor returns in '" << callee->name_
          << "'; return caller-supplied tensor parameters with fixed identities";
    }
  }
  const bool explicit_tensor_returns = !mapped_tensor_params.empty();
  if (is_sub && !target.empty() && !declared_results.empty() && !has_writable_param &&
      !explicit_tensor_returns) {
    // Allocate a shared-memory tensor for the return value if absent.
    // share_memory_() is required for fork-based distributed visibility.
    auto ret_type = std::dynamic_pointer_cast<const ir::TensorType>(callee->return_types_.front());
    INTERNAL_CHECK(ret_type) << "Distributed callee return must be TensorType";
    std::string shape = "(";
    for (size_t i = 0; i < ret_type->shape_.size(); ++i) {
      if (i > 0) shape += ", ";
      const auto& dim = ret_type->shape_[i];
      if (auto const_int = std::dynamic_pointer_cast<const ir::ConstInt>(dim)) {
        shape += std::to_string(const_int->value_);
      } else if (auto var = std::dynamic_pointer_cast<const ir::Var>(dim)) {
        shape += SanitizeName(var->name_hint_);
      } else {
        CHECK(false) << "Distributed callee return shape dim " << i << " must be ConstInt or Var";
      }
    }
    if (ret_type->shape_.size() == 1) shape += ",";
    shape += ")";
    emitter_.EmitLine("if \"" + target + "\" not in tensors:");
    emitter_.EmitLine("    tensors[\"" + target + "\"] = " + HostZerosExpr(shape, ret_type->dtype_) +
                      ".share_memory_()");
    emitter_.EmitLine(ta_var + ".add_tensor(make_tensor_arg(orch._worker, tensors[\"" + target +
                      "\"]), TensorArgType.OUTPUT_EXISTING)");
  }

  // Append the per-rank comm ordering token as the LAST TENSOR — after every
  // real tensor (so their indices are unchanged) but before the scalars, which
  // TaskArgs requires. Tensor and scalar args are indexed independently, so a
  // trailing tensor shifts nothing. The chip side never reads it:
  // `aicpu_orchestration_config` validates `actual_arg_count <
  // expected_arg_count`, so an extra arg is accepted and the generated
  // orchestration entry simply does not index it. That is what keeps this fix
  // host-side only — no chip .cpp regeneration, no `expected_arg_count` change.
  if (!is_sub && !rank_expr.empty()) {
    if (!external_args.empty()) {
      std::string refs;
      std::set<size_t> seen;
      for (auto index : external_args) {
        if (seen.insert(index).second) refs += "__ref_" + std::to_string(index) + ",";
      }
      emitter_.EmitLine("for __ref in dict.fromkeys((" + refs + ")):");
      emitter_.EmitLine("    __token = tensors['.domain_tokens'][__ref][" + rank_expr +
                        "].tensor((1,), DataType.INT32)");
      emitter_.EmitLine("    " + ta_var + ".add_tensor(__token, TensorArgType.INOUT)");
    }
    for (const auto& scope : comm_arg_scopes) {
      const std::string ord_key = HandleVarForScope(scope) + "_ord";
      emitter_.EmitLine(ta_var + ".add_tensor(make_tensor_arg(orch._worker, tensors[\"" + ord_key + "\"][" +
                        rank_expr + "]), TensorArgType.INOUT)");
    }
  }

  for (const auto& line : scalar_lines) {
    emitter_.EmitLine(line);
  }

  if (is_sub) {
    emitter_.EmitLine("orch.submit_sub(sub_ids[\"" + callee->name_ + "\"], " + ta_var + ")");
  } else {
    // CHIP Worker: dispatch via ``_submit_chip`` (wraps orch.submit_next_level).
    // N7: thread the dispatch ``device=`` attr (N3 parser) into the simpler
    // runtime's ``worker=`` kwarg. A rank-pinned dispatch passes its rank; a
    // comm-less dispatch (empty rank_expr, no ``device=``) passes ``None``,
    // which ``_submit_chip`` resolves to a concrete chip at dispatch time —
    // simpler no longer accepts an unconstrained target (simpler #1436). The
    // chip count is only known at run time, so the choice cannot be baked here.
    // ``_submit_chip`` also owns the per-dispatch DFX ``output_prefix``
    // namespacing — see its docstring.
    if (submit) {
      INTERNAL_CHECK_SPAN(!target.empty(), submit->span_)
          << "Internal error: distributed Submit must have an assignment target";
      for (size_t i = 0; i < submit->deps_.size(); ++i) {
        const auto dep_type = ir::As<ir::ScalarType>(submit->deps_[i]->GetType());
        CHECK_SPAN(dep_type && dep_type->dtype_ == DataType::TASK_ID, submit->span_)
            << "Distributed HOST pl.submit(..., deps=[...]) accepts individual TaskId handles only; "
               "dependency "
            << i << " has type " << submit->deps_[i]->GetType()->TypeName();
        VisitExpr(submit->deps_[i]);
        const std::string dep = current_expr_value_;
        current_expr_value_.clear();
        emitter_.EmitLine(ta_var + ".add_dep_wait(" + dep + ")");
      }
    }
    emitter_.EmitLine("_keep.append(" + ta_var + ")");
    const std::string worker_arg = rank_expr.empty() ? "None" : rank_expr;
    std::string ccu_bindings;
    // SubmitToCallView carries both binding attrs through to this common dispatch path.
    if (call->HasAttr(ir::kAttrCcuBindingsByWorker)) {
      const auto regs = call->GetAttr<std::vector<ir::VarPtr>>(ir::kAttrCcuBindingsByWorker);
      ccu_bindings = ccu_binding_tables_.at(regs) + "[" + worker_arg + "]";
    } else if (auto regs = call->GetAttr<std::vector<ir::VarPtr>>(ir::kAttrCcuBindings); !regs.empty()) {
      ccu_bindings = FormatCcuBindings(regs);
    }
    const std::string submit_expr = "_submit_chip(orch, callables[\"" + callee->name_ + "\"], " + ta_var +
                                    ", config, " + worker_arg +
                                    (ccu_bindings.empty() ? "" : ", ccu_bindings=" + ccu_bindings) + ")";
    if (submit) {
      // The producer TaskId is the LAST element of the Submit's own return
      // tuple (the parser builds ``TupleType([*callee returns, Scalar[TASK_ID]])``).
      // Derive the index from that type rather than from
      // ``callee->return_types_``: the two agree only because each declared
      // return contributes one entry to both, which is a coincidence of the
      // shapes accepted here, not a rule. Mirrors ``n_outs`` in orchestration
      // codegen's ``GenerateSubmitReturnAliases``.
      const auto submit_ret = ir::As<ir::TupleType>(submit->GetType());
      INTERNAL_CHECK_SPAN(submit_ret && !submit_ret->types_.empty(), submit->span_)
          << "Internal error: distributed Submit return type must be a non-empty TupleType, got "
          << submit->GetType()->TypeName();
      const int task_id_index = static_cast<int>(submit_ret->types_.size()) - 1;
      const std::string task_handle = ta_var + "_handle";
      emitter_.EmitLine(task_handle + " = " + submit_expr);
      tuple_element_task_handles_[std::make_pair(target, task_id_index)] = task_handle;
    } else if (chip_group_args_.empty()) {
      emitter_.EmitLine(submit_expr);
    } else {
      emitter_.EmitLine("if " + chip_group_args_ + " is None:");
      emitter_.EmitLine("    " + submit_expr);
      emitter_.EmitLine("else:");
      emitter_.EmitLine("    " + chip_group_args_ + ".append((" + ta_var + ", " +
                        (ccu_bindings.empty() ? "None" : ccu_bindings) + "))");
    }
  }

  if (explicit_tensor_returns) {
    INTERNAL_CHECK_SPAN(call->args_.size() == callee->params_.size(), call->span_)
        << "Internal error: distributed HOST explicit return mapping requires every callee argument for '"
        << callee->name_ << "'";
    const bool tuple_result = submit || nested_tuple || result_count > 1;
    for (const auto& [result, index] : mapped_tensor_params) {
      const auto& arg = call->args_[index];
      INTERNAL_CHECK_SPAN(ir::AsTensorTypeLike(arg->GetType()), call->span_)
          << "Internal error: distributed HOST returned parameter " << index
          << " requires a tensor argument in '" << callee->name_ << "'";
      // A single DistributedTensor is addressed through its window buffer,
      // not through the plain tensor dictionary (same as the legacy path).
      if (!tuple_result && ir::As<ir::DistributedTensorType>(arg->GetType())) continue;
      VisitExpr(arg);
      const std::string returned_arg = current_expr_value_;
      current_expr_value_.clear();
      if (tuple_result) {
        tuple_element_tensors_[std::make_pair(target, static_cast<int>(result))] = returned_arg;
      } else {
        emitter_.EmitLine("tensors[\"" + target + "\"] = tensors[\"" + returned_arg + "\"]");
      }
    }
    return;
  }

  // Preserve the legacy implicit-output and shared-output allocation paths.
  // An unresolved explicit return cannot select a writable argument above.
  // If this call has an assignment target (return value), alias it to the OUT
  // parameter tensor.  In simpler's runtime model, the callee writes in-place
  // to the OUT parameter, so the return value is the same tensor.
  if (!target.empty() && !callee->return_types_.empty()) {
    // Tuple return is expressed in two ways in the IR:
    //   1. pl.Tuple[T1, T2] → return_types_ = [TupleType(T1, T2)]  (single entry)
    //   2. tuple[T1, T2]    → return_types_ = [T1, T2]             (flat entries)
    // Both produce TupleGetItemExpr for unpacking, so handle both.
    bool is_tuple_return =
        submit != nullptr ||
        std::dynamic_pointer_cast<const ir::TupleType>(callee->return_types_.front()) != nullptr ||
        callee->return_types_.size() > 1;
    if (is_tuple_return) {
      // Tuple return: populate tuple_element_tensors_ so that downstream
      // TupleGetItemExpr AssignStmts resolve each element to its Out param.
      // Do NOT emit a tensors["target"] alias here — the individual
      // TupleGetItemExpr unpacking statements handle per-element aliasing.
      int out_idx = 0;
      for (size_t i = 0; i < callee->param_directions_.size() && i < call->args_.size(); ++i) {
        if (callee->param_directions_[i] == ir::ParamDirection::Out ||
            callee->param_directions_[i] == ir::ParamDirection::InOut) {
          VisitExpr(call->args_[i]);
          std::string out_arg = current_expr_value_;
          current_expr_value_ = "";
          tuple_element_tensors_[std::make_pair(target, out_idx)] = out_arg;
          ++out_idx;
        }
      }
      if (submit && out_idx == 0) {
        tuple_element_tensors_[std::make_pair(target, 0)] = target;
      }
    } else if (!ir::As<ir::DistributedTensorType>(call->GetType())) {
      // Single return: alias target to the first Out/InOut parameter tensor.
      // Comm windows resolve through window_buffer_, not the tensors dict, so
      // a DistributedTensor return gets no alias and window-typed params are
      // skipped when picking the aliased tensor.
      for (size_t i = 0; i < callee->param_directions_.size() && i < call->args_.size(); ++i) {
        if (callee->param_directions_[i] == ir::ParamDirection::Out ||
            callee->param_directions_[i] == ir::ParamDirection::InOut) {
          if (ir::As<ir::DistributedTensorType>(call->args_[i]->GetType())) continue;
          VisitExpr(call->args_[i]);
          std::string out_arg = current_expr_value_;
          current_expr_value_ = "";
          emitter_.EmitLine("tensors[\"" + target + "\"] = tensors[\"" + out_arg + "\"]");
          break;
        }
      }
    }
  }
}

void DistributedCodegen::EmitDistIntrinsic(const ir::CallPtr& call) {
  const auto& op_name = call->op_->name_;

  if (ir::IsOp(call, "dist.tree_reduce")) {
    EmitTreeReduce(call);
    return;
  }

  current_expr_value_ = op_name + "(" + FormatArgs(call->args_) + ")";
}

void DistributedCodegen::EmitTreeReduce(const ir::CallPtr& call) {
  std::string target = current_target_var_;
  std::ostringstream args;
  for (size_t i = 0; i < call->args_.size(); ++i) {
    if (i > 0) args << ", ";
    VisitExpr(call->args_[i]);
    args << current_expr_value_;
    current_expr_value_ = "";
  }

  if (!target.empty()) {
    current_expr_value_ = "tree_reduce(" + args.str() + ")";
  } else {
    emitter_.EmitLine("tree_reduce(" + args.str() + ")");
  }
}

void DistributedCodegen::EmitTensorCreate(const ir::CallPtr& call) {
  auto result_type = std::dynamic_pointer_cast<const ir::TensorType>(call->GetType());
  INTERNAL_CHECK(result_type) << "tensor.create must return TensorType";

  std::string target = current_target_var_;
  INTERNAL_CHECK(!target.empty()) << "tensor.create must have an assignment target";

  std::string shape = "(";
  for (size_t i = 0; i < result_type->shape_.size(); ++i) {
    if (i > 0) shape += ", ";
    const auto& dim = result_type->shape_[i];
    if (auto const_int = std::dynamic_pointer_cast<const ir::ConstInt>(dim)) {
      shape += std::to_string(const_int->value_);
    } else if (auto var = std::dynamic_pointer_cast<const ir::Var>(dim)) {
      // Dynamic shape: reference the parameter name in the generated Python.
      shape += SanitizeName(var->name_hint_);
    } else {
      CHECK(false) << "tensor.create shape dim " << i
                   << " must be a ConstInt or Var (dynamic shape variable), "
                   << "got expression of unsupported kind";
    }
  }
  if (result_type->shape_.size() == 1) shape += ",";  // trailing comma for 1-tuple
  shape += ")";

  // share_memory_() is required for fork-based distributed runtime visibility.
  emitter_.EmitLine("tensors[\"" + target + "\"] = " + HostZerosExpr(shape, result_type->dtype_) +
                    ".share_memory_()");

  current_expr_value_ = "";
}

// ========================================================================
// HOST orchestrator alloc hoisting
// ========================================================================

namespace {

// Returns true iff @p stmt is an AssignStmt whose value is a Call to op
// `tensor.create`. Used to detect hoistable allocations.
bool IsTensorCreateAssign(const ir::StmtPtr& stmt) {
  auto assign = std::dynamic_pointer_cast<const ir::AssignStmt>(stmt);
  if (!assign) return false;
  auto call = std::dynamic_pointer_cast<const ir::Call>(assign->value_);
  if (!call || !call->op_) return false;
  return ir::IsOp(call, "tensor.create");
}

// Recursively reject any `tensor.create` reachable through @p stmt — pre-init
// hoisting requires unconditional, top-level allocations, so a tensor.create
// nested inside control flow (if/for/scope) is unsupported. @p container
// labels the enclosing construct for the error message.
void RejectNestedTensorCreate(const ir::StmtPtr& stmt, const std::string& container) {
  if (!stmt) return;
  CHECK(!IsTensorCreateAssign(stmt)) << "pl.create_tensor in HOST orchestrator must be a top-level "
                                        "statement (not nested inside "
                                     << container
                                     << "). Pre-init hoisting requires static, unconditional allocation.";
  if (auto if_stmt = std::dynamic_pointer_cast<const ir::IfStmt>(stmt)) {
    RejectNestedTensorCreate(if_stmt->then_body_->stmts_, "if-then");
    if (if_stmt->HasElse()) {
      RejectNestedTensorCreate(if_stmt->else_body_->stmts_, "if-else");
    }
  } else if (auto for_stmt = std::dynamic_pointer_cast<const ir::ForStmt>(stmt)) {
    RejectNestedTensorCreate(for_stmt->body_->stmts_, "for-loop");
  } else if (auto seq = std::dynamic_pointer_cast<const ir::SeqStmts>(stmt)) {
    for (const auto& s : seq->stmts_) RejectNestedTensorCreate(s, container);
  }
}

// Collects every CommDomainScopeStmt reachable in a body, in source order.
// Used to allocate each scope's per-rank comm ordering token inside
// ``_alloc_intermediates`` — those allocations must happen pre-fork, so they
// cannot be emitted from VisitStmt_(CommDomainScopeStmtPtr), which runs while
// emitting host_orch's body.
void CollectCommDomainScopes(const ir::StmtPtr& stmt, std::vector<ir::CommDomainScopeStmtPtr>* out) {
  if (!stmt) return;
  if (auto scope = std::dynamic_pointer_cast<const ir::CommDomainScopeStmt>(stmt)) {
    out->push_back(scope);
    CollectCommDomainScopes(scope->body_, out);
    return;
  }
  if (auto seq = std::dynamic_pointer_cast<const ir::SeqStmts>(stmt)) {
    for (const auto& s : seq->stmts_) CollectCommDomainScopes(s, out);
    return;
  }
  if (auto for_stmt = std::dynamic_pointer_cast<const ir::ForStmt>(stmt)) {
    CollectCommDomainScopes(for_stmt->body_->stmts_, out);
    return;
  }
  if (auto if_stmt = std::dynamic_pointer_cast<const ir::IfStmt>(stmt)) {
    CollectCommDomainScopes(if_stmt->then_body_->stmts_, out);
    if (if_stmt->HasElse()) {
      CollectCommDomainScopes(if_stmt->else_body_->stmts_, out);
    }
  }
}

// Returns the immediate top-level statements of a function body. The HOST
// orchestrator body is a SeqStmts in practice; the single-stmt case is
// handled for safety.
std::vector<ir::StmtPtr> TopLevelStmts(const ir::StmtPtr& body) {
  if (auto seq = std::dynamic_pointer_cast<const ir::SeqStmts>(body)) {
    return {seq->stmts_.begin(), seq->stmts_.end()};
  }
  return {body};
}

// MaterializeCommDomainScopes wraps the host_orch body in a chain of
// ``CommDomainScopeStmt`` (one per inferred comm domain, outer = first
// declared). Alloc-hoisting needs to scan the original top-level
// statements, not the scope chain itself — so peel any leading
// CommDomainScopeStmts before delegating to TopLevelStmts. The chain is
// always linear (no SeqStmts between scopes by construction), so a simple
// while loop suffices.
ir::StmtPtr UnwrapLeadingCommDomainScopes(const ir::StmtPtr& body) {
  ir::StmtPtr cur = body;
  while (auto scope = std::dynamic_pointer_cast<const ir::CommDomainScopeStmt>(cur)) {
    cur = scope->body_;
  }
  return cur;
}

}  // namespace

void DistributedCodegen::CollectHostOrchHoistableAllocs(const ir::FunctionPtr& host_orch) {
  hoisted_allocs_.clear();
  if (!host_orch->body_) return;

  for (const auto& stmt : TopLevelStmts(UnwrapLeadingCommDomainScopes(host_orch->body_))) {
    if (IsTensorCreateAssign(stmt)) {
      auto assign = std::dynamic_pointer_cast<const ir::AssignStmt>(stmt);
      hoisted_allocs_.insert(assign.get());
    } else {
      // Any tensor.create reached from a non-top-level statement is an error.
      RejectNestedTensorCreate(stmt, "control flow");
    }
  }
}

void DistributedCodegen::EmitAllocIntermediatesFunction(const ir::FunctionPtr& host_orch) {
  // ``world_size`` is passed by the runtime (distributed_runner) and defaults
  // to 1 so an older caller still loads. It sizes the per-rank comm ordering
  // tokens below, which cannot be sized at codegen time when a domain's worker
  // list is `*range(world_size)`.
  emitter_.EmitLine("def _alloc_intermediates(tensors, world_size=1):");
  emitter_.IncreaseIndent();

  // Per-rank comm ordering tokens, one per comm domain scope.
  //
  // A chip dispatch becomes one `submit_next_level` DAG node whose edges come
  // ONLY from tensor tags. A comm window carries no such edge, so dispatches
  // that interact solely through `remote_store`/`notify`/`wait` are independent
  // to the scheduler and the program order written in host_orch is discarded.
  // The runtime routes a task to its per-worker FIFO as soon as it is READY
  // (runtime/docs/scheduler.md: immediately-ready submissions and
  // dependency-released consumers share one router), and a dispatch whose only
  // job is to wait usually has NO producer — so it is routed ahead of the same
  // rank's still-pending send. One task per worker means that spin-wait then
  // owns the core and the send never runs: deadlock.
  //
  // Threading this token through every comm dispatch as INOUT gives a rank's
  // comm dispatches a WAW chain in program order. It costs no parallelism: a
  // worker executes one task at a time regardless, so it constrains ORDER, not
  // concurrency.
  //
  // One SEPARATE allocation per rank, held in a list -- not rows of a single tensor. The
  // runtime memoizes a host-tensor handle by its storage base and keys dependencies on that
  // identity, so every view of one storage collapses into a single dependency node
  // (``Worker.make_tensor_arg``: "every ref over the same storage shares one canonical
  // identity and dependencies key on it"). Slicing one tensor per rank would therefore chain
  // ALL ranks into one order, not each rank into its own -- and a program whose ranks must be
  // in flight together, such as a barrier, cannot make progress under that.
  std::vector<ir::CommDomainScopeStmtPtr> comm_scopes;
  if (host_orch) CollectCommDomainScopes(host_orch->body_, &comm_scopes);
  for (const auto& scope : comm_scopes) {
    emitter_.EmitLine("tensors[\"" + HandleVarForScope(scope) +
                      "_ord\"] = [torch.zeros((1,), dtype=torch.int32).share_memory_() "
                      "for _ in range(max(world_size, 1))]");
  }

  if (hoisted_allocs_.empty() && comm_scopes.empty()) {
    emitter_.EmitLine("pass");
  } else if (!hoisted_allocs_.empty()) {
    // Walk top-level statements in original order; emit only hoisted allocs.
    // Falls through the normal AssignStmt → Call → EmitTensorCreate path.
    // host_orch_body_after_hoist_ is FALSE here so EmitTensorCreate runs
    // unchanged. The subsequent EmitFunction(host_orch) call resets visitor
    // state (current_func_, ...), so no save/restore needed.
    current_func_ = host_orch;
    for (const auto& stmt : TopLevelStmts(UnwrapLeadingCommDomainScopes(host_orch->body_))) {
      auto assign = std::dynamic_pointer_cast<const ir::AssignStmt>(stmt);
      if (assign && hoisted_allocs_.count(assign.get())) {
        VisitStmt(stmt);
      }
    }
  }
  emitter_.DecreaseIndent();
  emitter_.EmitLine("");
}

std::string DistributedCodegen::DataTypeToPythonDType(const DataType& dtype) {
  // The emitted host code is `torch.zeros(..., dtype=torch.<name>)`, so <name>
  // must be torch's own spelling. Integer and bfloat16 names already match, but
  // every float whose IR name is an abbreviation needs translating -- an
  // untranslated name reaches the generated `host_orch.py` as a torch attribute
  // that does not exist and raises AttributeError before the kernel ever runs.
  static const std::unordered_map<std::string, std::string> kRenames = {
      {"fp16", "float16"},
      {"fp32", "float32"},
      {"fp64", "float64"},
      {"fp8e4m3fn", "float8_e4m3fn"},
      {"fp8e5m2", "float8_e5m2"},
      {"fp8e8m0", "float8_e8m0fnu"},
      {"fp4e2m1x2", "float4_e2m1fn_x2"},
      // Torch has no hifloat8 and no packed E1M2 dtype. Both are byte-sized
      // carriers whose IR shape is already the physical byte extent, so a uint8
      // host buffer holds exactly the same bytes -- the same substitution
      // CodegenBase::GetRuntimeDataTypeString makes for the runtime enum.
      {"fp4e1m2x2", "uint8"},
      {"hf8", "uint8"},
  };
  std::string name = dtype.ToString();
  auto it = kRenames.find(name);
  CHECK(name != "unknown") << "Unsupported dtype for distributed tensor create: " << name;
  return it != kRenames.end() ? it->second : name;
}

std::string DistributedCodegen::HostZerosExpr(const std::string& shape, const DataType& dtype) {
  const std::string name = DataTypeToPythonDType(dtype);
  // Torch has no CPU ``fill_`` kernel for the packed FP4 E2M1 dtype, and
  // ``Tensor::zero_`` only avoids ``fill_`` by taking a serial memset shortcut
  // BELOW ATen's parallelisation grain (``at::internal::GRAIN_SIZE`` == 32768).
  // So a buffer of 32768 bytes or more -- and only such a buffer -- dies with
  //   NotImplementedError: "fill_cpu" not implemented for 'Float4_e2m1fn_x2'
  // in the generated ``host_orch.py``, before the kernel runs. Allocate the
  // bytes through uint8, which does have the kernel, and reinterpret: the IR
  // shape of a packed carrier is already its physical byte extent (torch
  // reports ``element_size() == 1`` for it), so the view is zero-copy, keeps
  // the declared dtype the user wrote, and holds the same zeroed bytes.
  // Reinterpreting before ``share_memory_()`` is deliberate -- that call moves
  // the underlying storage, which the view aliases either way.
  if (name == "float4_e2m1fn_x2") {
    return "torch.zeros(" + shape + ", dtype=torch.uint8).view(torch." + name + ")";
  }
  return "torch.zeros(" + shape + ", dtype=torch." + name + ")";
}

std::string DistributedCodegen::DataTypeToSimplerEnum(const DataType& dtype) {
  // ``simpler.task_interface.DataType`` exposes the C-style enum names
  // (FLOAT16 / FLOAT32 / BFLOAT16 / INT* / UINT* / BOOL). Map PyPTO's
  // dtype tags to those names so emitted ``buffer.tensor(..., dtype=DataType.<X>)``
  // matches at runtime.
  if (dtype == DataType::FP16) return "FLOAT16";
  if (dtype == DataType::FP32) return "FLOAT32";
  if (dtype == DataType::BF16) return "BFLOAT16";
  if (dtype == DataType::INT8) return "INT8";
  if (dtype == DataType::INT16) return "INT16";
  if (dtype == DataType::INT32) return "INT32";
  if (dtype == DataType::INT64) return "INT64";
  if (dtype == DataType::UINT8) return "UINT8";
  if (dtype == DataType::UINT16) return "UINT16";
  if (dtype == DataType::UINT32) return "UINT32";
  if (dtype == DataType::UINT64) return "UINT64";
  if (dtype == DataType::BOOL) return "BOOL";
  CHECK(false) << "Unsupported DistributedTensor dtype for simpler.DataType mapping: " << dtype.ToString();
  return "FLOAT32";
}

std::pair<std::string, int> DistributedCodegen::ResolveCcuRegistration(const ir::CallPtr& call,
                                                                       const std::string& chip_callee) const {
  const auto allocation = ir::AsVarLike(call->args_.at(0));
  const auto domain = allocation_domains_.find(allocation.get());
  CHECK_SPAN(domain != allocation_domains_.end(), call->span_)
      << "register_ccu requires an allocation token in a live domain";
  const auto def = ccu_definitions_.find({chip_callee, call->GetKwarg<std::string>("callee")});
  CHECK_SPAN(def != ccu_definitions_.end(), call->span_)
      << "register_ccu requires the consuming CHIP callable's generated CCU table";
  return {HandleVarForScope(domain->second), def->second};
}

std::string DistributedCodegen::ResolveRankExpr(const ir::CallPtr& call) const {
  if (!call->HasAttr(ir::kAttrDevice)) return "";
  auto dev = call->GetAttr<ir::ExprPtr>(ir::kAttrDevice, nullptr);
  INTERNAL_CHECK_SPAN(dev != nullptr, call->span_) << "device= attr must hold a non-null ExprPtr";
  if (auto ci = std::dynamic_pointer_cast<const ir::ConstInt>(dev)) {
    CHECK(ci->value_ >= 0) << "device= ConstInt must be non-negative rank index, got " << ci->value_;
    return std::to_string(ci->value_);
  }
  if (auto v = std::dynamic_pointer_cast<const ir::Var>(dev)) {
    return SanitizeName(v->name_hint_);
  }
  INTERNAL_CHECK_SPAN(false, call->span_)
      << "device= attr must be ConstInt or Var (N3 parser invariant), got " << dev->TypeName();
  return "";
}

std::string DistributedCodegen::ResolveCommCtxArg(const ir::ExprPtr& arg, const std::string& rank_expr,
                                                  const ir::Span& span,
                                                  std::vector<size_t>& external_args) const {
  ir::ExprPtr cur = arg;
  std::unordered_set<const ir::Var*> visited;
  while (auto var = ir::As<ir::Var>(cur)) {
    if (!visited.insert(var.get()).second) break;
    auto it = host_orch_var_defs_.find(var.get());
    if (it == host_orch_var_defs_.end() || !it->second) break;
    cur = it->second;
  }

  auto get_ctx = ir::As<ir::Call>(cur);
  if (!get_ctx && ir::IsA<ir::CommCtxType>(cur->GetType())) {
    if (auto var = ir::As<ir::Var>(cur)) {
      auto it = external_windows_.find(var.get());
      if (it != external_windows_.end()) {
        CHECK_SPAN(!rank_expr.empty(), span)
            << "Dispatching an external communication context requires device=";
        external_args.push_back(it->second);
        return "__domain_" + std::to_string(it->second) + ".device_context(" + rank_expr + ")";
      }
      return SanitizeName(var->name_hint_);
    }
  }
  INTERNAL_CHECK_SPAN(get_ctx && ir::IsOp(get_ctx, "pld.system.get_comm_ctx"), span)
      << "CommCtx call arg must be produced by pld.system.get_comm_ctx or be an explicit CommCtx Var";
  INTERNAL_CHECK_SPAN(!rank_expr.empty(), span)
      << "Call passing a get_comm_ctx-derived CommCtx arg must carry "
         "device= attr so host codegen can select the per-rank device_ctx";
  INTERNAL_CHECK_SPAN(get_ctx->args_.size() == 1, get_ctx->span_)
      << "pld.system.get_comm_ctx expects exactly one DistributedTensor arg";
  auto dist_type = ir::As<ir::DistributedTensorType>(get_ctx->args_[0]->GetType());
  INTERNAL_CHECK_SPAN(dist_type, get_ctx->span_)
      << "pld.system.get_comm_ctx host lowering requires a DistributedTensor arg";
  const auto& window_buffer = dist_type->window_buffer_;
  INTERNAL_CHECK_SPAN(window_buffer.has_value(), get_ctx->span_)
      << "pld.system.get_comm_ctx host lowering requires a window-bound DistributedTensor";
  const std::string handle_var = HandleVarForScope(ScopeForWindowBuffer(*window_buffer));
  if ((*window_buffer)->memory_source_ == "host") {
    // Use the engines provisioned on the domain; this accessor also tracks
    // scalar-only context use for the Host mapping lifetime.
    return handle_var + ".device_context(" + rank_expr + ")";
  }
  return handle_var + "[" + rank_expr + "].device_ctx";
}

std::string DistributedCodegen::FormatShapeTuple(const std::vector<ir::ExprPtr>& shape) {
  std::ostringstream oss;
  oss << "(";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) oss << ", ";
    oss << GetExprAsCode(shape[i]);
  }
  // Trailing comma on rank-1 so the literal stays a tuple, not a parenthesised scalar.
  if (shape.size() == 1) oss << ",";
  oss << ")";
  return oss.str();
}

void DistributedCodegen::EmitWindowCapacityCheck(const ir::CallPtr& call) {
  EmitWindowCapacityCheck(call->GetType(), call->span_);
}

void DistributedCodegen::EmitWindowCapacityCheck(const ir::TypePtr& type, const ir::Span& span) {
  auto dist_type = ir::As<ir::DistributedTensorType>(type);
  INTERNAL_CHECK_SPAN(dist_type, span)
      << "Internal error: window capacity check requires a DistributedTensorType";
  const auto window = dist_type->window_buffer_.value_or(nullptr);
  // A discarded `pld.window(...)` expression statement is a no-op: the
  // materialization pass records only live views, so there is nothing to guard.
  if (!window) return;
  const auto fit = ir::EvaluateWindowViewFit(*dist_type, *window);
  INTERNAL_CHECK_SPAN(fit.fit != ir::WindowViewFit::kViolation, span)
      << "DistributedCodegen: " << ir::DescribeWindowViewFit("", *window, fit);
  if (fit.fit == ir::WindowViewFit::kFits) return;

  // Validate once where the view is declared, before any consumer. The check
  // depends only on shape/dtype and logical capacity, not a dispatch rank.
  emitter_.EmitLine("check_window_capacity(name=\"" + SanitizeName(window->name_hint_) +
                    "\", shapes=" + FormatShapeTuple(dist_type->shape_) +
                    ", element_bytes=" + std::to_string(dist_type->dtype_.GetByte()) + ", slot_nbytes=(" +
                    GetCommSlotSizeAsCode(window->size_) + "))");
}

// ========================================================================
// Helpers
// ========================================================================

bool DistributedCodegen::IsSubWorker(const ir::FunctionPtr& func) const {
  // A SubWorker callable is specifically a HOST-or-above SubWorker role
  // (runs as Python callable in fork). HOST-or-above Orchestrators are
  // dispatched via ``callables[...]`` not ``sub_ids[...]``, so they must
  // NOT be classified as SubWorker callables. CHIP-level functions and
  // functions without level metadata run via ChipCallable →
  // submit_next_level.
  if (!func->level_.has_value() || !func->role_.has_value()) return false;
  if (*func->role_ != ir::Role::SubWorker) return false;
  return ir::LevelToLinquLevel(*func->level_) >= 3;
}

std::string DistributedCodegen::ParamDirectionToTensorArgType(ir::ParamDirection dir) const {
  switch (dir) {
    case ir::ParamDirection::In:
      return "TensorArgType.INPUT";
    case ir::ParamDirection::Out:
      return "TensorArgType.OUTPUT_EXISTING";
    case ir::ParamDirection::InOut:
      return "TensorArgType.INOUT";
  }
  return "TensorArgType.INPUT";
}

std::string DistributedCodegen::SanitizeName(const std::string& name) const {
  std::string result = name;
  for (auto& c : result) {
    if (c == '.') c = '_';
  }
  return result;
}

std::string DistributedCodegen::FormatArgs(const std::vector<ir::ExprPtr>& args) {
  std::ostringstream oss;
  for (size_t i = 0; i < args.size(); ++i) {
    if (i > 0) oss << ", ";
    VisitExpr(args[i]);
    oss << current_expr_value_;
    current_expr_value_ = "";
  }
  return oss.str();
}

// ========================================================================
// CodegenBase interface implementation
// ========================================================================

void DistributedCodegen::Emit(const std::string& line) { emitter_.EmitLine(line); }

std::string DistributedCodegen::GetExprAsCode(const ir::ExprPtr& expr) {
  VisitExpr(expr);
  std::string result = current_expr_value_;
  current_expr_value_ = "";
  return result;
}

std::string DistributedCodegen::GetTypeString(const DataType& dtype) const { return dtype.ToCTypeString(); }

int64_t DistributedCodegen::GetConstIntValue(const ir::ExprPtr& expr) const {
  auto const_int = std::dynamic_pointer_cast<const ir::ConstInt>(expr);
  CHECK(const_int != nullptr) << "Expected constant integer expression";
  return const_int->value_;
}

std::string DistributedCodegen::GetVarName(const ir::VarPtr& var) const {
  return SanitizeName(var->name_hint_);
}

}  // namespace codegen
}  // namespace pypto
